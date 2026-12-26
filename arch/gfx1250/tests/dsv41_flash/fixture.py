# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Deterministic, full-width test weights. No checkpoint, network or GPU dependency."""

import json
import re
import zlib
from pathlib import Path

import numpy as np
from golden_math import FP4, FP8, bf, dot_rows, quant, rms


class Trace:
    """One archive per operation. Filtering is by full operation name."""

    def __init__(self, directory=None, pattern=".*", include_weights=False, callback=None):
        self.directory = Path(directory) if directory else None
        self.pattern = re.compile(pattern)
        self.include_weights = include_weights
        self.callback = callback
        self.count = 0
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=False)

    def __call__(self, key, /, **values):
        if not self.pattern.search(key):
            return
        self.count += 1
        if self.callback:
            self.callback(key, values)
        if self.directory:
            filename = f"{self.count:05d}_{key}.npz"
            np.savez(self.directory / filename, **values)
            record = dict(name=key, file=filename, shapes={k: np.shape(v) for k, v in values.items()})  # noqa: C408
            with (self.directory / "index.jsonl").open("a") as f:
                print(json.dumps(record), file=f)


class Fixture:
    """Use a fixed stream per logical output tile. Weights do not depend on token count."""

    def __init__(self, seed=41, trace=None):
        self.seed = seed
        self.trace = trace if trace is not None else Trace()

    def rng(self, name):
        return np.random.default_rng([self.seed, zlib.crc32(name.encode())])

    def rand(self, name, shape, scale=0.02):
        return self.rng(name).standard_normal(shape, dtype=np.float32) * np.float32(scale)

    def norm(self, name, x):
        w = bf(1 + self.rand(name, x.shape[-1]))
        y = rms(x, w)
        self.trace(name, x=x, w=w, y=y)
        return y

    def round(self, name, x, mode):
        out, codes, scales = quant(x, mode)
        self.trace(name, x=x, codes=codes, scales=scales, y=out)
        return out

    def weight_tile(self, name, k, n, start, kind):
        gen = self.rng(f"{name}:{start}")
        if kind in ("bf16", "fp32"):
            a = gen.standard_normal((n, k), dtype=np.float32) * np.float32(0.7 / k**0.5)
            return (bf(a) if kind == "bf16" else a), {}
        if k % 32 or n % 32:
            raise ValueError((name, k, n))
        # Vary UE8M0 scales per 32-wide group. Generated weights have small magnitude.
        if kind == "fp4":
            codes = gen.integers(0, 16, (n, k), np.uint8)
            scale_rows = n
            book = np.concatenate((FP4, -FP4))
            base = round(np.log2(0.7 / (2.9 * k**0.5)))
        elif kind == "fp8":
            codes = gen.integers(0, 64, (n, k), np.uint8)
            codes = ((codes & 31) + 40) | ((codes & 32) << 2)
            scale_rows = n // 32
            book = np.concatenate((FP8, [0], -FP8, [0])).astype(np.float32)
            base = round(np.log2(0.7 / (1.7 * k**0.5)))
        else:
            raise ValueError(kind)
        raw = gen.integers(126 + base, 129 + base, (scale_rows, k // 32), np.uint8)
        w = book[codes]
        scales = np.ldexp(np.ones_like(raw, dtype=np.float32), raw.astype(np.int32) - 127)
        w.reshape(scale_rows, n // scale_rows, k // 32, 32)[:] *= scales[:, None, :, None]
        if self.trace.include_weights:
            if kind == "fp4":
                codes = codes[:, ::2] | (codes[:, 1::2] << 4)
            return w, dict(codes=codes, scales=raw)  # noqa: C408
        return w, {}

    def linear(self, name, x, n, kind="fp8", tp="replicated", output_bf=True):
        """Logical row-major weights [N,K]. Column splits N and row splits K."""
        k = x.shape[-1]
        xq = self.round(name + ".A", x, "window") if kind in ("fp8", "fp4") else x
        if tp not in ("row", "column", "replicated", "partial"):
            raise ValueError(tp)
        if tp in ("row", "partial") and k % 4 or tp == "column" and n % 4:
            raise ValueError((name, k, n))
        # Tile boundaries must be identical when changing sharding, including N=2304.
        # Retain a boundary at each vocabulary shard to stream the head by rank.
        span = n // 4 if n == 129280 else n
        pieces = []
        for lo in range(0, n, span):
            for i in range(lo, lo + span, 512):
                w, aux = self.weight_tile(name, k, min(lo + span - i, 512), i, kind)
                if self.trace.include_weights:
                    self.trace(name + f".W{i}", **(aux or {"weight": w}))
                if tp in ("row", "partial"):
                    partial = np.stack([bf(dot_rows(a, b)) for a, b in zip(np.split(xq, 4, -1), np.split(w, 4, 1))])
                    if tp == "partial":
                        pieces.append(partial)
                        continue
                    y = partial.sum(0)
                    self.trace(name + f".reduce{i}", x=xq, partial=partial, y=y)
                else:
                    y = dot_rows(xq, w)
                pieces.append(bf(y) if output_bf else y)
        result = np.concatenate(pieces, axis=-1)
        if tp == "column":
            for rank, shard in enumerate(np.split(result, 4, -1)):
                self.trace(name + f".rank{rank}", x=xq, y=shard)
        if tp == "partial":
            for rank, shard in enumerate(np.split(xq, 4, -1)):
                self.trace(name + f".rank{rank}", x=shard, y=result[rank])
        self.trace(name, x=xq, y=result)
        return result

    def embedding(self, name, ids, width, vocab=129280, engram=False):
        if (ids < 0).any() or (ids >= vocab).any():
            raise ValueError("row out of range")
        rows = np.stack([bf(self.rand(f"{name}.{i}", width, 0.2)) for i in ids.flat])
        if engram:
            rows = self.round(name + ".table", rows, "window")
        rows = rows.reshape(*ids.shape, width)
        owner = ids // ((vocab + 3) // 4)
        self.trace(name, ids=ids, owner=owner, y=rows)
        return rows
