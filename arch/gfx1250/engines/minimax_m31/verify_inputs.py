# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pack whole experts and TP shards and synthetic 8-row MXFP4 inputs for bench_verify."""

import argparse
from pathlib import Path

import numpy as np
from reference import checkpoint

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model", type=Path)
p.add_argument("build", type=Path)
args = p.parse_args()
weights = checkpoint(args.model)
rng = np.random.default_rng(310)
# All 16 E2M1 codes, including negative zero, and nonuniform power-of-two scales.
v = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
lut = np.concatenate([v, -v])
for n, k, count in [(6144, 6144, 12), (6144, 3072, 12), (1536, 6144, 32), (6144, 768, 32)]:
    matrices = ["w1", "w3"] if k == 6144 else ["w2"]

    def unpack(x, scales):
        k = 2 * x.shape[1]
        y = np.empty((x.shape[0], k), np.float32)
        y[:, ::2], y[:, 1::2] = lut[x & 15], lut[x >> 4]
        return np.ldexp(y.reshape(-1, k // 32, 32), scales.astype(np.int32)[:, :, None] - 127).reshape(-1, k)

    with (args.build / f"verify_{n}x{k}.dat").open("wb") as f:
        for expert in range(count):
            prefix = f"model.layers.3.block_sparse_moe.experts.{expert}."
            a = rng.integers(0, 256, (8, k // 2), dtype=np.uint8)
            sa = rng.integers(121, 128, (8, k // 32), dtype=np.uint8)
            b, sb = [
                np.concatenate(
                    [weights[prefix + m + ".weight" + suffix][: n // len(matrices), : k // divisor] for m in matrices]
                )
                for suffix, divisor in [("", 2), ("_scale", 32)]
            ]
            assert b.shape == (n, k // 2) and sb.shape == (n, k // 32)
            expected = unpack(a, sa).astype(np.float64) @ unpack(b, sb).astype(np.float64).T
            # Each wave reads two consecutive 512-byte spans per 16x128 weight tile.
            b = b.reshape(n // 16, 16, k // 128, 2, 2, 16).transpose(0, 2, 4, 3, 1, 5).copy()
            sb = sb.reshape(n // 16, 16, k // 128, 4).transpose(0, 2, 1, 3).copy()
            for x in (a, sa, b, sb, expected.astype(np.float32)):
                x.tofile(f)
