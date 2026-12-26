# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the NumPy oracle on one prefill and one decode, optionally compare a single chunk."""

import argparse
import time

import numpy as np
from golden import DEFAULT_LAYERS, MODES, Cache, Golden, Trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    p.add_argument("--tokens", default="5,77,130,81")
    p.add_argument("--mode", choices=MODES, default="ref")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--dump")
    p.add_argument("--match", default=".*")
    p.add_argument("--weights", action="store_true")
    p.add_argument("--compare", action="store_true", help="use compact sparse tiles and compare chunking exactly")
    p.add_argument("--head", action="store_true")
    args = p.parse_args()
    ids = [int(i) for i in args.tokens.split(",")]
    if len(ids) < 2:
        p.error("at least two tokens required")
    layers = tuple(int(i) for i in args.layers.split(","))
    start = time.monotonic()
    m = Golden(args.seed, Trace(args.dump, args.match, args.weights), compact=args.compare, mode=args.mode)
    s = Cache()
    got = []
    for tokens in (ids[:-1], ids[-1:]):
        h, logits, _ = m.forward(tokens, s, layers, head=args.head)
        assert np.isfinite(h).all()
        print(
            "shape",
            h.shape,
            "norm",
            np.linalg.norm(h),
            "position",
            s.position,
            "main rows",
            {k: len(v) for k, v in s.main.items()},
            "events",
            m.trace.count,
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
        if logits is not None:
            print("greedy ID", logits.argmax(-1))
        got.append(h)
    if args.compare:
        other = Cache()
        full, y, _ = Golden(args.seed, compact=True, mode=args.mode).forward(ids, other, layers, head=args.head)
        x = np.concatenate(got)
        print(
            "max split difference", abs(x - full).max(), "relative L2", np.linalg.norm(x - full) / np.linalg.norm(full)
        )
        np.testing.assert_array_equal(x, full)
        if args.head:
            np.testing.assert_array_equal(logits, y)
        for key in ("main", "keys", "windows"):
            u, v = getattr(s, key), getattr(other, key)
            assert u.keys() == v.keys()
            for i in u:
                np.testing.assert_array_equal(u[i], v[i])
        assert s.partial.keys() == other.partial.keys()
        for i in s.partial:
            for a, b in zip(s.partial[i], other.partial[i]):
                np.testing.assert_array_equal(a, b)
        assert s.history == other.history and s.position == other.position
        print("PASS split vs whole", layers, round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
