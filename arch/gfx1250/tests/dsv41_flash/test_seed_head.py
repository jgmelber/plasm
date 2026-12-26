# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Simulate prompt-tail and dense BF16 heads with the same WMMA model."""

import tempfile

from test_head_cpu import TILES, D, Head, V, build, ct, keys, np, pack_bf


class Seed(ct.Structure):
    _fields_ = [("head", Head), ("row", ct.c_uint * 4)]  # noqa: RUF012


def check():
    with tempfile.TemporaryDirectory() as tmp:
        seed = build(tmp, "seed", "head_cpu.cpp", ["-DDS_GREEDY", "-DDS_SEED"])
        dense = build(tmp, "dense", "head_cpu.cpp", ["-DDS_GREEDY", "-DDS_HEAD48"])
        for lib, arg in ((seed, Seed), (dense, Head)):
            lib.simulate_head.argtypes = [ct.POINTER(arg), ct.c_void_p, ct.c_uint]
            lib.simulate_head.restype = None
        rng = np.random.default_rng(1238)
        raw = np.zeros(V * D + 16, dtype=np.uint16)
        offset = (-raw.ctypes.data % 32) // 2
        w = raw[offset : offset + V * D].reshape(V, D)
        rows = 0
        for b in range(1, 17):
            m = [96, 2, 48, 49, 65, 79, 80, 86, 96, 44, 16, 96, 92, 64, 95, 96][b - 1]
            ends = np.sort(np.r_[rng.choice(m - 1, b - 1, replace=False), m - 1])
            pick = np.zeros(16, np.uint8)
            pick[:b] = ends
            x = rng.integers(-8, 9, (m, D)).astype(np.float32) / 8
            xb = pack_bf(x)
            rank = b % 4
            tiles = np.array([TILES - 1, 19, 0], np.uint32)
            blocks = np.array([i * TILES + int(k) for i in range((m + 47) // 48) for k in tiles], np.uint32)
            maxima = []
            for k in tiles:
                sl = slice(16 * k, 16 * k + 16)
                wt = rng.integers(-8, 9, (16, D)).astype(np.float32) / 8
                if b in (5, 16):
                    wt.fill(0)
                w[sl] = pack_bf(wt)
                maxima.append(keys(x[ends] @ wt.T, np.arange(16 * k, 16 * k + 16) + rank * V))
            gold = np.concatenate(maxima, axis=1).max(axis=1)
            out = np.zeros(b + 2, np.uint64)
            out[[0, -1]] = 713
            orig = np.zeros(m, np.uint64)
            h = Head(xb.ctypes.data, w.ctypes.data, orig.ctypes.data, m, rank)
            s = Seed(
                Head(xb.ctypes.data, w.ctypes.data, out[1:].ctypes.data, b, rank),
                (ct.c_uint * 4).from_buffer_copy(pick),
            )
            dense.simulate_head(h, blocks.ctypes.data, len(blocks))
            seed.simulate_head(s, tiles.ctypes.data, len(tiles))
            np.testing.assert_array_equal(out[1:-1], gold)
            np.testing.assert_array_equal(out[1:-1], orig[ends])
            np.testing.assert_array_equal(out[[0, -1]], [713, 713])
            rows += b
        for batch, rank in ((0, 0), (17, 0), (1, 4)):
            bad = Seed(Head(None, None, None, batch, rank), (ct.c_uint * 4)())
            seed.simulate_head(bad, tiles.ctypes.data, len(tiles))
        print("SEED_HEAD_OK", rows, "tails in 16 shapes, ranks 0..3, 3 vocab tiles, ties")


if __name__ == "__main__":
    check()
