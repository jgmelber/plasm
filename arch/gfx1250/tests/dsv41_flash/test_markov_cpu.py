# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Exercise dependent draft rounds and token gathers on CPU."""

import ctypes as ct
import tempfile
import unittest

import numpy as np
from test_head_cpu import D, Head, V, build, keys, pack_bf


class Markov(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("ids", "e", "w", "logits", "top")] + [
        (name, ct.c_uint) for name in ("batch", "step", "rank", "reserved")
    ]


def aligned(x):
    buf = np.empty(x.size + 8, np.float32)
    start = (-buf.ctypes.data % 32) // 4
    y = buf[start : start + x.size].reshape(x.shape)
    y[...] = x
    return y


class MarkovCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = build(tmp.name, "markov", "markov_cpu.cpp", [])
        cls.lib.simulate_markov.argtypes = [ct.POINTER(Markov), ct.c_void_p, ct.c_uint]
        cls.lib.simulate_embed.argtypes = [ct.POINTER(Head)]
        cls.lib.simulate_embed.restype = cls.lib.simulate_markov.restype = None

    def test_embed(self):
        source = np.zeros(V * D + 16, np.uint16)
        i = (-source.ctypes.data % 32) // 2
        w = source[i : i + V * D].reshape(V, D)
        rng = np.random.default_rng(98)
        for rows, draft in [(1, 0), (96, 0), (5, 1), (80, 1)]:
            ids = rng.integers(0, V * 4, size=(rows // 5 * 6 if draft else rows), dtype=np.uint32)
            ids[::5] = 0
            ids[1::5] = V * 4 - 1
            ids[2::7] = V
            tokens = ids
            if draft:
                tokens = np.full(rows, 128799, np.uint32)
                tokens[::5] = ids[::6]
            total = np.zeros((rows, D), np.float32)
            for rank in range(4):
                cols = (tokens % V).astype(np.int64)
                w[cols] = pack_bf(rng.standard_normal((rows, D), dtype=np.float32))
                out = aligned(np.full((rows + 1, D), np.nan))
                args = Head(ids.ctypes.data, w.ctypes.data, out.ctypes.data, rows, rank + 4 * draft)
                self.lib.simulate_embed(args)
                assert np.isnan(out[-1]).all()
                ref = (w[cols].astype(np.uint32) << 16).view(np.float32)
                ref[tokens // V != rank] = 0
                np.testing.assert_array_equal(out[:-1], ref)
                total += out[:-1]
            assert (np.abs(total).sum(-1) > 0).all()
        for rows, mode in [(97, 0), (81, 4), (1, 4), (1, 8)]:
            self.lib.simulate_embed(Head(None, None, None, rows, mode))

    def run_case(self, batch, full):
        rng = np.random.default_rng(batch)
        ids = np.full((batch, 6), 0xFFFFFFFF, np.uint32)
        ids[:, 0] = np.arange(batch, dtype=np.uint32) * 12713 % (V * 4)
        ids[-1, 0] = 4 * V - 1
        # A full 4-rank, five-step pass for B=1. Exercise selected
        # interior tiles and the 64-column tail in larger batches.
        blocks = np.arange(253, dtype=np.uint32) if full else np.array([252, 143, 0], np.uint32)
        cols = (128 * blocks[:, None] + np.arange(128)).ravel()
        cols = cols[cols < V]
        n = len(cols)
        eb = np.zeros((V * 4 * 256 + 16), np.uint16)
        i = (-eb.ctypes.data % 32) // 2
        e = eb[i : i + 4 * V * 256].reshape(4 * V, 256)
        w = [pack_bf(np.zeros((V, 256), np.float32)) for _ in range(4)]
        logits, expected = [], []
        for rank in range(4):
            w[rank][cols] = pack_bf(rng.integers(-12, 13, (n, 256)).astype(np.float32) / 4)
            z = aligned(rng.integers(-127, 128, (batch, 5, V)).astype(np.float32) / 4)
            logits.append(z)
            expected.append(z.copy())
        for step in range(5):
            prev = ids[:, step]
            e[prev] = pack_bf(rng.integers(-8, 9, (batch, 256)).astype(np.float32) / 4)
            # The final step is a whole-vocab tie for the first request.
            if step == 4:
                e[prev[0]] = 0
                for z in logits + expected:
                    z[0, step, :] = -3
            es = (e[prev].astype(np.uint32) << 16).view(np.float32)
            global_keys = []
            for rank in range(4):
                top = np.zeros(batch + 1, np.uint64)
                top[-1] = 77
                ws = (w[rank][cols].astype(np.uint32) << 16).view(np.float32)
                score = expected[rank][:, step]
                score[:, cols] += es @ ws.T
                args = Markov(
                    ids.ctypes.data,
                    e.ctypes.data,
                    w[rank].ctypes.data,
                    logits[rank].ctypes.data,
                    top.ctypes.data,
                    batch,
                    step,
                    rank,
                    0,
                )
                rng.shuffle(blocks)
                self.lib.simulate_markov(args, blocks.ctypes.data, len(blocks))
                np.testing.assert_array_equal(expected[rank], logits[rank])
                winner = keys(score[:, cols], cols + rank * V).max(axis=1)
                np.testing.assert_array_equal(winner, top[:-1])
                assert top[-1] == 77
                global_keys.append(top[:-1])
            ids[:, step + 1] = ~np.max(global_keys, axis=0).astype(np.uint32)
        assert ids[0, 5] == min(cols)

    def test_chain(self):
        self.run_case(1, True)
        self.run_case(2, False)
        self.run_case(16, False)

    def test_inactive_rows(self):
        # Both invalid IDs and the inactive lanes in a partial group must
        # leave every logit and key untouched, including the next row.
        e = pack_bf(np.ones((1, 256), np.float32))
        w = pack_bf(np.ones((128, 256), np.float32))
        blocks = np.array([0], np.uint32)
        for b in range(1, 17):
            ids = np.full((b, 6), 4 * V, np.uint32)
            z = aligned(np.full((b + 1, 5, V), -2, np.float32))
            top = np.full(b + 1, 77, np.uint64)
            for step in range(5):
                args = Markov(
                    ids.ctypes.data, e.ctypes.data, w.ctypes.data, z.ctypes.data, top.ctypes.data, b, step, 0, 0
                )
                self.lib.simulate_markov(args, blocks.ctypes.data, 1)
            self.assertTrue((z == -2).all())
            self.assertTrue((top == 77).all())

    def test_invalid(self):
        for b, j, r, g in [(0, 0, 0, 0), (17, 0, 0, 0), (1, 5, 0, 0), (1, 0, 4, 0), (1, 0, 0, 253)]:
            p = Markov(None, None, None, None, None, b, j, r, 0)
            self.lib.simulate_markov(p, ct.byref(ct.c_uint(g)), 1)


if __name__ == "__main__":
    unittest.main()
