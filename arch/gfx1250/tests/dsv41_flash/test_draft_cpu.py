# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fused target taps, draft normalization, KV insertion and confidence."""

import ctypes as ct
import tempfile
import unittest

import numpy as np
from golden_math import bf, quant, rms, rotate, rotation_table
from test_head_cpu import D, V, build, pack_bf


def record(name, ptrs, ints):
    fields = [(k, ct.c_void_p) for k in ptrs.split()] + [(k, ct.c_uint) for k in ints.split()]
    return type(name, (ct.Structure,), {"_fields_": fields})


Tap = record("Tap", "s x xs", "m tap")
Norm = record("Norm", "h w x xs", "m zero")
KV = record("KV", "h w rot dest k0 k1 k2 s0 s1 s2", "m cap zero pad")
Conf = record("Conf", "x e w ids out", "batch pad")


def ptr(*a):
    return [v.ctypes.data for v in a]


class DraftCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = build(tmp.name, "draft", "draft_cpu.cpp", [])
        cls.sim = cls.lib.simulate_draft
        cls.sim.argtypes = [ct.c_uint, ct.c_void_p, ct.c_uint]
        cls.sim.restype = None

    def test_taps(self):
        rng = np.random.default_rng(37)
        m = 7
        x = np.full((m, 3 * D), 255, np.uint8)
        xs = np.full((m, 3 * D // 32), 255, np.uint8)
        inp = bf(rng.standard_normal((3, m, 4, D), dtype=np.float32))
        inp[1, 0] = 0
        inp[2, 1] *= np.float32(2.0**-20)
        for t in [2, 0, 1]:
            s = pack_bf(inp[t])
            self.sim(0, ct.byref(Tap(*ptr(s, x, xs), m, t)), m * 10 + 1)
        ref = bf(inp.mean(2)).transpose(1, 0, 2).reshape(m, -1)
        _, data, scales = quant(ref, "window")
        np.testing.assert_array_equal(x, data)
        np.testing.assert_array_equal(xs, scales)

    def test_norm(self):
        rng = np.random.default_rng(140)
        m = 24
        h = rng.standard_normal((m, D), dtype=np.float32)
        h[0] = 0
        w = bf(rng.standard_normal(D, dtype=np.float32))
        wb = pack_bf(w)
        x = np.full(h.shape, 255, np.uint8)
        xs = np.full((m, D // 32), 255, np.uint8)
        _, ref, sc = quant(rms(bf(h), w), "window")
        for reset in (0, 1):
            original = h.copy()
            self.sim(1, ct.byref(Norm(*ptr(h, wb, x, xs), m, reset)), m + 1)
            np.testing.assert_array_equal(h, 0 if reset else original)
            np.testing.assert_array_equal(xs, sc)
            np.testing.assert_array_equal(x, ref)

    def test_context(self):
        m, cap = 19, 140
        rng = np.random.default_rng(141)
        w = bf(rng.standard_normal((3, 512), dtype=np.float32))
        wb = pack_bf(w)
        vals = rng.standard_normal((m, 3, 512), dtype=np.float32)
        pos = np.arange(121, 121 + m, dtype=np.uint32)
        pos[-2:] += 1000000
        dest = (np.arange(m, dtype=np.uint32) + 121) % 128
        rot = rotation_table(pos, False)
        _, ref, sc = quant(rotate(rms(bf(vals), w), pos, False), "window")
        for reset in (0, 1):
            h = vals.copy()
            x = np.full((3, cap, 512), 255, np.uint8)
            xs = np.full((3, cap, 16), 255, np.uint8)
            args = KV(*ptr(h, wb, rot, dest, *x, *xs), m, cap, reset, 0)
            self.sim(2, ct.byref(args), 3 * m + 1)
            np.testing.assert_array_equal(h, 0 if reset else vals)
            saved, scales = np.full_like(x, 255), np.full_like(xs, 255)
            saved[:, dest] = ref.transpose(1, 0, 2)
            scales[:, dest] = sc.transpose(1, 0, 2)
            np.testing.assert_array_equal(x, saved)
            np.testing.assert_array_equal(xs, scales)

    def test_advance(self):
        from advance_cases import advance

        self.assertEqual(advance(self.sim), 234)

    def test_rejected(self):
        m = 6
        x = np.full((3, 1, 512), 255, np.uint8)
        xs = np.full((3, 1, 16), 255, np.uint8)
        dest = np.full(m, 0xFFFFFFFF, np.uint32)
        h = np.ones((m, 3, 512), np.float32)
        args = KV(h.ctypes.data, None, None, dest.ctypes.data, *ptr(*x, *xs), m, 1, 1, 0)
        self.sim(2, ct.byref(args), 3 * m)
        np.testing.assert_array_equal(h, 0)
        np.testing.assert_array_equal(x, 255)
        np.testing.assert_array_equal(xs, 255)

    def test_scores(self):
        rng = np.random.default_rng(42)
        b = 16
        ids = rng.integers(0, 4 * V, (b, 6), dtype=np.uint32)
        ids[:, -1] = 0xFFFFFFFF
        ids[0, 0], ids[-1, 4] = 0, 4 * V - 1
        chosen = ids[:, :5].reshape(-1)
        h = rng.integers(-9, 10, (5 * b, D)).astype(np.float32) / 8
        w = rng.integers(-9, 10, D + 256).astype(np.float32) / 16
        e = np.zeros((4 * V, 256), np.uint16)
        e[chosen] = pack_bf(rng.integers(-9, 10, (5 * b, 256)).astype(np.float32) / 16)
        hb, wb = pack_bf(h), pack_bf(w)
        out = np.full(5 * b + 1, -1.0e8, np.float32)
        self.sim(3, ct.byref(Conf(*ptr(hb, e, wb, ids, out), b, 0)), 5 * b + 1)
        emb = (e[chosen].astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(out[:-1], np.concatenate([h, emb], axis=1) @ w)
        assert out[-1] == -1.0e8


if __name__ == "__main__":
    unittest.main()
