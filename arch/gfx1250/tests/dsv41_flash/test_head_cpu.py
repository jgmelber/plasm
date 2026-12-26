# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""TP4 shared BF16 vocabulary head tests. CPU only."""

import ctypes as ct
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_index_q_cpu import pack_bf

ROOT = Path(__file__).resolve().parent
V = 32320
D = 5120
TILES = V // 16


class Head(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("x", "w", "out")] + [("rows", ct.c_uint), ("rank", ct.c_uint)]


def keys(scores, ids):
    bits = np.where(scores == 0, np.float32(0), scores).astype(np.float32).view(np.uint32)
    high = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
    return (high.astype(np.uint64) << np.uint64(32)) | (~ids.astype(np.uint32)).astype(np.uint64)


def build(directory, name, source, flags):
    cc = Path(os.environ.get("LLVM_BIN", "/opt/rocm/llvm/bin")) / "clang++"
    output = Path(directory) / (name + ".so")
    subprocess.run(
        [
            cc,
            *flags,
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-psabi",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            ROOT / source,
            "-o",
            output,
        ],
        check=True,
    )
    return ct.CDLL(str(output))


class HeadCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.libs = {}
        for mt in (16, 48):
            for greedy in (True, False):
                flags = ["-DDS_HEAD48"] if mt == 48 else []
                if greedy:
                    flags.append("-DDS_GREEDY")
                lib = build(tmp.name, f"head{mt}_{greedy}", "head_cpu.cpp", flags)
                lib.simulate_head.argtypes = [ct.POINTER(Head), ct.c_void_p, ct.c_uint]
                lib.simulate_head.restype = None
                cls.libs[mt, greedy] = lib
        # Reserve full span while only faulting in the selected tiles.
        cls.raw = np.zeros(V * D + 16, np.uint16)
        i = (-cls.raw.ctypes.data % 32) // 2
        cls.w = cls.raw[i : i + V * D].reshape(V, D)

    def check(self, m, mt, tied=False):
        rng = np.random.default_rng(m + mt)
        x = rng.integers(-8, 9, (m, D)).astype(np.float32) / 8
        xb = pack_bf(x)
        selected = [TILES - 1, 0, 907]
        blocks = np.array([row * TILES + t for row in range((m + mt - 1) // mt) for t in selected], dtype=np.uint32)
        rng.shuffle(blocks)
        top = np.zeros(m + 2, np.uint64)
        top[0] = top[-1] = 211
        output = np.full((m + 2, V), -1.0e6, np.float32)
        expected = output.copy()
        peaks = []
        for t in selected:
            w = rng.integers(-8, 9, (16, D)).astype(np.float32) / 16
            if tied:
                w[:] = 0
            sl = slice(16 * t, 16 * t + 16)
            self.w[sl] = pack_bf(w)
            ref = x @ w.T
            expected[1:-1, sl] = ref
            peaks.append(keys(ref, np.arange(16 * t, 16 * t + 16) + (m % 4) * V))
        for greedy in (False, True):
            out = top if greedy else output
            p = Head(xb.ctypes.data, self.w.ctypes.data, out[1:].ctypes.data, m, m % 4)
            self.libs[mt, greedy].simulate_head(p, blocks.ctypes.data, len(blocks))
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(top[1:-1], np.concatenate(peaks, axis=1).max(axis=1))
        np.testing.assert_array_equal(top[[0, -1]], [211, 211])

        # Reuse the same inputs in reverse order with a separate destination.
        # A larger existing key must survive. A fresh slot must find the winner.
        fresh = np.full(m + 2, np.uint64(211))
        fresh[1:-1] = 0
        fresh[1:-1:2] = keys(np.float32(1e9), np.uint32(1))
        want = np.maximum(fresh[1:-1], top[1:-1])
        reverse = blocks[::-1].copy()
        p = Head(xb.ctypes.data, self.w.ctypes.data, fresh[1:].ctypes.data, m, m % 4)
        self.libs[mt, True].simulate_head(p, reverse.ctypes.data, len(reverse))
        np.testing.assert_array_equal(fresh[1:-1], want)
        np.testing.assert_array_equal(fresh[[0, -1]], [211, 211])

    def test_shapes(self):
        for mt, sizes in ((16, [1, 5, 6, 10, 12, 16, 17]), (48, [17, 24, 48, 49, 80, 96])):
            for m in sizes:
                self.check(m, mt)
            self.check(mt - 1, mt, True)

    def test_invalid(self):
        for (mt, greedy), lib in self.libs.items():
            for rows, rank, group in [(0, 0, 0), (97, 0, 0), (mt, 0, TILES), (5, 4, 0)]:
                if rank == 4 and not greedy:
                    continue
                p = Head(None, None, None, rows, rank)
                lib.simulate_head(p, ct.byref(ct.c_uint(group)), 1)


if __name__ == "__main__":
    unittest.main()
