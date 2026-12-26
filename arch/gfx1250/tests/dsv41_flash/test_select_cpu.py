# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Exercise the actual gfx1250 selection algorithm on a single CPU thread."""

import ctypes as ct
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from golden_math import candidate_mask, select

U = ct.c_uint32
P = ct.c_void_p
WIDE = os.environ.get("DSV41_SELECT_WIDE") == "1"
TILE = 16384 if WIDE else 8192
BLOCKS, LIFT = 1, 2


class Job(ct.Structure):
    _fields_ = [(s, P) for s in ("scores", "ids", "values_out", "ids_out", "groups_out", "pids")] + [
        (s, U) for s in ("n", "k", "flags", "reserved")
    ]


def ptr(a):
    return a.ctypes.data if a is not None else None


def compile_cpu(folder):
    src = Path(__file__).resolve().with_name("select_cpu.cpp")
    lib = Path(folder) / "select.so"
    flags = ["-DDSV41_SELECT_WIDE"] if WIDE else []
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            *flags,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-pragmas",
            "-fPIC",
            "-shared",
            src,
            "-o",
            lib,
        ],
        check=True,
    )
    run = ct.CDLL(str(lib)).select_cpu
    run.argtypes = [ct.POINTER(Job), U, U, U, U]
    run.restype = None
    return run


def tree(run, scores, ids=None, k=512, flags=0, pids=None, salt=7, from_maxima=False):
    """Mirror the ordered prefix of each stage. Only the last tile may be short."""
    scores = np.ascontiguousarray(scores, np.float32)
    assert not (flags & LIFT) or (ids is not None and len(ids) * 8 >= len(scores))
    assert flags != BLOCKS or k == 2048
    assert k in (512, 2048)
    if flags & BLOCKS and not from_maxima:
        scores = np.pad(scores, (0, -len(scores) % 8), constant_values=-np.inf).reshape(-1, 8).max(1)
    depth = 0
    while True:
        n = len(scores)
        tiles = max(1, (n + TILE - 1) // TILE)
        shift = (tiles - 1).bit_length()
        root = tiles == 1
        out = np.full(tiles * k + 8, -17, np.int32)
        values = np.full_like(out, np.nan, dtype=np.float32)
        groups = np.full_like(out, -3) if root and pids is not None else None
        padded = np.pad(scores, (0, -n % 4), constant_values=np.nan)
        assert padded.ctypes.data % 16 == 0
        job = Job(ptr(padded), ptr(ids), ptr(values), ptr(out), ptr(groups), ptr(pids), len(scores), k, flags, 0)
        run(ct.byref(job), shift, (1 << shift) - 1, 1 << shift, salt)
        used = (tiles - 1) * k + min(k, n - (tiles - 1) * TILE)
        assert np.all(out[used:-8] == -1) and np.isneginf(values[used:-8]).all()
        assert (out[-8:] == -17).all() and np.isnan(values[-8:]).all()
        assert (out[:used] >= 0).all() and (np.diff(out[:used]) > 0).all()
        assert np.isfinite(values[:used]).all() or (k == 2048 and np.isposinf(values[used - 1]))
        if root:
            if groups is not None:
                assert (groups[-8:] == -3).all()
                groups = groups[:k]
            return out[:used], values[:used], groups, depth + 1
        scores, ids, flags = values[:used], out[:used], 0
        depth += 1
        assert depth < 4


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_cpu = staticmethod(compile_cpu(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def dense(self, s, salt):
        actual, values, _, levels = tree(self.run_cpu, s, salt=salt)
        wanted = np.sort(select(s, 512))
        np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(values, s[wanted])
        if len(s) == 1048576:
            self.assertEqual(levels, 3)

    def test_sizes(self):
        rng = np.random.default_rng(12)
        for n in [0, 1, 31, 32, 511, 512, 513, 8191, 8192, 8193, 16383, 16384, 16385, 131072, 1048576]:
            self.dense(rng.standard_normal(n, dtype=np.float32), n % 13)

    def test_ties(self):
        for n in [513, 8192, 8193, 24579]:
            s = np.zeros(n, np.float32)
            s[::2] = -0.0
            self.dense(s, 11)
            s[::97] = 1
            s[::11] = -1
            self.dense(s, 3)
            s.fill(-np.finfo("f").max)
            s[-1] = np.finfo("f").max
            self.dense(s, 29)

    def test_blocks_then_reindex(self):
        rng = np.random.default_rng(396)
        for n in [0, 1, 7, 8, 511, 512, 513, 16384, 16385, 65535, 65537, 131078, 1048576]:
            s = rng.integers(-10, 11, n).astype(np.float32)
            if n:
                s[(n - 1) // 8 * 8 :] = -100  # force newest even if every older block ranks higher
            pids = rng.permutation((n + 15) // 16).astype(np.uint32)
            ids, values, groups, levels = tree(self.run_cpu, s, k=2048, flags=BLOCKS, pids=pids)
            mask = candidate_mask(s)
            expected = np.flatnonzero(mask[::8])
            np.testing.assert_array_equal(ids, expected)
            if n:
                maxima = np.pad(s, (0, -n % 8), constant_values=-np.inf).reshape(-1, 8).max(1)
                maxima[-1] = np.inf
                np.testing.assert_array_equal(values, maxima[expected])
                np.testing.assert_array_equal(groups[: len(ids)], 2 * pids[ids // 2] + (ids & 1))
                np.testing.assert_array_equal(groups[len(ids) :], 2 * pids[0])
            if n == 1048576:
                self.assertEqual(levels, 2 if WIDE else 3)
            other = rng.integers(-51, 51, n).astype(np.float32)
            winners, scores, _, _ = tree(self.run_cpu, other[mask], ids, flags=LIFT)
            np.testing.assert_array_equal(winners, np.sort(select(np.where(mask, other, -np.inf), 512)))
            np.testing.assert_array_equal(scores, other[winners])

    def test_multiple_rows_no_values(self):
        rng = np.random.default_rng(444)
        src = [rng.standard_normal(n, dtype=np.float32) for n in (512, 4097, 0, 8000)]
        out = np.full((len(src), 512), -7, np.int32)
        padded = [np.pad(s, (0, -len(s) % 4), constant_values=np.nan) for s in src]
        jobs = (Job * len(src))(
            *(Job(ptr(padded[j]), None, None, ptr(out[j]), None, None, len(s), 512, 0, 0) for j, s in enumerate(src))
        )
        self.run_cpu(jobs, 0, 0, len(src), 17)
        for s, row in zip(src, out):
            n = min(512, len(s))
            np.testing.assert_array_equal(row[:n], np.sort(select(s, 512)))
            self.assertTrue(np.all(row[n:] == -1))


if __name__ == "__main__":
    unittest.main()
