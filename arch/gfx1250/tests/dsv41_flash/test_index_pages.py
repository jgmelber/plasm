# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU-only checks for Plasm's 16-token full page to H32 index mapping."""

import ctypes as ct
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

U32 = ct.c_uint32
UP = ct.POINTER(U32)
BP = ct.POINTER(ct.c_uint8)
ROOT = Path(__file__).resolve().parents[2] / "engines" / "dsv41_flash"


class View(ct.Structure):
    _fields_ = [("pids", UP), ("pages", U32), ("capacity", U32), ("keys", U32), ("ratio", U32)]


def ptr(x, kind=UP):
    return x.ctypes.data_as(kind)


def view(ids, n, ratio, capacity):
    result = View(ptr(ids), len(ids), capacity, n, ratio)
    result._ids = ids  # Keep the NumPy owner alive across calls through ctypes.
    return result


class Mapping:
    def __init__(self, directory):
        so = Path(directory) / "index.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffreestanding",
                "-std=c11",
                "-fPIC",
                "-shared",
                str(ROOT / "dsv41_index.c"),
                "-o",
                str(so),
            ],
            check=True,
        )
        self.lib = ct.CDLL(str(so))
        self.full = self.lib.dsv41_index_tiles
        self.full.argtypes = [ct.POINTER(View), U32, U32, UP, BP]
        self.candidates = self.lib.dsv41_index_candidates
        self.candidates.argtypes = [ct.POINTER(View), UP, U32, UP]

    def tiles(self, v, first=0, count=None):
        count = (v.keys + 63) // 64 - first if count is None else count
        out = np.full((count, 8), -1 & 0xFFFFFFFF, np.uint32)
        flags = np.full(count, 255, np.uint8)
        if self.full(ct.byref(v), first, count, ptr(out), ptr(flags, BP)):
            raise ValueError("invalid page range")
        return out, flags

    def gather(self, v, blocks):
        blocks = np.ascontiguousarray(blocks, dtype=np.uint32)
        out = np.full(((len(blocks) + 7) // 8, 8), 0xFFFFFFFF, np.uint32)
        if self.candidates(ct.byref(v), ptr(blocks), len(blocks), ptr(out)):
            raise ValueError("invalid candidate range")
        return out


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.m = Mapping(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full(self):
        for ratio in (1, 2):
            for n in list(range(139)) + [511, 512, 513, 1025, 16383, 16384, 16385, 131078, 1048576 // ratio]:
                pages = (n * ratio + 15) // 16
                for random in (False, True):
                    ids = np.arange(7, pages + 7, dtype=np.uint32)
                    if random:
                        np.random.default_rng(17).shuffle(ids)
                    v = view(ids, n, ratio, pages + 7)
                    actual, linear = self.m.tiles(v)
                    key = np.arange(0, n, 8, dtype=np.int64)
                    expect = (ids[key * ratio // 16].astype(np.int64) * (16 // ratio) + key % (16 // ratio)) // 8
                    np.testing.assert_array_equal(actual.ravel()[: len(key)], expect)
                    if len(key) % 8:
                        np.testing.assert_array_equal(actual[-1, len(key) % 8 :], actual[-1, 0])
                    direct = (np.diff(actual.astype(np.int64), axis=1) == 1).all(axis=1)
                    if n % 64:
                        direct[-1] = False
                    np.testing.assert_array_equal(linear, direct)
                    if len(actual):
                        a, b = self.m.tiles(v, len(actual) - 1, 1)
                        np.testing.assert_array_equal(actual[-1:], a)
                        np.testing.assert_array_equal(linear[-1:], b)

    def test_candidates(self):
        rng = np.random.default_rng(10)
        ids = rng.permutation(3000).astype(np.uint32)
        for n in (0, 1, 9, 16, 17, 63, 64, 65, 128, 16383, 16384, 16385, 48000):
            blocks = rng.choice((n + 7) // 8, min((n + 7) // 8, 2048), replace=False)
            actual = self.m.gather(view(ids, n, 1, len(ids)), blocks)
            np.testing.assert_array_equal(actual.ravel()[: len(blocks)], ids[blocks // 2] * 2 + (blocks % 2))
            if len(blocks) % 8:
                np.testing.assert_array_equal(actual[-1, len(blocks) % 8 :], actual[-1, 0])

    def test_64bit_offsets(self):
        ids = np.arange(25000000, 25000008, dtype=np.uint32)
        for r in (1, 2):
            x, flags = self.m.tiles(view(ids, 64, r, 30000000))
            self.assertEqual(int(x[0, 0]) * 512, 25000000 * 16 // r * 64)
            self.assertGreater(int(x[0, 0]) * 512, 2**32)
            self.assertTrue(flags[0])

    def test_row_id_limit(self):
        for r in (1, 2):
            cap = 1 << (27 + r)
            ids = np.array([cap - 1], np.uint32)
            tiles, _ = self.m.tiles(view(ids, 16 // r, r, cap))
            self.assertEqual(int(tiles[0, 2 // r - 1]), (1 << 29) - 1)
            with self.assertRaises(ValueError):
                self.m.tiles(view(ids, 16 // r, r, cap + 1))

    def test_reject(self):
        ids = np.array([0, 1, 0xFFFFFFFF, 3], np.uint32)
        with self.assertRaises(ValueError):
            self.m.tiles(view(ids, 64, 1, 4))
        with self.assertRaises(ValueError):
            self.m.tiles(view(ids, 33, 2, 4))
        with self.assertRaises(ValueError):
            self.m.tiles(view(ids, 32, 3, 4))
        with self.assertRaises(ValueError):
            self.m.tiles(view(ids, 1, 1, 4), 1, 1)
        with self.assertRaises(ValueError):
            self.m.gather(view(ids, 16, 1, 4), [2])
        with self.assertRaises(ValueError):
            self.m.gather(view(ids, 48, 1, 4), [4])
        with self.assertRaises(ValueError):
            self.m.gather(view(ids, 8, 2, 4), [0])
        # Stale tail pages and unused pid slots must not participate.
        np.testing.assert_array_equal(self.m.tiles(view(ids, 16, 1, 4))[0], [[0, 1, 0, 0, 0, 0, 0, 0]])


if __name__ == "__main__":
    unittest.main()
