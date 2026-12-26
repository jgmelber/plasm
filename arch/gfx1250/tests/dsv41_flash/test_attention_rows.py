# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Exercise the OPUS row-list handoff from physical full and SWA pages."""

import ctypes as ct
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from golden_math import select
from test_index_pages import ROOT
from test_select_cpu import LIFT, Job, P, U, compile_cpu, ptr

PHYSICAL = 4
RATIO2 = 8


class Run(ct.Structure):
    _fields_ = [("swa_pids", P)] + [(s, U) for s in ("first_page", "pages", "capacity", "position", "rows", "ratio")]


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "rows.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-ffreestanding",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                ROOT / "dsv41_attention_rows.c",
                "-o",
                path,
            ],
            check=True,
        )
        rows = ct.CDLL(str(path)).dsv41_attention_rows
        rows.argtypes = [ct.POINTER(Run), U, U, U, U, P, P, P, P]
        rows.restype = ct.c_int
        cls.map_rows = staticmethod(rows)
        cls.select_cpu = staticmethod(compile_cpu(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_paged_attention(self):
        rng = np.random.default_rng(8873)
        requests = []
        owners = []
        expected = []
        for ratio in [0, 1, 2]:
            for pos, n in [(0, 6), (122, 11), (127, 6), (511, 6), (1021, 6), (4093, 6), (1048570, 6)]:
                first = max(pos - 127, 0) // 16
                pages = (pos + n + 15) // 16 - first
                pids = rng.permutation(pages + 11).astype(np.uint32)[:pages]
                owners.append(pids)
                requests.append(Run(ptr(pids), first, len(pids), pages + 11, pos, n, ratio))
                for i in range(pos, pos + n):
                    t = np.arange(max(0, i - 127), i + 1)
                    window = pids[t // 16 - first] * 16 + t % 16
                    keys = (i + 1) // ratio if ratio else 0
                    expected.append((window, keys, ratio))
        requests = (Run * len(requests))(*requests)
        n = len(expected)
        prefix = np.full(n + 2, -7, np.int32)
        extend = prefix.copy()
        ends = np.full(n + 1, -8, np.int32)
        nnz = sum(len(x[0]) for x in expected)
        idx = np.full(nnz + 3, -19, np.int32)
        self.assertEqual(
            self.map_rows(requests, len(requests), n, 512 * n, nnz, ptr(prefix), ptr(extend), ptr(idx), ptr(ends)), n
        )
        self.assertTrue(prefix[-1] == extend[-1] == -7 and ends[-1] == -8)
        self.assertTrue(prefix[0] == extend[0] == 0 and extend[n] == nnz and (idx[nnz:] == -19).all())
        full = rng.permutation(65536).astype(np.uint32)
        out = np.full(prefix[n] + 5, -97, np.int32)
        for j, (window, keys, ratio) in enumerate(expected):
            self.assertEqual(ends[j], keys)
            np.testing.assert_array_equal(idx[extend[j] : extend[j + 1]], window)
            start, stop = prefix[j : j + 2]
            self.assertEqual(stop - start, min(keys, 512))
            if not ratio:
                continue
            # Emulate an ordered merge input on long rows.
            logical = np.sort(rng.choice(keys, size=min(720, keys), replace=False)).astype(np.int32)
            scores = rng.integers(-9, 10, len(logical)).astype(np.float32)
            padded = np.pad(scores, (0, -len(scores) % 4), constant_values=np.nan)
            ids = None if keys <= 512 else logical
            job = Job(
                ptr(padded) if keys > 512 else None,
                ptr(ids),
                None,
                None,
                ptr(out[start:]),
                ptr(full),
                len(scores),
                512,
                PHYSICAL | (RATIO2 if ratio == 2 else 0),
                0,
            )
            self.select_cpu(ct.byref(job), 0, 0, 1, j)
            winners = np.sort(logical[select(scores, 512)])
            r = 16 // ratio
            np.testing.assert_array_equal(out[start:stop], full[winners // r] * r + winners % r)
            self.assertEqual(out[stop], -97)
        self.assertTrue((out[: prefix[n]] >= 0).all() and (out[prefix[n] :] == -97).all())

    def test_candidate_lift(self):
        rng = np.random.default_rng(902)
        blocks = np.sort(rng.choice(120000, 100, replace=False)).astype(np.uint32)
        n = 797
        scores = rng.standard_normal(n + 3, dtype=np.float32)
        ids = np.full(512, -1, np.int32)
        pids = rng.permutation(65536).astype(np.uint32)
        output = np.full(515, -1, np.int32)
        job = Job(ptr(scores), ptr(blocks), None, ptr(ids), ptr(output), ptr(pids), n, 512, LIFT | PHYSICAL, 0)
        self.select_cpu(ct.byref(job), 0, 0, 1, 4)
        wanted = np.sort(select(scores[:n], 512))
        positions = blocks[wanted // 8] * 8 + wanted % 8
        np.testing.assert_array_equal(ids, positions)
        np.testing.assert_array_equal(output[:512], pids[positions // 16] * 16 + positions % 16)
        self.assertTrue((output[512:] == -1).all())

    def test_reject(self):
        idx = np.zeros(130, np.int32)
        p = np.zeros(2, np.int32)
        w = p.copy()
        ends = p.copy()

        def rows(run, n=1, k=512, m=128):
            return self.map_rows(ct.byref(run), 1, n, k, m, ptr(p), ptr(w), ptr(idx), ptr(ends))

        ids = np.arange(9, dtype=np.uint32)
        a = Run(ptr(ids), 0, 9, 9, 128, 1, 1)
        self.assertEqual(rows(a), 1)
        self.assertEqual(rows(a, n=0), -1)
        self.assertEqual(rows(a, k=128), -1)
        self.assertEqual(rows(a, m=127), -1)
        a.pages = 8
        self.assertEqual(rows(a), -1)
        a.pages = 9
        ids[3] = 0xFFFFFFFF
        self.assertEqual(rows(a), -1)
        ids[3] = 3
        a.position = 0xFFFFFFFF
        self.assertEqual(rows(a), -1)
        a.position = 128
        a.ratio = 3
        self.assertEqual(rows(a), -1)
        self.assertEqual(self.map_rows(None, 0, 0, 0, 0, ptr(p), ptr(w), None, None), 0)


if __name__ == "__main__":
    unittest.main()
