# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fast CPU checks. The full-width smoke test is in exercise.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture import Fixture, Trace
from golden import Cache, Golden, shifted_indices, validate_layers, window_indices, window_rows
from golden_math import (
    FP4,
    FP8,
    bf,
    candidate_mask,
    dot_rows,
    encode,
    engram_params,
    ngrams,
    quant,
    rotate,
    route,
    sparse,
    split_mix,
)

eq = np.testing.assert_array_equal
near = np.testing.assert_allclose


class MathTests(unittest.TestCase):
    def test_bf_round_even(self):
        eq(bf([1 + 1 / 256, 1 + 3 / 256, -1 - 1 / 256]), [1, 1 + 1 / 64, -1])

    def test_codes(self):
        for table, sign in ((FP4, 8), (FP8, 128)):
            eq(encode(table, table), np.arange(len(table)))
            eq(encode(-table, table), np.arange(len(table)) + sign)
            mids = (table[:-1] + table[1:]) * 0.5
            eq(encode(mids, table), 2 * ((np.arange(len(mids)) + 1) // 2))
            eq(encode([450, -450], table), [len(table) - 1, sign + len(table) - 1])
        self.assertEqual(FP8[-1], 448.0)
        self.assertEqual(FP8[1], 1 / 512)

    def test_group_scales_and_packing(self):
        x = np.tile(np.r_[FP4, -FP4], 2)
        y, c, s = quant(x, "index")
        eq(s, [127])
        eq(c[:8], [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
        eq(y, x)
        y, c, s = quant(x, "latent")
        eq(s, [56, 56])
        eq(y, x)
        eq(quant(x * 0, "latent")[2], [1, 1])
        eq(quant(x * 0, "index")[2], [1])
        eq(quant(np.full(64, 448.0, np.float32), "window")[2], [127, 127])
        eq(quant(np.full(32, 449.0, np.float32), "window")[2], [128])

    def test_rotate(self):
        a = bf(Fixture().rand("q", (3, 2, 128), 0.2))
        for comp in (True, False):
            pos = np.array([0, 127, 65536])
            b = rotate(a, pos, comp)
            eq(b[0], a[0])
            eq(b[..., :64], a[..., :64])
            near(rotate(b, pos, comp, True), a, atol=0.003)

    def test_candidates(self):
        v = np.arange(16385, dtype=np.float32)
        v[-1] = -1000
        keep = candidate_mask(v)
        eq(keep[:8], False)
        eq(keep[8:], True)
        self.assertEqual(len(candidate_mask(v[:0])), 0)

    def test_route(self):
        ids, p = route(np.zeros((1, 5), np.float32), np.array([0, 86, 0, 0, 12]), 2)
        eq(ids, [[1, 4]])
        near(p, [[0.75, 0.75]], rtol=1e-6)

    def test_hc(self):
        pre, post, c = split_mix(np.zeros((1, 24), np.float32), np.ones(3, np.float32), np.zeros(24, np.float32))
        near(c, 0.25, atol=1e-6)
        near(post, 1)
        near(pre, 0.500001)
        g = Golden()
        h = np.arange(8, dtype=np.float32).reshape(1, 4, 2)
        eq(g.collapse("in", h, np.array([[0, 1, 0, 0]], np.float32)), h[:, 1])
        comb = np.eye(4, dtype=np.float32)[[1, 2, 3, 0]][None]
        eq(g.post("out", h, np.zeros((1, 2)), post, comb), h[:, [3, 0, 1, 2]])

    def test_online_sparse(self):
        f = Fixture()
        q = bf(f.rand("q", (4, 512), 0.3))
        kv = bf(f.rand("kv", (136, 512), 0.5))
        sink = np.zeros(4, np.float32)
        mask = np.arange(136) % 3 != 0
        logits = q.astype(np.float64) @ kv[mask].T / (512**0.5)
        p = np.exp(logits)
        expected = p @ kv[mask] / (1 + p.sum(-1, keepdims=True))
        near(sparse(q, kv, sink, mask), expected, atol=0.001)
        eq(sparse(q, kv, sink, ~np.ones(136, bool)), 0)
        eq(sparse(q, kv[:0], sink), 0)
        eq(sparse(q * 0, np.ones((1, 512), np.float32), sink), 0.5)

    def test_engram(self):
        for i, size in ((1, 384006168), (14, 384016682)):
            primes, offsets, mul = engram_params(i)
            self.assertEqual(primes.sum(), size)
            t = [1, 62, -1, 7, 23, 17, 18]
            y = ngrams(i, [], t, 2)
            eq(y[3:], ngrams(i, [], t[3:], 2))
            eq(y[4:], ngrams(i, t[:4], t[4:], 2))
            acc = 0
            for j, v in enumerate((18, 17, 23, 7)):
                acc ^= int(mul[j]) * v
                if j:
                    sl = slice(8 * (j - 1), 8 * j)
                    eq(y[-1, sl], acc % primes[sl] + offsets[sl])


class OperatorTests(unittest.TestCase):
    def test_window(self):
        x = np.arange(300)[:, None]
        tail, views = window_rows(x[:128], x[128:])
        eq(tail, x[-128:])
        for i, row in enumerate(views):
            eq(row, x[i + 1 : i + 129])

    def test_indices(self):
        eq(window_indices(0, 4, 1), [0, 1, -1, -1])
        eq(window_indices(0, 130, 129), np.arange(2, 130))
        eq(window_indices(70, 1, 0), np.r_[np.full(57, -1), np.arange(71)])
        eq(window_indices(127, 1, 0), np.arange(128))
        eq(window_indices(128, 1, 0), np.r_[np.arange(1, 128), 0])
        eq(shifted_indices(0, 4, np.array([0]), 2), [4, -1])
        eq(shifted_indices(7, 1, np.array([0, 1, 2, 3]), 4), [128, 129, 130, 131])
        eq(shifted_indices(0, 255, np.array([0]), 3), [255, -1, -1])

    def test_first_position(self):
        m = Golden()
        shared = {}
        m.index(2, None, None, np.array([0]), Cache(), shared)
        self.assertEqual(m.trace.count, 0)
        self.assertEqual(shared["owner"], 2)
        eq(shared["ids"][0], np.empty(0, np.int32))

    def test_tp4_slices(self):
        f = Fixture()
        x = bf(f.rand("x", (2, 128)))
        for kind in ("fp4", "fp8"):
            w = f.linear("w", x, 2304, kind)
            eq(w, f.linear("w", x, 2304, kind, "column"))
            parts = f.linear("d", w, 32, kind, "partial")
            self.assertEqual(parts.shape, (4, 2, 32))
            eq(bf(parts.sum(0)), f.linear("d", w, 32, kind, "row"))

    def test_draft_ring(self):
        from draft import DraftCache, draft_ids

        s = DraftCache()
        rows = np.broadcast_to(np.arange(131)[:, None], (131, 512))
        ring = s.append(40, rows[:130])
        eq(ring[:, 0], np.r_[128, 129, np.arange(2, 128)])
        s.position = 130
        eq(s.append(40, rows[130:])[:, 0], np.r_[128, 129, 130, np.arange(3, 128)])
        eq(draft_ids(11), [11, 128799, 128799, 128799, 128799])

    def test_sources(self):
        validate_layers((0, 1, 2, 3, 8, 14, 20, 21, 24, 25))
        for layers in ((0, 3), (2, 8, 15), (20, 25), (2, 24), (2, 2), ()):
            with self.assertRaises(ValueError):
                validate_layers(layers)

    def test_compress(self):
        a, b = Cache(), Cache()
        g = Golden()
        x = bf(g.rand("x", (5, 64)))
        g.compress(2, x, np.arange(5), a)
        for j in range(5):
            g.compress(2, x[j : j + 1], np.array([j]), b)
            self.assertEqual(2 in b.partial, j % 2 == 0)
        eq(a.main[2], b.main[2])
        eq(a.keys[2], b.keys[2])
        eq(a.partial[2], b.partial[2])

    def test_tiled_tp(self):
        f = Fixture()
        x = bf(f.rand("x", (3, 128)))
        for kind in ("fp4", "fp8", "bf16"):
            a = f.linear("w", x, 2048, kind, "column")
            eq(a, f.linear("w", x, 2048, kind))
            eq(a[2:], f.linear("w", x[2:], 2048, kind, "column"))
        b = f.linear("r", x, 32, "bf16", "row")
        w = f.weight_tile("r", 128, 32, 0, "bf16")[0]
        expected = bf(sum(bf(dot_rows(xx, ww)) for xx, ww in zip(np.split(x, 4, 1), np.split(w, 4, 1))))
        eq(b, expected)

    def test_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            f = Fixture(trace=Trace(root, "^sample", True))
            x = np.ones((2, 128), np.float32)
            y = f.linear("sample", x, 64, "fp4")
            f.trace("ignore", key=x)
            records = [json.loads(row) for row in (root / "index.jsonl").read_text().splitlines()]
            self.assertEqual([r["name"] for r in records], ["sample.A", "sample.W0", "sample"])
            with np.load(root / records[1]["file"]) as w:
                self.assertEqual(w["codes"].shape, (64, 64))
                self.assertEqual(w["scales"].shape, (64, 4))
            with np.load(root / records[2]["file"]) as data:
                eq(data["y"], y)


if __name__ == "__main__":
    unittest.main()
