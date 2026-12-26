# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
import ctypes as ct
from pathlib import Path

import numpy as np
from advance_cases import advance

D, V = 5120, 32320


class Head(ct.Structure):
    _fields_ = [(s, ct.c_void_p) for s in ["x", "w", "out"]] + [("rows", ct.c_uint), ("rank", ct.c_uint)]


class Markov(ct.Structure):
    _fields_ = [(s, ct.c_void_p) for s in ["ids", "e", "w", "logits", "top"]] + [
        (s, ct.c_uint) for s in ["batch", "step", "rank", "reserved"]
    ]


class Conf(ct.Structure):
    _fields_ = [(s, ct.c_void_p) for s in ["x", "e", "w", "ids", "out"]] + [("batch", ct.c_uint), ("pad", ct.c_uint)]


def ptr(*seq):
    return [s.ctypes.data for s in seq]


def aligned(a):
    buf = np.empty(a.size + 32, a.dtype)
    i = (-buf.ctypes.data % 32) // a.itemsize
    v = buf[i : i + a.size].reshape(a.shape)
    v[:] = a
    return v


def bf(x):
    return aligned((x.view(np.uint32) >> 16).astype(np.uint16))


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    if not np.array_equal(a, b):
        np.testing.assert_array_equal(a, b)


def lib(stem, v):
    return ct.CDLL(str(Path("build", stem + "_" + v + ".so").resolve()))


def keys(z, ids):
    bits = np.where(z == 0, np.float32(0), z).astype(np.float32).view(np.uint32)
    high = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
    return (high.astype(np.uint64) << np.uint64(32)) | (~ids.astype(np.uint32)).astype(np.uint64)


def test_advance(sim, batches):
    sim.argtypes = [ct.c_uint, ct.c_void_p, ct.c_uint]
    sim.restype = None
    print("advance maps verified", advance(sim, batches))


def test_scores(sim, b):
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 4 * V, (b, 6), dtype=np.uint32)
    ids[:, -1] = 0xFFFFFFFF
    ids[0, 0], ids[-1, 4] = 0, 4 * V - 1
    chosen = ids[:, :5].reshape(-1)
    h = rng.integers(-9, 10, (5 * b, D), dtype=np.int16).astype(np.float32) / 8
    w = rng.integers(-9, 10, D + 256).astype(np.float32) / 16
    e = np.zeros((4 * V, 256), np.uint16)
    e[chosen] = bf(rng.integers(-9, 10, (5 * b, 256)).astype(np.float32) / 16)
    hb, wb = bf(h), bf(w)
    out = np.full(5 * b + 1, -1.0e8, np.float32)
    sim(3, ct.byref(Conf(*ptr(hb, e, wb, ids, out), b, 0)), 5 * b + 1)
    emb = (e[chosen].astype(np.uint32) << 16).view(np.float32)
    exact(out[:-1], np.concatenate([h, emb], axis=1) @ w)
    assert out[-1] == -1.0e8


def test_head(sim, b):
    m = b * 5
    rng = np.random.default_rng(700 + m)
    sim.argtypes = [ct.POINTER(Head), ct.c_void_p, ct.c_uint]
    sim.restype = None
    x = rng.integers(-8, 9, (m, D), dtype=np.int16).astype(np.float32) / 8
    xb = bf(x)
    raw = np.zeros(V * D + 16, np.uint16)
    i = (-raw.ctypes.data % 32) // 2
    w = raw[i : i + V * D].reshape(V, D)
    sel = [0, 1023, 2019]
    groups = np.array([2020 * i + t for i in range((m + 47) // 48) for t in sel], np.uint32)
    rng.shuffle(groups)
    out = np.full((m + 2, V), -1e6, np.float32)
    ref = out.copy()
    for t in sel:
        v = rng.integers(-8, 9, (16, D)).astype(np.float32) / 16
        sl = slice(t * 16, t * 16 + 16)
        w[sl] = bf(v)
        ref[1:-1, sl] = x @ v.T
    sim(Head(*ptr(xb, w, out[1:]), m, 0), groups.ctypes.data, len(groups))
    exact(out, ref)


def test_embed(sim, b):
    sim.argtypes = [ct.POINTER(Head)]
    sim.restype = None
    rng = np.random.default_rng(773 + b)
    ids = rng.integers(0, V * 4, size=b * 6, dtype=np.uint32)
    ids[0], ids[6], ids[-6] = 0, V, 4 * V - 1
    toks = np.full(5 * b, 128799, np.uint32)
    toks[::5] = ids[::6]
    raw = np.zeros(V * D + 16, np.uint16)
    i = (-raw.ctypes.data % 32) // 2
    w = raw[i : i + V * D].reshape(V, D)
    for r in range(4):
        local = (toks % V).astype(np.int64)
        w[local] = bf(rng.integers(-9, 10, (len(toks), D), dtype=np.int16).astype(np.float32))
        out = aligned(np.full((len(toks) + 1, D), np.nan, np.float32))
        sim(Head(*ptr(ids, w, out), len(toks), 4 + r))
        ref = (w[local].astype(np.uint32) << 16).view(np.float32)
        ref[toks // V != r] = 0
        exact(out[:-1], ref)
        assert np.isnan(out[-1]).all()


def test_markov(sim, batch, full=False):
    sim.argtypes = [ct.POINTER(Markov), ct.c_void_p, ct.c_uint]
    sim.restype = None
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
    blocks = np.concatenate([blocks + 253 * t for t in range((batch + 15) // 16)]).astype(np.uint32)
    eb = np.zeros((V * 4 * 256 + 16), np.uint16)
    i = (-eb.ctypes.data % 32) // 2
    e = eb[i : i + 4 * V * 256].reshape(4 * V, 256)
    w = [bf(np.zeros((V, 256), np.float32)) for _ in range(4)]
    logits, expected = [], []
    for rank in range(4):
        w[rank][cols] = bf(rng.integers(-12, 13, (n, 256)).astype(np.float32) / 4)
        z = aligned(rng.integers(-127, 128, (batch, 5, V), dtype=np.int16).astype(np.float32) / 4)
        logits.append(z)
        expected.append(z.copy())
    for step in range(5):
        prev = ids[:, step]
        e[prev] = bf(rng.integers(-8, 9, (batch, 256)).astype(np.float32) / 4)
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
            sim(args, blocks.ctypes.data, len(blocks))
            exact(expected[rank], logits[rank])
            winner = keys(score[:, cols], cols + rank * V).max(axis=1)
            exact(winner, top[:-1])
            assert top[-1] == 77
            global_keys.append(top[:-1])
        ids[:, step + 1] = ~np.max(global_keys, axis=0).astype(np.uint32)
    assert ids[0, 5] == min(cols)


if __name__ == "__main__":
    for variant in ("ref", "big"):
        d, h, k = [lib(s, variant) for s in ("draft", "head", "markov")]
        print(variant)
        test_markov(k.simulate_markov, 1, full=True)
        test_advance(
            d.simulate_draft, [16] * 4 if variant == "ref" else [16] * 4 + [17] * 4 + [169] * 4 + [170] * 4 + [192] * 4
        )
        for n in [16] if variant == "ref" else [16, 17, 170, 192]:
            print("batch", n, flush=True)
            test_scores(d.simulate_draft, n)
            print("confidence pass")
            test_embed(k.simulate_embed, n)
            print("embed pass")
            test_head(h.simulate_head, n)
            print("head pass")
            test_markov(k.simulate_markov, n)
            print("Markov TP4 x 5 rounds pass")
    print("P2_CPU_OK")
