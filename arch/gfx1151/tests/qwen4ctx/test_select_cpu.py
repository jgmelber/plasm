#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_select_cpu.py - CPU-only checks of the QSA selection references and of the kernels' algorithms.

Runs anywhere (stdlib). Checks:
  1. bitonic: the kernel's form (k_qsa_topk mode 1: values carried with indices, the swap masks as coded)
     equals ref_select.bitonic_llama (argsort.cu transliteration) step for step, incl. padding to pow2,
     -inf columns and exact ties; the non-padding output is sorted descending.
  2. radix: ref_select.radix_llama (top-k.cu, all ncols columns incl. -inf) equals sort by (key desc, col asc),
     and the kernel's form (mode 2: only c < nv, per-wave segments, [bin][lane] histograms, wave-0 bin choice
     by candidate/suffix sums, gather slot G + min(T, rank)) gives the same threshold, rank and ids.
  3. dense rows (nv <= 512) give mode 0; the 512/513 boundary.
  4. scores: the f32 emulation of k_qsa_score stays inside score_ref's bound; -0 never appears.
  5. check_select.check on a synthetic dump (kernel emulation) passes, and its --plant corruption fails.
  6. planted bugs (bitonic <=, radix highest-column ties, wrong slot, missing relu) are each caught."""

import math
import os
import random
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_select
import qsa_dump
from qsa_common import IDX_SCALE, f16, f32, ncols_of, nv_of
from ref_select import (
    NEG_INF,
    TOPB,
    bitonic_llama,
    okey,
    radix_llama,
    row_values,
    score_ref,
    select_ref,
)

FAILS = []


def expect(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


# ---------------------------------------------------------------- kernel emulations
def bitonic_kernel(x, ncols, buggy=False):
    """k_qsa_topk .Lbitonic: IDX/VAL arrays swapped together, swap masks as in the asm"""
    pad = 1
    while pad < ncols:
        pad <<= 1
    idx = list(range(1024))
    val = [x[t] if t < ncols else NEG_INF for t in range(1024)]
    k = 2
    while k <= pad:
        j = k >> 1
        while j > 0:
            new_idx, new_val = idx[:], val[:]
            for t in range(1024):
                ixj = t ^ j
                if not (ixj > t and t < pad):
                    continue
                ic, ix, vc, vx = idx[t], idx[ixj], val[t], val[ixj]
                up = (t & k) == 0
                lt = (vc <= vx) if buggy else (vc < vx)
                s_up = (ic >= ncols) or (ix < ncols and lt)
                s_dn = (ix >= ncols) or (ic < ncols and vc > vx)
                if (up and s_up) or (not up and s_dn):
                    new_idx[t], new_idx[ixj] = ix, ic
                    new_val[t], new_val[ixj] = vx, vc
            idx, val = new_idx, new_val
            j >>= 1
        k <<= 1
    return idx[:ncols]


def radix_kernel(srow, nv, bug=None):
    """k_qsa_topk mode 2 over columns c < nv: returns (thr, rank, ids in output-slot order)"""
    keys = [okey(srow[c]) for c in range(nv)]
    seg = ((nv + 16383) >> 14) << 9
    prefix, mask, rank = 0, 0, 512
    for shift in (24, 16, 8, 0):
        hist = [[0] * 32 for _ in range(256)]
        for w in range(32):
            for c in range(w * seg, min(nv, (w + 1) * seg)):
                key = keys[c]
                if (key & mask) == prefix:
                    lane = ((c - w * seg) % 128) // 4
                    hist[(key >> shift) & 255][lane] += 1
        htot = [sum(h) for h in hist]
        lsum = [sum(htot[8 * l : 8 * l + 8]) for l in range(32)]
        cand, tc, hc, tend = [-1] * 32, [0] * 32, [0] * 32, [0] * 32
        for l in range(32):
            t = sum(lsum[i] for i in range(l + 1, 32))
            for b in range(7, -1, -1):
                t += htot[8 * l + b]
                if t >= rank and cand[l] < 0 and 8 * l + b != 0:
                    cand[l], tc[l], hc[l] = 8 * l + b, t, htot[8 * l + b]
            tend[l] = t
        bstar = max(max(cand), 0)
        owner = bstar >> 3
        if cand[owner] == bstar:
            rank2 = rank - tc[owner] + hc[owner]
        else:
            rank2 = rank - tend[owner] + htot[8 * owner]
        prefix |= bstar << shift
        mask |= 0xFF << shift
        rank = rank2
    thr = prefix
    cnt = []
    for w in range(32):
        cs = range(w * seg, min(nv, (w + 1) * seg))
        cnt.append((sum(1 for c in cs if keys[c] > thr), sum(1 for c in cs if keys[c] == thr)))
    out = [None] * 600
    for w in range(32):
        g = sum(cnt[i][0] for i in range(w))
        tt = sum(cnt[i][1] for i in range(w))
        base = w * seg
        while base < min(nv, (w + 1) * seg):
            for tile in range(4):
                tb = base + 128 * tile
                order = [(lane, k) for lane in range(32) for k in range(4)]
                for lane, k in order:
                    c = tb + 4 * lane + k
                    if c >= nv:
                        continue
                    gr, ti = keys[c] > thr, keys[c] == thr
                    lim = rank + 1 if bug == "slot" else rank
                    if gr or (ti and tt < rank):
                        slot = g + min(tt, lim)
                        if out[slot] is not None:
                            raise AssertionError(f"slot {slot} written twice")
                        out[slot] = c
                    g += gr
                    tt += ti
            base += 512
    n_acc = sum(1 for c in out if c is not None)
    return thr, rank, out[:n_acc]  # slot order as written; a gap (None) is a kernel bug


# ---------------------------------------------------------------- 1. bitonic
def test_bitonic(rng):
    print("1. bitonic: kernel form vs argsort.cu transliteration")
    n_cases = 0
    for ncols in (65, 448, 513, 576, 704, 960, 1000, 1024):
        for kind in ("random", "zeros", "dups"):
            nv = min(ncols - 1, max(513, ncols - rng.randrange(1, 64)))
            if kind == "random":
                srow = [f32(rng.uniform(0, 4)) for _ in range(nv)]
            elif kind == "zeros":
                srow = [0.0 if rng.random() < 0.8 else f32(rng.uniform(0, 4)) for _ in range(nv)]
            else:
                srow = [f32(rng.choice((0.0, 0.5, 1.0, 1.5))) for _ in range(nv)]
            x = row_values(srow, nv, ncols)
            a = bitonic_llama(x, ncols)
            b = bitonic_kernel(x, ncols)
            expect(a == b, f"bitonic kernel form differs ncols {ncols} {kind}")
            vals = [x[i] for i in a]
            expect(all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)), f"not descending ncols {ncols}")
            expect(sorted(a) == list(range(ncols)), f"not a permutation ncols {ncols}")
            if kind != "random":
                expect(bitonic_kernel(x, ncols, buggy=True) != a, f"planted bitonic <= not caught ncols {ncols}")
            n_cases += 1
            if kind == "zeros" and ncols >= 576:
                # the network's tie order: the chosen zero-score columns are not simply the lowest ones
                ntop = min(ncols, TOPB)
                pos = sorted(i for i in a[:ntop])
                low = sorted(range(ncols), key=lambda c: (-x[c], c))[:ntop]
                if pos != low:
                    print(
                        f"   ncols {ncols}: bitonic tie order differs from lowest-column order "
                        f"({len(set(pos) ^ set(low))} columns): the emulation matters"
                    )
    print(f"   {n_cases} cases")


# ---------------------------------------------------------------- 2. radix
def test_radix(rng):
    print("2. radix: top-k.cu transliteration vs sort, and the kernel form")
    n_cases = 0
    for nv in (1025, 1500, 4096, 9000, 16384, 20000):
        ncols = ncols_of(4 * nv - 1, 1)
        for kind in ("random", "zeros", "dups", "tiny"):
            if kind == "random":
                srow = [f32(rng.expovariate(1.0)) for _ in range(nv)]
            elif kind == "zeros":
                srow = [0.0 if rng.random() < 0.93 else f32(rng.uniform(0, 4)) for _ in range(nv)]
            elif kind == "dups":
                srow = [f32(rng.choice((0.0, 0.25, 0.5, 3.0))) for _ in range(nv)]
            else:
                srow = [f32(rng.uniform(1.0, 1.0 + 2**-10)) for _ in range(nv)]
            x = row_values(srow, nv, ncols)
            thr, rank, ids = radix_llama(x, TOPB)
            order = sorted(range(ncols), key=lambda c: (-okey(x[c]), c))[:TOPB]
            expect(ids == sorted(order), f"radix_llama != sort nv {nv} {kind}")
            thr_k, rank_k, ids_k = radix_kernel(srow, nv)
            expect(
                (thr_k, rank_k) == (thr, rank),
                f"kernel radix threshold/rank nv {nv} {kind}: {(hex(thr_k), rank_k)} vs {(hex(thr), rank)}",
            )
            expect(ids_k == ids, f"kernel radix ids nv {nv} {kind}")
            n_cases += 1
            if kind == "zeros" and sum(1 for v in srow if v > 0) < TOPB:
                expect(thr == 0x80000000, f"zeros case should tie at +0, got {thr:#x}")
    print(f"   {n_cases} cases")


# ---------------------------------------------------------------- 3. dense and the boundary
def test_dense():
    print("3. dense rows and the 512/513 boundary")
    for r in (0, 3, 100, 2047, 2050):
        h = select_ref([0.0] * 600, r, ncols_of(r, 1))
        expect(h[2] == 0 and h[0] == nv_of(r), f"r {r} should be dense: {h[:4]}")
    h = select_ref([1.0] * 600, 2051, ncols_of(2051, 1))
    expect(h[2] == 1 and h[0] == 512, f"r 2051 (nv 513) should be bitonic sparse: {h[:4]}")


# ---------------------------------------------------------------- 4. scores
def emu_score(qrow, key):
    """f32 emulation of k_qsa_score for one (row, block): sequential fma per head, then the head fmas"""
    s = 0.0
    for h in range(4):
        acc = 0.0
        for d in range(128):
            acc = f32(acc + qrow[h][d] * key[d])
        s = f32(max(acc, 0.0) * IDX_SCALE + s)
    return s


def make_case(rng, nv, nrows, tie):
    pos0 = 4 * nv - nrows
    q = [[[f32(rng.uniform(-1, 1)) for _ in range(128)] for _ in range(4)] for _ in range(nrows)]
    keys = []
    for _ in range(nv):
        zero = tie and rng.random() >= 0.04
        keys.append([0.0 if zero else f16(rng.uniform(-1, 1)) for _ in range(128)])
    return pos0, q, keys


def test_scores(rng):
    print("4. score emulation inside the reference bound")
    pos0, q, keys = make_case(rng, 700, 4, False)
    ref, bound = score_ref(q, keys, pos0, 4, 700)
    worst = 0.0
    for b in range(4):
        for c in range(0, 700, 7):
            if c >= nv_of(pos0 + b):
                continue
            e = emu_score(q[b], keys[c])
            expect(abs(e - ref[b][c]) <= bound[b][c], f"emulated score out of bound row {b} col {c}")
            worst = max(worst, abs(e - ref[b][c]) / bound[b][c])
            expect(not (e == 0.0 and math.copysign(1, e) < 0), "emulated -0")
    print(f"   worst emulated error {worst:.4f} of the bound")
    # planted: a score without relu must leave the bound somewhere
    bad = 0
    for c in range(0, 700, 7):
        s = 0.0
        for h in range(4):
            acc = sum(a * b for a, b in zip(q[0][h], keys[c]))
            s += acc * IDX_SCALE
        if abs(s - ref[0][c]) > bound[0][c]:
            bad += 1
    expect(bad > 0, "planted missing-relu score not caught by the bound")


# ---------------------------------------------------------------- 5. checker end to end on a synthetic dump
def write_dump(path, pos0, nrows, nv, ncols, tie, q, keys, scores_rows, sel_rows):
    stride = (nv + 63) // 64 * 64 + 64
    with open(path, "wb") as f:

        def sec(name, data):
            f.write(struct.pack("<I", len(name)) + name.encode() + struct.pack("<Q", len(data)) + data)

        sec("params", struct.pack("<8I", pos0, nrows, stride, nv, ncols, tie, 0, 0))
        sec("iq", struct.pack("<%df" % (nrows * 512), *[v for b in q for h in b for v in h]))
        sec("ip", struct.pack("<%de" % (nv * 128), *[v for k in keys for v in k]))
        flat = []
        for row in scores_rows:
            flat += row + [float("nan")] * (stride - nv)
        sec("scores", struct.pack("<%df" % len(flat), *flat))
        sel = []
        for hdr, ids in sel_rows:
            sel += list(hdr) + ids + [0xEEEEEEEE] * (1020 - len(ids))
        sec("sel", struct.pack("<%dI" % len(sel), *sel))


def test_checker(rng):
    print("5. check_select on synthetic kernel-emulated dumps (+ --plant)")
    for nv, nrows, tie in ((700, 2, 1), (1500, 3, 1), (2000, 1, 0)):
        pos0, q, keys = make_case(rng, nv, nrows, tie)
        ncols = ncols_of(pos0, nrows)
        rows, sels = [], []
        for b in range(nrows):
            nvb = nv_of(pos0 + b)
            row = [emu_score(q[b], keys[c]) if c < nvb else NEG_INF for c in range(nv)]
            rows.append(row)
            if nvb <= 512:
                sels.append(((nvb, nvb, 0, 0), []))
            elif ncols <= 1024:
                x = row_values(row, nvb, ncols)
                ids = sorted(i for i in bitonic_kernel(x, ncols)[: min(ncols, 512)] if i < nvb)
                sels.append(((len(ids), nvb, 1, 0), ids))
            else:
                thr, rank, ids = radix_kernel(row, nvb)
                sels.append(((len(ids), nvb, 2, thr), ids))
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as t:
            path = t.name
        write_dump(path, pos0, nrows, nv, ncols, tie, q, keys, rows, sels)
        d = qsa_dump.read(path)
        errs, worst, near, modes, _ = check_select.check(d)
        expect(not errs, f"checker rejects a correct dump nv {nv}: {errs[:3]}")
        perrs = check_select.check(qsa_dump.read(path), plant=True)[0]
        expect(bool(perrs), f"checker misses the planted corruption nv {nv}")
        # planted: a radix that takes the highest-column ties, or a slot formula off by one
        if modes[-1] == 2 and tie:
            x = rows[-1]
            nvb = nv_of(pos0 + nrows - 1)
            thr, rank, ids = radix_kernel(x, nvb)
            bad = [c for c in range(nvb) if okey(x[c]) > thr] + [c for c in range(nvb) if okey(x[c]) == thr][-rank:]
            expect(sorted(bad) != ids, "planted highest-column ties not different")
            try:
                bad_ids = radix_kernel(x, nvb, bug="slot")[2]
                expect(bad_ids != ids, "planted slot bug not caught")
            except AssertionError:
                pass  # caught as a double write
        # planted bitonic <= in a tie-heavy row
        if modes[-1] == 1:
            nvb = nv_of(pos0 + nrows - 1)
            x = row_values(rows[-1], nvb, ncols)
            expect(bitonic_kernel(x, ncols, buggy=True) != bitonic_llama(x, ncols), "planted bitonic <= not caught")
        os.unlink(path)
        print(f"   nv {nv} nrows {nrows} tie {tie}: modes {modes}, worst {worst:.3f} of bound, near-tie diffs {near}")


def main():
    rng = random.Random(20261210)
    test_bitonic(rng)
    test_radix(rng)
    test_dense()
    test_scores(rng)
    test_checker(rng)
    if FAILS:
        print(f"SELECT CPU TESTS FAILED: {len(FAILS)}")
        sys.exit(1)
    print("SELECT CPU TESTS PASS")


if __name__ == "__main__":
    main()
