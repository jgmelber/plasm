#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""check_select.py [--plant] <dump> - check a gpu_test_select dump against the float64 / exact references.

1. Scores: every visible column within the worst-case f32 bound of the kernel's arithmetic (ref_select.score_ref:
   129 roundings of a sequential fma chain per head, relative to sum |q_d k_d|, plus the 4 head fmas), every
   masked column (c >= nv_b, c < nv_max) exactly -inf.
2. Selection: header and ids EXACTLY equal to llama.cpp's top-k (bitonic / radix transliterations) run on the
   GPU's own scores. The selection is integer output, so it is compared exactly.
3. Selection from the float64 scores: may differ only at columns whose float64 score is within the score bound
   of the row's 512th score (near ties that f32 rounding can order either way); reported, not a failure.
--plant corrupts the dump in memory (one selected id, or one score) and must FAIL."""

import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsa_dump
from qsa_common import nv_of
from ref_select import NEG_INF, TOPB, score_ref, select_ref


def check(d, plant=False):
    pos0, nrows, stride, nv_max, ncols, tie, _, _ = qsa_dump.u32s(d["params"])
    iqv = qsa_dump.f32s(d["iq"])
    q = [[iqv[b * 512 + h * 128 : b * 512 + h * 128 + 128] for h in range(4)] for b in range(nrows)]
    kv = struct.unpack("<%de" % (len(d["ip"]) // 2), d["ip"])
    keys = [list(kv[c * 128 : (c + 1) * 128]) for c in range(nv_max)]
    gs = qsa_dump.f32s(d["scores"])
    sel = qsa_dump.u32s(d["sel"])
    gsr = [gs[b * stride : b * stride + nv_max] for b in range(nrows)]
    if plant:
        # corrupt: the first sparse row's first selected id, else one visible score
        done = False
        for b in range(nrows):
            base = b * 1024
            if sel[base + 2] in (1, 2) and sel[base] > 0:
                ids = set(sel[base + 4 : base + 4 + sel[base]])
                sel[base + 4] = next(c for c in range(nv_max) if c not in ids)
                done = True
                break
        if not done:
            gsr[0][0] = gsr[0][0] + 1.0
    ref, bound = score_ref(q, keys, pos0, nrows, nv_max)
    errs = []
    worst = 0.0
    for b in range(nrows):
        nvb = nv_of(pos0 + b)
        for c in range(nv_max):
            g, r = gsr[b][c], ref[b][c]
            if c >= nvb:
                if g != NEG_INF:
                    errs.append(f"row {b} col {c}: masked score {g} != -inf")
                continue
            if not math.isfinite(g) or abs(g - r) > bound[b][c]:
                errs.append(f"row {b} col {c}: score {g!r} vs ref {r!r} bound {bound[b][c]:.3g}")
            elif bound[b][c] > 0:
                worst = max(worst, abs(g - r) / bound[b][c])
            if g == 0.0 and math.copysign(1.0, g) < 0:
                errs.append(f"row {b} col {c}: -0 score (llama gives +0)")
    near = 0
    modes = []
    for b in range(nrows):
        r = pos0 + b
        base = b * 1024
        n_live, nv, mode, thr = sel[base : base + 4]
        exp = select_ref(gsr[b], r, ncols)
        modes.append(exp[2])
        got_ids = sel[base + 4 : base + 4 + n_live] if exp[2] != 0 else []
        if (n_live, nv, mode, thr) != exp[:4]:
            errs.append(f"row {b}: header {(n_live, nv, mode, thr)} != ref {exp[:4]}")
        elif got_ids != exp[4]:
            diff = sorted(set(got_ids) ^ set(exp[4]))
            errs.append(
                f"row {b}: ids differ at {len(diff)} columns, first {diff[:8]} (order ok: {got_ids == sorted(got_ids)})"
            )
        # informative: the selection from the float64 scores
        if exp[2] != 0:
            e64 = select_ref(ref[b], r, ncols)
            if e64[4] != exp[4]:
                vis = sorted((x for x in ref[b][: nv_of(r)]), reverse=True)
                t = vis[TOPB - 1]
                diff = set(e64[4]) ^ set(exp[4])
                tol = max(bound[b][c] for c in diff) if diff else 0.0
                if all(abs(ref[b][c] - t) <= 2 * tol for c in diff):
                    near += len(diff)
                else:
                    errs.append(f"row {b}: float64 selection differs beyond near ties at {sorted(diff)[:8]}")
    return errs, worst, near, modes, (pos0, nrows, nv_max, ncols, tie)


def main():
    plant = "--plant" in sys.argv
    path = next(a for a in sys.argv[1:] if a != "--plant")
    errs, worst, near, modes, prm = check(qsa_dump.read(path), plant)
    tag = os.path.basename(path)
    if errs:
        print(f"FAIL {tag} {prm}: {len(errs)} errors")
        for e in errs[:12]:
            print("  ", e)
        sys.exit(1)
    print(
        f"PASS {tag} pos0/nrows/nv_max/ncols/tie {prm}: modes {modes}, ids exact, "
        f"worst score error {worst:.3f} of bound, float64-selection near-tie diffs {near}"
    )


if __name__ == "__main__":
    main()
