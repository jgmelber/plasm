#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""check_attn.py [--plant] <dump> - compare gpu_test_attn's output with the float64 reference (ref_attn.py).

Bound per element: |gpu - ref| <= 2e-6 + 1e-5 * max|ref row|. Justification: an f32 model of the kernel's own
operation order (ref_attn.f32_head) differs from float64 by 3.2e-8 at 2,051 cells with |out| <= 0.09
(test_attn_cpu.py); v_exp_f32 and v_rcp_f32 add about 1 ulp each, and the score scale is rounded once
(scale*log2e), all below 1e-7 here. One dropped or wrong cell moves the output by about 3e-5 (1/2051 of a
V row; measured 2.9e-5 at 2,051 cells), 15x the bound. --plant perturbs one output by 1e-4 and must FAIL."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math

import qsa_dump as Dmp
import ref_attn as R
from qsa_common import ATTN_SCALE, kept_cells, nv_of

ATOL, RTOL = 2e-6, 1e-5


def main():
    plant = "--plant" in sys.argv
    path = next(a for a in sys.argv[1:] if a != "--plant")
    d = Dmp.read(path)
    r0, nrows, seed = Dmp.u32(d["r0"]), Dmp.u32(d["nrows"]), Dmp.u32(d["seed"])
    q, gate, out = Dmp.f32s(d["q"]), Dmp.f32s(d["gate"]), Dmp.f32s(d["out"])
    sel = Dmp.u32s(d["sel"])
    if plant:
        out[len(out) // 2] += 1e-4
    kf = lambda c, g: R.kv_row(seed * 2 + 1, c, g)
    vf = lambda c, g: R.kv_row(seed * 2 + 2, c, g)
    worst, bad = 0.0, 0
    for b in range(nrows):
        r = r0 + b
        nv = nv_of(r)
        blocks = []
        if nv > 512:
            row = sel[b * 1024 : (b + 1) * 1024]
            blocks = row[4 : 4 + row[0]]
        cells = kept_cells(r, blocks)
        q16 = [q[b * 4096 + h * 256 : b * 4096 + (h + 1) * 256] for h in range(16)]
        g16 = [gate[b * 4096 + h * 256 : b * 4096 + (h + 1) * 256] for h in range(16)]
        ref = R.attn_row(q16, g16, cells, kf, vf, ATTN_SCALE)
        for h in range(16):
            rr = ref[h]
            gg = out[b * 4096 + h * 256 : b * 4096 + (h + 1) * 256]
            tol = ATOL + RTOL * max(abs(x) for x in rr)
            for x, y in zip(gg, rr):
                e = abs(x - y)
                if not (e <= tol):  # NaN fails too
                    bad += 1
                worst = max(worst, e) if not math.isnan(e) else float("inf")
        print(f"row r={r} cells={len(cells)} max_abs_err_so_far={worst:.3e}")
    ok = bad == 0
    print(
        f"{'PASS' if ok else 'FAIL'} attn r0={r0} nrows={nrows}: max abs err {worst:.3e}, "
        f"{bad} elements over bound {ATOL} + {RTOL}*max|ref|"
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
