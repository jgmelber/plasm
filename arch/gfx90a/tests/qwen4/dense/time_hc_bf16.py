#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""time_hc_bf16.py - VRAM timing of the Q8_0 HC pair:
rows: dn_q8, up_q8 (M = 260, combine + shexp; a new region per launch).

  python3 time_hc_bf16.py build <job>
  (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx90a/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 ../../../ktest/ktime.py test/dense/jobs/<job>/plasm_prof.bin
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
REPS = 8
EPS_BITS = int(np.array([1e-6], np.float32).view(np.uint32)[0])
M = 260


def main():
    j = Job()
    kd = j.blob((BUILD / "k_hc_dn_b4.bin").read_bytes())
    ku = j.blob((BUILD / "k_hc_up_c8_b4.bin").read_bytes())
    rng = np.random.default_rng(1)
    f = lambda n: j.buf((rng.standard_normal(n) * 0.5).astype(np.float32))
    res, bo, so, nw, xn, rn = f(4 * 8192), f(4 * 2048), f(4 * 2048), f(8192), j.buf(4 * 8192 * 4), j.buf(4 * 8192 * 4)
    sg, inj, P = f(16), f(4 * 512), j.buf(4 * 4 * 2048)
    cur, cq, ctr = j.buf(4 * 2048 * 4), j.buf(4 * 2560), j.buf(np.zeros(256, np.uint32))
    for _ in range(REPS):
        wd, wu = j.scratch(M * 8704), j.scratch(8192 * 272)
        ka = (
            Kernarg()
            .ptr(res)
            .ptr(bo)
            .ptr(inj)
            .ptr(so)
            .ptr(sg)
            .ptr(nw)
            .ptr(xn)
            .ptr(rn)
            .ptr(wd)
            .ptr(P)
            .u32(M)
            .u32(EPS_BITS)
        )
        j.launch(kd, ka, grid_x=16 * ((M + 15) // 16) * 256, block_x=256, lds=2560)
        ka = Kernarg().ptr(cur).ptr(cq).ptr(wu).ptr(P).ptr(xn).ptr(rn).ptr(res).ptr(inj).ptr(ctr).u64(0)
        j.launch(ku, ka, grid_x=256 * 256, block_x=256, lds=1668)
    out = HERE / "jobs" / sys.argv[2]
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches; rows: dn_q8 up_q8")


if __name__ == "__main__":
    main()
