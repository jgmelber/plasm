# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Correctness + timing of the hand-written asm GEMM (fp32 split-K partials) on one GPU via krun.

    python3 gen_gemm.py 448 && nasm -f bin -I ../../../../../../toolchain/isa ergo_asm_gemm_m448.asm \
        -o ergo_asm_gemm_m448.bin
    PLASM_GPU_BASE=2 python3 bench.py ergo_asm_gemm_m448 wo:4 qkv:12 shup:16 l0up:4 lmhead:1
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "plasm_work/plasm/arch/gfx1250/engines/ergo/tep4/hwtest"))
import ergo_hwtest as H

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("cases", nargs="+", help="shape:split, e.g. wo:4")
ap.add_argument("--M", type=int, default=448)
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--nocheck", action="store_true")
a = ap.parse_args()
E = Path(__file__).resolve().parent


def iface(name):
    txt = (E / f"{name}.inc").read_text()
    pre = name.upper() + "_"
    d = {}
    for m in re.finditer(r"^%define\s+(\w+)\s+(\d+)", txt, re.MULTILINE):
        if m.group(1).startswith(pre):
            d[m.group(1)[len(pre) :]] = int(m.group(2))
    return d


H.kernel_iface = iface
SH = {
    "qkv": (2560, 8192),
    "wo": (8192, 2048),
    "shup": (2048, 8192),
    "shdn": (8192, 2048),
    "l0up": (8192, 8192),
    "lmhead": (65536, 8192),
}
krun = Path.home() / "plasm_work/plasm/arch/gfx1250/engines/ergo/tep4/build/krun"
rng = np.random.default_rng(0)
for c in a.cases:
    shape, split = c.split(":")
    split = int(split)
    N, K = SH[shape]
    M = a.M
    sp = H.Spec(E.parent / "build" / "asm_work", f"{a.name}_{shape}_{split}")
    xb = H.bf16_encode(rng.standard_normal((M, K), np.float32) * 0.5)
    sp.buf("x", xb)
    wb = H.bf16_encode(rng.standard_normal((N, K), np.float32) / np.sqrt(K))
    sp.buf("w", wb)
    copies = max(2, int(np.ceil(300e6 / wb.nbytes)))
    for i in range(1, copies):
        sp.buf(f"w{i}", nbytes=wb.nbytes, u16=0x3C00)
    sp.buf("c", nbytes=split * M * N * 4, u16=0x7FC0)
    grid = (N // 128 * split, 1, 1)
    args = {"C": "c", "X": "x", "W": "w", "M": M, "N": N, "K": K, "SPLIT": split}
    sp.dispatch(a.name, E, grid, args)
    sp.dump("c", np.float32, (split, M, N))
    sp.dispatch(
        a.name, E, grid, args, time=(copies + 5, a.iters), rotate={"W": ["w"] + [f"w{i}" for i in range(1, copies)]}
    )
    out = sp.run(krun, False)
    if out is None:
        continue
    flops = 2 * M * N * K
    t = getattr(sp, "last_time_us", None)
    if not a.nocheck:
        got = out["c"].sum(axis=0)
        ref = H.bf16_decode(xb) @ H.bf16_decode(wb).T
        err = np.abs(got - ref)
        tol = 2e-3 + 2e-3 * np.abs(ref)
        bad = int((~(err <= tol)).sum())  # NaN (unwritten) counts as bad
        print(
            f"  {'PASS' if bad == 0 else 'FAIL'} {shape} split {split}: max_abs={np.nanmax(err):.3g} nan={int(np.isnan(got).sum())} bad={bad}/{err.size}"
        )
