# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P5 (o_proj) and P10 (shared down) alone on the CPU emulator: 4 GPUs with different weights, every inbox against numpy.

test_gemm32.py WORKDIR [--phase 5] [--M 7,16] [--flag readback] [--ngpu 4] [--seq 5] [--flags 6] [--waitcheck]"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref
import spec

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("--phase", type=int, default=5)
ap.add_argument("--M", default="7,16")
ap.add_argument("--flag", default="readback")
ap.add_argument("--ngpu", type=int, default=4)
ap.add_argument("--seq", type=int, default=5)
ap.add_argument("--flags", type=int, default=2)
ap.add_argument("--waitcheck", action="store_true")
A = ap.parse_args()
P = A.phase
src, dst, cell = {5: ("ATT", "AR1", "wo"), 10: ("MID", "AR2a", "shared_dn")}[P]
ok = True
img = spec.build(
    (P, P), workdir=A.work if os.path.isdir(A.work) else os.makedirs(A.work) or A.work, extra=("--flag", A.flag)
)
rng = np.random.default_rng(P)
W = [ref.bf(rng.standard_normal((ref.H, ref.ATT), np.float32) / 90) for _ in range(A.ngpu)]
for M in map(int, A.M.split(",")):
    m = spec.Mono(f"{A.work}/M{M}", M=M, ngpu=A.ngpu, seq=A.seq, flags=A.flags)
    x = [ref.bf(rng.standard_normal((M, ref.ATT), np.float32)) for _ in range(A.ngpu)]
    for g in range(A.ngpu):
        m.weights({cell: W[g]}, g=g)
        m.put(src, x[g], g=g, nan=True)
    r = m.run(img, phases=(P, P), dump=[dst])
    want = [ref.gemm32(x[g], W[g]) for g in range(A.ngpu)]
    for d in range(4):
        raw = np.fromfile(r.outs[("inbox", d)], np.uint16).reshape(spec.INBOX)
        for g in range(A.ngpu):
            got = r.get(dst, g=g, dst=d)
            ok &= spec.check(
                f"P{P} M={M} GPU {g} -> inbox {d}", ref.unbf(got), ref.unbf(want[g]), rel=0.012, abs_=2e-3, show=d == g
            )
        k, p = spec.KINDS[dst], A.seq & 1
        rows = raw[k, p, : A.ngpu].transpose(2, 3, 0, 1, 4).reshape(64, -1)
        clean = (rows[M:] == 0xFFFF).all() and not (rows[:M].reshape(-1, 2) == 0xFFFF).all(-1).any()
        rest = raw.copy()
        rest[k, p, : A.ngpu] = 0xFFFF
        if not (clean and (rest == 0xFFFF).all()):
            ok = False
            print(f"FAIL inbox {d}: stores outside the rows < M of kind {k}, parity {p}, or a row that is still empty")
    if A.waitcheck:
        ok &= m.waitcheck(img) == 0
print("PASS" if ok else "FAIL")
sys.exit(not ok)
