# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P1 (qkv) alone on the CPU emulator: QPP against numpy; free registers and LDS hold NaNs before it starts, rows >= M of x_bf16 are NaN.

  test_qkv.py WORKDIR [--M 1,7,8,15,16] [--flag readback] [--seq 5] [--flags 2] [--no-poison] [--waitcheck]

build() is used by test_heads.py and test_merge.py, too."""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../kernels/gen")]
import ref
import spec
from mono import build as B
from mono import lds as L
from mono import phase as P
from mono import regs as R

NAN = 0x7FC17FC1  # NaN as F32 and as two BF16


def poison(a, sy, rf):
    """NaN into every register a phase may allocate, the temporaries and the LDS above the belt"""
    for r in R.S_FREE:
        a.i(f"s_mov_b32 s{r}, 0x{NAN:x}")
    for r in R.T:
        a.i(f"s_mov_b32 {r}, 0x{NAN:x}")
    for r in R.V_FREE:
        a.i(f"v_mov_b32_e32 v{r}, 0x{NAN:x}")
    va, v = rf.v(), rf.v(4, 2)
    n = (L.SIZE - L.BANK[0].at) // 8
    a.smul(R.T[0], R.W, n)
    a.sadd(R.T[0], R.T[0], L.BANK[0].at)
    a.i(f"v_add_nc_u32_e32 {va}, {R.T[0]}, {R.VL16}")
    for o in range(0, n, 512):
        a.ds_store(va, v, o)
    rf.free(va, v)
    sy.arrive("PXCNT")  # free in images without PX
    sy.await_all("PXCNT", 0xFFF)
    a.i(f"s_mov_b32 {R.T[0]}, 0x{NAN:x}")
    a.i(f"v_mov_b32_e32 {va}, 0x{NAN:x}")


def build(phases, out, flag="readback", bad=True, nodrain=()):
    """image of mono.build with poison() in front of the first phase"""
    b = B.Build(P.Cfg(phases, flag, frozenset(nodrain)))  # finds the phase objects
    first = b.phases[0]
    run = type(first).run
    if bad:
        assert not b.cfg.cut and not b.cfg.whole
        first.run = lambda a, sy, rf: (poison(a, sy, rf), run(first, a, sy, rf))
    try:
        return B.build(b.cfg, out)
    finally:
        first.__dict__.pop("run", None)


def args(doc, **more):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--M", default="1,7,8,15,16")
    ap.add_argument("--flag", default="readback")
    ap.add_argument("--seq", type=int, default=5)
    ap.add_argument("--flags", type=int, default=2)
    ap.add_argument("--no-poison", action="store_true")
    ap.add_argument("--waitcheck", action="store_true")
    for k, v in more.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    a.work = os.path.abspath(a.work)
    a.rows = [int(m) for m in a.M.split(",")]
    return a


def empty_rows(r, box, M):
    """no store outside the rows < M of a box, checked on the raw bytes"""
    ok = r.untouched(box)
    if not ok:
        print(f"FAIL {box}: rows >= {M} were written")
    return ok


def main():
    A = args(__doc__)
    img = f"{A.work}/p1_{A.flag}.bin"
    build((1, 1), img, A.flag, not A.no_poison)
    rng, ok = np.random.default_rng(1), True
    W = ref.bf(rng.standard_normal((2560, ref.H), np.float32) / 90)
    for M in A.rows:
        m = spec.Mono(f"{A.work}/M{M}_{A.flag}", M=M, seq=A.seq, flags=A.flags)
        x = ref.bf(rng.standard_normal((M, ref.H), np.float32))
        m.put("x_bf16", x, nan=True)
        m.weights(dict(wqkv=W))  # noqa: C408
        r = m.run(img, phases=(1, 1), dump=["QPP"])
        got, want = r.get("QPP"), ref.p1_qkv(x, W)
        ok &= spec.check(f"P1 M={M} {A.flag}: Q", got[:16], want[:16], abs_=2e-5)
        ok &= spec.check(f"P1 M={M} {A.flag}: K, V", got[16:], want[16:], abs_=2e-5)
        ok &= empty_rows(r, "QPP", M)
        if A.waitcheck:
            ok &= m.waitcheck(img) == 0
    print("PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
