# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check and time gen_gemm_pf.py kernels (gfx1250 host with /dev/kfd; PLASM_GPU_BASE picks the GPU).

  python3 bench_pf.py --krun <krun> --bin <image.bin> --cluster CX CY [--check M N K] [--time M N K ...]

--check runs once against a numpy fp32 reference (bf16 inputs) and prints the relative L2 error;
--time runs `time 3 <iters>` and prints us and TFLOP/s. Exit 1 if a check fails (rel L2 > 1e-3).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--krun", required=True)
ap.add_argument("--bin", required=True)
ap.add_argument("--cluster", type=int, nargs=2, default=[1, 1])
ap.add_argument("--mt-m", type=int, default=256)
ap.add_argument("--check", type=int, nargs=3, action="append", default=[])
ap.add_argument("--time", type=int, nargs=3, action="append", default=[])
ap.add_argument("--iters", type=int, default=20)
args = ap.parse_args()
TMP = Path(tempfile.mkdtemp(prefix="gemm_pf_"))
CX, CY = args.cluster
fails = 0


def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
    return u


def f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def grid(M, N):
    gx, gy = N // 128, -(-M // args.mt_m)
    gy = -(-gy // CY) * CY  # whole clusters: extra M blocks are clamped (all rows OOB)
    assert gx % CX == 0, "N must be a whole number of clusters"
    return gx, gy


def spec(M, N, K, xp, wp, body):
    gx, gy = grid(M, N)
    return (
        f"buf C {M * N * 4} fill 0xEE\nbuf X {M * K * 2} file {xp}\nbuf W {N * K * 2} file {wp}\n"
        f"kernel {Path(args.bin).resolve()}\nblock 128\ngrid {gx} {gy}\ncluster {CX} {CY}\nkargs 40\n"
        f"arg 0 ptr C\narg 8 ptr X\narg 16 ptr W\narg 24 u32 {M}\narg 28 u32 {N}\narg 32 u32 {K}\n" + body
    )


def krun(s, timeout):
    p = TMP / "spec.txt"
    p.write_text(s)
    r = subprocess.run([args.krun, str(p)], capture_output=True, text=True, timeout=timeout)  # noqa: PLW1510
    if r.returncode:
        print(r.stdout, r.stderr)
        raise SystemExit(f"krun failed ({r.returncode})")
    return r.stdout


rng = np.random.default_rng(0)
for M, N, K in args.check:
    X = bf16(rng.standard_normal((M, K), dtype=np.float32))
    W = bf16(rng.standard_normal((N, K), dtype=np.float32) * 0.05)
    xp, wp, cp = TMP / "x.bin", TMP / "w.bin", TMP / "c.bin"
    X.tofile(xp)
    W.tofile(wp)
    krun(spec(M, N, K, xp, wp, f"run\ndump C {cp}\n"), 120)
    C = np.fromfile(cp, dtype=np.float32).reshape(M, N)
    ref = f32(X).astype(np.float64) @ f32(W).astype(np.float64).T
    rel = float(np.linalg.norm(C - ref) / np.linalg.norm(ref))
    ok = rel < 1e-3 and np.isfinite(C).all()
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} check M={M} N={N} K={K}: rel L2 {rel:.2e}", flush=True)

for M, N, K in args.time:
    xp, wp = TMP / "xt.bin", TMP / "wt.bin"
    bf16(rng.standard_normal((M, K), dtype=np.float32)).tofile(xp)
    bf16(rng.standard_normal((N, K), dtype=np.float32) * 0.05).tofile(wp)
    out = krun(spec(M, N, K, xp, wp, f"time 3 {args.iters}\n"), 300)
    us = float(out.split("time line")[1].split(":")[1].split("us")[0])
    print(f"time M={M} N={N} K={K}: {us:.1f} us  {2 * M * N * K / us / 1e6:.0f} TFLOP/s", flush=True)

sys.exit(1 if fails else 0)
