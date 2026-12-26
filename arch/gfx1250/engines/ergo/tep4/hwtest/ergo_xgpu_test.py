#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cross-GPU check of the Ergo TEP4 Lamport transport: one attention sublayer tail on 4 ranks over xGMI.

    PLASM_GPU_BASE=1 python3 hwtest/ergo_xgpu_test.py [--gpus 3|4] [--iters N] [--keep DIR]

wo GEMM (reduce-scatter push of every row's bf16 partial into slot `rank` of its owner's P2P inbox) ->
attention boundary (each owner polls and resets its inbox, sums the 4 partials, residual mix, pushes the next
input x to every rank's P2P x inbox) -> all-gather consume (each rank polls and resets its x inbox, writes the
clean rows). With --gpus 3 rank 3 shares GPU 0 with rank 0 (one GPU of the 4 reserved): krun stages every
GPU's queue as all wo, then all boundaries, then all consumes, so no kernel waits on one queued behind it.
Checks every rank's gathered x and residual against numpy and that every inbox is back to -0.0; --iters
times single iterations (wall time incl. host enqueue and wait; repeated iterations without slot
alternation would race, so each is one staged round).
"""

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ergo_hwtest as Hh
from ergo_hwtest import SENT, bf16_decode, bf16_encode, bf16_round, kernel_iface

TEP4 = Path(__file__).resolve().parents[1]
H, KW, R = 8192, 2048, 112
S = 4 * R


def disp(build, gpu, k, grid, args):
    kk = kernel_iface(k)
    out = [f"on {gpu}", f"kernel {Path(build) / (k + '.bin')}", f"block {kk['BLOCK_X']}"]
    out += ["grid " + " ".join(map(str, grid)), f"lds {kk['LDS']}", f"kargs {kk['KARG_SIZE']}"]
    seen = set()
    for a, v in args.items():
        if f"KA_{a.upper()}" not in kk:  # a constexpr None in this image
            continue
        off = kk[f"KA_{a.upper()}"]
        seen.add(a.upper())
        if isinstance(v, tuple):
            out.append(f"arg {off} ptr {v[0]} {v[1]}")
        elif isinstance(v, str):
            out.append(f"arg {off} ptr {v}")
        elif isinstance(v, float):
            out.append(f"arg {off} f32 {v!r}")
        else:
            out.append(f"arg {off} i32 {int(v)}")
    for key in kk:
        if key.startswith("KA_") and key[3:] not in seen:
            assert key[3:] in ("GLOBAL_SCRATCH", "PROFILE_SCRATCH"), (k, key)
            out.append(f"arg {kk[key]} null")
    return out + ["stage"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", default=str(TEP4 / "build"))
    ap.add_argument("--gpus", type=int, default=3, choices=(3, 4))
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--keep")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="ergo_xgpu_"))
    work.mkdir(parents=True, exist_ok=True)
    G = [0, 1, 2, 3] if a.gpus == 4 else [0, 1, 2, 0]
    rng = np.random.default_rng(a.seed)
    x = [bf16_encode(rng.standard_normal((S, KW)) * 0.5) for _ in range(4)]
    w = [bf16_encode(rng.standard_normal((H, KW)) / math.sqrt(KW)) for _ in range(4)]
    res = [(rng.standard_normal((R, H)) * 3).astype(np.float32) for _ in range(4)]
    postw = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    bc = (1 / (1 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
    rc = np.sqrt(1 - bc.astype(np.float64) ** 2).astype(np.float32)
    nextw = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)

    def f(name, arr):
        p = work / f"{name}.in"
        np.ascontiguousarray(arr).tofile(p)
        return p

    L = [f"gpus {a.gpus}"]
    for r in range(4):
        L += [f"on {G[r]}", f"bufp2p inbox{r} {4 * R * H * 2} u16 {SENT:#x}", f"bufp2p xg{r} {S * H * 2} u16 {SENT:#x}"]
        for n_, arr in (("x", x[r]), ("w", w[r]), ("res", res[r])):
            L.append(f"buf {n_}{r} {arr.nbytes} file {f(f'{n_}{r}', arr)}")
        L += [
            f"buf xo{r} {S * H * 2} fill 0x7f",
            f"buf part{r} 4096 zero",
            f"buf cnt{r} 4096 zero",
            f"buf nul{r} 4096 zero",
        ]
        for n_, arr in (("postw", postw), ("bc", bc), ("rc", rc), ("nextw", nextw)):
            L.append(f"buf {n_}{r} {arr.nbytes} file {f(n_, arr)}")
    for r in range(4):  # rank r's partial of row t -> slot r of owner t // R's inbox
        args = {"Y": f"nul{r}", "X": f"x{r}", "W": f"w{r}", "Part": f"part{r}", "Cnt": f"cnt{r}", "M": S}
        args.update({"rows_per_rank": R, **{f"Inbox{o}": (f"inbox{o}", r * R * H * 2) for o in range(4)}})
        L += disp(a.build, G[r], "ergo_dense_wo", [256], args)
    for r in range(4):
        args = {"Inbox": f"inbox{r}", "SInbox": f"nul{r}", "Residual": f"res{r}", "SharedScale": f"nul{r}"}
        args.update({"PostW": f"postw{r}", "BranchC": f"bc{r}", "ResidC": f"rc{r}", "NextW": f"nextw{r}"})
        args.update({"rows_per_rank": R, "my_rank": r, "eps": 1e-12, **{f"XG{o}": f"xg{o}" for o in range(4)}})
        L += disp(a.build, G[r], "ergo_boundary_attn", [R], args)
    for r in range(4):
        L += disp(a.build, G[r], "ergo_ag_consume", [S * (H // 2048)], {"XG": f"xg{r}", "XOut": f"xo{r}", "S": S})
    L.append("timestaged 0 1")
    for r in range(4):
        for n_ in ("xo", "res", "inbox", "xg"):
            L.append(f"dump {n_}{r} {work / f'{n_}{r}.out'}")
    L += ["timestaged 0 1"] * a.iters
    spec = work / "spec.txt"
    spec.write_text("\n".join(L) + "\n")
    p = subprocess.run([str(Path(a.build) / "krun"), str(spec)], capture_output=True, text=True, check=False)
    times = [ln for ln in p.stdout.splitlines() if "timestaged" in ln]
    for ln in times[1:]:
        print(" ", ln)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
        return 1
    part = sum(bf16_round(bf16_decode(x[r]) @ bf16_decode(w[r]).T) for r in range(4))
    branch = bf16_round(part)
    br = branch / np.sqrt((branch**2).mean(1, keepdims=True) + 1e-12) * postw
    resid = bc * br + rc * np.concatenate(res).astype(np.float64)
    xref = bf16_round(resid / np.sqrt((resid**2).mean(1, keepdims=True) + 1e-12) * nextw)
    ok = True
    for r in range(4):
        xo = bf16_decode(np.fromfile(work / f"xo{r}.out", np.uint16).reshape(S, H))
        ok &= Hh.check(f"rank {r} (GPU {G[r]}) all-gathered x", xo, xref, 2e-2, 2e-2)
        got = np.fromfile(work / f"res{r}.out", np.float32).reshape(R, H)
        ok &= Hh.check(f"rank {r} residual", got, resid[r * R : (r + 1) * R], 1e-2, 1e-2)
        reset = all((np.fromfile(work / f"{n_}{r}.out", np.uint16) == SENT).all() for n_ in ("inbox", "xg"))
        print(f"  {'PASS' if reset else 'FAIL'} rank {r} inboxes reset to -0.0")
        ok &= reset
    print(f"SUMMARY: cross-GPU transport {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
