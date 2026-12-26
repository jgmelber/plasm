# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test and timing of k_cb_router_fused_ergo against numpy and the three kernels it replaces.

  python3 tests/router_fused_test.py check [--M 1,7,42] [--ranks 0,1,2,3] [--data normal|ties|wide|hot] [--tile 16|32]
  python3 tests/router_fused_test.py time  [--M 7,42,140] [--iters 40] [--tile 16|32]

check, for every M and rank:
  - logits of the fused kernel against float64 numpy, and against the current router GEMM
  - the current top-8 and bucket kernels run on the logits of the fused kernel: ids, weights and all
    tile tables must be the same bits; the same tables against a numpy version of the rules
  - the scratch is back at 0xFF: mail, and the partials of the dispatch before the last
time: both sequences back to back, one weight buffer a layer (NW of them, more than the MALL holds).

One GPU. --prefix is put before the krun command (GPU selection, locks). Exit status 1 on a mismatch.
"""

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("check", "time"))
ap.add_argument("--M", default="1,7,8,21,42,70,98,140,200,224")
ap.add_argument("--ranks", default="0,1,2,3")
ap.add_argument("--data", default="normal", choices=("normal", "ties", "wide", "hot"))
ap.add_argument("--tile", type=int, default=16, choices=(16, 32), help="rows an expert tile")
ap.add_argument("--runs", type=int, default=3, help="check: runs of the fused kernel before its outputs are read")
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--nw", type=int, default=84)
ap.add_argument("--image", default="k_cb_router_fused_ergo")
ap.add_argument("--spin", type=int, default=0x4000)
ap.add_argument("--build", default=os.environ.get("AR_KDIR", str(HERE.parent / "build")))
ap.add_argument("--krun", default=os.environ.get("AR_KRUN", str(HERE.parent.parent / "tep4/build/krun")))
ap.add_argument("--prefix", default=os.environ.get("KRUN_PREFIX", ""))
ap.add_argument("--work", default="/tmp/router_fused")
a = ap.parse_args()
Ms = [int(v) for v in a.M.split(",")]
ranks = [int(v) for v in a.ranks.split(",")]
wd = Path(a.work)
wd.mkdir(parents=True, exist_ok=True)
B = a.build
H, NE, MM, SCALE = 8192, 256, 224, np.uint32(0x403504F3)
BM = a.tile


def enc(f):
    u = np.ascontiguousarray(f, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def dec(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def cd(p, q):
    return -(-p // q)


def max_tiles(M):
    return min((8 * M + 64 * (BM - 1)) // BM, 64 * cd(M, BM), 8 * M)


rng = np.random.default_rng(5)
x = rng.standard_normal((MM, H), np.float32)
w = rng.standard_normal((NE, H), np.float32) * np.float32(2.5 / np.sqrt(H))
bias = rng.standard_normal(NE).astype(np.float32) * np.float32(0.05)
if a.data == "ties":  # groups of experts with the same weights and bias
    src = rng.integers(0, 24, NE)
    w = w[src]
    bias = bias[src]
if a.data == "wide":  # saturated scores (many are exactly 1.0) and very small ones
    w *= 12
if a.data == "hot":  # 6 experts that nearly every row takes: many tiles an expert
    bias[[3, 60, 64, 127, 130, 255]] += 0.6
xb, wb = enc(x), enc(w)
xb.tofile(wd / "x.bin")
wb.tofile(wd / "w.bin")
bias.tofile(wd / "bias.bin")


def krun(L, tag):
    p = wd / f"{tag}.txt"
    p.write_text("\n".join(L) + "\n")
    for _ in range(20):
        r = subprocess.run(shlex.split(a.prefix) + [a.krun, str(p)], capture_output=True, text=True)  # noqa: PLW1510
        if r.returncode != 75:
            break  # 75: the lock wrapper did not get the GPU
    if r.returncode:
        sys.exit(f"krun exit {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def dg(M):
    if M <= 64:
        return "k_cb_dense_router_e2_m32_n32_k128_b3_w4_s16_ergo", 32, 8, 16, 52192
    return "k_cb_dense_router_e2_m32_n64_k128_b4_w4_s8_wn2_ergo", 32, 4, 8, 104416


def head(k, block, grid, lds, kargs):
    return [f"kernel {B}/{k}.bin", f"block {block}", f"grid {grid}", f"lds {lds}", f"kargs {kargs}"]


def gemm(M, wn, lo):
    k, bm, nn, sk, lds = dg(M)
    return (
        head(k, 128, cd(M, bm) * nn * sk, lds, 96)
        + [f"arg 0 ptr {lo}", "arg 8 ptr x", f"arg 16 ptr {wn}"]
        + [f"arg {o} ptr {lo}" for o in (24, 32, 40, 48)]
        + ["arg 56 ptr gpart", "arg 64 ptr gcnt", f"arg 72 u32 {M}", f"arg 76 u32 {M}", "arg 80 null", "arg 88 null"]
    )


def top8(M, r, lo, t):
    return head("k_ergo_router", 32, M, 0, 48) + [
        f"arg 0 ptr ids{t}",
        f"arg 8 ptr wts{t}",
        f"arg 16 ptr {lo}",
        f"arg 24 u32 {r}",
        "arg 28 u32 64",
        f"arg 32 u32 {SCALE}",
        f"arg 36 u32 {M}",
        "arg 40 ptr bias",
    ]


def bucket(M, t):
    return head("k_cb_moe_bucket_fast" if BM == 16 else "k_cb_moe_bucket_m32_ergo", 256, 64, 2048, 64) + [
        f"arg 0 ptr ids{t}",
        f"arg 8 ptr te{t}",
        f"arg 16 ptr tt{t}",
        f"arg 24 ptr sl{t}",
        f"arg 32 ptr mt{t}",
        f"arg 40 u32 {M}",
        f"arg 44 u32 {max_tiles(M)}",
        "arg 48 u32 0",
        "arg 52 u32 0",
        "arg 56 u64 0",
    ]


prev = [0, 0]  # scratch buffer of the last fused dispatch, its rows


def fused(M, r, wn, lo, t):
    nt = cd(M, 48)
    p, mp = prev
    prev[:] = 1 - p, M
    return head(a.image, 32, nt * 256 + 1, 20992, 144) + [
        "arg 0 ptr x",
        f"arg 8 ptr {wn}",
        "arg 16 ptr bias",
        f"arg 24 ptr part{1 - p}",
        "arg 32 ptr mail",
        f"arg 40 ptr ids{t}",
        f"arg 48 ptr wts{t}",
        f"arg 56 ptr te{t}",
        f"arg 64 ptr tt{t}",
        f"arg 72 ptr sl{t}",
        f"arg 80 ptr mt{t}",
        f"arg 88 u32 {M}",
        f"arg 92 u32 {max_tiles(M)}",
        f"arg 96 u32 {r}",
        f"arg 100 u32 {SCALE}",
        "arg 104 ptr err",
        f"arg 112 ptr {lo}" if lo else "arg 112 null",
        f"arg 120 u32 {a.spin}",
        f"arg 124 u32 {nt}",
        f"arg 128 ptr part{p}",
        f"arg 136 u32 {mp}",
        f"arg 140 u32 {BM.bit_length() - 1}",
    ]


OUTS = (("ids", MM * 32), ("wts", MM * 32), ("te", 1024), ("tt", 16384), ("sl", MM * 32), ("mt", 64))


def outs(t):
    return [f"buf {n}{t} {s} fill 0xEE" for n, s in OUTS]


SCR = [f"buf part{i} {MM * 32768} fill 0xFF" for i in (0, 1)] + [
    "buf mail 4096 fill 0xFF",
    "buf err 4096 zero",
    "buf gpart 67108864 zero",
    "buf gcnt 65536 zero",
]
BASE = ["gpus 1", "on 0", f"buf x {MM * H * 2} file {wd}/x.bin", f"buf bias 1024 file {wd}/bias.bin"] + SCR


def buckets(ids, M):
    mt = max_tiles(M)
    te = np.full(256, -1, np.int32)
    tt = np.full((256, BM), -1, np.int32)
    sl = np.full((M, 8), -1, np.int32)
    t = 0
    for e in range(64):
        m, k = np.nonzero(ids == e)
        for i in range(0, len(m), BM):
            te[t] = e
            n = len(m[i : i + BM])
            tt[t, :n] = m[i : i + BM]
            sl[m[i : i + BM], k[i : i + BM]] = t * BM + np.arange(n)
            t += 1
    return te[:mt], tt[:t], sl, t


def check():
    cases = [(M, r) for M in Ms for r in ranks]
    bad = 0
    for i in range(0, len(cases), 24):
        bad += check_some(cases[i : i + 24])  # krun has 512 buffers
    print(f"{len(cases) - bad} of {len(cases)} ok")
    return bad


def check_some(cases):
    bad = 0
    ref = dec(xb).astype(np.float64) @ dec(wb).astype(np.float64).T
    L = BASE + [f"buf w0 {NE * H * 2} file {wd}/w.bin"]
    prev[:] = 0, 0
    for i, (M, r) in enumerate(cases):
        L += outs(f"n{i}") + outs(f"c{i}") + [f"buf ln{i} {MM * 1024} fill 0xEE", f"buf lc{i} {MM * 1024} fill 0xEE"]
        L += (
            sum((fused(M, r, "w0", f"ln{i}", f"n{i}") + ["run"] for _ in range(a.runs)), [])  # noqa: RUF017
            + [f"dump part{1 - prev[0]} {wd}/part{i}.bin"]
            + gemm(M, "w0", f"lc{i}")
            + ["run"]
            + top8(M, r, f"ln{i}", f"c{i}")
            + ["run"]
            + bucket(M, f"c{i}")
            + ["run"]
        )
        L += [f"dump {n}{t}{i} {wd}/{n}{t}{i}.bin" for n, _ in OUTS for t in "nc"] + [
            f"dump l{t}{i} {wd}/l{t}{i}.bin" for t in "nc"
        ]
        L += [f"dump mail {wd}/mail{i}.bin", f"dump err {wd}/err{i}.bin 0 4"]
    krun(L, "check")
    rd = lambda n, t: np.fromfile(wd / f"{n}.bin", t)
    for i, (M, r) in enumerate(cases):
        e = []
        err = rd(f"err{i}", np.uint32)[0]
        if err:
            e.append(f"error word {err:#x}")
        for s in ("part", "mail"):
            n = int((rd(f"{s}{i}", np.uint32) != 0xFFFFFFFF).sum())
            if n:
                e.append(f"{s}: {n} words not empty")
        ln, lc = rd(f"ln{i}", np.float32).reshape(MM, NE), rd(f"lc{i}", np.float32).reshape(MM, NE)
        d_ref, d_cur = np.abs(ln[:M] - ref[:M]).max(), np.abs(ln[:M] - lc[:M]).max()
        c_ref = np.abs(lc[:M] - ref[:M]).max()
        if not d_ref < 2e-5 * max(1.0, np.abs(ref[:M]).max()):
            e.append("logits")
        if (ln[M:].view(np.uint32) != 0xEEEEEEEE).any():
            e.append("logits past M")
        for n, _ in OUTS:
            p, q = rd(f"{n}n{i}", np.uint32), rd(f"{n}c{i}", np.uint32)
            if n == "mt":
                p, q = p[:1], q[:1]
            if (p != q).any():
                e.append(f"{n}: {int((p != q).sum())} words differ, first at {int(np.nonzero(p != q)[0][0])}")
        ids = rd(f"idsn{i}", np.int32).reshape(MM, 8)[:M]
        te, tt, sl, t = buckets(ids, M)
        if (
            rd(f"mtn{i}", np.uint32)[0] != t
            or (rd(f"ten{i}", np.int32)[: len(te)] != te).any()
            or (rd(f"ttn{i}", np.int32)[: t * BM].reshape(t, BM) != tt).any()
            or (rd(f"sln{i}", np.int32).reshape(MM, 8)[:M] != sl).any()
        ):
            e.append("tables against numpy")
        sc = 1 / (1 + np.exp(-ln[:M].astype(np.float64)))
        sel = sc.astype(np.float32) + bias
        top = np.sort(sel, 1)[:, ::-1][:, :8]
        loc = ids >= 0
        m = np.nonzero(loc)
        if np.abs(sel[m[0], ids[loc] + 64 * r] - top[m]).max(initial=0) > 1e-6:
            e.append("top-8 against numpy")
        nties = int((np.diff(np.sort(sel, 1)[:, -9:], axis=1) == 0).sum())
        print(
            f"M {M:3d} rank {r} {a.data}: {'FAIL ' + '; '.join(e) if e else 'ok'}  tiles {t}, max |logit| {np.abs(ref[:M]).max():.1f}, "
            f"err to float64 {d_ref:.2e} (current {c_ref:.2e}), new - current {d_cur:.2e}, equal neighbours in the top 9: {nties}"
        )
        bad += bool(e)
    return bad


def timing():
    L = (
        BASE
        + outs("n")
        + outs("c")
        + [f"buf lc {MM * 1024} zero"]
        + [f"buf w{i} {NE * H * 2} file {wd}/w.bin" for i in range(a.nw)]
    )
    lab = []
    r = ranks[0]
    prev[:] = 0, 0
    for M in Ms:
        for n in ("current", "fused"):
            L.append("stage clear")
            prev[1] = max(prev[1], M)  # the list repeats: its first dispatch also cleans up after the last
            for i in range(a.nw & ~1):
                if n == "fused":
                    L += fused(M, r, f"w{i}", None, "n") + ["stage"]
                else:
                    L += (
                        gemm(M, f"w{i}", "lc")
                        + ["stage"]
                        + top8(M, r, "lc", "c")
                        + ["stage"]
                        + bucket(M, "c")
                        + ["stage"]
                    )
            L.append(f"timestaged {a.warm} {a.iters}")
            lab.append((M, n))
    L.append(f"dump err {wd}/err.bin 0 4")
    o = krun(L, "time")
    t = [float(v) for v in re.findall(r": ([\d.]+) us a", o)]
    res = dict(zip(lab, t))
    if len(t) != len(lab):
        sys.exit(o)
    for M in Ms:
        print(
            f"M {M:3d}: current {res[M, 'current'] / (a.nw & ~1):6.2f} us, fused {res[M, 'fused'] / (a.nw & ~1):6.2f} us"
        )
    err = np.fromfile(wd / "err.bin", np.uint32)[0]
    if err:
        print(f"error word {err:#x}")
    return int(err != 0)


sys.exit(1 if (check() if a.mode == "check" else timing()) else 0)
