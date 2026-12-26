# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test and timing of k_cb_moe_scat_shadd_ergo against numpy and the pair it replaces (scatter, shared-row addition).

  python3 tests/scat_shadd_test.py check [--M 1,256,998] [--ranks 0,1,2,3] [--hot 2]
  python3 tests/scat_shadd_test.py time  [--M 998] [--iters 40]

check: every value against float64 numpy (BF16 rounding plus a small F32 error), the current pair likewise; rows without a
shared addend must also have the BF16 values of the current scatter, but for 1 in 1,000 that F32 rounding order may move. time: both sequences back to back, NW sets of norm vectors.
--hot n: n local experts that nearly every row takes. One GPU; --prefix goes before the krun command.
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
ap.add_argument("--M", default="1,7,256,512,998,1024,2042")
ap.add_argument("--ranks", default="0,3")
ap.add_argument("--hot", type=int, default=1)
ap.add_argument("--tile", type=int, default=64)
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--nw", type=int, default=62)
ap.add_argument("--images", default="k_cb_moe_scat_shadd_ergo")
ap.add_argument("--build", default=os.environ.get("AR_KDIR", str(HERE.parent / "build")))
ap.add_argument("--new-build", default=None)
ap.add_argument("--krun", default=os.environ.get("AR_KRUN", str(HERE.parent.parent / "tep4/build/krun")))
ap.add_argument("--prefix", default=os.environ.get("KRUN_PREFIX", ""))
ap.add_argument("--work", default="/tmp/scat_shadd")
a = ap.parse_args()
Ms = [int(v) for v in a.M.split(",")]
ranks = [int(v) for v in a.ranks.split(",")]
H, BM = 8192, a.tile
wd = Path(a.work)
wd.mkdir(parents=True, exist_ok=True)
B = a.build
NB = a.new_build or B
EPS = np.float32(1e-12)


def enc(f):
    u = np.ascontiguousarray(f, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def dec(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


rng = np.random.default_rng(11)


def tables(M):  # 8 of 256 experts a row, rank 0 owns 0..63; hot experts first
    p = rng.random((M, 256))
    p[:, : a.hot] += 0.93
    p[:, 128:140] += 0.5
    top = np.argsort(-p, 1)[:, :8].astype(np.int32)
    ids = np.where(top < 64, top, -1).astype(np.int32)
    te, sl, t = [], np.full((M, 8), -1, np.int32), 0
    for e in range(64):
        m, k = np.nonzero(ids == e)
        for i in range(0, len(m), BM):
            te.append(e)
            sl[m[i : i + BM], k[i : i + BM]] = t * BM + np.arange(len(m[i : i + BM]))
            t += 1
    w = rng.random((M, 8), np.float32) * 0.6 + 0.05
    w[ids < 0] = 0
    return ids, sl, w, np.array(te + [-1], np.int32), t


def krun(L, tag):
    p = wd / f"{tag}.txt"
    p.write_text("\n".join(L) + "\n")
    for _ in range(3):
        r = subprocess.run(shlex.split(a.prefix) + [a.krun, str(p)], capture_output=True, text=True)  # noqa: PLW1510
        if r.returncode != 75:
            break
    if r.returncode:
        sys.exit(f"krun exit {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def rows(M, r):
    q = (M + 3) // 4
    r0 = min(M, r * q)
    return r0, min(M - r0, q)


def head(k, block, grid, lds, kargs, d):
    return [f"kernel {d}/{k}.bin", f"block {block}", f"grid {grid}", f"lds {lds}", f"kargs {kargs}"]


def cur(M, r, en, out, go):
    r0, n = rows(M, r)
    L = head("k_cb_ergo_moe_norm_scatter_y16_ergo", 256, M, 64, 64, B) + [
        f"arg 0 ptr {out}",
        "arg 8 ptr y",
        f"arg 16 ptr sl{M}",
        f"arg 24 ptr w{M}",
        f"arg 32 ptr {en}",
        f"arg 40 ptr te{M}",
        f"arg 48 u32 {M}",
        f"arg 52 f32 {EPS}",
        f"arg 56 u32 {BM.bit_length() - 1}",
        "arg 60 u32 0",
        go,
    ]
    if n:
        L += head("k_cb_ergo_norm_add_bf16_rows", 256, n, 32, 32, B) + [
            f"arg 0 ptr {out} {r0 * 16384}",
            "arg 8 ptr sh",
            "arg 16 ptr shn",
            "arg 24 f32 1.0",
            "arg 28 u32 8192",
            go,
        ]
    return L


def new(M, r, en, out, go, image):
    r0, n = rows(M, r)
    return head(image, 256, M, 256, 80, NB) + [
        f"arg 0 ptr {out}",
        "arg 8 ptr y",
        f"arg 16 ptr sl{M}",
        f"arg 24 ptr w{M}",
        f"arg 32 ptr {en}",
        f"arg 40 ptr id{M}",
        f"arg 48 u32 {M}",
        f"arg 52 f32 {EPS}",
        f"arg 56 u32 {r0}",
        f"arg 60 u32 {n}",
        "arg 64 ptr sh",
        "arg 72 ptr shn",
        go,
    ]


T = {M: tables(M) for M in Ms}
nt = max(t[4] for t in T.values())
y = enc(rng.standard_normal((257, H), np.float32) * np.exp(rng.standard_normal((257, 1), np.float32)))
yr = lambda s: y[s % 257]  # tile row s
np.concatenate([y] * (nt * BM // 257 + 1))[: nt * BM].tofile(wd / "y.bin")
sh = enc(rng.standard_normal((max(Ms), H), np.float32) * 0.3)
sh.tofile(wd / "sh.bin")
en = rng.standard_normal((64, H), np.float32) * 0.2 + 1
en.tofile(wd / "en.bin")
shn = rng.standard_normal(H).astype(np.float32) * 0.2 + 1
shn.tofile(wd / "shn.bin")
L0 = [
    "gpus 1",
    "on 0",
    f"buf y {nt * BM * 16384} file {wd}/y.bin",
    f"buf sh {max(Ms) * 16384} file {wd}/sh.bin",
    f"buf shn 32768 file {wd}/shn.bin",
]
for M, (ids, sl, w, te, t) in T.items():
    for n, v in (("id", ids), ("sl", sl), ("w", w), ("te", te)):
        v.tofile(wd / f"{n}{M}.bin")
        L0.append(f"buf {n}{M} {v.nbytes} file {wd}/{n}{M}.bin")
imgs = a.images.split(",")
if a.mode == "check":
    bad = 0
    L = L0 + [f"buf en {64 * H * 4} file {wd}/en.bin"]
    cases = [(M, r) for M in Ms for r in ranks]
    for i, (M, r) in enumerate(cases):
        L += [
            f"buf c{i} {M * 16384} fill 0xEE",
            f"buf n{i} {M * 16384 + 16384} fill 0xEE",
            f"buf m{i} {M * 16384} fill 0xEE",
        ]
        L += (
            cur(M, r, "en", f"c{i}", "run")
            + new(M, r, "en", f"n{i}", "run", imgs[0])
            + new(M, r, "en", f"m{i}", "run", imgs[0])
        )
        L += [f"dump {n}{i} {wd}/{n}{i}.bin" for n in "cnm"]
    krun(L, "check")
    for i, (M, r) in enumerate(cases):
        ids, sl, w, te, t = T[M]
        r0, n = rows(M, r)
        e = []
        c, nn, m = (np.fromfile(wd / f"{q}{i}.bin", np.uint16) for q in "cnm")
        if (nn[M * H :] != 0xEEEE).any():
            e.append("wrote past M")
        nn = nn[: M * H].reshape(M, H)
        c = c.reshape(M, H)
        m = m.reshape(M, H)
        if (nn != m).any():
            e.append("differs from run to run")
        plain = np.ones(M, bool)
        plain[r0 : r0 + n] = False
        d = int((nn[plain] != c[plain]).sum())
        if d > 1e-3 * plain.sum() * H:
            e.append(
                f"{d} words differ in rows without addend, rows {np.unique(np.nonzero((nn != c) & plain[:, None])[0])[:8]}"
            )
        ref = np.zeros((M, H))
        nrm = lambda v: v / np.sqrt((v**2).mean(-1, keepdims=True) + 1e-12)
        for q in range(M):
            for k in range(8):
                if sl[q, k] >= 0:
                    ref[q] += w[q, k] * nrm(dec(yr(sl[q, k])).astype(np.float64)) * en[ids[q, k]]
            if r0 <= q < r0 + n:
                ref[q] += nrm(dec(sh[q - r0]).astype(np.float64)) * shn
        en_, ec = np.abs(dec(nn) - ref), np.abs(dec(c) - ref)
        tol = np.abs(ref) * 2.0**-8 + 4e-6
        if (en_ > tol).any():
            e.append(f"{int((en_ > tol).sum())} values off numpy")
        s = slice(r0, r0 + n)
        rt = enc(ref.astype(np.float32))
        print(
            f"M {M:4d} rank {r}: {'FAIL ' + '; '.join(e) if e else 'ok'}  tiles {t}, routes a row {(sl >= 0).sum(1).mean():.2f} (max {(sl >= 0).sum(1).max()}), rows with addend {n}, other rows {d} words off the current scatter: "
            f"max error {en_[s].max(initial=0):.2e} (current {ec[s].max(initial=0):.2e}), not the rounded float64 value {(nn[s] != rt[s]).mean() if n else 0:.4f} (current {(c[s] != rt[s]).mean() if n else 0:.4f})",
            flush=True,
        )
        bad += bool(e)
    print(f"{len(cases) - bad} of {len(cases)} ok")
    sys.exit(bad > 0)
L = L0 + [f"buf en{i} {64 * H * 4} file {wd}/en.bin" for i in range(a.nw)] + [f"buf out {max(Ms) * 16384} zero"]
lab = []
for M in Ms:
    for n in ["current"] + imgs:
        L.append("stage clear")
        for i in range(a.nw):
            L += (
                cur(M, ranks[0], f"en{i}", "out", "stage")
                if n == "current"
                else new(M, ranks[0], f"en{i}", "out", "stage", n)
            )
        L.append(f"timestaged {a.warm} {a.iters}")
        lab.append((M, n))
o = krun(L, "time")
t = [float(v) for v in re.findall(r": ([\d.]+) us a", o)]
if len(t) != len(lab):
    sys.exit(o)
res = dict(zip(lab, t))
for M in Ms:
    print(
        f"M {M:4d} rank {ranks[0]} (routes a row {(T[M][1] >= 0).sum(1).mean():.2f}, max {(T[M][1] >= 0).sum(1).max()}): "
        + ", ".join(f"{n} {res[M, n] / a.nw:6.2f} us" for n in ["current"] + imgs)
    )
