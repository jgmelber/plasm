# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Test the kernels of --lm-dense, --dsp-lm-rows and --dsp-fast-norm on one GPU.

LM head: k_cb_lmhead_m{48,96}_ergo (up to 48 / 96 rows), ergo_dense_lmhead and the current
k_cb_gemm_bf16_m{16,64}_n64_ab against numpy (float64). The current image must be within 1e-4 of the
float64 result, ergo_dense_lmhead within twice the current one's largest error, the other two must give
the current one's bits, and the output rows behind the last one must keep theirs.
Norms: k_dsp_final_norm and k_dsp_trunk_norm must give the bits of k_df_dyn_conv_res_rmsnorm, in y and
(trunk) in the updated res_x, also for signed zeros, denormals and values whose squares overflow.
Same options as test_topk_hist_ergo.py; --time also times the drafter's norm + LM head and the target's
LM head + top-K, current pair against new pair.
"""

import argparse
import os
import re
import sys

import numpy as np
from test_topk_hist_ergo import NEW, OLD, ROW, Bench, V

D = 8192
SLOT = 8  # rows of a request in the drafter block
GUARD = 0xDEADBEEF
EPS = 0x2B8CBCCC  # DSP_RMS_EPS_F32
KDRAFT = 6


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def f64(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


class LmHead(Bench):
    def setup(self, rows):
        self.x = bf16(np.random.default_rng(31).normal(0, 1, (rows, D)).astype(np.float32))
        self.x.tofile(self.path("x"))
        # 1 GiB: 16 shifted copies of 4096 random rows; a file of an earlier run is used if it is the same
        self.block = bf16(np.random.default_rng(41).normal(0, 0.02, (4096, D)).astype(np.float32))
        p = self.path("wlm")
        if not (
            os.path.exists(p)
            and os.path.getsize(p) == V * D * 2
            and np.array_equal(np.fromfile(p, np.uint16, self.block.size), self.block.ravel())
        ):
            with open(p, "wb") as f:
                for i in range(V // 4096):
                    np.roll(self.block, 37 * i, axis=1).tofile(f)
        self.bufs = [f"buf x {rows * D * 2} file {self.path('x')}", f"buf w {V * D * 2} file {self.path('wlm')}"]

    def logits(self, m):
        x = f64(self.x[:m])
        return np.concatenate([x @ f64(np.roll(self.block, 37 * i, axis=1)).T for i in range(V // 4096)], axis=1)

    def current(self, m, x="x", y="y"):  # the image cb_disp_gemm_bf16_opt picks
        t, lds = (16, 34560) if m <= 16 else (64, 55296)
        return [
            f"kernel {self.a.build}/k_cb_gemm_bf16_m{t}_n64_ab.bin",
            "block 32",
            f"grid {(m + t - 1) // t * 1024}",
            f"lds {lds}",
            "kargs 48",
            f"arg 0 ptr {y}",
            f"arg 8 ptr {x}",
            "arg 16 ptr w",
            f"arg 24 u32 {m}",
            f"arg 28 u32 {V}",
            f"arg 32 u32 {D}",
            "arg 36 u32 1",
        ]

    def switched(self, m, x="x", y="y"):  # with --lm-dense 1
        return (self.current if m <= 16 else self.small if m <= 96 else self.dense)(m, x, y)

    def small(self, m, x="x", y="y", bm=0):
        bm = bm or (48 if m <= 48 else 96)
        blk, grid, lds = {48: (64, 512, 126720), 96: (256, 256, 202752)}[bm]
        return [
            f"kernel {self.a.build}/k_cb_lmhead_m{bm}_ergo.bin",
            f"block {blk}",
            f"grid {grid}",
            f"lds {lds}",
            "kargs 32",
            f"arg 0 ptr {y}",
            f"arg 8 ptr {x}",
            "arg 16 ptr w",
            f"arg 24 u32 {m}",
        ]

    def dense(self, m, x="x", y="y"):
        return (
            [
                f"kernel {self.a.build}/ergo_dense_lmhead.bin",
                "block 128",
                f"grid {(m + 127) // 128 * 512}",
                "lds 147424",
                "kargs 96",
            ]
            + [f"arg {o} ptr {y}" for o in (0, 24, 32, 40, 48)]
            + [f"arg 8 ptr {x}", "arg 16 ptr w", f"arg 72 u32 {m}", f"arg 76 u32 {m}"]
        )


def test_gemm(a, ms):
    b, bad = LmHead(a), 0
    b.setup(max(ms))
    for m in ms:
        n = m + 2  # two guard rows
        np.full(n * V, GUARD, np.uint32).tofile(b.path("guard"))
        L = b.bufs + [f"buf y {n * ROW} zero"]
        ks = {"cur": b.current(m), "dense": b.dense(m)}
        ks |= {f"m{bm}": b.small(m, bm=bm) for bm in (48, 96) if m <= bm}
        for tag, k in ks.items():
            L += [f"load y {b.path('guard')}"] + k + ["run", f"dump y {b.path(tag)} 0 {n * ROW}"]
        b.run("lmhead", L)
        ref, err, bits = b.logits(m), {}, {}
        for tag in ks:
            y = np.fromfile(b.path(tag), np.float32).reshape(n, V)
            err[tag] = np.abs(y[:m] - ref).max()
            bits[tag] = y[:m].tobytes()
            if (y[m:].view(np.uint32) != GUARD).any():
                bad += 1
                print(f"  FAIL rows {m}: {tag} image wrote behind the last row")
        ok = (
            err["cur"] < 1e-4
            and err["dense"] <= 2 * err["cur"]
            and all(bits[t] == bits["cur"] for t in ks if t[0] == "m")
        )
        bad += not ok
        print(
            f"LM head, {m:3d} rows: largest error "
            + ", ".join(f"{t} {e:.2e}" for t, e in err.items())
            + f" (logits up to {np.abs(ref).max():.1f}) {'ok' if ok else 'FAIL'}",
            flush=True,
        )
    return bad


class Norm(LmHead):
    """x_ar, res_x: random rows of very different size, with special values mixed in; w: random weights."""

    def setup(self, c, special=True):
        rng = np.random.default_rng(37)
        n = c * SLOT
        scale = 10.0 ** rng.uniform(-3, 3, (n, 1))
        self.ar = (rng.normal(0, 1, (n, D)) * scale).astype(np.float32)
        self.res = (rng.normal(0, 3, (n, D)) * scale).astype(np.float32)
        if special:
            tiny = np.float32(1e-41)
            v = np.array([0.0, -0.0, tiny, -tiny, 1.2e-38, -1.2e-38, 2.0**-149, -(2.0**-149)], np.float32)
            for a in (self.ar, self.res):  # half the rows: 40% special values, often in both inputs
                m = (rng.random((n, D)) < 0.4) & (np.arange(n)[:, None] % 2 == 0)
                a[m] = rng.choice(v, m.sum())
            self.ar[1], self.res[1] = -0.0, -0.0  # zero rows, one after a row of either sign
            big = np.float32([1e19, -1e19, 3e38, -3e38, 1e30])
            self.ar[3, ::7] = rng.choice(big, len(range(0, D, 7)))
            self.res[5, ::5] = rng.choice(big, len(range(0, D, 5)))
            self.ar[6], self.res[6] = v[rng.integers(0, 4, D)], v[rng.integers(0, 4, D)]
        self.wn = bf16(rng.normal(1, 0.3, D).astype(np.float32))
        base = np.zeros((2, 2, D), np.uint16)
        base[1, 0] = 0x3F80
        for n_, v in (("ar", self.ar), ("res", self.res), ("wn", self.wn), ("base", base)):
            v.tofile(self.path(n_))
        return [
            f"buf ar {n * D * 4} file {self.path('ar')}",
            f"buf res {n * D * 4} file {self.path('res')}",
            f"buf wn {D * 2} file {self.path('wn')}",
            f"buf base {4 * D * 2} file {self.path('base')}",
            f"buf dyn {n * D} zero",
        ]

    def old(self, c, y="yo"):
        return [
            f"kernel {self.a.dsbuild}/k_df_dyn_conv_res_rmsnorm.bin",
            "block 256",
            f"grid {c * SLOT}",
            "lds 32",
            "kargs 96",
            f"arg 0 ptr {y}",
            "arg 16 ptr ar",
            "arg 24 ptr dyn",
            "arg 32 ptr base",
            "arg 40 ptr res",
            "arg 48 ptr wn",
            f"arg 56 u32 {c * SLOT}",
            f"arg 60 u32 {EPS:#x}",
        ]

    def trunk(self, c, y="yt"):
        return [
            f"kernel {self.a.dsbuild}/k_dsp_trunk_norm.bin",
            "block 256",
            f"grid {c * SLOT}",
            "lds 32",
            "kargs 48",
            f"arg 0 ptr {y}",
            "arg 8 ptr ar",
            "arg 16 ptr res",
            "arg 24 ptr wn",
            f"arg 40 u32 {EPS:#x}",
        ]

    def new(self, c, k, y="yn"):
        return [
            f"kernel {self.a.dsbuild}/k_dsp_final_norm.bin",
            "block 256",
            f"grid {c * k}",
            "lds 32",
            "kargs 48",
            f"arg 0 ptr {y}",
            "arg 8 ptr ar",
            "arg 16 ptr res",
            "arg 24 ptr wn",
            f"arg 32 u32 {k}",
            f"arg 36 u32 {65535 // k + 1}",
            f"arg 40 u32 {EPS:#x}",
        ]


def test_norm(a, cases):
    b, bad = Norm(a), 0
    for c, k in cases:
        bufs, n, m = b.setup(c), c * SLOT, c * k
        for name, rows in (("gn", m + 2), ("gt", n + 2)):  # two guard rows
            np.full(rows * D, 0xBEEF, np.uint16).tofile(b.path(name))
        L = bufs + [
            f"buf yo {n * D * 2} zero",
            f"buf yn {(m + 2) * D * 2} file {b.path('gn')}",
            f"buf yt {(n + 2) * D * 2} file {b.path('gt')}",
        ]
        L += b.new(c, k) + ["run", f"dump yn {b.path('yn')}", f"dump res {b.path('resn')}"]
        L += b.trunk(c) + ["run", f"dump yt {b.path('yt')}", f"dump res {b.path('rest')}", f"load res {b.path('res')}"]
        L += b.old(c) + ["run", f"dump yo {b.path('yo')}", f"dump res {b.path('reso')}"]
        b.run("norm", L)
        yo, yn, yt = (np.fromfile(b.path(p), np.uint16).reshape(-1, D) for p in ("yo", "yn", "yt"))
        rn, rt, ro = (np.fromfile(b.path(p), np.uint32).reshape(-1, D) for p in ("resn", "rest", "reso"))
        src = np.arange(m) // k * SLOT + np.arange(m) % k
        same = [np.array_equal(yn[:m], yo[src]), np.array_equal(yt[:n], yo), np.array_equal(rt, ro)]
        kept = (
            (yn[m:] == 0xBEEF).all()
            and (yt[n:] == 0xBEEF).all()
            and np.array_equal(rn, b.res.ravel().view(np.uint32).reshape(-1, D))
        )
        with np.errstate(over="ignore", invalid="ignore"):
            h = b.res.astype(np.float64) + b.ar
            ref = h * f64(b.wn) / np.sqrt((h * h).mean(axis=1, keepdims=True) + 1e-12)
        fine = np.setdiff1d(np.arange(n), [3, 5])  # the squares of these rows overflow in float32
        err = np.abs(f64(yt[fine]) - ref[fine]).max() / np.abs(ref[fine]).max()
        ok = all(same) and kept and err < 2.0**-8 and (yo != 0).any()
        bad += not ok
        print(
            f"norms, {c:2d} requests, K {k}: bits of final y {same[0]}, trunk y {same[1]}, trunk res_x {same[2]}; other "
            f"memory {'kept' if kept else 'CHANGED'}, error against float64 {err:.1e} {'ok' if ok else 'FAIL'}",
            flush=True,
        )
    return bad


def timing(a):
    b, top = Norm(a), 32
    LmHead.setup(b, 448)
    L = b.bufs + Norm.setup(b, top, special=False)  # equal logits would take the slow path of the top-K
    np.full(448, 0.8, np.float32).tofile(b.path("temps"))
    L += [
        f"buf yo {448 * D * 2} file {b.path('x')}",
        f"buf yn {448 * D * 2} file {b.path('x')}",
        f"buf y {448 * ROW} zero",
        f"buf temps 1792 file {b.path('temps')}",
        "bufgtt cand 262144 zero",
        "bufgtt stats 4096 zero",
    ]
    cs, k = [1, 3, 6, 10, 14, 20, 32], KDRAFT
    pair = lambda p, q: ["stage clear"] + p + ["stage"] + q + ["stage", "timestaged 3 40"]
    topk = lambda n, r: [v.replace("ptr logits", "ptr y") for v in b.kernel(n, r, ROW)]
    for c in cs:
        L += b.trunk(c, "yn") + ["time 3 40"]
        for p in (b.old(c), b.new(c, k), b.current(c * SLOT), b.switched(c * SLOT), b.switched(c * k)):
            L += p + ["time 3 40"]
        L += pair(b.old(c), b.current(c * SLOT, "yo")) + pair(b.old(c), b.switched(c * SLOT, "yo"))
        L += pair(b.new(c, k), b.current(c * k, "yn")) + pair(b.new(c, k), b.switched(c * k, "yn"))
    for r in [7 * c for c in cs + [64]]:
        for g, t in ((b.current, OLD), (b.current, NEW), (b.switched, NEW)):
            L += pair(g(r, "yo"), topk(t, r))
        L += b.current(r, "yo") + ["time 3 40"] + b.switched(r, "yo") + ["time 3 40"]
    us = [float(v) for v in re.findall(r"^time[^:]*: ([0-9.]+) us", b.run("lmhead_time", L), re.MULTILINE)]
    print(
        "drafter, us:  c   norm old  trunk  final | LM head current  switch 8c  switch Kc | norm + LM head: current"
        "  --lm-dense  --dsp-lm-rows   both"
    )
    for c in cs:
        tr, t, us = us[0], us[1:10], us[10:]
        print(
            f"             {c:2d} {t[0]:9.2f} {tr:6.2f} {t[1]:6.2f} | {t[2]:15.2f} {t[3]:10.2f} {t[4]:10.2f} |"
            f" {t[5]:23.2f} {t[6]:11.2f} {t[7]:14.2f} {t[8]:6.2f}"
        )
    print("target, us: rows  LM head current switch | LM head + top-K: current  new top-K  both")
    for r in [7 * c for c in cs + [64]]:
        t, us = us[:5], us[5:]
        print(f"            {r:4d} {t[3]:16.2f} {t[4]:6.2f} | {t[0]:24.2f} {t[1]:10.2f} {t[2]:5.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krun", required=True)
    ap.add_argument("--build", required=True, help="serve/build")
    ap.add_argument("--dsbuild", required=True, help="serve/dspark/build")
    ap.add_argument("--work", required=True)
    ap.add_argument("--launch", default="")
    ap.add_argument("--rows", default="1,6,16,17,18,31,32,33,36,42,47,48,49,60,64,65,84,98,120,127,128,129,192,256")
    ap.add_argument("--first", action="store_true", help="the first row count only")
    ap.add_argument("--norm", action="store_true", help="norms only")
    ap.add_argument("--lm", action="store_true", help="LM heads only")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()
    ms = [int(v) for v in a.rows.split(",")]
    norms = [(1, 1)] + [(c, 1 + (c + 4) % 8) for c in range(1, 33)] + [(6, 6), (14, 6), (33, 3), (64, 7), (64, 8)]
    if a.time_only:
        return timing(a)
    bad = 0 if a.lm else test_norm(a, norms[:1] if a.first else norms)
    if not a.norm:
        bad += test_gemm(a, ms[:1] if a.first else ms)
    if a.time and not bad:
        timing(a)
    print("FAILED" if bad else "PASSED")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
