# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""4-GPU test + timing of whole all-reduce sequences: the producer of the BF16 partials, then the all-reduce + tail.

  python3 tests/ar_push_bench.py --seq attn|ffn --impl cur2,cur1,new --M 42,98 [--check] [--time N] [--only prod|tail]
  python3 tests/ar_push_bench.py --seq attn,ffn --M 7 --fault

  attn: o_proj GEMM (the image cb_disp_dense picks for M), all-reduce + residual blend + norms
  ffn : k_cb_ergo_moe_norm_scatter_y16_ergo, the same with an addend (the shared expert's normed rows)

  ffnb: the FFN of large steps: expert scatter + the token-parallel shared expert's normed rows (a quarter of the rows a GPU),
        no addend. cur2: k_cb_ergo_moe_norm_scatter_y16_ergo, k_cb_ergo_norm_add_bf16_rows, all-reduce; own:
        k_cb_scat_opush_ergo, k_cb_ar2p_tail_tp4_ergo

  cur2: producer -> local partial, barrier, two-hop k_cb_ar_tail_tp4_ergo
  cur1: producer -> local partial, barrier, one-hop k_cb_ar1w_tail_tp4_ergo
  new : attn: push image of the GEMM, then k_cb_ar1p_tail_tp4_ergo; ffn: k_cb_scat_ar1p_tail_tp4_ergo (one dispatch)
  own : attn: owner-push image of the GEMM (own-b6, own-b4, own-m64: which; own-b4x: one workgroup a CU), then
        k_cb_ar2p_tail_tp4_ergo

--time runs NL staged layers an iteration, each with its own weights, norm vectors and buffers (so the weights are not
in the last-level cache), and prints the time of one layer: the median of 7 repeats and their range. --check runs one layer four times (the residual is updated in
place, the inbox slots go round) and compares res / out with float64 numpy (attn: from the dumped partials, ffn: from the raw inputs); it also checks that the four GPUs
hold the same bits and that every inbox range is back at the 0x8000 sentinel (ffn: with rows whose experts are all on
one GPU). --fault: rank 3 never pushes and the poll
limit is short; the tails of 'new' / 'own' that wait for it must leave with their error code (lamp_err.inc) in lamp_err.
Environment: AR_KRUN = command that runs krun (it may take a lock), AR_KDIR = image directory, AR_WORK = scratch directory;
AR_KRUN_MULTI=1: AR_KRUN takes every spec at once and prints a line '== spec' before the output of each.
No timeout is put around krun: it has its own.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KD = Path(os.environ.get("AR_KDIR", HERE.parent / "build"))
KRUN = shlex.split(os.environ.get("AR_KRUN", str(HERE.parent.parent / "tep4/build/krun")))
WORK = Path(os.environ.get("AR_WORK", "ar_work"))
H = 8192
OWN_OFF = 8 << 20  # k_cb_ar2p_tail_tp4_ergo: the own partial in the RS inbox
INBOX = 192 << 20
NEAR = 4  # see exact_partials
REPEAT = 7  # timed repeats of --time N iterations
# ergo_dense_sel.inc, site WO: (M_max, image, BM, N / BN, SPLIT_K, LDS)
WO = [
    (16, "k_cb_dense_wo_e0_m16_n128_k64_b4_w4_s4_wn2_ergo", 16, 64, 4, 82912),
    (32, "k_cb_dense_wo_e0_m32_n128_k64_b6_w4_s2_wn2_ergo", 32, 64, 2, 138208),
    (64, "k_cb_dense_wo_e0_m64_n64_k64_b6_w4_s2_wn2_ergo", 64, 128, 2, 110560),
    (256, "k_cb_dense_wo_e0_m64_n128_k64_b6_w4_s1_ergo", 64, 64, 1, 165856),
    (512, "k_cb_dense_wo_e0_m128_n128_k64_b6_w4_s1_ergo", 128, 64, 1, 221152),
    (4096, "k_cb_dense_wo_e0_m128_n128_k64_b4_w4_s1_ergo", 128, 64, 1, 147424),
]


OPUSH = {"b6": WO[4], "b4": WO[5], "m64": WO[3], "b4x": WO[5][:5] + (200000,)}
two_hop = lambda im: im == "cur2" or im.startswith("own")  # the sum is rounded to BF16 between the hops


def b2f(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def f2b(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def san(u):
    u = u.copy()
    u[u == 0x8000] = 0
    return u


def tshift(M):
    return 6 if M >= 680 else 5 if M >= 128 else 4  # rows of an expert tile, as the engine picks them (ffnb)


def shrows(M, g):
    """The shared expert's rows of GPU g: r0, n."""
    q = -(-M // 4)
    r0 = min(M, g * q)
    return r0, min(M - r0, q)


def irms(x):
    return 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-12)


class Spec:
    def __init__(self):
        self.L = ["gpus 4"]

    def add(self, *l):
        self.L += l

    def stage(self, g, img, block, grid, lds, kargs, args):
        self.L += [f"on {g}", f"kernel {img}", f"block {block}", f"grid {grid}", f"lds {lds}", f"kargs {kargs}"]
        for off, ty, *v in args:
            self.L.append(f"arg {off:#x} {ty} " + " ".join(str(x) for x in v))
        self.L.append("stage")

    def queue(self, wd, name, done):
        """Write the spec; done(stdout) is called after run_jobs() ran it."""
        f = wd / f"{name}.txt"
        f.write_text("\n".join(self.L) + "\n")
        JOBS.append((f, done))


JOBS = []


def run_jobs():
    """All queued specs in one KRUN command (AR_KRUN may take a lock around the lot: it gets every spec as an argument)."""
    multi = os.environ.get("AR_KRUN_MULTI") == "1"
    for grp in [JOBS] if multi else [[j] for j in JOBS]:
        p = subprocess.run(KRUN + [str(f) for f, _ in grp], capture_output=True, text=True)  # noqa: PLW1510
        if p.returncode:
            print((p.stdout + p.stderr)[-3000:])
            sys.exit(f"krun rc={p.returncode}")
        parts = p.stdout.split("== spec ")[1:] if multi else [p.stdout]
        for (_, done), out in zip(grp, parts):
            done(out)


def data(M, seq, wd, NL, seed, skew=False):
    """Files of one test case (same for every impl). skew: some rows with 8, 7 and 6 of their 8 experts on one GPU."""
    rng = np.random.default_rng(seed + M)
    v = lambda lo, hi: rng.uniform(lo, hi, H).astype(np.float32)
    for k, t in dict(pw=v(0.2, 2), bc=v(0.05, 0.5), rc=v(0.5, 1), nw=v(0.2, 2)).items():  # noqa: C408
        t.tofile(wd / f"{k}.bin")
    (rng.standard_normal((M, H)) * 3).astype(np.float32).tofile(wd / "res.bin")
    (rng.standard_normal((M, H)) * 1.5).astype(np.float32).tofile(wd / "add.bin")
    if seq == "attn":
        for g in range(4):
            x = (rng.standard_normal((M, 2048)) * (0.5 + g)).astype(np.float32)
            x[rng.random((M, 2048)) < 0.01] = 0
            f2b(x).tofile(wd / f"x{g}.bin")
            w = (rng.standard_normal((H, 2048)) * 0.02).astype(np.float32)
            w[rng.integers(0, H, 40)] = 0  # zero rows: +-0.0 partials
            f2b(w).tofile(wd / f"w{g}.bin")
        return
    # ffn: 8 distinct experts a row out of 256; expert e on GPU e // 64; 16-row tiles, one expert a tile
    ex = np.stack([rng.permutation(256)[:8] for _ in range(M)])
    tw = rng.uniform(0.05, 1, (M, 8)).astype(np.float32)
    for m in range(M) if skew else []:
        n = (0, 8, 7, 6, 8, 7, 0, 0)[m % 8]
        g = (m // 8 + m % 8) % 4
        if n:
            ex[m] = rng.permutation(
                np.r_[g * 64 + rng.permutation(64)[:n], (g * 64 + 64 + rng.permutation(192)[: 8 - n]) % 256]
            )
    tw.tofile(wd / "tw.bin")
    BM = 1 << tshift(M) if seq == "ffnb" else 16
    if seq == "ffnb":
        v(0.2, 2).tofile(wd / "sn.bin")
    for g in range(4):
        if seq == "ffnb":
            r0, n = shrows(M, g)  # noqa: RUF059
            y = (rng.standard_normal((max(n, 1), H)) * (1.3 - 0.2 * g)).astype(np.float32)
            y[rng.random(y.shape) < 0.002] = 0
            f2b(y).tofile(wd / f"xs{g}.bin")
        slot = np.full((M, 8), -1, np.int32)
        te = []
        fill = {}
        for m in range(M):
            for k in range(8):
                if ex[m, k] // 64 != g:
                    continue
                e = int(ex[m, k] % 64)
                if e not in fill or fill[e][1] == BM:
                    fill[e] = [len(te), 0]
                    te.append(e | (BM << 8))
                slot[m, k] = fill[e][0] * BM + fill[e][1]
                fill[e][1] += 1
        nt = max(len(te), 1)
        te = np.array((te + [0])[:nt] if te else [0], np.int32)
        slot.tofile(wd / f"slot{g}.bin")
        te.tofile(wd / f"te{g}.bin")
        y = (rng.standard_normal((nt * BM, H)) * (0.3 + g)).astype(np.float32)
        y[rng.random(y.shape) < 0.002] = 0
        f2b(y).tofile(wd / f"y{g}.bin")
        rng.uniform(0.2, 2, (64, H)).astype(np.float32).tofile(wd / f"en{g}.bin")


def bufs(S, M, seq, wd, NL):
    sz = lambda n: (wd / n).stat().st_size
    for g in range(4):
        S.add(
            f"on {g}",
            f"bufp2p rs{g} {INBOX} u16 0x8000",
            f"bufp2p ag{g} {INBOX} u16 0x8000",
            f"buf part{g} {64 << 20} zero",
            f"buf cnt{g} 65536 zero",
        )
        if seq == "attn":
            S.add(f"buf x{g} {M * 4096} file {wd}/x{g}.bin")
        else:
            S.add(
                f"buf y{g} {sz(f'y{g}.bin')} file {wd}/y{g}.bin",
                f"buf slot{g} {M * 32} file {wd}/slot{g}.bin",
                f"buf te{g} {sz(f'te{g}.bin')} file {wd}/te{g}.bin",
                f"buf tw{g} {M * 32} file {wd}/tw.bin",
            )
            if seq == "ffnb":
                S.add(f"buf xs{g} {sz(f'xs{g}.bin')} file {wd}/xs{g}.bin", f"buf sn{g} {H * 4} file {wd}/sn.bin")
        for l in range(NL):
            S.add(f"buf a{g}_{l} {M * H * 2} fill 0x11")
            if seq == "attn":
                S.add(f"buf w{g}_{l} {H * 4096} file {wd}/w{g}.bin")
            else:
                S.add(f"buf en{g}_{l} {64 * H * 4} file {wd}/en{g}.bin")
            for k in ("pw", "bc", "rc", "nw"):
                S.add(f"buf {k}{g}_{l} {H * 4} file {wd}/{k}.bin")
            S.add(
                f"buf add{g}_{l} {M * H * 4} file {wd}/add.bin",
                f"buf res{g}_{l} {M * H * 4} file {wd}/res.bin",
                f"buf out{g}_{l} {M * H * 2} zero",
            )


EPOCH = [0]
NOBAR = int(os.environ.get("AR_NOBAR", "0"))  # 1: 'own' tails without a barrier (needs a krun with 'nobar')
PROFDIR = Path(os.environ.get("AR_PROFDIR", "."))  # images built with -DPROF: <name>_prof.bin


def layer(S, M, seq, impl, l, only=None, prof=None, sl=None, fault=False):
    """Stage one layer on the four GPUs (buffers of layer l, inbox slot sl). fault: 'new' without the partials of rank 3."""
    EPOCH[0] += 1
    ep = EPOCH[0]
    slot = (l % 3 if sl is None else sl) << 26
    rs = [(8 * p, "ptr", f"rs{p}") for p in range(4)]
    ag = [(0x20 + 8 * p, "ptr", f"ag{p}") for p in range(4)]
    for g in range(4):
        tail = (
            rs
            + ag
            + [
                (0x40, "ptr", f"a{g}_{l}"),
                (0x48, "ptr", f"res{g}_{l}"),
                (0x50, "u32", g),
                (0x54, "u32", M),
                (0x58, "u32", slot),
                (0x60, "null"),
                (0x68, "u32", min(M, 256)),
                (0x6C, "u32", 1 << 20),
                (0x70, "ptr", f"pw{g}_{l}"),
                (0x78, "ptr", f"bc{g}_{l}"),
                (0x80, "ptr", f"rc{g}_{l}"),
                (0x88, "ptr", f"nw{g}_{l}"),
                (0x90, "ptr", f"out{g}_{l}"),
            ]
        )
        tail.append((0x98, "ptr", f"add{g}_{l}") if seq == "ffn" else (0x98, "null"))
        ka = 176 if prof else 160
        timg = lambda n: PROFDIR / f"{n}_prof.bin" if prof else KD / f"{n}.bin"
        if prof:
            tail.append((0xA0, "ptr", f"dbg{g}"))
        push = impl == "new"
        own = impl.startswith("own")
        if push:
            tail = [(8 * p, "ptr", f"ag{p}") for p in range(4)] + [t for t in tail if t[0] >= 0x40]
        if fault:
            tail = [t for t in tail if t[0] not in (0x60, 0x6C)] + [(0x60, "ptr", f"lamp{g}"), (0x6C, "u32", 4096)]
            if seq == "ffn" and g == 3:
                continue
        if only != "tail" and not (push and seq == "ffn") and not (fault and g == 3):
            if seq == "attn":
                _, img, bm, nn, sk, lds = next(w for w in WO if M <= w[0])
                if "-" in impl:
                    _, img, bm, nn, sk, lds = OPUSH[impl.split("-")[1]]
                base = f"rs{{}} {slot + (g << 24)}" if own else f"ag{{}} {slot + (g << 24)}" if push else f"a{g}_{l}"
                ib = [(0x18 + 8 * p, "ptr", *base.format(p).split()) for p in range(4)]
                if own:
                    ib[g] = (0x18 + 8 * g, "ptr", f"rs{g}", slot + (g << 24) + OWN_OFF)
                S.stage(
                    g,
                    KD / f"{img + ('_push' if push else '_opush' if own else '')}.bin",
                    128,
                    -(-M // bm) * nn * sk,
                    lds,
                    96,
                    [
                        (0, "null") if push or own else (0, "ptr", f"a{g}_{l}"),
                        (8, "ptr", f"x{g}"),
                        (16, "ptr", f"w{g}_{l}"),
                    ]
                    + ib
                    + [
                        (0x38, "ptr", f"part{g}"),
                        (0x40, "ptr", f"cnt{g}"),
                        (0x48, "u32", M),
                        (0x4C, "u32", M),
                        (0x50, "u64", 0),
                        (0x58, "u64", 0),
                    ],
                )
            elif own:
                r0, n = shrows(M, g)
                dump = only == "dump"  # dump: the four quarters to a local buffer
                S.stage(
                    g,
                    timg("k_cb_scat_opush_ergo"),
                    256,
                    M,
                    128,
                    128,
                    [
                        (8 * p, "ptr", f"pd{g}", p * M * 4096) if dump else (8 * p, "ptr", f"rs{p}", OWN_OFF * (p == g))
                        for p in range(4)
                    ]
                    + [
                        (0x20, "ptr", f"y{g}"),
                        (0x28, "ptr", f"slot{g}"),
                        (0x30, "ptr", f"tw{g}"),
                        (0x38, "ptr", f"en{g}_{l}"),
                        (0x40, "ptr", f"te{g}"),
                        (0x48, "ptr", f"xs{g}"),
                        (0x50, "ptr", f"sn{g}"),
                        (0x58, "u32", 0 if dump else g),
                        (0x5C, "u32", M),
                        (0x60, "u32", 0 if dump else slot),
                        (0x64, "u32", tshift(M)),
                        (0x68, "u32", r0),
                        (0x6C, "u32", n),
                    ]
                    + ([(0x70, "ptr", f"dbg{g}", M * 512)] if prof else []),
                )
            else:
                S.stage(
                    g,
                    KD / "k_cb_ergo_moe_norm_scatter_y16_ergo.bin",
                    256,
                    M,
                    256,
                    64,
                    [
                        (0, "ptr", f"a{g}_{l}"),
                        (8, "ptr", f"y{g}"),
                        (16, "ptr", f"slot{g}"),
                        (24, "ptr", f"tw{g}"),
                        (32, "ptr", f"en{g}_{l}"),
                        (40, "ptr", f"te{g}"),
                        (48, "u32", M),
                        (52, "f32", 1e-12),
                        (56, "u32", tshift(M) if seq == "ffnb" else 4),
                        (60, "u32", 0),
                    ],
                )
                r0, n = shrows(M, g)
                if seq == "ffnb" and n:
                    S.stage(
                        g,
                        KD / "k_cb_ergo_norm_add_bf16_rows.bin",
                        256,
                        n,
                        32,
                        32,
                        [
                            (0, "ptr", f"a{g}_{l}", r0 * H * 2),
                            (8, "ptr", f"xs{g}"),
                            (16, "ptr", f"sn{g}"),
                            (24, "f32", 1.0),
                            (28, "u32", H),
                        ],
                    )
        if only in ("prod", "dump"):
            continue
        if own:
            S.add(*["nobar 1"] * NOBAR)
            S.stage(g, timg("k_cb_ar2p_tail_tp4_ergo"), 128, -(-M // 4) + M, 64, ka, tail + [(0x5C, "u32", slot)])
            S.add(*["nobar 0"] * NOBAR)
        elif impl == "cur2":
            S.stage(g, timg("k_cb_ar_tail_tp4_ergo"), 256, min(M, 256), 128, ka, tail + [(0x5C, "u32", slot)])
        elif impl == "cur1":
            S.stage(g, timg("k_cb_ar1w_tail_tp4_ergo"), 32, M * 32, 0, ka, tail + [(0x5C, "u32", ep)])
        elif seq == "attn":
            S.stage(g, timg("k_cb_ar1p_tail_tp4_ergo"), 1024, M, 1024, ka, tail + [(0x5C, "u32", 0)])
        else:
            sc = [
                (0xB0, "ptr", f"y{g}"),
                (0xB8, "ptr", f"slot{g}"),
                (0xC0, "ptr", f"tw{g}"),
                (0xC8, "ptr", f"en{g}_{l}"),
                (0xD0, "ptr", f"te{g}"),
                (0xD8, "u32", 4),
                (0xDC, "u32", 0),
            ]
            S.stage(
                g,
                timg("k_cb_scat_ar1p_tail_tp4_ergo"),
                1024,
                3 * M,
                1024 if 86 <= M <= 102 else 200000,
                224,
                tail + [(0x5C, "u32", 0)] + sc,
            )


def check_ffnb(M, impls, wd, seed, res):
    """ffnb: the partials of each impl against float64 numpy, then four passes of one layer against numpy from those partials."""
    data(M, "ffnb", wd, 1, seed, True)
    S = Spec()
    NL = len(impls)
    bufs(S, M, "ffnb", wd, NL)
    for g in range(4):
        S.add(f"on {g}", f"buf pd{g} {M * H * 2} fill 0x11")
    for l, im in enumerate(impls):
        layer(S, M, "ffnb", im, l, only="dump")
        S.add("timestaged 0 1", "stage clear")
        S.add(*[f"dump {'pd%d' % g if im.startswith('own') else 'a%d_%d' % (g, l)} {wd}/p{g}_{l}.o" for g in range(4)])
        for q in range(4):
            layer(S, M, "ffnb", im, l, sl=q % 3)
        S.add("timestaged 0 1", "stage clear")
        S.add(*[f"dump {k}{g}_{l} {wd}/{k[0]}{g}_{l}.o" for g in range(4) for k in ("res", "out")])
        for g in range(4):
            for r in range(12):
                o = ((r >> 2) << 26) + ((r & 3) << 24)
                S.add(
                    *[
                        f"dump {b}{g} {wd}/{b}{g}_{l}_{r}.o {o + OWN_OFF * (b == 'rs' and r & 3 == g)} {M * 4096}"
                        for b in ("rs", "ag")
                        if b == "ag" or im != "cur2" or r & 3 != g
                    ]
                )
    for f in wd.glob("*.o"):
        f.unlink()
    S.queue(wd, "check", lambda out: evaluate_ffnb(M, impls, wd, res))


def evaluate_ffnb(M, impls, wd, res):
    rd = lambda n, t: np.fromfile(wd / n, t)
    W = {k: rd(f"{k}.bin", np.float32).astype(np.float64) for k in ("pw", "bc", "rc", "nw", "sn")}
    tw = rd("tw.bin", np.float32).reshape(M, 8).astype(np.float64)
    s = tshift(M)
    R = []
    A = []
    for g in range(4):  # routed sum and the shared rows, float64
        y = rd(f"y{g}.bin", np.uint16).reshape(-1, H)
        en = rd(f"en{g}.bin", np.float32).reshape(64, H).astype(np.float64)
        slot = rd(f"slot{g}.bin", np.int32).reshape(M, 8)
        te = rd(f"te{g}.bin", np.int32)
        p = np.zeros((M, H))
        a = np.zeros((M, H))
        for m, k in np.argwhere(slot >= 0):
            q = slot[m, k]
            yy = b2f(y[q]).astype(np.float64)
            t = tw[m, k] * irms(yy) * yy * en[te[q >> s] & 63]
            p[m] += t
            a[m] += np.abs(t)
        r0, n = shrows(M, g)
        if n:
            x = b2f(rd(f"xs{g}.bin", np.uint16)).reshape(-1, H)[:n].astype(np.float64)
            t = x * irms(x) * W["sn"]
            p[r0 : r0 + n] += t
            a[r0 : r0 + n] += np.abs(t)
        R.append(p)
        A.append(a)
    for l, im in enumerate(impls):
        own = im.startswith("own")
        P = []
        worst = 0
        off = 0
        mag = max(np.abs(p).max() for p in R)
        for g in range(4):
            u = rd(f"p{g}_{l}.o", np.uint16)
            u = u.reshape(4, M, 2048).transpose(1, 0, 2).reshape(M, H) if own else u.reshape(M, H)
            v = b2f(u).astype(np.float64)
            P.append(v)
            ulp = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(R[g]), 1e-30))) - 7)
            # own: half a BF16 ulp + F32 noise of the terms; cur2 rounds the routed sum first (another half ulp of it)
            lim = 0.5001 * ulp + 2.0**-21 * A[g] if own else ulp + 2.0**-8 * A[g]
            worst = max(worst, (np.abs(v - R[g]) / lim).max())
            off = max(off, np.abs(v - R[g]).max() / mag)
            if own and (u == 0x8000).any():
                worst = np.inf
        q = [x.astype(np.float32) for x in P]
        br = b2f(san(f2b(((q[0] + q[1]) + q[2]) + q[3]))).astype(np.float64)
        ref = rd("res.bin", np.float32).reshape(M, H).astype(np.float64)
        for _ in range(4):
            ref = W["rc"] * ref + W["bc"] * W["pw"] * br * irms(br)
        r = [rd(f"r{g}_{l}.o", np.uint32).reshape(M, H) for g in range(4)]
        o = [rd(f"o{g}_{l}.o", np.uint16).reshape(M, H) for g in range(4)]
        same = all(np.array_equal(r[0], x) for x in r[1:]) and all(np.array_equal(o[0], x) for x in o[1:])
        refx = ref * irms(ref) * W["nw"]
        e = np.abs(r[0].view(np.float32).astype(np.float64) - ref) / (np.abs(ref) + 1 / irms(ref))
        big = ((np.abs(b2f(o[0]) - refx) - np.abs(refx) * 2.0**-8 * 1.0001) * irms(refx)).max()
        clean = all(
            np.all(np.fromfile(f, np.uint16) == 0x8000)
            for f in list(wd.glob(f"rs?_{l}_*.o")) + list(wd.glob(f"ag?_{l}_*.o"))
        )
        ok = same and clean and worst <= 1 and np.isfinite(e).all() and e.max() < 1e-6 and big < 4e-6
        res.append(ok)
        print(
            f"  {'PASS' if ok else 'FAIL'} ffnb M={M:<4d} {im}: partials: error / allowed {worst:.3f} (max {off:.1e} of the largest); GPUs identical={same} "
            f"inbox clean={clean} res err max {e.max():.1e}; out != bf16(ref) {(o[0] != f2b(refx)).mean():.1e}, beyond half an ulp {max(big, 0):.1e} rms"
        )
    for f in wd.glob("*.o"):
        f.unlink()


def check(M, seq, impls, wd, seed, res):
    """Every impl on the same data: four passes of one layer; errors against float64."""
    if seq == "ffnb":
        return check_ffnb(M, impls, wd, seed, res)
    data(M, seq, wd, 1, seed, True)
    S = Spec()
    NL = len(impls) + 1
    bufs(S, M, seq, wd, NL)
    layer(S, M, seq, "cur2", NL - 1, only="prod")
    S.add("timestaged 0 1", "stage clear")
    own = [l for l, im in enumerate(impls) if im.startswith("own")]
    for l in own:  # the partials of the plain build of the same GEMM image
        layer(S, M, seq, impls[l].replace("own", "plain"), l, only="prod")
        S.add("timestaged 0 1", "stage clear")
    for l, im in enumerate(impls):
        for q in range(4):
            layer(S, M, seq, im, l, sl=q % 3)  # four passes on one residual: every slot, slot 0 twice
        S.add("timestaged 0 1")  # (each dispatch has its own epoch)
        S.add("stage clear")
    for g in range(4):
        S.add(f"dump a{g}_{NL - 1} {wd}/a{g}.o", *[f"dump a{g}_{l} {wd}/a{g}_{l}.o" for l in own])
        for l in range(len(impls)):
            S.add(f"dump res{g}_{l} {wd}/r{g}_{l}.o", f"dump out{g}_{l} {wd}/o{g}_{l}.o")
        for l, im in enumerate(impls):
            for r in range(12):
                o = ((r >> 2) << 26) + ((r & 3) << 24)
                if (
                    im.startswith("own") or im != "new" and r & 3 != g
                ):  # (own rank: unused, or k_cb_ar1w's exchange records)
                    S.add(
                        f"dump rs{g} {wd}/rs{g}_{l}_{r}.o {o + OWN_OFF * (r & 3 == g)} {M * (4096 if two_hop(im) else 16384)}"
                    )
                if im != "cur1":
                    S.add(f"dump ag{g} {wd}/ag{g}_{l}_{r}.o {o} {M * (4096 if two_hop(im) else 16384)}")
    for f in wd.glob("*.o"):
        f.unlink()
    S.queue(wd, "check", lambda out: evaluate(M, seq, impls, wd, res))


def exact_partials(M, wd):
    """ffn: the four BF16 partials in float64 from the raw inputs, plus the elements that may round either way in F32:
    [(gpu, row, column, change)], where the exact value is within NEAR F32 roundings of a BF16 rounding midpoint."""
    rd = lambda n, t: np.fromfile(wd / n, t)
    P = []
    near = []
    tw = rd("tw.bin", np.float32).reshape(M, 8).astype(np.float64)
    for g in range(4):
        y = b2f(rd(f"y{g}.bin", np.uint16)).reshape(-1, H).astype(np.float64)
        en = rd(f"en{g}.bin", np.float32).reshape(64, H)
        slot = rd(f"slot{g}.bin", np.int32).reshape(M, 8)
        te = rd(f"te{g}.bin", np.int32)
        p = np.zeros((M, H))
        a = np.zeros((M, H))
        for m, k in np.argwhere(slot >= 0):
            q = slot[m, k]
            t = tw[m, k] * irms(y[q]) * y[q] * en[te[q >> 4] & 63]
            p[m] += t
            a[m] += np.abs(t)
        f = np.where(p == 0, 1, np.abs(p))
        ulp = 2.0 ** (np.floor(np.log2(f)) - 7)
        u = np.abs(p) / ulp
        lo = np.floor(u)
        r = np.round(u)
        P.append(np.sign(p) * r * ulp)
        for m, c in np.argwhere((np.abs(u - lo - 0.5) * ulp <= NEAR * 2.0**-24 * a) & (p != 0)):
            near.append((g, m, c, np.sign(p[m, c]) * (2 * lo[m, c] + 1 - 2 * r[m, c]) * ulp[m, c]))
    return P, near


def evaluate(M, seq, impls, wd, res):
    rd = lambda n, t: np.fromfile(wd / n, t)
    near = []
    if seq == "attn":  # the partials of the current GEMM, checked against numpy
        P = [b2f(san(rd(f"a{g}.o", np.uint16))).reshape(M, H).astype(np.float64) for g in range(4)]
        for g in range(4):
            x = b2f(rd(f"x{g}.bin", np.uint16)).reshape(M, 2048).astype(np.float64)
            w = b2f(rd(f"w{g}.bin", np.uint16)).reshape(H, 2048).astype(np.float64)
            y = x @ w.T
            e = np.abs(P[g] - y).max() / np.abs(y).max()
            if e > 5e-3:
                print(f"  producer GPU {g}: relative error {e:.1e}")
    else:
        P, near = exact_partials(M, wd)
    W = {k: rd(f"{k}.bin", np.float32).astype(np.float64) for k in ("pw", "bc", "rc", "nw")}
    br0 = P[0] + P[1] + P[2] + P[3]
    if seq == "ffn":
        br0 = br0 + rd("add.bin", np.float32).reshape(M, H)

    def passes(br):
        x = rd("res.bin", np.float32).reshape(M, H).astype(np.float64)
        for _ in range(4):
            x = W["rc"] * x + W["bc"] * W["pw"] * br * irms(br)
        return x

    good = True
    gain = W["bc"] * W["pw"] * (1 + W["rc"] + W["rc"] ** 2 + W["rc"] ** 3)
    for l, im in enumerate(impls):
        r = [rd(f"r{g}_{l}.o", np.uint32).reshape(M, H) for g in range(4)]
        o = [rd(f"o{g}_{l}.o", np.uint16).reshape(M, H) for g in range(4)]
        same = all(np.array_equal(r[0], q) for q in r[1:]) and all(np.array_equal(o[0], q) for q in o[1:])
        got = r[0].view(np.float32).astype(np.float64)
        br = br0.copy()
        taken = set()
        if seq == "attn" and two_hop(im):  # the F32 sum in rank order, rounded once
            q = (
                [b2f(san(rd(f"a{g}_{l}.o", np.uint16))).reshape(M, H) for g in range(4)]
                if im != "cur2"
                else [x.astype(np.float32) for x in P]
            )
            br = b2f(san(f2b(((q[0] + q[1]) + q[2]) + q[3]))).astype(np.float64)
        # a partial near a midpoint may have gone to the other neighbour: take that if it explains the result better (three
        # rounds: each choice moves its row's norm a little). Afterwards all has to agree: no other element, no row norm
        for _ in range(3) if not two_hop(im) else []:
            ref = passes(br)
            for i, (g, m, c, d) in enumerate(near):
                d = -d if i in taken else d
                step = gain[c] * irms(br[m]).item() * d
                err = got[m, c] - ref[m, c]
                if abs(err - step) < abs(err):
                    br[m, c] += d
                    ref[m, c] += step
                    taken ^= {i}
        ref = passes(br)
        refx = ref * irms(ref) * W["nw"]
        scale = np.abs(ref) + 1 / irms(ref)
        e = np.abs(got - ref) / scale
        eo = b2f(o[0]) - refx
        big = (np.abs(eo) - np.abs(refx) * 2.0**-8 * 1.0001) * irms(refx)  # beyond half a bf16 ulp, in row rms
        clean = all(
            np.all(np.fromfile(f, np.uint16) == 0x8000)
            for f in list(wd.glob(f"rs?_{l}_*.o")) + list(wd.glob(f"ag?_{l}_*.o"))
        )
        lim = 3e-2 if seq == "ffn" and two_hop(im) else 1e-6  # ffn: the reference does not round between the hops
        ok = same and clean and np.isfinite(e).all() and e.max() < lim and big.max() < 4 * lim
        good &= ok
        print(
            f"  {'PASS' if ok else 'FAIL'} {seq} M={M:<4d} {im}: GPUs identical={same} inbox clean={clean} "
            f"res err max {e.max():.1e} rms {np.sqrt((e**2).mean()):.1e}; out != bf16(ref) {(o[0] != f2b(refx)).mean():.1e}, "
            f"error beyond half an ulp {max(big.max(), 0):.1e} rms"
            + (
                f"; {len(taken)} of {4 * M * H} partials rounded to the "
                f"other neighbour ({len(near)} within {NEAR} F32 roundings of a midpoint)"
                if near and not two_hop(im)
                else ""
            )
        )
    for f in wd.glob("*.o"):
        f.unlink()
    res.append(good)


def fault(M, seq, wd, seed, res, im="new"):
    """Rank 3 never pushes: every waiting tail must time out and leave its code (lamp_err.inc)."""
    data(M, seq, wd, 1, seed)
    S = Spec()
    bufs(S, M, seq, wd, 1)
    for g in range(4):
        S.add(f"on {g}", f"buf lamp{g} 4096 zero")
    layer(S, M, seq, im, 0, fault=True)
    S.add("timestaged 0 1", "stage clear")
    for g in range(4):
        S.add(f"dump lamp{g} {wd}/lamp{g}.o 0 64")

    def done(out):
        us = [x.split(":")[1].split("us")[0].strip() for x in out.splitlines() if x.startswith("timestaged")]
        kid, gpus = (15, 4) if im != "new" else (12, 4) if seq == "attn" else (13, 3)
        c = [int(np.fromfile(wd / f"lamp{g}.o", np.uint32)[0]) for g in range(4)]
        ok = (
            all(
                x >> 31 and (x >> 24) & 127 == kid and (x >> 16) & 255 == g and (x & 0xFFFF) < M  # low 16 bits: the row
                for g, x in enumerate(c[:gpus])
            )
            and not any(c[gpus:])
        )
        res.append(ok)
        print(
            f"  {'PASS' if ok else 'FAIL'} {seq} M={M:<4d} {im}, rank 3 missing: codes {' '.join(hex(x) for x in c)}; "
            f"all queues done after {us[0] if us else '?'} us"
        )
        for f in wd.glob("lamp?.o"):
            f.unlink()

    S.queue(wd, f"fault_{im}", done)


def timing(M, seq, impls, wd, seed, iters, NL, only, prof):
    data(M, seq, wd, NL, seed)
    S = Spec()
    bufs(S, M, seq, wd, NL)
    if prof:
        S.add(*[x for g in range(4) for x in (f"on {g}", f"buf dbg{g} {16384 * 64} zero")])
    for im in impls:
        EPOCH[0] = 0
        # cur1 needs a new epoch whenever a slot comes round: NL layers of one iteration use NL epochs, slots repeat every
        # 3, and the same (slot, epoch) pair returns only after NL layers
        for l in range(NL):
            layer(S, M, seq, im, l, only, prof)
        S.add(*[f"timestaged 5 {iters}"] * REPEAT, "stage clear")
        if prof:
            S.add(f"dump dbg0 {wd}/dbg_{im}.o")

    def done(out):
        t = np.array(
            [float(x.split(":")[1].split("us")[0]) / NL for x in out.splitlines() if x.startswith("timestaged")]
        )
        t = np.sort(t.reshape(len(impls), REPEAT), 1)  # median (min .. max): the host can lose its CPU in between
        print(
            f"{seq} M={M:<4d} {only or 'sequence'}: "
            + "  ".join(f"{k} {v[REPEAT // 2]:6.2f} us ({v[0]:.2f}..{v[-1]:.2f})" for k, v in zip(impls, t)),
            flush=True,
        )
        for im in impls if prof else []:
            fused = im == "new" and seq == "ffn"  # 2 M scatter workgroups, then M tails
            own = im.startswith("own")
            nr = -(-M // 4)  # nr reduce workgroups, then M tails, 4 waves each
            n = 32 * 3 * M if fused else 4 * (nr + M) if own else prof
            d = np.fromfile(wd / f"dbg_{im}.o", np.uint32).reshape(-1, 16)[:n, :12].astype(np.int64)
            t0 = d[:, 0].min()
            if own:  # one time line: us after the first wave (2.2 GHz), 0 / 10 / 50 / 90 / 100 %
                ka = np.fromfile(wd / f"dbg_{im}.o", np.uint32).reshape(-1, 16)
                parts = [
                    ("reduce", d[:M], ("start", None, "first seen", "all in", "pushed")),
                    ("tail", d[4 * nr :], ("start", None, "ready", "first seen", "all in", "barrier", "done")),
                ]
                if seq == "ffnb":
                    parts.insert(
                        0,
                        (
                            "scatter",
                            ka[M * 8 : M * 16, :6].astype(np.int64),
                            ("start", None, "loaded", "norms", "pushed"),
                        ),
                    )
                t0 = min(p[1][:, 0].min() for p in parts)
                for nm, q, names in parts:
                    print(
                        f"  {im} {nm}: "
                        + "; ".join(
                            f"{t} "
                            + "/".join(f"{x:.1f}" for x in np.percentile(q[:, i] - t0, (0, 10, 50, 90, 100)) / 2200)
                            for i, t in enumerate(names)
                            if t
                        )
                    )
                continue
            start = d[:, 0] - t0
            d = (d - d[:, :1]) & 0xFFFFFFFF
            grp = (
                [("scatter", slice(0, 64 * M)), ("tail", slice(64 * M, None))]
                if fused
                else [("reduce", slice(0, M)), ("tail", slice(4 * nr, None))]
                if own
                else [("", slice(None))]
            )
            for nm, q in grp:
                print(
                    f"  {im} {nm} stamps, cycles (median / max; start {int(np.median(start[q]))}/{int(start[q].max())}): "
                    + " ".join(f"{i}:{int(np.median(d[q, i]))}/{int(d[q, i].max())}" for i in range(12))
                )

    S.queue(wd, f"time_{only or 'seq'}", done)


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--seq", default="attn")
    A("--impl", default="cur2,cur1")
    A("--M", default="42")
    A("--check", action="store_true")
    A("--fault", action="store_true")
    A("--time", type=int, default=0)
    A("--only", default=None)
    A("--NL", type=int, default=9)
    A("--seed", type=int, default=7)
    A("--prof", type=int, default=0, help="workgroups to read stamps of (images built with -DPROF)")
    a = ap.parse_args()
    res = []
    for seq in a.seq.split(","):
        for M in map(int, a.M.split(",")):
            impls = a.impl.split(",")
            wd = (WORK / f"{seq}_M{M}").resolve()
            wd.mkdir(parents=True, exist_ok=True)
            if a.check:
                (wd / "check").mkdir(exist_ok=True)
                check(M, seq, impls, wd / "check", a.seed, res)  # (other data)
            if a.fault:
                [fault(M, seq, wd, a.seed, res, im) for im in impls if im == "new" or im.startswith("own")]
            for only in (a.only.split(",") if a.only else [None]) if a.time else []:
                timing(M, seq, impls, wd, a.seed, a.time, a.NL, None if only == "seq" else only, a.prof)
    run_jobs()
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
