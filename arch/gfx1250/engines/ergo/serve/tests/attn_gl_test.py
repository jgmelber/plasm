# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Global-layer attention of decode / verify tiles: k_cb_attn_gl_bf16_ergo + k_cb_attn_gl_merge_ergo against numpy and against
k_cb_attn_bf16_q8_ergo + k_cb_gqa_splitkv_merge_bf16_ergo, with random page tables.

  attn_gl_test.py --krun KRUN --old BUILD_DIR --work DIR [--new-a IMG --new-m IMG] [--case NAME ..] [--time] [--tgt N]

--new-a / --new-m default to the images in BUILD_DIR. Without --time: values, twice (the bits must repeat). With --time: both
sequences (attention, barrier, merge), several times in one submission. KRUN is run through $GPU_WRAPPER if that is set."""

import argparse
import os
import shlex
import subprocess
import sys

import numpy as np

CASES = {
    "one": [(1, 7)],
    "tiny": [(0, 1), (3, 8), (15, 2), (16, 7), (30, 7), (31, 3)],
    "small": [(500, 7), (129, 1), (1000, 8)],
    "edge": [(8191, 7), (8192, 7), (4090, 5), (12345, 6)],
    "mix": [(500, 7), (8000, 7), (60000, 7), (170000, 7), (260000, 7)],
    "max": [(262137, 7)],
    "r1": [(100003, 7)],
    "r3": [(100003, 7), (99871, 7), (101234, 7)],
}
CASES["many"] = [(i * 7919 % 20000, 1 + i * 5 % 8) for i in range(128)]
for n in (6, 10, 14, 20):
    CASES[f"r{n}"] = [(100000 + (i * 977) % 1999, 7) for i in range(n)]

ap = argparse.ArgumentParser()
ap.add_argument("--krun", required=True)
ap.add_argument("--old", required=True)
ap.add_argument("--new-a")
ap.add_argument("--new-m")
ap.add_argument("--work", required=True)
ap.add_argument("--case", nargs="*", default=list(CASES))
ap.add_argument("--time", action="store_true")
ap.add_argument("--tgt", type=int, nargs="*", default=[1024])  # workgroups of the new kernel
ap.add_argument("--min-units", type=int, default=8)  # least units a split
ap.add_argument("--nw", type=int, default=0)  # waves of a merge workgroup (0: from the splits)
ap.add_argument("--pool", type=int, default=0)  # pages of the pools (0: just enough)
ap.add_argument("--no-old", action="store_true")  # values: only against numpy
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--reps", type=int, default=8)  # sequences a submission
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
NEW_A = a.new_a or f"{a.old}/k_cb_attn_gl_bf16_ergo.bin"
NEW_M = a.new_m or f"{a.old}/k_cb_attn_gl_merge_ergo.bin"
C_ATT = np.log2(np.e) / np.sqrt(128)

e4m3 = np.empty(256, np.float32)
for i in range(256):
    ex, m = (i >> 3) & 15, i & 7
    v = m / 8 * 2.0**-6 if ex == 0 else (1 + m / 8) * 2.0 ** (ex - 7)
    e4m3[i] = -v if i & 128 else v


def bf16_round(x):
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return r.view(np.float32).astype(np.float32)


def maps(tiles, tgt):
    """attention map, merge map: the host's rule (cb_build_gl)"""
    units = [(p + m + 31) // 32 for _, p, _, m in tiles]
    w = max(-(-2 * sum(units) // tgt), a.min_units)
    while tgt > 2 * len(tiles) and 2 * sum(-(-u // w) for u in units) > tgt:
        w += 1
    at, mg, ns_max = [], [], 1
    for (tok, pos, slot, m), u in zip(tiles, units):
        n = -(-u // w)
        ns_max = max(ns_max, n)
        q, r = divmod(u, n)
        for kv in range(2):
            head = tok | m << 16 | kv << 20
            mg.append([head, len(at), n, 0])
            for s in range(n):
                at.append([head, slot, (s * q + min(s, r)) | (q + (s < r)) << 16, pos])
    return np.array(at, np.uint32), np.array(mg, np.uint32), ns_max


def old_map(tiles, tgt=1000, minch=4):
    ch = [(p + m + 127) // 128 for _, p, _, m in tiles]
    w = max((2 * sum(ch) + tgt - 1) // tgt, minch)
    ns = [min(-(-c // w), 256) for c in ch]
    mp = [n << 21 | s << 11 | t << 1 | kv for t, n in enumerate(ns) for s in range(n) for kv in range(2)]
    rows = np.zeros(sum(t[3] for t in tiles), np.uint32)
    for t, n in zip(tiles, ns):
        rows[t[0] : t[0] + t[3]] = n
    return np.array(mp, np.uint32), rows, max(ns)


def run(name):
    case = CASES[name]
    rng = np.random.default_rng(sum(map(ord, name)))
    n = len(case)
    M = sum(m for _, m in case)
    # tiles in shuffled row order, block table rows shuffled too
    slots = rng.permutation(n + 2)[:n]
    order = rng.permutation(n)
    tiles = [None] * n
    tok = 0
    for i in order:
        tiles[i] = (tok, case[i][0], int(slots[i]), case[i][1])
        tok += case[i][1]
    np_ = [(p + m + 15) // 16 for p, m in case]
    mpr = max(np_) + 1
    used = sum(np_)
    pool = a.pool or used + 8
    perm = rng.permutation(used) if not a.pool else np.sort(rng.choice(pool - 1, used - 1, False)).tolist() + [pool - 1]
    perm = rng.permutation(np.array(perm))
    bt = np.zeros((n + 3, mpr), np.uint32)  # one row more: scalar loads may read past a row
    k = 0
    for i in range(n):
        bt[tiles[i][2], : np_[i]] = perm[k : k + np_[i]]
        k += np_[i]
    W = a.work
    q = (rng.standard_normal((M, 16, 128)) * 1.5).astype(np.float32)
    kp = np.memmap(f"{W}/kp", np.uint8, "w+", shape=(pool, 16, 2, 128))
    vp = np.memmap(f"{W}/vp", np.uint8, "w+", shape=(pool, 16, 2, 128))
    ks = np.memmap(f"{W}/ks", np.float32, "w+", shape=(pool, 2, 16))
    vs = np.memmap(f"{W}/vs", np.float32, "w+", shape=(pool, 2, 16))
    for i in range(n):
        pg = bt[tiles[i][2], : np_[i]]
        for p, amp in ((kp, 1), (vp, 1)):
            b = rng.integers(0, 256, (len(pg), 16, 2, 128), np.uint8)
            b[(b & 127) >= 120] ^= 0x40  # keep the largest exponent (and NaN) out
            p[pg] = b
        # scores grow along the context: later keys pass the running reference by more than 32 in some rows
        grow = 1 + 6 * (np.arange(len(pg) * 16).reshape(-1, 1, 16) / (len(pg) * 16)) ** 2
        ks[pg] = (rng.uniform(0.1, 0.4, (len(pg), 2, 16)) * grow * (1 if i % 2 else 0.15)).astype(np.float32)
        vs[pg] = rng.uniform(0.05, 0.5, (len(pg), 2, 16)).astype(np.float32)
    for x, f in ((q, "q"), (bt, "bt"), (np.array(tiles, np.uint32), "tiles")):
        x.tofile(f"{W}/{f}")
    omap, orows, ons = old_map(tiles)
    omap.tofile(f"{W}/omap")
    orows.tofile(f"{W}/orows")
    L = ["gpus 1", "on 0"]
    for f, x in (
        ("kp", kp),
        ("vp", vp),
        ("ks", ks),
        ("vs", vs),
        ("q", q),
        ("bt", bt),
        ("tiles", None),
        ("omap", omap),
        ("orows", orows),
    ):
        L.append(f"buf {f} {x.nbytes if x is not None else 16 * n} file {W}/{f}")
    L += [f"buf oO {ons * M * 8192} zero", f"buf oml {ons * M * 128} zero", f"buf oout {M * 4096} zero"]

    def old():
        return [
            f"kernel {a.old}/k_cb_attn_bf16_q8_ergo.bin",
            "block 64",
            f"grid {len(omap)}",
            "lds 75776",
            "kargs 112",
            "arg 0 ptr oO",
            "arg 8 ptr oml",
            "arg 16 ptr q",
            "arg 24 ptr kp",
            "arg 32 ptr vp",
            "arg 40 ptr ks",
            "arg 48 ptr vs",
            "arg 56 ptr bt",
            "arg 64 ptr tiles",
            f"arg 72 u32 {pool}",
            f"arg 76 u32 {mpr}",
            "arg 80 u32 0",
            f"arg 84 u32 {M}",
            "arg 88 u32 2",
            "arg 96 ptr omap",
            "GO",
            f"kernel {a.old}/k_cb_gqa_splitkv_merge_bf16_ergo.bin",
            "block 32",
            f"grid {M * 16}",
            "lds 0",
            "kargs 48",
            "arg 0 ptr oout",
            "arg 8 ptr oO",
            "arg 16 ptr oml",
            "arg 24 ptr orows",
            f"arg 32 u32 {M * 16}",
            "arg 36 u32 256",
            "GO",
        ]

    def new(t):
        at, mg, ns = maps(tiles, t)
        at.tofile(f"{W}/at{t}")
        mg.tofile(f"{W}/mg{t}")
        nw = a.nw or min(16, max(1, -(-ns // 20)))
        L.extend(
            [
                f"buf at{t} {at.nbytes} file {W}/at{t}",
                f"buf mg{t} {mg.nbytes} file {W}/mg{t}",
                f"buf nO{t} {len(at) * 32768} fill 127",
                f"buf nml{t} {len(at) * 512} fill 127",
                f"buf nout{t} {M * 4096} fill 119",
            ]
        )
        return [
            f"kernel {NEW_A}",
            "block 32",
            f"grid {len(at)}",
            "kargs 80",
            f"arg 0 ptr nO{t}",
            f"arg 8 ptr nml{t}",
            "arg 16 ptr q",
            "arg 24 ptr kp",
            "arg 32 ptr vp",
            "arg 40 ptr ks",
            "arg 48 ptr vs",
            "arg 56 ptr bt",
            f"arg 64 ptr at{t}",
            f"arg 72 u32 {mpr}",
            "GO",
            f"kernel {NEW_M}",
            f"block {32 * nw}",
            f"grid {len(mg) * 32}",
            "kargs 48",
            f"arg 0 ptr nout{t}",
            f"arg 8 ptr nO{t}",
            f"arg 16 ptr nml{t}",
            f"arg 24 ptr mg{t}",
            f"arg 36 u32 {nw}",
            "GO",
        ], (len(at), ns, nw)

    print(
        f"{name}: {n} tiles, {M} rows, {sum(p for p, _ in case) / 1e3:.1f}K tokens; old {len(omap)} workgroups, {ons} splits",
        flush=True,
    )
    info, news = {}, {}
    for t in a.tgt:
        news[t], info[t] = new(t)

    def seq(cmds, go):
        return "\n".join(cmds).replace("GO", go).split("\n")

    if a.time:

        def timed(cmds):
            parts = "\n".join(cmds).split("GO")  # noqa: F841
            att = seq(cmds[: cmds.index("GO") + 1], f"time 3 {a.iters}")
            return att + ["stage clear"] + seq(cmds, "stage") * a.reps + [f"timestaged 3 {a.iters}"]

        L += timed(old())
        for t in a.tgt:
            L += timed(news[t])
    else:
        if not a.no_old:
            L += seq(old(), "run") + [f"dump oout {W}/oout.o"]
        for t in a.tgt:
            L += (
                seq(news[t], "run")
                + [f"dump nout{t} {W}/nout{t}.a", f"load nml{t} {W}/at{t}"]
                + seq(news[t], "run")
                + [f"dump nout{t} {W}/nout{t}.b"]
            )
            if not a.no_old:  # rows of 0 splits: the other merge must leave them alone
                L += [
                    "buf zrows%d %d zero" % (t, 4 * M),
                    f"kernel {a.old}/k_cb_gqa_splitkv_merge_bf16_ergo.bin",
                    "block 32",
                    f"grid {M * 16}",
                    "lds 0",
                    "kargs 48",
                    f"arg 0 ptr nout{t}",
                    "arg 8 ptr oO",
                    "arg 16 ptr oml",
                    f"arg 24 ptr zrows{t}",
                    f"arg 32 u32 {M * 16}",
                    "arg 36 u32 256",
                    "run",
                    f"dump nout{t} {W}/nout{t}.z",
                ]
    for x in (kp, vp, ks, vs):
        x.flush()
    open(f"{W}/spec", "w").write("\n".join(L) + "\n")  # noqa: SIM115
    r = subprocess.run(  # noqa: PLW1510
        [*shlex.split(os.environ.get("GPU_WRAPPER", "")), a.krun, f"{W}/spec"], capture_output=True, text=True
    )
    txt = r.stdout + r.stderr
    if r.returncode:
        print("krun exit status", r.returncode, txt[-800:])
        return r.returncode
    if a.time:
        us = [
            float(l.split(" us")[0].split()[-1])
            for l in txt.splitlines()
            if " us" in l and ("back-to-back" in l or "iteration" in l or "staged" in l)
        ]
        if len(us) != 2 + 2 * len(a.tgt):
            print(txt[-1500:])
            return 1
        print(f"  old          attention {us[0]:7.2f} us   attention + merge {us[1] / a.reps:7.2f} us")
        for i, t in enumerate(a.tgt):
            print(
                f"  new tgt {t:5d} attention {us[2 + 2 * i]:7.2f} us   attention + merge {us[3 + 2 * i] / a.reps:7.2f} us   "
                f"({info[t][0]} workgroups, {info[t][1]} splits, merge {info[t][2]} waves)",
                flush=True,
            )
        return 0

    # ---- reference: exact sums of the bf16 queries and probabilities (f64)
    ref, lim, mod = np.zeros((M, 16, 128)), np.zeros((M, 16, 128)), np.zeros((M, 16, 128))
    qb = bf16_round(q)
    for i in range(n):
        tok, pos, slot, m = tiles[i]
        pg = bt[slot, : np_[i]]
        nk = pos + m
        for kv in range(2):
            K = e4m3[kp[pg, :, kv]].reshape(-1, 128)[:nk]
            Vv = e4m3[vp[pg, :, kv]].reshape(-1, 128)[:nk]
            kss, vss = ks[pg, kv].reshape(-1)[:nk].astype(np.float64), vs[pg, kv].reshape(-1)[:nk].astype(np.float64)
            S = (qb[tok : tok + m, 8 * kv : 8 * kv + 8].reshape(-1, 128) @ K.T).astype(np.float64) * kss * C_ATT
            see = np.arange(nk)[None] <= pos + np.repeat(np.arange(m), 8)[:, None]
            # F32 rounding of a score: a few units of the sum of its terms' sizes
            ds = 2.0**-22 * (
                (np.abs(qb[tok : tok + m, 8 * kv : 8 * kv + 8].reshape(-1, 128)) @ np.abs(K).T) * kss * C_ATT
            ).max(1, keepdims=True)
            S = np.where(see, S, -np.inf)
            p = np.exp2(S - S.max(1, keepdims=True))
            o = ((p * vss) @ Vv) / p.sum(1, keepdims=True)
            size = ((p * vss) @ np.abs(Vv)) / p.sum(1, keepdims=True)
            ref[tok : tok + m, 8 * kv : 8 * kv + 8] = o.reshape(m, 8, 128)
            # the same with the kernel's two BF16 roundings (exact match only if the first unit holds the largest score)
            mod[tok : tok + m, 8 * kv : 8 * kv + 8] = bf16_round(
                (bf16_round(p * vss).astype(np.float64) @ Vv) / p.sum(1, keepdims=True)
            ).reshape(m, 8, 128)
            # BF16 rounding of the output and of p * vs (2^-8 each), scores (p moves by ds in the sum and in l), F32 sums
            lim[tok : tok + m, 8 * kv : 8 * kv + 8] = (
                2.0**-8 * (np.abs(o) + size) * 1.01 + 2 * ds * size + 1e-30
            ).reshape(m, 8, 128)

    def rd(f):
        u = np.fromfile(f, np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(M, 16, 128).astype(np.float64)

    rms = np.sqrt((ref**2).mean(2, keepdims=True)) + 1e-30  # of every row and head

    def err(x, y):
        d = np.abs(x - y) / rms
        return f"max {d.max():.2e} rms {np.sqrt((d**2).mean()):.2e} of the bound {(np.abs(x - y) / lim).max():.2f}"

    o = ref if a.no_old else rd(f"{W}/oout.o")
    print(f"  old - ref: {err(o, ref)}   (relative to the rms of a row's head)")
    bad = 0
    for t in a.tgt:
        x = rd(f"{W}/nout{t}.a")
        same = open(f"{W}/nout{t}.a", "rb").read() == open(f"{W}/nout{t}.b", "rb").read()  # noqa: SIM115
        same = same and (a.no_old or open(f"{W}/nout{t}.a", "rb").read() == open(f"{W}/nout{t}.z", "rb").read())  # noqa: SIM115
        ok = same and np.isfinite(x).all() and (np.abs(x - ref) <= lim).all()
        bad |= not ok
        print(
            f"  new tgt {t} {info[t]}: - ref: {err(x, ref)}   - old: {err(x, o)}   - model: {err(x, mod)}, {(x == mod).mean() * 100:.1f}% equal   repeats: {same}   {'OK' if ok else 'FAIL'}",
            flush=True,
        )
    return int(bad)


rc = 0
for c in a.case:
    r = run(c)
    rc = rc or r
    if r == 2:
        break  # GPU timeout: stop here
sys.exit(rc)
