# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""dsp_attn_test.py: the drafter attention k_dsp_attn_bf16 + k_dsp_attn_merge_bf16 against a float64 numpy reference and against
k_dsp_gqa_splitkv + k_cb_df_gqa_splitkv_merge_fp8, on random rings, through krun.

  dsp_attn_test.py check --krun KRUN --new DIR --old DIR --work DIR [--run "wrapper .."] [--cases a,b]
  dsp_attn_test.py time  (same)  [--reqs 1,3,6] [--layers 5] [--iters 40]
  dsp_attn_test.py map --obj dspark/build/dspark_runner.o

check: every case is run with both kernel pairs; prints the error of each against the reference. Then once more with zero queries
and values of +-1: every key weighs 1, so an output times the number of keys is a whole number that a missing, extra or wrong
key changes ("keys"). Small cases run a third time with NaN and Inf in every ring entry and block row that no request may
read: not a bit of the output may change ("outside"). time: the whole sequence
(attention + merge) of --layers layers with their own rings, so no ring is still in a cache; old and new take turns --rep times,
fastest .. slowest. DIR holds the .bin images.
map: runs dsp_build_map of the engine's object file on the CPU (no GPU) against build_map below, on random requests."""

import argparse
import ctypes
import mmap
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

W, RSTR = 32768, 32768 * 512
CATT = np.float32(np.frombuffer(np.uint32(0x3E0293EE).tobytes(), np.float32)[0])


def to_bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


class Req:
    """slot, end [, begin, donor slot, prefix]: context keys [max(begin, end - W), end), those below prefix from the donor's ring"""

    def __init__(self, slot, end, begin=0, donor=0, prefix=0):
        self.slot, self.end, self.begin, self.donor, self.prefix = slot, end, begin, donor, prefix
        self.lo = max(begin, end - W if end >= W else 0)
        self.lo = min(end, self.lo)
        self.b = min(max(prefix, self.lo), end)


def tiles(lo, hi):
    return ((hi + 31) >> 5) - (lo >> 5) if hi > lo else 0


def build_map(reqs, tmin, wmax=1024):
    """the host's dsp_build_map: records, tiles a split, workgroups, longest split list"""
    t = [(tiles(r.lo, r.b), tiles(r.b, r.end)) for r in reqs]
    seg = sum((a > 0) + (b > 0) for a, b in t)
    tot = 2 * sum(a + b for a, b in t)
    budget = wmax - 2 * len(reqs) - 2 * seg
    T = max(tmin, -(-tot // budget))
    m = np.zeros((64, 8), np.uint32)
    m[:, 0] = 0xFFFFFFFF
    wg = nmax = 0
    for i, (r, (a, b)) in enumerate(zip(reqs, t)):
        nd, no = -(-a // T), -(-b // T)
        n = nd + no + 1
        m[i, :6] = wg, nd | no << 16, r.slot | r.donor << 8, r.lo, r.b, r.end
        wg += 2 * n
        nmax = max(nmax, n)
    return m, T, wg, nmax


def old_splits(reqs):
    n = max(r.end - r.lo for r in reqs)
    return 2 if n < 4096 else 4 if n < 8192 else 8 if n < 16384 else 16 if n < 24576 else 32


def reference(reqs, kblk, q, kr, vr, kb, vb):
    out = np.zeros((len(reqs) * 8, 16, 128))
    qb = from_bf16(to_bf16(q * CATT)).astype(np.float64)
    for i, r in enumerate(reqs):
        pos = np.arange(r.lo, r.end)
        ks = np.where(pos < r.b, r.donor, r.slot)
        for h in range(2):
            K = np.concatenate([from_bf16(kr[ks, pos % W, h]), from_bf16(kb[i * 8 : i * 8 + kblk, h])]).astype(
                np.float64
            )
            Vv = np.concatenate([from_bf16(vr[ks, pos % W, h]), from_bf16(vb[i * 8 : i * 8 + kblk, h])]).astype(
                np.float64
            )
            S = qb[i * 8 : i * 8 + 8, h * 8 : h * 8 + 8].reshape(64, 128) @ K.T
            S[:, len(pos) :][np.arange(kblk)[None, :] > (np.arange(64) // 8)[:, None]] = -np.inf
            P = np.exp2(S - S.max(1, keepdims=True))
            out[i * 8 : i * 8 + 8, h * 8 : h * 8 + 8] = (P @ Vv / P.sum(1, keepdims=True)).reshape(8, 8, 128)
    return out


class Spec:
    def __init__(self):
        self.l = ["gpus 1", "on 0"]
        self.size = {}

    def buf(self, name, size, init="zero"):
        self.size[name] = size
        self.l.append(f"buf {name} {size} {init}")

    def disp(self, image, block, grid, lds, kargs, args, reach, go):
        """reach: highest byte the kernel touches in each buffer; go: what to do with the dispatch"""
        for b, top in reach.items():
            assert 0 < top <= self.size[b], (image, b, top, self.size[b])
        self.l += [f"kernel {image}", f"block {block}", f"grid {grid}", f"lds {lds}", f"kargs {kargs}"]
        self.l += [f"arg {o} " + (f"ptr {v}" if isinstance(v, str) else f"u32 {v}") for o, v in args] + [go]


def new_pair(sp, d, c, K, mp, T, wg, nmax, tag, layer, go, q="Q", vb="VB", vr="VR"):
    nw = min(8, -(-nmax // 20))
    vr = f"{vr}{layer}"
    sp.disp(
        f"{d}/k_dsp_attn_bf16.bin",
        32,
        wg,
        0,
        80,
        [
            (0, "OPN"),
            (8, "MLN"),
            (16, q),
            (24, "KB"),
            (32, vb),
            (40, f"KR{layer}"),
            (48, vr),
            (56, "MAP"),
            (64, c),
            (68, T),
            (72, K),
            (76, RSTR),
        ],
        {
            "OPN": wg * 32768,
            "MLN": wg * 512,
            q: c * 65536,
            "KB": (c - 1) * 4096 + 16384,
            vb: (c - 1) * 4096 + 16384,
            f"KR{layer}": (int((mp[:c, 2] & 255).max()) + 1) * RSTR,
            vr: (int((mp[:c, 2] >> 8).max()) + 1) * RSTR,
            "MAP": 2048,
        },
        go,
    )
    sp.disp(
        f"{d}/k_dsp_attn_merge_bf16.bin",
        32 * nw,
        c * 64,
        0,
        48,
        [(0, f"NEW{tag}"), (8, "OPN"), (16, "MLN"), (24, "MAP"), (32, c), (36, nw)],
        {f"NEW{tag}": c * 32768, "OPN": wg * 32768},
        go,
    )


def old_pair(sp, d, c, K, ns, tag, layer, go, slots, q="Q", vb="VB", vr="VR"):
    sp.disp(
        f"{d}/k_dsp_gqa_splitkv.bin",
        256,
        c * 2 * ns,
        12800,
        96,
        [
            (0, "OPO"),
            (8, q),
            (16, "KB"),
            (24, vb),
            (32, f"KR{layer}"),
            (40, f"{vr}{layer}"),
            (48, f"SL{tag}"),
            (56, f"BP{tag}"),
            (64, c),
            (68, 16),
            (72, RSTR),
            (76, ns),
            (80, "MLO"),
            (88, K),
        ],
        {"OPO": c * 2 * ns * 32768, "MLO": c * 2 * ns * 512, q: c * 65536, f"KR{layer}": slots * RSTR},
        go,
    )
    sp.disp(
        f"{d}/k_cb_df_gqa_splitkv_merge_fp8.bin",
        512,
        c * 8,
        64,
        48,
        [(0, f"OLD{tag}"), (16, "OPO"), (24, "MLO"), (32, c * 8), (36, ns)],
        {f"OLD{tag}": c * 32768},
        go,
    )


def meta(sp, a, tag, reqs, mp):
    f = f"{a.work}/m{tag}"
    np.array([[r.slot | r.donor << 8, r.prefix] for r in reqs], np.uint32).tofile(f + ".sl")
    np.array([[r.end, r.begin] for r in reqs], np.uint32).tofile(f + ".bp")
    mp.tofile(f + ".map")
    for n, x in (("SL", "sl"), ("BP", "bp")):
        sp.buf(f"{n}{tag}", 4096, f"file {f}.{x}")
    if "MAP" not in sp.size:
        sp.buf("MAP", 4096)
    sp.l.append(f"load MAP {f}.map")  # one address for every case, like the engine's steps
    sp.buf(f"NEW{tag}", len(reqs) * 32768, "fill 0x7f")
    sp.buf(f"OLD{tag}", len(reqs) * 32768, "fill 0x7f")


def run(a, sp, name):
    path = f"{a.work}/{name}.spec"
    open(path, "w").write("\n".join(sp.l) + "\n")  # noqa: SIM115
    p = subprocess.run([*a.run.split(), a.krun, path], capture_output=True, text=True)  # noqa: PLW1510
    if p.returncode:
        sys.exit(f"krun exit {p.returncode}: {p.stdout[-600:]}{p.stderr[-600:]}")
    return p.stdout


def data(a, slots, cmax):
    rng = np.random.default_rng(7)
    kr = to_bf16(rng.standard_normal((min(slots, 6), W, 2, 128), np.float32))
    vr = to_bf16(rng.standard_normal((min(slots, 6), W, 2, 128), np.float32))
    if slots > 6:
        kr, vr = kr[np.arange(slots) % 6], vr[np.arange(slots) % 6]
    kb, vb = (to_bf16(rng.standard_normal((cmax * 8 + 32, 2, 128), np.float32)) for _ in range(2))
    q = rng.standard_normal((cmax * 8, 16, 128), np.float32)
    q *= np.array([0.2, 1, 3, 6, 12, 25, 0, 2], np.float32)[(np.arange(cmax * 8)[:, None] + 3 * np.arange(16)) % 8][
        :, :, None
    ]
    for n, x in (("kr", kr), ("vr", vr), ("kb", kb), ("vb", vb), ("q", q)):
        x.tofile(f"{a.work}/{n}.dat")
    return kr, vr, kb, vb, q


def key_sums(reqs, kblk, vr, vb):
    """whole-number result of a run with zero queries and values +-1 (int8): sums over the keys, number of keys"""
    tot, num = np.zeros((len(reqs) * 8, 2, 128), np.int64), np.zeros((len(reqs) * 8, 1, 1), np.int64)
    for i, r in enumerate(reqs):
        pos = np.arange(r.lo, r.end)
        ring = vr[np.where(pos < r.b, r.donor, r.slot), pos % W].sum(0, dtype=np.int64)
        for m in range(8):
            n = min(m + 1, kblk)
            tot[i * 8 + m] = ring + vb[i * 8 : i * 8 + n].sum(0, dtype=np.int64)
            num[i * 8 + m] = len(pos) + n
    return tot, num


def same_keys(out, tot, num):
    """out [rows, 2, 8, 128] times the number of keys is tot, in every row. BF16 rounds by up to 2^-8 of the value, so only
    sums up to 120 tell a difference of 1; about half of the 128 are that small in the longest rings"""
    small = np.broadcast_to(np.abs(tot[:, :, None]) <= 120, out.shape)
    good = np.abs(out * num[..., None] - tot[:, :, None]) < 0.5
    return bool((small.sum(-1) >= 16).all() and good[small].all())


def poison(reqs, kblk, x, blk):
    """x [slot, W, ..] and the block rows blk with NaN / Inf wherever no request has a key"""
    bad = np.array([0x7FC1, 0xFFFF, 0x7F80, 0xFF80], np.uint16)
    used = np.zeros(x.shape[:2], bool)
    ub = np.zeros(len(blk), bool)
    for i, r in enumerate(reqs):
        used[r.donor, np.arange(r.lo, r.b) % W] = True
        used[r.slot, np.arange(r.b, r.end) % W] = True
        ub[i * 8 : i * 8 + kblk] = True
    fill = lambda n: bad[np.arange(n * 256) % 4].reshape(n, 2, 128)
    x, blk = x.copy(), blk.copy()
    x[~used] = fill(int((~used).sum()))
    blk[~ub] = fill(int((~ub).sum()))
    return x, blk


POISONED = ("one_short", "tiny", "mixed", "wrap", "begin", "donor", "k1", "k7")


def cases():
    c = {}
    c["one_short"] = ([Req(0, 300)], 6)
    c["tiny"] = ([Req(0, 1), Req(1, 5), Req(2, 0), Req(3, 31), Req(4, 32), Req(5, 33)], 6)
    c["one_full"] = ([Req(2, 32768)], 6)
    c["mixed"] = ([Req(0, 300), Req(1, 3000), Req(2, 20000), Req(3, 32768)], 6)
    c["wrap"] = (
        [Req(0, 40000), Req(1, 32769), Req(2, 100007), Req(3, 65536), Req(4, 70001, 60013), Req(5, 1000003)],
        6,
    )
    c["begin"] = ([Req(0, 9000, 8990), Req(1, 5000, 5000), Req(2, 5000, 6000), Req(3, 33000, 777), Req(4, 64, 32)], 6)
    c["donor"] = (
        [
            Req(0, 20000, 0, 3, 12345),
            Req(1, 50000, 0, 4, 40001),
            Req(2, 6000, 100, 5, 6000),
            Req(3, 6000, 100, 5, 90000),
            Req(4, 45000, 0, 0, 5000),
            Req(5, 33333, 0, 1, 33332),
        ],
        6,
    )
    c["k1"] = ([Req(0, 1000), Req(1, 40000)], 1)
    c["k7"] = ([Req(0, 1000), Req(1, 40000)], 7)
    c["six_full"] = ([Req(i, 40000 + 1017 * i) for i in range(6)], 6)
    c["fourteen"] = ([Req(i, 50000 + 777 * i) for i in range(14)], 6)
    for n in (3, 10, 20, 32, 33, 64):
        c[f"full_{n}"] = ([Req(i % 14, 32768 + 1999 * i) for i in range(n)], 6)
    c["many"] = ([Req(i % 14, 200 + 131 * i, 0, (i + 3) % 14, 97 * (i % 5)) for i in range(40)], 6)
    return c


def check(a):
    cs = {k: v for k, v in cases().items() if not a.cases or k in a.cases.split(",")}
    slots = 1 + max(max(r.slot, r.donor) for rs, _ in cs.values() for r in rs)
    cmax = max(len(rs) for rs, _ in cs.values())
    kr, vr, kb, vb, q = data(a, slots, cmax)
    sp = Spec()
    for n, x in (("KR0", "kr"), ("VR0", "vr"), ("KB", "kb"), ("VB", "vb"), ("Q", "q")):
        sp.buf(n, os.path.getsize(f"{a.work}/{x}.dat"), f"file {a.work}/{x}.dat")
    rng = np.random.default_rng(11)
    vr1 = rng.integers(0, 2, (slots, W, 2, 128), np.int8) * 2 - 1
    vb1 = rng.integers(0, 2, (cmax * 8 + 32, 2, 128), np.int8) * 2 - 1
    for n, x in (("vr1", vr1), ("vb1", vb1)):
        np.where(x > 0, np.uint16(0x3F80), np.uint16(0xBF80)).tofile(f"{a.work}/{n}.dat")
    for n, x in (("ONE0", "vr1"), ("ONEB", "vb1")):
        sp.buf(n, os.path.getsize(f"{a.work}/{x}.dat"), f"file {a.work}/{x}.dat")
    sp.buf("Q0", cmax * 65536)
    ones = {"q": "Q0", "vb": "ONEB", "vr": "ONE"}
    maps = {k: build_map(rs, a.tmin) for k, (rs, _) in cs.items()}
    ow = max(len(rs) * 2 * old_splits(rs) for rs, _ in cs.values())
    nw = max(m[2] for m in maps.values())
    for n, w in (("O", ow), ("N", nw)):
        sp.buf(f"OP{n}", w * 32768, "fill 0x7f")
        sp.buf(f"ML{n}", w * 512, "fill 0x7f")
    for k, (rs, K) in cs.items():
        mp, T, wg, nmax = maps[k]
        meta(sp, a, k, rs, mp)
        if not a.new_only:
            old_pair(sp, a.old, len(rs), K, old_splits(rs), k, 0, "run", slots)
        new_pair(sp, a.new, len(rs), K, mp, T, wg, nmax, k, 0, "run")
        sp.l += [f"dump NEW{k} {a.work}/new_{k}.out", f"dump OLD{k} {a.work}/old_{k}.out"]
        if not a.new_only:
            old_pair(sp, a.old, len(rs), K, old_splits(rs), k, 0, "run", slots, **ones)
        new_pair(sp, a.new, len(rs), K, mp, T, wg, nmax, k, 0, "run", **ones)
        sp.l += [f"dump NEW{k} {a.work}/new_{k}.one", f"dump OLD{k} {a.work}/old_{k}.one"]
        if k in POISONED:
            for n, x, b in (("K", kr, kb), ("V", vr, vb)):
                for f, y in zip((f"{n}R0", f"{n}B"), poison(rs, K, x, b)):
                    y.tofile(f"{a.work}/{k}_{f}.bad")
                    sp.l.append(f"load {f} {a.work}/{k}_{f}.bad")
            if not a.new_only:
                old_pair(sp, a.old, len(rs), K, old_splits(rs), k, 0, "run", slots)
            new_pair(sp, a.new, len(rs), K, mp, T, wg, nmax, k, 0, "run")
            sp.l += [f"dump NEW{k} {a.work}/new_{k}.bad", f"dump OLD{k} {a.work}/old_{k}.bad"]
            sp.l += [
                f"load {n} {a.work}/{f}.dat" for n, f in (("KR0", "kr"), ("VR0", "vr"), ("KB", "kb"), ("VB", "vb"))
            ]
    run(a, sp, "check")
    bad = 0
    print(
        f"{'case':10s} reqs   T  wgs  splits | new: rms rel err  worst row  max abs | old: rms rel err  worst row  max abs | new - old max | keys new old | outside new old"
    )
    for k, (rs, K) in cs.items():
        ref = reference(rs, K, q, kr, vr, kb, vb)
        res = [
            from_bf16(np.fromfile(f"{a.work}/{w}_{k}.out", np.uint16)).astype(np.float64).reshape(ref.shape)
            for w in ("new", "old")
        ]
        st = []
        for r in res:
            d = r - ref
            nr = np.sqrt((ref**2).sum(-1))
            row = np.sqrt((d**2).sum(-1)) / nr
            st.append((np.sqrt((d**2).sum() / (ref**2).sum()), row.max(), np.abs(d).max()))
        tot, num = key_sums(rs, K, vr1, vb1)
        keys = []
        for w in ("new", "old"):
            o = from_bf16(np.fromfile(f"{a.work}/{w}_{k}.one", np.uint16)).astype(np.float64).reshape(-1, 2, 8, 128)
            keys.append(same_keys(o, tot, num))
        for i, r in enumerate(rs if keys[0] else []):  # the test itself must notice one missing key
            if r.lo < r.end:
                t1, n1 = tot.copy(), num.copy()
                t1[i * 8 : i * 8 + 8] -= vr1[r.donor if r.lo < r.b else r.slot, r.lo % W]
                n1[i * 8 : i * 8 + 8] -= 1
                assert not same_keys(
                    from_bf16(np.fromfile(f"{a.work}/new_{k}.one", np.uint16))
                    .astype(np.float64)
                    .reshape(-1, 2, 8, 128),
                    t1,
                    n1,
                ), (k, i)
        same = (
            [
                open(f"{a.work}/{w}_{k}.bad", "rb").read() == open(f"{a.work}/{w}_{k}.out", "rb").read()  # noqa: SIM115
                for w in ("new", "old")
            ]
            if k in POISONED
            else []
        )
        ok = (
            np.isfinite(st[0]).all()
            and keys[0]
            and all(same[:1])
            and (a.new_only or (st[0][0] <= 1.5 * st[1][0] and st[0][1] <= 2.5 * st[1][1]))
        )
        bad += not ok
        print(
            f"{k:10s} {len(rs):4d} {maps[k][1]:3d} {maps[k][2]:4d} {maps[k][3]:6d}  | "
            + " | ".join(f"{x:13.2e} {y:12.2e} {z:9.2e}" for x, y, z in st)
            + f" | {np.abs(res[0] - res[1]).max():9.2e} | "
            + " ".join("exact" if x else "WRONG" for x in keys)
            + " | "
            + (" ".join("same" if x else "CHANGED" for x in same) or "-")
            + f" {'ok' if ok else 'FAIL'}"
        )
    sys.exit(bad != 0)


def time_(a):
    for c in [int(x) for x in a.reqs.split(",")]:
        rs = [Req(i, 40000 + 1017 * i) for i in range(c)]
        if a.fills:
            f = [int(x) for x in a.fills.split(",")]
            rs = [Req(i, f[i % len(f)]) for i in range(c)]
        data(a, c, c)
        mp, T, wg, nmax = build_map(rs, a.tmin, a.wmax)
        sp = Spec()
        for l in range(a.layers):
            sp.buf(f"KR{l}", c * RSTR, f"file {a.work}/kr.dat")
            sp.buf(f"VR{l}", c * RSTR, f"file {a.work}/vr.dat")
        for n, x in (("KB", "kb"), ("VB", "vb"), ("Q", "q")):
            sp.buf(n, os.path.getsize(f"{a.work}/{x}.dat"), f"file {a.work}/{x}.dat")
        ns = old_splits(rs)
        for n, w in (("O", c * 2 * ns), ("N", wg)):
            sp.buf(f"OP{n}", w * 32768)
            sp.buf(f"ML{n}", w * 512)
        meta(sp, a, "t", rs, mp)
        what = [(w, p) for w in ("new", "old")[: 1 if a.new_only else 2] for p in ("both", "attn")]
        for which, part in what[-1:] + what * a.rep:  # the first one only warms the GPU up
            sp.l.append("stage clear")
            n0 = len(sp.l)
            for l in range(a.layers):
                old_pair(sp, a.old, c, 6, ns, "t", l, "stage", c) if which == "old" else new_pair(
                    sp, a.new, c, 6, mp, T, wg, nmax, "t", l, "stage"
                )
            if part == "attn":  # drop the merge's dispatch
                st = [i for i in range(n0, len(sp.l)) if sp.l[i] == "stage"]
                for i in st[1::2]:
                    sp.l[i] = "# stage"
            sp.l.append(f"timestaged {a.warm} {a.iters}")
        t = [float(x) / a.layers for x in re.findall(r"timestaged line \d+: ([\d.]+) us", run(a, sp, "time"))][1:]
        t = [t[i :: len(what)] for i in range(len(what))]
        print(
            f"requests {c:2d} T {T} workgroups {wg} splits {nmax}: "
            + "  ".join(f"{w} {p} {min(x):.1f} .. {max(x):.1f}" for (w, p), x in zip(what, t))
            + "  us a layer",
            flush=True,
        )


def host_map(obj):
    """dsp_build_map of the object file as a function (requests, K) -> records, T, workgroups, NW"""
    tool = lambda *c: subprocess.run(c, capture_output=True, text=True, check=True).stdout
    sym = {f[2]: int(f[0], 16) for f in (x.split() for x in tool("nm", obj).splitlines()) if len(f) == 3}
    lo, hi = sym["dsp_build_map"], sym["dsp_build_map_end"]
    text = tool("objdump", "-r", "-j", ".text", obj)
    assert not [x for x in re.findall(r"^([0-9a-f]{16}) R_", text, re.MULTILINE) if lo <= int(x, 16) < hi], (
        "relocations"
    )
    with tempfile.TemporaryDirectory() as d:
        tool("objcopy", "-O", "binary", "-j", ".text", obj, f"{d}/t")
        code = open(f"{d}/t", "rb").read()[lo:hi]  # noqa: SIM115
    # push rdx; call code; pop r8; [r8] = eax, edx, ecx; ret
    stub = bytes.fromhex("52e80f00000041584189004189500441894808c3").ljust(21, b"\x90")
    m = mmap.mmap(-1, 1 << 16, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    m.write(stub + code)
    f = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ctypes.addressof(ctypes.c_char.from_buffer(m))
    )

    def call(reqs):
        sl = np.array([[r.slot | r.donor << 8, r.prefix] for r in reqs] or [[0, 0]], np.uint32)
        bp = np.array([[r.end, r.begin] for r in reqs] or [[0, 0]], np.uint32)
        args = np.zeros(16, np.uint64)
        args[3], args[4] = sl.ctypes.data, bp.ctypes.data  # CbDsArgs: req_slots, req_base_pos, c_draft
        args.view(np.uint32)[13] = len(reqs)
        mp, out = np.full((66, 8), 0x55555555, np.uint32), np.zeros(3, np.uint32)
        f(args.ctypes.data, mp.ctypes.data, out.ctypes.data)
        assert (mp[64:] == 0x55555555).all(), "write past the map"
        return mp[:64], int(out[1]), int(out[0]), int(out[2])

    call.code = m  # f holds only the address
    return call


def map_(a):
    call, rng = host_map(a.obj), np.random.default_rng(3)
    sets = [rs for rs, _ in cases().values()]
    for c in range(1, 65):
        sets += [
            [Req(i, 40000 + 1017 * i) for i in range(c)],
            [Req(i, 10**6 + i, 0, i ^ 1, 10**6 - 7) for i in range(c)],
        ]
    for _ in range(a.iters * 100):
        rs = []
        for _ in range(int(rng.integers(1, 65))):
            end = int(rng.integers(0, [40, 3000, 33000, 70000, 1 << 20][rng.integers(5)]))
            beg = int(rng.integers(0, end + 40)) if rng.random() < 0.5 else 0
            pre = int(rng.integers(0, end + 40)) if rng.random() < 0.5 else 0
            rs.append(Req(int(rng.integers(64)), end, beg, int(rng.integers(64)), pre))
        sets.append(rs)
    most = 0
    for rs in sets:
        mp, T, wg, nmax = build_map(rs, a.tmin, a.wmax)
        hm, ht, hwg, hnw = call(rs)
        n = 64 if len(rs) > 32 else 32
        assert (ht, hwg, hnw) == (T, wg, min(8, -(-nmax // 20))), (ht, hwg, hnw, T, wg, nmax)
        assert (hm[: len(rs), :6] == mp[: len(rs), :6]).all() and (hm[len(rs) : n, 0] == 0xFFFFFFFF).all()
        assert wg <= a.wmax
        most = max(most, wg)
        for r, m in zip(rs, hm):  # the splits of a part cover its tiles, none is empty
            assert max(0, r.end - W, r.begin) == r.lo or r.lo == r.end
            for lo, hi, k in ((r.lo, r.b, int(m[1]) & 0xFFFF), (r.b, r.end, int(m[1]) >> 16)):
                assert (k - 1) * T < tiles(lo, hi) <= k * T, (r.__dict__, k, T)
    assert call([])[2] == 0 and call([Req(0, 5), Req(1, 0x80000000)])[2] == 0
    print(f"map: {len(sets)} request sets equal, up to {most} workgroups")


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("check", "time", "map"))
for o in ("krun", "new", "old", "work", "obj"):
    ap.add_argument(f"--{o}", default="")
ap.add_argument("--run", default="")
ap.add_argument("--cases", default="")
ap.add_argument("--fills", default="")
ap.add_argument("--reqs", default="1,3,6,10,14,20,32")
ap.add_argument("--layers", type=int, default=5)
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--rep", type=int, default=5)
ap.add_argument("--warm", type=int, default=10)
ap.add_argument("--tmin", type=int, default=8)
ap.add_argument("--wmax", type=int, default=1024)
ap.add_argument("--new-only", action="store_true")
a = ap.parse_args()
need = ("obj",) if a.mode == "map" else ("krun", "new", "old", "work")
if not all(getattr(a, o) for o in need):
    ap.error(f"{a.mode} needs " + ", ".join(f"--{o}" for o in need))
if a.work:
    os.makedirs(a.work, exist_ok=True)
{"check": check, "time": time_, "map": map_}[a.mode](a)
