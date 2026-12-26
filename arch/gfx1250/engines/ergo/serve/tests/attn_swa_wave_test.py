# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""k_cb_attn_swa_wNN_ergo (sliding-window attention of a large step, one dispatch) against a numpy reference and against the
kernels it replaces: k_cb_attn_bf16kvw_q8_ergo over the decode tiles and k_cb_attn_bf16kvw_q16_ergo over the prefill tiles, one KV
split each. "split": w16 over the decode tiles, then q16 over the prefill tiles (the engine, without a barrier between them, in steps of
more than 192 tiles).

  python3 tests/attn_swa_wave_test.py --krun KRUN --work DIR [--wrap "CMD ARGS"] [--build build] [--check] [--big-pages]
      [--time] [--cold] [--images w16,w32,split] [--rows 256,512,998,1024,2042]

--check      edge cases (tiles of 1 to 8 rows, short contexts, every alignment of the window start, the end of the block table) and
             steps of --rows rows: 6 decode tiles of 7 rows and 1 to 4 prefill requests, or prefill only; two runs, the same bits
--big-pages  the same with page ids up to 131,071
--time       12 layers back to back; --cold: a copy of every image for every layer. "current" has the key splits and the merge the engine
             uses in steps of up to 512 rows, "new" is what --swa-wave picks. The engine runs q8 and q16 without a barrier between them,
             the test has one: the pair takes at most "current", at least the slower one alone
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_swa_fused_test import MPR, NPAGE, WIN, pages_of, pool, reference
from qkv_fused_test import F32, Spec, cold_copy, dec, enc

WAVES = {"w16": 4, "w32": 2}  # workgroups a (tile, KV head)
OUTB = 4700 * 4096


def make_step(rng, reqs, ids, small=8):
    """reqs: (first position, rows). Tiles of 8 rows {first row, first position, slot, rows}; the lists of the current kernels are
    requests of one tile (q8) and, for the others, tiles of 16 rows (q16)"""
    slots, t8, dq, pf, r = rng.permutation(len(reqs)), [], [], [], 0
    for (p, n), s in zip(reqs, slots):
        for step, dst in ((8, t8), (16, pf if n > 8 else dq)):
            dst += [(r + i, p + i, s, min(step, n - i)) for i in range(0, n, step)]
        r += n
    bt = np.full((len(reqs), MPR), 0xFFFFFFFF, np.uint32)
    need = sorted({(int(t[2]), p) for t in t8 for p in pages_of(int(t[1]), int(t[3]))})
    assert len(need) <= len(ids) and max(p for _, p in need) < MPR
    pick = rng.permutation(len(ids) - 1)[: len(need)]
    pick[0] = len(ids) - 1  # the pool's last page is always in use
    for (s, p), i in zip(need, pick):
        bt[s, p] = ids[i]
    q = (rng.standard_normal((r, 16, 128)) * rng.uniform(0.3, 3, (r, 16, 1))).astype(F32)
    u = lambda x: np.array(x or [(0, 0, 0, 0)], np.uint32)
    return dict(M=r, nt=len(t8), nd=len(dq), np=len(pf), tiles=u(t8), dq=u(dq), pf=u(pf), bt=bt, q=q)  # noqa: C408


def step_of(rng, M, ndec, nreq):
    left = M - 7 * ndec
    return [(int(rng.integers(520, 8000)), 7) for _ in range(ndec)] + [
        (int(rng.integers(0, 6000)), left // nreq + (i < left % nreq)) for i in range(nreq)
    ]


def splits(c):
    """key splits of a sliding-window layer (muse_cb_forward_816b, .sp_done)"""
    return 1 if c["M"] > 512 else 2 ** int(np.log2(min(4, -(-256 // (2 * c["nt"])))))


def picked(c):
    return "split" if c["nt"] > 192 else "w16" if c["nt"] <= 32 else "w32"


def current(c, which=("q8", "q16"), ns=1):
    o, ml = [], f"part {512 << 20}"
    for k, n, lst, block in (("q8", c["nd"], "dq", 64), ("q16", c["np"], "pf", 128)):
        a = [
            (0, "ptr", "part" if ns > 1 else "out"),
            (8, "ptr" if ns > 1 else "null", ml),
            (16, "ptr", "q"),
            (24, "ptr", "kp"),
            (32, "ptr", "vp"),
            (40, "null", None),
            (48, "null", None),
            (56, "ptr", "bt"),
            (64, "ptr", lst),
            (76, "u32", MPR),
            (80, "u32", WIN),
            (84, "u32", c["M"]),
            (88, "u32", ns if ns > 1 else 0),
            (96, "null", None),
        ]
        if n and k in which:
            o.append(dict(k=f"k_cb_attn_bf16kvw_{k}_ergo", block=block, grid=n * 2 * ns, lds=215040, kargs=112, args=a))  # noqa: C408
    if ns > 1:
        a = [
            (0, "ptr", "out"),
            (8, "ptr", "part"),
            (16, "ptr", ml),
            (24, "null", None),
            (32, "u32", c["M"] * 16),
            (36, "u32", ns),
            (40, "null", None),
        ]
        o.append(dict(k="k_cb_gqa_splitkv_merge_bf16_ergo", block=32, grid=c["M"] * 16, lds=0, kargs=48, args=a))  # noqa: C408
    return o


def new(c, im):
    if im == "split":
        return (new(dict(c, nt=c["nd"]), "w16 dq") if c["nd"] else []) + current(c, ("q16",))
    im, lst = im.split() if " " in im else (im, "tiles")
    a = [
        (0, "ptr", "out"),
        (8, "null", None),
        (16, "ptr", "q"),
        (24, "ptr", "kp"),
        (32, "ptr", "vp"),
        (40, "null", None),
        (56, "ptr", "bt"),
        (64, "ptr", lst),
        (76, "u32", MPR),
        (80, "u32", WIN),
    ]
    return [dict(k=f"k_cb_attn_swa_{im}_ergo", block=32, grid=c["nt"] * 2 * WAVES[im], lds=0, kargs=96, args=a)]  # noqa: C408


def check(a, big):
    rng, ok, npage = np.random.default_rng(12), True, 131072 if big else NPAGE
    s = Spec(a, "wbig" if big else "wchk")
    ids = np.arange(NPAGE)
    if big:  # around every power of two, and random ones
        ids = np.array(
            [p for b in range(11, 18) for p in (2**b - 1, 2**b, 2**b + 1) if p < npage] + [0, 1, npage - 2, npage - 1]
        )
        ids = np.unique(np.concatenate([ids, rng.permutation(npage)[: NPAGE - len(ids)]]))
        ids = ids[-NPAGE:]
    K = enc(rng.standard_normal((len(ids), 16, 2, 128)).astype(F32))
    V = enc((rng.standard_normal((len(ids), 16, 2, 128)) * 2).astype(F32))
    pool(s, "kp", ids, K, npage), pool(s, "vp", ids, V, npage)
    s.buf("out", OUTB)
    end, steps = MPR * 16, []
    if not a.steps_only:
        steps += [
            ("1 row", [(0, 1)]),
            ("1 row", [(700, 1)]),
            ("8 rows", [(0, 8)]),
            ("8 rows", [(506, 8)]),
            ("7 rows", [(8000, 7)]),
        ]
        steps += [
            ("table end", [(end - 8, 8)]),
            ("table end", [(end - 24, 7), (end - 8, 7), (end - 1, 1), (end - 90, 90)]),
        ]
        steps += [
            ("window start", [(512 + i, 8) for i in range(16)]),
            ("window start", [(528 + i, 7) for i in range(16)]),
            ("window filling", [(496 + i, 8) for i in range(16)]),
            ("short", [(9 * i, 7) for i in range(16)]),
            ("short prefill", [(0, 100)]),
            ("short prefill", [(3, 61), (480, 77)]),
        ]
        steps += [("mixed", list(zip(rng.integers(0, 1200, t), rng.integers(1, 9, t)))) for t in (2, 9, 25, 32)]
    for M in a.rows:
        for nd, nr in ((6, 1 + M % 4), (0, 2)) if not big else ((6, 3),):
            steps.append((f"{nd} + {nr} requests", step_of(rng, M, nd, nr)))
    out = []
    for i, (name, reqs) in enumerate(steps):
        c = make_step(rng, [(int(p), int(n)) for p, n in reqs], ids)
        for n in ("q", "bt", "tiles", "dq", "pf"):
            s.arr(f"{n}{i}", c[n])
        sub, o = {n: f"{n}{i}" for n in ("q", "bt", "tiles", "dq", "pf")}, {}
        for ver in ["current"] + [x + y for x in a.images for y in ("", " again")]:
            s.clear("out")
            for d in current(c) if ver == "current" else new(c, ver.split()[0]):
                s.run(d, sub)
            o[ver] = s.dump("out", 0, (c["M"] + 1) * 4096)
        out.append((name, reqs, c, o))
    s.go()
    Kd, Vd = dec(K).astype(np.float64), dec(V).astype(np.float64)
    for name, reqs, c, o in out:
        ref, M = reference(c, ids, Kd, Vd), c["M"]
        line, base, raw = [], None, {}
        for ver, f in o.items():
            r = raw[ver] = np.fromfile(f, np.uint16)
            if ver.endswith("again"):
                same = bool((r == raw[ver.split()[0]]).all())
                ok &= same
                line[-1] += "" if same else ", NOT THE SAME BITS TWICE"
                continue
            x = dec(r[: M * 2048].reshape(M, 16, 128)).astype(np.float64)
            e = np.abs(x - ref).max(-1) / np.abs(ref).max(-1)  # a row and head, relative to its largest element
            base = x if base is None else base
            stray, good = int(r[M * 2048 :].any()), bool(np.isfinite(x).all() and e.max() < 1.2e-2)
            d = float((np.abs(x - base).max(-1) / np.abs(ref).max(-1)).max())
            line.append(
                f"{ver} {e.max():.1e} / {e.mean():.1e}"
                + ("" if ver == "current" else f", to current {d:.1e}")
                + (" STRAY" if stray else "")
            )
            if ver != "current":
                ok &= good and not stray
                line[-1] += "" if good and not stray else f"   BAD (first row {int(np.argmax(~(e.max(-1) < 1.2e-2)))})"
        print(
            f"{name:15s} M {M:4d}, {c['nt']:3d} tiles, positions {min(p for p, _ in reqs)}..{max(p + n for p, n in reqs) - 1}: "
            "error max / mean " + "; ".join(line)
        )
    print("ALL OK" if ok else "FAILED")
    return ok


def timing(a):
    NL, rng, ids = 12, np.random.default_rng(3), np.arange(NPAGE)
    s = Spec(a, "wtime")
    for n in ("kp", "vp"):
        x = enc(rng.standard_normal((NPAGE, 16, 2, 128)).astype(F32))
        x.tofile(f"{a.work}/wtime_{n}.bin")
        s.L += [f"buf {n}{i} {x.nbytes} file {a.work}/wtime_{n}.bin" for i in range(NL)]
    s.buf("out", OUTB), s.buf("part", 640 << 20)
    tag, vers = [], ["current", "q8 alone", "q16 alone", "new"] + a.images
    for M in a.rows:
        for nd in (6, 0):
            c = make_step(rng, step_of(rng, M, nd, 2), ids)
            sub = {n: f"{n}_{M}_{nd}" for n in ("q", "bt", "tiles", "dq", "pf")}
            for n in sub:  # noqa: PLC0206
                s.arr(sub[n], c[n])
            for ver in vers:
                if nd == 0 and "alone" in ver:
                    continue
                s.L.append("stage clear")
                for i in range(NL):
                    for d in (
                        new(c, picked(c) if ver == "new" else ver)
                        if ver == "new" or ver in a.images
                        else current(c, ver.split()[:1])
                        if "alone" in ver
                        else current(c, ns=splits(c))
                    ):
                        s.kern(d, dict(sub, kp=f"kp{i}", vp=f"vp{i}"), cold_copy(a, d["k"], i) if a.cold else None)
                        s.L.append("stage")
                s.L.append("timestaged 3 40")
                tag.append((M, nd, f"{c['nt']:3d} tiles, {splits(c)} splits, new = {picked(c)}", ver, len(s.L)))
    r = s.go()
    for M in a.rows:
        for nd in (6, 0):
            x = {v: (r[ln] / NL, nt) for m, n, nt, v, ln in tag if (m, n) == (M, nd)}
            print(
                f"{M:4d} rows, {nd} decode tiles, {x['current'][1]}: "
                + ", ".join(f"{v} {t:6.2f} us" for v, (t, _) in x.items())
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--krun", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--dry", action="store_true", help="write the specs, run nothing")
    p.add_argument("--wrap", default="", help="command in front of krun (GPU selection, lock)")
    p.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    p.add_argument("--images", default="w16,w32,split", type=lambda x: x.split(","))
    p.add_argument("--rows", default="256,512,998,1024,2042", type=lambda x: [int(i) for i in x.split(",") if i])
    p.add_argument("--steps-only", action="store_true", help="--check without the edge cases")
    for f in ("check", "big-pages", "time", "cold"):
        p.add_argument("--" + f, action="store_true")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    ok = True
    if a.check:
        ok &= check(a, False)
    if a.big_pages:
        ok &= check(a, True)
    if a.time:
        timing(a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
