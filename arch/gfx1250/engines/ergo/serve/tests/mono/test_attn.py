# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P3 attention and the KV cells of the belt, alone on the CPU emulator, against numpy (float64 with the exact values of the cache).

  test_attn.py WORKDIR [--cases s1,s2,..] [--phases 3-3] [--flag readback] [--flags 2] [--resets] [--no-poison] [--waitcheck]

--phases 1-3: with the real P1 and P2 in front, so P3 finds its page ids loaded under P1; QH and KVN of the run are the inputs of the comparison.
--resets: P3 followed by its own resets(.., "PX"): OP and ML must be empty at the end.

A case: sliding or global, requests [(cached tokens, rows)], units to run (default: the whole plan), pages without an id. Page ids are scattered,
rows >= M of the inputs are NaN, cache positions that hold no key (behind the cached length, unused pages) are large numbers, LDS and registers start as NaN."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref
import spec
import test_qkv as TQ
from mono import attn
from mono import regs as R

CASES = {  # name: (global, [(pos, rows)], number of units or None, missing pages [(slot, page)], score gain)
    "s0": (0, [(0, 3)], None, (), 1),
    "g0": (1, [(0, 3), (3, 8)], None, (), 1),
    "s1": (0, [(1, 7)], None, (), 1),
    "s15": (0, [(15, 1)], None, (), 1),
    "s16": (0, [(16, 8)], None, (), 1),
    "s17": (0, [(17, 7), (1, 8)], None, (), 1),
    "s511": (0, [(511, 7), (512, 8)], None, (), 1),
    "s513": (0, [(513, 8), (5000, 8)], None, (), 1),
    "s5000": (0, [(5000, 7)], None, ((0, 290), (0, 312)), 1),
    "shot": (0, [(700, 7), (33, 2)], None, (), 9),
    "g1": (1, [(1, 7)], None, (), 1),
    "g15": (1, [(15, 1)], None, (), 1),
    "g16": (1, [(16, 8)], None, (), 1),
    "g17": (1, [(17, 7), (1, 8)], None, (), 1),
    "g511": (1, [(511, 7), (512, 8)], None, (), 1),
    "g513": (1, [(513, 8), (5000, 8)], None, (), 1),
    "g5000": (1, [(5000, 7)], None, ((0, 100), (0, 101), (0, 312)), 1),
    "ghot": (1, [(700, 7), (33, 2)], None, (), 9),
    "glong": (1, [(70000, 7)], 6, ((0, 4370),), 1),
    "glhot": (1, [(70000, 8), (9000, 8)], 6, (), 9),
}


def attention(m, qh, kvn, missing):
    """-> {unit: (OP [rows, 16, 128], log(sum of e^S) [rows, 16], sum P |V| / l [rows, 16, 128])}"""
    out = {}
    q = ref.unbf(qh).astype(np.float64)
    for u, un in enumerate(m.units):
        pos, n, first, slot = un["pos"], un["rows"], un["first"], un["slot"]
        a, b = min(pos, un["page0"] * 16), min(pos, (un["page0"] + un["pages"]) * 16)
        keys = np.arange(a, b)
        keys = keys[[(slot, p // 16) not in missing for p in keys]] if len(missing) else keys
        kv = []
        for c, s in m.kvdata[slot]:
            kv.append(
                ref.unbf(c[keys]).astype(np.float64)
                if s is None
                else ref.E4M3[c[keys]] * s[keys].astype(np.float64)[..., None]
            )
        k, v = kv
        if un["last"]:
            new = ref.unbf(kvn[first : first + n]).astype(np.float64)
            keys = np.concatenate([keys, pos + np.arange(n)])
            k, v = np.concatenate([k, new[:, :2]]), np.concatenate([v, new[:, 2:]])
        rp = pos + np.arange(n)[:, None]
        ok = keys[None] <= rp
        if not m.is_glob:
            ok &= keys[None] > rp - 512
        op, lg, av = np.zeros((n, 16, 128)), np.full((n, 16), -np.inf), np.zeros((n, 16, 128))
        for j in range(16):
            if len(keys):
                S = np.where(ok, q[first : first + n, j] @ k[:, j >> 3].T, -np.inf)
                mx = np.where(ok.any(1), S.max(1), 0)
                P = np.exp(S - mx[:, None])
                l = P.sum(1)
                op[:, j] = P @ v[:, j >> 3] / np.where(l == 0, 1, l)[:, None]
                av[:, j] = P @ np.abs(v[:, j >> 3]) / np.where(l == 0, 1, l)[:, None]
                lg[:, j] = np.where(l > 0, np.log(np.where(l > 0, l, 1)) + mx, -np.inf)
        out[u] = op, lg, av
    return out


def garbage(m):
    """cache planes with large finite numbers wherever no key lies"""
    real, g = m._kv_planes, np.random.default_rng(77)

    def planes():
        p = real()
        used = np.zeros(p["K"].shape[:2], bool)
        for slot, (pos, _) in enumerate(m.reqs):
            for pg in range((pos + 15) // 16):
                if p["bt"][slot, pg] != 0xFFFFFFFF:
                    used[p["bt"][slot, pg], : min(16, pos - 16 * pg)] = True
        for n in ("K", "V"):
            bad = g.standard_normal(p[n].shape, np.float32) * (400 if m.is_glob else 1e4)
            bad = ref.e4m3_encode(bad) if m.is_glob else ref.bf(bad)
            p[n][~used] = bad[~used]
        return p

    m._kv_planes = planes


def one(name, work, img, flags, phases=(3, 3), resets=False):
    glob, reqs, units, missing, gain = CASES[name]
    M = sum(n for _, n in reqs)
    m = spec.Mono(
        f"{work}/{name}{'r' if resets else ''}",
        M=M,
        reqs=reqs,
        is_glob=bool(glob),
        il=3 if glob else 2,
        flags=flags,
        seq=5,
    )
    if units:
        step = max(1, (len(m.units) - 1) // (units - 1))
        m.units = (m.units[::-1][::step])[:units][::-1]
    m.bt_missing = missing
    g = np.random.default_rng(len(name) + M)
    m.kv(ref.rand_kv(reqs, bool(glob), seed=M))
    garbage(m)
    qh = ref.bf(g.standard_normal((M, 16, 128), np.float32) * np.float32(gain / np.sqrt(128)))
    if gain > 1:  # rows that look for one cached key: S far over 64, late in the unit
        for r in range(M):
            slot = m.slot[r]
            K = m.kvdata[slot][0]
            k = int(g.integers(0, reqs[slot][0]))
            v = ref.unbf(K[0][k]) if K[1] is None else ref.E4M3[K[0][k]] * K[1][k][:, None]
            qh[r, r % 16] = ref.bf(
                np.asarray(v[(r % 16) >> 3], np.float32) * np.float32(gain * g.uniform(0.3, 1.4) / np.sqrt(128))
            )
    kvn = ref.bf(g.standard_normal((M, 4, 128), np.float32) * np.array([1, 1, 2, 2], np.float32)[:, None])
    if phases[0] == 1:
        m.put("x_bf16", ref.bf(g.standard_normal((M, ref.H), np.float32)), nan=True)
        m.weights(
            dict(  # noqa: C408
                wqkv=ref.bf(g.standard_normal((2560, ref.H), np.float32) / 90),
                q_norm=g.uniform(0.8, 1.2, 128).astype(np.float32) * np.float32(gain),
                k_norm=g.uniform(0.8, 1.2, 128).astype(np.float32),
            )
        )
        r = m.run(img, phases=phases, dump=["QH", "KVN", "OP", "ML"])
        qh, kvn = r.get("QH"), r.get("KVN")
        assert qh.shape == (M, 16, 128) and kvn.shape == (M, 4, 128)
    else:
        m.put("QH", qh, nan=True)
        m.put("KVN", kvn, nan=True)
        r = m.run(img, phases=phases, dump=["OP", "ML"])
    op, ml = r.raw("OP"), r.raw("ML")
    if resets:
        ok = bool((op == 0xFFFF).all() and (ml.view(np.uint32) == 0xFFFFFFFF).all())
        print(f"{'ok  ' if ok else 'FAIL'} {name}: resets, OP and ML of {len(m.units)} units are empty again")
        return ok, m
    want = attention(m, qh, kvn, set(missing))
    ok, eo, el, n0 = True, 0.0, 0.0, 0
    seen_o, seen_m = np.zeros((8, 16, 256), bool), np.zeros((8, 16, 256), bool)
    for u, (o, lg, av) in want.items():
        n = len(o)
        got = ref.unbf(op[:n, :, u]).astype(np.float64)
        mm, l = ml[:n, :, u, 0].astype(np.float64), ml[:n, :, u, 1].astype(np.float64)
        seen_o[:n, :, u] = seen_m[:n, :, u] = True
        none = np.isneginf(lg)
        n0 += int(none.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            gl = np.where(l > 0, mm + np.log(np.where(l > 0, l, 1)), -np.inf)
        if not (np.isfinite(got).all() and np.isfinite(mm).all() and (np.isneginf(gl) == none).all()):
            print(f"FAIL {name} unit {u}: NaN, or a wrong set of rows without a key")
            ok = False
            continue
        eo = max(
            eo, (np.abs(got - o) / (av + np.abs(o) + 0.02)).max()
        )  # BF16 rounds P and OP by 2^-8 of their value at most
        el = max(el, np.abs(gl - lg)[~none].max() if (~none).any() else 0)
    tol_o, tol_l = 2.0**-8, 2e-4 * max(1, gain * gain)
    ok &= bool(eo <= tol_o and el <= tol_l)
    clean = (op[~seen_o] == 0xFFFF).all() and (ml.view(np.uint32)[~seen_m] == 0xFFFFFFFF).all()
    full = not (op[seen_o].reshape(-1, 2) == 0xFFFF).all(-1).any()
    if not (clean and full):
        ok = False
        print(f"FAIL {name}: stores outside the units and rows ({clean=}) or a dword that is still empty ({full=})")
    print(
        f"{'ok  ' if ok else 'FAIL'} {name}: {len(m.units)} units, W {max(u['pages'] for u in m.units)}, {M} rows; largest error OP {eo:.4g} (limit {tol_o:.3g}), log sum {el:.3g} (limit {tol_l:.3g}); {n0} rows x heads without a key"
    )
    return ok, m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--flag", default="readback")
    ap.add_argument("--flags", type=int, default=2)
    ap.add_argument("--phases", default="3-3")
    ap.add_argument("--resets", action="store_true")
    ap.add_argument("--no-poison", action="store_true")
    ap.add_argument("--waitcheck", action="store_true")
    A = ap.parse_args()
    Path(A.work).mkdir(parents=True, exist_ok=True)
    phases = tuple(map(int, A.phases.split("-")))
    img = str(Path(A.work).resolve() / f"mono_attn_{A.phases}_{A.flag}{'_resets' if A.resets else ''}.bin")
    run = attn.Attn.run
    if A.resets:
        attn.Attn.run = lambda q, a, sy, rf: (run(q, a, sy, rf), q.resets(a, sy, rf, "PX", R.M, R.PAR))
    TQ.build(phases, img, A.flag, not A.no_poison)
    attn.Attn.run = run
    ok = True
    for c in A.cases.split(","):
        good, m = one(c, A.work, img, A.flags, phases, A.resets)
        ok &= good
        if A.waitcheck:
            ok &= m.waitcheck(img) == 0
    print("PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
