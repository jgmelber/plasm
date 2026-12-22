# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo serve prefill attention (gluon/attn_pf.py -> build/ergo_attn_pf_fp8_*.bin): checks and timing via krun.

    python3 test_attn_pf.py check [--kernel TAG] [--keep DIR]
    python3 test_attn_pf.py time  [--kernel TAG] [--ctx 70000,100000,140000] [--chunk 986] [--decodes 37]

check: small batches (prefill chunks on a prefix, a fresh prompt, several requests, window 512 and 0) against
  the numpy reference of the kernel's own math (kernel_tests.attn_split_ref with a TILE_N-key softmax step),
  n_splits 0 (fused bf16), 1 and 4 (+ the engine's merge kernel); plus the float64 reference (sanity gate).
time: the mixed-step shape the c32 AgentX profile showed (one prefill chunk of --chunk tokens appended to a
  prefix of --ctx tokens, global layer): the current kernel (k_cb_gqa_pairv_fp8_ergo, 8-row tiles, the
  engine's split heuristic) and the new kernel (n_splits sweep), each + merge; with --decodes N also the old
  kernel on the full mixed batch (chunk + N one-row decodes at ~70K context), the dispatch the engine makes.
  Inputs are constant fills (no NaN) except the block table, so nothing big is written to disk.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel_tests as kt

F32 = np.float32
NQ, NKV, HD, PAGE = kt.NQ, kt.NKV, kt.HD, kt.PAGE
DEF_TAG = "ergo_attn_pf_fp8_q16_n64_b2_w4"


def cfg_of(tag):
    q = int(tag.split("_q")[1].split("_")[0])
    n = int(tag.split("_n")[1].split("_")[0])
    w = int(tag.split("_w")[-1])
    return q, n, w


def lds_of(a, tag):
    for ln in (Path(a.build) / f"{tag}.inc").read_text().splitlines():
        if "_LDS " in ln:
            return int(ln.split()[2])
    raise KeyError("LDS")


class PfBatch:
    """Requests (ctx_before, n_new); tiles of up to BQ tokens (new kernel) and of 8 (old kernel)."""

    def __init__(self, reqs, rng, window, bq, spare=1.1, perm=True):
        self.reqs, self.window = reqs, window
        self.M = sum(n for _, n in reqs)
        npg = [-(-(c + n) // PAGE) for c, n in reqs]
        self.mpr = -(-max(npg) // 16) * 16
        self.n_pool = int(sum(npg) * spare) + 2
        self.poison = self.n_pool - 1
        order = rng.permutation(self.n_pool - 1) if perm else np.arange(self.n_pool - 1)
        self.bt = np.full((len(reqs), self.mpr), 0xFFFFFFFF, np.uint32)
        o = t = 0
        self.tok_slot, self.tok_pos, self.tiles, self.tiles8 = [], [], [], []
        for r, ((c, n), np_) in enumerate(zip(reqs, npg)):
            self.bt[r, :np_] = order[o : o + np_]
            o += np_
            for j in range(n):
                self.tok_slot.append(r)
                self.tok_pos.append(c + j)
            for j in range(0, n, bq):
                self.tiles.append((t + j, c + j, r, min(bq, n - j)))
            for j in range(0, n, 8):
                self.tiles8.append((t + j, c + j, r, min(8, n - j)))
            t += n
        self.tok_slot = np.array(self.tok_slot)
        self.tok_pos = np.array(self.tok_pos)
        self.tiles_arr = np.array(self.tiles, np.uint32).reshape(-1, 4)
        self.tiles8_arr = np.array(self.tiles8, np.uint32).reshape(-1, 4)

    def t_start_all(self, p0):
        lo = (p0 + 1 - self.window) if (self.window and self.window < p0 + 1) else 0
        return lo & ~15


MATH = "fp8"  # "fp8": Q and P quantized to e4m3 (legacy kernels); "bf16": BF16-compute (AgentX rule) on the FP8 pool;
#               "bf16kv": BF16-compute on a bf16(e4m3 * scale) copy of the pool (the engine's dequant pass)


def bf16kv_pools(pool):
    """bf16 K/V pools [page, row, kvh, d] = bf16(e4m3 * scale), as k_cb_kv_dequant_bf16_ergo writes them."""
    out = {}
    for c, sc in (("kc", "ks"), ("vc", "vs")):
        vals = kt.E4M3[pool[c]] * pool[sc].transpose(0, 2, 1)[..., None]
        out[c] = kt.bf16_encode(vals.astype(F32)).astype(np.uint16)
    return out


def split_ref_bf16(q, keys, kc, ks, vc, vs, qpos, window, chunk):
    """BF16-compute attention with FP8 KV: Q -> bf16, S = (Q_bf16 . K_e4m3) * ks * C_ATT (f32 accumulate),
    p = exp2(S - m) in f32, P_bf16 = bf16(p * vs), O += P_bf16 . V_e4m3 (e4m3 values are exact in bf16)."""
    L = len(keys)
    nch = -(-L // chunk)
    pad = nch * chunk - L
    qb = kt.bf16_round(q.astype(F32))
    S = (qb @ kc.astype(np.float64).T) * (ks[None, None, :] * np.float64(kt.C_ATT))
    qpos = np.asarray(qpos)
    lo = np.maximum(0, qpos + 1 - window) if window else np.zeros_like(qpos)
    valid = (keys[None, :] <= qpos[:, None]) & (keys[None, :] >= lo[:, None])
    S = np.where(valid[None], S, -np.inf)
    H, m = S.shape[:2]
    S = np.concatenate([S, np.full((H, m, pad), -np.inf)], -1).reshape(H, m, nch, chunk)
    vsp = np.concatenate([vs, np.zeros(pad)]).reshape(nch, chunk)
    vdp = np.concatenate([vc.astype(np.float64), np.zeros((pad, HD))]).reshape(nch, chunk, HD)
    mrun = np.maximum.accumulate(np.maximum(S.max(-1), -1e30), axis=-1)
    with np.errstate(invalid="ignore"):
        p = np.nan_to_num(np.exp2(S - mrun[..., None]), nan=0.0)
    mfin = mrun[..., -1]
    w = np.exp2(mrun - mfin[..., None])
    l = (p.sum(-1) * w).sum(-1)
    pb = kt.bf16_round((p * vsp[None, None]).astype(F32))
    contrib = np.einsum("hmck,ckd->hmcd", pb, vdp)
    return (contrib * w[..., None]).sum(2), mfin, l


def split_ref(q, keys, kc, ks, vc, vs, qpos, window, chunk):
    """kernel_tests.attn_split_ref with a `chunk`-key online-softmax step (the new kernel's TILE_N)."""
    if MATH in ("bf16", "bf16kv"):
        return split_ref_bf16(q, keys, kc, ks, vc, vs, qpos, window, chunk)
    L = len(keys)
    nch = -(-L // chunk)
    pad = nch * chunk - L
    qs = (q.astype(F32) * kt.C_ATT).astype(F32)
    amax = np.abs(qs).max(-1)
    z = amax == 0
    with np.errstate(divide="ignore"):
        qsc = np.where(z, F32(1), (amax * kt.INV440).astype(F32)).astype(np.float64)
        inv = np.where(z, F32(1), (kt.F440 * (F32(1) / amax).astype(F32)).astype(F32))
    q8 = kt.E4M3[kt.e4m3_encode((qs * inv[..., None]).astype(F32))]
    S = (q8 @ kc.astype(np.float64).T) * (qsc[..., None] * ks[None, None, :])
    qpos = np.asarray(qpos)
    lo = np.maximum(0, qpos + 1 - window) if window else np.zeros_like(qpos)
    valid = (keys[None, :] <= qpos[:, None]) & (keys[None, :] >= lo[:, None])
    S = np.where(valid[None], S, -np.inf)
    H, m = S.shape[:2]
    S = np.concatenate([S, np.full((H, m, pad), -np.inf)], -1).reshape(H, m, nch, chunk)
    vsp = np.concatenate([vs, np.zeros(pad)]).reshape(nch, chunk)
    vdp = np.concatenate([vc.astype(np.float64), np.zeros((pad, HD))]).reshape(nch, chunk, HD)
    mrun = np.maximum.accumulate(np.maximum(S.max(-1), -1e30), axis=-1)
    with np.errstate(invalid="ignore"):
        p = np.nan_to_num(np.exp2(S - mrun[..., None]), nan=0.0)
    mfin = mrun[..., -1]
    w = np.exp2(mrun - mfin[..., None])
    l = (p.sum(-1) * w).sum(-1)
    pv = p * vsp[None, None]
    pvmax = pv.max(-1).astype(F32)
    z = pvmax == 0
    with np.errstate(divide="ignore", over="ignore"):
        psc = np.where(z, F32(1), (pvmax * kt.INV440).astype(F32)).astype(F32)
        inv = np.where(z, F32(1), (kt.F440 * (F32(1) / pvmax).astype(F32)).astype(F32)).astype(F32)
    big = ~np.isfinite(inv)
    inv = np.where(big, F32(2.0**126), inv)
    psc = np.where(big, F32(2.0**-126), psc)
    p8 = kt.E4M3[kt.e4m3_encode((pv.astype(F32) * inv[..., None]).astype(F32))]
    contrib = np.einsum("hmck,ckd->hmcd", p8, vdp) * psc[..., None].astype(np.float64)
    return (contrib * w[..., None]).sum(2), mfin, l


def split_ranges(b, tile, ns, chunk):
    _, p0, _, m = tile
    t0, tend = b.t_start_all(p0), p0 + m
    nchunks = -(-(tend - t0) // chunk)
    nse = max(ns, 1)
    cps = -(-nchunks // nse)
    out = []
    for s in range(nse):
        a0 = t0 + s * cps * chunk
        out.append((a0, min(a0 + cps * chunk, tend)) if a0 < tend else None)
    return out


def ref_all(b, pool, bt, q, ns, chunk):
    nse = max(ns, 1)
    O = np.zeros((nse, b.M, NQ, HD))
    ml = np.zeros((nse, b.M, NQ, 2))
    ml[..., 0] = -np.inf
    for tile in b.tiles:
        t0, p0, slot, m = tile
        qpos = p0 + np.arange(m)
        for s, rg in enumerate(split_ranges(b, tile, ns, chunk)):
            if rg is None:
                continue
            keys = np.arange(*rg)
            pages = bt[slot, keys >> 4].astype(np.int64)
            rows = keys & 15
            for kvh in range(NKV):
                kc = kt.E4M3[pool["kc"][pages, rows, kvh]]
                vc = kt.E4M3[pool["vc"][pages, rows, kvh]]
                ks = pool["ks"][pages, kvh, rows].astype(np.float64)
                vs = pool["vs"][pages, kvh, rows].astype(np.float64)
                if MATH == "bf16kv":
                    kc = kt.bf16_round((kc * ks[:, None]).astype(F32))
                    vc = kt.bf16_round((vc * vs[:, None]).astype(F32))
                    ks, vs = np.ones_like(ks), np.ones_like(vs)
                qq = q[t0 : t0 + m, kvh * 8 : (kvh + 1) * 8].transpose(1, 0, 2)
                o_, m_, l_ = split_ref(qq, keys, kc, ks, vc, vs, qpos, b.window, chunk)
                O[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8] = o_.transpose(1, 0, 2)
                ml[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8, 0] = m_.T
                ml[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8, 1] = l_.T
    return O, ml, kt.merge_ref(O, ml)


def pf_args(O, ml, q, kp, vp, ks, vs, bt, tiles, n_pages, mpr, window, M, ns, wmap=None):
    return [
        (0, "ptr", O),
        (8, "ptr", ml) if ml else (8, "null", 0),
        (16, "ptr", q),
        (24, "ptr", kp),
        (32, "ptr", vp),
        (40, "ptr", ks),
        (48, "ptr", vs),
        (56, "ptr", bt),
        (64, "ptr", tiles),
        (72, "u32", n_pages),
        (76, "u32", mpr),
        (80, "u32", window),
        (84, "u32", M),
        (88, "u32", ns),
        (96, "ptr", wmap) if wmap else (96, "null", 0),
        (104, "null", 0),
    ]


def window_bt(b):
    bt = b.bt.copy()
    if not b.window:
        return bt
    for r in range(len(b.reqs)):
        first = min(t[1] for t in b.tiles if t[2] == r)
        lo_pg = b.t_start_all(first) >> 4
        live = bt[r] != 0xFFFFFFFF
        idx = np.arange(b.mpr)
        bt[r, live & (idx < lo_pg)] = b.poison
    return bt


def pool_buf(sp, name, arr, ib):
    """Pool plane whose page 0 of the test is page `ib` of the pool (--idbase): the data sits 4 GiB into a sparse file, so a kernel
    that mishandles large page offsets reads zeros instead of faulting. Returns the pool's base pointer."""
    if not ib:
        sp.buf(name, arr)
        return name
    guard, page_b = 1 << 32, arr[0].nbytes
    p = sp.dir / f"{name}.in"
    with open(p, "wb") as f:
        f.truncate(guard)
        f.seek(guard)
        np.ascontiguousarray(arr).tofile(f)
    sp.buf(name, path=p, nbytes=guard + arr.nbytes)
    return (name, guard - ib * page_b)


def check_case(a, rng, name, reqs, window, ns_big=4):
    bq, tn, nw = cfg_of(a.kernel)
    b = PfBatch(reqs, rng, window, bq)
    pool = kt.make_pool(b, rng)
    bt = window_bt(b)
    q = kt.make_q(b.M, rng)
    nt, M = len(b.tiles), b.M
    tag = f"pf_{name}_w{window}"
    print(
        f"== {tag}: M={M}, {len(reqs)} requests, {nt} tiles, ctx {min(c for c, _ in reqs)}..{max(c + n for c, n in reqs)}"
    )
    sp = kt.Spec(a.work, tag)
    kvp = bf16kv_pools(pool) if MATH == "bf16kv" else pool
    dq = MATH == "bf16kv" and a.dq
    bt_att = "bt"
    ib = a.idbase  # page ids start here (0: small pool)
    bt_dev = np.where(bt == 0xFFFFFFFF, bt, bt + np.uint32(ib)).astype(np.uint32)
    if dq:
        # engine path: FP8 pool -> k_cb_kv_dequant_bf16_ergo -> scratch pages + bt2 -> the bf16kv kernel
        npg = [-(-(c + n) // PAGE) for c, n in reqs]
        base = np.concatenate([[0], np.cumsum(npg)[:-1]]).astype(np.int64)
        tot = int(sum(npg))
        lst = np.array([[r, npg[r], base[r], 0] for r in range(len(reqs))], np.uint32)
        for k_, v_ in (("q", q), ("bt", bt_dev), ("tiles", b.tiles_arr), ("dql", lst)):
            sp.buf(k_, v_)
        Pkc, Pvc, Pks, Pvs = (
            pool_buf(sp, n_, pool[k_], ib) for n_, k_ in (("kp8", "kc"), ("vp8", "vc"), ("ks", "ks"), ("vs", "vs"))
        )
        sp.buf("kp", nbytes=tot * PAGE * NKV * HD * 2, fill=0xFF)
        sp.buf("vp", nbytes=tot * PAGE * NKV * HD * 2, fill=0xFF)
        sp.buf("bt2", np.full_like(bt, 0xFFFFFFFF))
        sp.dispatch(
            a,
            "k_cb_kv_dequant_bf16_ergo",
            256,
            tot,
            0,
            80,
            [
                (0, "ptr", "bt"),
                (8, "ptr", "dql"),
                (16, "ptr", Pkc),
                (24, "ptr", Pvc),
                (32, "ptr", Pks),
                (40, "ptr", Pvs),
                (48, "ptr", "kp"),
                (56, "ptr", "vp"),
                (64, "ptr", "bt2"),
                (72, "u32", len(reqs)),
                (76, "u32", b.mpr),
            ],
        )
        sp.dump("kp", np.uint16, (tot, PAGE, NKV, HD))
        sp.dump("vp", np.uint16, (tot, PAGE, NKV, HD))
        sp.dump("bt2", np.uint32, bt.shape)
        bt_att = "bt2"
        Pkp, Pvp = "kp", "vp"
    else:
        for k_, v_ in (("q", q), ("bt", bt_dev), ("tiles", b.tiles_arr)):
            sp.buf(k_, v_)
        Pkp, Pvp, Pks, Pvs = (
            pool_buf(sp, n_, v_, ib)
            for n_, v_ in (("kp", kvp["kc"]), ("vp", kvp["vc"]), ("ks", pool["ks"]), ("vs", pool["vs"]))
        )
    sp.buf("out0", nbytes=M * NQ * HD * 2, u16=0x7FC0)
    sp.buf("O1", nbytes=M * NQ * HD * 4, fill=0xFF)
    sp.buf("ml1", nbytes=M * NQ * 8, fill=0xFF)
    sp.buf("ON", nbytes=ns_big * M * NQ * HD * 4, fill=0xFF)
    sp.buf("mlN", nbytes=ns_big * M * NQ * 8, fill=0xFF)
    sp.buf("outN", nbytes=M * NQ * HD * 2, u16=0x7FC0)
    lds = lds_of(a, a.kernel)
    for ns, Ob, mlb in ((1, "O1", "ml1"), (0, "out0", None), (ns_big, "ON", "mlN")):
        sp.dispatch(
            a,
            a.kernel,
            32 * nw,
            nt * NKV * max(ns, 1),
            lds,
            112,
            pf_args(Ob, mlb, "q", Pkp, Pvp, Pks, Pvs, bt_att, "tiles", b.n_pool, b.mpr, window, M, ns),
        )
    sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("outN", "ON", "mlN", M * NQ, ns_big))
    # work map: a split count per tile (some above the tile's 128-key chunk count), entries in random order; merge by row table
    ns_t = rng.integers(1, 8, nt)
    ents = np.array(
        [kvh | t << 1 | s << 11 | int(ns_t[t]) << 21 for t in range(nt) for s in range(ns_t[t]) for kvh in range(NKV)],
        np.uint32,
    )
    rng.shuffle(ents)
    ns_row = np.concatenate([np.full(t[3], ns_t[i]) for i, t in enumerate(b.tiles)]).astype(np.uint32)
    nsm = int(ns_t.max())
    sp.buf("map", ents)
    sp.buf("tab", ns_row)
    sp.buf("OW", nbytes=nsm * M * NQ * HD * 4, fill=0xFF)
    sp.buf("mlW", nbytes=nsm * M * NQ * 8, fill=0xFF)
    sp.buf("outW", nbytes=M * NQ * HD * 2, u16=0x7FC0)
    sp.dispatch(
        a,
        a.kernel,
        32 * nw,
        len(ents),
        lds,
        112,
        pf_args("OW", "mlW", "q", Pkp, Pvp, Pks, Pvs, bt_att, "tiles", b.n_pool, b.mpr, window, M, nsm, "map"),
    )
    sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("outW", "OW", "mlW", M * NQ, nsm, "tab"))
    sp.dump("outW", np.uint16, (M, NQ, HD))
    sp.dump("O1", np.float32, (1, M, NQ, HD))
    sp.dump("ml1", np.float32, (1, M, NQ, 2))
    sp.dump("out0", np.uint16, (M, NQ, HD))
    sp.dump("ON", np.float32, (ns_big, M, NQ, HD))
    sp.dump("mlN", np.float32, (ns_big, M, NQ, 2))
    sp.dump("outN", np.uint16, (M, NQ, HD))
    out = sp.run(a)
    rO1, rml1, rout = ref_all(b, pool, bt, q, 1, tn)
    rON, rmlN, routN = ref_all(b, pool, bt, q, ns_big, tn)
    r64 = kt.attn_ref_f64(b, pool, q)
    routW = np.zeros_like(rout)
    for n_ in sorted(set(ns_t.tolist())):
        sel = ns_row == n_
        routW[sel] = ref_all(b, pool, bt, q, n_, tn)[2][sel]
    print(f"  quantized reference vs float64 rel_L2 {np.linalg.norm(rout - r64) / np.linalg.norm(r64):.4g}")
    if out is None:
        return True
    dq_ok = True
    if dq:
        exp_bt2 = np.full_like(bt, 0xFFFFFFFF)
        bad = 0
        for r in range(len(reqs)):
            for p_ in range(npg[r]):
                j = base[r] + p_
                exp_bt2[r, p_] = j
                if bt[r, p_] == b.poison:
                    continue  # NaN-poisoned out-of-window page (NaN payloads differ)
                bad += int((out["kp"][j] != kvp["kc"][bt[r, p_]]).sum() + (out["vp"][j] != kvp["vc"][bt[r, p_]]).sum())
        bt_bad = int((out["bt2"] != exp_bt2).sum())
        dq_ok = bad == 0 and bt_bad == 0
        print(f"  {'PASS' if dq_ok else 'FAIL'} dequant: {tot} pages, {bad} bf16 mismatches, {bt_bad} bt2 mismatches")

    def rl2(g, r, sel=None):
        g, r = np.asarray(g, np.float64), np.asarray(r, np.float64)
        if sel is not None:
            g, r = g[sel], r[sel]
        return float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-30))

    live1, liveN = rml1[..., 1] > 0, rmlN[..., 1] > 0
    stats = dict(  # noqa: C408
        O1=rl2(out["O1"], rO1, live1),
        l1=rl2(out["ml1"][..., 1], rml1[..., 1]),
        m1=float(
            (
                np.abs(np.where(live1, out["ml1"][..., 0] - rml1[..., 0], 0))
                / (1e-3 + 1e-4 * np.abs(np.where(live1, rml1[..., 0], 0)))
            ).max()
        ),
        fused=rl2(kt.bf16_decode(out["out0"]), rout),
        ON=rl2(out["ON"], rON, liveN),
        merged=rl2(kt.bf16_decode(out["outN"]), routN),
        map=rl2(kt.bf16_decode(out["outW"]), routW),
    )
    print("  rel_L2 vs quantized reference: " + ", ".join(f"{k} {v:.3g}" for k, v in stats.items()))
    # Gate: the same computation up to FP8 rounding flips (hardware rcp / exp2 vs exact numpy): every output
    # within 1e-2 rel_L2 of the kernel-math reference (bf16 output rounding alone is ~2e-3), and every m within
    # kernel_tests' m tolerance (|dm| <= 1e-3 + 1e-4 |m|; m1 is the worst ratio to it).
    gate_ok = all(v < 1e-2 for k, v in stats.items() if k != "m1") and stats["m1"] <= 1.0 and dq_ok
    print(f"  {'PASS' if gate_ok else 'FAIL'} {tag} rel_L2 gate (1e-2; m1 = worst |dm| / (1e-3 + 1e-4 |m|) <= 1)")
    if not a.strict:
        r64v = kt.report(f"{tag} fused O vs float64", kt.bf16_decode(out["out0"]), r64, gate=0.15)
        return gate_ok and r64v
    ok = kt.check_partials(f"{tag} n_splits=1", out["O1"], out["ml1"], rO1, rml1)
    rms = np.sqrt(np.mean(rout**2))
    tol = kt.ATT_TOL["out_rel"]
    ok &= kt.check(
        f"{tag} n_splits=0 fused BF16 O",
        kt.bf16_decode(out["out0"]),
        rout,
        tol * rms,
        tol,
        allow=max(4, rout.size // 20000),
    )
    ok &= kt.check_partials(f"{tag} n_splits={ns_big} partials", out["ON"], out["mlN"], rON, rmlN)
    ok &= kt.check(
        f"{tag} n_splits={ns_big} + merge BF16 O",
        kt.bf16_decode(out["outN"]),
        routN,
        tol * rms,
        tol,
        allow=max(4, rout.size // 20000),
    )
    ok &= kt.report(f"{tag} fused O vs float64", kt.bf16_decode(out["out0"]), r64, gate=0.15)
    return ok


def cmd_check(a):
    rng = np.random.default_rng(a.seed)
    cases = [
        ("unit", [(100, 16)], 0),
        ("unit_short", [(37, 5)], 0),
        ("chunk_on_prefix", [(2000, 40)], 0),
        ("chunk_on_prefix", [(2000, 40)], 512),
        ("fresh_prompt", [(0, 200)], 0),
        ("fresh_prompt", [(0, 200)], 512),
        ("multi", [(1500, 37), (300, 16), (2500, 3), (0, 21)], 0),
        ("multi", [(1500, 37), (300, 16), (2500, 3), (0, 21)], 512),
    ]
    ok = True
    for name, reqs, w in cases:
        ok &= check_case(a, rng, name, reqs, w)
    print("ALL PASS" if ok else "FAILURES")
    return ok


def engine_splits(n_tiles8, max_seq_pos, M, decode_only=False):
    """ergo_batch.asm A4 split heuristic (global layer)."""
    eff = max_seq_pos + 8
    if eff < 256:
        return 1
    base = n_tiles8 * 2
    max_useful = -(-eff // 128)
    cap, tgt = 4, 256
    if eff >= 8192:
        tgt, cap = 1024, 64
        if decode_only:
            tgt = 4096
    ns = min(-(-tgt // base), cap, max_useful, 12288 // M)
    p = 1
    while p * 2 <= ns:
        p *= 2
    return p


def time_case(a, rng, ctx, chunk, decodes, sweep):
    bq, tn, nw = cfg_of(a.kernel)  # noqa: RUF059
    reqs = [(ctx, chunk)] + [(int(c), 1) for c in rng.integers(int(a.dec_ctx * 0.5), int(a.dec_ctx * 1.5), decodes)]
    b = PfBatch(reqs, rng, a.ver_window, bq, spare=1.02)
    M = b.M
    tag = f"time_ctx{ctx}_c{chunk}_d{decodes}_w{a.ver_window}"
    sp = kt.Spec(a.work, tag)
    page_b = PAGE * NKV * HD
    if MATH == "bf16kv":
        sp.buf("kp", nbytes=2 * b.n_pool * page_b, u16=0x3C24)  # bf16 0.01
        sp.buf("vp", nbytes=2 * b.n_pool * page_b, u16=0x3BA4)  # bf16 0.005
    else:
        sp.buf("kp", nbytes=b.n_pool * page_b, fill=0x38383838)  # e4m3 1.0
        sp.buf("vp", nbytes=b.n_pool * page_b, fill=0x30303030)  # e4m3 0.5
    sp.buf("ks", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)  # 0.01
    sp.buf("vs", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)
    sp.buf("q", (rng.standard_normal((M, NQ, HD)) * 3).astype(F32))
    sp.buf("bt", b.bt)
    # prefill-only tile lists (the chunk request) and the full mixed list (tiles8_all)
    pf_tiles = b.tiles_arr[b.tiles_arr[:, 2] == 0]
    pf_tiles8 = b.tiles8_arr[b.tiles8_arr[:, 2] == 0]
    sp.buf("tiles_new", pf_tiles)
    sp.buf("tiles8_pf", pf_tiles8)
    sp.buf("tiles8_all", b.tiles8_arr)
    ns_max = 64
    sp.buf("O", nbytes=ns_max * M * NQ * HD * 4, fill=0)
    sp.buf("ml", nbytes=ns_max * M * NQ * 8, fill=0)
    sp.buf("out", nbytes=M * NQ * HD * 2, fill=0)
    maxpos = ctx + chunk
    print(f"== {tag}: chunk {chunk} on {ctx} + {decodes} decodes (~{a.dec_ctx}), M={M}, pool {b.n_pool} pages")

    def old(tiles_name, tiles_arr, label):
        nt = len(tiles_arr)
        Mtot = M
        ns = engine_splits(nt, maxpos if label != "dec" else a.dec_ctx, Mtot)
        args = kt.attn_args(
            "O" if ns > 1 else "out",
            "q",
            "kp",
            "vp",
            "ml" if ns > 1 else None,
            b.mpr,
            nt,
            0,
            Mtot,
            ns if ns > 1 else 0,
            "bt",
            tiles_name,
            "ks",
            "vs",
        )
        sp.lines.append(f"# OLD {label}: {nt} tiles, n_splits {ns}")
        sp.dispatch(a, "k_cb_gqa_pairv_fp8_ergo", 128, nt * max(ns, 1) * NKV, 18432, 112, args)
        if ns > 1:
            sp.dispatch(a, kt.MRG_K, 32, Mtot * NQ, 0, 48, kt.merge_args("out", "O", "ml", Mtot * NQ, ns))
        return ns

    labels = []
    ns = old("tiles8_pf", pf_tiles8, "pf")
    labels.append(f"old pairv, chunk only ({len(pf_tiles8)} tiles x {ns} splits)")
    if ns > 1:
        labels.append("  merge")
    if decodes:
        ns2 = old("tiles8_all", b.tiles8_arr, "mixed")
        labels.append(
            f"old pairv, chunk + {decodes} decodes ({len(b.tiles8_arr)} tiles x {ns2} splits) [engine dispatch]"
        )
        if ns2 > 1:
            labels.append("  merge")
    if MATH == "bf16kv" and a.dq:
        npg = -(-(ctx + chunk) // PAGE)
        sp.buf("kp8", nbytes=b.n_pool * page_b, fill=0x38383838)
        sp.buf("vp8", nbytes=b.n_pool * page_b, fill=0x30303030)
        sp.buf("dql", np.array([[0, npg, 0, 0]], np.uint32))
        sp.buf("bt2", np.full_like(b.bt, 0xFFFFFFFF))
        sp.dispatch(
            a,
            "k_cb_kv_dequant_bf16_ergo",
            256,
            npg,
            0,
            80,
            [
                (0, "ptr", "bt"),
                (8, "ptr", "dql"),
                (16, "ptr", "kp8"),
                (24, "ptr", "vp8"),
                (32, "ptr", "ks"),
                (40, "ptr", "vs"),
                (48, "ptr", "kp"),
                (56, "ptr", "vp"),
                (64, "ptr", "bt2"),
                (72, "u32", 1),
                (76, "u32", b.mpr),
            ],
        )
        labels.append(f"dequant {npg} pages ({npg * PAGE * NKV * HD * 6 / 1e6:.0f} MB moved)")
    lds = lds_of(a, a.kernel)
    nt = len(pf_tiles)
    for ns in sweep:
        sp.dispatch(
            a,
            a.kernel,
            32 * nw,
            nt * NKV * max(ns, 1),
            lds,
            112,
            pf_args(
                "O" if ns else "out",
                "ml" if ns else None,
                "q",
                "kp",
                "vp",
                "ks",
                "vs",
                "bt",
                "tiles_new",
                b.n_pool,
                b.mpr,
                a.ver_window,
                M,
                ns,
            ),
        )
        labels.append(f"NEW {a.kernel}, chunk only ({nt} tiles x {max(ns, 1)} splits = {nt * NKV * max(ns, 1)} WGs)")
        if ns > 1:
            sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("out", "O", "ml", M * NQ, ns))
            labels.append("  merge")
    # FLOP count and mean keys a tile for the chunk
    keys = sum(min(p0 + m, maxpos) for _, p0, _, m in pf_tiles.tolist()) / len(pf_tiles)
    flops = 4 * chunk * NQ * HD * (ctx + chunk / 2)
    print(
        f"  chunk attention: {flops / 1e12:.3f} TFLOP (QK + PV) -> {flops / 8e15 * 1e6:.0f} us at 8 PF FP8, {flops / 3e15 * 1e6:.0f} us at 3 PF BF16; "
        f"scores {chunk * NQ * (ctx + chunk / 2) / 1e9:.2f} G; mean keys a tile {keys:.0f}"
    )
    print("  dispatch order:", *[f"\n    [{i}] {l}" for i, l in enumerate(labels)])
    sp.run(a)


def time_decode(a, rng, n_req, ctx, sweep):
    """Decode-only step: n_req one-row requests at ~ctx (0.5-1.5x): decodev (engine split rule) vs the new kernel."""
    bq, tn, nw = cfg_of(a.kernel)  # noqa: RUF059
    reqs = [(int(c), 1) for c in rng.integers(int(ctx * 0.5), int(ctx * 1.5), n_req)]
    b = PfBatch(reqs, rng, 0, bq, spare=1.02)
    M = b.M
    sp = kt.Spec(a.work, f"dec_r{n_req}_ctx{ctx}")
    page_b = PAGE * NKV * HD
    sp.buf("kp", nbytes=b.n_pool * page_b, fill=0x38383838)
    sp.buf("vp", nbytes=b.n_pool * page_b, fill=0x30303030)
    sp.buf("ks", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)
    sp.buf("vs", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)
    sp.buf("q", (rng.standard_normal((M, NQ, HD)) * 3).astype(F32))
    sp.buf("bt", b.bt)
    sp.buf("tiles", b.tiles8_arr)
    sp.buf("O", nbytes=64 * M * NQ * HD * 4, fill=0)
    sp.buf("ml", nbytes=64 * M * NQ * 8, fill=0)
    sp.buf("out", nbytes=M * NQ * HD * 2, fill=0)
    kv_bytes = sum(c + 1 for c, _ in reqs) * NKV * (2 * HD + 8)
    print(
        f"== decode: {n_req} requests, ctx {min(c for c, _ in reqs)}..{max(c for c, _ in reqs)}, KV {kv_bytes / 1e9:.2f} GB "
        f"-> {kv_bytes / 16.5e12 * 1e6:.0f} us at 16.5 TB/s"
    )
    nt = len(b.tiles8)
    ns = engine_splits(nt, max(c for c, _ in reqs) + 1, M, decode_only=True)
    labels = [f"old decodev ({nt} tiles x {ns} splits)"]
    sp.dispatch(
        a,
        "k_cb_gqa_decodev_fp8_ergo",
        32,
        nt * ns * NKV,
        4608,
        112,
        kt.attn_args("O", "q", "kp", "vp", "ml", b.mpr, nt, 0, M, ns, "bt", "tiles", "ks", "vs"),
    )
    labels.append("  merge")
    sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("out", "O", "ml", M * NQ, ns))
    lds = lds_of(a, a.kernel)
    for s_ in sweep:
        sp.dispatch(
            a,
            a.kernel,
            32 * nw,
            nt * NKV * s_,
            lds,
            112,
            pf_args("O", "ml", "q", "kp", "vp", "ks", "vs", "bt", "tiles", b.n_pool, b.mpr, 0, M, s_),
        )
        labels.append(f"NEW {a.kernel} ({nt} tiles x {s_} splits = {nt * NKV * s_} WGs)")
    print("  dispatch order:", *[f"\n    [{i}] {l}" for i, l in enumerate(labels)])
    sp.run(a)


def time_verify(a, rng, n_req, ctx, sweep, rows=7, window=0):
    """Spec-verify step: n_req requests of `rows` rows at ~ctx (0.5-1.5x): verify (global) / pairv vs the new kernel
    on the same <= 8-row tile list (the engine's CB_SM_ATTN_TILES)."""
    bq, tn, nw = cfg_of(a.kernel)  # noqa: RUF059
    assert bq == 8
    reqs = [(int(c), rows) for c in rng.integers(int(ctx * 0.5), int(ctx * 1.5), n_req)]
    b = PfBatch(reqs, rng, window, bq, spare=1.02)
    M = b.M
    sp = kt.Spec(a.work, f"ver_r{n_req}x{rows}_ctx{ctx}_w{window}")
    page_b = PAGE * NKV * HD
    sp.buf("kp", nbytes=b.n_pool * page_b, fill=0x38383838)
    sp.buf("vp", nbytes=b.n_pool * page_b, fill=0x30303030)
    sp.buf("ks", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)
    sp.buf("vs", nbytes=b.n_pool * NKV * 16 * 4, fill=0x3C23D70A)
    sp.buf("q", (rng.standard_normal((M, NQ, HD)) * 3).astype(F32))
    sp.buf("bt", b.bt)
    sp.buf("tiles", b.tiles8_arr)
    sp.buf("O", nbytes=64 * M * NQ * HD * 4, fill=0)
    sp.buf("ml", nbytes=64 * M * NQ * 8, fill=0)
    sp.buf("out", nbytes=M * NQ * HD * 2, fill=0)
    keys = [min(c + rows, window) if window else c + rows for c, _ in reqs]
    kv_bytes = sum(keys) * NKV * (2 * HD + 8)
    print(
        f"== verify: {n_req} x {rows} rows, ctx {min(c for c, _ in reqs)}..{max(c for c, _ in reqs)}, window {window}, "
        f"KV {kv_bytes / 1e9:.3f} GB -> {kv_bytes / 16.5e12 * 1e6:.0f} us at 16.5 TB/s"
    )
    nt = len(b.tiles8)
    eff = max(c for c, _ in reqs) + rows
    ns = engine_splits(nt, eff, M) if not window else 1
    # engine: verify tiles size the splits with target 1024 WGs (pairv / verify)
    if not window and eff + 8 >= 8192:
        ns = 1
        while ns * 2 <= min(-(-1024 // (nt * 2)), 64, -(-(eff + 8) // 128), 12288 // M):
            ns *= 2
    labels = []
    for kname, blk, lds in (("k_cb_gqa_verify_fp8_ergo", 32, 56832), ("k_cb_gqa_pairv_fp8_ergo", 128, 18432)):
        if window and "verify" in kname:
            continue
        sp.dispatch(
            a,
            kname,
            blk,
            nt * ns * NKV,
            lds,
            112,
            kt.attn_args(
                "O" if ns > 1 else "out",
                "q",
                "kp",
                "vp",
                "ml" if ns > 1 else None,
                b.mpr,
                nt,
                window,
                M,
                ns if ns > 1 else 0,
                "bt",
                "tiles",
                "ks",
                "vs",
            ),
        )
        labels.append(f"old {kname} ({nt} tiles x {ns} splits)")
        if ns > 1:
            sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("out", "O", "ml", M * NQ, ns))
            labels.append("  merge")
    lds = lds_of(a, a.kernel)
    for s_ in sweep:
        sp.dispatch(
            a,
            a.kernel,
            32 * nw,
            nt * NKV * max(s_, 1),
            lds,
            112,
            pf_args(
                "O" if s_ else "out",
                "ml" if s_ else None,
                "q",
                "kp",
                "vp",
                "ks",
                "vs",
                "bt",
                "tiles",
                b.n_pool,
                b.mpr,
                window,
                M,
                s_,
            ),
        )
        labels.append(f"NEW {a.kernel} ({nt} tiles x {max(s_, 1)} splits = {nt * NKV * max(s_, 1)} WGs)")
        if s_ > 1:
            sp.dispatch(a, kt.MRG_K, 32, M * NQ, 0, 48, kt.merge_args("out", "O", "ml", M * NQ, s_))
            labels.append("  merge")
    print("  dispatch order:", *[f"\n    [{i}] {l}" for i, l in enumerate(labels)])
    sp.run(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["check", "time", "time-decode", "time-verify"])
    ap.add_argument("--reqs", type=int, default=39)
    ap.add_argument("--kernel", default=DEF_TAG)
    ap.add_argument("--build", default=str(kt.SERVE / "build"))
    ap.add_argument("--krun", default=str(kt.ERGO / "tep4" / "build" / "krun"))
    ap.add_argument("--keep")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--time-warmup", type=int, default=3)
    ap.add_argument("--time-iters", type=int, default=20)
    ap.add_argument("--ctx", default="70000,100000,140000")
    ap.add_argument("--chunk", type=int, default=986)
    ap.add_argument("--decodes", type=int, default=0)
    ap.add_argument(
        "--idbase", type=int, default=0, help="check: first page id of the test's pages (ids of a large pool)"
    )
    ap.add_argument("--dq", action="store_true", help="bf16kv: FP8 pool through k_cb_kv_dequant_bf16_ergo first")
    ap.add_argument("--ver-rows", type=int, default=7)
    ap.add_argument("--ver-window", type=int, default=0)
    ap.add_argument("--dec-ctx", type=int, default=70000)
    ap.add_argument("--splits", default="1,2,4,8,16")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strict", action="store_true", help="also the element-wise kernel_tests tolerances")
    ap.add_argument(
        "--math",
        choices=["fp8", "bf16", "bf16kv"],
        default=None,
        help="reference math (default: bf16kv for tags containing 'bf16kv', bf16 for 'bf16', else fp8)",
    )
    a = ap.parse_args()
    global MATH
    MATH = a.math or ("bf16kv" if "bf16kv" in a.kernel else "bf16" if "bf16" in a.kernel else "fp8")
    print(f"reference math: {MATH}")
    a.mock = False
    a.time = a.cmd in ("time", "time-decode", "time-verify")
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="attn_pf_"))
    work.mkdir(parents=True, exist_ok=True)
    a.work = work
    print(f"work dir {work}")
    if a.cmd == "check":
        ok = cmd_check(a)
        sys.exit(0 if ok else 1)
    rng = np.random.default_rng(a.seed)
    sweep = [int(x) for x in a.splits.split(",")]
    if a.cmd == "time-verify":
        for ctx in map(int, a.ctx.split(",")):
            time_verify(a, rng, a.reqs, ctx, sweep, a.ver_rows, a.ver_window)
        return
    if a.cmd == "time-decode":
        for ctx in map(int, a.ctx.split(",")):
            time_decode(a, rng, a.reqs, ctx, sweep)
        return
    for ctx in map(int, a.ctx.split(",")):
        time_case(a, rng, ctx, a.chunk, a.decodes, sweep)


if __name__ == "__main__":
    main()
