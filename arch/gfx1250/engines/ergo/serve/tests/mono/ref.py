# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""numpy reference of the phases P1..P14 of one monokernel layer (DESIGN.md sections 6 and 8, V0.md). CPU only.

Every function takes and returns LOGICAL arrays (no padding, no box layout; spec.py packs them). BF16, E4M3 and E8M0
values are kept as their codes (uint16 / uint8), F32 as float32. Sums whose order the design fixes are done in F32 in that
order; the inside of a matrix product (WMMA) is taken in float64 and rounded to F32 once a partial, so compare with a
tolerance, not bit for bit.

  M rows of this GPU's step, g = rank, 16 "slices" h of 512 hidden columns, pick q = index in a row's top-8."""

import numpy as np

F32 = np.float32
H, NQ, NKV, HD, ATT = 8192, 16, 2, 128, 2048
INTER, NEXP, TOPK, NSL, PAGE, WIN = 4096, 64, 8, 16, 16, 512
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def _e4m3():
    v = np.zeros(256)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        x = m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        v[c] = np.nan if (e == 15 and m == 7) else (-x if s else x)
    return v


E4M3 = _e4m3()


# ---------------------------------------------------------------- number formats
def bf(x):
    """f32 / f64 -> BF16 codes, round to nearest even"""
    u = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf(h):
    return (np.asarray(h, np.uint16).astype(np.uint32) << 16).view(F32)


def e4m3_encode(x):
    """-> OCP e4m3fn codes, round to nearest even, saturating at 448"""
    x = np.asarray(x, np.float64)
    a = np.minimum(np.abs(x), 448.0)
    ex = np.floor(np.log2(np.maximum(a, 2.0**-6))).clip(-6, 8)
    ulp = 2.0 ** (ex - 3)
    q = np.minimum(np.round(a / ulp) * ulp, 448.0)
    code = np.searchsorted(E4M3[:127], q).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def mx_scale(amax):
    """E8M0 code of ceil_pow2(amax / 448), >= 1 (the engine's literal 0x3B124925 = 1/448)"""
    u = (np.asarray(amax, F32) * np.array([0x3B124925], np.uint32).view(F32)[0]).astype(F32).view(np.uint32)
    e = (u >> 23) & 255
    e = np.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
    return np.maximum(e, 1).astype(np.uint8)


def mxfp8(v):
    """f32 [..., 32 n] -> (codes [..., 32 n], scales [..., n])"""
    v = np.asarray(v, F32)
    g = v.reshape(v.shape[:-1] + (-1, 32))
    e = mx_scale(np.abs(g).max(-1))
    q = e4m3_encode(g.astype(np.float64) * np.exp2(127.0 - e)[..., None])
    return q.reshape(v.shape), e


def mxfp8_dq(q, e):
    g = E4M3[q].reshape(q.shape[:-1] + (-1, 32)) * np.exp2(e.astype(np.float64) - 127)[..., None]
    return g.reshape(q.shape)


def fp8_row(v):
    """per-row FP8 of the KV cache: scale = amax / 440 (1 if 0), codes = e4m3(v * 440 / amax)"""
    v = np.asarray(v, F32)
    amax = np.abs(v).max(-1)
    z = amax == 0
    inv440 = np.array([0x3B14F209], np.uint32).view(F32)[0]
    with np.errstate(divide="ignore"):
        scale = np.where(z, F32(1), amax * inv440).astype(F32)
        inv = np.where(z, F32(1), F32(440) * (F32(1) / amax).astype(F32)).astype(F32)
    return e4m3_encode((v * inv[..., None]).astype(F32)), scale


def mm(a, b):
    """matrix product a @ b.T, computed in float32 pieces of 64 K summed in float64 (error far below BF16; 4 x faster than float64)"""
    a, b = np.asarray(a, F32), np.asarray(b, F32)
    if a.shape[1] <= 512:
        return (a @ b.T).astype(np.float64)
    return sum((a[:, i : i + 512] @ b[:, i : i + 512].T).astype(np.float64) for i in range(0, a.shape[1], 512))


def fsum(parts):
    """F32 sum of parts[0], parts[1], .. in that order"""
    acc = np.asarray(parts[0], F32).copy()
    for p in parts[1:]:
        acc = (acc + np.asarray(p, F32)).astype(F32)
    return acc


def rsq(s, n):
    """rsqrt(s / n + 1e-12) in F32"""
    return (F32(1) / np.sqrt((np.asarray(s, F32) * F32(1.0 / n) + F32(1e-12)).astype(F32))).astype(F32)


def sumsq(x):
    return (np.asarray(x, np.float64) ** 2).sum(-1).astype(F32)


# ---------------------------------------------------------------- P1 .. P2
def p1_qkv(x_bf16, wqkv):
    """x [M, 8192] codes, wqkv [2560, 8192] codes -> QPP [piece 20][M][h 16][128] f32: outputs 128p.., input slice h"""
    x, w = unbf(x_bf16), unbf(wqkv)
    M = len(x)
    out = np.zeros((20, M, NSL, HD), F32)
    for h in range(NSL):
        out[:, :, h] = (
            mm(x[:, 512 * h : 512 * h + 512], w[:, 512 * h : 512 * h + 512]).reshape(M, 20, HD).transpose(1, 0, 2)
        )
    return out


def rope(x, pos):
    """x [M, heads, 128] f32, pairs (2i, 2i+1), theta 1e6"""
    an = np.asarray(pos, np.float64)[:, None] * 1e6 ** (-2 * np.arange(64) / 128)
    c, s = np.cos(an).astype(F32)[:, None], np.sin(an).astype(F32)[:, None]
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = b * c + a * s
    return out


def p2_heads(qpp, pos, q_norm, k_norm, is_glob):
    """-> dict: QH [M, 16, 128] codes, KVN [M, 4 = K0 K1 V0 V1, 128] codes (what later steps read),
    K, V [M, 2, 128] as stored: BF16 codes (sliding) or E4M3 codes with Ks, Vs [M, 2] f32 (global)"""
    y = fsum([qpp[:, :, h] for h in range(NSL)]).transpose(1, 0, 2)  # [M, 20, 128]
    M = len(y)
    q = (y[:, :16] * rsq(sumsq(y[:, :16]), HD)[..., None]).astype(F32) * np.asarray(q_norm, F32)
    k = (y[:, 16:18] * rsq(sumsq(y[:, 16:18]), HD)[..., None]).astype(F32) * np.asarray(k_norm, F32)
    v = y[:, 18:20].copy()
    if not is_glob:
        q, k = rope(q.astype(F32), pos), rope(k.astype(F32), pos)
    o = dict(QH=bf(q * F32(1.0 / np.sqrt(128.0))))  # noqa: C408
    if is_glob:
        o["K"], o["Ks"] = fp8_row(k)
        o["V"], o["Vs"] = fp8_row(v)
        kk = bf(E4M3[o["K"]] * o["Ks"][..., None])
        vv = bf(E4M3[o["V"]] * o["Vs"][..., None])
    else:
        o["K"], o["V"] = bf(k), bf(v)
        kk, vv = o["K"], o["V"]
    o["KVN"] = np.concatenate([kk, vv], 1)
    assert o["KVN"].shape == (M, 4, HD)
    return o


# ---------------------------------------------------------------- P3 .. P4: unit plan and attention
def plan(reqs, is_glob):
    """reqs [(pos, nrows)] in slot order -> units, dicts {slot, rows, first, last, page0, pages, pos}. Section 8."""
    P = []
    for pos, _ in reqs:
        if is_glob:
            P.append((0, max(1, -(-pos // PAGE))))
        else:
            lo = max(0, pos - (WIN - 1)) // PAGE
            hi = max(lo + 1, -(-pos // PAGE))
            P.append((lo, min(hi - lo, 33)))
    W = 2
    while sum(-(-n // W) for _, n in P) > 256:
        W += 2
    units, first = [], 0
    for slot, ((pos, m), (p0, n)) in enumerate(zip(reqs, P)):
        nu = -(-n // W)
        for u in range(nu):
            units.append(
                dict(  # noqa: C408
                    slot=slot,
                    rows=m,
                    first=first,
                    last=int(u == nu - 1),
                    page0=p0 + u * W,
                    pages=min(W, n - u * W),
                    pos=pos,
                )
            )
        first += m
    return units


def p3_attn(qh, kvn, kv, units, reqs, is_glob):
    """qh [M, 16, 128] codes, kvn [M, 4, 128] codes, kv = per slot (K, V) [positions >= pos, 2, 128] f32 (only the
    positions below pos are used) -> OP [row in request 8][head 16][unit 256][128] codes, ML [8][16][256][2] f32 (m, l).
    Rows of OP / ML that the unit plan does not write stay 0xFFFF / 0xFFFFFFFF (empty)."""
    op = np.full((8, NQ, 256, HD), 0xFFFF, np.uint16)
    ml = np.full((8, NQ, 256, 2), 0xFFFFFFFF, np.uint32).view(F32)
    q = unbf(qh)
    for u, un in enumerate(units):
        pos, m, first, slot = un["pos"], un["rows"], un["first"], un["slot"]
        K, V = kv[slot]
        a, b = min(pos, un["page0"] * PAGE), min(pos, (un["page0"] + un["pages"]) * PAGE)
        keys = np.arange(a, b)
        k, v = K[a:b], V[a:b]
        if un["last"]:
            new = unbf(kvn[first : first + m])
            keys = np.concatenate([keys, pos + np.arange(m)])
            k, v = np.concatenate([k, new[:, 0:2]]), np.concatenate([v, new[:, 2:4]])
        rp = pos + np.arange(m)
        ok = keys[None, :] <= rp[:, None]
        if not is_glob:
            ok &= keys[None, :] > rp[:, None] - WIN
        for kvh in range(2):
            hd = slice(8 * kvh, 8 * kvh + 8)
            if not len(keys):
                ml[:m, hd, u] = [-np.inf, 0]
                op[:m, hd, u] = 0
                continue
            S = np.einsum("mhd,kd->mhk", q[first : first + m, hd], np.asarray(k[:, kvh], np.float64))
            S = np.where(ok[:, None, :], S, -np.inf)
            mx = S.max(-1)
            with np.errstate(invalid="ignore"):
                P = np.where(np.isfinite(S), np.exp(S - mx[..., None]), 0.0)
            l = P.sum(-1)
            O = np.einsum("mhk,kd->mhd", unbf(bf(P)), np.asarray(v[:, kvh], np.float64))
            op[:m, hd, u] = bf(O / np.where(l == 0, 1, l)[..., None])
            ml[:m, hd, u, 0] = mx
            ml[:m, hd, u, 1] = l
    return op, ml


def p4_merge(op, ml, units, M):
    """-> ATT [M, 2048] codes (head j at columns 128 j)"""
    att = np.zeros((M, NQ, HD), F32)
    for un_first in sorted({(u["first"], u["rows"]) for u in units}):
        first, m = un_first
        ids = [i for i, u in enumerate(units) if u["first"] == first]
        for r in range(m):
            for j in range(NQ):
                mu, l = ml[r, j, ids, 0].astype(np.float64), ml[r, j, ids, 1].astype(np.float64)
                w = np.where(l > 0, l * np.exp(np.where(l > 0, mu - mu[l > 0].max(), 0)), 0.0)
                O = np.where(l[:, None] > 0, unbf(op[r, j, ids]), 0.0)
                att[first + r, j] = (w[:, None] * O).sum(0) / w.sum()
    return bf(att.reshape(M, ATT))


# ---------------------------------------------------------------- P5, P10: GEMMs that write hidden states
def gemm32(src_bf16, w):
    """src [M, 2048] codes @ w[8192, 2048]^T -> [M, 8192] BF16 codes: 8 K parts of 256, F32 sum in order, one rounding"""
    x, w = unbf(src_bf16), unbf(w)
    y = fsum([mm(x[:, 256 * i : 256 * i + 256], w[:, 256 * i : 256 * i + 256]) for i in range(8)])
    return bf(y)


p5_oproj = gemm32
p10_shdn = gemm32


# ---------------------------------------------------------------- P6, P14: tails
def _tail(br, post_norm, bc, rc, x_hidden, next_norm):
    pb = (np.asarray(post_norm, F32) * np.asarray(bc, F32)).astype(F32)
    rr = (np.asarray(rc, F32) * np.asarray(x_hidden, F32)).astype(F32)
    q = (pb * br).astype(F32)
    inv = rsq(sumsq(br), H)
    y = (rr + inv[:, None] * q).astype(F32)
    inv2 = rsq(sumsq(y), H)
    return y, bf((y * inv2[:, None]).astype(F32) * np.asarray(next_norm, F32))


def p6_tail1(ar1, x_hidden, post_attn_norm, bc, rc, ffn_norm):
    """ar1: 4 sources of [M, 8192] codes -> x_hidden [M, 8192] f32, x' = XF codes [M, 8192], XF8 codes, XF8 scales [M, 256]"""
    br = fsum([unbf(p) for p in ar1])
    y, xf = _tail(br, post_attn_norm, bc, rc, x_hidden, ffn_norm)
    q, s = mxfp8(unbf(xf))
    return y, xf, q, s


def p14_tail2(ar2a, ar2b, x_hidden, shared_out_norm, post_ffn_norm, bc, rc, next_norm):
    """-> x_hidden f32 [M, 8192], x_bf16 codes [M, 8192]"""
    sh = fsum([unbf(p) for p in ar2a])
    sh = (sh * rsq(sumsq(sh), H)[:, None]).astype(F32) * np.asarray(shared_out_norm, F32)
    br = fsum([sh.astype(F32)] + [unbf(p) for p in ar2b])
    return _tail(br, post_ffn_norm, bc, rc, x_hidden, next_norm)


def tap(x_hidden):
    return bf(x_hidden)


# ---------------------------------------------------------------- P7 .. P9: router, routing, shared mid
def p7_router(xf, gate):
    """gate [256, 8192] codes -> LOGP [M][h 16][256 experts] f32 (box order [row][h][n][16], expert = 16 n + i)"""
    x, w = unbf(xf), unbf(gate)
    return np.stack(
        [mm(x[:, 512 * h : 512 * h + 512], w[:, 512 * h : 512 * h + 512]).astype(F32) for h in range(NSL)], 1
    )


def p7_shup(xf, shared_up):
    """shared_up [2048, 8192] codes -> SPP [M][n 16][h 16][128] f32: outputs 128 n.., input slice h"""
    x, w = unbf(xf), unbf(shared_up)
    out = np.stack(
        [mm(x[:, 512 * h : 512 * h + 512], w[:, 512 * h : 512 * h + 512]).astype(F32) for h in range(NSL)], 1
    )
    return out.reshape(len(x), NSL, 16, 128).transpose(0, 2, 1, 3)


def p8a_top8(logp, router_bias, ids=None):
    """-> weights [M, 8] f32, ids [M, 8] u32 (global expert 0..255), best first. ids: these picks instead of the best ones"""
    z = fsum([logp[:, h] for h in range(NSL)]).astype(np.float64)
    s = (1.0 / (1.0 + np.exp(-z))).astype(F32)
    sel = (s + np.asarray(router_bias, F32)).astype(F32)
    e = np.arange(256)
    tie = np.array([int(f"{i & 31:05b}"[::-1], 2) << 3 | i >> 5 for i in e])
    if ids is None:
        ids = np.stack([np.lexsort((tie, -row.astype(np.float64)))[:TOPK] for row in sel]).astype(np.uint32)
    w = np.take_along_axis(s, ids.astype(np.int64), 1)
    tot = fsum([w[:, k] for k in range(TOPK)])
    w = w * (np.array([0x403504F3], np.uint32).view(F32)[0] * (F32(1) / (tot + F32(1e-20))).astype(F32))[:, None]
    return w.astype(F32), ids


def p8_routes(ids, rank):
    """-> {local expert: [(row, pick q), ..]} with experts and rows ascending"""
    out = {}
    for r in range(len(ids)):
        for q in range(TOPK):
            if ids[r, q] >> 6 == rank:
                out.setdefault(int(ids[r, q]) & 63, []).append((r, q))
    return dict(sorted(out.items()))


def relu2(x):
    return (np.maximum(np.asarray(x, F32), 0) ** 2).astype(F32)


def p9_mid(spp):
    """-> MID [M, 2048] codes"""
    y = relu2(fsum([spp[:, :, h] for h in range(NSL)]))
    return bf(y.reshape(len(y), ATT))


# ---------------------------------------------------------------- P11 .. P13: experts
class Experts:
    """weights of the local experts of one GPU, made on demand: codes and scales in logical [N, K] form
    up: N 4096 x K 8192 (FP4 codes 0..15 a value), ups [4096, 256] e8m0; dn: N 8192 x K 4096, dns [8192, 128];
    out_norm [64, 8192] f32. seed makes them reproducible."""

    def __init__(self, seed=1, scale_lo=119, scale_hi=121):
        self.seed, self.lo, self.hi, self.c = seed, scale_lo, scale_hi, {}
        self.out_norm = (1 + 0.2 * np.random.default_rng(seed + 999).standard_normal((NEXP, H))).astype(F32)

    def get(self, e):
        if e not in self.c:
            g = np.random.default_rng([self.seed, e])

            def one(n, k):
                b = np.frombuffer(g.bytes(n * k // 2), np.uint8).reshape(n, k // 2)
                c = np.empty((n, k), np.uint8)
                c[:, 0::2], c[:, 1::2] = b & 15, b >> 4
                sc = np.frombuffer(g.bytes(n * k // 32), np.uint8).reshape(n, k // 32)
                return c, (self.lo + sc % (self.hi - self.lo)).astype(np.uint8)

            up, ups = one(INTER, H)
            dn, dns = one(H, INTER)
            self.c[e] = dict(up=up, ups=ups, dn=dn, dns=dns)  # noqa: C408
        return self.c[e]

    @staticmethod
    def dq(c, s):
        return FP4[c] * np.repeat(np.exp2(s.astype(np.float64) - 127), 32, 1)


def p11_up(xf8q, xf8s, routes, ex):
    """-> UPP {(row, q): [d 32][h 16][128] BF16 codes}: up outputs 128 d.., input slice h"""
    x = mxfp8_dq(xf8q, xf8s)
    out = {}
    for e, rr in routes.items():
        w = ex.get(e)
        rows = [r for r, _ in rr]
        for r, q in rr:
            out[(r, q)] = np.zeros((32, NSL, 128), np.uint16)
        for h in range(NSL):
            cols = slice(512 * h, 512 * h + 512)
            wh = Experts.dq(w["up"][:, cols], w["ups"][:, 16 * h : 16 * h + 16])
            y = bf(mm(x[rows][:, cols], wh))
            for i, (r, q) in enumerate(rr):
                out[(r, q)][:, h] = y[i].reshape(32, 128)
    return out


def p11r_reduce(upp):
    """-> INTER {(row, q): (codes [4096] e4m3, scales [128] e8m0, live [256] u32 words, 16 bits each)}"""
    out = {}
    for k, u in upp.items():
        h = relu2(fsum([unbf(u[:, i]) for i in range(NSL)]))  # [32, 128]
        q, s = mxfp8(h.reshape(INTER))
        nz = (q & 0x7F) != 0
        live = (nz.reshape(-1, 16) * (1 << np.arange(16))).sum(1).astype(np.uint32)
        out[k] = (q, s, live)
    return out


def p12_down(inter, routes, ex):
    """-> Y {(row, q): [256 stripes][32] f32}, SSQ {(row, q): [256] f32}: 8 K parts of 512, F32 sum in order"""
    out, ssq = {}, {}
    for e, rr in routes.items():
        w = ex.get(e)
        acc = None
        x = np.stack([mxfp8_dq(*inter[k][:2]) for k in rr])  # [n, 4096]
        parts = []
        for kp in range(8):
            cols = slice(512 * kp, 512 * kp + 512)
            parts.append(mm(x[:, cols], Experts.dq(w["dn"][:, cols], w["dns"][:, 16 * kp : 16 * kp + 16])).astype(F32))
        acc = fsum(parts)
        for i, k in enumerate(rr):
            out[k] = acc[i].reshape(256, 32)
            ssq[k] = sumsq(out[k])
    return out, ssq


def p13_fold(Y, ssq, routes, weights, ex, M):
    """weights [M, 8] f32 -> AR2b partial [M, 8192] codes (rows without a local expert: +0)"""
    acc = np.zeros((M, H), F32)
    ent = {}
    for e, rr in routes.items():
        for r, q in rr:
            ent[(r, q)] = e
    for r, q in sorted(ent):
        e = ent[(r, q)]
        s = fsum([ssq[(r, q)][c : c + 1] for c in range(256)])[0]
        f = (rsq(s, H) * F32(weights[r, q])).astype(F32)
        acc[r] += ((Y[(r, q)].reshape(H) * f).astype(F32) * ex.out_norm[e]).astype(F32)
    return bf(acc)


# ---------------------------------------------------------------- whole layer on 4 GPUs (chained)
def layer(x_bf16, x_hidden, pos, reqs, kv, W, ex, is_glob):
    """x_bf16 [M, 8192] codes and x_hidden f32 (the same on all GPUs), kv[g][slot] = (K, V) f32 of GPU g,
    W[g] = dict of the weights and norms of GPU g (names of spec.py), ex[g] = Experts. -> list of dicts a GPU with
    every intermediate value, keys as the box names."""
    M = len(x_bf16)
    G = range(4)
    o = [dict() for _ in G]  # noqa: C408
    for g in G:
        d, w = o[g], W[g]
        d["QPP"] = p1_qkv(x_bf16, w["wqkv"])
        d.update(p2_heads(d["QPP"], pos, w["q_norm"], w["k_norm"], is_glob))
        d["units"] = plan(reqs, is_glob)
        d["OP"], d["ML"] = p3_attn(d["QH"], d["KVN"], kv[g], d["units"], reqs, is_glob)
        d["ATT"] = p4_merge(d["OP"], d["ML"], d["units"], M)
        d["AR1"] = p5_oproj(d["ATT"], w["wo"])
    ar1 = [o[g]["AR1"] for g in G]
    for g in G:
        d, w = o[g], W[g]
        d["x_hidden1"], d["XF"], d["XF8q"], d["XF8s"] = p6_tail1(
            ar1, x_hidden, w["post_attn_norm"], w["attn_res_bc"], w["attn_res_rc"], w["ffn_norm"]
        )
        d["LOGP"] = p7_router(d["XF"], w["gate"])
        d["SPP"] = p7_shup(d["XF"], w["shared_up"])
        d["T8w"], d["T8e"] = p8a_top8(d["LOGP"], w["router_bias"])
        d["routes"] = p8_routes(d["T8e"], g)
        d["MID"] = p9_mid(d["SPP"])
        d["AR2a"] = p10_shdn(d["MID"], w["shared_dn"])
        d["UPP"] = p11_up(d["XF8q"], d["XF8s"], d["routes"], ex[g])
        d["INTER"] = p11r_reduce(d["UPP"])
        d["Y"], d["SSQ"] = p12_down(d["INTER"], d["routes"], ex[g])
        d["AR2b"] = p13_fold(d["Y"], d["SSQ"], d["routes"], d["T8w"], ex[g], M)
    for g in G:
        d, w = o[g], W[g]
        d["x_hidden"], d["x_bf16"] = p14_tail2(
            [o[s]["AR2a"] for s in G],
            [o[s]["AR2b"] for s in G],
            d["x_hidden1"],
            w["shared_out_norm"],
            w["post_ffn_norm"],
            w["ffn_res_bc"],
            w["ffn_res_rc"],
            w["next_norm"],
        )
    return o


# ---------------------------------------------------------------- random, realistic data
def rand_x(M, seed=0):
    """-> x_bf16 codes (RMS about 1) and x_hidden f32 [M, 8192]"""
    g = np.random.default_rng(seed)
    x = g.standard_normal((M, H)).astype(F32)
    return bf(x), (g.standard_normal((M, H)) * 3).astype(F32)


def rand_weights(seed=2):
    g = np.random.default_rng(seed)
    n = lambda lo, hi, k=H: g.uniform(lo, hi, k).astype(F32)
    d = lambda a, b: bf(g.standard_normal((a, b), F32) / F32(90))
    bc = n(0.05, 0.5)
    bc2 = n(0.05, 0.5)
    return dict(  # noqa: C408
        wqkv=d(2560, H),
        wo=d(H, ATT),
        gate=bf(g.standard_normal((256, H), F32) * F32(2.5 / np.sqrt(H))),
        router_bias=n(-0.05, 0.05, 256),
        shared_up=d(ATT, H),
        shared_dn=d(H, ATT),
        q_norm=n(0.8, 1.2, HD),
        k_norm=n(0.8, 1.2, HD),
        post_attn_norm=n(0.2, 2),
        attn_res_bc=bc,
        attn_res_rc=np.sqrt(1 - bc.astype(np.float64) ** 2).astype(F32),
        ffn_norm=n(0.2, 2),
        shared_out_norm=n(0.2, 2),
        post_ffn_norm=n(0.2, 2),
        ffn_res_bc=bc2,
        ffn_res_rc=np.sqrt(1 - bc2.astype(np.float64) ** 2).astype(F32),
        next_norm=n(0.2, 2),
    )


def rand_kv(reqs, is_glob, seed=3):
    """per slot (K, V) f32 [pos, 2, 128], already what the cache format holds (BF16 or FP8 with a row scale)"""
    g = np.random.default_rng(seed)
    out = []
    for pos, _ in reqs:
        kv = []
        for amp in (1.0, 2.0):
            v = (g.standard_normal((pos, 2, HD), F32) * F32(amp)).astype(F32)
            if amp == 1.0:  # keys are RMS-normed in the engine
                v = (v / np.sqrt((v**2).mean(-1, keepdims=True) + 1e-12)).astype(F32)
            if is_glob:
                c, s = fp8_row(v)
                v = unbf(bf(E4M3[c] * s[..., None])).astype(F32)
            else:
                v = unbf(bf(v)).astype(F32)
            kv.append(v)
        out.append(tuple(kv))
    return out


def force_routes(n_local, M, rank, seed=4):
    """routing for the FFN tests with a given number of local experts on `rank` (0, 1, 2 .. 64): -> weights, ids [M, 8]"""
    g = np.random.default_rng(seed)
    ids = np.zeros((M, TOPK), np.uint32)
    remote = np.array([e for e in range(256) if e >> 6 != rank])
    used = 0
    for r in range(M):
        if n_local == 0:
            ids[r] = g.choice(remote, TOPK, replace=False)
            continue
        k = (
            min(TOPK, n_local) if n_local >= M * TOPK or n_local <= 2 else min(int(g.integers(1, TOPK + 1)), n_local)
        )  # no expert twice in a row
        if n_local > 2:  # walk through all n_local experts first
            loc = (used + np.arange(k)) % n_local
            used += k
        else:
            loc = np.arange(k)
        ids[r] = np.concatenate([rank * 64 + loc, g.choice(remote, TOPK - k, replace=False)])
        ids[r] = g.permutation(ids[r])
    w = g.uniform(0.2, 1, (M, TOPK)).astype(F32)
    w = (w / w.sum(1, keepdims=True) * F32(np.sqrt(8))).astype(F32)
    return w, ids
