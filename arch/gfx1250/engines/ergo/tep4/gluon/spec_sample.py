# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo DSpark verify: rejection sampling over the vocab-parallel logits (TP4), gfx1250 (Gluon).

Rule (SGLang kernels/ops/speculative/dspark/sharded_accept_hip.py, AcceptSampling without block verification):
draft token x_i of a request is accepted while u_i * q_i(x_i) < p_i(x_i), p and q the target's and the draft's
temperature softmax; the first rejection at i draws the bonus token from max(p_i - q_i, 0), a fully accepted
chain draws it from p_G (the last verify row). NOT YET: top-p on the target (Ergo's 0.99 drops <= 1% of mass).

Each rank holds 65536 of the 262144 vocab columns of every row. Draws are Gumbel-max: argmax over v of
log w(v) + g(v), g = -log(-log(u(seed, row, v))) from a hash of (seed, row, global token id), identical on every
rank, so a draw is a (score, token) max over the ranks. Three kernels, two exchanges (Lamport, fp32 bits, -0.0
= not yet written; resets write-through):

  _ergo_spec_stats   a program a row (target rows b*(G+1)+i, then draft rows b*G+i): (max, sum-exp, logit of
                     the draft token if this shard holds it, else -inf) of logits / T -> every rank's Stats
                     inbox slot [src rank]
  _ergo_spec_accept  a program a request: poll the 4 ranks' stats, merge, accept decisions (identical on
                     every rank), then this shard's Gumbel-max candidate of the bonus row -> every rank's Cand
                     inbox slot [src rank]; AccLen[b] = accepted drafts
  _ergo_spec_final   a program a request: poll the 4 candidates, the max wins (ties: lowest rank); Out[b] =
                     accepted drafts then the bonus token, OutLen[b] = accepted + 1
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

FSENT = gl.constexpr(-2147483648)  # fp32 -0.0 as int32


@gluon.jit
def _fsan(v):
    """fp32 -> int32 bits with -0.0 turned into +0.0 (the exchange buffers are int32)."""
    bits = v.to(gl.int32, bitcast=True)
    return gl.where(bits == FSENT, 0, bits)


@gluon.jit
def _f(bits):
    return bits.to(gl.float32, bitcast=True)


@gluon.jit
def _hash_u01(seed, row, tok):
    """u in (0, 1) from (seed, row, token): murmur3 fmix32 of a mixed key."""
    M32 = 0xFFFFFFFF
    h = (seed.to(gl.int64) * 0x27D4EB2F + row.to(gl.int64) * 0x165667B1 + tok * 0x9E3779B1) & M32
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & M32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & M32
    h = h ^ (h >> 16)
    return ((h >> 8).to(gl.float32) + 0.5) * (1.0 / 16777216.0)


@gluon.jit
def _gumbel(seed, row, tok):
    return -gl.log(-gl.log(_hash_u01(seed, row, tok)))


@gluon.jit(do_not_specialize=["n_req", "gamma", "v0"])
def _ergo_spec_stats(
    TL,
    DL,
    DT,
    Stats0,
    Stats1,
    Stats2,
    Stats3,
    n_req,
    gamma,
    v0,
    inv_t,
    V: gl.constexpr,
    CH: gl.constexpr,
    num_warps: gl.constexpr,
):
    pid = gl.program_id(0)
    n_t = n_req * (gamma + 1)
    is_t = pid < n_t
    row = gl.where(is_t, pid, pid - n_t)
    b = gl.where(is_t, row // (gamma + 1), row // gamma)
    i = gl.where(is_t, row % (gamma + 1), row % gamma)
    has_x = i < gamma
    x = gl.load(DT + b * gamma + gl.minimum(i, gamma - 1)) - v0
    L: gl.constexpr = gl.BlockedLayout([CH // (32 * num_warps)], [32], [num_warps], [0])
    offs = gl.arange(0, CH, layout=L)
    base = gl.where(is_t, TL, DL) + row.to(gl.int64) * V
    m = gl.full([CH], float("-inf"), gl.float32, L)
    s = gl.zeros([CH], gl.float32, L)
    lx = gl.full([CH], float("-inf"), gl.float32, L)
    for c in range(0, V, CH):
        v = gl.load(base + c + offs) * inv_t
        nm = gl.maximum(m, v)
        s = s * gl.exp(m - nm) + gl.exp(v - nm)
        m = nm
        lx = gl.where((c + offs) == x, v, lx)
    big = gl.max(m, axis=0)
    tot = gl.sum(s * gl.exp(m - big), axis=0)
    lxs = gl.where(has_x, gl.max(lx, axis=0), float("-inf"))
    # this row's 4 floats (max, sum-exp, draft-token logit, 0) -> slot [src] of every rank's inbox
    LO: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    k = gl.arange(0, 4, layout=LO)
    vals = _fsan(gl.where(k == 0, big, gl.where(k == 1, tot, gl.where(k == 2, lxs, 0.0))))
    off = pid * 4 + k
    gl.store(Stats0 + off, vals, mask=k < 4)
    gl.store(Stats1 + off, vals, mask=k < 4)
    gl.store(Stats2 + off, vals, mask=k < 4)
    gl.store(Stats3 + off, vals, mask=k < 4)


@gluon.jit
def _merge4(St, n_rows, row):
    """(max, sum-exp, draft-token logit) of row merged over the 4 ranks' slots of St [4][n_rows][4] (int32 bits)."""
    m0 = _f(gl.load(St + (0 * n_rows + row) * 4))
    m1 = _f(gl.load(St + (1 * n_rows + row) * 4))
    m2 = _f(gl.load(St + (2 * n_rows + row) * 4))
    m3 = _f(gl.load(St + (3 * n_rows + row) * 4))
    big = gl.maximum(gl.maximum(m0, m1), gl.maximum(m2, m3))
    tot = (
        _f(gl.load(St + (0 * n_rows + row) * 4 + 1)) * gl.exp(m0 - big)
        + _f(gl.load(St + (1 * n_rows + row) * 4 + 1)) * gl.exp(m1 - big)
        + _f(gl.load(St + (2 * n_rows + row) * 4 + 1)) * gl.exp(m2 - big)
        + _f(gl.load(St + (3 * n_rows + row) * 4 + 1)) * gl.exp(m3 - big)
    )
    lx = gl.maximum(
        gl.maximum(_f(gl.load(St + (0 * n_rows + row) * 4 + 2)), _f(gl.load(St + (1 * n_rows + row) * 4 + 2))),
        gl.maximum(_f(gl.load(St + (2 * n_rows + row) * 4 + 2)), _f(gl.load(St + (3 * n_rows + row) * 4 + 2))),
    )
    return big, tot, lx


@gluon.jit
def _poll(P, n, num_warps: gl.constexpr):
    """Wait until none of P[0:n] (fp32 bits) is -0.0. n <= 4096."""
    L: gl.constexpr = gl.BlockedLayout([4096 // (32 * num_warps)], [32], [num_warps], [0])
    o = gl.arange(0, 4096, layout=L)
    msk = o < n
    bits = gl.load(P + o, mask=msk, other=0, cache_modifier=".cv", volatile=True)
    pending = gl.max((bits == FSENT).to(gl.int32), axis=0)
    while pending != 0:
        bits = gl.load(P + o, mask=msk, other=0, cache_modifier=".cv", volatile=True)
        pending = gl.max((bits == FSENT).to(gl.int32), axis=0)


@gluon.jit(do_not_specialize=["n_req", "gamma", "v0", "seed"])
def _ergo_spec_accept(
    TL,
    DL,
    Stats,
    Cand0,
    Cand1,
    Cand2,
    Cand3,
    AccLen,
    n_req,
    gamma,
    v0,
    seed,
    inv_t,
    V: gl.constexpr,
    CH: gl.constexpr,
    num_warps: gl.constexpr,
):
    b = gl.program_id(0)
    n_rows = n_req * (gamma + 1) + n_req * gamma
    n_t = n_req * (gamma + 1)
    # every rank's stats rows this request needs: poll its 4 slots' target and draft rows
    for src in gl.static_range(4):
        _poll(Stats + (src * n_rows + b * (gamma + 1)) * 4, (gamma + 1) * 4, num_warps)
        _poll(Stats + (src * n_rows + n_t + b * gamma) * 4, gamma * 4, num_warps)
    # accept while u * q(x) < p(x)
    acc = 0
    done = 0
    for i in range(gamma):
        mt, st, lt = _merge4(Stats, n_rows, b * (gamma + 1) + i)
        mq, sq, lq = _merge4(Stats, n_rows, n_t + b * gamma + i)
        p = gl.exp(lt - mt) / st
        q = gl.exp(lq - mq) / sq
        u = _hash_u01(seed, b * (gamma + 1) + i, -1)
        ok = (u * q < p) & (done == 0)
        acc = acc + ok.to(gl.int32)
        done = done | (ok == 0).to(gl.int32)
    gl.store(AccLen + b, acc)
    # this shard's Gumbel-max candidate for the bonus row j = acc:
    #   acc < gamma: w = max(p_j - q_j, 0); acc == gamma: w = p_gamma
    j = acc
    rt = b * (gamma + 1) + j
    mt, st, lt = _merge4(Stats, n_rows, rt)
    resid = j < gamma
    dr = b * gamma + gl.minimum(j, gamma - 1)  # draft row (DL row); its stats row is n_t + dr
    mq, sq, lq = _merge4(Stats, n_rows, n_t + dr)
    L: gl.constexpr = gl.BlockedLayout([CH // (32 * num_warps)], [32], [num_warps], [0])
    offs = gl.arange(0, CH, layout=L)
    bs = gl.full([CH], float("-inf"), gl.float32, L)
    bt = gl.zeros([CH], gl.int32, L)
    tbase = TL + rt.to(gl.int64) * V
    dbase = DL + dr.to(gl.int64) * V
    for c in range(0, V, CH):
        pv = gl.exp(gl.load(tbase + c + offs) * inv_t - mt) / st
        qv = gl.where(resid, gl.exp(gl.load(dbase + c + offs) * inv_t - mq) / sq, 0.0)
        w = gl.maximum(pv - qv, 0.0)
        tok = v0 + c + offs
        sc = gl.where(w > 0, gl.log(w) + _gumbel(seed, rt, tok.to(gl.int64)), float("-inf"))
        better = sc > bs
        bs = gl.where(better, sc, bs)
        bt = gl.where(better, tok, bt)
    best = gl.max(bs, axis=0)
    btok = gl.min(gl.where(bs == best, bt, 2147483647), axis=0)
    LO: gl.constexpr = gl.BlockedLayout([2], [32], [num_warps], [0])
    k = gl.arange(0, 2, layout=LO)
    vals = gl.where(k == 0, _fsan(best + gl.zeros([2], gl.float32, LO)), btok + gl.zeros([2], gl.int32, LO))
    gl.store(Cand0 + b * 2 + k, vals)
    gl.store(Cand1 + b * 2 + k, vals)
    gl.store(Cand2 + b * 2 + k, vals)
    gl.store(Cand3 + b * 2 + k, vals)
    # re-arm this request's stats rows (only this program reads them on this rank); write-through
    LR: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    ro = gl.arange(0, 32 * num_warps, layout=LR)
    for src in gl.static_range(4):
        gl.store(
            Stats + (src * n_rows + b * (gamma + 1)) * 4 + ro,
            gl.full([32 * num_warps], FSENT, gl.int32, LR),
            mask=ro < (gamma + 1) * 4,
            cache_modifier=".wt",
        )
        gl.store(
            Stats + (src * n_rows + n_t + b * gamma) * 4 + ro,
            gl.full([32 * num_warps], FSENT, gl.int32, LR),
            mask=ro < gamma * 4,
            cache_modifier=".wt",
        )


@gluon.jit(do_not_specialize=["n_req", "gamma"])
def _ergo_spec_final(
    Cand,
    DT,
    AccLen,
    Out,
    OutLen,
    n_req,
    gamma,
    num_warps: gl.constexpr,
):
    """Winner of the 4 ranks' candidates (ties: lowest rank); re-arms this request's Cand slots."""
    b = gl.program_id(0)
    for src in gl.static_range(4):
        _poll(Cand + (src * n_req + b) * 2, 2, num_warps)
    best = _f(gl.load(Cand + (0 * n_req + b) * 2))
    btok = gl.load(Cand + (0 * n_req + b) * 2 + 1)
    for src in gl.static_range(1, 4):
        sc = _f(gl.load(Cand + (src * n_req + b) * 2))
        tk = gl.load(Cand + (src * n_req + b) * 2 + 1)
        take = sc > best
        best = gl.where(take, sc, best)
        btok = gl.where(take, tk, btok)
    acc = gl.load(AccLen + b)
    L: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    o = gl.arange(0, 32 * num_warps, layout=L)
    d = gl.load(DT + b * gamma + o, mask=o < gamma, other=0)
    tok = gl.where(o < acc, d, btok)
    gl.store(Out + b * (gamma + 1) + o, tok, mask=o <= acc)
    gl.store(OutLen + b, acc + 1)
    for src in gl.static_range(4):
        gl.store(
            Cand + (src * n_req + b) * 2 + gl.arange(0, 2, layout=gl.BlockedLayout([2], [32], [num_warps], [0])),
            gl.full([2], FSENT, gl.int32, gl.BlockedLayout([2], [32], [num_warps], [0])),
            cache_modifier=".wt",
        )
