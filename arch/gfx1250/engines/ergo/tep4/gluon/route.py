# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo router top-k and expert-tile bucketing for gfx1250 (Gluon): _ergo_topk (a workgroup a block of
RB rows) then _ergo_bucket (one workgroup).

The router logits come from the dense GEMM (`ergo_dense_router`: X [S, 8192] bf16 x the gate [256, 8192],
fp32 out). Every rank routes every row (identical results) and buckets the picks of its own 64 experts into
the tile tables of `moe_gemm.py` (muse_spark's format):

  TopkId[t, k], TopkW[t, k]  global expert ids and route weights, k in score order
  TokSlot[t, k]              tile row of pick (t, k), -1 when the expert is on another rank
  TileE[i]                   tile i's local expert (i < Meta[0]), TileTok[i * BLOCK_M + r] its rows (-1 pad)
  Meta[0]                    tile count

Routing (DeepSeek-V3 style sigmoid top-k with a selection bias, no expert groups):
  s = sigmoid(logits); pick the TOPK largest s + bias (ties: lowest id); w = bf16(s / sum(s over picks) * scale),
  as HF transformers modeling_ergo.py ErgoTopKRouter (bias = e_score_correction_bias selects only; fp32 logits).

A tile row's order is (token, k) ascending within each expert, so the tables equal hwtest's make_routing.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit(do_not_specialize=["S", "my_rank"])
def _ergo_topk(
    Logits,
    Bias,
    TopkId,
    TopkW,
    Rank,
    Hist,
    S,
    my_rank,
    scale,
    E: gl.constexpr,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Rows [RB w, RB (w + 1)) of the logits: see _topk_block."""
    w = gl.program_id(0)
    LA: gl.constexpr = gl.BlockedLayout([1, E // 32], [1, 32], [num_warps, 1], [1, 0])
    cols = gl.arange(0, E, layout=gl.SliceLayout(0, LA))
    rows = w * RB + gl.arange(0, RB, layout=gl.SliceLayout(1, LA))
    lg = gl.load(Logits + rows[:, None] * E + cols[None, :], mask=(rows < S)[:, None], other=0.0)
    _topk_block(lg, w, Bias, TopkId, TopkW, Rank, Hist, S, my_rank, scale, E, TOPK, N_LOCAL, RB, num_warps)


@gluon.jit
def _topk_block(
    lg,
    w,
    Bias,
    TopkId,
    TopkW,
    Rank,
    Hist,
    S,
    my_rank,
    scale,
    E: gl.constexpr,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Logits lg [RB, E] (layout LA) of rows [RB w, RB (w + 1)): top-k (one warp a row: the TOPK max passes stay
    in a warp), the route weights, each pick's rank among the block's earlier picks of its local expert
    ((token, k) order) and the block's histogram over the N_LOCAL local experts."""
    LA: gl.constexpr = gl.BlockedLayout([1, E // 32], [1, 32], [num_warps, 1], [1, 0])
    cols = gl.arange(0, E, layout=gl.SliceLayout(0, LA))
    s = 1.0 / (1.0 + gl.exp(-lg))
    sel = s + gl.load(Bias + cols)[None, :]
    LK: gl.constexpr = gl.BlockedLayout([1, TOPK], [32, 1], [num_warps, 1], [1, 0])
    kk = gl.arange(0, TOPK, layout=gl.SliceLayout(0, LK))
    ids = gl.zeros([RB, TOPK], gl.int32, LK)
    ws = gl.zeros([RB, TOPK], gl.float32, LK)
    for k in gl.static_range(TOPK):
        m = gl.max(sel, axis=1)
        idx = gl.min(gl.where(sel == m[:, None], cols[None, :], E), axis=1)
        one = cols[None, :] == idx[:, None]
        wk = gl.sum(gl.where(one, s, 0.0), axis=1)
        sel = gl.where(one, float("-inf"), sel)
        ids = gl.where(kk[None, :] == k, gl.convert_layout(idx, gl.SliceLayout(1, LK))[:, None], ids)
        ws = gl.where(kk[None, :] == k, gl.convert_layout(wk, gl.SliceLayout(1, LK))[:, None], ws)
    # HF modeling_ergo: w / (sum + 1e-20) * scale, returned as bf16 (.to(hidden dtype).float())
    ws = (ws / (gl.sum(ws, axis=1)[:, None] + 1e-20) * scale).to(gl.bfloat16).to(gl.float32)
    rk = w * RB + gl.arange(0, RB, layout=gl.SliceLayout(1, LK))
    off = rk[:, None] * TOPK + kk[None, :]
    km = (rk < S)[:, None] & (kk[None, :] < TOPK)
    gl.store(TopkId + off, ids, mask=km)
    gl.store(TopkW + off, ws, mask=km)

    # the block's picks in (token, k) order as a vector; local expert or -1
    P: gl.constexpr = RB * TOPK
    LQ: gl.constexpr = gl.BlockedLayout([1, P // 32], [1, 32], [num_warps, 1], [1, 0])
    pi = gl.arange(0, P, layout=gl.SliceLayout(1, LQ))
    pj = gl.arange(0, P, layout=gl.SliceLayout(0, LQ))
    e_flat = gl.reshape(gl.where(km, ids - my_rank * N_LOCAL, -1 - N_LOCAL), [P])
    e_flat = gl.where((e_flat >= 0) & (e_flat < N_LOCAL), e_flat, -1)
    ei = gl.convert_layout(e_flat, gl.SliceLayout(1, LQ))
    ej = gl.convert_layout(e_flat, gl.SliceLayout(0, LQ))
    same = (ej[None, :] == ei[:, None]) & (pj[None, :] < pi[:, None])
    rank = gl.sum(same.to(gl.int32), axis=1)
    gl.store(Rank + w * P + pi, rank)
    LH: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ex = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LH))
    eh = gl.convert_layout(e_flat, gl.SliceLayout(1, LH))
    hist = gl.sum((eh[:, None] == ex[None, :]).to(gl.int32), axis=0)
    gl.store(Hist + w * N_LOCAL + ex, hist)


@gluon.jit(do_not_specialize=["S", "my_rank"])
def _ergo_bucket(
    TopkId,
    Rank,
    Hist,
    Off,
    TokSlot,
    TileE,
    TileTok,
    Meta,
    S,
    my_rank,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """One workgroup: see _bucket_body."""
    _bucket_body(
        TopkId,
        Rank,
        Hist,
        Off,
        TokSlot,
        TileE,
        TileTok,
        Meta,
        S,
        my_rank,
        TOPK,
        N_LOCAL,
        RB,
        BLOCK_M,
        MAX_TILES,
        MAX_BLOCKS,
        num_warps,
    )


@gluon.jit
def _bucket_body(
    TopkId,
    Rank,
    Hist,
    Off,
    TokSlot,
    TileE,
    TileTok,
    Meta,
    S,
    my_rank,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Per-(block, expert) first slots (Off) from the _topk_block histograms, tile bases, TileE, Meta, then every
    pick's slot = Off[block, expert] + rank, in parallel."""
    LH: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ex = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LH))
    bi = gl.arange(0, MAX_BLOCKS, layout=gl.SliceLayout(1, LH))
    nblk = (S + RB - 1) // RB
    hist = gl.load(Hist + bi[:, None] * N_LOCAL + ex[None, :], mask=(bi < nblk)[:, None], other=0)
    cnt = gl.sum(hist, axis=0)
    tiles = (cnt + BLOCK_M - 1) // BLOCK_M
    LE: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    tj = gl.convert_layout(tiles, gl.SliceLayout(0, LE))
    ei = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(1, LE))
    ej = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LE))
    base = gl.convert_layout(gl.sum(gl.where(ej[None, :] < ei[:, None], tj[None, :], 0), axis=1), gl.SliceLayout(0, LH))
    n_tiles = gl.sum(tiles, axis=0)
    gl.store(Meta, n_tiles)
    # first slot of block b's picks of expert e: an exclusive scan over the blocks, each thread holding whole
    # columns (a scan along a thread's own registers; gfx1250 Gluon has no scan across lanes for this shape)
    LC: gl.constexpr = gl.BlockedLayout([MAX_BLOCKS, 1], [1, 32], [1, num_warps], [0, 1])
    hc = gl.convert_layout(hist, LC)
    excl = gl.associative_scan(hc, 0, _add) - hc
    bc = gl.arange(0, MAX_BLOCKS, layout=gl.SliceLayout(1, LC))
    ec = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LC))
    first = excl + gl.convert_layout(base * BLOCK_M, gl.SliceLayout(0, LC))[None, :]
    gl.store(Off + bc[:, None] * N_LOCAL + ec[None, :], first, mask=(bc < nblk)[:, None])
    LT: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ti = gl.arange(0, MAX_TILES, layout=gl.SliceLayout(1, LT))
    be = gl.convert_layout(base + tiles, gl.SliceLayout(0, LT))
    gl.store(TileE + ti, gl.sum((be[None, :] <= ti[:, None]).to(gl.int32), axis=1), mask=ti < n_tiles)
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    tt = gl.arange(0, MAX_TILES * BLOCK_M, layout=L1)
    gl.store(TileTok + tt, gl.full([MAX_TILES * BLOCK_M], -1, gl.int32, L1))
    gl.barrier()
    _bucket_picks(TopkId, Rank, Off, TokSlot, TileTok, S, my_rank, 0, S * TOPK, TOPK, N_LOCAL, RB, num_warps)


@gluon.jit
def _bucket_picks(
    TopkId,
    Rank,
    Off,
    TokSlot,
    TileTok,
    S,
    my_rank,
    p_lo,
    p_hi,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Picks [p_lo, p_hi): slot = Off[block, expert] + rank -> TokSlot, TileTok (any workgroup, any range)."""
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    for p0 in range(p_lo, p_hi, 32 * num_warps):
        p = p0 + gl.arange(0, 32 * num_warps, layout=L1)
        pm = (p < p_hi) & (p < S * TOPK)
        e = gl.load(TopkId + p, mask=pm, other=-1) - my_rank * N_LOCAL
        loc = pm & (e >= 0) & (e < N_LOCAL)
        t = p // TOPK
        sb = gl.load(Off + (t // RB) * N_LOCAL + e, mask=loc, other=0)
        slot = gl.where(loc, sb + gl.load(Rank + p, mask=loc, other=0), -1)
        gl.store(TokSlot + p, slot, mask=pm)
        gl.store(TileTok + slot, t, mask=loc)


@gluon.jit
def _bucket_bases(
    TopkId,
    Rank,
    Hist,
    Off,
    TokSlot,
    TileE,
    TileTok,
    Meta,
    S,
    my_rank,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Phase A of _bucket_body: Off, TileE, Meta (one workgroup). Phase B is _bucket_picks."""
    LH: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ex = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LH))
    bi = gl.arange(0, MAX_BLOCKS, layout=gl.SliceLayout(1, LH))
    nblk = (S + RB - 1) // RB
    hist = gl.load(Hist + bi[:, None] * N_LOCAL + ex[None, :], mask=(bi < nblk)[:, None], other=0)
    cnt = gl.sum(hist, axis=0)
    tiles = (cnt + BLOCK_M - 1) // BLOCK_M
    LE: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    tj = gl.convert_layout(tiles, gl.SliceLayout(0, LE))
    ei = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(1, LE))
    ej = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LE))
    base = gl.convert_layout(gl.sum(gl.where(ej[None, :] < ei[:, None], tj[None, :], 0), axis=1), gl.SliceLayout(0, LH))
    n_tiles = gl.sum(tiles, axis=0)
    gl.store(Meta, n_tiles)
    # first slot of block b's picks of expert e: an exclusive scan over the blocks, each thread holding whole
    # columns (a scan along a thread's own registers; gfx1250 Gluon has no scan across lanes for this shape)
    LC: gl.constexpr = gl.BlockedLayout([MAX_BLOCKS, 1], [1, 32], [1, num_warps], [0, 1])
    hc = gl.convert_layout(hist, LC)
    excl = gl.associative_scan(hc, 0, _add) - hc
    bc = gl.arange(0, MAX_BLOCKS, layout=gl.SliceLayout(1, LC))
    ec = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LC))
    first = excl + gl.convert_layout(base * BLOCK_M, gl.SliceLayout(0, LC))[None, :]
    gl.store(Off + bc[:, None] * N_LOCAL + ec[None, :], first, mask=(bc < nblk)[:, None])
    LT: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ti = gl.arange(0, MAX_TILES, layout=gl.SliceLayout(1, LT))
    be = gl.convert_layout(base + tiles, gl.SliceLayout(0, LT))
    gl.store(TileE + ti, gl.sum((be[None, :] <= ti[:, None]).to(gl.int32), axis=1), mask=ti < n_tiles)


@gluon.jit
def _bucket_block(
    TopkId,
    Rank,
    Hist,
    TokSlot,
    TileE,
    TileTok,
    Meta,
    S,
    my_rank,
    b,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    RB: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Bucketing of block b's picks without a separate Off pass (a persistent kernel's workgroup a block): the
    expert tile bases from all the blocks' histograms (recomputed by each workgroup: 16 KB), block b's first
    slot of each expert = base + its picks in blocks before b, then block b's picks' slots. Block 0 also writes
    Meta and TileE. TileTok must be pre-filled with -1."""
    LH: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    ex = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LH))
    bi = gl.arange(0, MAX_BLOCKS, layout=gl.SliceLayout(1, LH))
    nblk = (S + RB - 1) // RB
    hist = gl.load(Hist + bi[:, None] * N_LOCAL + ex[None, :], mask=(bi < nblk)[:, None], other=0, cache_modifier=".cg")
    cnt = gl.sum(hist, axis=0)
    before = gl.sum(gl.where((bi < b)[:, None], hist, 0), axis=0)
    tiles = (cnt + BLOCK_M - 1) // BLOCK_M
    LE: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    tj = gl.convert_layout(tiles, gl.SliceLayout(0, LE))
    ei = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(1, LE))
    ej = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LE))
    base = gl.convert_layout(gl.sum(gl.where(ej[None, :] < ei[:, None], tj[None, :], 0), axis=1), gl.SliceLayout(0, LH))
    first = base * BLOCK_M + before  # block b's first slot of each expert
    if b == 0:
        n_tiles = gl.sum(tiles, axis=0)
        gl.store(Meta, n_tiles)
        LT: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
        ti = gl.arange(0, MAX_TILES, layout=gl.SliceLayout(1, LT))
        be = gl.convert_layout(base + tiles, gl.SliceLayout(0, LT))
        gl.store(TileE + ti, gl.sum((be[None, :] <= ti[:, None]).to(gl.int32), axis=1), mask=ti < n_tiles)
    P: gl.constexpr = RB * TOPK
    LP: gl.constexpr = gl.BlockedLayout([1, N_LOCAL // 32], [1, 32], [num_warps, 1], [1, 0])
    pp = gl.arange(0, P, layout=gl.SliceLayout(1, LP))
    epp = gl.arange(0, N_LOCAL, layout=gl.SliceLayout(0, LP))
    p = b * P + pp
    pm = p < S * TOPK
    e = gl.load(TopkId + p, mask=pm, other=-1) - my_rank * N_LOCAL
    loc = pm & (e >= 0) & (e < N_LOCAL)
    fe = gl.convert_layout(first, gl.SliceLayout(0, LP))
    sb = gl.sum(gl.where(e[:, None] == epp[None, :], fe[None, :], 0), axis=1)
    slot = gl.where(loc, sb + gl.load(Rank + p, mask=loc, other=0), -1)
    gl.store(TokSlot + p, slot, mask=pm)
    gl.store(TileTok + slot, p // TOPK, mask=loc)
