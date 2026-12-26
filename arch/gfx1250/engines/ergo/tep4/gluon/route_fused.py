# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo router, one launch (gfx1250, Gluon): logits GEMM + top-k + expert-tile bucketing.

Replaces ergo_dense_router -> ergo_route_topk -> ergo_route_bucket (3 launches, ~24 us at S = 448). Tiles of
the dense router's shape (BLOCK_M x BLOCK_N = 64 x 64, split-K 8: the gate is read once a row block, not once
a 16-row tile) and three levels of last arrival: the dense split-K fixup (last unit of a tile writes the tile's
fp32 logits), a row-block counter (the last of the E / BLOCK_N column tiles of a row block runs route.py's
_topk_block on its rows, 16 at a time), and a done counter (the last row block runs _bucket_body). Counters
live in Cnt (tiles at 0.., row blocks at CNT_RB.., done at CNT_DONE) and are reset by the unit that reads them.
(A first version with 16 x 256 tiles re-read the whole 4 MB gate per 16 rows: 54 us against 24 us.) The GEMM main loop and split-K fixup are a verbatim copy of _ergo_dense_gemm's (keep in
sync); here M = S, N = E, X = the clean bf16 x, W = the gate [E, K].
"""

from dense_gemm import _warp_bases
from route import _bucket_body, _topk_block
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit(do_not_specialize=["M", "my_rank"])
def _ergo_router_fused(
    X,
    W,
    Bias,
    TopkId,
    TopkW,
    Rank,
    Hist,
    Off,
    TokSlot,
    TileE,
    TileTok,
    Meta,
    Logits,
    Part,
    Cnt,
    M,
    my_rank,
    scale,
    N: gl.constexpr,
    K: gl.constexpr,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    TILE_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    GROUP_XCD: gl.constexpr,
    num_warps: gl.constexpr,
    WARP_N_BITS: gl.constexpr = 1,
    PF_DIST: gl.constexpr = 0,
):
    gl.static_assert(SPLIT_K > 1, "the top-k runs after the split-K fixup")
    gl.static_assert(BLOCK_M % 16 == 0)
    # ---- begin copy of _ergo_dense_gemm (dense_gemm.py)
    gl.static_assert(K % BLOCK_K == 0)
    gl.static_assert(N % BLOCK_N == 0)
    NUM_K: gl.constexpr = K // BLOCK_K
    gl.static_assert(NUM_K // SPLIT_K >= NUM_BUFFERS + 1)
    gl.static_assert(NUM_BUFFERS >= 2)
    NUM_N: gl.constexpr = N // BLOCK_N

    num_m = gl.cdiv(M, BLOCK_M)
    pid = gl.program_id(0)
    if GROUP_XCD:
        # hardware pid -> XCD pid % 8; give each XCD a contiguous run of logical ids, so the
        # split-K units of one tile and the M tiles of one weight tile share an L2
        npid = num_m * NUM_N * SPLIT_K  # = the grid (no hidden kernargs: plasm fills none)
        per = npid // 8
        if pid < per * 8:
            pid = (pid % 8) * per + pid // 8
    tile = pid // SPLIT_K
    ks = pid % SPLIT_K
    pid_m = tile % num_m
    pid_n = tile // num_m
    kt0 = ks * NUM_K // SPLIT_K
    n_k = (ks + 1) * NUM_K // SPLIT_K - kt0

    # WMMA 16x16x32 bf16; the low WARP_N_BITS warp bits split N, the rest split M
    WB: gl.constexpr = _warp_bases(num_warps, WARP_N_BITS)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=WB, instr_shape=[16, 16, 32])
    OP_A: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=WMMA, k_width=8)
    OP_B: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=WMMA, k_width=8)
    PAD: gl.constexpr = BLOCK_K if BLOCK_K < 512 else 512  # noqa: FURB136 (constexpr in a Gluon kernel)
    SH_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[PAD, 8]], [BLOCK_M, BLOCK_K], [1, 0])
    SH_B: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[PAD, 8]], [BLOCK_N, BLOCK_K], [1, 0])

    k0 = kt0 * BLOCK_K
    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X + (pid_m * BLOCK_M).to(gl.int64) * K + k0,
        shape=(M - pid_m * BLOCK_M, K - k0),
        strides=(K, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SH_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W + (pid_n * BLOCK_N).to(gl.int64) * K + k0,
        shape=(BLOCK_N, K - k0),
        strides=(K, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SH_B,
    )
    a_buf = gl.allocate_shared_memory(X.type.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], SH_A)
    b_buf = gl.allocate_shared_memory(W.type.element_ty, [NUM_BUFFERS, BLOCK_N, BLOCK_K], SH_B)

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)

    # optional L2 prefetch of the weight stream PF_DIST tiles ahead of the TDM loads (HBM latency)
    for i in gl.static_range(PF_DIST):
        gl.amd.gfx1250.tdm.prefetch(b_desc, [0, (NUM_BUFFERS - 1 + i) * BLOCK_K])

    # TDM prologue: NUM_BUFFERS - 1 tiles in flight
    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, i * BLOCK_K], a_buf.index(i))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, i * BLOCK_K], b_buf.index(i))
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
    cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buf.index(0), OP_A)
    cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(b_buf.index(0).permute([1, 0]), OP_B)

    # steady state: tile k computes while tile k + NUM_BUFFERS - 1 loads and tile k + 1 is read from LDS
    for k in range(n_k - (NUM_BUFFERS - 1)):
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        ld = k + NUM_BUFFERS - 1
        if PF_DIST > 0:
            gl.amd.gfx1250.tdm.prefetch(b_desc, [0, (ld + PF_DIST) * BLOCK_K])
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, ld * BLOCK_K], a_buf.index(ld % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, ld * BLOCK_K], b_buf.index(ld % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
        nx = (k + 1) % NUM_BUFFERS
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buf.index(nx), OP_A)
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(b_buf.index(nx).permute([1, 0]), OP_B)

    # drain: NUM_BUFFERS - 1 tiles left, the first already in registers
    for i in gl.static_range(NUM_BUFFERS - 2):
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - i) * 2)
        nx = (n_k - (NUM_BUFFERS - 1) + 1 + i) % NUM_BUFFERS
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buf.index(nx), OP_A)
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(b_buf.index(nx).permute([1, 0]), OP_B)
    acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)

    if SPLIT_K > 1:
        # fixup: every unit writes its fp32 partial, the last of the tile's SPLIT_K units to arrive
        # sums all of them in unit order (deterministic) and runs the epilogue
        TS: gl.constexpr = BLOCK_M * BLOCK_N
        pr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA))
        pc = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, WMMA))
        poff = pr[:, None] * BLOCK_N + pc[None, :]
        pbase = Part + tile.to(gl.int64) * (SPLIT_K * TS)
        gl.store(pbase + ks * TS + poff, acc)
        gl.barrier()
        old = gl.atomic_add(Cnt + tile, 1, sem="acq_rel", scope="gpu")
        if old != SPLIT_K - 1:
            return
        # partials in unit order, loaded 4 at a time (one at a time serializes the load latency; all at once
        # spills from SPLIT_K 6 up)
        if SPLIT_K % 4 == 0:
            acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
            for g in range(0, SPLIT_K, 4):
                p0 = gl.load(pbase + g * TS + poff, cache_modifier=".cg")
                p1 = gl.load(pbase + (g + 1) * TS + poff, cache_modifier=".cg")
                p2 = gl.load(pbase + (g + 2) * TS + poff, cache_modifier=".cg")
                p3 = gl.load(pbase + (g + 3) * TS + poff, cache_modifier=".cg")
                acc = (((acc + p0) + p1) + p2) + p3
        else:
            acc = gl.load(pbase + poff, cache_modifier=".cg")
            for s2 in range(1, SPLIT_K):
                acc += gl.load(pbase + s2 * TS + poff, cache_modifier=".cg")
        gl.store(Cnt + tile, 0)

    # ---- end copy
    # the tile's fp32 logits -> Logits [M, N]
    LS: gl.constexpr = gl.BlockedLayout(
        [1, 4],
        [32 // (BLOCK_N // 4) if BLOCK_N // 4 < 32 else 1, min(32, BLOCK_N // 4)],
        [num_warps, 1],
        [1, 0],
    )
    tr = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, LS))
    tc = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, LS))
    gl.store(Logits + tr[:, None] * N + tc[None, :], gl.convert_layout(acc, LS), mask=(tr < M)[:, None])
    # last column tile of this row block: top-k of its rows, 16 at a time
    CNT_RB: gl.constexpr = 2048
    CNT_DONE: gl.constexpr = 4096
    gl.barrier()
    rb = gl.atomic_add(Cnt + CNT_RB + pid_m, 1, sem="acq_rel", scope="gpu")
    if rb != NUM_N - 1:
        return
    gl.store(Cnt + CNT_RB + pid_m, 0)
    LA: gl.constexpr = gl.BlockedLayout([1, N // 32], [1, 32], [num_warps, 1], [1, 0])
    cols = gl.arange(0, N, layout=gl.SliceLayout(0, LA))
    for j in gl.static_range(BLOCK_M // 16):
        w = pid_m * (BLOCK_M // 16) + j
        if w * 16 < M:
            rows = w * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, LA))
            lg = gl.load(
                Logits + rows[:, None] * N + cols[None, :], mask=(rows < M)[:, None], other=0.0, cache_modifier=".cg"
            )
            _topk_block(lg, w, Bias, TopkId, TopkW, Rank, Hist, M, my_rank, scale, N, TOPK, N_LOCAL, 16, num_warps)
    # last row block: bucket every pick
    gl.barrier()
    done = gl.atomic_add(Cnt + CNT_DONE, 1, sem="acq_rel", scope="gpu")
    if done != num_m - 1:
        return
    gl.store(Cnt + CNT_DONE, 0)
    _bucket_body(
        TopkId,
        Rank,
        Hist,
        Off,
        TokSlot,
        TileE,
        TileTok,
        Meta,
        M,
        my_rank,
        TOPK,
        N_LOCAL,
        16,
        TILE_M,
        MAX_TILES,
        MAX_BLOCKS,
        num_warps,
    )
