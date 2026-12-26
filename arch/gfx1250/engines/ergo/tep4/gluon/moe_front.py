# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo MoE sublayer front end as ONE persistent launch (gfx1250, Gluon): a megakernel building block.

Replaces ergo_ag_consume_mx -> ergo_dense_router -> ergo_route_topk -> ergo_route_bucket (4 launches). NWG
workgroups (the grid; all co-resident: one queue, nothing else running, <= 2 a CU) run the phases with a
hierarchical sense-reversing grid barrier (_grid_sync; Bar = 32 ints; no reset between launches) between them:

  P0   all-gather consume + MXFP8 of x: the S x H / CH (row, chunk) items, strided over the workgroups;
       each workgroup also pre-fills its slice of TileTok with -1
  P1   router logits GEMM: the split-K units (BLOCK_M x BLOCK_N tiles x SPLIT_K) write fp32 partials
       (main loop: a copy of _ergo_dense_gemm's, keep in sync)
  P2   a workgroup a 16-row block: sum the partials of its rows (all E columns), top-k, ranks, histogram
  P3   a workgroup a 16-row block: the expert tile bases (each recomputes them from the 16 KB of histograms),
       its block's first slots and its picks' slots; block 0 writes Meta and TileE

Unlike last-arriver chaining (route_fused.py, slower than separate launches) every phase keeps all
workgroups available, so a latency-bound tail is never serialized onto a few of them.
"""

from ag_consume import _ag_item
from dense_gemm import _warp_bases
from route import _bucket_block, _topk_block
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _grid_sync(Bar, nwg):
    """All nwg (>= 8) workgroups of the grid meet here. Hierarchical and sense-reversing: Bar[0] generation,
    Bar[1 + x] arrivals of XCD x's workgroups (hardware pid % 8 = XCD), Bar[9] arrivals of the XCDs' last
    workgroups, Bar[16 + x] a per-XCD word for the acquire. Waiters spin on plain system-scope loads of Bar[0]
    (no RMW): one counter for all workgroups, polled by atomics, serialized at the memory side (MI455X
    2026-12-17: ~10 us a barrier). One release on arrival, one acquire after the spin (a device-scope acquire
    invalidates L2, a release writes it back)."""
    gl.barrier()
    gen = gl.load(Bar, cache_modifier=".cv", volatile=True)
    x = gl.program_id(0) % 8
    per_x = (nwg - x + 7) // 8
    a = gl.atomic_add(Bar + 1 + x, 1, sem="release", scope="gpu")
    if a == per_x - 1:
        gl.atomic_xchg(Bar + 1 + x, 0, sem="relaxed", scope="gpu")
        g = gl.atomic_add(Bar + 9, 1, sem="acq_rel", scope="gpu")
        if g == 7:
            gl.atomic_xchg(Bar + 9, 0, sem="relaxed", scope="gpu")
            gl.atomic_add(Bar, 1, sem="release", scope="gpu")
    cur = gl.load(Bar, cache_modifier=".cv", volatile=True)
    while cur == gen:
        cur = gl.load(Bar, cache_modifier=".cv", volatile=True)
    gl.atomic_add(Bar + 16 + x, 0, sem="acquire", scope="gpu")
    gl.barrier()


@gluon.jit(do_not_specialize=["M", "my_rank"])
def _ergo_moe_front(
    XG,
    XOut,
    XQ,
    XS,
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
    Part,
    Bar,
    M,
    my_rank,
    scale,
    N: gl.constexpr,
    K: gl.constexpr,
    CH: gl.constexpr,
    TOPK: gl.constexpr,
    N_LOCAL: gl.constexpr,
    TILE_M: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    NWG: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    num_warps: gl.constexpr,
    GROUP_XCD: gl.constexpr = 0,
    WARP_N_BITS: gl.constexpr = 1,
    PF_DIST: gl.constexpr = 0,
    STOP: gl.constexpr = 9,  # experiments: return after phase STOP (0..2)
):
    me = gl.program_id(0)
    X = XOut  # the GEMM reads the clean bf16 x P0 writes
    # ---- P0: all-gather consume (+ MXFP8), TileTok pre-fill
    NC: gl.constexpr = K // CH  # CH = K: whole rows, ~2 items a workgroup (2048-column items ran 7 deep: 22 us)
    for it in range(me, M * NC, NWG):
        # plain re-arm stores: the grid barrier's release writes L2 back before any rank pushes again (".wt"
        # waits for every store: 8 waits a thread for a whole row)
        _ag_item(XG, XOut, XQ, XS, (it // NC).to(gl.int64), (it % NC) * CH, K, CH, True, num_warps, False)
    FILL: gl.constexpr = MAX_TILES * TILE_M // NWG
    LF: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    fo = gl.arange(0, FILL, layout=LF)
    gl.store(TileTok + me * FILL + fo, gl.full([FILL], -1, gl.int32, LF))
    _grid_sync(Bar, NWG)
    if STOP == 0:
        return
    # ---- P1: router GEMM split-K units -> fp32 partials Part[unit]
    n_units = gl.cdiv(M, BLOCK_M) * (N // BLOCK_N) * SPLIT_K
    unit = me
    if unit < n_units:
        # ---- begin copy of _ergo_dense_gemm (dense_gemm.py) up to its split-K fixup
        gl.static_assert(K % BLOCK_K == 0)
        gl.static_assert(N % BLOCK_N == 0)
        NUM_K: gl.constexpr = K // BLOCK_K
        gl.static_assert(NUM_K // SPLIT_K >= NUM_BUFFERS + 1)
        gl.static_assert(NUM_BUFFERS >= 2)
        NUM_N: gl.constexpr = N // BLOCK_N

        num_m = gl.cdiv(M, BLOCK_M)
        pid = unit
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

        # ---- end copy
        TS: gl.constexpr = BLOCK_M * BLOCK_N
        pr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA))
        pc = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, WMMA))
        gl.store(Part + unit.to(gl.int64) * TS + pr[:, None] * BLOCK_N + pc[None, :], acc)
    _grid_sync(Bar, NWG)
    if STOP == 1:
        return
    # ---- P2: a workgroup a 16-row block: logits = sum of the partials, top-k
    TS2: gl.constexpr = BLOCK_M * BLOCK_N
    num_m2 = gl.cdiv(M, BLOCK_M)
    w = me
    if w * 16 < M:
        LA: gl.constexpr = gl.BlockedLayout([1, N // 32], [1, 32], [num_warps, 1], [1, 0])
        cols = gl.arange(0, N, layout=gl.SliceLayout(0, LA))
        r = gl.arange(0, 16, layout=gl.SliceLayout(1, LA))
        tm = (w * 16) // BLOCK_M
        r0 = w * 16 - tm * BLOCK_M
        nt = cols // BLOCK_N
        base = (nt * num_m2 + tm).to(gl.int64) * (SPLIT_K * TS2) + (cols - nt * BLOCK_N)
        offs = base[None, :] + ((r0 + r) * BLOCK_N)[:, None]
        rmask = (w * 16 + r < M)[:, None]
        lg = gl.zeros([16, N], gl.float32, LA)
        for ks in gl.static_range(SPLIT_K):  # all partials in flight at once
            lg += gl.load(Part + offs + ks * TS2, mask=rmask, other=0.0, cache_modifier=".cg")
        _topk_block(lg, w, Bias, TopkId, TopkW, Rank, Hist, M, my_rank, scale, N, TOPK, N_LOCAL, 16, num_warps)
    _grid_sync(Bar, NWG)
    if STOP == 2:
        return
    # ---- P3: a workgroup a 16-row block: tile bases (recomputed) + its picks' slots (no Off pass, no barrier)
    if me * 16 < M:
        _bucket_block(
            TopkId,
            Rank,
            Hist,
            TokSlot,
            TileE,
            TileTok,
            Meta,
            M,
            my_rank,
            me,
            TOPK,
            N_LOCAL,
            16,
            TILE_M,
            MAX_TILES,
            MAX_BLOCKS,
            num_warps,
        )
