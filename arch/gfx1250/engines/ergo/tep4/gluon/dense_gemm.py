# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo dense BF16 GEMMs for gfx1250 (Gluon): QKV, wo, shared expert, layer-0 FFN, LM head.

Y[M, N] = X[M, K] @ W[N, K]^T, both operands K-contiguous ("TN"), fp32 accumulate.
Main loop from aiter's gfx1250 `_gemm_a16w16_compute_bound_kernel` (TDM loads into
NUM_BUFFERS LDS stages; the LDS reads of tile k+1 are issued before the WMMA of tile k).
Changes:

  * N and K are constexpr (one image per weight shape), K % BLOCK_K == 0, no K tail.
  * Workgroups are remapped so that the M tiles sharing one weight tile run on the same
    XCD (the dispatcher deals workgroups round-robin over the 8 XCDs, and each XCD has its
    own L2): the weight tile is read from HBM once, and the X rows come from L2.
  * Epilogues (EPI):
      0  bf16 store to Y                       (QKV until its fused epilogue exists)
      1  relu(y)^2 -> bf16 store to Y          (shared-expert up, layer-0 up)
      2  fp32 store to Y                       (LM head logits)
      4  SwiGLU: W rows interleave gate and up (row 2j = gate j, row 2j + 1 = up j), so a tile's column
         pairs are in-thread: Y[:, j] = bf16(silu(gate_j) * up_j), Y is [M, N / 2]  (DSpark gate/up)
      3  reduce-scatter push: row t goes to its owner o = t // R as row t - o R of
         Inbox_o (bf16, -0.0 turned into +0.0, plain stores: see boundary.py), the Lamport
         transport of boundary.py                (wo, shared-expert down, layer-0 down)
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

SENT = gl.constexpr(-32768)  # bf16 -0.0 as int16


@gluon.jit
def _sanitize(v_bf16):
    bits = v_bf16.to(gl.int16, bitcast=True)
    return gl.where(bits == SENT, 0, bits).to(gl.bfloat16, bitcast=True)


@gluon.constexpr_function
def _warp_bases(num_warps, n_bits):
    bits = num_warps.bit_length() - 1
    n_bits = min(n_bits, bits)
    return [[0, 1 << i] for i in range(n_bits)] + [[1 << i, 0] for i in range(bits - n_bits)]


@gluon.jit(do_not_specialize=["M", "rows_per_rank"])  # any S = 7 c; R = S / 4
def _ergo_dense_gemm(
    Y,
    X,
    W,
    Inbox0,
    Inbox1,
    Inbox2,
    Inbox3,
    Part,
    Cnt,
    M,
    rows_per_rank,
    N: gl.constexpr,
    K: gl.constexpr,
    EPI: gl.constexpr,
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

    # epilogue: coalesced register stores (16-byte vectors along N)
    VEC: gl.constexpr = 4 if EPI == 2 else 8
    TPN: gl.constexpr = BLOCK_N // VEC if BLOCK_N // VEC < 32 else 32  # noqa: FURB136 (constexpr in a Gluon kernel)
    ST: gl.constexpr = gl.BlockedLayout([1, VEC], [32 // TPN, TPN], [num_warps, 1], [1, 0])
    rows = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, ST))
    cols = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, ST))
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if EPI == 1:
        acc = gl.maximum(acc, 0.0)
        acc = acc * acc
    if EPI == 4:
        g, u = gl.split(gl.reshape(acc, [BLOCK_M, BLOCK_N // 2, 2]))
        h = g / (1.0 + gl.exp(-g)) * u
        HL: gl.constexpr = gl.BlockedLayout(
            [1, 4],
            [32 // (BLOCK_N // 8) if BLOCK_N // 8 < 32 else 1, min(32, BLOCK_N // 8)],
            [num_warps, 1],
            [1, 0],
        )
        hv = gl.convert_layout(h.to(gl.bfloat16), HL)
        hr = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, HL))
        hc = pid_n * (BLOCK_N // 2) + gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, HL))
        gl.store(
            Y + hr.to(gl.int64)[:, None] * (N // 2) + hc[None, :], hv, mask=(hr < M)[:, None] & (hc < N // 2)[None, :]
        )
    elif EPI == 2:
        v = gl.convert_layout(acc, ST)
        gl.store(Y + rows.to(gl.int64)[:, None] * N + cols[None, :], v, mask=mask)
    elif EPI == 3:
        v = _sanitize(gl.convert_layout(acc.to(gl.bfloat16), ST))
        o = rows // rows_per_rank
        r = (rows - o * rows_per_rank).to(gl.int64)
        off = r[:, None] * N + cols[None, :]
        gl.store(Inbox0 + off, v, mask=mask & (o[:, None] == 0))
        gl.store(Inbox1 + off, v, mask=mask & (o[:, None] == 1))
        gl.store(Inbox2 + off, v, mask=mask & (o[:, None] == 2))
        gl.store(Inbox3 + off, v, mask=mask & (o[:, None] == 3))
    else:
        v = gl.convert_layout(acc.to(gl.bfloat16), ST)
        gl.store(Y + rows.to(gl.int64)[:, None] * N + cols[None, :], v, mask=mask)
