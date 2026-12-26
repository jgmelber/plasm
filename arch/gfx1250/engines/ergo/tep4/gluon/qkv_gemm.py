# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo attention QKV projection for gfx1250 (Gluon): the dense BF16 GEMM of dense_gemm.py with the
attention prologue math fused into its epilogue. One 128-column tile is one head of this rank's
[16 q | 2 k | 2 v] x 128 output (TP4 shard of wqkv's 64 q, 8 k, 8 v heads, in that order).

Epilogue (HF transformers modeling_ergo.py / SGLang ergo.py):
  y = bf16(x W^T)                                  (nn.Linear output)
  q, k heads: y = bf16(rmsnorm(y) * w)             (per head over 128, fp32 weight used as is, eps 1e-12)
              ROPE (sliding-window layers): GPT-J interleaved pairs (2i, 2i+1) (NEOX: pairs (i, i + 64), the
              DSpark drafter's style),
              y' = (y_2i c_i - y_2i+1 s_i, y_2i+1 c_i + y_2i s_i), cos/sin of position x theta^(-2i/128)
              given per row (Cos, Sin [S, 64] fp32, computed in float64: fp32 angles drift ~0.06 rad at
              1M tokens); global layers are NoPE with no extra scale (global_attention_scale is null)
  q heads -> QOut [S, 16, 128] bf16
  STAGE_KV (production): k, v heads -> KCache used as the staging buffer KVStage [S, 2 HK, D] bf16, written
              into the paged caches by ergo_kv_scatter. Else, from here:
  k, v heads -> the paged cache at Slot[t] (block = slot // PAGE, row = slot % PAGE; Slot < 0 skips the
              row): KV_FP8 (global layers) e4m3 of y * k_inv_scale (v_inv_scale), saturating; else bf16.
              Shuffled layouts of the attention kernels, X = 16 (fp8) or 8 (bf16) elements:
              K [nb, HK, D/X, PAGE, X], V [nb, HK, PAGE/X, D, X]

The main loop and split-K fixup are a verbatim copy of _ergo_dense_gemm's (keep them in sync).
MI455X 2026-12-17 (S = 448): norm and RoPE cost ~0 (no epilogue 22.5 us, without norm/RoPE 33.4, full 33.6);
the paged KV write from the 16 last-arriving workgroups cost 7.5-9 us. STAGE_KV: 25.2 (global) / 26.3 (swa) /
27.5 (draft) us + ergo_kv_scatter 3.1-3.3 us. gl.gather for the RoPE partner cost 13-16 us (now split/join in
registers). Tried: a cooperative split-K fixup (all SPLIT_K units wait for the tile, each finishes 1/3 of the
rows, paged write kept here): 27.1-27.3 us in one kernel, but it needs the grid co-resident (spin wait).
"""

from dense_gemm import _warp_bases
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit(do_not_specialize=["M"])  # any S = 7 c
def _ergo_qkv_gemm(
    QOut,
    KCache,
    VCache,
    X,
    W,
    QNormW,
    KNormW,
    Cos,
    Sin,
    Slot,
    Part,
    Cnt,
    M,
    k_inv_scale,
    v_inv_scale,
    N: gl.constexpr,
    K: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    PAGE: gl.constexpr,
    ROPE: gl.constexpr,
    KV_FP8: gl.constexpr,
    NEOX: gl.constexpr,
    STAGE_KV: gl.constexpr,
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
    gl.static_assert(BLOCK_N == 128, "one tile = one head")
    gl.static_assert(N == (HQ + 2 * HK) * 128)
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

    D: gl.constexpr = 128
    EPS: gl.constexpr = 1e-12
    LE: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [num_warps, 1], [1, 0])  # a row in one warp
    y = gl.convert_layout(acc, LE).to(gl.bfloat16).to(gl.float32)
    rows = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, LE))
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, LE))
    rmask = rows < M
    hd = pid_n
    if hd < HQ + HK:
        nw = gl.where(hd < HQ, gl.load(QNormW + cols), gl.load(KNormW + cols))
        y = (y * gl.rsqrt(gl.sum(y * y, axis=1) / D + EPS)[:, None] * nw[None, :]).to(gl.bfloat16).to(gl.float32)
        if ROPE:
            # GPT-J pairs (2i, 2i+1) are in one thread (4 contiguous columns a lane): split, rotate, join.
            # NEOX (DSpark drafter): pairs (i, i + 64), the halves of the head
            if NEOX:
                L3: gl.constexpr = gl.BlockedLayout([1, 2, 2], [1, 32, 1], [num_warps, 1, 1], [2, 1, 0])
                y3 = gl.convert_layout(gl.permute(gl.reshape(y, [BLOCK_M, 2, D // 2]), [0, 2, 1]), L3)
                ye, yo = gl.split(y3)
            else:
                ye, yo = gl.split(gl.reshape(y, [BLOCK_M, D // 2, 2]))
            LH: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [num_warps, 1], [1, 0])
            hr = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, LH))
            hc = gl.arange(0, D // 2, layout=gl.SliceLayout(0, LH))
            cs = hr[:, None] * (D // 2) + hc[None, :]
            c = gl.convert_layout(gl.load(Cos + cs, mask=(hr < M)[:, None], other=1.0), ye.type.layout)
            s = gl.convert_layout(gl.load(Sin + cs, mask=(hr < M)[:, None], other=0.0), ye.type.layout)
            if NEOX:
                y = gl.reshape(gl.permute(gl.join(ye * c - yo * s, yo * c + ye * s), [0, 2, 1]), [BLOCK_M, D])
            else:
                y = gl.reshape(gl.join(ye * c - yo * s, yo * c + ye * s), [BLOCK_M, D])
            y = gl.convert_layout(y, LE).to(gl.bfloat16).to(gl.float32)
    mask = rmask[:, None] & (cols[None, :] < D)
    if hd < HQ:
        gl.store(QOut + rows.to(gl.int64)[:, None] * (HQ * D) + hd * D + cols[None, :], y.to(gl.bfloat16), mask=mask)
    elif STAGE_KV:
        # k, v heads -> the token-major staging rows KVStage [S, 2 * HK, D] (bf16); ergo_kv_scatter (kv_scatter.py)
        # writes them into the paged caches. Writing the shuffled pages from here cost 7.5-9 us: 192 scattered
        # 2-8 byte stores a thread on the 16 workgroups that finish last (MI455X 2026-12-17)
        gl.store(
            KCache + rows.to(gl.int64)[:, None] * (2 * HK * D) + (hd - HQ) * D + cols[None, :],
            y.to(gl.bfloat16),
            mask=mask,
        )
    else:
        XW: gl.constexpr = 16 if KV_FP8 else 8
        h = (hd - HQ) % HK
        slot = gl.load(Slot + rows, mask=rmask, other=-1)
        blk = (slot // PAGE).to(gl.int64)
        off = slot % PAGE
        base = blk * (HK * D * PAGE) + h * (D * PAGE)
        wm = mask & (slot >= 0)[:, None]
        if hd < HQ + HK:
            addr = base[:, None] + ((cols // XW) * (PAGE * XW) + cols % XW)[None, :] + (off * XW)[:, None]
            if KV_FP8:
                q8 = gl.minimum(gl.maximum(y * k_inv_scale, -448.0), 448.0)
                gl.store(KCache + addr, q8.to(gl.float8e4nv), mask=wm)
            else:
                gl.store(KCache + addr, y.to(gl.bfloat16), mask=wm)
        else:
            addr = base[:, None] + ((off // XW) * (D * XW) + off % XW)[:, None] + (cols * XW)[None, :]
            if KV_FP8:
                q8 = gl.minimum(gl.maximum(y * v_inv_scale, -448.0), 448.0)
                gl.store(VCache + addr, q8.to(gl.float8e4nv), mask=wm)
            else:
                gl.store(VCache + addr, y.to(gl.bfloat16), mask=wm)
