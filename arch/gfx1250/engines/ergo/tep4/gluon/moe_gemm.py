# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo routed-expert GEMMs for gfx1250 (Gluon), EP4: 64 local experts a rank.

Forked from aiter's gfx1250 `_moe_gemm_a8w4_decode` (TDM pipeline, MXFP8 x
MXFP4 scaled WMMA, preshuffled weights, GFX1250 scale swizzle). Changes:

  * routing is muse_spark's tile format: TileE[t] is tile t's local expert,
    TileTok[t * BLOCK_M + r] the x row of its row r (-1 = pad), Meta[0] the
    tile count. The grid is max_tiles * (N / BLOCK_N); tiles past Meta[0] exit.
  * GATHER=True (up): x rows gathered from the replicated MXFP8 x by TileTok.
    GATHER=False (down): x rows are the tile rows of the up output.
  * RELU2_MX_OUT=True (up): relu(h)^2 -> MXFP8 (e4m3 + e8m0 a 32-column block,
    scale = ceil_pow2(amax / 448) >= 2^-126, the vLLM Ergo rule).
    RELU2_MX_OUT=False (down): bf16 out.
  * Output rows are tile rows (t * BLOCK_M + r), stored from registers
    (aiter found TDM stores from LDS can read stale data on gfx1250).
  * Shapes are constexpr (Ergo: up N=4096 K=8192, down N=8192 K=4096), so the
    strides fold. No bias, gammas, static scales, swiglu or K tails.

Layouts (aiter gfx1250 conventions):
  X  [rows, K] e4m3, XS [rows, K / 32] e8m0
  W  [E, N / 16, K / 2 * 16] packed e2m1 (16x16 preshuffle)
  WS [E, N / 32, K / 32 * 32] e8m0 (GFX1250_SCALE swizzle)
  Y  [max_tiles * BLOCK_M, N] e4m3 or bf16, YS [max_tiles * BLOCK_M, N / 32]
"""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.gfx1250 import async_copy


@gluon.jit
def _unswizzle_ws(buf, BLOCK_N: gl.constexpr, SBK: gl.constexpr):
    return buf.reshape((BLOCK_N // 32, SBK // 4, 32, 4)).permute((0, 2, 1, 3)).reshape((BLOCK_N, SBK))


@gluon.jit
def _unshuffle_w(buf, BLOCK_N: gl.constexpr, NKW: gl.constexpr):
    return buf.reshape((BLOCK_N // 16, NKW // 16, 16, 16)).permute((0, 2, 1, 3)).reshape((BLOCK_N, NKW))


@gluon.jit(do_not_specialize=["max_tiles", "n_x_rows"])
def _ergo_moe_gemm(
    Y,
    YS,
    X,
    XS,
    W,
    WS,
    TileE,
    TileTok,
    Meta,
    max_tiles,
    n_x_rows,
    N: gl.constexpr,
    K: gl.constexpr,
    GATHER: gl.constexpr,
    RELU2_MX_OUT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    num_warps: gl.constexpr,
    W_CACHE: gl.constexpr = "",
    WARP_M: gl.constexpr = 1,
):
    gl.static_assert(K % BLOCK_K == 0)
    gl.static_assert(N % BLOCK_N == 0)
    gl.static_assert(BLOCK_K >= 256, "x scales use async_copy (>= 8 scale bytes a row)")
    gl.static_assert(NUM_BUFFERS >= 2)
    gl.static_assert(BLOCK_N % 32 == 0)
    NUM_TDM_OPS: gl.constexpr = 3  # W, X, WS; XS goes through async_copy
    SBK: gl.constexpr = BLOCK_K // 32  # scale bytes a row a K step
    NKW: gl.constexpr = BLOCK_K // 2  # packed fp4 bytes a row a K step
    PK_W: gl.constexpr = NKW * 16
    PN_W: gl.constexpr = BLOCK_N // 16
    PK_S: gl.constexpr = SBK * 32
    PN_S: gl.constexpr = BLOCK_N // 32
    NUM_K: gl.constexpr = K // BLOCK_K

    pid = gl.program_id(0)
    tile = pid % max_tiles
    pid_n = pid // max_tiles
    if tile >= gl.load(Meta):
        return
    expt = gl.load(TileE + tile).to(gl.int64)
    row0 = tile * BLOCK_M

    W += expt * (N * K // 2)
    WS += expt * (N * K // 32)

    SHARED_X: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BLOCK_K, 16]], [BLOCK_M, BLOCK_K], [1, 0])
    SHARED_W: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SHARED_WS: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [PN_S, PK_S], [1, 0])
    SHARED_XS: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])

    if WARP_M == 2 and num_warps == 4:  # 2 warps along M x 2 along N (prefill tiles, BM >= 32)
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [1, 0]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [1, 0]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    elif WARP_M == 2 and num_warps == 8:  # 2 along M x 4 along N
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2], [1, 0]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2], [1, 0]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    elif WARP_M == 4 and num_warps == 8:  # 4 along M x 2 along N
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [1, 0], [2, 0]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [1, 0], [2, 0]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    elif num_warps == 8:  # 8 along N
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2], [0, 4]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2], [0, 4]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    elif num_warps == 2:
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    else:
        WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2]], reg_bases=[], instr_shape=[16, 16, 128]
        )
        WMMA_P: gl.constexpr = gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[[0, 1], [0, 2]], reg_bases=[], instr_shape=[16, 16, 64]
        )
    DOT_X: gl.constexpr = gl.DotOperandLayout(0, WMMA, k_width=16)
    DOT_W: gl.constexpr = gl.DotOperandLayout(1, WMMA_P, k_width=16)
    DOT_WS: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(DOT_W, [BLOCK_N, SBK])
    DOT_XS: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(DOT_X, [BLOCK_M, SBK])
    XS_LOAD: gl.constexpr = gl.BlockedLayout([1, SBK], [32, 1], [num_warps, 1], [1, 0])

    # x rows: gathered token rows (up) or this tile's rows (down)
    offs_xs_m = row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, XS_LOAD))
    offs_xs_k = gl.arange(0, SBK, layout=gl.SliceLayout(0, XS_LOAD))
    if GATHER:
        IDX: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 8], [32, 1], [1, num_warps], [0, 1]))
        tok = gl.load(TileTok + row0 + gl.arange(0, BLOCK_M, layout=IDX))
        tok = gl.where(tok >= 0, tok, n_x_rows)  # pad rows read past the end: TDM returns zeros
        x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=X, shape=(n_x_rows, K), strides=(K, 1), block_shape=(BLOCK_M, BLOCK_K), layout=SHARED_X
        )
        xs_row = gl.load(TileTok + offs_xs_m)
        xs_row = gl.where(xs_row >= 0, xs_row, 0)
    else:
        x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=X, shape=(max_tiles * BLOCK_M, K), strides=(K, 1), block_shape=(BLOCK_M, BLOCK_K), layout=SHARED_X
        )
        xs_row = offs_xs_m
    xs_ptrs = XS + xs_row[:, None] * (K // 32) + offs_xs_k[None, :]
    xs_ptrs = gl.max_contiguous(gl.multiple_of(xs_ptrs, (1, SBK)), (1, SBK))

    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(K * 8, 1), block_shape=(PN_W, PK_W), layout=SHARED_W
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WS, shape=(N // 32, K), strides=(K, 1), block_shape=(PN_S, PK_S), layout=SHARED_WS
    )

    x_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[NUM_BUFFERS] + x_desc.block_shape, layout=x_desc.layout)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[NUM_BUFFERS] + w_desc.block_shape, layout=w_desc.layout)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[NUM_BUFFERS] + ws_desc.block_shape, layout=ws_desc.layout)
    xs_buf = gl.allocate_shared_memory(XS.dtype.element_ty, shape=[NUM_BUFFERS, BLOCK_M, SBK], layout=SHARED_XS)

    off_w_n = pid_n * PN_W
    off_s_n = pid_n * PN_S
    read_idx = 0
    write_idx = 0
    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            w_desc, [off_w_n, 0], w_buf.index(write_idx % NUM_BUFFERS), cache_modifier=W_CACHE
        )
        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(x_desc, tok, x_buf.index(write_idx % NUM_BUFFERS))
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [row0, 0], x_buf.index(write_idx % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(
            ws_desc, [off_s_n, 0], ws_buf.index(write_idx % NUM_BUFFERS), cache_modifier=W_CACHE
        )
        async_copy.global_to_shared(xs_buf.index(write_idx % NUM_BUFFERS), xs_ptrs)
        async_copy.commit_group()
        xs_ptrs += SBK
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, PK_W])
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, BLOCK_K])
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, PK_S])
        write_idx += 1

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
    for k in range(NUM_K - (NUM_BUFFERS - 1)):
        gl.amd.gfx1250.tdm.async_load(
            w_desc, [off_w_n, 0], w_buf.index(write_idx % NUM_BUFFERS), cache_modifier=W_CACHE
        )
        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(x_desc, tok, x_buf.index(write_idx % NUM_BUFFERS))
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [row0, 0], x_buf.index(write_idx % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(
            ws_desc, [off_s_n, 0], ws_buf.index(write_idx % NUM_BUFFERS), cache_modifier=W_CACHE
        )
        async_copy.global_to_shared(xs_buf.index(write_idx % NUM_BUFFERS), xs_ptrs)
        async_copy.commit_group()
        xs_ptrs += SBK
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, PK_W])
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, BLOCK_K])
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, PK_S])
        write_idx += 1

        gl.amd.gfx1250.tdm.async_wait(NUM_BUFFERS * NUM_TDM_OPS - 1)
        cur_w = _unshuffle_w(w_buf.index(read_idx % NUM_BUFFERS), BLOCK_N, NKW).permute((1, 0)).load(layout=DOT_W)
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * NUM_TDM_OPS)
        async_copy.wait_group(NUM_BUFFERS - 1)
        cur_x = x_buf.index(read_idx % NUM_BUFFERS).load(layout=DOT_X)
        cur_ws = _unswizzle_ws(ws_buf.index(read_idx % NUM_BUFFERS), BLOCK_N, SBK).load(layout=DOT_WS)
        cur_xs = xs_buf.index(read_idx % NUM_BUFFERS).load(layout=DOT_XS)
        read_idx += 1
        acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e4m3", cur_w, cur_ws, "e2m1", acc)

    for k_ep in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1 - k_ep) * NUM_TDM_OPS - 1)
        cur_w = _unshuffle_w(w_buf.index(read_idx % NUM_BUFFERS), BLOCK_N, NKW).permute((1, 0)).load(layout=DOT_W)
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - k_ep) * NUM_TDM_OPS)
        async_copy.wait_group(NUM_BUFFERS - 2 - k_ep)
        cur_x = x_buf.index(read_idx % NUM_BUFFERS).load(layout=DOT_X)
        cur_ws = _unswizzle_ws(ws_buf.index(read_idx % NUM_BUFFERS), BLOCK_N, SBK).load(layout=DOT_WS)
        cur_xs = xs_buf.index(read_idx % NUM_BUFFERS).load(layout=DOT_XS)
        read_idx += 1
        acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e4m3", cur_w, cur_ws, "e2m1", acc)

    OUT: gl.constexpr = acc.type.layout
    in_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT))
    in_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, OUT))
    col0 = pid_n * BLOCK_N
    if RELU2_MX_OUT:
        NQB: gl.constexpr = BLOCK_N // 32
        v = gl.maximum(acc, 0.0)
        v = v * v
        v3 = tl.reshape(v, [BLOCK_M, NQB, 32])
        amax = tl.max(v3, axis=2, keep_dims=True)  # v >= 0
        u = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        e = (u >> 23) & 255
        e = tl.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
        e = tl.maximum(e, 1)
        inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 2^(127 - e)
        q = tl.reshape(v3 * inv, [BLOCK_M, BLOCK_N]).to(tl.float8e4nv)
        QL: gl.constexpr = q.type.layout
        qm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, QL))
        qn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, QL))
        Y += row0.to(gl.int64) * N + col0
        gl.amd.gfx1250.buffer_store(q, Y, qm[:, None] * N + qn[None, :])
        e2 = tl.reshape(e, [BLOCK_M, NQB]).to(tl.uint8)
        E2L: gl.constexpr = e2.type.layout
        sm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, E2L))
        sn = gl.arange(0, NQB, layout=gl.SliceLayout(0, E2L))
        YS += row0.to(gl.int64) * (N // 32) + pid_n * NQB
        gl.amd.gfx1250.buffer_store(e2, YS, sm[:, None] * (N // 32) + sn[None, :])
    else:
        Y += row0.to(gl.int64) * N + col0
        gl.amd.gfx1250.buffer_store(acc.to(gl.bfloat16), Y, in_m[:, None] * N + in_n[None, :])
