# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo serve prefill attention (gfx1250, Gluon): big query tiles over the engine's paged FP8 KV pool.

One workgroup = one (query block, KV head, split): BLOCK_Q consecutive query tokens of one request times the
8 query heads of the KV head (BLOCK_M = 8 * BLOCK_Q rows, row m = token m // 8, head m % 8). K/V tiles of
TILE_N keys come into LDS by TDM, one [16, 128] async_load a 16-token page (row page * 16 of a per-KV-head
view with a 256 B row stride), NUM_BUFFERS deep, so every K/V byte read from L2 serves BLOCK_M query rows
(k_cb_gqa_pairv_fp8_ergo: 64 rows a workgroup, 16 a wave, K/V straight to VGPRs per wave).

Math = the engine's (Muse) FP8 attention, as k_cb_gqa_mixed_splitkv_fp8_ergo / pairv, with the online
softmax step TILE_N keys instead of 32:
  Q per row to E4M3: qs = q * C_ATT (log2(e) / sqrt(128)), q_scale = amax(qs) / 440, q8 = e4m3(qs * 440 / amax)
  S = (q8 . k8) * q_scale[row] * k_scale[key]                     (log2 units)
  m = running max from -1e30, p = 2^(S - m), l = sum p
  P * v_scale per row and tile to E4M3 (p_scale = amax / 440), O += (P8 . V8) * p_scale
The PV accumulator is kept in units of the current tile's p_scale (one multiply per O element a tile).

Interface = k_cb_gqa_mixed_splitkv_fp8_ergo's outputs, so the engine's merge kernel takes the partials:
  n_splits >= 1: O_part f32[n_splits, M_total, 16, 128] (unnormalized), ml f32[n_splits, M_total, 16, 2] (m, l)
  n_splits == 0: bf16 out[M_total, 16 * 128] = O / l in O_ptr
Tiles: i32[n_tiles, 4] = {tok_offset, seq_pos, req_slot, tile_m (1..BLOCK_Q)}. Split s of n_splits covers
TILE_N-key chunks [s * cps, (s + 1) * cps) of [t0, seq_pos + tile_m), t0 = (window start of the tile's first
row) & ~15, cps = ceil(n_chunks / n_splits). An empty split writes m = -inf, l = 0, O = 0.
Grid: 1-D, n_tiles * NKV * max(n_splits, 1) programs; program = (tile * NKV + kv_head) * ns + split.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

C_ATT = 0.12751743197441101  # f32 bits 0x3E0293EE, the engine kernels' log2(e)/sqrt(128)
INV440 = 0.0022727272007614374  # f32 bits 0x3B14F209
F440 = 440.0


@gluon.jit
def _pids4(bt_row, kp, last_page):
    """Physical page ids of logical pages kp .. kp+3 (clamped to the last live page)."""
    return (
        gl.load(bt_row + gl.minimum(kp, last_page)),
        gl.load(bt_row + gl.minimum(kp + 1, last_page)),
        gl.load(bt_row + gl.minimum(kp + 2, last_page)),
        gl.load(bt_row + gl.minimum(kp + 3, last_page)),
    )


@gluon.jit
def _load4(desc, bufs, slab0, p0, p1, p2, p3, ok, ROW_MUL: gl.constexpr, WPP: gl.constexpr):
    """One fused TDM op: page p_j -> slab slab0 + j, loaded by warps [j * WPP, (j + 1) * WPP)."""
    H: gl.constexpr = (1 << WPP) - 1
    gl.amd.gfx1250.tdm.async_load_fused(
        [
            (
                gl.amd.gfx1250.tdm.update_tensor_descriptor(desc, add_offsets=[p0 * ROW_MUL, 0], pred=ok),
                bufs.index(slab0),
                H,
            ),
            (
                gl.amd.gfx1250.tdm.update_tensor_descriptor(desc, add_offsets=[p1 * ROW_MUL, 0], pred=ok),
                bufs.index(slab0 + 1),
                H << WPP,
            ),
            (
                gl.amd.gfx1250.tdm.update_tensor_descriptor(desc, add_offsets=[p2 * ROW_MUL, 0], pred=ok),
                bufs.index(slab0 + 2),
                H << (2 * WPP),
            ),
            (
                gl.amd.gfx1250.tdm.update_tensor_descriptor(desc, add_offsets=[p3 * ROW_MUL, 0], pred=ok),
                bufs.index(slab0 + 3),
                H << (3 * WPP),
            ),
        ]
    )


@gluon.jit
def _load4_single(desc, bufs, slab0, p0, p1, p2, p3, ok, ROW_MUL: gl.constexpr):
    """Fewer than 4 warps: plain TDM loads, one whole page each."""
    gl.amd.gfx1250.tdm.async_load(desc, [p0 * ROW_MUL, 0], bufs.index(slab0), pred=ok)
    gl.amd.gfx1250.tdm.async_load(desc, [p1 * ROW_MUL, 0], bufs.index(slab0 + 1), pred=ok)
    gl.amd.gfx1250.tdm.async_load(desc, [p2 * ROW_MUL, 0], bufs.index(slab0 + 2), pred=ok)
    gl.amd.gfx1250.tdm.async_load(desc, [p3 * ROW_MUL, 0], bufs.index(slab0 + 3), pred=ok)


@gluon.jit
def _issue4(
    k_desc, v_desc, ks_desc, vs_desc, k_bufs, v_bufs, ks_bufs, vs_bufs, slab0, p0, p1, p2, p3, ok, WPP: gl.constexpr
):
    if WPP >= 1:
        _load4(k_desc, k_bufs, slab0, p0, p1, p2, p3, ok, 16, WPP)
        _load4(v_desc, v_bufs, slab0, p0, p1, p2, p3, ok, 16, WPP)
        _load4(ks_desc, ks_bufs, slab0, p0, p1, p2, p3, ok, 1, WPP)
        _load4(vs_desc, vs_bufs, slab0, p0, p1, p2, p3, ok, 1, WPP)
    else:
        _load4_single(k_desc, k_bufs, slab0, p0, p1, p2, p3, ok, 16)
        _load4_single(v_desc, v_bufs, slab0, p0, p1, p2, p3, ok, 16)
        _load4_single(ks_desc, ks_bufs, slab0, p0, p1, p2, p3, ok, 1)
        _load4_single(vs_desc, vs_bufs, slab0, p0, p1, p2, p3, ok, 1)


@gluon.jit
def ergo_attn_pf_fp8(
    O_ptr,  # f32 partials, or bf16 out when n_splits == 0
    ml_ptr,  # f32 [ns, M_total, NQ, 2]
    q_ptr,  # f32 [M_total, NQ, D]
    k_ptr,  # e4m3 [n_pages, 16, NKV, D]
    v_ptr,
    ks_ptr,  # f32 [n_pages, NKV, 16]
    vs_ptr,
    bt_ptr,  # i32 [reqs, mpr]
    tiles_ptr,  # i32 [n_tiles, 4]
    n_pages,
    mpr,
    window,
    M_total,
    n_splits,
    NQ: gl.constexpr,
    NKV: gl.constexpr,
    D: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    TILE_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    num_warps: gl.constexpr,
    DEBUG: gl.constexpr = 0,
    PAD_LDS: gl.constexpr = 1,
    FASTP: gl.constexpr = 0,
):
    G: gl.constexpr = NQ // NKV
    BLOCK_M: gl.constexpr = BLOCK_Q * G
    PAGES: gl.constexpr = TILE_N // 16
    WPP: gl.constexpr = num_warps // 4  # warps a page in a 4-page fused TDM op
    C_ATT_: gl.constexpr = 0.12751743197441101
    INV440_: gl.constexpr = 0.0022727272007614374

    if num_warps == 4:
        warp_bases: gl.constexpr = [[1, 0], [2, 0]]
    elif num_warps == 8:
        warp_bases: gl.constexpr = [[1, 0], [2, 0], [4, 0]]
    elif num_warps == 2:
        warp_bases: gl.constexpr = [[1, 0]]
    else:
        warp_bases: gl.constexpr = []
    qk_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, instr_shape=[16, 16, 128], warp_bases=warp_bases
    )
    pv_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, instr_shape=[16, 16, 128 if TILE_N >= 128 else 64], warp_bases=warp_bases
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=qk_layout, k_width=16)
    k_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=qk_layout, k_width=16)
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=pv_layout, k_width=16)
    v_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=pv_layout, k_width=16)
    row_s: gl.constexpr = gl.SliceLayout(1, qk_layout)
    col_s: gl.constexpr = gl.SliceLayout(0, qk_layout)
    row_o: gl.constexpr = gl.SliceLayout(1, pv_layout)
    col_o: gl.constexpr = gl.SliceLayout(0, pv_layout)
    q_blocked: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 4], threads_per_warp=[1, 32], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    # TDM writes one [16, D] page into slab (buffer * PAGES + page) (memdesc index: a TDM load into a row
    # slice loses the slice offset in this Triton); the WMMA operands read the same bytes as [TILE_N, D]
    # tiles (reinterpret with the same row padding).
    if PAD_LDS:
        k_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, 8]], [16, D], [1, 0])
        v_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, 16]], [16, D], [1, 0])
        k_tile_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, 8]], [TILE_N, D], [1, 0])
        v_tile_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, 16]], [TILE_N, D], [1, 0])
    else:
        k_shared: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
        v_shared: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
        k_tile_l: gl.constexpr = k_shared
        v_tile_l: gl.constexpr = v_shared

    pid = gl.program_id(0)
    ns = gl.maximum(n_splits, 1)
    split = pid % ns
    rest = pid // ns
    kvh = rest % NKV
    tile = rest // NKV

    tok0 = gl.load(tiles_ptr + tile * 4)
    p0 = gl.load(tiles_ptr + tile * 4 + 1)
    slot = gl.load(tiles_ptr + tile * 4 + 2)
    tile_m = gl.load(tiles_ptr + tile * 4 + 3)

    # ---- split range [a0, a1) ----
    lo_first = p0 + 1 - window
    t0 = gl.where((window > 0) & (lo_first > 0), lo_first, 0)
    t0 = t0 & -16
    tend = p0 + tile_m
    n_chunks = (tend - t0 + TILE_N - 1) // TILE_N
    cps = (n_chunks + ns - 1) // ns
    a0 = t0 + split * cps * TILE_N
    a1 = gl.minimum(a0 + cps * TILE_N, tend)
    n_iter = gl.where(a0 < tend, (a1 - a0 + TILE_N - 1) // TILE_N, 0)

    # ---- Q: load f32, per-row E4M3 ----
    rq = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_blocked))
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, q_blocked))
    q_row_ok = (rq // G) < tile_m
    q_off = ((tok0 + rq // G) * NQ + kvh * G + rq % G) * D
    q = gl.load(q_ptr + q_off[:, None] + dq[None, :], mask=q_row_ok[:, None], other=0.0)
    qs = q * C_ATT_
    amax = gl.max(gl.abs(qs), axis=1)
    z = amax == 0.0
    inv_q = gl.where(z, 1.0, 440.0 * (1.0 / amax))
    qsc = gl.where(z, 1.0, amax * INV440_)
    q8 = (qs * inv_q[:, None]).to(gl.float8e4nv)
    q8 = gl.convert_layout(q8, q_layout)
    qsc_s = gl.convert_layout(qsc, row_s)

    # ---- per-row positions (S layout) ----
    rs = gl.arange(0, BLOCK_M, layout=row_s)
    qpos = p0 + rs // G
    lo_row = gl.where(window > 0, qpos + 1 - window, 0)
    cs = gl.arange(0, TILE_N, layout=col_s)

    # ---- TDM descriptors: rows page * 16 + r of this KV head; scales rows page (16 f32 of this KV head) ----
    gl.static_assert((PAGES == 4) | (PAGES == 8), "TILE_N 64 or 128")
    sc_l: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    sc_l1: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=k_ptr + kvh * D, shape=[n_pages * 16, D], strides=[NKV * D, 1], block_shape=[16, D], layout=k_shared
    )
    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=v_ptr + kvh * D, shape=[n_pages * 16, D], strides=[NKV * D, 1], block_shape=[16, D], layout=v_shared
    )
    ks_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=ks_ptr + kvh * 16, shape=[n_pages, 16], strides=[NKV * 16, 1], block_shape=[1, 16], layout=sc_l
    )
    vs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=vs_ptr + kvh * 16, shape=[n_pages, 16], strides=[NKV * 16, 1], block_shape=[1, 16], layout=sc_l
    )
    k_bufs = gl.allocate_shared_memory(gl.float8e4nv, [NUM_BUFFERS * PAGES, 16, D], k_shared)
    v_bufs = gl.allocate_shared_memory(gl.float8e4nv, [NUM_BUFFERS * PAGES, 16, D], v_shared)
    ks_bufs = gl.allocate_shared_memory(gl.float32, [NUM_BUFFERS * PAGES, 1, 16], sc_l)
    vs_bufs = gl.allocate_shared_memory(gl.float32, [NUM_BUFFERS * PAGES, 1, 16], sc_l)
    k_tiles = k_bufs.reinterpret(gl.float8e4nv, [NUM_BUFFERS, TILE_N, D], k_tile_l)
    v_tiles = v_bufs.reinterpret(gl.float8e4nv, [NUM_BUFFERS, TILE_N, D], v_tile_l)
    ks_tiles = ks_bufs.reinterpret(gl.float32, [NUM_BUFFERS, TILE_N], sc_l1)
    vs_tiles = vs_bufs.reinterpret(gl.float32, [NUM_BUFFERS, TILE_N], sc_l1)

    bt_row = bt_ptr + slot * mpr
    last_page = (tend - 1) >> 4

    m_i = gl.full([BLOCK_M], -1e30, gl.float32, layout=row_s)
    l_i = gl.zeros([BLOCK_M], gl.float32, layout=row_s)
    psc_i = gl.full([BLOCK_M], 1.0, gl.float32, layout=row_s)
    acc = gl.zeros([BLOCK_M, D], gl.float32, layout=pv_layout)

    # prologue: tiles 0 .. NUM_BUFFERS-2, then the page ids of tile NUM_BUFFERS-1
    for b in gl.static_range(NUM_BUFFERS - 1):
        kp0 = (a0 + b * TILE_N) >> 4
        q0, q1, q2, q3 = _pids4(bt_row, kp0, last_page)
        _issue4(
            k_desc,
            v_desc,
            ks_desc,
            vs_desc,
            k_bufs,
            v_bufs,
            ks_bufs,
            vs_bufs,
            b * PAGES,
            q0,
            q1,
            q2,
            q3,
            b < n_iter,
            WPP,
        )
        if PAGES == 8:
            q4, q5, q6, q7 = _pids4(bt_row, kp0 + 4, last_page)
            _issue4(
                k_desc,
                v_desc,
                ks_desc,
                vs_desc,
                k_bufs,
                v_bufs,
                ks_bufs,
                vs_bufs,
                b * PAGES + 4,
                q4,
                q5,
                q6,
                q7,
                b < n_iter,
                WPP,
            )
    kpn = (a0 + (NUM_BUFFERS - 1) * TILE_N) >> 4
    pn0, pn1, pn2, pn3 = _pids4(bt_row, kpn, last_page)
    if PAGES == 8:
        pn4, pn5, pn6, pn7 = _pids4(bt_row, kpn + 4, last_page)

    for i in range(n_iter):
        # issue tile i + NUM_BUFFERS - 1 (page ids loaded one iteration earlier), then fetch the next ids
        nb = (i + NUM_BUFFERS - 1) % NUM_BUFFERS
        okn = (i + NUM_BUFFERS - 1) < n_iter
        _issue4(
            k_desc, v_desc, ks_desc, vs_desc, k_bufs, v_bufs, ks_bufs, vs_bufs, nb * PAGES, pn0, pn1, pn2, pn3, okn, WPP
        )
        if PAGES == 8:
            _issue4(
                k_desc,
                v_desc,
                ks_desc,
                vs_desc,
                k_bufs,
                v_bufs,
                ks_bufs,
                vs_bufs,
                nb * PAGES + 4,
                pn4,
                pn5,
                pn6,
                pn7,
                okn,
                WPP,
            )
        kpn = (a0 + (i + NUM_BUFFERS) * TILE_N) >> 4
        pn0, pn1, pn2, pn3 = _pids4(bt_row, kpn, last_page)
        if PAGES == 8:
            pn4, pn5, pn6, pn7 = _pids4(bt_row, kpn + 4, last_page)

        k0 = a0 + i * TILE_N
        key = k0 + cs
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 4 * (PAGES // 4) * (1 if WPP >= 1 else 4))
        cb = i % NUM_BUFFERS
        ksc = ks_tiles.index(cb).load(col_s)
        vsc = vs_tiles.index(cb).load(col_s)
        k_t = k_tiles.index(cb).permute([1, 0]).load(k_layout)
        s = gl.amd.gfx1250.wmma(q8, k_t, gl.zeros([BLOCK_M, TILE_N], gl.float32, layout=qk_layout))
        if DEBUG == 1:  # raw QK accumulator of tile i into O_ptr[i, BLOCK_M, TILE_N] (one program only)
            rr = gl.arange(0, BLOCK_M, layout=row_s)
            gl.store(O_ptr + (1 << 20) + i * BLOCK_M * TILE_N + rr[:, None] * TILE_N + cs[None, :], s)
        if FASTP == 0:
            s = s * qsc_s[:, None] * ksc[None, :]
        if DEBUG == 2:  # scaled S, q_scale, k_scale
            rr = gl.arange(0, BLOCK_M, layout=row_s)
            gl.store(O_ptr + (1 << 20) + i * BLOCK_M * TILE_N + rr[:, None] * TILE_N + cs[None, :], s)
            gl.store(ml_ptr + (1 << 16) + i * TILE_N + cs, ksc)
            gl.store(ml_ptr + (1 << 16) + 4096 + rr, qsc_s)
        need_mask = (k0 + TILE_N - 1 > p0) | (k0 + TILE_N > a1) | ((window > 0) & (k0 < p0 + BLOCK_Q - window))
        if FASTP:
            # P scale from a bound known before the exp: max_c p*vs <= 2^(rowmax S - m) * max_c vs, so
            # e = 2^(S - m + log2(440 / bound)) = p * inv comes out of the exp already scaled for E4M3.
            t = s * ksc[None, :]
            if need_mask:
                valid = (key[None, :] <= qpos[:, None]) & (key[None, :] < a1) & (key[None, :] >= lo_row[:, None])
                t = gl.where(valid, t, float("-inf"))
            smax = gl.max(t, axis=1) * qsc_s
            m_new = gl.maximum(m_i, smax)
            alpha = gl.exp2(m_i - m_new)
            vsmax = gl.max(gl.where(key < a1, vsc, 0.0), axis=0)
            bnd = gl.exp2(smax - m_new) * vsmax
            zp = bnd == 0.0
            inv_p = gl.where(zp, 1.0, 440.0 * (1.0 / bnd))
            psc = gl.where(zp, 1.0, bnd * INV440_)
            big = inv_p > 3.4e38
            inv_p = gl.where(big, 8.507059173023462e37, inv_p)
            psc = gl.where(big, 1.1754943508222875e-38, psc)
            off = m_new - gl.log2(inv_p)
            e = gl.exp2(t * qsc_s[:, None] - off[:, None])
            l_i = l_i * alpha + gl.sum(e, axis=1) * psc
            p8 = (e * vsc[None, :]).to(gl.float8e4nv)
        else:
            if need_mask:
                valid = (key[None, :] <= qpos[:, None]) & (key[None, :] < a1) & (key[None, :] >= lo_row[:, None])
                s = gl.where(valid, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1))
            alpha = gl.exp2(m_i - m_new)
            p = gl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + gl.sum(p, axis=1)
            pv = p * vsc[None, :]
            pvmax = gl.max(pv, axis=1)
            zp = pvmax == 0.0
            inv_p = gl.where(zp, 1.0, 440.0 * (1.0 / pvmax))
            psc = gl.where(zp, 1.0, pvmax * INV440_)
            big = inv_p > 3.4e38
            inv_p = gl.where(big, 8.507059173023462e37, inv_p)
            psc = gl.where(big, 1.1754943508222875e-38, psc)
            p8 = (pv * inv_p[:, None]).to(gl.float8e4nv)
        r = alpha * psc_i / psc
        acc = acc * gl.convert_layout(r, row_o)[:, None]
        v_t = v_tiles.index(cb).load(v_layout)
        acc = gl.amd.gfx1250.wmma(gl.convert_layout(p8, p_layout), v_t, acc)
        m_i = m_new
        psc_i = psc

    gl.amd.gfx1250.tdm.async_wait(0)

    # ---- epilogue ----
    acc = acc * gl.convert_layout(psc_i, row_o)[:, None]
    ro = gl.arange(0, BLOCK_M, layout=row_o)
    do = gl.arange(0, D, layout=col_o)
    row_ok = (ro // G) < tile_m
    head = kvh * G + ro % G
    tok = tok0 + ro // G
    if n_splits == 0:
        lo = gl.convert_layout(l_i, row_o)
        out = (acc / lo[:, None]).to(gl.bfloat16)
        optr = O_ptr.to(gl.pointer_type(gl.bfloat16))
        gl.store(optr + ((tok * NQ + head) * D)[:, None] + do[None, :], out, mask=row_ok[:, None])
    else:
        live = n_iter > 0
        acc = gl.where(live, acc, 0.0)
        gl.store(O_ptr + (((split * M_total + tok) * NQ + head) * D)[:, None] + do[None, :], acc, mask=row_ok[:, None])
        m_out = gl.where(live, m_i, float("-inf"))
        l_out = gl.where(live, l_i, 0.0)
        rs_ok = (rs // G) < tile_m
        ml_off = ((split * M_total + p0 * 0 + tok0 + rs // G) * NQ + kvh * G + rs % G) * 2
        gl.store(ml_ptr + ml_off, m_out, mask=rs_ok)
        gl.store(ml_ptr + ml_off + 1, l_out, mask=rs_ok)
