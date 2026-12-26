#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU unit tests for GLM-5.3 744B gfx1250 kernels via rocjitsu."""

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD

BUILD = Path(__file__).resolve().parent / "build"

E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def decode_e4m3fn_table() -> np.ndarray:
    tbl = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 7
        if exp == 0:
            tbl[b] = s * (mant * (2.0**-9))
        else:
            tbl[b] = s * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return tbl


E4M3_TBL = decode_e4m3fn_table()


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch="gfx1250") as ctx:
        yield ctx


def test_rmsnorm_bf16_512_2048(kfd):
    rng = np.random.default_rng(1)
    kbuf = kfd.load_kernel(BUILD / "k_glm_rmsnorm_bf16.bin")
    for dim in (512, 2048):
        x = rng.standard_normal(dim).astype(np.float32)
        w_u16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, dim))
        eps = np.float32(1e-5)

        y_buf = kfd.alloc(dim * 4)
        x_buf = kfd.alloc(dim * 4)
        w_buf = kfd.alloc(dim * 2)
        x_buf.write_array(x)
        w_buf.write_array(w_u16)

        ka = struct.pack("<QQQIf", y_buf.va, x_buf.va, w_buf.va, dim, float(eps))
        kfd.dispatch(kbuf, ka, grid_x=128, block_x=128, lds_bytes=16)
        got = y_buf.read_array(np.float32, dim).astype(np.float64)

        xd = x.astype(np.float64)
        wd = bf16_u16_to_f64(w_u16)
        ref = xd * (1.0 / math.sqrt(float(np.mean(xd * xd)) + 1e-5)) * wd
        np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)


def test_gemv_fp8_block128(kfd):
    rng = np.random.default_rng(2)
    M, K = 160, 256  # tests non-multiple-of-128 M (like kv_a M=576 -> 5 scale rows)
    # Avoid NaN code 0x7F/0xFF in random E4M3FN bytes
    w = rng.integers(0, 127, size=(M, K), dtype=np.uint8)
    signs = rng.integers(0, 2, size=(M, K), dtype=np.uint8) << 7
    w = (w | signs).astype(np.uint8)
    s = rng.uniform(0.01, 0.2, size=((M + 127) // 128, K // 128)).astype(np.float32)
    x = rng.standard_normal(K).astype(np.float32)

    kbuf = kfd.load_kernel(BUILD / "k_glm_gemv_fp8.bin")
    y_buf = kfd.alloc(M * 4)
    w_buf = kfd.alloc(w.nbytes)
    s_buf = kfd.alloc(s.nbytes)
    x_buf = kfd.alloc(x.nbytes)
    w_buf.write_array(w.ravel())
    s_buf.write_array(s.ravel())
    x_buf.write_array(x)

    ka = struct.pack("<QQQQII", y_buf.va, w_buf.va, s_buf.va, x_buf.va, M, K)
    kfd.dispatch(kbuf, ka, grid_x=(M // 4) * 32, block_x=32, lds_bytes=0)
    got = y_buf.read_array(np.float32, M).astype(np.float64)

    w_f64 = E4M3_TBL[w]
    s_exp = np.repeat(np.repeat(s.astype(np.float64), 128, axis=0)[:M], 128, axis=1)
    ref = (w_f64 * s_exp) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-4)


def test_gemv_bf16(kfd):
    rng = np.random.default_rng(3)
    M, K = 32, 256
    w_u16 = f32_to_bf16_u16(rng.standard_normal((M, K)))
    x = rng.standard_normal(K).astype(np.float32)

    kbuf = kfd.load_kernel(BUILD / "k_glm_gemv_bf16.bin")
    y_buf = kfd.alloc(M * 4)
    w_buf = kfd.alloc(w_u16.nbytes)
    x_buf = kfd.alloc(x.nbytes)
    w_buf.write_array(w_u16.ravel())
    x_buf.write_array(x)

    ka = struct.pack("<QQQII", y_buf.va, w_buf.va, x_buf.va, M, K)
    kfd.dispatch(kbuf, ka, grid_x=(M // 2) * 32, block_x=32, lds_bytes=0)
    got = y_buf.read_array(np.float32, M).astype(np.float64)
    ref = bf16_u16_to_f64(w_u16) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-4)


def test_mla_rope_kv_and_decode(kfd):
    rng = np.random.default_rng(4)
    n_heads = 2
    max_seq = 4
    k_rope = kfd.load_kernel(BUILD / "k_glm_mla_rope_kv.bin")
    k_dec = kfd.load_kernel(BUILD / "k_glm_mla_decode.bin")

    kc_k = kfd.alloc(max_seq * n_heads * 256 * 4)
    kc_v = kfd.alloc(max_seq * n_heads * 256 * 4)
    q_buf = kfd.alloc(n_heads * 256 * 4)
    kva_buf = kfd.alloc(576 * 4)
    kvb_buf = kfd.alloc(n_heads * 448 * 4)
    out_buf = kfd.alloc(n_heads * 256 * 4)

    ref_k = np.zeros((max_seq, n_heads, 256), dtype=np.float64)
    ref_v = np.zeros((max_seq, n_heads, 256), dtype=np.float64)
    inv_freq = np.array([8000000.0 ** (-2.0 * i / 64.0) for i in range(32)], dtype=np.float64)

    for pos in range(3):
        q_b = rng.standard_normal((n_heads, 256)).astype(np.float32)
        kv_a = rng.standard_normal(576).astype(np.float32)
        kv_b = rng.standard_normal((n_heads, 448)).astype(np.float32)

        q_buf.write_array(q_b.ravel())
        kva_buf.write_array(kv_a)
        kvb_buf.write_array(kv_b.ravel())

        ka = struct.pack("<QQQQQII", q_buf.va, kva_buf.va, kvb_buf.va, kc_k.va, kc_v.va, pos, n_heads)
        kfd.dispatch(k_rope, ka, grid_x=n_heads * 64, block_x=64, lds_bytes=0)

        # Reference RoPE + KV cache
        cos = np.cos(pos * inv_freq)
        sin = np.sin(pos * inv_freq)
        q_ref = q_b.astype(np.float64).copy()
        kpe = kv_a[512:576].astype(np.float64).copy()
        kpe_rot = np.empty(64, dtype=np.float64)
        kpe_rot[0::2] = kpe[0::2] * cos - kpe[1::2] * sin
        kpe_rot[1::2] = kpe[0::2] * sin + kpe[1::2] * cos
        for h in range(n_heads):
            qp = q_ref[h, 192:256].copy()
            q_ref[h, 192:256:2] = qp[0::2] * cos - qp[1::2] * sin
            q_ref[h, 193:256:2] = qp[0::2] * sin + qp[1::2] * cos
            ref_k[pos, h, :192] = kv_b[h, :192]
            ref_k[pos, h, 192:] = kpe_rot
            ref_v[pos, h, :] = kv_b[h, 192:]

        # Run MLA decode at this pos
        ka_d = struct.pack("<QQQQII", out_buf.va, q_buf.va, kc_k.va, kc_v.va, pos, n_heads)
        kfd.dispatch(k_dec, ka_d, grid_x=n_heads * 256, block_x=256, lds_bytes=32)
        got = out_buf.read_array(np.float32, n_heads * 256).reshape(n_heads, 256).astype(np.float64)

        for h in range(n_heads):
            scores = (ref_k[: pos + 1, h, :] @ q_ref[h]) * 0.0625
            scores -= scores.max()
            p = np.exp(scores)
            p /= p.sum()
            ref_out = p @ ref_v[: pos + 1, h, :]
            np.testing.assert_allclose(got[h], ref_out, atol=2e-4, rtol=2e-4)


def test_swiglu_res_add_embed_argmax(kfd):
    rng = np.random.default_rng(5)
    # SwiGLU
    N = 256
    g = rng.standard_normal(N).astype(np.float32)
    u = rng.standard_normal(N).astype(np.float32)
    k_sw = kfd.load_kernel(BUILD / "k_glm_swiglu.bin")
    ob, gb, ub = kfd.alloc(N * 4), kfd.alloc(N * 4), kfd.alloc(N * 4)
    gb.write_array(g)
    ub.write_array(u)
    kfd.dispatch(k_sw, struct.pack("<QQQII", ob.va, gb.va, ub.va, N, 0), grid_x=N, block_x=64, lds_bytes=0)
    got = ob.read_array(np.float32, N).astype(np.float64)
    gd = g.astype(np.float64)
    ref = (gd / (1.0 + np.exp(-gd))) * u.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Res add
    k_ra = kfd.load_kernel(BUILD / "k_glm_res_add.bin")
    a = rng.standard_normal(512).astype(np.float32)
    b = rng.standard_normal(512).astype(np.float32)
    ab, bb = kfd.alloc(512 * 4), kfd.alloc(512 * 4)
    ab.write_array(a)
    bb.write_array(b)
    kfd.dispatch(k_ra, struct.pack("<QQII", ab.va, bb.va, 512, 0), grid_x=128, block_x=64, lds_bytes=0)
    np.testing.assert_allclose(ab.read_array(np.float32, 512), a + b, atol=1e-6)

    # Argmax (vocab_local=19360, vocab_offset=3*19360)
    k_am = kfd.load_kernel(BUILD / "k_glm_lmhead_argmax.bin")
    vloc = 19360
    voff = 3 * vloc
    logits = rng.standard_normal(vloc).astype(np.float32)
    logits[12345] = 42.5
    vb, ib, lb = kfd.alloc(4), kfd.alloc(4), kfd.alloc(vloc * 4)
    lb.write_array(logits)
    kfd.dispatch(k_am, struct.pack("<QQQII", vb.va, ib.va, lb.va, vloc, voff), grid_x=32, block_x=32, lds_bytes=0)
    assert int(ib.read_array(np.uint32, 1)[0]) == voff + 12345
    assert abs(float(vb.read_array(np.float32, 1)[0]) - 42.5) < 1e-5


def test_embed_lookup_and_router_and_moe_mxfp4(kfd):
    rng = np.random.default_rng(6)
    # 1. Embed lookup (dim=6144, vocab=8, tok=5)
    dim = 6144
    emb = f32_to_bf16_u16(rng.standard_normal((8, dim)))
    k_emb = kfd.load_kernel(BUILD / "k_glm_embed_lookup.bin")
    ob = kfd.alloc(dim * 4)
    eb = kfd.alloc(emb.nbytes)
    eb.write_array(emb.ravel())
    kfd.dispatch(k_emb, struct.pack("<QQII", ob.va, eb.va, 5, dim), grid_x=(dim // 256) * 64, block_x=64, lds_bytes=0)
    np.testing.assert_allclose(ob.read_array(np.float32, dim).astype(np.float64), bf16_u16_to_f64(emb[5]), atol=1e-6)

    # 2. Router (256 experts, sigmoid + bias, top-8, routed_scale=2.5, ep_rank=2, epg=32 -> experts 64..95)
    logits = rng.standard_normal(256).astype(np.float32)
    bias = rng.standard_normal(256).astype(np.float32) * 0.1
    # Force expert 67 and 90 into top-8 so local EP rank 2 has active experts
    logits[67] = 5.0
    logits[90] = 4.5
    k_rtr = kfd.load_kernel(BUILD / "k_ergo_router.bin")
    id_b, w_b, lg_b, bi_b = kfd.alloc(32), kfd.alloc(32), kfd.alloc(1024), kfd.alloc(1024)
    lg_b.write_array(logits)
    bi_b.write_array(bias)
    ka = struct.pack("<QQQIIfIQ", id_b.va, w_b.va, lg_b.va, 2, 32, 2.5, 1, bi_b.va)
    kfd.dispatch(k_rtr, ka, grid_x=32, block_x=32, lds_bytes=0)
    got_ids = id_b.read_array(np.int32, 8)
    got_w = w_b.read_array(np.float32, 8)

    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel = scores + bias.astype(np.float64)
    top8 = np.argsort(-sel)[:8]
    ref_w = scores[top8]
    ref_w = (ref_w / (ref_w.sum() + 1e-20)) * 2.5
    ref_local_ids = np.array([e - 64 if 64 <= e < 96 else -1 for e in top8], dtype=np.int32)
    ref_local_w = np.array([ref_w[i] if 64 <= top8[i] < 96 else 0.0 for i in range(8)], dtype=np.float64)
    np.testing.assert_array_equal(got_ids, ref_local_ids)
    np.testing.assert_allclose(got_w.astype(np.float64), ref_local_w, atol=1e-5, rtol=1e-5)

    # 3. Routed MoE MXFP4 Gate+Up+SwiGLU + Down+Accum (1 active expert at slot 0 -> local_id=0)
    wg = rng.integers(0, 256, size=(2048, 3072), dtype=np.uint8)
    sg = rng.integers(120, 130, size=(2048, 192), dtype=np.uint8)
    wu = rng.integers(0, 256, size=(2048, 3072), dtype=np.uint8)
    su = rng.integers(120, 130, size=(2048, 192), dtype=np.uint8)
    wd = rng.integers(0, 256, size=(6144, 1024), dtype=np.uint8)
    sd = rng.integers(120, 130, size=(6144, 64), dtype=np.uint8)
    x = rng.standard_normal(6144).astype(np.float32) * 0.05
    y0 = rng.standard_normal(6144).astype(np.float32)
    lids = np.array([0, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    lw = np.array([0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    k_gu = kfd.load_kernel(BUILD / "k_glm_moe_gu_swiglu_mxfp4.bin")
    k_dn = kfd.load_kernel(BUILD / "k_glm_moe_dn_accum_mxfp4.bin")
    hb = kfd.alloc(8 * 2048 * 4)
    hb.write_array(np.zeros(8 * 2048, dtype=np.float32))
    wgb, sgb = kfd.alloc(wg.nbytes), kfd.alloc(sg.nbytes)
    wub, sub = kfd.alloc(wu.nbytes), kfd.alloc(su.nbytes)
    xb, idb, wb = kfd.alloc(x.nbytes), kfd.alloc(32), kfd.alloc(32)
    wgb.write_array(wg.ravel())
    sgb.write_array(sg.ravel())
    wub.write_array(wu.ravel())
    sub.write_array(su.ravel())
    xb.write_array(x)
    idb.write_array(lids)
    wb.write_array(lw)

    kfd.dispatch(
        k_gu,
        struct.pack("<QQQQQQQ", hb.va, wgb.va, sgb.va, wub.va, sub.va, xb.va, idb.va),
        grid_x=2 * 32,
        block_x=32,
        lds_bytes=0,
    )
    got_h = hb.read_array(np.float32, 4).astype(np.float64)

    def deq_row(w_row, s_row):
        lo = w_row & 0xF
        hi = (w_row >> 4) & 0xF
        nibs = np.empty(w_row.size * 2, dtype=np.uint8)
        nibs[0::2] = lo
        nibs[1::2] = hi
        vals = E2M1_LUT[nibs & 7] * np.where(nibs & 8, -1.0, 1.0)
        scales = (s_row.astype(np.uint32) << 23).view(np.float32).astype(np.float64)
        return vals * np.repeat(scales, 32)

    xd = x.astype(np.float64)
    ref_h = np.array(
        [
            (lambda g, u: (g / (1.0 + math.exp(-g))) * u)(  # noqa: PLC3002
                float(deq_row(wg[m], sg[m]) @ xd),
                float(deq_row(wu[m], su[m]) @ xd),
            )
            for m in range(4)
        ]
    )
    np.testing.assert_allclose(got_h, ref_h, atol=5e-4, rtol=5e-4)

    h_full = rng.standard_normal(2048).astype(np.float32) * 0.05
    hb.write_array(h_full)
    yb = kfd.alloc(y0.nbytes)
    yb.write_array(y0)
    wdb, sdb = kfd.alloc(wd.nbytes), kfd.alloc(sd.nbytes)
    wdb.write_array(wd.ravel())
    sdb.write_array(sd.ravel())
    kfd.dispatch(
        k_dn,
        struct.pack("<QQQQQQ", yb.va, wdb.va, sdb.va, hb.va, idb.va, wb.va),
        grid_x=1 * 32,
        block_x=32,
        lds_bytes=0,
    )
    got_y = yb.read_array(np.float32, 4).astype(np.float64)
    ref_y = np.array([float(y0[m]) + 0.75 * float(deq_row(wd[m], sd[m]) @ h_full.astype(np.float64)) for m in range(4)])
    np.testing.assert_allclose(got_y, ref_y, atol=5e-4, rtol=5e-4)

    # 4. High-BW Dense/Shared MXFP4 GEMV (K=256) & Fused Gate+Up+SwiGLU (K=512)
    k_gm = kfd.load_kernel(BUILD / "k_glm_gemv_mxfp4.bin")
    k_dgu = kfd.load_kernel(BUILD / "k_glm_dense_gu_swiglu_mxfp4.bin")
    M_gm, K_gm = 8, 256
    w_gm = rng.integers(0, 256, size=(M_gm, K_gm // 2), dtype=np.uint8)
    s_gm = rng.integers(120, 130, size=(M_gm, K_gm // 32), dtype=np.uint8)
    x_gm = rng.standard_normal(K_gm).astype(np.float32) * 0.1
    ygm_b, wgm_b, sgm_b, xgm_b = (
        kfd.alloc(M_gm * 4),
        kfd.alloc(w_gm.nbytes),
        kfd.alloc(s_gm.nbytes),
        kfd.alloc(x_gm.nbytes),
    )
    wgm_b.write_array(w_gm.ravel())
    sgm_b.write_array(s_gm.ravel())
    xgm_b.write_array(x_gm)
    kfd.dispatch(
        k_gm,
        struct.pack("<QQQQII", ygm_b.va, wgm_b.va, sgm_b.va, xgm_b.va, M_gm, K_gm),
        grid_x=(M_gm // 4) * 32,
        block_x=32,
        lds_bytes=0,
    )
    got_gm = ygm_b.read_array(np.float32, M_gm).astype(np.float64)
    ref_gm = np.array([float(deq_row(w_gm[m], s_gm[m]) @ x_gm.astype(np.float64)) for m in range(M_gm)])
    np.testing.assert_allclose(got_gm, ref_gm, atol=5e-4, rtol=5e-4)

    M_dgu, K_dgu = 4, 512
    wg_d = rng.integers(0, 256, size=(M_dgu, K_dgu // 2), dtype=np.uint8)
    sg_d = rng.integers(120, 130, size=(M_dgu, K_dgu // 32), dtype=np.uint8)
    wu_d = rng.integers(0, 256, size=(M_dgu, K_dgu // 2), dtype=np.uint8)
    su_d = rng.integers(120, 130, size=(M_dgu, K_dgu // 32), dtype=np.uint8)
    x_d = rng.standard_normal(K_dgu).astype(np.float32) * 0.1
    hd_b = kfd.alloc(M_dgu * 4)
    wgd_b, sgd_b = kfd.alloc(wg_d.nbytes), kfd.alloc(sg_d.nbytes)
    wud_b, sud_b = kfd.alloc(wu_d.nbytes), kfd.alloc(su_d.nbytes)
    xd_b = kfd.alloc(x_d.nbytes)
    wgd_b.write_array(wg_d.ravel())
    sgd_b.write_array(sg_d.ravel())
    wud_b.write_array(wu_d.ravel())
    sud_b.write_array(su_d.ravel())
    xd_b.write_array(x_d)
    kfd.dispatch(
        k_dgu,
        struct.pack("<QQQQQQII", hd_b.va, wgd_b.va, sgd_b.va, wud_b.va, sud_b.va, xd_b.va, M_dgu, K_dgu),
        grid_x=(M_dgu // 2) * 32,
        block_x=32,
        lds_bytes=0,
    )
    got_dgu = hd_b.read_array(np.float32, M_dgu).astype(np.float64)
    xd_f64 = x_d.astype(np.float64)
    ref_dgu = np.array(
        [
            (lambda g, u: (g / (1.0 + math.exp(-g))) * u)(  # noqa: PLC3002
                float(deq_row(wg_d[m], sg_d[m]) @ xd_f64),
                float(deq_row(wu_d[m], su_d[m]) @ xd_f64),
            )
            for m in range(M_dgu)
        ]
    )
    np.testing.assert_allclose(got_dgu, ref_dgu, atol=5e-4, rtol=5e-4)


def test_lamport_ar_res_and_fill(kfd):
    rng = np.random.default_rng(7)
    N = 256
    slot_bytes = 8 * N * 4
    ring_bytes = 3 * slot_bytes

    k_fill = kfd.load_kernel(BUILD / "k_glm_fill_u32.bin")
    k_lar = kfd.load_kernel(BUILD / "k_glm_lamport_ar_res.bin")

    inbox = kfd.alloc(ring_bytes)
    kfd.dispatch(
        k_fill,
        struct.pack("<QII", inbox.va, ring_bytes // 4, 0x80000000),
        grid_x=((ring_bytes // 4 + 63) // 64) * 64,
        block_x=64,
        lds_bytes=0,
    )
    got_fill = inbox.read_array(np.uint32, ring_bytes // 4)
    assert np.all(got_fill == 0x80000000)

    partials = rng.standard_normal((8, N)).astype(np.float32)
    partials[3, 0] = np.float32(-0.0)
    res0 = rng.standard_normal(N).astype(np.float32)

    ring_u32 = np.full(ring_bytes // 4, 0x80000000, dtype=np.uint32)
    ring_u32[0 : 8 * N] = 0x3F800000
    for r in range(8):
        if r != 3:
            off = 8 * N + r * N
            ring_u32[off : off + N] = partials[r].view(np.uint32)
    inbox.write_array(ring_u32)

    res_b = kfd.alloc(N * 4)
    in_b = kfd.alloc(N * 4)
    res_b.write_array(res0)
    in_b.write_array(partials[3])

    ka = struct.pack(
        "<QQQQQQQQQQIIII",
        res_b.va,
        in_b.va,
        inbox.va,
        inbox.va,
        inbox.va,
        inbox.va,
        inbox.va,
        inbox.va,
        inbox.va,
        inbox.va,
        N,
        3,
        slot_bytes,
        0,
    )
    kfd.dispatch(k_lar, ka, grid_x=(N // 128) * 64, block_x=64, lds_bytes=0)

    got_res = res_b.read_array(np.float32, N).astype(np.float64)
    ref_res = res0.astype(np.float64) + partials.astype(np.float64).sum(axis=0)
    np.testing.assert_allclose(got_res, ref_res, atol=2e-5, rtol=2e-5)

    after_u32 = inbox.read_array(np.uint32, ring_bytes // 4)
    assert np.all(after_u32[0 : 8 * N] == 0x80000000)
