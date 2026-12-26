#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU rocjitsu unit tests for all gfx1250 GLM-5.3-Flash kernels vs FP64 reference."""

import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD

BUILD = Path(__file__).resolve().parent / "build"

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64
)


def make_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            val = s * (m * (2.0**-9))
        elif e == 15 and m == 7:
            val = 0.0
        else:
            val = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = np.float32(val)
    return lut


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch="gfx1250") as dev:
        yield dev


def test_rmsnorm_weighted_and_unweighted(kfd):
    rng = np.random.default_rng(1)
    dim = 512
    x = rng.standard_normal(dim).astype(np.float32)
    w_u16 = f32_to_bf16_u16(rng.standard_normal(dim).astype(np.float32))
    eps = np.float32(1e-5)

    kb = kfd.load_kernel(BUILD / "k_glm_rmsnorm_bf16w.bin")
    b_y, b_x, b_w = kfd.alloc(dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 2)
    b_x.write_array(x)
    b_w.write_array(w_u16)

    # Weighted
    ka = struct.pack("<QQQIf", b_y.va, b_x.va, b_w.va, dim, float(eps))
    kfd.dispatch(kb, ka, grid_x=256, block_x=256, lds_bytes=32)
    got = b_y.read_array(np.float32, dim).astype(np.float64)
    xf = x.astype(np.float64)
    ref = xf / np.sqrt(np.mean(xf * xf) + 1e-5) * bf16_u16_to_f64(w_u16)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Unweighted (w_ptr == 0)
    ka2 = struct.pack("<QQQIf", b_y.va, b_x.va, 0, dim, float(eps))
    kfd.dispatch(kb, ka2, grid_x=256, block_x=256, lds_bytes=32)
    got2 = b_y.read_array(np.float32, dim).astype(np.float64)
    ref2 = xf / np.sqrt(np.mean(xf * xf) + 1e-5)
    np.testing.assert_allclose(got2, ref2, atol=1e-5, rtol=1e-5)


def test_hc_sinkhorn_collapse_expand(kfd):
    rng = np.random.default_rng(2)
    proj = rng.standard_normal(24).astype(np.float32)
    base = rng.standard_normal(24).astype(np.float32) * 0.5
    scale = np.array([0.2, 0.3, 0.4], dtype=np.float32)

    kb_sk = kfd.load_kernel(BUILD / "k_glm_hc_sinkhorn.bin")
    b_pre, b_post, b_comb = kfd.alloc(16), kfd.alloc(16), kfd.alloc(64)
    b_proj, b_base, b_sc = kfd.alloc(96), kfd.alloc(96), kfd.alloc(16)
    b_proj.write_array(proj)
    b_base.write_array(base)
    b_sc.write_array(scale)
    ka = struct.pack("<QQQQQQ", b_pre.va, b_post.va, b_comb.va, b_proj.va, b_base.va, b_sc.va)
    kfd.dispatch(kb_sk, ka, grid_x=32, block_x=32, lds_bytes=0)

    got_pre = b_pre.read_array(np.float32, 4).astype(np.float64)
    got_post = b_post.read_array(np.float32, 4).astype(np.float64)
    got_comb = b_comb.read_array(np.float32, 16).reshape(4, 4).astype(np.float64)

    # Exact FP64 reference from modeling_glm5_next.py lines 304-322
    eps = 1e-6
    p64, b64, s64 = proj.astype(np.float64), base.astype(np.float64), scale.astype(np.float64)
    ref_pre = 1.0 / (1.0 + np.exp(-(p64[:4] * s64[0] + b64[:4]))) + eps
    ref_post = 2.0 / (1.0 + np.exp(-(p64[4:8] * s64[1] + b64[4:8])))
    cw = p64[8:].reshape(4, 4) * s64[2] + b64[8:].reshape(4, 4)
    cw = cw - cw.max(axis=-1, keepdims=True)
    comb = np.exp(cw) / np.exp(cw).sum(axis=-1, keepdims=True) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    np.testing.assert_allclose(got_pre, ref_pre, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_post, ref_post, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_comb, comb, atol=2e-5, rtol=2e-5)

    # Collapse & Expand-Mix
    dim = 512
    streams = rng.standard_normal((4, dim)).astype(np.float32)
    blk = rng.standard_normal(dim).astype(np.float32)
    b_st, b_col, b_blk = kfd.alloc(4 * dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 4)
    b_st.write_array(streams.ravel())
    b_blk.write_array(blk)

    kb_col = kfd.load_kernel(BUILD / "k_glm_hc_collapse.bin")
    kfd.dispatch(kb_col, struct.pack("<QQQII", b_col.va, b_st.va, b_pre.va, dim, 0), grid_x=dim, block_x=256)
    got_col = b_col.read_array(np.float32, dim).astype(np.float64)
    ref_col = (ref_pre[:, None] * streams.astype(np.float64)).sum(axis=0)
    np.testing.assert_allclose(got_col, ref_col, atol=1e-5, rtol=1e-5)

    # Fused Collapse + RMSNorm
    nw_u16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=dim).astype(np.float32))
    b_nw, b_cn = kfd.alloc(dim * 2), kfd.alloc(dim * 4)
    b_nw.write_array(nw_u16)
    kb_cn = kfd.load_kernel(BUILD / "k_glm_hc_collapse_rmsnorm.bin")
    kfd.dispatch(
        kb_cn,
        struct.pack("<QQQQIfII", b_cn.va, b_st.va, b_pre.va, b_nw.va, dim, 1e-5, 0, 0),
        grid_x=256,
        block_x=256,
        lds_bytes=16416,
    )
    got_cn = b_cn.read_array(np.float32, dim).astype(np.float64)
    ref_cn = ref_col / np.sqrt(np.mean(ref_col * ref_col) + 1e-5) * bf16_u16_to_f64(nw_u16)
    np.testing.assert_allclose(got_cn, ref_cn, atol=2e-5, rtol=2e-5)

    # Fused Unweighted RMSNorm + hc_proj[24]
    N_hc, K_hc = 24, 2048
    st_hc = rng.standard_normal(K_hc).astype(np.float32)
    fn_hc = f32_to_bf16_u16(rng.standard_normal((N_hc, K_hc)).astype(np.float32))
    b_hy, b_hx, b_hw = kfd.alloc(N_hc * 4), kfd.alloc(K_hc * 4), kfd.alloc(N_hc * K_hc * 2)
    b_hx.write_array(st_hc)
    b_hw.write_array(fn_hc.ravel())
    kb_hp = kfd.load_kernel(BUILD / "k_glm_hc_pre_proj.bin")
    kfd.dispatch(
        kb_hp,
        struct.pack("<QQQII", b_hy.va, b_hx.va, b_hw.va, N_hc, K_hc),
        grid_x=N_hc * 256,
        block_x=256,
        lds_bytes=64,
    )
    got_hp = b_hy.read_array(np.float32, N_hc).astype(np.float64)
    st64 = st_hc.astype(np.float64)
    ref_hp = (bf16_u16_to_f64(fn_hc) @ st64) / np.sqrt(np.mean(st64 * st64) + 1e-5)
    np.testing.assert_allclose(got_hp, ref_hp, atol=5e-4, rtol=5e-4)

    kb_exp = kfd.load_kernel(BUILD / "k_glm_hc_expand_mix.bin")
    kfd.dispatch(
        kb_exp, struct.pack("<QQQQII", b_st.va, b_blk.va, b_post.va, b_comb.va, dim, 0), grid_x=dim, block_x=256
    )
    got_st = b_st.read_array(np.float32, 4 * dim).reshape(4, dim).astype(np.float64)
    ref_st = ref_post[:, None] * blk.astype(np.float64)[None, :] + comb.T @ streams.astype(np.float64)
    np.testing.assert_allclose(got_st, ref_st, atol=2e-5, rtol=2e-5)


def test_gemv_bf16_and_fp8(kfd):
    rng = np.random.default_rng(3)
    N, K = 16, 256
    x = rng.standard_normal(K).astype(np.float32)
    W_u16 = f32_to_bf16_u16(rng.standard_normal((N, K)).astype(np.float32))
    kb_bf = kfd.load_kernel(BUILD / "k_glm_gemv_bf16.bin")
    b_y, b_x, b_W = kfd.alloc(N * 4), kfd.alloc(K * 4), kfd.alloc(N * K * 2)
    b_x.write_array(x)
    b_W.write_array(W_u16.ravel())
    kfd.dispatch(kb_bf, struct.pack("<QQQII", b_y.va, b_x.va, b_W.va, N, K), grid_x=(N // 4) * 32, block_x=32)
    got = b_y.read_array(np.float32, N).astype(np.float64)
    ref = bf16_u16_to_f64(W_u16) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    # BF16 1-shot K=128 path
    N128, K128 = 16, 128
    x128 = rng.standard_normal(K128).astype(np.float32)
    W128 = f32_to_bf16_u16(rng.standard_normal((N128, K128)).astype(np.float32))
    by1, bx1, bw1 = kfd.alloc(N128 * 4), kfd.alloc(K128 * 4), kfd.alloc(N128 * K128 * 2)
    bx1.write_array(x128)
    bw1.write_array(W128.ravel())
    kfd.dispatch(kb_bf, struct.pack("<QQQII", by1.va, bx1.va, bw1.va, N128, K128), grid_x=(N128 // 4) * 32, block_x=32)
    np.testing.assert_allclose(
        by1.read_array(np.float32, N128).astype(np.float64),
        bf16_u16_to_f64(W128) @ x128.astype(np.float64),
        atol=1e-4,
        rtol=1e-4,
    )

    # BF16 8-wave K-split for small-N projections
    kb_ks = kfd.load_kernel(BUILD / "k_glm_gemv_bf16_ksplit.bin")
    Nks, Kks = 8, 2048
    xks = rng.standard_normal(Kks).astype(np.float32)
    Wks = f32_to_bf16_u16(rng.standard_normal((Nks, Kks)).astype(np.float32))
    byk, bxk, bwk = kfd.alloc(Nks * 4), kfd.alloc(Kks * 4), kfd.alloc(Nks * Kks * 2)
    bxk.write_array(xks)
    bwk.write_array(Wks.ravel())
    kfd.dispatch(
        kb_ks, struct.pack("<QQQII", byk.va, bxk.va, bwk.va, Nks, Kks), grid_x=Nks * 256, block_x=256, lds_bytes=32
    )
    np.testing.assert_allclose(
        byk.read_array(np.float32, Nks).astype(np.float64),
        bf16_u16_to_f64(Wks) @ xks.astype(np.float64),
        atol=5e-4,
        rtol=5e-4,
    )

    # Fused 3-way BF16 GEMV (K=256)
    kb_3w = kfd.load_kernel(BUILD / "k_glm_gemv_bf16_3way.bin")
    by0, by1, by2 = kfd.alloc(N * 4), kfd.alloc(N * 4), kfd.alloc(N * 4)
    W0 = f32_to_bf16_u16(rng.standard_normal((N, K)).astype(np.float32))
    W1 = f32_to_bf16_u16(rng.standard_normal((N, K)).astype(np.float32))
    W2 = f32_to_bf16_u16(rng.standard_normal((N, K)).astype(np.float32))
    bw0, bw1, bw2 = kfd.alloc(N * K * 2), kfd.alloc(N * K * 2), kfd.alloc(N * K * 2)
    bw0.write_array(W0.ravel())
    bw1.write_array(W1.ravel())
    bw2.write_array(W2.ravel())
    ka3w = struct.pack("<9QII", by0.va, b_x.va, bw0.va, by1.va, b_x.va, bw1.va, by2.va, b_x.va, bw2.va, N, K)
    kfd.dispatch(kb_3w, ka3w, grid_x=3 * (N // 4) * 32, block_x=32)
    for byi, Wi in [(by0, W0), (by1, W1), (by2, W2)]:
        np.testing.assert_allclose(
            byi.read_array(np.float32, N).astype(np.float64),
            bf16_u16_to_f64(Wi) @ x.astype(np.float64),
            atol=2e-4,
            rtol=2e-4,
        )

    # FP8 128x128 blockwise (hardware V_CVT_PK_F32_FP8, 4-row/wave, K=512 main + K=128 tail = 640)
    lut = make_fp8_e4m3fn_lut()
    N8, K8 = 128, 640
    x8 = rng.standard_normal(K8).astype(np.float32)
    W8 = rng.integers(0, 120, size=(N8, K8), dtype=np.uint8)
    W8[rng.random((N8, K8)) < 0.5] |= 0x80
    S8 = rng.uniform(0.5, 2.0, size=(N8 // 128, K8 // 128)).astype(np.float32)
    kb_fp8 = kfd.load_kernel(BUILD / "k_glm_gemv_fp8.bin")
    b_y8, b_x8, b_W8, b_S8 = (
        kfd.alloc(N8 * 4),
        kfd.alloc(K8 * 4),
        kfd.alloc(N8 * K8),
        kfd.alloc(S8.size * 4),
    )
    b_x8.write_array(x8)
    b_W8.write_array(W8.ravel())
    b_S8.write_array(S8.ravel())
    ka8 = struct.pack("<QQQQQII", b_y8.va, b_x8.va, b_W8.va, b_S8.va, 0, N8, K8)
    kfd.dispatch(kb_fp8, ka8, grid_x=(N8 // 4) * 32, block_x=32, lds_bytes=0)
    got8 = b_y8.read_array(np.float32, N8).astype(np.float64)
    W_deq = lut[W8].astype(np.float64) * np.repeat(np.repeat(S8.astype(np.float64), 128, axis=0), 128, axis=1)
    ref8 = W_deq @ x8.astype(np.float64)
    np.testing.assert_allclose(got8, ref8, atol=5e-4, rtol=5e-4)


def test_conv1d_silu_and_swiglu_clamp(kfd):
    rng = np.random.default_rng(4)
    dim = 256
    x = rng.standard_normal(dim).astype(np.float32)
    st = rng.standard_normal((dim, 4)).astype(np.float32)
    w_u16 = f32_to_bf16_u16(rng.standard_normal((dim, 4)).astype(np.float32))
    kb_c = kfd.load_kernel(BUILD / "k_glm_conv1d_silu.bin")
    b_x, b_st, b_w = kfd.alloc(dim * 4), kfd.alloc(dim * 16), kfd.alloc(dim * 8)
    b_x.write_array(x)
    b_st.write_array(st.ravel())
    b_w.write_array(w_u16.ravel())
    kfd.dispatch(kb_c, struct.pack("<QQQII", b_x.va, b_st.va, b_w.va, dim, 0), grid_x=dim, block_x=256)
    got_x = b_x.read_array(np.float32, dim).astype(np.float64)
    got_st = b_st.read_array(np.float32, dim * 4).reshape(dim, 4).astype(np.float64)
    ref_st = np.concatenate([st[:, 1:], x[:, None]], axis=1).astype(np.float64)
    y = (ref_st * bf16_u16_to_f64(w_u16)).sum(axis=1)
    ref_x = y / (1.0 + np.exp(-y))
    np.testing.assert_allclose(got_st, ref_st, atol=1e-6)
    np.testing.assert_allclose(got_x, ref_x, atol=1e-5, rtol=1e-5)

    # Clamped SwiGLU (limit = 10.0)
    g = np.linspace(-15.0, 15.0, dim, dtype=np.float32)
    u = np.linspace(-15.0, 15.0, dim, dtype=np.float32)
    kb_sw = kfd.load_kernel(BUILD / "k_glm_swiglu_clamp.bin")
    b_o, b_g, b_u = kfd.alloc(dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 4)
    b_g.write_array(g)
    b_u.write_array(u)
    kfd.dispatch(kb_sw, struct.pack("<QQQII", b_o.va, b_g.va, b_u.va, dim, 0), grid_x=dim, block_x=256)
    got_sw = b_o.read_array(np.float32, dim).astype(np.float64)
    gc = np.minimum(g.astype(np.float64), 10.0)
    uc = np.clip(u.astype(np.float64), -10.0, 10.0)
    ref_sw = (gc / (1.0 + np.exp(-gc))) * uc
    np.testing.assert_allclose(got_sw, ref_sw, atol=1e-5, rtol=1e-5)


def test_kda_step_single_head(kfd):
    rng = np.random.default_rng(5)
    H, D = 1, 128
    S = rng.standard_normal((H, D, D)).astype(np.float32) * 0.1
    q = rng.standard_normal((H, D)).astype(np.float32)
    k = rng.standard_normal((H, D)).astype(np.float32)
    v = rng.standard_normal((H, D)).astype(np.float32)
    g_lin = rng.standard_normal((H, D)).astype(np.float32)
    dt_bias = rng.standard_normal((H, D)).astype(np.float32) * 0.5
    a_log = np.array([0.25], dtype=np.float32)
    b_raw = np.array([0.4], dtype=np.float32)
    og = rng.standard_normal((H, D)).astype(np.float32)
    onw = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=D).astype(np.float32))

    kb = kfd.load_kernel(BUILD / "k_glm_kda_step.bin")
    bufs = [
        kfd.alloc(D * 4),
        kfd.alloc(D * D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(4),
        kfd.alloc(4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 2),
    ]
    for b, arr in zip(
        bufs[1:],
        [S.ravel(), q.ravel(), k.ravel(), v.ravel(), g_lin.ravel(), dt_bias.ravel(), a_log, b_raw, og.ravel(), onw],
    ):
        b.write_array(arr)
    ka = struct.pack("<12Q", *[b.va for b in bufs], 0)
    kfd.dispatch(kb, ka, grid_x=128, block_x=128, lds_bytes=1600)

    got_y = bufs[0].read_array(np.float32, D).astype(np.float64)
    got_S = bufs[1].read_array(np.float32, D * D).reshape(D, D).astype(np.float64)

    # Exact FP64 reference from modeling_glm5_next.py
    q64, k64, v64 = q[0].astype(np.float64), k[0].astype(np.float64), v[0].astype(np.float64)
    qn = q64 / np.sqrt(np.sum(q64 * q64) + 1e-6) / np.sqrt(128.0)
    kn = k64 / np.sqrt(np.sum(k64 * k64) + 1e-6)
    decay = np.exp(float(a_log[0]))
    g_val = -5.0 / (1.0 + np.exp(-decay * (g_lin[0].astype(np.float64) + dt_bias[0].astype(np.float64))))
    g_exp = np.exp(g_val)
    beta = 1.0 / (1.0 + np.exp(-float(b_raw[0])))
    S64 = S[0].astype(np.float64) * g_exp[:, None]
    kv_mem = (S64 * kn[:, None]).sum(axis=0)
    delta = (v64 - kv_mem) * beta
    S64 = S64 + kn[:, None] * delta[None, :]
    out = (S64 * qn[:, None]).sum(axis=0)
    inv_rms = 1.0 / np.sqrt(np.mean(out * out) + 1e-5)
    ref_y = out * inv_rms * bf16_u16_to_f64(onw) / (1.0 + np.exp(-og[0].astype(np.float64)))
    np.testing.assert_allclose(got_S, S64, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(got_y, ref_y, atol=2e-5, rtol=2e-5)


def test_router_288_and_argmax(kfd):
    rng = np.random.default_rng(6)
    logits = rng.standard_normal(288).astype(np.float32)
    bias = rng.standard_normal(288).astype(np.float32) * 0.2
    kb_r = kfd.load_kernel(BUILD / "k_glm_router_288.bin")
    b_ids, b_w, b_log, b_bias = kfd.alloc(32), kfd.alloc(32), kfd.alloc(288 * 4), kfd.alloc(288 * 4)
    b_log.write_array(logits)
    b_bias.write_array(bias)
    # Test 1-GPU mode (ep_rank=0, epg=288)
    ka = struct.pack("<QQQQIIfI", b_ids.va, b_w.va, b_log.va, b_bias.va, 0, 288, 2.5, 0)
    kfd.dispatch(kb_r, ka, grid_x=32, block_x=32)
    got_ids = b_ids.read_array(np.int32, 8)
    got_w = b_w.read_array(np.float32, 8).astype(np.float64)

    sc = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel = sc + bias.astype(np.float64)
    ref_ids = np.argsort(-sel)[:8]
    ref_w = sc[ref_ids]
    ref_w = (ref_w / (ref_w.sum() + 1e-20)) * 2.5
    np.testing.assert_array_equal(got_ids, ref_ids)
    np.testing.assert_allclose(got_w, ref_w, atol=1e-5, rtol=1e-5)

    # Argmax
    N = 1024
    arr = rng.standard_normal(N).astype(np.float32)
    arr[777] = 99.5
    kb_a = kfd.load_kernel(BUILD / "k_glm_argmax.bin")
    b_tok, b_arr = kfd.alloc(4), kfd.alloc(N * 4)
    b_arr.write_array(arr)
    kfd.dispatch(kb_a, struct.pack("<QQII", b_tok.va, b_arr.va, N, 0), grid_x=256, block_x=256, lds_bytes=64)
    assert int(b_tok.read_array(np.uint32, 1)[0]) == 777


def test_mla_attn_2steps(kfd):
    rng = np.random.default_rng(7)
    H, R = 1, 512
    q_abs = rng.standard_normal((H, R)).astype(np.float32)
    c0 = rng.standard_normal(R).astype(np.float32)
    c1 = rng.standard_normal(R).astype(np.float32)
    kb = kfd.load_kernel(BUILD / "k_glm_mla_attn.bin")
    b_o, b_q, b_cur, b_cache = kfd.alloc(R * 4), kfd.alloc(R * 4), kfd.alloc(R * 4), kfd.alloc(4 * R * 4)
    b_q.write_array(q_abs.ravel())
    b_cur.write_array(c0)
    kfd.dispatch(
        kb, struct.pack("<QQQQII", b_o.va, b_q.va, b_cur.va, b_cache.va, 0, 0), grid_x=64, block_x=64, lds_bytes=16
    )
    b_cur.write_array(c1)
    kfd.dispatch(
        kb, struct.pack("<QQQQII", b_o.va, b_q.va, b_cur.va, b_cache.va, 1, 0), grid_x=64, block_x=64, lds_bytes=16
    )
    got = b_o.read_array(np.float32, R).astype(np.float64)

    C = np.stack([c0, c1], axis=0).astype(np.float64)
    scores = (C @ q_abs[0].astype(np.float64)) * 0.0625
    p = np.exp(scores - scores.max())
    p /= p.sum()
    ref = p @ C
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_moe_mxfp4_gu_and_dn_accum(kfd):
    rng = np.random.default_rng(8)
    # Test 1 active expert (slot 0 -> expert 0, slots 1..7 -> -1) with full GLM dims (4096 -> 2048 -> 4096)
    # Check 64 output rows by launching smaller grid or full grid on 1 slot (n_slots=1 is super fast on CPU!)
    x = rng.standard_normal(4096).astype(np.float32) * 0.1
    W_g = rng.integers(0, 256, size=(2048, 2048), dtype=np.uint8)
    S_g = rng.integers(123, 130, size=(2048, 128), dtype=np.uint8)
    W_u = rng.integers(0, 256, size=(2048, 2048), dtype=np.uint8)
    S_u = rng.integers(123, 130, size=(2048, 128), dtype=np.uint8)
    ids = np.array([0], dtype=np.int32)

    kb_gu = kfd.load_kernel(BUILD / "k_glm_moe_mxfp4_gu_swiglu.bin")
    b_mid, b_x, b_ids = kfd.alloc(2048 * 4), kfd.alloc(4096 * 4), kfd.alloc(4)
    b_Wg, b_Sg, b_Wu, b_Su = kfd.alloc(W_g.size), kfd.alloc(S_g.size), kfd.alloc(W_u.size), kfd.alloc(S_u.size)
    b_x.write_array(x)
    b_ids.write_array(ids)
    b_Wg.write_array(W_g.ravel())
    b_Sg.write_array(S_g.ravel())
    b_Wu.write_array(W_u.ravel())
    b_Su.write_array(S_u.ravel())

    # Dispatch first 8 rows (grid_x = 8 * 32) to keep CPU emu instant!
    ka_gu = struct.pack("<QQQQQQQII", b_mid.va, b_x.va, b_ids.va, b_Wg.va, b_Sg.va, b_Wu.va, b_Su.va, 1, 0)
    kfd.dispatch(kb_gu, ka_gu, grid_x=8 * 32, block_x=32, lds_bytes=64)
    got_mid = b_mid.read_array(np.float32, 8).astype(np.float64)

    def deq_row(W_row, S_row):
        lo = E2M1_LUT[W_row & 0xF]
        hi = E2M1_LUT[(W_row >> 4) & 0xF]
        vals = np.empty(W_row.size * 2, dtype=np.float64)
        vals[0::2] = lo
        vals[1::2] = hi
        sc = (S_row.astype(np.uint32) << 23).view(np.float32).astype(np.float64)
        return vals * np.repeat(sc, 32)

    x64 = x.astype(np.float64)
    ref_mid = np.zeros(8, dtype=np.float64)
    for m in range(8):
        g = np.minimum(deq_row(W_g[m], S_g[m]) @ x64, 10.0)
        u = np.clip(deq_row(W_u[m], S_u[m]) @ x64, -10.0, 10.0)
        ref_mid[m] = (g / (1.0 + np.exp(-g))) * u
    np.testing.assert_allclose(got_mid, ref_mid, atol=2e-4, rtol=2e-4)

    # Down-proj + weighted accum (2 slots: slot 0 active w=1.75, slot 1 inactive -1)
    mid_in = rng.standard_normal((2, 2048)).astype(np.float32) * 0.1
    ids2 = np.array([0, -1], dtype=np.int32)
    w2 = np.array([1.75, 0.0], dtype=np.float32)
    W_d = rng.integers(0, 256, size=(8, 1024), dtype=np.uint8)
    S_d = rng.integers(123, 130, size=(8, 64), dtype=np.uint8)
    kb_dn = kfd.load_kernel(BUILD / "k_glm_moe_mxfp4_dn_accum.bin")
    b_y, b_mi, b_id2, b_w2, b_Wd, b_Sd = (
        kfd.alloc(32),
        kfd.alloc(mid_in.size * 4),
        kfd.alloc(8),
        kfd.alloc(8),
        kfd.alloc(W_d.size),
        kfd.alloc(S_d.size),
    )
    b_mi.write_array(mid_in.ravel())
    b_id2.write_array(ids2)
    b_w2.write_array(w2)
    b_Wd.write_array(W_d.ravel())
    b_Sd.write_array(S_d.ravel())
    ka_dn = struct.pack("<QQQQQQII", b_y.va, b_mi.va, b_id2.va, b_w2.va, b_Wd.va, b_Sd.va, 2, 0)
    kfd.dispatch(kb_dn, ka_dn, grid_x=8 * 32, block_x=32, lds_bytes=64)
    got_y = b_y.read_array(np.float32, 8).astype(np.float64)
    ref_y = np.array([1.75 * (deq_row(W_d[m], S_d[m]) @ mid_in[0].astype(np.float64)) for m in range(8)])
    np.testing.assert_allclose(got_y, ref_y, atol=2e-4, rtol=2e-4)
