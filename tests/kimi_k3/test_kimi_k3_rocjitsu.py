# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-executable rocjitsu unit tests for Kimi K3 + RadixArk DSpark kernels
on BOTH gfx950 (CDNA4 / mi350x) and gfx1250 (gfx1250) vs FP64 NumPy!

Run via:
  source <rocjitsu-venv>/bin/activate
  PYTHONPATH=. \
    mirage run --in-process --profile mi350x --wait-checking on --cpu-thread-budget 2 -- \
    pytest -v -s tests/kimi_k3/test_kimi_k3_rocjitsu.py --arch gfx950

  PYTHONPATH=. \
    mirage run --in-process --profile mi450x --wait-checking all --cpu-thread-budget 2 -- \
    pytest -v -s tests/kimi_k3/test_kimi_k3_rocjitsu.py --arch gfx1250
"""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD

REPO = Path(__file__).resolve().parents[2]
ARCH = os.environ.get("K3_TEST_ARCH", "gfx950")
WAVE = 64 if ARCH == "gfx950" else 32
BIN_DIR = REPO / "arch" / ARCH / "kimi_k3" / "build"


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def e4m3_byte_to_f64(b: int) -> float:
    b = int(b)
    sign = -1.0 if (b & 0x80) else 1.0
    exp4 = (b >> 3) & 0xF
    man3 = b & 0x7
    if exp4 == 0:
        return sign * float(man3) * (2.0**-9)
    return sign * (1.0 + man3 / 8.0) * (2.0 ** (exp4 - 7))


E2M1_MAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def decode_mxfp4_row(w_bytes: np.ndarray, s_bytes: np.ndarray) -> np.ndarray:
    K = len(w_bytes) * 2
    out = np.zeros(K, dtype=np.float64)
    for blk in range(K // 32):
        scale = float(np.uint32(int(s_bytes[blk]) << 23).view(np.float32))
        for j in range(16):
            b = int(w_bytes[blk * 16 + j])
            n0, n1 = b & 0xF, (b >> 4) & 0xF
            v0 = (-E2M1_MAG[n0 & 7] if (n0 & 8) else E2M1_MAG[n0 & 7]) * scale
            v1 = (-E2M1_MAG[n1 & 7] if (n1 & 8) else E2M1_MAG[n1 & 7]) * scale
            out[blk * 32 + 2 * j] = v0
            out[blk * 32 + 2 * j + 1] = v1
    return out


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch=ARCH) as dev:
        yield dev


def test_k3_rmsnorm(kfd):
    rng = np.random.default_rng(1)
    dim = 256
    eps = 1e-5
    x = rng.standard_normal(dim).astype(np.float32)
    w_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, dim))
    w_f64 = bf16_u16_to_f64(w_bf16)

    x64 = x.astype(np.float64)
    ref = x64 / np.sqrt(np.mean(x64**2) + eps) * w_f64

    kbuf = kfd.load_kernel(BIN_DIR / "k_rmsnorm_k3.bin")
    b_y = kfd.alloc(dim * 4)
    b_x = kfd.alloc(dim * 4)
    b_w = kfd.alloc(dim * 2)
    b_x.write_array(x)
    b_w.write_array(w_bf16)

    bx = 64 if ARCH == "gfx950" else 128
    lds = 0 if ARCH == "gfx950" else 16
    ka = struct.pack("<QQQIfII", b_y.va, b_x.va, b_w.va, dim, eps, 0, 0)
    kfd.dispatch(kbuf, ka, grid_x=bx, block_x=bx, lds_bytes=lds)
    got = b_y.read_array(np.float32, dim).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_k3_situ_mul(kfd):
    rng = np.random.default_rng(2)
    N = 256
    beta, lin_beta = 4.0, 25.0
    gate = rng.uniform(-6.0, 6.0, N).astype(np.float32)
    up = rng.uniform(-20.0, 20.0, N).astype(np.float32)

    g64, u64 = gate.astype(np.float64), up.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-g64))
    ref = (beta * np.tanh(g64 / beta) * sig) * (lin_beta * np.tanh(u64 / lin_beta))

    kbuf = kfd.load_kernel(BIN_DIR / "k_situ_mul_k3.bin")
    b_o = kfd.alloc(N * 4)
    b_g = kfd.alloc(N * 4)
    b_u = kfd.alloc(N * 4)
    b_g.write_array(gate)
    b_u.write_array(up)

    ka = struct.pack("<QQQIffI", b_o.va, b_g.va, b_u.va, N, beta, lin_beta, 0)
    kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=0)
    got = b_o.read_array(np.float32, N).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_k3_attn_res(kfd):
    rng = np.random.default_rng(3)
    H, N_blk, eps = 128, 3, 1e-5
    blks = rng.standard_normal((N_blk, H)).astype(np.float32)
    nw_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, H))
    pw_bf16 = f32_to_bf16_u16(rng.uniform(-0.5, 0.5, H))

    v64 = blks.astype(np.float64)
    sw = bf16_u16_to_f64(nw_bf16) * bf16_u16_to_f64(pw_bf16)
    rms = 1.0 / np.sqrt(np.mean(v64**2, axis=-1, keepdims=True) + eps)
    scores = np.sum((v64 * rms) * sw[None, :], axis=-1)
    probs = np.exp(scores - np.max(scores))
    probs /= np.sum(probs)
    ref = probs @ v64

    kbuf = kfd.load_kernel(BIN_DIR / "k_attn_res_k3.bin")
    b_o = kfd.alloc(H * 4)
    b_b = kfd.alloc(N_blk * H * 4)
    b_n = kfd.alloc(H * 2)
    b_p = kfd.alloc(H * 2)
    b_b.write_array(blks.ravel())
    b_n.write_array(nw_bf16)
    b_p.write_array(pw_bf16)

    bx = 64 if ARCH == "gfx950" else 128
    lds = 64 if ARCH == "gfx950" else 128
    ka = struct.pack("<QQQQIIfI", b_o.va, b_b.va, b_n.va, b_p.va, H, N_blk, eps, 0)
    kfd.dispatch(kbuf, ka, grid_x=bx, block_x=bx, lds_bytes=lds)
    got = b_o.read_array(np.float32, H).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_k3_gemv_fp8(kfd):
    rng = np.random.default_rng(4)
    M, K = 8, 256
    # Use valid non-NaN E4M3 bytes (avoid 0x7F/0xFF)
    raw = rng.integers(0, 126, size=(M, K), dtype=np.uint8)
    signs = rng.integers(0, 2, size=(M, K), dtype=np.uint8) << 7
    W_fp8 = (raw | signs).astype(np.uint8)
    S_f32 = rng.uniform(0.1, 2.0, M).astype(np.float32)
    x_f32 = rng.standard_normal(K).astype(np.float32)

    W64 = np.vectorize(e4m3_byte_to_f64)(W_fp8)
    ref = (W64 @ x_f32.astype(np.float64)) * S_f32.astype(np.float64)

    kbuf = kfd.load_kernel(BIN_DIR / "k_gemv_fp8_k3.bin")
    b_y = kfd.alloc(M * 4)
    b_w = kfd.alloc(M * K)
    b_s = kfd.alloc(M * 4)
    b_x = kfd.alloc(K * 4)
    b_w.write_array(W_fp8.ravel())
    b_s.write_array(S_f32)
    b_x.write_array(x_f32)

    ka = struct.pack("<QQQQII", b_y.va, b_w.va, b_s.va, b_x.va, M, K)
    kfd.dispatch(kbuf, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got = b_y.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_k3_gemv_mxfp4(kfd):
    rng = np.random.default_rng(5)
    M, K = 8, 256
    W_fp4 = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    S_e8m0 = rng.integers(123, 131, size=(M, K // 32), dtype=np.uint8)
    x_f32 = rng.standard_normal(K).astype(np.float32)

    ref = np.array(
        [np.dot(decode_mxfp4_row(W_fp4[m], S_e8m0[m]), x_f32.astype(np.float64)) for m in range(M)], dtype=np.float64
    )

    kbuf = kfd.load_kernel(BIN_DIR / "k_gemv_mxfp4_k3.bin")
    b_y = kfd.alloc(M * 4)
    b_w = kfd.alloc(M * (K // 2))
    b_s = kfd.alloc(M * (K // 32))
    b_x = kfd.alloc(K * 4)
    b_w.write_array(W_fp4.ravel())
    b_s.write_array(S_e8m0.ravel())
    b_x.write_array(x_f32)

    ka = struct.pack("<QQQQII", b_y.va, b_w.va, b_s.va, b_x.va, M, K)
    kfd.dispatch(kbuf, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=32)
    got = b_y.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_k3_gemv_bf16(kfd):
    rng = np.random.default_rng(6)
    M, K = 8, 256
    W_bf16 = f32_to_bf16_u16(rng.standard_normal((M, K)))
    x_f32 = rng.standard_normal(K).astype(np.float32)
    ref = bf16_u16_to_f64(W_bf16) @ x_f32.astype(np.float64)

    kbuf = kfd.load_kernel(BIN_DIR / "k_gemv_bf16_k3.bin")
    b_y = kfd.alloc(M * 4)
    b_w = kfd.alloc(M * K * 2)
    b_x = kfd.alloc(K * 4)
    b_w.write_array(W_bf16.ravel())
    b_x.write_array(x_f32)

    ka = struct.pack("<QQQII", b_y.va, b_w.va, b_x.va, M, K)
    kfd.dispatch(kbuf, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got = b_y.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_k3_kda_conv4_silu(kfd):
    rng = np.random.default_rng(7)
    D = 256
    x = rng.standard_normal(D).astype(np.float32)
    st = rng.standard_normal((3, D)).astype(np.float32)
    w = rng.standard_normal((D, 4)).astype(np.float32)

    y_raw = (w[:, 0] * st[0] + w[:, 1] * st[1] + w[:, 2] * st[2] + w[:, 3] * x).astype(np.float64)
    ref = y_raw / (1.0 + np.exp(-y_raw))

    kbuf = kfd.load_kernel(BIN_DIR / "k_kda_conv4_silu_k3.bin")
    b_o = kfd.alloc(D * 4)
    b_x = kfd.alloc(D * 4)
    b_st = kfd.alloc(3 * D * 4)
    b_w = kfd.alloc(D * 4 * 4)
    b_x.write_array(x)
    b_st.write_array(st.ravel())
    b_w.write_array(w.ravel())

    ka = struct.pack("<QQQQII", b_o.va, b_x.va, b_st.va, b_w.va, D, 0)
    kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=0)
    got = b_o.read_array(np.float32, D).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_k3_kda_recurrent(kfd):
    rng = np.random.default_rng(8)
    D = 128
    q = rng.standard_normal(D).astype(np.float32)
    k = rng.standard_normal(D).astype(np.float32)
    v = rng.standard_normal(D).astype(np.float32)
    f = rng.standard_normal(D).astype(np.float32)
    b = np.array([0.3], dtype=np.float32)
    g = rng.standard_normal(D).astype(np.float32)
    A_log = np.array([0.5], dtype=np.float32)
    dt_bias = rng.uniform(-1.0, 1.0, D).astype(np.float32)
    o_norm = rng.uniform(0.5, 1.5, D).astype(np.float32)
    S = rng.standard_normal((D, D)).astype(np.float32) * 0.1

    # FP64 reference
    q64 = q.astype(np.float64) / np.sqrt(np.sum(q.astype(np.float64) ** 2) + 1e-6) / np.sqrt(128.0)
    k64 = k.astype(np.float64) / np.sqrt(np.sum(k.astype(np.float64) ** 2) + 1e-6)
    z = f.astype(np.float64) + dt_bias.astype(np.float64)
    sp = np.log1p(np.exp(z))
    decay = np.exp(np.maximum(-np.exp(float(A_log[0])) * sp, -5.0))
    beta = 1.0 / (1.0 + np.exp(-float(b[0])))
    S_dec = decay[:, None] * S.astype(np.float64)
    kv_pred = k64 @ S_dec
    delta = beta * (v.astype(np.float64) - kv_pred)
    S_new = S_dec + np.outer(k64, delta)
    out_raw = q64 @ S_new
    rms = 1.0 / np.sqrt(np.mean(out_raw**2) + 1e-5)
    sig_g = 1.0 / (1.0 + np.exp(-g.astype(np.float64)))
    ref = out_raw * rms * o_norm.astype(np.float64) * sig_g

    kbuf = kfd.load_kernel(BIN_DIR / "k_kda_recurrent_k3.bin")
    b_o = kfd.alloc(D * 4)
    b_S = kfd.alloc(D * D * 4)
    b_q = kfd.alloc(D * 4)
    b_k = kfd.alloc(D * 4)
    b_v = kfd.alloc(D * 4)
    b_f = kfd.alloc(D * 4)
    b_b = kfd.alloc(4)
    b_g = kfd.alloc(D * 4)
    b_A = kfd.alloc(4)
    b_dt = kfd.alloc(D * 4)
    b_on = kfd.alloc(D * 4)
    b_S.write_array(S.ravel())
    b_q.write_array(q)
    b_k.write_array(k)
    b_v.write_array(v)
    b_f.write_array(f)
    b_b.write_array(b)
    b_g.write_array(g)
    b_A.write_array(A_log)
    b_dt.write_array(dt_bias)
    b_on.write_array(o_norm)

    ka = struct.pack("<11Q", b_o.va, b_S.va, b_q.va, b_k.va, b_v.va, b_f.va, b_b.va, b_g.va, b_A.va, b_dt.va, b_on.va)
    kfd.dispatch(kbuf, ka, grid_x=128, block_x=128, lds_bytes=1568)
    got = b_o.read_array(np.float32, D).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_k3_mla_decode(kfd):
    rng = np.random.default_rng(9)
    H, T, QK, V = 1, 4, 192, 128
    scale = 1.0 / np.sqrt(192.0)
    q = rng.standard_normal((H, QK)).astype(np.float32)
    kc = rng.standard_normal((T, H, QK)).astype(np.float32)
    vc = rng.standard_normal((T, H, V)).astype(np.float32)
    g = rng.standard_normal((H, V)).astype(np.float32)

    scores = np.array([np.dot(q[0].astype(np.float64), kc[t, 0].astype(np.float64)) * scale for t in range(T)])
    probs = np.exp(scores - np.max(scores))
    probs /= np.sum(probs)
    out_att = sum(probs[t] * vc[t, 0].astype(np.float64) for t in range(T))
    ref = out_att / (1.0 + np.exp(-g[0].astype(np.float64)))

    kbuf = kfd.load_kernel(BIN_DIR / "k_mla_decode_k3.bin")
    b_o = kfd.alloc(H * V * 4)
    b_q = kfd.alloc(H * QK * 4)
    b_k = kfd.alloc(T * H * QK * 4)
    b_v = kfd.alloc(T * H * V * 4)
    b_g = kfd.alloc(H * V * 4)
    b_q.write_array(q.ravel())
    b_k.write_array(kc.ravel())
    b_v.write_array(vc.ravel())
    b_g.write_array(g.ravel())

    lds = 8 if ARCH == "gfx950" else 16
    ka = struct.pack("<QQQQQIIfI", b_o.va, b_q.va, b_k.va, b_v.va, b_g.va, H, T, scale, 0)
    kfd.dispatch(kbuf, ka, grid_x=128, block_x=128, lds_bytes=lds)
    got = b_o.read_array(np.float32, V).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_k3_moe_router(kfd):
    rng = np.random.default_rng(10)
    N_exp, top_k = 896, 16
    logits = rng.standard_normal(N_exp).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, N_exp).astype(np.float32)

    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    choice = scores + bias.astype(np.float64)
    ref_idx = np.argsort(-choice)[:top_k]
    ref_w = scores[ref_idx]
    ref_w = ref_w / (np.sum(ref_w) + 1e-20)

    kbuf = kfd.load_kernel(BIN_DIR / "k_moe_router_k3.bin")
    b_i = kfd.alloc(top_k * 4)
    b_w = kfd.alloc(top_k * 4)
    b_l = kfd.alloc(N_exp * 4)
    b_b = kfd.alloc(N_exp * 4)
    b_l.write_array(logits)
    b_b.write_array(bias)

    ka = struct.pack("<QQQQIIfI", b_i.va, b_w.va, b_l.va, b_b.va, N_exp, top_k, 1.0, 0)
    kfd.dispatch(kbuf, ka, grid_x=WAVE, block_x=WAVE, lds_bytes=7168)
    got_idx = b_i.read_array(np.uint32, top_k)
    got_w = b_w.read_array(np.float32, top_k).astype(np.float64)
    assert set(got_idx.tolist()) == set(ref_idx.tolist())
    np.testing.assert_allclose(got_w, ref_w, atol=1e-4, rtol=1e-4)


def test_k3_dspark_markov_and_conf(kfd):
    rng = np.random.default_rng(11)
    V, H, rank = 8, 256, 256
    base = rng.standard_normal(V).astype(np.float32)
    m_emb = f32_to_bf16_u16(rng.standard_normal(rank))
    m_w2 = f32_to_bf16_u16(rng.standard_normal((V, rank)))
    ref_m0 = base.astype(np.float64) + bf16_u16_to_f64(m_w2) @ bf16_u16_to_f64(m_emb)

    kbuf = kfd.load_kernel(BIN_DIR / "k_dspark_markov_conf_k3.bin")
    b_o = kfd.alloc(V * 4)
    b_b = kfd.alloc(V * 4)
    b_e = kfd.alloc(rank * 2)
    b_w = kfd.alloc(V * rank * 2)
    b_b.write_array(base)
    b_e.write_array(m_emb)
    b_w.write_array(m_w2.ravel())

    ka = struct.pack("<QQQQIIfI", b_o.va, b_b.va, b_e.va, b_w.va, V, rank, 0.0, 0)
    kfd.dispatch(kbuf, ka, grid_x=V * WAVE, block_x=WAVE, lds_bytes=0)
    got_m0 = b_o.read_array(np.float32, V).astype(np.float64)
    np.testing.assert_allclose(got_m0, ref_m0, atol=1e-3, rtol=1e-3)

    # Mode 1: Confidence head
    h = rng.standard_normal(H).astype(np.float32)
    cw = f32_to_bf16_u16(rng.standard_normal(H + rank) * 0.05)
    bias = 0.25
    dot = (
        np.dot(h.astype(np.float64), bf16_u16_to_f64(cw[:H]))
        + np.dot(bf16_u16_to_f64(m_emb), bf16_u16_to_f64(cw[H:]))
        + bias
    )
    ref_prob = 1.0 / (1.0 + np.exp(-dot))

    b_c = kfd.alloc(4)
    b_h = kfd.alloc(H * 4)
    b_cw = kfd.alloc((H + rank) * 2)
    b_h.write_array(h)
    b_cw.write_array(cw)

    ka1 = struct.pack("<QQQQIIfI", b_c.va, b_h.va, b_e.va, b_cw.va, H, rank, bias, 1)
    kfd.dispatch(kbuf, ka1, grid_x=WAVE, block_x=WAVE, lds_bytes=0)
    got_prob = float(b_c.read_array(np.float32, 1)[0])
    np.testing.assert_allclose(got_prob, ref_prob, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(ARCH != "gfx1250", reason="gfx1250 multi-GPU & vocab kernels")
def test_k3_gfx1250_allreduce_embed_argmax(kfd):
    rng = np.random.default_rng(12)
    # 1. k_allreduce_8gpu_k3
    N = 256
    srcs = [rng.standard_normal(N).astype(np.float32) for _ in range(8)]
    ref_ar = sum(s.astype(np.float64) for s in srcs)
    kbuf = kfd.load_kernel(BIN_DIR / "k_allreduce_8gpu_k3.bin")
    b_dst = kfd.alloc(N * 4)
    b_srcs = [kfd.alloc(N * 4) for _ in range(8)]
    for b, s in zip(b_srcs, srcs):
        b.write_array(s)
    ka = struct.pack("<9QII", b_dst.va, *[b.va for b in b_srcs], N, 0)
    kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=0)
    got_ar = b_dst.read_array(np.float32, N).astype(np.float64)
    np.testing.assert_allclose(got_ar, ref_ar, atol=1e-4, rtol=1e-4)

    # 2. k_embed_lookup_k3
    V, H, tok = 16, 256, 7
    emb = f32_to_bf16_u16(rng.standard_normal((V, H)))
    ref_emb = bf16_u16_to_f64(emb[tok])
    kbuf = kfd.load_kernel(BIN_DIR / "k_embed_lookup_k3.bin")
    b_o = kfd.alloc(H * 4)
    b_e = kfd.alloc(V * H * 2)
    b_e.write_array(emb.ravel())
    ka = struct.pack("<QQIIQ", b_o.va, b_e.va, tok, H, 0)
    kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=0)
    got_emb = b_o.read_array(np.float32, H).astype(np.float64)
    np.testing.assert_allclose(got_emb, ref_emb, atol=1e-6, rtol=1e-6)

    # 3. k_lmhead_argmax_k3
    logits = rng.standard_normal(512).astype(np.float32)
    base_tok = 20480
    ref_tok = base_tok + int(np.argmax(logits))
    ref_val = float(np.max(logits))
    kbuf = kfd.load_kernel(BIN_DIR / "k_lmhead_argmax_k3.bin")
    b_t = kfd.alloc(4)
    b_v = kfd.alloc(4)
    b_l = kfd.alloc(512 * 4)
    b_l.write_array(logits)
    ka = struct.pack("<QQQII", b_t.va, b_v.va, b_l.va, 512, base_tok)
    kfd.dispatch(kbuf, ka, grid_x=32, block_x=32, lds_bytes=256)
    got_tok = int(b_t.read_array(np.uint32, 1)[0])
    got_val = float(b_v.read_array(np.float32, 1)[0])
    assert got_tok == ref_tok
    np.testing.assert_allclose(got_val, ref_val, atol=1e-6)
