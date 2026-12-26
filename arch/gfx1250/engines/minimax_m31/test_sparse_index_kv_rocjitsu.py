# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mirage ROCjitsu tests for QK-norm/RoPE/KV, KV CoW copy, WMMA index score, and top-15 index selection."""

import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
T4_BUILD = BUILD / "t4"


def _f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _ref_rmsnorm_rope(x_bf16: np.ndarray, w_bf16: np.ndarray, pos: int, inv_freq: np.ndarray) -> np.ndarray:
    x = _bf16_to_f32(x_bf16).astype(np.float64)
    w = _bf16_to_f32(w_bf16).astype(np.float64)
    rms = np.sqrt(np.mean(x * x) + 1e-6)
    y = (x / rms) * (1.0 + w)
    ang = float(pos) * inv_freq.astype(np.float64)
    c, s = np.cos(ang), np.sin(ang)
    out = y.copy()
    out[:32] = y[:32] * c - y[32:64] * s
    out[32:64] = y[:32] * s + y[32:64] * c
    return out.astype(np.float32)


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure all ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    for fn in (
        test_qk_norm_rope_kv_paged_high_pos_and_slot_guard,
        test_kv_cow_copy_multilayer_exact,
        test_index_score_wmma_and_topk_paged,
    ):
        with pytest.raises(pytest.skip.Exception):
            fn()


def test_qk_norm_rope_kv_paged_high_pos_and_slot_guard():
    """Verify paged k_qk_norm_rope_kv_t4.bin at high position (131073 -> logical block 1024)
    with fused index Q/K, shuffled physical pages, and inactive seq_slot == -1 early exit."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    kpath = T4_BUILD / "k_qk_norm_rope_kv_t4.bin"
    assert kpath.exists(), f"Missing {kpath}; build sparse-index-kernels first"

    rng = np.random.default_rng(30101)
    n_q, n_kv, d = 16, 1, 128
    row_elems = 6144
    M_pad = 3
    bt_stride = 1028
    n_phys_pages = 6
    phys_page = 4
    high_pos = 131073  # logical block 1024, offset 1
    inv_freq = (10_000_000.0 ** (-2.0 * np.arange(32, dtype=np.float64) / 64.0)).astype(np.float32)

    q_in = _f32_to_bf16(rng.standard_normal((M_pad, row_elems)).astype(np.float32) * 0.25)
    k_in = _f32_to_bf16(rng.standard_normal((M_pad, row_elems)).astype(np.float32) * 0.25)
    v_in = _f32_to_bf16(rng.standard_normal((M_pad, row_elems)).astype(np.float32) * 0.25)
    iq_in = _f32_to_bf16(rng.standard_normal((M_pad, row_elems)).astype(np.float32) * 0.25)
    ik_in = _f32_to_bf16(rng.standard_normal((M_pad, row_elems)).astype(np.float32) * 0.25)
    # Poison inactive padded row 2 so any unintended write is caught immediately.
    q_in[2, :] = 0xBEEF
    iq_in[2, :] = 0xCAFE

    qn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)
    kn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)
    iqn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)
    ikn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)

    bt = np.full((2, bt_stride), 0, dtype=np.uint32)
    bt[0, 0] = 2
    bt[1, high_pos >> 7] = phys_page

    # Row 0: seq 0 at pos 5 -> phys page 2, off 5
    # Row 1: seq 1 at pos 131073 -> phys page 4, off 1
    # Row 2: padded seq_slot = -1 (must not modify q_in[2], iq_in[2], or KV caches)
    meta = np.array(
        [
            [5, 0, 0, 1],
            [high_pos, 1, high_pos >> 7, 1],
            [0xFFFFFFFF, 0xFFFFFFFF, 0, 1],
        ],
        dtype=np.uint32,
    )

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        kern = kfd.load_kernel(kpath)
        b_q = kfd.alloc(q_in.nbytes)
        b_q.write_array(q_in)
        b_k = kfd.alloc(k_in.nbytes)
        b_k.write_array(k_in)
        b_v = kfd.alloc(v_in.nbytes)
        b_v.write_array(v_in)
        b_iq = kfd.alloc(iq_in.nbytes)
        b_iq.write_array(iq_in)
        b_ik = kfd.alloc(ik_in.nbytes)
        b_ik.write_array(ik_in)

        cache_shape = (n_phys_pages * 128, d)
        b_kc_k = kfd.alloc(n_phys_pages * 128 * d * 2)
        b_kc_k.write_array(np.full(cache_shape, 0xDEAD, dtype=np.uint16))
        b_kc_v = kfd.alloc(n_phys_pages * 128 * d * 2)
        b_kc_v.write_array(np.full(cache_shape, 0xDEAD, dtype=np.uint16))
        b_kc_ik = kfd.alloc(n_phys_pages * 128 * d * 2)
        b_kc_ik.write_array(np.full(cache_shape, 0xDEAD, dtype=np.uint16))

        b_qn = kfd.alloc(qn_w.nbytes)
        b_qn.write_array(qn_w)
        b_kn = kfd.alloc(kn_w.nbytes)
        b_kn.write_array(kn_w)
        b_iqn = kfd.alloc(iqn_w.nbytes)
        b_iqn.write_array(iqn_w)
        b_ikn = kfd.alloc(ikn_w.nbytes)
        b_ikn.write_array(ikn_w)
        b_meta = kfd.alloc(meta.nbytes)
        b_meta.write_array(meta)
        b_bt = kfd.alloc(bt.nbytes)
        b_bt.write_array(bt)

        ka = (
            struct.pack(
                "<7Q4I8x",
                b_q.va,
                b_k.va,
                b_v.va,
                b_kc_k.va,
                b_kc_v.va,
                b_qn.va,
                b_kn.va,
                0,
                n_q,
                n_kv,
                1,
            )
            + inv_freq.tobytes()
            + struct.pack("<5Q", b_iq.va, b_ik.va, b_kc_ik.va, b_iqn.va, b_ikn.va)
            + struct.pack("<QQII", b_meta.va, b_bt.va, M_pad, bt_stride)
        )
        assert len(ka) == 272
        kfd.dispatch(kern, ka, grid_x=M_pad * (n_q + 2 * n_kv + 2) * 32, block_x=32, lds_bytes=0)

        got_q = b_q.read_array(np.uint16, q_in.shape)
        got_iq = b_iq.read_array(np.uint16, iq_in.shape)
        got_k = b_kc_k.read_array(np.uint16, cache_shape)
        got_v = b_kc_v.read_array(np.uint16, cache_shape)
        got_ik = b_kc_ik.read_array(np.uint16, cache_shape)

    # Check active rows against FP64/FP32 reference.
    for row, pos, phys_pos in ((0, 5, 2 * 128 + 5), (1, high_pos, phys_page * 128 + 1)):
        for h in range(n_q):
            ref_q = _ref_rmsnorm_rope(q_in[row, h * d : (h + 1) * d], qn_w, pos, inv_freq)
            np.testing.assert_allclose(_bf16_to_f32(got_q[row, h * d : (h + 1) * d]), ref_q, atol=2e-2, rtol=2e-2)
        ref_k = _ref_rmsnorm_rope(k_in[row, :d], kn_w, pos, inv_freq)
        np.testing.assert_allclose(_bf16_to_f32(got_k[phys_pos]), ref_k, atol=2e-2, rtol=2e-2)
        np.testing.assert_array_equal(got_v[phys_pos], v_in[row, :d])
        ref_iq = _ref_rmsnorm_rope(iq_in[row, :d], iqn_w, pos, inv_freq)
        np.testing.assert_allclose(_bf16_to_f32(got_iq[row, :d]), ref_iq, atol=2e-2, rtol=2e-2)
        ref_ik = _ref_rmsnorm_rope(ik_in[row, :d], ikn_w, pos, inv_freq)
        np.testing.assert_allclose(_bf16_to_f32(got_ik[phys_pos]), ref_ik, atol=2e-2, rtol=2e-2)

    # Padded row and untouched pages stay completely intact.
    assert np.all(got_q[2] == 0xBEEF)
    assert np.all(got_iq[2] == 0xCAFE)
    assert np.all(got_k[:128] == 0xDEAD)
    assert np.all(got_v[:128] == 0xDEAD)
    assert np.all(got_ik[:128] == 0xDEAD)


def test_kv_cow_copy_multilayer_exact():
    """Verify k_kv_cow_copy.bin copies partial pages (n_tokens=1..127) across layers bit-identically
    and leaves untouched tokens and neighbor pages unmodified."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    kpath = BUILD / "k_kv_cow_copy.bin"
    assert kpath.exists(), f"Missing {kpath}; build sparse-index-kernels first"

    rng = np.random.default_rng(30102)
    n_layers, n_pages, page_toks, d = 4, 5, 128, 128
    layer_stride_b = n_pages * page_toks * d * 2
    shape = (n_layers, n_pages, page_toks, d)

    k_buf = rng.integers(0, 65536, size=shape, dtype=np.uint16)
    v_buf = rng.integers(0, 65536, size=shape, dtype=np.uint16)
    ik_buf = rng.integers(0, 65536, size=shape, dtype=np.uint16)
    # Mark dst pages with distinct sentinels so any out-of-range copy fails immediately.
    k_buf[:, 3] = 0xA1A1
    v_buf[:, 3] = 0xB2B2
    ik_buf[:, 3] = 0xC3C3
    k_buf[:, 4] = 0xD4D4
    v_buf[:, 4] = 0xE5E5
    ik_buf[:, 4] = 0xF6F6

    # Op 0: page 1 -> page 3 (37 tokens); Op 1: page 2 -> page 4 (1 token)
    ops = np.array([[1, 3, 37, 0], [2, 4, 1, 1]], dtype=np.uint32)

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        kern = kfd.load_kernel(kpath)
        bk = kfd.alloc(k_buf.nbytes)
        bk.write_array(k_buf)
        bv = kfd.alloc(v_buf.nbytes)
        bv.write_array(v_buf)
        bik = kfd.alloc(ik_buf.nbytes)
        bik.write_array(ik_buf)
        bops = kfd.alloc(ops.nbytes)
        bops.write_array(ops)

        ka = struct.pack("<5QII", bk.va, bv.va, bik.va, bops.va, layer_stride_b, len(ops), n_layers)
        kfd.dispatch(kern, ka, grid_x=len(ops) * n_layers * 32, block_x=32, lds_bytes=0)

        got_k = bk.read_array(np.uint16, shape)
        got_v = bv.read_array(np.uint16, shape)
        got_ik = bik.read_array(np.uint16, shape)

    for src, dst, n_tok, _ in ops:
        np.testing.assert_array_equal(got_k[:, dst, :n_tok], k_buf[:, src, :n_tok])
        np.testing.assert_array_equal(got_v[:, dst, :n_tok], v_buf[:, src, :n_tok])
        np.testing.assert_array_equal(got_ik[:, dst, :n_tok], ik_buf[:, src, :n_tok])
        np.testing.assert_array_equal(got_k[:, dst, n_tok:], k_buf[:, dst, n_tok:])
        np.testing.assert_array_equal(got_v[:, dst, n_tok:], v_buf[:, dst, n_tok:])
        np.testing.assert_array_equal(got_ik[:, dst, n_tok:], ik_buf[:, dst, n_tok:])


def test_index_score_wmma_and_topk_paged():
    """Verify k_index_score_t4.bin (WMMA block-max scoring over shuffled physical pages) and
    k_index_topk_chunk.bin (exact top-15 descending score / ascending block-ID tie-breaking +
    seq_slot == -1 early-exit guard) against an independent NumPy reference."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    ks_path = T4_BUILD / "k_index_score_t4.bin"
    kt_path = BUILD / "k_index_topk_chunk.bin"
    assert ks_path.exists() and kt_path.exists(), "Build sparse-index-kernels first"

    rng = np.random.default_rng(30103)
    n_blocks = 20
    n_phys = 24
    d = 128
    iq_stride_elems = 6144
    score_stride = 8192
    M = 4  # rows 0..2 active (seq 0), row 3 inactive padded (seq_slot == -1)

    iq = _f32_to_bf16(rng.standard_normal((M, iq_stride_elems)).astype(np.float32) * 0.25)
    ik = _f32_to_bf16(rng.standard_normal((n_phys, 128, d)).astype(np.float32) * 0.25)
    # Shuffled page mapping for seq 0.
    perm = rng.permutation(n_phys)[:n_blocks].astype(np.uint32)
    bt_stride = 32
    bt = np.zeros((1, bt_stride), dtype=np.uint32)
    bt[0, :n_blocks] = perm

    meta = np.array(
        [
            [n_blocks * 128 + 0, 0, n_blocks, 1],
            [n_blocks * 128 + 1, 0, n_blocks, 1],
            [n_blocks * 128 + 2, 0, n_blocks, 1],
            [0xFFFFFFFF, 0xFFFFFFFF, 0, 1],
        ],
        dtype=np.uint32,
    )
    tile_descs = np.array([[0, 3, 0, n_blocks]], dtype=np.uint32)

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_score = kfd.load_kernel(ks_path)
        k_topk = kfd.load_kernel(kt_path)

        b_iq = kfd.alloc(iq.nbytes)
        b_iq.write_array(iq)
        b_ik = kfd.alloc(ik.nbytes)
        b_ik.write_array(ik)
        b_scores = kfd.alloc(M * score_stride * 4)
        b_scores.write_array(np.full((M, score_stride), -999.0, dtype=np.float32))
        b_meta = kfd.alloc(meta.nbytes)
        b_meta.write_array(meta)
        b_bt = kfd.alloc(bt.nbytes)
        b_bt.write_array(bt)
        b_td = kfd.alloc(tile_descs.nbytes)
        b_td.write_array(tile_descs)

        ka_score = struct.pack(
            "<5Q5I4xQ",
            b_iq.va,
            b_ik.va,
            b_scores.va,
            b_meta.va,
            b_bt.va,
            1,
            iq_stride_elems * 2,
            score_stride * 4,
            n_blocks,
            bt_stride,
            b_td.va,
        )
        assert len(ka_score) == 72
        kfd.dispatch(k_score, ka_score, grid_x=n_blocks * 256, block_x=256, lds_bytes=512)
        got_scores = b_scores.read_array(np.float32, (M, score_stride))

        # Reference check for WMMA block-max scores on active rows.
        iq_f = _bf16_to_f32(iq[:3, :d])
        ik_f = _bf16_to_f32(ik[perm])  # [n_blocks, 128, 128]
        for r in range(3):
            ref = np.max(np.einsum("d,bkd->bk", iq_f[r], ik_f), axis=1)
            np.testing.assert_allclose(got_scores[r, :n_blocks], ref, atol=2e-4, rtol=1e-4)
        assert np.all(got_scores[3, :n_blocks] == -999.0)

        # Inject exact ties on row 0 to test deterministic ascending block-ID tie-breaking.
        tie_scores = got_scores.copy()
        tie_scores[0, 3] = 50.0
        tie_scores[0, 11] = 50.0
        tie_scores[0, 17] = 50.0
        b_scores.write_array(tie_scores)

        b_blocks = kfd.alloc(M * 16 * 4)
        b_blocks.write_array(np.full((M, 16), 0xCAFEBABE, dtype=np.uint32))
        ka_topk = struct.pack("<QQQII", b_blocks.va, b_scores.va, b_meta.va, M, score_stride * 4)
        kfd.dispatch(k_topk, ka_topk, grid_x=M * 512, block_x=512, lds_bytes=29696)
        got_blocks = b_blocks.read_array(np.uint32, (M, 16))

    for r in range(3):
        expected_top15 = sorted(range(n_blocks), key=lambda b: (-float(tie_scores[r, b]), b))[:15]
        assert got_blocks[r, :15].tolist() == expected_top15
        assert int(got_blocks[r, 15]) == n_blocks
    assert np.all(got_blocks[3] == 0xCAFEBABE)
