# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mirage ROCjitsu tests for BF16 head, parallel argmax, GemmaRMSNorm, embed, and F32 GEMV."""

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


def test_rocjitsu_test_skips_without_mirage(monkeypatch):
    """Ensure the ROCjitsu test skips outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        test_head_argmax_rmsnorm_embed_gemv_rocjitsu()


def test_head_argmax_rmsnorm_embed_gemv_rocjitsu():
    """Verify compacted BF16 LM head (vs independent NumPy FP32 reference and single-row kernel,
    with NaN-skipping), parallel argmax (tie-breaking), GemmaRMSNorm, F32 router GEMV, and BF16 embed."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    rng = np.random.default_rng(202603)
    M_pad = 48
    with RocjitsuKFD() as kfd:
        # 1. Compacted BF16 LM head + parallel argmax (skips NaN-poisoned non-head rows)
        k_lm_t4 = kfd.load_kernel(T4_BUILD / "k_head_bf16_t4.bin")
        k_lm_1 = kfd.load_kernel(BUILD / "k_head_bf16.bin")
        k_am = kfd.load_kernel(BUILD / "k_argmax_parallel.bin")

        M_vocab, K_lm, vocab_off = 64, 512, 50016
        head_rows = list(range(8)) + [8] + list(range(16, 24))
        n_head = len(head_rows)
        h_shift = 0
        while (16 << h_shift) < n_head:
            h_shift += 1

        x_lm = np.full((M_pad, 6144), 0x7FC0, dtype=np.uint16)
        for r in head_rows:
            x_lm[r, :K_lm] = _f32_to_bf16(rng.standard_normal(K_lm).astype(np.float32) * 0.25)
        w_lm = _f32_to_bf16(rng.standard_normal((M_vocab, K_lm)).astype(np.float32) * 0.25)
        gather_bytes = b"".join(struct.pack("<IIII", r, i % 4, i % 8, 1) for i, r in enumerate(head_rows))

        b_y_t4 = kfd.alloc(n_head * M_vocab * 4)
        b_w_lm, b_x_lm = kfd.alloc(w_lm.nbytes), kfd.alloc(x_lm.nbytes)
        b_gath = kfd.alloc(len(gather_bytes))
        b_av, b_ai = kfd.alloc(n_head * 4), kfd.alloc(n_head * 4)
        b_w_lm.write_bytes(w_lm.tobytes())
        b_x_lm.write_bytes(x_lm.tobytes())
        b_gath.write_bytes(gather_bytes)

        ka_lm = struct.pack("<QQQIIQII", b_y_t4.va, b_w_lm.va, b_x_lm.va, M_vocab, K_lm, b_gath.va, n_head, h_shift)
        kfd.dispatch(k_lm_t4, ka_lm, grid_x=(M_vocab // 16) * (1 << h_shift) * 32, block_x=32, lds_bytes=0)
        ka_am = struct.pack("<QQQII", b_av.va, b_ai.va, b_y_t4.va, M_vocab, vocab_off)
        kfd.dispatch(k_am, ka_am, grid_x=n_head * 512, block_x=512, lds_bytes=4096)

        got_logits = np.frombuffer(b_y_t4.read_bytes(n_head * M_vocab * 4), dtype=np.float32).reshape(n_head, M_vocab)
        got_vals = np.frombuffer(b_av.read_bytes(n_head * 4), dtype=np.float32)
        got_idxs = np.frombuffer(b_ai.read_bytes(n_head * 4), dtype=np.uint32)
        assert not np.any(np.isnan(got_logits))

        # Independent NumPy FP32 reference check with tolerance (WMMA BF16 accumulation)
        x_sel_f32 = _bf16_to_f32(x_lm[head_rows, :K_lm])
        w_lm_f32 = _bf16_to_f32(w_lm)
        ref_np = x_sel_f32 @ w_lm_f32.T
        np.testing.assert_allclose(got_logits, ref_np, rtol=0.0, atol=1e-3)
        np.testing.assert_array_equal(got_idxs, vocab_off + np.argmax(ref_np, axis=1).astype(np.uint32))

        b_y_1, b_av_1, b_ai_1 = kfd.alloc(M_vocab * 4), kfd.alloc(4), kfd.alloc(4)
        for h_idx, src_row in enumerate(head_rows):
            ka_lm1 = struct.pack("<QQQII", b_y_1.va, b_w_lm.va, b_x_lm.va + src_row * 6144 * 2, M_vocab, K_lm)
            kfd.dispatch(k_lm_1, ka_lm1, grid_x=(M_vocab // 16) * 32, block_x=32, lds_bytes=0)
            ka_am1 = struct.pack("<QQQII", b_av_1.va, b_ai_1.va, b_y_1.va, M_vocab, vocab_off)
            kfd.dispatch(k_am, ka_am1, grid_x=512, block_x=512, lds_bytes=4096)
            ref_l = np.frombuffer(b_y_1.read_bytes(M_vocab * 4), dtype=np.float32)
            ref_v = np.frombuffer(b_av_1.read_bytes(4), dtype=np.float32)[0]
            ref_i = np.frombuffer(b_ai_1.read_bytes(4), dtype=np.uint32)[0]
            np.testing.assert_array_equal(got_logits[h_idx].view(np.uint32), ref_l.view(np.uint32))
            assert got_vals[h_idx].view(np.uint32) == ref_v.view(np.uint32)
            assert got_idxs[h_idx] == ref_i

        # Parallel argmax deterministic lowest-index tie-break check
        tie_logits = np.full(M_vocab, -5.0, dtype=np.float32)
        tie_logits[9] = 4.25
        tie_logits[41] = 4.25
        b_y_1.write_bytes(tie_logits.tobytes())
        kfd.dispatch(k_am, ka_am1, grid_x=512, block_x=512, lds_bytes=4096)
        assert np.frombuffer(b_ai_1.read_bytes(4), dtype=np.uint32)[0] == vocab_off + 9

        # 2. Zero-centered GemmaRMSNorm (variable-M vs single-row)
        k_rn_t4 = kfd.load_kernel(T4_BUILD / "k_rmsnorm_gemma_t4.bin")
        k_rn_1 = kfd.load_kernel(BUILD / "k_rmsnorm_gemma_bf16.bin")
        dim_rn = 1024
        x_rn = rng.standard_normal((M_pad, 6144)).astype(np.float32)
        w_rn = _f32_to_bf16(rng.standard_normal(dim_rn).astype(np.float32) * 0.25)
        b_rn_y = kfd.alloc(M_pad * 6144 * 2)
        b_rn_y1 = kfd.alloc(dim_rn * 2)
        b_rn_x, b_rn_w = kfd.alloc(x_rn.nbytes), kfd.alloc(w_rn.nbytes)
        b_rn_x.write_bytes(x_rn.tobytes())
        b_rn_w.write_bytes(w_rn.tobytes())
        eps_u32 = 0x358637BD
        ka_rn_t4 = struct.pack("<QQQIIII", b_rn_y.va, b_rn_x.va, b_rn_w.va, dim_rn, eps_u32, M_pad, 0)
        kfd.dispatch(k_rn_t4, ka_rn_t4, grid_x=M_pad * 256, block_x=256, lds_bytes=32)
        got_rn = np.frombuffer(b_rn_y.read_bytes(M_pad * 6144 * 2), dtype=np.uint16).reshape(M_pad, 6144)[:, :dim_rn]
        for r in (0, 15, 31, 47):
            ka_rn1 = struct.pack("<QQQII", b_rn_y1.va, b_rn_x.va + r * 6144 * 4, b_rn_w.va, dim_rn, eps_u32)
            kfd.dispatch(k_rn_1, ka_rn1, grid_x=256, block_x=256, lds_bytes=32)
            ref_r = np.frombuffer(b_rn_y1.read_bytes(dim_rn * 2), dtype=np.uint16)
            np.testing.assert_array_equal(got_rn[r], ref_r)

        # 3. F32 router GEMV (variable-M vs single-row)
        k_gf_t4 = kfd.load_kernel(T4_BUILD / "k_gemv_f32_t4.bin")
        k_gf_1 = kfd.load_kernel(BUILD / "k_gemv_f32_bf16.bin")
        M_exp, K_f = 16, 2048
        w_f32 = rng.standard_normal((M_exp, K_f)).astype(np.float32) * 0.2
        x_f = np.zeros((M_pad, 6144), dtype=np.uint16)
        x_f[:, :K_f] = _f32_to_bf16(rng.standard_normal((M_pad, K_f)).astype(np.float32) * 0.25)
        b_yf48, b_yf1 = kfd.alloc(M_pad * 128 * 4), kfd.alloc(128 * 4)
        b_wf, b_xf = kfd.alloc(w_f32.nbytes), kfd.alloc(x_f.nbytes)
        b_wf.write_bytes(w_f32.tobytes())
        b_xf.write_bytes(x_f.tobytes())
        ka_gf48 = struct.pack("<QQQIIII", b_yf48.va, b_wf.va, b_xf.va, M_exp, K_f, M_pad, 0)
        kfd.dispatch(k_gf_t4, ka_gf48, grid_x=M_exp * (M_pad // 8) * 256, block_x=256, lds_bytes=256)
        got_gf = np.frombuffer(b_yf48.read_bytes(M_pad * 128 * 4), dtype=np.uint32).reshape(M_pad, 128)[:, :M_exp]
        for r in (0, 19, 47):
            ka_gf1 = struct.pack("<QQQII", b_yf1.va, b_wf.va, b_xf.va + r * 6144 * 2, M_exp, K_f)
            kfd.dispatch(k_gf_1, ka_gf1, grid_x=M_exp * 256, block_x=256, lds_bytes=256)
            ref_gf = np.frombuffer(b_yf1.read_bytes(M_exp * 4), dtype=np.uint32)
            np.testing.assert_array_equal(got_gf[r], ref_gf)

        # 4. Variable-M BF16 embed lookup
        k_emb_t4 = kfd.load_kernel(T4_BUILD / "k_embed_bf16_t4.bin")
        V_emb, H_emb = 64, 512
        emb_tbl = _f32_to_bf16(rng.standard_normal((V_emb, H_emb)).astype(np.float32) * 0.5)
        tok_ids = rng.integers(0, V_emb, size=M_pad, dtype=np.uint32)
        b_etbl = kfd.alloc(emb_tbl.nbytes)
        b_tids = kfd.alloc(tok_ids.nbytes)
        b_ey = kfd.alloc(M_pad * H_emb * 4)
        b_etbl.write_bytes(emb_tbl.tobytes())
        b_tids.write_bytes(tok_ids.tobytes())
        ka_emb = struct.pack("<QQQII", b_ey.va, b_etbl.va, b_tids.va, M_pad, H_emb)
        kfd.dispatch(k_emb_t4, ka_emb, grid_x=M_pad * (H_emb // 256) * 64, block_x=64, lds_bytes=0)
        got_e = np.frombuffer(b_ey.read_bytes(M_pad * H_emb * 4), dtype=np.float32).reshape(M_pad, H_emb)
        ref_e = (emb_tbl[tok_ids].astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(got_e.view(np.uint32), ref_e.view(np.uint32))
