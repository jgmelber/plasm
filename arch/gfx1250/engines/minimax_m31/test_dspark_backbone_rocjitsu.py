# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mirage ROCjitsu tests for DSpark draft backbone kernels:
- k_aux_capture_bf16 (FP32 -> BF16 RNE ring capture + seq_slot == -1 guard)
- k_dspark_fc_bf16 (BF16 WMMA FC GEMM, contiguous & indirect row pointers)
- k_dspark_rope_ring (GemmaRMSNorm + partial NeoX RoPE + ring KV update & query prep)
- k_dspark_attn_4096 + k_dspark_attn_merge (non-causal 4096-window split-KV GQA + merge)
"""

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


def _pack_fc_ka(y_ptr, w_ptr, x_ptr, M, N, K, y_stride_b, w_stride_b, x_stride_b, flags):
    return struct.pack(
        "<QQQIIIIIIIQQ",
        y_ptr,
        w_ptr,
        x_ptr,
        M,
        N,
        K,
        y_stride_b,
        w_stride_b,
        x_stride_b,
        flags,
        0,
        0,
    )


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure all DSpark backbone ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    for fn in (
        test_aux_capture_bf16_paged_and_slot_guard,
        lambda: test_dspark_fc_indirect_and_reference(1, 128, 160),
        test_dspark_rope_ring_ctx_and_query,
        test_dspark_attn_split32_merge_and_reference,
    ):
        with pytest.raises(pytest.skip.Exception):
            fn()


def test_aux_capture_bf16_paged_and_slot_guard():
    """Verify k_aux_capture_t4.bin converts FP32 hidden rows to BF16 RNE into per-slot wrapped
    aux rings and skips inactive padded rows (seq_slot == -1)."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    kpath = T4_BUILD / "k_aux_capture_t4.bin"
    assert kpath.exists(), f"Missing {kpath}; build dspark-backbone-kernels first"

    rng = np.random.default_rng(50101)
    dim = 6144
    n_taps = 5
    tap_idx = 2
    ring_slots = 16
    ring_mask = ring_slots - 1
    dst_row_bytes = n_taps * dim * 2
    aux_ring_stride_b = ring_slots * dst_row_bytes
    M_pad = 3
    n_slots = 2

    src = rng.standard_normal((M_pad, dim)).astype(np.float32) * 0.5
    # Row 0 -> seq 0 pos 19 (wraps to slot 3); Row 1 -> seq 1 pos 5; Row 2 -> inactive (-1)
    meta = np.array(
        [
            [19, 0, 0, 1],
            [5, 1, 0, 1],
            [0xFFFFFFFF, 0xFFFFFFFF, 0, 1],
        ],
        dtype=np.uint32,
    )

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        kern = kfd.load_kernel(kpath)
        b_src = kfd.alloc(src.nbytes)
        b_src.write_array(src)
        b_meta = kfd.alloc(meta.nbytes)
        b_meta.write_array(meta)
        ring_shape = (n_slots, ring_slots, n_taps, dim)
        b_dst = kfd.alloc(n_slots * aux_ring_stride_b)
        b_dst.write_array(np.full(ring_shape, 0xA5A5, dtype=np.uint16))

        ka = struct.pack(
            "<QQIIIIQII",
            b_dst.va + tap_idx * dim * 2,
            b_src.va,
            dim,
            dst_row_bytes,
            0,
            ring_mask,
            b_meta.va,
            M_pad,
            aux_ring_stride_b,
        )
        assert len(ka) == 48
        kfd.dispatch(kern, ka, grid_x=M_pad * (dim // 256) * 64, block_x=64, lds_bytes=0)
        got = b_dst.read_array(np.uint16, ring_shape)

    np.testing.assert_array_equal(got[0, 19 & ring_mask, tap_idx], _f32_to_bf16(src[0]))
    np.testing.assert_array_equal(got[1, 5 & ring_mask, tap_idx], _f32_to_bf16(src[1]))
    # Untouched taps and slots remain intact.
    assert np.all(got[0, 19 & ring_mask, 0] == 0xA5A5)
    assert np.all(got[0, 0, tap_idx] == 0xA5A5)


@pytest.mark.parametrize("M,N,K", [(1, 128, 160), (5, 192, 320), (19, 256, 320)])
def test_dspark_fc_indirect_and_reference(M, N, K):
    """Verify k_dspark_fc_bf16_t4.bin indirect row-pointer batching (flags=3) across mixed slots
    and ring wrap matches an independent NumPy FP32 GEMM reference and is bit-identical to
    contiguous single-sequence k_dspark_fc_bf16.bin."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    fc_base_path = BUILD / "k_dspark_fc_bf16.bin"
    fc_t4_path = T4_BUILD / "k_dspark_fc_bf16_t4.bin"
    assert fc_base_path.exists() and fc_t4_path.exists()

    rng = np.random.default_rng(1000 + M * 17 + N)
    n_slots = 4
    ring_cap = 16
    aux_rings = _f32_to_bf16(rng.standard_normal((n_slots, ring_cap, K)).astype(np.float32) * 0.2)
    w_bf16 = _f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32) * 0.2)

    row_coords = [(int(rng.integers(0, n_slots)), int(rng.integers(0, ring_cap))) for _ in range(M)]
    x_contig = np.stack([aux_rings[s, p] for (s, p) in row_coords], axis=0).copy()
    ref_f32 = _bf16_to_f32(x_contig) @ _bf16_to_f32(w_bf16).T

    row_stride_b = K * 2
    ring_stride_b = ring_cap * row_stride_b
    y_stride_b = N * 4
    n_mtiles = (M + 15) >> 4
    n_ntiles = (N + 63) >> 6
    grid_x = n_ntiles * n_mtiles * 128

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_base = kfd.load_kernel(fc_base_path)
        k_t4 = kfd.load_kernel(fc_t4_path)

        b_aux = kfd.alloc(aux_rings.nbytes)
        b_aux.write_bytes(aux_rings.tobytes())
        b_x = kfd.alloc(x_contig.nbytes)
        b_x.write_bytes(x_contig.tobytes())
        b_w = kfd.alloc(w_bf16.nbytes)
        b_w.write_bytes(w_bf16.tobytes())

        ptrs = np.array(
            [b_aux.va + s * ring_stride_b + p * row_stride_b for (s, p) in row_coords],
            dtype=np.uint64,
        )
        b_ptrs = kfd.alloc(max(64, ptrs.nbytes))
        b_ptrs.write_bytes(ptrs.tobytes())

        b_y_base = kfd.alloc(M * y_stride_b)
        b_y_t4_c = kfd.alloc(M * y_stride_b)
        b_y_t4_i = kfd.alloc(M * y_stride_b)

        ka_base = _pack_fc_ka(b_y_base.va, b_w.va, b_x.va, M, N, K, y_stride_b, row_stride_b, row_stride_b, 1)
        ka_t4_c = _pack_fc_ka(b_y_t4_c.va, b_w.va, b_x.va, M, N, K, y_stride_b, row_stride_b, row_stride_b, 1)
        ka_t4_i = _pack_fc_ka(b_y_t4_i.va, b_w.va, b_ptrs.va, M, N, K, y_stride_b, row_stride_b, row_stride_b, 3)

        kfd.dispatch(k_base, ka_base, grid_x=grid_x, block_x=128, lds_bytes=0)
        kfd.dispatch(k_t4, ka_t4_c, grid_x=grid_x, block_x=128, lds_bytes=0)
        kfd.dispatch(k_t4, ka_t4_i, grid_x=grid_x, block_x=128, lds_bytes=0)

        y_base = np.frombuffer(b_y_base.read_bytes(M * y_stride_b), dtype=np.uint32)
        y_t4_c = np.frombuffer(b_y_t4_c.read_bytes(M * y_stride_b), dtype=np.uint32)
        y_t4_i = np.frombuffer(b_y_t4_i.read_bytes(M * y_stride_b), dtype=np.uint32)

    assert np.array_equal(y_base, y_t4_c)
    assert np.array_equal(y_base, y_t4_i)
    np.testing.assert_allclose(y_t4_i.view(np.float32).reshape(M, N), ref_f32, atol=2e-3, rtol=2e-3)


def test_dspark_rope_ring_ctx_and_query():
    """Verify k_dspark_rope_ring.bin in context KV ring-wrap mode (flags=0) and query Q+K prep
    mode (flags=1) against an independent NumPy GemmaRMSNorm + partial NeoX RoPE reference."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    kpath = BUILD / "k_dspark_rope_ring.bin"
    assert kpath.exists(), f"Missing {kpath}; build dspark-backbone-kernels first"

    rng = np.random.default_rng(50102)
    M, n_q, n_kv, d = 4, 4, 1, 128
    ring_slots = 16
    ring_mask = ring_slots - 1
    positions = np.array([0, 15, 16, 21], dtype=np.uint32)
    max_pos = int(positions.max()) + 1

    inv_freq = 10_000_000.0 ** (-2.0 * np.arange(32, dtype=np.float64) / 64.0)
    angles = np.outer(positions.astype(np.float64), inv_freq)
    cos_tab = np.zeros((max_pos, 32), dtype=np.float32)
    sin_tab = np.zeros((max_pos, 32), dtype=np.float32)
    for i, p in enumerate(positions):
        cos_tab[p] = np.cos(angles[i]).astype(np.float32)
        sin_tab[p] = np.sin(angles[i]).astype(np.float32)

    q_in = _f32_to_bf16(rng.standard_normal((M, n_q, d)).astype(np.float32) * 0.25)
    k_in = _f32_to_bf16(rng.standard_normal((M, n_kv, d)).astype(np.float32) * 0.25)
    v_in = _f32_to_bf16(rng.standard_normal((M, n_kv, d)).astype(np.float32) * 0.25)
    qn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)
    kn_w = _f32_to_bf16(rng.standard_normal(d).astype(np.float32) * 0.1)

    def _ref(x_bf16, w_bf16, p):
        x = _bf16_to_f32(x_bf16).astype(np.float64)
        w = _bf16_to_f32(w_bf16).astype(np.float64)
        y = (x / np.sqrt(np.mean(x * x) + 1e-6)) * (1.0 + w)
        c, s = cos_tab[p].astype(np.float64), sin_tab[p].astype(np.float64)
        out = y.copy()
        out[:32] = y[:32] * c - y[32:64] * s
        out[32:64] = y[:32] * s + y[32:64] * c
        return out.astype(np.float32)

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        kern = kfd.load_kernel(kpath)
        b_qi = kfd.alloc(q_in.nbytes)
        b_qi.write_array(q_in)
        b_ki = kfd.alloc(k_in.nbytes)
        b_ki.write_array(k_in)
        b_vi = kfd.alloc(v_in.nbytes)
        b_vi.write_array(v_in)
        b_qw = kfd.alloc(qn_w.nbytes)
        b_qw.write_array(qn_w)
        b_kw = kfd.alloc(kn_w.nbytes)
        b_kw.write_array(kn_w)
        b_cos = kfd.alloc(cos_tab.nbytes)
        b_cos.write_array(cos_tab)
        b_sin = kfd.alloc(sin_tab.nbytes)
        b_sin.write_array(sin_tab)
        b_pos = kfd.alloc(positions.nbytes)
        b_pos.write_array(positions)

        b_kr = kfd.alloc(ring_slots * n_kv * d * 2)
        b_vr = kfd.alloc(ring_slots * n_kv * d * 2)
        b_kr.write_array(np.full((ring_slots, n_kv, d), 0xDEAD, dtype=np.uint16))
        b_vr.write_array(np.full((ring_slots, n_kv, d), 0xDEAD, dtype=np.uint16))

        # Mode 0: context KV ring update (pos 16 wraps to slot 0, overwriting pos 0!)
        ka0 = struct.pack(
            "<11Q6I",
            0,
            b_kr.va,
            b_vr.va,
            0,
            b_ki.va,
            b_vi.va,
            0,
            b_kw.va,
            b_cos.va,
            b_sin.va,
            b_pos.va,
            M,
            n_q,
            n_kv,
            ring_mask,
            0,
            0,
        )
        assert len(ka0) == 112
        kfd.dispatch(kern, ka0, grid_x=M * n_kv * 32, block_x=32, lds_bytes=0)
        got_kr = b_kr.read_array(np.uint16, (ring_slots, n_kv, d))
        got_vr = b_vr.read_array(np.uint16, (ring_slots, n_kv, d))

        # Mode 1: query Q + K prep
        b_qo = kfd.alloc(q_in.nbytes)
        b_ko = kfd.alloc(k_in.nbytes)
        ka1 = struct.pack(
            "<11Q6I",
            b_qo.va,
            b_ko.va,
            0,
            b_qi.va,
            b_ki.va,
            0,
            b_qw.va,
            b_kw.va,
            b_cos.va,
            b_sin.va,
            b_pos.va,
            M,
            n_q,
            n_kv,
            ring_mask,
            1,
            0,
        )
        kfd.dispatch(kern, ka1, grid_x=M * (n_q + n_kv) * 32, block_x=32, lds_bytes=0)
        got_qo = b_qo.read_array(np.uint16, (M, n_q, d))
        got_ko = b_ko.read_array(np.uint16, (M, n_kv, d))

    # Check ring slots for rows 1, 2, 3 (row 2 at pos 16 overwrote row 0 at slot 0).
    for row in (1, 2, 3):
        slot = int(positions[row]) & ring_mask
        np.testing.assert_allclose(
            _bf16_to_f32(got_kr[slot, 0]), _ref(k_in[row, 0], kn_w, int(positions[row])), atol=2e-2, rtol=2e-2
        )
        np.testing.assert_array_equal(got_vr[slot, 0], v_in[row, 0])
    # Untouched slot 7 remains sentinel.
    assert np.all(got_kr[7] == 0xDEAD) and np.all(got_vr[7] == 0xDEAD)

    for row in range(M):
        p = int(positions[row])
        for h in range(n_q):
            np.testing.assert_allclose(_bf16_to_f32(got_qo[row, h]), _ref(q_in[row, h], qn_w, p), atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(_bf16_to_f32(got_ko[row, 0]), _ref(k_in[row, 0], kn_w, p), atol=2e-2, rtol=2e-2)


def test_dspark_attn_split32_merge_and_reference():
    """Verify k_dspark_attn_4096_t4 + k_dspark_attn_merge_t4 with n_splits=32 across 4 mixed
    sequences (short, medium, wrapping ring) matches an independent NumPy FP32 softmax reference
    and is bit-identical to single-sequence k_dspark_attn_4096 + k_dspark_attn_merge."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    at_base_path = BUILD / "k_dspark_attn_4096.bin"
    mg_base_path = BUILD / "k_dspark_attn_merge.bin"
    at_t4_path = T4_BUILD / "k_dspark_attn_4096_t4.bin"
    mg_t4_path = T4_BUILD / "k_dspark_attn_merge_t4.bin"
    assert at_base_path.exists() and mg_base_path.exists() and at_t4_path.exists() and mg_t4_path.exists()

    rng = np.random.default_rng(4096)
    n_seqs, M, n_q, n_kv, head_dim = 4, 7, 4, 1, 128
    ring_slots = 512
    ring_mask = ring_slots - 1
    window = 512
    n_splits = 32
    ctx_lens = [5, 63, 256, 610]  # 610 wraps past ring_slots=512

    q = _f32_to_bf16(rng.standard_normal((n_seqs, M, n_q, head_dim)).astype(np.float32) * 0.2)
    k_q = _f32_to_bf16(rng.standard_normal((n_seqs, M, n_kv, head_dim)).astype(np.float32) * 0.2)
    v_q = _f32_to_bf16(rng.standard_normal((n_seqs, M, n_kv, head_dim)).astype(np.float32) * 0.2)
    k_rings = _f32_to_bf16(rng.standard_normal((n_seqs, ring_slots, n_kv, head_dim)).astype(np.float32) * 0.2)
    v_rings = _f32_to_bf16(rng.standard_normal((n_seqs, ring_slots, n_kv, head_dim)).astype(np.float32) * 0.2)

    def _pack_attn_ka(out_p, q_p, kr_p, vr_p, kq_p, vq_p, M_, nq, nkv, ctx, qstart, win, rmask, nsp, part_p, desc_p):
        return struct.pack(
            "<QQQQQQIIIIIIIIQQ",
            out_p,
            q_p,
            kr_p,
            vr_p,
            kq_p,
            vq_p,
            M_,
            nq,
            nkv,
            ctx,
            qstart,
            win,
            rmask,
            nsp,
            part_p,
            desc_p,
        )

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_at_base = kfd.load_kernel(at_base_path)
        k_mg_base = kfd.load_kernel(mg_base_path)
        k_at_t4 = kfd.load_kernel(at_t4_path)
        k_mg_t4 = kfd.load_kernel(mg_t4_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_q = _up(q)
        b_kq = _up(k_q)
        b_vq = _up(v_q)
        b_kr = [_up(k_rings[s]) for s in range(n_seqs)]
        b_vr = [_up(v_rings[s]) for s in range(n_seqs)]
        b_part = kfd.alloc(n_seqs * M * n_q * n_splits * 528)
        b_out_t4 = kfd.alloc(q.nbytes)

        base_outs = []
        for s in range(n_seqs):
            b_out_s = kfd.alloc(M * n_q * head_dim * 2)
            q_off = s * M * n_q * head_dim * 2
            kv_off = s * M * n_kv * head_dim * 2
            ka = _pack_attn_ka(
                b_out_s.va,
                b_q.va + q_off,
                b_kr[s].va,
                b_vr[s].va,
                b_kq.va + kv_off,
                b_vq.va + kv_off,
                M,
                n_q,
                n_kv,
                ctx_lens[s],
                ctx_lens[s],
                window,
                ring_mask,
                n_splits,
                b_part.va,
                0,
            )
            kfd.dispatch(k_at_base, ka, grid_x=M * n_q * n_splits * 32, block_x=32, lds_bytes=0)
            kfd.dispatch(k_mg_base, ka, grid_x=M * n_q * 32, block_x=32, lds_bytes=0)
            base_outs.append(np.frombuffer(b_out_s.read_bytes(M * n_q * head_dim * 2), dtype=np.uint16).copy())
        base_all = np.concatenate(base_outs)

        desc_bytes = b"".join(
            struct.pack("<QQIIII", b_kr[s].va, b_vr[s].va, 0, ctx_lens[s], ctx_lens[s], 1) for s in range(n_seqs)
        )
        b_descs = kfd.alloc(len(desc_bytes))
        b_descs.write_bytes(desc_bytes)
        ka_t4 = _pack_attn_ka(
            b_out_t4.va,
            b_q.va,
            0,
            0,
            b_kq.va,
            b_vq.va,
            M,
            n_q,
            n_kv,
            n_seqs,
            0,
            window,
            ring_mask,
            n_splits,
            b_part.va,
            b_descs.va,
        )
        kfd.dispatch(k_at_t4, ka_t4, grid_x=n_seqs * M * n_q * n_splits * 32, block_x=32, lds_bytes=0)
        kfd.dispatch(k_mg_t4, ka_t4, grid_x=n_seqs * M * n_q * 32, block_x=32, lds_bytes=0)
        t4_all = np.frombuffer(b_out_t4.read_bytes(q.nbytes), dtype=np.uint16)

    assert np.array_equal(t4_all, base_all)

    # Independent NumPy FP32 non-causal attention reference (context window + M query tokens).
    got = _bf16_to_f32(t4_all).reshape(n_seqs, M, n_q, head_dim)
    for s in range(n_seqs):
        ctx = ctx_lens[s]
        start = max(0, ctx - window)
        ring_idx = np.arange(start, ctx) & ring_mask
        k_all = np.concatenate([_bf16_to_f32(k_rings[s, ring_idx, 0]), _bf16_to_f32(k_q[s, :, 0])], axis=0)
        v_all = np.concatenate([_bf16_to_f32(v_rings[s, ring_idx, 0]), _bf16_to_f32(v_q[s, :, 0])], axis=0)
        for m in range(M):
            q_m = _bf16_to_f32(q[s, m])  # [n_q, 128]
            z = (q_m.astype(np.float64) @ k_all.astype(np.float64).T) / np.sqrt(128.0)
            p = np.exp(z - z.max(axis=1, keepdims=True))
            ref = (p @ v_all.astype(np.float64)) / p.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(got[s, m], ref.astype(np.float32), atol=1e-2, rtol=1e-2)
