# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mirage ROCjitsu tests for the DSpark persistent TP4 Markov + confidence head kernels
(single-sequence k_dspark_markov_conf.bin and 1..8-sequence batched k_dspark_markov_conf_t4.bin):
  - Bit-exact single-sequence vs batched parity AND independent NumPy FP32 Markov/confidence oracle
  - Deterministic lowest-index tie-breaking
  - -0.0f sentinel sanitization, 4-rank Lamport exchange, and 3-slot clear/reuse
  - Fail-closed stage-4 (NaN/invalid token) and stage-2 (peer timeout) exits
  - Multi-WG (>32 WGs) parallel poll/reduction and live 2-WG broadcast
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


def _pack_single_mk_ka(
    draft_tokens_ptr,
    conf_probs_ptr,
    base_logits_ptr,
    markov_w1_ptr,
    markov_w2_ptr,
    head_hidden_ptr,
    conf_w_ptr,
    conf_b_ptr,
    inboxes,
    wg_sync_ptr,
    timeout_rec_ptr,
    K,
    V_local,
    vocab_base,
    H,
    last_token,
    my_rank,
    tp_size,
    n_wgs,
    cur_slot,
    clr_slot,
    poll_limit,
):
    p0, p1, p2, p3 = (inboxes + [0, 0, 0, 0])[:4]
    return struct.pack(
        "<QQQQQQQQQQQQQQIIIIIIIIIIII",
        draft_tokens_ptr,
        conf_probs_ptr,
        base_logits_ptr,
        markov_w1_ptr,
        markov_w2_ptr,
        head_hidden_ptr,
        conf_w_ptr,
        conf_b_ptr,
        p0,
        p1,
        p2,
        p3,
        wg_sync_ptr,
        timeout_rec_ptr,
        K,
        V_local,
        vocab_base,
        H,
        last_token,
        my_rank,
        tp_size,
        n_wgs,
        cur_slot,
        clr_slot,
        poll_limit,
        0,
    )


def _pack_batched_mk_ka(
    draft_tokens_ptr,
    conf_probs_ptr,
    base_logits_ptr,
    markov_w1_ptr,
    markov_w2_ptr,
    head_hidden_ptr,
    conf_w_ptr,
    conf_b_ptr,
    inboxes,
    wg_sync_ptr,
    timeout_rec_ptr,
    K,
    V_local,
    vocab_base,
    H,
    last_tokens,
    my_rank,
    tp_size,
    n_wgs,
    cur_slot,
    clr_slot,
    poll_limit,
    n_seqs,
):
    p0, p1, p2, p3 = (inboxes + [0, 0, 0, 0])[:4]
    lt = (list(last_tokens) + [0] * 8)[:8]
    return struct.pack(
        "<QQQQQQQQQQQQQQIIIIIIIIIIIIIIIIIIII",
        draft_tokens_ptr,
        conf_probs_ptr,
        base_logits_ptr,
        markov_w1_ptr,
        markov_w2_ptr,
        head_hidden_ptr,
        conf_w_ptr,
        conf_b_ptr,
        p0,
        p1,
        p2,
        p3,
        wg_sync_ptr,
        timeout_rec_ptr,
        K,
        V_local,
        vocab_base,
        H,
        lt[0],
        my_rank,
        tp_size,
        n_wgs,
        cur_slot,
        clr_slot,
        poll_limit,
        n_seqs,
        lt[0],
        lt[1],
        lt[2],
        lt[3],
        lt[4],
        lt[5],
        lt[6],
        lt[7],
    )


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure all DSpark Markov ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    for fn in (
        lambda: test_markov_batched_parity_and_reference(1, 1),
        test_markov_batched_neg_zero_sentinel_and_tp4_lamport,
        test_markov_batched_fail_closed_nan_and_peer_timeout,
        lambda: test_markov_batched_multi_wg_parallel_poll_and_bcast(33),
        test_markov_batched_non_wg0_live_bcast,
    ):
        with pytest.raises(pytest.skip.Exception):
            fn()


@pytest.mark.parametrize("n_seqs,n_wgs", [(1, 1), (2, 1), (4, 1), (5, 1), (7, 1), (8, 1)])
def test_markov_batched_parity_and_reference(n_seqs, n_wgs):
    """Batched Markov+Confidence kernel (n_seqs=1..8) matches single-sequence kernel bit-for-bit
    and matches an independent NumPy FP32 Markov + sigmoid confidence reference."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    mk_single_path = BUILD / "k_dspark_markov_conf.bin"
    mk_batched_path = T4_BUILD / "k_dspark_markov_conf_t4.bin"
    assert mk_single_path.exists() and mk_batched_path.exists()

    rng = np.random.default_rng(2000 + n_seqs * 31 + n_wgs)
    K, V_local, H, R = 7, 320, 256, 256

    w1 = _f32_to_bf16(rng.standard_normal((V_local, R)).astype(np.float32) * 0.25)
    w2 = _f32_to_bf16(rng.standard_normal((V_local, R)).astype(np.float32) * 0.25)
    base_logits = rng.standard_normal((n_seqs, K, V_local)).astype(np.float32)
    head_hidden = _f32_to_bf16(rng.standard_normal((n_seqs, K, H)).astype(np.float32) * 0.25)
    conf_w = _f32_to_bf16(rng.standard_normal(H + R).astype(np.float32) * 0.25)
    conf_b = np.array([0.35], dtype=np.float32)
    anchors = [int(rng.integers(0, V_local)) for _ in range(n_seqs)]

    # Inject an exact tie on sequence 0 step 0 to test deterministic lowest-index tie-breaking.
    base_logits[0, 0, 17] = 100.0
    base_logits[0, 0, 211] = 100.0
    w2[17] = w2[211]

    # Independent NumPy FP32 reference.
    w1_f, w2_f = _bf16_to_f32(w1), _bf16_to_f32(w2)
    hh_f, cw_f = _bf16_to_f32(head_hidden), _bf16_to_f32(conf_w)
    ref_toks = np.zeros((n_seqs, K), dtype=np.uint32)
    ref_conf = np.zeros((n_seqs, K), dtype=np.float32)
    for s in range(n_seqs):
        prev = anchors[s]
        for step in range(K):
            emb = w1_f[prev]
            logits = base_logits[s, step] + (w2_f @ emb)
            winner = int(np.argmax(logits))
            ref_toks[s, step] = winner
            feat = np.concatenate([hh_f[s, step], emb])
            conf_logit = float(np.dot(feat, cw_f) + conf_b[0])
            ref_conf[s, step] = 1.0 / (1.0 + np.exp(-conf_logit))
            prev = winner

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_single = kfd.load_kernel(mk_single_path)
        k_batched = kfd.load_kernel(mk_batched_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_w1 = _up(w1)
        b_w2 = _up(w2)
        b_bl = _up(base_logits)
        b_hh = _up(head_hidden)
        b_cw = _up(conf_w)
        b_cb = _up(conf_b)

        sent_wgs = np.full(262144 // 4, 0x80000000, dtype=np.uint32)
        sent_inb = np.full(16384 // 4, 0x80000000, dtype=np.uint32)
        b_wgs = _up(sent_wgs)
        b_inb = _up(sent_inb)
        b_to = _up(np.zeros(4, dtype=np.uint32))

        single_toks = np.zeros((n_seqs, K), dtype=np.uint32)
        single_conf = np.zeros((n_seqs, K), dtype=np.uint32)
        for s in range(n_seqs):
            b_dt = _up(np.zeros(K, dtype=np.uint32))
            b_cp = _up(np.zeros(K, dtype=np.float32))
            ka = _pack_single_mk_ka(
                b_dt.va,
                b_cp.va,
                b_bl.va + s * K * V_local * 4,
                b_w1.va,
                b_w2.va,
                b_hh.va + s * K * H * 2,
                b_cw.va,
                b_cb.va,
                [b_inb.va],
                b_wgs.va,
                b_to.va,
                K,
                V_local,
                0,
                H,
                anchors[s],
                0,
                1,
                1,
                s % 3,
                (s + 2) % 3,
                256,
            )
            kfd.dispatch(k_single, ka, grid_x=128, block_x=128, lds_bytes=2048)
            to_rec = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
            assert to_rec[0] == 0, f"Single-seq unexpected timeout {to_rec}"
            single_toks[s] = np.frombuffer(b_dt.read_bytes(K * 4), dtype=np.uint32)
            single_conf[s] = np.frombuffer(b_cp.read_bytes(K * 4), dtype=np.uint32)

        b_dt_b = _up(np.zeros(n_seqs * K, dtype=np.uint32))
        b_cp_b = _up(np.zeros(n_seqs * K, dtype=np.float32))
        b_wgs.write_bytes(sent_wgs.tobytes())
        b_inb.write_bytes(sent_inb.tobytes())
        b_to.write_bytes(np.zeros(4, dtype=np.uint32).tobytes())
        ka_b = _pack_batched_mk_ka(
            b_dt_b.va,
            b_cp_b.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b_inb.va],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            anchors,
            0,
            1,
            n_wgs,
            0,
            2,
            256,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka_b, grid_x=n_wgs * 128, block_x=128, lds_bytes=16384)
        to_rec = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_rec[0] == 0, f"Batched unexpected timeout {to_rec}"
        batched_toks = np.frombuffer(b_dt_b.read_bytes(n_seqs * K * 4), dtype=np.uint32).reshape(n_seqs, K)
        batched_conf = np.frombuffer(b_cp_b.read_bytes(n_seqs * K * 4), dtype=np.uint32).reshape(n_seqs, K)

    assert np.array_equal(batched_toks, single_toks)
    assert np.array_equal(batched_conf, single_conf)
    assert np.array_equal(batched_toks, ref_toks)
    np.testing.assert_allclose(batched_conf.view(np.float32), ref_conf, atol=1e-4, rtol=1e-4)
    assert batched_toks[0, 0] == 17


def test_markov_batched_neg_zero_sentinel_and_tp4_lamport():
    """Verify -0.0f sentinel sanitization, 4-rank Lamport exchange, and 3-slot clear/reuse at n_seqs=8."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    mk_batched_path = T4_BUILD / "k_dspark_markov_conf_t4.bin"
    assert mk_batched_path.exists()

    n_seqs, K, V_local, tp_size, H, R = 8, 7, 128, 4, 128, 256
    w1 = np.zeros((V_local * tp_size, R), dtype=np.uint16)
    w2 = np.zeros((V_local, R), dtype=np.uint16)
    base_logits = np.full((n_seqs, K, V_local), -0.0, dtype=np.float32)
    head_hidden = np.zeros((n_seqs, K, H), dtype=np.uint16)
    conf_w = np.zeros(H + R, dtype=np.uint16)
    conf_b = np.zeros(1, dtype=np.float32)

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_batched = kfd.load_kernel(mk_batched_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_w1 = _up(w1)
        b_w2 = _up(w2)
        b_bl = _up(base_logits)
        b_hh = _up(head_hidden)
        b_cw = _up(conf_w)
        b_cb = _up(conf_b)
        b_dt = _up(np.zeros(n_seqs * K, dtype=np.uint32))
        b_cp = _up(np.zeros(n_seqs * K, dtype=np.float32))
        b_to = _up(np.zeros(4, dtype=np.uint32))

        inb0 = np.full(16384 // 4, 0x80000000, dtype=np.uint32)
        step_words = tp_size * 8 * 4
        cur_slot, clr_slot = 1, 0
        slot_words = K * step_words
        inb0[clr_slot * slot_words : (clr_slot + 1) * slot_words] = 0x12345678

        for step in range(K):
            base = cur_slot * slot_words + step * step_words
            for peer in range(1, tp_size):
                for s in range(n_seqs):
                    off = base + (peer * 8 + s) * 4
                    val = np.float32(0.0).view(np.uint32)
                    idx = np.uint32(peer * V_local + 10)
                    if peer == 2 and s == 1:
                        val, idx = np.float32(3.5).view(np.uint32), np.uint32(2 * V_local + 5)
                    elif peer == 3 and s == 3:
                        val, idx = np.float32(1.25).view(np.uint32), np.uint32(3 * V_local + 9)
                    elif peer == 1 and s == 6:
                        val, idx = np.float32(2.75).view(np.uint32), np.uint32(1 * V_local + 21)
                    elif peer == 3 and s == 7:
                        val, idx = np.float32(4.5).view(np.uint32), np.uint32(3 * V_local + 33)
                    inb0[off : off + 4] = [val, idx, np.uint32(step + 1), np.uint32(s)]

        b_inbs = [_up(inb0)] + [_up(np.full(16384 // 4, 0x80000000, dtype=np.uint32)) for _ in range(3)]
        b_wgs = _up(np.full(262144 // 4, 0x80000000, dtype=np.uint32))

        ka = _pack_batched_mk_ka(
            b_dt.va,
            b_cp.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b.va for b in b_inbs],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            [1, 2, 3, 4, 5, 6, 7, 8],
            0,
            tp_size,
            1,
            cur_slot,
            clr_slot,
            64,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka, grid_x=128, block_x=128, lds_bytes=16384)
        to_rec = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_rec[0] == 0

        toks = np.frombuffer(b_dt.read_bytes(n_seqs * K * 4), dtype=np.uint32).reshape(n_seqs, K)
        expected_ids = [0, 2 * V_local + 5, 0, 3 * V_local + 9, 0, 0, 1 * V_local + 21, 3 * V_local + 33]
        for s, exp_id in enumerate(expected_ids):
            assert np.all(toks[s] == exp_id)

        inb0_after = np.frombuffer(b_inbs[0].read_bytes(16384), dtype=np.uint32)
        assert np.all(inb0_after[clr_slot * slot_words : (clr_slot + 1) * slot_words] == 0x80000000)

        inb1_after = np.frombuffer(b_inbs[1].read_bytes(16384), dtype=np.uint32)
        for step in range(K):
            base = cur_slot * slot_words + step * step_words
            for s in range(n_seqs):
                off = base + s * 4
                assert inb1_after[off + 0] == 0x00000000
                assert inb1_after[off + 1] == 0
                assert inb1_after[off + 2] == step + 1


def test_markov_batched_fail_closed_nan_and_peer_timeout():
    """Verify fail-closed stage-4 (NaN/invalid token) and stage-2 (peer timeout) exits at n_seqs=8."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    mk_batched_path = T4_BUILD / "k_dspark_markov_conf_t4.bin"
    assert mk_batched_path.exists()

    n_seqs, K, V_local, H, R = 8, 7, 128, 128, 256
    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_batched = kfd.load_kernel(mk_batched_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_w1 = _up(np.zeros((V_local * 4, R), dtype=np.uint16))
        b_w2 = _up(np.zeros((V_local, R), dtype=np.uint16))
        bl_nan = np.zeros((n_seqs, K, V_local), dtype=np.float32)
        bl_nan[6, 0, :] = np.nan
        b_bl = _up(bl_nan)
        b_hh = _up(np.zeros((n_seqs, K, H), dtype=np.uint16))
        b_cw = _up(np.zeros(H + R, dtype=np.uint16))
        b_cb = _up(np.zeros(1, dtype=np.float32))
        b_dt = _up(np.zeros(n_seqs * K, dtype=np.uint32))
        b_cp = _up(np.zeros(n_seqs * K, dtype=np.float32))
        b_inb = _up(np.full(16384 // 4, 0x80000000, dtype=np.uint32))
        b_wgs = _up(np.full(262144 // 4, 0x80000000, dtype=np.uint32))
        b_to = _up(np.zeros(4, dtype=np.uint32))

        ka_nan = _pack_batched_mk_ka(
            b_dt.va,
            b_cp.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b_inb.va],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            [0, 1, 2, 3, 4, 5, 6, 7],
            0,
            1,
            1,
            0,
            2,
            16,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka_nan, grid_x=128, block_x=128, lds_bytes=16384)
        to_nan = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_nan[0] == 1 and to_nan[3] == 4

        b_bl.write_bytes(np.zeros((n_seqs, K, V_local), dtype=np.float32).tobytes())
        b_to.write_bytes(np.zeros(4, dtype=np.uint32).tobytes())
        b_inb.write_bytes(np.full(16384 // 4, 0x80000000, dtype=np.uint32).tobytes())
        ka_to = _pack_batched_mk_ka(
            b_dt.va,
            b_cp.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b_inb.va, b_inb.va, b_inb.va, b_inb.va],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            [0, 1, 2, 3, 4, 5, 6, 7],
            0,
            4,
            1,
            0,
            2,
            8,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka_to, grid_x=128, block_x=128, lds_bytes=16384)
        to_peer = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_peer[0] == 1 and to_peer[3] == 2


@pytest.mark.parametrize("n_wgs", [33, 64])
def test_markov_batched_multi_wg_parallel_poll_and_bcast(n_wgs):
    """Exercise 32-lane parallel wg_sync poll (>32 WGs, partial & full wave masks),
    32-lane LDS reduction, dual-B128 broadcast for n_seqs=8, and clr_slot reset."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    mk_batched_path = T4_BUILD / "k_dspark_markov_conf_t4.bin"
    assert mk_batched_path.exists()

    n_seqs, K, V_local, H, R = 8, 7, 128 * n_wgs, 128, 256
    cur_slot, clr_slot = 2, 1

    w1 = np.zeros((V_local, R), dtype=np.uint16)
    w2 = np.zeros((V_local, R), dtype=np.uint16)
    base_logits = np.zeros((n_seqs, K, V_local), dtype=np.float32)
    head_hidden = np.zeros((n_seqs, K, H), dtype=np.uint16)
    conf_w = np.zeros(H + R, dtype=np.uint16)
    conf_b = np.zeros(1, dtype=np.float32)

    base_logits[0, :, 7] = 2.0
    base_logits[5, :, 99] = 3.25

    step_wg_words = (n_wgs * 8 + 2) * 4
    slot_wg_words = K * step_wg_words
    wgs = np.full(3 * slot_wg_words, 0x80000000, dtype=np.uint32)
    wgs[clr_slot * slot_wg_words : (clr_slot + 1) * slot_wg_words] = 0xDEADBEEF

    for step in range(K):
        base = cur_slot * slot_wg_words + step * step_wg_words
        for g in range(1, n_wgs):
            for s in range(n_seqs):
                off = base + (g * 8 + s) * 4
                val = np.float32(0.0).view(np.uint32)
                idx = np.uint32(g * 128)
                if s == 0 and g == 32:
                    val, idx = np.float32(2.0).view(np.uint32), np.uint32(32 * 128 + 4)
                elif s == 1 and g == n_wgs - 1:
                    val, idx = np.float32(5.5).view(np.uint32), np.uint32(V_local - 3)
                elif s == 2 and g == 17:
                    val, idx = np.float32(4.25).view(np.uint32), np.uint32(17 * 128 + 11)
                elif s == 4 and g == 32:
                    val, idx = np.float32(6.0).view(np.uint32), np.uint32(32 * 128 + 9)
                elif s == 6 and g == n_wgs - 1:
                    val, idx = np.float32(7.5).view(np.uint32), np.uint32(V_local - 1)
                elif s == 7 and g == 5:
                    val, idx = np.float32(2.5).view(np.uint32), np.uint32(5 * 128 + 2)
                wgs[off : off + 4] = [val, idx, np.uint32(step + 1), np.uint32(s)]

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_batched = kfd.load_kernel(mk_batched_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_w1 = _up(w1)
        b_w2 = _up(w2)
        b_bl = _up(base_logits)
        b_hh = _up(head_hidden)
        b_cw = _up(conf_w)
        b_cb = _up(conf_b)
        b_dt = _up(np.zeros(n_seqs * K, dtype=np.uint32))
        b_cp = _up(np.zeros(n_seqs * K, dtype=np.float32))
        b_inb = _up(np.full(16384 // 4, 0x80000000, dtype=np.uint32))
        b_wgs = _up(wgs)
        b_to = _up(np.zeros(4, dtype=np.uint32))

        ka = _pack_batched_mk_ka(
            b_dt.va,
            b_cp.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b_inb.va],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            [1, 2, 3, 4, 5, 6, 7, 8],
            0,
            1,
            n_wgs,
            cur_slot,
            clr_slot,
            64,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka, grid_x=128, block_x=128, lds_bytes=16384)
        to_rec = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_rec[0] == 0

        expected = [7, V_local - 3, 17 * 128 + 11, 0, 32 * 128 + 9, 99, V_local - 1, 5 * 128 + 2]
        toks = np.frombuffer(b_dt.read_bytes(n_seqs * K * 4), dtype=np.uint32).reshape(n_seqs, K)
        for s, exp_id in enumerate(expected):
            assert np.all(toks[s] == exp_id)

        wgs_after = np.frombuffer(b_wgs.read_bytes(wgs.nbytes), dtype=np.uint32)
        for step in range(K):
            bcast_off = cur_slot * slot_wg_words + step * step_wg_words + n_wgs * 8 * 4
            assert list(wgs_after[bcast_off : bcast_off + 8]) == expected
            clr_bcast = clr_slot * slot_wg_words + step * step_wg_words + n_wgs * 8 * 4
            assert np.all(wgs_after[clr_bcast : clr_bcast + 8] == 0x80000000)


def test_markov_batched_non_wg0_live_bcast():
    """Launch 2 WGs (WG 0 + WG 1) at n_seqs=7 so WG 1 executes parallel wg_push and
    dual-B128 non-WG0 broadcast wait consuming WG 0's live broadcast across all 7 steps."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    mk_batched_path = T4_BUILD / "k_dspark_markov_conf_t4.bin"
    assert mk_batched_path.exists()

    n_seqs, n_wgs, K, V_local, H, R = 7, 2, 7, 256, 128, 256
    w1 = np.zeros((V_local, R), dtype=np.uint16)
    w2 = np.zeros((V_local, R), dtype=np.uint16)
    base_logits = np.zeros((n_seqs, K, V_local), dtype=np.float32)
    expected = [13, 128 + 19, 25, 128 + 77, 41, 128 + 3, 255]
    for s, exp_id in enumerate(expected):
        base_logits[s, :, exp_id] = 3.0 + s * 0.25
    head_hidden = np.zeros((n_seqs, K, H), dtype=np.uint16)
    conf_w = np.zeros(H + R, dtype=np.uint16)
    conf_b = np.zeros(1, dtype=np.float32)

    step_wg_words = (n_wgs * 8 + 2) * 4
    slot_wg_words = K * step_wg_words
    wgs = np.full(3 * slot_wg_words, 0x80000000, dtype=np.uint32)

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_batched = kfd.load_kernel(mk_batched_path)

        def _up(arr):
            b = kfd.alloc(max(64, arr.nbytes))
            b.write_bytes(arr.tobytes())
            return b

        b_w1 = _up(w1)
        b_w2 = _up(w2)
        b_bl = _up(base_logits)
        b_hh = _up(head_hidden)
        b_cw = _up(conf_w)
        b_cb = _up(conf_b)
        b_dt = _up(np.zeros(n_seqs * K, dtype=np.uint32))
        b_cp = _up(np.zeros(n_seqs * K, dtype=np.float32))
        b_inb = _up(np.full(16384 // 4, 0x80000000, dtype=np.uint32))
        b_wgs = _up(wgs)
        b_to = _up(np.zeros(4, dtype=np.uint32))

        ka = _pack_batched_mk_ka(
            b_dt.va,
            b_cp.va,
            b_bl.va,
            b_w1.va,
            b_w2.va,
            b_hh.va,
            b_cw.va,
            b_cb.va,
            [b_inb.va],
            b_wgs.va,
            b_to.va,
            K,
            V_local,
            0,
            H,
            [1, 2, 3, 4, 5, 6, 7],
            0,
            1,
            n_wgs,
            0,
            2,
            65536,
            n_seqs,
        )
        kfd.dispatch(k_batched, ka, grid_x=n_wgs * 128, block_x=128, lds_bytes=16384)
        to_rec = np.frombuffer(b_to.read_bytes(16), dtype=np.uint32)
        assert to_rec[0] == 0
        toks = np.frombuffer(b_dt.read_bytes(n_seqs * K * 4), dtype=np.uint32).reshape(n_seqs, K)
        for s, exp_id in enumerate(expected):
            assert np.all(toks[s] == exp_id)
