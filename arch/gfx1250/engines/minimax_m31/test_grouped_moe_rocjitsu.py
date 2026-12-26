# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Portable CPU ROCjitsu regression tests for the four SPX grouped-MoE kernels:
k_moe_group8, k_moe_w4a16, k_moe_w4a16_dn, and k_moe_fold.

Build the binaries first:
    make SPX_TP4=1 GROUPED_MOE=1

Run inside Mirage with the in-process ROCjitsu emulator:
    mirage run --in-process --profile mi450x --wait-checking all --cpu-thread-budget 2 -- \\
        pytest -v test_grouped_moe_rocjitsu.py
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

BUILD = Path(os.environ.get("MINIMAX_DSPARK_BUILD", Path(__file__).resolve().parent / "build"))
REQUIRED_BINS = (
    "k_moe_group8.bin",
    "k_moe_group1.bin",
    "k_moe_w4a16.bin",
    "k_moe_w4a16_dn.bin",
    "k_moe_fold.bin",
)

H_DIM = 6144
INTER_DIM = 3072
N_LOCAL_EXPERTS = 32
_tp_flag = BUILD / ".tp_experts"
TP_EXPERTS = _tp_flag.exists() and _tp_flag.read_text().strip() == "1"
ep_only = pytest.mark.skipif(TP_EXPERTS, reason="Requires rank-local expert IDs and whole expert weights")
E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _bf16_to_f32(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _swiglu_oai_ref(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = np.minimum(gate.astype(np.float64), 7.0)
    u = np.clip(up.astype(np.float64), -7.0, 7.0)
    sig = 1.0 / (1.0 + np.exp(-1.702 * g))
    return (g * sig * (1.0 + u)).astype(np.float32)


def _pack_expert(codes: np.ndarray, scales: np.ndarray):
    """Mirror the grouped loader panel order independently of the kernels."""
    n, k_bytes = codes.shape
    assert scales.shape == (n, k_bytes // 16)
    w = codes.reshape(n // 16, 16, -1, 2, 2, 2, 8).transpose(0, 2, 3, 5, 1, 4, 6)
    s = scales.reshape(n // 16, 16, -1, 4).transpose(0, 2, 1, 3)
    return w.copy().reshape(codes.shape), s.copy().reshape(scales.shape)


def _make_mxfp4_expert(rng: np.random.Generator, n_cols: int, k_dim: int, scale_lo: int = 112, scale_hi: int = 125):
    """Generate random MXFP4 codes + mixed E8M0 scale bytes for one expert and dequantize to FP32."""
    codes = rng.integers(0, 256, size=(n_cols, k_dim // 2), dtype=np.uint8)
    # Mix scale bytes across both output columns and 32-element K blocks to test every scale lane/byte.
    scales = rng.integers(scale_lo, scale_hi, size=(n_cols, k_dim // 32), dtype=np.uint8)
    nibbles = np.stack([codes & 0xF, codes >> 4], axis=-1).reshape(n_cols, k_dim)
    scale_f32 = np.exp2(scales.astype(np.float32) - 127.0)
    w_f32 = E2M1_LUT[nibbles] * np.repeat(scale_f32, 32, axis=1)
    codes, scales = _pack_expert(codes, scales)
    return codes, scales, w_f32


def _write_expert_slice(buf, expert_id: int, arr: np.ndarray) -> None:
    """Write one expert's contiguous slice into a 32-expert device buffer at its true byte offset."""
    raw = np.ascontiguousarray(arr)
    off = expert_id * raw.nbytes
    buf.write_bytes(raw.tobytes(), offset=off)


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure grouped-MoE ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _check_env()


def _check_env() -> None:
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Run inside Mirage with the in-process ROCjitsu emulator")
    if not (BUILD / ".spx_tp4").exists() or (BUILD / ".spx_tp4").read_text().strip() != "1":
        pytest.skip("Build with SPX_TP4=1 GROUPED_MOE=1")
    flag = BUILD / ".grouped_moe"
    if not flag.exists() or flag.read_text().strip() != "1":
        pytest.skip("Build with GROUPED_MOE=1")
    missing = [name for name in REQUIRED_BINS if not (BUILD / name).exists()]
    if missing:
        pytest.skip(f"Build with SPX_TP4=1 GROUPED_MOE=1 (missing {', '.join(missing)})")


@pytest.fixture(scope="module")
def kfd():
    _check_env()
    with RocjitsuKFD(expected_arch="gfx1250") as ctx:
        yield ctx


def _verify_group8_plan(
    plan_u32: np.ndarray, case_ids: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Assert every header, expert record, reverse-map entry, and guard word of MoeGroup8."""
    active = np.unique(case_ids[case_ids >= 0])
    total_pairs = int(np.count_nonzero(case_ids >= 0))
    active_mask = sum(1 << int(e) for e in active)

    assert int(plan_u32[0]) == len(active)
    assert int(plan_u32[1]) == total_pairs
    assert int(plan_u32[2]) == active_mask
    assert (plan_u32[560:] == np.uint32(0xCAFEF00D)).all()

    rev = np.full((8, 4), -1, dtype=np.int32)
    pair_off = 0
    for idx, exp_id in enumerate(active):
        rows, slots = np.where(case_ids == exp_id)
        rec = plan_u32[16 * (idx + 1) : 16 * (idx + 2)]
        row_mask = sum(1 << int(r) for r in rows)
        assert [int(rec[0]), int(rec[1]), int(rec[2]), int(rec[5])] == [int(exp_id), len(rows), row_mask, pair_off]
        packed_rows = rec[3:5].view(np.uint8)
        np.testing.assert_array_equal(packed_rows[: len(rows)], rows.astype(np.uint8))
        assert (packed_rows[len(rows) :] == rows[0]).all()
        np.testing.assert_array_equal(rec[8 : 8 + len(rows)].view(np.float32), weights[rows, slots])
        assert (rec[8 + len(rows) : 16].view(np.float32) == 0.0).all()
        rev[rows, slots] = pair_off + np.arange(len(rows), dtype=np.int32)
        pair_off += len(rows)

    np.testing.assert_array_equal(plan_u32[528:560].view(np.int32).reshape(8, 4), rev)
    return active, rev


@pytest.mark.parametrize("rows", [1, 8])
@ep_only
def test_group8_and_fold_routing_patterns(kfd, rows):
    """Verify k_moe_group8 plan + reverse map and k_moe_fold across diverse routing patterns."""
    rng = np.random.default_rng(101)
    k_group = kfd.load_kernel(BUILD / f"k_moe_group{rows}.bin")
    k_fold = kfd.load_kernel(BUILD / "k_moe_fold.bin")

    ids_buf = kfd.alloc(8 * 16 * 4)
    wts_buf = kfd.alloc(8 * 16 * 4)
    plan_buf = kfd.alloc(4096)

    partial_bf16 = _f32_to_bf16(rng.normal(size=(32, H_DIM)))
    shared_bf16 = _f32_to_bf16(rng.normal(size=(8, H_DIM)))
    down_buf = kfd.alloc(partial_bf16.nbytes)
    down_buf.write_array(partial_bf16)
    out_buf = kfd.alloc(shared_bf16.nbytes)

    sparse_mixed = np.array(
        [
            [-1, -1, -1, -1],  # row with 0 local experts
            [31, -1, 0, -1],  # high expert ID 31 + expert 0
            [7, 31, -1, -1],
            [-1, 0, 7, 15],
            [31, 15, 7, 0],  # row with all 4 slots local
            [-1, -1, 31, -1],
            [15, -1, -1, -1],
            [0, 31, -1, 7],
        ],
        dtype=np.int32,
    )
    routing_cases = [
        ("empty_rank", np.full((8, 4), -1, dtype=np.int32)),
        ("all_32_unique", np.arange(32, dtype=np.int32).reshape(8, 4)),
        ("four_full_8row_experts", np.broadcast_to(np.array([0, 31, 1, 16], dtype=np.int32), (8, 4)).copy()),
        ("sparse_mixed_high_id", sparse_mixed),
    ]

    for name, case_ids in routing_cases:
        local = np.full((8, 16), -1, dtype=np.int32)
        local[:, :4] = case_ids
        weights = rng.integers(1, 16, size=(8, 16)).astype(np.float32) / 16.0
        weights[local < 0] = 0.0

        ids_buf.write_array(local)
        wts_buf.write_array(weights)
        plan_buf.write_array(np.full(1024, 0xCAFEF00D, dtype=np.uint32))

        kfd.dispatch(k_group, struct.pack("<4Q", plan_buf.va, ids_buf.va, wts_buf.va, 0), grid_x=32, block_x=32)
        plan_u32 = plan_buf.read_array(np.uint32, 1024)
        # A one-row dispatch must ignore live IDs left over from prefill.
        expected = case_ids.copy()
        expected[rows:] = -1
        _, rev = _verify_group8_plan(plan_u32, expected, weights)

        out_buf.write_array(shared_bf16)
        kfd.dispatch(
            k_fold,
            struct.pack("<4Q", out_buf.va, down_buf.va, plan_buf.va, wts_buf.va),
            grid_x=rows * H_DIM // 4,
            block_x=128,
        )
        got = out_buf.read_array(np.uint16, shared_bf16.shape)

        acc = np.zeros((8, H_DIM), dtype=np.float32)
        for s in range(4):
            valid = rev[:, s] >= 0
            if np.any(valid):
                acc[valid] += weights[valid, s, None] * _bf16_to_f32(partial_bf16[rev[valid, s]])
        ref = _f32_to_bf16(_bf16_to_f32(shared_bf16) + acc)
        np.testing.assert_array_equal(got, ref, err_msg=f"k_moe_fold mismatch in case {name}")


@ep_only
def test_grouped_moe_empty_rank_all_four_kernels(kfd):
    """Empty EP4 rank (n_active == 0): all four kernels exit cleanly without touching outputs."""
    rng = np.random.default_rng(202)
    k_group = kfd.load_kernel(BUILD / "k_moe_group8.bin")
    k_gu = kfd.load_kernel(BUILD / "k_moe_w4a16.bin")
    k_dn = kfd.load_kernel(BUILD / "k_moe_w4a16_dn.bin")
    k_fold = kfd.load_kernel(BUILD / "k_moe_fold.bin")

    ids_buf = kfd.alloc(8 * 16 * 4)
    wts_buf = kfd.alloc(8 * 16 * 4)
    plan_buf = kfd.alloc(4096)
    ids_buf.write_array(np.full((8, 16), -1, dtype=np.int32))
    wts_buf.write_array(np.zeros((8, 16), dtype=np.float32))
    plan_buf.write_array(np.full(1024, 0xCAFEF00D, dtype=np.uint32))

    kfd.dispatch(k_group, struct.pack("<4Q", plan_buf.va, ids_buf.va, wts_buf.va, 0), grid_x=32, block_x=32)
    plan_u32 = plan_buf.read_array(np.uint32, 1024)
    assert int(plan_u32[0]) == 0 and int(plan_u32[1]) == 0 and int(plan_u32[2]) == 0
    assert (plan_u32[528:560].view(np.int32) == -1).all()

    sentinel = np.uint16(0xBEEF)
    x_buf = kfd.alloc(8 * H_DIM * 2)
    gu_out = kfd.alloc(32 * INTER_DIM * 2)
    dn_out = kfd.alloc(32 * H_DIM * 2)
    gu_out.write_array(np.full((32, INTER_DIM), sentinel, dtype=np.uint16))
    dn_out.write_array(np.full((32, H_DIM), sentinel, dtype=np.uint16))

    shared_bf16 = _f32_to_bf16(rng.normal(size=(8, H_DIM)))
    shared_buf = kfd.alloc(shared_bf16.nbytes)
    shared_buf.write_array(shared_bf16)

    # Dispatch non-trivial grids for both w4a16 kernels; every WG must early-exit via plan.n_active == 0.
    dummy_w = kfd.alloc(4096)
    kfd.dispatch(
        k_gu,
        struct.pack("<8Q", gu_out.va, dummy_w.va, dummy_w.va, dummy_w.va, dummy_w.va, x_buf.va, plan_buf.va, 0),
        grid_x=2 * (INTER_DIM // 16) * 128,
        block_x=128,
        lds_bytes=4096,
    )
    kfd.dispatch(
        k_dn,
        struct.pack("<8Q", dn_out.va, dummy_w.va, dummy_w.va, 0, 0, gu_out.va, plan_buf.va, 0),
        grid_x=2 * (H_DIM // 16) * 128,
        block_x=128,
        lds_bytes=2048,
    )
    kfd.dispatch(
        k_fold,
        struct.pack("<4Q", shared_buf.va, dn_out.va, plan_buf.va, wts_buf.va),
        grid_x=8 * H_DIM // 4,
        block_x=128,
    )

    assert (gu_out.read_array(np.uint16, (32, INTER_DIM)) == sentinel).all()
    assert (dn_out.read_array(np.uint16, (32, H_DIM)) == sentinel).all()
    np.testing.assert_array_equal(shared_buf.read_array(np.uint16, (8, H_DIM)), shared_bf16)


@ep_only
def test_grouped_moe_end_to_end_multi_expert_high_id(kfd):
    """End-to-end chain: k_moe_group8 -> k_moe_w4a16 -> k_moe_w4a16_dn -> k_moe_fold.

    Covers:
      - Random BF16 activations and MXFP4 weights with mixed E8M0 scale bytes
      - Multiple active experts (experts 0, 11, and high expert ID 31)
      - Nonzero pair offsets (0, 2, 7) and distinct row counts (2, 5, 3)
      - Reverse-map fold with mixed local/remote top-4 slots (including a 0-local-expert row)
      - Inactive plan-entry WGs verifying no writes past total_pairs
    """
    rng = np.random.default_rng(303)
    k_group = kfd.load_kernel(BUILD / "k_moe_group8.bin")
    k_gu = kfd.load_kernel(BUILD / "k_moe_w4a16.bin")
    k_dn = kfd.load_kernel(BUILD / "k_moe_w4a16_dn.bin")
    k_fold = kfd.load_kernel(BUILD / "k_moe_fold.bin")

    # 3 active experts:
    #   expert 0  -> rows [0, 6]          (count=2, pair_off=0)
    #   expert 11 -> rows [0, 2, 3, 5, 7] (count=5, pair_off=2)
    #   expert 31 -> rows [2, 4, 7]       (count=3, pair_off=7)  <- high expert ID!
    #   row 1 has 0 local experts (tests fold early-skip on empty row)
    case_ids = np.array(
        [
            [0, 11, -1, -1],
            [-1, -1, -1, -1],
            [31, -1, 11, -1],
            [-1, 11, -1, -1],
            [-1, -1, -1, 31],
            [11, -1, -1, -1],
            [-1, 0, -1, -1],
            [11, -1, 31, -1],
        ],
        dtype=np.int32,
    )
    local_ids = np.full((8, 16), -1, dtype=np.int32)
    local_ids[:, :4] = case_ids
    local_w = rng.uniform(0.15, 0.95, size=(8, 16)).astype(np.float32)
    local_w[local_ids < 0] = 0.0

    # 1. Group routing table via k_moe_group8
    ids_buf = kfd.alloc(local_ids.nbytes)
    wts_buf = kfd.alloc(local_w.nbytes)
    plan_buf = kfd.alloc(4096)
    ids_buf.write_array(local_ids)
    wts_buf.write_array(local_w)
    plan_buf.write_array(np.full(1024, 0xCAFEF00D, dtype=np.uint32))

    kfd.dispatch(k_group, struct.pack("<4Q", plan_buf.va, ids_buf.va, wts_buf.va, 0), grid_x=32, block_x=32)
    plan_u32 = plan_buf.read_array(np.uint32, 1024)
    active, rev = _verify_group8_plan(plan_u32, case_ids, local_w)
    assert list(active) == [0, 11, 31]
    total_pairs = int(plan_u32[1])
    assert total_pairs == 10

    # 2. Allocate full 32-expert weight buffers so expert 31 uses its true ~288 MiB offset,
    #    and populate only the 3 active experts with random MXFP4 codes & mixed scale bytes.
    wg_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 2))
    sg_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 32))
    wu_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 2))
    su_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 32))
    wd_buf = kfd.alloc(N_LOCAL_EXPERTS * H_DIM * (INTER_DIM // 2))
    sd_buf = kfd.alloc(N_LOCAL_EXPERTS * H_DIM * (INTER_DIM // 32))

    weights_ref: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for eid in (0, 11, 31):
        # Mix distinct scale ranges per expert so any expert-offset/scale mixup fails loudly.
        lo = 113 + (eid % 4)
        cg, sg, wg = _make_mxfp4_expert(rng, INTER_DIM, H_DIM, scale_lo=lo, scale_hi=lo + 8)
        cu, su, wu = _make_mxfp4_expert(rng, INTER_DIM, H_DIM, scale_lo=lo, scale_hi=lo + 8)
        cd, sd, wd = _make_mxfp4_expert(rng, H_DIM, INTER_DIM, scale_lo=lo, scale_hi=lo + 8)
        _write_expert_slice(wg_buf, eid, cg)
        _write_expert_slice(sg_buf, eid, sg)
        _write_expert_slice(wu_buf, eid, cu)
        _write_expert_slice(su_buf, eid, su)
        _write_expert_slice(wd_buf, eid, cd)
        _write_expert_slice(sd_buf, eid, sd)
        weights_ref[eid] = (wg, wu, wd)

    x_bf16 = _f32_to_bf16(rng.normal(scale=0.5, size=(8, H_DIM)))
    shared_bf16 = _f32_to_bf16(rng.normal(scale=0.5, size=(8, H_DIM)))
    x_buf = kfd.alloc(x_bf16.nbytes)
    x_buf.write_array(x_bf16)

    sentinel = np.uint16(0xFFFF)
    gu_buf = kfd.alloc(32 * INTER_DIM * 2)
    dn_buf = kfd.alloc(32 * H_DIM * 2)
    gu_buf.write_array(np.full((32, INTER_DIM), sentinel, dtype=np.uint16))
    dn_buf.write_array(np.full((32, H_DIM), sentinel, dtype=np.uint16))
    shared_buf = kfd.alloc(shared_bf16.nbytes)
    shared_buf.write_array(shared_bf16)

    # 3. Dispatch k_moe_w4a16 (all 3072 cols for all 3 active experts + 4 inactive WGs)
    gu_wgs = 3 * (INTER_DIM // 16) + 4
    kfd.dispatch(
        k_gu,
        struct.pack("<8Q", gu_buf.va, wg_buf.va, sg_buf.va, wu_buf.va, su_buf.va, x_buf.va, plan_buf.va, 0),
        grid_x=gu_wgs * 128,
        block_x=128,
        lds_bytes=4096,
    )
    gu_got_u16 = gu_buf.read_array(np.uint16, (32, INTER_DIM))
    assert (gu_got_u16[total_pairs:, :] == sentinel).all(), "k_moe_w4a16 wrote past total_pairs"

    # Verify every active pair of k_moe_w4a16 against NumPy reference
    x_f32 = _bf16_to_f32(x_bf16)
    gu_ref_f32 = np.zeros((total_pairs, INTER_DIM), dtype=np.float32)
    pair_off = 0
    for eid in (0, 11, 31):
        rows, _ = np.where(case_ids == eid)
        wg, wu, _ = weights_ref[eid]
        src = x_f32[rows]
        gu_ref_f32[pair_off : pair_off + len(rows)] = _swiglu_oai_ref(src @ wg.T, src @ wu.T)
        pair_off += len(rows)

    gu_got_f32 = _bf16_to_f32(gu_got_u16[:total_pairs])
    np.testing.assert_allclose(gu_got_f32, _bf16_to_f32(_f32_to_bf16(gu_ref_f32)), rtol=1e-2, atol=2e-3)

    # 4. Dispatch k_moe_w4a16_dn directly on gu_buf (all 6144 cols for all 3 active experts + 4 inactive WGs)
    dn_wgs = 3 * (H_DIM // 16) + 4
    kfd.dispatch(
        k_dn,
        struct.pack("<8Q", dn_buf.va, wd_buf.va, sd_buf.va, 0, 0, gu_buf.va, plan_buf.va, 0),
        grid_x=dn_wgs * 128,
        block_x=128,
        lds_bytes=2048,
    )
    dn_got_u16 = dn_buf.read_array(np.uint16, (32, H_DIM))
    assert (dn_got_u16[total_pairs:, :] == sentinel).all(), "k_moe_w4a16_dn wrote past total_pairs"

    # Verify k_moe_w4a16_dn against NumPy reference (using actual BF16 gu output for isolated precision check)
    dn_ref_from_gu = np.zeros((total_pairs, H_DIM), dtype=np.float32)
    pair_off = 0
    for eid in (0, 11, 31):
        rows, _ = np.where(case_ids == eid)
        _, _, wd = weights_ref[eid]
        dn_ref_from_gu[pair_off : pair_off + len(rows)] = gu_got_f32[pair_off : pair_off + len(rows)] @ wd.T
        pair_off += len(rows)

    dn_got_f32 = _bf16_to_f32(dn_got_u16[:total_pairs])
    np.testing.assert_allclose(dn_got_f32, _bf16_to_f32(_f32_to_bf16(dn_ref_from_gu)), rtol=1e-2, atol=2e-3)

    # 5. Dispatch k_moe_fold on live dn_buf + live plan reverse map -> verify bit-exact fold & full pipeline!
    kfd.dispatch(
        k_fold,
        struct.pack("<4Q", shared_buf.va, dn_buf.va, plan_buf.va, wts_buf.va),
        grid_x=8 * H_DIM // 4,
        block_x=128,
    )
    fold_got_u16 = shared_buf.read_array(np.uint16, (8, H_DIM))

    # Row 1 had 0 local experts -> must remain bit-exact equal to shared_bf16[1]
    np.testing.assert_array_equal(fold_got_u16[1], shared_bf16[1])

    # Bit-exact check of k_moe_fold given dn_got_u16
    fold_acc = np.zeros((8, H_DIM), dtype=np.float32)
    for s in range(4):
        valid = rev[:, s] >= 0
        if np.any(valid):
            fold_acc[valid] += local_w[valid, s, None] * dn_got_f32[rev[valid, s]]
    fold_exact_u16 = _f32_to_bf16(_bf16_to_f32(shared_bf16) + fold_acc)
    np.testing.assert_array_equal(fold_got_u16, fold_exact_u16)

    # Full end-to-end numerical check from raw x_bf16 + weights_ref + shared_bf16
    e2e_acc = np.zeros((8, H_DIM), dtype=np.float32)
    for r in range(8):
        for s in range(4):
            eid = int(case_ids[r, s])
            if eid >= 0:
                wg, wu, wd = weights_ref[eid]
                inter = _bf16_to_f32(_f32_to_bf16(_swiglu_oai_ref(x_f32[r : r + 1] @ wg.T, x_f32[r : r + 1] @ wu.T)))
                down = _bf16_to_f32(_f32_to_bf16(inter @ wd.T))[0]
                e2e_acc[r] += local_w[r, s] * down
    e2e_ref_f32 = _bf16_to_f32(_f32_to_bf16(_bf16_to_f32(shared_bf16) + e2e_acc))
    np.testing.assert_allclose(_bf16_to_f32(fold_got_u16), e2e_ref_f32, rtol=1.5e-2, atol=3e-3)


@ep_only
def test_grouped_moe_one_row_and_eight_row_boundaries(kfd):
    """Test 1-row and full 8-row expert counts with nonzero pair offset and mixed scales.

    Uses a bounded emulator grid covering the first 2 column tiles (32 cols) of entry 1
    while exercising all 8 packed row IDs (row_ids_lo and row_ids_hi) and pair_offset = 1.
    """
    rng = np.random.default_rng(404)
    k_group = kfd.load_kernel(BUILD / "k_moe_group8.bin")
    k_gu = kfd.load_kernel(BUILD / "k_moe_w4a16.bin")
    k_dn = kfd.load_kernel(BUILD / "k_moe_w4a16_dn.bin")

    # Expert 1: 1 row (row 6 only, pair_off = 0)
    # Expert 30: all 8 rows (rows 0..7, pair_off = 1 -> writes pairs 1..8)
    case_ids = np.full((8, 4), -1, dtype=np.int32)
    case_ids[6, 0] = 1
    case_ids[:, 1] = 30
    local_ids = np.full((8, 16), -1, dtype=np.int32)
    local_ids[:, :4] = case_ids
    local_w = np.where(local_ids >= 0, 0.5, 0.0).astype(np.float32)

    ids_buf = kfd.alloc(local_ids.nbytes)
    wts_buf = kfd.alloc(local_w.nbytes)
    plan_buf = kfd.alloc(4096)
    ids_buf.write_array(local_ids)
    wts_buf.write_array(local_w)
    plan_buf.write_array(np.full(1024, 0xCAFEF00D, dtype=np.uint32))

    kfd.dispatch(k_group, struct.pack("<4Q", plan_buf.va, ids_buf.va, wts_buf.va, 0), grid_x=32, block_x=32)
    plan_u32 = plan_buf.read_array(np.uint32, 1024)
    active, _ = _verify_group8_plan(plan_u32, case_ids, local_w)
    assert list(active) == [1, 30] and int(plan_u32[1]) == 9

    wg_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 2))
    sg_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 32))
    wu_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 2))
    su_buf = kfd.alloc(N_LOCAL_EXPERTS * INTER_DIM * (H_DIM // 32))
    wd_buf = kfd.alloc(N_LOCAL_EXPERTS * H_DIM * (INTER_DIM // 2))
    sd_buf = kfd.alloc(N_LOCAL_EXPERTS * H_DIM * (INTER_DIM // 32))

    w_gu = {}
    w_dn = {}
    for eid in (1, 30):
        cg, sg, wg = _make_mxfp4_expert(rng, INTER_DIM, H_DIM, scale_lo=111, scale_hi=124)
        cu, su, wu = _make_mxfp4_expert(rng, INTER_DIM, H_DIM, scale_lo=111, scale_hi=124)
        cd, sd, wd = _make_mxfp4_expert(rng, H_DIM, INTER_DIM, scale_lo=111, scale_hi=124)
        _write_expert_slice(wg_buf, eid, cg)
        _write_expert_slice(sg_buf, eid, sg)
        _write_expert_slice(wu_buf, eid, cu)
        _write_expert_slice(su_buf, eid, su)
        _write_expert_slice(wd_buf, eid, cd)
        _write_expert_slice(sd_buf, eid, sd)
        w_gu[eid] = (wg, wu)
        w_dn[eid] = wd

    x_bf16 = _f32_to_bf16(rng.normal(scale=0.5, size=(8, H_DIM)))
    inter_bf16 = _f32_to_bf16(rng.normal(scale=0.5, size=(32, INTER_DIM)))
    x_buf = kfd.alloc(x_bf16.nbytes)
    x_buf.write_array(x_bf16)
    inter_buf = kfd.alloc(inter_bf16.nbytes)
    inter_buf.write_array(inter_bf16)

    sentinel = np.uint16(0xFFFF)
    gu_out = kfd.alloc(32 * INTER_DIM * 2)
    dn_out = kfd.alloc(32 * H_DIM * 2)
    gu_out.write_array(np.full((32, INTER_DIM), sentinel, dtype=np.uint16))
    dn_out.write_array(np.full((32, H_DIM), sentinel, dtype=np.uint16))

    # Bounded grid: all 192 tiles of entry 0 (expert 1, 1 row) + first 2 tiles (32 cols) of entry 1 (expert 30, 8 rows)
    kfd.dispatch(
        k_gu,
        struct.pack("<8Q", gu_out.va, wg_buf.va, sg_buf.va, wu_buf.va, su_buf.va, x_buf.va, plan_buf.va, 0),
        grid_x=((INTER_DIM // 16) + 2) * 128,
        block_x=128,
        lds_bytes=4096,
    )
    gu_got = gu_out.read_array(np.uint16, (32, INTER_DIM))
    assert (gu_got[9:, :] == sentinel).all()
    assert (gu_got[1:9, 32:] == sentinel).all()

    x_f32 = _bf16_to_f32(x_bf16)
    wg1, wu1 = w_gu[1]
    ref_e1 = _swiglu_oai_ref(x_f32[6:7] @ wg1.T, x_f32[6:7] @ wu1.T)
    np.testing.assert_allclose(_bf16_to_f32(gu_got[0:1]), _bf16_to_f32(_f32_to_bf16(ref_e1)), rtol=1e-2, atol=2e-3)

    wg30, wu30 = w_gu[30]
    ref_e30 = _swiglu_oai_ref(x_f32 @ wg30[:32].T, x_f32 @ wu30[:32].T)
    np.testing.assert_allclose(
        _bf16_to_f32(gu_got[1:9, :32]), _bf16_to_f32(_f32_to_bf16(ref_e30)), rtol=1e-2, atol=2e-3
    )

    # Bounded grid for dn: all 384 tiles of entry 0 (expert 1, pair 0) + first 2 tiles (32 cols) of entry 1 (expert 30, pairs 1..8)
    kfd.dispatch(
        k_dn,
        struct.pack("<8Q", dn_out.va, wd_buf.va, sd_buf.va, 0, 0, inter_buf.va, plan_buf.va, 0),
        grid_x=((H_DIM // 16) + 2) * 128,
        block_x=128,
        lds_bytes=2048,
    )
    dn_got = dn_out.read_array(np.uint16, (32, H_DIM))
    assert (dn_got[9:, :] == sentinel).all()
    assert (dn_got[1:9, 32:] == sentinel).all()

    inter_f32 = _bf16_to_f32(inter_bf16)
    ref_dn1 = inter_f32[0:1] @ w_dn[1].T
    np.testing.assert_allclose(_bf16_to_f32(dn_got[0:1]), _bf16_to_f32(_f32_to_bf16(ref_dn1)), rtol=1e-2, atol=2e-3)

    ref_dn30 = inter_f32[1:9] @ w_dn[30][:32].T
    np.testing.assert_allclose(
        _bf16_to_f32(dn_got[1:9, :32]), _bf16_to_f32(_f32_to_bf16(ref_dn30)), rtol=1e-2, atol=2e-3
    )


@pytest.mark.parametrize("kernel,width", [("k_moe_w4a16", INTER_DIM), ("k_moe_w4a16_dn", H_DIM)])
def test_expert_tile_coverage(kernel, width):
    """Exhaustively check the compiled tile-index division including inactive entries."""
    image = BUILD / (kernel + ".bin")
    mc = shutil.which(os.environ.get("LLVM_MC", "/opt/rocm/llvm/bin/llvm-mc")) or shutil.which("llvm-mc")
    if not image.is_file() or not mc:
        pytest.skip("Requires the grouped build and llvm-mc")
    if (
        "gfx1250"
        not in subprocess.run(
            [mc, "-triple=amdgcn", "-mcpu=help"],
            check=False,
            input="",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ).stdout
    ):
        pytest.skip("Requires gfx1250 support in llvm-mc")
    code = subprocess.check_output(
        [mc, "-triple=amdgcn", "-mcpu=gfx1250", "-disassemble"],
        input="0x" + image.read_bytes()[256:].hex(" ").replace(" ", " 0x"),
        text=True,
    )

    def literal(pattern):
        match = re.search(pattern, code)
        assert match, pattern
        return int(match[1], 0)

    scale = literal(r"s_mov_b32 s3, (0x[0-9a-f]+|[0-9]+)")
    shift = literal(r"s_lshr_b32 s3, s3, ([0-9]+)")
    tiles = literal(r"s_mov_b32 s28, (?:lit\()?(0x[0-9a-f]+|[0-9]+)")
    if TP_EXPERTS:
        # Gate+up splits N by 4 (16 cols/WG -> 48 tiles); TP down pairs 2 waves x 32 cols (64 cols/WG -> 96 tiles).
        width //= 4
    assert tiles == width // 16
    for group in range(32 * tiles):
        entry = ((group * scale) & 0xFFFFFFFF) >> shift
        assert (entry, group - entry * tiles) == divmod(group, width // 16)


def test_loader_packs_expert_panels(tmp_path):
    """Exercise the actual x86 loader code, including unaligned source tensors."""
    import ctypes

    folder = Path(__file__).resolve().parent
    obj = tmp_path / "pack.o"
    lib = tmp_path / "pack.so"
    asm = tmp_path / "pack.asm"
    asm.write_text(
        "bits 64\nsection .text\n%define MM_CHUNK_PREFILL 1\n"
        "global pack_dense_weights_strided, pack_expert_weights, pack_expert_scales\n"
        'global pack_expert_weights_strided, pack_expert_scales_strided\n%include "moe_pack.inc"\n'
    )
    subprocess.run(["nasm", "-felf64", "-o", obj, asm], cwd=folder, check=True)
    subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", lib, obj], check=True)
    loader = ctypes.CDLL(str(lib))
    rng = np.random.default_rng(219)
    # MXFP8 panels preserve both halves of each 32-element tile in order.
    # Include row shards, column shards with a larger source pitch, and
    # the replicated index K. Scales use the same packer as the experts.
    for n, k, axis in [(128, 6144, None), (512, 6144, 0), (64, 8192, 1), (64, 3072, 1)]:
        for pack, width, block in [
            (loader.pack_dense_weights_strided, k, 32),
            (loader.pack_expert_scales_strided, k // 32, 4),
        ]:
            pack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
            pack.restype = None
            raw = rng.integers(0, 256, size=n * width + 1, dtype=np.uint8)
            src = raw[1:].reshape(n, width)
            for shard in [src] if axis is None else np.split(src, 4, axis):
                rows, cols = shard.shape
                dst = np.full(shard.size + 128, 0xA5, np.uint8)
                pack(dst.ctypes.data + 64, shard.ctypes.data, cols, rows, width)
                ref = shard.reshape(rows // 16, 16, cols // block, block).transpose(0, 2, 1, 3)
                np.testing.assert_array_equal(dst[64:-64], ref.ravel())
                assert np.all(dst[:64] == 0xA5) and np.all(dst[-64:] == 0xA5)

    for n, k in [(3072, 6144), (6144, 3072)]:
        codes = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        scales = rng.integers(0, 256, size=(n, k // 32), dtype=np.uint8)
        weights, factors = _pack_expert(codes, scales)
        for fn, src, expected in (
            (loader.pack_expert_weights, codes, weights),
            (loader.pack_expert_scales, scales, factors),
        ):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
            fn.restype = None
            raw = np.empty(src.size + 1, np.uint8)
            raw[1:] = src.ravel()
            dst = np.full(src.size + 128, 0xA5, np.uint8)
            fn(dst.ctypes.data + 64, raw.ctypes.data + 1, src.shape[1], n)
            assert np.all(dst[:64] == 0xA5) and np.all(dst[-64:] == 0xA5)
            np.testing.assert_array_equal(dst[64:-64], expected.ravel())

            # Tensor shards select rows in gate/up and columns in down.
            pack = getattr(loader, fn.__name__ + "_strided")
            pack.argtypes = [*fn.argtypes, ctypes.c_uint]
            pack.restype = None
            axis = int(n == H_DIM)
            for rank in range(4):
                shard = np.split(src, 4, axis=axis)[rank]
                offset = shard.ctypes.data - src.ctypes.data
                dst = np.full(shard.size + 128, 0xA5, np.uint8)
                pack(dst.ctypes.data + 64, raw.ctypes.data + 1 + offset, shard.shape[1], shard.shape[0], src.shape[1])
                ref = _pack_expert(np.split(codes, 4, axis)[rank], np.split(scales, 4, axis)[rank])
                np.testing.assert_array_equal(dst[64:-64], ref[int(src is scales)].ravel())
                assert np.all(dst[:64] == 0xA5) and np.all(dst[-64:] == 0xA5)


@pytest.mark.skipif(not TP_EXPERTS, reason="Build with TP_EXPERTS=1 and chunk-kernels")
def test_tensor_expert_pipeline(kfd):
    """Check one rank's projections, plan and fold across all three row layouts."""
    rng = np.random.default_rng(77)
    H = H_DIM
    J = 768
    experts = (0, 31, 64, 92, 127)
    route = np.full((64, 16), 0xDEADBEEF, "u4")
    for i in range(64):
        route[i, :4] = rng.choice(experts, size=4, replace=False)
    wts = np.zeros((64, 16), "f4")
    wts[:, :4] = rng.integers(1, 9, size=(64, 4)).astype("f4") / 8
    x = _f32_to_bf16(rng.normal(0, 0.28, (64, H)))
    shared = _f32_to_bf16(rng.normal(0, 0.17, (64, H)))

    def upload(v):
        b = kfd.alloc(v.nbytes)
        b.write_array(v)
        return b

    def projection(n, k):
        w, s = kfd.alloc(128 * n * k // 2), kfd.alloc(128 * n * k // 32)
        ref = {}
        for e in experts:
            packed, scales, ref[e] = _make_mxfp4_expert(rng, n, k, 116, 121)
            _write_expert_slice(w, e, packed)
            _write_expert_slice(s, e, scales)
        return w, s, ref

    gate, sg, wg = projection(J, H)
    up, su, wu = projection(J, H)
    down, sd, wd = projection(H, J)
    ids, wt, xx = map(upload, [route, wts, x])
    a = kfd.alloc(257 * J * 2)
    y = kfd.alloc(257 * H * 2)
    plan = kfd.alloc(41024)
    out = kfd.alloc(shared.nbytes)
    prior = []
    for m in (1, 8, 64):
        root = BUILD if m < 64 else BUILD / "large"

        def run(name, args, groups, block, lds=0):
            kfd.dispatch(
                kfd.load_kernel(root / ("k_moe_" + name + ".bin")),  # noqa: B023
                args,
                grid_x=groups * block,
                block_x=block,
                lds_bytes=lds,
            )

        out.write_array(shared)
        plan.write_array(np.full(41024 // 4, 0xFFFFFFFF, "u4"))
        a.write_array(np.full((257, J), 0xFFFF, "u2"))
        y.write_array(np.full((257, H), 0xFFFF, "u2"))
        if m < 64:
            run("group" + str(m), struct.pack("<4Q", plan.va, ids.va, wt.va, 0), 1, 32)
        else:
            run("group_chunk", struct.pack("<2Q2IQ", plan.va, ids.va, m, m // 32, 0), 1, m, 17408)
        p = plan.read_array("u4", (41024 // 4,))
        num = int(p[0])
        off = (0x840 if m < 64 else 0x6000) // 4
        rev = p[off : off + 4 * m].reshape(m, 4)
        assert p[1] == 4 * m and sorted(rev.ravel()) == list(range(4 * m))
        assert np.all(p[-16:] == 0xFFFFFFFF)
        run(
            "w4a16",
            struct.pack("<8Q", a.va, gate.va, sg.va, up.va, su.va, xx.va, plan.va, 0),
            num * 48 + 3,
            128,
            4096 if m < 64 else 8192,
        )
        ag = a.read_array("u2", (257, J))
        assert np.all(ag[m * 4 :] == 65535)
        run("w4a16_dn", struct.pack("<8Q", y.va, down.va, sd.va, 0, 0, a.va, plan.va, 0), num * 96 + 3, 64)
        yg = y.read_array("u2", (257, H))
        assert np.all(yg[m * 4 :] == 65535)
        run("fold", struct.pack("<4Q", out.va, y.va, plan.va, wt.va), m * 12, 128)
        z = out.read_array("u2", (64, H))
        assert np.all(z[m:] == shared[m:])
        for e in experts:
            i, j = np.where(route[:m, :4] == e)
            if not i.size:
                continue
            ii = rev[i, j]
            src = _bf16_to_f32(x[i])
            ar = _f32_to_bf16(_swiglu_oai_ref(src @ wg[e].T, src @ wu[e].T))
            yr = _f32_to_bf16(_bf16_to_f32(ag[ii]) @ wd[e].T)
            np.testing.assert_allclose(_bf16_to_f32(ag[ii]), _bf16_to_f32(ar), rtol=0.01, atol=0.002)
            np.testing.assert_allclose(_bf16_to_f32(yg[ii]), _bf16_to_f32(yr), rtol=0.01, atol=0.002)
        calc = np.zeros((m, H), dtype="f4")
        for j in range(4):
            calc += _bf16_to_f32(yg[rev[:, j]]) * wts[:m, j : j + 1]
        np.testing.assert_array_equal(z[:m], _f32_to_bf16(_bf16_to_f32(shared[:m]) + calc))
        for old in prior:
            np.testing.assert_array_equal(z[: len(old)], old)
        prior.append(z[:m].copy())
