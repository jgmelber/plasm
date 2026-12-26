# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU rocjitsu tie-handling regression tests for all 8 gfx1250 Muse Spark routers.

Run via:
    mirage run --in-process --profile mi450x --cpu-thread-budget 2 -- \
        pytest -v arch/gfx1250/engines/muse_spark/test_muse_router_rocjitsu.py
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import (
    RocjitsuKFD,
    assemble_nasm,
    in_mirage_session,
    verify_objdump,
)

pytestmark = pytest.mark.skipif(
    not in_mirage_session(),
    reason="Must run inside `mirage run --in-process --profile mi450x`",
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
OUT_MULT = np.float32(1.0 / np.sqrt(32.0))


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch="gfx1250") as dev:
        yield dev


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _make_tie_cases():
    """Return (name, logits_f32[256], bias_f32[256], expected_all_top8, expected_local_rank0)."""
    cases = []

    # Case 1: 8-way exact tie across distinct Wave32 lanes inside rank 0 [0..31]
    tied8 = [0, 1, 2, 5, 9, 13, 17, 29]
    logits1 = np.full(256, -4.0, dtype=np.float32)
    bias1 = np.zeros(256, dtype=np.float32)
    logits1[tied8] = 4.0
    cases.append(("8way_same_score", logits1, bias1, tied8, tied8))

    # Case 2: Equal selection score (score + bias) across lanes with distinct unbiased scores
    logits2 = np.full(256, -12.0, dtype=np.float32)
    bias2 = np.zeros(256, dtype=np.float32)
    tied3 = [0, 1, 2]
    logits2[0] = np.float32(0.0)
    logits2[1] = np.float32(8.0)
    logits2[2] = np.float32(-8.0)
    target_sel = np.float32(2.0)
    for e in tied3:
        s_e = np.float32(1.0 / (1.0 + np.exp(-float(logits2[e]) * float(OUT_MULT))))
        bias2[e] = np.float32(target_sel - s_e)
    others = [4, 7, 11, 19, 25]
    for rank, e in enumerate(others):
        logits2[e] = np.float32(4.0 - 0.5 * rank)
        bias2[e] = np.float32(0.5)
    cases.append(("3way_distinct_score", logits2, bias2, tied3 + others, tied3 + others))

    # Case 3: Cross-EP-rank 8-way tie (4 local in [0..31] + 4 remote in [32..255])
    # Verifies EP filter preserves all 4 local winners and global sum8 includes all 8.
    local4 = [0, 5, 17, 29]
    remote4 = [32, 65, 130, 225]
    logits3 = np.full(256, -4.0, dtype=np.float32)
    bias3 = np.zeros(256, dtype=np.float32)
    logits3[local4 + remote4] = 4.0
    cases.append(("8way_cross_ep_rank", logits3, bias3, local4 + remote4, local4))

    return cases


def _ref_weights(logits: np.ndarray, top8_ids: list[int]) -> dict[int, float]:
    scores = _sigmoid_f64(logits * OUT_MULT)
    sel_scores = scores[top8_ids]
    denom = float(sel_scores.sum()) + 1e-15
    return {e: float(scores[e] / denom) for e in top8_ids}


def _check_direct_router(
    ids_got: np.ndarray,
    w_got: np.ndarray,
    logits: np.ndarray,
    expected_all: list[int],
    expected_local: list[int],
    tag: str,
):
    local_got = [int(x) for x in ids_got if int(x) >= 0]
    assert sorted(local_got) == sorted(expected_local), (
        f"{tag}: dropped/duplicated tied experts: got {ids_got.tolist()}, expected local {expected_local}"
    )
    ref = _ref_weights(logits, expected_all)
    for idx, w in zip(ids_got.tolist(), w_got.astype(np.float64)):
        if idx >= 0:
            np.testing.assert_allclose(
                w, ref[idx], atol=2e-4, rtol=2e-4, err_msg=f"{tag}: weight mismatch for expert {idx}"
            )
        else:
            assert w == 0.0, f"{tag}: remote slot expected weight 0.0, got {w}"


def _check_dedup_router(
    compact_ids: np.ndarray,
    compact_w: np.ndarray,
    n_active: int | None,
    logits: np.ndarray,
    expected_all: list[int],
    expected_local: list[int],
    tag: str,
    b_stride: int = 8,
):
    active_ids = [int(x) for x in compact_ids if int(x) >= 0]
    if n_active is not None:
        assert n_active == len(expected_local), (
            f"{tag}: n_active={n_active}, expected {len(expected_local)} (ids={active_ids})"
        )
    assert sorted(active_ids) == sorted(expected_local), (
        f"{tag}: dropped/duplicated tied experts: got {active_ids}, expected local {expected_local}"
    )
    ref = _ref_weights(logits, expected_all)
    w_mat = compact_w.reshape(32, b_stride).astype(np.float64)
    for row, eid in enumerate(active_ids):
        np.testing.assert_allclose(
            w_mat[row, 0], ref[eid], atol=2e-4, rtol=2e-4, err_msg=f"{tag}: weight mismatch for expert {eid}"
        )


def _make_identity_remap(ep_rank: int = 0) -> np.ndarray:
    """Identity EP8 remap: expert e -> owner = e // 32, local_id = e % 32."""
    tbl = np.zeros(256, dtype=np.uint8)
    for e in range(256):
        tbl[e] = ((e // 32) << 5) | (e % 32)
    return tbl


@pytest.mark.parametrize("with_remap", [False, True])
def test_k_moe_router_muse_ties(kfd, tmp_path, with_remap):
    name = "k_moe_router_muse_remap.asm" if with_remap else "k_moe_router_muse.asm"
    bin_path = assemble_nasm(KERNELS_DIR / name, out_bin=tmp_path / (name + ".bin"))
    verify_objdump(bin_path, arch="gfx1250", skip_desc=256)
    kbuf = kfd.load_kernel(bin_path)

    ids_buf = kfd.alloc(32)
    w_buf = kfd.alloc(32)
    logits_buf = kfd.alloc(256 * 4)
    bias_buf = kfd.alloc(256 * 4)
    remap_buf = kfd.alloc(256)
    remap_buf.write_array(_make_identity_remap())

    for cname, logits, bias, expected_all, expected_local in _make_tie_cases():
        logits_buf.write_array(logits)
        bias_buf.write_array(bias)
        if with_remap:
            for remap_va, mode in ((0, "contig"), (remap_buf.va, "remap")):
                ka = struct.pack(
                    "<QQQIIfIQQQ",
                    ids_buf.va,
                    w_buf.va,
                    logits_buf.va,
                    0,
                    32,
                    float(OUT_MULT),
                    1,
                    bias_buf.va,
                    remap_va,
                    0,
                )
                kfd.dispatch(kbuf, ka, grid_x=32, block_x=32, lds_bytes=0)
                _check_direct_router(
                    ids_buf.read_array(np.int32, 8),
                    w_buf.read_array(np.float32, 8),
                    logits,
                    expected_all,
                    expected_local,
                    f"{name}[{cname},{mode}]",
                )
        else:
            ka = struct.pack(
                "<QQQIIfIQ",
                ids_buf.va,
                w_buf.va,
                logits_buf.va,
                0,
                32,
                float(OUT_MULT),
                1,
                bias_buf.va,
            )
            kfd.dispatch(kbuf, ka, grid_x=32, block_x=32, lds_bytes=0)
            _check_direct_router(
                ids_buf.read_array(np.int32, 8),
                w_buf.read_array(np.float32, 8),
                logits,
                expected_all,
                expected_local,
                f"{name}[{cname}]",
            )


@pytest.mark.parametrize(
    "kernel_name,kind",
    [
        ("k_reduce_router_dedup_b8.asm", "b8"),
        ("k_reduce_router_dedup_b8_remap.asm", "b8_remap"),
        ("k_reduce_router_dedup_b16.asm", "b16"),
        ("k_reduce_router_dedup_pipe_b8.asm", "pipe_b8"),
    ],
)
def test_k_reduce_router_dedup_ties(kfd, tmp_path, kernel_name, kind):
    bin_path = assemble_nasm(KERNELS_DIR / kernel_name, out_bin=tmp_path / (kernel_name + ".bin"))
    verify_objdump(bin_path, arch="gfx1250", skip_desc=256)
    kbuf = kfd.load_kernel(bin_path)

    row_stride = 768
    b_stride = 1 if kind == "b16" else 8
    lds_bytes = 1024 if kind == "b16" else 512

    c_ids = kfd.alloc(32 * 4)
    c_w = kfd.alloc(32 * max(b_stride, 8) * 4)
    sk_buf = kfd.alloc(row_stride * 4)
    bias_buf = kfd.alloc(256 * 4)
    n_act_buf = kfd.alloc(16)
    remap_buf = kfd.alloc(256)
    remap_buf.write_array(_make_identity_remap())

    for cname, logits, bias, expected_all, expected_local in _make_tie_cases():
        sk = np.zeros(row_stride, dtype=np.float32)
        sk[:256] = logits
        sk_buf.write_array(sk)
        bias_buf.write_array(bias)

        modes = [(0, "contig"), (remap_buf.va, "remap")] if kind == "b8_remap" else [(0, "contig")]
        for remap_va, mode in modes:
            c_ids.write_array(np.full(32, -1, dtype=np.int32))
            c_w.write_array(np.zeros(32 * max(b_stride, 8), dtype=np.float32))
            n_act_buf.write_array(np.zeros(4, dtype=np.uint32))

            base = struct.pack(
                "<QQQQQIIfIII",
                c_ids.va,
                c_w.va,
                sk_buf.va,
                bias_buf.va,
                n_act_buf.va,
                0,
                32,
                float(OUT_MULT),
                1,
                1,
                row_stride,
            )
            if kind == "b8_remap":
                ka = base + struct.pack("<QQ", remap_va, 0)
            elif kind == "pipe_b8":
                ka = base + struct.pack("<QII", 0, 0, 0)  # pipe flag ptr=0 -> skip wait
            else:
                ka = base
            kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=lds_bytes)
            got_ids = c_ids.read_array(np.int32, 32)
            got_w = c_w.read_array(np.float32, 32 * b_stride)
            got_n = int(n_act_buf.read_array(np.uint32, 1)[0])
            _check_dedup_router(
                got_ids,
                got_w,
                got_n,
                logits,
                expected_all,
                expected_local,
                f"{kernel_name}[{cname},{mode}]",
                b_stride=b_stride,
            )


@pytest.mark.parametrize(
    "kernel_name,ka_size",
    [
        ("k_reduce_router_dedup_preexp_33wg_b8.asm", 208),
        ("k_reduce_router_dedup_preexp_33wg_dev_b8.asm", 224),
    ],
)
def test_k_reduce_router_dedup_preexp_33wg_ties(kfd, tmp_path, kernel_name, ka_size):
    bin_path = assemble_nasm(KERNELS_DIR / kernel_name, out_bin=tmp_path / (kernel_name + ".bin"))
    verify_objdump(bin_path, arch="gfx1250", skip_desc=256)
    kbuf = kfd.load_kernel(bin_path)

    row_stride = 768
    c_ids = kfd.alloc(32 * 4)
    c_w = kfd.alloc(32 * 8 * 4)
    sk_buf = kfd.alloc(row_stride * 4)
    bias_buf = kfd.alloc(256 * 4)
    remap_buf = kfd.alloc(256)
    remap_buf.write_array(_make_identity_remap())

    # Pre-populated dummy Lamport inbox + ssq_scratch so WGs 0..3 (B=1, out_fp4=0, out_bf16=0)
    # complete immediately without spinning, while WG 4 runs .router_dedup_wg.
    inbox_buf = kfd.alloc(16384)
    inbox_buf.write_array(np.full(16384 // 4, 0x3F803F80, dtype=np.uint32))
    ssq_buf = kfd.alloc(2048)
    ssq_buf.write_array(np.full(2048 // 4, 0x3F800000, dtype=np.uint32))

    for cname, logits, bias, expected_all, expected_local in _make_tie_cases():
        sk = np.zeros(row_stride, dtype=np.float32)
        sk[:256] = logits
        sk_buf.write_array(sk)
        bias_buf.write_array(bias)

        for remap_va, mode in ((0, "contig"), (remap_buf.va, "remap")):
            c_ids.write_array(np.full(32, -1, dtype=np.int32))
            c_w.write_array(np.zeros(32 * 8, dtype=np.float32))

            ka = bytearray(ka_size)
            # +0x00..+0x47: out_fp4=0, out_scale=0, out_bf16=0, sk_partials, pre_norm_w=0,
            # B=1, split_k=1, row_stride=768, col_offset=256, my_rank=0, cur_slot=0, clr_slot=8192, eps=1e-5
            struct.pack_into(
                "<QQQQQIIIIIIIf",
                ka,
                0x00,
                0,
                0,
                0,
                sk_buf.va,
                0,
                1,
                1,
                row_stride,
                256,
                0,
                0,
                8192,
                1e-5,
            )
            # +0x50..+0x8F: inbox_p0..inbox_p7
            for p in range(8):
                struct.pack_into("<Q", ka, 0x50 + p * 8, inbox_buf.va)
            # +0x90..+0x9F: ssq_scratch, cur_ssq_off=0, clr_ssq_off=512
            struct.pack_into("<QII", ka, 0x90, ssq_buf.va, 0, 512)
            # +0xA0..+0xC7: compact_ids_out, compact_w_out, router_bias, ep_remap_layer, epg=32, out_mult
            struct.pack_into(
                "<QQQQIf",
                ka,
                0xA0,
                c_ids.va,
                c_w.va,
                bias_buf.va,
                remap_va,
                32,
                float(OUT_MULT),
            )
            # (+0xD0..+0xDF left 0 for dev_b8 -> skip producer wait)

            kfd.dispatch(kbuf, bytes(ka), grid_x=5 * 256, block_x=256, lds_bytes=512)
            got_ids = c_ids.read_array(np.int32, 32)
            got_w = c_w.read_array(np.float32, 32 * 8)
            _check_dedup_router(
                got_ids, got_w, None, logits, expected_all, expected_local, f"{kernel_name}[{cname},{mode}]", b_stride=8
            )
