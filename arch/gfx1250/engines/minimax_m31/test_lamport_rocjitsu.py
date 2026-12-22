# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SPX Lamport reduction regression cases. Never remove a peer on hardware."""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

BUILD = Path(__file__).resolve().parent / "build"


def kernel_path(rows):
    mode = BUILD / ".spx_tp4"
    if not mode.exists() or mode.read_text().strip() != "1":
        pytest.skip("Build with SPX_TP4=1")
    suffix = "_prefill" if rows == 8 else ""
    return BUILD / f"k_lamport_ar_8gpu_res{suffix}.bin"


@pytest.mark.parametrize("rows", [1, 8])
def test_poll_budget(rows):
    # Check each s_mov_b32 s39, literal after the kernel descriptor.
    data = kernel_path(rows).read_bytes()[256:]
    words = struct.unpack(f"<{len(data) // 4}I", data)
    counts = [words[i + 1] for i, op in enumerate(words) if op == 0xBEA700FF]
    assert counts
    for count in counts:
        # Design envelope per poll: the 150 and 400 below (ns). The host wait is a spin
        # count too, so these are estimates, not a wall-clock guarantee.
        assert count * 150 >= 12_000_000
        assert 120 * count * 400 <= 5_600_000_000


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure Lamport ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        test_reduction(1, False)
    with pytest.raises(pytest.skip.Exception):
        test_t4_disjoint_shape_rings_no_stale_data()


@pytest.mark.parametrize(("rows", "missing"), [(1, False), (8, False), (1, True)])
def test_reduction(rows, missing):
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Requires an in-process Mirage ROCjitsu session, including for missing peers")
    path = kernel_path(rows)
    if (BUILD / ".bf16_act").read_text().strip() != "1":
        pytest.skip("Build with BF16_ACT=1")
    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        n = rows * 256
        slot = 4 * n * 4
        out, residual, local = kfd.alloc(n * 4), kfd.alloc(n * 4), kfd.alloc(n * 2)
        peers = [kfd.alloc(3 * slot) for _ in range(4)]
        error = kfd.alloc(64)
        error.zero()
        sentinel = 0x80000000
        inbox = np.full((3, 4, n), sentinel, dtype=np.uint32)
        for peer in peers:
            peer.write_array(inbox.ravel())
        inbox[2].fill(0x3F800000)
        rng = np.random.default_rng(77 + rows)
        bypass = rng.standard_normal(n).astype(np.float32)
        values = rng.standard_normal((4, n)).astype(np.float32)
        values[0, 0] = -0.0
        packed = (values[0].view(np.uint32) >> 16).astype(np.uint16)
        values[0] = (packed.astype(np.uint32) << 16).view(np.float32)
        residual.write_array(bypass)
        local.write_array(packed)
        start = 2 if missing else 1
        inbox[0, start:] = values[start:].view(np.uint32)
        peers[0].write_array(inbox.ravel())
        args = struct.pack(
            "<11Q4IQ", out.va, residual.va, local.va, *(p.va for p in peers), 0, 0, 0, 0, 256, 0, 0, 2 * slot, error.va
        )
        kfd.dispatch(kfd.load_kernel(path), args, grid_x=64 * rows, block_x=64)
        assert error.read_array(np.uint32, 1)[0] == int(missing)
        np.testing.assert_array_equal(peers[0].read_array(np.uint32, 4 * n, offset=2 * slot), sentinel)
        if not missing:
            assert peers[1].read_array(np.uint32, 1)[0] == 0
            np.testing.assert_allclose(out.read_array(np.float32, n), bypass + values.sum(0), atol=1e-5)


def test_t4_disjoint_shape_rings_no_stale_data():
    """Run real T4 fused (>=32) & unfused (<32) Lamport AR kernels across 8 -> 1 -> 8 -> 4
    shape transitions on per-shape disjoint 3-slot rings with ZERO CPU re-clears between steps."""
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Requires an in-process Mirage ROCjitsu session")
    fused_path = BUILD / "t4" / "k_lamport_ar_8gpu_res_t4.bin"
    unfused_path = BUILD / "t4" / "k_lamport_ar_8gpu_res_unfused_t4.bin"
    if not fused_path.exists() or not unfused_path.exists():
        pytest.skip("Build T4 kernels first (make SPX_TP4=1 ...)")

    H = 6144
    sentinel = np.uint32(0x80000000)
    # Cover both verify multiples of 16 (64 -> 16 -> 64 -> 32) and draft multiples of 7 (56 -> 7 -> 56 -> 28)
    shapes_ordered = [7, 16, 28, 32, 56, 64]
    seq = [64, 16, 64, 32, 64, 16, 32, 56, 7, 56, 28, 56, 7, 28]

    shape_off = {}
    total_bytes = 0
    for m in shapes_ordered:
        shape_off[m] = total_bytes
        total_bytes += 3 * 4 * m * H * 4

    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        k_fused = kfd.load_kernel(fused_path)
        k_unfused = kfd.load_kernel(unfused_path)
        max_m = max(shapes_ordered)
        out = kfd.alloc(max_m * H * 4)
        residual = kfd.alloc(max_m * H * 4)
        local = kfd.alloc(max_m * H * 2)
        error = kfd.alloc(64)
        error.zero()

        # Allocate ONE disjoint-rings slab per peer, initialized ONCE to SENTINEL (never re-cleared)
        peer0 = kfd.alloc(total_bytes)
        peer_sink = kfd.alloc(3 * 4 * max_m * H * 4)
        init_sent = np.full(total_bytes // 4, sentinel, dtype=np.uint32)
        peer0.write_array(init_sent)

        call_idx = {m: 0 for m in shapes_ordered}
        rng = np.random.default_rng(20261216)

        for step_i, m in enumerate(seq):
            # Run 2 calls per step (2 % 3 == 2 -> forces phase wrap across all 3 slots on revisits)
            for _ in range(2):
                c = call_idx[m]
                call_idx[m] = c + 1
                n = m * H
                msg_b = n * 4
                slot_b = 4 * msg_b
                cur_sb = (c % 3) * slot_b
                clr_sb = ((c + 2) % 3) * slot_b
                base_off = shape_off[m]

                # 1. Assert cur_slot in peer0 is strictly SENTINEL before this call pushes (zero stale data)
                cur_view = peer0.read_array(np.uint32, 4 * n, offset=base_off + cur_sb)
                assert np.all(cur_view == sentinel), f"Stale data in cur_slot at step {step_i} M={m} c={c}"

                # 2. Populate local + residual + peer ranks 1..3 in peer0's cur_slot
                bypass = rng.standard_normal(n).astype(np.float32) * 0.25
                vals = rng.standard_normal((4, n)).astype(np.float32) * 0.25
                vals[0, 0] = -0.0
                packed = (vals[0].view(np.uint32) >> 16).astype(np.uint16)
                vals[0] = (packed.astype(np.uint32) << 16).view(np.float32)
                residual.write_array(bypass)
                local.write_array(packed)
                # Write ranks 1..3 directly into peer0's cur_slot (rank 0 pushes its own slice)
                peer_words = vals[1:4].view(np.uint32).copy()
                peer_words[peer_words == sentinel] = 0
                peer0.write_array(peer_words.ravel(), offset=base_off + cur_sb + msg_b)

                p0_va = peer0.va + base_off
                if m >= 32:
                    # Fused T4 AR (176 B kernarg, 1 WG/row, block_x=256, lds=32)
                    args = struct.pack(
                        "<11Q4I6Q4IQ",
                        out.va,
                        residual.va,
                        local.va,
                        p0_va,
                        peer_sink.va,
                        peer_sink.va,
                        peer_sink.va,
                        0,
                        0,
                        0,
                        0,
                        H,
                        0,
                        cur_sb,
                        clr_sb,
                        error.va,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0x358637BD,
                        0,
                        0,
                        m,
                        0,
                    )
                    kfd.dispatch(k_fused, args, grid_x=m * 256, block_x=256, lds_bytes=32)
                else:
                    # Unfused T4 AR (112 B kernarg, 24 WGs/row, block_x=64, lds=0)
                    args = struct.pack(
                        "<11Q4IQ",
                        out.va,
                        residual.va,
                        local.va,
                        p0_va,
                        peer_sink.va,
                        peer_sink.va,
                        peer_sink.va,
                        0,
                        0,
                        0,
                        0,
                        n,
                        0,
                        cur_sb,
                        clr_sb,
                        error.va,
                    )
                    kfd.dispatch(k_unfused, args, grid_x=(n // 256) * 64, block_x=64, lds_bytes=0)

                assert error.read_array(np.uint32, 1)[0] == 0
                got = out.read_array(np.float32, n)
                expected = bypass + vals.sum(axis=0)
                np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)
                # 3. Verify clr_slot was cleared to SENTINEL across all 4 ranks x all M rows
                clr_view = peer0.read_array(np.uint32, 4 * n, offset=base_off + clr_sb)
                assert np.all(clr_view == sentinel), f"clr_slot not cleared at step {step_i} M={m} c={c}"
