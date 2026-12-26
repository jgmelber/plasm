# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check tied router selections across lanes and EP ranks in CPU ROCjitsu."""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

BUILD = Path(__file__).resolve().parent / "build"


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure router ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        test_tied_experts(1)


@pytest.mark.parametrize("rows", [1, 8])
def test_tied_experts(rows):
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Run inside Mirage with the in-process ROCjitsu emulator")
    if not (BUILD / ".spx_tp4").exists() or (BUILD / ".spx_tp4").read_text().strip() != "1":
        pytest.skip("Build with SPX_TP4=1")
    logits = np.full((rows, 128), -10, dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    # Selection score ties can span lanes and ranks. Also check unequal raw
    # scores that become equal after bias, since weights use the raw scores.
    logits[:, [0, 1, 5, 9]] = [1, 1, 0.5, 0.25]
    if rows == 8:
        logits[1:] = np.random.default_rng(42).standard_normal((7, 128))
        logits[1, [3, 36, 69, 102]] = 5
        logits[2, :] = -10
        logits[2, [6, 7, 35, 70]] = [0, 2, -0.5, -1]
        bias[[6, 7]] = 1 - 1 / (1 + np.exp(-logits[2, [6, 7]]))
        # Tied at the fourth slot. Lane 6 (expert 70) wins the XOR tree
        # against lane 21 (expert 21), even though 21 is the smaller ID.
        logits[3, :] = -10
        logits[3, [75, 17, 47, 21, 70]] = [5, 4, 3, 2, 2]
    scores = 1 / (1 + np.exp(-logits))
    selected = np.argsort(scores + bias, axis=1)[:, -4:]
    if rows == 8:
        selected[3] = [75, 17, 47, 70]
    expected = np.zeros_like(scores)
    np.put_along_axis(expected, selected, np.take_along_axis(scores, selected, axis=1), axis=1)
    expected *= 2 / expected.sum(axis=1, keepdims=True)
    got = np.zeros_like(scores)
    owners = np.zeros((rows, 4), dtype=int)
    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        kernel = kfd.load_kernel(BUILD / ("k_router_topk4.bin" if rows == 1 else "k_router_topk4_prefill.bin"))
        ids, weights = kfd.alloc(rows * 64), kfd.alloc(rows * 64)
        x, b = kfd.alloc(logits.nbytes), kfd.alloc(bias.nbytes)
        x.write_array(logits.ravel())
        b.write_array(bias)
        for rank in range(4):
            args = struct.pack("<4Q2IfI", ids.va, weights.va, x.va, b.va, rank, 32, 2.0, 0)
            kfd.dispatch(kernel, args, grid_x=rows * 32, block_x=32)
            local = ids.read_array(np.int32, rows * 16).reshape(rows, 16)[:, :4]
            w = weights.read_array(np.float32, rows * 16).reshape(rows, 16)[:, :4]
            assert np.all((local >= -1) & (local < 32))
            assert np.all(w[local == -1] == 0)
            owners += local >= 0
            r, slot = np.where(local >= 0)
            got[r, rank * 32 + local[r, slot]] = w[r, slot]
    np.testing.assert_array_equal(owners, 1)
    np.testing.assert_allclose(got, expected, atol=1e-4)
