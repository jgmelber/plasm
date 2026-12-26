#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-executable rocjitsu unit tests for CDNA4 (gfx950 / MI355X) kernels.

Run directly via:
    python3 tests/rocjitsu/run_rocjitsu_test.py --arch gfx950
or inside a mirage session:
    mirage run --in-process --profile mi350x --cpu-thread-budget 2 -- \
        pytest -v tests/rocjitsu/test_gfx950_kernels.py
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import (
    REPO_ROOT,
    RocjitsuKFD,
    assemble_nasm,
    in_mirage_session,
    verify_objdump,
)

pytestmark = pytest.mark.skipif(
    not in_mirage_session(),
    reason="Must run inside `mirage run --in-process --profile mi350x` (use run_rocjitsu_test.py)",
)


def _fp64_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return (x64 * inv_rms * w64).astype(np.float64)


def test_gfx950_k_smoke(tmp_path: Path) -> None:
    """Assemble and execute arch/gfx950/tests/smoke/k_smoke.asm across 2 workgroups (512 work-items)."""
    asm = REPO_ROOT / "arch/gfx950/tests/smoke/k_smoke.asm"
    bin_path = assemble_nasm(asm, out_bin=tmp_path / "k_smoke_gfx950.bin")
    verify_objdump(bin_path, arch="gfx950", skip_desc=256)

    grid_x = 512
    block_x = 256
    base_val = 42

    with RocjitsuKFD(expected_arch="gfx950") as kfd:
        kbuf = kfd.load_kernel(bin_path)
        out_buf = kfd.alloc(grid_x * 4)
        kernarg = struct.pack("<QI", out_buf.va, base_val)
        dt_ms = kfd.dispatch(kbuf, kernarg, grid_x=grid_x, block_x=block_x)
        got = out_buf.read_array(np.uint32, grid_x)

    expected = np.arange(grid_x, dtype=np.uint32) * np.uint32(3) + np.uint32(base_val)
    np.testing.assert_array_equal(got, expected)
    print(f"[gfx950 k_smoke] PASS ({grid_x} items, {dt_ms:.2f} ms)")


def test_gfx950_rmsnorm_vs_fp64(tmp_path: Path) -> None:
    """Assemble and execute arch/gfx950/engines/dense/k_rmsnorm.asm vs FP64 NumPy reference."""
    asm = REPO_ROOT / "arch/gfx950/engines/dense/k_rmsnorm.asm"
    bin_path = assemble_nasm(asm, out_bin=tmp_path / "k_rmsnorm_gfx950.bin")
    verify_objdump(bin_path, arch="gfx950", skip_desc=256)

    rng = np.random.default_rng(12345)
    dim = 1024
    eps = 1e-6
    x = rng.standard_normal(dim).astype(np.float32)
    w = (1.0 + 0.25 * rng.standard_normal(dim)).astype(np.float32)
    ref64 = _fp64_rmsnorm(x, w, eps)

    with RocjitsuKFD(expected_arch="gfx950") as kfd:
        kbuf = kfd.load_kernel(bin_path)
        out_buf = kfd.alloc(dim * 4)
        x_buf = kfd.alloc(dim * 4)
        w_buf = kfd.alloc(dim * 4)
        x_buf.write_array(x)
        w_buf.write_array(w)

        kernarg = struct.pack("<QQQIf", out_buf.va, x_buf.va, w_buf.va, dim, eps)
        dt_ms = kfd.dispatch(kbuf, kernarg, grid_x=256, block_x=256, lds_bytes=1024)
        got = out_buf.read_array(np.float32, dim)

    max_abs = float(np.max(np.abs(got.astype(np.float64) - ref64)))
    assert np.all(np.isfinite(got)), "Non-finite values in gfx950 rmsnorm output"
    assert max_abs < 1e-5, f"gfx950 rmsnorm max_abs_err={max_abs:.3e} >= 1e-5"
    print(f"[gfx950 k_rmsnorm] PASS (dim={dim}, max_abs_err={max_abs:.3e}, {dt_ms:.2f} ms)")
