#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-executable rocjitsu unit tests for CDNA5 (gfx1250) kernels.

Run directly via:
    python3 tests/rocjitsu/run_rocjitsu_test.py --arch gfx1250
or inside a mirage session:
    mirage run --in-process --profile mi450x --cpu-thread-budget 2 -- \
        pytest -v tests/rocjitsu/test_gfx1250_kernels.py
"""

from __future__ import annotations

import os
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
    reason="Must run inside `mirage run --in-process --profile mi450x` (use run_rocjitsu_test.py)",
)


def _fp64_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return (x64 * inv_rms * w64).astype(np.float64)


TARGET_ARCH = os.environ.get("PLASM_TARGET_ARCH", "gfx1250")
STRICT_DEFINES = ["GFX1250_STRICT=1"] if TARGET_ARCH == "gfx1250-strict" else None


def test_gfx1250_k_smoke(tmp_path: Path) -> None:
    """Assemble and execute arch/gfx1250/tests/smoke/k_smoke.asm (256 work-items, 8 wave32s)."""
    asm = REPO_ROOT / "arch/gfx1250/tests/smoke/k_smoke.asm"
    bin_path = assemble_nasm(asm, out_bin=tmp_path / "k_smoke_gfx1250.bin", defines=STRICT_DEFINES)
    verify_objdump(bin_path, arch=TARGET_ARCH, skip_desc=256)

    grid_x = 256
    block_x = 256
    base_val = 42

    with RocjitsuKFD(expected_arch=TARGET_ARCH) as kfd:
        kbuf = kfd.load_kernel(bin_path)
        out_buf = kfd.alloc(grid_x * 4)
        kernarg = struct.pack("<QI", out_buf.va, base_val)
        dt_ms = kfd.dispatch(kbuf, kernarg, grid_x=grid_x, block_x=block_x)
        got = out_buf.read_array(np.uint32, grid_x)

    expected = np.arange(grid_x, dtype=np.uint32) * np.uint32(3) + np.uint32(base_val)
    np.testing.assert_array_equal(got, expected)
    print(f"[{TARGET_ARCH} k_smoke] PASS ({grid_x} items, {dt_ms:.2f} ms)")


def test_gfx1250_rmsnorm_vs_fp64(tmp_path: Path) -> None:
    """Assemble and execute arch/gfx1250/engines/ergo/kernels/k_ergo_rmsnorm.asm vs FP64 NumPy reference."""
    asm = REPO_ROOT / "arch/gfx1250/engines/ergo/kernels/k_ergo_rmsnorm.asm"
    bin_path = assemble_nasm(asm, out_bin=tmp_path / "k_ergo_rmsnorm_gfx1250.bin", defines=STRICT_DEFINES)
    verify_objdump(bin_path, arch=TARGET_ARCH, skip_desc=256)

    rng = np.random.default_rng(54321)
    batch = 2
    dim = 1024
    eps = 1e-6
    x = rng.standard_normal((batch, dim)).astype(np.float32)
    w = (1.0 + 0.25 * rng.standard_normal(dim)).astype(np.float32)
    ref64 = _fp64_rmsnorm(x, w, eps)

    with RocjitsuKFD(expected_arch=TARGET_ARCH) as kfd:
        kbuf = kfd.load_kernel(bin_path)
        out_buf = kfd.alloc(batch * dim * 4)
        x_buf = kfd.alloc(batch * dim * 4)
        w_buf = kfd.alloc(dim * 4)
        x_buf.write_array(x)
        w_buf.write_array(w)

        kernarg = struct.pack("<QQQIf", out_buf.va, x_buf.va, w_buf.va, dim, eps)
        dt_ms = kfd.dispatch(kbuf, kernarg, grid_x=batch * 256, block_x=256, lds_bytes=32)
        got = out_buf.read_array(np.float32, (batch, dim))

    max_abs = float(np.max(np.abs(got.astype(np.float64) - ref64)))
    assert np.all(np.isfinite(got)), "Non-finite values in gfx1250 rmsnorm output"
    assert max_abs < 1e-5, f"gfx1250 rmsnorm max_abs_err={max_abs:.3e} >= 1e-5"
    print(f"[{TARGET_ARCH} k_ergo_rmsnorm] PASS (B={batch}, dim={dim}, max_abs_err={max_abs:.3e}, {dt_ms:.2f} ms)")
