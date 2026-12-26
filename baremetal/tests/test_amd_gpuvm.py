#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline unit test for AMD GFX12 4-level GPUVM & GART page-table builder.

Verifies every PDE/PTE bitfield against Linux drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h
and gmc_v12_0.c constants.
"""

import ctypes
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASM = ROOT / "drivers" / "amd_gfx12" / "amd_gpuvm.asm"
BUILD = ROOT / "build"
OBJ = BUILD / "amd_gpuvm.o"
SO = BUILD / "libamd_gpuvm.so"

# Linux amdgpu_vm.h / gmc_v12_0.c reference constants
AMDGPU_PTE_VALID = 1 << 0
AMDGPU_PTE_SYSTEM = 1 << 1
AMDGPU_PTE_SNOOPED = 1 << 2
AMDGPU_PTE_EXECUTABLE = 1 << 4
AMDGPU_PTE_READABLE = 1 << 5
AMDGPU_PTE_WRITEABLE = 1 << 6
AMDGPU_PTE_FRAG = lambda x: (x & 0x1F) << 7
AMDGPU_PTE_MTYPE_GFX12 = lambda m: (m & 3) << 54
AMDGPU_PDE_BFS_GFX12 = lambda a: (a & 0x1F) << 58
AMDGPU_PDE_PTE_GFX12 = 1 << 63

MTYPE_NC = 0
MTYPE_WC = 1
MTYPE_CC = 2
MTYPE_UC = 3


def build_so():
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["nasm", "-Wall", "-Werror", "-f", "elf64", str(ASM), "-o", str(OBJ)])
    subprocess.check_call(["ld", "-shared", "-z", "noexecstack", "-o", str(SO), str(OBJ)])


def main():
    build_so()
    lib = ctypes.CDLL(str(SO))
    lib.amd_gpuvm_init.argtypes = [ctypes.c_void_p]
    lib.amd_gpuvm_init.restype = ctypes.c_uint32
    lib.amd_gpuvm_map.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.amd_gpuvm_map.restype = ctypes.c_uint32
    lib.amd_gpuvm_walk.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    lib.amd_gpuvm_walk.restype = ctypes.c_uint32
    lib.amd_gart_fill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    lib.amd_gart_fill.restype = ctypes.c_uint32

    # 1. Init 4-level GPUVM arena (64 pages, sysmem tables, PDB1 BFS=9 enabled)
    arena = (ctypes.c_uint64 * (64 * 512))()
    dma_base = 0x10000000
    ctx = (ctypes.c_uint64 * 6)(ctypes.addressof(arena), dma_base, 64, 0, 1, 1)
    assert lib.amd_gpuvm_init(ctx) == 1
    assert ctx[3] == 1, f"expected used_pages=1, got {ctx[3]}"

    # 2. Map 2 MiB VRAM huge page (MTYPE_NC, executable=1)
    va_2m = 0x0000_0001_0020_0000  # 4 GiB + 2 MiB
    pa_2m = 0x0000_0000_0400_0000  # 64 MiB VRAM
    assert lib.amd_gpuvm_map(ctx, va_2m, pa_2m, 21, 0, MTYPE_NC | 4) == 1
    assert ctx[3] == 3, f"expected PDB2+PDB1+PDB0 (3 pages), got {ctx[3]}"

    out = (ctypes.c_uint64 * 4)()
    assert lib.amd_gpuvm_walk(ctx, va_2m, out) == 1
    assert out[0] == pa_2m
    assert out[1] == 0  # VRAM
    assert out[2] == 2 * 1024 * 1024
    expected_2m_pte = (
        pa_2m
        | AMDGPU_PTE_VALID
        | AMDGPU_PTE_READABLE
        | AMDGPU_PTE_WRITEABLE
        | AMDGPU_PTE_EXECUTABLE
        | AMDGPU_PTE_FRAG(9)
        | AMDGPU_PTE_MTYPE_GFX12(MTYPE_NC)
        | AMDGPU_PDE_PTE_GFX12
    )
    assert out[3] == expected_2m_pte, f"2M PTE mismatch: got 0x{out[3]:016x} exp 0x{expected_2m_pte:016x}"

    # Verify PDB1 entry has AMDGPU_PDE_BFS_GFX12(9) | SYSTEM | SNOOPED | VALID
    pdb2_idx = (va_2m >> 39) & 0x1FF
    pdb1_idx = (va_2m >> 30) & 0x1FF
    pdb2_entry = arena[pdb2_idx]
    assert (pdb2_entry & 0x7) == (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED)
    pdb1_page = ((pdb2_entry & 0x0000FFFFFFFFF000) - dma_base) // 4096
    pdb1_entry = arena[pdb1_page * 512 + pdb1_idx]
    assert (pdb1_entry >> 58) & 0x1F == 9, f"expected PDB1 BFS=9, got {(pdb1_entry >> 58) & 0x1F}"

    # 3. Map 4 KiB coherent sysmem page (MTYPE_UC, non-exec)
    va_4k = 0x0000_0001_0040_3000
    pa_4k = 0x0000_0000_8765_4000
    assert lib.amd_gpuvm_map(ctx, va_4k, pa_4k, 12, 1, MTYPE_UC) == 1
    assert ctx[3] == 4, f"expected +1 PTB page (4 total), got {ctx[3]}"
    assert lib.amd_gpuvm_walk(ctx, va_4k, out) == 1
    assert out[0] == pa_4k
    assert out[1] == 1  # sysmem
    assert out[2] == 4096
    expected_4k_pte = (
        pa_4k
        | AMDGPU_PTE_VALID
        | AMDGPU_PTE_SYSTEM
        | AMDGPU_PTE_SNOOPED
        | AMDGPU_PTE_READABLE
        | AMDGPU_PTE_WRITEABLE
        | AMDGPU_PTE_MTYPE_GFX12(MTYPE_UC)
        | AMDGPU_PDE_PTE_GFX12
    )
    assert out[3] == expected_4k_pte, f"4K PTE mismatch: got 0x{out[3]:016x} exp 0x{expected_4k_pte:016x}"

    # 4. Negative tests: overwrite, unaligned, >48b VA, capacity exhaustion
    assert lib.amd_gpuvm_map(ctx, va_2m, pa_2m, 21, 0, MTYPE_NC) == 0
    assert lib.amd_gpuvm_map(ctx, va_4k, pa_4k, 12, 1, MTYPE_UC) == 0
    assert lib.amd_gpuvm_map(ctx, 0x1000, 0x2000, 21, 0, 0) == 0  # unaligned 2M
    assert lib.amd_gpuvm_map(ctx, 1 << 48, 0x1000, 12, 0, 0) == 0  # >48-bit VA
    assert lib.amd_gpuvm_walk(ctx, 0x0000_0001_0040_5000, out) == 0  # unmapped

    # Preflight capacity check (arena with only 2 pages cannot map 4-level 4K page)
    tiny_arena = (ctypes.c_uint64 * (2 * 512))()
    tiny_ctx = (ctypes.c_uint64 * 6)(ctypes.addressof(tiny_arena), dma_base, 2, 0, 1, 0)
    assert lib.amd_gpuvm_init(tiny_ctx) == 1
    assert lib.amd_gpuvm_map(tiny_ctx, va_4k, pa_4k, 12, 1, MTYPE_UC) == 0
    assert tiny_ctx[3] == 1, "preflight must not leak pages on OOM"

    # 5. Flat GART table fill (512 MiB aperture sample)
    gart = (ctypes.c_uint64 * 256)()
    assert lib.amd_gart_fill(gart, 16, 0x2000_0000, 8, MTYPE_UC) == 1
    for i in range(8):
        exp = (
            (0x2000_0000 + i * 4096)
            | AMDGPU_PTE_VALID
            | AMDGPU_PTE_SYSTEM
            | AMDGPU_PTE_SNOOPED
            | AMDGPU_PTE_READABLE
            | AMDGPU_PTE_WRITEABLE
            | AMDGPU_PTE_EXECUTABLE
            | AMDGPU_PTE_MTYPE_GFX12(MTYPE_UC)
            | AMDGPU_PDE_PTE_GFX12
        )
        assert gart[16 + i] == exp, f"GART[{16 + i}] mismatch: got 0x{gart[16 + i]:016x} exp 0x{exp:016x}"

    print("AMD GFX12 GPUVM & GART unit test PASS (PDB2->PDB1->PDB0->PTB, 2M huge, 4K sysmem, GART)")


if __name__ == "__main__":
    main()
