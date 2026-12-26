; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/runtime/kfd_hotswap.inc - parameters of kfd_hs_open (kfd_hotswap.asm)
; ============================================================================

%ifndef PLASM_KFD_HOTSWAP_INC
%define PLASM_KFD_HOTSWAP_INC

%define KHO_PLACEMENT       0x00            ; u32 KHO_GTT | KHO_VRAM
%define KHO_NSLOTS          0x04            ; u32 kernel slots (1 .. HS_SLOT_CAP)
%define KHO_GOLD_BYTES      0x08            ; u64 golden region size, whole pages
%define KHO_STAGE_BYTES     0x10            ; u64 staging arena size, whole pages
%define KHO_CELL_BYTES      0x18            ; u64 staging cell size
%define KHO_POLICY          0x20            ; u32 HS_POL_*; with HS_POL_REQUIRE_CODE_RO there is no writable fallback
%define KHO_CODE_RO         0x24            ; u32 out: 1 = both code regions are mapped without GPU write permission
                                            ;          (the context then has HSB_CAP_CODE_RO in HSX_CAPS)
%define KHO_RULESET         0x28            ; u64 rule set a static-gate receipt must name (0 = any)
%define KHO_GOLD_VA         0x30            ; u64 out
%define KHO_STAGE_VA        0x38            ; u64 out: KHO_GOLD_VA + KHO_GOLD_BYTES (one buffer, one set of rights)
%define KHO_CODE_RW         0x40            ; u32 1 = map the code regions GPU-writable (no read-only attempt)
%define KHO_BYTES           0x48

%define KHO_GTT             0               ; executable system memory (works on every node)
%define KHO_VRAM            1               ; CPU-visible VRAM (needs a large BAR); writes pass the HDP

%endif ; PLASM_KFD_HOTSWAP_INC
