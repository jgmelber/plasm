; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; c4_extra_attn.inc - extra CDNA2 (gfx90a) encoders for the attention perf pass
; (k_gqa_gate_fast split-K). Bytes checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx90a --inc arch/gfx90a/engines/qwen4/kernels/c4_extra_attn.inc \
;           --tests arch/gfx90a/engines/qwen4/kernels/c4_extra_attn_tests.asm
; ============================================================================
%ifndef C4_EXTRA_ATTN_INC
%define C4_EXTRA_ATTN_INC
%include "cdna2_gfx90a.inc"

; global_atomic_inc vdst(old), vaddr, vdata, saddr, offset, cpol  (op 0x4B)
; mem = (old >= data) ? 0 : old + 1. CPOL_SC0 sets glc to return old.
%macro C4_GLOBAL_ATOMIC_INC 6
    C4_GLOBAL 0x4B, %1, %2, %3, %4, %5, %6
%endmacro

; v_min_u32 (VOP2 op 0x0E): vdst, src0 (9-bit), vsrc1 (VGPR index)
%macro C4_V_MIN_U32 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

; v_mfma_f32_4x4x1f32 result -> VALU / VMEM / DS: 2 passes + 3 states.
%macro C4_HAZ_MFMA4 0
    C4_S_NOP 4
%endmacro
; VALU write VGPR -> MFMA reads it: 2 states.
%macro C4_HAZ_VALU_MFMA 0
    C4_S_NOP 1
%endmacro

%endif
