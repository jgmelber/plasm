; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_split_rtr_preexp.asm
; Splits fused router_preexp_proj output f32[M, 768] into:
; - rtr_out f32[M, 256]
; - preexp_out f32[M, 512]
;
; Kernarg (32B):
; +0x00: u64 rtr_out
; +0x08: u64 preexp_out
; +0x10: u64 fused_in
; +0x18: u32 M
; +0x1C: u32 _pad
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=rtr, s[6:7]=preexp, s[8:9]=fused, s10=M
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; rtr_out += m * 1024 (256 * 4)
    R4_S_LSHL_B32        12, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; preexp_out += m * 2048 (512 * 4)
    R4_S_LSHL_B32        13, 2, R_IMM(11)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; fused_in += m * 3072 (768 * 4 = m*1024 + m*2048)
    R4_S_ADD_CO_U32      14, 12, 13
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4 (0..1020)
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; rtr[tid]
    R4_GLOBAL_LOAD_B32   3, 1, 8, 1024              ; preexp[tid]
    R4_GLOBAL_LOAD_B32   4, 1, 8, 2048              ; preexp[256 + tid]
    R4_S_WAIT_LOADCNT    0

    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
    R4_GLOBAL_STORE_B32  1, 4, 6, 1024
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
