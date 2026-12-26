; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_quant_q8_1.asm - RDNA4 (gfx1201) FP32 -> Q8_1
; Kernarg (24B): { u64 out_q8_1, u64 in_f32, u32 N } (N % 32 == 0)
; Launch: block_x = 32, grid_x = N (1 Wave32 per 32-element block)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = block index
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8_1, s[6:7]=in_f32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        10, 2, R_IMM(5)            ; blk * 32
    R4_V_ADD_NC_U32_E32  1, 10, 0                   ; v1 = gid
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = gid * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; v3 = in_f32[gid]
    R4_S_WAIT_LOADCNT    0

    WAVE32_QUANT_Q8_1    3, 1, 4, 4, 12
    R4_S_ENDPGM
