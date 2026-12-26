; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_scale_silu.asm - RDNA4 (gfx1201) silu(x*0.25) -> Q8_1!
; Kernarg (24B): { u64 out_q8_1, u64 in_f32, u32 N } (N=256)
; Launch: block_x = 256, grid_x = 256 (8 Wave32s = 8 Q8_1 blocks)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0 for B=1, 0..3 for B=4)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8_1, s[6:7]=in_f32
    R4_S_WAIT_KMCNT      0

    ; Offset out_q8 by tok * 320, in_f32 by tok * 2048
    R4_S_MOV_B32_LIT     8, 320
    R4_S_MUL_I32         8, 2, 8
    R4_S_ADD_CO_U32      4, 4, 8
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        8, 2, R_IMM(11)            ; tok * 2048
    R4_S_ADD_CO_U32      6, 6, 8
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     2, 0x3E800000, 2           ; * 0.25f
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 2
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3

    ; Quantize Wave32 directly to out_q8_1! (gid = v0, val = v2)
    WAVE32_QUANT_Q8_1    2, 0, 4, 4, 10
    R4_S_ENDPGM
