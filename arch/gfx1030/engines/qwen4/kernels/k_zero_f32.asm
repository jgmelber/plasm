; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_zero_f32.asm - RDNA4 (gfx1201) Zero N floats
; Kernarg (16B): { u64 dst, u32 N }
; Launch: block_x = 256, grid_x = ceil(N/256)*256
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 16, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B96        4, 0, 0                    ; s[4:5]=dst, s6=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        7, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 7, 0
    R4_V_CMP_GT_U32_E32  6, 1
    R4_S_AND_SAVEEXEC_B32 8, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
.done:
    R4_S_ENDPGM
