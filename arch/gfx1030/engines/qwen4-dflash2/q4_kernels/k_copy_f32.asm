; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_copy_f32.asm - RDNA4 (gfx1201) Fast B128 VRAM Copy
; Kernarg (24B): { u64 dst, u64 src, u32 N_dwords } (N_dwords % 4 == 0)
; Launch: block_x = 256, grid_x = ceil((N_dwords/4)/256) * 256
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src
    R4_S_LOAD_B32        8, 0, 16                   ; s8 = N_dwords
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        8, 8, R_IMM(2)             ; N_vec4 = N_dwords / 4
    R4_S_LSHL_B32        10, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 10, 0                   ; idx
    R4_V_CMP_GT_U32_E32  8, 1
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; idx * 16
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_GLOBAL_STORE_B32  2, 5, 4, 4
    R4_GLOBAL_STORE_B32  2, 6, 4, 8
    R4_GLOBAL_STORE_B32  2, 7, 4, 12
.done:
    R4_S_ENDPGM
