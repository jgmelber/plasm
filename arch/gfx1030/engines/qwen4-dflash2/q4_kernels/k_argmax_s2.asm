; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_argmax_s2.asm - RDNA4 (gfx1201) 2-Stage Vocab Argmax Stage 2
; Reduces 256 (val, idx) pairs to final best_idx -> out_idx[0].
; Kernarg (24B): { u64 out_idx, u64 in_val, u64 in_idx }
; Launch: block_x = 256, grid_x = 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 2048, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=in_val
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=in_idx
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0
    R4_GLOBAL_LOAD_B32   1, 6, 6, 0
    R4_GLOBAL_LOAD_B32   2, 6, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B32  7, 2, 4, 0
    R4_S_ENDPGM
