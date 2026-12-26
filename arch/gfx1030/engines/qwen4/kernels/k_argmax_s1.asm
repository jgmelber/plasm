; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_argmax_s1.asm - RDNA4 (gfx1201) 2-Stage Vocab Argmax Stage 1
; 256 workgroups x 256 threads scan logits[0..V-1] with stride 65536,
; producing 256 partial (val[wg], idx[wg]) winners.
; Kernarg (32B): { u64 out_val, u64 out_idx, u64 logits, u32 V }
; Launch: block_x = 256, grid_x = 256 * 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 2048, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; wg = 0..255
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=V
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        11, 2, R_IMM(8)            ; wg * 256
    R4_S_MOV_B32_LIT     13, 65536                  ; grid stride
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; best_val = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; best_idx = 0
    R4_V_ADD_NC_U32_E32  3, 11, 0                   ; idx = wg*256 + tid

.scan_lp:
    R4_V_CMP_GT_U32_E32  10, 3
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, 13, 3
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .scan_lp
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0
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
    R4_S_LSHL_B32        16, 2, R_IMM(2)            ; wg * 4
    R4_V_MOV_B32_E32     7, 16
    R4_GLOBAL_STORE_B32  7, 1, 4, 0
    R4_GLOBAL_STORE_B32  7, 2, 6, 0
    R4_S_ENDPGM
