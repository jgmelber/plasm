; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_router.asm - RDNA4 (gfx1201) MoE Softmax + Top-8 Norm
;
; 1 workgroup of 256 threads (tid = 0..255), LDS = 3072 bytes:
;   LDS+0x000: prob[256] (working probabilities; picked slots set to -1.0f)
;   LDS+0x400: red_val[256]
;   LDS+0x800: red_idx[256]
; Kernarg (24B): { u64 topk_ids, u64 topk_w, u64 logits }
; Launch: block_x = 256, grid_x = 256, lds_bytes = 3072
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 3072, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0 for B=1, 0..3 for B=4)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=logits
    R4_S_WAIT_KMCNT      0

    ; Offset topk_ids & topk_w by tok*32, logits by tok*1024
    R4_S_LSHL_B32        12, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        12, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = logits[tid]
    R4_S_WAIT_LOADCNT    0

    ; 1. Max reduction -> LDS[0x400]
    R4_V_MOV_B32_E32     3, R_VSRC(2)
    R4_DS_STORE_B32      1, 3, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     12, 128
.max_lp:
    R4_V_CMP_GT_U32_E32  12, 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .max_skip
    R4_V_ADD_NC_U32_E32  4, 12, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       5, 4, 0x400
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 5
    R4_DS_STORE_B32      1, 3, 0x400
    R4_S_WAIT_DSCNT      0
.max_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER
    R4_S_LSHR_B32        12, 12, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .max_lp

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_LOAD_B32       5, 4, 0x400                ; v5 = max_logit
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; all waves must read LDS[0x400] before wave 0 overwrites it!

    ; 2. exp(logit - max) & sum reduction
    R4_V_SUB_F32_E32     2, R_VSRC(2), 5
    R4_V_MUL_F32_LIT     2, 0x3FB8AA3B, 2
    R4_V_EXP_F32_E32     2, R_VSRC(2)               ; v2 = exp
    R4_V_MOV_B32_E32     3, R_VSRC(2)
    R4_DS_STORE_B32      1, 3, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     12, 128
.sum_lp:
    R4_V_CMP_GT_U32_E32  12, 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sum_skip
    R4_V_ADD_NC_U32_E32  4, 12, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       5, 4, 0x400
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     3, R_VSRC(3), 5
    R4_DS_STORE_B32      1, 3, 0x400
    R4_S_WAIT_DSCNT      0
.sum_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER
    R4_S_LSHR_B32        12, 12, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sum_lp

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_LOAD_B32       5, 4, 0x400                ; sum_exp
    R4_S_WAIT_DSCNT      0
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 5            ; v2 = prob[tid]
    R4_DS_STORE_B32      1, 2, 0x000                ; LDS[0x000 + tid*4] = prob[tid]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Iteratively select top-8 (k = 0..7); thread 0 tracks w_sum in v10
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; v10 = w_sum = 0.0f
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = k = 0
.topk_lp:
    R4_DS_LOAD_B32       3, 1, 0x000                ; v3 = prob[tid]
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     6, R_VSRC(0)               ; v6 = idx = tid
    R4_DS_STORE_B32      1, 3, 0x400
    R4_DS_STORE_B32      1, 6, 0x800
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     12, 128
.arg_lp:
    R4_V_CMP_GT_U32_E32  12, 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .arg_skip
    R4_V_ADD_NC_U32_E32  4, 12, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       5, 4, 0x400                ; other_val
    R4_DS_LOAD_B32       7, 4, 0x800                ; other_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 3               ; other_val > best_val
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    R4_DS_STORE_B32      1, 3, 0x400
    R4_DS_STORE_B32      1, 6, 0x800
    R4_S_WAIT_DSCNT      0
.arg_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER
    R4_S_LSHR_B32        12, 12, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .arg_lp

    ; Thread 0 records (best_id, best_p) and masks out prob[best_id] = -1.0f
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     8, 15
    R4_GLOBAL_STORE_B32  8, 6, 4, 0                 ; topk_ids[k] = best_id
    R4_GLOBAL_STORE_B32  8, 3, 6, 0                 ; topk_w[k] = best_p
    R4_V_ADD_F32_E32     10, R_VSRC(10), 3          ; w_sum += best_p
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 6             ; best_id * 4
    R4_V_MOV_B32_E32     11, R_FN1                  ; -1.0f
    R4_DS_STORE_B32      9, 11, 0x000               ; mask out picked expert
    R4_S_WAIT_DSCNT      0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER
    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; 4. Normalize topk_w[0..7] /= w_sum (threads 0..7)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .wsum_skip
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_STORE_B32      4, 10, 0x400
    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_DSCNT      0
.wsum_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; tid < 8
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_LOAD_B32       10, 4, 0x400               ; w_sum
    R4_GLOBAL_LOAD_B32   11, 1, 6, 0                ; topk_w[tid]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     11, R_VSRC(11), 10
    R4_GLOBAL_STORE_B32  1, 11, 6, 0
.done:
    R4_S_ENDPGM
