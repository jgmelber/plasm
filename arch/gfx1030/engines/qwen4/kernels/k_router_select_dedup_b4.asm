; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_router_select_dedup_b4.asm - RDNA4 (gfx1201) Fused B=4 Router
;   Softmax + Top-8 + Expert Deduplication in ONE 256-thread workgroup!
;
; Eliminates 40 serial dispatches & 40 serial barriers/step!
; LDS (3584 bytes):
;   +0x000: prob[256]     (1024B)
;   +0x400: red_val[256]  (1024B)
;   +0x800: red_idx[256]  (1024B)
;   +0xC00: topk_ids[32]  (128B)
;   +0xC80: uniq_ids[32]  (128B)
;   +0xD00: uniq_mask[32] (128B)
;   +0xD80: uniq_slots[32](128B)
;
; Kernarg (48B):
;   +0x00: u64 topk_ids, +0x08: u64 topk_w, +0x10: u64 logits
;   +0x18: u64 uniq_ids, +0x20: u64 uniq_mask, +0x28: u64 uniq_slots
; Launch: block_x = 256, grid_x = 256, lds_bytes = 3584
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 3584, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w, s[8:9]=logits, s[10:11]=u_ids
    R4_S_LOAD_B128       16, 0, 32                  ; s[16:17]=u_mask, s[18:19]=u_slots
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4

    ; Init dedup LDS tables (threads 0..31)
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .init_skip
    R4_V_MOV_B32_E32     3, R_NEG(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_STORE_B32      1, 3, 0xC80
    R4_DS_STORE_B32      1, 4, 0xD00
    R4_DS_STORE_B32      1, 4, 0xD80
    R4_S_WAIT_DSCNT      0
.init_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER

    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = tok = 0..3

.tok_lp:
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = logits[tok, tid]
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
    R4_DS_LOAD_B32       5, 4, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; all waves read LDS[0x400] before wave 0 overwrites it!

    ; 2. exp(logit - max) & sum reduction
    R4_V_SUB_F32_E32     2, R_VSRC(2), 5
    R4_V_MUL_F32_LIT     2, 0x3FB8AA3B, 2
    R4_V_EXP_F32_E32     2, R_VSRC(2)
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
    R4_DS_LOAD_B32       5, 4, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; all waves read LDS[0x400] before wave 0 overwrites it!
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 5
    R4_DS_STORE_B32      1, 2, 0x000
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Select top-8 -> write topk_ids, topk_w AND LDS[0xC00 + tok*32 + k*4]!
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32         14, R_IMM(0)
.topk_lp:
    R4_DS_LOAD_B32       3, 1, 0x000
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     6, R_VSRC(0)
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
    R4_DS_LOAD_B32       5, 4, 0x400
    R4_DS_LOAD_B32       7, 4, 0x800
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 3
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

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     8, 15
    R4_GLOBAL_STORE_B32  8, 6, 4, 0                 ; topk_ids[tok, k]
    R4_GLOBAL_STORE_B32  8, 3, 6, 0                 ; topk_w[tok, k]
    R4_S_LSHL_B32        21, 20, R_IMM(5)           ; tok * 32
    R4_S_ADD_CO_U32      21, 21, 15                 ; tok*32 + k*4
    R4_V_MOV_B32_E32     8, 21
    R4_DS_STORE_B32      8, 6, 0xC00                ; LDS topk_ids[tok*8 + k]
    R4_V_ADD_F32_E32     10, R_VSRC(10), 3
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 6
    R4_V_MOV_B32_E32     11, R_FN1
    R4_DS_STORE_B32      9, 11, 0x000
    R4_S_WAIT_DSCNT      0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER
    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; 4. Normalize topk_w[tok, 0..7] /= w_sum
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

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .norm_skip
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_LOAD_B32       10, 4, 0x400
    R4_GLOBAL_LOAD_B32   11, 1, 6, 0
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     11, R_VSRC(11), 10
    R4_GLOBAL_STORE_B32  1, 11, 6, 0
.norm_skip:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER

    ; Advance pointers to next token
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, R_IMM(32)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     21, 1024
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, R_IMM(4)
    R4_S_CBRANCH_SCC1    .tok_lp

    ; === 5. Fused Expert Deduplication on LDS[0xC00..0xC7F] (thread 0)! ===
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .dedup_out

    R4_S_MOV_B32         21, R_IMM(0)               ; u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; i = 0..31
.d_outer:
    R4_S_LSHL_B32        15, 14, R_IMM(2)
    R4_V_MOV_B32_E32     5, 15
    R4_DS_LOAD_B32       6, 5, 0xC00                ; e = topk_ids[i]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 22, 6                    ; s22 = e

    R4_S_MOV_B32         23, R_IMM(0)               ; j = 0
.d_search:
    R4_S_CMP_LT_U32      23, 21
    R4_S_CBRANCH_SCC0    .d_new
    R4_S_LSHL_B32        24, 23, R_IMM(2)
    R4_V_MOV_B32_E32     5, 24
    R4_DS_LOAD_B32       7, 5, 0xC80
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 25, 7
    R4_S_CMP_EQ_U32      25, 22
    R4_S_CBRANCH_SCC1    .d_found
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_BRANCH          .d_search

.d_new:
    R4_S_MOV_B32         23, 21
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_LSHL_B32        24, 23, R_IMM(2)
    R4_V_MOV_B32_E32     5, 24
    R4_DS_STORE_B32      5, 6, 0xC80
    R4_S_WAIT_DSCNT      0

.d_found:
    R4_S_LSHR_B32        26, 14, R_IMM(3)           ; tok
    R4_S_AND_B32         27, 14, R_IMM(7)           ; slot
    R4_S_LSHL_B32        28, R_IMM(1), 26           ; 1 << tok
    R4_S_LSHL_B32        29, 26, R_IMM(3)           ; tok * 8
    R4_S_LSHL_B32        27, 27, 29                 ; slot << (tok * 8)

    R4_DS_LOAD_B32       7, 5, 0xD00
    R4_DS_LOAD_B32       8, 5, 0xD80
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      7, 28, 7
    R4_V_OR_B32_E32      8, 27, 8
    R4_DS_STORE_B32      5, 7, 0xD00
    R4_DS_STORE_B32      5, 8, 0xD80
    R4_S_WAIT_DSCNT      0

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(32)
    R4_S_CBRANCH_SCC1    .d_outer

.dedup_out:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_DS_LOAD_B32       2, 1, 0xC80
    R4_DS_LOAD_B32       3, 1, 0xD00
    R4_DS_LOAD_B32       4, 1, 0xD80
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 2, 10, 0                ; uniq_ids
    R4_GLOBAL_STORE_B32  1, 3, 16, 0                ; uniq_mask
    R4_GLOBAL_STORE_B32  1, 4, 18, 0                ; uniq_slots
.done:
    R4_S_ENDPGM
