; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_router_dedup_b16.asm - RDNA4 (gfx1201) Fused B=1..16
;   MoE Router (Softmax + Top-8) + Vectorized 32-Wide VGPR Deduplicator!
;
; 1 workgroup of 256 threads (8 Wave32s), 512 bytes LDS, 32 VGPRs:
;   - Phase 1: Each of 8 waves processes tok = wave (0..7) and tok = wave + 8
;              (8..15, if < n_tok): softmax + top-8 -> global topk_ids/topk_w
;              AND LDS[tok*32 + k*4] (512B).
;   - 1 s_barrier
;   - Phase 2: Wave 0 runs 32-wide vectorized VGPR dedup over LDS[0..n_tok*32-1]
;              across 4 tables (up to 128 unique experts!):
;                uniq_ids[128]      (v2..v5)
;                uniq_mask[128]     (v6..v9, 16-bit active token mask)
;                uniq_slots_lo[128] (v10..v13, tok 0..7 nibbles at +0)
;                uniq_slots_hi[128] (v14..v17, tok 8..15 nibbles at +512)
;
; Kernarg (56B):
;   +0x00: u64 topk_ids, +0x08: u64 topk_w, +0x10: u64 logits
;   +0x18: u64 uniq_ids, +0x20: u64 uniq_mask, +0x28: u64 uniq_slots (1024B!)
;   +0x30: u32 n_tok (1..16), +0x34: u32 reserved
; Launch: block_x = 256, grid_x = 256, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 512, 32, 0, 0x80
times (256 - 64) db 0

; Deduplicate 1 slot of current token into 4x32 = 128-entry VGPR tables:
;   %1 = slot_imm (0..7)
;   %2 = e_sgpr (expert id)
;   %3 = slot_table_base_vgpr (10 for tok 0..7 -> v10..v13; 14 for tok 8..15 -> v14..v17)
; Uses: s13=u_cnt, s22=1<<tok, s23=(tok&7)*4, v0=lane(0..31), v28=scratch
%macro DEDUP_ONE_SLOT_B16 3
    R4_S_LSHL_B32        21, R_IMM(%1), 23          ; s21 = slot << ((tok & 7) * 4)

    ; Check table 0 (u = 0..31)
    R4_V_CMP_EQ_U32_E32  %2, 2
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk1
    R4_V_OR_B32_E32      28, 22, 6
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 28
    R4_V_OR_B32_E32      28, 21, (%3 + 0)
    R4_V_CNDMASK_B32_E32 (%3 + 0), R_VSRC(%3 + 0), 28
    R4_S_BRANCH          %%done_slot

%%chk1:
    R4_V_CMP_EQ_U32_E32  %2, 3
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk2
    R4_V_OR_B32_E32      28, 22, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 28
    R4_V_OR_B32_E32      28, 21, (%3 + 1)
    R4_V_CNDMASK_B32_E32 (%3 + 1), R_VSRC(%3 + 1), 28
    R4_S_BRANCH          %%done_slot

%%chk2:
    R4_V_CMP_EQ_U32_E32  %2, 4
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk3
    R4_V_OR_B32_E32      28, 22, 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 28
    R4_V_OR_B32_E32      28, 21, (%3 + 2)
    R4_V_CNDMASK_B32_E32 (%3 + 2), R_VSRC(%3 + 2), 28
    R4_S_BRANCH          %%done_slot

%%chk3:
    R4_V_CMP_EQ_U32_E32  %2, 5
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%not_found
    R4_V_OR_B32_E32      28, 22, 9
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 28
    R4_V_OR_B32_E32      28, 21, (%3 + 3)
    R4_V_CNDMASK_B32_E32 (%3 + 3), R_VSRC(%3 + 3), 28
    R4_S_BRANCH          %%done_slot

%%not_found:
    R4_S_LSHR_B32        18, 13, R_IMM(5)           ; bucket = u_cnt >> 5 (0..3)
    R4_S_AND_B32         17, 13, R_IMM(31)          ; lane_idx = u_cnt & 31
    R4_V_CMP_EQ_U32_E32  17, 0                      ; VCC = (lane == lane_idx)
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%ins1
    R4_V_MOV_B32_E32     28, %2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 28
    R4_V_MOV_B32_E32     28, 22
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 28
    R4_V_MOV_B32_E32     28, 21
    R4_V_CNDMASK_B32_E32 (%3 + 0), R_VSRC(%3 + 0), 28
    R4_S_BRANCH          %%done_slot

%%ins1:
    R4_S_CMP_EQ_U32      18, R_IMM(1)
    R4_S_CBRANCH_SCC0    %%ins2
    R4_V_MOV_B32_E32     28, %2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 28
    R4_V_MOV_B32_E32     28, 22
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 28
    R4_V_MOV_B32_E32     28, 21
    R4_V_CNDMASK_B32_E32 (%3 + 1), R_VSRC(%3 + 1), 28
    R4_S_BRANCH          %%done_slot

%%ins2:
    R4_S_CMP_EQ_U32      18, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%ins3
    R4_V_MOV_B32_E32     28, %2
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 28
    R4_V_MOV_B32_E32     28, 22
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 28
    R4_V_MOV_B32_E32     28, 21
    R4_V_CNDMASK_B32_E32 (%3 + 2), R_VSRC(%3 + 2), 28
    R4_S_BRANCH          %%done_slot

%%ins3:
    R4_V_MOV_B32_E32     28, %2
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 28
    R4_V_MOV_B32_E32     28, 22
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 28
    R4_V_MOV_B32_E32     28, 21
    R4_V_CNDMASK_B32_E32 (%3 + 3), R_VSRC(%3 + 3), 28

%%done_slot:
%endmacro

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w, s[8:9]=logits, s[10:11]=u_ids
    R4_S_LOAD_B128       24, 0, 32                  ; s[24:25]=u_mask, s[26:27]=u_slots
    R4_S_LOAD_B32        28, 0, 48                  ; s28 = n_tok (1..16)
    R4_S_WAIT_KMCNT      0

    ; wave_id = tid >> 5 (0..7), lane = tid & 31 (v19)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 2, 1                     ; s2 = wave (0..7)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; v19 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 19            ; v1 = lane * 4

    R4_S_MOV_B32         29, 2                      ; s29 = cur_tok = wave (then wave + 8)

.tok_router_lp:
    R4_S_CMP_LT_U32      29, 28                     ; cur_tok < n_tok?
    R4_S_CBRANCH_SCC0    .tok_router_done

    ; Compute pointers for cur_tok (do not clobber base s[4:9])
    R4_S_LSHL_B32        12, 29, R_IMM(5)           ; s12 = cur_tok * 32 (also LDS base!)
    R4_S_ADD_CO_U32      30, 4, 12
    R4_S_ADD_CO_CI_U32   31, 5, R_IMM(0)            ; s[30:31] = topk_ids + cur_tok*32
    R4_S_ADD_CO_U32      32, 6, 12
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)            ; s[32:33] = topk_w + cur_tok*32
    R4_S_LSHL_B32        13, 29, R_IMM(10)          ; cur_tok * 1024
    R4_S_ADD_CO_U32      34, 8, 13
    R4_S_ADD_CO_CI_U32   35, 9, R_IMM(0)            ; s[34:35] = logits + cur_tok*1024

    ; Load 256 logits (8 per lane) -> v2..v9
    R4_GLOBAL_LOAD_B32   2, 1, 34, 0
    R4_GLOBAL_LOAD_B32   3, 1, 34, 128
    R4_GLOBAL_LOAD_B32   4, 1, 34, 256
    R4_GLOBAL_LOAD_B32   5, 1, 34, 384
    R4_GLOBAL_LOAD_B32   6, 1, 34, 512
    R4_GLOBAL_LOAD_B32   7, 1, 34, 640
    R4_GLOBAL_LOAD_B32   8, 1, 34, 768
    R4_GLOBAL_LOAD_B32   9, 1, 34, 896
    R4_S_WAIT_LOADCNT    0

    ; 1. Max across 8 VGPRs per lane -> v10, then Wave32 max reduction
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(2), 3
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(4), 5
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 12

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 13
%assign _st (_st >> 1)
%endrep

    ; 2. exp(logit - max) & sum reduction -> v11
    R4_V_MOV_B32_E32     11, R_IMM(0)
%assign _k 0
%rep 8
    R4_V_SUB_F32_E32     (2 + _k), R_VSRC(2 + _k), 10
    R4_V_MUL_F32_LIT     (2 + _k), 0x3FB8AA3B, (2 + _k)
    R4_V_EXP_F32_E32     (2 + _k), R_VSRC(2 + _k)
    R4_V_ADD_F32_E32     11, R_VSRC(11), (2 + _k)
%assign _k (_k + 1)
%endrep

    R4_V_ADD_F32_DPP     11, 11, 11, 0x00B1
    R4_V_ADD_F32_DPP     11, 11, 11, 0x004E
    R4_V_ADD_F32_DPP     11, 11, 11, 0x0164
    R4_V_ADD_F32_DPP     11, 11, 11, 0x0168
    R4_V_XOR_B32_E32     16, R_IMM(16), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13

    R4_V_RCP_F32_E32     11, R_VSRC(11)
%assign _k 0
%rep 8
    R4_V_MUL_F32_E32     (2 + _k), R_VSRC(2 + _k), 11
%assign _k (_k + 1)
%endrep

    ; 3. Iteratively select top-8 (k = 0..7)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_FN1
    R4_S_MOV_B32         14, R_IMM(0)

.topk_lp:
    R4_V_MOV_B32_E32     10, R_VSRC(2)
    R4_V_MOV_B32_E32     11, R_VSRC(19)
    R4_V_MOV_B32_E32     12, R_VSRC(19)
%assign _k 1
%rep 7
    R4_V_ADD_NC_U32_E32  12, R_IMM(32), 12
    R4_V_CMP_GT_F32_E32  R_VSRC(2 + _k), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), (2 + _k)
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 12
%assign _k (_k + 1)
%endrep

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_DS_BPERMUTE_B32   14, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(13), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 13
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 14
%assign _st (_st >> 1)
%endrep

    R4_V_READFIRSTLANE_B32 16, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_LSHL_B32        15, 14, R_IMM(2)
    R4_V_MOV_B32_E32     18, 15
    R4_GLOBAL_STORE_B32  18, 11, 30, 0
    R4_GLOBAL_STORE_B32  18, 10, 32, 0
    R4_S_ADD_CO_U32      15, 12, 15
    R4_V_MOV_B32_E32     18, 15
    R4_DS_STORE_B32      18, 11, 0
    R4_V_ADD_F32_E32     15, R_VSRC(15), 10
    R4_S_MOV_B32         S_EXEC_LO, 13

    R4_V_MOV_B32_E32     12, R_VSRC(19)
%assign _k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  16, 12
    R4_V_CNDMASK_B32_E32 (2 + _k), R_VSRC(2 + _k), 17
    %if _k < 7
        R4_V_ADD_NC_U32_E32 12, R_IMM(32), 12
    %endif
%assign _k (_k + 1)
%endrep

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; 4. Normalize topk_w[0..7] /= w_sum
    R4_V_READFIRSTLANE_B32 16, 15
    R4_S_WAIT_STORECNT   0
    R4_V_CMP_GT_U32_E32  R_IMM(8), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_GLOBAL_LOAD_B32   11, 1, 32, 0
    R4_V_RCP_F32_E32     10, 16
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     11, R_VSRC(11), 10
    R4_GLOBAL_STORE_B32  1, 11, 32, 0
    R4_S_MOV_B32         S_EXEC_LO, 13

    ; Second token for this wave: cur_tok += 8 (if < 16)
    R4_S_ADD_CO_U32      29, 29, R_IMM(8)
    R4_S_CMP_LT_U32      29, R_IMM(16)
    R4_S_CBRANCH_SCC1    .tok_router_lp

.tok_router_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; === Phase 2: Wave 0 runs 32-wide vectorized VGPR dedup over LDS[0..n_tok*32-1] ===
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

    ; Init 4x32 = 128 VGPR table entries:
    ;   v2..v5   = uniq_ids = 0xFFFFFFFF
    ;   v6..v9   = uniq_mask = 0
    ;   v10..v13 = uniq_slots_lo = 0
    ;   v14..v17 = uniq_slots_hi = 0
    R4_V_MOV_B32_E32     2, R_NEG(1)
    R4_V_MOV_B32_E32     3, R_NEG(1)
    R4_V_MOV_B32_E32     4, R_NEG(1)
    R4_V_MOV_B32_E32     5, R_NEG(1)
%assign _r 6
%rep 12
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = tok = 0

    ; --- Loop A: tok = 0 .. min(8, n_tok) - 1 -> updates uniq_slots_lo (v10..v13) ---
    R4_S_MOV_B32         30, 28
    R4_S_CMP_LT_U32      30, R_IMM(8)
    R4_S_CBRANCH_SCC1    .dedup_lo_lp
    R4_S_MOV_B32         30, R_IMM(8)
.dedup_lo_lp:
    R4_S_CMP_LT_U32      14, 30
    R4_S_CBRANCH_SCC0    .dedup_hi_start

    R4_S_LSHL_B32        15, 14, R_IMM(5)
    R4_V_MOV_B32_E32     18, 15
    R4_DS_LOAD_B32       20, 18, 0
    R4_DS_LOAD_B32       21, 18, 4
    R4_DS_LOAD_B32       22, 18, 8
    R4_DS_LOAD_B32       23, 18, 12
    R4_DS_LOAD_B32       24, 18, 16
    R4_DS_LOAD_B32       25, 18, 20
    R4_DS_LOAD_B32       26, 18, 24
    R4_DS_LOAD_B32       27, 18, 28
    R4_S_LSHL_B32        22, R_IMM(1), 14           ; s22 = 1 << tok
    R4_S_LSHL_B32        23, 14, R_IMM(2)           ; s23 = tok * 4
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 32, 20
    R4_V_READFIRSTLANE_B32 33, 21
    R4_V_READFIRSTLANE_B32 34, 22
    R4_V_READFIRSTLANE_B32 35, 23
    R4_V_READFIRSTLANE_B32 36, 24
    R4_V_READFIRSTLANE_B32 37, 25
    R4_V_READFIRSTLANE_B32 38, 26
    R4_V_READFIRSTLANE_B32 39, 27

    DEDUP_ONE_SLOT_B16   0, 32, 10
    DEDUP_ONE_SLOT_B16   1, 33, 10
    DEDUP_ONE_SLOT_B16   2, 34, 10
    DEDUP_ONE_SLOT_B16   3, 35, 10
    DEDUP_ONE_SLOT_B16   4, 36, 10
    DEDUP_ONE_SLOT_B16   5, 37, 10
    DEDUP_ONE_SLOT_B16   6, 38, 10
    DEDUP_ONE_SLOT_B16   7, 39, 10

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_BRANCH          .dedup_lo_lp

.dedup_hi_start:
    ; --- Loop B: tok = 8 .. n_tok - 1 -> updates uniq_slots_hi (v14..v17) ---
.dedup_hi_lp:
    R4_S_CMP_LT_U32      14, 28
    R4_S_CBRANCH_SCC0    .dedup_store

    R4_S_LSHL_B32        15, 14, R_IMM(5)
    R4_V_MOV_B32_E32     18, 15
    R4_DS_LOAD_B32       20, 18, 0
    R4_DS_LOAD_B32       21, 18, 4
    R4_DS_LOAD_B32       22, 18, 8
    R4_DS_LOAD_B32       23, 18, 12
    R4_DS_LOAD_B32       24, 18, 16
    R4_DS_LOAD_B32       25, 18, 20
    R4_DS_LOAD_B32       26, 18, 24
    R4_DS_LOAD_B32       27, 18, 28
    R4_S_LSHL_B32        22, R_IMM(1), 14           ; s22 = 1 << tok (bits 8..15)
    R4_S_AND_B32         23, 14, R_IMM(7)
    R4_S_LSHL_B32        23, 23, R_IMM(2)           ; s23 = (tok - 8) * 4
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 32, 20
    R4_V_READFIRSTLANE_B32 33, 21
    R4_V_READFIRSTLANE_B32 34, 22
    R4_V_READFIRSTLANE_B32 35, 23
    R4_V_READFIRSTLANE_B32 36, 24
    R4_V_READFIRSTLANE_B32 37, 25
    R4_V_READFIRSTLANE_B32 38, 26
    R4_V_READFIRSTLANE_B32 39, 27

    DEDUP_ONE_SLOT_B16   0, 32, 14
    DEDUP_ONE_SLOT_B16   1, 33, 14
    DEDUP_ONE_SLOT_B16   2, 34, 14
    DEDUP_ONE_SLOT_B16   3, 35, 14
    DEDUP_ONE_SLOT_B16   4, 36, 14
    DEDUP_ONE_SLOT_B16   5, 37, 14
    DEDUP_ONE_SLOT_B16   6, 38, 14
    DEDUP_ONE_SLOT_B16   7, 39, 14

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_BRANCH          .dedup_hi_lp

.dedup_store:
    ; Store uniq_ids (s[10:11]), uniq_mask (s[24:25]), uniq_slots_lo/hi (s[26:27])!
    R4_GLOBAL_STORE_B32  1, 2,  10, 0
    R4_GLOBAL_STORE_B32  1, 3,  10, 128
    R4_GLOBAL_STORE_B32  1, 4,  10, 256
    R4_GLOBAL_STORE_B32  1, 5,  10, 384

    R4_GLOBAL_STORE_B32  1, 6,  24, 0
    R4_GLOBAL_STORE_B32  1, 7,  24, 128
    R4_GLOBAL_STORE_B32  1, 8,  24, 256
    R4_GLOBAL_STORE_B32  1, 9,  24, 384

    R4_GLOBAL_STORE_B32  1, 10, 26, 0
    R4_GLOBAL_STORE_B32  1, 11, 26, 128
    R4_GLOBAL_STORE_B32  1, 12, 26, 256
    R4_GLOBAL_STORE_B32  1, 13, 26, 384

    R4_GLOBAL_STORE_B32  1, 14, 26, 512
    R4_GLOBAL_STORE_B32  1, 15, 26, 640
    R4_GLOBAL_STORE_B32  1, 16, 26, 768
    R4_GLOBAL_STORE_B32  1, 17, 26, 896

.done:
    R4_S_ENDPGM
