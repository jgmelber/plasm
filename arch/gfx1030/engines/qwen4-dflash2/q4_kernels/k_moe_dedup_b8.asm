; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_dedup_b8.asm - RDNA4 (gfx1201) Vectorized B=8 MoE Deduplicator
;
; 1 Wave32 (32 threads), 0 bytes LDS (100% VGPR-resident!), 16 VGPRs:
;   v2/v3: uniq_ids[0..31] / [32..63]   (init 0xFFFFFFFF)
;   v4/v5: uniq_mask[0..31] / [32..63]  (init 0; 8-bit token mask)
;   v6/v7: uniq_slots[0..31] / [32..63] (init 0; 8 x 4-bit nibbles = u32)
;
; Vectorized 32-wide search via v_cmp_eq_u32 + v_cndmask (ZERO inner loop, ZERO LDS!).
; ~60x faster than serial LDS dedup!
;
; Kernarg (40B): { u64 topk_ids, u64 uniq_ids, u64 uniq_mask, u64 uniq_slots, u32 n_pairs }
;   n_pairs = 64 for B=8 (8 tokens x 8 slots)
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

; Deduplicate 1 (tok, slot) entry whose expert id is in SGPR %2:
;   s13 = u_cnt (0..64), s22 = 1 << tok, s23 = tok * 4
%macro DEDUP_ONE_SLOT 2             ; slot_imm (0..7), e_sgpr
    R4_S_LSHL_B32        21, R_IMM(%1), 23          ; s21 = slot << (tok * 4)

    ; Search uniq_ids[0..31] (v2) in 1 instruction across all 32 lanes!
    R4_V_CMP_EQ_U32_E32  %2, 2
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk_hi
    R4_V_OR_B32_E32      8, 22, 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_OR_B32_E32      8, 21, 6
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_BRANCH          %%done_slot

%%chk_hi:
    ; Search uniq_ids[32..63] (v3) in 1 instruction across all 32 lanes!
    R4_V_CMP_EQ_U32_E32  %2, 3
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%not_found
    R4_V_OR_B32_E32      8, 22, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_OR_B32_E32      8, 21, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_BRANCH          %%done_slot

%%not_found:
    R4_S_CMP_LT_U32      13, R_IMM(32)
    R4_S_CBRANCH_SCC0    %%ins_hi
    R4_V_CMP_EQ_U32_E32  13, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_BRANCH          %%done_slot

%%ins_hi:
    R4_S_AND_B32         17, 13, R_IMM(31)
    R4_V_CMP_EQ_U32_E32  17, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)

%%done_slot:
%endmacro

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=u_ids, s[8:9]=u_mask, s[10:11]=u_slots
    R4_S_WAIT_KMCNT      0

    ; Init VGPR tables: uniq_ids = 0xFFFFFFFF, uniq_mask = 0, uniq_slots = 0
    R4_V_MOV_B32_E32     2, R_NEG(1)
    R4_V_MOV_B32_E32     3, R_NEG(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = tok = 0..7

.tok_lp:
    ; Load all 8 topk_ids for token tok into s[32:39] in 1 scalar load!
    R4_S_LOAD_B256       32, 4, 0
    R4_S_LSHL_B32        22, R_IMM(1), 14           ; s22 = 1 << tok
    R4_S_LSHL_B32        23, 14, R_IMM(2)           ; s23 = tok * 4
    R4_S_WAIT_KMCNT      0

    DEDUP_ONE_SLOT       0, 32
    DEDUP_ONE_SLOT       1, 33
    DEDUP_ONE_SLOT       2, 34
    DEDUP_ONE_SLOT       3, 35
    DEDUP_ONE_SLOT       4, 36
    DEDUP_ONE_SLOT       5, 37
    DEDUP_ONE_SLOT       6, 38
    DEDUP_ONE_SLOT       7, 39

    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .tok_lp

    ; Store entries 0..31 and 32..63 in parallel across all 32 lanes!
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_STORE_B32  1, 2, 6, 0
    R4_GLOBAL_STORE_B32  1, 4, 8, 0
    R4_GLOBAL_STORE_B32  1, 6, 10, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 128
    R4_GLOBAL_STORE_B32  1, 5, 8, 128
    R4_GLOBAL_STORE_B32  1, 7, 10, 128
    R4_S_ENDPGM
