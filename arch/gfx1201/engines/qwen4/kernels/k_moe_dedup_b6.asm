; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dedup_b6.asm - RDNA4 (gfx1201) B=4/5/6 MoE Expert Deduplicator
;
; 1 Wave32 (32 threads), LDS = 1024 bytes:
;   LDS+0x000: topk_ids[64]   (48 entries used for B=6)
;   LDS+0x100: uniq_ids[64]   (init 0xFFFFFFFF)
;   LDS+0x200: uniq_mask[64]  (init 0; bit t = 1 if token t selected this expert)
;   LDS+0x300: uniq_slots[64] (init 0; 4-bit nibble t = slot 0..7 for token t!)
;
; Kernarg (40B): { u64 topk_ids, u64 uniq_ids, u64 uniq_mask, u64 uniq_slots, u32 n_pairs }
;   n_pairs = B * 8 (32 for B=4, 40 for B=5, 48 for B=6)
; Launch: block_x = 32, grid_x = 32, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 1024, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=u_ids, s[8:9]=u_mask, s[10:11]=u_slots
    R4_S_LOAD_B32        24, 0, 32                  ; s24 = n_pairs (32, 40, or 48)
    R4_S_WAIT_KMCNT      0

    ; Load topk_ids[0..47] in parallel and init LDS tables [0..47]
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; v2 = topk_ids[0..31]
    R4_GLOBAL_LOAD_B32   9, 1, 4, 128               ; v9 = topk_ids[32..63] (safe, ACT_TOPK_IDS is 4 KiB)
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     3, R_NEG(1)                ; 0xFFFFFFFF
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; 0
    R4_DS_STORE_B32      1, 2, 0x000                ; topk_ids[0..31]
    R4_DS_STORE_B32      1, 9, 0x080                ; topk_ids[32..63]
    R4_DS_STORE_B32      1, 3, 0x100                ; uniq_ids[0..31] = 0xFFFFFFFF
    R4_DS_STORE_B32      1, 3, 0x180                ; uniq_ids[32..63] = 0xFFFFFFFF
    R4_DS_STORE_B32      1, 4, 0x200                ; uniq_mask[0..31] = 0
    R4_DS_STORE_B32      1, 4, 0x280                ; uniq_mask[32..63] = 0
    R4_DS_STORE_B32      1, 4, 0x300                ; uniq_slots[0..31] = 0
    R4_DS_STORE_B32      1, 4, 0x380                ; uniq_slots[32..63] = 0
    R4_S_WAIT_DSCNT      0

    ; Lane 0 deduplicates n_pairs entries in LDS
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .store_out

    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = i = 0..n_pairs-1

.outer_lp:
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; i * 4
    R4_V_MOV_B32_E32     5, 15
    R4_DS_LOAD_B32       6, 5, 0x000                ; v6 = e = topk_ids[i]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 16, 6                    ; s16 = e

    ; Search j = 0 .. u_cnt - 1
    R4_S_MOV_B32         17, R_IMM(0)               ; s17 = j = 0
.search_lp:
    R4_S_CMP_LT_U32      17, 13
    R4_S_CBRANCH_SCC0    .not_found
    R4_S_LSHL_B32        18, 17, R_IMM(2)           ; j * 4
    R4_V_MOV_B32_E32     5, 18
    R4_DS_LOAD_B32       7, 5, 0x100                ; v7 = uniq_ids[j]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 19, 7                    ; s19 = uniq_ids[j]
    R4_S_CMP_EQ_U32      19, 16
    R4_S_CBRANCH_SCC1    .found
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .search_lp

.not_found:
    R4_S_MOV_B32         17, 13
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_LSHL_B32        18, 17, R_IMM(2)
    R4_V_MOV_B32_E32     5, 18
    R4_DS_STORE_B32      5, 6, 0x100
    R4_S_WAIT_DSCNT      0

.found:
    ; tok = i >> 3 (0..5), slot = i & 7 (0..7), byte_off = j * 4 in s18 (v5)
    R4_S_LSHR_B32        20, 14, R_IMM(3)           ; s20 = tok (0..5)
    R4_S_AND_B32         21, 14, R_IMM(7)           ; s21 = slot (0..7)
    R4_S_LSHL_B32        22, R_IMM(1), 20           ; 1 << tok
    R4_S_LSHL_B32        23, 20, R_IMM(2)           ; tok * 4 (4-bit nibbles!)
    R4_S_LSHL_B32        21, 21, 23                 ; slot << (tok * 4)

    R4_DS_LOAD_B32       7, 5, 0x200                ; uniq_mask[j]
    R4_DS_LOAD_B32       8, 5, 0x300                ; uniq_slots[j]
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      7, 22, 7
    R4_V_OR_B32_E32      8, 21, 8
    R4_DS_STORE_B32      5, 7, 0x200
    R4_DS_STORE_B32      5, 8, 0x300
    R4_S_WAIT_DSCNT      0

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, 24
    R4_S_CBRANCH_SCC1    .outer_lp

    ; Sort uniq_ids[0..u_cnt-1] ascending (paired with uniq_mask & uniq_slots)
    ; Guarantees deterministic ascending expert summation order in k_moe_dn_*_b128
    ; across ALL batch sizes and peer tokens (100% bit-exact batch invariance!).
    R4_S_MOV_B32         14, R_IMM(1)               ; i = 1
.sort_i:
    R4_S_CMP_LT_U32      14, 13                     ; i < u_cnt?
    R4_S_CBRANCH_SCC0    .store_out
    R4_S_MOV_B32         17, 14                     ; j = i
.sort_j:
    R4_S_CMP_EQ_U32      17, R_IMM(0)               ; j == 0?
    R4_S_CBRANCH_SCC1    .sort_next_i
    R4_S_SUB_CO_U32      18, 17, R_IMM(1)           ; j - 1
    R4_S_LSHL_B32        15, 18, R_IMM(2)           ; (j-1) * 4
    R4_S_LSHL_B32        20, 17, R_IMM(2)           ; j * 4
    R4_V_MOV_B32_E32     5, 15
    R4_V_MOV_B32_E32     9, 20
    R4_DS_LOAD_B32       6, 5, 0x100                ; id[j-1]
    R4_DS_LOAD_B32       7, 9, 0x100                ; id[j]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 16, 6                    ; s16 = id[j-1]
    R4_V_READFIRSTLANE_B32 19, 7                    ; s19 = id[j]
    R4_S_CMP_LT_U32      19, 16                     ; id[j] < id[j-1]?
    R4_S_CBRANCH_SCC0    .sort_next_i
    R4_DS_STORE_B32      5, 7, 0x100
    R4_DS_STORE_B32      9, 6, 0x100
    R4_DS_LOAD_B32       6, 5, 0x200
    R4_DS_LOAD_B32       7, 9, 0x200
    R4_DS_LOAD_B32       8, 5, 0x300
    R4_DS_LOAD_B32       10, 9, 0x300
    R4_S_WAIT_DSCNT      0
    R4_DS_STORE_B32      5, 7, 0x200
    R4_DS_STORE_B32      9, 6, 0x200
    R4_DS_STORE_B32      5, 10, 0x300
    R4_DS_STORE_B32      9, 8, 0x300
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         17, 18                     ; j = j - 1
    R4_S_BRANCH          .sort_j
.sort_next_i:
    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_BRANCH          .sort_i

.store_out:
    R4_S_MOV_B32         S_EXEC_LO, 12
    ; Store entries 0..31 (all 32 lanes)
    R4_DS_LOAD_B32       2, 1, 0x100
    R4_DS_LOAD_B32       3, 1, 0x200
    R4_DS_LOAD_B32       4, 1, 0x300
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 2, 6, 0
    R4_GLOBAL_STORE_B32  1, 3, 8, 0
    R4_GLOBAL_STORE_B32  1, 4, 10, 0

    ; Store entries 32..63 (all 32 lanes; supports B=4/5/6/8 up to 64 pairs)
    R4_DS_LOAD_B32       2, 1, 0x180
    R4_DS_LOAD_B32       3, 1, 0x280
    R4_DS_LOAD_B32       4, 1, 0x380
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 2, 6, 128
    R4_GLOBAL_STORE_B32  1, 3, 8, 128
    R4_GLOBAL_STORE_B32  1, 4, 10, 128
.done:
    R4_S_ENDPGM
