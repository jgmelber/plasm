; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dedup_b4.asm - RDNA4 (gfx1201) B=4 MoE Expert Deduplicator
;
; 1 Wave32 (32 threads), LDS = 512 bytes:
;   LDS+0x000: topk_ids[32]
;   LDS+0x080: uniq_ids[32]   (init 0xFFFFFFFF)
;   LDS+0x100: uniq_mask[32]  (init 0; bit t = 1 if token t selected this expert)
;   LDS+0x180: uniq_slots[32] (init 0; byte t = slot 0..7 for token t)
;
; Kernarg (32B): { u64 topk_ids, u64 uniq_ids, u64 uniq_mask, u64 uniq_slots }
; Launch: block_x = 32, grid_x = 32, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 512, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=u_ids, s[8:9]=u_mask, s[10:11]=u_slots
    R4_S_WAIT_KMCNT      0

    ; Load all 32 topk_ids in parallel and init LDS tables
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; v2 = topk_ids[lane]
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     3, R_NEG(1)                ; 0xFFFFFFFF
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; 0
    R4_DS_STORE_B32      1, 2, 0x000                ; LDS[0x000] = topk_ids
    R4_DS_STORE_B32      1, 3, 0x080                ; LDS[0x080] = 0xFFFFFFFF
    R4_DS_STORE_B32      1, 4, 0x100                ; LDS[0x100] = 0
    R4_DS_STORE_B32      1, 4, 0x180                ; LDS[0x180] = 0
    R4_S_WAIT_DSCNT      0

    ; Lane 0 deduplicates 32 entries in LDS (~1 us!)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .store_out

    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = i = 0..31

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
    R4_DS_LOAD_B32       7, 5, 0x080                ; v7 = uniq_ids[j]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 19, 7                    ; s19 = uniq_ids[j]
    R4_S_CMP_EQ_U32      19, 16
    R4_S_CBRANCH_SCC1    .found
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .search_lp

.not_found:
    ; j = u_cnt; u_cnt++; uniq_ids[j] = e
    R4_S_MOV_B32         17, 13
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_LSHL_B32        18, 17, R_IMM(2)
    R4_V_MOV_B32_E32     5, 18
    R4_DS_STORE_B32      5, 6, 0x080
    R4_S_WAIT_DSCNT      0

.found:
    ; tok = i >> 3 (0..3), slot = i & 7 (0..7), byte_off = j * 4 in s18 (v5)
    R4_S_LSHR_B32        20, 14, R_IMM(3)           ; s20 = tok
    R4_S_AND_B32         21, 14, R_IMM(7)           ; s21 = slot
    R4_S_LSHL_B32        22, R_IMM(1), 20           ; 1 << tok
    R4_S_LSHL_B32        23, 20, R_IMM(3)           ; tok * 8
    R4_S_LSHL_B32        21, 21, 23                 ; slot << (tok * 8)

    R4_DS_LOAD_B32       7, 5, 0x100                ; uniq_mask[j]
    R4_DS_LOAD_B32       8, 5, 0x180                ; uniq_slots[j]
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      7, 22, 7
    R4_V_OR_B32_E32      8, 21, 8
    R4_DS_STORE_B32      5, 7, 0x100
    R4_DS_STORE_B32      5, 8, 0x180
    R4_S_WAIT_DSCNT      0

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(32)
    R4_S_CBRANCH_SCC1    .outer_lp

.store_out:
    R4_S_MOV_B32         S_EXEC_LO, 12
    R4_DS_LOAD_B32       2, 1, 0x080
    R4_DS_LOAD_B32       3, 1, 0x100
    R4_DS_LOAD_B32       4, 1, 0x180
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 2, 6, 0                 ; uniq_ids[lane]
    R4_GLOBAL_STORE_B32  1, 3, 8, 0                 ; uniq_mask[lane]
    R4_GLOBAL_STORE_B32  1, 4, 10, 0                ; uniq_slots[lane]
    R4_S_ENDPGM
