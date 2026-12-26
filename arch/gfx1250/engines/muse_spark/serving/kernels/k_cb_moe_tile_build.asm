; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_tile_build.asm
; Zero-Sync 1-Wave32 (32 Lanes = 32 Local Experts) MoE 16-Token Tile Planner
; Target: gfx1250, Wave32, EP8 = 32 experts/GPU
;
; Scans local_ids[M, 8] (0..31 or -1) and builds compact 16-token WMMA tiles:
; - tile_exp_id[0 .. max_tiles-1] : i32 local expert ID (0..31) or -1
; - tile_tok_idx[max_tiles, 16] : i32 source token index (0..M-1) or -1
; - tok_slot_map[M, 8] : u32 (tile_id << 4) | row, or 0xFFFFFFFF
;
; 1 WG = 1 Wave32 (block_x = 32), lane e = 0..31 owns local expert e!
; Pass 1: lane e counts occurrences of e in local_ids[0..M*8-1] -> cnt_e.
; n_tiles_e = (cnt_e + 15) >> 4.
; Prefix: exclusive Wave32 prefix sum of n_tiles_e -> tile_base_e & total_tiles.
; Pass 2: lane e initializes tile_exp_id[tile_base_e + t] = e and
; tile_tok_idx[tile_base_e + t, 0..15] = -1, then writes each match
; into tile_tok_idx[t, r] = m AND tok_slot_map[m, k] = (t << 4) | r!
; Tail : all lanes collaboratively fill tile_exp_id[total_tiles .. max_tiles-1] = -1
; and clear remote slots (local_ids[m, k] < 0) in tok_slot_map = 0xFFFFFFFF!
;
; Kernarg (48B):
; +0x00: u64 tile_exp_id (i32[max_tiles])
; +0x08: u64 tile_tok_idx (i32[max_tiles * 16])
; +0x10: u64 tok_slot_map (u32[M * 8])
; +0x18: u64 local_ids (i32[M * 8])
; +0x20: u32 M (1..2048)
; +0x24: u32 max_tiles (e.g. 160)
; +0x28: u64 _pad
;
; Launch: block_x = 32, grid_x = 32 (1 Wave32!), lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=tile_exp, s[6:7]=tile_tok, s[8:9]=tok_map, s[10:11]=local_ids
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=max_tiles
    R4_S_WAIT_KMCNT      0

    ; Total entries N = M * 8
    R4_S_LSHL_B32        14, 12, R_IMM(3)           ; s14 = N = M * 8

    ; 0. Initialize tok_slot_map[0..N-1] = 0xFFFFFFFF (coalesced across 32 lanes)
    R4_S_MOV_B32_LIT     15, 0xFFFFFFFF
    R4_V_MOV_B32_E32     2, 15                      ; v2 = 0xFFFFFFFF
    R4_S_MOV_B32         16, R_IMM(0)               ; base = 0
.init_map_s:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC0    .init_map_done
    R4_V_ADD_NC_U32_E32  1, 16, 0                   ; idx = base + lane
    R4_V_CMP_GT_U32_E32  14, 1                      ; vcc = (N > idx) == (idx < N)
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  3, 2, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_ADD_CO_U32      16, 16, R_IMM(32)
    R4_S_BRANCH          .init_map_s
.init_map_done:

    ; 1. Pass 1: lane e = v0 counts matches in local_ids[0..N-1]
    ; Broadcast via scalar loads (s_load_b32 is L1-cached & uniform across all 32 lanes!)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = cnt_e = 0
    R4_S_MOV_B32         16, R_IMM(0)               ; s16 = i = 0
    R4_S_MOV_B32         18, 10                     ; s[18:19] = ptr = local_ids
    R4_S_MOV_B32         19, 11
.p1_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B32        20, 18, 0                  ; s20 = local_ids[i]
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_EQ_U32_E32  20, 0                      ; vcc = (local_ids[i] == lane e)
    R4_V_ADD_NC_U32_E32  5, R_IMM(1), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 5            ; cnt_e += (match ? 1 : 0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(4)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_BRANCH          .p1_lp
.p1_done:

    ; n_tiles_e = (cnt_e + 15) >> 4
    R4_V_ADD_NC_U32_E32  5, R_IMM(15), 4
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 5             ; v5 = n_tiles_e

    ; Exclusive Wave32 prefix sum of v5 -> v6 = tile_base_e, s21 = total_tiles
    ; Inclusive scan first via 5-step ds_bpermute (shift right by 1, 2, 4, 8, 16):
    R4_V_MOV_B32_E32     6, R_VSRC(5)               ; v6 = incl_scan

    %assign _sh 1
    %rep 5
    R4_S_MOV_B32_LIT     27, (0x100000000 - _sh)
    R4_V_ADD_NC_U32_E32  7, 27, 0                   ; lane - _sh
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; byte addr
    R4_DS_BPERMUTE_B32   8, 7, 6                    ; v8 = v6[lane - _sh]
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LE_U32_E32  R_IMM(_sh), 0              ; vcc = (lane >= _sh)
    R4_V_ADD_NC_U32_E32  9, R_VSRC(6), 8
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 9
    %assign _sh _sh * 2
    %endrep

    ; total_tiles = v6[lane 31] (read via bpermute from lane 31)
    R4_S_MOV_B32_LIT     27, (31 * 4)
    R4_V_MOV_B32_E32     7, 27
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 21, 8                    ; s21 = total_tiles

    ; Clamp total_tiles <= max_tiles
    R4_S_CMP_LT_U32      13, 21
    R4_S_CBRANCH_SCC0    .tot_ok
    R4_S_MOV_B32         21, 13
.tot_ok:

    ; tile_base_e = incl_scan - n_tiles_e
    R4_V_SUB_NC_U32_E32  6, R_VSRC(6), 5            ; v6 = tile_base_e

    ; 2. Initialize tile_exp_id[0..max_tiles-1] = -1 and tile_tok_idx[0..max_tiles*16-1] = -1
    ; Wait: initialize unused tail [total_tiles..max_tiles-1] = -1, and each active lane initializes its own tiles!
    R4_S_MOV_B32         16, 21                     ; base = total_tiles
.init_tail:
    R4_S_CMP_LT_U32      16, 13
    R4_S_CBRANCH_SCC0    .init_tail_done
    R4_V_ADD_NC_U32_E32  1, 16, 0
    R4_V_CMP_GT_U32_E32  13, 1                      ; vcc = (idx < max_tiles)
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  3, 2, 4, 0                 ; tile_exp_id[idx] = -1
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_ADD_CO_U32      16, 16, R_IMM(32)
    R4_S_BRANCH          .init_tail
.init_tail_done:

    ; Initialize tile_tok_idx[0..total_tiles*16-1] = -1 (coalesced)
    R4_S_LSHL_B32        22, 21, R_IMM(4)           ; s22 = total_tiles * 16
    R4_S_MOV_B32         16, R_IMM(0)
.init_tidx:
    R4_S_CMP_LT_U32      16, 22
    R4_S_CBRANCH_SCC0    .init_tidx_done
    R4_V_ADD_NC_U32_E32  1, 16, 0
    R4_V_CMP_GT_U32_E32  22, 1
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  3, 2, 6, 0                 ; tile_tok_idx[idx] = -1
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_ADD_CO_U32      16, 16, R_IMM(32)
    R4_S_BRANCH          .init_tidx
.init_tidx_done:

    ; Write tile_exp_id[tile_base_e + t] = e for t = 0..n_tiles_e-1
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; v10 = t = 0
.set_eid_lp:
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 5              ; vcc = (t < n_tiles_e)
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .set_eid_done
    R4_V_ADD_NC_U32_E32  11, R_VSRC(6), 10          ; tile_id = tile_base_e + t
    R4_V_CMP_GT_U32_E32  13, 11                     ; tile_id < max_tiles
    R4_S_AND_B32         23, S_VCC_LO, S_EXEC_LO
    ; Combine (t < n_tiles_e) && (tile_id < max_tiles)
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 5
    R4_S_AND_B32         23, 23, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 17, 23
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 11
    R4_GLOBAL_STORE_B32  12, 0, 4, 0                ; tile_exp_id[tile_id] = e (v0)
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 10
    R4_S_BRANCH          .set_eid_lp
.set_eid_done:

    ; 3. Pass 2: scan local_ids[0..N-1], fill tile_tok_idx & tok_slot_map!
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; v10 = cursor_e = 0
    R4_S_MOV_B32         16, R_IMM(0)               ; s16 = i = 0 (m = i >> 3, k = i & 7)
    R4_S_MOV_B32         18, 10                     ; s[18:19] = local_ids
    R4_S_MOV_B32         19, 11
.p2_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LOAD_B32        20, 18, 0                  ; s20 = e_id = local_ids[i]
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      20, R_IMM(32)              ; skip remote (-1 -> 0xFFFFFFFF >= 32)
    R4_S_CBRANCH_SCC0    .p2_next

    ; Only 1 lane (lane == s20) matches!
    R4_V_CMP_EQ_U32_E32  20, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    ; slot_flat = (tile_base_e << 4) + cursor_e
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 6
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 10         ; v11 = slot_flat = (tile_id << 4) | row
    R4_V_CMP_GT_U32_E32  22, 11                     ; slot_flat < total_tiles * 16
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    ; tile_tok_idx[slot_flat] = m (s16 >> 3)
    R4_S_LSHR_B32        24, 16, R_IMM(3)           ; s24 = m
    R4_V_MOV_B32_E32     12, 24
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 11
    R4_GLOBAL_STORE_B32  13, 12, 6, 0
    ; tok_slot_map[i] = slot_flat
    R4_S_LSHL_B32        25, 16, R_IMM(2)
    R4_V_MOV_B32_E32     14, 25
    R4_GLOBAL_STORE_B32  14, 11, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 10           ; cursor_e++
    R4_S_MOV_B32         S_EXEC_LO, 17

.p2_next:
    R4_S_ADD_CO_U32      18, 18, R_IMM(4)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_BRANCH          .p2_lp

.p2_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
