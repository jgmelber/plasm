; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_moe_bucket.asm
; 1-Wave32 Atomic-Free Zero-LDS MoE Token Bucketing for Prefill (EP8: 32 experts)
;
; Scans topk_ids[M, 8] (0..31 local expert ID, or -1 remote) and builds:
; - meta_out[0] = total_tiles (sum over e=0..31 of ceil(cnt[e]/16))
; - tile_local_e[0..max-1] = local expert ID for each 16-row tile (or -1)
; - tile_tok_ids[0..tot*16-1]= token index m (0..M-1) or -1 (padding)
; - tok_tile_slot[0..M*8-1] = flat_slot (tile*16 + row) or -1 (remote)
;
; Kernarg (64B):
; +0x00: u64 topk_ids (i32[M, 8])
; +0x08: u64 tile_local_e (i32[max_tiles])
; +0x10: u64 tile_tok_ids (i32[max_tiles * 16])
; +0x18: u64 tok_tile_slot (i32[M, 8])
; +0x20: u64 meta_out (u32[4])
; +0x28: u32 M (1..1024)
; +0x2C: u32 max_tiles (e.g. min(544, ceil(M*8/16) + 32))
; +0x30: u64 _pad
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=topk_ids, s[6:7]=tile_local_e, s[8:9]=tile_tok_ids, s[10:11]=tok_tile_slot
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=meta_out, s14=M, s15=max_tiles
    R4_S_WAIT_KMCNT      0

    ; Save topk_ids base in s[20:21]
    R4_S_MOV_B32         20, 4
    R4_S_MOV_B32         21, 5

    ; Pass 1: count tokens per local expert e = v0 (0..31) into v1
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = cnt[e] = 0
    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = m = 0
.p1_lp:
    R4_S_CMP_LT_U32      24, 14
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B256       32, 4, 0                   ; s[32:39] = topk_ids[m, 0..7]
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0

    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  (32 + _k), 0
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 2
    %assign _k _k + 1
    %endrep

    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p1_lp
.p1_done:

    ; n_tiles_e = (cnt[e] + 15) >> 4 -> v6 (saved) and v2 (for prefix sum)
    R4_V_ADD_NC_U32_E32  6, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(4), 6
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    ; Wave32 inclusive prefix sum of v2 using ds_bpermute (steps 1, 2, 4, 8, 16)
    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  3, 29, 0                   ; lane - step (only used when lane >= step)
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 0            ; vcc = (step <= lane)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(4), 3            ; clamp src lane to 0 if lane < step
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3             ; src_lane * 4
    R4_DS_BPERMUTE_B32   4, 3, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(2), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 0
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    %assign _step (_step * 2)
    %endrep

    ; tile_off[e] = inclusive - n_tiles_e -> v3
    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6
    ; total_tiles = lane 31's inclusive sum -> s25
    G1250_V_READLANE_B32_IMM 25, 2, 31

    ; Store total_tiles to meta_out[0] (lane 0 -> offset 0, lanes 1..31 -> offset 4)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_V_MOV_B32_E32     4, R_IMM(4)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 5            ; v4 = (lane==0) ? 0 : 4
    R4_V_MOV_B32_E32     5, 25                      ; v5 = total_tiles
    R4_GLOBAL_STORE_B32  4, 5, 12, 0

    ; Initialize tile_local_e[0..max_tiles-1] = -1
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF
    R4_V_MOV_B32_E32     11, 29
    R4_S_MOV_B32         24, R_IMM(0)
.init_le_lp:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC0    .init_le_done
    R4_V_ADD_NC_U32_E32  4, 24, 0                   ; idx = base + lane
    ; Use EXEC mask via V_CMP_GT_U32_E32 (src0=s15, vsrc1=v4 -> s15 > v4, i.e., v4 < max_tiles)
    R4_V_CMP_GT_U32_E32  15, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 11, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .init_le_lp
.init_le_done:

    ; Initialize tile_tok_ids[0..total_tiles*16 - 1] = -1
    R4_S_LSHL_B32        26, 25, R_IMM(4)           ; s26 = total_tiles * 16
    R4_S_MOV_B32         24, R_IMM(0)
.init_tt_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_tt_done
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 11, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .init_tt_lp
.init_tt_done:

    ; Initialize tok_tile_slot[0..M*8 - 1] = -1
    R4_S_LSHL_B32        26, 14, R_IMM(3)           ; s26 = M * 8
    R4_S_MOV_B32         24, R_IMM(0)
.init_ts_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_ts_done
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 11, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .init_ts_lp
.init_ts_done:

    ; Wait for -1 fills before overwriting active entries
    R4_S_WAIT_STORECNT   0

    ; Fill tile_local_e[tile_off[e] + t] = e for t = 0 .. n_tiles_e - 1
    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = t = 0
.fill_le_lp:
    R4_V_CMP_LT_U32_E32  24, 6                      ; vcc = (t < n_tiles_e)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fill_le_done
    R4_V_ADD_NC_U32_E32  4, 24, 3                   ; tile_idx = tile_off[e] + t
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; byte offset
    R4_GLOBAL_STORE_B32  4, 0, 6, 0                 ; tile_local_e[tile_idx] = e
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .fill_le_lp
.fill_le_done:
    R4_S_MOV_B32         S_EXEC_LO, 28

    ; Pass 2: scatter token indices into tile_tok_ids and tok_tile_slot
    ; v7 = cur_slot[e] = tile_off[e] << 4
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 3
    R4_S_MOV_B32         4, 20                      ; restore topk_ids
    R4_S_MOV_B32         5, 21
    R4_S_MOV_B32         24, R_IMM(0)               ; m = 0
.p2_lp:
    R4_S_CMP_LT_U32      24, 14
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LOAD_B256       32, 4, 0                   ; s[32:39] = topk_ids[m, 0..7]
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_E32     9, 24                      ; v9 = m
    R4_S_LSHL_B32        27, 24, R_IMM(5)           ; s27 = (m * 8) * 4 = m * 32

    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  (32 + _k), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_skip_%+_k
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 7             ; flat_slot * 4
    R4_GLOBAL_STORE_B32  8, 9, 8, 0                 ; tile_tok_ids[flat_slot] = m
    R4_V_MOV_B32_E32     10, 27
    R4_GLOBAL_STORE_B32  10, 7, 10, (_k * 4)        ; tok_tile_slot[m*8 + k] = flat_slot
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 7             ; cur_slot[e]++
.p2_skip_%+_k:
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _k _k + 1
    %endrep

    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p2_lp
.p2_done:

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
