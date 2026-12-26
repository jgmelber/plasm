; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_bucket_m32.asm
; 32-WG Parallel (1 WG per local expert e=0..31) 8-Wave32 MoE Token Bucketing
; 100% identical 64B kernarg ABI & bit-exact deterministic output!
;
; Architecture:
; - 32 WGs (grid_x = 32 * 256, block_x = 256, lds_bytes = 1024, vgprs = 24):
; * Pass 1: 8 waves/WG count local expert hits (4-token batched S_LOAD_B256, L2 broadcast)
; + LDS reduce + Wave32 prefix sum -> exact deterministic tile_off[e], total_tiles.
; * Step 2: Disjoint parallel metadata + tail -1 + non-local tok_tile_slot=-1 (ZERO races!).
; * Step 3: 32x parallel vectorized scatter (32 tokens/iter/wave, coalesced B32 stores!).
;
; Kernarg (64B):
; +0x00: u64 topk_ids (i32[M, 8])
; +0x08: u64 tile_local_e (i32[max_tiles])
; +0x10: u64 tile_tok_ids (i32[max_tiles * 32])
; +0x18: u64 tok_tile_slot (i32[M, 8])
; +0x20: u64 meta_out (u32[4])
; +0x28: u32 M (1..1024)
; +0x2C: u32 max_tiles
; +0x30: u64 _pad
; Launch: block_x = 256, grid_x = 32 * 256, lds_bytes = 1024, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%ifdef MS_SPX_TP4
%macro P1_COUNT_TOK 1 ; sbase (32, 40, 48, or 56) — counts experts 0..31 in v1, 32..63 in v11
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  ((%1) + _k), 12
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 2
    R4_V_CMP_EQ_U32_E32  ((%1) + _k), 10
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 11
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 2
    %assign _k _k + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 64, 2048, 24, 0, 0x80
%else
%macro P1_COUNT_TOK 1 ; sbase (32, 40, 48, or 56)
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  ((%1) + _k), 12
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 2
    %assign _k _k + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 64, 1024, 24, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = e_my = tgid (0..31)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=topk, s[6:7]=tile_e, s[8:9]=tile_tok, s[10:11]=tok_slot
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=meta_out, s14=M, s15=max_tiles
    R4_S_WAIT_KMCNT      0

    ; Save base topk_ids in s[64:65]
    R4_S_MOV_B32         64, 4
    R4_S_MOV_B32         65, 5

    ; Decompose tid (v0) -> wave_id (s16 = 0..7), lane (v12 = 0..31)
    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 13                   ; s16 = wave_id (0..7)
    R4_V_AND_B32_E32     12, R_IMM(31), 0           ; v12 = lane (0..31)
%ifdef MS_SPX_TP4
    R4_V_ADD_NC_U32_E32  10, R_IMM(32), 12          ; v10 = lane + 32 (32..63)
%endif

    ; Contiguous eighth: chunk = (M + 7) >> 3, m_start = w * chunk, m_end = min(M, m_start + chunk)
    R4_S_ADD_CO_U32      17, 14, R_IMM(7)
    R4_S_LSHR_B32        17, 17, R_IMM(3)           ; s17 = chunk
    R4_S_MUL_I32         18, 16, 17                 ; s18 = m_start
    R4_S_ADD_CO_U32      19, 18, 17                 ; s19 = m_start + chunk
    R4_S_CMP_LT_U32      19, 14
    R4_S_CBRANCH_SCC1    .mend_ok
    R4_S_MOV_B32         19, 14
.mend_ok:
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .mstart_ok
    R4_S_MOV_B32         18, 19
.mstart_ok:

    ; Wave's topk_ids pointer: s[20:21] = topk_ids + m_start * 32
    R4_S_LSHL_B32        22, 18, R_IMM(5)
    R4_S_ADD_CO_U32      20, 4, 22
    R4_S_ADD_CO_CI_U32   21, 5, R_IMM(0)

    ; --- Pass 1 (8x parallel, 4-token batched prefetch): count all 32 experts ---
    R4_S_MOV_B32         4, 20
    R4_S_MOV_B32         5, 21
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = local_cnt[lane]
%ifdef MS_SPX_TP4
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = local_cnt[lane + 32]
%endif
    R4_S_MOV_B32         24, 18                     ; s24 = m = m_start
    R4_S_MOV_B32_LIT     30, 128
.p1_lp4:
    R4_S_ADD_CO_U32      23, 24, R_IMM(4)
    R4_S_CMP_GE_U32      19, 23
    R4_S_CBRANCH_SCC0    .p1_lp1
    R4_S_LOAD_B256       32, 4, 0
    R4_S_LOAD_B256       40, 4, 32
    R4_S_LOAD_B256       48, 4, 64
    R4_S_LOAD_B256       56, 4, 96
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    P1_COUNT_TOK         32
    P1_COUNT_TOK         40
    P1_COUNT_TOK         48
    P1_COUNT_TOK         56
    R4_S_ADD_CO_U32      24, 24, R_IMM(4)
    R4_S_BRANCH          .p1_lp4

.p1_lp1:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B256       32, 4, 0
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    P1_COUNT_TOK         32
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p1_lp1
.p1_done:

%ifdef MS_SPX_TP4
    ; Write local_cnt[0..63] -> LDS[wave_id * 256 + e * 4]
    R4_S_LSHL_B32        22, 16, R_IMM(8)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; v14 = lane * 4
    R4_V_ADD_NC_U32_E32  15, 22, 14
    R4_DS_STORE_B32      15, 1,  0
    R4_DS_STORE_B32      15, 11, 128
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 8 waves read c0..c7 -> total cnt_lo (v1), wave_off_lo (v16), cnt_hi (v11), wave_off_hi (v18)
    R4_V_MOV_B32_E32     1,  R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    %assign _w 0
    %rep 8
    R4_DS_LOAD_B32       17, 14, (_w * 256)
    R4_DS_LOAD_B32       19, 14, (_w * 256 + 128)
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_LT_U32      R_IMM(_w), 16
    R4_S_CBRANCH_SCC0    .no_wo_%[_w]
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  18, R_VSRC(18), 19
.no_wo_%[_w]:
    R4_V_ADD_NC_U32_E32  1,  R_VSRC(1),  17
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 19
    %assign _w _w + 1
    %endrep

    ; n_tiles_lo = (v1 + 31) >> 5 -> v6, Wave32 inclusive prefix sum -> v2
    R4_V_ADD_NC_U32_E32  6, R_IMM(31), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 6
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  3, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(4), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_DS_BPERMUTE_B32   4, 3, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(2), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6            ; v3 = tile_off_lo[0..31]
    G1250_V_READLANE_B32_IMM 26, 2, 31              ; s26 = lo_total_tiles

    ; n_tiles_hi = (v11 + 31) >> 5 -> v7, Wave32 inclusive prefix sum -> v8
    R4_V_ADD_NC_U32_E32  7, R_IMM(31), 11
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 7
    R4_V_MOV_B32_E32     8, R_VSRC(7)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  9, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(4), 9
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   4, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(8), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  9, R_VSRC(8), 7
    R4_V_ADD_NC_U32_E32  9, 26, 9                   ; v9 = tile_off_hi[32..63] = lo_total + prefix_hi
    G1250_V_READLANE_B32_IMM 25, 8, 31
    R4_S_ADD_CO_U32      25, 25, 26                 ; s25 = total_tiles (all 64 experts!)

    R4_S_BARRIER

    ; Extract scalar params for THIS WG's expert e_my (s2 = 0..63):
    R4_S_CMP_LT_U32      2, R_IMM(32)
    R4_S_CBRANCH_SCC0    .extract_hi

    R4_V_CMP_EQ_U32_E32  2, 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_V_MOV_B32_E32     15, 22
    R4_DS_STORE_B32      15, 16, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_lds_lo
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_STORE_B32      15, 1, 0
    R4_DS_STORE_B32      15, 6, 4
    R4_DS_STORE_B32      15, 3, 8
.skip_w0_lds_lo:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .extract_done

.extract_hi:
    R4_V_CMP_EQ_U32_E32  2, 10
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_V_MOV_B32_E32     15, 22
    R4_DS_STORE_B32      15, 18, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_lds_hi
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_STORE_B32      15, 11, 0
    R4_DS_STORE_B32      15, 7,  4
    R4_DS_STORE_B32      15, 9,  8
.skip_w0_lds_hi:
    R4_S_MOV_B32         S_EXEC_LO, 28
.extract_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%else
    ; Write local_cnt[e] -> LDS[wave_id * 128 + e * 4]
    R4_S_LSHL_B32        22, 16, R_IMM(7)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; v14 = lane * 4
    R4_V_ADD_NC_U32_E32  15, 22, 14
    R4_DS_STORE_B32      15, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 8 waves read c0..c7 -> total cnt[lane] in v1, wave_off[w, lane] in v16
    R4_V_MOV_B32_E32     1,  R_IMM(0)               ; total cnt[lane]
    R4_V_MOV_B32_E32     16, R_IMM(0)               ; wave_off[w, lane]
    %assign _w 0
    %rep 8
    R4_DS_LOAD_B32       17, 14, (_w * 128)
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_LT_U32      R_IMM(_w), 16
    R4_S_CBRANCH_SCC0    .no_wo_%[_w]
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
.no_wo_%[_w]:
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 17
    %assign _w _w + 1
    %endrep

    ; n_tiles[lane] = (cnt[lane] + 31) >> 5 -> v6 (saved) and v2 (for Wave32 prefix sum)
    R4_V_ADD_NC_U32_E32  6, R_IMM(31), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 6
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  3, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(4), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_DS_BPERMUTE_B32   4, 3, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(2), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6            ; v3 = tile_off[lane]
    G1250_V_READLANE_B32_IMM 25, 2, 31              ; s25 = total_tiles

    ; Barrier so all 8 waves finish reading Pass 1 LDS before we reuse LDS[0..63]
    R4_S_BARRIER

    ; Extract scalar params for THIS WG's expert e_my (s2):
    ; Wave 0 lane == e_my writes cnt_my->LDS[0], n_tiles_my->LDS[4], tile_off_my->LDS[8]
    ; Every wave w lane == e_my writes wave_off[w, e_my]->LDS[32 + w*4]
    R4_V_CMP_EQ_U32_E32  2, 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_V_MOV_B32_E32     15, 22
    R4_DS_STORE_B32      15, 16, 0                  ; LDS[32 + w*4] = wave_off[w, e_my]
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_lds
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_STORE_B32      15, 1, 0                   ; LDS[0] = cnt_my
    R4_DS_STORE_B32      15, 6, 4                   ; LDS[4] = n_tiles_my
    R4_DS_STORE_B32      15, 3, 8                   ; LDS[8] = tile_off_my
.skip_w0_lds:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%endif

    ; All waves broadcast s66=cnt_my, s67=n_tiles_my, s68=tile_off_my, s69=wave_off_my
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_LOAD_B32       1, 15, 0
    R4_DS_LOAD_B32       6, 15, 4
    R4_DS_LOAD_B32       3, 15, 8
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_V_MOV_B32_E32     15, 22
    R4_DS_LOAD_B32       16, 15, 32
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 66, 1                    ; s66 = cnt_my
    R4_V_READFIRSTLANE_B32 67, 6                    ; s67 = n_tiles_my
    R4_V_READFIRSTLANE_B32 68, 3                    ; s68 = tile_off_my
    R4_V_READFIRSTLANE_B32 69, 16                   ; s69 = wave_off_my

    ; ========================================================================
    ; Step 2a: WG 0 writes meta_out[0] = total_tiles & tile_local_e[total_tiles..max_tiles-1] = -1
    ; ========================================================================
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF
    R4_V_MOV_B32_E32     15, 29                     ; v15 = -1
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_wg0_meta

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_meta_st
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 25
    R4_GLOBAL_STORE_B32  4, 5, 12, 0                ; meta_out[0] = total_tiles
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_meta_st:

    ; Fill tile_local_e[total_tiles..max_tiles-1] = -1 across all 256 threads of WG 0
    R4_S_MOV_B32_LIT     27, 256
    R4_S_MOV_B32         24, 25                     ; s24 = total_tiles
.init_le_tail:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC0    .skip_wg0_meta
    R4_V_ADD_NC_U32_E32  4, 24, 0                   ; t = s24 + tid
    R4_V_CMP_GT_U32_E32  15, 4                      ; t < max_tiles
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 15, 6, 0                ; tile_local_e[t] = -1
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 27
    R4_S_BRANCH          .init_le_tail
.skip_wg0_meta:

    ; ========================================================================
    ; Step 2b & 2c (Wave 0 of WG e_my):
    ; - tile_local_e[tile_off_my + t] = e_my | (valid_rows << 8)
    ; - tile_tok_ids[(tile_off_my << 5) + cnt_my .. (tile_off_my + n_tiles_my)*32 - 1] = -1
    ; ========================================================================
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_tiles
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_w0_tiles

    ; Fill tile_local_e for expert e_my (loop t = lane, lane+32, ... < n_tiles_my)
    R4_S_MOV_B32         24, R_IMM(0)
.fill_le_e:
    R4_S_CMP_LT_U32      24, 67
    R4_S_CBRANCH_SCC0    .fill_le_e_done
    R4_V_ADD_NC_U32_E32  4, 24, 12                  ; v4 = t = s24 + lane
    R4_V_CMP_GT_U32_E32  67, 4                      ; t < n_tiles_my
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 4             ; t << 5
    R4_V_SUB_NC_U32_E32  5, 66, 5                   ; cnt_my - (t << 5)
    R4_V_MOV_B32_E32     7, R_IMM(32)
    R4_V_CMP_LT_U32_E32  R_IMM(32), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7            ; valid_rows = min(32, ...)
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5
    R4_V_OR_B32_E32      5, 2, 5                    ; e_my | (valid_rows << 8)
    R4_V_ADD_NC_U32_E32  4, 68, 4                   ; tile_off_my + t
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  4, 5, 6, 0                 ; tile_local_e[tile_off_my + t]
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .fill_le_e
.fill_le_e_done:

    ; Tail padding -1 for last tile of expert e_my: [cnt_my .. n_tiles_my*32 - 1]
    R4_S_LSHL_B32        26, 67, R_IMM(5)           ; s26 = n_tiles_my * 32
    R4_V_ADD_NC_U32_E32  4, 66, 12                  ; v4 = cnt_my + lane
    R4_V_CMP_GT_U32_E32  26, 4                      ; cnt_my + lane < n_tiles_my * 32
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pad_st
    R4_S_LSHL_B32        27, 68, R_IMM(5)           ; tile_off_my * 32
    R4_V_ADD_NC_U32_E32  4, 27, 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  4, 15, 8, 0                ; tile_tok_ids[slot] = -1
.skip_pad_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_w0_tiles:

    ; ========================================================================
    ; Step 2d (Wave 1 of WG e_my): non-local tok_tile_slot[m*8 + k] = -1
    ; Disjoint token slice per WG: tok_per_wg = (M + 31) >> 5
    ; nl_start = e_my * tok_per_wg, nl_end = min(M, nl_start + tok_per_wg)
    ; ========================================================================
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC0    .skip_w1_nl
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_w1_nl

%ifdef MS_SPX_TP4
    R4_S_ADD_CO_U32      26, 14, R_IMM(63)
    R4_S_LSHR_B32        26, 26, R_IMM(6)           ; s26 = tok_per_wg = (M + 63) >> 6
    R4_S_MOV_B32_LIT     22, 64                     ; s22 = 64 (EP4 local expert count)
%else
    R4_S_ADD_CO_U32      26, 14, R_IMM(31)
    R4_S_LSHR_B32        26, 26, R_IMM(5)           ; s26 = tok_per_wg
%endif
    R4_S_MUL_I32         24, 2, 26                  ; s24 = nl_start
    R4_S_ADD_CO_U32      27, 24, 26                 ; s27 = nl_end
    R4_S_CMP_LT_U32      27, 14
    R4_S_CBRANCH_SCC1    .nl_end_ok
    R4_S_MOV_B32         27, 14
.nl_end_ok:
    R4_S_SUB_CO_U32      30, 14, R_IMM(1)           ; s30 = M - 1 (clamp)

.nl_lp:
    R4_S_CMP_LT_U32      24, 27
    R4_S_CBRANCH_SCC0    .skip_w1_nl
    R4_V_ADD_NC_U32_E32  2, 24, 12                  ; v2 = m = s24 + lane
    R4_V_MOV_B32_E32     3, 30
    R4_V_CMP_LT_U32_E32  30, 2                      ; M-1 < m?
    R4_V_CNDMASK_B32_E32 3, R_VSRC(2), 3            ; v3 = min(m, M-1)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 3             ; v4 = v3 * 32 (byte offset)
    R4_GLOBAL_LOAD_B128  16, 4, 64, 0               ; topk_ids[m, 0..3]
    R4_GLOBAL_LOAD_B128  20, 4, 64, 16              ; topk_ids[m, 4..7]
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_GT_U32_E32  27, 2                      ; m < nl_end
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .nl_next
    %assign _k 0
    %rep 8
%ifdef MS_SPX_TP4
    R4_V_CMP_LE_U32_E32  22, (16 + _k)              ; unsigned id[k] >= 64 (non-local or <0)
%else
    R4_V_CMP_LE_U32_E32  R_IMM(32), (16 + _k)       ; unsigned id[k] >= 32 (non-local or <0)
%endif
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .nl_sk_%[_k]
    R4_GLOBAL_STORE_B32  4, 15, 10, (_k * 4)        ; tok_tile_slot[m*8 + k] = -1
.nl_sk_%[_k]:
    R4_S_MOV_B32         S_EXEC_LO, 31
    %assign _k _k + 1
    %endrep
.nl_next:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .nl_lp
.skip_w1_nl:

    ; ========================================================================
    ; Step 3 (All 8 waves of WG e_my): 32x Parallel Vectorized Scatter
    ; Each wave scans [m_start..m_end) 32 tokens at a time!
    ; ========================================================================
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_LSHL_B32        70, 68, R_IMM(5)           ; tile_off_my * 32
    R4_S_ADD_CO_U32      70, 70, 69                 ; s70 = cur_slot = tile_off_my*32 + wave_off_my
    R4_S_SUB_CO_U32      30, 14, R_IMM(1)           ; s30 = M - 1 (clamp)
    R4_S_MOV_B32         24, 18                     ; s24 = m_base = m_start
    R4_V_MOV_B32_E32     6, R_IMM(1)                ; v6 = 1

.p3_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .done

    R4_V_ADD_NC_U32_E32  2, 24, 12                  ; v2 = m = m_base + lane
    R4_V_MOV_B32_E32     3, 30
    R4_V_CMP_LT_U32_E32  30, 2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(2), 3            ; v3 = min(m, M - 1)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3             ; v3 = v3 * 32 (byte offset into topk_ids)
    R4_GLOBAL_LOAD_B128  16, 3, 64, 0               ; topk_ids[m, 0..3]
    R4_GLOBAL_LOAD_B128  20, 3, 64, 16              ; topk_ids[m, 4..7]
    R4_S_WAIT_LOADCNT    0

    ; Check all 8 topk slots against s2 (e_my)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = hit (0 or 1)
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = k_hit (0..7)
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  2, (16 + _k)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_MOV_B32_E32     7, R_IMM(_k)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7
    %assign _k _k + 1
    %endrep

    ; Mask out lanes with m >= m_end
    R4_V_CMP_GT_U32_E32  19, 2                      ; m < m_end
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(7), 4            ; v4 = hit_masked (0 or 1)

    ; Wave32 inclusive prefix sum of v4 -> v8
    R4_V_MOV_B32_E32     8, R_VSRC(4)
    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  9, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(10), 9
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   10, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  11, R_VSRC(8), 10
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 11
    %assign _step (_step * 2)
    %endrep

    G1250_V_READLANE_B32_IMM 71, 8, 31              ; s71 = hits in this 32-token block
    R4_S_CMP_EQ_U32      71, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3_next

    ; slot = cur_slot + (inclusive_prefix - hit)
    R4_V_SUB_NC_U32_E32  9, R_VSRC(8), 4
    R4_V_ADD_NC_U32_E32  9, 70, 9                   ; v9 = global slot

    R4_V_CMP_EQ_U32_E32  R_IMM(1), 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 9
    R4_GLOBAL_STORE_B32  10, 2, 8, 0                ; tile_tok_ids[slot] = m (COALESCED!)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 2            ; m * 8
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 5          ; m * 8 + k_hit
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 11           ; * 4 bytes
    R4_GLOBAL_STORE_B32  11, 9, 10, 0               ; tok_tile_slot[m*8 + k_hit] = slot
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      70, 70, 71                 ; cur_slot += hits
.p3_next:
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .p3_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
