; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kernels/k_cb_moe_bucket_m32_ergo.asm
; Ergo serve: MoE token bucketing into BM-row expert tiles (default BM = 32) for
; the tep4 A8W4 expert GEMMs (ergo_moe_{up,dn}_m32_n128_k512_b2).
;
; The MS_SPX_TP4 path of muse_spark/serving/kernels/k_cb_moe_bucket_fast.asm
; (64 workgroups, one per local expert, 8 waves) with the tile height a
; parameter: BM_LOG2 = 5 (default) -> 32-row tiles. Assembled with
; -DBM_LOG2=4 it is byte-identical to the Muse TP4 kernel's code (checked
; 2026-12-19; this file adds the 16 KB prefetch guard).
;
; Output (the muse_spark / tep4 moe_gemm.py tile format):
;   tile_local_e[t]  local expert of tile t (t < meta[0]); -1 for t in
;                    [meta[0], max_tiles). pack_valid = 1 ORs (rows << 8) in:
;                    pass 0 for the tep4 GEMMs.
;   tile_tok_ids[t * BM + r]  token row of tile row r, -1 pad
;   tok_tile_slot[m * 8 + k]  tile row (t * BM + r) of pick (m, k), -1 if the
;                    expert is not local
;   meta[0]          tile count
; Experts ascending, tokens ascending within an expert (deterministic).
;
; Kernarg (64B):
;   +0x00: u64 topk_ids (i32[M, 8], local id 0..63 or -1)
;   +0x08: u64 tile_local_e (i32[max_tiles])
;   +0x10: u64 tile_tok_ids (i32[max_tiles * BM])
;   +0x18: u64 tok_tile_slot (i32[M, 8])
;   +0x20: u64 meta_out (u32[4])
;   +0x28: u32 M
;   +0x2C: u32 max_tiles
;   +0x30: u32 pack_valid
;   +0x34: u32 _pad, +0x38: u64 _pad
; Launch: block_x = 256, grid_x = 64 * 256, lds_bytes = 2048, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef BM_LOG2
%define BM_LOG2 5
%endif
%define BM (1 << BM_LOG2)

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro P1_COUNT_TOK_64 1 ; sbase (32, 40, 48, or 56)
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
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = e_my = tgid (0..63)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=topk, s[6:7]=tile_e, s[8:9]=tile_tok, s[10:11]=tok_slot
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=meta_out, s14=M, s15=max_tiles
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         64, 4
    R4_S_MOV_B32         65, 5

    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 13                   ; s16 = wave_id (0..7)
    R4_V_AND_B32_E32     12, R_IMM(31), 0           ; v12 = lane (0..31)
    R4_V_ADD_NC_U32_E32  10, R_IMM(32), 12          ; v10 = lane + 32 (32..63)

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

    R4_S_LSHL_B32        22, 18, R_IMM(5)
    R4_S_ADD_CO_U32      20, 4, 22
    R4_S_ADD_CO_CI_U32   21, 5, R_IMM(0)

    ; --- Pass 1: this wave's count of each local expert over its token chunk ---
    ; Vector loads (one token's 8 ids a lane, 32 tokens a round) + LDS atomics into the wave's
    ; 64 counters at [wave * 256 + e * 4] (the layout the reduction below reads).
    R4_S_LSHL_B32        22, 16, R_IMM(8)           ; s22 = wave * 256
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
    R4_V_ADD_NC_U32_E32  15, 22, 14                 ; v15 = wave * 256 + lane * 4
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(1)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 1, 0
    R4_DS_STORE_B32      15, 1, 128
    R4_S_MOV_B32         24, 18
.p1_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p1_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  2, 24, 12                  ; m = s24 + lane
    R4_V_CMP_GT_U32_E32  19, 2                      ; m < m_end
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 2             ; m * 32
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  16, 3, 64, 0
    R4_GLOBAL_LOAD_B128  20, 3, 64, 16
    R4_S_WAIT_LOADCNT    0
    %assign _k 0
    %rep 8
    R4_V_CMP_GT_U32_E32  R_IMM(64), (16 + _k)       ; local id (-1 = another rank's expert)
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), (16 + _k)
    R4_V_ADD_NC_U32_E32  4, 22, 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    dd 0xD8000000                                   ; ds_add_u32 v4, v6
    dd ((6 << 8) | 4)
    R4_S_MOV_B32         S_EXEC_LO, 31
    %assign _k _k + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .p1_lp
.p1_done:
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B32       1, 15, 0                   ; v1 = count of expert lane, v11 = of lane + 32
    R4_DS_LOAD_B32       11, 15, 128
    R4_S_WAIT_DSCNT      0

    R4_S_LSHL_B32        22, 16, R_IMM(8)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
    R4_V_ADD_NC_U32_E32  15, 22, 14
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 1,  0
    R4_DS_STORE_B32      15, 11, 128
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     1,  R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    %assign _w 0
    %rep 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): v17, v19 of the step before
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

    ; n_tiles_lo = (v1 + BM - 1) >> BM_LOG2 -> v6, Wave32 inclusive prefix sum -> v2
%if BM > 64  ; R_IMM(n) is 128 + n: inline only to 64
    R4_V_ADD_NC_U32_E32  6, R_IMM(64), 1
    R4_V_ADD_NC_U32_E32  6, R_IMM(BM - 65), 6
%else
    R4_V_ADD_NC_U32_E32  6, R_IMM(BM - 1), 1
%endif
    R4_V_LSHRREV_B32_E32 6, R_IMM(BM_LOG2), 6
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  3, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(4), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   4, 3, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(2), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6            ; v3 = tile_off_lo[0..31]
    G1250_V_READLANE_B32_IMM 26, 2, 31              ; s26 = lo_total_tiles

    ; n_tiles_hi = (v11 + BM - 1) >> BM_LOG2 -> v7, Wave32 inclusive prefix sum -> v8
%if BM > 64  ; R_IMM(n) is 128 + n: inline only to 64
    R4_V_ADD_NC_U32_E32  7, R_IMM(64), 11
    R4_V_ADD_NC_U32_E32  7, R_IMM(BM - 65), 7
%else
    R4_V_ADD_NC_U32_E32  7, R_IMM(BM - 1), 11
%endif
    R4_V_LSHRREV_B32_E32 7, R_IMM(BM_LOG2), 7
    R4_V_MOV_B32_E32     8, R_VSRC(7)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  9, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(4), 9
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   4, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(8), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  9, R_VSRC(8), 7
    R4_V_ADD_NC_U32_E32  9, 26, 9                   ; v9 = tile_off_hi[32..63]
    G1250_V_READLANE_B32_IMM 25, 8, 31
    R4_S_ADD_CO_U32      25, 25, 26                 ; s25 = total_tiles

    R4_S_BARRIER

    R4_S_CMP_LT_U32      2, R_IMM(32)
    R4_S_CBRANCH_SCC0    .extract_hi

    R4_V_CMP_EQ_U32_E32  2, 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_V_MOV_B32_E32     15, 22
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 16, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_lds_lo
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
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
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 18, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_lds_hi
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 11, 0
    R4_DS_STORE_B32      15, 7,  4
    R4_DS_STORE_B32      15, 9,  8
.skip_w0_lds_hi:
    R4_S_MOV_B32         S_EXEC_LO, 28
.extract_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     15, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       1, 15, 0
    R4_DS_LOAD_B32       6, 15, 4
    R4_DS_LOAD_B32       3, 15, 8
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     15, 22
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       16, 15, 32
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 66, 1                    ; s66 = cnt_my
    R4_V_READFIRSTLANE_B32 67, 6                    ; s67 = n_tiles_my
    R4_V_READFIRSTLANE_B32 68, 3                    ; s68 = tile_off_my
    R4_V_READFIRSTLANE_B32 69, 16                   ; s69 = wave_off_my

    ; Step 2a: WG 0 writes meta_out[0] = total_tiles & tile_local_e[total_tiles..max_tiles-1] = -1
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF
    R4_V_MOV_B32_E32     15, 29
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_wg0_meta

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_meta_st
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 25
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 5, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_meta_st:

    R4_S_MOV_B32_LIT     27, 256
    R4_S_MOV_B32         24, 25
.init_le_tail:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC0    .skip_wg0_meta
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  15, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  5, 15, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 27
    R4_S_BRANCH          .init_le_tail
.skip_wg0_meta:

    ; Step 2b & 2c (Wave 0): tile_local_e[tile_off_my + t] = e_my, tail tile_tok_ids = -1
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w0_tiles
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_w0_tiles

    ; Load pack_valid flag from kernarg +0x30 (0 = plain e_my (the tep4 GEMMs), 1 = e_my | (valid << 8))
    R4_S_LOAD_B32        70, 0, 48
    R4_S_WAIT_KMCNT      0

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     5, 2                       ; v5 = e_my (plain local_e if pack_valid == 0)
%if BM > 64
    R4_V_MOV_B32_E32     6, R_IMM(64)
    R4_V_LSHLREV_B32_E32 6, R_IMM(BM_LOG2 - 6), 6   ; v6 = BM
%else
    R4_V_MOV_B32_E32     6, R_IMM(BM)               ; v6 = BM (max valid rows per tile)
%endif
    R4_S_MOV_B32         24, R_IMM(0)
.fill_le_e:
    R4_S_CMP_LT_U32      24, 67
    R4_S_CBRANCH_SCC0    .fill_le_e_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 12
    R4_V_CMP_GT_U32_E32  67, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .le_plain
    R4_V_LSHLREV_B32_E32 5, R_IMM(BM_LOG2), 4       ; BM * t
    R4_V_SUB_NC_U32_E32  5, 66, 5                   ; rem = cnt_my - BM * t
%if BM > 64
    R4_V_CMP_LT_U32_E32  R_VSRC(6), 5               ; vcc = (BM < rem)
%else
    R4_V_CMP_LT_U32_E32  R_IMM(BM), 5               ; vcc = (BM < rem)
%endif
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6            ; valid = min(BM, rem)
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5             ; valid << 8
    R4_V_OR_B32_E32      5, 2, 5                    ; e_my | (valid << 8)
.le_plain:
    R4_V_ADD_NC_U32_E32  4, 68, 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 5, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .fill_le_e
.fill_le_e_done:

%if BM > 32
    ; BM > 32: the last tile's pad is up to BM - 1 rows, more than one store a lane: BM / 32 masked
    ; stores (exec 0 stores nothing), rows cnt_my + lane + 32 p < n_tiles_my * BM
    R4_S_LSHL_B32        26, 67, R_IMM(BM_LOG2)     ; n_tiles_my * BM
    R4_S_LSHL_B32        27, 68, R_IMM(BM_LOG2)     ; tile_off_my * BM
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 66, 12                  ; cnt_my + lane
%rep BM / 32
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0) (v5 is the previous store's address)
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_ADD_NC_U32_E32  5, 27, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  5, 15, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_ADD_NC_U32_E32  4, R_IMM(32), 4
%endrep
%else
    R4_S_LSHL_B32        26, 67, R_IMM(BM_LOG2)     ; n_tiles_my * BM
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 66, 12                  ; cnt_my + lane
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pad_st
    R4_S_LSHL_B32        27, 68, R_IMM(BM_LOG2)     ; tile_off_my * BM
    R4_V_ADD_NC_U32_E32  4, 27, 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 15, 8, 0
.skip_pad_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
%endif
.skip_w0_tiles:

    ; Step 2d (Wave 1): non-local tok_tile_slot[m*8 + k] = -1 (id >= 64)
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC0    .skip_w1_nl
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_w1_nl

    R4_S_ADD_CO_U32      26, 14, R_IMM(63)
    R4_S_LSHR_B32        26, 26, R_IMM(6)
    R4_S_MOV_B32_LIT     22, 64
    R4_S_MUL_I32         24, 2, 26
    R4_S_ADD_CO_U32      27, 24, 26
    R4_S_CMP_LT_U32      27, 14
    R4_S_CBRANCH_SCC1    .nl_end_ok
    R4_S_MOV_B32         27, 14
.nl_end_ok:
    R4_S_SUB_CO_U32      30, 14, R_IMM(1)

.nl_lp:
    R4_S_CMP_LT_U32      24, 27
    R4_S_CBRANCH_SCC0    .skip_w1_nl
    R4_V_ADD_NC_U32_E32  2, 24, 12
    R4_V_MOV_B32_E32     3, 30
    R4_V_CMP_LT_U32_E32  30, 2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(2), 3
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 3
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  16, 4, 64, 0
    R4_GLOBAL_LOAD_B128  20, 4, 64, 16
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_GT_U32_E32  27, 2
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .nl_next
    %assign _k 0
    %rep 8
    R4_V_CMP_LE_U32_E32  22, (16 + _k)
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .nl_sk_%[_k]
    R4_GLOBAL_STORE_B32  4, 15, 10, (_k * 4)
.nl_sk_%[_k]:
    R4_S_MOV_B32         S_EXEC_LO, 31
    %assign _k _k + 1
    %endrep
.nl_next:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .nl_lp
.skip_w1_nl:

    ; Step 3 (All 8 waves): 32x Parallel Vectorized Scatter
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_LSHL_B32        70, 68, R_IMM(BM_LOG2)     ; tile_off_my * BM
    R4_S_ADD_CO_U32      70, 70, 69                 ; s70 = cur_slot = tile_off_my*16 + wave_off_my
    R4_S_SUB_CO_U32      30, 14, R_IMM(1)
    R4_S_MOV_B32         24, 18
    R4_V_MOV_B32_E32     6, R_IMM(1)

.p3_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .done

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  2, 24, 12
    R4_V_MOV_B32_E32     3, 30
    R4_V_CMP_LT_U32_E32  30, 2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(2), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  16, 3, 64, 0
    R4_GLOBAL_LOAD_B128  20, 3, 64, 16
    R4_S_WAIT_LOADCNT    0

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  2, (16 + _k)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_MOV_B32_E32     7, R_IMM(_k)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7
    %assign _k _k + 1
    %endrep

    R4_V_CMP_GT_U32_E32  19, 2
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(7), 4

    R4_V_MOV_B32_E32     8, R_VSRC(4)
    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  9, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(10), 9
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   10, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  11, R_VSRC(8), 10
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 11
    %assign _step (_step * 2)
    %endrep

    G1250_V_READLANE_B32_IMM 71, 8, 31
    R4_S_CMP_EQ_U32      71, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3_next

    R4_V_SUB_NC_U32_E32  9, R_VSRC(8), 4
    R4_V_ADD_NC_U32_E32  9, 70, 9

    R4_V_CMP_EQ_U32_E32  R_IMM(1), 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 9
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  10, 2, 8, 0
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 5
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 11
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  11, 9, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      70, 70, 71
.p3_next:
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_BRANCH          .p3_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
