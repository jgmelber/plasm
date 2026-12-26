; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_bucket_fast.asm
; 8-Wave32 (256-thread, 1024B LDS) 4x-Unrolled Prefetched MoE Token Bucketing
; 100% identical 64B kernarg ABI & deterministic output to k_prefill_moe_bucket.asm
;
; Architecture:
; - 8 Wave32s/WG (block_x = 256, grid_x = 256, lds_bytes = 1024):
; * Each wave w (0..7) scans a contiguous eighth of tokens [m_start..m_end)
; with 4-token batched R4_S_LOAD_B256 prefetching (8x fewer KMCNT stalls!).
; * Parallel -1 fills across all 256 threads (2x faster!).
; * Exact same deterministic per-expert token order as 1-wave and 4-wave versions!
;
; Kernarg (64B):
;   +0x00: u64 topk_ids       (i32[M, 8])
;   +0x08: u64 tile_local_e   (i32[max_tiles])
;   +0x10: u64 tile_tok_ids   (i32[max_tiles * 16])
;   +0x18: u64 tok_tile_slot  (i32[M, 8])
;   +0x20: u64 meta_out       (u32[4])
;   +0x28: u32 M              (1..1024)
;   +0x2C: u32 max_tiles
;   +0x30: u64 _pad           (-DGFOLD build: u64 done_flag, u32* in VRAM)
;   +0x38: u64 _pad           (-DGFOLD build: u32 seq at +0x38, u32 _pad at +0x3C)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 1024, vgprs = 24
;
; -DGFOLD (k_cb_moe_bucket_fast_gf.bin, [GFOLD], itl/GFOLD_PROPOSAL.md): same outputs, plus a done flag for
;   k_cb_lamp_ag_preexp_norm_q4_gf, which runs CONCURRENTLY (its packet has no barrier bit) and scatters its rows into the
;   expert tiles itself. Every tile_tok_ids and tok_tile_slot store (the -1 fills and the pass-2 scatter) is SCOPE_DEV, so it
;   is visible device-wide (all XCCs) once STORECNT drains; after the final s_wait_storecnt 0 + s_barrier (all 8 waves'
;   stores acknowledged) wave 0 lane 0 stores seq to *done_flag with SCOPE_DEV. seq is a per-call value from the host
;   (never 0; the flag is zeroed at init), so a flag left by an earlier call never equals the seq being polled for.
;   It also writes tok_tile_pad[m*8 + k] = 16 - min(16, end_e - slot) for every local hit (end_e = tile_off_e*16 + cnt_e), i.e. for the
;   first slot of a tile the number of padding slots at the tail of that tile (SCOPE_DEV, at tok_tile_slot + GF_PAD_OFF: the slice is
;   128 KiB and tok_tile_slot uses at most CB_MAX_M * 32 B = 64 KiB), so the preexp WG gets its slots and padding counts in one load.
;   meta_out and tile_local_e keep their plain stores: only gu (behind a barrier packet) reads them.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV     0x00080000
%define GF_PAD_OFF          0x00010000      ; tok_tile_pad = tok_tile_slot + GF_PAD_OFF (same constant in muse_batch_816b.asm)

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset (R4_GLOBAL_STORE_B32 + scope:SCOPE_DEV)
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; TT_STORE_B32: stores to tile_tok_ids / tok_tile_slot (SCOPE_DEV in the GFOLD build, plain otherwise)
%macro TT_STORE_B32 4
%ifdef GFOLD
    G1250_GLOBAL_STORE_B32_DEV %1, %2, %3, %4
%else
    R4_GLOBAL_STORE_B32  %1, %2, %3, %4
%endif
%endmacro

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%ifdef MS_SPX_TP4
; ============================================================================
; MS_SPX_TP4: 64-WG Parallel (1 WG per local expert e=0..63) 8-Wave32 M16 Bucketing
; Launch: block_x = 256, grid_x = 64 * 256, lds_bytes = 2048, vgprs = 24
; ============================================================================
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

    ; --- Pass 1: count all 64 local experts ---
    R4_S_MOV_B32         4, 20
    R4_S_MOV_B32         5, 21
    R4_V_MOV_B32_E32     1,  R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_S_MOV_B32         24, 18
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
    P1_COUNT_TOK_64      32
    P1_COUNT_TOK_64      40
    P1_COUNT_TOK_64      48
    P1_COUNT_TOK_64      56
    R4_S_ADD_CO_U32      24, 24, R_IMM(4)
    R4_S_BRANCH          .p1_lp4

.p1_lp1:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B256       32, 4, 0
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    P1_COUNT_TOK_64      32
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p1_lp1
.p1_done:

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

    ; M_TILE=16: n_tiles_lo = (v1 + 15) >> 4 -> v6, Wave32 inclusive prefix sum -> v2
    R4_V_ADD_NC_U32_E32  6, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(4), 6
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

    ; M_TILE=16: n_tiles_hi = (v11 + 15) >> 4 -> v7, Wave32 inclusive prefix sum -> v8
    R4_V_ADD_NC_U32_E32  7, R_IMM(15), 11
    R4_V_LSHRREV_B32_E32 7, R_IMM(4), 7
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

    ; Load pack_valid flag from kernarg +0x30 (0 = plain e_my, 1 = e_my | (valid << 8) for MXFP4 M16!)
    R4_S_LOAD_B32        70, 0, 48
    R4_S_WAIT_KMCNT      0

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     5, 2                       ; v5 = e_my (plain local_e if pack_valid == 0)
    R4_V_MOV_B32_E32     6, R_IMM(16)               ; v6 = 16 (max valid rows per M16 tile)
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
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 4             ; 16 * t
    R4_V_SUB_NC_U32_E32  5, 66, 5                   ; rem = cnt_my - 16 * t
    R4_V_CMP_LT_U32_E32  R_IMM(16), 5               ; vcc = (16 < rem)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6            ; valid = min(16, rem)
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

    R4_S_LSHL_B32        26, 67, R_IMM(4)           ; n_tiles_my * 16
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 66, 12                  ; cnt_my + lane
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pad_st
    R4_S_LSHL_B32        27, 68, R_IMM(4)           ; tile_off_my * 16
    R4_V_ADD_NC_U32_E32  4, 27, 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 15, 8, 0
.skip_pad_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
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

    R4_S_LSHL_B32        70, 68, R_IMM(4)           ; tile_off_my * 16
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

%macro P2_SCATTER_TOK 2 ; sbase, tag
    R4_V_MOV_B32_E32     9, 24
    R4_S_LSHL_B32        27, 24, R_IMM(5)           ; m * 32
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  ((%1) + _k), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_sk_%2_%[_k]
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    TT_STORE_B32         8, 9, 8, 0                 ; tile_tok_ids[slot] = m
    R4_V_MOV_B32_E32     10, 27
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    TT_STORE_B32         10, 7, 10, (_k * 4)        ; tok_tile_slot[m*8 + k] = slot
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 7
.p2_sk_%2_%[_k]:
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _k _k + 1
    %endrep
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
%endmacro

GFX1250_KERNEL_DESC 256, 64, 1024, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=topk, s[6:7]=tile_e, s[8:9]=tile_tok, s[10:11]=tok_slot
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=meta_out, s14=M, s15=max_tiles
    R4_S_WAIT_KMCNT      0

    ; Decompose tid (v0) -> wave_id (s16 = 0..7), lane e (v12 = 0..31)
    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 13                   ; s16 = wave_id (0..7)
    R4_V_AND_B32_E32     12, R_IMM(31), 0           ; v12 = lane e (0..31)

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

    ; Save wave's topk_ids pointer: s[20:21] = topk_ids + m_start * 32
    R4_S_LSHL_B32        22, 18, R_IMM(5)
    R4_S_ADD_CO_U32      20, 4, 22
    R4_S_ADD_CO_CI_U32   21, 5, R_IMM(0)

    ; --- Pass 1 (8x parallel, 4-token batched prefetch): count local expert hits ---
    R4_S_MOV_B32         4, 20
    R4_S_MOV_B32         5, 21
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = local_cnt[e]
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

    ; Write local_cnt[e] -> LDS[wave_id * 128 + e * 4]
    R4_S_LSHL_B32        22, 16, R_IMM(7)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; e * 4
    R4_V_ADD_NC_U32_E32  15, 22, 14
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      15, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 8 waves read c0..c7 -> total cnt[e] in v1, wave_off[w,e] in v16
    R4_V_MOV_B32_E32     1,  R_IMM(0)               ; total cnt[e]
    R4_V_MOV_B32_E32     16, R_IMM(0)               ; wave_off[w, e]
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

    ; n_tiles_e = (cnt[e] + 15) >> 4 -> v6 (saved) and v2 (for Wave32 prefix sum)
    R4_V_ADD_NC_U32_E32  6, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(4), 6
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

    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6
    G1250_V_READLANE_B32_IMM 25, 2, 31              ; s25 = total_tiles

    ; Wave 0 lane 0 writes meta_out[0] = total_tiles
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_meta
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 25
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 5, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_meta:

    ; --- Parallel -1 Initialization across all 256 threads (stride 256!) ---
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF
    R4_S_MOV_B32_LIT     30, 256
    R4_V_MOV_B32_E32     11, 29

    ; 1. tile_local_e[0..max_tiles-1] = -1
    R4_S_MOV_B32         24, R_IMM(0)
.init_le_lp:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC0    .init_le_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  15, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  5, 11, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_le_lp
.init_le_done:

    ; 2. tile_tok_ids[0..total_tiles*16 - 1] = -1
    R4_S_LSHL_B32        26, 25, R_IMM(4)
    R4_S_MOV_B32         24, R_IMM(0)
.init_tt_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_tt_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    TT_STORE_B32         5, 11, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_tt_lp
.init_tt_done:

    ; 3. tok_tile_slot[0..M*8 - 1] = -1
    R4_S_LSHL_B32        26, 14, R_IMM(3)
    R4_S_MOV_B32         24, R_IMM(0)
.init_ts_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_ts_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    TT_STORE_B32         5, 11, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_ts_lp
.init_ts_done:

    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER

    ; Wave 0 fills tile_local_e[tile_off[e] + t] = e
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_fill_le
    R4_S_MOV_B32         24, R_IMM(0)
.fill_le_lp:
    R4_V_CMP_LT_U32_E32  24, 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fill_le_done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  4, 24, 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  4, 12, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .fill_le_lp
.fill_le_done:
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_fill_le:

    ; --- Pass 2 (8x parallel, 4-token batched prefetch): scatter tokens ---
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 16
%ifdef GFOLD
    R4_V_LSHLREV_B32_E32 18, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  18, R_VSRC(18), 1          ; v18 = end_e = tile_off_e*16 + cnt_e
    R4_V_MOV_B32_E32     20, R_IMM(16)
    R4_S_MOV_B32_LIT     66, GF_PAD_OFF
    R4_S_ADD_CO_U32      64, 10, 66
    R4_S_ADD_CO_CI_U32   65, 11, R_IMM(0)           ; s[64:65] = tok_tile_pad
%endif
    R4_S_MOV_B32         4, 20
    R4_S_MOV_B32         5, 21
    R4_S_MOV_B32         24, 18
    R4_S_MOV_B32_LIT     30, 128
.p2_lp4:
    R4_S_ADD_CO_U32      23, 24, R_IMM(4)
    R4_S_CMP_GE_U32      19, 23
    R4_S_CBRANCH_SCC0    .p2_lp1
    R4_S_LOAD_B256       32, 4, 0
    R4_S_LOAD_B256       40, 4, 32
    R4_S_LOAD_B256       48, 4, 64
    R4_S_LOAD_B256       56, 4, 96
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    P2_SCATTER_TOK       32, u0
    P2_SCATTER_TOK       40, u1
    P2_SCATTER_TOK       48, u2
    P2_SCATTER_TOK       56, u3
    R4_S_BRANCH          .p2_lp4

.p2_lp1:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LOAD_B256       32, 4, 0
    R4_S_ADD_CO_U32      4, 4, R_IMM(32)
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    P2_SCATTER_TOK       32, s1
    R4_S_BRANCH          .p2_lp1
.p2_done:

    R4_S_WAIT_STORECNT   0
%ifdef GFOLD
    ; Release: every wave's SCOPE_DEV stores are acknowledged (STORECNT 0) before the barrier; then one store of seq.
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gf_done
    R4_S_LOAD_B128       20, 0, 0x30                ; s[20:21] = done_flag, s22 = seq
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 22
    G1250_GLOBAL_STORE_B32_DEV 4, 5, 20, 0          ; *done_flag = seq
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_STORECNT   0
.gf_done:
%endif
    R4_S_ENDPGM
%endif
