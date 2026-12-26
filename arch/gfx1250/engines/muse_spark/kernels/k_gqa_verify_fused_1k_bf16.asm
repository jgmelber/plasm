; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_fused_1k_bf16.asm
; 1-Pass Fused 16-WG (8Q-per-WG) Exact 2-Term BF16 WMMA FlashAttention GQA
; Target: gfx1250, Wave32
;
; v3 Optimizations:
; 1. 32-Token Aligned Split Sizing:
; - Aligns split_size to a multiple of 32 tokens so sp16 wastes ZERO
; partial tiles at ctx=256 (8 active waves x 32 toks, 8 empty waves)!
; 2. Double-Buffered 2-Slot Per-Wave LDS V-Transpose (2304 B/wave):
; - Stores V_tile0 -> slot 0 and V_tile1 -> slot 1 back-to-back (1 wait!)
; - Overlaps V_tile2/V_tile3 DS_STORE with PV_TILE 0/1 WMMA!
; 3. Fast 9-op RTN 2-Term BF16 Packing (`PACK_2TERM_BF16_PAIR`, <= 1 ULP!)
; 4. Interleaved 16x V_EXP_F32 + 32x O-Rescale V_MUL_F32 (hides trans!)
; 5. Software-Pipelined K/V Global Loads (overlaps V0/V1 with Softmax+Pack,
; V2/V3 with PV_TILE 0/1!)
; 6. Parallel 2-Stage LDS Tree Merge for SPLITS=16!
;
; Build variants (default SPLITS=8, override with -DSPLITS=16):
; SPLITS=8: block_x = 256, grid_x = (B * kv_heads_pg) * 256, lds_bytes = 18432
; SPLITS=16: block_x = 512, grid_x = (B * kv_heads_pg) * 512, lds_bytes = 36864
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef SPLITS
%define SPLITS 8
%endif

%if SPLITS == 8
  %define SPLIT_SHIFT 3
  %define SPLIT_ROUND 7
  %define LDS_BYTES   18432
%elif SPLITS == 16
  %define SPLIT_SHIFT 4
  %define SPLIT_ROUND 15
  %define LDS_BYTES   36864
%else
  %error "SPLITS must be 8 or 16"
%endif

%define SLOT_STRIDE     272
%define HEAD_LDS_STRIDE (SPLITS * SLOT_STRIDE)
%define V_ROW_STRIDE    36
%define V_SLOT_BYTES    (32 * V_ROW_STRIDE)     ; 1152 bytes/slot
%define V_WAVE_STRIDE   (2 * V_SLOT_BYTES)      ; 2304 bytes/wave (2 slots!)

; Verified via llvm-mc --mcpu=gfx1250: v_readlane_b32 sdst, vsrc, lane_imm
%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; Fast 9-op RTN 2-Term BF16 Pack (<= 1 BF16 ULP exact parity!):
; lane_row < 8 (vcc=0): rtn_bf16(f)
; lane_row >= 8 (vcc=1): rtn_bf16(f - rtn_bf16(f))
; Expects: vcc = (lane_row >= 8), s26 = 0x00007FFF, s27 = 0xFFFF0000, s28 = 0x07060302
; Clobbers: v13, v14, v15
%macro PACK_2TERM_BF16_PAIR 3 ; vdst, v_even, v_odd
    R4_V_ADD_NC_U32_E32  14, 26, (%2)
    R4_V_AND_B32_E32     14, 27, 14
    R4_V_SUB_F32_E32     13, R_VSRC((%2)), 14
    R4_V_ADD_NC_U32_E32  13, 26, 13
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 13
    R4_V_ADD_NC_U32_E32  15, 26, (%3)
    R4_V_AND_B32_E32     15, 27, 15
    R4_V_SUB_F32_E32     13, R_VSRC((%3)), 15
    R4_V_ADD_NC_U32_E32  13, 26, 13
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 13
    R4_V_PERM_B32        (%1), R_VSRC(15), R_VSRC(14), 28
%endmacro

; Read transposed 16x32 V tile from LDS slot (slot_off = 0 or V_SLOT_BYTES) into v[80:87]
; using scratch v[96:103] (does NOT touch v[72:79] or v[88:95]!)
%macro PV_LOAD_SLOT 1 ; slot_off (0 or V_SLOT_BYTES)
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (80 + _k), 6, ((%1) + _k * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _k), 6, ((%1) + (8 + _k) * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
%endmacro

%macro PV_PERM_WMMA 1 ; o_vbase (32, 40, 48, or 56)
    R4_V_PERM_B32        80, R_VSRC(81), R_VSRC(80), R_VSRC(7)
    R4_V_PERM_B32        81, R_VSRC(83), R_VSRC(82), R_VSRC(7)
    R4_V_PERM_B32        82, R_VSRC(85), R_VSRC(84), R_VSRC(7)
    R4_V_PERM_B32        83, R_VSRC(87), R_VSRC(86), R_VSRC(7)
    R4_V_PERM_B32        84, R_VSRC(97),  R_VSRC(96),  R_VSRC(7)
    R4_V_PERM_B32        85, R_VSRC(99),  R_VSRC(98),  R_VSRC(7)
    R4_V_PERM_B32        86, R_VSRC(101), R_VSRC(100), R_VSRC(7)
    R4_V_PERM_B32        87, R_VSRC(103), R_VSRC(102), R_VSRC(7)
    G1250_V_WMMA_F32_16X16X32_BF16 (%1), 64, 80, (%1)
%endmacro

; 104 VGPRs, 64 SGPRs, LDS_BYTES
GFX1250_KERNEL_DESC 256, 80, LDS_BYTES, 104, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid (0..B*kv_heads_pg-1), s3 = wave_id (0..SPLITS-1), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (tok = s20, kv_h = s21), head_idx0 = s22 = tgid * 8
    R4_S_LSHL_B32        22, 2, R_IMM(3)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BARRIER
    R4_S_BARRIER
%if SPLITS == 16
    R4_S_BARRIER
%endif
    R4_S_ENDPGM
.tok_ok:

    R4_S_LSHL_B32        19, 18, R_IMM(7)           ; s19 = kv_stride
    R4_S_LSHL_B32        25, 18, R_IMM(12)          ; s25 = 32 * kv_stride
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 0x07060302
    R4_S_MOV_B32_LIT     29, 0xFF800000

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4

    ; Causal & SWA bounds: [t_start = s24, t_end = s23)
    R4_S_ADD_CO_U32      23, 14, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 30
.win_done:

    ; 32-Token Aligned Split Sizing:
    ; n_chunks = (n_toks + 31) >> 5
    ; chunks_per_split = (n_chunks + SPLITS - 1) >> SPLIT_SHIFT
    ; split_size = chunks_per_split << 5
    R4_S_SUB_CO_U32      30, 23, 24
    R4_S_ADD_CO_U32      31, 30, R_IMM(31)
    R4_S_LSHR_B32        31, 31, R_IMM(5)
    R4_S_ADD_CO_U32      31, 31, R_IMM(SPLIT_ROUND)
    R4_S_LSHR_B32        31, 31, R_IMM(SPLIT_SHIFT)
    R4_S_LSHL_B32        31, 31, R_IMM(5)           ; s31 = split_size (multiple of 32!)
    R4_S_MUL_I32         30, 3, 31
    R4_S_ADD_CO_U32      24, 24, 30

    R4_V_MOV_B32_E32     8, 29
    R4_V_MOV_B32_E32     9, R_IMM(0)
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .split_nonempty
    R4_S_BRANCH          .split_store_bar

.split_nonempty:
    R4_S_ADD_CO_U32      30, 24, 31
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .end_clamped
    R4_S_MOV_B32         23, 30
.end_clamped:
    R4_S_SUB_CO_U32      23, 23, 24                 ; s23 = rem (>= 1)

    ; Load Q[head_idx0 + (lane_row & 7), 0..63]
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6, 30
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_V_AND_B32_E32     14, R_IMM(7), 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(8), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(6), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15

    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  72, 14, 6, 32
    R4_GLOBAL_LOAD_B128  76, 14, 6, 48
    R4_GLOBAL_LOAD_B128  80, 14, 6, 128
    R4_GLOBAL_LOAD_B128  84, 14, 6, 144
    R4_GLOBAL_LOAD_B128  88, 14, 6, 160
    R4_GLOBAL_LOAD_B128  92, 14, 6, 176

    ; Advance k_cache and v_cache
    R4_S_MUL_I32         30, 24, 18
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        30, 30, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute K/V byte offsets
    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15
    R4_S_LSHL_B32        30, 19, R_IMM(3)
    R4_V_ADD_NC_U32_E32  3, 30, 2
    R4_V_MUL_LO_U32      4, R_VSRC(0), 19

    ; Precompute 2-slot per-wave LDS transpose addresses (2304 B/wave)
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_S_MUL_I32         30, 3, 30
    R4_S_MOV_B32_LIT     31, V_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(0), 31
    R4_V_ADD_NC_U32_E32  5, 30, 5

    R4_S_MOV_B32_LIT     31, (16 * V_ROW_STRIDE)
    R4_V_MUL_LO_U32      6, R_VSRC(13), 31
    R4_V_ADD_NC_U32_E32  6, 30, 6
    R4_V_AND_B32_E32     15, R_IMM(14), 12
    R4_V_LSHLREV_B32_E32 15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 15

    R4_V_AND_B32_E32     15, R_IMM(1), 12
    R4_V_CMP_NE_U32_E32  R_IMM(0), 15
    R4_V_MOV_B32_LIT     7,  0x05040100
    R4_V_MOV_B32_E32     15, 28
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7), 15

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B
    R4_S_WAIT_LOADCNT    0

    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    %assign _qi _qi + 1
    %endrep

    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (16 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    PACK_2TERM_BF16_PAIR (24 + _p), (80 + 2*_p), (80 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; ========================================================================
    ; Main Software-Pipelined 32-Token WMMA FlashAttention Loop
    ; Prologue: clamp if rem < 32, prefetch K0 -> v[72:79], v[88:95]
    ; ========================================================================
    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .pro_k0

    ; Partial first/only tile (1 <= rem < 32): clamp K0, K1, V offsets
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_S_SUB_CO_U32      31, 23, R_IMM(1)
    R4_V_MOV_B32_E32     15, 31

    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, R_IMM(8), 2

    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 14

    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15
    R4_V_MUL_LO_U32      3, R_VSRC(3), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 14

    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(0), 15
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19

.pro_k0:
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80

.tile_lp:
    ; 1. Issue ALL 4 K1 loads: K1(d=0..31) -> v[96:103], K1(d=32..63) -> v[80:87]
    R4_GLOBAL_LOAD_B128  96,  3, 8, 0
    R4_GLOBAL_LOAD_B128  100, 3, 8, 16
    R4_GLOBAL_LOAD_B128  80,  3, 8, 64
    R4_GLOBAL_LOAD_B128  84,  3, 8, 80
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Zero S0 (v[64:71]) while waiting for prefetched K0 (leave 4 K1 loads in flight!)
    %assign _r 64
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 64, 72, 16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 64, 88, 24, 64

    ; Prefetch V_tile0 (d=0..15) -> v[88:95] now that K0 is consumed!
    R4_GLOBAL_LOAD_B128  88, 4, 10, 0
    R4_GLOBAL_LOAD_B128  92, 4, 10, 16

    ; Zero S1 (v[72:79]) and combine S0 = S0_hi + S0_lo while K1 + V_tile0 load!
    %assign _r 72
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    %assign _s 64
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    ; Wait for K1 (leave V_tile0's 2 loads in flight!)
    R4_S_WAIT_LOADCNT    2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 96, 16, 72
    G1250_V_WMMA_F32_16X16X32_BF16 72, 80, 24, 72

    ; Prefetch V_tile1 (d=16..31) -> v[80:87] BEFORE Softmax + PACK_2TERM!
    R4_GLOBAL_LOAD_B128  80, 4, 10, 32
    R4_GLOBAL_LOAD_B128  84, 4, 10, 48

    %assign _s 72
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .no_mask

    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13
    R4_V_MOV_B32_E32     15, 29
    %assign _j 0
    %rep 16
    R4_V_CMP_LE_U32_E32  23, 14
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; 3. Online Softmax across all 32 keys
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11

    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_MOV_B32_E32     8,  R_VSRC(11)

    %assign _j 0
    %rep 16
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 11
    %assign _j _j + 1
    %endrep

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q
    %assign _q _q + 1
    %endrep

    ; Interleave 16x V_EXP_F32 with 32x O-rescale V_MUL_F32
    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + 2*_q),     R_VSRC(64 + 2*_q)
    R4_V_MUL_F32_E32     (32 + _q), (32 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), (32 + _q), (40 + _q)
    R4_V_EXP_F32_E32     (64 + 2*_q + 1), R_VSRC(64 + 2*_q + 1)
    R4_V_MUL_F32_E32     (48 + _q), (32 + _q), (48 + _q)
    R4_V_MUL_F32_E32     (56 + _q), (32 + _q), (56 + _q)
    %assign _q _q + 1
    %endrep

    R4_V_ADD_F32_E32     14, R_VSRC(64), 65
    R4_V_ADD_F32_E32     15, R_VSRC(66), 67
    R4_V_ADD_F32_E32     11, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(72), 73
    R4_V_ADD_F32_E32     11, R_VSRC(74), 75
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(76), 77
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(78), 79
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; 4. Fast 9-op RTN 2-Term BF16 Pack P[0..15] -> P_packed[0..7] (v[64:71])
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (64 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; 5. Double-Buffered 2-Slot LDS V-Transpose + Pipelined PV_TILE 0..3 + Next-Iter K0 Prefetch!
    ; V_tile0 is in v[88:95], V_tile1 is in v[80:87] -> store BOTH to slot 0 & slot 1!
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, 0                   ; V_tile0 -> slot 0
    R4_DS_STORE_B128     5, 92, 16
    R4_DS_STORE_B128     5, 80, (V_SLOT_BYTES + 0)  ; V_tile1 -> slot 1
    R4_DS_STORE_B128     5, 84, (V_SLOT_BYTES + 16)
    ; Prefetch BOTH V_tile2 -> v[72:79] and V_tile3 -> v[88:95] right now!
    R4_GLOBAL_LOAD_B128  72, 4, 10, 64
    R4_GLOBAL_LOAD_B128  76, 4, 10, 80
    R4_GLOBAL_LOAD_B128  88, 4, 10, 96
    R4_GLOBAL_LOAD_B128  92, 4, 10, 112
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_WAIT_DSCNT      0
    PV_LOAD_SLOT         0
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    2
    R4_DS_STORE_B128     5, 72, 0                   ; V_tile2 -> slot 0
    R4_DS_STORE_B128     5, 76, 16
    PV_PERM_WMMA         32                         ; O_d0

    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, (V_SLOT_BYTES + 0)  ; V_tile3 -> slot 1
    R4_DS_STORE_B128     5, 92, (V_SLOT_BYTES + 16)
    PV_PERM_WMMA         40                         ; O_d1

    PV_LOAD_SLOT         0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         48                         ; O_d2

    ; Check if another iteration remains; if so, prefetch next K0 into v[72:79], v[88:95]
    ; IN PARALLEL with PV_LOAD_SLOT 1 + PV_PERM_WMMA 56 (O_d3)!
    R4_S_CMP_LT_U32      R_IMM(32), 23
    R4_S_CBRANCH_SCC0    .last_od3

    R4_S_SUB_CO_U32      23, 23, R_IMM(32)
    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .next_k0_pref

    ; Clamp offsets for next (partial tail) iteration
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_S_SUB_CO_U32      31, 23, R_IMM(1)
    R4_V_MOV_B32_E32     15, 31

    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, R_IMM(8), 2

    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 14

    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15
    R4_V_MUL_LO_U32      3, R_VSRC(3), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 14

    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(0), 15
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19

.next_k0_pref:
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80
    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         56                         ; O_d3 (overlaps next K0 load!)
    R4_S_BRANCH          .tile_lp

.last_od3:
    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         56                         ; O_d3 (final iteration)

.loop_done:
    %assign _r 32
    %rep 16
    R4_DS_BPERMUTE_B32   (64 + (_r - 32)), 1, _r
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 32
    %rep 16
    R4_V_ADD_F32_E32     _r, R_VSRC(_r), (64 + (_r - 32))
    %assign _r _r + 1
    %endrep

    %assign _r 48
    %rep 16
    R4_DS_BPERMUTE_B32   (64 + (_r - 48)), 1, _r
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 48
    %rep 16
    R4_V_ADD_F32_E32     _r, R_VSRC(_r), (64 + (_r - 48))
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 1-Pass Fused LDS Split-KV Merge + O-Norm + Sigmoid Gate -> RNE BF16
    ; ========================================================================
.split_store_bar:
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     30, SLOT_STRIDE
    R4_S_MUL_I32         31, 3, 30
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  14, 31, 14

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_o_st

    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    %assign _q 0
    %rep 8
    R4_DS_STORE_B32      14, (32 + _q), 0
    R4_DS_STORE_B32      14, (40 + _q), 64
    R4_DS_STORE_B32      14, (48 + _q), 128
    R4_DS_STORE_B32      14, (56 + _q), 192
    %if _q < 7
    R4_V_ADD_NC_U32_E32  14, 32, 14
    %endif
    %assign _q _q + 1
    %endrep
.skip_o_st:
    R4_S_MOV_B32         S_EXEC_LO, 36

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st
    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_V_MUL_LO_U32      15, R_VSRC(0), 32
    R4_V_ADD_NC_U32_E32  15, 31, 15
    R4_DS_STORE_B32      15, 8, 256
    R4_DS_STORE_B32      15, 9, 260
.skip_ml_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

%if SPLITS == 16
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_AND_B32         34, 3, R_IMM(7)
    R4_S_LSHR_B32        35, 3, R_IMM(3)
    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_S_MUL_I32         30, 34, 32
    R4_S_MOV_B32_LIT     33, (8 * SLOT_STRIDE)
    R4_S_MUL_I32         31, 35, 33
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_S_MOV_B32         37, R_IMM(0)

.m1_lp:
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 39, 19
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_next

    R4_V_READFIRSTLANE_B32 38, 18
    R4_V_MAX_NUM_F32_E32 13, 38, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 38, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 39, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.m1_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(8)
    R4_S_CBRANCH_SCC1    .m1_lp

    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m2_bar
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_DS_STORE_B32      17, 4, 0
    R4_DS_STORE_B32      17, 5, 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_m1_ml
    R4_V_MOV_B32_E32     16, 30
    R4_DS_STORE_B32      16, 6, 256
    R4_DS_STORE_B32      16, 7, 260
.skip_m1_ml:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

.m2_bar:
    R4_S_BARRIER
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC1    .do_stage2
    R4_S_ENDPGM

.do_stage2:
    R4_S_ADD_CO_U32      22, 22, 3
    R4_S_LSHL_B32        31, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 31
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8,  1, 12, 0

    R4_S_MOV_B32_LIT     33, (8 * SLOT_STRIDE)
    R4_S_ADD_CO_U32      30, 30, 33
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 39, 19
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .epilogue

    R4_V_READFIRSTLANE_B32 38, 18
    R4_V_MAX_NUM_F32_E32 13, 38, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 38, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 39, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)
%else
    R4_S_ADD_CO_U32      22, 22, 3
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8,  1, 12, 0

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_S_MUL_I32         30, 3, 32
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_S_MOV_B32         37, R_IMM(0)

.merge_lp:
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 35, 19
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_next

    R4_V_READFIRSTLANE_B32 34, 18
    R4_V_MAX_NUM_F32_E32 13, 34, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 34, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 35, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.merge_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(8)
    R4_S_CBRANCH_SCC1    .merge_lp
%endif

.epilogue:
    R4_S_LOAD_B64        12, 0, 64

    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 29, 12
    R4_V_MOV_B32_E32     12, 29
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12
    R4_V_RSQ_F32_E32     12, R_VSRC(12)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12

    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, 25, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8

    R4_V_MUL_F32_E32     9, 25, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          16, 12, 13
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16
    R4_S_LSHL_B32        16, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 4, 12, 0
    R4_GLOBAL_STORE_B32  1, 5, 12, 4

.pack_bf16:
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 26, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 26, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5

    R4_V_PERM_B32        4, R_VSRC(5), R_VSRC(4), 28

    R4_S_LSHL_B32        16, 22, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
