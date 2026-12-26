; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_moe_gu_e1.asm
; Priority 1 (E1) Ablation Arms for Active v12 MoE GU Kernel
; Derived directly from locked active v12 k_cb_moe_gu_v11_cut1_epi.bin
; (STAGES=2, TILE_K=512, SCALE_MODE=3, FE_OPT=1, CUT1_EPI=1, 2560 WGs x 32).
;
; Compile-time ablation switches (-D...):
;   DEDUP_SC       : 0 (baseline 64 x global_load_b64, dup lanes 0..15/16..31)
;                    1 (16 x packed global_load_b128, lanes 0..15=sub0 / 16..31=sub1,
;                       broadcast via v_perm_b32 + v_mov_b32 + v_permlane16_swap_b32; 96 VGPRs)
;   TDM3           : 0 (baseline max 4 queued TDMs)
;                    1 (staggered Wg/Wu TDM schedule: STRICTLY <= 3 queued TDMs everywhere!)
;   DSWAIT         : 0 (baseline 2 B-bufs, 128 x s_wait_dscnt across K=4096)
;                    1 (4 B-bufs v[18:25,26:33,96:103,104:111], 64 x s_wait_dscnt [-50%], 112 VGPRs)
;   HOIST_PROLOGUE : 0 (baseline prologue & paired carry-adds)
;                    1 (hoist first 3 TDMs + SC[0] before tile_tok_ids wait + s_add_nc_u64;
;                       requires DEDUP_SC=1 and TDM3=1)
;
; Identity invariant:
;   DEDUP_SC=0, TDM3=0, DSWAIT=0, HOIST_PROLOGUE=0 assembles BYTE-FOR-BYTE
;   identically to active v12 k_cb_moe_gu_v11_cut1_epi.bin!
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef DEDUP_SC
%define DEDUP_SC        0
%endif

%ifndef TDM3
%define TDM3            0
%endif

%ifndef DSWAIT
%define DSWAIT          0
%endif

%ifndef HOIST_PROLOGUE
%define HOIST_PROLOGUE  0
%endif

%if HOIST_PROLOGUE != 0
    %if DEDUP_SC == 0 || TDM3 == 0
        %error "HOIST_PROLOGUE=1 requires DEDUP_SC=1 and TDM3=1"
    %endif
%endif

%define TDM_FLAGS           TDM_FLAG_TH_NT
%define WAVES_PER_WG        1
%define N_TILE              32
%define N_TILE_SHIFT        5
%define PERSIST_WGS         2560
%define K_STAGE_W_BYTES     256
%define K_STAGE_SHIFT       9
%define W_LDS_ROW_STRIDE    272
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3) -> 272B (0 bank conflicts)
%define TDM_W_D1_DW0        0x07500000

%define SUBTILES            2
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5

%if DSWAIT != 0
    %define VGPR_COUNT      112         ; B2=v[96:103], B3=v[104:111] (rsrc1=0xe00f0006 -> 36w/CU >> 9w/CU LDS)
%else
    %define VGPR_COUNT      96          ; rsrc1=0xe00f0005 -> 40w/CU >> 9w/CU LDS
%endif

%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)     ; 4352 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE) ; 8704 B
%define W_U_OFF             W_STAGE_BYTES               ; 8704 B
%define STAGE_BYTES         (2 * W_STAGE_BYTES)         ; 17408 B
%define WAVE_LDS_BYTES      (2 * STAGE_BYTES)           ; 34816 B (34 KiB -> 9 WGs/CU = 18 slots!)
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)
%define OPS_PER_STAGE       2
%define OPS_HALF_STAGE      1

; Persistent SGPRs (all < 96, untouched by K-loop)
; s[72:79] = async w_table[slot, 0..7]
; s[80:87] = async w_table[slot, 8..15]
%define S_TOK_LO            88
%define S_TOK_HI            89
%define S_N_ACT             90
%define S_WTAB_OFF          91
%define S_VALID_M           92
%define S_HAS_TOK           93

; ============================================================================
; Verified GFX1250 ISA Macros (all silicon-verified in v11/v12)
; ============================================================================

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_PERMLANE16_SWAP_B32 2 ; vdst (vgpr), vsrc (vgpr)
    dd (0x7E009300 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_MAX_NUM_F32_DPP 4     ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_MOV_B32_DPP 3         ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_LSHL_OR_B32 4         ; vdst, src0 (9-bit), src1 (9-bit), src2 (9-bit)
    dd (0xD6560000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro G1250_V_MAX_U32_E32 3         ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x14 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro G1250_V_SUBREV_NC_U32_E32 3   ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x27 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro G1250_V_ADD_CO_CI_U32_E32 3   ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x20 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro G1250_S_BITCMP0_B32 2         ; ssrc0, ssrc1
    dd (0xBF0C0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_S_ADD_NC_U64 3          ; sdst (even), ssrc0 (even), ssrc1 (even or inline imm)
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; TDM & Prefetch Helper Macros
; ============================================================================

%macro ISSUE_TDM_WG 1 ; stage_idx (0 or 1)
    R4_S_MOV_B32         33, (68 + (%1))            ; D0_Wg[1] = stage_base
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (32 x 256B -> LDS)
%if HOIST_PROLOGUE != 0
    G1250_S_ADD_NC_U64   34, 34, 66                 ; Wg_ptr += s[66:67] (256)
%else
    R4_S_ADD_CO_U32      34, 34, 67
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endif
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx (0 or 1)
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64        ; D0_Wu[1] = stage_base + W_U_OFF
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS      ; Wu (32 x 256B -> LDS)
%if HOIST_PROLOGUE != 0
    G1250_S_ADD_NC_U64   58, 58, 66                 ; Wu_ptr += s[66:67] (256)
%else
    R4_S_ADD_CO_U32      58, 58, 67
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%endif
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 8,  0
    R4_GLOBAL_LOAD_B128  14, 3, 8,  16
    R4_GLOBAL_LOAD_B32   9,  4, 10, 0
%if HOIST_PROLOGUE != 0
    G1250_S_ADD_NC_U64   8,  8,  R_IMM(64)
    G1250_S_ADD_NC_U64   10, 10, R_IMM(4)
%else
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endif
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B32   44, 4, 10, 0
%if HOIST_PROLOGUE != 0
    G1250_S_ADD_NC_U64   8,  8,  R_IMM(64)
    G1250_S_ADD_NC_U64   10, 10, R_IMM(4)
%else
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endif
%endmacro

%if DEDUP_SC != 0
; Packed deduplicated B-scale load: v6 = (tid & 31) * 128
;   Lanes  0..15 load subtile 0 (n_base + 0..15,  kh=0..3 = 16 B)
;   Lanes 16..31 load subtile 1 (n_base + 16..31, kh=0..3 = 16 B)
;   ONLY 2 x global_load_b128 per K=512 stage (= 16 loads total vs 64 dup b64!)
;   Uses 8 VGPRs per bank -> double-buffered in v[80:87] and v[88:95] (0 extra VGPRs!)
%macro PREFETCH_SC_PACKED 1 ; base_vreg (80 or 88)
    R4_GLOBAL_LOAD_B128  ((%1) + 0), 6, 14, 0       ; Wgs[0..31, kh=0..3]
    R4_GLOBAL_LOAD_B128  ((%1) + 4), 6, 18, 0       ; Wus[0..31, kh=0..3]
%if HOIST_PROLOGUE != 0
    G1250_S_ADD_NC_U64   14, 14, R_IMM(16)
    G1250_S_ADD_NC_U64   18, 18, R_IMM(16)
%else
    R4_S_ADD_CO_U32      14, 14, R_IMM(16)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(16)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endif
%endmacro
%else
; Baseline duplicate B-scale load: v6 = lane_row * 128 (lanes 16..31 duplicate lanes 0..15)
%macro PREFETCH_SC_BANK 1 ; base_vreg (80 for kh=0,1 or 88 for kh=2,3)
    R4_GLOBAL_LOAD_B64   ((%1) + 0), 6, 14, 0
    R4_GLOBAL_LOAD_B64   ((%1) + 2), 6, 18, 0
    R4_GLOBAL_LOAD_B64   ((%1) + 4), 6, 14, 2048
    R4_GLOBAL_LOAD_B64   ((%1) + 6), 6, 18, 2048
    R4_S_ADD_CO_U32      14, 14, R_IMM(8)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(8)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endmacro
%endif

; ============================================================================
; Stage Consumption Macros (all 4 combinations of DEDUP_SC x DSWAIT; TDM3 handled cleanly)
; ============================================================================

%if DEDUP_SC == 0 && DSWAIT == 0
; --- Case A: Baseline 2-buf DS + dup b64 scales (also supports TDM3=1!) ---
%macro CONSUME_TDM_STAGE 4 ; stage_idx, wu_wait_cnt, reissue_flag, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    ; --- kh = 0: A bank0 v[10..17]/v9, Scale bank0 (v80,v82,v84,v86) ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1
    PREFETCH_SC_BANK     88

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)

    R4_S_WAIT_LOADCNT    7
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        80, R_VSRC(80), R_VSRC(80), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 80

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        82, R_VSRC(82), R_VSRC(82), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 82

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        84, R_VSRC(84), R_VSRC(84), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 84

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        86, R_VSRC(86), R_VSRC(86), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 86

    ; --- kh = 1: A bank1 v[36..43]/v44, Scale bank0 (v81,v83,v85,v87) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    7
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        81, R_VSRC(81), R_VSRC(81), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 81

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        83, R_VSRC(83), R_VSRC(83), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 83

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        85, R_VSRC(85), R_VSRC(85), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 85

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        87, R_VSRC(87), R_VSRC(87), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 87

    ; --- kh = 2: A bank0 v[10..17]/v9, Scale bank1 (v88,v90,v92,v94) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 144)

    PREFETCH_A_KH1
%if (%4) != 0
    PREFETCH_SC_BANK     80
    R4_S_WAIT_LOADCNT    7
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        88, R_VSRC(88), R_VSRC(88), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 88

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        90, R_VSRC(90), R_VSRC(90), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 90

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        92, R_VSRC(92), R_VSRC(92), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 92

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        94, R_VSRC(94), R_VSRC(94), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 94

    ; --- kh = 3: A bank1 v[36..43]/v44, Scale bank1 (v89,v91,v93,v95) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 208)

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        89, R_VSRC(89), R_VSRC(89), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 89

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        91, R_VSRC(91), R_VSRC(91), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 91

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        93, R_VSRC(93), R_VSRC(93), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 93

    R4_S_WAIT_DSCNT      0
%if TDM3 == 0 && (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        95, R_VSRC(95), R_VSRC(95), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 95
%endmacro

%elif DEDUP_SC != 0 && DSWAIT == 0
; --- Case B: Dedup packed b128 scales (16 loads total, 0 dup lanes, 96 VGPRs) + baseline 2-buf DS ---
%macro CONSUME_TDM_STAGE_DEDUP 6 ; stage_idx, wu_wait_cnt, reissue_flag, sc_cur, sc_nxt, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    ; --- kh = 0: A bank0 v[10..17]/v9, Scale v[sc_cur+0] (Wgs) & v[sc_cur+4] (Wus) ---
    ; Invariant on entry: loadcnt = [SC[cur](2), A_kh0(3)]
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)

    R4_S_WAIT_LOADCNT    3                          ; SC[cur](2) + A_kh0(3) done; A_kh1(3) in flight
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        ((%4) + 0), R_VSRC((%4) + 0), R_VSRC((%4) + 0), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 0)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 0), 34      ; v[sc+0]=[Wgs0|Wgs0], v34=[Wgs1|Wgs1]
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 0)

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 4), R_VSRC((%4) + 4), R_VSRC((%4) + 4), 28
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 4)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 4), 35      ; v[sc+4]=[Wus0|Wus0], v35=[Wus1|Wus1]
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 4)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    ; --- kh = 1: A bank1 v[36..43]/v44, Scale v[sc_cur+1] & v[sc_cur+5] ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        ((%4) + 1), R_VSRC((%4) + 1), R_VSRC((%4) + 1), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 1)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 1), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 1)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 5), R_VSRC((%4) + 5), R_VSRC((%4) + 5), 28
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 5)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 5), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 5)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35

    ; --- kh = 2: A bank0 v[10..17]/v9, Scale v[sc_cur+2] & v[sc_cur+6] ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 144)

    PREFETCH_A_KH1
%if (%6) != 0
    PREFETCH_SC_PACKED   (%5)                       ; SC[nxt](2) into disjoint bank
    R4_S_WAIT_LOADCNT    5                          ; A_kh2(3) done; A_kh3(3)+SC[nxt](2) in flight
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        ((%4) + 2), R_VSRC((%4) + 2), R_VSRC((%4) + 2), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 2)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 2), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 2)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 6), R_VSRC((%4) + 6), R_VSRC((%4) + 6), 28
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 6)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 6), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 6)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    ; --- kh = 3: A bank1 v[36..43]/v44, Scale v[sc_cur+3] & v[sc_cur+7] ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 208)

%if (%6) != 0
    R4_S_WAIT_LOADCNT    2                          ; A_kh3(3) done; SC[nxt](2) stays in flight!
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        ((%4) + 3), R_VSRC((%4) + 3), R_VSRC((%4) + 3), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 3)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 3), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 3)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 7), R_VSRC((%4) + 7), R_VSRC((%4) + 7), 28
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 7)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 7), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 7)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_S_WAIT_DSCNT      0
%if TDM3 == 0 && (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35
%endmacro

%elif DEDUP_SC == 0 && DSWAIT != 0
; --- Case C: 4-buffer batched DS (64 x s_wait_dscnt, -50%) + baseline dup b64 scales ---
;   B0=v[18:25] (Wg_sub0), B2=v[96:103] (Wg_sub1)
;   B1=v[26:33] (Wu_sub0), B3=v[104:111] (Wu_sub1)
%macro CONSUME_TDM_STAGE_DS4 4 ; stage_idx, wu_wait_cnt, reissue_flag, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    ; --- kh = 0: A bank0 v[10..17]/v9, Scale bank0 (v80=Wg0,v82=Wu0,v84=Wg1,v86=Wu1) ---
    ; Issue ALL 4 Wg ds_loads BEFORE waiting for Wu TDM!
    R4_DS_LOAD_B128      18,  7, 0
    R4_DS_LOAD_B128      22,  7, 16
    R4_DS_LOAD_B128      96,  7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 16)

    PREFETCH_A_KH1
    PREFETCH_SC_BANK     88

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26,  7, W_U_OFF
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 16)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    7
    R4_S_WAIT_DSCNT      4                          ; Wg_kh0 (4) done; Wu_kh0 (4) in flight
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        80, R_VSRC(80), R_VSRC(80), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 80
    R4_V_PERM_B32        84, R_VSRC(84), R_VSRC(84), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 96, 64, 9, 84

    R4_DS_LOAD_B128      18,  7, 64
    R4_DS_LOAD_B128      22,  7, 80
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      4                          ; Wu_kh0 (4) done; Wg_kh1 (4) in flight
    R4_V_PERM_B32        82, R_VSRC(82), R_VSRC(82), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 82
    R4_V_PERM_B32        86, R_VSRC(86), R_VSRC(86), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 104, 72, 9, 86

    ; --- kh = 1: A bank1 v[36..43]/v44, Scale bank0 (v81,v83,v85,v87) ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 80)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    7
    R4_S_WAIT_DSCNT      4                          ; Wg_kh1 (4) done; Wu_kh1 (4) in flight
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        81, R_VSRC(81), R_VSRC(81), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 81
    R4_V_PERM_B32        85, R_VSRC(85), R_VSRC(85), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 96, 64, 44, 85

    R4_DS_LOAD_B128      18,  7, 128
    R4_DS_LOAD_B128      22,  7, 144
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      4                          ; Wu_kh1 (4) done; Wg_kh2 (4) in flight
    R4_V_PERM_B32        83, R_VSRC(83), R_VSRC(83), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 83
    R4_V_PERM_B32        87, R_VSRC(87), R_VSRC(87), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 104, 72, 44, 87

    ; --- kh = 2: A bank0 v[10..17]/v9, Scale bank1 (v88,v90,v92,v94) ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 144)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1
%if (%4) != 0
    PREFETCH_SC_BANK     80
    R4_S_WAIT_LOADCNT    7
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      4                          ; Wg_kh2 (4) done; Wu_kh2 (4) in flight
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        88, R_VSRC(88), R_VSRC(88), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 88
    R4_V_PERM_B32        92, R_VSRC(92), R_VSRC(92), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 96, 64, 9, 92

    R4_DS_LOAD_B128      18,  7, 192
    R4_DS_LOAD_B128      22,  7, 208
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      4                          ; Wu_kh2 (4) done; Wg_kh3 (4) in flight
    R4_V_PERM_B32        90, R_VSRC(90), R_VSRC(90), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 90
    R4_V_PERM_B32        94, R_VSRC(94), R_VSRC(94), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 104, 72, 9, 94

    ; --- kh = 3: A bank1 v[36..43]/v44, Scale bank1 (v89,v91,v93,v95) ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 208)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_S_WAIT_DSCNT      4                          ; ALL Wg LDS reads for stage DONE!
%if (%3) != 0
    ISSUE_TDM_WG         %1                         ; Reissue Wg 2 WMMAs earlier!
%endif
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        89, R_VSRC(89), R_VSRC(89), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 89
    R4_V_PERM_B32        93, R_VSRC(93), R_VSRC(93), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 96, 64, 44, 93

    R4_S_WAIT_DSCNT      0                          ; ALL Wu LDS reads for stage DONE!
%if TDM3 == 0 && (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        91, R_VSRC(91), R_VSRC(91), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 91
    R4_V_PERM_B32        95, R_VSRC(95), R_VSRC(95), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 104, 72, 44, 95
%endmacro

%else ; DEDUP_SC != 0 && DSWAIT != 0
; --- Case D: Dedup packed b128 scales (16 loads) + 4-buffer batched DS (64 waits) + TDM3 ---
%macro CONSUME_TDM_STAGE_ALL 6 ; stage_idx, wu_wait_cnt, reissue_flag, sc_cur, sc_nxt, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    ; --- kh = 0: A bank0 v[10..17]/v9, Scale v[sc_cur+0] (Wgs) & v[sc_cur+4] (Wus) ---
    R4_DS_LOAD_B128      18,  7, 0
    R4_DS_LOAD_B128      22,  7, 16
    R4_DS_LOAD_B128      96,  7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 16)

    PREFETCH_A_KH1

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26,  7, W_U_OFF
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 16)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        ((%4) + 0), R_VSRC((%4) + 0), R_VSRC((%4) + 0), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 0)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 0), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 0)
    R4_V_PERM_B32        ((%4) + 4), R_VSRC((%4) + 4), R_VSRC((%4) + 4), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 96, 64, 9, 34

    R4_DS_LOAD_B128      18,  7, 64
    R4_DS_LOAD_B128      22,  7, 80
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      4
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 4)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 4), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 4)
    R4_V_PERM_B32        ((%4) + 1), R_VSRC((%4) + 1), R_VSRC((%4) + 1), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 104, 72, 9, 35

    ; --- kh = 1: A bank1 v[36..43]/v44, Scale v[sc_cur+1] (already permuted!) & v[sc_cur+5] ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 80)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 1)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 1), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 1)
    R4_V_PERM_B32        ((%4) + 5), R_VSRC((%4) + 5), R_VSRC((%4) + 5), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 96, 64, 44, 34

    R4_DS_LOAD_B128      18,  7, 128
    R4_DS_LOAD_B128      22,  7, 144
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      4
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 5)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 5), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 5)
    R4_V_PERM_B32        ((%4) + 2), R_VSRC((%4) + 2), R_VSRC((%4) + 2), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 104, 72, 44, 35

    ; --- kh = 2: A bank0 v[10..17]/v9, Scale v[sc_cur+2] (already permuted!) & v[sc_cur+6] ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 144)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1
%if (%6) != 0
    PREFETCH_SC_PACKED   (%5)
    R4_S_WAIT_LOADCNT    5
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 2)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 2), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 2)
    R4_V_PERM_B32        ((%4) + 6), R_VSRC((%4) + 6), R_VSRC((%4) + 6), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 96, 64, 9, 34

    R4_DS_LOAD_B128      18,  7, 192
    R4_DS_LOAD_B128      22,  7, 208
    R4_DS_LOAD_B128      96,  7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      100, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      4
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 6)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 6), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 6)
    R4_V_PERM_B32        ((%4) + 3), R_VSRC((%4) + 3), R_VSRC((%4) + 3), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 104, 72, 9, 35

    ; --- kh = 3: A bank1 v[36..43]/v44, Scale v[sc_cur+3] (already permuted!) & v[sc_cur+7] ---
    R4_DS_LOAD_B128      26,  7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30,  7, (W_U_OFF + 208)
    R4_DS_LOAD_B128      104, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      108, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)

%if (%6) != 0
    R4_S_WAIT_LOADCNT    2
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_S_WAIT_DSCNT      4
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_MOV_B32_E32     34, R_VSRC((%4) + 3)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 3), 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 3)
    R4_V_PERM_B32        ((%4) + 7), R_VSRC((%4) + 7), R_VSRC((%4) + 7), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 96, 64, 44, 34

    R4_S_WAIT_DSCNT      0
%if TDM3 == 0 && (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_MOV_B32_E32     35, R_VSRC((%4) + 7)
    G1250_V_PERMLANE16_SWAP_B32 ((%4) + 7), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 7)
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 104, 72, 44, 35
%endmacro
%endif

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 112, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    R4_S_LOAD_B64        32, 0, 96
    R4_S_LOAD_B64        S_TOK_LO, 0, 104
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_OR_B32          S_HAS_TOK, S_TOK_LO, S_TOK_HI
    R4_S_LOAD_B32        S_N_ACT, 32, 0
    R4_S_BRANCH          .persist_iter

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:
    R4_S_MOV_B32_LIT     29, 4096
    R4_S_CMP_EQ_U32      24, 29
    R4_S_CBRANCH_SCC1    .fixed_shape
.invalid_shape:
    R4_S_WAIT_KMCNT      0
    R4_S_ENDPGM
.fixed_shape:

    R4_S_LSHR_B32        29, 2, R_IMM(7)            ; s29 = slot (0..S_N_ACT-1)
    R4_S_MOV_B32_LIT     30, 127
    R4_S_AND_B32         30, 2, 30                  ; s30 = n_tile (0..127)

%if HOIST_PROLOGUE != 0
    R4_S_LSHL_B32        66, 29, R_IMM(2)
    R4_S_MOV_B32         67, R_IMM(0)               ; s67 = 0 across prologue u64 adds
    G1250_S_ADD_NC_U64   20, 20, 66
%else
    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
%endif
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = e_local
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      29, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    R4_S_LSHR_B32        S_VALID_M, 31, R_IMM(8)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 22
.valid_m_ok:
    R4_S_MOV_B32_LIT     28, 0xFF
    R4_S_AND_B32         31, 31, 28

    R4_S_MOV_B32         S_WTAB_OFF, 27
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      32, 22, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 29
    R4_S_ADD_CO_U32      32, 32, 27
%if HOIST_PROLOGUE != 0
    R4_S_MOV_B32         33, R_IMM(0)
    G1250_S_ADD_NC_U64   20, 20, 32
%else
    R4_S_ADD_CO_U32      20, 20, 32
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
%endif
    R4_S_LOAD_B256       72, 20, 0
    R4_S_CMP_GE_U32      22, R_IMM(9)
    R4_S_CBRANCH_SCC0    .wtab_async_done
    R4_S_LOAD_B256       80, 20, 32
.wtab_async_done:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 3                    ; s28 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    R4_S_LSHL_B32        27, 30, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        32, 28, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 32                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

%if HOIST_PROLOGUE != 0
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         66, 22, 64
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   4, 4, 66
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    G1250_S_ADD_NC_U64   4, 4, 66

    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   6, 6, 66
    R4_S_LSHR_B32        66, 27, R_IMM(5)
    G1250_S_ADD_NC_U64   6, 6, 66

    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .a_indirect_ptr
    R4_S_LSHR_B32        66, 24, R_IMM(1)
    R4_S_MUL_I32         66, 22, 66
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   8,  8,  66
    R4_S_LSHR_B32        66, 24, R_IMM(5)
    R4_S_MUL_I32         66, 22, 66
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   10, 10, 66
    R4_S_BRANCH          .a_ptr_done
.a_indirect_ptr:
    R4_S_MUL_I32         66, 29, 22
    R4_S_LSHL_B32        66, 66, R_IMM(2)
    G1250_S_ADD_NC_U64   94, S_TOK_LO, 66
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   9, 9, 94, 0
.a_ptr_done:

    R4_S_LSHR_B32        30, 24, R_IMM(1)
    R4_S_LSHR_B32        29, 24, R_IMM(5)

    R4_S_MUL_I32         66, 31, 25
    G1250_S_ADD_NC_U64   12, 12, 66
    G1250_S_ADD_NC_U64   16, 16, 66
    R4_S_MUL_I32         66, 27, 30
    G1250_S_ADD_NC_U64   12, 12, 66
    G1250_S_ADD_NC_U64   16, 16, 66

    R4_S_MUL_I32         66, 31, 26
    G1250_S_ADD_NC_U64   14, 14, 66
    G1250_S_ADD_NC_U64   18, 18, 66
    R4_S_MUL_I32         66, 27, 29
    G1250_S_ADD_NC_U64   14, 14, 66
    G1250_S_ADD_NC_U64   18, 18, 66
%else
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         65, 22, 64
    R4_S_MUL_I32         65, 65, 29
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 65
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 66
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_LSHR_B32        67, 27, R_IMM(5)
    R4_S_ADD_CO_U32      6, 6, 66
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 67
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .a_indirect_ptr
    R4_S_LSHR_B32        66, 24, R_IMM(1)
    R4_S_MUL_I32         66, 22, 66
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      8,  8,  66
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHR_B32        66, 24, R_IMM(5)
    R4_S_MUL_I32         66, 22, 66
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      10, 10, 66
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_BRANCH          .a_ptr_done
.a_indirect_ptr:
    R4_S_MUL_I32         66, 29, 22
    R4_S_LSHL_B32        66, 66, R_IMM(2)
    R4_S_ADD_CO_U32      94, S_TOK_LO, 66
    R4_S_ADD_CO_CI_U32   95, S_TOK_HI, R_IMM(0)
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   9, 9, 94, 0
.a_ptr_done:

    R4_S_LSHR_B32        30, 24, R_IMM(1)
    R4_S_LSHR_B32        29, 24, R_IMM(5)

    R4_S_MUL_I32         66, 31, 25
    R4_S_MUL_I32         67, 27, 30
    R4_S_ADD_CO_U32      12, 12, 66
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 67
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 66
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_MUL_I32         66, 31, 26
    R4_S_MUL_I32         67, 27, 29
    R4_S_ADD_CO_U32      14, 14, 66
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 67
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 66
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 67
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endif

    R4_S_MOV_B32         25, 64
    R4_S_MOV_B32         26, 65

    ; Per-Wave LDS Stage Base Addresses: s[68:69]
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 28, 67
    R4_S_MOV_B32_LIT     67, STAGE_BYTES
    R4_S_ADD_CO_U32      69, 68, 67

    ; Build GFX1250 2D TDM Descriptors
    R4_S_MOV_B32_LIT     66, 0x01FFFFFF
    R4_S_MOV_B32_LIT     67, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 68
    R4_S_MOV_B32         34, 12
    R4_S_AND_B32         35, 13, 66
    R4_S_OR_B32          35, 35, 67

    R4_S_MOV_B32         56, R_IMM(1)
    R4_S_MOV_B32         57, 68
    R4_S_MOV_B32         58, 16
    R4_S_AND_B32         59, 17, 66
    R4_S_OR_B32          59, 59, 67

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

%if HOIST_PROLOGUE != 0
    ; Hoist first 3 TDMs (Wg0, Wu0, Wg1 -> exact cap=3!) + SC[0] (2 b128) BEFORE tile_tok_ids wait!
    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     66, K_STAGE_W_BYTES
    R4_S_MOV_B32         67, R_IMM(0)               ; s[66:67] = 256 (u64)
    ISSUE_TDM_WG         0                          ; depth 1
    ISSUE_TDM_WU         0                          ; depth 2
    ISSUE_TDM_WG         1                          ; depth 3 (MAX 3!)
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; v6 = tid & 31 (0..31)
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 6             ; v6 = (tid & 31) * 128
    PREFETCH_SC_PACKED   80                         ; loadcnt += 2 (SC[0])

    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_tok_id
    R4_S_SUB_CO_U32      65, 22, R_IMM(1)           ; preserve s66=256, s67=0!
    R4_V_MOV_B32_E32     9, 65
    R4_V_CMP_LT_U32_E32  65, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_S_BRANCH          .tok_id_ok
.load_tok_id:
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32_LIT     65, 0x7FFFFFFF             ; preserve s66=256, s67=0!
    R4_S_WAIT_LOADCNT    2                          ; wait ONLY for tile_tok_ids; SC[0](2) stays in flight!
    R4_V_CMP_LT_U32_E32  65, 9
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10
.tok_id_ok:

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29

    R4_S_MOV_B32_LIT     65, W_LDS_ROW_STRIDE       ; preserve s66=256, s67=0!
    R4_V_MUL_LO_U32      5, R_VSRC(1), 65
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     28, 0x03010200
    R4_S_LSHR_B32        27, 24, R_IMM(K_STAGE_SHIFT)
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
%else
    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_tok_id
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)
    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_S_BRANCH          .tok_id_ok
.load_tok_id:
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32_LIT     67, 0x7FFFFFFF
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_U32_E32  67, 9
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10
.tok_id_ok:

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29

    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67
%if DEDUP_SC != 0
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; v6 = tid & 31 (0..31)
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 6             ; v6 = (tid & 31) * 128
%else
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 1             ; v6 = lane_row * 128
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     67, K_STAGE_W_BYTES
    R4_S_MOV_B32_LIT     28, 0x03010200

    R4_S_LSHR_B32        27, 24, R_IMM(K_STAGE_SHIFT)
%if TDM3 != 0
    ISSUE_TDM_WG         0                          ; depth 1
    ISSUE_TDM_WU         0                          ; depth 2
    ISSUE_TDM_WG         1                          ; depth 3 (MAX 3!)
%else
    ISSUE_TDM_STAGE      0                          ; depth 2
    ISSUE_TDM_STAGE      1                          ; depth 4 (baseline)
%endif
%if DEDUP_SC != 0
    PREFETCH_SC_PACKED   80
%else
    PREFETCH_SC_BANK     80
%endif
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
%endif ; HOIST_PROLOGUE

; ============================================================================
; Main K-Loop (K=4096 -> 8 stages of TILE_K=512 = 2 prefill + 3*2 main + 2 tail)
; ============================================================================
.k_lp2:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    ; --- Stage 0 ---
    PREFETCH_A_KH0
%if TDM3 != 0
    G1250_S_WAIT_TENSORCNT 2                        ; Wg0 done -> Q=[Wu0, Wg1] (depth 2)
    ISSUE_TDM_WU         1                          ; Wu1      -> Q=[Wu0, Wg1, Wu1] (depth 3!)
    %assign _WU_WAIT     2
%else
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    %assign _WU_WAIT     OPS_PER_STAGE
%endif
%if DEDUP_SC == 0 && DSWAIT == 0
    CONSUME_TDM_STAGE       0, _WU_WAIT, 1, 1
%elif DEDUP_SC != 0 && DSWAIT == 0
    CONSUME_TDM_STAGE_DEDUP 0, _WU_WAIT, 1, 80, 88, 1
%elif DEDUP_SC == 0 && DSWAIT != 0
    CONSUME_TDM_STAGE_DS4   0, _WU_WAIT, 1, 1
%else
    CONSUME_TDM_STAGE_ALL   0, _WU_WAIT, 1, 80, 88, 1
%endif

    ; --- Stage 1 ---
    PREFETCH_A_KH0
%if TDM3 != 0
    G1250_S_WAIT_TENSORCNT 2                        ; Wg1 done -> Q=[Wu1, Wg0_nxt] (depth 2)
    ISSUE_TDM_WU         0                          ; Wu0_nxt  -> Q=[Wu1, Wg0_nxt, Wu0_nxt] (depth 3!)
    %assign _WU_WAIT     2
%else
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    %assign _WU_WAIT     OPS_PER_STAGE
%endif
%if DEDUP_SC == 0 && DSWAIT == 0
    CONSUME_TDM_STAGE       1, _WU_WAIT, 1, 1
%elif DEDUP_SC != 0 && DSWAIT == 0
    CONSUME_TDM_STAGE_DEDUP 1, _WU_WAIT, 1, 88, 80, 1
%elif DEDUP_SC == 0 && DSWAIT != 0
    CONSUME_TDM_STAGE_DS4   1, _WU_WAIT, 1, 1
%else
    CONSUME_TDM_STAGE_ALL   1, _WU_WAIT, 1, 88, 80, 1
%endif

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
.k_tail2_0:
    ; --- Tail Stage 0 (tile 6) ---
    PREFETCH_A_KH0
%if TDM3 != 0
    G1250_S_WAIT_TENSORCNT 2                        ; Wg0_t6 done -> Q=[Wu0_t6, Wg1_t7] (depth 2)
    ISSUE_TDM_WU         1                          ; Wu1_t7      -> Q=[Wu0_t6, Wg1_t7, Wu1_t7] (depth 3!)
    %assign _WU_WAIT     2
%else
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    %assign _WU_WAIT     OPS_PER_STAGE
%endif
%if DEDUP_SC == 0 && DSWAIT == 0
    CONSUME_TDM_STAGE       0, _WU_WAIT, 0, 1
%elif DEDUP_SC != 0 && DSWAIT == 0
    CONSUME_TDM_STAGE_DEDUP 0, _WU_WAIT, 0, 80, 88, 1
%elif DEDUP_SC == 0 && DSWAIT != 0
    CONSUME_TDM_STAGE_DS4   0, _WU_WAIT, 0, 1
%else
    CONSUME_TDM_STAGE_ALL   0, _WU_WAIT, 0, 80, 88, 1
%endif

    ; --- Tail Stage 1 (tile 7, final) ---
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE           ; Wg1_t7 done -> Q=[Wu1_t7] (depth 1)
%if DEDUP_SC == 0 && DSWAIT == 0
    CONSUME_TDM_STAGE       1, 0, 0, 0
%elif DEDUP_SC != 0 && DSWAIT == 0
    CONSUME_TDM_STAGE_DEDUP 1, 0, 0, 88, 80, 0
%elif DEDUP_SC == 0 && DSWAIT != 0
    CONSUME_TDM_STAGE_DS4   1, 0, 0, 0
%else
    CONSUME_TDM_STAGE_ALL   1, 0, 0, 88, 80, 0
%endif

; ============================================================================
; Epilogue: Active v12 Zero-LDS CUT1_EPI=1 (verbatim, 100% bit-exact)
; ============================================================================
.k_done:
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B             ; -1 / ln(2)
    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF             ; FP32 abs mask
    R4_S_MOV_B32_LIT     30, 254                    ; E8M0 reciprocal exp base
    R4_S_MOV_B32_LIT     47, 0x01010101             ; EXEC mask for FP4 dword stores (lanes 0,8,16,24)
    R4_S_MOV_B32_LIT     50, 0x3E800000             ; 0.25f
    R4_S_MOV_B32_LIT     51, 0x3F400000             ; 0.75f
    R4_S_MOV_B32_LIT     52, 0xC11FFFFF             ; -0x3EE00001 (78a304d biased FP4 bin bias)
    R4_V_AND_B32_E32     18, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 18
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18
    R4_S_MOV_B32         31, R_IMM(0)

    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(1)
    R4_S_CBRANCH_SCC0    .swiglu_full
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .swiglu_full

    R4_V_MUL_F32_E32     7, 28, 48
    R4_V_MUL_F32_E32     8, 28, 64
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     7, R_VSRC(48), 7
    R4_V_MUL_F32_E32     8, R_VSRC(64), 8
    R4_V_MUL_F32_E32     3, R_VSRC(7), 56
    R4_V_MUL_F32_E32     64, R_VSRC(8), 72
    G1250_V_PERMLANE16_SWAP_B32 3, 64
    R4_S_BRANCH          .ep_quant_v3

.swiglu_full:
    %assign _i 0
    %rep 8
    R4_S_CMP_LT_U32      R_IMM(_i), S_VALID_M
    R4_S_CBRANCH_SCC0    .swiglu_done
    R4_V_MUL_F32_E32     7, 28, (48 + _i)
    R4_V_MUL_F32_E32     8, 28, (64 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     7, R_VSRC(48 + _i), 7
    R4_V_MUL_F32_E32     8, R_VSRC(64 + _i), 8
    R4_V_MUL_F32_E32     (48 + _i), R_VSRC(7), (56 + _i)
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(8), (72 + _i)
    G1250_V_PERMLANE16_SWAP_B32 (48 + _i), (64 + _i)
    %assign _i _i + 1
    %endrep
.swiglu_done:

    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .build_act_mask
    R4_S_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.build_act_mask:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     20, 0xFFFFFF00
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (72 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      22, R_IMM(9)
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         20, 20, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (72 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:
    R4_S_CMP_LT_U32      31, S_VALID_M
    R4_S_CBRANCH_SCC0    .done

.ep_row_lp:
    G1250_S_BITCMP0_B32  20, 31
    R4_S_CBRANCH_SCC1    .ep_next_row

    R4_S_CMP_LT_U32      31, R_IMM(8)
    R4_S_CBRANCH_SCC0    .ep_r8_15
    R4_S_CMP_LT_U32      31, R_IMM(4)
    R4_S_CBRANCH_SCC0    .ep_r4_7
    R4_S_CMP_LT_U32      31, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ep_r2_3
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_r1
    R4_V_MOV_B32_E32     3, R_VSRC(48)
    R4_S_BRANCH          .ep_quant_v3
.ep_r1:
    R4_V_MOV_B32_E32     3, R_VSRC(49)
    R4_S_BRANCH          .ep_quant_v3
.ep_r2_3:
    R4_S_CMP_EQ_U32      31, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ep_r3
    R4_V_MOV_B32_E32     3, R_VSRC(50)
    R4_S_BRANCH          .ep_quant_v3
.ep_r3:
    R4_V_MOV_B32_E32     3, R_VSRC(51)
    R4_S_BRANCH          .ep_quant_v3
.ep_r4_7:
    R4_S_CMP_LT_U32      31, R_IMM(6)
    R4_S_CBRANCH_SCC0    .ep_r6_7
    R4_S_CMP_EQ_U32      31, R_IMM(4)
    R4_S_CBRANCH_SCC0    .ep_r5
    R4_V_MOV_B32_E32     3, R_VSRC(52)
    R4_S_BRANCH          .ep_quant_v3
.ep_r5:
    R4_V_MOV_B32_E32     3, R_VSRC(53)
    R4_S_BRANCH          .ep_quant_v3
.ep_r6_7:
    R4_S_CMP_EQ_U32      31, R_IMM(6)
    R4_S_CBRANCH_SCC0    .ep_r7
    R4_V_MOV_B32_E32     3, R_VSRC(54)
    R4_S_BRANCH          .ep_quant_v3
.ep_r7:
    R4_V_MOV_B32_E32     3, R_VSRC(55)
    R4_S_BRANCH          .ep_quant_v3
.ep_r8_15:
    R4_S_CMP_LT_U32      31, R_IMM(12)
    R4_S_CBRANCH_SCC0    .ep_r12_15
    R4_S_CMP_LT_U32      31, R_IMM(10)
    R4_S_CBRANCH_SCC0    .ep_r10_11
    R4_S_CMP_EQ_U32      31, R_IMM(8)
    R4_S_CBRANCH_SCC0    .ep_r9
    R4_V_MOV_B32_E32     3, R_VSRC(64)
    R4_S_BRANCH          .ep_quant_v3
.ep_r9:
    R4_V_MOV_B32_E32     3, R_VSRC(65)
    R4_S_BRANCH          .ep_quant_v3
.ep_r10_11:
    R4_S_CMP_EQ_U32      31, R_IMM(10)
    R4_S_CBRANCH_SCC0    .ep_r11
    R4_V_MOV_B32_E32     3, R_VSRC(66)
    R4_S_BRANCH          .ep_quant_v3
.ep_r11:
    R4_V_MOV_B32_E32     3, R_VSRC(67)
    R4_S_BRANCH          .ep_quant_v3
.ep_r12_15:
    R4_S_CMP_LT_U32      31, R_IMM(14)
    R4_S_CBRANCH_SCC0    .ep_r14_15
    R4_S_CMP_EQ_U32      31, R_IMM(12)
    R4_S_CBRANCH_SCC0    .ep_r13
    R4_V_MOV_B32_E32     3, R_VSRC(68)
    R4_S_BRANCH          .ep_quant_v3
.ep_r13:
    R4_V_MOV_B32_E32     3, R_VSRC(69)
    R4_S_BRANCH          .ep_quant_v3
.ep_r14_15:
    R4_S_CMP_EQ_U32      31, R_IMM(14)
    R4_S_CBRANCH_SCC0    .ep_r15
    R4_V_MOV_B32_E32     3, R_VSRC(70)
    R4_S_BRANCH          .ep_quant_v3
.ep_r15:
    R4_V_MOV_B32_E32     3, R_VSRC(71)

.ep_quant_v3:
    R4_V_AND_B32_E32     4, 29, 3
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x004E
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x0164
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x0168
    R4_V_MOV_B32_E32     8, R_VSRC(4)
    G1250_V_PERMLANE16_SWAP_B32 8, 4
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    G1250_V_MAX_U32_E32  10, R_IMM(3), 10
    G1250_V_SUBREV_NC_U32_E32 10, R_IMM(2), 10
    R4_V_SUB_NC_U32_E32  11, 30, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    ; Biased-integer FP4 bin selection (78a304d, 100% bit-exact):
    R4_V_LSHRREV_B32_E32 7, R_IMM(28), 3
    R4_V_AND_B32_E32     4, 29, 3
    R4_V_ADD_NC_U32_E32  6, 52, 4
    R4_V_LSHRREV_B32_E32 6, R_IMM(22), 6
    dd (0xD6210000 | 6)                             ; v_med3_u32 v6, 2, 7, v6
    dd ((R_VSRC(6) << 18) | (R_IMM(7) << 9) | R_IMM(2))
    R4_V_CMP_LT_F32_E32  51, 4
    R4_V_CNDMASK_B32_E32 6, R_IMM(1), 6
    R4_V_CMP_LT_F32_E32  50, 4
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 6
    dd (0xD6570000 | 6)                             ; v_and_or_b32 v6, v7, 8, v6
    dd ((R_VSRC(6) << 18) | (R_IMM(8) << 9) | R_VSRC(7))

    G1250_V_MOV_B32_DPP  8, 6, 0x00B1
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(4), R_VSRC(6)
    G1250_V_MOV_B32_DPP  8, 6, 0x004E
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(8), R_VSRC(6)
    G1250_V_MOV_B32_DPP  8, 6, 0x0164
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(16), R_VSRC(6)

    R4_S_MUL_I32         67, 31, 25
    R4_V_ADD_NC_U32_E32  7, 67, 18
    R4_S_MOV_B32         S_EXEC_LO, 47
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
    R4_S_MUL_I32         67, 31, 26
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     8, 67
    G1250_GLOBAL_STORE_B8 8, 10, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)

.ep_next_row:
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, S_VALID_M
    R4_S_CBRANCH_SCC1    .ep_row_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(7)
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
