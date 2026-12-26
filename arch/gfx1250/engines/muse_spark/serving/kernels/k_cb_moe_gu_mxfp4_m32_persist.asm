; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_gu_mxfp4_m32_persist.asm
; M_TILE=32 Persistent Active-Only High-BW Grouped MoE MXFP4
; Gate+Up+SwiGLU + In-Epilogue OCP MXFP4 Quant Kernel
; (2x MXFP4 weight reuse per tile -> ~34% less HBM4 weight traffic at c=32/64!)
; Target: gfx1250, Wave32, 2 waves/WG, N_TILE=64, SCALE_MODE=2, STAGES=2
; ZERO Barriers, 100% identical 112B kernarg ABI to k_cb_moe_gu_mxfp4_persist.asm!
; Launch: block_x = 64, grid_x = 576 * 64, lds_bytes = 53248, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define TDM_FLAGS           TDM_FLAG_DEFAULT
%define TDM_SCALE_FLAGS     TDM_FLAG_DEFAULT
%define WAVES_PER_WG        2
%define STAGES              2
%ifdef MS_SPX_TP4
%define PERSIST_WGS         1536
%else
%define PERSIST_WGS         576
%endif

%define N_TILE              64
%define N_TILE_SHIFT        6
%define SUBTILES            2               ; 32 cols/wave = 1 exact MXFP4 g=32 block
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5
%define VGPR_COUNT          128

%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define W_U_OFF             W_STAGE_BYTES                       ; 4608 B

%define STAGE_BYTES         (2 * W_STAGE_BYTES)                 ; 9216 B
%define WS_PRELOAD_OFF      (STAGES * STAGE_BYTES)              ; 18432 B
%define WS_PRE_SUB_BYTES    (16 * 128)                          ; 2048 B
%define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)               ; 4096 B
%define WAVE_LDS_BYTES      (WS_PRELOAD_OFF + 2 * WS_PRE_MAT_BYTES) ; 26624 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 53248 B
%define OPS_PER_STAGE       2
%define OPS_HALF_STAGE      1

%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

%define S_N_ACT             90
%define S_WTAB_OFF          91

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro ISSUE_TDM_WG 1 ; stage_idx
    R4_S_MOV_B32         33, (68 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 67
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      58, 58, 67
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

; Fast M0-only prefetch (when valid_rows <= 16: only 3 global loads, 2x less A traffic!)
%macro PREFETCH_A_KH0_M0 0
    R4_GLOBAL_LOAD_B128  10, 3,  8,  0
    R4_GLOBAL_LOAD_B128  14, 3,  8,  16
    R4_GLOBAL_LOAD_B32   9,  4,  10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE_M0 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    R4_GLOBAL_LOAD_B128  48, 3,  8,  0
    R4_GLOBAL_LOAD_B128  52, 3,  8,  16
    R4_GLOBAL_LOAD_B32   46, 4,  10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_MAT_BYTES

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9,  35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 10, 18, 80, 9,  34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 10, 26, 88, 9,  35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 48, 26, 72, 46, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 48, 18, 80, 46, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 48, 26, 88, 46, 35
%endmacro

; Prefetch M0 (v[10..17], v9) and M1 (v[36..43], v44) for kh=0 (6 global loads)
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3,  8,  0
    R4_GLOBAL_LOAD_B128  14, 3,  8,  16
    R4_GLOBAL_LOAD_B32   9,  4,  10, 0
    R4_GLOBAL_LOAD_B128  36, 6,  8,  0
    R4_GLOBAL_LOAD_B128  40, 6,  8,  16
    R4_GLOBAL_LOAD_B32   44, 45, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

; Consume 1 TDM stage (256 K-elements = kh=0 + kh=1) across BOTH M0 and M1!
; Accumulators:
; M0: g0=v[64..71], u0=v[72..79], g1=v[80..87], u1=v[88..95]
; M1: g0=v[96..103], u0=v[104..111], g1=v[112..119], u1=v[120..127]
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base

    ; Load Wg0(kh=0) from LDS
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Prefetch kh=1 A_m0 (v[48..55], v46) & A_m1 (v[56..63], v47) (6 global loads)
    R4_GLOBAL_LOAD_B128  48, 3,  8,  0
    R4_GLOBAL_LOAD_B128  52, 3,  8,  16
    R4_GLOBAL_LOAD_B32   46, 4,  10, 0
    R4_GLOBAL_LOAD_B128  56, 6,  8,  0
    R4_GLOBAL_LOAD_B128  60, 6,  8,  16
    R4_GLOBAL_LOAD_B32   47, 45, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_MAT_BYTES

    R4_S_WAIT_LOADCNT    6
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 96, 36, 18, 96, 44, 34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72,  10, 26, 72,  9,  35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 104, 36, 26, 104, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80,  10, 18, 80,  9,  34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 112, 36, 18, 112, 44, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88,  10, 26, 88,  9,  35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 120, 36, 26, 120, 44, 35

    ; --- Second half: kh = 1 (A_m0 in v[48..55], v46; A_m1 in v[56..63], v47) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 28
    R4_V_PERM_B32        47, R_VSRC(47), R_VSRC(47), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 96, 56, 18, 96, 47, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72,  48, 26, 72,  46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 104, 56, 26, 104, 47, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80,  48, 18, 80,  46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 112, 56, 18, 112, 47, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88,  48, 26, 88,  46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 120, 56, 26, 120, 47, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 112, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    R4_S_LOAD_B64        28, 0, 96
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        S_N_ACT, 28, 0
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:

    ; O(1) decompose for N=4096, N_TILE=64 -> n_tiles_N=64
    R4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         30, 2, R_IMM(63)           ; s30 = n_tile (0..63)

    R4_S_CMP_LT_U32      29, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = e_local
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack valid_rows (bits [15:8]) -> S_WTAB_OFF (s91) and e_local (bits [7:0]) -> s31
    R4_S_LSHR_B32        S_WTAB_OFF, 31, R_IMM(8)
    R4_S_MOV_B32_LIT     28, 0xFF
    R4_S_AND_B32         31, 31, 28
    R4_S_AND_B32         S_WTAB_OFF, S_WTAB_OFF, 28
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vr_ok
    R4_S_MOV_B32         S_WTAB_OFF, 22
.vr_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 3                    ; s28 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)

    R4_S_LSHL_B32        27, 30, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        32, 28, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 32                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; Advance out_fp4 += slot * M * (N/2) + n_base / 2
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         65, 22, 64
    R4_S_MUL_I32         65, 65, 29
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 65
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 66
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance out_scale += slot * M * (N/32) + n_base / 32
    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_LSHR_B32        67, 27, R_IMM(5)
    R4_S_ADD_CO_U32      6, 6, 66
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 67
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance A_base & As_base += slot * M * (K/2 | K/32)
    R4_S_LSHR_B32        65, 24, R_IMM(1)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      8,  8,  66
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHR_B32        65, 24, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      10, 10, 66
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Row strides for K: s30 = K/2, s29 = K/32
    R4_S_LSHR_B32        30, 24, R_IMM(1)
    R4_S_LSHR_B32        29, 24, R_IMM(5)

    ; Advance Wg_ptr & Wu_ptr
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

    ; Advance Wgs_ptr & Wus_ptr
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

    R4_S_MOV_B32         25, 64                     ; s25 = N/2
    R4_S_MOV_B32         26, 65                     ; s26 = N/32

    ; Per-Wave LDS Stage Base Addresses: s68, s69, s70
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 28, 67                 ; s68 = stage_base[0]
    R4_S_MOV_B32_LIT     67, STAGE_BYTES
    R4_S_ADD_CO_U32      69, 68, 67                 ; s69 = stage_base[1]
    R4_S_ADD_CO_U32      70, 69, 67                 ; s70 = stage_base[2]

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

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 68
    R4_S_MOV_B32         38, 14
    R4_S_AND_B32         39, 15, 66
    R4_S_OR_B32          39, 39, 67

    R4_S_MOV_B32         60, R_IMM(1)
    R4_S_MOV_B32         61, 68
    R4_S_MOV_B32         62, 18
    R4_S_AND_B32         63, 19, 66
    R4_S_OR_B32          63, 63, 67

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_LSHL_B32        49, 29, R_IMM(16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 29
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Upfront Wgs + Wus preload
    R4_S_MOV_B32_LIT     65, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 68, 65
    R4_S_MOV_B32_LIT     64, WS_PRE_MAT_BYTES
    R4_S_ADD_CO_U32      61, 37, 64
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_SCALE_FLAGS

    ; Per-lane A_m0/As0 (v3, v4) and A_m1/As1 (v6, v45) gmem offsets
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)           ; s67 = M - 1
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2            ; v10 = lane_half * 32

    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10           ; v3 = A0_off
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29           ; v4 = As0_off

    R4_V_ADD_NC_U32_E32  6, R_IMM(16), 1            ; lane_row + 16
    R4_V_MOV_B32_E32     45, 67
    R4_V_CMP_LT_U32_E32  67, 6
    R4_V_CNDMASK_B32_E32 45, R_VSRC(6), 45
    R4_V_MUL_LO_U32      6, R_VSRC(45), 30
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 10           ; v6 = A1_off
    R4_V_MUL_LO_U32      45, R_VSRC(45), 29         ; v45 = As1_off

    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     67, 128
    R4_S_MOV_B32_LIT     28, 0x03010200

    ; ========================================================================
    ; 2-Stage TDM Async DMA K-Loop (K = 4096 -> 16 stages of 256)
    ; Branch to fast M0-only K-loop when valid_rows <= 16!
    ; ========================================================================
    R4_S_LSHR_B32        27, 24, R_IMM(8)
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)

    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(17)
    R4_S_CBRANCH_SCC1    .k_m32_start

    ; --- Fast M0-only path (valid_rows <= 16: zero A1 loads, 2x fewer WMMAs!) ---
    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp2_m0:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_m0

    PREFETCH_A_KH0_M0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 0, OPS_PER_STAGE, 1

    PREFETCH_A_KH0_M0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 1, OPS_PER_STAGE, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2_m0

.k_tail2_m0:
    PREFETCH_A_KH0_M0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 0, OPS_PER_STAGE, 0
    PREFETCH_A_KH0_M0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE_M0 1, 0, 0
    R4_S_BRANCH          .k_done

.k_m32_start:
    ; Zero 64 F32 accumulators v[64..127] while Stages 0 & 1 TDM are in flight
    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp2:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, OPS_PER_STAGE, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, OPS_PER_STAGE, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    1, 0, 0

.k_done:
    ; ========================================================================
    ; In-Register SwiGLU for M0 (always) & M1 (only if valid_rows > 16!)
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B
    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 28, (64 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(7), (72 + _i)

    R4_V_MUL_F32_E32     7, 28, (80 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(80 + _i), 7
    R4_V_MUL_F32_E32     (80 + _i), R_VSRC(7), (88 + _i)
    %assign _i _i + 1
    %endrep

    R4_V_LSHLREV_B32_E32 16, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 68, 16

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (64 + _r),  (_r * 128)
    R4_DS_STORE_B32      16, (80 + _r),  (_r * 128 + 64)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(17)
    R4_S_CBRANCH_SCC0    .m1_ep_skip

    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 28, (96 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(96 + _i), 7
    R4_V_MUL_F32_E32     (96 + _i), R_VSRC(7), (104 + _i)

    R4_V_MUL_F32_E32     7, 28, (112 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(112 + _i), 7
    R4_V_MUL_F32_E32     (112 + _i), R_VSRC(7), (120 + _i)
    %assign _i _i + 1
    %endrep

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (96 + _r),  (2048 + _r * 128)
    R4_DS_STORE_B32      16, (112 + _r), (2048 + _r * 128 + 64)
    %assign _r _r + 1
    %endrep

.m1_ep_skip:
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     17, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 17
    R4_V_ADD_NC_U32_E32  19, 68, 19
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18

    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     30, 254
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_MOV_B32_LIT     64, 128

.ep_row_lp:
    R4_S_CMP_LT_U32      31, S_WTAB_OFF
    R4_S_CBRANCH_SCC0    .done

    R4_DS_LOAD_B32       3, 19, 0
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     4, 29, 3

    %assign _xor 1
    %rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_xor), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8
    %assign _xor (_xor * 2)
    %endrep

    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7

    R4_V_SUB_NC_U32_E32  11, 30, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5
    R4_V_AND_B32_E32     4, 29, 3

    ; Biased-integer FP4 bin selection (78a304d, 100% bit-exact):
    R4_S_MOV_B32_LIT     65, 0xC11FFFFF             ; -0x3EE00001
    R4_V_ADD_NC_U32_E32  6, 65, 4
    R4_V_LSHRREV_B32_E32 6, R_IMM(22), 6
    dd (0xD6210000 | 6)                             ; v_med3_u32 v6, 2, 7, v6
    dd ((R_VSRC(6) << 18) | (R_IMM(7) << 9) | R_IMM(2))
    R4_S_MOV_B32_LIT     65, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_CNDMASK_B32_E32 6, R_IMM(1), 6
    R4_S_MOV_B32_LIT     65, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 6

    R4_V_OR_B32_E32      6, R_VSRC(5), 6

    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_AND_B32_E32     7, R_IMM(7), 17
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_fp4
    R4_S_MUL_I32         67, 31, 25
    R4_V_ADD_NC_U32_E32  7, 67, 18
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.ep_skip_fp4:
    R4_S_MOV_B32         S_EXEC_LO, 66

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_sc
    R4_S_MUL_I32         67, 31, 26
    R4_V_MOV_B32_E32     7, 67
    G1250_GLOBAL_STORE_B8 7, 10, 6, 0
.ep_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 66

    R4_V_ADD_NC_U32_E32  19, 64, 19
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .ep_row_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(6)
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
