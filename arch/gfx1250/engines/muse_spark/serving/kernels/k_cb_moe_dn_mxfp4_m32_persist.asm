; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_dn_mxfp4_m32_persist.asm
; M_TILE=32 Persistent Active-Only High-BW Grouped MoE MXFP4 down_proj Kernel
; (2x MXFP4 weight reuse per tile -> ~34% less HBM4 weight traffic at c=32/64!)
; Target: gfx1250, Wave32, 4 waves/WG, N_TILE=128, SCALE_MODE=2, STAGES=3
; ZERO Barriers, 100% identical 96B kernarg ABI to k_cb_moe_dn_mxfp4_persist.asm!
; Launch: block_x = 128, grid_x = 384 * 128, lds_bytes = 73728, vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define WAVES_PER_WG        4
%define STAGES              3
%define TDM_FLAGS           TDM_FLAG_DEFAULT
%define TDM_SCALE_FLAGS     TDM_FLAG_DEFAULT
%ifdef MS_SPX_TP4
%define PERSIST_WGS         1024
%else
%define PERSIST_WGS         384
%endif

%define N_TILE              128
%define N_TILE_SHIFT        7
%define SUBTILES            2
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5
%define VGPR_COUNT          96

%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define TDM_W_D1_DW0        0x07100000

%define WS_PRELOAD_OFF      (STAGES * W_STAGE_BYTES)            ; 13824 B
%define WS_PRE_SUB_BYTES    (16 * 144)                          ; 2304 B
%define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 144)               ; 4608 B
%define WAVE_LDS_BYTES      (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES) ; 18432 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 73728 B

%define S_N_ACT             82

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 62
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

; Prefetch M0 (v[10..17], v9) and M1 (v[36..43], v44) for kh=0 (6 global loads)
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3,  6, 0
    R4_GLOBAL_LOAD_B128  14, 3,  6, 16
    R4_GLOBAL_LOAD_B32   9,  4,  8, 0
    R4_GLOBAL_LOAD_B128  36, 6,  6, 0
    R4_GLOBAL_LOAD_B128  40, 6,  6, 16
    R4_GLOBAL_LOAD_B32   44, 45, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

; Accumulators:
; M0: sub0=v[64..71], sub1=v[72..79]
; M1: sub0=v[80..87], sub1=v[88..95]
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Prefetch kh=1 A_m0 (v[48..55], v46) & A_m1 (v[56..63], v47) (6 global loads)
    R4_GLOBAL_LOAD_B128  48, 3,  6, 0
    R4_GLOBAL_LOAD_B128  52, 3,  6, 16
    R4_GLOBAL_LOAD_B32   46, 4,  8, 0
    R4_GLOBAL_LOAD_B128  56, 6,  6, 0
    R4_GLOBAL_LOAD_B128  60, 6,  6, 16
    R4_GLOBAL_LOAD_B32   47, 45, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_LOADCNT    6
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 36, 18, 80, 44, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9,  35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 36, 26, 88, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 23
    R4_V_PERM_B32        47, R_VSRC(47), R_VSRC(47), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 56, 18, 80, 47, 34

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 48, 26, 72, 46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 56, 26, 88, 47, 35
%endmacro

; M16-only prefetch & consume macros (when valid_rows s83 <= 16: 2x fewer A loads & WMMAs!)
%macro PREFETCH_A_KH0_M16 0
    R4_GLOBAL_LOAD_B128  10, 3,  6, 0
    R4_GLOBAL_LOAD_B128  14, 3,  6, 16
    R4_GLOBAL_LOAD_B32   9,  4,  8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE_M16 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Prefetch kh=1 A_m0 ONLY (3 global loads)
    R4_GLOBAL_LOAD_B128  48, 3,  6, 0
    R4_GLOBAL_LOAD_B128  52, 3,  6, 16
    R4_GLOBAL_LOAD_B32   46, 4,  8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9,  35

    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 48, 26, 72, 46, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    R4_S_LOAD_B64        24, 0, 80
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        S_N_ACT, 24, 0
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:

    ; O(1) decompose for N=4096, N_TILE=128 -> n_tiles_N=32
    R4_S_LSHR_B32        25, 2, R_IMM(5)            ; s25 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         26, 2, R_IMM(31)           ; s26 = n_tile (0..31)

    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0                  ; s28 = e_local
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack valid_rows (bits [15:8]) -> s83 and e_local (bits [7:0]) -> s28
    R4_S_LSHR_B32        83, 28, R_IMM(8)
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         28, 28, 29
    R4_S_AND_B32         83, 83, 29
    R4_S_CMP_EQ_U32      83, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vr_ok
    R4_S_MOV_B32         83, 16
.vr_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; Advance C_ptr += slot * M * N * 4 (F32 output)
    R4_S_MUL_I32         30, 16, 17
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr & As_ptr += slot * (a_slot_bytes | as_slot_bytes)
    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        30, 18, R_IMM(1)           ; s30 = K/2
    R4_S_LSHR_B32        31, 18, R_IMM(5)           ; s31 = K/32

    R4_S_MUL_I32         32, 28, 21
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         32, 27, 30
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MUL_I32         32, 28, 22
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MUL_I32         32, 27, 31
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62
    R4_S_ADD_CO_U32      58, 57, 62

    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 56
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, TDM_W_D1_DW0
    R4_S_LSHL_B32        49, 31, R_IMM(16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    R4_S_MOV_B32_LIT     62, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 56, 62
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS

    ; Per-lane A_m0/As0 (v3, v4) and A_m1/As1 (v6, v45) gmem offsets
    R4_S_SUB_CO_U32      62, 16, R_IMM(1)
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2

    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10           ; v3 = A0_off
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31           ; v4 = As0_off

    R4_V_ADD_NC_U32_E32  6, R_IMM(16), 1
    R4_V_MOV_B32_E32     45, 62
    R4_V_CMP_LT_U32_E32  62, 6
    R4_V_CNDMASK_B32_E32 45, R_VSRC(6), 45
    R4_V_MUL_LO_U32      6, R_VSRC(45), 30
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 10           ; v6 = A1_off
    R4_V_MUL_LO_U32      45, R_VSRC(45), 31         ; v45 = As1_off

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
    R4_V_ADD_NC_U32_E32  8, 37, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     62, 128
    R4_S_MOV_B32_LIT     23, 0x03010200

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (K = 4096 -> 16 stages of 256)
    ; ========================================================================
    R4_S_LSHR_B32        24, 18, R_IMM(8)
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      24, 24, R_IMM(3)

    ; Fast M16 specialization when valid_rows <= 16 (half A loads, half WMMAs, half stores!)
    R4_S_CMP_LT_U32      83, R_IMM(17)
    R4_S_CBRANCH_SCC1    .k_m16_entry

    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0
    R4_S_BRANCH          .k_done

.k_m16_entry:
    %assign _r 64
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp3_m16:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3_m16

    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 0, 1

    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 1, 1

    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 2, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3_m16

.k_tail3_m16:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_m16_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_m16_1

    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 0, 1
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 1, 1
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 2, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE_M16 0, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE_M16 1, 0
    R4_S_BRANCH          .k_done

.k_tail3_m16_1:
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 0, 1
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 1, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE_M16 2, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE_M16 0, 0
    R4_S_BRANCH          .k_done

.k_tail3_m16_0:
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE_M16 0, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE_M16 1, 0
    PREFETCH_A_KH0_M16
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE_M16 2, 0

.k_done:
    ; ========================================================================
    ; Store 2 M-subtiles x 2 N-subtiles (32 x 32 F32) to C_ptr[row, col]
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_S_LSHL_B32        36, 17, R_IMM(2)           ; s36 = N * 4

    %assign _m 0
    %rep 2
        %if _m == 1
            R4_S_CMP_LT_U32  83, R_IMM(17)
            R4_S_CBRANCH_SCC1 .st_done
        %endif
        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 27, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif

            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(16), 10
            %endif

            R4_V_MUL_LO_U32      13, R_VSRC(12), 17
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

            R4_V_CMP_GT_U32_E32  17, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_sub_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  83, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_st_%[_m]_%[_s]_%[_i]
                R4_GLOBAL_STORE_B32  13, (64 + _m * 16 + _s * 8 + _i), 4, 0
.skip_st_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep

.skip_sub_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep

.st_done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(5)
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
