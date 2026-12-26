; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_dn_mxfp4_h64_persist.asm  (persistent M_TILE=64 MXFP4 down-projection)
;   [h64] M_TILE=32 compute on the M_TILE=64 slot layout (Agent C item 3) Persistent Active-Only High-BW Grouped MoE MXFP4 down_proj Kernel
;   (2x MXFP4 weight reuse per tile -> ~34% less HBM4 weight traffic at c=32/64!)
;   Target: gfx1250 ( Wave32, 4 waves/WG, N_TILE=128, SCALE_MODE=2, STAGES=3)
;   100% identical 96B kernarg ABI to k_cb_moe_dn_mxfp4_persist.asm!
;   [atdm] A via TDM into a WG-shared LDS ring (one s_barrier per K stage + one per item), ds_load A fragments
;   Launch: block_x = 128, grid_x = 288 * 128, lds_bytes = 92160, vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define WAVES_PER_WG        4
%define STAGES              3
%define TDM_FLAGS           TDM_FLAG_DEFAULT
%define TDM_SCALE_FLAGS     TDM_FLAG_DEFAULT
%define PERSIST_WGS         288             ; [atdm] 3 WG/CU at LDS 92160 (was 376); = CB_MOE_DN_H64_WGS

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
%define A_LDS_OFF           (WAVES_PER_WG * WAVE_LDS_BYTES)     ; [atdm] 73728: WG-shared A ring, 3 x 32 rows x 144 B
%define A_BUF_BYTES         (32 * W_LDS_ROW_STRIDE)             ; [atdm] 4608
%define A_BUF_OFF(b)        ((b) * A_BUF_BYTES)
%define AS_LDS_OFF          (A_LDS_OFF + 3 * A_BUF_BYTES)       ; [atdm] 87552: A scales, 32 rows x 144 B (scale D1 pads like W)
%define LDS_TOTAL_BYTES     (AS_LDS_OFF + 32 * 144)             ; [atdm] 92160 B

%define S_N_ACT             82

; [atdm] A stage -> WG-shared ring buffer %1 (8 rows per wave), D0 in s84:87, dests s88..90; weight D1 with rows = 8
%macro ISSUE_A 1
    R4_S_MOV_B32         85, (88 + (%1))
    R4_S_MOV_B32_LIT     42, (8 << 16)
    R4_S_MOV_B32         44, R_IMM(8)
    G1250_TENSOR_LOAD_TO_LDS 84, 40, TDM_FLAGS
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         44, R_IMM(ROWS_PER_WAVE)
    R4_S_ADD_CO_U32      86, 86, 62
    R4_S_ADD_CO_CI_U32   87, 87, R_IMM(0)
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 62
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

; Prefetch M0 (v[10..17], v9) and M1 (v[36..43], v44) for kh=0 (6 global loads)
%macro PREFETCH_A_KH0 0   ; [atdm] A kh0 is ds_loaded inside the consume macro now
%endmacro

; Accumulators:
;   M0: sub0=v[64..71], sub1=v[72..79]
;   M1: sub0=v[80..87], sub1=v[88..95]
%macro CONSUME_TDM_STAGE 3 ; stage_idx, reissue_flag, [atdm] issue A stage t+2
    R4_S_BARRIER                                    ; [atdm] A stage t published (all waves), stage t-1 retired
%if (%3) != 0
    ISSUE_A              ((%1 + 2) % 3)
%endif
    R4_DS_LOAD_B128      10, 3, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      14, 3, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       9, 4, 0   ; [atdm] A scales kh0
    R4_DS_LOAD_B128      36, 6, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      40, 6, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       44, 45, 0   ; [atdm] A scales kh0
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Prefetch kh=1 A0 (v[48..55], v46) & A1 (v[56..63], v47) (6 global loads)
    R4_DS_LOAD_B128      48, 3, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      52, 3, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       46, 4, 4   ; [atdm] A scales kh1
    R4_DS_LOAD_B128      56, 6, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      60, 6, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       47, 45, 4   ; [atdm] A scales kh1

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_DSCNT      9   ; [atdm] A kh0 + W(sub0) done; A kh1 (6) + W sub1 (3) may pend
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
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 4   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_ADD_NC_U32_E32  45, R_IMM(8), 45   ; [atdm]
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 48, 26, 72, 46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 56, 26, 88, 47, 35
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

    R4_S_LSHL_B32        S_N_ACT, S_N_ACT, R_IMM(1)     ; [h64] 32-row half-slots = 2 * active 64-row tiles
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

    R4_S_LSHR_B32        27, 25, R_IMM(1)           ; [h64] tle index = half >> 1
    R4_S_LSHL_B32        27, 27, R_IMM(2)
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
    ; [h64] half 0: rows 0..min(vr,32)-1 ; half 1: rows 32..vr-1 (skip if vr <= 32)
    R4_S_AND_B32         29, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .h64_h0
    R4_S_CMP_GE_U32      83, R_IMM(33)
    R4_S_CBRANCH_SCC0    .h64_skip
    R4_S_SUB_CO_U32      83, 83, R_IMM(32)
    R4_S_BRANCH          .h64_ok
.h64_h0:
    R4_S_CMP_GE_U32      83, R_IMM(33)
    R4_S_CBRANCH_SCC0    .h64_ok
    R4_S_MOV_B32         83, R_IMM(32)
.h64_ok:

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

    ; Per-lane A0/As0 (v3, v4) and A1/As1 (v6, v45) [atdm] LDS addresses (same clamped rows)
    R4_S_MOV_B32_LIT     92, W_LDS_ROW_STRIDE           ; [atdm] A / A-scale LDS row pitch 144
    R4_S_MOV_B32_LIT     93, A_LDS_OFF
    R4_S_MOV_B32_LIT     94, AS_LDS_OFF
    R4_S_SUB_CO_U32      62, 16, R_IMM(1)
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2

    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_V_MUL_LO_U32      3, R_VSRC(9), 92
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10           ; v3 = A0_off
    R4_V_ADD_NC_U32_E32  3, 93, 3             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      4, R_VSRC(9), 92           ; v4 = As0_off   ; [atdm] LDS row * 144
    R4_V_ADD_NC_U32_E32  4, 94, 4             ; [atdm] + AS_LDS_OFF

    R4_V_ADD_NC_U32_E32  6, R_IMM(16), 1
    R4_V_MOV_B32_E32     45, 62
    R4_V_CMP_LT_U32_E32  62, 6
    R4_V_CNDMASK_B32_E32 45, R_VSRC(6), 45
    R4_V_MUL_LO_U32      6, R_VSRC(45), 92
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 10           ; v6 = A1_off
    R4_V_ADD_NC_U32_E32  6, 93, 6             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      45, R_VSRC(45), 92         ; v45 = As1_off   ; [atdm] LDS row * 144
    R4_V_ADD_NC_U32_E32  45, 94, 45             ; [atdm] + AS_LDS_OFF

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
    ; [atdm] wave w TDMs rows 8w .. 8w+7 of every A stage and of the A scales
    R4_S_LSHL_B32        92, 29, R_IMM(3)           ; s92 = first row (s29 = wave_id)
    R4_S_MOV_B32_LIT     93, W_LDS_ROW_STRIDE
    R4_S_MUL_I32         93, 92, 93
    R4_S_MOV_B32_LIT     94, A_LDS_OFF
    R4_S_ADD_CO_U32      88, 93, 94
    R4_S_MOV_B32_LIT     94, A_BUF_BYTES
    R4_S_ADD_CO_U32      89, 88, 94
    R4_S_ADD_CO_U32      90, 89, 94
    R4_S_MOV_B32_LIT     94, 0x01FFFFFF
    R4_S_MOV_B32_LIT     95, 0x80000000
    R4_S_MUL_I32         93, 92, 30                 ; rows * K/2
    R4_S_ADD_CO_U32      86, 6, 93
    R4_S_ADD_CO_CI_U32   87, 7, R_IMM(0)
    R4_S_AND_B32         87, 87, 94
    R4_S_OR_B32          87, 87, 95
    R4_S_MOV_B32         84, R_IMM(1)
    R4_S_MUL_I32         93, 92, 31                 ; rows * K/32
    R4_S_ADD_CO_U32      98, 8, 93
    R4_S_ADD_CO_CI_U32   99, 9, R_IMM(0)
    R4_S_AND_B32         99, 99, 94
    R4_S_OR_B32          99, 99, 95
    R4_S_MOV_B32_LIT     95, 144
    R4_S_MUL_I32         97, 92, 95
    R4_S_MOV_B32_LIT     95, AS_LDS_OFF
    R4_S_ADD_CO_U32      97, 97, 95
    R4_S_MOV_B32         96, R_IMM(1)
    R4_S_BARRIER                                    ; [atdm] item start: every wave is done with the previous item's A / A scales
    R4_S_MOV_B32_LIT     50, (8 << 16)
    R4_S_MOV_B32         52, R_IMM(8)
    G1250_TENSOR_LOAD_TO_LDS 96, 48, TDM_SCALE_FLAGS
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         52, R_IMM(ROWS_PER_WAVE)
    ISSUE_A              0
    ISSUE_TDM_STAGE      1
    ISSUE_A              1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      24, 24, R_IMM(3)

    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    0, 1, 1

    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    1, 1, 1

    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    2, 1, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    0, 1, 1
    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    1, 1, 1
    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    2, 0, 1
    G1250_S_WAIT_TENSORCNT 2   ; [atdm] was 1 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    0, 0, 0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    0, 1, 1
    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    1, 0, 1
    G1250_S_WAIT_TENSORCNT 2   ; [atdm] was 1 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    2, 0, 0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    G1250_S_WAIT_TENSORCNT 3   ; [atdm] was 2 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    0, 0, 1
    G1250_S_WAIT_TENSORCNT 2   ; [atdm] was 1 (A stage t+2 issued since)
    CONSUME_TDM_STAGE    1, 0, 0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0, 0

.k_done:
    ; ========================================================================
    ; Store 2 M-subtiles x 2 N-subtiles (32 x 32 F32) to C_ptr[row, col]
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_S_LSHL_B32        36, 17, R_IMM(2)           ; s36 = N * 4

    %assign _m 0
    %rep 2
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

    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .persist_reload

.h64_skip:
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .persist_reload
