; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_dn_n256_tdm_v3.asm
; Zero-Stall Async w_table + Early TDM Issue + 2-Wave32 N_TILE=64 4-Stage TDM
; + Compacted Active-Only Persistent + Full-K Scale Preload (SCALE_MODE=2)
; Grouped MoE MXFP4 down_proj WMMA Kernel
; (GFX1250, ZERO Barriers, 100% identical 80B kernarg ABI!)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"


%ifndef POLL_BEFORE_TDM
%define POLL_BEFORE_TDM 0
%endif

%ifndef WAVES_PER_WG
%define WAVES_PER_WG    4
%endif

%ifndef STAGES
%define STAGES          3
%endif

%ifndef SCALE_MODE
%define SCALE_MODE      2
%endif

%ifndef WS_PAD
%define WS_PAD          1
%endif

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef TDM_SCALE_FLAGS
%define TDM_SCALE_FLAGS TDM_FLAG_DEFAULT
%endif

%ifndef PERSIST_WGS
%define PERSIST_WGS     0
%endif

%ifndef TILE_ORDER
%define TILE_ORDER      0
%endif

%if WAVES_PER_WG == 1
    %define N_TILE          32
    %define N_TILE_SHIFT    5
%elif WAVES_PER_WG == 2
    %define N_TILE          64
    %define N_TILE_SHIFT    6
%elif WAVES_PER_WG == 4
    %define N_TILE          128
    %define N_TILE_SHIFT    7
%elif WAVES_PER_WG == 8
    %define N_TILE          256
    %define N_TILE_SHIFT    8
%else
    %error "WAVES_PER_WG must be 1, 2, 4, or 8"
%endif

%if STAGES != 2 && STAGES != 3 && STAGES != 4
    %error "STAGES must be 2, 3, or 4"
%endif
%if STAGES == 4 && SCALE_MODE == 0
    %error "STAGES=4 requires SCALE_MODE=2"
%endif

%define SUBTILES        2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define VGPR_COUNT      64

%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define WS_SUBTILE_BYTES    (16 * 8)                            ; 128 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 256 B

%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

%if SCALE_MODE == 0
    %define WAVE_LDS_BYTES  (STAGES * (W_STAGE_BYTES + WS_STAGE_BYTES))
    %define OPS_PER_STAGE   2
%elif SCALE_MODE == 2
    %define WS_PRELOAD_OFF  (STAGES * W_STAGE_BYTES)
    %if WS_PAD == 0
        %define WS_PRE_ROW_STRIDE   128
        %define WS_PRE_SUB_BYTES    (16 * 128)                  ; 2048 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)       ; 4096 B
        %define WS_PRE_D1_DW0       TDM_WS_D1_DW0
    %else
        %define WS_PRE_ROW_STRIDE   144
        %define WS_PRE_SUB_BYTES    (16 * 144)                  ; 2304 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 144)       ; 4608 B
        %define WS_PRE_D1_DW0       TDM_W_D1_DW0
    %endif
    %define WAVE_LDS_BYTES  (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES)
    %define OPS_PER_STAGE   1
%else
    %error "SCALE_MODE must be 0 or 2"
%endif

%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)

; Async w_table & persistent compaction SGPRs (all < 96, untouched by K-loop!)
; s[64:71] = async w_table[slot, 0..7]
; s[72:79] = async w_table[slot, 8..15]
%define S_ACT_LO            80
%define S_ACT_HI            81
%define S_N_ACT             82
%define S_WTAB_OFF          83

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))
%if SCALE_MODE == 0
    R4_S_MOV_B32         37, (59 + (%1))
%endif
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
%if SCALE_MODE == 0
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS
%endif
    R4_S_ADD_CO_U32      34, 34, 62
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%if SCALE_MODE == 0
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endif
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5
%if SCALE_MODE == 0
    R4_V_ADD_NC_U32_E32  8, (59 + (%1)), 6
    %define _WS0         0
    %define _WS1         WS_SUBTILE_BYTES
%else
    %define _WS0         0
    %define _WS1         WS_PRE_SUB_BYTES
%endif

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WS0

    R4_GLOBAL_LOAD_B128  52, 3, 6, 0
    R4_GLOBAL_LOAD_B128  56, 3, 6, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, _WS1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (_WS0 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 34

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
%if SCALE_MODE == 2
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
%endif
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================

; bar=0 Pipelining Coherent Load / Atomic / Self-Reset Macros (verified GFX1250 encodings)
%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro WAIT_SLOT_READY 1 ; unique_id
    R4_S_LOAD_B128       84, 0, 0x50                ; s[84:85]=flags, s86=gen_target, s87=self_reset
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          88, 84, 85
    R4_S_CMP_EQ_U32      88, R_IMM(0)
    R4_S_CBRANCH_SCC1    .poll_done_%1
    R4_S_LSHL_B32        88, 92, R_IMM(2)           ; s88 = slot * 4
    R4_V_MOV_B32_E32     10, 88
.poll_lp_%1:
    G1250_GLOBAL_LOAD_B32_DEV 11, 10, 84, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 88, 11
    R4_S_CMP_GE_U32      88, 86
    R4_S_CBRANCH_SCC1    .poll_inv_%1
    G1250_S_SLEEP        1
    R4_S_BRANCH          .poll_lp_%1
.poll_inv_%1:
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.poll_done_%1:
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    ; Load all 80B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

%if PERSIST_WGS > 0
    R4_S_LOAD_B256       32, 14, 0                  ; s[32:39] = local_ids[0..7]
    R4_S_LOAD_B256       40, 14, 32                 ; s[40:47] = local_ids[8..15]
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         S_ACT_LO, R_IMM(0)
    R4_S_MOV_B32         S_ACT_HI, R_IMM(0)
    R4_S_MOV_B32         S_N_ACT,  R_IMM(0)
    %assign _s 0
    %rep 16
    R4_S_LSHR_B32        24, (32 + _s), R_IMM(31)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cmp_skip_%[_s]
    R4_S_CMP_LT_U32      S_N_ACT, R_IMM(8)
    R4_S_CBRANCH_SCC0    .cmp_hi_%[_s]
    R4_S_LSHL_B32        24, S_N_ACT, R_IMM(2)
    R4_S_MOV_B32         25, R_IMM(_s)
    R4_S_LSHL_B32        25, 25, 24
    R4_S_OR_B32          S_ACT_LO, S_ACT_LO, 25
    R4_S_BRANCH          .cmp_inc_%[_s]
.cmp_hi_%[_s]:
    R4_S_SUB_CO_U32      24, S_N_ACT, R_IMM(8)
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_S_MOV_B32         25, R_IMM(_s)
    R4_S_LSHL_B32        25, 25, 24
    R4_S_OR_B32          S_ACT_HI, S_ACT_HI, 25
.cmp_inc_%[_s]:
    R4_S_ADD_CO_U32      S_N_ACT, S_N_ACT, R_IMM(1)
.cmp_skip_%[_s]:
    %assign _s _s + 1
    %endrep

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:
%endif

    R4_S_LSHR_B32        24, 17, R_IMM(N_TILE_SHIFT)

%if PERSIST_WGS > 0 && TILE_ORDER == 1
    R4_S_MUL_I32         27, S_N_ACT, 24
    R4_S_CMP_LT_U32      2, 27
    R4_S_CBRANCH_SCC1    .task_ok
    R4_S_ENDPGM
.task_ok:
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_MOV_B32         25, 2
.div_lp:
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      25, 25, S_N_ACT
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:
%else
    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32         26, 2
.div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:
%endif

%if PERSIST_WGS > 0
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .act_ok
    R4_S_ENDPGM
.act_ok:
    R4_S_CMP_LT_U32      25, R_IMM(8)
    R4_S_CBRANCH_SCC0    .get_slot_hi
    R4_S_LSHL_B32        24, 25, R_IMM(2)
    R4_S_LSHR_B32        25, S_ACT_LO, 24
    R4_S_AND_B32         25, 25, R_IMM(15)
    R4_S_BRANCH          .slot_ok
.get_slot_hi:
    R4_S_SUB_CO_U32      24, 25, R_IMM(8)
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_S_LSHR_B32        25, S_ACT_HI, 24
    R4_S_AND_B32         25, 25, R_IMM(15)
.slot_ok:
%else
    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:
%endif

    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    R4_S_MOV_B32         92, 25                     ; s92 = slot for pipe poll/reset
%if POLL_BEFORE_TDM != 0
    WAIT_SLOT_READY pre
%endif
    ; Extract bf16_out (s3) and fire ASYNC w_table load into s[64:71] (+ s[72:79]) with ZERO wait!
    R4_S_LSHR_B32        3, 23, R_IMM(31)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_AND_B32         S_WTAB_OFF, 23, 40
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 25
    R4_S_ADD_CO_U32      32, 32, S_WTAB_OFF
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B256       64, 14, 0
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .wtab_async_done
    R4_S_LOAD_B256       72, 14, 32
.wtab_async_done:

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

    R4_S_MUL_I32         30, 16, 17
    R4_S_SUB_CO_U32      31, R_IMM(2), 3
    R4_S_LSHL_B32        30, 30, 31
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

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
%if STAGES >= 3
    R4_S_ADD_CO_U32      58, 57, 62
%endif
%if STAGES == 4
    R4_S_ADD_CO_U32      59, 58, 62
%endif
%if SCALE_MODE == 0
    %if STAGES == 2
    R4_S_ADD_CO_U32      59, 57, 62
    %else
    R4_S_ADD_CO_U32      59, 58, 62
    %endif
    R4_S_MOV_B32_LIT     62, WS_STAGE_BYTES
    R4_S_ADD_CO_U32      60, 59, 62
    %if STAGES == 3
    R4_S_ADD_CO_U32      61, 60, 62
    %endif
%endif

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

%if SCALE_MODE == 0
    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_MOV_B32_LIT     49, (8 << 16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     51, (8 << 16)
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)
%else
    R4_S_MOV_B32_LIT     48, WS_PRE_D1_DW0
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
%endif

    R4_S_SUB_CO_U32      62, 16, R_IMM(1)
    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
%if SCALE_MODE == 2
    %if WS_PAD == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %else
    R4_V_ADD_NC_U32_E32  8, 37, 5
    %endif
%else
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     62, 128
    R4_S_MOV_B32_LIT     23, 0x03010200

    ; ========================================================================
    ; 2-, 3-, or 4-Stage TDM Async DMA K-Loop (issue TDM BEFORE zeroing accs!)
    ; ========================================================================
    R4_S_LSHR_B32        24, 18, R_IMM(8)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_zero_done

    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_ge2
    ISSUE_TDM_STAGE      0
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_zero_done:
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .k_done

.k_ge2:
%if STAGES == 2
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

%if POLL_BEFORE_TDM == 0
    WAIT_SLOT_READY s2
%endif
.k_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0

%elif STAGES == 3
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

%if POLL_BEFORE_TDM == 0
    WAIT_SLOT_READY s3
%endif
.k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0
%else
    ; === STAGES == 4 ===
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k4_ge3
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k4_ge3:
    R4_S_CMP_EQ_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k4_multi
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0
    R4_S_BRANCH          .k_done

.k4_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    ISSUE_TDM_STAGE      3
    R4_S_SUB_CO_U32      24, 24, R_IMM(4)
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

%if POLL_BEFORE_TDM == 0
    WAIT_SLOT_READY s4
%endif
.k_lp4:
    R4_S_CMP_GE_U32      24, R_IMM(4)
    R4_S_CBRANCH_SCC0    .k_tail4

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    3, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(4)
    R4_S_BRANCH          .k_lp4

.k_tail4:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail4_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail4_1
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC1    .k_tail4_2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    3, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0
    R4_S_BRANCH          .k_done

.k_tail4_2:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    3, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_tail4_1:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    3, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail4_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE)
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    3, 0
%endif

.k_done:
    ; Build active-token bitmask in s14 from already-arrived s[64:71] (+ s[72:79])!
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .build_act_mask
    R4_S_MOV_B32_LIT     14, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.build_act_mask:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     14, 0xFFFFFF00
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (64 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         14, 14, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (64 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    ; ========================================================================
    ; Store 2 x (16x16) tiles to C_ptr[row, col] (F32 when s3==0, BF16 when s3==1)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_MOV_B32_E32     14, 14
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_bf16

    R4_S_LSHL_B32        36, 17, R_IMM(2)

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 27, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 17
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

        R4_V_CMP_GT_U32_E32  17, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  13, (36 + 8 * _s + _i), 4, 0
.skip_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep
    R4_S_BRANCH          .ep_done

.ep_bf16:
    R4_S_LSHL_B32        36, 17, R_IMM(1)
    R4_S_MOV_B32_LIT     39, 0x00007FFF

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 27, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 17
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13

        R4_V_CMP_GT_U32_E32  17, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_bf16_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), (36 + 8 * _s + _i)
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), 39, (36 + 8 * _s + _i)
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), R_VSRC(15), (36 + 8 * _s + _i)
            R4_V_LSHRREV_B32_E32 (36 + 8 * _s + _i), R_IMM(16), (36 + 8 * _s + _i)
            G1250_GLOBAL_STORE_B16 13, (36 + 8 * _s + _i), 4, 0
.skip_st_bf16_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_bf16_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.ep_done:
    R4_S_WAIT_STORECNT   0
    ; bar=0 Self-Reset (100% --ib-replay compatible, ZERO host patches!)
    R4_S_OR_B32          88, 84, 85
    R4_S_CMP_EQ_U32      88, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_pipe_rst
    R4_S_CMP_EQ_U32      87, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_pipe_rst
    R4_V_OR_B32_E32      10, R_VSRC(1), 2           ; 0 iff lane_row==0 && lane_half==0 (Lane 0!)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 10
    R4_S_AND_SAVEEXEC_B32 90, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pipe_rst_exec
    R4_S_LSHL_B32        88, 92, R_IMM(2)           ; s88 = slot * 4
    R4_S_ADD_CO_U32      89, 88, R_IMM(64)          ; s89 = 64 + slot * 4 (dn_done[slot])
    R4_V_MOV_B32_E32     10, 89
    R4_V_MOV_B32_E32     11, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 12, 10, 11, 84, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 89, 12                   ; s89 = old_val
    R4_S_LSHR_B32        91, 17, R_IMM(5)           ; s91 = N / 32 (128 waves/slot)
    R4_S_SUB_CO_U32      91, 91, R_IMM(1)           ; s91 = 127
    R4_S_CMP_EQ_U32      89, 91
    R4_S_CBRANCH_SCC0    .skip_pipe_rst_exec
    R4_V_MOV_B32_E32     11, R_IMM(0)
    G1250_GLOBAL_STORE_B32_DEV 10, 11, 84, 0        ; dn_done[slot] = 0
    R4_V_MOV_B32_E32     10, 88                     ; slot * 4 (gu_done[slot])
    G1250_GLOBAL_STORE_B32_DEV 10, 11, 84, 0        ; gu_done[slot] = 0
    R4_S_WAIT_STORECNT   0
.skip_pipe_rst_exec:
    R4_S_MOV_B32         S_EXEC_LO, 90
.skip_pipe_rst:
%if PERSIST_WGS > 0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .persist_reload
%else
    R4_S_ENDPGM
%endif
