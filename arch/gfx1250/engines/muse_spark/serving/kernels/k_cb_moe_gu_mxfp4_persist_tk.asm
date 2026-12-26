; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/serving/kernels/k_cb_moe_gu_mxfp4_persist_tk.asm
; Parameterized fixed-K=4096 TP4 M16 Gate+Up+SwiGLU+MXFP4 Quant Kernel
; Derived from locked comb_v8_cand k_cb_moe_gu_mxfp4_persist (gu_short).
;
; Compile-time parameters (-D...):
;   STAGES       : 2 (default), 3, or 4
;   TILE_K       : 256 (default) or 512
;   WAVES_PER_WG : 1 (N_TILE=32 under MS_SPX_TP4), 2 (N_TILE=64), 4 (N_TILE=128)
;   SCALE_MODE   : 2 (Full-K Scale Preload, default), 0, or 3 (VGPR global_load_b64 bypass, 0 scale LDS)
;   WS_PAD       : 0 (128B/row, default) or 1
;   PERSIST_WGS  : 2560 (TP4 default)
;   FE_OPT       : 0 (default) or 1 (parallel meta/local_e read + early tok_id gather = gu.both)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef TDM_SCALE_FLAGS
%ifdef MS_SPX_TP4
%define TDM_SCALE_FLAGS TDM_FLAG_DEFAULT
%else
%define TDM_SCALE_FLAGS TDM_FLAG_TH_NT
%endif
%endif

%ifndef WAVES_PER_WG
%ifdef MS_SPX_TP4
%define WAVES_PER_WG    1
%else
%define WAVES_PER_WG    2
%endif
%endif

%ifndef STAGES
%define STAGES          2
%endif

%ifndef TILE_K
%define TILE_K          256
%endif

%ifndef SCALE_MODE
%define SCALE_MODE      2
%endif

%ifndef WS_PAD
%define WS_PAD          0
%endif

%ifndef PERSIST_WGS
%ifdef MS_SPX_TP4
%define PERSIST_WGS     2560
%else
%define PERSIST_WGS     576
%endif
%endif

%ifndef TILE_ORDER
%define TILE_ORDER      0
%endif

%ifndef FE_OPT
%define FE_OPT          0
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
%else
    %error "WAVES_PER_WG must be 1, 2, or 4"
%endif

%if STAGES != 2 && STAGES != 3 && STAGES != 4
    %error "STAGES must be 2, 3, or 4"
%endif

%if TILE_K == 256
    %if SCALE_MODE == 3
        %error "SCALE_MODE=3 requires TILE_K=512"
    %endif
    %define K_STAGE_W_BYTES     128
    %define K_STAGE_SHIFT       8
    %define K_STAGE_WS_BYTES    8
    %define W_LDS_ROW_STRIDE    144
    ; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
    %define TDM_W_D1_DW0        0x07100000
%elif TILE_K == 512
    %if SCALE_MODE != 2 && SCALE_MODE != 3
        %error "TILE_K=512 requires SCALE_MODE=2 or 3"
    %endif
    %define K_STAGE_W_BYTES     256
    %define K_STAGE_SHIFT       9
    %define K_STAGE_WS_BYTES    16
    %define W_LDS_ROW_STRIDE    272
    ; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3) -> 272B row stride (0 bank conflicts!)
    %define TDM_W_D1_DW0        0x07500000
%else
    %error "TILE_K must be 256 or 512"
%endif

%define SUBTILES        2               ; 32 cols/wave = 1 exact MXFP4 g=32 block
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5

%if SCALE_MODE == 3
    %define VGPR_COUNT  96
%else
    %define VGPR_COUNT  80
%endif

%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)
%define WS_SUBTILE_BYTES    (16 * 8)                            ; 128 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 256 B
%define W_U_OFF             W_STAGE_BYTES

%if SCALE_MODE == 0
    %define WS_G_OFF        (2 * W_STAGE_BYTES)
    %define WS_U_OFF        (WS_G_OFF + WS_STAGE_BYTES)
    %define STAGE_BYTES     (WS_U_OFF + WS_STAGE_BYTES)
    %define WAVE_LDS_BYTES  (STAGES * STAGE_BYTES)
    %define OPS_PER_STAGE   4
    %define OPS_HALF_STAGE  2
%elif SCALE_MODE == 2
    %define STAGE_BYTES     (2 * W_STAGE_BYTES)
    %define WS_PRELOAD_OFF  (STAGES * STAGE_BYTES)              ; after all W stages
    %if WS_PAD == 0
        %define WS_PRE_ROW_STRIDE   128
        %define WS_PRE_SUB_BYTES    (16 * 128)                  ; 2048 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)       ; 4096 B
        %define WS_PRE_D1_DW0       TDM_WS_D1_DW0
    %else
        %define WS_PRE_ROW_STRIDE   144
        %define WS_PRE_SUB_BYTES    (16 * 144)                  ; 2304 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 144)       ; 4608 B
        %define WS_PRE_D1_DW0       0x07100000
    %endif
    %define WAVE_LDS_BYTES  (WS_PRELOAD_OFF + 2 * WS_PRE_MAT_BYTES)
    %define OPS_PER_STAGE   2
    %define OPS_HALF_STAGE  1
%elif SCALE_MODE == 3
    ; Zero LDS for scales: 2 * 2 * 32 * 272 = 34,816 B -> 9 WGs/CU = 2,304 WGs = 18 slots!
    %define STAGE_BYTES     (2 * W_STAGE_BYTES)
    %define WAVE_LDS_BYTES  (STAGES * STAGE_BYTES)
    %define OPS_PER_STAGE   2
    %define OPS_HALF_STAGE  1
%else
    %error "SCALE_MODE must be 0, 2, or 3"
%endif

%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)

%define TDM_WS_D1_DW0       0x00000000

; Async w_table & persistent compaction SGPRs (all < 96, untouched by K-loop!)
; s[72:79] = async w_table[slot, 0..7]
; s[80:87] = async w_table[slot, 8..15]
%define S_TOK_LO            88
%define S_TOK_HI            89
%define S_N_ACT             90
%define S_WTAB_OFF          91
%define S_VALID_M           92
%define S_HAS_TOK           93

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

%macro ISSUE_TDM_WG 1 ; stage_idx
    R4_S_MOV_B32         33, (68 + (%1))            ; D0_Wg[1] = stage_base
%if SCALE_MODE == 0
    R4_S_ADD_CO_U32      37, (68 + (%1)), 65        ; D0_Wgs[1] = stage_base + 9216
%endif
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (32 x K_STAGE_W_BYTES -> LDS)
%if SCALE_MODE == 0
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS ; Wgs (32 x 8 B -> LDS)
%endif
    R4_S_ADD_CO_U32      34, 34, 67                 ; Wg_ptr_lo += K_STAGE_W_BYTES
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%if SCALE_MODE == 0
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Wgs_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endif
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64        ; D0_Wu[1] = stage_base + W_U_OFF
%if SCALE_MODE == 0
    R4_S_ADD_CO_U32      61, (68 + (%1)), 66        ; D0_Wus[1] = stage_base + 9472
%endif
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS      ; Wu (32 x K_STAGE_W_BYTES -> LDS)
%if SCALE_MODE == 0
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_SCALE_FLAGS ; Wus (32 x 8 B -> LDS)
%endif
    R4_S_ADD_CO_U32      58, 58, 67                 ; Wu_ptr_lo += K_STAGE_W_BYTES
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%if SCALE_MODE == 0
    R4_S_ADD_CO_U32      62, 62, R_IMM(8)           ; Wus_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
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
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B32   44, 4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

%macro PREFETCH_SC_BANK 1 ; base_vreg (80 for kh=0,1 or 88 for kh=2,3)
    ; Requires K == 4096 (enforced at .fixed_shape), so 16 * (K / 32) == 2048.
    R4_GLOBAL_LOAD_B64   ((%1) + 0), 6, 14, 0
    R4_GLOBAL_LOAD_B64   ((%1) + 2), 6, 18, 0
    R4_GLOBAL_LOAD_B64   ((%1) + 4), 6, 14, 2048
    R4_GLOBAL_LOAD_B64   ((%1) + 6), 6, 18, 2048
    R4_S_ADD_CO_U32      14, 14, R_IMM(8)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(8)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endmacro

%if TILE_K == 256
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base
%if SCALE_MODE == 0
    R4_V_ADD_NC_U32_E32  8, (68 + (%1)), 6          ; v8 = stage_base + v_Ws_lds_base
    %define _WSG0    WS_G_OFF
    %define _WSU0    WS_U_OFF
    %define _WSG1    (WS_G_OFF + WS_SUBTILE_BYTES)
    %define _WSU1    (WS_U_OFF + WS_SUBTILE_BYTES)
%else
    ; SCALE_MODE == 2: v8 already points to Wgs[0, k_tile] in LDS!
    %define _WSG0    0
    %define _WSU0    WS_PRE_MAT_BYTES
    %define _WSG1    WS_PRE_SUB_BYTES
    %define _WSU1    (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)
%endif

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WSG0

    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B32   44, 4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, _WSU0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, _WSG1

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, _WSU1

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (_WSG0 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (_WSU0 + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (_WSG1 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (_WSU1 + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
%if SCALE_MODE == 2
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8             ; advance preloaded Ws LDS col by 8 B!
%endif
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35
%endmacro

%elif SCALE_MODE == 2 ; TILE_K == 512 with SCALE_MODE == 2 (LDS preloaded scales)
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base
    %define _WSG0    0
    %define _WSU0    WS_PRE_MAT_BYTES
    %define _WSG1    WS_PRE_SUB_BYTES
    %define _WSU1    (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)

    ; --- kh = 0 (bytes 0..63, scale +0) using Bank 0 (v[10..17], v9) ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WSG0

    PREFETCH_A_KH1

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, _WSU0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, _WSG1

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, _WSU1

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (_WSG0 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    ; --- kh = 1 (bytes 64..127, scale +4) using Bank 1 (v[36..43], v44) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (_WSU0 + 4)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (_WSG1 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (_WSU1 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B32       34, 8, (_WSG0 + 8)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35

    ; --- kh = 2 (bytes 128..191, scale +8) using Bank 0 (v[10..17], v9) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 144)
    R4_DS_LOAD_B32       35, 8, (_WSU0 + 8)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 144)
    R4_DS_LOAD_B32       34, 8, (_WSG1 + 8)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)
    R4_DS_LOAD_B32       35, 8, (_WSU1 + 8)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208
    R4_DS_LOAD_B32       34, 8, (_WSG0 + 12)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    ; --- kh = 3 (bytes 192..255, scale +12) using Bank 1 (v[36..43], v44) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 208)
    R4_DS_LOAD_B32       35, 8, (_WSU0 + 12)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 208)
    R4_DS_LOAD_B32       34, 8, (_WSG1 + 12)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)
    R4_DS_LOAD_B32       35, 8, (_WSU1 + 12)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35
%endmacro

%else ; TILE_K == 512, SCALE_MODE == 3 (double-buffered VGPR global_load_b64 scales v[80:95], 0 scale LDS)
%macro CONSUME_TDM_STAGE_VGPRSC 4 ; stage_idx, wu_wait_cnt, reissue_flag, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base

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
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        95, R_VSRC(95), R_VSRC(95), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 95
%endmacro
%endif

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 112, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    ; Load meta_ptr (+0x60) & optional tile_tok_ids (+0x68) ONCE at entry!
%if FE_OPT != 0
    ; Private TP4 M16 only. Every launch must supply a valid, padded
    ; tile_local_e array for all initial slots, including n_act=0.
    R4_S_LOAD_B64        32, 0, 96
    R4_S_LOAD_B64        S_TOK_LO, 0, 104
    ; Load all 96B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_OR_B32          S_HAS_TOK, S_TOK_LO, S_TOK_HI
    R4_S_LOAD_B32        S_N_ACT, 32, 0
    R4_S_BRANCH          .persist_iter
%else
    R4_S_LOAD_B64        28, 0, 96
    R4_S_LOAD_B64        S_TOK_LO, 0, 104
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          S_HAS_TOK, S_TOK_LO, S_TOK_HI
    R4_S_LOAD_B32        S_N_ACT, 28, 0
    ; Load all 96B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM
%endif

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
%if FE_OPT != 0
    R4_S_WAIT_KMCNT      0
%endif
    R4_S_ENDPGM
.fixed_shape:

%if N_TILE == 32
    ; O(1) decompose for N=4096, N_TILE=32 -> n_tiles_N=128
    R4_S_LSHR_B32        29, 2, R_IMM(7)            ; s29 = slot (0..S_N_ACT-1)
    R4_S_MOV_B32_LIT     30, 127
    R4_S_AND_B32         30, 2, 30                  ; s30 = n_tile (0..127)
%else
    ; O(1) decompose for N=4096, N_TILE=64 -> n_tiles_N=64
    R4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         30, 2, R_IMM(63)           ; s30 = n_tile (0..63)
%endif

%if FE_OPT == 0
    R4_S_CMP_LT_U32      29, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:
%endif

    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = e_local
    R4_S_WAIT_KMCNT      0
%if FE_OPT != 0
    ; Inactive slots exit without consuming the load or issuing token/weight reads.
    R4_S_CMP_LT_U32      29, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:
%endif

    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack optional valid_rows (bits 8..15) and local_e (bits 0..7); default valid=M_TILE (16) if 0!
    R4_S_LSHR_B32        S_VALID_M, 31, R_IMM(8)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 22
.valid_m_ok:
    R4_S_MOV_B32_LIT     28, 0xFF
    R4_S_AND_B32         31, 31, 28

    ; Fire ASYNC w_table load into s[72:79] (+ s[80:87] if M>8) with ZERO wait!
    ; Completes during K-loop -> 0-cycle wait in epilogue!
    R4_S_MOV_B32         S_WTAB_OFF, 27
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      32, 22, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 29
    R4_S_ADD_CO_U32      32, 32, 27
    R4_S_ADD_CO_U32      20, 20, 32
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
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

    ; Per-slot A_base & As_base advance (contiguous tile_a when S_HAS_TOK==0,
    ; or indirect gather pointer s[94:95] = tile_tok_ids + slot * M * 4 when S_HAS_TOK!=0!)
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
%if FE_OPT != 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 1             ; v9 = lane_row * 4
    R4_GLOBAL_LOAD_B32   9, 9, 94, 0                ; v9 = tile_tok_ids[slot * M_TILE + lane_row]
%endif
.a_ptr_done:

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

    R4_S_MOV_B32         25, 64
    R4_S_MOV_B32         26, 65

    ; Per-Wave LDS Stage Base Addresses: s[68:69] (or s[68:70] / s[68:71])
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 28, 67                 ; s68 = stage_base[0]
    R4_S_MOV_B32_LIT     67, STAGE_BYTES
    R4_S_ADD_CO_U32      69, 68, 67                 ; s69 = stage_base[1]
%if STAGES >= 3
    R4_S_ADD_CO_U32      70, 69, 67                 ; s70 = stage_base[2]
%endif
%if STAGES == 4
    R4_S_ADD_CO_U32      71, 70, 67                 ; s71 = stage_base[3]
%endif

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

%if SCALE_MODE != 3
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
%endif

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30                     ; stride = K / 2
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

%if SCALE_MODE == 0
    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_MOV_B32_LIT     49, (8 << 16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     51, (8 << 16)
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 29                     ; stride = K / 32
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)
%elif SCALE_MODE == 2
    R4_S_MOV_B32_LIT     48, WS_PRE_D1_DW0
    R4_S_LSHL_B32        49, 29, R_IMM(16)          ; (K/32) << 16
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49                     ; (K/32) << 16
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 29                     ; stride = K / 32
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Issue upfront Wgs + Wus preload IMMEDIATELY!
    R4_S_MOV_B32_LIT     65, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 68, 65
    R4_S_MOV_B32_LIT     64, WS_PRE_MAT_BYTES
    R4_S_ADD_CO_U32      61, 37, 64
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_SCALE_FLAGS
%endif

    ; Per-lane A/As gmem offsets & W/Ws LDS offsets (overlapped with Wgs+Wus preload!)
    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_tok_id
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)
    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_S_BRANCH          .tok_id_ok
.load_tok_id:
%if FE_OPT == 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 1             ; v9 = lane_row * 4
    R4_GLOBAL_LOAD_B32   9, 9, 94, 0                ; v9 = tile_tok_ids[slot * M_TILE + lane_row]
%endif
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32_LIT     67, 0x7FFFFFFF
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_U32_E32  67, 9                      ; vcc = (tok_id < 0, i.e. -1 pad)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10           ; v9 = (tok_id < 0) ? 0 : tok_id
.tok_id_ok:

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29

    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67           ; v5 = lane_row * W_LDS_ROW_STRIDE
%if SCALE_MODE == 2
    %if WS_PAD == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1             ; v8 = lane_row * 128
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %else
    R4_V_ADD_NC_U32_E32  8, 37, 5
    %endif
%elif SCALE_MODE == 3
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 1             ; v6 = lane_row * 128 (Wgs/Wus K/32 gmem row offset)
%else
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    ; Constants for K-loop
    R4_S_MOV_B32_LIT     64, W_U_OFF
%if SCALE_MODE == 0
    R4_S_MOV_B32_LIT     65, WS_G_OFF
    R4_S_MOV_B32_LIT     66, WS_U_OFF
%endif
    R4_S_MOV_B32_LIT     67, K_STAGE_W_BYTES
    R4_S_MOV_B32_LIT     28, 0x03010200

    ; ========================================================================
    ; 2-, 3-, or 4-Stage TDM Async DMA K-Loop (issue TDM BEFORE zeroing accs!)
    ; ========================================================================
%ifndef MS_SPX_TP4
    %error "short K kernel requires TP4"
%endif
    ; Serving dispatch fixes K=4096 (16 stages at TILE_K=256, 8 stages at TILE_K=512).
    R4_S_LSHR_B32        27, 24, R_IMM(K_STAGE_SHIFT)
%if STAGES == 2
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
%if SCALE_MODE == 3
    PREFETCH_SC_BANK     80
%endif
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    ; Zero 32 F32 accumulators WHILE Stages 0 & 1 TDM (+ SC_BANK0) are already in flight!
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp2:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 0, OPS_PER_STAGE, 1, 1
%else
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 1
%endif

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 1, OPS_PER_STAGE, 1, 1
%else
    CONSUME_TDM_STAGE    1, OPS_PER_STAGE, 1
%endif

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 0, OPS_PER_STAGE, 0, 1
%else
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 0
%endif
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 1, 0, 0, 0
%else
    CONSUME_TDM_STAGE    1, 0, 0
%endif

%elif STAGES == 3
    ; === STAGES == 3 (K=4096, TILE_K=256 -> 16 = 3 + 4*3 + 1) ===
%if TILE_K != 256
    %error "GU STAGES=3 only specialized for TILE_K=256 (16 stages)"
%endif
.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      27, 27, R_IMM(3)
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp3:
    R4_S_CMP_GE_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3_1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, (2 * OPS_PER_STAGE), 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, (2 * OPS_PER_STAGE), 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    2, (2 * OPS_PER_STAGE), 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3_1:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, (2 * OPS_PER_STAGE), 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, (2 * OPS_PER_STAGE), 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    2, OPS_PER_STAGE, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    0, 0, 0

%else
    ; === STAGES == 4 (K=4096, TILE_K=256 -> 16 = 4 + 3*4 + 0) ===
%if TILE_K != 256
    %error "GU STAGES=4 only specialized for TILE_K=256 (16 stages)"
%endif
.k4_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    ISSUE_TDM_STAGE      3
    R4_S_SUB_CO_U32      27, 27, R_IMM(4)
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp4:
    R4_S_CMP_GE_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC0    .k_tail4_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, (3 * OPS_PER_STAGE), 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, (3 * OPS_PER_STAGE), 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    2, (3 * OPS_PER_STAGE), 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    3, (3 * OPS_PER_STAGE), 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(4)
    R4_S_BRANCH          .k_lp4

.k_tail4_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (3 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, (3 * OPS_PER_STAGE), 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (2 * OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, (2 * OPS_PER_STAGE), 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    2, OPS_PER_STAGE, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    3, 0, 0
%endif

.k_done:
    ; ========================================================================
    ; Fast Path: Singleton Tile (S_VALID_M == 1, no weight table) -> In-Register SwiGLU!
    ; Replaces 16 SwiGLU chains + 16 LDS stores + 1 LDS load with 2 chains + 1 bpermute!
    ; ========================================================================
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(1)
    R4_S_CBRANCH_SCC0    .swiglu_full
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .swiglu_full

    ; SwiGLU for row 0 only (subtile 0: v48/v56, subtile 1: v64/v72)
    R4_V_MUL_F32_E32     7, 28, 48
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(48), 7
    R4_V_MUL_F32_E32     48, R_VSRC(7), 56

    R4_V_MUL_F32_E32     7, 28, 64
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(64), 7
    R4_V_MUL_F32_E32     64, R_VSRC(7), 72

    ; Assemble row 0's 32 cols in v3: lanes 0..15 = v48[0..15], lanes 16..31 = v64[0..15]
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 1             ; (lane & 15) * 4
    R4_DS_BPERMUTE_B32   3, 7, 64
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lane < 16)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 48

    R4_V_AND_B32_E32     17, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18
    R4_S_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     30, 254
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_MOV_B32_LIT     64, 128
    R4_S_BRANCH          .ep_quant_v3

.swiglu_full:
    ; ========================================================================
    ; In-Register SwiGLU
    ; ========================================================================
    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 28, (48 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(48 + _i), 7
    R4_V_MUL_F32_E32     (48 + _i), R_VSRC(7), (56 + _i)

    R4_V_MUL_F32_E32     7, 28, (64 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(7), (72 + _i)
    %assign _i _i + 1
    %endrep

    ; Build active-token bitmask in s20 from already-arrived s[72:79] (+ s[80:87])!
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

    ; ========================================================================
    ; Per-Wave Zero-Barrier OCP MXFP4 Quantization
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 16, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 68, 16

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (48 + _r), (_r * 128)
    R4_DS_STORE_B32      16, (64 + _r), (_r * 128 + 64)
    %assign _r _r + 1
    %endrep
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
    R4_S_CMP_LT_U32      31, S_VALID_M
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHR_B32        65, 20, 31
    R4_S_AND_B32         65, 65, R_IMM(1)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_next_row

    R4_DS_LOAD_B32       3, 19, 0
    R4_S_WAIT_DSCNT      0

.ep_quant_v3:
    R4_V_AND_B32_E32     4, 29, 3

    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(8), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(16), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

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

    R4_V_MOV_B32_E32     6, R_IMM(0)

    R4_S_MOV_B32_LIT     65, 0x3E800000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3F400000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FA00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FE00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40200000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40600000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40A00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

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

.ep_next_row:
    R4_V_ADD_NC_U32_E32  19, 64, 19
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .ep_row_lp

.done:
    R4_S_WAIT_STORECNT   0
%if PERSIST_WGS > 0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    ; Use the same slot divisor as .persist_iter (4096 / N_TILE tasks per slot).
%if N_TILE == 32
    R4_S_LSHR_B32        4, 2, R_IMM(7)
%else
    R4_S_LSHR_B32        4, 2, R_IMM(6)
%endif
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
%else
    R4_S_ENDPGM
%endif
