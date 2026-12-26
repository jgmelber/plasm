; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_moe_dn_e1.asm
; Priority 1 (E1) Ablation Arms for Active v12 MoE DN Kernel (1024 WGs x 64)
; Derived directly from locked active v12 k_cb_moe_dn_mxfp4_persist_tk512.bin
; (STAGES=2, TILE_K=512, SCALE_MODE=2, WS_PAD=0, PERSIST_WGS=1024, FE_OPT=1).
;
; Compile-time ablation switches (-D...):
;   BANK_OPT  : 0 (baseline WS_PAD=0 128B -> 64 x 16-way bank-conflicting ds_load_b32)
;               1 (LDS WS_PAD=1 144B + packed 8 x ds_load_b128 -> 0 bank conflicts!
;                  lanes 0..15=sub0 / 16..31=sub1, broadcast via v_permlane16_swap_b32;
;                  44,032 B LDS <= 64 KiB, 1024 -> 32 scale LDS cycles = 32x cut!)
;               2 (packed dedup VGPR 8 x global_load_b128 -> 0 ds_load_b32, 0 bank conflicts,
;                  0 duplicate lanes, 0 scale TDM, 34,816 B LDS!)
;   DSWAIT    : 0 (baseline 2 B-bufs, 64 x s_wait_dscnt across K=4096)
;               1 (4 B-bufs, 32 x s_wait_dscnt [-50%], 2x deeper LDS flight + early TDM reissue)
;   HOIST_TDM : 0 (baseline prologue)
;               1 (hoist Stage 0/1 TDM issue before offset setup; max queued TDMs <= 3!)
;   USE_ADD64 : 0 (paired s_add_co_u32 + s_add_co_ci_u32)
;               1 (native gfx1250 s_add_nc_u64 -> -72 SALU in K-loop + prologue)
;   EP_FAST   : 0 (baseline 16-iter epilogue)
;               1 (singleton S_VALID_M==1 fast-path + multi-row early break)
;
; Identity invariant:
;   BANK_OPT=0, DSWAIT=0, HOIST_TDM=0, USE_ADD64=0, EP_FAST=0 assembles
;   BYTE-FOR-BYTE identically to active v12 k_cb_moe_dn_mxfp4_persist_tk512.bin!
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef BANK_OPT
%define BANK_OPT        0
%endif

%ifndef DSWAIT
%define DSWAIT          0
%endif

%ifndef HOIST_TDM
%define HOIST_TDM       0
%endif

%ifndef USE_ADD64
%define USE_ADD64       0
%endif

%ifndef EP_FAST
%define EP_FAST         0
%endif

%define WAVES_PER_WG        2
%define N_TILE              64
%define N_TILE_SHIFT        6
%ifndef PERSIST_WGS
%define PERSIST_WGS         1024
%endif
%define TDM_FLAGS           TDM_FLAG_TH_NT
%define TDM_SCALE_FLAGS     TDM_FLAG_DEFAULT
%define K_STAGE_W_BYTES     256
%define K_STAGE_SHIFT       9
%define W_LDS_ROW_STRIDE    272
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3) -> 272B (0 bank conflicts)
%define TDM_W_D1_DW0        0x07500000
%define TDM_WS_D1_DW0       0x00000000

%define SUBTILES            2
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5

%if BANK_OPT == 0 && DSWAIT == 0
    %define VGPR_COUNT      64          ; v[0..60] (rsrc1=0xe00f0003)
%elif BANK_OPT != 0 && DSWAIT != 0
    %define VGPR_COUNT      96          ; v[0..60] + v[64..71] scales + v[72..87] B2/B3 (rsrc1=0xe00f0005)
%else
    %define VGPR_COUNT      80          ; rsrc1=0xe00f0004
%endif

%if BANK_OPT == 0 && DSWAIT != 0
    %define B2_VREG         64
    %define B3_VREG         72
%else
    %define B2_VREG         72
    %define B3_VREG         80
%endif

%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 4352 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 8704 B
%define OPS_PER_STAGE       1

%if BANK_OPT == 0
    %define WS_PRELOAD_OFF      (2 * W_STAGE_BYTES)             ; 17408 B
    %define WS_PRE_ROW_STRIDE   128
    %define WS_PRE_SUB_BYTES    (16 * 128)                      ; 2048 B
    %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)           ; 4096 B
    %define WS_PRE_D1_DW0       TDM_WS_D1_DW0
    %define WAVE_LDS_BYTES      (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES) ; 21504 B -> 43008 B/WG
%elif BANK_OPT == 1
    %define WS_PRELOAD_OFF      (2 * W_STAGE_BYTES)             ; 17408 B
    ; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3) -> 144B row stride
    ; 144B = 36 dwords = 4 mod 32 banks -> ds_load_b128 across 8-lane quarter-waves hits ALL 32 banks (0 conflicts!)
    %define WS_PRE_ROW_STRIDE   144
    %define WS_PRE_SUB_BYTES    (16 * 144)                      ; 2304 B
    %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 144)           ; 4608 B
    %define WS_PRE_D1_DW0       0x07100000
    %define WAVE_LDS_BYTES      (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES) ; 22016 B -> 44032 B/WG
%elif BANK_OPT == 2
    ; Zero scale LDS: 2 * 2 * 32 * 272 = 34816 B/WG (34 KiB -> 9 WGs/CU!)
    %define WAVE_LDS_BYTES      (2 * W_STAGE_BYTES)             ; 17408 B -> 34816 B/WG
%else
    %error "BANK_OPT must be 0, 1, or 2"
%endif

%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)

; Persistent SGPRs (all < 96, untouched by K-loop)
; s[64:71] = async w_table[slot, 0..7]
; s[72:79] = async w_table[slot, 8..15]
%define S_ACT_LO            80
%define S_ACT_HI            81
%define S_N_ACT             82
%define S_WTAB_OFF          83
%define S_VALID_M           84

; ============================================================================
; Verified GFX1250 ISA Macros
; ============================================================================

%macro G1250_S_ADD_NC_U64 3          ; sdst (even), ssrc0 (even), ssrc1 (even or inline imm)
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_PERMLANE16_SWAP_B32 2 ; vdst (vgpr), vsrc (vgpr)
    dd (0x7E009300 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; TDM & Prefetch Helper Macros
; ============================================================================

%macro ISSUE_TDM_STAGE 1 ; stage_idx (0 or 1)
    R4_S_MOV_B32         33, (56 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
%if USE_ADD64 != 0
    G1250_S_ADD_NC_U64   34, 34, 62
%else
    R4_S_ADD_CO_U32      34, 34, 62
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endif
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
%if USE_ADD64 != 0
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
    G1250_S_ADD_NC_U64   8,  8, R_IMM(4)
%else
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endif
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 0
    R4_GLOBAL_LOAD_B128  56, 3, 6, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8, 0
%if USE_ADD64 != 0
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
    G1250_S_ADD_NC_U64   8,  8, R_IMM(4)
%else
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endif
%endmacro

%if BANK_OPT == 2
; Packed deduplicated VGPR B-scale load: v6 = (tid & 31) * 128
;   Lanes  0..15 load subtile 0 (n_base + 0..15,  kh=0..3 = 16 B)
;   Lanes 16..31 load subtile 1 (n_base + 16..31, kh=0..3 = 16 B)
;   ONLY 1 x global_load_b128 per K=512 stage (= 8 loads total across K=4096!)
%macro PREFETCH_SC_PACKED 1 ; base_vreg (64 or 68)
    R4_GLOBAL_LOAD_B128  (%1), 6, 12, 0
%if USE_ADD64 != 0
    G1250_S_ADD_NC_U64   12, 12, R_IMM(16)
%else
    R4_S_ADD_CO_U32      12, 12, R_IMM(16)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
%endif
%endmacro
%endif

; ============================================================================
; Stage Consumption Macros (all combinations of BANK_OPT={0,1,2} x DSWAIT={0,1})
; ============================================================================

%if BANK_OPT == 0 && DSWAIT == 0
; --- Case A: Exact v12 baseline (64 x 16-way bank-conflicting ds_load_b32, 64 x s_wait_dscnt) ---
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5
    %define _WS0         0
    %define _WS1         WS_PRE_SUB_BYTES

    ; --- kh = 0 ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WS0

    PREFETCH_A_KH1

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

    ; --- kh = 1 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 4)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 34

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B32       34, 8, (_WS0 + 8)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35

    ; --- kh = 2 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 8)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208
    R4_DS_LOAD_B32       34, 8, (_WS0 + 12)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 208)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 12)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 34

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

%elif BANK_OPT == 1 && DSWAIT == 0
; --- Case B: Zero-bank-conflict LDS WS_PAD=1 (144B) + packed 8 x ds_load_b128 (0 conflicts!) ---
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    ; --- kh = 0: Load ALL 4 kh scales for BOTH subtiles in 1 bank-conflict-free ds_load_b128! ---
    R4_DS_LOAD_B128      64, 8, 0                   ; v[64:67] = [Ws_sub0 (0..15) | Ws_sub1 (16..31)]
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      2                          ; Ws(1) + W_sub0(2) done; W_sub1(2) in flight
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        64, R_VSRC(64), R_VSRC(64), 23
    R4_V_MOV_B32_E32     35, R_VSRC(64)
    G1250_V_PERMLANE16_SWAP_B32 64, 35              ; v64=[Ws0|Ws0], v35=[Ws1|Ws1]
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 64

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 1 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        65, R_VSRC(65), R_VSRC(65), 23
    R4_V_MOV_B32_E32     35, R_VSRC(65)
    G1250_V_PERMLANE16_SWAP_B32 65, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 65

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35

    ; --- kh = 2 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        66, R_VSRC(66), R_VSRC(66), 23
    R4_V_MOV_B32_E32     35, R_VSRC(66)
    G1250_V_PERMLANE16_SWAP_B32 66, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 66

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        67, R_VSRC(67), R_VSRC(67), 23
    R4_V_MOV_B32_E32     35, R_VSRC(67)
    G1250_V_PERMLANE16_SWAP_B32 67, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 67

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

%elif BANK_OPT == 2 && DSWAIT == 0
; --- Case C: Packed dedup VGPR 8 x global_load_b128 (0 ds_load_b32, 0 bank conflicts, 34816 B LDS) ---
%macro CONSUME_TDM_STAGE_VGPR 4 ; stage_idx, reissue_flag, sc_cur, prefetch_next_sc
    %if (%3) == 64
        %define _SC_NXT  68
    %else
        %define _SC_NXT  64
    %endif
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    ; --- kh = 0 ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1
%if (%4) != 0
    PREFETCH_SC_PACKED   _SC_NXT                    ; 1 x global_load_b128 into disjoint bank
%endif

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4                          ; drain [SC_cur?]+A_kh0; keep A_kh1(3)+SC_nxt(1)
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        ((%3) + 0), R_VSRC((%3) + 0), R_VSRC((%3) + 0), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 0)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 0), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 0)

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 1 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4                          ; drain A_kh1; keep SC_nxt(1)+A_kh2(3)
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        ((%3) + 1), R_VSRC((%3) + 1), R_VSRC((%3) + 1), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 1)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 1), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, ((%3) + 1)

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35

    ; --- kh = 2 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3                          ; drain [SC_nxt(1)?]+A_kh2(3); keep A_kh3(3)
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        ((%3) + 2), R_VSRC((%3) + 2), R_VSRC((%3) + 2), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 2)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 2), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 2)

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3 ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        ((%3) + 3), R_VSRC((%3) + 3), R_VSRC((%3) + 3), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 3)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 3), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, ((%3) + 3)

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

%elif BANK_OPT == 0 && DSWAIT != 0
; --- Case D: 4-buffer batched DS (64 -> 32 s_wait_dscnt, -50%) + baseline LDS scales ---
;   Even kh (0,2): B0=v[18:25], B1=v[26:33], Ws=v34,v35
;   Odd  kh (1,3): B2=v[64:71], B3=v[72:79], Ws=v62,v63
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5
    %define _WS0         0
    %define _WS1         WS_PRE_SUB_BYTES

    ; --- kh = 0: Issue kh=0 (6 DS) + kh=1 (6 DS) ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WS0
    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, _WS1

    PREFETCH_A_KH1

    R4_DS_LOAD_B128      B2_VREG,       7, 64
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 80
    R4_DS_LOAD_B32       62, 8, (_WS0 + 4)
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       63, 8, (_WS1 + 4)

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      6                          ; kh=0 (6) done; kh=1 (6) in flight!
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 1: Issue kh=2 (6 DS), consume kh=1 ---
    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B32       34, 8, (_WS0 + 8)
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 8)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      6                          ; kh=1 (6) done; kh=2 (6) in flight!
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, 62
    R4_V_PERM_B32        63, R_VSRC(63), R_VSRC(63), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 63

    ; --- kh = 2: Issue kh=3 (6 DS), consume kh=2 ---
    R4_DS_LOAD_B128      B2_VREG,       7, 192
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 208
    R4_DS_LOAD_B32       62, 8, (_WS0 + 12)
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 208)
    R4_DS_LOAD_B32       63, 8, (_WS1 + 12)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      6                          ; kh=2 (6) done; kh=3 (6) in flight!
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3: Drain ALL DS, reissue TDM early (before BOTH WMMAs!), consume kh=3 ---
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0                          ; ALL stage DS reads DONE!
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, 62
    R4_V_PERM_B32        63, R_VSRC(63), R_VSRC(63), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 63
%endmacro

%elif BANK_OPT == 1 && DSWAIT != 0
; --- Case E: Zero-bank-conflict LDS 8 x ds_load_b128 + 4-buffer batched DS (32 waits!) ---
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    ; --- kh = 0: 1 x Ws b128 + 4 x W_kh0 + 4 x W_kh1 ---
    R4_DS_LOAD_B128      64, 8, 0
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)

    PREFETCH_A_KH1

    R4_DS_LOAD_B128      B2_VREG,       7, 64
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 80
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4                          ; Ws(1) + kh=0(4) done; kh=1(4) in flight!
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        64, R_VSRC(64), R_VSRC(64), 23
    R4_V_MOV_B32_E32     35, R_VSRC(64)
    G1250_V_PERMLANE16_SWAP_B32 64, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 64
    R4_V_PERM_B32        65, R_VSRC(65), R_VSRC(65), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 1 ---
    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_MOV_B32_E32     35, R_VSRC(65)
    G1250_V_PERMLANE16_SWAP_B32 65, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, 65
    R4_V_PERM_B32        66, R_VSRC(66), R_VSRC(66), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 35

    ; --- kh = 2 ---
    R4_DS_LOAD_B128      B2_VREG,       7, 192
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 208
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 208)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_MOV_B32_E32     35, R_VSRC(66)
    G1250_V_PERMLANE16_SWAP_B32 66, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 66
    R4_V_PERM_B32        67, R_VSRC(67), R_VSRC(67), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3 ---
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_MOV_B32_E32     35, R_VSRC(67)
    G1250_V_PERMLANE16_SWAP_B32 67, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, 67
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 35
%endmacro

%else ; BANK_OPT == 2 && DSWAIT != 0
; --- Case F: Packed dedup VGPR 8 x global_load_b128 + 4-buffer batched DS (32 waits, 34816 B LDS!) ---
%macro CONSUME_TDM_STAGE_VGPR 4 ; stage_idx, reissue_flag, sc_cur, prefetch_next_sc
    %if (%3) == 64
        %define _SC_NXT  68
    %else
        %define _SC_NXT  64
    %endif
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    ; --- kh = 0 ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)

    PREFETCH_A_KH1
%if (%4) != 0
    PREFETCH_SC_PACKED   _SC_NXT
%endif

    R4_DS_LOAD_B128      B2_VREG,       7, 64
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 80
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 80)

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        ((%3) + 0), R_VSRC((%3) + 0), R_VSRC((%3) + 0), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 0)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 0), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 0)
    R4_V_PERM_B32        ((%3) + 1), R_VSRC((%3) + 1), R_VSRC((%3) + 1), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 1 ---
    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH0

%if (%4) != 0
    R4_S_WAIT_LOADCNT    4
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 1)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 1), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, ((%3) + 1)
    R4_V_PERM_B32        ((%3) + 2), R_VSRC((%3) + 2), R_VSRC((%3) + 2), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 35

    ; --- kh = 2 ---
    R4_DS_LOAD_B128      B2_VREG,       7, 192
    R4_DS_LOAD_B128      (B2_VREG + 4), 7, 208
    R4_DS_LOAD_B128      B3_VREG,       7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      (B3_VREG + 4), 7, (W_SUBTILE_BYTES + 208)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      4
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 2)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 2), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 2)
    R4_V_PERM_B32        ((%3) + 3), R_VSRC((%3) + 3), R_VSRC((%3) + 3), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; --- kh = 3 ---
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_MOV_B32_E32     35, R_VSRC((%3) + 3)
    G1250_V_PERMLANE16_SWAP_B32 ((%3) + 3), 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, B2_VREG, 36, 60, ((%3) + 3)
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, B3_VREG, 44, 60, 35
%endmacro
%endif

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B64        32, 0, 80
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B32        S_N_ACT, 32, 0
    R4_S_BRANCH          .persist_iter

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:
    R4_S_MOV_B32_LIT     25, 4096
    R4_S_CMP_EQ_U32      18, 25
    R4_S_CBRANCH_SCC0    .invalid_shape
    R4_S_LSHR_B32        25, 23, R_IMM(31)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fixed_shape
.invalid_shape:
    R4_S_WAIT_KMCNT      0
    R4_S_ENDPGM
.fixed_shape:

    R4_S_LSHR_B32        25, 2, R_IMM(6)            ; s25 = slot
    R4_S_AND_B32         26, 2, R_IMM(63)           ; s26 = n_tile (0..63)

%if USE_ADD64 != 0
    R4_S_LSHL_B32        28, 25, R_IMM(2)
    R4_S_MOV_B32         29, R_IMM(0)
    G1250_S_ADD_NC_U64   14, 14, 28
%else
    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
%endif
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    R4_S_LSHR_B32        S_VALID_M, 28, R_IMM(8)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 16
.valid_m_ok:
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         28, 28, 29

    R4_S_LSHR_B32        3, 23, R_IMM(31)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_AND_B32         S_WTAB_OFF, 23, 40
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 25
    R4_S_ADD_CO_U32      32, 32, S_WTAB_OFF
%if USE_ADD64 != 0
    R4_S_MOV_B32         33, R_IMM(0)
    G1250_S_ADD_NC_U64   14, 14, 32
%else
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
%endif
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

%if USE_ADD64 != 0
    R4_S_MUL_I32         30, 16, 17
    R4_S_SUB_CO_U32      31, R_IMM(2), 3
    R4_S_LSHL_B32        30, 30, 31
    R4_S_MUL_I32         30, 30, 25
    R4_S_MOV_B32         31, R_IMM(0)
    G1250_S_ADD_NC_U64   4, 4, 30

    R4_S_MUL_I32         30, 25, 19
    G1250_S_ADD_NC_U64   6, 6, 30

    R4_S_MUL_I32         30, 25, 20
    G1250_S_ADD_NC_U64   8, 8, 30

    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

    R4_S_MOV_B32         33, R_IMM(0)
    R4_S_MUL_I32         32, 28, 21
    G1250_S_ADD_NC_U64   10, 10, 32
    R4_S_MUL_I32         32, 27, 30
    G1250_S_ADD_NC_U64   10, 10, 32

    R4_S_MUL_I32         32, 28, 22
    G1250_S_ADD_NC_U64   12, 12, 32
    R4_S_MUL_I32         32, 27, 31
    G1250_S_ADD_NC_U64   12, 12, 32
%else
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
%endif

    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62

    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

%if BANK_OPT != 2
    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 56
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63
%endif

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

%if BANK_OPT != 2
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

%if HOIST_TDM != 0
    ; Hoist Stage 0 & Stage 1 TDMs BEFORE vector offset setup (max queued = 3 for LDS scales, 2 for VGPR!)
    R4_S_MOV_B32_LIT     62, K_STAGE_W_BYTES
%if USE_ADD64 != 0
    R4_S_MOV_B32         63, R_IMM(0)
%endif
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
%if BANK_OPT == 2
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 6             ; v6 = (tid & 31) * 128
    PREFETCH_SC_PACKED   64                         ; SC[0] (1 x b128) overlapped with offset setup!
%endif
    ; Use s61 as scratch to preserve s[62:63] = {256, 0}!
    R4_S_SUB_CO_U32      61, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     9, 61
    R4_V_CMP_LT_U32_E32  61, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     61, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 61
%if BANK_OPT == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
%elif BANK_OPT == 1
    R4_V_AND_B32_E32     8, R_IMM(31), 0
    R4_S_MOV_B32_LIT     61, WS_PRE_ROW_STRIDE
    R4_V_MUL_LO_U32      8, R_VSRC(8), 61
    R4_V_ADD_NC_U32_E32  8, 37, 8
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     23, 0x03010200
    R4_S_LSHR_B32        24, 18, R_IMM(K_STAGE_SHIFT)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
%else
    R4_S_SUB_CO_U32      62, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
%if BANK_OPT == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
%elif BANK_OPT == 1
    R4_V_AND_B32_E32     8, R_IMM(31), 0
    R4_S_MOV_B32_LIT     62, WS_PRE_ROW_STRIDE
    R4_V_MUL_LO_U32      8, R_VSRC(8), 62
    R4_V_ADD_NC_U32_E32  8, 37, 8
%elif BANK_OPT == 2
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 6             ; v6 = (tid & 31) * 128
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     62, K_STAGE_W_BYTES
%if USE_ADD64 != 0
    R4_S_MOV_B32         63, R_IMM(0)
%endif
    R4_S_MOV_B32_LIT     23, 0x03010200

    R4_S_LSHR_B32        24, 18, R_IMM(K_STAGE_SHIFT)
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
%if BANK_OPT == 2
    PREFETCH_SC_PACKED   64
%endif
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
%endif ; HOIST_TDM

    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

; ============================================================================
; Main K-Loop (K=4096 -> 8 stages of TILE_K=512 = 2 prefill + 3*2 main + 2 tail)
; ============================================================================
.k_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if BANK_OPT == 2
    CONSUME_TDM_STAGE_VGPR 0, 1, 64, 1
%else
    CONSUME_TDM_STAGE    0, 1
%endif

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if BANK_OPT == 2
    CONSUME_TDM_STAGE_VGPR 1, 1, 68, 1
%else
    CONSUME_TDM_STAGE    1, 1
%endif

    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if BANK_OPT == 2
    CONSUME_TDM_STAGE_VGPR 0, 0, 64, 1
%else
    CONSUME_TDM_STAGE    0, 0
%endif
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
%if BANK_OPT == 2
    CONSUME_TDM_STAGE_VGPR 1, 0, 68, 0
%else
    CONSUME_TDM_STAGE    1, 0
%endif

; ============================================================================
; Epilogue (exact v12 baseline or EP_FAST=1)
; ============================================================================
.k_done:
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

%if EP_FAST != 0
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ep_multi
    R4_S_AND_B32         38, 14, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ep_done
    R4_S_ADD_CO_U32      38, 27, R_IMM(32)
    R4_S_CMP_GE_U32      17, 38
    R4_S_CBRANCH_SCC0    .ep_multi
    R4_S_MOV_B32_LIT     38, 0x0000FFFF
    R4_S_AND_SAVEEXEC_B32 37, 38
    R4_V_ADD_NC_U32_E32  11, 27, 1
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 11
    R4_GLOBAL_STORE_B32  13, 36, 4, 0
    R4_GLOBAL_STORE_B32  13, 44, 4, 64
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_BRANCH          .ep_done
.ep_multi:
%endif

    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_MOV_B32_E32     14, 14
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
            R4_V_CMP_GT_U32_E32  S_VALID_M, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
%if EP_FAST != 0
            R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]
%else
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
%endif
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
.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(6)
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
