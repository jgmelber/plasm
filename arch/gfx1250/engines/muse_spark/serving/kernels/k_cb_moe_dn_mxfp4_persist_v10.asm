; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_moe_dn_mxfp4_persist_v10.asm
; Bit-exact v10 optimizations over locked v9 DN (de8391ef, dn_tk512_s2_fe)
; Fixed-K=4096 TP4 M16 down_proj MXFP4 Kernel (FP32 output)
;
; Compile-time parameters (-D...):
;   STAGES       : 2 (default for TK512)
;   TILE_K       : 512 (default)
;   WAVES_PER_WG : 2 (N_TILE=64 under MS_SPX_TP4)
;   SCALE_MODE   : 2 (Full-K LDS scale preload) or 3 (VGPR global_load_b128 bypass, 0 scale LDS)
;   WS_PAD       : 0 (128B/row, 16-way bank conflict) or 1 (144B/row, 0x07100000 TDM pad)
;   PERSIST_WGS  : 1024 (16 slots/pass) or 1280 (20 slots/pass, 5 WGs/CU)
;   FE_OPT       : 1 (parallel meta/local_e read)
;   EP_FAST      : 0 (v9 baseline epilogue) or 1 (S_VALID_M==1 fast-path + multi-row early break)
;   HOIST_TDM    : 0 (v9 baseline prologue) or 1 (hoist TDM setup & Stage 0/1 issue before offset setup)
;   USE_ADD64    : 0 (v9 paired carry-adds) or 1 (native gfx1250 s_add_nc_u64)
;
; Baseline identity check:
;   SCALE_MODE=2, WS_PAD=0, PERSIST_WGS=1024, FE_OPT=1, EP_FAST=0, HOIST_TDM=0, USE_ADD64=0
;   reproduces locked v9 de8391ef byte-for-byte.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef WAVES_PER_WG
%ifdef MS_SPX_TP4
%define WAVES_PER_WG    2
%else
%define WAVES_PER_WG    4
%endif
%endif

%ifndef STAGES
%define STAGES          2
%endif

%ifndef TILE_K
%define TILE_K          512
%endif

%ifndef SCALE_MODE
%define SCALE_MODE      2
%endif

%ifndef WS_PAD
%define WS_PAD          0
%endif

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef TDM_SCALE_FLAGS
%define TDM_SCALE_FLAGS TDM_FLAG_DEFAULT
%endif

%ifndef PERSIST_WGS
%ifdef MS_SPX_TP4
%define PERSIST_WGS     1024
%else
%define PERSIST_WGS     384
%endif
%endif

%ifndef FE_OPT
%define FE_OPT          1
%endif

%ifndef EP_FAST
%define EP_FAST         0
%endif

%ifndef HOIST_TDM
%define HOIST_TDM       0
%endif

%ifndef USE_ADD64
%define USE_ADD64       0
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

%if STAGES != 2
    %error "v10 DN kernel specializes STAGES=2"
%endif

%if TILE_K != 512
    %error "v10 DN kernel specializes TILE_K=512"
%endif

%if SCALE_MODE != 2 && SCALE_MODE != 3
    %error "SCALE_MODE must be 2 (LDS preload) or 3 (VGPR b128 bypass)"
%endif

%define K_STAGE_W_BYTES     256
%define K_STAGE_SHIFT       9
%define W_LDS_ROW_STRIDE    272
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3) -> 272B row stride (0 bank conflicts!)
%define TDM_W_D1_DW0        0x07500000

%define SUBTILES            2           ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5

%if SCALE_MODE == 3
    %define VGPR_COUNT      80          ; v[0..60] + v[64..79] double-buffered B-scales (rsrc1 g16=80)
%else
    %define VGPR_COUNT      64          ; v[0..60] (rsrc1 g16=64)
%endif

%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 4352 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 8704 B
%define TDM_WS_D1_DW0       0x00000000

%if SCALE_MODE == 2
    %define WS_PRELOAD_OFF  (STAGES * W_STAGE_BYTES)            ; 17408 B
    %if WS_PAD == 0
        %define WS_PRE_ROW_STRIDE   128
        %define WS_PRE_SUB_BYTES    (16 * 128)                  ; 2048 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)       ; 4096 B
        %define WS_PRE_D1_DW0       TDM_WS_D1_DW0
    %else
        ; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3) -> 144B row stride
        %define WS_PRE_ROW_STRIDE   144
        %define WS_PRE_SUB_BYTES    (16 * 144)                  ; 2304 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 144)       ; 4608 B
        %define WS_PRE_D1_DW0       0x07100000
    %endif
    %define WAVE_LDS_BYTES  (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES) ; 21504 B (WS_PAD=0) or 22016 B (WS_PAD=1)
    %define OPS_PER_STAGE   1
%else ; SCALE_MODE == 3 (0 scale LDS: 2 * 2 * 32 * 272 = 34,816 B = 34 KiB -> 9 WGs/CU!)
    %define WAVE_LDS_BYTES  (STAGES * W_STAGE_BYTES)            ; 17408 B
    %define OPS_PER_STAGE   1
%endif

%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)

; Async w_table & persistent compaction SGPRs (all < 96, untouched by K-loop!)
; s[64:71] = async w_table[slot, 0..7]
; s[72:79] = async w_table[slot, 8..15]
%define S_ACT_LO            80
%define S_ACT_HI            81
%define S_N_ACT             82
%define S_WTAB_OFF          83
%define S_VALID_M           84

; ============================================================================
; Native GFX1250 SOP2 s_add_nc_u64 (verified via llvm-mc --mcpu=gfx1250)
;   s_add_nc_u64 s[sdst:sdst+1], s[ssrc0:ssrc0+1], ssrc1 (op=0x53 -> 0xA9800000)
; ============================================================================
%macro G1250_S_ADD_NC_U64 3 ; sdst_even, ssrc0_even, ssrc1 (even SGPR pair or inline imm)
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
%if USE_ADD64 != 0
    ; s[62:63] = {K_STAGE_W_BYTES, 0} -> exact 64-bit add, preserves 0x80000000 TDM type bit in s35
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

%if SCALE_MODE == 3
; Load 16 B-scale bytes (full K=512 stage) per subtile into 8 VGPRs:
;   v[base+0 : base+3] = subtile 0 (n_base + lane_row,    kh=0..3)
;   v[base+4 : base+7] = subtile 1 (n_base + 16+lane_row, kh=0..3)
; Requires K == 4096 (enforced at .fixed_shape), so 16 * (K / 32) == 2048.
%macro PREFETCH_SC_BANK 1 ; base_vreg (64 for even stages, 72 for odd stages)
    R4_GLOBAL_LOAD_B128  ((%1) + 0), 6, 12, 0
    R4_GLOBAL_LOAD_B128  ((%1) + 4), 6, 12, 2048
%if USE_ADD64 != 0
    G1250_S_ADD_NC_U64   12, 12, R_IMM(16)
%else
    R4_S_ADD_CO_U32      12, 12, R_IMM(16)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
%endif
%endmacro
%endif

%if SCALE_MODE == 2
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5
    %define _WS0         0
    %define _WS1         WS_PRE_SUB_BYTES

    ; --- kh = 0 (bytes 0..63, scale +0) using Bank 0 (v[10..17], v9) ---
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

    ; --- kh = 1 (bytes 64..127, scale +4) using Bank 1 (v[52..59], v60) ---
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

    ; --- kh = 2 (bytes 128..191, scale +8) using Bank 0 (v[10..17], v9) ---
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

    ; --- kh = 3 (bytes 192..255, scale +12) using Bank 1 (v[52..59], v60) ---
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

%else ; SCALE_MODE == 3 (double-buffered VGPR global_load_b128 B-scales v[64:79], 0 scale LDS)
%macro CONSUME_TDM_STAGE_VGPRSC 4 ; stage_idx, reissue_flag, sc_cur_vreg, prefetch_next_sc
    %if (%3) == 64
        %define _SC_NXT  72
    %else
        %define _SC_NXT  64
    %endif
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5

    ; --- kh = 0 (bytes 0..63): A bank0 v[10..17]/v9, Scale v[sc_cur+0] & v[sc_cur+4] ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1
%if (%4) != 0
    PREFETCH_SC_BANK     _SC_NXT
%endif

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)

%if (%4) != 0
    R4_S_WAIT_LOADCNT    5              ; drain [SC_cur if stage0] + A_kh0; keep A_kh1(3) + SC_nxt(2) in flight
%else
    R4_S_WAIT_LOADCNT    3              ; drain A_kh0; keep A_kh1(3) in flight
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        ((%3) + 0), R_VSRC((%3) + 0), R_VSRC((%3) + 0), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 0)

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%3) + 4), R_VSRC((%3) + 4), R_VSRC((%3) + 4), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, ((%3) + 4)

    ; --- kh = 1 (bytes 64..127): A bank1 v[52..59]/v60, Scale v[sc_cur+1] & v[sc_cur+5] ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0

%if (%4) != 0
    R4_S_WAIT_LOADCNT    5              ; drain A_kh1; keep SC_nxt(2) + A_kh2(3) in flight
%else
    R4_S_WAIT_LOADCNT    3              ; drain A_kh1; keep A_kh2(3) in flight
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        ((%3) + 1), R_VSRC((%3) + 1), R_VSRC((%3) + 1), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, ((%3) + 1)

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%3) + 5), R_VSRC((%3) + 5), R_VSRC((%3) + 5), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, ((%3) + 5)

    ; --- kh = 2 (bytes 128..191): A bank0 v[10..17]/v9, Scale v[sc_cur+2] & v[sc_cur+6] ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3              ; drain [SC_nxt(2) if prefetch] + A_kh2(3); keep A_kh3(3) in flight
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        ((%3) + 2), R_VSRC((%3) + 2), R_VSRC((%3) + 2), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, ((%3) + 2)

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%3) + 6), R_VSRC((%3) + 6), R_VSRC((%3) + 6), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, ((%3) + 6)

    ; --- kh = 3 (bytes 192..255): A bank1 v[52..59]/v60, Scale v[sc_cur+3] & v[sc_cur+7] ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_LOADCNT    0              ; drain A_kh3(3) -> loadcnt == 0 entering next stage!
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        ((%3) + 3), R_VSRC((%3) + 3), R_VSRC((%3) + 3), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, ((%3) + 3)

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_PERM_B32        ((%3) + 7), R_VSRC((%3) + 7), R_VSRC((%3) + 7), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, ((%3) + 7)
%endmacro
%endif

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    ; Load meta_ptr (+0x50) -> S_N_ACT = meta[0] ONCE at entry!
%if FE_OPT != 0
    ; Private TP4 M16 only. Every launch must supply a valid, padded
    ; tile_local_e array for all initial slots, including n_act=0.
    R4_S_LOAD_B64        32, 0, 80
    ; Load all 80B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B32        S_N_ACT, 32, 0
    R4_S_BRANCH          .persist_iter
%else
    R4_S_LOAD_B64        24, 0, 80
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        S_N_ACT, 24, 0
    ; Load all 80B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM
%endif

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
%if FE_OPT != 0
    R4_S_WAIT_KMCNT      0
%endif
    R4_S_ENDPGM
.fixed_shape:

%if N_TILE == 64
    ; O(1) decompose for N=4096, N_TILE=64 -> n_tiles_N=64
    R4_S_LSHR_B32        25, 2, R_IMM(6)            ; s25 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         26, 2, R_IMM(63)           ; s26 = n_tile (0..63)
%else
    ; O(1) decompose for N=4096, N_TILE=128 -> n_tiles_N=32
    R4_S_LSHR_B32        25, 2, R_IMM(5)            ; s25 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         26, 2, R_IMM(31)           ; s26 = n_tile (0..31)
%endif

%if FE_OPT == 0
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:
%endif

    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0
%if FE_OPT != 0
    ; Inactive slots exit without consuming the load or issuing token/weight reads.
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:
%endif

    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack optional valid_rows (bits 8..15) and local_e (bits 0..7); default valid=M_TILE (16) if 0!
    R4_S_LSHR_B32        S_VALID_M, 28, R_IMM(8)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 16
.valid_m_ok:
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         28, 28, 29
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
%if HOIST_TDM == 0
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half
%endif

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

%if HOIST_TDM != 0
    ; ========================================================================
    ; HOIST_TDM=1: Compute W/Ws ptrs, build TDM descriptors, and fire initial
    ; TDM stage(s) IMMEDIATELY before c/a/as ptr advances & lane offset setup!
    ; Per-wave in-flight TDM count: 3 (SCALE_MODE=2) or 2 (SCALE_MODE=3) <= cap 3.
    ; ========================================================================
    R4_S_LSHR_B32        30, 18, R_IMM(1)           ; s30 = K / 2 = 2048
    R4_S_LSHR_B32        31, 18, R_IMM(5)           ; s31 = K / 32 = 128

%if USE_ADD64 != 0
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
    R4_S_MUL_I32         56, 29, 62                 ; s56 = stage0_lds (s29 dead after this!)
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62                 ; s57 = stage1_lds

    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

%if SCALE_MODE == 2
    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32_LIT     29, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 56, 29                 ; s37 = ws_lds_base
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63

    R4_S_MOV_B32_LIT     48, WS_PRE_D1_DW0
    R4_S_LSHL_B32        49, 31, R_IMM(16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; 1st TDM in FIFO order: full-K B-scale preload (must precede Stage 0 for s_wait_tensorcnt 1!)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS
%endif

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Prepare s[62:63] = {K_STAGE_W_BYTES, 0} and fire Stages 0 & 1 IMMEDIATELY!
    R4_S_MOV_B32_LIT     62, K_STAGE_W_BYTES
%if USE_ADD64 != 0
    R4_S_MOV_B32         63, R_IMM(0)
%endif
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1

    ; Overlapped with HBM4 TDM fetches: advance c/a/as pointers (using s[60:61], preserving s30/s31/s62/s63!)
    R4_S_MUL_I32         60, 16, 17
    R4_S_SUB_CO_U32      61, R_IMM(2), 3
    R4_S_LSHL_B32        60, 60, 61
    R4_S_MUL_I32         60, 60, 25
%if USE_ADD64 != 0
    R4_S_MOV_B32         61, R_IMM(0)
    G1250_S_ADD_NC_U64   4, 4, 60

    R4_S_MUL_I32         60, 25, 19
    G1250_S_ADD_NC_U64   6, 6, 60

    R4_S_MUL_I32         60, 25, 20
    G1250_S_ADD_NC_U64   8, 8, 60
%else
    R4_S_ADD_CO_U32      4, 4, 60
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         60, 25, 19
    R4_S_ADD_CO_U32      6, 6, 60
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         60, 25, 20
    R4_S_ADD_CO_U32      8, 8, 60
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%endif

    ; Overlapped with HBM4 TDM fetches: per-lane indices & offsets (using s29 as temp, preserving s62/s63!)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    R4_S_SUB_CO_U32      29, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     9, 29
    R4_V_CMP_LT_U32_E32  29, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     29, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 29
%if SCALE_MODE == 2
    %if WS_PAD == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %else
    R4_S_MOV_B32_LIT     29, WS_PRE_ROW_STRIDE      ; 144 B/row (NOT W_LDS_ROW_STRIDE=272!)
    R4_V_MUL_LO_U32      8, R_VSRC(1), 29
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %endif
%else ; SCALE_MODE == 3
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 1             ; v6 = lane_row * 128 (gmem B-scale row offset)
    PREFETCH_SC_BANK     64                         ; issue Stage 0 B-scale b128 loads before zeroing accs!
%endif
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     23, 0x03010200
    R4_S_LSHR_B32        24, 18, R_IMM(K_STAGE_SHIFT)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)

%else ; HOIST_TDM == 0 (exact v9 baseline prologue order)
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

    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

%if SCALE_MODE == 2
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

%if SCALE_MODE == 2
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
%if SCALE_MODE == 2
    %if WS_PAD == 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %else
    R4_S_MOV_B32_LIT     62, WS_PRE_ROW_STRIDE
    R4_V_MUL_LO_U32      8, R_VSRC(1), 62
    R4_V_ADD_NC_U32_E32  8, 37, 8
    %endif
%else
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 1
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
%if SCALE_MODE == 3
    PREFETCH_SC_BANK     64
%endif
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
%endif

    ; ========================================================================
    ; Zero 16 F32 accumulators while initial TDM (+ SC_BANK0) are in flight
    ; ========================================================================
%ifndef MS_SPX_TP4
    %error "short K kernel requires TP4"
%endif
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 2-Stage TDM Async DMA K-Loop (TILE_K=512, K=4096 -> 8 = 2 + 3*2 + 0)
    ; ========================================================================
.k_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 0, 1, 64, 1
%else
    CONSUME_TDM_STAGE    0, 1
%endif

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 1, 1, 72, 1
%else
    CONSUME_TDM_STAGE    1, 1
%endif

    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 0, 0, 64, 1
%else
    CONSUME_TDM_STAGE    0, 0
%endif
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
%if SCALE_MODE == 3
    CONSUME_TDM_STAGE_VGPRSC 1, 0, 72, 0
%else
    CONSUME_TDM_STAGE    1, 0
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

%if EP_FAST != 0
    ; ========================================================================
    ; Singleton Fast-Path (S_VALID_M == 1): 19 insns vs 133 insns in v9!
    ; Stores row 0 for both 16-col subtiles directly via EXEC = 0x0000FFFF.
    ; Falls back to .ep_multi if n_base + 32 > N (non-multiple-of-32 tail N).
    ; ========================================================================
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ep_multi
    R4_S_AND_B32         38, 14, R_IMM(1)           ; check active-token mask bit 0
    R4_S_CBRANCH_SCC0    .ep_done
    R4_S_ADD_CO_U32      38, 27, R_IMM(32)          ; s38 = n_base + 32
    R4_S_CMP_GE_U32      17, 38                     ; N >= n_base + 32?
    R4_S_CBRANCH_SCC0    .ep_multi
    R4_S_MOV_B32_LIT     38, 0x0000FFFF             ; lanes 0..15 (lane_half == 0 -> row 0)
    R4_S_AND_SAVEEXEC_B32 37, 38
    R4_V_ADD_NC_U32_E32  11, 27, 1                  ; v11 = n_base + lane_row
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 11           ; v13 = (n_base + lane_row) * 4
    R4_GLOBAL_STORE_B32  13, 36, 4, 0               ; C[0, n_base + 0..15]
    R4_GLOBAL_STORE_B32  13, 44, 4, 64              ; C[0, n_base + 16..31]
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_BRANCH          .ep_done
.ep_multi:
%endif

    ; ========================================================================
    ; Store 2 x (16x16) tiles to C_ptr[row, col] (F32 when s3==0)
    ; ========================================================================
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
            ; v12 increases monotonically (+1 per _i), so once all lanes >= S_VALID_M,
            ; every remaining _i' > _i is also inactive -> break straight to .skip_sub!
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
%if PERSIST_WGS > 0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    ; Use the same slot divisor as .persist_iter (4096 / N_TILE tasks per slot).
%if N_TILE == 64
    R4_S_LSHR_B32        4, 2, R_IMM(6)
%else
    R4_S_LSHR_B32        4, 2, R_IMM(5)
%endif
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
%else
    R4_S_ENDPGM
%endif
