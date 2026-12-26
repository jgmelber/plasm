; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_moe_gu_mxfp4_persist_tk_v10.asm
; Bit-Exact v10 GU Kernel Arms derived from locked v9 gu_tk512_s2_nocliff_fe (6a086b11)
;
; Compile-time parameters (-D...):
;   STAGES       : 2 (default), 3, or 4
;   TILE_K       : 256 (default) or 512
;   WAVES_PER_WG : 1 (N_TILE=32 under MS_SPX_TP4), 2 (N_TILE=64), 4 (N_TILE=128)
;   SCALE_MODE   : 2 (Full-K Scale Preload, default), 0, or 3 (VGPR bypass, 0 scale LDS)
;   WS_PAD       : 0 (128B/row, default) or 1
;   PERSIST_WGS  : 2560 (TP4 default)
;   FE_OPT       : 0 (default) or 1 (parallel meta/local_e read + early tok_id gather)
;   CUT1_EPI     : 0 (baseline 6a086b11 epilogue) or 1 (Zero-LDS SwiGLU+permlane16_swap+DPP quant+active-row trim)
;   CUT2_HOIST   : 0 (baseline 6a086b11 K-loop/prologue) or 1 (Hoist TDM 0/1 + global_load_b128 scales [112 VGPRs] + s_add_nc_u64)
;
; Parity invariant: CUT1_EPI=0, CUT2_HOIST=0 with STAGES=2, TILE_K=512, SCALE_MODE=3, FE_OPT=1
; assembles byte-for-byte identically to locked v9 6a086b11.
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

%ifndef CUT1_EPI
%define CUT1_EPI        0
%endif

%ifndef CUT2_HOIST
%define CUT2_HOIST      0
%endif

%if CUT2_HOIST != 0
    %if STAGES != 2 || TILE_K != 512 || SCALE_MODE != 3 || FE_OPT == 0
        %error "CUT2_HOIST=1 requires STAGES=2, TILE_K=512, SCALE_MODE=3, FE_OPT=1"
    %endif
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
    %if CUT2_HOIST != 0
        %define VGPR_COUNT  112         ; v[80:95] bank0 + v[96:111] bank1 (gran=6 -> 36w/CU >> 9w/CU LDS cap)
    %else
        %define VGPR_COUNT  96
    %endif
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
; Verified GFX1250 v10 ISA Macros (all verified via llvm-mc -mcpu=gfx1250)
; ============================================================================

; v_permlane16_swap_b32_e32 vdst, vsrc (VOP1 op=0x49, src0=256+vsrc)
; Exchanges odd 16-lane half of vdst (lanes 16..31) with even 16-lane half of vsrc (lanes 0..15).
%macro G1250_V_PERMLANE16_SWAP_B32 2 ; vdst (vgpr), vsrc (vgpr)
    dd (0x7E009300 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

; v_max_num_f32_dpp vdst, vsrc0, vsrc1, dpp_ctrl16 (VOP2 op=0x16 -> 0x2C, src0=0xFA)
%macro G1250_V_MAX_NUM_F32_DPP 4     ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; v_mov_b32_dpp vdst, vsrc0, dpp_ctrl16 (VOP1 op=0x01 -> 0x7E0002FA)
%macro G1250_V_MOV_B32_DPP 3         ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; v_lshl_or_b32 vdst, src0, src1, src2 (VOP3 op=0x256 -> 0xD656)
%macro G1250_V_LSHL_OR_B32 4         ; vdst, src0 (9-bit), src1 (9-bit), src2 (9-bit)
    dd (0xD6560000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; v_max_u32_e32 vdst, src0, vsrc1 (VOP2 op=0x14 -> 0x28)
%macro G1250_V_MAX_U32_E32 3         ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x14 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; v_subrev_nc_u32_e32 vdst, src0, vsrc1 (VOP2 op=0x27 -> 0x4E): vdst = vsrc1 - src0
%macro G1250_V_SUBREV_NC_U32_E32 3   ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x27 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; v_add_co_ci_u32_e32 vdst, vcc_lo, src0, vsrc1, vcc_lo (VOP2 op=0x20 -> 0x40)
%macro G1250_V_ADD_CO_CI_U32_E32 3   ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr)
    dd ((0x20 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; s_bitcmp0_b32 ssrc0, ssrc1 (SOPC op=0x0C): scc = ((ssrc0 & (1 << (ssrc1 & 31))) == 0)
%macro G1250_S_BITCMP0_B32 2         ; ssrc0 (value), ssrc1 (bit_idx)
    dd (0xBF0C0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; s_add_nc_u64 sdst, ssrc0, ssrc1 (SOP2 op=0x53 -> 0xA9800000)
; 64-bit SGPR operands must be even-aligned (s[2k:2k+1]); inline constants 0..64 zero-extend.
%macro G1250_S_ADD_NC_U64 3          ; sdst (even), ssrc0 (even), ssrc1 (even or inline imm)
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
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
%if CUT2_HOIST != 0
    G1250_S_ADD_NC_U64   34, 34, 66                 ; Wg_ptr += s[66:67] (K_STAGE_W_BYTES)
%else
    R4_S_ADD_CO_U32      34, 34, 67                 ; Wg_ptr_lo += K_STAGE_W_BYTES
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endif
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
%if CUT2_HOIST != 0
    G1250_S_ADD_NC_U64   58, 58, 66                 ; Wu_ptr += s[66:67] (K_STAGE_W_BYTES)
%else
    R4_S_ADD_CO_U32      58, 58, 67                 ; Wu_ptr_lo += K_STAGE_W_BYTES
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%endif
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
%if CUT2_HOIST != 0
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
%if CUT2_HOIST != 0
    G1250_S_ADD_NC_U64   8,  8,  R_IMM(64)
    G1250_S_ADD_NC_U64   10, 10, R_IMM(4)
%else
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endif
%endmacro

%if CUT2_HOIST != 0
%macro PREFETCH_SC_BANK_B128 1 ; base_vreg (80 for even stage, 96 for odd stage)
    ; Requires K == 4096 (enforced at .fixed_shape), so 16 * (K / 32) == 2048.
    ; Each global_load_b128 fetches all 4 K128 sub-steps (kh=0..3 = 16 B) at once!
    R4_GLOBAL_LOAD_B128  ((%1) + 0),  6, 14, 0      ; Wgs subtile 0: kh=0,1,2,3
    R4_GLOBAL_LOAD_B128  ((%1) + 4),  6, 18, 0      ; Wus subtile 0: kh=0,1,2,3
    R4_GLOBAL_LOAD_B128  ((%1) + 8),  6, 14, 2048   ; Wgs subtile 1: kh=0,1,2,3
    R4_GLOBAL_LOAD_B128  ((%1) + 12), 6, 18, 2048   ; Wus subtile 1: kh=0,1,2,3
    G1250_S_ADD_NC_U64   14, 14, R_IMM(16)
    G1250_S_ADD_NC_U64   18, 18, R_IMM(16)
%endmacro
%else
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
%endif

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

%elif CUT2_HOIST != 0 ; TILE_K == 512, SCALE_MODE == 3, CUT2_HOIST == 1 (32 x global_load_b128 double-buffered v[80:95] / v[96:111])
%macro CONSUME_TDM_STAGE_VGPRSC_B128 6 ; stage_idx, wu_wait_cnt, reissue_flag, sc_cur, sc_nxt, prefetch_next_sc
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base

    ; --- kh = 0: A bank0 v[10..17]/v9, Scale bank sc_cur (+0,+4,+8,+12) ---
    ; Invariant on entry: loadcnt queue = [SC[cur] (4), A_kh0 (3)]
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16

    PREFETCH_A_KH1                                  ; queue = [SC[cur](4), A_kh0(3), A_kh1(3)]

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)

    R4_S_WAIT_LOADCNT    3                          ; SC[cur](4) + A_kh0(3) done! A_kh1(3) in flight
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        ((%4) + 0),  R_VSRC((%4) + 0),  R_VSRC((%4) + 0),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 0)

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 4),  R_VSRC((%4) + 4),  R_VSRC((%4) + 4),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 4)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 8),  R_VSRC((%4) + 8),  R_VSRC((%4) + 8),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, ((%4) + 8)

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 12), R_VSRC((%4) + 12), R_VSRC((%4) + 12), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, ((%4) + 12)

    ; --- kh = 1: A bank1 v[36..43]/v44, Scale bank sc_cur (+1,+5,+9,+13) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)

    PREFETCH_A_KH0                                  ; queue = [A_kh1(3), A_kh2(3)]

    R4_S_WAIT_LOADCNT    3                          ; A_kh1(3) done! A_kh2(3) in flight
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        ((%4) + 1),  R_VSRC((%4) + 1),  R_VSRC((%4) + 1),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 1)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 5),  R_VSRC((%4) + 5),  R_VSRC((%4) + 5),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 5)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 9),  R_VSRC((%4) + 9),  R_VSRC((%4) + 9),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, ((%4) + 9)

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 13), R_VSRC((%4) + 13), R_VSRC((%4) + 13), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, ((%4) + 13)

    ; --- kh = 2: A bank0 v[10..17]/v9, Scale bank sc_cur (+2,+6,+10,+14) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 144)

    PREFETCH_A_KH1                                  ; A_kh3(3)
%if (%6) != 0
    PREFETCH_SC_BANK_B128 (%5)                      ; SC[nxt](4) into disjoint bank!
    R4_S_WAIT_LOADCNT    7                          ; A_kh2(3) done! A_kh3(3)+SC[nxt](4) in flight
%else
    R4_S_WAIT_LOADCNT    3                          ; A_kh2(3) done! A_kh3(3) in flight
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        ((%4) + 2),  R_VSRC((%4) + 2),  R_VSRC((%4) + 2),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, ((%4) + 2)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 6),  R_VSRC((%4) + 6),  R_VSRC((%4) + 6),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, ((%4) + 6)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 10), R_VSRC((%4) + 10), R_VSRC((%4) + 10), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, ((%4) + 10)

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 14), R_VSRC((%4) + 14), R_VSRC((%4) + 14), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, ((%4) + 14)

    ; --- kh = 3: A bank1 v[36..43]/v44, Scale bank sc_cur (+3,+7,+11,+15) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 208)

%if (%6) != 0
    R4_S_WAIT_LOADCNT    4                          ; A_kh3(3) done! SC[nxt](4) stays in flight!
%else
    R4_S_WAIT_LOADCNT    0                          ; final drain!
%endif
    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        ((%4) + 3),  R_VSRC((%4) + 3),  R_VSRC((%4) + 3),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, ((%4) + 3)

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
    R4_V_PERM_B32        ((%4) + 7),  R_VSRC((%4) + 7),  R_VSRC((%4) + 7),  28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, ((%4) + 7)

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        ((%4) + 11), R_VSRC((%4) + 11), R_VSRC((%4) + 11), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, ((%4) + 11)

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        ((%4) + 15), R_VSRC((%4) + 15), R_VSRC((%4) + 15), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, ((%4) + 15)
%endmacro

%else ; TILE_K == 512, SCALE_MODE == 3, CUT2_HOIST == 0 (baseline 64 x global_load_b64 v[80:95])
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

%if CUT2_HOIST != 0
    R4_S_LSHL_B32        66, 29, R_IMM(2)
    R4_S_MOV_B32         67, R_IMM(0)               ; s67 = 0 (kept 0 across prologue u64 adds!)
    G1250_S_ADD_NC_U64   20, 20, 66
%else
    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
%endif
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
%if CUT2_HOIST != 0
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

%if CUT2_HOIST != 0
    ; s67 is already 0 from above; use s[66:67] for zero-extended u64 adds!
    ; Advance out_fp4 += slot * M * (N/2) + n_base / 2
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         66, 22, 64
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   4, 4, 66
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    G1250_S_ADD_NC_U64   4, 4, 66

    ; Advance out_scale += slot * M * (N/32) + n_base / 32
    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    G1250_S_ADD_NC_U64   6, 6, 66
    R4_S_LSHR_B32        66, 27, R_IMM(5)
    G1250_S_ADD_NC_U64   6, 6, 66

    ; Per-slot A_base & As_base advance (or indirect gather pointer s[94:95])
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
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 1             ; v9 = lane_row * 4
    R4_GLOBAL_LOAD_B32   9, 9, 94, 0                ; v9 = tile_tok_ids[slot * M_TILE + lane_row]
.a_ptr_done:

    ; Row strides for K: s30 = K/2, s29 = K/32
    R4_S_LSHR_B32        30, 24, R_IMM(1)
    R4_S_LSHR_B32        29, 24, R_IMM(5)

    ; Advance Wg_ptr & Wu_ptr (s67 still 0!)
    R4_S_MUL_I32         66, 31, 25
    G1250_S_ADD_NC_U64   12, 12, 66
    G1250_S_ADD_NC_U64   16, 16, 66
    R4_S_MUL_I32         66, 27, 30
    G1250_S_ADD_NC_U64   12, 12, 66
    G1250_S_ADD_NC_U64   16, 16, 66

    ; Advance Wgs_ptr & Wus_ptr (s67 still 0!)
    R4_S_MUL_I32         66, 31, 26
    G1250_S_ADD_NC_U64   14, 14, 66
    G1250_S_ADD_NC_U64   18, 18, 66
    R4_S_MUL_I32         66, 27, 29
    G1250_S_ADD_NC_U64   14, 14, 66
    G1250_S_ADD_NC_U64   18, 18, 66
%else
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
%endif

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

%if CUT2_HOIST != 0
    ; ========================================================================
    ; Cut #2 Hoist: Issue Stage 0 (Wg0+Wu0) + Stage 1 Wg1 (3 TDMs == HW cap=3!)
    ; AND Stage 0 B-scale b128 loads (v[80:95]) BEFORE tile_tok_ids wait!
    ; ========================================================================
    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     66, K_STAGE_W_BYTES
    R4_S_MOV_B32         67, R_IMM(0)               ; s[66:67] = K_STAGE_W_BYTES (u64)
    ISSUE_TDM_STAGE      0                          ; Wg0 + Wu0 -> tensorcnt = 2
    ISSUE_TDM_WG         1                          ; Wg1       -> tensorcnt = 3 (matches TDM cap=3!)
    R4_V_LSHLREV_B32_E32 6, R_IMM(7), 1             ; v6 = lane_row * 128
    PREFETCH_SC_BANK_B128 80                        ; 4 x global_load_b128 -> loadcnt += 4

    ; Per-lane A/As gmem offsets & W LDS offsets (overlapped with Wg0+Wu0+Wg1+SC[0]!)
    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_tok_id
    R4_S_SUB_CO_U32      65, 22, R_IMM(1)           ; s65 temp (preserve s66=256, s67=0!)
    R4_V_MOV_B32_E32     9, 65
    R4_V_CMP_LT_U32_E32  65, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_S_BRANCH          .tok_id_ok
.load_tok_id:
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32_LIT     65, 0x7FFFFFFF             ; s65 temp (preserve s66=256, s67=0!)
    R4_S_WAIT_LOADCNT    4                          ; wait ONLY for tile_tok_ids; 4 SC[0] loads stay in flight!
    R4_V_CMP_LT_U32_E32  65, 9                      ; vcc = (tok_id < 0, i.e. -1 pad)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10           ; v9 = (tok_id < 0) ? 0 : tok_id
.tok_id_ok:

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29

    R4_S_MOV_B32_LIT     65, W_LDS_ROW_STRIDE       ; s65 temp (preserve s66=256, s67=0!)
    R4_V_MUL_LO_U32      5, R_VSRC(1), 65           ; v5 = lane_row * W_LDS_ROW_STRIDE
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     28, 0x03010200
    R4_S_LSHR_B32        27, 24, R_IMM(K_STAGE_SHIFT)
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    ; Issue 4th TDM (Wu1) now, overlapped with 32 acc zeros!
    ISSUE_TDM_WU         1                          ; Wu1 -> tensorcnt = 4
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
    CONSUME_TDM_STAGE_VGPRSC_B128 0, OPS_PER_STAGE, 1, 80, 96, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_VGPRSC_B128 1, OPS_PER_STAGE, 1, 96, 80, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_VGPRSC_B128 0, OPS_PER_STAGE, 0, 80, 96, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE_VGPRSC_B128 1, 0, 0, 96, 80, 0

%else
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
%endif ; CUT2_HOIST

.k_done:
%if CUT1_EPI != 0
    ; ========================================================================
    ; Cut #1: Zero-LDS In-Register Epilogue + DPP/Permlane16 Quant + Active-Row SwiGLU Trim
    ;   - ZERO ds_store_b32, ZERO ds_load_b32, ZERO ds_bpermute_b32, ZERO s_wait_dscnt!
    ;   - Works for ALL S_VALID_M = 0..16 (rows 0..7 in v48..v55, rows 8..15 in v64..v71)
    ;   - 100% bit-exact vs 6a086b11 across all inputs & valid_m=1..16
    ; ========================================================================
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B             ; -1 / ln(2)
    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF             ; FP32 abs mask
    R4_S_MOV_B32_LIT     30, 254                    ; E8M0 reciprocal exp base
    R4_S_MOV_B32_LIT     47, 0x01010101             ; EXEC mask for FP4 dword stores (lanes 0,8,16,24)
    ; Preload 7 strictly-increasing OCP E2M1 quantization thresholds in s[50:56]
    ; (disjoint from .build_act_mask scratch s[40:42]!)
    R4_S_MOV_B32_LIT     50, 0x3E800000             ; 0.25f
    R4_S_MOV_B32_LIT     51, 0x3F400000             ; 0.75f
    R4_S_MOV_B32_LIT     52, 0x3FA00000             ; 1.25f
    R4_S_MOV_B32_LIT     53, 0x3FE00000             ; 1.75f
    R4_S_MOV_B32_LIT     54, 0x40200000             ; 2.50f
    R4_S_MOV_B32_LIT     55, 0x40600000             ; 3.50f
    R4_S_MOV_B32_LIT     56, 0x40A00000             ; 5.00f
    R4_V_AND_B32_E32     18, R_IMM(31), 0           ; lane (0..31)
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 18           ; lane >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18           ; (lane >> 3) * 4 (0,4,8,12)
    R4_S_MOV_B32         31, R_IMM(0)               ; row = 0

    ; Fast Path: Singleton Tile (S_VALID_M == 1 && S_WTAB_OFF == 0)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(1)
    R4_S_CBRANCH_SCC0    .swiglu_full
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .swiglu_full

    ; Interleaved SwiGLU for row 0 (subtile 0 -> v3, subtile 1 -> v64) + 1-op 32-col assembly!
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
    R4_V_MUL_F32_E32     3, R_VSRC(7), 56           ; v3[0..15]  = row 0 cols 0..15
    R4_V_MUL_F32_E32     64, R_VSRC(8), 72          ; v64[0..15] = row 0 cols 16..31
    G1250_V_PERMLANE16_SWAP_B32 3, 64               ; v3[0..31]  = complete row 0 cols 0..31!
    R4_S_BRANCH          .ep_quant_v3

.swiglu_full:
    ; Trimmed In-Register SwiGLU + Permlane16 Swap: ONLY active pairs _i = 0 .. min(S_VALID_M, 8) - 1!
    ; Each pair computes BOTH row _i (into v(48+_i)[0..31]) and row _i+8 (into v(64+_i)[0..31]).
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
    R4_S_CMP_LT_U32      31, S_VALID_M
    R4_S_CBRANCH_SCC0    .done

.ep_row_lp:
    G1250_S_BITCMP0_B32  20, 31
    R4_S_CBRANCH_SCC1    .ep_next_row

    ; Zero-LDS 16-row VGPR select: s31 (0..15) -> v3 (4 SALU cmps, 0 LDS, 0 waits!)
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
    ; Zero-LDS 32-lane max-abs via 4x DPP + permlane16_swap + max_num (0 LDS, 0 waits!)
    R4_V_AND_B32_E32     4, 29, 3                   ; v4 = abs(v3) (sign bit cleared -> >= 0 or +NaN)
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x00B1         ; quad_perm:[1,0,3,2] (xor 1)
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x004E         ; quad_perm:[2,3,0,1] (xor 2)
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x0164         ; row_xmask:4         (xor 4)
    G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x0168         ; row_xmask:8         (xor 8)
    R4_V_MOV_B32_E32     8, R_VSRC(4)               ; v8 = (lo16, hi16)
    G1250_V_PERMLANE16_SWAP_B32 8, 4                ; v8 = (lo16, lo16), v4 = (hi16, hi16)
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8            ; v4 = max_num(hi16, lo16) in all 32 lanes!

    ; E8M0 scale = max(biased_exp(max_abs), 3) - 2, rescale factor = 2^(127 - scale)
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    G1250_V_MAX_U32_E32  10, R_IMM(3), 10
    G1250_V_SUBREV_NC_U32_E32 10, R_IMM(2), 10      ; v10 = max(exp, 3) - 2
    R4_V_SUB_NC_U32_E32  11, 30, 10                 ; v11 = 254 - v10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11          ; v11 = 2^(127 - v10)
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3           ; v3 = scaled value

    ; Sign bit directly into v6 bit 3 (0 or 8), then accumulate 7 strictly-increasing E2M1 carries!
    R4_V_LSHRREV_B32_E32 6, R_IMM(28), 3
    R4_V_AND_B32_E32     6, R_IMM(8), 6             ; v6 = sign ? 8 : 0
    R4_V_AND_B32_E32     4, 29, 3                   ; v4 = abs(scaled)

    R4_V_CMP_LT_F32_E32  50, 4                      ; 0.25 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  51, 4                      ; 0.75 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  52, 4                      ; 1.25 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  53, 4                      ; 1.75 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  54, 4                      ; 2.50 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  55, 4                      ; 3.50 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6
    R4_V_CMP_LT_F32_E32  56, 4                      ; 5.00 < v4
    G1250_V_ADD_CO_CI_U32_E32 6, R_IMM(0), 6

    ; Zero-LDS 8-nibble pack into lanes 0, 8, 16, 24 via DPP + v_lshl_or_b32 (0 LDS, 0 waits!)
    G1250_V_MOV_B32_DPP  8, 6, 0x00B1               ; xor 1
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(4), R_VSRC(6)
    G1250_V_MOV_B32_DPP  8, 6, 0x004E               ; xor 2
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(8), R_VSRC(6)
    G1250_V_MOV_B32_DPP  8, 6, 0x0164               ; xor 4
    G1250_V_LSHL_OR_B32  6, R_VSRC(8), R_IMM(16), R_VSRC(6)

    ; Store 16B FP4 payload (lanes 0,8,16,24) and 1B E8M0 scale (lane 0) via constant EXEC masks
    R4_S_MUL_I32         67, 31, 25                 ; s67 = row * (N/2)
    R4_V_ADD_NC_U32_E32  7, 67, 18                  ; v7 = row*(N/2) + (lane>>3)*4
    R4_S_MOV_B32         S_EXEC_LO, 47              ; lanes 0, 8, 16, 24 active
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
    R4_S_MUL_I32         67, 31, 26                 ; s67 = row * (N/32)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)        ; lane 0 active
    R4_V_MOV_B32_E32     8, 67
    G1250_GLOBAL_STORE_B8 8, 10, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)        ; restore all 32 lanes

.ep_next_row:
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, S_VALID_M
    R4_S_CBRANCH_SCC1    .ep_row_lp

%else
    ; ========================================================================
    ; Baseline 6a086b11 Epilogue (CUT1_EPI == 0)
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
%endif ; CUT1_EPI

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
