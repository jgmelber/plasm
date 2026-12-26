; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_q4k_wmma_pf_gu.asm
; Pure-NASM RDNA4 (gfx1201) Fused FFN Gate+Up Q4_K x Q8_1 WMMA + SwiGLU + Q8_1
;
; ZERO-EXTRA-LDS, ZERO-EXTRA-VGPR Fused FFN Prefill Kernel (Lever M2):
;   - Same BM=64 x BN_total=128 tile as k_q4k_wmma_pf V6-C2 (block_x=256,
;     2M x 4N = 8 waves/WG, 21,504 B LDS, 128 VGPRs -> 24 waves/CU!).
;   - Computes BN_out=64 FFN channels per WG (312 M-tiles for D_FF=19968, 0% pad!):
;       * nx = 0, 1: Gate[wg_m*64 + 0..31] and Gate[wg_m*64 + 32..63]
;       * nx = 2, 3: Up  [wg_m*64 + 0..31] and Up  [wg_m*64 + 32..63]
;     Waves (my=0, nx) & (my=1, nx) STILL share the exact same 32 W rows in L1$!
;   - 2-pass epilogue reuses the ALREADY-ALLOCATED 21,504 B LDS (16,384 B/pass
;     = Gate[32,64] + Up[32,64]) to compute exact silu(g)*u + WAVE32_QUANT_Q8_1
;     directly into ACT_FFN_Q8!
;   - Eliminates 100% of ACT_FFN_GU 81.8 MB IC spill (276 GB GDDR6 @ 16K!) and
;     ALL 52 standalone k_swiglu_q8 dispatches & barriers!
;
; Kernarg (48B, identical ABI to k_q4k_wmma_pf):
;   +0x00: u64 out_q8         (Q8_1[B, M_half/32], stride y_stride_bytes = 24960)
;   +0x08: u64 W_q4k          (M = 2*M_half = 39936 rows: Gate then Up)
;   +0x10: u64 x_q8           (Q8_1[B, K/32], stride x_stride_bytes = 8320)
;   +0x18: u32 M              (39936 = 2 * 19968, multiple of 128)
;   +0x1C: u32 K              (6656, multiple of 256)
;   +0x20: u32 B              (17..512+)
;   +0x24: u32 y_stride_bytes (24960 = (M_half / 32) * 40)
;   +0x28: u32 x_stride_bytes (8320  = (K / 32) * 40)
;   +0x2C: u32 pad
; Launch: block_x = 256, grid_x = (M / 128) * ceil(B / 64) * 256 (= M * 2 * n_btiles),
;         lds_bytes = 21504
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro VOPD_SCALE_ACC4_PP 7                 ; c0_r, c1_r, a0_r, a1_r, wait_ds, d0_r, d1_r
    R4_V_CVT_F32_I32_E32 ((%1) + 0), R_VSRC((%1) + 0)
    R4_V_CVT_F32_I32_E32 ((%1) + 1), R_VSRC((%1) + 1)
    R4_V_CVT_F32_I32_E32 ((%1) + 2), R_VSRC((%1) + 2)
    R4_V_CVT_F32_I32_E32 ((%1) + 3), R_VSRC((%1) + 3)
    R4_V_CVT_F32_I32_E32 ((%2) + 0), R_VSRC((%2) + 0)
    R4_V_CVT_F32_I32_E32 ((%2) + 1), R_VSRC((%2) + 1)
    R4_V_CVT_F32_I32_E32 ((%2) + 2), R_VSRC((%2) + 2)
    R4_V_CVT_F32_I32_E32 ((%2) + 3), R_VSRC((%2) + 3)

    R4_S_WAIT_DSCNT      %5

    R4_V_DUAL_MUL_F32    ((%1) + 0), R_VSRC((%6) + 0), ((%1) + 0), ((%1) + 1), R_VSRC((%6) + 2), ((%1) + 1)
    R4_V_DUAL_MUL_F32    ((%1) + 2), R_VSRC((%7) + 0), ((%1) + 2), ((%1) + 3), R_VSRC((%7) + 2), ((%1) + 3)
    R4_V_DUAL_MUL_F32    ((%2) + 0), R_VSRC((%6) + 0), ((%2) + 0), ((%2) + 1), R_VSRC((%6) + 2), ((%2) + 1)
    R4_V_DUAL_MUL_F32    ((%2) + 2), R_VSRC((%7) + 0), ((%2) + 2), ((%2) + 3), R_VSRC((%7) + 2), ((%2) + 3)

    R4_V_DUAL_FMAC_F32   ((%3) + 0), R_VSRC(98), ((%1) + 0), ((%4) + 1), R_VSRC(99), ((%2) + 1)
    R4_V_DUAL_FMAC_F32   ((%4) + 0), R_VSRC(99), ((%2) + 0), ((%3) + 1), R_VSRC(98), ((%1) + 1)
    R4_V_DUAL_FMAC_F32   ((%3) + 2), R_VSRC(98), ((%1) + 2), ((%4) + 3), R_VSRC(99), ((%2) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 2), R_VSRC(99), ((%2) + 2), ((%3) + 3), R_VSRC(98), ((%1) + 3)

    R4_V_DUAL_FMAC_F32   ((%3) + 0), R_VSRC(100), ((%6) + 1), ((%4) + 1), R_VSRC(101), ((%6) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 0), R_VSRC(101), ((%6) + 1), ((%3) + 1), R_VSRC(100), ((%6) + 3)
    R4_V_DUAL_FMAC_F32   ((%3) + 2), R_VSRC(100), ((%7) + 1), ((%4) + 3), R_VSRC(101), ((%7) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 2), R_VSRC(101), ((%7) + 1), ((%3) + 3), R_VSRC(100), ((%7) + 3)
%endmacro

%macro WMMA_Q4K_SUB_PF 1
    %if (%1) < 4
        %assign _sc0_v 20
        %assign _m0_v  21
        %assign _sc1_v 86
        %assign _m1_v  87
    %else
        %assign _sc0_v 22
        %assign _m0_v  23
        %assign _sc1_v 88
        %assign _m1_v  89
    %endif
    %assign _boff (((%1) & 3) * 8)
    %assign _qoff ((%1) * 256)
    %assign _doff ((%1) * 160)
    %if ((%1) & 1) == 0
        %assign _va_lo 2
        %assign _va_hi 3
    %else
        %assign _va_lo 122
        %assign _va_hi 123
    %endif

    R4_DS_LOAD_B64       40, _va_lo, _qoff
    R4_DS_LOAD_B64       42, _va_hi, _qoff
    R4_DS_LOAD_B64       102, _va_lo, (5376 + _qoff)
    R4_DS_LOAD_B64       104, _va_hi, (5376 + _qoff)

    R4_V_BFE_U32         98,  R_VSRC(_sc0_v), R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         99,  R_VSRC(_sc1_v), R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         100, R_VSRC(_m0_v),  R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         101, R_VSRC(_m1_v),  R_IMM(_boff), R_IMM(8)
    R4_V_CVT_F32_U32_E32 98,  R_VSRC(98)
    R4_V_CVT_F32_U32_E32 99,  R_VSRC(99)
    R4_V_CVT_F32_U32_E32 100, R_VSRC(100)
    R4_V_CVT_F32_U32_E32 101, R_VSRC(101)
    R4_V_DUAL_MUL_F32    98,  R_VSRC(17), 98,  99,  R_VSRC(84), 99
    R4_V_DUAL_MUL_F32    100, R_VSRC(18), 100, 101, R_VSRC(85), 101

%if (%1) == 7
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_w
    R4_GLOBAL_LOAD_B128  20, 4, 6,  144
    R4_GLOBAL_LOAD_B128  86, 4, 30, 144
    R4_GLOBAL_LOAD_B64   24, 5, 6,  144
    R4_GLOBAL_LOAD_B64   26, 5, 6,  160
    R4_GLOBAL_LOAD_B64   28, 5, 30, 144
    R4_GLOBAL_LOAD_B64   30, 5, 30, 160
%%no_next_w:
%endif

    R4_S_WAIT_DSCNT      2

    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(40), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 90, R_VSRC(40), R_VSRC(48), R_IMM(0)
    R4_DS_LOAD_B128      52, 19, (_doff + 0)
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(42), R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 19, (_doff + 16)
    R4_V_WMMA_I32_16X16X16_I8 90, R_VSRC(42), R_VSRC(50), R_VSRC(90)

    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    %%sub_m0_only

    R4_S_WAIT_DSCNT      2

    R4_V_WMMA_I32_16X16X16_I8 106, R_VSRC(102), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 114, R_VSRC(102), R_VSRC(48), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 106, R_VSRC(104), R_VSRC(46), R_VSRC(106)
    R4_V_WMMA_I32_16X16X16_I8 114, R_VSRC(104), R_VSRC(50), R_VSRC(114)

    R4_DS_LOAD_B128      40,  19, (_doff + 32)
    R4_DS_LOAD_B128      102, 19, (_doff + 48)
%if (%1) == 7
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x1
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x1
    R4_GLOBAL_LOAD_B128  44,  6, 8, (320 + 0)
    R4_GLOBAL_LOAD_B128  48,  6, 8, (320 + 80)
    R4_GLOBAL_LOAD_B64   124, 7, 8, (320 + 0)
    R4_GLOBAL_LOAD_B64   126, 7, 8, (320 + 160)
%%no_next_x1:
%endif
    VOPD_SCALE_ACC4_PP   32, 90, 8, 60, 2, 52, 56

    R4_DS_LOAD_B128      52, 19, (5376 + _doff + 0)
    R4_DS_LOAD_B128      56, 19, (5376 + _doff + 16)
%if (%1) == 7
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x2
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x2
    R4_GLOBAL_LOAD_B128  32, 6, 8, (320 + 160)
%%no_next_x2:
%endif
    VOPD_SCALE_ACC4_PP   36, 94, 12, 64, 2, 40, 102

    R4_DS_LOAD_B128      40,  19, (5376 + _doff + 32)
    R4_DS_LOAD_B128      102, 19, (5376 + _doff + 48)
%if (%1) == 7
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x3
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x3
    R4_GLOBAL_LOAD_B128  36, 6, 8, (320 + 240)
%%no_next_x3:
%endif
    VOPD_SCALE_ACC4_PP   106, 114, 68, 76, 2, 52, 56

    VOPD_SCALE_ACC4_PP   110, 118, 72, 80, 0, 40, 102
    R4_S_BRANCH          %%sub_done

%%sub_m0_only:
    VOPD_SCALE_ACC4_PP   32, 90, 8, 60, 0, 52, 56
    R4_DS_LOAD_B128      52, 19, (_doff + 32)
    R4_DS_LOAD_B128      56, 19, (_doff + 48)
    VOPD_SCALE_ACC4_PP   36, 94, 12, 64, 0, 52, 56
%%sub_done:
%endmacro

%macro WMMA_Q4K_GROUP_PF 2
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     44, 26, 24
    R4_V_AND_B32_E32     45, 26, 25
    R4_V_AND_B32_E32     46, 26, 26
    R4_V_AND_B32_E32     47, 26, 27
    R4_V_AND_B32_E32     48, 26, 28
    R4_V_AND_B32_E32     49, 26, 29
    R4_V_AND_B32_E32     50, 26, 30
    R4_V_AND_B32_E32     51, 26, 31
    WMMA_Q4K_SUB_PF      ((%1) * 2 + 0)

    R4_V_LSHRREV_B32_E32 44, R_IMM(4), 24
    R4_V_LSHRREV_B32_E32 45, R_IMM(4), 25
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), 26
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), 27
    R4_V_LSHRREV_B32_E32 48, R_IMM(4), 28
    R4_V_LSHRREV_B32_E32 49, R_IMM(4), 29
    R4_V_LSHRREV_B32_E32 50, R_IMM(4), 30
    R4_V_LSHRREV_B32_E32 51, R_IMM(4), 31
%if (%2) >= 0
    R4_GLOBAL_LOAD_B64   24, 5, 6,  (%2 + 0)
    R4_GLOBAL_LOAD_B64   26, 5, 6,  (%2 + 16)
    R4_GLOBAL_LOAD_B64   28, 5, 30, (%2 + 0)
    R4_GLOBAL_LOAD_B64   30, 5, 30, (%2 + 16)
%endif
    R4_V_AND_B32_E32     44, 26, 44
    R4_V_AND_B32_E32     45, 26, 45
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    R4_V_AND_B32_E32     48, 26, 48
    R4_V_AND_B32_E32     49, 26, 49
    R4_V_AND_B32_E32     50, 26, 50
    R4_V_AND_B32_E32     51, 26, 51
    WMMA_Q4K_SUB_PF      ((%1) * 2 + 1)
%endmacro

RDNA4_KERNEL_DESC 256, 48, 21504, 128, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=W, s[8:9]=x_q8, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=pad
    R4_S_WAIT_KMCNT      0

    ; --- Decompose 1D tgid_x -> (wg_m = s2, wg_b = s24) ---
    R4_S_ADD_CO_U32      28, 12, R_IMM(63)
    R4_S_LSHR_B32        28, 28, R_IMM(6)

    R4_S_CMP_EQ_U32      28, R_IMM(8)
    R4_S_CBRANCH_SCC1    .div_8
    R4_S_CMP_EQ_U32      28, R_IMM(4)
    R4_S_CBRANCH_SCC1    .div_4
    R4_S_CMP_EQ_U32      28, R_IMM(2)
    R4_S_CBRANCH_SCC1    .div_2
    R4_S_CMP_EQ_U32      28, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_1
    R4_S_CMP_EQ_U32      28, R_IMM(6)
    R4_S_CBRANCH_SCC1    .div_6
    R4_S_CMP_EQ_U32      28, R_IMM(3)
    R4_S_CBRANCH_SCC1    .div_3

    R4_S_MOV_B32         24, 2
    R4_S_MOV_B32         2, R_IMM(0)
.div_gen_lp:
    R4_S_CMP_GE_U32      24, 28
    R4_S_CBRANCH_SCC0    .div_done
    R4_S_SUB_CO_U32      24, 24, 28
    R4_S_ADD_CO_U32      2, 2, R_IMM(1)
    R4_S_BRANCH          .div_gen_lp

.div_8:
    R4_S_AND_B32         24, 2, R_IMM(7)
    R4_S_LSHR_B32        2, 2, R_IMM(3)
    R4_S_BRANCH          .div_done
.div_4:
    R4_S_AND_B32         24, 2, R_IMM(3)
    R4_S_LSHR_B32        2, 2, R_IMM(2)
    R4_S_BRANCH          .div_done
.div_2:
    R4_S_AND_B32         24, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_BRANCH          .div_done
.div_1:
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .div_done
.div_6:
    R4_S_LSHR_B32        29, 2, R_IMM(1)
    R4_S_MOV_B32_LIT     24, 21846
    R4_S_MUL_I32         29, 29, 24
    R4_S_LSHR_B32        29, 29, R_IMM(16)
    R4_S_MUL_I32         24, 29, R_IMM(6)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 29
    R4_S_BRANCH          .div_done
.div_3:
    R4_S_MOV_B32_LIT     29, 21846
    R4_S_MUL_I32         29, 2, 29
    R4_S_LSHR_B32        29, 29, R_IMM(16)
    R4_S_MUL_I32         24, 29, R_IMM(3)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 29

.div_done:
    ; wg_tok_base = wg_b * 64 -> s24; wg_n_tok = min(64, B - wg_tok_base) -> s29
    R4_S_LSHL_B32        24, 24, R_IMM(6)
    R4_S_SUB_CO_U32      29, 12, 24
    R4_S_CMP_LT_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC1    .wg_ntok_ok
    R4_S_MOV_B32         29, R_IMM(64)
.wg_ntok_ok:

    ; --- 2M x 4N wave geometry (Gate/Up paired!) ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 55
    R4_S_LSHR_B32        23, 21, R_IMM(2)           ; s23 = my (0 or 1)
    R4_S_AND_B32         21, 21, R_IMM(3)           ; s21 = nx (0..3: bit1=is_up, bit0=blk)

    ; wave_n_tok (s15) = clamp(wg_n_tok - my*32, 0, 32)
    R4_S_LSHL_B32        28, 23, R_IMM(5)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .wave_has_tok
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_BRANCH          .wave_ntok_ok
.wave_has_tok:
    R4_S_SUB_CO_U32      15, 29, 28
    R4_S_CMP_LT_U32      15, R_IMM(32)
    R4_S_CBRANCH_SCC1    .wave_ntok_ok
    R4_S_MOV_B32         15, R_IMM(32)
.wave_ntok_ok:

    ; row_base = wg_m * 64 + (nx & 1) * 32 + (nx >> 1) * (M >> 1) -> s22
    R4_S_LSHL_B32        22, 2, R_IMM(6)            ; wg_m * 64
    R4_S_AND_B32         28, 21, R_IMM(1)
    R4_S_LSHL_B32        28, 28, R_IMM(5)           ; (nx & 1) * 32
    R4_S_ADD_CO_U32      22, 22, 28
    R4_S_LSHR_B32        28, 21, R_IMM(1)           ; nx_is_up (0 or 1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .row_gate
    R4_S_LSHR_B32        28, 10, R_IMM(1)           ; M_half = M >> 1 (19968)
    R4_S_ADD_CO_U32      22, 22, 28
.row_gate:

    ; n_sblks = K >> 8; w_row_stride = n_sblks * 144
    R4_S_LSHR_B32        17, 11, R_IMM(8)
    R4_S_MOV_B32_LIT     19, 144
    R4_S_MOV_B32_LIT     20, 320
    R4_S_MUL_I32         16, 17, 19

    ; W0 (s[6:7]), W1 (s[30:31])
    R4_S_MUL_I32         28, 22, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        28, 16, R_IMM(4)
    R4_S_ADD_CO_U32      30, 6, 28
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)

    ; X_ptr (s[8:9]) += wg_tok_base * x_stride
    R4_S_MUL_I32         28, 24, 14
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; out_q8_wg_base (s[4:5]) += wg_tok_base * y_stride
    R4_S_MUL_I32         28, 24, 13
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x30303030

    ; --- Per-lane WMMA & weight addressing (0-bank-conflict XOR-swizzled A!) ---
    R4_S_MOV_B32_LIT     28, 10752
    R4_S_MUL_I32         28, 23, 28

    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54
    R4_V_ADD_NC_U32_E32  2, 28, 2

    R4_V_XOR_B32_E32     3, R_IMM(2), 55
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 54
    R4_V_MOV_B32_LIT     32, 2048
    R4_V_ADD_NC_U32_E32  3, R_VSRC(32), 3
    R4_V_ADD_NC_U32_E32  3, 28, 3

    R4_V_XOR_B32_E32     122, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 122, R_IMM(4), 122
    R4_V_ADD_NC_U32_E32  122, R_VSRC(122), 54
    R4_V_ADD_NC_U32_E32  122, 28, 122

    R4_V_XOR_B32_E32     123, R_IMM(6), 55
    R4_V_LSHLREV_B32_E32 123, R_IMM(4), 123
    R4_V_ADD_NC_U32_E32  123, R_VSRC(123), 54
    R4_V_ADD_NC_U32_E32  123, R_VSRC(32), 123
    R4_V_ADD_NC_U32_E32  123, 28, 123

    R4_V_LSHLREV_B32_E32 19, R_IMM(6), 17
    R4_V_MOV_B32_LIT     32, 4096
    R4_V_ADD_NC_U32_E32  19, R_VSRC(32), 19
    R4_V_ADD_NC_U32_E32  19, 28, 19

    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
    R4_V_ADD_NC_U32_E32  54, R_IMM(16), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

    ; --- Cooperative BM=64 X load addressing ---
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0
    R4_V_AND_B32_E32     18, R_IMM(3), 0
    R4_V_LSHRREV_B32_E32 55, R_IMM(4), 54
    R4_V_AND_B32_E32     17, R_IMM(15), 54
    R4_S_MOV_B32_LIT     28, 5376
    R4_V_MUL_LO_U32      55, R_VSRC(55), 28

    R4_V_AND_B32_E32     52, R_IMM(1), 18
    R4_V_LSHRREV_B32_E32 53, R_IMM(1), 18

    R4_V_MUL_LO_U32      6, R_VSRC(54), 14
    R4_V_MUL_LO_U32      32, R_VSRC(53), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(4), 52
    R4_V_ADD_NC_U32_E32  32, R_IMM(8), 32
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 32

    R4_V_LSHLREV_B32_E32 32, R_IMM(1), 18
    R4_V_XOR_B32_E32     32, R_VSRC(17), 32
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(8), 53
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(11), 52
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 32
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 55

    R4_V_MUL_LO_U32      7, R_VSRC(54), 14
    R4_V_MUL_LO_U32      32, R_VSRC(18), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 32

    R4_S_MOV_B32_LIT     28, 160
    R4_V_MUL_LO_U32      16, R_VSRC(18), 28
    R4_V_LSHLREV_B32_E32 32, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 32
    R4_V_MOV_B32_LIT     32, 4096
    R4_V_ADD_NC_U32_E32  16, R_VSRC(32), 16
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 55

    ; Zero all 32 FP32 accumulators: v[8:15] + v[60:83]
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
%assign _r 60
%rep 24
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Prologue: prefetch superblock 0's W0/W1 headers + group-0 qs
    R4_GLOBAL_LOAD_B128  20, 4, 6,  0
    R4_GLOBAL_LOAD_B128  86, 4, 30, 0
    R4_GLOBAL_LOAD_B64   24, 5, 6,  0
    R4_GLOBAL_LOAD_B64   26, 5, 6,  16
    R4_GLOBAL_LOAD_B64   28, 5, 30, 0
    R4_GLOBAL_LOAD_B64   30, 5, 30, 16

    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    .sb_loop
    R4_GLOBAL_LOAD_B128  44,  6, 8, 0
    R4_GLOBAL_LOAD_B128  48,  6, 8, 80
    R4_GLOBAL_LOAD_B128  32,  6, 8, 160
    R4_GLOBAL_LOAD_B128  36,  6, 8, 240
    R4_GLOBAL_LOAD_B64   124, 7, 8, 0
    R4_GLOBAL_LOAD_B64   126, 7, 8, 160

    ; =========================================================================
    ; Main Superblock Loop (100% identical to k_q4k_wmma_pf V6-C2!)
    ; =========================================================================
.sb_loop:
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    .load_x_partial

    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     1, 44,  0
    R4_DS_STORE_B128     1, 48,  512
    R4_DS_STORE_B128     1, 32,  1024
    R4_DS_STORE_B128     1, 36,  1536
    R4_DS_STORE_B64      16, 124, 0
    R4_DS_STORE_B64      16, 126, 640
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_BRANCH          .x_loaded

.load_x_partial:
%assign _z 32
%rep 20
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0
    R4_V_CMP_GT_U32_E32  29, 54
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_LOAD_B128  32, 6, 8, 0
    R4_GLOBAL_LOAD_B128  36, 6, 8, 80
    R4_GLOBAL_LOAD_B128  40, 6, 8, 160
    R4_GLOBAL_LOAD_B128  44, 6, 8, 240
    R4_GLOBAL_LOAD_B64   48, 7, 8, 0
    R4_GLOBAL_LOAD_B64   50, 7, 8, 160
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     1, 32, 0
    R4_DS_STORE_B128     1, 36, 512
    R4_DS_STORE_B128     1, 40, 1024
    R4_DS_STORE_B128     1, 44, 1536
    R4_DS_STORE_B64      16, 48, 0
    R4_DS_STORE_B64      16, 50, 640
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

.x_loaded:
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sb_skip_wave

    R4_V_CVT_F32_F16_E32 17, R_VSRC(20)
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 18, R_VSRC(18)
    R4_V_MUL_F32_E32     18, R_FN1, 18

    R4_V_AND_B32_E32     20, 25, 21
    R4_V_AND_B32_E32     52, 25, 22
    R4_V_AND_B32_E32     53, 26, 23
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 21
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      53, R_VSRC(53), 54
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 23
    R4_V_AND_B32_E32     23, 26, 23
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 22
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      23, R_VSRC(23), 54
    R4_V_MOV_B32_E32     21, R_VSRC(52)
    R4_V_MOV_B32_E32     22, R_VSRC(53)

    R4_V_CVT_F32_F16_E32 84, R_VSRC(86)
    R4_V_LSHRREV_B32_E32 85, R_IMM(16), 86
    R4_V_CVT_F32_F16_E32 85, R_VSRC(85)
    R4_V_MUL_F32_E32     85, R_FN1, 85

    R4_V_AND_B32_E32     86, 25, 87
    R4_V_AND_B32_E32     52, 25, 88
    R4_V_AND_B32_E32     53, 26, 89
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 87
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      53, R_VSRC(53), 54
    R4_V_LSHRREV_B32_E32 89, R_IMM(4), 89
    R4_V_AND_B32_E32     89, 26, 89
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 88
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      89, R_VSRC(89), 54
    R4_V_MOV_B32_E32     87, R_VSRC(52)
    R4_V_MOV_B32_E32     88, R_VSRC(53)

    WMMA_Q4K_GROUP_PF    0, 32
    WMMA_Q4K_GROUP_PF    1, 64
    WMMA_Q4K_GROUP_PF    2, 96
    WMMA_Q4K_GROUP_PF    3, -1

.sb_skip_wave:
    R4_S_BARRIER

    R4_S_ADD_CO_U32      6,  6,  19
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 19
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .sb_loop

    ; =========================================================================
    ; Fused 2-Pass SwiGLU + WAVE32_QUANT_Q8_1 Epilogue (16,384 B <= 21,504 B LDS)
    ;   Preserves v[8..15] & v[60..83] across Pass 0 so my=1 waves keep accs!
    ; =========================================================================
    ; Precompute wave_id = (my << 2) | nx -> s33; tok_grp*8 -> s44; blk_local*128 -> s45
    R4_S_LSHL_B32        33, 23, R_IMM(2)
    R4_S_OR_B32          33, 33, 21                 ; s33 = wave_id (0..7)
    R4_S_LSHR_B32        44, 33, R_IMM(1)           ; tok_grp (0..3)
    R4_S_LSHL_B32        44, 44, R_IMM(3)           ; s44 = tok_grp * 8 (0,8,16,24)
    R4_S_AND_B32         45, 33, R_IMM(1)           ; blk_local (0 or 1)

    ; v1 = lane (0..31); v21 = gid = (wg_m*2 + blk_local)*32 + lane
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_S_LSHL_B32        28, 2, R_IMM(1)
    R4_S_ADD_CO_U32      28, 28, 45                 ; blk_global (0..623)
    R4_S_LSHL_B32        28, 28, R_IMM(5)           ; blk_global * 32
    R4_V_ADD_NC_U32_E32  21, 28, 1                  ; v21 = gid!
    R4_S_LSHL_B32        45, 45, R_IMM(7)           ; s45 = blk_local * 128

    ; Precompute LDS store addr v36 for this wave's 32x32 accs:
    ;   v36 = (nx >> 1)*8192 + (k_half*8)*256 + ((nx & 1)*32 + col)*4
    R4_V_AND_B32_E32     22, R_IMM(15), 1           ; col (0..15)
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 1            ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 36, R_IMM(2), 22           ; col * 4
    R4_V_LSHLREV_B32_E32 23, R_IMM(11), 23          ; k_half * 2048
    R4_V_ADD_NC_U32_E32  36, R_VSRC(36), 23
    R4_S_AND_B32         28, 21, R_IMM(1)
    R4_S_LSHL_B32        28, 28, R_IMM(7)           ; (nx & 1) * 128
    R4_V_ADD_NC_U32_E32  36, 28, 36
    R4_S_LSHR_B32        28, 21, R_IMM(1)
    R4_S_LSHL_B32        28, 28, R_IMM(13)          ; (nx >> 1) * 8192
    R4_V_ADD_NC_U32_E32  36, 28, 36                 ; v36 = LDS store base!

    ; Precompute LDS read base v37 = tok_grp*8*256 + blk_local*128 + lane*4
    R4_S_LSHL_B32        28, 44, R_IMM(8)           ; tok_grp * 8 * 256
    R4_S_ADD_CO_U32      28, 28, 45                 ; + blk_local * 128
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 1            ; lane * 4
    R4_V_ADD_NC_U32_E32  37, 28, 37                 ; v37 = LDS read base!

    R4_S_MOV_B32         32, R_IMM(0)               ; s32 = pass (0 then 1)

.epi_pass_lp:
    ; Only waves with my == pass write their 32x32 accs to LDS [0..16383]
    R4_S_CMP_EQ_U32      23, 32
    R4_S_CBRANCH_SCC0    .epi_wait_lds

%assign _r 0
%rep 8
    R4_DS_STORE_B32      36, (8  + _r), (_r * 256)
    R4_DS_STORE_B32      36, (60 + _r), (_r * 256 + 64)
    R4_DS_STORE_B32      36, (68 + _r), (4096 + _r * 256)
    R4_DS_STORE_B32      36, (76 + _r), (4096 + _r * 256 + 64)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0

.epi_wait_lds:
    R4_S_BARRIER

    ; All 8 waves cooperatively process 8 tokens each: t_wg = pass*32 + tok_grp*8 + t_idx
    R4_S_LSHL_B32        37, 32, R_IMM(5)           ; pass * 32
    R4_S_ADD_CO_U32      37, 37, 44                 ; t_wg_base
    R4_V_MOV_B32_E32     38, R_VSRC(37)             ; v38 = running LDS read addr
    R4_S_MOV_B32         36, R_IMM(0)               ; t_idx = 0..7

.epi_tok_lp:
    R4_S_CMP_LT_U32      37, 29                     ; t_wg < wg_n_tok?
    R4_S_CBRANCH_SCC0    .epi_tok_done

    R4_DS_LOAD_B32       20, 38, 0                  ; v20 = gate
    R4_DS_LOAD_B32       23, 38, 8192               ; v23 = up
    R4_S_WAIT_DSCNT      0

    ; Exact k_swiglu_q8 math: val = (gate / (1 + exp(-gate))) * up -> v20
    R4_V_MUL_F32_LIT     22, 0xBFB8AA3B, 20
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_ADD_F32_E32     22, R_F1, 22
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     20, R_VSRC(20), 22
    R4_V_MUL_F32_E32     20, R_VSRC(20), 23

    ; out_tok_ptr (s[34:35]) = out_q8_wg_base + t_wg * y_stride
    R4_S_MUL_I32         28, 37, 13
    R4_S_ADD_CO_U32      34, 4, 28
    R4_S_ADD_CO_CI_U32   35, 5, R_IMM(0)

    ; Inline Q8_1 quantization: val=v20, gid=v21, base=s[34:35], vtmp=v[24..35], stmp=s[38..43]
    WAVE32_QUANT_Q8_1    20, 21, 34, 24, 38

    R4_S_MOV_B32_LIT     28, 256
    R4_V_ADD_NC_U32_E32  38, 28, 38
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_LT_U32      36, R_IMM(8)
    R4_S_CBRANCH_SCC1    .epi_tok_lp

.epi_tok_done:
    ; Skip Pass 1 if wg_n_tok <= 32!
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .epilogue_done
    R4_S_CMP_LT_U32      R_IMM(32), 29              ; 32 < wg_n_tok?
    R4_S_CBRANCH_SCC0    .epilogue_done

    R4_S_BARRIER
    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_BRANCH          .epi_pass_lp

.epilogue_done:
    R4_S_ENDPGM
