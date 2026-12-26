; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_gemv_fp8.asm - gfx1250-strict High-BW Block-128x128 FP8 GEMV
;
; Computes y[m] = sum_{kb=0..K/128-1} S[(m>>7)*(K>>7) + kb] *
;                 dot(e4m3fn(W[m, kb*128..+127]), x[kb*128..+127])
;
; High-bandwidth B=1 microarchitecture (ZERO LDS, native v_cvt_pk_f32_fp8):
;   - 4 output rows per Wave32 (m = tgid*4 .. m+3), all sharing x_f32 and the
;     exact same scalar block scale row (since 4 | 128, (m>>7) is identical!).
;   - 256 K-elements per iteration (2 FP8 blocks of 128):
;       * Lanes 0..15  cover block kb   (8 FP8 bytes/lane = 128 bytes)
;       * Lanes 16..31 cover block kb+1 (8 FP8 bytes/lane = 128 bytes)
;       * 4 x GLOBAL_LOAD_B64 (1024B of W/wave/iter) + 2 x GLOBAL_LOAD_B128_DEV (x)
;       * 1 x S_LOAD_B64 loads both block scales; v_cndmask selects per-lane scale.
;   - Native hardware v_cvt_pk_f32_fp8_e32 (1 instruction per 2 FP8 weights!).
;
; Kernarg (40B):
;   +0x00: u64 y_out    (f32[M])
;   +0x08: u64 W_fp8    (u8[M, K])
;   +0x10: u64 S_f32    (f32[ceil(M/128), K/128])
;   +0x18: u64 x_f32    (f32[K])
;   +0x20: u32 M        (multiple of 4)
;   +0x24: u32 K        (multiple of 256)
; Launch: block_x = 32, grid_x = (M / 4) * 32 = M * 8, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 2, R_IMM(2)            ; s14 = m = tgid * 4
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance W0 = W + m * K, W1 = W0 + K, W2 = W1 + K, W3 = W2 + K
    R4_S_MUL_I32         15, 14, 13
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7]   = W0
    R4_S_ADD_CO_U32      20, 6, 13
    R4_S_ADD_CO_CI_U32   21, 7, R_IMM(0)            ; s[20:21] = W1
    R4_S_ADD_CO_U32      22, 20, 13
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)           ; s[22:23] = W2
    R4_S_ADD_CO_U32      24, 22, 13
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)           ; s[24:25] = W3

    ; Advance S_f32 by (m >> 7) * (K >> 7) * 4
    R4_S_LSHR_B32        15, 13, R_IMM(7)           ; s15 = K / 128
    R4_S_LSHR_B32        16, 14, R_IMM(7)           ; s16 = m >> 7
    R4_S_MUL_I32         16, 16, 15
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Loop setup: n_iters = K / 256
    R4_S_LSHR_B32        15, 13, R_IMM(8)           ; s15 = K / 256
    R4_S_MOV_B32         16, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     17, 256                    ; W stride = 256B
    R4_S_MOV_B32_LIT     26, 1024                   ; x stride = 256 * 4 = 1024B

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8  (W B64 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = lane * 32 (x B128 off)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = acc0
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = acc1
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = acc2
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = acc3

%macro G1250_V_CVT_PK_F32_FP8 2 ; vdst_pair, vsrc
    dd (0x7E000000 | (((%1) & 0xFF) << 17) | (0x6E << 9) | (0x100 | ((%2) & 0xFF)))
%endmacro

%macro FP8_DOT4 2 ; w_vgpr, x_base_vgpr
    G1250_V_CVT_PK_F32_FP8 26, %1
    R4_V_FMAC_F32_E32    24, R_VSRC(26), (%2 + 0)
    R4_V_FMAC_F32_E32    24, R_VSRC(27), (%2 + 1)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    G1250_V_CVT_PK_F32_FP8 26, %1
    R4_V_FMAC_F32_E32    24, R_VSRC(26), (%2 + 2)
    R4_V_FMAC_F32_E32    24, R_VSRC(27), (%2 + 3)
%endmacro

.k_lp:
    R4_S_LOAD_B64              18, 8, 0             ; s18 = scale_lo, s19 = scale_hi
    G1250_GLOBAL_LOAD_B128_DEV 8,  2, 10, 0         ; v[8:11]  = x[0..3]
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 10, 16        ; v[12:15] = x[4..7]
    R4_GLOBAL_LOAD_B64         16, 1, 6,  0         ; v[16:17] = W0 (8 FP8 bytes)
    R4_GLOBAL_LOAD_B64         18, 1, 20, 0         ; v[18:19] = W1
    R4_GLOBAL_LOAD_B64         20, 1, 22, 0         ; v[20:21] = W2
    R4_GLOBAL_LOAD_B64         22, 1, 24, 0         ; v[22:23] = W3
    R4_S_WAIT_KMCNT            0
    R4_S_WAIT_LOADCNT          0

    R4_V_MOV_B32_E32     28, 19
    R4_V_CMP_LE_U32_E32  R_IMM(16), 0
    R4_V_CNDMASK_B32_E32 7, 18, 28

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP8_DOT4             16, 8
    FP8_DOT4             17, 12
    R4_V_FMAC_F32_E32    3, R_VSRC(24), 7

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP8_DOT4             18, 8
    FP8_DOT4             19, 12
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 7

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP8_DOT4             20, 8
    FP8_DOT4             21, 12
    R4_V_FMAC_F32_E32    5, R_VSRC(24), 7

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP8_DOT4             22, 8
    FP8_DOT4             23, 12
    R4_V_FMAC_F32_E32    6, R_VSRC(24), 7

    R4_S_ADD_CO_U32      6,  6,  17
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 17
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(8)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    3, 24
    R4_WAVE32_SUM_F32    4, 24
    R4_WAVE32_SUM_F32    5, 24
    R4_WAVE32_SUM_F32    6, 24

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        19, 14, R_IMM(2)
    R4_V_MOV_B32_E32     24, 19
    G1250_GLOBAL_STORE_B32_DEV 24, 3, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 24, 4, 4, 4
    G1250_GLOBAL_STORE_B32_DEV 24, 5, 4, 8
    G1250_GLOBAL_STORE_B32_DEV 24, 6, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
