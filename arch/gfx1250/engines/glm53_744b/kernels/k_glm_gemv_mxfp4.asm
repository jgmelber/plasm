; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_gemv_mxfp4.asm - High-BW 4-Row Zero-LDS OCP MXFP4 GEMV
;
; Computes y[m] = dot(dequant_mxfp4(W[m, :]), x[:]) for m = 0..M-1.
; Used for Dense MLP down (M=6144, K=1536) and Shared Expert down (M=6144, K=256).
;
; Kernarg (40B):
;   +0x00: u64 y_out    (f32[M])
;   +0x08: u64 W_fp4    (u8[M, K/2])
;   +0x10: u64 S_e8m0   (u8[M, K/32])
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

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B64        12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 2, R_IMM(2)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHR_B32        15, 13, R_IMM(1)
    R4_S_MUL_I32         16, 14, 15
    R4_S_ADD_CO_U32      6,  6,  16
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 6,  15
    R4_S_ADD_CO_CI_U32   21, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 15
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 15
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)

    R4_S_LSHR_B32        15, 13, R_IMM(5)
    R4_S_MUL_I32         16, 14, 15
    R4_S_ADD_CO_U32      8,  8,  16
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      26, 8,  15
    R4_S_ADD_CO_CI_U32   27, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 15
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 15
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)

    R4_S_LSHR_B32        15, 13, R_IMM(8)
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32_LIT     17, 128
    R4_S_MOV_B32_LIT     18, 1024
    R4_S_MOV_B32_LIT     32, 0x3F000000
    R4_S_MOV_B32_LIT     33, 0xBF000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

%macro FP4_DOT8_GM 2
    %assign _n 0
    %rep 8
    %if _n > 0
    R4_V_LSHRREV_B32_E32 %1, R_IMM(4), %1
    %endif
    R4_V_AND_B32_E32     25, R_IMM(7), %1
    R4_V_LSHLREV_B32_E32 26, R_IMM(22), 25
    R4_V_ADD_NC_U32_E32  26, 32, 26
    R4_V_ADD_F32_E32     27, 33, 26
    R4_V_ADD_F32_E32     27, R_VSRC(27), 27
    R4_V_CMP_GT_U32_E32  R_IMM(2), 25
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 27
    R4_V_AND_B32_E32     28, R_IMM(8), %1
    R4_V_LSHLREV_B32_E32 28, R_IMM(28), 28
    R4_V_OR_B32_E32      26, R_VSRC(26), 28
    R4_V_FMAC_F32_E32    24, R_VSRC(26), (%2 + _n)
    %assign _n _n + 1
    %endrep
%endmacro

.k_lp:
    G1250_GLOBAL_LOAD_B128_DEV 8,  2, 10, 0
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 10, 16
    R4_GLOBAL_LOAD_B32   16, 1, 6,  0
    R4_GLOBAL_LOAD_B32   17, 1, 20, 0
    R4_GLOBAL_LOAD_B32   18, 1, 22, 0
    R4_GLOBAL_LOAD_B32   19, 1, 24, 0
    R4_GLOBAL_LOAD_U8    20, 3, 8,  0
    R4_GLOBAL_LOAD_U8    21, 3, 26, 0
    R4_GLOBAL_LOAD_U8    22, 3, 28, 0
    R4_GLOBAL_LOAD_U8    23, 3, 30, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 20, R_IMM(23), 20
    R4_V_LSHLREV_B32_E32 21, R_IMM(23), 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(23), 22
    R4_V_LSHLREV_B32_E32 23, R_IMM(23), 23

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP4_DOT8_GM          16, 8
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 20

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP4_DOT8_GM          17, 8
    R4_V_FMAC_F32_E32    5, R_VSRC(24), 21

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP4_DOT8_GM          18, 8
    R4_V_FMAC_F32_E32    6, R_VSRC(24), 22

    R4_V_MOV_B32_E32     24, R_IMM(0)
    FP4_DOT8_GM          19, 8
    R4_V_FMAC_F32_E32    7, R_VSRC(24), 23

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
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(8)
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, R_IMM(8)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    4, 24
    R4_WAVE32_SUM_F32    5, 24
    R4_WAVE32_SUM_F32    6, 24
    R4_WAVE32_SUM_F32    7, 24

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        20, 14, R_IMM(2)
    R4_V_MOV_B32_E32     24, 20
    G1250_GLOBAL_STORE_B32_DEV 24, 4, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 24, 5, 4, 4
    G1250_GLOBAL_STORE_B32_DEV 24, 6, 4, 8
    G1250_GLOBAL_STORE_B32_DEV 24, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
