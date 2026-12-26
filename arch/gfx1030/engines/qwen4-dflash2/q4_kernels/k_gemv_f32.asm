; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_f32.asm - RDNA4 (gfx1201) B=1 & B=4 Vectorized F32 GEMV
; Kernarg (48B):
;   +0x00: u64 y_base
;   +0x08: u64 W_f32
;   +0x10: u64 x_base
;   +0x18: u32 M
;   +0x1C: u32 K              (multiple of 128)
;   +0x20: u32 y_stride_bytes (0 => B=1 mode; >0 => B=4 mode reading W ONCE!)
;   +0x24: u32 x_stride_bytes
; Launch: block_x = 32, grid_x = M * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B128       24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    R4_S_LSHL_B32        13, 11, R_IMM(2)           ; row_bytes = K * 4
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 512                    ; 128 * 4 bytes per iter
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16 (b128)

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b4_mode

    ; === B = 1 Mode ===
.lp1:
    R4_GLOBAL_LOAD_B128  4, 3, 6, 0
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 11
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp1

%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
%assign _stride (_stride >> 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM

    ; === B = 4/5/6 Mode (reads W_f32 ONCE for all n_tok tokens!) ===
.b4_mode:
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      28, 22, 25
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

.lp4:
    R4_GLOBAL_LOAD_B128  8, 3, 6, 0                 ; v[8:11]  = W[4] (ONCE!)
    R4_GLOBAL_LOAD_B128  12, 3, 8, 0                ; v[12:15] = x0[4]
    R4_GLOBAL_LOAD_B128  16, 3, 18, 0               ; v[16:19] = x1[4]
    R4_GLOBAL_LOAD_B128  20, 3, 20, 0               ; v[20:23] = x2[4]
    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    1, R_VSRC(8), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(9), 13
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 15
    R4_GLOBAL_LOAD_B128  12, 3, 22, 0               ; x3[4]

    R4_V_FMAC_F32_E32    2, R_VSRC(8), 16
    R4_V_FMAC_F32_E32    2, R_VSRC(9), 17
    R4_V_FMAC_F32_E32    2, R_VSRC(10), 18
    R4_V_FMAC_F32_E32    2, R_VSRC(11), 19
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .f32_skip_ld4
    R4_GLOBAL_LOAD_B128  16, 3, 28, 0               ; x4[4]
.f32_skip_ld4:

    R4_V_FMAC_F32_E32    4, R_VSRC(8), 20
    R4_V_FMAC_F32_E32    4, R_VSRC(9), 21
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 22
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 23
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .f32_skip_ld5
    R4_GLOBAL_LOAD_B128  20, 3, 30, 0               ; x5[4]
.f32_skip_ld5:

    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    5, R_VSRC(8), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(9), 13
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(11), 15

    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .f32_skip_c45
    R4_V_FMAC_F32_E32    6, R_VSRC(8), 16
    R4_V_FMAC_F32_E32    6, R_VSRC(9), 17
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 18
    R4_V_FMAC_F32_E32    6, R_VSRC(11), 19

    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .f32_skip_c45
    R4_V_FMAC_F32_E32    7, R_VSRC(8), 20
    R4_V_FMAC_F32_E32    7, R_VSRC(9), 21
    R4_V_FMAC_F32_E32    7, R_VSRC(10), 22
    R4_V_FMAC_F32_E32    7, R_VSRC(11), 23
.f32_skip_c45:

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 16
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 16
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 16
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp4

%macro F32_DPP_RED 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro
    F32_DPP_RED          1
    F32_DPP_RED          2
    F32_DPP_RED          4
    F32_DPP_RED          5
    F32_DPP_RED          6
    F32_DPP_RED          7
    R4_V_MOV_B32_E32     8, R_IMM(64)
    R4_DS_BPERMUTE_B32   9, 8, 1
    R4_DS_BPERMUTE_B32   10, 8, 2
    R4_DS_BPERMUTE_B32   11, 8, 4
    R4_DS_BPERMUTE_B32   12, 8, 5
    R4_DS_BPERMUTE_B32   13, 8, 6
    R4_DS_BPERMUTE_B32   14, 8, 7
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 10
    R4_V_ADD_F32_E32     4, R_VSRC(4), 11
    R4_V_ADD_F32_E32     5, R_VSRC(5), 12
    R4_V_ADD_F32_E32     6, R_VSRC(6), 13
    R4_V_ADD_F32_E32     7, R_VSRC(7), 14

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 5, 4, 0
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .f32_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 6, 4, 0
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .f32_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 7, 4, 0
.f32_done:
    R4_S_ENDPGM
