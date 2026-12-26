; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_bf16.asm - RDNA4 (gfx1201) B=1 & B=4 Vectorized BF16 GEMV
; Uses GLOBAL_LOAD_B64 (4 BF16s/lane = 128 elems/iter) + B128 for x + DPP sum!
;
; Kernarg (48B):
;   +0x00: u64 y_base
;   +0x08: u64 W_bf16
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

    R4_S_MOV_B32         27, 26                     ; s27 = n_tok (4, 5, or 6)
    R4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    R4_S_LSHL_B32        13, 11, R_IMM(1)           ; row_bytes = K * 2
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 256                    ; 128 * 2 bytes per iter for W_bf16
    R4_S_MOV_B32_LIT     17, 512                    ; 128 * 4 bytes per iter for x_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000             ; BF16 hi-half mask

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = lane * 8 (W b64)
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 0             ; v6 = lane * 16 (x b128)

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b4_mode

    ; === B = 1 Mode ===
.lp1:
    R4_GLOBAL_LOAD_B64   8, 3, 6, 0                 ; v[8:9] = 4 BF16 weights
    R4_GLOBAL_LOAD_B128  12, 6, 8, 0                ; v[12:15] = 4 F32 inputs
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 8           ; w0
    R4_V_AND_B32_E32     11, 26, 8                  ; w1
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 13
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 9           ; w2
    R4_V_AND_B32_E32     11, 26, 9                  ; w3
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 15

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp1

    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM

    ; === B = 4/5/6 Mode (reads W_bf16 ONCE for all n_tok tokens, 3+3 overlapped x-loads!) ===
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
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)

.lp4:
    R4_GLOBAL_LOAD_B64   8, 3, 6, 0                 ; v[8:9] = 4 BF16 weights (ONCE!)
    R4_GLOBAL_LOAD_B128  12, 6, 8, 0                ; x0[4]
    R4_GLOBAL_LOAD_B128  16, 6, 18, 0               ; x1[4]
    R4_GLOBAL_LOAD_B128  20, 6, 20, 0               ; x2[4]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 8           ; w0
    R4_V_AND_B32_E32     29, 26, 8                  ; w1
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 9           ; w2
    R4_V_AND_B32_E32     31, 26, 9                  ; w3

    R4_V_FMAC_F32_E32    1, R_VSRC(28), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 13
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 15
    R4_GLOBAL_LOAD_B128  12, 6, 22, 0               ; x3[4]

    R4_V_FMAC_F32_E32    2, R_VSRC(28), 16
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 17
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 18
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 19
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_skip_ld4
    R4_GLOBAL_LOAD_B128  16, 6, 28, 0               ; x4[4]
.bf_skip_ld4:

    R4_V_FMAC_F32_E32    4, R_VSRC(28), 20
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 21
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 22
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 23
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_skip_ld5
    R4_GLOBAL_LOAD_B128  20, 6, 30, 0               ; x5[4]
.bf_skip_ld5:

    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    5, R_VSRC(28), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 13
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 15

    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_skip_c45
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 17
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 18
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 19

    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_skip_c45
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 20
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 21
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 22
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 23
.bf_skip_c45:

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp4

    ; Zero-LDS Wave32 DPP reduction across all 6 accumulators (1 wait total!)
%macro BF_DPP_RED 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro
    BF_DPP_RED           1
    BF_DPP_RED           2
    BF_DPP_RED           4
    BF_DPP_RED           5
    BF_DPP_RED           7
    BF_DPP_RED           10
    R4_V_MOV_B32_E32     12, R_IMM(64)
    R4_DS_BPERMUTE_B32   13, 12, 1
    R4_DS_BPERMUTE_B32   14, 12, 2
    R4_DS_BPERMUTE_B32   15, 12, 4
    R4_DS_BPERMUTE_B32   16, 12, 5
    R4_DS_BPERMUTE_B32   17, 12, 7
    R4_DS_BPERMUTE_B32   18, 12, 10
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 13
    R4_V_ADD_F32_E32     2, R_VSRC(2), 14
    R4_V_ADD_F32_E32     4, R_VSRC(4), 15
    R4_V_ADD_F32_E32     5, R_VSRC(5), 16
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 5, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 7, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 10, 4, 0
.bf_done:
    R4_S_ENDPGM
