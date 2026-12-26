; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q4_0.asm - RDNA4 (gfx1201) DP4A 4-Row Q4_0 x Q8_1 GEMV
; Computes 4 output rows/Wave32 sharing x_q8_1 in registers + Zero-LDS DPP!
; Kernarg (32B): { u64 y, u64 W_q4_0, u64 x_q8_1, u32 M, u32 K } (M%4==0, K%256==0)
; Launch: block_x = 32, grid_x = (M / 4) * 32 = M * 8
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

%macro Q4_0_DP4A8 3                 ; acc_v, dw_v, qs_v
    R4_V_AND_B32_E32     26, 26, %3
    R4_V_DOT4_I32_I8     26, R_VSRC(26), R_VSRC(16), R_IMM(0)
    R4_V_LSHRREV_B32_E32 27, R_IMM(4), %3
    R4_V_AND_B32_E32     27, 26, 27
    R4_V_DOT4_I32_I8     26, R_VSRC(27), R_VSRC(17), R_VSRC(26)
    R4_V_CVT_F32_I32_E32 26, R_VSRC(26)
    R4_V_MUL_F32_E32     26, R_VSRC(14), 26
    R4_V_FMAC_F32_E32    26, R_FN2, 15
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2), 26
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LSHL_B32        2, 2, R_IMM(2)             ; row0 = tgid * 4
    R4_S_LOAD_B256       4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(5)
    R4_S_MUL_I32         13, 12, R_IMM(18)
    R4_S_LSHR_B32        12, 11, R_IMM(8)

    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 6, 13
    R4_S_ADD_CO_CI_U32   19, 7, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 13
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 13
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 144
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)

    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(18)
    R4_V_AND_B32_E32     6, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 6
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 6
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

.blk_loop:
    R4_GLOBAL_LOAD_B64   14, 10, 8, 0               ; v14=dx, v15=sx
    R4_GLOBAL_LOAD_B32   16, 11, 8, 0               ; qx_lo
    R4_GLOBAL_LOAD_B32   17, 11, 8, 16              ; qx_hi
    R4_GLOBAL_LOAD_U16   18, 12, 6, 0               ; dw0
    R4_GLOBAL_LOAD_B32   22, 13, 6, 0               ; qs0
    R4_GLOBAL_LOAD_U16   19, 12, 18, 0              ; dw1
    R4_GLOBAL_LOAD_B32   23, 13, 18, 0              ; qs1
    R4_GLOBAL_LOAD_U16   20, 12, 20, 0              ; dw2
    R4_GLOBAL_LOAD_B32   24, 13, 20, 0              ; qs2
    R4_GLOBAL_LOAD_U16   21, 12, 22, 0              ; dw3
    R4_GLOBAL_LOAD_B32   25, 13, 22, 0              ; qs3
    R4_S_WAIT_LOADCNT    0

    Q4_0_DP4A8           1, 18, 22
    Q4_0_DP4A8           2, 19, 23
    Q4_0_DP4A8           4, 20, 24
    Q4_0_DP4A8           5, 21, 25

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 16
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop

    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0168
    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_DS_BPERMUTE_B32   9, 7, 2
    R4_DS_BPERMUTE_B32   10, 7, 4
    R4_DS_BPERMUTE_B32   11, 7, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 9
    R4_V_ADD_F32_E32     4, R_VSRC(4), 10
    R4_V_ADD_F32_E32     5, R_VSRC(5), 11

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1, 4, 0
    R4_GLOBAL_STORE_B32  6, 2, 4, 4
    R4_GLOBAL_STORE_B32  6, 4, 4, 8
    R4_GLOBAL_STORE_B32  6, 5, 4, 12
    R4_S_ENDPGM
