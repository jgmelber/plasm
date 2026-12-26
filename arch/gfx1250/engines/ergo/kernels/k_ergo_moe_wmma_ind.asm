; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_moe_wmma_ind.asm
;   High-Occupancy GPU-Indirect Hardware OCP MXFP4 WMMA (M=1, exact waitcnt 0)
;
; Launches 8 * (N/16) Wave32s covering all 8 top-k slots simultaneously,
; 40 VGPRs, exact s_wait_loadcnt 0 (100% bit-exact deterministic!).
; Launch: block_x = 32, grid_x = 8 * (N / 16) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        20, 16, R_IMM(4)
    R4_S_SUB_CO_U32      21, 20, R_IMM(1)
    R4_S_AND_B32         22, 2, 21
    R4_S_LSHR_B32        23, 2, R_IMM(8)
    R4_S_MOV_B32_LIT     24, 4096
    R4_S_CMP_EQ_U32      16, 24
    R4_S_CBRANCH_SCC1    .got_slot
    R4_S_LSHR_B32        23, 2, R_IMM(9)
.got_slot:

    R4_S_LSHL_B32        24, 23, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 24
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        25, 14, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, R_IMM(64)
    R4_S_CBRANCH_SCC1    .is_local
    R4_S_ENDPGM
.is_local:

    R4_S_LSHL_B32        26, 25, R_IMM(24)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        26, 25, R_IMM(20)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_LSHL_B32        26, 16, R_IMM(2)
    R4_S_MUL_I32         26, 23, 26
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHR_B32        27, 17, R_IMM(1)
    R4_S_LSHR_B32        28, 17, R_IMM(5)

    R4_S_AND_B32         26, 18, R_IMM(2)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .a_ready
    R4_S_MUL_I32         26, 23, 27
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MUL_I32         26, 23, 28
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
.a_ready:

    R4_S_LSHL_B32        29, 22, R_IMM(4)
    R4_S_MUL_I32         26, 29, 27
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MUL_I32         26, 29, 28
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 2
    R4_V_MUL_LO_U32      7, R_VSRC(1), 27
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 3
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MUL_LO_U32      34, R_VSRC(1), 28

    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_V_MOV_B32_E32     30, R_IMM(0)
    R4_V_MOV_B32_E32     31, R_IMM(0)

    R4_S_LSHR_B32        32, 17, R_IMM(7)
    R4_S_MOV_B32         33, R_IMM(0)
    R4_S_MOV_B32         34, R_IMM(64)
    R4_S_MOV_B32         35, R_IMM(4)
    R4_S_MOV_B32_LIT     39, 0xFF0000FF
    R4_S_MOV_B32_LIT     40, 0x0000FF00
    R4_S_MOV_B32_LIT     41, 0x00FF0000

.k_lp:
    G1250_S_WAIT_ALU 0xcf9f  ; gfx1250 hazard: va_vdst(12)
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16
    G1250_S_WAIT_ALU 0xaf9f  ; gfx1250 hazard: va_vdst(10)
    R4_GLOBAL_LOAD_B128  16, 7,  8,  0
    R4_GLOBAL_LOAD_B128  20, 7,  8,  16
    G1250_S_WAIT_ALU 0x9f9f  ; gfx1250 hazard: va_vdst(9)
    R4_GLOBAL_LOAD_B32   4,  6,  10, 0
    G1250_S_WAIT_ALU 0x8f9f  ; gfx1250 hazard: va_vdst(8)
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_AND_B32_E32     35, 40, 4
    R4_V_LSHLREV_B32_E32 35, R_IMM(8), 35
    R4_V_AND_B32_E32     36, 41, 4
    R4_V_LSHRREV_B32_E32 36, R_IMM(8), 36
    R4_V_AND_B32_E32     4,  39, 4
    R4_V_OR_B32_E32      4,  R_VSRC(4), 35
    R4_V_OR_B32_E32      4,  R_VSRC(4), 36

    R4_V_AND_B32_E32     35, 40, 5
    R4_V_LSHLREV_B32_E32 35, R_IMM(8), 35
    R4_V_AND_B32_E32     36, 41, 5
    R4_V_LSHRREV_B32_E32 36, R_IMM(8), 36
    R4_V_AND_B32_E32     5,  39, 5
    R4_V_OR_B32_E32      5,  R_VSRC(5), 35
    R4_V_OR_B32_E32      5,  R_VSRC(5), 36

    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5

    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 35
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_CMP_LT_U32      33, 32
    R4_S_CBRANCH_SCC1    .k_lp

    R4_S_AND_B32         26, 18, R_IMM(1)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_relu2
    R4_V_MAX_NUM_F32_E32 24, R_IMM(0), 24
    R4_V_MUL_F32_E32     24, R_VSRC(24), 24
.no_relu2:

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_NC_U32_E32  35, 29, 0
    R4_V_LSHLREV_B32_E32 35, R_IMM(2), 35
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  35, 24, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
