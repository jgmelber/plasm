; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_gemv_bf16.asm - Zero-LDS High-Occupancy BF16 2-Row GEMV
;
; 1 Wave32 (block_x=32) per 2 output rows, ZERO LDS, ZERO R4_S_BARRIER,
; ONLY 24 VGPRs (maximum wave occupancy on gfx1250!) and exact s_wait_loadcnt 0!
; Launch: block_x = 32, grid_x = (N / 2) * 32 = N * 16, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B32        12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 2, R_IMM(1)
    R4_S_CMP_LT_U32      13, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_S_LSHL_B32        14, 11, R_IMM(1)
    R4_S_MUL_I32         15, 13, 14
    R4_S_ADD_CO_U32      8, 8, 15
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      16, 8, 14
    R4_S_ADD_CO_CI_U32   17, 9, R_IMM(0)

    R4_S_LSHR_B32        18, 11, R_IMM(8)           ; K / 256
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_MOV_B32_LIT     20, 512
    R4_S_MOV_B32_LIT     21, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)

.k_lp:
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_LOAD_B128  4,  1, 6,  0
    R4_GLOBAL_LOAD_B128  8,  1, 8,  0
    R4_GLOBAL_LOAD_B128  12, 1, 16, 0
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), (4 + _p)
    R4_V_AND_B32_E32     17, 21, (4 + _p)
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), (8 + _p)
    R4_V_AND_B32_E32     19, 21, (8 + _p)
    R4_V_FMAC_F32_E32    2, R_VSRC(16), 18
    R4_V_FMAC_F32_E32    2, R_VSRC(17), 19
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), (12 + _p)
    R4_V_AND_B32_E32     19, 21, (12 + _p)
    R4_V_FMAC_F32_E32    3, R_VSRC(16), 18
    R4_V_FMAC_F32_E32    3, R_VSRC(17), 19
    %assign _p _p + 1
    %endrep

    R4_S_ADD_CO_U32      6,  6,  20
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 20
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 18
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    2, 16
    R4_WAVE32_SUM_F32    3, 16

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .epilogue_relu2_bf16

    R4_S_LSHL_B32        15, 13, R_IMM(2)
    R4_V_MOV_B32_E32     1, 15
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 4, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.epilogue_relu2_bf16:
    R4_V_MAX_NUM_F32_E32 2, R_IMM(0), 2
    R4_V_MAX_NUM_F32_E32 3, R_IMM(0), 3
    R4_V_MUL_F32_E32     2, R_VSRC(2), 2
    R4_V_MUL_F32_E32     3, R_VSRC(3), 3

    R4_S_MOV_B32_LIT     23, 0x00007FFF
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 2
    R4_V_AND_B32_E32     6, R_IMM(1), 6
    R4_V_ADD_NC_U32_E32  2, 23, 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(6), 2
    R4_V_LSHRREV_B32_E32 2, R_IMM(16), 2

    R4_V_LSHRREV_B32_E32 7, R_IMM(16), 3
    R4_V_AND_B32_E32     7, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  3, 23, 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(7), 3
    R4_V_AND_B32_E32     3, 21, 3

    R4_V_OR_B32_E32      2, R_VSRC(2), 3
    R4_S_LSHL_B32        15, 13, R_IMM(1)
    R4_V_MOV_B32_E32     1, 15
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
