; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Minimal R=1 version of b128 Q4_K (8 lanes/SB, 2 iters for K=2048, 32 VGPRs)
bits 64
%include "rdna2_gfx1030.inc"
RDNA4_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

%macro Q4K_COMP 3                   ; H_vbase, Q_vbase, acc_v
    R4_V_CVT_F32_F16_E32 36, R_VSRC(%1)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    R4_V_CVT_F32_F16_E32 37, R_VSRC(%1)

    R4_V_AND_B32_E32     38, 50, (%1 + 1)
    R4_V_AND_B32_E32     39, 51, (%1 + 3)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(2), (%1 + 1)
    R4_V_AND_B32_E32     %1, 52, %1
    R4_V_OR_B32_E32      39, R_VSRC(39), %1
    R4_V_CMP_LE_U32_E32  R_IMM(2), 7
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(38), 39

    R4_V_AND_B32_E32     38, 50, (%1 + 2)
    R4_V_LSHRREV_B32_E32 39, R_IMM(4), (%1 + 3)
    R4_V_AND_B32_E32     39, 51, 39
    R4_V_LSHRREV_B32_E32 (%1 + 1), R_IMM(2), (%1 + 2)
    R4_V_AND_B32_E32     (%1 + 1), 52, (%1 + 1)
    R4_V_OR_B32_E32      39, R_VSRC(39), (%1 + 1)
    R4_V_CNDMASK_B32_E32 (%1 + 3), R_VSRC(38), 39

    R4_V_BFE_U32         (%1 + 1), R_VSRC(%1), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         (%1 + 2), R_VSRC(%1 + 3), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         38, R_VSRC(%1), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         39, R_VSRC(%1 + 3), R_VSRC(6), R_IMM(8)
    R4_V_CVT_F32_U32_E32 (%1 + 1), R_VSRC(%1 + 1)
    R4_V_CVT_F32_U32_E32 (%1 + 2), R_VSRC(%1 + 2)
    R4_V_CVT_F32_U32_E32 38, R_VSRC(38)
    R4_V_CVT_F32_U32_E32 39, R_VSRC(39)
    R4_V_MUL_F32_E32     (%1 + 1), R_VSRC(36), (%1 + 1)
    R4_V_MUL_F32_E32     (%1 + 2), R_VSRC(37), (%1 + 2)
    R4_V_MUL_F32_E32     38, R_VSRC(36), 38
    R4_V_MUL_F32_E32     39, R_VSRC(37), 39

    R4_V_AND_B32_E32     37, 51, (%2 + 0)
    R4_V_DOT4_I32_I8     36, R_VSRC(12), R_VSRC(37), R_IMM(0)
    R4_V_AND_B32_E32     37, 51, (%2 + 1)
    R4_V_DOT4_I32_I8     36, R_VSRC(13), R_VSRC(37), R_VSRC(36)
    R4_V_AND_B32_E32     37, 51, (%2 + 2)
    R4_V_DOT4_I32_I8     36, R_VSRC(14), R_VSRC(37), R_VSRC(36)
    R4_V_AND_B32_E32     37, 51, (%2 + 3)
    R4_V_DOT4_I32_I8     36, R_VSRC(15), R_VSRC(37), R_VSRC(36)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(%1 + 1), 8
    R4_V_FMAC_F32_E32    %3, R_VSRC(37), 36
    R4_V_MUL_F32_E32     37, R_VSRC(%1 + 2), 9
    R4_V_FMAC_F32_E32    %3, R_FN05, 37

    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%2 + 0)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_DOT4_I32_I8     36, R_VSRC(16), R_VSRC(37), R_IMM(0)
    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%2 + 1)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_DOT4_I32_I8     36, R_VSRC(17), R_VSRC(37), R_VSRC(36)
    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%2 + 2)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_DOT4_I32_I8     36, R_VSRC(18), R_VSRC(37), R_VSRC(36)
    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%2 + 3)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_DOT4_I32_I8     36, R_VSRC(19), R_VSRC(37), R_VSRC(36)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(38), 10
    R4_V_FMAC_F32_E32    %3, R_VSRC(37), 36
    R4_V_MUL_F32_E32     37, R_VSRC(39), 11
    R4_V_FMAC_F32_E32    %3, R_FN05, 37
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       32, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        45, 2, R_IMM(9)            ; u = tgid_x >> 9
    R4_S_LSHL_B32        45, 45, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 45
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 45
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 45
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        45, 32, 0
    R4_S_LOAD_B32        40, 34, 0
    R4_S_LOAD_B32        41, 36, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 38, R_IMM(8)
    R4_S_LSHR_B32        42, 38, R_IMM(10)
    R4_S_MOV_B32_LIT     14, 144
    R4_S_MUL_I32         13, 12, 14
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14

    R4_S_MOV_B32_LIT     43, 511
    R4_S_AND_B32         43, 2, 43
    R4_S_MUL_I32         14, 45, 39
    R4_S_MUL_I32         15, 43, 13
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      16, 6, 14
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      24, 8, 14
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 576
    R4_S_MOV_B32_LIT     54, 1280
    R4_S_MUL_I32         55, 42, 53
    R4_S_SUB_CO_U32      55, R_IMM(0), 55
    R4_S_MUL_I32         56, 42, 54
    R4_S_SUB_CO_U32      56, R_IMM(0), 56

    R4_V_LSHRREV_B32_E32 36, R_IMM(3), 0
    R4_V_AND_B32_E32     37, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 37
    R4_V_AND_B32_E32     38, R_IMM(1), 37
    R4_S_MOV_B32_LIT     14, 144
    R4_V_MUL_LO_U32      1, R_VSRC(36), 14
    R4_V_LSHLREV_B32_E32 39, R_IMM(4), 37
    R4_V_ADD_NC_U32_E32  2, R_IMM(16), 39
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      3, R_VSRC(36), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      39, R_VSRC(7), 14
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 39
    R4_V_LSHLREV_B32_E32 39, R_IMM(4), 38
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 39
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4
    R4_V_AND_B32_E32     5, R_IMM(1), 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_ADD_NC_U32_E32  6, R_IMM(8), 5

    R4_S_MOV_B32         46, R_IMM(0)
.tok_loop:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_all
    R4_S_AND_B32         14, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_tok

    R4_V_MOV_B32_E32     28, R_IMM(0)               ; acc_g
    R4_V_MOV_B32_E32     29, R_IMM(0)               ; acc_u
    R4_S_MOV_B32         47, R_IMM(0)
.grp_loop:
    R4_GLOBAL_LOAD_B64   8,  3, 10, 0
    R4_GLOBAL_LOAD_B128  12, 4, 10, 0
    R4_GLOBAL_LOAD_B64   10, 3, 10, 40
    R4_GLOBAL_LOAD_B128  16, 4, 10, 40
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0
    R4_GLOBAL_LOAD_B128  24, 2, 16, 0
    R4_S_WAIT_LOADCNT    0
    Q4K_COMP             20, 24, 28
    R4_GLOBAL_LOAD_B128  20, 1, 24, 0
    R4_GLOBAL_LOAD_B128  24, 2, 24, 0
    R4_S_WAIT_LOADCNT    0
    Q4K_COMP             20, 24, 29

    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    R4_V_ADD_NC_U32_E32  1, 55, 1
    R4_V_ADD_NC_U32_E32  2, 55, 2
    R4_V_ADD_NC_U32_E32  3, 56, 3
    R4_V_ADD_NC_U32_E32  4, 56, 4

    R4_V_ADD_F32_DPP     28, 28, 28, 0x00B1
    R4_V_ADD_F32_DPP     28, 28, 28, 0x004E
    R4_V_ADD_F32_DPP     28, 28, 28, 0x0164
    R4_V_ADD_F32_DPP     28, 28, 28, 0x0168
    R4_V_ADD_F32_DPP     29, 29, 29, 0x00B1
    R4_V_ADD_F32_DPP     29, 29, 29, 0x004E
    R4_V_ADD_F32_DPP     29, 29, 29, 0x0164
    R4_V_ADD_F32_DPP     29, 29, 29, 0x0168
    R4_V_MOV_B32_E32     36, R_IMM(64)
    R4_DS_BPERMUTE_B32   20, 36, 28
    R4_DS_BPERMUTE_B32   21, 36, 29
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     28, R_VSRC(28), 20
    R4_V_ADD_F32_E32     29, R_VSRC(29), 21

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MUL_F32_LIT     36, 0xBFB8AA3B, 28
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     36, R_VSRC(36)
    R4_V_MUL_F32_E32     36, R_VSRC(28), 36
    R4_V_MUL_F32_E32     36, R_VSRC(36), 29
    R4_S_AND_B32         48, 41, R_IMM(7)
    R4_S_LSHL_B32        48, 48, R_IMM(11)
    R4_S_LSHL_B32        49, 43, R_IMM(2)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_LSHL_B32        49, 46, R_IMM(14)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_ADD_CO_U32      48, 4, 48
    R4_S_ADD_CO_CI_U32   49, 5, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
    R4_GLOBAL_STORE_B32  37, 36, 48, 0
    R4_S_MOV_B32         S_EXEC_LO, 14

.next_tok:
    R4_S_LSHR_B32        40, 40, R_IMM(1)
    R4_S_LSHR_B32        41, 41, R_IMM(4)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(1)
    R4_S_BRANCH          .tok_loop
.done_all:
    R4_S_ENDPGM
