; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201: four native Q8_0 rows x one Q8_1 vector per Wave32.
; Kernarg (32B): { u64 out_f32, u64 weights, u64 input, u32 M, u32 K }
; M positive and even, K a positive multiple of 256, weights < 4 GiB.
; Launch: block_x = 32, grid_x = ceil(M / 4) * 32, lds_bytes = 0.
; Lane i handles block i of each 1024-element tile. Share the 40-byte
; activation across four 34-byte weight blocks; scale once per int32 dot.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 56, 0, 0x80
times (256 - 64) db 0

%macro LOAD_ROW 2
    R4_GLOBAL_LOAD_U16   %1, 2, %2, 0
    R4_GLOBAL_LOAD_B128  (%1+1), 2, %2, 2
    R4_GLOBAL_LOAD_B128  (%1+5), 2, %2, 18
%endmacro

%macro DOT_BLOCK 2
    R4_V_DOT4_I32_I8     52, R_VSRC(%2+1), R_VSRC(8), R_IMM(0)
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
%assign _word 1
%rep 7
    R4_V_DOT4_I32_I8     52, R_VSRC(%2+1+_word), R_VSRC(8+_word), R_VSRC(52)
%assign _word (_word+1)
%endrep
    R4_V_MUL_F32_E32     %2, R_VSRC(%2), 7
    R4_V_CVT_F32_I32_E32 52, R_VSRC(52)
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2), 52
%endmacro

%macro REDUCE_ROWS 1
    R4_V_ADD_F32_DPP     3, 3, 3, %1
    R4_V_ADD_F32_DPP     4, 4, 4, %1
    R4_V_ADD_F32_DPP     5, 5, 5, %1
    R4_V_ADD_F32_DPP     6, 6, 6, %1
%endmacro

    R4_S_LOAD_B256       4, 0, 0
    R4_S_LSHL_B32        2, S_TTMP9, R_IMM(2)
    R4_V_MUL_LO_U32      1, R_VSRC(0), R_IMM(40)
    R4_V_MUL_LO_U32      2, R_VSRC(0), R_IMM(34)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     14, (32*40)
    R4_S_MOV_B32_LIT     15, (32*34)
    R4_S_WAIT_KMCNT      0

    R4_S_SUB_CO_U32      3, 10, 2
    R4_S_LSHR_B32        11, 11, R_IMM(5)
    R4_S_MUL_I32         12, 11, R_IMM(34)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      16, 6, 13
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 12
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_CMP_GE_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC1    .four_rows
    R4_S_MOV_B32         12, R_IMM(0)
.four_rows:
    R4_S_ADD_CO_U32      20, 18, 12
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 12
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

.tile:
    R4_V_CMP_GT_U32_E32  11, 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_GLOBAL_LOAD_B32   7, 1, 8, 0
    R4_GLOBAL_LOAD_B128  8, 1, 8, 8
    R4_GLOBAL_LOAD_B128  12, 1, 8, 24
    LOAD_ROW             16, 16
    LOAD_ROW             25, 18
    LOAD_ROW             34, 20
    LOAD_ROW             43, 22
    R4_V_ADD_NC_U32_E32  1, 14, 1
    R4_V_ADD_NC_U32_E32  2, 15, 2
    R4_S_WAIT_LOADCNT    9
    DOT_BLOCK            3, 16
    R4_S_WAIT_LOADCNT    6
    DOT_BLOCK            4, 25
    R4_S_WAIT_LOADCNT    3
    DOT_BLOCK            5, 34
    R4_S_WAIT_LOADCNT    0
    DOT_BLOCK            6, 43
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_CMP_LT_U32      R_IMM(32), 11
    R4_S_CBRANCH_SCC0    .reduce
    R4_S_SUB_CO_U32      11, 11, R_IMM(32)
    R4_S_BRANCH          .tile

.reduce:
    REDUCE_ROWS          0x00B1
    REDUCE_ROWS          0x004E
    REDUCE_ROWS          0x0164
    REDUCE_ROWS          0x0168
    R4_V_MOV_B32_E32     1, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 1, 3
    R4_DS_BPERMUTE_B32   9, 1, 4
    R4_DS_BPERMUTE_B32   10, 1, 5
    R4_DS_BPERMUTE_B32   11, 1, 6
    R4_S_LSHL_B32        2, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2, 2
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_ADD_F32_E32     3, R_VSRC(3), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 10
    R4_V_ADD_F32_E32     6, R_VSRC(6), 11
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
    R4_GLOBAL_STORE_B32  2, 4, 4, 4
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC1    .done
    R4_GLOBAL_STORE_B32  2, 5, 4, 8
    R4_GLOBAL_STORE_B32  2, 6, 4, 12
.done:
    R4_S_ENDPGM
