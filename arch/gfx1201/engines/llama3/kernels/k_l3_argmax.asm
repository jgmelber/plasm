; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Wave32 argmax. Resolve equal logits by minimum global id, including
; ties across grid strides, lanes and first-pass workgroups.
; +0 u64 out (f32 value, u32 id per wave), +8 u64 input, +16 u32 count
; +20 u32 first_id (UINT32_MAX for pair input), +24 u32 grid_x
; Pass 1: logits -> partials. Pass 2: partials -> one pair, grid_x=32.
; block_x=32, no LDS. v1:v2 is the winner, v4:v5 is the challenger.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

%macro KEEP_BEST 0
    R4_V_CMP_LT_U32_E32     R_VSRC(5), 2
    R4_S_MOV_B32            14, S_VCC_LO
    R4_V_CMP_LT_F32_E32     R_VSRC(4), 1
    R4_S_AND_NOT1_B32       14, 14, S_VCC_LO
    R4_V_CMP_GT_F32_E32     R_VSRC(4), 1
    R4_S_OR_B32             S_VCC_LO, S_VCC_LO, 14
    R4_V_CNDMASK_B32_E32    1, R_VSRC(1), 4
    R4_V_CNDMASK_B32_E32    2, R_VSRC(2), 5
%endmacro

    R4_S_MOV_B32            2, S_TTMP9
    R4_S_LOAD_B256          4, 0, 0
    R4_S_LSHL_B32           12, 2, R_IMM(5)
    R4_V_ADD_NC_U32_E32     3, 12, 0
    R4_V_MOV_B32_LIT        1, 0xff800000
    R4_V_MOV_B32_E32        2, R_NEG(1)
    R4_S_WAIT_KMCNT         0

.scan:
    R4_V_CMP_GT_U32_E32     8, 3
    R4_S_AND_SAVEEXEC_B32   13, S_VCC_LO
    R4_S_CBRANCH_EXECZ      .reduce
    R4_S_CMP_EQ_U32         9, R_NEG(1)
    R4_S_CBRANCH_SCC1       .pair
    R4_V_LSHLREV_B32_E32    6, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32      4, 6, 6, 0
    R4_V_ADD_NC_U32_E32     5, 9, 3
    R4_S_BRANCH             .compare
.pair:
    R4_V_LSHLREV_B32_E32    6, R_IMM(3), 3
    R4_GLOBAL_LOAD_B64      4, 6, 6, 0
.compare:
    R4_S_WAIT_LOADCNT       0
    KEEP_BEST
    R4_V_ADD_NC_U32_E32     3, 10, 3
    R4_S_MOV_B32            S_EXEC_LO, 13
    R4_S_BRANCH             .scan

.reduce:
    R4_S_MOV_B32            S_EXEC_LO, 13
%assign stride 16
%rep 5
    R4_V_XOR_B32_E32        6, R_IMM(stride), 0
    R4_V_LSHLREV_B32_E32    6, R_IMM(2), 6
    R4_DS_BPERMUTE_B32      4, 6, 1
    R4_DS_BPERMUTE_B32      5, 6, 2
    R4_S_WAIT_DSCNT         0
    KEEP_BEST
%assign stride (stride >> 1)
%endrep
    R4_V_CMP_EQ_U32_E32     R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32   13, S_VCC_LO
    R4_S_LSHL_B32           12, 2, R_IMM(3)
    R4_V_MOV_B32_E32        6, 12
    R4_GLOBAL_STORE_B32     6, 1, 4, 0
    R4_GLOBAL_STORE_B32     6, 2, 4, 4
    R4_S_ENDPGM
