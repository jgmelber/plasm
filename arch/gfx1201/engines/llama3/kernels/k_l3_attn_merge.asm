; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201 fp32 GQA decode, pass 2. Same 64B args and 528B records as
; k_l3_attn_split. Each wave merges four adjacent dimensions of one head.
; First fold chunks lane + 32*i using online softmax, then reduce across
; lanes. Inactive lanes contribute (-inf, 0, zero numerator).
; Launch: block_x=128, grid_x=1024*n_heads, lds_bytes=0.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

%define RECORD_SIZE 528
%define LOG2_E 0x3FB8AA3B

%macro REDUCE_SUMS 1
%assign _reg 9
%rep 5
    R4_V_ADD_F32_DPP     _reg, _reg, _reg, %1
%assign _reg (_reg+1)
%endrep
%endmacro

    R4_S_LOAD_B64        4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B128       16, 0, 48
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_MOV_B32_LIT     20, RECORD_SIZE
    R4_S_LSHR_B32        21, 2, R_IMM(3)
    R4_S_MUL_I32         21, 21, 20
    R4_S_AND_B32         22, 2, R_IMM(7)
    R4_S_LSHL_B32        22, 22, R_IMM(6)
    R4_S_LSHL_B32        2, 2, R_IMM(6)
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  3, 22, 2
    R4_V_ADD_NC_U32_E32  2, 2, 2
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      18, 18, 21
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        23, 13, 15
    R4_S_MUL_I32         23, 23, 20
    R4_V_MUL_LO_U32      4, R_VSRC(1), 23
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 3
    R4_S_LSHL_B32        24, 23, R_IMM(5)

.initial_chunk:
    R4_V_MOV_B32_LIT     8, 0xFF800000
%assign _reg 9
%rep 5
    R4_V_MOV_B32_E32     _reg, R_IMM(0)
%assign _reg (_reg+1)
%endrep
    R4_V_CMP_GT_U32_E32  17, 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_GLOBAL_LOAD_B64   8, 4, 18, 512
    R4_GLOBAL_LOAD_B128  10, 5, 18, 0
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_LOADCNT    0

.next_chunks:
    R4_S_CMP_LT_U32      R_IMM(32), 17
    R4_S_CBRANCH_SCC0    .wave_max
    R4_S_SUB_CO_U32      17, 17, R_IMM(32)
    R4_V_ADD_NC_U32_E32  4, 24, 4
    R4_V_ADD_NC_U32_E32  5, 24, 5
    R4_V_CMP_GT_U32_E32  17, 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_GLOBAL_LOAD_B64   14, 4, 18, 512
    R4_GLOBAL_LOAD_B128  16, 5, 18, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MAX_NUM_F32_E32 20, R_VSRC(8), 14
    R4_V_SUB_F32_E32     21, R_VSRC(8), 20
    R4_V_SUB_F32_E32     22, R_VSRC(14), 20
    R4_V_MUL_F32_LIT     21, LOG2_E, 21
    R4_V_MUL_F32_LIT     22, LOG2_E, 22
    R4_V_EXP_F32_E32     21, R_VSRC(21)
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_MOV_B32_E32     8, R_VSRC(20)
%assign _reg 9
%rep 5
    R4_V_MUL_F32_E32     _reg, R_VSRC(21), _reg
    R4_V_FMAC_F32_E32    _reg, R_VSRC(22), (_reg+6)
%assign _reg (_reg+1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BRANCH          .next_chunks

.wave_max:
    R4_V_MOV_B32_E32     14, R_VSRC(8)
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 1
%assign _stride 4
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_stride), 15
    R4_DS_BPERMUTE_B32   17, 16, 14
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 17
%assign _stride (_stride*2)
%endrep
    R4_V_SUB_F32_E32     8, R_VSRC(8), 14
    R4_V_MUL_F32_LIT     8, LOG2_E, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
%assign _reg 9
%rep 5
    R4_V_MUL_F32_E32     _reg, R_VSRC(8), _reg
%assign _reg (_reg+1)
%endrep

.wave_sum:
    REDUCE_SUMS          0x00B1
    REDUCE_SUMS          0x004E
    REDUCE_SUMS          0x0164
    REDUCE_SUMS          0x0168
    R4_V_MOV_B32_E32     14, R_IMM(64)
%assign _reg 9
%rep 5
    R4_DS_BPERMUTE_B32   (_reg+6), 14, _reg
%assign _reg (_reg+1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_ADD_F32_E32     9, R_VSRC(9), 15
    R4_V_RCP_F32_E32     9, R_VSRC(9)
%assign _reg 10
%rep 4
    R4_V_ADD_F32_E32     _reg, R_VSRC(_reg), (_reg+6)
    R4_V_MUL_F32_E32     _reg, R_VSRC(9), _reg
    R4_GLOBAL_STORE_B32  2, _reg, 4, ((_reg-10)*4)
%assign _reg (_reg+1)
%endrep
    R4_S_ENDPGM
