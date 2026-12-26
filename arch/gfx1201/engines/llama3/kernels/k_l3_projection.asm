; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Row-parallel Q8_0 x Q8_1 GEMV. One WG per output row, one wave per
; fixed K slice, irrespective of how many ranks own the full matrix.
; +0 u64 y, +8 u64 weights, +16 u64 x, +24 u32 M, +28 u32 local K
; +32..43 reserved for k_l3_prefill_q8, +44 u32 log2(local slices S)
; S = 1, 2, 4 or 8. K/S divisible by 256. Block 32*S, grid M*block, LDS 32.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 32, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32            2, S_TTMP9
    R4_S_LOAD_B256          4, 0, 0
    R4_S_LOAD_B32           13, 0, 44
    R4_V_MOV_B32_E32        1, R_IMM(0)
    R4_V_AND_B32_E32        2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32    7, R_IMM(5), 0
    R4_S_WAIT_KMCNT         0
    R4_S_LSHR_B32           14, 11, R_IMM(5)
    R4_S_LSHR_B32           12, 14, 13
    R4_S_LSHL_B32           13, R_IMM(1), 13
    R4_S_MUL_I32            14, 14, R_IMM(34)
    R4_S_MUL_I32            15, 14, 2
    R4_S_ADD_CO_U32         6, 6, 15
    R4_S_ADD_CO_CI_U32      7, 7, R_IMM(0)
    R4_V_MUL_LO_U32         3, R_VSRC(7), 12
    R4_V_ADD_NC_U32_E32     3, R_VSRC(2), 3

.blocks:
    R4_V_CMP_GT_U32_E32     12, 2
    R4_S_AND_SAVEEXEC_B32   16, S_VCC_LO
    R4_S_CBRANCH_EXECZ      .wave_sum
    R4_V_MUL_LO_U32         4, R_VSRC(3), R_IMM(34)
    R4_V_MUL_LO_U32         5, R_VSRC(3), R_IMM(40)
    R4_GLOBAL_LOAD_U16      24, 4, 6, 0
    R4_GLOBAL_LOAD_B128     8, 4, 6, 2
    R4_GLOBAL_LOAD_B128     12, 4, 6, 18
    R4_GLOBAL_LOAD_B32      25, 5, 8, 0
    R4_GLOBAL_LOAD_B128     16, 5, 8, 8
    R4_GLOBAL_LOAD_B128     20, 5, 8, 24
    R4_V_ADD_NC_U32_E32     2, R_IMM(32), 2
    R4_V_ADD_NC_U32_E32     3, R_IMM(32), 3
    R4_S_WAIT_LOADCNT       0
    R4_V_CVT_F32_F16_E32    24, R_VSRC(24)
    R4_V_MUL_F32_E32        24, R_VSRC(25), 24
    R4_V_DOT4_I32_I8        26, R_VSRC(8), R_VSRC(16), R_IMM(0)
%assign word_idx 1
%rep 7
    R4_V_DOT4_I32_I8        26, R_VSRC(8+word_idx), R_VSRC(16+word_idx), R_VSRC(26)
%assign word_idx word_idx+1
%endrep
    R4_V_CVT_F32_I32_E32    26, R_VSRC(26)
    R4_V_FMAC_F32_E32       1, R_VSRC(24), 26
    R4_S_MOV_B32            S_EXEC_LO, 16
    R4_S_BRANCH             .blocks
.wave_sum:
    R4_S_MOV_B32            S_EXEC_LO, 16
    R4_WAVE32_SUM_F32       1, 6
    R4_S_CMP_EQ_U32         13, R_IMM(1)
    R4_S_CBRANCH_SCC1       .write

    R4_V_LSHLREV_B32_E32    7, R_IMM(2), 7
    R4_S_MOV_B32            S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B32         7, 1, 0
    R4_S_WAIT_DSCNT         0
    R4_S_MOV_B32            S_EXEC_LO, 16
    R4_S_BARRIER
    R4_V_MOV_B32_E32        1, R_IMM(0)
    R4_V_CMP_GT_U32_E32     13, 0
    R4_S_AND_SAVEEXEC_B32   16, S_VCC_LO
    R4_S_CBRANCH_EXECZ      .done
    R4_V_LSHLREV_B32_E32    7, R_IMM(2), 0
    R4_DS_LOAD_B32          1, 7, 0
    R4_S_WAIT_DSCNT         0
    R4_S_MOV_B32            S_EXEC_LO, 16
    R4_V_ADD_F32_DPP        1, 1, 1, 0x00b1
    R4_V_ADD_F32_DPP        1, 1, 1, 0x004e
    R4_V_ADD_F32_DPP        1, 1, 1, 0x0164
.write:
    R4_S_MOV_B32            S_EXEC_LO, R_IMM(1)
    R4_S_LSHL_B32           12, 2, R_IMM(2)
    R4_V_MOV_B32_E32        6, 12
    R4_GLOBAL_STORE_B32     6, 1, 4, 0
.done:
    R4_S_ENDPGM
