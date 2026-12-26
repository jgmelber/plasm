; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201 batched Q8_0 x Q8_1. One workgroup per row pair; all B input
; vectors reuse the same weight tile. The output and input strides are bytes.
; Kernarg (48B): +0 u64 out_f32, +8 u64 weights, +16 u64 input_q8_1,
;   +24 u32 M, +28 u32 K, +32 u32 out_stride, +36 u32 input_stride,
;   +40 u32 B (1..32), +44 u32 log2_slices (0..3).
; Slices = 1 for a full dot or 8/TP for O and down. Each wave computes one
; K/slices dot in k_l3_gemv_q8 order, then adjacent slices sum in a tree.
; M positive and even; K/slices a positive multiple of 256. Every matrix
; must fit 32-bit byte offsets. Launch: block_x=32*slices,
; grid_x=(M/2)*block_x, lds_bytes=2048.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 2048, 128, 0, 0x80
times (256 - 64) db 0

%define WEIGHT0 8
%define WEIGHT1 17
%define INPUTS 26
%define ACCUM 64

%macro LOAD_INPUT 2
%if %2 > 0
%if (%2 % 4) != 0
    R4_S_CMP_LT_U32      R_IMM(%2), 14
    R4_S_CBRANCH_SCC0    %%repeat_last
%endif
    R4_V_ADD_NC_U32_E32  5, 13, 5
%%repeat_last:
%endif
    R4_GLOBAL_LOAD_B32   %1, 5, 8, 0
    R4_GLOBAL_LOAD_B128  (%1+1), 5, 8, 8
    R4_GLOBAL_LOAD_B128  (%1+5), 5, 8, 24
%endmacro

%macro DOT_PAIR 2
    R4_V_DOT4_I32_I8     62, R_VSRC(WEIGHT0+1), R_VSRC(%2+1), R_IMM(0)
    R4_V_DOT4_I32_I8     63, R_VSRC(WEIGHT1+1), R_VSRC(%2+1), R_IMM(0)
%assign _word 2
%rep 7
    R4_V_DOT4_I32_I8     62, R_VSRC(WEIGHT0+_word), R_VSRC(%2+_word), R_VSRC(62)
    R4_V_DOT4_I32_I8     63, R_VSRC(WEIGHT1+_word), R_VSRC(%2+_word), R_VSRC(63)
%assign _word (_word+1)
%endrep
    R4_V_MUL_F32_E32     (%2+1), R_VSRC(WEIGHT0), %2
    R4_V_MUL_F32_E32     (%2+2), R_VSRC(WEIGHT1), %2
    R4_V_CVT_F32_I32_E32 62, R_VSRC(62)
    R4_V_CVT_F32_I32_E32 63, R_VSRC(63)
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2+1), 62
    R4_V_FMAC_F32_E32    (%1+1), R_VSRC(%2+2), 63
%endmacro

%macro REDUCE_GROUP 2
%assign _reg %1
%rep 8
    R4_V_ADD_F32_DPP     _reg, _reg, _reg, %2
%assign _reg (_reg+1)
%endrep
%endmacro

%macro READ_SLICE 1
    R4_DS_LOAD_B32       (8+%1*2), 5, (256*%1)
    R4_DS_LOAD_B32       (9+%1*2), 5, (256*%1+4)
%endmacro

%macro ADD_SLICES 2
    R4_V_ADD_F32_E32     (8+%1*2), R_VSRC(8+%1*2), (8+%2*2)
    R4_V_ADD_F32_E32     (9+%1*2), R_VSRC(9+%1*2), (9+%2*2)
%endmacro

    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LSHL_B32        2, S_TTMP9, R_IMM(1)
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 22, 2
    R4_V_MUL_LO_U32      3, R_VSRC(1), R_IMM(34)
    R4_V_MUL_LO_U32      4, R_VSRC(1), R_IMM(40)
    R4_S_MOV_B32_LIT     24, (32*34)
    R4_S_MOV_B32_LIT     25, (32*40)
    R4_S_WAIT_KMCNT      0

.slice_bases:
    R4_S_LSHR_B32        18, 11, R_IMM(5)
    R4_S_LSHR_B32        21, 18, 15
    R4_S_MUL_I32         22, 22, 21
    R4_S_MUL_I32         19, 2, 18
    R4_S_ADD_CO_U32      19, 19, 22
    R4_S_MUL_I32         19, 19, R_IMM(34)
    R4_S_MUL_I32         18, 18, R_IMM(34)
    R4_S_MUL_I32         22, 22, R_IMM(40)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      16, 6, 18
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%assign _reg ACCUM
%rep 64
    R4_V_MOV_B32_E32     _reg, R_IMM(0)
%assign _reg (_reg+1)
%endrep

.tile:
    R4_V_CMP_GT_U32_E32  21, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_GLOBAL_LOAD_U16   WEIGHT0, 3, 6, 0
    R4_GLOBAL_LOAD_B128  (WEIGHT0+1), 3, 6, 2
    R4_GLOBAL_LOAD_B128  (WEIGHT0+5), 3, 6, 18
    R4_GLOBAL_LOAD_U16   WEIGHT1, 3, 16, 0
    R4_GLOBAL_LOAD_B128  (WEIGHT1+1), 3, 16, 2
    R4_GLOBAL_LOAD_B128  (WEIGHT1+5), 3, 16, 18
    R4_V_MOV_B32_E32     5, R_VSRC(4)

%assign _tok 0
%rep 8
    LOAD_INPUT           INPUTS, _tok
    LOAD_INPUT           (INPUTS+9), (_tok+1)
    LOAD_INPUT           (INPUTS+18), (_tok+2)
    LOAD_INPUT           (INPUTS+27), (_tok+3)
    R4_S_WAIT_LOADCNT    9
%if _tok = 0
    R4_V_CVT_F32_F16_E32 WEIGHT0, R_VSRC(WEIGHT0)
    R4_V_CVT_F32_F16_E32 WEIGHT1, R_VSRC(WEIGHT1)
%endif
    DOT_PAIR             (ACCUM+2*_tok), INPUTS
    R4_S_WAIT_LOADCNT    6
    DOT_PAIR             (ACCUM+2*_tok+2), (INPUTS+9)
    R4_S_WAIT_LOADCNT    3
    DOT_PAIR             (ACCUM+2*_tok+4), (INPUTS+18)
    R4_S_WAIT_LOADCNT    0
    DOT_PAIR             (ACCUM+2*_tok+6), (INPUTS+27)
%assign _tok (_tok+4)
%if _tok < 32
    R4_S_CMP_LT_U32      R_IMM(_tok), 14
    R4_S_CBRANCH_SCC0    .advance
%endif
%endrep

.advance:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_CMP_LT_U32      R_IMM(32), 21
    R4_S_CBRANCH_SCC0    .reduce
    R4_V_ADD_NC_U32_E32  3, 24, 3
    R4_V_ADD_NC_U32_E32  4, 25, 4
    R4_S_SUB_CO_U32      21, 21, R_IMM(32)
    R4_S_BRANCH          .tile

.reduce:
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_V_LSHLREV_B32_E32 4, R_IMM(8), 2
%assign _tok 0
%rep 8
    REDUCE_GROUP         (ACCUM+2*_tok), 0x00B1
    REDUCE_GROUP         (ACCUM+2*_tok), 0x004E
    REDUCE_GROUP         (ACCUM+2*_tok), 0x0164
    REDUCE_GROUP         (ACCUM+2*_tok), 0x0168
%assign _idx 0
%rep 8
    R4_DS_BPERMUTE_B32   (8+_idx), 7, (ACCUM+2*_tok+_idx)
%assign _idx (_idx+1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
%assign _idx 0
%rep 8
    R4_V_ADD_F32_E32     (8+_idx), R_VSRC(8+_idx), (ACCUM+2*_tok+_idx)
    R4_DS_STORE_B32      4, (8+_idx), (4*(2*_tok+_idx))
%assign _idx (_idx+1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%assign _tok (_tok+4)
%if _tok < 32
    R4_S_CMP_LT_U32      R_IMM(_tok), 14
    R4_S_CBRANCH_SCC0    .publish
%endif
%endrep

.publish:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_CMP_GT_U32_E32  14, 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0
    READ_SLICE           0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tree
    READ_SLICE           1
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .tree
    READ_SLICE           2
    READ_SLICE           3
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC1    .tree
    READ_SLICE           4
    READ_SLICE           5
    READ_SLICE           6
    READ_SLICE           7
.tree:
    R4_S_LSHL_B32        2, 2, R_IMM(2)
    R4_V_MUL_LO_U32      3, R_VSRC(0), 12
    R4_V_ADD_NC_U32_E32  3, 2, 3
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store
    ADD_SLICES           0, 1
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .store
    ADD_SLICES           2, 3
    ADD_SLICES           0, 2
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC1    .store
    ADD_SLICES           4, 5
    ADD_SLICES           6, 7
    ADD_SLICES           4, 6
    ADD_SLICES           0, 4
.store:
    R4_GLOBAL_STORE_B32  3, 8, 4, 0
    R4_GLOBAL_STORE_B32  3, 9, 4, 4
.done:
    R4_S_ENDPGM
