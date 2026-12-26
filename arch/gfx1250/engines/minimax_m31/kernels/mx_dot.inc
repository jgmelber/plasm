; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; FP32 accumulation, 32-weight E8M0 scaled GEMV. Caller defines MX_BITS=4 or 8.
; One wave owns a row. v2/v3/v4 address packed weights, activations and scales.
; Each group of eight lanes shares one scale. Keep grouping and FMA order
; identical to the scalar decoder. Independent loads overlap across K tiles.
%include "kernels/activation.inc"
%ifndef MX_TILES
%define MX_TILES 12
%endif
%define MX_VGPRS (16 + 6*MX_TILES)
%define MX_W_STRIDE (16 * MX_BITS)

; Each projection uses the same input, K, scale and accumulation mode.
; The wave index selects a row in the concatenated Q/K/V or gate/up grid.
; The first 48 bytes retain the normal GEMV ABI. For a grouped grid the
; extra records are {output, weights, scales, rows, pad}, 32 bytes apiece.
%macro MX_GROUP_ROW 0
    R4_S_CMP_LT_U32 2, 12
    R4_S_CBRANCH_SCC1 %%row
    %assign group 0
%ifdef MM_SPX_TP4
    %assign groups (MX_BITS == 8 ? 4 : 1)  ; K, V, index Q, index K follow Q
%else
    %assign groups MX_BITS/4
%endif
    %rep groups
        R4_S_SUB_CO_U32 2, 2, 12
        R4_S_LOAD_B128 4, 0, 48+32*group
        R4_S_LOAD_B64  8, 0, 64+32*group
        R4_S_LOAD_B32 12, 0, 72+32*group
        R4_S_WAIT_KMCNT 0
        R4_S_CMP_LT_U32 2, 12
        R4_S_CBRANCH_SCC1 %%row
        %assign group group+1
    %endrep
    R4_S_ENDPGM
%%row:
%endmacro

; v_cvt_pk_f32_fp8_e32 and its e64 high-word form, checked with llvm-mc gfx1250.
%macro FP8_UNPACK 2
    dd 0x7E00DD00 | ((%1) << 17) | (%2)
    dd 0xD5EE0800 | ((%1)+2), 0x02010100 | (%2)
%endmacro

%macro MX_FP4_LUT 0
    R4_S_MOV_B32_LIT     24, 0x00FF00FF
    R4_S_MOV_B32_LIT     25, 0x07070707
    R4_S_MOV_B32_LIT     26, 0x08080808
    R4_V_MOV_B32_LIT     14, 0x3C383000
    R4_V_MOV_B32_LIT     15, 0x4C484440
%endmacro

; Four FP32 inputs, scale, packed weight, accumulator (VGPR indices).
%macro MX_ACCUM 4
%if MX_BITS == 4
    ; Expand 4 nibbles to byte selectors. Permute the eight positive
    ; E2M1 magnitudes as E4M3 bytes, then insert all four signs at once.
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), %3
    R4_V_OR_B32_E32      5, R_VSRC(5), %3
    R4_V_AND_B32_E32     5, 24, 5
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 5
    R4_V_OR_B32_E32      5, R_VSRC(6), 5
    R4_V_AND_B32_E32     6, 25, 5
    R4_V_PERM_B32        6, R_VSRC(15), R_VSRC(14), R_VSRC(6)
    R4_V_AND_B32_E32     5, 26, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_OR_B32_E32      5, R_VSRC(6), 5
    FP8_UNPACK 8, 5
%else
    FP8_UNPACK 8, %3
%endif
    R4_V_LSHLREV_B32_E32 6, R_IMM(23), %2
    R4_V_MOV_B32_E32     7, R_IMM(0)
    %assign elem 0
    %rep 4
        R4_V_FMAC_F32_E32 7, R_VSRC(8+elem), %1+elem
        %assign elem elem+1
    %endrep
    R4_V_FMAC_F32_E32 %4, R_VSRC(7), 6
%endmacro

%macro MX_BLOCK 1
    %assign tile 0
    %rep %1
        %assign base 16 + 6*tile
        ACT_LOAD4 base, 3, 10, 128*ACT_BYTES*tile
        R4_GLOBAL_LOAD_U8 base+4, 4, 8, 4*tile
%if MX_BITS == 4
        R4_GLOBAL_LOAD_U16 base+5, 2, 6, MX_W_STRIDE*tile
%else
        R4_GLOBAL_LOAD_B32 base+5, 2, 6, MX_W_STRIDE*tile
%endif
        %assign tile tile+1
    %endrep

    %assign tile 0
    %rep %1
        %assign base 16 + 6*tile
        R4_S_WAIT_LOADCNT (3*(%1-tile-1))
        ACT_WIDEN4 base
        MX_ACCUM base, base+4, base+5, 1
        %assign tile tile+1
    %endrep
%endmacro

%macro MX_DOT 0
    R4_S_LSHR_B32        18, 13, R_IMM(7)  ; remaining K/128
    R4_S_MOV_B32_LIT     20, MX_W_STRIDE*MX_TILES
    R4_S_MOV_B32_LIT     21, 4*MX_TILES
    R4_S_MOV_B32_LIT     22, 128*ACT_BYTES*MX_TILES
    R4_V_MOV_B32_E32     1, R_IMM(0)
%if MX_BITS == 4
    MX_FP4_LUT
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0
%else
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
%endif
    R4_V_LSHLREV_B32_E32 3, R_IMM(2+ACT_SHIFT), 0
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 0

    R4_S_CMP_LT_U32 18, R_IMM(MX_TILES)
    R4_S_CBRANCH_SCC1 %%tail
%%loop:
    MX_BLOCK MX_TILES
    R4_S_ADD_CO_U32    6, 6, 20
    R4_S_ADD_CO_CI_U32 7, 7, R_IMM(0)
    R4_S_ADD_CO_U32    8, 8, 21
    R4_S_ADD_CO_CI_U32 9, 9, R_IMM(0)
    R4_S_ADD_CO_U32    10, 10, 22
    R4_S_ADD_CO_CI_U32 11, 11, R_IMM(0)
    R4_S_SUB_CO_U32    18, 18, R_IMM(MX_TILES)
    R4_S_CMP_GE_U32    18, R_IMM(MX_TILES)
    R4_S_CBRANCH_SCC1  %%loop
%%tail:
    R4_S_CMP_EQ_U32 18, R_IMM(0)
    R4_S_CBRANCH_SCC1 %%reduce
%if MX_BITS == 8 && MX_TILES >= 6
    ; SPX output projection has a four-tile tail, shared down has six.
    R4_S_CMP_EQ_U32 18, R_IMM(4)
    R4_S_CBRANCH_SCC0 %%check6
    MX_BLOCK 4
    R4_S_BRANCH %%reduce
%%check6:
    R4_S_CMP_EQ_U32 18, R_IMM(6)
    R4_S_CBRANCH_SCC0 %%one
    MX_BLOCK 6
    R4_S_BRANCH %%reduce
%endif
%%one:
    MX_BLOCK 1
    R4_S_MOV_B32_LIT   20, MX_W_STRIDE
    R4_S_MOV_B32_LIT   22, 128*ACT_BYTES
    R4_S_ADD_CO_U32    6, 6, 20
    R4_S_ADD_CO_CI_U32 7, 7, R_IMM(0)
    R4_S_ADD_CO_U32    8, 8, R_IMM(4)
    R4_S_ADD_CO_CI_U32 9, 9, R_IMM(0)
    R4_S_ADD_CO_U32    10, 10, 22
    R4_S_ADD_CO_CI_U32 11, 11, R_IMM(0)
    R4_S_SUB_CO_U32    18, 18, R_IMM(1)
    R4_S_CMP_EQ_U32    18, R_IMM(0)
    R4_S_CBRANCH_SCC0  %%one
%%reduce:
    R4_WAVE32_SUM_F32 1, 12
%endmacro
