; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/qwen4/kernels/k_head_screen_2bit_b8_i8.asm
; Pure-NASM RDNA4 (gfx1201) Hardware INT8 WMMA 2-Bit Lloyd-Max LM Head Screen
; (B=8 tokens, K=2048, R=128 rows/WG, drop-in ABI of k_head_screen_2bit_b8.asm)
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - 4 Wave32s/WG, each wave computes 2 x 16-row tiles (32 rows/wave = 128/WG)
;     using hardware v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0], signed i8 x i8).
;   - Exact 48B kernarg, 69,632 B/chunk W_2bit layout, block_x=128, lds=2048
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 48, 2048, 48, 0, 0x80
times (256 - 64) db 0

%macro WMMA_2BIT_TILE_B8 7
    R4_DS_LOAD_B64       44, 3, ((%1) * 128)
    R4_V_LSHRREV_B32_E32 46, R_VSRC(1), %2
    R4_V_LSHRREV_B32_E32 47, R_VSRC(2), %2
    R4_V_AND_B32_E32     46, 17, 46
    R4_V_AND_B32_E32     47, 17, 47
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 36, R_VSRC(44), R_VSRC(46), R_IMM(0)

    R4_DS_LOAD_B64       44, 3, (512 + (%1) * 128)
    R4_V_LSHRREV_B32_E32 46, R_VSRC(1), %3
    R4_V_LSHRREV_B32_E32 47, R_VSRC(2), %3
    R4_V_AND_B32_E32     46, 17, 46
    R4_V_AND_B32_E32     47, 17, 47
%if %6 != 0
    R4_GLOBAL_LOAD_B128  %6, 7, 8, %7
%endif
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 36, R_VSRC(44), R_VSRC(46), R_VSRC(36)

    R4_DS_LOAD_B128      44, 26, (1024 + (%1) * 32)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_CVT_F32_I32_E32 37, R_VSRC(37)
    R4_V_CVT_F32_I32_E32 38, R_VSRC(38)
    R4_V_CVT_F32_I32_E32 39, R_VSRC(39)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     36, R_VSRC(44), 36
    R4_V_MUL_F32_E32     37, R_VSRC(45), 37
    R4_V_MUL_F32_E32     38, R_VSRC(46), 38
    R4_V_MUL_F32_E32     39, R_VSRC(47), 39
    R4_V_FMAC_F32_E32    ((%5) + 0), R_VSRC(%4), 36
    R4_V_FMAC_F32_E32    ((%5) + 1), R_VSRC(%4), 37
    R4_V_FMAC_F32_E32    ((%5) + 2), R_VSRC(%4), 38
    R4_V_FMAC_F32_E32    ((%5) + 3), R_VSRC(%4), 39

    R4_DS_LOAD_B128      44, 26, (1024 + (%1) * 32 + 16)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_CVT_F32_I32_E32 41, R_VSRC(41)
    R4_V_CVT_F32_I32_E32 42, R_VSRC(42)
    R4_V_CVT_F32_I32_E32 43, R_VSRC(43)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     40, R_VSRC(44), 40
    R4_V_MUL_F32_E32     41, R_VSRC(45), 41
    R4_V_MUL_F32_E32     42, R_VSRC(46), 42
    R4_V_MUL_F32_E32     43, R_VSRC(47), 43
    R4_V_FMAC_F32_E32    ((%5) + 4), R_VSRC(%4), 40
    R4_V_FMAC_F32_E32    ((%5) + 5), R_VSRC(%4), 41
    R4_V_FMAC_F32_E32    ((%5) + 6), R_VSRC(%4), 42
    R4_V_FMAC_F32_E32    ((%5) + 7), R_VSRC(%4), 43
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        16, 2, R_IMM(7)
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32_LIT     22, 69632
    R4_S_MUL_I32         22, 2, 22
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHRREV_B32_E32 44, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 15, 44
    R4_V_AND_B32_E32     45, R_IMM(31), 0
    R4_V_AND_B32_E32     46, R_IMM(15), 45
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), 45

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 47
    R4_V_ADD_NC_U32_E32  2, R_IMM(2), 1

    R4_V_AND_B32_E32     3, R_IMM(7), 45
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    R4_V_LSHLREV_B32_E32 44, R_IMM(3), 47
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 44

    R4_S_LSHL_B32        22, 15, R_IMM(5)
    R4_V_ADD_NC_U32_E32  44, 22, 46
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 44
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 44

    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .setup_w2
    R4_V_LSHRREV_B32_E32 44, R_IMM(3), 0
    R4_V_LSHRREV_B32_E32 45, R_IMM(1), 0
    R4_V_AND_B32_E32     45, R_IMM(3), 45
    R4_V_AND_B32_E32     46, R_IMM(1), 0
    R4_V_MUL_LO_U32      4, R_VSRC(44), 14
    R4_V_MUL_LO_U32      47, R_VSRC(45), R_IMM(40)
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    R4_V_LSHLREV_B32_E32 47, R_IMM(4), 46
    R4_V_ADD_NC_U32_E32  47, R_IMM(8), 47
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    R4_V_LSHLREV_B32_E32 5, R_IMM(9), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(7), 45
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_V_LSHLREV_B32_E32 47, R_IMM(4), 44
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_S_BRANCH          .setup_x_done
.setup_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .setup_x_done
    R4_V_LSHRREV_B32_E32 44, R_IMM(2), 45
    R4_V_AND_B32_E32     46, R_IMM(3), 45
    R4_V_MUL_LO_U32      4, R_VSRC(44), 14
    R4_V_MUL_LO_U32      47, R_VSRC(46), R_IMM(40)
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(2), 44
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_V_MOV_B32_LIT     46, 1024
    R4_V_ADD_NC_U32_E32  5, R_VSRC(46), 5
    R4_V_MOV_B32_LIT     46, 1152
    R4_V_ADD_NC_U32_E32  27, R_VSRC(46), 47
.setup_x_done:

    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_S_MOV_B32_LIT     17, 0x03030303
    R4_S_MOV_B32_LIT     18, 0xBFC00000
    R4_S_MOV_B32_LIT     19, 4352
    R4_S_MOV_B32_LIT     20, 160
    R4_S_MOV_B32         21, R_IMM(0)

%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

.g_loop:
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .xld_w2
    R4_GLOBAL_LOAD_B128  44, 4, 10, 0
    R4_S_BRANCH          .xld_done
.xld_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .xld_done
    R4_GLOBAL_LOAD_B64   44, 4, 10, 0
.xld_done:

    R4_GLOBAL_LOAD_U16   24, 6, 8, 0
    R4_GLOBAL_LOAD_U16   25, 6, 8, 32
    R4_GLOBAL_LOAD_B128  28, 7, 8, 256
    R4_GLOBAL_LOAD_B128  32, 7, 8, 512

    R4_S_WAIT_LOADCNT    4
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .xst_w2
    R4_DS_STORE_B128     5, 44, 0
    R4_S_BRANCH          .xst_done
.xst_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .xst_done
    R4_DS_STORE_B32      5, 44, 0
    R4_V_ADD_F32_DPP     45, 45, 45, 0x00B1
    R4_V_ADD_F32_DPP     45, 45, 45, 0x004E
    R4_V_MUL_F32_E32     45, 18, 45
    R4_DS_STORE_B32      27, 45, 0
.xst_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_WAIT_LOADCNT    0
    R4_DS_LOAD_B128      44, 26, 1152
    R4_V_CVT_F32_F16_E32 24, R_VSRC(24)
    R4_V_CVT_F32_F16_E32 25, R_VSRC(25)
    R4_S_WAIT_DSCNT      0
    R4_V_FMAC_F32_E32    8,  R_VSRC(24), 44
    R4_V_FMAC_F32_E32    9,  R_VSRC(24), 45
    R4_V_FMAC_F32_E32    10, R_VSRC(24), 46
    R4_V_FMAC_F32_E32    11, R_VSRC(24), 47
    R4_V_FMAC_F32_E32    16, R_VSRC(25), 44
    R4_V_FMAC_F32_E32    17, R_VSRC(25), 45
    R4_V_FMAC_F32_E32    18, R_VSRC(25), 46
    R4_V_FMAC_F32_E32    19, R_VSRC(25), 47

    R4_DS_LOAD_B128      44, 26, 1168
    R4_S_WAIT_DSCNT      0
    R4_V_FMAC_F32_E32    12, R_VSRC(24), 44
    R4_V_FMAC_F32_E32    13, R_VSRC(24), 45
    R4_V_FMAC_F32_E32    14, R_VSRC(24), 46
    R4_V_FMAC_F32_E32    15, R_VSRC(24), 47
    R4_V_FMAC_F32_E32    20, R_VSRC(25), 44
    R4_V_FMAC_F32_E32    21, R_VSRC(25), 45
    R4_V_FMAC_F32_E32    22, R_VSRC(25), 46
    R4_V_FMAC_F32_E32    23, R_VSRC(25), 47

    WMMA_2BIT_TILE_B8    0, 28, 29, 24, 8,  0,  0
    WMMA_2BIT_TILE_B8    0, 32, 33, 25, 16, 0,  0

    WMMA_2BIT_TILE_B8    1, 30, 31, 24, 8,  28, 2304
    WMMA_2BIT_TILE_B8    1, 34, 35, 25, 16, 32, 2560

    R4_S_WAIT_LOADCNT    0
    WMMA_2BIT_TILE_B8    2, 28, 29, 24, 8,  0,  0
    WMMA_2BIT_TILE_B8    2, 32, 33, 25, 16, 0,  0
    WMMA_2BIT_TILE_B8    3, 30, 31, 24, 8,  0,  0
    WMMA_2BIT_TILE_B8    3, 34, 35, 25, 16, 0,  0

    R4_S_ADD_CO_U32      8,  8,  19
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_BARRIER
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, R_IMM(16)
    R4_S_CBRANCH_SCC1    .g_loop

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_AND_B32_E32     2, R_IMM(15), 1
    R4_S_LSHL_B32        22, 15, R_IMM(5)
    R4_S_ADD_CO_U32      22, 16, 22
    R4_V_ADD_NC_U32_E32  28, 22, 2
    R4_V_ADD_NC_U32_E32  29, R_IMM(16), 28
    R4_V_MOV_B32_LIT     30, 0xF1000000

    R4_V_CMP_GT_U32_E32  12, 28
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (8 + _t), R_VSRC(30), (8 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_CMP_GT_U32_E32  12, 29
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (16 + _t), R_VSRC(30), (16 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_LSHL_B32        22, 15, R_IMM(2)
    R4_V_MOV_B32_E32     3, 22

    R4_V_XOR_B32_E32     32, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_V_XOR_B32_E32     33, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 33, R_IMM(2), 33
    R4_V_XOR_B32_E32     34, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 34, R_IMM(2), 34
    R4_V_XOR_B32_E32     35, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 35, R_IMM(2), 35

%assign _t 0
%rep 8
    R4_V_CMP_GT_F32_E32  R_VSRC(16 + _t), (8 + _t)
    R4_V_CNDMASK_B32_E32 24, R_VSRC(8 + _t), (16 + _t)
    R4_V_CNDMASK_B32_E32 25, R_VSRC(28), 29
%assign _s 0
%rep 4
    R4_DS_BPERMUTE_B32   26, (32 + _s), 24
    R4_DS_BPERMUTE_B32   27, (32 + _s), 25
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27
%assign _s (_s + 1)
%endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      3, 24, (_t * 16)
    R4_DS_STORE_B32      3, 25, (128 + _t * 16)
    R4_S_MOV_B32         S_EXEC_LO, 28
%assign _t (_t + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_DS_LOAD_B32       20, 3, 0
    R4_DS_LOAD_B32       21, 3, 128
    R4_DS_LOAD_B32       22, 3, 4
    R4_DS_LOAD_B32       23, 3, 132
    R4_DS_LOAD_B32       24, 3, 8
    R4_DS_LOAD_B32       25, 3, 136
    R4_DS_LOAD_B32       26, 3, 12
    R4_DS_LOAD_B32       27, 3, 140
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23

    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(24), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 24
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 25

    R4_V_MUL_LO_U32      22, R_VSRC(0), 13
    R4_V_ADD_NC_U32_E32  22, 2, 22
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_GLOBAL_STORE_B32  22, 20, 4, 0
    R4_GLOBAL_STORE_B32  22, 21, 6, 0

.done:
    R4_S_ENDPGM
