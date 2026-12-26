; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_gemv_q4_0_b8.asm - RDNA4 (gfx1201) 8-Token DP4A Q4_0xQ8_1
;
; Reads every Q4_0 weight ONCE for all 8 block tokens (two 4-token passes per weight load)!
; Uses 2 lanes/block -> 512 elems/iter. Requires K % 512 == 0.
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K%512==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = M * 32 (1 Wave32 per row, 8 tokens/wave)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 52, 0, 0x80
times (256 - 64) db 0

%macro Q4_B4_TOK 4                  ; acc_v, dxsx_base_v, qxlo_base_v, qxhi_base_v
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     44, R_VSRC(%2 + 0), 44
    R4_V_FMAC_F32_E32    44, R_FN4, (%2 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(14), 44
%endmacro

%macro WAVE32_RED_F32 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B64        24, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(5)
    R4_S_MUL_I32         13, 12, R_IMM(18)
    R4_S_LSHR_B32        12, 11, R_IMM(9)

    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 8 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      28, 22, 25
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 25
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 25
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 288
    R4_S_MOV_B32_LIT     17, 640
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, R_IMM(0)
    R4_V_MOV_B32_E32     48, R_IMM(0)

    R4_V_LSHRREV_B32_E32 3, R_IMM(1), 0
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(18)
    R4_V_AND_B32_E32     44, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 44, R_IMM(3), 44
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 44
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 44
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

.blk_loop:
    ; Load Q4_0 weights ONCE + tokens 0..3
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B64   16, 13, 6, 0
    R4_GLOBAL_LOAD_B64   20, 10, 8, 0
    R4_GLOBAL_LOAD_B64   22, 11, 8, 0
    R4_GLOBAL_LOAD_B64   24, 11, 8, 16
    R4_GLOBAL_LOAD_B64   26, 10, 18, 0
    R4_GLOBAL_LOAD_B64   28, 11, 18, 0
    R4_GLOBAL_LOAD_B64   30, 11, 18, 16
    R4_GLOBAL_LOAD_B64   32, 10, 20, 0
    R4_GLOBAL_LOAD_B64   34, 11, 20, 0
    R4_GLOBAL_LOAD_B64   36, 11, 20, 16
    R4_GLOBAL_LOAD_B64   38, 10, 22, 0
    R4_GLOBAL_LOAD_B64   40, 11, 22, 0
    R4_GLOBAL_LOAD_B64   42, 11, 22, 16
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    R4_V_LSHRREV_B32_E32 18, R_IMM(4), 16
    R4_V_AND_B32_E32     18, 26, 18
    R4_V_LSHRREV_B32_E32 19, R_IMM(4), 17
    R4_V_AND_B32_E32     19, 26, 19
    R4_V_AND_B32_E32     16, 26, 16
    R4_V_AND_B32_E32     17, 26, 17

    Q4_B4_TOK            1, 20, 22, 24
    Q4_B4_TOK            2, 26, 28, 30
    Q4_B4_TOK            4, 32, 34, 36
    Q4_B4_TOK            5, 38, 40, 42

    ; Load tokens 4..7 reusing unpacked Q4_0 weights in v14, v[16:19]!
    R4_GLOBAL_LOAD_B64   20, 10, 28, 0
    R4_GLOBAL_LOAD_B64   22, 11, 28, 0
    R4_GLOBAL_LOAD_B64   24, 11, 28, 16
    R4_GLOBAL_LOAD_B64   26, 10, 30, 0
    R4_GLOBAL_LOAD_B64   28, 11, 30, 0
    R4_GLOBAL_LOAD_B64   30, 11, 30, 16
    R4_GLOBAL_LOAD_B64   32, 10, 32, 0
    R4_GLOBAL_LOAD_B64   34, 11, 32, 0
    R4_GLOBAL_LOAD_B64   36, 11, 32, 16
    R4_GLOBAL_LOAD_B64   38, 10, 34, 0
    R4_GLOBAL_LOAD_B64   40, 11, 34, 0
    R4_GLOBAL_LOAD_B64   42, 11, 34, 16
    R4_S_WAIT_LOADCNT    0

    Q4_B4_TOK            45, 20, 22, 24
    Q4_B4_TOK            46, 26, 28, 30
    Q4_B4_TOK            47, 32, 34, 36
    Q4_B4_TOK            48, 38, 40, 42

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 17
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 17
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop

    WAVE32_RED_F32       1
    WAVE32_RED_F32       2
    WAVE32_RED_F32       4
    WAVE32_RED_F32       5
    WAVE32_RED_F32       45
    WAVE32_RED_F32       46
    WAVE32_RED_F32       47
    WAVE32_RED_F32       48
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 4
    R4_DS_BPERMUTE_B32   14, 10, 5
    R4_DS_BPERMUTE_B32   15, 10, 45
    R4_DS_BPERMUTE_B32   16, 10, 46
    R4_DS_BPERMUTE_B32   17, 10, 47
    R4_DS_BPERMUTE_B32   18, 10, 48
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14
    R4_V_ADD_F32_E32     45, R_VSRC(45), 15
    R4_V_ADD_F32_E32     46, R_VSRC(46), 16
    R4_V_ADD_F32_E32     47, R_VSRC(47), 17
    R4_V_ADD_F32_E32     48, R_VSRC(48), 18

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 5, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 45, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 46, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 47, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 48, 4, 0
    R4_S_ENDPGM
