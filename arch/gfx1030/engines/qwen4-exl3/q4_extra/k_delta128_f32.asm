; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/q4_extra/k_delta128_f32.asm - RDNA4 (gfx1201) GDN 128x128 (F32 Out)
; Identical to k_delta128.asm except stores FP32 float[4096] to gdn_out (s[4:5])
; for EXL3 K=8 out_proj!
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 2048, 32, 0, 0x80
times (256 - 64) db 0

%macro LDS_SUM_128 2
    R4_V_MOV_B32_E32     22, R_VSRC(%1)
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(64)
%%rlp:
    R4_V_CMP_GT_U32_E32  20, 0
    R4_S_AND_SAVEEXEC_B32 21, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%rskip
    R4_V_ADD_NC_U32_E32  21, 20, 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_LOAD_B32       23, 21, 0x400
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
%%rskip:
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_BARRIER
    R4_S_LSHR_B32        20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%rlp
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_DS_LOAD_B32       %2, 21, 0x400
    R4_S_WAIT_DSCNT      0
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = hv (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=S, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = j * 4

    R4_S_AND_B32         22, 2, R_IMM(15)           ; s22 = hk = hv % 16
    R4_S_LSHL_B32        23, 22, R_IMM(9)           ; hk * 512
    R4_S_ADD_CO_U32      24, 6, 23
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   1, 20, 24, 0
    R4_GLOBAL_LOAD_B32   2, 20, 24, 8192
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     3, R_VSRC(1), 1
    LDS_SUM_128          3, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_LIT     4, 0x3DB504F3, 4
    R4_V_MUL_F32_E32     1, R_VSRC(1), 4
    R4_DS_STORE_B32      20, 1, 0x000

    R4_V_MUL_F32_E32     3, R_VSRC(2), 2
    LDS_SUM_128          3, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_DS_STORE_B32      20, 2, 0x200
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_LSHL_B32        26, 2, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        27, 10, 0
    R4_S_LOAD_B32        28, 10, 128
    R4_S_LOAD_B32        29, 14, 0
    R4_S_LOAD_B32        30, 16, 0
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_E32     6, 27
    R4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)

    R4_V_MOV_B32_E32     5, 28
    R4_V_ADD_F32_E32     5, 29, 5
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_LOG_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7
    R4_S_MOV_B32_LIT     31, 0x41A00000
    R4_V_CMP_LT_F32_E32  31, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(7), 5

    R4_V_MUL_F32_E32     5, 30, 5
    R4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)

    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; hv * 512
    R4_S_MOV_B32_LIT     31, 16384
    R4_S_ADD_CO_U32      31, 31, 23
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 20, 6, 0

    R4_S_LSHL_B32        32, 2, R_IMM(16)
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         24, 12
    R4_S_MOV_B32         25, 13
    R4_S_MOV_B32_LIT     33, 2048
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MOV_B32_LIT     35, 128
    R4_V_MOV_B32_E32     8, R_IMM(0)
.pass_a:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_V_MOV_B32_E32     9, 36
    R4_DS_LOAD_B32       10, 9, 0x200
    R4_DS_LOAD_B32       13, 9, 0x204
    R4_DS_LOAD_B32       14, 9, 0x208
    R4_DS_LOAD_B32       15, 9, 0x20C
    R4_GLOBAL_LOAD_B32   11, 20, 24, 0
    R4_GLOBAL_LOAD_B32   16, 20, 24, 512
    R4_GLOBAL_LOAD_B32   17, 20, 24, 1024
    R4_GLOBAL_LOAD_B32   18, 20, 24, 1536
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_FMAC_F32_E32    8, R_VSRC(11), 10
    R4_V_FMAC_F32_E32    8, R_VSRC(16), 13
    R4_V_FMAC_F32_E32    8, R_VSRC(17), 14
    R4_V_FMAC_F32_E32    8, R_VSRC(18), 15
    R4_S_ADD_CO_U32      24, 24, 33
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(4)
    R4_S_CMP_LT_U32      34, 35
    R4_S_CBRANCH_SCC1    .pass_a

    R4_V_MUL_F32_E32     8, R_VSRC(8), 5
    R4_V_SUB_F32_E32     8, R_VSRC(7), 8
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6

    R4_S_MOV_B32         24, 12
    R4_S_MOV_B32         25, 13
    R4_S_MOV_B32         34, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)
.pass_b:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_V_MOV_B32_E32     9, 36
    R4_DS_LOAD_B32       10, 9, 0x200
    R4_DS_LOAD_B32       13, 9, 0x204
    R4_DS_LOAD_B32       14, 9, 0x208
    R4_DS_LOAD_B32       15, 9, 0x20C
    R4_DS_LOAD_B32       24, 9, 0x000
    R4_DS_LOAD_B32       25, 9, 0x004
    R4_DS_LOAD_B32       26, 9, 0x008
    R4_DS_LOAD_B32       27, 9, 0x00C
    R4_GLOBAL_LOAD_B32   11, 20, 24, 0
    R4_GLOBAL_LOAD_B32   16, 20, 24, 512
    R4_GLOBAL_LOAD_B32   17, 20, 24, 1024
    R4_GLOBAL_LOAD_B32   18, 20, 24, 1536
    R4_S_WAIT_LOADCNT_DSCNT 0

    R4_V_MUL_F32_E32     11, R_VSRC(11), 5
    R4_V_FMAC_F32_E32    11, R_VSRC(10), 8
    R4_GLOBAL_STORE_B32  20, 11, 24, 0
    R4_V_FMAC_F32_E32    12, R_VSRC(11), 24

    R4_V_MUL_F32_E32     16, R_VSRC(16), 5
    R4_V_FMAC_F32_E32    16, R_VSRC(13), 8
    R4_GLOBAL_STORE_B32  20, 16, 24, 512
    R4_V_FMAC_F32_E32    12, R_VSRC(16), 25

    R4_V_MUL_F32_E32     17, R_VSRC(17), 5
    R4_V_FMAC_F32_E32    17, R_VSRC(14), 8
    R4_GLOBAL_STORE_B32  20, 17, 24, 1024
    R4_V_FMAC_F32_E32    12, R_VSRC(17), 26

    R4_V_MUL_F32_E32     18, R_VSRC(18), 5
    R4_V_FMAC_F32_E32    18, R_VSRC(15), 8
    R4_GLOBAL_STORE_B32  20, 18, 24, 1536
    R4_V_FMAC_F32_E32    12, R_VSRC(18), 27

    R4_S_ADD_CO_U32      24, 24, 33
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(4)
    R4_S_CMP_LT_U32      34, 35
    R4_S_CBRANCH_SCC1    .pass_b

    R4_V_MUL_F32_E32     3, R_VSRC(12), 12
    LDS_SUM_128          3, 4
    R4_V_MUL_F32_LIT     4, 0x3C000000, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)

    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   14, 20, 18, 0
    R4_GLOBAL_LOAD_B32   15, 20, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     12, R_VSRC(12), 4
    R4_V_MUL_F32_E32     12, R_VSRC(12), 14

    R4_V_MUL_F32_LIT     15, 0xBFB8AA3B, 15
    R4_V_EXP_F32_E32     15, R_VSRC(15)
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_RCP_F32_E32     15, R_VSRC(15)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 15

    ; Store FP32 directly to gdn_out + hv*512 + j*4!
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  20, 12, 4, 0
    R4_S_ENDPGM
