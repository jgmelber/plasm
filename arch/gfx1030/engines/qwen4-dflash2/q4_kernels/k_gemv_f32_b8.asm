; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_f32_b8.asm - RDNA4 (gfx1201) 8-Token F32 GEMV
; Reads W_f32 ONCE for all 8 tokens (two 4-token passes per weight load), 36 VGPRs!
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_f32, +0x10: u64 x_base
;   +0x18: u32 M, +0x1C: u32 K (K%128==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = M * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 36, 0, 0x80
times (256 - 64) db 0

%macro F32_FMAC4 2                  ; acc_v, x_base_v
    R4_V_FMAC_F32_E32    %1, R_VSRC(8),  (%2 + 0)
    R4_V_FMAC_F32_E32    %1, R_VSRC(9),  (%2 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(10), (%2 + 2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(11), (%2 + 3)
%endmacro

%macro F32_DPP_RED 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B64        24, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    R4_S_LSHL_B32        13, 11, R_IMM(2)           ; row_bytes = K * 4
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 8 x pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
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
    R4_S_MOV_B32_LIT     16, 512                    ; 128 * 4 bytes per iter
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16 (b128)

    ; 8 accumulators: v[1, 2, 4, 5, 6, 7, 28, 29]
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_MOV_B32_E32     29, R_IMM(0)

.lp8:
    R4_GLOBAL_LOAD_B128  8,  3, 6,  0               ; v[8:11] = W[4] (ONCE!)
    R4_GLOBAL_LOAD_B128  12, 3, 8,  0               ; x0
    R4_GLOBAL_LOAD_B128  16, 3, 18, 0               ; x1
    R4_GLOBAL_LOAD_B128  20, 3, 20, 0               ; x2
    R4_GLOBAL_LOAD_B128  24, 3, 22, 0               ; x3
    R4_S_WAIT_LOADCNT    0

    F32_FMAC4            1, 12
    F32_FMAC4            2, 16
    F32_FMAC4            4, 20
    F32_FMAC4            5, 24

    R4_GLOBAL_LOAD_B128  12, 3, 28, 0               ; x4
    R4_GLOBAL_LOAD_B128  16, 3, 30, 0               ; x5
    R4_GLOBAL_LOAD_B128  20, 3, 32, 0               ; x6
    R4_GLOBAL_LOAD_B128  24, 3, 34, 0               ; x7
    R4_S_WAIT_LOADCNT    0

    F32_FMAC4            6, 12
    F32_FMAC4            7, 16
    F32_FMAC4            28, 20
    F32_FMAC4            29, 24

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 16
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 16
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 16
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 16
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 16
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp8

    F32_DPP_RED          1
    F32_DPP_RED          2
    F32_DPP_RED          4
    F32_DPP_RED          5
    F32_DPP_RED          6
    F32_DPP_RED          7
    F32_DPP_RED          28
    F32_DPP_RED          29
    R4_V_MOV_B32_E32     8, R_IMM(64)
    R4_DS_BPERMUTE_B32   9,  8, 1
    R4_DS_BPERMUTE_B32   10, 8, 2
    R4_DS_BPERMUTE_B32   11, 8, 4
    R4_DS_BPERMUTE_B32   12, 8, 5
    R4_DS_BPERMUTE_B32   13, 8, 6
    R4_DS_BPERMUTE_B32   14, 8, 7
    R4_DS_BPERMUTE_B32   15, 8, 28
    R4_DS_BPERMUTE_B32   16, 8, 29
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1,  R_VSRC(1),  9
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  11
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  12
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  13
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  14
    R4_V_ADD_F32_E32     28, R_VSRC(28), 15
    R4_V_ADD_F32_E32     29, R_VSRC(29), 16

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 1,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 2,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 4,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 5,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 6,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 7,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 28, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 29, 4, 0
    R4_S_ENDPGM
