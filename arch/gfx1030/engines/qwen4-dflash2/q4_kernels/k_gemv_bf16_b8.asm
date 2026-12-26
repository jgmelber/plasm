; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_bf16_b8.asm - RDNA4 (gfx1201) 8-Token BF16 GEMV
; Reads W_bf16 ONCE for all 8 tokens (two 4-token passes per weight load), 36 VGPRs!
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_bf16, +0x10: u64 x_base
;   +0x18: u32 M, +0x1C: u32 K (K%128==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = M * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 36, 0, 0x80
times (256 - 64) db 0

%macro BF16_FMAC4 2                 ; acc_v, x_base_v
    R4_V_FMAC_F32_E32    %1, R_VSRC(28), (%2 + 0)
    R4_V_FMAC_F32_E32    %1, R_VSRC(29), (%2 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(30), (%2 + 2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(31), (%2 + 3)
%endmacro

%macro BF_DPP_RED 1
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
    R4_S_LSHL_B32        13, 11, R_IMM(1)           ; row_bytes = K * 2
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
    R4_S_MOV_B32_LIT     16, 256                    ; 128 * 2 bytes for W_bf16
    R4_S_MOV_B32_LIT     17, 512                    ; 128 * 4 bytes for x_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = lane * 8 (W b64)
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 0             ; v6 = lane * 16 (x b128)

    ; 8 accumulators: v[1, 2, 4, 5, 7, 10, 32, 33]
    R4_V_MOV_B32_E32     1,  R_IMM(0)
    R4_V_MOV_B32_E32     2,  R_IMM(0)
    R4_V_MOV_B32_E32     4,  R_IMM(0)
    R4_V_MOV_B32_E32     5,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)

.lp8:
    R4_GLOBAL_LOAD_B64   8,  3, 6,  0               ; v[8:9] = 4 BF16 weights (ONCE!)
    R4_GLOBAL_LOAD_B128  12, 6, 8,  0               ; x0
    R4_GLOBAL_LOAD_B128  16, 6, 18, 0               ; x1
    R4_GLOBAL_LOAD_B128  20, 6, 20, 0               ; x2
    R4_GLOBAL_LOAD_B128  24, 6, 22, 0               ; x3
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 8           ; w0
    R4_V_AND_B32_E32     29, 26, 8                  ; w1
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 9           ; w2
    R4_V_AND_B32_E32     31, 26, 9                  ; w3

    BF16_FMAC4           1, 12
    BF16_FMAC4           2, 16
    BF16_FMAC4           4, 20
    BF16_FMAC4           5, 24

    R4_GLOBAL_LOAD_B128  12, 6, 28, 0               ; x4
    R4_GLOBAL_LOAD_B128  16, 6, 30, 0               ; x5
    R4_GLOBAL_LOAD_B128  20, 6, 32, 0               ; x6
    R4_GLOBAL_LOAD_B128  24, 6, 34, 0               ; x7
    R4_S_WAIT_LOADCNT    0

    BF16_FMAC4           7,  12
    BF16_FMAC4           10, 16
    BF16_FMAC4           32, 20
    BF16_FMAC4           33, 24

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
    R4_S_CBRANCH_SCC1    .lp8

    BF_DPP_RED           1
    BF_DPP_RED           2
    BF_DPP_RED           4
    BF_DPP_RED           5
    BF_DPP_RED           7
    BF_DPP_RED           10
    BF_DPP_RED           32
    BF_DPP_RED           33
    R4_V_MOV_B32_E32     12, R_IMM(64)
    R4_DS_BPERMUTE_B32   13, 12, 1
    R4_DS_BPERMUTE_B32   14, 12, 2
    R4_DS_BPERMUTE_B32   15, 12, 4
    R4_DS_BPERMUTE_B32   16, 12, 5
    R4_DS_BPERMUTE_B32   17, 12, 7
    R4_DS_BPERMUTE_B32   18, 12, 10
    R4_DS_BPERMUTE_B32   19, 12, 32
    R4_DS_BPERMUTE_B32   20, 12, 33
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1,  R_VSRC(1),  13
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  14
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  15
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  16
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18
    R4_V_ADD_F32_E32     32, R_VSRC(32), 19
    R4_V_ADD_F32_E32     33, R_VSRC(33), 20

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 2,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 4,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 5,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 7,  4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 10, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 32, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 33, 4, 0
    R4_S_ENDPGM
