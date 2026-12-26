; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_moe_dn_accum_mxfp4.asm - High-BW EP8 Routed Down + Accum
;
; Kernarg (48B):
;   +0x00: u64 y_io         (f32[6144], read-modify-write += routed experts)
;   +0x08: u64 W_down       (u8[32, 6144, 1024])
;   +0x10: u64 S_down       (u8[32, 6144, 64])
;   +0x18: u64 h_in         (f32[8, 2048])
;   +0x20: u64 local_ids    (i32[8])
;   +0x28: u64 local_w      (f32[8])
; Launch: block_x = 32, grid_x = (6144 / 4) * 32 = 1536 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_S_MOV_B32_LIT     17, 6144
    R4_S_CMP_LT_U32      16, 17
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHL_B32        17, 16, R_IMM(10)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        17, 16, R_IMM(6)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(6), 0
    R4_V_LSHRREV_B32_E32 3, R_IMM(1), 0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         17, R_IMM(0)
    R4_S_MOV_B32_LIT     36, 0x600000
    R4_S_MOV_B32_LIT     37, 0x060000
    R4_S_MOV_B32_LIT     38, 256
    R4_S_MOV_B32_LIT     39, 2048
    R4_S_MOV_B32_LIT     40, 0x3F000000
    R4_S_MOV_B32_LIT     41, 0xBF000000
    R4_S_MOV_B32_LIT     42, 1024
    R4_S_MOV_B32_LIT     43, 64

%macro FP4_DOT8_DN 2
    %assign _n 0
    %rep 8
    %if _n > 0
    R4_V_LSHRREV_B32_E32 %1, R_IMM(4), %1
    %endif
    R4_V_AND_B32_E32     37, R_IMM(7), %1
    R4_V_LSHLREV_B32_E32 38, R_IMM(22), 37
    R4_V_ADD_NC_U32_E32  38, 40, 38
    R4_V_ADD_F32_E32     39, 41, 38
    R4_V_ADD_F32_E32     39, R_VSRC(39), 39
    R4_V_CMP_GT_U32_E32  R_IMM(2), 37
    R4_V_CNDMASK_B32_E32 38, R_VSRC(38), 39
    R4_V_AND_B32_E32     40, R_IMM(8), %1
    R4_V_LSHLREV_B32_E32 40, R_IMM(28), 40
    R4_V_OR_B32_E32      38, R_VSRC(38), 40
    R4_V_FMAC_F32_E32    36, R_VSRC(38), (%2 + _n)
    %assign _n _n + 1
    %endrep
%endmacro

.slot_lp:
    R4_S_LSHL_B32        18, 17, R_IMM(2)
    R4_S_ADD_CO_U32      20, 12, 18
    R4_S_ADD_CO_CI_U32   21, 13, R_IMM(0)
    R4_S_LOAD_B32        19, 20, 0
    R4_S_ADD_CO_U32      22, 14, 18
    R4_S_ADD_CO_CI_U32   23, 15, R_IMM(0)
    R4_S_LOAD_B32        44, 22, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC0    .slot_next

    R4_S_MUL_I32         18, 19, 36
    R4_S_ADD_CO_U32      20, 6,  18
    R4_S_ADD_CO_CI_U32   21, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 42
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 42
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 42
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)

    R4_S_MUL_I32         18, 19, 37
    R4_S_ADD_CO_U32      28, 8,  18
    R4_S_ADD_CO_CI_U32   29, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 43
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 43
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 43
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    R4_S_LSHL_B32        18, 17, R_IMM(13)
    R4_S_ADD_CO_U32      46, 10, 18
    R4_S_ADD_CO_CI_U32   47, 11, R_IMM(0)

    R4_V_MOV_B32_E32     41, R_IMM(0)
    R4_V_MOV_B32_E32     42, R_IMM(0)
    R4_V_MOV_B32_E32     43, R_IMM(0)
    R4_V_MOV_B32_E32     44, R_IMM(0)
    R4_S_MOV_B32         45, R_IMM(0)

.k_lp:
    G1250_GLOBAL_LOAD_B128_DEV 8,  2, 46, 0
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 46, 16
    G1250_GLOBAL_LOAD_B128_DEV 16, 2, 46, 32
    G1250_GLOBAL_LOAD_B128_DEV 20, 2, 46, 48
    R4_GLOBAL_LOAD_B64   24, 1, 20, 0
    R4_GLOBAL_LOAD_B64   26, 1, 22, 0
    R4_GLOBAL_LOAD_B64   28, 1, 24, 0
    R4_GLOBAL_LOAD_B64   30, 1, 26, 0
    R4_GLOBAL_LOAD_U8    32, 3, 28, 0
    R4_GLOBAL_LOAD_U8    33, 3, 30, 0
    R4_GLOBAL_LOAD_U8    34, 3, 32, 0
    R4_GLOBAL_LOAD_U8    35, 3, 34, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 32, R_IMM(23), 32
    R4_V_LSHLREV_B32_E32 33, R_IMM(23), 33
    R4_V_LSHLREV_B32_E32 34, R_IMM(23), 34
    R4_V_LSHLREV_B32_E32 35, R_IMM(23), 35

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DN          24, 8
    FP4_DOT8_DN          25, 16
    R4_V_FMAC_F32_E32    41, R_VSRC(36), 32

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DN          26, 8
    FP4_DOT8_DN          27, 16
    R4_V_FMAC_F32_E32    42, R_VSRC(36), 33

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DN          28, 8
    FP4_DOT8_DN          29, 16
    R4_V_FMAC_F32_E32    43, R_VSRC(36), 34

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DN          30, 8
    FP4_DOT8_DN          31, 16
    R4_V_FMAC_F32_E32    44, R_VSRC(36), 35

    R4_S_ADD_CO_U32      20, 20, 38
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 38
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 38
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 38
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(16)
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, R_IMM(16)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, R_IMM(16)
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(16)
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, 39
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
    R4_S_ADD_CO_U32      45, 45, R_IMM(1)
    R4_S_CMP_LT_U32      45, R_IMM(4)
    R4_S_CBRANCH_SCC1    .k_lp

    R4_V_FMAC_F32_E32    4, 44, 41
    R4_V_FMAC_F32_E32    5, 44, 42
    R4_V_FMAC_F32_E32    6, 44, 43
    R4_V_FMAC_F32_E32    7, 44, 44

.slot_next:
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, R_IMM(8)
    R4_S_CBRANCH_SCC1    .slot_lp

    R4_WAVE32_SUM_F32    4, 36
    R4_WAVE32_SUM_F32    5, 36
    R4_WAVE32_SUM_F32    6, 36
    R4_WAVE32_SUM_F32    7, 36

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        19, 16, R_IMM(2)
    R4_V_MOV_B32_E32     37, 19
    G1250_GLOBAL_LOAD_B128_DEV 8, 37, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    G1250_GLOBAL_STORE_B32_DEV 37, 4, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 37, 5, 4, 4
    G1250_GLOBAL_STORE_B32_DEV 37, 6, 4, 8
    G1250_GLOBAL_STORE_B32_DEV 37, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
