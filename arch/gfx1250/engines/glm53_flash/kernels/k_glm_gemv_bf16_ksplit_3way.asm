; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_gemv_bf16_ksplit_3way.asm - gfx1250-strict
;   Fused 3-Way 8-Wave K-Split BF16 GEMV for KDA Gate Projections
;
; Fuses f_a [128, 4096] + g_a [128, 4096] + b_proj [32, 4096] into 1 dispatch!
;   tgid in 0..127     -> y0[tgid]      = W0[tgid, :] @ x
;   tgid in 128..255   -> y1[tgid-128]  = W1[tgid-128, :] @ x
;   tgid in 256..287   -> y2[tgid-256]  = W2[tgid-256, :] @ x
; Eliminates 68 dispatches & barriers per token!
;
; Kernarg (64B):
;   +0x00: u64 x_in
;   +0x08: u64 y0       +0x10: u64 W0
;   +0x18: u64 y1       +0x20: u64 W1
;   +0x28: u64 y2       +0x30: u64 W2
;   +0x38: u32 K        (4096, multiple of 2048)
;   +0x3C: u32 _pad
; Launch: block_x = 256, grid_x = 288 * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..287)
    R4_S_LOAD_B64        6, 0, 0                    ; s[6:7] = x_in
    R4_S_LOAD_B32        11, 0, 56                  ; s11 = K
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     12, 128
    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .way0
    R4_S_SUB_CO_U32         2, 2, 12
    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .way1
    R4_S_SUB_CO_U32         2, 2, 12
    R4_S_LOAD_B64        4, 0, 40                   ; s[4:5] = y2
    R4_S_LOAD_B64        8, 0, 48                   ; s[8:9] = W2
    R4_S_BRANCH          .loaded
.way0:
    R4_S_LOAD_B64        4, 0, 8                    ; s[4:5] = y0
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9] = W0
    R4_S_BRANCH          .loaded
.way1:
    R4_S_LOAD_B64        4, 0, 24                   ; s[4:5] = y1
    R4_S_LOAD_B64        8, 0, 32                   ; s[8:9] = W1
.loaded:
    R4_S_WAIT_KMCNT      0

    ; W += row * K * 2
    R4_S_LSHL_B32        12, 11, R_IMM(1)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        14, 11, R_IMM(11)          ; K / 2048
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096
    R4_S_MOV_B32_LIT     17, 8192
    R4_S_MOV_B32_LIT     18, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0
    R4_V_MOV_B32_E32     3, R_IMM(0)

.k_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 8, 0
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0
    R4_GLOBAL_LOAD_B128  12, 2, 6, 16
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), (4 + _j)
    R4_V_AND_B32_E32     17, 18, (4 + _j)
    R4_V_FMAC_F32_E32    3, R_VSRC(16), (8 + _j * 2)
    R4_V_FMAC_F32_E32    3, R_VSRC(17), (9 + _j * 2)
    %assign _j _j + 1
    %endrep

    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    3, 16
    R4_V_AND_B32_E32     18, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 19, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 19
    R4_DS_STORE_B32      20, 3, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_DS_LOAD_B32       4, 1, 0
    R4_DS_LOAD_B32       5, 1, 4
    R4_DS_LOAD_B32       6, 1, 8
    R4_DS_LOAD_B32       7, 1, 12
    R4_DS_LOAD_B32       8, 1, 16
    R4_DS_LOAD_B32       9, 1, 20
    R4_DS_LOAD_B32       10, 1, 24
    R4_DS_LOAD_B32       11, 1, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 13
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
