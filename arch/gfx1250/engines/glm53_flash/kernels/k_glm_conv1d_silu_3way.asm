; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_conv1d_silu_3way.asm - gfx1250-strict
;   Fused 3-Way Causal Conv1d + SiLU (q, k, v in 1 dispatch!)
;
; Eliminates 68 dispatches & barriers per token!
;
; Kernarg (80B):
;   +0x00: u64 x0       +0x08: u64 st0      +0x10: u64 w0
;   +0x18: u64 x1       +0x20: u64 st1      +0x28: u64 w1
;   +0x30: u64 x2       +0x38: u64 st2      +0x40: u64 w2
;   +0x48: u32 dim      (4096, multiple of 256)
;   +0x4C: u32 _pad
; Launch: block_x = 256, grid_x = 3 * dim, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B32        10, 0, 72                  ; s10 = dim
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        11, 10, R_IMM(8)           ; wgs_per_way = dim / 256
    R4_S_CMP_LT_U32      2, 11
    R4_S_CBRANCH_SCC1    .way0
    R4_S_SUB_CO_U32         2, 2, 11
    R4_S_CMP_LT_U32      2, 11
    R4_S_CBRANCH_SCC1    .way1
    R4_S_SUB_CO_U32         2, 2, 11
    R4_S_LOAD_B128       4, 0, 48                   ; s[4:5]=x2, s[6:7]=st2
    R4_S_LOAD_B64        8, 0, 64                   ; s[8:9]=w2
    R4_S_BRANCH          .loaded
.way0:
    R4_S_LOAD_B128       4, 0, 0
    R4_S_LOAD_B64        8, 0, 16
    R4_S_BRANCH          .loaded
.way1:
    R4_S_LOAD_B128       4, 0, 24
    R4_S_LOAD_B64        8, 0, 40
.loaded:
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = c
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; c * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; c * 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 1             ; c * 8

    R4_GLOBAL_LOAD_B32   5,  2, 4, 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B64   12, 4, 8, 0
    R4_S_MOV_B32_LIT     14, 0xFFFF0000
    R4_S_MOV_B32_LIT     15, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     8,  R_VSRC(9)
    R4_V_MOV_B32_E32     9,  R_VSRC(10)
    R4_V_MOV_B32_E32     10, R_VSRC(11)
    R4_V_MOV_B32_E32     11, R_VSRC(5)
    R4_GLOBAL_STORE_B32  3, 8,  6, 0
    R4_GLOBAL_STORE_B32  3, 9,  6, 4
    R4_GLOBAL_STORE_B32  3, 10, 6, 8
    R4_GLOBAL_STORE_B32  3, 11, 6, 12

    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12
    R4_V_AND_B32_E32     15, 14, 12
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13
    R4_V_AND_B32_E32     17, 14, 13

    R4_V_MUL_F32_E32     6, R_VSRC(8),  14
    R4_V_FMAC_F32_E32    6, R_VSRC(9),  15
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 16
    R4_V_FMAC_F32_E32    6, R_VSRC(11), 17

    R4_V_MUL_F32_E32     7, 15, 6
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7

    R4_GLOBAL_STORE_B32  2, 6, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
