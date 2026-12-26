; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_dense_gu_swiglu_mxfp4.asm - Fused Dense/Shared Gate+Up+SwiGLU
;
; Computes h_out[m] = silu(dot(dequant(W_gate[m]), x)) * dot(dequant(W_up[m]), x)
; Used for Dense MLP (L0..2: M=1536, K=6144) and Shared Expert (L3..77: M=256, K=6144).
;
; Kernarg (56B):
;   +0x00: u64 h_out    (f32[M])
;   +0x08: u64 W_gate   (u8[M, K/2])
;   +0x10: u64 S_gate   (u8[M, K/32])
;   +0x18: u64 W_up     (u8[M, K/2])
;   +0x20: u64 S_up     (u8[M, K/32])
;   +0x28: u64 x_f32    (f32[K])
;   +0x30: u32 M        (even: 1536 or 256)
;   +0x34: u32 K        (multiple of 512: 6144)
; Launch: block_x = 32, grid_x = (M / 2) * 32 = M * 16, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 56, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B64        16, 0, 48
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        18, 2, R_IMM(1)
    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHR_B32        19, 17, R_IMM(1)
    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      6,  6,  20
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 6,  19
    R4_S_ADD_CO_CI_U32   27, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      28, 10, 19
    R4_S_ADD_CO_CI_U32   29, 11, R_IMM(0)

    R4_S_LSHR_B32        19, 17, R_IMM(5)
    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      30, 8,  19
    R4_S_ADD_CO_CI_U32   31, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      32, 12, 19
    R4_S_ADD_CO_CI_U32   33, 13, R_IMM(0)

    R4_S_LSHR_B32        21, 17, R_IMM(9)
    R4_S_MOV_B32         22, R_IMM(0)
    R4_S_MOV_B32_LIT     23, 256
    R4_S_MOV_B32_LIT     24, 2048
    R4_S_MOV_B32_LIT     34, 0x3F000000
    R4_S_MOV_B32_LIT     35, 0xBF000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(6), 0
    R4_V_LSHRREV_B32_E32 3, R_IMM(1), 0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

%macro FP4_DOT8_DGU 2
    %assign _n 0
    %rep 8
    %if _n > 0
    R4_V_LSHRREV_B32_E32 %1, R_IMM(4), %1
    %endif
    R4_V_AND_B32_E32     37, R_IMM(7), %1
    R4_V_LSHLREV_B32_E32 38, R_IMM(22), 37
    R4_V_ADD_NC_U32_E32  38, 34, 38
    R4_V_ADD_F32_E32     39, 35, 38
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

.k_lp:
    G1250_GLOBAL_LOAD_B128_DEV 8,  2, 14, 0
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 14, 16
    G1250_GLOBAL_LOAD_B128_DEV 16, 2, 14, 32
    G1250_GLOBAL_LOAD_B128_DEV 20, 2, 14, 48
    R4_GLOBAL_LOAD_B64   24, 1, 6,  0
    R4_GLOBAL_LOAD_B64   26, 1, 10, 0
    R4_GLOBAL_LOAD_B64   28, 1, 26, 0
    R4_GLOBAL_LOAD_B64   30, 1, 28, 0
    R4_GLOBAL_LOAD_U8    32, 3, 8,  0
    R4_GLOBAL_LOAD_U8    33, 3, 12, 0
    R4_GLOBAL_LOAD_U8    34, 3, 30, 0
    R4_GLOBAL_LOAD_U8    35, 3, 32, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 32, R_IMM(23), 32
    R4_V_LSHLREV_B32_E32 33, R_IMM(23), 33
    R4_V_LSHLREV_B32_E32 34, R_IMM(23), 34
    R4_V_LSHLREV_B32_E32 35, R_IMM(23), 35

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DGU         24, 8
    FP4_DOT8_DGU         25, 16
    R4_V_FMAC_F32_E32    4, R_VSRC(36), 32

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DGU         26, 8
    FP4_DOT8_DGU         27, 16
    R4_V_FMAC_F32_E32    5, R_VSRC(36), 33

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DGU         28, 8
    FP4_DOT8_DGU         29, 16
    R4_V_FMAC_F32_E32    6, R_VSRC(36), 34

    R4_V_MOV_B32_E32     36, R_IMM(0)
    FP4_DOT8_DGU         30, 8
    FP4_DOT8_DGU         31, 16
    R4_V_FMAC_F32_E32    7, R_VSRC(36), 35

    R4_S_ADD_CO_U32      6,  6,  23
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 23
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 23
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(16)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(16)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, R_IMM(16)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, R_IMM(16)
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 24
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 21
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    4, 36
    R4_WAVE32_SUM_F32    5, 36
    R4_WAVE32_SUM_F32    6, 36
    R4_WAVE32_SUM_F32    7, 36

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MUL_F32_LIT     36, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     36, R_VSRC(36)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 36
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5

    R4_V_MUL_F32_LIT     36, 0xBFB8AA3B, 6
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     36, R_VSRC(36)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 36
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7

    R4_S_LSHL_B32        26, 18, R_IMM(2)
    R4_V_MOV_B32_E32     37, 26
    G1250_GLOBAL_STORE_B32_DEV 37, 4, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 37, 6, 4, 4
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
    R4_S_NOP             0
    R4_S_NOP             0
    R4_S_NOP             0
    R4_S_NOP             0
