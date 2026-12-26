; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_rmsnorm_k3.asm - gfx1250-strict Vectorized RMSNorm
;
; Supports all Kimi K3 & DSpark dims (multiple of 128: 128, 512, 1536, 3584, 7168).
; flags bit 0 == 0: w is BF16[dim]
; flags bit 0 == 1: w is F32[dim]
;
; 1 WG per token (block_x=128 = 4 Wave32s), LDS = 16 bytes (4 wave partials).
; Each iteration processes 128 F32 elements (1 per lane).
;
; Kernarg (40B):
;   +0x00: u64 y_out (f32[B, dim])
;   +0x08: u64 x_in  (f32[B, dim])
;   +0x10: u64 w_ptr (bf16[dim] or f32[dim])
;   +0x18: u32 dim   (multiple of 128)
;   +0x1C: f32 eps   (1e-5f = 0x3727C5AC)
;   +0x20: u32 flags (0=BF16 w, 1=F32 w)
;   +0x24: u32 _pad
; Launch: block_x = 128, grid_x = B * 128, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 16, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = flags
    R4_S_WAIT_KMCNT      0

    ; Offset y and x by tok * dim * 4
    R4_S_LSHL_B32        13, 10, R_IMM(2)
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         18, 6                      ; save x_lo
    R4_S_MOV_B32         19, 7                      ; save x_hi

    ; Pass 1: sum_sq over dim (128 elems/iter = 512 bytes/iter)
    R4_S_LSHR_B32        14, 10, R_IMM(7)           ; n_iters = dim / 128
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f

.ss_lp:
    R4_GLOBAL_LOAD_B32   4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .ss_lp

    ; Reduce across Wave32 -> LDS[wave_id*4]
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0             ; wave_id (0..3)
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; lane
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 5
    R4_DS_STORE_B32      7, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Sum 4 wave partials from LDS[0..12]
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       2, 7, 0
    R4_DS_LOAD_B32       3, 7, 4
    R4_DS_LOAD_B32       4, 7, 8
    R4_DS_LOAD_B32       5, 7, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    R4_V_CVT_F32_U32_E32 3, 10                      ; float(dim)
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 11, 2                   ; + eps
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

    ; Pass 2: y = x * inv_rms * w
    R4_S_MOV_B32         6, 18
    R4_S_MOV_B32         7, 19
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_AND_B32         21, 12, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_f32

    ; BF16 weights (256 bytes/iter)
    R4_S_MOV_B32_LIT     17, 256
    R4_V_LSHLREV_B32_E32 8, R_IMM(1), 0             ; v8 = tid * 2
.p2_bf16_lp:
    R4_GLOBAL_LOAD_B32   4, 1, 6, 0
    R4_GLOBAL_LOAD_U16   5, 8, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5            ; bf16 -> f32
    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .p2_bf16_lp
    R4_S_ENDPGM

.p2_f32:
.p2_f32_lp:
    R4_GLOBAL_LOAD_B32   4, 1, 6, 0
    R4_GLOBAL_LOAD_B32   5, 1, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .p2_f32_lp
    R4_S_ENDPGM
