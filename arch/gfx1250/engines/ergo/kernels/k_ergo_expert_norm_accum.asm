; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_expert_norm_accum.asm - Per-Expert / Shared RMSNorm + Weighted Accum
;
; Computes:
;   accum_io[i] += (exp_out[i] * rsqrt(mean(exp_out^2) + 1e-12) * scale_f32[i]) * weight_f32
;
; Used for BOTH:
;   1. Routed expert output norm + topk_w weighted accumulation into routed_partial[8192]
;   2. Shared expert output norm + add into routed_sum[8192] (with weight_f32 = 1.0f)
;
; 1 WG = 256 threads (8 Wave32s), LDS = 32 bytes.
;
; Kernarg (32B):
;   +0x00: u64 accum_io   (f32[dim])
;   +0x08: u64 exp_out    (f32[dim])
;   +0x10: u64 scale_f32  (f32[dim])
;   +0x18: f32 weight_f32 (topk_w or 1.0f)
;   +0x1C: u32 dim        (8192)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=accum, s[6:7]=exp, s[8:9]=scale, s10=w_f32, s11=dim
    R4_S_WAIT_KMCNT      0

    ; Save exp_out base
    R4_S_MOV_B32         18, 6
    R4_S_MOV_B32         19, 7

    ; Pass 1: sum_sq of exp_out
    R4_S_LSHR_B32        14, 11, R_IMM(10)          ; n_iters = dim / 1024 (8)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096

.ss_lp:
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .ss_lp

    ; Wave32 DPP reduction -> LDS[wave_id * 4]
    R4_WAVE32_SUM_F32    2, 3
    R4_V_AND_B32_E32     8, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 8
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 9
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 computes inv_rms * weight_f32 -> LDS[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_t0
    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2,  10, 0
    R4_DS_LOAD_B32       3,  10, 4
    R4_DS_LOAD_B32       4,  10, 8
    R4_DS_LOAD_B32       5,  10, 12
    R4_DS_LOAD_B32       6,  10, 16
    R4_DS_LOAD_B32       7,  10, 20
    R4_DS_LOAD_B32       8,  10, 24
    R4_DS_LOAD_B32       9,  10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_CVT_F32_U32_E32 3, 11                      ; (float)dim
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_LIT     2, 0x2B8CBCCC, 2           ; + 1e-12f
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; inv_rms
    R4_V_MUL_F32_E32     2, 10, 2                   ; inv_rms * weight_f32
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_t0:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 21, 2                    ; s21 = inv_rms * weight_f32

    ; Pass 2: accum[i] += exp_out[i] * s21 * scale_f32[i]
    R4_S_MOV_B32         6, 18
    R4_S_MOV_B32         7, 19
    R4_S_MOV_B32         15, R_IMM(0)

.out_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 6, 0                ; exp_out
    R4_GLOBAL_LOAD_B128  8,  1, 8, 0                ; scale_f32
    R4_GLOBAL_LOAD_B128  12, 1, 4, 0                ; accum_io
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 21, 4
    R4_V_MUL_F32_E32     5, 21, 5
    R4_V_MUL_F32_E32     6, 21, 6
    R4_V_MUL_F32_E32     7, 21, 7

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_FMAC_F32_E32    12, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    13, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    14, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    15, R_VSRC(7), 11

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 12, 4, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 13, 4, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 14, 4, 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 15, 4, 12

    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .out_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
