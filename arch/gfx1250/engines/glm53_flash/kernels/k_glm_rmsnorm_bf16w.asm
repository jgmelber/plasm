; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_rmsnorm_bf16w.asm - gfx1250-strict RMSNorm
;
; Computes y_f32[i] = x_f32[i] * rsqrt(mean(x^2) + eps) * w[i]
;   - If w_bf16 != 0: w[i] = bf16_to_f32(w_bf16[i])
;   - If w_bf16 == 0: unweighted RMSNorm (w[i] = 1.0f, used for mHC input_norm!)
; Supports any dim multiple of 256 (512, 1536, 4096, 16384).
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[dim])
;   +0x08: u64 x_in     (f32[dim])
;   +0x10: u64 w_bf16   (bf16[dim] or 0 for unweighted)
;   +0x18: u32 dim      (multiple of 256)
;   +0x1C: f32 eps      (e.g. 1e-5f = 0x3727C5AC)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_WAIT_KMCNT      0

    ; Save x base
    R4_S_MOV_B32         18, 6
    R4_S_MOV_B32         19, 7

    ; Pass 1: sum of squares (512 F32/iter = 2048 B/iter via GLOBAL_LOAD_B64)
    R4_S_LSHR_B32        14, 10, R_IMM(9)           ; n_iters = dim / 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8 (2 F32)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 2048

.ss_lp:
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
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
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 reduces 8 waves -> inv_rms -> LDS[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_t0
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_DS_LOAD_B32       6, 10, 16
    R4_DS_LOAD_B32       7, 10, 20
    R4_DS_LOAD_B32       8, 10, 24
    R4_DS_LOAD_B32       9, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_CVT_F32_U32_E32 3, 10
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 11, 2
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_t0:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 21, 2                    ; s21 = inv_rms

    ; Check if w_bf16 == 0 (unweighted)
    R4_S_MOV_B32         6, 18
    R4_S_MOV_B32         7, 19
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_OR_B32          22, 8, 9
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .unweighted_lp

    ; Weighted path: y[i] = x[i] * inv_rms * bf16_to_f32(w[i]) (2 elems/thread via B64/B32)
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 0            ; v11 = tid * 4 (2 bf16 offset)
    R4_S_MOV_B32_LIT     17, 1024                   ; w stride = 512 * 2
    R4_S_MOV_B32_LIT     23, 0xFFFF0000
.w_lp:
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0                 ; v[4:5] = x0, x1
    R4_GLOBAL_LOAD_B32   6, 11, 8, 0                ; v6 = {w1, w0} bf16
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 6            ; w0 f32
    R4_V_AND_B32_E32     8, 23, 6                   ; w1 f32
    R4_V_MUL_F32_E32     4, 21, 4
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, 21, 5
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .w_lp
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.unweighted_lp:
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, 21, 4
    R4_V_MUL_F32_E32     5, 21, 5
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .unweighted_lp
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
