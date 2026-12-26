; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_rmsnorm_bf16.asm - gfx1250-strict RMSNorm (BF16 w)
;
; Computes y[i] = x[i] * rsqrt(mean(x^2) + eps) * bf16_to_f32(w_bf16[i])
; Supports dim = 512 (kv_a_layernorm), 2048 (q_a_layernorm), 6144 (hidden).
;
; 1 WG = 128 threads (4 Wave32s), 4 F32s/lane = 512 elements/iter.
; LDS = 16 bytes (4 wave partials).
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[dim])
;   +0x08: u64 x_in     (f32[dim])
;   +0x10: u64 w_bf16   (bf16[dim])
;   +0x18: u32 dim      (multiple of 512: 512, 2048, or 6144)
;   +0x1C: f32 eps      (0x3727C5AC = 1e-5f)
; Launch: block_x = 128, grid_x = 128, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 32, 16, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         18, 6                      ; save x_lo
    R4_S_MOV_B32         19, 7                      ; save x_hi

    ; Pass 1: sum of squares (512 F32s/iter = 2048 bytes/iter)
    R4_S_LSHR_B32        14, 10, R_IMM(9)           ; n_iters = dim / 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (b128 off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (b64 off for 4 BF16)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 2048                   ; x stride = 512 * 4
    R4_S_MOV_B32_LIT     17, 1024                   ; w stride = 512 * 2
    R4_S_MOV_B32_LIT     21, 0xFFFF0000

.ss_lp:
    G1250_GLOBAL_LOAD_B128_DEV 4, 1, 6, 0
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
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 sums 4 wave partials & computes inv_rms -> LDS[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_t0
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_CVT_F32_U32_E32 3, 10                      ; (float)dim
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 11, 2
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_t0:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Broadcast inv_rms -> s22
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 22, 2

    ; Pass 2: y[i] = x[i] * inv_rms * bf16_to_f32(w[i])
    R4_S_MOV_B32         6, 18
    R4_S_MOV_B32         7, 19
    R4_S_MOV_B32         15, R_IMM(0)

.out_lp:
    G1250_GLOBAL_LOAD_B128_DEV 4, 1, 6, 0           ; v[4:7] = 4 x F32 x
    R4_GLOBAL_LOAD_B64   12, 11, 8, 0               ; v[12:13] = 4 x BF16 w
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12
    R4_V_AND_B32_E32     15, 21, 12
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13
    R4_V_AND_B32_E32     17, 21, 13

    R4_V_MUL_F32_E32     4, 22, 4
    R4_V_MUL_F32_E32     5, 22, 5
    R4_V_MUL_F32_E32     6, 22, 6
    R4_V_MUL_F32_E32     7, 22, 7

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 15
    R4_V_MUL_F32_E32     6, R_VSRC(6), 16
    R4_V_MUL_F32_E32     7, R_VSRC(7), 17

    G1250_GLOBAL_STORE_B32_DEV 1, 4, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 5, 4, 4
    G1250_GLOBAL_STORE_B32_DEV 1, 6, 4, 8
    G1250_GLOBAL_STORE_B32_DEV 1, 7, 4, 12

    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .out_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
