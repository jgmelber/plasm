; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_rmsnorm_gemma.asm - gfx1250 Zero-Centered GemmaRMSNorm
;
; Computes: y[i] = x[i] * rsqrt(mean(x^2) + eps) * (1.0f + w_bf16[i])
; Supports dim = 6144 (6 * 1024) or any multiple of 1024.
; 1 WG = 256 threads (8 Wave32s), LDS = 32 bytes.
; The SPX BF16 path for dim=6144 keeps v12:35 (residual) and
; v36:59 (weights) live through the same sum-of-squares reduction.
;
; Kernarg (32B):
;   +0x00: u64 y_out (act[dim])
;   +0x08: u64 x_in  (f32[dim])
;   +0x10: u64 w_bf16 (bf16[dim])
;   +0x18: u32 dim (6144)
;   +0x1C: f32 eps (1e-6f = 0x358637BD)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"

%ifdef MM_BF16_ACT
%ifdef MM_SPX_TP4
    %define KEEP_ROW
%endif
%endif
%ifdef MM_T4_PAGED
; Variable-M extension (40 B):
;   +0x20: u32 M_pad
;   +0x24: u32 _pad
; Launch: block_x = 256, grid_x = M_pad * 256
%ifdef KEEP_ROW
GFX1250_KERNEL_DESC 256, 40, 32, 64, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 40, 32, 24, 0, 0x80
%endif
%elifdef KEEP_ROW
GFX1250_KERNEL_DESC 256, 32, 32, 64, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 32, 32, 24, 0, 0x80
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    R4_S_MOV_B32         3, S_TTMP9                 ; s3 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = M_pad
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      3, 12
    R4_S_CBRANCH_SCC1    .t4_norm_row_ok
    R4_S_ENDPGM
.t4_norm_row_ok:
    R4_S_MOV_B32_LIT     13, MM_ROW_BYTES
    R4_S_MUL_I32         13, 3, 13
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32_LIT     13, MM_RES_BYTES
    R4_S_MUL_I32         13, 3, 13
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%else
    MM_ROW
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_ROW_BYTES, 4
    MM_ADVANCE MM_RES_BYTES, 6
%endif

    ; Pass 1: sum of squares (1024 F32s/iter = 4096 B/iter)
    R4_S_LSHR_B32        14, 10, R_IMM(10)          ; n_iters = dim / 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 b128 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (BF16 b64 offset)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq
%ifdef KEEP_ROW
    ; Keep all six FP32 vectors in registers for the 6144-wide model.
    ; Queue the BF16 weights behind them, then reduce in the original order.
    R4_S_CMP_EQ_U32      14, R_IMM(6)
    R4_S_CBRANCH_SCC0    .stream
%assign i 0
%rep 6
    R4_GLOBAL_LOAD_B128  12+4*i, 1, 6, 4096*i
%assign i i+1
%endrep
%assign i 0
%rep 6
    R4_GLOBAL_LOAD_B64   36+4*i, 11, 8, 2048*i
%assign i i+1
%endrep
%assign i 0
%rep 24
%if i % 4 == 0
    R4_S_WAIT_LOADCNT    (11-i/4)
%endif
    R4_V_FMAC_F32_E32    2, R_VSRC(12+i), 12+i
%assign i i+1
%endrep
    R4_S_BRANCH          .reduce
.stream:
%endif
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096
    R4_S_MOV_B32_LIT     17, 2048
    R4_S_MOV_B32         18, 6                      ; save x_lo
    R4_S_MOV_B32         19, 7                      ; save x_hi

.ss_lp:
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

.reduce:
    ; Reduce across Wave32 -> LDS[wave_id*4]
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Sum 8 wave partials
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

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    R4_V_CVT_F32_U32_E32 3, 10
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(3), 11
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

%ifdef KEEP_ROW
    R4_S_CMP_EQ_U32      14, R_IMM(6)
    R4_S_CBRANCH_SCC0    .reload
    R4_S_WAIT_LOADCNT    0
%assign i 0
%rep 6
    ACT_WIDEN4 (36+4*i)
%assign i i+1
%endrep
%assign i 0
%rep 24
    R4_V_ADD_F32_E32     36+i, R_F1, 36+i
    R4_V_MUL_F32_E32     12+i, R_VSRC(12+i), 2
%assign i i+1
%endrep
%assign i 0
%rep 24
    R4_V_MUL_F32_E32     12+i, R_VSRC(12+i), 36+i
%assign i i+1
%endrep
    R4_S_MOV_B32_LIT     17, 2048
%assign i 0
%rep 6
    ACT_STORE4 11, (12+4*i), 4
%if i < 5
    R4_V_ADD_NC_U32_E32 11, 17, 11
%endif
%assign i i+1
%endrep
    R4_S_ENDPGM
.reload:
%endif
    ; Pass 2: y = x * inv_rms * (1.0f + w_bf16)
    R4_S_MOV_B32         6, 18
    R4_S_MOV_B32         7, 19
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     21, 0xFFFF0000

.norm_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = x
    R4_GLOBAL_LOAD_B64   12, 11, 8, 0               ; v[12:13] = 4 x w_bf16
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12
    R4_V_AND_B32_E32     15, 21, 12
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13
    R4_V_AND_B32_E32     17, 21, 13

    ; Gemma zero-centered: eff_w = 1.0f + w
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17

    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 2
    R4_V_MUL_F32_E32     7, R_VSRC(7), 2

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 15
    R4_V_MUL_F32_E32     6, R_VSRC(6), 16
    R4_V_MUL_F32_E32     7, R_VSRC(7), 17

%ifdef MM_BF16_ACT
    ACT_STORE4 11, 4, 4
    R4_S_ADD_CO_U32      4, 4, 17
%else
    ACT_STORE4 1, 4, 4
    R4_S_ADD_CO_U32      4, 4, 16
%endif
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .norm_lp

    R4_S_ENDPGM
