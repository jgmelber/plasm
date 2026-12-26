; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_res_gate_b8.asm - Batched Muse Spark Residual Gate
;
; Native B-batched MuseSpark1xNormPreservingResidualConnection (in-place on x):
; w = bf16_to_f32(gate_w[i]) * inv_temp (inv_temp = 1/0.3 = 3.3333333f)
; beta = sigmoid(w)
; alpha_sq = max(1.0f - beta * beta, 0.001f) (1e-3 = 0x3A83126F)
; alpha = alpha_sq * rsqrt(alpha_sq)
; x[b, i] = alpha * x[b, i] + beta * y[b, i] for all b = 0..B-1
;
; 1 WG = 64 elements of 1 token:
; wgs_per_tok = N / 64
; b = tgid / wgs_per_tok
; i = (tgid % wgs_per_tok) * 64 + tid
; Reads shared gate_w[i] across all B tokens in 1 single dispatch
; (replaces 8x sequential per-token k_residual_gate_muse launches: -868/step).
;
; Kernarg (32B):
; +0x00: u64 x_io (f32[B, N], updated in-place)
; +0x08: u64 y_in (f32[B, N], residual branch input)
; +0x10: u64 gate_w_bf16 (bf16[N], learned residual gate weights)
; +0x18: u32 N (multiple of 64, e.g. 8192)
; +0x1C: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; Launch: block_x = 64, grid_x = B * (N / 64) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x, s[6:7]=y, s[8:9]=gate_w, s10=N, s11=inv_temp
    R4_S_WAIT_KMCNT      0

    ; wgs_per_tok = N / 64
    R4_S_LSHR_B32        12, 10, R_IMM(6)           ; s12 = wgs_per_tok
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n_ok
    R4_S_ENDPGM
.n_ok:

    ; Decompose tgid -> (b = s13, wg_i = s14)
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = b
    R4_S_MOV_B32         14, 2                      ; s14 = wg_i = tgid
.div_lp:
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      14, 14, 12
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Advance x_io and y_in to token b: += b * N * 4
    R4_S_MUL_I32         15, 13, 10                 ; s15 = b * N
    R4_S_LSHL_B32        15, 15, R_IMM(2)           ; s15 = b * N * 4
    R4_S_ADD_CO_U32      4, 4, 15
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; i = wg_i * 64 + tid; v2 = i * 4 (F32), v3 = i * 2 (BF16)
    R4_S_LSHL_B32        16, 14, R_IMM(6)           ; s16 = wg_i * 64
    R4_V_ADD_NC_U32_E32  1, 16, 0                   ; v1 = i
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = i * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 1             ; v3 = i * 2

    ; Load x[b, i], y[b, i], gate_w_bf16[i]
    R4_GLOBAL_LOAD_B32   4, 2, 4, 0                 ; v4 = x[b, i]
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; v5 = y[b, i]
    R4_GLOBAL_LOAD_U16   6, 3, 8, 0                 ; v6 = gate_w_bf16[i]
    R4_S_MOV_B32_LIT     17, 0xBFB8AA3B             ; s17 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     18, 0x3A83126F             ; s18 = 0.001f (alpha_sq clamp min)
    R4_S_WAIT_LOADCNT    0

    ; Convert BF16 gate weight to F32 and compute beta = sigmoid(w * inv_temp)
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6            ; v6 = bf16_to_f32(gate_w[i])
    R4_V_MUL_F32_E32     6, 11, 6                   ; v6 = w = gate_w * inv_temp
    R4_V_MUL_F32_E32     6, 17, 6                   ; v6 = -w * log2(e)
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; v6 = exp(-w)
    R4_V_ADD_F32_E32     6, R_F1, 6                 ; v6 = 1.0 + exp(-w)
    R4_V_RCP_F32_E32     6, R_VSRC(6)               ; v6 = beta = sigmoid(w)

    ; alpha_sq = max(1.0f - beta * beta, 0.001f); alpha = alpha_sq * rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     7, R_VSRC(6), 6            ; v7 = beta * beta
    R4_V_SUB_F32_E32     7, R_F1, 7                 ; v7 = 1.0f - beta * beta
    R4_V_MAX_NUM_F32_E32 7, 18, 7                   ; v7 = alpha_sq = max(1.0f - beta^2, 0.001f)
    R4_V_RSQ_F32_E32     8, R_VSRC(7)               ; v8 = rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8            ; v7 = alpha = alpha_sq * rsqrt(alpha_sq)

    ; x[b, i] = alpha * x[b, i] + beta * y[b, i]
    R4_V_MUL_F32_E32     4, R_VSRC(7), 4            ; v4 = alpha * x[b, i]
    R4_V_FMAC_F32_E32    4, R_VSRC(6), 5            ; v4 = alpha * x[b, i] + beta * y[b, i]
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
