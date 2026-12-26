; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_residual_gate_muse.asm - Muse Spark Norm-Preserving Residual
;
; Computes exact MuseSpark1xNormPreservingResidualConnection (in-place on x):
; w = bf16_to_f32(gate_w[i]) * inv_temp (inv_temp = 1/0.3 = 3.3333333f)
; beta = sigmoid(w)
; alpha_sq = max(1.0f - beta * beta, 0.001f) (1e-3 = 0x3A83126F)
; alpha = alpha_sq * rsqrt(alpha_sq)
; x[i] = alpha * x[i] + beta * y[i]
;
; Used after Attention AllReduce (post_attention_residual_gate.gate) and after
; Post-FFN RMSNorm (post_feedforward_residual_gate.gate), N = 8192, 64 threads/WG.
;
; Kernarg (32B):
; +0x00: u64 x_io (f32[N], updated in-place)
; +0x08: u64 y_in (f32[N], residual branch input)
; +0x10: u64 gate_w_bf16 (bf16[N], learned residual gate weights)
; +0x18: u32 N (multiple of 64, e.g. 8192)
; +0x1C: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; Launch: block_x = 64, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x, s[6:7]=y, s[8:9]=gate_w, s10=N, s11=inv_temp
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 64 < N
    R4_S_LSHL_B32        12, 2, R_IMM(6)            ; s12 = tgid * 64
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; idx = tgid * 64 + tid; v2 = idx * 4 (F32), v3 = idx * 2 (BF16)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = idx
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = idx * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 1             ; v3 = idx * 2

    ; Load x[i], y[i], gate_w_bf16[i]
    R4_GLOBAL_LOAD_B32   4, 2, 4, 0                 ; v4 = x[i]
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; v5 = y[i]
    R4_GLOBAL_LOAD_U16   6, 3, 8, 0                 ; v6 = gate_w_bf16[i]
    R4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; s14 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     15, 0x3A83126F             ; s15 = 0.001f (alpha_sq clamp min)
    R4_S_WAIT_LOADCNT    0

    ; Convert BF16 gate weight to F32 and compute beta = sigmoid(w * inv_temp)
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6            ; v6 = bf16_to_f32(gate_w[i])
    R4_V_MUL_F32_E32     6, 11, 6                   ; v6 = w = gate_w * inv_temp
    R4_V_MUL_F32_E32     6, 14, 6                   ; v6 = -w * log2(e)
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; v6 = exp(-w)
    R4_V_ADD_F32_E32     6, R_F1, 6                 ; v6 = 1.0 + exp(-w)
    R4_V_RCP_F32_E32     6, R_VSRC(6)               ; v6 = beta = sigmoid(w)

    ; alpha_sq = max(1.0f - beta * beta, 0.001f); alpha = alpha_sq * rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     7, R_VSRC(6), 6            ; v7 = beta * beta
    R4_V_SUB_F32_E32     7, R_F1, 7                 ; v7 = 1.0f - beta * beta
    R4_V_MAX_NUM_F32_E32 7, 15, 7                   ; v7 = alpha_sq = max(1.0f - beta^2, 0.001f)
    R4_V_RSQ_F32_E32     8, R_VSRC(7)               ; v8 = rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8            ; v7 = alpha = alpha_sq * rsqrt(alpha_sq)

    ; x[i] = alpha * x[i] + beta * y[i]
    R4_V_MUL_F32_E32     4, R_VSRC(7), 4            ; v4 = alpha * x[i]
    R4_V_FMAC_F32_E32    4, R_VSRC(6), 5            ; v4 = alpha * x[i] + beta * y[i]
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
