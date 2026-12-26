; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_situ_mul_k3.asm - gfx1250-strict Kimi K3 SituAndMul Activation
;
; Exact Moonshot SituAndMul:
;   situ_a = beta * tanh(gate / beta) * sigmoid(gate)
;   up_t   = linear_beta * tanh(up / linear_beta)
;   out[i] = situ_a * up_t
; where:
;   tanh(z)    = (1 - exp(-2z)) / (1 + exp(-2z)) = 1 - 2 / (1 + exp(2z))
;              = 2 * sigmoid(2z) - 1  (numerically stable for all z!)
;   sigmoid(z) = 1 / (1 + exp2(-z * log2(e)))
;
; Kernarg (40B):
;   +0x00: u64 out   (f32[N])
;   +0x08: u64 gate  (f32[N])
;   +0x10: u64 up    (f32[N])
;   +0x18: u32 N
;   +0x1C: f32 beta        (4.0f = 0x40800000)
;   +0x20: f32 linear_beta (25.0f = 0x41C80000)
;   +0x24: u32 _pad
; Launch: block_x = 256, grid_x = ceil(N/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N, s11=beta
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = linear_beta
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 2, R_IMM(8)            ; wg_id * 256
    R4_V_ADD_NC_U32_E32  1, 13, 0                   ; v1 = gid
    R4_V_CMP_GT_U32_E32  10, 1                      ; vcc = (N > gid)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = gid * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; v3 = gate
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0                 ; v4 = up
    R4_S_WAIT_LOADCNT    0

    ; sigmoid(gate) = 1 / (1 + exp2(gate * -log2(e)))
    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)               ; v5 = sigmoid(gate)

    ; tanh(gate / beta) = 2 * sigmoid(2 * gate / beta) - 1
    R4_V_MOV_B32_E32     6, 11                      ; v6 = beta
    R4_V_MUL_F32_E32     8, R_VSRC(6), 5            ; beta * sigmoid(gate)
    R4_V_RCP_F32_E32     7, R_VSRC(6)               ; 1/beta
    R4_V_MUL_F32_E32     7, R_VSRC(7), 3            ; gate / beta
    R4_V_MUL_F32_LIT     7, 0xC038AA3B, 7           ; -2*log2(e) * (gate / beta)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; sigmoid(2*gate/beta)
    R4_V_ADD_F32_E32     7, R_VSRC(7), 7            ; 2 * sigmoid
    R4_V_SUBREV_F32_E32  7, R_F1, 7                 ; v7 = 2*sig - 1 = tanh(gate/beta)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 7            ; v8 = situ_a = beta * tanh(g/beta) * sig(g)

    ; up_t = linear_beta * tanh(up / linear_beta)
    R4_V_MOV_B32_E32     9, 12                      ; v9 = linear_beta
    R4_V_RCP_F32_E32     10, R_VSRC(9)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 4          ; up / linear_beta
    R4_V_MUL_F32_LIT     10, 0xC038AA3B, 10         ; -2*log2(e) * (up / linear_beta)
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_ADD_F32_E32     10, R_F1, 10
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_ADD_F32_E32     10, R_VSRC(10), 10
    R4_V_SUBREV_F32_E32  10, R_F1, 10               ; v10 = tanh(up / linear_beta)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 9          ; v10 = linear_beta * tanh(up / linear_beta)

    ; out = situ_a * up_t
    R4_V_MUL_F32_E32     8, R_VSRC(8), 10
    R4_GLOBAL_STORE_B32  2, 8, 4, 0
.done:
    R4_S_ENDPGM
