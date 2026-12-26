; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_gemv_bf16_k3.asm - gfx1250-strict BF16 GEMV
;
; Computes y[m] = dot(bf16_to_f32(W[m, :]), x[:]) for m = 0..M-1.
; Used for: routed_expert_down_proj, routed_expert_up_proj, shared_experts,
;           lm_head, router, and RadixArk DSpark (fc, qkv, o_proj, mlp, markov_w2).
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x.
; Processes 128 K-elements/iter (4 BF16s = b64 + 4 F32s = b128 per lane).
;
; Kernarg (32B):
;   +0x00: u64 y_out (f32[M])
;   +0x08: u64 W_bf16 (bf16[M, K])
;   +0x10: u64 x_f32  (f32[K])
;   +0x18: u32 M
;   +0x1C: u32 K (multiple of 128)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 18, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance W by m * K * 2
    R4_S_LSHL_B32        12, 11, R_IMM(1)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        14, 11, R_IMM(7)           ; n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 256                    ; W stride = 128 * 2 = 256 B
    R4_S_MOV_B32_LIT     17, 512                    ; x stride = 128 * 4 = 512 B
    R4_S_MOV_B32_LIT     18, 0xFFFF0000             ; BF16 hi mask

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; acc
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; lane * 8 (b64)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; lane * 16 (b128)

.k_lp:
    R4_GLOBAL_LOAD_B64   4, 2, 6, 0                 ; v[4:5] = 4 x BF16
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0                 ; v[8:11] = 4 x F32
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 4
    R4_V_AND_B32_E32     13, 18, 4
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 5
    R4_V_AND_B32_E32     15, 18, 5

    R4_V_FMAC_F32_E32    1, R_VSRC(12), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(13), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(14), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(15), 11

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    1, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        15, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2, 15
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
