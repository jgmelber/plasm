; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_attn_gate_muse.asm - gfx1250-strict Attention Output Gate
;
; Computes Muse Spark gated attention output with per-head weightless RMSNorm:
; norm_attn[h, j] = attn_out[h, j] * rsqrt(mean_j(attn_out[h, j]^2) + 1e-5)
; out[i] = norm_attn[i] * sigmoid(gate[i])
; where head_dim = 64 (1 WG of block_x=64 = 2 Wave32s per head, 8B LDS) and:
; sigmoid(g) = rcp(1.0 + exp2(-g * log2(e)))
;
; Default TP8 dim = 1024 per GPU (TP4 dim = 2048). Supports arbitrary N
; (multiple of 64) and safe in-place operation (out_ptr == attn_out_ptr).
;
; Kernarg (32B):
; +0x00: u64 out_ptr (f32[N])
; +0x08: u64 attn_out_ptr (f32[N])
; +0x10: u64 gate_ptr (f32[N])
; +0x18: u32 N (multiple of 64, e.g. 1024 in TP8, 2048 in TP4)
; +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = N, lds_bytes = 8
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 8, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (head index)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=attn_out, s[8:9]=gate, s10=N, s11=_pad
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 64 < N
    R4_S_LSHL_B32        12, 2, R_IMM(6)            ; s12 = tgid * 64
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; byte_off = (tgid * 64 + tid) * 4
    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; s13 = tgid * 256
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_ADD_NC_U32_E32  1, 13, 1                   ; v1 = byte_off

    ; Load attn_out[i] and gate[i]
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = attn_out[i]
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = gate[i]
    R4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; s14 = -log2(e) = -1.44269504f
    R4_S_WAIT_LOADCNT    0

    ; Per-head weightless RMSNorm (head_dim=64 = 2 Wave32s, eps=1e-5=0x3727C5AC)
    R4_V_MUL_F32_E32     5, R_VSRC(2), 2            ; v5 = attn_out[i]^2
    R4_WAVE32_SUM_F32    5, 6                       ; lane 0 of each wave has wave partial sum
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0             ; v6 = wave_id (0 or 1)
    R4_V_AND_B32_E32     7, R_IMM(31), 0            ; v7 = lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 6             ; v8 = wave_id * 4
    R4_DS_STORE_B32      8, 5, 0                    ; LDS[wave_id * 4] = wave partial sum
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 15
    R4_S_BARRIER

    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_DS_LOAD_B32       5, 8, 0                    ; v5 = wave 0 sum
    R4_DS_LOAD_B32       6, 8, 4                    ; v6 = wave 1 sum
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6            ; v5 = total sum_sq over 64 elements
    R4_V_MUL_F32_LIT     5, 0x3C800000, 5           ; v5 = sum_sq * (1/64.0f = 0.015625f)
    R4_V_ADD_F32_LIT     5, 0x3727C5AC, 5           ; v5 = mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     5, R_VSRC(5)               ; v5 = inv_rms
    R4_V_MUL_F32_E32     2, R_VSRC(2), 5            ; v2 = attn_out * inv_rms

    ; out = (attn_out * inv_rms) * sigmoid(gate)
    R4_V_MUL_F32_E32     4, 14, 3                   ; v4 = -gate * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; v4 = exp(-gate)
    R4_V_ADD_F32_E32     4, R_F1, 4                 ; v4 = 1.0 + exp(-gate)
    R4_V_RCP_F32_E32     4, R_VSRC(4)               ; v4 = sigmoid(gate)
    R4_V_MUL_F32_E32     4, R_VSRC(2), 4            ; v4 = (attn_out * inv_rms) * sigmoid(gate)

    R4_GLOBAL_STORE_B32  1, 4, 4, 0                 ; out[i] = v4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
