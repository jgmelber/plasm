; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_swiglu_muse.asm - gfx1250-strict Vectorized SwiGLU
;
; Computes Muse Spark MoE expert activation:
; out[i] = silu(gate[i]) * up[i]
; where:
; silu(x) = x / (1.0 + exp(-x)) = x * rcp(1.0 + exp2(-x * log2(e)))
;
; Uses R4_V_EXP_F32_E32 (base-2 exp with -log2(e) = 0xBFB8AA3B) + R4_V_RCP_F32_E32.
; Supports arbitrary N (multiple of 64, e.g. 4096 or B*4096), 64 threads/WG.
;
; Kernarg (32B):
; +0x00: u64 out_ptr (f32[N])
; +0x08: u64 gate_ptr (f32[N])
; +0x10: u64 up_ptr (f32[N])
; +0x18: u32 N (multiple of 64, e.g. 4096 or B*4096)
; +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N, s11=_pad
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

    ; Load gate[i] and up[i]
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = gate[i]
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = up[i]
    R4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; s14 = -log2(e) = -1.44269504f
    R4_S_WAIT_LOADCNT    0

    ; silu(gate) = gate * rcp(1.0 + exp2(-gate * log2(e)))
    R4_V_MUL_F32_E32     4, 14, 2                   ; v4 = -gate * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; v4 = exp(-gate)
    R4_V_ADD_F32_E32     4, R_F1, 4                 ; v4 = 1.0 + exp(-gate)
    R4_V_RCP_F32_E32     4, R_VSRC(4)               ; v4 = sigmoid(gate)
    R4_V_MUL_F32_E32     4, R_VSRC(2), 4            ; v4 = silu(gate)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 3            ; v4 = silu(gate) * up

    R4_GLOBAL_STORE_B32  1, 4, 4, 0                 ; out[i] = v4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
