; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_swiglu_clamp.asm - gfx1250-strict Clamped SwiGLU
;
; Exact Glm5NextTextMLP clamped SwiGLU (swiglu_limit = 10.0f):
;   g = min(gate[i], 10.0f)
;   u = clamp(up[i], -10.0f, 10.0f)
;   out[i] = silu(g) * u
;
; Kernarg (32B):
;   +0x00: u64 out_f32
;   +0x08: u64 gate_f32
;   +0x10: u64 up_f32
;   +0x18: u32 N (multiple of 256, e.g. 12288)
;   +0x1C: u32 _pad
; Launch: block_x = 256, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1

    R4_GLOBAL_LOAD_B32   4, 2, 6, 0                 ; gate
    R4_GLOBAL_LOAD_B32   5, 2, 8, 0                 ; up
    R4_S_MOV_B32_LIT     14, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     15, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    R4_V_MIN_NUM_F32_E32 4, 14, 4                   ; gate = min(gate, 10.0f)
    R4_V_MAX_NUM_F32_E32 5, 15, 5                   ; up = max(up, -10.0f)
    R4_V_MIN_NUM_F32_E32 5, 14, 5                   ; up = min(up, 10.0f)

    R4_V_MUL_F32_E32     6, 16, 4
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6            ; silu(gate)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5            ; silu(gate) * up

    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
