; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_swigluoai.asm - gfx1250 Clamped SwiGLU-OAI Activation
;
; Exact MiniMax M3.1 Flash swigluoai (alpha = 1.702, limit = 7.0):
;   g = min(gate[i], 7.0f)
;   u = clamp(up[i], -7.0f, 7.0f)
;   out[i] = g * sigmoid(1.702f * g) * (u + 1.0f)
;
; Kernarg (32B):
;   +0x00: u64 out_ptr  (f32[N])
;   +0x08: u64 gate_ptr (f32[N])
;   +0x10: u64 up_ptr   (f32[N])
;   +0x18: u32 N (384, 1536, or 3072 — multiple of 64)
;   +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = N, lds_bytes = 0 (1 thread per element)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_WAIT_KMCNT      0

    ; idx = tgid * 64 + tid
    R4_S_LSHL_B32        12, 2, R_IMM(6)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = idx

    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = idx * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; v3 = gate
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0                 ; v4 = up
    R4_S_MOV_B32_LIT     14, 0x40E00000             ; +7.0f
    R4_S_MOV_B32_LIT     15, 0xC0E00000             ; -7.0f
    ; -alpha * log2(e) = -1.702 * 1.4426950408889634 = -2.45546696f = 0xC01D265F
    R4_S_MOV_B32_LIT     16, 0xC01D265F
    R4_S_WAIT_LOADCNT    0

    ; g = min(gate, 7.0f)
    R4_V_MIN_NUM_F32_E32 3, 14, 3

    ; u = clamp(up, -7.0f, 7.0f) + 1.0f
    R4_V_MIN_NUM_F32_E32 4, 14, 4
    R4_V_MAX_NUM_F32_E32 4, 15, 4
    R4_V_ADD_F32_E32     4, R_F1, 4

    ; sig = 1.0f / (1.0f + exp2(g * (-1.702 * log2(e))))
    R4_V_MUL_F32_E32     5, 16, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)

    ; out = g * sig * (u + 1.0f)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    R4_GLOBAL_STORE_B32  2, 3, 4, 0
.done:
    R4_S_ENDPGM
