; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_swiglu.asm - RDNA4 (gfx1201) SwiGLU Activation
;
; Computes: out[i] = silu(gate[i]) * up[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
; Kernarg (32 bytes):
;   +0x00 : u64 out   (float[N])
;   +0x08 : u64 gate  (float[N])
;   +0x10 : u64 up    (float[N])
;   +0x18 : u32 N
; Launch: block_x = 256, grid_x = ceil(N/256) * 256, lds_bytes = 0
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, ttmp9 = tgid_x, v0 = tid_x (0..255)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_WAIT_KMCNT      0

    ; gid = tgid_x * 256 + tid_x
    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = gid

    ; Predicate gid < N
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = gid * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; v3 = gate[gid]
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0                 ; v4 = up[gid]
    R4_S_WAIT_LOADCNT    0

    ; exp(-g) = exp2(g * (-log2(e))), where -log2(e) = 0xBFB8AA3B
    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5                 ; 1 + exp(-g)
    R4_V_RCP_F32_E32     5, R_VSRC(5)               ; sigmoid(g)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5            ; silu(g)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; silu(g) * up
    R4_GLOBAL_STORE_B32  2, 3, 4, 0

.done:
    R4_S_ENDPGM
