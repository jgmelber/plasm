; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_swiglu.asm - gfx1250-strict Vectorized SwiGLU
;
; Computes out[i] = silu(gate[i]) * up[i] for i = 0..N-1 (N multiple of 64).
;
; Kernarg (32B):
;   +0x00: u64 out_f32
;   +0x08: u64 gate_f32
;   +0x10: u64 up_f32
;   +0x18: u32 N
;   +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(6)            ; base = tgid * 64
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; idx = base + tid
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; byte off
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; gate
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; up
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 2           ; -gate * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
