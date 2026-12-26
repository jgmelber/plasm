; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_add_shexp.asm - RDNA4 (gfx1201) moe_out += sigmoid(gate[0]) * shexp
; Kernarg (24B): { u64 moe_out, u64 shexp_out, u64 gate_scalar_ptr }
; Launch: block_x = 256, grid_x = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=moe_out, s[6:7]=shexp_out
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=gate_ptr
    R4_S_WAIT_KMCNT      0

    ; Support B=1 (grid=2048) and B=4 (grid=8192): tok = tgid >> 3, wg = tgid & 7
    R4_S_LSHR_B32        11, 2, R_IMM(3)            ; s11 = tok (0..3)
    R4_S_AND_B32         2, 2, R_IMM(7)             ; s2  = wg  (0..7)
    R4_S_LSHL_B32        12, 11, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        12, 11, R_IMM(4)           ; tok * 16
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LOAD_B32        10, 8, 0                   ; s10 = gate[0]
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_E32     3, 10
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; v3 = sigmoid(gate[0])

    R4_S_LSHL_B32        11, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 11, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   4, 1, 4, 0                 ; moe_out[i]
    R4_GLOBAL_LOAD_B32   5, 1, 6, 0                 ; shexp_out[i]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 3
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_ENDPGM
