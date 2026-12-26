; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_fill_u32.asm - Fill u32 buffer with constant value (N mult of 256)
;
; Kernarg (16B):
;   +0x00: u64 dst
;   +0x08: u32 N
;   +0x0C: u32 val
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 16, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=dst, s6=N, s7=val
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        8, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 8, 1

    R4_V_MOV_B32_E32     2, 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 2, 4, 4
    R4_GLOBAL_STORE_B32  1, 2, 4, 8
    R4_GLOBAL_STORE_B32  1, 2, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
