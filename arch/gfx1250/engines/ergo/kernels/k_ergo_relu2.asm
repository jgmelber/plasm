; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_relu2.asm - Ergo Non-Gated Squared ReLU Activation
;
; Computes y[i] = max(0.0f, x[i])^2 (supports in-place out == in).
; 1 WG = 64 threads, 4 F32/thread (B128) = 256 F32/WG.
;
; Kernarg (24B):
;   +0x00: u64 out_f32  (f32[N])
;   +0x08: u64 in_f32   (f32[N])
;   +0x10: u32 N        (multiple of 256: 2048, 4096, 8192)
;   +0x14: u32 _pad
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out, s[6:7]=in
    R4_S_LOAD_B32        8, 0, 16                   ; s8=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        10, 2, R_IMM(10)           ; tgid * 1024B
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16B
    R4_V_ADD_NC_U32_E32  1, 10, 1

    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MAX_NUM_F32_E32 4, R_IMM(0), 4             ; max(0.0f, x) (0x00000000 == +0.0f)
    R4_V_MAX_NUM_F32_E32 5, R_IMM(0), 5
    R4_V_MAX_NUM_F32_E32 6, R_IMM(0), 6
    R4_V_MAX_NUM_F32_E32 7, R_IMM(0), 7

    R4_V_MUL_F32_E32     4, R_VSRC(4), 4            ; x^2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 5
    R4_V_MUL_F32_E32     6, R_VSRC(6), 6
    R4_V_MUL_F32_E32     7, R_VSRC(7), 7

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
