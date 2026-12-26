; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_conv4_silu.asm - RDNA4 (gfx1201) GDN Causal Conv1d (k=4) + SiLU
; Kernarg (32B): { u64 out, u64 qkv, u64 state, u64 w_f32 }
;   qkv   : float[8192]
;   state : float[3, 8192] (stride 0x8000 bytes)
;   w_f32 : float[8192, 4] (4 contiguous floats per channel)
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=state, s[10:11]=w
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = ch * 16 (4 * f32)

    R4_GLOBAL_LOAD_B32   4, 3, 10, 0                ; w[0]
    R4_GLOBAL_LOAD_B32   5, 3, 10, 4                ; w[1]
    R4_GLOBAL_LOAD_B32   6, 3, 10, 8                ; w[2]
    R4_GLOBAL_LOAD_B32   7, 3, 10, 12               ; w[3]
    R4_GLOBAL_LOAD_B32   8, 2, 8, 0                 ; state[0]
    R4_GLOBAL_LOAD_B32   9, 2, 8, 0x8000            ; state[1]
    R4_GLOBAL_LOAD_B32   10, 2, 8, 0x10000          ; state[2]
    R4_GLOBAL_LOAD_B32   11, 2, 6, 0                ; qkv[ch]
    R4_S_WAIT_LOADCNT    0

    ; Shift conv state: state[0]=state[1], state[1]=state[2], state[2]=qkv
    R4_GLOBAL_STORE_B32  2, 9, 8, 0
    R4_GLOBAL_STORE_B32  2, 10, 8, 0x8000
    R4_GLOBAL_STORE_B32  2, 11, 8, 0x10000

    ; y = w0*s0 + w1*s1 + w2*s2 + w3*qkv
    R4_V_MUL_F32_E32     12, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    12, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    12, R_VSRC(7), 11

    ; silu(y)
    R4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    R4_V_EXP_F32_E32     13, R_VSRC(13)
    R4_V_ADD_F32_E32     13, R_F1, 13
    R4_V_RCP_F32_E32     13, R_VSRC(13)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 13
    R4_GLOBAL_STORE_B32  2, 12, 4, 0
    R4_S_ENDPGM
