; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_conv1d_silu.asm - gfx1250-strict Causal Conv1d + SiLU
;
; For each channel c in 0..dim-1 (dim = 8192):
;   1. Shift rolling state: s0=st[c,1], s1=st[c,2], s2=st[c,3], s3=x[c]
;   2. Write back st[c, 0..3] = {s0, s1, s2, s3}
;   3. Dot with BF16 weight w[c, 0..3]:
;      y = s0*w0 + s1*w1 + s2*w2 + s3*w3
;   4. Apply SiLU: x[c] = y * sigmoid(y) (in-place!)
;
; Kernarg (32B):
;   +0x00: u64 x_inout   (f32[dim], in-place)
;   +0x08: u64 conv_st   (f32[dim, 4], rolling window)
;   +0x10: u64 w_bf16    (bf16[dim, 4])
;   +0x18: u32 dim       (8192)
;   +0x1C: u32 _pad
; Launch: block_x = 256, grid_x = dim (8192), lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x, s[6:7]=st, s[8:9]=w, s10=dim
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = c
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = c * 4  (x offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = c * 16 (st offset)
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 1             ; v4 = c * 8  (w offset, 4 BF16)

    R4_GLOBAL_LOAD_B32   5,  2, 4, 0                ; v5 = x[c]
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0                ; v[8:11] = old st[0..3]
    R4_GLOBAL_LOAD_B64   12, 4, 8, 0                ; v[12:13] = 4 BF16 weights
    R4_S_MOV_B32_LIT     14, 0xFFFF0000
    R4_S_MOV_B32_LIT     15, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    ; Shift state: new = {v9, v10, v11, v5} -> v[8:11]
    R4_V_MOV_B32_E32     8,  R_VSRC(9)
    R4_V_MOV_B32_E32     9,  R_VSRC(10)
    R4_V_MOV_B32_E32     10, R_VSRC(11)
    R4_V_MOV_B32_E32     11, R_VSRC(5)
    R4_GLOBAL_STORE_B32  3, 8,  6, 0
    R4_GLOBAL_STORE_B32  3, 9,  6, 4
    R4_GLOBAL_STORE_B32  3, 10, 6, 8
    R4_GLOBAL_STORE_B32  3, 11, 6, 12

    ; Unpack 4 BF16 weights -> v[14:17]
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12
    R4_V_AND_B32_E32     15, 14, 12                 ; wait: s14 is 0xFFFF0000!
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13
    R4_V_AND_B32_E32     17, 14, 13

    ; Dot product -> v6
    R4_V_MUL_F32_E32     6, R_VSRC(8),  14
    R4_V_FMAC_F32_E32    6, R_VSRC(9),  15
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 16
    R4_V_FMAC_F32_E32    6, R_VSRC(11), 17

    ; SiLU(v6) = v6 / (1 + exp(-v6))
    R4_V_MUL_F32_E32     7, 15, 6
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7

    R4_GLOBAL_STORE_B32  2, 6, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
