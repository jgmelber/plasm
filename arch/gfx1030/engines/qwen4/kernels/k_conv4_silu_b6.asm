; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_conv4_silu_b6.asm - RDNA4 (gfx1201) 4/5/6-Token Batched Conv4+SiLU
;
; Kernarg (96B):
;   +0x00: u64 out_base   (stride 0x8000 = 32768B per token)
;   +0x08: u64 qkv_base   (stride 0xC000 = 49152B per token)
;   +0x10: u64 state_in   (float[3, 8192], stride 0x8000)
;   +0x18: u64 w_f32      (float[8192, 4])
;   +0x20: u64 st_out[0]
;   +0x28: u64 st_out[1]
;   +0x30: u64 st_out[2]
;   +0x38: u64 st_out[3]
;   +0x40: u64 st_out[4]
;   +0x48: u64 st_out[5]
;   +0x50: u32 n_tok      (4, 5, or 6)
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

%macro CONV4_SILU_STEP 6            ; a, b, c, d, out_off, st_sbase
    R4_GLOBAL_STORE_B32  2, %2, %6, 0
    R4_GLOBAL_STORE_B32  2, %3, %6, 0x8000
    R4_GLOBAL_STORE_B32  2, %4, %6, 0x10000
    R4_V_MUL_F32_E32     18, R_VSRC(4), %1
    R4_V_FMAC_F32_E32    18, R_VSRC(5), %2
    R4_V_FMAC_F32_E32    18, R_VSRC(6), %3
    R4_V_FMAC_F32_E32    18, R_VSRC(7), %4
    R4_V_MUL_F32_LIT     19, 0xBFB8AA3B, 18
    R4_V_EXP_F32_E32     19, R_VSRC(19)
    R4_V_ADD_F32_E32     19, R_F1, 19
    R4_V_RCP_F32_E32     19, R_VSRC(19)
    R4_V_MUL_F32_E32     18, R_VSRC(18), 19
    R4_GLOBAL_STORE_B32  2, 18, 4, (%5)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=st_in, s[10:11]=w
    R4_S_LOAD_B256       16, 0, 32                  ; s[16:17]=st0..s[22:23]=st3
    R4_S_LOAD_B128       24, 0, 64                  ; s[24:25]=st4, s[26:27]=st5
    R4_S_LOAD_B32        28, 0, 80                  ; s28 = n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = ch * 16

    ; Load w[0..3], state_in[0..2], and qkv[0..5]
    R4_GLOBAL_LOAD_B128  4, 3, 10, 0                ; v[4:7] = w[0..3]
    R4_GLOBAL_LOAD_B32   8, 2, 8, 0                 ; v8  = s0
    R4_GLOBAL_LOAD_B32   9, 2, 8, 0x8000            ; v9  = s1
    R4_GLOBAL_LOAD_B32   10, 2, 8, 0x10000          ; v10 = s2
    R4_GLOBAL_LOAD_B32   11, 2, 6, 0                ; v11 = q0
    R4_GLOBAL_LOAD_B32   12, 2, 6, 0xC000           ; v12 = q1
    R4_GLOBAL_LOAD_B32   13, 2, 6, 0x18000          ; v13 = q2
    R4_GLOBAL_LOAD_B32   14, 2, 6, 0x24000          ; v14 = q3
    R4_S_CMP_GE_U32      28, R_IMM(5)
    R4_S_CBRANCH_SCC0    .no_ld45
    R4_GLOBAL_LOAD_B32   15, 2, 6, 0x30000          ; v15 = q4
    R4_S_CMP_GE_U32      28, R_IMM(6)
    R4_S_CBRANCH_SCC0    .no_ld45
    R4_GLOBAL_LOAD_B32   16, 2, 6, 0x3C000          ; v16 = q5
.no_ld45:
    R4_S_WAIT_LOADCNT    0

    CONV4_SILU_STEP      8,  9,  10, 11, 0x00000, 16
    CONV4_SILU_STEP      9,  10, 11, 12, 0x08000, 18
    CONV4_SILU_STEP      10, 11, 12, 13, 0x10000, 20
    CONV4_SILU_STEP      11, 12, 13, 14, 0x18000, 22
    R4_S_CMP_GE_U32      28, R_IMM(5)
    R4_S_CBRANCH_SCC0    .done
    CONV4_SILU_STEP      12, 13, 14, 15, 0x20000, 24
    R4_S_CMP_GE_U32      28, R_IMM(6)
    R4_S_CBRANCH_SCC0    .done
    CONV4_SILU_STEP      13, 14, 15, 16, 0x28000, 26
.done:
    R4_S_ENDPGM
