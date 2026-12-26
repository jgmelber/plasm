; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_ple_conv_add_b8.asm - RDNA4 (gfx1201) 8-Token PLE Conv+Add
;
; Replaces 8x k_copy_f32 + 8x k_ple_conv_add (16 serialized dispatches + 16 barriers)
; with ONE single dispatch! Holds all 9 history slots + 8 normed inputs in VGPRs v8..v24
; and writes all 8 hidden outputs + all 8 checkpoint states st_out[0..7] in one pass!
;
; Kernarg (112B):
;   +0x00: u64 hidden_base  (ACT_RES_HC, stride 0x8000 per token)
;   +0x08: u64 gated_base   (ACT_PLE_GATED, stride 0x8000 per token)
;   +0x10: u64 normed_base  (ACT_PLE_NORMED, stride 0x8000 per token)
;   +0x18: u64 hist_in      (g_ple_cur, float[9, 8192], stride 0x8000)
;   +0x20: u64 w_f16        (g_ple_conv, f16[8192, 4])
;   +0x28: u64 pad
;   +0x30..+0x6F: u64 st_out[0..7] (each float[9, 8192], stride 0x8000)
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256), lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 112, 0, 32, 0, 0x80
times (256 - 64) db 0

; Process token _t (0..7) with checkpoint pointer in SGPR pair _st_sbase:
;   Sliding window [h0..h8, n0..n7] lives in VGPRs v8..v24!
%macro PLE_CONV_STEP 2              ; tok_idx (0..7), st_sbase
    %assign _t  (%1)
    %assign _off (_t * 0x8000)
    %assign _sb (%2)

    ; Load hidden[t] and gated[t] while computing conv + silu
    R4_GLOBAL_LOAD_B32   25, 2, 4, _off             ; hidden[t, ch]
    R4_GLOBAL_LOAD_B32   26, 2, 6, _off             ; gated[t, ch]

    ; y = w0*hist[t+0] + w1*hist[t+3] + w2*hist[t+6] + w3*normed[t]
    R4_V_MUL_F32_E32     27, R_VSRC(4), (8 + _t)
    R4_V_FMAC_F32_E32    27, R_VSRC(5), (11 + _t)
    R4_V_FMAC_F32_E32    27, R_VSRC(6), (14 + _t)
    R4_V_FMAC_F32_E32    27, R_VSRC(7), (17 + _t)

    ; silu(y)
    R4_V_MUL_F32_LIT     28, 0xBFB8AA3B, 27
    R4_V_EXP_F32_E32     28, R_VSRC(28)
    R4_V_ADD_F32_E32     28, R_F1, 28
    R4_V_RCP_F32_E32     28, R_VSRC(28)
    R4_V_MUL_F32_E32     27, R_VSRC(27), 28

    ; Write 9-slot checkpoint st_out[t][0..8] = window[t+1 .. t+9]
    R4_GLOBAL_STORE_B32  2, (9  + _t), _sb, 0x00000
    R4_GLOBAL_STORE_B32  2, (10 + _t), _sb, 0x08000
    R4_GLOBAL_STORE_B32  2, (11 + _t), _sb, 0x10000
    R4_GLOBAL_STORE_B32  2, (12 + _t), _sb, 0x18000
    R4_GLOBAL_STORE_B32  2, (13 + _t), _sb, 0x20000
    R4_GLOBAL_STORE_B32  2, (14 + _t), _sb, 0x28000
    R4_GLOBAL_STORE_B32  2, (15 + _t), _sb, 0x30000
    R4_GLOBAL_STORE_B32  2, (16 + _t), _sb, 0x38000
    R4_GLOBAL_STORE_B32  2, (17 + _t), _sb, 0x40000

    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     25, R_VSRC(25), 26
    R4_V_ADD_F32_E32     25, R_VSRC(25), 27
    R4_GLOBAL_STORE_B32  2, 25, 4, _off
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=hidden, s[6:7]=gated, s[8:9]=normed, s[10:11]=hist_in
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=w_f16
    R4_S_LOAD_B256       16, 0, 48                  ; s[16:23]=st_out[0..3]
    R4_S_LOAD_B256       24, 0, 80                  ; s[24:31]=st_out[4..7]
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 2, R_IMM(8)            ; tgid * 256
    R4_V_ADD_NC_U32_E32  1, 14, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4 (f32 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 1             ; v3 = ch * 8 (4 * f16 offset)

    ; Load 4 F16 conv weights + 9 initial history slots + 8 normed inputs in parallel!
    R4_GLOBAL_LOAD_U16   4,  3, 12, 0
    R4_GLOBAL_LOAD_U16   5,  3, 12, 2
    R4_GLOBAL_LOAD_U16   6,  3, 12, 4
    R4_GLOBAL_LOAD_U16   7,  3, 12, 6

    R4_GLOBAL_LOAD_B32   8,  2, 10, 0x00000         ; h0
    R4_GLOBAL_LOAD_B32   9,  2, 10, 0x08000         ; h1
    R4_GLOBAL_LOAD_B32   10, 2, 10, 0x10000         ; h2
    R4_GLOBAL_LOAD_B32   11, 2, 10, 0x18000         ; h3
    R4_GLOBAL_LOAD_B32   12, 2, 10, 0x20000         ; h4
    R4_GLOBAL_LOAD_B32   13, 2, 10, 0x28000         ; h5
    R4_GLOBAL_LOAD_B32   14, 2, 10, 0x30000         ; h6
    R4_GLOBAL_LOAD_B32   15, 2, 10, 0x38000         ; h7
    R4_GLOBAL_LOAD_B32   16, 2, 10, 0x40000         ; h8

    R4_GLOBAL_LOAD_B32   17, 2, 8,  0x00000         ; n0
    R4_GLOBAL_LOAD_B32   18, 2, 8,  0x08000         ; n1
    R4_GLOBAL_LOAD_B32   19, 2, 8,  0x10000         ; n2
    R4_GLOBAL_LOAD_B32   20, 2, 8,  0x18000         ; n3
    R4_GLOBAL_LOAD_B32   21, 2, 8,  0x20000         ; n4
    R4_GLOBAL_LOAD_B32   22, 2, 8,  0x28000         ; n5
    R4_GLOBAL_LOAD_B32   23, 2, 8,  0x30000         ; n6
    R4_GLOBAL_LOAD_B32   24, 2, 8,  0x38000         ; n7
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_CVT_F32_F16_E32 5, R_VSRC(5)
    R4_V_CVT_F32_F16_E32 6, R_VSRC(6)
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)

    PLE_CONV_STEP        0, 16
    PLE_CONV_STEP        1, 18
    PLE_CONV_STEP        2, 20
    PLE_CONV_STEP        3, 22
    PLE_CONV_STEP        4, 24
    PLE_CONV_STEP        5, 26
    PLE_CONV_STEP        6, 28
    PLE_CONV_STEP        7, 30
    R4_S_ENDPGM
