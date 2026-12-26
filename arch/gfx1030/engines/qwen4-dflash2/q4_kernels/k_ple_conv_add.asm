; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_ple_conv_add.asm - RDNA4 (gfx1201) PLE Dilated Conv1d + Add
; Dilated causal depthwise conv1d (k=4, dil=3, hist=9, F16 weights):
;   y = w[0]*hist[0,c] + w[1]*hist[3,c] + w[2]*hist[6,c] + w[3]*normed[c]
;   shift hist[0..7] = hist[1..8], hist[8] = normed[c]
;   hidden[c] += gated[c] + silu(y)
; Kernarg (40B): { u64 hidden, u64 gated, u64 normed, u64 hist, u64 w_f16 }
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=hidden, s[6:7]=gated, s[8:9]=normed, s[10:11]=hist
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=w_f16
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 2, R_IMM(8)            ; tgid * 256
    R4_V_ADD_NC_U32_E32  1, 14, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4 (f32 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 1             ; v3 = ch * 8 (4 * f16 offset)

    ; Load 4 F16 conv weights for channel ch
    R4_GLOBAL_LOAD_U16   4, 3, 12, 0                ; w[0]
    R4_GLOBAL_LOAD_U16   5, 3, 12, 2                ; w[1]
    R4_GLOBAL_LOAD_U16   6, 3, 12, 4                ; w[2]
    R4_GLOBAL_LOAD_U16   7, 3, 12, 6                ; w[3]

    ; Load hist[0], hist[3], hist[6], normed[ch] (stride = 8192*4 = 32768 = 0x8000)
    R4_GLOBAL_LOAD_B32   8, 2, 10, 0                ; hist[0]
    R4_GLOBAL_LOAD_B32   9, 2, 10, 0x18000          ; hist[3]
    R4_GLOBAL_LOAD_B32   10, 2, 10, 0x30000         ; hist[6]
    R4_GLOBAL_LOAD_B32   11, 2, 8, 0                ; normed[ch]
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_CVT_F32_F16_E32 5, R_VSRC(5)
    R4_V_CVT_F32_F16_E32 6, R_VSRC(6)
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)

    R4_V_MUL_F32_E32     12, R_VSRC(4), 8           ; w[0]*hist[0]
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 9           ; + w[1]*hist[3]
    R4_V_FMAC_F32_E32    12, R_VSRC(6), 10          ; + w[2]*hist[6]
    R4_V_FMAC_F32_E32    12, R_VSRC(7), 11          ; + w[3]*normed

    ; silu(v12)
    R4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    R4_V_EXP_F32_E32     13, R_VSRC(13)
    R4_V_ADD_F32_E32     13, R_F1, 13
    R4_V_RCP_F32_E32     13, R_VSRC(13)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 13         ; v12 = silu(conv_out)

    ; hidden[ch] += gated[ch] + silu(conv_out)
    R4_GLOBAL_LOAD_B32   4, 2, 4, 0                 ; hidden[ch]
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; gated[ch]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_GLOBAL_STORE_B32  2, 4, 4, 0

    ; Shift history: hist[0..7] = hist[1..8], hist[8] = normed (v11)
%assign _h 0
%rep 8
    %assign _src_off ((_h + 1) * 0x8000)
    %assign _dst_off (_h * 0x8000)
    R4_GLOBAL_LOAD_B32   14, 2, 10, _src_off
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 14, 10, _dst_off
%assign _h (_h + 1)
%endrep
    R4_GLOBAL_STORE_B32  2, 11, 10, (8 * 0x8000)
    R4_S_ENDPGM
