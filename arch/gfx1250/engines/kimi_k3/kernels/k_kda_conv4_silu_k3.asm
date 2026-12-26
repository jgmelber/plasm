; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_kda_conv4_silu_k3.asm - gfx1250-strict KDA ShortConv1D k=4 + SiLU
;
; Causal depthwise Conv1D (kernel_size=4) with rolling state [3, D] and SiLU:
;   y_raw[d] = w[d,0]*st[0,d] + w[d,1]*st[1,d] + w[d,2]*st[2,d] + w[d,3]*x[d]
;   st[0,d] = st[1,d]; st[1,d] = st[2,d]; st[2,d] = x[d]
;   out[d]  = y_raw[d] * sigmoid(y_raw[d])
;
; Matches amd/Kimi-K3-Quark-MXFP4-AttnFP8 q_conv1d / k_conv1d / v_conv1d (F32 [D, 1, 4]).
;
; Kernarg (40B):
;   +0x00: u64 out   (f32[D])
;   +0x08: u64 x_in  (f32[D])
;   +0x10: u64 state (f32[3, D], updated in-place)
;   +0x18: u64 w_f32 (f32[D, 4])
;   +0x20: u32 D     (1536 per GPU TP8 or 12288 full)
;   +0x24: u32 _pad
; Launch: block_x = 256, grid_x = ceil(D/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=state, s[10:11]=w
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = D
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 13, 0                   ; v1 = d
    R4_V_CMP_GT_U32_E32  12, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_LSHL_B32        15, 12, R_IMM(2)           ; D * 4 (state row stride)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = d * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = d * 16 (w[d, 0..3])

    ; Load x[d], w[d, 0..3], st[0, d], st[1, d], st[2, d]
    R4_GLOBAL_LOAD_B32   4, 2, 6, 0                 ; v4 = x[d]
    R4_GLOBAL_LOAD_B128  8, 3, 10, 0                ; v[8:11] = w0, w1, w2, w3
    R4_GLOBAL_LOAD_B32   5, 2, 8, 0                 ; v5 = st0
    R4_S_ADD_CO_U32      16, 8, 15
    R4_S_ADD_CO_CI_U32   17, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 16, 0                ; v6 = st1
    R4_S_ADD_CO_U32      18, 16, 15
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 2, 18, 0                ; v7 = st2
    R4_S_WAIT_LOADCNT    0

    ; Shift rolling conv state: st0=st1, st1=st2, st2=x
    R4_GLOBAL_STORE_B32  2, 6, 8, 0
    R4_GLOBAL_STORE_B32  2, 7, 16, 0
    R4_GLOBAL_STORE_B32  2, 4, 18, 0

    ; y_raw = w0*st0 + w1*st1 + w2*st2 + w3*x
    R4_V_MUL_F32_E32     12, R_VSRC(8), 5
    R4_V_FMAC_F32_E32    12, R_VSRC(9), 6
    R4_V_FMAC_F32_E32    12, R_VSRC(10), 7
    R4_V_FMAC_F32_E32    12, R_VSRC(11), 4

    ; SiLU(y_raw) = y_raw / (1 + exp2(-y_raw * log2(e)))
    R4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    R4_V_EXP_F32_E32     13, R_VSRC(13)
    R4_V_ADD_F32_E32     13, R_F1, 13
    R4_V_RCP_F32_E32     13, R_VSRC(13)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 13

    R4_GLOBAL_STORE_B32  2, 12, 4, 0
.done:
    R4_S_ENDPGM
