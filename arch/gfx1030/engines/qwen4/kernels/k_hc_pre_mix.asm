; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_hc_pre_mix.asm - RDNA4 (gfx1201) HC Pre-Mix + Fused Q8_1
; cur[i] = 0.25 * sum_{c=0..3} xn[c*2048 + i] * sigmoid(gate[c*2048 + i])
; Writes BOTH cur (f32) AND cur_q8 (Q8_1) in one pass!
; Kernarg (32B): { u64 cur, u64 xn, u64 gate, u64 cur_q8 }
; Launch: block_x = 256, grid_x = 2048 (8 workgroups of 256)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=cur, s[6:7]=xn, s[8:9]=gate, s[10:11]=cur_q8
    R4_S_WAIT_KMCNT      0

    ; Support B=1 (grid=2048) and B=4 (grid=8192): tok = tgid >> 3, wg = tgid & 7
    R4_S_LSHR_B32        12, 2, R_IMM(3)            ; s12 = tok (0..3)
    R4_S_AND_B32         2, 2, R_IMM(7)             ; s2  = wg  (0..7)
    R4_S_LSHL_B32        13, 12, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        13, 12, R_IMM(15)          ; tok * 32768
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32_LIT     13, 2560                   ; tok * 2560 (64 * 40)
    R4_S_MUL_I32         13, 12, 13
    R4_S_ADD_CO_U32      10, 10, 13
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        12, 2, R_IMM(8)            ; wg * 256
    R4_V_ADD_NC_U32_E32  5, 12, 0                   ; v5 = gid (0..2047)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 5             ; byte offset gid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; acc = 0.0f

%assign _c 0
%rep 4
    %assign _off (_c * 8192)
    R4_GLOBAL_LOAD_B32   3, 1, 6, _off
    R4_GLOBAL_LOAD_B32   4, 1, 8, _off
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_FMAC_F32_E32    2, R_VSRC(3), 4
%assign _c (_c + 1)
%endrep

    R4_V_MUL_F32_LIT     2, 0x3E800000, 2           ; * 0.25f
    R4_GLOBAL_STORE_B32  1, 2, 4, 0

    ; Fused Wave32 Q8_1 quantization -> cur_q8 (s[10:11])
    WAVE32_QUANT_Q8_1    2, 5, 10, 6, 14
    R4_S_ENDPGM
