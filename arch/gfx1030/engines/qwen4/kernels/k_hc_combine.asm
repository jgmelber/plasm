; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_hc_combine.asm - RDNA4 (gfx1201) HC Combine + Optional Shexp Add
; res_hc[c*2048 + i] += (block_out[i] + [sigmoid(gate)*shexp[i]]) * 2*sigmoid(inject[c]*0.25)
; Kernarg (40B): { u64 res_hc, u64 block_out, u64 inject, u64 shexp_out (0=skip), u64 shexp_gate }
; Launch: block_x = 256, grid_x = B * 8192 (B=1 or B=4!)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=block_out, s[8:9]=inject, s[10:11]=shexp_out
    R4_S_LOAD_B64        16, 0, 32                  ; s[16:17]=shexp_gate
    R4_S_WAIT_KMCNT      0

    ; Support B=1 (grid=8192) and B=4 (grid=32768): tok = tgid >> 5, wg = tgid & 31
    R4_S_LSHR_B32        18, 2, R_IMM(5)            ; s18 = tok (0..3)
    R4_S_AND_B32         2, 2, R_IMM(31)            ; s2  = wg  (0..31)
    R4_S_LSHL_B32        19, 18, R_IMM(15)          ; tok * 32768
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        19, 18, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        19, 18, R_IMM(11)          ; tok * 2048
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        12, 2, R_IMM(3)            ; c (0..3)
    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; c * 4
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        12, 8, 0                   ; s12 = inject[c]
    R4_S_WAIT_KMCNT      0

    ; w = 2.0 * sigmoid(inject[c] * 0.25)
    R4_V_MOV_B32_E32     3, 12
    R4_V_MUL_F32_LIT     3, 0x3E800000, 3
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     3, R_F2, 3

    ; gid_all = wg * 256 + tid; i = gid_all & 2047
    R4_S_LSHL_B32        13, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 13, 0
    R4_S_MOV_B32_LIT     14, 2047
    R4_V_AND_B32_E32     2, 14, 1
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2

    R4_GLOBAL_LOAD_B32   4, 1, 4, 0                 ; res_hc[c, i]
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; block_out[i]

    ; Optional fused shexp add if shexp_out != 0
    R4_S_OR_B32          15, 10, 11
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_shexp

    R4_S_LSHL_B32        19, 18, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        19, 18, R_IMM(4)           ; tok * 16
    R4_S_ADD_CO_U32      16, 16, 19
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        15, 16, 0                  ; s15 = shexp_gate[tok]
    R4_GLOBAL_LOAD_B32   6, 2, 10, 0                ; v6 = shexp_out[tok, i]
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     7, 15
    R4_V_MUL_F32_LIT     7, 0xBFB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; v7 = sigmoid(shexp_gate)
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7            ; block_out += sigmoid(gate) * shexp
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 3
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_ENDPGM

.no_shexp:
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 3
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_ENDPGM
