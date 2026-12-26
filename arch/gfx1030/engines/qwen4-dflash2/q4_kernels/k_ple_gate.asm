; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_ple_gate.asm - RDNA4 (gfx1201) Layer 1 PLE Signed-Sqrt Gate
; Inputs key_n[4, 2048] and query_n[4, 2048] are already grouped-RMSNorm'd.
; For each stream c (0..3):
;   s = sum_i(key_n[c,i] * query_n[c,i]) / sqrt(2048)
;   gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
;   gated[c, i] = value[i] * gate
; Kernarg (32B): { u64 gated, u64 key_n, u64 query_n, u64 value }
; Launch: block_x = 256, grid_x = 4 * 256, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 1024, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = stream c (0..3)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=gated, s[6:7]=key_n, s[8:9]=query_n, s[10:11]=value
    R4_S_WAIT_KMCNT      0

    ; Offset gated, key_n, query_n by c * 8192
    R4_S_LSHL_B32        12, 2, R_IMM(13)           ; c * 8192
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Dot product over 2048 elems (8 iterations of 256 threads)
    R4_S_MOV_B32_LIT     13, 256
    R4_S_MOV_B32_LIT     16, 2048
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; partial sum
    R4_V_MOV_B32_E32     2, R_VSRC(0)
.dot_lp:
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0
    R4_GLOBAL_LOAD_B32   5, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 5
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_V_CMP_GT_U32_E32  16, 2
    R4_S_CBRANCH_VCCNZ   .dot_lp

    ; LDS tree reduction (256 -> 1)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 15, 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 7
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    ; Load s from LDS[0], scale by 1/sqrt(2048) = 0x3CB504F3
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_LIT     7, 0x3CB504F3, 7           ; v7 = s

    ; |s| = s & 0x7FFFFFFF; clamped = max(|s|, 1e-6); mag = clamped * rsq(clamped)
    R4_S_MOV_B32_LIT     17, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     18, 0x80000000
    R4_S_MOV_B32_LIT     19, 0x358637BD             ; 1e-6f
    R4_V_AND_B32_E32     8, 17, 7                   ; |s|
    R4_V_MAX_NUM_F32_E32 8, 19, 8                   ; max(|s|, 1e-6)
    R4_V_RSQ_F32_E32     9, R_VSRC(8)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 9            ; mag = sqrt(max(|s|, 1e-6))
    R4_V_AND_B32_E32     9, 18, 7                   ; sign bit of s
    R4_V_OR_B32_E32      8, R_VSRC(8), 9            ; copysign(mag, s)
    ; If s == 0.0f -> 0.0f
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 9

    ; gate = sigmoid(v8)
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)               ; v8 = gate

    ; Write gated[c, i] = value[i] * gate
    R4_V_MOV_B32_E32     2, R_VSRC(0)
.out_lp:
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 10, 0                ; value[i]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_V_CMP_GT_U32_E32  16, 2
    R4_S_CBRANCH_VCCNZ   .out_lp

    R4_S_ENDPGM
