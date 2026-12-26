; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_argmax_reduce.asm - RDNA4 (gfx1201) Argmax Reducer
;
; Reduces H partial (val, idx) pairs per token to 1 winning token ID:
;   out_argmax_u32[t] = argmax_{h=0..H-1} in_val_f32[t * H + h]
;
; Kernarg (32B):
;   +0x00: u64 out_argmax_u32 (u32[n_tok])
;   +0x08: u64 in_val_f32     (f32[n_tok * H])
;   +0x10: u64 in_idx_u32     (u32[n_tok * H])
;   +0x18: u32 H              (1..256, e.g. 32 or 64)
;   +0x1C: u32 n_tok          (1..8)
;
; Launch: block_x = 32 (1 Wave32), grid_x = n_tok * 32, lds_bytes = 0
; VGPRs: 16 (v0..v15)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=in_val, s[8:9]=in_idx, s10=H, s11=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 11
    R4_S_CBRANCH_SCC0    .exit

    ; Advance in_val, in_idx by t * H * 4
    R4_S_MUL_I32         12, 2, 10
    R4_S_LSHL_B32        12, 12, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; v1 = lane (0..31), v2 = best_val = -2^99, v3 = best_idx = 0
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_MOV_B32_LIT     2, 0xF1000000
    R4_V_MOV_B32_E32     3, R_IMM(0)

    ; Loop base = 0; base < H; base += 32
    R4_S_MOV_B32         13, R_IMM(0)
.scan_lp:
    R4_V_ADD_NC_U32_E32  4, 13, 1                   ; v4 = idx = base + lane
    R4_V_CMP_GT_U32_E32  10, 4                      ; H > idx
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_skip
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4             ; v5 = idx * 4
    R4_GLOBAL_LOAD_B32   6, 5, 6, 0                 ; v6 = in_val[idx]
    R4_GLOBAL_LOAD_B32   7, 5, 8, 0                 ; v7 = in_idx[idx]
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 2               ; v6 > best_val
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7
.scan_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ADD_CO_U32      13, 13, R_IMM(32)
    R4_S_CMP_LT_U32      13, 10
    R4_S_CBRANCH_SCC1    .scan_lp

    ; 32-lane argmax reduction: DPP xor 1, 2, 4, 8
%macro ARGMAX_DPP 1
    R4_V_MOV_B32_DPP     6, 2, %1
    R4_V_MOV_B32_DPP     7, 3, %1
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7
%endmacro
    ARGMAX_DPP           0x00B1
    ARGMAX_DPP           0x004E
    ARGMAX_DPP           0x0164
    ARGMAX_DPP           0x0168

    ; Stage xor 16 via bpermute
    R4_V_XOR_B32_E32     8, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   6, 8, 2
    R4_DS_BPERMUTE_B32   7, 8, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7

    ; Lane 0 writes out_argmax_u32[t]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_S_LSHL_B32        12, 2, R_IMM(2)            ; t * 4
    R4_V_MOV_B32_E32     5, 12
    R4_GLOBAL_STORE_B32  5, 3, 4, 0

.exit:
    R4_S_ENDPGM
