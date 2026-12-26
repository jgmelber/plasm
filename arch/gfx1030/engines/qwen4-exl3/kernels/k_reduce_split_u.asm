; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_reduce_split_u.asm - RDNA4 (gfx1201) Split-U Reducer
;
; Reduces S partial [8, 2048] FP32 MoE down-projection outputs into out[n_tok, 2048]:
;   out[t, col] = sum_{s=0..S-1} partials[s * 65536B + t * 8192B + col * 4]
;
; Kernarg (32B):
;   +0x00: u64 out_f32     (f32[n_tok, 2048], stride 8192B)
;   +0x08: u64 in_partials (f32[S, 8, 2048], split stride 65536B, tok stride 8192B)
;   +0x10: u32 split_u     (S, e.g. 4, 8, 16)
;   +0x14: u32 n_tok       (1..8)
;   +0x18: u64 reserved
;
; Launch: block_x = 256, grid_x = n_tok * 2 * 256, lds_bytes = 0
;   - 2 WGs per token, each thread vectorizes 4 floats (b128) -> 1024 floats/WG
; VGPRs: 16 (v0..v15)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x = t * 2 + half
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=partials, s8=split_u, s9=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        10, 2, R_IMM(1)            ; s10 = t
    R4_S_AND_B32         11, 2, R_IMM(1)            ; s11 = half (0 or 1)
    R4_S_CMP_LT_U32      10, 9
    R4_S_CBRANCH_SCC0    .exit

    ; Advance out and partials by t * 8192 + half * 4096
    R4_S_LSHL_B32        12, 10, R_IMM(13)          ; t * 8192
    R4_S_LSHL_B32        13, 11, R_IMM(12)          ; half * 4096
    R4_S_ADD_CO_U32      12, 12, 13
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; v1 = tid * 16 (b128 offset)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0

    ; Zero accumulators v4..v7
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         12, R_IMM(0)               ; s = 0
    R4_S_MOV_B32_LIT     13, 65536                  ; split stride = 8 * 2048 * 4

.s_lp:
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, 8
    R4_S_CBRANCH_SCC1    .s_lp

    R4_GLOBAL_STORE_B128 1, 4, 4, 0

.exit:
    R4_S_ENDPGM
