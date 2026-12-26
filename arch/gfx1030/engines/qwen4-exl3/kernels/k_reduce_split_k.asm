; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_reduce_split_k.asm - RDNA4 (gfx1201) Dense Split-K Reducer
;
; Reduces split_k partial [8, N] FP32 outputs into out_f32[n_tok, N] (stride y_stride):
;   out[t, col] = sum_{s=0..split_k-1} partials[s * (8*N*4) + t * (N*4) + col * 4]
;
; Kernarg (32B):
;   +0x00: u64 out_f32     (f32[n_tok, N], stride y_stride bytes)
;   +0x08: u64 in_partials (f32[split_k, 8, N], tightly packed)
;   +0x10: u32 N           (power-of-2 multiple of 512: 512, 2048, 4096, 8192)
;   +0x14: u32 y_stride    (bytes per token in out_f32)
;   +0x18: u32 split_k     (2..16)
;   +0x1C: u32 blk_shift   (log2(N / 512): 0=512, 2=2048, 3=4096, 4=8192)
;
; Launch: block_x = 128, grid_x = n_tok * (N / 512) * 128, lds_bytes = 0
;   - Each WG handles 512 contiguous floats (128 threads * b128 = 2048 bytes)
; VGPRs: 16 (v0..v15)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x = t * (N/512) + blk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=in, s8=N, s9=y_stride, s10=split_k, s11=blk_shift
    R4_S_WAIT_KMCNT      0

    ; blk_mask = (1 << blk_shift) - 1
    R4_S_MOV_B32         12, R_IMM(1)
    R4_S_LSHL_B32        12, 12, 11
    R4_S_SUB_CO_U32      12, 12, R_IMM(1)           ; s12 = blk_mask
    R4_S_AND_B32         13, 2, 12                  ; s13 = blk
    R4_S_LSHR_B32        14, 2, 11                  ; s14 = t

    ; blk_byte_off = blk * 2048
    R4_S_LSHL_B32        13, 13, R_IMM(11)

    ; Advance out_f32 += t * y_stride + blk_byte_off
    R4_S_MUL_I32         15, 14, 9
    R4_S_ADD_CO_U32      15, 15, 13
    R4_S_ADD_CO_U32      4, 4, 15
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance in_partials += t * (N * 4) + blk_byte_off
    R4_S_LSHL_B32        15, 8, R_IMM(2)            ; N * 4
    R4_S_MUL_I32         15, 14, 15
    R4_S_ADD_CO_U32      15, 15, 13
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; split_stride = 8 * N * 4 = N << 5
    R4_S_LSHL_B32        16, 8, R_IMM(5)

    ; v1 = tid * 16 (b128 offset)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         17, R_IMM(0)               ; s = 0
.s_lp:
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .s_lp

    R4_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_ENDPGM
