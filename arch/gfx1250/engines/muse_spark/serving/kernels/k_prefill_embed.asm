; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_embed.asm
; Batched BF16 Embedding Lookup -> F32 x_hidden[M, 8192] (gfx1250, zero barrier)
;
; Kernarg (32B):
; +0x00: u64 x_out (f32[M, 8192])
; +0x08: u64 embed_bf16 (bf16[vocab, 8192])
; +0x10: u64 tok_ids (u32[M])
; +0x18: u32 M
; +0x1C: u32 dim (8192)
; Launch: block_x = 64, grid_x = M * 128 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 128 + chunk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x_out, s[6:7]=embed, s[8:9]=tok_ids, s10=M, s11=dim
    R4_S_WAIT_KMCNT      0

    ; m = tgid >> 7, chunk = tgid & 127 (dim = 8192 = 128 * 64)
    R4_S_LSHR_B32        12, 2, R_IMM(7)            ; s12 = m
    R4_S_MOV_B32_LIT     13, 127
    R4_S_AND_B32         13, 2, 13                  ; s13 = chunk (0..127)
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load tok_id = tok_ids[m]
    R4_S_LSHL_B32        14, 12, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        15, 8, 0                   ; s15 = tok_id
    R4_S_WAIT_KMCNT      0

    ; 64-bit byte offset into embed_bf16: tok_id * 16384 = (tok_id << 14)
    R4_S_LSHL_B32        16, 15, R_IMM(14)          ; lo
    R4_S_LSHR_B32        17, 15, R_IMM(18)          ; hi
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, 17

    ; Advance x_out += m * 32768
    R4_S_LSHL_B32        18, 12, R_IMM(15)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; d = chunk * 64 + tid
    R4_S_LSHL_B32        19, 13, R_IMM(6)
    R4_V_ADD_NC_U32_E32  1, 19, 0                   ; v1 = d
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 1             ; v2 = d * 2 (BF16)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; v3 = d * 4 (F32)

    R4_GLOBAL_LOAD_U16   4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4            ; BF16 -> F32
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
