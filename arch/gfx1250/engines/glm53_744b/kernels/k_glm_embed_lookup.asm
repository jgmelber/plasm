; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_embed_lookup.asm - gfx1250-strict BF16->F32 Embed
;
; Copies embed_bf16[token_id, 0..dim-1] -> out_f32[0..dim-1].
; 1 WG = 64 threads, 4 elems/thread = 256 elems/WG (dim=6144 -> 24 WGs).
;
; Kernarg (24B):
;   +0x00: u64 out_f32    (f32[dim])
;   +0x08: u64 embed_bf16 (bf16[vocab, dim])
;   +0x10: u32 token_id
;   +0x14: u32 dim        (6144, multiple of 256)
; Launch: block_x = 64, grid_x = (dim / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out, s[6:7]=embed
    R4_S_LOAD_B64        8, 0, 16                   ; s8=token_id, s9=dim
    R4_S_WAIT_KMCNT      0

    ; Row byte offset = token_id * (dim * 2) — 64-bit safe (max 154880 * 12288 = 1.90 GB, fits u32!)
    R4_S_LSHL_B32        10, 9, R_IMM(1)            ; dim * 2 = 12288
    R4_S_MUL_I32         11, 8, 10                  ; token_id * 12288 (< 2^31)
    R4_S_ADD_CO_U32      6, 6, 11
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Per-thread offsets: src = (tgid*64 + tid)*8, dst = (tgid*64 + tid)*16
    R4_S_LSHL_B32        12, 2, R_IMM(9)            ; tgid * 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  1, 12, 1                   ; src byte off

    R4_S_LSHL_B32        13, 2, R_IMM(10)           ; tgid * 1024
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  2, 13, 2                   ; dst byte off

    R4_GLOBAL_LOAD_B64   4, 1, 6, 0                 ; v[4:5] = 4 BF16s
    R4_S_MOV_B32_LIT     14, 0xFFFF0000
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 14, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 14, 5

    G1250_GLOBAL_STORE_B32_DEV 2, 6, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 2, 7, 4, 4
    G1250_GLOBAL_STORE_B32_DEV 2, 8, 4, 8
    G1250_GLOBAL_STORE_B32_DEV 2, 9, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
