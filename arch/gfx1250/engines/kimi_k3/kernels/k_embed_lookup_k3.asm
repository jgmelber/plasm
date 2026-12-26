; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_embed_lookup_k3.asm - gfx1250-strict BF16 Embedding Lookup
;
; Looks up out[d] = bf16_to_f32(embed[tok_id, d]) for d = 0..H-1 (H = 7168).
;
; Kernarg (32B):
;   +0x00: u64 out_f32   (f32[H])
;   +0x08: u64 embed_bf16 (bf16[V, H])
;   +0x10: u32 tok_id
;   +0x14: u32 H         (7168)
;   +0x18: u64 _pad
; Launch: block_x = 256, grid_x = ceil(H/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=embed, s8=tok_id, s9=H
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        10, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 10, 0                   ; v1 = d
    R4_V_CMP_GT_U32_E32  9, 1
    R4_S_AND_SAVEEXEC_B32 11, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; Offset embed by tok_id * H * 2 (64-bit safe via high/low split: tok_id <= 163840, H*2 = 14336 -> max 2.35 GB < 4 GB)
    R4_S_LSHL_B32        12, 9, R_IMM(1)            ; H * 2
    R4_S_MUL_I32         13, 8, 12                  ; tok_id * H * 2 (fits u32: 163840*14336 = 0x8C000000)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 1             ; d * 2
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; d * 4
    R4_GLOBAL_LOAD_U16   4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
.done:
    R4_S_ENDPGM
