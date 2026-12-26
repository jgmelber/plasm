; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_embed_bf16.asm - gfx1250 BF16 Embedding Lookup -> F32
;
; Copies embed_table[token_id, 0..dim-1] (BF16) -> out[0..dim-1] (F32).
; Kernarg (24B):
;   +0x00: u64 out_f32 (f32[dim])
;   +0x08: u64 embed_bf16 (bf16[vocab, dim])
;   +0x10: u32 token_id
;   +0x14: u32 dim (6144, multiple of 256)
; Launch: block_x = 64, grid_x = (dim / 4), lds_bytes = 0 (each thread does 4 elems)
; Wait: grid_x = (dim / 256) * 64 = 24 * 64 = 1536 work-items!
; ============================================================================
bits 64
%ifdef MM_T4_PAGED
%include "kernels/chunk_attention.inc"
%else
%include "gfx1250_strict.inc"
%endif
%include "kernels/prefill.inc"

%ifdef MM_T4_PAGED
; T4 variable-M embedding lookup (32 B):
;   +0x00: u64 out_f32     (f32[M_pad, dim])
;   +0x08: u64 embed_bf16  (bf16[vocab, dim])
;   +0x10: u64 tok_ids_ptr (u32[M_pad])
;   +0x18: u32 M_pad
;   +0x1C: u32 dim         (multiple of 256)
; Launch: block_x = 64, grid_x = M_pad * (dim / 256) * 64
GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
%elifdef MM_PREFILL
GFX1250_KERNEL_DESC 256, (24 + 4*MM_ROWS), 0, 16, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 24, 0, 16, 0, 0x80
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    R4_S_MOV_B32         16, S_TTMP9                ; s16 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=embed, s[8:9]=tok_ids, s10=M_pad, s11=dim
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        12, 11, R_IMM(8)           ; n_col_blks = dim / 256
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    CHUNK_UDIV_MOD       16, 12, 3, 2, 17, 2, 3     ; s3 = row, s2 = col_blk
    R4_S_CMP_LT_U32      3, 10
    R4_S_CBRANCH_SCC0    .done
    R4_S_LSHL_B32        18, 3, R_IMM(2)
    R4_S_ADD_CO_U32      18, 8, 18
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_LOAD_B32        8, 18, 0                   ; s8 = tok_ids[row]
    R4_S_MOV_B32         9, 11                      ; s9 = dim
    R4_S_LSHL_B32        20, 9, R_IMM(2)            ; dim * 4 bytes/row (keep s[18:19] live until kmcnt!)
    CHUNK_ADD_MUL_U64    4, 3, 20, 16, 17
    R4_S_WAIT_KMCNT      0
%else
    MM_ROW_ID
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out, s[6:7]=embed
%ifdef MM_PREFILL
    ; The packed prompt IDs follow the scalar embedding arguments.
    R4_S_LOAD_B32 9, 0, 20
    R4_S_LSHL_B32 10, 3, R_IMM(2)
    R4_S_ADD_CO_U32 10, 0, 10
    R4_S_ADD_CO_CI_U32 11, 1, R_IMM(0)
    R4_S_LOAD_B32 8, 10, 24
%else
    R4_S_LOAD_B64        8, 0, 16                   ; s8=token_id, s9=dim
%endif
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_RES_BYTES, 4
%endif

    ; 32-bit unsigned byte offset = token_id * (dim * 2) (max 200063 * 12288 = 2.46 GB < 4 GB)
    R4_S_LSHL_B32        10, 9, R_IMM(1)            ; s10 = dim * 2
    R4_S_MUL_I32         11, 8, 10                  ; s11 = byte_off (u32)
    R4_S_ADD_CO_U32      6, 6, 11
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; elem_base = (tgid * 64 + tid) * 4
    R4_S_LSHL_B32        13, 2, R_IMM(8)            ; tgid * 256
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; tid * 4
    R4_V_ADD_NC_U32_E32  1, 13, 1                   ; v1 = elem_idx

    R4_V_CMP_GT_U32_E32  9, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 1             ; v2 = elem_idx * 2 (BF16 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; v3 = elem_idx * 4 (F32 offset)
    R4_GLOBAL_LOAD_B64   4, 2, 6, 0                 ; v[4:5] = 4 x BF16
    R4_S_MOV_B32_LIT     15, 0xFFFF0000
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4            ; e0
    R4_V_AND_B32_E32     7, 15, 4                   ; e1
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5            ; e2
    R4_V_AND_B32_E32     9, 15, 5                   ; e3

    R4_GLOBAL_STORE_B32  3, 6, 4, 0
    R4_GLOBAL_STORE_B32  3, 7, 4, 4
    R4_GLOBAL_STORE_B32  3, 8, 4, 8
    R4_GLOBAL_STORE_B32  3, 9, 4, 12
.done:
    R4_S_ENDPGM
