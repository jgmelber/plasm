; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/kernels/k_paged_kv_scatter_bf16.asm
; Paged KV Cache Scatter Kernel (page_size = 16, head_dim = 64, BF16)
; Target: gfx1250, Wave32
;
; Scatters M ragged tokens' K and V (bf16[M, kv_heads_pg, 64]) into physical
; page_size=16 KV pools (FullKvPool or SwaKvPool) via per-request block_table:
; logical_page = (seq_pos >> 4) & page_idx_mask
; phys_page = block_table[req_slot * max_pages_req + logical_page]
; slot = seq_pos & 15
; dst_k[phys_page, slot, kv_h, 0..63] = k_in[tok, kv_h, 0..63]
; dst_v[phys_page, slot, kv_h, 0..63] = v_in[tok, kv_h, 0..63]
;
; Supports:
; - Linear logical pages (page_idx_mask = 0xFFFFFFFF) for Full & SWA pools
; managed by paged_kv.asm + radix_tree.asm
; - Ring-buffered SWA logical pages (e.g. page_idx_mask = 0x7F for 128 pages)
; - Arbitrary kv_heads_pg (1, 2 in TP8, 4 in TP4)
; - Zero LDS, zero barriers, coalesced 128B transactions per head.
;
; Kernarg (64B, 16B aligned):
; +0x00: u64 k_in (bf16[M, kv_heads_pg, 64])
; +0x08: u64 v_in (bf16[M, kv_heads_pg, 64])
; +0x10: u64 k_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x18: u64 v_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x20: u64 tok_meta_ptr (u64[M]: lo32 = seq_pos, hi32 = req_slot)
; +0x28: u64 block_table_ptr (u32[MAX_REQS, max_pages_req])
; +0x30: u32 M (number of tokens)
; +0x34: u32 kv_heads_pg (2 in TP8, 4 in TP4, or 1)
; +0x38: u32 max_pages_req (block_table row stride in u32 entries)
; +0x3C: u32 page_idx_mask (0xFFFFFFFF linear; 0x7F for 128-page SWA ring)
;
; Launch: block_x = 32 (1 Wave32/token), grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (tgid)

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=k_in, s[6:7]=v_in, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=tok_meta, s[14:15]=block_table, s16=M, s17=kv_heads_pg,
                                                    ; s18=max_pages_req, s19=page_idx_mask
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tok < M
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load tok_meta[tok]: s22 = seq_pos, s23 = req_slot
    R4_S_LSHL_B32        20, 2, R_IMM(3)            ; tok * 8
    R4_S_ADD_CO_U32      20, 12, 20
    R4_S_ADD_CO_CI_U32   21, 13, R_IMM(0)
    R4_S_LOAD_B64        22, 20, 0
    R4_S_WAIT_KMCNT      0

    ; logical_page = (seq_pos >> 4) & page_idx_mask
    R4_S_LSHR_B32        24, 22, R_IMM(4)
    R4_S_AND_B32         24, 24, 19

    ; phys_page = block_table[req_slot * max_pages_req + logical_page]
    R4_S_MUL_I32         20, 23, 18
    R4_S_ADD_CO_U32      20, 20, 24
    R4_S_LSHL_B32        20, 20, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      20, 14, 20
    R4_S_ADD_CO_CI_U32   21, 15, R_IMM(0)
    R4_S_LOAD_B32        26, 20, 0
    R4_S_WAIT_KMCNT      0

    ; Guard against RADIX_NULL (0xFFFFFFFF)
    R4_S_MOV_B32_LIT     27, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      26, 27
    R4_S_CBRANCH_SCC0    .valid_page
    R4_S_ENDPGM
.valid_page:

    ; Source token byte offset = (tok * kv_heads_pg) << 7
    R4_S_MUL_I32         27, 2, 17
    R4_S_LSHL_B32        27, 27, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Destination token byte offset = ((phys_page << 4) + (seq_pos & 15)) * kv_heads_pg << 7
    R4_S_LSHL_B32        28, 26, R_IMM(4)
    R4_S_AND_B32         29, 22, R_IMM(15)
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_MUL_I32         28, 28, 17
    R4_S_LSHL_B32        28, 28, R_IMM(7)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Lane byte offset within 128B head: v1 = (tid_x & 31) * 4
    R4_V_AND_B32_E32     0, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0

    R4_S_MOV_B32         30, R_IMM(0)               ; s30 = kv_h
    R4_S_MOV_B32_LIT     31, 128                    ; s31 = 128 B per head

.kv_lp:
    R4_S_CMP_LT_U32      30, 17
    R4_S_CBRANCH_SCC0    .done

    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; K[tok, kv_h, 2*lane..2*lane+1]
    R4_GLOBAL_LOAD_B32   3, 1, 6, 0                 ; V[tok, kv_h, 2*lane..2*lane+1]
    R4_S_WAIT_LOADCNT    0

    R4_GLOBAL_STORE_B32  1, 2, 8, 0                 ; k_pool[phys_page, slot, kv_h, ...]
    R4_GLOBAL_STORE_B32  1, 3, 10, 0                ; v_pool[phys_page, slot, kv_h, ...]

    R4_S_ADD_CO_U32      4,  4,  31
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  31
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  31
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_BRANCH          .kv_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
