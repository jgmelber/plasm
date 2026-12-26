; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/muse_batch_consts.inc
; Shared ABI structs & capacity constants for True Continuous Batching
; (muse_batch_816b.asm <-> muse_serve_816b.asm)
; ============================================================================
%ifndef MUSE_BATCH_CONSTS_INC
%define MUSE_BATCH_CONSTS_INC

%define CB_MAX_GPUS             8
%define CB_KV_N_FULL_LAYERS     16              ; layers 1, 5, 9, ..., 61 ((il & 3) == 1)
%define CB_KV_N_SWA_LAYERS      46              ; remaining 46 SWA layers (window 2048)
%ifdef MS_SPX_TP4
%define CB_MAX_REQS             64
%define CB_MAX_DF_M             512             ; max batched DFlash2 tokens (64 * 8)
%define CB_MAX_M                4096            ; max ragged tokens per step (TP4)
%define CB_MAX_TILES            2112            ; covers M=4096 (M16 L0/L61: 2048+64, M32 MXFP4: 1024+64)
%define CB_MAX_ATTN_TILES       576             ; 512 prefill tiles (4096/8) + 64 decode tiles
%define CB_KV_POOL_PAGES        262144          ; legacy uniform baseline (16*FULL + 46*SWA == 62*262144)
%ifdef CB_KV_SWA_128K
%define CB_KV_FULL_PAGES        638976          ; 16 full layers * 638,976 pages = 10,223,616 full tokens
%define CB_KV_SWA_PAGES         131072          ; 46 SWA layers  * 131,072 pages =  2,097,152 SWA tokens
%elifdef CB_KV_SWA_98K
%define CB_KV_FULL_PAGES        733184          ; 16 full layers * 733,184 pages = 11,730,944 full tokens
%define CB_KV_SWA_PAGES         98304           ; 46 SWA layers  *  98,304 pages =  1,572,864 SWA tokens
%else
%define CB_KV_FULL_PAGES        827392          ; 16 full layers * 827,392 pages = 13,238,272 full tokens (3.2x!)
%define CB_KV_SWA_PAGES         65536           ; 46 SWA layers  *  65,536 pages =  1,048,576 SWA tokens
%endif
%define CB_MAX_PAGES_REQ        66560           ; 66,560 * 16 = 1,064,960 tokens/req
%define CB_DF_RING_STRIDE       0x00100000      ; 1 MiB/req/layer TP4 BF16 rings (2048 * 2 * 128 * 2)
%else
%define CB_MAX_REQS             128
%define CB_MAX_M                2048            ; max ragged tokens per 816B step
%define CB_MAX_DF_M             1024            ; max batched DFlash2 tokens (128 * 8)
%define CB_MAX_TILES            1152            ; MoE 16-tok expert tiles (covers M=2048)
%define CB_MAX_ATTN_TILES       512             ; max 8-tok GQA AttnTileDesc entries
%define CB_KV_POOL_PAGES        40960           ; 40960 * 16 = 655,360 tokens BF16 (20.8 GiB/GPU) / 10.4 GiB FP8
%define CB_KV_FULL_PAGES        CB_KV_POOL_PAGES
%define CB_KV_SWA_PAGES         CB_KV_POOL_PAGES
%define CB_MAX_PAGES_REQ        640             ; 640 * 16 = 10,240 tokens/req
%define CB_DF_RING_STRIDE       0x00100000      ; 1 MiB/req/layer TP8 (2048 * 1 * 128 * 4)
%endif
%define CB_DF_HALF_BYTES        (CB_MAX_REQS * CB_DF_RING_STRIDE)
%define CB_DF_LAYER_BYTES       (2 * CB_DF_HALF_BYTES)

; ============================================================================
; CbFwdArgs (80 bytes) — passed to muse_cb_forward_816b(rdi = CbFwdArgs*)
; ============================================================================
struc CbFwdArgs
    .tok_ids:           resq 1      ; +0x00 const u32[M]
    .tok_meta:          resq 1      ; +0x08 const u64[M]: lo32=seq_pos, hi32=req_slot
    .attn_tiles:        resq 1      ; +0x10 const AttnTileDesc[n_tiles]
    .bt_full:           resq 1      ; +0x18 const u32[max_reqs * max_pages_req]
    .bt_swa:            resq 1      ; +0x20 const u32[max_reqs * max_pages_req]
    .out_preds:         resq 1      ; +0x28 u32[M - lm_start_tok] (or 0 to skip LM head)
    .M:                 resd 1      ; +0x30 1..CB_MAX_M
    .n_tiles:           resd 1      ; +0x34 1..CB_MAX_ATTN_TILES
    .max_reqs:          resd 1      ; +0x38 <= CB_MAX_REQS (64)
    .max_pages_req:     resd 1      ; +0x3C <= CB_MAX_PAGES_REQ (640)
    .capture_taps:      resd 1      ; +0x40 1 = capture 5 DFlash2 tap layers to taps_bf16
    .lm_start_tok:      resd 1      ; +0x44 start token for LM head (0 = all M tokens)
    .n_decode_reqs:     resq 1      ; +0x48 one attention tile per decoding request
    .lm_row_idx:        resq 1      ; +0x50 optional const u32[n_lm] compact LM row indices (0 = contiguous)
    .n_lm:              resd 1      ; +0x58 compact LM row count when lm_row_idx != 0
    ._pad_lm:           resd 1      ; +0x5C
endstruc

; ============================================================================
; CbDfArgs (56 bytes) — passed to muse_cb_dflash2_step(rdi = CbDfArgs*)
; ============================================================================
struc CbDfArgs
    .ctx_src_idx:       resq 1      ; +0x00 const u32[n_ctx]: row indices in taps_bf16
    .ctx_tok_meta:      resq 1      ; +0x08 const u64[n_ctx]: lo32=seq_pos, hi32=req_slot
    .cur_toks:          resq 1      ; +0x10 const u32[c_draft]: conditioning token per req
    .req_slots:         resq 1      ; +0x18 const u32[c_draft]: req_slot per req
    .req_base_pos:      resq 1      ; +0x20 const u32[c_draft]: ring_end (seq_pos) per req
    .out_draft_ids:     resq 1      ; +0x28 u32[c_draft * 8]
    .n_ctx:             resd 1      ; +0x30 0..CB_MAX_M
    .c_draft:           resd 1      ; +0x34 0..CB_MAX_REQS
endstruc

%endif ; MUSE_BATCH_CONSTS_INC
