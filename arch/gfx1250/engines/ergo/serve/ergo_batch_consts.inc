; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_batch_consts.inc
; Shared ABI structs & capacity constants for the Ergo continuous-batching
; engine (ergo_batch.asm <-> ergo_serve.asm). Forked from
; muse_spark/serving/muse_batch_consts.inc; CbFwdArgs / CbDfArgs are unchanged
; so the forked serve layer drives ergo_cb_forward exactly like Muse's.
;
; The include guard is MUSE_BATCH_CONSTS_INC on purpose: a fork file that still
; says %include "muse_batch_consts.inc" (resolved through the build/shim dir)
; and one that says "ergo_batch_consts.inc" then see one definition.
;
; KV pool sizing (per GPU, 432 GiB HBM; Ergo TP4: 16 Q / 2 KV heads x 128):
;   FP8 KV page   = 16 tok * 2 heads * 128 B = 4096 B (same bytes as Muse TP4)
;   scale page    = 256 B (16 tok * 2 heads * 4 B used = 128 B; Muse stride kept)
;   per pool page = 64 layers * 2 (K,V) * (4096 + 256) = 557,056 B
;   262,144 pages = 4,194,304 tokens = 136.0 GiB (uniform pool: every layer has
;   a full plane; SWA layers only touch their 512-token window of it)
;   weights ~144 GiB/GPU (experts 134 + attn 4.5 + shared 3.9 + L0 0.25 +
;   LM head 1 + router/norms), workspace ~4.6 GiB, Lamport/P2P 0.5 GiB
;   => ~285 GiB used at 262,144 pages, ~147 GiB free. Default 393,216 pages
;   (6.29M tokens, 204 GiB; 12-21: AgentX c32 needs ~4.5M live tokens, so the
;   old pool evicted idle sessions and recomputed 16% of prompt tokens vs the
;   6.3% trace minimum). Serve + DSpark init checked at 393,216. RADIX_MAX_PAGES
;   in serving_consts.inc is not referenced by code; the radix cap is
;   SV_CB_RADIX_MAX_NODES (524,288 nodes, ergo_serve.asm).
; Embedding: the F32 table [262144, 8192] (8 GiB) stays in host memory (the
;   loader's mmap); ergo_cb_forward gathers the M rows on the host into the
;   CPU-visible x_hidden VRAM (TODO: F32 gather kernel + VRAM table).
; ============================================================================
%ifndef MUSE_BATCH_CONSTS_INC
%define MUSE_BATCH_CONSTS_INC
%define ERGO_BATCH_CONSTS_INC

%define CB_MAX_GPUS             8
%ifdef MS_SPX_TP4
%define CB_MAX_REQS             64
%define CB_MAX_DF_M             512             ; max batched DFlash2 tokens (64 * 8)
%define CB_MAX_M                4096            ; max ragged tokens per step (TP4)
%define CB_FOLD_SH_MAX_M        (CB_MAX_M / 2)  ; shared expert rides in the routed all-reduce up to here (2M rows <= CB_MAX_M)
%define CB_MAX_TILES            2112            ; covers M=4096 M16 tiles: (4096*8)/16 + 64 experts
%define CB_MAX_ATTN_TILES       576             ; 512 prefill tiles (4096/8) + 64 decode tiles
; Split KV page pools (16 tokens a page). Global layers: FP8, 4096 B + 128 B of scales a plane; sliding-window layers:
; BF16, 8192 B a plane (AgentX precision policy for Ergo: sliding-window KV is BF16 only). The 16 global layers index
; CB_KV_FULL_PAGES-page planes by bt_full, the 48 sliding-window layers CB_KV_SWA_PAGES-page planes by bt_swa.
; A cached sequence keeps every global page but only its last sched_swa_trim_keep SWA pages (window 512 = 32).
%ifndef CB_KV_FULL_PAGES
%define CB_KV_FULL_PAGES        1048576         ; 16,777,216 tokens, 132 GiB/GPU. Max: page << 12 is a u32 in the kernels
%endif
%ifndef CB_KV_SWA_PAGES
%define CB_KV_SWA_PAGES         131072          ; BF16: 96 GiB/GPU
%endif
%if CB_KV_FULL_PAGES > 1048576 || CB_KV_SWA_PAGES > 1048576
%error "KV planes over 4 GiB: the kernels compute page << 12 in 32 bits"
%endif
%define CB_MAX_PAGES_REQ        66560           ; 66,560 * 16 = 1,064,960 tokens/req
%define CB_DF_RING_STRIDE       0x00100000      ; 1 MiB/req/layer TP4 BF16 rings (2048 * 2 * 128 * 2)
%else
%define CB_MAX_REQS             128
%define CB_MAX_M                2048            ; max ragged tokens per 816B step
%define CB_FOLD_SH_MAX_M        (CB_MAX_M / 2)
%define CB_MAX_DF_M             1024            ; max batched DFlash2 tokens (128 * 8)
%define CB_MAX_TILES            1152            ; MoE 16-tok expert tiles (covers M=2048)
%define CB_MAX_ATTN_TILES       512             ; max 8-tok GQA AttnTileDesc entries
%define CB_KV_POOL_PAGES        40960           ; 40960 * 16 = 655,360 tokens BF16 (20.8 GiB/GPU) / 10.4 GiB FP8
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
