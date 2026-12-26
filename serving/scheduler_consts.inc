; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/scheduler_consts.inc
; Shared Constants & NASM 2.16+ Structure Definitions for plasm-serve Phase 3:
; - Continuous Batching Iteration-Level Scheduler (MAX_ACTIVE_REQS = 128)
; - Mixed Prefill + Batched DFlash2 (B=8) Ragged Batch Planner
; - GPU-Ready AttnTileDesc (16B) for Single-Dispatch Mixed-Batch GQA
;
; Reference: docs/SERVING_ARCHITECTURE_RFC.md (§3 Continuous Batching)
; ABI: x86-64 System V, zero libc dependencies.
; ============================================================================

%ifndef SCHEDULER_CONSTS_INC
%define SCHEDULER_CONSTS_INC

%include "serving_consts.inc"

; --- Request Lifecycle States ---
%define REQ_STATE_FREE          0
%define REQ_STATE_WAITING       1
%define REQ_STATE_PREFILLING    2
%define REQ_STATE_DECODING      3
%define REQ_STATE_FINISHED      4

; --- Request Flags ---
%define REQ_FLAG_PREEMPTED      1               ; bit 0: was preempted at least once
%define REQ_FLAG_RADIX_COMMIT   2               ; bit 1: committed to RadixTree

; --- Scheduler Capacity Constants ---
%ifndef SCHED_MAX_REQS
%define SCHED_MAX_REQS          128             ; supports c=1..64+ concurrent requests (DSv4.1: -DSCHED_MAX_REQS=512)
%endif
%ifdef MS_SPX_TP4
%define SCHED_MAX_BATCH_TOKS    4096            ; max ragged tokens per iteration (4x prefill chunks!)
%define SCHED_MAX_ATTN_TILES    576             ; max 8-token attention tiles per iteration
%else
%define SCHED_MAX_BATCH_TOKS    2048            ; max ragged tokens per iteration
%define SCHED_MAX_ATTN_TILES    512             ; max 8-token attention tiles per iteration
%endif
%define SCHED_DFLASH_B          8               ; default DFlash2 verify block size
%define SCHED_ATTN_TILE_M       8               ; 8 Q tokens per AttnTileDesc WG

; ============================================================================
; AttnTileDesc (exact 16 bytes — uploaded to VRAM for k_gqa_mixed_batch_wmma_bf16)
; Each tile represents 1..8 contiguous tokens belonging to a single request:
; - 1 DFlash2 B=8 verify request = 1 exact AttnTileDesc (tile_m = 8)
; - 1 standard B=1 decode request = 1 AttnTileDesc (tile_m = 1)
; - 1 chunked prefill of length L = ceil(L / 8) AttnTileDescs (tile_m = 8, tail 1..8)
; ============================================================================
struc AttnTileDesc
    .tok_offset:        resd 1      ; +0x00 start token index in ragged batch [0..M_total)
    .seq_pos:           resd 1      ; +0x04 starting sequence position of token 0 in tile
    .req_slot:          resd 1      ; +0x08 request slot index into block_table
    .tile_m:            resd 1      ; +0x0C valid tokens in this tile (1..8)
endstruc

; ============================================================================
; SchedConfig (64 bytes — passed to sched_init)
; ============================================================================
struc SchedConfig
    .reqs:              resq 1      ; +0x00 SchedReq[max_reqs]
    .bt_full:           resq 1      ; +0x08 u32[max_reqs * max_pages_req]
    .bt_swa:            resq 1      ; +0x10 u32[max_reqs * max_pages_req]
    .full_pool:         resq 1      ; +0x18 KvPool*
    .swa_pool:          resq 1      ; +0x20 KvPool*
    .radix:             resq 1      ; +0x28 RadixTree*
    .max_reqs:          resd 1      ; +0x30 <= SCHED_MAX_REQS (e.g. 64 or 128)
    .max_pages_req:     resd 1      ; +0x34 block table row stride (e.g. 512)
    .token_budget:      resd 1      ; +0x38 max tokens per iteration (e.g. 1024..2048)
    .default_draft_b:   resd 1      ; +0x3C default DFlash2 B (e.g. 8)
endstruc

; ============================================================================
; SchedReq (exact 128 bytes — 2 cache lines per request slot)
; ============================================================================
struc SchedReq
    .req_id:            resq 1      ; +0x00 monotonic request ID
    .state:             resd 1      ; +0x08 REQ_STATE_*
    .slot_idx:          resd 1      ; +0x0C own slot index
    .prompt_len:        resd 1      ; +0x10 total prompt length in tokens
    .prefill_done:      resd 1      ; +0x14 prompt tokens already in KV cache
    .seq_len:           resd 1      ; +0x18 current committed sequence length
    .max_new_toks:      resd 1      ; +0x1C generation budget
    .gen_toks:          resd 1      ; +0x20 generated tokens so far
    .draft_b:           resd 1      ; +0x24 speculative verify block size (1..8)
    .radix_tail_node:   resd 1      ; +0x28 pinned RadixNode index (or RADIX_NULL)
    .radix_hit_pages:   resd 1      ; +0x2C prefix pages matched from RadixTree
    .n_pages_alloc:     resd 1      ; +0x30 count of logical pages allocated in bt_full/bt_swa
    .pending_toks:      resd 1      ; +0x34 tokens scheduled in current iteration
    .last_tok_start:    resd 1      ; +0x38 start index in current batch
    .flags:             resd 1      ; +0x3C REQ_FLAG_*
    .tok_buf_ptr:       resq 1      ; +0x40 u32* full token history (prompt + generated)
    .admit_step:        resq 1      ; +0x48 scheduler step when admitted (for preemption victim)
    .draft_toks:        resd 8      ; +0x50..+0x6F current B=8 draft block
    .committed_pages:   resd 1      ; +0x70 full 16-token pages committed to RadixTree
    ._pad:              resd 3      ; +0x74..+0x7F exact 128 bytes
endstruc

; ============================================================================
; SchedBatch (per-iteration mixed-batch descriptor filled by sched_build_batch)
; Caller sets tok_meta_ptr, attn_tiles_ptr, q_offsets_ptr, seq_lens_ptr before call.
; ============================================================================
struc SchedBatch
    .M_total:           resd 1      ; +0x00 total active tokens in this step
    .M_pad16:           resd 1      ; +0x04 (M_total + 15) & ~15
    .n_decode_reqs:     resd 1      ; +0x08 active decode/verify requests in batch
    .n_prefill_reqs:    resd 1      ; +0x0C active prefill requests in batch
    .n_decode_toks:     resd 1      ; +0x10 total decode/verify tokens in batch
    .n_prefill_toks:    resd 1      ; +0x14 total prefill tokens in batch
    .n_lmhead_toks:     resd 1      ; +0x18 tokens requiring LM head evaluation
    .n_attn_tiles:      resd 1      ; +0x1C number of AttnTileDesc entries emitted
    .preempted_count:   resd 1      ; +0x20 requests preempted during this step
    ._pad0:             resd 1      ; +0x24
    .tok_meta_ptr:      resq 1      ; +0x28 u64[M_total]: lo32=seq_pos, hi32=req_slot
    .attn_tiles_ptr:    resq 1      ; +0x30 AttnTileDesc[n_attn_tiles]
    .q_offsets_ptr:     resq 1      ; +0x38 u32[n_reqs + 1]: cumulative token offsets (optional)
    .seq_lens_ptr:      resq 1      ; +0x40 u32[n_reqs]: post-step seq_len per active req (optional)
    .req_slots:         resd SCHED_MAX_REQS     ; +0x48 active req slot indices
    .req_tok_start:     resd SCHED_MAX_REQS     ; +0x248 start token index per active req
    .req_tok_count:     resd SCHED_MAX_REQS     ; +0x448 token count per active req
endstruc

; ============================================================================
; Scheduler (exact 128 bytes — host scheduler state)
; ============================================================================
struc Scheduler
    .reqs:              resq 1      ; +0x00 SchedReq[max_reqs]
    .bt_full:           resq 1      ; +0x08 u32[max_reqs * max_pages_req]
    .bt_swa:            resq 1      ; +0x10 u32[max_reqs * max_pages_req]
    .full_pool:         resq 1      ; +0x18 KvPool*
    .swa_pool:          resq 1      ; +0x20 KvPool*
    .radix:             resq 1      ; +0x28 RadixTree*
    .max_reqs:          resd 1      ; +0x30
    .max_pages_req:     resd 1      ; +0x34
    .token_budget:      resd 1      ; +0x38
    .default_draft_b:   resd 1      ; +0x3C
    .n_active:          resd 1      ; +0x40 count of PREFILLING + DECODING
    .n_waiting:         resd 1      ; +0x44 count of WAITING
    .n_finished_total:  resd 1      ; +0x48 cumulative finished requests
    .n_preemptions:     resd 1      ; +0x4C cumulative preemptions
    .step_counter:      resq 1      ; +0x50 monotonic iteration counter
    .stat_radix_hits:   resq 1      ; +0x58 cumulative Radix prefix hit tokens
    .stat_prefill_toks: resq 1      ; +0x60 cumulative prefill tokens computed
    .stat_decode_toks:  resq 1      ; +0x68 cumulative accepted decode tokens
    .stat_swa_evicted:  resq 1      ; +0x70 cumulative SWA pages evicted
    .stat_radix_commits:resq 1      ; +0x78 cumulative RadixTree commits
endstruc

%endif ; SCHEDULER_CONSTS_INC
