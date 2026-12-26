; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_sample.inc
; Ergo sampling ABI shared by ergo_serve.asm (request parsing),
; ergo_batch.asm (engine) and ergo_sample_host.asm (4-GPU merge).
; See SAMPLING.md for the wiring and kernels/README_sampling.md for the GPU spec.
; ============================================================================
%ifndef ERGO_SAMPLE_INC
%define ERGO_SAMPLE_INC

%define ERGO_TOPK_HIST_LDS      6720            ; LDS bytes of k_cb_lmhead_topk_hist_ergo
%define ERGO_SAMPLE_K           64              ; top-K candidates per GPU per row
%define ERGO_SAMPLE_MAX_GPUS    8
%define ERGO_SAMPLE_MAX_CAND    (ERGO_SAMPLE_MAX_GPUS * ERGO_SAMPLE_K)
%define ERGO_T_GREEDY_F32       0x38D1B717      ; 1e-4f: T <= this (or NaN) = greedy (kernel and host agree)
%define ERGO_F32_ONE            0x3F800000      ; 1.0f (OpenAI default temperature and top_p)

%define ERGO_STOP_ID_A          1               ; <eos> (config.json eos_token_id)
%define ERGO_STOP_ID_B          248             ; end-of-turn

; Per request-slot sampling parameters (written by ergo_serve.asm at admission).
; Table: ergo_req_sampling[CB_MAX_REQS] in ergo_serve.asm (global symbol).
struc ErgoReqSampling
    .temperature:   resd 1      ; +0x00 f32, OpenAI default 1.0; <= 1e-4 -> greedy
    .top_p:         resd 1      ; +0x04 f32, default 1.0 (all candidates)
    .seed:          resq 1      ; +0x08 u64, request "seed" or derived from request id
endstruc                        ; 16 B

; Per LM row (one row per sampled position), built by ergo_sample_build_rows.
struc ErgoSampleRow
    .temperature:   resd 1      ; +0x00 f32
    .top_p:         resd 1      ; +0x04 f32
    .seed:          resq 1      ; +0x08 u64
    .pos:           resd 1      ; +0x10 u32 seq_pos of the input token (RNG counter)
    .req_slot:      resd 1      ; +0x14 u32
    ._rsvd:         resq 1      ; +0x18 (top_k / min_p later)
endstruc                        ; 32 B

; Argument block for ergo_sample_merge_host(rdi = const ErgoSampleArgs *).
struc ErgoSampleArgs
    .cand:          resq ERGO_SAMPLE_MAX_GPUS   ; +0x00 per GPU: {f32 y, u32 id}[n_rows][K] (kernel out_cand)
    .stats:         resq ERGO_SAMPLE_MAX_GPUS   ; +0x40 per GPU: {f32 m, f32 Z}[n_rows]  (kernel out_stats)
    .rows:          resq 1                      ; +0x80 const ErgoSampleRow[n_rows]
    .out_ids:       resq 1                      ; +0x88 u32 out (like cb_reduce_argmax_host's rdi)
    .row_idx:       resq 1                      ; +0x90 optional const u32[n_rows] scatter (0 = contiguous)
    .n_rows:        resd 1                      ; +0x98
    .K:             resd 1                      ; +0x9C 1..64 (same K as the kernel launch)
    .n_gpus:        resd 1                      ; +0xA0 1..8
    ._pad:          resd 1                      ; +0xA4
endstruc                                        ; 0xA8 B

%endif ; ERGO_SAMPLE_INC
