; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_serve.asm
; Ergo (1.1T-A55B, 4x gfx1250 TP4/EP4) OpenAI HTTP/1.1 + SSE serving front end
; (`--serve <port>`). Forked from muse_spark/serving/muse_serve_816b.asm.
;
; 100% Zero-Libc x86-64 NASM (0 undefined libc symbols!).
; Links alongside http_epoll.o, paged_kv.o, radix_tree.o, scheduler.o,
; ergo_batch.o (CB engine) and ergo_sample_host.o (sampling merge).
;
; Endpoints:
; GET /health -> 200 OK JSON status
; POST /v1/completions -> OpenAI text completion (stream: true|false)
; POST /v1/chat/completions -> OpenAI chat completion (stream: true|false)
; POST /shutdown -> 200 OK JSON + clean server shutdown
;
; Request JSON fields supported (serving/openai_proxy.py tokenizes and sends
; prompt_token_ids; output "text" is space-separated decimal token ids):
; - "prompt_token_ids": [u32, ...] (Ergo ids < 262144, up to 1M; required:
;   the Muse ASCII->tiktoken fallback is gone, other ids -> 400)
; - "max_tokens": N (default 16, 1..65536)
; - "stream": true|false
; - "ignore_eos": true|false (stop ids 1 <eos> and 248 end-of-turn)
; - "temperature": f (default 1.0, OpenAI semantics; <= 1e-4 = greedy; < 0 -> 400)
; - "top_p": f (default 1.0; must be in (0, 1])
; - "seed": i64 (optional; default derived from the request id)
;   Sampling parameters land in ergo_req_sampling[sched_slot] (ErgoReqSampling,
;   ergo_sample.inc) at admission; see SAMPLING.md.
; - "response_format" json_object is ignored (the Muse in-kernel FSM path is
;   Muse-tokenizer specific and is never enabled here).
; Client disconnects: while a request is queued or running its fd stays in
; epoll for EPOLLRDHUP/EPOLLHUP/EPOLLERR only; a hang-up marks ConnMeta.cancel
; and the CB loop cancels the scheduler slot at the top of the next step.
; ============================================================================
bits 64
default rel

%include "serving_consts.inc"
%include "scheduler_consts.inc"
%include "ergo_batch_consts.inc"
%include "ergo_serve_consts.inc"
%include "ergo_sample.inc"
%include "kfd_consts.inc"
%define PLASM_PROF_EXTERN
%include "plasm_prof.inc"

; --- Linux Syscall & Epoll Constants ---
%define SYS_fstat               5
%define SYS_clock_gettime       228
%define CLOCK_MONOTONIC         1
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define EPOLL_CLOEXEC           0x00080000
%define EPOLL_CTL_ADD           1
%define EPOLL_CTL_DEL           2
%define EPOLL_CTL_MOD           3
%define EPOLLIN                 0x00000001
%define EPOLLERR                0x00000008
%define EPOLLHUP                0x00000010
%define EPOLLRDHUP              0x00002000
%define SOCK_NONBLOCK           0x00000800
%define SOCK_CLOEXEC            0x00080000
%define IPPROTO_TCP             6
%define TCP_NODELAY             1
%define EAGAIN                  11
%define EINTR                   4

; --- Server Capacity Constants ---
%define SV_EOT_ID               ERGO_STOP_ID_B  ; 248 end-of-turn (second stop id; MS_EOS_ID = 1)
%define SV_MAX_CONNS            256
%ifdef MS_SPX_TP4
%define SV_RX_BUF_SZ            8388608         ; 8 MiB per HTTP connection (covers 1M prompt_token_ids)
%define SV_MAX_PROMPT_TOKS      1048576         ; up to 1,048,576 prompt tokens (1M AgentX contexts!)
%define SV_MAX_GEN_TOKS         65536           ; generation bound, also subject to total below
%define SV_MAX_TOTAL_TOKS       (CB_MAX_PAGES_REQ * 16) ; cap prompt + output at table capacity
%define SV_KV_POOL_PAGES        2048            ; unused c=1 legacy pool
%define SV_RADIX_MAX_NODES      4096
%define SV_RADIX_HASH_CAP       8192
%define SV_CB_KV_POOL_PAGES     CB_KV_FULL_PAGES ; global-layer pages (the token capacity)
%define SV_CB_KV_SWA_PAGES      CB_KV_SWA_PAGES ; sliding-window-layer pages
%define SV_CB_RADIX_MAX_NODES   1310720         ; one node a cached global page (>= CB_KV_FULL_PAGES)
%define SV_CB_RADIX_HASH_CAP    4194304         ; open-addressed hash slots (power of 2)
%define SV_CB_ADMIT_HEADROOM    512             ; reserve 512 pages for shared Radix & rounding headroom
%define SV_SCHED_MAX_REQS       64
%define SV_SCHED_MAX_PAGES_REQ  CB_MAX_PAGES_REQ ; 66,560 * 16 = 1,064,960 tokens/req
%define SV_TX_BUF_SZ            1048576         ; two copies of 65,536 decimal IDs plus JSON
%else
%define SV_RX_BUF_SZ            131072          ; 128 KiB per HTTP connection (covers 8k prompt_token_ids)
%define SV_MAX_PROMPT_TOKS      10240           ; up to 10240 prompt tokens (8k+)
%define SV_MAX_GEN_TOKS         1024            ; up to 1024 generated tokens
%define SV_MAX_TOTAL_TOKS       (SV_MAX_PROMPT_TOKS + SV_MAX_GEN_TOKS)
%define SV_KV_POOL_PAGES        2048            ; c=1 Radix pool (32,768 tokens)
%define SV_RADIX_MAX_NODES      4096
%define SV_RADIX_HASH_CAP       8192
%define SV_CB_KV_POOL_PAGES     CB_KV_POOL_PAGES ; c=2..128 Paged KV pool (40960 pages = 655,360 toks!)
%define SV_CB_KV_SWA_PAGES      CB_KV_POOL_PAGES
%define SV_CB_RADIX_MAX_NODES   65536
%define SV_CB_RADIX_HASH_CAP    131072
%define SV_CB_ADMIT_HEADROOM    512             ; reserve 512 pages for shared Radix & rounding headroom
%ifdef MS_SPX_TP4
%define SV_SCHED_MAX_REQS       64
%else
%define SV_SCHED_MAX_REQS       128
%endif
%define SV_SCHED_MAX_PAGES_REQ  640             ; 640 * 16 = 10240 tokens/req
%define SV_TX_BUF_SZ            65536           ; 64 KiB response/SSE formatting buffer
%endif

; Connection states
%define CONN_FREE               0
%define CONN_READING            1
%define CONN_QUEUED             2
%define CONN_CB_ACTIVE          3

; Per-connection metadata (64 bytes, cache-line aligned)
struc ConnMeta
    .fd:                resd 1      ; +0x00 socket fd (-1 if free)
    .state:             resd 1      ; +0x04 CONN_*
    .rx_len:            resd 1      ; +0x08 bytes read into rx_buf
    .body_off:          resd 1      ; +0x0C offset of HTTP body (0 if headers incomplete)
    .content_len:       resd 1      ; +0x10 parsed Content-Length
    .is_chat:           resd 1      ; +0x14 1 if /v1/chat/completions
    .is_stream:         resd 1      ; +0x18 1 if "stream": true
    .is_fsm:            resd 1      ; +0x1C 1 if "json_object"
    .max_tokens:        resd 1      ; +0x20 requested max_tokens
    .prompt_len:        resd 1      ; +0x24 parsed prompt token count
    .sched_slot:        resd 1      ; +0x28 scheduler slot_idx
    .radix_hit_toks:    resd 1      ; +0x2C matched Radix prefix tokens
    .req_id:            resq 1      ; +0x30 monotonic request ID
    .t_start_ns:        resq 1      ; +0x38 request arrival timestamp (ns)
    .ignore_eos:        resd 1      ; +0x40 1 if "ignore_eos": true
    .cancel:            resd 1      ; +0x44 1 = client hung up while queued/running
    .temperature:       resd 1      ; +0x48 f32 (default 1.0)
    .top_p:             resd 1      ; +0x4C f32 (default 1.0)
    .seed:              resq 1      ; +0x50 u64
    .has_seed:          resd 1      ; +0x58 1 if "seed" was given
    ._pad2:             resd 1      ; +0x5C
endstruc                            ; 96 bytes

; --- Externs from muse_main.asm ---
extern g_n_gpus
extern g_dflash2_dir
extern g_kern_dir
extern g_vocab_per_gpu
extern muse_print_str
extern muse_print_dec
extern g_draft_len                  ; verify rows (K + 1 with a drafter)
extern g_spec_al100                 ; synthetic acceptance AL x 100 (0 = real verify)
extern g_spec_debug                 ; --spec-debug: print every draft block
%ifdef ERGO_SERVE_MUSE_LEGACY
extern g_argmax_vals
extern g_argmax_ids
extern g_draft_len
extern muse_forward_token
extern muse_forward_b8
extern muse_serve_reset_lamport
extern muse_serve_get_logits_local

; --- Externs from dflash2_runner.o ---
extern df_draft_b8

; --- Externs from muse_prefill_chunked.o ---
extern muse_prefill_init
extern muse_prefill_chunked_816b
extern muse_prefill_set_df_committed_pos
%endif

; --- Externs from ergo_batch.o (engine; muse_cb_* renamed to ergo_cb_*).
; Assemble with -DERGO_CB_MUSE_NAMES to link an engine that still exports
; the Muse names.
%ifdef ERGO_CB_MUSE_NAMES
%define ergo_cb_init            muse_cb_init
%define ergo_cb_forward         muse_cb_forward_816b
%define ergo_cb_dflash2_step    muse_cb_dflash2_step
%endif
extern ergo_cb_init
extern ergo_cb_sample_hook
; --- Externs from ergo_sample_host.o ---
extern ergo_sample_init
extern ergo_fast_topk
extern ergo_sample_hook
extern ergo_cb_forward
extern ergo_cb_dflash2_step

; --- Externs from kfd_mgpu.o ---
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync_all
extern kfd_mgpu_snapshot
extern g_ring_stalls
extern g_ring_overruns
extern g_mgpu_fatal
extern radix_swa_cuts
extern radix_swa_cut_pages
extern ergo_lamp_err_read

; --- Externs from http_epoll.o ---
extern plasm_http_listen_tcp
extern plasm_http_write_all
extern plasm_sys_epoll_create1
extern plasm_sys_epoll_ctl
extern plasm_sys_epoll_wait
extern plasm_sys_accept4
extern plasm_sys_setsockopt
extern plasm_sys_read
extern plasm_sys_close

; --- Externs from paged_kv.o / radix_tree.o / scheduler.o ---
extern kv_pool_init
extern radix_init
extern radix_match_prefix
extern radix_match_prefix_swa
extern sched_init
extern sched_submit_req
extern sched_build_batch
extern sched_step_complete
extern sched_reap_finished
extern sched_cancel_req
extern cb_df_overlap_fn

section .rodata
kps_http:           db 'http_poll',0
kps_sched:          db 'sched',0
kps_fwd:            db 'cb_forward',0
kps_draft:          db 'cb_draft',0
m_sv_start:         db 'PLASM-SERVE-816B: listening on 127.0.0.1:',0
m_sv_fsm_ok:        db 'PLASM-SERVE-816B: in-kernel GPU FSM bitmasking READY (k_lmhead_reduce_softcap_argmax_fsm.bin)',10,0
m_sv_fsm_warn:      db 'PLASM-SERVE-816B: WARN k_lmhead_reduce_softcap_argmax_fsm.bin not found, FSM fallback disabled',10,0
m_sv_listen_err:    db 'PLASM-SERVE-816B FATAL: plasm_http_listen_tcp failed',10,0
m_sv_epoll_err:     db 'PLASM-SERVE-816B FATAL: epoll_create1 failed',10,0
m_sv_req_log:       db 'PLASM-SERVE-816B: req=',0
m_sv_req_plen:      db ' prompt=',0
m_sv_req_rhit:      db ' radix_hit=',0
m_sv_req_skip:      db ' prefill_skip=',0
m_sv_req_gen:       db ' gen=',0
m_sv_req_fsm:       db ' fsm=',0
m_sv_req_ttft:      db ' ttft_ms=',0
m_sv_nl:            db 10,0
m_sv_shutdown:      db 'PLASM-SERVE-816B: clean shutdown requested.',10,0
m_sv_sig_err:       db 'PLASM-SERVE-816B ERR: rt_sigaction failed',10,0
m_sv_sample_ok:     db 'ERGO-SERVE: sampling enabled (temperature/top_p/seed, k_cb_lmhead_sample_topk_ergo)',10,0
m_sv_sample_hist:   db 'ERGO-SERVE: sampling enabled (temperature/top_p/seed, k_cb_lmhead_topk_hist_ergo)',10,0
m_sv_sample_warn:   db 'ERGO-SERVE WARNING: k_cb_lmhead_sample_topk_ergo.bin not loaded: every request is served GREEDY',10,0
m_sv_cb_err:        db 'PLASM-SERVE-816B ERR: ergo_cb_init failed',10,0
m_sv_gpu_fault:     db 'PLASM-SERVE-816B FATAL: GPU wait failed; holding process idle without teardown.',10,0
m_sv_batch_err:     db 'PLASM-SERVE-816B ERROR: forward rejected the batch before submitting GPU work (-22); cancelling its requests. M=',0
m_fr_head:          db 'PLASM-SERVE-816B FAILURE RECORD rc=',0
m_fr_stage:         db ' stage=',0
m_fr_m:             db ' M=',0
m_fr_tiles:         db ' tiles=',0
m_fr_lm:            db ' lm=',0
m_fr_dec:           db ' decode_reqs=',0
m_fr_pre:           db ' prefill_reqs=',0
m_fr_gpu:           db 'PLASM-SERVE-816B   gpu ',0
m_fr_q:             db ' queued=',0
m_fr_w:             db ' sw_wptr=',0
m_fr_k:             db ' kicked=',0
m_fr_r:             db ' cp_read=',0
m_fr_pw:            db ' cp_write=',0
m_fr_sig:           db ' sync_sig=',0
m_fr_ctr:           db 'PLASM-SERVE-816B   ring_stalls=',0
m_fr_ovr:           db ' ring_dropped=',0
m_fr_fatal:         db ' sticky_fatal=',0
m_fr_cuts:          db ' radix_swa_cuts=',0
m_fr_cutp:          db ' cut_pages=',0
m_fr_lamp:          db ' lamport_err=0x',0
m_fr_hex:           db '0123456789abcdef'
m_fr_closed:        db 'PLASM-SERVE-816B   closed client connections: ',0
m_fr_nl:            db 10,0
m_fr_minus:         db '-',0
m_sv_wd_warn:       db 'PLASM-SERVE-816B WARN: CB no-progress watchdog triggered, aborting stalled slots',10,0

s_fsm_path1:        db 'serving/build/k_lmhead_reduce_softcap_argmax_fsm.bin',0
s_fsm_path2:        db 'build/k_lmhead_reduce_softcap_argmax_fsm.bin',0

; HTTP Responses
s_http_200_json:    db 'HTTP/1.1 200 OK',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: ',0
s_http_hdr_end:     db 13,10,13,10,0
s_http_404:         db 'HTTP/1.1 404 Not Found',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 27',13,10,13,10,'{"error":"route not found"}',0
%ifdef MS_SPX_TP4
s_err_rx_too_large: db 'HTTP/1.1 413 Payload Too Large',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 64',13,10,13,10,'{"error":"HTTP request including headers exceeds 8388607 bytes"}',0
s_err_output_limit: db 'HTTP/1.1 400 Bad Request',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 62',13,10,13,10,'{"error":"max_tokens must be an integer from 1 through 65536"}',0
s_err_prompt_limit: db 'HTTP/1.1 413 Payload Too Large',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 41',13,10,13,10,'{"error":"prompt exceeds 1048576 tokens"}',0
s_err_total_limit: db 'HTTP/1.1 413 Payload Too Large',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 57',13,10,13,10,'{"error":"prompt plus max_tokens exceeds 1064960 tokens"}',0
%endif
s_http_400:         db 'HTTP/1.1 400 Bad Request',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 25',13,10,13,10,'{"error":"bad json body"}',0
s_http_shutdown_ok: db 'HTTP/1.1 200 OK',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 26',13,10,13,10,'{"status":"shutting_down"}',0
s_http_flush_busy:  db 'HTTP/1.1 409 Conflict',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 28',13,10,13,10,'{"error":"requests pending"}',0
s_http_flush_ok:    db 'HTTP/1.1 200 OK',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 15',13,10,13,10,'{"status":"ok"}',0
s_http_v1_models:   db 'HTTP/1.1 200 OK',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 57',13,10,13,10,'{"object":"list","data":[{"id":"ergo","object":"model"}]}',0
s_http_model_info:  db 'HTTP/1.1 200 OK',13,10,'Content-Type: application/json',13,10,'Connection: close',13,10,'Content-Length: 42',13,10,13,10,'{"model_path":"ergo","is_generation":true}',0

s_dsp_dbg:          db 'DSPARK-DRAFT ',0
s_dsp_colon:        db ': ',0
s_dsp_sp:           db ' ',0
s_dsp_nl:           db 10,0
s_health_p1:        db '{"status":"ok","model":"ergo","tp":',0
s_health_p2:        db ',"dflash2":',0
s_health_p3:        db ',"sampling":',0
s_health_p4:        db ',"radix_hits":',0
s_health_p6:        db ',"spec_steps":',0
s_health_p7:        db ',"spec_accepted_drafts":',0
s_health_p5:        db '}',0
s_true:             db 'true',0
s_false:            db 'false',0

s_sse_hdr1:         db 'HTTP/1.1 200 OK',13,10,'Content-Type: text/event-stream',13,10,'Cache-Control: no-cache',13,10,'Connection: close',13,10,'X-Plasm-Radix-Hit-Tokens: ',0
s_sse_hdr2:         db 13,10,'X-Plasm-FSM-Constrained: ',0
s_sse_done:         db 'data: [DONE]',10,10,0

; SSE / JSON fragments
s_sse_chat_p1:      db 'data: {"id":"cmpl-',0
s_sse_chat_p2:      db '","object":"chat.completion.chunk","model":"ergo","choices":[{"index":0,"delta":{"content":"',0
s_sse_chat_p3:      db '","token_id":',0
s_sse_chat_p4:      db '},"finish_reason":null}]}',10,10,0

s_sse_comp_p2:      db '","object":"text_completion","model":"ergo","choices":[{"index":0,"text":"',0
s_sse_comp_p4:      db ',"finish_reason":null}]}',10,10,0

s_sse_fin_chat_p2:  db '","object":"chat.completion.chunk","model":"ergo","choices":[{"index":0,"delta":{},"finish_reason":"',0
s_sse_fin_comp_p2:  db '","object":"text_completion","model":"ergo","choices":[{"index":0,"text":"","finish_reason":"',0
s_sse_fin_p3:       db '"}],"usage":{"prompt_tokens":',0
s_usage_p2:         db ',"completion_tokens":',0
s_usage_p3:         db ',"total_tokens":',0
s_usage_p4:         db ',"radix_hit_tokens":',0
s_usage_p5:         db ',"prefill_skipped_tokens":',0
s_usage_p6:         db ',"fsm_constrained":',0
s_usage_p7:         db ',"verify_steps":',0
s_sse_fin_end:      db '}}',10,10,0
s_json_fin_end:     db '}}',0

s_resp_p1:          db '{"id":"cmpl-',0
s_resp_chat_p2:     db '","object":"chat.completion","model":"ergo","choices":[{"index":0,"message":{"role":"assistant","content":"',0
s_resp_chat_p3:     db '"},"token_ids":[',0
s_resp_comp_p2:     db '","object":"text_completion","model":"ergo","choices":[{"index":0,"text":"',0
s_resp_comp_p3:     db '","token_ids":[',0
s_resp_p4:          db '],"finish_reason":"',0
s_stop:             db 'stop',0
s_length:           db 'length',0

; Route / JSON key literals
s_route_health:     db 'GET /health',0
s_route_models:     db 'GET /v1/models',0
s_route_model_info: db 'GET /get_model_info',0
s_route_flush:      db 'POST /flush_cache',0
s_route_shutdown:   db 'POST /shutdown',0
s_route_chat:       db 'POST /v1/chat/completions',0
s_route_comp:       db 'POST /v1/completions',0
s_key_ptids:        db '"prompt_token_ids"',0
s_key_max_toks:     db '"max_tokens"',0
s_key_stream:       db '"stream"',0
s_key_ignore_eos:   db '"ignore_eos"',0
s_key_json_obj:     db '"json_object"',0
s_key_prompt:       db '"prompt"',0
s_key_content:      db '"content"',0
s_key_temperature:  db '"temperature"',0
s_key_top_p:        db '"top_p"',0
s_key_seed:         db '"seed"',0

section .bss
alignb 64
sv_listen_fd:       resd 1
sv_epfd:            resd 1
sv_bound_port:      resw 1
sv_stop_flag:       resd 1
sv_gpu_fault:       resd 1
sv_fault_rc:        resd 1          ; return code that led to sv_gpu_fault
sv_fault_stage:     resd 1          ; 1 = forward, 2 = DFlash2 draft
sv_batch_err_run:   resd 1          ; consecutive -22 batches
alignb 8
sv_fault_snap:      resq (8 * 6)    ; kfd_mgpu_snapshot output
sv_req_counter:     resq 1
sv_fsm_ready:       resd 1

alignb 64
sv_fsm_kern_va:     resq 8                  ; per-GPU k_lmhead_reduce_softcap_argmax_fsm.bin VA
sv_fsm_mask_va:     resq 1                  ; coherent GTT bitmask: 8 * 2048 * 4 = 64 KiB
sv_fsm_ka_va:       resq 1                  ; coherent GTT kernargs: 8 * 64 = 512 B

alignb 64
sv_full_pool:       resb KvPool_size
sv_swa_pool:        resb KvPool_size
sv_radix:           resb RadixTree_size
sv_sched:           resb Scheduler_size
sv_sched_cfg:       resb SchedConfig_size
sv_batch:           resb SchedBatch_size

alignb 64
sv_full_arena:      resb (SV_KV_POOL_PAGES * 6 + 64)
sv_swa_arena:       resb (SV_KV_POOL_PAGES * 6 + 64)
sv_radix_arena:     resb (SV_RADIX_MAX_NODES * 132 + SV_RADIX_HASH_CAP * 16 + 64)
sv_sched_reqs:      resb (SV_SCHED_MAX_REQS * SchedReq_size)
%ifdef MS_SPX_TP4
sv_bt_full:         resd (SV_SCHED_MAX_REQS * 64)
sv_bt_swa:          resd (SV_SCHED_MAX_REQS * 64)
%else
sv_bt_full:         resd (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ)
sv_bt_swa:          resd (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ)
%endif
sv_tok_meta:        resq SCHED_MAX_BATCH_TOKS
sv_attn_tiles:      resb (SCHED_MAX_ATTN_TILES * AttnTileDesc_size)

alignb 64
sv_conns:           resb (SV_MAX_CONNS * ConnMeta_size)
%ifdef MS_SPX_TP4
sv_arenas_inited:   resd 1
sv_rx_bufs_ptr:     resq 1          ; mmap 256 * 8 MiB (demand-paged)
sv_tok_bufs_ptr:    resq 1          ; mmap 256 * 1064960 * 4B (demand-paged)
sv_cb_full_arena_p: resq 1          ; mmap SV_CB_KV_POOL_PAGES * 6 + 64
sv_cb_swa_arena_p:  resq 1          ; mmap SV_CB_KV_SWA_PAGES * 6 + 64
sv_cb_radix_arena_p:resq 1          ; mmap RadixTree arena (82 MiB)
sv_cb_bt_full_p:    resq 1          ; host block table (16.25 MiB), mirrored per GPU by ergo_batch
sv_cb_bt_swa_p:     resq 1          ; host block table (16.25 MiB), mirrored per GPU by ergo_batch
sv_cb_tmp_full_p:   resq 1          ; mmap SV_SCHED_MAX_PAGES_REQ * 4
sv_cb_tmp_swa_p:    resq 1          ; mmap SV_SCHED_MAX_PAGES_REQ * 4
%else
sv_rx_bufs:         resb (SV_MAX_CONNS * SV_RX_BUF_SZ)
sv_tok_bufs:        resd (SV_MAX_CONNS * SV_MAX_TOTAL_TOKS)
%endif

; --- Dedicated Continuous-Batching (c=2..64) Scheduler, RadixTree, KV Pools & Scratch ---
struc CbReqState
    .conn_idx:          resd 1      ; +0x00 ConnMeta index (-1 if free)
    .emitted:           resd 1      ; +0x04 output tokens emitted
    .eos_hit:           resd 1      ; +0x08 1 if EOS encountered
    .cur_tok:           resd 1      ; +0x0C conditioning token for next step
    .sse_hdr_sent:      resd 1      ; +0x10 1 if HTTP SSE headers sent
    .skip_toks:         resd 1      ; +0x14 Radix-skipped prompt tokens
    .ttft_ns:           resq 1      ; +0x18 measured first-token latency in ns
    .verify_steps:      resd 1      ; +0x20 exact target verify steps completed
    .reserved_pages:    resd 1      ; +0x24 pages reserved at admission
endstruc

alignb 64
sv_cb_active_cnt:       resd 1
; Step log (--step-log <file>): one 96-byte record per non-empty CB step, host times in ns:
;  +0 t_start +8 t_fwd0 (batch built) +16 t_fwd1 (forward returned) +24 t_end (next step top)
;  +32 M +36 n_decode_reqs +40 n_prefill_reqs +44 n_decode_toks +48 n_prefill_toks +52 n_attn_tiles
;  +56 n_lmhead_toks +60 n_active (CB requests) +64 max_seq_len (batch reqs, pre-step) +68 fwd_rc
;  +72 sum_seq_len (u64) +80 step index (u64) +88 radix_swa_cut_pages (u64, cumulative)
global sv_slog_fd
sv_slog_fd:             resd 1          ; -1 / 0 = off (set by ergo_serve_main)
sv_slog_n:              resd 1          ; buffered records
sv_slog_pend:           resd 1          ; 1 = sv_slog_cur holds a step awaiting its t_end
sv_slog_step:           resq 1
alignb 64
sv_slog_cur:            resb 96
sv_slog_buf:            resb (4096 * 96)
sv_cb_reserved_pages:   resd 1
sv_c1_df_committed_pos: resd 1
sv_cb_wd_stalls:        resd 1
alignb 8
global sv_stat_cancelled
sv_stat_cancelled:      resq 1          ; requests cancelled by client disconnect
sv_stat_batch_err:      resq 1          ; batches rejected before GPU submission (-22)

alignb 64
sv_cb_full_pool:    resb KvPool_size
sv_cb_swa_pool:     resb KvPool_size
sv_cb_radix:        resb RadixTree_size
sv_cb_sched:        resb Scheduler_size
sv_cb_sched_cfg:    resb SchedConfig_size
sv_cb_batch:        resb SchedBatch_size

alignb 64
%ifndef MS_SPX_TP4
sv_cb_full_arena:   resb (SV_CB_KV_POOL_PAGES * 6 + 64)
sv_cb_swa_arena:    resb (SV_CB_KV_SWA_PAGES * 6 + 64)
sv_cb_radix_arena:  resb (SV_CB_RADIX_MAX_NODES * 132 + SV_CB_RADIX_HASH_CAP * 16 + 64)
%endif
sv_cb_sched_reqs:   resb (SV_SCHED_MAX_REQS * SchedReq_size)
%ifndef MS_SPX_TP4
sv_cb_bt_full:      resd (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ)
sv_cb_bt_swa:       resd (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ)
%endif
sv_cb_tok_meta:     resq SCHED_MAX_BATCH_TOKS
sv_cb_attn_tiles:   resb (SCHED_MAX_ATTN_TILES * AttnTileDesc_size)

alignb 64
sv_cb_req_st:       resb (SV_SCHED_MAX_REQS * CbReqState_size)
alignb 16
; Per scheduler-slot sampling parameters (ErgoReqSampling, ergo_sample.inc),
; written at admission; read by the engine via ergo_sample_build_rows.
ergo_req_sampling:  resb (CB_MAX_REQS * ErgoReqSampling_size)
sv_cb_fwd_args:     resb CbFwdArgs_size
sv_cb_df_args:      resb CbDfArgs_size
sv_cb_tok_ids:      resd CB_MAX_M
sv_cb_preds:        resd CB_MAX_M
sv_cb_lm_rows:      resd CB_MAX_M
sv_cb_df_ctx_idx:   resd CB_MAX_M
sv_cb_df_ctx_meta:  resq CB_MAX_M
sv_cb_df_cur_toks:  resd CB_MAX_REQS
%ifdef MS_SPX_TP4
sv_cb_df_slots:     resq CB_MAX_REQS
sv_cb_df_base_pos:  resq CB_MAX_REQS
%else
sv_cb_df_slots:     resd CB_MAX_REQS
sv_cb_df_base_pos:  resd CB_MAX_REQS
%endif
sv_cb_df_drafts:    resd (CB_MAX_REQS * 8)
sv_spec_syn_acc:    resd SV_SCHED_MAX_REQS      ; synthetic acceptance error-diffusion residue (x100)
sv_spec_steps:      resq 1                      ; verify steps (cnt > 1), real or synthetic acceptance
sv_spec_drafts:     resq 1                      ; drafts accepted in them

; DFlash2 per-slot ring prefix tracker (zero-copy shared donor prefix on warm Radix hits!)
; Drafter ring capacity = the DSpark context window (dspark_consts.inc DSP_WINDOW, default 32768); was
; Muse DFlash2's 2048. The tracker covers the whole ring: one entry per 16-token page.
%ifndef DSP_WINDOW
%define DSP_WINDOW              32768
%endif
%define SV_DF_RING_TOK          DSP_WINDOW
%define SV_DF_MAX_TRACK_PAGES   (SV_DF_RING_TOK / 16)
%define SV_DF_PAGE_MASK         (SV_DF_MAX_TRACK_PAGES - 1)
%if SV_DF_RING_TOK == 32768
%define SV_DF_TRACK_SHIFT       13              ; log2(2048 pages * 4 B)
%elif SV_DF_RING_TOK == 4096
%define SV_DF_TRACK_SHIFT       10
%elif SV_DF_RING_TOK == 2048
%define SV_DF_TRACK_SHIFT       9
%else
%error "unsupported DSP_WINDOW"
%endif
alignb 64
sv_df_ring_valid_lo:    resd SV_SCHED_MAX_REQS  ; lowest un-overwritten seq_pos in ring slot
sv_df_ring_valid_hi:    resd SV_SCHED_MAX_REQS  ; highest valid prefix seq_pos+1 in ring slot
sv_df_ring_n_pages:     resd SV_SCHED_MAX_REQS  ; number of valid tracked 16-tok full pages (<= SV_DF_MAX_TRACK_PAGES)
sv_df_ring_evict_gen:   resq SV_SCHED_MAX_REQS  ; sv_cb_radix.stat_evictions at last record
sv_df_ring_pages:       resd (SV_SCHED_MAX_REQS * SV_DF_MAX_TRACK_PAGES) ; 512 KiB at 32768
%ifndef MS_SPX_TP4
sv_cb_tmp_full:         resd SV_SCHED_MAX_PAGES_REQ ; scratch for c=1->CB radix_match_prefix probe
sv_cb_tmp_swa:          resd SV_SCHED_MAX_PAGES_REQ ; scratch for c=1->CB radix_match_prefix probe
%endif

alignb 64
; Live GPU KV cache mirror (exact tokens currently in 8-GPU target KV cache)
%ifdef MS_SPX_TP4
sv_live_kv_toks:    resd 64
%else
sv_live_kv_toks:    resd SV_MAX_TOTAL_TOKS
%endif
sv_live_kv_len:     resd 1

alignb 64
; Active decode scratch buffers
sv_draft_ids:       resd 16
sv_target_preds:    resd 16
sv_out_toks:        resd SV_MAX_GEN_TOKS
sv_tx_buf:          resb SV_TX_BUF_SZ
%define SV_DEF_SZ   (1024 * 1024)       ; deferred SSE chunks of one CB step (c=1..128)
%define SV_DEF_MAX  512
alignb 16
sv_def_buf:         resb SV_DEF_SZ
sv_def_rec:         resb (SV_DEF_MAX * 16) ; {u64 ptr, u32 len, u32 fd}
sv_def_cur:         resq 1
sv_req_start:       resq 1
sv_def_n:           resd 1
sv_hdr_buf:         resb 512
sv_epoll_ev:        resb (SV_MAX_CONNS * 12) ; struct epoll_event[SV_MAX_CONNS] (packed 12 bytes on x86-64!)
sv_stat_buf:        resb STAT_BUF_SIZE
sv_ts0:             resq 2
sv_ts1:             resq 2

section .text
global muse_serve_loop
global ergo_serve_loop
global ergo_req_sampling
%ifdef MUSE_SERVE_TEST_EXPORTS
global sv_reset_cache
global sv_cb_run_engine
global sv_cb_sched
global sv_cb_radix
global sv_cb_batch
global sv_cb_sched_reqs
global sv_cb_req_st
global sv_conns
%ifdef MS_SPX_TP4
global sv_tok_bufs_ptr
%else
global sv_tok_bufs
%endif
global sv_cb_tok_meta
global sv_cb_attn_tiles
global sv_cb_active_cnt
global sv_cb_reserved_pages
global sv_stop_flag
global sv_parse_request_json
global sv_cb_admit_queued
global sv_rx_bufs_ptr
%endif

; ============================================================================
; String & Formatting Helpers (zero-libc)
; ============================================================================

; sv_now_ns -> rax = CLOCK_MONOTONIC nanoseconds
sv_now_ns:
    sub     rsp, 24
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

; sv_append_str(rdi=dst, rsi=cstr) -> rax = new dst
sv_append_str:
    mov     rax, rdi
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .done
    mov     [rax], dl
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    mov     byte [rax], 0
    ret

; sv_append_u64(rdi=dst, rsi=val) -> rax = new dst
sv_append_u64:
    sub     rsp, 32
    mov     r8, rdi
    mov     rax, rsi
    lea     r9, [rsp + 28]
    mov     byte [r9], 0
    test    rax, rax
    jnz     .div_lp
    dec     r9
    mov     byte [r9], '0'
    jmp     .copy
.div_lp:
    test    rax, rax
    jz      .copy
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     r9
    mov     [r9], dl
    jmp     .div_lp
.copy:
    mov     rdi, r8
    mov     rsi, r9
    call    sv_append_str
    add     rsp, 32
    ret

; sv_startswith(rdi=buf, rsi=prefix) -> eax = 1 if match else 0
sv_startswith:
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .yes
    cmp     dl, [rdi]
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; sv_find_substr(rdi=haystack, esi=hay_len, rdx=needle) -> rax = ptr or 0
sv_find_substr:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                ; haystack
    mov     r13d, esi               ; hay_len
    mov     rbx, rdx                ; needle
    ; needle len
    xor     ecx, ecx
.nlen:
    cmp     byte [rbx + rcx], 0
    je      .nlen_done
    inc     ecx
    jmp     .nlen
.nlen_done:
    test    ecx, ecx
    jz      .found0
    cmp     r13d, ecx
    jb      .not_found
    sub     r13d, ecx               ; max start index
    mov     r11b, [rbx]             ; hoist first needle byte for fast reject
    xor     r8d, r8d                ; i = 0..max_start
.outer:
    cmp     r8d, r13d
    ja      .not_found
    cmp     byte [r12 + r8], r11b
    jne     .next_i
    mov     r9d, 1
.inner:
    cmp     r9d, ecx
    jae     .match
    lea     r10d, [r8d + r9d]
    mov     al, [r12 + r10]
    cmp     al, [rbx + r9]
    jne     .next_i
    inc     r9d
    jmp     .inner
.match:
    lea     rax, [r12 + r8]
    jmp     .ret
.next_i:
    inc     r8d
    jmp     .outer
.found0:
    mov     rax, r12
    jmp     .ret
.not_found:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; sv_find_crlfcrlf(rdi=buf, esi=len) -> eax = offset AFTER \r\n\r\n, or 0 if not found
sv_find_crlfcrlf:
    cmp     esi, 4
    jb      .no
    sub     esi, 3
    xor     ecx, ecx
.lp:
    cmp     ecx, esi
    jae     .no
    cmp     dword [rdi + rcx], 0x0A0D0A0D
    je      .yes
    inc     ecx
    jmp     .lp
.yes:
    lea     eax, [ecx + 4]
    ret
.no:
    xor     eax, eax
    ret

; sv_parse_content_length(rdi=hdr, esi=hdr_len) -> eax = content_len (0 if absent)
; Case-insensitive search for "content-length:"
sv_parse_content_length:
    push    rbx
    xor     ecx, ecx
    cmp     esi, 16
    jb      .zero
    sub     esi, 15
.scan:
    cmp     ecx, esi
    jae     .zero
    mov     al, [rdi + rcx]
    or      al, 0x20
    cmp     al, 'c'
    jne     .next
    mov     al, [rdi + rcx + 1]
    or      al, 0x20
    cmp     al, 'o'
    jne     .next
    mov     al, [rdi + rcx + 2]
    or      al, 0x20
    cmp     al, 'n'
    jne     .next
    mov     al, [rdi + rcx + 7]
    cmp     al, '-'
    jne     .next
    mov     al, [rdi + rcx + 8]
    or      al, 0x20
    cmp     al, 'l'
    jne     .next
    mov     al, [rdi + rcx + 14]
    cmp     al, ':'
    jne     .next
    ; Found "content-length:" at rcx; skip spaces and parse decimal
    lea     rbx, [rdi + rcx + 15]
.sp:
    mov     al, [rbx]
    cmp     al, ' '
    je      .sp_inc
    cmp     al, 9
    jne     .dig
.sp_inc:
    inc     rbx
    jmp     .sp
.dig:
    xor     eax, eax
.dig_lp:
    movzx   edx, byte [rbx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    eax, eax, 10
    add     eax, edx
%ifdef MS_SPX_TP4
    cmp     eax, SV_RX_BUF_SZ
    jae     .done
%endif
    inc     rbx
    jmp     .dig_lp
.next:
    inc     ecx
    jmp     .scan
.zero:
    xor     eax, eax
.done:
    pop     rbx
    ret

; sv_parse_u32_after_colon(rdi=key_ptr, rsi=end_ptr) -> eax = parsed u32 (or -1 if not found)
sv_parse_u32_after_colon:
    mov     rcx, rdi
.find_c:
    cmp     rcx, rsi
    jae     .fail
    cmp     byte [rcx], ':'
    je      .got_c
    inc     rcx
    jmp     .find_c
.got_c:
    inc     rcx
.skip_ws:
    cmp     rcx, rsi
    jae     .fail
    mov     al, [rcx]
    cmp     al, ' '
    je      .ws_next
    cmp     al, 9
    je      .ws_next
    cmp     al, 10
    je      .ws_next
    cmp     al, 13
    jne     .parse
.ws_next:
    inc     rcx
    jmp     .skip_ws
.parse:
    xor     eax, eax
    xor     r8d, r8d                ; got_digit
.dlp:
    cmp     rcx, rsi
    jae     .chk
    movzx   edx, byte [rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .chk
    imul    eax, eax, 10
    add     eax, edx
%ifdef MS_SPX_TP4
    cmp     eax, SV_MAX_GEN_TOKS
    ja      .fail
%endif
    mov     r8d, 1
    inc     rcx
    jmp     .dlp
.chk:
    test    r8d, r8d
    jz      .fail
    ret
.fail:
    mov     eax, -1
    ret

; ============================================================================
; sv_skip_to_value(rdi = ptr at/after a key, rsi = end) -> rax = first
; non-blank byte after the next ':' (or 0 if none before end).
; Leaf; clobbers rax, rcx, rdx.
; ============================================================================
sv_skip_to_value:
    mov     rcx, rdi
.find_c:
    cmp     rcx, rsi
    jae     .fail
    cmp     byte [rcx], ':'
    je      .got_c
    inc     rcx
    jmp     .find_c
.got_c:
    inc     rcx
.ws:
    cmp     rcx, rsi
    jae     .fail
    movzx   edx, byte [rcx]
    cmp     dl, ' '
    je      .ws_next
    cmp     dl, 9
    je      .ws_next
    cmp     dl, 10
    je      .ws_next
    cmp     dl, 13
    jne     .ok
.ws_next:
    inc     rcx
    jmp     .ws
.ok:
    mov     rax, rcx
    ret
.fail:
    xor     eax, eax
    ret

; ============================================================================
; sv_parse_f32_after_colon(rdi = key ptr, rsi = end) -> eax = 1 and xmm0 = f32
; for a JSON number [-]d*[.d*][(e|E)[+-]d+]; eax = 0 (xmm0 undefined) for
; null / non-numbers. Mantissa keeps 18 significant digits; scaled in double.
; Clobbers rax, rcx, rdx, r8-r11, xmm0, xmm1.
; ============================================================================
sv_parse_f32_after_colon:
    call    sv_skip_to_value
    test    rax, rax
    jz      .fail
    mov     rcx, rax
    xor     r9d, r9d                ; negative
    cmp     byte [rcx], '-'
    jne     .int_part
    mov     r9d, 1
    inc     rcx
.int_part:
    xor     eax, eax                ; mantissa (u64)
    xor     r8d, r8d                ; digits seen
    xor     r10d, r10d              ; decimal exponent
    xor     r11d, r11d              ; significant digits kept
.i_lp:
    cmp     rcx, rsi
    jae     .scale
    movzx   edx, byte [rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .i_end
    mov     r8d, 1
    cmp     r11d, 18
    jae     .i_drop
    imul    rax, rax, 10
    add     rax, rdx
    test    rax, rax
    jz      .i_next                 ; leading zeros are not significant
    inc     r11d
    jmp     .i_next
.i_drop:
    inc     r10d                    ; dropped integer digit: x10
.i_next:
    inc     rcx
    jmp     .i_lp
.i_end:
    cmp     byte [rcx], '.'
    jne     .exp_part
    inc     rcx
.f_lp:
    cmp     rcx, rsi
    jae     .scale
    movzx   edx, byte [rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .exp_part
    mov     r8d, 1
    cmp     r11d, 18
    jae     .f_next                 ; dropped fraction digit
    imul    rax, rax, 10
    add     rax, rdx
    dec     r10d
    test    rax, rax
    jz      .f_next
    inc     r11d
.f_next:
    inc     rcx
    jmp     .f_lp
.exp_part:
    cmp     rcx, rsi
    jae     .scale
    movzx   edx, byte [rcx]
    or      dl, 0x20
    cmp     dl, 'e'
    jne     .scale
    inc     rcx
    xor     r11d, r11d              ; exponent sign (reuse)
    cmp     rcx, rsi
    jae     .scale
    cmp     byte [rcx], '+'
    je      .e_sign_skip
    cmp     byte [rcx], '-'
    jne     .e_digits
    mov     r11d, 1
.e_sign_skip:
    inc     rcx
.e_digits:
    xor     edx, edx                ; exponent value
.e_lp:
    cmp     rcx, rsi
    jae     .e_done
    push    rax
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .e_pop_done
    cmp     edx, 1000
    jae     .e_skip
    imul    edx, edx, 10
    add     edx, eax
.e_skip:
    pop     rax
    inc     rcx
    jmp     .e_lp
.e_pop_done:
    pop     rax
.e_done:
    test    r11d, r11d
    jz      .e_add
    neg     edx
.e_add:
    add     r10d, edx
.scale:
    test    r8d, r8d
    jz      .fail
    cvtsi2sd xmm0, rax              ; mantissa < 10^18 < 2^63
    mov     rdx, 0x4024000000000000 ; 10.0
    movq    xmm1, rdx
.sc_up:
    test    r10d, r10d
    jle     .sc_dn
    cmp     r10d, 400
    jg      .sc_done                ; overflow: inf after cvt
    mulsd   xmm0, xmm1
    dec     r10d
    jmp     .sc_up
.sc_dn:
    test    r10d, r10d
    jge     .sc_done
    cmp     r10d, -400
    jl      .sc_zero
    divsd   xmm0, xmm1
    inc     r10d
    jmp     .sc_dn
.sc_zero:
    xorpd   xmm0, xmm0
.sc_done:
    test    r9d, r9d
    jz      .sc_cvt
    mov     rdx, 0x8000000000000000
    movq    xmm1, rdx
    xorpd   xmm0, xmm1
.sc_cvt:
    cvtsd2ss xmm0, xmm0
    mov     eax, 1
    ret
.fail:
    xor     eax, eax
    ret

; ============================================================================
; sv_parse_i64_after_colon(rdi = key ptr, rsi = end) -> eax = 1 and rdx = i64
; (two's complement, wraps past 64 bits) for [-]digits; eax = 0 otherwise.
; Clobbers rax, rcx, rdx, r8, r9.
; ============================================================================
sv_parse_i64_after_colon:
    call    sv_skip_to_value
    test    rax, rax
    jz      .fail
    mov     rcx, rax
    xor     r9d, r9d
    cmp     byte [rcx], '-'
    jne     .digits
    mov     r9d, 1
    inc     rcx
.digits:
    xor     eax, eax
    xor     r8d, r8d
.d_lp:
    cmp     rcx, rsi
    jae     .d_end
    movzx   edx, byte [rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .d_end
    imul    rax, rax, 10
    add     rax, rdx
    mov     r8d, 1
    inc     rcx
    jmp     .d_lp
.d_end:
    test    r8d, r8d
    jz      .fail
    test    r9d, r9d
    jz      .pos
    neg     rax
.pos:
    mov     rdx, rax
    mov     eax, 1
    ret
.fail:
    xor     eax, eax
    ret

%ifdef ERGO_SERVE_MUSE_LEGACY      ; Muse c=1 fast path + GPU FSM (needs muse_main symbols)
; ============================================================================
; sv_load_fsm_kernel -> eax = 1 if loaded on all GPUs, 0 otherwise
; ============================================================================
sv_load_fsm_kernel:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; Try s_fsm_path1, then s_fsm_path2
    mov     edi, AT_FDCWD
    lea     rsi, [s_fsm_path1]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    jns     .opened
    mov     edi, AT_FDCWD
    lea     rsi, [s_fsm_path2]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .fail
.opened:
    mov     r15, rax                ; fd
    mov     edi, r15d
    lea     rsi, [sv_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .close_fail
    mov     rbp, [sv_stat_buf + STAT_ST_SIZE_OFF]
    cmp     rbp, 256
    jb      .close_fail

    ; Alloc GPU 0 exec VRAM + read
    xor     edi, edi
    lea     rsi, [rbp + 4096]
    mov     edx, (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .close_fail
    mov     r12, rax                ; gpu0_va

    mov     edi, r15d
    mov     rsi, r12
    mov     rdx, rbp
    mov     eax, SYS_read
    syscall
    cmp     rax, rbp
    jne     .close_fail

    mov     edi, r15d
    mov     eax, SYS_close
    syscall

    lea     r9, [sv_fsm_kern_va]
    mov     [r9], r12

    ; Replicate to GPUs 1..g_n_gpus-1
    mov     ebx, 1
.rep:
    cmp     ebx, [g_n_gpus]
    jge     .alloc_gtt
    mov     edi, ebx
    lea     rsi, [rbp + 4096]
    mov     edx, (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail
    mov     rdi, rax
    mov     rsi, r12
    mov     rcx, rbp
    rep     movsb
    lea     r9, [sv_fsm_kern_va]
    mov     [r9 + rbx*8], rax
    inc     ebx
    jmp     .rep

.alloc_gtt:
    ; Allocate 64 KiB coherent GTT for FSM bitmasks + 4 KiB for kernargs
    mov     edi, 65536
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [sv_fsm_mask_va], rax

    mov     edi, 4096
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [sv_fsm_ka_va], rax

    mov     dword [sv_fsm_ready], 1
    lea     rdi, [m_sv_fsm_ok]
    call    muse_print_str
    mov     eax, 1
    jmp     .ret

.close_fail:
    mov     edi, r15d
    mov     eax, SYS_close
    syscall
.fail:
    mov     dword [sv_fsm_ready], 0
    lea     rdi, [m_sv_fsm_warn]
    call    muse_print_str
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; sv_fsm_set_bit(edi = global_tok_id)
; Sets bit (tok_id % vocab_local) in GPU (tok_id / vocab_local)'s bitmask slice.
; ============================================================================
sv_fsm_set_bit:
    mov     eax, edi
    xor     edx, edx
    mov     ecx, [g_vocab_per_gpu]
    div     ecx                     ; eax = gpu, edx = local_idx
    cmp     eax, [g_n_gpus]
    jae     .done
    ; V_WORDS = (vocab_local + 31) >> 5
    lea     r8d, [ecx + 31]
    shr     r8d, 5
    imul    eax, r8d                ; gpu * V_WORDS
    mov     r9d, edx
    shr     r9d, 5                  ; word_idx = local_idx >> 5
    add     eax, r9d
    and     edx, 31                 ; bit_idx = local_idx & 31
    mov     r10, [sv_fsm_mask_va]
    mov     r11d, 1
    mov     ecx, edx
    shl     r11d, cl
    or      dword [r10 + rax*4], r11d
.done:
    ret

; ============================================================================
; sv_run_fsm_argmax(edi = step_idx, esi = max_tokens) -> eax = constrained global tok_id
; Executes k_lmhead_reduce_softcap_argmax_fsm.bin across all g_n_gpus GPUs
; on the live 816B logits already in MuseGpuWs.logits_local (split_k=1, B=1).
; JSON FSM States:
; step == 0 : allow '{' (tok 90)
; 0 < step < max-1 : allow JSON grammar tokens ('"'=1, ','=11, '0'..'9'=15..24,
; ':'=25, 'A'..'Z'=32..57, 'a'..'z'=64..89, '{'=90, '}'=92)
; step == max-1 : allow '}' (tok 92)
; ============================================================================
sv_run_fsm_argmax:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; step_idx
    mov     r13d, esi               ; max_tokens

    ; 1. Zero entire bitmask buffer (64 KiB)
    mov     rdi, [sv_fsm_mask_va]
    xor     eax, eax
    mov     ecx, (65536 / 4)
    rep     stosd

    ; 2. Populate allowed token bits for current JSON FSM state
    test    r12d, r12d
    jnz     .chk_last
    ; State 0: open brace '{' (90)
    mov     edi, 90
    call    sv_fsm_set_bit
    jmp     .mask_ready

.chk_last:
    lea     eax, [r13d - 1]
    cmp     r12d, eax
    jl      .mid_state
    ; Final state: close brace '}' (92)
    mov     edi, 92
    call    sv_fsm_set_bit
    jmp     .mask_ready

.mid_state:
    ; JSON body tokens: '"' (1), ',' (11), ':' (25), '0'..'9' (15..24), 'A'..'Z' (32..57), 'a'..'z' (64..89)
    mov     edi, 1
    call    sv_fsm_set_bit
    mov     edi, 11
    call    sv_fsm_set_bit
    mov     edi, 25
    call    sv_fsm_set_bit
    mov     ebx, 15
.m_dig:
    cmp     ebx, 24
    jg      .m_up_init
    mov     edi, ebx
    call    sv_fsm_set_bit
    inc     ebx
    jmp     .m_dig
.m_up_init:
    mov     ebx, 32
.m_up:
    cmp     ebx, 57
    jg      .m_lo_init
    mov     edi, ebx
    call    sv_fsm_set_bit
    inc     ebx
    jmp     .m_up
.m_lo_init:
    mov     ebx, 64
.m_lo:
    cmp     ebx, 89
    jg      .mask_ready
    mov     edi, ebx
    call    sv_fsm_set_bit
    inc     ebx
    jmp     .m_lo

.mask_ready:
    sfence

    ; V_WORDS = (g_vocab_per_gpu + 31) >> 5
    mov     r14d, [g_vocab_per_gpu]
    lea     r15d, [r14d + 31]
    shr     r15d, 5                 ; r15d = V_WORDS

    ; 3. Enqueue k_lmhead_reduce_softcap_argmax_fsm on all g_n_gpus GPUs (split_k=1, B=1)
    xor     ebx, ebx
.gpu_lp:
    cmp     ebx, [g_n_gpus]
    jge     .gpu_sync

    mov     edi, ebx
    call    muse_serve_get_logits_local
    mov     rbp, rax                ; logits_local VA

    ; Kernarg at sv_fsm_ka_va + ebx * 64
    mov     eax, ebx
    shl     eax, 6
    add     rax, [sv_fsm_ka_va]

    mov     rdx, [g_argmax_vals]
    lea     rdx, [rdx + rbx*4]
    mov     [rax + 0x00], rdx       ; out_val
    mov     rdx, [g_argmax_ids]
    lea     rdx, [rdx + rbx*4]
    mov     [rax + 0x08], rdx       ; out_idx
    mov     [rax + 0x10], rbp       ; sk_partials = logits_local (split_k=1)
    mov     [rax + 0x18], r14d      ; vocab_local
    mov     edx, ebx
    imul    edx, r14d
    mov     [rax + 0x1C], edx       ; vocab_offset
    mov     dword [rax + 0x20], 1   ; B = 1
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     edx, ebx
    imul    edx, r15d
    shl     rdx, 2
    add     rdx, [sv_fsm_mask_va]
    mov     [rax + 0x28], rdx       ; fsm_bitmask_ptr

    mov     edi, ebx
    lea     r8, [sv_fsm_kern_va]
    mov     rsi, [r8 + rbx*8]       ; desc_va
    mov     rdx, rax                ; kernarg_va
    mov     ecx, 256                ; grid_x = B * 256
    mov     r8d, 256                ; block_x = 256
    mov     r9d, 64                 ; lds_bytes = 64
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .gpu_lp

.gpu_sync:
    call    kfd_mgpu_sync_all

    ; 4. Cross-GPU host argmax across g_argmax_vals[0..g_n_gpus-1]
    mov     r8, [g_argmax_vals]
    mov     r9, [g_argmax_ids]
    vmovss  xmm0, dword [r8]
    mov     eax, [r9]
    mov     ecx, 1
.ag_lp:
    cmp     ecx, [g_n_gpus]
    jge     .done
    vmovss  xmm1, dword [r8 + rcx*4]
    vucomiss xmm1, xmm0
    jbe     .ag_next
    vmovaps xmm0, xmm1
    mov     eax, [r9 + rcx*4]
.ag_next:
    inc     ecx
    jmp     .ag_lp

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; ERGO_SERVE_MUSE_LEGACY

; ============================================================================
; sv_append_tok_text(rdi = dst, esi = tok_id, edx = is_fsm) -> rax = new dst
; Formats a safe JSON-escaped text representation for a token ID.
; In FSM mode, maps Tiktoken ASCII IDs (1='"', 11=',', 15..24='0'..'9',
; 25=':', 32..57='A'..'Z', 64..89='a'..'z', 90='{', 92='}') to their char.
; Otherwise emits "<tok_id> ".
; ============================================================================
sv_append_tok_text:
    test    edx, edx
    jz      .num_mode
    cmp     esi, 1
    je      .esc_quote
    cmp     esi, 93
    ja      .num_mode
    lea     eax, [esi + 33]         ; Tiktoken ASCII printable char
    cmp     al, '\'
    je      .num_mode
    mov     [rdi], al
    inc     rdi
    mov     byte [rdi], 0
    mov     rax, rdi
    ret
.esc_quote:
    mov     byte [rdi], '\'
    mov     byte [rdi + 1], '"'
    mov     byte [rdi + 2], 0
    lea     rax, [rdi + 2]
    ret
.num_mode:
    mov     esi, esi                ; zero-extend
    call    sv_append_u64
    mov     byte [rax], ' '
    inc     rax
    mov     byte [rax], 0
    ret

; ============================================================================
; sv_fmt_sse_chunk(rdi = dst, rsi = ConnMeta*, edx = tok_id) -> rax = new dst
; Appends one SSE data chunk into dst without issuing a write syscall.
; ============================================================================
sv_fmt_sse_chunk:
    push    rbx
    push    r12
    mov     rbx, rsi                ; conn
    mov     r12d, edx               ; tok_id

    lea     rsi, [s_sse_chat_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [rbx + ConnMeta.req_id]
    call    sv_append_u64

    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .comp_p2
    lea     rsi, [s_sse_chat_p2]
    jmp     .do_p2
.comp_p2:
    lea     rsi, [s_sse_comp_p2]
.do_p2:
    call    sv_append_str

    mov     rdi, rax
    mov     esi, r12d
    mov     edx, [rbx + ConnMeta.is_fsm]
    call    sv_append_tok_text

    mov     rdi, rax
    lea     rsi, [s_sse_chat_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, r12d
    call    sv_append_u64

    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .comp_p4
    lea     rsi, [s_sse_chat_p4]
    jmp     .do_p4
.comp_p4:
    lea     rsi, [s_sse_comp_p4]
.do_p4:
    call    sv_append_str

    pop     r12
    pop     rbx
    ret

; ============================================================================
; sv_send_sse_chunk(rdi = ConnMeta*, esi = tok_id)
; ============================================================================
sv_send_sse_chunk:
    push    rbx
    mov     rbx, rdi
    mov     edx, esi
    mov     rsi, rdi
    lea     rdi, [sv_tx_buf]
    call    sv_fmt_sse_chunk
    lea     rsi, [sv_tx_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
    pop     rbx
    ret

; ============================================================================
; sv_close_conn(edi = conn_idx)
; ============================================================================
sv_close_conn:
    push    rbx
    mov     ebx, edi
    imul    rax, rbx, ConnMeta_size
    lea     rbx, [sv_conns + rax]
    mov     edx, [rbx + ConnMeta.fd]
    cmp     edx, 0
    jl      .done
    mov     edi, [sv_epfd]
    mov     esi, EPOLL_CTL_DEL
    xor     ecx, ecx
    call    plasm_sys_epoll_ctl
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_sys_close
    mov     dword [rbx + ConnMeta.fd], -1
    mov     dword [rbx + ConnMeta.state], CONN_FREE
.done:
    pop     rbx
    ret

; ============================================================================
; sv_write_cstr(edi = fd, rsi = cstr)
; ============================================================================
sv_write_cstr:
    xor     edx, edx
.len:
    cmp     byte [rsi + rdx], 0
    je      .go
    inc     edx
    jmp     .len
.go:
    jmp     plasm_http_write_all

; ============================================================================
; sv_send_health(edi = fd)
; ============================================================================
sv_send_health:
    push    rbx
    push    r12
    mov     ebx, edi

    lea     rdi, [sv_tx_buf]
    lea     rsi, [s_health_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [g_n_gpus]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_health_p2]
    call    sv_append_str
    mov     rdi, rax
    cmp     qword [g_dflash2_dir], 0
    je      .df_f
    lea     rsi, [s_true]
    jmp     .df_w
.df_f:
    lea     rsi, [s_false]
.df_w:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_health_p3]
    call    sv_append_str
    mov     rdi, rax
    cmp     qword [ergo_cb_sample_hook], 0  ; "sampling": hook installed
    je      .fs_f
    lea     rsi, [s_true]
    jmp     .fs_w
.fs_f:
    lea     rsi, [s_false]
.fs_w:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_health_p4]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [sv_sched + Scheduler.stat_radix_hits]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_health_p6]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [sv_spec_steps]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_health_p7]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [sv_spec_drafts]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_health_p5]
    call    sv_append_str

    lea     rsi, [sv_tx_buf]
    mov     r12, rax
    sub     r12, rsi                ; body_len

    ; Build HTTP 200 header
    lea     rdi, [sv_hdr_buf]
    lea     rsi, [s_http_200_json]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, r12
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_http_hdr_end]
    call    sv_append_str

    lea     rsi, [sv_hdr_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, ebx
    call    plasm_http_write_all

    mov     edi, ebx
    lea     rsi, [sv_tx_buf]
    mov     rdx, r12
    call    plasm_http_write_all

    pop     r12
    pop     rbx
    ret

; ============================================================================
; sv_parse_request_json(edi = conn_idx) -> eax = 0 ok, -1 bad request
; Parses prompt_token_ids, max_tokens, stream, ignore_eos, temperature,
; top_p and seed into ConnMeta + sv_tok_bufs[conn_idx].
; ============================================================================
sv_parse_request_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; conn_idx
    imul    rax, r12, ConnMeta_size
    lea     rbx, [sv_conns + rax]   ; rbx = ConnMeta*

    imul    rax, r12, SV_RX_BUF_SZ
%ifdef MS_SPX_TP4
    mov     r13, [sv_rx_bufs_ptr]
    add     r13, rax
%else
    lea     r13, [sv_rx_bufs + rax]
%endif
    mov     ecx, [rbx + ConnMeta.body_off]
    add     r13, rcx                ; r13 = body_ptr
    mov     r14d, [rbx + ConnMeta.rx_len]
    sub     r14d, ecx               ; r14d = body_len
    lea     r15, [r13 + r14]        ; r15 = body_end

    ; Defaults
    mov     dword [rbx + ConnMeta.max_tokens], 16
    mov     dword [rbx + ConnMeta.is_stream], 0
    mov     dword [rbx + ConnMeta.is_fsm], 0
    mov     dword [rbx + ConnMeta.ignore_eos], 0
    mov     dword [rbx + ConnMeta.prompt_len], 0
    mov     dword [rbx + ConnMeta.cancel], 0
    mov     dword [rbx + ConnMeta.temperature], ERGO_F32_ONE ; OpenAI default 1.0
    mov     dword [rbx + ConnMeta.top_p], ERGO_F32_ONE
    mov     qword [rbx + ConnMeta.seed], 0
    mov     dword [rbx + ConnMeta.has_seed], 0

    ; 1. "max_tokens"
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_max_toks]
    call    sv_find_substr
    test    rax, rax
    jz      .chk_stream
    mov     rdi, rax
    mov     rsi, r15
    call    sv_parse_u32_after_colon
%ifdef MS_SPX_TP4
    test    eax, eax
    jle     .err_output_limit
    cmp     eax, SV_MAX_GEN_TOKS
    ja      .err_output_limit
%else
    test    eax, eax
    jle     .chk_stream
    cmp     eax, SV_MAX_GEN_TOKS
    jle     .mt_ok
    mov     eax, SV_MAX_GEN_TOKS
.mt_ok:
%endif
    mov     [rbx + ConnMeta.max_tokens], eax

.chk_stream:
    ; 2. "stream": true
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_stream]
    call    sv_find_substr
    test    rax, rax
    jz      .chk_fsm
    ; Scan for ':' then 't' (true)
    mov     rcx, rax
.st_colon:
    cmp     rcx, r15
    jae     .chk_fsm
    cmp     byte [rcx], ':'
    je      .st_ws
    inc     rcx
    jmp     .st_colon
.st_ws:
    inc     rcx
    cmp     rcx, r15
    jae     .chk_fsm
    mov     al, [rcx]
    cmp     al, ' '
    je      .st_ws
    cmp     al, 9
    je      .st_ws
    cmp     al, 't'
    jne     .chk_fsm
    mov     dword [rbx + ConnMeta.is_stream], 1

.chk_fsm:
    ; 3a. "ignore_eos": true
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_ignore_eos]
    call    sv_find_substr
    test    rax, rax
    jz      .chk_fsm_real
    mov     rcx, rax
.ie_colon:
    cmp     rcx, r15
    jae     .chk_fsm_real
    cmp     byte [rcx], ':'
    je      .ie_ws
    inc     rcx
    jmp     .ie_colon
.ie_ws:
    inc     rcx
    cmp     rcx, r15
    jae     .chk_fsm_real
    mov     al, [rcx]
    cmp     al, ' '
    je      .ie_ws
    cmp     al, 9
    je      .ie_ws
    cmp     al, 't'
    jne     .chk_fsm_real
    mov     dword [rbx + ConnMeta.ignore_eos], 1

.chk_fsm_real:
    ; 3b. "response_format": {"type": "json_object"} is ignored for Ergo: the
    ;     Muse GPU FSM masks Muse tokenizer ids (is_fsm stays 0).
    ; 3c. "temperature": f >= 0 (absent or null -> 1.0)
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_temperature]
    call    sv_find_substr
    test    rax, rax
    jz      .chk_top_p
    mov     rdi, rax
    mov     rsi, r15
    call    sv_parse_f32_after_colon
    test    eax, eax
    jz      .chk_top_p
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jp      .err_bad_param          ; NaN
    jb      .err_bad_param          ; negative
    movss   [rbx + ConnMeta.temperature], xmm0
.chk_top_p:
    ; 3d. "top_p": 0 < f <= 1 (absent or null -> 1.0)
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_top_p]
    call    sv_find_substr
    test    rax, rax
    jz      .chk_seed
    mov     rdi, rax
    mov     rsi, r15
    call    sv_parse_f32_after_colon
    test    eax, eax
    jz      .chk_seed
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jp      .err_bad_param
    jbe     .err_bad_param          ; <= 0
    mov     eax, ERGO_F32_ONE
    movd    xmm1, eax
    ucomiss xmm0, xmm1
    ja      .err_bad_param          ; > 1
    movss   [rbx + ConnMeta.top_p], xmm0
.chk_seed:
    ; 3e. "seed": i64 (absent or null -> derived from req_id at admission)
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_seed]
    call    sv_find_substr
    test    rax, rax
    jz      .parse_tokens
    mov     rdi, rax
    mov     rsi, r15
    call    sv_parse_i64_after_colon
    test    eax, eax
    jz      .parse_tokens
    mov     [rbx + ConnMeta.seed], rdx
    mov     dword [rbx + ConnMeta.has_seed], 1

.parse_tokens:
    ; Destination tok_buf for this connection
    imul    rax, r12, (SV_MAX_TOTAL_TOKS * 4)
%ifdef MS_SPX_TP4
    mov     rbp, [sv_tok_bufs_ptr]
    add     rbp, rax
%else
    lea     rbp, [sv_tok_bufs + rax] ; rbp = u32* tok_buf
%endif

    ; 4a. Check "prompt_token_ids": [ ... ]
    mov     rdi, r13
    mov     esi, r14d
    lea     rdx, [s_key_ptids]
    call    sv_find_substr
    test    rax, rax
    jz      .err_bad_param          ; Ergo: prompt_token_ids required (no text fallback)

    mov     rcx, rax
.find_lbr:
    cmp     rcx, r15
    jae     .err_bad_param
    cmp     byte [rcx], '['
    je      .arr_start
    inc     rcx
    jmp     .find_lbr

.arr_start:
    inc     rcx
    xor     r8d, r8d                ; count = 0
.arr_lp:
    cmp     rcx, r15
    jae     .arr_done
    mov     al, [rcx]
    cmp     al, ']'
    je      .arr_done
    sub     al, '0'
    cmp     al, 9
    jbe     .arr_num
    inc     rcx
    jmp     .arr_lp
.arr_num:
    xor     edx, edx
.arr_dig:
    cmp     rcx, r15
    jae     .arr_st
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .arr_st
    imul    edx, edx, 10
    add     edx, eax
    inc     rcx
    jmp     .arr_dig
.arr_st:
%ifdef MS_SPX_TP4
    cmp     r8d, SV_MAX_PROMPT_TOKS
    jae     .err_prompt_limit
%else
    cmp     r8d, SV_MAX_PROMPT_TOKS
    jae     .arr_lp
%endif
    cmp     edx, MS_VOCAB
    jae     .err_bad_param          ; id outside the 262144 Ergo vocab -> 400
    mov     [rbp + r8*4], edx
    inc     r8d
    jmp     .arr_lp

.arr_done:
    test    r8d, r8d
    jz      .err_bad_param          ; empty prompt
    mov     [rbx + ConnMeta.prompt_len], r8d
    xor     eax, eax
    ; (Muse ASCII->tiktoken "prompt"/"content" fallback removed for Ergo.)

.ret:
%ifdef MS_SPX_TP4
    mov     edx, [rbx + ConnMeta.prompt_len]
    add     edx, [rbx + ConnMeta.max_tokens]
    cmp     edx, SV_MAX_TOTAL_TOKS
    jbe     .parse_return
    mov     eax, -4
    jmp     .parse_return
.err_output_limit:
    mov     eax, -2
    jmp     .parse_return
.err_prompt_limit:
    mov     eax, -3
    jmp     .parse_return
.err_bad_param:
    mov     eax, -1                 ; -> 400 bad json body
.parse_return:
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; sv_poll_epoll(edi = timeout_ms)
; Accepts new TCP connections and reads incoming HTTP requests.
; Immediately serves GET /health and POST /shutdown.
; Queues POST /v1/completions and POST /v1/chat/completions into scheduler.
; ============================================================================
sv_poll_epoll:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; timeout_ms
    mov     edi, [sv_epfd]
    lea     rsi, [sv_epoll_ev]
    mov     edx, SV_MAX_CONNS
    mov     ecx, r12d
    call    plasm_sys_epoll_wait
    cmp     rax, 0
    jle     .ret
    mov     r13d, eax               ; n_events
    xor     r14d, r14d              ; ev_i = 0..n_events-1

.ev_lp:
    cmp     r14d, r13d
    jge     .ret
    ; Packed epoll_event: 12 bytes [0..3]=events, [4..11]=data (u64)
    imul    eax, r14d, 12
    lea     r8, [sv_epoll_ev + rax]
    mov     r15, [r8 + 4]           ; data: 0xFFFFFFFF = listen_fd, else conn_idx
    cmp     r15d, 0xFFFFFFFF
    je      .do_accept

    ; Client socket readable: r15d = conn_idx
    imul    rax, r15, ConnMeta_size
    lea     rbx, [sv_conns + rax]
    mov     eax, [rbx + ConnMeta.state]
    cmp     eax, CONN_READING
    je      .ev_reading
    cmp     eax, CONN_QUEUED
    je      .ev_hup_chk
    cmp     eax, CONN_CB_ACTIVE
    jne     .ev_next
.ev_hup_chk:
    ; Client hung up while its request is queued or running: mark it; the CB
    ; loop (sv_cb_reap_cancelled) cancels the slot at the top of its next step.
    test    dword [r8], (EPOLLRDHUP | EPOLLHUP | EPOLLERR)
    jz      .ev_next
    mov     dword [rbx + ConnMeta.cancel], 1
    mov     edi, [sv_epfd]
    mov     esi, EPOLL_CTL_DEL      ; level-triggered: stop repeats until close
    mov     edx, [rbx + ConnMeta.fd]
    xor     ecx, ecx
    call    plasm_sys_epoll_ctl
    jmp     .ev_next
.ev_reading:

    imul    rax, r15, SV_RX_BUF_SZ
%ifdef MS_SPX_TP4
    mov     rbp, [sv_rx_bufs_ptr]
    add     rbp, rax
%else
    lea     rbp, [sv_rx_bufs + rax]
%endif

.rd_lp:
    mov     ecx, [rbx + ConnMeta.rx_len]
    mov     edx, (SV_RX_BUF_SZ - 1)
    sub     edx, ecx
    jle     .rd_check
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [rbp + rcx]
    call    plasm_sys_read
    cmp     rax, 0
    jg      .rd_got
    cmp     rax, -EAGAIN
    je      .rd_check
    cmp     rax, -EINTR
    je      .rd_lp
    ; EOF or error
    cmp     rax, 0
    je      .rd_check
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next
.rd_got:
    add     [rbx + ConnMeta.rx_len], eax
    jmp     .rd_lp

.rd_check:
    mov     ecx, [rbx + ConnMeta.rx_len]
    mov     byte [rbp + rcx], 0
    cmp     dword [rbx + ConnMeta.body_off], 0
    jne     .chk_body_done
    mov     rdi, rbp
    mov     esi, ecx
    call    sv_find_crlfcrlf
%ifdef MS_SPX_TP4
    test    eax, eax
    jnz     .headers_complete
    cmp     dword [rbx + ConnMeta.rx_len], SV_RX_BUF_SZ - 1
    jae     .err_rx_too_large
    jmp     .ev_next
.headers_complete:
%else
    test    eax, eax
    jz      .ev_next                ; wait for more headers
%endif
    mov     [rbx + ConnMeta.body_off], eax
    mov     rdi, rbp
    mov     esi, eax
    call    sv_parse_content_length
    mov     [rbx + ConnMeta.content_len], eax

.chk_body_done:
    mov     eax, [rbx + ConnMeta.body_off]
    add     eax, [rbx + ConnMeta.content_len]
%ifdef MS_SPX_TP4
    cmp     eax, SV_RX_BUF_SZ - 1
    ja      .err_rx_too_large
%endif
    cmp     [rbx + ConnMeta.rx_len], eax
    jb      .ev_next                ; wait for rest of body

    ; Complete HTTP request received! Route it:
    ; 1. GET /health
    mov     rdi, rbp
    lea     rsi, [s_route_health]
    call    sv_startswith
    test    eax, eax
    jz      .chk_shutdown
    mov     edi, [rbx + ConnMeta.fd]
    call    sv_send_health
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.chk_shutdown:
    ; 2. GET /v1/models
    mov     rdi, rbp
    lea     rsi, [s_route_models]
    call    sv_startswith
    test    eax, eax
    jz      .chk_model_info
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [s_http_v1_models]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.chk_model_info:
    ; 3. GET /get_model_info
    mov     rdi, rbp
    lea     rsi, [s_route_model_info]
    call    sv_startswith
    test    eax, eax
    jz      .chk_flush
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [s_http_model_info]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.chk_flush:
    ; 4. POST /flush_cache -> reset RadixTree + KvPools + Scheduler + live KV mirror
    mov     rdi, rbp
    lea     rsi, [s_route_flush]
    call    sv_startswith
    test    eax, eax
    jz      .chk_shutdown_real
    ; Polling can also happen inside a running batch or legacy decode.
    ; A legacy request remains queued throughout its private decode loop.
    ; A disconnected client can leave a stale scheduler count. Check
    ; connection ownership, including requests still waiting for pages.
    cmp     dword [sv_cb_active_cnt], 0
    jne     .flush_busy
    lea     rdx, [sv_conns]
    mov     ecx, SV_MAX_CONNS
.flush_scan:
    cmp     dword [rdx + ConnMeta.state], CONN_QUEUED
    je      .flush_busy
    cmp     dword [rdx + ConnMeta.state], CONN_CB_ACTIVE
    je      .flush_busy
    add     rdx, ConnMeta_size
    dec     ecx
    jnz     .flush_scan
    call    sv_reset_cache
    lea     rsi, [s_http_flush_ok]
    jmp     .flush_reply
.flush_busy:
    lea     rsi, [s_http_flush_busy]
.flush_reply:
    mov     edi, [rbx + ConnMeta.fd]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.chk_shutdown_real:
    ; 5. POST /shutdown
    mov     rdi, rbp
    lea     rsi, [s_route_shutdown]
    call    sv_startswith
    test    eax, eax
    jz      .chk_chat
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [s_http_shutdown_ok]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    mov     dword [sv_stop_flag], 1
    jmp     .ev_next

.chk_chat:
    mov     rdi, rbp
    lea     rsi, [s_route_chat]
    call    sv_startswith
    test    eax, eax
    jz      .chk_comp
    mov     dword [rbx + ConnMeta.is_chat], 1
    jmp     .queue_req

.chk_comp:
    mov     rdi, rbp
    lea     rsi, [s_route_comp]
    call    sv_startswith
    test    eax, eax
    jz      .send_404
    mov     dword [rbx + ConnMeta.is_chat], 0

.queue_req:
    mov     edi, r15d
    call    sv_parse_request_json
%ifdef MS_SPX_TP4
    cmp     eax, -2
    je      .err_output_limit
    cmp     eax, -3
    je      .err_prompt_limit
    cmp     eax, -4
    je      .err_total_limit
%endif
    test    eax, eax
    js      .send_400

    ; Assign monotonic req_id + arrival timestamp
    mov     rax, [sv_req_counter]
    inc     rax
    mov     [sv_req_counter], rax
    mov     [rbx + ConnMeta.req_id], rax
    call    sv_now_ns
    mov     [rbx + ConnMeta.t_start_ns], rax

    ; Defer sched_submit_req to main_lp (c=1 fast path -> sv_sched; c>=2 -> sv_cb_sched)
    mov     dword [rbx + ConnMeta.sched_slot], -1
    mov     dword [rbx + ConnMeta.state], CONN_QUEUED
    ; While queued/running, watch only hang-ups (EPOLLRDHUP; EPOLLHUP and
    ; EPOLLERR are implicit) so pipelined bytes cannot busy-spin the loop and
    ; a client disconnect cancels the request (ConnMeta.cancel).
    sub     rsp, 16
    mov     dword [rsp], EPOLLRDHUP
    mov     [rsp + 4], r15
    mov     edi, [sv_epfd]
    mov     esi, EPOLL_CTL_MOD
    mov     edx, [rbx + ConnMeta.fd]
    mov     rcx, rsp
    call    plasm_sys_epoll_ctl
    add     rsp, 16
    jmp     .ev_next

%ifdef MS_SPX_TP4
.err_rx_too_large:
    lea     rsi, [s_err_rx_too_large]
    jmp     .err_send
.err_output_limit:
    lea     rsi, [s_err_output_limit]
    jmp     .err_send
.err_prompt_limit:
    lea     rsi, [s_err_prompt_limit]
    jmp     .err_send
.err_total_limit:
    lea     rsi, [s_err_total_limit]
    jmp     .err_send
.err_send:
    mov     edi, [rbx + ConnMeta.fd]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next
%endif
.send_400:
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [s_http_400]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.send_404:
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [s_http_404]
    call    sv_write_cstr
    mov     edi, r15d
    call    sv_close_conn
    jmp     .ev_next

.do_accept:
    ; Drain all pending incoming TCP connections
.acc_lp:
    mov     edi, [sv_listen_fd]
    xor     esi, esi
    xor     edx, edx
    mov     ecx, (SOCK_NONBLOCK | SOCK_CLOEXEC)
    call    plasm_sys_accept4
    cmp     rax, 0
    jl      .ev_next
    mov     ebp, eax                ; client_fd

    ; Set TCP_NODELAY=1 immediately to eliminate Nagle delayed-ACK SSE stalls
    sub     rsp, 16
    mov     dword [rsp], 1
    mov     edi, ebp
    mov     esi, IPPROTO_TCP
    mov     edx, TCP_NODELAY
    mov     rcx, rsp
    mov     r8d, 4
    call    plasm_sys_setsockopt
    add     rsp, 16

    ; Find free ConnMeta slot
    xor     ecx, ecx
.find_slot:
    cmp     ecx, SV_MAX_CONNS
    jge     .slot_full
    imul    rax, rcx, ConnMeta_size
    cmp     dword [sv_conns + rax + ConnMeta.state], CONN_FREE
    je      .got_slot
    inc     ecx
    jmp     .find_slot
.slot_full:
    mov     edi, ebp
    call    plasm_sys_close
    jmp     .acc_lp

.got_slot:
    imul    rax, rcx, ConnMeta_size
    lea     rbx, [sv_conns + rax]
    mov     [rbx + ConnMeta.fd], ebp
    mov     dword [rbx + ConnMeta.state], CONN_READING
    mov     dword [rbx + ConnMeta.rx_len], 0
    mov     dword [rbx + ConnMeta.body_off], 0
    mov     dword [rbx + ConnMeta.content_len], 0
    mov     dword [rbx + ConnMeta.sched_slot], -1
    mov     dword [rbx + ConnMeta.cancel], 0

    ; Register client_fd in epoll with data = conn_idx
    sub     rsp, 16
    mov     dword [rsp], EPOLLIN
    mov     [rsp + 4], rcx
    mov     edi, [sv_epfd]
    mov     esi, EPOLL_CTL_ADD
    mov     edx, ebp
    mov     rcx, rsp
    call    plasm_sys_epoll_ctl
    add     rsp, 16
    jmp     .acc_lp

.ev_next:
    inc     r14d
    jmp     .ev_lp

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef ERGO_SERVE_MUSE_LEGACY      ; Muse c=1 fast path + GPU FSM (needs muse_main symbols)
; ============================================================================
; sv_execute_request(edi = conn_idx)
; Runs real live 816B-A42B prefill (with RadixAttention prefix cache skip!)
; + DFlash2 B=8 speculative decode (or B=1 in-kernel FSM decode) + HTTP/SSE!
; ============================================================================
sv_execute_request:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                 ; [rsp+0]=skip_toks, [rsp+4]=emitted, [rsp+8]=eos_hit, [rsp+12]=conn_idx, [rsp+16]=ttft_ns, [rsp+24]=used_b8, [rsp+32]=tx_ptr, [rsp+44]=verify_steps

    mov     [rsp + 12], edi         ; conn_idx
    mov     dword [rsp + 44], 0     ; verify_steps = 0
    mov     r15d, edi
    imul    rax, r15, ConnMeta_size
    lea     rbx, [sv_conns + rax]   ; rbx = ConnMeta*

    imul    rax, r15, (SV_MAX_TOTAL_TOKS * 4)
%ifdef MS_SPX_TP4
    mov     rbp, [sv_tok_bufs_ptr]
    add     rbp, rax
%else
    lea     rbp, [sv_tok_bufs + rax] ; rbp = u32* tok_buf
%endif

    ; 0. Submit to c=1 scheduler (sv_sched) if not yet submitted
    cmp     dword [rbx + ConnMeta.sched_slot], 0
    jge     .c1_sub_ok
    lea     rdi, [sv_sched]
    mov     rsi, [rbx + ConnMeta.req_id]
    mov     rdx, rbp
    mov     ecx, [rbx + ConnMeta.prompt_len]
    mov     r8d, [rbx + ConnMeta.max_tokens]
    mov     r9d, 8
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .c1_sub_go
    mov     r9d, 1
.c1_sub_go:
    call    sched_submit_req
    test    eax, eax
    js      .req_abort
    mov     [rbx + ConnMeta.sched_slot], eax
.c1_sub_ok:

    ; 1. Drive scheduler batch admission -> runs radix_match_prefix & pins Radix path!
    lea     rdi, [sv_sched]
    lea     rsi, [sv_batch]
    call    sched_build_batch

    ; Read matched RadixAttention pages from SchedReq.radix_hit_pages
    mov     eax, [rbx + ConnMeta.sched_slot]
    imul    rax, rax, SchedReq_size
    lea     r8, [sv_sched_reqs + rax]
    mov     ecx, [r8 + SchedReq.radix_hit_pages]
    shl     ecx, KV_PAGE_SHIFT      ; radix_hit_toks = radix_hit_pages * 16
    mov     [rbx + ConnMeta.radix_hit_toks], ecx

    ; 2. Compute live GPU KV cache prefix match (longest common prefix with sv_live_kv_toks)
    xor     r9d, r9d
    mov     r10d, [sv_live_kv_len]
    mov     r11d, [rbx + ConnMeta.prompt_len]
    cmp     r10d, r11d
    jle     .lcp_lp
    mov     r10d, r11d
.lcp_lp:
    cmp     r9d, r10d
    jge     .lcp_done
    mov     eax, [rbp + r9*4]
    cmp     eax, [sv_live_kv_toks + r9*4]
    jne     .lcp_done
    inc     r9d
    jmp     .lcp_lp
.lcp_done:
    ; skip_toks = min(radix_hit_toks, live_match_toks, prompt_len - 1)
    mov     eax, ecx                ; radix_hit_toks
    cmp     eax, r9d
    jle     .sk_min1
    mov     eax, r9d
.sk_min1:
    mov     edx, [rbx + ConnMeta.prompt_len]
    dec     edx
    cmp     eax, edx
    jle     .sk_min2
    mov     eax, edx
.sk_min2:
    test    eax, eax
    jns     .sk_ok
    xor     eax, eax
.sk_ok:
    mov     [rsp + 0], eax          ; skip_toks

    ; 3. If streaming, send HTTP 200 text/event-stream headers immediately!
    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .no_sse_hdr
    lea     rdi, [sv_hdr_buf]
    lea     rsi, [s_sse_hdr1]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_sse_hdr2]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .sh_f
    lea     rsi, [s_true]
    jmp     .sh_w
.sh_f:
    lea     rsi, [s_false]
.sh_w:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_http_hdr_end]
    call    sv_append_str
    lea     rsi, [sv_hdr_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
.no_sse_hdr:

    ; 4. Clean Lamport inbox + IB parity reset before prefill
    mov     dword [rsp + 24], 0     ; used_b8_prefill = 0
    call    muse_serve_reset_lamport

    ; 5. Prefill remaining prompt tokens p = skip_toks .. prompt_len - 1
    ; Fast B=8 Warm-Tail Path: when DFlash2 is active, non-FSM, skip_toks > 0, and
    ; prompt_len >= 8, clamp skip_toks <= prompt_len - 8. If exactly 8 tokens remain,
    ; run single B=8 muse_forward_b8 ; otherwise run chunked causal prefill!
    mov     r12d, [rsp + 0]         ; p = skip_toks
    mov     r14d, [rbx + ConnMeta.prompt_len]
    xor     r13d, r13d              ; last_pred
    cmp     qword [g_dflash2_dir], 0
    je      .pf_chunked
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    jne     .pf_chunked
    cmp     r14d, 8
    jl      .pf_chunked

    lea     eax, [r14d - 8]         ; b8_start = prompt_len - 8
    cmp     r12d, eax
    jle     .pf_chk_b8_exact
    mov     r12d, eax
    mov     [rsp + 0], r12d         ; update skip_toks = prompt_len - 8
.pf_chk_b8_exact:
    test    r12d, r12d
    jz      .pf_chunked
    cmp     r12d, eax
    jne     .pf_chunked

.pf_do_b8_tail:
    ; Reset Lamport state before B=8 tail pass
    call    muse_serve_reset_lamport
    lea     rdi, [rbp + r12*4]      ; &tok_buf[prompt_len - 8]
    mov     esi, r12d               ; base_pos = prompt_len - 8
    lea     rdx, [sv_target_preds]
    call    muse_forward_b8
    test    eax, eax
    js      .req_gpu_fault
    mov     r13d, [sv_target_preds + 7*4] ; exact tok[0] predicted from pos = prompt_len - 1!
    mov     r12d, r14d              ; pos = prompt_len
    mov     dword [rsp + 24], 1     ; used_b8_prefill = 1 (Lamport + IB step already in lockstep!)
    jmp     .tok0_ready

.pf_chunked:
    ; Inform prefill engine of current c=1 DFlash2 committed_pos for exact tail tap sync
    mov     edi, [sv_c1_df_committed_pos]
    call    muse_prefill_set_df_committed_pos
    ; Chunked Causal Prefill (M_CHUNK=4096, 62 layers, 8x gfx1250 TP8/EP8 + 2048-tok DFlash2 ring!)
    mov     rdi, rbp                ; tok_buf (pos 0)
    mov     esi, r12d               ; start_pos = skip_toks
    mov     edx, r14d
    sub     edx, r12d               ; count = prompt_len - skip_toks
    mov     ecx, [rbx + ConnMeta.is_fsm]
    call    muse_prefill_chunked_816b
    test    eax, eax
    js      .req_gpu_fault
    mov     r13d, eax               ; tok[0]
    mov     r12d, r14d              ; pos = prompt_len
    jmp     .pf_done

.pf_done:
    ; If FSM mode enabled & kernel ready, re-run argmax on GPU with FSM bitmask for tok[0]!
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .tok0_ready
    cmp     dword [sv_fsm_ready], 0
    je      .tok0_ready
    xor     edi, edi                ; step 0 -> '{'
    mov     esi, [rbx + ConnMeta.max_tokens]
    call    sv_run_fsm_argmax
    mov     r13d, eax

.tok0_ready:
    ; Measure time to first token
    call    sv_now_ns
    sub     rax, [rbx + ConnMeta.t_start_ns]
    mov     [rsp + 16], rax         ; ttft_ns

    ; Emit tok[0] = r13d
    mov     [sv_out_toks], r13d
    mov     eax, [rbx + ConnMeta.prompt_len]
    mov     [rbp + rax*4], r13d
    mov     dword [rsp + 4], 1      ; emitted = 1
    mov     dword [rsp + 8], 0      ; eos_hit = 0
    cmp     dword [rbx + ConnMeta.ignore_eos], 0
    jne     .t0_emit
    cmp     r13d, MS_EOS_ID
    je      .t0_stop
    cmp     r13d, SV_EOT_ID
    jne     .t0_emit
.t0_stop:
    mov     dword [rsp + 8], 1
.t0_emit:
    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .after_t0
    mov     rdi, rbx
    mov     esi, r13d
    call    sv_send_sse_chunk

.after_t0:
    ; Mark prefill complete in scheduler (multi-chunk Radix commit for prompt_len > 1024!)
.sc_pf_lp:
    mov     eax, [rbx + ConnMeta.sched_slot]
    imul    rax, rax, SchedReq_size
    lea     r8, [sv_sched_reqs + rax]
    cmp     dword [r8 + SchedReq.state], REQ_STATE_PREFILLING
    jne     .sc_pf_done
    mov     edx, [r8 + SchedReq.pending_toks]
    test    edx, edx
    jg      .sc_pf_step
    lea     rdi, [sv_sched]
    lea     rsi, [sv_batch]
    call    sched_build_batch
    mov     eax, [rbx + ConnMeta.sched_slot]
    imul    rax, rax, SchedReq_size
    lea     r8, [sv_sched_reqs + rax]
    mov     edx, [r8 + SchedReq.pending_toks]
    test    edx, edx
    jle     .sc_pf_done
.sc_pf_step:
    lea     rdi, [sv_sched]
    mov     esi, [rbx + ConnMeta.sched_slot]
    xor     ecx, ecx
    call    sched_step_complete
    jmp     .sc_pf_lp
.sc_pf_done:

    ; Check if already done (max_tokens == 1 or EOS)
    cmp     dword [rsp + 8], 0
    jne     .gen_done
    mov     eax, [rsp + 4]
    cmp     eax, [rbx + ConnMeta.max_tokens]
    jge     .gen_done

    ; r12d = pos (prompt_len), r13d = cur_tok (tok[0])
    ; Branch: FSM constrained (B=1) vs DFlash2 B=8 speculative vs B=1 unconstrained
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    jne     .b1_decode_lp
    cmp     qword [g_dflash2_dir], 0
    je      .b1_decode_lp

    ; --- 6a. DFlash2 B=8 Speculative Decode Loop ---
    ; Reset ALL 4 Lamport rings + indices + g_b8_ib_step = 0 unless B=8 warm-tail already did!
    cmp     dword [rsp + 24], 0
    jne     .df_lp
    call    muse_serve_reset_lamport

.df_lp:
    cmp     dword [sv_stop_flag], 0
    jne     .gen_done
    mov     eax, [rsp + 4]
    cmp     eax, [rbx + ConnMeta.max_tokens]
    jge     .gen_done

    ; Non-blocking epoll poll so concurrent clients can connect & /health responds!
    xor     edi, edi
    call    sv_poll_epoll
    cmp     dword [sv_stop_flag], 0
    jne     .gen_done

    ; Draft B=8 tokens
    PROF_STEP
    PROF_PHASE PROF_PH_DRAFT
    mov     edi, r13d
    mov     esi, r12d
    lea     rdx, [sv_draft_ids]
    call    df_draft_b8
    test    rax, rax
    js      .req_gpu_fault
    mov     [sv_c1_df_committed_pos], r12d

    ; Verify B=8 tokens on 816B target model
    lea     rdi, [sv_draft_ids]
    mov     esi, r12d
    lea     rdx, [sv_target_preds]
    call    muse_forward_b8
    test    eax, eax
    js      .req_gpu_fault
    inc     dword [rsp + 44]        ; verify_steps++

    ; Greedy verify: accept k=0..6 while target_preds[k] == draft_ids[k+1]
    xor     ecx, ecx
    lea     r8, [sv_target_preds]
    lea     r9, [sv_draft_ids]
.ver_lp:
    cmp     ecx, 7
    jge     .ver_done
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rcx*4 + 4]
    jne     .ver_done
    inc     ecx
    jmp     .ver_lp

.ver_done:
    mov     r14d, ecx               ; accepted (0..7)
    lea     rax, [sv_tx_buf]
    mov     [rsp + 32], rax         ; batch all accepted SSE chunks into 1 write syscall!
    xor     r15d, r15d              ; k = 0..accepted
.emit_lp:
    cmp     r15d, r14d
    jg      .emit_done
    mov     edx, [rsp + 4]
    cmp     edx, [rbx + ConnMeta.max_tokens]
    jge     .emit_done

    lea     r8, [sv_target_preds]
    mov     eax, [r8 + r15*4]
    mov     [sv_out_toks + rdx*4], eax
    mov     ecx, [rbx + ConnMeta.prompt_len]
    add     ecx, edx
    mov     [rbp + rcx*4], eax
    inc     edx
    mov     [rsp + 4], edx

    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .emit_chk_eos
    mov     [rsp + 40], eax
    mov     rdi, [rsp + 32]
    mov     rsi, rbx
    mov     edx, eax
    call    sv_fmt_sse_chunk
    mov     [rsp + 32], rax
    mov     eax, [rsp + 40]
.emit_chk_eos:
    cmp     dword [rbx + ConnMeta.ignore_eos], 0
    jne     .emit_next
    cmp     eax, MS_EOS_ID
    je      .emit_stop
    cmp     eax, SV_EOT_ID
    jne     .emit_next
.emit_stop:
    mov     dword [rsp + 8], 1
    jmp     .emit_done
.emit_next:
    inc     r15d
    jmp     .emit_lp

.emit_done:
    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .emit_flushed
    lea     rsi, [sv_tx_buf]
    mov     rdx, [rsp + 32]
    sub     rdx, rsi
    jle     .emit_flushed
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
.emit_flushed:
    lea     eax, [r14d + 1]
    add     r12d, eax               ; pos += accepted + 1
    lea     r8, [sv_target_preds]
    mov     r13d, [r8 + r14*4]      ; cur_tok = target_preds[accepted]
    cmp     dword [rsp + 8], 0
    jne     .gen_done
    jmp     .df_lp

    ; --- 6b. B=1 Decode Loop (used for FSM constrained or non-DFlash2) ---
.b1_decode_lp:
    cmp     dword [sv_stop_flag], 0
    jne     .gen_done
    mov     eax, [rsp + 4]
    cmp     eax, [rbx + ConnMeta.max_tokens]
    jge     .gen_done

    mov     edi, r13d
    mov     esi, r12d
    call    muse_forward_token
    test    eax, eax
    js      .req_gpu_fault
    inc     dword [rsp + 44]        ; verify_steps++
    mov     r13d, eax

    ; Apply in-kernel GPU FSM bitmask if enabled!
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .b1_emit
    cmp     dword [sv_fsm_ready], 0
    je      .b1_emit
    mov     edi, [rsp + 4]          ; step_idx
    mov     esi, [rbx + ConnMeta.max_tokens]
    call    sv_run_fsm_argmax
    mov     r13d, eax

.b1_emit:
    mov     edx, [rsp + 4]
    mov     [sv_out_toks + rdx*4], r13d
    mov     ecx, [rbx + ConnMeta.prompt_len]
    add     ecx, edx
    mov     [rbp + rcx*4], r13d
    inc     edx
    mov     [rsp + 4], edx
    inc     r12d

    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .b1_chk_eos
    mov     rdi, rbx
    mov     esi, r13d
    call    sv_send_sse_chunk
.b1_chk_eos:
    cmp     dword [rbx + ConnMeta.ignore_eos], 0
    jne     .b1_decode_lp
    cmp     r13d, MS_EOS_ID
    je      .b1_stop
    cmp     r13d, SV_EOT_ID
    jne     .b1_decode_lp
.b1_stop:
    mov     dword [rsp + 8], 1

.gen_done:
    ; 7. Update live GPU KV cache mirror (prompt + generated tokens)
    mov     ecx, [rbx + ConnMeta.prompt_len]
    add     ecx, [rsp + 4]
    cmp     ecx, SV_MAX_TOTAL_TOKS
    jle     .kv_cp
    mov     ecx, SV_MAX_TOTAL_TOKS
.kv_cp:
    mov     [sv_live_kv_len], ecx
    lea     rdi, [sv_live_kv_toks]
    mov     rsi, rbp
    rep     movsd

    ; Commit finished request to scheduler & RadixTree, then reap slot
    lea     rdi, [sv_sched]
    mov     esi, [rbx + ConnMeta.sched_slot]
    mov     edx, [rsp + 4]
    mov     ecx, 1                  ; is_eos = 1 (finish & commit all full 16-tok pages)
    call    sched_step_complete
    lea     rdi, [sv_sched]
    mov     esi, [rbx + ConnMeta.sched_slot]
    call    sched_reap_finished

    ; Mirror c=1 prompt prefix into sv_cb_radix + cb_kv_pool + cb_df_kv_base
    ; so an immediate c=4..64 wave gets full RadixAttention hit + warm DFlash2 AL!
    mov     rdi, rbp                ; tok_buf
    mov     esi, [rbx + ConnMeta.prompt_len]
    call    sv_cb_mirror_c1_prefix

    ; 8. Finish HTTP response (SSE final chunk + [DONE], OR full JSON body)
    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .send_non_stream

    ; Final SSE chunk with finish_reason + usage
    lea     rdi, [sv_tx_buf]
    lea     rsi, [s_sse_chat_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [rbx + ConnMeta.req_id]
    call    sv_append_u64
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .sf_comp
    lea     rsi, [s_sse_fin_chat_p2]
    jmp     .sf_p2
.sf_comp:
    lea     rsi, [s_sse_fin_comp_p2]
.sf_p2:
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rsp + 8], 0
    je      .sf_len
    lea     rsi, [s_stop]
    jmp     .sf_fr
.sf_len:
    lea     rsi, [s_length]
.sf_fr:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_fin_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p2]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 4]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    add     esi, [rsp + 4]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p4]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p5]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 0]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p6]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .sf_ff
    lea     rsi, [s_true]
    jmp     .sf_fw
.sf_ff:
    lea     rsi, [s_false]
.sf_fw:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_usage_p7]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 44]         ; verify_steps
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_sse_fin_end]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_done]
    call    sv_append_str

    lea     rsi, [sv_tx_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
    jmp     .log_and_close

.send_non_stream:
    lea     rdi, [sv_tx_buf]
    lea     rsi, [s_resp_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [rbx + ConnMeta.req_id]
    call    sv_append_u64
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .ns_comp
    lea     rsi, [s_resp_chat_p2]
    jmp     .ns_p2
.ns_comp:
    lea     rsi, [s_resp_comp_p2]
.ns_p2:
    call    sv_append_str

    ; Append text content for all emitted tokens
    xor     r12d, r12d
    mov     r14d, [rsp + 4]
.ns_txt_lp:
    cmp     r12d, r14d
    jge     .ns_txt_done
    mov     rdi, rax
    mov     esi, [sv_out_toks + r12*4]
    mov     edx, [rbx + ConnMeta.is_fsm]
    call    sv_append_tok_text
    inc     r12d
    jmp     .ns_txt_lp
.ns_txt_done:
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .ns_comp3
    lea     rsi, [s_resp_chat_p3]
    jmp     .ns_p3
.ns_comp3:
    lea     rsi, [s_resp_comp_p3]
.ns_p3:
    call    sv_append_str

    ; Append "token_ids": [id0, id1, ...]
    xor     r12d, r12d
.ns_id_lp:
    cmp     r12d, r14d
    jge     .ns_id_done
    test    r12d, r12d
    jz      .ns_id_nocomma
    mov     byte [rax], ','
    inc     rax
.ns_id_nocomma:
    mov     rdi, rax
    mov     esi, [sv_out_toks + r12*4]
    call    sv_append_u64
    inc     r12d
    jmp     .ns_id_lp
.ns_id_done:
    mov     rdi, rax
    lea     rsi, [s_resp_p4]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rsp + 8], 0
    je      .ns_len
    lea     rsi, [s_stop]
    jmp     .ns_fr
.ns_len:
    lea     rsi, [s_length]
.ns_fr:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_fin_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p2]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 4]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    add     esi, [rsp + 4]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p4]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p5]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 0]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p6]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .ns_ff
    lea     rsi, [s_true]
    jmp     .ns_fw
.ns_ff:
    lea     rsi, [s_false]
.ns_fw:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_usage_p7]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rsp + 44]         ; verify_steps
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_json_fin_end]
    call    sv_append_str

    lea     rsi, [sv_tx_buf]
    mov     r12, rax
    sub     r12, rsi                ; body_len

    lea     rdi, [sv_hdr_buf]
    lea     rsi, [s_http_200_json]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, r12
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_http_hdr_end]
    call    sv_append_str

    lea     rsi, [sv_hdr_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all

    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [sv_tx_buf]
    mov     rdx, r12
    call    plasm_http_write_all

.log_and_close:
    ; Log request summary to stdout
    lea     rdi, [m_sv_req_log]
    call    muse_print_str
    mov     rdi, [rbx + ConnMeta.req_id]
    call    muse_print_dec
    lea     rdi, [m_sv_req_plen]
    call    muse_print_str
    mov     edi, [rbx + ConnMeta.prompt_len]
    call    muse_print_dec
    lea     rdi, [m_sv_req_rhit]
    call    muse_print_str
    mov     edi, [rbx + ConnMeta.radix_hit_toks]
    call    muse_print_dec
    lea     rdi, [m_sv_req_skip]
    call    muse_print_str
    mov     edi, [rsp + 0]
    call    muse_print_dec
    lea     rdi, [m_sv_req_gen]
    call    muse_print_str
    mov     edi, [rsp + 4]
    call    muse_print_dec
    lea     rdi, [m_sv_req_fsm]
    call    muse_print_str
    mov     edi, [rbx + ConnMeta.is_fsm]
    call    muse_print_dec
    lea     rdi, [m_sv_req_ttft]
    call    muse_print_str
    mov     rax, [rsp + 16]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_sv_nl]
    call    muse_print_str
    jmp     .req_abort              ; normal close after a successful response

.req_gpu_fault:
    mov     dword [sv_gpu_fault], 1
.req_abort:
    mov     edi, [rsp + 12]
    call    sv_close_conn

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; ERGO_SERVE_MUSE_LEGACY

; ============================================================================
; Continuous Batching Engine (c = 2..64) — True Parallel Ragged Prefill +
; Batched DFlash2 Verify/Draft on 8x gfx1250 (muse_batch_816b.o + scheduler.o)
; ============================================================================

; sv_cb_admit_queued -> eax = number of newly admitted connections
; Strict FCFS admission by ConnMeta.req_id with KV page-reservation admission
; control: stops at the oldest queued request if its page reservation doesn't
; fit (zero starvation tails on 8k c=64 and fair c=128 queueing!).
sv_cb_admit_queued:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=last_node (u32), [rsp+4]=req_pages (u32)
    xor     r14d, r14d              ; admitted count

.fcfs_lp:
    ; Find CONN_QUEUED connection with smallest ConnMeta.req_id (strict FCFS)
    mov     ebx, -1                 ; best_conn = -1
    mov     r12, -1                 ; best_req_id = UINT64_MAX
    xor     ecx, ecx
.find_oldest:
    cmp     ecx, SV_MAX_CONNS
    jge     .oldest_found
    imul    rax, rcx, ConnMeta_size
    cmp     dword [sv_conns + rax + ConnMeta.state], CONN_QUEUED
    jne     .find_oldest_next
    mov     rdx, [sv_conns + rax + ConnMeta.req_id]
    cmp     rdx, r12
    jae     .find_oldest_next
    mov     r12, rdx
    mov     ebx, ecx
.find_oldest_next:
    inc     ecx
    jmp     .find_oldest

.oldest_found:
    test    ebx, ebx
    js      .done
    imul    rax, rbx, ConnMeta_size
    lea     rbp, [sv_conns + rax]

    ; Compute unshared KV pages needed: probe sv_cb_radix so shared-prefix warm waves
    ; only reserve their unshared tail + decode pages, while distinct prompts reserve full!
    imul    rax, rbx, (SV_MAX_TOTAL_TOKS * 4)
%ifdef MS_SPX_TP4
    mov     r15, [sv_tok_bufs_ptr]
    add     r15, rax
%else
    lea     r15, [sv_tok_bufs + rax]
%endif
    xor     eax, eax                ; hit_pages = 0
    mov     edx, [rbp + ConnMeta.prompt_len]
    cmp     edx, KV_PAGE_SIZE
    jbe     .calc_pages
    dec     edx
    mov     dword [rsp + 0], RADIX_NULL
    lea     rdi, [sv_cb_radix]
    mov     rsi, r15
%ifdef MS_SPX_TP4
    mov     rcx, [sv_cb_tmp_full_p]
    mov     r8,  [sv_cb_tmp_swa_p]
%else
    lea     rcx, [sv_cb_tmp_full]
    lea     r8,  [sv_cb_tmp_swa]
%endif
    lea     r9,  [rsp + 0]
    call    radix_match_prefix_swa
.calc_pages:
    shl     eax, KV_PAGE_SHIFT      ; hit_toks
    mov     ecx, [rbp + ConnMeta.prompt_len]
    sub     ecx, eax                ; unshared prompt tokens
    jns     .unsh_ok
    xor     ecx, ecx
.unsh_ok:
    add     ecx, [rbp + ConnMeta.max_tokens]
    add     ecx, 31
    shr     ecx, KV_PAGE_SHIFT      ; req_pages = ceil((unshared_prompt + max_tokens + 16) / 16)
    test    ecx, ecx
    jnz     .rp_ok
    mov     ecx, 1
.rp_ok:
    mov     [rsp + 4], ecx          ; save req_pages

    ; Always allow at least 1 active request; otherwise enforce strict FCFS page budget!
    cmp     dword [sv_cb_active_cnt], 0
    je      .admit_go
    mov     eax, [sv_cb_reserved_pages]
    add     eax, ecx
    cmp     eax, (SV_CB_KV_POOL_PAGES - SV_CB_ADMIT_HEADROOM)
    ja      .done                   ; head-of-line blocked: stop so newer reqs cannot starve oldest!

.admit_go:
    ; Submit to sv_cb_sched
    lea     rdi, [sv_cb_sched]
    mov     rsi, [rbp + ConnMeta.req_id]
    mov     rdx, r15
    mov     ecx, [rbp + ConnMeta.prompt_len]
    mov     r8d, [rbp + ConnMeta.max_tokens]
    mov     r9d, [g_draft_len]      ; verify rows = K + 1 (1 without a drafter)
    cmp     qword [g_dflash2_dir], 0
    jne     .chk_fsm
    mov     r9d, 1
.chk_fsm:
    cmp     dword [rbp + ConnMeta.is_fsm], 0
    je      .do_sub
    mov     r9d, 1
.do_sub:
    call    sched_submit_req
    test    eax, eax
    js      .done                   ; scheduler full (64 active slots); stop FCFS admission until a slot frees

    mov     r12d, eax               ; sched_slot
    mov     [rbp + ConnMeta.sched_slot], r12d
    mov     dword [rbp + ConnMeta.state], CONN_CB_ACTIVE

    ; Sampling parameters -> ergo_req_sampling[sched_slot] (read by the engine)
    imul    rax, r12, ErgoReqSampling_size
    lea     rdx, [ergo_req_sampling]
    add     rdx, rax
    mov     ecx, [rbp + ConnMeta.temperature]
    mov     [rdx + ErgoReqSampling.temperature], ecx
    mov     ecx, [rbp + ConnMeta.top_p]
    mov     [rdx + ErgoReqSampling.top_p], ecx
    mov     rcx, [rbp + ConnMeta.seed]
    cmp     dword [rbp + ConnMeta.has_seed], 0
    jne     .seed_ok
    ; No "seed": derive one from the monotonic request id (deterministic per
    ; server run; responses still differ across requests).
    mov     rcx, [rbp + ConnMeta.req_id]
    mov     rax, 0x9E3779B97F4A7C15
    imul    rcx, rax
    mov     rax, 0x4552474F53454544 ; 'ERGOSEED'
    xor     rcx, rax
.seed_ok:
    mov     [rdx + ErgoReqSampling.seed], rcx

    imul    rax, r12, CbReqState_size
    lea     r13, [sv_cb_req_st + rax]
    mov     [r13 + CbReqState.conn_idx], ebx
    mov     dword [r13 + CbReqState.emitted], 0
    mov     dword [r13 + CbReqState.eos_hit], 0
    mov     dword [r13 + CbReqState.cur_tok], 0
    mov     dword [r13 + CbReqState.sse_hdr_sent], 0
    mov     dword [r13 + CbReqState.skip_toks], 0
    mov     qword [r13 + CbReqState.ttft_ns], 0
    mov     dword [r13 + CbReqState.verify_steps], 0
    mov     ecx, [rsp + 4]
    mov     [r13 + CbReqState.reserved_pages], ecx
    add     [sv_cb_reserved_pages], ecx
    inc     dword [sv_cb_active_cnt]
    inc     r14d
    jmp     .fcfs_lp
.done:
    mov     eax, r14d
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; sv_cb_fail_batch -> eax = 0 (the batch's requests are marked cancelled; the next step's
; sv_cb_reap_cancelled frees them and closes their fds) or -1 after 3 such batches in a row
; (hold, as for a GPU failure). Only for a -22 forward: no GPU work was submitted.
sv_cb_fail_batch:
    push    rbx
    push    r12
    push    r13
    lea     rdi, [m_sv_batch_err]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.M_total]
    call    muse_print_dec
    lea     rdi, [m_fr_nl]
    call    muse_print_str
    inc     qword [sv_stat_batch_err]
    inc     dword [sv_batch_err_run]
    cmp     dword [sv_batch_err_run], 3
    jae     .hold
    mov     r12d, [sv_cb_batch + SchedBatch.n_decode_reqs]
    add     r12d, [sv_cb_batch + SchedBatch.n_prefill_reqs]
    cmp     r12d, SCHED_MAX_REQS
    jbe     .n_ok
    mov     r12d, SCHED_MAX_REQS
.n_ok:
    xor     ebx, ebx
.lp:
    cmp     ebx, r12d
    jae     .ok
    mov     eax, [sv_cb_batch + SchedBatch.req_slots + rbx*4]
    cmp     eax, SV_SCHED_MAX_REQS
    jae     .next
    imul    rax, rax, CbReqState_size
    mov     eax, [sv_cb_req_st + rax + CbReqState.conn_idx]
    test    eax, eax
    js      .next
    cmp     eax, SV_MAX_CONNS
    jae     .next
    imul    rax, rax, ConnMeta_size
    mov     dword [sv_conns + rax + ConnMeta.cancel], 1
.next:
    inc     ebx
    jmp     .lp
.ok:
    xor     eax, eax
    jmp     .ret
.hold:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; sv_fault_record: print what the hold needs for diagnosis (host memory only, no sync).
sv_fault_record:
    push    rbx
    push    r12
    lea     rdi, [m_fr_head]
    call    muse_print_str
    movsxd  rdi, dword [sv_fault_rc]
    call    sv_print_signed
    lea     rdi, [m_fr_stage]
    call    muse_print_str
    mov     edi, [sv_fault_stage]
    call    muse_print_dec
    lea     rdi, [m_fr_m]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.M_total]
    call    muse_print_dec
    lea     rdi, [m_fr_tiles]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.n_attn_tiles]
    call    muse_print_dec
    lea     rdi, [m_fr_lm]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.n_lmhead_toks]
    call    muse_print_dec
    lea     rdi, [m_fr_dec]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.n_decode_reqs]
    call    muse_print_dec
    lea     rdi, [m_fr_pre]
    call    muse_print_str
    mov     edi, [sv_cb_batch + SchedBatch.n_prefill_reqs]
    call    muse_print_dec
    lea     rdi, [m_fr_nl]
    call    muse_print_str
    lea     rdi, [sv_fault_snap]
    call    kfd_mgpu_snapshot
    mov     r12d, eax
    xor     ebx, ebx
.g_lp:
    cmp     ebx, r12d
    jae     .g_done
    lea     rdi, [m_fr_gpu]
    call    muse_print_str
    mov     edi, ebx
    call    muse_print_dec
    imul    rax, rbx, 48
    lea     rcx, [sv_fault_snap + rax]
%macro FR_FIELD 2
    push    rcx
    lea     rdi, [%1]
    call    muse_print_str
    mov     rcx, [rsp]
    mov     rdi, [rcx + %2]
    call    muse_print_dec
    pop     rcx
%endmacro
    FR_FIELD m_fr_q, 0
    FR_FIELD m_fr_w, 8
    FR_FIELD m_fr_k, 16
    FR_FIELD m_fr_r, 24
    FR_FIELD m_fr_pw, 32
    push    rcx
    lea     rdi, [m_fr_sig]
    call    muse_print_str
    mov     rcx, [rsp]
    mov     rdi, [rcx + 40]
    call    sv_print_signed
    pop     rcx
    lea     rdi, [m_fr_nl]
    call    muse_print_str
    inc     ebx
    jmp     .g_lp
.g_done:
    lea     rdi, [m_fr_ctr]
    call    muse_print_str
    mov     rdi, [g_ring_stalls]
    call    muse_print_dec
    lea     rdi, [m_fr_ovr]
    call    muse_print_str
    mov     rdi, [g_ring_overruns]
    call    muse_print_dec
    lea     rdi, [m_fr_fatal]
    call    muse_print_str
    mov     edi, [g_mgpu_fatal]
    call    muse_print_dec
    lea     rdi, [m_fr_cuts]
    call    muse_print_str
    mov     rdi, [radix_swa_cuts]
    call    muse_print_dec
    lea     rdi, [m_fr_cutp]
    call    muse_print_str
    mov     rdi, [radix_swa_cut_pages]
    call    muse_print_dec
    ; Lamport collective timeout word: 0x80000000 | kernel << 24 | rank << 16 | tgid (0 = none)
    lea     rdi, [m_fr_lamp]
    call    muse_print_str
    call    ergo_lamp_err_read
    mov     ebx, eax
    mov     r12d, 8
    sub     rsp, 16
.hex_lp:
    rol     ebx, 4
    mov     eax, ebx
    and     eax, 15
    movzx   eax, byte [m_fr_hex + rax]
    mov     [rsp], al
    mov     byte [rsp + 1], 0
    mov     rdi, rsp
    call    muse_print_str
    dec     r12d
    jnz     .hex_lp
    add     rsp, 16
    lea     rdi, [m_fr_nl]
    call    muse_print_str
    pop     r12
    pop     rbx
    ret

; sv_print_signed(rdi = i64)
sv_print_signed:
    test    rdi, rdi
    jns     .pos
    push    rdi
    lea     rdi, [m_fr_minus]
    call    muse_print_str
    pop     rdi
    neg     rdi
.pos:
    jmp     muse_print_dec

; sv_close_all_clients: close every client fd without writing (the hold keeps no client waiting
; on an open socket). Returns eax = number closed.
sv_close_all_clients:
    push    rbx
    push    r12
    xor     ebx, ebx
    xor     r12d, r12d
.lp:
    cmp     ebx, SV_MAX_CONNS
    jge     .done
    imul    rax, rbx, ConnMeta_size
    lea     rcx, [sv_conns + rax]
    cmp     dword [rcx + ConnMeta.state], CONN_FREE
    je      .next
    mov     edi, [rcx + ConnMeta.fd]
    test    edi, edi
    js      .next
    push    rcx
    call    plasm_sys_close
    pop     rcx
    mov     dword [rcx + ConnMeta.fd], -1
    mov     dword [rcx + ConnMeta.state], CONN_FREE
    inc     r12d
.next:
    inc     ebx
    jmp     .lp
.done:
    mov     eax, r12d
    pop     r12
    pop     rbx
    ret

; sv_cb_reap_cancelled: cancel requests whose client hung up (ConnMeta.cancel).
; Queued (not yet admitted) -> close; CB_ACTIVE -> sched_cancel_req +
; sv_cb_finish_slot (frees KV pages, admission reservation, closes the fd
; without writing). Call only at the top of a CB step (no deferred SSE
; records pending, no batch built).
sv_cb_reap_cancelled:
    push    rbx
    push    r12
    push    r13
    xor     r12d, r12d
.lp:
    cmp     r12d, SV_MAX_CONNS
    jge     .done
    imul    rax, r12, ConnMeta_size
    lea     rbx, [sv_conns + rax]
    cmp     dword [rbx + ConnMeta.cancel], 0
    je      .next
    mov     eax, [rbx + ConnMeta.state]
    cmp     eax, CONN_QUEUED
    je      .close_q
    cmp     eax, CONN_CB_ACTIVE
    jne     .next
    mov     r13d, [rbx + ConnMeta.sched_slot]
    test    r13d, r13d
    js      .close_q
    lea     rdi, [sv_cb_sched]
    mov     esi, r13d
    call    sched_cancel_req
    mov     edi, r13d
    call    sv_cb_finish_slot
    inc     qword [sv_stat_cancelled]
    jmp     .next
.close_q:
    mov     edi, r12d
    call    sv_close_conn
    inc     qword [sv_stat_cancelled]
.next:
    inc     r12d
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; sv_cb_send_sse_hdr(rdi = ConnMeta*, rsi = CbReqState*)
sv_cb_send_sse_hdr:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .done
    cmp     dword [r12 + CbReqState.sse_hdr_sent], 0
    jne     .done
    mov     dword [r12 + CbReqState.sse_hdr_sent], 1

    lea     rdi, [sv_hdr_buf]
    lea     rsi, [s_sse_hdr1]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_sse_hdr2]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_fsm], 0
    je      .sh_f
    lea     rsi, [s_true]
    jmp     .sh_w
.sh_f:
    lea     rsi, [s_false]
.sh_w:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_http_hdr_end]
    call    sv_append_str
    lea     rsi, [sv_hdr_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
.done:
    pop     r12
    pop     rbx
    ret

; sv_cb_finish_slot(edi = sched_slot)
; Reaps sched_slot from sv_cb_sched, sends SSE final chunk / JSON response, logs & closes conn.
sv_cb_finish_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r15d, edi               ; sched_slot
    imul    rax, r15, CbReqState_size
    lea     r13, [sv_cb_req_st + rax]
    mov     r14d, [r13 + CbReqState.conn_idx]
    test    r14d, r14d
    js      .ret

    imul    rax, r14, ConnMeta_size
    lea     rbx, [sv_conns + rax]
    imul    rax, r14, (SV_MAX_TOTAL_TOKS * 4)
%ifdef MS_SPX_TP4
    mov     rbp, [sv_tok_bufs_ptr]
    add     rbp, rax
%else
    lea     rbp, [sv_tok_bufs + rax]
%endif

    ; Reap slot in sv_cb_sched (releases paged KV back to pool!)
    lea     rdi, [sv_cb_sched]
    mov     esi, r15d
    call    sched_reap_finished

    cmp     dword [rbx + ConnMeta.cancel], 0
    jne     .close_it               ; client gone: nothing to send

    cmp     dword [rbx + ConnMeta.is_stream], 0
    je      .non_stream

    ; Final SSE chunk + [DONE]
    lea     rdi, [sv_tx_buf]
    lea     rsi, [s_sse_chat_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [rbx + ConnMeta.req_id]
    call    sv_append_u64
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .sf_comp
    lea     rsi, [s_sse_fin_chat_p2]
    jmp     .sf_p2
.sf_comp:
    lea     rsi, [s_sse_fin_comp_p2]
.sf_p2:
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [r13 + CbReqState.eos_hit], 0
    je      .sf_len
    lea     rsi, [s_stop]
    jmp     .sf_fr
.sf_len:
    lea     rsi, [s_length]
.sf_fr:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_fin_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p2]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.emitted]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    add     esi, [r13 + CbReqState.emitted]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p4]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p5]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.skip_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p6]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_false]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_usage_p7]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.verify_steps]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_sse_fin_end]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_done]
    call    sv_append_str

    lea     rsi, [sv_tx_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
    jmp     .close_it

.non_stream:
    lea     rdi, [sv_tx_buf]
    lea     rsi, [s_resp_p1]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, [rbx + ConnMeta.req_id]
    call    sv_append_u64
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .ns_comp
    lea     rsi, [s_resp_chat_p2]
    jmp     .ns_p2
.ns_comp:
    lea     rsi, [s_resp_comp_p2]
.ns_p2:
    call    sv_append_str

    mov     ecx, [rbx + ConnMeta.prompt_len]
    lea     r15, [rbp + rcx*4]      ; &tok_buf[prompt_len] = generated tokens
    xor     r12d, r12d
.ns_txt_lp:
    cmp     r12d, [r13 + CbReqState.emitted]
    jge     .ns_txt_done
    mov     rdi, rax
    mov     esi, [r15 + r12*4]
    xor     edx, edx
    call    sv_append_tok_text
    inc     r12d
    jmp     .ns_txt_lp
.ns_txt_done:
    mov     rdi, rax
    cmp     dword [rbx + ConnMeta.is_chat], 0
    je      .ns_c3
    lea     rsi, [s_resp_chat_p3]
    jmp     .ns_p3
.ns_c3:
    lea     rsi, [s_resp_comp_p3]
.ns_p3:
    call    sv_append_str

    xor     r12d, r12d
.ns_id_lp:
    cmp     r12d, [r13 + CbReqState.emitted]
    jge     .ns_id_done
    test    r12d, r12d
    jz      .ns_nc
    mov     byte [rax], ','
    inc     rax
.ns_nc:
    mov     rdi, rax
    mov     esi, [r15 + r12*4]
    call    sv_append_u64
    inc     r12d
    jmp     .ns_id_lp
.ns_id_done:
    mov     rdi, rax
    lea     rsi, [s_resp_p4]
    call    sv_append_str
    mov     rdi, rax
    cmp     dword [r13 + CbReqState.eos_hit], 0
    je      .ns_len
    lea     rsi, [s_stop]
    jmp     .ns_fr
.ns_len:
    lea     rsi, [s_length]
.ns_fr:
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_sse_fin_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p2]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.emitted]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p3]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.prompt_len]
    add     esi, [r13 + CbReqState.emitted]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p4]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [rbx + ConnMeta.radix_hit_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p5]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.skip_toks]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_usage_p6]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_false]
    call    sv_append_str
    mov     rdi, rax
    lea     rsi, [s_usage_p7]
    call    sv_append_str
    mov     rdi, rax
    mov     esi, [r13 + CbReqState.verify_steps]
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_json_fin_end]
    call    sv_append_str

    lea     rsi, [sv_tx_buf]
    mov     r12, rax
    sub     r12, rsi
    lea     rdi, [sv_hdr_buf]
    lea     rsi, [s_http_200_json]
    call    sv_append_str
    mov     rdi, rax
    mov     rsi, r12
    call    sv_append_u64
    mov     rdi, rax
    lea     rsi, [s_http_hdr_end]
    call    sv_append_str
    lea     rsi, [sv_hdr_buf]
    mov     rdx, rax
    sub     rdx, rsi
    mov     edi, [rbx + ConnMeta.fd]
    call    plasm_http_write_all
    mov     edi, [rbx + ConnMeta.fd]
    lea     rsi, [sv_tx_buf]
    mov     rdx, r12
    call    plasm_http_write_all

.close_it:
    ; Release admission page reservation & active count
    mov     eax, [r13 + CbReqState.reserved_pages]
    sub     [sv_cb_reserved_pages], eax
    jns     .rp_rel_ok
    mov     dword [sv_cb_reserved_pages], 0
.rp_rel_ok:
    mov     dword [r13 + CbReqState.reserved_pages], 0
    dec     dword [sv_cb_active_cnt]
    jns     .ac_rel_ok
    mov     dword [sv_cb_active_cnt], 0
.ac_rel_ok:
    mov     dword [r13 + CbReqState.conn_idx], -1
    mov     edi, r14d
    call    sv_close_conn
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; sv_df_ring_on_write(edi = slot, esi = w_start, edx = w_end)
; Tracks the rolling 128-page (2048-token) window of 16-tok physical full-KV
; pages validly cached in DFlash2 ring slot `slot` (indexed by page & 127,
; matching hardware ring pos & 2047 — works for 1k, 8k, and any context!).
; ============================================================================
sv_df_ring_on_write:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     edx, esi
    jle     .ow_ret
    cmp     edi, SV_SCHED_MAX_REQS
    jae     .ow_ret

    mov     r12d, edi               ; slot (0..63)
    mov     r13d, esi               ; w_start
    mov     r14d, edx               ; w_end
    mov     r15, [sv_cb_radix + RadixTree.stat_evictions]

    ; rbx = &sv_cb_bt_full[slot * SV_SCHED_MAX_PAGES_REQ]
    imul    rax, r12, (SV_SCHED_MAX_PAGES_REQ * 4)
%ifdef MS_SPX_TP4
    mov     rbx, [sv_cb_bt_full_p]
    add     rbx, rax
%else
    lea     rbx, [sv_cb_bt_full + rax]
%endif
    ; rbp = &sv_df_ring_pages[slot * SV_DF_MAX_TRACK_PAGES]
    mov     rax, r12
    shl     rax, SV_DF_TRACK_SHIFT  ; * SV_DF_MAX_TRACK_PAGES * 4
    lea     rbp, [sv_df_ring_pages + rax]

    ; Case 1: cold write starting at seq_pos == 0 OR full-ring write (w_end - w_start >= 2048) -> replace slot tracking!
    test    r13d, r13d
    jz      .ow_case1
    mov     eax, r14d
    sub     eax, r13d
    cmp     eax, SV_DF_RING_TOK
    jl      .ow_cont
.ow_case1:
    xor     eax, eax
    cmp     r14d, SV_DF_RING_TOK
    jle     .ow_c1_lo
    lea     eax, [r14d - SV_DF_RING_TOK]
.ow_c1_lo:
    mov     [sv_df_ring_valid_lo + r12*4], eax
    mov     [sv_df_ring_valid_hi + r12*4], r14d
    mov     [sv_df_ring_evict_gen + r12*8], r15
    lea     ecx, [eax + 15]
    shr     ecx, KV_PAGE_SHIFT      ; p0 = (valid_lo + 15) >> 4
    mov     edx, r14d
    shr     edx, KV_PAGE_SHIFT      ; p1 = w_end >> 4
    mov     r10d, edx
    sub     r10d, ecx
    jns     .ow_c1_np
    xor     r10d, r10d
.ow_c1_np:
    mov     [sv_df_ring_n_pages + r12*4], r10d
.ow_c1_cp:
    cmp     ecx, edx
    jae     .ow_ret
    mov     r8d, ecx
    and     r8d, SV_DF_PAGE_MASK
    mov     r9d, [rbx + rcx*4]
    mov     [rbp + r8*4], r9d
    inc     ecx
    jmp     .ow_c1_cp

.ow_cont:
    ; Case 2: w_start > 0 (continuation chunk, warm prefill tail, or decode)
    cmp     [sv_df_ring_evict_gen + r12*8], r15
    je      .ow_gen_ok
    ; Radix evicted pages since this ring was recorded -> invalidate!
    mov     dword [sv_df_ring_valid_lo + r12*4], 0
    mov     dword [sv_df_ring_valid_hi + r12*4], 0
    mov     dword [sv_df_ring_n_pages + r12*4], 0
    jmp     .ow_ret

.ow_gen_ok:
    ; Handle hardware ring wraparound (ring size = 2048)
    cmp     r14d, SV_DF_RING_TOK
    jle     .ow_no_wrap
    lea     eax, [r14d - SV_DF_RING_TOK]
    cmp     eax, [sv_df_ring_valid_lo + r12*4]
    jle     .ow_no_wrap
    mov     [sv_df_ring_valid_lo + r12*4], eax
.ow_no_wrap:
    mov     eax, [sv_df_ring_valid_hi + r12*4]
    cmp     r13d, eax
    jg      .ow_chk_empty           ; strictly past valid_hi -> prefix untouched (except wrap)!
    je      .ow_chk_ext             ; contiguous extension (w_start == valid_hi)

    ; w_start < valid_hi: verify existing valid pages [cmp_p0 .. (w_start >> 4) - 1] match!
    mov     ecx, [sv_df_ring_valid_lo + r12*4]
    add     ecx, 15
    shr     ecx, KV_PAGE_SHIFT      ; cmp_p0
    mov     edx, r13d
    shr     edx, KV_PAGE_SHIFT      ; cmp_p1
    cmp     ecx, edx
    jae     .ow_ov_mismatch
.ow_ov_cmp:
    mov     r8d, ecx
    and     r8d, SV_DF_PAGE_MASK
    mov     r9d, [rbp + r8*4]
    cmp     r9d, [rbx + rcx*4]
    jne     .ow_ov_mismatch
    inc     ecx
    cmp     ecx, edx
    jb      .ow_ov_cmp
    jmp     .ow_extend

.ow_ov_mismatch:
    ; Different prompt wrote into [w_start..] -> clamp valid_hi = w_start
    mov     [sv_df_ring_valid_hi + r12*4], r13d
    jmp     .ow_chk_empty

.ow_chk_ext:
    ; Contiguous extension (w_start == valid_hi > 0, works for any seq_pos including 8k+!)
    test    eax, eax
    jz      .ow_chk_empty
    mov     ecx, [sv_df_ring_valid_lo + r12*4]
    add     ecx, 15
    shr     ecx, KV_PAGE_SHIFT      ; cmp_p0
    mov     edx, eax
    shr     edx, KV_PAGE_SHIFT      ; cmp_p1 = valid_hi >> 4
    cmp     ecx, edx
    jae     .ow_chk_empty
.ow_ext_cmp:
    mov     r8d, ecx
    and     r8d, SV_DF_PAGE_MASK
    mov     r9d, [rbp + r8*4]
    cmp     r9d, [rbx + rcx*4]
    jne     .ow_chk_empty
    inc     ecx
    cmp     ecx, edx
    jb      .ow_ext_cmp

.ow_extend:
    ; Same prefix: record newly written full pages [p0 .. p1 - 1] at (p & 127)
    mov     ecx, r13d
    shr     ecx, KV_PAGE_SHIFT      ; p0 = w_start >> 4
    mov     r8d, [sv_df_ring_valid_lo + r12*4]
    add     r8d, 15
    shr     r8d, KV_PAGE_SHIFT      ; min_p = (valid_lo + 15) >> 4
    cmp     ecx, r8d
    jae     .ow_ext_p0_ok
    mov     ecx, r8d
.ow_ext_p0_ok:
    mov     edx, r14d
    shr     edx, KV_PAGE_SHIFT      ; p1 = w_end >> 4
.ow_ext_cp:
    cmp     ecx, edx
    jae     .ow_ext_hi
    mov     r8d, ecx
    and     r8d, SV_DF_PAGE_MASK
    mov     r9d, [rbx + rcx*4]
    mov     [rbp + r8*4], r9d
    inc     ecx
    jmp     .ow_ext_cp
.ow_ext_hi:
    cmp     r14d, [sv_df_ring_valid_hi + r12*4]
    jle     .ow_chk_empty
    mov     [sv_df_ring_valid_hi + r12*4], r14d

.ow_chk_empty:
    mov     eax, [sv_df_ring_valid_lo + r12*4]
    mov     edx, [sv_df_ring_valid_hi + r12*4]
    cmp     eax, edx
    jl      .ow_upd_np
    mov     dword [sv_df_ring_valid_lo + r12*4], 0
    mov     dword [sv_df_ring_valid_hi + r12*4], 0
    mov     dword [sv_df_ring_n_pages + r12*4], 0
    jmp     .ow_ret
.ow_upd_np:
    lea     ecx, [eax + 15]
    shr     ecx, KV_PAGE_SHIFT
    shr     edx, KV_PAGE_SHIFT
    sub     edx, ecx
    jns     .ow_st_np
    xor     edx, edx
.ow_st_np:
    mov     [sv_df_ring_n_pages + r12*4], edx

.ow_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; sv_df_find_donor(edi = req_slot, esi = skip_toks)
; -> eax = packed_slot ((prefix_len << 16) | (donor_slot << 8) | req_slot)
; -> edx = req_ring_begin (best_lo on donor hit, else fallback skip_toks)
; Supports ANY skip_toks <= 65535 (including 8k = 8176!) via rolling 128-page
; circular page verification matching hardware ring pos & 2047!
; ============================================================================
sv_df_find_donor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; req_slot
    mov     r13d, esi               ; skip_toks
    test    r13d, r13d
    jz      .fd_cold
%ifndef MS_SPX_TP4
    cmp     r13d, 65535
    ja      .fd_fallback
%endif
    test    r13d, 15
    jnz     .fd_fallback

    mov     r14d, r13d
    shr     r14d, KV_PAGE_SHIFT     ; skip_pages (e.g. 63 for 1k, 511 for 8k)
    xor     r10d, r10d              ; need_lo = max(0, skip_toks - 2048)
    cmp     r13d, SV_DF_RING_TOK
    jle     .fd_nlo_ok
    lea     r10d, [r13d - SV_DF_RING_TOK]
.fd_nlo_ok:
    imul    rax, r12, (SV_SCHED_MAX_PAGES_REQ * 4)
%ifdef MS_SPX_TP4
    mov     rbx, [sv_cb_bt_full_p]
    add     rbx, rax                ; bt_req
%else
    lea     rbx, [sv_cb_bt_full + rax] ; bt_req
%endif
    mov     r15, [sv_cb_radix + RadixTree.stat_evictions]

    mov     r8d, -1                 ; best_d = -1
    mov     r9d, r13d               ; best_lo = skip_toks
    xor     ebp, ebp                ; d = 0..63
.fd_lp:
    cmp     ebp, SV_SCHED_MAX_REQS
    jge     .fd_done
    cmp     [sv_df_ring_evict_gen + rbp*8], r15
    jne     .fd_next
    cmp     dword [sv_df_ring_n_pages + rbp*4], 0
    jle     .fd_next
    cmp     [sv_df_ring_valid_hi + rbp*4], r13d
    jl      .fd_next
    mov     eax, [sv_df_ring_valid_lo + rbp*4]
    cmp     eax, r10d
    jae     .fd_eff_ok
    mov     eax, r10d               ; eff_lo = max(valid_lo[d], need_lo)
.fd_eff_ok:
    cmp     eax, r9d
    jge     .fd_next                ; not strictly better than best_lo

    lea     ecx, [eax + 15]
    shr     ecx, KV_PAGE_SHIFT      ; p_start = (eff_lo + 15) >> 4
    cmp     ecx, r14d
    jae     .fd_next                ; need >= 1 verified full page

    ; Compare sv_df_ring_pages[d, (p & 127)] vs bt_req[p] for p = p_start .. skip_pages - 1
    mov     rdx, rbp
    shl     rdx, SV_DF_TRACK_SHIFT
    lea     rdi, [sv_df_ring_pages + rdx]
.fd_cmp_lp:
    mov     esi, ecx
    and     esi, SV_DF_PAGE_MASK
    mov     r11d, [rdi + rsi*4]
    cmp     r11d, [rbx + rcx*4]
    jne     .fd_next
    inc     ecx
    cmp     ecx, r14d
    jb      .fd_cmp_lp

    mov     r8d, ebp                ; best_d = d
    mov     r9d, eax                ; best_lo = eff_lo
    lea     edx, [r10d + 16]
    cmp     r9d, edx
    jbe     .fd_done                ; optimal full 2048-tok window donor!
.fd_next:
    inc     ebp
    jmp     .fd_lp

.fd_done:
    test    r8d, r8d
    js      .fd_fallback
%ifdef MS_SPX_TP4
    ; Return rax = (u64(prefix_len) << 32) | (donor_slot << 8) | req_slot
    mov     eax, r13d
    shl     rax, 32
    mov     edx, r8d
    shl     edx, 8
    or      edx, r12d
    or      rax, rdx
    mov     edx, r9d                ; req_ring_begin = best_lo
%else
    mov     eax, r13d
    shl     eax, 16
    mov     edx, r8d
    shl     edx, 8
    or      eax, edx
    or      eax, r12d
    mov     edx, r9d                ; req_ring_begin = best_lo
%endif
    jmp     .fd_ret

.fd_cold:
    mov     eax, r12d
    xor     edx, edx
    jmp     .fd_ret

.fd_fallback:
    mov     eax, r12d
    mov     edx, r13d
.fd_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; sv_cb_mirror_c1_prefix(rdi = u32* tok_buf, esi = u32 prompt_len)
; Ensures a c=1 prompt's full 16-tok pages are committed into sv_cb_radix,
; cb_kv_pool, AND cb_df_kv_base (DFlash2 5-layer context ring) so that a
; subsequent c=4..64 wave gets an immediate warm Radix hit + full AL!
; Zero overhead when the prefix is already cached in sv_cb_radix!
; ============================================================================
sv_cb_mirror_c1_prefix:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=last_node (u32), 16B aligned!

    mov     r12, rdi                ; tok_buf
    mov     r13d, esi
    and     r13d, ~15               ; mirror_len = (prompt_len >> 4) << 4
    cmp     r13d, KV_PAGE_SIZE
    jb      .mir_ret

    ; 1. Fast probe: is mirror_len already cached in sv_cb_radix?
    mov     dword [rsp + 0], RADIX_NULL
    lea     rdi, [sv_cb_radix]
    mov     rsi, r12
    mov     edx, r13d
%ifdef MS_SPX_TP4
    mov     rcx, [sv_cb_tmp_full_p]
    mov     r8,  [sv_cb_tmp_swa_p]
%else
    lea     rcx, [sv_cb_tmp_full]
    lea     r8,  [sv_cb_tmp_swa]
%endif
    lea     r9,  [rsp + 0]
    call    radix_match_prefix_swa
    mov     ecx, r13d
    shr     ecx, KV_PAGE_SHIFT      ; full_pages
    cmp     eax, ecx
    jge     .mir_ret                ; already warm in sv_cb_radix

    ; 2. Submit synthetic prefill-only request to sv_cb_sched
    lea     rdi, [sv_cb_sched]
    xor     esi, esi                ; req_id = 0
    mov     rdx, r12
    mov     ecx, r13d               ; prompt_len = mirror_len
    mov     r8d, 1                  ; max_tokens = 1
    mov     r9d, 1                  ; draft_b = 1
    call    sched_submit_req
    test    eax, eax
    js      .mir_ret
    mov     r14d, eax               ; r14d = cb_slot

.mir_lp:
    lea     rdi, [sv_cb_sched]
    lea     rsi, [sv_cb_batch]
    call    sched_build_batch
    mov     r15d, [sv_cb_batch + SchedBatch.M_total]
    test    r15d, r15d
    jle     .mir_abort

    imul    rax, r14, SchedReq_size
    lea     rbp, [sv_cb_sched_reqs + rax]
    mov     ebx, [rbp + SchedReq.prefill_done] ; w_start

    ; Copy tok_buf[w_start .. w_start + M_total - 1] -> sv_cb_tok_ids
    lea     rsi, [r12 + rbx*4]
    lea     rdi, [sv_cb_tok_ids]
    mov     ecx, r15d
    rep     movsd

    ; Run 62-layer batched forward (NO LM head: out_preds = 0!)
    lea     r8, [sv_cb_fwd_args]
    lea     rax, [sv_cb_tok_ids]
    mov     [r8 + CbFwdArgs.tok_ids], rax
    lea     rax, [sv_cb_tok_meta]
    mov     [r8 + CbFwdArgs.tok_meta], rax
    lea     rax, [sv_cb_attn_tiles]
    mov     [r8 + CbFwdArgs.attn_tiles], rax
%ifdef MS_SPX_TP4
    mov     rax, [sv_cb_bt_full_p]
    mov     [r8 + CbFwdArgs.bt_full], rax
    mov     rax, [sv_cb_bt_swa_p]
    mov     [r8 + CbFwdArgs.bt_swa], rax
%else
    lea     rax, [sv_cb_bt_full]
    mov     [r8 + CbFwdArgs.bt_full], rax
    lea     rax, [sv_cb_bt_swa]
    mov     [r8 + CbFwdArgs.bt_swa], rax
%endif
    mov     qword [r8 + CbFwdArgs.out_preds], 0
    mov     [r8 + CbFwdArgs.M], r15d
    mov     eax, [sv_cb_batch + SchedBatch.n_attn_tiles]
    mov     [r8 + CbFwdArgs.n_tiles], eax
    mov     dword [r8 + CbFwdArgs.max_reqs], SV_SCHED_MAX_REQS
    mov     dword [r8 + CbFwdArgs.max_pages_req], SV_SCHED_MAX_PAGES_REQ
    xor     eax, eax
    cmp     qword [g_dflash2_dir], 0
    setne   al
    mov     [r8 + CbFwdArgs.capture_taps], eax
    mov     dword [r8 + CbFwdArgs.lm_start_tok], 0
    mov     qword [r8 + CbFwdArgs.n_decode_reqs], 0
    mov     qword [r8 + CbFwdArgs.lm_row_idx], 0
    mov     dword [r8 + CbFwdArgs.n_lm], 0
    mov     rdi, r8
    call    ergo_cb_forward
    test    eax, eax
    js      .mir_abort

    ; Commit prefill tokens into DFlash2 5-layer context KV ring (Phase A only!)
    cmp     qword [g_dflash2_dir], 0
    je      .mir_step
    xor     ecx, ecx
.mir_ctx_lp:
    cmp     ecx, r15d
    jge     .mir_ctx_go
    mov     [sv_cb_df_ctx_idx + rcx*4], ecx
    lea     eax, [ebx + ecx]
    mov     r10, r14
    shl     r10, 32
    or      r10, rax
    mov     [sv_cb_df_ctx_meta + rcx*8], r10
    inc     ecx
    jmp     .mir_ctx_lp
.mir_ctx_go:
    lea     r8, [sv_cb_df_args]
    lea     rax, [sv_cb_df_ctx_idx]
    mov     [r8 + CbDfArgs.ctx_src_idx], rax
    lea     rax, [sv_cb_df_ctx_meta]
    mov     [r8 + CbDfArgs.ctx_tok_meta], rax
    mov     qword [r8 + CbDfArgs.cur_toks], 0
    mov     qword [r8 + CbDfArgs.req_slots], 0
    mov     qword [r8 + CbDfArgs.req_base_pos], 0
    mov     qword [r8 + CbDfArgs.out_draft_ids], 0
    mov     [r8 + CbDfArgs.n_ctx], r15d
    mov     dword [r8 + CbDfArgs.c_draft], 0
    mov     rdi, r8
    call    ergo_cb_dflash2_step
    test    eax, eax
    js      .mir_abort

    ; Record DFlash2 donor ring metadata for cb_slot!
    mov     edi, r14d
    mov     esi, ebx
    lea     edx, [ebx + r15d]
    call    sv_df_ring_on_write

.mir_step:
    lea     eax, [ebx + r15d]
    xor     ecx, ecx
    cmp     eax, r13d
    setge   cl                      ; is_eos = 1 on final chunk -> commits to sv_cb_radix!
    lea     rdi, [sv_cb_sched]
    mov     esi, r14d
    mov     edx, r15d
    call    sched_step_complete
    lea     eax, [ebx + r15d]
    cmp     eax, r13d
    jl      .mir_lp
    jmp     .mir_reap

.mir_abort:
    lea     rdi, [sv_cb_sched]
    mov     esi, r14d
    call    sched_cancel_req
.mir_reap:
    lea     rdi, [sv_cb_sched]
    mov     esi, r14d
    call    sched_reap_finished
.mir_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; sv_cb_run_engine
; sv_defer_flush: write the SSE chunks deferred by .proc_lp (called inside the draft after its kick,
; and at the top of each CB step as a fallback). Preserves rbx/r12 (and all callee-saved registers).
sv_defer_flush:
    push    rbx
    push    r12
    xor     ebx, ebx
.sdf_lp:
    cmp     ebx, [sv_def_n]
    jge     .sdf_done
    mov     r12, rbx
    shl     r12, 4
    lea     rax, [sv_def_rec]
    add     r12, rax
    mov     edi, [r12 + 12]
    mov     rsi, [r12]
    mov     edx, [r12 + 8]
    call    plasm_http_write_all
    inc     ebx
    jmp     .sdf_lp
.sdf_done:
    mov     dword [sv_def_n], 0
    mov     qword [sv_def_cur], 0
    pop     r12
    pop     rbx
    ret

; Runs true continuous batching loop until all active & queued CB requests complete!
sv_cb_run_engine:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; Stack locals:
    ; [rsp+0] = n_active (n_decode_reqs + n_prefill_reqs)
    ; [rsp+4] = lm_start_tok
    ; [rsp+8] = n_ctx (DFlash2 context commits this step)
    ; [rsp+12] = c_draft (DFlash2 requests to draft this step)
    ; [rsp+16] = i (loop index over active reqs)
    ; [rsp+20] = t0 (req_tok_start)
    ; [rsp+24] = cnt (req_tok_count)
    ; [rsp+28] = is_done (0/1)
    ; [rsp+32] = tx_ptr (batched SSE formatting cursor)
    ; [rsp+40] = tmp_tok (u32)

.cb_step:
    call    sv_slog_top
    call    sv_defer_flush          ; no-op unless SSE writes were deferred and no draft ran
    cmp     dword [sv_stop_flag], 0
    jne     .cb_done

    ; 1. Non-blocking epoll poll + admit any newly arrived CONN_QUEUED requests!
    PROF_HOST prof_host_begin, kps_http
    xor     edi, edi
    call    sv_poll_epoll
    cmp     dword [sv_stop_flag], 0
    jne     .cb_http_stop
    call    sv_cb_reap_cancelled
    call    sv_cb_admit_queued
    PROF_HOST prof_host_end, kps_http
    jmp     .cb_http_done
.cb_http_stop:
    PROF_HOST prof_host_end, kps_http
    jmp     .cb_done
.cb_http_done:

    ; 2. Build next ragged mixed batch via scheduler.o
    PROF_HOST prof_host_begin, kps_sched
    lea     rdi, [sv_cb_sched]
    lea     rsi, [sv_cb_batch]
    call    sched_build_batch
    PROF_HOST prof_host_end, kps_sched
    mov     eax, [sv_cb_batch + SchedBatch.M_total]
    test    eax, eax
    jg      .cb_has_work
    ; No-progress watchdog: if no active CB requests remain, exit cleanly!
    cmp     dword [sv_cb_active_cnt], 0
    jle     .cb_done
    inc     dword [sv_cb_wd_stalls]
    cmp     dword [sv_cb_wd_stalls], 3
    jl      .cb_step
    ; Watchdog triggered: cleanly finish all stalled active slots so no client hangs!
    lea     rdi, [m_sv_wd_warn]
    call    muse_print_str
    xor     r12d, r12d
.wd_abort_lp:
    cmp     r12d, SV_SCHED_MAX_REQS
    jge     .wd_abort_done
    imul    rax, r12, CbReqState_size
    cmp     dword [sv_cb_req_st + rax + CbReqState.conn_idx], 0
    jl      .wd_abort_next
    lea     rdi, [sv_cb_sched]
    mov     esi, r12d
    call    sched_cancel_req
    mov     edi, r12d
    call    sv_cb_finish_slot
.wd_abort_next:
    inc     r12d
    jmp     .wd_abort_lp
.wd_abort_done:
    mov     dword [sv_cb_wd_stalls], 0
    jmp     .cb_done

.cb_has_work:
    call    sv_slog_batch
    mov     dword [sv_cb_wd_stalls], 0

    mov     eax, [sv_cb_batch + SchedBatch.n_decode_reqs]
    add     eax, [sv_cb_batch + SchedBatch.n_prefill_reqs]
    mov     [rsp + 0], eax

    ; 3. Populate sv_cb_tok_ids[0..M_total-1] + send SSE headers for newly admitted reqs
    xor     r12d, r12d              ; i = 0..n_active-1
.build_ids:
    cmp     r12d, [rsp + 0]
    jge     .ids_ready

    mov     r13d, [sv_cb_batch + SchedBatch.req_slots + r12*4]
    mov     r14d, [sv_cb_batch + SchedBatch.req_tok_start + r12*4]
    mov     r15d, [sv_cb_batch + SchedBatch.req_tok_count + r12*4]

    imul    rax, r13, SchedReq_size
    lea     rbp, [sv_cb_sched_reqs + rax] ; rbp = SchedReq*
    imul    rax, r13, CbReqState_size
    lea     rbx, [sv_cb_req_st + rax]     ; rbx = CbReqState*

    ; Update radix_hit_toks & send SSE header once on first scheduling
    mov     eax, [rbx + CbReqState.conn_idx]
    imul    rax, rax, ConnMeta_size
    lea     rdi, [sv_conns + rax]
    ; Keep the response counters from the original prefill. Draft context
    ; lookup uses the latest scheduler prefix, which may include output.
    test    dword [rbp + SchedReq.flags], REQ_FLAG_PREEMPTED
    jnz     .ids_header
    mov     ecx, [rbp + SchedReq.radix_hit_pages]
    shl     ecx, KV_PAGE_SHIFT
    mov     [rdi + ConnMeta.radix_hit_toks], ecx
    mov     [rbx + CbReqState.skip_toks], ecx
.ids_header:
    mov     rsi, rbx
    call    sv_cb_send_sse_hdr

    cmp     dword [rbp + SchedReq.state], REQ_STATE_PREFILLING
    jne     .ids_decode

    ; Prefill tokens: tok_buf[prefill_done .. prefill_done + cnt - 1]
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    mov     eax, [rbp + SchedReq.prefill_done]
    lea     rsi, [rsi + rax*4]
    lea     rdi, [sv_cb_tok_ids + r14*4]
    mov     ecx, r15d
    rep     movsd
    jmp     .ids_next

.ids_decode:
    ; Decode/Verify tokens: if cnt > 1 (DFlash2 B=8), copy SchedReq.draft_toks[0..cnt-1]
    cmp     r15d, 1
    jle     .ids_dec_b1
    lea     rsi, [rbp + SchedReq.draft_toks]
    lea     rdi, [sv_cb_tok_ids + r14*4]
    mov     ecx, r15d
    rep     movsd
    jmp     .ids_next
.ids_dec_b1:
    mov     eax, [rbx + CbReqState.cur_tok]
    mov     [sv_cb_tok_ids + r14*4], eax

.ids_next:
    inc     r12d
    jmp     .build_ids

.ids_ready:
    ; 4. Run 62-Layer Batched 816B Target Forward Pass with Selective LM Head!
    ; Collect ONLY rows that actually need logits: all decode/verify rows + final prefill token of finishing prompts!
    xor     ecx, ecx                ; n_lm = 0
    xor     r12d, r12d              ; i = 0..n_active-1
.sel_lm_lp:
    cmp     r12d, [rsp + 0]
    jge     .sel_lm_done
    mov     r13d, [sv_cb_batch + SchedBatch.req_slots + r12*4]
    mov     r14d, [sv_cb_batch + SchedBatch.req_tok_start + r12*4]
    mov     r15d, [sv_cb_batch + SchedBatch.req_tok_count + r12*4]
    imul    rax, r13, SchedReq_size
    lea     rbp, [sv_cb_sched_reqs + rax]
    cmp     dword [rbp + SchedReq.state], REQ_STATE_PREFILLING
    jne     .sel_lm_dec
    ; Resumed re-prefill after preemption already emitted cur_tok -> skip LM head
    imul    rax, r13, CbReqState_size
    cmp     dword [sv_cb_req_st + rax + CbReqState.emitted], 0
    jne     .sel_lm_next
    mov     eax, [rbp + SchedReq.prefill_done]
    add     eax, r15d
    mov     edx, [rbp + SchedReq.prompt_len]
    add     edx, [rbp + SchedReq.gen_toks]
    cmp     eax, edx
    jb      .sel_lm_next
    ; Final prefill chunk: append only last token (t0 + cnt - 1)
    lea     eax, [r14d + r15d - 1]
    mov     [sv_cb_lm_rows + rcx*4], eax
    inc     ecx
    jmp     .sel_lm_next
.sel_lm_dec:
    ; Decode/verify request: append all cnt rows [t0 .. t0 + cnt - 1]
    xor     edx, edx
.sel_lm_dec_lp:
    cmp     edx, r15d
    jge     .sel_lm_next
    lea     eax, [r14d + edx]
    mov     [sv_cb_lm_rows + rcx*4], eax
    inc     ecx
    inc     edx
    jmp     .sel_lm_dec_lp
.sel_lm_next:
    inc     r12d
    jmp     .sel_lm_lp
.sel_lm_done:
    mov     dword [rsp + 4], 0      ; lm_start_tok = 0 (always original-row indexed in sv_cb_preds!)
    xor     r9d, r9d                ; r9 = lm_row_idx (0 = contiguous)
    xor     r10d, r10d              ; r10d = n_lm
    test    ecx, ecx
    jz      .fwd_skip_lm
    lea     rdx, [sv_cb_preds]      ; out_preds
    cmp     ecx, [sv_cb_batch + SchedBatch.M_total]
    je      .fwd_go                 ; all rows needed (pure decode) -> contiguous fast path!
    lea     r9, [sv_cb_lm_rows]
    mov     r10d, ecx
    jmp     .fwd_go
.fwd_skip_lm:
    xor     edx, edx                ; zero LM rows needed (all intermediate prefill) -> skip LM head!

.fwd_go:
    lea     r8, [sv_cb_fwd_args]
    lea     rax, [sv_cb_tok_ids]
    mov     [r8 + CbFwdArgs.tok_ids], rax
    lea     rax, [sv_cb_tok_meta]
    mov     [r8 + CbFwdArgs.tok_meta], rax
    lea     rax, [sv_cb_attn_tiles]
    mov     [r8 + CbFwdArgs.attn_tiles], rax
%ifdef MS_SPX_TP4
    mov     rax, [sv_cb_bt_full_p]
    mov     [r8 + CbFwdArgs.bt_full], rax
    mov     rax, [sv_cb_bt_swa_p]
    mov     [r8 + CbFwdArgs.bt_swa], rax
%else
    lea     rax, [sv_cb_bt_full]
    mov     [r8 + CbFwdArgs.bt_full], rax
    lea     rax, [sv_cb_bt_swa]
    mov     [r8 + CbFwdArgs.bt_swa], rax
%endif
    mov     [r8 + CbFwdArgs.out_preds], rdx
    mov     eax, [sv_cb_batch + SchedBatch.M_total]
    mov     [r8 + CbFwdArgs.M], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_attn_tiles]
    mov     [r8 + CbFwdArgs.n_tiles], eax
    mov     dword [r8 + CbFwdArgs.max_reqs], SV_SCHED_MAX_REQS
    mov     dword [r8 + CbFwdArgs.max_pages_req], SV_SCHED_MAX_PAGES_REQ
    xor     eax, eax
    cmp     qword [g_dflash2_dir], 0
    setne   al
    mov     [r8 + CbFwdArgs.capture_taps], eax
    mov     eax, [rsp + 4]
    mov     [r8 + CbFwdArgs.lm_start_tok], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_decode_reqs]
    mov     [r8 + CbFwdArgs.n_decode_reqs], rax
    mov     [r8 + CbFwdArgs.lm_row_idx], r9
    mov     [r8 + CbFwdArgs.n_lm], r10d

    mov     rdi, r8
    PROF_HOST prof_host_begin, kps_fwd
    call    ergo_cb_forward
    PROF_HOST prof_host_end, kps_fwd
    call    sv_slog_fwd_done
    test    eax, eax
    jns     .cb_fwd_ok
    mov     dword [sv_fault_stage], 1
    cmp     eax, -22                ; rejected before any GPU work: fail the batch, keep serving
    jne     .cb_gpu_fault
    call    sv_cb_fail_batch
    test    eax, eax
    jns     .cb_done
    mov     eax, -22
    jmp     .cb_gpu_fault           ; repeated: hold
.cb_fwd_ok:
    mov     dword [sv_batch_err_run], 0

    ; 5. Process outputs for every active request + build batched DFlash2 args
    mov     dword [rsp + 8], 0      ; n_ctx = 0
    mov     dword [rsp + 12], 0     ; c_draft = 0
    mov     dword [rsp + 16], 0     ; i = 0

.proc_lp:
    mov     r12d, [rsp + 16]
    cmp     r12d, [rsp + 0]
    jge     .do_dflash2

    mov     r13d, [sv_cb_batch + SchedBatch.req_slots + r12*4]
    mov     eax, [sv_cb_batch + SchedBatch.req_tok_start + r12*4]
    mov     [rsp + 20], eax         ; t0
    mov     eax, [sv_cb_batch + SchedBatch.req_tok_count + r12*4]
    mov     [rsp + 24], eax         ; cnt

    imul    rax, r13, SchedReq_size
    lea     rbp, [sv_cb_sched_reqs + rax] ; rbp = SchedReq*
    imul    rax, r13, CbReqState_size
    lea     rbx, [sv_cb_req_st + rax]     ; rbx = CbReqState*
    mov     eax, [rbx + CbReqState.conn_idx]
    imul    rax, rax, ConnMeta_size
    lea     r14, [sv_conns + rax]         ; r14 = ConnMeta*

    cmp     dword [rbp + SchedReq.state], REQ_STATE_PREFILLING
    jne     .proc_decode

    ; --- 5a. Prefill request ---
    ; Only the newest SV_DF_RING_TOK positions fit in a slot's DFlash2 ring.
    ; Keep the original source rows and the full logical write range.
    cmp     qword [g_dflash2_dir], 0
    je      .pf_chk_final
    mov     ecx, [rsp + 8]          ; n_ctx
    xor     edx, edx
%ifdef MS_SPX_TP4
    ; k = max(cnt - SV_DF_RING_TOK, 0). Avoid two workgroups writing the same ring row.
    mov     eax, [rsp + 24]
    sub     eax, SV_DF_RING_TOK
    cmova   edx, eax
%endif
    mov     r8d, [rsp + 20]         ; t0
    mov     r9d, [rbp + SchedReq.prefill_done]
.pf_ctx_lp:
    cmp     edx, [rsp + 24]
    jge     .pf_ctx_done
    lea     eax, [r8d + edx]
    mov     [sv_cb_df_ctx_idx + rcx*4], eax
    lea     eax, [r9d + edx]        ; seq_pos
    mov     r10, r13
    shl     r10, 32
    or      r10, rax                ; {lo32=seq_pos, hi32=req_slot}
    mov     [sv_cb_df_ctx_meta + rcx*8], r10
    inc     ecx
    inc     edx
    jmp     .pf_ctx_lp
.pf_ctx_done:
    mov     [rsp + 8], ecx
    mov     edi, r13d
    mov     esi, [rbp + SchedReq.prefill_done]
    mov     edx, esi
    add     edx, [rsp + 24]
    call    sv_df_ring_on_write

.pf_chk_final:
    mov     eax, [rbp + SchedReq.prefill_done]
    add     eax, [rsp + 24]
    mov     edx, [rbp + SchedReq.prompt_len]
    add     edx, [rbp + SchedReq.gen_toks]
    cmp     eax, edx
    jb      .pf_interm

    ; Resumed prefill after preemption: cur_tok is already emitted and stored in
    ; tok_buf[prompt_len + gen_toks]. Preserve ttft_ns, tok_buf, emitted, and SSE
    ; stream, then transition back to DECODING and re-queue draft at seq_len.
    cmp     dword [rbx + CbReqState.emitted], 0
    jne     .pf_resume_done

    ; Final initial prefill chunk -> emit tok[0]!
    mov     eax, [rsp + 20]
    add     eax, [rsp + 24]
    dec     eax
    sub     eax, [rsp + 4]          ; index in sv_cb_preds
    mov     r15d, [sv_cb_preds + rax*4] ; tok0

    call    sv_now_ns
    sub     rax, [r14 + ConnMeta.t_start_ns]
    mov     [rbx + CbReqState.ttft_ns], rax

    ; Store tok0 into tok_buf[prompt_len]
    mov     rdi, [rbp + SchedReq.tok_buf_ptr]
    mov     ecx, [rbp + SchedReq.prompt_len]
    mov     [rdi + rcx*4], r15d
    mov     dword [rbx + CbReqState.emitted], 1
    mov     [rbx + CbReqState.cur_tok], r15d

    ; Emit tok0 via SSE if streaming
    cmp     dword [r14 + ConnMeta.is_stream], 0
    je      .pf_chk_eos
    mov     rdi, r14
    mov     esi, r15d
    call    sv_send_sse_chunk
.pf_chk_eos:
    mov     dword [rsp + 28], 0     ; is_done = 0
    cmp     dword [r14 + ConnMeta.ignore_eos], 0
    jne     .pf_chk_max
    cmp     r15d, MS_EOS_ID
    je      .pf_stop
    cmp     r15d, SV_EOT_ID
    jne     .pf_chk_max
.pf_stop:
    mov     dword [rbx + CbReqState.eos_hit], 1
    mov     dword [rsp + 28], 1
.pf_chk_max:
    cmp     dword [r14 + ConnMeta.max_tokens], 1
    jg      .pf_step_comp
    mov     dword [rsp + 28], 1
    jmp     .pf_step_comp

.pf_resume_done:
    mov     r15d, [rbx + CbReqState.cur_tok]
    mov     dword [rsp + 28], 0     ; is_done = 0 (resume decoding pending cur_tok)

.pf_step_comp:
    lea     rdi, [sv_cb_sched]
    mov     esi, r13d
    mov     edx, [rsp + 24]
    mov     ecx, [rsp + 28]
    call    sched_step_complete

    cmp     dword [rsp + 28], 0
    je      .pf_q_draft
    mov     edi, r13d
    call    sv_cb_finish_slot
    jmp     .proc_next

.pf_q_draft:
    ; Queue initial or resumed DFlash2 B=8 draft at base_pos = seq_len (prompt_len + gen_toks)
    cmp     qword [g_dflash2_dir], 0
    je      .proc_next
    mov     edi, r13d
    mov     esi, [rbp + SchedReq.radix_hit_pages]
    shl     esi, KV_PAGE_SHIFT
    call    sv_df_find_donor        ; rax = packed_slot, edx = req_ring_begin
    mov     ecx, [rsp + 12]
    mov     [sv_cb_df_cur_toks + rcx*4], r15d
%ifdef MS_SPX_TP4
    mov     [sv_cb_df_slots + rcx*8], rax
    shl     rdx, 32
    mov     eax, [rbp + SchedReq.seq_len]
    or      rax, rdx
    mov     [sv_cb_df_base_pos + rcx*8], rax
%else
    mov     [sv_cb_df_slots + rcx*4], eax
    shl     edx, 16
    mov     eax, [rbp + SchedReq.seq_len]
    or      eax, edx
    mov     [sv_cb_df_base_pos + rcx*4], eax
%endif
    inc     ecx
    mov     [rsp + 12], ecx
    jmp     .proc_next

.pf_interm:
    lea     rdi, [sv_cb_sched]
    mov     esi, r13d
    mov     edx, [rsp + 24]
    xor     ecx, ecx
    call    sched_step_complete
    jmp     .proc_next

    ; --- 5b. Decode / Verify request ---
.proc_decode:
    inc     dword [rbx + CbReqState.verify_steps]
    mov     r8d, [rsp + 20]         ; t0
    sub     r8d, [rsp + 4]          ; pred_base = t0 - lm_start_tok
    mov     r9d, [rsp + 24]         ; cnt (8 for DFlash2, 1 for B=1)

    ; Verify: accept k = 0..cnt-2 while preds[pred_base + k] == draft_toks[k + 1].
    ; preds are sampled targets (ergo_sample_hook; RNG keyed on (seed, seq_pos))
    ; and drafts are one-hot, so this is exact speculative sampling.
    ; g_spec_al100 > 0 (--spec-al, AgentX throughput mode): synthetic acceptance at the golden mean
    ; AL instead (vLLM's minimum-variance schedule: floor(AL - 1) drafts always, the next one at rate
    ; frac(AL - 1), here by per-request error diffusion); accepted positions emit the real drafts.
    xor     r15d, r15d              ; accepted = 0
    cmp     r9d, 1
    jle     .dec_ver_done
    lea     r10d, [r9d - 1]         ; max_accept = cnt - 1
    mov     eax, [g_spec_al100]
    test    eax, eax
    jnz     .dec_ver_syn
.dec_ver_lp:
    cmp     r15d, r10d
    jge     .dec_ver_done
    lea     eax, [r8d + r15d]
    mov     eax, [sv_cb_preds + rax*4]
    cmp     eax, [rbp + SchedReq.draft_toks + r15*4 + 4]
    jne     .dec_ver_done
    inc     r15d
    jmp     .dec_ver_lp

.dec_ver_syn:
    sub     eax, 100                ; 100 * (AL - 1)
    xor     edx, edx
    mov     ecx, 100
    div     ecx                     ; eax = floor(AL - 1), edx = 100 * frac
    add     edx, [sv_spec_syn_acc + r13*4]
    cmp     edx, 100
    jb      .dec_syn_keep
    sub     edx, 100
    inc     eax
.dec_syn_keep:
    mov     [sv_spec_syn_acc + r13*4], edx
    cmp     eax, r10d
    cmovg   eax, r10d
    mov     r15d, eax

.dec_ver_done:
    cmp     dword [rsp + 24], 1     ; cnt > 1: a verify step (AL = 1 + drafts / steps)
    jle     .dec_ver_cnt
    add     qword [sv_spec_steps], 1
    add     qword [sv_spec_drafts], r15
.dec_ver_cnt:
    mov     eax, [rbx + CbReqState.emitted]
    mov     [rsp + 44], eax         ; emitted before this step, inside the 56-byte frame
    mov     dword [rsp + 28], 0     ; is_done = 0
    ; Format into the defer buffer (written while the GPU runs the draft); fall back to sv_tx_buf when full.
    lea     rax, [sv_tx_buf]
    cmp     dword [sv_def_n], SV_DEF_MAX
    jae     .dei_set
    mov     rcx, [sv_def_cur]
    test    rcx, rcx
    jnz     .dei_room
    lea     rcx, [sv_def_buf]
    mov     [sv_def_cur], rcx
.dei_room:
    lea     rdx, [sv_def_buf + SV_DEF_SZ - 16384]
    cmp     rcx, rdx
    ja      .dei_set
    mov     rax, rcx
.dei_set:
    mov     [sv_req_start], rax
    mov     [rsp + 32], rax         ; batch all accepted SSE chunks into 1 write syscall!
    xor     r12d, r12d              ; k = 0..accepted
.dec_emit_lp:
    cmp     r12d, r15d
    jg      .dec_emit_done
    mov     edx, [rbx + CbReqState.emitted]
    cmp     edx, [r14 + ConnMeta.max_tokens]
    jge     .dec_hit_max

    mov     eax, [rsp + 20]
    sub     eax, [rsp + 4]
    add     eax, r12d
    mov     eax, [sv_cb_preds + rax*4]
    cmp     dword [g_spec_al100], 0 ; synthetic acceptance: accepted positions emit the drafts
    je      .dec_tok_ok
    cmp     r12d, r15d
    jge     .dec_tok_ok
    mov     eax, [rbp + SchedReq.draft_toks + r12*4 + 4]
.dec_tok_ok:

    mov     rdi, [rbp + SchedReq.tok_buf_ptr]
    mov     ecx, [rbp + SchedReq.prompt_len]
    add     ecx, edx
    mov     [rdi + rcx*4], eax
    inc     edx
    mov     [rbx + CbReqState.emitted], edx

    cmp     dword [r14 + ConnMeta.is_stream], 0
    je      .dec_chk_eos
    mov     [rsp + 40], eax
    mov     rdi, [rsp + 32]
    mov     rsi, r14
    mov     edx, eax
    call    sv_fmt_sse_chunk
    mov     [rsp + 32], rax
    mov     eax, [rsp + 40]
.dec_chk_eos:
    cmp     dword [r14 + ConnMeta.ignore_eos], 0
    jne     .dec_chk_m2
    cmp     eax, MS_EOS_ID
    je      .dec_stop
    cmp     eax, SV_EOT_ID
    jne     .dec_chk_m2
.dec_stop:
    mov     dword [rbx + CbReqState.eos_hit], 1
    mov     dword [rsp + 28], 1
    jmp     .dec_emit_done
.dec_chk_m2:
    mov     edx, [rbx + CbReqState.emitted]
    cmp     edx, [r14 + ConnMeta.max_tokens]
    jl      .dec_emit_next
.dec_hit_max:
    mov     dword [rsp + 28], 1
    jmp     .dec_emit_done
.dec_emit_next:
    inc     r12d
    jmp     .dec_emit_lp

.dec_emit_done:
    ; Flush batched SSE chunks for this request in ONE write syscall!
    cmp     dword [r14 + ConnMeta.is_stream], 0
    je      .dec_flushed
    mov     rsi, [sv_req_start]
    mov     rdx, [rsp + 32]
    sub     rdx, rsi
    jle     .dec_flushed
    lea     rax, [sv_tx_buf]
    cmp     rsi, rax
    je      .dec_write_now          ; defer buffer full: write now
    cmp     dword [rsp + 28], 0
    jne     .dec_write_now          ; finishing request: write now so [DONE] follows its chunks
    mov     ecx, [sv_def_n]
    mov     r8, rcx
    shl     r8, 4
    lea     r9, [sv_def_rec]
    mov     [r9 + r8], rsi          ; ptr
    mov     [r9 + r8 + 8], edx      ; len
    mov     eax, [r14 + ConnMeta.fd]
    mov     [r9 + r8 + 12], eax     ; fd
    inc     ecx
    mov     [sv_def_n], ecx
    add     rsi, rdx
    mov     [sv_def_cur], rsi
    jmp     .dec_flushed
.dec_write_now:
    mov     edi, [r14 + ConnMeta.fd]
    call    plasm_http_write_all
.dec_flushed:
    ; The output limit or EOS can end a verify step early.
    ; The KV prefix ends immediately before the last token emitted.
    mov     r15d, [rbx + CbReqState.emitted]
    sub     r15d, [rsp + 44]
    ; k starts at zero, so even zero accepted drafts emit the target token.
    ; Only an exhausted limit can emit none. That ends the request with
    ; count zero and done set, without reading cur_tok or queuing a draft.
    jz      .dec_schedule
    mov     rdi, [rbp + SchedReq.tok_buf_ptr]
    mov     ecx, [rbp + SchedReq.prompt_len]
    add     ecx, [rbx + CbReqState.emitted]
    mov     eax, [rdi + rcx*4 - 4]
    mov     [rbx + CbReqState.cur_tok], eax

    ; Queue only input rows for outputs actually sent into DFlash2 context KV ring!
    cmp     qword [g_dflash2_dir], 0
    je      .dec_schedule
    mov     ecx, [rsp + 8]          ; n_ctx
    xor     edx, edx                ; k = 0..sent-1
    mov     r10d, [rsp + 20]        ; t0
    mov     r11d, [rbp + SchedReq.seq_len]
.dec_ctx_lp:
    cmp     edx, r15d
    jge     .dec_ctx_done
    lea     eax, [r10d + edx]
    mov     [sv_cb_df_ctx_idx + rcx*4], eax
    lea     eax, [r11d + edx]       ; seq_pos
    mov     rdi, r13
    shl     rdi, 32
    or      rdi, rax
    mov     [sv_cb_df_ctx_meta + rcx*8], rdi
    inc     ecx
    inc     edx
    jmp     .dec_ctx_lp
.dec_ctx_done:
    mov     [rsp + 8], ecx
    mov     edi, r13d
    mov     esi, [rbp + SchedReq.seq_len]
    lea     edx, [esi + r15d]
    call    sv_df_ring_on_write

.dec_schedule:
    lea     rdi, [sv_cb_sched]
    mov     esi, r13d
    mov     edx, r15d               ; number emitted in this step
    mov     ecx, [rsp + 28]
    call    sched_step_complete

    cmp     dword [rsp + 28], 0
    je      .dec_q_draft
    mov     edi, r13d
    call    sv_cb_finish_slot
    jmp     .proc_next

.dec_q_draft:
    cmp     qword [g_dflash2_dir], 0
    je      .proc_next
    mov     edi, r13d
    mov     esi, [rbp + SchedReq.radix_hit_pages]
    shl     esi, KV_PAGE_SHIFT
    call    sv_df_find_donor        ; rax = packed_slot, edx = req_ring_begin
    mov     ecx, [rsp + 12]
%ifdef MS_SPX_TP4
    mov     [sv_cb_df_slots + rcx*8], rax
    mov     eax, [rbx + CbReqState.cur_tok]
    mov     [sv_cb_df_cur_toks + rcx*4], eax
    shl     rdx, 32
    mov     eax, [rbp + SchedReq.seq_len]
    or      rax, rdx
    mov     [sv_cb_df_base_pos + rcx*8], rax
%else
    mov     [sv_cb_df_slots + rcx*4], eax
    mov     eax, [rbx + CbReqState.cur_tok]
    mov     [sv_cb_df_cur_toks + rcx*4], eax
    shl     edx, 16
    mov     eax, [rbp + SchedReq.seq_len]
    or      eax, edx
    mov     [sv_cb_df_base_pos + rcx*4], eax
%endif
    inc     ecx
    mov     [rsp + 12], ecx

.proc_next:
    inc     dword [rsp + 16]
    jmp     .proc_lp

    ; 6. Batched DFlash2 Context KV Commit + B=8 Draft for all active requests!
.do_dflash2:
    cmp     dword [sv_stop_flag], 0
    jne     .cb_step
    cmp     qword [g_dflash2_dir], 0
    je      .cb_step
    mov     eax, [rsp + 8]
    or      eax, [rsp + 12]
    jz      .cb_step

    lea     r8, [sv_cb_df_args]
    lea     rax, [sv_cb_df_ctx_idx]
    mov     [r8 + CbDfArgs.ctx_src_idx], rax
    lea     rax, [sv_cb_df_ctx_meta]
    mov     [r8 + CbDfArgs.ctx_tok_meta], rax
    lea     rax, [sv_cb_df_cur_toks]
    mov     [r8 + CbDfArgs.cur_toks], rax
    lea     rax, [sv_cb_df_slots]
    mov     [r8 + CbDfArgs.req_slots], rax
    lea     rax, [sv_cb_df_base_pos]
    mov     [r8 + CbDfArgs.req_base_pos], rax
    lea     rax, [sv_cb_df_drafts]
    mov     [r8 + CbDfArgs.out_draft_ids], rax
    mov     eax, [rsp + 8]
    mov     [r8 + CbDfArgs.n_ctx], eax
    mov     eax, [rsp + 12]
    mov     [r8 + CbDfArgs.c_draft], eax

    mov     qword [cb_df_overlap_fn], 0
    cmp     dword [sv_def_n], 0
    je      .df_noovl
    lea     rax, [sv_defer_flush]
    mov     [cb_df_overlap_fn], rax
.df_noovl:
    mov     rdi, r8
    PROF_HOST prof_host_begin, kps_draft
    call    ergo_cb_dflash2_step
    PROF_HOST prof_host_end, kps_draft
    mov     qword [cb_df_overlap_fn], 0
    test    eax, eax
    jns     .df_ok
    mov     dword [sv_fault_stage], 2
    jmp     .cb_gpu_fault
.df_ok:

    ; Copy drafted B=8 blocks back into each SchedReq.draft_toks[0..7]
    xor     r12d, r12d
.cp_dr:
    cmp     r12d, [rsp + 12]
    jge     .cb_step
%ifdef MS_SPX_TP4
    mov     r13d, [sv_cb_df_slots + r12*8]
%else
    mov     r13d, [sv_cb_df_slots + r12*4]
%endif
    and     r13d, 0xFF              ; unpack req_slot (lo8)
    imul    rax, r13, SchedReq_size
    lea     rdi, [sv_cb_sched_reqs + rax + SchedReq.draft_toks]
    mov     eax, r12d
    shl     eax, 3
    lea     rsi, [sv_cb_df_drafts + rax*4]
    mov     ecx, 8
    rep     movsd
    cmp     dword [g_spec_debug], 0
    je      .cp_dr_next
    lea     rdi, [s_dsp_dbg]        ; DSPARK-DRAFT <slot>: anchor d0 .. d7
    call    muse_print_str
    mov     edi, r13d
    call    muse_print_dec
    lea     rdi, [s_dsp_colon]
    call    muse_print_str
    xor     r14d, r14d
.cp_dbg_lp:
    mov     eax, r12d
    shl     eax, 3
    add     eax, r14d
    mov     edi, [sv_cb_df_drafts + rax*4]
    call    muse_print_dec
    lea     rdi, [s_dsp_sp]
    call    muse_print_str
    inc     r14d
    cmp     r14d, 8
    jb      .cp_dbg_lp
    lea     rdi, [s_dsp_nl]
    call    muse_print_str
.cp_dr_next:
    inc     r12d
    jmp     .cp_dr

.cb_gpu_fault:
    mov     [sv_fault_rc], eax
    mov     dword [sv_gpu_fault], 1
.cb_done:
    call    sv_slog_top             ; close the last step
    call    sv_slog_flush
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; Step log helpers: no-ops unless sv_slog_fd > 0. Preserve every register.
; ---------------------------------------------------------------------------
%macro SLOG_SAVE 0
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
%endmacro
%macro SLOG_RESTORE 0
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
%endmacro

; sv_slog_top: top of a CB step. Closes the pending record (t_end = now) and starts a new one.
sv_slog_top:
    cmp     dword [sv_slog_fd], 0
    jle     .off
    SLOG_SAVE
    call    sv_now_ns
    cmp     dword [sv_slog_pend], 0
    je      .start
    mov     [sv_slog_cur + 24], rax
    mov     rdx, [radix_swa_cut_pages]
    mov     [sv_slog_cur + 88], rdx
    mov     ecx, [sv_slog_n]
    imul    rdi, rcx, 96
    lea     rdi, [sv_slog_buf + rdi]
    lea     rsi, [sv_slog_cur]
    mov     ecx, 12
    rep     movsq
    inc     dword [sv_slog_n]
    mov     dword [sv_slog_pend], 0
    cmp     dword [sv_slog_n], 4096
    jb      .start
    push    rax
    call    sv_slog_flush
    pop     rax
.start:
    mov     [sv_slog_cur + 0], rax
    SLOG_RESTORE
.off:
    ret

; sv_slog_batch: a non-empty batch was built (sv_cb_batch).
sv_slog_batch:
    cmp     dword [sv_slog_fd], 0
    jle     .off
    SLOG_SAVE
    call    sv_now_ns
    mov     [sv_slog_cur + 8], rax
    mov     eax, [sv_cb_batch + SchedBatch.M_total]
    mov     [sv_slog_cur + 32], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_decode_reqs]
    mov     [sv_slog_cur + 36], eax
    mov     r8d, eax
    mov     eax, [sv_cb_batch + SchedBatch.n_prefill_reqs]
    mov     [sv_slog_cur + 40], eax
    add     r8d, eax                ; n_reqs
    mov     eax, [sv_cb_batch + SchedBatch.n_decode_toks]
    mov     [sv_slog_cur + 44], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_prefill_toks]
    mov     [sv_slog_cur + 48], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_attn_tiles]
    mov     [sv_slog_cur + 52], eax
    mov     eax, [sv_cb_batch + SchedBatch.n_lmhead_toks]
    mov     [sv_slog_cur + 56], eax
    mov     eax, [sv_cb_active_cnt]
    mov     [sv_slog_cur + 60], eax
    ; context: max / sum of the batch requests' seq_len (before this step)
    cmp     r8d, SCHED_MAX_REQS
    jbe     .n_ok
    mov     r8d, SCHED_MAX_REQS
.n_ok:
    xor     ecx, ecx
    xor     r9d, r9d                ; max
    xor     r10, r10                ; sum
.lp:
    cmp     ecx, r8d
    jae     .lp_done
    mov     eax, [sv_cb_batch + SchedBatch.req_slots + rcx*4]
    cmp     eax, SV_SCHED_MAX_REQS
    jae     .nx
    imul    rax, rax, SchedReq_size
    mov     eax, [sv_cb_sched_reqs + rax + SchedReq.seq_len]
    add     r10, rax
    cmp     eax, r9d
    cmova   r9d, eax
.nx:
    inc     ecx
    jmp     .lp
.lp_done:
    mov     [sv_slog_cur + 64], r9d
    mov     [sv_slog_cur + 72], r10
    mov     rax, [sv_slog_step]
    mov     [sv_slog_cur + 80], rax
    inc     qword [sv_slog_step]
    mov     dword [sv_slog_cur + 68], 0
    mov     qword [sv_slog_cur + 16], 0
    mov     dword [sv_slog_pend], 1
    SLOG_RESTORE
.off:
    ret

; sv_slog_fwd_done: eax = forward return code (preserved).
sv_slog_fwd_done:
    cmp     dword [sv_slog_fd], 0
    jle     .off
    SLOG_SAVE
    mov     [sv_slog_cur + 68], eax
    call    sv_now_ns
    mov     [sv_slog_cur + 16], rax
    SLOG_RESTORE
.off:
    ret

; sv_slog_flush: write the buffered records (also called before the fault hold).
global sv_slog_flush
sv_slog_flush:
    cmp     dword [sv_slog_fd], 0
    jle     .off
    SLOG_SAVE
    mov     edx, [sv_slog_n]
    test    edx, edx
    jz      .done
    imul    rdx, rdx, 96
    mov     edi, [sv_slog_fd]
    lea     rsi, [sv_slog_buf]
    call    plasm_http_write_all    ; plain write loop (EINTR / short writes)
    mov     dword [sv_slog_n], 0
.done:
    SLOG_RESTORE
.off:
    ret

%ifdef MS_SPX_TP4
; sv_mmap_anon(rdi = byte_len) -> rax = ptr (zero-libc anonymous demand-paged RAM)
sv_mmap_anon:
    mov     rsi, rdi                ; length
    xor     edi, edi                ; addr = NULL
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1                  ; fd = -1
    xor     r9d, r9d                ; offset = 0
    mov     eax, 9                  ; SYS_mmap
    syscall
    ret

sv_ensure_arenas:
    cmp     dword [sv_arenas_inited], 0
    jne     .ea_ret
    mov     rdi, (SV_MAX_CONNS * SV_RX_BUF_SZ)
    call    sv_mmap_anon
    mov     [sv_rx_bufs_ptr], rax
    mov     rdi, (SV_MAX_CONNS * SV_MAX_TOTAL_TOKS * 4)
    call    sv_mmap_anon
    mov     [sv_tok_bufs_ptr], rax
    mov     rdi, (SV_CB_KV_POOL_PAGES * 6 + 64)
    call    sv_mmap_anon
    mov     [sv_cb_full_arena_p], rax
    mov     rdi, (SV_CB_KV_SWA_PAGES * 6 + 64)
    call    sv_mmap_anon
    mov     [sv_cb_swa_arena_p], rax
    mov     rdi, (SV_CB_RADIX_MAX_NODES * 132 + SV_CB_RADIX_HASH_CAP * 16 + 64)
    call    sv_mmap_anon
    mov     [sv_cb_radix_arena_p], rax
    mov     rdi, (SV_SCHED_MAX_PAGES_REQ * 4 + 64)
    call    sv_mmap_anon
    mov     [sv_cb_tmp_full_p], rax
    mov     rdi, (SV_SCHED_MAX_PAGES_REQ * 4 + 64)
    call    sv_mmap_anon
    mov     [sv_cb_tmp_swa_p], rax
    ; Block tables: the scheduler's, in plain cached host memory. Kernels read per-GPU VRAM mirrors that
    ; ergo_cb_forward syncs from these each step (cb_publish_meta); the CPU reads rows here too (ring tracker).
    mov     rdi, (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ * 4)
    call    sv_mmap_anon
    mov     [sv_cb_bt_full_p], rax
    mov     rdi, (SV_SCHED_MAX_REQS * SV_SCHED_MAX_PAGES_REQ * 4)
    call    sv_mmap_anon
    mov     [sv_cb_bt_swa_p], rax
    mov     dword [sv_arenas_inited], 1
.ea_ret:
    ret
%endif

; ============================================================================
; sv_reset_cache - Reinitializes BOTH c=1 & CB KvPools, RadixTrees, Schedulers
; ============================================================================
sv_reset_cache:
%ifdef MS_SPX_TP4
    call    sv_ensure_arenas
%endif
    mov     dword [sv_live_kv_len], 0
    mov     dword [sv_cb_active_cnt], 0
    mov     dword [sv_cb_reserved_pages], 0
    mov     dword [sv_c1_df_committed_pos], 0
    mov     dword [sv_cb_wd_stalls], 0

    ; --- c=1 Fast Path Pools & Scheduler ---
    lea     rdi, [sv_full_pool]
    mov     esi, SV_KV_POOL_PAGES
    lea     rdx, [sv_full_arena]
    call    kv_pool_init

    lea     rdi, [sv_swa_pool]
    mov     esi, SV_KV_POOL_PAGES
    lea     rdx, [sv_swa_arena]
    call    kv_pool_init

    lea     rdi, [sv_radix]
    mov     esi, SV_RADIX_MAX_NODES
    mov     edx, SV_RADIX_HASH_CAP
    lea     rcx, [sv_radix_arena]
    lea     r8, [sv_full_pool]
    lea     r9, [sv_swa_pool]
    call    radix_init

    lea     rax, [sv_sched_reqs]
    mov     [sv_sched_cfg + SchedConfig.reqs], rax
    lea     rax, [sv_bt_full]
    mov     [sv_sched_cfg + SchedConfig.bt_full], rax
    lea     rax, [sv_bt_swa]
    mov     [sv_sched_cfg + SchedConfig.bt_swa], rax
    lea     rax, [sv_full_pool]
    mov     [sv_sched_cfg + SchedConfig.full_pool], rax
    lea     rax, [sv_swa_pool]
    mov     [sv_sched_cfg + SchedConfig.swa_pool], rax
    lea     rax, [sv_radix]
    mov     [sv_sched_cfg + SchedConfig.radix], rax
    mov     dword [sv_sched_cfg + SchedConfig.max_reqs], SV_SCHED_MAX_REQS
%ifdef MS_SPX_TP4
    mov     dword [sv_sched_cfg + SchedConfig.max_pages_req], 64
%else
    mov     dword [sv_sched_cfg + SchedConfig.max_pages_req], SV_SCHED_MAX_PAGES_REQ
%endif
    mov     dword [sv_sched_cfg + SchedConfig.token_budget], 1024
    mov     dword [sv_sched_cfg + SchedConfig.default_draft_b], 8

    lea     rdi, [sv_sched]
    lea     rsi, [sv_sched_cfg]
    call    sched_init

    ; --- c=1..64 Continuous Batching Pools & Scheduler ---
    lea     rdi, [sv_cb_full_pool]
    mov     esi, SV_CB_KV_POOL_PAGES
%ifdef MS_SPX_TP4
    mov     rdx, [sv_cb_full_arena_p]
%else
    lea     rdx, [sv_cb_full_arena]
%endif
    call    kv_pool_init

    lea     rdi, [sv_cb_swa_pool]
    mov     esi, SV_CB_KV_SWA_PAGES
%ifdef MS_SPX_TP4
    mov     rdx, [sv_cb_swa_arena_p]
%else
    lea     rdx, [sv_cb_swa_arena]
%endif
    call    kv_pool_init

    lea     rdi, [sv_cb_radix]
    mov     esi, SV_CB_RADIX_MAX_NODES
    mov     edx, SV_CB_RADIX_HASH_CAP
%ifdef MS_SPX_TP4
    mov     rcx, [sv_cb_radix_arena_p]
%else
    lea     rcx, [sv_cb_radix_arena]
%endif
    lea     r8, [sv_cb_full_pool]
    lea     r9, [sv_cb_swa_pool]
    call    radix_init

    lea     rax, [sv_cb_sched_reqs]
    mov     [sv_cb_sched_cfg + SchedConfig.reqs], rax
%ifdef MS_SPX_TP4
    mov     rax, [sv_cb_bt_full_p]
    mov     [sv_cb_sched_cfg + SchedConfig.bt_full], rax
    mov     rax, [sv_cb_bt_swa_p]
    mov     [sv_cb_sched_cfg + SchedConfig.bt_swa], rax
%else
    lea     rax, [sv_cb_bt_full]
    mov     [sv_cb_sched_cfg + SchedConfig.bt_full], rax
    lea     rax, [sv_cb_bt_swa]
    mov     [sv_cb_sched_cfg + SchedConfig.bt_swa], rax
%endif
    lea     rax, [sv_cb_full_pool]
    mov     [sv_cb_sched_cfg + SchedConfig.full_pool], rax
    lea     rax, [sv_cb_swa_pool]
    mov     [sv_cb_sched_cfg + SchedConfig.swa_pool], rax
    lea     rax, [sv_cb_radix]
    mov     [sv_cb_sched_cfg + SchedConfig.radix], rax
    mov     dword [sv_cb_sched_cfg + SchedConfig.max_reqs], SV_SCHED_MAX_REQS
    mov     dword [sv_cb_sched_cfg + SchedConfig.max_pages_req], SV_SCHED_MAX_PAGES_REQ
    mov     dword [sv_cb_sched_cfg + SchedConfig.token_budget], CB_MAX_M
    mov     dword [sv_cb_sched_cfg + SchedConfig.default_draft_b], 8

    lea     rdi, [sv_cb_sched]
    lea     rsi, [sv_cb_sched_cfg]
    call    sched_init

    ; Clear CbReqState & DFlash2 donor ring tracking slots
    xor     ecx, ecx
.clr_cb_st:
    cmp     ecx, SV_SCHED_MAX_REQS
    jge     .rst_done
    imul    rax, rcx, CbReqState_size
    mov     dword [sv_cb_req_st + rax + CbReqState.conn_idx], -1
    mov     dword [sv_df_ring_valid_lo + rcx*4], 0
    mov     dword [sv_df_ring_valid_hi + rcx*4], 0
    mov     dword [sv_df_ring_n_pages + rcx*4], 0
    mov     qword [sv_df_ring_evict_gen + rcx*8], 0
    inc     ecx
    jmp     .clr_cb_st
.rst_done:
    ret

; ============================================================================
; void muse_serve_loop(uint32_t port [edi])
; Main entry point called from muse_main.asm when `--serve <port>` is passed.
; ============================================================================
; Async-signal-safe SIGINT/SIGTERM handler (zero-libc x86-64).
; Sets sv_stop_flag = 1 without modifying GPRs or flags; kernel restores
; the interrupted context via sv_sig_restorer -> SYS_rt_sigreturn.
sv_sig_handler:
    mov     dword [sv_stop_flag], 1
    ret

sv_sig_restorer:
    mov     eax, 15                 ; SYS_rt_sigreturn
    syscall

ergo_serve_loop:
muse_serve_loop:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; requested port
    mov     dword [sv_stop_flag], 0
    mov     dword [sv_gpu_fault], 0
    mov     dword [sv_listen_fd], -1
    mov     dword [sv_epfd], -1
    mov     qword [sv_req_counter], 0

    ; Ignore SIGPIPE (13) so dropped client connections never kill the server!
    sub     rsp, 32
    mov     qword [rsp + 0], 1      ; sa_handler = SIG_IGN
    mov     qword [rsp + 8], 0      ; sa_flags = 0
    mov     qword [rsp + 16], 0     ; sa_restorer = NULL
    mov     qword [rsp + 24], 0     ; sa_mask = 0
    mov     edi, 13                 ; SIGPIPE
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8                 ; sigsetsize = 8
    mov     eax, 13                 ; SYS_rt_sigaction
    syscall

    ; Catch SIGINT (2) and SIGTERM (15) to drain the active GPU step cleanly.
    ; SA_RESTORER (0x04000000) is required by raw Linux x86-64 rt_sigaction;
    ; omit SA_RESTART so blocking epoll_wait returns -EINTR immediately.
    lea     rax, [sv_sig_handler]
    mov     [rsp + 0], rax          ; sa_handler = sv_sig_handler
    mov     qword [rsp + 8], 0x04000000 ; sa_flags = SA_RESTORER
    lea     rax, [sv_sig_restorer]
    mov     [rsp + 16], rax         ; sa_restorer = sv_sig_restorer
    mov     qword [rsp + 24], 0     ; sa_mask = 0
    mov     edi, 2                  ; SIGINT
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8
    mov     eax, 13                 ; SYS_rt_sigaction
    syscall
    test    rax, rax
    js      .sig_err
    mov     edi, 15                 ; SIGTERM
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8
    mov     eax, 13                 ; SYS_rt_sigaction
    syscall
    test    rax, rax
    js      .sig_err
    add     rsp, 32

    ; 1. Initialize connection slots
    xor     ecx, ecx
.init_conns:
    cmp     ecx, SV_MAX_CONNS
    jge     .init_pools
    imul    rax, rcx, ConnMeta_size
    mov     dword [sv_conns + rax + ConnMeta.fd], -1
    mov     dword [sv_conns + rax + ConnMeta.state], CONN_FREE
    inc     ecx
    jmp     .init_conns

.init_pools:
    ; 2. Initialize FullKvPool, SwaKvPool, RadixTree, Scheduler
    call    sv_reset_cache
%ifdef MS_SPX_TP4
    ; Eagerly initialize CB engine (allocates 131.75 GiB/GPU FP8 KV pool once at startup!)
    call    ergo_cb_init
    test    eax, eax
    js      .cb_init_err
%endif
    ; Exact temperature/top-p sampling: load k_cb_lmhead_sample_topk_ergo.bin
    ; and install ergo_sample_hook as the engine's LM-head token chooser.
    ; Without it the engine stays greedy (argmax) and says so.
    mov     rdi, [g_kern_dir]
    call    ergo_sample_init
    test    eax, eax
    js      .sample_warn
    lea     rax, [ergo_sample_hook]
    mov     [ergo_cb_sample_hook], rax
    lea     rdi, [m_sv_sample_ok]
    cmp     dword [ergo_fast_topk], 0
    je      .sample_msg
    lea     rdi, [m_sv_sample_hist]
.sample_msg:
    call    muse_print_str
    jmp     .sample_done
.sample_warn:
    lea     rdi, [m_sv_sample_warn]
    call    muse_print_str
.sample_done:

    ; Wire SchedBatch scratch pointers (both c=1 and CB)
    lea     rax, [sv_tok_meta]
    mov     [sv_batch + SchedBatch.tok_meta_ptr], rax
    lea     rax, [sv_attn_tiles]
    mov     [sv_batch + SchedBatch.attn_tiles_ptr], rax
    mov     qword [sv_batch + SchedBatch.q_offsets_ptr], 0
    mov     qword [sv_batch + SchedBatch.seq_lens_ptr], 0

    lea     rax, [sv_cb_tok_meta]
    mov     [sv_cb_batch + SchedBatch.tok_meta_ptr], rax
    lea     rax, [sv_cb_attn_tiles]
    mov     [sv_cb_batch + SchedBatch.attn_tiles_ptr], rax
    mov     qword [sv_cb_batch + SchedBatch.q_offsets_ptr], 0
    mov     qword [sv_cb_batch + SchedBatch.seq_lens_ptr], 0

    ; 3. Load in-kernel GPU FSM argmax binary (k_lmhead_reduce_softcap_argmax_fsm.bin)
    ; (Muse k_lmhead_reduce_softcap_argmax_fsm.bin is not loaded for Ergo:
    ;  json_object requests are served unconstrained; sv_fsm_ready stays 0.)
    cmp     dword [sv_stop_flag], 0
    jne     .init_stop

    ; 4. Bind & listen TCP socket via http_epoll.o
    mov     edi, r12d
    lea     rsi, [sv_bound_port]
    call    plasm_http_listen_tcp
    test    rax, rax
    jns     .listen_ok
    lea     rdi, [m_sv_listen_err]
    call    muse_print_str
    mov     eax, 1
    jmp     .ret

.listen_ok:
    mov     [sv_listen_fd], eax

    mov     edi, EPOLL_CLOEXEC
    call    plasm_sys_epoll_create1
    test    rax, rax
    jns     .ep_ok
    lea     rdi, [m_sv_epoll_err]
    call    muse_print_str
    mov     edi, [sv_listen_fd]
    call    plasm_sys_close
    mov     dword [sv_listen_fd], -1
    mov     eax, 1
    jmp     .ret

.ep_ok:
    mov     [sv_epfd], eax

    ; Add listen_fd to epoll with data = 0xFFFFFFFF
    sub     rsp, 16
    mov     dword [rsp], EPOLLIN
    mov     eax, 0xFFFFFFFF
    mov     [rsp + 4], rax
    mov     edi, [sv_epfd]
    mov     esi, EPOLL_CTL_ADD
    mov     edx, [sv_listen_fd]
    mov     rcx, rsp
    call    plasm_sys_epoll_ctl
    add     rsp, 16

    ; Print listening banner
    lea     rdi, [m_sv_start]
    call    muse_print_str
    movzx   edi, word [sv_bound_port]
    call    muse_print_dec
    lea     rdi, [m_sv_nl]
    call    muse_print_str

    ; 5. Main Serving Loop
.main_lp:
    cmp     dword [sv_gpu_fault], 0
    jne     .gpu_fault_hold
    cmp     dword [sv_stop_flag], 0
    jne     .do_shutdown

    ; Count CONN_QUEUED (r14d) + first queued conn (r13d) + CONN_READING (r15d)
    xor     ebx, ebx
    mov     r13d, -1
    xor     r14d, r14d
    xor     r15d, r15d
.find_q:
    cmp     ebx, SV_MAX_CONNS
    jge     .find_q_done
    imul    rax, rbx, ConnMeta_size
    mov     ecx, [sv_conns + rax + ConnMeta.state]
    cmp     ecx, CONN_QUEUED
    jne     .find_chk_rd
    cmp     r13d, 0
    jge     .find_q_inc
    mov     r13d, ebx
.find_q_inc:
    inc     r14d
    jmp     .find_q_next
.find_chk_rd:
    cmp     ecx, CONN_READING
    jne     .find_q_next
    inc     r15d
.find_q_next:
    inc     ebx
    jmp     .find_q

.find_q_done:
    ; Poll epoll
    mov     edi, 20
    test    r15d, r15d
    jz      .chk_q_poll
    mov     edi, 1
    jmp     .do_poll
.chk_q_poll:
    test    r14d, r14d
    jz      .do_poll
    xor     edi, edi
.do_poll:
    call    sv_poll_epoll
    cmp     dword [sv_stop_flag], 0
    jne     .do_shutdown

    ; Drain any in-flight CONN_READING sockets so concurrent
    ; c=4..64 waves enter sv_cb_run_engine together in the very first batch!
    xor     ebp, ebp                ; drain_iters = 0
.drain_lp:
    xor     ebx, ebx
    mov     r13d, -1
    xor     r14d, r14d
    xor     r15d, r15d
.dr_scan:
    cmp     ebx, SV_MAX_CONNS
    jge     .dr_scan_done
    imul    rax, rbx, ConnMeta_size
    mov     ecx, [sv_conns + rax + ConnMeta.state]
    cmp     ecx, CONN_QUEUED
    jne     .dr_chk_rd
    cmp     r13d, 0
    jge     .dr_q_inc
    mov     r13d, ebx
.dr_q_inc:
    inc     r14d
    jmp     .dr_next
.dr_chk_rd:
    cmp     ecx, CONN_READING
    jne     .dr_next
    inc     r15d
.dr_next:
    inc     ebx
    jmp     .dr_scan
.dr_scan_done:
    test    r15d, r15d
    jz      .dispatch_ready
    cmp     ebp, 15
    jge     .dispatch_ready
    inc     ebp
    mov     edi, 1
    call    sv_poll_epoll
    cmp     dword [sv_stop_flag], 0
    jne     .do_shutdown
    jmp     .drain_lp

.dispatch_ready:
    cmp     dword [sv_gpu_fault], 0
    jne     .gpu_fault_hold
    cmp     dword [sv_stop_flag], 0
    jne     .do_shutdown
    test    r14d, r14d
    jz      .main_lp
%ifndef MS_SPX_TP4
    cmp     r14d, 1
    je      .run_c1_fast
%endif
    ; c >= 2 (or c >= 1 in native 4x SPX TP4/EP4) -> True Continuous Batching Engine!
    call    sv_cb_run_engine
    cmp     dword [sv_gpu_fault], 0
    jne     .gpu_fault_hold
    jmp     .main_lp

%ifdef ERGO_SERVE_MUSE_LEGACY
.run_c1_fast:
    ; c = 1 fast path -> zero-overhead 128/128 bit-exact CLI parity!
    mov     edi, r13d
    call    sv_execute_request
    cmp     dword [sv_gpu_fault], 0
    jne     .gpu_fault_hold
    jmp     .main_lp
%endif

.do_shutdown:
    cmp     dword [sv_gpu_fault], 0
    jne     .gpu_fault_hold
    lea     rdi, [m_sv_shutdown]
    call    muse_print_str
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .gpu_fault_hold
    ; Close any open client sockets
    xor     ebx, ebx
.cls_lp:
    cmp     ebx, SV_MAX_CONNS
    jge     .close_ep
    mov     edi, ebx
    call    sv_close_conn
    inc     ebx
    jmp     .cls_lp
.close_ep:
    mov     edi, [sv_epfd]
    call    plasm_sys_close
    mov     dword [sv_epfd], -1
.close_listen:
    mov     edi, [sv_listen_fd]
    call    plasm_sys_close
    mov     dword [sv_listen_fd], -1
    xor     eax, eax                ; SV_RET_OK = 0 (clean drain)
    jmp     .ret

.init_stop:
    lea     rdi, [m_sv_shutdown]
    call    muse_print_str
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .gpu_fault_hold
    xor     eax, eax                ; SV_RET_OK = 0 (clean drain before listen)
    jmp     .ret

.sig_err:
    add     rsp, 32
    lea     rdi, [m_sv_sig_err]
    call    muse_print_str
    mov     eax, 1                  ; SV_RET_INIT_ERR = 1 (no GPU work pending)
    jmp     .ret

.cb_init_err:
    lea     rdi, [m_sv_cb_err]
    call    muse_print_str
    mov     eax, 1                  ; SV_RET_INIT_ERR = 1 (no GPU work pending)
    jmp     .ret

.gpu_fault_hold:
    ; Failed GPU wait/sync: do NOT re-sync, reuse buffers, or call normal teardown.
    ; Close listening fds so no new work enters, and return status 2 to hold idle.
    lea     rdi, [m_sv_gpu_fault]
    call    muse_print_str
    call    sv_fault_record
    call    sv_slog_top
    call    sv_slog_flush
    call    sv_close_all_clients
    push    rax
    lea     rdi, [m_fr_closed]
    call    muse_print_str
    pop     rdi
    call    muse_print_dec
    lea     rdi, [m_fr_nl]
    call    muse_print_str
    mov     edi, [sv_epfd]
    test    edi, edi
    js      .gf_chk_listen
    call    plasm_sys_close
    mov     dword [sv_epfd], -1
.gf_chk_listen:
    mov     edi, [sv_listen_fd]
    test    edi, edi
    js      .gf_ret
    call    plasm_sys_close
    mov     dword [sv_listen_fd], -1
.gf_ret:
    mov     eax, 2                  ; SV_RET_GPU_FAULT = 2 (hold idle, skip kfd_mgpu_fini)

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
