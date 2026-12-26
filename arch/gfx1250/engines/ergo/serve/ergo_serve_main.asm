; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_serve_main.asm
; Entry point of ergo_serve_kfd: Ergo (Amazon-FMR/Ergo) TP4/EP4 serving on
; 4x gfx1250 through the forked Muse Spark continuous-batching engine.
;
; Usage (Muse-compatible positional layout):
;   ergo_serve_kfd <model_dir> [n_shards=65] [n_gpus=4] [--serve <port>]
;                  [--kern-dir <dir>] [--load-only]
;   model_dir default /mnt/data/models/Ergo. n_shards is accepted for CLI
;   compatibility (safetensors_ergo.asm opens model-0000N-of-00065 itself).
;   n_gpus must be 4 (TP4/EP4 only). --kern-dir: directory holding every
;   kernel .bin the engine loads (default: directory of this executable,
;   i.e. ergo/serve/build/). Without --serve the process loads the model,
;   initialises the engine and exits (smoke test).
;
; Flow: kfd_mgpu_init(4) -> ergo_load_model (safetensors_ergo.asm: TP4/EP4
; split, wqkv per-rank slicing, transposes) -> per-layer residual
; coefficients bc = sigmoid(s), rc = sqrt(1 - bc^2) in place
; (k_ergo_init_res_coeff, as ergo_main.asm) -> ergo_cb_init -> muse_serve_loop
; (ergo_serve.asm) with g_dflash2_dir = 0 (no drafter).
;
; Also provides the symbols the forked serve layer references from Muse's
; muse_main.asm: g_n_gpus, g_dflash2_dir, g_kern_dir, g_vocab_per_gpu,
; g_argmax_vals/ids, g_draft_len, muse_print_*, and stubs for the c=1 /
; legacy chunked-prefill / DFlash2 entry points (never reached on the TP4 CB
; path; they return -38 so a stray call fails loudly instead of corrupting).
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "ergo_serve_consts.inc"
%include "scheduler_consts.inc"
%include "ergo_batch_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini
extern ergo_fault_lamp_skip
extern sv_slog_fd
extern ergo_kstamp_period
extern ergo_kstamp_path
extern ergo_attn_pf
extern ergo_dense_gl
extern ergo_shtp_min_m
extern ergo_attn_verify
extern ergo_embed_gpu
extern g_dsp_smd_on
extern g_dsp_attn2
extern ergo_blend_f32
extern ergo_pf_overlap
extern ergo_pf_split_cap
extern ergo_moe_v3, ergo_moe_df, ergo_moe_fused, ergo_moe_fused_c4
extern ergo_pf16
extern ergo_attn_bf16
extern ergo_attn_bf16kv
extern ergo_fast_topk, g_dsp_fast_markov, g_dsp_lm_rows, g_dsp_fast_norm, ergo_lm_dense
extern ergo_ar_ov, ergo_sh_q2, ergo_shq2_max, ergo_swa1_min, ergo_router_fused, ergo_qkv_fused, ergo_swa_fused, ergo_swa_wave, ergo_qkv_tiles, ergo_router_big, ergo_scat_shadd, ergo_attn_gl
extern ergo_sh8
extern sched_fast_radix, sched_h1, sched_h1_limit, sched_mixed_cap, sched_pd_interval, sched_swa_trim_keep
extern sched_swa_ckpt, sched_swa_radix_commit_first, sched_evict_batch
extern ergo_gw, ergo_gw_tgt, ergo_gw_pf_tgt, ergo_gw_ord, ergo_sm_ov, ergo_ar_tail, ergo_ar1w_max
extern ergo_ar_push_attn, ergo_ar_push_ffn, ergo_ar_push_sh, ergo_ar_own_attn, ergo_ar_own_ffn, ergo_ar_own_img
extern g_q2_want
extern ergo_cb_dspark_init
extern g_dsp_k
extern ergo_lamp_err_read
extern ergo_load_model
extern ergo_get_layer
extern g_ergo_vram_per_gpu
extern g_ergo_embed_host
extern ergo_cb_init
extern ergo_cb_forward
extern ergo_cb_get_hidden
extern ergo_cb_debug_layers
extern ergo_mono, ergo_mono_cut, ergo_mono_sliding, ergo_mono_global, ergo_mono_reqs, ergo_mono_off
extern muse_serve_loop

%define SYS_readlink        89
%ifndef SYS_open
%define SYS_open            2
%endif
%ifndef SYS_close
%define SYS_close           3
%endif
%define SYS_madvise         28
%define MADV_WILLNEED       3
%define SYS_nanosleep       35
%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define ST_MAX_PROMPT       2048            ; selftest prompt cap (tokens)
%define ST_PAGES_REQ        4096            ; selftest block table: 4096 pages = 65536 tokens

global _start
global g_n_gpus
global g_dflash2_dir
global g_kern_dir
global g_vocab_per_gpu
global g_argmax_vals
global g_argmax_ids
global g_draft_len
global g_spec_al100
global g_spec_debug
global muse_print_str
global muse_print_hex64
global muse_print_dec
global muse_forward_token
global muse_forward_b8
global muse_serve_reset_lamport
global muse_serve_get_logits_local
global df_draft_b8
global muse_prefill_init
global muse_prefill_chunked_816b
global muse_prefill_set_df_committed_pos

section .rodata
msg_banner:     db '[ERGO-SERVE] Ergo 1.1T-A55B MXFP4, 4x gfx1250 TP4/EP4, continuous batching (forked Muse Spark engine)',10,0
msg_usage:      db 'usage: ergo_serve_kfd <model_dir> [n_shards=65] [n_gpus=4] [--serve <port>] [--kern-dir <dir>] [--load-only]',10
                db '       [--layers N] [--dump <file>] [--selftest <n_gen> <tok0> [tok1 ...]]  (must be last)',10,0
msg_st_pf:      db '[ERGO-SELFTEST] prefill M=',0
msg_st_tok:     db 'TOK ',0
msg_st_us:      db ' us=',0
msg_st_sp:      db ' ',0
msg_st_err:     db '[ERGO-SELFTEST] ergo_cb_forward failed err=-',0
msg_st_dump:    db '[ERGO-SELFTEST] wrote GPU0 x_hidden F32 [M, 8192] of the prefill to ',0
msg_st_done:    db '[ERGO-SELFTEST] done',10,0
s_layers:       db '--layers',0
s_step_log:     db '--step-log',0
s_kstamp:       db '--kstamp',0
s_fault_lamp:   db '--fault-lamp-skip',0
s_attn_pf:      db '--attn-pf',0
s_dense_gl:     db '--dense-gl',0
s_shtp:         db '--shtp-min-m',0
s_attn_verify:  db '--attn-verify',0
s_embed_gpu:    db '--embed-gpu',0
s_dsp_smd:      db '--dsp-smd',0
s_blend_f32:    db '--blend-f32',0
s_pf_ovl:       db '--pf-overlap',0
s_pf_cap:       db '--pf-split-cap',0
s_moe_v3:       db '--moe-v3',0
s_pf16:         db '--pf16',0
s_attn_bf16:    db '--attn-bf16',0
s_attn_bf16kv:  db '--attn-bf16kv',0
s_ar_ov:        db '--ar-ov',0
s_dspark:       db '--dspark',0
s_spec_k:       db '--spec-k',0
s_spec_al:      db '--spec-al',0
s_spec_dbg:     db '--spec-debug',0
; --flag <u32>: stored as is (int_flag_tbl)
s_fast_radix:   db '--fast-radix',0
s_sched_h1:     db '--sched-h1',0
s_h1_limit:     db '--h1-limit',0
s_mixed_cap:    db '--mixed-cap',0
s_pd_int:       db '--pd-interval',0
s_swa_keep:     db '--swa-keep',0
s_swa_ckpt:     db '--swa-ckpt',0
s_swa_cf:       db '--swa-commit-first',0
s_evict_b:      db '--evict-batch',0
s_gw:           db '--attn-maps',0
s_gw_tgt:       db '--attn-maps-wg',0
s_gw_pf_tgt:    db '--attn-maps-pf-wg',0
s_gw_ord:       db '--attn-maps-order',0
s_sm_ov:        db '--small-overlap',0
s_ar_tail:      db '--ar-tail',0
s_ar1w_max:     db '--ar1w-max',0
s_moe_df:       db '--moe-df',0
s_ar_push_a:    db '--ar-push-attn',0
s_ar_push_f:    db '--ar-push-ffn',0
s_ar_push_s:    db '--ar-push-sh',0
s_ar_own_a:     db '--ar-own-attn',0
s_ar_own_f:     db '--ar-own-ffn',0
s_ar_own_i:     db '--ar-own-img',0
s_sh_q2:        db '--sh-q2',0
s_sh8:          db '--sh8',0
s_router_fused: db '--router-fused',0
s_router_big:   db '--router-big',0
s_scat_shadd:   db '--scat-shadd',0
s_attn_gl:      db '--attn-gl',0
s_shq2_max:     db '--sh-q2-max',0
s_swa1_min:     db '--swa-one-split',0
s_dsp_attn2:    db '--dsp-attn2',0
s_fast_topk:    db '--fast-topk',0
s_dsp_mk:       db '--dsp-fast-markov',0
s_dsp_lmr:      db '--dsp-lm-rows',0
s_dsp_fnorm:    db '--dsp-fast-norm',0
s_lm_dense:     db '--lm-dense',0
s_qkvf:         db '--qkv-fused',0
s_swaf:         db '--swa-fused',0
s_swaw:         db '--swa-wave',0
s_qkvt:         db '--qkv-tiles',0
s_moe_fused:    db '--moe-fused',0
s_moe_fused_c4: db '--moe-fused-c4',0
s_mono:         db '--mono',0
s_mono_cut:     db '--mono-cut',0
s_mono_sl:      db '--mono-sliding',0
s_mono_gl:      db '--mono-global',0
s_mono_reqs:    db '--mono-reqs',0
s_mono_off:     db '--mono-off',0
s_attn:         db 'attn',0
s_ffn:          db 'ffn',0
s_all:          db 'all',0
align 8
int_flag_tbl:
    dq s_fast_radix, sched_fast_radix   ; 1: radix appends resume at the request's tail node, 0: walk from the root
    dq s_sched_h1,   sched_h1           ; 1: prefill shortest-remaining-first with aging, 0: slot order
    dq s_h1_limit,   sched_h1_limit     ; steps a prefill may be passed over before it goes first
    dq s_mixed_cap,  sched_mixed_cap    ; rows of a step while any request decodes
    dq s_pd_int,     sched_pd_interval  ; decode-only steps after a prefill step (0 = none)
    dq s_swa_keep,   sched_swa_trim_keep ; SWA pages kept before a cached prompt end (0 = all)
    dq s_swa_ckpt,   sched_swa_ckpt     ; strict SWA trim with a kept window in front of every N-th page (power of two), 0: legacy trim
    dq s_swa_cf,     sched_swa_radix_commit_first ; 1: commit a prefill's SWA pages before eviction (needed by --swa-ckpt)
    dq s_evict_b,    sched_evict_batch  ; extra pages every eviction frees
    dq s_gw,         ergo_gw            ; 1: balanced splits on the global layers (work maps), 0: one split count for all tiles
    dq s_gw_tgt,     ergo_gw_tgt        ; workgroups of the decode / verify tiles
    dq s_gw_pf_tgt,  ergo_gw_pf_tgt     ; workgroups of the prefill tiles
    dq s_gw_ord,     ergo_gw_ord        ; prefill map order: 0 = tile by tile, 1 = split by split
    dq s_sm_ov,      ergo_sm_ov         ; 1: small steps overlap the shared expert with the router
    dq s_ar_tail,    ergo_ar_tail       ; 1: all-reduce, residual blend and norms in one kernel, 0: separate kernels
    dq s_sh_q2,      ergo_sh_q2         ; 1: token-parallel steps run the shared expert on a second AQL queue, beside the experts
    dq s_sh8,        ergo_sh8           ; shared expert of token-parallel steps: 1: MXFP8 (weights converted at start), 2: BF16, k_cb_sh16_* at 65 - 256 rows a GPU
    dq s_router_fused, ergo_router_fused ; 1: small steps (<= 224 rows) run router GEMM, top-8 and expert buckets as one dispatch
    dq s_router_big, ergo_router_big    ; larger steps of up to this many rows (at most 2,048; 0 = off) do so too, with 64-row router tiles
    dq s_scat_shadd, ergo_scat_shadd    ; steps of up to this many rows with the shared expert on the second queue (0 = off): one kernel scatters and adds it
    dq s_shq2_max,   ergo_shq2_max      ; ... in steps of up to this many rows
    dq s_swa1_min,   ergo_swa1_min      ; sliding-window layers take one KV split in steps of more rows than this (0 = never)
    dq s_fast_topk,  ergo_fast_topk     ; 1: one-pass top-K sampling kernel for the target and the drafter
    dq s_dsp_mk,     g_dsp_fast_markov  ; 1: the drafter's Markov bias on the matrix units
    dq s_dsp_lmr,    g_dsp_lm_rows      ; 1: the drafter's final norm and LM head run on the K drafted rows of a request, 0: on all 8
    dq s_dsp_fnorm,  g_dsp_fast_norm    ; 1: the drafter's residual add + norm with all loads in flight at once (same bits)
    dq s_lm_dense,   ergo_lm_dense      ; 1: LM heads of 17..48 / 49..96 rows through k_cb_lmhead_m48 / m96_ergo, larger ones through ergo_dense_lmhead
    dq s_qkvf,       ergo_qkv_fused     ; 1: steps of up to 224 rows compute QKV, norms, RoPE and the KV write in one kernel
    dq s_attn_gl,    ergo_attn_gl       ; N > 0: global-layer attention of decode / verify tiles through k_cb_attn_gl_bf16 in about N workgroups (at most 512)
    dq s_swaf,       ergo_swa_fused     ; 1: small steps without prefill tiles run sliding-window attention as one kernel, without a merge
    dq s_qkvt,       ergo_qkv_tiles     ; other steps of up to this many rows, but not 1,025..1,920: the same in row tiles (0 = off)
    dq s_swaw,       ergo_swa_wave      ; other steps of up to this many rows: sliding-window attention as one kernel without key splits (0 = off)
    dq s_ar1w_max,   ergo_ar1w_max      ; ... with the one-hop single-wave kernel for steps of up to this many rows
    dq s_moe_df,     ergo_moe_df        ; 1: expert down GEMM without a barrier behind the up GEMM (per-tile flags), 0: with one
    dq s_moe_fused,  ergo_moe_fused     ; steps of at least this many rows run the expert up and down GEMMs as one dispatch (0 = off)
    dq s_moe_fused_c4, ergo_moe_fused_c4 ; 1: with --moe-fused, workgroups in clusters of 4 that share weight reads
    dq s_dsp_attn2,  g_dsp_attn2        ; 1: drafter attention by one-wave splits (k_dsp_attn_bf16), 0: k_dsp_gqa_splitkv
    dq s_ar_push_a,  ergo_ar_push_attn  ; steps of up to this many rows: o_proj pushes its partials to all GPUs (0 = off)
    dq s_ar_push_s,  ergo_ar_push_sh    ; ... the shared expert's down projection does (small steps, 0 = off)
    dq s_ar_push_f,  ergo_ar_push_ffn   ; ... the expert scatter does, fused with the all-reduce and the tail (0 = off)
    dq s_ar_own_a,   ergo_ar_own_attn   ; larger steps of up to this many rows: o_proj pushes quarter r of its partials to GPU r (0 = off)
    dq s_ar_own_f,   ergo_ar_own_ffn    ; ... the expert scatter does, with the shared expert's rows added (0 = off)
    dq s_ar_own_i,   ergo_ar_own_img    ; GEMM image of --ar-own-attn (test only, 0 = by rows)
    dq s_mono,       ergo_mono          ; steps of up to this many rows (at most 16) run a layer as one resident kernel (0 = off)
    dq s_mono_sl,    ergo_mono_sliding  ; ... on sliding-window layers
    dq s_mono_gl,    ergo_mono_global   ; ... on global layers
    dq s_mono_reqs,  ergo_mono_reqs     ; ... steps of up to this many requests
    dq s_mono_off,   ergo_mono_off      ; ... bit M set: not at M rows
    dq 0
msg_dsp_ok:     db '[ERGO-SERVE] DSpark drafter on: verify rows = K + 1',10,0
msg_dsp_syn:    db '[ERGO-SERVE] synthetic acceptance (--spec-al): accepted positions emit the drafts',10,0
msg_dsp_err:    db '[ERGO-SERVE] ERR: ergo_cb_dspark_init failed',10,0
msg_dsp_k:      db '[ERGO-SERVE] ERR: --spec-k must be 1..7, --spec-al 1.00..K+1',10,0
msg_st_lamp:    db ' lamport_err=',0   ; test only: rank 3 skips its N-th fused 1-hop all-reduce
s_dump:         db '--dump',0
s_selftest:     db '--selftest',0
msg_ngpu:       db '[ERGO-SERVE] ERR: n_gpus must be 4 (TP4/EP4)',10,0
msg_kfd_err:    db '[ERGO-SERVE] ERR: kfd_mgpu_init(4) failed',10,0
msg_load_err:   db '[ERGO-SERVE] ERR: ergo_load_model failed',10,0
msg_load_ok:    db '[ERGO-SERVE] weights loaded',10,0
msg_vram_1:     db '[ERGO-SERVE] GPU',0
msg_vram_2:     db ' weights_MiB=',0
msg_res_err:    db '[ERGO-SERVE] ERR: residual-coefficient init failed',10,0
msg_cb_err:     db '[ERGO-SERVE] ERR: ergo_cb_init failed',10,0
msg_kdir:       db '[ERGO-SERVE] kernel dir: ',0
msg_ready:      db '[ERGO-SERVE] engine ready',10,0
msg_noserve:    db '[ERGO-SERVE] no --serve <port>: load + init smoke test done',10,0
msg_serve_err:  db '[ERGO-SERVE] serve loop init error',10,0
msg_serve_hold: db '[ERGO-SERVE] serve loop: GPU wait failed; holding idle for inspection',10,0
msg_drain:      db '[ERGO-SERVE] serve loop drained cleanly',10,0
msg_stub:       db '[ERGO-SERVE] FATAL: Muse-only entry point called (not ported): ',0
s_fwd_tok:      db 'muse_forward_token',10,0
s_fwd_b8:       db 'muse_forward_b8',10,0
s_df_b8:        db 'df_draft_b8',10,0
s_pf_chunk:     db 'muse_prefill_chunked_816b',10,0
msg_nl:         db 10,0
s_serve:        db '--serve',0
s_kdir:         db '--kern-dir',0
s_loadonly:     db '--load-only',0
s_proc_exe:     db '/proc/self/exe',0
def_model_dir:  db '/mnt/data/models/Ergo',0
hex_digits:     db '0123456789abcdef'

align 16
bin_init_res:
    incbin "build/k_ergo_init_res_coeff.bin"
bin_init_res_end:

section .data
align 8
g_n_gpus:           dd 4
g_draft_len:        dd 1                ; no drafter: 1 token per decode step; DSpark: K + 1 verify rows
g_spec_al100:       dd 0                ; > 0: synthetic acceptance at AL = g_spec_al100 / 100 (--spec-al)
g_dsp_dir_arg:      dq 0                ; --dspark <dir>
g_spec_debug:       dd 0                ; --spec-debug: print draft blocks
                    dd 0
g_spec_k_arg:       dd 6                ; --spec-k (draft tokens a step)
                    dd 0
g_vocab_per_gpu:    dd MS_VOCAB_PER_GPU
                    dd 0
g_dflash2_dir:      dq 0                ; 0 = no drafter (draft_b = 1)
g_kern_dir:         dq 0
g_argmax_vals:      dq 0                ; c=1 path buffers (unused on the CB path)
g_argmax_ids:       dq 0

section .bss
alignb 8
g_model_dir:        resq 1
g_serve_port:       resd 1
g_load_only:        resd 1
g_kdesc_init_res:   resq 1
g_res_ka:           resq 1
g_exe_dir:          resb 4096
g_num_buf:          resb 32
g_selftest:         resd 1
g_st_ngen:          resd 1
g_st_nprompt:       resd 1
g_dump_path:        resq 1
g_st_bt_full:       resq 1
g_st_bt_swa:        resq 1
g_st_ts:            resq 4
g_st_rc:            resd 1      ; run_selftest result: 0 ok, -22 setup, other < 0 GPU failure
alignb 16
g_st_args:          resb CbFwdArgs_size
g_st_prompt:        resd ST_MAX_PROMPT
g_st_tok_ids:       resd ST_MAX_PROMPT
g_st_tok_meta:      resq ST_MAX_PROMPT
g_st_tiles:         resb (16 * (ST_MAX_PROMPT / 8))
g_st_out:           resd ST_MAX_PROMPT

section .text

; muse_print_str(rdi = zero-terminated string) -> stdout
muse_print_str:
    push    rsi
    push    rdx
    push    rcx
    push    r11
    push    rax
    push    rdi
    mov     rsi, rdi
    xor     edx, edx
.lp:
    cmp     byte [rsi + rdx], 0
    je      .wr
    inc     rdx
    jmp     .lp
.wr:
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdi
    pop     rax
    pop     r11
    pop     rcx
    pop     rdx
    pop     rsi
    ret

; muse_print_dec(rdi = u64)
muse_print_dec:
    push    rbx
    push    rcx
    push    rdx
    push    rax
    push    rdi
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .lp
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .pr
.lp:
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .lp
.pr:
    mov     rdi, rbx
    call    muse_print_str
    pop     rdi
    pop     rax
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; muse_print_hex64(rdi = u64) -> "0x" + 16 hex digits
muse_print_hex64:
    push    rbx
    push    rcx
    push    rdx
    push    rax
    push    rdi
    lea     rbx, [g_num_buf]
    mov     byte [rbx], '0'
    mov     byte [rbx + 1], 'x'
    mov     rax, rdi
    mov     ecx, 2                  ; output position 2..17
.lp:
    mov     rdx, rax
    shr     rdx, 60
    lea     r8, [hex_digits]
    mov     dl, [r8 + rdx]
    mov     [rbx + rcx], dl
    shl     rax, 4
    inc     ecx
    cmp     ecx, 18
    jb      .lp
    mov     byte [rbx + 18], 0
    mov     rdi, rbx
    call    muse_print_str
    pop     rdi
    pop     rax
    pop     rdx
    pop     rcx
    pop     rbx
    ret

atoi_u32:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    cmp     dl, '0'
    jb      .ret
    cmp     dl, '9'
    ja      .ret
    imul    eax, eax, 10
    sub     edx, '0'
    add     eax, edx
    inc     rdi
    jmp     .lp
.ret:
    ret

; parse_x100(rdi = "3.96" | "4" | "3.9") -> eax = value * 100 (two decimals, rest ignored)
parse_x100:
    push    rbx
    call    atoi_u32                ; integer part; rdi left at the first non-digit
    imul    ebx, eax, 100
    cmp     byte [rdi], '.'
    jne     .px_done
    inc     rdi
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .px_done
    imul    eax, eax, 10
    add     ebx, eax
    inc     rdi
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .px_done
    add     ebx, eax
.px_done:
    mov     eax, ebx
    pop     rbx
    ret

; streq(rdi, rsi) -> eax = 1 if equal
streq:
.lp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

; --- Stubs for Muse-only entry points referenced by the forked serve layer ---
stub_fail:
    push    rdi
    lea     rdi, [msg_stub]
    call    muse_print_str
    pop     rdi
    call    muse_print_str
    mov     eax, -38
    ret

muse_forward_token:
    lea     rdi, [s_fwd_tok]
    jmp     stub_fail
muse_forward_b8:
    lea     rdi, [s_fwd_b8]
    jmp     stub_fail
df_draft_b8:
    lea     rdi, [s_df_b8]
    jmp     stub_fail
muse_prefill_chunked_816b:
    lea     rdi, [s_pf_chunk]
    jmp     stub_fail
muse_prefill_init:
    xor     eax, eax                ; legacy chunked prefill: nothing to initialise
    ret
muse_prefill_set_df_committed_pos:
    ret
muse_serve_reset_lamport:
    ret                             ; c=1 Lamport inboxes do not exist in this engine
muse_serve_get_logits_local:
    xor     eax, eax
    ret

; init_res_coeffs -> eax = 0 or < 0
; For every layer and GPU: (bc, rc) = f(scale) in place: the loader put the raw
; post_*_residual.scale in .attn_res_bc / .ffn_res_bc and allocated .*_res_rc.
init_res_coeffs:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; kernel image in coherent GTT (+32 KiB guard added by kfd_mgpu_alloc_shared)
    mov     rdi, (bin_init_res_end - bin_init_res)
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [g_kdesc_init_res], rax
    mov     rdi, rax
    lea     rsi, [bin_init_res]
    mov     rcx, (bin_init_res_end - bin_init_res)
    rep     movsb
    ; kernargs: 4 GPUs x 2 x 32 B per layer, one layer at a time
    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [g_res_ka], rax
    sfence

    xor     r12d, r12d              ; layer
.lay_lp:
    xor     ebx, ebx                ; gpu
.gpu_lp:
    mov     edi, ebx
    mov     esi, r12d
    call    ergo_get_layer
    mov     r13, rax
    xor     r15d, r15d              ; 0 = attn, 1 = ffn
.half_lp:
    ; ka = g_res_ka + (gpu * 2 + half) * 64
    lea     eax, [rbx * 2 + r15]
    shl     eax, 6
    mov     r14, [g_res_ka]
    add     r14, rax
    mov     rcx, [r13 + ErgoLayer.attn_res_bc]
    mov     rdx, [r13 + ErgoLayer.attn_res_rc]
    test    r15d, r15d
    jz      .h_ok
    mov     rcx, [r13 + ErgoLayer.ffn_res_bc]
    mov     rdx, [r13 + ErgoLayer.ffn_res_rc]
.h_ok:
    test    rcx, rcx
    jz      .fail
    test    rdx, rdx
    jz      .fail
    mov     [r14 + 0x00], rcx       ; bc_out
    mov     [r14 + 0x08], rdx       ; rc_out
    mov     [r14 + 0x10], rcx       ; scale_in (in place)
    mov     dword [r14 + 0x18], MS_HIDDEN
    mov     dword [r14 + 0x1C], 0
    sfence
    mov     edi, ebx
    mov     rsi, [g_kdesc_init_res]
    mov     rdx, r14
    mov     ecx, MS_HIDDEN
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     r15d
    cmp     r15d, 2
    jl      .half_lp
    inc     ebx
    cmp     ebx, 4
    jl      .gpu_lp
    call    kfd_mgpu_sync_all       ; kernargs are reused by the next layer
    test    rax, rax
    js      .gpu_fail
    inc     r12d
    cmp     r12d, MS_N_LAYER
    jl      .lay_lp
    xor     eax, eax
    jmp     .ret
.gpu_fail:
    mov     eax, -2                 ; GPU work may still be queued: caller must not tear down
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; run_selftest: one request (slot 0) through ergo_cb_forward without the HTTP
; layer. Prefill the prompt (LM row = last token), then n_gen-1 greedy decode
; steps. Prints "TOK <i> <id> us=<step us>". --layers N runs only layers
; 0..N-1; --dump <file> writes GPU0 x_hidden F32 [M, 8192] after the prefill
; (compare with tools/ergo_ref_layers.py).
; ----------------------------------------------------------------------------
st_now_us:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_st_ts]
    syscall
    mov     rax, [g_st_ts]
    imul    rax, rax, 1000000
    mov     rcx, rax
    mov     rax, [g_st_ts + 8]
    xor     edx, edx
    mov     r8d, 1000
    div     r8
    add     rax, rcx
    ret

run_selftest:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    ; zero-copy block tables in coherent GTT: identity pages for slot 0
    mov     rdi, (ST_PAGES_REQ * 4)
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [g_st_bt_full], rax
    mov     rdi, (ST_PAGES_REQ * 4)
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail
    mov     [g_st_bt_swa], rax
    xor     ecx, ecx
.bt_lp:
    mov     rdx, [g_st_bt_full]
    mov     [rdx + rcx*4], ecx
    mov     rdx, [g_st_bt_swa]
    mov     [rdx + rcx*4], ecx
    inc     ecx
    cmp     ecx, ST_PAGES_REQ
    jl      .bt_lp
    sfence

    ; ---- prefill ----
    mov     r12d, [g_st_nprompt]        ; M
    xor     ecx, ecx
.pf_fill:
    lea     rdx, [g_st_prompt]
    mov     eax, [rdx + rcx*4]
    lea     rdx, [g_st_tok_ids]
    mov     [rdx + rcx*4], eax
    lea     rdx, [g_st_tok_meta]
    mov     qword [rdx + rcx*8], rcx    ; seq_pos = i, req_slot = 0
    inc     ecx
    cmp     ecx, r12d
    jl      .pf_fill
    ; tiles of 8: {tok_offset, seq_pos, req_slot, tile_m}
    xor     ecx, ecx                    ; tok offset
    xor     r13d, r13d                  ; n_tiles
.pf_tiles:
    cmp     ecx, r12d
    jge     .pf_tiles_done
    mov     eax, r13d
    shl     eax, 4
    lea     rdx, [g_st_tiles]
    add     rdx, rax
    mov     [rdx + 0], ecx
    mov     [rdx + 4], ecx
    mov     dword [rdx + 8], 0
    mov     eax, r12d
    sub     eax, ecx
    cmp     eax, 8
    jbe     .tm_ok
    mov     eax, 8
.tm_ok:
    mov     [rdx + 12], eax
    add     ecx, 8
    inc     r13d
    jmp     .pf_tiles
.pf_tiles_done:
    lea     rdi, [msg_st_pf]
    call    muse_print_str
    mov     edi, r12d
    call    muse_print_dec
    lea     rdi, [msg_nl]
    call    muse_print_str

    lea     rbx, [g_st_args]
    lea     rax, [g_st_tok_ids]
    mov     [rbx + CbFwdArgs.tok_ids], rax
    lea     rax, [g_st_tok_meta]
    mov     [rbx + CbFwdArgs.tok_meta], rax
    lea     rax, [g_st_tiles]
    mov     [rbx + CbFwdArgs.attn_tiles], rax
    mov     rax, [g_st_bt_full]
    mov     [rbx + CbFwdArgs.bt_full], rax
    mov     rax, [g_st_bt_swa]
    mov     [rbx + CbFwdArgs.bt_swa], rax
    lea     rax, [g_st_out]
    mov     [rbx + CbFwdArgs.out_preds], rax
    mov     [rbx + CbFwdArgs.M], r12d
    mov     [rbx + CbFwdArgs.n_tiles], r13d
    mov     dword [rbx + CbFwdArgs.max_reqs], 1
    mov     dword [rbx + CbFwdArgs.max_pages_req], ST_PAGES_REQ
    mov     dword [rbx + CbFwdArgs.capture_taps], 0
    lea     eax, [r12d - 1]
    mov     [rbx + CbFwdArgs.lm_start_tok], eax
    mov     qword [rbx + CbFwdArgs.n_decode_reqs], 0
    mov     qword [rbx + CbFwdArgs.lm_row_idx], 0
    mov     dword [rbx + CbFwdArgs.n_lm], 0

    call    st_now_us
    mov     r14, rax
    mov     rdi, rbx
    call    ergo_cb_forward
    test    eax, eax
    js      .fwd_err
    call    st_now_us
    sub     rax, r14
    mov     r15, rax
    mov     ebp, [g_st_out]             ; next token
    xor     r14d, r14d                  ; emitted
    call    .print_tok

    ; optional dump of GPU0 x_hidden [M, 8192] F32
    cmp     qword [g_dump_path], 0
    je      .dec_start
    mov     eax, SYS_open
    mov     rdi, [g_dump_path]
    mov     esi, 0x241                  ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 0o644
    syscall
    test    eax, eax
    js      .dec_start
    mov     [rsp], rax
    xor     edi, edi
    call    ergo_cb_get_hidden
    mov     rsi, rax
    mov     rdx, r12
    shl     rdx, 15                     ; M * 32768 B
    mov     rdi, [rsp]
    mov     eax, SYS_write
    syscall
    mov     rdi, [rsp]
    mov     eax, SYS_close
    syscall
    lea     rdi, [msg_st_dump]
    call    muse_print_str
    mov     rdi, [g_dump_path]
    call    muse_print_str
    lea     rdi, [msg_nl]
    call    muse_print_str

    ; ---- greedy decode ----
.dec_start:
    mov     r13d, r12d                  ; pos of the next token
.dec_lp:
    inc     r14d
    cmp     r14d, [g_st_ngen]
    jge     .done
    cmp     r13d, (ST_PAGES_REQ * 16 - 1)
    jge     .done
    mov     [g_st_tok_ids], ebp
    mov     eax, r13d
    mov     [g_st_tok_meta], rax        ; seq_pos, slot 0
    mov     [g_st_tiles + 0], dword 0
    mov     [g_st_tiles + 4], r13d
    mov     dword [g_st_tiles + 8], 0
    mov     dword [g_st_tiles + 12], 1
    lea     rbx, [g_st_args]
    mov     dword [rbx + CbFwdArgs.M], 1
    mov     dword [rbx + CbFwdArgs.n_tiles], 1
    mov     dword [rbx + CbFwdArgs.lm_start_tok], 0
    mov     qword [rbx + CbFwdArgs.n_decode_reqs], 1
    call    st_now_us
    mov     r15, rax
    mov     rdi, rbx
    call    ergo_cb_forward
    test    eax, eax
    js      .fwd_err
    call    st_now_us
    sub     rax, r15
    mov     r15, rax
    mov     ebp, [g_st_out]
    call    .print_tok
    inc     r13d
    jmp     .dec_lp

.print_tok:                             ; prints "TOK <r14d> <ebp> us=<r15>"
    lea     rdi, [msg_st_tok]
    call    muse_print_str
    mov     edi, r14d
    call    muse_print_dec
    lea     rdi, [msg_st_sp]
    call    muse_print_str
    mov     edi, ebp
    call    muse_print_dec
    lea     rdi, [msg_st_us]
    call    muse_print_str
    mov     rdi, r15
    call    muse_print_dec
    lea     rdi, [msg_nl]
    call    muse_print_str
    ret

.fwd_err:
    mov     [g_st_rc], eax
    neg     eax
    push    rax
    lea     rdi, [msg_st_err]
    call    muse_print_str
    pop     rdi
    call    muse_print_dec
    lea     rdi, [msg_st_lamp]
    call    muse_print_str
    call    ergo_lamp_err_read
    mov     edi, eax
    call    muse_print_dec
    lea     rdi, [msg_nl]
    call    muse_print_str
    jmp     .ret
.done:
    mov     dword [g_st_rc], 0
    lea     rdi, [msg_st_done]
    call    muse_print_str
    jmp     .ret
.fail:
    mov     dword [g_st_rc], -22
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; set_default_kern_dir: g_kern_dir = dirname(readlink(/proc/self/exe))
set_default_kern_dir:
    mov     eax, SYS_readlink
    lea     rdi, [s_proc_exe]
    lea     rsi, [g_exe_dir]
    mov     edx, 4095
    syscall
    test    rax, rax
    jle     .none
    lea     rsi, [g_exe_dir]
    mov     byte [rsi + rax], 0
.find:
    dec     rax
    js      .none
    cmp     byte [rsi + rax], '/'
    jne     .find
    mov     byte [rsi + rax], 0     ; strip "/ergo_serve_kfd"
    mov     [g_kern_dir], rsi
    ret
.none:
    mov     qword [g_kern_dir], 0   ; engine falls back to ./build/
    ret

_start:
    mov     r12, [rsp]              ; argc
    lea     r13, [rsp + 8]          ; argv

    lea     rax, [def_model_dir]
    mov     [g_model_dir], rax
    call    set_default_kern_dir
    ; Ergo defaults of the shared scheduler's options (flags below override)
    mov     dword [sched_fast_radix], 1
    mov     dword [sched_h1], 1
    mov     dword [sched_h1_limit], 200
    mov     dword [sched_swa_trim_keep], (KV_SWA_WINDOW_DEFAULT / 16 + 64) ; window + 64-page margin
    mov     dword [sched_swa_ckpt], 256         ; a resume point every 4096 tokens of a cached prompt
    mov     dword [sched_swa_radix_commit_first], 1
    mov     dword [sched_evict_batch], 1024

    ; positional: model_dir, n_shards (ignored), n_gpus; then flags
    mov     ebx, 1                  ; argv index
    xor     r15d, r15d              ; positional count
.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx*8]
    cmp     byte [r14], '-'
    je      .flag
    cmp     r15d, 0
    jne     .pos1
    mov     [g_model_dir], r14
    jmp     .pos_next
.pos1:
    cmp     r15d, 2
    jne     .pos_next               ; n_shards: accepted, ignored
    mov     rdi, r14
    call    atoi_u32
    cmp     eax, 4
    jne     .bad_ngpu
.pos_next:
    inc     r15d
    inc     rbx
    jmp     .arg_lp
.flag:
    mov     rdi, r14
    lea     rsi, [s_serve]
    call    streq
    test    eax, eax
    jz      .f_kdir
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [g_serve_port], eax
    inc     rbx
    jmp     .arg_lp
.f_kdir:
    mov     rdi, r14
    lea     rsi, [s_kdir]
    call    streq
    test    eax, eax
    jz      .f_lo
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [g_kern_dir], rax
    inc     rbx
    jmp     .arg_lp
.f_lo:
    mov     rdi, r14
    lea     rsi, [s_layers]
    call    streq
    test    eax, eax
    jz      .f_dump
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_cb_debug_layers], eax
    inc     rbx
    jmp     .arg_lp
.f_dump:
    mov     rdi, r14
    lea     rsi, [s_dump]
    call    streq
    test    eax, eax
    jz      .f_fault
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [g_dump_path], rax
    inc     rbx
    jmp     .arg_lp
.f_fault:
    mov     rdi, r14
    lea     rsi, [s_step_log]
    call    streq
    test    eax, eax
    jz      .f_fault2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rsi, [r13 + rbx*8]      ; open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov     edi, -100               ; AT_FDCWD
    mov     edx, 0x241
    mov     r10d, 0644o
    mov     eax, 257                ; SYS_openat
    syscall
    mov     [sv_slog_fd], eax       ; < 0: stays off
    inc     rbx
    jmp     .arg_lp
.f_fault2:
    mov     rdi, r14
    lea     rsi, [s_kstamp]
    call    streq
    test    eax, eax
    jz      .f_fault3
    lea     rax, [rbx + 2]          ; --kstamp <file> <period>
    cmp     rax, r12
    jge     .usage
    inc     rbx
    mov     rax, [r13 + rbx*8]
    mov     [ergo_kstamp_path], rax
    inc     rbx
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_kstamp_period], eax
    inc     rbx
    jmp     .arg_lp
.f_fault3:
    mov     rdi, r14
    lea     rsi, [s_fault_lamp]
    call    streq
    test    eax, eax
    jz      .f_attnpf
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_fault_lamp_skip], eax
    inc     rbx
    jmp     .arg_lp
.f_attnpf:
    mov     rdi, r14
    lea     rsi, [s_attn_pf]
    call    streq
    test    eax, eax
    jz      .f_densegl
    inc     rbx                     ; --attn-pf <0|1>: prefill tiles through k_cb_gqa_pf (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_attn_pf], eax
    inc     rbx
    jmp     .arg_lp
.f_densegl:
    mov     rdi, r14
    lea     rsi, [s_dense_gl]
    call    streq
    test    eax, eax
    jz      .f_shtp
    inc     rbx                     ; --dense-gl <0|1>: dense GEMMs through the Gluon images (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_dense_gl], eax
    inc     rbx
    jmp     .arg_lp
.f_shtp:
    mov     rdi, r14
    lea     rsi, [s_shtp]
    call    streq
    test    eax, eax
    jz      .f_attnv
    inc     rbx                     ; --shtp-min-m <M>: token-parallel shared expert from M rows up (0 = off)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_shtp_min_m], eax
    inc     rbx
    jmp     .arg_lp
.f_attnv:
    mov     rdi, r14
    lea     rsi, [s_attn_verify]
    call    streq
    test    eax, eax
    jz      .f_embg
    inc     rbx                     ; --attn-verify <0|1>: global-layer verify tiles through k_cb_gqa_verify (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_attn_verify], eax
    inc     rbx
    jmp     .arg_lp
.f_embg:
    mov     rdi, r14
    lea     rsi, [s_embed_gpu]
    call    streq
    test    eax, eax
    jz      .f_dsmd
    inc     rbx                     ; --embed-gpu <0|1>: F32 embedding table in VRAM + gather kernel (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_embed_gpu], eax
    inc     rbx
    jmp     .arg_lp
.f_dsmd:
    mov     rdi, r14
    lea     rsi, [s_dsp_smd]
    call    streq
    test    eax, eax
    jz      .f_blf
    inc     rbx                     ; --dsp-smd <0|1>: drafter step metadata via a VRAM mirror (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [g_dsp_smd_on], eax
    inc     rbx
    jmp     .arg_lp
.f_blf:
    mov     rdi, r14
    lea     rsi, [s_blend_f32]
    call    streq
    test    eax, eax
    jz      .f_pfo
    inc     rbx                     ; --blend-f32 <0|1>: blend_norm also writes the F32 normed input (default 0)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_blend_f32], eax
    inc     rbx
    jmp     .arg_lp
.f_pfo:
    mov     rdi, r14
    lea     rsi, [s_pf_ovl]
    call    streq
    test    eax, eax
    jz      .f_pfc
    inc     rbx                     ; --pf-overlap <0|1>: prefill attention overlaps the verify tiles (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_pf_overlap], eax
    inc     rbx
    jmp     .arg_lp
.f_pfc:
    mov     rdi, r14
    lea     rsi, [s_pf_cap]
    call    streq
    test    eax, eax
    jz      .f_mv3
    inc     rbx                     ; --pf-split-cap <n>: mixed-step prefill attention splits (default 8, 0 = the step's)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_pf_split_cap], eax
    inc     rbx
    jmp     .arg_lp
.f_mv3:
    mov     rdi, r14
    lea     rsi, [s_moe_v3]
    call    streq
    test    eax, eax
    jz      .f_pf16
    inc     rbx                     ; --moe-v3 <0|1>: BM 64 MoE tier through the agy v3 images (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_moe_v3], eax
    inc     rbx
    jmp     .arg_lp
.f_pf16:
    mov     rdi, r14
    lea     rsi, [s_pf16]
    call    streq
    test    eax, eax
    jz      .f_abf16
    inc     rbx                     ; --pf16 <0|1>: prefill attention in 16-token tiles, k_cb_gqa_pf16 (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_pf16], eax
    inc     rbx
    jmp     .arg_lp
.f_abf16:
    mov     rdi, r14
    lea     rsi, [s_attn_bf16]
    call    streq
    test    eax, eax
    jz      .f_abf16kv
    inc     rbx                     ; --attn-bf16 <0|1>: BF16-compute attention (AgentX rule, default 1); 0: FP8 kernels
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
%ifndef ERGO_SWA_KV_FP8
    test    eax, eax
    jz      .usage                  ; the FP8 attention kernels cannot read the BF16 sliding-window pool
%endif
    mov     [ergo_attn_bf16], eax
    inc     rbx
    jmp     .arg_lp
.f_abf16kv:
    mov     rdi, r14
    lea     rsi, [s_attn_bf16kv]
    call    streq
    test    eax, eax
    jz      .f_arov
    inc     rbx                     ; --attn-bf16kv <0|1>: global prefill tiles via dequant + bf16kv (default 1)
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_attn_bf16kv], eax
    inc     rbx
    jmp     .arg_lp
.f_arov:
    mov     rdi, r14
    lea     rsi, [s_ar_ov]
    call    streq
    test    eax, eax
    jz      .f_dspark
    inc     rbx                     ; --ar-ov <0|1>: second AQL queue; FFN all-reduce overlaps the shared expert
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [ergo_ar_ov], eax
    mov     [g_q2_want], eax
    inc     rbx
    jmp     .arg_lp
.f_dspark:
    mov     rdi, r14                ; --mono-cut attn|ffn|all: the half of a layer the monokernel replaces
    lea     rsi, [s_mono_cut]
    call    streq
    test    eax, eax
    jz      .f_int
    inc     rbx
    cmp     rbx, r12
    jge     .usage
%assign mono_i 1
%macro CB_CUT_ARG 1
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [%1]
    call    streq
    mov     ecx, mono_i
    test    eax, eax
    jnz     .cut_set
%assign mono_i mono_i + 1
%endmacro
    CB_CUT_ARG s_attn
    CB_CUT_ARG s_ffn
    CB_CUT_ARG s_all
%unmacro CB_CUT_ARG 1
    jmp     .usage
.cut_set:
    mov     [ergo_mono_cut], ecx
    inc     rbx
    jmp     .arg_lp
.f_int:
    lea     rbp, [int_flag_tbl]
.it_lp:
    mov     rsi, [rbp]
    test    rsi, rsi
    jz      .f_dspark_s
    mov     rdi, r14
    call    streq
    test    eax, eax
    jnz     .it_hit
    add     rbp, 16
    jmp     .it_lp
.it_hit:
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     rcx, [rbp + 8]
    mov     [rcx], eax
    inc     rbx
    jmp     .arg_lp
.f_dspark_s:
    mov     rdi, r14
    lea     rsi, [s_dspark]
    call    streq
    test    eax, eax
    jz      .f_speck
    inc     rbx                     ; --dspark <dir>: DSpark speculative decoding
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [g_dsp_dir_arg], rax
    inc     rbx
    jmp     .arg_lp
.f_speck:
    mov     rdi, r14
    lea     rsi, [s_spec_k]
    call    streq
    test    eax, eax
    jz      .f_specal
    inc     rbx                     ; --spec-k <1..7>
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [g_spec_k_arg], eax
    inc     rbx
    jmp     .arg_lp
.f_specal:
    mov     rdi, r14
    lea     rsi, [s_spec_al]
    call    streq
    test    eax, eax
    jz      .f_specdbg
    inc     rbx                     ; --spec-al <AL> (e.g. 3.96): synthetic acceptance, 0 = real verify
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_x100
    mov     [g_spec_al100], eax
    inc     rbx
    jmp     .arg_lp
.f_specdbg:
    mov     rdi, r14
    lea     rsi, [s_spec_dbg]
    call    streq
    test    eax, eax
    jz      .f_st
    mov     dword [g_spec_debug], 1
    inc     rbx
    jmp     .arg_lp
.f_st:
    mov     rdi, r14
    lea     rsi, [s_selftest]
    call    streq
    test    eax, eax
    jz      .f_lo2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     [g_st_ngen], eax
    inc     rbx
    xor     ecx, ecx
.st_tok_lp:
    cmp     rbx, r12
    jge     .st_tok_done
    cmp     ecx, ST_MAX_PROMPT
    jge     .st_tok_done
    push    rcx
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    pop     rcx
    lea     rdx, [g_st_prompt]
    mov     [rdx + rcx*4], eax
    inc     ecx
    inc     rbx
    jmp     .st_tok_lp
.st_tok_done:
    test    ecx, ecx
    jz      .usage
    mov     [g_st_nprompt], ecx
    mov     dword [g_selftest], 1
    jmp     .arg_lp
.f_lo2:
    mov     rdi, r14
    lea     rsi, [s_loadonly]
    call    streq
    test    eax, eax
    jz      .usage                  ; unknown flag
    mov     dword [g_load_only], 1
    inc     rbx
    jmp     .arg_lp

.bad_ngpu:
    lea     rdi, [msg_ngpu]
    call    muse_print_str
.usage:
    lea     rdi, [msg_usage]
    call    muse_print_str
    mov     edi, 64
    jmp     .exit

.args_done:
    lea     rdi, [msg_banner]
    call    muse_print_str
    lea     rdi, [msg_kdir]
    call    muse_print_str
    mov     rdi, [g_kern_dir]
    test    rdi, rdi
    jnz     .kd_pr
    lea     rdi, [s_kdir]           ; (unset: ./build/ fallback)
.kd_pr:
    call    muse_print_str
    lea     rdi, [msg_nl]
    call    muse_print_str

    cmp     dword [ergo_sh_q2], 0   ; --sh-q2 1: second AQL queue on every GPU
    je      .q2_ok
    mov     dword [g_q2_want], 1
.q2_ok:
    mov     edi, 4
    call    kfd_mgpu_init
    test    rax, rax
    jns     .kfd_ok
    lea     rdi, [msg_kfd_err]
    call    muse_print_str
    mov     edi, 1
    jmp     .exit
.kfd_ok:

    mov     rdi, [g_model_dir]
    call    ergo_load_model
    test    rax, rax
    jns     .load_ok
    lea     rdi, [msg_load_err]
    call    muse_print_str
    call    kfd_mgpu_fini
    mov     edi, 2
    jmp     .exit
.load_ok:
    lea     rdi, [msg_load_ok]
    call    muse_print_str
    xor     ebx, ebx
.vram_lp:
    lea     rdi, [msg_vram_1]
    call    muse_print_str
    mov     edi, ebx
    call    muse_print_dec
    lea     rdi, [msg_vram_2]
    call    muse_print_str
    lea     rax, [g_ergo_vram_per_gpu]
    mov     rdi, [rax + rbx*8]
    shr     rdi, 20
    call    muse_print_dec
    lea     rdi, [msg_nl]
    call    muse_print_str
    inc     ebx
    cmp     ebx, 4
    jl      .vram_lp

    ; Read-ahead the F32 embedding table (8 GiB, kept mmapped by the loader):
    ; the engine gathers token rows from it on the host every step.
    mov     rdi, [g_ergo_embed_host]
    test    rdi, rdi
    jz      .no_emb
    mov     rax, rdi
    and     rdi, ~4095
    sub     rax, rdi
    mov     rsi, (MS_VOCAB * MS_HIDDEN * 4)
    add     rsi, rax
    mov     edx, MADV_WILLNEED
    mov     eax, SYS_madvise
    syscall
.no_emb:

    call    init_res_coeffs
    test    eax, eax
    jns     .res_ok
    lea     rdi, [msg_res_err]
    call    muse_print_str
    cmp     eax, -2
    je      .gpu_hold               ; failed sync: no teardown of busy queues
    call    kfd_mgpu_fini
    mov     edi, 3
    jmp     .exit
.res_ok:

    call    ergo_cb_init
    test    eax, eax
    jns     .cb_ok
    lea     rdi, [msg_cb_err]
    call    muse_print_str
    call    kfd_mgpu_fini
    mov     edi, 4
    jmp     .exit
.cb_ok:
    ; DSpark drafter (--dspark): load + allocate after the target engine, then turn on the serve
    ; layer's drafting flow (g_dflash2_dir) with K + 1 verify rows.
    mov     rax, [g_dsp_dir_arg]
    test    rax, rax
    jz      .dsp_done
    mov     eax, [g_spec_k_arg]
    test    eax, eax
    jz      .dsp_bad_k
    cmp     eax, 7
    ja      .dsp_bad_k
    mov     ecx, [g_spec_al100]
    test    ecx, ecx
    jz      .dsp_k_ok
    cmp     ecx, 100
    jb      .dsp_bad_k
    imul    edx, eax, 100
    add     edx, 100
    cmp     ecx, edx
    ja      .dsp_bad_k
.dsp_k_ok:
    mov     [g_dsp_k], eax
    inc     eax
    mov     [g_draft_len], eax
    mov     rdi, [g_dsp_dir_arg]
    call    ergo_cb_dspark_init
    test    eax, eax
    js      .dsp_fail
    mov     rax, [g_dsp_dir_arg]
    mov     [g_dflash2_dir], rax
    lea     rdi, [msg_dsp_ok]
    call    muse_print_str
    cmp     dword [g_spec_al100], 0
    je      .dsp_done
    lea     rdi, [msg_dsp_syn]
    call    muse_print_str
    jmp     .dsp_done
.dsp_bad_k:
    lea     rdi, [msg_dsp_k]
    call    muse_print_str
    call    kfd_mgpu_fini
    mov     edi, 2
    jmp     .exit
.dsp_fail:
    lea     rdi, [msg_dsp_err]
    call    muse_print_str
    call    kfd_mgpu_fini
    mov     edi, 4
    jmp     .exit
.dsp_done:
    lea     rdi, [msg_ready]
    call    muse_print_str

    cmp     dword [g_load_only], 0
    jne     .no_serve
    cmp     dword [g_selftest], 0
    je      .chk_serve
    call    run_selftest
    mov     eax, [g_st_rc]
    test    eax, eax
    jz      .st_ok
    cmp     eax, -22
    je      .st_bad                 ; setup / validation failure: no GPU work pending
    cmp     eax, -71
    je      .st_lamp                ; Lamport timeout recorded after a successful sync: queues drained
    jmp     .gpu_hold               ; GPU failure: hold without teardown
.st_lamp:
    call    kfd_mgpu_fini
    mov     edi, 6
    jmp     .exit
.st_bad:
    call    kfd_mgpu_fini
    mov     edi, 5
    jmp     .exit
.st_ok:
    call    kfd_mgpu_fini
    xor     edi, edi
    jmp     .exit
.chk_serve:
    cmp     dword [g_serve_port], 0
    je      .no_serve

    ; Return codes: 0 = clean drain, 1 = init error, 2 = GPU wait failed (hold idle)
    mov     edi, [g_serve_port]
    call    muse_serve_loop
    test    eax, eax
    jz      .drain_ok
    cmp     eax, 1
    je      .serve_err
.gpu_hold:
    lea     rdi, [msg_serve_hold]
    call    muse_print_str
    sub     rsp, 16
.hold:
    mov     qword [rsp + 0], 1
    mov     qword [rsp + 8], 0
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, SYS_nanosleep
    syscall
    jmp     .hold
.serve_err:
    lea     rdi, [msg_serve_err]
    call    muse_print_str
    call    kfd_mgpu_fini
    mov     edi, 1
    jmp     .exit
.drain_ok:
    call    kfd_mgpu_fini
    lea     rdi, [msg_drain]
    call    muse_print_str
    xor     edi, edi
    jmp     .exit

.no_serve:
    lea     rdi, [msg_noserve]
    call    muse_print_str
    call    kfd_mgpu_fini
    xor     edi, edi
.exit:
    mov     eax, SYS_exit
    syscall
