; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B RDNA4 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on live AMD Navi 48 (gfx1201)!
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%ifdef QSA_CTX
%include "qwen4_ctx.inc"
%endif
%ifdef PF_CHUNK
%ifndef QSA_CTX
%error "PF_CHUNK (chunked prefill) needs -DQSA_CTX"
%endif
%endif

%ifdef SERVE_CB
%if Q4_MAX_SLOTS < 1
%error "SERVE_CB needs at least one slot"
%endif
%ifdef SERVE_STDIN
%error "SERVE_CB and SERVE_STDIN are mutually exclusive"
%endif
%if B_VERIFY != 4
%error "SERVE_CB requires MTP_K=3 (B_VERIFY=4)"
%endif
%ifdef QSA_CTX
%ifndef CB_ALLOW_LARGE_CTX
%if (Q4_MAX_SEQ * Q4_MAX_SLOTS) > 1048576
%error "SERVE_CB + QSA_CTX: Q4_MAX_SEQ * Q4_MAX_SLOTS > 1048576 (>48 GiB); lower Q4_MAX_SEQ or define -DCB_ALLOW_LARGE_CTX"
%endif
%endif
%endif
%endif

; The sampling collector k_qsa_samp_topk (cmd=3 of SERVE_CB) is one of the QSA kernels. A SERVE_CB engine
; without QSA_CTX (PF=0) carries it as well; the other builds without QSA_CTX take no sampled request.
%ifdef QSA_CTX
%define SAMP_TOPK       1
%elifdef SERVE_CB
%define SAMP_TOPK       1
%else
%define SAMP_TOPK       0
%endif

; The B=4 verify pass (qwen4_forward_batch4) routes with k_router_dedup_b8 and runs its batched BF16 GEMVs on
; k_gemv_bf16_b8_fast when K % 1024 == 0, in every build: the kernels of the B=8 passes (qwen4_verify_b8 for
; DFlash-2, qwen4_forward_cb). Greedy ids must not depend on the pass or the row a token is verified in, that is
; on which drafts were proposed or accepted (arch/gfx1151/tests/ctx/dflash2_ids.py). The gfx1151 kernels would
; break that: k_dec_router_dedup lists a batch's experts in order of first appearance, so a token's MoE sum
; depends on the rows before it, and it sums the softmax in another order; the gfx1151 k_gemv_bf16 sums in the
; order of the B=1 kernel. -DGFX1151_DEC keeps k_dec_router_dedup for the one-token router of the MTP draft
; step, whose tokens the verify step checks.

; Most prompt + output tokens: one MTP verify step writes MTP_K + 1 positions from its base.
%define Q4_MAX_TOTAL    (Q4_MAX_SEQ - MTP_K - 1)

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern qwen4_load_models
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_out_hc_norm
extern g_out_hc_down
extern g_out_hc_up
extern g_ple_key
extern g_ple_val
extern g_ple_nk
extern g_ple_nq
extern g_ple_nc
extern g_ple_conv
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4
%ifdef LMH_SCREEN
extern g_lmh_screen
%endif

extern tok_init
extern tok_encode_chat_prompt
extern tok_encode_raw
extern tok_print
extern g_tok_im_end

%ifdef PF_CHUNK
%include "prefill_qwen4.inc"
extern qwen4_prefill_alloc
extern qwen4_prefill_chunk
%ifdef CB_PREFIX_CACHE
extern qwen4_prefill_head
%endif
global g_state, g_code_vram, g_arena, g_ka_ptr, g_gdn_cur, g_conv_cur, g_ple_cur
%ifdef PF_QSA
global g_ctx, g_ctx_v_off, g_ctx_ik_off, g_ctx_ip_off, g_ctx_layer_stride, g_ctx_scores_off
%endif
%endif

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM RDNA4 (gfx1201) ZERO-LIBC /dev/kfd ENGINE ===',10,0
s_opt_wmma_i8:     db '--wmma-i8',0
s_opt_wmma_i8_dec: db '--wmma-i8-decode',0
s_opt_kv8:         db '--kv8',0
s_opt_tf:          db '--tf',0
s_env_wmma_1:      db 'PLASM_WMMA_I8=1',0
s_env_wmma_2:      db 'PLASM_WMMA_I8=2',0
s_env_wmma_dec:    db 'PLASM_WMMA_I8_DECODE=1',0
s_env_wmma_0:      db 'PLASM_WMMA_I8=0',0
s_env_kv8_1:       db 'PLASM_KV8=1',0
s_env_kv8_0:       db 'PLASM_KV8=0',0
s_env_kld_pfx:     db 'PLASM_KLD_DUMP=',0
m_wmma_i8_on:      db '[WMMA-I8] Enabled (INT8 WMMA QSA attention + Q4_0/Q8_0 B=4..16 GEMM)',10,0
m_wmma_i8_dec_on:  db '[WMMA-I8] Decode-only mode (INT8 WMMA B=4..16 decode/DFlash-2 GEMM; FP16 prefill)',10,0
m_kv8_on:          db '[KV8] Enabled (Sushi 8.5-bit affine KV cache: bits=8, group_size=64, 544 B/pos)',10,0
m_tf_done:      db '[TF-KLD] Dumped teacher-forced full-vocab logits.',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0
m_pid:          db 'P:',0
; gfx1151 port, serve build (-DSERVE_STDIN / -DSERVE_CB): persistent; requests on stdin, token ids on stdout.
m_ready:        db 'READY',10,0
%ifdef DUMP_PF_LOGITS
%ifdef PF_CHUNK
%assign PFLOGITS_BYTES Q4_N_VOCAB * 4
%defstr PFLOGITS_STR PFLOGITS_BYTES
m_pflogits:     db 'PFLOGITS ',PFLOGITS_STR,10
m_pflogits_len  equ $ - m_pflogits
%endif
%endif
m_ctx:          db 'C:',0
m_tok:          db 'T:',0
%ifdef SERVE_CB
m_slots:        db 'S:',0
m_done:         db 'D:',0
m_cached:       db 'P:',0
m_mtp_stat:     db 'M:',0
m_df_stat:      db 'F:',0
m_colon:        db ':',0
m_cb_ctx_oom:   db 'QWEN4-CB OOM allocating QSA_CTX slots: lower Q4_MAX_SEQ or Q4_MAX_SLOTS',10,0
%endif

%ifndef KBIN_DIR
%define KBIN_DIR build
%endif
%defstr KBIN_DIR_S KBIN_DIR

%macro INCBIN_K 2
%strcat %%p KBIN_DIR_S, "/", %2
align 64
%1:
    incbin %%p
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_K bk_gemv_q8,     "k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,    "k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,   "k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,    "k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,     "k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,     "k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,     "k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,   "k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,     "k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,  "k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,  "k_hc_combine.bin"
INCBIN_K bk_ple_gate,    "k_ple_gate.bin"
INCBIN_K bk_ple_conv,    "k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,  "k_conv4_silu.bin"
INCBIN_K bk_delta128,    "k_delta128.bin"
INCBIN_K bk_qk_norm_rope,"k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,    "k_gqa_gate.bin"
INCBIN_K bk_moe_router,  "k_moe_router.bin"
INCBIN_K bk_swiglu,      "k_swiglu.bin"
INCBIN_K bk_scale_silu,  "k_scale_silu.bin"
INCBIN_K bk_add_shexp,   "k_add_shexp.bin"
INCBIN_K bk_argmax_s1,   "k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,   "k_argmax_s2.bin"
INCBIN_K bk_zero_f32,    "k_zero_f32.bin"
INCBIN_K bk_init_hc,     "k_init_hc.bin"
INCBIN_K bk_quant_q8_1,  "k_quant_q8_1.bin"
INCBIN_K bk_mtp_pack_eh, "k_mtp_pack_eh.bin"
INCBIN_K bk_copy_f32,    "k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,  "k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4, "k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,    "k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,   "k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,"k_hc_comb_norm.bin"
INCBIN_K bk_moe_gu_q4k,  "k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,  "k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,"k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,"k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,"k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,  "k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,  "k_moe_dn_q6k.bin"
INCBIN_K bk_hc_up_mix,   "k_hc_up_mix_b4.bin"
INCBIN_K bk_rtr_dedup,   "k_router_select_dedup_b4.bin"
INCBIN_K bk_gemv_q4_0_b6,"k_gemv_q4_0_b6.bin"
INCBIN_K bk_gemv_q8_b6,  "k_gemv_q8_b6.bin"
INCBIN_K bk_conv4_b6,    "k_conv4_silu_b6.bin"
INCBIN_K bk_delta128_b6, "k_delta128_b6.bin"
INCBIN_K bk_moe_dedup_b6,"k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128,"k_moe_gu_q4k_b128.bin"
INCBIN_K bk_moe_gu_q5k_b128,"k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128,"k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128,"k_moe_dn_q6k_b128.bin"
INCBIN_K bk_gemv_q4_0_b4_fast,"k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast,"k_gemv_q8_b4_fast.bin"
INCBIN_K bk_delta128_b4_fast,"k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,"k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_lmhead_b1_r128,"k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"k_argmax_partials.bin"
INCBIN_K bk_gqa_gate_fast, "k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b4_k256,"k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"k_gemv_q8_b4_k8192.bin"
INCBIN_K bk_delta128_cb,   "k_delta128_cb.bin"
INCBIN_K bk_gemv_q4_0_b8_fast,"k_gemv_q4_0_b8_fast.bin"
INCBIN_K bk_gemv_q4_0_b8,  "k_gemv_q4_0_b8.bin"
INCBIN_K bk_gemv_q4_0_b8_k512,"k_gemv_q4_0_b8_k512.bin"
INCBIN_K bk_gemv_q8_b8_fast,"k_gemv_q8_b8_fast.bin"
INCBIN_K bk_gemv_q8_b8_k256,"k_gemv_q8_b8_k256.bin"
INCBIN_K bk_gemv_q8_b8_k8192,"k_gemv_q8_b8_k8192.bin"
INCBIN_K bk_hc_up_mix_b8,  "k_hc_up_mix_b8.bin"
INCBIN_K bk_gemv_bf16_b8,  "k_gemv_bf16_b8.bin"
INCBIN_K bk_gemv_bf16_b8_fast,"k_gemv_bf16_b8_fast.bin"
INCBIN_K bk_gemv_f32_b8,   "k_gemv_f32_b8.bin"
INCBIN_K bk_shexp_gu_q4_0_b8,"k_shexp_gu_q4_0_b8.bin"
INCBIN_K bk_rtr_dedup_b8,  "k_router_dedup_b8.bin"
INCBIN_K bk_moe_gu_q4k_b8_sr,"k_moe_gu_q4k_b8_sr.bin"
INCBIN_K bk_moe_gu_q5k_b8_sr,"k_moe_gu_q5k_b8_sr.bin"
INCBIN_K bk_moe_gu_iq4xs_b8_sr,"k_moe_gu_iq4xs_b8_sr.bin"
INCBIN_K bk_moe_dn_q5k_b8_pipe,"k_moe_dn_q5k_b8_pipe.bin"
INCBIN_K bk_moe_dn_q6k_b8_pipe,"k_moe_dn_q6k_b8_pipe.bin"
INCBIN_K bk_lmhead_b8_r128,"k_lmhead_q4_0_b8_r128.bin"
INCBIN_K bk_head_screen_2bit,"k_head_screen_2bit_b8.bin"
INCBIN_K bk_head_pick_toph,"k_head_pick_toph.bin"
INCBIN_K bk_head_pick_4x64,"k_head_pick_top4x64.bin"
INCBIN_K bk_head_verify_q4,"k_head_verify_q4_0_b8.bin"
INCBIN_K bk_head_verify_top16,"k_head_verify_topk16_q4_0_b7.bin"
INCBIN_K bk_conv4_b8,      "k_conv4_silu_b8.bin"
INCBIN_K bk_ple_conv_b8,   "k_ple_conv_add_b8.bin"
INCBIN_K bk_delta128_b8_fast,"k_delta128_b8_fast.bin"
INCBIN_K bk_df_q8,         "k_df_quant_q8_1.bin"
INCBIN_K bk_df_swiglu,     "k_df_swiglu.bin"
INCBIN_K bk_df_rms,        "k_df_rmsnorm.bin"
INCBIN_K bk_df_conv,       "k_df_dyn_conv.bin"
INCBIN_K bk_df_qkr,        "k_df_qk_norm_rope.bin"
INCBIN_K bk_df_gqa,        "k_df_causal_gqa.bin"
INCBIN_K bk_df_gq8,        "k_df_gemv_q8_b8.bin"
INCBIN_K bk_df_gq4,        "k_df_gemv_q4_0_b8.bin"
INCBIN_K bk_df_topk1,      "k_df_topk16_s1.bin"
INCBIN_K bk_df_topk2,      "k_df_topk16_s2.bin"
INCBIN_K bk_df_q8_wmma_i8, "k_df_q8_wmma_i8.bin"
INCBIN_K bk_q4_0_wmma_b16_i8,"k_q4_0_wmma_b16_i8.bin"
INCBIN_K bk_head_screen_2bit_i8,"k_head_screen_2bit_b8_i8.bin"
%ifdef QSA_CTX
; QSA long-context kernels (gfx1151 LLVM asm, arch/gfx1151/engines/qwen4ctx/build_qsa.sh)
INCBIN_K bk_qsa_qk_rope, "k_qsa_qk_rope.bin"
INCBIN_K bk_qsa_qk_rope_kv8,"k_qsa_qk_rope_kv8.bin"
INCBIN_K bk_qsa_iprep,   "k_qsa_iprep.bin"
INCBIN_K bk_qsa_score,   "k_qsa_score.bin"
INCBIN_K bk_qsa_topk,    "k_qsa_topk.bin"
INCBIN_K bk_qsa_attn,    "k_qsa_attn.bin"
INCBIN_K bk_qsa_attn_kv8,"k_qsa_attn_kv8.bin"
INCBIN_K bk_qsa_combine, "k_qsa_combine.bin"
INCBIN_K bk_qsa_attn_pf, "k_qsa_attn_pf.bin"
INCBIN_K bk_qsa_attn_pf_kv8,"k_qsa_attn_pf_kv8.bin"
INCBIN_K bk_qsa_attn_pf_i8,"k_qsa_attn_pf_i8.bin"
INCBIN_K bk_qsa_attn_pf_i8_kv8,"k_qsa_attn_pf_i8_kv8.bin"
INCBIN_K bk_qsa_pack_w2bit,"k_qsa_pack_w2bit.bin"
INCBIN_K bk_qsa_samp_topk,"k_qsa_samp_topk.bin"
%elif SAMP_TOPK
INCBIN_K bk_qsa_samp_topk,"k_qsa_samp_topk.bin"
%endif
%ifdef GFX1151_DEC
%ifndef QSA_CTX
%error "GFX1151_DEC (native gfx1151 decode kernels) needs -DQSA_CTX"
%endif
; native gfx1151 decode kernels (LLVM asm, arch/gfx1151/engines/qwen4ctx/build_dec.sh)
INCBIN_K bk_dec_router_dedup, "k_dec_router_dedup.bin"
%endif
%ifdef LMH_SCREEN
%ifndef QSA_CTX
%error "LMH_SCREEN (LM-head screen kernels) needs -DQSA_CTX"
%endif
; LM-head screen kernels (gfx1151 LLVM asm, arch/gfx1151/engines/qwen4ctx/build_lmh.sh)
INCBIN_K bk_lmh_screen_b1, "k_lmh_screen_b1.bin"
INCBIN_K bk_lmh_pick,      "k_lmh_pick.bin"
%endif

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 320 KiB cached executable VRAM for all kernel binaries
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; 640 MiB VRAM_PUBLIC state + activations (7 x 64 MiB slots)
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_b4_slots:     resd 6          ; up to 6 target slot indices for current batch
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
g_ctx:          resq 1          ; context store (qwen4_ctx.inc): K/V + indexer keys, Q4_MAX_SEQ positions
g_ctx_v_off:    resq 1          ; runtime CTX_V_OFF (FP16) or CTX_KV8_V_OFF (KV8 under --wmma-i8)
g_ctx_ik_off:   resq 1          ; runtime CTX_IK_OFF or CTX_KV8_IK_OFF
g_ctx_ip_off:   resq 1          ; runtime CTX_IP_OFF or CTX_KV8_IP_OFF
g_ctx_layer_stride: resq 1      ; runtime CTX_LAYER_STRIDE or CTX_KV8_LAYER_STRIDE
g_ctx_scores_off: resq 1        ; runtime CTX_SCORES_OFF or CTX_KV8_SCORES_OFF
g_ctx_total:    resq 1          ; runtime CTX_TOTAL or CTX_KV8_TOTAL
g_lm_w2bit:     resq 1          ; 135.1 MB 2-bit Lloyd-Max head_screen shadow (packed from g_output_w at startup)
g_tok_hist_ptr: resq 1          ; active host u32[Q4_MAX_SEQ] token history pointer
%ifndef QSA_CTX
g_kv_k_cur:     resq 1          ; active dense K_cache GPU VA (g_state + ST_KV_K or CB slot K)
g_kv_v_cur:     resq 1          ; active dense V_cache GPU VA (g_state + ST_KV_V or CB slot V)
%endif
tok_hist:       resd Q4_MAX_SEQ
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
g_max_new:      resd 1          ; most tokens to emit (2nd CLI positional, default 80; from the request when SERVE_STDIN)
srv_hdr:        resd 2          ; SERVE_STDIN request header: n_prompt, max_new (u32 little-endian)
global g_samp_active
g_samp_active:  resd 1          ; 1 if current forward pass needs exact Top-512 logit sampling
cb_bonus_tok:   resd 1          ; verified/sampled bonus token for Pass 1.5 / Pass 2
%ifdef SERVE_CB
alignb 16
cb_slots:       resb (Q4_MAX_SLOTS * CBSlot_size)
cb_tok_hist:    resd (Q4_MAX_SLOTS * Q4_MAX_SEQ)
cb_use_clock:   resq 1
g_cb_h_mtp_bo:  resq 1          ; Q4_MAX_SLOTS * 32 KiB saved post-L39 h_mtp buffers
%ifndef QSA_CTX
g_cb_kv_bo:     resq 1          ; Q4_MAX_SLOTS * 88 MiB dense KV caches
%endif
cb_active:      resd 1
cb_eof:         resd 1
cb_dec_rr:      resd 1
cb_ring_owner:  resd 1          ; slot index currently owning g_state MTP ring, or -1 (none)
cb_pf_tick:     resd 1          ; 1 = the previous scheduler tick ran prefill: decode gets the next tick
cb_pf_rr:       resd 1
cb_pf_chunks:   resd 1
cb_df2_nonelig_tick: resd 1     ; 1 = the previous tick ran Pass 3 for non-eligible decode slots
alignb 8
cb_last_pf:     resq 1
cb_batch_n:     resd 1
cb_pad_b:       resd 1          ; 4 when cb_batch_n <= 4, 8 when cb_batch_n > 4
cb_batch_slots: resd 8
cb_batch_toks:  resd 8
cb_drain_buf:   resb 4096
cb_batch_pos:   resd 8
cb_batch_hist:  resq 8
cb_batch_state: resq 8
cb_batch_ctx:   resq 8
cb_batch_kv_v:  resq 8
cb_pollfd:      resb 8
cb_frame:       resb 64         ; holds cmd=1 (16 B) or cmd=3 ADD_SAMPLED (40 B) header
cb_hex_buf:     resb 16
alignb 8
cb_pool_va:     resq (Q4_MAX_SLOTS + ST_N_SLOTS + 2)
cb_df2_pair:    resd 2
cb_df2_oldpos:  resd 2
cb_df2_nemit:   resd 2
cb_df2_bonus:   resd 2
%endif
%define PROMPT_FILE_MAX (8 << 20) ; CLI @path prompt text bound (8 MiB)
prompt_buf:     resb PROMPT_FILE_MAX
path_s1:        resb 512
path_s2:        resb 512
global g_wmma_i8, g_kv8
g_wmma_i8:      resd 1          ; 1 if --wmma-i8 or PLASM_WMMA_I8=1
g_kv8:          resd 1          ; 1 if --kv8 or PLASM_KV8=1 (orthogonal to g_wmma_i8)
g_tf_n:         resd 1          ; --tf N: teacher-forced logit dump count (0 = normal generate)
g_tf_total_n:   resd 1          ; original n_prompt saved when --tf N active
g_tf_fd:        resd 1          ; output fd for PLASM_KLD_DUMP
g_kld_dump_path: resq 1         ; path from PLASM_KLD_DUMP=<path>
g_kld_hdr:      resd 4          ; 16-byte KLD1 file header
g_kld_tok:      resd 1          ; target token u32 scratch

section .text
global _start

fatal:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; print_u64(rdi = val)
print_u64:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

; Helper: allocate a 96-byte kernarg slot from the per-token arena into %1
%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Helper: enqueue kernel at KSLOT_%1 with kernarg in r9
; Preserves rbx, r12..r15
%macro ENQ 5                    ; kslot, grid_x, block_x, lds_bytes, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro

%ifdef LMH_SCREEN
; run_draft_lmh: the MTP draft head's argmax (first LMH_DRAFT_ROWS rows of output.weight) for the token in
; ACT_CUR_Q8 -> KSLOT_HOST_ARGMAX[0], through the 2-bit screen (lmh_screen.inc): k_lmh_screen_b1 (screen scores,
; threshold = LMH_K-th largest per-128-row maximum), k_lmh_pick (exact Q4_0 scores of the candidates, 256 partials),
; k_argmax_partials. The draft only proposes tokens; the verify head (exact Q4_0) decides every output token, so a
; screen miss can cost acceptance but never changes the generated ids. rbx = g_state; preserves rbx, r12..r15.
run_draft_lmh:
    ALLOC_KA r9
    lea rax,[rbx+ACT_LMH_T]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_LMH_CM]
    mov [r9+0x08],rax
    mov rax,[g_lmh_screen]
    mov [r9+0x10],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rax
    mov dword [r9+0x20],LMH_DRAFT_ROWS
    mov dword [r9+0x24],LMH_K
    lea rax,[rbx+ACT_LMH_SYNC]
    mov [r9+0x28],rax
    mov dword [r9+0x30],((LMH_DRAFT_ROWS / 128) * 4608)   ; group stride of the screen
    mov rdi,[g_code_vram]
    add rdi,KSLOT_LMH_SCREEN_B1
    mov rsi,r9
    mov edx,LMH_DRAFT_ROWS      ; grid: M / 128 workgroups of 128
    mov ecx,128
    mov r8d,128
    mov r9d,1
    call kfd_enqueue

    ALLOC_KA r9
    lea rax,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rax
    mov rax,[g_draft_output_q4]
    mov [r9+0x10],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rax
    lea rax,[rbx+ACT_LMH_T]
    mov [r9+0x20],rax
    lea rax,[rbx+ACT_LMH_CM]
    mov [r9+0x28],rax
    mov dword [r9+0x30],LMH_DRAFT_ROWS
    mov dword [r9+0x34],(LMH_DRAFT_ROWS / 128)
    lea rax,[rbx+ACT_LMH_SYNC]
    mov [r9+0x38],rax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_LMH_PICK
    mov rsi,r9
    mov edx,(256 * 32)          ; 256 workgroups of 32
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],256
    mov dword [r9+0x1C],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_ARGMAX_PARTIALS
    mov rsi,r9
    mov edx,256                 ; one workgroup of 256
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call kfd_enqueue
    ret
%endif

; Helper: quantize FP32 vector -> Q8_1 (rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2 rows/wave32 2x-unrolled DP4A)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 Batched (reads W ONCE for B_VERIFY tokens!)
; rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Batched DP4A GEMV Q8 (reads W ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q8_b4:
    cmp dword [g_wmma_i8],0
    je .q8b4_default
    test ecx,63
    jnz .q8b4_default
    test r8d,31
    jnz .q8b4_default
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],B_VERIFY
    mov [r11+0x24],eax
    mov [r11+0x28],r10d
    mov edx,r8d
    shr edx,5
    mov [r11+0x2C],edx
    mov dword [r11+0x30],0
    mov edx,ecx
    shr edx,6
    mov [r11+0x34],edx
    mov edx,ecx
    shl edx,1
    mov rdi,[g_code_vram]
    add rdi,KSLOT_DF_Q8_WMMA_I8
    mov rsi,r11
    mov ecx,128
    xor r8d,r8d
    jmp kfd_enqueue
.q8b4_default:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax          ; y_stride_bytes
    mov [r11+0x24],r10d         ; x_stride_bytes
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,8192
    je .q8_k8192
    cmp r8d,256
    je .q8_k256
    cmp r8d,2048
    jb .q8_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, 0 K-loop for K=8192 hc_dn!)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    jmp kfd_enqueue
.q8_k256:
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/Wave32, 0% idle lanes for K=256 hc_up!)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q5_K (rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q5k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,5                   ; M * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q5K
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 Batched (reads W_bf16 ONCE for B_VERIFY tokens!)
run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    test r8d,1023
    jnz .bf16b4_slow
    shl edx,7                   ; M * 128 (4 Wave32s, b128, K%1024==0, bit-exact w/ B=8!)
    add rdi,KSLOT_GEMV_BF16_B8_FAST
    mov ecx,128
    mov r8d,128
    jmp kfd_enqueue
.bf16b4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_BF16
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 Batched (reads W_q4_0 ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W_q4_0, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp dword [g_wmma_i8],0
    je .q4_b4_default
    test ecx,63
    jnz .q4_b4_default
    test r8d,127
    jnz .q4_b4_default
    shl edx,1                   ; (M / 64) * 128 = M * 2
    add rdi,KSLOT_Q4_0_WMMA_B16_I8
    mov ecx,128
    mov r8d,2560
    jmp kfd_enqueue
.q4_b4_default:
%if B_VERIFY == 4
    cmp r8d,512
    jne .q4_chk2048
    test ecx,1
    jnz .q4_slow
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2-row/wave, 0 LDS, K=512, bit-exact w/ B=8!)
    add rdi,KSLOT_GEMV_Q4_0_B8_K512
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q4_chk2048:
    cmp r8d,2048
    jb .q4_slow
%ifdef Q4GEMV_ROWS_LOG2
    ; gfx1151 port: the gfx1151 kernel (arch/gfx1151/engines/qwen4ctx/gen_q4gemv.py) does 2^Q4GEMV_ROWS_LOG2
    ; rows per 64-thread workgroup at K = 2048, 2^Q4GEMV_ROWS_LOG2_K4096 at K = 4096: grid = ceil(M / rows).
    ; It handles only K = 2048 and 4096; any other K takes the k_gemv_q4_0_b4 path.
    mov ecx,Q4GEMV_ROWS_LOG2
    cmp r8d,2048
    je .q4_rows
    mov ecx,Q4GEMV_ROWS_LOG2_K4096
    cmp r8d,4096
    jne .q4_slow
.q4_rows:
    mov eax,1
    shl eax,cl
    lea edx,[edx+eax-1]
    shr edx,cl
%endif
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/wave32 Q4_0)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call Deduplicated B=4 MoE Down-Reduce by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q5K_B128
%else
    add rdi,KSLOT_MOE_DN_Q5K
%endif
    jmp .go
.q6k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q6K_B128
%else
    add rdi,KSLOT_MOE_DN_Q6K
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Fused MoE Gate+Up+SwiGLU by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_gu_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp fatal
.q4k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q4K_B128
%else
    add rdi,KSLOT_MOE_GU_Q4K
%endif
    jmp .go
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q5K_B128
%else
    add rdi,KSLOT_MOE_GU_Q5K
%endif
    jmp .go
.iq4xs:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_IQ4XS_B128
%else
    add rdi,KSLOT_MOE_GU_IQ4XS
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call MoE expert GEMV by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_Q5K
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_Q6K
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_IQ4XS
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: run_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Reads ACT_RES_HC -> writes ACT_CUR (2048) & ACT_HC_LO_INJ (260 or 256)
run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ; 1. Grouped RMSNorm + Fused Q8_1: ACT_XN & ACT_XN_Q8 = rms_norm(ACT_RES_HC, norm_w)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; 2. Down + inject matmul (Q8_0): ACT_HC_LO_INJ = down_w @ ACT_XN_Q8
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q8

    ; 3. Scale 0.25 + SiLU + Fused Q8_1 -> ACT_LO_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    ; 4. Up matmul (Q8_0): ACT_HC_GATE = up_w @ ACT_LO_Q8
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q8

    ; 5. Pre-mix + Fused Q8_1: writes BOTH ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1)!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: run_hc_mix_q5k(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Same as run_hc_mix, using Q5_K dense weights for blk.40 (MTP)!
run_hc_mix_q5k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef QSA_CTX
; ============================================================================
; qsa_attn_layer(edi = p0, esi = nrows) - QSA attention of one full-attention layer (qwen4_ctx.inc section 4)
; for rows at positions p0 .. p0 + nrows - 1; nrows is 1 or B_VERIFY. Needs rbx = g_state, r15 = layer record
; (trunk QSA layer or blk.40); the caller has queued the Q/K/V GEMVs into ACT_ATTN_QFULL/K/V. Queues:
;   a. indexer GEMV (BF16 [640 x 2048] . ACT_CUR f32 -> ACT_QSA_IQK), parallel with the Q/K/V GEMVs
;   b. k_qsa_qk_rope: Q/gate split, Q/K RMSNorm, RoPE, K/V store into the layer's context store
;   c. k_qsa_iprep: indexer q norm + rope, raw keys, pooled keys of the blocks this launch completes
;   d. k_qsa_score + k_qsa_topk, only when some row has more than 512 visible blocks
;   e. k_qsa_attn (gathered split-K attention), f. k_qsa_combine -> ACT_ATTN_OUT f32 [nrows][16][256]
; -DQSA_LEGACY_DENSE: b, e and f are Plasm's k_qk_norm_rope + k_gqa_gate_fast instead (dense attention over
; every cell, valid only while p0 + nrows <= 2048; for A/B checks on a Halo). a and c still run.
; Fatal 0xE041 on a position or row count out of bounds, 0xE042 if the kernarg ring would overflow.
; Preserves rbx, rbp, r12..r15.
; ============================================================================
%macro QENQ 5                   ; kslot, grid_x (eax or imm), block_x, lds_bytes (r10d or imm), barrier
    mov edx,%2
    mov r8d,%4
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov ecx,(%3)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro
%macro CTXP 2                   ; dst reg64, offset in the layer's context store (r14)
    mov %1,%2
    add %1,r14
%endmacro

qsa_attn_layer:
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; p0
    mov r13d,esi                ; nrows
    lea eax,[r12d+r13d]
    cmp eax,Q4_MAX_SEQ
    ja .e_seq
    test r13d,r13d
    jz .e_seq
    cmp r13d,8
    ja .e_seq
.n_ok:
    ; kernarg ring: this routine takes at most 8 slots
    mov rax,[g_arena]
    add rax,(KSLOT_ARENA_SIZE - 8 * KSLOT_KERNARG_STRIDE)
    cmp [g_ka_ptr],rax
    ja .e_ka
    ; r14 = this layer's context store
    mov eax,[r15+Q4Layer.state_idx]
    cmp eax,QSA_CTX_LAYERS
    jae .e_seq
    mov rcx,[g_ctx_layer_stride]
    imul rax,rcx
    add rax,[g_ctx]
    mov r14,rax

    ; a. indexer GEMV
    lea rdi,[rbx+ACT_QSA_IQK]
    mov rsi,[r15+Q4Layer.idx_qk]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,QSA_IDX_ROWS
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K, V
    cmp r13d,1
    jne .gemv_b
    call run_gemv_bf16
    jmp .gemv_done
.gemv_b:
    mov eax,ACT_QSA_IQK_STRIDE  ; y row stride
    mov r10d,(Q4_N_EMBD * 4)    ; x row stride (ACT_CUR)
    cmp r13d,B_VERIFY
    ja .gemv_b8
    call run_gemv_bf16_b4       ; n_tok in 2..4
    jmp .gemv_done
.gemv_b8:
    call df_gemv_bf16_b8        ; n_tok in 5..8 (DFlash2 verify!)
.gemv_done:

%ifdef QSA_LEGACY_DENSE
%ifdef QSA_KV_F16
%error "QSA_LEGACY_DENSE requires F32 KV (build with QSA_KV_F16=0)"
%endif
    lea eax,[r12d+r13d]
    cmp eax,2048
    ja .e_seq
    ; b'. Plasm's Q/gate split + QK RMSNorm + RoPE (f32 turns) + K/V store
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x28],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r12d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    mov eax,(18*256)            ; B = 1: 18 workgroups; B: tok*32 + wg
    cmp r13d,1
    je .lg_grid
    imul eax,r13d,(32*256)
.lg_grid:
    QENQ KSLOT_QK_NORM_ROPE, eax, 256, 1024, 1
%else
    ; b. k_qsa_qk_rope (or k_qsa_qk_rope_kv8 under --wmma-i8)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+KA_QR_Q_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+KA_QR_GATE_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+KA_QR_QFULL],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+KA_QR_K_IN],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+KA_QR_V_IN],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_QR_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_QR_V_CACHE],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+KA_QR_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+KA_QR_K_NORM],rdx
    mov [r9+KA_QR_POS0],r12d
    mov [r9+KA_QR_NROWS],r13d
    imul eax,r13d,(18*32)
    cmp dword [g_kv8],0
    jne .qr_kv8
    QENQ KSLOT_QSA_QK_ROPE, eax, 32, 0, 1
    jmp .qr_done
.qr_kv8:
    QENQ KSLOT_QSA_QK_ROPE_KV8, eax, 32, 0, 1
.qr_done:
%endif

    ; c. k_qsa_iprep (needs only a; the barrier above already waited for it)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QSA_IQK]
    mov [r9+KA_IP_IQK],rdx
    lea rdx,[rbx+ACT_QSA_IQ]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,[g_ctx_ik_off]
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r12d
    mov [r9+KA_IP_NROWS],r13d
    QENQ KSLOT_QSA_IPREP, 256, 256, 4096, 0

%ifdef QSA_LEGACY_DENSE
    ; e'. Plasm's dense causal GQA + sigmoid gate over every cell -> ACT_ATTN_OUT
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x10],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r12d+1]            ; seq_len of row 0
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    imul eax,r13d,(16*32)
    QENQ KSLOT_GQA_GATE_FAST, eax, 32, 0, 1
%else
    ; d. short-context fast path, per row (qwen4_ctx.inc section 4): rows with (pos + 1) <= QSA_SHORT_CELLS
    ;    take dense VGPR-resident GQA (1 dispatch, 0 LDS, 0 partials: k_qsa_attn_pf or k_qsa_attn_pf_kv8),
    ;    the others split-K k_qsa_attn[_kv8] + k_qsa_combine.
    lea eax,[r12d+r13d]
    cmp eax,QSA_SHORT_CELLS
    jbe .short_dense            ; every row is short
    shr eax,2
    cmp eax,QSA_DENSE_NV
    jbe .dense
    mov ebp,eax                 ; nv_max
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QSA_IQ]
    mov [r9+KA_SC_IQ],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_SC_IP],rdx
    mov rdx,[g_ctx_scores_off]
    add rdx,[g_ctx]
    mov [r9+KA_SC_SCORES],rdx
    mov [r9+KA_SC_POS0],r12d
    mov [r9+KA_SC_NROWS],r13d
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],ebp
    lea eax,[rbp+127]
    and eax,~127                ; one key per lane, 128 per workgroup (q rows come through the scalar cache)
    QENQ KSLOT_QSA_SCORE, eax, 128, 0, 1

    ALLOC_KA r9
    mov rdx,[g_ctx_scores_off]
    add rdx,[g_ctx]
    mov [r9+KA_TK_SCORES],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r12d
    mov [r9+KA_TK_NROWS],r13d
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
    lea eax,[rbp+64]            ; ncols = max(64, pad64(nv_max + 1))
    and eax,~63
    mov ecx,64
    cmp eax,ecx
    cmovb eax,ecx
    mov [r9+KA_TK_NCOLS],eax
    mov eax,r13d
    shl eax,10
    QENQ KSLOT_QSA_TOPK, eax, 1024, 17920, 1
.dense:
    ; ebp = rows of this step that are short: rows 0 .. ebp-1 are left to .short_dense and split-K takes
    ; rows ebp .. nrows-1. 0 unless the step straddles the boundary (a sparse row is far past it).
    mov ebp,QSA_SHORT_CELLS
    sub ebp,r12d
    jae .split_rows
    xor ebp,ebp
.split_rows:
    ; e. gathered split-K attention (the partials are scratch: indexed by the row within this launch)
    ALLOC_KA r9
    mov eax,ebp
    shl eax,14                  ; first split-K row * 16384 (row stride of Q, gate and out)
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_AT_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_AT_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_AT_V_CACHE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_AT_SEL],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_AT_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_AT_PART_ML],rdx
    lea eax,[r12d+ebp]
    mov [r9+KA_AT_POS0],eax
    mov eax,r13d
    sub eax,ebp
    mov [r9+KA_AT_NROWS],eax
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0
    imul eax,eax,(2*QSA_NCH*256)
    cmp dword [g_kv8],0
    jne .at_kv8
    QENQ KSLOT_QSA_ATTN, eax, 256, 0, 1
    jmp .at_done
.at_kv8:
    QENQ KSLOT_QSA_ATTN_KV8, eax, 256, 0, 1
.at_done:

    ; f. merge chunks, normalize, sigmoid gate -> ACT_ATTN_OUT
    ALLOC_KA r9
    mov eax,ebp
    shl eax,14
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+KA_CB_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_CB_GATE],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_CB_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_CB_PART_ML],rdx
    lea eax,[r12d+ebp]
    mov [r9+KA_CB_POS0],eax
    mov eax,r13d
    sub eax,ebp
    mov [r9+KA_CB_NROWS],eax
    imul eax,eax,(16*32)
    QENQ KSLOT_QSA_COMBINE, eax, 32, 0, 1
    test ebp,ebp
    jz .qsa_attn_done
    mov r13d,ebp                ; straddling step: its short rows p0 .. p0 + ebp - 1 are next
.short_dense:
%ifndef QSA_KV_F16
    cmp dword [g_kv8],0
    je .short_dense_f32
%endif
    ; Short-context fast path: 1 launch of k_qsa_attn_pf (FP16 KV) or k_qsa_attn_pf_kv8 (KV8)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+KA_APF_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+KA_APF_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_APF_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_APF_V_CACHE],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+KA_APF_GATE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_APF_SEL],rdx
    mov [r9+KA_APF_POS0],r12d
    mov [r9+KA_APF_NROWS],r13d
    mov dword [r9+KA_APF_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_APF_SCALE+4],0
    mov eax,r13d
    shl eax,9                   ; nrows * 2 * 256
    cmp dword [g_kv8],0
    jne .sd_kv8
    QENQ KSLOT_QSA_ATTN_PF, eax, 256, 0, 1
    jmp .qsa_attn_done
.sd_kv8:
    QENQ KSLOT_QSA_ATTN_PF_KV8, eax, 256, 0, 1
%ifndef QSA_KV_F16
    jmp .qsa_attn_done
.short_dense_f32:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x10],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r12d+1]            ; seq_len of row 0
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    imul eax,r13d,(16*32)
    QENQ KSLOT_GQA_GATE_FAST, eax, 32, 0, 1
%endif
.qsa_attn_done:
%endif

    pop r14
    pop r13
    pop r12
    pop rbp
    ret
.e_seq:
    mov rdi,0xE041
    jmp fatal
.e_ka:
    mov rdi,0xE042
    jmp fatal
%endif

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos, edx = do_lm_head) -> eax = next_tok_id
;   do_lm_head = 0 skips output HC mix + 248K LM head + argmax (returns 0; ACT_H_MTP still saved)
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdx                    ; [rsp] = do_lm_head

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov rbx,[g_state]

    ; Reset per-token kernarg bump pointer
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding (Q5_K) & Layer-1 PLE n-gram lookup (IQ4_NL)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    mov rdi,[g_tok_hist_ptr]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d               ; il = 0..39
    lea r15,[g_layers]

.layer_loop:
    ; --- Layer 1 PLE / Engram ---
    cmp r14d,1
    jne .skip_ple

    ; ple_key = g_ple_key @ host_ple (BF16: 8192 x 2048)
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

    ; Grouped RMSNorm on key -> ACT_XN, and on res_hc -> ACT_HC_GATE (parallel!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; Signed-sqrt sigmoid gate -> ACT_PLE_GATED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1

    ; Grouped RMSNorm on ple_gated -> ACT_PLE_NORMED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; Dilated conv1d + silu + residual add into ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; Optional DFlash2 tap capture for B=1 token path (layers 20, 24, 28, 32, 36)
    cmp dword [g_df_enabled],0
    je .b1_no_df_tap
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .b1_no_df_tap
    test eax,3
    jnz .b1_no_df_tap
    shr eax,2                   ; col = 0..4
    shl rax,13                  ; col * 8192
    mov edx,r13d
    and edx,7                   ; slot = pos & 7
    imul rdx,rdx,40960
    add rax,rdx
    add rax,[g_df_taps]
    ALLOC_KA r9
    mov [r9+0x00],rax
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
.b1_no_df_tap:

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with QKVZ
    call run_gemv_q8

    ; Conv1d (k=4) + SiLU
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000        ; 3 * 8192 * 4
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    ; DeltaNet 128x128 step + RMSNorm * sigmoid(z) + Fused Q8_1 -> ACT_MIX_Q8
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768] ; z starts at +8192*4
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm] ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm] ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    ENQ KSLOT_DELTA128, (32*128), 128, 2048, 1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call run_gemv_q4_0
    jmp .after_mixer

.do_full_attn:
    ; === Full Attention ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call run_gemv_q4_0

%ifdef QSA_CTX
    ; QSA attention (indexer, Q/K norm + RoPE + K/V store, selection, gathered attention) -> ACT_ATTN_OUT
    mov edi,r13d                ; pos
    mov esi,1                   ; nrows
    call qsa_attn_layer
%else
    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22                  ; 4 MiB per attention layer
    mov r8,[g_kv_k_cur]
    add r8,rax
    mov r10,[g_kv_v_cur]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    mov r8,[g_kv_k_cur]
    add r8,rax
    mov r10,[g_kv_v_cur]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q4_0

.after_mixer:
    ; --- Post-Attention HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024] ; inject[0..3] at +256*4
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; --- Pre-FFN HC Mix ---
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix

    ; --- MoE Router (BF16: 256 x 2048) + Shared Expert Gate/Up/Inp ---
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Top-8 Router Softmax + Dedup (n_tok=1) + Shared Expert SwiGLU->Q8_1 (IN PARALLEL!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],1
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
    ; 1. Batched Gate experts: ACT_EXP_GATE[8, 512] = W_gate[topk] @ ACT_CUR_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0       ; batched gate/up mode
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ; 2. Batched Up experts: ACT_EXP_UP[8, 512] = W_up[topk] @ ACT_CUR_Q8 (parallel with gate!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q4_0

    ; 3. Batched MoE SwiGLU + Fused Q8_1 -> ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ; 4. Fused 8-Expert DP4A Down-Reduce on ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; --- Fused Add Shared Expert + Post-FFN HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats) for MTP draft!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    pop rax                     ; do_lm_head
    test eax,eax
    jz .skip_lm_head

    ; 4. Final Output HC Mix (replaces output_norm)
    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix

    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    ; 6. Exact Top-512 Sampling Collector (temp > 0) OR 2-Stage Vocab Argmax -> KSLOT_HOST_ARGMAX
%if SAMP_TOPK
    cmp dword [g_samp_active],0
    je .fwd_greedy_am
    mov edi,1
    call run_samp_topk
    call kfd_sync
    test rax,rax
    js .disp_err
    xor eax,eax
    jmp .fwd_ret
.fwd_greedy_am:
%endif
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1

    ; Single GPU sync per token!
    call kfd_sync
    test rax,rax
    js .disp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]
    jmp .fwd_ret

.skip_lm_head:
    call kfd_sync
    test rax,rax
    js .disp_err
    xor eax,eax

.fwd_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.disp_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_mtp_step(edi = tok_id, esi = pos, rdx = h_in_va, ecx = do_lm_head)
;   -> eax = predicted draft token id (also writes h_next -> ACT_H_MTP!)
; Runs 1-layer blk.40 (MTP / NextN) with its own KV cache (state_idx=10).
; ============================================================================
qwen4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov r14,rdx                 ; h_in_va
    push rcx                    ; [rsp] = do_lm_head
    mov rbx,[g_state]

    ; Reset kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding -> KSLOT_HOST_EMB
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 IN PARALLEL -> ACT_RES_HC!
    lea rdi,[rbx+ACT_RES_HC+0*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+1*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+2*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+3*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; Q, K, V in parallel (Q5_K)
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

%ifdef QSA_CTX
    ; QSA attention of blk.40 (ctx layer 10, its own position space) -> ACT_ATTN_OUT
    mov edi,r13d                ; MTP pos
    mov esi,1
    call qsa_attn_layer
%else
    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +40 MiB!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    mov r8,[g_kv_k_cur]
    add r8,rax
    mov r10,[g_kv_v_cur]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    mov r8,[g_kv_k_cur]
    add r8,rax
    mov r10,[g_kv_v_cur]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    ; Post-Attention HC Combine
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Pre-FFN HC Mix (Q5_K)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; MoE Router (BF16) + Shared Expert (Q5_K)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
%ifdef GFX1151_DEC
    mov qword [r9+0x18],0       ; no dedup
    mov dword [r9+0x30],1       ; one token
    ENQ KSLOT_DEC_ROUTER_DEDUP, 32, 32, 0, 1
%else
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],1
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1
%endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; Batched 8-Expert MoE Gate/Up + Shared Expert Down
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; Fused Add Shared Expert + Post-FFN HC Combine -> ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Save h_next -> ACT_H_MTP
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    pop rcx                     ; do_lm_head
    test ecx,ecx
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k

%ifdef LMH_SCREEN
    ; 64K draft head through its 2-bit screen + exact Q4_0 scores of the candidates (drafts only: run_draft_lmh)
    call run_draft_lmh
%else
    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s = 98.4% roofline!) + Stage-2 Argmax!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1
%endif

.mtp_sync:
    call kfd_sync
    test rax,rax
    js .mtp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.mtp_err:
    mov rdi,0xE021
    jmp fatal

; ============================================================================
; run_lmhead_2bit(edi = n_tok in 1..8)
;   2-bit Lloyd-Max head_screen (135.1 MB) -> top-32 chunk picker -> exact Q4_0
;   verify on all 4096 rows of top-32 chunks/tok -> KSLOT_HOST_ARGMAX[0..n_tok-1].
;   100.0% bit-exact argmax vs full 286.1 MB Q4_0 LM head at ~2x higher speed!
; ============================================================================
run_lmhead_2bit:
    push rbx
    push r12
    mov r12d,edi                ; n_tok (1..8)
    mov rbx,[g_state]

    ; Stage 1: 2-bit head_screen over ACT_CUR_Q8 (B=8) -> ACT_ARGMAX_VAL/IDX [8 x 1940]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    cmp dword [g_wmma_i8],0
    jne .hs2b_b8_i8
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 1
    jmp .hs2b_b8_done
.hs2b_b8_i8:
    ENQ KSLOT_HEAD_SCREEN_2BIT_I8, (1940*128), 128, 2048, 1
.hs2b_b8_done:

    ; Stage 2: Pick top-32 chunks per token -> ACT_HEAD_CHUNKS [n_tok x 32]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HEAD_CHUNKS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_HEAD_ROWS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],32
    mov qword [r9+0x28],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_PICK_TOPH
    mov rsi,r9
    mov edx,r12d
    shl edx,6                   ; n_tok * 64
    mov ecx,64
    mov r8d,8704
    mov r9d,1
    call kfd_enqueue

    ; Stage 3: Exact Q4_0 verify of ALL 128 rows in each of the top-32 chunks (4096 rows/tok!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_HEAD_VER_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HEAD_VER_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_HEAD_CHUNKS]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_VOCAB
    mov dword [r9+0x2C],5       ; H_log2 = 5 (H = 32)
    mov dword [r9+0x30],2560
    mov dword [r9+0x34],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_VERIFY_Q4
    mov rsi,r9
    mov edx,r12d
    shl edx,11                  ; n_tok * 32 * 64
    mov ecx,64
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

    ; Stage 4: Final argmax over the 32 verified chunk winners -> KSLOT_HOST_ARGMAX[0..n_tok-1]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HEAD_VER_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HEAD_VER_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],32
    mov dword [r9+0x1C],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_ARGMAX_PARTIALS
    mov rsi,r9
    mov edx,r12d
    shl edx,8                   ; n_tok * 256
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call kfd_enqueue

    pop r12
    pop rbx
    ret

; ============================================================================
; run_hc_mix_b4(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M)
; Runs Hyper-Connections HC-4 mix for ALL 4 tokens simultaneously, reading
; down_w and up_w ONCE via k_gemv_q8_b4!
; ============================================================================
run_hc_mix_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M (260 or 256)
    mov rbx,[g_state]

    ; 1. ONE batched k_hc_norm (16 groups = 4 tokens x 4 streams, fused Q8_1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (B_VERIFY*4*256), 256, 1024, 1
    jmp hc_b4_body

; Entry when ACT_XN & ACT_XN_Q8 were ALREADY computed by fused k_hc_comb_norm!
run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

hc_b4_body:
    ; 2. ONE batched down_w (Q8_0) @ ACT_XN_Q8[0..B-1] -> ACT_HC_LO_INJ[0..B-1] (stride 2048B)
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

%ifdef HC_UP_MIX
%if B_VERIFY != 4 || Q4_HC_DIM != 8192 || Q4_HC_LR != 256
%error "HC_UP_MIX: the gfx1151 k_gemv_q8_b4_k256 is built for 4 tokens (MTP_K = 3), hc_up 8192 x 256"
%endif
    ; 3+4+5. ACT_CUR / ACT_CUR_Q8 = pre_mix(ACT_XN, up_w @ Q8_1(silu(0.25 * ACT_HC_LO_INJ))) for all
    ; B_VERIFY tokens in one dispatch: the gfx1151 k_gemv_q8_b4_k256 does k_scale_silu and k_hc_pre_mix
    ; itself (same results bit for bit; the gate stays in LDS)
    ALLOC_KA r9
    mov [r9+0x08],r14           ; up_w
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_HC_DIM
    mov dword [r9+0x1C],Q4_HC_LR
    mov dword [r9+0x24],2048    ; lo row stride (ACT_HC_LO_INJ)
    mov dword [r9+0x28],B_VERIFY
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x40],rdx
    ENQ KSLOT_GEMV_Q8_B4_K256, ((Q4_N_EMBD / 32) * 256), 256, 0, 1
%else
    ; 3. ONE batched k_scale_silu (B_VERIFY workgroups -> ACT_LO_Q8[0..B-1]!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (B_VERIFY*256), 256, 0, 1

    ; 4. ONE batched up_w (Q8_0) @ ACT_LO_Q8[0..B-1] -> ACT_HC_GATE[0..B-1]
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ; 5. ONE batched k_hc_pre_mix -> ACT_CUR & ACT_CUR_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (B_VERIFY*Q4_N_EMBD), 256, 0, 1
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
; ============================================================================
qwen4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; &toks[4]
    mov r13d,esi                ; base_pos
    mov rbx,[g_state]

    ; Reset per-batch kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side embeddings & PLE lookups for all B_VERIFY tokens
    xor r14d,r14d               ; t = 0..B_VERIFY-1
.b4_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13                  ; t * 8192
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    mov rdi,[g_tok_hist_ptr]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
%ifdef PLE_B4
    lea rdx,[rbx+rdx+ACT_PLE_EMB] ; VRAM: the GEMVs below read it from every wave (L2-cached)
%else
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
%endif
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,B_VERIFY
    jb .b4_emb

    ; 2. Compute B_VERIFY target slot bases (cur_slot + 1..B_VERIFY) % ST_N_SLOTS + k_init_hc!
    mov ecx,[g_cur_slot]
    xor r8d,r8d
.init_slots:
    inc ecx
    cmp ecx,ST_N_SLOTS
    jb .sl_ok
    xor ecx,ecx
.sl_ok:
    mov [g_b4_slots+r8*4],ecx
    mov rax,rcx
    shl rax,26                  ; slot * 64 MiB (0x04000000)
    add rax,rbx
    mov [g_b4_bases+r8*8],rax
    inc r8d
    cmp r8d,B_VERIFY
    jb .init_slots

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (B_VERIFY*Q4_N_EMBD), 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    ; --- Layer 1 PLE / Engram (single-read batched 4-wave BF16 GEMV across B_VERIFY tokens!) ---
    cmp r14d,1
    jne .b4_skip_ple

%ifdef PLE_B4
    ; ple_key / ple_val for all B_VERIFY tokens: the batched BF16 GEMV reads each weight once
    ; (32 + 8 MiB) instead of once per token.
    ; x = the PLE lookups the CPU wrote to ACT_PLE_EMB (VRAM) before this batch, not to the
    ; uncached host arena: every wave of the GEMV reads all of x.
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768               ; y row stride (ACT_PLE_KEY)
    mov r10d,8192               ; x row stride (ACT_PLE_EMB)
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192                ; y row stride (ACT_PLE_VAL)
    mov r10d,8192
    call run_gemv_bf16_b4
%else
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call run_gemv_bf16_b4
%endif

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
    %else
        mov rdx,[g_b4_bases + (_t-1)*8]
        add rdx,ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    ENQ KSLOT_COPY_F32, ((9 * 8192) / 4), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%assign _t (_t + 1)
%endrep

.b4_skip_ple:
    ; --- Pre-Attention Batched HC Mix (layers >= 2 skip k_hc_norm via fused k_hc_comb_norm!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call run_hc_mix_b4_after_norm
.b4_pre_attn_done:
    ; DFlash2 tap capture for B=4 verify (DF_B=4) at layers 20, 24, 28, 32, 36
    cmp dword [g_df_enabled],0
    je .b4_no_tap
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .b4_no_tap
    test eax,3
    jnz .b4_no_tap
    shr eax,2
    shl rax,13
    add rax,[g_df_taps]
    push rax
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[rsp]
    add rdx,(_t * 40960)
    mov [r9+0x00],rdx
    lea rdx,[rbx + ACT_CUR + _t*8192]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    %if _t == 0
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
    %else
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 0
    %endif
%assign _t (_t + 1)
%endrep
    pop rax
.b4_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4) ===
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b4

    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 1
%else
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx  ; S_out[_t]
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    push r9
    ENQ KSLOT_DELTA128_B4_FAST, (256*32), 32, 0, 1
    pop r9
    ENQ KSLOT_GDN_NORM_GATE_Q8, (128*32), 32, 0, 1
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4, Q4_0!) ===
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

%ifdef QSA_CTX
    ; QSA attention for all B_VERIFY rows at base_pos .. base_pos + B_VERIFY - 1 -> ACT_ATTN_OUT[0..B-1]
    mov edi,r13d                ; base pos
    mov esi,B_VERIFY
    call qsa_attn_layer
%else
    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    mov r10,[g_kv_k_cur]
    add r10,rax
    mov r11,[g_kv_v_cur]
    add r11,rax
    push r10
    push r11
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; base pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1

    ; ONE batched causal GQA decode + fused inline Q8_1 -> ACT_MIX_Q8 across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*16*32), 32, 0, 1
    add rsp,16

%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4

.b4_after_mixer:
    ; --- Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!) ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

    ; --- Pre-FFN Batched HC Mix (skips k_hc_norm!) ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b4_after_norm

    ; --- Batched Shared Expert Gate/Up (Q4_0 B=4!) + Router BF16 + Shexp Gate Inp IN PARALLEL! ---
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b4

    ; ONE Fused Router Softmax + Sorted 64-Elem Dedup (kills 40 dispatches + 40 barriers!)
    ; + Shexp SwiGLU->Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],B_VERIFY
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 0

    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU + Shexp Down IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_gu_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b4

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1

    ; ONE Deduplicated MoE Down-Reduce across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],B_VERIFY
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_by_type

    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
    test r14d,r14d
    jnz .b4_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (B_VERIFY*Q4_HC_DIM), 256, 0, 1
    jmp .b4_layer_next

.b4_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax           ; next layer's hc_attn_norm or g_out_hc_norm!
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

.b4_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1

    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm

    ; 5. Sampling path (temp > 0): exact full 248K Q4_0 logits -> exact Top-512 radix collector!
%if SAMP_TOPK
    cmp dword [g_samp_active],0
    je .b4_lm_greedy
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4
    mov edi,B_VERIFY
    call run_samp_topk
    jmp .b4_lm_done
.b4_lm_greedy:
%endif
    ; 2-bit Lloyd-Max head_screen (135.1 MB) + exact Q4_0 top-32 chunk verify (4096 rows/tok -> 100% exact!)
    cmp qword [g_lm_w2bit],0
    je .b4_lm_q4_fallback
    mov edi,B_VERIFY
    call run_lmhead_2bit
    jmp .b4_lm_done
.b4_lm_q4_fallback:
    ; Fallback: Chunked R=128 248K Q4_0 LM Head + 1-dispatch Stage-2 Argmax
%if B_VERIFY == 4
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
%else
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; 6. B_VERIFY parallel 2-Stage Argmax -> KSLOT_HOST_ARGMAX[0..B-1]
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS + _t*(Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    %if _t == 0
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX + _t*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x10],rdx
    %if _t == 0
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep
%endif
.b4_lm_done:

    call kfd_sync
    test rax,rax
    js .b4_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b4_err:
    mov rdi,0xE022
    jmp fatal

%ifdef SERVE_CB
; ============================================================================
; Continuous-Batching Parallel Decode (SERVE_CB: B=4 for 1..4 slots, B=8 for 5..8 slots)
; ============================================================================

; B=8 kernel dispatch helpers (true single-read W across all 8 rows!)
run_gemv_f32_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32_B8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_bf16_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    test r8d,1023
    jnz .bf16b8_slow
    shl edx,7                   ; M * 128 (4 Wave32s, b128, K%1024==0)
    add rdi,KSLOT_GEMV_BF16_B8_FAST
    mov ecx,128
    mov r8d,128
    jmp kfd_enqueue
.bf16b8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_BF16_B8
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q8_b8:
    cmp dword [g_wmma_i8],0
    je .q8b8_default
    test ecx,63
    jnz .q8b8_default
    test r8d,31
    jnz .q8b8_default
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],8
    mov [r11+0x24],eax
    mov [r11+0x28],r10d
    mov edx,r8d
    shr edx,5
    mov [r11+0x2C],edx
    mov dword [r11+0x30],0
    mov edx,ecx
    shr edx,6
    mov [r11+0x34],edx
    mov edx,ecx
    shl edx,1
    mov rdi,[g_code_vram]
    add rdi,KSLOT_DF_Q8_WMMA_I8
    mov rsi,r11
    mov ecx,128
    xor r8d,r8d
    jmp kfd_enqueue
.q8b8_default:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,8192
    je .q8b8_k8192
    cmp r8d,256
    jne .q8b8_fast
    test ecx,3
    jnz .q8b8_fast
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4-row/wave, 0 LDS, K=256)
    add rdi,KSLOT_GEMV_Q8_B8_K256
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q8b8_fast:
    shl edx,6                   ; M * 64 (2 Wave32s, b128, K=2048)
    add rdi,KSLOT_GEMV_Q8_B8_FAST
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue
.q8b8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, K=8192)
    add rdi,KSLOT_GEMV_Q8_B8_K8192
    mov ecx,256
    mov r8d,256
    jmp kfd_enqueue

run_gemv_q4_0_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],8
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp dword [g_wmma_i8],0
    je .q4b8_default
    test ecx,63
    jnz .q4b8_default
    test r8d,127
    jnz .q4b8_default
    shl edx,1                   ; (M / 64) * 128 = M * 2
    add rdi,KSLOT_Q4_0_WMMA_B16_I8
    mov ecx,128
    mov r8d,2560
    jmp kfd_enqueue
.q4b8_default:
    cmp r8d,512
    jne .q4b8_chk2048
    test ecx,1
    jnz .q4b8_slow
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2-row/wave, 0 LDS, K=512)
    add rdi,KSLOT_GEMV_Q4_0_B8_K512
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q4b8_chk2048:
    cmp r8d,2048
    jb .q4b8_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, K>=2048)
    add rdi,KSLOT_GEMV_Q4_0_B8_FAST
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue
.q4b8_slow:
    shl edx,5                   ; M * 32 (1 Wave32 fallback)
    add rdi,KSLOT_GEMV_Q4_0_B8
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_moe_gu_b8_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .gu8_q4k
    cmp eax,GGML_TYPE_Q5_K
    je .gu8_q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .gu8_iq4xs
    mov rdi,0xE006
    jmp fatal
.gu8_q4k:
    add rdi,KSLOT_MOE_GU_Q4K_B8_SR
    jmp .gu8_go
.gu8_q5k:
    add rdi,KSLOT_MOE_GU_Q5K_B8_SR
    jmp .gu8_go
.gu8_iq4xs:
    add rdi,KSLOT_MOE_GU_IQ4XS_B8_SR
.gu8_go:
    mov ecx,256                 ; 8 Wave32s x 4 rows = 32 contiguous rows + inline Q8_1 quant!
    mov r8d,1024
    jmp kfd_enqueue

run_moe_dn_b8_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .dn8_q5k
    cmp eax,GGML_TYPE_Q6_K
    je .dn8_q6k
    mov rdi,0xE007
    jmp fatal
.dn8_q5k:
    add rdi,KSLOT_MOE_DN_Q5K_B8_PIPE
    jmp .dn8_go
.dn8_q6k:
    add rdi,KSLOT_MOE_DN_Q6K_B8_PIPE
.dn8_go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_hc_mix_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
    jmp hc_b8_body

run_hc_mix_b8_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]
hc_b8_body:
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b8

%ifndef HC_UP_MIX
    cmp dword [g_wmma_i8],0
    jne .hc_b8_up_i8
%endif
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_UP_MIX_B8, (64*1024), 1024, 3328, 1
%ifndef HC_UP_MIX
    jmp .hc_b8_done
.hc_b8_up_i8:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (8*256), 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (8*Q4_N_EMBD), 256, 0, 1
.hc_b8_done:
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Dynamic CB width dispatchers (cb_pad_b == 4 -> B=4 fast kernels; cb_pad_b == 8 -> B=8 fast kernels)
run_gemv_f32_cb:
    cmp dword [cb_pad_b],8
    je run_gemv_f32_b8
    jmp run_gemv_f32_b4

run_gemv_bf16_cb:
    cmp dword [cb_pad_b],8
    je run_gemv_bf16_b8
    jmp run_gemv_bf16_b4

run_gemv_q8_cb:
    cmp dword [cb_pad_b],8
    je run_gemv_q8_b8
    jmp run_gemv_q8_b4

run_gemv_q4_0_cb:
    cmp dword [cb_pad_b],8
    je run_gemv_q4_0_b8
    jmp run_gemv_q4_0_b4

run_hc_mix_cb:
    cmp dword [cb_pad_b],8
    je run_hc_mix_b8
    jmp run_hc_mix_b4

run_hc_mix_cb_after_norm:
    cmp dword [cb_pad_b],8
    je run_hc_mix_b8_after_norm
    jmp run_hc_mix_b4_after_norm

run_moe_gu_cb_by_type:
    cmp dword [cb_pad_b],8
    je run_moe_gu_b8_by_type
    jmp run_moe_gu_by_type

run_moe_dn_cb_by_type:
    cmp dword [cb_pad_b],8
    je run_moe_dn_b8_by_type
    jmp run_moe_dn_by_type

%ifdef QSA_CTX
; qsa_attn_layer_cb(edi = batch_n) - Multi-slot QSA attention for cb_batch_n (1..8)
; independent slots in parallel! Needs rbx = g_state, r15 = layer record.
; Caller has already queued batched Q, K, V GEMVs (B=4 or B=8).
qsa_attn_layer_cb:
    push rbp
    push r12
    push r13
    push r14
    sub rsp,24                  ; [rsp+0]=batch_n, [rsp+4]=t, [rsp+8]=layer_off, [rsp+16]=first launch of a stage

    mov [rsp+0],edi             ; batch_n (1..8)
    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,[g_ctx_layer_stride]
    imul rax,rcx
    mov [rsp+8],rax             ; layer_off

    ; a. ONE batched indexer GEMV (B=4 or B=8, parallel with Q, K, V) -> ACT_QSA_IQK[0..B-1]
    lea rdi,[rbx+ACT_QSA_IQK]
    mov rsi,[r15+Q4Layer.idx_qk]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,QSA_IDX_ROWS
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,ACT_QSA_IQK_STRIDE
    mov r10d,(Q4_N_EMBD * 4)
    call run_gemv_bf16_cb

    ; b. k_qsa_qk_rope for t = 0..batch_n-1 (parallel across slots!)
    xor r12d,r12d
.qcb_qr:
    cmp r12d,[rsp+0]
    jae .qcb_qr_done
    mov r14,[cb_batch_ctx + r12*8]
    add r14,[rsp+8]
    ALLOC_KA r9
    mov eax,r12d
    shl rax,14                  ; t * 16384
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_QR_Q_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_QR_GATE_OUT],rdx
    shl rax,1                   ; t * 32768
    lea rdx,[rbx+ACT_ATTN_QFULL+rax]
    mov [r9+KA_QR_QFULL],rdx
    mov eax,r12d
    shl rax,11                  ; t * 2048
    lea rdx,[rbx+ACT_ATTN_K+rax]
    mov [r9+KA_QR_K_IN],rdx
    lea rdx,[rbx+ACT_ATTN_V+rax]
    mov [r9+KA_QR_V_IN],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_QR_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_QR_V_CACHE],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+KA_QR_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+KA_QR_K_NORM],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+KA_QR_POS0],eax
    mov dword [r9+KA_QR_NROWS],1
    mov r10d,1
    test r12d,r12d
    jz .qcb_qr_b
    xor r10d,r10d
.qcb_qr_b:
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_QK_ROPE
    cmp dword [g_kv8],0
    je .qcb_qr_slot
    mov eax,KSLOT_QSA_QK_ROPE_KV8
.qcb_qr_slot:
    add rdi,rax
    mov rsi,r9
    mov edx,(18*32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .qcb_qr
.qcb_qr_done:

    ; c. k_qsa_iprep for t = 0..batch_n-1 (parallel with stage b; already waited on GEMVs!)
    xor r12d,r12d
.qcb_ip:
    cmp r12d,[rsp+0]
    jae .qcb_ip_done
    mov r14,[cb_batch_ctx + r12*8]
    add r14,[rsp+8]
    ALLOC_KA r9
    mov eax,r12d
    imul eax,eax,ACT_QSA_IQK_STRIDE
    lea rdx,[rbx+ACT_QSA_IQK+rax]
    mov [r9+KA_IP_IQK],rdx
    mov eax,r12d
    shl rax,11                  ; t * 2048
    lea rdx,[rbx+ACT_QSA_IQ+rax]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,[g_ctx_ik_off]
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+KA_IP_POS0],eax
    mov dword [r9+KA_IP_NROWS],1
    ENQ KSLOT_QSA_IPREP, 256, 256, 4096, 0
    inc r12d
    jmp .qcb_ip
.qcb_ip_done:

    ; d. Step d of qsa_attn_layer, slot by slot: each slot's own position picks its kernel in stage e,
    ;    whatever the other slots of the pass hold. A short slot is done after stage e; the others take f,
    ;    and d1 and d2 when their row is sparse.
    ; d1. k_qsa_score for any sparse slot (nv = (pos + 1) >> 2 > QSA_DENSE_NV)
    mov dword [rsp+16],1        ; first_sparse = 1
    xor r12d,r12d
.qcb_sc:
    cmp r12d,[rsp+0]
    jae .qcb_sc_done
    mov r13d,[cb_batch_pos + r12*4]
    lea ebp,[r13d+1]
    shr ebp,2                   ; nv
    cmp ebp,QSA_DENSE_NV
    jbe .qcb_sc_next
    mov r14,[cb_batch_ctx + r12*8]
    mov rcx,r14
    add r14,[rsp+8]
    ALLOC_KA r9
    mov eax,r12d
    shl rax,11
    lea rdx,[rbx+ACT_QSA_IQ+rax]
    mov [r9+KA_SC_IQ],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_SC_IP],rdx
    mov rdx,[g_ctx_scores_off]
    add rdx,rcx
    mov [r9+KA_SC_SCORES],rdx
    mov [r9+KA_SC_POS0],r13d
    mov dword [r9+KA_SC_NROWS],1
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],ebp
    lea edx,[rbp+127]
    and edx,~127
    mov r10d,[rsp+16]
    mov dword [rsp+16],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_SCORE
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.qcb_sc_next:
    inc r12d
    jmp .qcb_sc
.qcb_sc_done:

    ; d2. k_qsa_topk for any sparse slot
    cmp dword [rsp+16],1
    je .qcb_tk_done             ; no sparse slots at all
    mov dword [rsp+16],1
    xor r12d,r12d
.qcb_tk:
    cmp r12d,[rsp+0]
    jae .qcb_tk_done
    mov r13d,[cb_batch_pos + r12*4]
    lea ebp,[r13d+1]
    shr ebp,2
    cmp ebp,QSA_DENSE_NV
    jbe .qcb_tk_next
    mov rcx,[cb_batch_ctx + r12*8]
    ALLOC_KA r9
    mov rdx,[g_ctx_scores_off]
    add rdx,rcx
    mov [r9+KA_TK_SCORES],rdx
    mov eax,r12d
    shl rax,12                  ; t * 4096 (QSA_SEL_STRIDE)
    lea rdx,[rbx+ACT_QSA_SEL+rax]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r13d
    mov dword [r9+KA_TK_NROWS],1
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
    lea eax,[rbp+64]
    and eax,~63
    mov ecx,64
    cmp eax,ecx
    cmovb eax,ecx
    mov [r9+KA_TK_NCOLS],eax
    mov r10d,[rsp+16]
    mov dword [rsp+16],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_TOPK
    mov rsi,r9
    mov edx,1024
    mov ecx,1024
    mov r8d,17920
    mov r9d,r10d
    call kfd_enqueue
.qcb_tk_next:
    inc r12d
    jmp .qcb_tk
.qcb_tk_done:

    ; e. attention for t = 0..batch_n-1 (parallel across slots): k_qsa_attn_pf[_kv8] (k_gqa_gate_fast with F32
    ;    K/V) -> ACT_ATTN_OUT when (pos + 1) <= QSA_SHORT_CELLS, else k_qsa_attn[_kv8] partials.
    xor r12d,r12d
.qcb_at:
    cmp r12d,[rsp+0]
    jae .qcb_at_done
    mov r14,[cb_batch_ctx + r12*8]
    add r14,[rsp+8]
    ALLOC_KA r9
    mov eax,[cb_batch_pos + r12*4]
    inc eax
    cmp eax,QSA_SHORT_CELLS
    ja .qcb_at_split
    mov eax,r12d
    shl rax,14                  ; t * 16384
%ifndef QSA_KV_F16
    cmp dword [g_kv8],0
    je .qcb_sd_f32
%endif
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+KA_APF_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_APF_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_APF_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_APF_V_CACHE],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_APF_GATE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_APF_SEL],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+KA_APF_POS0],eax
    mov dword [r9+KA_APF_NROWS],1
    mov dword [r9+KA_APF_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_APF_SCALE+4],0
    mov r10d,1
    test r12d,r12d
    jz .qcb_sd_b
    xor r10d,r10d
.qcb_sd_b:
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_ATTN_PF
    cmp dword [g_kv8],0
    je .qcb_sd_slot
    mov eax,KSLOT_QSA_ATTN_PF_KV8
.qcb_sd_slot:
    add rdi,rax
    mov rsi,r9
    mov edx,(2*256)
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
%ifndef QSA_KV_F16
    jmp .qcb_at_next
.qcb_sd_f32:
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+0x08],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x10],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+0x20],rdx
    mov eax,[cb_batch_pos + r12*4]
    inc eax                     ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    mov r10d,1
    test r12d,r12d
    jz .qcb_sd_b_f32
    xor r10d,r10d
.qcb_sd_b_f32:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_GATE_FAST
    mov rsi,r9
    mov edx,(16*32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
%endif
    jmp .qcb_at_next
.qcb_at_split:
    mov eax,r12d
    shl rax,14                  ; t * 16384
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_AT_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_AT_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_AT_V_CACHE],rdx
    mov eax,r12d
    shl rax,12
    lea rdx,[rbx+ACT_QSA_SEL+rax]
    mov [r9+KA_AT_SEL],rdx
    mov eax,r12d
    imul rax,rax,(16*QSA_NCH*1024)
    lea rdx,[rbx+ACT_QSA_PART_O+rax]
    mov [r9+KA_AT_PART_O],rdx
    mov eax,r12d
    shl rax,13                  ; t * 8192
    lea rdx,[rbx+ACT_QSA_PART_ML+rax]
    mov [r9+KA_AT_PART_ML],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+KA_AT_POS0],eax
    mov dword [r9+KA_AT_NROWS],1
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0
    mov r10d,1
    test r12d,r12d
    jz .qcb_at_b
    xor r10d,r10d
.qcb_at_b:
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_ATTN
    cmp dword [g_kv8],0
    je .qcb_at_slot
    mov eax,KSLOT_QSA_ATTN_KV8
.qcb_at_slot:
    add rdi,rax
    mov rsi,r9
    mov edx,(2*QSA_NCH*256)
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.qcb_at_next:
    inc r12d
    jmp .qcb_at
.qcb_at_done:

    ; f. k_qsa_combine for the split-K slots (parallel across slots)
    mov dword [rsp+16],1        ; first split-K slot = 1
    xor r12d,r12d
.qcb_cb:
    cmp r12d,[rsp+0]
    jae .qcb_cb_done
    mov eax,[cb_batch_pos + r12*4]
    inc eax
    cmp eax,QSA_SHORT_CELLS
    jbe .qcb_cb_next            ; stage e wrote this slot's ACT_ATTN_OUT
    ALLOC_KA r9
    mov eax,r12d
    shl rax,14
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+KA_CB_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_CB_GATE],rdx
    mov eax,r12d
    imul rax,rax,(16*QSA_NCH*1024)
    lea rdx,[rbx+ACT_QSA_PART_O+rax]
    mov [r9+KA_CB_PART_O],rdx
    mov eax,r12d
    shl rax,13
    lea rdx,[rbx+ACT_QSA_PART_ML+rax]
    mov [r9+KA_CB_PART_ML],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+KA_CB_POS0],eax
    mov dword [r9+KA_CB_NROWS],1
    mov r10d,[rsp+16]
    mov dword [rsp+16],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_COMBINE
    mov rsi,r9
    mov edx,(16*32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.qcb_cb_next:
    inc r12d
    jmp .qcb_cb
.qcb_cb_done:

    add rsp,24
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

; qsa_attn_layer_cb2() - Multi-slot QSA attention for 2 slots x 4 consecutive rows (B=8).
; Needs rbx = g_state, r15 = Q4Layer*, df_cb2_pos[0..1], df_cb2_ctx[0..1].
qsa_attn_layer_cb2:
    push rbp
    push r12
    push r13
    push r14
    sub rsp,24                  ; [rsp+0]=layer_off, [rsp+8]=first_flag, [rsp+12]=any_sparse, [rsp+16..23]=n_short[0..1]

    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,[g_ctx_layer_stride]
    imul rax,rcx
    mov [rsp+0],rax

    ; a. One batched B=8 indexer GEMV (parallel with Q, K, V) -> ACT_QSA_IQK[0..7]
    lea rdi,[rbx+ACT_QSA_IQK]
    mov rsi,[r15+Q4Layer.idx_qk]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,QSA_IDX_ROWS
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,ACT_QSA_IQK_STRIDE
    mov r10d,(Q4_N_EMBD * 4)
    call df_gemv_bf16_b8

    ; b. k_qsa_qk_rope for g = 0 (rows 0..3) and g = 1 (rows 4..7) in parallel
    xor r12d,r12d
.q2_qr:
    cmp r12d,2
    jae .q2_qr_done
    mov r14,[df_cb2_ctx + r12*8]
    add r14,[rsp+0]
    ALLOC_KA r9
    mov eax,r12d
    shl rax,16                  ; g * 4 * 16384
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_QR_Q_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_QR_GATE_OUT],rdx
    shl rax,1                   ; g * 4 * 32768
    lea rdx,[rbx+ACT_ATTN_QFULL+rax]
    mov [r9+KA_QR_QFULL],rdx
    mov eax,r12d
    shl rax,13                  ; g * 4 * 2048
    lea rdx,[rbx+ACT_ATTN_K+rax]
    mov [r9+KA_QR_K_IN],rdx
    lea rdx,[rbx+ACT_ATTN_V+rax]
    mov [r9+KA_QR_V_IN],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_QR_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_QR_V_CACHE],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+KA_QR_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+KA_QR_K_NORM],rdx
    mov eax,[df_cb2_pos + r12*4]
    mov [r9+KA_QR_POS0],eax
    mov dword [r9+KA_QR_NROWS],4
    mov r10d,1
    test r12d,r12d
    jz .q2_qr_b
    xor r10d,r10d
.q2_qr_b:
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_QK_ROPE
    cmp dword [g_kv8],0
    je .q2_qr_slot
    mov eax,KSLOT_QSA_QK_ROPE_KV8
.q2_qr_slot:
    add rdi,rax
    mov rsi,r9
    mov edx,(4 * 18 * 32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .q2_qr
.q2_qr_done:

    ; c. k_qsa_iprep for g = 0 and g = 1 (parallel with stage b)
    xor r12d,r12d
.q2_ip:
    cmp r12d,2
    jae .q2_ip_done
    mov r14,[df_cb2_ctx + r12*8]
    add r14,[rsp+0]
    ALLOC_KA r9
    mov eax,r12d
    imul eax,eax,(4 * ACT_QSA_IQK_STRIDE)
    lea rdx,[rbx+ACT_QSA_IQK+rax]
    mov [r9+KA_IP_IQK],rdx
    mov eax,r12d
    shl rax,13                  ; g * 4 * 2048
    lea rdx,[rbx+ACT_QSA_IQ+rax]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,[g_ctx_ik_off]
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov eax,[df_cb2_pos + r12*4]
    mov [r9+KA_IP_POS0],eax
    mov dword [r9+KA_IP_NROWS],4
    ENQ KSLOT_QSA_IPREP, 256, 256, 4096, 0
    inc r12d
    jmp .q2_ip
.q2_ip_done:

    ; d1. k_qsa_score for any sparse slot ((pos + 4) >> 2 > QSA_DENSE_NV)
    mov dword [rsp+8],1         ; first_flag = 1
    mov dword [rsp+12],0        ; any_sparse = 0
    xor r12d,r12d
.q2_sc:
    cmp r12d,2
    jae .q2_sc_done
    mov r13d,[df_cb2_pos + r12*4]
    lea ebp,[r13d+4]
    shr ebp,2                   ; nv_max
    cmp ebp,QSA_DENSE_NV
    jbe .q2_sc_next
    mov dword [rsp+12],1
    mov r14,[df_cb2_ctx + r12*8]
    mov rcx,r14
    add r14,[rsp+0]
    ALLOC_KA r9
    mov eax,r12d
    shl rax,13
    lea rdx,[rbx+ACT_QSA_IQ+rax]
    mov [r9+KA_SC_IQ],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_SC_IP],rdx
    mov rdx,[g_ctx_scores_off]
    add rdx,rcx
    mov [r9+KA_SC_SCORES],rdx
    mov [r9+KA_SC_POS0],r13d
    mov dword [r9+KA_SC_NROWS],4
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],ebp
    lea edx,[rbp+127]
    and edx,~127
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_SCORE
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.q2_sc_next:
    inc r12d
    jmp .q2_sc
.q2_sc_done:

    ; d2. k_qsa_topk for any sparse slot
    cmp dword [rsp+12],0
    je .q2_tk_done
    mov dword [rsp+8],1
    xor r12d,r12d
.q2_tk:
    cmp r12d,2
    jae .q2_tk_done
    mov r13d,[df_cb2_pos + r12*4]
    lea ebp,[r13d+4]
    shr ebp,2
    cmp ebp,QSA_DENSE_NV
    jbe .q2_tk_next
    mov rcx,[df_cb2_ctx + r12*8]
    ALLOC_KA r9
    mov rdx,[g_ctx_scores_off]
    add rdx,rcx
    mov [r9+KA_TK_SCORES],rdx
    mov eax,r12d
    shl rax,14                  ; g * 4 * 4096
    lea rdx,[rbx+ACT_QSA_SEL+rax]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r13d
    mov dword [r9+KA_TK_NROWS],4
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
    lea eax,[rbp+64]
    and eax,~63
    mov ecx,64
    cmp eax,ecx
    cmovb eax,ecx
    mov [r9+KA_TK_NCOLS],eax
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_TOPK
    mov rsi,r9
    mov edx,(4 * 1024)
    mov ecx,1024
    mov r8d,17920
    mov r9d,r10d
    call kfd_enqueue
.q2_tk_next:
    inc r12d
    jmp .q2_tk
.q2_tk_done:

    ; e. Attention per slot with per-row QSA_SHORT_CELLS split (qwen4_ctx.inc section 4)
    mov dword [rsp+8],1         ; first_flag for stage e
    xor r12d,r12d
.q2_at:
    cmp r12d,2
    jae .q2_at_done
    mov r13d,[df_cb2_pos + r12*4]
    mov eax,QSA_SHORT_CELLS
    sub eax,r13d
    ja .q2_has_short
    xor eax,eax
    jmp .q2_ns_ok
.q2_has_short:
    cmp eax,4
    jbe .q2_ns_ok
    mov eax,4
.q2_ns_ok:
    mov [rsp+16+r12*4],eax      ; n_short[g] in 0..4
    mov ebp,eax                 ; ebp = n_short[g]
    mov r14,[df_cb2_ctx + r12*8]
    add r14,[rsp+0]

    test ebp,ebp
    jz .q2_at_split
    ; Short rows: g*4 .. g*4 + n_short - 1
    ALLOC_KA r9
    mov eax,r12d
    shl rax,16                  ; g * 4 * 16384
%ifndef QSA_KV_F16
    cmp dword [g_kv8],0
    jne .q2_sd_cache
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+0x08],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x10],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    imul edx,ebp,(16 * 32)
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_GATE_FAST
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    jmp .q2_at_split
.q2_sd_cache:
%endif
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+KA_APF_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+KA_APF_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_APF_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_APF_V_CACHE],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+KA_APF_GATE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_APF_SEL],rdx
    mov [r9+KA_APF_POS0],r13d
    mov [r9+KA_APF_NROWS],ebp
    mov dword [r9+KA_APF_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_APF_SCALE+4],0
    mov edx,ebp
    shl edx,9                   ; n_short * 2 * 256
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_ATTN_PF
    cmp dword [g_kv8],0
    je .q2_dense_slot
    mov eax,KSLOT_QSA_ATTN_PF_KV8
.q2_dense_slot:
    add rdi,rax
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue

.q2_at_split:
    mov eax,4
    sub eax,ebp                 ; n_split = 4 - n_short[g]
    jz .q2_at_next
    ALLOC_KA r9
    mov ecx,r12d
    shl ecx,2
    add ecx,ebp                 ; first split row = g*4 + n_short
    shl rcx,14                  ; * 16384
    lea rdx,[rbx+ACT_ATTN_Q+rcx]
    mov [r9+KA_AT_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_AT_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_AT_V_CACHE],rdx
    mov ecx,r12d
    shl ecx,2
    add ecx,ebp                 ; first split row = g*4 + n_short
    shl rcx,12                  ; * 4096
    lea rdx,[rbx+ACT_QSA_SEL+rcx]
    mov [r9+KA_AT_SEL],rdx
    mov ecx,r12d
    imul rcx,rcx,(4 * 16 * QSA_NCH * 1024)
    lea rdx,[rbx+ACT_QSA_PART_O+rcx]
    mov [r9+KA_AT_PART_O],rdx
    mov ecx,r12d
    shl rcx,15                  ; g * 4 * 8192
    lea rdx,[rbx+ACT_QSA_PART_ML+rcx]
    mov [r9+KA_AT_PART_ML],rdx
    lea ecx,[r13d+ebp]
    mov [r9+KA_AT_POS0],ecx
    mov [r9+KA_AT_NROWS],eax
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0
    imul edx,eax,(2 * QSA_NCH * 256)
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    mov eax,KSLOT_QSA_ATTN
    cmp dword [g_kv8],0
    je .q2_split_slot
    mov eax,KSLOT_QSA_ATTN_KV8
.q2_split_slot:
    add rdi,rax
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.q2_at_next:
    inc r12d
    jmp .q2_at
.q2_at_done:

    ; f. k_qsa_combine for slots with split-K rows
    mov dword [rsp+8],1
    xor r12d,r12d
.q2_cb:
    cmp r12d,2
    jae .q2_cb_done
    mov ebp,[rsp+16+r12*4]      ; n_short[g]
    mov eax,4
    sub eax,ebp                 ; n_split
    jz .q2_cb_next
    mov r13d,[df_cb2_pos + r12*4]
    ALLOC_KA r9
    mov ecx,r12d
    shl ecx,2
    add ecx,ebp
    shl rcx,14
    lea rdx,[rbx+ACT_ATTN_OUT+rcx]
    mov [r9+KA_CB_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rcx]
    mov [r9+KA_CB_GATE],rdx
    mov ecx,r12d
    imul rcx,rcx,(4 * 16 * QSA_NCH * 1024)
    lea rdx,[rbx+ACT_QSA_PART_O+rcx]
    mov [r9+KA_CB_PART_O],rdx
    mov ecx,r12d
    shl rcx,15
    lea rdx,[rbx+ACT_QSA_PART_ML+rcx]
    mov [r9+KA_CB_PART_ML],rdx
    lea ecx,[r13d+ebp]
    mov [r9+KA_CB_POS0],ecx
    mov [r9+KA_CB_NROWS],eax
    imul edx,eax,(16 * 32)
    mov r10d,[rsp+8]
    mov dword [rsp+8],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_COMBINE
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
.q2_cb_next:
    inc r12d
    jmp .q2_cb
.q2_cb_done:

    add rsp,24
    pop r14
    pop r13
    pop r12
    pop rbp
    ret
%endif

; ============================================================================
; qwen4_forward_cb() - Parallel Multi-Slot Decode for cb_batch_n (1..8) slots
; Uses B=4 fast kernels for 1..4 slots and true single-read B=8 fast kernels
; for 5..8 slots + k_delta128_cb (1..8) + sorted k_moe_dedup_b6 (up to 64 pairs)
; -> 100% bit-exact batch invariance vs solo N=1 MTP!
; Reads cb_batch_n, cb_batch_{toks,pos,hist,state,ctx,kv_v};
; Writes next token IDs to [g_arena + KSLOT_HOST_ARGMAX + t*4].
; ============================================================================
qwen4_forward_cb:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov rbx,[g_state]
    mov r13d,[cb_batch_n]       ; B = 1..8 active slots
    mov eax,4
    cmp r13d,4
    jbe .cb_set_pad
    mov eax,8
.cb_set_pad:
    mov [cb_pad_b],eax          ; 4 for 1..4 slots, 8 for 5..8 slots

    ; Reset per-batch kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side embeddings & PLE lookups for active rows 0..B-1; zero dummy rows B..cb_pad_b-1
    xor r12d,r12d
.cb_emb:
    cmp r12d,r13d
    jae .cb_emb_pad
    mov edi,[cb_batch_toks + r12*4]
    mov rsi,r12
    shl rsi,13                  ; t * 8192
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    mov rdi,[cb_batch_hist + r12*8]
    mov esi,[cb_batch_pos + r12*4]
    mov rdx,r12
    shl rdx,13
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup
    inc r12d
    jmp .cb_emb
.cb_emb_pad:
    cmp r12d,[cb_pad_b]
    jae .cb_emb_done
    mov rdi,r12
    shl rdi,13
    add rdi,[g_arena]
    add rdi,KSLOT_HOST_EMB
    xor eax,eax
    mov ecx,(8192 / 8)
    rep stosq
    inc r12d
    jmp .cb_emb_pad
.cb_emb_done:

    ; 2. Broadcast emb -> ACT_RES_HC[0..cb_pad_b-1]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_INIT_HC
    mov rsi,r9
    mov edx,[cb_pad_b]
    shl edx,11                  ; cb_pad_b * Q4_N_EMBD (2048)
    mov ecx,256
    xor r8d,r8d
    mov r9d,2
    call kfd_enqueue

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.cb_layer_lp:
    ; --- Layer 1 PLE / Engram (single-read batched BF16 GEMV across all B slots!) ---
    cmp r14d,1
    jne .cb_skip_ple

    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call run_gemv_bf16_cb

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call run_gemv_bf16_cb

    xor r12d,r12d
.cb_ple_n1:
    cmp r12d,r13d
    jae .cb_ple_n1_done
    mov rbp,r12
    shl rbp,15                  ; t * 32768
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN+rbp]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY+rbp]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    mov r10d,1
    test r12d,r12d
    jz .cb_ple_n1_b
    xor r10d,r10d
.cb_ple_n1_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_NORM
    mov rsi,r9
    mov edx,(4*256)
    mov ecx,256
    mov r8d,1024
    mov r9d,r10d
    call kfd_enqueue

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE+rbp]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC+rbp]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    inc r12d
    jmp .cb_ple_n1
.cb_ple_n1_done:

    xor r12d,r12d
.cb_ple_gt:
    cmp r12d,r13d
    jae .cb_ple_gt_done
    mov rbp,r12
    shl rbp,15
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED+rbp]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN+rbp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE+rbp]
    mov [r9+0x10],rdx
    mov rax,r12
    shl rax,13
    lea rdx,[rbx+ACT_PLE_VAL+rax]
    mov [r9+0x18],rdx
    mov r10d,1
    test r12d,r12d
    jz .cb_ple_gt_b
    xor r10d,r10d
.cb_ple_gt_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_PLE_GATE
    mov rsi,r9
    mov edx,(4*256)
    mov ecx,256
    mov r8d,1024
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_ple_gt
.cb_ple_gt_done:

    xor r12d,r12d
.cb_ple_n2:
    cmp r12d,r13d
    jae .cb_ple_n2_done
    mov rbp,r12
    shl rbp,15
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED+rbp]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED+rbp]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    mov r10d,1
    test r12d,r12d
    jz .cb_ple_n2_b
    xor r10d,r10d
.cb_ple_n2_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_NORM
    mov rsi,r9
    mov edx,(4*256)
    mov ecx,256
    mov r8d,1024
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_ple_n2
.cb_ple_n2_done:

    ; PLE dilated conv1d IN-PLACE on each active slot's ST_PLE_CONV (parallel across slots!)
    xor r12d,r12d
.cb_ple_cv:
    cmp r12d,r13d
    jae .cb_ple_cv_done
    mov rbp,r12
    shl rbp,15
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC+rbp]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED+rbp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED+rbp]
    mov [r9+0x10],rdx
    mov rdx,[cb_batch_state + r12*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    mov r10d,1
    test r12d,r12d
    jz .cb_ple_cv_b
    xor r10d,r10d
.cb_ple_cv_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_PLE_CONV_ADD
    mov rsi,r9
    mov edx,Q4_HC_DIM
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_ple_cv
.cb_ple_cv_done:

.cb_skip_ple:
    ; --- Pre-Attention Batched HC Mix (B=4 or B=8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .cb_pre_attn_fused
    call run_hc_mix_cb
    jmp .cb_pre_attn_done
.cb_pre_attn_fused:
    call run_hc_mix_cb_after_norm
.cb_pre_attn_done:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .cb_full_attn

    ; === Gated DeltaNet (Parallel Multi-Slot CB) ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_cb

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_cb

    ; Per-slot Conv1d (k=4) + SiLU IN-PLACE (all B slots in parallel!)
    mov eax,[r15+Q4Layer.state_idx]
    imul rbp,rax,0x18000        ; layer conv offset
    xor r12d,r12d
.cb_conv_lp:
    cmp r12d,r13d
    jae .cb_conv_done
    ALLOC_KA r9
    mov rax,r12
    shl rax,15                  ; t * 32768
    lea rdx,[rbx+ACT_QKV_CONV+rax]
    mov [r9+0x00],rdx
    imul rax,r12,49152
    lea rdx,[rbx+ACT_QKVZ+rax]
    mov [r9+0x08],rdx
    mov rdx,[cb_batch_state + r12*8]
    add rdx,ST_GDN_CONV
    add rdx,rbp
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov r10d,1
    test r12d,r12d
    jz .cb_conv_b
    xor r10d,r10d
.cb_conv_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_CONV4_SILU
    mov rsi,r9
    mov edx,Q4_SSM_CONV_DIM
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_conv_lp
.cb_conv_done:

    ; ONE parallel multi-slot k_delta128_cb + k_gdn_norm_gate_q8 (bit-exact w/ b4_fast!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    xor ecx,ecx
.cb_sptr:
    cmp ecx,[cb_pad_b]
    jae .cb_sptr_done
    mov edx,ecx
    cmp edx,r13d
    jb .cb_sptr_ok
    xor edx,edx
.cb_sptr_ok:
    mov r8,[cb_batch_state + rdx*8]
    add r8,rax
    mov [r9 + 0x40 + rcx*8],r8
    inc ecx
    jmp .cb_sptr
.cb_sptr_done:
    push r9
    mov rdi,[g_code_vram]
    add rdi,KSLOT_DELTA128_CB
    mov rsi,r9
    mov edx,r13d
    shl edx,13                  ; B * 256 * 32
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
    pop r9
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GDN_NORM_GATE_Q8
    mov rsi,r9
    mov edx,r13d
    shl edx,10                  ; B * 32 * 32
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; ONE batched ssm_out (Q4_0 B=4 or B=8)
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_cb
    jmp .cb_after_mixer

.cb_full_attn:
    ; === Full Attention (Parallel Multi-Slot CB) ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_cb

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_cb

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_cb

%ifdef QSA_CTX
    mov edi,r13d
    call qsa_attn_layer_cb
%else
    ; Dense KV: k_qk_norm_rope (B=1 per slot, all B slots in parallel!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22                  ; 4 MiB per attention layer
    mov rbp,rax
    xor r12d,r12d
.cb_qkr_lp:
    cmp r12d,r13d
    jae .cb_qkr_done
    ALLOC_KA r9
    mov rax,r12
    shl rax,14                  ; t * 16384
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+0x08],rdx
    shl rax,1                   ; t * 32768
    lea rdx,[rbx+ACT_ATTN_QFULL+rax]
    mov [r9+0x10],rdx
    mov rax,r12
    shl rax,11                  ; t * 2048
    lea rdx,[rbx+ACT_ATTN_K+rax]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V+rax]
    mov [r9+0x20],rdx
    mov rdx,[cb_batch_ctx + r12*8]
    add rdx,rbp
    mov [r9+0x28],rdx
    mov rdx,[cb_batch_kv_v + r12*8]
    add rdx,rbp
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov eax,[cb_batch_pos + r12*4]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    mov r10d,1
    test r12d,r12d
    jz .cb_qkr_b
    xor r10d,r10d
.cb_qkr_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QK_NORM_ROPE
    mov rsi,r9
    mov edx,(18*256)
    mov ecx,256
    mov r8d,1024
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_qkr_lp
.cb_qkr_done:

    ; Dense KV: k_gqa_gate_fast (B=1 per slot, all B slots in parallel!)
    xor r12d,r12d
.cb_gqa_lp:
    cmp r12d,r13d
    jae .cb_gqa_done
    ALLOC_KA r9
    mov rax,r12
    shl rax,14
    lea rdx,[rbx+ACT_ATTN_OUT+rax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q+rax]
    mov [r9+0x08],rdx
    mov rdx,[cb_batch_ctx + r12*8]
    add rdx,rbp
    mov [r9+0x10],rdx
    mov rdx,[cb_batch_kv_v + r12*8]
    add rdx,rbp
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE+rax]
    mov [r9+0x20],rdx
    mov eax,[cb_batch_pos + r12*4]
    inc eax                     ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    mov r10d,1
    test r12d,r12d
    jz .cb_gqa_b
    xor r10d,r10d
.cb_gqa_b:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_GATE_FAST
    mov rsi,r9
    mov edx,(16*32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    call kfd_enqueue
    inc r12d
    jmp .cb_gqa_lp
.cb_gqa_done:
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,r13d
    shl edx,12                  ; B * 4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_cb

.cb_after_mixer:
    ; --- Post-Attention Fused HC Combine + Pre-FFN HC Norm + Q8_1 ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_COMB_NORM
    mov rsi,r9
    mov edx,[cb_pad_b]
    shl edx,10                  ; cb_pad_b * 4 * 256
    mov ecx,256
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

    ; --- Pre-FFN Batched HC Mix ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_cb_after_norm

    ; --- Batched Shared Expert Gate/Up + Router BF16 + Shexp Gate Inp IN PARALLEL! ---
    cmp dword [cb_pad_b],8
    je .cb_ffn_b8

    ; B=4 path: gate + up + router BF16 + shexp gate inp in parallel
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_cb

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_cb

    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_cb

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_cb

    ; Fused Router + Sorted Dedup (1 dispatch!) + Shexp SwiGLU->Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov [r9+0x30],r13d          ; n_tok (1..4)
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov eax,r13d
    shl eax,9                   ; B * 512
    mov [r9+0x18],eax
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_SWIGLU
    mov rsi,r9
    mov edx,eax
    mov ecx,256
    xor r8d,r8d
    xor r9d,r9d
    call kfd_enqueue

    ; Deduplicated Fused MoE Gate+Up+SwiGLU (B=4) + Shexp Down IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,r13d
    shl edx,17                  ; B * 8 * 512 * 32
    mov r9d,1
    call run_moe_gu_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_cb

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8 (B * 8 * 512)
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,r13d
    shl edx,12                  ; B * 4096
    mov r9d,1
    call run_quant_q8_1
    jmp .cb_ffn_moe_dn

.cb_ffn_b8:
    cmp dword [g_wmma_i8],0
    jne .cb_ffn_b8_i8
    ; B=8 fast path: Fused Shexp GU+SwiGLU + 4-wave BF16 Router + Shexp Gate Inp IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    ENQ KSLOT_SHEXP_GU_Q4_0_B8, (512*64), 64, 64, 1

    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b8

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b8

    ; Fused Router + Sorted Dedup (1 dispatch!) + Quantize ACT_SHEXP_G -> Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov [r9+0x30],r13d          ; n_tok (5..8)
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    lea rdi,[rbx+ACT_SHEXP_G_Q8]
    lea rsi,[rbx+ACT_SHEXP_G]
    mov edx,r13d
    shl edx,9                   ; B * 512
    xor r9d,r9d
    call run_quant_q8_1
    jmp .cb_ffn_b8_shexp_done

.cb_ffn_b8_i8:
    ; WMMA-I8 B=8 path: route shared-expert gate/up through run_gemv_q4_0_b8 (INT8 WMMA)
    ; so B=8 matches the B=4 WMMA-I8 path bit-for-bit, then fused SwiGLU->Q8_1 with router dedup.
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b8

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b8

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov [r9+0x30],r13d          ; n_tok (5..8)
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov eax,r13d
    shl eax,9                   ; B * 512
    mov [r9+0x18],eax
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_SWIGLU
    mov rsi,r9
    mov edx,eax
    mov ecx,256
    xor r8d,r8d
    xor r9d,r9d
    call kfd_enqueue

.cb_ffn_b8_shexp_done:

    ; True Single-Read MoE GU+SwiGLU + Inline Q8_1 Quant (kills 40 k_quant_q8_1 dispatches!) + Shexp Down K512 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,r13d
    shl edx,15                  ; B * 8 * 16 * 256
    mov r9d,1
    call run_moe_gu_b8_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b8

.cb_ffn_moe_dn:
    ; Deduplicated MoE Down-Reduce (sorted uniq_ids => bit-exact order!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov eax,[cb_pad_b]
    mov [r9+0x3C],eax
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_cb_by_type

    ; --- Post-FFN: L0 k_hc_combine; L1..39 fused k_hc_comb_norm ---
    test r14d,r14d
    jnz .cb_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_COMBINE
    mov rsi,r9
    mov edx,[cb_pad_b]
    shl edx,13                  ; cb_pad_b * Q4_HC_DIM (8192)
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
    jmp .cb_layer_next

.cb_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .cb_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.cb_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_COMB_NORM
    mov rsi,r9
    mov edx,[cb_pad_b]
    shl edx,10                  ; cb_pad_b * 4 * 256
    mov ecx,256
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

.cb_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .cb_layer_lp

    ; 4. Final Output Batched HC Mix
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_cb_after_norm

    ; 5. Sampling path (any slot temp > 0): exact full 248K Q4_0 logits -> exact Top-512 radix collector!
%if SAMP_TOPK
    cmp dword [g_samp_active],0
    je .cb_lm_greedy
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_cb
    mov edi,r13d
    call run_samp_topk
    jmp .cb_lm_done
.cb_lm_greedy:
%endif
    ; 2-bit Lloyd-Max head_screen + exact Q4_0 top-32 chunk verify (falls back to full R=128 Q4_0)
    cmp qword [g_lm_w2bit],0
    je .cb_lm_q4_fallback
    mov edi,r13d                ; n_active tokens (1..8)
    call run_lmhead_2bit
    jmp .cb_lm_done
.cb_lm_q4_fallback:
    ; Chunked R=128 248K Q4_0 LM Head (B=4 or B=8) + Stage-2 Argmax -> KSLOT_HOST_ARGMAX[0..cb_pad_b-1]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    cmp dword [cb_pad_b],8
    je .cb_lm_b8
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1
    jmp .cb_lm_argm
.cb_lm_b8:
    ENQ KSLOT_LMHEAD_B8_R128, (1940*64), 64, 8192, 1
.cb_lm_argm:
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_ARGMAX_PARTIALS
    mov rsi,r9
    mov edx,[cb_pad_b]
    shl edx,8                   ; cb_pad_b * 256
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call kfd_enqueue
.cb_lm_done:

    ; Save post-L39 ACT_RES_HC[t] -> slot.h_mtp_va and zero blk.40 K/V/IK/IP at pos (bar=0, overlaps argmax!)
    ; Keeps MTP valid when concurrency drops back from N>=3 to N<=2!
    xor r12d,r12d
.cb_save_mtp_lp:
    cmp r12d,r13d
    jae .cb_save_mtp_done
    mov ecx,[cb_batch_slots + r12*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    ALLOC_KA r9
    mov rdx,[rbp+CBSlot.h_mtp_va]
    mov [r9+0x00],rdx
    mov rax,r12
    shl rax,15
    lea rdx,[rbx+ACT_RES_HC+rax]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    mov rdi,[g_code_vram]
    add rdi,KSLOT_COPY_F32
    mov rsi,r9
    mov edx,(Q4_HC_DIM / 4)
    mov ecx,256
    xor r8d,r8d
    xor r9d,r9d
    call kfd_enqueue
    ; Zero blk.40 (layer 10) K/V/IK/IP at pos - 1 (guarded pos > 0) so returning to MTP=3 never reads stale KV/NaN
    mov eax,[cb_batch_pos + r12*4]
    test eax,eax
    jz .cb_save_mtp_next
    dec eax
    mov r14d,eax                ; r14d = pos - 1
%ifdef QSA_CTX
    mov r15,[cb_batch_ctx + r12*8]
    mov rax,[g_ctx_layer_stride]
    imul rax,rax,10
    add r15,rax
    cmp dword [g_kv8],0
    jne .cb_zero_kv8
    mov rax,r14
%ifdef QSA_KV_F16
    shl rax,10                  ; (pos - 1) * 1024 (F16 K/V row = 256 u32s)
    ALLOC_KA r9
    mov rdx,CTX_K_OFF
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],256
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
    mov rax,r14
    shl rax,10                  ; reload (pos - 1) * 1024 (ENQ clobbers rax!)
    ALLOC_KA r9
    mov rdx,[g_ctx_v_off]
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],256
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
%else
    shl rax,11                  ; (pos - 1) * 2048 (F32 K/V row = 512 u32s)
    ALLOC_KA r9
    mov rdx,CTX_K_OFF
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],512
    ENQ KSLOT_ZERO_F32, 512, 256, 0, 0
    mov rax,r14
    shl rax,11                  ; reload (pos - 1) * 2048 (ENQ clobbers rax!)
    ALLOC_KA r9
    mov rdx,[g_ctx_v_off]
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],512
    ENQ KSLOT_ZERO_F32, 512, 256, 0, 0
%endif
    jmp .cb_zero_ik
.cb_zero_kv8:
    ; Zero KV8 q_K_u8 (512 B = 128 u32s), sb_K_f16 (32 B = 8 u32s), q_V_u8, sb_V_f16 at (pos - 1)
    mov rax,r14
    shl rax,9                   ; (pos - 1) * 512
    ALLOC_KA r9
    lea rdx,[r15+rax]
    mov [r9+0x00],rdx
    mov dword [r9+0x08],128
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
    mov rax,r14
    shl rax,5                   ; (pos - 1) * 32
    ALLOC_KA r9
    mov rdx,CTX_KV8_SB_OFF
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],8
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
    mov rax,r14
    shl rax,9
    ALLOC_KA r9
    mov rdx,CTX_KV8_V_OFF
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],128
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
    mov rax,r14
    shl rax,5
    ALLOC_KA r9
    mov rdx,(CTX_KV8_V_OFF + CTX_KV8_SB_OFF)
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],8
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
.cb_zero_ik:
    mov rax,r14
    shl rax,8                   ; (pos - 1) * 256 (IK row = 64 floats)
    ALLOC_KA r9
    mov rdx,[g_ctx_ik_off]
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],64
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
    mov eax,r14d
    and eax,3
    cmp eax,3
    jne .cb_save_mtp_next
    mov eax,r14d
    shr eax,2
    shl rax,8                   ; ((pos - 1) >> 2) * 256 (IP row = 64 floats)
    ALLOC_KA r9
    mov rdx,[g_ctx_ip_off]
    add rdx,r15
    add rdx,rax
    mov [r9+0x00],rdx
    mov dword [r9+0x08],64
    ENQ KSLOT_ZERO_F32, 256, 256, 0, 0
%else
    ; Non-QSA dense KV: zero blk.40 (layer 10) K and V rows at (pos - 1)
    mov r15,[cb_batch_ctx + r12*8]
    mov rax,(10 * 0x00400000)   ; layer 10 * 4 MiB (2048 * 2048 B)
    add r15,rax
    mov rax,r14
    shl rax,11                  ; (pos - 1) * 2048
    ALLOC_KA r9
    lea rdx,[r15+rax]           ; K row
    mov [r9+0x00],rdx
    mov dword [r9+0x08],512
    ENQ KSLOT_ZERO_F32, 512, 256, 0, 0
    mov rax,r14
    shl rax,11                  ; reload (pos - 1) * 2048 (ENQ clobbers rax!)
    ALLOC_KA r9
    mov rdx,CB_KV_HALF_BYTES
    add rdx,r15
    add rdx,rax                 ; V row
    mov [r9+0x00],rdx
    mov dword [r9+0x08],512
    ENQ KSLOT_ZERO_F32, 512, 256, 0, 0
%endif
.cb_save_mtp_next:
    inc r12d
    jmp .cb_save_mtp_lp
.cb_save_mtp_done:

    call kfd_sync
    test rax,rax
    js .cb_sync_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.cb_sync_err:
    mov rdi,0xE023
    jmp fatal

; --- SERVE_CB Protocol & Utility Helpers ---

; cb_print_hex32(edi = val): prints 8 uppercase hex chars
cb_print_hex32:
    mov eax,edi
    lea rdi,[cb_hex_buf+8]
    mov byte [rdi],0
    mov ecx,8
.hx_lp:
    mov edx,eax
    and edx,15
    cmp edx,10
    jb .hx_dig
    add edx,('A' - 10)
    jmp .hx_st
.hx_dig:
    add edx,'0'
.hx_st:
    dec rdi
    mov [rdi],dl
    shr eax,4
    dec ecx
    jnz .hx_lp
    jmp kfd_print_str

; cb_emit_tok(edi = req_id, esi = tok_id) -> "T:<hex8>:<hex8>\n"
cb_emit_tok:
    lea rax,[m_tok]
    jmp cb_emit_pair

cb_emit_cached:
    lea rax,[m_cached]
cb_emit_pair:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    mov rdi,rax
    call kfd_print_str
    mov edi,r12d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call cb_print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r13
    pop r12
    ret

; cb_emit_mtp(edi = req_id, esi = steps, edx = accepts) -> "M:<hex8>:<hex8>:<hex8>\n"
cb_emit_mtp:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    lea rdi,[m_mtp_stat]
    call kfd_print_str
    mov edi,r12d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r14d
    call cb_print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r14
    pop r13
    pop r12
    ret

; cb_emit_df(edi = req_id, esi = steps, edx = accepts, ecx = drafted) -> "F:<hex8>:<hex8>:<hex8>:<hex8>\n"
cb_emit_df:
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    lea rdi,[m_df_stat]
    call kfd_print_str
    mov edi,r12d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r14d
    call cb_print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    test r15d,r15d
    jz .cb_df_k_def
    test r13d,r13d
    jz .cb_df_k_def
    mov eax,r13d
    shr eax,1
    add eax,r15d
    xor edx,edx
    div r13d
    mov ecx,eax
    imul ecx,r13d
    cmp ecx,r14d
    jae .cb_df_k_floor
    inc eax
.cb_df_k_floor:
    mov edi,eax
    cmp edi,1
    jae .cb_df_k_hi
    mov edi,1
    jmp .cb_df_k_ok
.cb_df_k_def:
    mov edi,[g_df_b_m1]
.cb_df_k_hi:
    cmp edi,7
    jbe .cb_df_k_ok
    mov edi,7
.cb_df_k_ok:
    call cb_print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    ret

cb_finish_slot:
    mov dword [rbp+CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    inc qword [cb_use_clock]
    mov rax,[cb_use_clock]
    mov [rbp+CBSlot.last_used],rax
    mov edi,[rbp+CBSlot.req_id]
; cb_emit_done(edi = req_id, esi = emitted) -> "D:<hex8>:<hex8>\n"
cb_emit_done:
    lea rax,[m_done]
    jmp cb_emit_pair

; cb_read_exact(rsi = buf, rdx = bytes) -> rax = bytes read (0 on clean EOF at byte 0, <0 on err)
cb_read_exact:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    xor r13,r13
.rd_lp:
    cmp r13,r12
    jae .rd_ok
    xor edi,edi
    lea rsi,[rbx+r13]
    mov rdx,r12
    sub rdx,r13
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .rd_lp
    test rax,rax
    js .rd_err
    jz .rd_ok
    add r13,rax
    jmp .rd_lp
.rd_ok:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret
.rd_err:
    pop r13
    pop r12
    pop rbx
    ret

; cb_zero_slot_state(rdi = state_va, rsi = df_ring_va_or_0): GPU-zeroes 64 MiB state (+ optional 20 MiB DF2 ring)
cb_zero_slot_state:
    push r12
    mov r12,rsi
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov dword [r9+0x08],(ST_SLOT_STRIDE / 4)
    ENQ KSLOT_ZERO_F32, (ST_SLOT_STRIDE / 4), 256, 0, 1
    test r12,r12
    jz .z_sync
    ALLOC_KA r9
    mov [r9+0x00],r12
    mov dword [r9+0x08],(DF_RING_SLOT_BYTES / 4)
    ENQ KSLOT_ZERO_F32, (DF_RING_SLOT_BYTES / 4), 256, 0, 0
.z_sync:
    call kfd_sync
    test rax,rax
    js .z_err
    pop r12
    ret
.z_err:
    mov rdi,0xE024
    jmp fatal

; cb_pick_free_ckpts(edi = count <= 8): selects count pool buffers not owned by any active slot.
; Writes pool indices to g_b8_slots[0..count-1] and VAs to g_b8_bases[0..count-1].
cb_pick_free_ckpts:
    xor r8d,r8d                 ; found
    xor ecx,ecx                 ; p = 0 .. Q4_MAX_SLOTS + ST_N_SLOTS + 1
.pk_p:
    cmp r8d,edi
    jae .pk_done
    cmp ecx,(Q4_MAX_SLOTS + ST_N_SLOTS + 2)
    jae .pk_done
    mov rax,[cb_pool_va + rcx*8]
    xor edx,edx
    lea rsi,[cb_slots]
.pk_s:
    cmp edx,Q4_MAX_SLOTS
    jae .pk_take
    cmp dword [rsi+CBSlot.state],SLOT_FREE
    je .pk_s_next
    cmp [rsi+CBSlot.cur_state_va],rax
    je .pk_p_next
.pk_s_next:
    add rsi,CBSlot_size
    inc edx
    jmp .pk_s
.pk_take:
    mov [g_b8_slots + r8*4],ecx
    mov [g_b8_bases + r8*8],rax
    inc r8d
.pk_p_next:
    inc ecx
    jmp .pk_p
.pk_done:
    ret

; cb_pick_home_free() -> rax = free 64 MiB VA, edx = pool_idx (prefers home buffers 9..9+N-1)
cb_pick_home_free:
    mov ecx,(ST_N_SLOTS + 2)
.ph_lp1:
    cmp ecx,(Q4_MAX_SLOTS + ST_N_SLOTS + 2)
    jae .ph_p2
    mov rax,[cb_pool_va + rcx*8]
    xor edx,edx
    lea rsi,[cb_slots]
.ph_s1:
    cmp edx,Q4_MAX_SLOTS
    jae .ph_ret
    cmp dword [rsi+CBSlot.state],SLOT_FREE
    je .ph_s1_next
    cmp [rsi+CBSlot.cur_state_va],rax
    je .ph_n1
.ph_s1_next:
    add rsi,CBSlot_size
    inc edx
    jmp .ph_s1
.ph_n1:
    inc ecx
    jmp .ph_lp1
.ph_p2:
    xor ecx,ecx
.ph_lp2:
    cmp ecx,(ST_N_SLOTS + 2)
    jae .ph_ret
    mov rax,[cb_pool_va + rcx*8]
    xor edx,edx
    lea rsi,[cb_slots]
.ph_s2:
    cmp edx,Q4_MAX_SLOTS
    jae .ph_ret
    cmp dword [rsi+CBSlot.state],SLOT_FREE
    je .ph_s2_next
    cmp [rsi+CBSlot.cur_state_va],rax
    je .ph_n2
.ph_s2_next:
    add rsi,CBSlot_size
    inc edx
    jmp .ph_s2
.ph_n2:
    inc ecx
    jmp .ph_lp2
.ph_ret:
    mov edx,ecx
    ret

; cb_copy_gpu_f32(rdi = dst_va, rsi = src_va, edx = n_dwords): GPU copy + sync
cb_copy_gpu_f32:
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_COPY_F32
    mov rsi,r9
    shr edx,2                   ; N_dwords / 4
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
    call kfd_sync
    test rax,rax
    js .c_err
    ret
.c_err:
    mov rdi,0xE025
    jmp fatal

; cb_flush_ring_owner(): if any active slot currently resides in the g_state MTP ring,
; copy its 64 MiB state back to its home_state_va and clear cb_ring_owner = -1.
; Guarantees at most ONE slot ever owns the g_state MTP checkpoint ring (zero clobbering!).
cb_flush_ring_owner:
    push rbp
    mov eax,[cb_ring_owner]
    cmp eax,0
    jl .fl_done
    cmp eax,Q4_MAX_SLOTS
    jae .fl_clr
    imul rdx,rax,CBSlot_size
    lea rbp,[cb_slots + rdx]
    cmp dword [rbp+CBSlot.state],SLOT_FREE
    je .fl_clr
    mov rsi,[rbp+CBSlot.cur_state_va]
    mov rdi,[rbp+CBSlot.home_state_va]
    cmp rsi,rdi
    je .fl_clr
    mov edx,(ST_SLOT_STRIDE / 4)
    call cb_copy_gpu_f32
    mov rax,[rbp+CBSlot.home_state_va]
    mov [rbp+CBSlot.cur_state_va],rax
.fl_clr:
    mov dword [cb_ring_owner],-1
.fl_done:
    pop rbp
    ret

; cb_bind_slot(rbp = &cb_slots[s]): binds g_gdn_cur, g_conv_cur, g_ple_cur, g_ctx/g_kv_*, g_tok_hist_ptr, DF2 ring
cb_bind_slot:
    mov rax,[rbp+CBSlot.cur_state_va]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    mov rax,[rbp+CBSlot.hist_ptr]
    mov [g_tok_hist_ptr],rax
    cmp dword [g_df_enabled],0
    je .bind_no_df
    mov rax,[rbp+CBSlot.df_k_ring_va]
    mov [g_df_k_ring_cur],rax
    add rax,DF_RING_HALF_BYTES
    mov [g_df_v_ring_cur],rax
.bind_no_df:
%ifdef QSA_CTX
    mov rax,[rbp+CBSlot.kv_or_ctx_va]
    mov [g_ctx],rax
%else
    mov rax,[rbp+CBSlot.kv_or_ctx_va]
    mov [g_kv_k_cur],rax
    mov rax,[rbp+CBSlot.kv_v_va]
    mov [g_kv_v_cur],rax
%endif
    ret

%ifdef PF_CHUNK
%define CB_PF_TICK PF_C
%else
%define CB_PF_TICK 32
%endif

cb_save_prefix:
    mov rsi,[rbp+CBSlot.cur_state_va]
    mov rdi,[rbp+CBSlot.home_state_va]
    add rdi,ST_SLOT_STRIDE
    mov edx,(ST_SLOT_STRIDE / 4)
    call cb_copy_gpu_f32
    mov eax,[rbp+CBSlot.pf_pos]
    mov [rbp+CBSlot.cached],eax
    ret

; r10d = checkpoint to save, r14d = incoming length, tok_hist = incoming ids.
; Return rbp = idle slot and eax = reusable rows. A blk.40 row consumes the next
; token's embedding, so row p-1 requires a match through token p inclusive.
cb_choose_slot:
    xor r8d,r8d                 ; longest verified checkpoint
    xor ebp,ebp
    lea rdx,[cb_slots]
    mov r9d,Q4_MAX_SLOTS
.scan:
    cmp dword [rdx+CBSlot.state],SLOT_FREE
    jne .next
    mov eax,[rdx+CBSlot.cached]
    cmp eax,r8d
    jbe .fallback
    cmp eax,r10d
    ja .fallback
    mov rsi,[rdx+CBSlot.hist_ptr]
    lea rdi,[tok_hist]
    mov ecx,eax
    cmp eax,[rdx+CBSlot.n_prompt]
    je .terminal
    cmp eax,r14d
    jae .fallback
    inc ecx                     ; include the MTP lookahead
    jmp .compare
.terminal:
    cmp eax,r14d
    jne .fallback
.compare:
    repe cmpsd
    jne .fallback
    mov r8d,eax
    jmp .choose
.fallback:
    test r8d,r8d
    jnz .next
    test rbp,rbp
    jz .choose
    cmp dword [rbp+CBSlot.cached],0
    je .next
    test eax,eax
    jz .choose
    mov rcx,[rdx+CBSlot.last_used]
    cmp rcx,[rbp+CBSlot.last_used]
    jae .next
.choose:
    mov rbp,rdx
.next:
    add rdx,CBSlot_size
    dec r9d
    jnz .scan
    mov eax,r8d
    ret

; cb_poll_stdin(edi = blocking_flag): drains available ADD/CANCEL frames from fd 0
cb_poll_stdin:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi

.poll_again:
    cmp dword [cb_eof],0
    jne .poll_done

    ; Always poll even when cb_active == Q4_MAX_SLOTS so CANCEL and EOF are never starved!
    mov dword [cb_pollfd+0],0
    mov word  [cb_pollfd+4],POLLIN
    mov word  [cb_pollfd+6],0
    lea rdi,[cb_pollfd]
    mov esi,1
    xor edx,edx
    test r12d,r12d
    jz .do_poll
    mov edx,-1
.do_poll:
    mov eax,SYS_poll
    syscall
    cmp rax,-4                  ; EINTR
    je .poll_again
    test eax,eax
    jle .poll_done
    xor r12d,r12d               ; switch to non-blocking after first frame

    ; Read 8-byte header: [cmd, req_id]
    lea rsi,[cb_frame]
    mov edx,8
    call cb_read_exact
    test rax,rax
    jz .got_eof
    cmp rax,8
    jne .proto_err

    mov eax,[cb_frame+0]        ; cmd
    mov r13d,[cb_frame+4]       ; req_id
    cmp eax,1
    je .cmd_add
    cmp eax,2
    je .cmd_cancel
    cmp eax,3
    je .cmd_add_sampled
    jmp .proto_err

.cmd_add:
    lea rsi,[cb_frame+8]
    mov edx,8
    call cb_read_exact
    cmp rax,8
    jne .proto_err
    mov dword [cb_frame+16],0           ; temp = 0.0f (greedy)
    mov dword [cb_frame+20],0x3F800000  ; top_p = 1.0f
    mov dword [cb_frame+24],0           ; top_k = 0
    mov dword [cb_frame+28],0           ; min_p = 0.0f
    mov qword [cb_frame+32],0           ; seed = 0
    jmp .cmd_add_common

.cmd_add_sampled:
    ; cmd=3 ADD_SAMPLED: remaining 32 bytes = n_prompt(u32), max_new(u32),
    ; temp(f32), top_p(f32), top_k(u32), min_p(f32), seed(u64)
    lea rsi,[cb_frame+8]
    mov edx,32
    call cb_read_exact
    cmp rax,32
    jne .proto_err

.cmd_add_common:
    mov r14d,[cb_frame+8]       ; n_prompt
    mov ebx,[cb_frame+12]       ; max_new
    test r14d,r14d
    jz .reject_add
    cmp r14d,Q4_MAX_TOTAL
    jae .reject_add
    test ebx,ebx
    jz .reject_add

    ; Overflow-safe clamp: max_new = min(max_new, Q4_MAX_TOTAL - n_prompt)
    mov eax,Q4_MAX_TOTAL
    sub eax,r14d
    cmp ebx,eax
    jbe .max_ok
    mov ebx,eax
.max_ok:
    lea rsi,[tok_hist]
    mov edx,r14d
    shl rdx,2
    push rdx
    call cb_read_exact
    pop rdx
    cmp rax,rdx
    jne .proto_err

    ; Validate token IDs < Q4_N_VOCAB (gracefully reject bad request without crashing!)
    lea rsi,[tok_hist]
    xor ecx,ecx
.chk_toks:
    cmp ecx,r14d
    jae .toks_ok
    cmp dword [rsi+rcx*4],Q4_N_VOCAB
    jae .reject_loaded
    inc ecx
    jmp .chk_toks
.toks_ok:
%ifdef CB_PREFIX_CACHE
    mov r10d,r14d
    cmp dword [g_df_enabled],0
    je .trunk_boundary
    ; Rebuild the entire DFlash2 window in the slot's ring before decoding.
    xor eax,eax
    sub r10d,2048
    cmovb r10d,eax
    jmp .round_boundary
.trunk_boundary:
%ifdef PF_CHUNK
    cmp r10d,PF_C
    jbe .choose_slot            ; one chunk: save its final hidden row for exact repeats
%endif
    dec r10d                    ; recompute the last token and its logits
%ifndef PF_CHUNK
    jmp .choose_slot
%endif
.round_boundary:
    mov eax,r10d
    xor edx,edx
    mov ecx,CB_PF_TICK
    div ecx
    sub r10d,edx
%else
    xor r10d,r10d
%endif
.choose_slot:
    call cb_choose_slot
    test rbp,rbp
    jz .reject_loaded
    mov [rbp+CBSlot.save_pos],r10d
    mov [rbp+CBSlot.pf_pos],eax
    mov dword [rbp+CBSlot.pf_started],0
    mov [rbp+CBSlot.cached],eax
    lea rsi,[tok_hist]
    mov rdi,[rbp+CBSlot.hist_ptr]
    mov ecx,r14d
    rep movsd
%ifdef CB_PREFIX_CACHE
    mov esi,eax
    mov edi,r13d
    call cb_emit_cached
%endif
    ; Pick a free 64 MiB state buffer BEFORE marking slot active (avoids colliding with live pool owners)
    cmp dword [g_df_cb_multi],0
    je .add_use_home
    call cb_pick_home_free
    mov [rbp+CBSlot.cur_state_va],rax
    cmp edx,(ST_N_SLOTS + 2)
    jb .add_ring_idx
    xor edx,edx
.add_ring_idx:
    mov [rbp+CBSlot.mtp_ring_idx],edx
    jmp .add_state_set
.add_use_home:
    mov rax,[rbp+CBSlot.home_state_va]
    mov [rbp+CBSlot.cur_state_va],rax
    mov dword [rbp+CBSlot.mtp_ring_idx],0
.add_state_set:
    mov dword [rbp+CBSlot.state],SLOT_PREFILL
    mov [rbp+CBSlot.req_id],r13d
    mov [rbp+CBSlot.n_prompt],r14d
    mov [rbp+CBSlot.max_new],ebx
    mov dword [rbp+CBSlot.pos],0
    mov dword [rbp+CBSlot.emitted],0
    mov dword [rbp+CBSlot.last_tok],0
    mov dword [rbp+CBSlot.mtp_valid],1
    mov dword [rbp+CBSlot.mtp_steps],0
    mov dword [rbp+CBSlot.mtp_accepts],0
    mov dword [rbp+CBSlot.df_steps],0
    mov dword [rbp+CBSlot.df_accepts],0
    mov dword [rbp+CBSlot.df_drafted],0
    ; Sanitize & store sampling parameters + deterministic splitmix64 RNG state
    movss xmm0,[cb_frame+16]            ; temp
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    ja .samp_temp_pos
    mov dword [rbp+CBSlot.temp],0
    jmp .samp_temp_done
.samp_temp_pos:
    movss [rbp+CBSlot.temp],xmm0
.samp_temp_done:
    movss xmm0,[cb_frame+20]            ; top_p in (0.0, 1.0]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .samp_topp_def
    movss xmm2,[samp_c_f32_one]
    ucomiss xmm0,xmm2
    ja .samp_topp_def
    jp .samp_topp_def
    movss [rbp+CBSlot.top_p],xmm0
    jmp .samp_topp_done
.samp_topp_def:
    mov dword [rbp+CBSlot.top_p],0x3F800000
.samp_topp_done:
    mov eax,[cb_frame+24]               ; top_k (0 = all of the top-512 candidates)
    mov [rbp+CBSlot.top_k],eax
    movss xmm0,[cb_frame+28]            ; min_p in [0.0, 1.0)
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jb .samp_minp_def
    jp .samp_minp_def
    movss xmm2,[samp_c_f32_one]
    ucomiss xmm0,xmm2
    jae .samp_minp_def
    movss [rbp+CBSlot.min_p],xmm0
    jmp .samp_minp_done
.samp_minp_def:
    mov dword [rbp+CBSlot.min_p],0
.samp_minp_done:
    mov rdi,[cb_frame+32]               ; seed_u64
    call samp_init_rng
    mov [rbp+CBSlot.rng_state],rax
    inc dword [cb_active]
    ; Multi-ring DFlash2 keeps each slot's KV ring isolated; only single-ring mode invalidates on N >= 2
    cmp dword [g_df_cb_multi],0
    jne .poll_again
    cmp dword [cb_active],2
    jb .poll_again
    xor ecx,ecx
    lea rdx,[cb_slots]
.inv_df_lp:
    cmp ecx,Q4_MAX_SLOTS
    jae .poll_again
    mov dword [rdx+CBSlot.df_valid],0
    add rdx,CBSlot_size
    inc ecx
    jmp .inv_df_lp

.reject_add:
    ; Drain r14 * 4 bytes from stdin so binary framing stays synchronized, then emit D:<req_id>:0
    ; n_prompt > Q4_MAX_SEQ is never valid and its ids may not exist at all (0xFFFFFFFF would block here
    ; on 16 GiB), so they are not drained: .reject_oversize
    cmp r14d,Q4_MAX_SEQ
    ja .reject_oversize
    mov rbx,r14
    shl rbx,2
.drain_lp:
    test rbx,rbx
    jz .reject_loaded
    mov rdx,rbx
    cmp rdx,4096
    jbe .drain_sz
    mov rdx,4096
.drain_sz:
    lea rsi,[cb_drain_buf]
    push rdx
    call cb_read_exact
    pop rdx
    cmp rax,rdx
    jne .proto_err
    sub rbx,rdx
    jmp .drain_lp
.reject_loaded:
    mov edi,r13d
    xor esi,esi
    call cb_emit_done
    jmp .poll_again
.reject_oversize:
    ; D:<req_id>:0 as for any rejected ADD, then the protocol error: the next frame boundary is unknown
    mov edi,r13d
    xor esi,esi
    call cb_emit_done
    jmp .proto_err

.cmd_cancel:
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_cancel:
    cmp ecx,Q4_MAX_SLOTS
    jae .poll_again
    cmp [rbp+CBSlot.req_id],r13d
    jne .next_c
    mov dword [rbp+CBSlot.cached],0
    cmp dword [rbp+CBSlot.state],SLOT_FREE
    je .next_c
    mov esi,[rbp+CBSlot.emitted]
    mov dword [rbp+CBSlot.state],SLOT_FREE
    cmp ecx,[cb_ring_owner]
    jne .canc_no_ring
    mov dword [cb_ring_owner],-1
.canc_no_ring:
    dec dword [cb_active]
    mov edi,r13d
    call cb_emit_done
    jmp .poll_again
.next_c:
    add rbp,CBSlot_size
    inc ecx
    jmp .find_cancel

.got_eof:
    mov dword [cb_eof],1
.poll_done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.proto_err:
    mov rdi,0xE031
    jmp fatal
.id_err:
    mov rdi,0xE032
    jmp fatal

; ============================================================================
; run_cb_server - Prefill/Decode-Interleaved + N<=2 RR-MTP=3 + Parallel B=4/B=8 Continuous Batching
; ============================================================================
run_cb_server:
    mov dword [cb_active],0
    mov dword [cb_eof],0
    mov dword [cb_dec_rr],0
    mov dword [cb_ring_owner],-1
    mov dword [cb_pf_tick],0
    mov dword [cb_pf_rr],0
    mov dword [cb_pf_chunks],0
    mov dword [cb_df2_nonelig_tick],0
    mov qword [cb_last_pf],0

    ; Announce capabilities: C:<max_total>, S:<max_slots>, READY
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,Q4_MAX_TOTAL
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_slots]
    call kfd_print_str
    mov edi,Q4_MAX_SLOTS
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_ready]
    call kfd_print_str

.cb_sched_loop:
    xor edi,edi
    cmp dword [cb_active],0
    jne .cb_poll_nb
    cmp dword [cb_eof],0
    jne .cb_exit
    mov edi,1                   ; blocking wait when idle
.cb_poll_nb:
    call cb_poll_stdin
    cmp dword [cb_active],0
    jne .cb_have_work
    cmp dword [cb_eof],0
    jne .cb_exit
    jmp .cb_sched_loop

.cb_have_work:
    ; --- Pass 1: PREFILL, interleaved 1:1 with decode ---
    ; One tick = one prefill chunk (PF_CHUNK: up to PF_C prompt tokens; otherwise up to 32) or one decode
    ; step; every tick returns to .cb_sched_loop, which polls stdin. After a prefill tick (cb_pf_tick) the
    ; next tick goes to the decode passes if any slot is in SLOT_DECODE, so a long prompt does not stall
    ; the streams that are already decoding; with no slot decoding, prefill runs back to back.
    ; A prefill keeps its state in its slot's buffers, which .do_pf rebinds on every tick; outside the
    ; slot it keeps only its tail window in the DFlash2 KV ring (see .do_pf).
    cmp dword [cb_pf_tick],0
    je .pf_scan
    mov dword [cb_pf_tick],0
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_dec:
    cmp ecx,Q4_MAX_SLOTS
    jae .pf_scan
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    je .no_pf                   ; decode tick: Pass 1.5 / 2 / 3 below choose the slot(s) themselves
    add rbp,CBSlot_size
    inc ecx
    jmp .find_dec
.pf_scan:
    ; Reserve every eighth prefill chunk for the next waiting slot in circular order.
    ; Only that turn advances the cursor, so repeated short arrivals cannot skip a long slot.
    ; Other turns minimize remaining prompt tokens, breaking ties in scan order.
    mov ecx,[cb_pf_rr]
    mov esi,Q4_MAX_SLOTS
    mov edx,-1                  ; best remaining length
    mov eax,[cb_pf_chunks]
    inc eax
    and eax,7
.find_pf:
    imul rdi,rcx,CBSlot_size
    lea rdi,[cb_slots+rdi]
    inc ecx
    cmp ecx,Q4_MAX_SLOTS
    jb .pf_in_range
    xor ecx,ecx
.pf_in_range:
    cmp dword [rdi+CBSlot.state],SLOT_PREFILL
    jne .pf_next
    mov r8d,[rdi+CBSlot.n_prompt]
    sub r8d,[rdi+CBSlot.pf_pos]
    cmp r8d,edx
    jae .pf_next
    mov edx,r8d
    mov rbp,rdi
    test eax,eax
    jnz .pf_next
    mov [cb_pf_rr],ecx
    jmp .do_pf
.pf_next:
    dec esi
    jnz .find_pf
    cmp edx,-1
    je .no_pf
.do_pf:
    mov [cb_pf_chunks],eax
    mov dword [cb_pf_tick],1    ; the next tick is a decode tick if any slot is decoding
    cmp dword [rbp+CBSlot.pf_started],0
    je .pf_first
    ; A prefill that resumes after another slot's chunk can have holes in its shared DFlash2 tail window.
    ; Per-slot DFlash2 rings (g_df_cb_multi != 0) stay isolated across interleaved prefills.
    cmp dword [g_df_cb_multi],0
    jne .pf_not_first
    cmp rbp,[cb_last_pf]
    je .pf_not_first
    mov dword [rbp+CBSlot.df_valid],0
    jmp .pf_not_first
.pf_first:
    mov dword [rbp+CBSlot.pf_started],1
    mov dword [rbp+CBSlot.df_valid],1
    mov rdi,[rbp+CBSlot.cur_state_va]
%ifdef CB_PREFIX_CACHE
    cmp dword [rbp+CBSlot.pf_pos],0
    je .pf_zero
    mov rsi,[rbp+CBSlot.home_state_va]
    add rsi,ST_SLOT_STRIDE
    mov edx,(ST_SLOT_STRIDE / 4)
    call cb_copy_gpu_f32
    jmp .pf_not_first
.pf_zero:
%endif
    xor esi,esi
    cmp dword [g_df_enabled],0
    je .pf_zero_go
    mov rsi,[rbp+CBSlot.df_k_ring_va]
.pf_zero_go:
    call cb_zero_slot_state
.pf_not_first:
    mov [cb_last_pf],rbp
    call cb_bind_slot
    xor eax,eax
    cmp dword [rbp+CBSlot.temp],0
    setne al
    mov [g_samp_active],eax

%ifdef PF_CHUNK
%ifdef CB_PREFIX_CACHE
    mov eax,[rbp+CBSlot.pf_pos]
    cmp eax,[rbp+CBSlot.n_prompt]
    jne .pf_suffix
    ; The checkpoint contains the post-L39 row in unused space above ST_PLE_CONV.
    mov rsi,[rbp+CBSlot.cur_state_va]
    add rsi,CB_PREFIX_H
    call qwen4_prefill_head
    mov r15d,eax
    jmp .pf_complete
.pf_suffix:
%endif
    ; Chunked prefill: 1 chunk of up to PF_C tokens per tick
    mov esi,[rbp+CBSlot.n_prompt]
    sub esi,[rbp+CBSlot.pf_pos]
    cmp esi,PF_C
    jbe .pf_c_ok
    mov esi,PF_C
.pf_c_ok:
    mov rdi,[rbp+CBSlot.hist_ptr]
    mov edx,[rbp+CBSlot.pf_pos]
    mov ecx,[rbp+CBSlot.n_prompt]
    add [rbp+CBSlot.pf_pos],esi
    call qwen4_prefill_chunk
    mov r15d,eax                ; first predicted token (valid on last chunk)
    mov eax,[rbp+CBSlot.pf_pos]
    cmp eax,[rbp+CBSlot.n_prompt]
    jb .pf_more
%else
    ; Token-by-token prefill (gfx1201): up to CB_PF_TICK prompt tokens per tick. Every tick starts on a
    ; multiple of CB_PF_TICK, so a block of 8 DFlash2 tap rows is filled and absorbed within one tick:
    ; the decode tick of another slot, which writes the same tap rows, cannot come in between.
%if (CB_PF_TICK % 8) != 0
%error "CB_PF_TICK must be a multiple of 8 (one block of DFlash2 tap rows)"
%endif
    mov r12d,CB_PF_TICK
    mov r14d,[rbp+CBSlot.pf_pos]
    mov r13d,[rbp+CBSlot.n_prompt]
    mov eax,[rbp+CBSlot.save_pos]
    sub eax,r14d
    jbe .pf_tok_lp
    cmp r12d,eax
    cmova r12d,eax
.pf_tok_lp:
    cmp r14d,r13d
    jae .pf_tok_chunk_done
    test r12d,r12d
    jz .pf_tok_chunk_done
    mov rax,[rbp+CBSlot.hist_ptr]
    mov edi,[rax+r14*4]
    mov esi,r14d
    lea eax,[r14d+1]
    xor edx,edx
    cmp eax,r13d
    sete dl                     ; do_lm_head = 1 only on last prompt token
    call qwen4_forward_token
    mov r15d,eax
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea eax,[r14d+1]
    cmp eax,r13d
    jae .pf_tok_no_mtp
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov edi,[rdx+rax*4]
    mov esi,r14d
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
    xor ecx,ecx                 ; do_lm_head = 0
    call qwen4_mtp_step
.pf_tok_no_mtp:
    ; DFlash2: the trunk taps of the prompt go into the drafter's KV ring, as in the CLI prefill
    ; (a PF_CHUNK prefill does it in qwen4_prefill_chunk). qwen4_forward_token leaves the taps of
    ; position p in tap row p & 7: absorb when the 8 rows are full and at the end of the prompt.
    cmp dword [g_df_enabled],0
    je .pf_tok_no_abs
    mov eax,r14d
    and eax,7
    cmp eax,7
    je .pf_tok_abs
    lea eax,[r14d+1]
    cmp eax,r13d
    jb .pf_tok_no_abs
.pf_tok_abs:
    mov edi,r14d
    and edi,~7                  ; first position of this block of up to 8
    mov esi,r14d
    sub esi,edi
    inc esi                     ; count in 1..8
    call df_absorb_n
.pf_tok_no_abs:
    inc r14d
    dec r12d
    jmp .pf_tok_lp
.pf_tok_chunk_done:
    mov [rbp+CBSlot.pf_pos],r14d
    cmp r14d,r13d
    jb .pf_more
%endif

%ifdef PF_CHUNK
%ifdef CB_PREFIX_CACHE
    mov eax,[rbp+CBSlot.n_prompt]
    cmp eax,[rbp+CBSlot.save_pos]
    jne .pf_complete
    call cb_save_prefix
    mov rsi,[g_state]
    add rsi,ACT_H_MTP
    mov rdi,[rbp+CBSlot.home_state_va]
    add rdi,(ST_SLOT_STRIDE + CB_PREFIX_H)
    mov edx,Q4_HC_DIM
    call cb_copy_gpu_f32
.pf_complete:
%endif
%endif
    ; Prefill complete! Sample token 0 if temp > 0, then save ACT_H_MTP -> slot.h_mtp_va
    cmp dword [rbp+CBSlot.temp],0
    je .pf_tok0_ready
    xor edi,edi
    call samp_sample_row
    mov r15d,eax
.pf_tok0_ready:
    mov rdi,[rbp+CBSlot.h_mtp_va]
    mov rsi,[g_state]
    add rsi,ACT_H_MTP
    mov edx,Q4_HC_DIM
    call cb_copy_gpu_f32

    ; Check first token r15d for EOS
    cmp r15d,Q4_EOS_ID
    je .pf_finish_zero
    cmp r15d,[g_tok_im_end]
    je .pf_finish_zero
    cmp r15d,Q4_PLE_EOS_ID
    je .pf_finish_zero

    ; Emit first token t_0!
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r15d
    call cb_emit_tok
    mov dword [rbp+CBSlot.emitted],1
    mov eax,[rbp+CBSlot.n_prompt]
    mov [rbp+CBSlot.pos],eax
    mov [rbp+CBSlot.last_tok],r15d
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx+rax*4],r15d

    ; Done if max_new == 1 or pos >= Q4_MAX_TOTAL
    cmp dword [rbp+CBSlot.max_new],1
    jbe .pf_finish_one
    cmp eax,Q4_MAX_TOTAL
    jae .pf_finish_one

    mov dword [rbp+CBSlot.state],SLOT_DECODE
    mov dword [rbp+CBSlot.mtp_valid],1
    cmp dword [g_df_cb_multi],0
    je .pf_df_single
    mov eax,[g_df_enabled]
    jmp .pf_df_set
.pf_df_single:
    xor eax,eax
    cmp dword [cb_active],1
    jne .pf_df_set
    mov eax,[g_df_enabled]
%if Q4_MAX_SLOTS == 1
    test eax,eax
    jz .pf_df_set
    mov dword [rbp+CBSlot.mtp_valid],0
%endif
    ; DFlash2 only if no other prompt wrote the ring since this one's first chunk (the flag set in .do_pf)
    and eax,[rbp+CBSlot.df_valid]
.pf_df_set:
    mov [rbp+CBSlot.df_valid],eax
    jmp .cb_sched_loop

.pf_more:
    mov eax,[rbp+CBSlot.pf_pos]
    cmp eax,[rbp+CBSlot.save_pos]
    jne .cb_sched_loop
    ; K/V and QSA IK/IP below this boundary are position indexed in this slot.
    ; Only the GDN matrices, Conv history and PLE history change during decode.
    call cb_save_prefix
    jmp .cb_sched_loop

.pf_finish_zero:
    xor esi,esi
    jmp .pf_finish_common
.pf_finish_one:
    mov esi,1
.pf_finish_common:
    call cb_finish_slot
    jmp .cb_sched_loop

.no_pf:
    ; --- Pass 1.5: Solo GPU DFlash2 B=8 Fast-Path (when cb_active == 1 & df_valid == 1!) ---
    cmp dword [cb_active],1
    jne .chk_pass16
    cmp dword [g_df_enabled],0
    je .chk_pass2
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_df_slot:
    cmp ecx,Q4_MAX_SLOTS
    jae .chk_pass2
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    je .got_df_slot
    add rbp,CBSlot_size
    inc ecx
    jmp .find_df_slot
.got_df_slot:
    cmp dword [rbp+CBSlot.df_valid],1
    jne .chk_pass2
    mov eax,[rbp+CBSlot.pos]
    add eax,8
    cmp eax,Q4_MAX_SEQ
    ja .chk_pass2
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .chk_pass2

    ; Enforce single-owner checkpoint ring invariant (single-ring mode only)
    cmp dword [g_df_cb_multi],0
    jne .df_ring_ok
    mov eax,[cb_ring_owner]
    cmp eax,-1
    je .df_ring_ok
    cmp eax,ecx
    je .df_ring_ok
    push rcx
    push rbp
    call cb_flush_ring_owner
    pop rbp
    pop rcx
.df_ring_ok:
    mov dword [g_df_use_pool_ckpts],0
    push rcx                        ; save slot index
    call cb_bind_slot
    mov eax,[rbp+CBSlot.mtp_ring_idx]
    mov [g_cur_slot],eax
    mov r14d,[rbp+CBSlot.pos]

    ; 1. Draft tokens with GPU DFlash2 -> df_blk_toks[0..7]
    mov edi,[rbp+CBSlot.last_tok]
    mov esi,r14d
    call df_draft_b8

    ; Copy df_blk_toks[0..7] -> slot.hist_ptr[pos .. pos+7] for Layer 1 PLE n-gram lookup
    mov rdx,[rbp+CBSlot.hist_ptr]
%assign _d 0
%rep 8
    mov eax,[df_blk_toks + _d*4]
    mov [rdx + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; 2. Verify n_cb = min(g_df_b, 8) tokens in ONE single-read trunk pass
    xor eax,eax
    cmp dword [rbp+CBSlot.temp],0
    setne al
    mov [g_samp_active],eax
    mov edx,[g_df_b]
    cmp edx,8
    jbe .cb_df_nb_ok
    mov edx,8
.cb_df_nb_ok:
    lea rdi,[df_blk_toks]
    mov esi,r14d
    call qwen4_verify_b8

    ; 3. Count accepted draft tokens m in 0..(n_cb - 1) in ebx (+ bonus/corrected tok in cb_bonus_tok)
    mov ecx,[g_df_b]
    cmp ecx,8
    jbe .cb_df_lim_ok
    mov ecx,8
.cb_df_lim_ok:
    dec ecx
    cmp dword [rbp+CBSlot.temp],0
    jne .cb_df_samp_verify
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.cb_df_acc_lp:
    cmp ebx,ecx
    jae .cb_df_acc_greedy_done
    mov eax,[r8 + rbx*4]
    cmp eax,[df_blk_toks + 4 + rbx*4]
    jne .cb_df_acc_greedy_done
    inc ebx
    jmp .cb_df_acc_lp
.cb_df_acc_greedy_done:
    mov eax,[r8 + rbx*4]
    mov [cb_bonus_tok],eax
    jmp .cb_df_acc_done

.cb_df_samp_verify:
    ; Exact maximal-coupling speculative rejection sampling (1 RNG draw/emitted token!)
    xor ebx,ebx
.cb_df_samp_lp:
    cmp ebx,ecx
    jae .cb_df_samp_bonus
    push rcx
    mov edi,ebx
    call samp_sample_row
    pop rcx
    cmp eax,[df_blk_toks + 4 + rbx*4]
    jne .cb_df_samp_rej
    inc ebx
    jmp .cb_df_samp_lp
.cb_df_samp_bonus:
    mov edi,ebx
    call samp_sample_row
.cb_df_samp_rej:
    mov [cb_bonus_tok],eax
.cb_df_acc_done:
    mov eax,[g_df_b_m1]
    cmp eax,7
    jbe .cb_df_dk_ok
    mov eax,7
.cb_df_dk_ok:
    inc dword [rbp+CBSlot.df_steps]
    add [rbp+CBSlot.df_accepts],ebx
    add [rbp+CBSlot.df_drafted],eax
    mov dword [rbp+CBSlot.mtp_valid],0

    ; 4. Commit checkpoint m
    pop rcx                         ; slot index
    cmp dword [g_df_cb_multi],0
    jne .cb_df_no_owner
    mov [cb_ring_owner],ecx
.cb_df_no_owner:
    mov eax,[g_b8_slots + rbx*4]
    mov [rbp+CBSlot.mtp_ring_idx],eax
    mov [g_cur_slot],eax
    mov rax,[g_b8_bases + rbx*8]
    mov [rbp+CBSlot.cur_state_va],rax

    ; 5. Emit accepted draft tokens df_blk_toks[1..m]
    xor r12d,r12d
.cb_df_emit_lp:
    cmp r12d,ebx
    jae .cb_df_emit_bonus
    mov r13d,[df_blk_toks + 4 + r12*4]
    cmp r13d,Q4_EOS_ID
    je .solo_finish
    cmp r13d,[g_tok_im_end]
    je .solo_finish
    cmp r13d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r13d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    inc r12d
    jmp .cb_df_emit_lp

.cb_df_emit_bonus:
    mov r15d,[cb_bonus_tok]         ; bonus / corrected token
    cmp r15d,Q4_EOS_ID
    je .solo_finish
    cmp r15d,[g_tok_im_end]
    je .solo_finish
    cmp r15d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r15d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov r12d,r14d                   ; old_pos
    lea r14d,[r14d+ebx+1]
    mov [rbp+CBSlot.pos],r14d
    mov [rbp+CBSlot.last_tok],r15d
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx+r14*4],r15d
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    cmp r14d,Q4_MAX_TOTAL
    jae .solo_finish

    ; 6. Absorb m+1 verified tokens' trunk taps into DFlash2 KV ring
    mov edi,r12d
    lea esi,[ebx+1]
    call df_absorb_n
    jmp .cb_sched_loop

.chk_pass16:
    ; --- Pass 1.6: Batched DFlash2 (M=2 x K=4 = B=8) for N >= 2 active slots ---
    cmp dword [g_df_cb_multi],0
    je .chk_pass2

    ; Count eligible and non-eligible SLOT_DECODE slots
    xor ecx,ecx
    xor r12d,r12d                   ; n_df_elig
    xor r13d,r13d                   ; n_non_elig
    xor r15d,r15d                   ; last eligible slot index (used when n_df_elig == 1)
    lea rbp,[cb_slots]
.p16_scan:
    cmp ecx,Q4_MAX_SLOTS
    jae .p16_scan_done
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .p16_scan_next
    cmp dword [rbp+CBSlot.df_valid],1
    jne .p16_not_elig
    mov eax,[rbp+CBSlot.pos]
    add eax,4
    cmp eax,Q4_MAX_SEQ
    ja .p16_not_elig
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .p16_not_elig
    inc r12d
    mov r15d,ecx
    jmp .p16_scan_next
.p16_not_elig:
    inc r13d
.p16_scan_next:
    add rbp,CBSlot_size
    inc ecx
    jmp .p16_scan
.p16_scan_done:
    test r12d,r12d
    jz .do_parallel_cb
    ; Alternate 1:1 with Pass 3 when non-eligible decode slots coexist with DF2-eligible slots
    test r13d,r13d
    jz .p16_nonelig_ok
    cmp dword [cb_df2_nonelig_tick],0
    jne .p16_nonelig_clear
    mov dword [cb_df2_nonelig_tick],1
    jmp .do_parallel_cb
.p16_nonelig_clear:
    mov dword [cb_df2_nonelig_tick],0
.p16_nonelig_ok:
    cmp r12d,1
    je .p16_solo_while_pf

    ; Pick 2 eligible SLOT_DECODE slots in round-robin order -> cb_df2_pair[0..1]
    mov r13d,[cb_dec_rr]
    xor r14d,r14d                   ; scanned
    xor r12d,r12d                   ; picked (0..2)
.p16_pick:
    cmp r14d,Q4_MAX_SLOTS
    jae .p16_pick_done
    cmp r12d,2
    jae .p16_pick_done
    mov ecx,r13d
    inc r13d
    cmp r13d,Q4_MAX_SLOTS
    jb .p16_rr_ok
    xor r13d,r13d
.p16_rr_ok:
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots+rax]
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .p16_pick_next
    cmp dword [rbp+CBSlot.df_valid],1
    jne .p16_pick_next
    mov eax,[rbp+CBSlot.pos]
    add eax,4
    cmp eax,Q4_MAX_SEQ
    ja .p16_pick_next
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .p16_pick_next
    mov [cb_df2_pair + r12*4],ecx
    inc r12d
.p16_pick_next:
    inc r14d
    jmp .p16_pick
.p16_pick_done:
    mov [cb_dec_rr],r13d
    cmp r12d,2
    jb .do_parallel_cb

    ; Set g_samp_active = 1 if either slot in the pair uses stochastic sampling
    mov dword [g_samp_active],0
    mov ecx,[cb_df2_pair+0]
    imul rax,rcx,CBSlot_size
    cmp dword [cb_slots + rax + CBSlot.temp],0
    je .p16_chk_s1
    mov dword [g_samp_active],1
.p16_chk_s1:
    mov ecx,[cb_df2_pair+4]
    imul rax,rcx,CBSlot_size
    cmp dword [cb_slots + rax + CBSlot.temp],0
    je .p16_draft
    mov dword [g_samp_active],1

.p16_draft:
    ; 1. Batched DFlash2 draft for both slots (2 x 4 = 8 rows, 1 sync)
    mov edi,[cb_df2_pair+0]
    mov esi,[cb_df2_pair+4]
    call df_draft_cb2

    ; Copy df_blk_toks[0..3] and [4..7] -> each slot's hist_ptr[pos .. pos+3] for PLE lookup
    mov ecx,[cb_df2_pair+0]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov r14d,[rbp+CBSlot.pos]
    mov [cb_df2_oldpos+0],r14d
    mov rdx,[rbp+CBSlot.hist_ptr]
%assign _d 0
%rep 4
    mov eax,[df_blk_toks + _d*4]
    mov [rdx + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    mov ecx,[cb_df2_pair+4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov r14d,[rbp+CBSlot.pos]
    mov [cb_df2_oldpos+4],r14d
    mov rdx,[rbp+CBSlot.hist_ptr]
%assign _d 0
%rep 4
    mov eax,[df_blk_toks + 16 + _d*4]
    mov [rdx + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; 2. Batched target verify for both slots (B=8, 8 free checkpoints, 1 sync)
    mov edi,[cb_df2_pair+0]
    mov esi,[cb_df2_pair+4]
    call qwen4_verify_cb2

    ; 3. Per-slot verification, zero-copy checkpoint commit, and token emission
    xor r14d,r14d                   ; g = 0, 1
.p16_post_g:
    cmp r14d,2
    jae .p16_absorb
    mov ecx,[cb_df2_pair + r14*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov r15d,r14d
    shl r15d,2                      ; row_base = g * 4 (0 or 4)

    cmp dword [g_samp_active],0
    jne .p16_ver_samp_or_mixed

    ; Pure greedy pair: read KSLOT_HOST_ARGMAX[row_base .. row_base+3]
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.p16_gr_lp:
    cmp ebx,3
    jae .p16_gr_done
    lea ecx,[r15d+ebx]
    mov eax,[r8 + rcx*4]
    cmp eax,[df_blk_toks + 4 + rcx*4]
    jne .p16_gr_done
    inc ebx
    jmp .p16_gr_lp
.p16_gr_done:
    lea ecx,[r15d+ebx]
    mov eax,[r8 + rcx*4]
    mov [cb_df2_bonus + r14*4],eax
    jmp .p16_ver_done

.p16_ver_samp_or_mixed:
    cmp dword [rbp+CBSlot.temp],0
    je .p16_ver_mixed_gr
    ; Exact maximal-coupling speculative rejection sampling (1 RNG draw/emitted token)
    xor ebx,ebx
.p16_sp_lp:
    cmp ebx,3
    jae .p16_sp_bonus
    lea edi,[r15d+ebx]
    call samp_sample_row
    lea ecx,[r15d+ebx]
    cmp eax,[df_blk_toks + 4 + rcx*4]
    jne .p16_sp_rej
    inc ebx
    jmp .p16_sp_lp
.p16_sp_bonus:
    lea edi,[r15d+ebx]
    call samp_sample_row
.p16_sp_rej:
    mov [cb_df2_bonus + r14*4],eax
    jmp .p16_ver_done

.p16_ver_mixed_gr:
    xor ebx,ebx
.p16_mg_lp:
    cmp ebx,3
    jae .p16_mg_bonus
    lea edi,[r15d+ebx]
    call samp_argmax_row
    lea ecx,[r15d+ebx]
    cmp eax,[df_blk_toks + 4 + rcx*4]
    jne .p16_mg_rej
    inc ebx
    jmp .p16_mg_lp
.p16_mg_bonus:
    lea edi,[r15d+ebx]
    call samp_argmax_row
.p16_mg_rej:
    mov [cb_df2_bonus + r14*4],eax

.p16_ver_done:
    inc dword [rbp+CBSlot.df_steps]
    add [rbp+CBSlot.df_accepts],ebx
    add dword [rbp+CBSlot.df_drafted],3
    mov dword [rbp+CBSlot.mtp_valid],0

    ; Zero-copy commit: adopt g_b8_bases[row_base + ebx]
    lea ecx,[r15d+ebx]
    mov eax,[g_b8_slots + rcx*4]
    cmp eax,(ST_N_SLOTS + 2)
    jb .p16_idx_ok
    xor eax,eax
.p16_idx_ok:
    mov [rbp+CBSlot.mtp_ring_idx],eax
    mov rax,[g_b8_bases + rcx*8]
    mov [rbp+CBSlot.cur_state_va],rax

    ; Emit accepted drafts df_blk_toks[row_base + 1 .. row_base + ebx]
    xor r12d,r12d
.p16_em_lp:
    cmp r12d,ebx
    jae .p16_em_bonus
    lea ecx,[r15d+r12d]
    mov r13d,[df_blk_toks + 4 + rcx*4]
    cmp r13d,Q4_EOS_ID
    je .p16_slot_fin
    cmp r13d,[g_tok_im_end]
    je .p16_slot_fin
    cmp r13d,Q4_PLE_EOS_ID
    je .p16_slot_fin
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r13d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .p16_slot_fin
    inc r12d
    jmp .p16_em_lp

.p16_em_bonus:
    mov r13d,[cb_df2_bonus + r14*4]
    cmp r13d,Q4_EOS_ID
    je .p16_slot_fin
    cmp r13d,[g_tok_im_end]
    je .p16_slot_fin
    cmp r13d,Q4_PLE_EOS_ID
    je .p16_slot_fin
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r13d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov eax,[cb_df2_oldpos + r14*4]
    lea eax,[eax+ebx+1]
    mov [rbp+CBSlot.pos],eax
    mov [rbp+CBSlot.last_tok],r13d
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx + rax*4],r13d
    mov ecx,[rbp+CBSlot.emitted]
    cmp ecx,[rbp+CBSlot.max_new]
    jae .p16_slot_fin
    cmp eax,Q4_MAX_TOTAL
    jae .p16_slot_fin
    lea eax,[ebx+1]
    mov [cb_df2_nemit + r14*4],eax
    jmp .p16_post_next

.p16_slot_fin:
    mov dword [cb_df2_nemit + r14*4],0
    mov esi,[rbp+CBSlot.df_steps]
    test esi,esi
    jz .p16_fin_nodf
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.df_accepts]
    mov ecx,[rbp+CBSlot.df_drafted]
    call cb_emit_df
.p16_fin_nodf:
    mov esi,[rbp+CBSlot.mtp_steps]
    test esi,esi
    jz .p16_fin_nom
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.mtp_accepts]
    call cb_emit_mtp
.p16_fin_nom:
    mov esi,[rbp+CBSlot.emitted]
    call cb_finish_slot

.p16_post_next:
    inc r14d
    jmp .p16_post_g

.p16_absorb:
    ; 4. Batched DFlash2 tap absorption for active slots (1 sync)
    mov edx,[cb_df2_nemit+0]
    mov ecx,[cb_df2_nemit+4]
    mov eax,edx
    or eax,ecx
    jz .cb_sched_loop
    mov edi,[cb_df2_pair+0]
    mov esi,[cb_df2_pair+4]
    mov r8d,[cb_df2_oldpos+0]
    mov r9d,[cb_df2_oldpos+4]
    call df_absorb_cb2
    jmp .cb_sched_loop

.p16_solo_while_pf:
    ; One decoding slot while other slot(s) prefill: run solo DFlash2 with pool-safe checkpoints
    imul rax,r15,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov eax,Q4_MAX_SEQ
    sub eax,[rbp+CBSlot.pos]
    cmp eax,4
    jb .do_parallel_cb
    mov dword [g_df_use_pool_ckpts],1
    call cb_bind_slot
    mov r14d,[rbp+CBSlot.pos]

    mov edi,[rbp+CBSlot.last_tok]
    mov esi,r14d
    call df_draft_b8

    ; Clamp verify width to min(g_df_b, 8, Q4_MAX_SEQ - pos)
    mov r12d,[g_df_b]
    cmp r12d,8
    jbe .p16s_nb_le8
    mov r12d,8
.p16s_nb_le8:
    mov eax,Q4_MAX_SEQ
    sub eax,r14d
    cmp r12d,eax
    jbe .p16s_nb_ok
    mov r12d,eax
.p16s_nb_ok:
    mov rdx,[rbp+CBSlot.hist_ptr]
    xor ecx,ecx
.p16s_cp_h:
    cmp ecx,r12d
    jae .p16s_cp_done
    mov eax,[df_blk_toks + rcx*4]
    lea r8d,[r14d+ecx]
    mov [rdx + r8*4],eax
    inc ecx
    jmp .p16s_cp_h
.p16s_cp_done:
    xor eax,eax
    cmp dword [rbp+CBSlot.temp],0
    setne al
    mov [g_samp_active],eax
    lea rdi,[df_blk_toks]
    mov esi,r14d
    mov edx,r12d
    call qwen4_verify_b8
    mov dword [g_df_use_pool_ckpts],0

    lea r13d,[r12d-1]               ; max_draft = n_cb - 1
    cmp dword [rbp+CBSlot.temp],0
    jne .p16s_samp
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.p16s_gr_lp:
    cmp ebx,r13d
    jae .p16s_gr_done
    mov eax,[r8 + rbx*4]
    cmp eax,[df_blk_toks + 4 + rbx*4]
    jne .p16s_gr_done
    inc ebx
    jmp .p16s_gr_lp
.p16s_gr_done:
    mov eax,[r8 + rbx*4]
    mov [cb_bonus_tok],eax
    jmp .p16s_acc_done
.p16s_samp:
    xor ebx,ebx
.p16s_sp_lp:
    cmp ebx,r13d
    jae .p16s_sp_bonus
    mov edi,ebx
    call samp_sample_row
    cmp eax,[df_blk_toks + 4 + rbx*4]
    jne .p16s_sp_rej
    inc ebx
    jmp .p16s_sp_lp
.p16s_sp_bonus:
    mov edi,ebx
    call samp_sample_row
.p16s_sp_rej:
    mov [cb_bonus_tok],eax
.p16s_acc_done:
    inc dword [rbp+CBSlot.df_steps]
    add [rbp+CBSlot.df_accepts],ebx
    add [rbp+CBSlot.df_drafted],r13d
    mov dword [rbp+CBSlot.mtp_valid],0

    mov eax,[g_b8_slots + rbx*4]
    cmp eax,(ST_N_SLOTS + 2)
    jb .p16s_idx_ok
    xor eax,eax
.p16s_idx_ok:
    mov [rbp+CBSlot.mtp_ring_idx],eax
    mov rax,[g_b8_bases + rbx*8]
    mov [rbp+CBSlot.cur_state_va],rax

    xor r12d,r12d
.p16s_em_lp:
    cmp r12d,ebx
    jae .p16s_em_bonus
    mov r13d,[df_blk_toks + 4 + r12*4]
    cmp r13d,Q4_EOS_ID
    je .solo_finish
    cmp r13d,[g_tok_im_end]
    je .solo_finish
    cmp r13d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r13d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    inc r12d
    jmp .p16s_em_lp
.p16s_em_bonus:
    mov r15d,[cb_bonus_tok]
    cmp r15d,Q4_EOS_ID
    je .solo_finish
    cmp r15d,[g_tok_im_end]
    je .solo_finish
    cmp r15d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r15d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov r12d,r14d
    lea r14d,[r14d+ebx+1]
    mov [rbp+CBSlot.pos],r14d
    mov [rbp+CBSlot.last_tok],r15d
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx + r14*4],r15d
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    cmp r14d,Q4_MAX_TOTAL
    jae .solo_finish
    mov edi,r12d
    lea esi,[ebx+1]
    call df_absorb_n
    jmp .cb_sched_loop

.chk_pass2:
    ; Multi-ring DFlash2 never enters the single-owner MTP=3 ring
    cmp dword [g_df_cb_multi],0
    jne .do_parallel_cb
    ; A lone decoder can use MTP while peers prefill. With two decoders and a
    ; pending prefill, batch both so neither waits through two prefill chunks.
    xor ecx,ecx
    xor edx,edx                 ; eligible decode count
    lea rbp,[cb_slots]
.chk_rr_mtp:
    cmp ecx,Q4_MAX_SLOTS
    jae .chk_rr_done
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .chk_rr_next
    cmp dword [rbp+CBSlot.mtp_valid],1
    jne .do_parallel_cb
    mov eax,[rbp+CBSlot.pos]
    add eax,B_VERIFY
    cmp eax,Q4_MAX_SEQ
    ja .do_parallel_cb
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .do_parallel_cb
    inc edx
    cmp edx,2
    jb .chk_rr_next
    cmp dword [cb_active],2
    ja .do_parallel_cb
.chk_rr_next:
    add rbp,CBSlot_size
    inc ecx
    jmp .chk_rr_mtp
.chk_rr_done:
    test edx,edx
    jz .do_parallel_cb

    ; Pick the next SLOT_DECODE slot in round-robin order (cb_dec_rr) -> slot index in r15d
    mov r13d,[cb_dec_rr]
    xor r14d,r14d
.find_rr_slot:
    cmp r14d,Q4_MAX_SLOTS
    jae .do_parallel_cb
    mov r15d,r13d
    inc r13d
    cmp r13d,Q4_MAX_SLOTS
    jb .rr_mtp_wrap
    xor r13d,r13d
.rr_mtp_wrap:
    imul rax,r15,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    je .got_solo
    inc r14d
    jmp .find_rr_slot
.got_solo:
    mov [cb_dec_rr],r13d

    ; Enforce single-owner MTP ring invariant: flush previous owner ONLY if another slot owns it
    mov eax,[cb_ring_owner]
    cmp eax,-1
    je .solo_ring_ok
    cmp eax,r15d
    je .solo_ring_ok
    push r15
    push rbp
    call cb_flush_ring_owner
    pop rbp
    pop r15
.solo_ring_ok:
    ; Bind slot r15d for MTP=3 step (save r15d across MTP step on stack)
    push r15
    call cb_bind_slot
    mov eax,[rbp+CBSlot.mtp_ring_idx]
    mov [g_cur_slot],eax
    mov rax,[rbp+CBSlot.h_mtp_va]
    mov [g_h_mtp_ptr],rax

    mov r14d,[rbp+CBSlot.pos]
    mov eax,[rbp+CBSlot.last_tok]
    mov [batch_toks+0],eax

    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP)
%assign _d 1
%rep MTP_K
    mov edi,[batch_toks + (_d - 1)*4]
    %if _d == 1
        lea esi,[r14d - 1]
        mov rdx,[g_h_mtp_ptr]
    %elif _d == 2
        mov esi,r14d
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %else
        lea esi,[r14d + (_d - 2)]
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %endif
    mov ecx,1
    call qwen4_mtp_step
    mov [batch_toks + _d*4],eax
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=4 Trunk Pass!
    xor eax,eax
    cmp dword [rbp+CBSlot.temp],0
    setne al
    mov [g_samp_active],eax
    lea rdi,[batch_toks]
    mov esi,r14d
    call qwen4_forward_batch4

    ; Count accepted drafts k (0..MTP_K) in ebx (+ bonus/corrected tok in cb_bonus_tok)
    cmp dword [rbp+CBSlot.temp],0
    jne .solo_samp_verify
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
%assign _d 0
%rep MTP_K
    mov eax,[r8 + _d*4]
    cmp eax,[batch_toks + (_d + 1)*4]
    jne .solo_acc_greedy_done
    inc ebx
%assign _d (_d + 1)
%endrep
.solo_acc_greedy_done:
    mov eax,[r8 + rbx*4]
    mov [cb_bonus_tok],eax
    jmp .solo_acc_done

.solo_samp_verify:
    xor ebx,ebx
.solo_samp_lp:
    cmp ebx,MTP_K
    jae .solo_samp_bonus
    mov edi,ebx
    call samp_sample_row
    cmp eax,[batch_toks + 4 + rbx*4]
    jne .solo_samp_rej
    inc ebx
    jmp .solo_samp_lp
.solo_samp_bonus:
    mov edi,ebx
    call samp_sample_row
.solo_samp_rej:
    mov [cb_bonus_tok],eax
.solo_acc_done:
    inc dword [rbp+CBSlot.mtp_steps]
    add [rbp+CBSlot.mtp_accepts],ebx
    ; Commit checkpoint k into slot & record this slot as sole g_state MTP ring owner
    pop rcx                     ; slot index r15d
    mov [cb_ring_owner],ecx
    mov eax,[g_b4_slots+rbx*4]
    mov [rbp+CBSlot.mtp_ring_idx],eax
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+rbx*8]
    mov [rbp+CBSlot.cur_state_va],rax

    ; Emit accepted draft tokens d_1..d_k
    xor r12d,r12d
.solo_emit_lp:
    cmp r12d,ebx
    jae .solo_emit_bonus
    mov r13d,[batch_toks+4+r12*4]
    cmp r13d,Q4_EOS_ID
    je .solo_finish
    cmp r13d,[g_tok_im_end]
    je .solo_finish
    cmp r13d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r13d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    inc r12d
    jmp .solo_emit_lp

.solo_emit_bonus:
    mov r15d,[cb_bonus_tok]         ; bonus / corrected token v_{k+1}
    cmp r15d,Q4_EOS_ID
    je .solo_finish
    cmp r15d,[g_tok_im_end]
    je .solo_finish
    cmp r15d,Q4_PLE_EOS_ID
    je .solo_finish
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r15d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    lea r14d,[r14d+ebx+1]
    mov [rbp+CBSlot.pos],r14d
    mov [rbp+CBSlot.last_tok],r15d
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx+r14*4],r15d
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .solo_finish
    cmp r14d,Q4_MAX_TOTAL
    jae .solo_finish

    ; If k == MTP_K, populate blk.40 KV at (old_pos + MTP_K - 1) = (new_pos - 2)
    cmp ebx,MTP_K
    jne .solo_skip_kv3
    push rbx
    mov edi,[batch_toks + MTP_K*4]
    lea esi,[r14d - 2]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    xor ecx,ecx
    call qwen4_mtp_step
    pop rbx
.solo_skip_kv3:
    ; Save ACT_H_TRUNK[k] -> slot.h_mtp_va (32 KiB)
    mov rdi,[rbp+CBSlot.h_mtp_va]
    mov rsi,rbx
    shl rsi,15
    add rsi,[g_state]
    add rsi,ACT_H_TRUNK
    mov edx,Q4_HC_DIM
    call cb_copy_gpu_f32
    jmp .cb_sched_loop

.solo_finish:
    mov esi,[rbp+CBSlot.df_steps]
    test esi,esi
    jz .solo_fin_no_df
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.df_accepts]
    mov ecx,[rbp+CBSlot.df_drafted]
    call cb_emit_df
.solo_fin_no_df:
    mov esi,[rbp+CBSlot.mtp_steps]
    test esi,esi
    jz .solo_fin_no_m
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.mtp_accepts]
    call cb_emit_mtp
.solo_fin_no_m:
    mov esi,[rbp+CBSlot.emitted]
    mov dword [cb_ring_owner],-1
    call cb_finish_slot
    jmp .cb_sched_loop

    ; --- Pass 3: Parallel Multi-Slot Decode (up to 8 slots per fused B=4/B=8 pass!) ---
.do_parallel_cb:
    ; Flush any slot residing in g_state MTP ring back to its home_state_va (non-multi-DF2 mode)
    cmp dword [g_df_cb_multi],0
    jne .cb_skip_flush
    call cb_flush_ring_owner
.cb_skip_flush:

    xor r12d,r12d               ; batch_n = 0..8
    mov dword [g_samp_active],0
    mov r13d,[cb_dec_rr]        ; starting slot index
    xor r14d,r14d               ; scanned count 0..Q4_MAX_SLOTS-1
.pick_lp:
    cmp r14d,Q4_MAX_SLOTS
    jae .pick_done
    cmp r12d,8
    jae .pick_done
    mov ecx,r13d
    inc r13d
    cmp r13d,Q4_MAX_SLOTS
    jb .rr_ok
    xor r13d,r13d
.rr_ok:
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .pick_next
    ; In multi-ring DFlash2 mode with N >= 2, keep DF2-eligible slots out of plain CB so their KV rings stay synced
    cmp dword [g_df_cb_multi],0
    je .pick_take
    cmp dword [cb_active],2
    jb .pick_take
    cmp dword [rbp+CBSlot.df_valid],1
    jne .pick_take
    mov eax,[rbp+CBSlot.pos]
    add eax,4
    cmp eax,Q4_MAX_SEQ
    ja .pick_take
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jae .pick_next
.pick_take:

    mov [cb_batch_slots + r12*4],ecx
    mov eax,[rbp+CBSlot.last_tok]
    mov [cb_batch_toks + r12*4],eax
    mov eax,[rbp+CBSlot.pos]
    mov [cb_batch_pos + r12*4],eax
    mov rax,[rbp+CBSlot.hist_ptr]
    mov [cb_batch_hist + r12*8],rax
    mov rax,[rbp+CBSlot.cur_state_va]
    mov [cb_batch_state + r12*8],rax
    mov rax,[rbp+CBSlot.kv_or_ctx_va]
    mov [cb_batch_ctx + r12*8],rax
    cmp dword [rbp+CBSlot.temp],0
    je .pick_no_samp
    mov dword [g_samp_active],1
.pick_no_samp:
%ifndef QSA_CTX
    mov rax,[rbp+CBSlot.kv_v_va]
    mov [cb_batch_kv_v + r12*8],rax
%endif
    inc r12d
.pick_next:
    inc r14d
    jmp .pick_lp
.pick_done:
    mov [cb_dec_rr],r13d
    test r12d,r12d
    jz .cb_sched_loop
    mov [cb_batch_n],r12d

    ; Run ONE fused B=4 (1..4) or B=8 (5..8) GPU forward pass for all r12d active slots!
    call qwen4_forward_cb

    ; Emit tokens & advance state for each slot in the batch
    xor r12d,r12d
.cb_post_lp:
    cmp r12d,[cb_batch_n]
    jae .cb_sched_loop
    mov ecx,[cb_batch_slots + r12*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [g_samp_active],0
    je .cb_tok_greedy
    cmp dword [rbp+CBSlot.temp],0
    je .cb_tok_mixed_am
    mov edi,r12d
    call samp_sample_row
    mov r15d,eax
    jmp .cb_tok_got
.cb_tok_mixed_am:
    mov edi,r12d
    call samp_argmax_row
    mov r15d,eax
    jmp .cb_tok_got
.cb_tok_greedy:
    mov r8,[g_arena]
    mov r15d,[r8 + KSLOT_HOST_ARGMAX + r12*4]
.cb_tok_got:

    inc dword [rbp+CBSlot.pos]
    mov dword [rbp+CBSlot.df_valid],0
    mov dword [rbp+CBSlot.mtp_valid],0
    cmp r15d,Q4_EOS_ID
    je .cb_slot_done
    cmp r15d,[g_tok_im_end]
    je .cb_slot_done
    cmp r15d,Q4_PLE_EOS_ID
    je .cb_slot_done

    mov edi,[rbp+CBSlot.req_id]
    mov esi,r15d
    call cb_emit_tok
    inc dword [rbp+CBSlot.emitted]
    mov [rbp+CBSlot.last_tok],r15d
    mov eax,[rbp+CBSlot.pos]
    mov rdx,[rbp+CBSlot.hist_ptr]
    mov [rdx+rax*4],r15d

    mov ecx,[rbp+CBSlot.emitted]
    cmp ecx,[rbp+CBSlot.max_new]
    jae .cb_slot_done
    cmp eax,Q4_MAX_TOTAL
    jae .cb_slot_done
    jmp .cb_post_next

.cb_slot_done:
    mov esi,[rbp+CBSlot.df_steps]
    test esi,esi
    jz .cb_fin_no_df
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.df_accepts]
    mov ecx,[rbp+CBSlot.df_drafted]
    call cb_emit_df
.cb_fin_no_df:
    mov esi,[rbp+CBSlot.mtp_steps]
    test esi,esi
    jz .cb_fin_no_m
    mov edi,[rbp+CBSlot.req_id]
    mov edx,[rbp+CBSlot.mtp_accepts]
    call cb_emit_mtp
.cb_fin_no_m:
    mov esi,[rbp+CBSlot.emitted]
    call cb_finish_slot
.cb_post_next:
    inc r12d
    jmp .cb_post_lp

.cb_exit:
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
%endif

%ifdef SERVE_STDIN
; ----------------------------------------------------------------------------
; gfx1151 port, serve build. Request on stdin after "READY": u32 n_prompt, u32 max_new, then n_prompt u32 token
; ids (little-endian). Limits: n_prompt >= 1, max_new >= 1, n_prompt + max_new <= SERVE_MAX_TOTAL (the KV and
; history buffers hold Q4_MAX_SEQ positions; one MTP verify step writes MTP_K + 1 positions ahead). Every id
; must be below Q4_N_VOCAB. Output: one line "T:<16 hex digits>" per emitted token, then the stats lines.
; A request outside the limits ends the process with QWEN4-KFD FAIL code=0xE031 (header) or 0xE032 (id).
; ----------------------------------------------------------------------------
%define SERVE_MAX_TOTAL Q4_MAX_TOTAL

; read_full(rdi = buf, esi = bytes): read exactly that many bytes from fd 0, else fatal 0xE030.
read_full:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,esi
.lp:
    test r12d,r12d
    jz .ok
    xor edi,edi
    mov rsi,rbx
    mov edx,r12d
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .lp
    test rax,rax
    jle .fail
    add rbx,rax
    sub r12d,eax
    jmp .lp
.ok:
    pop r12
    pop rbx
    ret
.fail:
    mov rdi,0xE030
    jmp fatal

; read_hdr_or_eof() -> eax = 1 with srv_hdr filled, or 0 on EOF before the first header byte.
; EOF inside the header is fatal 0xE030 (read_full).
read_hdr_or_eof:
.lp:
    xor edi,edi
    lea rsi,[srv_hdr]
    mov edx,8
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .lp
    test rax,rax
    jz .eof
    js .fail
    cmp eax,8
    je .ok
    lea rdi,[srv_hdr+rax]
    mov esi,8
    sub esi,eax
    call read_full
.ok:
    mov eax,1
    ret
.eof:
    xor eax,eax
    ret
.fail:
    mov rdi,0xE030
    jmp fatal

; serve_print_tok(edi = token id): "T:<hex64>\n"
serve_print_tok:
    push rbx
    mov ebx,edi
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,ebx
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rbx
    ret
%define EMIT_TOK serve_print_tok
%else
%define EMIT_TOK tok_print
%endif

; parse_u32(rdi = decimal string) -> eax; fatal 0xE033 unless 1 <= value <= 0x7FFFFFFF with digits only
parse_u32:
    xor eax,eax
    xor ecx,ecx
.lp:
    movzx edx,byte [rdi+rcx]
    test edx,edx
    jz .end
    sub edx,'0'
    cmp edx,9
    ja .bad
    imul rax,rax,10
    add rax,rdx
    cmp rax,0x7FFFFFFF
    ja .bad
    inc ecx
    cmp ecx,10
    ja .bad
    jmp .lp
.end:
    test ecx,ecx
    jz .bad
    test eax,eax
    jz .bad
    ret
.bad:
    mov rdi,0xE033
    jmp fatal

; read_prompt_file(rdi = path) -> rax = NUL-terminated prompt text in prompt_buf
; Fatal 0xE035 if the file cannot be read or is PROMPT_FILE_MAX bytes or longer.
read_prompt_file:
    push rbx
    push r12
    mov rsi,rdi
    mov edi,-100                ; AT_FDCWD
    xor edx,edx                 ; O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .bad
    mov ebx,eax                 ; fd
    xor r12d,r12d               ; bytes read
.rd:
    mov edi,ebx
    lea rsi,[prompt_buf+r12]
    mov edx,PROMPT_FILE_MAX
    sub edx,r12d                ; room, including one byte that must stay unused
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .rd
    test rax,rax
    js .bad
    jz .eof
    add r12,rax
    cmp r12,PROMPT_FILE_MAX
    jae .bad                    ; no room left for the terminator: too long
    jmp .rd
.eof:
    mov byte [prompt_buf+r12],0
    mov edi,ebx
    mov eax,SYS_close
    syscall
    lea rax,[prompt_buf]
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xE035
    jmp fatal
%include "model_paths.inc"
%include "dflash2_qwen4.asm"
%include "sampling_qwen4.asm"

; ============================================================================
; _start
; ============================================================================
_start:
    mov dword [g_max_new],80     ; upstream's default output length
    lea rdi,[m_banner]
    call kfd_print_str

    ; CLI: [--model-dir <dir>] [--dflash2 [<dir>] | --no-dflash2] [prompt | @path] [max_new]
    ;   prompt: the prompt text, or @path to read it from a file (argv strings stop at 128 KiB)
    ;   max_new: most new tokens (default 80). Both are bounded below (Q4_MAX_TOTAL).
    ;   --dflash2 [<dir>]: opt in to the GPU DFlash-2 drafter (the default is MTP=3). The next argument is
    ;     <dir> only if it names an existing directory; anything else is left as the prompt and the files
    ;     come from <model-dir>/qwen4-dflash2/. PLASM_DFLASH2=1 also opts in; --no-dflash2 and
    ;     PLASM_DFLASH2=0 switch it off (dflash2_qwen4.asm).
    lea r12,[def_prompt]
    xor ebx,ebx                 ; positional arg count
    mov r13,[rsp]               ; argc
    lea rax,[rsp + 16 + r13*8]  ; envp = &argv[argc + 1], read by df_check_env
    mov [g_df_envp],rax
    mov dword [g_wmma_i8],0
    mov dword [g_kv8],0
    mov dword [g_tf_n],0
    mov qword [g_kld_dump_path],0
    mov r14,rax
    xor r15d,r15d               ; 1 once explicit PLASM_WMMA_I8=0/1/2 is seen
.env_i8_lp:
    mov rdi,[r14]
    test rdi,rdi
    jz .env_i8_done
    lea rsi,[s_env_wmma_1]
    call mp_str_eq
    test eax,eax
    jz .env_i8_chk2
    mov dword [g_wmma_i8],1
    mov r15d,1
    jmp .env_i8_next
.env_i8_chk2:
    mov rdi,[r14]
    lea rsi,[s_env_wmma_2]
    call mp_str_eq
    test eax,eax
    jz .env_i8_chk_dec
    mov dword [g_wmma_i8],2
    mov r15d,1
    jmp .env_i8_next
.env_i8_chk_dec:
    mov rdi,[r14]
    lea rsi,[s_env_wmma_dec]
    call mp_str_eq
    test eax,eax
    jz .env_i8_chk0
    test r15d,r15d
    jnz .env_i8_next
    mov dword [g_wmma_i8],2
    jmp .env_i8_next
.env_i8_chk0:
    mov rdi,[r14]
    lea rsi,[s_env_wmma_0]
    call mp_str_eq
    test eax,eax
    jz .env_kv8_chk1
    mov dword [g_wmma_i8],0
    mov r15d,1
    jmp .env_i8_next
.env_kv8_chk1:
    mov rdi,[r14]
    lea rsi,[s_env_kv8_1]
    call mp_str_eq
    test eax,eax
    jz .env_kv8_chk0
    mov dword [g_kv8],1
    jmp .env_i8_next
.env_kv8_chk0:
    mov rdi,[r14]
    lea rsi,[s_env_kv8_0]
    call mp_str_eq
    test eax,eax
    jz .env_kld_chk
    mov dword [g_kv8],0
    jmp .env_i8_next
.env_kld_chk:
    mov rdi,[r14]
    lea rsi,[s_env_kld_pfx]
    xor ecx,ecx
.env_kld_cmp:
    mov al,[rsi+rcx]
    test al,al
    jz .env_kld_hit
    cmp al,[rdi+rcx]
    jne .env_i8_next
    inc ecx
    jmp .env_kld_cmp
.env_kld_hit:
    lea rax,[rdi+rcx]
    cmp byte [rax],0
    je .env_i8_next
    mov [g_kld_dump_path],rax
.env_i8_next:
    add r14,8
    jmp .env_i8_lp
.env_i8_done:
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jnz .arg_mdir
    mov rdi,r15
    lea rsi,[s_opt_dflash2]
    call mp_str_eq
    test eax,eax
    jnz .arg_dflash2
    mov rdi,r15
    lea rsi,[s_opt_wmma_i8]
    call mp_str_eq
    test eax,eax
    jnz .arg_wmma_i8
    mov rdi,r15
    lea rsi,[s_opt_wmma_i8_dec]
    call mp_str_eq
    test eax,eax
    jnz .arg_wmma_i8_dec
    mov rdi,r15
    lea rsi,[s_opt_kv8]
    call mp_str_eq
    test eax,eax
    jnz .arg_kv8
    mov rdi,r15
    lea rsi,[s_opt_tf]
    call mp_str_eq
    test eax,eax
    jnz .arg_tf
    mov rdi,r15
    lea rsi,[s_opt_nodf]
    call mp_str_eq
    test eax,eax
    jz .arg_pos
    mov dword [g_df_disabled],1
    jmp .arg_next
.arg_wmma_i8:
    mov dword [g_wmma_i8],1
    jmp .arg_next
.arg_wmma_i8_dec:
    mov dword [g_wmma_i8],2
    jmp .arg_next
.arg_kv8:
    mov dword [g_kv8],1
    jmp .arg_next
.arg_tf:
    inc r14
    cmp r14,r13
    jae .args_done
    mov rdi,[rsp + 8 + r14*8]
    call parse_u32
    mov [g_tf_n],eax
    jmp .arg_next
.arg_dflash2:
    ; argv[i + 1] is <dir> only if it is not another option and names an existing directory
    mov dword [g_df_requested],1
    lea rax,[r14+1]
    cmp rax,r13
    jae .arg_next
    mov rsi,[rsp + 16 + r14*8]  ; argv[i + 1]
    cmp word [rsi],'--'
    je .arg_next
    mov edi,AT_FDCWD
    mov edx,0x210000            ; O_PATH | O_DIRECTORY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .arg_next                ; not a directory: a positional argument
    mov edi,eax
    mov eax,SYS_close
    syscall
    inc r14
    mov rax,[rsp + 8 + r14*8]
    mov [g_df_dir_override],rax
    jmp .arg_next
.arg_mdir:
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_pos:
    test ebx,ebx
    jnz .arg_max
    mov r12,r15                 ; 1st positional: prompt
    inc ebx
    jmp .arg_next
.arg_max:
    cmp ebx,1
    jne .arg_next
    mov rdi,r15                 ; 2nd positional: max_new
    call parse_u32
    mov [g_max_new],eax
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:
    cmp byte [r12],'@'
    jne .no_file
    lea rdi,[r12+1]
    call read_prompt_file
    mov r12,rax
.no_file:
%ifdef QSA_LEGACY_DENSE
    mov dword [g_kv8],0         ; the legacy QK writer and dense attention both require F32 K/V
%endif
%ifndef SERVE_CB
%ifndef SERVE_STDIN
    cmp dword [g_wmma_i8],0
    je .no_i8_banner
    lea rdi,[m_wmma_i8_on]
    cmp dword [g_wmma_i8],2
    jne .print_i8_banner
    lea rdi,[m_wmma_i8_dec_on]
.print_i8_banner:
    call kfd_print_str
.no_i8_banner:
%ifdef QSA_CTX
    cmp dword [g_kv8],0
    je .no_kv8_banner
    lea rdi,[m_kv8_on]
    call kfd_print_str
.no_kv8_banner:
%endif
%endif
%endif

%ifndef QSA_CTX
    mov dword [g_kv8],0
%endif

%ifdef QSA_CTX
    ; Initialize runtime QSA context store offsets: FP16/F32 default vs 8.5-bit affine KV8 (--kv8 / PLASM_KV8=1)
    cmp dword [g_kv8],0
    jne .init_ctx_kv8
    mov rax,CTX_V_OFF
    mov [g_ctx_v_off],rax
    mov rax,CTX_IK_OFF
    mov [g_ctx_ik_off],rax
    mov rax,CTX_IP_OFF
    mov [g_ctx_ip_off],rax
    mov rax,CTX_LAYER_STRIDE
    mov [g_ctx_layer_stride],rax
    mov rax,CTX_SCORES_OFF
    mov [g_ctx_scores_off],rax
    mov rax,CTX_TOTAL
    mov [g_ctx_total],rax
    jmp .init_ctx_done
.init_ctx_kv8:
    mov rax,CTX_KV8_V_OFF
    mov [g_ctx_v_off],rax
    mov rax,CTX_KV8_IK_OFF
    mov [g_ctx_ik_off],rax
    mov rax,CTX_KV8_IP_OFF
    mov [g_ctx_ip_off],rax
    mov rax,CTX_KV8_LAYER_STRIDE
    mov [g_ctx_layer_stride],rax
    mov rax,CTX_KV8_SCORES_OFF
    mov [g_ctx_scores_off],rax
    mov rax,CTX_KV8_TOTAL
    mov [g_ctx_total],rax
.init_ctx_done:
%endif

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 1 MiB coherent GTT arena for kernargs & host exchange (HOST_EMB/PLE/ARGMAX)
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    ; Allocate 384 KiB cached executable VRAM for all kernel binaries
    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax

; LOAD_K slot, blob [, slot bytes = 4096]: copy a kernel blob into its code slot and record the slot for
; KSLOT_CHECK.
%assign KS_N 0
%macro LOAD_K 2-3 4096
    %if %2_SZ > %3
        %error "kernel binary exceeds its KSLOT size"
    %endif
%assign KS_AT%[KS_N] (%1)
%xdefine KS_BLOB%[KS_N] %2
%assign KS_N KS_N + 1
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

; KSLOT_CHECK, after the last LOAD_K: a code slot ends where the next loaded slot (or the code arena) starts.
; Two blobs loaded at the same offset stop the assembly with %error. A blob larger than its slot stops it
; with "label `bk_..._SZ' inconsistently redefined": KS_FIT redefines bk_..._SZ as its size, plus 1 if the
; blob does not fit, so the check names the blob and adds no symbol and no byte.
%macro KS_FIT 3                 ; blob, slot, slot end
[warning push]
[warning -label-redef]
%1_SZ equ (%1_end - %1) + ((%1_end - %1) > ((%3) - (%2)))
[warning pop]
%endmacro
%macro KSLOT_CHECK 0
%assign %%i 0
%rep KS_N
%assign %%end KSLOT_CODE_SIZE
%assign %%j 0
%rep KS_N
%if %%j != %%i && KS_AT%[%%j] == KS_AT%[%%i]
%if %%j > %%i
%defstr %%a KS_BLOB%[%%i]
%defstr %%b KS_BLOB%[%%j]
%error code slot conflict: %%a and %%b both load at %hex(KS_AT%[%%i])
%endif
%elif KS_AT%[%%j] > KS_AT%[%%i] && KS_AT%[%%j] < %%end
%assign %%end KS_AT%[%%j]
%endif
%assign %%j %%j + 1
%endrep
%if KS_AT%[%%i] >= KSLOT_CODE_SIZE
%defstr %%a KS_BLOB%[%%i]
%error %%a loads at %hex(KS_AT%[%%i]), outside the code arena (KSLOT_CODE_SIZE %hex(KSLOT_CODE_SIZE))
%endif
    KS_FIT KS_BLOB%[%%i], KS_AT%[%%i], %%end
%assign %%i %%i + 1
%endrep
%endmacro

    LOAD_K KSLOT_GEMV_Q8,      bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,     bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,    bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,     bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,      bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,      bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,      bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,    bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,      bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,   bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,   bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,     bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD, bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,   bk_conv4_silu
    LOAD_K KSLOT_DELTA128,     bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE, bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,     bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,   bk_moe_router
    LOAD_K KSLOT_SWIGLU,       bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,   bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,    bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,    bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,    bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,     bk_zero_f32
    LOAD_K KSLOT_INIT_HC,      bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,   bk_quant_q8_1
    LOAD_K KSLOT_MTP_PACK_EH,  bk_mtp_pack_eh
    LOAD_K KSLOT_COPY_F32,     bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,   bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,  bk_delta128_b4,  12288
    LOAD_K KSLOT_CONV4_SILU_B4, bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,    bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM, bk_hc_comb_norm, 8192
    LOAD_K KSLOT_MOE_GU_Q4K,   bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,   bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS, bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4, bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4, bk_moe_dedup_b4, 2048
    LOAD_K KSLOT_MOE_DN_Q5K,   bk_moe_dn_q5k,   3072
    LOAD_K KSLOT_MOE_DN_Q6K,   bk_moe_dn_q6k,   3072
    LOAD_K KSLOT_HC_UP_MIX_B4, bk_hc_up_mix
    LOAD_K KSLOT_RTR_DEDUP_B4, bk_rtr_dedup
    LOAD_K KSLOT_GEMV_Q4_0_B6, bk_gemv_q4_0_b6
    LOAD_K KSLOT_GEMV_Q8_B6,   bk_gemv_q8_b6
    LOAD_K KSLOT_CONV4_SILU_B6, bk_conv4_b6
    LOAD_K KSLOT_DELTA128_B6,  bk_delta128_b6,  16384
    LOAD_K KSLOT_MOE_DEDUP_B6, bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128,  bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST, bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8, bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_r128
    LOAD_K KSLOT_LMHEAD_B1_R128,   bk_lmhead_b1_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS,  bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128,  bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128,  bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128,  bk_moe_dn_q6k_b128
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST,  bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GQA_GATE_FAST,    bk_gqa_gate_fast
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192
    LOAD_K KSLOT_DELTA128_CB,      bk_delta128_cb,      8192
    LOAD_K KSLOT_GEMV_Q4_0_B8_FAST,bk_gemv_q4_0_b8_fast
    LOAD_K KSLOT_GEMV_Q4_0_B8,     bk_gemv_q4_0_b8
    LOAD_K KSLOT_GEMV_Q4_0_B8_K512,bk_gemv_q4_0_b8_k512
    LOAD_K KSLOT_GEMV_Q8_B8_FAST,  bk_gemv_q8_b8_fast
    LOAD_K KSLOT_GEMV_Q8_B8_K256,  bk_gemv_q8_b8_k256,  8192
    LOAD_K KSLOT_GEMV_Q8_B8_K8192, bk_gemv_q8_b8_k8192
    LOAD_K KSLOT_HC_UP_MIX_B8,     bk_hc_up_mix_b8,     8192
    LOAD_K KSLOT_GEMV_BF16_B8,     bk_gemv_bf16_b8
    LOAD_K KSLOT_GEMV_BF16_B8_FAST,bk_gemv_bf16_b8_fast
    LOAD_K KSLOT_GEMV_F32_B8,      bk_gemv_f32_b8
    LOAD_K KSLOT_SHEXP_GU_Q4_0_B8, bk_shexp_gu_q4_0_b8, 8192
    LOAD_K KSLOT_RTR_DEDUP_B8,     bk_rtr_dedup_b8,     16384
    LOAD_K KSLOT_MOE_GU_Q4K_B8_SR, bk_moe_gu_q4k_b8_sr, 16384
    LOAD_K KSLOT_MOE_GU_Q5K_B8_SR, bk_moe_gu_q5k_b8_sr, 16384
    LOAD_K KSLOT_MOE_GU_IQ4XS_B8_SR,bk_moe_gu_iq4xs_b8_sr,16384
    LOAD_K KSLOT_MOE_DN_Q5K_B8_PIPE,bk_moe_dn_q5k_b8_pipe,8192
    LOAD_K KSLOT_MOE_DN_Q6K_B8_PIPE,bk_moe_dn_q6k_b8_pipe,8192
    LOAD_K KSLOT_LMHEAD_B8_R128,   bk_lmhead_b8_r128,   8192
    LOAD_K KSLOT_HEAD_SCREEN_2BIT, bk_head_screen_2bit, 8192
    LOAD_K KSLOT_HEAD_PICK_TOPH,   bk_head_pick_toph,   8192
    LOAD_K KSLOT_HEAD_VERIFY_Q4,   bk_head_verify_q4,   8192
    LOAD_K KSLOT_HEAD_VERIFY_TOP16,bk_head_verify_top16,8192
    LOAD_K KSLOT_CONV4_SILU_B8,    bk_conv4_b8,         8192
    LOAD_K KSLOT_PLE_CONV_ADD_B8,  bk_ple_conv_b8,      8192
    LOAD_K KSLOT_DELTA128_B8_FAST, bk_delta128_b8_fast, 16384
    LOAD_K DF_KSLOT_QUANT_Q8,      bk_df_q8,            8192
    LOAD_K DF_KSLOT_SWIGLU,        bk_df_swiglu,        8192
    LOAD_K DF_KSLOT_RMSNORM,       bk_df_rms,           8192
    LOAD_K DF_KSLOT_DYN_CONV,      bk_df_conv,          8192
    LOAD_K DF_KSLOT_QK_ROPE,       bk_df_qkr,           8192
    LOAD_K DF_KSLOT_CAUSAL_GQA,    bk_df_gqa,           8192
    LOAD_K DF_KSLOT_GEMV_Q8_B8,    bk_df_gq8,           8192
    LOAD_K DF_KSLOT_GEMV_Q4_B8,    bk_df_gq4,           8192
    LOAD_K DF_KSLOT_TOPK16_S1,     bk_df_topk1,         8192
    LOAD_K DF_KSLOT_TOPK16_S2,     bk_df_topk2,         8192
    LOAD_K KSLOT_HEAD_PICK_4X64,   bk_head_pick_4x64,   8192
    LOAD_K KSLOT_DF_Q8_WMMA_I8,    bk_df_q8_wmma_i8,    4096
    LOAD_K KSLOT_Q4_0_WMMA_B16_I8, bk_q4_0_wmma_b16_i8, 4096
    LOAD_K KSLOT_HEAD_SCREEN_2BIT_I8, bk_head_screen_2bit_i8, 8192

%ifdef QSA_CTX
; QSA blobs: each must fit its 8 KiB slot (checked at load: fatal 0xE043; KSLOT_CHECK also checks the map
; at assembly time). Same instructions as before KSLOT_CHECK, so the QSA_CTX builds of other targets
; (gfx1100) keep their bytes.
%macro LOAD_QSA 2
%assign KS_AT%[KS_N] (%1)
%xdefine KS_BLOB%[KS_N] %2
%assign KS_N KS_N + 1
    mov ecx,%2_SZ
    cmp ecx,KSLOT_QSA_SLOT_SIZE
    ja .e_slot
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    rep movsb
%endmacro
    LOAD_QSA KSLOT_QSA_QK_ROPE,    bk_qsa_qk_rope
    LOAD_QSA KSLOT_QSA_QK_ROPE_KV8,bk_qsa_qk_rope_kv8
    LOAD_QSA KSLOT_QSA_IPREP,      bk_qsa_iprep
    LOAD_QSA KSLOT_QSA_SCORE,      bk_qsa_score
    LOAD_QSA KSLOT_QSA_TOPK,       bk_qsa_topk
    LOAD_QSA KSLOT_QSA_ATTN,       bk_qsa_attn
    LOAD_QSA KSLOT_QSA_ATTN_KV8,   bk_qsa_attn_kv8
    LOAD_QSA KSLOT_QSA_COMBINE,    bk_qsa_combine
    LOAD_QSA KSLOT_QSA_ATTN_PF,    bk_qsa_attn_pf
    LOAD_QSA KSLOT_QSA_ATTN_PF_KV8,bk_qsa_attn_pf_kv8
    LOAD_K KSLOT_QSA_ATTN_PF_I8,   bk_qsa_attn_pf_i8,   16384
    LOAD_K KSLOT_QSA_ATTN_PF_I8_KV8,bk_qsa_attn_pf_i8_kv8, 16384
    LOAD_QSA KSLOT_QSA_PACK_W2BIT, bk_qsa_pack_w2bit
    LOAD_QSA KSLOT_QSA_SAMP_TOPK,  bk_qsa_samp_topk
%elif SAMP_TOPK
    LOAD_K KSLOT_QSA_SAMP_TOPK, bk_qsa_samp_topk, KSLOT_QSA_SLOT_SIZE
%endif
%ifdef GFX1151_DEC
    LOAD_K KSLOT_DEC_ROUTER_DEDUP, bk_dec_router_dedup, KSLOT_DEC_SLOT_SIZE
%endif
%ifdef LMH_SCREEN
    LOAD_K KSLOT_LMH_SCREEN_B1, bk_lmh_screen_b1, 8192
    LOAD_K KSLOT_LMH_PICK,      bk_lmh_pick
%endif
    KSLOT_CHECK

    ; Allocate 512 MiB VRAM state + activation + 5-slot checkpoint ring
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    lea rdx,[tok_hist]
    mov [g_tok_hist_ptr],rdx
%ifndef QSA_CTX
    lea rdx,[rax+ST_KV_K]
    mov [g_kv_k_cur],rdx
    lea rdx,[rax+ST_KV_V]
    mov [g_kv_v_cur],rdx
%endif

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq
%ifdef LMH_SCREEN
    mov rdi,[g_state]
    add rdi,ACT_LMH_SYNC        ; screen workgroup counter starts at 0 (the last workgroup resets it)
    xor eax,eax
    mov ecx,8
    rep stosd
%endif

%ifdef SERVE_CB
    ; Zero activation scratch region (ACT_RES_HC .. ACT_ARGMAX_OUT) so dummy B=4 rows are clean 0.0f
    mov rdi,[g_state]
    add rdi,ACT_RES_HC
    xor eax,eax
    mov rcx,((ACT_ARGMAX_OUT - ACT_RES_HC + 64) / 8)
    rep stosq

    ; Allocate per-slot saved h_mtp buffer (Q4_MAX_SLOTS * 32 KiB)
    mov rdi,(Q4_MAX_SLOTS * Q4_HC_DIM * 4)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_cb_h_mtp_bo],rax

    ; Allocate per-slot 64 MiB GDN+Conv+PLE home buffers & per-slot KV / QSA context stores
    xor r12d,r12d
    lea r13,[cb_slots]
.cb_init_sl:
    cmp r12d,Q4_MAX_SLOTS
    jae .cb_init_done
    mov dword [r13+CBSlot.state],SLOT_FREE
    mov rax,r12
    imul rax,rax,(Q4_MAX_SEQ * 4)
    lea rdx,[cb_tok_hist]
    add rdx,rax
    mov [r13+CBSlot.hist_ptr],rdx

    mov rax,r12
    shl rax,15                  ; s * 32768
    add rax,[g_cb_h_mtp_bo]
    mov [r13+CBSlot.h_mtp_va],rax

    mov rdi,ST_SLOT_STRIDE
%ifdef CB_PREFIX_CACHE
    add rdi,ST_SLOT_STRIDE
%endif
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [r13+CBSlot.home_state_va],rax
    mov [r13+CBSlot.cur_state_va],rax

%ifdef QSA_CTX
    ; Allocate one contiguous context store per CB slot (chunked at 1 GiB; runtime [g_ctx_total])
    mov r14,[g_ctx_total]
    xor r15d,r15d
.cb_ctx_alloc:
    mov rdi,CTX_CHUNK
    cmp r14,rdi
    cmovb rdi,r14
    push rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    pop rdi
    test rax,rax
    jz .e_cb_ctx_oom
    test r15,r15
    jnz .cb_ctx_chk
    mov [r13+CBSlot.kv_or_ctx_va],rax
    test r12d,r12d
    jnz .cb_ctx_not0
    mov [g_ctx],rax
.cb_ctx_not0:
    mov r15,rax
.cb_ctx_chk:
    cmp rax,r15
    jne .e_ctx
    add r15,rdi
    sub r14,rdi
    jnz .cb_ctx_alloc
%else
    ; Allocate one 88 MiB dense KV cache (44 MiB K + 44 MiB V) per CB slot
    mov rdi,CB_KV_SLOT_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [r13+CBSlot.kv_or_ctx_va],rax
    add rax,CB_KV_HALF_BYTES
    mov [r13+CBSlot.kv_v_va],rax
%endif
    add r13,CBSlot_size
    inc r12d
    jmp .cb_init_sl
.cb_init_done:
%else
%ifdef QSA_CTX
    ; Context store g_ctx (qwen4_ctx.inc): K/V + indexer keys of 11 layers for Q4_MAX_SEQ positions and the
    ; score scratch, as contiguous 1 GiB BOs (the last one smaller). Every read is of a written position,
    ; so it is not cleared. Fatal 0xE040 if the VA range is not contiguous.
    mov r14,[g_ctx_total]       ; bytes left (CTX_TOTAL FP16 or CTX_KV8_TOTAL KV8)
    xor r15d,r15d               ; expected next VA (0 = first chunk)
.ctx_alloc:
    mov rdi,CTX_CHUNK
    cmp r14,rdi
    cmovb rdi,r14
    push rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    pop rdi
    test rax,rax
    jz .e_alloc
    test r15,r15
    jnz .ctx_chk
    mov [g_ctx],rax
    mov r15,rax
.ctx_chk:
    cmp rax,r15
    jne .e_ctx
    add r15,rdi
    sub r14,rdi
    jnz .ctx_alloc
%endif
%endif

    ; Load both GGUF shards (uploads 21.7 GiB to VRAM + mmaps 11.5 GiB Shard 2)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

%ifdef PF_CHUNK
    ; Queue-start rule: every long-lived allocation (the prefill's buffers too) before the first GPU use
    call qwen4_prefill_alloc
%endif
%ifdef QSA_CTX
    ; Allocate 135.1 MB 2-bit Lloyd-Max head_screen shadow before first GPU use (non-fatal fallback if OOM)
    mov rdi,LM_W2BIT_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    mov [g_lm_w2bit],rax
%endif
    ; Optional GPU DFlash2 allocation & weight load (MUST run before first kfd_sync!)
    call df_try_init
    call df_post_model_init
%ifdef SERVE_CB
    ; Populate 64 MiB state buffer pool (0..6 g_state, 7..8 extra, 9..9+N-1 slot homes) and per-slot DF2 KV rings
    cmp dword [g_df_enabled],0
    je .cb_df_pool_done
    xor ecx,ecx
.cb_pool_r0:
    cmp ecx,ST_N_SLOTS
    jae .cb_pool_r1
    mov rax,rcx
    shl rax,26
    add rax,[g_state]
    mov [cb_pool_va + rcx*8],rax
    inc ecx
    jmp .cb_pool_r0
.cb_pool_r1:
    mov rax,[g_df_extra_slots]
    mov [cb_pool_va + ST_N_SLOTS*8],rax
    add rax,ST_SLOT_STRIDE
    mov [cb_pool_va + (ST_N_SLOTS+1)*8],rax
    xor ecx,ecx
    lea r13,[cb_slots]
.cb_pool_hm:
    cmp ecx,Q4_MAX_SLOTS
    jae .cb_df_pool_done
    mov rax,[r13+CBSlot.home_state_va]
    mov [cb_pool_va + (ST_N_SLOTS+2)*8 + rcx*8],rax
    test ecx,ecx
    jz .cb_ring_s0
    cmp dword [g_df_cb_multi],0
    je .cb_ring_s0
    lea eax,[ecx-1]
    imul rax,rax,DF_RING_SLOT_BYTES
    add rax,[g_df_cb_rings]
    mov [r13+CBSlot.df_k_ring_va],rax
    jmp .cb_ring_next
.cb_ring_s0:
    mov rax,[g_df_state]
    add rax,DF_ST_K_RING
    mov [r13+CBSlot.df_k_ring_va],rax
.cb_ring_next:
    add r13,CBSlot_size
    inc ecx
    jmp .cb_pool_hm
.cb_df_pool_done:
%endif
    ; First GPU use: the shim creates the compute queue now (after all allocations and uploads) and
    ; verifies it with one fence; a failed start exits 3 inside the shim. READY comes only after this.
    call kfd_sync
    test rax,rax
    js .e_warm
%ifdef QSA_CTX
    ; Pack Q4_0 output.weight -> 2-bit Lloyd-Max W_2bit shadow on GPU (~0.8 ms once at startup)
    cmp qword [g_lm_w2bit],0
    je .skip_pack_w2bit
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    mov rdx,[g_lm_w2bit]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],1940
    mov dword [r9+0x14],0
    ENQ KSLOT_QSA_PACK_W2BIT, (1940 * 32 * 16 * 128), 128, 0, 1
    call kfd_sync
    test rax,rax
    js .e_warm
.skip_pack_w2bit:
%endif

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

%ifdef SERVE_CB
    jmp run_cb_server
%endif

%ifdef SERVE_STDIN
    ; Serve build: the model is loaded once; then one request after another on stdin (persistent).
    ; "C:<hex SERVE_MAX_TOTAL>" once, then "READY" before every request. EOF at a request boundary = exit 0.
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,SERVE_MAX_TOTAL
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
.srv_next:
    lea rdi,[m_ready]
    call kfd_print_str
    call read_hdr_or_eof
    test eax,eax
    jz .srv_eof
    ; Per-request reset: GDN, conv and PLE state back to slot 0, zeroed (as at load). K/V, indexer keys,
    ; pooled keys and the MTP layer's K/V need no clearing: every read is of a position this request wrote.
    mov rax,[g_state]
    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    ; Fast GPU zero of GDN state + GDN conv + PLE conv (first 64 MiB): ~0.1 ms vs ~50 ms BAR2 rep stosq!
    mov rdi,rax
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov dword [r9+0x08],(0x04000000 / 4)
    ENQ KSLOT_ZERO_F32, (0x04000000 / 4), 256, 0, 2
    mov r13d,[srv_hdr]          ; n_prompt (zero-extends r13)
    mov eax,[srv_hdr+4]         ; max_new
    test r13d,r13d
    jz .e_req
    test eax,eax
    jz .e_req
    cmp r13d,SERVE_MAX_TOTAL
    jae .e_req
    mov ecx,SERVE_MAX_TOTAL
    sub ecx,r13d                ; room left for output
    cmp eax,ecx
    ja .e_req
    mov [g_max_new],eax
    lea rdi,[tok_hist]
    mov esi,r13d
    shl esi,2
    call read_full
    xor ecx,ecx
.srv_ids:
    cmp ecx,r13d
    jae .srv_ids_ok
    cmp dword [tok_hist+rcx*4],Q4_N_VOCAB
    jae .e_id
    inc ecx
    jmp .srv_ids
.srv_ids_ok:
    ; The queue may have idled since the model load: one empty barrier before the first dispatch.
    call kfd_sync
%else
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str

    mov rdi,r12
    lea rsi,[tok_hist]
    cmp dword [g_tf_n],0
    jne .tok_raw
    call tok_encode_chat_prompt
    jmp .tok_done
.tok_raw:
    call tok_encode_raw
.tok_done:
    mov r13,rax                 ; n_prompt
    ; Bound: 1 <= n_prompt < Q4_MAX_TOTAL; max_new clamped to the room left (fatal 0xE034 otherwise)
    test r13,r13
    jz .e_prompt
    cmp r13,Q4_MAX_TOTAL
    jae .e_prompt
    mov eax,Q4_MAX_TOTAL
    sub eax,r13d
    cmp eax,[g_max_new]
    jae .max_ok
    mov [g_max_new],eax
.max_ok:
%endif
%ifdef PRINT_IDS
    ; gfx1151 port, parity build only: print the prompt token ids ("P:" + one hex id per line).
    xor r14d,r14d
.pid_lp:
    cmp r14,r13
    jae .pid_done
    lea rdi,[m_pid]
    call kfd_print_str
    mov edi,[tok_hist+r14*4]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    inc r14d
    jmp .pid_lp
.pid_done:
%endif

    lea rdi,[m_prefill]
    call kfd_print_str

%ifndef SERVE_CB
%ifndef SERVE_STDIN
    ; --tf N + PLASM_KLD_DUMP=<path>: prefill n_prefix = n_prompt - N, then teacher-force remaining N-1 tokens
    mov eax,[g_tf_n]
    test eax,eax
    jz .no_tf_split
    cmp eax,r13d
    jae .e_prompt
    mov [g_tf_total_n],r13d
    sub r13d,eax                ; n_prefix = n_prompt - N (>= 1)
.no_tf_split:
%endif
%endif

    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    xor r14d,r14d               ; pos
%ifdef PF_CHUNK
    ; gfx1151 port, chunked prefill (prefill_qwen4.asm): PF_C prompt tokens per call; the call also
    ; writes the blk.40 KV of its positions and, on the last chunk, ACT_H_MTP and the next token.
    ; (gfx1151 prefill overlay: PF_MOE_C prompt tokens per call; the include/extern/global above already
    ; cover prefill_qwen4.inc, qwen4_prefill_chunk, g_state/g_code_vram/g_arena/g_ka_ptr/g_gdn_cur/g_conv_cur/
    ; g_ple_cur and, under PF_QSA, g_ctx.)
%ifndef PF_MOE_C
%define PF_MOE_C        PF_C
%endif
.pf_chunk_lp:
    mov esi,r13d
    sub esi,r14d                ; tokens left
    cmp esi,PF_MOE_C
    jbe .pf_chunk_n
    mov esi,PF_MOE_C
.pf_chunk_n:
    lea rdi,[tok_hist]
    mov edx,r14d                ; pos0
    mov ecx,r13d                ; n_prompt
    add r14d,esi
    call qwen4_prefill_chunk
    mov r15d,eax                ; argmax after the last prompt token (last chunk)
    cmp r14,r13
    jb .pf_chunk_lp
    jmp .pf_done
%endif
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    lea rax,[r14+1]
    xor edx,edx
    cmp rax,r13
    sete dl                     ; do_lm_head = 1 only on last prompt token
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
    ; If DFlash2 enabled, absorb every 8 tokens or at prompt end (skip blk.40 MTP!)
    cmp dword [g_df_enabled],0
    je .pf_do_mtp_b1
    mov eax,r14d
    and eax,7
    cmp eax,7
    je .pf_abs_b1
    lea rax,[r14+1]
    cmp rax,r13
    jb .pf_no_mtp
.pf_abs_b1:
    mov edi,r14d
    and edi,~7                  ; start pos of this <=8-token block
    mov esi,r14d
    sub esi,edi
    inc esi                     ; count in 1..8
    call df_absorb_n
    jmp .pf_no_mtp
.pf_do_mtp_b1:
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    mov edi,[tok_hist+rax*4]    ; next token in prompt
    mov esi,r14d                ; pos
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
    xor ecx,ecx                 ; do_lm_head = 0 (KV only!)
    call qwen4_mtp_step
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp
.pf_done:
%ifndef SERVE_CB
%ifndef SERVE_STDIN
    ; Teacher-forced full-vocab logit dump (--tf N + PLASM_KLD_DUMP=<path>)
    mov eax,[g_tf_n]
    test eax,eax
    jz .no_tf_dump
    mov rsi,[g_kld_dump_path]
    test rsi,rsi
    jz .no_tf_dump
    ; Open output file: openat(AT_FDCWD, path, O_WRONLY|O_CREAT|O_TRUNC=0x241, 0644)
    mov edi,AT_FDCWD
    mov edx,0x241
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_prompt
    mov [g_tf_fd],eax
    ; Write 16-byte MSLGT001 header: "MSLGT001" (8B), u32 rows (N), u32 vocab (Q4_N_VOCAB)
    mov dword [g_kld_hdr+0],0x474C534D  ; 'MSLG'
    mov dword [g_kld_hdr+4],0x31303054  ; 'T001'
    mov eax,[g_tf_n]
    mov [g_kld_hdr+8],eax
    mov dword [g_kld_hdr+12],Q4_N_VOCAB
    lea r12,[g_kld_hdr]
    mov r15d,16
.tf_whdr:
    mov edi,[g_tf_fd]
    mov rsi,r12
    mov edx,r15d
    mov eax,1                           ; SYS_write
    syscall
    cmp rax,-4
    je .tf_whdr
    test rax,rax
    jle .tf_werr
    add r12,rax
    sub r15d,eax
    jnz .tf_whdr
    ; Dump N rows of f32[Q4_N_VOCAB] in MSLGT001 format:
    ;   row 0 from prefill (pos = n_prefix - 1, target = tok_hist[n_prefix])
    ;   rows 1..N-1 from qwen4_forward_token(tok_hist[pos], pos, 1) (target = tok_hist[pos + 1])
    xor ebp,ebp                         ; step i = 0 .. N-1
.tf_step_lp:
    cmp ebp,[g_tf_n]
    jae .tf_step_done
    test ebp,ebp
    jz .tf_have_logits
    mov edi,[tok_hist + r14*4]
    mov esi,r14d
    mov edx,1                           ; do_lm_head = 1 (writes full ACT_LOGITS + kfd_sync)
    call qwen4_forward_token
    inc r14d
.tf_have_logits:
    ; Emit target token id line "T:<hex>\n" on stdout (only in --tf mode) for exact kld_pair.window_rows labels
    lea rdi,[m_pid]
    call kfd_print_str
    mov edi,[tok_hist + r14*4]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    ; Copy ACT_LOGITS (Q4_N_VOCAB * 4 B) from GPU BAR -> host prompt_buf via rep movsq, then write
    mov rsi,[g_state]
    add rsi,ACT_LOGITS
    lea rdi,[prompt_buf]
    mov rcx,(Q4_N_VOCAB / 2)
    rep movsq
    lea r12,[prompt_buf]
    mov r15d,(Q4_N_VOCAB * 4)
.tf_wlog:
    mov edi,[g_tf_fd]
    mov rsi,r12
    mov edx,r15d
    mov eax,1
    syscall
    cmp rax,-4
    je .tf_wlog
    test rax,rax
    jle .tf_werr
    add r12,rax
    sub r15d,eax
    jnz .tf_wlog
    inc ebp
    jmp .tf_step_lp
.tf_werr:
    mov edi,[g_tf_fd]
    mov eax,SYS_close
    syscall
    jmp .e_prompt
.tf_step_done:
    mov edi,[g_tf_fd]
    mov eax,SYS_close
    syscall
    lea rdi,[m_tf_done]
    call kfd_print_str
    xor edi,edi
    mov eax,SYS_exit
    syscall
.no_tf_dump:
%endif
%endif
%ifdef DUMP_PF_LOGITS
%ifdef PF_CHUNK
    ; A/B accuracy check (gfx1151 build option DUMP_PF_LOGITS=1, chunked prefill): the f32 logits of the first
    ; generated token (ACT_LOGITS row 0 after the prompt) to stderr, after a line "PFLOGITS <bytes>\n"
    ; (bytes = Q4_N_VOCAB * 4). Each write is repeated until complete; it stops on an error other than EINTR.
%macro PF_WRITE_ALL 0           ; write(2, rsi, rdx) until done
%%lp:
    mov eax,1
    mov edi,2
    syscall
    cmp rax,-4                  ; EINTR: retry
    je %%lp
    test rax,rax
    jle %%done                  ; error or nothing written: give up
    add rsi,rax
    sub rdx,rax
    jnz %%lp
%%done:
%endmacro
    lea rsi,[m_pflogits]
    mov edx,m_pflogits_len
    PF_WRITE_ALL
    mov rsi,[g_state]
    add rsi,ACT_LOGITS
    mov edx,PFLOGITS_BYTES
    PF_WRITE_ALL
%endif
%endif

    mov qword [mtp_steps],0
    mov qword [g_df_steps],0
    mov qword [g_df_accepts],0
    mov qword [g_df_draft_ns],0
    mov qword [g_df_verify_ns],0
    mov qword [g_df_absorb_ns],0
    mov rax,[g_state]
    add rax,ACT_H_MTP
    mov [g_h_mtp_ptr],rax

    ; Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall

    ; === Speculative Decode Loop: GPU DFlash2 (B=8) when enabled, else MTP=3 (100% Exact Greedy!) ===
    xor r12d,r12d               ; decoded count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit t_0 (already verified!)
    mov [tok_hist+r14*4],r15d
    mov [batch_toks+0],r15d
    mov edi,r15d
    call EMIT_TOK
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done

    cmp dword [g_df_enabled],0
    je .dec_mtp3
    mov eax,r14d
    add eax,[g_df_b]
    cmp eax,Q4_MAX_SEQ
    ja .dec_df_b1_tail

    ; --- GPU DFlash2 (B = g_df_b in 2..16) Speculative Step ---
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts0]
    mov eax,SYS_clock_gettime
    syscall

    mov edi,r15d
    mov esi,r14d
    call df_draft_b8

    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts1]
    mov eax,SYS_clock_gettime
    syscall

    ; Stage df_blk_toks[0..B-1] into tok_hist[r14..r14+B-1] for Layer 1 PLE n-gram lookup
    xor ecx,ecx
.df_stage_lp:
    cmp ecx,[g_df_b]
    jae .df_stage_done
    mov eax,[df_blk_toks + rcx*4]
    lea rdx,[r14+rcx]
    mov [tok_hist + rdx*4],eax
    inc ecx
    jmp .df_stage_lp
.df_stage_done:

    ; Pass 1 verify: B==4 uses true B=4 qwen4_forward_batch4; else qwen4_verify_b8(min(B,8))
    cmp dword [g_df_b],4
    je .df_ver_b4
    mov edx,[g_df_b]
    cmp edx,8
    jbe .df_ver_n1_ok
    mov edx,8
.df_ver_n1_ok:
    lea rdi,[df_blk_toks]
    mov esi,r14d
    call qwen4_verify_b8
    jmp .df_ver1_done
.df_ver_b4:
    lea rdi,[df_blk_toks]
    mov esi,r14d
    call qwen4_forward_batch4
.df_ver1_done:
    inc qword [g_df_steps]

    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts2]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[g_df_ts1+0]
    sub rax,[g_df_ts0+0]
    imul rax,rax,1000000000
    add rax,[g_df_ts1+8]
    sub rax,[g_df_ts0+8]
    add [g_df_draft_ns],rax
    mov rax,[g_df_ts2+0]
    sub rax,[g_df_ts1+0]
    imul rax,rax,1000000000
    add rax,[g_df_ts2+8]
    sub rax,[g_df_ts1+8]
    add [g_df_verify_ns],rax

    ; Count accepted draft tokens m (0 .. min(B,8)-1) in ebx
    mov ecx,[g_df_b]
    cmp ecx,8
    jbe .df_lim1_ok
    mov ecx,8
.df_lim1_ok:
    dec ecx                         ; max drafts in Pass 1 (1..7)
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.df_acc_lp:
    cmp ebx,ecx
    jae .df_acc_done
    mov eax,[r8 + rbx*4]
    cmp eax,[df_blk_toks + 4 + rbx*4]
    jne .df_acc_done
    inc ebx
    jmp .df_acc_lp
.df_acc_done:
    add [g_df_accepts],rbx

    ; Commit checkpoint m (0.000 ms O(1)!)
    cmp dword [g_df_b],4
    je .df_comm_b4
    mov eax,[g_b8_slots + rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b8_bases + rbx*8]
    jmp .df_comm_set
.df_comm_b4:
    mov eax,[g_b4_slots + rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases + rbx*8]
.df_comm_set:
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    ; Emit accepted draft tokens df_blk_toks[1..m]
    xor ecx,ecx
.df_emit_lp:
    cmp ecx,ebx
    jae .df_emit_done
    mov eax,[df_blk_toks + 4 + rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call EMIT_TOK
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done
    inc ecx
    jmp .df_emit_lp
.df_emit_done:
    mov r15d,[r8 + rbx*4]       ; bonus token
    push rbx
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts2]
    mov eax,SYS_clock_gettime
    syscall
    pop rbx
    mov edi,r14d
    lea esi,[ebx+1]
    push rbx
    call df_absorb_n
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts3]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[g_df_ts3+0]
    sub rax,[g_df_ts2+0]
    imul rax,rax,1000000000
    add rax,[g_df_ts3+8]
    sub rax,[g_df_ts2+8]
    add [g_df_absorb_ns],rax
    pop rbx
    lea r14d,[r14d+ebx+1]

    ; --- Conditional Pass 2 (ONLY when g_df_b > 8, m == 7, and bonus == df_blk_toks[8]!) ---
    cmp dword [g_df_b],8
    jbe .dec_lp
    cmp ebx,7
    jne .dec_lp
    cmp r15d,[df_blk_toks + 8*4]
    jne .dec_lp
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit bonus (= df_blk_toks[8]) and count as accepted draft token #8!
    mov edi,r15d
    call EMIT_TOK
    inc r12d
    inc qword [g_df_accepts]
    cmp r12d,[g_max_new]
    jae .dec_done

    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts1]
    mov eax,SYS_clock_gettime
    syscall

    lea rdi,[df_blk_toks + 8*4]
    mov esi,r14d
    mov edx,[g_df_b]
    sub edx,8                       ; n_hi in 1..8
    call qwen4_verify_b8

    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts2]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[g_df_ts2+0]
    sub rax,[g_df_ts1+0]
    imul rax,rax,1000000000
    add rax,[g_df_ts2+8]
    sub rax,[g_df_ts1+8]
    add [g_df_verify_ns],rax

    ; Count extra accepted draft tokens m2 (0 .. n_hi - 1) in ebx
    mov ecx,[g_df_b]
    sub ecx,9                       ; n_hi - 1 (0..7)
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.df_acc2_lp:
    cmp ebx,ecx
    jae .df_acc2_done
    mov eax,[r8 + rbx*4]
    cmp eax,[df_blk_toks + 36 + rbx*4]
    jne .df_acc2_done
    inc ebx
    jmp .df_acc2_lp
.df_acc2_done:
    add [g_df_accepts],rbx

    mov eax,[g_b8_slots + rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b8_bases + rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    xor ecx,ecx
.df_emit2_lp:
    cmp ecx,ebx
    jae .df_emit2_done
    mov eax,[df_blk_toks + 36 + rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call EMIT_TOK
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done
    inc ecx
    jmp .df_emit2_lp
.df_emit2_done:
    mov r15d,[r8 + rbx*4]       ; final bonus token
    push rbx
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts2]
    mov eax,SYS_clock_gettime
    syscall
    pop rbx
    mov edi,r14d
    lea esi,[ebx+1]
    push rbx
    call df_absorb_n
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_df_ts3]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[g_df_ts3+0]
    sub rax,[g_df_ts2+0]
    imul rax,rax,1000000000
    add rax,[g_df_ts3+8]
    sub rax,[g_df_ts2+8]
    add [g_df_absorb_ns],rax
    pop rbx
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_df_b1_tail:
    ; Rare <8-token tail right at Q4_MAX_SEQ boundary: exact B=1 step
    mov edi,r15d
    mov esi,r14d
    mov edx,1
    call qwen4_forward_token
    mov r15d,eax
    inc r14d
    jmp .dec_lp

.dec_mtp3:
    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP)
%assign _d 1
%rep MTP_K
    mov edi,[batch_toks + (_d - 1)*4]
    %if _d == 1
        lea esi,[r14d - 1]
        mov rdx,[g_h_mtp_ptr]
    %elif _d == 2
        mov esi,r14d
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %else
        lea esi,[r14d + (_d - 2)]
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %endif
    mov ecx,1
    call qwen4_mtp_step
    mov [batch_toks + _d*4],eax
    mov [tok_hist + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea rdi,[batch_toks]
    mov esi,r14d
    call qwen4_forward_batch4
    inc qword [mtp_steps]

    ; Count accepted drafts k (0..MTP_K) in ebx
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
%assign _d 0
%rep MTP_K
    mov eax,[r8 + _d*4]
    cmp eax,[batch_toks + (_d + 1)*4]
    jne .acc_done
    inc ebx
%assign _d (_d + 1)
%endrep
.acc_done:
    ; Emit accepted draft tokens d_1..d_k
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    mov eax,[batch_toks+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call EMIT_TOK
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:
    ; Bonus token r15d = v_{k+1}
    mov r15d,[r8+rbx*4]

    ; === 0.000 ms O(1) Checkpoint Commit for EVERY k in {0, 1, 2, 3}! ===
    mov eax,[g_b4_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    ; If k == MTP_K, populate blk.40 KV at r14+(MTP_K-1) with (d_{MTP_K}, ACT_H_TRUNK[MTP_K-1], do_lm_head=0)
    cmp ebx,MTP_K
    jne .skip_kv3
    push rbx
    mov edi,[batch_toks + MTP_K*4]
    lea esi,[r14d + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    xor ecx,ecx
    call qwen4_mtp_step
    pop rbx
.skip_kv3:
    ; Next MTP Draft 1 uses exact trunk hidden state ACT_H_TRUNK[k]!
    mov rax,rbx
    shl rax,15                  ; k * 32768
    add rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall

    lea rdi,[m_gen_end]
    call kfd_print_str

    ; Compute elapsed ms = (ts_end - ts_start) in ms
    mov rax,[ts_end+0]
    sub rax,[ts_start+0]
    imul rax,rax,1000
    mov rcx,[ts_end+8]
    sub rcx,[ts_start+8]
    mov rdx,rcx
    cqo
    mov r8,1000000
    xchg rax,rcx
    cqo
    idiv r8
    add rax,rcx                 ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax                 ; r13 = elapsed_ms

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    ; tok/s * 100 = decoded * 100000 / elapsed_ms
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64
    cmp qword [g_df_steps],0
    jne .stats_df
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[mtp_steps]
    test rcx,rcx
    jz .no_div
    xor edx,edx
    div rcx
.no_div:
    mov rdi,rax
    call print_u64
    jmp .stats_end
.stats_df:
    lea rdi,[m_df_b_hdr]
    call kfd_print_str
    mov edi,[g_df_b]
    call print_u64
    lea rdi,[m_df_stats_hdr]
    call kfd_print_str
    mov rdi,[g_df_steps]
    call print_u64
    lea rdi,[m_df_acc_hdr]
    call kfd_print_str
    mov rdi,[g_df_accepts]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[g_df_steps]
    xor edx,edx
    div rcx
    mov rdi,rax
    call print_u64
    lea rdi,[m_df_us_d]
    call kfd_print_str
    mov rax,[g_df_draft_ns]
    xor edx,edx
    mov rcx,[g_df_steps]
    imul rcx,rcx,1000
    div rcx
    mov rdi,rax
    call print_u64
    lea rdi,[m_df_us_v]
    call kfd_print_str
    mov rax,[g_df_verify_ns]
    xor edx,edx
    mov rcx,[g_df_steps]
    imul rcx,rcx,1000
    div rcx
    mov rdi,rax
    call print_u64
    lea rdi,[m_df_us_a]
    call kfd_print_str
    mov rax,[g_df_absorb_ns]
    xor edx,edx
    mov rcx,[g_df_steps]
    imul rcx,rcx,1000
    div rcx
    mov rdi,rax
    call print_u64
.stats_end:
    lea rdi,[m_nl]
    call kfd_print_str

%ifdef SERVE_STDIN
    jmp .srv_next
.srv_eof:
%endif
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
%ifdef KFD_START_RC
    ; gfx1151 runtime: kfd_init starts the queue and returns KFD_E_QSTART_* (-16..-18) when the start
    ; fails (the cause is already on stderr). Exit 3 for those, the "restart me" status the serve unit
    ; and the test scripts retry on; "QWEN4-KFD FAIL code=0xE110..E112" on stdout as for other errors.
    lea rdx,[rax+18]
    cmp rdx,2
    ja .e_init_other
    mov rdi,0xE100
    sub rdi,rax
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,3
    mov eax,SYS_exit
    syscall
.e_init_other:
%endif
    mov rdi,0xE100
    jmp fatal
%ifdef SERVE_STDIN
.e_req:
    mov rdi,0xE031
    jmp fatal
.e_id:
    mov rdi,0xE032
    jmp fatal
%endif
.e_alloc:
    mov rdi,0xE101
    jmp fatal
%ifdef SERVE_CB
.e_cb_ctx_oom:
    lea rdi,[m_cb_ctx_oom]
    call kfd_print_str
    mov rdi,0xE102
    jmp fatal
%endif
.e_ctx:
    mov rdi,0xE040
    jmp fatal
.e_slot:
    mov rdi,0xE043
    jmp fatal
.e_warm:
    mov rdi,0xE045
    jmp fatal
%ifndef SERVE_STDIN
.e_prompt:
    mov rdi,0xE034
    jmp fatal
%endif
