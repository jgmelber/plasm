; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/muse_main.asm
; Zero-libc Static ELF Entry Point & 62-Layer Muse Spark B=1 Decode Engine
;
; Target: Meta Muse-Spark-Open-816B-A42B (Quark-MXFP4 & NVFP4) on 8x gfx1250
; - Wires kfd_mgpu_init(8), safetensors_muse, and all 15 gfx1250 kernels:
; k_rmsnorm_muse, k_gemv_mxfp4, k_gemm_mxfp4_wmma, k_gemm_bf16_wmma,
; k_moe_router_muse, k_qk_rope_kv_muse, k_gqa_decode_muse,
; k_lmhead_softcap_argmax, k_allreduce_8gpu, k_allreduce_4gpu,
; k_swiglu_muse, k_attn_gate_muse, k_residual_gate_muse, k_quant_mxfp4,
; k_f32_to_bf16
; - Complete 62-layer hybrid SWA+RoPE / Full+NoPE GQA + Attention Gate +
; Gated Residuals (temp=0.3f) + 256-expert Top-8 EP8 MoE (SwiGLU + MXFP4)
; - TP8 LM Head + 20.0*tanh(x/20.0) softcap + distributed argmax
; - CLOCK_MONOTONIC decode timing printout (ms/tok and tok/s)
; - Preserves --dry-run and --load-only modes
; - Strictly uses `alignb` in `section .bss` (NASM 2.16 -Wall -Werror clean)
;
; CLI Usage:
; ./muse_spark_kfd <model_dir> [n_shards=65] [n_gpus=8] [max_tokens=16] [kern_dir=build] [--load-only] [--dry-run]
; (max_tokens=0 or --load-only runs weight-load-and-verify smoke mode)
;
; Exported ABIs:
; _start
; muse_load_kernels(rdi=kern_dir, esi=n_gpus) -> rax (loaded count or <0)
; muse_alloc_workspaces(edi=n_gpus) -> rax (0 ok, <0 err)
; muse_allreduce_8gpu(edi=n_elems) -> rax (0 ok, <0 err)
; muse_forward_token(edi=token_id, esi=pos) -> eax (next_token_id or <0)
; muse_print_str(rdi=cstr) -> void
; muse_print_hex64(rdi=val) -> void
; muse_print_dec(rdi=val) -> void
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "muse_consts.inc"
%define PLASM_PROF_EXTERN
%include "plasm_prof.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_enqueue_nobar_norel
extern kfd_mgpu_enqueue_csbar
extern kfd_mgpu_set_csbar_mode
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_ib_alloc
extern kfd_mgpu_ib_begin
extern kfd_mgpu_ib_end
extern kfd_mgpu_enqueue_ib
extern kfd_mgpu_enqueue_ib_all_split
extern kfd_mgpu_fini
extern g_vram_contig

extern st_load_model_dir
extern st_set_ep_remap
extern st_get_layer
extern st_print_stats
extern g_layers
extern g_embed_tokens_vram
extern g_final_norm
extern g_lm_head
extern g_st_dry_run
extern g_st_stats_loaded
extern g_st_stats_skipped
extern g_st_vram_bytes
extern g_st_vram_per_gpu
extern g_st_ep_ring_ready
extern g_st_ep_ring_layers
extern g_st_ep_ring_layer_mask
extern muse_cb_set_ep_ring_state

extern df_init
extern df_draft_b8
extern df_draft_b16
extern df_set_lm_head
extern df_set_embed_tokens
extern df_get_taps_ctx
extern df_get_lm_fp8
extern df_get_lm_sc
extern df_get_fp8_quant_kern
extern df_get_fp8_gemm_kern
extern g_df_dry_run
extern muse_serve_loop, sv_synth_env, sv_step_trace_env
extern cb_set_trace_buf, cb_vram_contig_cfg, cb_fast_radix_cfg, sched_fast_radix
extern cb_swa_radix_commit_first_cfg, sched_swa_radix_commit_first, sched_swa_trim_keep

; --- Constants ---
%define SYS_fstat               5
%define SYS_clock_gettime       228
%define CLOCK_MONOTONIC         1
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define MUSE_MAX_GPUS           8
%define MUSE_DEFAULT_GPUS       8
%define MUSE_DEFAULT_SHARDS     65
%define MUSE_DEFAULT_TOKENS     16
%define MUSE_MAX_SEQ_LEN        10240           ; supports up to 8k/1k+ (9216 tokens, 325 MiB/GPU BF16 KV!)
%define MUSE_KERNARG_POOL_SZ    4194304         ; 4 MiB/GPU (65536 x 64B slots; 62 sync-free B=8 layers)
%define MUSE_B8                 8               ; DFlash2 speculative block size (default)
%define MUSE_B16                16              ; DFlash2 B=16 speculative block size (--draft-len 16)
%define MUSE_IB_SLOTS           3               ; 3-slot PM4 IB ring matching 3-slot Lamport parity
%define MUSE_IB_MAX_BYTES       524288          ; 512 KiB/GPU/slot (131,072 dwords; worst-case ~40.6K dwords)
%define MUSE_IB_KA_SLOT_SZ      524288          ; 512 KiB persistent GTT kernarg slab per GPU per slot
%define MUSE_IB_MAX_POS_PATCHES 1024            ; >= 62 layers * 8 GPUs * 2 (qk_rope + gqa_splitkv) = 992

%define MS_INV_RES_TEMP_F32     0x40555555      ; 1.0 / 0.3 = 3.3333333f
%define MS_ONE_F32              0x3F800000      ; 1.0f

; Kernel table IDs (all 23 gfx1250 kernels)
%define KID_RMSNORM             0
%define KID_GEMV_MXFP4          1
%define KID_GEMM_MXFP4_WMMA     2
%define KID_GEMM_BF16_WMMA      3
%define KID_MOE_ROUTER          4
%define KID_QK_ROPE_KV          5
%define KID_GQA_DECODE          6
%define KID_LMHEAD_ARGMAX       7
%define KID_ALLREDUCE_8GPU      8
%define KID_ALLREDUCE_4GPU      9
%define KID_SWIGLU              10
%define KID_ATTN_GATE           11
%define KID_RESIDUAL_GATE       12
%define KID_QUANT_MXFP4         13
%define KID_F32_TO_BF16         14
%define KID_ROUTER_GEMV_F32     15
%define KID_EXPERT_ACCUM_F32    16
%define KID_MOE_GROUPED_MXFP4   17
%define KID_XGMI_BARRIER_8GPU   18
%define KID_GEMM_BF16_WMMA_SK   19
%define KID_GEMM_MXFP4_WMMA_SK  20
%define KID_REDUCE_SPLITK       21
%define KID_EXPERT_ACCUM_ALL8_F32 22
%define KID_GEMM_BF16_WMMA_N64  23
%define KID_MOE_GROUPED_GU_SWIGLU_MXFP4 24
%define KID_MOE_DEDUP_B8        25
%define KID_MOE_B8_SCATTER_ACCUM 26
%define KID_QUANT_MXFP4_ACTIVE  27
%define KID_RMSNORM_ACTIVE      28
%define KID_ALLGATHER_8GPU      29
%define KID_SPLIT_QKVG_B8       30
%define KID_RMSNORM_BF16_FUSED  31
%define KID_RES_GATE_B8         32
%define KID_ROUTER_GEMV_B8      33
%define KID_GQA_VERIFY_B8_FUSED 34
%define KID_MOE_GROUPED_GU_SWIGLU_N64_Q4 35
%define KID_MOE_GROUPED_DN_N64  36
%define KID_MOE_B8_NORM_SCATTER 37
%define KID_MOE_GROUPED_BF16_N64 38
%define KID_XGMI_AR_POSTNORM_RESGATE_B8 39
%define KID_XGMI_AG_NORM_B8     40
%define KID_ROUTER_GEMV_B8_SK   41
%define KID_MOE_DEDUP_COMPACT_B8 42
%define KID_QK_ROPE_KV_BF16     43
%define KID_GQA_VERIFY_BF16_FUSED 44
%define KID_MOE_GROUPED_DN_N256_TDM 45
%define KID_LAMPORT_AR_8GPU_BF16 46
%define KID_LAMPORT_AG_8GPU     47
%define KID_SPLIT_ROUTER_PREEXP_B8 48
%define KID_MOE_GROUPED_GU_SWIGLU_N128_TDM_Q4 49
%define KID_GEMM_BF16_WMMA_N128_TDM 50
%define KID_LAMPORT_AR_8GPU_B128 51
%define KID_LAMPORT_AG_8GPU_B128 52
%define KID_MOE_GROUPED_BF16_N128_TDM 53
%define KID_LAMPORT_MOE_FINALIZE_8GPU_B128 54
%define KID_EMBED_LOOKUP_B8     55
%define KID_LAMPORT_AR_ATTN_TAIL_B8 56
%define KID_LAMPORT_AG_POSTFFN_TAIL_B8 57
%define KID_GQA_VERIFY_SPLITKV_BF16 58
%define KID_GQA_SPLITKV_MERGE_BF16 59
%define KID_REDUCE_SPLIT_QKVG_B8 60
%define KID_REDUCE_ROUTER_DEDUP_B8 61
%define KID_REDUCE_LAMPORT_AG_NORM_Q4_B8 62
%define KID_EMBED_LOOKUP_B16    63
%define KID_REDUCE_ROUTER_DEDUP_B16 64
%define KID_MOE_GROUPED_GU_SWIGLU_N64_TDM3_Q4 65
%define KID_MOE_GROUPED_DN_N64_TDM3 66
%define KID_REDUCE_QKVG_ROPE_KV_BF16 67
%define KID_REDUCE_QKVG_ROPE_KV_FP8 68
%define KID_GQA_VERIFY_SPLITKV_FP8 69
%define KID_ATTN_TAIL_LOCAL_B8  70
%define KID_MOE_NORM_SCATTER_LOCAL_B8 71
%define KID_REDUCE_LAMPORT_AG_64WG_B128 72
%define KID_POSTFFN_TAIL_LOCAL_B8 73
%define KID_PREEXP_NORM_Q4_LOCAL_B8 74
%define KID_GEMM_BF16_WMMA_N64_TDM3 75
%define KID_LAMPORT_AR_ATTN_TAIL_32WG_B8 76
%define KID_LAMPORT_MOE_FINALIZE_32WG_B8 77
%define KID_MOE_GROUPED_GU_HIGHBW 78
%define KID_REDUCE_QKVG_ROPE_KV_BF16_W8G 79
%define KID_GQA_SPLITKV_MERGE_BF16_W8G 80
%define KID_MOE_GROUPED_GU_HIGHBW_PIPE 81
%define KID_MOE_GROUPED_DN_N256_TDM_PIPE 82
%define KID_GEMM_BF16_WMMA_N64_TDM3_SIG 83
%define KID_LAMPORT_AR_ATTN_TAIL_PIPE_B8 84
%define KID_LAMPORT_AG_POSTFFN_TAIL_PIPE_B8 85
%define KID_REDUCE_LAMPORT_AG_NORM_Q4_PIPE_B8 86
%define KID_REDUCE_ROUTER_DEDUP_PIPE_B8 87
%define KID_LAMPORT_AG_POSTFFN_TAIL_1HOP_B8 88
%define KID_REDUCE_LAMPORT_AG_NORM_Q4_1HOP_B8 89
%define KID_GQA_VERIFY_SPLITKV_BF16_B8 90
%define KID_MOE_GROUPED_GU_HIGHBW_PERSIST 91
%define KID_MOE_GROUPED_DN_N256_TDM_PERSIST 92
%define KID_MOE_GROUPED_BF16_GU_SWIGLU_TDM 93
%define KID_MOE_GROUPED_BF16_DN_BF16_TDM 94
%define KID_LMHEAD_REDUCE_SOFTCAP_ARGMAX 95
%define KID_MOE_GROUPED_GU_DN_MEGA 96
%define KID_POSTEXP_LAMPORT_AG_MEGA_B8 97
%define KID_OPROJ_LAMPORT_AR_MEGA_B8 98
%define KID_MOE_ROUTER_REMAP    99
%define KID_REDUCE_ROUTER_DEDUP_B8_REMAP 100
%define KID_LAMPORT_AR_ATTN_TAIL_FAST_B8 101
%define KID_LAMPORT_AG_POSTFFN_TAIL_1HOP_FAST_B8 102
%define KID_REDUCE_PREEXP_NORM_Q4_LOCAL_B8 103
%define KID_REDUCE_POSTFFN_TAIL_LOCAL_B8 104
%define KID_REDUCE_LAMPORT_AG_NORM_Q4_32WG_B8 105
%define KID_LAMPORT_AG_POSTFFN_TAIL_32WG_B8 106
%define KID_MOE_GROUPED_GU_HIGHBW_V2 107
%define KID_GQA_VERIFY_FUSED_W64G_BF16 108
%define KID_MOE_GROUPED_DN_N256_TDM_V2 109
%define KID_REDUCE_ROUTER_DEDUP_PREEXP_33WG_B8 110
%define KID_LAMPORT_AG_POSTFFN_TAIL_32WG_U4_B8 111
%define KID_GQA_VERIFY_FUSED_1K_BF16 112
%define KID_GQA_VERIFY_WMMA_SPLITKV_BF16 113
%define KID_GQA_VERIFY_WMMA_SPLITKV_MERGE_BF16 114
%define KID_MOE_GROUPED_GU_HIGHBW_V3 115
%define KID_MOE_GROUPED_DN_N256_TDM_V3 116
%define KID_GEMM_BF16_WMMA_N64_W2_TDM 117
%define KID_LAMPORT_AR_ATTN_TAIL_64WG_B8 118
%define KID_LAMPORT_MOE_FINALIZE_32WG_DEV_B8 119
%define KID_REDUCE_ROUTER_DEDUP_PREEXP_33WG_DEV_B8 120
%define KID_LAMPORT_AG_POSTFFN_TAIL_32WG_U4_DEV_B8 121
%define KID_LXE_MOE_GU_V3_PIPE          122
%define KID_LXE_MOE_DN_V3_PIPE          123
%define KID_LMHEAD_SCREEN_RESCORE_ARGMAX 124
%define KID_COUNT                       125

; Replicated pre_expert_proj ([4352, 8192]) & post_expert_proj ([8192, 4096]) Split-K factors
; Cold-HBM4 optimal on gfx1250: #7 n128 sk=4
%define MS_ROUTER_PREEXP_SK     4
%define MS_POST_EXP_SK          4

; Per-GPU activation & scratch workspace (256 bytes)
struc MuseGpuWs
    .x_hidden:          resq 1          ; +0x00 f32[8192]
    .x_norm:            resq 1          ; +0x08 f32[8192]
    .x_bf16:            resq 1          ; +0x10 bf16[8192]
    .qkv_buf:           resq 1          ; +0x18 f32[2560] (Q|K|V, covers TP4 & TP8)
    .q_rot:             resq 1          ; +0x20 f32[2048] (RoPE+scaled Q)
    .attn_gate:         resq 1          ; +0x28 f32[2048] (self_attn.gate_proj out)
    .attn_out:          resq 1          ; +0x30 f32[2048]
    .moe_pre:           resq 1          ; +0x38 f32[4096]
    .moe_post:          resq 1          ; +0x40 f32[4096]
    .router_logits:     resq 1          ; +0x48 f32[256]
    .topk_ids:          resq 1          ; +0x50 i32[8]
    .topk_weights:      resq 1          ; +0x58 f32[8]
    .expert_gu_out:     resq 1          ; +0x60 f32[2, 8, 4096] (256 KiB: gate[8,4096] | up[8,4096])
    .expert_act:        resq 1          ; +0x68 f32[8, 4096] (128 KiB: SwiGLU out)
    .expert_fp4:        resq 1          ; +0x70 u8[8, 2048] (quantized MXFP4 act)
    .expert_scale:      resq 1          ; +0x78 u8[8, 128] (quantized E8M0 scale)
    .expert_dn_out:     resq 1          ; +0x80 f32[8, 4096] (128 KiB: down_proj out)
    .logits_local:      resq 1          ; +0x88 f32[50512] (covers TP4 & TP8)
    .kernargs:          resq 1          ; +0x90 1 MiB coherent kernarg ring
    .ka_cursor:         resq 1          ; +0x98 byte offset into kernargs
    .sk_partials:       resq 1          ; +0xA0 f32[4 * 50512] Split-K partials scratch
    .b8_exp_act:        resq 1          ; +0xA8 f32[32, 8, 4096] (4 MiB: B=8 dedup SwiGLU out)
    .b8_exp_dn:         resq 1          ; +0xB0 f32[32, 8, 4096] (4 MiB: B=8 dedup down_proj out)
    .b8_exp_fp4:        resq 1          ; +0xB8 u8[32, 8, 2048] (2 MiB slab: B=8 dedup FP4)
    .b8_exp_scale:      resq 1          ; +0xC0 u8[32, 8, 128] (128 KiB slab: B=8 dedup E8M0)
    .b8_active_ids:     resq 1          ; +0xC8 i32[32] (4 KiB slab: active expert IDs)
    .b8_w_table:        resq 1          ; +0xD0 f32[32, 8] (4 KiB slab: routing weight table)
    ._pad:              resq 5          ; +0xD8..+0xFF (256B aligned)
endstruc

section .rodata
m_banner:           db 'MUSE-SPARK-KFD: 816B-A42B zero-libc engine (gfx1250 TP8/EP8)',10,0
m_usage:            db 'Usage: muse_spark_kfd <model_dir> [n_shards=65] [n_gpus=8] [max_tokens=16] [kern_dir=build] [--load-only] [--dry-run] [--dump-l01] [--dflash2 <dir>] [--prompt-ids <file>] [--ib-replay] [--draft-len 8|16] [--tdm3] [--fp8-kv] [--csbar] [--oproj-sk 1|2|4] [--gqa-1pass]',10,0
m_init_ok:          db 'MUSE-SPARK-KFD: kfd_mgpu_init OK, n_gpus=',0
m_init_err:         db 'MUSE-SPARK-KFD FATAL: kfd_mgpu_init failed err=0x',0
m_kern_ok:          db 'MUSE-SPARK-KFD: loaded kernel binaries count=',0
m_ws_err:           db 'MUSE-SPARK-KFD FATAL: workspace allocation failed',10,0
m_load_start:       db 'MUSE-SPARK-KFD: loading safetensors shards...',10,0
m_load_ok:          db 'MUSE-SPARK-KFD: safetensors loaded tensors=',0
m_load_skip:        db ' skipped(mm)=',0
m_load_err:         db 'MUSE-SPARK-KFD FATAL: safetensors load failed err=0x',0
m_verify_ok:        db 'MUSE-SPARK-KFD: weight verify PASS (all global + L0/L1/L61 pointers non-null)',10,0
m_verify_warn:      db 'MUSE-SPARK-KFD: weight verify WARN missing_ptrs=',0
m_smoke_done:       db 'MUSE-SPARK-KFD: load-only smoke test complete.',10,0
m_tok_pfx:          db 'tok[',0
m_tok_mid:          db '] = ',0
m_done:             db 'MUSE-SPARK-KFD: decode complete. tokens=',0
m_lat_pfx:          db ' latency=',0
m_lat_sfx:          db ' ms/tok throughput=',0
m_tps_sfx:          db ' tok/s',10,0
m_dot:              db '.',0
m_zero:             db '0',0
m_space:            db ' ',0
m_nl:               db 10,0
m_dump_embed:       db 'embed[0..3]: ',0
m_dump_l0:          db 'l0_out[0..3]: ',0
m_dump_l1:          db 'l1_out[0..3]: ',0
s_default_kdir:     db 'build',0
s_default_dfkdir:   db 'dflash2/build',0
s_slash:            db '/',0
s_flag_load_only:   db '--load-only',0
s_flag_dry_run:     db '--dry-run',0
s_flag_dump_l01:    db '--dump-l01',0
s_flag_dflash2:     db '--dflash2',0
s_flag_prompt_ids:  db '--prompt-ids',0
s_flag_ib_replay:   db '--ib-replay',0
s_flag_early_kick:  db '--early-kick',0
s_flag_draft_len:   db '--draft-len',0
s_flag_tdm3:        db '--tdm3',0
s_flag_fp8_kv:      db '--fp8-kv',0
s_flag_csbar:       db '--csbar',0
s_flag_oproj_sk:    db '--oproj-sk',0
s_flag_gqa_1pass:   db '--gqa-1pass',0
s_flag_coll_32wg:   db '--coll-32wg',0
s_flag_gu_highbw:   db '--gu-highbw',0
s_flag_pipe:        db '--pipe',0
s_flag_moe_mega:    db '--moe-mega',0
s_flag_dense_mega:  db '--dense-mega',0
s_flag_ep_remap:    db '--ep-remap',0
s_flag_serve:       db '--serve',0
m_ib_replay_on:     db 'MUSE-SPARK-KFD: 3-slot PM4 IB replay ENABLED',10,0
m_draft_len_b16:    db 'MUSE-SPARK-KFD: DFlash2 verify draft_len=16 (B=16 mode)',10,0
m_tdm3_on:          db 'MUSE-SPARK-KFD: MoE N64 3-stage TDM ENABLED',10,0
m_fp8_kv_on:        db 'MUSE-SPARK-KFD: FP8 E4M3 KV cache ENABLED',10,0
m_csbar_on:         db 'MUSE-SPARK-KFD: CS_PARTIAL_FLUSH-only barriers ENABLED',10,0
m_oproj_sk_pfx:     db 'MUSE-SPARK-KFD: o_proj fused split_k=',0
m_gqa_1pass_on:     db 'MUSE-SPARK-KFD: 1-pass BF16 GQA (--gqa-1pass) ENABLED',10,0
m_coll_32wg_on:     db 'MUSE-SPARK-KFD: 32-WG single-kernel fused collectives ENABLED',10,0
m_gu_highbw_on:     db 'MUSE-SPARK-KFD: MoE Gate+Up High-BW (38 KiB LDS, 8 WGs/CU) ENABLED',10,0
m_pipe_on:          db 'MUSE-SPARK-KFD: bar=0 Atomic-Flag Pipelines (MoE #10->#11 + Dense->Lamport) ENABLED',10,0
m_moe_mega_on:      db 'MUSE-SPARK-KFD: Single-Kernel Persistent MoE gu+dn Mega-Kernel (288 WGs, 38 KiB LDS) ENABLED',10,0
m_dense_mega_on:    db 'MUSE-SPARK-KFD: Fused output projection and attention reduction (#5+#6 AR) ENABLED',10,0
m_ep_remap_err:     db 'MUSE-SPARK-KFD FATAL --ep-remap requires exactly 8 GPUs',10,0
m_ep_remap_arg_err: db 'MUSE-SPARK-KFD FATAL --ep-remap requires a map file path',10,0
m_ep_remap_on:      db 'MUSE-SPARK-KFD: Profile-Guided EP8 Expert Remap (62x256) ENABLED',10,0
m_prefill_pfx:      db 'MUSE-SPARK-KFD: prefilling prompt_len=',0
m_prefill_sfx:      db ' tokens...',10,0
m_prompt_open_err:  db 'MUSE-SPARK-KFD FATAL: failed to open --prompt-ids file',10,0
m_prompt_empty_err: db 'MUSE-SPARK-KFD FATAL: --prompt-ids file is empty',10,0
m_prefill_tgt_err:  db 'MUSE-SPARK-KFD FATAL: prefill muse_forward_token failed at pos=',0
m_prefill_df_err:   db 'MUSE-SPARK-KFD FATAL: prefill df_draft_b8 failed at pos=',0
m_df_init_ok:       db 'MUSE-SPARK-DFLASH2: drafter initialized (B=8 speculative decode)',10,0
m_df_init_err:      db 'MUSE-SPARK-DFLASH2 FATAL: df_init failed err=0x',0
m_df_init_wait_hold: db 'MUSE-SPARK-DFLASH2 FATAL: GPU wait failed during init; holding process idle without teardown.',10,0
m_df_done:          db 'MUSE-SPARK-DFLASH2: steps=',0
m_df_tokens:        db ' tokens=',0
m_df_al:            db ' avg_AL=',0
m_df_lat:           db ' latency=',0
m_df_step_sfx:      db ' ms/step throughput=',0
m_df_tps_sfx:       db ' tok/s',0
m_df_brk_draft:     db ' (draft=',0
m_df_brk_ver:       db ' ms, verify=',0
m_df_brk_end:       db ' ms)',10,0
m_sv_drain_ok:      db 'PLASM-SERVE-816B: drain complete',10,0
m_df_err_draft:     db 'MUSE-SPARK-DFLASH2 ERR: df_draft_b8 failed ret=',0
m_df_err_fwd:       db 'MUSE-SPARK-DFLASH2 ERR: muse_forward_b8 failed ret=',0
m_neg:              db '-',0
kpm_draft:          db 'draft',0
kpm_verify:         db 'verify',0
hex_digits:         db '0123456789abcdef'

; Kernel binary filenames (relative to kern_dir)
kn_rmsnorm:         db 'k_rmsnorm_muse.bin',0
kn_gemv_mxfp4:      db 'k_gemv_mxfp4.bin',0
kn_gemm_mxfp4_wmma: db 'k_gemm_mxfp4_wmma.bin',0
kn_gemm_bf16_wmma:  db 'k_gemm_bf16_wmma.bin',0
kn_moe_router:      db 'k_moe_router_muse.bin',0
kn_qk_rope_kv:      db 'k_qk_rope_kv_muse.bin',0
kn_gqa_decode:      db 'k_gqa_decode_muse.bin',0
kn_lmhead_argmax:   db 'k_lmhead_softcap_argmax.bin',0
kn_allreduce_8gpu:  db 'k_allreduce_8gpu.bin',0
kn_allreduce_4gpu:  db 'k_allreduce_4gpu.bin',0
kn_swiglu:          db 'k_swiglu_muse.bin',0
kn_attn_gate:       db 'k_attn_gate_muse.bin',0
kn_residual_gate:   db 'k_residual_gate_muse.bin',0
kn_quant_mxfp4:     db 'k_quant_mxfp4.bin',0
kn_f32_to_bf16:     db 'k_f32_to_bf16.bin',0
kn_router_gemv_f32: db 'k_router_gemv_f32.bin',0
kn_expert_accum_f32: db 'k_expert_accum_f32.bin',0
kn_moe_grouped_mxfp4: db 'k_moe_grouped_mxfp4.bin',0
kn_xgmi_barrier_8gpu: db 'k_xgmi_barrier_8gpu.bin',0
kn_gemm_bf16_wmma_sk: db 'k_gemm_bf16_wmma_sk.bin',0
kn_gemm_mxfp4_wmma_sk: db 'k_gemm_mxfp4_wmma_sk.bin',0
kn_reduce_splitk:   db 'k_reduce_splitk.bin',0
kn_expert_accum_all8_f32: db 'k_expert_accum_all8_f32.bin',0
kn_gemm_bf16_wmma_n64: db 'k_gemm_bf16_wmma_n64.bin',0
kn_moe_grouped_gu_swiglu_mxfp4: db 'k_moe_grouped_gu_swiglu_mxfp4.bin',0
kn_moe_dedup_b8:    db 'k_moe_dedup_b8.bin',0
kn_moe_b8_scatter_accum: db 'k_moe_b8_scatter_accum.bin',0
kn_quant_mxfp4_active: db 'k_quant_mxfp4_active.bin',0
kn_rmsnorm_active:  db 'k_rmsnorm_muse_active.bin',0
kn_allgather_8gpu:  db 'k_allgather_8gpu.bin',0
kn_split_qkvg_b8:   db 'k_split_qkvg_b8.bin',0
kn_rmsnorm_bf16_fused: db 'k_rmsnorm_bf16_fused.bin',0
kn_res_gate_b8:     db 'k_res_gate_b8.bin',0
kn_router_gemv_b8:  db 'k_router_gemv_b8.bin',0
kn_gqa_verify_b8_fused: db 'k_gqa_verify_b8_fused.bin',0
kn_moe_grouped_gu_swiglu_n64_q4: db 'k_moe_grouped_gu_swiglu_n64_q4.bin',0
kn_moe_grouped_dn_n64: db 'k_moe_grouped_dn_n64.bin',0
kn_moe_b8_norm_scatter: db 'k_moe_b8_norm_scatter.bin',0
kn_moe_grouped_bf16_n64: db 'k_moe_grouped_bf16_n64.bin',0
kn_xgmi_ar_postnorm_resgate_b8: db 'k_xgmi_ar_postnorm_resgate_b8.bin',0
kn_xgmi_ag_norm_b8: db 'k_xgmi_ag_norm_b8.bin',0
kn_router_gemv_b8_sk: db 'k_router_gemv_b8_sk.bin',0
kn_moe_dedup_compact_b8: db 'k_moe_dedup_compact_b8.bin',0
kn_qk_rope_kv_bf16: db 'k_qk_rope_kv_bf16.bin',0
kn_gqa_verify_bf16_fused: db 'k_gqa_verify_bf16_fused.bin',0
kn_moe_grouped_dn_n256_tdm: db 'k_moe_grouped_dn_n256_tdm.bin',0
kn_lamport_ar_8gpu_bf16: db 'k_lamport_ar_8gpu_bf16.bin',0
kn_lamport_ag_8gpu: db 'k_lamport_ag_8gpu.bin',0
kn_split_router_preexp_b8: db 'k_split_router_preexp_b8.bin',0
kn_moe_grouped_gu_swiglu_n128_tdm_q4: db 'k_moe_grouped_gu_swiglu_n128_tdm_q4.bin',0
kn_gemm_bf16_wmma_n128_tdm: db 'k_gemm_bf16_wmma_n128_tdm.bin',0
kn_lamport_ar_8gpu_b128: db 'k_lamport_ar_8gpu_b128.bin',0
kn_lamport_ag_8gpu_b128: db 'k_lamport_ag_8gpu_b128.bin',0
kn_moe_grouped_bf16_n128_tdm: db 'k_moe_grouped_bf16_n128_tdm.bin',0
kn_lamport_moe_finalize_8gpu_b128: db 'k_lamport_moe_finalize_8gpu_b128.bin',0
kn_embed_lookup_b8: db 'k_embed_lookup_b8.bin',0
kn_lamport_ar_attn_tail_b8: db 'k_lamport_ar_attn_tail_b8.bin',0
kn_lamport_ag_postffn_tail_b8: db 'k_lamport_ag_postffn_tail_b8.bin',0
kn_gqa_verify_splitkv_bf16: db 'k_gqa_verify_splitkv_bf16.bin',0
kn_gqa_splitkv_merge_bf16: db 'k_gqa_splitkv_merge_bf16.bin',0
kn_reduce_split_qkvg_b8: db 'k_reduce_split_qkvg_b8.bin',0
kn_reduce_router_dedup_b8: db 'k_reduce_router_dedup_b8.bin',0
kn_reduce_lamport_ag_norm_q4_b8: db 'k_reduce_lamport_ag_norm_q4_b8.bin',0
kn_embed_lookup_b16: db 'k_embed_lookup_b16.bin',0
kn_reduce_router_dedup_b16: db 'k_reduce_router_dedup_b16.bin',0
kn_moe_grouped_gu_swiglu_n64_tdm3_q4: db 'k_moe_grouped_gu_swiglu_n64_tdm3_q4.bin',0
kn_moe_grouped_dn_n64_tdm3: db 'k_moe_grouped_dn_n64_tdm3.bin',0
kn_reduce_qkvg_rope_kv_bf16: db 'k_reduce_qkvg_rope_kv_bf16.bin',0
kn_reduce_qkvg_rope_kv_fp8: db 'k_reduce_qkvg_rope_kv_fp8.bin',0
kn_gqa_verify_splitkv_fp8: db 'k_gqa_verify_splitkv_fp8.bin',0
kn_attn_tail_local_b8: db 'k_attn_tail_local_b8.bin',0
kn_moe_norm_scatter_local_b8: db 'k_moe_norm_scatter_local_b8.bin',0
kn_reduce_lamport_ag_64wg_b128: db 'k_reduce_lamport_ag_64wg_b128.bin',0
kn_postffn_tail_local_b8: db 'k_postffn_tail_local_b8.bin',0
kn_preexp_norm_q4_local_b8: db 'k_preexp_norm_q4_local_b8.bin',0
kn_gemm_bf16_wmma_n64_tdm3: db 'k_gemm_bf16_wmma_n64_tdm3.bin',0
kn_lamport_ar_attn_tail_32wg_b8: db 'k_lamport_ar_attn_tail_32wg_b8.bin',0
kn_lamport_moe_finalize_32wg_b8: db 'k_lamport_moe_finalize_32wg_b8.bin',0
kn_moe_grouped_gu_highbw: db 'k_moe_grouped_gu_highbw.bin',0
kn_reduce_qkvg_rope_kv_bf16_w8g: db 'k_reduce_qkvg_rope_kv_bf16_w8g.bin',0
kn_gqa_splitkv_merge_bf16_w8g: db 'k_gqa_splitkv_merge_bf16_w8g.bin',0
kn_moe_grouped_gu_highbw_pipe: db 'k_moe_grouped_gu_highbw_pipe.bin',0
kn_moe_grouped_dn_n256_tdm_pipe: db 'k_moe_grouped_dn_n256_tdm_pipe.bin',0
kn_gemm_bf16_wmma_n64_tdm3_sig: db 'k_gemm_bf16_wmma_n64_tdm3_sig.bin',0
kn_lamport_ar_attn_tail_pipe_b8: db 'k_lamport_ar_attn_tail_pipe_b8.bin',0
kn_lamport_ag_postffn_tail_pipe_b8: db 'k_lamport_ag_postffn_tail_pipe_b8.bin',0
kn_reduce_lamport_ag_norm_q4_pipe_b8: db 'k_reduce_lamport_ag_norm_q4_pipe_b8.bin',0
kn_reduce_router_dedup_pipe_b8: db 'k_reduce_router_dedup_pipe_b8.bin',0
kn_lamport_ag_postffn_tail_1hop_b8: db 'k_lamport_ag_postffn_tail_1hop_b8.bin',0
kn_reduce_lamport_ag_norm_q4_1hop_b8: db 'k_reduce_lamport_ag_norm_q4_1hop_b8.bin',0
kn_gqa_verify_splitkv_bf16_b8: db 'k_gqa_verify_splitkv_bf16_b8.bin',0
kn_moe_grouped_gu_highbw_persist: db 'k_moe_grouped_gu_highbw_persist.bin',0
kn_moe_grouped_dn_n256_tdm_persist: db 'k_moe_grouped_dn_n256_tdm_persist.bin',0
kn_moe_grouped_bf16_gu_swiglu_tdm: db 'k_moe_grouped_bf16_gu_swiglu_tdm.bin',0
kn_moe_grouped_bf16_dn_bf16_tdm: db 'k_moe_grouped_bf16_dn_bf16_tdm.bin',0
kn_lmhead_reduce_softcap_argmax: db 'k_lmhead_reduce_softcap_argmax.bin',0
kn_moe_grouped_gu_dn_mega: db 'k_moe_grouped_gu_dn_mega.bin',0
kn_postexp_lamport_ag_mega_b8: db 'k_postexp_lamport_ag_mega_b8.bin',0
kn_oproj_lamport_ar_mega_b8: db 'k_oproj_lamport_ar_mega_b8.bin',0
kn_moe_router_muse_remap: db 'k_moe_router_muse_remap.bin',0
kn_reduce_router_dedup_b8_remap: db 'k_reduce_router_dedup_b8_remap.bin',0
kn_lamport_ar_attn_tail_fast_b8: db 'k_lamport_ar_attn_tail_fast_b8.bin',0
kn_lamport_ag_postffn_tail_1hop_fast_b8: db 'k_lamport_ag_postffn_tail_1hop_fast_b8.bin',0
kn_reduce_preexp_norm_q4_local_b8: db 'k_reduce_preexp_norm_q4_local_b8.bin',0
kn_reduce_postffn_tail_local_b8: db 'k_reduce_postffn_tail_local_b8.bin',0
kn_reduce_lamport_ag_norm_q4_32wg_b8: db 'k_reduce_lamport_ag_norm_q4_32wg_b8.bin',0
kn_lamport_ag_postffn_tail_32wg_b8: db 'k_lamport_ag_postffn_tail_32wg_b8.bin',0
kn_moe_grouped_gu_highbw_v2: db 'k_moe_grouped_gu_highbw_v2.bin',0
kn_gqa_verify_fused_w64g_bf16: db 'k_gqa_verify_fused_w64g_bf16.bin',0
kn_moe_grouped_dn_n256_tdm_v2: db 'k_moe_grouped_dn_n256_tdm_v2.bin',0
kn_reduce_router_dedup_preexp_33wg_b8: db 'k_reduce_router_dedup_preexp_33wg_b8.bin',0
kn_lamport_ag_postffn_tail_32wg_u4_b8: db 'k_lamport_ag_postffn_tail_32wg_u4_b8.bin',0
kn_gqa_verify_fused_1k_bf16: db 'k_gqa_verify_fused_1k_bf16.bin',0
kn_gqa_verify_wmma_splitkv_bf16: db 'k_gqa_verify_wmma_splitkv_bf16.bin',0
kn_gqa_verify_wmma_splitkv_merge_bf16: db 'k_gqa_verify_wmma_splitkv_merge_bf16.bin',0
kn_moe_grouped_gu_highbw_v3: db 'k_moe_grouped_gu_highbw_v3.bin',0
kn_moe_grouped_dn_n256_tdm_v3: db 'k_moe_grouped_dn_n256_tdm_v3.bin',0
kn_gemm_bf16_wmma_n64_w2_tdm: db 'k_gemm_bf16_wmma_n64_w2_tdm.bin',0
kn_lamport_ar_attn_tail_64wg_b8: db 'k_lamport_ar_attn_tail_64wg_b8.bin',0
kn_lamport_moe_finalize_32wg_dev_b8: db 'k_lamport_moe_finalize_32wg_dev_b8.bin',0
kn_reduce_router_dedup_preexp_33wg_dev_b8: db 'k_reduce_router_dedup_preexp_33wg_dev_b8.bin',0
kn_lamport_ag_postffn_tail_32wg_u4_dev_b8: db 'k_lamport_ag_postffn_tail_32wg_u4_dev_b8.bin',0
kn_lxe_moe_gu_v3_pipe: db 'k_lxe_moe_gu_v3_pipe.bin',0
kn_lxe_moe_dn_v3_pipe: db 'k_lxe_moe_dn_v3_pipe.bin',0
kn_lmhead_screen_rescore_argmax: db 'k_lmhead_screen_rescore_argmax.bin',0

k_name_tbl:
    dq kn_rmsnorm
    dq kn_gemv_mxfp4
    dq kn_gemm_mxfp4_wmma
    dq kn_gemm_bf16_wmma
    dq kn_moe_router
    dq kn_qk_rope_kv
    dq kn_gqa_decode
    dq kn_lmhead_argmax
    dq kn_allreduce_8gpu
    dq kn_allreduce_4gpu
    dq kn_swiglu
    dq kn_attn_gate
    dq kn_residual_gate
    dq kn_quant_mxfp4
    dq kn_f32_to_bf16
    dq kn_router_gemv_f32
    dq kn_expert_accum_f32
    dq kn_moe_grouped_mxfp4
    dq kn_xgmi_barrier_8gpu
    dq kn_gemm_bf16_wmma_sk
    dq kn_gemm_mxfp4_wmma_sk
    dq kn_reduce_splitk
    dq kn_expert_accum_all8_f32
    dq kn_gemm_bf16_wmma_n64
    dq kn_moe_grouped_gu_swiglu_mxfp4
    dq kn_moe_dedup_b8
    dq kn_moe_b8_scatter_accum
    dq kn_quant_mxfp4_active
    dq kn_rmsnorm_active
    dq kn_allgather_8gpu
    dq kn_split_qkvg_b8
    dq kn_rmsnorm_bf16_fused
    dq kn_res_gate_b8
    dq kn_router_gemv_b8
    dq kn_gqa_verify_b8_fused
    dq kn_moe_grouped_gu_swiglu_n64_q4
    dq kn_moe_grouped_dn_n64
    dq kn_moe_b8_norm_scatter
    dq kn_moe_grouped_bf16_n64
    dq kn_xgmi_ar_postnorm_resgate_b8
    dq kn_xgmi_ag_norm_b8
    dq kn_router_gemv_b8_sk
    dq kn_moe_dedup_compact_b8
    dq kn_qk_rope_kv_bf16
    dq kn_gqa_verify_bf16_fused
    dq kn_moe_grouped_dn_n256_tdm
    dq kn_lamport_ar_8gpu_bf16
    dq kn_lamport_ag_8gpu
    dq kn_split_router_preexp_b8
    dq kn_moe_grouped_gu_swiglu_n128_tdm_q4
    dq kn_gemm_bf16_wmma_n128_tdm
    dq kn_lamport_ar_8gpu_b128
    dq kn_lamport_ag_8gpu_b128
    dq kn_moe_grouped_bf16_n128_tdm
    dq kn_lamport_moe_finalize_8gpu_b128
    dq kn_embed_lookup_b8
    dq kn_lamport_ar_attn_tail_b8
    dq kn_lamport_ag_postffn_tail_b8
    dq kn_gqa_verify_splitkv_bf16
    dq kn_gqa_splitkv_merge_bf16
    dq kn_reduce_split_qkvg_b8
    dq kn_reduce_router_dedup_b8
    dq kn_reduce_lamport_ag_norm_q4_b8
    dq kn_embed_lookup_b16
    dq kn_reduce_router_dedup_b16
    dq kn_moe_grouped_gu_swiglu_n64_tdm3_q4
    dq kn_moe_grouped_dn_n64_tdm3
    dq kn_reduce_qkvg_rope_kv_bf16
    dq kn_reduce_qkvg_rope_kv_fp8
    dq kn_gqa_verify_splitkv_fp8
    dq kn_attn_tail_local_b8
    dq kn_moe_norm_scatter_local_b8
    dq kn_reduce_lamport_ag_64wg_b128
    dq kn_postffn_tail_local_b8
    dq kn_preexp_norm_q4_local_b8
    dq kn_gemm_bf16_wmma_n64_tdm3
    dq kn_lamport_ar_attn_tail_32wg_b8
    dq kn_lamport_moe_finalize_32wg_b8
    dq kn_moe_grouped_gu_highbw
    dq kn_reduce_qkvg_rope_kv_bf16_w8g
    dq kn_gqa_splitkv_merge_bf16_w8g
    dq kn_moe_grouped_gu_highbw_pipe
    dq kn_moe_grouped_dn_n256_tdm_pipe
    dq kn_gemm_bf16_wmma_n64_tdm3_sig
    dq kn_lamport_ar_attn_tail_pipe_b8
    dq kn_lamport_ag_postffn_tail_pipe_b8
    dq kn_reduce_lamport_ag_norm_q4_pipe_b8
    dq kn_reduce_router_dedup_pipe_b8
    dq kn_lamport_ag_postffn_tail_1hop_b8
    dq kn_reduce_lamport_ag_norm_q4_1hop_b8
    dq kn_gqa_verify_splitkv_bf16_b8
    dq kn_moe_grouped_gu_highbw_persist
    dq kn_moe_grouped_dn_n256_tdm_persist
    dq kn_moe_grouped_bf16_gu_swiglu_tdm
    dq kn_moe_grouped_bf16_dn_bf16_tdm
    dq kn_lmhead_reduce_softcap_argmax
    dq kn_moe_grouped_gu_dn_mega
    dq kn_postexp_lamport_ag_mega_b8
    dq kn_oproj_lamport_ar_mega_b8
    dq kn_moe_router_muse_remap
    dq kn_reduce_router_dedup_b8_remap
    dq kn_lamport_ar_attn_tail_fast_b8
    dq kn_lamport_ag_postffn_tail_1hop_fast_b8
    dq kn_reduce_preexp_norm_q4_local_b8
    dq kn_reduce_postffn_tail_local_b8
    dq kn_reduce_lamport_ag_norm_q4_32wg_b8
    dq kn_lamport_ag_postffn_tail_32wg_b8
    dq kn_moe_grouped_gu_highbw_v2
    dq kn_gqa_verify_fused_w64g_bf16
    dq kn_moe_grouped_dn_n256_tdm_v2
    dq kn_reduce_router_dedup_preexp_33wg_b8
    dq kn_lamport_ag_postffn_tail_32wg_u4_b8
    dq kn_gqa_verify_fused_1k_bf16
    dq kn_gqa_verify_wmma_splitkv_bf16
    dq kn_gqa_verify_wmma_splitkv_merge_bf16
    dq kn_moe_grouped_gu_highbw_v3
    dq kn_moe_grouped_dn_n256_tdm_v3
    dq kn_gemm_bf16_wmma_n64_w2_tdm
    dq kn_lamport_ar_attn_tail_64wg_b8
    dq kn_lamport_moe_finalize_32wg_dev_b8
    dq kn_reduce_router_dedup_preexp_33wg_dev_b8
    dq kn_lamport_ag_postffn_tail_32wg_u4_dev_b8
    dq kn_lxe_moe_gu_v3_pipe
    dq kn_lxe_moe_dn_v3_pipe
    dq kn_lmhead_screen_rescore_argmax

section .bss
alignb 64
g_n_gpus:           resd 1
g_n_shards:         resd 1
g_max_tokens:       resd 1
g_exp_per_gpu:      resd 1
g_vocab_per_gpu:    resd 1
g_q_per_gpu:        resd 1
g_kv_per_gpu:       resd 1
g_q_dim_per_gpu:    resd 1
g_kv_dim_per_gpu:   resd 1
g_dump_l01:         resd 1
g_model_dir:        resq 1
g_kern_dir:         resq 1
g_dflash2_dir:      resq 1
g_df_kern_dir:      resq 1
g_prompt_ids_path:  resq 1
g_prompt_len:       resd 1
g_serve_port:       resd 1

alignb 64
g_kern_va:          resq (MUSE_MAX_GPUS * KID_COUNT)    ; [gpu * KID_COUNT + kid]

alignb 64
g_ws:               resb (MUSE_MAX_GPUS * MuseGpuWs_size)

alignb 64
; XGMI P2P HBM4 AllReduce buffers (kfd_mgpu_alloc_vram_p2p) + coherent GTT argmax
g_ar_partials:      resq MUSE_MAX_GPUS                  ; 8 x f32[8192] (per-GPU HBM4 P2P)
g_ag_partials:      resq MUSE_MAX_GPUS                  ; 8 x f32[8, 2048] (per-GPU HBM4 P2P AllGather slices)
g_ar_out:           resq 1                              ; f32[8192] (GPU0 HBM4 P2P)
g_argmax_vals:      resq 1                              ; f32[8] (shared GTT)
g_argmax_ids:       resq 1                              ; u32[8] (shared GTT)
g_barrier_flags:    resq 1                              ; u32[8] (coherent uncached GTT)
g_barrier_step:     resd 1                              ; monotonic device barrier counter

alignb 64
; Zero-Barrier 3-Slot Lamport P2P Inbox Rings (4 dedicated msg_bytes rings per GPU)
g_lamp_ar8k_inboxes:   resq MUSE_MAX_GPUS               ; 3 * 8 * 131072 = 3 MiB/GPU (Attn AR N=65536)
g_lamp_ar4k_inboxes:   resq MUSE_MAX_GPUS               ; 3 * 8 * 65536 = 1.5 MiB/GPU (MoE AR N=32768)
g_lamp_ag512_inboxes:  resq MUSE_MAX_GPUS               ; 3 * 8 * 8192 = 192 KiB/GPU (PreExp AG B=8, 512)
g_lamp_ag1024_inboxes: resq MUSE_MAX_GPUS               ; 3 * 8 * 16384 = 384 KiB/GPU (PostExp AG B=8, 1024)
g_lamp_ar8k_idx:       resd 1                           ; monotonic call counter for Attn AR ring
g_lamp_ar4k_idx:       resd 1                           ; monotonic call counter for MoE AR ring
g_lamp_ag512_idx:      resd 1                           ; monotonic call counter for PreExp AG ring
g_lamp_ag1024_idx:     resd 1                           ; monotonic call counter for PostExp AG ring

alignb 64
; Stage 8b: Pre-Baked 3-Slot PM4 INDIRECT_BUFFER Replay state for muse_forward_b8
g_b8_ib_va:            resq (MUSE_IB_SLOTS * MUSE_MAX_GPUS)          ; [slot * 8 + g] -> 512 KiB GTT IB VA
g_b8_ib_dw:            resd (MUSE_IB_SLOTS * MUSE_MAX_GPUS)          ; [slot * 8 + g] -> recorded dword count
g_b8_ib_ka_base:       resq MUSE_MAX_GPUS                            ; [g] -> 3 * 512 KiB persistent GTT kernargs
g_b8_ib_saved_ka:      resq MUSE_MAX_GPUS                            ; [g] -> saved MuseGpuWs.kernargs during rec
g_b8_ib_tok_ptrs:      resq (MUSE_IB_SLOTS * MUSE_MAX_GPUS)          ; [slot * 8 + g] -> &embed_ka.tok_ids[0]
g_b8_ib_pos_ptrs:      resq (MUSE_IB_SLOTS * MUSE_IB_MAX_POS_PATCHES); [slot * 1024 + i] -> &ka.base_pos
g_b8_ib_pos_cnt:       resd MUSE_IB_SLOTS                            ; [slot] -> number of base_pos patch entries
g_b8_ib_ready:         resd MUSE_IB_SLOTS                            ; [slot] -> 1 if slot recorded & valid
g_b8_ib_step:          resd 1                                        ; monotonic muse_forward_b8 step counter
g_b8_ib_recording:     resd 1                                        ; 1 while recording a slot (suppresses kicks)
g_b8_ib_cur_slot:      resd 1                                        ; active slot (0..2) being recorded
g_use_ib_replay:       resd 1                                        ; 1 if --ib-replay enabled (default 0 = live ring)
g_early_kick_head:     resd 1                                        ; P1 early doorbell head packets (0 = off)
g_draft_len:           resd 1                                        ; DFlash2 verify block size: 8 (default) or 16 (--draft-len 16)
g_use_tdm3:            resd 1                                        ; 1 if --tdm3 enabled (N64 3-stage TDM MoE)
g_use_fp8_kv:          resd 1                                        ; 1 if --fp8-kv enabled (OCP E4M3FN KV cache)
g_use_csbar:           resd 1                                        ; 1 if --csbar enabled (CS_PARTIAL_FLUSH-only barriers)
g_oproj_sk:            resd 1                                        ; o_proj split_k: 1, 2 (default), or 4 (--oproj-sk)
g_use_gqa_1pass:       resd 1                                        ; 1 if --gqa-1pass enabled (1-pass BF16 GQA, 0 merge)
g_use_coll_32wg:       resd 1                                        ; 1 if --coll-32wg enabled (32-WG fused collectives)
g_use_gu_highbw:       resd 1                                        ; 2=static HighBW (default), 1=persist (--gu-highbw), 0=N128
g_use_pipe:            resd 1                                        ; 1 if --pipe enabled (bar=0 atomic-flag pipelines)
g_use_moe_mega:        resd 1                                        ; 1 if --moe-mega enabled (single-kernel gu+dn!)
g_use_dense_mega:      resd 1                                        ; 1 if --dense-mega enabled (fuses #5 and #6)
g_dense_mega_gen:      resd 1                                        ; monotonic step_gen for --dense-mega (0 PCIe BAR writes!)
g_b8_ib_dm_cnt:        resd MUSE_IB_SLOTS                            ; count of dense-mega target_cnt patches per IB slot
g_b8_ib_dm_ptrs:       resq (MUSE_IB_SLOTS * 1024)                   ; pointers to target_cnt dwords in WB GTT kernargs
g_b8_ib_dm_wgs:        resd (MUSE_IB_SLOTS * 1024)                   ; total_wgs multiplier per patch (32 or 64*sk)
g_ep_remap_path:       resq 1                                        ; --ep-remap <file> path (15872B = 62x256)
g_ep_remap_gpu:        resq 1                                        ; 16 KiB shared GTT copy of ep_remap[62][256]
alignb 64
g_ep_remap_buf:        resb 16384                                    ; host copy of ep_remap[62][256]
g_ssq_scratch:         resq MUSE_MAX_GPUS                            ; 32 KiB/GPU local VRAM pre-filled 0x80000000
g_pipe_flags:          resq MUSE_MAX_GPUS                            ; 8 KiB/GPU VRAM_PUBLIC atomic completion flags

alignb 64
m_stat_buf:         resb STAT_BUF_SIZE
alignb 16
m_ts_start:         resq 2                              ; struct timespec
alignb 16
m_ts_end:           resq 2                              ; struct timespec
alignb 16
m_ts_t0:            resq 2
alignb 16
m_ts_t1:            resq 2
m_draft_ns:         resq 1
m_verify_ns:        resq 1
alignb 16
m_kpath_buf:        resb 512
alignb 16
m_num_buf:          resb 32
alignb 16
m_draft_ids:        resd MUSE_B16
alignb 16
m_target_preds:     resd MUSE_B16
alignb 64
g_prompt_buf:       resd 8192                   ; up to 8192 prompt tokens (32 KiB) for 8k/1k!

section .text
global _start
global muse_load_kernels
global muse_alloc_workspaces
global muse_allreduce_8gpu
global muse_forward_token
global muse_forward_b8
global muse_print_str
global muse_print_hex64
global muse_print_dec
global g_n_gpus
global g_dflash2_dir
global g_kern_dir
global g_vocab_per_gpu
global g_argmax_vals
global g_argmax_ids
global g_draft_len
global g_early_kick_head
global muse_serve_reset_lamport
global muse_serve_get_logits_local

; ============================================================================
; Minimal zero-libc stdout & decimal/hex/fixed-point helpers
; ============================================================================
muse_print_str:
    push rbx
    mov rbx,rdi
    xor edx,edx
.len:
    cmp byte [rbx + rdx],0
    je .wr
    inc rdx
    jmp .len
.wr:
    mov edi,1                   ; stdout
    mov rsi,rbx
    mov eax,SYS_write
    syscall
    pop rbx
    ret

muse_print_stderr:
    push rbx
    mov rbx,rdi
    xor edx,edx
.len:
    cmp byte [rbx + rdx],0
    je .wr
    inc rdx
    jmp .len
.wr:
    mov edi,2                   ; stderr
    mov rsi,rbx
    mov eax,SYS_write
    syscall
    pop rbx
    ret

; muse_handle_df_init_ret(rdi = signed 64-bit return from df_init) -> eax:
;   0 = ok (rdi >= 0)
;   1 = ordinary init error (logged; kfd_mgpu_fini called if not dry-run)
;   2 = GPU wait timeout (contextual stderr logged; NO fini -> caller holds idle)
global muse_handle_df_init_ret
muse_handle_df_init_ret:
    push rbx                    ; keep SysV 16-byte rsp alignment for all nested calls
    test rdi,rdi
    jns .ok
    cmp rdi,KFD_ERR_WAIT_TIMEOUT
    je .wait_hold
    mov rbx,rdi
    lea rdi,[m_df_init_err]
    call muse_print_str
    mov rdi,rbx
    call muse_print_hex64
    lea rdi,[m_nl]
    call muse_print_str
    cmp dword [g_st_dry_run],0
    jne .err_done
    call kfd_mgpu_fini
.err_done:
    mov eax,1
    pop rbx
    ret
.wait_hold:
    lea rdi,[m_df_init_wait_hold]
    call muse_print_stderr
    mov eax,2
    pop rbx
    ret
.ok:
    xor eax,eax
    pop rbx
    ret

muse_print_hex64:
    push rbx
    lea rbx,[m_num_buf]
    lea r8,[hex_digits]
    mov ecx,16
    mov r9,rdi
.lp:
    rol r9,4
    mov eax,r9d
    and eax,0xF
    mov al,[r8 + rax]
    mov [rbx],al
    inc rbx
    dec ecx
    jnz .lp
    mov byte [rbx],0
    lea rdi,[m_num_buf]
    call muse_print_str
    pop rbx
    ret

; Internal: m_print_hex32(edi = val) -> prints 8 lowercase hex digits
m_print_hex32:
    push rbx
    lea rbx,[m_num_buf]
    lea r8,[hex_digits]
    mov ecx,8
    mov r9d,edi
.lp:
    rol r9d,4
    mov eax,r9d
    and eax,0xF
    mov al,[r8 + rax]
    mov [rbx],al
    inc rbx
    dec ecx
    jnz .lp
    mov byte [rbx],0
    lea rdi,[m_num_buf]
    call muse_print_str
    pop rbx
    ret

; Internal: m_dump_f32_4(rdi = label, rsi = f32_ptr)
; Prints "<label><hex32_0> <hex32_1> <hex32_2> <hex32_3>\n"
m_dump_f32_4:
    push rbx
    push r12
    mov r12,rsi
    call muse_print_str
    xor ebx,ebx
.lp:
    cmp ebx,4
    jge .nl
    test ebx,ebx
    jz .no_sp
    lea rdi,[m_space]
    call muse_print_str
.no_sp:
    mov edi,[r12 + rbx*4]
    call m_print_hex32
    inc ebx
    jmp .lp
.nl:
    lea rdi,[m_nl]
    call muse_print_str
    pop r12
    pop rbx
    ret

muse_print_dec:
    push rbx
    mov rax,rdi
    lea rbx,[m_num_buf + 31]
    mov byte [rbx],0
    mov ecx,10
    test rax,rax
    jnz .lp
    dec rbx
    mov byte [rbx],'0'
    jmp .pr
.lp:
    test rax,rax
    jz .pr
    xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .lp
.pr:
    mov rdi,rbx
    call muse_print_str
    pop rbx
    ret

; Internal: m_print_fixed2(rdi = val_x100) -> prints "int.frac" with 2 decimals
m_print_fixed2:
    push rbx
    mov rax,rdi
    xor edx,edx
    mov rcx,100
    div rcx                     ; rax = int part, rdx = frac (0..99)
    mov rbx,rdx
    mov rdi,rax
    call muse_print_dec
    lea rdi,[m_dot]
    call muse_print_str
    cmp rbx,10
    jae .no_z
    lea rdi,[m_zero]
    call muse_print_str
.no_z:
    mov rdi,rbx
    call muse_print_dec
    pop rbx
    ret

; Internal: m_parse_u32(rdi=cstr) -> eax
m_parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; Internal: m_strcat(rdi=dst, rsi=src) -> rax (end of dst)
m_strcat:
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov byte [rdi],0
    mov rax,rdi
    ret

; Internal: m_streq(rdi=a, rsi=b) -> eax (1 if equal, 0 else)
m_streq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .no
    test al,al
    jz .yes
    inc rdi
    inc rsi
    jmp .lp
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; Internal: m_verify_loaded_weights -> eax (count of missing required pointers on GPU 0)
m_verify_loaded_weights:
    push rbx
    push r12
    xor ebx,ebx                 ; missing count

    ; Global tensors on GPU 0
    cmp qword [g_embed_tokens_vram],0
    jne .v1
    inc ebx
.v1:
    cmp qword [g_final_norm],0
    jne .v2
    inc ebx
.v2:
    cmp qword [g_lm_head],0
    jne .v_l0
    inc ebx

.v_l0:
    ; Layer 0 (BF16 experts + all 15 non-expert tensors)
    xor edi,edi
    xor esi,esi
    call st_get_layer
    mov r12,rax
    cmp qword [r12 + MuseLayer.input_layernorm],0
    jne .v_l0_1
    inc ebx
.v_l0_1:
    cmp qword [r12 + MuseLayer.pre_ffn_norm],0
    jne .v_l0_2
    inc ebx
.v_l0_2:
    cmp qword [r12 + MuseLayer.post_ffn_norm],0
    jne .v_l0_3
    inc ebx
.v_l0_3:
    cmp qword [r12 + MuseLayer.pre_expert_norm],0
    jne .v_l0_4
    inc ebx
.v_l0_4:
    cmp qword [r12 + MuseLayer.res_gate_attn],0
    jne .v_l0_5
    inc ebx
.v_l0_5:
    cmp qword [r12 + MuseLayer.res_gate_ffn],0
    jne .v_l0_6
    inc ebx
.v_l0_6:
    cmp qword [r12 + MuseLayer.q_proj],0
    jne .v_l0_7
    inc ebx
.v_l0_7:
    cmp qword [r12 + MuseLayer.k_proj],0
    jne .v_l0_8
    inc ebx
.v_l0_8:
    cmp qword [r12 + MuseLayer.v_proj],0
    jne .v_l0_9
    inc ebx
.v_l0_9:
    cmp qword [r12 + MuseLayer.attn_gate_proj],0
    jne .v_l0_10
    inc ebx
.v_l0_10:
    cmp qword [r12 + MuseLayer.o_proj],0
    jne .v_l0_11
    inc ebx
.v_l0_11:
    cmp qword [r12 + MuseLayer.router_w],0
    jne .v_l0_12
    inc ebx
.v_l0_12:
    cmp qword [r12 + MuseLayer.router_bias],0
    jne .v_l0_13
    inc ebx
.v_l0_13:
    cmp qword [r12 + MuseLayer.pre_expert_proj],0
    jne .v_l0_14
    inc ebx
.v_l0_14:
    cmp qword [r12 + MuseLayer.post_expert_proj],0
    jne .v_l0_15
    inc ebx
.v_l0_15:
    cmp qword [r12 + MuseLayer.exp_gate_w],0
    jne .v_l0_16
    inc ebx
.v_l0_16:
    cmp qword [r12 + MuseLayer.exp_up_w],0
    jne .v_l0_17
    inc ebx
.v_l0_17:
    cmp qword [r12 + MuseLayer.exp_dn_w],0
    jne .v_l0_18
    inc ebx
.v_l0_18:
    cmp qword [r12 + MuseLayer.post_expert_norm],0
    jne .v_l1
    inc ebx

.v_l1:
    ; Layer 1 (MXFP4 experts: weights + scales + post_expert_norm)
    xor edi,edi
    mov esi,1
    call st_get_layer
    mov r12,rax
    cmp qword [r12 + MuseLayer.exp_gate_w],0
    jne .v_l1_1
    inc ebx
.v_l1_1:
    cmp qword [r12 + MuseLayer.exp_gate_s],0
    jne .v_l1_2
    inc ebx
.v_l1_2:
    cmp qword [r12 + MuseLayer.exp_up_w],0
    jne .v_l1_3
    inc ebx
.v_l1_3:
    cmp qword [r12 + MuseLayer.exp_up_s],0
    jne .v_l1_4
    inc ebx
.v_l1_4:
    cmp qword [r12 + MuseLayer.exp_dn_w],0
    jne .v_l1_5
    inc ebx
.v_l1_5:
    cmp qword [r12 + MuseLayer.exp_dn_s],0
    jne .v_l1_6
    inc ebx
.v_l1_6:
    cmp qword [r12 + MuseLayer.post_expert_norm],0
    jne .v_l61
    inc ebx

.v_l61:
    ; Layer 61 (BF16 experts + post_expert_norm)
    xor edi,edi
    mov esi,(MS_N_LAYER - 1)
    call st_get_layer
    mov r12,rax
    cmp qword [r12 + MuseLayer.exp_gate_w],0
    jne .v_l61_1
    inc ebx
.v_l61_1:
    cmp qword [r12 + MuseLayer.exp_up_w],0
    jne .v_l61_2
    inc ebx
.v_l61_2:
    cmp qword [r12 + MuseLayer.exp_dn_w],0
    jne .v_l61_3
    inc ebx
.v_l61_3:
    cmp qword [r12 + MuseLayer.post_expert_norm],0
    jne .v_done
    inc ebx

.v_done:
    mov eax,ebx
    pop r12
    pop rbx
    ret

; Internal: m_get_ws(edi=gpu) -> rax (&g_ws[gpu])
m_get_ws:
    mov eax,edi
    shl eax,8                   ; * 256 (MuseGpuWs_size)
    lea rdx,[g_ws]
    add rax,rdx
    ret

; Internal: m_alloc_ka(edi=gpu, esi=bytes) -> rax (kernarg VA in GPU's pool)
m_alloc_ka:
    call m_get_ws
    mov r8d,esi
    add r8d,63
    and r8d,-64                 ; 64B-aligned slot size
    mov rdx,[rax + MuseGpuWs.ka_cursor]
    lea rcx,[rdx + r8]
    cmp rcx,MUSE_KERNARG_POOL_SZ
    jb .ok
    xor edx,edx
    mov rcx,r8
.ok:
    mov [rax + MuseGpuWs.ka_cursor],rcx
    mov rax,[rax + MuseGpuWs.kernargs]
    add rax,rdx
    ret

; Internal: m_get_kern(edi=gpu, esi=kid) -> rax (desc_va or 0)
m_get_kern:
    imul eax,edi,KID_COUNT
    add eax,esi
    lea rdx,[g_kern_va]
    mov rax,[rdx + rax*8]
    ret

; ============================================================================
; muse_load_kernels(rdi=kern_dir, esi=n_gpus) -> rax (loaded_count)
; Reads all 14 kernel .bin files into per-GPU KFD_ALLOC_GTT_EXEC buffers.
; ============================================================================
muse_load_kernels:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; kern_dir
    mov r13d,esi                ; n_gpus
    xor r14d,r14d               ; loaded count
    xor ebx,ebx                 ; kid = 0..KID_COUNT-1

.kid_lp:
    cmp ebx,KID_COUNT
    jge .done

    ; Build "<kern_dir>/<kernel_name>"
    lea rdi,[m_kpath_buf]
    mov rsi,r12
    call m_strcat
    mov rdi,rax
    lea rsi,[s_slash]
    call m_strcat
    mov rdi,rax
    lea r8,[k_name_tbl]
    mov rsi,[r8 + rbx*8]
    call m_strcat

    ; openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0)
    mov edi,AT_FDCWD
    lea rsi,[m_kpath_buf]
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .next_kid
    mov r15,rax                 ; fd

    ; fstat(fd, &m_stat_buf)
    mov edi,r15d
    lea rsi,[m_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .close_next
    mov rbp,[m_stat_buf + STAT_ST_SIZE_OFF]
    cmp rbp,256
    jb .close_next

    ; Allocate exec VRAM on GPU 0
    xor edi,edi
    lea rsi,[rbp + 4096]
    mov edx,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .close_next
    mov r8,rax                  ; gpu0_va

    push r8
    mov edi,r15d
    mov rsi,r8
    mov rdx,rbp
    mov eax,SYS_read
    syscall
    pop r8
    cmp rax,rbp
    jne .close_next

    ; Save GPU 0 desc_va
    lea r9,[g_kern_va]
    mov [r9 + rbx*8],r8
    mov rdi,r8
    lea rsi,[k_name_tbl]
    mov rsi,[rsi + rbx*8]
    call prof_register_kernel   ; profiler name table (no-op when off)

    ; Replicate executable binary to GPUs 1..n_gpus-1
    mov ecx,1
.rep_gpu:
    cmp ecx,r13d
    jge .rep_done
    push rcx
    push r8
    mov edi,ecx
    lea rsi,[rbp + 4096]
    mov edx,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_mgpu_alloc_vram
    pop r8
    pop rcx
    test rax,rax
    jz .close_next

    push rcx
    push r8
    push rax
    mov rdi,rax
    mov rsi,r8
    mov rcx,rbp
    rep movsb
    pop rax
    pop r8
    pop rcx

    imul edx,ecx,KID_COUNT
    add edx,ebx
    lea r9,[g_kern_va]
    mov [r9 + rdx*8],rax
    mov rdi,rax
    lea rsi,[k_name_tbl]
    mov rsi,[rsi + rbx*8]
    call prof_register_kernel
    inc ecx
    jmp .rep_gpu

.rep_done:
    inc r14d
.close_next:
    mov edi,r15d
    mov eax,SYS_close
    syscall
.next_kid:
    inc ebx
    jmp .kid_lp

.done:
    mov eax,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; muse_alloc_workspaces(edi=n_gpus) -> rax (0 ok, <0 err)
; Allocates per-GPU activation buffers, F32 KV caches, and shared AllReduce GTT.
; ============================================================================
muse_alloc_workspaces:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_gpus

    ; 1. XGMI P2P HBM4 AllReduce buffers (n_gpus per-GPU partials + GPU0 out, 512 KiB for B=16) + GTT argmax
    xor ebx,ebx
.ar_lp:
    cmp ebx,r12d                ; g = 0..n_gpus-1
    jge .ar_out_alloc
    mov edi,ebx                 ; owner_gpu = g
    mov rsi,(MUSE_B16 * MS_HIDDEN * 4) ; 512 KiB per partial in GPU g's HBM4 (covers B=1, B=8, B=16)
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err
    lea rdx,[g_ar_partials]
    mov [rdx + rbx*8],rax
    mov edi,ebx                 ; owner_gpu = g
    mov rsi,(MUSE_B16 * 2048 * 4) ; 128 KiB per AllGather slice in GPU g's HBM4 P2P
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err
    lea rdx,[g_ag_partials]
    mov [rdx + rbx*8],rax

    ; 3-slot Lamport P2P inbox slab (0xA20000 = 10.125 MiB/GPU; fits both B=8 and B=16):
    ; +0x000000: ar8k (6 MiB, B=8 slot=1 MiB, B=16 slot=2 MiB)
    ; +0x600000: ar4k (3 MiB, B=8 slot=512 KiB, B=16 slot=1 MiB)
    ; +0x900000: ag512 (384 KiB, B=8 slot=64 KiB, B=16 slot=128 KiB)
    ; +0x960000: ag1024(768 KiB, B=8 slot=128 KiB, B=16 slot=256 KiB)
    ; Pre-initialize EVERY dword to SENT2 = 0x80008000 (-0.0, -0.0 BF16 sentinel)
    mov edi,ebx
    mov rsi,0xA20000
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err
    mov r8,rax
    mov rdi,r8
    mov eax,0x80008000
    mov ecx,(0xA20000 / 4)
    rep stosd
    sfence
    lea rdx,[g_lamp_ar8k_inboxes]
    mov [rdx + rbx*8],r8
    lea r9,[r8 + 0x600000]
    lea rdx,[g_lamp_ar4k_inboxes]
    mov [rdx + rbx*8],r9
    lea r9,[r8 + 0x900000]
    lea rdx,[g_lamp_ag512_inboxes]
    mov [rdx + rbx*8],r9
    lea r9,[r8 + 0x960000]
    lea rdx,[g_lamp_ag1024_inboxes]
    mov [rdx + rbx*8],r9

    ; Lever #3: 32 KiB local VRAM ssq_scratch per GPU pre-filled 0x80000000 (+0x0000 ar8k 1536B, +0x1000 ar4k 24576B)
    mov edi,ebx
    mov rsi,0x8000
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov rdi,rax
    push rax
    mov eax,0x80000000
    mov ecx,(0x8000 / 4)
    rep stosd
    sfence
    pop rax
    lea rdx,[g_ssq_scratch]
    mov [rdx + rbx*8],rax

    ; 16 KiB/GPU VRAM_PUBLIC atomic completion flags (+0x0000 MoE 60*128B, +0x2000 Dense 4-edge 62*64B)
    mov edi,ebx
    mov rsi,0x4000
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov rdi,rax
    push rax
    xor eax,eax
    mov ecx,(0x4000 / 8)
    rep stosq
    sfence
    pop rax
    lea rdx,[g_pipe_flags]
    mov [rdx + rbx*8],rax

    inc ebx
    jmp .ar_lp

.ar_out_alloc:
    mov dword [g_lamp_ar8k_idx],0
    mov dword [g_lamp_ar4k_idx],0
    mov dword [g_lamp_ag512_idx],0
    mov dword [g_lamp_ag1024_idx],0
    mov dword [g_b8_ib_ready + 0*4],0
    mov dword [g_b8_ib_ready + 1*4],0
    mov dword [g_b8_ib_ready + 2*4],0
    mov dword [g_b8_ib_pos_cnt + 0*4],0
    mov dword [g_b8_ib_pos_cnt + 1*4],0
    mov dword [g_b8_ib_pos_cnt + 2*4],0
    mov dword [g_b8_ib_step],0
    mov dword [g_b8_ib_recording],0
    mov dword [g_b8_ib_cur_slot],0
    xor edi,edi                 ; owner_gpu = 0 (HBM4 XGMI P2P mapped to all GPUs)
    mov rsi,(MUSE_B16 * MS_HIDDEN * 4)
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err
    mov [g_ar_out],rax

    mov rdi,4096
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .err
    mov [g_argmax_vals],rax
    add rax,1024                ; covers 8 GPUs * 16 tokens * 4B = 512B (2x headroom)
    mov [g_argmax_ids],rax

    ; Coherent uncached GTT barrier flags (u32[8] zeroed, monotonic step counter = 0)
    mov rdi,4096
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .err
    mov [g_barrier_flags],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,8
    rep stosq
    sfence
    mov dword [g_barrier_step],0

    ; Compute per-layer BF16 KV plane bytes = MUSE_MAX_SEQ_LEN * kv_heads_per_gpu * 64 * 2
    mov eax,[g_kv_per_gpu]
    test eax,eax
    jnz .kv_sz_ok
    mov eax,MS_KV_PER_GPU
.kv_sz_ok:
    mov r15d,eax
    shl r15,7                   ; * 128 (64 BF16s = 128B per head)
    imul r15,r15,MUSE_MAX_SEQ_LEN ; bytes per K or V cache plane per layer

    ; 2. Per-GPU activation buffers + kernarg ring + KV cache
    xor ebx,ebx
.gpu_lp:
    cmp ebx,r12d
    jge .ok

    mov edi,ebx
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    ; Single 48 MiB public VRAM slab for per-GPU activations (covers B=1, B=8, and B=16 dedup MoE, TP8 & TP4)
    mov edi,ebx
    mov rsi,0x3000000
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err

    mov [rbp + MuseGpuWs.x_hidden],rax
    add rax,0x80000             ; +512 KiB (f32[16, 8192])
    mov [rbp + MuseGpuWs.x_norm],rax
    add rax,0x80000             ; +512 KiB (f32[16, 8192])
    mov [rbp + MuseGpuWs.x_bf16],rax
    add rax,0x40000             ; +256 KiB (bf16[16, 8192])
    mov [rbp + MuseGpuWs.qkv_buf],rax
    add rax,0x40000             ; +256 KiB (f32[16, 2560])
    mov [rbp + MuseGpuWs.q_rot],rax
    add rax,0x40000             ; +256 KiB (f32[16, 2048])
    mov [rbp + MuseGpuWs.attn_gate],rax
    add rax,0x40000             ; +256 KiB (f32[16, 2048])
    mov [rbp + MuseGpuWs.attn_out],rax
    add rax,0x40000             ; +256 KiB (f32[16, 2048])
    mov [rbp + MuseGpuWs.moe_pre],rax
    add rax,0x40000             ; +256 KiB (f32[16, 4096])
    mov [rbp + MuseGpuWs.moe_post],rax
    add rax,0x40000             ; +256 KiB (f32[16, 4096])
    mov [rbp + MuseGpuWs.router_logits],rax
    add rax,0x10000             ; +64 KiB (f32[16, 256])
    mov [rbp + MuseGpuWs.topk_ids],rax
    add rax,0x1000              ; +4 KiB (i32[16, 8])
    mov [rbp + MuseGpuWs.topk_weights],rax
    add rax,0xF000              ; +60 KiB (f32[16, 8])
    mov [rbp + MuseGpuWs.expert_gu_out],rax
    add rax,0x40000             ; +256 KiB (gate[8,4096] | up[8,4096])
    mov [rbp + MuseGpuWs.expert_act],rax
    add rax,0x20000             ; +128 KiB (f32[8,4096])
    mov [rbp + MuseGpuWs.expert_fp4],rax
    add rax,0x10000             ; +64 KiB (u8[16,2048] = 32 KiB + room)
    mov [rbp + MuseGpuWs.expert_scale],rax
    add rax,0x10000             ; +64 KiB (u8[16,128] = 2 KiB + room)
    mov [rbp + MuseGpuWs.expert_dn_out],rax
    add rax,0x20000             ; +128 KiB (f32[8,4096])
    mov [rbp + MuseGpuWs.logits_local],rax
    add rax,0x400000            ; +4 MiB (covers f32[16, 50512] = 3.08 MiB)
    mov [rbp + MuseGpuWs.sk_partials],rax
    add rax,0x1000000           ; +16 MiB (covers sk=4 * B=16 * 50512 = 12.33 MiB)
    mov [rbp + MuseGpuWs.b8_exp_act],rax
    add rax,0x800000            ; +8 MiB (f32[32, 16, 4096])
    mov [rbp + MuseGpuWs.b8_exp_dn],rax
    add rax,0x800000            ; +8 MiB (f32[32, 16, 4096])
    mov [rbp + MuseGpuWs.b8_exp_fp4],rax
    add rax,0x400000            ; +4 MiB (covers u8[32,16,2048]=1MiB & L0/L61 bf16[24,16,4096]=3MiB!)
    mov [rbp + MuseGpuWs.b8_exp_scale],rax
    add rax,0x20000             ; +128 KiB (u8[32, 16, 128] = 64 KiB + room)
    mov [rbp + MuseGpuWs.b8_active_ids],rax
    add rax,0x1000              ; +4 KiB (i32[32]; keep b8_w_table == b8_active_ids + 0x1000!)
    mov [rbp + MuseGpuWs.b8_w_table],rax ; +4 KiB (f32[32, 16] = 2 KiB); ~43.63 MiB < 48 MiB slab

    ; VRAM kernarg ring
    mov edi,ebx
    mov rsi,MUSE_KERNARG_POOL_SZ
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov [rbp + MuseGpuWs.kernargs],rax
    mov qword [rbp + MuseGpuWs.ka_cursor],0

    ; Stage 8b: only allocate 3-slot persistent GTT kernargs & PM4 IBs when --ib-replay is enabled
    cmp dword [g_use_ib_replay],0
    je .ib_alloc_done

    ; Stage 8b: 3-slot persistent VRAM kernarg slab (3 * 512 KiB = 1.5 MiB/GPU, HIP_FORCE_DEV_KERNARG=1!)
    mov edi,ebx
    mov rsi,(MUSE_IB_SLOTS * MUSE_IB_KA_SLOT_SZ)
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    lea rdx,[g_b8_ib_ka_base]
    mov [rdx + rbx*8],rax

    ; Stage 8b: 3-slot pre-baked PM4 Indirect Buffers (512 KiB/GPU/slot)
    xor r13d,r13d               ; slot = 0..2
.ib_alloc_lp:
    cmp r13d,MUSE_IB_SLOTS
    jge .ib_alloc_done
    mov edi,ebx
    mov rsi,MUSE_IB_MAX_BYTES
    call kfd_mgpu_ib_alloc
    test rax,rax
    jz .err
    mov ecx,r13d
    shl ecx,3                   ; slot * 8
    add ecx,ebx                 ; slot * 8 + g
    lea rdx,[g_b8_ib_va]
    mov [rdx + rcx*8],rax
    lea rdx,[g_b8_ib_dw]
    mov dword [rdx + rcx*4],0
    inc r13d
    jmp .ib_alloc_lp
.ib_alloc_done:

    ; Per-layer F32 KV cache: 62 * 2 * r15 bytes contiguous VRAM per GPU
    mov rsi,r15
    imul rsi,rsi,(MS_N_LAYER * 2)
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r13,rax                 ; kv_base
    xor r14d,r14d               ; il = 0..61
.kv_lp:
    cmp r14d,MS_N_LAYER
    jge .next_gpu
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rax + MuseLayer.kv_cache_k],r13
    add r13,r15
    mov [rax + MuseLayer.kv_cache_v],r13
    add r13,r15
    inc r14d
    jmp .kv_lp

.next_gpu:
    inc ebx
    jmp .gpu_lp

.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_xgmi_barrier_all -> rax (0 ok, <0 err)
; Enqueues device-side k_xgmi_barrier_8gpu on ALL active GPUs via
; kfd_mgpu_enqueue_sys (flushing prior HBM4 writes via CS_PARTIAL_FLUSH +
; ACQUIRE_MEM(SYS)) and rings all BAR2 doorbells via kfd_mgpu_kick_all.
; Zero host wait!
; ============================================================================
m_xgmi_barrier_all:
    push rbx
    push r12
    push r13

    mov r12d,[g_barrier_step]
    inc r12d
    mov [g_barrier_step],r12d

    xor ebx,ebx                 ; g = 0..n_gpus-1
.bar_lp:
    cmp ebx,[g_n_gpus]
    jge .bar_kick

    mov edi,ebx
    mov esi,KID_XGMI_BARRIER_8GPU
    call m_get_kern
    test rax,rax
    jz .bar_err
    mov r13,rax                 ; desc_va

    ; 24B kernarg: +00 flags_va, +08 my_rank, +0C step_id, +10 n_gpus, +14 pad
    mov edi,ebx
    mov esi,24
    call m_alloc_ka
    mov rdx,[g_barrier_flags]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],ebx
    mov [rax + 0x0C],r12d
    mov ecx,[g_n_gpus]
    mov [rax + 0x10],ecx
    mov dword [rax + 0x14],0

    ; Launch 1 Wave32 via kfd_mgpu_enqueue_sys (CS_PARTIAL_FLUSH + ACQUIRE_MEM(SYS))
    mov edi,ebx
    mov rsi,r13
    mov rdx,rax
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    inc ebx
    jmp .bar_lp

.bar_kick:
    call kfd_mgpu_kick_all
    xor eax,eax
    jmp .bar_ret
.bar_err:
    mov rax,-1
.bar_ret:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; muse_allreduce_8gpu(edi = n_elems) -> rax (0 ok, <0 err)
; muse_allreduce_8gpu_nobar2(edi = n_elems) -> rax (0 ok, <0 err)
; Device-side zero-host-sync AllReduce:
; 1. m_xgmi_barrier_all (all GPUs flush g_ar_partials[g] & rendezvous on GPU)
; 2. GPU 0 runs k_allreduce_8gpu / k_allreduce_4gpu via kfd_mgpu_enqueue_sys
; 3. m_xgmi_barrier_all (skipped in _nobar2 when GPU 0 immediately runs
; post_attn_norm on g_ar_out before the shared XGMI barrier!)
; ============================================================================
muse_allreduce_8gpu_nobar2:
    mov r10d,1                  ; skip_bar2 = 1
    jmp muse_allreduce_8gpu.common

muse_allreduce_8gpu:
    xor r10d,r10d               ; skip_bar2 = 0
.common:
    push rbx
    push r12
    push r13
    mov r12d,edi                ; n_elems
    mov r13d,r10d               ; skip_bar2

    cmp dword [g_n_gpus],4
    je .try_4gpu
    cmp dword [g_n_gpus],8
    jne .cpu_fallback

    ; 8-GPU hardware AllReduce kernel on GPU 0 (check kernels exist first)
    xor edi,edi
    mov esi,KID_ALLREDUCE_8GPU
    call m_get_kern
    test rax,rax
    jz .cpu_fallback
    mov rbx,rax                 ; desc_va

    ; Barrier #1: flush all GPUs' g_ar_partials[g] to HBM4 and rendezvous on device
    call m_xgmi_barrier_all
    test rax,rax
    js .cpu_fallback

    ; Build 80-byte kernarg: +00 out, +08..+40 p0..p7, +48 N
    xor edi,edi
    mov esi,80
    call m_alloc_ka
    mov rdx,[g_ar_out]
    mov [rax + 0x00],rdx
    lea r8,[g_ar_partials]
    mov r9,[r8 + 0*8]
    mov [rax + 0x08],r9
    mov r9,[r8 + 1*8]
    mov [rax + 0x10],r9
    mov r9,[r8 + 2*8]
    mov [rax + 0x18],r9
    mov r9,[r8 + 3*8]
    mov [rax + 0x20],r9
    mov r9,[r8 + 4*8]
    mov [rax + 0x28],r9
    mov r9,[r8 + 5*8]
    mov [rax + 0x30],r9
    mov r9,[r8 + 6*8]
    mov [rax + 0x38],r9
    mov r9,[r8 + 7*8]
    mov [rax + 0x40],r9
    mov [rax + 0x48],r12d

    ; Enqueue via kfd_mgpu_enqueue_sys so GPU 0 invalidates L2 before peer HBM4 loads
    mov ecx,r12d
    shr ecx,2
    xor edi,edi                 ; GPU 0
    mov rsi,rbx                 ; desc_va
    mov rdx,rax                 ; kernarg_va
    mov r8d,64                  ; block_x
    xor r9d,r9d                 ; lds_bytes
    call kfd_mgpu_enqueue_sys

    ; Barrier #2: GPU 0 flushes g_ar_out to HBM4 & all GPUs rendezvous + kick
    ; (skipped in muse_allreduce_8gpu_nobar2 when GPU 0 immediately runs post_attn_norm)
    test r13d,r13d
    jnz .skip_bar2_8
    call m_xgmi_barrier_all
    jmp .ret
.skip_bar2_8:
    xor eax,eax
    jmp .ret

.try_4gpu:
    xor edi,edi
    mov esi,KID_ALLREDUCE_4GPU
    call m_get_kern
    test rax,rax
    jz .cpu_fallback
    mov rbx,rax

    call m_xgmi_barrier_all
    test rax,rax
    js .cpu_fallback

    ; Build 48-byte kernarg: +00 out, +08..+20 p0..p3, +28 N
    xor edi,edi
    mov esi,48
    call m_alloc_ka
    mov rdx,[g_ar_out]
    mov [rax + 0x00],rdx
    lea r8,[g_ar_partials]
    mov r9,[r8 + 0*8]
    mov [rax + 0x08],r9
    mov r9,[r8 + 1*8]
    mov [rax + 0x10],r9
    mov r9,[r8 + 2*8]
    mov [rax + 0x18],r9
    mov r9,[r8 + 3*8]
    mov [rax + 0x20],r9
    mov [rax + 0x28],r12d

    mov ecx,r12d
    shr ecx,2
    xor edi,edi
    mov rsi,rbx
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    test r13d,r13d
    jnz .skip_bar2_4
    call m_xgmi_barrier_all
    jmp .ret
.skip_bar2_4:
    xor eax,eax
    jmp .ret

.cpu_fallback:
    ; Host-sync fallback for non-4/8 GPU counts
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret
    ; Exact host-side F32 reduction over g_ar_partials[0..n_gpus-1] -> g_ar_out
    mov r8,[g_ar_out]
    lea r9,[g_ar_partials]
    xor ecx,ecx                 ; i = 0..n_elems-1
.fb_lp:
    cmp ecx,r12d
    jge .fb_ok
    vxorps xmm0,xmm0,xmm0
    xor edx,edx                 ; g = 0..n_gpus-1
.fb_g:
    cmp edx,[g_n_gpus]
    jge .fb_st
    mov r10,[r9 + rdx*8]
    vaddss xmm0,xmm0,dword [r10 + rcx*4]
    inc edx
    jmp .fb_g
.fb_st:
    vmovss dword [r8 + rcx*4],xmm0
    inc ecx
    jmp .fb_lp
.fb_ok:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_allgather_8gpu_all(edi=B, esi=slice_dim, edx=dst_ws_off) -> rax
; Device-side XGMI P2P AllGather:
; 1. m_xgmi_barrier_all (flushes all GPUs' g_ag_partials[g] to HBM4)
; 2. All 8 GPUs run k_allgather_8gpu via kfd_mgpu_enqueue_sys into ws[g]+dst_ws_off
; ============================================================================
m_allgather_8gpu_all:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                ; B
    mov r13d,esi                ; slice_dim (512 or 1024)
    mov r14d,edx                ; dst_ws_off in MuseGpuWs

    call m_xgmi_barrier_all
    test rax,rax
    js .ret

    xor ebx,ebx                 ; g = 0..n_gpus-1
.gpu_lp:
    cmp ebx,[g_n_gpus]
    jge .ok

    mov edi,ebx
    mov esi,KID_ALLGATHER_8GPU
    call m_get_kern
    test rax,rax
    jz .err
    mov r15,rax                 ; desc_va

    mov edi,ebx
    call m_get_ws
    mov r10,[rax + r14]         ; out_ptr = ws[g] + dst_ws_off

    ; 80B kernarg: +00 out_ptr, +08..+40 p0..p7, +48 B, +4C slice_dim
    push r10
    mov edi,ebx
    mov esi,80
    call m_alloc_ka
    pop r10
    mov [rax + 0x00],r10
    lea r8,[g_ag_partials]
    mov r9,[r8 + 0*8]
    mov [rax + 0x08],r9
    mov r9,[r8 + 1*8]
    mov [rax + 0x10],r9
    mov r9,[r8 + 2*8]
    mov [rax + 0x18],r9
    mov r9,[r8 + 3*8]
    mov [rax + 0x20],r9
    mov r9,[r8 + 4*8]
    mov [rax + 0x28],r9
    mov r9,[r8 + 5*8]
    mov [rax + 0x30],r9
    mov r9,[r8 + 6*8]
    mov [rax + 0x38],r9
    mov r9,[r8 + 7*8]
    mov [rax + 0x40],r9
    mov [rax + 0x48],r12d
    mov [rax + 0x4C],r13d

    ; grid_x = B * 8 * (slice_dim / 256) * 64 = B * (slice_dim * 2), block_x = 64, lds = 0
    mov ecx,r13d
    shl ecx,1
    imul ecx,r12d
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    inc ebx
    jmp .gpu_lp

.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_rmsnorm_bf16_gpu(edi=gpu, rsi=y_bf16, rdx=y_f32, rcx=x_in,
; r8=w_bf16, r9d=dim, r10d=eps_f32, r11d=(B<<8)|flags)
; Enqueues k_rmsnorm_bf16_fused (48B kernarg) on one GPU.
; ============================================================================
m_dispatch_rmsnorm_bf16_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; y_bf16
    mov [rsp+16],rdx            ; y_f32 (0 = skip F32 stores)
    mov [rsp+24],rcx            ; x_in
    mov [rsp+32],r8             ; w_bf16
    mov [rsp+40],r9d            ; dim
    mov [rsp+44],r10d           ; eps_f32
    mov r12d,r11d
    and r12d,0xFF               ; flags
    mov r13d,r11d
    shr r13d,8                  ; B

    test r12d,MS_NORM_WEIGHTLESS
    jnz .w_ok
    cmp qword [rsp+32],0
    jz .done
.w_ok:
    mov edi,[rsp+0]
    mov esi,KID_RMSNORM_BF16_FUSED
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    ; 48B kernarg: +00 y_bf16, +08 y_f32, +10 x_in, +18 w_bf16, +20 dim, +24 eps, +28 flags, +2C pad
    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx
    mov rdx,[rsp+24]
    mov [rax + 0x10],rdx
    mov rdx,[rsp+32]
    mov [rax + 0x18],rdx
    mov ecx,[rsp+40]
    mov [rax + 0x20],ecx
    mov ecx,[rsp+44]
    mov [rax + 0x24],ecx
    mov [rax + 0x28],r12d
    mov dword [rax + 0x2C],0

    ; Launch: block_x=256, grid_x=B*256, lds=32
    mov ecx,r13d
    shl ecx,8
    mov edi,[rsp+0]
    mov rsi,rbx
    mov rdx,rax
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue

.done:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_res_gate_b8_gpu(edi=gpu, rsi=x_io, rdx=y_in, rcx=gate_w, r8d=use_sys)
; Enqueues batched B=8 k_res_gate_b8 (32B kernarg, 1 dispatch for all 8 tokens).
; ============================================================================
m_dispatch_res_gate_b8_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; x_io
    mov r14,rdx                 ; y_in
    mov r15,rcx                 ; gate_w
    mov ebx,r8d                 ; use_sys

    test r15,r15
    jz .done

    mov edi,r12d
    mov esi,KID_RES_GATE_B8
    call m_get_kern
    test rax,rax
    jz .done
    push rax                    ; desc_va

    mov edi,r12d
    mov esi,32
    call m_alloc_ka
    mov [rax + 0x00],r13
    mov [rax + 0x08],r14
    mov [rax + 0x10],r15
    mov dword [rax + 0x18],MS_HIDDEN
    mov dword [rax + 0x1C],MS_INV_RES_TEMP_F32

    pop rsi                     ; desc_va
    mov edi,r12d
    mov rdx,rax
    mov ecx,(MUSE_B8 * MS_HIDDEN)
    mov r8d,64
    xor r9d,r9d
    test ebx,ebx
    jnz .enq_sys
    call kfd_mgpu_enqueue
    jmp .done
.enq_sys:
    call kfd_mgpu_enqueue_sys
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_router_gemv_b8_gpu(edi=gpu, esi=layer_idx)
; Enqueues batched B=8 k_router_gemv_b8 (reads W_router ONCE for all 8 tokens).
; ============================================================================
m_dispatch_router_gemv_b8_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; gpu
    mov r13d,esi                ; layer_idx

    mov edi,r12d
    mov esi,KID_ROUTER_GEMV_B8
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    mov edi,r12d
    mov esi,r13d
    call st_get_layer
    mov r14,[rax + MuseLayer.router_w]
    test r14,r14
    jz .done

    mov edi,r12d
    call m_get_ws
    mov rbp,rax

    ; 32B kernarg: +00 out_f32, +08 W_f32, +10 x_f32, +18 M=256, +1C K=8192
    mov edi,r12d
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.router_logits]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r14
    mov rdx,[rbp + MuseGpuWs.x_norm]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_N_EXPERT
    mov dword [rax + 0x1C],MS_HIDDEN

    ; Launch: block_x=32, grid_x=256*32=8192, lds=0
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,(MS_N_EXPERT * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_router_gemv_b8_sk_gpu(edi=gpu, esi=layer_idx, rdx=partials_va, ecx=split_k)
; Enqueues Split-K batched B=8 k_router_gemv_b8_sk (M*split_k Wave32s, 40B kernarg).
; ============================================================================
m_dispatch_router_gemv_b8_sk_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                   ; 16B stack alignment
    mov r12d,edi                ; gpu
    mov r13d,esi                ; layer_idx
    mov r15,rdx                 ; partials_va
    mov ebp,ecx                 ; split_k

    mov edi,r12d
    mov esi,KID_ROUTER_GEMV_B8_SK
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    mov edi,r12d
    mov esi,r13d
    call st_get_layer
    mov r14,[rax + MuseLayer.router_w]
    test r14,r14
    jz .done

    mov edi,r12d
    call m_get_ws
    mov rdx,[rax + MuseGpuWs.x_norm]
    mov [rsp+0],rdx             ; save x_norm

    ; 40B kernarg: +00 partials_f32, +08 W_f32, +10 x_f32, +18 M=256, +1C K=8192, +20 split_k, +24 pad
    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    mov [rax + 0x00],r15
    mov [rax + 0x08],r14
    mov rdx,[rsp+0]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_N_EXPERT
    mov dword [rax + 0x1C],MS_HIDDEN
    mov [rax + 0x20],ebp
    mov dword [rax + 0x24],0

    ; Launch: block_x=32, grid_x=M*split_k*32, lds=0
    imul ecx,ebp,(MS_N_EXPERT * 32)
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_f32_to_bf16_gpu(edi=gpu, rsi=out_bf16, rdx=in_f32, ecx=N)
; Internal: m_dispatch_f32_to_bf16_gpu_sys(...) - uses kfd_mgpu_enqueue_sys
; Enqueues k_f32_to_bf16 (round-to-nearest-even) on one GPU.
; N must be even & multiple of 128 (e.g. 1024, 2048, 4096, 8192).
; ============================================================================
m_dispatch_f32_to_bf16_gpu_sys:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r10d,1                  ; use_sys = 1
    jmp m_dispatch_f32_to_bf16_gpu.common

m_dispatch_f32_to_bf16_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r10d,r10d               ; use_sys = 0
.common:
    push r10
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; out_bf16
    mov r14,rdx                 ; in_f32
    mov r15d,ecx                ; N

    mov edi,r12d
    mov esi,KID_F32_TO_BF16
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    ; 24B kernarg: +00 out_bf16, +08 in_f32, +10 N, +14 pad
    mov edi,r12d
    mov esi,24
    call m_alloc_ka
    mov [rax + 0x00],r13
    mov [rax + 0x08],r14
    mov [rax + 0x10],r15d
    mov dword [rax + 0x14],0

    ; grid_x = (N / 128) * 64, block_x = 64, lds_bytes = 0
    mov ecx,r15d
    shr ecx,7
    shl ecx,6
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    cmp qword [rsp],0
    jnz .enq_sys
    call kfd_mgpu_enqueue
    jmp .done
.enq_sys:
    call kfd_mgpu_enqueue_sys

.done:
    pop r10
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_f32_to_bf16_all(edi=n_elems, esi=src_ws_off, edx=dst_ws_off)
; Enqueues k_f32_to_bf16 on all GPUs (ws[src_ws_off] -> ws[dst_ws_off]).
; If esi < 0, reads from [g_ar_out] via kfd_mgpu_enqueue_sys (L2 invalidate!).
; ============================================================================
m_dispatch_f32_to_bf16_all:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                ; n_elems
    mov r13d,esi                ; src_ws_off (or -1 for g_ar_out)
    mov r14d,edx                ; dst_ws_off

    xor ebx,ebx
.gpu_lp:
    cmp ebx,[g_n_gpus]
    jge .done
    mov edi,ebx
    call m_get_ws
    mov rsi,[rax + r14]         ; out_bf16
    test r13d,r13d
    js .use_ar
    mov rdx,[rax + r13]         ; in_f32
    mov edi,ebx
    mov ecx,r12d
    call m_dispatch_f32_to_bf16_gpu
    jmp .next_g
.use_ar:
    mov rdx,[g_ar_out]
    mov edi,ebx
    mov ecx,r12d
    call m_dispatch_f32_to_bf16_gpu_sys
.next_g:
    inc ebx
    jmp .gpu_lp
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_bf16_gemm_gpu(edi=gpu, rsi=C_out, rdx=A_bf16, rcx=B_bf16, r8d=N, r9d=K)
; Internal: m_dispatch_bf16_gemm_gpu_nobar(...) - skips CS_PARTIAL_FLUSH+BAR
; Enqueues 2-stage double-buffered k_gemm_bf16_wmma_sk (M=1, split_k=1) on one GPU.
; ============================================================================
m_dispatch_bf16_gemm_gpu_nobar:
    mov r10d,1
    jmp m_dispatch_bf16_gemm_gpu.common

m_dispatch_bf16_gemm_gpu:
    xor r10d,r10d
.common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; A_bf16
    mov [rsp+24],r10d           ; nobar
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K

    test r12,r12
    jz .done

    mov edi,[rsp+0]
    mov esi,KID_GEMM_BF16_WMMA_N64
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax                 ; desc_va

    ; 48B kernarg: +00 C, +08 A, +10 B, +18 M=1, +1C N, +20 K, +24 split_k=1
    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov dword [rbx + 0x18],1
    mov [rbx + 0x1C],r13d
    mov [rbx + 0x20],r14d
    mov dword [rbx + 0x24],1

    ; grid_x = ((N + 63) / 64) * 1 * 128, block_x = 128, lds_bytes = 1024
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    shl ecx,7
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,128
    mov r9d,1024
    cmp dword [rsp+24],0
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar

.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_bf16_gemm_sk_stage1_gpu(edi=gpu, rsi=partials_va, rdx=A_bf16,
; rcx=B_bf16, r8d=N, r9d=K, r10d=nobar)
; Enqueues Split-K (sk=4) k_gemm_bf16_wmma_sk -> partials_va (with optional nobar).
; ============================================================================
m_dispatch_bf16_gemm_sk_stage1_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; partials_va
    mov [rsp+16],rdx            ; A_bf16
    mov [rsp+24],r10d           ; nobar
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K

    test r12,r12
    jz .done

    mov edi,[rsp+0]
    mov esi,KID_GEMM_BF16_WMMA_N64
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax                 ; desc_va

    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax        ; C_out = partials_va
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax        ; A_bf16
    mov [rbx + 0x10],r12        ; B_bf16
    mov dword [rbx + 0x18],1    ; M = 1
    mov [rbx + 0x1C],r13d       ; N
    mov [rbx + 0x20],r14d       ; K
    mov dword [rbx + 0x24],8    ; split_k = 8

    ; grid_x = ((N + 63) / 64) * 8 * 128, block_x = 128, lds_bytes = 1024
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    shl ecx,10                  ; * 8 * 128
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,128
    mov r9d,1024
    cmp dword [rsp+24],0
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar

.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_reduce_splitk_gpu(edi=gpu, rsi=C_out, rdx=partials_va,
; ecx=N, r8d=split_k, r9d=nobar)
; Enqueues k_reduce_splitk (partials_va -> C_out, with optional nobar).
; ============================================================================
m_dispatch_reduce_splitk_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; partials_va
    mov [rsp+24],r9d            ; nobar
    mov r12d,ecx                ; N
    mov r13d,r8d                ; split_k

    mov edi,[rsp+0]
    mov esi,KID_REDUCE_SPLITK
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    mov edi,[rsp+0]
    mov esi,32
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax        ; C_out
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax        ; partials
    mov [rbx + 0x10],r12d       ; total_elems = N
    mov [rbx + 0x14],r13d       ; split_k
    mov qword [rbx + 0x18],0

    ; grid_x = ((N + 255) / 256) * 64, block_x = 64, lds_bytes = 0
    mov ecx,r12d
    add ecx,255
    shr ecx,8
    shl ecx,6
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,64
    xor r9d,r9d
    cmp dword [rsp+24],0
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar

.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_bf16_gemm_sk_gpu(edi=gpu, rsi=C_out, rdx=A_bf16, rcx=B_bf16, r8d=N, r9d=K)
; Enqueues Split-K (sk=4) k_gemm_bf16_wmma_sk -> ws.sk_partials + k_reduce_splitk -> C_out.
; ============================================================================
m_dispatch_bf16_gemm_sk_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; A_bf16
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K

    test r12,r12
    jz .done

    mov edi,[rsp+0]
    call m_get_ws
    mov rbp,[rax + MuseGpuWs.sk_partials]
    mov [rsp+24],rbp            ; sk_partials VA

    mov edi,[rsp+0]
    mov esi,KID_GEMM_BF16_WMMA_N64
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax                 ; desc_va

    ; 1. k_gemm_bf16_wmma_n64 (M=1, split_k=4) -> sk_partials
    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rbx,rax

    mov [rbx + 0x00],rbp        ; C_out = sk_partials
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax        ; A_bf16
    mov [rbx + 0x10],r12        ; B_bf16
    mov dword [rbx + 0x18],1    ; M = 1
    mov [rbx + 0x1C],r13d       ; N
    mov [rbx + 0x20],r14d       ; K
    mov dword [rbx + 0x24],4    ; split_k = 4

    ; grid_x = ((N + 63) / 64) * 4 * 128, block_x = 128, lds_bytes = 1024
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    shl ecx,9                   ; * 4 * 128
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,128
    mov r9d,1024
    call kfd_mgpu_enqueue

    ; 2. k_reduce_splitk (total_elems=N, split_k=4) -> C_out
    mov edi,[rsp+0]
    mov esi,KID_REDUCE_SPLITK
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    mov edi,[rsp+0]
    mov esi,32
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax        ; C_out
    mov rax,[rsp+24]
    mov [rbx + 0x08],rax        ; partials = sk_partials
    mov [rbx + 0x10],r13d       ; total_elems = N
    mov dword [rbx + 0x14],4    ; split_k = 4
    mov qword [rbx + 0x18],0

    ; grid_x = ((N + 255) / 256) * 64, block_x = 64, lds_bytes = 0
    mov ecx,r13d
    add ecx,255
    shr ecx,8
    shl ecx,6
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_rmsnorm_gpu(edi=gpu, rsi=y_out, rdx=x_in, rcx=w_bf16,
; r8d=dim, r9d=eps_f32_bits, r10d=flags, r11d=B)
; Enqueues k_rmsnorm_muse (40B kernarg with +0x20 flags) on one GPU.
; ============================================================================
m_dispatch_rmsnorm_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; y_out
    mov r14,rdx                 ; x_in
    mov r15,rcx                 ; w_bf16 (0 allowed when MS_NORM_WEIGHTLESS)
    mov [rsp+0],r8d             ; dim
    mov [rsp+4],r9d             ; eps_f32
    mov [rsp+8],r10d            ; flags
    mov [rsp+12],r11d           ; B

    ; Require non-null w_bf16 unless MS_NORM_WEIGHTLESS is set
    test r10d,MS_NORM_WEIGHTLESS
    jnz .w_ok
    test r15,r15
    jz .done
.w_ok:
    mov edi,r12d
    mov esi,KID_RMSNORM
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    ; Allocate 40B kernarg: +00 y_out, +08 x_in, +10 w_bf16, +18 dim, +1C eps, +20 flags, +24 pad
    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    mov [rax + 0x00],r13
    mov [rax + 0x08],r14
    mov [rax + 0x10],r15
    mov ecx,[rsp+0]
    mov [rax + 0x18],ecx
    mov ecx,[rsp+4]
    mov [rax + 0x1C],ecx
    mov ecx,[rsp+8]
    mov [rax + 0x20],ecx
    mov dword [rax + 0x24],0

    ; Launch: block_x=256, grid_x=B*256, lds=32
    mov ecx,[rsp+12]
    shl ecx,8
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue

.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_rmsnorm_all(edi=dim, esi=eps_f32_bits, edx=in_off, ecx=out_off,
; r8d=layer_idx, r9d=w_field_off, r10d=flags)
; Enqueues k_rmsnorm_muse (40B kernarg, B=1) on all GPUs.
; layer_idx >= 0: uses g_layers[g][layer_idx] + w_field_off
; layer_idx == -1: uses g_final_norm[g]
; layer_idx == -2: weightless (w_bf16 = 0)
; ============================================================================
m_dispatch_rmsnorm_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; dim
    mov [rsp+4],esi             ; eps_f32
    mov [rsp+8],edx             ; in_off (in MuseGpuWs)
    mov [rsp+12],ecx            ; out_off (in MuseGpuWs)
    mov [rsp+16],r8d            ; layer_idx
    mov [rsp+20],r9d            ; w_field_off
    mov [rsp+24],r10d           ; flags

    xor r12d,r12d               ; g = 0..n_gpus-1
.lp:
    cmp r12d,[g_n_gpus]
    jge .done

    mov edi,r12d
    mov esi,KID_RMSNORM
    call m_get_kern
    test rax,rax
    jz .next
    mov r13,rax                 ; desc_va

    mov edi,r12d
    call m_get_ws
    mov r14,rax                 ; MuseGpuWs*

    ; Resolve weight VA
    mov eax,[rsp+16]
    cmp eax,-2
    je .use_weightless
    test eax,eax
    js .use_final_norm
    mov edi,r12d
    mov esi,eax
    call st_get_layer
    mov ecx,[rsp+20]
    mov r15,[rax + rcx]
    test r15,r15
    jz .next
    jmp .have_w
.use_final_norm:
    lea rax,[g_final_norm]
    mov r15,[rax + r12*8]
    test r15,r15
    jz .next
    jmp .have_w
.use_weightless:
    xor r15d,r15d
.have_w:

    ; Allocate 40B kernarg: +00 y_out, +08 x_in, +10 w_bf16, +18 dim, +1C eps, +20 flags, +24 pad
    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    mov rbx,rax

    mov ecx,[rsp+12]
    mov rdx,[r14 + rcx]
    mov [rbx + 0x00],rdx
    mov ecx,[rsp+8]
    mov rdx,[r14 + rcx]
    mov [rbx + 0x08],rdx
    mov [rbx + 0x10],r15
    mov eax,[rsp+0]
    mov [rbx + 0x18],eax
    mov eax,[rsp+4]
    mov [rbx + 0x1C],eax
    mov eax,[rsp+24]
    mov [rbx + 0x20],eax
    mov dword [rbx + 0x24],0

    ; Launch: block_x=256, grid_x=256 (B=1), lds=32
    mov edi,r12d
    mov rsi,r13
    mov rdx,rbx
    mov ecx,256
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue

.next:
    inc r12d
    jmp .lp
.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_residual_gate_all(edi=layer_idx, esi=gate_field_off, edx=y_ws_off)
; Enqueues k_residual_gate_muse on all GPUs:
; x_hidden[i] += sigmoid(bf16(gate_w[i]) / 0.3) * y[i]
; If y_ws_off < 0, uses [g_ar_out] as y_in.
; ============================================================================
m_dispatch_residual_gate_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                ; layer_idx
    mov r13d,esi                ; gate_field_off
    mov r14d,edx                ; y_ws_off (or -1 for g_ar_out)

    xor ebx,ebx                 ; g = 0..n_gpus-1
.lp:
    cmp ebx,[g_n_gpus]
    jge .done

    mov edi,ebx
    mov esi,KID_RESIDUAL_GATE
    call m_get_kern
    test rax,rax
    jz .next
    mov r15,rax                 ; desc_va

    mov edi,ebx
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov r8,[rax + r13]          ; gate_w_bf16
    test r8,r8
    jz .next

    ; 32B kernarg: +00 x_io, +08 y_in, +10 gate_w_bf16, +18 N=8192, +1C inv_temp
    push r8
    mov edi,ebx
    mov esi,32
    call m_alloc_ka
    pop r8

    mov rdx,[rbp + MuseGpuWs.x_hidden]
    mov [rax + 0x00],rdx
    test r14d,r14d
    js .use_ar
    mov rdx,[rbp + r14]
    jmp .set_y
.use_ar:
    mov rdx,[g_ar_out]
.set_y:
    mov [rax + 0x08],rdx
    mov [rax + 0x10],r8
    mov dword [rax + 0x18],MS_HIDDEN
    mov dword [rax + 0x1C],MS_INV_RES_TEMP_F32

    ; Launch: block_x=64, grid_x=8192, lds=0 (use SYS acquire when reading peer g_ar_out!)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,MS_HIDDEN
    mov r8d,64
    xor r9d,r9d
    test r14d,r14d
    js .enq_sys
    call kfd_mgpu_enqueue
    jmp .next
.enq_sys:
    call kfd_mgpu_enqueue_sys

.next:
    inc ebx
    jmp .lp
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_router_gemv_gpu(edi=gpu, esi=layer_idx)
; Internal: m_dispatch_router_gemv_gpu_nobar(edi=gpu, esi=layer_idx)
; Enqueues GPU k_router_gemv_f32: ws.router_logits = router_w[256,8192] . x_norm
; ZERO CPU WC BAR0 reads!
; ============================================================================
m_dispatch_router_gemv_gpu_nobar:
    mov r10d,1
    jmp m_dispatch_router_gemv_gpu.common

m_dispatch_router_gemv_gpu:
    xor r10d,r10d
.common:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12d,edi                ; gpu
    mov r13d,esi                ; layer_idx
    mov r15d,r10d               ; nobar

    mov edi,r12d
    mov esi,KID_ROUTER_GEMV_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    mov edi,r12d
    mov esi,r13d
    call st_get_layer
    mov r14,[rax + MuseLayer.router_w]
    test r14,r14
    jz .done

    mov edi,r12d
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    ; 32B kernarg: +00 out_f32, +08 W_f32, +10 x_f32, +18 M=256, +1C K=8192
    mov edi,r12d
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.router_logits]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r14
    mov rdx,[rbp + MuseGpuWs.x_norm]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_N_EXPERT
    mov dword [rax + 0x1C],MS_HIDDEN

    ; Launch: block_x=32, grid_x=256*32=8192, lds=0
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,(MS_N_EXPERT * 32)
    mov r8d,32
    xor r9d,r9d
    test r15d,r15d
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar

.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_expert_accum_all8_gpu(edi=gpu)
; Enqueues 1 SINGLE GPU k_expert_accum_all8_f32 into g_ar_partials[gpu] over
; all 8 slots of ws.expert_dn_out (replaces 8 dispatches + 7 barriers/layer!).
; ============================================================================
m_dispatch_expert_accum_all8_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; gpu

    mov edi,r12d
    mov esi,KID_EXPERT_ACCUM_ALL8_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    mov edi,r12d
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    ; 40B kernarg: +00 acc_out, +08 dn_base, +10 local_ids, +18 topk_w, +20 N, +24 slot_stride_bytes
    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    lea r8,[g_ar_partials]
    mov rdx,[r8 + r12*8]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_dn_out]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.topk_ids]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.topk_weights]
    mov [rax + 0x18],rdx
    mov dword [rax + 0x20],MS_MOE_HIDDEN
    mov dword [rax + 0x24],(MS_MOE_HIDDEN * 4)

    ; Launch: block_x=64, grid_x=(4096/256)*64=1024, lds=0
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,((MS_MOE_HIDDEN / 256) * 64)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_expert_accum_gpu(edi=gpu, rsi=in_ptr, edx=slot, ecx=first_flag)
; Enqueues GPU k_expert_accum_f32 into g_ar_partials[gpu] (ZERO CPU reads/writes!)
; ============================================================================
m_dispatch_expert_accum_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; in_f32
    mov r14d,ecx
    shl r14d,8
    or r14d,edx                 ; slot_and_flags = slot | (first_flag << 8)

    mov edi,r12d
    mov esi,KID_EXPERT_ACCUM_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax                 ; desc_va

    mov edi,r12d
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    ; 40B kernarg: +00 acc_f32, +08 in_f32, +10 local_ids, +18 topk_w, +20 N, +24 slot_and_flags
    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    lea r8,[g_ar_partials]
    mov rdx,[r8 + r12*8]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r13
    mov rdx,[rbp + MuseGpuWs.topk_ids]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.topk_weights]
    mov [rax + 0x18],rdx
    mov dword [rax + 0x20],MS_MOE_HIDDEN
    mov [rax + 0x24],r14d

    ; Launch: block_x=64, grid_x=(4096/256)*64=1024, lds=0
    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,((MS_MOE_HIDDEN / 256) * 64)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_embed_lookup(edi=token_id)
; Converts BF16 embed_tokens[token_id, 0..8191] -> F32 x_hidden on all GPUs.
; ============================================================================
m_embed_lookup:
    push rbx
    push r12
    mov r12d,edi                ; token_id

    xor ebx,ebx
.gpu_lp:
    cmp ebx,[g_n_gpus]
    jge .done
    lea rax,[g_embed_tokens_vram]
    mov r8,[rax + rbx*8]
    test r8,r8
    jz .next_g

    mov edi,ebx
    call m_get_ws
    mov r9,[rax + MuseGpuWs.x_hidden]

    ; row_ptr = r8 + token_id * MS_HIDDEN * 2
    mov rax,r12
    imul rax,rax,(MS_HIDDEN * 2)
    add r8,rax

    xor ecx,ecx
.el_lp:
    cmp ecx,MS_HIDDEN
    jge .next_g
    movzx eax,word [r8 + rcx*2]
    shl eax,16                  ; BF16 -> IEEE-754 F32
    mov [r9 + rcx*4],eax
    inc ecx
    jmp .el_lp
.next_g:
    inc ebx
    jmp .gpu_lp
.done:
    sfence
    pop r12
    pop rbx
    ret

; ============================================================================
; muse_forward_token(edi = token_id, esi = pos) -> eax (next_token_id or <0)
; Complete 62-layer Muse Spark B=1 single-token decode forward pass wiring all
; 14 gfx1250 kernels.
; ============================================================================
muse_forward_token:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                  ; local scratch (aligns stack to 16B)

    mov r12d,edi                ; token_id
    mov r13d,esi                ; pos

    ; 0. Embedding lookup into x_hidden on all GPUs + weightless embed_norm
    mov edi,r12d
    call m_embed_lookup

    mov edi,MS_HIDDEN
    mov esi,MS_RMS_EPS_F32
    mov edx,MuseGpuWs.x_hidden
    mov ecx,MuseGpuWs.x_hidden
    mov r8d,-2                  ; weightless (w_bf16 = 0)
    xor r9d,r9d
    mov r10d,MS_NORM_WEIGHTLESS
    call m_dispatch_rmsnorm_all

    ; Optional --dump-l01: print embed[0..3] hex F32 bits AFTER embed_norm from GPU 0 (pos == 0)
    cmp dword [g_dump_l01],0
    je .start_layers
    test r13d,r13d
    jnz .start_layers
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err
    xor edi,edi
    call m_get_ws
    mov rsi,[rax + MuseGpuWs.x_hidden]
    lea rdi,[m_dump_embed]
    call m_dump_f32_4

.start_layers:
    ; 1. 62-layer decoder loop (il = 0..61)
    xor r14d,r14d
.layer_lp:
    cmp r14d,MS_N_LAYER
    jge .final_stage

    ; --- 1a. Input RMSNorm (dim=8192, eps=1e-5f, ZERO_CENTER): x_hidden -> x_norm -> x_bf16 ---
    mov edi,MS_HIDDEN
    mov esi,MS_RMS_EPS_F32
    mov edx,MuseGpuWs.x_hidden
    mov ecx,MuseGpuWs.x_norm
    mov r8d,r14d
    mov r9d,MuseLayer.input_layernorm
    mov r10d,MS_NORM_ZERO_CENTER
    call m_dispatch_rmsnorm_all

    ; Cast x_norm (F32) -> x_bf16 (BF16) on GPU for Q/K/V/Gate BF16 WMMA projections
    mov edi,MS_HIDDEN
    mov esi,MuseGpuWs.x_norm
    mov edx,MuseGpuWs.x_bf16
    call m_dispatch_f32_to_bf16_all

    ; --- 1b. TP8/TP4 Attention: Q/K/V/Gate BF16 WMMA + RoPE/KV + GQA + AttnGate ---
    xor ebx,ebx                 ; g = 0..n_gpus-1
.attn_gpu:
    cmp ebx,[g_n_gpus]
    jge .attn_post_gate

    mov edi,ebx
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; save MuseLayer*

    ; 1b.1..1b.4 Parallel Q || K || V || AttnGate Split-K (sk=4) into 4 disjoint 64 KiB
    ; slices of ws.sk_partials (+0x00000, +0x10000, +0x20000, +0x30000) using NOBAR!
    ; Stage 1: 4 concurrent GEMMs (only Q waits for k_f32_to_bf16)
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.q_proj]
    mov r8d,[g_q_dim_per_gpu]
    mov r9d,MS_HIDDEN
    xor r10d,r10d                                   ; bar: waits for x_bf16
    call m_dispatch_bf16_gemm_sk_stage1_gpu

    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    add rsi,0x10000
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.k_proj]
    mov r8d,[g_kv_dim_per_gpu]
    mov r9d,MS_HIDDEN
    mov r10d,1                                      ; nobar: parallel with Q
    call m_dispatch_bf16_gemm_sk_stage1_gpu

    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    add rsi,0x20000
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.v_proj]
    mov r8d,[g_kv_dim_per_gpu]
    mov r9d,MS_HIDDEN
    mov r10d,1                                      ; nobar: parallel with Q, K
    call m_dispatch_bf16_gemm_sk_stage1_gpu

    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    add rsi,0x30000
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.attn_gate_proj]
    mov r8d,[g_q_dim_per_gpu]
    mov r9d,MS_HIDDEN
    mov r10d,1                                      ; nobar: parallel with Q, K, V
    call m_dispatch_bf16_gemm_sk_stage1_gpu

    ; Stage 2: 4 concurrent Split-K reductions (sk=8; 1st waits for ALL 4 GEMMs, rest NOBAR!)
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.qkv_buf]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov ecx,[g_q_dim_per_gpu]
    mov r8d,8
    xor r9d,r9d                                     ; bar: waits for Q, K, V, Gate
    call m_dispatch_reduce_splitk_gpu

    mov eax,[g_q_dim_per_gpu]
    shl eax,2
    mov rsi,[rbp + MuseGpuWs.qkv_buf]
    add rsi,rax
    mov edi,ebx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    add rdx,0x10000
    mov ecx,[g_kv_dim_per_gpu]
    mov r8d,8
    mov r9d,1                                       ; nobar
    call m_dispatch_reduce_splitk_gpu

    mov eax,[g_q_dim_per_gpu]
    add eax,[g_kv_dim_per_gpu]
    shl eax,2
    mov rsi,[rbp + MuseGpuWs.qkv_buf]
    add rsi,rax
    mov edi,ebx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    add rdx,0x20000
    mov ecx,[g_kv_dim_per_gpu]
    mov r8d,8
    mov r9d,1                                       ; nobar
    call m_dispatch_reduce_splitk_gpu

    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.attn_gate]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    add rdx,0x30000
    mov ecx,[g_q_dim_per_gpu]
    mov r8d,8
    mov r9d,1                                       ; nobar
    call m_dispatch_reduce_splitk_gpu

    ; 1b.5 QK-Norm + RoPE/NoPE + KV store (BF16 default, or OCP FP8 E4M3FN when --fp8-kv)
    cmp dword [g_use_fp8_kv],0
    jne .attn_rope_fp8

    ; Default BF16 path: k_qk_rope_kv_bf16 (56B kernarg, 128B/head)
    ; +00 qkv_in, +08 q_out, +10 kv_k, +18 kv_v,
    ; +20 pos, +24 n_q, +28 n_kv, +2C is_full_attn, +30 qk_scale, +34 B=1
    mov edi,ebx
    mov esi,KID_QK_ROPE_KV_BF16
    call m_get_kern
    test rax,rax
    jz .attn_gqa
    mov r15,rax

    mov edi,ebx
    mov esi,56
    call m_alloc_ka
    mov r8,[rsp+0]              ; MuseLayer*
    mov rdx,[rbp + MuseGpuWs.qkv_buf]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x18],rdx
    mov [rax + 0x20],r13d                           ; pos
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x24],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x28],edx
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x2C],r9d
    mov dword [rax + 0x30],MS_QK_SCALE_F32
    mov dword [rax + 0x34],1                        ; B = 1

    ; grid_x = (n_q + 2 * n_kv) * 32, block_x = 32, lds = 0
    mov ecx,[g_kv_per_gpu]
    shl ecx,1
    add ecx,[g_q_per_gpu]
    shl ecx,5
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue
    jmp .attn_gqa

.attn_rope_fp8:
    ; Opt-in FP8 E4M3FN prefill path: k_reduce_qkvg_rope_kv_fp8 with B=1, sk=1, attn_gate=0
    mov edi,ebx
    mov esi,KID_REDUCE_QKVG_ROPE_KV_FP8
    call m_get_kern
    test rax,rax
    jz .attn_gqa
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]              ; MuseLayer*
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x00],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x10],rdx
    mov qword [rax + 0x18],0                        ; attn_gate=0 (already reduced into ws.attn_gate)
    mov rdx,[rbp + MuseGpuWs.qkv_buf]
    mov [rax + 0x20],rdx                            ; sk_partials = qkv_buf (sk=1)
    mov [rax + 0x28],r13d                           ; base_pos = pos
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x2C],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x30],edx
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x34],r9d
    mov dword [rax + 0x38],MS_QK_SCALE_F32
    mov dword [rax + 0x3C],((1 << 16) | 1)          ; B=1, sk=1

    ; grid_x = (n_q + 2 * n_kv) * 32, block_x = 32, lds = 0
    mov ecx,[g_kv_per_gpu]
    shl ecx,1
    add ecx,[g_q_per_gpu]
    shl ecx,5
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

.attn_gqa:
    ; 1b.6 GQA (B=1): default BF16 fused, or FP8 E4M3FN splitkv + merge when --fp8-kv
    cmp dword [g_use_fp8_kv],0
    jne .attn_gqa_fp8

    ; Default BF16 path: Fused 8Q-Packed BF16-KV k_gqa_verify_bf16_fused (B=1):
    ; GQA + O-Norm + sigmoid(attn_gate) + BF16 pack -> ws.x_bf16 directly!
    ; (Skips both k_attn_gate_muse AND k_f32_to_bf16 before o_proj.)
    ; 64B kernarg: +00 out_bf16, +08 qkv_in, +10 attn_gate, +18 k_cache, +20 v_cache,
    ; +28 base_pos, +2C B=1, +30 is_full_attn, +34 q_heads_pg, +38 kv_heads_pg, +3C pad
    mov edi,ebx
    mov esi,KID_GQA_VERIFY_BF16_FUSED
    call m_get_kern
    test rax,rax
    jz .attn_next_g
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x18],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x20],rdx
    mov [rax + 0x28],r13d                           ; base_pos = pos
    mov dword [rax + 0x2C],1                        ; B = 1
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x30],r9d
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x34],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x38],edx
    mov dword [rax + 0x3C],0

    ; grid_x = 1 * kv_heads_pg * 256, block_x = 256, lds = 512
    mov ecx,[g_kv_per_gpu]
    shl ecx,8
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,512
    call kfd_mgpu_enqueue
    jmp .attn_next_g

.attn_gqa_fp8:
    ; Opt-in FP8 E4M3FN prefill GQA (B=1): Pass 1 splitkv_fp8 + Pass 2 merge_bf16 -> ws.x_bf16
    mov edi,ebx
    mov esi,KID_GQA_VERIFY_SPLITKV_FP8
    call m_get_kern
    test rax,rax
    jz .attn_next_g
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x18],rdx
    mov [rax + 0x20],r13d                           ; base_pos = pos
    mov dword [rax + 0x24],1                        ; B = 1
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x28],r9d
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x2C],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x30],edx
    mov dword [rax + 0x34],6                        ; n_splits = 6
    mov qword [rax + 0x38],0

    ; grid_x = 1 * kv_heads_pg * 6 * 256, block_x = 256, lds = 2048
    mov ecx,[g_kv_per_gpu]
    imul ecx,ecx,(6 * 256)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,2048
    call kfd_mgpu_enqueue

    ; Pass 2: k_gqa_splitkv_merge_bf16 (48B kernarg) -> ws.x_bf16
    mov edi,ebx
    mov esi,KID_GQA_SPLITKV_MERGE_BF16
    call m_get_kern
    test rax,rax
    jz .attn_next_g
    mov r15,rax

    mov edi,ebx
    mov esi,48
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x10],rdx
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x18],ecx                            ; n_q_tot = 1 * q_heads_pg
    mov dword [rax + 0x1C],6                        ; n_splits = 6
    mov qword [rax + 0x20],0                        ; out_f32 = 0 (BF16 only)
    mov qword [rax + 0x28],0

    ; grid_x = q_heads_pg * 32, block_x = 32, lds = 0
    shl ecx,5
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

.attn_next_g:
    inc ebx
    jmp .attn_gpu

.attn_post_gate:
    ; ws.x_bf16 already holds O-Normed, gated BF16 attn output -> o_proj into g_ar_partials[g]
    xor ebx,ebx
.oproj_gpu:
    cmp ebx,[g_n_gpus]
    jge .attn_ar
    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov rcx,[rax + MuseLayer.o_proj]
    lea r8,[g_ar_partials]
    mov rsi,[r8 + rbx*8]        ; C_out = g_ar_partials[g]
    mov edi,ebx
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_HIDDEN
    mov r9d,[g_q_dim_per_gpu]
    call m_dispatch_bf16_gemm_gpu
    inc ebx
    jmp .oproj_gpu

.attn_ar:
    ; --- 1c. TP8/TP4 AllReduce (skip redundant Barrier #2!) + post_attn_norm on GPU 0 + XGMI barrier ---
    mov edi,MS_HIDDEN
    call muse_allreduce_8gpu_nobar2
    test rax,rax
    js .ret_err

    ; Weightless post_attn_norm in-place on g_ar_out (GPU 0), then device-side XGMI barrier (ZERO host sync!)
    xor edi,edi                 ; GPU 0
    mov rsi,[g_ar_out]          ; y_out = g_ar_out
    mov rdx,rsi                 ; x_in = g_ar_out
    xor ecx,ecx                 ; w_bf16 = 0
    mov r8d,MS_HIDDEN
    mov r9d,MS_POST_NORM_EPS_F32
    mov r10d,MS_NORM_WEIGHTLESS
    mov r11d,1                  ; B = 1
    call m_dispatch_rmsnorm_gpu

    call m_xgmi_barrier_all
    test rax,rax
    js .ret_err

    mov edi,r14d
    mov esi,MuseLayer.res_gate_attn
    mov edx,-1                  ; y_in = g_ar_out
    call m_dispatch_residual_gate_all

    ; --- 1d. Pre-Feedforward RMSNorm (dim=8192, eps=1e-5f, ZERO_CENTER): x_hidden -> x_norm -> x_bf16 ---
    mov edi,MS_HIDDEN
    mov esi,MS_RMS_EPS_F32
    mov edx,MuseGpuWs.x_hidden
    mov ecx,MuseGpuWs.x_norm
    mov r8d,r14d
    mov r9d,MuseLayer.pre_ffn_norm
    mov r10d,MS_NORM_ZERO_CENTER
    call m_dispatch_rmsnorm_all

    ; Cast x_norm (F32) -> x_bf16 (BF16) on GPU for pre_expert_proj (batched, ZERO sync!)
    mov edi,MS_HIDDEN
    mov esi,MuseGpuWs.x_norm
    mov edx,MuseGpuWs.x_bf16
    call m_dispatch_f32_to_bf16_all

    ; --- 1e. Overlapped Router GEMV || f32_to_bf16, then pre_expert_proj || MoE Router ---
    xor ebx,ebx
.rtr_gpu:
    cmp ebx,[g_n_gpus]
    jge .pre_exp_ag

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; save MuseLayer*

    ; 1e.1 k_router_gemv_f32 (NOBAR: runs in parallel with k_f32_to_bf16 on x_norm!)
    mov edi,ebx
    mov esi,r14d
    call m_dispatch_router_gemv_gpu_nobar

    ; 1e.2 TP8 column-sharded pre_expert_proj ([512, 8192]/GPU, n64 sk=4) -> g_ag_partials[g]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.pre_expert_proj]
    lea r9,[g_ag_partials]
    mov rsi,[r9 + rbx*8]
    mov edi,ebx
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_PRE_EXP_PER_GPU
    mov r9d,MS_HIDDEN
    call m_dispatch_bf16_gemm_sk_gpu

    ; 1e.3 k_moe_router_muse (or _remap when --ep-remap enabled; NOBAR: runs in parallel with pre_expert_proj!)
    mov edi,ebx
    mov esi,KID_MOE_ROUTER
    cmp qword [g_ep_remap_gpu],0
    je .rtr_b1_kid_ok
    mov esi,KID_MOE_ROUTER_REMAP
.rtr_b1_kid_ok:
    call m_get_kern
    test rax,rax
    jz .rtr_next_g
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]              ; MuseLayer*
    mov rdx,[rbp + MuseGpuWs.topk_ids]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.topk_weights]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.router_logits]
    mov [rax + 0x10],rdx
    mov [rax + 0x18],ebx                            ; ep_rank = g
    mov ecx,[g_exp_per_gpu]
    mov [rax + 0x1C],ecx
    mov dword [rax + 0x20],MS_OUT_MULT_F32
    mov dword [rax + 0x24],1                        ; B = 1
    mov rdx,[r8 + MuseLayer.router_bias]
    mov [rax + 0x28],rdx                            ; e_score_correction_bias (F32[256] or 0)
    mov qword [rax + 0x30],0
    mov qword [rax + 0x38],0
    mov rdx,[g_ep_remap_gpu]
    test rdx,rdx
    jz .rtr_b1_no_rm
    mov ecx,r14d
    shl ecx,8                                       ; il * 256
    add rdx,rcx
    mov [rax + 0x30],rdx                            ; ep_remap_layer
.rtr_b1_no_rm:

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar

.rtr_next_g:
    inc ebx
    jmp .rtr_gpu

.pre_exp_ag:
    ; 1e.4 AllGather pre_expert_proj ([512]/GPU -> [4096] in ws.moe_pre on all GPUs)
    mov edi,MuseGpuWs.moe_pre
    mov esi,1
    mov edx,MS_PRE_EXP_PER_GPU
    lea rcx,[g_lamp_ag512_inboxes]
    lea r8,[g_lamp_ag512_idx]
    call m_dispatch_lamport_ag_all

.pre_exp_norm:
    ; Replicated pre_expert_proj already wrote full ws.moe_pre[1, 4096] locally (ZERO AllGather!)

    ; --- 1f. Pre-Expert RMSNorm (dim=4096, eps=1e-5f, ZERO_CENTER) ---
    mov edi,MS_MOE_HIDDEN
    mov esi,MS_RMS_EPS_F32
    mov edx,MuseGpuWs.moe_pre
    mov ecx,MuseGpuWs.moe_pre
    mov r8d,r14d
    mov r9d,MuseLayer.pre_expert_norm
    mov r10d,MS_NORM_ZERO_CENTER
    call m_dispatch_rmsnorm_all

    ; Check layer quant_type (0=BF16 L0/L61, 1=MXFP4 L1..60)
    xor edi,edi
    mov esi,r14d
    call st_get_layer
    cmp dword [rax + MuseLayer.quant_type],MS_QUANT_BF16
    je .exp_bf16_path

    ; --- 1g-MXFP4. Grouped MoE MXFP4 WMMA (L1..60): ZERO host readback of topk_ids! ---
    ; Per GPU: k_quant_mxfp4(moe_pre) + 3x k_moe_grouped_mxfp4 (gate, up, down)
    ; + k_swiglu_muse(8*4096) + k_quant_mxfp4(8*4096) + 8x k_expert_accum_f32
    xor ebx,ebx                 ; g = 0..n_gpus-1
.exp_grp_gpu:
    cmp ebx,[g_n_gpus]
    jge .exp_ar

    mov edi,ebx
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; MuseLayer*

    ; 1. k_quant_mxfp4: moe_pre[4096] -> (expert_fp4, expert_scale)
    mov edi,ebx
    mov esi,KID_QUANT_MXFP4
    call m_get_kern
    test rax,rax
    jz .exp_grp_next
    mov r15,rax

    mov edi,ebx
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.moe_pre]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_MOE_HIDDEN
    mov dword [rax + 0x1C],0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,MS_MOE_HIDDEN
    mov r8d,128
    mov r9d,16
    call kfd_mgpu_enqueue

    ; Resolve k_moe_grouped_mxfp4 descriptor for down_proj
    mov edi,ebx
    mov esi,KID_MOE_GROUPED_MXFP4
    call m_get_kern
    test rax,rax
    jz .exp_grp_next
    mov [rsp+8],rax             ; save grouped_mxfp4 desc_va

    ; 2. Fused Grouped gate_proj + up_proj + SwiGLU -> expert_act[0..8*4096-1]
    mov edi,ebx
    mov esi,KID_MOE_GROUPED_GU_SWIGLU_MXFP4
    call m_get_kern
    test rax,rax
    jz .exp_grp_next
    mov r15,rax

    mov r8,[rsp+0]
    mov r9,[r8 + MuseLayer.exp_gate_w]
    mov r10,[r8 + MuseLayer.exp_gate_s]
    test r9,r9
    jz .exp_grp_next
    test r10,r10
    jz .exp_grp_next
    cmp qword [r8 + MuseLayer.exp_up_w],0
    je .exp_grp_next
    cmp qword [r8 + MuseLayer.exp_up_s],0
    je .exp_grp_next

    mov edi,ebx
    mov esi,96
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.expert_act]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.exp_gate_w]
    mov [rax + 0x18],rdx
    mov rdx,[r8 + MuseLayer.exp_gate_s]
    mov [rax + 0x20],rdx
    mov rdx,[r8 + MuseLayer.exp_up_w]
    mov [rax + 0x28],rdx
    mov rdx,[r8 + MuseLayer.exp_up_s]
    mov [rax + 0x30],rdx
    mov rdx,[rbp + MuseGpuWs.topk_ids]
    mov [rax + 0x38],rdx
    mov dword [rax + 0x40],1
    mov dword [rax + 0x44],MS_MOE_INTER
    mov dword [rax + 0x48],MS_MOE_HIDDEN
    mov dword [rax + 0x4C],(MS_MOE_INTER * (MS_MOE_HIDDEN / 2))
    mov dword [rax + 0x50],(MS_MOE_INTER * (MS_MOE_HIDDEN / 32))
    mov dword [rax + 0x54],0
    mov qword [rax + 0x58],0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,(MS_N_EXPERT_USED * (MS_MOE_INTER / 16) * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

    ; 5. Single k_quant_mxfp4 over all 8 slots of expert_act (N = 32768)
    mov edi,ebx
    mov esi,KID_QUANT_MXFP4
    call m_get_kern
    test rax,rax
    jz .exp_grp_next
    mov r15,rax

    mov edi,ebx
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.expert_act]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],(MS_N_EXPERT_USED * MS_MOE_INTER)
    mov dword [rax + 0x1C],0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,(MS_N_EXPERT_USED * MS_MOE_INTER)
    mov r8d,128
    mov r9d,16
    call kfd_mgpu_enqueue

    ; 6. Grouped down_proj -> expert_dn_out[0..8*4096-1] (per-slot A_exp_stride=2048, As_exp_stride=128)
    mov r8,[rsp+0]
    mov r9,[r8 + MuseLayer.exp_dn_w]
    mov r10,[r8 + MuseLayer.exp_dn_s]
    test r9,r9
    jz .exp_grp_next
    test r10,r10
    jz .exp_grp_next

    push r9
    push r10
    mov edi,ebx
    mov esi,80
    call m_alloc_ka
    pop r10
    pop r9
    mov rdx,[rbp + MuseGpuWs.expert_dn_out]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x10],rdx
    mov [rax + 0x18],r9
    mov [rax + 0x20],r10
    mov rdx,[rbp + MuseGpuWs.topk_ids]
    mov [rax + 0x28],rdx
    mov dword [rax + 0x30],1
    mov dword [rax + 0x34],MS_MOE_HIDDEN
    mov dword [rax + 0x38],MS_MOE_INTER
    mov dword [rax + 0x3C],(MS_MOE_INTER / 2)
    mov dword [rax + 0x40],(MS_MOE_INTER / 32)
    mov dword [rax + 0x44],(MS_MOE_HIDDEN * (MS_MOE_INTER / 2))
    mov dword [rax + 0x48],(MS_MOE_HIDDEN * (MS_MOE_INTER / 32))
    mov dword [rax + 0x4C],0    ; w_table_off=0 faster on dn

    mov edi,ebx
    mov rsi,[rsp+8]
    mov rdx,rax
    mov ecx,(MS_N_EXPERT_USED * (MS_MOE_HIDDEN / 16) * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

    ; 6b. Per-expert post_expert_norm (B=8, dim=4096, eps=1e-8, ZC_INSCALED) in-place on expert_dn_out
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.post_expert_norm]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.expert_dn_out]
    mov rdx,rsi
    mov r8d,MS_MOE_HIDDEN
    mov r9d,MS_POST_NORM_EPS_F32
    mov r10d,MS_NORM_ZC_INSCALED
    mov r11d,MS_N_EXPERT_USED
    call m_dispatch_rmsnorm_gpu

    ; 7. 1x fused GPU k_expert_accum_all8_f32 into g_ar_partials[g] (replaces 8 dispatches!)
    mov edi,ebx
    call m_dispatch_expert_accum_all8_gpu

.exp_grp_next:
    inc ebx
    jmp .exp_grp_gpu

.exp_bf16_path:
    ; --- 1g-BF16. BF16 Routed Experts (L0 & L61 only) + GPU k_expert_accum_f32 ---
    ; Sync once after pre_expert_norm so host can inspect topk_ids for BF16 WMMA
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err

    xor ebx,ebx                 ; slot k = 0..7
.exp_bf16_slot:
    cmp ebx,MS_N_EXPERT_USED
    jge .exp_ar
    mov [rsp+16],ebx            ; save slot k

    xor r15d,r15d               ; g = 0..n_gpus-1
.exp_bf16_gpu:
    cmp r15d,[g_n_gpus]
    jge .exp_bf16_next_slot

    mov edi,r15d
    call m_get_ws
    mov rbp,rax                 ; MuseGpuWs*

    mov rax,[rbp + MuseGpuWs.topk_ids]
    mov ecx,[rsp+16]
    mov edx,[rax + rcx*4]       ; local_e (0..epg-1 or -1)
    test edx,edx
    js .exp_bf16_acc_only
    mov [rsp+24],edx            ; save local_e

    mov edi,r15d
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; save MuseLayer*

    ; Cast moe_pre (F32[4096]) -> x_bf16 (BF16[4096]) on GPU
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.x_bf16]
    mov rdx,[rbp + MuseGpuWs.moe_pre]
    mov ecx,MS_MOE_HIDDEN
    call m_dispatch_f32_to_bf16_gpu

    ; BF16 gate_proj [4096, 4096] = 32 MiB/expert
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.exp_gate_w]
    test rcx,rcx
    jz .exp_bf16_acc_only
    mov eax,[rsp+24]
    imul rax,rax,(MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    add rcx,rax
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.expert_gu_out]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_MOE_INTER
    mov r9d,MS_MOE_HIDDEN
    call m_dispatch_bf16_gemm_gpu

    ; BF16 up_proj -> expert_gu_out + 16384 (NOBAR: parallel with gate_proj!)
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.exp_up_w]
    test rcx,rcx
    jz .exp_bf16_acc_only
    mov eax,[rsp+24]
    imul rax,rax,(MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    add rcx,rax
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.expert_gu_out]
    add rsi,(MS_MOE_INTER * 4)
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_MOE_INTER
    mov r9d,MS_MOE_HIDDEN
    call m_dispatch_bf16_gemm_gpu_nobar

    ; SwiGLU (N = 4096)
    mov edi,r15d
    mov esi,KID_SWIGLU
    call m_get_kern
    test rax,rax
    jz .exp_bf16_acc_only
    mov [rsp+32],rax

    mov edi,r15d
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.expert_act]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.expert_gu_out]
    mov [rax + 0x08],rdx
    add rdx,(MS_MOE_INTER * 4)
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_MOE_INTER
    mov dword [rax + 0x1C],0

    mov edi,r15d
    mov rsi,[rsp+32]
    mov rdx,rax
    mov ecx,MS_MOE_INTER
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

    ; Cast expert_act -> x_bf16 & BF16 down_proj -> expert_dn_out
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.x_bf16]
    mov rdx,[rbp + MuseGpuWs.expert_act]
    mov ecx,MS_MOE_INTER
    call m_dispatch_f32_to_bf16_gpu

    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.exp_dn_w]
    test rcx,rcx
    jz .exp_bf16_acc_only
    mov eax,[rsp+24]
    imul rax,rax,(MS_MOE_HIDDEN * MS_MOE_INTER * 2)
    add rcx,rax
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.expert_dn_out]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_MOE_HIDDEN
    mov r9d,MS_MOE_INTER
    call m_dispatch_bf16_gemm_gpu

    ; Per-expert post_expert_norm (B=1, dim=4096, eps=1e-8, ZC_INSCALED) in-place on expert_dn_out
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.post_expert_norm]
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.expert_dn_out]
    mov rdx,rsi
    mov r8d,MS_MOE_HIDDEN
    mov r9d,MS_POST_NORM_EPS_F32
    mov r10d,MS_NORM_ZC_INSCALED
    mov r11d,1
    call m_dispatch_rmsnorm_gpu

.exp_bf16_acc_only:
    ; GPU k_expert_accum_f32 (slot=0 sets first_flag=1 to overwrite or zero g_ar_partials[g])
    mov edx,[rsp+16]            ; slot k
    xor ecx,ecx
    test edx,edx
    jnz .exp_bf16_acc_disp
    mov ecx,1                   ; first_flag = 1
.exp_bf16_acc_disp:
    mov edi,r15d
    mov rsi,[rbp + MuseGpuWs.expert_dn_out]
    call m_dispatch_expert_accum_gpu

    inc r15d
    jmp .exp_bf16_gpu

.exp_bf16_next_slot:
    mov ebx,[rsp+16]
    inc ebx
    jmp .exp_bf16_slot

.exp_ar:
    ; --- 1h. EP8/EP4 AllReduce across all GPUs -> g_ar_out[0..4095] ---
    mov edi,MS_MOE_HIDDEN
    call muse_allreduce_8gpu
    test rax,rax
    js .ret_err

    ; Cast g_ar_out[0..4095] (F32) -> x_bf16 (BF16) on GPU for post_expert_proj (batched, no sync!)
    mov edi,MS_MOE_HIDDEN
    mov esi,-1                  ; src = g_ar_out
    mov edx,MuseGpuWs.x_bf16
    call m_dispatch_f32_to_bf16_all

    ; --- 1i. Replicated post_expert_proj ([8192, 4096], sk=4) -> ws.x_norm (ZERO AllGather!) ---
    xor ebx,ebx
.post_exp_gpu:
    cmp ebx,[g_n_gpus]
    jge .post_ffn_norm
    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov rcx,[rax + MuseLayer.post_expert_proj]
    lea r9,[g_ag_partials]
    mov rsi,[r9 + rbx*8]
    mov edi,ebx
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_POST_EXP_PER_GPU
    mov r9d,MS_MOE_HIDDEN
    call m_dispatch_bf16_gemm_sk_gpu
    inc ebx
    jmp .post_exp_gpu

.post_ffn_norm:
    ; AllGather post_expert_proj ([1024]/GPU -> [8192] in ws.x_norm on all GPUs)
    mov edi,MuseGpuWs.x_norm
    mov esi,1
    mov edx,MS_POST_EXP_PER_GPU
    lea rcx,[g_lamp_ag1024_inboxes]
    lea r8,[g_lamp_ag1024_idx]
    call m_dispatch_lamport_ag_all
    ; --- 1j. Post-Feedforward RMSNorm (dim=8192, eps=1e-8f, ZC_INSCALED) + Gated FFN Residual ---
    mov edi,MS_HIDDEN
    mov esi,MS_POST_NORM_EPS_F32
    mov edx,MuseGpuWs.x_norm
    mov ecx,MuseGpuWs.x_norm
    mov r8d,r14d
    mov r9d,MuseLayer.post_ffn_norm
    mov r10d,MS_NORM_ZC_INSCALED
    call m_dispatch_rmsnorm_all

    mov edi,r14d
    mov esi,MuseLayer.res_gate_ffn
    mov edx,MuseGpuWs.x_norm
    call m_dispatch_residual_gate_all

    ; Optional --dump-l01: print l0_out[0..3] and l1_out[0..3] hex F32 bits from GPU 0 (pos == 0)
    cmp dword [g_dump_l01],0
    je .next_layer
    test r13d,r13d
    jnz .next_layer
    cmp r14d,0
    je .dump_l0
    cmp r14d,1
    je .dump_l1
    jmp .next_layer
.dump_l0:
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err
    xor edi,edi
    call m_get_ws
    mov rsi,[rax + MuseGpuWs.x_hidden]
    lea rdi,[m_dump_l0]
    call m_dump_f32_4
    jmp .next_layer
.dump_l1:
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err
    xor edi,edi
    call m_get_ws
    mov rsi,[rax + MuseGpuWs.x_hidden]
    lea rdi,[m_dump_l1]
    call m_dump_f32_4

.next_layer:
    ; If DFlash2 is active, capture tap layers [1, 16, 30, 44, 59] into slot 0 of DF_WS_TAPS_CTX
    cmp qword [g_dflash2_dir],0
    je .next_layer_inc
    mov edi,r14d
    call m_layer_to_tap_idx
    test eax,eax
    js .next_layer_inc
    mov [rsp+16],eax            ; save tap_idx (0..4)
    xor ebx,ebx
.b1_tap_g:
    cmp ebx,[g_n_gpus]
    jge .next_layer_inc
    mov edi,ebx
    call df_get_taps_ctx
    test rax,rax
    jz .b1_tap_next
    mov r8,rax
    mov eax,[rsp+16]
    shl rax,15                  ; tap_idx * 8192 * 4 = tap_idx * 32768
    add r8,rax                  ; dst = taps_ctx[0, tap_idx, :]
    push r8
    mov edi,ebx
    call m_get_ws
    pop rsi                     ; dst
    mov rdx,[rax + MuseGpuWs.x_hidden]
    mov edi,ebx
    mov ecx,MS_HIDDEN
    mov r8d,1                   ; split_k = 1 (GPU memcpy)
    xor r9d,r9d                 ; bar
    call m_dispatch_reduce_splitk_gpu
.b1_tap_next:
    inc ebx
    jmp .b1_tap_g

.next_layer_inc:
    inc r14d
    jmp .layer_lp

.final_stage:
    ; 2. Final RMSNorm (dim=8192, eps=1e-5f, STANDARD): x_hidden -> x_norm -> x_bf16 (batched, no sync!)
    mov edi,MS_HIDDEN
    mov esi,MS_RMS_EPS_F32
    mov edx,MuseGpuWs.x_hidden
    mov ecx,MuseGpuWs.x_norm
    mov r8d,-1                  ; use g_final_norm[g]
    xor r9d,r9d
    mov r10d,MS_NORM_STANDARD
    call m_dispatch_rmsnorm_all

    ; Cast x_norm (F32) -> x_bf16 (BF16) on GPU for TP8/TP4 LM Head BF16 WMMA
    mov edi,MS_HIDDEN
    mov esi,MuseGpuWs.x_norm
    mov edx,MuseGpuWs.x_bf16
    call m_dispatch_f32_to_bf16_all

    ; 3. TP8/TP4 LM Head (k_gemm_bf16_wmma) + Softcap & Argmax (k_lmhead_softcap_argmax)
    xor ebx,ebx
.lm_gpu:
    cmp ebx,[g_n_gpus]
    jge .lm_sync

    lea rdx,[g_lm_head]
    mov rcx,[rdx + rbx*8]
    test rcx,rcx
    jz .lm_next

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    ; 3a. LM head projection (Split-K sk=4): x_bf16[1,8192] * lm_head[vocab_local,8192]^T -> logits_local
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.logits_local]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,[g_vocab_per_gpu]
    mov r9d,MS_HIDDEN
    call m_dispatch_bf16_gemm_sk_gpu

    ; 3b. k_lmhead_softcap_argmax (40B kernarg):
    ; +00 out_val, +08 out_idx, +10 logits_io, +18 vocab_local, +1C vocab_offset, +20 B=1, +24 write_capped=0
    mov edi,ebx
    mov esi,KID_LMHEAD_ARGMAX
    call m_get_kern
    test rax,rax
    jz .lm_next
    mov r15,rax

    mov edi,ebx
    mov esi,40
    call m_alloc_ka
    mov rdx,[g_argmax_vals]
    lea rdx,[rdx + rbx*4]
    mov [rax + 0x00],rdx
    mov rdx,[g_argmax_ids]
    lea rdx,[rdx + rbx*4]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.logits_local]
    mov [rax + 0x10],rdx
    mov ecx,[g_vocab_per_gpu]
    mov [rax + 0x18],ecx
    mov edx,ebx
    imul edx,ecx                ; vocab_offset = g * vocab_per_gpu
    mov [rax + 0x1C],edx
    mov dword [rax + 0x20],1    ; B = 1
    mov dword [rax + 0x24],0    ; write_capped = 0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

.lm_next:
    inc ebx
    jmp .lm_gpu

.lm_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err

    ; 4. Host-side global argmax across n_gpus shards (out_idx already includes vocab_offset)
    mov r8,[g_argmax_vals]
    mov r9,[g_argmax_ids]
    vmovss xmm0,dword [r8]      ; best_val = vals[0]
    mov eax,[r9]                ; best_id = ids[0]
    mov ecx,1
.ag_lp:
    cmp ecx,[g_n_gpus]
    jge .ret_ok
    vmovss xmm1,dword [r8 + rcx*4]
    vucomiss xmm1,xmm0
    jbe .ag_next
    vmovaps xmm0,xmm1
    mov eax,[r9 + rcx*4]        ; global token ID from k_lmhead_softcap_argmax
.ag_next:
    inc ecx
    jmp .ag_lp

.ret_ok:
    jmp .ret
.ret_err:
    mov eax,-1
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; B=8 Speculative Verify Helpers & muse_forward_b8
; ============================================================================

; Internal: m_layer_to_tap_idx(edi = il) -> eax (0..4 for [1,16,30,44,59], else -1)
m_layer_to_tap_idx:
    cmp edi,1
    je .t0
    cmp edi,16
    je .t1
    cmp edi,30
    je .t2
    cmp edi,44
    je .t3
    cmp edi,59
    je .t4
    mov eax,-1
    ret
.t0:
    xor eax,eax
    ret
.t1:
    mov eax,1
    ret
.t2:
    mov eax,2
    ret
.t3:
    mov eax,3
    ret
.t4:
    mov eax,4
    ret

; Internal: m_embed_lookup_b8(rdi = tok_ids)
; Converts BF16 embed_tokens[tok_ids[0..B-1], 0..8191] -> F32 x_hidden[B, 8192] on all GPUs
; via GPU k_embed_lookup_b8 (B=8, 64B ka) or k_embed_lookup_b16 (B=16, 96B ka).
m_embed_lookup_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; tok_ids

    xor ebx,ebx                 ; g = 0..n_gpus-1
.gpu_lp:
    cmp ebx,[g_n_gpus]
    jge .done
    lea rax,[g_embed_tokens_vram]
    mov r13,[rax + rbx*8]
    test r13,r13
    jz .next_g

    mov edi,ebx
    mov esi,KID_EMBED_LOOKUP_B8
    cmp dword [g_draft_len],MUSE_B16
    jne .emb_get_k
    mov esi,KID_EMBED_LOOKUP_B16
.emb_get_k:
    call m_get_kern
    test rax,rax
    jz .next_g
    mov r15,rax

    mov edi,ebx
    call m_get_ws
    mov r14,[rax + MuseGpuWs.x_hidden]

    mov edi,ebx
    mov esi,64
    cmp dword [g_draft_len],MUSE_B16
    jne .emb_alloc_ka
    mov esi,96
.emb_alloc_ka:
    call m_alloc_ka
    mov [rax + 0x00],r14        ; out_f32 = ws.x_hidden
    mov [rax + 0x08],r13        ; embed_bf16 = g_embed_tokens_vram[g]
    mov dword [rax + 0x10],MS_HIDDEN
    mov edx,[g_draft_len]
    mov [rax + 0x14],edx        ; B (8 or 16)
    mov rcx,[r12 + 0]
    mov [rax + 0x18],rcx
    mov rcx,[r12 + 8]
    mov [rax + 0x20],rcx
    mov rcx,[r12 + 16]
    mov [rax + 0x28],rcx
    mov rcx,[r12 + 24]
    mov [rax + 0x30],rcx
    cmp edx,MUSE_B16
    je .emb_copy_hi8
    mov qword [rax + 0x38],0
    jmp .emb_rec_tok
.emb_copy_hi8:
    mov rcx,[r12 + 32]
    mov [rax + 0x38],rcx
    mov rcx,[r12 + 40]
    mov [rax + 0x40],rcx
    mov rcx,[r12 + 48]
    mov [rax + 0x48],rcx
    mov rcx,[r12 + 56]
    mov [rax + 0x50],rcx
    mov qword [rax + 0x58],0
.emb_rec_tok:

    ; Stage 8b: record &ka.tok_ids[0] for per-step IB replay patching
    cmp dword [g_b8_ib_recording],0
    je .no_rec_tok
    mov edx,[g_b8_ib_cur_slot]
    shl edx,3                   ; slot * 8
    add edx,ebx                 ; slot * 8 + g
    lea rcx,[rax + 0x18]
    lea r8,[g_b8_ib_tok_ptrs]
    mov [r8 + rdx*8],rcx
.no_rec_tok:

    ; Launch: block_x = 64, grid_x = B * (dim / 512) * 64 = B * 1024, lds = 0
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_draft_len]
    shl ecx,10
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue
.next_g:
    inc ebx
    jmp .gpu_lp
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Internal: m_dispatch_bf16_gemm_m_gpu(edi=gpu, rsi=C_out, rdx=A_bf16, rcx=B_bf16,
; r8d=N, r9d=K, r10d=M, r11d=nobar)
; Enqueues k_gemm_bf16_wmma_sk (split_k=1, M <= 16) on one GPU.
m_dispatch_bf16_gemm_m_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; A_bf16
    mov [rsp+24],r10d           ; M
    mov [rsp+28],r11d           ; nobar
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K

    test r12,r12
    jz .done

    ; All 4 dense BF16 projections use N64 TDM3 (27 KiB LDS -> 8 WGs/CU; proven faster live E2E!)
    mov edi,[rsp+0]
    mov esi,KID_GEMM_BF16_WMMA_N64_TDM3
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov eax,[rsp+24]
    mov [rbx + 0x18],eax        ; M
    mov [rbx + 0x1C],r13d       ; N
    mov [rbx + 0x20],r14d       ; K
    mov dword [rbx + 0x24],1    ; split_k = 1

    ; grid_x = ((N + 63) / 64) * 128, block_x = 128, lds_bytes = 27648 (8 WGs/CU!)
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    shl ecx,7
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,128
    mov r9d,27648
    cmp dword [rsp+28],0
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Internal: m_dispatch_bf16_gemm_sk_m_gpu(edi=gpu, rsi=partials_va, rdx=A_bf16, rcx=B_bf16,
; r8d=N, r9d=K, r10d=M, r11d=nobar)
; Enqueues Split-K (sk=4, M <= 16) k_gemm_bf16_wmma_sk -> partials_va.
m_dispatch_bf16_gemm_sk_m_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; partials_va
    mov [rsp+16],rdx            ; A_bf16
    mov [rsp+24],r10d           ; M
    mov [rsp+28],r11d           ; nobar
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K

    test r12,r12
    jz .done

    ; Dense BF16 projections: N64 TDM3 default (27 KiB LDS -> 8 WGs/CU),
    ; (r11d & 2) -> N128 TDM (54 KiB LDS), (r11d & 4) -> N64 W2 TDM (2-wave 64t, 27 KiB LDS)
    mov edi,[rsp+0]
    mov esi,KID_GEMM_BF16_WMMA_N64_TDM3
    test dword [rsp+28],4
    jz .sk_chk_n128
    mov esi,KID_GEMM_BF16_WMMA_N64_W2_TDM
    jmp .sk_use_nosig
.sk_chk_n128:
    test dword [rsp+28],2
    jz .sk_chk_sig
    mov esi,KID_GEMM_BF16_WMMA_N128_TDM
    jmp .sk_use_nosig
.sk_chk_sig:
    ; Both N64_TDM3 and N64_W2_TDM natively support optional +0x28 sig_flag_ptr!
    cmp dword [g_use_pipe],0
    je .sk_use_nosig
    mov eax,[rsp+28]
    shr eax,16
    test eax,eax
    jz .sk_use_nosig
    mov esi,KID_GEMM_BF16_WMMA_N64_TDM3_SIG
.sk_use_nosig:
    call m_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    mov edi,[rsp+0]
    mov esi,48
    call m_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov eax,[rsp+24]
    mov [rbx + 0x18],eax        ; M
    mov [rbx + 0x1C],r13d       ; N
    mov [rbx + 0x20],r14d       ; K
    mov eax,[rsp+28]
    shr eax,8                   ; split_k = (r11d >> 8) & 0xFF (default 4 if 0)
    and eax,0xFF
    test eax,eax
    jnz .have_sk
    mov eax,4
.have_sk:
    mov [rbx + 0x24],eax        ; split_k
    mov qword [rbx + 0x28],0    ; done_flag_ptr = 0 default
    mov edx,[rsp+28]
    shr edx,16
    test edx,edx
    jz .sk_flag_done
    mov ecx,[rsp+0]             ; gpu
    lea r8,[g_pipe_flags]
    mov r8,[r8 + rcx*8]
    add r8,rdx
    mov [rbx + 0x28],r8         ; done_flag_ptr = g_pipe_flags[gpu] + flag_off
.sk_flag_done:

    ; N64 TDM3: grid_x = ((N + 63) / 64) * split_k * 128, block_x = 128, lds = 27648
    ; N64 W2 TDM (r11d & 4): grid_x = ((N + 63) / 64) * split_k * 64, block_x = 64, lds = 27648
    ; N128 TDM (r11d & 2): grid_x = ((N + 127) / 128) * split_k * 128, block_x = 128, lds = 55296
    mov r8d,128
    test dword [rsp+28],4
    jnz .sk_grid_n64_w2
    test dword [rsp+28],2
    jnz .sk_grid_n128
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    imul ecx,eax
    shl ecx,7
    mov r9d,27648
    jmp .sk_grid_go
.sk_grid_n64_w2:
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    imul ecx,eax
    shl ecx,6
    mov r8d,64
    mov r9d,27648
    jmp .sk_grid_go
.sk_grid_n128:
    mov ecx,r13d
    add ecx,127
    shr ecx,7
    imul ecx,eax
    shl ecx,7
    mov r9d,55296
.sk_grid_go:
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    cmp qword [rbx + 0x28],0    ; SCOPE_DEV bar=0 producer -> skip 3-XCC L2 release flush!
    jne .enq_norel_chk
    test dword [rsp+28],1
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
    jmp .done
.enq_norel_chk:
    test dword [rsp+28],1
    jnz .enq_nobar_norel
    call kfd_mgpu_enqueue_norel
    jmp .done
.enq_nobar_norel:
    call kfd_mgpu_enqueue_nobar_norel
.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Internal: m_dispatch_res_gate_gpu(edi=gpu, rsi=x_io, rdx=y_in, rcx=gate_w, r8d=enq_mode)
; enq_mode: 0 = enqueue, 1 = enqueue_sys, 2 = enqueue_nobar.
m_dispatch_res_gate_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; x_io
    mov r14,rdx                 ; y_in
    mov r15,rcx                 ; gate_w
    mov ebx,r8d                 ; enq_mode

    test r15,r15
    jz .done

    mov edi,r12d
    mov esi,KID_RESIDUAL_GATE
    call m_get_kern
    test rax,rax
    jz .done
    push rax                    ; save desc_va

    mov edi,r12d
    mov esi,32
    call m_alloc_ka
    mov [rax + 0x00],r13
    mov [rax + 0x08],r14
    mov [rax + 0x10],r15
    mov dword [rax + 0x18],MS_HIDDEN
    mov dword [rax + 0x1C],MS_INV_RES_TEMP_F32

    pop rsi                     ; desc_va
    mov edi,r12d
    mov rdx,rax
    mov ecx,MS_HIDDEN
    mov r8d,64
    xor r9d,r9d
    cmp ebx,1
    je .enq_sys
    cmp ebx,2
    je .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_sys:
    call kfd_mgpu_enqueue_sys
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Internal: m_dispatch_router_gemv_ptr_gpu(edi=gpu, esi=layer_idx, rdx=out_f32, rcx=x_f32, r8d=nobar)
m_dispatch_router_gemv_ptr_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov r12d,edi                ; gpu
    mov r13d,esi                ; layer_idx
    mov [rsp+0],rdx             ; out_f32
    mov [rsp+8],rcx             ; x_f32
    mov r15d,r8d                ; nobar

    mov edi,r12d
    mov esi,KID_ROUTER_GEMV_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax

    mov edi,r12d
    mov esi,r13d
    call st_get_layer
    mov r14,[rax + MuseLayer.router_w]
    test r14,r14
    jz .done

    mov edi,r12d
    mov esi,32
    call m_alloc_ka
    mov rdx,[rsp+0]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r14
    mov rdx,[rsp+8]
    mov [rax + 0x10],rdx
    mov dword [rax + 0x18],MS_N_EXPERT
    mov dword [rax + 0x1C],MS_HIDDEN

    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,(MS_N_EXPERT * 32)
    mov r8d,32
    xor r9d,r9d
    test r15d,r15d
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Internal: m_dispatch_exp_accum_all8_ptr_gpu(edi=gpu, rsi=acc_out, rdx=topk_ids, rcx=topk_w)
m_dispatch_exp_accum_all8_ptr_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; acc_out
    mov r14,rdx                 ; topk_ids
    mov rbp,rcx                 ; topk_w

    mov edi,r12d
    mov esi,KID_EXPERT_ACCUM_ALL8_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax

    mov edi,r12d
    call m_get_ws
    push qword [rax + MuseGpuWs.expert_dn_out]

    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    pop rdx                     ; expert_dn_out
    mov [rax + 0x00],r13
    mov [rax + 0x08],rdx
    mov [rax + 0x10],r14
    mov [rax + 0x18],rbp
    mov dword [rax + 0x20],MS_MOE_HIDDEN
    mov dword [rax + 0x24],(MS_MOE_HIDDEN * 4)

    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,((MS_MOE_HIDDEN / 256) * 64)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Internal: m_dispatch_exp_accum_ptr_gpu(edi=gpu, rsi=acc_out, rdx=in_f32, rcx=topk_ids,
; r8=topk_w, r9d=slot_and_flags)
m_dispatch_exp_accum_ptr_gpu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov r12d,edi                ; gpu
    mov r13,rsi                 ; acc_out
    mov r14,rdx                 ; in_f32
    mov r15,rcx                 ; topk_ids
    mov [rsp+0],r8              ; topk_w
    mov [rsp+8],r9d             ; slot_and_flags

    mov edi,r12d
    mov esi,KID_EXPERT_ACCUM_F32
    call m_get_kern
    test rax,rax
    jz .done
    mov rbx,rax

    mov edi,r12d
    mov esi,40
    call m_alloc_ka
    mov [rax + 0x00],r13
    mov [rax + 0x08],r14
    mov [rax + 0x10],r15
    mov rdx,[rsp+0]
    mov [rax + 0x18],rdx
    mov dword [rax + 0x20],MS_MOE_HIDDEN
    mov edx,[rsp+8]
    mov [rax + 0x24],edx

    mov edi,r12d
    mov rsi,rbx
    mov rdx,rax
    mov ecx,((MS_MOE_HIDDEN / 256) * 64)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_lamport_ar_all(edi=out_ws_off, esi=N, rdx=inboxes_ptr, rcx=idx_ptr)
; Enqueues zero-barrier k_lamport_ar_8gpu_bf16 across all 8 GPUs and immediately
; calls kfd_mgpu_kick_all so all 8 GPUs enter Lamport push/spin simultaneously.
; ============================================================================
m_dispatch_lamport_ar_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                  ; 6*8 + 24 + 8 = 80B (16B aligned)

    mov r12d,edi                ; out_ws_off
    mov r13d,esi                ; N (multiple of 128)
    mov r14,rdx                 ; inboxes_ptr (u64[8])

    ; Advance monotonic call_idx c and compute cur_slot_bytes / clr_slot_bytes
    mov eax,[rcx]
    lea r8d,[rax + 1]
    mov [rcx],r8d
    mov r10d,eax                ; save c
    mov r9d,r13d
    shl r9d,4                   ; slot_stride = 8 * (N * 2) = N * 16
    mov r11d,3
    xor edx,edx
    div r11d                    ; edx = c % 3
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d                    ; edx = (c + 2) % 3
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick
    mov edi,ebx
    mov esi,KID_LAMPORT_AR_8GPU_B128
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    mov edi,ebx
    mov esi,96
    call m_alloc_ka
    mov rdx,[rbp + r12]         ; out_f32 = ws.<out_ws_off>
    mov [rax + 0x00],rdx
    lea r8,[g_ar_partials]
    mov rdx,[r8 + rbx*8]        ; in_local_f32 = g_ar_partials[g]
    mov [rax + 0x08],rdx
    mov r9,[r14 + 0*8]
    mov [rax + 0x10],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x18],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x20],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x28],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x30],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x38],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x40],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x48],r9
    mov [rax + 0x50],r13d       ; N
    mov [rax + 0x54],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x58],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x5C],edx        ; clr_slot_bytes

    ; Launch: block_x = 64, grid_x = (N / 512) * 64 = N >> 3, lds = 0
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,r13d
    shr ecx,3
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick
    call kfd_mgpu_kick_all
.skip_kick:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ============================================================================
; Internal: m_dispatch_lamport_ag_all(edi=out_ws_off, esi=B, edx=slice_dim, rcx=inboxes_ptr, r8=idx_ptr)
; Enqueues zero-barrier k_lamport_ag_8gpu across all 8 GPUs and immediately
; calls kfd_mgpu_kick_all so all 8 GPUs enter Lamport push/spin simultaneously.
; ============================================================================
m_dispatch_lamport_ag_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                  ; 6*8 + 24 + 8 = 80B (16B aligned)

    mov r12d,edi                ; out_ws_off
    mov [rsp+8],esi             ; B
    mov [rsp+12],edx            ; slice_dim
    mov r14,rcx                 ; inboxes_ptr (u64[8])

    ; grid_x = B * (slice_dim / 512) * 64 = (B * slice_dim) >> 3
    mov r13d,esi
    imul r13d,edx               ; r13d = B * slice_dim
    mov r9d,r13d
    shl r9d,4                   ; slot_stride = 8 * (B * slice_dim * 2) = B * slice_dim * 16
    shr r13d,3                  ; r13d = grid_x

    ; Advance monotonic call_idx c and compute cur_slot_bytes / clr_slot_bytes
    mov eax,[r8]
    lea ecx,[rax + 1]
    mov [r8],ecx
    mov r10d,eax                ; save c
    mov r11d,3
    xor edx,edx
    div r11d                    ; edx = c % 3
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d                    ; edx = (c + 2) % 3
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick
    mov edi,ebx
    mov esi,KID_LAMPORT_AG_8GPU_B128
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    mov edi,ebx
    mov esi,112
    call m_alloc_ka
    mov rdx,[rbp + r12]         ; out_f32 = ws.<out_ws_off>
    mov [rax + 0x00],rdx
    lea r8,[g_ag_partials]
    mov rdx,[r8 + rbx*8]        ; in_local_f32 = g_ag_partials[g]
    mov [rax + 0x08],rdx
    mov r9,[r14 + 0*8]
    mov [rax + 0x10],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x18],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x20],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x28],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x30],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x38],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x40],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x48],r9
    mov edx,[rsp+8]
    mov [rax + 0x50],edx        ; B
    mov edx,[rsp+12]
    mov [rax + 0x54],edx        ; slice_dim
    mov [rax + 0x58],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x5C],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x60],edx        ; clr_slot_bytes
    mov dword [rax + 0x64],0
    mov qword [rax + 0x68],0

    ; Launch: block_x = 64, grid_x = B * (slice_dim / 512) * 64, lds = 0
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,r13d
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick
    call kfd_mgpu_kick_all
.skip_kick:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ============================================================================
; Internal: m_dispatch_lamport_moe_finalize_all(edi=layer_idx, esi=num_slots_flags)
; Fused 8-WG (B WGs) 2-Level DPX+UALoE MoE Finalize:
; k_lamport_moe_finalize_8gpu_b128 (post_expert_norm + scatter + 2-level AR + BF16 out)
; ============================================================================
m_dispatch_lamport_moe_finalize_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                  ; [rsp+0]=cur_slot, [rsp+4]=clr_slot, [rsp+8]=MuseLayer*, [rsp+16]=cur_ssq, [rsp+20]=clr_ssq

    mov r12d,edi                ; layer_idx
    mov r13d,esi                ; num_slots_flags (bit 31 = BF16 b8_exp_dn)
    lea r14,[g_lamp_ar4k_inboxes]

    ; Advance g_lamp_ar4k_idx and compute cur_slot_bytes / clr_slot_bytes
    ; slot_stride = 8 * (B * MS_MOE_HIDDEN * 2) = B * 65536 (512 KiB for B=8, 1 MiB for B=16)
    mov eax,[g_lamp_ar4k_idx]
    lea r8d,[rax + 1]
    mov [g_lamp_ar4k_idx],r8d
    mov r10d,eax                ; save c
    mov r9d,[g_draft_len]
    shl r9d,16                  ; B * (8 * MS_MOE_HIDDEN * 2)
    mov r11d,3
    xor edx,edx
    div r11d                    ; edx = c % 3
    mov ecx,edx
    shl ecx,13                  ; (c % 3) * 8192
    mov [rsp+16],ecx            ; cur_ssq_off
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d                    ; edx = (c + 2) % 3
    mov ecx,edx
    shl ecx,13                  ; ((c + 2) % 3) * 8192
    mov [rsp+20],ecx            ; clr_ssq_off
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov [rsp+8],rax             ; MuseLayer*

    mov edi,ebx
    mov esi,KID_LAMPORT_MOE_FINALIZE_8GPU_B128
    cmp dword [g_use_coll_32wg],0
    je .moe_kid_ok
    mov esi,KID_LAMPORT_MOE_FINALIZE_32WG_DEV_B8
.moe_kid_ok:
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    mov edi,ebx
    mov esi,160
    call m_alloc_ka
    mov r8,[rsp+8]
    mov qword [rax + 0x00],0    ; out_f32 = 0 (ws.moe_pre unused in B=8 -> skips 128 KiB/L dead F32 store!)
    mov rdx,[rbp + MuseGpuWs.b8_exp_dn]
    mov [rax + 0x08],rdx        ; dn_base
    mov rdx,[r8 + MuseLayer.post_expert_norm]
    mov [rax + 0x10],rdx        ; w_norm_bf16
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x18],rdx        ; active_ids
    mov rdx,[rbp + MuseGpuWs.b8_w_table]
    mov [rax + 0x20],rdx        ; w_table
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x28],rdx        ; out_bf16 = ws.x_bf16
    mov dword [rax + 0x30],MS_MOE_HIDDEN
    mov dword [rax + 0x34],MS_POST_NORM_EPS_F32
    mov ecx,[g_draft_len]
    mov [rax + 0x38],ecx        ; B
    mov [rax + 0x3C],r13d       ; num_slots (bit 31 preserved)
    mov ecx,MS_NORM_WEIGHTLESS
    cmp qword [r8 + MuseLayer.post_expert_norm],0
    jz .moe_nf_set
    mov ecx,MS_NORM_ZERO_CENTER
.moe_nf_set:
    mov [rax + 0x40],ecx        ; flags
    mov [rax + 0x44],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x48],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x4C],edx        ; clr_slot_bytes
    mov r9,[r14 + 0*8]
    mov [rax + 0x50],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x58],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x60],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x68],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x70],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x78],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x80],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x88],r9
    lea r8,[g_ssq_scratch]
    mov r9,[r8 + rbx*8]
    add r9,0x1000               ; ar4k ssq_scratch (+0x1000, 24576 B)
    mov [rax + 0x90],r9
    mov edx,[rsp+16]
    mov [rax + 0x98],edx        ; cur_ssq_off
    mov edx,[rsp+20]
    mov [rax + 0x9C],edx        ; clr_ssq_off

    ; Launch: block_x = 256, grid_x = B * 256 (or B * 1024 if --coll-32wg), lds_bytes = 32
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_draft_len]
    shl ecx,8
    cmp dword [g_use_coll_32wg],0
    je .moe_gx_ok
    shl ecx,2                   ; 4 WGs/token (32 WGs at B=8, 64 WGs at B=16)
.moe_gx_ok:
    mov r8d,256
    mov r9d,32
    cmp dword [g_use_coll_32wg],0
    je .moe_lds_ok
    mov r9d,64                  ; 64B LDS for LDS[32] broadcast (0 trailing barriers!)
.moe_lds_ok:
    call kfd_mgpu_enqueue
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick
    call kfd_mgpu_kick_all
.skip_kick:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ============================================================================
; Internal: m_dispatch_lamport_ar_attn_tail_all(edi=layer_idx)
; Fused 8-WG (or 32-WG with --coll-32wg) 2-Level DPX+UALoE Attention Tail:
; k_lamport_ar_attn_tail_{b8,32wg_b8}
; ============================================================================
m_dispatch_lamport_ar_attn_tail_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                  ; [rsp+0]=cur_slot, [rsp+4]=clr_slot, [rsp+8]=MuseLayer*, [rsp+16]=cur_ssq, [rsp+20]=clr_ssq

    mov r12d,edi                ; layer_idx
    lea r14,[g_lamp_ar8k_inboxes]

    ; Advance g_lamp_ar8k_idx; slot_stride = 8 * (B * 8192 * 2) = B * 131072 (1 MiB for B=8, 2 MiB for B=16)
    mov eax,[g_lamp_ar8k_idx]
    lea r8d,[rax + 1]
    mov [g_lamp_ar8k_idx],r8d
    mov r10d,eax
    mov r9d,[g_draft_len]
    shl r9d,17                  ; B * (8 * MS_HIDDEN * 2)
    mov r11d,3
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; (c % 3) * 512 (32wg) or * 1024 (64wg @ B=8)
    cmp dword [g_use_coll_32wg],0
    je .ar8k_s1_ok
    cmp dword [g_draft_len],MUSE_B8
    jne .ar8k_s1_ok
    shl ecx,1                   ; (c % 3) * 1024 for 64-WG (fits in 4 KiB ar8k ssq_scratch!)
.ar8k_s1_ok:
    mov [rsp+16],ecx            ; cur_ssq_off
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; ((c + 2) % 3) * 512
    cmp dword [g_use_coll_32wg],0
    je .ar8k_s2_ok
    cmp dword [g_draft_len],MUSE_B8
    jne .ar8k_s2_ok
    shl ecx,1                   ; ((c + 2) % 3) * 1024 for 64-WG
.ar8k_s2_ok:
    mov [rsp+20],ecx            ; clr_ssq_off
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov [rsp+8],rax             ; MuseLayer*

    mov edi,ebx
    mov esi,KID_LAMPORT_AR_ATTN_TAIL_FAST_B8
    cmp dword [g_use_dense_mega],0
    jne .attn_use_dm
    cmp dword [g_use_coll_32wg],0
    jne .attn_use_32wg
    cmp dword [g_use_pipe],0
    je .attn_kid_ok
    mov esi,KID_LAMPORT_AR_ATTN_TAIL_PIPE_B8
    jmp .attn_kid_ok
.attn_use_dm:
    mov esi,KID_OPROJ_LAMPORT_AR_MEGA_B8
    jmp .attn_kid_ok
.attn_use_32wg:
    mov esi,KID_LAMPORT_AR_ATTN_TAIL_32WG_B8
    cmp dword [g_draft_len],MUSE_B8
    jne .attn_kid_ok
    mov esi,KID_LAMPORT_AR_ATTN_TAIL_64WG_B8
.attn_kid_ok:
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    cmp dword [g_use_dense_mega],0
    je .attn_std_ka
    ; --dense-mega: Single-Kernel #5 o_proj + #6 attn_tail (192B kernarg, 64*sk WGs x 256t, lds=55296)
    mov edi,ebx
    mov esi,192
    call m_alloc_ka
    mov r8,[rsp+8]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x00],rdx        ; in_local_f32
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x08],rdx        ; A_bf16
    mov rdx,[r8 + MuseLayer.o_proj]
    mov [rax + 0x10],rdx        ; B_bf16
    mov edx,[g_draft_len]
    mov [rax + 0x18],edx        ; M
    mov dword [rax + 0x1C],MS_HIDDEN
    mov edx,[g_q_dim_per_gpu]
    mov [rax + 0x20],edx        ; K
    mov edx,[g_oproj_sk]
    mov [rax + 0x24],edx        ; split_k (1 or 2)
    lea r9,[g_pipe_flags]
    mov r9,[r9 + rbx*8]
    mov ecx,r12d
    shl ecx,4
    add ecx,0x1000              ; +0x1000 + il*16 + 0
    add r9,rcx
    mov [rax + 0x28],r9         ; done_flag_ptr
    shl edx,7                   ; total_wgs = 128 * sk (N_TILE=64 -> 128 for sk=1, 256 for sk=2)
    mov ecx,edx
    shl ecx,2                   ; 4 * total_wgs (done_flag += 4 per WG)
    imul ecx,[g_dense_mega_gen] ; target_cnt = step_gen * 4 * total_wgs
    mov [rax + 0x30],ecx
    mov [rax + 0x34],ebx        ; my_rank
    mov ecx,[rsp+0]
    mov [rax + 0x38],ecx        ; cur_slot_bytes
    mov ecx,[rsp+4]
    mov [rax + 0x3C],ecx        ; clr_slot_bytes
    mov r9,[rbp + MuseGpuWs.x_hidden]
    mov [rax + 0x40],r9         ; x_hidden
    mov r9,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x48],r9         ; out_bf16
    mov qword [rax + 0x50],0    ; out_f32 = 0
    mov r9,[r8 + MuseLayer.res_gate_attn]
    mov [rax + 0x58],r9         ; res_gate_w
    mov r9,[r8 + MuseLayer.pre_ffn_norm]
    mov [rax + 0x60],r9         ; pre_ffn_w
    mov dword [rax + 0x68],MS_POST_NORM_EPS_F32
    mov dword [rax + 0x6C],MS_RMS_EPS_F32
    mov dword [rax + 0x70],MS_INV_RES_TEMP_F32
    mov dword [rax + 0x74],0
    mov qword [rax + 0x78],0
    mov r9,[r14 + 0*8]
    mov [rax + 0x80],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x88],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x90],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x98],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0xA0],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0xA8],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0xB0],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0xB8],r9

    push rax
    push rdx
    lea rdi,[rax + 0x30]
    mov esi,edx
    shl esi,2                   ; multiplier = 4 * total_wgs
    call m_b8_ib_rec_dm
    pop rdx
    pop rax

    mov edi,ebx
    mov rsi,r15
    mov ecx,edx
    shl ecx,8                   ; grid_x = total_wgs * 256
    mov rdx,rax
    mov r8d,256
    mov r9d,27648               ; 27 KiB LDS (VGPR=72 -> 8 WGs/CU!)
    call kfd_mgpu_enqueue
    jmp .ng
.attn_std_ka:

    mov edi,ebx
    mov esi,160
    call m_alloc_ka
    mov r8,[rsp+8]
    mov rdx,[rbp + MuseGpuWs.x_hidden]
    mov [rax + 0x00],rdx        ; x_hidden (in-place)
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x08],rdx        ; in_local_f32 = ws.sk_partials (f32[sk, B, 8192])
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x10],rdx        ; out_bf16 = ws.x_bf16
    mov qword [rax + 0x18],0    ; out_f32 = 0
    mov rdx,[r8 + MuseLayer.res_gate_attn]
    mov [rax + 0x20],rdx        ; res_gate_w
    mov rdx,[r8 + MuseLayer.pre_ffn_norm]
    mov [rax + 0x28],rdx        ; pre_ffn_w
    mov edx,[g_draft_len]
    mov [rax + 0x30],edx        ; B
    mov [rax + 0x34],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x38],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x3C],edx        ; clr_slot_bytes
    mov dword [rax + 0x40],MS_POST_NORM_EPS_F32
    mov dword [rax + 0x44],MS_RMS_EPS_F32
    mov dword [rax + 0x48],MS_INV_RES_TEMP_F32
    mov edx,[g_oproj_sk]
    mov [rax + 0x4C],edx        ; split_k (1, 2, or 4)
    mov r9,[r14 + 0*8]
    mov [rax + 0x50],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x58],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x60],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x68],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x70],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x78],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x80],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x88],r9
    lea r8,[g_ssq_scratch]
    mov r9,[r8 + rbx*8]         ; ar8k ssq_scratch (+0x0000, 1536 B)
    mov [rax + 0x90],r9
    mov edx,[rsp+16]
    mov [rax + 0x98],edx        ; cur_ssq_off
    mov edx,[rsp+20]
    mov [rax + 0x9C],edx        ; clr_ssq_off
    mov qword [rax + 0xA0],0    ; wait_flag_ptr (default 0)
    mov qword [rax + 0xA8],0
    cmp dword [g_use_coll_32wg],0
    je .attn_chk_old_pipe
    cmp dword [g_draft_len],MUSE_B8
    jne .attn_launch_go
    cmp dword [g_use_pipe],0
    jne .attn_launch_go
    cmp dword [g_use_dense_mega],0
    jne .attn_launch_go
    ; Self-resetting bar=0 wait on #5 o_proj (edge 1: 0x2000 + il * 64 + 16, 256*sk waves, 64 WGs)
    lea r8,[g_pipe_flags]
    mov r9,[r8 + rbx*8]
    mov edx,r12d
    shl edx,6                   ; il * 64
    add edx,(0x2000 + 16)
    add r9,rdx
    mov [rax + 0xA0],r9         ; wait_flag_ptr
    mov edx,[g_oproj_sk]
    shl edx,8                   ; 256 * sk (512 for sk=2)
    mov [rax + 0xA8],edx        ; wait_target
    mov dword [rax + 0xAC],64   ; wait_n_wgs = 64
    jmp .attn_launch_go
.attn_chk_old_pipe:
    cmp dword [g_use_pipe],0
    je .attn_launch_go
    ; --pipe: overwrite +0x90/+0x98 with o_proj done_flag_ptr & target_cnt = 512 * g_oproj_sk
    lea r8,[g_pipe_flags]
    mov r9,[r8 + rbx*8]
    mov edx,r12d
    shl edx,4                   ; il * 16
    add edx,0x1000
    add r9,rdx
    mov [rax + 0x90],r9         ; done_flag_ptr
    mov edx,[g_oproj_sk]
    shl edx,9                   ; 512 * sk (1024 for sk=2)
    mov [rax + 0x98],edx        ; target_cnt
    mov dword [rax + 0x9C],0
.attn_launch_go:

    ; Launch: block_x = 256, grid_x = B * 256 (or B * 1024 if --coll-32wg), lds_bytes = 32
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_draft_len]
    shl ecx,8
    cmp dword [g_use_coll_32wg],0
    je .attn_gx_ok
    shl ecx,2                   ; 4 WGs/token (32 WGs at B=8, 64 WGs at B=16)
.attn_gx_ok:
    mov r8d,256
    mov r9d,32
    cmp dword [g_use_coll_32wg],0
    je .attn_chk_pipe
    cmp dword [g_draft_len],MUSE_B8
    jne .attn_enq_bar
    mov r8d,128                 ; 64 WGs x 128t (4 Wave32s/WG, B128_SYS, 64B LDS!)
    mov r9d,64
    cmp qword [rdx + 0xA0],0
    jne .attn_enq_nobar
    jmp .attn_enq_bar
.attn_chk_pipe:
    cmp dword [g_use_pipe],0
    je .attn_enq_bar
.attn_enq_nobar:
    call kfd_mgpu_enqueue_nobar
    jmp .ng
.attn_enq_bar:
    call kfd_mgpu_enqueue
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick
    call kfd_mgpu_kick_all
.skip_kick:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ============================================================================
; Internal: m_dispatch_lamport_ag_postffn_tail_all(edi=layer_idx)
; Pure-Local 8-WG (B WGs) Post-Expert Tail (ZERO AllGather / ZERO SCOPE_SYS!):
; k_reduce_postffn_tail_local_b8 (reduce_sk + post_ffn_norm + res_gate_ffn + next inorm)
; ============================================================================
m_dispatch_lamport_ag_postffn_tail_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                  ; [rsp+0]=cur_slot, [rsp+4]=clr_slot, [rsp+8]=MuseLayer*, [rsp+16]=cur_ssq, [rsp+20]=clr_ssq

    mov r12d,edi                ; layer_idx
    lea r14,[g_lamp_ag1024_inboxes]

    ; Advance g_lamp_ag1024_idx; slot_stride = 8 * (B * 1024 * 2) = B * 16384
    mov eax,[g_lamp_ag1024_idx]
    lea ecx,[rax + 1]
    mov [g_lamp_ag1024_idx],ecx
    mov r10d,eax
    mov r9d,[g_draft_len]
    shl r9d,14                  ; B * (8 * MS_POST_EXP_PER_GPU * 2)
    mov r11d,3
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; (c % 3) * 512
    mov [rsp+16],ecx            ; cur_ssq_off
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; ((c + 2) % 3) * 512
    mov [rsp+20],ecx            ; clr_ssq_off
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov [rsp+8],rax             ; MuseLayer* (cur)

    ; Fetch next layer's input_layernorm if layer_idx + 1 < MS_N_LAYER,
    ; or fuse L61 final_norm (STANDARD, bit 0 = 1) when --coll-32wg is active!
    xor r13d,r13d
    lea esi,[r12d + 1]
    cmp esi,MS_N_LAYER
    jge .chk_l61_fnorm
    mov edi,ebx
    call st_get_layer
    mov r13,[rax + MuseLayer.input_layernorm]
    jmp .have_next
.chk_l61_fnorm:
    cmp dword [g_use_coll_32wg],0
    je .have_next
    lea r8,[g_final_norm]
    mov r13,[r8 + rbx*8]
    test r13,r13
    jz .have_next
    or r13,1                    ; bit 0 = 1 -> STANDARD RMSNorm (0.0 + w)
.have_next:

    mov edi,ebx
    mov esi,KID_LAMPORT_AG_POSTFFN_TAIL_1HOP_FAST_B8
    cmp dword [g_use_coll_32wg],0
    je .pffn_kid_ok2
    mov esi,KID_LAMPORT_AG_POSTFFN_TAIL_32WG_U4_DEV_B8
.pffn_kid_ok2:
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    mov edi,ebx
    mov esi,192
    call m_alloc_ka
    mov r8,[rsp+8]
    mov rdx,[rbp + MuseGpuWs.x_hidden]
    mov [rax + 0x00],rdx        ; x_hidden (in-place)
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x08],rdx        ; sk_partials
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x10],rdx        ; out_bf16 = ws.x_bf16
    mov rdx,[r8 + MuseLayer.post_ffn_norm]
    mov [rax + 0x18],rdx        ; post_ffn_w
    mov rdx,[r8 + MuseLayer.res_gate_ffn]
    mov [rax + 0x20],rdx        ; res_gate_w
    mov [rax + 0x28],r13        ; next_inorm_w (0 on L61)
    mov edx,[g_draft_len]
    mov [rax + 0x30],edx        ; B
    mov dword [rax + 0x34],16   ; split_k = 16
    mov [rax + 0x38],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x3C],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x40],edx        ; clr_slot_bytes
    mov dword [rax + 0x44],MS_POST_NORM_EPS_F32
    mov dword [rax + 0x48],MS_RMS_EPS_F32
    mov dword [rax + 0x4C],MS_INV_RES_TEMP_F32
    mov r9,[r14 + 0*8]
    mov [rax + 0x50],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x58],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x60],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x68],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x70],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x78],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x80],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x88],r9
    lea r8,[g_ssq_scratch]
    mov r9,[r8 + rbx*8]
    add r9,0x7800               ; ag1024 ssq_scratch (+0x7800, 1536 B)
    mov [rax + 0x90],r9
    mov edx,[rsp+16]
    mov [rax + 0x98],edx        ; cur_ssq_off
    mov edx,[rsp+20]
    mov [rax + 0x9C],edx        ; clr_ssq_off
    mov qword [rax + 0xA0],0    ; tap_dst (default 0)
    mov qword [rax + 0xA8],0
    cmp dword [g_use_coll_32wg],0
    je .pffn_tap_done
    push rax
    mov edi,r12d
    call m_layer_to_tap_idx
    test eax,eax
    js .pffn_tap_pop
    mov r13d,eax                ; tap_idx (0..4)
    mov edi,ebx
    call df_get_taps_ctx
    test rax,rax
    jz .pffn_tap_pop
    shl r13,15                  ; tap_idx * 32768
    lea rdx,[rax + r13]
    pop rax
    mov [rax + 0xA0],rdx        ; tap_dst = taps_ctx[g] + tap_idx * 32768
    jmp .pffn_tap_done
.pffn_tap_pop:
    pop rax
.pffn_tap_done:
    mov qword [rax + 0xB0],0    ; wait_flag_ptr (default 0)
    mov qword [rax + 0xB8],0
    cmp dword [g_use_coll_32wg],0
    je .pffn_wait_done
    cmp dword [g_draft_len],MUSE_B8
    jne .pffn_wait_done
    cmp dword [g_use_pipe],0
    jne .pffn_wait_done
    cmp dword [g_use_dense_mega],0
    jne .pffn_wait_done
    ; Self-resetting bar=0 wait on #13 post_exp (edge 3: 0x2000 + il * 64 + 48, 1024 waves, 32 WGs)
    lea r8,[g_pipe_flags]
    mov r9,[r8 + rbx*8]
    mov edx,r12d
    shl edx,6                   ; il * 64
    add edx,(0x2000 + 48)
    add r9,rdx
    mov [rax + 0xB0],r9         ; wait_flag_ptr
    mov dword [rax + 0xB8],1024 ; wait_target = 16 * 16 * 4 = 1024 waves
    mov dword [rax + 0xBC],32   ; wait_n_wgs = 32
.pffn_wait_done:

    ; Launch: block_x = 256, grid_x = B * 256 (or B * 1024 if --coll-32wg), lds_bytes = 32
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_draft_len]
    shl ecx,8
    cmp dword [g_use_coll_32wg],0
    je .pffn_gx_ok
    shl ecx,2                   ; 32 WGs @ B=8
.pffn_gx_ok:
    mov r8d,256
    mov r9d,32
    cmp dword [g_use_coll_32wg],0
    je .pffn_lds_ok
    mov r9d,64                  ; 64B LDS for LDS[32] broadcast (0 trailing barriers!)
.pffn_lds_ok:
    cmp qword [rdx + 0xB0],0
    jne .pffn_enq_nobar
    call kfd_mgpu_enqueue
    jmp .ng
.pffn_enq_nobar:
    call kfd_mgpu_enqueue_nobar
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick
    call kfd_mgpu_kick_all
.skip_kick:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_dispatch_reduce_lamport_ag_norm_q4_all(edi = layer_idx)
; Fused 8-WG (B WGs) 1-Hop Lamport AG Pre-Expert Tail (nobar):
; k_reduce_lamport_ag_norm_q4_1hop_b8
; ============================================================================
m_dispatch_reduce_lamport_ag_norm_q4_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                  ; [rsp+0]=cur_slot, [rsp+4]=clr_slot, [rsp+8]=MuseLayer*, [rsp+16]=cur_ssq, [rsp+20]=clr_ssq

    mov r12d,edi                ; layer_idx
    lea r14,[g_lamp_ag512_inboxes]

    ; Advance g_lamp_ag512_idx; slot_stride = 8 * (B * 512 * 2) = B * 8192
    mov eax,[g_lamp_ag512_idx]
    lea ecx,[rax + 1]
    mov [g_lamp_ag512_idx],ecx
    mov r10d,eax
    mov r9d,[g_draft_len]
    shl r9d,13                  ; B * 8192
    mov r11d,3
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; (c % 3) * 512
    mov [rsp+16],ecx            ; cur_ssq_off
    imul edx,r9d
    mov [rsp+0],edx             ; cur_slot_bytes
    lea eax,[r10d + 2]
    xor edx,edx
    div r11d
    mov ecx,edx
    shl ecx,9                   ; ((c + 2) % 3) * 512
    mov [rsp+20],ecx            ; clr_ssq_off
    imul edx,r9d
    mov [rsp+4],edx             ; clr_slot_bytes

    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .kick

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov [rsp+8],rax             ; MuseLayer*

    mov edi,ebx
    mov esi,KID_REDUCE_LAMPORT_AG_NORM_Q4_1HOP_B8
    cmp dword [g_use_coll_32wg],0
    je .pre_kid_ok2
    cmp dword [g_draft_len],MUSE_B8
    jne .pre_kid_32wg
    cmp dword [g_use_pipe],0
    jne .pre_kid_32wg
    mov esi,KID_REDUCE_ROUTER_DEDUP_PREEXP_33WG_DEV_B8
    jmp .pre_kid_ok2
.pre_kid_32wg:
    mov esi,KID_REDUCE_LAMPORT_AG_NORM_Q4_32WG_B8
.pre_kid_ok2:
    call m_get_kern
    test rax,rax
    jz .ng
    mov r15,rax

    mov edi,ebx
    mov esi,224
    call m_alloc_ka
    mov r8,[rsp+8]
    cmp dword [r8 + MuseLayer.quant_type],MS_QUANT_BF16
    je .bf16_out
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x00],rdx        ; out_fp4
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x08],rdx        ; out_scale
    mov qword [rax + 0x10],0    ; out_bf16 = 0
    jmp .common_ka
.bf16_out:
    mov qword [rax + 0x00],0    ; out_fp4 = 0
    mov qword [rax + 0x08],0    ; out_scale = 0
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x10],rdx        ; out_bf16 (L0/L61 BF16 MoE)
.common_ka:
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x18],rdx        ; sk_partials
    mov rdx,[r8 + MuseLayer.pre_expert_norm]
    mov [rax + 0x20],rdx        ; pre_norm_w
    mov edx,[g_draft_len]
    mov [rax + 0x28],edx        ; B
    mov dword [rax + 0x2C],16   ; split_k = 16
    mov dword [rax + 0x30],MS_ROUTER_PREEXP_PER_GPU ; row_stride = 768
    mov dword [rax + 0x34],MS_N_EXPERT              ; col_offset = 256
    mov [rax + 0x38],ebx        ; my_rank
    mov edx,[rsp+0]
    mov [rax + 0x3C],edx        ; cur_slot_bytes
    mov edx,[rsp+4]
    mov [rax + 0x40],edx        ; clr_slot_bytes
    mov dword [rax + 0x44],MS_RMS_EPS_F32
    mov qword [rax + 0x48],0
    mov r9,[r14 + 0*8]
    mov [rax + 0x50],r9
    mov r9,[r14 + 1*8]
    mov [rax + 0x58],r9
    mov r9,[r14 + 2*8]
    mov [rax + 0x60],r9
    mov r9,[r14 + 3*8]
    mov [rax + 0x68],r9
    mov r9,[r14 + 4*8]
    mov [rax + 0x70],r9
    mov r9,[r14 + 5*8]
    mov [rax + 0x78],r9
    mov r9,[r14 + 6*8]
    mov [rax + 0x80],r9
    mov r9,[r14 + 7*8]
    mov [rax + 0x88],r9
    lea r8,[g_ssq_scratch]
    mov r9,[r8 + rbx*8]
    add r9,0x7000               ; ag512 ssq_scratch (+0x7000, 1536 B)
    mov [rax + 0x90],r9
    mov edx,[rsp+16]
    mov [rax + 0x98],edx        ; cur_ssq_off
    mov edx,[rsp+20]
    mov [rax + 0x9C],edx        ; clr_ssq_off
    ; Extra 33-WG fused router+dedup fields (+0xA0..+0xCF, ignored by 32-WG/8-WG kernels!)
    mov r8,[rsp+8]
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0xA0],rdx
    mov rdx,[rbp + MuseGpuWs.b8_w_table]
    mov [rax + 0xA8],rdx
    mov rdx,[r8 + MuseLayer.router_bias]
    mov [rax + 0xB0],rdx
    mov rdx,[g_ep_remap_gpu]
    test rdx,rdx
    jz .pre_33_no_rm
    mov ecx,r12d
    shl ecx,8                   ; il * 256
    add rdx,rcx
.pre_33_no_rm:
    mov [rax + 0xB8],rdx
    mov ecx,[g_exp_per_gpu]
    mov [rax + 0xC0],ecx
    mov dword [rax + 0xC4],MS_OUT_MULT_F32
    mov qword [rax + 0xC8],0
    mov qword [rax + 0xD0],0    ; wait_flag_ptr (default 0)
    mov qword [rax + 0xD8],0
    cmp dword [g_use_coll_32wg],0
    je .pre_wait_done
    cmp dword [g_draft_len],MUSE_B8
    jne .pre_wait_done
    cmp dword [g_use_pipe],0
    jne .pre_wait_done
    cmp dword [g_use_dense_mega],0
    jne .pre_wait_done
    ; Self-resetting bar=0 wait on #7 router_pre (edge 2: 0x2000 + il * 64 + 32, 768 waves, 33 WGs)
    lea r8,[g_pipe_flags]
    mov r9,[r8 + rbx*8]
    mov edx,r12d
    shl edx,6                   ; il * 64
    add edx,(0x2000 + 32)
    add r9,rdx
    mov [rax + 0xD0],r9         ; wait_flag_ptr
    mov dword [rax + 0xD8],768  ; wait_target = 12 * 16 * 4 = 768 waves
    mov dword [rax + 0xDC],33   ; wait_n_wgs = 33
.pre_wait_done:

    ; Launch: 33-WG fused (#8+#9, bar=0 self-resetting wait when enabled!)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_draft_len]
    shl ecx,8
    cmp dword [g_use_coll_32wg],0
    je .pre_enq_nobar
    shl ecx,2                   ; B * 1024 (32 WGs @ B=8)
    cmp dword [g_draft_len],MUSE_B8
    jne .pre_enq_nobar
    cmp dword [g_use_pipe],0
    jne .pre_enq_nobar
    add ecx,256                 ; +1 WG = 33 WGs (WG 32 = fused router+dedup!)
    mov r8d,256
    mov r9d,512
    cmp qword [rdx + 0xD0],0
    jne .pre_33_nobar
    call kfd_mgpu_enqueue
    jmp .ng
.pre_33_nobar:
    call kfd_mgpu_enqueue_nobar
    jmp .ng
.pre_enq_nobar:
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue_nobar
.ng:
    inc ebx
    jmp .lp

.kick:
    cmp dword [g_b8_ib_recording],0
    jne .skip_kick2
    call kfd_mgpu_kick_all
.skip_kick2:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: m_b8_ib_rec_pos(rdi = &ka.base_pos)
; Appends rdi to g_b8_ib_pos_ptrs[slot * 1024 + cnt++] when g_b8_ib_recording != 0.
; Preserves rax, rbx, rbp, rsi, r10-r15.
; ============================================================================
m_b8_ib_rec_dm:
    cmp dword [g_b8_ib_recording],0
    je .done
    mov edx,[g_b8_ib_cur_slot]
    lea r8,[g_b8_ib_dm_cnt]
    mov ecx,[r8 + rdx*4]
    cmp ecx,1024
    jae .done
    lea r9d,[rcx + 1]
    mov [r8 + rdx*4],r9d
    shl edx,10                  ; slot * 1024
    add edx,ecx
    lea r8,[g_b8_ib_dm_ptrs]
    mov [r8 + rdx*8],rdi
    lea r8,[g_b8_ib_dm_wgs]
    mov [r8 + rdx*4],esi
.done:
    ret

m_b8_ib_rec_pos:
    cmp dword [g_b8_ib_recording],0
    je .done
    mov edx,[g_b8_ib_cur_slot]
    lea r8,[g_b8_ib_pos_cnt]
    mov ecx,[r8 + rdx*4]
    cmp ecx,MUSE_IB_MAX_POS_PATCHES
    jae .done
    lea r9d,[rcx + 1]
    mov [r8 + rdx*4],r9d
    shl edx,10                  ; slot * 1024
    add edx,ecx
    lea r8,[g_b8_ib_pos_ptrs]
    mov [r8 + rdx*8],rdi
.done:
    ret

; ============================================================================
; muse_forward_b8(rdi = tok_ids_8, esi = base_pos, rdx = out_preds_8) -> eax (0 ok, <0 err)
; Complete 62-layer Muse Spark B=8 speculative verification forward pass:
; - Dense BF16 projections run with M=8 in 1 single WMMA tile pass!
; - Causal RoPE/KV & GQA run natively with B=8 (pos + b)
; - Captures tap layers [1, 16, 30, 44, 59] into df_get_taps_ctx(g) [8, 5, 8192]
; - Outputs 8 greedy target predictions into out_preds_8[0..7]
; ============================================================================
muse_forward_b8:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,72                  ; 6*8 + 72 + 8 = 128B (16B aligned)

    mov [rsp+56],rdi            ; tok_ids
    mov r13d,esi                ; base_pos
    mov [rsp+8],rdx             ; out_preds
    PROF_PHASE PROF_PH_VERIFY

    ; Precompute compacted MoE num_slots: 16 for B=8, 24 for B=16
    mov eax,16
    cmp dword [g_draft_len],MUSE_B16
    jne .b8_ns_set
    mov eax,24
.b8_ns_set:
    mov [rsp+68],eax            ; num_slots

    ; Precompute Q/KV/QKV row byte strides for packing Q|K|V
    mov eax,[g_q_dim_per_gpu]
    shl eax,2
    mov [rsp+40],eax            ; q_row_bytes
    mov ecx,[g_kv_dim_per_gpu]
    shl ecx,2
    mov [rsp+44],ecx            ; kv_row_bytes
    lea edx,[eax + ecx*2]
    mov [rsp+48],edx            ; qkv_row_bytes

    ; Increment monotonic g_dense_mega_gen (ZERO PCIe BAR writes for --dense-mega!)
    inc dword [g_dense_mega_gen]

    ; Zero per-GPU 8 KiB atomic completion flags ONLY when --pipe is enabled (--moe-mega self-resets in-kernel!)
    cmp dword [g_use_pipe],0
    je .b8_no_pipe_rst
    xor ebx,ebx
.b8_pipe_rst_lp:
    cmp ebx,[g_n_gpus]
    jge .b8_pipe_rst_sf
    lea r8,[g_pipe_flags]
    mov rdi,[r8 + rbx*8]
    xor eax,eax
    mov ecx,(0x2000 / 8)
    rep stosq
    inc ebx
    jmp .b8_pipe_rst_lp
.b8_pipe_rst_sf:
    sfence
.b8_no_pipe_rst:

    ; Stage 8b: Opt-in 3-slot PM4 IB replay (--ib-replay); default OFF = safe live ring
    cmp dword [g_use_ib_replay],0
    je .b8_embed

    ; Stage 8b: Select 3-slot IB parity (matches 3-slot Lamport ring period: 62 % 3 == 2)
    mov eax,[g_b8_ib_step]
    lea ecx,[rax + 1]
    mov [g_b8_ib_step],ecx
    xor edx,edx
    mov ecx,MUSE_IB_SLOTS
    div ecx                     ; edx = slot (0, 1, or 2)
    mov [rsp+64],edx            ; save slot

    lea r8,[g_b8_ib_ready]
    cmp dword [r8 + rdx*4],0
    jne .b8_ib_replay

    ; --- IB Record Setup (first execution of slot 0, 1, or 2) ---
    mov [g_b8_ib_cur_slot],edx
    lea r8,[g_b8_ib_pos_cnt]
    mov dword [r8 + rdx*4],0
    lea r8,[g_b8_ib_dm_cnt]
    mov dword [r8 + rdx*4],0
    mov dword [g_b8_ib_recording],1

    mov r12d,edx                ; r12d = slot
    imul r14,r12,MUSE_IB_KA_SLOT_SZ ; slot kernarg byte offset
    xor ebx,ebx
.b8_rst_ka:
    cmp ebx,[g_n_gpus]
    jge .b8_embed
    ; Clear tok patch pointer for this (slot, g)
    mov eax,r12d
    shl eax,3
    add eax,ebx
    lea r8,[g_b8_ib_tok_ptrs]
    mov qword [r8 + rax*8],0
    ; Swap ws.kernargs -> persistent slot slab and reset ka_cursor
    mov edi,ebx
    call m_get_ws
    mov rdx,[rax + MuseGpuWs.kernargs]
    lea r8,[g_b8_ib_saved_ka]
    mov [r8 + rbx*8],rdx
    lea r8,[g_b8_ib_ka_base]
    mov rdx,[r8 + rbx*8]
    add rdx,r14
    mov [rax + MuseGpuWs.kernargs],rdx
    mov qword [rax + MuseGpuWs.ka_cursor],0
    ; Begin PM4 IB recording on GPU ebx
    mov eax,r12d
    shl eax,3
    add eax,ebx
    lea r8,[g_b8_ib_va]
    mov rsi,[r8 + rax*8]
    mov edi,ebx
    mov edx,MUSE_IB_MAX_BYTES
    call kfd_mgpu_ib_begin
    inc ebx
    jmp .b8_rst_ka

.b8_ib_replay:
    ; --- Stage 8b Fast Replay Path (8 doorbell writes total for 62 layers + lm_head!) ---
    mov r12d,[rsp+64]           ; slot (0..2)

    ; 1. Patch tok_ids[0..B-1] (32B for B=8, 64B for B=16) in each GPU's persistent embed kernarg
    mov r14,[rsp+56]            ; tok_ids
    mov r8,[r14 + 0]
    mov r9,[r14 + 8]
    mov r10,[r14 + 16]
    mov r11,[r14 + 24]
    mov eax,r12d
    shl eax,3                   ; slot * 8
    lea r15,[g_b8_ib_tok_ptrs]
    lea r15,[r15 + rax*8]
    xor ebx,ebx
.b8_rp_tok:
    cmp ebx,[g_n_gpus]
    jge .b8_rp_pos_init
    mov rdi,[r15 + rbx*8]
    test rdi,rdi
    jz .b8_rp_tok_ng
    mov [rdi + 0],r8
    mov [rdi + 8],r9
    mov [rdi + 16],r10
    mov [rdi + 24],r11
    cmp dword [g_draft_len],MUSE_B16
    jne .b8_rp_tok_ng
    mov rax,[r14 + 32]
    mov [rdi + 32],rax
    mov rax,[r14 + 40]
    mov [rdi + 40],rax
    mov rax,[r14 + 48]
    mov [rdi + 48],rax
    mov rax,[r14 + 56]
    mov [rdi + 56],rax
.b8_rp_tok_ng:
    inc ebx
    jmp .b8_rp_tok

.b8_rp_pos_init:
    ; 2. Patch base_pos (r13d) in all recorded qk_rope & gqa_splitkv kernargs (~992 dwords)
    lea r8,[g_b8_ib_pos_cnt]
    mov ecx,[r8 + r12*4]
    test ecx,ecx
    jz .b8_rp_sfence
    mov eax,r12d
    shl eax,10                  ; slot * 1024
    lea r15,[g_b8_ib_pos_ptrs]
    lea r15,[r15 + rax*8]
    xor ebx,ebx
.b8_rp_pos_lp:
    cmp ebx,ecx
    jge .b8_rp_dm_init
    mov rdi,[r15 + rbx*8]
    mov [rdi],r13d
    inc ebx
    jmp .b8_rp_pos_lp

.b8_rp_dm_init:
    ; 3. Patch target_cnt = g_dense_mega_gen * total_wgs in recorded --dense-mega WB GTT kernargs (0 PCIe BAR writes!)
    lea r8,[g_b8_ib_dm_cnt]
    mov ecx,[r8 + r12*4]
    test ecx,ecx
    jz .b8_rp_sfence
    mov eax,r12d
    shl eax,10                  ; slot * 1024
    lea r15,[g_b8_ib_dm_ptrs]
    lea r15,[r15 + rax*8]
    lea r14,[g_b8_ib_dm_wgs]
    lea r14,[r14 + rax*4]
    mov r9d,[g_dense_mega_gen]
    xor ebx,ebx
.b8_rp_dm_lp:
    cmp ebx,ecx
    jge .b8_rp_sfence
    mov rdi,[r15 + rbx*8]
    mov eax,[r14 + rbx*4]
    imul eax,r9d
    mov [rdi],eax
    inc ebx
    jmp .b8_rp_dm_lp

.b8_rp_sfence:
    ; 3. Flush CPU GTT kernarg patches and advance Lamport indices in lockstep (+62)
    sfence
    add dword [g_lamp_ar8k_idx],MS_N_LAYER
    add dword [g_lamp_ar4k_idx],MS_N_LAYER
    add dword [g_lamp_ag512_idx],MS_N_LAYER
    add dword [g_lamp_ag1024_idx],MS_N_LAYER

    ; 4. Replay recorded AQL packets per GPU (with optional P1 early doorbell) -> .b8_lm_sync kicks tail!
.b8_rp_enq:
    mov eax,r12d
    shl eax,3
    lea rdi,[g_b8_ib_va]
    lea rdi,[rdi + rax*8]
    lea rsi,[g_b8_ib_dw]
    lea rsi,[rsi + rax*4]
    mov edx,[g_n_gpus]
    mov ecx,[g_early_kick_head]
    call kfd_mgpu_enqueue_ib_all_split
    jmp .b8_lm_sync

.b8_embed:
    ; 0. Embed 8 tokens into x_hidden[8, 8192] + weightless embed_norm (B=8, eps=1e-5)
    mov rdi,[rsp+56]
    call m_embed_lookup_b8

    xor ebx,ebx
.b8_enorm_g:
    cmp ebx,[g_n_gpus]
    jge .b8_start_layers
    mov edi,ebx
    call m_get_ws
    mov rsi,[rax + MuseGpuWs.x_hidden]
    mov rdx,rsi
    mov edi,ebx
    xor ecx,ecx
    mov r8d,MS_HIDDEN
    mov r9d,MS_RMS_EPS_F32
    mov r10d,MS_NORM_WEIGHTLESS
    mov r11d,[g_draft_len]
    call m_dispatch_rmsnorm_gpu
    inc ebx
    jmp .b8_enorm_g

.b8_start_layers:
    ; 1. 62-layer B=8 decoder loop (il = 0..61)
    mov dword [rsp+16],0        ; prev_had_tap_copy = 0 (set to 1 after tap layers {1,16,30,44,59})
    xor r14d,r14d
.b8_layer_lp:
    cmp r14d,MS_N_LAYER
    jge .b8_final_stage
    PROF_LAYER r14b

    ; --- 1a. Fused Input RMSNorm + BF16 (Layer 0 only; L1..61 fused into prev layer postffn tail!) ---
    test r14d,r14d
    jnz .b8_attn_start
    xor ebx,ebx
.b8_inorm_g:
    cmp ebx,[g_n_gpus]
    jge .b8_attn_start
    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov r8,[rax + MuseLayer.input_layernorm]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.x_bf16]
    xor edx,edx                 ; y_f32 = 0 (skip F32 stores)
    mov rcx,[rbp + MuseGpuWs.x_hidden]
    mov r9d,MS_HIDDEN
    mov r10d,MS_RMS_EPS_F32
    mov r11d,[g_draft_len]
    shl r11d,8
    or r11d,MS_NORM_ZERO_CENTER
    call m_dispatch_rmsnorm_bf16_gpu
    inc ebx
    jmp .b8_inorm_g

.b8_attn_start:
    ; --- 1b. TP8 B=8 Attention: Fused qkvg_proj -> k_split_qkvg_b8 -> RoPE -> Fused GQA+Gate+BF16 -> O-proj ---
    xor ebx,ebx                 ; g = 0..n_gpus-1
.b8_attn_g:
    cmp ebx,[g_n_gpus]
    jge .b8_attn_ar

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; MuseLayer*

    ; 1b.1 Fused Q|K|V|AttnGate Split-K (n128_tdm, sk=8, M=B, N=2304, K=8192) -> sk_partials
    ; Stage 10a Compute Overlap: on post-tap layers il in {2, 17, 31, 45, 60}, when the previous
    ; layer emitted tap copies, tap_copy[b=0] already barriered against postffn_tail (x_bf16 ready),
    ; so qkvg_proj launches with nobar=1 concurrently with tap_copy[0..7] (disjoint buffers)!
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.qkvg_proj]
    mov r8d,MS_QKVG_DIM_PER_GPU
    mov r9d,MS_HIDDEN
    mov r10d,[g_draft_len]
    mov r11d,((8 << 8) | 4)     ; sk=8 + N64 W2 TDM , bar by default
    or r11d,[rsp+16]            ; nobar=1 on post-tap layers {2, 17, 31, 45, 60} when tap_copy ran
    cmp dword [g_use_fp8_kv],0
    jne .b8_qkvg_go
    cmp dword [g_use_coll_32wg],0
    je .b8_qkvg_go
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_qkvg_go
    cmp dword [g_use_pipe],0
    jne .b8_qkvg_go
    cmp dword [g_use_dense_mega],0
    jne .b8_qkvg_go
    ; Edge 0: signal g_pipe_flags + 0x2000 + il * 64 + 0 for bar=0 #2 rope_w8g!
    mov eax,r14d
    shl eax,6
    add eax,0x2000
    shl eax,16
    or r11d,eax
.b8_qkvg_go:
    call m_dispatch_bf16_gemm_sk_m_gpu

    ; 1b.2 Stage 11c/12 Super-Fused Reduce Split-K + Q/K Norm + RoPE + KV Write (BF16 8-WG or FP8) + AttnGate
    ; BF16 uses 8-WG k_reduce_qkvg_rope_kv_bf16_w8g
    mov edi,ebx
    mov esi,KID_REDUCE_QKVG_ROPE_KV_BF16_W8G
    cmp dword [g_use_fp8_kv],0
    je .b8_rope_kid_ok
    mov esi,KID_REDUCE_QKVG_ROPE_KV_FP8
.b8_rope_kid_ok:
    call m_get_kern
    test rax,rax
    jz .b8_gqa
    mov r15,rax

    mov edi,ebx
    mov esi,80
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x00],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x18],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x20],rdx
    mov [rax + 0x28],r13d       ; base_pos (IB-patchable!)
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x2C],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x30],edx
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x34],r9d
    mov dword [rax + 0x38],MS_QK_SCALE_F32
    mov ecx,[g_draft_len]
    or ecx,(8 << 16)            ; B_and_sk: lo16 = B, hi16 = split_k (8)
    mov [rax + 0x3C],ecx
    mov qword [rax + 0x40],0    ; wait_flag_ptr (default 0)
    mov qword [rax + 0x48],0
    cmp dword [g_use_fp8_kv],0
    jne .b8_rope_wait_done
    cmp dword [g_use_coll_32wg],0
    je .b8_rope_wait_done
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_rope_wait_done
    cmp dword [g_use_pipe],0
    jne .b8_rope_wait_done
    cmp dword [g_use_dense_mega],0
    jne .b8_rope_wait_done
    ; Edge 0: bar=0 wait on #1 qkvg (576 waves, 8 WGs)
    lea r8,[g_pipe_flags]
    mov r9,[r8 + rbx*8]
    mov edx,r14d
    shl edx,6
    add edx,0x2000
    add r9,rdx
    mov [rax + 0x40],r9
    mov dword [rax + 0x48],576  ; 36 * 8 * 2 = 576 waves
    mov dword [rax + 0x4C],8    ; 8 WGs
.b8_rope_wait_done:

    lea rdi,[rax + 0x28]
    call m_b8_ib_rec_pos

    cmp dword [g_use_fp8_kv],0
    jne .b8_rope_fp8_launch
    ; 8-WG BF16: grid_x = B * 384 (8 WGs @ B=8, 16 WGs @ B=16), block_x = 384, lds = 0
    mov ecx,[g_draft_len]
    imul ecx,ecx,384
    mov r8d,384
    jmp .b8_rope_enq
.b8_rope_fp8_launch:
    ; FP8: grid_x = B * (2*n_q + 2*n_kv) * 32, block_x = 32, lds = 0
    mov ecx,[g_q_per_gpu]
    add ecx,[g_kv_per_gpu]
    shl ecx,1                   ; 2*n_q + 2*n_kv (36 in TP8)
    imul ecx,[g_draft_len]
    shl ecx,5                   ; * 32
    mov r8d,32
.b8_rope_enq:
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    xor r9d,r9d
    cmp qword [rdx + 0x40],0
    jne .b8_rope_nobar
    call kfd_mgpu_enqueue
    jmp .b8_gqa
.b8_rope_nobar:
    call kfd_mgpu_enqueue_nobar

.b8_gqa:
    ; Exact 2-Term BF16 WMMA GQA with measured crossover dispatch (when --fp8-kv OFF):
    ; eff_ctx = is_full ? (base_pos + B) : min(base_pos + B, 2048)
    ; eff_ctx <= 512 -> 1-Pass k_gqa_verify_fused_1k_bf16
    ; 512 < eff <= 4096 -> 2-Pass WMMA Split-KV sp=6
    ; eff_ctx > 4096 -> 2-Pass WMMA Split-KV sp=12
    cmp dword [g_use_fp8_kv],0
    jne .b8_gqa_splitkv
    cmp dword [g_use_gqa_1pass],0
    jne .b8_gqa_legacy_1pass

    mov r8,[rsp+0]
    mov eax,r13d
    add eax,[g_draft_len]       ; eax = base_pos + B
    cmp dword [r8 + MuseLayer.is_full_attn],0
    jne .b8_gqa_eff_ok
    cmp eax,2048
    jle .b8_gqa_eff_ok
    mov eax,2048
.b8_gqa_eff_ok:
    cmp eax,512
    jle .b8_gqa_wmma_1pass

    ; --- 2-Pass WMMA Split-KV GQA (n_splits = 6 if eff_ctx <= 4096, else 12) ---
    mov ecx,6
    cmp eax,4096
    jle .b8_wmma_sp_ok
    mov ecx,12
.b8_wmma_sp_ok:
    mov [rsp+36],ecx            ; save n_splits (6 or 12)

    mov edi,ebx
    mov esi,KID_GQA_VERIFY_WMMA_SPLITKV_BF16
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x00],rdx        ; partials
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx        ; qkv_in
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x10],rdx        ; k_cache
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x18],rdx        ; v_cache
    mov [rax + 0x20],r13d       ; base_pos (IB-patchable!)
    mov ecx,[g_draft_len]
    mov [rax + 0x24],ecx        ; B
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x28],r9d        ; is_full_attn
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x2C],ecx        ; q_heads_pg
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x30],edx        ; kv_heads_pg
    mov ecx,[rsp+36]
    mov [rax + 0x34],ecx        ; n_splits (6 or 12)
    mov qword [rax + 0x38],0

    lea rdi,[rax + 0x20]
    call m_b8_ib_rec_pos

    ; Pass 1: grid_x = B * kv_heads_pg * n_splits * 256, block_x = 256, lds = 18432
    mov ecx,[g_kv_per_gpu]
    imul ecx,[g_draft_len]
    imul ecx,[rsp+36]
    shl ecx,8                   ; * 256
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,18432
    call kfd_mgpu_enqueue

    ; Pass 2: 8-WG Base-2 Merge + O-Norm + AttnGate + BF16
    mov edi,ebx
    mov esi,KID_GQA_VERIFY_WMMA_SPLITKV_MERGE_BF16
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,48
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx        ; out_bf16
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x08],rdx        ; partials
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x10],rdx        ; attn_gate
    mov ecx,[g_q_per_gpu]
    imul ecx,[g_draft_len]      ; total_heads = B * q_heads_pg
    mov [rax + 0x18],ecx
    mov edx,[rsp+36]
    mov [rax + 0x1C],edx        ; n_splits
    mov qword [rax + 0x20],0    ; out_f32 = 0
    mov qword [rax + 0x28],0

    add ecx,15
    shr ecx,4
    shl ecx,9                   ; ((total_heads + 15) / 16) * 512
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    xor r9d,r9d
    call kfd_mgpu_enqueue
    jmp .b8_oproj

.b8_gqa_wmma_1pass:

    mov edi,ebx
    mov esi,KID_GQA_VERIFY_FUSED_1K_BF16
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,80
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx        ; out_bf16
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx        ; qkv_in
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x10],rdx        ; k_cache
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x18],rdx        ; v_cache
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x20],rdx        ; attn_gate
    mov [rax + 0x28],r13d       ; base_pos (IB-patchable!)
    mov ecx,[g_draft_len]
    mov [rax + 0x2C],ecx        ; B
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x30],r9d        ; is_full_attn
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x34],ecx        ; q_heads_pg
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x38],edx        ; kv_heads_pg
    mov dword [rax + 0x3C],0
    mov qword [rax + 0x40],0    ; out_f32 = 0 (BF16 only)
    mov qword [rax + 0x48],0

    lea rdi,[rax + 0x28]
    call m_b8_ib_rec_pos

    ; Exact 2-Term BF16 WMMA 8Q-per-WG FlashAttention: grid_x = B * kv_heads_pg * 256, block_x = 256, lds = 18432
    mov ecx,[g_kv_per_gpu]
    imul ecx,[g_draft_len]
    shl ecx,8                   ; * 256 (16 WGs @ B=8 TP8, 32 WGs @ B=16)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,18432
    call kfd_mgpu_enqueue
    jmp .b8_oproj

.b8_gqa_legacy_1pass:

    mov edi,ebx
    mov esi,KID_GQA_VERIFY_BF16_FUSED
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x18],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x20],rdx
    mov [rax + 0x28],r13d       ; base_pos (IB-patchable!)
    mov ecx,[g_draft_len]
    mov [rax + 0x2C],ecx        ; B
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x30],r9d
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x34],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x38],edx
    mov dword [rax + 0x3C],0

    lea rdi,[rax + 0x28]
    call m_b8_ib_rec_pos

    ; grid_x = B * kv_heads_pg * 256, block_x = 256, lds = 512
    mov ecx,[g_kv_per_gpu]
    imul ecx,[g_draft_len]
    shl ecx,8
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,512
    call kfd_mgpu_enqueue
    jmp .b8_oproj

.b8_gqa_splitkv:
    ; 1b.6 Batch-4 8-Token FlashDecoding Split-KV GQA (BF16 b8 lds=4096 or FP8 lds=2048)
    ; Post-VRAM-fix exact 96-CU multiples: <=512 -> 6 , >512 -> 12
    mov eax,6
    cmp r13d,512
    jle .b8_gqa_sp_ok
    mov eax,12
.b8_gqa_sp_ok:
    mov [rsp+36],eax            ; save n_splits for both Pass 1 and Pass 2

    mov edi,ebx
    mov esi,KID_GQA_VERIFY_SPLITKV_BF16_B8
    cmp dword [g_use_fp8_kv],0
    je .b8_gqa_kid_ok
    mov esi,KID_GQA_VERIFY_SPLITKV_FP8
.b8_gqa_kid_ok:
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.q_rot]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_k]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.kv_cache_v]
    mov [rax + 0x18],rdx
    mov [rax + 0x20],r13d       ; base_pos
    mov ecx,[g_draft_len]
    mov [rax + 0x24],ecx
    mov r9d,[r8 + MuseLayer.is_full_attn]
    mov [rax + 0x28],r9d
    mov ecx,[g_q_per_gpu]
    mov [rax + 0x2C],ecx
    mov edx,[g_kv_per_gpu]
    mov [rax + 0x30],edx
    mov ecx,[rsp+36]            ; dynamic n_splits (3, 8, or 16)
    mov [rax + 0x34],ecx
    mov qword [rax + 0x38],0    ; done_flag_ptr = 0 (bar=1)

    lea rdi,[rax + 0x20]
    call m_b8_ib_rec_pos

    ; grid_x = B * kv_heads_pg * n_splits * 256, block_x = 256, lds = 4096 (BF16 b8) or 2048 (FP8)
    mov ecx,[g_kv_per_gpu]
    imul ecx,[g_draft_len]
    imul ecx,[rsp+36]
    shl ecx,8                   ; * 256
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,4096
    cmp dword [g_use_fp8_kv],0
    je .b8_gqa_enq
    mov r9d,2048
.b8_gqa_enq:
    call kfd_mgpu_enqueue

    ; Pass 2: 8-WG k_gqa_splitkv_merge_bf16_w8g -> ws.x_bf16
    mov edi,ebx
    mov esi,KID_GQA_SPLITKV_MERGE_BF16_W8G
    call m_get_kern
    test rax,rax
    jz .b8_oproj
    mov r15,rax

    mov edi,ebx
    mov esi,48
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.attn_gate]
    mov [rax + 0x10],rdx
    mov ecx,[g_q_per_gpu]
    imul ecx,[g_draft_len]  ; B * q_heads_pg
    mov [rax + 0x18],ecx
    mov edx,[rsp+36]            ; dynamic n_splits (3, 8, or 16)
    mov [rax + 0x1C],edx
    mov qword [rax + 0x20],0    ; out_f32 = 0 (BF16 only)
    mov qword [rax + 0x28],0

    ; grid_x = ((total_heads + 15) / 16) * 512 (8 WGs @ B=8 TP8, 16 WGs @ B=16 TP8), block_x = 512, lds = 0
    add ecx,15
    shr ecx,4
    shl ecx,9                   ; * 512
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    xor r9d,r9d
    call kfd_mgpu_enqueue

.b8_oproj:
    ; If --dense-mega enabled, #5 o_proj is fused directly into #6 k_oproj_lamport_ar_mega_b8!
    cmp dword [g_use_dense_mega],0
    jne .b8_oproj_skip
    ; 1b.9 o_proj (M=B, N=8192, K=q_dim_pg, sk=g_oproj_sk) -> ws.sk_partials (fused into k_lamport_ar_attn_tail_b8!)
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.o_proj]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_HIDDEN
    mov r9d,[g_q_dim_per_gpu]
    mov r10d,[g_draft_len]
    mov r11d,[g_oproj_sk]
    shl r11d,8                  ; split_k = g_oproj_sk (2), nobar = 0
    or r11d,4                   ; N64 W2 TDM
    cmp dword [g_use_coll_32wg],0
    je .b8_oproj_old_pipe
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_oproj_go
    cmp dword [g_use_pipe],0
    jne .b8_oproj_go
    cmp dword [g_use_dense_mega],0
    jne .b8_oproj_go
    ; Edge 1: signal g_pipe_flags + 0x2000 + il * 64 + 16 for bar=0 #6 attn_tail_64wg!
    mov eax,r14d
    shl eax,6
    add eax,(0x2000 + 16)
    shl eax,16
    or r11d,eax
    jmp .b8_oproj_go
.b8_oproj_old_pipe:
    cmp dword [g_use_pipe],0
    je .b8_oproj_go
    mov eax,r14d
    shl eax,4
    add eax,0x1000              ; flag_off = 0x1000 + il * 16 + 0
    shl eax,16
    or r11d,eax
.b8_oproj_go:
    call m_dispatch_bf16_gemm_sk_m_gpu
.b8_oproj_skip:

    inc ebx
    jmp .b8_attn_g

.b8_attn_ar:
    ; --- 1c. Super-Fused 4-in-1 Attn Tail (Lamport B128 AR + post_attn_norm + res_gate_attn + pre_ffn_norm BF16) ---
    mov edi,r14d
    call m_dispatch_lamport_ar_attn_tail_all

.b8_pre_ffn:
    ; --- 1d. Joint Router|PreExp WMMA [768, 8192] (x_bf16 already populated!) + Demux + Lamport AllGather ---
    xor ebx,ebx
.b8_ffn_prep_g:
    cmp ebx,[g_n_gpus]
    jge .b8_pre_exp_ag

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; MuseLayer*

    ; Joint TP8 Router[256] || PreExp[512] BF16 WMMA -> sk_partials
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.router_preexp_proj]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_ROUTER_PREEXP_PER_GPU
    mov r9d,MS_HIDDEN
    mov r10d,[g_draft_len]
    mov r11d,(16 << 8)          ; sk=16 + N64 TDM3
    cmp dword [g_use_coll_32wg],0
    je .b8_rpre_go
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_rpre_go
    cmp dword [g_use_pipe],0
    jne .b8_rpre_go
    cmp dword [g_use_dense_mega],0
    jne .b8_rpre_go
    ; Edge 2: signal g_pipe_flags + 0x2000 + il * 64 + 32 for bar=0 #8+#9 33wg_dev!
    mov eax,r14d
    shl eax,6
    add eax,(0x2000 + 32)
    shl eax,16
    or r11d,eax
.b8_rpre_go:
    call m_dispatch_bf16_gemm_sk_m_gpu

    ; If --coll-32wg & B=8 & !pipe, #8 router+dedup is FUSED into WG 32 of #9
    cmp dword [g_use_coll_32wg],0
    je .b8_do_sep_rd
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_do_sep_rd
    cmp dword [g_use_pipe],0
    je .b8_ffn_prep_ng
.b8_do_sep_rd:

    ; Stage 8c Fused Reduce Split-K[0..255] + Router Top-8 + Dedup Compact -> b8_active_ids + b8_w_table
    mov edi,ebx
    mov esi,KID_REDUCE_ROUTER_DEDUP_B8
    cmp dword [g_draft_len],MUSE_B16
    je .b8_rd_b16
    cmp dword [g_use_pipe],0
    jne .b8_rd_pipe
    cmp qword [g_ep_remap_gpu],0
    je .b8_rd_get_k
    mov esi,KID_REDUCE_ROUTER_DEDUP_B8_REMAP
    jmp .b8_rd_get_k
.b8_rd_pipe:
    mov esi,KID_REDUCE_ROUTER_DEDUP_PIPE_B8
    jmp .b8_rd_get_k
.b8_rd_b16:
    mov esi,KID_REDUCE_ROUTER_DEDUP_B16
.b8_rd_get_k:
    call m_get_kern
    test rax,rax
    jz .b8_ffn_prep_ng
    mov r15,rax

    mov edi,ebx
    mov esi,80
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.b8_w_table]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.router_bias]
    mov [rax + 0x18],rdx
    mov qword [rax + 0x20],0    ; n_active_out = 0
    mov [rax + 0x28],ebx        ; ep_rank
    mov ecx,[g_exp_per_gpu]
    mov [rax + 0x2C],ecx        ; experts_per_gpu
    mov dword [rax + 0x30],MS_OUT_MULT_F32
    mov ecx,[g_draft_len]
    mov [rax + 0x34],ecx
    mov dword [rax + 0x38],16
    mov dword [rax + 0x3C],MS_ROUTER_PREEXP_PER_GPU
    mov qword [rax + 0x40],0
    mov qword [rax + 0x48],0
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_rd_launch
    cmp dword [g_use_pipe],0
    jne .b8_rd_set_pipe
    mov rdx,[g_ep_remap_gpu]
    test rdx,rdx
    jz .b8_rd_launch
    mov ecx,r14d
    shl ecx,8                   ; il * 256
    add rdx,rcx
    mov [rax + 0x40],rdx        ; ep_remap_layer
    jmp .b8_rd_launch
.b8_rd_set_pipe:
    lea r8,[g_pipe_flags]
    mov rdx,[r8 + rbx*8]
    mov ecx,r14d
    shl ecx,4
    add ecx,(0x1000 + 4)
    add rdx,rcx
    mov [rax + 0x40],rdx        ; done_flag_ptr
    mov dword [rax + 0x48],192  ; target_cnt = 192 waves
.b8_rd_launch:

    ; Launch: block_x = 256, grid_x = 256, lds_bytes = 512 (B=8) or 1024 (B=16)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,256
    mov r8d,256
    mov r9d,512
    cmp dword [g_draft_len],MUSE_B16
    jne .b8_rd_enq
    mov r9d,1024
    call kfd_mgpu_enqueue
    jmp .b8_ffn_prep_ng
.b8_rd_enq:
    cmp dword [g_use_pipe],0
    jne .b8_rd_nobar
    call kfd_mgpu_enqueue
    jmp .b8_ffn_prep_ng
.b8_rd_nobar:
    call kfd_mgpu_enqueue_nobar

.b8_ffn_prep_ng:
    inc ebx
    jmp .b8_ffn_prep_g

.b8_pre_exp_ag:
    ; Stage 8c Super-Fused 4-in-1 Pre-Expert Tail:
    ; reduce_splitk[256..767] + Lamport AG(512->4096) + pre_expert_norm + MXFP4 quant (L1..60) / BF16 out (L0/L61)
    mov edi,r14d
    call m_dispatch_reduce_lamport_ag_norm_q4_all

.b8_moe_branch:
    ; Check layer quant_type (0=BF16 L0/L61, 1=MXFP4 L1..60)
    xor edi,edi
    mov esi,r14d
    call st_get_layer
    cmp dword [rax + MuseLayer.quant_type],MS_QUANT_BF16
    je .b8_exp_bf16_path

    ; --- 1e-MXFP4. Deduplicated Batched M=8 Grouped MoE MXFP4 WMMA (L1..60, ZERO host sync!) ---
    xor ebx,ebx                 ; g = 0..n_gpus-1
.b8_mxfp4_g:
    cmp ebx,[g_n_gpus]
    jge .b8_exp_ar

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; MuseLayer*

    ; Single-Kernel Persistent MoE gu+dn Mega-Kernel (--moe-mega: 1 dispatch, 288 WGs x 64t, 38 KiB LDS, ZERO bar=1!)
    cmp dword [g_use_moe_mega],0
    je .b8_mxfp4_2disp
    mov r8,[rsp+0]
    cmp qword [r8 + MuseLayer.exp_gate_w],0
    je .b8_mxfp4_ng
    cmp qword [r8 + MuseLayer.exp_dn_w],0
    je .b8_mxfp4_ng
    mov edi,ebx
    mov esi,KID_MOE_GROUPED_GU_DN_MEGA
    call m_get_kern
    test rax,rax
    jz .b8_mxfp4_ng
    mov r15,rax

    mov edi,ebx
    mov esi,144
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.b8_exp_fp4]
    mov [rax + 0x00],rdx        ; mid_fp4
    mov rdx,[rbp + MuseGpuWs.b8_exp_scale]
    mov [rax + 0x08],rdx        ; mid_scale
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x10],rdx        ; A_base
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x18],rdx        ; As_base
    mov rdx,[r8 + MuseLayer.exp_gate_w]
    mov [rax + 0x20],rdx        ; Wg_base
    mov rdx,[r8 + MuseLayer.exp_gate_s]
    mov [rax + 0x28],rdx        ; Wgs_base
    mov rdx,[r8 + MuseLayer.exp_up_w]
    mov [rax + 0x30],rdx        ; Wu_base
    mov rdx,[r8 + MuseLayer.exp_up_s]
    mov [rax + 0x38],rdx        ; Wus_base
    mov rdx,[rbp + MuseGpuWs.b8_exp_dn]
    mov [rax + 0x40],rdx        ; C_base (BF16 out)
    mov rdx,[r8 + MuseLayer.exp_dn_w]
    mov [rax + 0x48],rdx        ; Wd_base
    mov rdx,[r8 + MuseLayer.exp_dn_s]
    mov [rax + 0x50],rdx        ; Wds_base
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x58],rdx        ; local_ids
    lea r9,[g_pipe_flags]
    mov rdx,[r9 + rbx*8]
    lea ecx,[r14d - 1]
    shl ecx,7                   ; (il - 1) * 128B (gu_done[16] + dn_done[16] for self-reset, 60*128=7680 < 8KiB!)
    add rdx,rcx
    mov [rax + 0x60],rdx        ; slot_done_flags
    mov ecx,[g_draft_len]
    mov [rax + 0x68],ecx        ; M
    mov dword [rax + 0x6C],MS_MOE_INTER
    mov dword [rax + 0x70],MS_MOE_HIDDEN
    mov dword [rax + 0x74],(MS_MOE_INTER * (MS_MOE_HIDDEN / 2))
    mov dword [rax + 0x78],(MS_MOE_INTER * (MS_MOE_HIDDEN / 32))
    mov dword [rax + 0x7C],(MS_MOE_HIDDEN * (MS_MOE_INTER / 2))
    mov dword [rax + 0x80],(MS_MOE_HIDDEN * (MS_MOE_INTER / 32))
    mov dword [rax + 0x84],0x80001000 ; bit 31 = BF16 out + w_table_off = 0x1000
    mov dword [rax + 0x88],128  ; gen_target = N_gu / 32 = 128
    mov ecx,[rsp+68]
    mov [rax + 0x8C],ecx        ; num_slots (16 for B=8, 24 for B=16)

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov ecx,(288 * 64)          ; 288 WGs x 64t = 3 WGs/CU across 96 CUs
    mov r8d,64
    mov r9d,38912               ; 38 KiB LDS
    call kfd_mgpu_enqueue
    jmp .b8_mxfp4_ng

.b8_mxfp4_2disp:
    mov edi,ebx
    mov esi,KID_LXE_MOE_DN_V3_PIPE
    cmp dword [g_use_tdm3],0
    jne .use_dn_tdm3
    cmp dword [g_use_pipe],0
    jne .use_dn_pipe
    jmp .use_dn_n128
.use_dn_pipe:
    mov esi,KID_MOE_GROUPED_DN_N256_TDM_PIPE
    jmp .use_dn_n128
.use_dn_tdm3:
    mov esi,KID_MOE_GROUPED_DN_N64_TDM3
.use_dn_n128:
    call m_get_kern
    test rax,rax
    jz .b8_mxfp4_ng
    mov [rsp+24],rax            ; down_proj desc_va (N128, N128_PERSIST, N128_PIPE, or N64 TDM3)

    mov edi,ebx
    mov esi,KID_MOE_GROUPED_GU_SWIGLU_N128_TDM_Q4
    cmp dword [g_use_tdm3],0
    jne .use_gu_tdm3
    cmp dword [g_use_pipe],0
    jne .use_gu_pipe
    cmp dword [g_use_gu_highbw],0
    je .use_gu_n128
    cmp dword [g_use_gu_highbw],2
    je .use_gu_static
    mov esi,KID_MOE_GROUPED_GU_HIGHBW_PERSIST
    jmp .use_gu_n128
.use_gu_static:
    mov esi,KID_LXE_MOE_GU_V3_PIPE
    jmp .use_gu_n128
.use_gu_pipe:
    mov esi,KID_MOE_GROUPED_GU_HIGHBW_PIPE
    jmp .use_gu_n128
.use_gu_tdm3:
    mov esi,KID_MOE_GROUPED_GU_SWIGLU_N64_TDM3_Q4
.use_gu_n128:
    call m_get_kern
    test rax,rax
    jz .b8_mxfp4_ng
    mov [rsp+32],rax            ; fused gate+up+SwiGLU+MXFP4 quant desc_va (N128 or N64 TDM3)

    ; Stage 8c: expert_fp4/expert_scale AND b8_active_ids/b8_w_table ALREADY populated!

    ; Step 2c: Stage 9 4-Wave TDM N_TILE=128 Fused gate+up+SwiGLU+MXFP4 Quant (LDS=77824B -> 4 WGs/CU, active mask)
    ; 96B kernarg: +00 out_fp4, +08 out_scale, +10 A_base, +18 As_base,
    ; +20 Wg, +28 Wgs, +30 Wu, +38 Wus, +40 local_ids,
    ; +48 M, +4C N, +50 K, +54 W_stride, +58 Ws_stride, +5C pad
    mov r8,[rsp+0]
    cmp qword [r8 + MuseLayer.exp_gate_w],0
    je .b8_mxfp4_ng
    cmp qword [r8 + MuseLayer.exp_gate_s],0
    je .b8_mxfp4_ng
    cmp qword [r8 + MuseLayer.exp_up_w],0
    je .b8_mxfp4_ng
    cmp qword [r8 + MuseLayer.exp_up_s],0
    je .b8_mxfp4_ng

    mov edi,ebx
    mov esi,112
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.b8_exp_fp4]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.b8_exp_scale]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.expert_fp4]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.expert_scale]
    mov [rax + 0x18],rdx
    mov rdx,[r8 + MuseLayer.exp_gate_w]
    mov [rax + 0x20],rdx
    mov rdx,[r8 + MuseLayer.exp_gate_s]
    mov [rax + 0x28],rdx
    mov rdx,[r8 + MuseLayer.exp_up_w]
    mov [rax + 0x30],rdx
    mov rdx,[r8 + MuseLayer.exp_up_s]
    mov [rax + 0x38],rdx
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x40],rdx
    mov ecx,[g_draft_len]
    mov [rax + 0x48],ecx
    mov dword [rax + 0x4C],MS_MOE_INTER
    mov dword [rax + 0x50],MS_MOE_HIDDEN
    mov dword [rax + 0x54],(MS_MOE_INTER * (MS_MOE_HIDDEN / 2))
    mov dword [rax + 0x58],(MS_MOE_INTER * (MS_MOE_HIDDEN / 32))
    mov dword [rax + 0x5C],0x1000 ; Stage 9: w_table_off = b8_w_table - b8_active_ids (active-token epilogue mask)
    lea r8,[g_pipe_flags]
    mov rdx,[r8 + rbx*8]
    lea ecx,[r14d - 1]
    shl ecx,7                   ; (il - 1) * 128B (gu_done[16] + dn_done[16])
    add rdx,rcx
    mov [rax + 0x60],rdx        ; bar=0 slot_done_flags
    mov qword [rax + 0x68],0
    jmp .gu_flag_done
    cmp dword [g_use_tdm3],0
    jne .gu_flag_done
    cmp dword [g_use_pipe],0
    je .gu_flag_done
    lea r8,[g_pipe_flags]
    mov rdx,[r8 + rbx*8]
    lea ecx,[r14d - 1]
    shl ecx,6                   ; (il - 1) * 64B (16 slots * 4B)
    add rdx,rcx
    mov [rax + 0x60],rdx        ; slot_done_flags
.gu_flag_done:

    ; Launch: N128 -> grid_x=num_slots*(N/128)*128, bx=128, lds=77824;
    ; HighBW/Pipe -> grid_x=num_slots*(N/64)*64, bx=64, lds=38912 (38 KiB -> 8 WGs/CU);
    ; N64 TDM3 -> grid_x=num_slots*(N/64)*128, bx=128, lds=58368
    mov edi,ebx
    mov rsi,[rsp+32]
    mov rdx,rax
    mov ecx,[rsp+68]
    imul ecx,ecx,((MS_MOE_INTER / 128) * 128)
    mov r8d,128
    mov r9d,77824
    cmp dword [g_use_tdm3],0
    jne .gu_launch_tdm3
    cmp dword [g_use_pipe],0
    jne .gu_launch_highbw
    cmp dword [g_use_gu_highbw],0
    je .launch_gu
    cmp dword [g_use_gu_highbw],2
    je .gu_launch_highbw
    ; Persistent GU
    mov ecx,(288 * 64)
.gu_launch_highbw:
    mov r8d,64                  ; block_x = 64 (2 Wave32s, N_TILE=64)
    mov r9d,53248               ; 52 KiB LDS
    jmp .launch_gu
.gu_launch_tdm3:
    shl ecx,1                   ; N/64 = 2 * (N/128)
    mov r9d,58368               ; 57 KiB -> 5 WGs/CU = 20 waves/CU!
.launch_gu:
    cmp dword [g_use_tdm3],0
    jne .launch_gu_rel
    cmp dword [g_use_pipe],0
    jne .launch_gu_rel
    cmp dword [g_use_gu_highbw],2
    jne .launch_gu_rel
    call kfd_mgpu_enqueue_norel ; #10 k_lxe_moe_gu_v3_pipe -> #11 bar=0 SCOPE_DEV consumer!
    jmp .launch_gu_done
.launch_gu_rel:
    call kfd_mgpu_enqueue
.launch_gu_done:

    ; Step 2d: 4-Wave TDM Grouped down_proj (M=B, num_slots) -> b8_exp_dn[num_slots, B, 4096]
    mov r8,[rsp+0]
    mov r9,[r8 + MuseLayer.exp_dn_w]
    mov r10,[r8 + MuseLayer.exp_dn_s]
    test r9,r9
    jz .b8_mxfp4_ng
    test r10,r10
    jz .b8_mxfp4_ng

    push r9
    push r10
    mov edi,ebx
    mov esi,96
    call m_alloc_ka
    pop r10
    pop r9
    mov rdx,[rbp + MuseGpuWs.b8_exp_dn]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.b8_exp_fp4]
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.b8_exp_scale]
    mov [rax + 0x10],rdx
    mov [rax + 0x18],r9
    mov [rax + 0x20],r10
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x28],rdx
    mov ecx,[g_draft_len]
    mov [rax + 0x30],ecx
    mov dword [rax + 0x34],MS_MOE_HIDDEN
    mov dword [rax + 0x38],MS_MOE_INTER
    mov edx,ecx
    imul edx,edx,(MS_MOE_INTER / 2)
    mov [rax + 0x3C],edx
    mov edx,ecx
    imul edx,edx,(MS_MOE_INTER / 32)
    mov [rax + 0x40],edx
    mov dword [rax + 0x44],(MS_MOE_HIDDEN * (MS_MOE_INTER / 2))
    mov dword [rax + 0x48],(MS_MOE_HIDDEN * (MS_MOE_INTER / 32))
    mov dword [rax + 0x4C],0x80001000 ; BF16 out + active-token mask w_table_off=0x1000
    lea r8,[g_pipe_flags]
    mov rdx,[r8 + rbx*8]
    lea ecx,[r14d - 1]
    shl ecx,7                   ; (il - 1) * 128B
    add rdx,rcx
    mov [rax + 0x50],rdx        ; bar=0 slot_done_flags
    mov dword [rax + 0x58],128  ; gen_target = N/32 = 128 waves/slot
    mov dword [rax + 0x5C],1    ; self_reset = 1 (--ib-replay compatible!)
    jmp .dn_flag_done
    cmp dword [g_use_tdm3],0
    jne .dn_flag_done
    cmp dword [g_use_pipe],0
    je .dn_flag_done
    lea r8,[g_pipe_flags]
    mov rdx,[r8 + rbx*8]
    lea ecx,[r14d - 1]
    shl ecx,6                   ; (il - 1) * 64B
    add rdx,rcx
    mov [rax + 0x50],rdx        ; slot_done_flags
    mov dword [rax + 0x58],128  ; gen_target = N/32 = 4096/32 = 128 waves/slot
.dn_flag_done:

    ; Launch: N128 v2 -> grid_x=num_slots*(N/128)*128, lds=73728 (72 KiB -> 4 WGs/CU!)
    mov edi,ebx
    mov rsi,[rsp+24]
    mov rdx,rax
    mov ecx,[rsp+68]
    imul ecx,ecx,((MS_MOE_HIDDEN / 64) * 64)
    mov r8d,64                  ; w2s4: 2-wave N_TILE=64
    mov r9d,45056               ; w2s4: 44 KiB LDS
    cmp dword [g_use_tdm3],0
    jne .dn_launch_tdm3
    call kfd_mgpu_enqueue_nobar ; bar=0 per-slot pipelined launch!
    jmp .b8_mxfp4_ng
.dn_launch_nobar:
    call kfd_mgpu_enqueue_nobar
    jmp .b8_mxfp4_ng
.dn_launch_tdm3:
    shl ecx,1                   ; N/64 = 2 * (N/128)
    mov r9d,29184               ; 28.5 KiB -> 8+ WGs/CU!
    call kfd_mgpu_enqueue

    ; Step 2e fused into .b8_exp_ar (k_lamport_moe_finalize_8gpu_b128)!

.b8_mxfp4_ng:
    inc ebx
    jmp .b8_mxfp4_g

.b8_exp_bf16_path:
    ; --- 1e-BF16. Zero-Sync Hardware TDM Grouped BF16 MoE (L0 & L61, 16 compacted slots) ---
    ; x_bf16[0..64KiB) ALREADY populated by fused pre_expert AG+norm!
    xor ebx,ebx                 ; g = 0..n_gpus-1
.b8_bf16_g:
    cmp ebx,[g_n_gpus]
    jge .b8_exp_ar

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax             ; MuseLayer*

    mov edi,ebx
    mov esi,KID_MOE_GROUPED_BF16_GU_SWIGLU_TDM
    call m_get_kern
    test rax,rax
    jz .b8_bf16_next_g
    mov [rsp+32],rax            ; k_moe_grouped_bf16_gu_swiglu_tdm desc_va

    mov edi,ebx
    mov esi,KID_MOE_GROUPED_BF16_DN_BF16_TDM
    call m_get_kern
    test rax,rax
    jz .b8_bf16_next_g
    mov [rsp+24],rax            ; k_moe_grouped_bf16_dn_bf16_tdm desc_va

    ; Verify expert weights non-null
    mov r8,[rsp+0]
    cmp qword [r8 + MuseLayer.exp_gate_w],0
    je .b8_bf16_next_g
    cmp qword [r8 + MuseLayer.exp_up_w],0
    je .b8_bf16_next_g
    cmp qword [r8 + MuseLayer.exp_dn_w],0
    je .b8_bf16_next_g

    ; Fused BF16 gate+up+SwiGLU -> b8_exp_fp4 (BF16 [num_slots, B, 4096], 64B kernarg, lds=73728)
    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.b8_exp_fp4]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.exp_gate_w]
    mov [rax + 0x10],rdx
    mov rdx,[r8 + MuseLayer.exp_up_w]
    mov [rax + 0x18],rdx
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x20],rdx
    mov ecx,[g_draft_len]
    mov [rax + 0x28],ecx
    mov dword [rax + 0x2C],MS_MOE_INTER
    mov dword [rax + 0x30],MS_MOE_HIDDEN
    mov dword [rax + 0x34],0    ; A_exp_stride = 0 (shared input)
    mov dword [rax + 0x38],(MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    mov dword [rax + 0x3C],0x1000 ; w_table_off = 0x1000 (skip dead token rows!)

    mov edi,ebx
    mov rsi,[rsp+32]
    mov rdx,rax
    mov ecx,[rsp+68]
    imul ecx,ecx,((MS_MOE_INTER / 128) * 128)
    mov r8d,128
    mov r9d,73728
    call kfd_mgpu_enqueue

    ; Fused BF16 down_proj -> BF16 b8_exp_dn[num_slots, B, 4096] (bit 31 = BF16 out, w_table_off=0x1000)
    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8,[rsp+0]
    mov rdx,[rbp + MuseGpuWs.b8_exp_dn]
    mov [rax + 0x00],rdx
    mov rdx,[rbp + MuseGpuWs.b8_exp_fp4]
    mov [rax + 0x08],rdx
    mov rdx,[r8 + MuseLayer.exp_dn_w]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.b8_active_ids]
    mov [rax + 0x18],rdx
    mov ecx,[g_draft_len]
    mov [rax + 0x20],ecx
    mov dword [rax + 0x24],MS_MOE_HIDDEN
    mov dword [rax + 0x28],MS_MOE_INTER
    imul ecx,ecx,(MS_MOE_INTER * 2)
    mov [rax + 0x2C],ecx
    mov dword [rax + 0x30],(MS_MOE_HIDDEN * MS_MOE_INTER * 2)
    mov dword [rax + 0x34],0x80001000 ; bit 31 = BF16 out + w_table_off=0x1000
    mov qword [rax + 0x38],0

    mov edi,ebx
    mov rsi,[rsp+24]
    mov rdx,rax
    mov ecx,[rsp+68]
    imul ecx,ecx,((MS_MOE_HIDDEN / 128) * 128)
    mov r8d,128
    mov r9d,55296
    call kfd_mgpu_enqueue

    ; Step 7 fused into .b8_exp_ar (k_lamport_moe_finalize_8gpu_b128)!

.b8_bf16_next_g:
    inc ebx
    jmp .b8_bf16_g

.b8_exp_ar:
    ; --- 1f. Fused 3-in-1 Zero-Barrier Lamport MoE Finalize (post_expert_norm + scatter + B128 AR + f32_to_bf16) ---
    ; ALL 62 layers (L0, L1..60, L61) now output BF16 b8_exp_dn (bit 31 = 0x80000000)!
    mov esi,[rsp+68]            ; num_slots (16 for B=8, 24 for B=16)
    or esi,0x80000000           ; BF16 b8_exp_dn input (2x less HBM4 read traffic!)
.b8_exp_ar_go:
    mov edi,r14d
    call m_dispatch_lamport_moe_finalize_all

    ; Both post-FFN tails consume the split-K partials, including with --dense-mega.
    xor ebx,ebx
.b8_post_exp_g:
    cmp ebx,[g_n_gpus]
    jge .b8_post_exp_ag

    mov edi,ebx
    call m_get_ws
    mov rbp,rax
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov [rsp+0],rax

    ; ws.x_bf16 already populated by fused k_lamport_moe_finalize_8gpu_b128!

    ; TP8 column-sharded post_expert_proj -> ws.sk_partials
    mov r8,[rsp+0]
    mov rcx,[r8 + MuseLayer.post_expert_proj]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov r8d,MS_POST_EXP_PER_GPU
    mov r9d,MS_MOE_HIDDEN
    mov r10d,[g_draft_len]
    mov r11d,(16 << 8)
    cmp dword [g_use_coll_32wg],0
    je .b8_pexp_go
    cmp dword [g_draft_len],MUSE_B8
    jne .b8_pexp_go
    cmp dword [g_use_pipe],0
    jne .b8_pexp_go
    cmp dword [g_use_dense_mega],0
    jne .b8_pexp_go
    ; Edge 3: signal g_pipe_flags + 0x2000 + il * 64 + 48 for bar=0 #14 postffn_32wg_u4_dev!
    mov eax,r14d
    shl eax,6
    add eax,(0x2000 + 48)
    shl eax,16
    or r11d,eax
.b8_pexp_go:
    call m_dispatch_bf16_gemm_sk_m_gpu

.b8_post_exp_ng:
    inc ebx
    jmp .b8_post_exp_g

.b8_post_exp_ag:
    ; Super-Fused 5-in-1 Post-Expert Tail (reduce_splitk + Lamport AG + post_ffn_norm + res_gate_ffn + next inorm BF16)
    mov edi,r14d
    call m_dispatch_lamport_ag_postffn_tail_all

.b8_tap_chk:
    ; --- 1g. Capture target hidden states at tap layers [1, 16, 30, 44, 59] into df_get_taps_ctx(g) ---
    mov dword [rsp+16],0        ; default: next layer did not have preceding tap_copy
    ; When --coll-32wg is active, tap copy is ALREADY fused into #14 k_lamport_ag_postffn_tail_32wg_u4_dev_b8!
    cmp dword [g_use_coll_32wg],0
    jne .b8_next_layer
    mov edi,r14d
    call m_layer_to_tap_idx
    test eax,eax
    js .b8_next_layer
    mov [rsp+24],eax            ; save tap_idx (0..4)

    xor ebx,ebx                 ; g = 0..n_gpus-1
.b8_tap_g:
    cmp ebx,[g_n_gpus]
    jge .b8_next_layer
    mov edi,ebx
    call df_get_taps_ctx
    test rax,rax
    jz .b8_tap_ng
    mov r15,rax                 ; taps_ctx[g] base (layout [8, 5, 8192] F32)
    mov dword [rsp+16],1        ; tap_copy[b=0] barriers postffn_tail -> next layer qkvg_proj uses nobar=1!
    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    ; DFlash2 taps_ctx holds [8, 5, 8192] F32 (0x140000 B): cap tap copy at min(B, MUSE_B8) to prevent overflow!
    xor r12d,r12d               ; b = 0..min(B, 8)-1
.b8_tap_b:
    cmp r12d,MUSE_B8
    jge .b8_tap_ng
    cmp r12d,[g_draft_len]
    jge .b8_tap_ng
    ; dst = taps_ctx + (b * 5 + tap_idx) * 32768
    imul eax,r12d,5
    add eax,[rsp+24]
    shl rax,15                  ; * 8192 * 4
    lea rsi,[r15 + rax]
    ; src = x_hidden + b * 32768
    mov rax,r12
    shl rax,15
    mov rdx,[rbp + MuseGpuWs.x_hidden]
    add rdx,rax
    mov edi,ebx
    mov ecx,MS_HIDDEN
    mov r8d,1                   ; split_k = 1 (GPU memcpy)
    xor r9d,r9d
    test r12d,r12d
    jz .b8_tap_disp
    mov r9d,1                   ; nobar for b > 0
.b8_tap_disp:
    call m_dispatch_reduce_splitk_gpu
    inc r12d
    jmp .b8_tap_b

.b8_tap_ng:
    inc ebx
    jmp .b8_tap_g

.b8_next_layer:
    inc r14d
    jmp .b8_layer_lp

.b8_final_stage:
    PROF_PHASE PROF_PH_VERIFY_LM
    ; --- 2. Final RMSNorm (B=8) + f32_to_bf16 + TP8/TP4 LM Head (M=8, sk=4) + Softcap Argmax (B=8) ---
    xor ebx,ebx
.b8_lm_g:
    cmp ebx,[g_n_gpus]
    jge .b8_rec_finish

    lea rdx,[g_lm_head]
    mov r12,[rdx + rbx*8]
    test r12,r12
    jz .b8_lm_ng

    mov edi,ebx
    call m_get_ws
    mov rbp,rax

    ; Fused final_norm + BF16 (B=8/16, STANDARD): x_hidden -> x_bf16
    ; When --coll-32wg is active, L61 final_norm is ALREADY fused into L61's #14 postffn_tail!
    cmp dword [g_use_coll_32wg],0
    jne .b8_lm_gemm
    lea r9,[g_final_norm]
    mov r8,[r9 + rbx*8]
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.x_bf16]
    xor edx,edx                 ; y_f32 = 0 (skip F32 stores)
    mov rcx,[rbp + MuseGpuWs.x_hidden]
    mov r9d,MS_HIDDEN
    mov r10d,MS_RMS_EPS_F32
    mov r11d,[g_draft_len]
    shl r11d,8
    or r11d,MS_NORM_STANDARD
    call m_dispatch_rmsnorm_bf16_gpu
.b8_lm_gemm:
    ; Screened FP8 LM Head + Exact BF16 Top-16 Rescore (when FP8 lm_head cache ready!)
    mov edi,ebx
    call df_get_lm_fp8
    test rax,rax
    jz .b8_lm_bf16_fb
    mov r13,rax                 ; r13 = lm_head_fp8[g]
    mov edi,ebx
    call df_get_lm_sc
    test rax,rax
    jz .b8_lm_bf16_fb
    mov [rsp+24],rax            ; [rsp+24] = lm_head_sc[g]
    mov edi,ebx
    call df_get_fp8_quant_kern
    test rax,rax
    jz .b8_lm_bf16_fb
    mov [rsp+32],rax            ; [rsp+32] = quant_act_fp8 kern
    mov edi,ebx
    call df_get_fp8_gemm_kern
    test rax,rax
    jz .b8_lm_bf16_fb
    mov [rsp+40],rax            ; [rsp+40] = fp8_wmma_n128 kern
    mov edi,ebx
    mov esi,KID_LMHEAD_SCREEN_RESCORE_ARGMAX
    call m_get_kern
    test rax,rax
    jz .b8_lm_bf16_fb
    mov r15,rax                 ; r15 = screen_rescore_argmax kern

    ; 1. Dynamic per-row FP8 quant of x_bf16[B, 8192] -> x_norm (FP8) + x_norm+0x20000 (scale_A)
    mov edi,ebx
    mov esi,32
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.x_norm]
    mov [rax + 0x00],rdx        ; out_fp8
    add rdx,0x20000
    mov [rax + 0x08],rdx        ; out_scale_A
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x10],rdx        ; in_bf16
    mov ecx,[g_draft_len]
    mov [rax + 0x18],ecx        ; M
    mov dword [rax + 0x1C],MS_HIDDEN
    mov edi,ebx
    mov rsi,[rsp+32]
    mov rdx,rax
    shl ecx,8                   ; M * 256
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue

    ; 2. FP8 WMMA N128 TDM (sk=2): [B, 8192] x [vocab_pg, 8192]^T -> sk_partials
    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x00],rdx        ; C_out
    mov rdx,[rbp + MuseGpuWs.x_norm]
    mov [rax + 0x08],rdx        ; A_fp8
    mov [rax + 0x10],r13        ; B_fp8
    mov ecx,[g_draft_len]
    mov [rax + 0x18],ecx        ; M
    mov edx,[g_vocab_per_gpu]
    mov [rax + 0x1C],edx        ; N
    mov dword [rax + 0x20],MS_HIDDEN
    mov dword [rax + 0x24],2    ; split_k = 2
    mov qword [rax + 0x28],0    ; done_flag_ptr = 0
    mov rdx,[rsp+24]
    mov [rax + 0x30],rdx        ; scale_B
    mov rdx,[rbp + MuseGpuWs.x_norm]
    add rdx,0x20000
    mov [rax + 0x38],rdx        ; scale_A
    ; grid_x = ceil(M/16) * ceil(N/128) * 2 * 128
    mov ecx,[g_draft_len]
    add ecx,15
    shr ecx,4
    mov edx,[g_vocab_per_gpu]
    add edx,127
    shr edx,7
    imul ecx,edx
    shl ecx,8                   ; * 2 * 128
    mov edi,ebx
    mov rsi,[rsp+40]
    mov rdx,rax
    mov r8d,128
    mov r9d,55296
    call kfd_mgpu_enqueue

    ; 3. Top-16 Screen + Exact BF16 Dot Rescore + Softcap Argmax (8 WGs x 256t, lds=256)
    mov edi,ebx
    mov esi,64
    call m_alloc_ka
    mov r8d,[g_draft_len]
    imul r8d,ebx
    shl r8,2
    mov rdx,[g_argmax_vals]
    add rdx,r8
    mov [rax + 0x00],rdx
    mov rdx,[g_argmax_ids]
    add rdx,r8
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x10],rdx
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov [rax + 0x18],rdx
    mov [rax + 0x20],r12        ; exact BF16 lm_head[g]!
    mov ecx,[g_vocab_per_gpu]
    mov [rax + 0x28],ecx
    mov edx,ebx
    imul edx,ecx
    mov [rax + 0x2C],edx
    mov ecx,[g_draft_len]
    mov [rax + 0x30],ecx
    mov dword [rax + 0x34],2    ; split_k = 2
    mov qword [rax + 0x38],0
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    shl ecx,8
    mov r8d,256
    mov r9d,256
    call kfd_mgpu_enqueue
    jmp .b8_lm_ng

.b8_lm_bf16_fb:
    ; LM head Split-K Stage 1 (M=B, sk=2) -> sk_partials
    mov edi,ebx
    mov rsi,[rbp + MuseGpuWs.sk_partials]
    mov rdx,[rbp + MuseGpuWs.x_bf16]
    mov rcx,r12
    mov r8d,[g_vocab_per_gpu]
    mov r9d,MS_HIDDEN
    mov r10d,[g_draft_len]
    mov r11d,((2 << 8) | 2)     ; sk=2 + N128 TDM , bar
    call m_dispatch_bf16_gemm_sk_m_gpu

    ; Fused LM head Split-K Reduce (sk=2) + Softcap + Argmax
    mov edi,ebx
    mov esi,KID_LMHEAD_REDUCE_SOFTCAP_ARGMAX
    call m_get_kern
    test rax,rax
    jz .b8_lm_ng
    mov r15,rax

    mov edi,ebx
    mov esi,48
    call m_alloc_ka
    mov r8d,[g_draft_len]
    imul r8d,ebx                ; g * B
    shl r8,2                    ; g * B * 4 bytes
    mov rdx,[g_argmax_vals]
    add rdx,r8
    mov [rax + 0x00],rdx
    mov rdx,[g_argmax_ids]
    add rdx,r8
    mov [rax + 0x08],rdx
    mov rdx,[rbp + MuseGpuWs.sk_partials]
    mov [rax + 0x10],rdx
    mov ecx,[g_vocab_per_gpu]
    mov [rax + 0x18],ecx
    mov edx,ebx
    imul edx,ecx
    mov [rax + 0x1C],edx
    mov ecx,[g_draft_len]
    mov [rax + 0x20],ecx
    mov dword [rax + 0x24],2    ; split_k = 2
    mov qword [rax + 0x28],0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    shl ecx,8                   ; B * 256 (8 WGs @ B=8, 16 WGs @ B=16)
    mov r8d,256
    mov r9d,64
    call kfd_mgpu_enqueue

.b8_lm_ng:
    inc ebx
    jmp .b8_lm_g

.b8_rec_finish:
    ; Live-ring mode (--ib-replay OFF): skip IB finalization and sync directly
    cmp dword [g_b8_ib_recording],0
    je .b8_lm_sync
    ; Finalize IB recording for this slot, restore ws.kernargs, and execute via INDIRECT_BUFFER!
    mov dword [g_b8_ib_recording],0
    mov r12d,[rsp+64]           ; slot (0..2)
    xor ebx,ebx
.b8_rec_end_lp:
    cmp ebx,[g_n_gpus]
    jge .b8_rec_mark_ready
    mov edi,ebx
    call kfd_mgpu_ib_end        ; eax = recorded ib_dw_count
    mov r14d,eax
    mov ecx,r12d
    shl ecx,3
    add ecx,ebx
    lea r8,[g_b8_ib_dw]
    mov [r8 + rcx*4],r14d
    ; Restore original MuseGpuWs.kernargs so B=1 muse_forward_token never touches IB slabs
    mov edi,ebx
    call m_get_ws
    lea r8,[g_b8_ib_saved_ka]
    mov rdx,[r8 + rbx*8]
    mov [rax + MuseGpuWs.kernargs],rdx
    mov qword [rax + MuseGpuWs.ka_cursor],0
    ; Enqueue newly recorded IB onto GPU ebx's live ring
    mov ecx,r12d
    shl ecx,3
    add ecx,ebx
    lea r8,[g_b8_ib_va]
    mov rsi,[r8 + rcx*8]
    mov edi,ebx
    mov edx,r14d
    call kfd_mgpu_enqueue_ib
    inc ebx
    jmp .b8_rec_end_lp

.b8_rec_mark_ready:
    lea r8,[g_b8_ib_ready]
    mov dword [r8 + r12*4],1

.b8_lm_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .b8_err_105

    ; --- 3. Host-side B-slot cross-GPU global argmax -> out_preds[0..B-1] ---
    mov r12,[rsp+8]
    test r12,r12
    jz .b8_ok

    mov r8,[g_argmax_vals]
    mov r9,[g_argmax_ids]
    xor ecx,ecx                 ; b = 0..B-1
.b8_ag_b:
    cmp ecx,[g_draft_len]
    jge .b8_ok
    vmovss xmm0,dword [r8 + rcx*4]
    mov eax,[r9 + rcx*4]
    mov edx,1                   ; g = 1..n_gpus-1
.b8_ag_g:
    cmp edx,[g_n_gpus]
    jge .b8_ag_st
    mov esi,edx
    imul esi,[g_draft_len]  ; g * B
    add esi,ecx                 ; g * B + b
    vmovss xmm1,dword [r8 + rsi*4]
    vucomiss xmm1,xmm0
    jbe .b8_ag_ng
    vmovaps xmm0,xmm1
    mov eax,[r9 + rsi*4]
.b8_ag_ng:
    inc edx
    jmp .b8_ag_g
.b8_ag_st:
    mov [r12 + rcx*4],eax
    inc ecx
    jmp .b8_ag_b

.b8_ok:
    xor eax,eax
    jmp .b8_ret
.b8_err_101:
    mov eax,-101
    jmp .b8_ret
.b8_err_102:
    mov eax,-102
    jmp .b8_ret
.b8_err_103:
    mov eax,-103
    jmp .b8_ret
.b8_err_104:
    mov eax,-104
    jmp .b8_ret
.b8_err_105:
    mov eax,-105
    jmp .b8_ret
.b8_err:
    mov eax,-1
.b8_ret:
    add rsp,72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
%ifdef CB_H1
section .rodata
extern sched_h1, sched_mixed_cap, sched_align64
extern sched_pd_interval, sched_pd_burst
align64_key: db 'PLASM_ALIGN64='
align64_len equ $ - align64_key
h1_key: db 'PLASM_H1='
h1_len equ $ - h1_key
mixed_key: db 'PLASM_MIXED_CAP='
mixed_len equ $ - mixed_key
pdint_key: db 'PLASM_PD_INTERVAL='
pdint_len equ $ - pdint_key
pdburst_key: db 'PLASM_PD_BURST='
pdburst_len equ $ - pdburst_key
%endif
%ifdef CB_H1
section .text
; All three knobs are independent. Reject duplicate keys and malformed values.
h1_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [h1_key]
    mov ecx, h1_len
    repe cmpsb
    jne .cap
    bts r9d, 0
    jc .bad
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 1
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [sched_h1], eax
    jmp .next
.cap:
    mov rdi, [r8-8]
    lea rsi, [align64_key]
    mov ecx, align64_len
    repe cmpsb
    jne .mixed
    bts r9d, 2
    jc .bad
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 1
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [sched_align64], eax
    jmp .next
.mixed:
    mov rdi, [r8-8]
    lea rsi, [mixed_key]
    mov ecx, mixed_len
    repe cmpsb
    jne .pdint
    bts r9d, 1
    jc .bad
    xor eax, eax
.digit:
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .bad
    imul eax, 10
    add eax, edx
    jz .bad
    cmp eax, 4096
    ja .bad
    inc rdi
    cmp byte [rdi], 0
    jne .digit
    cmp eax, 256
    je .set
    cmp eax, 512
    je .set
    cmp eax, 1024
    je .set
    cmp eax, 2048
    je .set
    cmp eax, 4096
    jne .bad
.set:
    mov [sched_mixed_cap], eax
    jmp .next
.pdint:
    ; v22: PLASM_PD_INTERVAL=N (0..100000): while requests decode, N decode-only steps follow each prefill burst
    mov rdi, [r8-8]
    lea rsi, [pdint_key]
    mov ecx, pdint_len
    repe cmpsb
    jne .pdburst
    bts r9d, 4
    jc .bad
    call .pd_u32
    cmp eax, 100000
    ja .bad
    mov [sched_pd_interval], eax
    jmp .next
.pdburst:
    ; v22: PLASM_PD_BURST=K (1..64): steps that may carry prefill before the next decode-only interval
    mov rdi, [r8-8]
    lea rsi, [pdburst_key]
    mov ecx, pdburst_len
    repe cmpsb
    jne .next
    bts r9d, 5
    jc .bad
    call .pd_u32
    test eax, eax
    jz .bad
    cmp eax, 64
    ja .bad
    mov [sched_pd_burst], eax
    jmp .next
; .pd_u32: rdi -> decimal string; eax = value; exits via .bad on empty, non-digit, leading zero, or > 7 digits
.pd_u32:
    xor eax, eax
    xor ecx, ecx
    movzx edx, byte [rdi]
    test edx, edx
    jz .pd_bad
    cmp edx, '0'
    jne .pd_lp
    cmp byte [rdi+1], 0
    jne .pd_bad
.pd_lp:
    movzx edx, byte [rdi]
    test edx, edx
    jz .pd_done
    sub edx, '0'
    cmp edx, 9
    ja .pd_bad
    imul eax, eax, 10
    add eax, edx
    inc ecx
    cmp ecx, 7
    ja .pd_bad
    inc rdi
    jmp .pd_lp
.pd_done:
    ret
.pd_bad:
    add rsp, 8                  ; drop the return address, then fail
    jmp .bad
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif
%ifdef CB_S7
section .rodata
s7_key: db 'PLASM_S7='
s7_len equ $-s7_key
section .data
global cb_s7_mode
cb_s7_mode: dd 0
section .text
s7_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [s7_key]
    mov ecx, s7_len
    repe cmpsb
    jne .next
    test r9d, r9d
    jnz .bad
    inc r9d
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 2
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [cb_s7_mode], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif

section .rodata
rx_key: db 'PLASM_FAST_RADIX='
rx_len equ $-rx_key
section .text
rx_env:
    mov dword [sched_fast_radix], 1 ; v9 default ON (0=off, 1=on)
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [rx_key]
    mov ecx, rx_len
    repe cmpsb
    jne .next
    test r9d, r9d
    jnz .bad
    inc r9d
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 1
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [sched_fast_radix], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret

section .rodata
swa_rcf_key: db 'PLASM_SWA_RADIX_COMMIT_FIRST='
swa_rcf_len equ $-swa_rcf_key
swa_tk_key:  db 'PLASM_SWA_TRIM_KEEP='
swa_tk_len   equ $-swa_tk_key
section .text
swa_radix_commit_first_env:
    mov dword [sched_swa_radix_commit_first], 0 ; opt-in default OFF (0=legacy, 1=commit-before-evict)
    mov dword [sched_swa_trim_keep], 192        ; default 192 pages (128 window + 64 margin; 0=off, 128..65536)
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [swa_rcf_key]
    mov ecx, swa_rcf_len
    repe cmpsb
    jne .chk_tk
    bts r9d, 0
    jc .bad
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 1
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [sched_swa_radix_commit_first], eax
    jmp .next
.chk_tk:
    mov rdi, [r8-8]
    lea rsi, [swa_tk_key]
    mov ecx, swa_tk_len
    repe cmpsb
    jne .next
    bts r9d, 1
    jc .bad
    ; Parse strict decimal u32: 0 (disabled) or 128..65536
    xor eax, eax
    xor ecx, ecx
    movzx edx, byte [rdi]
    test edx, edx
    jz .bad
    cmp edx, '0'
    jne .tk_lp
    cmp byte [rdi+1], 0
    jne .bad
    mov dword [sched_swa_trim_keep], 0
    jmp .next
.tk_lp:
    movzx edx, byte [rdi]
    test edx, edx
    jz .tk_done
    sub edx, '0'
    cmp edx, 9
    ja .bad
    inc ecx
    cmp ecx, 7
    ja .bad
    imul eax, eax, 10
    add eax, edx
    inc rdi
    jmp .tk_lp
.tk_done:
    cmp eax, 128
    jb .bad
    cmp eax, 65536
    ja .bad
    mov [sched_swa_trim_keep], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret


%ifdef CB_S3
section .data
align 4
global cb_s3_mode
cb_s3_mode: dd 0
s3_key: db 'PLASM_S3='
s3_len equ $-s3_key
section .text
s3_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [s3_key]
    mov ecx, s3_len
    repe cmpsb
    jne .next
    test r9d, r9d
    jnz .bad
    inc r9d
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 2
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [cb_s3_mode], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif


%ifdef CB_S4
section .rodata
s4_key: db 'PLASM_S4='
s4_len equ $-s4_key
section .data
global cb_s4_mode
cb_s4_mode: dd 0
section .text
s4_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [s4_key]
    mov ecx, s4_len
    repe cmpsb
    jne .next
    test r9d, r9d
    jnz .bad
    inc r9d
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 2
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [cb_s4_mode], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif


%ifdef CB_D3
section .rodata
d3_key: db 'PLASM_D3='
d3_len equ $-d3_key
section .data
global cb_d3_mode
cb_d3_mode: dd 0
section .text
d3_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [d3_key]
    mov ecx, d3_len
    repe cmpsb
    jne .next
    test r9d, r9d
    jnz .bad
    inc r9d
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 9
    ja .bad
    cmp byte [rdi+1], 0
    je .save
    cmp eax, 1
    jne .bad
    movzx eax, byte [rdi+1]
    sub eax, '0'
    cmp eax, 5
    ja .bad
    cmp byte [rdi+2], 0
    jne .bad
    add eax, 10
.save:
    mov [cb_d3_mode], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif

%ifdef MS_SPX_TP4
; ============================================================================
; split_knobs_env - Parse PLASM_DF_SPLITS and PLASM_SWA_SPLITS from envp
; ============================================================================
section .rodata
df_sp_key:  db 'PLASM_DF_SPLITS='
df_sp_len   equ $-df_sp_key
swa_sp_key: db 'PLASM_SWA_SPLITS='
swa_sp_len  equ $-swa_sp_key
section .data
align 4
global cb_df_splits, cb_swa_splits
cb_df_splits:  dd 0
cb_swa_splits: dd 0
section .text
global split_knobs_env
split_knobs_env:
    mov dword [cb_df_splits], 0
    mov dword [cb_swa_splits], 0
    mov r8, rdi
    xor r9d, r9d                ; bit0=df_splits, bit1=swa_splits
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [df_sp_key]
    mov ecx, df_sp_len
    repe cmpsb
    jne .chk_swa
    bts r9d, 0
    jc .bad
    call .parse_u32
    test eax, eax
    jz .set_df
    cmp eax, 8
    je .set_df
    cmp eax, 16
    je .set_df
    cmp eax, 32
    jne .bad
.set_df:
    mov [cb_df_splits], eax
    jmp .next
.chk_swa:
    mov rdi, [r8-8]
    lea rsi, [swa_sp_key]
    mov ecx, swa_sp_len
    repe cmpsb
    jne .next
    bts r9d, 1
    jc .bad
    call .parse_u32
    test eax, eax
    jz .set_swa
    cmp eax, 16
    je .set_swa
    cmp eax, 22
    je .set_swa
    cmp eax, 32
    je .set_swa
    cmp eax, 33
    jne .bad
.set_swa:
    mov [cb_swa_splits], eax
    jmp .next
.parse_u32:
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .bad
    test edx, edx
    jnz .p_nonzero
    cmp byte [rdi+1], 0
    jne .bad
    xor eax, eax
    ret
.p_nonzero:
    xor eax, eax
.p_loop:
    imul eax, 10
    add eax, edx
    cmp eax, 4096
    ja .bad
    inc rdi
    movzx edx, byte [rdi]
    test edx, edx
    jz .p_ret
    sub edx, '0'
    cmp edx, 9
    ja .bad
    jmp .p_loop
.p_ret:
    ret
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif

%ifdef CB_DECODE_KNOBS
section .rodata
dn_ex4_key: db 'PLASM_DN_EX4='
dn_ex4_len  equ $-dn_ex4_key
section .data
global cb_dn_wgs
cb_dn_wgs:     dd 0
section .text
decode_knobs_env:
    mov r8, rdi
    xor r9d, r9d                ; bit0=dn_ex4
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [dn_ex4_key]
    mov ecx, dn_ex4_len
    repe cmpsb
    jne .next
    bts r9d, 0
    jc .bad
    call .parse_u32
    test eax, eax
    jz .set_dn
    cmp eax, 1
    jne .dn_lit
    mov eax, 2560
    jmp .set_dn
.dn_lit:
    cmp eax, 1280
    je .set_dn
    cmp eax, 1536
    je .set_dn
    cmp eax, 2560
    jne .bad
.set_dn:
    mov [cb_dn_wgs], eax
    jmp .next
.parse_u32:
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .bad
    test edx, edx
    jnz .p_nonzero
    cmp byte [rdi+1], 0
    jne .bad
    xor eax, eax
    ret
.p_nonzero:
    xor eax, eax
.p_loop:
    imul eax, 10
    add eax, edx
    cmp eax, 4096
    ja .bad
    inc rdi
    movzx edx, byte [rdi]
    test edx, edx
    jz .p_ret
    sub edx, '0'
    cmp edx, 9
    ja .bad
    jmp .p_loop
.p_ret:
    ret
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret
%endif


; ============================================================================
; maxrun_env - Parse PLASM_MAX_RUN=0..64 from envp (exit 64 on malformed/dup)
; ============================================================================
extern sched_max_run
section .rodata
maxrun_key: db 'PLASM_MAX_RUN='
maxrun_len  equ $ - maxrun_key
section .text
global maxrun_env
maxrun_env:
    mov dword [sched_max_run], 0
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [maxrun_key]
    mov ecx, maxrun_len
    repe cmpsb
    jne .next
    bts r9d, 0
    jc .bad
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .bad
    test edx, edx
    jnz .mr_nonzero
    cmp byte [rdi+1], 0
    jne .bad
    mov dword [sched_max_run], 0
    jmp .next
.mr_nonzero:
    xor eax, eax
.mr_digit:
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .bad
    imul eax, 10
    add eax, edx
    cmp eax, 64
    ja .bad
    inc rdi
    cmp byte [rdi], 0
    jne .mr_digit
    mov [sched_max_run], eax
    jmp .next
.bad:
    mov edi, 64
    mov eax, SYS_exit
    syscall
.ok:
    ret

; ============================================================================
; _start - Static ELF64 Entry Point
; ============================================================================
%ifdef CB_META_VRAM
extern cb_meta_env
%endif

_start:
    mov rbx,[rsp]               ; argc
    lea r12,[rsp + 8]           ; argv
    lea rdi,[rsp + rbx*8 + 16]
    call sv_synth_env
    lea rdi,[rsp + rbx*8 + 16]
    call sv_step_trace_env
    mov rdi,rax
    call cb_set_trace_buf
    lea rdi,[rsp + rbx*8 + 16]
    call rx_env
    lea rdi,[rsp + rbx*8 + 16]
    call swa_radix_commit_first_env
%ifdef CB_S7
    lea rdi, [rsp + rbx*8 + 16]
    call s7_env
%endif
%ifdef CB_S3
    lea rdi, [rsp + rbx*8 + 16]
    call s3_env
%endif
%ifdef CB_S4
    lea rdi, [rsp + rbx*8 + 16]
    call s4_env
%endif
%ifdef CB_D3
    lea rdi, [rsp + rbx*8 + 16]
    call d3_env
%endif
%ifdef CB_H1
    lea rdi, [rsp + rbx*8 + 16]
    call h1_env
%endif
    lea rdi, [rsp + rbx*8 + 16]
    call maxrun_env
%ifdef MS_SPX_TP4
    lea rdi, [rsp + rbx*8 + 16]
    call split_knobs_env
%endif
%ifdef CB_META_VRAM
    lea rdi,[rsp + rbx*8 + 16]  ; envp
    call cb_meta_env
%endif
%ifdef CB_DECODE_KNOBS
    lea rdi, [rsp + rbx*8 + 16]
    call decode_knobs_env
%endif

    lea rdi,[m_banner]
    call muse_print_str

    cmp rbx,2
    jae .args_ok
    lea rdi,[m_usage]
    call muse_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.args_ok:
    mov qword [g_model_dir],0
    mov dword [g_n_shards],MUSE_DEFAULT_SHARDS
    mov dword [g_n_gpus],MUSE_DEFAULT_GPUS
    mov dword [g_max_tokens],MUSE_DEFAULT_TOKENS
    mov dword [g_st_dry_run],0
    mov dword [g_dump_l01],0
    mov dword [g_use_ib_replay],0
    mov dword [g_use_csbar],0
    mov dword [g_oproj_sk],2    ; N64 TDM3 optimal: sk=2 (proven faster live E2E!)
    mov dword [g_use_gqa_1pass],0
    mov dword [g_use_gu_highbw],2 ; Default: static HighBW GU
    mov dword [g_use_pipe],0
    mov dword [g_use_moe_mega],0
    mov dword [g_use_dense_mega],0
    mov qword [g_ep_remap_path],0
    mov qword [g_ep_remap_gpu],0
    mov dword [g_draft_len],MUSE_B8
    mov qword [g_dflash2_dir],0
    mov qword [g_prompt_ids_path],0
    mov dword [g_prompt_len],0
    mov dword [g_serve_port],0
    lea rax,[s_default_kdir]
    mov [g_kern_dir],rax
    lea rax,[s_default_dfkdir]
    mov [g_df_kern_dir],rax

    ; Parse argv[1..argc-1]: flags (--load-only, --dry-run) + positional args
    mov r13,1                   ; arg index i = 1..argc-1
    xor r14d,r14d               ; positional arg index
.arg_lp:
    cmp r13,rbx
    jae .args_done
    mov r15,[r12 + r13*8]       ; argv[i]

    mov rdi,r15
    lea rsi,[s_flag_load_only]
    call m_streq
    test eax,eax
    jz .chk_dry_flag
    mov dword [g_max_tokens],0
    jmp .arg_next

.chk_dry_flag:
    mov rdi,r15
    lea rsi,[s_flag_dry_run]
    call m_streq
    test eax,eax
    jz .chk_dump_flag
    mov dword [g_max_tokens],0
    mov dword [g_st_dry_run],1
    jmp .arg_next

.chk_dump_flag:
    mov rdi,r15
    lea rsi,[s_flag_dump_l01]
    call m_streq
    test eax,eax
    jz .chk_dflash2_flag
    mov dword [g_dump_l01],1
    jmp .arg_next

.chk_dflash2_flag:
    mov rdi,r15
    lea rsi,[s_flag_dflash2]
    call m_streq
    test eax,eax
    jz .chk_prompt_ids_flag
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rax,[r12 + r13*8]
    mov [g_dflash2_dir],rax
    jmp .arg_next

.chk_prompt_ids_flag:
    mov rdi,r15
    lea rsi,[s_flag_prompt_ids]
    call m_streq
    test eax,eax
    jz .chk_ib_replay_flag
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rax,[r12 + r13*8]
    mov [g_prompt_ids_path],rax
    jmp .arg_next

.chk_ib_replay_flag:
    mov rdi,r15
    lea rsi,[s_flag_ib_replay]
    call m_streq
    test eax,eax
    jz .chk_early_kick_flag
    mov dword [g_use_ib_replay],1
    jmp .arg_next

.chk_early_kick_flag:
    mov rdi,r15
    lea rsi,[s_flag_early_kick]
    call m_streq
    test eax,eax
    jz .chk_tdm3_flag
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rdi,[r12 + r13*8]
    call m_parse_u32
    mov [g_early_kick_head],eax
    jmp .arg_next

.chk_tdm3_flag:
    mov rdi,r15
    lea rsi,[s_flag_tdm3]
    call m_streq
    test eax,eax
    jz .chk_fp8_kv_flag
    mov dword [g_use_tdm3],1
    jmp .arg_next

.chk_fp8_kv_flag:
    mov rdi,r15
    lea rsi,[s_flag_fp8_kv]
    call m_streq
    test eax,eax
    jz .chk_csbar_flag
    mov dword [g_use_fp8_kv],1
    jmp .arg_next

.chk_csbar_flag:
    mov rdi,r15
    lea rsi,[s_flag_csbar]
    call m_streq
    test eax,eax
    jz .chk_oproj_sk_flag
    mov dword [g_use_csbar],1
    jmp .arg_next

.chk_oproj_sk_flag:
    mov rdi,r15
    lea rsi,[s_flag_oproj_sk]
    call m_streq
    test eax,eax
    jz .chk_gqa_1pass_flag
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rdi,[r12 + r13*8]
    call m_parse_u32
    cmp eax,1
    je .set_oproj_sk
    cmp eax,4
    je .set_oproj_sk
    mov eax,2
.set_oproj_sk:
    mov [g_oproj_sk],eax
    jmp .arg_next

.chk_gqa_1pass_flag:
    mov rdi,r15
    lea rsi,[s_flag_gqa_1pass]
    call m_streq
    test eax,eax
    jz .chk_coll_32wg_flag
    mov dword [g_use_gqa_1pass],1
    jmp .arg_next

.chk_coll_32wg_flag:
    mov rdi,r15
    lea rsi,[s_flag_coll_32wg]
    call m_streq
    test eax,eax
    jz .chk_gu_highbw_flag
    mov dword [g_use_coll_32wg],1
    jmp .arg_next

.chk_gu_highbw_flag:
    mov rdi,r15
    lea rsi,[s_flag_gu_highbw]
    call m_streq
    test eax,eax
    jz .chk_pipe_flag
    mov dword [g_use_gu_highbw],1
    jmp .arg_next

.chk_pipe_flag:
    mov rdi,r15
    lea rsi,[s_flag_pipe]
    call m_streq
    test eax,eax
    jz .chk_moe_mega_flag
    mov dword [g_use_pipe],1
    jmp .arg_next

.chk_moe_mega_flag:
    mov rdi,r15
    lea rsi,[s_flag_moe_mega]
    call m_streq
    test eax,eax
    jz .chk_dense_mega_flag
    mov dword [g_use_moe_mega],1
    jmp .arg_next

.chk_dense_mega_flag:
    mov rdi,r15
    lea rsi,[s_flag_dense_mega]
    call m_streq
    test eax,eax
    jz .chk_ep_remap_flag
    mov dword [g_use_dense_mega],1
    jmp .arg_next

.chk_ep_remap_flag:
    mov rdi,r15
    lea rsi,[s_flag_ep_remap]
    call m_streq
    test eax,eax
    jz .chk_draft_len_flag
    inc r13
    cmp r13,rbx
    jae .missing_ep_remap_arg
    mov rax,[r12 + r13*8]
    mov [g_ep_remap_path],rax
    jmp .arg_next

.chk_draft_len_flag:
    mov rdi,r15
    lea rsi,[s_flag_draft_len]
    call m_streq
    test eax,eax
    jz .chk_serve_flag
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rdi,[r12 + r13*8]
    call m_parse_u32
    cmp eax,MUSE_B16
    je .set_draft_len
    mov eax,MUSE_B8
.set_draft_len:
    mov [g_draft_len],eax
    jmp .arg_next

.chk_serve_flag:
    mov rdi,r15
    lea rsi,[s_flag_serve]
    call m_streq
    test eax,eax
    jz .pos_arg
    inc r13
    cmp r13,rbx
    jae .args_done
    mov rdi,[r12 + r13*8]
    call m_parse_u32
    mov [g_serve_port],eax
    jmp .arg_next

.pos_arg:
    cmp r14d,0
    je .p0
    cmp r14d,1
    je .p1
    cmp r14d,2
    je .p2
    cmp r14d,3
    je .p3
    cmp r14d,4
    je .p4
    jmp .arg_next
.p0:
    mov [g_model_dir],r15
    inc r14d
    jmp .arg_next
.p1:
    mov rdi,r15
    call m_parse_u32
    mov [g_n_shards],eax
    inc r14d
    jmp .arg_next
.p2:
    mov rdi,r15
    call m_parse_u32
    mov [g_n_gpus],eax
    inc r14d
    jmp .arg_next
.p3:
    mov rdi,r15
    call m_parse_u32
    mov [g_max_tokens],eax
    inc r14d
    jmp .arg_next
.p4:
    mov [g_kern_dir],r15
    inc r14d
.arg_next:
    inc r13
    jmp .arg_lp

.args_done:
    cmp qword [g_model_dir],0
    jne .init_kfd
    lea rdi,[m_usage]
    call muse_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.missing_ep_remap_arg:
    lea rdi,[m_ep_remap_arg_err]
    jmp .ep_remap_error

.init_kfd:
    ; The loader and router encode an EP8 owner and a 5-bit local expert.
    ; Check after parsing so a positional GPU count can follow the option.
    cmp qword [g_ep_remap_path],0
    je .ep_remap_ok
    cmp dword [g_n_gpus],8
    je .ep_remap_ok
    lea rdi,[m_ep_remap_err]
.ep_remap_error:
    call muse_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.ep_remap_ok:
    ; Compute derived TP/EP shard sizes
    mov eax,MS_N_EXPERT
    xor edx,edx
    div dword [g_n_gpus]
    mov [g_exp_per_gpu],eax

    mov eax,MS_VOCAB
    xor edx,edx
    div dword [g_n_gpus]
    mov [g_vocab_per_gpu],eax

    mov eax,MS_N_HEAD
    xor edx,edx
    div dword [g_n_gpus]
    mov [g_q_per_gpu],eax
    shl eax,6                   ; * MS_HEAD_DIM (64)
    mov [g_q_dim_per_gpu],eax

    mov eax,MS_N_KV_HEAD
    xor edx,edx
    div dword [g_n_gpus]
    mov [g_kv_per_gpu],eax
    shl eax,6                   ; * MS_HEAD_DIM (64)
    mov [g_kv_dim_per_gpu],eax

    ; In --dry-run mode, skip KFD/GPU init and run pure shard parse + VRAM accounting
    cmp dword [g_st_dry_run],0
    jne .ws_ok

    ; 1. Initialize multi-GPU KFD driver (default 8 GPUs)
    mov edi,[g_n_gpus]
    call kfd_mgpu_init
    test rax,rax
    jns .kfd_ok
    push rax
    lea rdi,[m_init_err]
    call muse_print_str
    pop rdi
    call muse_print_hex64
    lea rdi,[m_nl]
    call muse_print_str
    mov edi,2
    mov eax,SYS_exit
    syscall

.kfd_ok:
    mov eax,[g_vram_contig]
    mov [cb_vram_contig_cfg],eax
    mov eax,[sched_fast_radix]
    mov [cb_fast_radix_cfg],eax
    mov eax,[sched_swa_radix_commit_first]
    mov [cb_swa_radix_commit_first_cfg],eax
    lea rdi,[m_init_ok]
    call muse_print_str
    mov edi,[g_n_gpus]
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    cmp dword [g_use_ib_replay],0
    je .no_ib_banner
    lea rdi,[m_ib_replay_on]
    call muse_print_str
.no_ib_banner:

    cmp dword [g_draft_len],MUSE_B16
    jne .no_dl16_banner
    lea rdi,[m_draft_len_b16]
    call muse_print_str
.no_dl16_banner:

    cmp dword [g_use_tdm3],0
    je .no_tdm3_banner
    lea rdi,[m_tdm3_on]
    call muse_print_str
.no_tdm3_banner:

    cmp dword [g_use_fp8_kv],0
    je .no_fp8_kv_banner
    lea rdi,[m_fp8_kv_on]
    call muse_print_str
.no_fp8_kv_banner:

    cmp dword [g_use_csbar],0
    je .no_csbar_banner
    mov edi,1
    call kfd_mgpu_set_csbar_mode
    lea rdi,[m_csbar_on]
    call muse_print_str
.no_csbar_banner:

    lea rdi,[m_oproj_sk_pfx]
    call muse_print_str
    mov edi,[g_oproj_sk]
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    cmp dword [g_use_gqa_1pass],0
    je .no_gqa_1pass_banner
    lea rdi,[m_gqa_1pass_on]
    call muse_print_str
.no_gqa_1pass_banner:

    cmp dword [g_use_coll_32wg],0
    je .no_c32_banner
    lea rdi,[m_coll_32wg_on]
    call muse_print_str
.no_c32_banner:

    cmp dword [g_use_gu_highbw],0
    je .no_gu_hb_banner
    lea rdi,[m_gu_highbw_on]
    call muse_print_str
.no_gu_hb_banner:

    cmp dword [g_use_pipe],0
    je .no_pipe_banner
    lea rdi,[m_pipe_on]
    call muse_print_str
.no_pipe_banner:

    cmp dword [g_use_moe_mega],0
    je .no_moe_mega_banner
    lea rdi,[m_moe_mega_on]
    call muse_print_str
.no_moe_mega_banner:

    cmp dword [g_use_dense_mega],0
    je .no_dense_mega_banner
    lea rdi,[m_dense_mega_on]
    call muse_print_str
.no_dense_mega_banner:

    ; 2. Load all 14 compiled gfx1250 kernel binaries
    mov rdi,[g_kern_dir]
    mov esi,[g_n_gpus]
    call muse_load_kernels
    push rax
    lea rdi,[m_kern_ok]
    call muse_print_str
    pop rdi
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    ; 3. Allocate activations, KV caches, and shared AllReduce buffers
    mov edi,[g_n_gpus]
    call muse_alloc_workspaces
    test rax,rax
    jns .ws_ok
    lea rdi,[m_ws_err]
    call muse_print_str
    call kfd_mgpu_fini
    mov edi,3
    mov eax,SYS_exit
    syscall

.ws_ok:
    ; Optional Profile-Guided EP8 Expert Remap (--ep-remap <file>, 15872B = 62x256)
    cmp qword [g_ep_remap_path],0
    je .no_ep_remap_load
    mov rdi,[g_ep_remap_path]
    xor esi,esi                 ; O_RDONLY
    xor edx,edx
    mov eax,2                   ; SYS_open
    syscall
    test rax,rax
    js .no_ep_remap_load
    mov r12,rax                 ; fd
    mov rdi,r12
    lea rsi,[g_ep_remap_buf]
    mov edx,15872
    mov eax,SYS_read
    syscall
    push rax
    mov rdi,r12
    mov eax,SYS_close
    syscall
    pop rax
    cmp rax,15872
    jne .no_ep_remap_load
    lea rdi,[g_ep_remap_buf]
    call st_set_ep_remap
    cmp dword [g_st_dry_run],0
    jne .ep_remap_banner
    mov edi,16384
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .no_ep_remap_load
    mov [g_ep_remap_gpu],rax
    mov rdi,rax
    lea rsi,[g_ep_remap_buf]
    mov ecx,(15872 / 8)
    rep movsq
    sfence
.ep_remap_banner:
    lea rdi,[m_ep_remap_on]
    call muse_print_str
.no_ep_remap_load:

    ; 4. Load multi-shard safetensors model weights into VRAM
    lea rdi,[m_load_start]
    call muse_print_str

    mov rdi,[g_model_dir]
    mov esi,[g_n_gpus]
    mov edx,[g_n_shards]
    call st_load_model_dir
    test rax,rax
    jns .load_ok
    push rax
    lea rdi,[m_load_err]
    call muse_print_str
    pop rdi
    call muse_print_hex64
    lea rdi,[m_nl]
    call muse_print_str
    cmp dword [g_st_dry_run],0
    jne .load_err_exit
    call kfd_mgpu_fini
.load_err_exit:
    mov edi,4
    mov eax,SYS_exit
    syscall

.load_ok:
    lea rdi,[m_load_ok]
    call muse_print_str
    mov rdi,[g_st_stats_loaded]
    call muse_print_dec
    lea rdi,[m_load_skip]
    call muse_print_str
    mov rdi,[g_st_stats_skipped]
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    ; Print detailed per-GPU VRAM stats
    mov edi,[g_n_gpus]
    call st_print_stats

    ; Propagate v19 EP Ring-1 loader readiness to serving batch engine (before muse_cb_init)
    mov edi,[g_st_ep_ring_ready]
    mov esi,[g_st_ep_ring_layers]
    mov rdx,[g_st_ep_ring_layer_mask]
    call muse_cb_set_ep_ring_state

    ; Verify global & L0/L1/L61 layer weight pointers
    call m_verify_loaded_weights
    test eax,eax
    jnz .verify_missing
    lea rdi,[m_verify_ok]
    call muse_print_str
    jmp .chk_smoke
.verify_missing:
    push rax
    lea rdi,[m_verify_warn]
    call muse_print_str
    pop rdi
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

.chk_smoke:
    ; Optional DFlash2 drafter initialization (--dflash2 <dir>)
    cmp qword [g_dflash2_dir],0
    je .chk_smoke_max

    mov eax,[g_st_dry_run]
    mov [g_df_dry_run],eax

    ; Bind target model's g_lm_head[g] and g_embed_tokens_vram[g] BEFORE df_init
    ; (so df_init shares target lm_head instead of allocating a redundant copy)
    xor ebx,ebx
.df_bind_lp:
    cmp ebx,[g_n_gpus]
    jge .df_do_init
    lea r8,[g_lm_head]
    mov rsi,[r8 + rbx*8]
    mov edi,ebx
    call df_set_lm_head
    lea r8,[g_embed_tokens_vram]
    mov rsi,[r8 + rbx*8]
    mov edi,ebx
    call df_set_embed_tokens
    inc ebx
    jmp .df_bind_lp

.df_do_init:
    mov rdi,[g_dflash2_dir]
    mov esi,[g_n_gpus]
    mov rdx,[g_kern_dir]
    mov rcx,[g_df_kern_dir]
    call df_init
    mov rdi,rax
    call muse_handle_df_init_ret
    test eax,eax
    jz .df_init_ok
    cmp eax,2
    je .serve_fault_hold
    mov edi,5
    mov eax,SYS_exit
    syscall

.df_init_ok:
    lea rdi,[m_df_init_ok]
    call muse_print_str

.chk_smoke_max:
    ; --serve <port> -> enter live 816B OpenAI HTTP/SSE serving loop
    ; Return codes: 0=clean drain, 1=init error (no GPU work pending), 2=GPU wait failed (hold idle)
    cmp dword [g_serve_port],0
    je .chk_smoke_max_orig
    mov edi,[g_serve_port]
    call muse_serve_loop
    test eax,eax
    jz .serve_drain_ok
    cmp eax,1
    je .serve_init_err
    ; Status 2 (GPU wait/sync failure): do NOT call kfd_mgpu_fini; hold idle for user inspection.
.serve_fault_hold:
    sub rsp,16
.sfh_lp:
    mov qword [rsp + 0],1           ; tv_sec = 1
    mov qword [rsp + 8],0           ; tv_nsec = 0
    mov rdi,rsp
    xor esi,esi
    mov eax,35                      ; SYS_nanosleep
    syscall
    jmp .sfh_lp
.serve_init_err:
    cmp dword [g_st_dry_run],0
    jne .serve_exit_err
    call kfd_mgpu_fini
.serve_exit_err:
    mov edi,1
    mov eax,SYS_exit
    syscall
.serve_drain_ok:
    cmp dword [g_st_dry_run],0
    jne .exit_ok
    call kfd_mgpu_fini
    lea rdi,[m_sv_drain_ok]
    call muse_print_str
    jmp .exit_ok
.chk_smoke_max_orig:
    ; max_tokens == 0 (or --load-only / --dry-run) -> clean smoke-test exit
    cmp dword [g_max_tokens],0
    jne .start_decode
    lea rdi,[m_smoke_done]
    call muse_print_str
    jmp .shutdown

.start_decode:
    ; Optional prompt prefill (--prompt-ids <bin_file>)
    cmp qword [g_prompt_ids_path],0
    jne .load_prompt_ids

    ; Branch to DFlash2 B=8 speculative decode when --dflash2 <dir> is active
    cmp qword [g_dflash2_dir],0
    jne .start_dflash2_decode

    ; 5. B=1 single-token decode loop with CLOCK_MONOTONIC timing
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_start]
    mov eax,SYS_clock_gettime
    syscall

    mov r13d,MS_BOS_ID          ; cur_tok
    xor r14d,r14d               ; total_emitted = 0
    xor r12d,r12d               ; pos = 0
    xor ebp,ebp                 ; timed_tokens = 0
    jmp .dec_lp

.load_prompt_ids:
    ; Open raw u32[] prompt token file and read up to 1024 tokens (4096 bytes)
    mov edi,AT_FDCWD
    mov rsi,[g_prompt_ids_path]
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    jns .prompt_opened
    lea rdi,[m_prompt_open_err]
    call muse_print_str
    jmp .shutdown

.prompt_opened:
    mov r15,rax                 ; fd
    xor ebx,ebx                 ; total_bytes = 0
.prompt_rd_lp:
    cmp ebx,32768
    jae .prompt_rd_done
    mov edi,r15d
    lea rsi,[g_prompt_buf]
    add rsi,rbx
    mov edx,32768
    sub edx,ebx
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .prompt_rd_done
    add rbx,rax
    jmp .prompt_rd_lp
.prompt_rd_done:
    mov edi,r15d
    mov eax,SYS_close
    syscall

    shr ebx,2                   ; prompt_len = bytes_read >> 2
    mov [g_prompt_len],ebx
    test ebx,ebx
    jnz .prompt_prefill
    lea rdi,[m_prompt_empty_err]
    call muse_print_str
    jmp .shutdown

.prompt_prefill:
    lea rdi,[m_prefill_pfx]
    call muse_print_str
    mov edi,[g_prompt_len]
    call muse_print_dec
    lea rdi,[m_prefill_sfx]
    call muse_print_str

    xor r12d,r12d               ; p = 0..prompt_len-1
    mov ebx,[g_prompt_len]
.prefill_lp:
    cmp r12d,ebx
    jge .prefill_done
    PROF_PHASE PROF_PH_PREFILL
    lea r8,[g_prompt_buf]
    mov edi,[r8 + r12*4]
    mov esi,r12d
    call muse_forward_token
    test eax,eax
    js .prefill_tgt_fail
    mov r13d,eax                ; last_pred

    ; When --dflash2 is active and p + 1 < prompt_len, commit pos p's taps
    ; into DFlash2's k_ring/v_ring before the next prompt token overwrites slot 0
    cmp qword [g_dflash2_dir],0
    je .prefill_next
    lea eax,[r12 + 1]
    cmp eax,ebx
    jge .prefill_next
    lea r8,[g_prompt_buf]
    mov edi,[r8 + rax*4]
    mov esi,eax                 ; ctx_pos = p + 1
    lea rdx,[m_draft_ids]
    PROF_PHASE PROF_PH_DRAFT
    call df_draft_b8
    test rax,rax
    js .prefill_df_fail
.prefill_next:
    inc r12d
    jmp .prefill_lp
.prefill_tgt_fail:
    lea rdi,[m_prefill_tgt_err]
    call muse_print_str
    mov edi,r12d
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str
    jmp .shutdown
.prefill_df_fail:
    cmp rax,KFD_ERR_WAIT_TIMEOUT
    je .df_wait_hold
    lea rdi,[m_prefill_df_err]
    call muse_print_str
    mov edi,r12d
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str
    jmp .shutdown
.df_wait_hold:
    lea rdi,[m_df_init_wait_hold]
    call muse_print_stderr
    jmp .serve_fault_hold

.prefill_done:
    ; Print first generated token tok[0] = last_pred (produced by prompt prefill)
    lea rdi,[m_tok_pfx]
    call muse_print_str
    xor edi,edi
    call muse_print_dec
    lea rdi,[m_tok_mid]
    call muse_print_str
    mov edi,r13d
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    ; r13d = cur_tok (last_pred), r12d = pos (prompt_len)
    cmp qword [g_dflash2_dir],0
    jne .df_after_prefill

    ; Base B=1 decode after prompt prefill (time decode phase only)
    mov r14d,1                  ; total_emitted = 1
    xor ebp,ebp                 ; timed_tokens = 0
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_start]
    mov eax,SYS_clock_gettime
    syscall

    cmp r13d,MS_EOS_ID
    je .dec_done

.dec_lp:
    cmp r14d,[g_max_tokens]
    jge .dec_done

    mov edi,r13d
    mov esi,r12d
    call muse_forward_token
    test eax,eax
    js .dec_done
    mov r13d,eax                ; next_tok

    lea rdi,[m_tok_pfx]
    call muse_print_str
    mov edi,r14d
    call muse_print_dec
    lea rdi,[m_tok_mid]
    call muse_print_str
    mov edi,r13d
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    inc r14d
    inc r12d
    inc ebp
    cmp r13d,MS_EOS_ID
    je .dec_done
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_end]
    mov eax,SYS_clock_gettime
    syscall

    ; Print decode summary + ms/tok + tok/s
    lea rdi,[m_done]
    call muse_print_str
    mov edi,r14d
    call muse_print_dec

    test ebp,ebp
    jz .dec_nl

    ; elapsed_ns = (end.sec - start.sec) * 1e9 + (end.nsec - start.nsec)
    mov rax,[m_ts_end]
    sub rax,[m_ts_start]
    imul rax,rax,1000000000
    add rax,[m_ts_end + 8]
    sub rax,[m_ts_start + 8]
    cmp rax,1
    jl .dec_nl
    mov r15,rax                 ; r15 = elapsed_ns

    ; ms_per_tok_x100 = elapsed_ns / (timed_tokens * 10000)
    lea rdi,[m_lat_pfx]
    call muse_print_str
    mov rax,r15
    xor edx,edx
    mov ecx,ebp
    imul rcx,rcx,10000
    div rcx
    mov rdi,rax
    call m_print_fixed2

    ; tok_per_sec_x100 = (timed_tokens * 100000000000) / elapsed_ns
    lea rdi,[m_lat_sfx]
    call muse_print_str
    mov eax,ebp
    mov rcx,100000000000
    mul rcx                     ; rdx:rax = tokens * 1e11
    div r15                     ; rax = tok/s * 100
    mov rdi,rax
    call m_print_fixed2

    lea rdi,[m_tps_sfx]
    call muse_print_str
    jmp .shutdown

.dec_nl:
    lea rdi,[m_nl]
    call muse_print_str
    jmp .shutdown

.start_dflash2_decode:
    ; 5b. DFlash2 B=8 Speculative Decode Loop
    ; Step 0: Prefill BOS (200000) at pos=0 via muse_forward_token (populates tap slot 0)
    mov edi,MS_BOS_ID
    xor esi,esi
    call muse_forward_token
    test eax,eax
    js .shutdown
    mov r13d,eax                ; cur_tok

    lea rdi,[m_tok_pfx]
    call muse_print_str
    xor edi,edi
    call muse_print_dec
    lea rdi,[m_tok_mid]
    call muse_print_str
    mov edi,r13d
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str

    mov r12d,1                  ; pos = 1
.df_after_prefill:
    ; Clear B1-touched Lamport AG inbox slots (AG512 [0,0x6000) & AG1024 [0,0xC000))
    ; and reset AG ring indices so B=8/B=16 decode never aliases stale B=1 prefill payload!
    xor ebx,ebx
.df_clr_ag_lp:
    cmp ebx,[g_n_gpus]
    jge .df_clr_ag_done
    lea rdx,[g_lamp_ag512_inboxes]
    mov rdi,[rdx + rbx*8]
    mov eax,0x80008000
    mov ecx,(0x6000 / 4)
    rep stosd
    lea rdx,[g_lamp_ag1024_inboxes]
    mov rdi,[rdx + rbx*8]
    mov eax,0x80008000
    mov ecx,(0xC000 / 4)
    rep stosd
    inc ebx
    jmp .df_clr_ag_lp
.df_clr_ag_done:
    sfence
    mov dword [g_lamp_ag512_idx],0
    mov dword [g_lamp_ag1024_idx],0

    mov r14d,1                  ; total_emitted = 1
    xor ebx,ebx                 ; spec_steps = 0
    xor ebp,ebp                 ; spec_emitted = 0
    mov qword [m_draft_ns],0
    mov qword [m_verify_ns],0

    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_start]
    mov eax,SYS_clock_gettime
    syscall

    cmp r13d,MS_EOS_ID
    je .df_dec_done

.df_dec_lp:
    cmp r14d,[g_max_tokens]
    jge .df_dec_done
    PROF_STEP
    PROF_PHASE PROF_PH_DRAFT

    ; 1. Draft B tokens: draft_ids[0]=cur_tok, draft_ids[1..B-1]=B-1 drafted continuations
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_t0]
    mov eax,SYS_clock_gettime
    syscall
    PROF_HOST prof_host_begin, kpm_draft
    mov edi,r13d
    mov esi,r12d
    lea rdx,[m_draft_ids]
    cmp dword [g_draft_len],MUSE_B16
    je .df_call_b16
    call df_draft_b8
    jmp .df_draft_ret
.df_call_b16:
    call df_draft_b16
.df_draft_ret:
    push rax
    PROF_HOST prof_host_end, kpm_draft
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_t1]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[m_ts_t1]
    sub rax,[m_ts_t0]
    imul rax,rax,1000000000
    add rax,[m_ts_t1 + 8]
    sub rax,[m_ts_t0 + 8]
    add [m_draft_ns],rax
    pop rax
    test rax,rax
    jns .df_draft_ok
    cmp rax,KFD_ERR_WAIT_TIMEOUT
    je .df_wait_hold
    neg rax
    push rax
    lea rdi,[m_df_err_draft]
    call muse_print_str
    lea rdi,[m_neg]
    call muse_print_str
    pop rdi
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str
    jmp .df_dec_done
.df_draft_ok:

    ; 2. Verify all 8 draft tokens in 1 target B=8 forward pass -> target_preds[0..7]
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_t0]
    mov eax,SYS_clock_gettime
    syscall
    PROF_HOST prof_host_begin, kpm_verify
    lea rdi,[m_draft_ids]
    mov esi,r12d
    lea rdx,[m_target_preds]
    call muse_forward_b8
    push rax
    PROF_HOST prof_host_end, kpm_verify
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_t1]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[m_ts_t1]
    sub rax,[m_ts_t0]
    imul rax,rax,1000000000
    add rax,[m_ts_t1 + 8]
    sub rax,[m_ts_t0 + 8]
    add [m_verify_ns],rax
    pop rax
    test eax,eax
    jns .df_fwd_ok
    neg eax
    mov edi,eax
    push rdi
    lea rdi,[m_df_err_fwd]
    call muse_print_str
    lea rdi,[m_neg]
    call muse_print_str
    pop rdi
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str
    jmp .df_dec_done
.df_fwd_ok:

    ; 3. Greedy verify: accept k=0..B-2 while target_preds[k] == draft_ids[k+1]
    xor ecx,ecx                 ; accepted = 0
    lea r8,[m_target_preds]
    lea r9,[m_draft_ids]
    mov r10d,[g_draft_len]
    dec r10d                    ; 7 for B=8, 15 for B=16
.df_ver_lp:
    cmp ecx,r10d
    jge .df_ver_done
    mov eax,[r8 + rcx*4]
    cmp eax,[r9 + rcx*4 + 4]
    jne .df_ver_done
    inc ecx
    jmp .df_ver_lp

.df_ver_done:
    ; Emit accepted tokens + bonus token: target_preds[0..accepted] (accepted + 1 tokens)
    mov r15d,ecx                ; r15d = accepted (0..7)
    xor ecx,ecx                 ; k = 0..accepted
    xor r10d,r10d               ; eos_hit = 0
.df_emit_lp:
    cmp ecx,r15d
    jg .df_emit_done
    cmp r14d,[g_max_tokens]
    jge .df_emit_done

    lea r8,[m_target_preds]
    mov eax,[r8 + rcx*4]        ; emitted tok_id
    push rcx
    push r10
    push rax
    lea rdi,[m_tok_pfx]
    call muse_print_str
    mov edi,r14d
    call muse_print_dec
    lea rdi,[m_tok_mid]
    call muse_print_str
    pop rax
    push rax
    mov edi,eax
    call muse_print_dec
    lea rdi,[m_nl]
    call muse_print_str
    pop rax
    pop r10
    pop rcx

    inc r14d                    ; total_emitted++
    inc ebp                     ; spec_emitted++
    cmp eax,MS_EOS_ID
    jne .df_emit_next
    mov r10d,1
    jmp .df_emit_done
.df_emit_next:
    inc ecx
    jmp .df_emit_lp

.df_emit_done:
    ; Advance pos += accepted + 1, cur_tok = target_preds[accepted], spec_steps++
    lea eax,[r15 + 1]
    add r12d,eax
    lea r8,[m_target_preds]
    mov r13d,[r8 + r15*4]
    inc ebx                     ; spec_steps++
    test r10d,r10d
    jnz .df_dec_done
    jmp .df_dec_lp

.df_dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[m_ts_end]
    mov eax,SYS_clock_gettime
    syscall

    ; Print: MUSE-SPARK-DFLASH2: steps=S tokens=T avg_AL=X.XX latency=Y.YY ms/step throughput=Z.ZZ tok/s
    lea rdi,[m_df_done]
    call muse_print_str
    mov edi,ebx
    call muse_print_dec
    lea rdi,[m_df_tokens]
    call muse_print_str
    mov edi,r14d
    call muse_print_dec

    test ebx,ebx
    jz .df_dec_nl

    ; avg_AL_x100 = (spec_emitted * 100) / spec_steps
    lea rdi,[m_df_al]
    call muse_print_str
    mov eax,ebp
    imul rax,rax,100
    xor edx,edx
    mov ecx,ebx
    div rcx
    mov rdi,rax
    call m_print_fixed2

    ; elapsed_ns = (end.sec - start.sec) * 1e9 + (end.nsec - start.nsec)
    mov rax,[m_ts_end]
    sub rax,[m_ts_start]
    imul rax,rax,1000000000
    add rax,[m_ts_end + 8]
    sub rax,[m_ts_start + 8]
    cmp rax,1
    jl .df_dec_nl
    mov r15,rax                 ; r15 = elapsed_ns

    ; latency_ms_per_step_x100 = elapsed_ns / (spec_steps * 10000)
    lea rdi,[m_df_lat]
    call muse_print_str
    mov rax,r15
    xor edx,edx
    mov ecx,ebx
    imul rcx,rcx,10000
    div rcx
    mov rdi,rax
    call m_print_fixed2

    ; throughput_x100 = (spec_emitted * 100000000000) / elapsed_ns
    lea rdi,[m_df_step_sfx]
    call muse_print_str
    mov eax,ebp
    mov rcx,100000000000
    mul rcx
    div r15
    mov rdi,rax
    call m_print_fixed2

    lea rdi,[m_df_tps_sfx]
    call muse_print_str

    ; Print (draft=X.XX ms, verify=Y.YY ms)
    lea rdi,[m_df_brk_draft]
    call muse_print_str
    mov rax,[m_draft_ns]
    xor edx,edx
    mov rcx,10000
    div rcx
    xor edx,edx
    mov ecx,ebx
    div rcx
    mov rdi,rax
    call m_print_fixed2
    lea rdi,[m_df_brk_ver]
    call muse_print_str
    mov rax,[m_verify_ns]
    xor edx,edx
    mov rcx,10000
    div rcx
    xor edx,edx
    mov ecx,ebx
    div rcx
    mov rdi,rax
    call m_print_fixed2
    lea rdi,[m_df_brk_end]
    call muse_print_str
    jmp .shutdown

.df_dec_nl:
    lea rdi,[m_nl]
    call muse_print_str

.shutdown:
    cmp dword [g_st_dry_run],0
    jne .exit_ok
    call kfd_mgpu_fini
.exit_ok:
    xor edi,edi
    mov eax,SYS_exit
    syscall

; ============================================================================
; Serving Mode Helpers (used only when --serve <port> is active)
; ============================================================================
muse_serve_reset_lamport:
    push rbx
    xor ebx,ebx
.lp:
    cmp ebx,[g_n_gpus]
    jge .done
    lea rdx,[g_lamp_ar8k_inboxes]
    mov rdi,[rdx + rbx*8]
    test rdi,rdi
    jz .nxt
    mov eax,0x80008000
    mov ecx,(0xA20000 / 4)
    rep stosd
    lea rdx,[g_ssq_scratch]
    mov rdi,[rdx + rbx*8]
    test rdi,rdi
    jz .nxt
    mov eax,0x80000000
    mov ecx,(0x8000 / 4)
    rep stosd
.nxt:
    inc ebx
    jmp .lp
.done:
    sfence
    mov dword [g_lamp_ar8k_idx],0
    mov dword [g_lamp_ar4k_idx],0
    mov dword [g_lamp_ag512_idx],0
    mov dword [g_lamp_ag1024_idx],0
    mov dword [g_b8_ib_step],0
    pop rbx
    ret

muse_serve_get_logits_local:
    call m_get_ws
    mov rax,[rax + MuseGpuWs.logits_local]
    ret
