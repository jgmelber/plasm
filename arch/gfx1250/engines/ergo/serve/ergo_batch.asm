; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_batch.asm
; Ergo (Amazon-FMR/Ergo 1.1T-A55B MXFP4) continuous-batching forward engine
; 4x gfx1250 SPX, TP4 attention / EP4 experts. Zero-libc x86-64 NASM.
;
; Forked from muse_spark/serving/muse_batch_816b.asm (the Muse Spark TP4
; continuous-batching engine). Generic machinery kept from Muse: the CbFwdArgs
; ABI the serve layer drives, ragged mixed prefill+decode batches over 8-token
; AttnTileDescs, the paged KV pool (16-token pages, zero-copy GTT block tables),
; the coherent GTT metadata slab, VRAM kernarg rings, the BF16 TDM GEMM
; dispatcher (cb_disp_gemm_bf16_opt, dynamic split-K), the zero-barrier
; Lamport 8K all-reduce (cb_ar_8k_bf16_to_f32), the split-KV attention sizing,
; MoE token bucketing, and host argmax reduction.
;
; Exported ABI (the muse_* names are aliases so an unmodified fork of
; muse_serve_816b.asm links too):
;   i32 ergo_cb_init(void)                         (= muse_cb_init)
;   i32 ergo_cb_forward(rdi = const CbFwdArgs *)   (= muse_cb_forward_816b)
;   i32 ergo_cb_dflash2_step(rdi = const CbDfArgs*)(= muse_cb_dflash2_step)
;       -> -38 (ENOSYS): no drafter yet; serve with g_dflash2_dir == 0.
;   u64 ergo_cb_get_logits(edi = g) -> F32 [n_lm, 65536] logits of GPU g
;   u64 ergo_cb_get_hidden(edi = g) -> F32 residual [M, 8192] of GPU g (bring-up)
;   ergo_cb_debug_layers: dd N (0 = all 64; N > 0 = run layers 0..N-1 only)
;   ergo_cb_sample_hook: dq fn (0 = greedy argmax). Called after the LM head
;       GEMMs were enqueued (GPU work not yet synced) as
;       eax = fn(rdi = const CbFwdArgs *, esi = n_lm, rdx = lm_row_idx or 0)
;       It must sync, sample from ergo_cb_get_logits(g) rows (row j = the j-th
;       LM row; vocab shard g covers ids [g*65536, (g+1)*65536)) and write
;       out_preds exactly like the argmax path (out_preds[row_idx[j]] or
;       out_preds[j]). eax < 0 = error.
;
; Per layer il (ErgoLayer from safetensors_ergo.asm), M ragged tokens:
;   residual x_hidden F32 [M, 8192]; x_bf16 = normed layer input (BF16)
;   A1 (il == 0 only): x_bf16 = RMSNorm(x_hidden) * attention_norm (F32 w)
;      (layers >= 1 get it from the previous layer's tail)
;   A2 QKV GEMM  [M,8192] x wqkv[2560,8192]^T -> qkv_out F32 [M,2560]
;   A3 k_cb_qkv_rope_paged_kv_fp8_ergo: q/k RMSNorm (q_norm/k_norm F32[128]),
;      GPT-J RoPE theta 1e6 on sliding layers / NoPE on global layers, FP8 KV
;      scatter into the layer's paged pool -> q_rot F32 [M, 16*128]
;   A4 k_cb_gqa_mixed_splitkv_fp8_ergo (+ k_cb_gqa_splitkv_merge_bf16_ergo when
;      n_splits > 1): GQA 8:1, head_dim 128, window 512 on sliding layers
;      -> attn_out_bf16 [M, 2048]  (no attention gate / per-head output norm)
;   A5 o_proj GEMM [M,2048] x wo[8192,2048]^T -> BF16 partial in cb_p2p_a[g]
;   A6 Lamport AR (4 GPUs) -> br_f32 [M, 8192]
;   A7 k_cb_ergo_blend_norm_rows: x_hidden = bc*RMSNorm(br)*post_attention_norm
;      + rc*x_hidden; x_norm/x_bf16 = RMSNorm(x_hidden) * ffn_norm
;   FFN, layer 0 (dense, TP4 8192 of 32768 inter per GPU):
;   D1 up GEMM [M,8192] x dense_up[8192,8192]^T -> ffn_mid F32; relu^2 (in place)
;      -> BF16 ffn_mid_bf16; D2 down GEMM x dense_down[8192,8192]^T -> BF16
;      partial cb_p2p_a[g]; AR -> br_f32
;   FFN, layers 1..63 (MoE, EP4: 64 local experts per GPU, + TP4 shared expert):
;   B1 router GEMM [M,8192] x gate_kernel[256,8192]^T -> router_logits F32
;   B2 k_ergo_router: sigmoid, top-8 by score + router_bias, weights =
;      renormalised scores * sqrt(8); local ids 0..63 or -1 -> topk_ids/weights
;   B3 k_quant_mxfp4: x_norm F32 -> moe_pre_q4 [M,4096 B] + moe_pre_sc [M,256]
;   B4 k_cb_moe_bucket_fast (TP4: 64 WGs, one per local expert) -> 16-row tiles
;   B5 k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo: tile rows gathered by token id
;      (direct indirect gather), up [4096, 8192] MXFP4, relu^2, MXFP4 requant
;      -> tile_mid_q4/sc
;   B6 k_cb_moe_dn_mxfp4_persist_tk512_ergo: down [8192, 4096] -> tile_dn_f32
;      [rows, 8192]
;   B7 k_cb_ergo_moe_norm_scatter_bf16: per route RMSNorm *
;      expert_output_norm.scale[e] * topk_w, summed per token -> BF16 cb_p2p_a[g];
;      AR -> br_f32 (routed sum over all 256 experts)
;   B3-B7 with -DERGO_MOE_TEP4 (Makefile MOE_TEP4=1, the default): A8W4 tep4
;      expert GEMMs instead of the A4W4 kernels above; B3t-B7t in MOE_TEP4.md
;   B8 shared expert: up GEMM shared_up[2048,8192] -> relu^2 -> BF16 -> down
;      GEMM shared_dn[8192,2048] -> BF16 cb_p2p_a[g]; AR -> sh_f32
;   B9 k_cb_ergo_norm_accum_rows: br_f32 += RMSNorm(sh_f32) * shared_out_norm
;   FFN tail: k_cb_ergo_blend_norm_rows with post_ffn_norm / ffn residual
;      coefficients; next norm = attention_norm of layer il+1, or the final
;      norm (norm.weight) after layer 63 (x_bf16 then holds the final hidden).
;   LM head: rows (contiguous from lm_start_tok, or gathered by lm_row_idx
;   with k_cb_embed_lookup over x_bf16 + k_f32_to_bf16) x output[65536,8192]^T
;   -> logits F32; greedy: k_lmhead_softcap_argmax mode 2 (raw argmax, no
;   softcap) + host 4-GPU reduce; or ergo_cb_sample_hook.
;   Embedding: F32 rows gathered on the host from the loader's mmap of
;   tok_embeddings.weight straight into the CPU-visible x_hidden (no embed norm).
;
; ---------------------------------------------------------------------------
; DESIGN LOG / STATUS (2026-12-18, CPU-only port; nothing run on a GPU yet)
; - Unfused v1: every Muse fused tail (lamp_ar1hop_attn_tail_4wg_tp4,
;   lamp_ag_postffn_tail_4wg_tp4, split_ag_preexp_norm_q4, router_bucket_fused,
;   moe_norm_scatter_ar1hop) bakes Muse math (zero-centred BF16 norms, residual
;   gate temperature 1/0.3, 4096 latent, pre/post expert projections) and is
;   dropped. Collectives are the generic Lamport AR to F32 + Ergo row kernels.
;   Expect ~5 extra launches/layer vs Muse; fuse once correct.
; - KV formats and pools: see CB_KV_FULL_PAGES in ergo_batch_consts.inc. cb_kv_lptr holds every layer's plane
;   addresses; a null scale address marks BF16 KV (the KV writer and cb_attn_bf16_disp test it).
; - MoE activations are MXFP4 (A4W4 like Muse's kernels). HF Ergo runs the
;   experts W4A16; accuracy check pending (switch to a BF16-activation path if
;   GSM8K drops).
; - Router weights are not rounded to BF16 (HF rounds topk weights to bf16).
; - BF16 partials into the all-reduce (as Muse); HF reduces in BF16 too.
; - Embedding gathered on the host (M * 32 KiB per GPU per step).
;   TODO: F32 table in VRAM + F32 gather kernel (k_cb_embed_lookup is BF16).
; - Kernel-agent kernels wired per their headers (2026-12-18): qkv_rope (q/k norm
;   pointers +0x60/+0x68, q_scale 1.0, grid M WGs), gqa_mixed_splitkv (window at
;   +0x30: 512 sliding / 0 global, LDS 36864), merge (total_heads WGs x 32),
;   moe_up (W/Ws at +0x20/+0x28, token-row gather via +0x68), moe_dn (F32 out).
;   Launch sizes are the ERGO_*_GRID / _BLOCK / _LDS defines below.
; - No DSpark drafter (draft_b = 1, capture_taps ignored).
; ============================================================================
bits 64
default rel

%include "serving_consts.inc"
%include "scheduler_consts.inc"
%include "ergo_batch_consts.inc"
%include "ergo_serve_consts.inc"
%include "kfd_consts.inc"

%define SYS_read                0
%define SYS_open                2
%define SYS_close               3
%define SYS_fstat               5
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define CB_KA_POOL_SZ           8388608         ; 8 MiB/GPU VRAM kernarg ring
%define KFD_ALLOC_VRAM_EXEC     (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)

; Paged FP8 KV pool (Ergo TP4: 2 KV heads x 128 per GPU; same bytes as Muse TP4)
%define CB_KV_FP8_PAGE_B        4096            ; 16 toks * 2 KV heads * 128 * 1 B
%define CB_KV_FP8_SC_PAGE_B     128             ; 16 toks * 2 heads * 4 B (the kernels' page stride)
%define CB_SK_ML_OFF            (512 * 1024 * 1024)    ; attention O_part budget; ml after it
%define CB_SK_ATT_ROWS          (CB_SK_ML_OFF / (MS_Q_PER_GPU * 128 * 4))  ; n_splits * M <= this
%define CB_KV_FULL_PLANE_B      (CB_KV_FULL_PAGES * CB_KV_FP8_PAGE_B)
%define CB_KV_BF16_PAGE_B       8192            ; 16 toks * 2 KV heads * 128 * 2 B
%define CB_KV_FULL_SC_PLANE_B   (CB_KV_FULL_PAGES * CB_KV_FP8_SC_PAGE_B)
%ifdef ERGO_SWA_KV_FP8                          ; comparison builds only: sliding-window KV in FP8 is not AgentX compliant
%define CB_KV_SWA_PLANE_B       (CB_KV_SWA_PAGES * CB_KV_FP8_PAGE_B)
%define CB_KV_SWA_SC_PLANE_B    (CB_KV_SWA_PAGES * CB_KV_FP8_SC_PAGE_B)
%else                                           ; BF16, no scales (AgentX Ergo policy: sliding-window KV is BF16 only)
%define CB_KV_SWA_PLANE_B       (CB_KV_SWA_PAGES * CB_KV_BF16_PAGE_B)
%define CB_KV_SWA_SC_PLANE_B    0
%endif
%define CB_N_FULL_LAYER         (MS_N_LAYER / 4)        ; layers with (il + 1) % 4 == 0
%define CB_N_SWA_LAYER          (MS_N_LAYER - CB_N_FULL_LAYER)
%define CB_KV_DATA_B            (2 * (CB_N_FULL_LAYER * CB_KV_FULL_PLANE_B + CB_N_SWA_LAYER * CB_KV_SWA_PLANE_B))
%define CB_KV_SCALE_B           (2 * (CB_N_FULL_LAYER * CB_KV_FULL_SC_PLANE_B + CB_N_SWA_LAYER * CB_KV_SWA_SC_PLANE_B))

; Second split-K scratch of cb_disp_dense (a GEMM running beside another one): rows <= 192, N <= 8192, split <= 16
%define CB_DG_ALT_PART          (256 * 1024 * 1024)
%define CB_DG_ALT_CNT           (32 * 1024)
%define CB_SM_OV_MAX_M          192             ; <= CB_FOLD_SH_MAX_M
%if CB_SM_OV_MAX_M > CB_FOLD_SH_MAX_M
    %error "small-step overlap needs the folded shared expert"
%endif

; Workspace slab per GPU (see the CB_SLICE table in ergo_cb_init: ~2.9 GiB used)
%define CB_WS_SLAB_B            (3584 * 1024 * 1024)
%define CB_MAX_LM_ROWS          2048            ; argmax buffers: 2048 entries per GPU

; Offsets inside the coherent GTT metadata slab (cb_shared_meta), TP4 layout
%define CB_SM_SIZE              524288          ; 512 KiB
%define CB_BT_BYTES             (CB_MAX_REQS * CB_MAX_PAGES_REQ * 4)   ; one block table
%define CB_SM_TOK_IDS           0x00000         ; u32[4096] (16 KiB)
%define CB_SM_TOK_META          0x04000         ; u64[4096] (32 KiB)
%define CB_SM_ATTN_TILES        0x0C000         ; AttnTileDesc[576] (9 KiB, 16 KiB slot)
%define CB_SM_LM_ROWS           0x1E000         ; u32[4096] (16 KiB, selective LM row map)
%define CB_SM_ATTN_PF_TILES     0x10000         ; AttnTileDesc[<=1024]: prefill tiles of <= 32 tokens (k_cb_gqa_pf)
%define CB_SM_ATTN_DEC_TILES    0x14000         ; AttnTileDesc[<=1024]: the <= 2-row tiles of a mixed step (decodev)
%define CB_SM_ATTN_PF32_TILES   0x24000         ; AttnTileDesc[<=1024]: the prefill tiles merged to <= 32 tokens (bf16kv)
%define CB_SM_DQ_LIST           0x28000         ; {slot, n_pages, base, 0}[<=1024]: the dequant pass's requests
%define CB_SM_GW_DEC            0x2C000         ; u32[<=4096]: work map of the global layers' decode / verify tiles
%define CB_SM_GW_PF             0x30000         ; u32[<=4096]: work map of their prefill tiles
%define CB_SM_GW_NS             0x34000         ; u32[M]: splits of every row (the merge kernel's row table)
%define CB_SM_GL_MAP            0x38000         ; 16 B[<=4096]: attention map of k_cb_attn_gl_bf16_ergo (gen/gen_attn_gl_bf16.py)
%define CB_SM_GL_MRG            0x48000         ; 16 B[<=2048]: merge map of k_cb_attn_gl_merge_ergo

; Balanced global attention (cb_build_gw / cb_gw_attn): every tile gets splits in proportion to its context, so all
; workgroups read about the same number of keys. Own partials, [n_splits, M, 16 heads, 128] f32 + (m, l) behind them.
%define CB_GW_MAX_WG            4096
%define CB_GW_MAX_NS            256             ; the merge kernel's parallel path
%define CB_GW_PART_B            (2 * 1024 * 1024 * 1024)
%define CB_GW_PART_ROWS         (CB_GW_PART_B / (MS_Q_PER_GPU * 128 * 4))      ; n_splits * M <= this
%define CB_GW_BYTES             (CB_GW_PART_B + CB_GW_PART_ROWS * MS_Q_PER_GPU * 8)
; k_cb_attn_gl_bf16_ergo keeps its partials (32 KB + 512 B a workgroup) in the last CB_GL_ROWS rows of both areas
%define CB_GL_MAX_WG            4096
%define CB_GL_MAX_TGT           512             ; largest --attn-gl target; 1,024 hung a GPU in a 512-row step, cause unknown
%define CB_GL_ROWS              (CB_GL_MAX_WG * 4)
%define CB_GL_O_OFF             ((CB_GW_PART_ROWS - CB_GL_ROWS) * MS_Q_PER_GPU * 128 * 4)
%define CB_GL_ML_OFF            (CB_GW_PART_B + (CB_GW_PART_ROWS - CB_GL_ROWS) * MS_Q_PER_GPU * 8)
%define CB_GL_MIN_UNITS         8               ; least 32-key units a split
%define CB_GL_MRG_NS            20              ; splits a merge wave loads at once
%define CB_GL_MRG_NW            16              ; most waves a merge workgroup

; Launch geometry of the kernel-agent kernels (checked against the headers of
; ergo/serve/kernels/*_ergo.asm on 2026-12-18)
%ifndef ERGO_UP_GRID_WGS
%define ERGO_UP_GRID_WGS        2560
%endif
%ifndef ERGO_UP_BLOCK
%define ERGO_UP_BLOCK           32
%endif
%ifndef ERGO_UP_LDS
%define ERGO_UP_LDS             34816
%endif
%ifndef ERGO_DN_GRID_WGS
%define ERGO_DN_GRID_WGS        1024
%endif
%ifndef ERGO_DN_BLOCK
%define ERGO_DN_BLOCK           64
%endif
%ifndef ERGO_DN_LDS
%define ERGO_DN_LDS             43008
%endif
%ifndef ERGO_GQA_LDS
%define ERGO_GQA_LDS            36864
%endif

; tep4 A8W4 expert GEMMs (MOE_TEP4.md): launch geometry and kernarg offsets come
; from the hsaco2plasm interface files next to the images (ergo/tep4/kernels).
%include "tep4/kernels/ergo_moe_up_m16_n128_k512_b2.inc"
%include "tep4/kernels/ergo_moe_dn_m16_n128_k512_b2.inc"
%include "tep4/kernels/ergo_moe_up_m32_n128_k512_b2.inc"
%include "tep4/kernels/ergo_moe_dn_m32_n128_k512_b2.inc"
%include "tep4/kernels/ergo_moe_up_m64_n256_k256_b2_w4m2.inc"   ; prefill tier (BM 64, BLOCK_N 256, 2x2 warps)
%include "tep4/kernels/ergo_moe_dn_m64_n256_k256_b2_w4m2.inc"
%include "tep4/kernels/ergo_moe_up_m64_n256_k256_v3_agy.inc"
%include "tep4/kernels/ergo_moe_dn_m64_n256_k256_v3_agy.inc"
; barrier-free pairs (gen/gen_moe_df.py): the down pass waits for the up pass tile by tile
%include "tep4/kernels/ergo_moe_up_m16_n128_k512_df.inc"
%include "tep4/kernels/ergo_moe_dn_m16_n128_k512_df.inc"
%include "tep4/kernels/ergo_moe_up_m32_n256_k256_df.inc"
%include "tep4/kernels/ergo_moe_dn_m32_n256_k256_df.inc"
%include "tep4/kernels/ergo_moe_up_m64_n256_k256_df.inc"
%include "tep4/kernels/ergo_moe_dn_m64_n256_k256_df.inc"
%include "tep4/kernels/ergo_dense_lmhead.inc"
%define T4U(f)                  ERGO_MOE_UP_M16_N128_K512_B2_ %+ f
%define T4D(f)                  ERGO_MOE_DN_M16_N128_K512_B2_ %+ f
%if (ERGO_MOE_UP_M16_N128_K512_B2_KARG_SIZE != ERGO_MOE_UP_M32_N128_K512_B2_KARG_SIZE) || (ERGO_MOE_DN_M16_N128_K512_B2_KARG_SIZE != ERGO_MOE_DN_M32_N128_K512_B2_KARG_SIZE)
    %error "tep4 m16 / m32 expert GEMM kernarg layouts differ"
%endif
%if (ERGO_MOE_UP_M16_N128_K512_B2_KA_MAX_TILES != ERGO_MOE_UP_M32_N128_K512_B2_KA_MAX_TILES) || (ERGO_MOE_DN_M16_N128_K512_B2_KA_N_X_ROWS != ERGO_MOE_DN_M32_N128_K512_B2_KA_N_X_ROWS)
    %error "tep4 m16 / m32 expert GEMM kernarg layouts differ"
%endif
%if (ERGO_MOE_UP_M16_N128_K512_B2_BLOCK_X != 128) || (ERGO_MOE_UP_M32_N128_K512_B2_BLOCK_X != 128) || (ERGO_MOE_DN_M16_N128_K512_B2_BLOCK_X != 128) || (ERGO_MOE_DN_M32_N128_K512_B2_BLOCK_X != 128)
    %error "tep4 expert GEMMs: expected 128-thread workgroups"
%endif
%if (ERGO_MOE_UP_M64_N256_K256_B2_W4M2_KARG_SIZE != ERGO_MOE_UP_M16_N128_K512_B2_KARG_SIZE) || (ERGO_MOE_DN_M64_N256_K256_B2_W4M2_KARG_SIZE != ERGO_MOE_DN_M16_N128_K512_B2_KARG_SIZE)
    %error "tep4 m64 / m16 expert GEMM kernarg layouts differ"
%endif
%if (ERGO_MOE_UP_M64_N256_K256_B2_W4M2_KA_MAX_TILES != ERGO_MOE_UP_M16_N128_K512_B2_KA_MAX_TILES) || (ERGO_MOE_UP_M64_N256_K256_B2_W4M2_KA_PROFILE_SCRATCH != ERGO_MOE_UP_M16_N128_K512_B2_KA_PROFILE_SCRATCH) || (ERGO_MOE_DN_M64_N256_K256_B2_W4M2_KA_N_X_ROWS != ERGO_MOE_DN_M16_N128_K512_B2_KA_N_X_ROWS) || (ERGO_MOE_DN_M64_N256_K256_B2_W4M2_KA_PROFILE_SCRATCH != ERGO_MOE_DN_M16_N128_K512_B2_KA_PROFILE_SCRATCH)
    %error "tep4 m64 / m16 expert GEMM kernarg layouts differ"
%endif
%if (ERGO_MOE_UP_M64_N256_K256_B2_W4M2_BLOCK_X != 128) || (ERGO_MOE_DN_M64_N256_K256_B2_W4M2_BLOCK_X != 128)
    %error "tep4 m64 expert GEMMs: expected 128-thread workgroups"
%endif
%macro T4_CHECK 3                                       ; image, reference image, KA field: same offset, 128-thread workgroups
%if (%1_ %+ %3 != %2_ %+ %3) || (%1_BLOCK_X != 128)
    %error "tep4 expert GEMM layouts differ"
%endif
%endmacro
%macro T4_CHECK_DF 1                                    ; <tile>_<blocks>
    T4_CHECK ERGO_MOE_UP_%1_DF, ERGO_MOE_UP_M16_N128_K512_B2, KARG_SIZE
    T4_CHECK ERGO_MOE_UP_%1_DF, ERGO_MOE_UP_M16_N128_K512_B2, KA_MAX_TILES
    T4_CHECK ERGO_MOE_UP_%1_DF, ERGO_MOE_UP_M16_N128_K512_B2, KA_GLOBAL_SCRATCH
    T4_CHECK ERGO_MOE_UP_%1_DF, ERGO_MOE_UP_M16_N128_K512_B2, KA_PROFILE_SCRATCH
    T4_CHECK ERGO_MOE_DN_%1_DF, ERGO_MOE_DN_M16_N128_K512_B2, KARG_SIZE
    T4_CHECK ERGO_MOE_DN_%1_DF, ERGO_MOE_DN_M16_N128_K512_B2, KA_N_X_ROWS
    T4_CHECK ERGO_MOE_DN_%1_DF, ERGO_MOE_DN_M16_N128_K512_B2, KA_GLOBAL_SCRATCH
    T4_CHECK ERGO_MOE_DN_%1_DF, ERGO_MOE_DN_M16_N128_K512_B2, KA_PROFILE_SCRATCH
%endmacro
    T4_CHECK_DF M16_N128_K512
    T4_CHECK_DF M32_N256_K256
    T4_CHECK_DF M64_N256_K256
%define T4_UP_NB                (MS_MOE_INTER / 128)    ; 32 N blocks (BLOCK_N 128)
%define T4_DN_NB                (MS_HIDDEN / 128)       ; 64 N blocks
%ifndef ERGO_T4_M32_MIN_M
%define ERGO_T4_M32_MIN_M       256             ; M >= this: 32-row expert tiles
%endif
%ifndef ERGO_T4_M64_MIN_M
%define ERGO_T4_M64_MIN_M       640             ; M >= this: 64-row tiles, BLOCK_N 256
%endif
; the same limits for the barrier-free pairs (ergo_moe_df), where the 32-row tiles have BLOCK_N 256 too
%ifndef ERGO_T4_DF_M32_MIN_M
%define ERGO_T4_DF_M32_MIN_M    128
%endif
%ifndef ERGO_T4_DF_M64_MIN_M
%define ERGO_T4_DF_M64_MIN_M    680
%endif

; ---------------------------------------------------------------------------
; Kernel indices. All binaries are loaded from g_kern_dir (set by
; ergo_serve_main: --kern-dir, default = directory of the executable, i.e.
; ergo/serve/build/), falling back to ./build/.
; ---------------------------------------------------------------------------
%define CK_GEMM_BF16_N128       0   ; muse_spark/kernels/k_gemm_bf16_wmma_n128_tdm
%define CK_GEMM_BF16_M32        1   ; serving k_cb_gemm_bf16_m32_n128_tdm
%define CK_GEMM_BF16_M64        2   ; serving k_cb_gemm_bf16_m64_n128_tdm
%define CK_GEMM_BF16_M64_N64    3   ; serving k_cb_gemm_bf16_m64_n64_tdm
%define CK_GEMM_BF16_M64_AB     4   ; serving k_cb_gemm_bf16_m64_n64_ab
%define CK_GEMM_BF16_M16_AB     5   ; serving k_cb_gemm_bf16_m16_n64_ab
%define CK_GEMM_BF16_M16_AB_SK  6   ; serving k_cb_gemm_bf16_m16_n64_ab_sk
%define CK_REDUCE_SPLITK        7   ; serving k_cb_reduce_splitk
%define CK_F32_TO_BF16          8   ; muse_spark/kernels/k_f32_to_bf16
%define CK_LAMP_PUSH_RS         9   ; serving k_cb_lamp_push_rs_bf16
%define CK_LAMP_RS_PUSH_AG      10  ; serving k_cb_lamp_rs_push_ag_bf16
%define CK_LAMP_AG_8K_F32       11  ; serving k_cb_lamp_ag_8k_f32
%define CK_LAMP_BCAST8K         12  ; serving k_cb_lamp_bcast8k_bf16
%define CK_LAMP_AR1HOP_8K_F32   13  ; serving k_cb_lamp_ar1hop_8k_f32
%define CK_LAMP_AR1HOP_8K_F32_FUSED 14 ; serving k_cb_lamp_ar1hop_8k_f32_fused_tp4
%define CK_MOE_BUCKET_FAST      15  ; serving k_cb_moe_bucket_fast (TP4 64-WG variant)
%define CK_QUANT_MXFP4          16  ; muse_spark/kernels/k_quant_mxfp4
%define CK_LMHEAD_ARGMAX        17  ; muse_spark/kernels/k_lmhead_softcap_argmax (mode 2 = raw)
%define CK_EMBED_BF16           18  ; serving k_cb_embed_lookup (BF16 row gather -> F32)
%define CK_ERGO_RMSNORM         19  ; ergo/kernels/k_ergo_rmsnorm (F32 w, rows)
%define CK_ERGO_RELU2           20  ; ergo/kernels/k_ergo_relu2 (flat)
%define CK_ERGO_ROUTER          21  ; ergo/kernels/k_ergo_router (rows)
%define CK_ERGO_BLEND_ROWS      22  ; engine_kernels/k_cb_ergo_blend_norm_rows
%define CK_ERGO_NORM_ACC_ROWS   23  ; engine_kernels/k_cb_ergo_norm_accum_rows
%define CK_ERGO_MOE_NORM_SCAT   24  ; engine_kernels/k_cb_ergo_moe_norm_scatter_bf16
%define CK_ERGO_QKV_ROPE_PKV    25  ; kernels/k_cb_qkv_rope_paged_kv_fp8_ergo (kernel agent)
%define CK_ERGO_GQA_SPLITKV     26  ; kernels/k_cb_gqa_mixed_splitkv_fp8_ergo (kernel agent)
%define CK_ERGO_GQA_MERGE       27  ; kernels/k_cb_gqa_splitkv_merge_bf16_ergo (kernel agent)
%define CK_ERGO_MOE_UP          28  ; kernels/k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo (kernel agent)
%define CK_ERGO_MOE_DN          29  ; kernels/k_cb_moe_dn_mxfp4_persist_tk512_ergo (kernel agent)
%define CK_ERGO_GQA_PAIRV       30  ; kernels/k_cb_gqa_pairv_fp8_ergo (tiles <= 8 rows, 128 thr)
%define CK_ERGO_GQA_DECODEV     31  ; kernels/k_cb_gqa_decodev_fp8_ergo (tiles <= 2 rows, 32 thr)
%define CK_ERGO_TSTAMP          32  ; engine_kernels/k_cb_ergo_tstamp (sampled per-kernel timing)
%define CK_ERGO_GQA_PF          33  ; kernels/k_cb_gqa_pf_fp8_ergo (32-token query tiles, 128 thr, Gluon import)
%define CK_T4_UP_M16            34  ; tep4/kernels/ergo_moe_up_m16_n128_k512_b2 (A8W4, relu^2 -> MXFP8)
%define CK_T4_DN_M16            35  ; tep4/kernels/ergo_moe_dn_m16_n128_k512_b2 (A8W4 -> BF16 tile rows)
%define CK_T4_UP_M32            36  ; tep4/kernels/ergo_moe_up_m32_n128_k512_b2
%define CK_T4_DN_M32            37  ; tep4/kernels/ergo_moe_dn_m32_n128_k512_b2
%define CK_QUANT_MXFP8          38  ; kernels/k_cb_quant_mxfp8_bf16_ergo
%define CK_BUCKET_M32           39  ; kernels/k_cb_moe_bucket_m32_ergo (32-row tiles)
%define CK_NORM_SCAT_Y16        40  ; kernels/k_cb_ergo_moe_norm_scatter_y16_ergo (BF16 tile rows)
%define CK_LAMP_AR2_FUSED       41  ; kernels/k_cb_lamp_ar2_fused_tp4_ergo (one-dispatch two-hop AR, TP4)
%define CK_T4_UP_M64            42  ; tep4/kernels/ergo_moe_up_m64_n256_k256_b2_w4m2 (prefill tier)
%define CK_T4_DN_M64            43  ; tep4/kernels/ergo_moe_dn_m64_n256_k256_b2_w4m2
%define CK_BUCKET_M64           44  ; kernels/k_cb_moe_bucket_m32_ergo with BM_LOG2 6
%define CB_AR2_NWG              256             ; its workgroups (256 threads, rows strided): min(M, this); one a CU
; Dense BF16 GEMM images (kernels/k_cb_dense_*_ergo.asm: the TEP4 Gluon core tep4/gluon/dense_gemm.py,
; compiled by gluon/build_dense.py) dispatched by cb_disp_dense; geometry in cb_dg_geom, M ranges in cb_dg_sel_*
%define CK_NORM_ADD_BF16        45  ; engine_kernels/k_cb_ergo_norm_add_bf16_rows (token-parallel shared expert)
%define CK_ERGO_GQA_VERIFY      46  ; kernels/k_cb_gqa_verify_fp8_ergo (tiles <= 8 rows, 1 wave of 1024 VGPRs a WG)
%define GQA_VERIFY_LDS          56832           ; its LDS (generator --nst 3)
%define CK_EMBED_F32            47  ; engine_kernels/k_cb_ergo_embed_gather_f32 (VRAM embedding row gather)
%define CK_ZERO_B128            48  ; engine_kernels/k_cb_ergo_zero_b128 (split-KV m/l clear for the prefill split cap)
%define CK_T4_UP_V3             49  ; tep4/kernels/ergo_moe_up_m64_n256_k256_v3_agy (agy, 3 WGs/CU, drop-in for CK_T4_UP_M64)
%define CK_T4_DN_V3             50  ; tep4/kernels/ergo_moe_dn_m64_n256_k256_v3_agy
%define CK_ERGO_GQA_PF16        51  ; kernels/k_cb_gqa_pf16_fp8_ergo (agy: 16-token query tiles, 256 thr)
%define CK_ATTN_BF16_Q8         52  ; kernels/k_cb_attn_bf16_q8_ergo (BF16 compute: decode / verify tiles <= 8 rows)
%define CK_ATTN_BF16_Q16        53  ; kernels/k_cb_attn_bf16_q16_ergo (BF16 compute: 16-token prefill tiles)
%define CB_ATTN_BF16_Q8_BLOCK   64
%define CB_ATTN_BF16_Q8_LDS     75776           ; 2 stages x 37888
%define CB_ATTN_BF16_Q16_BLOCK  128
%define CB_ATTN_BF16_Q16_LDS    113664          ; 3 stages x 37888
%define CK_KV_DEQUANT_BF16      54  ; kernels/k_cb_kv_dequant_bf16_ergo (FP8 pages -> bf16(e4m3 * scale) scratch + bt2)
%define CK_ATTN_BF16KV          55  ; kernels/k_cb_attn_bf16kv_q32_ergo (BF16 compute on the scratch: global prefill)
%define CB_ATTN_BF16KV_BLOCK    256
%define CB_ATTN_BF16KV_LDS      215040          ; 3 stages x 71680
%define CK_ATTN_BF16KV_Q16      56  ; kernels/k_cb_attn_bf16kv_q16_ergo (agy: 16-token tiles, 2 WGs/CU, PV/softmax overlap)
%define CB_ATTN_BF16KV_Q16_BLOCK 128
%define CB_ATTN_BF16KV_Q16_LDS  143360          ; 2 stages x 71680
%define CB_DQ_MAX_PAGES         65536           ; scratch pages (1,048,576 tokens of prefill-request context)
%define CB_DQ_PLANE_B           (CB_DQ_MAX_PAGES * 8192)   ; bf16 [page, 16, 2 kvh, 128]
%define CB_DQ_BYTES             (2 * CB_DQ_PLANE_B + CB_BT_BYTES)   ; K plane, V plane, bt2
%define CK_ATTN_BF16W_Q16       57  ; kernels/k_cb_attn_bf16kvw_q16_ergo (sliding-window layers: BF16 KV pool, 16-token prefill tiles)
%define CK_ATTN_BF16W_Q8        58  ; kernels/k_cb_attn_bf16kvw_q8_ergo (sliding-window layers: decode / verify tiles <= 8 rows)
%define CB_ATTN_BF16W_LDS       215040          ; 3 stages x 71680
%define CK_AR2_TAIL             59  ; kernels/k_cb_ar_tail_tp4_ergo (two-hop AR + residual blend + both row norms)
%define CK_AR2_NORM             60  ; the same source with AR_NORM (two-hop AR + output RMSNorm -> f32: the shared expert)
%define CK_AR1W_TAIL            61  ; kernels/k_cb_ar1w_tail_tp4_ergo (small steps: one-hop AR + tail, 32 single-wave workgroups a row)
%define CK_AR1W_NORM            62  ; the same source with AR_NORM
%define CK_T4_UP_DF             63  ; tep4/kernels/ergo_moe_up_m16_n128_k512_df, then m32_n256_k256_df, m64_n256_k256_df
%define CK_T4_DN_DF             66  ; tep4/kernels/ergo_moe_dn_*_df, same order
%define CK_ROUTER_FUSED         69  ; kernels/k_cb_router_fused_ergo (router GEMM + top-8 + buckets, small steps)
%define CK_AR1P_TAIL            70  ; kernels/k_cb_ar1p_tail_tp4_ergo (one-hop AR + tail of partials the producer pushed)
%define CK_SCAT_AR1P            71  ; the same source with SCAT (expert scatter, push, AR and tail in one dispatch)
%define CK_AR1P_NORM            72  ; the same source with AR_NORM (one-hop AR + output RMSNorm -> f32 of pushed partials: the shared expert)
%define CK_DGP_BASE             73  ; 73..76: push builds of the site WO images CK_DG_6..CK_DG_9 (kernels/k_cb_dense_push.inc)
%define CB_AR2P_MAX_M           2048            ; rows it takes, and where the own partial lies in the own rank's range of the RS inbox
%define CB_AR2P_OWN_OFF         (8 << 20)       ;   (k_cb_ar1w_tail_tp4_ergo leaves its exchange records in front of that)
%define CB_AR2P_SPIN            0x02000000      ; its poll limit: well before the host's 90 s
%define CK_AR2P_TAIL            77  ; kernels/k_cb_ar2p_tail_tp4_ergo (second hop + tail of partials the producer pushed to their owners)
%define CK_SCAT_OPUSH           78  ; kernels/k_cb_scat_opush_ergo (expert scatter + shared rows, pushed to the owners)
%define CK_DGO_BASE             79  ; 79..81: owner-push builds of the site WO images CK_DG_9..CK_DG_11 (kernels/k_cb_dense_opush.inc)
%define CK_DG_BASE              82  ; first dense GEMM image id (after the tep4 / AR ids above)
%include "ergo_dense_sel.inc"
%include "kernels/k_cb_moe_fused_m64_ergo.inc"
%include "kernels/k_cb_moe_fused_m64_c4_ergo.inc"
%if (MOE_FUSED_M64_KARG_SIZE != MOE_FUSED_M64_C4_KARG_SIZE) || (MOE_FUSED_M64_LDS != MOE_FUSED_M64_C4_LDS)
    %error "the two fused expert GEMM images differ in kernarg or LDS size"
%endif
%define CK_QKV_FUSED            (CK_DG_BASE + CK_DG_N)  ; kernels/k_cb_qkv_fused_rNN_ergo (QKV GEMM + norm + RoPE + KV write),
%define CK_QKV_FUSED_N          14                      ;   NN = ceil(M / 16) = 1..14
%define CK_SWA_FUSED            (CK_QKV_FUSED + CK_QKV_FUSED_N) ; kernels/k_cb_attn_swa_fused_p4_ergo, _p6: one-dispatch SWA
%define SWF_P4_WAVES            18              ; one-wave workgroups a (tile, KV head)
%define SWF_P6_WAVES            12
%define SWF_P4_ROWS             104             ; steps of more rows take _p6 (fewer waves), unless the tiles have 4 rows or less
%define SWF_MAX_TILES           32              ; more tiles: split-KV kernel + merge
%define CK_SWA_WAVE             (CK_SWA_FUSED + 2)      ; kernels/k_cb_attn_swa_w16_ergo, _w32: SWA of large steps, no key splits
%define SWW_W16_TILES           32              ; more tiles take _w32 (32 rows a wave)
%define SWW_MAX_TILES           192             ; steps of more tiles: only the decode tiles; the prefill tiles take _q16
%define CK_QKV_TILES            (CK_SWA_WAVE + 2)       ; kernels/k_cb_qkv_tiles_mNNN_sS_ergo: QKV GEMM + norm + RoPE + KV write of large
%define CK_QKV_TILES_N          15                      ;   steps, images in the order of CB_QKT_IMAGES
%define CB_QKT_MAX              4096                    ; rows (cb_qkt_tbl)
%define CK_ROUTER_BIG           (CK_QKV_TILES + CK_QKV_TILES_N) ; kernels/k_cb_router_big_ergo (router GEMM + top-8 + buckets, 225 .. 2,048 rows)
%define CK_SH8                  (CK_ROUTER_BIG + 1)     ; kernels/k_cb_sh8_up_ergo, _dn, _conv: token-parallel shared expert in MXFP8
%define SH8_LDS                 319488
%define SH8_WG                  256             ; workgroups a 256 rows, of 128 threads
%define SH8_CODES_B             (8192 * 8192)
%define SH8_SCALES_B            (8192 * 256)
%define SH8_CNT_B               (32 * 1024)     ; arrival counters of up, then of down
%define CK_SH16                 (CK_SH8 + 3)    ; kernels/k_cb_sh16_up_ergo, _dn: the same method in BF16
%define SH16_LDS                221184          ; with 768 VGPRs: fits a CU beside an expert workgroup (k_cb_sh8_* do not)
%define SH16_MIN_N              65              ; rows a GPU they are used for; the dense images outside
%define SH16_MAX_N              256
%define CK_MOE_FUSED            (CK_SH16 + 2)           ; kernels/k_cb_moe_fused_m64_ergo (expert up + down in one dispatch, --moe-fused)
%define CK_MOE_FUSED_C4         (CK_MOE_FUSED + 1)      ; the same in clusters of 4 that share weight reads (--moe-fused-c4)
%define CK_SCAT_SHADD           (CK_MOE_FUSED_C4 + 1)   ; kernels/k_cb_moe_scat_shadd_ergo (expert scatter + shared expert's normed rows)
%define CK_ATTN_GL              (CK_SCAT_SHADD + 1)     ; kernels/k_cb_attn_gl_bf16_ergo: global layers' decode / verify tiles (--attn-gl)
%define CK_ATTN_GL_MERGE        (CK_ATTN_GL + 1)        ; kernels/k_cb_attn_gl_merge_ergo: its merge
%define CK_REQUIRED             (CK_ATTN_GL_MERGE + 1)  ; ids below: always loaded
%define CK_LM_M48               CK_REQUIRED     ; kernels/k_cb_lmhead_m48_ergo, loaded with ergo_lm_dense
%define CK_LM_M96               (CK_REQUIRED + 1)       ; the same source with BM 96, the same
%define CK_LM_DENSE             (CK_REQUIRED + 2)       ; tep4/kernels/ergo_dense_lmhead (128-row tiles), the same
%define CK_MONO                 (CK_REQUIRED + 3)       ; kernels/k_cb_mono_r01_ergo: a whole MoE layer (ergo_mono.inc), loaded with ergo_mono
%define CK_MONO_GL              (CK_REQUIRED + 4)       ; k_cb_mono_r01g_ergo: global layers, if that image exists
%define CK_MONO_ATTN            (CK_REQUIRED + 5)       ; k_cb_mono_r01a_ergo: phases 1..6 (--mono-cut attn)
%define CK_MONO_FFN             (CK_REQUIRED + 6)       ; k_cb_mono_r01f_ergo: phases 7..14 (--mono-cut ffn)
%define CK_COUNT                (CK_REQUIRED + 7)
%define CB_MONO_ATTN            1       ; [cb_mono_lay]
%define CB_MONO_FFN             2
%define CB_MONO_ALL             3
%define CB_MONO_RETRY           1000    ; cb_forward_inner: -this = a monokernel of the step failed, run the step again without
%define LM_M48_ROWS             48
%define LM_M48_BLOCK            64
%define LM_M48_GRID             (512 * LM_M48_BLOCK)
%define LM_M48_LDS              126720
%define LM_M96_ROWS             96
%define LM_M96_BLOCK            256
%define LM_M96_GRID             (256 * LM_M96_BLOCK)
%define LM_M96_LDS              202752
%define CB_PF_TILE_Q            32              ; k_cb_gqa_pf_fp8_ergo query tokens a tile
%define CB_PF_LDS               36848           ; its LDS bytes (build/ergo_attn_pf_fp8_q32_n64_b2_w4.inc)
%define CB_PF_KA                112
%define CB_SIG_N                4096            ; signals a GPU (ring; a step uses < 512)
%define CB_PF16_LDS             113664          ; k_cb_gqa_pf16_fp8_ergo LDS (3 stages x 37888)

; Stamp tags (g_stamp_tag = layer << 8 | phase; layer 255 = after the layer loop)
%define PH_EMBED        0
%define PH_A1_NORM      1
%define PH_QKV          2
%define PH_ROPE_KV      3
%define PH_ATTN         4
%define PH_MERGE        5
%define PH_OPROJ        6
%define PH_AR_ATTN      7
%define PH_BLEND        8
%define PH_DENSE        9
%define PH_ROUTER_GEMM  10
%define PH_ROUTER       11
%define PH_QUANT        12
%define PH_BUCKET       13
%define PH_MOE_UP       14
%define PH_MOE_DN       15
%define PH_SCATTER      16
%define PH_AR_FFN       17
%define PH_SH_UP        18
%define PH_SH_DN        19
%define PH_AR_SH        20
%define PH_NORM_ACC     21
%define PH_TAIL         22
%define PH_ATTN_DEC     23              ; mixed steps with k_cb_gqa_pf: decodev over the decode tiles
%define PH_LMHEAD       30
%define PH_SAMPLE       31
%macro KSTAG 1                          ; layer = r14w; flags untouched (two plain stores)
    mov     byte [g_stamp_tag], %1
    mov     word [g_stamp_tag + 1], r14w
%endmacro
%macro KSTAG_FIXED 1                    ; layer 255
    mov     dword [g_stamp_tag], (0xFF00 | %1)
%endmacro

; Per-GPU CB workspace pointers
struc CbGpuWs
    .x_hidden:          resq 1          ; f32[M, 8192]  residual stream
    .x_norm:            resq 1          ; f32[M, 8192]  normed layer input (F32 copy of x_bf16)
    .x_bf16:            resq 1          ; bf16[M, 8192] normed layer input (GEMM A)
    .qkv_out:           resq 1          ; f32[M, 2560]
    .q_rot:             resq 1          ; f32[M, 2048]
    .attn_out_bf16:     resq 1          ; bf16[M, 2048]
    .br_f32:            resq 1          ; f32[M, 8192]  all-reduced branch (attn o / ffn routed / dense)
    .sh_f32:            resq 1          ; f32[M, 8192]  all-reduced shared expert output
    .router_logits:     resq 1          ; f32[M, 256]
    .topk_ids:          resq 1          ; i32[M, 8]     local expert id or -1
    .topk_weights:      resq 1          ; f32[M, 8]
    .moe_pre_q4:        resq 1          ; u8[M, 4096]   MXFP4 x_norm (TEP4: u8[M, 8192] e4m3 x_bf16)
    .moe_pre_sc:        resq 1          ; u8[M, 256]
    .tile_local_e:      resq 1          ; i32[CB_MAX_TILES]
    .tile_tok_ids:      resq 1          ; i32[CB_MAX_TILES * 16]
    .tok_tile_slot:     resq 1          ; i32[CB_MAX_M * 8]
    .meta:              resq 1          ; u32[16]
    .tile_mid_q4:       resq 1          ; u8[CB_MAX_TILES*16, 2048] (TEP4: e4m3 [max_tiles*BM, 4096])
    .tile_mid_sc:       resq 1          ; u8[CB_MAX_TILES*16, 128]
    .tile_dn_f32:       resq 1          ; f32[CB_MAX_TILES*16, 8192] (TEP4: bf16 [max_tiles*BM, 8192])
    .ffn_mid:           resq 1          ; f32[M, 8192]  dense-L0 / shared-expert up output
    .ffn_mid_bf16:      resq 1          ; bf16[M, 8192]
    .logits:            resq 1          ; f32[CB_MAX_LM_ROWS, 65536]
    .kernargs:          resq 1          ; 8 MiB VRAM kernarg ring
    .ka_cursor:         resq 1
    .sk_partials:       resq 1          ; 128 MiB split-K / split-KV partials
    .sk_tile_done:      resq 1          ; 64 KiB self-resetting split-K tile counters
    .ssq_scratch:       resq 1          ; 8 KiB (Muse 4-WG sum_sq ring; kept for the fused AR kernels)
    .moe_flags:         resq 1          ; u32[CB_MOE_FLAGS]: flags of the expert up pass (barrier-free pairs), a word a wave
    .rf_cur:            resq 1          ; k_cb_router_fused_ergo scratch (--router-fused 1): partials of the last dispatch
    .rf_old:            resq 1          ; the other partial buffer, clean: the next dispatch takes it (they swap every time)
    .rf_mail:           resq 1          ; 16 B a row
    .rf_rows:           resq 1          ; rows of the last dispatch
    .rb_cur:            resq 1          ; k_cb_router_big_ergo scratch (--router-big M): the one of the last dispatch
    .rb_old:            resq 1          ; the other one, clean: the next dispatch takes it
    .rb_rows:           resq 1          ; rows of the last dispatch
    .qkv_cnt:           resq 1          ; 4 KiB arrival counters of CK_QKV_FUSED (its alone, zeroed at init)
    .swf_cnt:           resq 1          ; 8 KiB: the same for CK_SWA_FUSED (128 B a tile and KV head)
    .qkt_cnt:           resq 1          ; 64 KiB: the same for CK_QKV_TILES (128 B a tile and head)
endstruc
; the largest up pass of a barrier-free pair: 16-row tiles below ERGO_T4_DF_M32_MIN_M rows, else 16 workgroups a tile (all have 4 waves)
%define CB_MOE_FLAGS            (4 * 32 * CB_MAX_TILES)
%define CB_RF_MAX_M             224             ; rows k_cb_router_fused_ergo takes
%define CB_RF_PART_B            (CB_RF_MAX_M * 32768)
%define CB_RF_BYTES             (2 * CB_RF_PART_B + 4096)
%define CB_RF_LDS               20992
%define CB_RB_MAX_M             2048            ; rows k_cb_router_big_ergo takes
%define CB_RB_MIN_M             192             ; below: k_cb_router_fused_ergo or the separate kernels
%define CB_RB_SCR_B             (CB_RB_MAX_M * (16384 + 16))    ; one scratch: partials, then mail
%define CB_RB_LDS               147456          ; its STAGES * 36,864
%define CB_RB_TLOG              6               ; log2 of the rows a table workgroup writes (its TLOG + 5)

; cb_disp_ar_tail's arguments for one GPU (kernarg fields of k_cb_ar_tail_tp4_ergo)
struc CbAt
    .in:                resq 1          ; bf16 [M, 8192] partial
    .res:               resq 1          ; f32 [M, 8192]: residual, in place (CK_AR2_NORM: the output)
    .pw:                resq 1          ; post_w
    .bc:                resq 1
    .rc:                resq 1
    .nw:                resq 1          ; next_w
    .out:               resq 1          ; bf16 [M, 8192] normed input of the next sub-layer
    .add:               resq 1          ; f32 [M, 8192] added to the sum, or 0
    .rs:                resd 1          ; inbox slots (cb_ar_begin)
    .ag:                resd 1
    .epoch:             resd 1          ; tag of the row exchange in k_cb_ar1w_tail_tp4_ergo: new for every collective
                        resd 1
endstruc

; --- Externs: ergo_serve_main / safetensors_ergo / kfd_mgpu ---
extern g_n_gpus
extern g_kern_dir
extern g_vocab_per_gpu
extern g_ergo_output_w
extern g_ergo_final_norm
extern g_ergo_embed_host
extern ergo_get_layer
extern muse_print_str
extern muse_print_dec

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_set_cluster
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_stamp_init
extern kfd_mgpu_stamp_set_kernel
extern kfd_mgpu_stamp_arm
extern kfd_mgpu_stamp_disarm
extern g_stamp_tag
extern g_stamp_vals
extern g_stamp_n
extern g_stamp_drops
extern g_stamp_meta
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_set_inst_pref

section .rodata
%defstr CB_REQS_TEXT CB_MAX_REQS
%defstr CB_PAGES_TEXT CB_KV_FULL_PAGES
%defstr CB_SWA_PAGES_TEXT CB_KV_SWA_PAGES
%defstr CB_COUNT_TEXT CK_REQUIRED
m_cb_init_ok:       db 'ERGO-CB: continuous batching engine READY (c=1..', CB_REQS_TEXT, ', ', CB_PAGES_TEXT, ' global + ', CB_SWA_PAGES_TEXT, ' SWA FP8 KV pages, ', CB_COUNT_TEXT, ' kernels)',10,0
m_cb_init_err:      db 'ERGO-CB FATAL: init failed err=',0
m_cb_kern_err:      db 'ERGO-CB FATAL: missing kernel: ',0
m_cb_kern_warn:     db 'ERGO-CB WARNING: kernel not loaded, its switch is off: ',0
m_cb_nl:            db 10,0
m_ks_on:            db 'ERGO-CB: kstamp on: every ',0
m_ks_on2:           db '-th forward, GPU realtime ticks/s = ',0
m_ks_off:           db 'ERGO-CB: kstamp disabled (could not open the file / allocate / calibrate)',10,0
ks_magic:           db 'KSTAMP01'
s_cb_dir2:          db 'build/',0

kn_00: db 'k_gemm_bf16_wmma_n128_tdm.bin',0
kn_01: db 'k_cb_gemm_bf16_m32_n128_tdm.bin',0
kn_02: db 'k_cb_gemm_bf16_m64_n128_tdm.bin',0
kn_03: db 'k_cb_gemm_bf16_m64_n64_tdm.bin',0
kn_04: db 'k_cb_gemm_bf16_m64_n64_ab.bin',0
kn_05: db 'k_cb_gemm_bf16_m16_n64_ab.bin',0
kn_06: db 'k_cb_gemm_bf16_m16_n64_ab_sk.bin',0
kn_07: db 'k_cb_reduce_splitk.bin',0
kn_08: db 'k_f32_to_bf16.bin',0
kn_09: db 'k_cb_lamp_push_rs_bf16.bin',0
kn_10: db 'k_cb_lamp_rs_push_ag_bf16.bin',0
kn_11: db 'k_cb_lamp_ag_8k_f32.bin',0
kn_12: db 'k_cb_lamp_bcast8k_bf16.bin',0
kn_13: db 'k_cb_lamp_ar1hop_8k_f32.bin',0
kn_14: db 'k_cb_lamp_ar1hop_8k_f32_fused_tp4.bin',0
kn_15: db 'k_cb_moe_bucket_fast.bin',0
kn_16: db 'k_quant_mxfp4.bin',0
kn_17: db 'k_lmhead_softcap_argmax.bin',0
kn_18: db 'k_cb_embed_lookup.bin',0
kn_19: db 'k_ergo_rmsnorm.bin',0
kn_20: db 'k_ergo_relu2.bin',0
kn_21: db 'k_ergo_router.bin',0
kn_22: db 'k_cb_ergo_blend_norm_rows.bin',0
kn_23: db 'k_cb_ergo_norm_accum_rows.bin',0
kn_24: db 'k_cb_ergo_moe_norm_scatter_bf16.bin',0
kn_25: db 'k_cb_qkv_rope_paged_kv_fp8_ergo.bin',0
kn_26: db 'k_cb_gqa_mixed_splitkv_fp8_ergo.bin',0
kn_27: db 'k_cb_gqa_splitkv_merge_bf16_ergo.bin',0
kn_28: db 'k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo.bin',0
kn_29: db 'k_cb_moe_dn_mxfp4_persist_tk512_ergo.bin',0
kn_30: db 'k_cb_gqa_pairv_fp8_ergo.bin',0
kn_31: db 'k_cb_gqa_decodev_fp8_ergo.bin',0
kn_32: db 'k_cb_ergo_tstamp.bin',0
kn_33: db 'k_cb_gqa_pf_fp8_ergo.bin',0
kn_34: db 'ergo_moe_up_m16_n128_k512_b2.bin',0
kn_35: db 'ergo_moe_dn_m16_n128_k512_b2.bin',0
kn_36: db 'ergo_moe_up_m32_n128_k512_b2.bin',0
kn_37: db 'ergo_moe_dn_m32_n128_k512_b2.bin',0
kn_38: db 'k_cb_quant_mxfp8_bf16_ergo.bin',0
kn_39: db 'k_cb_moe_bucket_m32_ergo.bin',0
kn_40: db 'k_cb_ergo_moe_norm_scatter_y16_ergo.bin',0
kn_41: db 'k_cb_lamp_ar2_fused_tp4_ergo.bin',0
kn_42: db 'ergo_moe_up_m64_n256_k256_b2_w4m2.bin',0
kn_43: db 'ergo_moe_dn_m64_n256_k256_b2_w4m2.bin',0
kn_44: db 'k_cb_moe_bucket_m64_ergo.bin',0
kn_45: db 'k_cb_ergo_norm_add_bf16_rows.bin',0
kn_46: db 'k_cb_gqa_verify_fp8_ergo.bin',0
kn_47: db 'k_cb_ergo_embed_gather_f32.bin',0
kn_48: db 'k_cb_ergo_zero_b128.bin',0
kn_49: db 'ergo_moe_up_m64_n256_k256_v3_agy.bin',0
kn_50: db 'ergo_moe_dn_m64_n256_k256_v3_agy.bin',0
kn_51: db 'k_cb_gqa_pf16_fp8_ergo.bin',0
kn_52: db 'k_cb_attn_bf16_q8_ergo.bin',0
kn_53: db 'k_cb_attn_bf16_q16_ergo.bin',0
kn_54: db 'k_cb_kv_dequant_bf16_ergo.bin',0
kn_55: db 'k_cb_attn_bf16kv_q32_ergo.bin',0
kn_56: db 'k_cb_attn_bf16kv_q16_ergo.bin',0
kn_57: db 'k_cb_attn_bf16kvw_q16_ergo.bin',0
kn_58: db 'k_cb_attn_bf16kvw_q8_ergo.bin',0
kn_59: db 'k_cb_ar_tail_tp4_ergo.bin',0
kn_60: db 'k_cb_ar_norm_tp4_ergo.bin',0
kn_61: db 'k_cb_ar1w_tail_tp4_ergo.bin',0
kn_62: db 'k_cb_ar1w_norm_tp4_ergo.bin',0
kn_63: db 'ergo_moe_up_m16_n128_k512_df.bin',0
kn_64: db 'ergo_moe_up_m32_n256_k256_df.bin',0
kn_65: db 'ergo_moe_up_m64_n256_k256_df.bin',0
kn_66: db 'ergo_moe_dn_m16_n128_k512_df.bin',0
kn_67: db 'ergo_moe_dn_m32_n256_k256_df.bin',0
kn_68: db 'ergo_moe_dn_m64_n256_k256_df.bin',0
kn_69: db 'k_cb_router_fused_ergo.bin',0
kn_70: db 'k_cb_ar1p_tail_tp4_ergo.bin',0
kn_71: db 'k_cb_scat_ar1p_tail_tp4_ergo.bin',0
kn_72: db 'k_cb_ar1p_norm_tp4_ergo.bin',0
kn_73: db 'k_cb_dense_wo_e0_m16_n128_k64_b4_w4_s4_wn2_ergo_push.bin',0     ; CK_DG_6
kn_74: db 'k_cb_dense_wo_e0_m32_n128_k64_b6_w4_s2_wn2_ergo_push.bin',0     ; CK_DG_7
kn_75: db 'k_cb_dense_wo_e0_m64_n64_k64_b6_w4_s2_wn2_ergo_push.bin',0      ; CK_DG_8
kn_76: db 'k_cb_dense_wo_e0_m64_n128_k64_b6_w4_s1_ergo_push.bin',0         ; CK_DG_9
kn_77: db 'k_cb_ar2p_tail_tp4_ergo.bin',0
kn_78: db 'k_cb_scat_opush_ergo.bin',0
kn_79: db 'k_cb_dense_wo_e0_m64_n128_k64_b6_w4_s1_ergo_opush.bin',0        ; CK_DG_9
kn_80: db 'k_cb_dense_wo_e0_m128_n128_k64_b6_w4_s1_ergo_opush.bin',0       ; CK_DG_10
kn_81: db 'k_cb_dense_wo_e0_m128_n128_k64_b4_w4_s1_ergo_opush.bin',0       ; CK_DG_11
    CB_DG_KNAME_STRS                    ; ergo_dense_sel.inc: dense GEMM image file names
%assign qf_i 1
%rep CK_QKV_FUSED_N
kn_qf_ %+ qf_i: db 'k_cb_qkv_fused_r', '0' + qf_i / 10, '0' + (qf_i - qf_i / 10 * 10), '_ergo.bin', 0
%assign qf_i qf_i + 1
%endrep
kn_sf_4: db 'k_cb_attn_swa_fused_p4_ergo.bin',0
kn_sf_6: db 'k_cb_attn_swa_fused_p6_ergo.bin',0
kn_sw_16: db 'k_cb_attn_swa_w16_ergo.bin',0
kn_sw_32: db 'k_cb_attn_swa_w32_ergo.bin',0
%assign qt_i 0
%macro CB_QKT_IMAGES 0-*
%rep %0 / 2
kn_qt_ %+ qt_i: db 'k_cb_qkv_tiles_m', %1, '_s', %2, '_ergo.bin', 0
%assign qt_i qt_i + 1
%rotate 2
%endrep
%endmacro
    CB_QKT_IMAGES '128','6', '160','6', '192','6', '224','6', '128','3', '160','3', '192','3', '224','3', '256','3', \
        '288','3', '320','3', '256','2', '288','2', '320','2', '352','2'
%if qt_i != CK_QKV_TILES_N
    %error "CB_QKT_IMAGES length"
%endif
kn_rb: db 'k_cb_router_big_ergo.bin',0
kn_sh8_u: db 'k_cb_sh8_up_ergo.bin',0
kn_sh8_d: db 'k_cb_sh8_dn_ergo.bin',0
kn_sh8_c: db 'k_cb_sh8_conv_ergo.bin',0
kn_ssa: db 'k_cb_moe_scat_shadd_ergo.bin',0
kn_gl_a: db 'k_cb_attn_gl_bf16_ergo.bin',0
kn_gl_m: db 'k_cb_attn_gl_merge_ergo.bin',0
kn_sh16_u: db 'k_cb_sh16_up_ergo.bin',0
kn_sh16_d: db 'k_cb_sh16_dn_ergo.bin',0
kn_lm_m48: db 'k_cb_lmhead_m48_ergo.bin',0
kn_moe_fused: db 'k_cb_moe_fused_m64_ergo.bin',0
kn_moe_fused_c4: db 'k_cb_moe_fused_m64_c4_ergo.bin',0
kn_lm_m96: db 'k_cb_lmhead_m96_ergo.bin',0
kn_lm_dense: db 'ergo_dense_lmhead.bin',0
align 8
global cb_dg_geom                       ; benchmark hook
    CB_DG_TABLES                        ; ergo_dense_sel.inc: cb_dg_geom, cb_dg_site (per-site M ranges)

align 4
cb_t4df_geom:                           ; barrier-free expert GEMMs, 16 / 32 / 64-row tiles: up LDS, down LDS, up / down threads a tile
    dd ERGO_MOE_UP_M16_N128_K512_DF_LDS, ERGO_MOE_DN_M16_N128_K512_DF_LDS, (MS_MOE_INTER / 128 * 128), (MS_HIDDEN / 128 * 128)
    dd ERGO_MOE_UP_M32_N256_K256_DF_LDS, ERGO_MOE_DN_M32_N256_K256_DF_LDS, (MS_MOE_INTER / 256 * 128), (MS_HIDDEN / 256 * 128)
    dd ERGO_MOE_UP_M64_N256_K256_DF_LDS, ERGO_MOE_DN_M64_N256_K256_DF_LDS, (MS_MOE_INTER / 256 * 128), (MS_HIDDEN / 256 * 128)
kn_mono:  db 'k_cb_mono_r01_ergo.bin',0
kn_mono_gl: db 'k_cb_mono_r01g_ergo.bin',0
kn_mono_a: db 'k_cb_mono_r01a_ergo.bin',0
kn_mono_f: db 'k_cb_mono_r01f_ergo.bin',0
align 8
cb_kname_tbl:
    dq kn_00, kn_01, kn_02, kn_03, kn_04, kn_05, kn_06, kn_07, kn_08, kn_09
    dq kn_10, kn_11, kn_12, kn_13, kn_14, kn_15, kn_16, kn_17, kn_18, kn_19
    dq kn_20, kn_21, kn_22, kn_23, kn_24, kn_25, kn_26, kn_27, kn_28, kn_29
    dq kn_30, kn_31, kn_32, kn_33, kn_34, kn_35, kn_36, kn_37, kn_38, kn_39, kn_40
    dq kn_41, kn_42, kn_43, kn_44, kn_45, kn_46, kn_47, kn_48, kn_49, kn_50, kn_51, kn_52, kn_53, kn_54, kn_55, kn_56, kn_57, kn_58, kn_59, kn_60, kn_61, kn_62
    dq kn_63, kn_64, kn_65, kn_66, kn_67, kn_68, kn_69, kn_70, kn_71, kn_72, kn_73, kn_74, kn_75, kn_76, kn_77, kn_78, kn_79, kn_80, kn_81
    CB_DG_KNAMES                        ; ergo_dense_sel.inc: dq of the dense GEMM image names
%assign qf_i 1
%rep CK_QKV_FUSED_N
    dq kn_qf_ %+ qf_i
%assign qf_i qf_i + 1
%endrep
    dq kn_sf_4, kn_sf_6
    dq kn_sw_16, kn_sw_32
%assign qt_i 0
%rep CK_QKV_TILES_N
    dq kn_qt_ %+ qt_i
%assign qt_i qt_i + 1
%endrep
    dq kn_rb
    dq kn_sh8_u, kn_sh8_d, kn_sh8_c, kn_sh16_u, kn_sh16_d
    dq kn_moe_fused, kn_moe_fused_c4
    dq kn_ssa
    dq kn_gl_a, kn_gl_m
    dq kn_lm_m48, kn_lm_m96, kn_lm_dense
    dq kn_mono, kn_mono_gl, kn_mono_a, kn_mono_f
%if ($ - cb_kname_tbl) != (CK_COUNT * 8)
    %error "cb_kname_tbl length mismatch vs CK_COUNT"
%endif
%define CB_QKT_GAP0             1025                    ; from here on ..
%define CB_QKT_GAP1             1921                    ; .. up to here the GEMM + rope pair (timings: kernels/README.md)
; k_cb_qkv_tiles_*: up to that many rows; image, rows a tile, threads a tile, LDS bytes: min(8, 327680 / stage) stages of
; 18432 + 144 * rows. 12 / K slices tiles, so at most 240 workgroups for the 256 CUs, up to 2,112 rows
%macro CB_QKT 4                         ; rows, image, rows a tile, K slices
%assign qt_st 18432 + 144 * %3
%assign qt_r 327680 / qt_st
%if qt_r > 8
%assign qt_r 8
%endif
    dd %1, CK_QKV_TILES + %2, %3, 20 * %4 * 128, qt_r * qt_st
%endmacro
cb_qkt_tbl:
    CB_QKT 256, 0, 128, 6
    CB_QKT 320, 1, 160, 6
    CB_QKT 384, 2, 192, 6
    CB_QKT 448, 3, 224, 6
    CB_QKT 512, 4, 128, 3
    CB_QKT 640, 5, 160, 3
    CB_QKT 768, 6, 192, 3
    CB_QKT 896, 7, 224, 3
    CB_QKT 1024, 8, 256, 3
    CB_QKT 1152, 9, 288, 3
    CB_QKT 1280, 10, 320, 3
    CB_QKT 1536, 11, 256, 2
    CB_QKT 1728, 12, 288, 2
    CB_QKT 1920, 13, 320, 2
    CB_QKT 2112, 14, 352, 2
    CB_QKT CB_QKT_MAX, 8, 256, 3            ; more than 240 workgroups: two rounds and more
; LDS bytes of k_cb_qkv_fused_rNN: min(11, 327680 / stage) stages of 18432 + 2304 NN bytes
cb_qkvf_lds:
%assign qf_i 1
%rep CK_QKV_FUSED_N
%assign qf_st 18432 + 2304 * qf_i
%assign qf_r 327680 / qf_st
%if qf_r > 11
%assign qf_r 11
%endif
    dd qf_r * qf_st
%assign qf_i qf_i + 1
%endrep

section .data
global ergo_kstamp_period, ergo_kstamp_path
global ergo_attn_pf
global cb_bt_sync_blocks
global cb_get_ws, cb_alloc_ka, cb_disp_gemm_bf16_opt, cb_ar_8k_bf16_to_f32, cb_p2p_a  ; DSpark runner
ergo_attn_pf:       dd 1                ; 1: prefill tiles through k_cb_gqa_pf_fp8_ergo (32-token tiles); 0: pairv
%ifndef CB_AR2_FUSED_DEFAULT
%define CB_AR2_FUSED_DEFAULT 1
%endif
cb_ar2_fused_on:    dd CB_AR2_FUSED_DEFAULT ; 1: M > 1-hop limit all-reduces in one k_cb_lamp_ar2_fused_tp4_ergo dispatch; 0: 3 kernels
global ergo_dense_gl
global ergo_shtp_min_m, ergo_attn_verify
; 1: global-layer verify / multi-row decode tiles through k_cb_gqa_verify_fp8_ergo (K/V read once a tile, KV head,
; split); 0: pairv
ergo_attn_verify:   dd 1
global ergo_embed_gpu
; 1: F32 embedding table in VRAM on every GPU (8 GiB each) + k_cb_ergo_embed_gather_f32; 0: host gather
ergo_embed_gpu:     dd 1
global ergo_blend_f32
global ergo_pf_overlap
global ergo_pf_split_cap
global ergo_moe_v3
global ergo_ar_ov
extern kfd_mgpu_signal, kfd_mgpu_wait_sig, kfd_mgpu_select_queue_all, kfd_mgpu_select_queue, g_q2_on
global ergo_pf16
global ergo_attn_bf16
global ergo_attn_bf16kv
ergo_ar_ov:         dd 0                ; 1 (needs the second AQL queue): shared expert + FFN all-reduce in 4 row chunks, AR on queue B
global ergo_qkv_fused
ergo_qkv_fused:     dd 1                ; 1: steps of up to 16 * CK_QKV_FUSED_N rows run A2 and A3 as one kernel (CK_QKV_FUSED)
global ergo_swa_fused
ergo_swa_fused:     dd 1                ; 1: sliding-window layers of steps with up to SWF_MAX_TILES tiles, none of them prefill, run A4 and
                                        ;    A4b as one kernel (CK_SWA_FUSED)
global ergo_qkv_tiles
ergo_qkv_tiles:     dd 0                ; other steps of up to this many rows (at most CB_QKT_MAX) run A2 and A3 as one kernel in row tiles
                                        ;    (CK_QKV_TILES); 0 = never
global ergo_swa_wave
ergo_swa_wave:      dd 0                ; sliding-window layers of other steps of up to this many rows run A4 (and A4b) as one kernel
                                        ;    without key splits (CK_SWA_WAVE); 0 = never
global ergo_sh_q2, ergo_shq2_max
extern kfd_mgpu_signal_nobar
ergo_sh_q2:         dd 1                ; 1 (needs the second AQL queue): token-parallel steps run the shared expert on queue B, beside
                                        ;    the router, the expert buckets and the routed experts of queue A
ergo_shq2_max:      dd 2048             ; ... in steps of up to this many rows
cb_shq2_now:        dd 0                ; this step takes that path
global ergo_sh8
ergo_sh8:           dd 0                ; 1: at start the whole shared-expert weights of every GPU become MXFP8 in place of BF16, and
                                        ;    token-parallel steps compute the shared expert in MXFP8 (see cb_disp_sh8)
                                        ; 2: BF16 as with 0, k_cb_sh16_* at SH16_MIN_N .. SH16_MAX_N rows a GPU
align 8
cb_sh8_scale_off:   dq (32 << 20), 0, (96 << 20), (64 << 20)    ; see cb_sh8_init
m_cb_sh8:           db 'ERGO-CB: token-parallel shared expert in MXFP8',10,0
m_cb_sh8_oom:       db 'ERGO-CB: no VRAM for --sh8, shared expert as with --sh8 0',10,0
align 4
ergo_moe_v3:        dd 1                ; 1: BM 64 tier through the agy v3 up/down images (CK_T4_UP_V3 / DN_V3)
global ergo_moe_fused
ergo_moe_fused:     dd 0                ; > 0: steps of at least this many rows run the expert up and down GEMMs in 64-row tiles as one
                                        ;    dispatch (CK_MOE_FUSED); 0: never
global ergo_moe_fused_c4
ergo_moe_fused_c4:  dd 0                ; 1: that dispatch goes out in clusters of 4 workgroups that share weight reads (CK_MOE_FUSED_C4)
cb_mf_now:          dd 0                ; this step takes that path
global ergo_moe_df
ergo_moe_df:        dd 1                ; 1: expert down GEMM without a barrier behind the up GEMM (CK_T4_UP_DF / DN_DF)
cb_moe_epoch:       times CB_MAX_GPUS dd 0      ; ... its flag value: a new one for every layer of every step
cb_kern_count:      dd CK_COUNT
ergo_swa_cap:       dd 4                ; max split-KV count of the sliding-window layers
ergo_swa1_min:      dd 512              ; ... which take one split in steps of more rows than this (0 = never)
ergo_gsp_tgt:       dd 1024             ; global layers: target workgroups and max split-KV count
ergo_gsp_cap:       dd 64
ergo_gw:            dd 1                ; 1: balanced splits on the global layers (work maps), 0: one split count for all tiles
ergo_gw_tgt:        dd 1000             ; workgroups of the decode / verify tiles (1,024 of them run at once: 4 a CU by LDS)
ergo_gw_pf_tgt:     dd 2048             ; workgroups of the prefill tiles
ergo_gw_minch:      dd 4                ; at least this many 128-key chunks a workgroup
ergo_gw_minlen:     dd 8192             ; longest context of the step from which the maps are used
ergo_gw_ord:        dd 1                ; prefill map order: 0 = tile by tile, 1 = split by split (tiles that read the same keys adjacent)
global ergo_gw, ergo_gw_tgt, ergo_gw_pf_tgt, ergo_gw_minch, ergo_gw_minlen, ergo_gw_ord
ergo_attn_gl:       dd 0                ; N > 0: global layers' decode / verify tiles through k_cb_attn_gl_bf16_ergo in about N one-wave
                                        ;    workgroups + k_cb_attn_gl_merge_ergo (steps that use the work maps); 0: k_cb_attn_bf16_q8
global ergo_attn_gl
ergo_ar1_max:       dd 64               ; plain all-reduces of up to this many rows take the 1-hop kernel, others the 2-hop one
ergo_ar_tail:       dd 1                ; 1: all-reduce + residual blend + norms in one kernel (CK_AR2_TAIL), and in small steps the
                                        ;    shared expert's all-reduce + norm (CK_AR2_NORM) beside the expert up GEMM; 0: separate kernels
cb_ar_tail_now:     dd 0                ; this step takes that path
ergo_ar1w_max:      dd 21               ; those of up to this many rows take the one-hop single-wave kernels (CK_AR1W_*; no gain above)
global ergo_ar_tail, ergo_ar1w_max
; All-reduces whose BF16 partials the producer pushes into the AG inboxes of all four GPUs (0 = off):
ergo_ar_push_attn:  dd 128              ; steps of up to this many rows (at most 256): o_proj through a CK_DGP_BASE image, then
                                        ;    CK_AR1P_TAIL without a barrier
ergo_ar_push_ffn:   dd 256              ; small steps (cb_sm_ov_now) of up to this many rows: CK_SCAT_AR1P in place of the expert
                                        ;    scatter and the FFN all-reduce + tail
ergo_ar_push_sh:    dd 256              ; small steps (cb_sm_ov_now) of up to this many rows (at most 256): the shared expert's down
                                        ;    projection through a CK_DGP_BASE image, then CK_AR1P_NORM without a barrier
cb_ar_pa_now:       dd 0                ; this step's attention takes that path
cb_ar_ps_now:       dd 0                ; ... its shared experts
cb_ar_pf_now:       dd 0                ; ... its routed FFN layers
cb_dg_push:         dd 0                ; cb_disp_dense, site WO: the output goes into the AG inboxes (slot cb_apa_slot)
cb_apa_slot:        dd 0                ; AG inbox slot of the attention push and of the shared expert's (never both in flight)
cb_apf_slot:        dd 0                ; ... of the FFN push
cb_apf_shift:       dd 0                ; log2 of the expert tiles' rows (CK_SCAT_AR1P)
global ergo_ar_push_attn, ergo_ar_push_ffn, ergo_ar_push_sh
; All-reduces of larger steps whose producer pushes quarter r of its BF16 partials into the RS inbox of GPU r only; CK_AR2P_TAIL,
; dispatched behind it without a barrier, does the second hop and the tail (0 = off):
ergo_ar_own_attn:   dd 0                ; (at most CB_AR2P_MAX_M) steps of up to this many rows (that --ar-push-attn leaves): o_proj through a CK_DGO_BASE image
ergo_ar_own_ffn:    dd 0                ; token-parallel steps of up to this many rows: CK_SCAT_OPUSH in place of the expert scatter and
                                        ;    the addition of the shared expert's normed rows
cb_ar_oa_now:       dd 0                ; this step's attention takes that path
cb_ar_of_now:       dd 0                ; ... its MoE layers
cb_ar_of_lay:       dd 0                ; ... this layer's FFN
ergo_ar_own_img:    dd 0                ; its o_proj image: 0 = by rows (cb_disp_dense), 1 = m64 b6, 2 = m128 b6, 3 = m128 b4 (test only: same results)
global ergo_ar_own_attn, ergo_ar_own_ffn, ergo_ar_own_img
ergo_sm_ov:         dd 1                ; small steps (shared expert folded into the routed all-reduce): the shared expert and the
                                        ; MXFP8 quantization run beside the router GEMM / top-8 (no barrier), own split-K scratch
cb_sm_ov_now:       dd 0                ; this step takes that path
ergo_router_fused:  dd 1                ; 1: steps of up to CB_RF_MAX_M rows run router GEMM, top-8 and buckets as one dispatch
                                        ;    (k_cb_router_fused_ergo); the shared expert then runs beside the expert GEMMs
cb_rf_now:          dd 0                ; this step takes that path
global ergo_router_fused
ergo_router_big:    dd 0                ; steps of more rows than --router-fused takes and up to this many (at most CB_RB_MAX_M; 0 = off) run
                                        ;    router GEMM, top-8 and buckets as one dispatch too (k_cb_router_big_ergo)
cb_rb_now:          dd 0                ; this step takes that path
global ergo_router_big
ergo_scat_shadd:    dd 0                ; steps of up to this many rows whose shared expert ran on the second queue (0 = off): one kernel
                                        ;    scatters the expert rows and adds the shared expert's normed rows (k_cb_moe_scat_shadd_ergo)
cb_ssa_now:         dd 0                ; this step takes that path
global ergo_scat_shadd
cb_dg_nobar:        dd 0                ; cb_disp_dense: enqueue without the barrier bit
cb_dg_alt:          dd 0                ; cb_disp_dense: second split-K scratch area (runs beside another split-K GEMM)
ergo_attn_bf16:     dd 1                ; 1: all target attention in BF16 compute (AgentX rule; KV stays FP8):
                                        ;    k_cb_attn_bf16_q8 (<= 8-row tiles) / _q16 (prefill tiles); 0: FP8 kernels
ergo_attn_bf16kv:   dd 1                ; global-layer prefill with ergo_attn_bf16: 1: k_cb_kv_dequant_bf16 + k_cb_attn_bf16kv_q16,
                                        ;    2: the same + _q32, 0: k_cb_attn_bf16_q16 (see cb_build_bf16kv_lists)
ergo_pf16:          dd 1                ; 1: prefill tiles of 16 tokens through k_cb_gqa_pf16_fp8_ergo; 0: 32 / k_cb_gqa_pf
ergo_pf_split_cap:  dd 8                ; mixed steps: k_cb_gqa_pf runs at most this many splits (0 = the step's)
cb_pf_nsp:          dd 0                ; this layer's k_cb_gqa_pf split count
ergo_pf_overlap:    dd 1                ; 1: k_cb_gqa_pf without the barrier bit after decode/verify tiles
ergo_blend_f32:     dd 0                ; 1: blend_norm also writes x_norm F32 (no reader on the TEP4 path)
; Token-parallel shared expert from this M up (0 = off): GPU r runs the whole shared expert on its quarter
; of the rows and adds the normed output into its routed partials, so the FFN all-reduce is M rows, not 2M.
%ifdef ERGO_SHARED_TOKPAR
ergo_shtp_min_m:    dd ERGO_SHTP_MIN_M
%else
ergo_shtp_min_m:    dd 0
%endif
ergo_dense_gl:      dd 1                ; 1: dense GEMMs through cb_disp_dense's Gluon images; 0: cb_disp_gemm_bf16_opt only
global ergo_lm_dense
ergo_lm_dense:      dd 1                ; 1: LM heads (target and drafter) of 17..48 / 49..96 rows through k_cb_lmhead_m48 / m96_ergo,
                                        ;    larger ones through ergo_dense_lmhead; ergo_cb_init clears it when an image is missing
ergo_kstamp_period: dd 0                ; > 0: per-kernel stamps on every N-th forward (set before ergo_cb_init)
ergo_kstamp_dsp:    dd 0                ; 1: stamp the drafter's steps instead of the forwards
global ergo_kstamp_dsp
align 8
cb_ks_dsp_args:     times CbFwdArgs_size db 0
                    dd 0
ergo_kstamp_path:   dq 0                ; char*: output file (truncated at init)
cb_ks_fd:           dd -1
                    dd 0
align 8
global ergo_cb_sample_hook
ergo_cb_sample_hook: dq 0               ; eax = fn(rdi = CbFwdArgs*, esi = n_lm, rdx = lm_row_idx)
global ergo_cb_debug_layers
ergo_cb_debug_layers: dd 0              ; bring-up: > 0 = stop after that many layers (x_hidden = residual after layer N-1)
                    dd 0
global cb_df_overlap_fn
cb_df_overlap_fn:   dq 0                ; kept for the serve layer (no drafter: never called)
global cb_df_splits, cb_swa_splits
global ergo_sm_ov, ergo_swa_cap, ergo_swa1_min, ergo_gsp_tgt, ergo_gsp_cap, ergo_ar1_max
global cb_kern_va, cb_kern_count, cb_ws   ; forward bench: kernel hot-swap, buffer census
cb_df_splits:       dd 0                ; Muse env knobs referenced by the serve layer; unused
cb_swa_splits:      dd 0

section .bss
alignb 8
; kstamp state (see cb_kstamp_*)
%define CB_KS_SLOTS     8192            ; = MGPU_STAMP_MAX in kfd_mgpu.asm
%define CB_KS_STEP_REC  64
%define CB_KS_DISP_REC  48
cb_ks_step:         resd 1              ; forward counter
cb_ks_on:           resd 1              ; this forward is stamped
cb_ks_hdr:          resd 8              ; M, n_tiles, n_decode, n_lm, lm_start, step id, -, -
cb_ks_t0:           resq 1              ; host CLOCK_MONOTONIC ns at arm
cb_ks_tps:          resq 1              ; GPU realtime ticks per second (calibrated at init)
cb_ks_ts:           resq 2              ; timespec scratch
alignb 64
cb_ks_buf:          resb (CB_KS_STEP_REC + CB_MAX_GPUS * CB_KS_SLOTS * CB_KS_DISP_REC)
alignb 64
cb_inited:          resd 1
cb_shared_meta:     resq 1          ; 512 KiB coherent GTT
cb_argmax_vals:     resq 1          ; coherent GTT, 2048 f32 per GPU
cb_argmax_ids:      resq 1          ; coherent GTT, 2048 u32 per GPU
alignb 64
cb_kern_va:         resq (CB_MAX_GPUS * CK_COUNT)
cb_sh8_buf:         resq CB_MAX_GPUS    ; --sh8 1: one matrix of MXFP8 weights, then the arrival counters
cb_sh8_cnt:         resq CB_MAX_GPUS    ; --sh8 1, 2: arrival counters of up, then of down
cb_p2p_a:           resq CB_MAX_GPUS ; 64 MiB/GPU P2P slab A (BF16 [M, 8192] AR source)
cb_p2p_b:           resq CB_MAX_GPUS ; 64 MiB/GPU P2P slab B
cb_lamp_rs:         resq CB_MAX_GPUS ; 192 MiB/GPU P2P 3-slot Lamport RS inbox
cb_lamp_ag:         resq CB_MAX_GPUS ; 192 MiB/GPU P2P 3-slot Lamport AG inbox
cb_lamp_rs_slot:    resd 1
cb_lamp_ag_slot:    resd 1
global ergo_lamp_err_va
ergo_lamp_err_va:   resq 1           ; coherent GTT u32: sticky Lamport poll-timeout code (lamp_err.inc), 0 = none
cb_kv_base:         resq CB_MAX_GPUS ; FP8 paged KV pools (K, V planes of 64 layers; see cb_kv_lptr)
alignb 32
cb_kv_lptr:         resq (CB_MAX_GPUS * MS_N_LAYER * 4) ; [gpu][layer] {K plane, V plane, K scales, V scales}
global cb_dq_kv_dev, cb_gw_dev          ; benchmark hooks
cb_dq_kv_dev:       resq CB_MAX_GPUS ; bf16 scratch: K plane, V plane, bt2 (CB_DQ_BYTES; 0 = bf16kv off)
cb_n_pf32_tiles:    resd 1
cb_n_dq:            resd 1           ; > 0: this step's global prefill tiles go through the dequant + bf16kv kernels
cb_dq_pages:        resd 1
cb_gw_dev:          resq CB_MAX_GPUS ; partials of the balanced global attention (CB_GW_BYTES)
cb_gw_on:           resd 1           ; this step's global layers go through the work maps
cb_gl_n:            resd 1           ; workgroups of CB_SM_GL_MAP (0: the decode / verify tiles take k_cb_attn_bf16_q8)
cb_gl_n_mrg:        resd 1           ; entries of CB_SM_GL_MRG
cb_gl_nw:           resd 1           ; waves of a merge workgroup
cb_gw_n_dec:        resd 1           ; workgroups of CB_SM_GW_DEC / CB_SM_GW_PF
cb_gw_n_pf:         resd 1
cb_gw_dec_off:      resd 1           ; CB_SM_ATTN_TILES or CB_SM_ATTN_DEC_TILES
cb_gw_map:          resq 1           ; cb_attn_bf16_disp: this dispatch's map
cb_gw_ka:           resb 112         ; cb_gw_attn: the layer block cb_attn_bf16_disp / cb_kv_dequant_disp read
cb_gw_tns:          resd 1024        ; splits of each tile
cb_attn_blk:        resb 112         ; the layer's attention block in BF16 mode
global cb_prof
cb_prof:            resq 4           ; TSC of this forward: entry, layer loop start, everything enqueued
cb_kv_scale_base:   resq CB_MAX_GPUS ; FP8 KV scale pool
cb_ssq_slot:        resd 1
global ergo_fault_lamp_skip
ergo_fault_lamp_skip: resd 1         ; test only (--fault-lamp-skip N): rank 3 withholds its N-th fused AR (1-based), once
cb_fault_ar_calls:  resd 1
cb_fault_skip_now:  resd 1
cb_4wg_enabled:     resd 1           ; 1 = fused 1-hop AR for M <= 32 (Muse default on TP4)
; Per-step metadata and block tables live in each GPU's VRAM (CPU-visible), not in host memory: kernels read
; them every layer. Metadata is staged in cb_meta_host and written to every GPU's copy each step; block-table
; rows are synced as deltas against cb_bt_*_shadow (what the mirrors hold), for the rows this step reads.
cb_meta_dev:        resq CB_MAX_GPUS     ; VRAM, CB_SM_SIZE each (CB_SM_* layout)
cb_bt_full_dev:     resq CB_MAX_GPUS     ; VRAM mirror of the scheduler's bt_full (same row stride)
cb_bt_swa_dev:      resq CB_MAX_GPUS     ; VRAM mirror of bt_swa
cb_embed_dev:       resq CB_MAX_GPUS     ; VRAM F32 tok_embeddings [vocab, 8192] (0: host gather)
cb_ids_dev:         resq CB_MAX_GPUS     ; CPU-visible VRAM u32[CB_MAX_M]: the step's token ids
cb_bt_need:         resd CB_MAX_REQS     ; this step: pages read per request slot (0 = not in the batch)
cb_bt_sync_blocks:  resq 1               ; 32-byte blocks written to the mirrors (all steps, diagnostics)
alignb 4096
cb_meta_host:       resb CB_SM_SIZE      ; host staging of the CB_SM_* layout
cb_bt_full_shadow:  resb CB_BT_BYTES     ; copy of what every GPU's bt_full mirror holds
cb_bt_swa_shadow:   resb CB_BT_BYTES
cb_max_seq_pos:     resd 1           ; max seq_pos across active attn_tiles
alignb 8
cb_at:              resb CbAt_size   ; cb_disp_ar_tail's arguments
cb_atp:             resb CbAt_size   ; cb_disp_ar1p's in the FFN: its GPU loop also runs the shared expert's all-reduce with cb_at
cb_ar_row0:         resd 1           ; cb_ar_8k_bf16_to_f32 (fused 2-hop): first row of the call (row-chunked AR)
cb_sig_cur:         resd 8           ; per-GPU index into the signal ring
cb_sig_pool:        resq 1           ; amd_signal_t ring: 4 GPUs x CB_SIG_N x 64 B (coherent GTT)
cb_ov_sig:          resq 8           ; this chunk's queue-A signal per GPU
cb_n_pf_tiles:      resd 1           ; > 0: this step's prefill tiles (CB_SM_ATTN_PF_TILES) go to k_cb_gqa_pf
cb_n_dec_tiles:     resd 1           ; with them, the single-tile requests (CB_SM_ATTN_DEC_TILES): decodev / pairv
cb_dec_maxm:        resd 1           ; max rows of those tiles (> 2: pairv)
cb_tile_maxm:       resd 1           ; max rows of the step's tiles (CB_SM_ATTN_TILES)
alignb 64
cb_ws:              resb (CB_MAX_GPUS * CbGpuWs_size)
alignb 64
cb_path_buf:        resb 512
cb_stat_buf:        resb STAT_BUF_SIZE

section .text
global ergo_cb_init
global ergo_cb_forward
global ergo_cb_dflash2_step
global ergo_cb_get_logits
global ergo_cb_get_hidden
global ergo_lamp_err_read
global muse_cb_init
global muse_cb_forward_816b
global muse_cb_dflash2_step

; ============================================================================
; Internal Helpers
; ============================================================================

; cb_get_ws(edi = g) -> rax = CbGpuWs*
cb_get_ws:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    lea     rdx, [cb_ws]
    add     rax, rdx
    ret

; cb_get_kern(edi = g, esi = kid) -> rax = kern_va
cb_get_kern:
    imul    eax, edi, CK_COUNT
    add     eax, esi
    lea     rdx, [cb_kern_va]
    mov     rax, [rdx + rax*8]
    ret

; cb_alloc_ka(edi = g, esi = bytes) -> rax = VRAM kernarg ptr (64B aligned)
cb_alloc_ka:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    lea     r8, [cb_ws + rax]
    mov     rcx, [r8 + CbGpuWs.ka_cursor]
    mov     edx, esi
    add     edx, 63
    and     edx, ~63
    lea     r9, [rcx + rdx]
    cmp     r9, CB_KA_POOL_SZ
    jbe     .ok
    xor     ecx, ecx
    mov     r9d, edx
.ok:
    mov     [r8 + CbGpuWs.ka_cursor], r9
    mov     rax, [r8 + CbGpuWs.kernargs]
    add     rax, rcx
    ret

; cb_reset_ka
cb_reset_ka:
    xor     ecx, ecx
.lp:
    cmp     ecx, [g_n_gpus]
    jge     .done
    imul    rax, rcx, CbGpuWs_size
    mov     qword [cb_ws + rax + CbGpuWs.ka_cursor], 0
    inc     ecx
    jmp     .lp
.done:
    ret

; ergo_cb_get_logits(edi = g) -> rax = F32 logits [n_lm, 65536] of GPU g (0 before init)
; ergo_lamp_err_read -> eax = Lamport poll-timeout code (0 = none). Host read only.
ergo_lamp_err_read:
    mov     rax, [ergo_lamp_err_va]
    test    rax, rax
    jz      .none
    mov     eax, [rax]
    ret
.none:
    xor     eax, eax
    ret

; cb_lamp_err_rc(eax = forward result) -> eax: a non-negative result becomes -71 (ELAMP) when a
; Lamport poll timed out during the step (its output is stale); negative results pass through.
%define ERGO_ELAMP 71
cb_lamp_err_rc:
    test    eax, eax
    js      .ret
    mov     rcx, [ergo_lamp_err_va]
    test    rcx, rcx
    jz      .ret
    cmp     dword [rcx], 0
    je      .ret
    mov     eax, -ERGO_ELAMP
.ret:
    ret

ergo_cb_get_logits:
    xor     eax, eax
    cmp     dword [cb_inited], 0
    je      .r
    call    cb_get_ws
    mov     rax, [rax + CbGpuWs.logits]
.r:
    ret

; ergo_cb_get_hidden(edi = g) -> rax = F32 residual x_hidden [M, 8192] of GPU g (CPU-visible VRAM)
ergo_cb_get_hidden:
    xor     eax, eax
    cmp     dword [cb_inited], 0
    je      .r
    call    cb_get_ws
    mov     rax, [rax + CbGpuWs.x_hidden]
.r:
    ret

; cb_strcat(rdi = dst, rsi = src) -> rax = end
cb_strcat:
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

; cb_open_kern(r12 = name) -> rax = fd or < 0. Tries g_kern_dir/<name>, then build/<name>.
cb_open_kern:
    mov     rsi, [g_kern_dir]
    test    rsi, rsi
    jz      .fallback
    lea     rdi, [cb_path_buf]
    call    cb_strcat
    lea     rcx, [cb_path_buf]
    cmp     rax, rcx
    je      .noslash
    cmp     byte [rax - 1], '/'
    je      .noslash
    mov     byte [rax], '/'
    inc     rax
    mov     byte [rax], 0
.noslash:
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .ret
.fallback:
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
.ret:
    ret

; cb_load_kern_one(edi = kid) -> eax = 0 or -1
cb_load_kern_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=kid, [rsp+8]=file_sz, [rsp+16]=fd

    mov     [rsp + 0], edi
    lea     r8, [cb_kname_tbl]
    mov     r12, [r8 + rdi*8]
    call    cb_open_kern
    test    rax, rax
    jns     .opened

    lea     rdi, [m_cb_kern_err]
    lea     rax, [m_cb_kern_warn]
    cmp     dword [rsp + 0], CK_REQUIRED
    cmovae  rdi, rax
    call    muse_print_str
    mov     rdi, r12
    call    muse_print_str
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    mov     eax, -1
    jmp     .ret

.opened:
    mov     [rsp + 16], rax         ; fd
    mov     rdi, rax
    lea     rsi, [cb_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .err_close
    mov     r13, [cb_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r13, 256
    jb      .err_close
    mov     [rsp + 8], r13

    ; +32 KiB zeroed executable guard (instruction prefetch reads past s_endpgm;
    ; a 4 KiB guard faulted at code + 20 KiB on 12-17, and many images are unpadded)
    lea     r14, [r13 + 32768]
    add     r14, 4095
    and     r14, ~4095
    xor     edi, edi
    mov     rsi, r14
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_close
    mov     r15, rax

    mov     rdi, r15
    add     rdi, r13
    mov     rcx, r14
    sub     rcx, r13
    xor     eax, eax
    rep     stosb

    mov     rbx, r15
    mov     rbp, r13
.rd_lp:
    test    rbp, rbp
    jz      .rd_done
    mov     rdi, [rsp + 16]
    mov     rsi, rbx
    mov     rdx, rbp
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .err_close
    add     rbx, rax
    sub     rbp, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, [rsp + 16]
    mov     eax, SYS_close
    syscall
    mov     rdi, r15
    mov     rsi, r13
    call    kfd_mgpu_set_inst_pref  ; before the copies to the other GPUs
    sfence

    mov     eax, [rsp + 0]
    lea     rdx, [cb_kern_va]
    mov     [rdx + rax*8], r15

    ; Replicate to GPUs 1..n_gpus-1
    mov     ebx, 1
.rep_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ok
    mov     edi, ebx
    mov     rsi, r14
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_oom
    mov     rdi, rax
    mov     rsi, r15
    mov     rcx, r14
    shr     rcx, 3
    rep     movsq
    sfence
    imul    ecx, ebx, CK_COUNT
    add     ecx, [rsp + 0]
    lea     rdx, [cb_kern_va]
    mov     [rdx + rcx*8], rax
    inc     ebx
    jmp     .rep_lp

.ok:
    xor     eax, eax
    jmp     .ret
.err_close:
    mov     rdi, [rsp + 16]
    mov     eax, SYS_close
    syscall
.err_oom:
    mov     eax, -1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; i32 ergo_cb_init(void) -> eax = 0 or < 0 (idempotent)
; ============================================================================

; ============================================================================
; kstamp: sampled per-kernel GPU timing (runtime stamp mode, kfd_mgpu_stamp_*).
; ergo_kstamp_period = N > 0 and ergo_kstamp_path set before ergo_cb_init: every N-th
; ergo_cb_forward arms stamps after validation; after its final successful sync the
; per-dispatch durations of every GPU are appended to the file. Stamping serializes
; each GPU queue (every stamp has the AQL barrier bit), so a stamped step runs slower
; than an unstamped one; durations include the kernel's launch and the stamp's launch.
;
; File (little-endian):
;   header (64 B): 'KSTAMP01', u32 version 1, u32 n_gpus, u64 ticks_per_s, u32 n_kernels,
;     u32 period, u32 step_rec (64), u32 disp_rec (48), 16 B 0
;   n_kernels x 64 B: u32 ck, char name[60] (NUL-terminated, '.bin' kept)
;   per stamped step:
;     step record (64 B): u32 type 1, u32 step, u32 M, u32 n_tiles, u32 n_decode_reqs,
;       u32 n_lm, u32 lm_start_tok, u32 n_gpus, u64 host_ns_arm, u64 host_ns_end,
;       u32 drops, u32 n_disp, u64 0
;     n_disp dispatch records (48 B): u32 type 2, u16 gpu, u16 ck (0xFFFF = not an engine
;       kernel, e.g. the sampler), u32 index, u32 tag (layer << 8 | phase, layer 255 =
;       LM head / sampler), u32 grid_x, u32 block_x, u64 t_start, u64 t_end (GPU realtime
;       ticks: previous stamp, this stamp), u64 kernel descriptor VA
; ============================================================================

; cb_ks_now -> rax = CLOCK_MONOTONIC ns (clobbers rax only)
cb_ks_now:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r11
    mov     eax, 228                ; SYS_clock_gettime
    mov     edi, 1                  ; CLOCK_MONOTONIC
    lea     rsi, [cb_ks_ts]
    syscall
    mov     rax, [cb_ks_ts]
    imul    rax, rax, 1000000000
    add     rax, [cb_ks_ts + 8]
    pop     r11
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; cb_ks_write(rdi = buf, rsi = len): write all to cb_ks_fd (gives up on error)
cb_ks_write:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    mov     edi, [cb_ks_fd]
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, 1                  ; SYS_write
    syscall
    cmp     rax, -4                 ; EINTR
    je      .lp
    test    rax, rax
    jle     .done
    add     rbx, rax
    sub     r12, rax
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

; cb_ks_calib_stamp -> rax = GPU 0 realtime ticks of a fresh arm stamp, or 0 on failure
cb_ks_calib_stamp:
    call    kfd_mgpu_stamp_arm
    test    eax, eax
    js      .fail
    call    kfd_mgpu_stamp_disarm
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .fail
    mov     rax, [g_stamp_vals]
    mov     rax, [rax]              ; GPU 0, slot 0
    ret
.fail:
    call    kfd_mgpu_stamp_disarm
    xor     eax, eax
    ret

; cb_kstamp_init: called at the end of ergo_cb_init. Opens the file, allocates the stamp
; arrays, points the runtime at k_cb_ergo_tstamp, calibrates ticks/s over 200 ms and
; writes the header. On any failure stamping stays off (ergo_kstamp_period = 0).
cb_kstamp_init:
    cmp     dword [ergo_kstamp_period], 0
    je      .ret0
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rdi, [ergo_kstamp_path]
    test    rdi, rdi
    jz      .off
    mov     esi, 0x241              ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 420                ; 0644
    mov     eax, SYS_open
    syscall
    test    eax, eax
    js      .off
    mov     [cb_ks_fd], eax
    call    kfd_mgpu_stamp_init
    test    eax, eax
    js      .off
    xor     ebx, ebx
.k_lp:
    cmp     ebx, [g_n_gpus]
    jge     .calib
    mov     edi, ebx
    mov     esi, CK_ERGO_TSTAMP
    call    cb_get_kern
    mov     rsi, rax
    mov     edi, ebx
    call    kfd_mgpu_stamp_set_kernel
    inc     ebx
    jmp     .k_lp
.calib:
    call    cb_ks_calib_stamp
    test    rax, rax
    jz      .off
    mov     r13, rax                ; t0
    call    cb_ks_now
    mov     r12, rax                ; h0
    sub     rsp, 16
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 200000000
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, 35                 ; SYS_nanosleep
    syscall
    add     rsp, 16
    call    cb_ks_calib_stamp
    test    rax, rax
    jz      .off
    mov     r15, rax                ; t1
    call    cb_ks_now
    mov     r14, rax                ; h1
    mov     rax, r15
    sub     rax, r13
    jbe     .off
    mov     rcx, 1000000000
    mul     rcx                     ; rdx:rax = dticks * 1e9
    mov     rcx, r14
    sub     rcx, r12
    jbe     .off
    div     rcx
    mov     [cb_ks_tps], rax
    ; header
    lea     rdi, [cb_ks_buf]
    mov     ecx, 64 / 8
    xor     eax, eax
    rep     stosq
    lea     rdi, [cb_ks_buf]
    mov     rax, [ks_magic]
    mov     [rdi + 0], rax
    mov     dword [rdi + 8], 1
    mov     eax, [g_n_gpus]
    mov     [rdi + 12], eax
    mov     rax, [cb_ks_tps]
    mov     [rdi + 16], rax
    mov     dword [rdi + 24], CK_COUNT
    mov     eax, [ergo_kstamp_period]
    mov     [rdi + 28], eax
    mov     dword [rdi + 32], CB_KS_STEP_REC
    mov     dword [rdi + 36], CB_KS_DISP_REC
    ; kernel names
    lea     r12, [cb_ks_buf + 64]
    xor     ebx, ebx
.n_lp:
    cmp     ebx, CK_COUNT
    jge     .n_done
    mov     rdi, r12
    mov     ecx, 64 / 8
    xor     eax, eax
    rep     stosq
    mov     [r12], ebx
    lea     rax, [cb_kname_tbl]
    mov     rsi, [rax + rbx*8]
    lea     rdi, [r12 + 4]
    mov     ecx, 59
.c_lp:
    mov     al, [rsi]
    test    al, al
    jz      .c_done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .c_lp
.c_done:
    add     r12, 64
    inc     ebx
    jmp     .n_lp
.n_done:
    lea     rdi, [cb_ks_buf]
    mov     rsi, r12
    sub     rsi, rdi
    call    cb_ks_write
    lea     rdi, [m_ks_on]
    call    muse_print_str
    mov     edi, [ergo_kstamp_period]
    call    muse_print_dec
    lea     rdi, [m_ks_on2]
    call    muse_print_str
    mov     rdi, [cb_ks_tps]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    jmp     .ret
.off:
    mov     dword [ergo_kstamp_period], 0
    lea     rdi, [m_ks_off]
    call    muse_print_str
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret0:
    ret

; cb_kstamp_begin(rdi = CbFwdArgs*, esi = n_lm): on every ergo_kstamp_period-th forward,
; record the batch shape and arm stamps. Preserves every register.
cb_kstamp_begin:
    cmp     dword [ergo_kstamp_dsp], 0
    jne     cb_kstamp_begin_any.ret0
cb_kstamp_begin_any:
    cmp     dword [ergo_kstamp_period], 0
    je      .ret0
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    inc     dword [cb_ks_step]
    mov     eax, [cb_ks_step]
    xor     edx, edx
    div     dword [ergo_kstamp_period]
    test    edx, edx
    jnz     .ret
    mov     eax, [rdi + CbFwdArgs.M]
    mov     [cb_ks_hdr + 0], eax
    mov     eax, [rdi + CbFwdArgs.n_tiles]
    mov     [cb_ks_hdr + 4], eax
    mov     eax, [rdi + CbFwdArgs.n_decode_reqs]
    mov     [cb_ks_hdr + 8], eax
    mov     [cb_ks_hdr + 12], esi
    mov     eax, [rdi + CbFwdArgs.lm_start_tok]
    mov     [cb_ks_hdr + 16], eax
    mov     eax, [cb_ks_step]
    mov     [cb_ks_hdr + 20], eax
    call    cb_ks_now
    mov     [cb_ks_t0], rax
    mov     dword [g_stamp_tag], PH_EMBED
    call    kfd_mgpu_stamp_arm
    test    eax, eax
    js      .ret
    mov     dword [cb_ks_on], 1
.ret:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
.ret0:
    ret

; cb_kstamp_end(eax = forward result): disarm; on eax >= 0 (the final sync succeeded)
; append the step's stamps to the file. Preserves every register.
cb_kstamp_end:
    cmp     dword [cb_ks_on], 0
    je      .ret0
    mov     dword [cb_ks_on], 0
    call    kfd_mgpu_stamp_disarm
    test    eax, eax
    js      .ret0
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15
    call    cb_ks_harvest
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
.ret0:
    ret

; cb_ks_harvest: step record + one record per stamped dispatch of every GPU -> file
cb_ks_harvest:
    lea     r15, [cb_ks_buf + CB_KS_STEP_REC]   ; write cursor
    xor     r13d, r13d                          ; n_disp
    xor     r14d, r14d                          ; drops
    xor     ebx, ebx                            ; gpu
.g_lp:
    cmp     ebx, [g_n_gpus]
    jge     .g_done
    lea     rax, [g_stamp_drops]
    add     r14d, [rax + rbx*4]
    lea     rax, [g_stamp_n]
    mov     r12d, [rax + rbx*4]                 ; n stamps on this GPU
    mov     ecx, 1                              ; k
.k_lp:
    cmp     ecx, r12d
    jge     .g_next
    imul    rsi, rbx, CB_KS_SLOTS
    add     rsi, rcx                            ; slot s
    mov     rdi, rsi
    shl     rdi, 5
    lea     rax, [g_stamp_meta]
    add     rdi, rax                            ; meta
    mov     rax, [g_stamp_vals]
    lea     rsi, [rax + rsi*8]                  ; &vals[s]
    mov     dword [r15 + 0], 2
    mov     [r15 + 4], bx
    mov     [r15 + 8], ecx
    mov     eax, [rdi + 16]
    mov     [r15 + 12], eax                     ; tag
    mov     eax, [rdi + 8]
    mov     [r15 + 16], eax                     ; grid
    mov     eax, [rdi + 12]
    mov     [r15 + 20], eax                     ; block
    mov     rax, [rsi - 8]
    mov     [r15 + 24], rax                     ; t_start = previous stamp
    mov     rax, [rsi]
    mov     [r15 + 32], rax                     ; t_end
    mov     rax, [rdi + 0]
    mov     [r15 + 40], rax                     ; desc VA
    ; ck = index of the desc VA in this GPU's engine kernel table
    mov     word [r15 + 6], 0xFFFF
    imul    r8d, ebx, CK_COUNT
    lea     r9, [cb_kern_va]
    xor     edx, edx
.ck_lp:
    cmp     edx, CK_COUNT
    jge     .ck_done
    lea     r10d, [r8d + edx]
    cmp     rax, [r9 + r10*8]
    je      .ck_hit
    inc     edx
    jmp     .ck_lp
.ck_hit:
    mov     [r15 + 6], dx
    jmp     .ck_out
.ck_done:
    mov     r8d, [dsp_kern_count]               ; the drafter's kernels: 0x8000 + id
    imul    r8d, ebx
    xor     edx, edx
.dk_lp:
    lea     r10d, [r8d + edx]
    cmp     rax, [dsp_kern + r10*8]
    je      .dk_hit
    inc     edx
    cmp     edx, [dsp_kern_count]
    jb      .dk_lp
    jmp     .ck_out
.dk_hit:
    or      edx, 0x8000
    mov     [r15 + 6], dx
.ck_out:
    add     r15, CB_KS_DISP_REC
    inc     r13d
    inc     ecx
    jmp     .k_lp
.g_next:
    inc     ebx
    jmp     .g_lp
.g_done:
    lea     rdi, [cb_ks_buf]
    mov     dword [rdi + 0], 1
    mov     eax, [cb_ks_hdr + 20]
    mov     [rdi + 4], eax                      ; step
    mov     eax, [cb_ks_hdr + 0]
    mov     [rdi + 8], eax                      ; M
    mov     eax, [cb_ks_hdr + 4]
    mov     [rdi + 12], eax                     ; n_tiles
    mov     eax, [cb_ks_hdr + 8]
    mov     [rdi + 16], eax                     ; n_decode_reqs
    mov     eax, [cb_ks_hdr + 12]
    mov     [rdi + 20], eax                     ; n_lm
    mov     eax, [cb_ks_hdr + 16]
    mov     [rdi + 24], eax                     ; lm_start_tok
    mov     eax, [g_n_gpus]
    mov     [rdi + 28], eax
    mov     rax, [cb_ks_t0]
    mov     [rdi + 32], rax
    call    cb_ks_now
    lea     rdi, [cb_ks_buf]
    mov     [rdi + 40], rax
    mov     [rdi + 48], r14d                    ; drops
    mov     [rdi + 52], r13d                    ; n_disp
    mov     qword [rdi + 56], 0
    mov     rsi, r15
    sub     rsi, rdi
    call    cb_ks_write
    ret

ergo_cb_init:
muse_cb_init:
    cmp     dword [cb_inited], 0
    je      .do_init
    xor     eax, eax
    ret
.do_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     dword [cb_4wg_enabled], 1
    mov     dword [cb_ssq_slot], 0
    mov     dword [cb_lamp_rs_slot], 0
    mov     dword [cb_lamp_ag_slot], 0

    ; 1. Load all kernels
    xor     ebx, ebx
.ld_k:
    cmp     ebx, CK_REQUIRED
    jge     .ld_opt
    mov     edi, ebx
    call    cb_load_kern_one
    test    eax, eax
    js      .fail
    inc     ebx
    jmp     .ld_k
.ld_opt:
    cmp     dword [ergo_lm_dense], 0
    je      .alloc_shared
    mov     edi, ebx
    call    cb_load_kern_one
    test    eax, eax
    js      .no_lm_dense
    inc     ebx
    cmp     ebx, CK_MONO            ; the monokernel's images: cb_mono_init
    jb      .ld_opt
    jmp     .alloc_shared
.no_lm_dense:
    mov     dword [ergo_lm_dense], 0

.alloc_shared:
    ; 2. Coherent GTT: argmax vals+ids (2 x 64 KiB), shared meta (512 KiB)
    mov     rdi, 131072
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_argmax_vals], rax
    add     rax, 65536
    mov     [cb_argmax_ids], rax

    mov     rdi, CB_SM_SIZE
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_shared_meta], rax

    ; Per-GPU VRAM (CPU-visible): step metadata + block-table mirrors, zeroed to match the zero shadow
    push    rbx
    xor     ebx, ebx
.dm_g:
    cmp     ebx, [g_n_gpus]
    jge     .dm_done
    mov     edi, ebx
    mov     rsi, CB_SM_SIZE
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .dm_oom
    mov     [cb_meta_dev + rbx*8], rax
    mov     edi, ebx
    mov     rsi, CB_BT_BYTES + 4096 ; k_cb_attn_gl_bf16_ergo's scalar loads may read past a row
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .dm_oom
    mov     [cb_bt_full_dev + rbx*8], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, CB_BT_BYTES / 8
    rep     stosq
    mov     edi, ebx
    mov     rsi, CB_BT_BYTES
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .dm_oom
    mov     [cb_bt_swa_dev + rbx*8], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, CB_BT_BYTES / 8
    rep     stosq
    ; F32 embedding table in VRAM (+ the ids buffer); any failure keeps the host gather
    mov     qword [cb_embed_dev + rbx*8], 0
    cmp     dword [ergo_embed_gpu], 0
    je      .dm_next
    cmp     qword [g_ergo_embed_host], 0
    je      .dm_next
    mov     edi, ebx
    mov     rsi, (CB_MAX_M * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .dm_next
    mov     [cb_ids_dev + rbx*8], rax
    mov     edi, ebx
    mov     rsi, (MS_VOCAB * MS_HIDDEN * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .dm_next
    mov     [cb_embed_dev + rbx*8], rax
    mov     rdi, rax
    mov     rsi, [g_ergo_embed_host]
    mov     rcx, (MS_VOCAB * MS_HIDDEN * 4 / 8)
    rep     movsq
.dm_next:
    inc     ebx
    jmp     .dm_g
.dm_oom:
    pop     rbx
    jmp     .fail_oom
.dm_done:
    pop     rbx
    sfence

    ; Sticky Lamport poll-timeout word (lamp_err.inc): one u32 in coherent GTT, all GPUs
    ; store / read it at system scope; only a process restart clears it.
    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     dword [rax], 0
    sfence
    mov     [ergo_lamp_err_va], rax
    ; amd_signal_t ring for the cross-queue AR overlap (--ar-ov)
    mov     rdi, (4 * CB_SIG_N * 64)
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_sig_pool], rax

    ; 3. Per-GPU P2P slabs + Lamport inboxes + paged FP8 KV pool + workspace + kernargs
    xor     ebx, ebx
.gpu_lp:
    cmp     ebx, [g_n_gpus]
    jge     .init_ok

    mov     edi, ebx
    mov     rsi, (64 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_p2p_a]
    mov     [rdx + rbx*8], rax

    mov     edi, ebx
    mov     rsi, (64 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_p2p_b]
    mov     [rdx + rbx*8], rax

    ; 3-slot Lamport RS & AG inboxes (192 MiB each, 0x8000 BF16 sentinel)
    mov     edi, ebx
    mov     rsi, (192 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_lamp_rs]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rax, 0x8000800080008000
    mov     rcx, (192 * 1024 * 1024) / 8
    rep     stosq

    mov     edi, ebx
    mov     rsi, (192 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_lamp_ag]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rax, 0x8000800080008000
    mov     rcx, (192 * 1024 * 1024) / 8
    rep     stosq
    sfence

    ; KV data, then the FP8 scales (see CB_KV_FULL_PAGES)
    mov     edi, ebx
    mov     rsi, CB_KV_DATA_B
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_kv_base]
    mov     [rdx + rbx*8], rax

    mov     edi, ebx
    mov     rsi, CB_KV_SCALE_B
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_kv_scale_base]
    mov     [rdx + rbx*8], rax
    ; plane addresses of every layer
    mov     rdx, rax                ; scale cursor
    lea     rcx, [cb_kv_base]
    mov     rcx, [rcx + rbx*8]      ; data cursor
    mov     eax, ebx
    imul    eax, eax, (MS_N_LAYER * 32)
    lea     rdi, [cb_kv_lptr]
    add     rdi, rax
    xor     eax, eax                ; il
.kv_lp:
    mov     r8, CB_KV_SWA_PLANE_B
    mov     r9d, CB_KV_SWA_SC_PLANE_B
    lea     esi, [rax + 1]
    test    esi, 3                  ; ErgoLayer.is_full_attn = (il + 1) % 4 == 0 (safetensors_ergo.asm)
    jnz     .kv_lp_sz
    mov     r8, CB_KV_FULL_PLANE_B
    mov     r9d, CB_KV_FULL_SC_PLANE_B
.kv_lp_sz:
    mov     [rdi + 0], rcx
    add     rcx, r8
    mov     [rdi + 8], rcx
    add     rcx, r8
    mov     [rdi + 16], rdx
    add     rdx, r9
    mov     [rdi + 24], rdx
    add     rdx, r9
    test    r9d, r9d
    jnz     .kv_lp_sc
    mov     qword [rdi + 16], 0     ; sliding-window layer: BF16 pool, null scale pool selects the BF16 KV kernels
    mov     qword [rdi + 24], 0
.kv_lp_sc:
    add     rdi, 32
    inc     eax
    cmp     eax, MS_N_LAYER
    jb      .kv_lp

    ; bf16 scratch of the global prefill attention (k_cb_kv_dequant_bf16_ergo -> k_cb_attn_bf16kv_q32_ergo)
    lea     rdx, [cb_dq_kv_dev]
    mov     qword [rdx + rbx*8], 0
    cmp     dword [ergo_attn_bf16], 0
    je      .dq_alloc_done
    cmp     dword [ergo_attn_bf16kv], 0
    je      .dq_alloc_done
    mov     edi, ebx
    mov     rsi, CB_DQ_BYTES
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_dq_kv_dev]
    mov     [rdx + rbx*8], rax
.dq_alloc_done:
    mov     edi, ebx
    mov     rsi, CB_GW_BYTES
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_gw_dev]
    mov     [rdx + rbx*8], rax

    ; Workspace slab (CPU-visible: the host writes embedding rows into x_hidden)
    mov     edi, ebx
    mov     rsi, CB_WS_SLAB_B
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     r12, rax

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    %macro CB_SLICE 2
        mov     [rbp + CbGpuWs.%1], r12
        add     r12, (%2)
    %endmacro
    ; M = 4096 (CB_MAX_M), CB_MAX_TILES = 2112 (33,792 tile rows)
    CB_SLICE x_hidden,       (128 * 1024 * 1024)
    CB_SLICE x_norm,         (128 * 1024 * 1024)
    CB_SLICE x_bf16,         ( 64 * 1024 * 1024)
    CB_SLICE qkv_out,        ( 40 * 1024 * 1024)
    CB_SLICE q_rot,          ( 32 * 1024 * 1024)
    CB_SLICE attn_out_bf16,  ( 16 * 1024 * 1024)
    CB_SLICE br_f32,         (128 * 1024 * 1024)
    CB_SLICE sh_f32,         (128 * 1024 * 1024)
    CB_SLICE router_logits,  (  4 * 1024 * 1024)
    CB_SLICE topk_ids,       (128 * 1024)
    CB_SLICE topk_weights,   (128 * 1024)
    CB_SLICE moe_pre_q4,     ( 32 * 1024 * 1024)    ; TEP4 MXFP8: 4096 x 8192
    CB_SLICE moe_pre_sc,     (  1 * 1024 * 1024)
    CB_SLICE tile_local_e,   ( 16 * 1024)
    CB_SLICE tile_tok_ids,   (256 * 1024)
    CB_SLICE tok_tile_slot,  (128 * 1024)
    CB_SLICE meta,           (  4 * 1024)
    CB_SLICE tile_mid_q4,    (152 * 1024 * 1024)    ; TEP4 MXFP8: <= 38912 rows x 4096 (BM 64 at M 4096: 8M + 64*63 = 36800)
    CB_SLICE tile_mid_sc,    (  6 * 1024 * 1024)
    CB_SLICE tile_dn_f32,    (1056 * 1024 * 1024)
    CB_SLICE ffn_mid,        (128 * 1024 * 1024)
    CB_SLICE ffn_mid_bf16,   ( 64 * 1024 * 1024)
    CB_SLICE logits,         (512 * 1024 * 1024)
    CB_SLICE sk_partials,    (640 * 1024 * 1024)
    CB_SLICE sk_tile_done,   ( 64 * 1024)
    CB_SLICE ssq_scratch,    (  8 * 1024)
    CB_SLICE moe_flags,      (CB_MOE_FLAGS * 4)
    CB_SLICE qkv_cnt,        (  4 * 1024)
    CB_SLICE swf_cnt,        (  8 * 1024)
    CB_SLICE qkt_cnt,        ( 64 * 1024)
    %unmacro CB_SLICE 2

    ; Zero self-resetting sk_tile_done[16384] once at init (CPU-mapped VRAM)
    mov     rdi, [rbp + CbGpuWs.sk_tile_done]
    xor     eax, eax
    mov     ecx, (64 * 1024 / 8)
    rep stosq

    mov     rdi, [rbp + CbGpuWs.qkv_cnt]
    mov     ecx, (4 * 1024 / 8)
    rep stosq
    mov     rdi, [rbp + CbGpuWs.swf_cnt]
    mov     ecx, (8 * 1024 / 8)
    rep stosq
    mov     rdi, [rbp + CbGpuWs.qkt_cnt]
    mov     ecx, (64 * 1024 / 8)
    rep stosq

    ; ssq_scratch[2048] = 0x80000000 (-0.0f sentinel of the fused 1-hop AR kernels)
    mov     rdi, [rbp + CbGpuWs.ssq_scratch]
    mov     eax, 0x80000000
    mov     ecx, (8 * 1024 / 4)
    rep stosd

    ; moe_flags = 0: epochs start at 1
    mov     rdi, [rbp + CbGpuWs.moe_flags]
    xor     eax, eax
    mov     ecx, CB_MOE_FLAGS
    rep stosd

    ; Fused router scratch, all 0xFF (the kernel's "not written yet"; it cleans up after itself)
    cmp     dword [ergo_router_fused], 0
    je      .rf_alloc_done
    mov     edi, ebx
    mov     rsi, CB_RF_BYTES
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     [rbp + CbGpuWs.rf_cur], rax
    mov     rdi, rax
    add     rax, CB_RF_PART_B
    mov     [rbp + CbGpuWs.rf_old], rax
    add     rax, CB_RF_PART_B
    mov     [rbp + CbGpuWs.rf_mail], rax
    mov     qword [rbp + CbGpuWs.rf_rows], 0
    mov     rax, -1
    mov     ecx, (CB_RF_BYTES / 8)
    rep stosq
.rf_alloc_done:
    mov     qword [rbp + CbGpuWs.rb_cur], 0
    cmp     dword [ergo_router_big], 0      ; the same for k_cb_router_big_ergo
    je      .rb_alloc_done
    mov     edi, ebx
    mov     rsi, 2 * CB_RB_SCR_B
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     [rbp + CbGpuWs.rb_cur], rax
    mov     rdi, rax
    add     rax, CB_RB_SCR_B
    mov     [rbp + CbGpuWs.rb_old], rax
    mov     qword [rbp + CbGpuWs.rb_rows], 0
    mov     rax, -1
    mov     ecx, (2 * CB_RB_SCR_B / 8)
    rep stosq
.rb_alloc_done:

    ; Local VRAM kernarg ring
    mov     edi, ebx
    mov     rsi, CB_KA_POOL_SZ
    mov     edx, KFD_ALLOC_KERNARG          ; executable: kernels may preload kernargs
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     [rbp + CbGpuWs.kernargs], rax
    mov     qword [rbp + CbGpuWs.ka_cursor], 0

    inc     ebx
    jmp     .gpu_lp

.init_ok:
    call    cb_sh8_init
    test    eax, eax
    js      .fail
    call    cb_kstamp_init          ; no-op unless ergo_kstamp_period > 0
    cmp     dword [ergo_mono], 0
    je      .no_mono
    call    cb_mono_init            ; (else on the first step that wants it)
.no_mono:
    mov     dword [cb_inited], 1
    lea     rdi, [m_cb_init_ok]
    call    muse_print_str
    xor     eax, eax
    jmp     .ret

.fail_oom:
    mov     eax, -12
.fail:
    push    rax
    lea     rdi, [m_cb_init_err]
    call    muse_print_str
    pop     rax
    push    rax
    mov     rdi, rax
    neg     rdi
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    pop     rax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ============================================================================
; Compact Dispatch Helpers for BF16 GEMM (sk=1), RMSNorm, and 8-GPU Argmax
; ============================================================================

; cb_disp_gemm_bf16(edi=g, rsi=C_out, rdx=A_bf16, rcx=B_bf16, r8d=M, r9d=N, [rsp+8]=K)
cb_disp_gemm_bf16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     ebx, edi                ; g
    mov     r12, rsi                ; C_out
    mov     r13, rdx                ; A_bf16
    mov     r14, rcx                ; B_bf16
    mov     [rsp + 0], r8d          ; M
    mov     [rsp + 4], r9d          ; N
    mov     eax, [rsp + 24 + 40 + 8] ; K (5 pushes=40, sub=24, ret=8)
    mov     [rsp + 8], eax

    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_N128
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     edx, [rsp + 4]
    mov     [rax + 0x1C], edx       ; N
    mov     r8d, [rsp + 8]
    mov     [rax + 0x20], r8d       ; K
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     qword [rax + 0x28], 0

    ; grid_x = ((M+15)>>4) * ((N+127)>>7) * 128
    add     ecx, 15
    shr     ecx, 4
    add     edx, 127
    shr     edx, 7
    imul    ecx, edx
    shl     ecx, 7
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; High-BW Dense BF16 TDM GEMM (M_TILE=32, N_TILE=128, dynamic Split-K, opt BF16)
; cb_disp_gemm_bf16_opt(edi=g, rsi=C_out, rdx=A_bf16, rcx=B_bf16,
; r8d=M, r9d=N, [rsp+8]=K, [rsp+16]=out_bf16)
; ============================================================================
cb_disp_gemm_bf16_opt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    ; [rsp+0]=M, [rsp+4]=N, [rsp+8]=K, [rsp+12]=out_bf16, [rsp+16]=sk, [rsp+20]=base_wgs
    mov     ebx, edi                ; g
    mov     r12, rsi                ; C_out
    mov     r13, rdx                ; A_bf16
    mov     r14, rcx                ; B_bf16
    mov     [rsp + 0], r8d          ; M
    mov     [rsp + 4], r9d          ; N
    ; 6 pushes = 48, sub 32 = 80, ret = 8 -> arg7 at [rsp+88], arg8 at [rsp+96]
    mov     eax, [rsp + 88]
    mov     [rsp + 8], eax          ; K
    mov     eax, [rsp + 96]
    mov     [rsp + 12], eax         ; out_bf16 (0=F32, 1=BF16)

    ; the shape identifies an LM head: no other GEMM has N = MS_VOCAB_PER_GPU. Up to 16 rows keep the
    ; 16-row tiles.
    cmp     dword [ergo_lm_dense], 0
    je      .not_lm
    cmp     dword [rsp + 0], 16
    jbe     .not_lm
    test    eax, eax
    jnz     .not_lm
    cmp     dword [rsp + 4], MS_VOCAB_PER_GPU
    jne     .not_lm
    cmp     dword [rsp + 8], MS_HIDDEN
    jne     .not_lm
    cmp     dword [rsp + 0], LM_M96_ROWS
    ja      .lm_dense
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rbp, rax
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], rcx       ; M
    mov     edi, ebx
    cmp     ecx, LM_M48_ROWS
    ja      .lm_m96
    mov     esi, CK_LM_M48
    call    cb_get_kern
    mov     ecx, LM_M48_GRID
    mov     r8d, LM_M48_BLOCK
    mov     r9d, LM_M48_LDS
    jmp     .lm_enq
.lm_m96:
    mov     esi, CK_LM_M96
    call    cb_get_kern
    mov     ecx, LM_M96_GRID
    mov     r8d, LM_M96_BLOCK
    mov     r9d, LM_M96_LDS
.lm_enq:
    mov     rsi, rax
    mov     edi, ebx
    mov     rdx, rbp
    call    kfd_mgpu_enqueue
    jmp     .opt_done
.lm_dense:
    mov     edi, ebx
    mov     esi, ERGO_DENSE_LMHEAD_KARG_SIZE
    call    cb_alloc_ka
    mov     rbp, rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, ERGO_DENSE_LMHEAD_KARG_SIZE / 8
    rep     stosq                   ; the image has no use for the pointers left null
    mov     [rbp + ERGO_DENSE_LMHEAD_KA_Y], r12
    mov     [rbp + ERGO_DENSE_LMHEAD_KA_X], r13
    mov     [rbp + ERGO_DENSE_LMHEAD_KA_W], r14
    mov     ecx, [rsp + 0]
    mov     [rbp + ERGO_DENSE_LMHEAD_KA_M], ecx
    mov     [rbp + ERGO_DENSE_LMHEAD_KA_ROWS_PER_RANK], ecx
    add     ecx, 127
    shr     ecx, 7                  ; 128-row tiles, each MS_VOCAB_PER_GPU / 128 workgroups
    imul    r15d, ecx, (MS_VOCAB_PER_GPU / 128) * ERGO_DENSE_LMHEAD_BLOCK_X
    mov     edi, ebx
    mov     esi, CK_LM_DENSE
    call    cb_get_kern
    mov     rsi, rax
    mov     edi, ebx
    mov     rdx, rbp
    mov     ecx, r15d
    mov     r8d, ERGO_DENSE_LMHEAD_BLOCK_X
    mov     r9d, ERGO_DENSE_LMHEAD_LDS
    call    kfd_mgpu_enqueue
    jmp     .opt_done
.not_lm:

    ; Select M_TILE=64, N_TILE=64 (CK_GEMM_BF16_M64_N64, 27 KiB LDS -> 2 WGs/CU!) for ALL M >= 48!
    ; At M=512: qkvg (N=2304) gets 288 WGs at sk=1 (ZERO k_cb_reduce_splitk!),
    ; B_rtr (N=768) gets 192 WGs at sk=2 (2x less Split-K traffic!).
    ; M_TILE=32, N_TILE=128 (CK_GEMM_BF16_M32) when M >= 24, else M_TILE=16.
    ; [rsp+24] = tile_mode (0=M16_N128, 1=M32, 2=M64_N128, 3=M64_N64, 4=M64_N64_AB, 5=M16_N64_AB)
    mov     ecx, [rsp + 0]
%ifdef MS_SPX_TP4
    ; Empirically optimal 256-CU gfx1250 SPX BF16 tile selection (cold HBM4 rotating B pool):
    ; - M <= 16 (or rtr_pexp N<=1280 & M<=64) with N%64==0: M16_N64_AB (96 VGPRs, 34.5 KiB LDS, f=0/1!)
    ; - M >= 17 with N%64==0 & K>=128 & (out_bf16==0 || (M<=192 && N==8192)): M64_N64_AB (sk>=2 when out_bf16=1!)
    ; - Fallback (e.g. N%64!=0 LM head): M16_N128 / M64_N128 / M64_N64
    test    dword [rsp + 4], 63
    jnz     .tp4_non_ab
    cmp     ecx, 17
    jl      .use_m16_ab
    cmp     dword [rsp + 4], 1280
    ja      .tp4_chk_m64_ab
    cmp     ecx, 64
    jbe     .use_m16_ab
.tp4_chk_m64_ab:
    cmp     dword [rsp + 8], 128
    jb      .tp4_non_ab
    cmp     dword [rsp + 12], 0
    je      .use_m64_ab
    cmp     ecx, 192
    ja      .tp4_non_ab
    cmp     dword [rsp + 4], 8192
    je      .use_m64_ab
.tp4_non_ab:
    cmp     ecx, 17
    jl      .use_m16
    cmp     dword [rsp + 4], 8192
    jae     .use_m64_n128
    cmp     dword [rsp + 4], 2048
    jne     .use_m64_n64
    cmp     ecx, 256
    jae     .use_m64_n128
    jmp     .use_m64_n64
.use_m16_ab:
    mov     dword [rsp + 24], 5
    add     ecx, 15
    shr     ecx, 4                  ; m_tiles = (M + 15) >> 4
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
.use_m64_ab:
    mov     dword [rsp + 24], 4
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
%else
    cmp     ecx, 48
    jl      .chk_m32
    jmp     .use_m64_n64
%endif
.use_m64_n128:
    mov     dword [rsp + 24], 2
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    jmp     .mtiles_n128
.use_m64_n64:
    mov     dword [rsp + 24], 3
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
.chk_m32:
    cmp     ecx, 24
    jl      .use_m16
    mov     dword [rsp + 24], 1
    add     ecx, 31
    shr     ecx, 5                  ; m_tiles = (M + 31) >> 5
    jmp     .mtiles_n128
.use_m16:
    mov     dword [rsp + 24], 0
    add     ecx, 15
    shr     ecx, 4                  ; m_tiles = (M + 15) >> 4
.mtiles_n128:
    mov     edx, [rsp + 4]
    add     edx, 127
    shr     edx, 7
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
.wgs_ready:

    ; Dynamic split_k selection: target >= 160 WGs when tile_mode == 2 && K >= 4096,
    ; else target >= 96 WGs across 96 CUs.
    mov     r15d, 1                 ; sk = 1
    ; Check (M * N) % 256 == 0 (required by k_cb_reduce_splitk)
    mov     eax, [rsp + 0]
    imul    eax, [rsp + 4]
    test    eax, 255
    jnz     .sk_chosen
    mov     ebp, eax                ; ebp = total_elems = M * N
%ifdef MS_SPX_TP4
    ; Cold HBM4 optimal target on 256-CU gfx1250 SPX: target >= 512 WGs (capped at sk <= 8)
    ; Saturates all 256 CUs at M=8..256 (4.1x faster cold qkvg, 2.5x o_proj/rtr_pexp!)
    ; while large-M (M>=512) naturally stays sk=1 with zero reduce overhead!
    mov     r10d, 512
%else
    mov     r10d, 96
    cmp     dword [rsp + 24], 2
    jb      .sk_try
    cmp     dword [rsp + 8], 4096
    jb      .sk_try
    mov     r10d, 192
%endif
.sk_try:
    mov     eax, ecx
    imul    eax, r15d
    cmp     eax, r10d
    jge     .sk_chosen
%ifdef MS_SPX_TP4
    cmp     r15d, 8
    jl      .sk_cap_ok
    cmp     r15d, 16
    jge     .sk_chosen
    ; Allow sk=16 for M16_AB_SK when base_wgs*sk < 256 (e.g. rtr_preexp N=1280 M<=16 -> 320 WGs)
    cmp     dword [rsp + 24], 5
    jne     .sk_chosen
    cmp     eax, 256
    jge     .sk_chosen
.sk_cap_ok:
%else
    cmp     r15d, 16
    jge     .sk_chosen
%endif
    ; Check K % (64 * sk * 2) == 0 (and K >= 128 * (2 * sk) for M64_N64_AB & M16_N64_AB_SK)
    mov     edx, r15d
    shl     edx, 7                  ; 128 * sk = 64 * (2 * sk)
    dec     edx
    test    [rsp + 8], edx
    jnz     .sk_chosen
    cmp     dword [rsp + 24], 4
    jb      .sk_ab_ok
    mov     edx, r15d
    shl     edx, 8                  ; 256 * sk = 128 * (2 * sk)
    cmp     [rsp + 8], edx
    jb      .sk_chosen
.sk_ab_ok:
    ; Check total_elems * (2 * sk) * 4 <= sk_partials budget (48 MiB TP4 / 32 MiB TP8)
    mov     eax, ebp
    imul    eax, r15d
    shl     eax, 3                  ; total_elems * (2 * sk) * 4
%ifdef MS_SPX_TP4
    cmp     eax, (96 * 1024 * 1024)
%else
    cmp     eax, (32 * 1024 * 1024)
%endif
    ja      .sk_chosen
    shl     r15d, 1
    jmp     .sk_try
.sk_chosen:
    mov     [rsp + 16], r15d        ; sk

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax                ; rbp = CbGpuWs*

    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_N128
    cmp     dword [rsp + 24], 0
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M32
    cmp     dword [rsp + 24], 1
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64
    cmp     dword [rsp + 24], 2
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64_N64
%ifdef MS_SPX_TP4
    cmp     dword [rsp + 24], 3
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64_AB
    cmp     dword [rsp + 24], 4
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M16_AB
    cmp     dword [rsp + 16], 1
    jle     .got_kid
    ; Single-pass self-reducing atomic Split-K (eliminates k_cb_reduce_splitk + AQL barrier)
    mov     esi, CK_GEMM_BF16_M16_AB_SK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     [rax + 0x00], r12       ; final C_out
    mov     [rax + 0x08], r13       ; A
    mov     [rax + 0x10], r14       ; B
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16
    mov     dword [rax + 0x2C], 0
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x30], rdx       ; sk_partials
    mov     rdx, [rbp + CbGpuWs.sk_tile_done]
    mov     [rax + 0x38], rdx       ; tile_done (self-resetting)

    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
    shl     ecx, 5                  ; base_wgs * sk * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 34560
    call    kfd_mgpu_enqueue
    jmp     .opt_done
%else
    ; A2 and B4 produce F32. The AB kernel uses the same tile and split-K
    ; partition, with one wave per tile and three pairs of LDS panels.
    cmp     dword [rsp + 12], 0
    jne     .got_kid
    cmp     dword [rsp + 8], MS_HIDDEN
    jne     .got_kid
    cmp     dword [rsp + 4], (2 * MS_Q_DIM_PER_GPU + 2 * MS_KV_DIM_PER_GPU)
    je      .use_ab
    cmp     dword [rsp + 4], (256 + MS_PRE_EXP_PER_GPU)
    jne     .got_kid
.use_ab:
    mov     dword [rsp + 24], 4
    mov     esi, CK_GEMM_BF16_M64_AB
%endif
.got_kid:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    ; Determine C_out and flags:
    ; If sk == 1 && use_m32 == 1: write directly to C_out with flags = out_bf16 (ZERO k_f32_to_bf16!)
    ; Else if sk == 1 && out_bf16 == 0: write directly to C_out with flags = 0
    ; Else: write F32 partials to ws.sk_partials with flags = 0
    cmp     dword [rsp + 16], 1
    jne     .use_partials
    cmp     dword [rsp + 24], 0
    jne     .direct_m32
    cmp     dword [rsp + 12], 0
    jne     .use_partials
    mov     [rax + 0x00], r12
    mov     qword [rax + 0x28], 0
    jmp     .ka_rest
.direct_m32:
    mov     [rax + 0x00], r12
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16 (0=F32, 1=BF16)
    mov     dword [rax + 0x2C], 0
    jmp     .ka_rest
.use_partials:
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x28], 0
.ka_rest:
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k

    ; grid_x = base_wgs * sk * block_x (32 for AB, 64 for M64_N64, 128 otherwise)
    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
    cmp     dword [rsp + 24], 5
    je      .enq_m16_ab
    cmp     dword [rsp + 24], 4
    je      .enq_ab
    cmp     dword [rsp + 24], 3
    je      .enq_n64
    ja      .enq_ab
    shl     ecx, 7
    mov     r8d, 128
    mov     r9d, 55296
    jmp     .enq_do
.enq_m16_ab:
    shl     ecx, 5
    mov     r8d, 32
    mov     r9d, 34560
    jmp     .enq_do
.enq_ab:
    shl     ecx, 5
    mov     r8d, 32
    mov     r9d, 55296
    jmp     .enq_do
.enq_n64:
    shl     ecx, 6
    mov     r8d, 64
    mov     r9d, 27648
.enq_do:
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    call    kfd_mgpu_enqueue

    ; If sk > 1: dispatch k_cb_reduce_splitk (ws.sk_partials -> C_out, out_bf16)
    cmp     dword [rsp + 16], 1
    jg      .do_reduce_sk
    ; If use_m32 == 1: BF16 output already written directly by k_cb_gemm_bf16_m32_n128_tdm!
    cmp     dword [rsp + 24], 0
    jne     .opt_done
    ; If sk == 1 && out_bf16 == 1 && use_m32 == 0: dispatch k_f32_to_bf16
    cmp     dword [rsp + 12], 0
    je      .opt_done

    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    call    cb_get_kern
    mov     r15, rax
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 0]
    imul    ecx, [rsp + 4]
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0
    shr     ecx, 1
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    jmp     .opt_done

.do_reduce_sk:

    mov     edi, ebx
    mov     esi, CK_REDUCE_SPLITK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12       ; out_ptr
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx       ; partials_ptr
    mov     ecx, [rsp + 0]
    imul    ecx, [rsp + 4]          ; total_elems = M * N
    mov     [rax + 0x10], ecx
    mov     edx, [rsp + 16]
    mov     [rax + 0x14], edx       ; split_k
    mov     edx, [rsp + 12]
    mov     [rax + 0x18], edx       ; out_bf16
    mov     dword [rax + 0x1C], 0

    ; grid_x = ((total_elems + 255) >> 8) * 64 = (total_elems >> 8) << 6
    add     ecx, 255
    shr     ecx, 8
    shl     ecx, 6
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.opt_done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret



; ============================================================================
; Zero-Barrier Lamport BF16 Packed XGMI Collectives + Fused Epilogues!
; Eliminates ALL 372 cb_xgmi_barrier calls/step (0 barriers/layer!)
; 3-slot rotating P2P inbox ring with immediate self-clear -> 100% safe for
; variable M (1..1024) and 100% deadlock-free!
; ============================================================================

; cb_next_rs_slot -> eax = slot << 26 (TP4: 64 MiB/slot) | slot << 25 (TP8: 32 MiB/slot)
cb_next_rs_slot:
    mov     eax, [cb_lamp_rs_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .ok
    xor     ecx, ecx
.ok:
    mov     [cb_lamp_rs_slot], ecx
%ifdef MS_SPX_TP4
    shl     eax, 26
%else
    shl     eax, 25
%endif
    ret

; cb_next_ag_slot -> eax = slot << 26 (TP4: 64 MiB/slot) | slot << 25 (TP8: 32 MiB/slot)
cb_next_ag_slot:
    mov     eax, [cb_lamp_ag_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .ok
    xor     ecx, ecx
.ok:
    mov     [cb_lamp_ag_slot], ecx
%ifdef MS_SPX_TP4
    shl     eax, 26
%else
    shl     eax, 25
%endif
    ret

; cb_next_ssq_slot -> eax = cur_ssq_off (slot*2048), edx = clr_ssq_off (((slot+2)%3)*2048)
cb_next_ssq_slot:
    mov     eax, [cb_ssq_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .s_ok
    xor     ecx, ecx
.s_ok:
    mov     [cb_ssq_slot], ecx
    lea     edx, [eax + 2]
    cmp     edx, 3
    jb      .c_ok
    sub     edx, 3
.c_ok:
    shl     eax, 11                 ; * 2048
    shl     edx, 11                 ; * 2048
    ret

; cb_lamp_rs_push_ag(edi = M, esi = col_shift, edx = rs_slot_off, ecx = ag_slot_off)
; Stage 1: k_cb_lamp_push_rs_bf16 (non-blocking 7-peer push)
; Stage 2: k_cb_lamp_rs_push_ag_bf16 (poll RS + det 0..7 reduce -> local p2p_b + 7-peer AG push + clear RS)
cb_lamp_rs_push_ag:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; col_shift
    mov     [rsp + 0], edx          ; rs_slot_off
    mov     [rsp + 4], ecx          ; ag_slot_off

    ; Stage 1: Push local cb_p2p_a[g] slices -> peers' cb_lamp_rs[p]
    xor     ebx, ebx
.push_lp:
    cmp     ebx, [g_n_gpus]
    jge     .rs_stage
    mov     edi, ebx
    mov     esi, CK_LAMP_PUSH_RS
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp1:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp1
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     [rax + 0x50], r13d
    mov     edx, [rsp + 0]
    mov     [rax + 0x54], edx
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    test    r13d, r13d
    jz      .p_sh0
    shl     ecx, 1
.p_sh0:
%ifdef MS_SPX_TP4
    shl     ecx, 7
%else
    shl     ecx, 6
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    inc     ebx
    jmp     .push_lp

.rs_stage:
    ; Stage 2: Poll RS inbox + det 0..7 sum -> local cb_p2p_b[g] + push peers' cb_lamp_ag[p] + clear RS
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_LAMP_RS_PUSH_AG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.cp2:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp2
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x48], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], ebx
    mov     [rax + 0x5C], r12d
    mov     [rax + 0x60], r13d
    mov     edx, [rsp + 0]
    mov     [rax + 0x64], edx
    mov     edx, [rsp + 4]
    mov     [rax + 0x68], edx
    mov     dword [rax + 0x6C], 0
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x70], rdx       ; lamp_err

    mov     ecx, r12d
    test    r13d, r13d
    jz      .r_sh0
    shl     ecx, 1
.r_sh0:
%ifdef MS_SPX_TP4
    shl     ecx, 7
%else
    shl     ecx, 6
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .rs_lp

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret


; cb_lamp_bcast8k(edi = M, edx = rs_slot_off)
; 1-Hop direct 4-GPU 8K BF16 broadcast push from cb_p2p_a[g] -> peers' cb_lamp_rs[p] (M <= 64)
cb_lamp_bcast8k:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi               ; M
    mov     r13d, edx               ; rs_slot_off
    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_LAMP_BCAST8K
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     dword [rax + 0x50], 0
    mov     [rax + 0x54], r13d
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    shl     ecx, 10                 ; M * 16 * 64
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    inc     ebx
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_ar_8k_bf16_to_f32(edi = M, esi = dst_ws_off)
; ZERO-BARRIER Lamport 8K BF16 RS + AG -> ws[g] + dst_ws_off (f32[M, 8192])
cb_ar_8k_bf16_to_f32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; dst_ws_off

    call    cb_next_rs_slot
    mov     [rsp + 0], eax          ; rs_slot_off

    ; fault injection (test only): on the N-th call rank 3 withholds its fused AR dispatch
    mov     dword [cb_fault_skip_now], 0
    mov     eax, [ergo_fault_lamp_skip]
    test    eax, eax
    jz      .no_fault
    inc     dword [cb_fault_ar_calls]
    cmp     eax, [cb_fault_ar_calls]
    jne     .no_fault
    mov     dword [cb_fault_skip_now], 1
.no_fault:

%ifdef MS_SPX_TP4
    ; 1-Hop Direct 4-GPU Lamport AR->F32 for M <= 32 (c=1..4 DFlash2)
    cmp     r12d, [ergo_ar1_max]
    ja      .df_2hop
    cmp     dword [cb_4wg_enabled], 0
    je      .df_ar1_2kern
    ; Single-dispatch fused Bcast8K + Poll + Self-Clear + AR->F32
    xor     ebx, ebx
.df_ar1_fus_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    cmp     dword [cb_fault_skip_now], 0
    je      .df_fus_go
    cmp     ebx, 3
    jne     .df_fus_go
    inc     ebx                     ; injected fault: rank 3 skips this collective
    jmp     .df_ar1_fus_lp
.df_fus_go:
    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_8K_F32_FUSED
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    xor     ecx, ecx
.df_fus_cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .df_fus_cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x48], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x50], ebx       ; my_rank
    mov     [rax + 0x54], r12d      ; M
    mov     edx, [rsp + 0]
    mov     [rax + 0x58], edx       ; rs_slot_off
    mov     dword [rax + 0x5C], 0
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x60], rdx       ; lamp_err

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .df_ar1_fus_lp
.df_ar1_2kern:
    mov     edi, r12d
    mov     edx, [rsp + 0]
    call    cb_lamp_bcast8k

    xor     ebx, ebx
.df_ar1_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_8K_F32
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x10], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x18], ebx       ; my_rank
    mov     [rax + 0x1C], r12d      ; M
    mov     edx, [rsp + 0]
    mov     [rax + 0x20], edx       ; rs_slot_off
    mov     dword [rax + 0x24], 0
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x28], rdx       ; lamp_err

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .df_ar1_lp
.df_2hop:
%endif
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off
%ifdef MS_SPX_TP4
    ; One-dispatch two-hop AR (RS push, RS reduce + AG push, AG consume in one persistent grid);
    ; same inboxes, slots, BF16 rounding and 0..3 order as the three-kernel path below.
    cmp     dword [cb_ar2_fused_on], 0
    je      .df_2hop_3k
    xor     ebx, ebx
.ar2_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    cmp     dword [cb_fault_skip_now], 0
    je      .ar2_go
    cmp     ebx, 3
    jne     .ar2_go
    inc     ebx                     ; injected fault: rank 3 skips this collective
    jmp     .ar2_lp
.ar2_go:
    mov     edi, ebx
    mov     esi, CK_LAMP_AR2_FUSED
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    xor     ecx, ecx
.ar2_cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx              ; rs_inbox[0..3]
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + 0x20 + rcx*8], rdx       ; ag_inbox[0..3]
    inc     ecx
    cmp     ecx, 4
    jl      .ar2_cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     ecx, [cb_ar_row0]
    shl     rcx, 14                 ; BF16 row = 16 KiB
    add     rdx, rcx
    mov     [rax + 0x40], rdx       ; local_in (bf16[M, 8192])
    mov     rdx, [rbp + r13]
    mov     ecx, [cb_ar_row0]
    shl     rcx, 15                 ; F32 row = 32 KiB
    add     rdx, rcx
    mov     [rax + 0x48], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x50], ebx       ; my_rank
    mov     [rax + 0x54], r12d      ; M
    mov     edx, [rsp + 0]
    mov     [rax + 0x58], edx       ; rs_slot_off
    mov     edx, [rsp + 4]
    mov     [rax + 0x5C], edx       ; ag_slot_off
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x60], rdx       ; lamp_err
    mov     ecx, r12d
    cmp     ecx, CB_AR2_NWG
    jbe     .ar2_nwg
    mov     ecx, CB_AR2_NWG
.ar2_nwg:
    mov     [rax + 0x68], ecx       ; nwg = min(M, CB_AR2_NWG)
    mov     dword [rax + 0x6C], 0   ; spin limit: kernel default
    shl     ecx, 8                  ; nwg * 256 threads
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ar2_lp
.df_2hop_3k:
%endif

    mov     edi, r12d
    mov     esi, 1                  ; col_shift = 1 (1024/GPU, 8K)
    mov     edx, [rsp + 0]
    mov     ecx, [rsp + 4]
    call    cb_lamp_rs_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AG_8K_F32
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x10], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x18], ebx       ; my_rank
    mov     [rax + 0x1C], r12d      ; M
    mov     edx, [rsp + 4]
    mov     [rax + 0x20], edx       ; ag_slot_off
    mov     dword [rax + 0x24], 0
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x28], rdx       ; lamp_err

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


cb_reduce_argmax_host:
    mov     r11, rdx                ; r11 = row_idx (0 = contiguous)
    mov     r8, [cb_argmax_vals]
    mov     r9, [cb_argmax_ids]
    xor     ecx, ecx                ; t = 0..n_toks-1
.t_lp:
    cmp     ecx, esi
    jge     .done
    vmovss  xmm0, dword [r8 + rcx*4]
    mov     eax, [r9 + rcx*4]
    mov     edx, 1
.g_lp:
    cmp     edx, [g_n_gpus]
    jge     .t_st
    mov     r10d, edx
    shl     r10d, 11                ; g * 2048
    add     r10d, ecx
    vmovss  xmm1, dword [r8 + r10*4]
    vucomiss xmm1, xmm0
    jbe     .g_next
    vmovaps xmm0, xmm1
    mov     eax, [r9 + r10*4]
.g_next:
    inc     edx
    jmp     .g_lp
.t_st:
    test    r11, r11
    jz      .t_st_contig
    mov     r10d, [r11 + rcx*4]
    mov     [rdi + r10*4], eax
    inc     ecx
    jmp     .t_lp
.t_st_contig:
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .t_lp
.done:
    ret

; cb_ar_begin: inbox slots of the next collective -> cb_at.rs / .ag; counts it for the fault injection (test only)
cb_ar_begin:
    call    cb_next_rs_slot
    mov     [cb_at + CbAt.rs], eax
    call    cb_next_ag_slot
    mov     [cb_at + CbAt.ag], eax
    mov     eax, [cb_at + CbAt.epoch]
    inc     eax
    and     eax, 0x3FFFFFFF
    jnz     .ep_ok
    inc     eax
.ep_ok:
    mov     [cb_at + CbAt.epoch], eax
    mov     dword [cb_fault_skip_now], 0
    mov     eax, [ergo_fault_lamp_skip]
    test    eax, eax
    jz      .ret
    inc     dword [cb_fault_ar_calls]
    cmp     eax, [cb_fault_ar_calls]
    jne     .ret
    mov     dword [cb_fault_skip_now], 1
.ret:
    ret

; cb_disp_ar_tail(edi = g, esi = CK_AR2_TAIL | CK_AR2_NORM, edx = M); the rest in cb_at. Up to ergo_ar1w_max rows go
; through the one-hop single-wave image of the same job (CK_AR1W_TAIL / CK_AR1W_NORM, same kernarg but +0x5C)
cb_disp_ar_tail:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r13d, esi
    mov     r12d, edx
    cmp     dword [cb_fault_skip_now], 0
    je      .go
    cmp     ebx, 3
    je      .ret                    ; injected fault: rank 3 skips this collective
.go:
    mov     esi, 192
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx              ; rs_inbox[0..3]
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + 0x20 + rcx*8], rdx       ; ag_inbox[0..3]
    inc     ecx
    cmp     ecx, 4
    jl      .cp
    vmovdqu ymm0, [cb_at + CbAt.pw]         ; post_w, bc, rc, next_w
    vmovdqu xmm1, [cb_at + CbAt.in]         ; local_in, res_io
    vmovdqu xmm2, [cb_at + CbAt.out]        ; out_bf16, addend
    vmovdqu [rax + 0x70], ymm0
    vmovdqu [rax + 0x40], xmm1
    vmovdqu [rax + 0x90], xmm2
    vzeroupper
    mov     [rax + 0x50], ebx               ; rank
    mov     [rax + 0x54], r12d              ; M
    mov     rdx, [cb_at + CbAt.rs]
    mov     [rax + 0x58], rdx               ; rs_slot_off, ag_slot_off
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x60], rdx
    mov     ecx, CB_AR2_NWG
    cmp     r12d, ecx
    cmovb   ecx, r12d
    mov     [rax + 0x68], ecx               ; nwg = min(M, CB_AR2_NWG)
    mov     dword [rax + 0x6C], 0           ; spin limit: kernel default
    shl     ecx, 8                          ; nwg * 256 threads
    mov     r8d, 256
    mov     r9d, 128
    cmp     r12d, [ergo_ar1w_max]
    ja      .k_ok
    add     r13d, CK_AR1W_TAIL - CK_AR2_TAIL
    mov     edx, [cb_at + CbAt.epoch]
    mov     [rax + 0x5C], edx
    mov     ecx, r12d
    shl     ecx, 10                         ; 32 waves a row
    mov     r8d, 32
    xor     r9d, r9d
.k_ok:
    mov     r12, rax
    push    rcx
    push    r8
    push    r9
    push    r9
    mov     edi, ebx
    mov     esi, r13d
    call    cb_get_kern
    mov     rsi, rax
    pop     r9
    pop     r9
    pop     r8
    pop     rcx
    mov     rdx, r12
    mov     edi, ebx
    call    kfd_mgpu_enqueue
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_disp_ar1p(edi = g, esi = CK_AR1P_TAIL | CK_AR1P_NORM | CK_SCAT_AR1P, edx = M, ecx = AG inbox slot, r9 = CbAt* (.in, .rs, .ag, .epoch
; unused); CK_SCAT_AR1P also: rbp = CbGpuWs*, r8 = ErgoLayer*, [cb_apf_shift])
; CK_AR1P_TAIL has no barrier bit: it starts beside the push build of o_proj in front of it and waits for the partials.
; CK_SCAT_AR1P is its own producer and has one. Slots: see the header of k_cb_ar1p_tail_tp4_ergo.asm. It asks that a
; producer starts after the previous collective of its GPU: o_proj and CK_SCAT_AR1P have the barrier bit, and every
; all-reduce of these steps is on the same queue.
cb_disp_ar1p:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    r9
    sub     rsp, 8                  ; [rsp + 8] = CbAt*
    mov     ebx, edi
    mov     r13d, esi
    mov     r12d, edx
    mov     r14d, ecx
    mov     r15, r8
    cmp     r13d, CK_SCAT_AR1P
    je      .ka
    call    cb_ka_align128          ; no acquire fence: nothing else may be written on the kernarg's 128 B lines
.ka:
    mov     edi, ebx
    mov     esi, 256
    call    cb_alloc_ka
    mov     r9, [rsp + 8]
    xor     ecx, ecx
.ib:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx              ; inbox[0..3]
    inc     ecx
    cmp     ecx, 4
    jb      .ib
    mov     rdx, [r9 + CbAt.res]
    mov     [rax + 0x48], rdx
    mov     [rax + 0x50], ebx               ; rank
    mov     [rax + 0x54], r12d              ; M
    mov     [rax + 0x58], r14d              ; slot_off
    mov     dword [rax + 0x5C], 0
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x60], rdx
    mov     qword [rax + 0x68], 0           ; -, spin limit: kernel default
    vmovdqu ymm0, [r9 + CbAt.pw]            ; post_w, bc, rc, next_w
    vmovdqu xmm1, [r9 + CbAt.out]           ; out_bf16, addend
    vmovdqu [rax + 0x70], ymm0
    vmovdqu [rax + 0x90], xmm1
    vzeroupper
    mov     r14, rax
    shl     r12d, 10                        ; one 1,024-thread workgroup a row
    mov     r9d, 512
    cmp     r13d, CK_SCAT_AR1P
    jne     .kern
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0xB0], rdx               ; BF16 tile rows
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0xB8], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0xC0], rdx
    mov     rdx, [r15 + ErgoLayer.exp_out_norm]
    mov     [rax + 0xC8], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0xD0], rdx
    mov     edx, [cb_apf_shift]
    mov     [rax + 0xD8], edx               ; tile_shift
    mov     dword [rax + 0xDC], 0
    mov     r9d, 200000                     ; LDS: one workgroup a CU, two for 86..102 rows (see the kernel's header)
    lea     edx, [r12 - 86 * 1024]
    cmp     edx, (102 - 86) * 1024
    ja      .own_cu
    mov     r9d, 1024
.own_cu:
    lea     r12d, [r12 + r12*2]             ; and two scatter workgroups a row
.kern:
    mov     r15d, r9d
    mov     edi, ebx
    mov     esi, r13d
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r14
    mov     ecx, r12d
    mov     r8d, 1024
    mov     r9d, r15d
    mov     edi, ebx
    cmp     r13d, CK_SCAT_AR1P
    jne     .nobar
    call    kfd_mgpu_enqueue
    jmp     .ret
.nobar:
    call    kfd_mgpu_enqueue_nobar
.ret:
    add     rsp, 8
    pop     r9
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_disp_ar2p(edi = g, edx = M): CK_AR2P_TAIL without a barrier, right behind the producer that pushes into the RS slot
; cb_at.rs; the rest in cb_at. Slots and why it cannot keep a producer from running: header of k_cb_ar2p_tail_tp4_ergo.asm
cb_disp_ar2p:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, edx
    call    cb_ka_align128          ; no acquire fence: nothing else may be written on the kernarg's 128 B lines
    mov     edi, ebx
    mov     esi, 256
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx              ; rs_inbox[0..3]
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + 0x20 + rcx*8], rdx       ; ag_inbox[0..3]
    inc     ecx
    cmp     ecx, 4
    jb      .cp
    vmovdqu ymm0, [cb_at + CbAt.pw]         ; post_w, bc, rc, next_w
    vmovdqu [rax + 0x70], ymm0
    vzeroupper
    mov     qword [rax + 0x40], 0
    mov     rdx, [cb_at + CbAt.res]
    mov     [rax + 0x48], rdx
    mov     [rax + 0x50], ebx               ; rank
    mov     [rax + 0x54], r12d              ; M
    mov     rdx, [cb_at + CbAt.rs]
    mov     [rax + 0x58], rdx               ; rs_slot_off, ag_slot_off
    mov     rdx, [ergo_lamp_err_va]
    mov     [rax + 0x60], rdx
    mov     dword [rax + 0x68], 0
    mov     dword [rax + 0x6C], CB_AR2P_SPIN
    mov     rdx, [cb_at + CbAt.out]
    mov     [rax + 0x90], rdx
    mov     qword [rax + 0x98], 0
    mov     r13, rax
    mov     edi, ebx
    mov     esi, CK_AR2P_TAIL
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r13
    lea     ecx, [r12d + 3]
    shr     ecx, 2
    add     ecx, r12d                       ; ceil(M / 4) reduce workgroups, M tails
    shl     ecx, 7
    mov     r8d, 128
    mov     r9d, 64
    mov     edi, ebx
    call    kfd_mgpu_enqueue_nobar
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_disp_scat_opush(edi = g, esi = M, edx = r0, ecx = n, r8 = ErgoLayer*, r9d = log2 of the expert tiles' rows, rbp = CbGpuWs*):
; CK_SCAT_OPUSH into the RS slot cb_at.rs. r0, n: the rows whose shared-expert output (BF16, not normed) is in sh_f32; n may be 0
cb_disp_scat_opush:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    mov     r14d, ecx
    mov     r15, r8
    push    r9
    mov     esi, 128
    call    cb_alloc_ka
    pop     r9
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    cmp     ecx, ebx
    jne     .cp_st
    add     rdx, CB_AR2P_OWN_OFF            ; the own partial lies further back
.cp_st:
    mov     [rax + rcx*8], rdx              ; rs_inbox[0..3]
    inc     ecx
    cmp     ecx, 4
    jb      .cp
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x20], rdx               ; BF16 tile rows
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x30], rdx
    mov     rdx, [r15 + ErgoLayer.exp_out_norm]
    mov     [rax + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x48], rdx               ; the shared rows
    mov     rdx, [r15 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], ebx               ; rank
    mov     [rax + 0x5C], r12d              ; M
    mov     edx, [cb_at + CbAt.rs]
    mov     [rax + 0x60], edx               ; rs_slot_off
    mov     [rax + 0x64], r9d               ; tile_shift
    mov     [rax + 0x68], r13d              ; r0
    mov     [rax + 0x6C], r14d              ; n
    mov     r13, rax
    mov     edi, ebx
    mov     esi, CK_SCAT_OPUSH
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r13
    mov     ecx, r12d
    shl     ecx, 8
    mov     r8d, 256
    mov     r9d, 128
    mov     edi, ebx
    call    kfd_mgpu_enqueue
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Ergo row-kernel dispatch helpers (all use ws of GPU edi; M rows)
; ============================================================================

; cb_disp_blend(edi = g, rsi = post_w, rdx = bc, rcx = rc, r8 = next_w, r9d = M)
; x_hidden = bc * RMSNorm(br_f32) * post_w + rc * x_hidden;
; x_norm / x_bf16 = RMSNorm(x_hidden) * next_w
cb_disp_blend:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     [rsp + 0], r9d
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.br_f32]
    mov     [rax + 0x08], rdx
    mov     [rax + 0x10], r12
    mov     [rax + 0x18], r13
    mov     [rax + 0x20], r14
    mov     [rax + 0x28], r15
    mov     rdx, [rbp + CbGpuWs.x_norm]
%ifdef ERGO_MOE_TEP4
    cmp     dword [ergo_blend_f32], 0   ; TEP4: every reader of the normed input takes x_bf16
    jne     .bl_f32
    xor     edx, edx
.bl_f32:
%endif
    mov     [rax + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x38], rdx
    mov     [rsp + 8], rax
    mov     edi, ebx
    mov     esi, CK_ERGO_BLEND_ROWS
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, [rsp + 8]
    mov     ecx, [rsp + 0]
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 64                 ; agy kernels: 2 x 32 B reduction slots
    call    kfd_mgpu_enqueue
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_disp_flat(edi = g, esi = kid (CK_ERGO_RELU2 | CK_F32_TO_BF16), rdx = out, rcx = in, r8d = N)
; relu2: out = max(in, 0)^2 (N % 256 == 0); f32_to_bf16: out = bf16(in) (N % 128 == 0)
cb_disp_flat:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r15d, esi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14d, r8d
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14d
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r15d
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    cmp     r15d, CK_ERGO_RELU2
    jne     .cvt
    shr     ecx, 2                  ; relu2: (N / 256) * 64 threads
    jmp     .go
.cvt:
    shr     ecx, 1                  ; f32_to_bf16: (N / 128) * 64 threads
.go:
    mov     edi, ebx
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_disp_router_big(edi = g, esi = M, edx = max_tiles, rcx = ErgoLayer*, r8d = log2 of the rows a tile, 4 .. 7): the same for
; large steps, M <= CB_RB_MAX_M
cb_disp_router_big:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [rsp], r8d
    mov     ebx, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, rcx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, 144
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [r12 + 0x00], rdx
    mov     rdx, [r15 + ErgoLayer.gate_kernel]
    mov     [r12 + 0x08], rdx
    mov     rdx, [r15 + ErgoLayer.router_bias]
    mov     [r12 + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.rb_old]     ; the clean scratch; the kernel cleans the other one
    mov     rcx, [rbp + CbGpuWs.rb_cur]
    mov     rax, [rbp + CbGpuWs.rb_rows]
    mov     [r12 + 0x18], rdx
    mov     [r12 + 0x80], rcx
    mov     [r12 + 0x88], eax
    mov     eax, [rsp]
    mov     [r12 + 0x8C], eax
    mov     [rbp + CbGpuWs.rb_cur], rdx
    mov     [rbp + CbGpuWs.rb_old], rcx
    mov     [rbp + CbGpuWs.rb_rows], r13
    mov     qword [r12 + 0x20], 0
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [r12 + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [r12 + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [r12 + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [r12 + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [r12 + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [r12 + 0x50], rdx
    mov     [r12 + 0x58], r13d
    mov     [r12 + 0x5C], r14d
    mov     [r12 + 0x60], ebx               ; ep_rank
    mov     dword [r12 + 0x64], MS_ROUTED_SCALE_F32
    mov     rdx, [ergo_lamp_err_va]
    mov     [r12 + 0x68], rdx
    mov     qword [r12 + 0x70], 0           ; no logits copy
    mov     dword [r12 + 0x78], 0           ; poll limit: kernel default
    lea     eax, [r13d + 127]
    shr     eax, 7                          ; tiles of 128 rows
    lea     ecx, [rax * 2]
    mov     [r12 + 0x7C], ecx               ; ... of 64
    shl     eax, 5                          ; 32 workgroups each
    lea     ecx, [r13d + (1 << CB_RB_TLOG) - 1]
    shr     ecx, CB_RB_TLOG
    add     ecx, 3 + 3                      ; table waves: + padding (2) and tile list; 4 a workgroup
    shr     ecx, 2
    add     eax, ecx
    shl     eax, 7                          ; workgroups of 128 threads
    mov     r14d, eax
    mov     edi, ebx
    mov     esi, CK_ROUTER_BIG
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, CB_RB_LDS
    call    kfd_mgpu_enqueue
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_disp_router_fused(edi = g, esi = M, edx = max_tiles, rcx = ErgoLayer*, r8d = log2 of the rows a tile, 4 or 5): router GEMM,
; top-8 and expert buckets in one dispatch, with the barrier bit. x_bf16 -> topk_ids, topk_weights, tile_local_e, tile_tok_ids,
; tok_tile_slot, meta
cb_disp_router_fused:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [rsp], r8d
    mov     ebx, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, rcx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, 144
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [r12 + 0x00], rdx
    mov     rdx, [r15 + ErgoLayer.gate_kernel]
    mov     [r12 + 0x08], rdx
    mov     rdx, [r15 + ErgoLayer.router_bias]
    mov     [r12 + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.rf_old]     ; the clean partial buffer; the kernel cleans the other one
    mov     rcx, [rbp + CbGpuWs.rf_cur]
    mov     eax, [rbp + CbGpuWs.rf_rows]
    mov     [r12 + 0x18], rdx
    mov     [r12 + 0x80], rcx
    mov     [r12 + 0x88], eax
    mov     eax, [rsp]
    mov     [r12 + 0x8C], eax
    mov     [rbp + CbGpuWs.rf_cur], rdx
    mov     [rbp + CbGpuWs.rf_old], rcx
    mov     [rbp + CbGpuWs.rf_rows], r13
    mov     rdx, [rbp + CbGpuWs.rf_mail]
    mov     [r12 + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [r12 + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [r12 + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [r12 + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [r12 + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [r12 + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [r12 + 0x50], rdx
    mov     [r12 + 0x58], r13d
    mov     [r12 + 0x5C], r14d
    mov     [r12 + 0x60], ebx               ; ep_rank
    mov     dword [r12 + 0x64], MS_ROUTED_SCALE_F32
    mov     rdx, [ergo_lamp_err_va]
    mov     [r12 + 0x68], rdx
    mov     qword [r12 + 0x70], 0           ; no logits copy
    mov     dword [r12 + 0x78], 0           ; poll limit: kernel default
    lea     eax, [r13d + 47]
    xor     edx, edx
    mov     ecx, 48
    div     ecx                             ; row tiles
    mov     [r12 + 0x7C], eax
    mov     r14d, eax
    shl     r14d, 8
    inc     r14d
    shl     r14d, 5                         ; workgroups of 32 threads
    mov     edi, ebx
    mov     esi, CK_ROUTER_FUSED
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    mov     edi, ebx
    mov     r8d, 32
    mov     r9d, CB_RF_LDS
    call    kfd_mgpu_enqueue
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_disp_moe_fused(edi = g, esi = M, edx = max_tiles, rcx = ErgoLayer*): expert up + down GEMM of the 64-row tiles as one
; dispatch (see gen/gen_moe_fused.py), with the barrier bit. moe_pre_q4 / sc + buckets -> tile_mid_q4 / sc, tile_dn_f32
cb_disp_moe_fused:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, rcx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, MOE_FUSED_M64_KARG_SIZE
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [r12 + 0x00], rdx
    mov     [r12 + 0x70], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [r12 + 0x08], rdx
    mov     [r12 + 0x78], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [r12 + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [r12 + 0x18], rdx
    mov     rdx, [r15 + ErgoLayer.exp_up_w]
    mov     [r12 + 0x20], rdx
    mov     rdx, [r15 + ErgoLayer.exp_up_s]
    mov     [r12 + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [r12 + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [r12 + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [r12 + 0x40], rdx
    cmp     dword [ergo_moe_fused_c4], 0
    je      .plain_grid
    add     r14d, MOE_FUSED_M64_C4_CLUSTER - 1          ; whole clusters: four tiles at a time
    and     r14d, -MOE_FUSED_M64_C4_CLUSTER
.plain_grid:
    imul    r14d, r14d, 48                  ; workgroups = tasks: 16 up + 32 down a tile
    mov     [r12 + 0x48], r14d
    mov     [r12 + 0x4C], r13d
    mov     rdx, [rbp + CbGpuWs.moe_flags]
    mov     [r12 + 0x50], rdx
    inc     dword [cb_moe_epoch + rbx*4]
    mov     edx, [cb_moe_epoch + rbx*4]
    mov     [r12 + 0x58], rdx
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [r12 + 0x60], rdx
    mov     qword [r12 + 0x68], 0
    mov     rdx, [r15 + ErgoLayer.exp_dn_w]
    mov     [r12 + 0x80], rdx
    mov     rdx, [r15 + ErgoLayer.exp_dn_s]
    mov     [r12 + 0x88], rdx
    mov     edi, ebx
    mov     esi, CK_MOE_FUSED
    mov     ecx, CK_MOE_FUSED_C4
    cmp     dword [ergo_moe_fused_c4], 0
    cmovne  esi, ecx
    call    cb_get_kern
    mov     r13, rax
    mov     edi, 1
    mov     ecx, MOE_FUSED_M64_C4_CLUSTER
    cmp     dword [ergo_moe_fused_c4], 0
    cmovne  edi, ecx
    mov     esi, 1
    mov     edx, 1
    call    kfd_mgpu_set_cluster
    mov     rax, r13
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    shl     ecx, 7
    mov     edi, ebx
    mov     r8d, MOE_FUSED_M64_BLOCK_X
    mov     r9d, MOE_FUSED_M64_LDS
    call    kfd_mgpu_enqueue
    mov     edi, 1                          ; later dispatches are plain again
    mov     esi, 1
    mov     edx, 1
    call    kfd_mgpu_set_cluster
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ka_align128(edi = g): the next cb_alloc_ka of GPU g starts a 128 B line
cb_ka_align128:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    test    qword [cb_ws + rax + CbGpuWs.ka_cursor], 64
    jz      .ret
    mov     esi, 64
    call    cb_alloc_ka
.ret:
    ret

; cb_disp_quant_x(edi = g, esi = M, edx = 1: no barrier): MXFP8 of x_bf16 [M, 8192] -> moe_pre_q4 (e4m3 [M, 8192]) +
; moe_pre_sc (e8m0 [M, 256])
cb_disp_quant_x:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r13d, esi
    mov     r14d, edx
    call    cb_get_ws
    mov     rbp, rax
    test    r14d, r14d
    jz      .ka
    mov     edi, ebx
    call    cb_ka_align128
.ka:
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], r13d
    mov     dword [rax + 0x1C], 0
    mov     r12, rax
    test    r14d, r14d
    jz      .ka2
    mov     edi, ebx                ; and nothing after it on that line
    call    cb_ka_align128
.ka2:
    mov     edi, ebx
    mov     esi, CK_QUANT_MXFP8
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    shl     ecx, 8                  ; M workgroups x 256
    mov     edi, ebx
    mov     r8d, 256
    xor     r9d, r9d
    test    r14d, r14d
    jnz     .nobar
    call    kfd_mgpu_enqueue
    jmp     .out
.nobar:
    call    kfd_mgpu_enqueue_nobar
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_sh8_init -> eax < 0: GPU failure. --sh8 1: converts the whole shared-expert weights of every MoE layer to MXFP8
; (k_cb_sh8_conv_ergo), without more memory than one matrix a GPU: every result goes where an earlier source was. The BF16
; quarter of shared up that .shared_up points to (32 MiB at g * 32 MiB, small steps) stays.
cb_sh8_init:
    xor     eax, eax
%ifdef ERGO_MOE_TEP4
    cmp     dword [ergo_sh8], 0
    je      .ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     ebx, ebx
.al:
    mov     edi, ebx
    mov     r12d, SH8_CODES_B + SH8_SCALES_B
    xor     eax, eax
    cmp     dword [ergo_sh8], 2
    cmove   r12d, eax                           ; 2: the counters alone
    lea     rsi, [r12 + 2 * SH8_CNT_B]
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     [cb_sh8_buf + rbx*8], rax
    lea     rdi, [rax + r12]
    mov     [cb_sh8_cnt + rbx*8], rdi
    xor     eax, eax
    mov     ecx, (2 * SH8_CNT_B / 8)
    rep stosq
    inc     ebx
    cmp     ebx, [g_n_gpus]
    jb      .al
    xor     eax, eax
    cmp     dword [ergo_sh8], 2
    je      .out
    xor     ebx, ebx
.g:
    mov     r12, [cb_sh8_buf + rbx*8]           ; next target: codes, scales
    lea     r13, [r12 + SH8_CODES_B]
    xor     ebp, ebp
.l:
    mov     edi, ebx
    mov     esi, ebp
    call    ergo_get_layer
    mov     r14, rax
    cmp     dword [r14 + ErgoLayer.is_dense], 0
    jne     .next
    mov     r15, [r14 + ErgoLayer.shared_dn_full]
    test    r15, r15
    jz      .next
    cmp     qword [r14 + ErgoLayer.shared_up_full], 0
    je      .next
    mov     [r14 + ErgoLayer.shared_dn_full], r12
    mov     [r14 + ErgoLayer.sh8_dn_s], r13
    call    .conv
    mov     r12, r15
    lea     r13, [r15 + SH8_CODES_B]
    mov     r15, [r14 + ErgoLayer.shared_up_full]
    mov     [r14 + ErgoLayer.shared_up_full], r12
    mov     [r14 + ErgoLayer.sh8_up_s], r13
    call    .conv
    lea     rax, [cb_sh8_scale_off]
    mov     r13, [rax + rbx*8]
    add     r13, r15
    mov     r12, r15
    cmp     ebx, 2
    jae     .next                               ; GPUs 2, 3: codes in the lower half, 0, 1: in the upper one
    add     r12, SH8_CODES_B
.next:
    inc     ebp
    cmp     ebp, MS_N_LAYER
    jb      .l
    inc     ebx
    cmp     ebx, [g_n_gpus]
    jb      .g
    call    kfd_mgpu_sync_all
    test    eax, eax
    js      .out
    lea     rdi, [m_cb_sh8]
    call    muse_print_str
    xor     eax, eax
    jmp     .out
.oom:
    mov     dword [ergo_sh8], 0
    lea     rdi, [m_cb_sh8_oom]
    call    muse_print_str
    xor     eax, eax
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret:
    ret
.conv:                                          ; BF16 matrix r15 -> codes r12, scales r13 on GPU ebx, behind the last one
    mov     edi, ebx
    mov     esi, 24
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r15
    push    rax
    mov     edi, ebx
    mov     esi, CK_SH8 + 2
    call    cb_get_kern
    mov     rsi, rax
    pop     rdx
    mov     edi, ebx
    mov     ecx, (512 * 32)
    mov     r8d, 32
    xor     r9d, r9d
    sub     rsp, 8
    call    kfd_mgpu_enqueue
    add     rsp, 8
%endif
    ret

%ifdef ERGO_MOE_TEP4
; cb_disp_sh8(edi = g, rsi = CbGpuWs*, rdx = ErgoLayer*, ecx = r0, r8d = n (1..1024), r9d = 1: quantize the rows here, 0: moe_pre_q4 /
; moe_pre_sc hold them): shared expert of rows r0 .. r0 + n - 1 in MXFP8, up then down -> sh_f32, bf16 [n, 8192]
; Scratch in ffn_mid_bf16 (64 MiB): up output, codes at 0, scales at 16 MiB; quantized rows at 24 MiB, scales at 32 MiB.
cb_disp_sh8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     rbp, rsi
    mov     r15, rdx
    mov     r12d, ecx
    mov     r13d, r8d
    test    r9d, r9d
    jnz     .quant
    mov     r14, r12
    shl     r14, 13
    add     r14, [rbp + CbGpuWs.moe_pre_q4]
    shl     r12, 8
    add     r12, [rbp + CbGpuWs.moe_pre_sc]
    jmp     .up
.quant:
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     r14, [rbp + CbGpuWs.ffn_mid_bf16]
    add     r14, (24 << 20)
    shl     r12, 14                 ; BF16 row = 16 KiB
    add     r12, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], r14
    mov     [rax + 0x10], r12
    lea     r12, [r14 + (8 << 20)]
    mov     [rax + 0x08], r12
    mov     [rax + 0x18], r13d
    mov     dword [rax + 0x1C], 0
    mov     [rsp], rax
    mov     edi, ebx
    mov     esi, CK_QUANT_MXFP8
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, [rsp]
    mov     edi, ebx
    mov     ecx, r13d
    shl     ecx, 8
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
.up:                                ; r14 codes, r12 scales
    mov     edi, ebx
    mov     esi, 72
    call    cb_alloc_ka
    mov     rcx, [rbp + CbGpuWs.ffn_mid_bf16]
    mov     [rax + 0x00], rcx
    add     rcx, (16 << 20)
    mov     [rax + 0x08], rcx
    mov     [rax + 0x10], r14
    mov     [rax + 0x18], r12
    mov     rcx, [r15 + ErgoLayer.shared_up_full]
    mov     [rax + 0x20], rcx
    mov     rcx, [r15 + ErgoLayer.sh8_up_s]
    mov     [rax + 0x28], rcx
    xor     esi, esi
    mov     edx, CK_SH8
    mov     ecx, SH8_LDS
    call    .go
    mov     byte [g_stamp_tag], PH_SH_DN    ; (KSTAG; the layer is set)
    mov     edi, ebx
    mov     esi, 72
    call    cb_alloc_ka
    mov     rcx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x00], rcx
    mov     qword [rax + 0x08], 0
    mov     rcx, [rbp + CbGpuWs.ffn_mid_bf16]
    mov     [rax + 0x10], rcx
    add     rcx, (16 << 20)
    mov     [rax + 0x18], rcx
    mov     rcx, [r15 + ErgoLayer.shared_dn_full]
    mov     [rax + 0x20], rcx
    mov     rcx, [r15 + ErgoLayer.sh8_dn_s]
    mov     [rax + 0x28], rcx
    mov     esi, 1
    mov     edx, CK_SH8 + 1
    mov     ecx, SH8_LDS
    call    .go
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.go:                                ; rax = kernarg, esi = 0 up, 1 down, edx = kernel, ecx = LDS: the common part, enqueue with a barrier
    push    rcx
    push    rdx
    push    rax
    mov     rcx, [rbp + CbGpuWs.sk_partials]
    add     rcx, CB_DG_ALT_PART
    mov     [rax + 0x30], rcx
    imul    esi, esi, SH8_CNT_B
    add     rsi, [cb_sh8_cnt + rbx*8]
    mov     [rax + 0x38], rsi
    mov     [rax + 0x40], r13d
    mov     edi, ebx
    mov     esi, [rsp + 8]
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, [rsp]
    mov     edi, ebx
    lea     ecx, [r13 + 255]
    shr     ecx, 8
    imul    ecx, ecx, SH8_WG * 128
    mov     r8d, 128
    mov     r9d, [rsp + 16]
    call    kfd_mgpu_enqueue
    add     rsp, 24
    ret

; cb_disp_sh_new(edi = g, rsi = CbGpuWs*, rdx = ErgoLayer*, ecx = r0, r8d = n, r9d as cb_disp_sh8) -> eax = 1: the --sh8 path has
; taken rows r0 .. r0 + n - 1 (up, down -> sh_f32); 0: nothing done, the caller dispatches the dense BF16 images
cb_disp_sh_new:
    cmp     qword [rdx + ErgoLayer.sh8_dn_s], 0
    je      .bf16
    sub     rsp, 8
    call    cb_disp_sh8
    add     rsp, 8
    mov     eax, 1
    ret
.bf16:
    xor     eax, eax
    cmp     dword [ergo_sh8], 2
    jne     .ret
    cmp     r8d, SH16_MIN_N
    jb      .ret
    cmp     r8d, SH16_MAX_N
    ja      .ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     rbp, rsi
    mov     r15, rdx
    mov     r14d, ecx
    shl     r14, 14                 ; BF16 row = 16 KiB
    add     r14, [rbp + CbGpuWs.x_bf16]
    mov     r13d, r8d
    call    .ka
    mov     rcx, [rbp + CbGpuWs.ffn_mid_bf16]
    mov     [rax + 0x00], rcx
    mov     [rax + 0x10], r14
    mov     rcx, [r15 + ErgoLayer.shared_up_full]
    mov     [rax + 0x20], rcx
    xor     esi, esi
    mov     edx, CK_SH16
    mov     ecx, SH16_LDS
    call    cb_disp_sh8.go
    mov     byte [g_stamp_tag], PH_SH_DN    ; (KSTAG; the layer is set)
    call    .ka
    mov     rcx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + CbGpuWs.ffn_mid_bf16]
    mov     [rax + 0x10], rcx
    mov     rcx, [r15 + ErgoLayer.shared_dn_full]
    mov     [rax + 0x20], rcx
    mov     esi, 1
    mov     edx, CK_SH16 + 1
    mov     ecx, SH16_LDS
    call    cb_disp_sh8.go
    mov     eax, 1
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret:
    ret
.ka:                                ; -> rax = kernarg, scale pointers 0
    sub     rsp, 8
    mov     edi, ebx
    mov     esi, 72
    call    cb_alloc_ka
    add     rsp, 8
    mov     qword [rax + 0x08], 0
    mov     qword [rax + 0x18], 0
    mov     qword [rax + 0x28], 0
    ret
%endif

; cb_disp_dense(edi = g, esi = site DG_*, rdx = Y, rcx = X_bf16, r8 = W_bf16, r9d = M)
; cb_dg_nobar = 1: no barrier bit (starts beside the previous dispatch; Gluon images only); cb_dg_alt = 1: second scratch area
; cb_dg_push = 1 (site WO, M <= 256, ergo_dense_gl): push build, Y is not written
; Y[M, N] = X[M, K] W[N, K]^T for one Ergo dense GEMM site (N, K, epilogue fixed per site, ergo_dense_sel.inc):
; the site's M ranges pick a Gluon image (one dispatch: split-K fixup and epilogue in-kernel, relu(y)^2 -> bf16 on
; the relu2 sites), or -1 = cb_disp_gemm_bf16_opt (relu2 sites: GEMM f32 into ws.ffn_mid, relu2, f32 -> bf16 into Y,
; the engine's former sequence). ergo_dense_gl = 0 forces the fallback everywhere (A/B switch, --dense-gl 0).
; Gluon kernargs (96 B): Y, X, W, Inbox0..3 = Y (EPI 3 images: rows_per_rank = M puts every row on owner 0),
; Part = ws.sk_partials, Cnt = ws.sk_tile_done (the last split-K unit of a tile resets its counter), M,
; rows_per_rank = M, two null scratch pointers. Grid ceil(M / BM) * N / BN * SPLIT_K workgroups of BLOCK threads.
cb_disp_dense:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0] = kernarg, [rsp+8] = kid, [rsp+16] = ws.ffn_mid (fallback)
    mov     ebx, edi
    mov     r12, rdx                ; Y
    mov     r13, rcx                ; X
    mov     r14, r8                 ; W
    mov     r15d, r9d               ; M
    mov     eax, esi
    shl     eax, 5
    lea     rbp, [cb_dg_site]
    add     rbp, rax                ; rbp = site entry (32 B)
    cmp     dword [ergo_dense_gl], 0
    je      .fallback
    mov     rax, [rbp + 0]          ; (M_max, kid) pairs, ascending; the last M_max = 0xFFFFFFFF
.sel:
    cmp     r15d, [rax]
    jbe     .hit
    add     rax, 8
    jmp     .sel
.hit:
    mov     eax, [rax + 4]
    cmp     dword [cb_dg_push], 2
    jne     .kid_sel
    mov     eax, [ergo_ar_own_img]
    dec     eax
    cmp     eax, 3
    lea     eax, [eax + CK_DG_9]
    jb      .kid_sel
    mov     eax, CK_DG_9            ; owner push: these three have such a build
    cmp     r15d, 256
    jbe     .kid_sel
    mov     eax, CK_DG_10
    cmp     r15d, 512
    jbe     .kid_sel
    mov     eax, CK_DG_11
.kid_sel:
    cmp     eax, -1
    je      .fallback
    mov     [rsp + 8], eax
    cmp     dword [cb_dg_nobar], 0
    je      .ka_al
    mov     edi, ebx
    call    cb_ka_align128          ; no acquire fence: the kernarg needs its own 128 B line
.ka_al:
    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     [rsp + 0], rax
    mov     [rax + 0x00], r12       ; Y
    mov     [rax + 0x08], r13       ; X
    mov     [rax + 0x10], r14       ; W
    mov     [rax + 0x18], r12       ; Inbox0..3
    mov     [rax + 0x20], r12
    mov     [rax + 0x28], r12
    mov     [rax + 0x30], r12
    cmp     dword [cb_dg_push], 0
    je      .no_push
    mov     qword [rax + 0x00], 0   ; push build: Y = 0, Inbox p = AG inbox of GPU p + slot + (g << 24)
    mov     edx, ebx
    shl     edx, 24
    xor     ecx, ecx
    cmp     dword [cb_dg_push], 2
    jne     .push_all
    add     edx, [cb_at + CbAt.rs]
.push_rs:                           ; owner push: Inbox p = RS inbox of GPU p + slot + (g << 24), the own one + CB_AR2P_OWN_OFF
    mov     rsi, [cb_lamp_rs + rcx*8]
    add     rsi, rdx
    cmp     ecx, ebx
    jne     .push_rs_st             ; (no read-modify-write of the kernarg: it is in VRAM)
    add     rsi, CB_AR2P_OWN_OFF
.push_rs_st:
    mov     [rax + 0x18 + rcx*8], rsi
    inc     ecx
    cmp     ecx, 4
    jb      .push_rs
    jmp     .no_push
.push_all:
    add     edx, [cb_apa_slot]
.push_ib:
    mov     rsi, [cb_lamp_ag + rcx*8]
    add     rsi, rdx
    mov     [rax + 0x18 + rcx*8], rsi
    inc     ecx
    cmp     ecx, 4
    jb      .push_ib
.no_push:
    mov     edi, ebx
    call    cb_get_ws
    mov     rdx, [rax + CbGpuWs.sk_partials]
    mov     rcx, [rax + CbGpuWs.sk_tile_done]
    mov     rax, [rsp + 0]
    cmp     dword [cb_dg_alt], 0
    je      .part
    add     rdx, CB_DG_ALT_PART
    add     rcx, CB_DG_ALT_CNT
.part:
    mov     [rax + 0x38], rdx       ; Part
    mov     [rax + 0x40], rcx       ; Cnt
    mov     [rax + 0x48], r15d      ; M
    mov     [rax + 0x4C], r15d      ; rows_per_rank
    mov     qword [rax + 0x50], 0   ; global_scratch
    mov     qword [rax + 0x58], 0   ; profile_scratch
    mov     ebp, [rsp + 8]
    sub     ebp, CK_DG_BASE
    shl     ebp, 5
    lea     rcx, [cb_dg_geom]
    add     rbp, rcx                ; rbp = geometry entry: BM, N / BN, SPLIT_K, LDS, BLOCK
    mov     eax, r15d
    add     eax, [rbp + 0]
    dec     eax
    xor     edx, edx
    div     dword [rbp + 0]         ; m tiles
    imul    eax, [rbp + 4]
    imul    eax, [rbp + 8]
    imul    eax, [rbp + 16]         ; grid in threads
    mov     r15d, eax
    mov     edi, ebx
    mov     esi, [rsp + 8]
    cmp     dword [cb_dg_push], 0
    je      .kid_ok
    cmp     dword [cb_dg_push], 2
    jne     .kid_push
    add     esi, CK_DGO_BASE - CK_DG_9
    jmp     .kid_ok
.kid_push:
    add     esi, CK_DGP_BASE - CK_DG_6      ; (M <= 256: CK_DG_6..9)
.kid_ok:
    call    cb_get_kern
    mov     rsi, rax
    mov     edi, ebx
    mov     rdx, [rsp + 0]
    mov     ecx, r15d
    mov     r8d, [rbp + 16]
    mov     r9d, [rbp + 12]
    cmp     dword [cb_dg_nobar], 0
    jne     .enq_nobar
    call    kfd_mgpu_enqueue
    jmp     .done
.enq_nobar:
    call    kfd_mgpu_enqueue_nobar
    jmp     .done

.fallback:
    cmp     dword [rbp + 20], 0
    jne     .fb_relu2
    mov     eax, [rbp + 12]         ; K
    mov     ecx, [rbp + 16]         ; out_bf16
    sub     rsp, 16
    mov     [rsp + 0], eax
    mov     [rsp + 8], ecx
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     rcx, r14
    mov     r8d, r15d
    mov     r9d, [rbp + 8]          ; N
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
    jmp     .done
.fb_relu2:
    mov     edi, ebx
    call    cb_get_ws
    mov     rax, [rax + CbGpuWs.ffn_mid]
    mov     [rsp + 16], rax
    mov     eax, [rbp + 12]         ; K
    sub     rsp, 16
    mov     [rsp + 0], eax
    mov     dword [rsp + 8], 0      ; F32
    mov     edi, ebx
    mov     rsi, [rsp + 32]         ; ws.ffn_mid
    mov     rdx, r13
    mov     rcx, r14
    mov     r8d, r15d
    mov     r9d, [rbp + 8]          ; N
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
    imul    r15d, [rbp + 8]         ; M * N
    mov     edi, ebx
    mov     esi, CK_ERGO_RELU2
    mov     rdx, [rsp + 16]
    mov     rcx, rdx
    mov     r8d, r15d
    call    cb_disp_flat
    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    mov     rdx, r12
    mov     rcx, [rsp + 16]
    mov     r8d, r15d
    call    cb_disp_flat
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; CB_DENSE site, g, Y, X, W, M  (operands: registers other than rdi/rsi/rdx/rcx/r8/r9, or [rbp + ...] memory)
%macro CB_DENSE 6
    mov     edi, %2
    mov     esi, %1
    mov     rdx, %3
    mov     rcx, %4
    mov     r8, %5
    mov     r9d, %6
    call    cb_disp_dense
%endmacro

; cb_gemm(edi = g, rsi = C, rdx = A_bf16, rcx = B_bf16, r8d = M, r9d = N, [rsp+8] = K, [rsp+16] = out_bf16)
; thin wrapper: same ABI as cb_disp_gemm_bf16_opt
%macro CB_GEMM 8 ; g, C, A, B, M, N, K, out_bf16  (operands: registers/memory, not rsp-relative)
    sub     rsp, 16
    mov     dword [rsp + 0], %7
    mov     dword [rsp + 8], %8
    mov     edi, %1
    mov     rsi, %2
    mov     rdx, %3
    mov     rcx, %4
    mov     r8d, %5
    mov     r9d, %6
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
%endmacro

; CB_KV_LPTR reg64: reg = &cb_kv_lptr[rbx = GPU][r14 = layer] (r10 clobbered)
%macro CB_KV_LPTR 1
    mov     r10d, ebx
    shl     r10d, 6                 ; * MS_N_LAYER
    add     r10, r14
    shl     r10, 5
    lea     %1, [cb_kv_lptr]
    add     %1, r10
%endmacro
%if MS_N_LAYER != 64
%error "CB_KV_LPTR assumes 64 layers"
%endif

; cb_build_bf16kv_lists: from this step's prefill tiles (cb_meta_host CB_SM_ATTN_PF_TILES, cb_n_pf_tiles), the
; 32-token tile list of k_cb_attn_bf16kv_q32 (consecutive tiles of a request merged up to 32 tokens) and the
; dequant pass's request list {slot, n_pages = ceil(max(pos0 + m) / 16), base, 0} (scratch pages [base, base +
; n_pages)). cb_n_dq = 0 (the global prefill tiles then take _q16) when off or over CB_DQ_MAX_PAGES pages.
cb_build_bf16kv_lists:
    push    rbx
    mov     dword [cb_n_pf32_tiles], 0
    mov     dword [cb_n_dq], 0
    mov     dword [cb_dq_pages], 0
    cmp     dword [ergo_attn_bf16], 0
    je      .done
    cmp     qword [cb_dq_kv_dev], 0
    je      .done
    mov     ecx, [cb_n_pf_tiles]
    test    ecx, ecx
    jz      .done
    lea     rsi, [cb_meta_host + CB_SM_ATTN_PF_TILES]
    lea     rdi, [cb_meta_host + CB_SM_ATTN_PF32_TILES]
    lea     r8, [cb_meta_host + CB_SM_DQ_LIST]
    xor     r9d, r9d                ; 32-token tiles
    xor     r10d, r10d              ; dequant entries
    mov     ebx, -1                 ; slot of the open entry
.lp:
    test    r9d, r9d
    jz      .new32
    mov     eax, [rdi - 16 + 8]
    cmp     eax, [rsi + 8]
    jne     .new32                  ; other request
    mov     eax, [rdi - 16]
    add     eax, [rdi - 16 + 12]
    cmp     eax, [rsi]
    jne     .new32                  ; not contiguous
    mov     eax, [rdi - 16 + 12]
    add     eax, [rsi + 12]
    cmp     eax, 32
    ja      .new32
    mov     [rdi - 16 + 12], eax
    jmp     .dq
.new32:
    mov     rax, [rsi]
    mov     [rdi], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    add     rdi, 16
    inc     r9d
.dq:
    mov     eax, [rsi + 4]
    add     eax, [rsi + 12]
    add     eax, 15
    shr     eax, 4                  ; pages this tile reads
    mov     edx, [rsi + 8]
    cmp     edx, ebx
    jne     .dq_new
    cmp     eax, [r8 - 16 + 4]
    jbe     .next
    mov     [r8 - 16 + 4], eax
    jmp     .next
.dq_new:
    mov     ebx, edx
    mov     [r8], edx
    mov     [r8 + 4], eax
    mov     qword [r8 + 8], 0
    add     r8, 16
    inc     r10d
.next:
    add     rsi, 16
    dec     ecx
    jnz     .lp
    lea     r8, [cb_meta_host + CB_SM_DQ_LIST]
    mov     ecx, r10d
    xor     eax, eax
.base:
    mov     [r8 + 8], eax
    add     eax, [r8 + 4]
    add     r8, 16
    dec     ecx
    jnz     .base
    mov     [cb_n_pf32_tiles], r9d
    cmp     eax, CB_DQ_MAX_PAGES
    ja      .done
    mov     [cb_n_dq], r10d
    mov     [cb_dq_pages], eax
.done:
    pop     rbx
    ret

; cb_build_gw(edi = M, esi = n_tiles): the step's work maps for the global layers (cb_gw_on = 1), from the tile lists in
; cb_meta_host. A map entry (one a workgroup) is kvh:1 | tile:10 | split:10 | n_splits of the tile:11. Chunks of 128 keys;
; W = max(ceil(2 * all tiles' chunks / target), ergo_gw_minch) chunks a workgroup, a tile gets ceil(chunks / W) splits
; (<= CB_GW_MAX_NS and the partials' budget at M rows). CB_SM_GW_NS holds every row's split count for the merge.
cb_build_gw:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     dword [cb_gw_on], 0
    mov     dword [cb_gw_n_dec], 0
    mov     dword [cb_gw_n_pf], 0
    mov     dword [cb_gl_n], 0
    mov     [rsp + 0], edi
    cmp     dword [ergo_gw], 0
    je      .done
    cmp     dword [ergo_attn_bf16], 0
    je      .done
    mov     eax, [cb_max_seq_pos]
    cmp     eax, [ergo_gw_minlen]
    jb      .done
    mov     eax, CB_GW_PART_ROWS
    xor     edx, edx
    div     edi
    mov     ecx, CB_GW_MAX_NS
    cmp     eax, ecx
    cmova   eax, ecx
    test    eax, eax
    jz      .done
    mov     ebp, eax                ; most splits a tile
    ; decode / verify tiles
    mov     ecx, esi
    mov     dword [cb_gw_dec_off], CB_SM_ATTN_TILES
    lea     rsi, [cb_meta_host + CB_SM_ATTN_TILES]
    cmp     dword [cb_n_pf_tiles], 0
    je      .dec_go
    mov     ecx, [cb_n_dec_tiles]
    mov     dword [cb_gw_dec_off], CB_SM_ATTN_DEC_TILES
    lea     rsi, [cb_meta_host + CB_SM_ATTN_DEC_TILES]
.dec_go:
    test    ecx, ecx
    jz      .dec_done
    cmp     dword [ergo_attn_gl], 0
    jle     .dec_q8
    call    cb_build_gl
    test    eax, eax
    jz      .dec_q8
    mov     eax, CB_GW_PART_ROWS - CB_GL_ROWS       ; the prefill tiles' partials get the rest
    xor     edx, edx
    div     dword [rsp + 0]
    test    eax, eax
    jz      .dec_q8
    cmp     ebp, eax
    cmova   ebp, eax
    mov     [cb_gl_n], r8d
    jmp     .dec_done
.dec_q8:
    lea     rdi, [cb_meta_host + CB_SM_GW_DEC]
    mov     r8d, [ergo_gw_tgt]
    xor     r9d, r9d
    call    .list
    test    eax, eax
    jz      .done
    mov     [cb_gw_n_dec], eax
.dec_done:
    mov     ecx, [cb_n_pf_tiles]
    test    ecx, ecx
    jz      .pf_done
    lea     rsi, [cb_meta_host + CB_SM_ATTN_PF_TILES]
    cmp     dword [cb_n_dq], 0
    je      .pf_go
    cmp     dword [ergo_attn_bf16kv], 2
    jne     .pf_go
    lea     rsi, [cb_meta_host + CB_SM_ATTN_PF32_TILES]
    mov     ecx, [cb_n_pf32_tiles]
.pf_go:
    lea     rdi, [cb_meta_host + CB_SM_GW_PF]
    mov     r8d, [ergo_gw_pf_tgt]
    mov     r9d, [ergo_gw_ord]
    call    .list
    test    eax, eax
    jz      .done
    mov     [cb_gw_n_pf], eax
.pf_done:
    mov     dword [cb_gw_on], 1
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
; rsi = tiles, ecx = count, rdi = map, r8d = target workgroups, r9d = order, ebp = most splits -> eax = workgroups (0: no map)
.list:
    cmp     ecx, 1023
    ja      .l_no
    mov     eax, CB_GW_MAX_WG       ; sum of 2 * ceil() <= target + 2 * tiles
    sub     eax, ecx
    sub     eax, ecx
    cmp     r8d, eax
    cmova   r8d, eax
    test    r8d, r8d
    jz      .l_no
    xor     r12d, r12d              ; all chunks
    mov     r10, rsi
    mov     r11d, ecx
.l_sum:
    mov     eax, [r10 + 4]
    add     eax, [r10 + 12]
    add     eax, 127
    shr     eax, 7
    add     r12d, eax
    add     r10, 16
    dec     r11d
    jnz     .l_sum
    lea     eax, [r12d * 2]
    add     eax, r8d
    dec     eax
    xor     edx, edx
    div     r8d
    cmp     eax, [ergo_gw_minch]
    cmovb   eax, [ergo_gw_minch]
    mov     r15d, eax               ; W
    ; splits of every tile and row
    xor     r12d, r12d              ; tile
    xor     r13d, r13d              ; most splits of a tile
    lea     rbx, [cb_gw_tns]
    lea     r14, [cb_meta_host + CB_SM_GW_NS]
    mov     r10, rsi
.l_ns:
    mov     eax, [r10 + 4]
    add     eax, [r10 + 12]
    add     eax, 127
    shr     eax, 7
    add     eax, r15d
    dec     eax
    xor     edx, edx
    div     r15d
    cmp     eax, ebp
    cmova   eax, ebp
    mov     [rbx + r12*4], eax
    cmp     eax, r13d
    cmova   r13d, eax
    mov     edx, [r10]              ; first row
    mov     r11d, [r10 + 12]
.l_row:
    mov     [r14 + rdx*4], eax
    inc     edx
    dec     r11d
    jnz     .l_row
    add     r10, 16
    inc     r12d
    cmp     r12d, ecx
    jb      .l_ns
    mov     r10, rdi
    test    r9d, r9d
    jnz     .l_split_major
    xor     r12d, r12d              ; tile by tile
.l_t:
    mov     eax, [rbx + r12*4]
    mov     edx, eax
    shl     edx, 21
    lea     r11d, [r12d * 2]
    or      edx, r11d
.l_ts:
    mov     [rdi], edx
    lea     r11d, [edx + 1]
    mov     [rdi + 4], r11d
    add     edx, (1 << 11)
    add     rdi, 8
    dec     eax
    jnz     .l_ts
    inc     r12d
    cmp     r12d, ecx
    jb      .l_t
    jmp     .l_out
.l_split_major:
    xor     r14d, r14d              ; split by split, kv head, then the tiles
.l_s:
    xor     r15d, r15d
.l_sk:
    xor     r12d, r12d
.l_st:
    mov     eax, [rbx + r12*4]
    cmp     r14d, eax
    jae     .l_st_next
    shl     eax, 21
    mov     edx, r14d
    shl     edx, 11
    or      eax, edx
    lea     edx, [r12d * 2]
    or      eax, edx
    or      eax, r15d
    mov     [rdi], eax
    add     rdi, 4
.l_st_next:
    inc     r12d
    cmp     r12d, ecx
    jb      .l_st
    inc     r15d
    cmp     r15d, MS_KV_PER_GPU
    jb      .l_sk
    inc     r14d
    cmp     r14d, r13d
    jb      .l_s
.l_out:
    mov     rax, rdi
    sub     rax, r10
    shr     rax, 2
    ret
.l_no:
    xor     eax, eax
    ret

; cb_build_gl(rsi = tiles, ecx = count): CB_SM_GL_MAP and CB_SM_GL_MRG for k_cb_attn_gl_bf16_ergo and its merge, zeros in
; CB_SM_GW_NS for the tiles' rows (the other merge kernel skips them) -> eax = r8d = workgroups, 0: not valid. Units of 32 keys;
; W = least number >= CB_GL_MIN_UNITS for which all workgroups fit into ergo_attn_gl; a tile gets n = ceil(units / W) splits a KV head, whose
; sizes differ by at most one unit. Keeps rsi, rcx, rbp.
cb_build_gl:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    push    rsi
    push    rcx
    cmp     ecx, 1023
    ja      .no
    xor     r12d, r12d              ; all units
    mov     r10, rsi
    mov     r11d, ecx
.sum:
    cmp     dword [r10 + 12], 8
    ja      .no
    mov     eax, [r10 + 4]
    add     eax, [r10 + 12]
    add     eax, 31
    shr     eax, 5
    jz      .no
    add     r12d, eax
    add     r10, 16
    dec     r11d
    jnz     .sum
    mov     r8d, [ergo_attn_gl]
    mov     eax, CB_GL_MAX_TGT
    cmp     r8d, eax
    cmova   r8d, eax
    mov     eax, CB_GL_MAX_WG       ; sum of 2 * ceil() <= target + 2 * tiles
    sub     eax, ecx
    sub     eax, ecx
    cmp     r8d, eax
    cmova   r8d, eax
    lea     eax, [r12d * 2]
    add     eax, r8d
    dec     eax
    xor     edx, edx
    div     r8d
    mov     edx, CB_GL_MIN_UNITS
    cmp     eax, edx
    cmovb   eax, edx
    mov     r15d, eax               ; W, raised until the workgroups fit into the target
.fit:
    xor     r9d, r9d
    mov     r10, rsi
    mov     r11d, ecx
.fit_t:
    mov     eax, [r10 + 4]
    add     eax, [r10 + 12]
    add     eax, 31
    shr     eax, 5
    add     eax, r15d
    dec     eax
    xor     edx, edx
    div     r15d
    lea     r9d, [r9 + rax*2]
    add     r10, 16
    dec     r11d
    jnz     .fit_t
    cmp     r9d, r8d
    jbe     .fit_ok
    lea     eax, [ecx * 2]
    cmp     r8d, eax
    jbe     .fit_ok                 ; one split a tile and KV head is more than the target
    inc     r15d
    jmp     .fit
.fit_ok:
    xor     r14d, r14d              ; most splits
    lea     rdi, [cb_meta_host + CB_SM_GL_MAP]
    lea     rbx, [cb_meta_host + CB_SM_GL_MRG]
.tile:
    mov     eax, [rsi + 4]
    add     eax, [rsi + 12]
    add     eax, 31
    shr     eax, 5
    mov     r10d, eax
    add     eax, r15d
    dec     eax
    xor     edx, edx
    div     r15d
    mov     r11d, eax               ; splits
    cmp     eax, r14d
    cmova   r14d, eax
    mov     eax, r10d
    xor     edx, edx
    div     r11d
    mov     r8d, eax                ; units a split
    mov     r9d, edx                ; splits with one more
    mov     ebp, [rsi + 12]
    shl     ebp, 16
    or      ebp, [rsi]              ; first row | rows << 16 | kv head << 20
    mov     r12d, MS_KV_PER_GPU
.kv:
    mov     [rbx], ebp
    mov     rax, rdi
    sub     rax, cb_meta_host + CB_SM_GL_MAP
    shr     rax, 4
    mov     [rbx + 4], eax          ; first workgroup
    mov     [rbx + 8], r11d
    mov     dword [rbx + 12], 0
    add     rbx, 16
    xor     r13d, r13d              ; first unit
    xor     r10d, r10d
.split:
    mov     [rdi], ebp
    mov     eax, [rsi + 8]
    mov     [rdi + 4], eax          ; block table row
    mov     eax, r8d
    cmp     r10d, r9d
    adc     eax, 0
    mov     edx, eax
    shl     edx, 16
    or      edx, r13d
    mov     [rdi + 8], edx
    add     r13d, eax
    mov     eax, [rsi + 4]
    mov     [rdi + 12], eax
    add     rdi, 16
    inc     r10d
    cmp     r10d, r11d
    jb      .split
    add     ebp, 1 << 20
    dec     r12d
    jnz     .kv
    mov     eax, [rsi]
    mov     edx, [rsi + 12]
.row:
    mov     dword [cb_meta_host + CB_SM_GW_NS + rax*4], 0
    inc     eax
    dec     edx
    jnz     .row
    add     rsi, 16
    dec     ecx
    jnz     .tile
    mov     rax, rbx
    sub     rax, cb_meta_host + CB_SM_GL_MRG
    shr     rax, 4
    mov     [cb_gl_n_mrg], eax
    lea     eax, [r14d + CB_GL_MRG_NS - 1]
    xor     edx, edx
    mov     ecx, CB_GL_MRG_NS
    div     ecx
    mov     edx, CB_GL_MRG_NW
    cmp     eax, edx
    cmova   eax, edx
    mov     [cb_gl_nw], eax
    mov     r8, rdi
    sub     r8, cb_meta_host + CB_SM_GL_MAP
    shr     r8, 4
    mov     eax, r8d
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     rcx
    pop     rsi
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_gw_attn: a global layer's attention through the step's work maps: [dequant of the prefill requests' pages], the
; decode / verify tiles, the prefill tiles beside them (disjoint rows: no barrier), one merge with the per-row split table.
; ebx = GPU, r14 = layer, rbp = CbGpuWs*, edi = M, esi = max_pages_req.
cb_gw_attn:
    push    r12
    push    r13
    sub     rsp, 24
    mov     [rsp + 0], edi
    lea     r12, [cb_gw_ka]
    mov     rdx, [cb_gw_dev + rbx*8]
    mov     [r12 + 0x00], rdx       ; O_part
    mov     rcx, CB_GW_PART_B
    add     rdx, rcx
    mov     [r12 + 0x20], rdx       ; ml_part
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [r12 + 0x08], rdx
    CB_KV_LPTR r9
    mov     rdx, [r9 + 0]
    mov     [r12 + 0x10], rdx       ; k_pool[il]
    mov     rdx, [r9 + 8]
    mov     [r12 + 0x18], rdx       ; v_pool[il]
    mov     rdx, [r9 + 16]
    mov     [r12 + 0x58], rdx       ; k_scale_pool[il]
    mov     rdx, [r9 + 24]
    mov     [r12 + 0x60], rdx       ; v_scale_pool[il]
    mov     [r12 + 0x28], esi       ; max_pages_req
    mov     dword [r12 + 0x30], 0   ; window: full causal
    mov     [r12 + 0x40], edi       ; M_total
    mov     rdx, [cb_bt_full_dev + rbx*8]
    mov     [r12 + 0x48], rdx
    cmp     dword [cb_gw_n_pf], 0
    je      .dq_done
    cmp     dword [cb_n_dq], 0
    je      .dq_done
    KSTAG   PH_ATTN
    mov     edi, ebx                ; FP8 pages -> bf16 scratch (barrier: after the rope / KV write)
    mov     rsi, r12
    call    cb_kv_dequant_disp
.dq_done:
    mov     r13d, 32 | 1            ; prefill: work map, 16-token tiles
    cmp     dword [cb_gl_n], 0
    je      .dec_q8
    KSTAG   PH_ATTN_DEC
    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [r12 + 0x00]
    mov     rcx, CB_GL_O_OFF
    add     rcx, rdx
    mov     [rax + 0x00], rcx       ; O partials
    mov     rcx, CB_GL_ML_OFF
    add     rcx, rdx
    mov     [rax + 0x08], rcx       ; (m, l) partials
    mov     rdx, [r12 + 0x08]
    mov     [rax + 0x10], rdx       ; q_rot
    mov     rdx, [r12 + 0x10]
    mov     [rax + 0x18], rdx       ; k_pool[il]
    mov     rdx, [r12 + 0x18]
    mov     [rax + 0x20], rdx       ; v_pool[il]
    mov     rdx, [r12 + 0x58]
    mov     [rax + 0x28], rdx       ; k_scale_pool[il]
    mov     rdx, [r12 + 0x60]
    mov     [rax + 0x30], rdx       ; v_scale_pool[il]
    mov     rdx, [r12 + 0x48]
    mov     [rax + 0x38], rdx       ; block table
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_GL_MAP
    mov     [rax + 0x40], rdx
    mov     edx, [r12 + 0x28]
    mov     [rax + 0x48], edx       ; max_pages_req
    mov     dword [rax + 0x4C], 0
    mov     [rsp + 16], rax
    mov     edi, ebx
    mov     esi, CK_ATTN_GL
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, [rsp + 16]
    mov     ecx, [cb_gl_n]
    shl     ecx, 5
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d                ; LDS: the descriptor's
    call    kfd_mgpu_enqueue
    jmp     .dec_out
.dec_q8:
    mov     ecx, [cb_gw_n_dec]
    test    ecx, ecx
    jz      .pf
    KSTAG   PH_ATTN_DEC
    shr     ecx, 1
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     rax, [rdx + CB_SM_GW_DEC]
    mov     [cb_gw_map], rax
    mov     eax, [cb_gw_dec_off]
    add     rdx, rax
    mov     edi, ebx
    mov     rsi, r12
    mov     r8d, 1
    mov     r9d, 32
    call    cb_attn_bf16_disp
.dec_out:
    cmp     dword [ergo_pf_overlap], 0
    je      .pf
    or      r13d, 2                 ; the prefill tiles start beside the decode tiles
.pf:
    mov     ecx, [cb_gw_n_pf]
    test    ecx, ecx
    jz      .merge
    KSTAG   PH_ATTN
    shr     ecx, 1
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     rax, [rdx + CB_SM_GW_PF]
    mov     [cb_gw_map], rax
    mov     eax, CB_SM_ATTN_PF_TILES
    cmp     dword [cb_n_dq], 0
    je      .pf_go
    or      r13d, 4 | 8             ; bf16kv
    cmp     dword [ergo_attn_bf16kv], 2
    jne     .pf_go
    and     r13d, ~8                ; 32-token tiles
    mov     eax, CB_SM_ATTN_PF32_TILES
.pf_go:
    add     rdx, rax
    mov     edi, ebx
    mov     rsi, r12
    mov     r8d, 1
    mov     r9d, r13d
    call    cb_attn_bf16_disp
.merge:
    KSTAG   PH_MERGE
    cmp     dword [cb_gl_n], 0
    je      .merge_rows
    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [r12 + 0x00]
    mov     rcx, CB_GL_O_OFF
    add     rcx, rdx
    mov     [rax + 0x08], rcx       ; O partials
    mov     rcx, CB_GL_ML_OFF
    add     rcx, rdx
    mov     [rax + 0x10], rcx       ; (m, l) partials
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_GL_MRG
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], 0
    mov     edx, [cb_gl_nw]
    mov     [rax + 0x24], edx
    mov     qword [rax + 0x28], 0
    mov     [rsp + 16], rax
    mov     edi, ebx
    mov     esi, CK_ATTN_GL_MERGE
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, [rsp + 16]
    mov     r8d, [cb_gl_nw]
    shl     r8d, 5                  ; one wave32 each
    mov     ecx, [cb_gl_n_mrg]
    shl     ecx, 5                  ; 4 row blocks x 8 d-blocks
    imul    ecx, r8d
    mov     edi, ebx
    xor     r9d, r9d                ; LDS: the descriptor's
    call    kfd_mgpu_enqueue
    cmp     dword [cb_gw_n_pf], 0
    je      .merge_done
    ; the prefill tiles' merge (disjoint rows; it skips rows of 0 splits) runs beside it
    mov     edi, ebx
    call    .own_line
.merge_rows:
    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [r12 + 0x00]
    mov     [rax + 0x08], rdx       ; O_part
    mov     rdx, [r12 + 0x20]
    mov     [rax + 0x10], rdx       ; ml_part
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_GW_NS
    mov     [rax + 0x18], rdx       ; splits of every row
    mov     ecx, [rsp + 0]
    imul    ecx, ecx, MS_Q_PER_GPU
    mov     [rax + 0x20], ecx       ; total_heads = M * 16
    mov     dword [rax + 0x24], CB_GW_MAX_NS
    mov     qword [rax + 0x28], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_MERGE
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 0]
    imul    ecx, ecx, (MS_Q_PER_GPU * 32)
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    cmp     dword [cb_gl_n], 0
    jne     .merge_nobar
    call    kfd_mgpu_enqueue
    jmp     .merge_done
.merge_nobar:
    call    kfd_mgpu_enqueue_nobar
.merge_done:
    add     rsp, 24
    pop     r13
    pop     r12
    ret
; edi = GPU: the next kernarg block starts on a 128 B line of its own
.own_line:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    test    qword [cb_ws + rax + CbGpuWs.ka_cursor], 64
    jz      .own_ok
    mov     esi, 64
    call    cb_alloc_ka
.own_ok:
    ret

; cb_kv_dequant_disp: k_cb_kv_dequant_bf16_ergo over this step's cb_dq_pages scratch pages (barrier).
; edi = GPU, rsi = the layer's Muse attention kernarg (0x10 / 0x18 K / V pool, 0x28 max_pages_req, 0x48 bt,
; 0x58 / 0x60 K / V scales).
cb_kv_dequant_disp:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [r12 + 0x48]
    mov     [rax + 0x00], rdx       ; bt
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_DQ_LIST
    mov     [rax + 0x08], rdx       ; list
    mov     rdx, [r12 + 0x10]
    mov     [rax + 0x10], rdx       ; k_pool[il]
    mov     rdx, [r12 + 0x18]
    mov     [rax + 0x18], rdx       ; v_pool[il]
    mov     rdx, [r12 + 0x58]
    mov     [rax + 0x20], rdx       ; k_scale_pool[il]
    mov     rdx, [r12 + 0x60]
    mov     [rax + 0x28], rdx       ; v_scale_pool[il]
    mov     rdx, [cb_dq_kv_dev + rbx*8]
    mov     [rax + 0x30], rdx       ; bf16 K scratch
    add     rdx, CB_DQ_PLANE_B
    mov     [rax + 0x38], rdx       ; bf16 V scratch
    add     rdx, CB_DQ_PLANE_B
    mov     [rax + 0x40], rdx       ; bt2
    mov     edx, [cb_n_dq]
    mov     [rax + 0x48], edx
    mov     edx, [r12 + 0x28]
    mov     [rax + 0x4C], edx       ; mpr
    mov     r13, rax
    mov     edi, ebx
    mov     esi, CK_KV_DEQUANT_BF16
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r13
    mov     ecx, [cb_dq_pages]
    shl     ecx, 8                  ; a workgroup (256) a page
    mov     edi, ebx
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_attn_bf16_disp: one BF16-compute attention dispatch, k_cb_attn_bf16_q8_ergo / _q16_ergo (PF kernarg, 112 B).
; edi = GPU, rsi = the layer's Muse attention kernarg (0x00 out, 0x08 q, 0x10 / 0x18 K / V pool, 0x20 ml,
; 0x28 max_pages_req, 0x30 window, 0x40 M_total, 0x48 bt, 0x58 / 0x60 K / V scales), rdx = tile list (device),
; ecx = n_tiles, r8d = n_splits (0 = fused BF16 out), r9d = bit 0: q16 (16-token tiles) else q8, bit 1: no barrier,
; bit 2: bf16kv (the cb_dq_kv_dev scratch and bt2 that k_cb_kv_dequant_bf16_ergo wrote): bit 3: 16-token tiles
; (k_cb_attn_bf16kv_q16_ergo), else 32-token tiles (_q32_ergo). bit 5: work map [cb_gw_map] (then ecx * r8d = half the
; map's workgroups and the splits come from the map). bit 6: k_cb_attn_swa_w16_ergo / _w32_ergo (the same kernarg; tiles of at
; most 8 rows, a window, BF16 pools, r8d = 0).
cb_attn_bf16_disp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     r15d, r8d
    mov     ebp, r9d
    mov     eax, ebx                ; kernarg on its own 128 B line (the no-barrier dispatch has no acquire fence)
    imul    rax, rax, CbGpuWs_size
    test    qword [cb_ws + rax + CbGpuWs.ka_cursor], 64
    jz      .ka_al
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
.ka_al:
    mov     edi, ebx
    mov     esi, CB_PF_KA
    call    cb_alloc_ka
    mov     rdx, [r12 + 0x00]
    mov     [rax + 0x00], rdx       ; O_part / BF16 out
    xor     edx, edx
    test    r15d, r15d
    jz      .ka_ml
    mov     rdx, [r12 + 0x20]
.ka_ml:
    mov     [rax + 0x08], rdx       ; ml_part (0 when fused)
    mov     rdx, [r12 + 0x08]
    mov     [rax + 0x10], rdx       ; q_rot
    mov     rdx, [r12 + 0x10]
    mov     [rax + 0x18], rdx       ; k_pool[il]
    mov     rdx, [r12 + 0x18]
    mov     [rax + 0x20], rdx       ; v_pool[il]
    mov     rdx, [r12 + 0x58]
    mov     [rax + 0x28], rdx       ; k_scale_pool[il]
    mov     rdx, [r12 + 0x60]
    mov     [rax + 0x30], rdx       ; v_scale_pool[il]
    mov     rdx, [r12 + 0x48]
    mov     [rax + 0x38], rdx       ; block table
    mov     [rax + 0x40], r13       ; tiles
    mov     dword [rax + 0x48], CB_KV_FULL_PAGES ; (unused by the kernels)
    mov     edx, [r12 + 0x28]
    mov     [rax + 0x4C], edx       ; max_pages_req
    mov     edx, [r12 + 0x30]
    mov     [rax + 0x50], edx       ; window
    mov     edx, [r12 + 0x40]
    mov     [rax + 0x54], edx       ; M_total
    mov     [rax + 0x58], r15d      ; n_splits (0 = fused)
    mov     dword [rax + 0x5C], 0
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0
    test    ebp, 32
    jz      .ka_nomap
    mov     dword [rax + 0x58], 2   ; partial output; the split counts are in the map
    mov     rdx, [cb_gw_map]
    mov     [rax + 0x60], rdx
.ka_nomap:
    test    ebp, 4
    jz      .ka_pool
    mov     rdx, [cb_dq_kv_dev + rbx*8]
    mov     [rax + 0x18], rdx       ; bf16 K scratch
    add     rdx, CB_DQ_PLANE_B
    mov     [rax + 0x20], rdx       ; bf16 V scratch
    add     rdx, CB_DQ_PLANE_B
    mov     [rax + 0x38], rdx       ; bt2
    mov     qword [rax + 0x28], 0
    mov     qword [rax + 0x30], 0
    jmp     .ka_done
.ka_pool:
    cmp     qword [r12 + 0x58], 0
    jne     .ka_done
    or      ebp, 16                 ; BF16 pool (sliding-window layer): k_cb_attn_bf16kvw_*
.ka_done:
    mov     r12, rax
    mov     edi, ebx
    test    ebp, 64
    jz      .kw_no
    mov     esi, CK_SWA_WAVE
    shl     r14d, 8                 ; 2 KV heads x 4 waves of 32
    cmp     r14d, SWW_W16_TILES << 8
    jbe     .kw_go
    inc     esi
    shr     r14d, 1                 ; 2 waves
.kw_go:
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    mov     r8d, 32
    xor     r9d, r9d
    mov     edi, ebx
    jmp     .gdone
.kw_no:
    mov     esi, CK_ATTN_BF16W_Q8
    test    ebp, 16
    jz      .kpool8
    test    ebp, 1
    jz      .kq
    mov     esi, CK_ATTN_BF16W_Q16
    jmp     .kq
.kpool8:
    mov     esi, CK_ATTN_BF16_Q8
    test    ebp, 4
    jz      .kq8
    mov     esi, CK_ATTN_BF16KV
    test    ebp, 8
    jz      .kq
    mov     esi, CK_ATTN_BF16KV_Q16
    jmp     .kq
.kq8:
    test    ebp, 1
    jz      .kq
    mov     esi, CK_ATTN_BF16_Q16
.kq:
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r15d
    cmp     ecx, 1
    adc     ecx, 0                  ; max(n_splits, 1)
    imul    ecx, r14d
    mov     edi, ebx
    test    ebp, 16
    jz      .gpool8
    mov     r8d, 64                 ; 2 waves (q8) / 4 waves (q16)
    test    ebp, 1
    jz      .gw
    mov     r8d, 128
.gw:
    imul    ecx, ecx, MS_KV_PER_GPU
    imul    ecx, r8d
    mov     r9d, CB_ATTN_BF16W_LDS
    jmp     .gdone
.gpool8:
    test    ebp, 4
    jnz     .gkv
    test    ebp, 1
    jnz     .g16
    imul    ecx, ecx, (MS_KV_PER_GPU * CB_ATTN_BF16_Q8_BLOCK)
    mov     r8d, CB_ATTN_BF16_Q8_BLOCK
    mov     r9d, CB_ATTN_BF16_Q8_LDS
    jmp     .gdone
.g16:
    imul    ecx, ecx, (MS_KV_PER_GPU * CB_ATTN_BF16_Q16_BLOCK)
    mov     r8d, CB_ATTN_BF16_Q16_BLOCK
    mov     r9d, CB_ATTN_BF16_Q16_LDS
    jmp     .gdone
.gkv:
    test    ebp, 8
    jz      .gkv32
    imul    ecx, ecx, (MS_KV_PER_GPU * CB_ATTN_BF16KV_Q16_BLOCK)
    mov     r8d, CB_ATTN_BF16KV_Q16_BLOCK
    mov     r9d, CB_ATTN_BF16KV_Q16_LDS
    jmp     .gdone
.gkv32:
    imul    ecx, ecx, (MS_KV_PER_GPU * CB_ATTN_BF16KV_BLOCK)
    mov     r8d, CB_ATTN_BF16KV_BLOCK
    mov     r9d, CB_ATTN_BF16KV_LDS
.gdone:
    test    ebp, 2
    jnz     .nobar
    call    kfd_mgpu_enqueue
    jmp     .out
.nobar:
    call    kfd_mgpu_enqueue_nobar
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_shq2_set(r12 = CbFwdArgs*): [cb_shq2_now] = 1 when this step's shared expert goes to the second queue: token-parallel
; steps, not the stamped ones (stamps serialize one queue). Preserves every register.
cb_shq2_set:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    xor     edx, edx
    cmp     dword [ergo_sh_q2], 0
    je      .set
    cmp     dword [g_q2_on], 0
    je      .set
    cmp     dword [ergo_ar_ov], 0
    jne     .set
    cmp     dword [cb_ks_on], 0
    jne     .set
    mov     ecx, [ergo_shtp_min_m]
    test    ecx, ecx
    jz      .set
    cmp     [r12 + CbFwdArgs.M], ecx
    jb      .set
    mov     ecx, [r12 + CbFwdArgs.M]
    cmp     ecx, [ergo_shq2_max]
    ja      .set
    xor     edi, edi
    mov     esi, 1
    call    ergo_get_layer          ; whole shared weights loaded? (clobbers rax rcx)
    cmp     qword [rax + ErgoLayer.shared_dn_full], 0
    je      .set
    mov     edx, 1
.set:
    mov     [cb_shq2_now], edx
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; cb_ov_next_sig(edi = g) -> rax = the next amd_signal_t of GPU g's ring (clobbers rcx)
cb_ov_next_sig:
    mov     ecx, edi
    mov     eax, [cb_sig_cur + rcx*4]
    inc     dword [cb_sig_cur + rcx*4]
    and     eax, (CB_SIG_N - 1)
    shl     rax, 6
    shl     rcx, 18                 ; CB_SIG_N * 64
    add     rax, rcx
    add     rax, [cb_sig_pool]
    ret

; cb_shq2_start(edi = g, rsi = CbGpuWs*, rdx = ErgoLayer*, ecx = M): the token-parallel shared expert of GPU g (rows r0 .. r0 + n - 1,
; see .shtp_g) on the second queue. It starts once the packet before (the router GEMM, whose barrier waited for x_bf16) has
; launched; cb_ov_sig[g] fires when the normed-output source sh_f32 is complete. n = 0: nothing is enqueued.
cb_shq2_start:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     rbp, rsi
    mov     r15, rdx
    lea     eax, [rcx + 3]
    shr     eax, 2                  ; q = ceil(M / 4)
    mov     r12d, eax
    imul    r12d, ebx
    cmp     r12d, ecx
    cmova   r12d, ecx               ; r0 = min(M, g q)
    sub     ecx, r12d
    cmp     ecx, eax
    cmova   ecx, eax
    mov     r13d, ecx               ; n = min(M - r0, q)
    test    r13d, r13d
    jz      .out
    mov     edi, ebx
    call    cb_ov_next_sig
    mov     r14, rax
    mov     edi, ebx
    mov     rsi, r14
    call    kfd_mgpu_signal_nobar   ; queue A: no barrier bit, processed right after the router GEMM's launch
    mov     edi, ebx
    mov     esi, 1
    call    kfd_mgpu_select_queue
    mov     edi, ebx
    mov     rsi, r14
    call    kfd_mgpu_wait_sig
%ifdef ERGO_MOE_TEP4
    mov     edi, ebx
    mov     rsi, rbp
    mov     rdx, r15
    mov     ecx, r12d
    mov     r8d, r13d
    mov     r9d, 1                  ; queue A's quantization may not have run yet
    call    cb_disp_sh_new
    test    eax, eax
    jnz     .sig
%endif
    mov     dword [cb_dg_alt], 1    ; own split-K scratch (the router GEMM runs beside)
    mov     rcx, [rbp + CbGpuWs.x_bf16]
    mov     eax, r12d
    shl     rax, 14                 ; BF16 row = 16 KiB
    add     rcx, rax
    mov     r10, [r15 + ErgoLayer.shared_up_full]
    CB_DENSE DG_L0UP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], rcx, r10, r13d   ; relu(y)^2 -> bf16 [n, 8192]
    mov     r10, [r15 + ErgoLayer.shared_dn_full]
    CB_DENSE DG_L0DN, ebx, [rbp + CbGpuWs.sh_f32], [rbp + CbGpuWs.ffn_mid_bf16], r10, r13d   ; bf16 [n, 8192]
    mov     dword [cb_dg_alt], 0
.sig:
    mov     edi, ebx
    call    cb_ov_next_sig
    mov     [cb_ov_sig + rbx*8], rax
    mov     edi, ebx
    mov     rsi, rax
    call    kfd_mgpu_signal
    mov     edi, ebx
    xor     esi, esi
    call    kfd_mgpu_select_queue
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Pieces of the small-step MoE layer (ergo_cb_forward: ebx = g, rbp = CbGpuWs*, [rsp + 8] = M, [rsp + 24] = ErgoLayer*)
; Shared down without a barrier -> rows M..2M-1 of the all-reduce input, or (cb_ar_ps_now) the AG inboxes of all GPUs
%macro CB_SH_DN_BESIDE 0
    KSTAG   PH_SH_DN
    mov     dword [cb_dg_nobar], 1
    mov     dword [cb_dg_alt], 1
    mov     ecx, [cb_ar_ps_now]
    mov     [cb_dg_push], ecx
    test    ecx, ecx
    jz      %%slot_ok
    test    ebx, ebx
    jnz     %%slot_ok
    call    cb_next_ag_slot         ; same slot on every GPU
    mov     [cb_apa_slot], eax
%%slot_ok:
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_dn]
    mov     r11, [cb_p2p_a + rbx*8]
    mov     eax, [rsp + 8]
    shl     rax, 14                 ; BF16 row = 16 KiB
    add     r11, rax
    mov     eax, [rsp + 8]
    CB_DENSE DG_SHDN, ebx, r11, [rbp + CbGpuWs.ffn_mid_bf16], r10, eax
    mov     dword [cb_dg_nobar], 0
    mov     dword [cb_dg_alt], 0
    mov     dword [cb_dg_push], 0
%endmacro
; All-reduce of those rows + the shared expert's output RMSNorm -> sh_f32 (the FFN tail adds it): with a barrier, or without
; one right behind the pushing down projection (cb_ar_ps_now)
%macro CB_SH_AR_NORM 0
    KSTAG   PH_AR_SH
    test    ebx, ebx
    jnz     %%slot_ok
    cmp     dword [cb_ar_ps_now], 0
    jne     %%slot_ok
    call    cb_ar_begin             ; same inbox slots on every GPU
%%slot_ok:
    mov     r8, [rsp + 24]
    mov     eax, [rsp + 8]
    shl     rax, 14                 ; BF16 row = 16 KiB
    add     rax, [cb_p2p_a + rbx*8]
    mov     [cb_at + CbAt.in], rax
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [cb_at + CbAt.res], rdx
    mov     rdx, [r8 + ErgoLayer.shared_out_norm]
    mov     [cb_at + CbAt.pw], rdx
    mov     edi, ebx
    mov     edx, [rsp + 8]
    cmp     dword [cb_ar_ps_now], 0
    jne     %%pushed
    mov     esi, CK_AR2_NORM
    call    cb_disp_ar_tail
    jmp     %%done
%%pushed:
    mov     esi, CK_AR1P_NORM
    mov     ecx, [cb_apa_slot]
    lea     r9, [cb_at]
    call    cb_disp_ar1p
%%done:
%endmacro
; eax = 1 when that all-reduce has company
%macro CB_RF_DN_BESIDE 0
    xor     eax, eax
    cmp     [cb_ar_ps_now], eax         ; (then no barrier separates it from the up pass)
    jne     %%ret
    mov     eax, [cb_rf_now]
    and     eax, [cb_sm_ov_now]
    and     eax, [cb_ar_tail_now]
%%ret:
%endmacro

; ============================================================================
; i32 ergo_cb_forward(rdi = const CbFwdArgs *args) -> eax = 0 or < 0
; 64-layer ragged paged continuous-batching Ergo forward (TP4/EP4)
; ============================================================================
ergo_cb_forward:
muse_cb_forward_816b:
    mov     dword [cb_mono_allow], 1
    push    rdi
    call    cb_forward_inner
    pop     rdi
    cmp     eax, -CB_MONO_RETRY
    jne     .done
    push    rdi                     ; a monokernel failed and the queues are empty: the same step again on today's kernels
    call    cb_mono_recover
    pop     rdi
    mov     dword [cb_mono_allow], 0
    push    rdi
    call    cb_forward_inner
    pop     rdi
.done:
    ret

cb_forward_inner:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88
    ; Stack locals:
    ; [rsp+0]  = CbFwdArgs*
    ; [rsp+8]  = M
    ; [rsp+12] = n_tiles
    ; [rsp+16] = num_moe_slots
    ; [rsp+20] = max_pages_req
    ; [rsp+24] = ErgoLayer* (cur layer, cur GPU)
    ; [rsp+32] = n_splits (attention)
    ; [rsp+40] = sm_base (cb_shared_meta)
    ; [rsp+48] = n_lm
    ; [rsp+52] = lm_start_tok
    ; [rsp+56] = next-norm weight (FFN tail) / scratch
    ; [rsp+64] = shared expert folded into the routed all-reduce (1) / 0
    ; [rsp+72] = tep4 log2(BM), [rsp+76] = tep4 max_tiles (ERGO_MOE_TEP4)
    mov     [rsp + 0], rdi

    call    ergo_cb_init
    test    eax, eax
    js      .ret

    mov     r12, [rsp + 0]
    mov     eax, [r12 + CbFwdArgs.M]
    test    eax, eax
    jle     .err_inval
    cmp     eax, CB_MAX_M
    ja      .err_inval
    mov     [rsp + 8], eax
    xor     edx, edx                ; small-step overlap: only where the shared expert folds into the routed all-reduce
    cmp     dword [ergo_sm_ov], 0
    je      .sm_ov_set
    cmp     eax, CB_SM_OV_MAX_M
    ja      .sm_ov_set
    mov     ecx, [ergo_shtp_min_m]
    test    ecx, ecx
    jz      .sm_ov_on
    cmp     eax, ecx
    jae     .sm_ov_set
.sm_ov_on:
    mov     edx, 1
.sm_ov_set:
    mov     [cb_sm_ov_now], edx
    xor     edx, edx                ; fused all-reduce + tail: TP4, no F32 copy of the normed input wanted
%ifdef ERGO_MOE_TEP4
    cmp     dword [g_n_gpus], 4
    jne     .at_set
    cmp     dword [ergo_blend_f32], 0
    jne     .at_set
    mov     edx, [ergo_ar_tail]
.at_set:
%endif
    mov     [cb_ar_tail_now], edx
    xor     ecx, ecx                ; pushed partials: part of the fused path, and not with the fault injection (it withholds
    mov     [cb_ar_pa_now], ecx     ; the tail of rank 3 only)
    mov     [cb_ar_pf_now], ecx
    mov     [cb_ar_ps_now], ecx
    test    edx, edx
    jz      .push_set
    cmp     dword [ergo_fault_lamp_skip], 0
    jne     .push_set
    cmp     dword [ergo_dense_gl], 0
    je      .pa_set
    cmp     eax, 256                ; CK_DG_6..9: the o_proj images with a push build
    ja      .pa_set
    cmp     eax, [ergo_ar_push_attn]
    ja      .pa_set
    mov     dword [cb_ar_pa_now], 1
.pa_set:
    cmp     dword [cb_sm_ov_now], 0 ; the shared expert's normed rows come as an addend (sh_f32)
    je      .push_set
    cmp     eax, [ergo_ar_push_ffn]
    ja      .push_set
    mov     dword [cb_ar_pf_now], 1
.push_set:
    cmp     dword [cb_sm_ov_now], 0
    je      .ps_set
    test    edx, edx
    jz      .ps_set
    cmp     dword [ergo_fault_lamp_skip], 0
    jne     .ps_set
    cmp     dword [ergo_dense_gl], 0
    je      .ps_set
    cmp     eax, 256                ; CK_DG_6..9 again
    ja      .ps_set
    cmp     eax, [ergo_ar_push_sh]
    ja      .ps_set
    mov     dword [cb_ar_ps_now], 1
.ps_set:
    xor     ecx, ecx                ; partials pushed to their owners: the fused tail's conditions again
    mov     [cb_ar_oa_now], ecx
    mov     [cb_ar_of_now], ecx
    test    edx, edx
    jz      .own_set
    cmp     eax, CB_AR2P_MAX_M
    ja      .own_set
    cmp     dword [ergo_fault_lamp_skip], 0
    jne     .own_set
    cmp     dword [ergo_dense_gl], 0
    je      .oa_set
    cmp     dword [cb_ar_pa_now], 0
    jne     .oa_set
    cmp     eax, [ergo_ar_own_attn]
    ja      .oa_set
    mov     dword [cb_ar_oa_now], 1
.oa_set:
    cmp     dword [cb_sm_ov_now], 0
    jne     .own_set
    cmp     dword [ergo_ar_ov], 0   ; (the row-chunked all-reduce)
    jne     .own_set
    mov     ecx, [ergo_shtp_min_m]  ; token-parallel shared expert only
    test    ecx, ecx
    jz      .own_set
    cmp     eax, ecx
    jb      .own_set
    cmp     eax, [ergo_ar_own_ffn]
    ja      .own_set
    mov     dword [cb_ar_of_now], 1
.own_set:
    mov     ecx, [r12 + CbFwdArgs.n_tiles]
    test    ecx, ecx
    jle     .err_inval
    cmp     ecx, CB_MAX_ATTN_TILES
    ja      .err_inval
    mov     [rsp + 12], ecx
    mov     ecx, [r12 + CbFwdArgs.max_reqs]
    cmp     ecx, CB_MAX_REQS
    ja      .err_inval
    mov     ecx, [r12 + CbFwdArgs.max_pages_req]
    cmp     ecx, CB_MAX_PAGES_REQ
    ja      .err_inval
    mov     [rsp + 20], ecx

%if (((CB_MAX_M * 8 + 15) >> 4) + MS_EXPERTS_PER_GPU) > CB_MAX_TILES
    %error "CB_MAX_TILES is smaller than worst-case M16 tile count for CB_MAX_M"
%endif
    mov     ecx, eax
    shl     ecx, 3
    add     ecx, 15
    shr     ecx, 4
    add     ecx, MS_EXPERTS_PER_GPU
    cmp     ecx, CB_MAX_TILES
    ja      .err_inval
    mov     [rsp + 16], ecx
%ifdef ERGO_MOE_TEP4
    ; tep4 expert tiles: [rsp+72] = log2(BM) (5 from ERGO_T4_M32_MIN_M rows, 6 from ERGO_T4_M64_MIN_M, else 4),
    ; [rsp+76] = max_tiles = min((P + 64 (BM-1)) >> log2 BM, 64 ceil(M / BM), P), P = 8M
    ; (tiles = sum over <= 64 hit experts of ceil(rows / BM); rows <= M an expert; >= 1 a tile)
    mov     eax, [rsp + 8]
    mov     edx, ERGO_T4_M32_MIN_M
    mov     esi, ERGO_T4_M64_MIN_M
    cmp     dword [ergo_moe_df], 0
    je      .t4_bm_lim
    mov     edx, ERGO_T4_DF_M32_MIN_M
    mov     esi, ERGO_T4_DF_M64_MIN_M
.t4_bm_lim:
    mov     dword [cb_mf_now], 0
    mov     ecx, [ergo_moe_fused]   ; fused up + down: from this many rows, always in 64-row tiles; not beside the fused router
    test    ecx, ecx                ; (which has no 64-row buckets) or in the steps that overlap the shared expert with the up pass
    jz      .t4_bm_mf
    cmp     dword [cb_sm_ov_now], 0
    jne     .t4_bm_mf
    cmp     eax, CB_RF_MAX_M
    jbe     .t4_bm_mf
    cmp     eax, ecx
    jb      .t4_bm_mf
    mov     dword [cb_mf_now], 1
    mov     edx, eax                ; both limits <= M
    mov     esi, eax
.t4_bm_mf:
    mov     ecx, 4
    cmp     eax, edx
    jb      .t4_bm_ok
    mov     ecx, 5
    cmp     eax, esi
    jb      .t4_bm_ok
    mov     ecx, 6
.t4_bm_ok:
    mov     [rsp + 72], ecx
    mov     r9d, 1
    shl     r9d, cl
    lea     r10d, [r9d - 1]         ; BM - 1
    lea     r11d, [eax * 8]         ; P
    mov     edx, r10d
    shl     edx, 6
    add     edx, r11d
    shr     edx, cl                 ; T1
    lea     esi, [eax + r10d]
    shr     esi, cl
    shl     esi, 6                  ; T2
    cmp     edx, esi
    cmova   edx, esi
    cmp     edx, r11d
    cmova   edx, r11d
    mov     [rsp + 76], edx
%endif

    ; LM row count (validated before any GPU work)
    mov     dword [rsp + 48], 0
    mov     dword [rsp + 52], 0
    cmp     qword [r12 + CbFwdArgs.out_preds], 0
    je      .lm_cnt_done
    cmp     qword [r12 + CbFwdArgs.lm_row_idx], 0
    je      .lm_contig_cnt
    mov     ecx, [r12 + CbFwdArgs.n_lm]
    jmp     .lm_cnt_chk
.lm_contig_cnt:
    mov     edx, [r12 + CbFwdArgs.lm_start_tok]
    cmp     edx, eax
    jae     .err_inval
    mov     [rsp + 52], edx
    mov     ecx, eax
    sub     ecx, edx
.lm_cnt_chk:
    cmp     ecx, CB_MAX_LM_ROWS
    ja      .err_inval
    mov     [rsp + 48], ecx
.lm_cnt_done:

    ; Validate token ids (the host gathers embedding rows by id)
    mov     rsi, [r12 + CbFwdArgs.tok_ids]
    xor     ecx, ecx
.tok_chk:
    cmp     ecx, eax
    jge     .tok_ok
    cmp     dword [rsi + rcx*4], MS_VOCAB
    jae     .err_inval
    inc     ecx
    jmp     .tok_chk
.tok_ok:
    mov     rdi, r12
    mov     esi, [rsp + 48]
    call    cb_kstamp_begin         ; sampled steps: arm per-kernel stamps (preserves all)
    call    cb_shq2_set             ; [cb_shq2_now] from M (r12 = CbFwdArgs)
    xor     edx, edx                ; scatter + shared rows in one kernel: only where the shared expert is on the second queue
%ifdef ERGO_MOE_TEP4
    mov     eax, [rsp + 8]
    cmp     eax, [ergo_scat_shadd]
    ja      .ssa_set
    cmp     dword [cb_ar_of_now], 0 ; CK_SCAT_OPUSH does both already
    jne     .ssa_set
    mov     edx, [cb_shq2_now]
.ssa_set:
%endif
    mov     [cb_ssa_now], edx
    xor     eax, eax                ; fused router: 16- or 32-row tiles, up to CB_RF_MAX_M rows, scratch allocated, and not
%ifdef ERGO_MOE_TEP4                ; beside the second queue (which starts behind the router GEMM)
    cmp     dword [ergo_router_fused], 0
    je      .rf_set
    cmp     dword [cb_shq2_now], 0
    jne     .rf_set
    cmp     dword [rsp + 8], CB_RF_MAX_M
    ja      .rf_set
    cmp     dword [rsp + 72], 5
    ja      .rf_set
    cmp     qword [cb_ws + CbGpuWs.rf_cur], 0
    je      .rf_set
    mov     eax, 1
.rf_set:
%endif
    mov     [cb_rf_now], eax
    xor     edx, edx                ; large steps: the same with k_cb_router_big_ergo (it may run beside the second queue)
%ifdef ERGO_MOE_TEP4
    test    eax, eax
    jnz     .rb_set
    cmp     dword [cb_sm_ov_now], 0
    jne     .rb_set
    mov     eax, [rsp + 8]
    cmp     eax, [ergo_router_big]
    ja      .rb_set
    cmp     eax, CB_RB_MAX_M
    ja      .rb_set
    cmp     eax, CB_RB_MIN_M
    jb      .rb_set
    cmp     qword [cb_ws + CbGpuWs.rb_cur], 0
    je      .rb_set
    mov     edx, 1
.rb_set:
%endif
    mov     [cb_rb_now], edx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cb_prof], rax

    ; Upload tok_ids, tok_meta, attn_tiles (+ LM row map) -> coherent GTT slab
    lea     r13, [cb_meta_host]     ; host staging; cb_publish_meta writes each GPU's VRAM copy
    mov     [rsp + 40], r13

    lea     rdi, [r13 + CB_SM_TOK_IDS]
    mov     rsi, [r12 + CbFwdArgs.tok_ids]
    mov     ecx, [rsp + 8]
    rep     movsd

    lea     rdi, [r13 + CB_SM_TOK_META]
    mov     rsi, [r12 + CbFwdArgs.tok_meta]
    mov     ecx, [rsp + 8]
    rep     movsq

    lea     rdi, [r13 + CB_SM_ATTN_TILES]
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    shl     ecx, 1                  ; 16B = 2 qwords per AttnTileDesc
    rep     movsq

    ; Prefill attention tiles: a request with more than one 8-row tile (a prefill chunk) has its tiles
    ; merged into tiles of up to CB_PF_TILE_Q tokens for k_cb_gqa_pf_fp8_ergo. Single-tile requests
    ; (decodes: 1 row; speculative verify: K + 1 rows) go to a second list for decodev (all <= 2 rows)
    ; or pairv (cb_dec_maxm > 2). Steps without a multi-tile request keep the single list.
    ; Scratch: rbx/r14 are set again before their next use (emb loop, layer loop).
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    xor     edx, edx
.tile_max:
    mov     eax, [rsi + 12]
    cmp     edx, eax
    cmovb   edx, eax
    add     rsi, 16
    dec     ecx
    jg      .tile_max
    mov     [cb_tile_maxm], edx
    mov     dword [cb_n_pf_tiles], 0
    mov     dword [cb_n_dec_tiles], 0
    mov     dword [cb_dec_maxm], 0
    cmp     dword [ergo_attn_pf], 0
    je      .pf_split_done
    mov     eax, [rsp + 8]
    cmp     eax, [rsp + 12]
    je      .pf_split_done          ; every tile one row
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    lea     rdi, [r13 + CB_SM_ATTN_PF_TILES]
    lea     r8, [r13 + CB_SM_ATTN_DEC_TILES]
    xor     r9d, r9d                ; n_pf
    xor     r10d, r10d              ; n_dec
    xor     r11d, r11d              ; open pf tile rows (0 = none)
    mov     rdx, rsi                ; first tile (no predecessor)
.pf_lp:
    ; continues the previous tile (same request, contiguous tokens)?
    cmp     rsi, rdx
    je      .pf_chk_next
    mov     eax, [rsi - 16 + 8]
    cmp     eax, [rsi + 8]
    jne     .pf_chk_next
    mov     eax, [rsi - 16]
    add     eax, [rsi - 16 + 12]
    cmp     eax, [rsi]
    je      .pf_big
.pf_chk_next:
    ; continued by the next tile?
    cmp     ecx, 1
    jbe     .pf_small
    mov     eax, [rsi + 16 + 8]
    cmp     eax, [rsi + 8]
    jne     .pf_small
    mov     eax, [rsi]
    add     eax, [rsi + 12]
    cmp     eax, [rsi + 16]
    je      .pf_big
.pf_small:
    push    rdx
    mov     rdx, [rsi]              ; single-tile request -> decode / verify list
    mov     [r8], rdx
    mov     rdx, [rsi + 8]
    mov     [r8 + 8], rdx
    pop     rdx
    mov     eax, [rsi + 12]
    cmp     eax, [cb_dec_maxm]
    jbe     .pf_small_m
    mov     [cb_dec_maxm], eax
.pf_small_m:
    add     r8, 16
    inc     r10d
    xor     r11d, r11d
    jmp     .pf_next
.pf_big:
    mov     eax, [rsi + 12]         ; tile_m
    test    r11d, r11d
    jz      .pf_new
    push    rdx
    mov     edx, [rsi + 8]          ; same request, contiguous tokens, fits
    cmp     edx, r14d
    jne     .pf_new_pop
    mov     edx, [rsi]
    cmp     edx, ebx
    jne     .pf_new_pop
    lea     edx, [r11d + eax]
    cmp     edx, (CB_PF_TILE_Q / 2)
    jbe     .pf_fits
    cmp     dword [ergo_pf16], 0
    jne     .pf_new_pop             ; k_cb_gqa_pf16: 16-token tiles
    cmp     dword [ergo_attn_bf16], 0
    jne     .pf_new_pop             ; k_cb_attn_bf16_q16: 16-token tiles
    cmp     edx, CB_PF_TILE_Q
    ja      .pf_new_pop
.pf_fits:
    mov     r11d, edx
    mov     [rdi - 4], edx          ; open tile's tile_m
    add     ebx, eax
    pop     rdx
    jmp     .pf_next
.pf_new_pop:
    pop     rdx
.pf_new:
    push    rdx
    mov     rdx, [rsi]
    mov     [rdi], rdx
    mov     rdx, [rsi + 8]
    mov     [rdi + 8], rdx
    pop     rdx
    add     rdi, 16
    inc     r9d
    mov     r11d, eax               ; open rows
    mov     ebx, [rsi]
    add     ebx, eax                ; open tile token end
    mov     r14d, [rsi + 8]         ; open tile request slot
.pf_next:
    add     rsi, 16
    dec     ecx
    jnz     .pf_lp
    test    r9d, r9d
    jz      .pf_split_done
    mov     [cb_n_pf_tiles], r9d
    mov     [cb_n_dec_tiles], r10d
.pf_split_done:
    call    cb_build_bf16kv_lists

    mov     rsi, [r12 + CbFwdArgs.lm_row_idx]
    test    rsi, rsi
    jz      .lm_rows_done
    mov     ecx, [rsp + 48]
    test    ecx, ecx
    jle     .lm_rows_done
    lea     rdi, [r13 + CB_SM_LM_ROWS]
    rep     movsd
.lm_rows_done:

    ; Max seq_pos across attention tiles (split-KV sizing)
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    xor     edx, edx
.msp_lp:
    test    ecx, ecx
    jz      .msp_done
    mov     eax, [rsi + 4]          ; tile.seq_pos
    cmp     eax, edx
    cmova   edx, eax
    add     rsi, 16
    dec     ecx
    jmp     .msp_lp
.msp_done:
    mov     [cb_max_seq_pos], edx
    mov     edi, [rsp + 8]          ; M
    mov     esi, [rsp + 12]         ; n_tiles
    call    cb_build_gw

    ; Publish this step's metadata and block-table rows into every GPU's VRAM. GPUs are idle here; the
    ; step's first kernel is enqueued with a system-scope acquire, so no stale L2 lines of them survive.
    mov     rdi, r12
    mov     esi, [rsp + 8]          ; M
    mov     edx, [rsp + 12]         ; n_tiles
    mov     ecx, [rsp + 48]         ; n_lm (row-map entries)
    call    cb_publish_meta
    sfence
    mov     rdi, [rsp + 0]
    mov     esi, [rsp + 8]
    call    cb_mono_setup           ; monokernel step: gates and unit plan

    ; --- Stage 0: F32 embedding rows -> x_hidden (host gather into CPU-visible VRAM) ---
    ; GPUs are idle here (every forward ends in kfd_mgpu_sync_all). The first
    ; kernel of the step is enqueued with a system-scope acquire (enqueue_sys)
    ; so no stale L2 lines of x_hidden survive.
    xor     ebx, ebx
.emb_g:
    cmp     ebx, [g_n_gpus]
    jge     .emb_done
    mov     rdi, [cb_embed_dev + rbx*8]
    test    rdi, rdi
    jz      .emb_host
    mov     rdi, [cb_ids_dev + rbx*8]     ; VRAM table: the host writes only the ids (gather kernel below)
    mov     r12, [rsp + 0]
    mov     rsi, [r12 + CbFwdArgs.tok_ids]
    mov     ecx, [rsp + 8]
    rep     movsd
    jmp     .emb_next_g
.emb_host:
    mov     edi, ebx
    call    cb_get_ws
    mov     r8, [rax + CbGpuWs.x_hidden]
    mov     r12, [rsp + 0]
    mov     r9, [r12 + CbFwdArgs.tok_ids]
    xor     r10d, r10d
.emb_t:
    cmp     r10d, [rsp + 8]
    jge     .emb_next_g
    mov     eax, [r9 + r10*4]
    shl     rax, 15                 ; tok * 8192 * 4
    mov     rsi, [g_ergo_embed_host]
    add     rsi, rax
    mov     rdi, r8
    mov     rax, r10
    shl     rax, 15
    add     rdi, rax
    mov     ecx, (MS_HIDDEN * 4 / 8)
    rep     movsq
    inc     r10d
    jmp     .emb_t
.emb_next_g:
    inc     ebx
    jmp     .emb_g
.emb_done:
    sfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cb_prof + 8], rax

    call    cb_reset_ka

    ; VRAM embedding gather (first kernel of the step: system-scope acquire sees the ids)
    xor     ebx, ebx
.embk_g:
    cmp     ebx, [g_n_gpus]
    jge     .embk_done
    cmp     qword [cb_embed_dev + rbx*8], 0
    je      .embk_next
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     r12, rax
    mov     edi, ebx
    call    cb_get_ws
    mov     rdx, [rax + CbGpuWs.x_hidden]
    mov     [r12 + 0x00], rdx
    mov     rdx, [cb_embed_dev + rbx*8]
    mov     [r12 + 0x08], rdx
    mov     rdx, [cb_ids_dev + rbx*8]
    mov     [r12 + 0x10], rdx
    mov     qword [r12 + 0x18], 0
    mov     edi, ebx
    mov     esi, CK_EMBED_F32
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
.embk_next:
    inc     ebx
    jmp     .embk_g
.embk_done:

    ; --- Stage 1: 64 layers ---
    xor     r14d, r14d              ; il
.layer_lp:
    cmp     r14d, MS_N_LAYER
    jge     .final_stage
    mov     eax, [ergo_cb_debug_layers] ; bring-up: run only the first N layers (0 = all)
    test    eax, eax
    jz      .layer_go
    cmp     r14d, eax
    jge     .final_stage
.layer_go:
    call    cb_mono_layer
    cmp     eax, CB_MONO_ALL
    je      .mono_all
    cmp     eax, CB_MONO_ATTN
    je      .mono_attn

    ; ======================= Attention =======================
    xor     ebx, ebx
.attn_g:
    cmp     ebx, [g_n_gpus]
    jge     .attn_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     [rsp + 24], rax

    KSTAG   PH_A1_NORM
    ; A1 (layer 0 only): x_norm = RMSNorm(x_hidden) * attention_norm; x_bf16 = bf16(x_norm)
    test    r14d, r14d
    jnz     .a1_skip
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + ErgoLayer.attn_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_RMS_EPS_F32
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_RMSNORM
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue_sys    ; first kernel of the step: system-scope acquire

    mov     ecx, [rsp + 8]
    shl     ecx, 13                 ; M * 8192
    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     r8d, ecx
    mov     rcx, [rbp + CbGpuWs.x_norm]
    call    cb_disp_flat
.a1_skip:

    KSTAG   PH_QKV
    xor     r13d, r13d                      ; 0: the small-step kernel, else a row of cb_qkt_tbl
    cmp     dword [ergo_qkv_fused], 0
    je      .qkv_big
    mov     eax, [rsp + 8]
    dec     eax
    cmp     eax, 16 * CK_QKV_FUSED_N        ; 1..224 rows
    jb      .qkv_one
.qkv_big:
    mov     eax, [rsp + 8]
    cmp     eax, [ergo_qkv_tiles]
    ja      .qkv_two                        ; 0 = off
    cmp     eax, CB_QKT_MAX
    ja      .qkv_two
    lea     ecx, [rax - CB_QKT_GAP0]
    cmp     ecx, CB_QKT_GAP1 - CB_QKT_GAP0
    jb      .qkv_two
    lea     r13, [cb_qkt_tbl]
.qkt_sel:
    cmp     eax, [r13]
    jbe     .qkv_one
    add     r13, 20
    jmp     .qkt_sel
.qkv_one:
    ; A2 + A3 in one kernel: x_bf16, wqkv -> q_rot + KV pages of layer il (contract: gen/gen_qkv_fused.py)
    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    mov     r12, rax
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [r12 + 0x00], rdx
    mov     rdx, [r8 + ErgoLayer.wqkv]
    mov     [r12 + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.qkv_out]    ; its partial sums: at most 26.3 MiB of the 40
    mov     [r12 + 0x10], rdx
    mov     edx, [rsp + 8]
    mov     [r12 + 0x18], edx               ; M
    mov     ecx, [r8 + ErgoLayer.is_full_attn]
    mov     [r12 + 0x1C], ecx               ; 1 = NoPE
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_TOK_META
    mov     [r12 + 0x20], rdx
    mov     rdx, [cb_bt_swa_dev + rbx*8]
    test    ecx, ecx
    jz      .qf_bt_ok
    mov     rdx, [cb_bt_full_dev + rbx*8]
.qf_bt_ok:
    mov     [r12 + 0x28], rdx
    mov     edx, [rsp + 20]
    mov     [r12 + 0x30], edx               ; max_pages_req
    mov     dword [r12 + 0x34], MS_F32_ONE  ; q_scale
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [r12 + 0x38], rdx
    CB_KV_LPTR r9
    mov     rdx, [r9 + 0]
    mov     [r12 + 0x40], rdx               ; k_pool[il]
    mov     rdx, [r9 + 8]
    mov     [r12 + 0x48], rdx               ; v_pool[il]
    mov     rdx, [r9 + 16]
    mov     [r12 + 0x50], rdx               ; k_scale_pool[il], 0: BF16 pools
    mov     rdx, [r9 + 24]
    mov     [r12 + 0x58], rdx               ; v_scale_pool[il]
    mov     rdx, [r8 + ErgoLayer.q_norm]
    mov     [r12 + 0x60], rdx
    mov     rdx, [r8 + ErgoLayer.k_norm]
    mov     [r12 + 0x68], rdx
    mov     rdx, [rbp + CbGpuWs.qkv_cnt]
    mov     [r12 + 0x70], rdx
    mov     qword [r12 + 0x78], 0
    test    r13, r13
    jz      .qf_small
    mov     rdx, [rbp + CbGpuWs.sk_partials]        ; (contract: gen/gen_qkv_tiles.py) 128 KiB a workgroup: at most 120 MiB
    mov     [r12 + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.qkt_cnt]
    mov     [r12 + 0x70], rdx
    mov     eax, [rsp + 8]
    mov     ecx, [r13 + 8]                  ; rows a tile
    lea     eax, [rax + rcx - 1]
    xor     edx, edx
    div     ecx
    imul    eax, [r13 + 12]                 ; grid threads
    mov     r9d, [r13 + 16]                 ; LDS
    mov     esi, [r13 + 4]                  ; image
    mov     r13d, eax
    mov     edi, ebx
    call    cb_get_kern                     ; clobbers rax, rdx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    mov     edi, ebx
    mov     r8d, 128
    call    kfd_mgpu_enqueue
    jmp     .qkv_done
.qf_small:
    mov     esi, [rsp + 8]
    add     esi, 15
    shr     esi, 4                          ; image
    lea     rcx, [cb_qkvf_lds]
    mov     r9d, [rcx + rsi*4 - 4]
    add     esi, CK_QKV_FUSED - 1
    mov     edi, ebx
    call    cb_get_kern                     ; clobbers rax, rdx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, 240 * 128
    mov     edi, ebx
    mov     r8d, 128
    call    kfd_mgpu_enqueue
    jmp     .qkv_done
.qkv_two:
    ; A2. QKV GEMM: [M, 8192] x wqkv[2560, 8192]^T -> qkv_out (F32)
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.wqkv]
    mov     r11d, [rsp + 8]
    CB_DENSE DG_QKV, ebx, [rbp + CbGpuWs.qkv_out], [rbp + CbGpuWs.x_bf16], r10, r11d

    KSTAG   PH_ROPE_KV
    ; A3. k_cb_qkv_rope_paged_kv_fp8_ergo -> q_rot + FP8 KV pool of layer il
    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.qkv_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    mov     qword [rax + 0x10], 0
    CB_KV_LPTR r9
    mov     r10, [r9 + 0]
    mov     [rax + 0x18], r10       ; k_pool[il]
    mov     r10, [r9 + 8]
    mov     [rax + 0x20], r10       ; v_pool[il]
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     r10, [rdx + CB_SM_TOK_META]
    mov     [rax + 0x28], r10
    mov     ecx, [r8 + ErgoLayer.is_full_attn]
    mov     r10, [cb_bt_swa_dev + rbx*8]
    test    ecx, ecx
    jz      .qkv_bt_ok
    mov     r10, [cb_bt_full_dev + rbx*8]
.qkv_bt_ok:
    mov     [rax + 0x30], r10
    mov     edx, [rsp + 8]
    mov     [rax + 0x38], edx       ; M
    mov     dword [rax + 0x3C], MS_Q_PER_GPU
    mov     dword [rax + 0x40], MS_KV_PER_GPU
    mov     [rax + 0x44], ecx       ; is_full_attn (1 = NoPE)
    mov     edx, [rsp + 20]
    mov     [rax + 0x48], edx       ; max_pages_req
    mov     dword [rax + 0x4C], MS_F32_ONE ; q_scale (attention applies 1/sqrt(128))
    CB_KV_LPTR r9
    mov     r10, [r9 + 16]
    mov     [rax + 0x50], r10       ; k_scale_pool[il]
    mov     r10, [r9 + 24]
    mov     [rax + 0x58], r10       ; v_scale_pool[il]
    mov     rdx, [r8 + ErgoLayer.q_norm]
    mov     [rax + 0x60], rdx
    mov     rdx, [r8 + ErgoLayer.k_norm]
    mov     [rax + 0x68], rdx
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_QKV_ROPE_PKV
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8                  ; M workgroups x 256
    mov     edi, ebx
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.qkv_done:
    ; A4'. Global layer with work maps (balanced splits)
    mov     r8, [rsp + 24]
    cmp     dword [cb_gw_on], 0
    je      .gw_no
    cmp     dword [r8 + ErgoLayer.is_full_attn], 0
    je      .gw_no
    mov     edi, [rsp + 8]
    mov     esi, [rsp + 20]
    call    cb_gw_attn
    jmp     .gqa_done
.gw_no:
    ; A4 + A4b in one kernel: sliding-window layer, decode / verify tiles only, BF16 pools (contract: see gen/gen_attn_swa_fused.py)
    cmp     dword [ergo_swa_fused], 0
    je      .swf_no
    cmp     dword [ergo_attn_bf16], 0
    je      .swf_no
    cmp     dword [cb_n_pf_tiles], 0
    jne     .swf_no
    mov     r8, [rsp + 24]
    cmp     dword [r8 + ErgoLayer.is_full_attn], 0
    jne     .swf_no
    mov     eax, [rsp + 12]
    dec     eax
    cmp     eax, SWF_MAX_TILES              ; 1..SWF_MAX_TILES tiles
    jae     .swf_no
    CB_KV_LPTR r9
    cmp     qword [r9 + 16], 0
    jne     .swf_no
    KSTAG   PH_ATTN
    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [r12 + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [r12 + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [r12 + 0x10], rdx
    CB_KV_LPTR r9
    mov     rdx, [r9 + 0]
    mov     [r12 + 0x18], rdx               ; k_pool[il]
    mov     rdx, [r9 + 8]
    mov     [r12 + 0x20], rdx               ; v_pool[il]
    mov     rdx, [rbp + CbGpuWs.swf_cnt]
    mov     [r12 + 0x28], rdx
    mov     qword [r12 + 0x30], 0
    mov     rdx, [cb_bt_swa_dev + rbx*8]
    mov     [r12 + 0x38], rdx
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_ATTN_TILES
    mov     [r12 + 0x40], rdx
    mov     dword [r12 + 0x48], 0
    mov     edx, [rsp + 20]
    mov     [r12 + 0x4C], edx               ; max_pages_req
    mov     dword [r12 + 0x50], MS_SLIDING_WINDOW
    mov     dword [r12 + 0x54], 0
    mov     qword [r12 + 0x58], 0
    mov     ecx, [rsp + 12]
    mov     esi, CK_SWA_FUSED
    mov     r13d, MS_KV_PER_GPU * 32 * SWF_P4_WAVES
    mov     eax, [rsp + 8]
    cmp     eax, SWF_P4_ROWS
    jbe     .swf_go
    lea     edx, [rcx * 4]                  ; (half of their waves have nothing to do in phase 1)
    cmp     eax, edx
    jbe     .swf_go
    inc     esi
    mov     r13d, MS_KV_PER_GPU * 32 * SWF_P6_WAVES
.swf_go:
    imul    r13d, ecx
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    jmp     .gqa_done
.swf_no:
    ; A4 without key splits, all tiles in one kernel: sliding-window layer, BF16 pools (contract: gen/gen_attn_swa_wave.py)
    mov     eax, [rsp + 8]
    cmp     eax, [ergo_swa_wave]
    ja      .sww_no                         ; 0 = off
    cmp     dword [ergo_attn_bf16], 0
    je      .sww_no
    cmp     dword [cb_tile_maxm], 8
    ja      .sww_no
    cmp     dword [rsp + 12], SWW_MAX_TILES
    ja      .sww_no                         ; (its decode tiles: see .gqa_pf_dec_q8)
    mov     r8, [rsp + 24]
    cmp     dword [r8 + ErgoLayer.is_full_attn], 0
    jne     .sww_no
    CB_KV_LPTR r9
    cmp     qword [r9 + 16], 0
    jne     .sww_no
    KSTAG   PH_ATTN
    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [r12 + 0x00], rdx
    mov     qword [r12 + 0x08], 0
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [r12 + 0x10], rdx
    CB_KV_LPTR r9
    mov     rdx, [r9 + 0]
    mov     [r12 + 0x18], rdx               ; k_pool[il]
    mov     rdx, [r9 + 8]
    mov     [r12 + 0x20], rdx               ; v_pool[il]
    mov     qword [r12 + 0x28], 0
    mov     qword [r12 + 0x30], 0
    mov     rdx, [cb_bt_swa_dev + rbx*8]
    mov     [r12 + 0x38], rdx
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_ATTN_TILES
    mov     [r12 + 0x40], rdx
    mov     dword [r12 + 0x48], 0
    mov     edx, [rsp + 20]
    mov     [r12 + 0x4C], edx               ; max_pages_req
    mov     dword [r12 + 0x50], MS_SLIDING_WINDOW
    mov     dword [r12 + 0x54], 0
    mov     qword [r12 + 0x58], 0
    mov     r13d, [rsp + 12]
    mov     esi, CK_SWA_WAVE
    shl     r13d, 8                         ; 2 KV heads x 4 waves of 32
    cmp     dword [rsp + 12], SWW_W16_TILES
    jbe     .sww_go
    inc     esi
    shr     r13d, 1                         ; 2 waves
.sww_go:
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    jmp     .gqa_done
.sww_no:
    ; A4. Split-KV sizing (Muse TP4 heuristic; SWA cap = window 512; base = n_tiles * 2 KV heads)
    mov     r8, [rsp + 24]
    mov     eax, [cb_max_seq_pos]
    add     eax, 8                  ; eff_len
    mov     ecx, [r8 + ErgoLayer.is_full_attn]
    test    ecx, ecx
    jnz     .sp_len_ok
    cmp     eax, (MS_SLIDING_WINDOW + 8)
    jbe     .sp_len_ok
    mov     eax, (MS_SLIDING_WINDOW + 8)
.sp_len_ok:
    cmp     eax, 256
    jb      .sp_one
    mov     r8d, [rsp + 12]
    shl     r8d, 1                  ; base_wgs = n_tiles * MS_KV_PER_GPU
    lea     r10d, [eax + 127]
    shr     r10d, 7                 ; max_useful = ceil(eff_len / 128)
    mov     r11d, 4                 ; max_cap
    mov     r9d, 256                ; target_wgs
    test    ecx, ecx
    jnz     .sp_glob
    mov     r11d, [ergo_swa_cap]
    mov     edx, [ergo_swa1_min]
    test    edx, edx
    jz      .sp_tgt_ok
    cmp     [rsp + 8], edx
    jbe     .sp_tgt_ok
    mov     r11d, 1                 ; many rows: the merge costs more than the shorter splits save
    jmp     .sp_tgt_ok
.sp_glob:
    cmp     eax, 8192
    jb      .sp_tgt_ok
    mov     r9d, [ergo_gsp_tgt]
    mov     r11d, [ergo_gsp_cap]
    mov     edx, [rsp + 8]
    cmp     edx, [rsp + 12]
    jne     .sp_mixed               ; any tile > 1 row
    mov     r9d, 4096               ; decode-only: decodev is 1 wave a WG (cdx 12-18: 32 splits at 64 reqs)
    jmp     .sp_tgt_ok
.sp_mixed:
    mov     edx, [cb_n_dec_tiles]   ; k_cb_gqa_pf step with decode tiles: size the splits for them
    test    edx, edx                ; (decodev is 1 wave a WG; 4 splits left it at 1 ms a layer, 12-20),
    jz      .sp_tgt_ok              ; the prefill kernel takes the same n_splits
    lea     r8d, [edx * 2]
    mov     r9d, 4096
    cmp     dword [cb_dec_maxm], 2
    jbe     .sp_tgt_ok
    mov     r9d, [ergo_gsp_tgt]     ; verify tiles
.sp_tgt_ok:
    cmp     dword [ergo_attn_bf16], 0
    je      .sp_tgt_bf
    cmp     r9d, 2048
    jbe     .sp_tgt_bf
    mov     r9d, 2048               ; k_cb_attn_bf16_q8: two rounds of 4 workgroups a CU
.sp_tgt_bf:
    lea     eax, [r9d + r8d - 1]
    xor     edx, edx
    div     r8d
    mov     r13d, eax
    cmp     r13d, r11d
    jbe     .sp_cap_ok
    mov     r13d, r11d
.sp_cap_ok:
    cmp     r13d, r10d
    jbe     .sp_mu_ok
    mov     r13d, r10d
.sp_mu_ok:
    ; O_part budget: n_splits * M * 16 heads * 128 * 4 B <= CB_SK_ML_OFF  ->  n_splits <= CB_SK_ATT_ROWS / M
    mov     eax, CB_SK_ATT_ROWS
    xor     edx, edx
    mov     ecx, [rsp + 8]
    div     ecx
    cmp     r13d, eax
    jbe     .sp_mem_ok
    mov     r13d, eax
.sp_mem_ok:
    mov     eax, 1
.sp_p2_lp:
    lea     ecx, [eax * 2]
    cmp     ecx, r13d
    ja      .sp_p2_done
    mov     eax, ecx
    jmp     .sp_p2_lp
.sp_p2_done:
    mov     r13d, eax
    jmp     .sp_done
.sp_one:
    mov     r13d, 1
.sp_done:
    mov     [rsp + 32], r13d

    KSTAG   PH_ATTN
    ; A4. k_cb_gqa_mixed_splitkv_fp8_ergo. BF16 mode: only the host reads this block (cb_attn_bf16_disp), keep it out of VRAM
    lea     rax, [cb_attn_blk]
    cmp     dword [ergo_attn_bf16], 0
    jne     .gqa_blk
    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
.gqa_blk:
    mov     r8, [rsp + 24]
    mov     r13d, [rsp + 32]
    cmp     r13d, 1
    je      .gqa_ka_fused
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx       ; O_part
    add     rdx, CB_SK_ML_OFF
    mov     [rax + 0x20], rdx       ; ml_part
    mov     [rax + 0x44], r13d      ; n_splits (>= 2)
    jmp     .gqa_ka_rest
.gqa_ka_fused:
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx       ; direct BF16 out
    mov     qword [rax + 0x20], 0
    mov     dword [rax + 0x44], 0   ; n_splits == 0 -> fused single-split epilogue
.gqa_ka_rest:
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    CB_KV_LPTR r9
    mov     r10, [r9 + 0]
    mov     [rax + 0x10], r10       ; k_pool[il]
    mov     r10, [r9 + 8]
    mov     [rax + 0x18], r10       ; v_pool[il]
    mov     edx, [rsp + 20]
    mov     [rax + 0x28], edx       ; max_pages_req
    mov     edx, [rsp + 12]
    mov     [rax + 0x2C], edx       ; n_tiles
    mov     ecx, [r8 + ErgoLayer.is_full_attn]
    mov     edx, MS_SLIDING_WINDOW
    test    ecx, ecx
    jz      .gqa_win_ok
    xor     edx, edx                ; global layer: full causal
.gqa_win_ok:
    mov     [rax + 0x30], edx       ; window
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF
    mov     edx, [rsp + 8]
    mov     [rax + 0x40], edx       ; M_total
    mov     r10, [cb_bt_swa_dev + rbx*8]
    test    ecx, ecx
    jz      .gqa_bt_ok
    mov     r10, [cb_bt_full_dev + rbx*8]
.gqa_bt_ok:
    mov     [rax + 0x48], r10
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     r10, [rdx + CB_SM_ATTN_TILES]
    mov     [rax + 0x50], r10
    CB_KV_LPTR r9
    mov     r10, [r9 + 16]
    mov     [rax + 0x58], r10       ; k_scale_pool[il]
    mov     r10, [r9 + 24]
    mov     [rax + 0x60], r10       ; v_scale_pool[il]
    mov     qword [rax + 0x68], 0
    mov     r12, rax
    cmp     dword [ergo_attn_bf16], 0
    je      .gqa_fp8_sel
    cmp     dword [cb_n_pf_tiles], 0
    jne     .gqa_pf
    mov     edi, ebx                ; BF16: every tile (<= 8 rows) through k_cb_attn_bf16_q8
    mov     rsi, r12
    mov     rdx, [r12 + 0x50]
    mov     ecx, [rsp + 12]
    mov     r8d, [r12 + 0x44]
    xor     r9d, r9d
    call    cb_attn_bf16_disp
    jmp     .gqa_disp_done
.gqa_fp8_sel:
    ; Packed-head kernels (cdx): decodev (1 wave, 4608 B LDS) when every tile is
    ; one row (M_total == n_tiles), else pairv (4 waves, 18432 B LDS).
    mov     edx, [rsp + 8]
    cmp     edx, [rsp + 12]
    jne     .gqa_pairv
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_DECODEV
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 12]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 32)
    mov     edi, ebx
    mov     r8d, 32
    mov     r9d, 4608
    call    kfd_mgpu_enqueue
    jmp     .gqa_disp_done
.gqa_pairv:
    cmp     dword [cb_n_pf_tiles], 0
    jne     .gqa_pf
    call    .gqa_use_verify
    jnz     .gqa_verify
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_PAIRV
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 12]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 128)
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, 18432
    call    kfd_mgpu_enqueue
    jmp     .gqa_disp_done
.gqa_verify:
    mov     edi, ebx                ; global layer, no prefill tiles: k_cb_gqa_verify_fp8_ergo
    mov     esi, CK_ERGO_GQA_VERIFY
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 12]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 32)
    mov     edi, ebx
    mov     r8d, 32
    mov     r9d, GQA_VERIFY_LDS
    call    kfd_mgpu_enqueue
    jmp     .gqa_disp_done
.gqa_use_verify:
    ; ZF = 0: use k_cb_gqa_verify_fp8_ergo (ergo_attn_verify and a global layer); frame of the caller
    ; is [rsp + 8 + ...] here (return address on the stack)
    mov     rax, [rsp + 8 + 24]
    mov     eax, [rax + ErgoLayer.is_full_attn]
    and     eax, [ergo_attn_verify]
    ret
.gqa_pf:
    cmp     dword [ergo_attn_bf16], 0
    je      .gqa_pf_go
    cmp     dword [cb_n_dq], 0
    je      .gqa_pf_go
    cmp     dword [r12 + 0x30], 0
    jne     .gqa_pf_go              ; SWA layer: in-register _q16
    mov     edi, ebx                ; global layer: FP8 pages -> bf16 scratch (barrier: after the rope / KV write;
    mov     rsi, r12                ; the decode / verify kernel's barrier then orders it before the prefill tiles)
    call    cb_kv_dequant_disp
.gqa_pf_go:
    ; Mixed / prefill step with k_cb_gqa_pf: decodev over the <= 2-row tiles (this kernarg, list and count
    ; patched), then k_cb_gqa_pf over the prefill tiles; both write the same partials (or the fused BF16 out).
    mov     eax, [rsp + 32]
    mov     [cb_pf_nsp], eax
    mov     ecx, [cb_n_dec_tiles]
    test    ecx, ecx
    jz      .gqa_pf_main
    ; The prefill tiles run at most ergo_pf_split_cap splits and write [0, cap) of the same [n_splits, M, 16]
    ; layout. The (m, l) of the others are zeroed first (all rows, before the verify kernel writes its own);
    ; the merge skips l == 0 splits.
    mov     edx, [ergo_pf_split_cap]
    test    edx, edx
    jz      .pfc_done
    cmp     edx, eax
    jae     .pfc_done
    cmp     qword [r12 + 0x20], 0
    je      .pfc_done
    mov     [cb_pf_nsp], edx
    mov     edi, ebx
    mov     esi, 16
    call    cb_alloc_ka
    mov     ecx, [r12 + 0x40]       ; M_total
    shl     ecx, 7                  ; bytes a split: M * 16 heads * (m, l) f32
    mov     edx, [cb_pf_nsp]
    imul    edx, ecx                ; offset of split cap
    mov     r8, [r12 + 0x20]
    add     r8, rdx
    mov     [rax + 0x00], r8
    mov     edx, [rsp + 32]
    sub     edx, [cb_pf_nsp]
    imul    edx, ecx
    shr     edx, 4                  ; 16 B chunks
    mov     [rax + 0x08], edx
    mov     dword [rax + 0x0C], 0
    mov     r8, rax
    add     edx, 255
    and     edx, ~255               ; grid threads
    push    rdx
    push    r8
    mov     edi, ebx
    mov     esi, CK_ZERO_B128
    call    cb_get_kern
    pop     rdx                     ; kernarg
    pop     rcx                     ; grid
    mov     rsi, rax
    mov     edi, ebx
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    mov     ecx, [cb_n_dec_tiles]
.pfc_done:
    mov     [r12 + 0x2C], ecx
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     r10, [rdx + CB_SM_ATTN_DEC_TILES]
    mov     [r12 + 0x50], r10
    KSTAG   PH_ATTN_DEC
    cmp     dword [ergo_attn_bf16], 0
    je      .gqa_pf_dec_fp8
    mov     edi, ebx                ; BF16: decode / verify tiles through k_cb_attn_bf16_q8
    mov     rsi, r12
    mov     rdx, [r12 + 0x50]       ; CB_SM_ATTN_DEC_TILES
    mov     ecx, [r12 + 0x2C]       ; cb_n_dec_tiles
    mov     r8d, [r12 + 0x44]
    xor     r9d, r9d
    mov     eax, [rsp + 8]          ; --swa-wave: k_cb_attn_swa_w16_ergo / _w32 instead (no splits, BF16 pools, a window)
    cmp     eax, [ergo_swa_wave]
    ja      .gqa_pf_dec_q8
    test    r8d, r8d
    jnz     .gqa_pf_dec_q8
    cmp     dword [cb_dec_maxm], 8
    ja      .gqa_pf_dec_q8
    cmp     dword [r12 + 0x30], 0
    je      .gqa_pf_dec_q8
    cmp     qword [r12 + 0x58], 0
    jne     .gqa_pf_dec_q8
    mov     r9d, 64
.gqa_pf_dec_q8:
    call    cb_attn_bf16_disp
    jmp     .gqa_pf_dec_done
.gqa_pf_dec_fp8:
    cmp     dword [cb_dec_maxm], 2
    ja      .gqa_pf_dec_pairv
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_DECODEV
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [cb_n_dec_tiles]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 32)
    mov     edi, ebx
    mov     r8d, 32
    mov     r9d, 4608
    call    kfd_mgpu_enqueue
    jmp     .gqa_pf_dec_done
.gqa_pf_dec_pairv:
    call    .gqa_use_verify
    jz      .gqa_pf_dec_pairv_k
    mov     edi, ebx                ; global layer: k_cb_gqa_verify_fp8_ergo over the verify tiles
    mov     esi, CK_ERGO_GQA_VERIFY
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [cb_n_dec_tiles]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 32)
    mov     edi, ebx
    mov     r8d, 32
    mov     r9d, GQA_VERIFY_LDS
    call    kfd_mgpu_enqueue
    jmp     .gqa_pf_dec_done
.gqa_pf_dec_pairv_k:
    mov     edi, ebx                ; speculative verify tiles (K + 1 rows)
    mov     esi, CK_ERGO_GQA_PAIRV
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [cb_n_dec_tiles]
    imul    ecx, [rsp + 32]
    imul    ecx, ecx, (MS_KV_PER_GPU * 128)
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, 18432
    call    kfd_mgpu_enqueue
.gqa_pf_dec_done:
    KSTAG   PH_ATTN
.gqa_pf_main:
    cmp     dword [ergo_attn_bf16], 0
    je      .gqa_pf_main_fp8
    mov     edx, [r12 + 0x44]
    test    edx, edx
    jz      .pfb_nsp                ; fused: stays 0
    mov     edx, [cb_pf_nsp]
.pfb_nsp:
    mov     r8d, edx
    mov     r9d, 1                  ; q16
    cmp     dword [cb_n_dec_tiles], 0
    je      .pfb_bar
    cmp     dword [ergo_pf_overlap], 0
    je      .pfb_bar
    or      r9d, 2                  ; no barrier (see .pf_geo32)
.pfb_bar:
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_ATTN_PF_TILES
    mov     ecx, [cb_n_pf_tiles]
    cmp     dword [cb_n_dq], 0
    je      .pfb_go
    cmp     dword [r12 + 0x30], 0
    jne     .pfb_go
    or      r9d, 4 | 8              ; global layer: bf16kv over the 16-token tiles
    cmp     dword [ergo_attn_bf16kv], 2
    jne     .pfb_go
    add     rdx, (CB_SM_ATTN_PF32_TILES - CB_SM_ATTN_PF_TILES)
    mov     ecx, [cb_n_pf32_tiles]
    and     r9d, ~8                 ; 32-token tiles
.pfb_go:
    call    cb_attn_bf16_disp
    jmp     .gqa_disp_done
.gqa_pf_main_fp8:
    ; kernarg on its own 128 B line: with --pf-overlap the dispatch has no acquire fence
    mov     eax, ebx
    imul    rax, rax, CbGpuWs_size
    test    qword [cb_ws + rax + CbGpuWs.ka_cursor], 64
    jz      .pf_ka_al
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
.pf_ka_al:
    mov     edi, ebx
    mov     esi, CB_PF_KA
    call    cb_alloc_ka
    mov     rdx, [r12 + 0x00]
    mov     [rax + 0x00], rdx       ; O_part / BF16 out
    mov     rdx, [r12 + 0x20]
    mov     [rax + 0x08], rdx       ; ml_part (0 when fused)
    mov     rdx, [r12 + 0x08]
    mov     [rax + 0x10], rdx       ; q_rot
    mov     rdx, [r12 + 0x10]
    mov     [rax + 0x18], rdx       ; k_pool[il]
    mov     rdx, [r12 + 0x18]
    mov     [rax + 0x20], rdx       ; v_pool[il]
    mov     rdx, [r12 + 0x58]
    mov     [rax + 0x28], rdx       ; k_scale_pool[il]
    mov     rdx, [r12 + 0x60]
    mov     [rax + 0x30], rdx       ; v_scale_pool[il]
    mov     rdx, [r12 + 0x48]
    mov     [rax + 0x38], rdx       ; block table
    mov     rdx, [cb_meta_dev + rbx*8]
    lea     rdx, [rdx + CB_SM_ATTN_PF_TILES]
    mov     [rax + 0x40], rdx       ; prefill tiles
    mov     dword [rax + 0x48], CB_KV_FULL_PAGES ; (unused by the kernels)
    mov     edx, [r12 + 0x28]
    mov     [rax + 0x4C], edx       ; max_pages_req
    mov     edx, [r12 + 0x30]
    mov     [rax + 0x50], edx       ; window
    mov     edx, [r12 + 0x40]
    mov     [rax + 0x54], edx       ; M_total
    mov     edx, [r12 + 0x44]
    test    edx, edx
    jz      .pf_nsp_ok              ; fused: stays 0
    mov     edx, [cb_pf_nsp]
.pf_nsp_ok:
    mov     [rax + 0x58], edx       ; n_splits (0 = fused; the prefill split cap in mixed steps)
    mov     dword [rax + 0x5C], 0
    mov     qword [rax + 0x60], 0   ; Triton scratch pointers
    mov     qword [rax + 0x68], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_PF
    cmp     dword [ergo_pf16], 0
    je      .pf_k32
    mov     esi, CK_ERGO_GQA_PF16
.pf_k32:
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [cb_n_pf_tiles]
    imul    ecx, [cb_pf_nsp]
    imul    ecx, ecx, (MS_KV_PER_GPU * 128)
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, CB_PF_LDS
    cmp     dword [ergo_pf16], 0
    je      .pf_geo32
    shl     ecx, 1                  ; 256 threads a workgroup
    mov     r8d, 256
    mov     r9d, CB_PF16_LDS
.pf_geo32:
    ; With decode/verify tiles dispatched just before (barrier + agent acquire, after the rope/KV
    ; write), the prefill tiles need nothing from them (disjoint rows of the partials / output):
    ; no barrier bit, so they start while the verify kernel runs. The merge keeps its barrier.
    cmp     dword [cb_n_dec_tiles], 0
    je      .pf_bar
    cmp     dword [ergo_pf_overlap], 0
    je      .pf_bar
    call    kfd_mgpu_enqueue_nobar
    jmp     .gqa_disp_done
.pf_bar:
    call    kfd_mgpu_enqueue
.gqa_disp_done:

    KSTAG   PH_MERGE
    ; A4b. LSE merge of the splits -> attn_out_bf16 (no gate, no per-head norm)
    cmp     dword [rsp + 32], 1
    je      .gqa_done
    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx       ; O_part
    add     rdx, CB_SK_ML_OFF
    mov     [rax + 0x10], rdx       ; ml_part
    mov     qword [rax + 0x18], 0   ; (Muse attn_gate) unused
    mov     ecx, [rsp + 8]
    imul    ecx, ecx, MS_Q_PER_GPU  ; total_heads = M * 16
    mov     [rax + 0x20], ecx
    mov     edx, [rsp + 32]
    mov     [rax + 0x24], edx       ; n_splits
    mov     qword [rax + 0x28], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_GQA_MERGE
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    imul    ecx, ecx, MS_Q_PER_GPU
    shl     ecx, 5                  ; total_heads workgroups x 32
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
.gqa_done:

    KSTAG   PH_OPROJ
    ; A5. o_proj: [M, 2048] x wo[8192, 2048]^T -> BF16 partial into cb_p2p_a[g], or into the AG inboxes of all GPUs
    cmp     dword [cb_ar_pa_now], 0
    je      .op_std
    mov     dword [cb_dg_push], 1
    test    ebx, ebx
    jnz     .op_std
    call    cb_next_ag_slot         ; same slot on every GPU
    mov     [cb_apa_slot], eax
.op_std:
    cmp     dword [cb_ar_oa_now], 0
    je      .op_go
    mov     dword [cb_dg_push], 2
    test    ebx, ebx
    jnz     .op_go
    call    cb_ar_begin             ; the inbox slots of this all-reduce, same on every GPU
.op_go:
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.wo]
    mov     r11, [cb_p2p_a + rbx*8]
    mov     eax, [rsp + 8]
    CB_DENSE DG_WO, ebx, r11, [rbp + CbGpuWs.attn_out_bf16], r10, eax
    mov     dword [cb_dg_push], 0

    inc     ebx
    jmp     .attn_g

.attn_ar:
    KSTAG   PH_AR_ATTN
    cmp     dword [cb_ar_tail_now], 0
    je      .attn_ar_sep
    ; A6 + A7 in one kernel: br = sum of the partials; x_hidden = bc*RMSNorm(br)*post_attention_norm + rc*x_hidden;
    ; x = RMSNorm(x_hidden)*ffn_norm
    mov     eax, [cb_ar_pa_now]
    or      eax, [cb_ar_oa_now]
    jnz     .attn_at_go             ; the slot was taken with o_proj
    call    cb_ar_begin
.attn_at_go:
    xor     ebx, ebx
.attn_at_g:
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [cb_at + CbAt.in], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [cb_at + CbAt.res], rdx
    mov     rdx, [rax + ErgoLayer.post_attn_norm]
    mov     [cb_at + CbAt.pw], rdx
    mov     rdx, [rax + ErgoLayer.attn_res_bc]
    mov     [cb_at + CbAt.bc], rdx
    mov     rdx, [rax + ErgoLayer.attn_res_rc]
    mov     [cb_at + CbAt.rc], rdx
    mov     rdx, [rax + ErgoLayer.ffn_norm]
    mov     [cb_at + CbAt.nw], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [cb_at + CbAt.out], rdx
    mov     qword [cb_at + CbAt.add], 0
    mov     edi, ebx
    mov     edx, [rsp + 8]
    cmp     dword [cb_ar_oa_now], 0
    jne     .attn_at_own
    cmp     dword [cb_ar_pa_now], 0
    jne     .attn_at_push
    mov     esi, CK_AR2_TAIL
    call    cb_disp_ar_tail
    jmp     .attn_at_next
.attn_at_own:
    call    cb_disp_ar2p
    jmp     .attn_at_next
.attn_at_push:
    mov     esi, CK_AR1P_TAIL
    mov     ecx, [cb_apa_slot]
    lea     r9, [cb_at]
    call    cb_disp_ar1p
.attn_at_next:
    inc     ebx
    cmp     ebx, [g_n_gpus]
    jb      .attn_at_g
    jmp     .ffn_start
.attn_ar_sep:
    ; A6. 4-GPU Lamport AR: cb_p2p_a BF16 partials -> br_f32
    mov     edi, [rsp + 8]
    mov     esi, CbGpuWs.br_f32
    call    cb_ar_8k_bf16_to_f32

    ; ======================= Attention tail + FFN =======================
.ffn_start:
    cmp     dword [cb_mono_lay], CB_MONO_FFN
    je      .mono_ffn
    xor     ebx, ebx
    mov     [cb_ar_of_lay], ebx
    cmp     [cb_ar_of_now], ebx
    je      .ffn_g
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    cmp     dword [rax + ErgoLayer.is_dense], 0
    jne     .ffn_g
    cmp     qword [rax + ErgoLayer.shared_dn_full], 0
    je      .ffn_g
    mov     dword [cb_ar_of_lay], 1 ; the expert scatter waits for the shared expert (.shtp_own)
.ffn_g:
    cmp     ebx, [g_n_gpus]
    jge     .ffn_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     [rsp + 24], rax

    cmp     dword [cb_ar_tail_now], 0
    jne     .blend_done
    KSTAG   PH_BLEND
    ; A7. x_hidden = bc*RMSNorm(br)*post_attention_norm + rc*x_hidden; x = RMSNorm(x_hidden)*ffn_norm
    mov     r10, rax
    mov     edi, ebx
    mov     rsi, [r10 + ErgoLayer.post_attn_norm]
    mov     rdx, [r10 + ErgoLayer.attn_res_bc]
    mov     rcx, [r10 + ErgoLayer.attn_res_rc]
    mov     r8, [r10 + ErgoLayer.ffn_norm]
    mov     r9d, [rsp + 8]
    call    cb_disp_blend
.blend_done:

    mov     r8, [rsp + 24]
    cmp     dword [r8 + ErgoLayer.is_dense], 0
    je      .moe_layer

    KSTAG   PH_DENSE
    ; ---- Dense FFN (layer 0): up [8192/GPU, 8192] relu^2 -> down [8192, 8192/GPU] ----
    mov     r10, [r8 + ErgoLayer.dense_up]
    mov     eax, [rsp + 8]
    CB_DENSE DG_L0UP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], [rbp + CbGpuWs.x_bf16], r10, eax   ; relu(y)^2 -> bf16
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.dense_down]
    mov     r11, [cb_p2p_a + rbx*8]
    mov     eax, [rsp + 8]
    CB_DENSE DG_L0DN, ebx, r11, [rbp + CbGpuWs.ffn_mid_bf16], r10, eax
    jmp     .ffn_next_g

.moe_layer:
    KSTAG   PH_ROUTER_GEMM
    cmp     dword [cb_rf_now], 0
    je      .rf_off
    ; Fused router (B1 + B2 + B4t), beside it the shared up and the quantization; then [expert up, shared down], then
    ; [shared all-reduce + norm, expert down]
    mov     edi, ebx
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 76]
    mov     rcx, r8
    mov     r8d, [rsp + 72]
    call    cb_disp_router_fused
    jmp     .sq_no
.rf_off:
    cmp     dword [cb_rb_now], 0
    je      .rb_off
    mov     edi, ebx                ; B1 + B2 + B4t, large steps; the shared expert (queue B) and the quantization beside it
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 76]
    mov     rcx, r8
    mov     r8d, [rsp + 72]
    call    cb_disp_router_big
    jmp     .rb_on
.rb_off:
    ; B1. Router logits: [M, 8192] x gate_kernel[256, 8192]^T -> F32 [M, 256]
    mov     r10, [r8 + ErgoLayer.gate_kernel]
    mov     eax, [rsp + 8]
    CB_DENSE DG_ROUTER, ebx, [rbp + CbGpuWs.router_logits], [rbp + CbGpuWs.x_bf16], r10, eax
.rb_on:
    cmp     dword [cb_shq2_now], 0
    je      .sq_no
    mov     edi, ebx
    mov     rsi, rbp
    mov     rdx, [rsp + 24]
    mov     ecx, [rsp + 8]
    call    cb_shq2_start
.sq_no:
    cmp     dword [cb_sm_ov_now], 0
    je      .ov_quant
    KSTAG   PH_SH_UP                ; small step: shared up beside the router GEMM (both read x_bf16 only)
    mov     dword [cb_dg_nobar], 1
    mov     dword [cb_dg_alt], 1
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_up]
    mov     eax, [rsp + 8]
    CB_DENSE DG_SHUP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], [rbp + CbGpuWs.x_bf16], r10, eax   ; relu(y)^2 -> bf16
    mov     dword [cb_dg_nobar], 0
    mov     dword [cb_dg_alt], 0
.ov_quant:
%ifdef ERGO_MOE_TEP4
    KSTAG   PH_QUANT
    ; B3t. MXFP8 of x_bf16 [M, 8192] -> moe_pre_q4 + moe_pre_sc, beside the router GEMM as well
    mov     edi, ebx
    mov     esi, [rsp + 8]
    mov     edx, 1
    call    cb_disp_quant_x
%endif

    KSTAG   PH_ROUTER
%ifdef ERGO_MOE_TEP4
    cmp     dword [cb_rf_now], 0
    jne     .rf_tiles
    cmp     dword [cb_rb_now], 0
    jne     .rf_tiles
%endif
    ; B2. k_ergo_router: sigmoid + bias top-8, renorm * sqrt(8), EP4 local ids
    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.router_logits]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], ebx       ; ep_rank
    mov     dword [rax + 0x1C], MS_EXPERTS_PER_GPU
    mov     dword [rax + 0x20], MS_ROUTED_SCALE_F32
    mov     edx, [rsp + 8]
    mov     [rax + 0x24], edx       ; B = M
    mov     rdx, [r8 + ErgoLayer.router_bias]
    mov     [rax + 0x28], rdx
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_ROUTER
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 5                  ; M * 32
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    cmp     dword [cb_sm_ov_now], 0
    je      .ov_dn_done
    CB_SH_DN_BESIDE                 ; small step: shared down beside the top-8
    cmp     dword [cb_ar_ps_now], 0
    je      .ov_dn_done
    CB_SH_AR_NORM
.ov_dn_done:

%ifdef ERGO_MOE_TEP4

    ; B4t. BM-row tiles (plain local ids: pack_valid 0), max_tiles = [rsp+64]
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x28], ecx
    mov     ecx, [rsp + 76]
    mov     [rax + 0x2C], ecx       ; max_tiles
    mov     dword [rax + 0x30], 0   ; pack_valid 0: tile_local_e = local expert
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0
    mov     r12, rax
    mov     esi, CK_MOE_BUCKET_FAST
    cmp     dword [rsp + 72], 5
    jb      .t4_bk_k
    mov     esi, CK_BUCKET_M32
    je      .t4_bk_k
    mov     esi, CK_BUCKET_M64
.t4_bk_k:
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (64 * 256)
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 2048
    call    kfd_mgpu_enqueue

    cmp     dword [cb_sm_ov_now], 0
    je      .sh_ar_done
    cmp     dword [cb_ar_tail_now], 0
    je      .sh_ar_done
    cmp     dword [cb_ar_ps_now], 0
    jne     .sh_ar_done
    CB_SH_AR_NORM                   ; the expert up GEMM starts beside it (no barrier)
.sh_ar_done:
.rf_tiles:

    cmp     dword [cb_mf_now], 0
    je      .mf_no
    mov     edi, ebx                ; B5t and B6t in one dispatch
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 76]
    mov     rcx, [rsp + 24]
    call    cb_disp_moe_fused
    jmp     .t4_dn_done
.mf_no:
    ; B5t. tep4 expert up (TDM row gather, relu^2 -> MXFP8 tile rows)
    mov     edi, ebx
    mov     esi, T4U(KARG_SIZE)
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + T4U(KA_Y)], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + T4U(KA_YS)], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + T4U(KA_X)], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + T4U(KA_XS)], rdx
    mov     rdx, [r8 + ErgoLayer.exp_up_w]
    mov     [rax + T4U(KA_W)], rdx              ; preshuffled [64, 4096/16, 4096*16]
    mov     rdx, [r8 + ErgoLayer.exp_up_s]
    mov     [rax + T4U(KA_WS)], rdx             ; swizzled [64, 4096/32, 256*32]
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + T4U(KA_TILEE)], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + T4U(KA_TILETOK)], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + T4U(KA_META)], rdx
    mov     ecx, [rsp + 76]
    mov     [rax + T4U(KA_MAX_TILES)], ecx
    mov     ecx, [rsp + 8]
    mov     [rax + T4U(KA_N_X_ROWS)], ecx
    mov     rdx, [rbp + CbGpuWs.moe_flags]
    mov     [rax + T4U(KA_GLOBAL_SCRATCH)], rdx         ; read by the barrier-free images only
    inc     dword [cb_moe_epoch + rbx*4]
    mov     edx, [cb_moe_epoch + rbx*4]
    mov     [rax + T4U(KA_PROFILE_SCRATCH)], rdx
    mov     r12, rax
    cmp     dword [ergo_moe_df], 0
    je      .t4_up_plain
    mov     eax, [rsp + 72]
    lea     esi, [rax + CK_T4_UP_DF - 4]
    shl     eax, 4
    mov     r13d, [cb_t4df_geom + rax - 64]
    mov     ecx, [cb_t4df_geom + rax - 64 + 8]
    mov     [rsp + 80], ecx
    jmp     .t4_up_k
.t4_up_plain:
    mov     esi, CK_T4_UP_M16
    mov     r13d, ERGO_MOE_UP_M16_N128_K512_B2_LDS
    mov     dword [rsp + 80], (T4_UP_NB * 128)      ; max_tiles * 32 workgroups x 128
    cmp     dword [rsp + 72], 5
    jb      .t4_up_k
    mov     esi, CK_T4_UP_M32
    mov     r13d, ERGO_MOE_UP_M32_N128_K512_B2_LDS
    je      .t4_up_k
    mov     esi, CK_T4_UP_M64
    mov     r13d, ERGO_MOE_UP_M64_N256_K256_B2_W4M2_LDS
    mov     dword [rsp + 80], (MS_MOE_INTER / 256 * 128)   ; BLOCK_N 256: max_tiles * 16 workgroups x 128
    cmp     dword [ergo_moe_v3], 0
    je      .t4_up_k
    mov     esi, CK_T4_UP_V3
    mov     r13d, ERGO_MOE_UP_M64_N256_K256_V3_AGY_LDS
.t4_up_k:
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 76]
    imul    ecx, [rsp + 80]
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, r13d
    cmp     dword [cb_rf_now], 0
    jne     .t4_up_bar              ; behind the fused router
    cmp     dword [cb_ar_ps_now], 0
    jne     .t4_up_bar              ; behind the bucket pass
    mov     eax, [cb_sm_ov_now]
    and     eax, [cb_ar_tail_now]
    jnz     .t4_up_nb
.t4_up_bar:
    call    kfd_mgpu_enqueue
    jmp     .t4_up_done
.t4_up_nb:
    call    kfd_mgpu_enqueue_nobar  ; beside the shared all-reduce (whose barrier waited for the bucket pass)
.t4_up_done:
    cmp     dword [cb_rf_now], 0
    je      .rf_sh_done
    cmp     dword [cb_sm_ov_now], 0
    je      .rf_sh_done
    CB_SH_DN_BESIDE                 ; beside the expert up
    cmp     dword [cb_ar_tail_now], 0
    je      .rf_sh_tag
    CB_SH_AR_NORM                   ; its barrier waits for both (cb_ar_ps_now: none); the expert down starts beside it
.rf_sh_tag:
    KSTAG   PH_ROUTER
.rf_sh_done:

    ; B6t. tep4 expert down -> BF16 tile rows (in tile_dn_f32)
    CB_RF_DN_BESIDE
    mov     esi, T4D(KARG_SIZE)
    test    eax, eax
    jz      .t4_dn_ka
    mov     edi, ebx
    call    cb_ka_align128          ; no acquire fence: the kernarg needs its own 128 B lines
    mov     esi, (T4D(KARG_SIZE) + 127) & ~127
.t4_dn_ka:
    mov     edi, ebx
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + T4D(KA_Y)], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + T4D(KA_X)], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + T4D(KA_XS)], rdx
    mov     rdx, [r8 + ErgoLayer.exp_dn_w]
    mov     [rax + T4D(KA_W)], rdx              ; preshuffled [64, 8192/16, 2048*16]
    mov     rdx, [r8 + ErgoLayer.exp_dn_s]
    mov     [rax + T4D(KA_WS)], rdx             ; swizzled [64, 8192/32, 128*32]
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + T4D(KA_TILEE)], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + T4D(KA_TILETOK)], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + T4D(KA_META)], rdx
    mov     ecx, [rsp + 76]
    mov     [rax + T4D(KA_MAX_TILES)], ecx
    mov     ecx, [rsp + 8]
    mov     [rax + T4D(KA_N_X_ROWS)], ecx
    mov     rdx, [rbp + CbGpuWs.moe_flags]
    mov     [rax + T4D(KA_GLOBAL_SCRATCH)], rdx
    mov     edx, [cb_moe_epoch + rbx*4]
    mov     [rax + T4D(KA_PROFILE_SCRATCH)], rdx
    mov     r12, rax
    cmp     dword [ergo_moe_df], 0
    je      .t4_dn_plain
    ; No barrier: every workgroup waits for the up pass's flags of its own tile. The last reads of the up output (the layer
    ; before) precede the barrier + acquire of this layer's bucket pass, so the down pass needs no cache invalidate.
    mov     eax, [rsp + 72]
    lea     esi, [rax + CK_T4_DN_DF - 4]
    shl     eax, 4
    mov     r13d, [cb_t4df_geom + rax - 64 + 4]
    mov     ecx, [cb_t4df_geom + rax - 64 + 12]
    imul    ecx, [rsp + 76]
    mov     [rsp + 80], ecx
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 80]
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, r13d
    call    kfd_mgpu_enqueue_nobar
    jmp     .t4_dn_done
.t4_dn_plain:
    mov     esi, CK_T4_DN_M16
    mov     r13d, ERGO_MOE_DN_M16_N128_K512_B2_LDS
    mov     dword [rsp + 80], (T4_DN_NB * 128)      ; max_tiles * 64 workgroups x 128
    cmp     dword [rsp + 72], 5
    jb      .t4_dn_k
    mov     esi, CK_T4_DN_M32
    mov     r13d, ERGO_MOE_DN_M32_N128_K512_B2_LDS
    je      .t4_dn_k
    mov     esi, CK_T4_DN_M64
    mov     r13d, ERGO_MOE_DN_M64_N256_K256_B2_W4M2_LDS
    mov     dword [rsp + 80], (MS_HIDDEN / 256 * 128)      ; BLOCK_N 256: max_tiles * 32 workgroups x 128
    cmp     dword [ergo_moe_v3], 0
    je      .t4_dn_k
    mov     esi, CK_T4_DN_V3
    mov     r13d, ERGO_MOE_DN_M64_N256_K256_V3_AGY_LDS
.t4_dn_k:
    mov     edi, ebx
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 76]
    imul    ecx, [rsp + 80]
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, r13d
    CB_RF_DN_BESIDE
    test    eax, eax
    jnz     .t4_dn_nb
    call    kfd_mgpu_enqueue
    jmp     .t4_dn_done
.t4_dn_nb:
    call    kfd_mgpu_enqueue_nobar  ; beside the shared all-reduce
.t4_dn_done:

    cmp     dword [cb_ar_pf_now], 0
    je      .t4_scat
    KSTAG   PH_AR_FFN
    ; B7t, all-reduce and FFN tail in one dispatch (small steps; as .ffn_at with sh_f32 added)
    test    ebx, ebx
    jnz     .t4_p_slot
    call    cb_next_ag_slot         ; same slot on every GPU
    mov     [cb_apf_slot], eax
.t4_p_slot:
    lea     eax, [r14d + 1]
    mov     rdx, [g_ergo_final_norm + rbx*8]
    cmp     eax, MS_N_LAYER
    jae     .t4_p_nw
    mov     edi, ebx
    mov     esi, eax
    call    ergo_get_layer
    mov     rdx, [rax + ErgoLayer.attn_norm]
.t4_p_nw:
    mov     [cb_atp + CbAt.nw], rdx
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [cb_atp + CbAt.res], rdx
    mov     rdx, [r8 + ErgoLayer.post_ffn_norm]
    mov     [cb_atp + CbAt.pw], rdx
    mov     rdx, [r8 + ErgoLayer.ffn_res_bc]
    mov     [cb_atp + CbAt.bc], rdx
    mov     rdx, [r8 + ErgoLayer.ffn_res_rc]
    mov     [cb_atp + CbAt.rc], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [cb_atp + CbAt.out], rdx
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [cb_atp + CbAt.add], rdx
    mov     edx, [rsp + 72]
    mov     [cb_apf_shift], edx
    mov     edi, ebx
    mov     esi, CK_SCAT_AR1P
    mov     edx, [rsp + 8]
    mov     ecx, [cb_apf_slot]
    lea     r9, [cb_atp]
    call    cb_disp_ar1p
    jmp     .ffn_next_g
.t4_scat:
    cmp     dword [cb_ar_of_lay], 0
    jne     .ffn_next_g
    cmp     dword [cb_ssa_now], 0
    je      .t4_scat_sep
    ; B7t + the shared expert's normed rows: r0 = min(M, g q), n = min(M - r0, q), q = ceil(M / 4), as in .shtp_g
    mov     eax, [rsp + 8]
    add     eax, 3
    shr     eax, 2
    mov     r12d, eax
    imul    r12d, ebx
    mov     r13d, [rsp + 8]
    cmp     r12d, r13d
    cmova   r12d, r13d              ; r0
    sub     r13d, r12d
    cmp     r13d, eax
    cmova   r13d, eax               ; n
    test    r13d, r13d
    jz      .t4_ssa_go
    mov     edi, ebx                ; sh_f32 is complete (cb_shq2_start)
    mov     rsi, [cb_ov_sig + rbx*8]
    call    kfd_mgpu_wait_sig
.t4_ssa_go:
    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x08], rdx       ; BF16 tile rows
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + ErgoLayer.exp_out_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x28], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x30], edx
    mov     dword [rax + 0x34], MS_RMS_EPS_F32
    mov     [rax + 0x38], r12d
    mov     [rax + 0x3C], r13d
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x40], rdx       ; BF16 rows
    mov     rdx, [r8 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x48], rdx
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_SCAT_SHADD
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 256
    call    kfd_mgpu_enqueue
    jmp     .ffn_next_g
.t4_scat_sep:
    ; B7t. per-route expert_output_norm * topk weight, summed -> BF16 cb_p2p_a[g]
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x08], rdx       ; BF16 tile rows
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + ErgoLayer.exp_out_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x30], edx
    mov     dword [rax + 0x34], MS_RMS_EPS_F32
    mov     edx, [rsp + 72]
    mov     [rax + 0x38], edx       ; tile_shift = log2(BM)
    mov     dword [rax + 0x3C], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_NORM_SCAT_Y16
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 256
    call    kfd_mgpu_enqueue
%else
    ; B3. MXFP4 quant of x_norm [M, 8192] -> moe_pre_q4 [M, 4096 B] + moe_pre_sc [M, 256]
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 8]
    shl     ecx, 13                 ; N = M * 8192
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_QUANT_MXFP4
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 13                 ; grid_x = N
    mov     edi, ebx
    mov     r8d, 128
    mov     r9d, 16
    call    kfd_mgpu_enqueue

    KSTAG   PH_BUCKET
    ; B4. k_cb_moe_bucket_fast (TP4: 64 WGs, one per local expert; pack valid rows)
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x28], ecx
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx       ; max_tiles = num_moe_slots
    mov     dword [rax + 0x30], 1   ; pack valid rows (MXFP4 M16 kernels)
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_MOE_BUCKET_FAST
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (64 * 256)
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 2048
    call    kfd_mgpu_enqueue

    KSTAG   PH_MOE_UP
    ; B5. Routed up + relu^2 + MXFP4 requant (direct token-id gather of moe_pre rows)
    ;     Kernarg layout of k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo (W/Ws in Muse's gate slots).
    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + ErgoLayer.exp_up_w]
    mov     [rax + 0x20], rdx       ; W  [64, 4096, 4096 B] (Muse gate slot)
    mov     rdx, [r8 + ErgoLayer.exp_up_s]
    mov     [rax + 0x28], rdx       ; Ws [64, 4096, 256]
    mov     qword [rax + 0x30], 0   ; (Muse Wu) unused
    mov     qword [rax + 0x38], 0   ; (Muse Wus) unused
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x40], rdx
    mov     dword [rax + 0x48], 16                          ; M_TILE
    mov     dword [rax + 0x4C], MS_MOE_INTER                ; N = 4096
    mov     dword [rax + 0x50], MS_HIDDEN                   ; K = 8192
    mov     dword [rax + 0x54], (MS_MOE_INTER * (MS_HIDDEN / 2))   ; expert stride (weights)
    mov     dword [rax + 0x58], (MS_MOE_INTER * (MS_HIDDEN / 32))  ; expert stride (scales)
    mov     dword [rax + 0x5C], 0
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x60], rdx       ; meta[0] = active tiles
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x68], rdx       ; direct indirect gather
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_MOE_UP
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (ERGO_UP_GRID_WGS * ERGO_UP_BLOCK)
    mov     edi, ebx
    mov     r8d, ERGO_UP_BLOCK
    mov     r9d, ERGO_UP_LDS
    call    kfd_mgpu_enqueue

    KSTAG   PH_MOE_DN
    ; B6. Routed down: tile_mid [rows, 4096] x down[8192, 4096] -> tile_dn_f32 [rows, 8192]
    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + ErgoLayer.exp_dn_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + ErgoLayer.exp_dn_s]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 16                          ; M_TILE
    mov     dword [rax + 0x34], MS_HIDDEN                   ; N = 8192
    mov     dword [rax + 0x38], MS_MOE_INTER                ; K = 4096
    mov     dword [rax + 0x3C], (16 * (MS_MOE_INTER / 2))
    mov     dword [rax + 0x40], (16 * (MS_MOE_INTER / 32))
    mov     dword [rax + 0x44], (MS_HIDDEN * (MS_MOE_INTER / 2))   ; expert stride (weights)
    mov     dword [rax + 0x48], (MS_HIDDEN * (MS_MOE_INTER / 32))  ; expert stride (scales)
    mov     dword [rax + 0x4C], 0
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x50], rdx
    mov     qword [rax + 0x58], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_MOE_DN
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (ERGO_DN_GRID_WGS * ERGO_DN_BLOCK)
    mov     edi, ebx
    mov     r8d, ERGO_DN_BLOCK
    mov     r9d, ERGO_DN_LDS
    call    kfd_mgpu_enqueue

    KSTAG   PH_SCATTER
    ; B7. Per-route expert_output_norm + topk weight + deterministic sum -> BF16 cb_p2p_a[g]
    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + ErgoLayer.exp_out_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x30], edx
    mov     dword [rax + 0x34], MS_RMS_EPS_F32
    mov     qword [rax + 0x38], 0
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_MOE_NORM_SCAT
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 64                 ; agy kernels: 2 x 32 B reduction slots
    call    kfd_mgpu_enqueue
%endif

.ffn_next_g:
    inc     ebx
    jmp     .ffn_g

.ffn_ar:
    ; MoE layers with M <= CB_FOLD_SH_MAX_M: the shared expert's down projection writes its BF16
    ; partials into rows M..2M-1 of cb_p2p_a, after the routed partials, and ONE all-reduce of
    ; 2M rows returns both sums in br_f32 (routed rows 0..M-1, shared rows M..2M-1). The
    ; shared sum cannot be added to the routed partials before the reduction: its output
    ; RMSNorm needs the full sum. Saves one collective per MoE layer (63 per step).
    xor     ebx, ebx
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     dword [rsp + 64], 0     ; 1 = shared expert folded into the routed all-reduce, 2 = token-parallel
    cmp     dword [cb_ar_pf_now], 0
    je      .ffn_ar_np
    cmp     dword [rax + ErgoLayer.is_dense], 0
    je      .layer_next             ; CK_SCAT_AR1P did the all-reduce and the tail
.ffn_ar_np:
    cmp     dword [cb_ar_tail_now], 0
    je      .ffn_ar_sep
    cmp     dword [rax + ErgoLayer.is_dense], 0
    jne     .ffn_at                 ; dense L0
    cmp     dword [cb_sm_ov_now], 0
    jne     .ffn_at_sh              ; the shared expert is ready in sh_f32
.ffn_ar_sep:
    cmp     dword [rax + ErgoLayer.is_dense], 0
    jne     .ffn_ar_one
    mov     ecx, [ergo_shtp_min_m]
    test    ecx, ecx
    jz      .no_shtp
    cmp     [rsp + 8], ecx
    jb      .no_shtp
    cmp     qword [rax + ErgoLayer.shared_dn_full], 0
    je      .no_shtp
    mov     dword [rsp + 64], 2
    jmp     .sh_g
.no_shtp:
    cmp     dword [rsp + 8], CB_FOLD_SH_MAX_M
    ja      .ffn_ar_one
    mov     dword [rsp + 64], 1
    cmp     dword [cb_sm_ov_now], 0
    jne     .sh_ar                  ; the shared expert already ran beside the router
    jmp     .sh_g
.ffn_ar_one:
    KSTAG   PH_AR_FFN
    ; AR of the dense FFN output (L0) or the routed sum (L1..63) -> br_f32
    mov     edi, [rsp + 8]
    mov     esi, CbGpuWs.br_f32
    call    cb_ar_8k_bf16_to_f32

    KSTAG   PH_SH_UP
    ; Shared expert (MoE layers): TP4 up [2048/GPU, 8192] relu^2 -> down [8192, 2048/GPU]
    xor     ebx, ebx
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    cmp     dword [rax + ErgoLayer.is_dense], 0
    jne     .ffn_tail
.sh_g:
    KSTAG   PH_SH_UP
    test    ebx, ebx
    jnz     .sh_g_std
    cmp     dword [rsp + 64], 2
    jne     .sh_g_std
    cmp     dword [ergo_ar_ov], 0
    je      .sh_g_std
    cmp     dword [g_q2_on], 0
    je      .sh_g_std
    cmp     dword [cb_ar2_fused_on], 0
    je      .sh_g_std
    cmp     dword [rsp + 8], 256
    jae     .shov
.sh_g_std:
    cmp     ebx, [g_n_gpus]
    jge     .sh_ar
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     [rsp + 24], rax
    cmp     dword [rsp + 64], 2
    je      .shtp_g

    mov     r10, [rax + ErgoLayer.shared_up]
    mov     eax, [rsp + 8]
    CB_DENSE DG_SHUP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], [rbp + CbGpuWs.x_bf16], r10, eax   ; relu(y)^2 -> bf16
    KSTAG   PH_SH_DN
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_dn]
    mov     r11, [cb_p2p_a + rbx*8]
    cmp     dword [rsp + 64], 0
    je      .sh_dn_out
    mov     eax, [rsp + 8]
    shl     rax, 14                 ; folded: rows M.. (BF16 row = 16 KiB)
    add     r11, rax
.sh_dn_out:
    mov     eax, [rsp + 8]
    CB_DENSE DG_SHDN, ebx, r11, [rbp + CbGpuWs.ffn_mid_bf16], r10, eax
    inc     ebx
    jmp     .sh_g

.shtp_g:
    ; GPU ebx's rows (see ergo_shtp_min_m): r0 = min(M, ebx q), n = min(M - r0, q), q = ceil(M / 4)
    mov     eax, [rsp + 8]
    add     eax, 3
    shr     eax, 2
    mov     ecx, eax
    imul    ecx, ebx
    mov     edx, [rsp + 8]
    cmp     ecx, edx
    cmova   ecx, edx
    sub     edx, ecx
    cmp     edx, eax
    cmova   edx, eax
    mov     r12d, ecx               ; r0
    mov     r13d, edx               ; n
    test    r13d, r13d
    jz      .shtp_n0
    cmp     dword [cb_ssa_now], 0
    jne     .shtp_next              ; the scatter has added them
    cmp     dword [cb_shq2_now], 0
    je      .shtp_gemm
    mov     edi, ebx                ; ran on queue B (cb_shq2_start)
    mov     rsi, [cb_ov_sig + rbx*8]
    call    kfd_mgpu_wait_sig
    jmp     .shtp_add
.shtp_gemm:
%ifdef ERGO_MOE_TEP4
    mov     edi, ebx
    mov     rsi, rbp
    mov     rdx, [rsp + 24]
    mov     ecx, r12d
    mov     r8d, r13d
    xor     r9d, r9d
    call    cb_disp_sh_new
    test    eax, eax
    jnz     .shtp_add
%endif
    mov     rcx, [rbp + CbGpuWs.x_bf16]
    mov     eax, r12d
    shl     rax, 14                 ; BF16 row = 16 KiB
    add     rcx, rax
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_up_full]
    CB_DENSE DG_L0UP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], rcx, r10, r13d   ; relu(y)^2 -> bf16 [n, 8192]
    KSTAG   PH_SH_DN
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_dn_full]
    CB_DENSE DG_L0DN, ebx, [rbp + CbGpuWs.sh_f32], [rbp + CbGpuWs.ffn_mid_bf16], r10, r13d   ; bf16 [n, 8192]
    jmp     .shtp_add
.shtp_n0:
    cmp     dword [cb_ar_of_lay], 0
    je      .shtp_next
.shtp_own:
    KSTAG   PH_SCATTER
    ; expert scatter + those rows -> the RS inboxes of the owners
    test    ebx, ebx
    jnz     .shtp_own_go
    call    cb_ar_begin             ; same inbox slots on every GPU
.shtp_own_go:
    mov     edi, ebx
    mov     esi, [rsp + 8]
    mov     edx, r12d
    mov     ecx, r13d
    mov     r8, [rsp + 24]
    mov     r9d, [rsp + 72]
    call    cb_disp_scat_opush
    jmp     .shtp_next
.shtp_add:
    cmp     dword [cb_ar_of_lay], 0
    jne     .shtp_own
    KSTAG   PH_NORM_ACC
    ; routed partial rows r0.. (cb_p2p_a, BF16) += RMSNorm(shared rows) * shared_expert_output_norm
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     ecx, r12d
    shl     rcx, 14
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x08], rdx
    mov     r8, [rsp + 24]
    mov     rdx, [r8 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_F32_ONE
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_NORM_ADD_BF16
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
.shtp_next:
    inc     ebx
    jmp     .sh_g

.shov:
    ; --ar-ov: rows in 4 chunks of q = ceil(M / 4). Queue A computes chunk c (a quarter of it on each GPU) and
    ; signals; queue B waits for that and all-reduces those rows while queue A computes chunk c + 1.
    mov     dword [rsp + 80], 0
    mov     eax, [rsp + 8]
    add     eax, 3
    shr     eax, 2
    mov     [rsp + 84], eax         ; q
.shov_c:
    cmp     dword [rsp + 80], 4
    jae     .shov_end
    mov     eax, [rsp + 80]
    imul    eax, [rsp + 84]
    mov     ecx, [rsp + 8]
    cmp     eax, ecx
    cmova   eax, ecx
    mov     [rsp + 56], eax         ; chunk r0
    xor     ebx, ebx
.shov_g:
    KSTAG   PH_SH_UP
    cmp     ebx, [g_n_gpus]
    jge     .shov_ar
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     [rsp + 24], rax
    mov     edx, [rsp + 8]
    sub     edx, [rsp + 56]
    cmp     edx, [rsp + 84]
    cmova   edx, [rsp + 84]         ; chunk rows
    mov     eax, edx
    add     eax, 3
    shr     eax, 2                  ; q4
    mov     ecx, eax
    imul    ecx, ebx
    cmp     ecx, edx
    cmova   ecx, edx
    sub     edx, ecx
    cmp     edx, eax
    cmova   edx, eax
    add     ecx, [rsp + 56]
    mov     r12d, ecx               ; r0
    mov     r13d, edx               ; n
    test    r13d, r13d
    jz      .shov_sig
%ifdef ERGO_MOE_TEP4
    mov     edi, ebx
    mov     rsi, rbp
    mov     rdx, [rsp + 24]
    mov     ecx, r12d
    mov     r8d, r13d
    xor     r9d, r9d
    call    cb_disp_sh_new
    test    eax, eax
    jnz     .shov_add
%endif
    mov     rcx, [rbp + CbGpuWs.x_bf16]
    mov     eax, r12d
    shl     rax, 14                 ; BF16 row = 16 KiB
    add     rcx, rax
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_up_full]
    CB_DENSE DG_L0UP, ebx, [rbp + CbGpuWs.ffn_mid_bf16], rcx, r10, r13d   ; relu(y)^2 -> bf16 [n, 8192]
    KSTAG   PH_SH_DN
    mov     r8, [rsp + 24]
    mov     r10, [r8 + ErgoLayer.shared_dn_full]
    CB_DENSE DG_L0DN, ebx, [rbp + CbGpuWs.sh_f32], [rbp + CbGpuWs.ffn_mid_bf16], r10, r13d   ; bf16 [n, 8192]
.shov_add:
    KSTAG   PH_NORM_ACC
    ; routed partial rows r0.. (cb_p2p_a, BF16) += RMSNorm(shared rows) * shared_expert_output_norm
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     ecx, r12d
    shl     rcx, 14
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    mov     [rax + 0x08], rdx
    mov     r8, [rsp + 24]
    mov     rdx, [r8 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_F32_ONE
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_NORM_ADD_BF16
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
.shov_sig:
    mov     eax, [cb_sig_cur + rbx*4]
    inc     dword [cb_sig_cur + rbx*4]
    and     eax, (CB_SIG_N - 1)
    shl     rax, 6
    mov     rcx, rbx
    shl     rcx, 18                 ; CB_SIG_N * 64
    add     rax, rcx
    add     rax, [cb_sig_pool]
    mov     [cb_ov_sig + rbx*8], rax
    mov     edi, ebx
    mov     rsi, rax
    call    kfd_mgpu_signal
    inc     ebx
    jmp     .shov_g
.shov_ar:
    mov     esi, 1
    call    kfd_mgpu_select_queue_all
    xor     ebx, ebx
.shov_w:
    cmp     ebx, [g_n_gpus]
    jge     .shov_w_done
    mov     edi, ebx
    mov     rsi, [cb_ov_sig + rbx*8]
    call    kfd_mgpu_wait_sig
    inc     ebx
    jmp     .shov_w
.shov_w_done:
    KSTAG   PH_AR_FFN
    mov     eax, [rsp + 56]
    mov     [cb_ar_row0], eax
    mov     edi, [rsp + 8]
    sub     edi, [rsp + 56]
    cmp     edi, [rsp + 84]
    cmova   edi, [rsp + 84]
    test    edi, edi
    jz      .shov_noar
    mov     esi, CbGpuWs.br_f32
    call    cb_ar_8k_bf16_to_f32
.shov_noar:
    mov     dword [cb_ar_row0], 0
    xor     esi, esi
    call    kfd_mgpu_select_queue_all
    inc     dword [rsp + 80]
    jmp     .shov_c
.shov_end:
    ; queue A continues (FFN tail) after queue B's last all-reduce
    xor     ebx, ebx
.shov_e:
    cmp     ebx, [g_n_gpus]
    jge     .ffn_tail
    mov     eax, [cb_sig_cur + rbx*4]
    inc     dword [cb_sig_cur + rbx*4]
    and     eax, (CB_SIG_N - 1)
    shl     rax, 6
    mov     rcx, rbx
    shl     rcx, 18
    add     rax, rcx
    add     rax, [cb_sig_pool]
    mov     r12, rax
    mov     edi, ebx
    mov     esi, 1
    call    kfd_mgpu_select_queue
    mov     edi, ebx
    mov     rsi, r12
    call    kfd_mgpu_signal
    mov     edi, ebx
    xor     esi, esi
    call    kfd_mgpu_select_queue
    mov     edi, ebx
    mov     rsi, r12
    call    kfd_mgpu_wait_sig
    inc     ebx
    jmp     .shov_e

.sh_ar:
    cmp     dword [rsp + 64], 2
    jne     .sh_ar_fold
    cmp     dword [cb_ar_tail_now], 0
    jne     .ffn_at                 ; token-parallel: the routed partials hold the normed shared rows
    KSTAG   PH_AR_FFN
    mov     edi, [rsp + 8]          ; one all-reduce of M rows: routed + normed shared -> br_f32
    mov     esi, CbGpuWs.br_f32
    call    cb_ar_8k_bf16_to_f32
    jmp     .ffn_tail
.sh_ar_fold:
    cmp     dword [rsp + 64], 0
    je      .sh_ar_sep
    KSTAG   PH_AR_FFN
    mov     edi, [rsp + 8]
    shl     edi, 1                  ; one all-reduce of 2M rows -> br_f32 [routed | shared]
    mov     esi, CbGpuWs.br_f32
    call    cb_ar_8k_bf16_to_f32
    jmp     .shn_start
.sh_ar_sep:
    KSTAG   PH_AR_SH
    mov     edi, [rsp + 8]
    mov     esi, CbGpuWs.sh_f32
    call    cb_ar_8k_bf16_to_f32
.shn_start:

    KSTAG   PH_NORM_ACC
    ; B9. br_f32 += RMSNorm(sh_f32) * shared_expert_output_norm
    xor     ebx, ebx
.shn_g:
    cmp     ebx, [g_n_gpus]
    jge     .ffn_tail
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r13, rax
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.br_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sh_f32]
    cmp     dword [rsp + 64], 0
    je      .shn_src
    mov     rdx, [rbp + CbGpuWs.br_f32]  ; folded: shared sum = br_f32 rows M..2M-1 (f32 row = 32 KiB)
    mov     ecx, [rsp + 8]
    shl     rcx, 15
    add     rdx, rcx
.shn_src:
    mov     [rax + 0x08], rdx
    mov     rdx, [r13 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_F32_ONE
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_ERGO_NORM_ACC_ROWS
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .shn_g

.ffn_at_sh:
    mov     dword [rsp + 64], 3     ; add sh_f32
.ffn_at:
    KSTAG   PH_AR_FFN
    ; FFN all-reduce + tail in one kernel: br = sum of the partials (+ sh_f32); x_hidden = bc*RMSNorm(br)*post_ffn_norm
    ; + rc*x_hidden; x = RMSNorm(x_hidden) * (attention_norm of il+1 | final norm after il = 63)
    cmp     dword [cb_ar_of_lay], 0
    jne     .ffn_at_slot            ; the slots were taken with the scatter
    call    cb_ar_begin
.ffn_at_slot:
    xor     ebx, ebx
.ffn_at_g:
    lea     eax, [r14d + 1]
    mov     rdx, [g_ergo_final_norm + rbx*8]
    cmp     eax, MS_N_LAYER
    jae     .ffn_at_nw
    mov     edi, ebx
    mov     esi, eax
    call    ergo_get_layer
    mov     rdx, [rax + ErgoLayer.attn_norm]
.ffn_at_nw:
    mov     [cb_at + CbAt.nw], rdx
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [cb_at + CbAt.in], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [cb_at + CbAt.res], rdx
    mov     rdx, [rax + ErgoLayer.post_ffn_norm]
    mov     [cb_at + CbAt.pw], rdx
    mov     rdx, [rax + ErgoLayer.ffn_res_bc]
    mov     [cb_at + CbAt.bc], rdx
    mov     rdx, [rax + ErgoLayer.ffn_res_rc]
    mov     [cb_at + CbAt.rc], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [cb_at + CbAt.out], rdx
    xor     edx, edx
    cmp     dword [rsp + 64], 3
    jne     .ffn_at_add
    mov     rdx, [rbp + CbGpuWs.sh_f32]
.ffn_at_add:
    mov     [cb_at + CbAt.add], rdx
    mov     edi, ebx
    mov     edx, [rsp + 8]
    cmp     dword [cb_ar_of_lay], 0
    je      .ffn_at_std
    call    cb_disp_ar2p
    jmp     .ffn_at_next
.ffn_at_std:
    mov     esi, CK_AR2_TAIL
    call    cb_disp_ar_tail
.ffn_at_next:
    inc     ebx
    cmp     ebx, [g_n_gpus]
    jb      .ffn_at_g
    jmp     .layer_next

.ffn_tail:
    KSTAG   PH_TAIL
    ; FFN tail: x_hidden = bc*RMSNorm(br)*post_ffn_norm + rc*x_hidden;
    ; x = RMSNorm(x_hidden) * (attention_norm of il+1 | final norm after il = 63)
    xor     ebx, ebx
.tail_g:
    cmp     ebx, [g_n_gpus]
    jge     .layer_next
    lea     eax, [r14d + 1]
    cmp     eax, MS_N_LAYER
    jb      .tail_next_attn
    mov     rax, [g_ergo_final_norm + rbx*8]
    mov     [rsp + 56], rax
    jmp     .tail_go
.tail_next_attn:
    mov     edi, ebx
    lea     esi, [r14d + 1]
    call    ergo_get_layer
    mov     rax, [rax + ErgoLayer.attn_norm]
    mov     [rsp + 56], rax
.tail_go:
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r10, rax
    mov     edi, ebx
    mov     rsi, [r10 + ErgoLayer.post_ffn_norm]
    mov     rdx, [r10 + ErgoLayer.ffn_res_bc]
    mov     rcx, [r10 + ErgoLayer.ffn_res_rc]
    mov     r8, [rsp + 56]
    mov     r9d, [rsp + 8]
    call    cb_disp_blend
    inc     ebx
    jmp     .tail_g

.mono_attn:                         ; cut attn: the kernel's tail leaves x_hidden and x_bf16 as A6 + A7 do
    KSTAG   PH_ATTN
    call    cb_mono_enqueue
    call    cb_mono_at_attn
    jmp     .ffn_start
.mono_all:
    KSTAG   PH_ATTN
    call    cb_mono_enqueue
    jmp     .layer_next
.mono_ffn:                          ; cut ffn: behind today's attention and its tail
    KSTAG   PH_MOE_UP
    call    cb_mono_enqueue
    jmp     .layer_next

.layer_next:
    ; DSpark taps: pack this layer's residual into the drafter's tap buffer (no-op off the 5 tap layers)
    mov     rax, [rsp + 0]
    cmp     dword [rax + CbFwdArgs.capture_taps], 0
    je      .no_tap
    mov     edi, r14d
    mov     esi, [rsp + 8]
    call    ergo_cb_dspark_capture
.no_tap:
    ; Kick GPUs after layer 0 and every 4 layers to overlap host enqueue with GPU execution
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .do_kick
    test    r14d, r14d
    jnz     .no_kick
.do_kick:
    call    kfd_mgpu_kick_all
.no_kick:
    inc     r14d
    jmp     .layer_lp

    ; --- Stage 2: LM head (x_bf16 already holds RMSNorm(x_hidden) * norm.weight) ---
    KSTAG_FIXED PH_LMHEAD
.final_stage:
    mov     r14d, [rsp + 48]        ; n_lm
    test    r14d, r14d
    jz      .sync_only

    xor     ebx, ebx
.lm_g:
    cmp     ebx, [g_n_gpus]
    jge     .lm_enqueued
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     r12, [rsp + 0]
    cmp     qword [r12 + CbFwdArgs.lm_row_idx], 0
    je      .lm_contig
    ; Gather the selected rows: x_bf16[lm_row_idx[j]] -> x_norm F32 [n_lm] -> ffn_mid_bf16
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [cb_meta_dev + rbx*8]
    add     rdx, CB_SM_LM_ROWS
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     [rax + 0x1C], r14d
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_EMBED_BF16
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    shl     ecx, 10                 ; n_lm * (8192 / 512) * 64
    mov     edi, ebx
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    mov     r8d, r14d
    shl     r8d, 13
    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    mov     rdx, [rbp + CbGpuWs.ffn_mid_bf16]
    mov     rcx, [rbp + CbGpuWs.x_norm]
    call    cb_disp_flat
    mov     r13, [rbp + CbGpuWs.ffn_mid_bf16]
    jmp     .lm_gemm
.lm_contig:
    mov     r13, [rbp + CbGpuWs.x_bf16]
    mov     eax, [rsp + 52]
    shl     rax, 14                 ; lm_start_tok * 8192 * 2
    add     r13, rax
.lm_gemm:
    ; logits F32 [n_lm, 65536] = A x output[65536, 8192]^T
    mov     r10, [g_ergo_output_w + rbx*8]
    CB_GEMM ebx, [rbp + CbGpuWs.logits], r13, r10, r14d, MS_VOCAB_PER_GPU, MS_HIDDEN, 0

    cmp     qword [ergo_cb_sample_hook], 0
    jne     .lm_next_g
    ; Greedy: k_lmhead_softcap_argmax with write_capped = 2 (raw argmax, no softcap)
    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rcx, rbx
    shl     rcx, 13                 ; g * 2048 * 4
    mov     rdx, [cb_argmax_vals]
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_argmax_ids]
    add     rdx, rcx
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_VOCAB_PER_GPU
    mov     ecx, ebx
    shl     ecx, 16                 ; vocab_offset = g * 65536
    mov     [rax + 0x1C], ecx
    mov     [rax + 0x20], r14d      ; B = n_lm
    mov     dword [rax + 0x24], 2   ; raw argmax
    mov     r12, rax
    mov     edi, ebx
    mov     esi, CK_LMHEAD_ARGMAX
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r14d
    shl     ecx, 5                  ; n_lm * 32
    mov     edi, ebx
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
.lm_next_g:
    inc     ebx
    jmp     .lm_g

.lm_enqueued:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cb_prof + 16], rax
    KSTAG_FIXED PH_SAMPLE
    cmp     dword [cb_mono_used], 0         ; monokernel step: nothing is sampled before its error word was read
    je      .mono_ok
    cmp     qword [ergo_cb_sample_hook], 0
    je      .mono_ok                        ; (.lm_argmax syncs itself)
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
    call    cb_mono_failed
    test    eax, eax
    jnz     .mono_retry
.mono_ok:
    mov     rax, [ergo_cb_sample_hook]
    test    rax, rax
    jz      .lm_argmax
    ; Sampling hook: syncs, samples from ergo_cb_get_logits(g), writes out_preds
    call    kfd_mgpu_kick_all
    mov     r12, [rsp + 0]
    mov     rdi, r12
    mov     esi, r14d
    mov     rdx, [r12 + CbFwdArgs.lm_row_idx]
    mov     rax, [ergo_cb_sample_hook]
    call    rax
    call    cb_lamp_err_rc
    jmp     .ret

.lm_argmax:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
    call    cb_mono_failed
    test    eax, eax
    jnz     .mono_retry
    mov     r12, [rsp + 0]
    mov     rdi, [r12 + CbFwdArgs.out_preds]
    mov     esi, r14d
    mov     rdx, [r12 + CbFwdArgs.lm_row_idx]
    call    cb_reduce_argmax_host
    xor     eax, eax
    call    cb_lamp_err_rc
    jmp     .ret

.sync_only:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
    call    cb_mono_failed
    test    eax, eax
    jnz     .mono_retry
    xor     eax, eax
    call    cb_lamp_err_rc
    jmp     .ret

.mono_retry:
    mov     eax, -CB_MONO_RETRY
    jmp     .ret

.err_inval:
    mov     eax, -22
.ret:
    call    cb_kstamp_end           ; disarm; write the step's stamps if eax >= 0 (preserves all)
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ============================================================================
; cb_publish_meta(rdi = CbFwdArgs*, esi = M, edx = n_tiles, ecx = n_lm)
; Writes this step's GPU-read metadata from cb_meta_host into every GPU's cb_meta_dev (tok_meta, the tile
; lists, the LM row map), then syncs the block-table rows the step reads into every GPU's VRAM mirrors:
; for each request slot in the batch, entries [0, pages needed) of bt_full and bt_swa are compared in
; 32-byte blocks against the shadow, and only changed blocks are written (to the shadow and every mirror).
; The scheduler's tables are plain host memory; nothing on the GPU reads them.
; ============================================================================
cb_publish_meta:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi
    mov     [rsp + 0], esi          ; M
    mov     [rsp + 4], edx          ; n_tiles
    mov     [rsp + 8], ecx          ; n_lm

    ; 1. metadata, every GPU
    xor     ebx, ebx
.pm_g:
    cmp     ebx, [g_n_gpus]
    jge     .pm_bt
    mov     rbp, [cb_meta_dev + rbx*8]
    lea     rsi, [cb_meta_host + CB_SM_TOK_META]
    lea     rdi, [rbp + CB_SM_TOK_META]
    mov     ecx, [rsp + 0]          ; M u64
    rep     movsq
    lea     rsi, [cb_meta_host + CB_SM_ATTN_TILES]
    lea     rdi, [rbp + CB_SM_ATTN_TILES]
    mov     ecx, [rsp + 4]
    shl     ecx, 1                  ; 16 B a tile
    rep     movsq
    mov     ecx, [cb_n_pf_tiles]
    test    ecx, ecx
    jz      .pm_lm
    lea     rsi, [cb_meta_host + CB_SM_ATTN_PF_TILES]
    lea     rdi, [rbp + CB_SM_ATTN_PF_TILES]
    shl     ecx, 1
    rep     movsq
    mov     ecx, [cb_n_dec_tiles]
    lea     rsi, [cb_meta_host + CB_SM_ATTN_DEC_TILES]
    lea     rdi, [rbp + CB_SM_ATTN_DEC_TILES]
    shl     ecx, 1
    rep     movsq
    mov     ecx, [cb_n_dq]
    test    ecx, ecx
    jz      .pm_lm
    lea     rsi, [cb_meta_host + CB_SM_DQ_LIST]
    lea     rdi, [rbp + CB_SM_DQ_LIST]
    shl     ecx, 1
    rep     movsq
    mov     ecx, [cb_n_pf32_tiles]
    lea     rsi, [cb_meta_host + CB_SM_ATTN_PF32_TILES]
    lea     rdi, [rbp + CB_SM_ATTN_PF32_TILES]
    shl     ecx, 1
    rep     movsq
.pm_lm:
    cmp     dword [cb_gw_on], 0
    je      .pm_gw_done
    lea     rsi, [cb_meta_host + CB_SM_GW_DEC]
    lea     rdi, [rbp + CB_SM_GW_DEC]
    mov     ecx, [cb_gw_n_dec]
    rep     movsd
    mov     ecx, [cb_gl_n]
    test    ecx, ecx
    jz      .pm_gl_done
    lea     rsi, [cb_meta_host + CB_SM_GL_MAP]
    lea     rdi, [rbp + CB_SM_GL_MAP]
    shl     ecx, 1                  ; 16 B a workgroup
    rep     movsq
    lea     rsi, [cb_meta_host + CB_SM_GL_MRG]
    lea     rdi, [rbp + CB_SM_GL_MRG]
    mov     ecx, [cb_gl_n_mrg]
    shl     ecx, 1
    rep     movsq
.pm_gl_done:
    lea     rsi, [cb_meta_host + CB_SM_GW_PF]
    lea     rdi, [rbp + CB_SM_GW_PF]
    mov     ecx, [cb_gw_n_pf]
    rep     movsd
    lea     rsi, [cb_meta_host + CB_SM_GW_NS]
    lea     rdi, [rbp + CB_SM_GW_NS]
    mov     ecx, [rsp + 0]          ; M
    rep     movsd
.pm_gw_done:
    cmp     qword [r12 + CbFwdArgs.lm_row_idx], 0
    je      .pm_g_next
    mov     ecx, [rsp + 8]
    test    ecx, ecx
    jle     .pm_g_next
    lea     rsi, [cb_meta_host + CB_SM_LM_ROWS]
    lea     rdi, [rbp + CB_SM_LM_ROWS]
    rep     movsd
.pm_g_next:
    inc     ebx
    jmp     .pm_g

    ; 2. block tables: pages needed per slot = max over its tiles of (seq_pos + tile_m - 1) / 16 + 1
.pm_bt:
    lea     rdi, [cb_bt_need]
    xor     eax, eax
    mov     ecx, CB_MAX_REQS
    rep     stosd
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 4]
.pm_need:
    test    ecx, ecx
    jz      .pm_rows
    mov     edx, [rsi + 8]          ; req_slot
    cmp     edx, CB_MAX_REQS
    jae     .pm_need_next
    mov     eax, [rsi + 4]          ; seq_pos
    add     eax, [rsi + 12]         ; + tile_m
    dec     eax
    shr     eax, 4
    inc     eax                     ; pages
    add     eax, 7
    and     eax, -8                 ; whole 32-byte blocks
    cmp     eax, [r12 + CbFwdArgs.max_pages_req]
    jbe     .pm_need_cap
    mov     eax, [r12 + CbFwdArgs.max_pages_req]
.pm_need_cap:
    cmp     eax, [cb_bt_need + rdx*4]
    jbe     .pm_need_next
    mov     [cb_bt_need + rdx*4], eax
.pm_need_next:
    add     rsi, 16
    dec     ecx
    jmp     .pm_need
.pm_rows:
    xor     r13d, r13d              ; slot
.pm_slot:
    cmp     r13d, CB_MAX_REQS
    jge     .pm_done
    mov     r14d, [cb_bt_need + r13*4]
    test    r14d, r14d
    jz      .pm_slot_next
    mov     eax, r13d
    imul    eax, [r12 + CbFwdArgs.max_pages_req]
    shl     rax, 2
    mov     r15, rax                ; row byte offset
    mov     rdi, [r12 + CbFwdArgs.bt_full]
    lea     rsi, [cb_bt_full_shadow]
    lea     rdx, [cb_bt_full_dev]
    call    cb_sync_bt_row
    mov     rdi, [r12 + CbFwdArgs.bt_swa]
    lea     rsi, [cb_bt_swa_shadow]
    lea     rdx, [cb_bt_swa_dev]
    call    cb_sync_bt_row
.pm_slot_next:
    inc     r13d
    jmp     .pm_slot
.pm_done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_sync_bt_row(rdi = source table, rsi = shadow, rdx = &mirror pointers[gpu]; r15 = row byte offset,
; r14d = entries to sync, a multiple of 8). Clobbers rax, rcx, r8-r11, ymm0-1.
cb_sync_bt_row:
    add     rdi, r15
    add     rsi, r15
    xor     ecx, ecx                ; byte offset in the row
    lea     r8d, [r14d * 4]
.sb_lp:
    cmp     ecx, r8d
    jae     .sb_ret
    vmovdqu ymm0, [rdi + rcx]
    vpcmpeqd ymm1, ymm0, [rsi + rcx]
    vpmovmskb eax, ymm1
    cmp     eax, -1
    je      .sb_next
    vmovdqu [rsi + rcx], ymm0
    inc     qword [cb_bt_sync_blocks]
    xor     r9d, r9d
.sb_g:
    cmp     r9d, [g_n_gpus]
    jge     .sb_next
    mov     r10, [rdx + r9*8]
    add     r10, r15
    vmovdqu [r10 + rcx], ymm0
    inc     r9d
    jmp     .sb_g
.sb_next:
    add     ecx, 32
    jmp     .sb_lp
.sb_ret:
    ret

; ============================================================================
; i32 ergo_cb_dflash2_step(rdi = const CbDfArgs *): the serve layer's drafting entry -> DSpark
; (dspark/dspark_runner.asm; -38 until ergo_cb_dspark_init has run).
; ============================================================================
extern ergo_cb_dspark_step_df
extern ergo_cb_dspark_capture
extern dsp_kern, dsp_kern_count
ergo_cb_dflash2_step:
muse_cb_dflash2_step:
    cmp     dword [ergo_kstamp_dsp], 0
    je      ergo_cb_dspark_step_df
    push    rbx                                 ; stamped: header M = context rows, n_tiles = drafting requests, n_lm = 0xD5
    mov     rbx, rdi
    lea     rdi, [cb_ks_dsp_args]
    mov     eax, [rbx + CbDfArgs.n_ctx]
    mov     [rdi + CbFwdArgs.M], eax
    mov     eax, [rbx + CbDfArgs.c_draft]
    mov     [rdi + CbFwdArgs.n_tiles], eax
    mov     esi, 0xD5
    call    cb_kstamp_begin_any
    mov     rdi, rbx
    call    ergo_cb_dspark_step_df
    call    cb_kstamp_end
    pop     rbx
    ret

%include "ergo_mono.inc"
