; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_flash/glm53_consts.inc
; GLM-5.3-Flash (amd/GLM-5.3-Flash-Quark-MXFP4) 2x gfx1250 DPX EP2 Constants
;
; Verified against amd/GLM-5.3-Flash-Quark-MXFP4 config.json & safetensors:
;   - Architecture: Glm5NextForConditionalGeneration (glm5_next_text)
;   - 45 text layers (L0..L44; L45 MTP ignored for greedy decode)
;   - hidden_size = 4096, mHC hc_mult = 4, hc_sinkhorn_iters = 20, hc_eps = 1e-6
;   - 34 KDA Linear Attention layers (il % 4 != 3): 64 heads, head_dim = 128,
;     conv_k = 4, gate_lower_bound = -5.0, all BF16 weights + F32 A_log/dt_bias
;   - 11 MLA NoPE Full Attention layers (il % 4 == 3: 3,7,11,...,43):
;     64 heads, q_lora_rank = 1536, kv_lora_rank = 512, qk_nope_head_dim = 256,
;     qk_rope_head_dim = 0 (NoPE!), v_head_dim = 256, FP8 128x128 q_a/q_b/kv_a/o,
;     BF16 kv_b_proj [32768, 512], weight-absorbed decode
;   - Layers 0..2: Dense MLP (inter = 12288, FP8 128x128, clamped SwiGLU 10.0)
;   - Layers 3..44: MoE (288 routed experts top-8 + 1 shared expert, inter = 2048,
;     Quark OCP MXFP4 U8+E8M0 group_size=32, clamped SwiGLU 10.0,
;     sigmoid router + e_score_correction_bias, routed_scaling_factor = 2.5)
;   - EP2 across GPUs 0 & 1: 144 routed experts/GPU (~92.5 GiB/GPU < 144 GiB HBM4)
;   - vocab_size = 154880, eos = {154820, 154827, 154829}, pad = 154820
; ============================================================================

%define GLM_EP_SIZE                 2
%define GLM_N_LAYER                 45
%define GLM_N_DENSE                 3           ; layers 0, 1, 2
%define GLM_HIDDEN                  4096
%define GLM_HC_MULT                 4
%define GLM_HC_FLAT                 16384       ; 4 * 4096
%define GLM_HC_OUT                  24          ; (2 + 4) * 4

; KDA Linear Attention (il % 4 != 3) — TP2 across GPUs 0 & 1 (32 heads/GPU)
%define GLM_KDA_HEADS               64
%define GLM_KDA_HEADS_LOCAL         32          ; 64 / 2 (TP2)
%define GLM_KDA_HDIM                128
%define GLM_KDA_DIM                 8192        ; 64 * 128
%define GLM_KDA_DIM_LOCAL           4096        ; 32 * 128 (TP2)
%define GLM_KDA_CONV_K              4

; MLA NoPE Full Attention (il % 4 == 3) — TP2 across GPUs 0 & 1 (32 heads/GPU)
%define GLM_MLA_HEADS               64
%define GLM_MLA_HEADS_LOCAL         32          ; 64 / 2 (TP2)
%define GLM_MLA_Q_RANK              1536
%define GLM_MLA_KV_RANK             512
%define GLM_MLA_HDIM                256
%define GLM_MLA_Q_DIM               16384       ; 64 * 256
%define GLM_MLA_Q_DIM_LOCAL         8192        ; 32 * 256 (TP2)
%define GLM_MLA_KVB_ROWS            32768       ; 64 * (256 + 256)

; MLP / MoE — TP2 Dense MLP (6144/GPU) + EP2 MoE (144 experts/GPU)
%define GLM_DENSE_INTER             12288
%define GLM_DENSE_INTER_LOCAL       6144        ; 12288 / 2 (TP2)
%define GLM_MOE_INTER               2048
%define GLM_N_EXPERT                288
%define GLM_N_EXPERT_USED           8
%define GLM_EXPERTS_PER_GPU         144         ; 288 / 2 (EP2)

%define GLM_VOCAB                   154880
%define GLM_MAX_SEQ                 2048

; Special token IDs
%define GLM_PAD_ID                  154820
%define GLM_EOS_ID_0                154820
%define GLM_EOS_ID_1                154827
%define GLM_EOS_ID_2                154829

; Exact IEEE-754 F32 Constants
%define GLM_RMS_EPS_F32             0x3727C5AC  ; 1e-5f
%define GLM_HC_EPS_F32              0x358637BD  ; 1e-6f
%define GLM_L2_EPS_F32              0x358637BD  ; 1e-6f
%define GLM_ROUTER_EPS_F32          0x1E3CE508  ; 1e-20f
%define GLM_KDA_SCALE_F32           0x3DB504F3  ; 1 / sqrt(128) = 0.08838834765f
%define GLM_KDA_GATE_LB_F32         0xC0A00000  ; -5.0f
%define GLM_MLA_SCALE_F32           0x3D800000  ; 1 / sqrt(256) = 0.0625f
%define GLM_SWIGLU_LIM_F32          0x41200000  ; 10.0f
%define GLM_SWIGLU_NEG_LIM_F32      0xC1200000  ; -10.0f
%define GLM_ROUTED_SCALE_F32        0x40200000  ; 2.5f
%define GLM_LOG2E_F32               0x3FB8AA3B  ; log2(e)
%define GLM_NEG_LOG2E_F32           0xBFB8AA3B  ; -log2(e)

; Per-layer weight & state record (per GPU, 384 bytes/layer)
struc Glm53Layer
    ; mHC Attention (replicated)
    .hc_attn_fn:        resq 1      ; +0x000 BF16 [24, 16384]
    .hc_attn_base:      resq 1      ; +0x008 F32  [24]
    .hc_attn_scale:     resq 1      ; +0x010 F32  [3]
    ; mHC FFN (replicated)
    .hc_ffn_fn:         resq 1      ; +0x018 BF16 [24, 16384]
    .hc_ffn_base:       resq 1      ; +0x020 F32  [24]
    .hc_ffn_scale:      resq 1      ; +0x028 F32  [3]
    ; LayerNorms (replicated)
    .in_norm:           resq 1      ; +0x030 BF16 [4096]
    .post_norm:         resq 1      ; +0x038 BF16 [4096]

    ; KDA Linear Attention weights (valid when is_mla == 0)
    .kda_q_proj:        resq 1      ; +0x040 BF16 [8192, 4096]
    .kda_k_proj:        resq 1      ; +0x048 BF16 [8192, 4096]
    .kda_v_proj:        resq 1      ; +0x050 BF16 [8192, 4096]
    .kda_o_proj:        resq 1      ; +0x058 BF16 [4096, 8192]
    .kda_q_conv:        resq 1      ; +0x060 BF16 [8192, 4]
    .kda_k_conv:        resq 1      ; +0x068 BF16 [8192, 4]
    .kda_v_conv:        resq 1      ; +0x070 BF16 [8192, 4]
    .kda_f_a:           resq 1      ; +0x078 BF16 [128, 4096]
    .kda_f_b:           resq 1      ; +0x080 BF16 [8192, 128]
    .kda_g_a:           resq 1      ; +0x088 BF16 [128, 4096]
    .kda_g_b:           resq 1      ; +0x090 BF16 [8192, 128]
    .kda_b_proj:        resq 1      ; +0x098 BF16 [64, 4096]
    .kda_a_log:         resq 1      ; +0x0A0 F32  [64]
    .kda_dt_bias:       resq 1      ; +0x0A8 F32  [8192]
    .kda_o_norm:        resq 1      ; +0x0B0 BF16 [128]
    ; KDA recurrent & conv state (in VRAM)
    .kda_conv_q_st:     resq 1      ; +0x0B8 F32  [8192, 4]
    .kda_conv_k_st:     resq 1      ; +0x0C0 F32  [8192, 4]
    .kda_conv_v_st:     resq 1      ; +0x0C8 F32  [8192, 4]
    .kda_state:         resq 1      ; +0x0D0 F32  [64, 128, 128]

    ; MLA NoPE Full Attention weights (valid when is_mla == 1)
    .mla_qa_w:          resq 1      ; +0x0D8 F8   [1536, 4096]
    .mla_qa_s:          resq 1      ; +0x0E0 F32  [12, 32]
    .mla_qa_norm:       resq 1      ; +0x0E8 BF16 [1536]
    .mla_qb_w:          resq 1      ; +0x0F0 F8   [16384, 1536]
    .mla_qb_s:          resq 1      ; +0x0F8 F32  [128, 12]
    .mla_kva_w:         resq 1      ; +0x100 F8   [512, 4096]
    .mla_kva_s:         resq 1      ; +0x108 F32  [4, 32]
    .mla_kva_norm:      resq 1      ; +0x110 BF16 [512]
    .mla_kvb_w:         resq 1      ; +0x118 BF16 [32768, 512]
    .mla_o_w:           resq 1      ; +0x120 F8   [4096, 16384]
    .mla_o_s:           resq 1      ; +0x128 F32  [32, 128]
    .mla_kv_cache:      resq 1      ; +0x130 F32  [GLM_MAX_SEQ, 512]

    ; Dense MLP weights (L0..L2, FP8 128x128)
    .dense_g_w:         resq 1      ; +0x138 F8   [12288, 4096]
    .dense_g_s:         resq 1      ; +0x140 F32  [96, 32]
    .dense_u_w:         resq 1      ; +0x148 F8   [12288, 4096]
    .dense_u_s:         resq 1      ; +0x150 F32  [96, 32]
    .dense_d_w:         resq 1      ; +0x158 F8   [4096, 12288]
    .dense_d_s:         resq 1      ; +0x160 F32  [32, 96]

    ; MoE Router + Shared Expert + Local Routed Experts (L3..L44, EP2: 144/GPU)
    .moe_gate_w:        resq 1      ; +0x168 BF16 [288, 4096]
    .moe_gate_bias:     resq 1      ; +0x170 F32  [288]
    .sh_g_w:            resq 1      ; +0x178 U8   [2048, 2048]
    .sh_g_s:            resq 1      ; +0x180 U8   [2048, 128]
    .sh_u_w:            resq 1      ; +0x188 U8   [2048, 2048]
    .sh_u_s:            resq 1      ; +0x190 U8   [2048, 128]
    .sh_d_w:            resq 1      ; +0x198 U8   [4096, 1024]
    .sh_d_s:            resq 1      ; +0x1A0 U8   [4096, 64]
    ; Local routed expert contiguous slabs (144 experts per GPU)
    .exp_g_w:           resq 1      ; +0x1A8 U8   [144, 2048, 2048]
    .exp_g_s:           resq 1      ; +0x1B0 U8   [144, 2048, 128]
    .exp_u_w:           resq 1      ; +0x1B8 U8   [144, 2048, 2048]
    .exp_u_s:           resq 1      ; +0x1C0 U8   [144, 2048, 128]
    .exp_d_w:           resq 1      ; +0x1C8 U8   [144, 4096, 1024]
    .exp_d_s:           resq 1      ; +0x1D0 U8   [144, 4096, 64]

    ; Flags & padding to 512 bytes (power of 2!)
    .is_dense:          resd 1      ; +0x1D8 1 for L0..2, 0 for L3..44
    .is_mla:            resd 1      ; +0x1DC 1 for il%4==3, 0 for KDA
    ._pad:              resq 4      ; +0x1E0..0x1FF
endstruc
; Glm53Layer_size == 512

; Per-GPU activation scratch & runtime pointers (256 bytes)
struc Glm53GpuState
    .streams:           resq 1      ; +0x00 F32 [4, 4096] (mHC residual streams)
    .hc_norm:           resq 1      ; +0x08 F32 [16384]   (unweighted rmsnorm of streams)
    .hc_proj:           resq 1      ; +0x10 F32 [24]      (fn @ hc_norm)
    .hc_pre:            resq 1      ; +0x18 F32 [4]
    .hc_post:           resq 1      ; +0x20 F32 [4]
    .hc_comb:           resq 1      ; +0x28 F32 [16]
    .x_col:             resq 1      ; +0x30 F32 [4096]    (collapsed input)
    .x_norm:            resq 1      ; +0x38 F32 [4096]    (post-RMSNorm input)
    .blk_out:           resq 1      ; +0x40 F32 [4096]    (attn or mlp output)

    ; KDA scratch
    .kda_q:             resq 1      ; +0x48 F32 [8192]
    .kda_k:             resq 1      ; +0x50 F32 [8192]
    .kda_v:             resq 1      ; +0x58 F32 [8192]
    .kda_fa:            resq 1      ; +0x60 F32 [128]
    .kda_g:             resq 1      ; +0x68 F32 [8192]
    .kda_b:             resq 1      ; +0x70 F32 [64]
    .kda_ga:            resq 1      ; +0x78 F32 [128]
    .kda_og:            resq 1      ; +0x80 F32 [8192]
    .kda_y:             resq 1      ; +0x88 F32 [8192]

    ; MLA scratch
    .mla_qa:            resq 1      ; +0x90 F32 [1536]
    .mla_q:             resq 1      ; +0x98 F32 [16384]
    .mla_ckv:           resq 1      ; +0xA0 F32 [512]
    .mla_qabs:          resq 1      ; +0xA8 F32 [32768]   (64 * 512)
    .mla_olat:          resq 1      ; +0xB0 F32 [32768]   (64 * 512)
    .mla_attnv:         resq 1      ; +0xB8 F32 [16384]   (64 * 256)

    ; MLP / MoE scratch
    .mlp_gate:          resq 1      ; +0xC0 F32 [16384]   (12288 for dense, 8*2048 for MoE)
    .mlp_up:            resq 1      ; +0xC8 F32 [12288]   (for dense MLP)
    .router_logits:     resq 1      ; +0xD0 F32 [288]
    .topk_ids:          resq 1      ; +0xD8 I32 [8]
    .topk_w:            resq 1      ; +0xE0 F32 [8]
    .sh_mid:            resq 1      ; +0xE8 F32 [2048]
    .sh_out:            resq 1      ; +0xF0 F32 [4096]
    .moe_local:         resq 1      ; +0xF8 F32 [4096]

    ; P2P Lamport inbox + FP8 LUT + LM head logits/argmax + kernarg slab
    .inbox_p2p:         resq 1      ; +0x100 3-slot P2P inbox (3 * 2 * 16384 = 96 KiB)
    .fp8_lut:           resq 1      ; +0x108 F32 [256] exact OCP E4M3FN -> F32 LUT
    .logits:            resq 1      ; +0x110 F32 [154880]
    .argmax_out:        resq 1      ; +0x118 U32 [1] + partials
    .karg_base:         resq 1      ; +0x120 GTT coherent kernarg ring
    .karg_cur:          resq 1      ; +0x128 current kernarg cursor
    .hc_mean_w:         resq 1      ; +0x130 F32 [4] = {0.25, 0.25, 0.25, 0.25}
    .sh_id_zero:        resq 1      ; +0x138 I32 [8] = {0, -1, -1, -1, -1, -1, -1, -1}
    .sh_w_one:          resq 1      ; +0x140 F32 [8] = {1.0, 0, 0, 0, 0, 0, 0, 0}
    ._pad:              resq 7      ; +0x148..0x17F (384 bytes total)
endstruc
