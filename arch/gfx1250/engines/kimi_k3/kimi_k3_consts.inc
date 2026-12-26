; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/kimi_k3/kimi_k3_consts.inc
; Moonshot Kimi K3 / K3.1 Pro (amd/Kimi-K3-Quark-MXFP4-AttnFP8)
; + RadixArk/Kimi-K3-DSpark Constants & Weight ABI (gfx1250 TP8/EP8)
;
; Verified against HF configs & safetensors headers:
; - Target: amd/Kimi-K3-Quark-MXFP4-AttnFP8 (93 layers, 1,523.78 GB, 96 shards)
;   * hidden_size = 7168, vocab_size = 163840 (TP8: 20480/GPU exact!)
;   * Layer 0: Dense MLP (intermediate_size = 33792, Quark MXFP4)
;   * Layers 1..92: Latent MoE (896 experts -> EP8: 112/GPU, top_k = 16,
;     routed_expert_hidden_size = 3584, moe_intermediate_size = 3072,
;     Quark MXFP4 E2M1 + E8M0; 2 shared experts -> inter = 6144 BF16)
;   * Hybrid 3:1 Attention (69 KDA + 24 MLA, all *self_attn* FP8 E4M3 per-ch):
;     - KDA (69 layers): 96 heads (12/GPU), head_dim = 128, conv_k = 4,
;       gate_lower_bound = -5.0, full-rank g_proj + FusedRMSNormGated(sigmoid)
;     - MLA (24 layers, 0-idx 3,7,11,..,91,92): 96 heads (12/GPU),
;       q_lora_rank = 1536, kv_lora_rank = 512, qk_nope = 128, qk_rope = 64,
;       v_head_dim = 128, mla_use_nope = true, mla_use_output_gate = true
;   * Attention Residuals (attn_res_block_size = 12, max 9 blocks)
;   * Activation: SituAndMul (beta = 4.0f, linear_beta = 25.0f)
; - Drafter: RadixArk/Kimi-K3-DSpark (5 layers, 4.50 GB, BF16)
;   * hidden_size = 7168, intermediate_size = 14336, 64 Q / 16 KV heads, d=64
;   * block_size = 7, mask_token_id = 163824, target_layers = [7,23,51,67,83]
;   * markov_rank = 256 (VanillaMarkov), confidence_head_with_markov = true
; ============================================================================

; --- Parallelism (DPX 8-way TP8/EP8 on 8x gfx1250 DPX) ---
%define K3_TP_SIZE                  8
%define K3_EP_SIZE                  8
%define K3_VOCAB_PER_GPU            20480           ; 163840 / 8 (exact)
%define K3_HEADS_PER_GPU            12              ; 96 / 8 (exact)
%define K3_EXPERTS_PER_GPU          112             ; 896 / 8 (exact)

; --- Fixed Target Model Geometry ---
%define K3_N_LAYER                  93
%define K3_HIDDEN                   7168
%define K3_VOCAB                    163840
%define K3_DENSE_INTER              33792           ; Layer 0 dense MLP
%define K3_MOE_HIDDEN               3584            ; routed_expert_hidden_size
%define K3_MOE_INTER                3072            ; moe_intermediate_size
%define K3_SHARED_INTER             6144            ; 2 * 3072
%define K3_N_EXPERT                 896
%define K3_TOP_K                    16
%define K3_ATTN_RES_BLOCK_SIZE      12
%define K3_MAX_RES_BLOCKS           9               ; ceil(93/12) + 1

; --- Attention Geometry ---
%define K3_N_HEAD                   96
%define K3_KDA_HEAD_DIM             128
%define K3_KDA_PROJ_DIM             12288           ; 96 * 128
%define K3_KDA_PROJ_PER_GPU         1536            ; 12 * 128
%define K3_KDA_CONV_K               4

%define K3_MLA_Q_LORA               1536
%define K3_MLA_KV_LORA              512
%define K3_MLA_QK_NOPE              128
%define K3_MLA_QK_ROPE              64
%define K3_MLA_Q_HEAD_DIM           192             ; 128 + 64
%define K3_MLA_V_HEAD_DIM           128
%define K3_MLA_KV_A_DIM             576             ; 512 + 64

; --- RadixArk DSpark Drafter Geometry ---
%define DS_N_LAYER                  5
%define DS_HIDDEN                   7168
%define DS_INTER                    14336
%define DS_N_HEAD                   64
%define DS_N_KV_HEAD                16
%define DS_HEAD_DIM                 64
%define DS_BLOCK_SIZE               7
%define DS_MARKOV_RANK              256
%define DS_CONF_DIM                 7424            ; 7168 + 256
%define DS_FC_IN_DIM                35840           ; 5 * 7168
%define DS_MASK_TOKEN_ID            163824

; --- Special Token IDs ---
%define K3_BOS_ID                   163584
%define K3_EOS_ID                   163586
%define K3_PAD_ID                   163839

; --- Exact IEEE-754 F32 Constants ---
%define K3_RMS_EPS_F32              0x3727C5AC      ; 1e-5f
%define K3_SITU_BETA_F32            0x40800000      ; 4.0f
%define K3_SITU_INV_BETA_F32        0x3E800000      ; 0.25f
%define K3_SITU_LIN_BETA_F32        0x41C80000      ; 25.0f
%define K3_SITU_INV_LIN_BETA_F32    0x3D23D70A      ; 0.04f
%define K3_KDA_GATE_LB_F32          0xC0A00000      ; -5.0f
%define K3_MLA_SCALE_F32            0x3D93CD3A      ; 1/sqrt(192) = 0.072168784f
%define K3_LOG2E_F32                0x3FB8AA3B      ; log2(e) = 1.44269504f
%define K3_NEG_LOG2E_F32            0xBFB8AA3B      ; -log2(e)
%define K3_LN2_F32                  0x3F317218      ; ln(2) = 0.69314718f

; --- Per-layer weight record (per GPU in TP8/EP8, 256 bytes/layer) ---
struc K3Layer
    ; Norms & Attention Residuals (replicated BF16)
    .input_layernorm:               resq 1          ; +0x00 [7168] BF16
    .post_attn_layernorm:           resq 1          ; +0x08 [7168] BF16
    .attn_res_norm:                 resq 1          ; +0x10 [7168] BF16
    .attn_res_proj:                 resq 1          ; +0x18 [7168] BF16
    .mlp_res_norm:                  resq 1          ; +0x20 [7168] BF16
    .mlp_res_proj:                  resq 1          ; +0x28 [7168] BF16

    ; Attention FP8 E4M3 weights + F32 scales (KDA or MLA depending on is_mla)
    .attn_w0:                       resq 1          ; +0x30 KDA: q_proj / MLA: q_a_proj
    .attn_s0:                       resq 1          ; +0x38 scale
    .attn_w1:                       resq 1          ; +0x40 KDA: k_proj / MLA: q_b_proj
    .attn_s1:                       resq 1          ; +0x48 scale
    .attn_w2:                       resq 1          ; +0x50 KDA: v_proj / MLA: kv_a_proj
    .attn_s2:                       resq 1          ; +0x58 scale
    .attn_w3:                       resq 1          ; +0x60 KDA: o_proj / MLA: kv_b_proj
    .attn_s3:                       resq 1          ; +0x68 scale
    .attn_g_w:                      resq 1          ; +0x70 g_proj FP8
    .attn_g_s:                      resq 1          ; +0x78 g_proj F32 scale
    .attn_o_w:                      resq 1          ; +0x80 MLA o_proj FP8 (KDA uses w3)
    .attn_o_s:                      resq 1          ; +0x88 MLA o_proj F32 scale

    ; KDA extras / MLA layernorms
    .kda_q_conv:                    resq 1          ; +0x90 KDA q_conv1d F32 / MLA q_a_norm BF16
    .kda_k_conv:                    resq 1          ; +0x98 KDA k_conv1d F32 / MLA kv_a_norm BF16
    .kda_v_conv:                    resq 1          ; +0xA0 KDA v_conv1d F32
    .kda_fa_w:                      resq 1          ; +0xA8 f_a_proj FP8
    .kda_fa_s:                      resq 1          ; +0xB0 f_a_proj scale
    .kda_fb_w:                      resq 1          ; +0xB8 f_b_proj FP8
    .kda_fb_s:                      resq 1          ; +0xC0 f_b_proj scale
    .kda_b_w:                       resq 1          ; +0xC8 b_proj FP8
    .kda_b_s:                       resq 1          ; +0xD0 b_proj scale
    .kda_A_log:                     resq 1          ; +0xD8 A_log F32
    .kda_dt_bias:                   resq 1          ; +0xE0 dt_bias F32
    .kda_o_norm:                    resq 1          ; +0xE8 o_norm F32 [128]

    ; Flags & MoE / Dense pointers (extended via separate table)
    .is_mla:                        resd 1          ; +0xF0 (0=KDA, 1=MLA)
    .is_dense:                      resd 1          ; +0xF4 (1=Layer 0 dense MLP, 0=MoE)
    .moe_table:                     resq 1          ; +0xF8 -> K3MoeLayer struct
endstruc

struc K3MoeLayer
    .router_w:                      resq 1          ; +0x00 [896, 7168] BF16
    .router_bias:                   resq 1          ; +0x08 [896] F32
    .routed_dn_w:                   resq 1          ; +0x10 [3584, 7168] BF16
    .routed_norm_w:                 resq 1          ; +0x18 [3584] BF16
    .routed_up_w:                   resq 1          ; +0x20 [7168, 3584] BF16
    .shared_gate_w:                 resq 1          ; +0x28 [6144, 7168] BF16
    .shared_up_w:                   resq 1          ; +0x30 [6144, 7168] BF16
    .shared_dn_w:                   resq 1          ; +0x38 [7168, 6144] BF16
    ; Local EP8 experts (112 experts/GPU) MXFP4 contiguous buffers:
    .exp_w1_fp4:                    resq 1          ; +0x40 [112, 3072, 1792] U8
    .exp_w1_scale:                  resq 1          ; +0x48 [112, 3072, 112]  U8
    .exp_w3_fp4:                    resq 1          ; +0x50 [112, 3072, 1792] U8
    .exp_w3_scale:                  resq 1          ; +0x58 [112, 3072, 112]  U8
    .exp_w2_fp4:                    resq 1          ; +0x60 [112, 3584, 1536] U8
    .exp_w2_scale:                  resq 1          ; +0x68 [112, 3584, 96]   U8
    ._pad:                          resq 2          ; +0x70..+0x7F (128B aligned)
endstruc
