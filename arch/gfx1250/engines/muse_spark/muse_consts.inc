; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/muse_consts.inc
; Meta Muse-Spark-Open-816B-A42B (MXFP4 & NVFP4) Constants & Weight ABI
;
; Verified against amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json:
; - 62 sparse MoE layers (layers 0 & 61 BF16; layers 1..60 MXFP4 MoE)
; - hidden_size = 8192, moe_hidden_size = 4096, moe_intermediate_size = 4096
; - 128 Q heads, 16 KV heads, head_dim = 64 (DPX TP8: 16 Q / 2 KV per GPU)
; - 3:1 Hybrid SWA (window=2048, RoPE theta=500000) + Full Attn (NoPE)
; - 256 routed experts, Top-8, 0 shared experts (DPX EP8: 32 experts per GPU)
; - vocab_size = 202048, final_logit_softcapping = 20.0
; - Selectable SPX TP4/EP4 mode via `%define MS_SPX_TP4` (-DMS_SPX_TP4)
; ============================================================================

; --- Parallelism defaults (DPX 8-way TP8/EP8; override with -DMS_SPX_TP4) ---
%ifdef MS_SPX_TP4
%define MS_TP_SIZE              4
%define MS_EP_SIZE              4
%define MS_VOCAB_PER_GPU        50512           ; 202048 / 4 (TP4 exact!)
%define MS_Q_PER_GPU            32              ; 128 / 4
%define MS_KV_PER_GPU           4               ; 16 / 4
%define MS_Q_DIM_PER_GPU        2048            ; 32 * 64
%define MS_KV_DIM_PER_GPU       256             ; 4 * 64
%define MS_QKV_DIM_PER_GPU      2560            ; (32 + 4 + 4) * 64
%define MS_QKVG_DIM_PER_GPU     4608            ; (32 + 4 + 4 + 32) * 64
%define MS_PRE_EXP_PER_GPU      1024            ; 4096 / 4
%define MS_ROUTER_PREEXP_PER_GPU 1280           ; 256 + 1024
%define MS_POST_EXP_PER_GPU     2048            ; 8192 / 4
%define MS_EXPERTS_PER_GPU      64              ; 256 / 4 (EP4)
%else
%define MS_TP_SIZE              8
%define MS_EP_SIZE              8
%define MS_VOCAB_PER_GPU        25256           ; 202048 / 8 (TP8 exact!)
%define MS_Q_PER_GPU            16              ; 128 / 8
%define MS_KV_PER_GPU           2               ; 16 / 8
%define MS_Q_DIM_PER_GPU        1024            ; 16 * 64
%define MS_KV_DIM_PER_GPU       128             ; 2 * 64
%define MS_QKV_DIM_PER_GPU      1280            ; (16 + 2 + 2) * 64
%define MS_QKVG_DIM_PER_GPU     2304            ; (16 + 2 + 2 + 16) * 64
%define MS_PRE_EXP_PER_GPU      512             ; 4096 / 8
%define MS_ROUTER_PREEXP_PER_GPU 768            ; 256 + 512
%define MS_POST_EXP_PER_GPU     1024            ; 8192 / 8
%define MS_EXPERTS_PER_GPU      32              ; 256 / 8 (EP8)
%endif

; --- Fixed Text Decoder Geometry ---
%define MS_N_LAYER              62
%define MS_HIDDEN               8192
%define MS_MOE_HIDDEN           4096
%define MS_MOE_INTER            4096
%define MS_VOCAB                202048

%define MS_N_HEAD               128
%define MS_N_KV_HEAD            16
%define MS_HEAD_DIM             64

%define MS_SLIDING_WINDOW       2048
%define MS_N_EXPERT             256
%define MS_N_EXPERT_USED        8

; Full-attention (NoPE) layer bitmask: layers 1, 5, 9, ..., 61 (il % 4 == 1)
%define MS_FULL_ATTN_MASK       0x2222222222222222

; --- Special Token IDs ---
%define MS_BOS_ID               200000
%define MS_EOS_ID               200001
%define MS_PAD_ID               200018

; --- Quantization Format IDs (MXFP4 & NVFP4 only) ---
%define MS_QUANT_BF16           0               ; Layers 0, 61, attn, pre/post proj, lm_head
%define MS_QUANT_MXFP4          1               ; OCP MXFP4: e2m1 + e8m0 scale per 32 elems
%define MS_QUANT_NVFP4          2               ; NVFP4: e2m1 + e4m3 scale per 16 elems + fp32 global

; --- RMSNorm Flag Constants (k_rmsnorm_muse kernarg +0x20) ---
%define MS_NORM_STANDARD        0
%define MS_NORM_ZERO_CENTER     1
%define MS_NORM_WEIGHTLESS      2
%define MS_NORM_INPUT_SCALED    4
%define MS_NORM_ZC_INSCALED     5               ; ZERO_CENTER | INPUT_SCALED

; --- Exact IEEE-754 F32 Constants ---
%define MS_RMS_EPS_F32          0x3727C5AC      ; 1e-5f
%define MS_POST_NORM_EPS_F32    0x322BCC77      ; 1e-8f
%define MS_QK_SCALE_F32         0x40AF230E      ; 5.4730065f
%define MS_RES_GATE_TEMP_F32    0x3E99999A      ; 0.3f
%define MS_OUT_MULT_F32         0x3E3504F3      ; 0.176776695f (1/sqrt(32))
%define MS_SOFTCAP_F32          0x41A00000      ; 20.0f
%define MS_INV_SOFTCAP_F32      0x3D4CCCCD      ; 0.05f (1/20.0)
%define MS_ROPE_LOG2_THETA_F32  0x41978D50      ; log2(500000.0) = 18.9315686f

; --- Per-layer weight record (per GPU in DPX TP8/EP8 default, 256 bytes/layer) ---
; Matches real /mnt/model/Muse-Spark-Open-816B-A42B-Quark-MXFP4 schema:
; model.language_model.layers.<0..61>.*
struc MuseLayer
    ; Norms & Residual Gates (replicated BF16)
    .input_layernorm:           resq 1          ; +0x00 input_layernorm.weight [8192]
    .pre_ffn_norm:              resq 1          ; +0x08 pre_feedforward_layernorm.weight [8192]
    .post_ffn_norm:             resq 1          ; +0x10 post_feedforward_layernorm.weight [8192]
    .pre_expert_norm:           resq 1          ; +0x18 mlp.pre_expert_norm.weight [4096]
    .res_gate_attn:             resq 1          ; +0x20 post_attention_residual_gate.gate [8192]
    .res_gate_ffn:              resq 1          ; +0x28 post_feedforward_residual_gate.gate [8192]

    ; Attention (5 separate BF16 projections, TP8 sharded)
    .q_proj:                    resq 1          ; +0x30 self_attn.q_proj.weight ([1024, 8192]/GPU TP8)
    .k_proj:                    resq 1          ; +0x38 self_attn.k_proj.weight ([128, 8192]/GPU TP8)
    .v_proj:                    resq 1          ; +0x40 self_attn.v_proj.weight ([128, 8192]/GPU TP8)
    .attn_gate_proj:            resq 1          ; +0x48 self_attn.gate_proj.weight ([1024, 8192]/GPU TP8)
    .o_proj:                    resq 1          ; +0x50 self_attn.o_proj.weight ([8192, 1024]/GPU TP8)

    ; MoE Router (replicated) & Pre/Post Expert Projections (TP8 column-split)
    .router_w:                  resq 1          ; +0x58 mlp.gate.weight (F32 [256, 8192])
    .router_bias:               resq 1          ; +0x60 mlp.gate.e_score_correction_bias (F32 [256])
    .pre_expert_proj:           resq 1          ; +0x68 mlp.pre_expert_proj.weight (BF16 [512, 8192]/GPU TP8)
    .post_expert_proj:          resq 1          ; +0x70 mlp.post_expert_proj.weight (BF16 [1024, 4096]/GPU TP8)

    ; Local Routed Experts (EP8: 32 experts/GPU; EP4: 64 experts/GPU)
    ; Separate gate_proj, up_proj, down_proj per expert into contiguous [32, ...] buffers:
    ; L0/L61 BF16: [32, 4096, 4096] BF16
    ; L1..60 MXFP4: weight U8 [32, 4096, 2048] + weight_scale U8 [32, 4096, 128]
    ; Optional NVFP4: weight_scale_2 F32 per-expert global scale (0 for MXFP4)
    .exp_gate_w:                resq 1          ; +0x78 experts.*.gate_proj.weight
    .exp_gate_s:                resq 1          ; +0x80 experts.*.gate_proj.weight_scale
    .exp_gate_gs:               resq 1          ; +0x88 experts.*.gate_proj.weight_scale_2
    .exp_up_w:                  resq 1          ; +0x90 experts.*.up_proj.weight
    .exp_up_s:                  resq 1          ; +0x98 experts.*.up_proj.weight_scale
    .exp_up_gs:                 resq 1          ; +0xA0 experts.*.up_proj.weight_scale_2
    .exp_dn_w:                  resq 1          ; +0xA8 experts.*.down_proj.weight
    .exp_dn_s:                  resq 1          ; +0xB0 experts.*.down_proj.weight_scale
    .exp_dn_gs:                 resq 1          ; +0xB8 experts.*.down_proj.weight_scale_2

    ; Layer metadata & KV cache
    .quant_type:                resd 1          ; +0xC0 (MS_QUANT_BF16 / MXFP4 / NVFP4)
    .is_full_attn:              resd 1          ; +0xC4 (0 = SWA+RoPE, 1 = Full+NoPE)
    .kv_cache_k:                resq 1          ; +0xC8 (per-layer K cache VA)
    .kv_cache_v:                resq 1          ; +0xD0 (per-layer V cache VA)
    .post_expert_norm:          resq 1          ; +0xD8 mlp.experts.post_expert_norm.weight [4096]
    .qkvg_proj:                 resq 1          ; +0xE0 fused Q[1024]||K[128]||V[128]||AttnGate[1024] BF16 ([2304, 8192]/GPU TP8)
    .router_preexp_proj:        resq 1          ; +0xE8 fused Router[256]||PreExp[512] BF16 ([768, 8192]/GPU TP8)
    ._pad:                      resq 2          ; +0xF0..+0xFF (256B aligned)
endstruc
