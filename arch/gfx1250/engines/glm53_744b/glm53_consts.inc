; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_744b/glm53_consts.inc
; GLM-5.3 744B (GlmMoeDsaForCausalLM, amd/GLM-5.3-Quark-MXFP4-AttnFP8)
; 8x gfx1250 DPX TP8/EP8 Constants & Weight ABI
;
; Verified against amd/GLM-5.3-Quark-MXFP4-AttnFP8 config.json & safetensors:
;   - 78 transformer layers (L0..2 Dense SwiGLU MXFP4, L3..77 MoE MXFP4)
;     + 1 MTP layer (L78, skipped during base greedy decode)
;   - hidden_size = 6144, rms_norm_eps = 1e-5
;   - MLA + DSA Attention (Block-128x128 OCP FP8 E4M3FN):
;       64 heads (TP8: 8 heads/GPU), q_lora_rank = 2048, kv_lora_rank = 512,
;       qk_nope_head_dim = 192, qk_rope_head_dim = 64, v_head_dim = 256,
;       rope_theta = 8000000, rope_interleave = true, index_topk = 2048
;   - Dense MLP (L0..2): intermediate_size = 12288 (TP8: 1536/GPU), OCP MXFP4
;   - MoE MLP (L3..77): 256 routed experts (EP8: 32/GPU), Top-8, inter = 2048,
;       1 shared expert (TP8: 256/GPU), sigmoid router + e_score_correction_bias,
;       norm_topk_prob = true, routed_scaling_factor = 2.5
;   - vocab_size = 154880 (TP8: 19360/GPU), BF16 embed_tokens & lm_head
; ============================================================================

%define GLM_TP_SIZE                 8
%define GLM_EP_SIZE                 8

%define GLM_N_LAYER                 78
%define GLM_FIRST_MOE_LAYER         3
%define GLM_HIDDEN                  6144
%define GLM_DENSE_INTER             12288
%define GLM_DENSE_INTER_PER_GPU     1536        ; 12288 / 8
%define GLM_MOE_INTER               2048
%define GLM_SHARED_INTER            2048
%define GLM_SHARED_INTER_PER_GPU    256         ; 2048 / 8

%define GLM_N_HEAD                  64
%define GLM_HEADS_PER_GPU           8           ; 64 / 8
%define GLM_Q_LORA_RANK             2048
%define GLM_KV_LORA_RANK            512
%define GLM_QK_NOPE_DIM             192
%define GLM_QK_ROPE_DIM             64
%define GLM_QK_HEAD_DIM             256         ; 192 + 64
%define GLM_V_HEAD_DIM              256
%define GLM_KV_A_DIM                576         ; 512 + 64
%define GLM_Q_B_PER_GPU             2048        ; 8 * 256
%define GLM_KV_B_PER_GPU            3584        ; 8 * (192 + 256)

%define GLM_N_EXPERT                256
%define GLM_N_EXPERT_USED           8
%define GLM_EXPERTS_PER_GPU         32          ; 256 / 8

%define GLM_VOCAB                   154880
%define GLM_VOCAB_PER_GPU           19360       ; 154880 / 8 (exact)
%define GLM_MAX_SEQ                 2048        ; <= index_topk (2048)

; Special token IDs (config.json)
%define GLM_PAD_ID                  154820
%define GLM_EOS_ID_0                154820
%define GLM_EOS_ID_1                154827
%define GLM_EOS_ID_2                154829

; Exact IEEE-754 F32 Constants
%define GLM_RMS_EPS_F32             0x3727C5AC  ; 1e-5f
%define GLM_ATTN_SCALE_F32          0x3D800000  ; 1 / sqrt(256) = 0.0625f
%define GLM_ROUTED_SCALE_F32        0x40200000  ; 2.5f
%define GLM_ROPE_NEG_LOG2_DIV32     0xBF3773DA  ; -log2(8000000.0) / 32.0
%define GLM_ROUTER_SUM_EPS_F32      0x1E3CE508  ; 1e-20f

; Per-layer weight record (per GPU in 8x DPX TP8/EP8, 256 bytes/layer)
struc GlmLayer
    ; Norms (replicated BF16)
    .input_norm:                resq 1          ; +0x00 BF16 [6144]
    .post_attn_norm:            resq 1          ; +0x08 BF16 [6144]
    .q_a_norm:                  resq 1          ; +0x10 BF16 [2048]
    .kv_a_norm:                 resq 1          ; +0x18 BF16 [512]

    ; MLA Attention (Block-128x128 OCP FP8 E4M3FN + F32 scales)
    .q_a_w:                     resq 1          ; +0x20 FP8 [2048, 6144] (replicated)
    .q_a_s:                     resq 1          ; +0x28 F32 [16, 48]
    .q_b_w:                     resq 1          ; +0x30 FP8 [2048, 2048] (TP8 row-sharded)
    .q_b_s:                     resq 1          ; +0x38 F32 [16, 16]
    .kv_a_w:                    resq 1          ; +0x40 FP8 [576, 6144] (replicated)
    .kv_a_s:                    resq 1          ; +0x48 F32 [5, 48]
    .kv_b_w:                    resq 1          ; +0x50 FP8 [3584, 512] (TP8 row-sharded)
    .kv_b_s:                    resq 1          ; +0x58 F32 [28, 4]
    .o_w:                       resq 1          ; +0x60 FP8 [6144, 2048] (TP8 col-sharded)
    .o_s:                       resq 1          ; +0x68 F32 [48, 16]

    ; Dense MLP (L0..2, TP8 MXFP4) OR Shared Expert (L3..77, TP8 MXFP4)
    .mlp_gate_w:                resq 1          ; +0x70 U8 [1536, 3072] or [256, 3072]
    .mlp_gate_s:                resq 1          ; +0x78 U8 [1536, 192]  or [256, 192]
    .mlp_up_w:                  resq 1          ; +0x80 U8 [1536, 3072] or [256, 3072]
    .mlp_up_s:                  resq 1          ; +0x88 U8 [1536, 192]  or [256, 192]
    .mlp_dn_w:                  resq 1          ; +0x90 U8 [6144, 768]  or [6144, 128]
    .mlp_dn_s:                  resq 1          ; +0x98 U8 [6144, 48]   or [6144, 8]

    ; MoE Router (L3..77, replicated)
    .gate_w:                    resq 1          ; +0xA0 BF16 [256, 6144]
    .gate_bias:                 resq 1          ; +0xA8 F32 [256]

    ; MoE Routed Experts (L3..77, EP8: 32 experts/GPU, contiguous OCP MXFP4)
    .exp_gate_w:                resq 1          ; +0xB0 U8 [32, 2048, 3072]
    .exp_gate_s:                resq 1          ; +0xB8 U8 [32, 2048, 192]
    .exp_up_w:                  resq 1          ; +0xC0 U8 [32, 2048, 3072]
    .exp_up_s:                  resq 1          ; +0xC8 U8 [32, 2048, 192]
    .exp_dn_w:                  resq 1          ; +0xD0 U8 [32, 6144, 1024]
    .exp_dn_s:                  resq 1          ; +0xD8 U8 [32, 6144, 64]

    ; Per-layer KV Cache (F32 [GLM_MAX_SEQ, 8, 256] per GPU)
    .kv_cache_k:                resq 1          ; +0xE0
    .kv_cache_v:                resq 1          ; +0xE8

    ; Metadata & padding to 256 bytes
    .is_dense:                  resd 1          ; +0xF0 (1 for L0..2, 0 for L3..77)
    ._pad0:                     resd 1          ; +0xF4
    ._pad1:                     resq 1          ; +0xF8
endstruc
; GlmLayer_size == 256

; Per-GPU activation & scratch workspace (B=1 decode)
struc GlmGpuState
    .embed_w:                   resq 1          ; +0x00 BF16 [154880, 6144] (replicated)
    .final_norm:                resq 1          ; +0x08 BF16 [6144] (replicated)
    .lm_head:                   resq 1          ; +0x10 BF16 [19360, 6144] (TP8 row-sharded)

    ; Activation buffers (F32 in HBM4)
    .res_f32:                   resq 1          ; +0x18 F32 [6144]
    .norm_f32:                  resq 1          ; +0x20 F32 [6144]
    .q_a_f32:                   resq 1          ; +0x28 F32 [2048]
    .q_a_norm_f32:              resq 1          ; +0x30 F32 [2048]
    .q_b_f32:                   resq 1          ; +0x38 F32 [2048] (8 * 256)
    .kv_a_f32:                  resq 1          ; +0x40 F32 [576]  (512 + 64)
    .c_kv_f32:                  resq 1          ; +0x48 F32 [512]
    .kv_b_f32:                  resq 1          ; +0x50 F32 [3584] (8 * 448)
    .attn_out_f32:              resq 1          ; +0x58 F32 [2048] (8 * 256)
    .mlp_gate_f32:              resq 1          ; +0x60 F32 [1536] (dense/shared gate)
    .mlp_up_f32:                resq 1          ; +0x68 F32 [1536] (dense/shared up)
    .router_logits_f32:         resq 1          ; +0x70 F32 [256]
    .local_ids_i32:             resq 1          ; +0x78 I32 [8]
    .local_w_f32:               resq 1          ; +0x80 F32 [8]
    .exp_h_f32:                 resq 1          ; +0x88 F32 [8, 2048] (routed SwiGLU hidden)
    .logits_f32:                resq 1          ; +0x90 F32 [19360] (TP8 LM head logits)

    ; Multi-GPU AllReduce & argmax buffers
    .ar_partial:                resq 1          ; +0x98 F32 [6144] (local HBM partial)
    .lamport_inbox:             resq 1          ; +0xA0 F32 [3, 8, 6144] (XGMI P2P VRAM 3-slot inbox)
    .argmax_val:                resq 1          ; +0xA8 F32 [1] (shared GTT)
    .argmax_idx:                resq 1          ; +0xB0 U32 [1] (shared GTT)
    ._pad:                      resq 1          ; +0xB8 (total 192 bytes)
endstruc

%define GLM_LAMPORT_SLOT_BYTES      (GLM_TP_SIZE * GLM_HIDDEN * 4)  ; 8 * 6144 * 4 = 196608 B
%define GLM_LAMPORT_RING_BYTES      (3 * GLM_LAMPORT_SLOT_BYTES)    ; 589824 B (576 KiB)
%define GLM_LAMPORT_SENT_F32        0x80000000                      ; -0.0f sentinel
