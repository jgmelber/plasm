; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/minimax_m31/minimax_consts.inc
; MiniMax M3.1 Flash (amd/MiniMax-M3.1-Flash-Quark-MXFP4) Constants & ABI
;
; Verified against amd/MiniMax-M3.1-Flash-Quark-MXFP4/config.json + shard hdrs:
; - 60 layers: layers 0..2 Dense MLP (inter=12288, MXFP8),
;              layers 3..59 MoE (128 routed experts Top-4, inter=3072, OCP MXFP4
;                                + 1 shared expert, inter=3072, MXFP8)
; - hidden_size = 6144, vocab_size = 200064 (untied BF16 embed & lm_head)
; - GQA: 64 Q heads, 4 KV heads, head_dim = 128, partial RoPE rotary_dim = 64
;   (rope_theta = 10,000,000), per-head GemmaRMSNorm QK-Norm
; - use_gemma_norm = true (zero-centered: eff_w = 1.0 + w), rms_norm_eps = 1e-6
; - hidden_act = swigluoai (alpha = 1.702, limit = 7.0)
; - Router: F32 gate [128, 6144], sigmoid + e_score_correction_bias [128],
;           Top-4, renormalize * routed_scaling_factor (2.0)
; - SPX TP4/EP4: 16 Q heads, one unique KV head, 32 routed experts per rank.
; - DPX 8-GPU TP8/EP8:
;   * 8 Q heads/GPU (1024), 1 KV head/GPU (128, replicated on rank>>1 pairs)
;   * Dense inter/GPU = 1536, Shared inter/GPU = 384, LM head/GPU = 25008
;   * Routed experts/GPU = 16 (EP8)
; ============================================================================

%include "minimax_parallel.inc"

%define MM_N_LAYER              60
%define MM_N_DENSE_LAYERS       3
%define MM_HIDDEN               6144
%define MM_DENSE_INTER          12288
%define MM_DENSE_INTER_GPU      (MM_DENSE_INTER / MM_TP_SIZE)
%define MM_MOE_INTER            3072
%define MM_SHARED_INTER         3072
%define MM_SHARED_INTER_GPU     (MM_SHARED_INTER / MM_TP_SIZE)
%define MM_VOCAB                200064
%define MM_VOCAB_PER_GPU        (MM_VOCAB / MM_TP_SIZE)

%define MM_N_HEAD               64
%define MM_N_KV_HEAD            4
%define MM_HEAD_DIM             128
%define MM_ROTARY_DIM           64
%define MM_Q_PER_GPU            (MM_N_HEAD / MM_TP_SIZE)
%define MM_KV_PER_GPU           (1)
%define MM_Q_DIM_PER_GPU        (MM_Q_PER_GPU * MM_HEAD_DIM)
%define MM_KV_DIM_PER_GPU       128             ; 1 * 128

%define MM_N_EXPERT_USED        4

; serve_c1.c accepts only this length; keep both in step (test_serve_c1_consts.py).
%define MM_MAX_SEQ              2048            ; <= sparse_topk_blocks(16) * block_size(128)
%define MM_N_SHARDS             48

; --- Special Token IDs (generation_config.json) ---
%define MM_BOS_ID               200019
%define MM_EOS_ID               200020

; --- Exact IEEE-754 F32 Constants ---
%define MM_RMS_EPS_F32          0x358637BD      ; 1e-6f
%define MM_ATTN_SCALE_F32       0x3DB504F3      ; 1/sqrt(128) = 0.0883883476f
%define MM_SWIGLU_ALPHA_F32     0x3FD9DB23      ; 1.702f
%define MM_SWIGLU_LIMIT_F32     0x40E00000      ; 7.0f
%define MM_ROUTED_SCALE_F32     0x40000000      ; 2.0f
%define MM_ROPE_NEG_STEP_F32    0xBF3A0729      ; -log2(10000000.0) / 32.0 = -0.72667397f

; --- Per-layer weight record (example shapes below for TP8/EP8) ---
struc MiniMaxLayer
    ; Norms (replicated BF16, zero-centered GemmaRMSNorm)
    .input_layernorm:           resq 1          ; +0x00 BF16 [6144]
    .post_attn_layernorm:       resq 1          ; +0x08 BF16 [6144]
    .q_norm:                    resq 1          ; +0x10 BF16 [128]
    .k_norm:                    resq 1          ; +0x18 BF16 [128]

    ; Attention projections (MXFP8: F8_E4M3 weight + U8 E8M0 scale)
    .q_proj_w:                  resq 1          ; +0x20 F8 [1024, 6144]
    .q_proj_s:                  resq 1          ; +0x28 U8 [1024, 192]
    .k_proj_w:                  resq 1          ; +0x30 F8 [128, 6144] (kv_h = rank>>1)
    .k_proj_s:                  resq 1          ; +0x38 U8 [128, 192]
    .v_proj_w:                  resq 1          ; +0x40 F8 [128, 6144] (kv_h = rank>>1)
    .v_proj_s:                  resq 1          ; +0x48 U8 [128, 192]
    .o_proj_w:                  resq 1          ; +0x50 F8 [6144, 1024] (row-split cols)
    .o_proj_s:                  resq 1          ; +0x58 U8 [6144, 32]

    ; Dense MLP (layers 0..2) OR Shared Expert (layers 3..59), MXFP8 TP8-sharded
    ; Dense: gate/up [1536, 6144], down [6144, 1536]
    ; Shared: gate/up [384, 6144], down [6144, 384]
    .mlp_gate_w:                resq 1          ; +0x60
    .mlp_gate_s:                resq 1          ; +0x68
    .mlp_up_w:                  resq 1          ; +0x70
    .mlp_up_s:                  resq 1          ; +0x78
    .mlp_down_w:                resq 1          ; +0x80
    .mlp_down_s:                resq 1          ; +0x88

    ; MoE Router (layers 3..59, replicated F32)
    .router_w:                  resq 1          ; +0x90 F32 [128, 6144]
    .router_bias:               resq 1          ; +0x98 F32 [128]

    ; Local Routed Experts (layers 3..59, EP8: 16 experts/GPU, OCP MXFP4)
    ; Contiguous [16, ...] buffers:
    ; w1 (gate): U8 [16, 3072, 3072], scale U8 [16, 3072, 192]
    ; w3 (up):   U8 [16, 3072, 3072], scale U8 [16, 3072, 192]
    ; w2 (down): U8 [16, 6144, 1536], scale U8 [16, 6144, 96]
    .exp_w1_w:                  resq 1          ; +0xA0
    .exp_w1_s:                  resq 1          ; +0xA8
    .exp_w3_w:                  resq 1          ; +0xB0
    .exp_w3_s:                  resq 1          ; +0xB8
    .exp_w2_w:                  resq 1          ; +0xC0
    .exp_w2_s:                  resq 1          ; +0xC8

    ; KV cache (activation dtype [MM_MAX_SEQ, 1, 128] per GPU) & layer metadata
    .kv_cache_k:                resq 1          ; +0xD0
    .kv_cache_v:                resq 1          ; +0xD8
    .is_moe:                    resd 1          ; +0xE0 (0 = layers 0..2, 1 = layers 3..59)
    ._pad:                      resd 7          ; +0xE4..+0xFF
%ifdef MM_SPX_TP4
    ; One index query head per rank and one replicated key head.
    .iq_w: resq 1
    .iq_s: resq 1
    .ik_w: resq 1
    .ik_s: resq 1
    .iq_norm: resq 1
    .ik_norm: resq 1
    .index_cache: resq 1
%endif
endstruc
