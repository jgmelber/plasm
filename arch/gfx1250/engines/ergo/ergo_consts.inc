; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/ergo_consts.inc
; Amazon Ergo (1.1T-A55B Native MXFP4) 4x gfx1250 SPX TP4/EP4 Constants & ABI
;
; Verified against Amazon-FMR/Ergo config.json & safetensors headers:
;   - 64 layers: L0 BF16 Dense (inter=32768), L1..63 MXFP4 MoE (256E top-8,
;     inter=4096) + BF16 Shared Expert (inter=8192)
;   - hidden_size = 8192, residual stream in FP32
;   - 64 Q heads / 8 KV heads, head_dim = 128 (TP4: 16 Q / 2 KV per GPU)
;   - 3:1 Hybrid SWA (window=512, interleaved RoPE theta=1e6) + Global NoPE
;     at layers 3, 7, 11, ..., 63 ((il + 1) % 4 == 0, mask 0x8888888888888888)
;   - Non-gated relu2 activation in all FFNs (L0 dense, MoE routed, shared)
;   - EP4 for routed experts (64 experts/GPU) because per-expert RMSNorm
;     (expert_output_norm.scale) precedes top-8 route reduction
;   - vocab_size = 262144 (TP4: 65536/GPU exact power of 2), NO softcap
; ============================================================================

%define ERGO_TP_SIZE                4
%define ERGO_EP_SIZE                4

%define ERGO_N_LAYER                64
%define ERGO_HIDDEN                 8192
%define ERGO_L0_INTER               32768
%define ERGO_L0_INTER_PER_GPU       8192        ; 32768 / 4
%define ERGO_MOE_INTER              4096
%define ERGO_SHARED_INTER           8192
%define ERGO_SHARED_INTER_PER_GPU   2048        ; 8192 / 4

%define ERGO_N_HEAD                 64
%define ERGO_N_KV_HEAD              8
%define ERGO_HEAD_DIM               128
%define ERGO_Q_PER_GPU              16          ; 64 / 4
%define ERGO_KV_PER_GPU             2           ; 8 / 4
%define ERGO_Q_DIM_PER_GPU          2048        ; 16 * 128
%define ERGO_KV_DIM_PER_GPU         256         ; 2 * 128
%define ERGO_QKV_DIM_PER_GPU        2560        ; (16 + 2 + 2) * 128

%define ERGO_SLIDING_WINDOW         512
%define ERGO_N_EXPERT               256
%define ERGO_N_EXPERT_USED          8
%define ERGO_EXPERTS_PER_GPU        64          ; 256 / 4 (EP4)

%define ERGO_VOCAB                  262144
%define ERGO_VOCAB_PER_GPU          65536       ; 262144 / 4

; Global (Full-Attn NoPE) layer bitmask: layers 3, 7, 11, ..., 63 ((il+1)%4 == 0)
%define ERGO_FULL_ATTN_MASK         0x8888888888888888

; Special token IDs (config.json)
%define ERGO_PAD_ID                 0
%define ERGO_EOS_ID                 1
%define ERGO_BOS_ID                 2

; Exact IEEE-754 F32 Constants
%define ERGO_RMS_EPS_F32            0x2B8CBCCC  ; 1e-12f
%define ERGO_ATTN_SCALE_F32         0x3DB504F3  ; 1 / sqrt(128) = 0.08838834765f
%define ERGO_ROUTED_SCALE_F32       0x403504F3  ; sqrt(8) = 2.8284271247461903f
%define ERGO_ROPE_NEG_LOG2_DIV64    0xBE9F73DA  ; -log2(1e6) / 64 = -0.3114307589f
%define ERGO_ROUTER_SUM_EPS_F32     0x1E3CE508  ; 1e-20f

; Per-layer weight record (per GPU in 4x SPX TP4/EP4, 256 bytes/layer)
struc ErgoLayer
    ; Layer norms & precomputed spherical residual gate coefficients (F32 [8192], replicated)
    .attn_norm:                 resq 1          ; +0x00 attention_norm.weight (F32 [8192])
    .post_attn_norm:            resq 1          ; +0x08 post_attention_norm.weight (F32 [8192])
    .attn_res_bc:               resq 1          ; +0x10 sigmoid(post_attention_residual.scale) (F32 [8192])
    .attn_res_rc:               resq 1          ; +0x18 sqrt(1 - bc^2) (F32 [8192])
    .ffn_norm:                  resq 1          ; +0x20 ffn_norm.weight (F32 [8192])
    .post_ffn_norm:             resq 1          ; +0x28 post_ffn_norm.weight (F32 [8192])
    .ffn_res_bc:                resq 1          ; +0x30 sigmoid(post_ffn_residual.scale) (F32 [8192])
    .ffn_res_rc:                resq 1          ; +0x38 sqrt(1 - bc^2) (F32 [8192])

    ; Attention (TP4 sharded BF16 + replicated F32 QK norms)
    .wqkv:                      resq 1          ; +0x40 BF16 [2560, 8192] (Q:2048, K:256, V:256)
    .wo:                        resq 1          ; +0x48 BF16 [8192, 2048]
    .q_norm:                    resq 1          ; +0x50 F32 [128]
    .k_norm:                    resq 1          ; +0x58 F32 [128]

    ; Layer 0 Dense FFN (TP4 BF16; 0 for L1..63)
    .dense_up:                  resq 1          ; +0x60 BF16 [8192, 8192]
    .dense_down:                resq 1          ; +0x68 BF16 [8192, 8192]

    ; Layers 1..63 MoE Router (replicated)
    .gate_kernel:               resq 1          ; +0x70 BF16 [256, 8192] (transposed from ckpt [8192,256])
    .router_bias:               resq 1          ; +0x78 F32 [256]

    ; Layers 1..63 Routed Experts (EP4: 64 local experts/GPU, OCP MXFP4)
    .exp_up_w:                  resq 1          ; +0x80 U8 [64, 4096, 4096]
    .exp_up_s:                  resq 1          ; +0x88 U8 [64, 4096, 256]
    .exp_dn_w:                  resq 1          ; +0x90 U8 [64, 8192, 2048]
    .exp_dn_s:                  resq 1          ; +0x98 U8 [64, 8192, 128]
    .exp_out_norm:              resq 1          ; +0xA0 F32 [64, 8192]

    ; Layers 1..63 Shared Expert (TP4 BF16 + replicated F32 output norm)
    .shared_up:                 resq 1          ; +0xA8 BF16 [2048, 8192] (transposed + TP4 row-sharded)
    .shared_dn:                 resq 1          ; +0xB0 BF16 [8192, 2048] (transposed + TP4 col-sharded)
    .shared_out_norm:           resq 1          ; +0xB8 F32 [8192]

    ; Per-layer KV cache (F32 [max_seq, 2, 128] per GPU)
    .kv_cache_k:                resq 1          ; +0xC0
    .kv_cache_v:                resq 1          ; +0xC8

    ; Metadata & padding to 256 bytes
    .is_dense:                  resd 1          ; +0xD0 1 for L0, 0 for L1..63
    .is_full_attn:              resd 1          ; +0xD4 1 for (il+1)%4 == 0, else 0
    .shared_up_full:            resq 1          ; +0xD8 BF16 [8192, 8192] whole shared up (token-parallel shared expert;
                                                ;       .shared_up = this GPU's 2048-row slice of it), or 0
    .shared_dn_full:            resq 1          ; +0xE0 BF16 [8192, 8192] whole shared down (transposed), or 0
    .sh8_up_s:                  resq 1          ; +0xE8 --sh8 1: scales of the MXFP8 shared up; .shared_up_full then points to its codes
    .sh8_dn_s:                  resq 1          ; +0xF0 ... of the MXFP8 shared down (0: .shared_*_full are BF16)
    ._pad:                      resq 1          ; +0xF8..0xFF
endstruc
; ErgoLayer_size == 256

; Per-GPU runtime workspace & weight pointers
struc ErgoGpuState
    .output_w:                  resq 1          ; +0x00 BF16 [65536, 8192] (TP4 LM head)
    .final_norm:                resq 1          ; +0x08 F32 [8192]
    .layers_ptr:                resq 1          ; +0x10 host ptr to ErgoLayer[64]

    ; Activation scratch buffers in HBM4 (B=1 decode)
    .res_f32:                   resq 1          ; +0x18 F32 [8192] (FP32 residual stream)
    .norm_f32:                  resq 1          ; +0x20 F32 [8192]
    .x_bf16:                    resq 1          ; +0x28 BF16 [8192]
    .qkv_f32:                   resq 1          ; +0x30 F32 [2560]
    .q_f32:                     resq 1          ; +0x38 F32 [2048]
    .attn_out_f32:              resq 1          ; +0x40 F32 [2048]
    .attn_out_bf16:             resq 1          ; +0x48 BF16 [2048]
    .wo_partial_f32:            resq 1          ; +0x50 F32 [8192] (XGMI-accessible for 4-GPU AR)
    .ar_out_f32:                resq 1          ; +0x58 F32 [16384] (8192 for attn/L0, 16384 for packed shared+routed)
    .ffn_mid_f32:               resq 1          ; +0x60 F32 [8192] (L0 dense 8192, shared 2048, or routed 4096)
    .ffn_mid_bf16:              resq 1          ; +0x68 BF16 [8192]
    .exp_out_f32:               resq 1          ; +0x70 F32 [8192] (single local expert down_proj output)
    .ffn_packed_partial_f32:    resq 1          ; +0x78 F32 [16384] ([0..8191]=shared_partial, [8192..16383]=routed_partial)
    .router_logits_f32:         resq 1          ; +0x80 F32 [256]
    .router_ids_i32:            resq 1          ; +0x88 I32 [8] (host-visible GTT or copied back)
    .router_w_f32:              resq 1          ; +0x90 F32 [8]
    .logits_f32:                resq 1          ; +0x98 F32 [65536]
    .argmax_val_f32:            resq 1          ; +0xA0 F32 [1]
    .argmax_idx_u32:            resq 1          ; +0xA8 U32 [1]
    .kernarg_va:                resq 1          ; +0xB0 scratch kernarg page (GTT 256 KiB)
    .embed_f32:                 resq 1          ; +0xB8 F32 [8192] staging
    .sk_partials_f32:           resq 1          ; +0xC0 F32 [32 * 8192] split-K partial scratch (1 MiB)
    .act_fp4:                   resq 1          ; +0xC8 U8 [4096] dynamic MXFP4 activation data
    .act_scale:                 resq 1          ; +0xD0 U8 [256]  dynamic MXFP4 activation E8M0 scales
    .lamp_inbox_8k:             resq 1          ; +0xD8 P2P 3-slot 4-peer Lamport inbox (768 KiB)
    .lamp_inbox_16k:            resq 1          ; +0xE0 P2P 3-slot 4-peer Lamport inbox (768 KiB)
    .moe_mid_f32:               resq 1          ; +0xE8 F32 [8, 4096] (128 KiB)
    .moe_mid_fp4:               resq 1          ; +0xF0 U8  [8, 2048] (16 KiB)
    .moe_mid_s:                 resq 1          ; +0xF8 U8  [8, 128]  (1 KiB)
    .moe_out_f32:               resq 1          ; +0x100 F32 [8, 8192] (256 KiB)
endstruc
