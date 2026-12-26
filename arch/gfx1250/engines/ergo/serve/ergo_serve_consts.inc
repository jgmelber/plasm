; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_serve_consts.inc
; Ergo (Amazon-FMR/Ergo, 1.1T-A55B MXFP4) model constants for the forked
; Muse Spark TP4 serving engine (ergo_batch.asm / ergo_serve.asm / main).
;
; Forked from muse_spark/muse_consts.inc. The MS_* names are kept so the
; forked serve layer (ergo_serve.asm) and the generic CB plumbing assemble
; unchanged, but every value is Ergo's. Ergo-specific weights live in the
; ErgoLayer struct of ../ergo_consts.inc (filled by safetensors_ergo.asm).
;
; Ergo (config.json / ergo_tensors.txt):
; - 64 layers: L0 dense relu^2 FFN (inter 32768, TP4 8192/GPU),
;   L1..63 MoE: 256 experts top-8 (relu^2 up [4096, 8192], down [8192, 4096],
;   MXFP4) + BF16 shared expert (inter 8192, TP4 2048/GPU)
; - hidden 8192, 64 Q heads / 8 KV heads, head_dim 128 (TP4: 16 Q / 2 KV)
; - 3:1 hybrid: sliding window 512 + RoPE (theta 1e6, GPT-J interleaved) and
;   global NoPE at (il+1) % 4 == 0 (layers 3, 7, ..., 63)
; - vocab 262144 (TP4: 65536/GPU), no logit softcap, rms eps 1e-12,
;   norm weights used as-is (NOT zero-centered)
; - BOS 2, EOS 1 (and 248 = end-of-turn in the chat template), PAD 0
; This engine is TP4/EP4 only (assemble with -DMS_SPX_TP4).
; ============================================================================
%ifndef ERGO_SERVE_CONSTS_INC
%define ERGO_SERVE_CONSTS_INC

%include "ergo_consts.inc"

%ifndef MS_SPX_TP4
    %error "the Ergo serving engine is TP4/EP4 only: assemble with -DMS_SPX_TP4"
%endif

; --- Parallelism (TP4 attention / EP4 experts) ---
%define MS_TP_SIZE              4
%define MS_EP_SIZE              4
%define MS_VOCAB_PER_GPU        65536           ; 262144 / 4
%define MS_Q_PER_GPU            16              ; 64 / 4
%define MS_KV_PER_GPU           2               ; 8 / 4
%define MS_Q_DIM_PER_GPU        2048            ; 16 * 128
%define MS_KV_DIM_PER_GPU       256             ; 2 * 128
%define MS_QKV_DIM_PER_GPU      2560            ; (16 + 2 + 2) * 128 (no attention gate)
%define MS_EXPERTS_PER_GPU      64              ; 256 / 4 (EP4)

; --- Decoder geometry ---
%define MS_N_LAYER              64
%define MS_HIDDEN               8192
%define MS_MOE_INTER            4096            ; routed expert intermediate (relu^2, no gate)
%define MS_SHARED_INTER_PER_GPU 2048            ; shared expert 8192 / 4
%define MS_L0_INTER_PER_GPU     8192            ; dense layer-0 FFN 32768 / 4
%define MS_VOCAB                262144
%define MS_N_HEAD               64
%define MS_N_KV_HEAD            8
%define MS_HEAD_DIM             128
%define MS_SLIDING_WINDOW       512
%define MS_N_EXPERT             256
%define MS_N_EXPERT_USED        8

; Global (full-attention, NoPE) layers: (il + 1) % 4 == 0
%define MS_FULL_ATTN_MASK       0x8888888888888888

; --- Special token IDs ---
%define MS_BOS_ID               2
%define MS_EOS_ID               1
%define MS_EOS2_ID              248             ; end-of-turn (generation_config eos list)
%define MS_PAD_ID               0

; --- Quantization format IDs (kept for the generic CB plumbing) ---
%define MS_QUANT_BF16           0
%define MS_QUANT_MXFP4          1

; --- RMSNorm flags of k_rmsnorm_bf16_fused (Muse kernel; BF16 weights) ---
; Ergo norms are F32-weight, standard (not zero-centred): use MS_NORM_STANDARD
; and the F32-weight Ergo kernels (k_ergo_rmsnorm / k_cb_ergo_*_rows).
%define MS_NORM_STANDARD        0
%define MS_NORM_ZERO_CENTER     1
%define MS_NORM_WEIGHTLESS      2

; --- Exact IEEE-754 F32 constants ---
%define MS_RMS_EPS_F32          0x2B8CBCCC      ; 1e-12f (all Ergo norms)
%define MS_ATTN_SCALE_F32       0x3DB504F3      ; 1/sqrt(128)
%define MS_QK_SCALE_F32         0x3DB504F3      ; q scale handed to the qkv/rope kernel (1/sqrt(128))
%define MS_ROUTED_SCALE_F32     0x403504F3      ; sqrt(8) = 2.8284271247461903
%define MS_ROPE_LOG2_THETA_F32  0x419F73DA      ; log2(1e6) = 19.9315686f
%define MS_F32_ONE              0x3F800000

%endif ; ERGO_SERVE_CONSTS_INC
