; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/dspark/dspark_consts.inc
; Ergo DSpark drafter (Ergo-dspark, DSparkDraftModel, model_type qwen3, pure BF16) constants,
; per-layer record, ring layout, workspace and the step ABI. Forked from
; muse_spark/dflash2/dflash2_consts.inc (DF_ -> DSP_).
;
; From /mnt/data/models/Ergo-dspark/config.json (tep4/docs/ergo_dspark_tensors.txt):
; - num_hidden_layers 5, all sliding_attention, sliding_window 32768; no is_causal key, so the
;   block attention is CAUSAL (SGLang/vLLM default for sliding_attention DFlash layers)
; - target_layer_ids [1, 16, 31, 46, 61] (residual after those Ergo layers): fc 40960 -> 8192
; - hidden 8192, intermediate 16384 (SwiGLU, silu), rms_norm_eps 1e-12
; - GQA 64 q / 8 kv heads x 128, q_norm/k_norm, NeoX RoPE theta 1e6
; - block_size 8, mask_token_id 4, sample_from_anchor = True (default: not in config)
; - vocab 262144 (= draft vocab); LM head and embedding shared with the target
;   (output.weight BF16 [262144, 8192], TP4 shard 65536; tok_embeddings F32)
; - markov_head vanilla rank 256: logits_s += W2 . W1[prev_s]
; - confidence_head: sigmoid(proj([hidden ; W1[prev]]) + bias), proj [1, 8448]
; ============================================================================
%ifndef DSPARK_CONSTS_INC
%define DSPARK_CONSTS_INC

; --- Parallelism (TP4 is the only supported Ergo layout; TP8 values kept so the forked loader
;     assembles either way) ---
%ifdef MS_SPX_TP4
%define DSP_TP_SIZE             4
%define DSP_Q_PER_GPU           16              ; 64 / 4
%define DSP_KV_PER_GPU          2               ; 8 / 4
%define DSP_Q_DIM_PER_GPU       2048
%define DSP_KV_DIM_PER_GPU      256
%define DSP_INTER_PER_GPU       4096            ; 16384 / 4
%define DSP_VOCAB_PER_GPU       65536           ; 262144 / 4 (= target LM head shard)
%else
%define DSP_TP_SIZE             8
%define DSP_Q_PER_GPU           8
%define DSP_KV_PER_GPU          1
%define DSP_Q_DIM_PER_GPU       1024
%define DSP_KV_DIM_PER_GPU      128
%define DSP_INTER_PER_GPU       2048
%define DSP_VOCAB_PER_GPU       32768
%endif
%define DSP_QKV_N_PER_GPU       (DSP_Q_DIM_PER_GPU + 2 * DSP_KV_DIM_PER_GPU) ; 2560 TP4

; --- Geometry ---
%define DSP_N_LAYER             5
%define DSP_N_SHARDS            1
%define DSP_N_TAPS              5
%define DSP_TAP_0               1
%define DSP_TAP_1               16
%define DSP_TAP_2               31
%define DSP_TAP_3               46
%define DSP_TAP_4               61
; (1<<1) | (1<<16) | (1<<31) | (1<<46) | (1<<61)
%define DSP_TAP_MASK            0x2000400080010002

%define DSP_HIDDEN              8192
%define DSP_FC_IN               40960           ; 5 * 8192
%define DSP_FC_IN_PER_GPU       (DSP_FC_IN / DSP_TP_SIZE)
%define DSP_INTER               16384
%define DSP_VOCAB               262144
%define DSP_N_HEAD              64
%define DSP_N_KV_HEAD           8
%define DSP_GQA_RATIO           8
%define DSP_HEAD_DIM            128
%define DSP_Q_DIM               8192
%define DSP_KV_DIM              1024
%define DSP_MARKOV_RANK         256
%define DSP_CONF_IN             8448            ; 8192 + 256

; Block: one 8-row slot per drafting request (the checkpoint's block_size). K live rows
; (rows 0..K-1 = [anchor, mask x (K-1)], positions ring_end .. ring_end+K-1); rows K..7 are pad:
; computed by the GEMMs (free at these M) but excluded from attention keys (n_blk = K) and
; never sampled. Row i predicts the token at position ring_end + i + 1 (sample_from_anchor).
%define DSP_BLOCK_SLOT          8
%define DSP_BLOCK_SHIFT         3
%define DSP_K_DEFAULT           6               ; AMD vLLM recipe: 6 drafts, 7 verify rows
%define DSP_K_MAX               8
%define DSP_MASK_TOKEN_ID       4

; Sliding window of the drafter attention (context keys per query block). Full 32768 is the
; checkpoint's; -DDSP_WINDOW=4096 builds a smaller v1 window (ring memory scales with it).
%ifndef DSP_WINDOW
%define DSP_WINDOW              32768
%endif
%define DSP_WINDOW_MASK         (DSP_WINDOW - 1)

; --- Exact IEEE-754 F32 constants ---
%define DSP_RMS_EPS_F32         0x2B8CBCCC      ; 1e-12f
%define DSP_ROPE_THETA_F32      0x49742400      ; 1000000.0f
%define DSP_ROPE_NEG_L2T_64_F32 0xBE9F73DA      ; -log2(1e6)/64 = -0.31143075f
%define DSP_ATTN_SCALE_F32      0x3DB504F3      ; 1/sqrt(128)
%define DSP_LOG2E_F32           0x3FB8AA3B

; --- Per-request drafter KV rings (per GPU, BF16, 2 kv heads) ---
; ring[slot][pos & DSP_WINDOW_MASK][kv_h][128] BF16, K normed + RoPE'd at its absolute position.
%define DSP_RING_ROW_BYTES      (DSP_KV_PER_GPU * DSP_HEAD_DIM * 2)          ; 512 B TP4
%define DSP_RING_STRIDE         (DSP_WINDOW * DSP_RING_ROW_BYTES)            ; 16 MiB @ 32768
; Layout: base + ((layer * 2 + kv) * DSP_MAX_REQS + slot) * DSP_RING_STRIDE
; 5 layers * 2 * 64 slots * 16 MiB = 10 GiB per GPU at window 32768 (1.25 GiB at 4096).
%ifndef DSP_MAX_REQS
%define DSP_MAX_REQS            64              ; = CB_MAX_REQS (TP4)
%endif
%define DSP_RING_HALF_BYTES     (DSP_MAX_REQS * DSP_RING_STRIDE)
%define DSP_RING_LAYER_BYTES    (2 * DSP_RING_HALF_BYTES)
%define DSP_RING_TOTAL_BYTES    (DSP_N_LAYER * DSP_RING_LAYER_BYTES)

%define DSP_MAX_DRAFT_ROWS      (DSP_MAX_REQS * DSP_BLOCK_SLOT)              ; 512
%define DSP_MAX_CTX             4096            ; = CB_MAX_M: ctx rows committed per step

; --- Per-layer weight record (per GPU, 256 B; same offsets as DFlashLayer) ---
struc DSparkLayer
    .input_layernorm:           resq 1          ; +0x00 bf16[8192] (replicated)
    .post_attn_layernorm:       resq 1          ; +0x08 bf16[8192]
    .q_norm:                    resq 1          ; +0x10 bf16[128]
    .k_norm:                    resq 1          ; +0x18 bf16[128]
    .q_proj:                    resq 1          ; +0x20 [2048, 8192]/GPU
    .k_proj:                    resq 1          ; +0x28 [256, 8192]/GPU
    .v_proj:                    resq 1          ; +0x30 [256, 8192]/GPU
    .o_proj:                    resq 1          ; +0x38 [8192, 2048]/GPU (input-column slice)
    .gate_proj:                 resq 1          ; +0x40 [4096, 8192]/GPU
    .up_proj:                   resq 1          ; +0x48 [4096, 8192]/GPU
    .down_proj:                 resq 1          ; +0x50 [8192, 4096]/GPU (input-column slice)
    .attn_conv_base:            resq 1          ; +0x58 unused (DFlash2 field kept for the loader fork)
    .attn_conv_proj:            resq 1          ; +0x60 unused
    .mlp_conv_base:             resq 1          ; +0x68 unused
    .mlp_conv_proj:             resq 1          ; +0x70 unused
    .k_ring:                    resq 1          ; +0x78 K rings of this layer (set by dsp_init)
    .v_ring:                    resq 1          ; +0x80 V rings
    .kv_proj:                   resq 1          ; +0x88 [512, 8192] (= k_proj; K;V contiguous)
    .qkv_proj:                  resq 1          ; +0x90 [2560, 8192] (= q_proj; Q;K;V contiguous)
    .gate_up_proj:              resq 1          ; +0x98 [8192, 8192] (= gate_proj; Gate;Up stacked)
    ._pad:                      resq 12
endstruc

; --- Step ABI: CbDsArgs (128 B) -- extends CbDfArgs (first 56 B identical) ---
; i32 ergo_cb_dspark_step(rdi = const CbDsArgs *) -> 0 or < 0
struc CbDsArgs
    .ctx_src_idx:       resq 1      ; +0x00 const u32[n_ctx]: rows of the step's taps_bf16 to commit
    .ctx_tok_meta:      resq 1      ; +0x08 const u64[n_ctx]: lo32 = seq_pos, hi32 = req_slot
    .cur_toks:          resq 1      ; +0x10 const u32[c_draft]: anchor (bonus) token per request
    .req_slots:         resq 1      ; +0x18 const u64[c_draft]: lo32 = slot | donor<<8, hi32 = prefix_len
    .req_base_pos:      resq 1      ; +0x20 const u64[c_draft]: lo32 = ring_end (anchor pos), hi32 = ring_begin
    .out_draft_ids:     resq 1      ; +0x28 u32[c_draft * 8]: [anchor, draft 0..K-1, mask fill] (Muse layout)
    .n_ctx:             resd 1      ; +0x30 0..DSP_MAX_CTX
    .c_draft:           resd 1      ; +0x34 0..DSP_MAX_REQS
    ; --- DSpark extensions ---
    .taps_bf16:         resq 1      ; +0x38 per-GPU table base: dq [gpu] of bf16[M, 40960] taps
    .K:                 resd 1      ; +0x40 drafts per request 1..8 (0 = DSP_K_DEFAULT)
    .flags:             resd 1      ; +0x44 bit0 = greedy drafts (ignore temps), bit1 = write confidence
    .temps:             resq 1      ; +0x48 const f32[c_draft] temperature per request (0 = greedy row)
    .top_p:             resq 1      ; +0x50 const f32[c_draft] (1.0 = off)
    .seeds:             resq 1      ; +0x58 const u64[c_draft] per-request seed; position seed =
                                    ;       seed ^ (pos * 0x9E3779B97F4A7C15) (see dspark_sample_host)
    .out_draft_logp:    resq 1      ; +0x60 f32[c_draft * 8] (index r*8+1+s) log q(draft) (block rejection needs q)
    .out_conf:          resq 1      ; +0x68 f32[c_draft * 8] confidence (flags bit1) or 0
    .out_q_logits:      resq 1      ; +0x70 optional dq [gpu] f32[c_draft*8, 65536] corrected draft
                                    ;       logits (Markov-biased, temperature-free) for probabilistic
                                    ;       rejection; 0 = keep them in the runner workspace only
    ._pad:              resq 1      ; +0x78
endstruc

; --- Per-GPU runner workspace (VRAM, one allocation; byte offsets; sized for 512 draft rows and
;     4096 ctx rows). ---
%define DSP_WS_CTX_TAPS       0x00000000      ; bf16[4096, 10240] tap slice of this GPU (81920 KiB)
%define DSP_WS_CTX_H_BF16     0x05000000      ; bf16[4096, 8192] hidden_norm(fc(taps)) (65536 KiB)
%define DSP_WS_KV_OUT         0x09000000      ; f32[4096, 512] ctx K;V projection of one layer (8192 KiB)
%define DSP_WS_X_F32          0x09800000      ; f32[512, 8192] drafter residual (embeds at entry) (16384 KiB)
%define DSP_WS_XN_BF16        0x0A800000      ; bf16[512, 8192] normed layer input (8192 KiB)
%define DSP_WS_QKV_F32        0x0B000000      ; f32[512, 2560] (5120 KiB)
%define DSP_WS_Q_F32          0x0B500000      ; f32[512, 2048] q after norm + RoPE (4096 KiB)
%define DSP_WS_K_BLK          0x0B900000      ; bf16[512, 256] block K (normed + RoPE) (256 KiB)
%define DSP_WS_V_BLK          0x0B940000      ; bf16[512, 256] block V (256 KiB)
%define DSP_WS_ATT_BF16       0x0B980000      ; bf16[512, 2048] attention output (2048 KiB)
%define DSP_WS_GU_F32         0x0BB80000      ; f32[512, 8192] gate;up (16384 KiB)
%define DSP_WS_ACT_BF16       0x0CB80000      ; bf16[512, 4096] silu(gate)*up (4096 KiB)
%define DSP_WS_OPART          0x0CF80000      ; f32[64*2*32, 8, 8, 128] split-KV partials (n_splits <= 32) (131072 KiB)
%define DSP_WS_MLPART         0x14F80000      ; f32[64*2*32, 8, 8, 2] split-KV m/l (4096 KiB)
%define DSP_WS_HID_BF16       0x15380000      ; bf16[512, 8192] final hidden (LM head A) (8192 KiB)
%define DSP_WS_LOGITS         0x15B80000      ; f32[512, 65536] base logits -> Markov-corrected in place (131072 KiB)
%define DSP_WS_ZERO_F32       0x1DB80000      ; f32[4096, 8192] zeros (identity-conv x_ar for plain RMSNorm) (131072 KiB)
%define DSP_WS_ZERO_DYN       0x25B80000      ; f32[4096, 2, 2, 512] zeros (dyn conv kernel input) (32768 KiB)
%define DSP_WS_IDENT_BASE     0x27B80000      ; bf16[2, 2, 8192]: base[1][0][:] = 1.0, rest 0 (identity conv) (64 KiB)
%define DSP_WS_SMD            0x27B90000      ; VRAM mirror of g_dsp_sm [0, 0x10800) (GPU-read metadata; 68 KiB)
%define DSP_WS_TOTAL_BYTES     0x27BA1000      ; 635 MiB / GPU

; --- CPU-visible coherent GTT metadata (kfd_mgpu_alloc_shared, mapped to all GPUs) ---
%define DSP_SM_CTX_IDX         0x000000        ; u32[4096]
%define DSP_SM_CTX_META        0x004000        ; u64[4096]
%define DSP_SM_TOK_IDS         0x00C000        ; u32[512]  [anchor, mask x 7] per slot
%define DSP_SM_SLOTS           0x00C800        ; u64[64]
%define DSP_SM_BASEPOS         0x00CA00        ; u64[64]
%define DSP_SM_TEMPS           0x00CC00        ; f32[64]
%define DSP_SM_DMAP            0x00D000        ; u32[64][8] work map of the --dsp-attn2 attention (dsp_build_map)
%define DSP_SM_E_ROWS          0x010000        ; bf16[8 steps][64][256] Markov W1[prev] rows (256 KiB)
%define DSP_SM_CAND            0x050000        ; per GPU: {f32,u32}[64][64] (32 KiB each)
%define DSP_SM_STATS           0x090000        ; per GPU: {f32 m, f32 Z}[64]  (512 B each)
%define DSP_SM_ROWS            0x091000        ; ErgoSampleRow[64]
%define DSP_SM_TOTAL           0x0A0000        ; 640 KiB
%endif ; DSPARK_CONSTS_INC
