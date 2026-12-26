; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/qwen4/qwen4_consts.inc - Qwen4-35B-A3B Engine Constants & ABI
; ============================================================================

; --- Additional Linux x86-64 syscalls ---
%define SYS_fstat               5
%define SYS_poll                7
%define SYS_clock_gettime       228
%define POLLIN                  1
%define PROT_NONE               0
%define MAP_PRIVATE             0x02
%define MAP_ANONYMOUS           0x20
%define CLOCK_MONOTONIC         1

; --- GGML Quantization Type IDs ---
%define GGML_TYPE_F32           0
%define GGML_TYPE_F16           1
%define GGML_TYPE_Q8_0          8
%define GGML_TYPE_Q4_K          12
%define GGML_TYPE_Q5_K          13
%define GGML_TYPE_Q6_K          14
%define GGML_TYPE_IQ4_NL        20
%define GGML_TYPE_IQ4_XS        23
%define GGML_TYPE_BF16          30

; --- Qwen4-35B-A3B Fixed Architecture Dimensions ---
%define Q4_N_LAYER              40
%define Q4_N_EMBD               2048
%define Q4_HC_MULT              4
%define Q4_HC_DIM               8192        ; 4 * 2048
%define Q4_HC_LR                256
%define Q4_N_VOCAB              248320
%define Q4_N_HEAD               16
%define Q4_N_HEAD_KV            2
%define Q4_HEAD_DIM             256
%define Q4_ROPE_DIM             64
; Context positions. Default build: Plasm's dense KV cache, 2048 positions. -DQSA_CTX (gfx1151 builds,
; arch/gfx1151/tools/build_qwen4.sh): QSA long-context attention over the context store of qwen4_ctx.inc, sized by
; -DQ4_MAX_SEQ=N (a multiple of 1024 in 4096..1048576, default 16384).
%ifdef QSA_CTX
%ifndef Q4_MAX_SEQ
%define Q4_MAX_SEQ              16384
%endif
%if (Q4_MAX_SEQ % 1024) != 0 || Q4_MAX_SEQ < 4096 || Q4_MAX_SEQ > 1048576
%error "Q4_MAX_SEQ must be a multiple of 1024 in 4096..1048576"
%endif
%else
%ifdef Q4_MAX_SEQ
%error "-DQ4_MAX_SEQ needs -DQSA_CTX (the dense KV cache holds 2048 positions)"
%endif
%define Q4_MAX_SEQ              2048
%endif
%define Q4_SSM_D_CONV           4
%define Q4_SSM_D_STATE          128
%define Q4_SSM_N_K_HEADS        16
%define Q4_SSM_N_V_HEADS        32
%define Q4_SSM_CONV_DIM         8192        ; 2*16*128 + 32*128
%define Q4_SSM_VAL_DIM          4096        ; 32*128
%define Q4_N_EXPERT             256
%define Q4_N_EXPERT_USED        8
%define Q4_N_FF_EXP             512
%define Q4_N_FF_SHEXP           512
%define Q4_PLE_N_HEADS          16
%define Q4_PLE_HEAD_DIM         128
%define Q4_PLE_HIST             9           ; (4 - 1) * 3
%define Q4_PLE_EOS_ID           248044
%define Q4_EOS_ID               248046
%define Q4_RMS_EPS_F32          0x358637BD  ; 1e-6f
%define Q4_ROPE_LOG2_THETA      0x41BA0727  ; log2(10000000.0) = 23.2534967f
%define Q4_ATTN_SCALE_F32       0x3D800000  ; 1/sqrt(256) = 0.0625f
%define Q4_GDN_QSCALE_F32       0x3DB504F3  ; 1/sqrt(128) = 0.08838835f

; --- Per-layer weight record (256 bytes per layer, 40 layers = 10 KiB) ---
struc Q4Layer
    ; Hyper-Connections (all layers)
    .hc_attn_norm:          resq 1      ; +0x00 (F32, 8192)
    .hc_attn_down_inject:   resq 1      ; +0x08 (Q8_0, 8192 x 260)
    .hc_attn_up:            resq 1      ; +0x10 (Q8_0, 256 x 8192)
    .hc_ffn_norm:           resq 1      ; +0x18 (F32, 8192)
    .hc_ffn_down_inject:    resq 1      ; +0x20 (Q8_0, 8192 x 260)
    .hc_ffn_up:             resq 1      ; +0x28 (Q8_0, 256 x 8192)

    ; Token mixer: Full Attention (il%4==3) OR Gated DeltaNet (il%4!=3)
    .attn_q:                resq 1      ; +0x30 (Q8_0, 2048x8192) OR attn_qkv_gate (2048x12288)
    .attn_k:                resq 1      ; +0x38 (Q8_0, 2048x512)  OR ssm_beta_alpha (2048x64)
    .attn_v:                resq 1      ; +0x40 (Q8_0, 2048x512)  OR ssm_conv1d (F32, 4x8192)
    .attn_out:              resq 1      ; +0x48 (Q8_0, 4096x2048) OR ssm_out (Q8_0, 4096x2048)
    .attn_q_norm:           resq 1      ; +0x50 (F32, 256)        OR ssm_dt.bias (F32, 32)
    .attn_k_norm:           resq 1      ; +0x58 (F32, 256)        OR ssm_a (F32, 32)
    .ssm_norm:              resq 1      ; +0x60 (F32, 128) (GDN only)

    ; MoE FFN (all layers)
    .ffn_gate_inp:          resq 1      ; +0x68 (F32, 2048x256)
    .ffn_gate_exps:         resq 1      ; +0x70 (3D exps, 2048x512x256)
    .ffn_up_exps:           resq 1      ; +0x78 (3D exps, 2048x512x256)
    .ffn_down_exps:         resq 1      ; +0x80 (3D exps, 512x2048x256)
    .ffn_gate_inp_shexp:    resq 1      ; +0x88 (F32, 2048)
    .ffn_gate_shexp:        resq 1      ; +0x90 (Q8_0, 2048x512)
    .ffn_up_shexp:          resq 1      ; +0x98 (Q8_0, 2048x512)
    .ffn_down_shexp:        resq 1      ; +0xA0 (Q8_0, 512x2048)

    ; Quant types & expert strides for MoE 3D tensors
    .t_gate_exps:           resd 1      ; +0xA8
    .t_up_exps:             resd 1      ; +0xAC
    .t_down_exps:           resd 1      ; +0xB0
    .is_full_attn:          resd 1      ; +0xB4 (1 if il%4==3 else 0)
    .stride_gate_exp:       resq 1      ; +0xB8 bytes per expert slice
    .stride_up_exp:         resq 1      ; +0xC0 bytes per expert slice
    .stride_down_exp:       resq 1      ; +0xC8 bytes per expert slice
    .state_idx:             resd 1      ; +0xD0 index into GDN (0..29) or KV/ctx (0..10) cache
    .pad0:                  resd 1      ; +0xD4
    ; QSA indexer (full-attention layers and blk.40 only; 0 on GDN layers)
    .idx_qk:                resq 1      ; +0xD8 BF16 [640 x 2048]: index_q_proj rows 0..511, index_k_proj 512..639
    .idx_q_norm:            resq 1      ; +0xE0 F32 [128]
    .idx_k_norm:            resq 1      ; +0xE8 F32 [128]
    .pad:                   resb 16     ; pad to 256 bytes
endstruc

; --- Speculative MTP Configuration (override with -DMTP_K=3|4|5) ---
%ifndef MTP_K
%define MTP_K                   3           ; 3 draft tokens -> B=4 parallel verify (sweet spot for 1-layer blk.40 MTP)
%endif
%define B_VERIFY                (MTP_K + 1) ; 4, 5, or 6
%define ST_N_SLOTS              7           ; 7-slot checkpoint ring (0ms rollback on k=0..5!)

; --- Continuous Batching (SERVE_CB) Slot Configuration ---
%ifndef Q4_MAX_SLOTS
%define Q4_MAX_SLOTS            8           ; override with -DQ4_MAX_SLOTS=N (4..16)
%endif
%define SLOT_FREE               0
%define SLOT_PREFILL            1
%define SLOT_DECODE             2
%define CB_KV_SLOT_BYTES        0x05800000  ; 88 MiB per slot (44 MiB K + 44 MiB V, non-QSA dense KV)
%define CB_KV_HALF_BYTES        0x02C00000  ; 44 MiB (11 layers * 2048 * 2 * 256 * 4)

struc CBSlot
    .state:         resd 1      ; +0x00 SLOT_FREE / SLOT_PREFILL / SLOT_DECODE
    .req_id:        resd 1      ; +0x04 client request ID
    .n_prompt:      resd 1      ; +0x08 prompt token count
    .max_new:       resd 1      ; +0x0C max completion tokens
    .pf_pos:        resd 1      ; +0x10 prompt tokens prefilled so far
    .pos:           resd 1      ; +0x14 current sequence position (where last_tok will be fed)
    .emitted:       resd 1      ; +0x18 output tokens emitted so far
    .last_tok:      resd 1      ; +0x1C last emitted token (stored at hist_ptr[pos])
    .mtp_valid:     resd 1      ; +0x20 1 if blk.40 MTP KV + h_mtp are in sync with pos
    .mtp_ring_idx:  resd 1      ; +0x24 g_cur_slot index when cur_state_va is inside g_state ring
    .hist_ptr:      resq 1      ; +0x28 host u32[Q4_MAX_SEQ] token history / prompt buffer
    .home_state_va: resq 1      ; +0x30 GPU VA of this slot's 64 MiB GDN+Conv+PLE home buffer
    .cur_state_va:  resq 1      ; +0x38 GPU VA of active 64 MiB GDN+Conv+PLE (home or g_state MTP ring)
    .h_mtp_va:      resq 1      ; +0x40 GPU VA of this slot's 32 KiB saved post-L39 h_mtp
    .kv_or_ctx_va:  resq 1      ; +0x48 GPU VA of g_ctx_slots[s] (QSA_CTX) or K_cache base (dense KV)
    .kv_v_va:       resq 1      ; +0x50 GPU VA of V_cache base (dense KV only)
    .mtp_steps:     resd 1      ; +0x58 MTP=3 verify steps completed for this request
    .mtp_accepts:   resd 1      ; +0x5C accepted draft tokens across MTP=3 verify steps
    .df_valid:      resd 1      ; +0x60 1 if DFlash2 KV ring is in sync with this solo slot
    .df_steps:      resd 1      ; +0x64 DFlash2 verify steps completed for this request
    .df_accepts:    resd 1      ; +0x68 accepted draft tokens across DFlash2 verify steps
    .df_drafted:    resd 1      ; +0x6C drafted tokens across DFlash2 verify steps
    .temp:          resd 1      ; +0x70 f32 sampling temperature (0.0 = greedy fast path)
    .top_p:         resd 1      ; +0x74 f32 nucleus probability cutoff (0 < top_p <= 1.0)
    .top_k:         resd 1      ; +0x78 u32 top-k cutoff (0 = full top-512)
    .min_p:         resd 1      ; +0x7C f32 min-p relative cutoff (0.0 <= min_p < 1.0)
    .rng_state:     resq 1      ; +0x80 u64 per-request splitmix64 RNG state
    .df_k_ring_va:  resq 1      ; +0x88 GPU VA of this slot's 20 MiB DFlash2 K|V ring
    .cached:        resd 1      ; +0x90 processed rows in the saved recurrent state
    .save_pos:      resd 1      ; +0x94 prefill boundary to checkpoint for this request
    .last_used:     resq 1      ; +0x98 LRU clock when slot last finished
    .pf_started:    resd 1      ; +0xA0 first tick has restored or zeroed cur_state_va
    .cb_pad:        resd 1      ; +0xA4 pad to 8-byte alignment (0xA8 = 168 B)
endstruc

; --- GPU Runtime State & Activation Buffer Offsets (inside 640 MiB state BO) ---
; 7 x 64 MiB state slots (0..6) = 448 MiB for 0.000ms zero-copy MTP rollback on ANY k in 0..5!
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define CB_PREFIX_H         (ST_SLOT_STRIDE - Q4_HC_DIM * 4)
%if CB_PREFIX_H < ST_PLE_CONV + 9 * Q4_HC_DIM * 4
%error "CB prefix hidden row overlaps PLE history"
%endif
%ifndef QSA_CTX
%define ST_KV_K             0x1C000000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB (10 trunk + 1 MTP)
%define ST_KV_V             0x1EC00000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB
%endif
; -DQSA_CTX: K/V live in the context store g_ctx (qwen4_ctx.inc); 0x1C000000..0x22000000 holds the QSA scratch.

; Activation scratch buffers (starting at +0x22000000, sized for up to B=8 batch!)
%define ACT_RES_HC          0x22000000  ; float[8 * 8192]   (256 KiB)
%define ACT_XN              0x22040000  ; float[8 * 8192]   (256 KiB)
%define ACT_CUR             0x22080000  ; float[8 * 2048]   (64 KiB)
%define ACT_HC_LO_INJ       0x22090000  ; float[8 * 512]    (16 KiB, stride 2048B)
%define ACT_HC_GATE         0x220A0000  ; float[8 * 8192]   (256 KiB)
%define ACT_QKVZ            0x220E0000  ; float[8 * 12288]  (384 KiB)
%define ACT_QKV_CONV        0x22140000  ; float[8 * 8192]   (256 KiB)
%define ACT_BA              0x22180000  ; float[8 * 64]     (2 KiB)
%define ACT_GDN_OUT         0x22184000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_QFULL      0x221B0000  ; float[8 * 8192]   (256 KiB)
%define ACT_ATTN_Q          0x221F0000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_GATE       0x22210000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_K          0x22230000  ; float[8 * 512]    (16 KiB)
%define ACT_ATTN_V          0x22234000  ; float[8 * 512]    (16 KiB)
%define ACT_ATTN_OUT        0x22240000  ; float[8 * 4096]   (128 KiB)
%define ACT_BLOCK_OUT       0x22260000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_EMB         0x22270000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_KEY         0x22280000  ; float[8 * 8192]   (256 KiB)
%define ACT_PLE_VAL         0x222C0000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_GATED       0x222D0000  ; float[8 * 8192]   (256 KiB)
%define ACT_PLE_NORMED      0x22310000  ; float[8 * 8192]   (256 KiB)
%define ACT_ROUTER_LOGITS   0x22350000  ; float[8 * 256]    (8 KiB)
%define ACT_TOPK_IDS        0x22354000  ; u32[8 * 8]
%define ACT_TOPK_W          0x22358000  ; float[8 * 8]
%define ACT_UNIQ_IDS        0x2235C000  ; u32[64] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       0x2235C100  ; u32[64] (8-bit token mask)
%define ACT_UNIQ_SLOTS      0x2235C200  ; u32[64] (8 packed 4-bit slot nibbles)
%define ACT_EXP_GATE        0x22360000  ; float[8 * 8 * 512] (128 KiB)
%define ACT_EXP_UP          0x22380000  ; float[8 * 8 * 512] (128 KiB)
%define ACT_MOE_OUT         0x223A0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_OUT       0x223B0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_GATE      0x223C0000  ; float[8 * 4]
%define ACT_SHEXP_G         0x223C4000  ; float[8 * 512]     (16 KiB)
%define ACT_SHEXP_U         0x223C8000  ; float[8 * 512]     (16 KiB)
; Q8_1 quantized activation scratch buffers (40 bytes / 32 elements, sized for B=8!)
%define ACT_XN_Q8           0x223D0000  ; Q8_1[8 * 8192]     (80 KiB)
%define ACT_LO_Q8           0x223E8000  ; Q8_1[8 * 256]      (2.56 KiB)
%define ACT_CUR_Q8          0x223EC000  ; Q8_1[8 * 2048]     (20 KiB)
%define ACT_MIX_Q8          0x223F4000  ; Q8_1[8 * 4096]     (40 KiB)
%define ACT_SHEXP_G_Q8      0x22400000  ; Q8_1[8 * 512]      (5.12 KiB)
%define ACT_EXP_G_Q8        0x22404000  ; Q8_1[8 * 8 * 512]  (40 KiB)
; MTP hidden-state & scratch buffers
%define ACT_H_TRUNK         0x22410000  ; float[8 * 8192]    (256 KiB)
%define ACT_H_MTP           0x22450000  ; float[8192]        (32 KiB: current MTP h_prev/h_next)
%define ACT_MTP_E_Q8        0x22458000  ; Q8_1[2048]         (2560 B)
%define ACT_MTP_H_Q8        0x22459000  ; Q8_1[8192]         (10240 B)
%define ACT_MTP_EH_Q8       0x2245C000  ; Q8_1[4 * 4096]     (20480 B)
; Logits & Argmax (sized for B=8 tokens = 8 * 1 MiB = 8 MiB!)
%define ACT_LOGITS          0x22500000  ; float[8 * 248320]  (~8 MiB)
%define ACT_ARGMAX_VAL      0x22D00000  ; float[8 * 2048]    (64 KiB: holds 8x1940 R=128 LM head partials!)
%define ACT_ARGMAX_IDX      0x22D10000  ; u32[8 * 2048]      (64 KiB)
%define ACT_ARGMAX_OUT      0x22D20000  ; u32[8]
; 2-bit Lloyd-Max head_screen candidate & verify buffers (inside g_state, up to H=256)
%define ACT_HEAD_CHUNKS     0x22D30000  ; u32[8 * 256]       (8 KiB)
%define ACT_HEAD_ROWS       0x22D32000  ; u32[8 * 256]       (8 KiB)
%define ACT_HEAD_VER_VAL    0x22D34000  ; f32[8 * 64]        (2 KiB)
%define ACT_HEAD_VER_IDX    0x22D35000  ; u32[8 * 64]        (2 KiB)
%define LM_W2BIT_SIZE       0x080E0000  ; 1940 * 69632 = 135,086,080 B aligned to 64 KiB
%ifdef LMH_SCREEN
; -DLMH_SCREEN (gfx1151 build): the MTP draft head through a 2-bit screen (lmh_screen.inc, run_draft_lmh,
; arch/gfx1151/engines/qwen4ctx/gen_lmh.py). Region 0x22D40000..0x22D82000, above the B=8 logits and the
; head_screen buffers.
%define LMH_DRAFT_ROWS      65536       ; the draft head: the first 64K rows of output.weight (g_draft_output_q4)
%define ACT_LMH_T           0x22D40000  ; float[65536] screen scores (256 KiB)
%define ACT_LMH_CM          0x22D80000  ; float[512]   per-128-row screen maxima (2 KiB)
%define ACT_LMH_SYNC        0x22D81000  ; u32[2]       workgroup counter (0 between launches) + threshold key
%define LMH_K               64          ; candidates: rows >= the 64th largest per-128-row screen maximum
%endif
%define ST_TOTAL_SIZE       0x28000000  ; 640 MiB

; --- Executable Kernel & Kernarg GTT Arena (256 KiB = 0x40000) ---
%define KSLOT_GEMV_Q8       0x00000
%define KSLOT_GEMV_F32      0x01000
%define KSLOT_GEMV_BF16     0x02000
%define KSLOT_MOE_Q4K       0x03000
%define KSLOT_MOE_Q5K       0x04000
%define KSLOT_MOE_Q6K       0x05000
%define KSLOT_MOE_IQ4XS     0x06000
%define KSLOT_HC_NORM       0x07000
%define KSLOT_HC_PRE_MIX    0x08000
%define KSLOT_HC_COMBINE    0x09000
%define KSLOT_PLE_GATE      0x0A000
%define KSLOT_PLE_CONV_ADD  0x0B000
%define KSLOT_CONV4_SILU    0x0C000
%define KSLOT_DELTA128      0x0D000
%define KSLOT_QK_NORM_ROPE  0x0E000
%define KSLOT_GQA_GATE      0x0F000
%define KSLOT_MOE_ROUTER    0x10000
%define KSLOT_SWIGLU        0x11000
%define KSLOT_SCALE_SILU    0x12000
%define KSLOT_ADD_SHEXP     0x13000
%define KSLOT_ARGMAX_S1     0x14000
%define KSLOT_ARGMAX_S2     0x15000
%define KSLOT_ZERO_F32      0x16000
%define KSLOT_INIT_HC       0x17000
%define KSLOT_QUANT_Q8_1    0x18000
%define KSLOT_GEMV_Q5K      0x19000
%define KSLOT_MTP_PACK_EH   0x1A000
%define KSLOT_COPY_F32      0x1B000
%define KSLOT_GEMV_Q8_B4    0x1C000
%define KSLOT_CONV4_SILU_B4 0x1D000
%define KSLOT_GEMV_Q4_0     0x1E000
%define KSLOT_HC_COMB_NORM  0x20000     ; 8 KiB slot (5.6 KiB)
%define KSLOT_DELTA128_B4   0x22000     ; 12 KiB slot (~9.9 KiB VGPR-resident)
%define KSLOT_MOE_GU_Q4K    0x25000     ; 4 KiB
%define KSLOT_MOE_GU_Q5K    0x26000     ; 4 KiB
%define KSLOT_MOE_GU_IQ4XS  0x27000     ; 4 KiB
%define KSLOT_GEMV_Q4_0_B4  0x1F000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B4  0x16800     ; 2 KiB (shares 0x16000..0x17000 with 60B k_zero_f32!)
%define KSLOT_MOE_DN_Q5K    0x17400     ; 3 KiB (shares 0x17000..0x18000 with 128B k_init_hc!)
%define KSLOT_MOE_DN_Q6K    0x18400     ; 3 KiB (shares 0x18000..0x19000 with 528B k_quant_q8_1!)
%define KSLOT_GEMV_Q4_0_B6  0x28000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_GEMV_Q8_B6    0x29000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_CONV4_SILU_B6 0x2A000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B6  0x2B000     ; 4 KiB (up to 48 pairs)
%define KSLOT_DELTA128_B6   0x2C000     ; 16 KiB (168 VGPRs, 6 checkpoints)
%define KSLOT_HOST_EMB      0x00000     ; float[8 * 2048] (64 KiB) written by CPU in g_arena
%define KSLOT_HOST_PLE      0x10000     ; float[8 * 2048] (64 KiB) written by CPU in g_arena
%define KSLOT_HOST_ARGMAX   0x20000     ; u32[8] read by CPU in g_arena
%define KSLOT_HC_UP_MIX_B4      0x49000     ; 4 KiB
%define KSLOT_RTR_DEDUP_B4      0x4A000     ; 4 KiB
%define KSLOT_MOE_GU_Q4K_B128   0x4C000     ; 4 KiB (B1: R=1 b128 Q4_K GU, 1.75x faster!)
%define KSLOT_DELTA128_B4_FAST  0x4D000     ; 4 KiB (B2: 256-WG b128 VOPD GDN, 518 GB/s!)
%define KSLOT_GDN_NORM_GATE_Q8  0x4E000     ; 4 KiB (B2: 128-WG GDN norm+gate+Q8_1 epilogue)
%define KSLOT_LMHEAD_B4_R128    0x4F000     ; 4 KiB (B3: 1940-WG R=128 248K LM head + local argmax)
%define KSLOT_LMHEAD_B1_R128    0x50000     ; 4 KiB (B3: 512-WG R=128 64K draft LM head + local argmax)
%define KSLOT_ARGMAX_PARTIALS   0x51000     ; 4 KiB (B3: Stage-2 argmax over R=128 partials)
%define KSLOT_MOE_GU_Q5K_B128   0x52000     ; 4 KiB (B1: R=1 b128 Q5_K GU, 44 VGPRs)
%define KSLOT_MOE_GU_IQ4XS_B128 0x53000     ; 4 KiB (B1: R=1 b128 IQ4_XS GU, 40 VGPRs)
%define KSLOT_MOE_DN_Q5K_B128   0x54000     ; 4 KiB (B1: Zero-K-loop b128 Q5_K DN, 44 VGPRs)
%define KSLOT_MOE_DN_Q6K_B128   0x55000     ; 4 KiB (B1: Zero-K-loop b128 Q6_K DN, 36 VGPRs)
%define KSLOT_GEMV_Q4_0_B4_FAST 0x56000     ; 4 KiB (B4: 2-wave b128 Q4_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GEMV_Q8_B4_FAST   0x57000     ; 4 KiB (B4: 2-wave b128 Q8_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GQA_GATE_FAST     0x58000     ; 4 KiB (VGPR-resident b128 GQA + sigmoid gate, 0 B LDS, 36 VGPRs)
%define KSLOT_GEMV_Q8_B4_K256   0x59000     ; 4 KiB (4-row/Wave32 b128 Q8_0 B=4, K=256 hc_up, 0 B LDS)
%define KSLOT_GEMV_Q8_B4_K8192  0x5A000     ; 4 KiB (8-wave b128 zero-K-loop Q8_0 B=4, K=8192 hc_dn, 128 B LDS)
%define KSLOT_DELTA128_CB       0x5B000     ; 8 KiB (Parallel multi-slot GDN step for SERVE_CB, bit-exact w/ b4_fast)
; QSA long-context kernels (-DQSA_CTX; LLVM asm, arch/gfx1151/engines/qwen4ctx), 8 KiB slots
%define KSLOT_QSA_QK_ROPE       0x60000
%define KSLOT_QSA_IPREP         0x62000
%define KSLOT_QSA_SCORE         0x64000
%define KSLOT_QSA_TOPK          0x66000
%define KSLOT_QSA_ATTN          0x68000
%define KSLOT_QSA_COMBINE       0x6A000
%define KSLOT_QSA_SLOT_SIZE     0x2000
; True Single-Read B=8 CB Decode Kernels (0x6C000..0x90000 in g_code_vram)
%define KSLOT_GEMV_Q4_0_B8_FAST 0x6C000     ; 4 KiB
%define KSLOT_GEMV_Q4_0_B8      0x6D000     ; 4 KiB
%define KSLOT_GEMV_Q8_B8_FAST   0x6E000     ; 4 KiB
%define KSLOT_GEMV_Q8_B8_K8192  0x6F000     ; 4 KiB
%define KSLOT_HC_UP_MIX_B8      0x70000     ; 8 KiB
%define KSLOT_GEMV_BF16_B8      0x72000     ; 4 KiB
%define KSLOT_GEMV_F32_B8       0x73000     ; 4 KiB
%define KSLOT_MOE_GU_Q4K_B8_SR  0x74000     ; 16 KiB (inline Q8_1 quant!)
%define KSLOT_MOE_GU_Q5K_B8_SR  0x78000     ; 16 KiB (inline Q8_1 quant!)
%define KSLOT_MOE_GU_IQ4XS_B8_SR 0x7C000    ; 16 KiB (inline Q8_1 quant!)
%define KSLOT_MOE_DN_Q5K_B8_PIPE 0x80000    ; 8 KiB
%define KSLOT_MOE_DN_Q6K_B8_PIPE 0x82000    ; 8 KiB
%define KSLOT_LMHEAD_B8_R128    0x84000     ; 8 KiB
%define KSLOT_GEMV_BF16_B8_FAST 0x86000     ; 4 KiB (4-wave b128, K%1024==0)
%define KSLOT_GEMV_Q4_0_B8_K512 0x87000     ; 4 KiB (2-row/wave, 0 LDS, K=512)
%define KSLOT_GEMV_Q8_B8_K256   0x88000     ; 4 KiB (4-row/wave, 0 LDS, K=256)
%define KSLOT_SHEXP_GU_Q4_0_B8  0x8A000     ; 8 KiB (fused shared-expert Gate+Up+SwiGLU B=8)
%define KSLOT_RTR_DEDUP_B8      0x8C000     ; 16 KiB (fused B=1..8 router + sorted 64-elem dedup)
%define KSLOT_QSA_ATTN_PF       0x90000     ; 8 KiB (non-split-K KV-head-major QSA prefill attention)
%define KSLOT_QSA_PACK_W2BIT    0x92000     ; 8 KiB (startup Q4_0 -> 2-bit Lloyd-Max head_screen packer)
; 2-bit Lloyd-Max head_screen + exact Q4_0 verify kernels (0x94000..0x9E000)
%define KSLOT_HEAD_SCREEN_2BIT  0x94000     ; 8 KiB
%define KSLOT_HEAD_PICK_TOPH    0x96000     ; 8 KiB
%define KSLOT_HEAD_VERIFY_Q4    0x98000     ; 8 KiB
%define KSLOT_HEAD_VERIFY_TOP16 0x9A000     ; 8 KiB (DFlash2 B=7 top-16 exact Q4_0 verify)
; B=8 sequential verify kernels (0x9C000..0xAE000)
%define KSLOT_CONV4_SILU_B8     0x9C000     ; 8 KiB
%define KSLOT_PLE_CONV_ADD_B8   0x9E000     ; 8 KiB
%define KSLOT_DELTA128_B8_FAST  0xA0000     ; 16 KiB (B=8 sequential GDN + 8 checkpoints)
; GPU DFlash2 drafter kernels (0xA4000..0xC8000, 8 KiB each)
%define DF_KSLOT_QUANT_Q8       0xA4000
%define DF_KSLOT_SWIGLU         0xA6000
%define DF_KSLOT_RMSNORM        0xA8000
%define DF_KSLOT_DYN_CONV       0xAA000
%define DF_KSLOT_QK_ROPE        0xAC000
%define DF_KSLOT_CAUSAL_GQA     0xAE000
%define DF_KSLOT_GEMV_Q8_B8     0xB0000
%define DF_KSLOT_GEMV_Q4_B8     0xB2000
%define DF_KSLOT_TOPK16_S1      0xB4000
%define DF_KSLOT_TOPK16_S2      0xB6000
%define KSLOT_HEAD_PICK_4X64    0xB8000     ; 8 KiB (zero-barrier 64x4 top-256 candidate picker)
%define KSLOT_QSA_SAMP_TOPK     0xBA000     ; 8 KiB (exact Top-512 radix logit+idx collector for sampling)
%ifdef GFX1151_DEC
; native gfx1151 decode kernels (-DGFX1151_DEC, set by arch/gfx1151/tools/build_qwen4.sh; needs QSA_CTX), 4 KiB slots
%define KSLOT_DEC_ROUTER_DEDUP  0xBF000     ; router softmax/top-8 + expert dedup, one dispatch
%define KSLOT_DEC_SLOT_SIZE     0x1000
%endif
%ifdef LMH_SCREEN
; LM-head screen kernels (-DLMH_SCREEN, set by arch/gfx1151/tools/build_qwen4.sh; needs QSA_CTX; gfx1151 LLVM asm,
; arch/gfx1151/engines/qwen4ctx/gen_lmh.py). Region 0xBC000..0xBF000.
%define KSLOT_LMH_SCREEN_B1     0xBC000     ; 8 KiB
%define KSLOT_LMH_PICK          0xBE000     ; 4 KiB
%endif
; Opt-in INT8 WMMA kernels (--wmma-i8 / PLASM_WMMA_I8=1)
%define KSLOT_DF_Q8_WMMA_I8     0xC0000     ; 4 KiB (Q8_0 x Q8_1 B=1..16 INT8 WMMA)
%define KSLOT_Q4_0_WMMA_B16_I8  0xC1000     ; 4 KiB (Q4_0 x Q8_1 B=1..16 INT8 WMMA)
%define KSLOT_QSA_ATTN_PF_I8    0xC2000     ; 16 KiB (QSA prefill attention INT8 WMMA on FP16 KV)
%define KSLOT_HEAD_SCREEN_2BIT_I8 0xC6000   ; 8 KiB (2-bit LM head screen INT8 WMMA)
%define KSLOT_QSA_QK_ROPE_KV8   0xC8000     ; 8 KiB (QSA QK RoPE + 8.5-bit affine KV8 writer)
%define KSLOT_QSA_ATTN_KV8      0xCA000     ; 8 KiB (QSA split-K decode attention on KV8)
%define KSLOT_QSA_ATTN_PF_KV8   0xCC000     ; 8 KiB (QSA prefill + short-decode F32 attention on KV8)
%define KSLOT_QSA_ATTN_PF_I8_KV8 0xCE000    ; 16 KiB (QSA prefill attention direct INT8 WMMA on KV8)
%define KSLOT_CODE_SIZE         0xD2000     ; 840 KiB code arena
; DFlash2 host exchange & state BO layout (optional, allocated only when --dflash2 enabled)
%define HOST_DF_TOPK_VAL        0x20100     ; float[15 * 16] (960 B <= 1 KiB: 0x20100..0x204FF)
%define HOST_DF_TOPK_IDX        0x20900     ; u32[15 * 16]   (960 B <= 1 KiB: 0x20900..0x20CFF, clear of 0x20800 & 0x21000)
%define DF_ST_K_RING            0x0000000   ; 5 * 2 MiB = 10 MiB
%define DF_ST_V_RING            0x0A00000   ; 5 * 2 MiB = 10 MiB
%define DF_RING_HALF_BYTES      0x0A00000   ; 10 MiB (5 layers * 2048 * 2 * 128 * 4)
%define DF_RING_SLOT_BYTES      0x1400000   ; 20 MiB per slot (K_ring + V_ring)
%define DF_ST_TAPS_CTX          0x1400000   ; 8 * 10240 * 4 = 320 KiB
%define DF_ST_TAPS_Q8           0x1480000   ; 8 * 320 * 40  = 100 KiB
%define DF_ST_H                 0x14A0000   ; 16 * 8192 = 128 KiB
%define DF_ST_H2                0x14C0000   ; 16 * 8192 = 128 KiB
%define DF_ST_X                 0x14E0000   ; 16 * 8192 = 128 KiB
%define DF_ST_X_Q8              0x1500000   ; 16 * 2560 = 40 KiB
%define DF_ST_XIN_Q8            0x1510000   ; 16 * 2560 = 40 KiB
%define DF_ST_DYN               0x1520000   ; 16 * 2048 = 32 KiB
%define DF_ST_Q                 0x1530000   ; 16 * 8192 = 128 KiB
%define DF_ST_K                 0x1550000   ; 16 * 1024 = 16 KiB
%define DF_ST_V                 0x1560000   ; 16 * 1024 = 16 KiB
%define DF_ST_ATT_Q8            0x1570000   ; 16 * 2560 = 40 KiB
%define DF_ST_ATTN_OUT          0x1580000   ; 16 * 8192 = 128 KiB
%define DF_ST_GATE              0x15A0000   ; 16 * 24576 = 384 KiB
%define DF_ST_UP                0x1600000   ; 16 * 24576 = 384 KiB
%define DF_ST_MLP_Q8            0x1660000   ; 16 * 7680 = 120 KiB
%define DF_ST_DOWN              0x1680000   ; 16 * 8192 = 128 KiB
%define DF_ST_HP                0x16A0000   ; 16 * 1024 = 16 KiB
%define DF_ST_TH                0x16B0000   ; 8 * 8192 = 64 KiB
%define DF_ST_THN               0x16C0000   ; 8 * 8192 = 64 KiB
%define DF_ST_THN_Q8            0x16D0000   ; 8 * 2560 = 20 KiB
%define DF_ST_TOPK_PVAL         0x16E0000   ; 16 * 1024 * 4 = 64 KiB
%define DF_ST_TOPK_PIDX         0x16F0000   ; 16 * 1024 * 4 = 64 KiB
%define DF_ST_GQA_PACC          0x1700000   ; 16 * 16 * 8 * 512 = 1 MiB
%define DF_ST_GQA_PML           0x1800000   ; 16 * 16 * 8 * 8 = 16 KiB
%define DF_ST_LOGITS            0x1810000   ; 8 * 248320 * 4 = 7.95 MiB (ends 0x1FA4000 < 32 MiB)
%define DF_ST_TOTAL_SIZE        0x2000000   ; 32 MiB
%define DF_MASK_TOK_ID          248077
%define DF_RMS_EPS              0x358637BD  ; 1e-6f
%define DF_LOG2_THETA           0x41BA0727  ; log2(1e7)
%define DF_CB_STRIDE_BYTES      127139840   ; 248320 * 256 * 2 (BF16)
%define KSLOT_KERNARG           0x20800
%define KSLOT_KERNARG_BASE      0x21000     ; 7136 * 128B = 892 KiB kernarg ring in g_arena
%define KSLOT_KERNARG_STRIDE    128
%define HOST_SAMP_BUF           0x100000    ; 8 * 4096 B = 32 KiB coherent Top-512 (idx[512], val[512])
%define KSLOT_ARENA_SIZE        0x110000    ; 1 MiB + 64 KiB
