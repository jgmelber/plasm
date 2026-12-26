; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/muse_glimmer_consts.inc
; Model constants, state layout & per-layer descriptors for Muse-Glimmer-1.5-30B
; ============================================================================

; Additional Linux x86-64 syscalls & flags
%define SYS_fstat           5
%define SYS_poll            7
%define MAP_PRIVATE         0x02
%define POLLIN              1

; GGML quant types used by Muse Glimmer 1.5
%define GGML_TYPE_F32       0
%define GGML_TYPE_Q4_K      12

%define MG_N_LAYER          52
%define MG_D_MODEL          6656            ; 26 * 256 (exact Q4_K multiple)
%define MG_D_Q8_BLKS        208             ; 6656 / 32
%define MG_D_Q8_BYTES       (208 * 40)      ; 8320 bytes per token
%define MG_D_FF             19968           ; 78 * 256
%define MG_FF_Q8_BLKS       624             ; 19968 / 32
%define MG_FF_Q8_BYTES      (624 * 40)      ; 24960 bytes per token
%define MG_N_HEAD           32
%define MG_N_KV_HEAD        2
%define MG_HEAD_DIM         128
%define MG_Q_DIM            4096            ; 32 * 128 = 16 * 256
%define MG_Q_Q8_BLKS        128             ; 4096 / 32
%define MG_Q_Q8_BYTES       (128 * 40)      ; 5120 bytes per token
%define MG_KV_DIM           256             ; 2 * 128
%define MG_QKVG_DIM         8704            ; 4096 + 256 + 256 + 4096 (contiguous in GGUF)
%define MG_GU_DIM           39936           ; 19968 + 19968 (contiguous in GGUF)
%define MG_VOCAB            202048          ; 3157 * 64
%define MG_LMHEAD_WGS       3157            ; 202048 / 64

; Sliding-window & attention pattern: [Local, Local, Local, Global] x 13
; SWA ring is 4096 entries (> 2048 + 16) so B=16 prefill & DFlash-2 verify at pos >= 2048
; NEVER overwrite earlier positions still inside row 0's 2048-token attention window!
%define MG_SWA_WINDOW       2048
%define MG_SWA_RING         4096
%define MG_SWA_MASK         4095
%define MG_N_SWA_LAYERS     39
%define MG_N_FULL_LAYERS    13

; Maximum batch rows for decode/verify & prefill chunk size (WMMA BM=32xBN=128 + BQ=8 Flash-GQA)
%define MG_MAX_B            16
%define MG_PF_CHUNK         512
; CB: prefill rows per step while other slots are decoding (mixed prefill + decode steps)
%ifndef MG_MIX_PF_ROWS
%define MG_MIX_PF_ROWS      256
%endif
; Split-KV decode attention: positions per KV chunk (fixed -> batch-invariant partition)
; and the ml_part offset inside the ACT_FFN_GU scratch (O_part uses the space below it).
; Auto-scales log2_chunk above 64K so 128K..1M context fits in ACT_FFN_GU without extra flags.
%ifndef MG_DEC_LOG2_CHUNK
%if MG_MAX_SEQ <= 65536
%define MG_DEC_LOG2_CHUNK   9
%elif MG_MAX_SEQ <= 131072
%define MG_DEC_LOG2_CHUNK   10
%elif MG_MAX_SEQ <= 262144
%define MG_DEC_LOG2_CHUNK   11
%elif MG_MAX_SEQ <= 524288
%define MG_DEC_LOG2_CHUNK   12
%else
%define MG_DEC_LOG2_CHUNK   13
%endif
%endif
%if MG_DEC_LOG2_CHUNK < 4
%fatal "MG_DEC_LOG2_CHUNK must be >= 4 (k_gqa_dec_sk_s1 reads the KV range in 16-position tiles)"
%endif
%define MG_DEC_ML_OFF       0x4C00000
; Split-K (log2 parts) of the 6656-row target GEMMs (O-proj K=4096, FFN down K=19968), which
; have too few waves to saturate memory; parts land in ACT_FFN_GU and are summed in part
; order by k_postnorm_res_prenorm_q8. Fixed per shape, so results are batch-invariant.
; Prefill (B = 512) with 4 parts uses 54.5 MB of the 78 MB ACT_FFN_GU. Default off: with
; k_q4k_wmma_sk's whole-superblock prefetch the unsplit GEMMs are faster at B = 16
; (O 31 + down 128 us vs 2 x 84.5 us split), and unsplit stays bit-exact with b16/pf.
%ifndef MG_O_LOG2_KSPLIT
%define MG_O_LOG2_KSPLIT    0
%endif
%ifndef MG_DOWN_LOG2_KSPLIT
%define MG_DOWN_LOG2_KSPLIT 0
%endif
%define MG_TAP_STRIDE       (MG_PF_CHUNK * MG_D_MODEL * 4)      ; 13,631,488 B (0xD00000)
%ifndef MG_MAX_SLOTS
%define MG_MAX_SLOTS        16
%endif

; Context length per slot (compile-time overridable with -DMG_MAX_SEQ=...)
; F16 KV: 512 B/pos per layer for K, 512 B/pos for V (1 KiB K+V/pos/layer).
; At MG_MAX_SEQ=32768 & MG_MAX_SLOTS=16: 39*32 MiB + 13*512 MiB = 7.75 GiB total KV!
%ifndef MG_MAX_SEQ
%define MG_MAX_SEQ          32768
%endif
%define MG_KV_POS_BYTES     512             ; 2 KV heads * 128 * 2 B (FP16)
%define MG_SWA_SLOT_BYTES   (MG_SWA_RING * MG_KV_POS_BYTES)     ; 2 MiB (4096-entry ring)
%define MG_FULL_SLOT_BYTES  (MG_MAX_SEQ * MG_KV_POS_BYTES)      ; 16 MiB at 32K

; Sushi 8.5-bit affine KV (bits=8, group_size=64; --wmma-i8 / PLASM_WMMA_I8=1):
;   Per pos (2 KV heads, HD=128): 256 B q_u8 + 16 B sb_f16 = 272 B/pos (17/32 of FP16)
;   Split-array per slot: [0 .. n_pos*256 - 1] = q_u8, [n_pos*256 .. n_pos*272 - 1] = sb_f16
%define MG_KV_POS_BYTES_KV8    272
%define MG_SWA_SLOT_BYTES_KV8  (MG_SWA_RING * MG_KV_POS_BYTES_KV8)  ; 1,114,112 B (1.0625 MiB)
%define MG_FULL_SLOT_BYTES_KV8 (MG_MAX_SEQ * MG_KV_POS_BYTES_KV8)   ; 8.5 MiB at 32K, 272 MiB at 1M

; Special tokens (Muse Glimmer 1.5 GGUF)
%define MG_TOK_BOS          200000
%define MG_TOK_EOS          200001
%define MG_TOK_EOT          200008
%define MG_TOK_PAD          200018
%define MG_TOK_MASK         201818

; IEEE-754 float32 constants
%define F32_EPS_1E5         0x3727C5AC      ; 1e-5f
%define F32_EPS_1E8         0x322BCC77      ; 1e-8f
%define F32_INV_6656        0x391D89D9      ; 1.0f / 6656.0f
%define F32_INV_128         0x3C000000      ; 1.0f / 128.0f
%define F32_ATTN_SCALE      0x3DB504F3      ; 1.0f / sqrt(128.0f) = 0.0883883476f
%define F32_LOG2E           0x3FB8AA3B      ; log2(e)
%define F32_NEG_LOG2E       0xBFB8AA3B      ; -log2(e)
%define F32_LOGIT_SCALE     0x3E48D3BF      ; 0.1961161345f
%define F32_SOFTCAP         0x41A00000      ; 20.0f

; Per-layer GPU weight descriptor (128 bytes per layer)
struc MGLayer
    .attn_qkvg:         resq 1      ; Q4_K [8704, 6656] (Q, K, V, Gate contiguous)
    .attn_o:            resq 1      ; Q4_K [6656, 4096]
    .ffn_gu:            resq 1      ; Q4_K [39936, 6656] (Gate, Up contiguous)
    .ffn_down:          resq 1      ; Q4_K [6656, 19968]
    .attn_norm:         resq 1      ; F32 [6656]
    .post_attn_norm:    resq 1      ; F32 [6656]
    .attn_q_norm:       resq 1      ; F32 [128]
    .attn_k_norm:       resq 1      ; F32 [128]
    .ffn_norm:          resq 1      ; F32 [6656]
    .post_ffn_norm:     resq 1      ; F32 [6656]
    .k_cache:           resq 1      ; F32 [cap, 2, 128] (cap = 2048 if SWA else MG_MAX_SEQ)
    .v_cache:           resq 1      ; F32 [cap, 2, 128]
    .is_swa:            resd 1      ; 1 for local SWA (il % 4 != 3), 0 for global
    .kv_cap:            resd 1      ; 2048 or MG_MAX_SEQ
    ._pad:              resq 3
endstruc

; Activation buffer offsets inside g_act (256 MiB VRAM_PUBLIC, supports PF_C=512 + DFlash-2)
; Each buffer is 64 KiB aligned and non-overlapping.
%define ACT_X               0x0000000       ; F32 [512, 6656]  = 13,631,488 B (0x0D00000)
%define ACT_SUB             0x0D00000       ; F32 [512, 6656]  = 13,631,488 B (0x0D00000)
%define ACT_X_Q8            0x1A00000       ; Q8_1 [512, 208]  =  4,259,840 B (0x0410000)
%define ACT_QKVG            0x1E10000       ; F32 [512, 8704]  = 17,825,792 B (0x1100000)
%define ACT_ATTN_Q8         0x2F10000       ; Q8_1 [512, 128]  =  2,621,440 B (0x0280000)
%define ACT_FFN_GU          0x3190000       ; F32 [512, 39936] = 81,788,928 B (0x4E00000)
%define ACT_FFN_Q8          0x7F90000       ; Q8_1 [512, 624]  = 12,779,520 B (0x0C30000)
%define ACT_LM_PVAL         0x8BC0000       ; F32 [16, 3157]   =    202,048 B (0x0040000)
%define ACT_LM_PID          0x8C00000       ; U32 [16, 3157]   =    202,048 B (0x0040000)
%define ACT_ROPE_FREQ       0x8C40000       ; F32 [64]         =        256 B (0x0010000)
%define ACT_TAPS            0x8C50000       ; F32 [5,512,6656] = 68,157,440 B (0x4100000)
; DFlash-2 drafter & tap-injection activation buffers (inject up to 512, draft=16)
%define ACT_DF_FC_Q8        0xCD50000       ; Q8_1 [512, 1040] = 21,299,200 B (0x1450000)
%define ACT_DF_X            0xE1A0000       ; F32 [512, 6656]  = 13,631,488 B (0x0D00000)
%define ACT_DF_NORM         0xEEA0000       ; F32 [64, 6656]   =  1,703,936 B (0x01A0000)
%define ACT_DF_DYN          0xF040000       ; F32 [64, 1664]   =    425,984 B (0x0070000)
%define ACT_DF_Q            0xF0B0000       ; F32 [64, 4096]   =  1,048,576 B (0x0100000)
%define ACT_DF_K            0xF1B0000       ; F32 [512, 1024]  =  2,097,152 B (0x0200000)
%define ACT_DF_V            0xF3B0000       ; F32 [512, 1024]  =  2,097,152 B (0x0200000)
%define ACT_DF_TOPK_PV      0xF5B0000       ; F32 [64, 1024]   =    262,144 B (0x0040000)
%define ACT_DF_TOPK_PI      0xF5F0000       ; U32 [64, 1024]   =    262,144 B (0x0040000)
%define ACT_DF_LOGITS       0xF630000       ; F32 [64, 202048] = 51,724,288 B (0x3160000)
%define ACT_TOTAL_BYTES     0x12800000      ; 296 MiB total
%define ACT_FFN_GU_BYTES    (ACT_FFN_Q8 - ACT_FFN_GU)   ; 0x4E00000 (78 MiB)

; DFlash-2 constants & per-layer descriptor (128 bytes x 5 layers)
%define DF_N_LAYER          5
%define DF_MAX_B            64
%ifndef DF_B
%define DF_B                16
%endif
%if DF_B < 2 || DF_B > DF_MAX_B
%fatal "DF_B must be in [2, DF_MAX_B (64)]"
%endif
%define DF_BLOCK_SIZE       DF_B
%define DF_N_DRAFT          (DF_B - 1)
%define DF_KV_DIM           1024            ; 8 KV heads * 128
%define DF_CONV_PROJ_DIM    1664            ; 2 * 2 * (6656 / 16)
%define DF_SEL_RANK         256
%define DF_TOP_K            16
%define DF_KV_SLOT_BYTES    (2048 * 2048)   ; 4 MiB per slot per layer (2048 pos * 8 KV * 128 * 2B)

; Compile-time bounds of the ACT_FFN_GU scratch.
; Split-K GEMM partials: 2^log2 parts of F32 [MG_PF_CHUNK, MG_D_MODEL] (13 MiB each), so
; log2 <= 2 (4 parts, 52 MiB) fits and 3 (104 MiB) does not.
%if ((MG_PF_CHUNK * MG_D_MODEL * 4) << MG_O_LOG2_KSPLIT) > ACT_FFN_GU_BYTES
%fatal "MG_O_LOG2_KSPLIT must be <= 2: its split-K partials must fit in ACT_FFN_GU"
%endif
%if ((MG_PF_CHUNK * MG_D_MODEL * 4) << MG_DOWN_LOG2_KSPLIT) > ACT_FFN_GU_BYTES
%fatal "MG_DOWN_LOG2_KSPLIT must be <= 2: its split-K partials must fit in ACT_FFN_GU"
%endif
; Per-row Split-KV decode attention (dispatch_dec_attn; not used by -DGFX1151 builds):
; O partials = n_splits * rows * 2 KV heads * 8 KiB at ACT_FFN_GU, ml partials = n_splits * rows
; * 256 B at ACT_FFN_GU + MG_DEC_ML_OFF. Worst case: n_splits = every chunk of [0, MG_MAX_SEQ)
; (a global layer at the last position); rows = one per decoding slot (CB, capped at DF_MAX_B),
; DF_B (solo DFlash-2 verify), MG_DF_BATCH_MAX_B (batched DFlash-2 verify) or MG_MAX_B (--tf blocks).
%assign MG_DF_BATCH_MAX_B   DF_MAX_B
%ifndef GFX1151
%assign MG_DEC_MAX_SPLITS   (((MG_MAX_SEQ - 1) >> MG_DEC_LOG2_CHUNK) + 1)
%assign MG_DEC_ROW_CAP      (MG_DEC_ML_OFF / (MG_DEC_MAX_SPLITS * 2 * 8192))
%if MG_DEC_ROW_CAP < MG_DF_BATCH_MAX_B
%assign MG_DF_BATCH_MAX_B   MG_DEC_ROW_CAP
%endif
%assign MG_DEC_MAX_ROWS     MG_MAX_B
%if DF_B > MG_DEC_MAX_ROWS
%assign MG_DEC_MAX_ROWS     DF_B
%endif
%if MG_MAX_SLOTS > MG_DEC_MAX_ROWS
%assign MG_DEC_MAX_ROWS     MG_MAX_SLOTS
%endif
%if MG_DF_BATCH_MAX_B > MG_DEC_MAX_ROWS
%assign MG_DEC_MAX_ROWS     MG_DF_BATCH_MAX_B
%endif
%if MG_DEC_MAX_ROWS > DF_MAX_B
%assign MG_DEC_MAX_ROWS     DF_MAX_B
%endif
%if MG_DEC_MAX_SPLITS * MG_DEC_MAX_ROWS * 2 * 8192 > MG_DEC_ML_OFF
%fatal "Split-KV decode O partials do not fit below MG_DEC_ML_OFF: raise MG_DEC_LOG2_CHUNK"
%endif
%if MG_DEC_ML_OFF + MG_DEC_MAX_SPLITS * MG_DEC_MAX_ROWS * 256 > ACT_FFN_GU_BYTES
%fatal "Split-KV decode ml partials do not fit in ACT_FFN_GU: raise MG_DEC_LOG2_CHUNK"
%endif
%else
%if (32 * MG_DF_BATCH_MAX_B * 16384) > 0x4000000
%fatal "GFX1151 Split-KV O partials exceed 64 MiB ml_part base"
%endif
%if (0x4000000 + 32 * MG_DF_BATCH_MAX_B * 256) > ACT_FFN_GU_BYTES
%fatal "GFX1151 Split-KV ml partials exceed ACT_FFN_GU_BYTES"
%endif
%endif

struc DFLayer
    .attn_norm:         resq 1      ; F32 [6656]
    .attn_conv_base:    resq 1      ; F32 [6656, 2, 2]
    .attn_conv_proj:    resq 1      ; BF16 [1664, 6656]
    .attn_q:            resq 1      ; Q4_K [4096, 6656]
    .attn_k:            resq 1      ; Q4_K [1024, 6656]
    .attn_v:            resq 1      ; Q4_K [1024, 6656]
    .attn_q_norm:       resq 1      ; F32 [128]
    .attn_k_norm:       resq 1      ; F32 [128]
    .attn_o:            resq 1      ; Q4_K [6656, 4096]
    .ffn_norm:          resq 1      ; F32 [6656]
    .ffn_conv_base:     resq 1      ; F32 [6656, 2, 2]
    .ffn_conv_proj:     resq 1      ; BF16 [1664, 6656]
    .ffn_gu:            resq 1      ; Q4_K [39936, 6656] (gate+up contiguous)
    .ffn_down:          resq 1      ; Q4_K [6656, 19968]
    .k_cache:           resq 1      ; F16 [MG_MAX_SLOTS, 2048, 8, 128]
    .v_cache:           resq 1      ; F16 [MG_MAX_SLOTS, 2048, 8, 128]
endstruc

; Host-coherent exchange offsets inside g_arena (1 MiB GTT_COHERENT)
%define ARENA_OUT_IDS       0x0000          ; U32 [512] argmax token ids (2048 B)
%define ARENA_OUT_VALS      0x0800          ; F32 [512] argmax logit values (2048 B)
%define ARENA_ROW_META      0x1000          ; {u32 pos, u32 slot}[512] (4096 B)
%define ARENA_LM_ROW_IDX    0x2000          ; u32 [512] active row indices (2048 B)
%define ARENA_TOK_IDS       0x2800          ; U32 [512] token ids for GPU k_embed_q4k (2048 B)
%define ARENA_DF_UNARY      0x3000          ; F32 [64, 16] top-k unary logits (4096 B)
%define ARENA_DF_CAND       0x4000          ; U32 [64, 16] top-k token ids (4096 B)
%define ARENA_DF_GATES      0x5000          ; F32 [64, 256] selector gates (65536 B)
%define ARENA_SAMP_META     0x18000         ; {f32 max, u32 argmax, u32 cnt, u32 0}[64] (1024 B)
%define ARENA_SAMP_VAL      0x19000         ; F32 [64, 512] exact top candidates (131072 B)
%define ARENA_SAMP_IDX      0x39000         ; U32 [64, 512] exact top candidate ids (131072 B)
%define ARENA_KA_BASE       0x60000         ; kernarg ring starts at +384 KiB (up to 2 MiB)
%define SAMP_MAX_CAND       512
