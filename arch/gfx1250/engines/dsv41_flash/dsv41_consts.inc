; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/dsv41_consts.inc
; DeepSeek-V4.1-Flash Constants, Layer Masks, KV Geometry & Weight ABI
;
; Mechanically verified against DeepSeek-V4.1-Flash/config.json & all 48
; safetensors shards (96,085 tensors, 510,286,023,000 bytes):
;   - Architecture: DeepseekV41ForCausalLM (deepseek_v41_text + vision)
;   - 40 backbone layers (L0..L39) + 3 DSpark MTP draft layers (L40..L42)
;   - hidden_size = 5120, vocab_size = 129280, max_pos = 1048576 (YaRN 16x)
;   - mHC (Manifold Hyper-Connections): hc_mult = 4, sinkhorn_iters = 20
;   - Attention: 64 Q heads, 1 KV latent head, head_dim = 512, qk_rope = 64,
;     q_lora_rank = 1280, o_lora_rank = 1024, o_groups = 8, SWA window = 128
;   - 4 Layer Types (40 backbone + 3 draft):
;       * Type A (WINDOW):  L0, L1 (compress_ratio=0, SWA-only)
;       * Type B (FULL):    L2, L8, L14 (ratio=2 KV+idx owner), L20 (ratio=1)
;       * Type C (REINDEX): L24, L28, L32, L36 (ratio=1 fresh top-512 index)
;       * Type D (REUSE):   L3..7,9..13,15..19 (r=2) & L21..23,..37..39 (r=1)
;       * Draft (DSpark):   L40..42 (mtp.0..2, SWA-only over 133+5 slots)
;   - Engram (pinned host memory): L1 (384,006,168 rows) & L14 (384,016,682)
;   - MoE: 384 routed FP4 experts (top-6, inter=2304) + 1 shared FP8 expert;
;     DSpark: 128 routed FP4 experts (top-3, inter=2304) + 1 shared FP8 expert
;   - Quantization: dense FP8 E4M3 (32x32 UE8M0), routed FP4 E2M1 (1x32 UE8M0)
;   - Paged KV (FP4/FP4): block_size=128, 890 B/tok (113,920 B/page128),
;     SWA ring = 133 slots * 43 layers * 528 B = 3,019,632 B
;   - Assembles cleanly under both NASM 2.16.03 and NASM 3.01 (-Wall -Werror)
; ============================================================================

; --- Core Text Decoder Geometry ---
%define DSV41_VOCAB                     129280
%define DSV41_HIDDEN                    5120
%define DSV41_MOE_INTER                 2304
%define DSV41_N_LAYER                   40
%define DSV41_N_MTP_LAYER               3
%define DSV41_TOTAL_LAYERS              43              ; 40 backbone + 3 DSpark

; --- Attention Geometry ---
%define DSV41_N_HEAD                    64
%define DSV41_N_KV_HEAD                 1
%define DSV41_HEAD_DIM                  512
%define DSV41_QK_ROPE_DIM               64
%define DSV41_Q_LORA_RANK               1280
%define DSV41_O_LORA_RANK               1024
%define DSV41_O_GROUPS                  8
%define DSV41_O_GROUP_HEADS             8               ; 64 / 8
%define DSV41_O_GROUP_IN_DIM            4096            ; 8 * 512
%define DSV41_O_A_OUT_DIM               8192            ; 8 * 1024
%define DSV41_Q_B_OUT_DIM               32768           ; 64 * 512
%define DSV41_SLIDING_WINDOW            128

; --- RoPE & Context Geometry ---
%define DSV41_MAX_POS                   1048576
%define DSV41_ORIG_MAX_POS              65536
%define DSV41_ROPE_THETA                10000
%define DSV41_COMPRESS_ROPE_THETA       160000
%define DSV41_YARN_FACTOR               16
%define DSV41_YARN_BETA_FAST            32
%define DSV41_YARN_BETA_SLOW            1

; --- Special Token IDs ---
%define DSV41_BOS_ID                    0
%define DSV41_EOS_ID                    1
%define DSV41_PAD_ID                    2
%define DSV41_DSPARK_NOISE_ID           128799
%define DSV41_IMAGE_TOKEN_ID            129264

; --- MoE Geometry ---
%define DSV41_N_ROUTED_EXPERTS          384
%define DSV41_N_SHARED_EXPERTS          1
%define DSV41_TOPK_EXPERTS              6

; --- mHC (Manifold Hyper-Connections) Geometry ---
%define DSV41_HC_MULT                   4
%define DSV41_HC_SINKHORN_ITERS         20
%define DSV41_HC_FN_IN                  20480           ; 4 * 5120
%define DSV41_HC_MIX_DIM                24              ; 4 + 4 + 4*4
%define DSV41_HC_SCALE_DIM              3

; --- Sparse Indexer & Candidate Selector Geometry ---
%define DSV41_INDEX_N_HEADS             32
%define DSV41_INDEX_HEAD_DIM            128
%define DSV41_INDEX_WQB_OUT             4096            ; 32 * 128
%define DSV41_INDEX_TOPK                512
%define DSV41_CAND_SOURCE_LAYER         20
%define DSV41_CAND_TOPK_BLOCKS          2048
%define DSV41_CAND_BLOCK_SIZE           8
%define DSV41_CAND_MAX_TOKS             16384           ; 2048 * 8

; --- Engram (Pinned Host Memory) Geometry ---
%define DSV41_ENGRAM_LAYER_0            1
%define DSV41_ENGRAM_LAYER_1            14
%define DSV41_ENGRAM_NUM_EMB_L1         384006168
%define DSV41_ENGRAM_NUM_EMB_L14        384016682
%define DSV41_ENGRAM_MAX_NGRAM          4               ; 2-, 3-, 4-gram (3 widths)
%define DSV41_ENGRAM_N_WIDTHS           3
%define DSV41_ENGRAM_VOCAB_SIZE         16000000
%define DSV41_ENGRAM_N_HEADS            8
%define DSV41_ENGRAM_HEAD_DIM           256
%define DSV41_ENGRAM_LOOKUPS            24              ; 3 * 8
%define DSV41_ENGRAM_WKV_IN             6144            ; 24 * 256
%define DSV41_ENGRAM_WKV_OUT            25600           ; 5 * 5120
%define DSV41_ENGRAM_PAD_ID             2
%define DSV41_ENGRAM_COMP_VOCAB         99092

; --- DSpark (MTP Draft Layers L40..L42 / mtp.0..2) Geometry ---
%define DSV41_DSPARK_BLOCK_SIZE         5               ; 5 draft -> 6 verify rows
%define DSV41_DSPARK_VERIFY_ROWS        6               ; 1 + 5
%define DSV41_DSPARK_TARGET_L0          37
%define DSV41_DSPARK_TARGET_L1          38
%define DSV41_DSPARK_TARGET_L2          39
%define DSV41_DSPARK_MARKOV_RANK        256
%define DSV41_DSPARK_N_EXPERTS          128
%define DSV41_DSPARK_TOPK               3
%define DSV41_DSPARK_MAIN_PROJ_IN       15360           ; 3 * 5120
%define DSV41_DSPARK_CONF_IN            5376            ; 5120 + 256

; --- Layer Type IDs ---
%define DSV41_LTYPE_WINDOW              0               ; Type A: L0, L1 (SWA-only, ratio=0)
%define DSV41_LTYPE_FULL                1               ; Type B: L2, L8, L14, L20 (KV+idx owner)
%define DSV41_LTYPE_REINDEX             2               ; Type C: L24, L28, L32, L36 (idx-only)
%define DSV41_LTYPE_REUSE               3               ; Type D: 30 reuse layers
%define DSV41_LTYPE_DRAFT               4               ; DSpark: L40..L42 (mtp.0..2)

; --- 64-bit Layer Bitmasks (Backbone L0..L39 + DSpark L40..L42) ---
%define DSV41_MASK_WINDOW               0x0000000000000003  ; L0, L1 (2)
%define DSV41_MASK_KV_OWNER             0x0000000000104104  ; L2, L8, L14, L20 (4)
%define DSV41_MASK_KV_OWNER_R2          0x0000000000004104  ; L2, L8, L14 (3, has wgate)
%define DSV41_MASK_KV_OWNER_R1          0x0000000000100000  ; L20 (1, no wgate)
%define DSV41_MASK_REINDEX              0x0000001111000000  ; L24, L28, L32, L36 (4)
%define DSV41_MASK_INDEX_SOURCE         0x0000001111104104  ; KV_OWNER | REINDEX (8)
%define DSV41_MASK_REUSE                0x000000EEEEEFBEF8  ; 30 reuse layers
%define DSV41_MASK_RATIO2               0x00000000000FFFFC  ; L2..L19 (18)
%define DSV41_MASK_RATIO1               0x000000FFFFF00000  ; L20..L39 (20)
%define DSV41_MASK_ENGRAM               0x0000000000004002  ; L1, L14 (2)
%define DSV41_MASK_DSPARK_TARGET        0x000000E000000000  ; L37, L38, L39 (3)
%define DSV41_MASK_DRAFT                0x0000070000000000  ; L40, L41, L42 (3)

; --- Quantization Block Sizes & Format IDs ---
%define DSV41_FP8_BLOCK_M               32
%define DSV41_FP8_BLOCK_K               32
%define DSV41_FP4_BLOCK_K               32
%define DSV41_KV_WIN_FP8_BLOCK          32
%define DSV41_KV_MAIN_FP4_BLOCK         16              ; E4M3 group-16 scales
%define DSV41_KV_IDX_FP4_BLOCK          32              ; UE8M0 group-32 scales

%define DSV41_WMMA_FP4_K_TILE           128             ; v_wmma_scale_f32_16x16x128_f8f6f4
%define DSV41_WMMA_FP4_N_TILE           16
%define DSV41_TDM_ROWS_PER_WAVE         32

; --- KV Cache Geometry (FP4/FP4 PAGE + MXFP8 SWA STATE) ---
%define DSV41_KV_BLOCK_SIZE             128             ; 128 tokens/physical page
%define DSV41_SWA_RING_SLOTS            133             ; 128 + 5 speculative slots
%define DSV41_KV_WIN_ROW_BYTES          528             ; 512 FP8 + 16 UE8M0
%define DSV41_KV_MAIN_FP4_ROW_BYTES     288             ; 256 FP4 + 32 E4M3
%define DSV41_KV_IDX_FP4_ROW_BYTES      68              ; 64 FP4 + 4 UE8M0
%define DSV41_KV_MAIN_FP4_BPT           720             ; 2.5 * 288 B/tok
%define DSV41_KV_IDX_FP4_BPT            170             ; 2.5 * 68 B/tok
%define DSV41_KV_PAGE_FP4_BPT           890             ; 720 + 170 B/tok
%define DSV41_KV_PAGE16_FP4_BYTES       14240           ; 16 * 890 (40 rows each)
%define DSV41_KV_PAGE128_FP4_BYTES      113920          ; 128 * 890 (320 rows each)
%define DSV41_KV_PAGE128_MAIN_ROWS      320             ; 3*(128/2) + 128
%define DSV41_KV_PAGE128_IDX_ROWS       320
%define DSV41_SWA_RING_BYTES            3019632         ; 43 * 133 * 528
%define DSV41_SWA_ENGRAM_CURSOR_BYTES   32
%define DSV41_SWA_IMAGE_BYTES           3019664         ; 3019632 + 32
%define DSV41_SWA_COMP_RING_BYTES       57344           ; 4 * (2 + 5) * 512 * 4
%define DSV41_SWA_LIVE_STATE_BYTES      3134720         ; 256B-aligned live FP4 state

; --- Parallelism: TP4 & EP4+DPA Shard Dimensions ---
%define DSV41_TP4_SIZE                  4
%define DSV41_EP4_SIZE                  4

; TP4 per-rank dimensions
%define DSV41_TP4_VOCAB                 32320           ; 129280 / 4
%define DSV41_TP4_N_HEAD                16              ; 64 / 4
%define DSV41_TP4_Q_B_OUT               8192            ; 32768 / 4
%define DSV41_TP4_O_GROUPS              2               ; 8 / 4
%define DSV41_TP4_O_A_OUT               2048            ; 8192 / 4
%define DSV41_TP4_O_B_IN                2048            ; 8192 / 4
%define DSV41_TP4_SHARED_INTER          576             ; 2304 / 4
%define DSV41_TP4_MOE_INTER             576             ; 2304 / 4 (source slice)
%define DSV41_TP4_MOE_INTER_PAD128      640             ; ceil(576/128)*128 for WMMA w2
%define DSV41_TP4_ENGRAM_L1_ROWS        96001542        ; 384006168 / 4 (exact)
%define DSV41_TP4_ENGRAM_L14_ROWS_CEIL  96004171        ; ceil(384016682 / 4)
%define DSV41_TP4_ENGRAM_L14_ROWS_LAST  96004169        ; rank 3 tail rows

; EP4 + DP Attention (DEP4) per-rank dimensions
%define DSV41_EP4_N_HEAD                64              ; full attention per DP rank
%define DSV41_EP4_BACKBONE_EXPERTS      96              ; 384 / 4
%define DSV41_EP4_DSPARK_EXPERTS        32              ; 128 / 4
%define DSV41_EP4_MOE_INTER             2304            ; 18*128 = 9*256 (0 pad)

; --- Exact Routed Expert MXFP4 Byte Sizes (per single expert) ---
%define DSV41_EXP_FULL_W13_W_BYTES      5898240         ; 2304 * (5120 / 2)
%define DSV41_EXP_FULL_W13_S_BYTES      368640          ; 2304 * (5120 / 32)
%define DSV41_EXP_FULL_W2_W_BYTES       5898240         ; 5120 * (2304 / 2)
%define DSV41_EXP_FULL_W2_S_BYTES       368640          ; 5120 * (2304 / 32)
%define DSV41_EXP_FULL_TOTAL_BYTES      18800640        ; 3 * (5898240 + 368640)

%define DSV41_EXP_TP4_W13_W_BYTES       1474560         ; 576 * (5120 / 2)
%define DSV41_EXP_TP4_W13_S_BYTES       92160           ; 576 * (5120 / 32)
%define DSV41_EXP_TP4_W2_RAW_W_BYTES    1474560         ; 5120 * (576 / 2)
%define DSV41_EXP_TP4_W2_RAW_S_BYTES    92160           ; 5120 * (576 / 32)
%define DSV41_EXP_TP4_W2_PAD_W_BYTES    1638400         ; 5120 * (640 / 2)
%define DSV41_EXP_TP4_W2_PAD_S_BYTES    102400          ; 5120 * (640 / 32)

; --- Exact IEEE-754 F32 Constants ---
%define DSV41_RMS_NORM_EPS_F32          0x1E3CE508      ; 1e-20f
%define DSV41_HC_EPS_F32                0x358637BD      ; 1e-6f
%define DSV41_SWIGLU_LIMIT_F32          0x41200000      ; 10.0f
%define DSV41_SWIGLU_NEG_LIMIT_F32      0xC1200000      ; -10.0f
%define DSV41_ROUTED_SCALE_F32          0x3FC00000      ; 1.5f
%define DSV41_LOG2E_F32                 0x3FB8AA3B      ; log2(e)

; --- Checkpoint Inventory Reference ---
%define DSV41_CKPT_N_SHARDS             48
%define DSV41_CKPT_N_TENSORS            96085
%define DSV41_CKPT_TOTAL_BYTES          510286023000

; --- Per-layer weight record (per GPU, 512 bytes/layer, 64B aligned) ---
; Used uniformly for backbone layers 0..39 and DSpark draft layers 40..42.
struc Dsv41Layer
    ; mHC (Manifold Hyper-Connections, replicated F32)
    .hc_attn_fn:            resq 1      ; +0x000 F32 [24, 20480]
    .hc_attn_base:          resq 1      ; +0x008 F32 [24]
    .hc_attn_scale:         resq 1      ; +0x010 F32 [3]
    .hc_ffn_fn:             resq 1      ; +0x018 F32 [24, 20480]
    .hc_ffn_base:           resq 1      ; +0x020 F32 [24]
    .hc_ffn_scale:          resq 1      ; +0x028 F32 [3]

    ; Layer Norms (replicated BF16)
    .attn_norm:             resq 1      ; +0x030 BF16 [5120]
    .ffn_norm:              resq 1      ; +0x038 BF16 [5120]
    .q_norm:                resq 1      ; +0x040 BF16 [1280]
    .kv_norm:               resq 1      ; +0x048 BF16 [512]

    ; Attention Projections (FP8 E4M3 + 32x32 UE8M0 scales)
    .wq_a_w:                resq 1      ; +0x050 [1280, 5120] replicated
    .wq_a_s:                resq 1      ; +0x058 [40, 160]
    .wq_b_w:                resq 1      ; +0x060 [32768/tp, 1280] col-sharded
    .wq_b_s:                resq 1      ; +0x068 [1024/tp, 40]
    .wkv_w:                 resq 1      ; +0x070 [512, 5120] replicated
    .wkv_s:                 resq 1      ; +0x078 [16, 160]
    .wo_a_w:                resq 1      ; +0x080 [8192/tp, 4096] col-sharded
    .wo_a_s:                resq 1      ; +0x088 [256/tp, 128]
    .wo_b_w:                resq 1      ; +0x090 [5120, 8192/tp] row-sharded
    .wo_b_s:                resq 1      ; +0x098 [160, 256/tp]
    .attn_sink:             resq 1      ; +0x0A0 F32 [64/tp] col-sharded

    ; KV Compressor (Type B owners: L2, L8, L14, L20; wgate NULL on L20)
    .comp_norm:             resq 1      ; +0x0A8 BF16 [512]
    .comp_wkv:              resq 1      ; +0x0B0 BF16 [512, 5120]
    .comp_wgate:            resq 1      ; +0x0B8 BF16 [512, 5120] (L2,8,14 only)

    ; Sparse Indexer (Type B+C: L2,8,14,20,24,28,32,36; wk/k_norm Type B only)
    .idx_wk:                resq 1      ; +0x0C0 BF16 [128, 512]
    .idx_k_norm:            resq 1      ; +0x0C8 BF16 [128]
    .idx_wqb_w:             resq 1      ; +0x0D0 FP8  [4096, 1280]
    .idx_wqb_s:             resq 1      ; +0x0D8 E8M0 [128, 40]
    .idx_weights_proj:      resq 1      ; +0x0E0 BF16 [32, 5120]

    ; Engram (L1 & L14 only; embed tables in pinned host RAM!)
    .engram_embed_w_host:   resq 1      ; +0x0E8 HOST PINNED FP8 [rows/tp, 256]
    .engram_embed_s_host:   resq 1      ; +0x0F0 HOST PINNED E8M0 [rows/tp, 8]
    .engram_wkv_w:          resq 1      ; +0x0F8 HBM FP8  [25600, 6144]
    .engram_wkv_s:          resq 1      ; +0x100 HBM E8M0 [800, 192]
    .engram_q_weight:       resq 1      ; +0x108 HBM BF16 [4, 5120]
    .engram_k_weight:       resq 1      ; +0x110 HBM BF16 [4, 5120]

    ; MoE Router (replicated)
    .gate_w:                resq 1      ; +0x118 BF16 [384 or 128, 5120]
    .gate_bias:             resq 1      ; +0x120 F32  [384 or 128]

    ; Shared Expert (FP8 E4M3 + 32x32 UE8M0; TP4 sharded or DEP4 replicated)
    .sh_w1_w:               resq 1      ; +0x128 [2304/tp, 5120]
    .sh_w1_s:               resq 1      ; +0x130 [72/tp, 160]
    .sh_w2_w:               resq 1      ; +0x138 [5120, 2304/tp]
    .sh_w2_s:               resq 1      ; +0x140 [160, 72/tp]
    .sh_w3_w:               resq 1      ; +0x148 [2304/tp, 5120]
    .sh_w3_s:               resq 1      ; +0x150 [72/tp, 160]

    ; Routed Experts (contiguous MXFP4 [n_local_exp, ...])
    .exp_w1_w:              resq 1      ; +0x158 U8 [E_loc, N_loc, 2560]
    .exp_w1_s:              resq 1      ; +0x160 U8 [E_loc, N_loc, 160]
    .exp_w2_w:              resq 1      ; +0x168 U8 [E_loc, 5120, K_pad/2]
    .exp_w2_s:              resq 1      ; +0x170 U8 [E_loc, 5120, K_pad/32]
    .exp_w3_w:              resq 1      ; +0x178 U8 [E_loc, N_loc, 2560]
    .exp_w3_s:              resq 1      ; +0x180 U8 [E_loc, N_loc, 160]

    ; Layer Metadata (32 bytes)
    .layer_type:            resd 1      ; +0x188 DSV41_LTYPE_*
    .compress_ratio:        resd 1      ; +0x18C 0, 1, or 2
    .kv_owner_layer:        resd 1      ; +0x190 -1 or 2/8/14/20
    .idx_source_layer:      resd 1      ; +0x194 -1 or 2/8/14/20/24/28/32/36
    .has_engram:            resd 1      ; +0x198 1 on L1 & L14, else 0
    .n_local_experts:       resd 1      ; +0x19C TP4: 384/128; EP4: 96/32
    .exp_inter_local:       resd 1      ; +0x1A0 TP4: 576; EP4: 2304
    .exp_inter_padded:      resd 1      ; +0x1A4 TP4: 640; EP4: 2304

    ; Pad to 512 bytes (0x200)
    ._pad:                  resb 88     ; +0x1A8..+0x1FF
endstruc
