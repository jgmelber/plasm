// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/dsv41_consts.h
 * DeepSeek-V4.1-Flash C99 Constants — Lockstep Mirror of dsv41_consts.inc
 *
 * Verified mechanically against both dsv41_consts.inc and ref/config.json.
 * ============================================================================ */

#ifndef DSV41_CONSTS_H
#define DSV41_CONSTS_H

#include <stdint.h>

/* --- Core Text Decoder Geometry --- */
#define DSV41_VOCAB                     129280
#define DSV41_HIDDEN                    5120
#define DSV41_MOE_INTER                 2304
#define DSV41_N_LAYER                   40
#define DSV41_N_MTP_LAYER               3
#define DSV41_TOTAL_LAYERS              43

/* --- Attention Geometry --- */
#define DSV41_N_HEAD                    64
#define DSV41_N_KV_HEAD                 1
#define DSV41_HEAD_DIM                  512
#define DSV41_QK_ROPE_DIM               64
#define DSV41_Q_LORA_RANK               1280
#define DSV41_O_LORA_RANK               1024
#define DSV41_O_GROUPS                  8
#define DSV41_O_GROUP_HEADS             8
#define DSV41_O_GROUP_IN_DIM            4096
#define DSV41_O_A_OUT_DIM               8192
#define DSV41_Q_B_OUT_DIM               32768
#define DSV41_SLIDING_WINDOW            128

/* --- RoPE & Context Geometry --- */
#define DSV41_MAX_POS                   1048576
#define DSV41_ORIG_MAX_POS              65536
#define DSV41_ROPE_THETA                10000
#define DSV41_COMPRESS_ROPE_THETA       160000
#define DSV41_YARN_FACTOR               16
#define DSV41_YARN_BETA_FAST            32
#define DSV41_YARN_BETA_SLOW            1

/* --- Special Token IDs --- */
#define DSV41_BOS_ID                    0
#define DSV41_EOS_ID                    1
#define DSV41_PAD_ID                    2
#define DSV41_DSPARK_NOISE_ID           128799
#define DSV41_IMAGE_TOKEN_ID            129264

/* --- MoE Geometry --- */
#define DSV41_N_ROUTED_EXPERTS          384
#define DSV41_N_SHARED_EXPERTS          1
#define DSV41_TOPK_EXPERTS              6

/* --- mHC (Manifold Hyper-Connections) Geometry --- */
#define DSV41_HC_MULT                   4
#define DSV41_HC_SINKHORN_ITERS         20
#define DSV41_HC_FN_IN                  20480
#define DSV41_HC_MIX_DIM                24
#define DSV41_HC_SCALE_DIM              3

/* --- Sparse Indexer & Candidate Selector Geometry --- */
#define DSV41_INDEX_N_HEADS             32
#define DSV41_INDEX_HEAD_DIM            128
#define DSV41_INDEX_WQB_OUT             4096
#define DSV41_INDEX_TOPK                512
#define DSV41_CAND_SOURCE_LAYER         20
#define DSV41_CAND_TOPK_BLOCKS          2048
#define DSV41_CAND_BLOCK_SIZE           8
#define DSV41_CAND_MAX_TOKS             16384

/* --- Engram (Pinned Host Memory) Geometry --- */
#define DSV41_ENGRAM_LAYER_0            1
#define DSV41_ENGRAM_LAYER_1            14
#define DSV41_ENGRAM_NUM_EMB_L1         384006168ULL
#define DSV41_ENGRAM_NUM_EMB_L14        384016682ULL
#define DSV41_ENGRAM_MAX_NGRAM          4
#define DSV41_ENGRAM_N_WIDTHS           3
#define DSV41_ENGRAM_VOCAB_SIZE         16000000
#define DSV41_ENGRAM_N_HEADS            8
#define DSV41_ENGRAM_HEAD_DIM           256
#define DSV41_ENGRAM_LOOKUPS            24
#define DSV41_ENGRAM_WKV_IN             6144
#define DSV41_ENGRAM_WKV_OUT            25600
#define DSV41_ENGRAM_PAD_ID             2
#define DSV41_ENGRAM_COMP_VOCAB         99092

/* --- DSpark (MTP Draft Layers L40..L42 / mtp.0..2) Geometry --- */
#define DSV41_DSPARK_BLOCK_SIZE         5
#define DSV41_DSPARK_VERIFY_ROWS        6
#define DSV41_DSPARK_TARGET_L0          37
#define DSV41_DSPARK_TARGET_L1          38
#define DSV41_DSPARK_TARGET_L2          39
#define DSV41_DSPARK_MARKOV_RANK        256
#define DSV41_DSPARK_N_EXPERTS          128
#define DSV41_DSPARK_TOPK               3
#define DSV41_DSPARK_MAIN_PROJ_IN       15360
#define DSV41_DSPARK_CONF_IN            5376

/* --- Layer Type IDs --- */
#define DSV41_LTYPE_WINDOW              0
#define DSV41_LTYPE_FULL                1
#define DSV41_LTYPE_REINDEX             2
#define DSV41_LTYPE_REUSE               3
#define DSV41_LTYPE_DRAFT               4

/* --- 64-bit Layer Bitmasks (Backbone L0..L39 + DSpark L40..L42) --- */
#define DSV41_MASK_WINDOW               0x0000000000000003ULL
#define DSV41_MASK_KV_OWNER             0x0000000000104104ULL
#define DSV41_MASK_KV_OWNER_R2          0x0000000000004104ULL
#define DSV41_MASK_KV_OWNER_R1          0x0000000000100000ULL
#define DSV41_MASK_REINDEX              0x0000001111000000ULL
#define DSV41_MASK_INDEX_SOURCE         0x0000001111104104ULL
#define DSV41_MASK_REUSE                0x000000EEEEEFBEF8ULL
#define DSV41_MASK_RATIO2               0x00000000000FFFFCULL
#define DSV41_MASK_RATIO1               0x000000FFFFF00000ULL
#define DSV41_MASK_ENGRAM               0x0000000000004002ULL
#define DSV41_MASK_DSPARK_TARGET        0x000000E000000000ULL
#define DSV41_MASK_DRAFT                0x0000070000000000ULL

/* --- Quantization Block Sizes & Format IDs --- */
#define DSV41_FP8_BLOCK_M               32
#define DSV41_FP8_BLOCK_K               32
#define DSV41_FP4_BLOCK_K               32
#define DSV41_KV_WIN_FP8_BLOCK          32
#define DSV41_KV_MAIN_FP4_BLOCK         16
#define DSV41_KV_IDX_FP4_BLOCK          32

#define DSV41_WMMA_FP4_K_TILE           128
#define DSV41_WMMA_FP4_N_TILE           16
#define DSV41_TDM_ROWS_PER_WAVE         32

/* --- KV Cache Geometry (FP4/FP4 PAGE + MXFP8 SWA STATE) --- */
#define DSV41_KV_BLOCK_SIZE             128
#define DSV41_SWA_RING_SLOTS            133
#define DSV41_KV_WIN_ROW_BYTES          528
#define DSV41_KV_MAIN_FP4_ROW_BYTES     288
#define DSV41_KV_IDX_FP4_ROW_BYTES      68
#define DSV41_KV_MAIN_FP4_BPT           720
#define DSV41_KV_IDX_FP4_BPT            170
#define DSV41_KV_PAGE_FP4_BPT           890
#define DSV41_KV_PAGE16_FP4_BYTES       14240
#define DSV41_KV_PAGE128_FP4_BYTES      113920
#define DSV41_KV_PAGE128_MAIN_ROWS      320
#define DSV41_KV_PAGE128_IDX_ROWS       320
#define DSV41_SWA_RING_BYTES            3019632
#define DSV41_SWA_ENGRAM_CURSOR_BYTES   32
#define DSV41_SWA_IMAGE_BYTES           3019664
#define DSV41_SWA_COMP_RING_BYTES       57344
#define DSV41_SWA_LIVE_STATE_BYTES      3134720

/* --- Parallelism: TP4 & EP4+DPA Shard Dimensions --- */
#define DSV41_TP4_SIZE                  4
#define DSV41_EP4_SIZE                  4

#define DSV41_TP4_VOCAB                 32320
#define DSV41_TP4_N_HEAD                16
#define DSV41_TP4_Q_B_OUT               8192
#define DSV41_TP4_O_GROUPS              2
#define DSV41_TP4_O_A_OUT               2048
#define DSV41_TP4_O_B_IN                2048
#define DSV41_TP4_SHARED_INTER          576
#define DSV41_TP4_MOE_INTER             576
#define DSV41_TP4_MOE_INTER_PAD128      640
#define DSV41_TP4_ENGRAM_L1_ROWS        96001542ULL
#define DSV41_TP4_ENGRAM_L14_ROWS_CEIL  96004171ULL
#define DSV41_TP4_ENGRAM_L14_ROWS_LAST  96004169ULL

#define DSV41_EP4_N_HEAD                64
#define DSV41_EP4_BACKBONE_EXPERTS      96
#define DSV41_EP4_DSPARK_EXPERTS        32
#define DSV41_EP4_MOE_INTER             2304

/* --- Exact Routed Expert MXFP4 Byte Sizes (per single expert) --- */
#define DSV41_EXP_FULL_W13_W_BYTES      5898240ULL
#define DSV41_EXP_FULL_W13_S_BYTES      368640ULL
#define DSV41_EXP_FULL_W2_W_BYTES       5898240ULL
#define DSV41_EXP_FULL_W2_S_BYTES       368640ULL
#define DSV41_EXP_FULL_TOTAL_BYTES      18800640ULL

#define DSV41_EXP_TP4_W13_W_BYTES       1474560ULL
#define DSV41_EXP_TP4_W13_S_BYTES       92160ULL
#define DSV41_EXP_TP4_W2_RAW_W_BYTES    1474560ULL
#define DSV41_EXP_TP4_W2_RAW_S_BYTES    92160ULL
#define DSV41_EXP_TP4_W2_PAD_W_BYTES    1638400ULL
#define DSV41_EXP_TP4_W2_PAD_S_BYTES    102400ULL

/* --- Exact IEEE-754 F32 Constants --- */
#define DSV41_RMS_NORM_EPS_F32          0x1E3CE508U
#define DSV41_HC_EPS_F32                0x358637BDU
#define DSV41_SWIGLU_LIMIT_F32          0x41200000U
#define DSV41_SWIGLU_NEG_LIMIT_F32      0xC1200000U
#define DSV41_ROUTED_SCALE_F32          0x3FC00000U
#define DSV41_LOG2E_F32                 0x3FB8AA3BU

/* --- Checkpoint Inventory Reference --- */
#define DSV41_CKPT_N_SHARDS             48
#define DSV41_CKPT_N_TENSORS            96085
#define DSV41_CKPT_TOTAL_BYTES          510286023000ULL

/* --- Per-layer weight record (matches NASM struc Dsv41Layer, 512 bytes) --- */
typedef struct Dsv41Layer {
    uint64_t hc_attn_fn;
    uint64_t hc_attn_base;
    uint64_t hc_attn_scale;
    uint64_t hc_ffn_fn;
    uint64_t hc_ffn_base;
    uint64_t hc_ffn_scale;

    uint64_t attn_norm;
    uint64_t ffn_norm;
    uint64_t q_norm;
    uint64_t kv_norm;

    uint64_t wq_a_w;
    uint64_t wq_a_s;
    uint64_t wq_b_w;
    uint64_t wq_b_s;
    uint64_t wkv_w;
    uint64_t wkv_s;
    uint64_t wo_a_w;
    uint64_t wo_a_s;
    uint64_t wo_b_w;
    uint64_t wo_b_s;
    uint64_t attn_sink;

    uint64_t comp_norm;
    uint64_t comp_wkv;
    uint64_t comp_wgate;

    uint64_t idx_wk;
    uint64_t idx_k_norm;
    uint64_t idx_wqb_w;
    uint64_t idx_wqb_s;
    uint64_t idx_weights_proj;

    uint64_t engram_embed_w_host;
    uint64_t engram_embed_s_host;
    uint64_t engram_wkv_w;
    uint64_t engram_wkv_s;
    uint64_t engram_q_weight;
    uint64_t engram_k_weight;

    uint64_t gate_w;
    uint64_t gate_bias;

    uint64_t sh_w1_w;
    uint64_t sh_w1_s;
    uint64_t sh_w2_w;
    uint64_t sh_w2_s;
    uint64_t sh_w3_w;
    uint64_t sh_w3_s;

    uint64_t exp_w1_w;
    uint64_t exp_w1_s;
    uint64_t exp_w2_w;
    uint64_t exp_w2_s;
    uint64_t exp_w3_w;
    uint64_t exp_w3_s;

    uint32_t layer_type;
    uint32_t compress_ratio;
    int32_t  kv_owner_layer;
    int32_t  idx_source_layer;
    uint32_t has_engram;
    uint32_t n_local_experts;
    uint32_t exp_inter_local;
    uint32_t exp_inter_padded;

    uint8_t  _pad[88];
} Dsv41Layer;

typedef char dsv41_layer_size_check_t[(sizeof(Dsv41Layer) == 512) ? 1 : -1];

#endif /* DSV41_CONSTS_H */
