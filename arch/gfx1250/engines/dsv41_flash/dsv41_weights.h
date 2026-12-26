// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/dsv41_weights.h
 * DeepSeek-V4.1-Flash Safetensors Index/Header Parser, TP4/EP4+DPA Shard Plan,
 * and MXFP4 Expert Repacker (CPU-only C99, zero GPU/KFD/HIP dependencies).
 * ============================================================================ */

#ifndef DSV41_WEIGHTS_H
#define DSV41_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "dsv41_consts.h"

/* Validate that an OCP UE8M0 scale buffer contains zero 0xFF (NaN) bytes
 * (e.g. Engram host-pinned embed.scale or FP8/FP4 block scales at table load time).
 * Returns 0 if clean, -EINVAL if scales == NULL or any byte == 0xFF.
 * In _ex, if out_first_bad_idx != NULL: set to SIZE_MAX when clean (or NULL),
 * or set to the first offending byte index [0..n-1] when 0xFF is found. */
int dsv41_validate_no_nan_e8m0_ex(const uint8_t *scales,
                                  size_t         n,
                                  size_t        *out_first_bad_idx);

int dsv41_validate_no_nan_e8m0(const uint8_t *scales, size_t n);

#ifdef __cplusplus
extern "C" {
#endif

/* --- Safetensors element data types --- */
typedef enum dsv41_dtype {
    DSV41_DTYPE_UNKNOWN = 0,
    DSV41_DTYPE_BF16    = 1,   /* 2 bytes */
    DSV41_DTYPE_F32     = 2,   /* 4 bytes */
    DSV41_DTYPE_F16     = 3,   /* 2 bytes */
    DSV41_DTYPE_I8      = 4,   /* 1 byte (DeepSeek-V4.1-Flash packed 2xE2M1 FP4) */
    DSV41_DTYPE_U8      = 5,   /* 1 byte (Muse Spark packed 2xE2M1 FP4 / raw u8) */
    DSV41_DTYPE_F8_E4M3 = 6,   /* 1 byte (OCP FP8 E4M3FN) */
    DSV41_DTYPE_F8_E8M0 = 7    /* 1 byte (OCP UE8M0 power-of-2 block scale) */
} dsv41_dtype_t;

/* --- Sharding policy (covers 100% of 96,085 tensors) --- */
typedef enum dsv41_shard_policy {
    SHARD_UNKNOWN     = 0,
    SHARD_COL         = 1,     /* Split dim 0 across 4 ranks */
    SHARD_ROW         = 2,     /* Split dim 1 across 4 ranks */
    SHARD_EXPERT_COL  = 3,     /* Routed expert w1/w3: TP4 dim0 (576/rank) or EP4 (96/32 exp/rank) */
    SHARD_EXPERT_ROW  = 4,     /* Routed expert w2: TP4 dim1 (576->640/rank) or EP4 (96/32 exp/rank) */
    SHARD_REPLICATED  = 5,     /* Full replica on all 4 ranks */
    SHARD_SKIP_VISION = 6      /* Vision, aligner, image_*, and bias_vl (skipped for text-only serving) */
} dsv41_shard_policy_t;

/* --- Memory placement tier --- */
typedef enum dsv41_mem_tier {
    MEM_NONE        = 0,       /* Skipped (vision-only) */
    MEM_GPU_HBM     = 1,       /* Resident device HBM4 */
    MEM_HOST_PINNED = 2        /* Page-locked host DRAM (Engram tables, UVA/mlock) */
} dsv41_mem_tier_t;

/* --- Parallelism plan mode --- */
typedef enum dsv41_parallel_mode {
    DSV41_MODE_TP4     = 0,    /* 4-way TP across attn/vocab/shared/routed (c1..c16) */
    DSV41_MODE_EP4_DPA = 1     /* 4-way EP routed + DP replicated attn/vocab/shared (c32..c512) */
} dsv41_parallel_mode_t;

/* --- Tensor functional category --- */
typedef enum dsv41_tensor_kind {
    DSV41_TK_UNKNOWN = 0,
    /* Global text */
    DSV41_TK_EMBED,
    DSV41_TK_HEAD,
    DSV41_TK_FINAL_NORM,
    /* Layer mHC & norms */
    DSV41_TK_HC_ATTN_FN,
    DSV41_TK_HC_ATTN_BASE,
    DSV41_TK_HC_ATTN_SCALE,
    DSV41_TK_HC_FFN_FN,
    DSV41_TK_HC_FFN_BASE,
    DSV41_TK_HC_FFN_SCALE,
    DSV41_TK_ATTN_NORM,
    DSV41_TK_FFN_NORM,
    DSV41_TK_Q_NORM,
    DSV41_TK_KV_NORM,
    /* Attention projections & sink */
    DSV41_TK_WQ_A,
    DSV41_TK_WQ_B,
    DSV41_TK_WKV,
    DSV41_TK_WO_A,
    DSV41_TK_WO_B,
    DSV41_TK_ATTN_SINK,
    /* KV compressor (Type B: L2, L8, L14, L20) */
    DSV41_TK_COMP_NORM,
    DSV41_TK_COMP_WKV,
    DSV41_TK_COMP_WGATE,
    /* Sparse indexer (Type B+C: L2,8,14,20,24,28,32,36) */
    DSV41_TK_IDX_WK,
    DSV41_TK_IDX_K_NORM,
    DSV41_TK_IDX_WQB,
    DSV41_TK_IDX_WEIGHTS_PROJ,
    /* Engram (L1, L14) */
    DSV41_TK_ENGRAM_EMBED,
    DSV41_TK_ENGRAM_WKV,
    DSV41_TK_ENGRAM_Q_WEIGHT,
    DSV41_TK_ENGRAM_K_WEIGHT,
    /* MoE router, shared, routed */
    DSV41_TK_GATE_WEIGHT,
    DSV41_TK_GATE_BIAS,
    DSV41_TK_SHARED_W1,
    DSV41_TK_SHARED_W2,
    DSV41_TK_SHARED_W3,
    DSV41_TK_EXPERT_W1,
    DSV41_TK_EXPERT_W2,
    DSV41_TK_EXPERT_W3,
    /* DSpark MTP-specific (mtp.0 & mtp.2) */
    DSV41_TK_MTP_MAIN_NORM,
    DSV41_TK_MTP_MAIN_PROJ,
    DSV41_TK_MTP_NORM,
    DSV41_TK_MTP_CONF_PROJ,
    DSV41_TK_MTP_MARKOV_EMBED,
    DSV41_TK_MTP_MARKOV_HEAD,
    /* Vision-only (skipped for text-only serving) */
    DSV41_TK_VISION_BLOCK,
    DSV41_TK_VISION_NORM,
    DSV41_TK_VISION_PATCH,
    DSV41_TK_VISION_ALIGNER,
    DSV41_TK_VISION_IMAGE_TOK,
    DSV41_TK_VISION_GATE_BIAS_VL
} dsv41_tensor_kind_t;

/* --- MXFP4 scale layout modes ---
 * DSV41_MXFP4_SCALE_RAW:
 *   Row-major [N_out, K_out/32] uint8 UE8M0 [blk0, blk1, blk2, blk3].
 *   Matches exact Muse Spark VRAM layout (safetensors_muse.asm + k_cb_moe_*),
 *   where gfx1250 kernels execute V_PERM_B32(..., 0x03010200) in-register
 *   before v_wmma_scale_f32_16x16x128_f8f6f4.
 *
 * DSV41_MXFP4_SCALE_WMMA_PRESWAP:
 *   Row-major [N_out, K_out/32] uint8 UE8M0 with byte-1 <-> byte-2 pre-swapped
 *   per 4-byte K=128 group: [blk0, blk2, blk1, blk3].
 *   Directly feeds v_wmma_scale_f32_16x16x128_f8f6f4 without runtime V_PERM_B32.
 */
typedef enum dsv41_mxfp4_scale_layout {
    DSV41_MXFP4_SCALE_RAW          = 0,
    DSV41_MXFP4_SCALE_WMMA_PRESWAP = 1
} dsv41_mxfp4_scale_layout_t;

/* --- Per-rank slice descriptor for a single tensor --- */
typedef struct dsv41_rank_slice {
    uint8_t  present;          /* 1 if this rank stores a slice/replica of this tensor */
    int32_t  local_expert_idx; /* EP4: 0..95 or 0..31; TP4: global expert_idx; non-expert: -1 */
    uint64_t row_start;        /* dim 0 start element */
    uint64_t row_count;        /* dim 0 element count */
    uint64_t col_start;        /* dim 1 start element (0 for 1D tensors) */
    uint64_t col_count;        /* dim 1 source element count (1 for 1D tensors) */
    uint64_t col_padded;       /* dim 1 destination element count (e.g. TP4 w2 288->320 B, 18->20 S) */
    uint64_t src_bytes;        /* exact source byte count copied from checkpoint */
    uint64_t dst_bytes;        /* destination bytes after any WMMA K-padding */
} dsv41_rank_slice_t;

/* --- Plan record for one tensor from model.safetensors.index.json --- */
typedef struct dsv41_tensor_plan {
    char                 *name;
    char                 *shard_file;
    dsv41_tensor_kind_t   kind;
    dsv41_shard_policy_t  policy;
    dsv41_mem_tier_t      mem_tier;
    int32_t               layer_idx;     /* 0..39 backbone, 40..42 mtp.0..2, -1 global/vision */
    int32_t               expert_idx;    /* 0..383 (or 0..127 mtp), -1 if not routed expert */
    uint8_t               is_mtp;        /* 1 if mtp.<0..2>.* */
    uint8_t               is_scale;      /* 1 if *.scale */

    /* Expected schema (derived from tensor classification & config.json) */
    dsv41_dtype_t         expected_dtype;
    uint32_t              expected_ndim;
    uint64_t              expected_shape[4];
    uint64_t              expected_bytes;

    /* Verified real safetensors header metadata (filled by dsv41_verify_shard_headers) */
    uint8_t               header_verified;
    dsv41_dtype_t         hdr_dtype;
    uint32_t              hdr_ndim;
    uint64_t              hdr_shape[4];
    uint64_t              hdr_data_offset; /* relative to data section start */
    uint64_t              hdr_data_end;
    uint64_t              hdr_bytes;

    /* Per-rank slices (ranks 0..3) */
    dsv41_rank_slice_t    rank[DSV41_TP4_SIZE];
} dsv41_tensor_plan_t;

/* --- Aggregated category & per-rank accounting --- */
typedef struct dsv41_plan_summary {
    uint64_t total_tensors;
    uint64_t unknown_tensors;
    uint64_t duplicate_tensors;
    uint64_t metadata_total_size;
    uint64_t sum_expected_bytes;

    /* Counts by shard policy */
    uint64_t count_by_policy[7];
    uint64_t bytes_by_policy[7];

    /* Counts & source bytes by high-level bucket */
    uint64_t backbone_routed_count;
    uint64_t backbone_routed_bytes;
    uint64_t dspark_count;
    uint64_t dspark_routed_count;
    uint64_t dspark_total_bytes;
    uint64_t dspark_routed_bytes;
    uint64_t engram_table_count;
    uint64_t engram_table_bytes;
    uint64_t vision_skip_count;
    uint64_t vision_skip_bytes;

    /* Per-rank totals (ranks 0..3) */
    uint64_t rank_hbm_src_bytes[DSV41_TP4_SIZE];       /* source HBM bytes/rank */
    uint64_t rank_hbm_dst_bytes[DSV41_TP4_SIZE];       /* HBM bytes/rank incl. TP4 w2 K-pad */
    uint64_t rank_hbm_dspark_src_bytes[DSV41_TP4_SIZE];
    uint64_t rank_hbm_dspark_dst_bytes[DSV41_TP4_SIZE];
    uint64_t rank_host_engram_bytes[DSV41_TP4_SIZE];   /* pinned host RAM Engram/rank */
    uint64_t rank_tensor_count[DSV41_TP4_SIZE];
} dsv41_plan_summary_t;

/* --- Top-level index & shard plan container --- */
typedef struct dsv41_index {
    dsv41_parallel_mode_t  mode;
    size_t                 num_tensors;
    size_t                 cap_tensors;
    dsv41_tensor_plan_t   *tensors;
    char                  *str_arena;      /* contiguous string backing pool */
    size_t                 str_arena_used;
    size_t                 str_arena_cap;
    dsv41_plan_summary_t   summary;
} dsv41_index_t;

/* --- Standalone safetensors header entry (for zero-body header inspection) --- */
typedef struct dsv41_st_hdr_entry {
    char           name[192];
    dsv41_dtype_t  dtype;
    uint32_t       ndim;
    uint64_t       shape[4];
    uint64_t       off_start;
    uint64_t       off_end;
    uint8_t        has_dtype;
    uint8_t        has_shape;
    uint8_t        has_offsets;
    uint8_t        name_truncated;
} dsv41_st_hdr_entry_t;

typedef struct dsv41_st_hdr {
    uint64_t               header_len;
    uint64_t               data_section_offset; /* 8 + header_len */
    uint64_t               file_size;           /* total shard file size in bytes */
    size_t                 num_entries;
    dsv41_st_hdr_entry_t  *entries;
} dsv41_st_hdr_t;

/* --- Detailed verification counters for dsv41_verify_shard_headers_ex --- */
typedef struct dsv41_verify_stats {
    uint32_t shards_total;              /* unique shards referenced in index */
    uint32_t shards_present;            /* shard files present & header-parsed */
    uint32_t shards_missing;            /* shard files absent (-ENOENT, partial download) */
    uint32_t shards_corrupt;            /* shard files present but failed header parse */
    uint64_t verified_tensors;          /* tensors passing all checks uniquely in assigned shard */
    uint64_t missing_in_present_shards; /* expected tensors absent from a present shard */
    uint64_t wrong_shard_tensors;       /* tensors found in a different shard than index assigns */
    uint64_t duplicate_tensors;         /* duplicate tensor occurrences (within or across shards) */
    uint64_t extra_tensors;             /* unexpected tensors in shard header not in index */
    uint64_t schema_mismatches;         /* dtype, ndim, shape, byte-size, or data_offsets bounds errors */
    uint64_t mismatches;                /* total mismatch count (>0 causes non-zero return) */
} dsv41_verify_stats_t;

/* --- API Functions --- */

size_t      dsv41_dtype_elem_size(dsv41_dtype_t dt);
const char *dsv41_dtype_name(dsv41_dtype_t dt);
const char *dsv41_policy_name(dsv41_shard_policy_t p);
const char *dsv41_mem_tier_name(dsv41_mem_tier_t m);

/* Classify a single tensor name and compute expected dtype/shape/bytes & rank slices. */
int dsv41_classify_tensor(const char *name, dsv41_parallel_mode_t mode, dsv41_tensor_plan_t *out);

/* Parse model.safetensors.index.json and build the complete 4-rank shard plan.
 * Returns 0 on success, negative error code on failure. */
int dsv41_load_index(const char *index_path, dsv41_parallel_mode_t mode, dsv41_index_t *out);
void dsv41_free_index(dsv41_index_t *idx);

/* Parse only the JSON header of a .safetensors file (never reads tensor payload). */
int  dsv41_parse_safetensors_header(const char *shard_path, dsv41_st_hdr_t *out_hdr);
void dsv41_free_safetensors_header(dsv41_st_hdr_t *hdr);

/* Verify all available shard files in model_dir against the index plan.
 * Resets all per-tensor header_verified/hdr_* fields at the start of every pass.
 * For every present shard: validates shard filename assignment, uniqueness (no duplicates
 * within or across shards), dtype/ndim/shape/byte-size, data_offsets bounds within shard file,
 * rejects unexpected/extra tensors not in the index, and requires every tensor assigned to
 * that present shard in the index to appear in its header.
 * Absent shards (-ENOENT) are skipped cleanly in partial-download mode.
 * Returns 0 if 0 mismatches, <0 on mismatch or error. */
int dsv41_verify_shard_headers_ex(dsv41_index_t        *plan,
                                  const char           *model_dir,
                                  dsv41_verify_stats_t *out_stats);

int dsv41_verify_shard_headers(dsv41_index_t *plan,
                               const char    *model_dir,
                               uint32_t      *out_shards_found,
                               uint64_t      *out_tensors_verified,
                               uint64_t      *out_mismatches);

/* ============================================================================
 * MXFP4 Expert Repacker & Inverse Unpacker
 *
 * Source (DeepSeek-V4.1-Flash safetensors):
 *   w_src : [n_full, k_full / 2]  packed 2xE2M1 nibbles (low=even k, high=odd k)
 *   s_src : [n_full, k_full / 32] UE8M0 scales (1 byte per 32 K elements)
 *
 * Destination (Muse Spark / gfx1250 VRAM layout):
 *   w_dst : [n_len, k_pad / 2]    packed 2xE2M1 nibbles (zero-padded for k >= k_len)
 *   s_dst : [n_len, k_pad / 32]   UE8M0 scales (padded blocks set to 127 = 2^0;
 *                                 optional byte1<->byte2 swap per 4B K=128 group
 *                                 when scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP)
 *
 * Constraints:
 *   - k_full, k_off, k_len must be multiples of 32
 *   - k_pad >= k_len; if scale_layout == WMMA_PRESWAP, k_pad must be a multiple of 128
 *   - n_off + n_len <= n_full, k_off + k_len <= k_full
 * Returns 0 on success, negative error code on invalid arguments.
 * ============================================================================ */
int dsv41_repack_mxfp4_expert(const uint8_t             *w_src,
                              const uint8_t             *s_src,
                              uint32_t                   n_full,
                              uint32_t                   k_full,
                              uint32_t                   n_off,
                              uint32_t                   n_len,
                              uint32_t                   k_off,
                              uint32_t                   k_len,
                              uint32_t                   k_pad,
                              dsv41_mxfp4_scale_layout_t scale_layout,
                              uint8_t                   *w_dst,
                              uint8_t                   *s_dst);

/* Exact inverse of dsv41_repack_mxfp4_expert: unpacks the [n_len, k_len] slice
 * from repacked [n_len, k_pad] buffers back into [n_len, k_len/2] & [n_len, k_len/32]
 * in source safetensors layout (and optionally verifies pad region integrity). */
int dsv41_unpack_mxfp4_expert(const uint8_t             *w_repacked,
                              const uint8_t             *s_repacked,
                              uint32_t                   n_len,
                              uint32_t                   k_len,
                              uint32_t                   k_pad,
                              dsv41_mxfp4_scale_layout_t scale_layout,
                              uint8_t                   *w_out,
                              uint8_t                   *s_out,
                              bool                       verify_pad);

/* ============================================================================
 * Dense FP8 E4M3 WMMA Packer, Exact Inverse Unpacker & TP4 Size Calculator
 *
 * Consumed directly by gfx1250 dense FP8 GEMM, indexer, DSpark & Engram kernels:
 *   - k_dsv41_gemm_mxfp8_* (wqkv_a, wq_b, wo_a, wo_b, shared_gate_up, shared_down,
 *                           main_proj, draft_ctx_wkv, draft_ctx_wkv_stacked, engram_wkv)
 *   - k_dsv41_index_q / k_dsv41_index_iqw (iq_b)
 *
 * Source (row-major checkpoint FP8 E4M3 + 32x32 block UE8M0 scales):
 *   src_w : [N, K]         uint8_t FP8 E4M3FN  (N > 0, K > 0, N % 32 == 0, K % 32 == 0)
 *   src_s : [N/32, K/32]   uint8_t UE8M0       (0xFF NaN rejected with -EINVAL)
 *
 * Destination (gfx1250 16x16x128 WMMA operand order, Kp = ceil(K / 128) * 128):
 *   dst_w : [N/16][Kp/128][32 lanes][64 B]  (N * Kp bytes; cols k >= K zero-filled 0x00)
 *           lane = half * 16 + row;  dst_off = ((tile * (Kp/128) + step) * 32 + lane) * 64 + c * 16 + j
 *           for tile=0..N/16-1, row=0..15, step=0..Kp/128-1, c=0..3, half=0..1, j=0..15
 *           matching gen_gemm_case.py:pack_w byte-for-byte.
 *   dst_s : [N/32][Kp/32]  uint8_t UE8M0    (keeps K/32 real scales; appends (Kp-K)/32
 *           neutral 127 = 0x7F = 2^0 bytes per row, never 0xFF).
 * ============================================================================ */

typedef struct dsv41_dense_fp8_wmma_info {
    uint32_t n;              /* rows (multiple of 32) */
    uint32_t k;              /* source cols (multiple of 32) */
    uint32_t k_pad;          /* padded cols = ((k + 127) / 128) * 128 */
    uint32_t n_tiles;        /* n / 16 */
    uint32_t k_steps;        /* k_pad / 128 */
    uint32_t scale_rows;     /* n / 32 */
    uint32_t scale_cols_src; /* k / 32 */
    uint32_t scale_cols_pad; /* k_pad / 32 */
    uint64_t src_w_bytes;    /* n * k */
    uint64_t src_s_bytes;    /* (n / 32) * (k / 32) */
    uint64_t dst_w_bytes;    /* n * k_pad == n_tiles * k_steps * 32 * 64 */
    uint64_t dst_s_bytes;    /* (n / 32) * (k_pad / 32) */
} dsv41_dense_fp8_wmma_info_t;

typedef enum dsv41_tp4_dense_gemm {
    DSV41_TP4_GEMM_WQKV_A                = 0,  /* [1792, 5120]       G=1 (wq_a 1280 + wkv 512, replicated) */
    DSV41_TP4_GEMM_WQ_B                  = 1,  /* [8192, 1280]       G=1 (TP4 col-sharded) */
    DSV41_TP4_GEMM_WO_A                  = 2,  /* [2, 1024, 4096]    G=2 (TP4 col-sharded, 2 groups/rank) */
    DSV41_TP4_GEMM_WO_B                  = 3,  /* [5120, 2048]       G=1 (TP4 row-sharded) */
    DSV41_TP4_GEMM_IQ_B                  = 4,  /* [4096, 1280]       G=1 (indexer.wq_b, replicated) */
    DSV41_TP4_GEMM_SHARED_GATE_UP        = 5,  /* [1152, 5120]       G=1 (TP4 col-sharded w1 576 + w3 576) */
    DSV41_TP4_GEMM_SHARED_DOWN           = 6,  /* [5120, 576 -> 640] G=1 (TP4 row-sharded, K-pad 576->640) */
    DSV41_TP4_GEMM_DRAFT_MAIN_PROJ       = 7,  /* [5120, 15360]      G=1 (mtp.0.main_proj, replicated) */
    DSV41_TP4_GEMM_DRAFT_CTX_WKV         = 8,  /* [512, 5120]        G=1 (mtp.l.attn.wkv single layer, replicated) */
    DSV41_TP4_GEMM_DRAFT_CTX_WKV_STACKED = 9,  /* [1536, 5120]       G=1 (3x stacked mtp.0..2.attn.wkv, replicated) */
    DSV41_TP4_GEMM_ENGRAM_WKV            = 10, /* [25600, 6144]      G=1 (layers.{1,14}.engram.wkv, replicated) */
    DSV41_TP4_GEMM_COMPRESSOR_R2         = 11, /* [2, 512, 5120]     G=2 (L2,8,14 compressor wkv+wgate, replicated) */
    DSV41_TP4_GEMM_COMPRESSOR_R1         = 12, /* [512, 5120]        G=1 (L20 compressor wkv, replicated) */
    DSV41_TP4_GEMM_COUNT                 = 13
} dsv41_tp4_dense_gemm_t;

typedef struct dsv41_tp4_dense_gemm_spec {
    dsv41_tp4_dense_gemm_t      id;
    const char                 *name;
    uint32_t                    groups;            /* G (2 for wo_a & compressor_r2, 1 for all others) */
    dsv41_dense_fp8_wmma_info_t group_info;        /* per-group [N, K -> Kp] sizes */
    uint64_t                    total_src_w_bytes; /* groups * group_info.src_w_bytes */
    uint64_t                    total_src_s_bytes; /* groups * group_info.src_s_bytes */
    uint64_t                    total_dst_w_bytes; /* groups * group_info.dst_w_bytes */
    uint64_t                    total_dst_s_bytes; /* groups * group_info.dst_s_bytes */
} dsv41_tp4_dense_gemm_spec_t;

/* Compute exact packed WMMA geometry and byte sizes for a [N, K] dense FP8 matrix.
 * Returns 0 on success, -EINVAL on invalid dimensions or NULL out. */
int dsv41_dense_fp8_wmma_calc_sizes(uint32_t                     n,
                                    uint32_t                     k,
                                    dsv41_dense_fp8_wmma_info_t *out);

/* Query the exact per-rank TP4 dense FP8 GEMM geometry & packed byte sizes.
 * Returns 0 on success, -EINVAL on invalid gemm_id or NULL out. */
int dsv41_tp4_dense_fp8_gemm_spec(dsv41_tp4_dense_gemm_t       gemm_id,
                                  dsv41_tp4_dense_gemm_spec_t *out);

/* Pack row-major [N, K] FP8 E4M3 weights + [N/32, K/32] UE8M0 scales into
 * gfx1250 WMMA operand layout [N/16][Kp/128][32][64] and [N/32][Kp/32].
 * Output buffers must not alias inputs.
 * Returns 0 on success, -EINVAL on invalid args or 0xFF NaN in src_s,
 * -ENOSPC if dst_w_cap or dst_s_cap is insufficient. */
int dsv41_pack_dense_fp8_wmma(const uint8_t *src_w,
                              const uint8_t *src_s,
                              uint32_t       n,
                              uint32_t       k,
                              uint8_t       *dst_w,
                              size_t         dst_w_cap,
                              uint8_t       *dst_s,
                              size_t         dst_s_cap);

/* Extract a [n_len, k_len] TP4 shard slice at (n_off, k_off) from full row-major
 * [n_full, k_full] checkpoint tensors and WMMA-pack directly in one pass.
 * All n_* and k_* must be multiples of 32; n_len > 0, k_len > 0;
 * n_off + n_len <= n_full; k_off + k_len <= k_full.
 * Returns 0 on success, -EINVAL on invalid args or 0xFF NaN in active src_s slice,
 * -ENOSPC if dst_w_cap or dst_s_cap is insufficient. */
int dsv41_pack_dense_fp8_wmma_slice(const uint8_t *src_w,
                                    const uint8_t *src_s,
                                    uint32_t       n_full,
                                    uint32_t       k_full,
                                    uint32_t       n_off,
                                    uint32_t       n_len,
                                    uint32_t       k_off,
                                    uint32_t       k_len,
                                    uint8_t       *dst_w,
                                    size_t         dst_w_cap,
                                    uint8_t       *dst_s,
                                    size_t         dst_s_cap);

/* Exact inverse of dsv41_pack_dense_fp8_wmma: unpacks [N/16][Kp/128][32][64]
 * weights and [N/32][Kp/32] scales back into row-major [N, K] and [N/32, K/32].
 * When verify_pad is true, verifies every padded weight byte == 0x00, every
 * padded scale byte == 127 (0x7F), and no active scale byte == 0xFF (-EILSEQ on violation).
 * Returns 0 on success, -EINVAL / -ENOSPC / -EILSEQ on error. */
int dsv41_unpack_dense_fp8_wmma(const uint8_t *packed_w,
                                size_t         packed_w_len,
                                const uint8_t *packed_s,
                                size_t         packed_s_len,
                                uint32_t       n,
                                uint32_t       k,
                                uint8_t       *dst_w,
                                size_t         dst_w_cap,
                                uint8_t       *dst_s,
                                size_t         dst_s_cap,
                                bool           verify_pad);

/* Quantize row-major [N, K] BF16 weights (uint16_t) in 32x32 blocks to OCP FP8
 * E4M3FN + UE8M0 scales and directly pack into gfx1250 WMMA operand layout
 * [N/16][Kp/128][32 lanes][64 B] and [N/32][Kp/32] (Kp = ceil(K / 128) * 128).
 *
 * Block quantization matches gen_gemm_case.py:quant_w + pack_w byte-for-byte:
 *   - Rejects any non-finite BF16 (NaN or Inf) in src_bf16 with -EINVAL before
 *     mutating dst_w or dst_s.
 *   - All-zero 32x32 block (amax == 0): emits 0x00 data + neutral scale 127.
 *   - Non-zero block: e = clamp(ceil_log2(amax / 448.0), -127, 127),
 *     scale = (uint8_t)(e + 127) in [0, 254] (never 0xFF), E4M3FN RNE ties-to-even.
 *   - K-padding tail (k in [K, Kp)): 0x00 data bytes + neutral 127 (0x7F) scales.
 *
 * Output buffers must not alias src_bf16 or each other.
 * Returns 0 on success, -EINVAL on invalid args or NaN/Inf in src_bf16,
 * -ENOSPC if dst_w_cap or dst_s_cap is insufficient. */
int dsv41_quant_pack_bf16_to_dense_fp8_wmma(const uint16_t *src_bf16,
                                            uint32_t        n,
                                            uint32_t        k,
                                            uint8_t        *dst_w,
                                            size_t          dst_w_cap,
                                            uint8_t        *dst_s,
                                            size_t          dst_s_cap);

/* Multi-group helper for ratio-2 KV compressor owners (L2, L8, L14; G=2):
 * quantizes & WMMA-packs wkv [512, 5120] BF16 (group 0) and wgate [512, 5120]
 * BF16 (group 1) contiguously into dst_w (5,242,880 B) and dst_s (5,120 B).
 * Validates all pointers, capacities, and finiteness of BOTH inputs before
 * mutating dst_w or dst_s.
 * Returns 0 on success, -EINVAL on NULL or NaN/Inf, -ENOSPC if cap too small. */
int dsv41_quant_pack_compressor_r2(const uint16_t *src_wkv_bf16,
                                   const uint16_t *src_wgate_bf16,
                                   uint8_t        *dst_w,
                                   size_t          dst_w_cap,
                                   uint8_t        *dst_s,
                                   size_t          dst_s_cap);

/* Validate that an OCP UE8M0 scale buffer contains zero 0xFF (NaN) bytes
 * (e.g. Engram host-pinned embed.scale or FP8/FP4 block scales at table load time).
 * Returns 0 if clean, -EINVAL if scales == NULL or any byte == 0xFF.
 * In _ex, if out_first_bad_idx != NULL: set to SIZE_MAX when clean (or NULL),
 * or set to the first offending byte index [0..n-1] when 0xFF is found. */
int dsv41_validate_no_nan_e8m0_ex(const uint8_t *scales,
                                  size_t         n,
                                  size_t        *out_first_bad_idx);

int dsv41_validate_no_nan_e8m0(const uint8_t *scales, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_WEIGHTS_H */
