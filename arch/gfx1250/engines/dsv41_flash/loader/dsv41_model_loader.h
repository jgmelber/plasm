/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/loader/dsv41_model_loader.h
 * DeepSeek-V4.1-Flash E0 TP4 Full Model Weight Loader & Index Scratch Allocator
 *
 * Strictly CPU-only (zero GPU/KFD/HIP/DRM symbols):
 *   - Streams all 48 safetensors shards sequentially (at most 1 shard open,
 *     bounded host staging memory) from model_dir.
 *   - Populates Dsv41WRef w[4][44][W_COUNT] directly consumable by
 *     dsv41_kargs_build() (layers 0..39 backbone, 40..42 DSpark MTP, 40 & 43
 *     final norms, W_DPROJ, stacked W_DKV, W_INDEX_Q/K, W_COMP quantized
 *     BF16->32x32 MXFP8, W_ENG_WKV, W_SH_*, and raw row-major W_SH8_*).
 *   - Populates Dsv41DraftWeights draft_weights[4] (vocab-sharded embed/head/
 *     markov_head, replicated markov_embed/main_norm/kv_norm[3]/confidence).
 *   - Populates Dsv41EngramBind engram_base[4] (single contiguous host-pinned
 *     202.76 GB L1+L14 Engram tables shared across all 4 ranks + per-rank VRAM
 *     FP32 pre-multiplied gw[2] = q_weight * k_weight).
 *   - Allocates per-rank Index scratch (idx_score_va[4] + idx_cand_va[4])
 *     sized for (max_m, max_ctx) matching dsv41_index_plan.h.
 *   - Rejects ANY 0xFF (OCP UE8M0 NaN) scale byte in all weights & Engram
 *     scales and any non-finite BF16 in quantized/pre-multiplied weights.
 *
 * Note: Per-rank KV pools (SWA 43 layers, compressed KV + index K for owners
 * 2/8/14/20), CSA2 prev_v/prev_g planes, DSpark KV banks, and KV offload plane
 * tables are owned by dsv41_kvmem_init() (kernels/engine/dsv41_kvmem.{h,c}).
 * ============================================================================ */

#ifndef DSV41_MODEL_LOADER_H
#define DSV41_MODEL_LOADER_H

#include <stddef.h>
#include <stdint.h>

#include "dsv41_kargs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Authoritative TP4 Model Constants ---- */
#define DSV41_MODEL_TP_RANKS            4U
#define DSV41_MODEL_LAYERS              44U     /* 0..39 target, 40..42 draft, 43 draft final */
#define DSV41_MODEL_BACKBONE_LAYERS     40U
#define DSV41_MODEL_ENGRAM_LAYERS       2U      /* L1, L14 */

#define DSV41_LAYER_MASK_ALL            ((1ULL << DSV41_MODEL_LAYERS) - 1ULL)

/* Minimum required VA alignment for every alloc_vram / alloc_host call */
#define DSV41_MODEL_MIN_ALIGN           64ULL

/* ---- Pluggable Server/Test Allocator ABI ---- */
typedef struct Dsv41MemOps {
    void *ctx;
    /* Allocate >= 64B-aligned GPU VRAM on `rank` (0..3). Must write device VA to *out_va.
     * Returns host-accessible pointer (e.g. public BAR / CPU heap) when copy_to_vram == NULL. */
    void *(*alloc_vram)(void *ctx, int rank, size_t bytes, uint64_t *out_va);
    void  (*free_vram)(void *ctx, int rank, void *ptr, size_t bytes);

    /* Allocate >= 64B-aligned host-pinned / GPU-accessible UVA RAM (shared across ranks). */
    void *(*alloc_host)(void *ctx, size_t bytes, uint64_t *out_va);
    void  (*free_host)(void *ctx, void *ptr, size_t bytes);

    /* Optional H2D copy/zero hooks for non-CPU-mapped VRAM.
     * When NULL, loader uses direct memcpy / memset onto host pointer returned by alloc_vram.
     * Return 0 on success, negative error code on failure. */
    int   (*copy_to_vram)(void *ctx, int rank, void *dst_ptr, uint64_t dst_va,
                          size_t dst_off, const void *src, size_t bytes);
    int   (*zero_vram)(void *ctx, int rank, void *dst_ptr, uint64_t dst_va,
                       size_t bytes);
} Dsv41MemOps;

/* ---- Loader Configuration ---- */
typedef struct Dsv41LoadConfig {
    const char *model_dir;              /* path to DeepSeek-V4.1-Flash checkpoint directory */
    uint64_t    layer_mask;             /* 0 => all 44 slots (L0..43); bit L loads layer L */
    int         dry_plan_only;          /* 1 => verify shard headers + allocate VAs, skip payload I/O */
    int         skip_engram_tables;     /* 1 => skip 202.76 GB host-pinned embed.{weight,scale} */
    int         skip_global_weights;    /* 1 => skip global embed/head/final/markov/conf weights */
    int         skip_fused_shared_fp8;  /* 1 => omit raw W_SH8_GU / W_SH8_DN (default 0: load both) */
    int         tile_moe_gu;            /* 1 => repack routed W1/W3 into 16xK128 tiles (DSV41_MOE_GU_TILE=1) */
    int         plane_gemm;             /* 1 selects contiguous 16-byte lane loads for dense GEMM */
    int         tile_moe_dn;            /* 1 => repack routed W2 into 16xK128 tiles (DSV41_MOE_DN_TILE=1) */
    int         skip_header_verify;     /* 1 => skip full dsv41_verify_shard_headers_ex (not recommended) */

    /* Per-rank Index scratch sizing (0 => skip index scratch allocation) */
    uint32_t    max_m;                  /* max rows per step (0 => PL_MAX_M when max_ctx > 0) */
    uint32_t    max_ctx;                /* max context length (up to 1,048,576) */
} Dsv41LoadConfig;

/* ---- Internal Allocation Ledger Record ---- */
typedef struct Dsv41AllocRec {
    void    *ptr;
    uint64_t va;
    size_t   bytes;
    int32_t  rank;                      /* 0..3 for VRAM, -1 for host-pinned */
} Dsv41AllocRec;

/* ---- Loaded Model Output Container ---- */
typedef struct Dsv41Model {
    /* Per-rank, per-layer weight references: pass model.w[r] directly to Dsv41Bind.w */
    Dsv41WRef          w[DSV41_MODEL_TP_RANKS][DSV41_MODEL_LAYERS][W_COUNT];

    /* Per-rank DSpark / step-level weights: pass directly into Dsv41DraftInputs.weights */
    Dsv41DraftWeights  draft_weights[DSV41_MODEL_TP_RANKS];

    /* Per-rank Engram base binding (shared host-pinned table_w/s, per-rank VRAM gw[2]) */
    Dsv41EngramBind    engram_base[DSV41_MODEL_TP_RANKS];

    /* Per-rank Index scratch (B_IDX_SCORE) and candidate scratch (Dsv41IndexCandidates) */
    uint64_t           idx_score_va[DSV41_MODEL_TP_RANKS];
    size_t             idx_score_bytes;
    uint32_t           idx_score_words;
    uint64_t           idx_cand_va[DSV41_MODEL_TP_RANKS];
    size_t             idx_cand_bytes;
    uint32_t           idx_cand_count;

    /* Accounting & verification statistics */
    uint64_t           layer_mask;
    int                dry_plan_only;
    int                skip_engram_tables;
    uint64_t           weight_vram_per_rank[DSV41_MODEL_TP_RANKS];
    uint64_t           scratch_vram_per_rank[DSV41_MODEL_TP_RANKS];
    uint64_t           total_vram_per_rank[DSV41_MODEL_TP_RANKS];
    uint64_t           total_host_engram_bytes;
    uint32_t           tensors_in_index;
    uint32_t           tensors_verified;
    uint32_t           tensors_loaded;
    uint32_t           tensors_skipped_vision;
    uint32_t           shards_verified;
    uint32_t           wref_slots_populated;

    /* Internal allocation ledger (freed by dsv41_model_free) */
    Dsv41MemOps        mem_ops;
    Dsv41AllocRec     *allocs;
    size_t             n_allocs;
    size_t             cap_allocs;
} Dsv41Model;

/* ---- Public API ---- */

/* Query the exact expected byte sizes of (a, b, c, d) for (layer, wt) at TP4.
 * Returns a 4-bit mask (bit 0=a, 1=b, 2=c, 3=d) of active fields for this slot.
 * If out_sizes != NULL, fills exact byte sizes (0 for unused fields). */
uint32_t dsv41_model_expected_wref_fields(int layer,
                                          Dsv41Weight wt,
                                          int include_fused_shared_fp8,
                                          uint64_t out_sizes[4]);

/* Compute exact worst-case B_IDX_SCORE scratch bytes (and u32 words) for
 * (max_m, max_ctx) matching dsv41_index_size(). */
size_t dsv41_model_calc_idx_score_bytes(uint32_t max_m,
                                        uint32_t max_ctx,
                                        uint32_t *out_words);

/* Load the DeepSeek-V4.1-Flash checkpoint at TP4 and allocate index scratch.
 * Streams through each of the 48 shards sequentially at most once.
 * On any error, cleans up all partial allocations before returning < 0
 * and writes a human-readable message into err_buf (if non-NULL). */
int dsv41_model_load(const Dsv41LoadConfig *cfg,
                     const Dsv41MemOps     *mem,
                     Dsv41Model            *out,
                     char                  *err_buf,
                     size_t                 err_cap);

/* Free all VRAM and host-pinned allocations owned by `m` via mem_ops.
 * Safe to call on zero-initialized or already-freed structs. */
void dsv41_model_free(Dsv41Model *m);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_MODEL_LOADER_H */
