/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/loader/dsv41_model_loader.c
 * DeepSeek-V4.1-Flash E0 TP4 Full Model Weight Loader & Index Scratch Allocator
 *
 * Strictly CPU-only POSIX/C11 implementation (zero GPU/KFD/HIP/DRM symbols).
 * Streams each safetensors shard sequentially at most once with bounded host
 * staging memory, packs/repacks directly into caller-provided VRAM/host memory,
 * rejects any 0xFF UE8M0 scale or non-finite quantized/Engram BF16, and frees
 * all partial allocations on error.
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "dsv41_model_loader.h"

#include "dsv41_consts.h"
#include "dsv41_weights.h"
#include "dense_plane_pack.h"

/* Prototype from e24b/dsv41_engram_host.c (avoid macro clash with dsv41_consts.h) */
extern void dsv41_engram_premultiply_gw(const uint16_t *q_w,
                                        const uint16_t *k_w,
                                        float          *gw_out);

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- Internal Layer Map Helpers (avoid link-time dep on dsv41_step_plan.o) ---- */

static inline int ml_layer_ratio(int L) {
    return (L < 2 || L >= 40) ? 0 : (L < 20 ? 2 : 1);
}

static inline int ml_layer_owner(int L) {
    return L == 2 || L == 8 || L == 14 || L == 20;
}

static inline int ml_layer_indexes(int L) {
    return ml_layer_owner(L) || L == 24 || L == 28 || L == 32 || L == 36;
}

static inline int ml_layer_engram(int L) {
    return L == 1 || L == 14;
}

static inline int ml_engram_slot(int L) {
    return (L == 1) ? 0 : (L == 14 ? 1 : -1);
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

/* ---- Expected WRef Sizes per (layer, W_ID) ---- */

uint32_t dsv41_model_expected_wref_fields(int layer,
                                          Dsv41Weight wt,
                                          int include_fused_shared_fp8,
                                          uint64_t out_sizes[4]) {
    uint64_t sz[4] = {0, 0, 0, 0};
    uint32_t mask = 0;

    if (out_sizes) {
        out_sizes[0] = out_sizes[1] = out_sizes[2] = out_sizes[3] = 0;
    }
    if (layer < 0 || layer >= (int)DSV41_MODEL_LAYERS || wt <= W_NONE || wt >= W_COUNT) {
        return 0;
    }

    if (layer == 43) {
        if (wt == W_FINAL) {
            sz[3] = (uint64_t)DSV41_HIDDEN * 2ULL; /* mtp.2.norm.weight [5120] BF16 */
            mask = 1u << 3;
        }
        goto done;
    }

    const int is_mtp = (layer >= 40);
    const uint64_t E = is_mtp ? (uint64_t)DSV41_DSPARK_N_EXPERTS : (uint64_t)DSV41_N_ROUTED_EXPERTS;

    switch (wt) {
        case W_WQKV_A:
            /* Fused wq_a [1280, 5120] + wkv [512, 5120] -> [1792, 5120] WMMA FP8 */
            sz[0] = 1792ULL * 5120ULL;
            sz[1] = 56ULL * 160ULL;
            mask  = 0x3u;
            break;
        case W_WQ_B:
            sz[0] = 8192ULL * 1280ULL;
            sz[1] = 256ULL * 40ULL;
            mask  = 0x3u;
            break;
        case W_WO_A:
            /* 2 contiguous groups of [1024, 4096] WMMA FP8 */
            sz[0] = 2ULL * 1024ULL * 4096ULL;
            sz[1] = 2ULL * 32ULL * 128ULL;
            mask  = 0x3u;
            break;
        case W_WO_B:
            sz[0] = 5120ULL * 2048ULL;
            sz[1] = 160ULL * 64ULL;
            mask  = 0x3u;
            break;
        case W_SH_GU:
            /* Fused TP4 shared w1 [576, 5120] + w3 [576, 5120] -> [1152, 5120] WMMA FP8 */
            sz[0] = 1152ULL * 5120ULL;
            sz[1] = 36ULL * 160ULL;
            mask  = 0x3u;
            break;
        case W_SH_DN:
            /* TP4 shared w2 [5120, 576 -> 640] WMMA FP8 */
            sz[0] = 5120ULL * 640ULL;
            sz[1] = 160ULL * 20ULL;
            mask  = 0x3u;
            break;
        case W_SH8_GU:
            if (include_fused_shared_fp8) {
                /* Raw row-major FP8 + 32x32 UE8M0 for PL_FUSE_SHARED */
                sz[0] = 576ULL * 5120ULL;
                sz[1] = 18ULL * 160ULL;
                sz[2] = 576ULL * 5120ULL;
                sz[3] = 18ULL * 160ULL;
                mask  = 0xFu;
            }
            break;
        case W_SH8_DN:
            if (include_fused_shared_fp8) {
                /* Raw row-major FP8 [5120, 640] (K576->640 zero-pad) + [160, 20] (127-pad) */
                sz[0] = 5120ULL * 640ULL;
                sz[1] = 160ULL * 20ULL;
                mask  = 0x3u;
            }
            break;
        case W_ENG_WKV:
            if (ml_layer_engram(layer)) {
                sz[0] = 25600ULL * 6144ULL;
                sz[1] = 800ULL * 192ULL;
                mask  = 0x3u;
            }
            break;
        case W_HC_ATTN:
        case W_HC_FFN:
            sz[0] = 24ULL * 20480ULL * 4ULL; /* fn F32 */
            sz[1] = 24ULL * 4ULL;            /* base F32 */
            sz[2] = 3ULL * 4ULL;             /* scale F32 */
            sz[3] = 5120ULL * 2ULL;          /* attn_norm / ffn_norm BF16 */
            mask  = 0xFu;
            break;
        case W_FINAL:
            if (layer == 40) {
                sz[3] = 5120ULL * 2ULL;      /* target norm.weight [5120] BF16 */
                mask  = 1u << 3;
            }
            break;
        case W_QKV_NORMS:
            sz[0] = 1280ULL * 2ULL;          /* q_norm BF16 */
            sz[1] = 512ULL * 2ULL;           /* kv_norm BF16 */
            mask  = 0x3u;
            break;
        case W_SINK:
            sz[0] = 16ULL * 4ULL;            /* TP4 attn_sink [16] F32 */
            mask  = 0x1u;
            break;
        case W_ROUTER:
            sz[0] = E * 5120ULL * 2ULL;      /* gate.weight BF16 */
            sz[1] = E * 4ULL;                /* gate.bias F32 */
            mask  = 0x3u;
            break;
        case W_MOE_GU:
            sz[0] = E * 576ULL * 2560ULL;    /* w1 FP4 */
            sz[1] = E * 576ULL * 160ULL;     /* w1 UE8M0 */
            sz[2] = E * 576ULL * 2560ULL;    /* w3 FP4 */
            sz[3] = E * 576ULL * 160ULL;     /* w3 UE8M0 */
            mask  = 0xFu;
            break;
        case W_MOE_DN:
            sz[0] = E * 5120ULL * 320ULL;    /* w2 FP4 (K576->640 zero-pad) */
            sz[1] = E * 5120ULL * 20ULL;     /* w2 UE8M0 (127-pad) */
            mask  = 0x3u;
            break;
        case W_COMP:
            if (ml_layer_owner(layer)) {
                const uint64_t G = (ml_layer_ratio(layer) == 2) ? 2ULL : 1ULL;
                sz[0] = G * 512ULL * 5120ULL; /* quantized WMMA FP8 [G, 512, 5120] */
                sz[1] = G * 16ULL * 160ULL;   /* UE8M0 [G, 16, 160] */
                sz[2] = 512ULL * 2ULL;        /* compressor.norm.weight [512] BF16 */
                mask  = 0x7u;
            }
            break;
        case W_DPROJ:
            if (layer == 40) {
                sz[0] = 5120ULL * 15360ULL;   /* mtp.0.main_proj WMMA FP8 */
                sz[1] = 160ULL * 480ULL;      /* UE8M0 */
                mask  = 0x3u;
            }
            break;
        case W_DKV:
            if (layer == 40) {
                sz[0] = 1536ULL * 5120ULL;    /* stacked 3x mtp.{0,1,2}.attn.wkv WMMA FP8 */
                sz[1] = 48ULL * 160ULL;       /* UE8M0 */
                mask  = 0x3u;
            }
            break;
        case W_INDEX_Q:
            if (ml_layer_indexes(layer)) {
                sz[0] = 4096ULL * 1280ULL;    /* indexer.wq_b WMMA FP8 */
                sz[1] = 128ULL * 40ULL;       /* UE8M0 */
                sz[2] = 32ULL * 5120ULL * 2ULL; /* indexer.weights_proj [32, 5120] BF16 */
                mask  = 0x7u;
            }
            break;
        case W_INDEX_K:
            if (ml_layer_owner(layer)) {
                sz[0] = 128ULL * 512ULL * 2ULL; /* indexer.wk [128, 512] BF16 */
                sz[1] = 128ULL * 2ULL;          /* indexer.k_norm [128] BF16 */
                mask  = 0x3u;
            }
            break;
        default:
            break;
    }

done:
    if (out_sizes) {
        for (int j = 0; j < 4; ++j) out_sizes[j] = sz[j];
    }
    return mask;
}

/* ---- Index Scratch Sizing (exact match to dsv41_index_plan.c) ---- */

static inline uint32_t idx_div_up(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static uint32_t idx_merge_count(uint32_t n, uint32_t k) {
    const uint32_t tile = DSV41_SELECT_TILE;
    const uint32_t rem = (n - 1u) % tile + 1u;
    return ((n - 1u) / tile) * k + (rem < k ? rem : k);
}

static uint64_t idx_merge_words(uint32_t n, uint32_t k) {
    const uint32_t tile = DSV41_SELECT_TILE;
    uint64_t words = 0;
    while (n > tile) {
        words += 2ull * (uint64_t)idx_div_up(n, tile) * (uint64_t)k;
        n = idx_merge_count(n, k);
    }
    return words;
}

size_t dsv41_model_calc_idx_score_bytes(uint32_t max_m,
                                        uint32_t max_ctx,
                                        uint32_t *out_words) {
    if (out_words) *out_words = 0;
    if (max_m == 0 || max_ctx == 0) return 0;
    if (max_m > 1024u) max_m = 1024u;
    if (max_ctx > DSV41_MAX_POS) max_ctx = DSV41_MAX_POS;

    uint64_t total_words = 0;
    if (max_ctx <= 512u) {
        total_words = 1024ull; /* minimum valid non-zero scratch */
    } else {
        const uint32_t width = idx_div_up(max_ctx, 64u) * 64u;
        uint64_t per_row = (uint64_t)width;
        if (max_ctx > 16384u) {
            per_row += (uint64_t)(width / 8u);
        }
        per_row += idx_merge_words(max_ctx, 512u);
        if (max_ctx > 16384u) {
            per_row += idx_merge_words(idx_div_up(max_ctx, 8u), 2048u);
        }
        total_words = (uint64_t)max_m * per_row;
    }

    /* Round up to 64-byte alignment (16 u32 words) */
    total_words = (total_words + 15ull) & ~15ull;
    if (total_words > (uint64_t)UINT32_MAX) {
        return 0;
    }
    if (out_words) *out_words = (uint32_t)total_words;
    return (size_t)(total_words * 4ull);
}

/* ---- Internal Buffer Handle & Allocation Ledger ---- */

typedef struct BufHandle {
    void    *ptr;
    uint64_t va;
    size_t   bytes;
} BufHandle;

enum {
    DRAFT_SLOT_EMBED = 0,
    DRAFT_SLOT_HEAD,
    DRAFT_SLOT_MAIN_NORM,
    DRAFT_SLOT_KV_NORM,
    DRAFT_SLOT_MARKOV_EMBED,
    DRAFT_SLOT_MARKOV_HEAD,
    DRAFT_SLOT_CONF,
    DRAFT_SLOT_COUNT
};

extern void gu_pack_tp4(const uint8_t *restrict src, const uint8_t *restrict scales,
                        uint8_t *restrict data_out, uint8_t *restrict scales_out);
extern int  dn_pack_tp4(const uint8_t *restrict src, const uint8_t *restrict scales,
                        uint8_t *restrict out, uint8_t *restrict out_scales, unsigned rank);

typedef struct LoadCtx {
    Dsv41Model          *m;
    const Dsv41LoadConfig *cfg;
    const Dsv41MemOps   *mem;
    char                *err_buf;
    size_t               err_cap;
    uint64_t             layer_mask;
    int                  incl_sh8;
    int                  tile_moe_gu;
    int                  tile_moe_dn;

    /* Per-slot handles (ptr + va + bytes) for writing during shard streaming */
    BufHandle w_buf[DSV41_MODEL_TP_RANKS][DSV41_MODEL_LAYERS][W_COUNT][4];
    BufHandle draft_buf[DSV41_MODEL_TP_RANKS][DRAFT_SLOT_COUNT];
    BufHandle engram_tw[DSV41_MODEL_ENGRAM_LAYERS];
    BufHandle engram_ts[DSV41_MODEL_ENGRAM_LAYERS];
    BufHandle engram_gw[DSV41_MODEL_TP_RANKS][DSV41_MODEL_ENGRAM_LAYERS];

    /* Completion accounting (verifies 100% of allocated slots populated!) */
    uint32_t exp_wref_parts[DSV41_MODEL_LAYERS][W_COUNT];
    uint32_t got_wref_parts[DSV41_MODEL_LAYERS][W_COUNT];
    uint32_t exp_draft_parts[DRAFT_SLOT_COUNT];
    uint32_t got_draft_parts[DRAFT_SLOT_COUNT];
    uint32_t exp_engram_tbl[DSV41_MODEL_ENGRAM_LAYERS];
    uint32_t got_engram_tbl[DSV41_MODEL_ENGRAM_LAYERS];
    uint32_t exp_engram_gw[DSV41_MODEL_ENGRAM_LAYERS];
    uint32_t got_engram_gw[DSV41_MODEL_ENGRAM_LAYERS];

    /* Tiny staging for Engram q_weight * k_weight pre-multiplication (40 KB each) */
    uint16_t engram_q[DSV41_MODEL_ENGRAM_LAYERS][DSV41_HC_MULT * DSV41_HIDDEN];
    uint16_t engram_k[DSV41_MODEL_ENGRAM_LAYERS][DSV41_HC_MULT * DSV41_HIDDEN];
    uint8_t  engram_q_ready[DSV41_MODEL_ENGRAM_LAYERS];
    uint8_t  engram_k_ready[DSV41_MODEL_ENGRAM_LAYERS];

    /* Reusable bounded host staging buffers (resized on demand, freed at end of load) */
    uint8_t *io_buf_a;
    size_t   io_cap_a;
    uint8_t *io_buf_b;
    size_t   io_cap_b;
    uint8_t *pack_w_buf;
    size_t   pack_w_cap;
    uint8_t *pack_s_buf;
    size_t   pack_s_cap;
} LoadCtx;

static int ensure_buf(uint8_t **ptr, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    uint8_t *nb = (uint8_t *)realloc(*ptr, need);
    if (!nb) return -ENOMEM;
    *ptr = nb;
    *cap = need;
    return 0;
}

static int record_alloc(Dsv41Model *m, void *ptr, uint64_t va, size_t bytes, int32_t rank) {
    if (m->n_allocs >= m->cap_allocs) {
        size_t ncap = (m->cap_allocs == 0) ? 4096U : (m->cap_allocs * 2U);
        Dsv41AllocRec *na = (Dsv41AllocRec *)realloc(m->allocs, ncap * sizeof(Dsv41AllocRec));
        if (!na) return -ENOMEM;
        m->allocs = na;
        m->cap_allocs = ncap;
    }
    m->allocs[m->n_allocs++] = (Dsv41AllocRec){ptr, va, bytes, rank};
    return 0;
}

static int alloc_vram_buf(LoadCtx *ctx, int rank, size_t bytes, int is_scratch, BufHandle *out) {
    uint64_t va = 0;
    void *ptr = ctx->mem->alloc_vram(ctx->mem->ctx, rank, bytes, &va);
    if (va == 0 || (va & (DSV41_MODEL_MIN_ALIGN - 1ULL)) != 0ULL) {
        if (ptr && ctx->mem->free_vram) {
            ctx->mem->free_vram(ctx->mem->ctx, rank, ptr, bytes);
        }
        set_err(ctx->err_buf, ctx->err_cap,
                "alloc_vram(rank=%d, bytes=%zu) returned invalid/unaligned VA 0x%llx",
                rank, bytes, (unsigned long long)va);
        return -ENOMEM;
    }
    if (!ctx->cfg->dry_plan_only && !ctx->mem->copy_to_vram && !ptr) {
        set_err(ctx->err_buf, ctx->err_cap,
                "alloc_vram(rank=%d, bytes=%zu) returned NULL host ptr with copy_to_vram==NULL",
                rank, bytes);
        return -ENOMEM;
    }
    if (record_alloc(ctx->m, ptr, va, bytes, rank) != 0) {
        if (ctx->mem->free_vram) {
            ctx->mem->free_vram(ctx->mem->ctx, rank, ptr, bytes);
        }
        set_err(ctx->err_buf, ctx->err_cap, "OOM growing allocation ledger");
        return -ENOMEM;
    }
    if (is_scratch) {
        ctx->m->scratch_vram_per_rank[rank] += (uint64_t)bytes;
    } else {
        ctx->m->weight_vram_per_rank[rank] += (uint64_t)bytes;
    }
    ctx->m->total_vram_per_rank[rank] += (uint64_t)bytes;
    out->ptr   = ptr;
    out->va    = va;
    out->bytes = bytes;
    return 0;
}

static int alloc_host_buf(LoadCtx *ctx, size_t bytes, BufHandle *out) {
    uint64_t va = 0;
    if (!ctx->mem->alloc_host) {
        set_err(ctx->err_buf, ctx->err_cap, "alloc_host callback is NULL");
        return -EINVAL;
    }
    void *ptr = ctx->mem->alloc_host(ctx->mem->ctx, bytes, &va);
    if (va == 0 || (va & (DSV41_MODEL_MIN_ALIGN - 1ULL)) != 0ULL) {
        if (ptr && ctx->mem->free_host) {
            ctx->mem->free_host(ctx->mem->ctx, ptr, bytes);
        }
        set_err(ctx->err_buf, ctx->err_cap,
                "alloc_host(bytes=%zu) returned invalid/unaligned VA 0x%llx",
                bytes, (unsigned long long)va);
        return -ENOMEM;
    }
    if (!ctx->cfg->dry_plan_only && !ptr) {
        set_err(ctx->err_buf, ctx->err_cap,
                "alloc_host(bytes=%zu) returned NULL host ptr", bytes);
        return -ENOMEM;
    }
    if (record_alloc(ctx->m, ptr, va, bytes, -1) != 0) {
        if (ctx->mem->free_host) {
            ctx->mem->free_host(ctx->mem->ctx, ptr, bytes);
        }
        set_err(ctx->err_buf, ctx->err_cap, "OOM growing allocation ledger");
        return -ENOMEM;
    }
    ctx->m->total_host_engram_bytes += (uint64_t)bytes;
    out->ptr   = ptr;
    out->va    = va;
    out->bytes = bytes;
    return 0;
}

static int vram_write(LoadCtx *ctx, int rank, const BufHandle *dst,
                      size_t dst_off, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst_off > dst->bytes || bytes > dst->bytes - dst_off) {
        set_err(ctx->err_buf, ctx->err_cap,
                "vram_write out of bounds (rank=%d off=%zu len=%zu cap=%zu)",
                rank, dst_off, bytes, dst->bytes);
        return -ENOSPC;
    }
    if (ctx->mem->copy_to_vram) {
        int rc = ctx->mem->copy_to_vram(ctx->mem->ctx, rank, dst->ptr, dst->va,
                                        dst_off, src, bytes);
        if (rc != 0) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "copy_to_vram(rank=%d, off=%zu, len=%zu) failed: %d",
                    rank, dst_off, bytes, rc);
        }
        return rc;
    }
    if (!dst->ptr) {
        set_err(ctx->err_buf, ctx->err_cap, "NULL host VRAM ptr in vram_write");
        return -EINVAL;
    }
    memcpy((uint8_t *)dst->ptr + dst_off, src, bytes);
    return 0;
}

static int pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        done += (size_t)r;
    }
    return 0;
}

static int validate_bf16_buf_finite(const uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if ((p[i] & 0x7F80u) == 0x7F80u) return -EINVAL;
    }
    return 0;
}

static int validate_f32_buf_finite(const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        memcpy(&u, &p[i], sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) return -EINVAL;
    }
    return 0;
}

/* ---- Phase 1: Allocate all required VRAM & Host-Pinned Buffers Upfront ---- */

static int allocate_all_buffers(LoadCtx *ctx) {
    Dsv41Model *m = ctx->m;
    const uint64_t lmask = ctx->layer_mask;
    const int do_global = !ctx->cfg->skip_global_weights;

    /* 1. Per-layer WRef allocations for selected layers */
    for (int L = 0; L < (int)DSV41_MODEL_LAYERS; ++L) {
        const int layer_on = ((lmask >> (unsigned)L) & 1ULL) != 0ULL;

        for (int wt = 1; wt < (int)W_COUNT; ++wt) {
            /* W_FINAL at L40 & L43 are global step-level norms */
            int active = layer_on;
            if (wt == W_FINAL) {
                active = do_global && (L == 40 || L == 43);
                if (!do_global && L == 43 && layer_on) active = 1;
            }
            if (!active) continue;

            uint64_t sz[4] = {0, 0, 0, 0};
            uint32_t fmask = dsv41_model_expected_wref_fields(L, (Dsv41Weight)wt, ctx->incl_sh8, sz);
            if (!fmask) continue;

            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                uint64_t *fields[4] = {
                    &m->w[r][L][wt].a, &m->w[r][L][wt].b,
                    &m->w[r][L][wt].c, &m->w[r][L][wt].d
                };
                for (int j = 0; j < 4; ++j) {
                    if (((fmask >> (unsigned)j) & 1u) == 0u) continue;
                    int rc = alloc_vram_buf(ctx, r, (size_t)sz[j], 0, &ctx->w_buf[r][L][wt][j]);
                    if (rc != 0) return rc;
                    *fields[j] = ctx->w_buf[r][L][wt][j].va;
                }
                m->wref_slots_populated++;
            }

            /* Record exact expected source tensor parts for completeness verification */
            const uint32_t E = (L >= 40) ? (uint32_t)DSV41_DSPARK_N_EXPERTS
                                         : (uint32_t)DSV41_N_ROUTED_EXPERTS;
            uint32_t ep = 0;
            switch ((Dsv41Weight)wt) {
                case W_WQKV_A:    ep = 4u; break;   /* wq_a.{w,s}, wkv.{w,s} */
                case W_WQ_B:      ep = 2u; break;
                case W_WO_A:      ep = 2u; break;
                case W_WO_B:      ep = 2u; break;
                case W_SH_GU:     ep = 4u; break;   /* w1.{w,s}, w3.{w,s} */
                case W_SH_DN:     ep = 2u; break;
                case W_SH8_GU:    ep = 4u; break;
                case W_SH8_DN:    ep = 2u; break;
                case W_ENG_WKV:   ep = 2u; break;
                case W_HC_ATTN:   ep = 4u; break;
                case W_HC_FFN:    ep = 4u; break;
                case W_FINAL:     ep = 1u; break;
                case W_QKV_NORMS: ep = 2u; break;
                case W_SINK:      ep = 1u; break;
                case W_ROUTER:    ep = 2u; break;
                case W_MOE_GU:    ep = 4u * E; break;
                case W_MOE_DN:    ep = 2u * E; break;
                case W_COMP:      ep = (ml_layer_ratio(L) == 2) ? 3u : 2u; break;
                case W_DPROJ:     ep = 2u; break;
                case W_DKV:       ep = 6u; break;   /* mtp.{0,1,2}.attn.wkv.{w,s} */
                case W_INDEX_Q:   ep = 3u; break;   /* wq_b.{w,s}, weights_proj */
                case W_INDEX_K:   ep = 2u; break;   /* wk, k_norm */
                default:          ep = 0u; break;
            }
            ctx->exp_wref_parts[L][wt] = ep;
        }
    }

    /* 2. Global DSpark / step-level weights (Dsv41DraftWeights) */
    if (do_global) {
        static const size_t draft_sz[DRAFT_SLOT_COUNT] = {
            [DRAFT_SLOT_EMBED]        = (size_t)DSV41_TP4_VOCAB * DSV41_HIDDEN * 2U,
            [DRAFT_SLOT_HEAD]         = (size_t)DSV41_TP4_VOCAB * DSV41_HIDDEN * 2U,
            [DRAFT_SLOT_MAIN_NORM]    = (size_t)DSV41_HIDDEN * 2U,
            [DRAFT_SLOT_KV_NORM]      = (size_t)DSV41_N_MTP_LAYER * DSV41_HEAD_DIM * 2U,
            [DRAFT_SLOT_MARKOV_EMBED] = (size_t)DSV41_VOCAB * DSV41_DSPARK_MARKOV_RANK * 2U,
            [DRAFT_SLOT_MARKOV_HEAD]  = (size_t)DSV41_TP4_VOCAB * DSV41_DSPARK_MARKOV_RANK * 2U,
            [DRAFT_SLOT_CONF]         = (size_t)DSV41_DSPARK_CONF_IN * 2U,
        };
        static const uint32_t draft_ep[DRAFT_SLOT_COUNT] = {1u, 1u, 1u, 3u, 1u, 1u, 1u};

        for (int s = 0; s < DRAFT_SLOT_COUNT; ++s) {
            ctx->exp_draft_parts[s] = draft_ep[s];
            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                int rc = alloc_vram_buf(ctx, r, draft_sz[s], 0, &ctx->draft_buf[r][s]);
                if (rc != 0) return rc;
            }
        }
        for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
            m->draft_weights[r].embed        = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_EMBED].va;
            m->draft_weights[r].head         = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_HEAD].va;
            m->draft_weights[r].main_norm    = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_MAIN_NORM].va;
            m->draft_weights[r].kv_norm      = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_KV_NORM].va;
            m->draft_weights[r].markov_embed = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_MARKOV_EMBED].va;
            m->draft_weights[r].markov_head  = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_MARKOV_HEAD].va;
            m->draft_weights[r].confidence   = (const unsigned short *)(uintptr_t)ctx->draft_buf[r][DRAFT_SLOT_CONF].va;
        }
    }

    /* 3. Engram host-pinned tables (shared across all 4 ranks) + per-rank VRAM gw[2] */
    static const int eng_layers[2] = {DSV41_ENGRAM_LAYER_0, DSV41_ENGRAM_LAYER_1};
    static const uint64_t eng_rows[2] = {DSV41_ENGRAM_NUM_EMB_L1, DSV41_ENGRAM_NUM_EMB_L14};

    for (int j = 0; j < 2; ++j) {
        const int L = eng_layers[j];
        if (((lmask >> (unsigned)L) & 1ULL) == 0ULL) continue;

        /* Pre-multiplied FP32 gw [4, 5120] in VRAM per rank */
        const size_t gw_bytes = (size_t)DSV41_HC_MULT * DSV41_HIDDEN * sizeof(float);
        for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
            int rc = alloc_vram_buf(ctx, r, gw_bytes, 0, &ctx->engram_gw[r][j]);
            if (rc != 0) return rc;
            m->engram_base[r].gw[j] = ctx->engram_gw[r][j].va;
        }
        ctx->exp_engram_gw[j] = 2u; /* q_weight + k_weight */

        /* Single contiguous host-pinned Engram table shared across all 4 ranks */
        if (!ctx->cfg->skip_engram_tables) {
            const size_t tw_bytes = (size_t)(eng_rows[j] * (uint64_t)DSV41_ENGRAM_HEAD_DIM);
            const size_t ts_bytes = (size_t)(eng_rows[j] * (uint64_t)(DSV41_ENGRAM_HEAD_DIM / 32U));
            int rc = alloc_host_buf(ctx, tw_bytes, &ctx->engram_tw[j]);
            if (rc != 0) return rc;
            rc = alloc_host_buf(ctx, ts_bytes, &ctx->engram_ts[j]);
            if (rc != 0) return rc;
            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                m->engram_base[r].table_w[j] = ctx->engram_tw[j].va;
                m->engram_base[r].table_s[j] = ctx->engram_ts[j].va;
            }
            ctx->exp_engram_tbl[j] = 2u; /* embed.weight + embed.scale */
        }
    }

    /* 4. Per-rank Index scratch (B_IDX_SCORE + Dsv41IndexCandidates) */
    if (ctx->cfg->max_ctx > 0) {
        const uint32_t max_m = (ctx->cfg->max_m > 0) ? ctx->cfg->max_m : PL_MAX_M;
        uint32_t words = 0;
        const size_t score_bytes = dsv41_model_calc_idx_score_bytes(max_m, ctx->cfg->max_ctx, &words);
        if (score_bytes == 0) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "invalid index scratch sizing (max_m=%u, max_ctx=%u)",
                    max_m, ctx->cfg->max_ctx);
            return -EINVAL;
        }
        m->idx_score_bytes = score_bytes;
        m->idx_score_words = words;
        const uint32_t cand_cnt = (ctx->cfg->max_ctx > 16384u) ? max_m : 0u;
        const size_t cand_bytes = (size_t)cand_cnt * sizeof(Dsv41IndexCandidates);
        m->idx_cand_count = cand_cnt;
        m->idx_cand_bytes = cand_bytes;

        for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
            BufHandle sb;
            int rc = alloc_vram_buf(ctx, r, score_bytes, 1, &sb);
            if (rc != 0) return rc;
            m->idx_score_va[r] = sb.va;

            if (cand_bytes > 0) {
                BufHandle cb;
                rc = alloc_vram_buf(ctx, r, cand_bytes, 1, &cb);
                if (rc != 0) return rc;
                m->idx_cand_va[r] = cb.va;
            }
        }
    }

    return 0;
}

/* ---- Helpers to Determine Whether a Checkpoint Tensor Is Needed ---- */

static int tensor_is_needed(const LoadCtx *ctx, const dsv41_tensor_plan_t *tp) {
    if (tp->policy == SHARD_SKIP_VISION || tp->policy == SHARD_UNKNOWN) return 0;

    const int L = tp->layer_idx;
    const int layer_on = (L >= 0 && L < (int)DSV41_MODEL_LAYERS)
                             ? (int)((ctx->layer_mask >> (unsigned)L) & 1ULL)
                             : 0;
    const int do_global = !ctx->cfg->skip_global_weights;

    switch (tp->kind) {
        case DSV41_TK_EMBED:
        case DSV41_TK_HEAD:
        case DSV41_TK_FINAL_NORM:
        case DSV41_TK_MTP_MAIN_NORM:
        case DSV41_TK_MTP_CONF_PROJ:
        case DSV41_TK_MTP_MARKOV_EMBED:
        case DSV41_TK_MTP_MARKOV_HEAD:
            return do_global;
        case DSV41_TK_MTP_NORM:
            return do_global || (((ctx->layer_mask >> 43U) & 1ULL) != 0ULL);
        case DSV41_TK_MTP_MAIN_PROJ:
            return ((ctx->layer_mask >> 40U) & 1ULL) != 0ULL;
        case DSV41_TK_WKV:
            /* mtp.{0,1,2}.attn.wkv is needed for W_DKV whenever layer 40 is active */
            if (tp->is_mtp && (((ctx->layer_mask >> 40U) & 1ULL) != 0ULL)) return 1;
            return layer_on;
        case DSV41_TK_KV_NORM:
            /* mtp.{0,1,2}.attn.kv_norm feeds draft_weights.kv_norm when global weights are active */
            if (tp->is_mtp && do_global) return 1;
            return layer_on;
        case DSV41_TK_ENGRAM_EMBED:
            return layer_on && !ctx->cfg->skip_engram_tables;
        default:
            return layer_on;
    }
}

/* ---- Dense FP8 / Raw FP8 / MXFP4 / Streaming Loaders ---- */

/* Copy replicated raw tensor (BF16/F32) to all 4 ranks into a WRef field or draft slot */
static int upload_replicated_raw(LoadCtx *ctx, int fd, uint64_t data_off,
                                 const dsv41_tensor_plan_t *tp,
                                 const BufHandle dst_per_rank[4], size_t dst_off) {
    const size_t nbytes = (size_t)tp->hdr_bytes;
    int rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, nbytes);
    if (rc != 0) return rc;
    rc = pread_exact(fd, ctx->io_buf_a, nbytes, data_off + tp->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp->name, rc);
        return rc;
    }
    for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
        rc = vram_write(ctx, r, &dst_per_rank[r], dst_off, ctx->io_buf_a, nbytes);
        if (rc != 0) return rc;
    }
    return 0;
}

/* Stream a large contiguous BF16/F32 tensor (replicated or TP4 col-sharded) in 16 MB chunks */
static int stream_contiguous_tensor(LoadCtx *ctx, int fd, uint64_t data_off,
                                    const dsv41_tensor_plan_t *tp,
                                    const BufHandle dst_per_rank[4],
                                    int is_col_sharded) {
    const size_t chunk_cap = 16U * 1024U * 1024U;
    int rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, chunk_cap);
    if (rc != 0) return rc;

    const uint64_t file_base = data_off + tp->hdr_data_offset;
    if (is_col_sharded) {
        const size_t elem_sz = dsv41_dtype_elem_size(tp->expected_dtype);
        const uint64_t row_bytes = ((tp->expected_ndim >= 2) ? tp->expected_shape[1] : 1ULL) * (uint64_t)elem_sz;
        for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
            const uint64_t src_off = tp->rank[r].row_start * row_bytes;
            const size_t   len     = (size_t)tp->rank[r].src_bytes;
            size_t done = 0;
            while (done < len) {
                size_t step = len - done;
                if (step > chunk_cap) step = chunk_cap;
                rc = pread_exact(fd, ctx->io_buf_a, step, file_base + src_off + (uint64_t)done);
                if (rc != 0) {
                    set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s rank %d: %d", tp->name, r, rc);
                    return rc;
                }
                rc = vram_write(ctx, r, &dst_per_rank[r], done, ctx->io_buf_a, step);
                if (rc != 0) return rc;
                done += step;
            }
        }
    } else {
        const size_t len = (size_t)tp->hdr_bytes;
        size_t done = 0;
        while (done < len) {
            size_t step = len - done;
            if (step > chunk_cap) step = chunk_cap;
            rc = pread_exact(fd, ctx->io_buf_a, step, file_base + (uint64_t)done);
            if (rc != 0) {
                set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp->name, rc);
                return rc;
            }
            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                rc = vram_write(ctx, r, &dst_per_rank[r], done, ctx->io_buf_a, step);
                if (rc != 0) return rc;
            }
            done += step;
        }
    }
    return 0;
}

/* Stream host-pinned Engram table (98 GB weight or 3 GB scale) in 64 MB chunks directly into host RAM.
 * Validates ZERO 0xFF bytes in every scale chunk. */
static int stream_engram_host_table(LoadCtx *ctx, int fd, uint64_t data_off,
                                    const dsv41_tensor_plan_t *tp,
                                    const BufHandle *dst, int is_scale) {
    if (!dst->ptr || dst->bytes != (size_t)tp->hdr_bytes) {
        set_err(ctx->err_buf, ctx->err_cap, "bad Engram host dst for %s", tp->name);
        return -EINVAL;
    }
    const size_t chunk_cap = 64U * 1024U * 1024U;
    const uint64_t file_base = data_off + tp->hdr_data_offset;
    const size_t total = (size_t)tp->hdr_bytes;
    size_t done = 0;
    while (done < total) {
        size_t step = total - done;
        if (step > chunk_cap) step = chunk_cap;
        uint8_t *dst_chunk = (uint8_t *)dst->ptr + done;
        int rc = pread_exact(fd, dst_chunk, step, file_base + (uint64_t)done);
        if (rc != 0) {
            set_err(ctx->err_buf, ctx->err_cap, "pread failed for Engram %s at +%zu: %d",
                    tp->name, done, rc);
            return rc;
        }
        if (is_scale) {
            size_t bad_idx = SIZE_MAX;
            if (dsv41_validate_no_nan_e8m0_ex(dst_chunk, step, &bad_idx) != 0) {
                set_err(ctx->err_buf, ctx->err_cap,
                        "0xFF NaN E8M0 scale detected in %s at byte %zu",
                        tp->name, done + bad_idx);
                return -EINVAL;
            }
        }
        done += step;
    }
    return 0;
}

/* Pack dense FP8 (weight + scale pair) for replicated or TP4 sharded destination */
static int load_dense_fp8_pair(LoadCtx *ctx, int fd, uint64_t data_off,
                               const dsv41_tensor_plan_t *tp_w,
                               const dsv41_tensor_plan_t *tp_s,
                               int layer, Dsv41Weight wt,
                               size_t w_dst_off, size_t s_dst_off,
                               int also_write_dkv, int also_write_sh8) {
    const uint32_t n_full = (uint32_t)tp_w->expected_shape[0];
    const uint32_t k_full = (uint32_t)tp_w->expected_shape[1];
    const size_t w_src_bytes = (size_t)tp_w->hdr_bytes;
    const size_t s_src_bytes = (size_t)tp_s->hdr_bytes;

    int rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, w_src_bytes);
    if (rc != 0) return rc;
    rc = ensure_buf(&ctx->io_buf_b, &ctx->io_cap_b, s_src_bytes);
    if (rc != 0) return rc;

    rc = pread_exact(fd, ctx->io_buf_a, w_src_bytes, data_off + tp_w->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp_w->name, rc);
        return rc;
    }
    rc = pread_exact(fd, ctx->io_buf_b, s_src_bytes, data_off + tp_s->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp_s->name, rc);
        return rc;
    }

    /* Validate ZERO 0xFF E8M0 scales across the entire source scale tensor */
    size_t bad_idx = SIZE_MAX;
    if (dsv41_validate_no_nan_e8m0_ex(ctx->io_buf_b, s_src_bytes, &bad_idx) != 0) {
        set_err(ctx->err_buf, ctx->err_cap,
                "0xFF NaN E8M0 scale detected in %s at index %zu", tp_s->name, bad_idx);
        return -EINVAL;
    }

    const int layer_on = ((ctx->layer_mask >> (unsigned)layer) & 1ULL) != 0ULL;

    if (tp_w->policy == SHARD_REPLICATED) {
        dsv41_dense_fp8_wmma_info_t info;
        rc = dsv41_dense_fp8_wmma_calc_sizes(n_full, k_full, &info);
        if (rc != 0) return rc;
        rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, (size_t)info.dst_w_bytes);
        if (rc != 0) return rc;
        rc = ensure_buf(&ctx->pack_s_buf, &ctx->pack_s_cap, (size_t)info.dst_s_bytes);
        if (rc != 0) return rc;

        rc = dsv41_pack_dense_fp8_wmma(ctx->io_buf_a, ctx->io_buf_b, n_full, k_full,
                                       ctx->pack_w_buf, (size_t)info.dst_w_bytes,
                                       ctx->pack_s_buf, (size_t)info.dst_s_bytes);
        if (rc != 0) {
            set_err(ctx->err_buf, ctx->err_cap, "pack_dense_fp8_wmma failed for %s: %d", tp_w->name, rc);
            return rc;
        }

        /* Replicas and W_DKV share the GEMM layout. IQW uses the old layout. */
        if (ctx->cfg->plane_gemm && wt != W_INDEX_Q) {
            rc = dense_plane_pack(ctx->pack_w_buf, (size_t)info.dst_w_bytes);
            if (rc != 0) return rc;
        }
        if (layer_on) {
            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][wt][0], w_dst_off,
                                ctx->pack_w_buf, (size_t)info.dst_w_bytes);
                if (rc != 0) return rc;
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][wt][1], s_dst_off,
                                ctx->pack_s_buf, (size_t)info.dst_s_bytes);
                if (rc != 0) return rc;
            }
        }
        if (also_write_dkv) {
            const size_t mtp_idx = (size_t)(layer - 40);
            const size_t dkv_w_off = mtp_idx * (size_t)info.dst_w_bytes;
            const size_t dkv_s_off = mtp_idx * (size_t)info.dst_s_bytes;
            for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                rc = vram_write(ctx, r, &ctx->w_buf[r][40][W_DKV][0], dkv_w_off,
                                ctx->pack_w_buf, (size_t)info.dst_w_bytes);
                if (rc != 0) return rc;
                rc = vram_write(ctx, r, &ctx->w_buf[r][40][W_DKV][1], dkv_s_off,
                                ctx->pack_s_buf, (size_t)info.dst_s_bytes);
                if (rc != 0) return rc;
            }
        }
        return 0;
    }

    /* TP4 SHARD_COL or SHARD_ROW */
    for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
        const uint32_t n_off = (uint32_t)tp_w->rank[r].row_start;
        const uint32_t n_len = (uint32_t)tp_w->rank[r].row_count;
        const uint32_t k_off = (uint32_t)tp_w->rank[r].col_start;
        const uint32_t k_len = (uint32_t)tp_w->rank[r].col_count;

        dsv41_dense_fp8_wmma_info_t info;
        rc = dsv41_dense_fp8_wmma_calc_sizes(n_len, k_len, &info);
        if (rc != 0) return rc;
        rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, (size_t)info.dst_w_bytes);
        if (rc != 0) return rc;
        rc = ensure_buf(&ctx->pack_s_buf, &ctx->pack_s_cap, (size_t)info.dst_s_bytes);
        if (rc != 0) return rc;

        rc = dsv41_pack_dense_fp8_wmma_slice(ctx->io_buf_a, ctx->io_buf_b,
                                             n_full, k_full, n_off, n_len, k_off, k_len,
                                             ctx->pack_w_buf, (size_t)info.dst_w_bytes,
                                             ctx->pack_s_buf, (size_t)info.dst_s_bytes);
        if (rc != 0) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "pack_dense_fp8_wmma_slice failed for %s rank %d: %d", tp_w->name, r, rc);
            return rc;
        }

        if (ctx->cfg->plane_gemm && wt != W_INDEX_Q) {
            rc = dense_plane_pack(ctx->pack_w_buf, (size_t)info.dst_w_bytes);
            if (rc != 0) return rc;
        }
        rc = vram_write(ctx, r, &ctx->w_buf[r][layer][wt][0], w_dst_off,
                        ctx->pack_w_buf, (size_t)info.dst_w_bytes);
        if (rc != 0) return rc;
        rc = vram_write(ctx, r, &ctx->w_buf[r][layer][wt][1], s_dst_off,
                        ctx->pack_s_buf, (size_t)info.dst_s_bytes);
        if (rc != 0) return rc;

        /* Also populate raw row-major FP8 W_SH8_GU / W_SH8_DN for PL_FUSE_SHARED */
        if (also_write_sh8 && ctx->incl_sh8) {
            if (tp_w->kind == DSV41_TK_SHARED_W1 || tp_w->kind == DSV41_TK_SHARED_W3) {
                const int w_fld = (tp_w->kind == DSV41_TK_SHARED_W1) ? 0 : 2;
                const int s_fld = (tp_w->kind == DSV41_TK_SHARED_W1) ? 1 : 3;
                const uint8_t *raw_w = ctx->io_buf_a + (size_t)n_off * (size_t)k_full;
                const uint8_t *raw_s = ctx->io_buf_b + (size_t)(n_off / 32U) * (size_t)(k_full / 32U);
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][W_SH8_GU][w_fld], 0,
                                raw_w, (size_t)n_len * (size_t)k_full);
                if (rc != 0) return rc;
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][W_SH8_GU][s_fld], 0,
                                raw_s, (size_t)(n_len / 32U) * (size_t)(k_full / 32U));
                if (rc != 0) return rc;
            } else if (tp_w->kind == DSV41_TK_SHARED_W2) {
                /* Extract row-major [5120, 576] + zero-pad cols 576..639 -> [5120, 640]
                 * Extract scales [160, 18] + neutral-127 pad cols 18..19 -> [160, 20] */
                const size_t dst_w_sz = (size_t)n_len * (size_t)info.k_pad;
                const size_t dst_s_sz = (size_t)(n_len / 32U) * (size_t)(info.k_pad / 32U);
                rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, dst_w_sz);
                if (rc != 0) return rc;
                rc = ensure_buf(&ctx->pack_s_buf, &ctx->pack_s_cap, dst_s_sz);
                if (rc != 0) return rc;

                for (uint32_t row = 0; row < n_len; ++row) {
                    uint8_t *d = ctx->pack_w_buf + (size_t)row * (size_t)info.k_pad;
                    const uint8_t *s = ctx->io_buf_a + (size_t)row * (size_t)k_full + (size_t)k_off;
                    memcpy(d, s, (size_t)k_len);
                    memset(d + k_len, 0x00, (size_t)(info.k_pad - k_len));
                }
                const uint32_t s_rows = n_len / 32U;
                const uint32_t sk_full = k_full / 32U;
                const uint32_t sk_off = k_off / 32U;
                const uint32_t sk_len = k_len / 32U;
                const uint32_t sk_pad = info.k_pad / 32U;
                for (uint32_t sr = 0; sr < s_rows; ++sr) {
                    uint8_t *d = ctx->pack_s_buf + (size_t)sr * (size_t)sk_pad;
                    const uint8_t *s = ctx->io_buf_b + (size_t)sr * (size_t)sk_full + (size_t)sk_off;
                    memcpy(d, s, (size_t)sk_len);
                    memset(d + sk_len, 127, (size_t)(sk_pad - sk_len));
                }
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][W_SH8_DN][0], 0,
                                ctx->pack_w_buf, dst_w_sz);
                if (rc != 0) return rc;
                rc = vram_write(ctx, r, &ctx->w_buf[r][layer][W_SH8_DN][1], 0,
                                ctx->pack_s_buf, dst_s_sz);
                if (rc != 0) return rc;
            }
        }
    }
    return 0;
}

/* Repack routed MXFP4 expert (w1/w3 or w2) + validate zero 0xFF scales */
static int load_mxfp4_expert_pair(LoadCtx *ctx, int fd, uint64_t data_off,
                                  const dsv41_tensor_plan_t *tp_w,
                                  const dsv41_tensor_plan_t *tp_s) {
    const int L = tp_w->layer_idx;
    const int eidx = tp_w->expert_idx;
    const size_t w_src_bytes = (size_t)tp_w->hdr_bytes;
    const size_t s_src_bytes = (size_t)tp_s->hdr_bytes;

    int rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, w_src_bytes);
    if (rc != 0) return rc;
    rc = ensure_buf(&ctx->io_buf_b, &ctx->io_cap_b, s_src_bytes);
    if (rc != 0) return rc;

    rc = pread_exact(fd, ctx->io_buf_a, w_src_bytes, data_off + tp_w->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp_w->name, rc);
        return rc;
    }
    rc = pread_exact(fd, ctx->io_buf_b, s_src_bytes, data_off + tp_s->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp_s->name, rc);
        return rc;
    }

    /* Strict 0xFF E8M0 NaN rejection before touching VRAM */
    size_t bad_idx = SIZE_MAX;
    if (dsv41_validate_no_nan_e8m0_ex(ctx->io_buf_b, s_src_bytes, &bad_idx) != 0) {
        set_err(ctx->err_buf, ctx->err_cap,
                "0xFF NaN E8M0 scale detected in %s at index %zu", tp_s->name, bad_idx);
        return -EINVAL;
    }

    const int is_w2 = (tp_w->kind == DSV41_TK_EXPERT_W2);
    const uint32_t n_full = is_w2 ? (uint32_t)DSV41_HIDDEN : (uint32_t)DSV41_MOE_INTER;
    const uint32_t k_full = is_w2 ? (uint32_t)DSV41_MOE_INTER : (uint32_t)DSV41_HIDDEN;
    const uint32_t n_len  = is_w2 ? (uint32_t)DSV41_HIDDEN : (uint32_t)DSV41_TP4_MOE_INTER;
    const uint32_t k_len  = is_w2 ? (uint32_t)DSV41_TP4_MOE_INTER : (uint32_t)DSV41_HIDDEN;
    const uint32_t k_pad  = is_w2 ? (uint32_t)DSV41_TP4_MOE_INTER_PAD128 : (uint32_t)DSV41_HIDDEN;

    const size_t dst_w_stride = (size_t)n_len * (size_t)(k_pad / 2U);
    const size_t dst_s_stride = (size_t)n_len * (size_t)(k_pad / 32U);
    const size_t exp_w_off = (size_t)eidx * dst_w_stride;
    const size_t exp_s_off = (size_t)eidx * dst_s_stride;

    rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, dst_w_stride);
    if (rc != 0) return rc;
    rc = ensure_buf(&ctx->pack_s_buf, &ctx->pack_s_cap, dst_s_stride);
    if (rc != 0) return rc;

    const Dsv41Weight wt = is_w2 ? W_MOE_DN : W_MOE_GU;
    const int w_fld = (tp_w->kind == DSV41_TK_EXPERT_W3) ? 2 : 0;
    const int s_fld = (tp_w->kind == DSV41_TK_EXPERT_W3) ? 3 : 1;

    for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
        const uint32_t n_off = is_w2 ? 0U : (uint32_t)r * n_len;
        const uint32_t k_off = is_w2 ? (uint32_t)r * k_len : 0U;

        /* E2-1 gfx1250 kernels execute V_PERM_B32(0x03010200) in-register -> RAW scale order */
        if (!is_w2 && ctx->tile_moe_gu) {
            if (n_len != 576U || k_len != 5120U || k_pad != 5120U || k_off != 0U) {
                set_err(ctx->err_buf, ctx->err_cap,
                        "tile_moe_gu requires n_len=576 k_len=k_pad=5120 k_off=0 for %s", tp_w->name);
                return -EINVAL;
            }
            gu_pack_tp4(ctx->io_buf_a + (size_t)n_off * 2560U,
                        ctx->io_buf_b + (size_t)n_off * 160U,
                        ctx->pack_w_buf, ctx->pack_s_buf);
            rc = 0;
        } else if (is_w2 && ctx->tile_moe_dn) {
            if (n_full != 5120U || k_full != 2304U || n_len != 5120U ||
                k_len != 576U || k_pad != 640U || n_off != 0U) {
                set_err(ctx->err_buf, ctx->err_cap,
                        "tile_moe_dn requires 5120x2304 -> 5120x640 for %s", tp_w->name);
                return -EINVAL;
            }
            rc = dn_pack_tp4(ctx->io_buf_a, ctx->io_buf_b,
                             ctx->pack_w_buf, ctx->pack_s_buf, (unsigned)r);
        } else {
            rc = dsv41_repack_mxfp4_expert(ctx->io_buf_a, ctx->io_buf_b,
                                           n_full, k_full, n_off, n_len, k_off, k_len, k_pad,
                                           DSV41_MXFP4_SCALE_RAW,
                                           ctx->pack_w_buf, ctx->pack_s_buf);
        }
        if (rc != 0) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "repack_mxfp4_expert failed for %s rank %d: %d", tp_w->name, r, rc);
            return rc;
        }
        rc = vram_write(ctx, r, &ctx->w_buf[r][L][wt][w_fld], exp_w_off,
                        ctx->pack_w_buf, dst_w_stride);
        if (rc != 0) return rc;
        rc = vram_write(ctx, r, &ctx->w_buf[r][L][wt][s_fld], exp_s_off,
                        ctx->pack_s_buf, dst_s_stride);
        if (rc != 0) return rc;
    }
    return 0;
}

/* Quantize BF16 compressor matrix (wkv or wgate [512, 5120]) -> 32x32 MXFP8 WMMA */
static int load_compressor_bf16(LoadCtx *ctx, int fd, uint64_t data_off,
                                const dsv41_tensor_plan_t *tp, int group_idx) {
    const int L = tp->layer_idx;
    const size_t src_bytes = (size_t)tp->hdr_bytes;
    const size_t dst_w_bytes = 512U * 5120U;
    const size_t dst_s_bytes = 16U * 160U;

    int rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, src_bytes);
    if (rc != 0) return rc;
    rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, dst_w_bytes);
    if (rc != 0) return rc;
    rc = ensure_buf(&ctx->pack_s_buf, &ctx->pack_s_cap, dst_s_bytes);
    if (rc != 0) return rc;

    rc = pread_exact(fd, ctx->io_buf_a, src_bytes, data_off + tp->hdr_data_offset);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp->name, rc);
        return rc;
    }

    rc = dsv41_quant_pack_bf16_to_dense_fp8_wmma((const uint16_t *)ctx->io_buf_a,
                                                 DSV41_HEAD_DIM, DSV41_HIDDEN,
                                                 ctx->pack_w_buf, dst_w_bytes,
                                                 ctx->pack_s_buf, dst_s_bytes);
    if (rc != 0) {
        set_err(ctx->err_buf, ctx->err_cap,
                "quant_pack_bf16_to_dense_fp8_wmma failed for %s: %d", tp->name, rc);
        return rc;
    }

    if (ctx->cfg->plane_gemm) {
        rc = dense_plane_pack(ctx->pack_w_buf, dst_w_bytes);
        if (rc != 0) return rc;
    }
    const size_t w_off = (size_t)group_idx * dst_w_bytes;
    const size_t s_off = (size_t)group_idx * dst_s_bytes;
    for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
        rc = vram_write(ctx, r, &ctx->w_buf[r][L][W_COMP][0], w_off, ctx->pack_w_buf, dst_w_bytes);
        if (rc != 0) return rc;
        rc = vram_write(ctx, r, &ctx->w_buf[r][L][W_COMP][1], s_off, ctx->pack_s_buf, dst_s_bytes);
        if (rc != 0) return rc;
    }
    return 0;
}

/* ---- Shard Grouping & Partner Matching ---- */

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct ShardSortRec {
    uint32_t tensor_idx;
    uint64_t off;
} ShardSortRec;

static int cmp_shard_rec(const void *a, const void *b) {
    const ShardSortRec *pa = (const ShardSortRec *)a;
    const ShardSortRec *pb = (const ShardSortRec *)b;
    if (pa->off < pb->off) return -1;
    if (pa->off > pb->off) return 1;
    return (pa->tensor_idx < pb->tensor_idx) ? -1 : (pa->tensor_idx > pb->tensor_idx ? 1 : 0);
}

/* ---- Process a Single Tensor (or Weight+Scale Pair) Inside an Open Shard ---- */

static int process_tensor(LoadCtx *ctx,
                          const dsv41_index_t *idx,
                          const int32_t *partner,
                          uint8_t *handled,
                          uint32_t ti,
                          int fd,
                          uint64_t data_off) {
    if (handled[ti]) return 0;
    const dsv41_tensor_plan_t *tp = &idx->tensors[ti];

    if (tp->policy == SHARD_SKIP_VISION) {
        handled[ti] = 1;
        ctx->m->tensors_skipped_vision++;
        return 0;
    }
    if (!tensor_is_needed(ctx, tp)) {
        handled[ti] = 1;
        return 0;
    }

    const int dry = ctx->cfg->dry_plan_only;
    const int L = tp->layer_idx;
    const int layer_on = (L >= 0 && L < (int)DSV41_MODEL_LAYERS)
                             ? (int)((ctx->layer_mask >> (unsigned)L) & 1ULL)
                             : 0;
    const int do_global = !ctx->cfg->skip_global_weights;

    /* Handle paired FP8/FP4 weights & scales together */
    const int32_t pi = partner[ti];
    if (tp->is_scale && pi >= 0 && tp->kind != DSV41_TK_ENGRAM_EMBED) {
        /* If partner .weight is in the same shard, defer to when .weight is visited;
         * if already handled, nothing left to do. */
        if (strcmp(idx->tensors[pi].shard_file, tp->shard_file) == 0) {
            return 0;
        }
        set_err(ctx->err_buf, ctx->err_cap,
                "unsupported cross-shard weight/scale split for %s", tp->name);
        return -ENOTSUP;
    }

    /* Check paired weight tensors (.weight with .scale partner) */
    if (!tp->is_scale && pi >= 0 && tp->kind != DSV41_TK_ENGRAM_EMBED) {
        const dsv41_tensor_plan_t *tp_s = &idx->tensors[pi];
        if (strcmp(tp_s->shard_file, tp->shard_file) != 0) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "unsupported cross-shard weight/scale split for %s", tp->name);
            return -ENOTSUP;
        }

        int rc = 0;
        switch (tp->kind) {
            case DSV41_TK_WQ_A:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_WQKV_A, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_WQKV_A] += 2u;
                break;
            case DSV41_TK_WKV: {
                const int dkv = tp->is_mtp && (((ctx->layer_mask >> 40U) & 1ULL) != 0ULL);
                if (!dry) {
                    rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_WQKV_A,
                                             1280U * 5120U, 40U * 160U, dkv, 0);
                }
                if (rc != 0) return rc;
                if (layer_on) ctx->got_wref_parts[L][W_WQKV_A] += 2u;
                if (dkv)      ctx->got_wref_parts[40][W_DKV] += 2u;
                break;
            }
            case DSV41_TK_WQ_B:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_WQ_B, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_WQ_B] += 2u;
                break;
            case DSV41_TK_WO_A:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_WO_A, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_WO_A] += 2u;
                break;
            case DSV41_TK_WO_B:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_WO_B, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_WO_B] += 2u;
                break;
            case DSV41_TK_IDX_WQB:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_INDEX_Q, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_INDEX_Q] += 2u;
                break;
            case DSV41_TK_ENGRAM_WKV:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_ENG_WKV, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_ENG_WKV] += 2u;
                break;
            case DSV41_TK_MTP_MAIN_PROJ:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, 40, W_DPROJ, 0, 0, 0, 0);
                if (rc != 0) return rc;
                ctx->got_wref_parts[40][W_DPROJ] += 2u;
                break;
            case DSV41_TK_SHARED_W1:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_SH_GU, 0, 0, 0, 1);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_SH_GU] += 2u;
                if (ctx->incl_sh8) ctx->got_wref_parts[L][W_SH8_GU] += 2u;
                break;
            case DSV41_TK_SHARED_W3:
                if (!dry) {
                    rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_SH_GU,
                                             576U * 5120U, 18U * 160U, 0, 1);
                }
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_SH_GU] += 2u;
                if (ctx->incl_sh8) ctx->got_wref_parts[L][W_SH8_GU] += 2u;
                break;
            case DSV41_TK_SHARED_W2:
                if (!dry) rc = load_dense_fp8_pair(ctx, fd, data_off, tp, tp_s, L, W_SH_DN, 0, 0, 0, 1);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_SH_DN] += 2u;
                if (ctx->incl_sh8) ctx->got_wref_parts[L][W_SH8_DN] += 2u;
                break;
            case DSV41_TK_EXPERT_W1:
            case DSV41_TK_EXPERT_W3:
                if (!dry) rc = load_mxfp4_expert_pair(ctx, fd, data_off, tp, tp_s);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_MOE_GU] += 2u;
                break;
            case DSV41_TK_EXPERT_W2:
                if (!dry) rc = load_mxfp4_expert_pair(ctx, fd, data_off, tp, tp_s);
                if (rc != 0) return rc;
                ctx->got_wref_parts[L][W_MOE_DN] += 2u;
                break;
            default:
                set_err(ctx->err_buf, ctx->err_cap, "unexpected paired tensor kind for %s", tp->name);
                return -EINVAL;
        }
        handled[ti] = 1;
        handled[pi] = 1;
        ctx->m->tensors_loaded += 2u;
        return 0;
    }

    /* Unpaired / standalone tensors */
    int rc = 0;
    BufHandle dst4[DSV41_MODEL_TP_RANKS];

    switch (tp->kind) {
        case DSV41_TK_EMBED:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_EMBED];
                rc = stream_contiguous_tensor(ctx, fd, data_off, tp, dst4, 1);
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_EMBED]++;
            break;
        case DSV41_TK_HEAD:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_HEAD];
                rc = stream_contiguous_tensor(ctx, fd, data_off, tp, dst4, 1);
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_HEAD]++;
            break;
        case DSV41_TK_FINAL_NORM:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][40][W_FINAL][3];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[40][W_FINAL]++;
            break;
        case DSV41_TK_MTP_NORM:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][43][W_FINAL][3];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[43][W_FINAL]++;
            break;
        case DSV41_TK_MTP_MAIN_NORM:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_MAIN_NORM];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_MAIN_NORM]++;
            break;
        case DSV41_TK_MTP_CONF_PROJ:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_CONF];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_CONF]++;
            break;
        case DSV41_TK_MTP_MARKOV_EMBED:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_MARKOV_EMBED];
                rc = stream_contiguous_tensor(ctx, fd, data_off, tp, dst4, 0); /* REPLICATED! */
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_MARKOV_EMBED]++;
            break;
        case DSV41_TK_MTP_MARKOV_HEAD:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->draft_buf[r][DRAFT_SLOT_MARKOV_HEAD];
                rc = stream_contiguous_tensor(ctx, fd, data_off, tp, dst4, 1); /* TP4 COL-SHARDED! */
            }
            if (rc == 0) ctx->got_draft_parts[DRAFT_SLOT_MARKOV_HEAD]++;
            break;

        /* mHC & Norms */
        case DSV41_TK_HC_ATTN_FN:
        case DSV41_TK_HC_ATTN_BASE:
        case DSV41_TK_HC_ATTN_SCALE:
        case DSV41_TK_ATTN_NORM: {
            const int fld = (tp->kind == DSV41_TK_HC_ATTN_FN) ? 0
                          : (tp->kind == DSV41_TK_HC_ATTN_BASE) ? 1
                          : (tp->kind == DSV41_TK_HC_ATTN_SCALE) ? 2 : 3;
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_HC_ATTN][fld];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_HC_ATTN]++;
            break;
        }
        case DSV41_TK_HC_FFN_FN:
        case DSV41_TK_HC_FFN_BASE:
        case DSV41_TK_HC_FFN_SCALE:
        case DSV41_TK_FFN_NORM: {
            const int fld = (tp->kind == DSV41_TK_HC_FFN_FN) ? 0
                          : (tp->kind == DSV41_TK_HC_FFN_BASE) ? 1
                          : (tp->kind == DSV41_TK_HC_FFN_SCALE) ? 2 : 3;
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_HC_FFN][fld];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_HC_FFN]++;
            break;
        }
        case DSV41_TK_Q_NORM:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_QKV_NORMS][0];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_QKV_NORMS]++;
            break;
        case DSV41_TK_KV_NORM:
            if (!dry) {
                const size_t nbytes = (size_t)tp->hdr_bytes;
                rc = ensure_buf(&ctx->io_buf_a, &ctx->io_cap_a, nbytes);
                if (rc == 0) rc = pread_exact(fd, ctx->io_buf_a, nbytes, data_off + tp->hdr_data_offset);
                if (rc == 0 && layer_on) {
                    for (int r = 0; r < 4 && rc == 0; ++r) {
                        rc = vram_write(ctx, r, &ctx->w_buf[r][L][W_QKV_NORMS][1], 0, ctx->io_buf_a, nbytes);
                    }
                }
                if (rc == 0 && tp->is_mtp && do_global) {
                    const size_t off = (size_t)(L - 40) * (size_t)DSV41_HEAD_DIM * 2U;
                    for (int r = 0; r < 4 && rc == 0; ++r) {
                        rc = vram_write(ctx, r, &ctx->draft_buf[r][DRAFT_SLOT_KV_NORM], off, ctx->io_buf_a, nbytes);
                    }
                }
            }
            if (rc == 0) {
                if (layer_on) ctx->got_wref_parts[L][W_QKV_NORMS]++;
                if (tp->is_mtp && do_global) ctx->got_draft_parts[DRAFT_SLOT_KV_NORM]++;
            }
            break;
        case DSV41_TK_ATTN_SINK:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_SINK][0];
                rc = stream_contiguous_tensor(ctx, fd, data_off, tp, dst4, 1); /* TP4 col-sharded [16] F32 */
            }
            if (rc == 0) ctx->got_wref_parts[L][W_SINK]++;
            break;

        /* Router */
        case DSV41_TK_GATE_WEIGHT:
        case DSV41_TK_GATE_BIAS: {
            const int fld = (tp->kind == DSV41_TK_GATE_WEIGHT) ? 0 : 1;
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_ROUTER][fld];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_ROUTER]++;
            break;
        }

        /* Compressor (W_COMP) */
        case DSV41_TK_COMP_NORM:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_COMP][2];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_COMP]++;
            break;
        case DSV41_TK_COMP_WKV:
            if (!dry) rc = load_compressor_bf16(ctx, fd, data_off, tp, 0);
            if (rc == 0) ctx->got_wref_parts[L][W_COMP]++;
            break;
        case DSV41_TK_COMP_WGATE:
            if (!dry) rc = load_compressor_bf16(ctx, fd, data_off, tp, 1);
            if (rc == 0) ctx->got_wref_parts[L][W_COMP]++;
            break;

        /* Sparse Indexer */
        case DSV41_TK_IDX_WEIGHTS_PROJ:
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_INDEX_Q][2];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_INDEX_Q]++;
            break;
        case DSV41_TK_IDX_WK:
        case DSV41_TK_IDX_K_NORM: {
            const int fld = (tp->kind == DSV41_TK_IDX_WK) ? 0 : 1;
            if (!dry) {
                for (int r = 0; r < 4; ++r) dst4[r] = ctx->w_buf[r][L][W_INDEX_K][fld];
                rc = upload_replicated_raw(ctx, fd, data_off, tp, dst4, 0);
            }
            if (rc == 0) ctx->got_wref_parts[L][W_INDEX_K]++;
            break;
        }

        /* Engram Host Tables & Gate Weights */
        case DSV41_TK_ENGRAM_EMBED: {
            const int j = ml_engram_slot(L);
            if (j < 0) return -EINVAL;
            if (!dry) {
                const BufHandle *dst = tp->is_scale ? &ctx->engram_ts[j] : &ctx->engram_tw[j];
                rc = stream_engram_host_table(ctx, fd, data_off, tp, dst, tp->is_scale);
            }
            if (rc == 0) ctx->got_engram_tbl[j]++;
            break;
        }
        case DSV41_TK_ENGRAM_Q_WEIGHT:
        case DSV41_TK_ENGRAM_K_WEIGHT: {
            const int j = ml_engram_slot(L);
            if (j < 0) return -EINVAL;
            if (!dry) {
                uint16_t *dst_qk = (tp->kind == DSV41_TK_ENGRAM_Q_WEIGHT)
                                       ? ctx->engram_q[j] : ctx->engram_k[j];
                const size_t nbytes = (size_t)DSV41_HC_MULT * DSV41_HIDDEN * sizeof(uint16_t);
                rc = pread_exact(fd, dst_qk, nbytes, data_off + tp->hdr_data_offset);
                if (rc != 0) {
                    set_err(ctx->err_buf, ctx->err_cap, "pread failed for %s: %d", tp->name, rc);
                    return rc;
                }
                if (validate_bf16_buf_finite(dst_qk, DSV41_HC_MULT * DSV41_HIDDEN) != 0) {
                    set_err(ctx->err_buf, ctx->err_cap, "non-finite BF16 in %s", tp->name);
                    return -EINVAL;
                }
                if (tp->kind == DSV41_TK_ENGRAM_Q_WEIGHT) ctx->engram_q_ready[j] = 1;
                else                                      ctx->engram_k_ready[j] = 1;

                if (ctx->engram_q_ready[j] && ctx->engram_k_ready[j]) {
                    const size_t gw_elems = (size_t)DSV41_HC_MULT * DSV41_HIDDEN;
                    const size_t gw_bytes = gw_elems * sizeof(float);
                    rc = ensure_buf(&ctx->pack_w_buf, &ctx->pack_w_cap, gw_bytes);
                    if (rc != 0) return rc;
                    float *gw_f32 = (float *)ctx->pack_w_buf;
                    dsv41_engram_premultiply_gw(ctx->engram_q[j], ctx->engram_k[j], gw_f32);
                    if (validate_f32_buf_finite(gw_f32, gw_elems) != 0) {
                        set_err(ctx->err_buf, ctx->err_cap,
                                "non-finite FP32 in pre-multiplied Engram gw[%d]", j);
                        return -EINVAL;
                    }
                    for (int r = 0; r < (int)DSV41_MODEL_TP_RANKS; ++r) {
                        rc = vram_write(ctx, r, &ctx->engram_gw[r][j], 0, gw_f32, gw_bytes);
                        if (rc != 0) return rc;
                    }
                }
            }
            if (rc == 0) ctx->got_engram_gw[j]++;
            break;
        }

        default:
            set_err(ctx->err_buf, ctx->err_cap, "unhandled tensor kind %d (%s)", (int)tp->kind, tp->name);
            return -EINVAL;
    }

    if (rc != 0) return rc;
    handled[ti] = 1;
    ctx->m->tensors_loaded += 1u;
    return 0;
}

/* ---- Verify Every Allocated Slot Received 100% of Its Source Tensors ---- */

static int verify_completeness(LoadCtx *ctx) {
    for (int L = 0; L < (int)DSV41_MODEL_LAYERS; ++L) {
        for (int wt = 1; wt < (int)W_COUNT; ++wt) {
            if (ctx->exp_wref_parts[L][wt] != ctx->got_wref_parts[L][wt]) {
                set_err(ctx->err_buf, ctx->err_cap,
                        "incomplete WRef slot (layer=%d, wt=%d): loaded %u/%u source tensors",
                        L, wt, ctx->got_wref_parts[L][wt], ctx->exp_wref_parts[L][wt]);
                return -ENOENT;
            }
        }
    }
    for (int s = 0; s < DRAFT_SLOT_COUNT; ++s) {
        if (ctx->exp_draft_parts[s] != ctx->got_draft_parts[s]) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "incomplete draft weight slot %d: loaded %u/%u source tensors",
                    s, ctx->got_draft_parts[s], ctx->exp_draft_parts[s]);
            return -ENOENT;
        }
    }
    for (int j = 0; j < 2; ++j) {
        if (ctx->exp_engram_tbl[j] != ctx->got_engram_tbl[j]) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "incomplete Engram host table slot %d: loaded %u/%u",
                    j, ctx->got_engram_tbl[j], ctx->exp_engram_tbl[j]);
            return -ENOENT;
        }
        if (ctx->exp_engram_gw[j] != ctx->got_engram_gw[j]) {
            set_err(ctx->err_buf, ctx->err_cap,
                    "incomplete Engram gw slot %d: loaded %u/%u",
                    j, ctx->got_engram_gw[j], ctx->exp_engram_gw[j]);
            return -ENOENT;
        }
    }
    return 0;
}

/* ---- Public Entrypoints ---- */

void dsv41_model_free(Dsv41Model *m) {
    if (!m) return;
    for (size_t i = m->n_allocs; i > 0; --i) {
        const Dsv41AllocRec *rec = &m->allocs[i - 1];
        if (rec->rank >= 0) {
            if (m->mem_ops.free_vram) {
                m->mem_ops.free_vram(m->mem_ops.ctx, rec->rank, rec->ptr, rec->bytes);
            }
        } else {
            if (m->mem_ops.free_host) {
                m->mem_ops.free_host(m->mem_ops.ctx, rec->ptr, rec->bytes);
            }
        }
    }
    free(m->allocs);
    memset(m, 0, sizeof(*m));
}

int dsv41_model_load(const Dsv41LoadConfig *cfg,
                     const Dsv41MemOps     *mem,
                     Dsv41Model            *out,
                     char                  *err_buf,
                     size_t                 err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!cfg || !mem || !out || !cfg->model_dir || !mem->alloc_vram) {
        set_err(err_buf, err_cap, "invalid NULL argument to dsv41_model_load");
        return -EINVAL;
    }
    if (cfg->skip_header_verify && !cfg->dry_plan_only) {
        set_err(err_buf, err_cap, "skip_header_verify is only permitted in dry_plan_only mode");
        return -EINVAL;
    }
    if (cfg->max_m > 1024u) {
        set_err(err_buf, err_cap, "cfg.max_m=%u exceeds 1024", cfg->max_m);
        return -EINVAL;
    }
    if (cfg->max_ctx > 1048576u) {
        set_err(err_buf, err_cap, "cfg.max_ctx=%u exceeds 1048576", cfg->max_ctx);
        return -EINVAL;
    }

    memset(out, 0, sizeof(*out));
    out->mem_ops = *mem;
    out->layer_mask = (cfg->layer_mask == 0ULL) ? DSV41_LAYER_MASK_ALL
                                                : (cfg->layer_mask & DSV41_LAYER_MASK_ALL);
    out->dry_plan_only = cfg->dry_plan_only ? 1 : 0;
    out->skip_engram_tables = cfg->skip_engram_tables ? 1 : 0;

    LoadCtx *ctx = (LoadCtx *)calloc(1, sizeof(LoadCtx));
    if (!ctx) {
        set_err(err_buf, err_cap, "OOM allocating LoadCtx");
        return -ENOMEM;
    }
    ctx->m = out;
    ctx->cfg = cfg;
    ctx->mem = mem;
    ctx->err_buf = err_buf;
    ctx->err_cap = err_cap;
    ctx->layer_mask = out->layer_mask;
    ctx->incl_sh8 = !cfg->skip_fused_shared_fp8;
    ctx->tile_moe_gu = cfg->tile_moe_gu ? 1 : 0;
    ctx->tile_moe_dn = cfg->tile_moe_dn ? 1 : 0;

    dsv41_index_t idx;
    memset(&idx, 0, sizeof(idx));

    int32_t *partner = NULL;
    uint8_t *handled = NULL;
    int32_t *ht = NULL;
    const char **shard_names = NULL;
    uint32_t *shard_counts = NULL;
    uint32_t *shard_cursor = NULL;
    ShardSortRec *shard_recs = NULL;
    int rc = 0;

    /* Step 1: Parse model.safetensors.index.json & build TP4 plan */
    char path[2048];
    int plen = snprintf(path, sizeof(path), "%s/model.safetensors.index.json", cfg->model_dir);
    if (plen < 0 || (size_t)plen >= sizeof(path)) {
        set_err(err_buf, err_cap, "model_dir path too long");
        rc = -ENAMETOOLONG;
        goto fail;
    }

    rc = dsv41_load_index(path, DSV41_MODE_TP4, &idx);
    if (rc != 0) {
        set_err(err_buf, err_cap, "dsv41_load_index(%s) failed: %d", path, rc);
        goto fail;
    }
    if (idx.summary.unknown_tensors != 0 || idx.summary.duplicate_tensors != 0) {
        set_err(err_buf, err_cap,
                "index integrity error: unknown=%llu duplicate=%llu",
                (unsigned long long)idx.summary.unknown_tensors,
                (unsigned long long)idx.summary.duplicate_tensors);
        rc = -EINVAL;
        goto fail;
    }
    out->tensors_in_index = (uint32_t)idx.num_tensors;

    /* Step 2: Verify shard safetensors headers against TP4 schema */
    if (!cfg->skip_header_verify) {
        dsv41_verify_stats_t vst;
        rc = dsv41_verify_shard_headers_ex(&idx, cfg->model_dir, &vst);
        if (rc != 0 || vst.mismatches != 0 || vst.shards_corrupt != 0 || vst.shards_missing != 0) {
            set_err(err_buf, err_cap,
                    "shard header verify failed (rc=%d, present=%u/%u, missing=%u, corrupt=%u, mismatches=%llu)",
                    rc, vst.shards_present, vst.shards_total, vst.shards_missing,
                    vst.shards_corrupt, (unsigned long long)vst.mismatches);
            rc = (rc != 0) ? rc : -EINVAL;
            goto fail;
        }
        out->shards_verified = vst.shards_present;
        out->tensors_verified = (uint32_t)vst.verified_tensors;
    }

    /* Step 3: Allocate all VRAM & host-pinned buffers upfront */
    rc = allocate_all_buffers(ctx);
    if (rc != 0) goto fail;

    /* Step 4: Build name hash table -> pair every *.weight with its *.scale */
    size_t ht_cap = 256U;
    while (ht_cap < idx.num_tensors * 2U + 16U) ht_cap *= 2U;
    const size_t ht_mask = ht_cap - 1U;

    ht = (int32_t *)malloc(ht_cap * sizeof(int32_t));
    partner = (int32_t *)malloc(idx.num_tensors * sizeof(int32_t));
    handled = (uint8_t *)calloc(idx.num_tensors, sizeof(uint8_t));
    if (!ht || !partner || !handled) {
        set_err(err_buf, err_cap, "OOM building tensor partner table");
        rc = -ENOMEM;
        goto fail;
    }
    memset(ht, 0xFF, ht_cap * sizeof(int32_t));
    for (size_t i = 0; i < idx.num_tensors; ++i) {
        partner[i] = -1;
        size_t slot = (size_t)(fnv1a_str(idx.tensors[i].name) & ht_mask);
        while (ht[slot] != -1) slot = (slot + 1U) & ht_mask;
        ht[slot] = (int32_t)i;
    }

    for (size_t i = 0; i < idx.num_tensors; ++i) {
        const dsv41_tensor_plan_t *tp = &idx.tensors[i];
        if (!tp->is_scale) continue;
        size_t nlen = strlen(tp->name);
        if (nlen <= 6U || strcmp(tp->name + nlen - 6U, ".scale") != 0) continue;
        char wname[256];
        if (nlen - 6U + 7U >= sizeof(wname)) continue;
        memcpy(wname, tp->name, nlen - 6U);
        memcpy(wname + nlen - 6U, ".weight", 8U);
        size_t slot = (size_t)(fnv1a_str(wname) & ht_mask);
        while (ht[slot] != -1) {
            if (strcmp(idx.tensors[ht[slot]].name, wname) == 0) {
                int32_t wi = ht[slot];
                partner[wi] = (int32_t)i;
                partner[i]  = wi;
                break;
            }
            slot = (slot + 1U) & ht_mask;
        }
    }
    free(ht);
    ht = NULL;

    /* Step 5: Group tensors by shard file (max 64 shards) & sort by data offset */
    size_t max_shards = 64U;
    size_t n_shards = 0;
    shard_names  = (const char **)malloc(max_shards * sizeof(const char *));
    shard_counts = (uint32_t *)calloc(max_shards, sizeof(uint32_t));
    if (!shard_names || !shard_counts) {
        set_err(err_buf, err_cap, "OOM building shard table");
        rc = -ENOMEM;
        goto fail;
    }

    int32_t *t_shard = (int32_t *)malloc(idx.num_tensors * sizeof(int32_t));
    if (!t_shard) {
        set_err(err_buf, err_cap, "OOM building tensor->shard map");
        rc = -ENOMEM;
        goto fail;
    }
    for (size_t i = 0; i < idx.num_tensors; ++i) {
        const char *sf = idx.tensors[i].shard_file;
        int32_t si = -1;
        for (size_t s = 0; s < n_shards; ++s) {
            if (strcmp(shard_names[s], sf) == 0) { si = (int32_t)s; break; }
        }
        if (si < 0) {
            if (n_shards >= max_shards) {
                size_t ncap = max_shards * 2U;
                const char **nn = (const char **)realloc(shard_names, ncap * sizeof(const char *));
                uint32_t *nc = (uint32_t *)realloc(shard_counts, ncap * sizeof(uint32_t));
                if (!nn || !nc) {
                    if (nn) shard_names = nn;
                    if (nc) shard_counts = nc;
                    free(t_shard);
                    set_err(err_buf, err_cap, "OOM growing shard table");
                    rc = -ENOMEM;
                    goto fail;
                }
                memset(nc + max_shards, 0, (ncap - max_shards) * sizeof(uint32_t));
                shard_names = nn;
                shard_counts = nc;
                max_shards = ncap;
            }
            si = (int32_t)n_shards;
            shard_names[n_shards++] = sf;
        }
        t_shard[i] = si;
        shard_counts[si]++;
    }

    shard_cursor = (uint32_t *)malloc((n_shards + 1U) * sizeof(uint32_t));
    shard_recs   = (ShardSortRec *)malloc(idx.num_tensors * sizeof(ShardSortRec));
    if (!shard_cursor || !shard_recs) {
        free(t_shard);
        set_err(err_buf, err_cap, "OOM building shard record buckets");
        rc = -ENOMEM;
        goto fail;
    }
    shard_cursor[0] = 0;
    for (size_t s = 0; s < n_shards; ++s) {
        shard_cursor[s + 1U] = shard_cursor[s] + shard_counts[s];
    }
    uint32_t *write_pos = (uint32_t *)malloc(n_shards * sizeof(uint32_t));
    if (!write_pos) {
        free(t_shard);
        set_err(err_buf, err_cap, "OOM building shard write cursors");
        rc = -ENOMEM;
        goto fail;
    }
    memcpy(write_pos, shard_cursor, n_shards * sizeof(uint32_t));
    for (size_t i = 0; i < idx.num_tensors; ++i) {
        int32_t si = t_shard[i];
        uint32_t pos = write_pos[si]++;
        shard_recs[pos] = (ShardSortRec){(uint32_t)i, idx.tensors[i].hdr_data_offset};
    }
    free(write_pos);
    free(t_shard);

    /* Step 6: Single-pass streaming through each shard (open at most 1 shard at a time) */
    for (size_t s = 0; s < n_shards; ++s) {
        const uint32_t beg = shard_cursor[s];
        const uint32_t end = shard_cursor[s + 1U];
        const uint32_t cnt = end - beg;

        int any_needed = 0;
        for (uint32_t k = beg; k < end; ++k) {
            if (tensor_is_needed(ctx, &idx.tensors[shard_recs[k].tensor_idx])) {
                any_needed = 1;
                break;
            }
        }

        int fd = -1;
        uint64_t data_off = 0;

        if (!cfg->dry_plan_only && any_needed) {
            qsort(shard_recs + beg, cnt, sizeof(ShardSortRec), cmp_shard_rec);
            plen = snprintf(path, sizeof(path), "%s/%s", cfg->model_dir, shard_names[s]);
            if (plen < 0 || (size_t)plen >= sizeof(path)) {
                set_err(err_buf, err_cap, "shard path too long");
                rc = -ENAMETOOLONG;
                goto fail;
            }
            fd = open(path, O_RDONLY);
            if (fd < 0) {
                rc = -errno;
                set_err(err_buf, err_cap, "open(%s) failed: %d", path, rc);
                goto fail;
            }
            uint8_t len_le[8];
            rc = pread_exact(fd, len_le, 8, 0);
            if (rc != 0) {
                close(fd);
                set_err(err_buf, err_cap, "failed reading header length of %s", path);
                goto fail;
            }
            uint64_t hlen = 0;
            for (int b = 0; b < 8; ++b) hlen |= ((uint64_t)len_le[b]) << (8 * b);
            data_off = 8ULL + hlen;
        }

        for (uint32_t k = beg; k < end; ++k) {
            rc = process_tensor(ctx, &idx, partner, handled, shard_recs[k].tensor_idx, fd, data_off);
            if (rc != 0) {
                if (fd >= 0) close(fd);
                goto fail;
            }
        }

        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    /* Step 7: Verify 100% completeness (zero unpopulated slots) */
    rc = verify_completeness(ctx);
    if (rc != 0) goto fail;

    free(shard_recs);
    free(shard_cursor);
    free(shard_counts);
    free(shard_names);
    free(handled);
    free(partner);
    dsv41_free_index(&idx);
    free(ctx->io_buf_a);
    free(ctx->io_buf_b);
    free(ctx->pack_w_buf);
    free(ctx->pack_s_buf);
    free(ctx);
    return 0;

fail:
    free(shard_recs);
    free(shard_cursor);
    free(shard_counts);
    free(shard_names);
    free(ht);
    free(handled);
    free(partner);
    dsv41_free_index(&idx);
    free(ctx->io_buf_a);
    free(ctx->io_buf_b);
    free(ctx->pack_w_buf);
    free(ctx->pack_s_buf);
    free(ctx);
    dsv41_model_free(out);
    return rc;
}
