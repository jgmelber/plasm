/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/loader/test_dsv41_model_loader.c
 * CPU-Only Verification Suite for E0 TP4 Full Model Loader
 *
 *   Test 1: Full 48-shard dry-plan (96,085/96,085 tensors), 100% WRef slot
 *           closure, 64B alignment & non-overlap audit, exact VRAM/host totals,
 *           and REAL dsv41_plan_step + dsv41_append_draft + dsv41_index_step +
 *           dsv41_kargs_build closure for flags=7 AND flags=15 (PL_FUSE_SHARED)!
 *   Test 2: Real-shard streaming pack into heap RAM for Layers 0, 1, 2, 20, 40
 *           + global weights (embed, head, markov_embed/head, final norms, etc.),
 *           verifying 0xFF-free scales, non-zero packed bytes, finite Engram
 *           gw = q_w * k_w, exact W_SH8_DN & W_MOE_DN padding (0x00 & 127),
 *           WMMA unpack pad integrity, and 0 leaked bytes on dsv41_model_free().
 *   Test 3: Mid-load OOM rollback leak check (0 leaked allocations/bytes).
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "dsv41_model_loader.h"
#include "dsv41_index_step.h"
#include "dsv41_kargs_abi.h"
#include "dsv41_engram_abi.h"

#include <stdbool.h>

/* Prototypes from dsv41_weights.h (avoid dsv41_consts.h / dsv41_engram_abi.h macro clash) */
extern int dsv41_validate_no_nan_e8m0_ex(const uint8_t *scales, size_t n, size_t *out_first_bad_idx);
extern int dsv41_unpack_dense_fp8_wmma(const uint8_t *packed_w, size_t packed_w_len,
                                       const uint8_t *packed_s, size_t packed_s_len,
                                       uint32_t n, uint32_t k,
                                       uint8_t *dst_w, size_t dst_w_cap,
                                       uint8_t *dst_s, size_t dst_s_cap,
                                       bool verify_pad);

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_DIR_DEFAULT "/mnt/data/models/DeepSeek-V4.1-Flash"

/* ---- Virtual Bump Allocator (for Test 1 Dry-Plan & Non-Overlap Audit) ---- */

typedef struct BumpSpan {
    uint64_t lo;
    uint64_t hi;
} BumpSpan;

typedef struct BumpCtx {
    uint64_t cursor_vram[4];
    uint64_t cursor_host;
    uint64_t live_vram_bytes[4];
    uint64_t live_host_bytes;
    int64_t  live_vram_cnt[4];
    int64_t  live_host_cnt;
    uint64_t fail_after_allocs;
    uint64_t total_allocs;

    BumpSpan *spans[5]; /* 0..3 = VRAM ranks, 4 = host */
    size_t    n_spans[5];
    size_t    cap_spans[5];
} BumpCtx;

static void bump_init(BumpCtx *b, uint64_t fail_after) {
    memset(b, 0, sizeof(*b));
    for (int r = 0; r < 4; ++r) {
        b->cursor_vram[r] = 0x100000000000ULL + (uint64_t)r * 0x010000000000ULL;
    }
    b->cursor_host = 0x200000000000ULL;
    b->fail_after_allocs = fail_after;
}

static void bump_free_spans(BumpCtx *b) {
    for (int i = 0; i < 5; ++i) {
        free(b->spans[i]);
        b->spans[i] = NULL;
        b->n_spans[i] = b->cap_spans[i] = 0;
    }
}

static void bump_record_span(BumpCtx *b, int idx, uint64_t lo, size_t bytes) {
    if (b->n_spans[idx] >= b->cap_spans[idx]) {
        size_t nc = (b->cap_spans[idx] == 0) ? 1024U : (b->cap_spans[idx] * 2U);
        BumpSpan *ns = (BumpSpan *)realloc(b->spans[idx], nc * sizeof(BumpSpan));
        assert(ns != NULL);
        b->spans[idx] = ns;
        b->cap_spans[idx] = nc;
    }
    b->spans[idx][b->n_spans[idx]++] = (BumpSpan){lo, lo + (uint64_t)bytes};
}

static uint64_t align_up_256(uint64_t x) {
    return (x + 255ULL) & ~255ULL;
}

static void *bump_alloc_vram(void *vctx, int rank, size_t bytes, uint64_t *out_va) {
    BumpCtx *b = (BumpCtx *)vctx;
    assert(rank >= 0 && rank < 4);
    b->total_allocs++;
    if (b->fail_after_allocs && b->total_allocs > b->fail_after_allocs) {
        *out_va = 0;
        return NULL;
    }
    uint64_t va = align_up_256(b->cursor_vram[rank]);
    b->cursor_vram[rank] = align_up_256(va + (uint64_t)bytes);
    b->live_vram_bytes[rank] += (uint64_t)bytes;
    b->live_vram_cnt[rank]++;
    bump_record_span(b, rank, va, bytes);
    *out_va = va;
    return (void *)(uintptr_t)va; /* sentinel (never dereferenced in dry_plan_only) */
}

static void bump_free_vram(void *vctx, int rank, void *ptr, size_t bytes) {
    BumpCtx *b = (BumpCtx *)vctx;
    (void)ptr;
    assert(rank >= 0 && rank < 4);
    assert(b->live_vram_cnt[rank] > 0);
    assert(b->live_vram_bytes[rank] >= (uint64_t)bytes);
    b->live_vram_cnt[rank]--;
    b->live_vram_bytes[rank] -= (uint64_t)bytes;
}

static void *bump_alloc_host(void *vctx, size_t bytes, uint64_t *out_va) {
    BumpCtx *b = (BumpCtx *)vctx;
    b->total_allocs++;
    if (b->fail_after_allocs && b->total_allocs > b->fail_after_allocs) {
        *out_va = 0;
        return NULL;
    }
    uint64_t va = align_up_256(b->cursor_host);
    b->cursor_host = align_up_256(va + (uint64_t)bytes);
    b->live_host_bytes += (uint64_t)bytes;
    b->live_host_cnt++;
    bump_record_span(b, 4, va, bytes);
    *out_va = va;
    return (void *)(uintptr_t)va;
}

static void bump_free_host(void *vctx, void *ptr, size_t bytes) {
    BumpCtx *b = (BumpCtx *)vctx;
    (void)ptr;
    assert(b->live_host_cnt > 0);
    assert(b->live_host_bytes >= (uint64_t)bytes);
    b->live_host_cnt--;
    b->live_host_bytes -= (uint64_t)bytes;
}

static int cmp_span(const void *a, const void *b) {
    const BumpSpan *sa = (const BumpSpan *)a;
    const BumpSpan *sb = (const BumpSpan *)b;
    if (sa->lo < sb->lo) return -1;
    if (sa->lo > sb->lo) return 1;
    return 0;
}

/* ---- Real Heap Allocator (for Test 2 Real-Shard Streaming Pack) ---- */

typedef struct HeapCtx {
    uint64_t live_vram_bytes[4];
    uint64_t live_host_bytes;
    int64_t  live_vram_cnt[4];
    int64_t  live_host_cnt;
} HeapCtx;

static void *heap_alloc_vram(void *vctx, int rank, size_t bytes, uint64_t *out_va) {
    HeapCtx *h = (HeapCtx *)vctx;
    assert(rank >= 0 && rank < 4);
    void *p = NULL;
    size_t sz = (bytes == 0) ? 256U : bytes;
    if (posix_memalign(&p, 256U, sz) != 0 || !p) {
        *out_va = 0;
        return NULL;
    }
    memset(p, 0xCC, sz); /* poison to catch any unwritten tail bytes! */
    h->live_vram_bytes[rank] += (uint64_t)bytes;
    h->live_vram_cnt[rank]++;
    *out_va = (uint64_t)(uintptr_t)p;
    return p;
}

static void heap_free_vram(void *vctx, int rank, void *ptr, size_t bytes) {
    HeapCtx *h = (HeapCtx *)vctx;
    assert(rank >= 0 && rank < 4);
    assert(h->live_vram_cnt[rank] > 0);
    assert(h->live_vram_bytes[rank] >= (uint64_t)bytes);
    h->live_vram_cnt[rank]--;
    h->live_vram_bytes[rank] -= (uint64_t)bytes;
    free(ptr);
}

static void *heap_alloc_host(void *vctx, size_t bytes, uint64_t *out_va) {
    HeapCtx *h = (HeapCtx *)vctx;
    void *p = NULL;
    size_t sz = (bytes == 0) ? 256U : bytes;
    if (posix_memalign(&p, 256U, sz) != 0 || !p) {
        *out_va = 0;
        return NULL;
    }
    h->live_host_bytes += (uint64_t)bytes;
    h->live_host_cnt++;
    *out_va = (uint64_t)(uintptr_t)p;
    return p;
}

static void heap_free_host(void *vctx, void *ptr, size_t bytes) {
    HeapCtx *h = (HeapCtx *)vctx;
    assert(h->live_host_cnt > 0);
    assert(h->live_host_bytes >= (uint64_t)bytes);
    h->live_host_cnt--;
    h->live_host_bytes -= (uint64_t)bytes;
    free(ptr);
}

/* ---- Test 1: Full 48-Shard Dry-Plan + Real dsv41_kargs_build Closure ---- */

static void test1_full_dry_plan_and_kargs_closure(const char *model_dir) {
    printf("=== Test 1: Full 48-Shard Dry-Plan & Real dsv41_kargs_build Closure ===\n");

    BumpCtx bump;
    bump_init(&bump, 0);
    Dsv41MemOps mem = {
        .ctx        = &bump,
        .alloc_vram = bump_alloc_vram,
        .free_vram  = bump_free_vram,
        .alloc_host = bump_alloc_host,
        .free_host  = bump_free_host,
    };

    Dsv41LoadConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_dir          = model_dir;
    cfg.layer_mask         = 0; /* all 44 slots (L0..43) */
    cfg.dry_plan_only      = 1;
    cfg.skip_engram_tables = 0;
    cfg.max_m              = PL_MAX_M;
    cfg.max_ctx            = 65536U;

    Dsv41Model model;
    char err[512];
    int rc = dsv41_model_load(&cfg, &mem, &model, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "Test 1 FAIL: dsv41_model_load rc=%d err=%s\n", rc, err);
        exit(1);
    }

    printf("  Shards verified:      %u / 48\n", model.shards_verified);
    printf("  Tensors verified:     %u / %u\n", model.tensors_verified, model.tensors_in_index);
    printf("  Tensors loaded:       %u (vision skipped: %u, sum: %u)\n",
           model.tensors_loaded, model.tensors_skipped_vision,
           model.tensors_loaded + model.tensors_skipped_vision);
    printf("  WRef slots populated: %u (across 4 ranks)\n", model.wref_slots_populated);
    for (int r = 0; r < 4; ++r) {
        printf("  Rank %d VRAM: weights=%llu B (%.3f GiB) + idx_scratch=%llu B (%.2f MiB) = %llu B (%.3f GiB)\n",
               r,
               (unsigned long long)model.weight_vram_per_rank[r],
               (double)model.weight_vram_per_rank[r] / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)model.scratch_vram_per_rank[r],
               (double)model.scratch_vram_per_rank[r] / (1024.0 * 1024.0),
               (unsigned long long)model.total_vram_per_rank[r],
               (double)model.total_vram_per_rank[r] / (1024.0 * 1024.0 * 1024.0));
    }
    printf("  Host Engram tables:   %llu B (%.3f GiB / %.3f GB)\n",
           (unsigned long long)model.total_host_engram_bytes,
           (double)model.total_host_engram_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)model.total_host_engram_bytes / 1e9);

    /* Exact checkpoint tensor counts */
    assert(model.shards_verified == 48U);
    assert(model.tensors_in_index == 96085U);
    assert(model.tensors_verified == 96085U);
    assert(model.tensors_loaded + model.tensors_skipped_vision == 96085U);
    assert(model.total_host_engram_bytes == 202758032400ULL);

    /* Verify EVERY (rank, layer, W_ID) slot matches expected mask & 64B alignment */
    uint32_t expected_slots = 0;
    for (int r = 0; r < 4; ++r) {
        for (int L = 0; L < 44; ++L) {
            assert(model.w[r][L][W_NONE].a == 0 && model.w[r][L][W_NONE].b == 0 &&
                   model.w[r][L][W_NONE].c == 0 && model.w[r][L][W_NONE].d == 0);
            for (int wt = 1; wt < W_COUNT; ++wt) {
                uint64_t sz[4] = {0};
                uint32_t mask = dsv41_model_expected_wref_fields(L, (Dsv41Weight)wt, 1, sz);
                const uint64_t vals[4] = {
                    model.w[r][L][wt].a, model.w[r][L][wt].b,
                    model.w[r][L][wt].c, model.w[r][L][wt].d
                };
                if (mask) expected_slots++;
                for (int j = 0; j < 4; ++j) {
                    if ((mask >> (unsigned)j) & 1u) {
                        assert(vals[j] != 0ULL);
                        assert((vals[j] & 63ULL) == 0ULL);
                    } else {
                        assert(vals[j] == 0ULL);
                    }
                }
            }
        }
        /* Draft weights alignment */
        assert(model.draft_weights[r].embed != NULL && (((uintptr_t)model.draft_weights[r].embed) & 63ULL) == 0);
        assert(model.draft_weights[r].head != NULL && (((uintptr_t)model.draft_weights[r].head) & 63ULL) == 0);
        assert(model.draft_weights[r].main_norm != NULL && (((uintptr_t)model.draft_weights[r].main_norm) & 63ULL) == 0);
        assert(model.draft_weights[r].kv_norm != NULL && (((uintptr_t)model.draft_weights[r].kv_norm) & 63ULL) == 0);
        assert(model.draft_weights[r].markov_embed != NULL && (((uintptr_t)model.draft_weights[r].markov_embed) & 63ULL) == 0);
        assert(model.draft_weights[r].markov_head != NULL && (((uintptr_t)model.draft_weights[r].markov_head) & 63ULL) == 0);
        assert(model.draft_weights[r].confidence != NULL && (((uintptr_t)model.draft_weights[r].confidence) & 63ULL) == 0);

        /* Engram base: shared host table_w/s, distinct per-rank VRAM gw */
        for (int j = 0; j < 2; ++j) {
            assert(model.engram_base[r].table_w[j] == model.engram_base[0].table_w[j]);
            assert(model.engram_base[r].table_s[j] == model.engram_base[0].table_s[j]);
            assert(model.engram_base[r].table_w[j] != 0ULL && (model.engram_base[r].table_w[j] & 63ULL) == 0);
            assert(model.engram_base[r].table_s[j] != 0ULL && (model.engram_base[r].table_s[j] & 63ULL) == 0);
            assert(model.engram_base[r].gw[j] != 0ULL && (model.engram_base[r].gw[j] & 63ULL) == 0);
            if (r > 0) assert(model.engram_base[r].gw[j] != model.engram_base[0].gw[j]);
        }
        assert(model.idx_score_va[r] != 0ULL && (model.idx_score_va[r] & 63ULL) == 0);
        assert(model.idx_cand_va[r] != 0ULL && (model.idx_cand_va[r] & 63ULL) == 0);
    }
    assert(model.wref_slots_populated == expected_slots);

    /* Non-overlap audit across ALL allocations on every rank & host */
    for (int i = 0; i < 5; ++i) {
        qsort(bump.spans[i], bump.n_spans[i], sizeof(BumpSpan), cmp_span);
        for (size_t k = 1; k < bump.n_spans[i]; ++k) {
            assert(bump.spans[i][k - 1].hi <= bump.spans[i][k].lo);
        }
    }
    printf("  Alignment & non-overlap audit PASS (spans per rank: %zu, host: %zu)\n",
           bump.n_spans[0], bump.n_spans[4]);

    /* Verify idx_score_words >= real dsv41_index_size() at ctx=65536 and ctx=1048576 */
    {
        static uint32_t dummy_pids[65536];
        for (uint32_t i = 0; i < 65536; ++i) dummy_pids[i] = i;
        Dsv41IndexRun runs16[16];
        for (int q = 0; q < 16; ++q) {
            runs16[q] = (Dsv41IndexRun){dummy_pids, dummy_pids, 4096U, 65530U, 6U, 0, 0, 0};
        }
        for (uint32_t ph = 0; ph < 3; ++ph) {
            Dsv41IndexSize z;
            assert(dsv41_index_size(runs16, 16, ph, &z) == 0);
            assert(model.idx_score_words >= z.words);
        }
        uint32_t w_1m = 0;
        size_t b_1m = dsv41_model_calc_idx_score_bytes(96, 1048576, &w_1m);
        for (int q = 0; q < 16; ++q) {
            runs16[q] = (Dsv41IndexRun){dummy_pids, dummy_pids, 65536U, 1048570U, 6U, 0, 0, 0};
        }
        for (uint32_t ph = 0; ph < 3; ++ph) {
            Dsv41IndexSize z;
            assert(dsv41_index_size(runs16, 16, ph, &z) == 0);
            assert(w_1m >= z.words);
        }
        printf("  Index scratch sizing PASS (ctx=64K: %zu B / %u words; ctx=1M: %zu B / %u words)\n",
               model.idx_score_bytes, model.idx_score_words, b_1m, w_1m);
    }

    /* REAL dsv41_plan_step + dsv41_append_draft + dsv41_index_step + dsv41_kargs_build closure! */
    static Dsv41Plan base_plan, exp_plan;
    static Dsv41Arena arena;
    static _Alignas(64) Dsv41IndexBound idx_bound;
    static _Alignas(64) uint8_t kargs_buf[512 * 1024];
    static uint32_t kargs_off[PL_MAX_LAUNCH], kargs_grid[PL_MAX_LAUNCH];
    static uint32_t pids_tbl[16][4096];
    static _Alignas(64) Dsv41IndexTile tiles_buf[16 * 2048];
    float *rot_host = (float *)calloc(65536U, 64U * sizeof(float));
    assert(rot_host != NULL);
    for (int q = 0; q < 16; ++q) {
        for (uint32_t t = 0; t < 4096; ++t) pids_tbl[q][t] = t * 16U + (uint32_t)q;
    }

    assert(dsv41_arena_init(&arena, PL_MAX_M, dsv41_moe_tasks_bound(PL_MAX_M)) == 0);

    const uint32_t flag_sets[2] = {
        PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE,                  /* flags = 7 */
        PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED  /* flags = 15 */
    };
    const uint32_t test_M = 24U, test_B = 4U; /* 4 requests x 6 verify rows */

    uint32_t total_kargs_checked = 0;
    for (int fi = 0; fi < 2; ++fi) {
        const uint32_t fl = flag_sets[fi];
        assert(dsv41_plan_step(&base_plan, test_M, fl) == 0);
        assert(dsv41_append_draft(&base_plan, test_M, test_B, 0) == 0);
        const char *why = "";
        assert(dsv41_plan_check(&base_plan, &arena, &why) == 0);

        for (int r = 0; r < 4; ++r) {
            Dsv41Bind bd;
            memset(&bd, 0, sizeof(bd));
            bd.rank = r;
            for (int q = 0; q < 4; ++q) {
                bd.arena_va[q] = 0x300000000000ULL + (uint64_t)q * 0x100000000ULL;
            }
            for (int b = 1; b < B_COUNT; ++b) {
                if (!arena.size[b]) bd.ext[b] = 0x400000000000ULL + (uint64_t)b * 0x10000000ULL;
            }
            bd.ext[B_IDX_SCORE] = model.idx_score_va[r];
            bd.rot[0] = 0x500000000000ULL;
            bd.rot[1] = 0x500010000000ULL;
            bd.first_coef  = 0x500020000000ULL;
            bd.zero_stream = 0x500030000000ULL;

            /* Synthetic KV pools (owned by dsv41_kvmem_init in server) */
            for (int L = 0; L < PL_LAYERS; ++L) {
                bd.pool[L].swa_kv = 0x600000000000ULL + (uint64_t)L * 0x1000000ULL;
                bd.pool[L].swa_sc = bd.pool[L].swa_kv + 0x800000ULL;
                if (dsv41_layer_ratio(L)) {
                    bd.pool[L].comp_kv = 0x610000000000ULL + (uint64_t)L * 0x1000000ULL;
                    bd.pool[L].comp_sc = bd.pool[L].comp_kv + 0x800000ULL;
                }
                if (dsv41_layer_owner(L)) {
                    bd.pool[L].prev_v = 0x620000000000ULL + (uint64_t)L * 0x400000ULL;
                    bd.pool[L].prev_g = (dsv41_layer_ratio(L) == 2) ? (bd.pool[L].prev_v + 0x200000ULL) : 0ULL;
                }
            }
            for (int c = 0; c < 3; ++c) {
                bd.csr[c].indptr_prefix  = 0x630000000000ULL + (uint64_t)c * 0x100000ULL;
                bd.csr[c].indices_prefix = bd.csr[c].indptr_prefix + 0x10000ULL;
                bd.csr[c].indptr_extend  = bd.csr[c].indptr_prefix + 0x20000ULL;
                bd.csr[c].indices_extend = bd.csr[c].indptr_prefix + 0x30000ULL;
                bd.csr[c].total_pages    = 4096;
                bd.csr[c].total_tokens   = 4096;
            }

            /* Bind REAL loader outputs directly! */
            bd.w = model.w[r];

            Dsv41DraftInputs din;
            memset(&din, 0, sizeof(din));
            din.weights  = model.draft_weights[r];
            din.capacity = 4096U;
            din.parity   = 0;
            din.batch    = test_B;
            for (int k = 0; k < 3; ++k) {
                din.kv[k] = 0x640000000000ULL + (uint64_t)k * 0x2000000ULL;
                din.ks[k] = din.kv[k] + 0x1000000ULL;
            }
            bd.draft = &din;

            Dsv41EngramBind eb = model.engram_base[r];
            eb.row_ids[0] = 0x650000000000ULL;
            eb.row_ids[1] = 0x650001000000ULL;
            eb.mask       = 0;
            bd.engram = &eb;

            /* Bind index step (runs at ctx = 20000 to exercise ratio-2, source, reindex + candidates!) */
            Dsv41IndexRun runs[4];
            Dsv41TailState states[4];
            for (uint32_t q = 0; q < test_B; ++q) {
                runs[q] = (Dsv41IndexRun){pids_tbl[q], pids_tbl[q], 4096U, 20001U + q * 2U, 6U, 0, 0, 0};
                states[q] = (Dsv41TailState){4U * q, 4U, 4U * q, 1U};
            }
            Dsv41IndexSetup iset;
            memset(&iset, 0, sizeof(iset));
            iset.runs            = runs;
            iset.count           = test_B;
            iset.pages           = 65536U;
            iset.states          = states;
            iset.slots           = 64U;
            iset.tiles           = tiles_buf;
            iset.tile_count      = (uint32_t)(sizeof(tiles_buf) / sizeof(tiles_buf[0]));
            iset.words           = model.idx_score_words;
            iset.candidates      = (Dsv41IndexCandidates *)(uintptr_t)model.idx_cand_va[r];
            iset.candidate_count = model.idx_cand_count;
            iset.rot             = rot_host;
            iset.rot_rows        = 65536U;
            for (int o = 0; o < 4; ++o) {
                iset.index_k[o]  = 0x660000000000ULL + (uint64_t)o * 0x10000000ULL;
                iset.index_ks[o] = iset.index_k[o] + 0x8000000ULL;
            }

            assert(dsv41_index_step(&base_plan, &exp_plan, &arena, &bd, &iset, &idx_bound) == 0);
            uint32_t unbuilt = 9999;
            int krc = dsv41_kargs_build(&exp_plan, &arena, &bd, kargs_buf, sizeof(kargs_buf),
                                        kargs_off, kargs_grid, &unbuilt, &why);
            if (krc != 0) {
                fprintf(stderr, "Test 1 FAIL: dsv41_kargs_build(flags=%u, rank=%d) failed: %s\n",
                        fl, r, why);
                exit(1);
            }
            assert(unbuilt == 0U);

            /* Spot-verify emitted kernarg weight pointers match model.w[r] */
            for (uint32_t i = 0; i < exp_plan.n; ++i) {
                const Dsv41Launch *l = &exp_plan.l[i];
                const uint8_t *kp = kargs_buf + kargs_off[i];
                if (l->kernel >= K_GEMM_M1 && l->kernel <= K_GEMM_M6) {
                    const GemmKargs *g = (const GemmKargs *)kp;
                    assert((uint64_t)(uintptr_t)g->wp == model.w[r][l->wl][l->wt].a);
                    assert((uint64_t)(uintptr_t)g->ws == model.w[r][l->wl][l->wt].b);
                } else if (l->kernel == K_MOE_GU_SH) {
                    const Dsv41MoeGuSharedArgs *g = (const Dsv41MoeGuSharedArgs *)kp;
                    assert(g->base.w1_fp4 == model.w[r][l->wl][W_MOE_GU].a);
                    assert(g->sh_w1_ptr   == model.w[r][l->wl][W_SH8_GU].a);
                    assert(g->sh_w1s_ptr  == model.w[r][l->wl][W_SH8_GU].b);
                    assert(g->sh_w3_ptr   == model.w[r][l->wl][W_SH8_GU].c);
                    assert(g->sh_w3s_ptr  == model.w[r][l->wl][W_SH8_GU].d);
                } else if (l->kernel == K_MOE_DN_SH) {
                    const Dsv41MoeDnSharedArgs *d = (const Dsv41MoeDnSharedArgs *)kp;
                    assert(d->base.w2_fp4 == model.w[r][l->wl][W_MOE_DN].a);
                    assert(d->sh_w2_ptr   == model.w[r][l->wl][W_SH8_DN].a);
                    assert(d->sh_w2s_ptr  == model.w[r][l->wl][W_SH8_DN].b);
                } else if (l->kernel == K_ENGRAM_GATHER) {
                    const Dsv41EngramGatherArgs *eg = (const Dsv41EngramGatherArgs *)kp;
                    const int ej = (l->layer == 14);
                    assert((uint64_t)(uintptr_t)eg->table_w == model.engram_base[r].table_w[ej]);
                    assert((uint64_t)(uintptr_t)eg->table_s == model.engram_base[r].table_s[ej]);
                } else if (l->kernel == K_ENGRAM_GATE) {
                    const Dsv41EngramGateArgs *eg = (const Dsv41EngramGateArgs *)kp;
                    const int ej = (l->layer == 14);
                    assert((uint64_t)(uintptr_t)eg->gw == model.engram_base[r].gw[ej]);
                }
                total_kargs_checked++;
            }
        }
        printf("  dsv41_kargs_build closure flags=%-2u (all 4 ranks, %u launches/rank, unbuilt=0): PASS\n",
               fl, exp_plan.n);
    }

    free(rot_host);
    dsv41_model_free(&model);
    for (int r = 0; r < 4; ++r) {
        assert(bump.live_vram_cnt[r] == 0);
        assert(bump.live_vram_bytes[r] == 0);
    }
    assert(bump.live_host_cnt == 0);
    assert(bump.live_host_bytes == 0);
    bump_free_spans(&bump);
    printf("  Test 1 PASS (%u total launch kernargs verified, 0 leaks)!\n\n", total_kargs_checked);
}

/* ---- Helpers for Test 2 Verification ---- */

static int has_nonzero_byte(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return 1;
    }
    return 0;
}

static void check_scale_clean_and_nz(const uint8_t *s, size_t n, const char *label) {
    size_t bad = SIZE_MAX;
    if (dsv41_validate_no_nan_e8m0_ex(s, n, &bad) != 0) {
        fprintf(stderr, "Test 2 FAIL: 0xFF E8M0 scale in %s at idx %zu\n", label, bad);
        exit(1);
    }
    if (!has_nonzero_byte(s, n)) {
        fprintf(stderr, "Test 2 FAIL: all-zero scales in %s\n", label);
        exit(1);
    }
}

/* ---- Test 2: Real-Shard Streaming Pack into Heap RAM ---- */

static void test2_real_shard_streaming_pack(const char *model_dir) {
    printf("=== Test 2: Real-Shard Streaming Pack into Heap RAM (Layers 0,1,2,20,40 + Globals) ===\n");

    HeapCtx heap;
    memset(&heap, 0, sizeof(heap));
    Dsv41MemOps mem = {
        .ctx        = &heap,
        .alloc_vram = heap_alloc_vram,
        .free_vram  = heap_free_vram,
        .alloc_host = heap_alloc_host,
        .free_host  = heap_free_host,
    };

    const uint64_t lmask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 20) | (1ULL << 40);
    Dsv41LoadConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_dir          = model_dir;
    cfg.layer_mask         = lmask;
    cfg.dry_plan_only      = 0;
    cfg.skip_engram_tables = 1; /* skip 202.76 GB host tables, still load L1 wkv & gw! */
    cfg.max_m              = PL_MAX_M;
    cfg.max_ctx            = 65536U;

    Dsv41Model model;
    char err[512];
    int rc = dsv41_model_load(&cfg, &mem, &model, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "Test 2 FAIL: dsv41_model_load rc=%d err=%s\n", rc, err);
        exit(1);
    }

    printf("  Loaded %u real tensors into heap RAM (rank 0 VRAM = %.3f GiB, total 4 ranks = %.3f GiB)\n",
           model.tensors_loaded,
           (double)model.total_vram_per_rank[0] / (1024.0 * 1024.0 * 1024.0),
           (double)(model.total_vram_per_rank[0] * 4ULL) / (1024.0 * 1024.0 * 1024.0));

    const int loaded_layers[5] = {0, 1, 2, 20, 40};
    uint8_t *unpack_w = (uint8_t *)malloc(5120U * 640U);
    uint8_t *unpack_s = (uint8_t *)malloc(160U * 20U);
    assert(unpack_w && unpack_s);

    for (int li = 0; li < 5; ++li) {
        const int L = loaded_layers[li];
        const uint32_t E = (L >= 40) ? 128U : 384U;

        for (int r = 0; r < 4; ++r) {
            /* 1. Dense FP8 weights & scales: zero 0xFF + non-zero packed bytes */
            const Dsv41Weight dense_w[] = {W_WQKV_A, W_WQ_B, W_WO_A, W_WO_B, W_SH_GU, W_SH_DN};
            for (size_t di = 0; di < sizeof(dense_w) / sizeof(dense_w[0]); ++di) {
                uint64_t sz[4] = {0};
                dsv41_model_expected_wref_fields(L, dense_w[di], 1, sz);
                const uint8_t *wp = (const uint8_t *)(uintptr_t)model.w[r][L][dense_w[di]].a;
                const uint8_t *sp = (const uint8_t *)(uintptr_t)model.w[r][L][dense_w[di]].b;
                assert(has_nonzero_byte(wp, (size_t)sz[0]));
                check_scale_clean_and_nz(sp, (size_t)sz[1], "dense_fp8");
            }

            /* 2. W_SH_DN exact WMMA unpack & pad verification (K576 -> 640: 0x00 & 127) */
            assert(dsv41_unpack_dense_fp8_wmma(
                       (const uint8_t *)(uintptr_t)model.w[r][L][W_SH_DN].a, 5120U * 640U,
                       (const uint8_t *)(uintptr_t)model.w[r][L][W_SH_DN].b, 160U * 20U,
                       5120U, 576U, unpack_w, 5120U * 576U, unpack_s, 160U * 18U, true) == 0);

            /* 3. W_SH8_GU & W_SH8_DN (PL_FUSE_SHARED raw row-major FP8 + exact pad cols) */
            check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_GU].b, 18U * 160U, "W_SH8_GU.w1s");
            check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_GU].d, 18U * 160U, "W_SH8_GU.w3s");
            assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_GU].a, 576U * 5120U));
            assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_GU].c, 576U * 5120U));

            const uint8_t *sh8_dn_w = (const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_DN].a;
            const uint8_t *sh8_dn_s = (const uint8_t *)(uintptr_t)model.w[r][L][W_SH8_DN].b;
            check_scale_clean_and_nz(sh8_dn_s, 160U * 20U, "W_SH8_DN.s");
            /* Verify exact match between W_SH_DN unpacked weights/scales and W_SH8_DN active cols,
             * AND exact 0x00 data pad (cols 576..639) + neutral 127 scale pad (cols 18..19)! */
            for (uint32_t row = 0; row < 5120U; ++row) {
                const uint8_t *dr = sh8_dn_w + (size_t)row * 640U;
                assert(memcmp(dr, unpack_w + (size_t)row * 576U, 576U) == 0);
                for (uint32_t col = 576U; col < 640U; ++col) {
                    assert(dr[col] == 0x00U);
                }
            }
            for (uint32_t sr = 0; sr < 160U; ++sr) {
                const uint8_t *ds = sh8_dn_s + (size_t)sr * 20U;
                assert(memcmp(ds, unpack_s + (size_t)sr * 18U, 18U) == 0);
                assert(ds[18] == 127U && ds[19] == 127U);
            }

            /* 4. Routed MoE FP4 (W_MOE_GU & W_MOE_DN): 0xFF-free scales, non-zero, exact w2 pad */
            check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_MOE_GU].b,
                                     (size_t)E * 576U * 160U, "W_MOE_GU.w1s");
            check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_MOE_GU].d,
                                     (size_t)E * 576U * 160U, "W_MOE_GU.w3s");
            check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_MOE_DN].b,
                                     (size_t)E * 5120U * 20U, "W_MOE_DN.w2s");
            /* Spot-check expert 0 & last expert w2 K576->640 padding (bytes 288..319=0x00, cols 18..19=127) */
            const uint32_t check_exps[2] = {0U, E - 1U};
            for (int ce = 0; ce < 2; ++ce) {
                const uint32_t e = check_exps[ce];
                const uint8_t *ew = (const uint8_t *)(uintptr_t)model.w[r][L][W_MOE_DN].a + (size_t)e * 5120U * 320U;
                const uint8_t *es = (const uint8_t *)(uintptr_t)model.w[r][L][W_MOE_DN].b + (size_t)e * 5120U * 20U;
                assert(has_nonzero_byte(ew, 5120U * 288U));
                for (uint32_t row = 0; row < 5120U; ++row) {
                    const uint8_t *wr = ew + (size_t)row * 320U;
                    const uint8_t *sr = es + (size_t)row * 20U;
                    for (uint32_t b = 288U; b < 320U; ++b) assert(wr[b] == 0x00U);
                    assert(sr[18] == 127U && sr[19] == 127U);
                }
            }

            /* 5. Layer-specific checks: Engram L1, Compressor L2/L20, Indexer L2/L20, DSpark L40 */
            if (L == 1) {
                check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][1][W_ENG_WKV].b,
                                         800U * 192U, "L1 W_ENG_WKV.s");
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][1][W_ENG_WKV].a,
                                        25600U * 6144U));
                /* Verify pre-multiplied gw[0] [4, 5120] FP32 is 100% finite, non-zero, identical across ranks */
                const float *gw = (const float *)(uintptr_t)model.engram_base[r].gw[0];
                const float *gw0 = (const float *)(uintptr_t)model.engram_base[0].gw[0];
                int nz_gw = 0;
                for (size_t i = 0; i < 4U * 5120U; ++i) {
                    assert(isfinite(gw[i]));
                    if (gw[i] != 0.0f) nz_gw = 1;
                }
                assert(nz_gw);
                if (r > 0) assert(memcmp(gw, gw0, 4U * 5120U * sizeof(float)) == 0);
            }
            if (L == 2 || L == 20) {
                const uint32_t G = (L == 2) ? 2U : 1U;
                const uint8_t *cw = (const uint8_t *)(uintptr_t)model.w[r][L][W_COMP].a;
                const uint8_t *cs = (const uint8_t *)(uintptr_t)model.w[r][L][W_COMP].b;
                check_scale_clean_and_nz(cs, (size_t)G * 16U * 160U, "W_COMP.s");
                for (uint32_t g = 0; g < G; ++g) {
                    assert(has_nonzero_byte(cw + (size_t)g * 512U * 5120U, 512U * 5120U));
                    assert(dsv41_unpack_dense_fp8_wmma(
                               cw + (size_t)g * 512U * 5120U, 512U * 5120U,
                               cs + (size_t)g * 16U * 160U, 16U * 160U,
                               512U, 5120U, unpack_w, 512U * 5120U, unpack_s, 16U * 160U, true) == 0);
                }
                check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][L][W_INDEX_Q].b,
                                         128U * 40U, "W_INDEX_Q.s");
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_INDEX_Q].a, 4096U * 1280U));
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_INDEX_Q].c, 32U * 5120U * 2U));
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_INDEX_K].a, 128U * 512U * 2U));
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][L][W_INDEX_K].b, 128U * 2U));
            }
            if (L == 40) {
                check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][40][W_DPROJ].b,
                                         160U * 480U, "W_DPROJ.s");
                assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][40][W_DPROJ].a, 5120U * 15360U));
                check_scale_clean_and_nz((const uint8_t *)(uintptr_t)model.w[r][40][W_DKV].b,
                                         48U * 160U, "W_DKV.s");
                /* Verify all 3 stacked mtp.{0,1,2}.attn.wkv slices in W_DKV are non-zero! */
                for (uint32_t m = 0; m < 3U; ++m) {
                    assert(has_nonzero_byte(
                        (const uint8_t *)(uintptr_t)model.w[r][40][W_DKV].a + (size_t)m * 512U * 5120U,
                        512U * 5120U));
                }
            }
        }
    }

    /* 6. Global weights: embed, head, markov_embed (replicated!), markov_head (sharded!), final norms */
    for (int r = 0; r < 4; ++r) {
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].embed, 32320U * 5120U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].head, 32320U * 5120U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].markov_embed, 129280U * 256U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].markov_head, 32320U * 256U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].main_norm, 5120U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].kv_norm, 3U * 512U * 2U));
        assert(has_nonzero_byte((const uint8_t *)model.draft_weights[r].confidence, 5376U * 2U));
        assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][40][W_FINAL].d, 5120U * 2U));
        assert(has_nonzero_byte((const uint8_t *)(uintptr_t)model.w[r][43][W_FINAL].d, 5120U * 2U));
        if (r > 0) {
            /* markov_embed is REPLICATED across ranks; embed/head/markov_head are TP4 SHARDED */
            assert(memcmp(model.draft_weights[r].markov_embed,
                          model.draft_weights[0].markov_embed,
                          129280U * 256U * 2U) == 0);
            assert(memcmp(model.draft_weights[r].embed,
                          model.draft_weights[0].embed,
                          4096U) != 0);
        }
    }

    free(unpack_w);
    free(unpack_s);

    dsv41_model_free(&model);
    for (int r = 0; r < 4; ++r) {
        assert(heap.live_vram_cnt[r] == 0);
        assert(heap.live_vram_bytes[r] == 0);
    }
    assert(heap.live_host_cnt == 0);
    assert(heap.live_host_bytes == 0);
    printf("  Test 2 PASS (0 0xFF scales, all packed/pad/gw/global checks verified, 0 leaked bytes)!\n\n");
}

/* ---- Test 3: OOM Error-Path Cleanup Verification ---- */

static void test3_oom_rollback(const char *model_dir) {
    printf("=== Test 3: Mid-Load OOM Rollback Leak Check ===\n");
    BumpCtx bump;
    bump_init(&bump, 500ULL); /* fail after 500 allocations */
    Dsv41MemOps mem = {
        .ctx        = &bump,
        .alloc_vram = bump_alloc_vram,
        .free_vram  = bump_free_vram,
        .alloc_host = bump_alloc_host,
        .free_host  = bump_free_host,
    };
    Dsv41LoadConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_dir          = model_dir;
    cfg.dry_plan_only      = 1;
    cfg.skip_header_verify = 1; /* fast rollback check */

    Dsv41Model model;
    char err[256];
    int rc = dsv41_model_load(&cfg, &mem, &model, err, sizeof(err));
    assert(rc < 0);
    assert(err[0] != '\0');
    for (int r = 0; r < 4; ++r) {
        assert(bump.live_vram_cnt[r] == 0);
        assert(bump.live_vram_bytes[r] == 0);
    }
    assert(bump.live_host_cnt == 0);
    assert(bump.live_host_bytes == 0);
    bump_free_spans(&bump);
    printf("  Test 3 PASS (error caught: \"%s\", 0 leaked allocations/bytes)!\n\n", err);
}

int main(int argc, char **argv) {
    const char *model_dir = (argc > 1) ? argv[1] : MODEL_DIR_DEFAULT;
    test1_full_dry_plan_and_kargs_closure(model_dir);
    test2_real_shard_streaming_pack(model_dir);
    test3_oom_rollback(model_dir);
    printf("DSV41_MODEL_LOADER_ALL_OK\n");
    return 0;
}
