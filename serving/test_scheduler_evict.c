// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_scheduler_evict.c
 * Regression test for sched_ensure_pages -> radix_evict_lru target semantics.
 *
 * Pure CPU test — zero GPU access required.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define KV_PAGE_SIZE   16u
#define SCHED_MAX_REQS 128u

typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages;
    uint32_t  free_top;
    uint32_t  alloc_count;
    uint32_t  _pad;
} KvPool;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx, pid_full, pid_swa, ref_cnt, child_cnt, tok_arena_off;
    uint32_t lru_full_prev, lru_full_next, lru_swa_prev, lru_swa_next;
    uint64_t last_access_step;
    uint32_t flags, _pad;
} RadixNode;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx, node_idx;
} RadixHashSlot;

typedef struct {
    RadixNode     *nodes;
    RadixHashSlot *hash_tbl;
    uint32_t      *tok_arena;
    uint32_t      *node_free_stack;
    KvPool        *full_pool;
    KvPool        *swa_pool;
    uint32_t       max_nodes, hash_cap, hash_mask, node_free_top, live_nodes;
    uint32_t       lru_head, lru_tail, lru_count;
    uint64_t       access_step;
    uint32_t       hash_tombstones, hash_entries;
    uint64_t       stat_hits, stat_lookups, stat_evictions, _pad;
} RadixTree;

typedef struct {
    uint32_t tok_offset, seq_pos, req_slot, tile_m;
} AttnTileDesc;

typedef struct {
    void      *reqs, *bt_full, *bt_swa;
    KvPool    *full_pool, *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs, max_pages_req, token_budget, default_draft_b;
} SchedConfig;

typedef struct {
    uint64_t  req_id;
    uint32_t  state, slot_idx, prompt_len, prefill_done, seq_len, max_new_toks;
    uint32_t  gen_toks, draft_b, radix_tail_node, radix_hit_pages, n_pages_alloc;
    uint32_t  pending_toks, last_tok_start, flags;
    uint32_t *tok_buf_ptr;
    uint64_t  admit_step;
    uint32_t  draft_toks[8];
    uint32_t  committed_pages;
    uint32_t  _pad[3];
} SchedReq;

typedef struct {
    uint32_t      M_total, M_pad16, n_decode_reqs, n_prefill_reqs;
    uint32_t      n_decode_toks, n_prefill_toks, n_lmhead_toks, n_attn_tiles;
    uint32_t      preempted_count, _pad0;
    uint64_t     *tok_meta_ptr;
    AttnTileDesc *attn_tiles_ptr;
    uint32_t     *q_offsets_ptr;
    uint32_t     *seq_lens_ptr;
    uint32_t      req_slots[SCHED_MAX_REQS];
    uint32_t      req_tok_start[SCHED_MAX_REQS];
    uint32_t      req_tok_count[SCHED_MAX_REQS];
} SchedBatch;

typedef struct {
    SchedReq  *reqs;
    uint32_t  *bt_full, *bt_swa;
    KvPool    *full_pool, *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs, max_pages_req, token_budget, default_draft_b;
    uint32_t   n_active, n_waiting, n_finished_total, n_preemptions;
    uint64_t   step_counter, stat_radix_hits, stat_prefill_toks, stat_decode_toks;
    uint64_t   stat_swa_evicted, stat_radix_commits;
} Scheduler;

_Static_assert(sizeof(KvPool) == 32, "KvPool must be 32 bytes");
_Static_assert(sizeof(RadixNode) == 64, "RadixNode must be 64 bytes");
_Static_assert(sizeof(RadixTree) == 128, "RadixTree must be 128 bytes");
_Static_assert(sizeof(SchedReq) == 128, "SchedReq must be 128 bytes");
_Static_assert(sizeof(Scheduler) == 128, "Scheduler must be 128 bytes");

extern void     kv_pool_init(KvPool *p, uint32_t n, void *arena);
extern int32_t  kv_pool_alloc(KvPool *p);
extern int32_t  kv_pool_release(KvPool *p, uint32_t pid);
extern uint32_t kv_pool_free_count(const KvPool *p);
extern int32_t  radix_init(RadixTree *t, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena, KvPool *full, KvPool *swa);
extern int32_t  radix_insert(RadixTree *t, const uint32_t *toks, uint32_t n_toks,
                             const uint32_t *full_pages, const uint32_t *swa_pages);
extern int32_t  sched_init(Scheduler *s, const SchedConfig *cfg);
extern int32_t  sched_submit_req(Scheduler *s, uint64_t req_id, const uint32_t *tok_buf,
                                 uint32_t prompt_len, uint32_t max_new_toks, uint32_t draft_b);
extern uint32_t sched_build_batch(Scheduler *s, SchedBatch *batch);

/*
 * Pool has 8 pages: 4 free + 4 unpinned LRU cached in RadixTree.
 * A 96-token prompt needs 6 pages (need_pages = 6 > free = 4, deficit = 2 <= free = 4).
 * sched_ensure_pages must pass total required free pages (6) to radix_evict_lru so
 * 2 LRU pages are evicted and the full 96-token prompt schedules without throttling.
 */
static void test_evict_target_total_free(void) {
    const uint32_t N_PAGES = 8, MAX_NODES = 32, HASH_CAP = 64, MAX_REQS = 8, MAX_P_REQ = 16;
    KvPool full_pool, swa_pool;
    uint8_t full_arena[8 * 6], swa_arena[8 * 6];
    kv_pool_init(&full_pool, N_PAGES, full_arena);
    kv_pool_init(&swa_pool, N_PAGES, swa_arena);

    RadixTree radix;
    uint8_t radix_arena[32 * 132 + 64 * 16];
    assert(radix_init(&radix, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    uint32_t cached_toks[64], f_pids[4], s_pids[4];
    for (uint32_t i = 0; i < 64; i++) cached_toks[i] = 1000u + i;
    for (uint32_t i = 0; i < 4; i++) {
        f_pids[i] = (uint32_t)kv_pool_alloc(&full_pool);
        s_pids[i] = (uint32_t)kv_pool_alloc(&swa_pool);
    }
    assert(radix_insert(&radix, cached_toks, 64, f_pids, s_pids) >= 0);
    for (uint32_t i = 0; i < 4; i++) {
        assert(kv_pool_release(&full_pool, f_pids[i]) == 0);
        assert(kv_pool_release(&swa_pool, s_pids[i]) == 0);
    }
    assert(kv_pool_free_count(&full_pool) == 4);
    assert(kv_pool_free_count(&swa_pool) == 4);

    SchedReq reqs[8];
    uint32_t bt_full[8 * 16], bt_swa[8 * 16];
    SchedConfig cfg = {
        .reqs = reqs, .bt_full = bt_full, .bt_swa = bt_swa,
        .full_pool = &full_pool, .swa_pool = &swa_pool, .radix = &radix,
        .max_reqs = MAX_REQS, .max_pages_req = MAX_P_REQ,
        .token_budget = 256, .default_draft_b = 1,
    };
    Scheduler sched;
    assert(sched_init(&sched, &cfg) == 0);

    uint32_t prompt[96];
    for (uint32_t i = 0; i < 96; i++) prompt[i] = 5000u + i;
    assert(sched_submit_req(&sched, 1, prompt, 96, 4, 1) == 0);

    uint64_t tok_meta[256];
    AttnTileDesc tiles[64];
    SchedBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.tok_meta_ptr = tok_meta;
    batch.attn_tiles_ptr = tiles;

    uint32_t m_total = sched_build_batch(&sched, &batch);
    if (radix.stat_evictions < 2 || m_total != 96) {
        fprintf(stderr, "FAIL: evictions=%llu (expected >=2), M_total=%u (expected 96)\n",
                (unsigned long long)radix.stat_evictions, m_total);
        assert(radix.stat_evictions >= 2 && m_total == 96);
    }
    assert(kv_pool_free_count(&full_pool) == 0);
    assert(kv_pool_free_count(&swa_pool) == 0);
    assert(radix.live_nodes == 2);
    printf("PASS: test_evict_target_total_free (evicted=%llu, M_total=%u, live_nodes=%u)\n",
           (unsigned long long)radix.stat_evictions, m_total, radix.live_nodes);
}

/* Asymmetric pressure: full_pool has 4 free (needs 6), swa_pool already has 8 free. */
static void test_evict_asymmetric_pools(void) {
    const uint32_t N_FULL = 8, N_SWA = 12, MAX_NODES = 32, HASH_CAP = 64;
    KvPool full_pool, swa_pool;
    uint8_t full_arena[8 * 6], swa_arena[12 * 6];
    kv_pool_init(&full_pool, N_FULL, full_arena);
    kv_pool_init(&swa_pool, N_SWA, swa_arena);

    RadixTree radix;
    uint8_t radix_arena[32 * 132 + 64 * 16];
    assert(radix_init(&radix, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    uint32_t cached_toks[64], f_pids[4], s_pids[4];
    for (uint32_t i = 0; i < 64; i++) cached_toks[i] = 2000u + i;
    for (uint32_t i = 0; i < 4; i++) {
        f_pids[i] = (uint32_t)kv_pool_alloc(&full_pool);
        s_pids[i] = (uint32_t)kv_pool_alloc(&swa_pool);
    }
    assert(radix_insert(&radix, cached_toks, 64, f_pids, s_pids) >= 0);
    for (uint32_t i = 0; i < 4; i++) {
        assert(kv_pool_release(&full_pool, f_pids[i]) == 0);
        assert(kv_pool_release(&swa_pool, s_pids[i]) == 0);
    }

    SchedReq reqs[8];
    uint32_t bt_full[8 * 16], bt_swa[8 * 16];
    SchedConfig cfg = {
        .reqs = reqs, .bt_full = bt_full, .bt_swa = bt_swa,
        .full_pool = &full_pool, .swa_pool = &swa_pool, .radix = &radix,
        .max_reqs = 8, .max_pages_req = 16,
        .token_budget = 256, .default_draft_b = 1,
    };
    Scheduler sched;
    assert(sched_init(&sched, &cfg) == 0);

    uint32_t prompt[96];
    for (uint32_t i = 0; i < 96; i++) prompt[i] = 9000u + i;
    assert(sched_submit_req(&sched, 2, prompt, 96, 4, 1) == 0);

    uint64_t tok_meta[256];
    AttnTileDesc tiles[64];
    SchedBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.tok_meta_ptr = tok_meta;
    batch.attn_tiles_ptr = tiles;

    uint32_t m_total = sched_build_batch(&sched, &batch);
    assert(radix.stat_evictions == 2);
    assert(m_total == 96);
    printf("PASS: test_evict_asymmetric_pools (evicted=%llu, M_total=%u)\n",
           (unsigned long long)radix.stat_evictions, m_total);
}

int main(void) {
    test_evict_target_total_free();
    test_evict_asymmetric_pools();
    return 0;
}
