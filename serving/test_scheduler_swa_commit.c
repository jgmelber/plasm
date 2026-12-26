// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_scheduler_swa_commit.c
 * Regression test for prefill RadixTree commit before SWA window eviction.
 *
 * When a chunked prefill step advances seq_len past KV_SWA_WINDOW_DEFAULT (2048),
 * newly completed 16-token blocks below the rolled-over window boundary must be
 * committed to the RadixTree before the active request's SWA block table drops
 * them. Otherwise, subsequent requests that match a shorter prefix inside the
 * rolled-over range inherit RADIX_NULL SWA entries (holes) even though the
 * corresponding full-attention KV blocks are cached.
 *
 * Pure CPU test — zero GPU access required.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_PAGE_SIZE          16u
#define KV_SWA_WINDOW_DEFAULT 2048u
#define KV_SWA_WINDOW_PAGES   (KV_SWA_WINDOW_DEFAULT / KV_PAGE_SIZE)
#define RADIX_NULL            0xFFFFFFFFu

enum {
    POOL_PAGES   = 32768,
    MAX_PAGES    = 1024,
    MAX_REQS     = 16,
    MAX_NODES    = 65536,
    HASH_CAP     = 131072,
    TOKEN_BUDGET = 4096
};

extern void     kv_pool_init(void *pool, uint32_t cap, void *arena);
extern uint32_t kv_pool_free_count(void *pool);
extern int      radix_init(void *tree, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena, void *full_pool, void *swa_pool);
extern uint32_t radix_evict_lru(void *tree, uint32_t need_full, uint32_t need_swa);
extern int      sched_init(void *s, void *cfg);
extern int      sched_submit_req(void *s, uint64_t req_id, const uint32_t *tok_buf,
                                 uint32_t prompt_len, uint32_t max_new_toks, uint32_t draft_b);
extern uint32_t sched_build_batch(void *s, void *batch);
extern int      sched_step_complete(void *s, uint32_t slot_idx, uint32_t accepted_len, uint32_t is_eos);
extern void     sched_reap_finished(void *s, uint32_t slot_idx);
extern uint32_t sched_swa_radix_commit_first;
extern uint32_t sched_swa_trim_keep;

static uint64_t sf[64], sw[64], tree[64], scheduler[64], batch[512];
static uint64_t meta[8192], tiles[4096], q_off[1024], seq_lens[1024];
static uint32_t reqs[MAX_REQS][32];
static uint32_t full_bt[MAX_REQS][MAX_PAGES], swa_bt[MAX_REQS][MAX_PAGES];
static uint32_t tok_buf[MAX_PAGES * KV_PAGE_SIZE + 64];

static void *g_sf_arena;
static void *g_sw_arena;
static void *g_tree_arena;

static void reset_sched(uint32_t pool_cap, uint32_t max_nodes, uint32_t hash_cap) {
    memset(sf, 0, sizeof(sf));
    memset(sw, 0, sizeof(sw));
    memset(tree, 0, sizeof(tree));
    memset(scheduler, 0, sizeof(scheduler));
    memset(batch, 0, sizeof(batch));
    memset(g_sf_arena, 0, (size_t)(POOL_PAGES + 64) * 6u);
    memset(g_sw_arena, 0, (size_t)(POOL_PAGES + 64) * 6u);
    memset(g_tree_arena, 0, (size_t)MAX_NODES * 132u + (size_t)HASH_CAP * 16u + 64u);

    kv_pool_init(sf, pool_cap, g_sf_arena);
    kv_pool_init(sw, pool_cap, g_sw_arena);
    assert(radix_init(tree, max_nodes, hash_cap, g_tree_arena, sf, sw) == 0);

    uint64_t cfg[] = {
        (uint64_t)(uintptr_t)reqs,
        (uint64_t)(uintptr_t)full_bt,
        (uint64_t)(uintptr_t)swa_bt,
        (uint64_t)(uintptr_t)sf,
        (uint64_t)(uintptr_t)sw,
        (uint64_t)(uintptr_t)tree,
        ((uint64_t)MAX_PAGES << 32) | (uint64_t)MAX_REQS,
        ((uint64_t)8u << 32) | (uint64_t)TOKEN_BUDGET,
    };
    assert(sched_init(scheduler, cfg) == 0);
    sched_swa_radix_commit_first = 1u;
    sched_swa_trim_keep = 0u;
    batch[5] = (uint64_t)(uintptr_t)meta;
    batch[6] = (uint64_t)(uintptr_t)tiles;
    batch[7] = (uint64_t)(uintptr_t)q_off;
    batch[8] = (uint64_t)(uintptr_t)seq_lens;
}

static void test_prefill_rollover_prefix_hits(void) {
    reset_sched(POOL_PAGES, MAX_NODES, HASH_CAP);

    const uint32_t lens[] = {
        2047, 2048, 2049, 2063, 2064, 2065,
        4079, 4080, 4095, 4096, 4097, 4111, 4112
    };
    const uint32_t hits[] = {16, 128, 144, 2032, 2048, 2064, 4080, 4096};
    uint32_t cases = 0;
    uint64_t id = 1;

    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        uint32_t len = lens[li];
        for (size_t hi = 0; hi < sizeof(hits) / sizeof(hits[0]); hi++) {
            uint32_t hit = hits[hi];
            if (hit > len) continue;

            /* Request 1: prefill full prompt across one or more 4096-token chunks */
            uint32_t base = (cases + 1u) * 16384u;
            for (uint32_t k = 0; k < len + 16u; k++) tok_buf[k] = base + k;
            int slot0 = sched_submit_req(scheduler, id++, tok_buf, len, 1, 8);
            assert(slot0 >= 0 && (uint32_t)slot0 < MAX_REQS);

            uint32_t chunks = (len + TOKEN_BUDGET - 1u) / TOKEN_BUDGET;
            for (uint32_t s = 0; s < chunks; s++) {
                uint32_t m = sched_build_batch(scheduler, batch);
                assert(m > 0 && m <= TOKEN_BUDGET);
                int st = sched_step_complete(scheduler, (uint32_t)slot0, 0, s + 1u == chunks);
                assert(st == (s + 1u == chunks ? 4 : 2));
                /* Active slot MUST still drop rolled-over SWA pages outside 2048-tok window */
                if (s + 1u < chunks) {
                    uint32_t cur_seq = reqs[slot0][6];
                    uint32_t ev_cut = (cur_seq > KV_SWA_WINDOW_DEFAULT)
                                          ? ((cur_seq - KV_SWA_WINDOW_DEFAULT) / KV_PAGE_SIZE)
                                          : 0u;
                    for (uint32_t p = 0; p < ev_cut; p++) {
                        assert(swa_bt[slot0][p] == RADIX_NULL);
                    }
                }
            }
            sched_reap_finished(scheduler, (uint32_t)slot0);
            assert(kv_pool_free_count(sf) == kv_pool_free_count(sw));

            /* Request 2: fork at `hit` + 1 new token; all cached SWA pages in [max(0,H-128), H) must be live */
            uint32_t qlen = hit + 1u;
            for (uint32_t k = 0; k < qlen + 16u; k++) {
                tok_buf[k] = base + k + (k >= hit ? 7777u : 0u);
            }
            int slot1 = sched_submit_req(scheduler, id++, tok_buf, qlen, 1, 8);
            assert(slot1 >= 0 && (uint32_t)slot1 < MAX_REQS);
            uint32_t m1 = sched_build_batch(scheduler, batch);
            assert(m1 == 1u);
            assert(reqs[slot1][11] * KV_PAGE_SIZE == hit);

            uint32_t h_pages = hit / KV_PAGE_SIZE;
            uint32_t win_lo = (h_pages > KV_SWA_WINDOW_PAGES) ? (h_pages - KV_SWA_WINDOW_PAGES) : 0u;
            for (uint32_t p = win_lo; p < h_pages; p++) {
                assert(full_bt[slot1][p] < POOL_PAGES);
                assert(swa_bt[slot1][p] != RADIX_NULL);
                assert(swa_bt[slot1][p] < POOL_PAGES);
            }
            assert(sched_step_complete(scheduler, (uint32_t)slot1, 0, 1) == 4);
            sched_reap_finished(scheduler, (uint32_t)slot1);
            assert(kv_pool_free_count(sf) == kv_pool_free_count(sw));
            cases++;
        }
    }

    uint32_t ev = radix_evict_lru(tree, POOL_PAGES, POOL_PAGES);
    assert(ev > 0);
    assert(kv_pool_free_count(sf) == POOL_PAGES);
    assert(kv_pool_free_count(sw) == POOL_PAGES);
    printf("test_prefill_rollover_prefix_hits: %u cases PASS (evicted=%u)\n", cases, ev);
}

static void test_multichunk_cursor_and_probes(void) {
    reset_sched(POOL_PAGES, MAX_NODES, HASH_CAP);

    for (uint32_t k = 0; k < 8256u; k++) tok_buf[k] = 500000u + k;
    int s0 = sched_submit_req(scheduler, 1001, tok_buf, 8192u, 1, 8);
    assert(s0 >= 0);

    /* Chunk 1 (0..4096): radix_cursor_tail starts at 0 */
    assert(sched_build_batch(scheduler, batch) == 4096u);
    assert(sched_step_complete(scheduler, (uint32_t)s0, 0, 0) == 2);
    for (uint32_t p = 0; p < 128u; p++) assert(swa_bt[s0][p] == RADIX_NULL);
    for (uint32_t p = 128u; p < 256u; p++) assert(swa_bt[s0][p] != RADIX_NULL);

    /* Chunk 2 (4096..8192): radix_cursor_tail != 0, previous cutoff = 128, new cutoff = 384 */
    assert(sched_build_batch(scheduler, batch) == 4096u);
    assert(sched_step_complete(scheduler, (uint32_t)s0, 0, 0) == 3); /* transitioned to DECODING */
    for (uint32_t p = 0; p < 384u; p++) assert(swa_bt[s0][p] == RADIX_NULL);
    for (uint32_t p = 384u; p < 512u; p++) assert(swa_bt[s0][p] != RADIX_NULL);

    assert(sched_build_batch(scheduler, batch) == 8u);
    assert(sched_step_complete(scheduler, (uint32_t)s0, 1, 1) == 4);
    sched_reap_finished(scheduler, (uint32_t)s0);
    assert(kv_pool_free_count(sf) == kv_pool_free_count(sw));

    /* Subsequent prefix hits at 2048, 4096, and 6144 must all have live SWA pages */
    const uint32_t probes[] = {2048u, 4096u, 6144u};
    for (size_t i = 0; i < 3; i++) {
        uint32_t ph = probes[i];
        uint32_t saved = tok_buf[ph];
        tok_buf[ph] = 9000000u + (uint32_t)i;
        int sp = sched_submit_req(scheduler, 1100u + i, tok_buf, ph + 1u, 1, 8);
        assert(sp >= 0);
        assert(sched_build_batch(scheduler, batch) == 1u);
        assert(reqs[sp][11] * KV_PAGE_SIZE == ph);
        for (uint32_t p = ph / KV_PAGE_SIZE - KV_SWA_WINDOW_PAGES; p < ph / KV_PAGE_SIZE; p++) {
            assert(swa_bt[sp][p] != RADIX_NULL);
        }
        assert(sched_step_complete(scheduler, (uint32_t)sp, 0, 1) == 4);
        sched_reap_finished(scheduler, (uint32_t)sp);
        tok_buf[ph] = saved;
    }

    radix_evict_lru(tree, POOL_PAGES, POOL_PAGES);
    assert(kv_pool_free_count(sf) == POOL_PAGES && kv_pool_free_count(sw) == POOL_PAGES);
    printf("test_multichunk_cursor_and_probes: PASS\n");
}

static void test_radix_insert_failure_still_evicts_swa(void) {
    /* Exhaust radix nodes mid-chunk (100 nodes < 256 pages in 4096-tok chunk) */
    reset_sched(POOL_PAGES, 100u, 256u);

    for (uint32_t k = 0; k < 5120u; k++) tok_buf[k] = 700000u + k;
    int s0 = sched_submit_req(scheduler, 2001, tok_buf, 5000u, 1, 8);
    assert(s0 >= 0);

    assert(sched_build_batch(scheduler, batch) == 4096u);
    assert(sched_step_complete(scheduler, (uint32_t)s0, 0, 0) == 2);
    /* Even though radix_insert_resume returned -1, SWA pages [0..128) must be evicted */
    for (uint32_t p = 0; p < 128u; p++) assert(swa_bt[s0][p] == RADIX_NULL);
    for (uint32_t p = 128u; p < 256u; p++) assert(swa_bt[s0][p] != RADIX_NULL);

    assert(sched_build_batch(scheduler, batch) == 5000u - 4096u);
    assert(sched_step_complete(scheduler, (uint32_t)s0, 0, 1) == 4);
    sched_reap_finished(scheduler, (uint32_t)s0);

    radix_evict_lru(tree, POOL_PAGES, POOL_PAGES);
    assert(kv_pool_free_count(sf) == POOL_PAGES && kv_pool_free_count(sw) == POOL_PAGES);
    printf("test_radix_insert_failure_still_evicts_swa: PASS\n");
}

static void test_eager_swa_trim_keep192(void) {
    /* Production default trim_keep=192: long prompt (> 192 pages = 3072 tokens)
     * eagerly trims interior SWA pages older than the trailing 192-page window
     * while preserving all full-attention pages and full prefix reuse. */
    reset_sched(POOL_PAGES, MAX_NODES, HASH_CAP);
    sched_swa_radix_commit_first = 1u;
    sched_swa_trim_keep = 192u;

    const uint32_t len = 6400u; /* 400 pages > 192 keep window */
    for (uint32_t k = 0; k < len + 16u; k++) tok_buf[k] = 900000u + k;

    int s0 = sched_submit_req(scheduler, 3001, tok_buf, len, 1, 8);
    assert(s0 >= 0);
    uint32_t chunks = (len + TOKEN_BUDGET - 1u) / TOKEN_BUDGET;
    for (uint32_t s = 0; s < chunks; s++) {
        assert(sched_build_batch(scheduler, batch) > 0u);
        assert(sched_step_complete(scheduler, (uint32_t)s0, 0, s + 1u == chunks) == (s + 1u == chunks ? 4 : 2));
    }
    sched_reap_finished(scheduler, (uint32_t)s0);

    uint32_t full_used = POOL_PAGES - kv_pool_free_count(sf);
    uint32_t swa_used  = POOL_PAGES - kv_pool_free_count(sw);
    assert(full_used == len / KV_PAGE_SIZE);
    assert(swa_used == 192u);

    /* Next turn extending past prompt end gets full prefix hit (400 pages = 6400 tok). */
    tok_buf[len] = 999999u;
    int s1 = sched_submit_req(scheduler, 3002, tok_buf, len + 1u, 1, 8);
    assert(s1 >= 0);
    assert(sched_build_batch(scheduler, batch) == 1u);
    assert(reqs[s1][11] == len / KV_PAGE_SIZE);
    assert(sched_step_complete(scheduler, (uint32_t)s1, 0, 1) == 4);
    sched_reap_finished(scheduler, (uint32_t)s1);

    radix_evict_lru(tree, POOL_PAGES, POOL_PAGES);
    assert(kv_pool_free_count(sf) == POOL_PAGES && kv_pool_free_count(sw) == POOL_PAGES);
    printf("test_eager_swa_trim_keep192: PASS (full_used=%u, swa_used=%u)\n", full_used, swa_used);
}

int main(void) {
    g_sf_arena = calloc((size_t)(POOL_PAGES + 64), 6u);
    g_sw_arena = calloc((size_t)(POOL_PAGES + 64), 6u);
    g_tree_arena = calloc(1, (size_t)MAX_NODES * 132u + (size_t)HASH_CAP * 16u + 64u);
    assert(g_sf_arena && g_sw_arena && g_tree_arena);

    test_prefill_rollover_prefix_hits();
    test_multichunk_cursor_and_probes();
    test_radix_insert_failure_still_evicts_swa();
    test_eager_swa_trim_keep192();

    free(g_sf_arena);
    free(g_sw_arena);
    free(g_tree_arena);
    printf("ALL_TEST_SCHEDULER_SWA_COMMIT_PASS\n");
    return 0;
}
