// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_serving_phase1.c
 * Exhaustive Unit & 100,000-Op Soak Test Suite for plasm-serve Phase 1:
 *   - paged_kv.asm  (Zero-libc Hybrid FullKvPool + SwaKvPool, page_size = 16)
 *   - radix_tree.asm (Zero-libc Arena RadixAttention Prefix Tree + LRU)
 *
 * Pure CPU test — zero GPU access required.
 */

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_PAGE_SIZE              16u
#define KV_SWA_WINDOW_DEFAULT     2048u
#define KV_SWA_MAX_PAGES_DEFAULT  129u
#define RADIX_NULL                0xFFFFFFFFu

#define RADIX_NODE_VALID      1u
#define RADIX_NODE_PINNED_SYS 2u
#define RADIX_NODE_SWA_LIVE   4u
#define RADIX_NODE_IN_LRU     8u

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
    uint32_t parent_idx;
    uint32_t pid_full;
    uint32_t pid_swa;
    uint32_t ref_cnt;
    uint32_t child_cnt;
    uint32_t tok_arena_off;
    uint32_t lru_full_prev;
    uint32_t lru_full_next;
    uint32_t lru_swa_prev;
    uint32_t lru_swa_next;
    uint64_t last_access_step;
    uint32_t flags;
    uint32_t _pad;
} RadixNode;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx;
    uint32_t node_idx;
} RadixHashSlot;

typedef struct {
    RadixNode     *nodes;
    RadixHashSlot *hash_tbl;
    uint32_t      *tok_arena;
    uint32_t      *node_free_stack;
    KvPool        *full_pool;
    KvPool        *swa_pool;
    uint32_t       max_nodes;
    uint32_t       hash_cap;
    uint32_t       hash_mask;
    uint32_t       node_free_top;
    uint32_t       live_nodes;
    uint32_t       lru_head;
    uint32_t       lru_tail;
    uint32_t       lru_count;
    uint64_t       access_step;
    uint32_t       hash_tombstones;
    uint32_t       hash_entries;
    uint64_t       stat_hits;
    uint64_t       stat_lookups;
    uint64_t       stat_evictions;
    uint64_t       _pad;
} RadixTree;

/* ABI layout assertions matching serving_consts.inc */
_Static_assert(sizeof(KvPool) == 32, "KvPool must be 32 bytes");
_Static_assert(sizeof(RadixNode) == 64, "RadixNode must be 64 bytes (1 cache line)");
_Static_assert(sizeof(RadixHashSlot) == 16, "RadixHashSlot must be 16 bytes");
_Static_assert(sizeof(RadixTree) == 128, "RadixTree must be 128 bytes");
_Static_assert(offsetof(RadixNode, flags) == 0x38, "RadixNode.flags offset mismatch");
_Static_assert(offsetof(RadixTree, lru_head) == 0x44, "RadixTree.lru_head offset mismatch");
_Static_assert(offsetof(RadixTree, stat_evictions) == 0x70, "RadixTree.stat_evictions offset mismatch");

/* Extern NASM functions (paged_kv.asm) */
extern void     kv_pool_init(KvPool *pool, uint32_t num_pages, void *mem_arena);
extern int32_t  kv_pool_alloc(KvPool *pool);
extern void     kv_pool_retain(KvPool *pool, uint32_t page_id);
extern int32_t  kv_pool_release(KvPool *pool, uint32_t page_id);
extern uint32_t kv_pool_free_count(const KvPool *pool);
extern uint32_t kv_hybrid_evict_swa_window(KvPool *swa_pool, uint32_t *swa_block_table, uint32_t seq_len);

/* Extern NASM functions (radix_tree.asm) */
extern int32_t  radix_init(RadixTree *tree, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena_mem, KvPool *full_pool, KvPool *swa_pool);
extern uint32_t radix_match_prefix(RadixTree *tree, const uint32_t *tokens, uint32_t n_tokens,
                                   uint32_t *out_full_pages, uint32_t *out_swa_pages,
                                   uint32_t *out_last_node);
extern int32_t  radix_insert(RadixTree *tree, const uint32_t *tokens, uint32_t n_tokens,
                             const uint32_t *full_pages, const uint32_t *swa_pages);
extern void     radix_pin_path(RadixTree *tree, uint32_t node_id);
extern void     radix_unpin_path(RadixTree *tree, uint32_t node_id);
extern uint32_t radix_evict_lru(RadixTree *tree, uint32_t need_full_pages, uint32_t need_swa_pages);

static inline size_t kv_pool_arena_bytes(uint32_t num_pages) {
    return (size_t)num_pages * 6u;
}

static inline size_t radix_arena_bytes(uint32_t max_nodes, uint32_t hash_cap) {
    return (size_t)max_nodes * 132u + (size_t)hash_cap * 16u;
}

/* Deterministic xorshift64 PRNG */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

/* Deep invariant checker for KvPool + RadixTree */
static void verify_invariants(const RadixTree *tree) {
    const KvPool *fp = tree->full_pool;
    const KvPool *sp = tree->swa_pool;

    if (fp) {
        assert(fp->free_top + fp->alloc_count == fp->num_pages);
        assert(kv_pool_free_count(fp) == fp->free_top);
    }
    if (sp) {
        assert(sp->free_top + sp->alloc_count == sp->num_pages);
        assert(kv_pool_free_count(sp) == sp->free_top);
    }

    assert(tree->node_free_top + tree->live_nodes == tree->max_nodes);
    assert(tree->hash_entries == tree->live_nodes);
    assert(tree->hash_tombstones == 0);

    /* Walk LRU forward from lru_head -> lru_tail */
    uint32_t fwd_cnt = 0;
    uint32_t cur = tree->lru_head;
    uint32_t prev = RADIX_NULL;
    while (cur != RADIX_NULL) {
        assert(cur < tree->max_nodes);
        const RadixNode *n = &tree->nodes[cur];
        assert((n->flags & RADIX_NODE_VALID) != 0);
        assert((n->flags & RADIX_NODE_IN_LRU) != 0);
        assert(n->ref_cnt == 0);
        assert(n->child_cnt == 0);
        assert(n->lru_full_prev == prev);
        prev = cur;
        cur = n->lru_full_next;
        fwd_cnt++;
        assert(fwd_cnt <= tree->max_nodes);
    }
    assert(prev == tree->lru_tail);
    assert(fwd_cnt == tree->lru_count);

    /* Scan all nodes to verify live_nodes & LRU membership */
    uint32_t live_scan = 0;
    uint32_t lru_scan = 0;
    for (uint32_t i = 0; i < tree->max_nodes; i++) {
        const RadixNode *n = &tree->nodes[i];
        if (n->flags & RADIX_NODE_VALID) {
            live_scan++;
            int should_be_lru = (n->ref_cnt == 0 && n->child_cnt == 0 &&
                                 !(n->flags & RADIX_NODE_PINNED_SYS));
            int is_in_lru = (n->flags & RADIX_NODE_IN_LRU) != 0;
            assert(should_be_lru == is_in_lru);
            if (is_in_lru) lru_scan++;
        } else {
            assert((n->flags & RADIX_NODE_IN_LRU) == 0);
        }
    }
    assert(live_scan == tree->live_nodes);
    assert(lru_scan == tree->lru_count);
}

/* ============================================================================
 * TEST 1: Hybrid Full+SWA Alloc/Retain/Release + SWA window=2048 Eviction
 * ============================================================================ */
static void test1_paged_kv_and_swa_eviction(void) {
    printf("[TEST 1] Hybrid Full+SWA alloc/retain/release & SWA window=2048 eviction...\n");

    const uint32_t N_FULL = 512;
    const uint32_t N_SWA  = 256;
    uint8_t full_arena[512 * 6];
    uint8_t swa_arena[256 * 6];
    KvPool full_pool, swa_pool;

    kv_pool_init(&full_pool, N_FULL, full_arena);
    kv_pool_init(&swa_pool, N_SWA, swa_arena);

    assert(kv_pool_free_count(&full_pool) == N_FULL);
    assert(kv_pool_free_count(&swa_pool) == N_SWA);

    /* Exhaustive alloc + OOM check */
    int32_t pages[512];
    for (uint32_t i = 0; i < N_FULL; i++) {
        pages[i] = kv_pool_alloc(&full_pool);
        assert(pages[i] == (int32_t)i);
        assert(full_pool.ref_cnt[i] == 1);
    }
    assert(kv_pool_free_count(&full_pool) == 0);
    assert(kv_pool_alloc(&full_pool) == -1);

    /* Retain / release refcounting + double-free & OOB guards */
    kv_pool_retain(&full_pool, (uint32_t)pages[7]);
    kv_pool_retain(&full_pool, (uint32_t)pages[7]);
    assert(full_pool.ref_cnt[7] == 3);
    assert(kv_pool_release(&full_pool, (uint32_t)pages[7]) == 0);
    assert(kv_pool_release(&full_pool, (uint32_t)pages[7]) == 0);
    assert(kv_pool_release(&full_pool, (uint32_t)pages[7]) == 1);
    assert(kv_pool_release(&full_pool, (uint32_t)pages[7]) == 0); /* double-free guard */
    assert(kv_pool_release(&full_pool, RADIX_NULL) == 0);         /* RADIX_NULL guard */
    assert(kv_pool_release(&full_pool, N_FULL + 10) == 0);        /* OOB guard */
    assert(kv_pool_free_count(&full_pool) == 1);

    /* Free remaining pages */
    for (uint32_t i = 0; i < N_FULL; i++) {
        if (i == 7) continue;
        assert(kv_pool_release(&full_pool, (uint32_t)pages[i]) == 1);
    }
    assert(kv_pool_free_count(&full_pool) == N_FULL);
    assert(full_pool.alloc_count == 0);

    /* Simulate 8,192-token long sequence (512 pages) with SWA window=2048 eviction */
    uint32_t full_bt[512];
    uint32_t swa_bt[512];
    for (uint32_t p = 0; p < 512; p++) {
        full_bt[p] = RADIX_NULL;
        swa_bt[p]  = RADIX_NULL;
    }

    uint32_t total_swa_evicted = 0;
    for (uint32_t p = 0; p < 512; p++) {
        int32_t pf = kv_pool_alloc(&full_pool);
        int32_t ps = kv_pool_alloc(&swa_pool);
        assert(pf >= 0 && ps >= 0);
        full_bt[p] = (uint32_t)pf;
        swa_bt[p]  = (uint32_t)ps;

        uint32_t seq_len = (p + 1) * KV_PAGE_SIZE;
        uint32_t ev = kv_hybrid_evict_swa_window(&swa_pool, swa_bt, seq_len);
        total_swa_evicted += ev;

        /* Verify Full-Attention pages are 100% untouched */
        assert(full_pool.alloc_count == p + 1);
        /* Verify SWA active pages <= 128 (and always <= KV_SWA_MAX_PAGES_DEFAULT) */
        assert(swa_pool.alloc_count <= KV_SWA_MAX_PAGES_DEFAULT);
        if (seq_len > KV_SWA_WINDOW_DEFAULT) {
            uint32_t cutoff = (seq_len - KV_SWA_WINDOW_DEFAULT) / KV_PAGE_SIZE;
            for (uint32_t q = 0; q < cutoff; q++) {
                assert(swa_bt[q] == RADIX_NULL);
                assert(full_bt[q] != RADIX_NULL);
            }
            for (uint32_t q = cutoff; q <= p; q++) {
                assert(swa_bt[q] != RADIX_NULL);
            }
            assert(swa_pool.alloc_count == (p + 1 - cutoff));
        }
    }

    /* At seq_len = 8192: 512 Full pages alive, only 128 SWA pages alive (384 evicted = 75% savings!) */
    assert(full_pool.alloc_count == 512);
    assert(swa_pool.alloc_count == 128);
    assert(total_swa_evicted == 384);

    /* Cleanup */
    for (uint32_t p = 0; p < 512; p++) {
        assert(kv_pool_release(&full_pool, full_bt[p]) == 1);
        if (swa_bt[p] != RADIX_NULL) {
            assert(kv_pool_release(&swa_pool, swa_bt[p]) == 1);
        }
    }
    assert(kv_pool_free_count(&full_pool) == N_FULL);
    assert(kv_pool_free_count(&swa_pool) == N_SWA);
    printf("  PASS: 512 Full pages retained, 384/512 SWA pages evicted outside window=2048, 0 leaks.\n");
}

/* ============================================================================
 * TEST 2: Exact Prefix Match, Partial-Prefix Branching & Hybrid SWA Refill
 * ============================================================================ */
static void test2_prefix_match_and_branching(void) {
    printf("[TEST 2] Exact prefix match, partial-prefix branching & hybrid SWA refill...\n");

    const uint32_t MAX_NODES = 128;
    const uint32_t HASH_CAP  = 256;
    const uint32_t N_PAGES   = 128;

    uint8_t *full_arena  = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *swa_arena   = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *radix_arena = calloc(1, radix_arena_bytes(MAX_NODES, HASH_CAP));
    KvPool full_pool, swa_pool;
    RadixTree tree;

    kv_pool_init(&full_pool, N_PAGES, full_arena);
    kv_pool_init(&swa_pool, N_PAGES, swa_arena);
    assert(radix_init(&tree, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    /* Build sequence A (8 pages = 128 tokens) */
    uint32_t tokA[128], fullA[8], swaA[8];
    for (uint32_t i = 0; i < 128; i++) tokA[i] = 1000u + i;
    for (uint32_t p = 0; p < 8; p++) {
        fullA[p] = (uint32_t)kv_pool_alloc(&full_pool);
        /* Leave page 0..1 SWA evicted (RADIX_NULL) to test hybrid SWA refill later */
        swaA[p]  = (p < 2) ? RADIX_NULL : (uint32_t)kv_pool_alloc(&swa_pool);
    }
    int32_t leafA = radix_insert(&tree, tokA, 128, fullA, swaA);
    assert(leafA >= 0);
    /* Release request's own ownership; RadixTree retains its own ref */
    for (uint32_t p = 0; p < 8; p++) {
        assert(kv_pool_release(&full_pool, fullA[p]) == 0);
        if (swaA[p] != RADIX_NULL) assert(kv_pool_release(&swa_pool, swaA[p]) == 0);
    }

    /* The token bytes match A. Holes in the required SWA window forbid reuse. */
    uint32_t out_full[8], out_swa[8];
    uint32_t last_node = RADIX_NULL;
    uint32_t matched = radix_match_prefix(&tree, tokA, 128, out_full, out_swa, &last_node);
    assert(matched == 0 && last_node == RADIX_NULL);
    for (uint32_t p = 0; p < 8; p++) {
        assert(out_full[p] == RADIX_NULL && out_swa[p] == RADIX_NULL);
    }
    assert(radix_match_prefix(&tree, tokA, 55, NULL, NULL, &last_node) == 0);
    assert(last_node == RADIX_NULL);

    /* Sequence B shares first 3 pages (48 tokens) with A, diverges at page 3..7 */
    uint32_t tokB[128], fullB[8], swaB[8];
    memcpy(tokB, tokA, 48 * sizeof(uint32_t));
    for (uint32_t i = 48; i < 128; i++) tokB[i] = 5000u + i;
    for (uint32_t p = 0; p < 3; p++) {
        fullB[p] = fullA[p];
        /* Refill SWA on page 0..1! */
        swaB[p]  = (p < 2) ? (uint32_t)kv_pool_alloc(&swa_pool) : swaA[p];
    }
    for (uint32_t p = 3; p < 8; p++) {
        fullB[p] = (uint32_t)kv_pool_alloc(&full_pool);
        swaB[p]  = (uint32_t)kv_pool_alloc(&swa_pool);
    }
    int32_t leafB = radix_insert(&tree, tokB, 128, fullB, swaB);
    assert(leafB >= 0 && leafB != leafA);
    for (uint32_t p = 0; p < 2; p++) assert(kv_pool_release(&swa_pool, swaB[p]) == 0);
    for (uint32_t p = 3; p < 8; p++) {
        assert(kv_pool_release(&full_pool, fullB[p]) == 0);
        assert(kv_pool_release(&swa_pool, swaB[p]) == 0);
    }

    /* The shared prefix now has a full SWA window. A partial tail is excluded. */
    matched = radix_match_prefix(&tree, tokA, 55, out_full, out_swa, &last_node);
    assert(matched == 3);
    assert(last_node != RADIX_NULL);
    uint32_t split_node = last_node;

    /* Verify split_node now has child_cnt == 2 and hybrid SWA refill attached pages 0..1 */
    assert(tree.nodes[split_node].child_cnt == 2);
    assert(tree.live_nodes == 13); /* 3 shared + 5 suffix A + 5 suffix B */
    assert(tree.lru_count == 2);   /* leafA and leafB */
    matched = radix_match_prefix(&tree, tokA, 128, out_full, out_swa, &last_node);
    assert(matched == 8);
    assert(last_node == (uint32_t)leafA);
    for (uint32_t p = 0; p < 8; p++) {
        assert(out_full[p] == fullA[p]);
        assert(out_swa[p] == (p < 2 ? swaB[p] : swaA[p]));
    }

    verify_invariants(&tree);

    /* Evict all and verify zero leaks */
    uint32_t ev = radix_evict_lru(&tree, N_PAGES, N_PAGES);
    assert(ev == 13);
    verify_invariants(&tree);
    assert(kv_pool_free_count(&full_pool) == N_PAGES);
    assert(kv_pool_free_count(&swa_pool) == N_PAGES);

    free(full_arena);
    free(swa_arena);
    free(radix_arena);
    printf("  PASS: Exact match, partial-prefix branching, hybrid SWA refill & full eviction verified.\n");
}

/* ============================================================================
 * TEST 3: Concurrent CoW Fork + Pin Protection under LRU Eviction Pressure
 * ============================================================================ */
static void test3_cow_pin_protection(void) {
    printf("[TEST 3] Concurrent CoW fork + pin protection under LRU eviction pressure...\n");

    const uint32_t N_PAGES   = 32;
    const uint32_t MAX_NODES = 64;
    const uint32_t HASH_CAP  = 128;

    uint8_t *full_arena  = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *swa_arena   = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *radix_arena = calloc(1, radix_arena_bytes(MAX_NODES, HASH_CAP));
    KvPool full_pool, swa_pool;
    RadixTree tree;

    kv_pool_init(&full_pool, N_PAGES, full_arena);
    kv_pool_init(&swa_pool, N_PAGES, swa_arena);
    assert(radix_init(&tree, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    /* Insert 4 disjoint branches of 8 pages each (fills all 32 pages!) */
    uint32_t toks[4][128];
    int32_t  leaves[4];
    for (uint32_t b = 0; b < 4; b++) {
        uint32_t fp[8], sp[8];
        for (uint32_t i = 0; i < 128; i++) toks[b][i] = (b + 1) * 10000u + i;
        for (uint32_t p = 0; p < 8; p++) {
            fp[p] = (uint32_t)kv_pool_alloc(&full_pool);
            sp[p] = (uint32_t)kv_pool_alloc(&swa_pool);
        }
        leaves[b] = radix_insert(&tree, toks[b], 128, fp, sp);
        assert(leaves[b] >= 0);
        for (uint32_t p = 0; p < 8; p++) {
            kv_pool_release(&full_pool, fp[p]);
            kv_pool_release(&swa_pool, sp[p]);
        }
    }
    assert(kv_pool_free_count(&full_pool) == 0);
    assert(kv_pool_free_count(&swa_pool) == 0);
    verify_invariants(&tree);

    /* Pin branch 0 (twice, simulating 2 concurrent CoW readers!) and branch 2 (once) */
    radix_pin_path(&tree, (uint32_t)leaves[0]);
    radix_pin_path(&tree, (uint32_t)leaves[0]);
    radix_pin_path(&tree, (uint32_t)leaves[2]);
    verify_invariants(&tree);

    /* Extreme LRU eviction pressure: request all 32 pages! */
    uint32_t ev = radix_evict_lru(&tree, N_PAGES, N_PAGES);
    assert(ev == 16); /* Only unpinned branches 1 and 3 evicted */
    assert(kv_pool_free_count(&full_pool) == 16);
    assert(kv_pool_free_count(&swa_pool) == 16);
    verify_invariants(&tree);

    /* Pinned branches 0 and 2 must be 100% intact; branches 1 and 3 must miss */
    assert(radix_match_prefix(&tree, toks[0], 128, NULL, NULL, NULL) == 8);
    assert(radix_match_prefix(&tree, toks[2], 128, NULL, NULL, NULL) == 8);
    assert(radix_match_prefix(&tree, toks[1], 128, NULL, NULL, NULL) == 0);
    assert(radix_match_prefix(&tree, toks[3], 128, NULL, NULL, NULL) == 0);

    /* Unpin branch 0 once -> still ref_cnt == 1 -> still protected! */
    radix_unpin_path(&tree, (uint32_t)leaves[0]);
    assert(radix_evict_lru(&tree, N_PAGES, N_PAGES) == 0);
    assert(radix_match_prefix(&tree, toks[0], 128, NULL, NULL, NULL) == 8);

    /* Unpin branch 0 second time -> ref_cnt == 0 -> re-enters LRU -> evictable! */
    radix_unpin_path(&tree, (uint32_t)leaves[0]);
    ev = radix_evict_lru(&tree, 24, 24);
    assert(ev == 8);
    assert(kv_pool_free_count(&full_pool) == 24);
    assert(radix_match_prefix(&tree, toks[0], 128, NULL, NULL, NULL) == 0);
    assert(radix_match_prefix(&tree, toks[2], 128, NULL, NULL, NULL) == 8);

    /* Unpin branch 2 and drain */
    radix_unpin_path(&tree, (uint32_t)leaves[2]);
    ev = radix_evict_lru(&tree, N_PAGES, N_PAGES);
    assert(ev == 8);
    verify_invariants(&tree);
    assert(tree.live_nodes == 0 && kv_pool_free_count(&full_pool) == N_PAGES);

    free(full_arena);
    free(swa_arena);
    free(radix_arena);
    printf("  PASS: Pinned CoW paths survived extreme eviction; unpinned leaves reclaimed cleanly.\n");
}

/* ============================================================================
 * TEST 4: Multi-Turn Agentic Workload Simulation (500 requests, >80% hit rate)
 * ============================================================================ */
static void test4_agentic_workload_500(void) {
    printf("[TEST 4] Multi-turn agentic workload simulation (500 requests)...\n");

    const uint32_t N_PAGES   = 256;
    const uint32_t MAX_NODES = 512;
    const uint32_t HASH_CAP  = 1024;

    uint8_t *full_arena  = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *swa_arena   = calloc(1, kv_pool_arena_bytes(N_PAGES));
    uint8_t *radix_arena = calloc(1, radix_arena_bytes(MAX_NODES, HASH_CAP));
    KvPool full_pool, swa_pool;
    RadixTree tree;

    kv_pool_init(&full_pool, N_PAGES, full_arena);
    kv_pool_init(&swa_pool, N_PAGES, swa_arena);
    assert(radix_init(&tree, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    /* 4 shared system+tool prompt templates, each 14 pages (224 tokens) */
    uint32_t sys_prompts[4][14 * KV_PAGE_SIZE];
    for (uint32_t t = 0; t < 4; t++) {
        for (uint32_t i = 0; i < 14 * KV_PAGE_SIZE; i++) {
            sys_prompts[t][i] = 0x100000u + t * 1000u + i;
        }
    }

    uint32_t req_toks[20 * KV_PAGE_SIZE];
    uint32_t req_fp[20], req_sp[20];

    for (uint32_t r = 0; r < 500; r++) {
        uint32_t tmpl = r % 4;
        /* 14 shared system/tool pages + 2 unique user turn pages = 16 pages (256 tokens) */
        uint32_t n_pages = 16;
        memcpy(req_toks, sys_prompts[tmpl], 14 * KV_PAGE_SIZE * sizeof(uint32_t));
        for (uint32_t i = 14 * KV_PAGE_SIZE; i < n_pages * KV_PAGE_SIZE; i++) {
            req_toks[i] = 0x500000u + r * 64u + (i - 14 * KV_PAGE_SIZE);
        }

        uint32_t last_node = RADIX_NULL;
        uint32_t matched = radix_match_prefix(&tree, req_toks, n_pages * KV_PAGE_SIZE,
                                              req_fp, req_sp, &last_node);
        if (last_node != RADIX_NULL) {
            radix_pin_path(&tree, last_node);
        }

        uint32_t miss_pages = n_pages - matched;
        if (miss_pages > 0) {
            /* Evict unpinned LRU leaves if needed */
            if (kv_pool_free_count(&full_pool) < miss_pages ||
                kv_pool_free_count(&swa_pool) < miss_pages) {
                radix_evict_lru(&tree, miss_pages, miss_pages);
            }
            for (uint32_t p = matched; p < n_pages; p++) {
                int32_t pf = kv_pool_alloc(&full_pool);
                int32_t ps = kv_pool_alloc(&swa_pool);
                assert(pf >= 0 && ps >= 0);
                req_fp[p] = (uint32_t)pf;
                req_sp[p] = (uint32_t)ps;
            }
            int32_t new_leaf = radix_insert(&tree, req_toks, n_pages * KV_PAGE_SIZE, req_fp, req_sp);
            assert(new_leaf >= 0);
            /* Release request's private refs for newly allocated suffix pages */
            for (uint32_t p = matched; p < n_pages; p++) {
                kv_pool_release(&full_pool, req_fp[p]);
                kv_pool_release(&swa_pool, req_sp[p]);
            }
        }

        if (last_node != RADIX_NULL) {
            radix_unpin_path(&tree, last_node);
        }
    }

    double hit_rate = 100.0 * (double)tree.stat_hits / (double)tree.stat_lookups;
    verify_invariants(&tree);
    assert(hit_rate > 80.0);

    /* Drain all cached nodes and verify 0 leaks */
    radix_evict_lru(&tree, N_PAGES, N_PAGES);
    verify_invariants(&tree);
    assert(tree.live_nodes == 0);
    assert(kv_pool_free_count(&full_pool) == N_PAGES);
    assert(kv_pool_free_count(&swa_pool) == N_PAGES);

    free(full_arena);
    free(swa_arena);
    free(radix_arena);
    printf("  PASS: 500 agentic requests -> %.2f%% prefix cache hit rate (%lu/%lu pages, %lu evictions), 0 leaks.\n",
           hit_rate, (unsigned long)tree.stat_hits, (unsigned long)tree.stat_lookups,
           (unsigned long)tree.stat_evictions);
}

/* ============================================================================
 * TEST 5: 100,000-Op Randomized Insert/Match/Pin/Unpin/Evict Soak Test
 * ============================================================================ */
typedef struct {
    int      active;
    uint32_t leaf_node;
    uint32_t n_pages;
    uint32_t full_pages[12];
    uint32_t swa_pages[12];
} ActiveReq;

static void test5_soak_100k(void) {
    printf("[TEST 5] 100,000-op randomized insert/match/pin/unpin/evict soak test...\n");

    const uint32_t N_FULL    = 512;
    const uint32_t N_SWA     = 512;
    const uint32_t MAX_NODES = 512;
    const uint32_t HASH_CAP  = 1024;
    const uint32_t MAX_REQS  = 32;

    uint8_t *full_arena  = calloc(1, kv_pool_arena_bytes(N_FULL));
    uint8_t *swa_arena   = calloc(1, kv_pool_arena_bytes(N_SWA));
    uint8_t *radix_arena = calloc(1, radix_arena_bytes(MAX_NODES, HASH_CAP));
    KvPool full_pool, swa_pool;
    RadixTree tree;

    kv_pool_init(&full_pool, N_FULL, full_arena);
    kv_pool_init(&swa_pool, N_SWA, swa_arena);
    assert(radix_init(&tree, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    ActiveReq reqs[32];
    memset(reqs, 0, sizeof(reqs));

    uint32_t ops_admit = 0, ops_finish = 0, ops_evict = 0, ops_probe = 0;

    for (uint32_t op = 0; op < 100000; op++) {
        uint64_t r = xorshift64();
        uint32_t action = (uint32_t)(r % 100u);

        if (action < 45) {
            /* Admit / insert a new request into a free slot */
            uint32_t slot = (uint32_t)((r >> 8) % MAX_REQS);
            if (!reqs[slot].active) {
                /* Generate hierarchical prompt: 1..10 pages drawn from small alphabet per depth
                 * so we exercise heavy prefix sharing, branching, and CoW forks! */
                uint32_t n_pages = 1u + (uint32_t)((r >> 16) % 10u);
                uint32_t toks[10 * KV_PAGE_SIZE];
                for (uint32_t p = 0; p < n_pages; p++) {
                    uint32_t blk_id = (uint32_t)(xorshift64() % (p < 3 ? 4u : 12u));
                    for (uint32_t k = 0; k < KV_PAGE_SIZE; k++) {
                        toks[p * KV_PAGE_SIZE + k] = (p << 16) | (blk_id << 8) | k;
                    }
                }

                uint32_t fp[12], sp[12];
                uint32_t last_node = RADIX_NULL;
                uint32_t matched = radix_match_prefix(&tree, toks, n_pages * KV_PAGE_SIZE,
                                                      fp, sp, &last_node);

                /* Pin matched prefix while allocating suffix so eviction never steals it */
                if (last_node != RADIX_NULL) {
                    radix_pin_path(&tree, last_node);
                }

                uint32_t miss = n_pages - matched;
                if (miss > 0) {
                    if (kv_pool_free_count(&full_pool) < miss ||
                        kv_pool_free_count(&swa_pool) < miss ||
                        tree.node_free_top < miss) {
                        uint32_t need_f = kv_pool_free_count(&full_pool) < miss ? miss : 0;
                        uint32_t need_s = kv_pool_free_count(&swa_pool) < miss ? miss : 0;
                        if (tree.node_free_top < miss) {
                            /* Force evicting enough nodes to make room */
                            need_f = full_pool.free_top + miss;
                        }
                        radix_evict_lru(&tree, need_f, need_s);
                    }
                }

                if (kv_pool_free_count(&full_pool) >= miss &&
                    kv_pool_free_count(&swa_pool) >= miss &&
                    tree.node_free_top >= miss) {
                    /* Retain matched prefix pages for this request */
                    for (uint32_t p = 0; p < matched; p++) {
                        kv_pool_retain(&full_pool, fp[p]);
                        if (sp[p] != RADIX_NULL) kv_pool_retain(&swa_pool, sp[p]);
                    }
                    /* Allocate new suffix pages */
                    for (uint32_t p = matched; p < n_pages; p++) {
                        int32_t pf = kv_pool_alloc(&full_pool);
                        int32_t ps = (xorshift64() & 7u) ? kv_pool_alloc(&swa_pool) : -1;
                        assert(pf >= 0);
                        fp[p] = (uint32_t)pf;
                        sp[p] = (ps >= 0) ? (uint32_t)ps : RADIX_NULL;
                    }
                    int32_t leaf = radix_insert(&tree, toks, n_pages * KV_PAGE_SIZE, fp, sp);
                    assert(leaf >= 0);
                    /* Pin full new path, then unpin old prefix pin */
                    radix_pin_path(&tree, (uint32_t)leaf);
                    if (last_node != RADIX_NULL) {
                        radix_unpin_path(&tree, last_node);
                    }
                    reqs[slot].active    = 1;
                    reqs[slot].leaf_node = (uint32_t)leaf;
                    reqs[slot].n_pages   = n_pages;
                    memcpy(reqs[slot].full_pages, fp, n_pages * sizeof(uint32_t));
                    memcpy(reqs[slot].swa_pages, sp, n_pages * sizeof(uint32_t));
                    ops_admit++;
                } else {
                    if (last_node != RADIX_NULL) {
                        radix_unpin_path(&tree, last_node);
                    }
                }
            }
        } else if (action < 80) {
            /* Complete an active request: unpin path + release its private page refs */
            uint32_t slot = (uint32_t)((r >> 8) % MAX_REQS);
            if (reqs[slot].active) {
                radix_unpin_path(&tree, reqs[slot].leaf_node);
                for (uint32_t p = 0; p < reqs[slot].n_pages; p++) {
                    kv_pool_release(&full_pool, reqs[slot].full_pages[p]);
                    if (reqs[slot].swa_pages[p] != RADIX_NULL) {
                        kv_pool_release(&swa_pool, reqs[slot].swa_pages[p]);
                    }
                }
                reqs[slot].active = 0;
                ops_finish++;
            }
        } else if (action < 92) {
            /* Random eviction pressure burst */
            uint32_t want_f = (uint32_t)((r >> 12) % (N_FULL / 2u));
            uint32_t want_s = (uint32_t)((r >> 24) % (N_SWA / 2u));
            radix_evict_lru(&tree, want_f, want_s);
            ops_evict++;
        } else {
            /* Random prefix probe */
            uint32_t n_pages = 1u + (uint32_t)((r >> 16) % 6u);
            uint32_t toks[6 * KV_PAGE_SIZE];
            for (uint32_t p = 0; p < n_pages; p++) {
                uint32_t blk_id = (uint32_t)(xorshift64() % 4u);
                for (uint32_t k = 0; k < KV_PAGE_SIZE; k++) {
                    toks[p * KV_PAGE_SIZE + k] = (p << 16) | (blk_id << 8) | k;
                }
            }
            uint32_t fp[6], sp[6], ln = RADIX_NULL;
            radix_match_prefix(&tree, toks, n_pages * KV_PAGE_SIZE, fp, sp, &ln);
            ops_probe++;
        }

        if ((op & 1023u) == 1023u) {
            verify_invariants(&tree);
        }
    }

    /* Complete all remaining active requests */
    for (uint32_t s = 0; s < MAX_REQS; s++) {
        if (reqs[s].active) {
            radix_unpin_path(&tree, reqs[s].leaf_node);
            for (uint32_t p = 0; p < reqs[s].n_pages; p++) {
                kv_pool_release(&full_pool, reqs[s].full_pages[p]);
                if (reqs[s].swa_pages[p] != RADIX_NULL) {
                    kv_pool_release(&swa_pool, reqs[s].swa_pages[p]);
                }
            }
            reqs[s].active = 0;
            ops_finish++;
        }
    }
    verify_invariants(&tree);

    /* Evict every remaining node and verify 100% page & node reclamation (ZERO leaks!) */
    radix_evict_lru(&tree, N_FULL, N_SWA);
    verify_invariants(&tree);
    assert(tree.live_nodes == 0);
    assert(tree.lru_count == 0);
    assert(tree.hash_entries == 0);
    assert(kv_pool_free_count(&full_pool) == N_FULL);
    assert(kv_pool_free_count(&swa_pool) == N_SWA);
    assert(full_pool.alloc_count == 0);
    assert(swa_pool.alloc_count == 0);

    free(full_arena);
    free(swa_arena);
    free(radix_arena);
    printf("  PASS: 100,000 ops (admit=%u, finish=%u, evict=%u, probe=%u, total_evictions=%lu) -> 0 leaks, 0 corruption!\n",
           ops_admit, ops_finish, ops_evict, ops_probe, (unsigned long)tree.stat_evictions);
}

int main(void) {
    printf("=== plasm-serve Phase 1: Hybrid Paged KV + Arena RadixTree Test Suite ===\n");
    test1_paged_kv_and_swa_eviction();
    test2_prefix_match_and_branching();
    test3_cow_pin_protection();
    test4_agentic_workload_500();
    test5_soak_100k();
    printf("=== ALL 5 PHASE 1 TESTS PASSED (ZERO LEAKS, ZERO CORRUPTION) ===\n");
    return 0;
}
