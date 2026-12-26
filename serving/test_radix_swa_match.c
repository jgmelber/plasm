// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_radix_swa_match.c
 * radix_match_prefix_swa: a prefix hit must leave the SWA window before the first new token live.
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
#ifndef WIN
#define WIN 2048u           /* must match the objects' KV_SWA_WINDOW_DEFAULT (Ergo builds 512) */
#endif
#define WPAGES (WIN / KV_PAGE_SIZE)

extern void     kv_pool_init(KvPool *pool, uint32_t num_pages, void *mem_arena);
extern int32_t  kv_pool_alloc(KvPool *pool);
extern uint32_t kv_hybrid_evict_swa_window(KvPool *swa_pool, uint32_t *swa_block_table, uint32_t seq_len);
extern int32_t  radix_init(RadixTree *tree, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena_mem, KvPool *full_pool, KvPool *swa_pool);
extern uint32_t radix_match_prefix(RadixTree *tree, const uint32_t *tokens, uint32_t n_tokens,
                                   uint32_t *out_full_pages, uint32_t *out_swa_pages, uint32_t *out_last_node);
extern uint32_t radix_match_prefix_swa(RadixTree *tree, const uint32_t *tokens, uint32_t n_tokens,
                                       uint32_t *out_full_pages, uint32_t *out_swa_pages, uint32_t *out_last_node);
extern int32_t  radix_insert(RadixTree *tree, const uint32_t *tokens, uint32_t n_tokens,
                             const uint32_t *full_pages, const uint32_t *swa_pages);
extern uint64_t radix_swa_cuts, radix_swa_cut_pages;

#define NP 512u
static uint32_t tokA[NP * KV_PAGE_SIZE], tokB[NP * KV_PAGE_SIZE];
static uint32_t fullA[NP], swaA[NP], of[NP], os[NP], of2[NP], os2[NP];

/* Every returned page live; the window before the first new token live; same tail node as an exact match. */
static void check(RadixTree *t, const uint32_t *tok, uint32_t n, uint32_t expect) {
    for (uint32_t i = 0; i < NP; i++) of[i] = os[i] = 0xABCDu, of2[i] = os2[i] = 0xABCDu;
    uint32_t last = 7, last2 = 9;
    uint32_t raw = radix_match_prefix(t, tok, n, of2, os2, &last2);
    uint32_t h = radix_match_prefix_swa(t, tok, n, of, os, &last);
    printf("  n=%u raw=%u usable=%u expect=%u\n", n, raw, h, expect);
    assert(h == expect);
    for (uint32_t p = 0; p < h; p++) assert(of[p] != RADIX_NULL);
    for (uint32_t p = (h > WPAGES ? h - WPAGES : 0); p < h; p++) assert(os[p] != RADIX_NULL);
    for (uint32_t p = h; p < raw; p++) assert(of[p] == RADIX_NULL && os[p] == RADIX_NULL);
    if (h == 0) { assert(last == RADIX_NULL); return; }
    uint32_t last3 = 5;
    assert(radix_match_prefix(t, tok, h * KV_PAGE_SIZE, NULL, NULL, &last3) == h);
    assert(last == last3);
}

int main(void) {
    printf("[radix_match_prefix_swa] window %u tokens\n", WIN);
    static uint8_t fa[NP * 6], sa[NP * 6];
    uint8_t *ra = calloc(1, 1024u * 132u + 2048u * 16u);
    KvPool fp, sp; RadixTree t;
    kv_pool_init(&fp, NP, fa); kv_pool_init(&sp, NP, sa);
    assert(radix_init(&t, 1024, 2048, ra, &fp, &sp) == 0);

    /* Request A: 4096-token prefill; the scheduler evicts SWA pages outside the window, then inserts. */
    const uint32_t LA = 4096, PA = LA / KV_PAGE_SIZE;
    for (uint32_t i = 0; i < LA; i++) tokA[i] = 10000u + i;
    for (uint32_t p = 0; p < PA; p++) { fullA[p] = (uint32_t)kv_pool_alloc(&fp); swaA[p] = (uint32_t)kv_pool_alloc(&sp); }
    uint32_t ev = kv_hybrid_evict_swa_window(&sp, swaA, LA);
    printf("  A: %u pages, %u SWA pages evicted before insert\n", PA, ev);
    assert(ev == (LA - WIN) / KV_PAGE_SIZE);
    assert(radix_insert(&t, tokA, LA, fullA, swaA) >= 0);

    /* 1. cdx's case: shares 2048 tokens then diverges -> raw hit 128 pages, all inside A's evicted range -> 0. */
    memcpy(tokB, tokA, sizeof tokA);
    for (uint32_t i = 2048; i < LA; i++) tokB[i] = 90000u + i;
    check(&t, tokB, LA, 0);
    /* 2. Multi-turn extension: whole of A plus new tokens -> usable hit = all of A (its last window is live). */
    memcpy(tokB, tokA, sizeof tokA);
    for (uint32_t i = LA; i < LA + 100; i++) tokB[i] = 70000u + i;
    check(&t, tokB, LA + 100, PA);
    /* 3. Same, matched up to len - 1 (the scheduler's call): raw = PA - 1 pages? n = LA -> PA pages; n = LA - 1 -> PA - 1
          pages, whose window (pages PA-33 .. PA-2) includes evicted page PA-33 -> backs off to ... 0. */
    check(&t, tokA, LA - 1, 0);
    /* 4. Diverge inside A's live window: shares 4000 tokens -> raw 250 pages, window 218..249 has evicted 218..223 -> 0. */
    memcpy(tokB, tokA, sizeof tokA);
    for (uint32_t i = 4000; i < LA; i++) tokB[i] = 60000u + i;
    check(&t, tokB, LA, 0);
    /* 5. A short sequence C inserted with all SWA pages live (no eviction: len <= window): prefix hits are kept. */
    static uint32_t tokC[WIN], fullC[WPAGES], swaC[WPAGES];
    for (uint32_t i = 0; i < WIN; i++) tokC[i] = 500000u + i;
    for (uint32_t p = 0; p < WPAGES; p++) { fullC[p] = (uint32_t)kv_pool_alloc(&fp); swaC[p] = (uint32_t)kv_pool_alloc(&sp); }
    assert(kv_hybrid_evict_swa_window(&sp, swaC, WIN) == 0);
    assert(radix_insert(&t, tokC, WIN, fullC, swaC) >= 0);
    check(&t, tokC, 300, 300 / KV_PAGE_SIZE);
    check(&t, tokC, WIN, WPAGES);
    /* 6. No SWA output array: no extra cut. Since main's radix_match_prefix (merged 12-21) stops at the tree's
          live SWA window itself, the result equals its raw match. */
    assert(radix_match_prefix_swa(&t, tokB, LA, of, NULL, NULL) == radix_match_prefix(&t, tokB, LA, of2, NULL, NULL));
    printf("  cuts %llu, pages cut %llu\n", (unsigned long long)radix_swa_cuts, (unsigned long long)radix_swa_cut_pages);
    printf("[radix_match_prefix_swa] PASS\n");
    return 0;
}
