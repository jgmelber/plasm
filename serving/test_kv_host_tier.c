// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_kv_host_tier.c
 * CPU tests for the host-memory KV offload tier (kv_host_tier.asm) and its
 * radix hook (radix_evict_lru_ex in radix_tree.asm).
 *
 * Pure CPU test: no GPU access. Copies are simulated with memcpy between a
 * fake "HBM" page array and the host arena.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_NULL 0xFFFFFFFFu
#define RADIX_FNV_OFFSET 0xCBF29CE484222325ULL
#define PAGE_TOKS 16u

typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages, free_top, alloc_count, _pad;
} KvPool;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx, pid_full, pid_swa, ref_cnt, child_cnt, tok_arena_off;
    uint32_t lru_full_prev, lru_full_next, lru_swa_prev, lru_swa_next;
    uint64_t last_access_step;
    uint32_t flags, _pad;
} RadixNode;

typedef struct {
    RadixNode *nodes;
    void      *hash_tbl;
    uint32_t  *tok_arena;
    uint32_t  *node_free_stack;
    KvPool    *full_pool, *swa_pool;
    uint32_t   max_nodes, hash_cap, hash_mask, node_free_top, live_nodes;
    uint32_t   lru_head, lru_tail, lru_count;
    uint64_t   access_step;
    uint32_t   hash_tombstones, hash_entries;
    uint64_t   stat_hits, stat_lookups, stat_evictions;
    uint32_t   lru_swa_head, lru_swa_tail;
} RadixTree;

typedef struct {
    uint64_t block_hash;
    uint32_t pid_full, pid_swa;
    uint32_t tok[16];
} RadixDemoteRec;

typedef struct {
    void     *tbl, *meta;
    uint32_t *toks;
    KvPool   *pool;
    uint8_t  *arena;
    uint64_t  page_bytes;
    uint32_t  cap, mask, entries, num_pages;
    uint32_t  lru_head, lru_tail, lru_count, _pad;
    uint64_t  stat_puts, stat_lookups, stat_hits, stat_evictions, stat_dups, stat_put_fail;
} HostTier;

_Static_assert(sizeof(KvPool) == 32, "KvPool");
_Static_assert(sizeof(RadixNode) == 64, "RadixNode");
_Static_assert(sizeof(RadixTree) == 128, "RadixTree");
_Static_assert(sizeof(RadixDemoteRec) == 80, "RadixDemoteRec");
_Static_assert(sizeof(HostTier) == 128, "HostTier");

extern void     kv_pool_init(KvPool *p, uint32_t n, void *arena);
extern int32_t  kv_pool_alloc(KvPool *p);
extern int32_t  kv_pool_release(KvPool *p, uint32_t pid);
extern uint32_t kv_pool_free_count(const KvPool *p);
extern int32_t  radix_init(RadixTree *t, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena, KvPool *full, KvPool *swa);
extern uint32_t radix_match_prefix(RadixTree *t, const uint32_t *toks, uint32_t n_toks,
                                   uint32_t *out_full, uint32_t *out_swa, uint32_t *out_last);
extern int32_t  radix_insert(RadixTree *t, const uint32_t *toks, uint32_t n_toks,
                             const uint32_t *full_pages, const uint32_t *swa_pages);
extern uint32_t radix_evict_lru(RadixTree *t, uint32_t need_full, uint32_t need_swa);
extern uint32_t radix_evict_lru_ex(RadixTree *t, uint32_t need_full, uint32_t need_swa,
                                   RadixDemoteRec *out, uint32_t out_cap, uint32_t *out_n);
extern uint64_t radix_hash_block(uint64_t parent, const uint32_t *tok16);

extern int32_t  host_tier_init(HostTier *ht, void *mem, uint32_t cap, KvPool *pool,
                               void *arena, uint64_t page_bytes);
extern int32_t  host_tier_find(HostTier *ht, uint64_t hash);
extern int32_t  host_tier_put_begin(HostTier *ht, uint64_t hash, const uint32_t *tok16);
extern void     host_tier_put_end(HostTier *ht, uint32_t pid);
extern void     host_tier_put_abort(HostTier *ht, uint32_t pid);
extern uint32_t host_tier_lookup_run(HostTier *ht, uint64_t parent_hash, const uint32_t *toks,
                                     uint32_t n_pages, uint32_t *out_pids);
extern void     host_tier_unpin(HostTier *ht, const uint32_t *pids, uint32_t n);
extern uint32_t host_tier_evict(HostTier *ht, uint32_t need_free);
extern void    *host_tier_page_ptr(HostTier *ht, uint32_t pid);
extern void     host_tier_pin(HostTier *ht, uint32_t pid);
extern int32_t  host_tier_drop(HostTier *ht, uint32_t pid);

typedef struct {
    RadixTree *tree;
    HostTier  *host_full, *host_swa;
    const uint32_t *tokens;
    uint32_t  *nodes, *host_pids;
    uint64_t  *hashes;
    uint32_t   n_tokens, min_load_tokens, approx_rewind, _pad0;
    int32_t   *swa_src;
    uint32_t  *swa_hbm;
} OffloadPlanReq;

typedef struct {
    uint32_t walk_pages, reuse_hbm_pages, host_pages, resume_pages, approx;
    uint32_t last_node, replay_from_tok, n_tokens, win_first, swa_n;
} OffloadPlan;

_Static_assert(sizeof(OffloadPlanReq) == 88, "OffloadPlanReq");
_Static_assert(sizeof(OffloadPlan) == 40, "OffloadPlan");
#define PLAN_SWA_HBM  (-1)
#define PLAN_SWA_NONE (-2)
#ifndef WIN_PAGES
#error "build with -DWIN_PAGES matching KV_SWA_WINDOW_DEFAULT / 16"
#endif

extern uint32_t radix_swa_trim(RadixTree *t, uint32_t last_node, uint32_t keep_pages);
extern uint32_t radix_match_walk(RadixTree *t, const uint32_t *toks, uint32_t n_pages, uint32_t *out_nodes);
extern uint32_t kv_offload_plan_restore(const OffloadPlanReq *req, OffloadPlan *plan);
extern void     kv_offload_plan_release(const OffloadPlanReq *req, const OffloadPlan *plan);

#define PAGE_BYTES 256u

static size_t ht_mem_bytes(uint32_t cap, uint32_t n) { return (size_t)cap * 16u + (size_t)n * 96u; }

typedef struct {
    KvPool   pool;
    HostTier ht;
    uint8_t *pool_arena, *mem, *arena;
} HostRig;

static void host_rig_init(HostRig *r, uint32_t pages, uint32_t cap) {
    r->pool_arena = calloc(1, (size_t)pages * 6u);
    r->mem = calloc(1, ht_mem_bytes(cap, pages));
    r->arena = calloc(pages, PAGE_BYTES);
    kv_pool_init(&r->pool, pages, r->pool_arena);
    assert(host_tier_init(&r->ht, r->mem, cap, &r->pool, r->arena, PAGE_BYTES) == 0);
}

static void host_rig_free(HostRig *r) { free(r->pool_arena); free(r->mem); free(r->arena); }

static void make_toks(uint32_t *t, uint32_t n, uint32_t seed) {
    for (uint32_t i = 0; i < n; i++) t[i] = seed * 100003u + i * 7u + 1u;
}

/* Walk the LRU from head; returns count and checks prev/next symmetry. */
static uint32_t lru_walk(const HostTier *ht, uint32_t *order, uint32_t max) {
    const uint8_t *meta = ht->meta;
    uint32_t n = 0, prev = RADIX_NULL, cur = ht->lru_head;
    while (cur != RADIX_NULL) {
        const uint32_t *m = (const uint32_t *)(meta + (size_t)cur * 32u);
        assert(m[2] == prev);                 /* lru_prev */
        assert(m[4] == 0);                    /* pin == 0 for LRU members */
        if (n < max) order[n] = cur;
        n++;
        prev = cur;
        cur = m[3];                           /* lru_next */
    }
    assert(prev == ht->lru_tail);
    assert(n == ht->lru_count);
    return n;
}

static void test1_init_args(void) {
    printf("[TEST 1] host_tier_init argument checks...\n");
    KvPool pool;
    uint8_t pa[8 * 6];
    uint8_t mem[64 * 16 + 8 * 96];
    HostTier ht;
    kv_pool_init(&pool, 8, pa);
    assert(host_tier_init(&ht, mem, 12, &pool, NULL, PAGE_BYTES) == -1);   /* not pow2 */
    assert(host_tier_init(&ht, mem, 8, &pool, NULL, PAGE_BYTES) == -1);    /* cap <= pages */
    assert(host_tier_init(&ht, mem, 16, NULL, NULL, PAGE_BYTES) == -1);    /* no pool */
    assert(host_tier_init(&ht, mem, 16, &pool, NULL, PAGE_BYTES) == 0);
    assert(ht.num_pages == 8 && ht.entries == 0 && ht.lru_head == RADIX_NULL);
    printf("  -> PASSED\n");
}

static void test2_put_find_lru_evict(void) {
    printf("[TEST 2] put/find/dup/LRU order/eviction/abort...\n");
    HostRig r;
    host_rig_init(&r, 4, 8);
    uint32_t tok[16];
    int32_t pid[6];
    for (uint32_t i = 0; i < 4; i++) {
        make_toks(tok, 16, i);
        pid[i] = host_tier_put_begin(&r.ht, 1000u + i, tok);
        assert(pid[i] >= 0);
        assert(host_tier_find(&r.ht, 1000u + i) == -1);   /* WRITING: invisible */
        assert(r.ht.lru_count == i);          /* pinned pages stay out of LRU */
        host_tier_put_end(&r.ht, (uint32_t)pid[i]);
        assert(host_tier_find(&r.ht, 1000u + i) == pid[i]);
    }
    assert(kv_pool_free_count(&r.pool) == 0);
    uint32_t order[8];
    assert(lru_walk(&r.ht, order, 8) == 4);
    assert(order[0] == (uint32_t)pid[3] && order[3] == (uint32_t)pid[0]);

    /* duplicate hash */
    make_toks(tok, 16, 2);
    assert(host_tier_put_begin(&r.ht, 1002u, tok) == -2);
    assert(r.ht.stat_dups == 1);

    /* full: next put evicts the LRU tail (hash 1000) */
    make_toks(tok, 16, 9);
    pid[4] = host_tier_put_begin(&r.ht, 2000u, tok);
    assert(pid[4] == pid[0]);
    assert(host_tier_find(&r.ht, 1000u) == -1);
    assert(r.ht.stat_evictions == 1);

    /* pid[4] is pinned (no put_end): abort drops it from the tier */
    host_tier_put_abort(&r.ht, (uint32_t)pid[4]);
    assert(host_tier_find(&r.ht, 2000u) == -1);
    assert(kv_pool_free_count(&r.pool) == 1);
    assert(r.ht.entries == 3);

    /* explicit eviction to 4 free pages */
    assert(host_tier_evict(&r.ht, 4) == 3);
    assert(kv_pool_free_count(&r.pool) == 4 && r.ht.entries == 0 && r.ht.lru_count == 0);

    /* with every page pinned, put_begin returns -1 */
    for (uint32_t i = 0; i < 4; i++) {
        make_toks(tok, 16, 50 + i);
        assert(host_tier_put_begin(&r.ht, 3000u + i, tok) >= 0);
    }
    make_toks(tok, 16, 99);
    assert(host_tier_put_begin(&r.ht, 4000u, tok) == -1);
    assert(r.ht.stat_put_fail == 1);
    host_rig_free(&r);
    printf("  -> PASSED\n");
}

/* Backward-shift deletion keeps every remaining key reachable. */
static void test3_map_churn(void) {
    printf("[TEST 3] map churn with colliding home slots (backward shift)...\n");
    HostRig r;
    host_rig_init(&r, 64, 128);
    uint32_t tok[16];
    uint64_t live[64];
    int32_t livepid[64];
    uint32_t nlive = 0;
    uint64_t rng = 0x12345678ULL;
    for (uint32_t it = 0; it < 20000; it++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        if (nlive < 64 && (rng & 3) != 0) {
            /* hashes share low bits often: force clustering in a 128-slot map */
            uint64_t h = ((rng >> 8) << 7) | (rng & 0x7) | 2u;
            int dup = 0;
            for (uint32_t k = 0; k < nlive; k++) dup |= (live[k] == h);
            make_toks(tok, 16, (uint32_t)rng);
            int32_t p = host_tier_put_begin(&r.ht, h, tok);
            if (dup) { assert(p == -2); continue; }
            assert(p >= 0);
            host_tier_put_end(&r.ht, (uint32_t)p);
            live[nlive] = h; livepid[nlive] = p; nlive++;
        } else if (nlive) {
            uint32_t k = (uint32_t)(rng % nlive);
            host_tier_put_abort(&r.ht, (uint32_t)livepid[k]);       /* READY: no-op */
            assert(host_tier_find(&r.ht, live[k]) == livepid[k]);
            assert(host_tier_drop(&r.ht, (uint32_t)livepid[k]) == 0);
            live[k] = live[nlive - 1]; livepid[k] = livepid[nlive - 1]; nlive--;
        }
        if ((it & 255) == 0) {
            assert(r.ht.entries == nlive);
            for (uint32_t k = 0; k < nlive; k++) assert(host_tier_find(&r.ht, live[k]) == livepid[k]);
        }
    }
    host_rig_free(&r);
    printf("  -> PASSED\n");
}

/*
 * End to end with the real radix tree: insert a 12-page sequence, evict
 * with demotion, copy fake HBM bytes to host, release HBM, then restore
 * the run with host_tier_lookup_run and check bytes, tokens and order.
 */
static void test4_radix_demote_restore(void) {
    printf("[TEST 4] radix_evict_lru_ex -> host tier -> lookup_run restore...\n");
    const uint32_t N_HBM = 16, MAX_NODES = 64, HASH_CAP = 128, NP = 12;
    uint8_t *fa = calloc(1, N_HBM * 6u), *ra = calloc(1, MAX_NODES * 132u + HASH_CAP * 16u);
    uint8_t *hbm = calloc(N_HBM, PAGE_BYTES);
    KvPool full;
    RadixTree tree;
    kv_pool_init(&full, N_HBM, fa);
    assert(radix_init(&tree, MAX_NODES, HASH_CAP, ra, &full, NULL) == 0);

    uint32_t toks[NP * PAGE_TOKS], pages[NP], swa[NP];
    make_toks(toks, NP * PAGE_TOKS, 7);
    for (uint32_t p = 0; p < NP; p++) {
        pages[p] = (uint32_t)kv_pool_alloc(&full);
        swa[p] = RADIX_NULL;
        memset(hbm + (size_t)pages[p] * PAGE_BYTES, (int)(0x40 + p), PAGE_BYTES);
    }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, pages, swa) >= 0);
    for (uint32_t p = 0; p < NP; p++) assert(kv_pool_release(&full, pages[p]) == 0);
    assert(kv_pool_free_count(&full) == N_HBM - NP);

    HostRig r;
    host_rig_init(&r, 32, 64);

    /* Ask for all 16 pages free: the whole chain is evicted leaf-first. */
    RadixDemoteRec recs[16];
    uint32_t n = 0;
    uint32_t ev = radix_evict_lru_ex(&tree, N_HBM, 0, recs, 16, &n);
    assert(ev == NP && n == NP);
    /* references moved to us: nothing released yet */
    assert(kv_pool_free_count(&full) == N_HBM - NP);
    assert(tree.live_nodes == 0);

    /* records are leaf-first: rec[0] is page NP-1 */
    uint64_t h = RADIX_FNV_OFFSET, hashes[NP];
    for (uint32_t p = 0; p < NP; p++) { h = radix_hash_block(h, toks + p * PAGE_TOKS); hashes[p] = h; }
    for (uint32_t i = 0; i < NP; i++) {
        uint32_t p = NP - 1 - i;
        assert(recs[i].block_hash == hashes[p]);
        assert(recs[i].pid_full == pages[p]);
        assert(recs[i].pid_swa == RADIX_NULL);
        assert(memcmp(recs[i].tok, toks + p * PAGE_TOKS, 64) == 0);
    }

    /* demote: put_begin, "D2H", put_end, release HBM */
    for (uint32_t i = 0; i < n; i++) {
        int32_t hp = host_tier_put_begin(&r.ht, recs[i].block_hash, recs[i].tok);
        assert(hp >= 0);
        memcpy(host_tier_page_ptr(&r.ht, (uint32_t)hp), hbm + (size_t)recs[i].pid_full * PAGE_BYTES, PAGE_BYTES);
        host_tier_put_end(&r.ht, (uint32_t)hp);
        assert(kv_pool_release(&full, recs[i].pid_full) == 1);
    }
    assert(kv_pool_free_count(&full) == N_HBM);
    assert(r.ht.entries == NP && r.ht.lru_count == NP);

    /* HBM has nothing: radix match is 0, host run covers all 12 pages */
    uint32_t last = RADIX_NULL;
    assert(radix_match_prefix(&tree, toks, NP * PAGE_TOKS, NULL, NULL, &last) == 0);
    uint32_t hp[NP];
    uint32_t run = host_tier_lookup_run(&r.ht, RADIX_FNV_OFFSET, toks, NP, hp);
    assert(run == NP);
    assert(r.ht.lru_count == 0);              /* all pinned during restore */
    for (uint32_t p = 0; p < NP; p++) {
        const uint8_t *src = host_tier_page_ptr(&r.ht, hp[p]);
        for (uint32_t b = 0; b < PAGE_BYTES; b++) assert(src[b] == (uint8_t)(0x40 + p));
    }
    /* pinned pages survive an eviction request */
    assert(host_tier_evict(&r.ht, 32) == 0);
    assert(r.ht.entries == NP);

    /* restore into fresh HBM pages and re-insert (radix_insert_resume path in the engine) */
    uint32_t np2[NP];
    for (uint32_t p = 0; p < NP; p++) {
        np2[p] = (uint32_t)kv_pool_alloc(&full);
        memcpy(hbm + (size_t)np2[p] * PAGE_BYTES, host_tier_page_ptr(&r.ht, hp[p]), PAGE_BYTES);
    }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, np2, swa) >= 0);
    for (uint32_t p = 0; p < NP; p++) assert(kv_pool_release(&full, np2[p]) == 0);
    host_tier_unpin(&r.ht, hp, NP);
    uint32_t order[NP];
    assert(lru_walk(&r.ht, order, NP) == NP);
    assert(order[0] == hp[0] && order[NP - 1] == hp[NP - 1]);   /* ancestors MRU */
    uint32_t outf[NP];
    assert(radix_match_prefix(&tree, toks, NP * PAGE_TOKS, outf, NULL, &last) == NP);
    for (uint32_t p = 0; p < NP; p++) assert(outf[p] == np2[p]);

    /* lookup that continues past an HBM prefix: parent = last HBM node hash */
    uint32_t run2 = host_tier_lookup_run(&r.ht, hashes[5], toks + 6 * PAGE_TOKS, NP - 6, hp);
    assert(run2 == NP - 6);
    host_tier_unpin(&r.ht, hp, run2);

    /* a different suffix stops the run at the first differing page */
    uint32_t alt[NP * PAGE_TOKS];
    memcpy(alt, toks, sizeof(alt));
    alt[8 * PAGE_TOKS + 3] ^= 0x55u;
    uint32_t run3 = host_tier_lookup_run(&r.ht, RADIX_FNV_OFFSET, alt, NP, hp);
    assert(run3 == 8);
    host_tier_unpin(&r.ht, hp, run3);

    /* stored-token check: corrupt page 4's stored tokens -> run stops at 4 */
    int32_t p4 = host_tier_find(&r.ht, hashes[4]);
    assert(p4 >= 0);
    r.ht.toks[(size_t)p4 * 16u + 0] ^= 1u;
    uint32_t run4 = host_tier_lookup_run(&r.ht, RADIX_FNV_OFFSET, toks, NP, hp);
    assert(run4 == 4);
    host_tier_unpin(&r.ht, hp, run4);
    r.ht.toks[(size_t)p4 * 16u + 0] ^= 1u;

    /* plain radix_evict_lru (no out list) still releases pages itself */
    uint32_t ev2 = radix_evict_lru(&tree, N_HBM, 0);
    assert(ev2 == NP && kv_pool_free_count(&full) == N_HBM);

    host_rig_free(&r);
    free(fa); free(ra); free(hbm);
    printf("  -> PASSED\n");
}

/* out_cap smaller than the eviction: the rest are released normally. */
static void test5_out_cap_overflow(void) {
    printf("[TEST 5] radix_evict_lru_ex with out_cap < evictions...\n");
    const uint32_t N_HBM = 16, NP = 10;
    uint8_t *fa = calloc(1, N_HBM * 6u), *ra = calloc(1, 64u * 132u + 128u * 16u);
    KvPool full;
    RadixTree tree;
    kv_pool_init(&full, N_HBM, fa);
    assert(radix_init(&tree, 64, 128, ra, &full, NULL) == 0);
    uint32_t toks[NP * PAGE_TOKS], pages[NP], swa[NP];
    make_toks(toks, NP * PAGE_TOKS, 3);
    for (uint32_t p = 0; p < NP; p++) { pages[p] = (uint32_t)kv_pool_alloc(&full); swa[p] = RADIX_NULL; }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, pages, swa) >= 0);
    for (uint32_t p = 0; p < NP; p++) kv_pool_release(&full, pages[p]);

    RadixDemoteRec recs[3];
    uint32_t n = 99;
    /* need 6 + 3 pending...: free=6, need 12 -> evict until free+pending >= 12 */
    /* a full list stops the eviction: no page is released without a record */
    uint32_t ev = radix_evict_lru_ex(&tree, 12, 0, recs, 3, &n);
    assert(n == 3);
    assert(ev == 3);
    assert(kv_pool_free_count(&full) == 6);
    for (uint32_t i = 0; i < n; i++) kv_pool_release(&full, recs[i].pid_full);
    assert(kv_pool_free_count(&full) == 9);
    /* the caller drains and calls again for the rest */
    ev = radix_evict_lru_ex(&tree, 12, 0, recs, 3, &n);
    assert(n == 3 && ev == 3);
    for (uint32_t i = 0; i < n; i++) kv_pool_release(&full, recs[i].pid_full);
    assert(kv_pool_free_count(&full) == 12);
    assert(tree.live_nodes == NP - 6);
    /* demoted deepest first: records are the leaf-most pages */
    ev = radix_evict_lru_ex(&tree, 12, 0, recs, 3, &n);
    assert(n == 0 && ev == 0);
    free(fa); free(ra);
    printf("  -> PASSED\n");
}

/* page pin count, read from HostPageMeta */
static uint32_t page_pin(const HostTier *ht, uint32_t pid) {
    return ((const uint32_t *)((const uint8_t *)ht->meta + (size_t)pid * 32u))[4];
}

/*
 * Planner sweep. NP pages (+extra tokens). Pages [0, hbm) are in the radix
 * tree, each with or without a live SWA page. Host full pages and host SWA
 * pages exist at random, some still WRITING (invisible). A C oracle of the
 * spec gives the expected plan. For exact plans, the restore is applied with
 * radix_insert and radix_match_prefix must then return exactly k.
 */
#define SW_NP 24u
static uint64_t sw_rng;
static uint32_t sw_rand(uint32_t n) {
    sw_rng ^= sw_rng << 13; sw_rng ^= sw_rng >> 7; sw_rng ^= sw_rng << 17;
    return (uint32_t)(sw_rng % n);
}

typedef struct {
    uint32_t hbm, extra_tok, min_load, approx;
    uint8_t hbm_swa[SW_NP], hfull[SW_NP], hswa[SW_NP];   /* 0 none, 1 READY, 2 WRITING */
} SweepCase;

static int sw_ok(const SweepCase *c, uint32_t W, uint32_t p) {
    return (p < W && c->hbm_swa[p]) || c->hswa[p] == 1;
}
static uint32_t sw_exact_le(const SweepCase *c, uint32_t W, uint32_t L) {
    for (;; L--) {
        uint32_t lo = L > WIN_PAGES ? L - WIN_PAGES : 0, p;
        for (p = lo; p < L && sw_ok(c, W, p); p++) {}
        if (p == L) return L;               /* L = 0 always returns */
    }
}

static uint32_t sw_counts[4];

static void run_sweep_case(const SweepCase *c) {
    const uint32_t N_HBM = 96;
    uint8_t *fa = calloc(1, N_HBM * 6u), *sa = calloc(1, N_HBM * 6u);
    uint8_t *ra = calloc(1, 128u * 132u + 256u * 16u);
    KvPool full, swap;
    RadixTree tree;
    kv_pool_init(&full, N_HBM, fa);
    kv_pool_init(&swap, N_HBM, sa);
    assert(radix_init(&tree, 128, 256, ra, &full, &swap) == 0);
    uint32_t ntok = SW_NP * PAGE_TOKS + c->extra_tok;
    uint32_t toks[SW_NP * PAGE_TOKS + 8], fp[SW_NP], spg[SW_NP];
    make_toks(toks, ntok, 17);
    uint64_t h = RADIX_FNV_OFFSET, hashes[SW_NP];
    for (uint32_t p = 0; p < SW_NP; p++) { h = radix_hash_block(h, toks + p * PAGE_TOKS); hashes[p] = h; }
    if (c->hbm) {
        for (uint32_t p = 0; p < c->hbm; p++) {
            fp[p] = (uint32_t)kv_pool_alloc(&full);
            spg[p] = c->hbm_swa[p] ? (uint32_t)kv_pool_alloc(&swap) : RADIX_NULL;
        }
        assert(radix_insert(&tree, toks, c->hbm * PAGE_TOKS, fp, spg) >= 0);
        for (uint32_t p = 0; p < c->hbm; p++) {
            kv_pool_release(&full, fp[p]);
            if (spg[p] != RADIX_NULL) kv_pool_release(&swap, spg[p]);
        }
    }
    HostRig hf, hs;
    host_rig_init(&hf, 64, 128);
    host_rig_init(&hs, 64, 128);
    int32_t hfp[SW_NP], hsp[SW_NP];
    uint32_t ready_f = 0, ready_s = 0;
    for (uint32_t p = 0; p < SW_NP; p++) {
        hfp[p] = hsp[p] = -1;
        if (c->hfull[p]) {
            hfp[p] = host_tier_put_begin(&hf.ht, hashes[p], toks + p * PAGE_TOKS);
            assert(hfp[p] >= 0);
            if (c->hfull[p] == 1) { host_tier_put_end(&hf.ht, (uint32_t)hfp[p]); ready_f++; }
        }
        if (c->hswa[p]) {
            hsp[p] = host_tier_put_begin(&hs.ht, hashes[p], toks + p * PAGE_TOKS);
            assert(hsp[p] >= 0);
            if (c->hswa[p] == 1) { host_tier_put_end(&hs.ht, (uint32_t)hsp[p]); ready_s++; }
        }
    }

    /* ---- oracle ---- */
    uint32_t nfull = (ntok - 1) / PAGE_TOKS;
    uint32_t W = c->hbm < nfull ? c->hbm : nfull, r = 0;
    while (W + r < nfull && c->hfull[W + r] == 1) r++;
    uint32_t T = W + r, best = sw_exact_le(c, W, T), approx = 0;
    if (c->approx && T > c->approx && best < T - c->approx) { best = T - c->approx; approx = 1; }
    if (best > W && (best - W) * PAGE_TOKS < c->min_load) {
        uint32_t alt = sw_exact_le(c, W, W);
        if ((best - alt) * PAGE_TOKS <= c->min_load) { best = alt; approx = 0; }
    }
    uint32_t k = best, host_pages = k > W ? k - W : 0;

    /* ---- planner ---- */
    uint32_t nodes[SW_NP], pids[SW_NP];
    uint64_t scratch[SW_NP];
    int32_t src[WIN_PAGES];
    uint32_t hbm_ref[WIN_PAGES];
    OffloadPlanReq req = {&tree, &hf.ht, &hs.ht, toks, nodes, pids, scratch,
                          ntok, c->min_load, c->approx, 0, src, hbm_ref};
    OffloadPlan plan;
    memset(&plan, 0xAB, sizeof(plan));
    uint32_t got = kv_offload_plan_restore(&req, &plan);
    if (got != k || plan.approx != approx || plan.host_pages != host_pages || plan.walk_pages != W) {
        fprintf(stderr, "sweep: hbm=%u extra=%u min_load=%u w=%u -> k=%u approx=%u host=%u W=%u"
                " (want %u %u %u %u)\n", c->hbm, c->extra_tok, c->min_load, c->approx, got,
                plan.approx, plan.host_pages, plan.walk_pages, k, approx, host_pages, W);
        assert(0);
    }
    sw_counts[k == 0 ? 0 : approx ? 3 : host_pages ? 2 : 1]++;
    assert(plan.resume_pages == k && plan.replay_from_tok == k * PAGE_TOKS && plan.n_tokens == ntok);
    assert(plan.reuse_hbm_pages == (W < k ? W : k));
    uint32_t swn = k < WIN_PAGES ? k : WIN_PAGES;
    assert(plan.swa_n == swn && plan.win_first == k - swn);
    if (plan.reuse_hbm_pages) {
        uint32_t lastp = plan.reuse_hbm_pages - 1;
        const uint8_t *nd = (const uint8_t *)tree.nodes + (size_t)plan.last_node * 64u;
        assert(*(const uint64_t *)nd == hashes[lastp]);
    } else {
        assert(plan.last_node == RADIX_NULL);
    }
    for (uint32_t i = 0; i < host_pages; i++) {
        assert(pids[i] == (uint32_t)hfp[W + i] && page_pin(&hf.ht, pids[i]) == 1);
    }
    assert(hf.ht.lru_count == ready_f - host_pages);
    uint32_t swa_pinned = 0;
    for (uint32_t i = 0; i < WIN_PAGES; i++) {
        if (i >= swn) { assert(src[i] == PLAN_SWA_NONE); continue; }
        uint32_t p = plan.win_first + i;
        int32_t want = (p < W && c->hbm_swa[p]) ? PLAN_SWA_HBM
                     : c->hswa[p] == 1 ? hsp[p] : PLAN_SWA_NONE;
        assert(src[i] == want);
        if (!approx) assert(want != PLAN_SWA_NONE);
        if (want >= 0) { assert(page_pin(&hs.ht, (uint32_t)want) == 1); swa_pinned++; }
        if (want == PLAN_SWA_HBM) {
            /* the plan holds its own reference to the node's live SWA page */
            uint32_t pid = tree.nodes[nodes[p]].pid_swa;
            assert(hbm_ref[i] == pid && swap.ref_cnt[pid] == 2);
        } else {
            assert(hbm_ref[i] == RADIX_NULL);
        }
    }
    for (uint32_t i = swn; i < WIN_PAGES; i++) assert(hbm_ref[i] == RADIX_NULL);
    assert(hs.ht.lru_count == ready_s - swa_pinned);

    /* another request trims SWA on the pinned path while the
     * restore copies. The plan's own SWA references survive the trim. */
    if (plan.reuse_hbm_pages && sw_rand(2)) radix_swa_trim(&tree, plan.last_node, 0);

    /* ---- apply the restore (as restore_finish does); the radix hit must
     * then be exactly k ---- */
    if (k) {
        uint32_t nf[SW_NP], ns[SW_NP];
        for (uint32_t p = 0; p < k; p++) {
            nf[p] = p < W ? RADIX_NULL : (uint32_t)kv_pool_alloc(&full);
            ns[p] = RADIX_NULL;
            if (p >= plan.win_first && src[p - plan.win_first] >= 0) ns[p] = (uint32_t)kv_pool_alloc(&swap);
            if (p >= plan.win_first && src[p - plan.win_first] == PLAN_SWA_HBM) ns[p] = hbm_ref[p - plan.win_first];
        }
        assert(radix_insert(&tree, toks, k * PAGE_TOKS, nf, ns) >= 0);
        for (uint32_t p = 0; p < k; p++) {
            if (nf[p] != RADIX_NULL) kv_pool_release(&full, nf[p]);
            if (ns[p] != RADIX_NULL && src[p - plan.win_first] >= 0) kv_pool_release(&swap, ns[p]);
        }
    }
    uint32_t last = RADIX_NULL;
    uint32_t m = radix_match_prefix(&tree, toks, nfull * PAGE_TOKS, NULL, NULL, &last);
    if (approx) assert(m < k); else assert(m == k);

    /* the plan pinned the HBM path [0, min(W, k)): nothing there can be evicted */
    if (plan.reuse_hbm_pages) {
        uint32_t live = tree.live_nodes;
        radix_evict_lru(&tree, N_HBM, 0);
        assert(radix_match_walk(&tree, toks, plan.reuse_hbm_pages, nodes) == plan.reuse_hbm_pages);
        (void)live;
    }
    kv_offload_plan_release(&req, &plan);
    assert(hf.ht.lru_count == ready_f && hs.ht.lru_count == ready_s);
    /* after release the whole tree is evictable again */
    radix_evict_lru(&tree, N_HBM, N_HBM);
    assert(tree.live_nodes == 0);
    host_rig_free(&hf); host_rig_free(&hs);
    free(fa); free(sa); free(ra);
}

static void sweep_fill(SweepCase *c, uint32_t pswa, uint32_t phf, uint32_t phs) {
    static const uint32_t ml[] = {0, 64, 160, 8192};
    static const uint32_t ap[] = {0, 0, 3, 8, 30};
    static const uint32_t ex[] = {0, 1, 5};
    c->hbm = sw_rand(SW_NP + 1);
    c->extra_tok = ex[sw_rand(3)];
    c->min_load = ml[sw_rand(4)];
    c->approx = ap[sw_rand(5)];
    uint32_t gap = sw_rand(4) ? SW_NP : c->hbm + sw_rand(SW_NP + 1 - c->hbm);
    for (uint32_t p = 0; p < SW_NP; p++) {
        c->hbm_swa[p] = p < c->hbm && sw_rand(100) < pswa;
        c->hfull[p] = (p >= c->hbm || sw_rand(4) == 0) && p != gap && sw_rand(100) < phf
                    ? (sw_rand(16) ? 1 : 2) : 0;
        c->hswa[p] = sw_rand(100) < phs ? (sw_rand(16) ? 1 : 2) : 0;
    }
}

static void test6_restore_planner(void) {
    printf("[TEST 6] kv_offload_plan_restore sweep vs oracle (window %u pages)...\n", WIN_PAGES);
    /* named cases from the red team */
    SweepCase c;
    memset(&c, 0, sizeof(c));
    /* deep HBM image, short host part, only a far exact point below:
     * the rewind is bounded by min_load, so the host part is loaded */
    c.hbm = 16; c.min_load = 64; c.extra_tok = 1;
    for (uint32_t p = 0; p < 16; p++) c.hbm_swa[p] = p < 1;
    for (uint32_t p = 16; p < SW_NP; p++) { c.hfull[p] = 1; c.hswa[p] = p >= 16; }
    run_sweep_case(&c);
    /* exact point in range must beat approx at the same depth */
    memset(&c, 0, sizeof(c));
    c.hbm = 1; c.hbm_swa[0] = 1; c.approx = 8; c.min_load = 8192; c.extra_tok = 1;
    for (uint32_t p = 1; p < SW_NP; p++) c.hfull[p] = 1;
    for (uint32_t p = 0; p < 4; p++) c.hswa[p] = 1;
    run_sweep_case(&c);
    /* random sweep at several densities */
    static const uint32_t dens[][3] = {{100, 100, 100}, {90, 95, 60}, {60, 90, 30}, {30, 80, 10}, {0, 70, 50}};
    sw_rng = 0x9E3779B97F4A7C15ULL;
    uint32_t n = 0;
    for (uint32_t d = 0; d < 5; d++)
        for (uint32_t i = 0; i < 4000; i++, n++) {
            sweep_fill(&c, dens[d][0], dens[d][1], dens[d][2]);
            run_sweep_case(&c);
        }
    printf("  -> PASSED (%u random + 2 named; cold %u, hbm-only %u, host %u, approx %u)\n",
           n, sw_counts[0], sw_counts[1], sw_counts[2], sw_counts[3]);
    assert(sw_counts[0] && sw_counts[1] && sw_counts[2] && sw_counts[3]);
}

/* SWA hand-off: shared pages are demoted but not counted
 * as pending; live SWA pages are handed off with their full page. */
static void test8_demote_shared_and_swa(void) {
    printf("[TEST 8] radix_evict_lru_ex: shared pages, SWA hand-off, bad hashes...\n");
    const uint32_t N = 16, NP = 4;
    uint8_t *fa = calloc(1, N * 6u), *sa = calloc(1, N * 6u), *ra = calloc(1, 64u * 132u + 128u * 16u);
    KvPool full, swap;
    RadixTree tree;
    kv_pool_init(&full, N, fa);
    kv_pool_init(&swap, N, sa);
    assert(radix_init(&tree, 64, 128, ra, &full, &swap) == 0);
    uint32_t toks[NP * PAGE_TOKS], fp[NP], spg[NP];
    make_toks(toks, NP * PAGE_TOKS, 29);
    for (uint32_t p = 0; p < NP; p++) { fp[p] = (uint32_t)kv_pool_alloc(&full); spg[p] = (uint32_t)kv_pool_alloc(&swap); }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, fp, spg) >= 0);
    /* pages 2 and 3 stay referenced by a live request (refcount 2) */
    for (uint32_t p = 0; p < 2; p++) { kv_pool_release(&full, fp[p]); kv_pool_release(&swap, spg[p]); }
    assert(kv_pool_free_count(&full) == N - NP);
    RadixDemoteRec recs[8];
    uint32_t n = 0;
    /* need 2 more free full pages: 3 and 2 free nothing, so 1 and 0 go too */
    uint32_t ev = radix_evict_lru_ex(&tree, N - NP + 2, 0, recs, 8, &n);
    assert(ev == NP && n == NP);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t p = NP - 1 - i;
        assert(recs[i].pid_full == fp[p] && recs[i].pid_swa == spg[p]);
    }
    assert(kv_pool_free_count(&swap) == N - NP);    /* SWA handed off, not released */
    for (uint32_t i = 0; i < n; i++) { kv_pool_release(&full, recs[i].pid_full); kv_pool_release(&swap, recs[i].pid_swa); }
    assert(kv_pool_free_count(&full) == N - 2 && kv_pool_free_count(&swap) == N - 2);
    /* reserved hashes and a NULL token pointer are refused */
    HostRig r;
    host_rig_init(&r, 4, 8);
    assert(host_tier_put_begin(&r.ht, 0, toks) == -1);
    assert(host_tier_put_begin(&r.ht, 1, toks) == -1);
    assert(host_tier_put_begin(&r.ht, 12345, NULL) == -1);
    assert(r.ht.entries == 0 && r.ht.stat_evictions == 0);
    /* radix_match_walk ignores SWA state and does not touch stats */
    uint32_t fp2[NP], sp2[NP], nodes[NP];
    for (uint32_t p = 0; p < NP; p++) { fp2[p] = (uint32_t)kv_pool_alloc(&full); sp2[p] = RADIX_NULL; }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, fp2, sp2) >= 0);
    uint64_t lookups = tree.stat_lookups;
    assert(radix_match_walk(&tree, toks, NP, nodes) == NP);
    assert(tree.stat_lookups == lookups);
    uint32_t last;
    assert(radix_match_prefix(&tree, toks, NP * PAGE_TOKS, NULL, NULL, &last) == 0);  /* no live SWA */
    host_rig_free(&r);
    free(fa); free(sa); free(ra);
    printf("  -> PASSED\n");
}

/* WRITING pages are invisible; abort/put_end/unpin act only on the right state */
static void test7_writing_vs_ready(void) {
    printf("[TEST 7] WRITING vs READY page states...\n");
    HostRig r;
    host_rig_init(&r, 8, 16);
    uint32_t toks[2 * PAGE_TOKS];
    make_toks(toks, 2 * PAGE_TOKS, 5);
    uint64_t h0 = radix_hash_block(RADIX_FNV_OFFSET, toks);
    uint64_t h1 = radix_hash_block(h0, toks + PAGE_TOKS);
    int32_t p0 = host_tier_put_begin(&r.ht, h0, toks);
    int32_t p1 = host_tier_put_begin(&r.ht, h1, toks + PAGE_TOKS);
    assert(p0 >= 0 && p1 >= 0);
    uint32_t out[2];
    /* both WRITING: invisible to find, lookup, pin; dup still suppressed */
    assert(host_tier_find(&r.ht, h0) == -1);
    assert(host_tier_lookup_run(&r.ht, RADIX_FNV_OFFSET, toks, 2, out) == 0);
    assert(host_tier_put_begin(&r.ht, h0, toks) == -2);
    host_tier_pin(&r.ht, (uint32_t)p0);
    assert(page_pin(&r.ht, (uint32_t)p0) == 1);              /* writer pin only */
    host_tier_unpin(&r.ht, (const uint32_t *)&p0, 1);        /* reader unpin ignores WRITING */
    assert(page_pin(&r.ht, (uint32_t)p0) == 1);
    /* p0 READY, p1 still WRITING: the run stops at p1 */
    host_tier_put_end(&r.ht, (uint32_t)p0);
    assert(host_tier_find(&r.ht, h0) == p0 && page_pin(&r.ht, (uint32_t)p0) == 0);
    assert(host_tier_lookup_run(&r.ht, RADIX_FNV_OFFSET, toks, 2, out) == 1 && out[0] == (uint32_t)p0);
    /* a second put_end on a READY page must not steal the reader's pin */
    host_tier_put_end(&r.ht, (uint32_t)p0);
    assert(page_pin(&r.ht, (uint32_t)p0) == 1);
    /* abort on a READY (pinned) page is a no-op */
    host_tier_put_abort(&r.ht, (uint32_t)p0);
    assert(host_tier_find(&r.ht, h0) == p0);
    /* abort the WRITING page: removed, pool page returned */
    uint32_t free_before = kv_pool_free_count(&r.pool);
    host_tier_put_abort(&r.ht, (uint32_t)p1);
    assert(kv_pool_free_count(&r.pool) == free_before + 1);
    assert(host_tier_put_begin(&r.ht, h1, toks + PAGE_TOKS) >= 0);   /* hash reusable */
    /* drop refuses a pinned page and a WRITING page */
    assert(host_tier_drop(&r.ht, (uint32_t)p0) == -1);
    /* pinned reader page survives eviction, then unpins into the LRU */
    assert(host_tier_evict(&r.ht, 8) == 0);
    host_tier_unpin(&r.ht, out, 1);
    assert(page_pin(&r.ht, (uint32_t)p0) == 0 && r.ht.lru_count == 1);
    assert(host_tier_drop(&r.ht, (uint32_t)p0) == 0 && host_tier_find(&r.ht, h0) == -1);
    assert(r.ht.lru_count == 0);
    host_rig_free(&r);
    printf("  -> PASSED\n");
}

/* injected state mismatches must not give an exact plan */
static void test9_state_mismatch(void) {
    printf("[TEST 9] node without a full page; stale tokens on a host SWA page...\n");
    const uint32_t NP = 12, N_HBM = 64;
    uint8_t *fa = calloc(1, N_HBM * 6u), *sa = calloc(1, N_HBM * 6u);
    uint8_t *ra = calloc(1, 64u * 132u + 128u * 16u);
    KvPool full, swap;
    RadixTree tree;
    kv_pool_init(&full, N_HBM, fa);
    kv_pool_init(&swap, N_HBM, sa);
    assert(radix_init(&tree, 64, 128, ra, &full, &swap) == 0);
    HostRig hf, hs;
    host_rig_init(&hf, 32, 64);
    host_rig_init(&hs, 32, 64);
    uint32_t toks[NP * PAGE_TOKS + 1], nf[NP], ns[NP], nodes[NP], pids[NP], hbm_ref[WIN_PAGES];
    uint64_t scratch[NP];
    int32_t src[WIN_PAGES];
    make_toks(toks, NP * PAGE_TOKS + 1, 41);
    /* (1) page 2 inserted without a full page, every SWA page live */
    for (uint32_t p = 0; p < NP; p++) {
        nf[p] = p == 2 ? RADIX_NULL : (uint32_t)kv_pool_alloc(&full);
        ns[p] = (uint32_t)kv_pool_alloc(&swap);
    }
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, nf, ns) >= 0);
    assert(radix_match_prefix(&tree, toks, NP * PAGE_TOKS, NULL, NULL, NULL) == 2);
    assert(radix_match_walk(&tree, toks, NP, nodes) == 2);
    OffloadPlanReq req = {&tree, &hf.ht, &hs.ht, toks, nodes, pids, scratch,
                          NP * PAGE_TOKS + 1, 0, 0, 0, src, hbm_ref};
    OffloadPlan plan;
    assert(kv_offload_plan_restore(&req, &plan) == 2 && plan.walk_pages == 2);
    kv_offload_plan_release(&req, &plan);
    /* a restore that supplies the page refills the node; the hit is whole */
    uint32_t fill[NP], none[NP];
    for (uint32_t p = 0; p < NP; p++) { fill[p] = RADIX_NULL; none[p] = RADIX_NULL; }
    fill[2] = (uint32_t)kv_pool_alloc(&full);
    assert(radix_insert(&tree, toks, NP * PAGE_TOKS, fill, none) >= 0);
    kv_pool_release(&full, fill[2]);
    assert(full.ref_cnt[fill[2]] == 1);
    assert(radix_match_prefix(&tree, toks, NP * PAGE_TOKS, NULL, NULL, NULL) == NP);
    for (uint32_t p = 0; p < NP; p++) {
        if (nf[p] != RADIX_NULL) kv_pool_release(&full, nf[p]);
        kv_pool_release(&swap, ns[p]);
    }
    radix_evict_lru(&tree, N_HBM, N_HBM);
    assert(tree.live_nodes == 0);

    /* (2) everything on the host; the last window page's host SWA copy has
     * the right key but stale tokens */
    uint64_t h = RADIX_FNV_OFFSET;
    for (uint32_t p = 0; p < NP; p++) {
        h = radix_hash_block(h, toks + p * PAGE_TOKS);
        int32_t a = host_tier_put_begin(&hf.ht, h, toks + p * PAGE_TOKS);
        assert(a >= 0);
        host_tier_put_end(&hf.ht, (uint32_t)a);
        uint32_t bad[16];
        memcpy(bad, toks + p * PAGE_TOKS, sizeof(bad));
        if (p == NP - 1) bad[7] ^= 1;
        a = host_tier_put_begin(&hs.ht, h, bad);
        assert(a >= 0);
        host_tier_put_end(&hs.ht, (uint32_t)a);
    }
    uint32_t k = kv_offload_plan_restore(&req, &plan);
    assert(k < NP && plan.approx == 0);
    for (uint32_t i = 0; i < plan.swa_n; i++) assert(src[i] >= 0);
    kv_offload_plan_release(&req, &plan);
    assert(hf.ht.lru_count == NP && hs.ht.lru_count == NP);
    host_rig_free(&hf); host_rig_free(&hs);
    free(fa); free(sa); free(ra);
    printf("  -> PASSED (k=%u of %u)\n", k, NP);
}

int main(void) {
    test1_init_args();
    test2_put_find_lru_evict();
    test3_map_churn();
    test4_radix_demote_restore();
    test5_out_cap_overflow();
    test6_restore_planner();
    test7_writing_vs_ready();
    test9_state_mismatch();
    test8_demote_shared_and_swa();
    printf("ALL KV HOST TIER TESTS PASSED\n");
    return 0;
}
