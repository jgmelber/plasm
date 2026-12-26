// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_kv_offload.c
 * CPU tests for the KV offload engine (kv_offload.asm) on top of the host
 * tiers and planner (kv_host_tier.asm) and the hybrid radix tree.
 *
 * Pure CPU: "HBM" is a host array and the copy backend is a fake queue that
 * runs memcpy only when the test lets it, so copies in flight are visible.
 * Every page holds a fingerprint of (page hash, pool), so a restore can be
 * checked byte for byte. Built with KV_SWA_WINDOW_DEFAULT = 128 (8 pages).
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_NULL 0xFFFFFFFFu
#define RADIX_FNV_OFFSET 0xCBF29CE484222325ULL
#define PAGE_TOKS 16u
#ifndef WIN_PAGES
#error "build with -DWIN_PAGES"
#endif

typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages, free_top, alloc_count, _pad;
} KvPool;

typedef struct {
    void      *nodes, *hash_tbl;
    uint32_t  *tok_arena, *node_free_stack;
    KvPool    *full_pool, *swa_pool;
    uint32_t   max_nodes, hash_cap, hash_mask, node_free_top;
    uint32_t   live_nodes, lru_head, lru_tail, lru_count;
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

typedef struct {
    uint32_t state, pending, k, host_pages;
    const uint32_t *tokens;
    uint32_t *full_pages, *swa_pages, *host_pids;
    int32_t  *swa_src;
    uint32_t  swa_n, win_first, last_node, walk;
    uint32_t  gen, _pad;
} RestoreRec;

typedef struct { uint64_t ticket; uint32_t kind, pool, hbm, host, rid, bytes; } OffloadOp;

typedef struct {
    RadixTree *tree;
    HostTier  *host_full, *host_swa;
    KvPool    *full_pool, *swa_pool;
    uint32_t   pend_full, pend_swa;
    uint64_t   _rsv1, full_page_bytes, swa_page_bytes;
    void      *copy_ctx;
    uint64_t (*copy_submit)(void *ctx, uint32_t dir, uint32_t pool, uint32_t hbm_pid, uint64_t host);
    uint64_t (*copy_done)(void *ctx);
    OffloadOp *ops;
    RadixDemoteRec *recs;
    RestoreRec *restores;
    uint32_t   ops_cap, rec_cap, rs_cap, ops_head, ops_count, _pad;
    uint64_t   inflight_bytes, max_inflight;
    uint64_t   stat_demoted, stat_demote_drop, stat_restored, stat_restores;
} OffloadEngine;

_Static_assert(sizeof(RadixTree) == 128, "RadixTree");
_Static_assert(sizeof(RadixDemoteRec) == 80, "RadixDemoteRec");
_Static_assert(sizeof(HostTier) == 128, "HostTier");
_Static_assert(sizeof(OffloadPlanReq) == 88, "OffloadPlanReq");
_Static_assert(sizeof(OffloadPlan) == 40, "OffloadPlan");
_Static_assert(sizeof(RestoreRec) == 80, "RestoreRec");
_Static_assert(sizeof(OffloadOp) == 32, "OffloadOp");
_Static_assert(sizeof(OffloadEngine) == 192, "OffloadEngine");

extern void     kv_pool_init(KvPool *p, uint32_t n, void *arena);
extern int32_t  kv_pool_alloc(KvPool *p);
extern int32_t  kv_pool_release(KvPool *p, uint32_t pid);
extern uint32_t kv_pool_free_count(const KvPool *p);
extern int32_t  radix_init(RadixTree *t, uint32_t max_nodes, uint32_t hash_cap,
                           void *mem, KvPool *full, KvPool *swa);
extern uint32_t radix_match_prefix(RadixTree *t, const uint32_t *toks, uint32_t n_toks,
                                   uint32_t *out_full, uint32_t *out_swa, uint32_t *out_last);
extern int32_t  radix_insert(RadixTree *t, const uint32_t *toks, uint32_t n_toks,
                             const uint32_t *full, const uint32_t *swa);
extern uint64_t radix_hash_block(uint64_t parent, const uint32_t *tok16);
extern uint32_t radix_swa_trim(RadixTree *t, uint32_t last_node, uint32_t keep_pages);
extern int32_t  host_tier_init(HostTier *ht, void *mem, uint32_t cap, KvPool *pool,
                               void *arena, uint64_t page_bytes);
extern int32_t  host_tier_find(HostTier *ht, uint64_t hash);
extern void    *host_tier_page_ptr(HostTier *ht, uint32_t pid);
extern void     host_tier_unpin(HostTier *ht, const uint32_t *pids, uint32_t n);
extern uint32_t kv_offload_plan_restore(const OffloadPlanReq *req, OffloadPlan *plan);
extern void     kv_offload_plan_release(const OffloadPlanReq *req, const OffloadPlan *plan);
extern int32_t  kv_offload_init(OffloadEngine *e);
extern uint32_t kv_offload_demote(OffloadEngine *e, uint32_t need_full, uint32_t need_swa);
extern uint32_t kv_offload_poll(OffloadEngine *e);
extern int32_t  kv_offload_restore_begin(OffloadEngine *e, const OffloadPlanReq *req,
                                         const OffloadPlan *plan, uint32_t *full, uint32_t *swa);
extern uint32_t kv_offload_restore_state(OffloadEngine *e, uint32_t rid);
extern int32_t  kv_offload_restore_finish(OffloadEngine *e, uint32_t rid);
extern void     kv_offload_restore_cancel(OffloadEngine *e, uint32_t rid);

/* ---------------------------------------------------------------- fake copy queue
 * The HBM side is plane-separated like the DSv4 pools: page p of a pool is
 * plane_bytes[i] bytes at plane_base[i] + p * plane_bytes[i] for each plane
 * i; the host page is the planes packed in order. */
#define FQ_CAP 8192u
#define MAX_PLANES 4u
typedef struct {
    uint32_t n;
    uint32_t bytes[MAX_PLANES];
    uint8_t *base[MAX_PLANES];
} PlaneSet;
typedef struct {
    struct { uint32_t dir, pool, pid; uint64_t host; } q[FQ_CAP];
    PlaneSet ps[2];                           /* 0 full, 1 SWA */
    uint64_t submitted, executed, allow;
    uint64_t refuse_after;                    /* refuse submits once submitted reaches this */
    uint64_t d2h, h2d;
} FakeCopy;

static void plane_copy(const PlaneSet *ps, uint32_t pid, uint8_t *host, int to_host) {
    uint32_t off = 0;
    for (uint32_t i = 0; i < ps->n; i++) {
        uint8_t *h = ps->base[i] + (size_t)pid * ps->bytes[i];
        if (to_host) memcpy(host + off, h, ps->bytes[i]); else memcpy(h, host + off, ps->bytes[i]);
        off += ps->bytes[i];
    }
}
static uint64_t fq_submit(void *ctx, uint32_t dir, uint32_t pool, uint32_t pid, uint64_t host) {
    FakeCopy *f = ctx;
    if (f->submitted >= f->refuse_after) return 0;
    assert(f->submitted - f->executed < FQ_CAP && pool < 2 && dir < 2);
    f->q[f->submitted % FQ_CAP].dir = dir;
    f->q[f->submitted % FQ_CAP].pool = pool;
    f->q[f->submitted % FQ_CAP].pid = pid;
    f->q[f->submitted % FQ_CAP].host = host;
    if (dir) f->h2d++; else f->d2h++;
    return ++f->submitted;
}
static uint64_t fq_done(void *ctx) {
    FakeCopy *f = ctx;
    while (f->executed < f->submitted && f->executed < f->allow) {
        uint64_t i = f->executed % FQ_CAP;
        plane_copy(&f->ps[f->q[i].pool], f->q[i].pid, (uint8_t *)(uintptr_t)f->q[i].host, f->q[i].dir == 0);
        f->executed++;
    }
    return f->executed;
}

/* ---------------------------------------------------------------- rig */
#define FULL_B 64u
#define SWA_B  128u
typedef struct {
    KvPool full, swa, hf_pool, hs_pool;
    RadixTree tree;
    HostTier hf, hs;
    OffloadEngine e;
    FakeCopy *fq;
    uint8_t *hbm_full, *hbm_swa, *mem[8];
    uint32_t n_hbm, n_host;
} Rig;

static void rig_init(Rig *r, uint32_t n_hbm, uint32_t n_host, uint32_t max_nodes) {
    memset(r, 0, sizeof(*r));
    r->n_hbm = n_hbm; r->n_host = n_host;
    uint32_t hcap = 1; while (hcap <= max_nodes * 2) hcap <<= 1;
    uint32_t tcap = 1; while (tcap <= n_host * 2) tcap <<= 1;
    r->mem[0] = calloc(1, n_hbm * 6u);
    r->mem[1] = calloc(1, n_hbm * 6u);
    r->mem[2] = calloc(1, (size_t)max_nodes * 132u + (size_t)hcap * 16u);
    r->mem[3] = calloc(1, n_host * 6u);
    r->mem[4] = calloc(1, n_host * 6u);
    r->mem[5] = calloc(1, (size_t)tcap * 16u + (size_t)n_host * 96u);
    r->mem[6] = calloc(1, (size_t)tcap * 16u + (size_t)n_host * 96u);
    r->mem[7] = calloc(n_host, FULL_B + SWA_B);
    r->hbm_full = calloc(n_hbm, FULL_B);      /* backing store of the planes */
    r->hbm_swa = calloc(n_hbm, SWA_B);
    kv_pool_init(&r->full, n_hbm, r->mem[0]);
    kv_pool_init(&r->swa, n_hbm, r->mem[1]);
    assert(radix_init(&r->tree, max_nodes, hcap, r->mem[2], &r->full, &r->swa) == 0);
    kv_pool_init(&r->hf_pool, n_host, r->mem[3]);
    kv_pool_init(&r->hs_pool, n_host, r->mem[4]);
    assert(host_tier_init(&r->hf, r->mem[5], tcap, &r->hf_pool, r->mem[7], FULL_B) == 0);
    assert(host_tier_init(&r->hs, r->mem[6], tcap, &r->hs_pool, r->mem[7] + (size_t)n_host * FULL_B, SWA_B) == 0);
    r->fq = calloc(1, sizeof(FakeCopy));
    r->fq->allow = UINT64_MAX;
    r->fq->refuse_after = UINT64_MAX;
    static const uint32_t fpl[] = {32, 16, 16}, spl[] = {64, 32, 16, 16};
    uint8_t *b = r->hbm_full;
    r->fq->ps[0].n = 3;
    for (uint32_t i = 0; i < 3; i++) { r->fq->ps[0].bytes[i] = fpl[i]; r->fq->ps[0].base[i] = b; b += (size_t)n_hbm * fpl[i]; }
    b = r->hbm_swa;
    r->fq->ps[1].n = 4;
    for (uint32_t i = 0; i < 4; i++) { r->fq->ps[1].bytes[i] = spl[i]; r->fq->ps[1].base[i] = b; b += (size_t)n_hbm * spl[i]; }
    OffloadEngine *e = &r->e;
    e->tree = &r->tree; e->host_full = &r->hf; e->host_swa = &r->hs;
    e->full_pool = &r->full; e->swa_pool = &r->swa;
    e->full_page_bytes = FULL_B; e->swa_page_bytes = SWA_B;
    e->copy_ctx = r->fq; e->copy_submit = fq_submit; e->copy_done = fq_done;
    e->ops_cap = 1024; e->ops = calloc(e->ops_cap, sizeof(OffloadOp));
    e->rec_cap = 256; e->recs = calloc(e->rec_cap, sizeof(RadixDemoteRec));
    e->rs_cap = 8; e->restores = calloc(e->rs_cap, sizeof(RestoreRec));
    assert(kv_offload_init(e) == 0);
}

static void rig_free(Rig *r) {
    for (int i = 0; i < 8; i++) free(r->mem[i]);
    free(r->hbm_full); free(r->hbm_swa); free(r->fq);
    free(r->e.ops); free(r->e.recs); free(r->e.restores);
}

static void fp_fill(uint8_t *dst, uint32_t n, uint64_t hash, uint32_t pool) {
    for (uint32_t i = 0; i < n; i += 8) {
        uint64_t v = hash * 0x9E3779B97F4A7C15ULL + (uint64_t)pool * 0x632BE59BD9B4E019ULL + i;
        memcpy(dst + i, &v, 8);
    }
}
static int fp_check(const uint8_t *src, uint32_t n, uint64_t hash, uint32_t pool) {
    uint8_t want[SWA_B];
    fp_fill(want, n, hash, pool);
    return memcmp(src, want, n) == 0;
}

static void hbm_fill(Rig *r, uint32_t pool, uint32_t pid, uint64_t hash) {
    uint8_t buf[SWA_B];
    fp_fill(buf, pool ? SWA_B : FULL_B, hash, pool);
    plane_copy(&r->fq->ps[pool], pid, buf, 0);
}
static int hbm_check(Rig *r, uint32_t pool, uint32_t pid, uint64_t hash) {
    uint8_t buf[SWA_B];
    plane_copy(&r->fq->ps[pool], pid, buf, 1);
    return fp_check(buf, pool ? SWA_B : FULL_B, hash, pool);
}

static void make_toks(uint32_t *t, uint32_t n, uint32_t seed) {
    for (uint32_t i = 0; i < n; i++) t[i] = seed * 100003u + i * 7u + 1u;
}
static void page_hashes(const uint32_t *toks, uint32_t np, uint64_t *h) {
    uint64_t x = RADIX_FNV_OFFSET;
    for (uint32_t p = 0; p < np; p++) { x = radix_hash_block(x, toks + p * PAGE_TOKS); h[p] = x; }
}

/* Simulated prefill commit: pages [have, np) get new HBM pages with
 * fingerprints; SWA pages only for the trailing window (older ones trimmed). */
static int commit_pages(Rig *r, const uint32_t *toks, uint32_t np) {
    uint64_t h[256];
    uint32_t fullp[256], swap[256], outf[256], outs[256], last;
    page_hashes(toks, np, h);
    uint32_t have = radix_match_prefix(&r->tree, toks, np * PAGE_TOKS, outf, outs, &last);
    (void)have;
    uint32_t need_f = np, need_s = WIN_PAGES;
    if (kv_pool_free_count(&r->full) < need_f || kv_pool_free_count(&r->swa) < need_s) {
        kv_offload_demote(&r->e, need_f, need_s);
        r->fq->allow = UINT64_MAX;
        kv_offload_poll(&r->e);
        if (kv_pool_free_count(&r->full) < need_f || kv_pool_free_count(&r->swa) < need_s) return 0;
    }
    for (uint32_t p = 0; p < np; p++) {
        fullp[p] = (uint32_t)kv_pool_alloc(&r->full);
        hbm_fill(r, 0, fullp[p], h[p]);
        swap[p] = RADIX_NULL;
        if (p + WIN_PAGES >= np) {
            swap[p] = (uint32_t)kv_pool_alloc(&r->swa);
            hbm_fill(r, 1, swap[p], h[p]);
        }
    }
    assert(radix_insert(&r->tree, toks, np * PAGE_TOKS, fullp, swap) >= 0);
    for (uint32_t p = 0; p < np; p++) {
        kv_pool_release(&r->full, fullp[p]);
        if (swap[p] != RADIX_NULL) kv_pool_release(&r->swa, swap[p]);
    }
    return 1;
}

/* The radix hit for toks must be k with fingerprints on every page and on
 * the window's SWA pages. */
static void check_hit(Rig *r, const uint32_t *toks, uint32_t nfull, uint32_t k) {
    uint64_t h[256];
    uint32_t outf[256], outs[256], last;
    page_hashes(toks, nfull, h);
    uint32_t m = radix_match_prefix(&r->tree, toks, nfull * PAGE_TOKS, outf, outs, &last);
    assert(m >= k);
    for (uint32_t p = 0; p < k; p++) {
        assert(hbm_check(r, 0, outf[p], h[p]));
        if (p + WIN_PAGES >= k) {
            assert(outs[p] != RADIX_NULL);
            assert(hbm_check(r, 1, outs[p], h[p]));
        }
    }
}

typedef struct {
    OffloadPlanReq req;
    OffloadPlan plan;
    uint32_t nodes[256], pids[256], fullp[256], swap[256];
    uint64_t hashes[256];
    int32_t src[WIN_PAGES];
    uint32_t hbm_ref[WIN_PAGES];
} Restore;

static uint32_t plan(Rig *r, Restore *s, const uint32_t *toks, uint32_t ntok) {
    memset(&s->req, 0, sizeof(s->req));
    s->req.tree = &r->tree; s->req.host_full = &r->hf; s->req.host_swa = &r->hs;
    s->req.tokens = toks; s->req.nodes = s->nodes; s->req.host_pids = s->pids;
    s->req.hashes = s->hashes; s->req.n_tokens = ntok; s->req.min_load_tokens = 0;
    s->req.swa_src = s->src;
    s->req.swa_hbm = s->hbm_ref;
    return kv_offload_plan_restore(&s->req, &s->plan);
}

static void check_quiet(Rig *r) {
    /* no copies, no restores, no host pins */
    assert(r->e.ops_count == 0 && r->e.inflight_bytes == 0);
    for (uint32_t i = 0; i < r->e.rs_cap; i++) assert(r->e.restores[i].state == 0);
    assert(r->hf.lru_count == r->hf.entries && r->hs.lru_count == r->hs.entries);
}

/* ---------------------------------------------------------------- tests */
static void test1_demote(void) {
    printf("[TEST 1] demote: WRITING until the copy lands, then READY + HBM freed...\n");
    Rig r;
    rig_init(&r, 32, 64, 64);
    const uint32_t NP = 10;
    uint32_t toks[NP * PAGE_TOKS + 1];
    uint64_t h[NP];
    make_toks(toks, NP * PAGE_TOKS + 1, 3);
    page_hashes(toks, NP, h);
    assert(commit_pages(&r, toks, NP));
    assert(kv_pool_free_count(&r.full) == 32 - NP && kv_pool_free_count(&r.swa) == 32 - WIN_PAGES);
    r.fq->allow = 0;
    assert(kv_offload_demote(&r.e, 32, 0) == NP);
    assert(r.e.ops_count == NP + WIN_PAGES && r.e.stat_demoted == NP + WIN_PAGES);
    assert(r.tree.live_nodes == 0);
    for (uint32_t p = 0; p < NP; p++) assert(host_tier_find(&r.hf, h[p]) == -1);   /* WRITING */
    assert(kv_pool_free_count(&r.full) == 32 - NP);          /* still owned by the copies */
    assert(kv_offload_poll(&r.e) == 0);
    r.fq->allow = 5;                                         /* first 5 copies land */
    assert(kv_offload_poll(&r.e) == 5);
    r.fq->allow = UINT64_MAX;
    assert(kv_offload_poll(&r.e) == NP + WIN_PAGES - 5);
    assert(kv_pool_free_count(&r.full) == 32 && kv_pool_free_count(&r.swa) == 32);
    for (uint32_t p = 0; p < NP; p++) {
        int32_t hp = host_tier_find(&r.hf, h[p]);
        assert(hp >= 0 && fp_check(host_tier_page_ptr(&r.hf, (uint32_t)hp), FULL_B, h[p], 0));
        int32_t sp = host_tier_find(&r.hs, h[p]);
        if (p + WIN_PAGES >= NP) assert(sp >= 0 && fp_check(host_tier_page_ptr(&r.hs, (uint32_t)sp), SWA_B, h[p], 1));
        else assert(sp == -1);
    }
    check_quiet(&r);
    /* duplicate demote: the host already has the page -> HBM released, no copy */
    assert(commit_pages(&r, toks, NP));
    uint64_t sub = r.fq->submitted;
    kv_offload_demote(&r.e, 32, 0);
    assert(r.fq->submitted == sub && kv_pool_free_count(&r.full) == 32 && kv_pool_free_count(&r.swa) == 32);
    /* byte budget: room for 3 full pages in flight. Back-pressure: one record
     * (page 9 full 64 B + its SWA 128 B = 192 B) per round, nothing dropped;
     * the whole branch reaches the host and restores in full. */
    uint32_t t2[NP * PAGE_TOKS + 1];
    make_toks(t2, NP * PAGE_TOKS + 1, 4);
    assert(commit_pages(&r, t2, NP));
    r.e.max_inflight = 3 * FULL_B;
    r.fq->allow = r.fq->executed;
    uint64_t drops = r.e.stat_demote_drop;
    uint32_t f0 = kv_pool_free_count(&r.full), s0 = kv_pool_free_count(&r.swa);
    assert(kv_offload_demote(&r.e, 32, 0) == 1);
    assert(r.e.ops_count == 2 && r.e.inflight_bytes == FULL_B + SWA_B);
    assert(kv_pool_free_count(&r.full) == f0 && kv_pool_free_count(&r.swa) == s0);
    assert(kv_offload_demote(&r.e, 32, 0) == 0);          /* no room: no eviction */
    assert(r.e.stat_demote_drop == drops && r.e.ops_count == 2);
    r.fq->allow = UINT64_MAX;
    for (int rounds = 0; kv_pool_free_count(&r.full) < 32; rounds++) {
        assert(rounds < 4 * (int)NP);
        kv_offload_poll(&r.e);
        kv_offload_demote(&r.e, 32, 0);
    }
    kv_offload_poll(&r.e);
    assert(r.e.stat_demote_drop == drops && r.e.inflight_bytes == 0);
    assert(kv_pool_free_count(&r.full) == 32);
    {
        Restore rs;
        assert(plan(&r, &rs, t2, NP * PAGE_TOKS + 1) == NP);  /* no shallow hole */
        kv_offload_plan_release(&rs.req, &rs.plan);
    }
    r.e.max_inflight = 0;
    /* op ring of 4 (switched while empty): two records (2 ops each) per round */
    {
        uint32_t t3[NP * PAGE_TOKS + 1];
        make_toks(t3, NP * PAGE_TOKS + 1, 5);
        assert(commit_pages(&r, t3, NP));
        uint32_t cap = r.e.ops_cap;
        assert(r.e.ops_count == 0);
        r.e.ops_cap = 4;
        r.e.ops_head = 0;                   /* head is kept masked to ops_cap */
        r.fq->allow = r.fq->executed;
        assert(kv_offload_demote(&r.e, 32, 0) == 2 && r.e.ops_count == 4);
        assert(kv_offload_demote(&r.e, 32, 0) == 0);
        r.fq->allow = UINT64_MAX;
        for (int rounds = 0; kv_pool_free_count(&r.full) < 32; rounds++) {
            assert(rounds < 4 * (int)NP);
            kv_offload_poll(&r.e);
            kv_offload_demote(&r.e, 32, 0);
        }
        kv_offload_poll(&r.e);
        assert(r.e.ops_count == 0 && r.e.stat_demote_drop == drops);
        r.e.ops_cap = cap;
        Restore rs;
        assert(plan(&r, &rs, t3, NP * PAGE_TOKS + 1) == NP);
        kv_offload_plan_release(&rs.req, &rs.plan);
    }
    r.e.max_inflight = 0;
    check_quiet(&r);
    rig_free(&r);
    printf("  -> PASSED\n");
}

static void test2_restore_roundtrip(void) {
    printf("[TEST 2] restore: plan -> begin -> copies -> READY -> finish -> exact radix hit...\n");
    Rig r;
    rig_init(&r, 48, 64, 128);
    const uint32_t NP = 20;
    uint32_t toks[NP * PAGE_TOKS + 3];
    make_toks(toks, NP * PAGE_TOKS + 3, 9);
    assert(commit_pages(&r, toks, NP));
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    assert(r.tree.live_nodes == 0 && kv_pool_free_count(&r.full) == 48);
    /* a 4-page prefix is back in HBM; pages 4..19 and the window come from the host */
    assert(commit_pages(&r, toks, 4));
    Restore s;
    uint32_t k = plan(&r, &s, toks, NP * PAGE_TOKS + 3);
    assert(k == NP && s.plan.walk_pages == 4 && s.plan.host_pages == NP - 4 && !s.plan.approx);
    r.fq->allow = r.fq->executed;
    int32_t rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0 && kv_offload_restore_state(&r.e, (uint32_t)rid) == 1);
    assert(r.e.ops_count == (NP - 4) + WIN_PAGES);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) == -2);        /* not ready */
    /* the pinned HBM path survives a demote request meanwhile */
    kv_offload_demote(&r.e, 48, 0);
    assert(r.tree.live_nodes == 4);
    r.fq->allow = r.fq->executed + 3;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 1);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 2);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) >= 0);
    check_hit(&r, toks, NP, NP);
    uint32_t last;
    assert(radix_match_prefix(&r.tree, toks, NP * PAGE_TOKS, NULL, NULL, &last) == NP);
    check_quiet(&r);
    /* everything drains back: no leaked HBM page */
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    assert(r.tree.live_nodes == 0 && kv_pool_free_count(&r.full) == 48 && kv_pool_free_count(&r.swa) == 48);
    rig_free(&r);
    printf("  -> PASSED\n");
}

static void test3_cancel_and_refuse(void) {
    printf("[TEST 3] restore cancel during copies; backend refusal mid-restore...\n");
    Rig r;
    rig_init(&r, 48, 64, 128);
    const uint32_t NP = 16;
    uint32_t toks[NP * PAGE_TOKS + 1];
    make_toks(toks, NP * PAGE_TOKS + 1, 21);
    assert(commit_pages(&r, toks, NP));
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    Restore s;
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->allow = r.fq->executed;
    int32_t rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0);
    assert(kv_pool_free_count(&r.full) == 48 - NP);
    kv_offload_restore_cancel(&r.e, (uint32_t)rid);
    assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 3);
    assert(kv_pool_free_count(&r.full) == 48 - NP);           /* copies still writing */
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 0);
    assert(kv_pool_free_count(&r.full) == 48 && kv_pool_free_count(&r.swa) == 48);
    check_quiet(&r);
    /* refusal after 5 submits: the engine owns the plan.
     * begin returns the id in state CANCELLED; the caller must not release
     * the plan and keeps its arrays until the state is free. */
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->allow = r.fq->executed;
    r.fq->refuse_after = r.fq->submitted + 5;
    rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0 && kv_offload_restore_state(&r.e, (uint32_t)rid) == 3);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) == -2);
    kv_offload_restore_cancel(&r.e, (uint32_t)rid);          /* no-op */
    assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 3);
    r.fq->refuse_after = UINT64_MAX;
    /* the copies land in steps; the restore frees itself at the last one */
    while (kv_offload_restore_state(&r.e, (uint32_t)rid) != 0) {
        r.fq->allow = r.fq->executed + 1;
        kv_offload_poll(&r.e);
    }
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_pool_free_count(&r.full) == 48 && kv_pool_free_count(&r.swa) == 48);
    check_quiet(&r);
    /* refusal on the first submit: -1, nothing consumed, the caller still
     * owns every pin of the plan */
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->refuse_after = r.fq->submitted;
    assert(kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap) == -1);
    r.fq->refuse_after = UINT64_MAX;
    assert(r.hf.lru_count == r.hf.entries - s.plan.host_pages);
    assert(kv_pool_free_count(&r.full) == 48);
    for (uint32_t i = 0; i < r.e.rs_cap; i++) assert(r.e.restores[i].state == 0);
    kv_offload_plan_release(&s.req, &s.plan);
    check_quiet(&r);
    /* the same plan can be begun after a -1 */
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->refuse_after = r.fq->submitted;
    assert(kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap) == -1);
    r.fq->refuse_after = UINT64_MAX;
    rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0);
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) >= 0);
    check_hit(&r, toks, NP, NP);
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    check_quiet(&r);
    /* a restore larger than the op ring: -3, the caller owns the plan */
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    uint32_t cap = r.e.ops_cap;
    r.e.ops_cap = 16;
    assert(kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap) == -3);
    r.e.ops_cap = cap;
    kv_offload_plan_release(&s.req, &s.plan);
    check_quiet(&r);
    /* u32 rid with garbage in the upper half of %rsi */
    {
        uint32_t (*state64)(OffloadEngine *, uint64_t) = (uint32_t (*)(OffloadEngine *, uint64_t))(void *)kv_offload_restore_state;
        int32_t (*finish64)(OffloadEngine *, uint64_t) = (int32_t (*)(OffloadEngine *, uint64_t))(void *)kv_offload_restore_finish;
        void (*cancel64)(OffloadEngine *, uint64_t) = (void (*)(OffloadEngine *, uint64_t))(void *)kv_offload_restore_cancel;
        assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
        r.fq->allow = r.fq->executed;
        rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
        assert(rid >= 0);
        uint64_t junk = 0xDEADBEEF00000000ULL | (uint32_t)rid;
        assert(state64(&r.e, junk) == 1);
        assert(finish64(&r.e, junk) == -2);
        cancel64(&r.e, junk);
        assert(state64(&r.e, junk) == 3);
        r.fq->allow = UINT64_MAX;
        kv_offload_poll(&r.e);
        assert(state64(&r.e, junk) == 0);
        check_quiet(&r);
    }
    /* no HBM room: -1, and the plan's pins stay with the caller */
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    uint32_t hog[48], nh = 0;
    while (kv_pool_free_count(&r.full) > NP - 1) hog[nh++] = (uint32_t)kv_pool_alloc(&r.full);
    assert(kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap) == -1);
    assert(r.hf.lru_count == r.hf.entries - s.plan.host_pages);
    kv_offload_plan_release(&s.req, &s.plan);
    for (uint32_t i = 0; i < nh; i++) kv_pool_release(&r.full, hog[i]);
    check_quiet(&r);
    rig_free(&r);
    printf("  -> PASSED\n");
}

/* Multi-session soak: conversations grow turn by turn under HBM pressure. */
static uint64_t rng = 0x2545F4914F6CDD1DULL;
static uint32_t rnd(uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng % n); }

static void test4_soak(void) {
    printf("[TEST 4] multi-session soak with partial copy completion...\n");
    Rig r;
    rig_init(&r, 96, 1024, 512);
    enum { NS = 12, MAXP = 60 };
    static uint32_t toks[NS][MAXP * PAGE_TOKS + 16];
    uint32_t len[NS];                         /* committed pages per session */
    for (uint32_t s = 0; s < NS; s++) {
        /* sessions share a 6-page system prompt, and pairs share a branch */
        make_toks(toks[s], MAXP * PAGE_TOKS + 16, 1000 + s / 2);
        make_toks(toks[s], 6 * PAGE_TOKS, 77);
        for (uint32_t i = 20 * PAGE_TOKS; i < MAXP * PAGE_TOKS + 16; i++) toks[s][i] += s * 31u;
        len[s] = 0;
    }
    uint32_t restores = 0, host_loads = 0, exact_hits = 0, lost = 0, retries = 0;
    for (uint32_t it = 0; it < 3000; it++) {
        uint32_t s = rnd(NS);
        if (len[s] + 2 >= MAXP) len[s] = 0;   /* conversation restarts */
        uint32_t extra = 1 + rnd(PAGE_TOKS);
        uint32_t ntok = len[s] * PAGE_TOKS + extra;
        Restore st;
        uint32_t k = plan(&r, &st, toks[s], ntok);
        /* sessions only commit page-complete prefixes with a live window, so
         * the full committed prefix must be resumable exactly */
        uint32_t nfull = (ntok - 1) / PAGE_TOKS;
        assert(!st.plan.approx);
        if (k < (len[s] < nfull ? len[s] : nfull)) {
            /* only legal cause: the missing pages are still WRITING (D2H in flight) */
            uint64_t hh[256];
            page_hashes(toks[s], nfull, hh);
            assert(r.e.ops_count > 0);
            uint32_t q = k;                    /* first page past k that blocks */
            int writing = 0;
            for (; q < len[s] && q < nfull; q++) {
                int in_flight = 0;
                for (uint32_t i = 0; i < r.e.ops_count; i++) {
                    const OffloadOp *op = &r.e.ops[(r.e.ops_head + i) & (r.e.ops_cap - 1)];
                    HostTier *t = op->pool ? &r.hs : &r.hf;
                    if (op->kind == 1 && ((const uint64_t *)t->meta)[op->host * 4u] == hh[q]) in_flight = 1;
                }
                writing |= in_flight;
            }
            assert(writing);
            lost++;
        }
        int32_t rid = kv_offload_restore_begin(&r.e, &st.req, &st.plan, st.fullp, st.swap);
        if (rid < 0) {
            /* give the plan back, make room, plan again */
            kv_offload_plan_release(&st.req, &st.plan);
            kv_offload_demote(&r.e, 96, 96);
            r.fq->allow = UINT64_MAX;
            kv_offload_poll(&r.e);
            k = plan(&r, &st, toks[s], ntok);
            rid = kv_offload_restore_begin(&r.e, &st.req, &st.plan, st.fullp, st.swap);
            retries++;
        }
        assert(rid >= 0);
        restores++;
        host_loads += st.plan.host_pages;
        /* copies land in random steps; demote pressure in between */
        while (kv_offload_restore_state(&r.e, (uint32_t)rid) == 1) {
            r.fq->allow = r.fq->executed + rnd(4);
            kv_offload_poll(&r.e);
            if (rnd(3) == 0) kv_offload_demote(&r.e, 40 + rnd(40), rnd(40));
        }
        assert(kv_offload_restore_state(&r.e, (uint32_t)rid) == 2);
        kv_offload_restore_finish(&r.e, (uint32_t)rid);
        if (k) { check_hit(&r, toks[s], nfull, k); exact_hits++; }
        /* the turn appends 1..3 pages, committed with a fresh window */
        uint32_t np = (len[s] > k ? len[s] : k) + 1 + rnd(3);
        if (np > MAXP - 1) np = MAXP - 1;
        if (commit_pages(&r, toks[s], np)) len[s] = np;
        if (rnd(4) == 0) { r.fq->allow = r.fq->executed + rnd(8); kv_offload_poll(&r.e); }
    }
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    check_quiet(&r);
    kv_offload_demote(&r.e, 96, 96);
    kv_offload_poll(&r.e);
    assert(r.tree.live_nodes == 0 && kv_pool_free_count(&r.full) == 96 && kv_pool_free_count(&r.swa) == 96);
    assert(host_loads > 0 && exact_hits > 0);
    printf("  -> PASSED (%u restores, %u host pages loaded, %u exact hits checked byte for byte;"
           " %u resumed short of the committed prefix, %u begin retries; d2h %lu h2d %lu, drops %lu)\n",
           restores, host_loads, exact_hits, lost, retries,
           (unsigned long)r.fq->d2h, (unsigned long)r.fq->h2d, (unsigned long)r.e.stat_demote_drop);
    rig_free(&r);
}

/* during the copy another request extends the same path and
 * trims SWA on it (pinned nodes included). The plan's own SWA references
 * survive and the exact hit is whole after finish. */
static void test5_trim_during_restore(void) {
    printf("[TEST 5] radix_swa_trim on the restore's pinned path during the copy...\n");
    Rig r;
    rig_init(&r, 64, 64, 128);
    const uint32_t NP = 16, NX = 20;
    uint32_t toks[NX * PAGE_TOKS + 1];
    make_toks(toks, NX * PAGE_TOKS + 1, 33);
    assert(commit_pages(&r, toks, NP));                  /* SWA on pages 8..15 */
    kv_offload_demote(&r.e, kv_pool_free_count(&r.full) + 4, 0);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(r.tree.live_nodes == 12);
    Restore s;
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    assert(s.plan.walk_pages == 12 && s.plan.host_pages == 4 && s.plan.win_first == 8);
    for (uint32_t i = 0; i < 4; i++) assert(s.src[i] == -1 && s.hbm_ref[i] != RADIX_NULL);
    r.fq->allow = r.fq->executed;                        /* hold the copies */
    int32_t rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0);
    /* another request: 20 pages on the same path, then trim keep=8 */
    assert(commit_pages(&r, toks, NX));
    uint32_t last;
    assert(radix_match_prefix(&r.tree, toks, NX * PAGE_TOKS, NULL, NULL, &last) == NX);
    assert(radix_swa_trim(&r.tree, last, 8) > 0);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) >= 0);
    check_hit(&r, toks, NP, NP);
    kv_offload_demote(&r.e, 64, 64);
    kv_offload_poll(&r.e);
    check_quiet(&r);
    assert(r.tree.live_nodes == 0 && kv_pool_free_count(&r.full) == 64 && kv_pool_free_count(&r.swa) == 64);
    rig_free(&r);
    printf("  -> PASSED\n");
}

/* with a small record list a long branch must not lose its shallow pages */
static void test6_small_record_list(void) {
    printf("[TEST 6] demote with rec_cap < branch length keeps the whole branch...\n");
    Rig r;
    rig_init(&r, 64, 64, 128);
    r.e.rec_cap = 5;
    const uint32_t NP = 16;
    uint32_t toks[NP * PAGE_TOKS + 1];
    make_toks(toks, NP * PAGE_TOKS + 1, 55);
    assert(commit_pages(&r, toks, NP));
    kv_offload_demote(&r.e, 64, 64);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(r.tree.live_nodes == 0 && r.e.stat_demote_drop == 0);
    assert(r.hf.entries == NP && r.hs.entries == WIN_PAGES);
    Restore s;
    assert(plan(&r, &s, toks, NP * PAGE_TOKS + 1) == NP);
    int32_t rid = kv_offload_restore_begin(&r.e, &s.req, &s.plan, s.fullp, s.swap);
    assert(rid >= 0);
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)rid) >= 0);
    check_hit(&r, toks, NP, NP);
    kv_offload_demote(&r.e, 64, 64);
    kv_offload_poll(&r.e);
    check_quiet(&r);
    rig_free(&r);
    printf("  -> PASSED\n");
}

/* stale restore ids; demote twice before the copies land;
 * init geometry */
static void test7_ids_pending_init(void) {
    printf("[TEST 7] stale restore ids, outstanding demotes across calls, init geometry...\n");
    Rig r;
    rig_init(&r, 48, 64, 128);
    const uint32_t NP = 16;
    uint32_t toks[NP * PAGE_TOKS + 1];
    make_toks(toks, NP * PAGE_TOKS + 1, 61);
    assert(commit_pages(&r, toks, NP));
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    /* (1) cancel A, poll (A freed), begin B in the same slot: A's id is stale */
    Restore a, b;
    assert(plan(&r, &a, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->allow = r.fq->executed;
    int32_t ida = kv_offload_restore_begin(&r.e, &a.req, &a.plan, a.fullp, a.swap);
    assert(ida >= 0);
    kv_offload_restore_cancel(&r.e, (uint32_t)ida);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_state(&r.e, (uint32_t)ida) == 0);
    assert(plan(&r, &b, toks, NP * PAGE_TOKS + 1) == NP);
    r.fq->allow = r.fq->executed;
    int32_t idb = kv_offload_restore_begin(&r.e, &b.req, &b.plan, b.fullp, b.swap);
    assert(idb >= 0 && idb != ida && (idb & 0xFFFF) == (ida & 0xFFFF));   /* same slot, new id */
    assert(kv_offload_restore_state(&r.e, (uint32_t)ida) == 0);           /* not B's state */
    assert(kv_offload_restore_finish(&r.e, (uint32_t)ida) == -2);
    kv_offload_restore_cancel(&r.e, (uint32_t)ida);                       /* must not touch B */
    assert(kv_offload_restore_state(&r.e, (uint32_t)idb) == 1);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(kv_offload_restore_finish(&r.e, (uint32_t)idb) >= 0);
    check_hit(&r, toks, NP, NP);
    /* refused begins burn no generation: 40,000 refusals
     * on the slot, then one admission -> exactly one generation later */
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    {
        Restore c;
        assert(plan(&r, &c, toks, NP * PAGE_TOKS + 1) == NP);
        for (int i = 0; i < 40000; i++) {
            r.fq->refuse_after = r.fq->submitted;
            assert(kv_offload_restore_begin(&r.e, &c.req, &c.plan, c.fullp, c.swap) == -1);
        }
        r.fq->refuse_after = UINT64_MAX;
        int32_t idc = kv_offload_restore_begin(&r.e, &c.req, &c.plan, c.fullp, c.swap);
        assert(idc >= 0 && (idc & 0xFFFF) == (idb & 0xFFFF) && (idc >> 16) == (idb >> 16) + 1);
        assert(kv_offload_restore_state(&r.e, (uint32_t)ida) == 0);
        assert(kv_offload_restore_state(&r.e, (uint32_t)idb) == 0);
        kv_offload_poll(&r.e);
        assert(kv_offload_restore_finish(&r.e, (uint32_t)idc) >= 0);
        check_hit(&r, toks, NP, NP);
    }
    /* (2) demote(goal) twice before the copies land evicts no extra page.
     * Fresh pages (not on host yet), so every eviction queues a D2H copy. */
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    uint32_t toks2[NP * PAGE_TOKS + 1];
    make_toks(toks2, NP * PAGE_TOKS + 1, 62);
    assert(commit_pages(&r, toks2, NP));
    r.fq->allow = r.fq->executed;
    uint32_t free0 = kv_pool_free_count(&r.full);
    uint32_t goal = free0 + 4;
    kv_offload_demote(&r.e, goal, 0);
    uint32_t live1 = r.tree.live_nodes;
    assert(r.e.pend_full == 4 && kv_pool_free_count(&r.full) == free0);
    kv_offload_demote(&r.e, goal, 0);
    assert(r.tree.live_nodes == live1 && r.e.pend_full == 4);
    r.fq->allow = UINT64_MAX;
    kv_offload_poll(&r.e);
    assert(r.e.pend_full == 0 && r.e.pend_swa == 0 && kv_pool_free_count(&r.full) == goal);
    kv_offload_demote(&r.e, 48, 48);
    kv_offload_poll(&r.e);
    check_quiet(&r);
    /* (3) init rejects bad geometry */
    OffloadEngine e = r.e;
    e.full_page_bytes = 0;                  assert(kv_offload_init(&e) == -1);
    e = r.e; e.full_page_bytes = FULL_B * 2; assert(kv_offload_init(&e) == -1);   /* host stride differs */
    e = r.e; e.swa_page_bytes = SWA_B + 8;   assert(kv_offload_init(&e) == -1);
    e = r.e; e.swa_pool = NULL;              assert(kv_offload_init(&e) == -1);   /* not the tree's pool */
    e = r.e; e.full_pool = &r.swa;           assert(kv_offload_init(&e) == -1);
    e = r.e; e.ops_cap = 1;                  assert(kv_offload_init(&e) == -1);   /* 2 copies per record */
    e = r.e; e.max_inflight = FULL_B + SWA_B - 1; assert(kv_offload_init(&e) == -1);
    e = r.e; e.max_inflight = FULL_B + SWA_B;     assert(kv_offload_init(&e) == 0);
    e = r.e;                                 assert(kv_offload_init(&e) == 0);
    rig_free(&r);
    printf("  -> PASSED\n");
}

int main(void) {
    test1_demote();
    test2_restore_roundtrip();
    test3_cancel_and_refuse();
    test5_trim_during_restore();
    test6_small_record_list();
    test7_ids_pending_init();
    test4_soak();
    printf("ALL KV OFFLOAD TESTS PASSED\n");
    return 0;
}
