/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 serving core <-> plasm KV offload (serving/kv_offload.asm + kv_host_tier.asm).
 *
 * Demote: before each scheduler batch, when a pool's free pages drop below its low mark, radix LRU pages
 * (cached, unreferenced) go to the host tiers by D2H copies instead of being discarded; the HBM page is
 * released when its copy lands.
 * Restore on submit: kv_offload_plan_restore compares the request's prompt with the HBM radix tree and
 * the host tiers. If the host holds pages past the HBM hit, the request waits (deferred) while the
 * engine copies them back (H2D on every rank); restore_finish inserts them into the radix tree and the
 * request is then submitted, so the scheduler's radix match resumes after the restored prefix.
 * The copy backend (dsv41_kv_xfer in production) enqueues its copies at the next step (engine pre_step)
 * or, when no step runs, through kick (flush + doorbells), so copies never wait on a step that waits on
 * them.
 * Not yet: restore for requests the scheduler preempted (they re-enter through the scheduler's own
 * queue and recompute from the HBM radix hit).
 */
#ifndef DSV41_OFFLOAD_H
#define DSV41_OFFLOAD_H
#include <stdint.h>

/* plasm serving struct mirrors (sizes asserted in dsv41_offload.c) */
typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages, free_top, alloc_count, _pad;
} OflKvPool;
typedef struct {
    void     *tbl, *meta;
    uint32_t *toks;
    OflKvPool *pool;
    uint8_t  *arena;
    uint64_t  page_bytes;
    uint32_t  cap, mask, entries, num_pages;
    uint32_t  lru_head, lru_tail, lru_count, _pad;
    uint64_t  stat_puts, stat_lookups, stat_hits, stat_evictions, stat_dups, stat_put_fail;
} OflHostTier;
typedef struct {
    void *tree, *host_full, *host_swa;
    const uint32_t *tokens;
    uint32_t *nodes, *host_pids;
    uint64_t *hashes;
    uint32_t n_tokens, min_load_tokens, approx_rewind, _pad0;
    int32_t  *swa_src;
    uint32_t *swa_hbm;
} OflPlanReq;
typedef struct {
    uint32_t walk_pages, reuse_hbm_pages, host_pages, resume_pages, approx;
    uint32_t last_node, replay_from_tok, n_tokens, win_first, swa_n;
} OflPlan;
typedef struct {
    uint32_t state, pending, k, host_pages;
    const uint32_t *tokens;
    uint32_t *full_pages, *swa_pages, *host_pids;
    int32_t  *swa_src;
    uint32_t  swa_n, win_first, last_node, walk;
    uint32_t  gen, _pad;
} OflRestore;
typedef struct { uint64_t ticket; uint32_t kind, pool, hbm, host, rid, bytes; } OflOp;
typedef struct { uint64_t block_hash; uint32_t pid_full, pid_swa; uint32_t tok[16]; } OflDemoteRec;
typedef uint64_t (*OflCopySubmit)(void *ctx, uint32_t dir, uint32_t pool, uint32_t hbm_pid, uint64_t host_addr);
typedef uint64_t (*OflCopyDone)(void *ctx);
typedef struct {
    void      *tree;
    OflHostTier *host_full, *host_swa;
    void      *full_pool, *swa_pool;
    uint32_t   pend_full, pend_swa;
    uint64_t   _rsv1, full_page_bytes, swa_page_bytes;
    void      *copy_ctx;
    OflCopySubmit copy_submit;
    OflCopyDone   copy_done;
    OflOp     *ops;
    OflDemoteRec *recs;
    OflRestore *restores;
    uint32_t   ops_cap, rec_cap, rs_cap, ops_head, ops_count, _pad;
    uint64_t   inflight_bytes, max_inflight;
    uint64_t   stat_demoted, stat_demote_drop, stat_restored, stat_restores;
} OflEngine;

#define OFL_MAX_DEFER   64      /* requests waiting for their restore */
#define OFL_RID_WAIT    (-2)    /* planned (pins held), restore_begin not yet called: no ring room */
#define OFL_FIT_WAIT_NS 20000000ull   /* wait up to 20 ms for copy ring room, then recompute (time: idle ticks spin) */
#define OFL_WIN_SLOTS   16      /* >= KV_SWA_WINDOW_PAGES (8 at W128) */

typedef struct {
    uint64_t  req_id;
    uint32_t *tok;              /* prompt (owned; handed to the request at submit) */
    uint32_t  len, max_new, ignore_eos, used;
    int32_t   rid;              /* restore id, -1 = none (submit as soon as a slot is free) */
    OflPlanReq req;
    OflPlan    plan;
    uint32_t  *nodes, *pids, *fullp, *swap;
    uint64_t  *hashes;
    uint32_t   cancelled;          /* the restore was cancelled: recompute once its copies landed */
    uint64_t   wait_since;         /* CLOCK_MONOTONIC ns of the first "no room" (rid OFL_RID_WAIT), 0 = none */
    int32_t    src[OFL_WIN_SLOTS];
    uint32_t   hbm_ref[OFL_WIN_SLOTS];
} OflDeferred;

typedef struct Dsv41ServeOffload {
    OflEngine   eng;
    OflHostTier hf, hs;
    OflKvPool   hf_pool, hs_pool;
    void       *mem[4];                         /* host tier maps and pools (CPU only) */
    uint32_t    low_full, low_swa;              /* demote when free pages drop below these */
    uint32_t  (*kick)(void *ctx);               /* flush pending copies and ring the doorbells */
    void       *kick_ctx;
    /* optional admission check before restore_begin (dsv41_restore_fit): 1 room now, 0 retry after
     * prior copies drain, -1 never fits (recompute) */
    int       (*fit)(void *ctx, uint32_t full_pages, uint32_t swa_pages);
    void       *fit_ctx;
    OflDeferred def[OFL_MAX_DEFER];
    uint32_t    n_def;
    /* stats */
    uint64_t    restores_begun, restores_done, restore_pages, restore_fallbacks, demote_calls, kicks, cancel_waits, fit_waits;
} Dsv41ServeOffload;

struct Dsv41Serve;
/* host_full_pages / host_swa_pages: host tier capacities; arena_full / arena_swa: caller memory of
 * pages x page bytes each (GPU-visible host memory in production); page bytes = the backend's packed
 * page (all planes): 23,840 / 363,264 for DSv4.1. max_inflight: demote byte budget (0 = none). */
int dsv41_serve_offload_init(struct Dsv41Serve *s, Dsv41ServeOffload *o, uint32_t host_full_pages,
                             uint32_t host_swa_pages, void *arena_full, void *arena_swa, uint64_t full_page_bytes,
                             uint64_t swa_page_bytes, void *copy_ctx, OflCopySubmit submit, OflCopyDone done,
                             uint32_t (*kick)(void *), void *kick_ctx, uint64_t max_inflight, const char **why);
void dsv41_serve_offload_fini(Dsv41ServeOffload *o);
#endif
