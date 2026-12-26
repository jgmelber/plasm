/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 serving core <-> plasm KV offload. See dsv41_offload.h.
 */
#define _POSIX_C_SOURCE 200809L   /* clock_gettime */
#include "dsv41_offload.h"
#include "dsv41_serve.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef char ofl_pool_size[sizeof(OflKvPool) == 32 ? 1 : -1];
typedef char ofl_tier_size[sizeof(OflHostTier) == 128 ? 1 : -1];
typedef char ofl_preq_size[sizeof(OflPlanReq) == 88 ? 1 : -1];
typedef char ofl_plan_size[sizeof(OflPlan) == 40 ? 1 : -1];
typedef char ofl_rs_size[sizeof(OflRestore) == 80 ? 1 : -1];
typedef char ofl_op_size[sizeof(OflOp) == 32 ? 1 : -1];
typedef char ofl_rec_size[sizeof(OflDemoteRec) == 80 ? 1 : -1];
typedef char ofl_eng_size[sizeof(OflEngine) == 192 ? 1 : -1];

extern void     kv_pool_init(void *pool, uint32_t n, void *mem);
extern uint32_t kv_pool_free_count(void *pool);
extern int32_t  host_tier_init(OflHostTier *ht, void *mem, uint32_t cap, OflKvPool *pool, void *arena, uint64_t page_bytes);
extern uint32_t kv_offload_plan_restore(const OflPlanReq *req, OflPlan *plan);
extern void     kv_offload_plan_release(const OflPlanReq *req, const OflPlan *plan);
extern int32_t  kv_offload_init(OflEngine *e);
extern uint32_t kv_offload_demote(OflEngine *e, uint32_t need_full, uint32_t need_swa);
extern uint32_t kv_offload_poll(OflEngine *e);
extern int32_t  kv_offload_restore_begin(OflEngine *e, const OflPlanReq *req, const OflPlan *plan, uint32_t *full,
                                         uint32_t *swa);
extern uint32_t kv_offload_restore_state(OflEngine *e, uint32_t rid);
extern int32_t  kv_offload_restore_finish(OflEngine *e, uint32_t rid);
extern void     kv_offload_restore_cancel(OflEngine *e, uint32_t rid);

static uint32_t pow2_above(uint32_t n) { uint32_t c = 1; while (c <= n) c <<= 1; return c; }

int dsv41_serve_offload_init(Dsv41Serve *s, Dsv41ServeOffload *o, uint32_t host_full_pages, uint32_t host_swa_pages,
                             void *arena_full, void *arena_swa, uint64_t full_page_bytes, uint64_t swa_page_bytes,
                             void *copy_ctx, OflCopySubmit submit, OflCopyDone done, uint32_t (*kick)(void *),
                             void *kick_ctx, uint64_t max_inflight, const char **why) {
    memset(o, 0, sizeof *o);
    if (!s || !host_full_pages || !host_swa_pages || !arena_full || !arena_swa || !full_page_bytes || !swa_page_bytes ||
        !submit || !done || !kick || host_full_pages > (1u << 26) || host_swa_pages > (1u << 26)) {
        *why = "offload config"; return -1;
    }
    const uint32_t cf = pow2_above(2 * host_full_pages), cs = pow2_above(2 * host_swa_pages);
    o->mem[0] = calloc(1, (size_t)cf * 16 + (size_t)host_full_pages * 96);
    o->mem[1] = calloc(1, (size_t)cs * 16 + (size_t)host_swa_pages * 96);
    o->mem[2] = calloc(1, (size_t)host_full_pages * 6);
    o->mem[3] = calloc(1, (size_t)host_swa_pages * 6);
    OflEngine *e = &o->eng;
    e->ops_cap = 32768; e->rec_cap = 1024;   /* ops: one per page copy, a 128K-token restore is 8K + 8 */ e->rs_cap = OFL_MAX_DEFER;
    e->ops = calloc(e->ops_cap, sizeof(OflOp));
    e->recs = calloc(e->rec_cap, sizeof(OflDemoteRec));
    e->restores = calloc(e->rs_cap, sizeof(OflRestore));
    if (!o->mem[0] || !o->mem[1] || !o->mem[2] || !o->mem[3] || !e->ops || !e->recs || !e->restores) {
        dsv41_serve_offload_fini(o); *why = "offload alloc"; return -2;
    }
    kv_pool_init(&o->hf_pool, host_full_pages, o->mem[2]);
    kv_pool_init(&o->hs_pool, host_swa_pages, o->mem[3]);
    if (host_tier_init(&o->hf, o->mem[0], cf, &o->hf_pool, arena_full, full_page_bytes) ||
        host_tier_init(&o->hs, o->mem[1], cs, &o->hs_pool, arena_swa, swa_page_bytes)) {
        dsv41_serve_offload_fini(o); *why = "host tier init"; return -3;
    }
    e->tree = s->tree; e->host_full = &o->hf; e->host_swa = &o->hs;
    e->full_pool = s->full_pool; e->swa_pool = s->swa_pool;
    e->full_page_bytes = full_page_bytes; e->swa_page_bytes = swa_page_bytes;
    e->copy_ctx = copy_ctx; e->copy_submit = submit; e->copy_done = done;
    e->max_inflight = max_inflight;
    if (kv_offload_init(e)) { dsv41_serve_offload_fini(o); *why = "kv_offload_init"; return -4; }
    o->kick = kick; o->kick_ctx = kick_ctx;
    /* free-page low marks: one prefill chunk + one verify of every request, and the SWA window each */
    const uint32_t lf = 8 * s->max_reqs + 16, ls = 10 * s->max_reqs + 16;
    o->low_full = lf < s->pool_pages / 4 ? lf : s->pool_pages / 4;
    o->low_swa = ls < s->swa_pages / 4 ? ls : s->swa_pages / 4;
    s->ofl = o;
    return 0;
}

static void def_free(OflDeferred *d) {
    free(d->tok); free(d->nodes); free(d->pids); free(d->fullp); free(d->swap); free(d->hashes);
    memset(d, 0, sizeof *d);
}

void dsv41_serve_offload_fini(Dsv41ServeOffload *o) {
    for (uint32_t i = 0; i < OFL_MAX_DEFER; ++i)
        if (o->def[i].used) {
            if (o->def[i].rid == OFL_RID_WAIT) kv_offload_plan_release(&o->def[i].req, &o->def[i].plan);   /* pins held */
            def_free(&o->def[i]);
        }
    for (int i = 0; i < 4; ++i) free(o->mem[i]);
    free(o->eng.ops); free(o->eng.recs); free(o->eng.restores);
    memset(o, 0, sizeof *o);
}

/* start the planned restore of d: 1 begun (rid >= 0), 0 wait for ring room (pins kept), -1 abandoned
 * (plan released, counted as a fallback) */
static int def_begin(Dsv41ServeOffload *o, OflDeferred *d) {
    if (o->fit) {
        uint32_t swa = 0;
        for (uint32_t i = 0; i < d->plan.swa_n && i < OFL_WIN_SLOTS; ++i) swa += d->src[i] >= 0;
        const int f = o->fit(o->fit_ctx, d->plan.host_pages, swa);
        if (f == 0) {
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
            const uint64_t now = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
            if (!d->wait_since) d->wait_since = now;
            if (now - d->wait_since < OFL_FIT_WAIT_NS) { o->fit_waits++; return 0; }
        }
        if (f <= 0) { kv_offload_plan_release(&d->req, &d->plan); d->rid = -1; o->restore_fallbacks++; return -1; }
    }
    const int32_t rid = kv_offload_restore_begin(&o->eng, &d->req, &d->plan, d->fullp, d->swap);
    if (rid < 0) {                                        /* no HBM pages or ring room: recompute instead */
        kv_offload_plan_release(&d->req, &d->plan);
        d->rid = -1; o->restore_fallbacks++;
        return -1;
    }
    d->rid = rid;
    o->restores_begun++; o->restore_pages += d->plan.host_pages;
    return 1;
}

/* called by dsv41_serve_submit_ex with the owned prompt copy: 1 = deferred for a host restore (the
 * offload now owns tok), 0 = submit now (nothing to restore, or no room to wait), < 0 = error */
int dsv41_offload_defer(Dsv41Serve *s, uint64_t req_id, uint32_t *tok, uint32_t len, uint32_t max_new,
                        uint32_t ignore_eos) {
    Dsv41ServeOffload *o = s->ofl;
    if (o->n_def >= OFL_MAX_DEFER) return 0;
    const uint32_t np = len / SV_PAGE;
    if (np < 2) return 0;
    OflDeferred *d = NULL;
    for (uint32_t i = 0; i < OFL_MAX_DEFER && !d; ++i) if (!o->def[i].used) d = &o->def[i];
    if (!d) return 0;
    memset(d, 0, sizeof *d);
    d->nodes = calloc(np, 4); d->pids = calloc(np, 4); d->fullp = calloc(np, 4); d->swap = calloc(np, 4);
    d->hashes = calloc(np, 8);
    if (!d->nodes || !d->pids || !d->fullp || !d->swap || !d->hashes) {
        free(d->nodes); free(d->pids); free(d->fullp); free(d->swap); free(d->hashes);
        memset(d, 0, sizeof *d); return -1;
    }
    d->req = (OflPlanReq){s->tree, &o->hf, &o->hs, tok, d->nodes, d->pids, d->hashes, len, 0, 0, 0, d->src, d->hbm_ref};
    kv_offload_plan_restore(&d->req, &d->plan);
    if (!d->plan.host_pages || d->plan.approx) {          /* the HBM radix hit is as good: no wait */
        kv_offload_plan_release(&d->req, &d->plan);
        free(d->nodes); free(d->pids); free(d->fullp); free(d->swap); free(d->hashes);
        memset(d, 0, sizeof *d); return 0;
    }
    d->used = 1; d->req_id = req_id; d->tok = tok; d->len = len; d->max_new = max_new; d->ignore_eos = ignore_eos;
    d->rid = OFL_RID_WAIT;
    if (def_begin(o, d) < 0) {                            /* never fits / no HBM pages: recompute now */
        d->tok = NULL;                                    /* still the caller's */
        def_free(d);
        return 0;
    }
    o->n_def++;
    return 1;
}

/* before each scheduler batch: retire copies, submit requests whose restore landed, demote under
 * pressure; returns 1 while copies or deferred requests remain */
int dsv41_offload_tick(Dsv41Serve *s) {
    Dsv41ServeOffload *o = s->ofl;
    kv_offload_poll(&o->eng);
    for (uint32_t i = 0; i < OFL_MAX_DEFER; ++i) {
        OflDeferred *d = &o->def[i];
        if (!d->used) continue;
        if (d->rid == OFL_RID_WAIT && def_begin(o, d) == 0) continue;   /* still no ring room */
        if (d->rid >= 0) {
            /* plasm contract: the record reads tokens, host_pids, swa_src, full_pages and swa_pages until
             * restore_state returns 0, also after a cancel (queued copies still land) */
            uint32_t st = kv_offload_restore_state(&o->eng, (uint32_t)d->rid);
            if (st == 1) continue;                        /* copies in flight */
            if (st == 2) {
                if (kv_offload_restore_finish(&o->eng, (uint32_t)d->rid) >= 0) { o->restores_done++; st = 0; }
                else { kv_offload_restore_cancel(&o->eng, (uint32_t)d->rid); st = kv_offload_restore_state(&o->eng, (uint32_t)d->rid); d->cancelled = 1; o->restore_fallbacks++; }
            } else if (st == 3 && !d->cancelled) { d->cancelled = 1; o->restore_fallbacks++; }   /* backend refused a copy */
            if (st != 0) { o->cancel_waits++; continue; }  /* wait for the queued copies: keep the arrays */
            d->rid = -1;                                  /* the restore holds nothing any more */
        }
        const int slot = dsv41_serve_submit_owned(s, d->req_id, d->tok, d->len, d->max_new, d->ignore_eos);
        if (slot < 0) continue;                           /* no request slot yet: retry next tick */
        d->tok = NULL;                                    /* owned by the request now */
        def_free(d);
        o->n_def--;
    }
    return o->n_def || o->eng.ops_count;
}

/* after sched_build_batch: the batch (and a prefix restore_finish just inserted) holds its pages, so
 * the low-mark demote takes only cold radix pages */
void dsv41_offload_pressure(Dsv41Serve *s) {
    Dsv41ServeOffload *o = s->ofl;
    const uint32_t ff = kv_pool_free_count(s->full_pool), fs = kv_pool_free_count(s->swa_pool);
    if (ff < o->low_full || fs < o->low_swa) {
        /* need = the free-page count to reach (plasm kv_offload_demote), not a page count to evict */
        kv_offload_demote(&o->eng, o->low_full, o->low_swa);
        o->demote_calls++;
    }
}

/* no step will run: push the queued copies to the device so they can land */
void dsv41_offload_idle(Dsv41Serve *s) {
    Dsv41ServeOffload *o = s->ofl;
    if (o->eng.ops_count && o->kick(o->kick_ctx)) o->kicks++;   /* count kicks that queued copies */
}
