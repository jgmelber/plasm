/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU test of KV offload in the DSv4.1 serving core (plasm kv_offload + kv_host_tier, fake copy queue):
 *  A. requests 0..6 run to completion on a small HBM pool (the low marks demote radix pages to the host
 *     while they run); then every cached page goes to the host. Request 7 shares request 2's first 160
 *     tokens: its submit is deferred, the 10 host pages come back (H2D), and the scheduler resumes after
 *     them (radix hit 160). No model step runs during that restore: only the idle kick moves the copies.
 *  B. all tokens exact (simulated model of test_serve.c); at the end nothing is pinned or in flight and
 *     every HBM page drains back to the pools.
 * The fake copy queue completes copies only when the engine flushes them (pre_step) or the core kicks
 * them (idle), like dsv41_kv_xfer.
 *   test_offload ENGRAM_LUT BLOB_DIR...   (OFFLOAD_MUTATE=1: no idle kick, the test must fail)
 */
#define main serve_main
#include "test_serve.c"
#undef main
#include "dsv41_offload.h"

extern uint32_t kv_pool_free_count(void *pool);
extern uint32_t kv_offload_demote(OflEngine *e, uint32_t need_full, uint32_t need_swa);
extern uint32_t kv_offload_poll(OflEngine *e);
extern uint32_t kv_offload_restore_state(OflEngine *e, uint32_t id);
extern int32_t kv_pool_alloc(void *pool);
extern int32_t kv_pool_release(void *pool, uint32_t pid);

typedef struct { uint64_t submitted, released, d2h, h2d, refused; } FakeQ;
static FakeQ fq;
static int no_kick;
static uint64_t refuse_at;   /* refuse the copy that would get this ticket (a full backend) */
static uint64_t fq_submit(void *ctx, uint32_t dir, uint32_t pool, uint32_t pid, uint64_t host) {
    (void)ctx; (void)pool; (void)pid;
    if (!host || (refuse_at && fq.submitted + 1 == refuse_at)) { fq.refused++; refuse_at = 0; return 0; }
    if (dir) fq.h2d++; else fq.d2h++;
    return ++fq.submitted;
}
static uint64_t fq_done(void *ctx) { (void)ctx; return fq.released; }
static uint32_t fq_flush(void *ctx) { (void)ctx; const uint32_t n = (uint32_t)(fq.submitted - fq.released); fq.released = fq.submitted; return n; }
static int fit_busy;          /* fake dsv41_restore_fit: "retry later" this many times, then room */
static int fake_fit(void *ctx, uint32_t full, uint32_t swa) { (void)ctx; (void)full; (void)swa; return fit_busy-- > 0 ? 0 : 1; }
static uint32_t fq_kick(void *ctx) { return no_kick ? 0 : fq_flush(ctx); }

enum { POOLA = 80, HOSTF = 512, HOSTS = 256, FULL_B = 64, SWA_B = 128 };
static Dsv41ServeOffload ofl;

static uint32_t live_nodes(void) { return ((const uint32_t *)sv.tree)[16]; }   /* RadixTree.live_nodes */

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ENGRAM_LUT BLOB_DIR...\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(lut, sizeof lut, 1, f) != 1) { printf("no LUT\nOFFLOAD_FAIL\n"); return 1; }
    fclose(f);
    no_kick = getenv("OFFLOAD_MUTATE") != NULL;
    const char *why = "";
    if (dsv41_engine_init(&e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD, 4096, (const char *const *)argv + 2, 1, &why)) {
        printf("engine init: %s\nOFFLOAD_FAIL\n", why); return 1;
    }
    e.pre_step = fq_flush; e.pre_step_ctx = &fq;
    rot = malloc(4096ull * 64 * sizeof(float)); rot_yarn = malloc(4096ull * 64 * sizeof(float));
    dsv41_rope_table(rot, 4096, 0); dsv41_rope_table(rot_yarn, 4096, 1);
    uint8_t *dummy = aligned_alloc(4096, 1 << 20);
    memset(dummy, 0, 1 << 20);
    fill(dummy);
    if (dsv41_engram_init_spec(1, 2, spec) || dsv41_engram_init_spec(14, 2, spec + 1)) { printf("engram spec\n"); return 1; }
    const Dsv41TextConfig cfg = {lut, spec, rot, 4096, 0, 0};
    if (dsv41_serve_init(&sv, &e, &x, &cfg, NREQ * 2, MPR, POOLA, &bt_full[0][0], &bt_swa[0][0], 129200, &why)) {
        printf("serve init: %s\nOFFLOAD_FAIL\n", why); return 1;
    }
    void *af = calloc(HOSTF, FULL_B), *as = calloc(HOSTS, SWA_B);
    if (dsv41_serve_offload_init(&sv, &ofl, HOSTF, HOSTS, af, as, FULL_B, SWA_B, &fq, fq_submit, fq_done, fq_kick, &fq, 0, &why)) {
        printf("offload init: %s\nOFFLOAD_FAIL\n", why); return 1;
    }
    sv.wait = device; sv.emit = emit;
    static U prompt[NREQ][512];
    for (U q = 0; q < NREQ; ++q) for (U p = 0; p < plen[q]; ++p) prompt[q][p] = truth(q, p);

    /* A: requests 0..3 run and stay cached in the radix tree; then 4..6 need room: the low marks push
     * the cached pages to the host */
    int it = 0;
    U min_ff = ~0u, min_fs = ~0u;
    for (U q = 0; q < 4; ++q) {
        const int rc = dsv41_serve_submit(&sv, 1000 + q, prompt[q], plen[q], gen[q]);
        CHECK(rc >= 0 && rc != SV_DEFERRED, "submit %u: %d (nothing on the host yet)", q, rc);
    }
    for (; it < 3000; ++it) {
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        if (done[0] && done[1] && done[2] && done[3]) break;
    }
    const uint32_t cached = live_nodes();
    for (U q = 4; q < 7; ++q) {
        const int rc = dsv41_serve_submit(&sv, 1000 + q, prompt[q], plen[q], gen[q]);
        CHECK(rc >= 0 && rc != SV_DEFERRED, "submit %u: %d (no host prefix)", q, rc);
    }
    for (; it < 3000; ++it) {
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        const U ff = kv_pool_free_count(sv.full_pool), fs = kv_pool_free_count(sv.swa_pool);
        if (ff < min_ff) min_ff = ff;
        if (fs < min_fs) min_fs = fs;
        U all = 1;
        for (U q = 0; q < 7; ++q) all &= done[q] == 1;
        if (all && !ofl.eng.ops_count) break;
    }
    printf("phase A: %u radix nodes cached after 0..3; min free %u full / %u SWA (low marks %u / %u)\n", cached, min_ff, min_fs,
           ofl.low_full, ofl.low_swa);
    printf("phase A: %d iterations, %llu demote calls, %llu pages to host, %llu dropped, d2h %llu\n", it,
           (unsigned long long)ofl.demote_calls, (unsigned long long)ofl.eng.stat_demoted,
           (unsigned long long)ofl.eng.stat_demote_drop, (unsigned long long)fq.d2h);
    CHECK(ofl.demote_calls > 0 && ofl.eng.stat_demoted > 0, "the low marks never demoted (pool %u)", POOLA);
    /* everything still cached in HBM goes to the host */
    for (int k = 0; k < 8 && live_nodes(); ++k) { kv_offload_demote(&ofl.eng, POOLA, POOLA); fq_flush(&fq); kv_offload_poll(&ofl.eng); }
    CHECK(!live_nodes() && kv_pool_free_count(sv.full_pool) == POOLA && kv_pool_free_count(sv.swa_pool) == POOLA,
          "HBM not empty after demote all: %u nodes, %u / %u free", live_nodes(), kv_pool_free_count(sv.full_pool),
          kv_pool_free_count(sv.swa_pool));

    /* request 7: request 2's first 160 tokens come back from the host */
    const uint64_t resumes0 = sv.radix_resumes, h2d0 = fq.h2d;
    const int r7 = dsv41_serve_submit(&sv, 1007, prompt[7], plen[7], gen[7]);
    CHECK(r7 == SV_DEFERRED, "request 7 not deferred for a restore (%d)", r7);
    uint32_t hit7 = 0;
    for (; it < 6000; ++it) {
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        for (U sl = 0; sl < sv.max_reqs; ++sl)
            if (sv.tok[sl] && sv.reqs[sl].req_id == 1007 && sv.reqs[sl].radix_hit_pages > hit7) hit7 = sv.reqs[sl].radix_hit_pages;
        if (done[7] == 1 && !ofl.eng.ops_count && !ofl.n_def) break;
    }
    printf("request 7: restored %llu pages (h2d %llu), radix hit %u pages, resumes +%llu, %llu kicks\n",
           (unsigned long long)ofl.restore_pages, (unsigned long long)(fq.h2d - h2d0), hit7,
           (unsigned long long)(sv.radix_resumes - resumes0), (unsigned long long)ofl.kicks);
    CHECK(ofl.restores_done == 1 && ofl.restore_pages >= 9, "restore: %llu done, %llu pages", (unsigned long long)ofl.restores_done,
          (unsigned long long)ofl.restore_pages);
    CHECK(hit7 == 10 && sv.radix_resumes > resumes0, "request 7 did not resume after the restored prefix (hit %u)", hit7);

    /* C: request 7 again, and the backend refuses its 3rd restore copy: the restore is CANCELLED with
     * 2 copies queued. Its arrays must outlive those copies (kv_offload_poll reads them when they land),
     * so the request waits until restore_state is 0 and only then recomputes. */
    for (int k = 0; k < 8 && live_nodes(); ++k) { kv_offload_demote(&ofl.eng, POOLA, POOLA); fq_flush(&fq); kv_offload_poll(&ofl.eng); }
    done[7] = nout[7] = 0;
    const uint64_t fb0 = ofl.restore_fallbacks, done0 = ofl.restores_done;
    refuse_at = fq.submitted + 3;
    const int r7b = dsv41_serve_submit(&sv, 1007, prompt[7], plen[7], gen[7]);
    CHECK(r7b == SV_DEFERRED, "request 7 (2nd) not deferred (%d)", r7b);
    int rid = -1;
    for (U i = 0; i < OFL_MAX_DEFER; ++i) if (ofl.def[i].used) rid = ofl.def[i].rid;
    const uint32_t st7 = rid >= 0 ? kv_offload_restore_state(&ofl.eng, (uint32_t)rid) : 9;
    dsv41_offload_tick(&sv);
    CHECK(st7 == 3 && ofl.n_def == 1, "cancelled restore: state %u, %u deferred (the request must wait for the queued copies)", st7, ofl.n_def);
    fq_flush(&fq);
    dsv41_offload_tick(&sv);
    int in7 = 0;
    for (U sl = 0; sl < sv.max_reqs; ++sl) in7 |= sv.tok[sl] && sv.reqs[sl].req_id == 1007;
    CHECK(!ofl.n_def && in7 && ofl.restore_fallbacks == fb0 + 1 && ofl.restores_done == done0,
          "after the copies landed: %u deferred, in scheduler %d, fallbacks +%llu", ofl.n_def, in7,
          (unsigned long long)(ofl.restore_fallbacks - fb0));
    for (; it < 9000; ++it) {
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        if (done[7] == 1 && !ofl.eng.ops_count && !ofl.n_def) break;
    }
    printf("request 7 again: restore cancelled by a refused copy (state %u), %llu waits, recomputed\n", st7,
           (unsigned long long)ofl.cancel_waits);

    /* D: other work holds most of the pool, so free pages sit just under the low mark when the
     * restore lands. The demote must run after the batch took its references, or it pushes the just-
     * restored prefix straight back to the host and request 7 recomputes. */
    for (int k = 0; k < 8 && live_nodes(); ++k) { kv_offload_demote(&ofl.eng, POOLA, POOLA); fq_flush(&fq); kv_offload_poll(&ofl.eng); }
    enum { HOLD = 55 };
    int held[2][HOLD];
    for (U i = 0; i < HOLD; ++i) { held[0][i] = kv_pool_alloc(sv.full_pool); held[1][i] = kv_pool_alloc(sv.swa_pool); }
    done[7] = nout[7] = 0;
    const uint64_t rd0 = ofl.restores_done, rp0 = ofl.restore_pages, fw0 = ofl.fit_waits;
    ofl.fit = fake_fit; fit_busy = 3;   /* and the copy ring is busy for 3 ticks: the plan waits, pins kept */
    const int r7c = dsv41_serve_submit(&sv, 1007, prompt[7], plen[7], gen[7]);
    CHECK(r7c == SV_DEFERRED, "request 7 (3rd) not deferred (%d)", r7c);
    uint32_t hit7c = 0;
    for (; it < 12000; ++it) {
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        for (U sl = 0; sl < sv.max_reqs; ++sl)
            if (sv.tok[sl] && sv.reqs[sl].req_id == 1007 && sv.reqs[sl].radix_hit_pages > hit7c) hit7c = sv.reqs[sl].radix_hit_pages;
        if (done[7] == 1 && !ofl.eng.ops_count && !ofl.n_def) break;
    }
    for (U i = 0; i < HOLD; ++i) { if (held[0][i] >= 0) kv_pool_release(sv.full_pool, (U)held[0][i]); if (held[1][i] >= 0) kv_pool_release(sv.swa_pool, (U)held[1][i]); }
    const U rp = (U)(ofl.restore_pages - rp0);   /* phase C recomputed all 14 pages of request 7: they are on the host */
    printf("request 7 with %u of %u pages held elsewhere: restore %llu (%u pages), radix hit %u pages\n", HOLD, POOLA,
           (unsigned long long)(ofl.restores_done - rd0), rp, hit7c);
    CHECK(ofl.restores_done == rd0 + 1 && rp >= 10 && hit7c == rp, "pressure demote took the restored prefix (hit %u of %u)", hit7c, rp);
    CHECK(ofl.fit_waits == fw0 + 3, "fit waits %llu (want 3)", (unsigned long long)(ofl.fit_waits - fw0));
    ofl.fit = NULL;

    /* B: exact tokens, nothing pinned or in flight, every page drains back */
    U total = 0;
    for (U q = 0; q < NREQ; ++q) {
        U bad = nout[q] != gen[q] || done[q] != 1;
        for (U g = 0; g < nout[q] && g < gen[q]; ++g) bad += out[q][g] != truth(q, plen[q] + g);
        CHECK(!bad, "request %u: %u of %u tokens, done %u, mismatches", q, nout[q], gen[q], done[q]);
        total += nout[q];
    }
    for (int k = 0; k < 8 && live_nodes(); ++k) { kv_offload_demote(&ofl.eng, POOLA, POOLA); fq_flush(&fq); kv_offload_poll(&ofl.eng); }
    int live_rs = 0;
    for (U i = 0; i < ofl.eng.rs_cap; ++i) live_rs += ofl.eng.restores[i].state != 0;
    CHECK(!ofl.eng.ops_count && !ofl.eng.inflight_bytes && !live_rs && !ofl.n_def, "left over: %u ops, %llu bytes, %d restores, %u deferred",
          ofl.eng.ops_count, (unsigned long long)ofl.eng.inflight_bytes, live_rs, ofl.n_def);
    CHECK(ofl.hf.lru_count == ofl.hf.entries && ofl.hs.lru_count == ofl.hs.entries, "host pages still pinned");
    CHECK(kv_pool_free_count(sv.full_pool) == POOLA && kv_pool_free_count(sv.swa_pool) == POOLA, "HBM pages leaked: %u / %u free",
          kv_pool_free_count(sv.full_pool), kv_pool_free_count(sv.swa_pool));
    printf("offload: %u tokens, %llu steps, host tier %u full / %u SWA pages, refused %llu\n", total, (unsigned long long)sv.steps,
           ofl.hf.entries, ofl.hs.entries, (unsigned long long)fq.refused);
    dsv41_serve_offload_fini(&ofl);
    printf(fails ? "OFFLOAD_FAIL (%d)\n" : "OFFLOAD_OK\n", fails);
    return fails != 0;
}
