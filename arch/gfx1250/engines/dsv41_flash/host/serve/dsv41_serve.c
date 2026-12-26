/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * See LICENSE. */

/* SPDX-License-Identifier: MIT
 * DSv4.1 Flash serving core. See dsv41_serve.h.
 */
#define _POSIX_C_SOURCE 200809L
#include "dsv41_conf_sched.h"
#include "dsv41_serve.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

extern void     kv_pool_init(void *pool, uint32_t cap, void *arena);
extern int      radix_init(void *tree, uint32_t max_nodes, uint32_t hash_cap, void *arena, void *full_pool, void *swa_pool);
extern int      sched_init(void *s, void *cfg);
extern int      sched_submit_req(void *s, uint64_t req_id, const uint32_t *tok_buf, uint32_t prompt_len,
                                 uint32_t max_new_toks, uint32_t draft_b);
extern uint32_t sched_build_batch(void *s, void *batch);
extern uint32_t sched_build_batch_rr(void *s, void *batch, uint32_t *next, uint32_t min_tail);
extern int      sched_step_complete(void *s, uint32_t slot_idx, uint32_t accepted_len, uint32_t is_eos);
extern void     sched_reap_finished(void *s, uint32_t slot_idx);

_Static_assert(sizeof(SvSchedReq) == 128, "SchedReq mirror");
_Static_assert(sizeof(SvSchedBatch) == 0x48 + 12 * SV_MAX_REQS, "SchedBatch mirror (SCHED_MAX_REQS = SV_MAX_REQS)");
_Static_assert(__builtin_offsetof(SvSchedBatch, req_slots) == 0x48, "SchedBatch.req_slots");
_Static_assert(__builtin_offsetof(SvSchedReq, draft_toks) == 0x50, "SchedReq.draft_toks");

extern uint32_t sched_fast_radix, sched_swa_trim_keep, sched_swa_pressure;

static uint32_t g_big, g_big_mixed, g_plain;
/* DSpark confidence-scheduled verify widths (off unless dsv41_serve_conf_sched): SPS(B) table of the model */
static int g_conf, g_conf_has_t, g_conf_lone = 1;
static float g_conf_sps[CS_SPS_N], g_conf_t[CS_GAMMA];
static FILE *g_conf_log;
void dsv41_serve_conf_temps(const float *t) {
    g_conf_has_t = t != NULL;
    for (int q = 0; q < CS_GAMMA; ++q) g_conf_t[q] = t ? t[q] : 1.0f;
}
void dsv41_serve_conf_log(void *file) { g_conf_log = file; }
void dsv41_serve_conf_sched(double fixed_us, double expert_us) {
    g_conf = fixed_us > 0 && expert_us >= 0;
    if (g_conf) cs_sps_model(g_conf_sps, CS_SPS_N, fixed_us, expert_us);
}
void dsv41_serve_conf_lone(uint32_t on) { g_conf_lone = !!on; }
void dsv41_serve_big(uint32_t rows) { g_big = rows; }
void dsv41_serve_plain(uint32_t on) { g_plain = !!on; }
void dsv41_serve_big_mixed(uint32_t rows) { g_big_mixed = rows; }
extern uint32_t sched_decode_cap, sched_mixed_budget;

int dsv41_serve_init(Dsv41Serve *s, Dsv41Engine *e, Dsv41EngineText *x, const Dsv41TextConfig *cfg,
                     uint32_t max_reqs, uint32_t max_pages_req, uint32_t pool_pages, uint32_t *bt_full,
                     uint32_t *bt_swa, uint32_t eos, const char **why) {
    return dsv41_serve_init2(s, e, x, cfg, max_reqs, max_pages_req, pool_pages, pool_pages, bt_full, bt_swa, eos, why);
}

int dsv41_serve_init2(Dsv41Serve *s, Dsv41Engine *e, Dsv41EngineText *x, const Dsv41TextConfig *cfg,
                      uint32_t max_reqs, uint32_t max_pages_req, uint32_t pool_pages, uint32_t swa_pages,
                      uint32_t *bt_full, uint32_t *bt_swa, uint32_t eos, const char **why) {
    memset(s, 0, sizeof *s);
    if (!max_reqs || max_reqs > SV_MAX_REQS || !max_pages_req || !pool_pages || !bt_full || !bt_swa || !cfg ||
        swa_pages < 16 || swa_pages > pool_pages) {   /* SWA pressure is handled by preemption */
        *why = "serve config"; return -1;
    }
    s->big = g_big; s->plain = g_plain;
    if (s->big && (s->big <= SV_BUDGET || s->big > PL_MAX_M_BIG || !e || e->max_m < s->big ||
                   (!s->plain && !(e->flags & PL_MID_PREFILL)))) {
        *why = "big steps need SV_BUDGET < rows <= PL_MAX_M_BIG, engine max_m >= rows and PL_MID_PREFILL (unless plain)"; return -1;
    }
    if (s->plain && (g_big_mixed || (e && (e->flags & PL_SEED_HEAD)))) {
        *why = "plain decode: no mixed budget, no PL_SEED_HEAD"; return -1;
    }
    const uint32_t budget = s->big ? s->big : SV_BUDGET;
    if (g_big_mixed && (!s->big || g_big_mixed < SV_BUDGET || g_big_mixed > s->big)) {
        *why = "big mixed rows need big steps and SV_BUDGET <= rows <= the big step rows"; return -1;
    }
    /* DSpark decode keeps the verify step size: SV_BUDGET today, DSV41_DRAFT_VERIFY_M with the phase-2 kernels */
    sched_decode_cap = s->big && !s->plain ? (DSV41_DRAFT_VERIFY_M < s->big ? DSV41_DRAFT_VERIFY_M : s->big) : 0;
    sched_mixed_budget = g_big_mixed;           /* decode rows + prefill rows of an iteration with decode */
    s->e = e; s->x = x; s->cfg = *cfg; s->eos = eos;
    const char *rr = getenv("DSV41_DECODE_RR");
    s->rr_policy = rr && !strcmp(rr,"2") ? 2 : rr && !strcmp(rr,"1");
    s->max_reqs = max_reqs; s->max_pages_req = max_pages_req; s->pool_pages = pool_pages; s->swa_pages = swa_pages;
    s->cfg.swa_pages = swa_pages;           /* SWA page ids index the SWA pool planes */
    s->cfg.slots = 4 * max_reqs;            /* four CSA2 tail slots per request slot */
    s->bt_full = bt_full; s->bt_swa = bt_swa;
    s->full_arena = calloc(1, (size_t)(pool_pages + 64) * 6u);
    s->swa_arena = calloc(1, (size_t)(swa_pages + 64) * 6u);
    /* Give cached full pages a radix slot on wide servers. Keep the host
     * allocation bounded and the hash table at most half full. */
    uint32_t radix_nodes = 65536u;
    while (radix_nodes < pool_pages && radix_nodes < 524288u) radix_nodes *= 2;
    const uint32_t radix_hash = 2 * radix_nodes;
    s->tree_arena = calloc(1, (size_t)radix_nodes * 132u + (size_t)radix_hash * 16u + 64u);
    s->meta = calloc(budget * 4u, 8); s->tiles = calloc(4096, 8); s->q_off = calloc(1024, 8); s->seq_lens = calloc(1024, 8);
    if (!s->full_arena || !s->swa_arena || !s->tree_arena || !s->meta || !s->tiles || !s->q_off || !s->seq_lens) {
        *why = "serve alloc"; return -2;
    }
    kv_pool_init(s->full_pool, pool_pages, s->full_arena);
    kv_pool_init(s->swa_pool, swa_pages, s->swa_arena);
    if (radix_init(s->tree, radix_nodes, radix_hash, s->tree_arena, s->full_pool, s->swa_pool)) { *why = "radix init"; return -3; }
    uint64_t c[8] = {
        (uint64_t)(uintptr_t)s->reqs, (uint64_t)(uintptr_t)bt_full, (uint64_t)(uintptr_t)bt_swa,
        (uint64_t)(uintptr_t)s->full_pool, (uint64_t)(uintptr_t)s->swa_pool, (uint64_t)(uintptr_t)s->tree,
        ((uint64_t)max_pages_req << 32) | max_reqs, ((uint64_t)(s->plain ? 1 : SV_DRAFT_B) << 32) | budget};
    /* O(prompt) radix admission instead of the stock rescan: same hits and refs, 117 -> 0.9 ms CPU for a
     * 131072-token cold prompt; configure before the first admission */
    sched_fast_radix = 1;
    /* Keep the last 4K prompt tokens eligible for SWA reuse, including the
     * 128 tokens needed before a branch. Pool pressure can still evict them. */
    sched_swa_trim_keep = 256;
    sched_swa_pressure = 1;
    if (sched_init(s->sched, c)) { *why = "sched init"; return -4; }
    s->batch.tok_meta_ptr = (uint64_t)(uintptr_t)s->meta;
    s->batch.attn_tiles_ptr = (uint64_t)(uintptr_t)s->tiles;
    s->batch.q_offsets_ptr = (uint64_t)(uintptr_t)s->q_off;
    s->batch.seq_lens_ptr = (uint64_t)(uintptr_t)s->seq_lens;
    return 0;
}

int dsv41_serve_submit_owned(Dsv41Serve *s, uint64_t req_id, uint32_t *t, uint32_t len, uint32_t max_new,
                             uint32_t ignore_eos) {
    /* the scheduler's own budget is left loose: this core ends requests with is_eos at max_new */
    const int slot = sched_submit_req(s->sched, req_id, t, len, max_new + 16, s->plain ? 1 : SV_DRAFT_B);
    if (slot < 0 || (uint32_t)slot >= s->max_reqs) return -3;
    s->tok[slot] = t; s->tok_cap[slot] = len + max_new + 16; s->emitted[slot] = 0; s->max_new[slot] = max_new;
    s->n_draft[slot] = 0; s->carry[slot] = 0; s->conf_has[slot] = 0;   /* carry: rows of a big step not yet reported */
    s->ignore_eos[slot] = (uint8_t)(ignore_eos != 0);
    dsv41_text_init(&s->st[slot], req_id, 4u * (uint32_t)slot);
    return slot;
}

int dsv41_serve_submit_ex(Dsv41Serve *s, uint64_t req_id, const uint32_t *prompt, uint32_t len, uint32_t max_new,
                          uint32_t flags) {
    if (!prompt || !len || !max_new || !req_id || len > (1u << 24) || max_new > (1u << 24)) return -1;
    for (uint32_t k = 0; k < len; ++k) if (prompt[k] >= SV_VOCAB) return -1;   /* the Engram LUT and the embedding */
    if (len + max_new > dsv41_serve_context_limit(s)) return -1;
    const uint32_t cap = len + max_new + 16;
    uint32_t *t = calloc(cap, 4);
    if (!t) return -2;
    memcpy(t, prompt, 4ull * len);
    const uint32_t ign = flags & SV_SUBMIT_IGNORE_EOS;
    if (s->ofl) {
        const int d = dsv41_offload_defer(s, req_id, t, len, max_new, ign);
        if (d > 0) return SV_DEFERRED;
        if (d < 0) { free(t); return -2; }
    }
    const int slot = dsv41_serve_submit_owned(s, req_id, t, len, max_new, ign);
    if (slot < 0) free(t);
    return slot;
}

int dsv41_serve_submit(Dsv41Serve *s, uint64_t req_id, const uint32_t *prompt, uint32_t len, uint32_t max_new) {
    return dsv41_serve_submit_ex(s, req_id, prompt, len, max_new, 0);
}

/* a request admitted (or re-admitted after preemption) at prefill_done = h > 0 (radix prefix hit):
 * position h, no tail (h is a multiple of 16), Engram history of the h prompt tokens */
static int resume(Dsv41Serve *s, uint32_t slot, uint32_t h) {
    Dsv41TextState *st = &s->st[slot];
    dsv41_text_init(st, s->reqs[slot].req_id, 4u * slot);
    if (!h) return 0;
    if (h & 15) return -1;
    int32_t *c = malloc(4ull * h);
    if (!c) return -1;
    for (uint32_t k = 0; k < h; ++k) c[k] = (int32_t)s->cfg.compressed[s->tok[slot][k]];
    const int rc = dsv41_engram_commit(&st->history, c, h, h);
    free(c);
    if (rc) return -1;
    st->position = h;
    s->radix_resumes++;
    return 0;
}

typedef struct { uint32_t slot, start, rows, defer, dec; } Item;   /* defer: big part of a prompt-final chunk;
                                                                     * dec: plain decode (one seed row, the anchor) */

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* rows the scheduler reserves for the next verify: the real pending inputs, never past max_new */
static void set_draft_b(Dsv41Serve *s, uint32_t slot) {
    const uint32_t left = s->max_new[slot] > s->emitted[slot] ? s->max_new[slot] - s->emitted[slot] : 1;
    uint32_t b = s->n_draft[slot] < left ? s->n_draft[slot] : left;
    s->reqs[slot].draft_b = b ? b : 1;
}

static void finish_req(Dsv41Serve *s, uint32_t slot) {
    sched_reap_finished(s->sched, slot);
    s->tc_gen[slot]++;
    free(s->tok[slot]); s->tok[slot] = NULL;
    memset(&s->st[slot], 0, sizeof s->st[slot]);
}

/* emit one generated token; returns 1 when the request must stop */
static int put_token(Dsv41Serve *s, uint32_t slot, uint32_t t) {
    const SvSchedReq *r = &s->reqs[slot];
    s->tok[slot][r->prompt_len + s->emitted[slot]] = t;
    s->emitted[slot]++;
    const int stop = (t == s->eos && !s->ignore_eos[slot]) || s->emitted[slot] >= s->max_new[slot];
    if (s->emit) s->emit(s->emit_ctx, r->req_id, t, stop);
    return stop;
}

/* Synthetic acceptance length 4.05: always keep three drafts
 * and keep the fourth with probability .05. The anchor counts as one.
 * A deterministic SplitMix64 draw per request and position keeps the
 * cut stable across retries, grouping and preemption. */
uint32_t dsv41_synthetic405(uint64_t seed, uint64_t id, uint32_t position, uint32_t width) {
    uint64_t z = (seed ^ id) + (position + 1ull) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const uint32_t k = 4 + ((z >> 32) < 214748365u);
    return k < width ? k : width;
}

static int run_group(Dsv41Serve *s, const Item *it, uint32_t n, uint32_t verifies, const char **why) {
    Dsv41TextRun runs[DSV41_MAX_RUNS];
    Dsv41Engine *e = s->e;
    uint32_t skip = !verifies && !s->plain && (e->flags & PL_MID_PREFILL);   /* plain steps always take logits */
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t slot = it[j].slot, start = it[j].start, rows = it[j].rows;
        const Dsv41TextState *st = &s->st[slot];
        /* Final prompt chunk needs its first token. Replays with output
         * pending restore the previous anchor and need no new token. */
        if ((!s->emitted[slot] && start+rows == s->reqs[slot].prompt_len) || it[j].dec) skip=0;
        if (st->position != start) { *why = "text position differs from the scheduler"; return -1; }
        /* tile cache: a prefill chunk may follow an admission, a radix resume, a restore or a preemption, all
         * of which can rewrite committed page-table entries; verify and plain decode rows never do */
        if (j >= verifies && !it[j].dec) s->tc_gen[slot]++;
        const uint32_t first_page = start < 127 ? 0 : (start - 127) / SV_PAGE, end_pages = (start + rows + SV_PAGE - 1) / SV_PAGE;
        uint32_t *full = s->bt_full + (uint64_t)slot * s->max_pages_req, *swa = s->bt_swa + (uint64_t)slot * s->max_pages_req;
        runs[j] = (Dsv41TextRun){&s->st[slot], j>=verifies ? s->tok[slot] + start : s->draft[slot], rows, 0,
                                 swa + first_page, first_page, end_pages - first_page, full, full, end_pages};
        if (s->synthetic_405 && j < verifies)
            runs[j].forced = dsv41_synthetic405(s->synthetic_seed, st->id, start, rows);
    }
    uint64_t t0 = now_ns(), t1;
    if (dsv41_text_prepare_mixed(&s->cfg, runs, n, verifies, s->parity, &s->x->t)) { *why = "text prepare"; return -1; }
    s->x->t.no_logits = skip;
    s->x->t.plain = s->plain;
    t1 = now_ns(); s->ns_prepare += t1 - t0; if (verifies) s->ns_v_prepare += t1 - t0; t0 = t1;
    const uint64_t ix0 = e->ns_index, kg0 = e->ns_kargs;
    if (dsv41_engine_text_step(e, s->x, why)) return -1;
    t1 = now_ns(); s->ns_step += t1 - t0;
    if (verifies) { s->ns_v_step += t1 - t0; s->ns_v_index += e->ns_index - ix0; s->ns_v_kargs += e->ns_kargs - kg0; }
    t0 = t1;
    if (s->wait && s->wait(s->wait_ctx, e, s->x)) { s->x->stepped = 0; *why = "device wait"; return -1; }
    t1 = now_ns(); s->ns_wait += t1 - t0; t0 = t1;
    Dsv41TextResult res[DSV41_MAX_RUNS];
    if (dsv41_engine_text_finish(e, s->x, res, &s->parity, why)) return -1;
    uint32_t cs_n = 0, cs_slot[CS_MAX_R];
    float cs_z[CS_MAX_R * CS_GAMMA];
    s->steps++; s->rows += s->x->t.rows;
    if (s->x->t.rows > s->max_step_rows) s->max_step_rows = s->x->t.rows;
    if (n > s->max_step_runs) s->max_step_runs = n;
    if (!verifies) s->seed_steps++;
    else { s->verify_steps++; if (verifies<n) s->mixed_steps++; }
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t slot = it[j].slot, rows = it[j].rows, k = res[j].accepted;
        SvSchedReq *r = &s->reqs[slot];
        int stop = 0;
        uint32_t adv;
        const uint32_t before = s->emitted[slot];
        if (it[j].dec) {                                         /* plain decode: anchor in, one token out */
            stop = put_token(s, slot, res[j].next[0]);
            s->draft[slot][0] = res[j].next[0]; s->n_draft[slot] = 1; s->conf_has[slot] = 0;
            adv = 1;
        } else if (j>=verifies) {
            adv = rows;
            if (it[j].defer) { s->carry[slot] += adv; continue; }   /* completed with the final row */
            adv += s->carry[slot];
            s->carry[slot] = 0;
            /* the prefill target is prompt + generated tokens already in KV (gen_toks; the pending anchor is
             * not in KV): a replay after preemption ends there too */
            if (it[j].start + rows == r->prompt_len + r->gen_toks) {   /* it[j].start: this row block */
                if (!before) {                                   /* first prefill: the first token (TTFT) */
                    stop = put_token(s, slot, res[j].next[0]);
                    s->draft[slot][0] = res[j].next[0]; s->n_draft[slot] = 1; s->conf_has[slot] = 0;
                } else {                                         /* replay: the pending anchor stays the input */
                    s->st[slot].anchor = s->draft[slot][0];
                }
            }
        } else {
            s->verify_runs++; s->accepted += k;
            if (g_conf_log && s->conf_has[slot]) {   /* calibration: the verified draft's confidences + outcome */
                struct { float z[5]; uint32_t width, kept; } rec;
                memcpy(rec.z, s->conf_prev[slot], sizeof rec.z); rec.width = rows; rec.kept = k;
                if (fwrite(&rec, sizeof rec, 1, g_conf_log) != 1) { *why = "confidence log write"; return -1; }
            }
            if (s->synthetic_405 && rows == SV_DRAFT_B) {
                s->synthetic_full_runs++;
                s->synthetic_full_accepted += k;
            }
            for (uint32_t q = 1; q < k && !stop; ++q) stop = put_token(s, slot, s->draft[slot][q]);
            if (!stop) stop = put_token(s, slot, res[j].next[0]);
            for (uint32_t q = 0; q < SV_DRAFT_B; ++q) s->draft[slot][q] = res[j].next[q];
            s->n_draft[slot] = SV_DRAFT_B;
            memcpy(s->conf_prev[slot], res[j].conf, sizeof s->conf_prev[slot]); s->conf_has[slot] = 1;
            /* KV keeps only inputs whose tokens are written: on a stop mid-keep, advance by what was emitted */
            adv = stop ? s->emitted[slot] - before : k;
        }
        const int state = sched_step_complete(s->sched, slot, adv, (uint32_t)stop);
        if (state < 0) { *why = "sched_step_complete"; return -1; }
        if (state == SV_FINISHED || stop) {
            if (state != SV_FINISHED) { *why = "request stopped but the scheduler did not finish it"; return -1; }
            finish_req(s, slot);
        } else {
            if (s->n_draft[slot]) set_draft_b(s, slot);
            if (g_conf && j < verifies && cs_n < CS_MAX_R) {   /* a new 5-token draft with its confidences */
                cs_slot[cs_n] = slot;
                for (int q = 0; q < CS_GAMMA; ++q) cs_z[cs_n * CS_GAMMA + q] = res[j].conf[q];
                ++cs_n;
            }
        }
    }
    if (cs_n) {   /* DSpark Algorithm 1 over this step's verify requests: next width = anchor + ell drafts */
        uint32_t ell[CS_MAX_R];
        /* expected prefill rows of the next step: this step's (long prompts keep chunking); they read experts too */
        const uint32_t base = s->x->t.rows > s->x->t.verify_rows ? s->x->t.rows - s->x->t.verify_rows : 0;
        /* a lone request (no other verify, no prefill rows) keeps the full width: the c16 cost model charges it
         * for distinct experts, but at B = 1 the step is latency bound and narrower verifies lost speed on GPU
         * */
        if (g_conf_lone && cs_n == 1 && base == 0) { ell[0] = CS_GAMMA; s->conf_lone++; }
        else if (cs_schedule(cs_z, cs_n, base, g_conf_has_t ? g_conf_t : NULL, g_conf_sps, CS_SPS_N, ell)) { *why = "confidence schedule"; return -1; }
        for (uint32_t i = 0; i < cs_n; ++i) {
            s->n_draft[cs_slot[i]] = 1 + ell[i];
            s->conf_rows += 1 + ell[i]; s->conf_runs++;
            set_draft_b(s, cs_slot[i]);
        }
    }
    s->ns_finish += now_ns() - t0;
    return 1;
}

int dsv41_serve_iteration(Dsv41Serve *s, const char **why) {
    const uint64_t tb = now_ns();
    if (s->ofl) dsv41_offload_tick(s);
    /* Mode 1 rotates at the first skipped decode. Mode 2 may fill
     * the last four or five rows of a pure, non-synthetic verify batch.
     * Leave space for prefill when a prompt is already waiting. */
    uint32_t tail = 0;
    if (s->rr_policy == 2 && !s->plain && !s->synthetic_405) {
        tail = 4;
        for (uint32_t i = 0; i < s->max_reqs; ++i)
            if (s->reqs[i].state == SV_WAITING || s->reqs[i].state == SV_PREFILLING) { tail = 0; break; }
    }
    const uint32_t M = s->rr_policy ? sched_build_batch_rr(s->sched, &s->batch, &s->rr_cursor, tail)
                                   : sched_build_batch(s->sched, &s->batch);
    if (s->ofl) dsv41_offload_pressure(s);   /* after the batch holds its pages (a just-restored prefix too) */
    if (!M) {
        if (s->ofl) dsv41_offload_idle(s);   /* copies must not wait for a step that waits for them */
        return 0;
    }
    const uint32_t n = s->batch.n_decode_reqs + s->batch.n_prefill_reqs;
    if (n > SV_MAX_REQS) { *why = "batch request count"; return -1; }
    Item seed[SV_MAX_REQS], ver[2 * SV_MAX_REQS];
    uint32_t ns = 0, nv = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t slot = s->batch.req_slots[i], cnt = s->batch.req_tok_count[i];
        if (slot >= s->max_reqs || !cnt || !s->tok[slot]) { *why = "batch slot"; return -1; }
        SvSchedReq *r = &s->reqs[slot];
        if (r->state == SV_PREFILLING) {
            if (s->st[slot].position != r->prefill_done && resume(s, slot, r->prefill_done)) { *why = "radix resume"; return -1; }
            seed[ns++] = (Item){slot, r->prefill_done, cnt, 0, 0};
        } else if (r->state == SV_DECODING) {
            if (!s->n_draft[slot]) { *why = "decode without an anchor"; return -1; }
            if (s->plain) { seed[ns++] = (Item){slot, s->st[slot].position, 1, 0, 1}; continue; }
            const uint32_t rows = cnt < s->n_draft[slot] ? cnt : s->n_draft[slot];
            ver[nv++] = (Item){slot, s->st[slot].position, rows, 0, 0};
        } else { *why = "batch request state"; return -1; }
    }
    int steps = 0;
    if (s->plain) {   /* one logits step: the scheduler capped the rows at the budget */
        s->ns_batch += now_ns() - tb;
        for (uint32_t g = 0; g < ns; g += DSV41_MAX_RUNS) {
            const int rc = run_group(s, seed + g, ns - g < DSV41_MAX_RUNS ? ns - g : DSV41_MAX_RUNS, 0, why);
            if (rc < 0) return rc;
            steps += rc;
        }
        return steps;
    }
    uint32_t nn = n, total = 0;
    for (uint32_t i = 0; i < nv; ++i) total += ver[i].rows;
    for (uint32_t i = 0; i < ns; ++i) total += seed[i].rows;
    /* big steps only when the batch does not fit the normal steps (one step of <= SV_BUDGET rows, <= 16 runs) */
    if (s->big && ns && (total > SV_BUDGET || n > 16)) {
        /* big mid-prefill steps first: every chunk but the last row of a prompt-final chunk */
        Item big[SV_MAX_REQS];
        uint32_t nb = 0, keep = 0;
        for (uint32_t i = 0; i < ns; ++i) {
            Item *it = &seed[i];
            const SvSchedReq *r = &s->reqs[it->slot];
            const uint32_t fin = it->start + it->rows == r->prompt_len + r->gen_toks, part = it->rows - fin;
            if (part) { big[nb++] = (Item){it->slot, it->start, part, fin, 0}; it->start += part; it->rows -= part; }
            if (it->rows) seed[keep++] = *it;
        }
        s->ns_batch += now_ns() - tb;
        for (uint32_t g = 0; g < nb; ) {
            uint32_t k = 0, m = 0;
            while (g + k < nb && k < 16 && m + big[g + k].rows <= s->big) m += big[g + k++].rows;
            if (!k) { *why = "big prefill chunk above the big step"; return -1; }
            const int rc = run_group(s, big + g, k, 0, why);
            if (rc < 0) return rc;
            if (!s->x->t.no_logits) { *why = "big step with logits"; return -1; }
            steps += rc; s->big_steps++; s->big_rows += m;
            g += k;
        }
        ns = keep;
        nn = nv + ns;
        if (!nn) return steps;
    } else s->ns_batch += now_ns() - tb;
    /* Scheduler already capped the sum of all widths at SV_BUDGET (decode at SV_BUDGET with big steps).
     * Only the final group of verifies can have room for seed runs. */
    memcpy(ver + nv, seed, ns * sizeof *seed);
    /* groups of <= DSV41_DRAFT_MAX runs and <= DSV41_DRAFT_VERIFY_M rows (phase 2; 16 / 96 today, where the
     * scheduler's row budget makes this the old fixed groups of 16) */
    /* both also fit the engine arena: verify rows <= max_m, draft rows 5B <= max_m */
    const uint32_t mm = s->e->max_m, vrows = DSV41_DRAFT_VERIFY_M < mm ? DSV41_DRAFT_VERIFY_M : mm,
                   vruns = DSV41_DRAFT_MAX < mm / 5 ? DSV41_DRAFT_MAX : mm / 5;
    for (uint32_t g = 0; g < nn; ) {
        uint32_t k = 0, v = 0, m = 0;
        const uint32_t cap = g < nv ? vruns : 16;   /* seed-only steps: the seed head serves <= 16 run ends */
        while (g + k < nn && k < cap && m + ver[g + k].rows <= vrows) {
            m += ver[g + k].rows; v += g + k < nv; ++k;
        }
        if (!k) { *why = "verify run above the step rows"; return -1; }
        const int rc = run_group(s, ver + g, k, v, why);
        if (rc < 0) return rc;
        steps += rc;
        g += k;
    }
    return steps;
}
