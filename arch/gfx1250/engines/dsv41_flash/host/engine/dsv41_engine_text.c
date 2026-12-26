/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Text batch -> engine step glue. See dsv41_engine_text.h.
 */
#include "dsv41_engine_text.h"

#include <string.h>
#include <stdlib.h>

/* DSV41_PAR_WIRE=1 for the four independent wire buffers in server_main.
 * Preserve the alias-aware serial path for shared wires and local batches. */
static int parallel_wire(const Dsv41Engine *e, const Dsv41EngineText *x) {
    if (!e->pool || e->n_rank != EN_RANKS || e->n_gpu != EN_RANKS) return 0;
    const char *opt = getenv("DSV41_PAR_WIRE");
    if (!opt || strcmp(opt, "1")) return 0;
    const uintptr_t lo = (uintptr_t)x, hi = lo + sizeof *x;
    for (int r = 0; r < EN_RANKS; ++r) {
        const uintptr_t a = (uintptr_t)x->wire[r], n = sizeof *x->wire[r];
        if (!a || a > UINTPTR_MAX - n || (a < hi && a + n > lo)) return 0;
        for (int i = 0; i < r; ++i) {
            const uintptr_t b = (uintptr_t)x->wire[i];
            if (a < b + n && b < a + n) return 0;
        }
    }
    return 1;
}

static int wire_copy(const void *src, int r) {
    const Dsv41EngineText *x = src;
    const int rc = dsv41_text_export(&x->t, x->wire[r]);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);   /* drain this writer, including rank zero */
    return rc;
}

int dsv41_engine_text_step(Dsv41Engine *e, Dsv41EngineText *x, const char **why) {
    const Dsv41TextBatch *t = &x->t;
    if (x->stepped) { *why = "previous text step not finished"; return -1; }
    if (!t->rows || t->rows > e->max_m || !t->batch || t->batch > (t->plain ? DSV41_MAX_RUNS : (uint32_t)DSV41_DRAFT_MAX) ||
        (t->plain && (!t->seed || t->no_logits)) ||
        t->verifies > t->batch || t->seed != !t->verifies || t->verify_rows > t->rows ||
        (!!t->verify_rows != !!t->verifies) || ((t->verify_rows == t->rows) != (t->verifies == t->batch))) { *why = "text batch shape"; return -1; }
    /* Noise rows follow the last accepted input. That prefix is unknown
     * until advance runs. Bound it with the entire candidate run. */
    for (uint32_t j=0; j<t->batch; ++j) {
        const Dsv41DraftRun *u = &t->wire.runs[j];
        const uint64_t end = (uint64_t)u->position + u->width;
        if (end + (j<t->verifies ? 5u : 0u) > e->max_pos) { *why = "text position exceeds engine RoPE table"; return -1; }
    }
    const int par = parallel_wire(e, x);
    for (int r = 0; r < e->n_rank; ++r) {
        if (!x->wire[r] || ((uintptr_t)x->wire[r] & 15) || !x->out[r]) { *why = "per-rank wire / index output missing"; return -1; }
        if (!par && x->wire[r] != x->wire[0] && dsv41_text_export(t, x->wire[r]) < 0) { *why = "text export"; return -1; }
    }
    if (!par && x->wire[0] != &t->wire) {   /* rank 0's wire may be the batch's own block when it is GPU-visible */
        if (dsv41_text_export(t, x->wire[0]) < 0) { *why = "text export"; return -1; }
    }
    for (int r = 0; r < e->n_rank; ++r) {
        if (dsv41_text_bind(t, (uint64_t)(uintptr_t)x->wire[r], &e->bind[r], &x->in[r], &x->d[r], &x->g[r])) {
            *why = "text bind"; return -1;
        }
        /* DSpark / seed head only. The seed head serves <= 16 run ends (draft_glue refuses more), so a bigger
         * batch (phase 2 verify steps) must not write past seed_end[16] into the next rank's binds */
        if (!t->plain && t->batch <= sizeof x->d[r].seed_end / sizeof x->d[r].seed_end[0])
            for (uint32_t j = 0; j < t->batch; ++j) x->d[r].seed_end[j] = t->wire.runs[j].first + t->wire.runs[j].width - 1;
        e->index_in[r] = &x->in[r];
        e->index_out[r] = x->out[r];
        memcpy(dsv41_engine_buf(e, r, B_TOKENS), t->tokens, 4ull * t->rows);
        memcpy(dsv41_engine_buf(e, r, B_POS), t->pos, 4ull * t->rows);
        memcpy(dsv41_engine_buf(e, r, B_SWA_PIDS), t->phys, 4ull * t->rows);
        const uint32_t n = t->verify_rows;
        if (n < t->rows) memcpy((uint32_t *)dsv41_engine_buf(e, r, B_DDEST) + n, t->phys + n, 4ull * (t->rows - n));
    }
    e->no_logits = t->no_logits;
    /* plain: no DSpark; the engine then plans neither the draft append nor the seed head */
    e->draft_batch = t->plain ? 0 : t->seed ? t->batch : t->verifies;
    e->draft_rows = !t->plain && t->verifies < t->batch ? t->verify_rows : 0;
    e->draft_seed_only = (int)t->seed;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const int rc = par ? dsv41_engine_step_copy(e, t->rows, why, wire_copy, x) : dsv41_engine_step(e, t->rows, why);
    if (rc) return rc;
    x->seed_head = !t->plain && !t->no_logits && t->seed && t->rows > 16 && (e->flags & PL_SEED_HEAD);
    x->stepped = 1;
    return 0;
}

int dsv41_engine_text_finish(Dsv41Engine *e, Dsv41EngineText *x, Dsv41TextResult *res, uint32_t *parity,
                             const char **why) {
    if (!x->stepped) { *why = "no text step in flight"; return -1; }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Dsv41TextReadback rb[4];
    for (int r = 0; r < 4; ++r) {
        const int rr = r < e->n_rank ? r : 0;
        /* results: the coherent host copy when readback staging is on (no uncached BAR loads) */
        rb[r].top_ids = x->t.no_logits ? NULL : dsv41_engine_result(e, rr, B_TOP_IDS);
        if (x->seed_head) {   /* T compact tops -> their run-end rows; other rows are never read for a seed */
            const uint32_t *c = rb[r].top_ids;
            memset(x->top[r], 0, sizeof x->top[r]);
            for (uint32_t j = 0; j < x->t.batch; ++j) x->top[r][x->t.wire.runs[j].first + x->t.wire.runs[j].width - 1] = c[j];
            rb[r].top_ids = x->top[r];
        }
        rb[r].keep = x->t.seed ? NULL : dsv41_engine_result(e, rr, B_DKEEP);
        rb[r].next = x->t.seed ? NULL : dsv41_engine_result(e, rr, B_DNEXT);
        rb[r].lamport_error = *(const uint32_t *)dsv41_engine_result(e, rr, B_LAMPORT_ERR);
        rb[r].exchange_error = *(const uint32_t *)dsv41_engine_result(e, rr, B_DERR);
    }
    /* the ratio-2 tail plan of this step (same on every rank) */
    const int rc = dsv41_text_finish(&x->t, e->index_stage && e->bind[0].index == e->index_stage->rank ?
            &e->index_stage->seed.compression[0] : &x->out[0]->compression[0], rb, res, parity);
    x->stepped = 0;
    if (rc) { *why = "text finish rejected the step (needs full recovery)"; return rc; }
    /* DSpark confidence of each verify run's new draft (B_DCONF [verifies, 5], same on all ranks) */
    const float *conf = x->t.seed ? NULL : dsv41_engine_result(e, 0, B_DCONF);
    for (uint32_t j = 0; j < x->t.batch; ++j)
        for (int q = 0; q < 5; ++q) res[j].conf[q] = conf && j < x->t.verifies ? conf[5 * j + q] : 0.0f;
    return 0;
}
