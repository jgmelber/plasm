/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Per-call index fanout. The seed never survives as a cache key. Runs,
 * page maps, tails and the YaRN mirror must be shared and immutable until
 * all four bindings are complete. No loads from the four wire buffers.
 */
static int ix_aligned(uint64_t p, uint32_t alignment) {
    return p && !(p & (alignment - 1u));
}
static int ix_common(const Dsv41Engine *e) {
    if (!e->index_stage) return 0;
    const Dsv41IndexSetup *a = e->index_in[0];
    if (a->tile_count > e->index_stage->capacity) return 0;
    for (int r = 0; r < e->n_rank; r++) {
        const Dsv41IndexSetup *t = e->index_in[r];
        if (a->runs != t->runs || a->states != t->states || a->rot != t->rot ||
            a->count != t->count || a->pages != t->pages || a->slots != t->slots ||
            a->rot_rows != t->rot_rows) return 0;
    }
    return 1;
}

/* copy only the rows in use. The plan and compression arrays are sized by DSV41_BATCH_ROWS (1024
 * for big steps); full-struct copies cost ~1 MB per step on 4 ranks even for small steps. */
static void ix_copy_plan_head(Dsv41IndexPlan *d, const Dsv41IndexPlan *a) {
    const unsigned rows = a->size.rows, app = a->size.appends;
    d->size = a->size; d->phase = a->phase; d->score_count = a->score_count; d->score_groups = a->score_groups;
    for (int l = 0; l < 3; l++) { d->select_count[l] = a->select_count[l]; d->select_groups[l] = a->select_groups[l]; }
    memcpy(d->ends, a->ends, rows * sizeof a->ends[0]);
    memcpy(d->prefix_ptr, a->prefix_ptr, (rows + 1) * sizeof a->prefix_ptr[0]);
    memcpy(d->dest, a->dest, app * sizeof a->dest[0]);
    memcpy(d->origin, a->origin, app * sizeof a->origin[0]);
    d->score = a->score;
    for (int l = 0; l < 3; l++) d->select[l] = a->select[l];
}
static void ix_copy_compression(Dsv41CompressionPlan *o, const Dsv41CompressionPlan *p) {
    o->n_emit = p->n_emit; o->n_tails = p->n_tails; o->ratio = p->ratio; o->n_runs = p->n_runs;
    memcpy(o->emit, p->emit, p->n_emit * sizeof p->emit[0]);
    memcpy(o->tails, p->tails, p->n_tails * sizeof p->tails[0]);
    memcpy(o->start, p->start, (p->n_runs + 1) * sizeof p->start[0]);
    memcpy(o->prior, p->prior, p->n_runs * sizeof p->prior[0]);
    memcpy(o->verify, p->verify, p->n_runs * sizeof p->verify[0]);
    memcpy(o->after, p->after, p->start[p->n_runs] * sizeof p->after[0]);   /* per row, not per run */
}

/* DSV41_LOCAL_PIDS=1. Only a select root reads pids. A cached ratio-two
 * tile is eight adjacent full-page IDs, including the last partial page
 * when at least one compressed key on it is visible. Keep the original
 * table for ambiguous runs and custom device tables. No new transfers. */
static int ix_local_pids = -1;  /* main thread sets before worker publish */
static const uint32_t *ix_local_table(const Dsv41IndexSetup *in, const uint32_t *pids, int f) {
    _Static_assert(sizeof(Dsv41IndexTile) == 8 * sizeof(uint32_t) && !offsetof(Dsv41IndexTile, gid), "page layout");
    if (in->count > 16) return pids;  /* bound the pointer scan to the current DSpark batch */
    const Dsv41IndexRun *one = NULL;
    for (unsigned j = 0; j < in->count; ++j) {
        const Dsv41IndexRun *run = &in->runs[j];
        if ((run->device_pids ? run->device_pids : run->pids) != pids) continue;
        if (one || !run->cache_r2 || run->pids != pids) return pids;
        one = run;
    }
    if (!one) return pids;
    const uint32_t end = one->first_position + one->rows;
    /* R1 includes the first token of a new page before R2 has a key on it. */
    if ((f && end % 16 == 1) || end < 2) return pids;
    const uint32_t off = one->cache_r2 - 1, need = (end / 2 + 63) / 64;
    if (off < in->tile_count || (uint64_t)off + need > (uint64_t)in->tile_count + in->cache_tiles) return pids;
    return in->tiles[off].gid;
}

static int ix_publish(Dsv41Engine *e, int r) {
    Dsv41Bind *b = e->bind + r;
    const Dsv41IndexSetup *in = e->index_in[r];
    const Dsv41IndexBound *s = &e->index_stage->seed;
    Dsv41IndexBound *w = e->index_out[r], *h = &e->index_stage->rank[r];
    if (!ix_aligned((uintptr_t)w, 64) || !b->w || b->rank != r || !b->arena_va[r]) return -1;
#define IV(k) dsv41_buf_va(&e->arena, b, r, k)
#define I0(k) dsv41_buf_va(&e->arena, e->bind, 0, k)
    const uint64_t q = IV(B_IDX_Q), qs = q + e->arena.max_m * 2048ull, wt = IV(B_IDX_W);
    const uint64_t prefix = IV(B_TOPK), scratch = IV(B_IDX_SCORE);
    const uint64_t dp = prefix - I0(B_TOPK), ds = scratch - I0(B_IDX_SCORE);
    const uint64_t dq = q - I0(B_IDX_Q), dw = wt - I0(B_IDX_W);
    const uint64_t dc = (uintptr_t)in->candidates - (uintptr_t)e->index_in[0]->candidates;
    const uint64_t dt = (uintptr_t)in->tiles - (uintptr_t)e->index_stage->tiles;
    const uint64_t db = (uintptr_t)w - (uintptr_t)s;
    unsigned nt = 0;
    for (int f = 0; f < 3; f++) {
        const Dsv41IndexSize *z = &s->plans[f].size;
        unsigned owner = f ? 3 : 0;
        if (z->words > in->words || z->candidates > in->candidate_count ||
            (z->candidates && !ix_aligned((uintptr_t)in->candidates, 32)) ||
            (z->prefix && !ix_aligned(prefix, 4)) ||
            (z->scored && (!ix_aligned(q, 16) || !ix_aligned(qs, 4) || !ix_aligned(wt, 4) ||
                !ix_aligned(scratch, 16) || !ix_aligned(in->index_k[owner], 16) ||
                !ix_aligned(in->index_ks[owner], 4)))) return -1;
        nt += z->tiles;
    }
    if (nt > in->tile_count || (nt && !ix_aligned((uintptr_t)in->tiles, 32))) return -1;
    if (nt) memcpy(in->tiles, e->index_stage->tiles, nt * sizeof *in->tiles);
    if (e->tcache) {   /* the cache ranges rebuilt this step (tc_fill) */
        const Dsv41TileCache *c = e->tcache;
        if (in->cache_tiles < c->slots * (c->t1 + c->t2) || in->tile_count != c->base) return -1;
        for (uint32_t k = 0; k < c->nd; k++)
            memcpy(in->tiles + c->d_off[k], e->index_stage->tiles + c->d_off[k], c->d_n[k] * sizeof *in->tiles);
    }
    h->rank = r; h->rows = s->rows; h->max_m = s->max_m; h->arena_base = b->arena_va[r];
    w->rank = r; w->rows = s->rows; w->max_m = s->max_m; w->arena_base = b->arena_va[r];
    memcpy(w->q_rot, s->q_rot, s->rows * sizeof s->q_rot[0]);
    for (int f = 0; f < 3; f++) {
        const Dsv41IndexPlan *a = s->plans + f;
        Dsv41IndexPlan *u = w->plans + f, *v = h->plans + f;
        unsigned owner = f ? 3 : 0;
        ix_copy_plan_head(v, a);
        v->score.records = (uintptr_t)u->scores;
        for (int l = 0; l < 3; l++) v->select[l].tasks = u->tasks[l];
        ix_copy_plan_head(u, v);
        for (unsigned i = 0; i < a->score_count; i++) {
            Dsv41ScoreRecord y = a->scores[i];
            y.q += dq; y.q_scale += dq; y.weight += dw;
            y.key = in->index_k[owner]; y.key_scale = in->index_ks[owner];
            y.tiles += y.blocks ? dc : dt;
            if (y.blocks) y.blocks += dc;
            y.scores += ds; y.row_ends += db;
            if (y.maxima) y.maxima += ds;
            u->scores[i] = y;
            if (f == 0) for (int j = 1; j <= 2; j++) {
                y.key = in->index_k[j]; y.key_scale = in->index_ks[j];
                w->other[j-1][i] = y;
            }
        }
        const uint32_t *prior = NULL, *local = NULL;
        for (int l = 0; l < 3; l++) for (unsigned i = 0; i < a->select_count[l]; i++) {
            Dsv41SelectTask t = a->tasks[l][i];
            /* LIFT reads candidate IDs only at the leaves. BLOCKS loses
             * its flag on merges. A k=2048 root still writes candidates. */
#define REBASE(field, delta) if (t.field) t.field = (uint32_t *)((uintptr_t)t.field + (delta))
            REBASE(scores, ds);
            REBASE(ids, (t.flags & DSV41_SELECT_LIFT) ? dc : ds);
            REBASE(values_out, ds);
            REBASE(ids_out, l == 2 ? dc : ds);
            REBASE(mapped_out, t.k == 2048 ? dc : dp);
#undef REBASE
            if (ix_local_pids > 0 && e->tcache && t.pids) {
                if (t.pids != prior) {
                    prior = t.pids;
                    local = ix_local_table(in, prior, f);
                }
                t.pids = local;
            }
            u->tasks[l][i] = t;
        }
        if (f < 2) {
            memcpy(w->key_rot[f], s->key_rot[f], a->size.appends * sizeof s->key_rot[0][0]);
            const Dsv41CompressionPlan *p = &s->compression[f];
            Dsv41CompressionPlan *o = &w->compression[f];
            ix_copy_compression(o, p);
            b->csa2[f] = (Dsv41Csa2Step){p->n_emit ? (uintptr_t)o->emit : 0, p->n_tails ? (uintptr_t)o->tails : 0, p->n_emit, p->n_tails};
            b->csr[f+1].indptr_prefix = (uintptr_t)u->prefix_ptr;
            b->csr[f+1].indices_prefix = prefix;
            b->csr[f+1].total_pages = (int)in->pages * (f ? 16 : 8);
        }
    }
    unsigned needs_tail = s->compression[0].n_tails;
    for (unsigned i = 0; i < in->count; i++) needs_tail |= in->runs[i].first_position & 1;
    static const int layers[8] = {2,8,14,20,24,28,32,36};
    for (int j = 0; j < 8; j++) {
        unsigned f = j < 3 ? 0 : j == 3 ? 1 : 2, owner = j < 3 ? j : 3;
        const Dsv41WRef *wr = b->w[layers[j]];
        if (!f && needs_tail) {
            const Dsv41Pool *p = &b->pool[layers[j]];
            if (!ix_aligned(p->prev_v, 16) || !ix_aligned(p->prev_g, 16) || p->prev_v == p->prev_g) return -1;
        }
        Dsv41IndexBuffers buf = {.pages=in->pages, .q=(void *)q, .qs=(void *)qs, .weights=(void *)wt,
            .key=(void *)in->index_k[owner], .ks=(void *)in->index_ks[owner]};
        const Dsv41IndexInputs args = {
            (void *)IV(B_QR_X), (void *)(IV(B_QR_X) + e->arena.max_m * 1280ull),
            (void *)wr[W_INDEX_Q].a, (void *)wr[W_INDEX_Q].b, w->q_rot[0],
            (void *)IV(B_XN), (void *)wr[W_INDEX_Q].c, (void *)IV(B_LATENT),
            (void *)wr[W_INDEX_K].a, (void *)wr[W_INDEX_K].b, f < 2 ? w->key_rot[f][0] : NULL};
        Dsv41IndexProjections *v = h->proj + j, *u = w->proj + j;
        if (dsv41_index_bind(&args, &buf, s->plans + f, v)) return -1;
        v->query_arg = (uintptr_t)u->queries;
        v->key_arg = (uintptr_t)u->keys;
        for (unsigned i = 0; i < v->key_groups; i++) v->keys[i].dest = w->plans[f].dest + i * 8;
        memcpy(u, v, offsetof(Dsv41IndexProjections, queries) + (v->query_groups / 160u) * sizeof v->queries[0]);
        memcpy(u->keys, v->keys, v->key_groups * sizeof v->keys[0]);
        h->score[j] = h->plans[f].score;
        if (j == 1 || j == 2) h->score[j].records = (uintptr_t)w->other[j-1];
    }
    memcpy(w->score, h->score, sizeof w->score);
    b->index = h; /* kargs see CPU headers containing the final device VAs */
#undef IV
#undef I0
    return 0;
}

/* DSV41_INDEX_CHECK=1 (tests): the staged publish must leave every used field of each rank's
 * output equal to direct per-rank expansion. Both write the same buffer, so pointers into it match. */
static uint64_t ix_fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static void ix_digest(const Dsv41IndexBound *w, uint64_t d[8]) {
    for (int k = 0; k < 8; k++) d[k] = 14695981039346656037ull;
    for (int f = 0; f < 3; f++) {
        const Dsv41IndexPlan *p = w->plans + f;
        const unsigned rows = p->size.rows, app = p->size.appends;
        d[0] = ix_fnv(d[0], &p->size, sizeof p->size);
        d[0] = ix_fnv(d[0], &p->phase, offsetof(Dsv41IndexPlan, ends) - offsetof(Dsv41IndexPlan, phase));
        d[0] = ix_fnv(d[0], p->ends, rows * 4ull);
        d[0] = ix_fnv(d[0], p->prefix_ptr, (rows + 1) * 4ull);
        d[0] = ix_fnv(d[0], p->dest, app * 4ull);
        d[0] = ix_fnv(d[0], p->origin, app * 4ull);
        d[0] = ix_fnv(d[0], &p->score, sizeof p->score);
        d[0] = ix_fnv(d[0], p->select, sizeof p->select);
        d[1] = ix_fnv(d[1], p->scores, p->score_count * sizeof p->scores[0]);
        for (int l = 0; l < 3; l++) d[2] = ix_fnv(d[2], p->tasks[l], p->select_count[l] * sizeof p->tasks[l][0]);
        if (f < 2) {
            const Dsv41CompressionPlan *c = w->compression + f;
            d[3] = ix_fnv(d[3], c, 16);
            d[3] = ix_fnv(d[3], c->emit, c->n_emit * sizeof c->emit[0]);
            d[3] = ix_fnv(d[3], c->tails, c->n_tails * sizeof c->tails[0]);
            d[3] = ix_fnv(d[3], c->start, (c->n_runs + 1) * 4ull);
            d[3] = ix_fnv(d[3], c->prior, c->n_runs * 4ull);
            d[3] = ix_fnv(d[3], c->verify, c->n_runs * 4ull);
            d[3] = ix_fnv(d[3], c->after, c->start[c->n_runs] * 4ull);
            d[5] = ix_fnv(d[5], w->key_rot[f], app * sizeof w->key_rot[f][0]);
        }
    }
    d[4] = ix_fnv(d[4], w->q_rot, w->rows * sizeof w->q_rot[0]);
    for (int j = 0; j < 8; j++) {
        const Dsv41IndexProjections *v = w->proj + j;
        d[6] = ix_fnv(d[6], v, offsetof(Dsv41IndexProjections, queries));
        d[6] = ix_fnv(d[6], v->queries, (v->query_groups / 160u) * sizeof v->queries[0]);
        d[6] = ix_fnv(d[6], v->keys, v->key_groups * sizeof v->keys[0]);
    }
    d[7] = ix_fnv(d[7], w->score, sizeof w->score);
    for (int j = 0; j < 2; j++) d[7] = ix_fnv(d[7], w->other[j], w->plans[0].score_count * sizeof w->other[j][0]);
    d[7] = ix_fnv(d[7], &w->rows, 3 * sizeof w->rows);
}
static int ix_check_rank(Dsv41Engine *e, int r, const char **why) {   /* thread-safe per rank */
    static Dsv41Plan tmps[EN_RANKS];
    Dsv41Plan *tmp = &tmps[r];
    {
        uint64_t a[8], b[8];
        Dsv41Bind bc = e->bind[r];
        ix_digest(e->index_out[r], a);
        if (dsv41_index_expand_checked_template(&e->tmpl, tmp, &e->arena, &bc, e->index_in[r], e->index_out[r])) {
            *why = "index check: direct expansion failed"; return -12;
        }
        /* Match the direct reference to the rank's cached table. tc_check_rank
         * independently checked those IDs against a fresh page-table build. */
        if (ix_local_pids > 0 && e->tcache) for (int f = 0; f < 3; ++f) {
            Dsv41IndexPlan *z = &e->index_out[r]->plans[f];
            for (unsigned i = 0; i < z->select_count[2]; ++i) {
                Dsv41SelectTask *t = &z->tasks[2][i];
                if (t->pids) t->pids = ix_local_table(e->index_in[r], t->pids, f);
            }
        }
        ix_digest(e->index_out[r], b);
        for (int k = 0; k < 8; k++)
            if (a[k] != b[k]) {
                static const char *part[8] = {"plan head", "score records", "select tasks", "compression", "q_rot",
                                              "key_rot", "projections", "score args / other"};
                fprintf(stderr, "index check: rank %d %s differs (staged vs direct)\n", r, part[k]);
                *why = "index check: staged publish differs from the direct expansion"; return -12;
            }
    }
    return 0;
}

/* tile cache (Dsv41TileCache): mark the runs that own a slot region and rebuild their unstable tiles in
 * the stage; ix_publish copies the rebuilt ranges to every rank. Main thread, before the seed expansion. */
static int tc_fill(Dsv41Engine *e, const Dsv41IndexSetup *in, const char **why) {
    Dsv41TileCache *c = e->tcache;
    Dsv41IndexTile *host = e->index_stage->tiles;
    Dsv41IndexRun *runs = (Dsv41IndexRun *)(uintptr_t)in->runs;   /* the text step's run array, rebuilt every step */
    if (c->broken || c->pages != in->pages) {   /* tiles and checked_pages assume one capacity */
        memset(c->valid, 0, 2ull * c->slots * sizeof *c->valid); c->broken = 0; c->pages = in->pages;
    }
    c->nd = 0; c->steps++;
    for (unsigned i = 0; i < in->count; i++) {
        Dsv41IndexRun *r = runs + i;
        r->cache_r2 = r->cache_r1 = 0; r->checked_pages = 0;
        const uintptr_t pa = (uintptr_t)r->pids, ba = (uintptr_t)c->bt, row = (uintptr_t)c->stride * 4;
        if (pa < ba || (pa - ba) % row || (pa - ba) / row >= c->slots) continue;   /* not a slot table: packed */
        const uint32_t s = (uint32_t)((pa - ba) / row), end = r->first_position + r->rows;
        if (c->used_at[s] == c->steps) { c->dup_runs++; continue; }   /* second run of this slot: packed */
        c->used_at[s] = c->steps;
        if (c->seen[s] != c->gen[s]) { c->seen[s] = c->gen[s]; c->valid[2 * s] = c->valid[2 * s + 1] = 0; }
        /* pages under the stable ratio-1 tiles (4 pages each) were range-checked when those tiles were built
         * (same capacity) and are unchanged in this gen: the planner checks only the pages after them */
        const uint32_t s1 = c->valid[2 * s + 1], st1 = (r->first_position >> 6);
        r->checked_pages = 4 * (s1 < st1 ? s1 : st1);
        for (unsigned k = 0; k < 2; k++) {   /* k 0: ratio 2, k 1: ratio 1 */
            const uint32_t ratio = 2 - k, nk = end / ratio, need = (nk + 63) >> 6;
            const uint32_t off = c->base + s * (c->t1 + c->t2) + (k ? c->t2 : 0), cap = k ? c->t1 : c->t2;
            const uint32_t stable = (r->first_position / ratio) >> 6;   /* tiles of committed keys only */
            if (need > cap || r->n_pages > c->stride) { *why = "tile cache: run exceeds its slot region"; c->broken = 1; return -1; }
            uint32_t v = c->valid[2 * s + k];
            if (v > stable) v = stable;
            if (need > v) {
                const Dsv41IndexView view = {r->pids, r->n_pages, in->pages, nk, ratio};
                if (dsv41_index_tiles(&view, v, need - v, host + off + v, 0)) { *why = "tile cache: page id"; c->broken = 1; return -1; }
                c->d_off[c->nd] = off + v; c->d_n[c->nd++] = need - v; c->built += need - v;
            }
            c->valid[2 * s + k] = stable < need ? stable : need;
            if (k) r->cache_r1 = off + 1; else r->cache_r2 = off + 1;
        }
    }
    return 0;
}

/* DSV41_INDEX_CHECK with the cache: every cached run's list on rank r equals a fresh build (a stale tile from
 * a page-table change without a gen bump fails here) */
static int tc_check_rank(Dsv41Engine *e, int r, const char **why) {
    const Dsv41TileCache *c = e->tcache;
    const Dsv41IndexSetup *in = e->index_in[r];
    Dsv41IndexTile *tmp = malloc((size_t)(c->t1 > c->t2 ? c->t1 : c->t2) * sizeof *tmp);
    if (!tmp) { *why = "tile cache check: allocation"; return -12; }
    int rc = 0;
    for (unsigned i = 0; i < in->count && !rc; i++) {
        const Dsv41IndexRun *ru = in->runs + i;
        for (unsigned k = 0; k < 2 && !rc; k++) {
            const uint32_t cached = k ? ru->cache_r1 : ru->cache_r2;
            if (!cached) continue;
            const uint32_t ratio = 2 - k, nk = (ru->first_position + ru->rows) / ratio, need = (nk + 63) >> 6;
            const Dsv41IndexView view = {ru->pids, ru->n_pages, in->pages, nk, ratio};
            if (dsv41_index_tiles(&view, 0, need, tmp, 0) || memcmp(tmp, in->tiles + cached - 1, need * sizeof *tmp)) {
                fprintf(stderr, "index check: rank %d run %u ratio %u cached tiles differ from a fresh build\n", r, i, ratio);
                *why = "index check: stale cached tiles"; rc = -12;
            }
        }
    }
    free(tmp);
    return rc;
}

static int ix_check_on = -1;   /* DSV41_INDEX_CHECK, set by ix_fanout (main thread) before any worker reads it */
static int ix_fanout(Dsv41Engine *e, const char **why) {
    Dsv41IndexSetup in = *e->index_in[0];
    in.tiles = e->index_stage->tiles;
    Dsv41Plan *p = &e->plan[0];
    if (e->tcache && tc_fill(e, &in, why)) return -11;
    if (dsv41_index_expand_checked_template(&e->tmpl, p, &e->arena, e->bind, &in, &e->index_stage->seed)) {
        if (e->tcache) e->tcache->broken = 1;
        *why = "index seed"; return -11;
    }
    if (dsv41_plan_check(p, &e->arena, why)) { if (e->tcache) e->tcache->broken = 1; return -3; }
    if (ix_check_on < 0) { const char *c = getenv("DSV41_INDEX_CHECK"); ix_check_on = c && c[0] == '1'; }   /* main thread */
    if (ix_local_pids < 0) {
        const char *opt = getenv("DSV41_LOCAL_PIDS");
        ix_local_pids = opt && !strcmp(opt, "1");
    }
    e->ix_publish_pending = 1;   /* ix_publish_rank in each rank's kargs job (parallel with the pool) */
    return 0;
}

/* rank r's share of the staged index: its output, bind and plan copy; before rank r's kargs */
static int ix_publish_rank(Dsv41Engine *e, int r, const char **why) {
    const Dsv41Plan *p = &e->plan[0];
    if (ix_publish(e, r)) { if (e->tcache) e->tcache->broken = 1; *why = "index peer"; return -11; }
    if (r) memcpy(&e->plan[r], p, offsetof(Dsv41Plan, l) + p->n * sizeof p->l[0]);
    if (ix_check_on > 0 && e->tcache && tc_check_rank(e, r, why)) return -12;
    return ix_check_on > 0 ? ix_check_rank(e, r, why) : 0;
}
