// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Match scheduler_consts.inc. Link both builds to the same host KV pools.
#include <stdint.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t U;
typedef uint64_t Q;
typedef struct {
    Q id;
    U state, slot, prompt, done, seq, limit, generated, width;
    U tail, hits, pages, pending, start, flags;
    U *tokens;
    Q admit;
    U draft[8], committed, missed, pad[2];
} Request;
typedef struct {
    U rows, padded, nd, np, decode, prefill, lm, tiles, preempted, pad;
    Q *meta;
    U *descriptors, *offsets, *lengths;
    U slot[128], start[128], count[128];
} Batch;
typedef struct {
    Request *r;
    U *ft, *st;
    void *full, *swa, *tree;
    U slots, stride, budget, width;
} Config;
typedef struct {
    Config cfg;
    U active, waiting, finished, preemptions;
    Q stats[6];
} Scheduler;

_Static_assert(sizeof(Scheduler) == 128 && sizeof(Request) == 128, "scheduler ABI");
_Static_assert(sizeof(Batch) == 1608, "batch ABI");
extern U sched_h1, sched_mixed_cap;
extern void h1_env(char **);
extern void kv_pool_init(void *, U, void *);
extern U kv_pool_free_count(void *);
extern int sched_init(Scheduler *, const Config *);
extern int sched_submit_req(Scheduler *, Q, U *, U, U, U);
extern U sched_build_batch(Scheduler *, Batch *);
extern U old_sched_build_batch(Scheduler *, Batch *);
extern int sched_step_complete(Scheduler *, U, U, U);
extern int sched_preempt_req(Scheduler *, U);
extern void sched_reap_finished(Scheduler *, U);
extern void sched_cancel_req(Scheduler *, U) __attribute__((weak));

typedef struct {
    Scheduler s;
    Request r[64];
    Batch b;
    Q meta[4097];
    U tiles[577][4], offsets[65], lengths[64];
} State;
static State state, expected;
static Q full[8], swa[8], fa[8192], sa[8192];
static U ft[64*256], st[64*256], tok[8192];

static void init(U budget, U pages) {
    memset(&state, 0, sizeof state);
    kv_pool_init(full, pages, fa);
    kv_pool_init(swa, pages, sa);
    Config cfg = {state.r, ft, st, full, swa, NULL, 64, 256, budget, 8};
    assert(sched_init(&state.s, &cfg) == 0);
    state.b.meta = state.meta;
    state.b.descriptors = state.tiles[0];
    state.b.offsets = state.offsets;
    state.b.lengths = state.lengths;
    sched_h1 = 1;
    sched_mixed_cap = 1024;
}

static void submit(U slot, U n) {
    assert(sched_submit_req(&state.s, slot+1, tok, n, 128, 8) == (int)slot);
}

static U build(void) {
    Batch *b = &state.b;
    U rows = sched_build_batch(&state.s, b);
    assert(rows <= 4096 && b->rows == rows && b->tiles <= 576);
    assert(state.offsets[b->nd+b->np] == rows);
    Q seen = 0;
    U t = 0, m = 0;
    for (U j = 0; j < b->nd+b->np; ++j) {
        U slot = b->slot[j], n = b->count[j];
        assert(slot < 64 && !(seen >> slot & 1));
        seen |= 1ULL << slot;
        Request *r = &state.r[slot];
        assert(n && n == r->pending && b->start[j] == m && state.offsets[j] == m);
        assert(state.lengths[j] == r->seq+n && r->state == (j < b->nd ? 3U : 2U));
        for (U p = 0; p < n; ++p) {
            assert(state.meta[m+p] == ((Q)slot << 32) + r->seq+p);
            if (!(p%8)) {
                U *d = state.tiles[t++];
                assert(d[0] == m+p && d[1] == r->seq+p && d[2] == slot);
                assert(d[3] == (n-p < 8 ? n-p : 8));
            }
        }
        m += n;
    }
    assert(t == b->tiles && m == rows);
    return rows;
}

static void finish(void) {
    for (U j = 0; j < state.b.nd + state.b.np; ++j)
        assert(sched_step_complete(&state.s, state.b.slot[j], 1, 0) >= 2);
}

static void replace_short(void) {
    assert(sched_step_complete(&state.s, 0, 0, 1) == 4);
    sched_reap_finished(&state.s, 0);
    submit(0, 32);
}

static void priority(void) {
    init(64, 8192);
    submit(0, 256); submit(1, 256); submit(2, 11); submit(3, 13);
    assert(build() == 64);
    assert(state.b.slot[0] == 2 && state.b.slot[1] == 3 && state.b.slot[2] == 0);
    assert(state.r[1].missed == 1);
    finish();
    assert(!sched_preempt_req(&state.s, 0));
    assert(!state.r[0].done && state.r[0].state == 1);
    if (sched_cancel_req) {
        sched_cancel_req(&state.s, 0);
        sched_cancel_req(&state.s, 1);
        sched_reap_finished(&state.s, 0);
        sched_reap_finished(&state.s, 1);
        submit(0, 12); submit(1, 4);
        assert(build() == 32 && state.b.slot[2] == 1 && !state.r[1].missed);
    } else {
        assert(build() == 64 && state.b.slot[2] == 0);
    }
    init(64, 2);
    submit(0, 80); submit(1, 50);
    assert(build() == 32 && state.b.np == 1 && state.b.slot[0] == 1);
    finish();
    assert(build() == 0);
    assert(!sched_preempt_req(&state.s, 1) && kv_pool_free_count(full) == 2);
    assert(build() == 32);
}

static void starvation(void) {
    init(32, 8192);
    submit(0, 32);
    for (U i = 1; i < 64; ++i) submit(i, 96);
    U seen[64] = {0};
    for (U j = 0; j < 67; ++j) {
        assert(build() == 32);
        U i = state.b.slot[0];
        ++seen[i];
        if (j < 4) assert(!i);
        finish();
        if (!i) replace_short();
    }
    for (U i = 1; i < 64; ++i) assert(seen[i] == 1);
    init(32, 8192);
    submit(0, 32); submit(1, 1024);
    for (U j = 0; state.r[1].state != 3; ++j) {
        assert(j < 160 && build() == 32);
        finish();
        if (state.r[0].state == 3) replace_short();
        assert(state.r[1].missed <= 4);
    }
    assert(state.r[1].done == 1024);
}

static void paired(void) {
    // Pre-populated requests test admission-independent ordering and metadata.
    srand(42);
    for (U j = 0; j < 4000; ++j) {
        U n = j < 2000 ? 1 : 1+rand()%12, d = rand()%7;
        Request input[64] = {0};
        for (U i = 0; i < n+d; ++i) {
            U x;
            do { x = rand()%64; } while (input[x].state);
            U h = rand()%2000;
            input[x] = (Request){.slot=x, .state=i<d ? 3 : 2, .prompt=h+1+rand()%2000,
                                 .seq=h, .done=h, .pages=256, .width=1+rand()%8};
        }
        for (U mode = 0; mode < (n == 1 ? 3U : 2U); ++mode) {
            init(4096, 8);
            state.s.active = n+d;
            memcpy(state.r, input, sizeof input);
            sched_h1 = mode == 2;
            if (!mode) {
                old_sched_build_batch(&state.s, &state.b);
                expected = state;
            } else {
                build();
                assert(!memcmp(&state, &expected, sizeof state));
            }
        }
    }
}

int main(int argc, char **argv) {
    assert(!sched_h1 && sched_mixed_cap == 1024);
    h1_env(argv+1);
    if (argc > 1) return 10*sched_h1 + sched_mixed_cap/256;
    priority();
    starvation();
    paired();
    for (U cap = 256; cap <= 1024; cap *= 2) {
        init(4096, 8192);
        submit(0, 32);
        assert(build() == 32);
        finish();
        sched_mixed_cap = cap;
        submit(1, 3500);
        assert(build() == cap && state.b.decode == 8 && state.b.prefill == cap-8);
    }
    return 0;
}
