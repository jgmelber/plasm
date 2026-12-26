// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Run one deterministic token stream with optional scheduler preemption.
// Generated token i is 1000 + prompt_len + i. Replay predictions deliberately
// disagree, so re-emitting or overwriting an earlier token is observable.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t U;
typedef uint64_t L;
extern void kv_pool_init(void *, U, void *);
extern void radix_init(void *, U, U, void *, void *, void *);
extern U radix_evict_lru(void *, U, U);
extern int sched_init(void *, void *);
extern int sched_submit_req(void *, L, U *, U, U, U);
extern U sched_build_batch(void *, void *);
extern int sched_preempt_req(void *, U);
extern void serve_step(void);

extern L sv_cb_sched[], sv_cb_batch[], sv_cb_df_base_pos[], sv_cb_df_ctx_meta[];
extern L g_dflash2_dir;
extern U sv_cb_sched_reqs[], sv_cb_req_st[], sv_conns[], sv_cb_preds[], sv_cb_tok_ids[];
extern U sv_cb_df_ctx_idx[], sv_cb_df_cur_toks[], sv_cb_lm_rows[];
extern U seen[], n_seen, headers, clock_reads, n_lm, n_ctx, n_draft, donor_skip;

enum { PAGES = 512, STRIDE = 64, OUTPUT = 17 };
static L full[64], swa[64], tree[64], arena[65536], fa[PAGES], sa[PAGES];
static L meta[4096], tiles[1152];
static U bt[STRIDE], sw[STRIDE], tok[STRIDE * 16];

// Indices into the host ABI records, in units of uint32_t.
enum { STATE = 2, PROMPT = 4, PREFILLED = 5, SEQ = 6, GENERATED = 8,
       HIT_PAGES = 11, DRAFT = 20 };
enum { EMITTED = 1, CURRENT = 3, SKIP = 5, FIRST_NS = 6 };
enum { STREAM = 6, LIMIT = 8 };

int main(int argc, char **argv) {
    assert(argc == 6);
    U n = atoi(argv[1]), stop = atoi(argv[2]), draft = atoi(argv[3]), evict = atoi(argv[4]);
    U *req = sv_cb_sched_reqs, *state = sv_cb_req_st;
    g_dflash2_dir = draft;
    sv_conns[STREAM] = 1;
    sv_conns[LIMIT] = OUTPUT;
    kv_pool_init(full, PAGES, fa);
    kv_pool_init(swa, PAGES, sa);
    radix_init(tree, 1024, 2048, arena, full, swa);
    struct {
        void *r, *f, *s, *fp, *sp, *tree;
        U slots, stride, budget, width;
    } cfg = {req, bt, sw, full, swa, tree, 1, STRIDE, 16, draft ? 8 : 1};
    assert(sched_init(sv_cb_sched, &cfg) == 0);
    sv_cb_batch[5] = (L)meta;
    sv_cb_batch[6] = (L)tiles;
    for (U i = 0; i < n; i++) tok[i] = 1000 + i;
    assert(sched_submit_req(sv_cb_sched, 1, tok, n, OUTPUT, cfg.width) == 0);

    int control = !strcmp(argv[5], "control");
    int first = !strcmp(argv[5], "first");
    int twice = !strcmp(argv[5], "twice");
    int pauses = 0;
    for (U step = 0; step < 80 && n_seen < OUTPUT; step++) {
        int initial_pause = first ? step == 1 : n_seen == stop;
        int interrupt_replay = twice && pauses == 1 && req[STATE] == 2;
        if (!control && ((!pauses && initial_pause) || interrupt_replay)) {
            U generated = stop ? stop - 1 : 0;
            assert(n_seen == stop && req[GENERATED] == generated);
            if (first || interrupt_replay) assert(req[PREFILLED] == 16);
            assert(sched_preempt_req(sv_cb_sched, 0) == 0);
            assert(req[GENERATED] == generated && req[PROMPT] == n);
            if (stop) assert(tok[n + generated] == 1000 + n + generated);
            // Force the first replay to span more than one chunk.
            if (evict || (twice && !pauses)) radix_evict_lru(tree, PAGES, PAGES);
            pauses++;
        }
        U m = sched_build_batch(sv_cb_sched, sv_cb_batch);
        assert(m && m <= 16);
        int prefill = req[STATE] == 2;
        U start = prefill ? req[PREFILLED] : req[SEQ];
        U final = n + req[GENERATED];
        U before = n_seen;
        U hit = req[HIT_PAGES] * 16;
        U take = m;
        if (!prefill) {
            if (stop > before && take > stop - before) take = stop - before;
            if (take > OUTPUT - before) take = OUTPUT - before;
            for (U i = 0; i < m; i++) req[DRAFT + i] = 1000 + start + i;
            if (take < m) req[DRAFT + take] = 99999;
        }
        for (U i = 0; i < m; i++) {
            sv_cb_preds[i] = prefill && before ? 88888 : 1001 + start + i;
        }
        serve_step();
        if (prefill) {
            assert(start + m <= final);
            assert(n_lm == (!before && start + m == final));
            if (n_lm) assert(sv_cb_lm_rows[0] == m - 1);
            assert(n_seen == before + (!before && n_lm));
        } else {
            assert(n_lm == m && n_seen == before + take);
        }
        assert(headers == 1 && state[EMITTED] == n_seen);
        assert(state[SKIP] == 0);
        if (n_seen) {
            assert(clock_reads == 1 && state[FIRST_NS] == 101);
            assert(state[CURRENT] == 999 + n + n_seen);
        }
        U count = prefill ? m : take;
        assert(n_ctx == (draft ? count : 0));
        for (U i = 0; i < count; i++) {
            assert(sv_cb_tok_ids[i] == 1000 + start + i);
            if (draft) {
                assert(sv_cb_df_ctx_idx[i] == i);
                assert(sv_cb_df_ctx_meta[i] == start + i);
            }
        }
        assert(n_draft == (draft && req[STATE] == 3));
        if (n_draft) {
            assert(donor_skip == hit);
            assert(sv_cb_df_cur_toks[0] == state[CURRENT]);
            assert(sv_cb_df_base_pos[0] == (((L)hit << 32) | req[SEQ]));
        }
        for (U i = 0; i < n + n_seen; i++) assert(tok[i] == 1000 + i);
    }
    assert(pauses == (control ? 0 : 1 + twice));
    assert(n_seen == OUTPUT && req[STATE] == 4);
    for (U i = 0; i < n_seen; i++) {
        assert(seen[i] == 1000 + n + i);
        printf("%u\n", seen[i]);
    }
    return 0;
}
