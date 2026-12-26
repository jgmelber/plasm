// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Force three empty batches with an owned waiting or half-prefilled request.
// A release of independent pool pressure must not revive the detached slot.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint32_t U;
typedef uint64_t L;
extern void kv_pool_init(void *, U, void *);
extern U kv_pool_alloc(void *);
extern void kv_pool_release(void *, U);
extern U kv_pool_free_count(void *);
extern int sched_init(void *, void *);
extern int sched_submit_req(void *, L, U *, U, U, U);
extern U sched_build_batch(void *, void *);
extern int sched_step_complete(void *, U, U, U);
extern void watchdog(void);
extern void mirror_stall(void);
extern int sched_preempt_req(void *, U);
extern L sv_cb_sched[];
extern U closed, sv_cb_req_st[];

int main(int argc, char **argv) {
    assert(argc == 3);
    U mode = atoi(argv[1]), mirror = atoi(argv[2]);
    U partial = mode != 0;
    static L fp[64], sp[64], f[4], s[4], batch[512], meta[4096], tiles[1152];
    static U req[32], bt[8], sw[8], tokens[96];
    kv_pool_init(fp, 2, f);
    kv_pool_init(sp, 2, s);
    struct {
        void *r, *f, *s, *fp, *sp, *tree;
        U slots, stride, budget, width;
    } cfg = {req, bt, sw, fp, sp, NULL, 1, 8, 16, 1};
    assert(!sched_init(sv_cb_sched, &cfg));
    batch[5] = (L)meta;
    batch[6] = (L)tiles;
    U held = kv_pool_alloc(fp);
    assert(held < 2);
    U extra = partial ? 0 : kv_pool_alloc(fp);
    assert(sched_submit_req(sv_cb_sched, 1, tokens, mode == 3 ? 16 : 32, 8, 1) == 0);
    if (partial) {
        assert(sched_build_batch(sv_cb_sched, batch) == 16);
        assert(sched_step_complete(sv_cb_sched, 0, 16, 0) == (mode == 3 ? 3 : 2));
        if (mode == 2) {
            assert(sched_preempt_req(sv_cb_sched, 0) == 0);
            extra = kv_pool_alloc(fp);
            assert(extra < 2);
        }
    }
    for (int i = 0; i < (mirror ? 1 : 3); i++) assert(!sched_build_batch(sv_cb_sched, batch));
    assert(req[2] == (mode == 3 ? 3 : mode == 1 ? 2 : 1));
    if (mirror) {
        mirror_stall();
    } else {
        watchdog();
        assert(closed == 1 && sv_cb_req_st[0] == UINT32_MAX);
    }
    kv_pool_release(fp, held);
    if (!partial || mode == 2) kv_pool_release(fp, extra);
    U state = req[2], rows = sched_build_batch(sv_cb_sched, batch);
    fprintf(stderr, "mode=%u state_after_reap=%u detached_rows=%u owner=%d\n",
            mode, state, rows, (int)sv_cb_req_st[0]);
    assert(rows == 0 && state == 0);
    assert(kv_pool_free_count(fp) == 2 && kv_pool_free_count(sp) == 2);
    assert(sv_cb_sched[8] == 0); // n_active and n_waiting
    assert(sched_submit_req(sv_cb_sched, 2, tokens, 8, 8, 1) == 0);
    assert(sched_build_batch(sv_cb_sched, batch) == 8);
    assert(sched_step_complete(sv_cb_sched, 0, 8, 1) == 4);
}
