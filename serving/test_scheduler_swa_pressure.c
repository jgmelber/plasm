/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU regression for pinned SWA ancestors. Assemble scheduler.asm with
 * KV_SWA_WINDOW_DEFAULT=128 and KV_SWA_MAX_PAGES_DEFAULT=8.
 * Two prefix hits share a path. Their live windows do not overlap.
 * There is one spare page and no unpinned cache entry. The scheduler
 * must reclaim seven obsolete SWA pages to grant the first 128 rows.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

enum { FULL=96, SWA=33, PATH=32, STRIDE=48, NODES=128, BUDGET=128 };
typedef uint32_t U;
typedef uint64_t Q;
extern void kv_pool_init(void *, U, void *);
extern U kv_pool_alloc(void *);
extern int kv_pool_release(void *, U);
extern U kv_pool_free_count(void *);
extern int radix_init(void *, U, U, void *, void *, void *);
extern int radix_insert(void *, const U *, U, const U *, const U *);
extern U radix_evict_lru(void *, U, U);
extern int sched_init(void *, const void *);
extern int sched_submit_req(void *, Q, const U *, U, U, U);
extern U sched_build_batch(void *, void *);
extern int sched_step_complete(void *, U, U, U);
extern void sched_reap_finished(void *, U);
extern U sched_swa_pressure, sched_fast_radix;

static Q full[16], swa[16], tree[64], sched[64], batch[1024];
static Q meta[BUDGET*4], tiles[4096], offsets[1024], lens[1024];
static U req[2][32], bf[2][STRIDE], bs[2][STRIDE], tokens[STRIDE*16];
static U f[PATH], w[PATH];
static unsigned char fa[(FULL+64)*6], sa[(SWA+64)*6], arena[NODES*164+64];

static void check_window(U slot, U hit) {
    for (U i = 0; i < hit; ++i) {
        assert(bf[slot][i] == f[i]);
        assert(bs[slot][i] == (i + 8 < hit ? UINT32_MAX : w[i]));
    }
}

int main(void) {
    kv_pool_init(full, FULL, fa);
    kv_pool_init(swa, SWA, sa);
    assert(radix_init(tree, NODES, 2*NODES, arena, full, swa) == 0);
    const Q cfg[] = {(Q)req, (Q)bf, (Q)bs, (Q)full, (Q)swa, (Q)tree,
                     ((Q)STRIDE << 32) | 2, ((Q)6 << 32) | BUDGET};
    assert(sched_init(sched, cfg) == 0);
    sched_fast_radix = sched_swa_pressure = 1;
    batch[5] = (Q)meta;
    batch[6] = (Q)tiles;
    batch[7] = (Q)offsets;
    batch[8] = (Q)lens;

    for (U i = 0; i < STRIDE*16; ++i) tokens[i] = 100+i;
    for (U i = 0; i < PATH; ++i) {
        f[i] = kv_pool_alloc(full);
        w[i] = kv_pool_alloc(swa);
    }
    assert(radix_insert(tree, tokens, PATH*16, f, w) >= 0);
    for (U i = 0; i < PATH; ++i) {
        kv_pool_release(full, f[i]);
        /* Simulate an independent restore plan holding the first 4 pages. */
        if (i >= 4) kv_pool_release(swa, w[i]);
    }
    assert(kv_pool_free_count(swa) == 1);
    assert(sched_submit_req(sched, 1, tokens, PATH*16+BUDGET, 4, 6) == 0);
    assert(sched_submit_req(sched, 2, tokens, 16*16+1, 4, 6) == 1);
    assert(sched_build_batch(sched, batch) == BUDGET);
    check_window(0, PATH);
    check_window(1, 16);
    for (U i = PATH; i < PATH+8; ++i) {
        assert(bs[0][i] < SWA);
        for (U j = 0; j < PATH; ++j)
            if (j < 4 || (j >= 8 && j < 16) || j >= 24) assert(bs[0][i] != w[j]);
        for (U j = PATH; j < i; ++j) assert(bs[0][i] != bs[0][j]);
    }
    /* End both prompts with EOS, then demand the entire pool back. */
    assert(sched_step_complete(sched, 0, BUDGET, 1) == 4);
    sched_reap_finished(sched, 0);
    assert(sched_build_batch(sched, batch) == 1);
    check_window(1, 16);
    assert(sched_step_complete(sched, 1, 1, 1) == 4);
    sched_reap_finished(sched, 1);
    for (U i = 0; i < 4; ++i) kv_pool_release(swa, w[i]);
    radix_evict_lru(tree, FULL, SWA);
    assert(kv_pool_free_count(full) == FULL);
    assert(kv_pool_free_count(swa) == SWA);
    puts("SWA_PRESSURE_OK");
    return 0;
}
