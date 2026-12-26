# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only equivalence tests for cursor-resumed RadixAttention commits and SWA advance.

Builds the live x86-64 serving assembly (scheduler.asm, radix_tree.asm, paged_kv.asm)
and compares it head-to-head against the baseline full-walk path (radix_insert and
unshifted kv_hybrid_evict_swa_window) via objcopy symbol prefixing.

Verifies:
  1. Zero-libc ABI hygiene and existing test_serving_phase1 suite (default and MS_SPX_TP4).
  2. Direct radix_insert vs radix_insert_resume equivalence on lookup, commit, fork,
     pin/unpin, and LRU eviction.
  3. Multi-seed differential scheduler fuzzing (speculative rollback, SWA eviction,
     preemption, re-admission, node exhaustion, shared-prefix forks, 32-bit eviction
     counter wraparound, and radix_match_prefix lookups).
  4. Targeted cursor edge case: forking a cached leaf into a branch, evicting the
     entire tree, recycling the exact cached node ID into an unrelated sequence, and
     resuming safely via epoch invalidation.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

SERVING_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVING_DIR.parent

NASM_BASE_FLAGS = [
    "-f",
    "elf64",
    "-Wall",
    "-Werror",
    "-w-unknown-warning",
    "-w-reloc-rel",
    "-w-reloc-abs",
    f"-I{REPO_ROOT / 'toolchain/isa'}/",
    f"-I{REPO_ROOT / 'tools/prof'}/",
    f"-I{SERVING_DIR}/",
]

ALLOWED_EXT_PREFIXES = ("kv_", "radix_", "sched_", "plasm_")

ABI_HEADER_C = r"""
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_PAGE_SIZE              16u
#define KV_SWA_WINDOW_DEFAULT     2048u
#define RADIX_NULL                0xFFFFFFFFu
#define RADIX_NODE_VALID          1u

typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages;
    uint32_t  free_top;
    uint32_t  alloc_count;
    uint32_t  _pad;
} KvPool;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx;
    uint32_t pid_full;
    uint32_t pid_swa;
    uint32_t ref_cnt;
    uint32_t child_cnt;
    uint32_t tok_arena_off;
    uint32_t lru_full_prev;
    uint32_t lru_full_next;
    uint32_t lru_swa_prev;
    uint32_t lru_swa_next;
    uint64_t last_access_step;
    uint32_t flags;
    uint32_t _pad;
} RadixNode;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx;
    uint32_t node_idx;
} RadixHashSlot;

typedef struct {
    RadixNode     *nodes;
    RadixHashSlot *hash_tbl;
    uint32_t      *tok_arena;
    uint32_t      *node_free_stack;
    KvPool        *full_pool;
    KvPool        *swa_pool;
    uint32_t       max_nodes;
    uint32_t       hash_cap;
    uint32_t       hash_mask;
    uint32_t       node_free_top;
    uint32_t       live_nodes;
    uint32_t       lru_head;
    uint32_t       lru_tail;
    uint32_t       lru_count;
    uint64_t       access_step;
    uint32_t       hash_tombstones;
    uint32_t       hash_entries;
    uint64_t       stat_hits;
    uint64_t       stat_lookups;
    uint64_t       stat_evictions;
    uint64_t       _pad;
} RadixTree;

typedef struct {
    uint64_t        req_id;
    uint32_t        state;
    uint32_t        slot_idx;
    uint32_t        prompt_len;
    uint32_t        prefill_done;
    uint32_t        seq_len;
    uint32_t        max_new_toks;
    uint32_t        gen_toks;
    uint32_t        draft_b;
    uint32_t        radix_tail_node;
    uint32_t        radix_hit_pages;
    uint32_t        n_pages_alloc;
    uint32_t        pending_toks;
    uint32_t        last_tok_start;
    uint32_t        flags;
    const uint32_t *tok_buf_ptr;
    uint64_t        admit_step;
    uint32_t        draft_toks[8];
    uint32_t        committed_pages;
    uint32_t        _pad;
    uint32_t        radix_cursor_tail;
    uint32_t        radix_cursor_epoch;
} SchedReq;

typedef struct {
    SchedReq  *reqs;
    uint32_t  *bt_full;
    uint32_t  *bt_swa;
    KvPool    *full_pool;
    KvPool    *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs;
    uint32_t   max_pages_req;
    uint32_t   token_budget;
    uint32_t   default_draft_b;
    uint32_t   n_active;
    uint32_t   n_waiting;
    uint32_t   n_finished_total;
    uint32_t   n_preemptions;
    uint64_t   step_counter;
    uint64_t   stat_radix_hits;
    uint64_t   stat_prefill_toks;
    uint64_t   stat_decode_toks;
    uint64_t   stat_swa_evicted;
    uint64_t   stat_radix_commits;
} Scheduler;

typedef struct {
    uint32_t  hdr[10];
    uint64_t *tok_meta_ptr;
    uint32_t *attn_tiles_ptr;
    uint32_t *q_offsets_ptr;
    uint32_t *seq_lens_ptr;
    uint32_t  req_slots[128];
    uint32_t  req_tok_start[128];
    uint32_t  req_tok_count[128];
} SchedBatch;

_Static_assert(sizeof(KvPool) == 32, "KvPool size");
_Static_assert(sizeof(RadixNode) == 64, "RadixNode size");
_Static_assert(sizeof(RadixHashSlot) == 16, "RadixHashSlot size");
_Static_assert(sizeof(RadixTree) == 128, "RadixTree size");
_Static_assert(sizeof(SchedReq) == 128, "SchedReq size");
_Static_assert(offsetof(SchedReq, radix_cursor_tail) == 120, "cursor_tail offset");
_Static_assert(offsetof(SchedReq, radix_cursor_epoch) == 124, "cursor_epoch offset");
_Static_assert(sizeof(Scheduler) == 128, "Scheduler size");

#define DECL_API(p) \
    extern void     p##kv_pool_init(KvPool *, uint32_t, void *); \
    extern int32_t  p##kv_pool_alloc(KvPool *); \
    extern int32_t  p##radix_init(RadixTree *, uint32_t, uint32_t, void *, KvPool *, KvPool *); \
    extern uint32_t p##radix_match_prefix(RadixTree *, const uint32_t *, uint32_t, uint32_t *, uint32_t *, uint32_t *); \
    extern int32_t  p##radix_insert(RadixTree *, const uint32_t *, uint32_t, const uint32_t *, const uint32_t *); \
    extern void     p##radix_pin_path(RadixTree *, uint32_t); \
    extern void     p##radix_unpin_path(RadixTree *, uint32_t); \
    extern uint32_t p##radix_evict_lru(RadixTree *, uint32_t, uint32_t); \
    extern int32_t  p##sched_init(Scheduler *, const Scheduler *); \
    extern int32_t  p##sched_submit_req(Scheduler *, uint64_t, const uint32_t *, uint32_t, uint32_t, uint32_t); \
    extern uint32_t p##sched_build_batch(Scheduler *, SchedBatch *); \
    extern int32_t  p##sched_step_complete(Scheduler *, uint32_t, uint32_t, uint32_t); \
    extern void     p##sched_reap_finished(Scheduler *, uint32_t); \
    extern int32_t  p##sched_preempt_req(Scheduler *, uint32_t);

DECL_API()
DECL_API(old_)

extern int32_t radix_insert_resume(
    RadixTree *tree,
    const uint32_t *tokens,
    uint32_t n_tokens,
    const uint32_t *full_pages,
    const uint32_t *swa_pages,
    uint64_t cursor);
"""

DIFF_HARNESS_C = (
    ABI_HEADER_C
    + r"""
enum { N = 5, P = 264, A = 1800, H = 4096 };

typedef struct {
    Scheduler  h;
    SchedReq   r[N];
    uint32_t   ft[N * P];
    uint32_t   st[N * P];
    KvPool     fp;
    KvPool     sp;
    RadixTree  t;
    uint64_t   fa[A];
    uint64_t   sa[A];
    uint64_t   ra[(132 * A + H * 16) / 8];
    SchedBatch b;
    uint64_t   meta[4096];
    uint32_t   tiles[4096];
    uint32_t   q[N + 4];
    uint32_t   seq[N + 4];
} Run;

static Run ref_run, opt_run;
static uint32_t toks[400][P * 16];
static uint32_t rng_state = 773;
static uint64_t expanded_stamps[A];
static uint32_t match_full_a[P], match_swa_a[P], match_full_b[P], match_swa_b[P];

static uint32_t
next_rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void
init_run(Run *w, uint32_t cap, uint32_t budget, int use_old)
{
    memset(w, 0, sizeof *w);
    if (use_old) {
        old_kv_pool_init(&w->fp, A, w->fa);
        old_kv_pool_init(&w->sp, A, w->sa);
        assert(old_radix_init(&w->t, cap, H, w->ra, &w->fp, &w->sp) == 0);
        Scheduler cfg = {
            .reqs = w->r,
            .bt_full = w->ft,
            .bt_swa = w->st,
            .full_pool = &w->fp,
            .swa_pool = &w->sp,
            .radix = &w->t,
            .max_reqs = N,
            .max_pages_req = P,
            .token_budget = budget,
            .default_draft_b = 8,
        };
        assert(old_sched_init(&w->h, &cfg) == 0);
    } else {
        kv_pool_init(&w->fp, A, w->fa);
        kv_pool_init(&w->sp, A, w->sa);
        assert(radix_init(&w->t, cap, H, w->ra, &w->fp, &w->sp) == 0);
        Scheduler cfg = {
            .reqs = w->r,
            .bt_full = w->ft,
            .bt_swa = w->st,
            .full_pool = &w->fp,
            .swa_pool = &w->sp,
            .radix = &w->t,
            .max_reqs = N,
            .max_pages_req = P,
            .token_budget = budget,
            .default_draft_b = 8,
        };
        assert(sched_init(&w->h, &cfg) == 0);
    }
    w->b.tok_meta_ptr = w->meta;
    w->b.attn_tiles_ptr = w->tiles;
    w->b.q_offsets_ptr = w->q;
    w->b.seq_lens_ptr = w->seq;
}

static uint32_t g_checks, g_ops, g_submits, g_lazy, g_ev, g_preempt, g_done;
static uint32_t g_steps, g_pressure, g_wraps, g_lookups;

#define EQ_FIELD(v) assert(memcmp(&ref_run.v, &opt_run.v, sizeof ref_run.v) == 0)

static void
assert_tree_equivalent(const RadixTree *ta, const RadixTree *tb, int allow_lazy)
{
    assert(memcmp(&ta->max_nodes, &tb->max_nodes, 80) == 0);
    uint32_t n = ta->max_nodes;
    assert(memcmp(ta->hash_tbl, tb->hash_tbl, (size_t)ta->hash_cap * 16u) == 0);
    assert(memcmp(ta->tok_arena, tb->tok_arena, (size_t)n * 64u) == 0);
    assert(memcmp(ta->node_free_stack, tb->node_free_stack, (size_t)n * 4u) == 0);

    for (uint32_t i = 0; i < n; i++) {
        RadixNode x = ta->nodes[i];
        RadixNode y = tb->nodes[i];
        expanded_stamps[i] = y.last_access_step;
        if (x.last_access_step != y.last_access_step) {
            assert(allow_lazy && y.child_cnt != 0 && (y.flags & RADIX_NODE_VALID));
            g_lazy++;
        }
        y.last_access_step = x.last_access_step;
        assert(memcmp(&x, &y, sizeof x) == 0);
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tb->nodes[i].flags & RADIX_NODE_VALID) {
            uint32_t j = tb->nodes[i].parent_idx;
            while (j != RADIX_NULL && expanded_stamps[j] < expanded_stamps[i]) {
                expanded_stamps[j] = expanded_stamps[i];
                j = tb->nodes[j].parent_idx;
            }
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        assert(ta->nodes[i].last_access_step == expanded_stamps[i]);
    }
}

static void
assert_same(void)
{
    g_checks++;
    assert(memcmp(&ref_run.h.max_reqs, &opt_run.h.max_reqs, 80) == 0);
    EQ_FIELD(ft);
    EQ_FIELD(st);
    EQ_FIELD(fa);
    EQ_FIELD(sa);
    assert(memcmp(&ref_run.fp.num_pages, &opt_run.fp.num_pages, 16) == 0);
    assert(memcmp(&ref_run.sp.num_pages, &opt_run.sp.num_pages, 16) == 0);
    for (uint32_t i = 0; i < N; i++) {
        assert(memcmp(&ref_run.r[i], &opt_run.r[i], 120) == 0);
    }
    assert_tree_equivalent(&ref_run.t, &opt_run.t, 1);
}

static void
assert_lookup_same(const uint32_t *seq, uint32_t n_toks)
{
    uint32_t tail_a = RADIX_NULL, tail_b = RADIX_NULL;
    uint32_t ha = old_radix_match_prefix(
        &ref_run.t, seq, n_toks, match_full_a, match_swa_a, &tail_a);
    uint32_t hb = radix_match_prefix(
        &opt_run.t, seq, n_toks, match_full_b, match_swa_b, &tail_b);
    assert(ha == hb && tail_a == tail_b);
    if (ha > 0) {
        assert(memcmp(match_full_a, match_full_b, (size_t)ha * sizeof(uint32_t)) == 0);
        assert(memcmp(match_swa_a, match_swa_b, (size_t)ha * sizeof(uint32_t)) == 0);
    }
    g_lookups++;
}

static void
evict_both(uint32_t extra)
{
    uint32_t f = ref_run.fp.free_top + extra;
    uint32_t s = ref_run.sp.free_top;
    uint32_t ea = old_radix_evict_lru(&ref_run.t, f, s);
    uint32_t eb = radix_evict_lru(&opt_run.t, f, s);
    assert(ea == eb);
    g_ev += ea;
    assert_same();
}

static void
run_fuzz_case(uint32_t cap, uint32_t budget, uint32_t nr, int wrap_epoch)
{
    init_run(&ref_run, cap, budget, 1);
    init_run(&opt_run, cap, budget, 0);
    if (wrap_epoch) {
        ref_run.t.stat_evictions = opt_run.t.stat_evictions = (uint64_t)UINT32_MAX - 2ULL;
        g_wraps++;
    }
    uint32_t id = 0, finished = 0;
    for (uint32_t it = 0; finished < nr; it++) {
        assert(it < 100000);
        while (id < nr && ref_run.h.n_active + ref_run.h.n_waiting < N) {
            uint32_t len = 1 + next_rnd() % 3290;
            uint32_t gen = 16 + next_rnd() % 432;
            uint32_t dr = 1 + next_rnd() % 8;
            if (id % 8 == 0) {
                len = 3076;
            }
            uint32_t *z = toks[id];
            uint32_t fork = id ? ((id % 8 == 1) ? 3000 : next_rnd() % 2450) : 0;
            for (uint32_t i = 0; i < P * 16; i++) {
                z[i] = i < fork ? toks[id - 1][i] : next_rnd() % 131072;
            }
            int32_t x = old_sched_submit_req(&ref_run.h, id + 1, z, len, gen, dr);
            int32_t y = sched_submit_req(&opt_run.h, id + 1, z, len, gen, dr);
            assert(x == y && x >= 0);
            id++;
            g_submits++;
            if (next_rnd() % 3 == 0) {
                break;
            }
        }
        if (next_rnd() % 17 == 0) {
            evict_both(1 + next_rnd() % 6);
        }
        uint32_t m = old_sched_build_batch(&ref_run.h, &ref_run.b);
        assert(m == sched_build_batch(&opt_run.h, &opt_run.b));
        EQ_FIELD(b.hdr);
        EQ_FIELD(meta);
        EQ_FIELD(tiles);
        EQ_FIELD(q);
        EQ_FIELD(seq);
        g_steps++;
        for (uint32_t i = 0; i < N; i++) {
            if (ref_run.r[i].pending_toks) {
                uint32_t k = next_rnd() % 9;
                uint32_t end = (next_rnd() % 120 == 0);
                if (next_rnd() % 71 == 0) {
                    evict_both(1);
                }
                int32_t x = old_sched_step_complete(&ref_run.h, i, k, end);
                int32_t y = sched_step_complete(&opt_run.h, i, k, end);
                assert(x == y);
                g_ops++;
                if (x == 4) {
                    g_done++;
                    finished++;
                    assert_same();
                    old_sched_reap_finished(&ref_run.h, i);
                    sched_reap_finished(&opt_run.h, i);
                }
                if (g_ops % 13 == 0) {
                    assert_same();
                    if (id > 0) {
                        uint32_t probe = next_rnd() % id;
                        assert_lookup_same(toks[probe], 16 + next_rnd() % 3072);
                    }
                }
            }
        }
        if (next_rnd() % 49 == 0) {
            uint32_t i = next_rnd() % N;
            if (ref_run.r[i].state == 2 || ref_run.r[i].state == 3) {
                assert(old_sched_preempt_req(&ref_run.h, i) == 0);
                assert(sched_preempt_req(&opt_run.h, i) == 0);
                g_preempt++;
                assert_same();
            }
        }
        if (ref_run.t.node_free_top == 0 && next_rnd() % 13 == 0) {
            evict_both(3);
            g_pressure++;
        }
    }
    assert_same();
    evict_both(A);
    assert(ref_run.h.max_reqs == N);
}

static void
direct_start(Run *w, uint32_t i, uint32_t count)
{
    SchedReq *r = &w->r[i];
    memset(r, 0, sizeof *r);
    r->req_id = i + 1;
    r->state = 2;
    r->slot_idx = i;
    r->prompt_len = count;
    r->max_new_toks = P * 16 - count - 8;
    r->draft_b = 8;
    r->radix_tail_node = RADIX_NULL;
    r->tok_buf_ptr = toks[i];
    w->h.n_active++;
}

static void
direct_prep(Run *w, uint32_t i, uint32_t n, int use_old)
{
    SchedReq *r = &w->r[i];
    r->pending_toks = n;
    while (r->n_pages_alloc < (r->seq_len + n + 15) / 16) {
        uint32_t j = i * P + r->n_pages_alloc++;
        w->ft[j] = (uint32_t)(use_old ? old_kv_pool_alloc(&w->fp) : kv_pool_alloc(&w->fp));
        w->st[j] = (uint32_t)(use_old ? old_kv_pool_alloc(&w->sp) : kv_pool_alloc(&w->sp));
        assert(w->ft[j] != RADIX_NULL && w->st[j] != RADIX_NULL);
    }
}

static void
direct_complete(uint32_t i, uint32_t n, uint32_t accepted, uint32_t eos)
{
    direct_prep(&ref_run, i, n, 1);
    direct_prep(&opt_run, i, n, 0);
    int32_t x = old_sched_step_complete(&ref_run.h, i, accepted, eos);
    assert(x == sched_step_complete(&opt_run.h, i, accepted, eos));
    assert_same();
}

static void
direct_begin(uint32_t i, uint32_t n)
{
    direct_start(&ref_run, i, n);
    direct_start(&opt_run, i, n);
    direct_complete(i, n, n, 0);
}

static void
direct_page(uint32_t i)
{
    direct_complete(i, 8, 8, 0);
    direct_complete(i, 8, 8, 0);
}

static void
run_targeted_fork_evict_recycle(void)
{
    init_run(&ref_run, A, 2048, 1);
    init_run(&opt_run, A, 2048, 0);
    for (uint32_t i = 0; i < N; i++) {
        for (uint32_t j = 0; j < P * 16; j++) {
            toks[i][j] = (i == 1 && j < 2112) ? toks[0][j] : next_rnd();
        }
    }
    direct_begin(0, 2112);
    uint32_t tail = opt_run.r[0].radix_cursor_tail - 1;
    assert(tail != RADIX_NULL && opt_run.t.nodes[tail].child_cnt == 0);

    /* Fork cached leaf into a branch, then add a sibling under the same node */
    direct_begin(1, 2128);
    assert(opt_run.t.nodes[tail].child_cnt == 1);
    direct_page(0);
    assert(opt_run.t.nodes[tail].child_cnt == 2);
    direct_page(1);
    direct_page(0);
    assert_lookup_same(toks[0], 2144);
    assert_lookup_same(toks[1], 2144);

    /* Finish sibling request 1; verify cursor cleared */
    direct_complete(1, 8, 4, 1);
    assert(opt_run.r[1].radix_cursor_tail == 0 && opt_run.r[1].state == 4);

    /* Evict entire tree, recycle the exact cached node ID into request 2 */
    direct_page(0);
    uint32_t cached = opt_run.r[0].radix_cursor_tail - 1;
    assert(opt_run.t.nodes[cached].flags & RADIX_NODE_VALID);
    evict_both(A);
    assert(opt_run.t.live_nodes == 0 && (opt_run.t.nodes[cached].flags & RADIX_NODE_VALID) == 0);

    direct_begin(2, 3104);
    assert(opt_run.t.nodes[cached].flags & RADIX_NODE_VALID);
    assert((uint64_t)opt_run.r[0].radix_cursor_epoch != opt_run.t.stat_evictions);

    /* Request 0 must reject stale cursor via epoch check, walk from root, and refresh */
    direct_page(0);
    assert((uint64_t)opt_run.r[0].radix_cursor_epoch == opt_run.t.stat_evictions);
    assert(opt_run.r[0].radix_cursor_tail != 0 && opt_run.r[0].radix_cursor_tail != cached + 1);
    assert_lookup_same(toks[0], 2176);
    assert_lookup_same(toks[2], 3104);

    direct_complete(0, 8, 1, 1);
    direct_complete(2, 8, 5, 1);
    evict_both(A);
    assert(opt_run.t.live_nodes == 0 && opt_run.h.n_active == 0);
}

static void
run_direct_radix_resume_equivalence(void)
{
    init_run(&ref_run, 512, 2048, 1);
    init_run(&opt_run, 512, 2048, 0);

    uint32_t seq_a[64 * 16], seq_b[64 * 16];
    uint32_t fa_a[64], sa_a[64], fa_b[64], sa_b[64];
    uint32_t fb_a[64], sb_a[64], fb_b[64], sb_b[64];

    for (uint32_t i = 0; i < 64 * 16; i++) {
        seq_a[i] = 1000u + i * 7u;
        seq_b[i] = (i < 24 * 16) ? seq_a[i] : (900000u + i * 11u);
    }
    for (uint32_t p = 0; p < 64; p++) {
        fa_a[p] = (uint32_t)old_kv_pool_alloc(&ref_run.fp);
        sa_a[p] = (uint32_t)old_kv_pool_alloc(&ref_run.sp);
        fa_b[p] = (uint32_t)kv_pool_alloc(&opt_run.fp);
        sa_b[p] = (uint32_t)kv_pool_alloc(&opt_run.sp);
        fb_a[p] = (uint32_t)old_kv_pool_alloc(&ref_run.fp);
        sb_a[p] = (uint32_t)old_kv_pool_alloc(&ref_run.sp);
        fb_b[p] = (uint32_t)kv_pool_alloc(&opt_run.fp);
        sb_b[p] = (uint32_t)kv_pool_alloc(&opt_run.sp);
    }

    int32_t tail_ref = -1, tail_opt = -1;
    uint32_t committed = 0;
    for (uint32_t pages = 1; pages <= 64; pages++) {
        uint64_t cursor = (tail_opt >= 0)
            ? (((uint64_t)committed << 32) | (uint32_t)(tail_opt + 1))
            : 0ULL;
        tail_ref = old_radix_insert(&ref_run.t, seq_a, pages * 16u, fa_a, sa_a);
        tail_opt = radix_insert_resume(&opt_run.t, seq_a, pages * 16u, fa_b, sa_b, cursor);
        assert(tail_ref >= 0 && tail_ref == tail_opt);
        committed = pages;
        assert_tree_equivalent(&ref_run.t, &opt_run.t, 1);
        assert_lookup_same(seq_a, pages * 16u);
    }

    /* Fork sequence B sharing first 24 pages, then incrementally extend with resume */
    int32_t b_ref = -1, b_opt = -1;
    uint32_t b_committed = 0;
    for (uint32_t pages = 25; pages <= 48; pages++) {
        uint64_t cursor = (b_opt >= 0)
            ? (((uint64_t)b_committed << 32) | (uint32_t)(b_opt + 1))
            : 0ULL;
        b_ref = old_radix_insert(&ref_run.t, seq_b, pages * 16u, fb_a, sb_a);
        b_opt = radix_insert_resume(&opt_run.t, seq_b, pages * 16u, fb_b, sb_b, cursor);
        assert(b_ref >= 0 && b_ref == b_opt);
        b_committed = pages;
        assert_tree_equivalent(&ref_run.t, &opt_run.t, 1);
        assert_lookup_same(seq_b, pages * 16u);
    }

    /* No-suffix re-commit on already-committed tail touches LRU identically */
    uint64_t same_cursor = ((uint64_t)committed << 32) | (uint32_t)(tail_opt + 1);
    assert(old_radix_insert(&ref_run.t, seq_a, 64u * 16u, fa_a, sa_a) == tail_ref);
    assert(radix_insert_resume(&opt_run.t, seq_a, 64u * 16u, fa_b, sa_b, same_cursor) == tail_opt);
    assert_tree_equivalent(&ref_run.t, &opt_run.t, 1);

    /* Pin B, evict A completely, unpin B, evict remainder */
    old_radix_pin_path(&ref_run.t, (uint32_t)b_ref);
    radix_pin_path(&opt_run.t, (uint32_t)b_opt);
    evict_both(100);
    assert_lookup_same(seq_a, 64u * 16u);
    assert_lookup_same(seq_b, 48u * 16u);
    old_radix_unpin_path(&ref_run.t, (uint32_t)b_ref);
    radix_unpin_path(&opt_run.t, (uint32_t)b_opt);
    evict_both(200);
    assert(ref_run.t.live_nodes == 0 && opt_run.t.live_nodes == 0);
}

int
main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "fuzz";
    if (strcmp(mode, "direct") == 0) {
        run_direct_radix_resume_equivalence();
        printf("PASS direct_radix_resume checks=%u lookups=%u lazy=%u ev=%u\n",
               g_checks, g_lookups, g_lazy, g_ev);
        assert(g_lazy > 0 && g_lookups > 0 && g_ev > 0);
        return 0;
    }
    if (strcmp(mode, "targeted") == 0) {
        run_targeted_fork_evict_recycle();
        printf("PASS targeted checks=%u lookups=%u ev=%u\n",
               g_checks, g_lookups, g_ev);
        assert(g_checks >= 18 && g_ev >= 400);
        return 0;
    }
    if (argc > 2) {
        rng_state = (uint32_t)strtoul(argv[2], NULL, 10);
    }
    run_fuzz_case(1700, 512, 60, 0);
    run_fuzz_case(650, 117, 45, 0);
    run_fuzz_case(37, 72, 16, 0);
    run_fuzz_case(520, 191, 30, 1);
    printf("PASS fuzz ops=%u checks=%u steps=%u submits=%u done=%u preempt=%u ev=%u pressure=%u lazy=%u wraps=%u lookups=%u\n",
           g_ops, g_checks, g_steps, g_submits, g_done, g_preempt, g_ev, g_pressure, g_lazy, g_wraps, g_lookups);
    assert(g_lazy > 0 && g_ev > 0 && g_preempt > 0 && g_pressure > 0 &&
           g_wraps > 0 && g_lookups > 0 && g_submits == g_done);
    return 0;
}
"""
)


def _require_tools():
    for tool in ("nasm", "gcc", "objcopy", "nm"):
        if shutil.which(tool) is None:
            pytest.skip(f"requires {tool}")


def _assemble(src: Path, dst: Path, extra_flags: list[str]) -> None:
    subprocess.run(
        ["nasm", *NASM_BASE_FLAGS, *extra_flags, str(src), "-o", str(dst)],
        check=True,
    )


def _build_diff_binary(tmp_path: Path, extra_nasm_flags: list[str]) -> Path:
    _require_tools()
    # Baseline scheduler source: replace cursor helpers with original direct calls.
    sched_src = (SERVING_DIR / "scheduler.asm").read_text()
    baseline_sched_src = sched_src.replace("call    sched_radix_append", "call    radix_insert").replace(
        "call    sched_swa_advance", "call    kv_hybrid_evict_swa_window"
    )
    assert baseline_sched_src != sched_src, "expected sched_radix_append / sched_swa_advance calls"
    baseline_sched = tmp_path / "scheduler_baseline.asm"
    baseline_sched.write_text(baseline_sched_src)

    opt_objs = []
    ref_objs = []
    for name in ("paged_kv", "radix_tree", "scheduler"):
        opt_o = tmp_path / f"{name}.o"
        _assemble(SERVING_DIR / f"{name}.asm", opt_o, extra_nasm_flags)
        opt_objs.append(opt_o)

        ref_raw = tmp_path / f"{name}.ref_raw.o"
        ref_src = baseline_sched if name == "scheduler" else (SERVING_DIR / f"{name}.asm")
        _assemble(ref_src, ref_raw, extra_nasm_flags)
        ref_o = tmp_path / f"{name}.ref.o"
        subprocess.run(
            ["objcopy", "--prefix-symbols=old_", str(ref_raw), str(ref_o)],
            check=True,
        )
        ref_objs.append(ref_o)

    harness_c = tmp_path / "diff_harness.c"
    harness_c.write_text(DIFF_HARNESS_C)
    exe = tmp_path / "diff_harness"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            "-no-pie",
            str(harness_c),
            *[str(p) for p in opt_objs],
            *[str(p) for p in ref_objs],
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


@pytest.mark.parametrize("extra_flags", [[], ["-DMS_SPX_TP4"]], ids=["default", "spx_tp4"])
def test_serving_zero_libc_and_phase1(tmp_path: Path, extra_flags: list[str]) -> None:
    _require_tools()
    objs = {}
    for name in ("http_epoll", "paged_kv", "radix_tree", "scheduler"):
        obj = tmp_path / f"{name}.o"
        _assemble(SERVING_DIR / f"{name}.asm", obj, extra_flags)
        objs[name] = obj
        nm = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True, check=True)
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                sym = parts[1]
                assert sym.startswith(ALLOWED_EXT_PREFIXES), f"{name}.o unexpected extern: {sym}"

    phase1_exe = tmp_path / "test_serving_phase1"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            str(SERVING_DIR / "test_serving_phase1.c"),
            str(objs["paged_kv"]),
            str(objs["radix_tree"]),
            "-o",
            str(phase1_exe),
        ],
        check=True,
    )
    res = subprocess.run([str(phase1_exe)], capture_output=True, text=True, check=True)
    assert res.returncode == 0


@pytest.mark.parametrize("extra_flags", [[], ["-DMS_SPX_TP4"]], ids=["default", "spx_tp4"])
def test_radix_insert_resume_direct_equivalence(tmp_path: Path, extra_flags: list[str]) -> None:
    exe = _build_diff_binary(tmp_path, extra_flags)
    res = subprocess.run([str(exe), "direct"], capture_output=True, text=True, check=True)
    assert "PASS direct_radix_resume" in res.stdout


@pytest.mark.parametrize("extra_flags", [[], ["-DMS_SPX_TP4"]], ids=["default", "spx_tp4"])
def test_scheduler_cursor_fork_evict_recycle(tmp_path: Path, extra_flags: list[str]) -> None:
    exe = _build_diff_binary(tmp_path, extra_flags)
    res = subprocess.run([str(exe), "targeted"], capture_output=True, text=True, check=True)
    assert "PASS targeted" in res.stdout


@pytest.mark.parametrize("extra_flags", [[], ["-DMS_SPX_TP4"]], ids=["default", "spx_tp4"])
@pytest.mark.parametrize("seed", [1, 345, 773, 8496])
def test_scheduler_differential_equivalence(tmp_path: Path, extra_flags: list[str], seed: int) -> None:
    exe = _build_diff_binary(tmp_path, extra_flags)
    res = subprocess.run([str(exe), "fuzz", str(seed)], capture_output=True, text=True, check=True)
    assert "PASS fuzz" in res.stdout
