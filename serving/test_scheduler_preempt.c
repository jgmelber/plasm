// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_scheduler_preempt.c
 * Regression test for sched_preempt_req preserving already-generated tokens
 * and re-prefilling prompt_len + gen_toks on resume.
 *
 * Pure CPU test — zero GPU access required.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define KV_PAGE_SIZE         16u
#define REQ_STATE_WAITING    1u
#define REQ_STATE_PREFILLING 2u
#define REQ_STATE_DECODING   3u
#define REQ_STATE_FINISHED   4u
#define REQ_FLAG_PREEMPTED   1u
#define SCHED_MAX_REQS       128u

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
    uint32_t parent_idx, pid_full, pid_swa, ref_cnt, child_cnt, tok_arena_off;
    uint32_t lru_full_prev, lru_full_next, lru_swa_prev, lru_swa_next;
    uint64_t last_access_step;
    uint32_t flags, _pad;
} RadixNode;

typedef struct {
    uint64_t block_hash;
    uint32_t parent_idx, node_idx;
} RadixHashSlot;

typedef struct {
    RadixNode     *nodes;
    RadixHashSlot *hash_tbl;
    uint32_t      *tok_arena;
    uint32_t      *node_free_stack;
    KvPool        *full_pool;
    KvPool        *swa_pool;
    uint32_t       max_nodes, hash_cap, hash_mask, node_free_top, live_nodes;
    uint32_t       lru_head, lru_tail, lru_count;
    uint64_t       access_step;
    uint32_t       hash_tombstones, hash_entries;
    uint64_t       stat_hits, stat_lookups, stat_evictions, _pad;
} RadixTree;

typedef struct {
    uint32_t tok_offset, seq_pos, req_slot, tile_m;
} AttnTileDesc;

typedef struct {
    void      *reqs, *bt_full, *bt_swa;
    KvPool    *full_pool, *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs, max_pages_req, token_budget, default_draft_b;
} SchedConfig;

typedef struct {
    uint64_t  req_id;
    uint32_t  state, slot_idx, prompt_len, prefill_done, seq_len, max_new_toks;
    uint32_t  gen_toks, draft_b, radix_tail_node, radix_hit_pages, n_pages_alloc;
    uint32_t  pending_toks, last_tok_start, flags;
    uint32_t *tok_buf_ptr;
    uint64_t  admit_step;
    uint32_t  draft_toks[8];
    uint32_t  committed_pages;
    uint32_t  _pad[3];
} SchedReq;

typedef struct {
    uint32_t      M_total, M_pad16, n_decode_reqs, n_prefill_reqs;
    uint32_t      n_decode_toks, n_prefill_toks, n_lmhead_toks, n_attn_tiles;
    uint32_t      preempted_count, _pad0;
    uint64_t     *tok_meta_ptr;
    AttnTileDesc *attn_tiles_ptr;
    uint32_t     *q_offsets_ptr;
    uint32_t     *seq_lens_ptr;
    uint32_t      req_slots[SCHED_MAX_REQS];
    uint32_t      req_tok_start[SCHED_MAX_REQS];
    uint32_t      req_tok_count[SCHED_MAX_REQS];
} SchedBatch;

typedef struct {
    SchedReq  *reqs;
    uint32_t  *bt_full, *bt_swa;
    KvPool    *full_pool, *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs, max_pages_req, token_budget, default_draft_b;
    uint32_t   n_active, n_waiting, n_finished_total, n_preemptions;
    uint64_t   step_counter, stat_radix_hits, stat_prefill_toks, stat_decode_toks;
    uint64_t   stat_swa_evicted, stat_radix_commits;
} Scheduler;

_Static_assert(sizeof(SchedReq) == 128, "SchedReq must be 128 bytes");
_Static_assert(sizeof(Scheduler) == 128, "Scheduler must be 128 bytes");

extern void     kv_pool_init(KvPool *p, uint32_t n, void *arena);
extern uint32_t kv_pool_free_count(const KvPool *p);
extern int32_t  radix_init(RadixTree *t, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena, KvPool *full, KvPool *swa);
extern int32_t  sched_init(Scheduler *s, const SchedConfig *cfg);
extern int32_t  sched_submit_req(Scheduler *s, uint64_t req_id, const uint32_t *tok_buf,
                                 uint32_t prompt_len, uint32_t max_new_toks, uint32_t draft_b);
extern uint32_t sched_build_batch(Scheduler *s, SchedBatch *batch);
extern int32_t  sched_step_complete(Scheduler *s, uint32_t slot, uint32_t accepted_len, uint32_t is_eos);
extern int32_t  sched_preempt_req(Scheduler *s, uint32_t slot);

/*
 * Two decoding requests fill a 4-page pool. req[0] (older) reaches pos=32 and
 * preempts req[1] (younger, prompt_len=16, gen_toks=15, seq_len=31).
 * Preemption must preserve req[1].gen_toks == 15 and req[1].prompt_len == 16,
 * re-prefill up to seq_len=31 (using RadixTree hits on committed blocks), and
 * finish after generating only the remaining 5 tokens (total gen_toks == 20).
 */
static void test_preempt_preserves_gen_toks_and_budget(void) {
    const uint32_t N_PAGES = 4, MAX_NODES = 16, HASH_CAP = 32;
    KvPool full_pool, swa_pool;
    uint8_t full_arena[4 * 6], swa_arena[4 * 6];
    kv_pool_init(&full_pool, N_PAGES, full_arena);
    kv_pool_init(&swa_pool, N_PAGES, swa_arena);

    RadixTree radix;
    uint8_t radix_arena[16 * 132 + 32 * 16];
    assert(radix_init(&radix, MAX_NODES, HASH_CAP, radix_arena, &full_pool, &swa_pool) == 0);

    SchedReq reqs[4];
    uint32_t bt_full[4 * 8], bt_swa[4 * 8];
    SchedConfig cfg = {
        .reqs = reqs, .bt_full = bt_full, .bt_swa = bt_swa,
        .full_pool = &full_pool, .swa_pool = &swa_pool, .radix = &radix,
        .max_reqs = 4, .max_pages_req = 8,
        .token_budget = 64, .default_draft_b = 1,
    };
    Scheduler sched;
    assert(sched_init(&sched, &cfg) == 0);

    uint32_t tok0[64], tok1[64];
    for (uint32_t i = 0; i < 64; i++) {
        tok0[i] = 100u + i;
        tok1[i] = 200u + i;
    }

    assert(sched_submit_req(&sched, 10, tok0, 16, 20, 1) == 0);

    uint64_t tok_meta[64];
    AttnTileDesc tiles[16];
    SchedBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.tok_meta_ptr = tok_meta;
    batch.attn_tiles_ptr = tiles;

    /* Step 0: prefill req[0] (admit_step = 0) */
    assert(sched_build_batch(&sched, &batch) == 16);
    assert(sched_step_complete(&sched, 0, 1, 0) == REQ_STATE_DECODING);

    /* Step 1: submit & prefill req[1] (admit_step = 1) while req[0] decodes 1 token */
    assert(sched_submit_req(&sched, 11, tok1, 16, 20, 1) == 1);
    assert(sched_build_batch(&sched, &batch) == 17);
    assert(sched_step_complete(&sched, 0, 1, 0) == REQ_STATE_DECODING);
    assert(sched_step_complete(&sched, 1, 1, 0) == REQ_STATE_DECODING);

    /* Decode 15 more steps: req[0] hits seq_len=32 (gen=16), req[1] hits seq_len=31 (gen=15) */
    for (int step = 0; step < 15; step++) {
        assert(sched_build_batch(&sched, &batch) == 2);
        assert(batch.preempted_count == 0);
        assert(sched_step_complete(&sched, 0, 1, 0) == REQ_STATE_DECODING);
        assert(sched_step_complete(&sched, 1, 1, 0) == REQ_STATE_DECODING);
    }
    assert(reqs[1].seq_len == 31 && reqs[1].gen_toks == 15 && kv_pool_free_count(&full_pool) == 0);

    /* Trigger preemption: req[0] needs page #3, pool is full -> preempts req[1] */
    (void)sched_build_batch(&sched, &batch);
    if (reqs[1].gen_toks != 15) {
        fprintf(stderr, "FAIL: req[1].gen_toks=%u after preemption (expected 15)\n", reqs[1].gen_toks);
        assert(reqs[1].gen_toks == 15);
    }
    assert(batch.preempted_count == 1);
    assert((reqs[1].flags & REQ_FLAG_PREEMPTED) != 0);
    assert(reqs[1].prompt_len == 16); /* immutable for callers indexing tok_buf[prompt_len + emitted] */

    /* Complete this step: req[0] decodes (gen=17); if req[1] got a 1-page chunk (16 of 31 tokens),
     * it must remain PREFILLING at seq_len=16 rather than transitioning to DECODING early! */
    assert(sched_step_complete(&sched, 0, 1, 0) == REQ_STATE_DECODING);
    if (reqs[1].pending_toks > 0) {
        int32_t st = sched_step_complete(&sched, 1, 0, 0);
        if (reqs[1].seq_len < 31) {
            assert(st == REQ_STATE_PREFILLING);
        } else {
            assert(st == REQ_STATE_DECODING);
        }
        assert(reqs[1].gen_toks == 15);
    }

    /* Drive both requests to completion and count exact decode steps for req[1] after resume */
    uint32_t req1_post_resume_decode = 0;
    for (int guard = 0; guard < 64; guard++) {
        if (reqs[0].state == REQ_STATE_FINISHED && reqs[1].state == REQ_STATE_FINISHED)
            break;
        uint32_t m = sched_build_batch(&sched, &batch);
        assert(m > 0);
        for (uint32_t i = 0; i < batch.n_decode_reqs + batch.n_prefill_reqs; i++) {
            uint32_t sl = batch.req_slots[i];
            if (reqs[sl].state == REQ_STATE_DECODING) {
                if (sl == 1) req1_post_resume_decode++;
                sched_step_complete(&sched, sl, 1, 0);
            } else if (reqs[sl].state == REQ_STATE_PREFILLING) {
                sched_step_complete(&sched, sl, 0, 0);
            }
        }
    }

    assert(reqs[0].state == REQ_STATE_FINISHED && reqs[0].gen_toks == 20 && reqs[0].seq_len == 36);
    assert(reqs[1].state == REQ_STATE_FINISHED && reqs[1].gen_toks == 20 && reqs[1].seq_len == 36);
    assert(req1_post_resume_decode == 5);
    printf("PASS: test_preempt_preserves_gen_toks_and_budget (post-resume decode=%u, final seq_len=%u, gen_toks=%u)\n",
           req1_post_resume_decode, reqs[1].seq_len, reqs[1].gen_toks);
}

/* Preempting during PREFILLING (gen_toks == 0) must still cleanly re-prefill prompt_len. */
static void test_preempt_during_prefill(void) {
    KvPool full_pool, swa_pool;
    uint8_t full_arena[8 * 6], swa_arena[8 * 6];
    kv_pool_init(&full_pool, 8, full_arena);
    kv_pool_init(&swa_pool, 8, swa_arena);

    SchedReq reqs[2];
    uint32_t bt_full[2 * 8], bt_swa[2 * 8];
    SchedConfig cfg = {
        .reqs = reqs, .bt_full = bt_full, .bt_swa = bt_swa,
        .full_pool = &full_pool, .swa_pool = &swa_pool, .radix = NULL,
        .max_reqs = 2, .max_pages_req = 8,
        .token_budget = 16, .default_draft_b = 1,
    };
    Scheduler sched;
    assert(sched_init(&sched, &cfg) == 0);

    uint32_t tok[64];
    for (uint32_t i = 0; i < 64; i++) tok[i] = i;
    assert(sched_submit_req(&sched, 1, tok, 32, 3, 1) == 0);

    uint64_t tok_meta[32];
    AttnTileDesc tiles[8];
    SchedBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.tok_meta_ptr = tok_meta;
    batch.attn_tiles_ptr = tiles;

    /* Chunk 1 (16 of 32 prompt tokens), then preempt before chunk 2 */
    assert(sched_build_batch(&sched, &batch) == 16);
    assert(sched_step_complete(&sched, 0, 0, 0) == REQ_STATE_PREFILLING);
    assert(sched_preempt_req(&sched, 0) == 0);
    assert(reqs[0].state == REQ_STATE_WAITING && reqs[0].gen_toks == 0 && reqs[0].prompt_len == 32);

    /* Re-prefill both chunks (16 + 16), then decode 3 tokens -> FINISHED */
    assert(sched_build_batch(&sched, &batch) == 16);
    assert(sched_step_complete(&sched, 0, 0, 0) == REQ_STATE_PREFILLING);
    assert(sched_build_batch(&sched, &batch) == 16);
    assert(sched_step_complete(&sched, 0, 0, 0) == REQ_STATE_DECODING);
    assert(reqs[0].seq_len == 32 && reqs[0].gen_toks == 0);
    for (int k = 0; k < 3; k++) {
        assert(sched_build_batch(&sched, &batch) == 1);
        int32_t st = sched_step_complete(&sched, 0, 1, 0);
        assert((uint32_t)st == (k == 2 ? REQ_STATE_FINISHED : REQ_STATE_DECODING));
    }
    assert(reqs[0].seq_len == 35 && reqs[0].gen_toks == 3);
    printf("PASS: test_preempt_during_prefill (final seq_len=%u, gen_toks=%u)\n",
           reqs[0].seq_len, reqs[0].gen_toks);
}

int main(void) {
    test_preempt_preserves_gen_toks_and_budget();
    test_preempt_during_prefill();
    return 0;
}
