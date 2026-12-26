// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_scheduler_big.c
 * sched_decode_cap and sched_mixed_budget (DSv4.1 big prefill steps): decode rows per batch and
 * batch rows while any request decodes. Pure CPU test.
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
#ifndef SCHED_MAX_REQS
#define SCHED_MAX_REQS       128u
#endif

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


extern uint32_t sched_decode_cap, sched_mixed_budget;

enum { NP = 2048, NODES = 1024, HASH = 2048, MR = 20, SLOTS = SCHED_MAX_REQS == 512 ? 512 : MR, MPR = 256 };
static KvPool full_pool, swa_pool;
static uint8_t full_arena[NP * 6], swa_arena[NP * 6], radix_arena[NODES * 132 + HASH * 16];
static RadixTree radix;
static SchedReq reqs[SLOTS];
static uint32_t bt_full[SLOTS * MPR], bt_swa[SLOTS * MPR], toks[SLOTS + 1][4096];
static uint64_t tok_meta[4096];
static AttnTileDesc tiles[8192];
static SchedBatch batch;
static Scheduler sched;

static void setup(void) {
    memset(&batch, 0, sizeof batch); memset(reqs, 0, sizeof reqs);
    kv_pool_init(&full_pool, NP, full_arena);
    kv_pool_init(&swa_pool, NP, swa_arena);
    assert(radix_init(&radix, NODES, HASH, radix_arena, &full_pool, &swa_pool) == 0);
    SchedConfig cfg = { .reqs = reqs, .bt_full = bt_full, .bt_swa = bt_swa, .full_pool = &full_pool,
                        .swa_pool = &swa_pool, .radix = &radix, .max_reqs = SLOTS, .max_pages_req = MPR,
                        .token_budget = 1024, .default_draft_b = 6 };
    assert(sched_init(&sched, &cfg) == 0);
    batch.tok_meta_ptr = tok_meta; batch.attn_tiles_ptr = tiles;
    for (uint32_t r = 0; r <= SLOTS; ++r) for (uint32_t i = 0; i < 4096; ++i) toks[r][i] = 1000u * (r + 1) + i;
}

static void complete_all(void) {
    for (uint32_t i = 0; i < batch.n_decode_reqs + batch.n_prefill_reqs; ++i)
        (void)sched_step_complete(&sched, batch.req_slots[i], reqs[batch.req_slots[i]].state == REQ_STATE_DECODING ? 1 : 0, 0);
}

/* 20 decoders of 6 rows: with sched_decode_cap 96 only 16 decode per batch, else all 20 (120 rows) */
static void test_decode_cap(uint32_t cap) {
    setup();
    sched_decode_cap = cap; sched_mixed_budget = 0;
    for (uint32_t r = 0; r < MR; ++r) assert(sched_submit_req(&sched, 100 + r, toks[r], 40, 64, 6) == (int32_t)r);
    uint32_t m = sched_build_batch(&sched, &batch);
    assert(m == MR * 40 && batch.n_prefill_reqs == MR);
    complete_all();
    for (uint32_t r = 0; r < MR; ++r) assert(reqs[r].state == REQ_STATE_DECODING);
    m = sched_build_batch(&sched, &batch);
    const uint32_t want = cap ? cap / 6 : MR;
    if (batch.n_decode_reqs != want || m != 6 * want) {
        fprintf(stderr, "FAIL decode cap %u: %u decode reqs, M %u (want %u)\n", cap, batch.n_decode_reqs, m, want);
        assert(0);
    }
    printf("PASS: test_decode_cap(%u) (%u decode reqs, M_total=%u)\n", cap, batch.n_decode_reqs, m);
}

/* 2 decoders + a 3000-token prompt: with sched_mixed_budget the iteration holds at most that many rows;
 * with no decoder the prompt takes the whole token budget */
static void test_mixed_budget(uint32_t mixed) {
    setup();
    sched_decode_cap = 96; sched_mixed_budget = mixed;
    assert(sched_submit_req(&sched, 1, toks[0], 40, 64, 6) == 0);
    assert(sched_submit_req(&sched, 2, toks[1], 40, 64, 6) == 1);
    assert(sched_build_batch(&sched, &batch) == 80);
    complete_all();
    assert(sched_submit_req(&sched, 3, toks[2], 3000, 16, 6) == 2);
    uint32_t m = sched_build_batch(&sched, &batch);
    const uint32_t want = mixed ? mixed : 1024;
    if (m != want || batch.n_decode_reqs != 2 || batch.n_prefill_reqs != 1 || batch.req_tok_count[2] != want - 12) {
        fprintf(stderr, "FAIL mixed budget %u: M %u, %u decode, %u prefill, chunk %u\n", mixed, m, batch.n_decode_reqs,
                batch.n_prefill_reqs, batch.req_tok_count[2]);
        assert(0);
    }
    complete_all();
    /* the decoders finish: the rest of the prompt gets the whole budget again */
    for (int g = 0; g < 200 && (reqs[0].state != REQ_STATE_FINISHED || reqs[1].state != REQ_STATE_FINISHED); ++g) {
        (void)sched_build_batch(&sched, &batch);
        for (uint32_t i = 0; i < batch.n_decode_reqs + batch.n_prefill_reqs; ++i) {
            const uint32_t sl = batch.req_slots[i];
            (void)sched_step_complete(&sched, sl, reqs[sl].state == REQ_STATE_DECODING ? 6 : 0, 0);
        }
    }
    assert(reqs[0].state == REQ_STATE_FINISHED && reqs[1].state == REQ_STATE_FINISHED);
    if (reqs[2].state == REQ_STATE_PREFILLING) {
        const uint32_t left = 3000 - reqs[2].prefill_done;
        m = sched_build_batch(&sched, &batch);
        if (batch.n_decode_reqs || m != (left < 1024 ? left : 1024)) {
            fprintf(stderr, "FAIL idle budget: left %u, M %u, %u decode, %u prefill, done %u seq %u\n", left, m, batch.n_decode_reqs,
                    batch.n_prefill_reqs, reqs[2].prefill_done, reqs[2].seq_len);
            assert(0);
        }
    }
    printf("PASS: test_mixed_budget(%u) (first chunk %u rows next to 2 decoders)\n", mixed, want - 12);
}

#if SCHED_MAX_REQS == 512
extern uint32_t sched_build_batch_rr(Scheduler *, SchedBatch *, uint32_t *, uint32_t);

/* Fill all three batch arrays, then visit all slots twice across the ring boundary. */
static void test_512_rr(void) {
    uint32_t offsets[SLOTS + 2], lens[SLOTS + 1], cursor = SLOTS - 3;
    setup();
    offsets[SLOTS + 1] = lens[SLOTS] = UINT32_MAX;
    batch.q_offsets_ptr = offsets;
    batch.seq_lens_ptr = lens;
    sched_decode_cap = 96;
    sched_mixed_budget = 0;
    for (uint32_t r = 0; r < SLOTS; ++r)
        assert(sched_submit_req(&sched, r + 1, toks[r], 2, 64, 6) == (int32_t)r);
    assert(sched_submit_req(&sched, SLOTS + 1, toks[SLOTS], 2, 64, 6) < 0);
    assert(sched_build_batch(&sched, &batch) == 1024);
    assert(batch.n_prefill_reqs == SLOTS && !batch.n_decode_reqs);
    for (uint32_t r = 0; r < SLOTS; ++r) {
        assert(batch.req_slots[r] == r && batch.req_tok_count[r] == 2);
        assert(batch.req_tok_start[r] == 2*r && offsets[r] == 2*r && lens[r] == 2);
    }
    assert(offsets[SLOTS] == 1024 && offsets[SLOTS+1] == UINT32_MAX && lens[SLOTS] == UINT32_MAX);
    complete_all();
    for (uint32_t turn = 0; turn < 2; ++turn) {
        for (uint32_t i = 0; i < SLOTS/16; ++i) {
            uint32_t first = cursor;
            assert(sched_build_batch_rr(&sched, &batch, &cursor, 0) == 96);
            assert(batch.n_decode_reqs == 16 && !batch.n_prefill_reqs && offsets[16] == 96);
            for (uint32_t j = 0; j < 16; ++j) {
                assert(batch.req_slots[j] == (first + j) % SLOTS);
                assert(batch.req_tok_count[j] == 6 && batch.req_tok_start[j] == 6*j);
                assert(offsets[j] == 6*j && lens[j] == 8 + turn);
            }
            assert(cursor == (first + 16) % SLOTS);
            complete_all();
        }
        assert(cursor == SLOTS - 3);
    }
    /* A clipped tail is local to this dispatch. */
    sched_decode_cap = 94;
    assert(sched_build_batch_rr(&sched, &batch, &cursor, 4) == 94);
    assert(batch.n_decode_reqs == 16 && batch.req_tok_count[15] == 4);
    assert(reqs[batch.req_slots[15]].draft_b == 6 && cursor == 13);
    complete_all();
    puts("SCHED_512_RR_OK");
}
#endif

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    test_decode_cap(0);
    test_decode_cap(96);
    test_mixed_budget(0);
    test_mixed_budget(256);
#if SCHED_MAX_REQS == 512
    test_512_rr();
#endif
    sched_decode_cap = sched_mixed_budget = 0;
    printf("ALL_TEST_SCHEDULER_BIG_PASS\n");
    return 0;
}
