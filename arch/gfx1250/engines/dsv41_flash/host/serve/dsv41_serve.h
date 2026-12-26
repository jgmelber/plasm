/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * See LICENSE. */

/* SPDX-License-Identifier: MIT
 * DSv4.1 Flash serving core: plasm serving/scheduler (continuous batching, paged KV pools, radix prefix
 * cache; built with the 128-token SWA window) -> text batches -> step executor.
 *
 * One iteration: sched_build_batch; the batch is split into groups of verify (anchor + up
 * to 5 DSpark predictions) followed by seed (prefill chunk) runs, each group of <= 16 requests / <= 96 rows; each group is one engine step
 * (dsv41_engine_text_step, wait, dsv41_engine_text_finish); then sched_step_complete per request with the
 * accepted count. Tokens: tok_buf = prompt + generated. The first generated token comes from the last
 * prefill chunk (TTFT); a verify that keeps k inputs emits k tokens (k - 1 accepted predictions + the new
 * anchor). KV length (scheduler seq_len) = text position = consumed inputs.
 */
#ifndef DSV41_SERVE_H
#define DSV41_SERVE_H
#include <stdint.h>
#include "../engine/dsv41_engine_text.h"

#define SV_MAX_REQS   512     /* = SCHED_MAX_REQS of the scheduler build (c512) */
#define SV_PAGE       16
#define SV_VOCAB 129280u   /* DSv4.1 vocabulary (compressed LUT size) */
#define SV_DRAFT_B    6       /* anchor + 5 DSpark predictions */
#define SV_BUDGET     96      /* rows per step (PL_MAX_M) */

/* plasm serving/scheduler_consts.inc mirrors (sizes asserted in dsv41_serve.c) */
typedef struct {
    uint64_t req_id;
    uint32_t state, slot_idx, prompt_len, prefill_done, seq_len, max_new_toks, gen_toks, draft_b;
    uint32_t radix_tail_node, radix_hit_pages, n_pages_alloc, pending_toks, last_tok_start, flags;
    uint64_t tok_buf_ptr, admit_step;
    uint32_t draft_toks[8];
    uint32_t committed_pages, _pad[3];
} SvSchedReq;
typedef struct {
    uint32_t M_total, M_pad16, n_decode_reqs, n_prefill_reqs, n_decode_toks, n_prefill_toks, n_lmhead_toks, n_attn_tiles;
    uint32_t preempted_count, _pad0;
    uint64_t tok_meta_ptr, attn_tiles_ptr, q_offsets_ptr, seq_lens_ptr;
    uint32_t req_slots[SV_MAX_REQS], req_tok_start[SV_MAX_REQS], req_tok_count[SV_MAX_REQS];
} SvSchedBatch;
enum { SV_FREE = 0, SV_WAITING, SV_PREFILLING, SV_DECODING, SV_FINISHED };

/* the device side of one step: production = kick is done by the engine, this waits and checks the
 * queues (kfd_mgpu_sync_all); tests = simulate the kernels' results in the arenas */
typedef int (*Dsv41ServeWait)(void *ctx, Dsv41Engine *e, Dsv41EngineText *x);
/* every emitted token, in order per request */
typedef void (*Dsv41ServeEmit)(void *ctx, uint64_t req_id, uint32_t token, int last);

struct Dsv41ServeOffload;
typedef struct Dsv41Serve {
    /* plasm scheduler state (opaque, sized like the C tests in plasm/serving) */
    uint64_t    sched[64], full_pool[64], swa_pool[64], tree[64];
    SvSchedBatch batch;
    uint32_t rr_cursor, rr_policy;   /* caller-owned decode cursor and opt-in policy */
    uint64_t   *meta, *tiles, *q_off, *seq_lens;
    SvSchedReq  reqs[SV_MAX_REQS];
    uint32_t   *bt_full, *bt_swa;            /* [max_reqs][max_pages_req]; GPU-visible in production */
    void       *full_arena, *swa_arena, *tree_arena;
    uint32_t    max_reqs, max_pages_req, pool_pages, swa_pages;
    /* model side */
    Dsv41Engine     *e;
    Dsv41EngineText *x;
    Dsv41TextConfig  cfg;
    uint32_t         parity;
    Dsv41TextState   st[SV_MAX_REQS];
    uint32_t         draft[SV_MAX_REQS][SV_DRAFT_B];   /* next verify input: anchor + predictions */
    uint32_t         n_draft[SV_MAX_REQS];             /* 1 after a seed (no predictions yet) */
    float            conf_prev[SV_MAX_REQS][5];        /* confidence logits of the pending draft (draft[1..5]) */
    uint8_t          conf_has[SV_MAX_REQS];            /* conf_prev belongs to the pending draft */
    uint32_t         tc_gen[SV_MAX_REQS];              /* engine tile cache: bumped on every prefill chunk and finish
                                                        * (decode steps keep it: their committed pages are stable) */
    uint32_t        *tok[SV_MAX_REQS];                 /* prompt + generated */
    uint32_t         tok_cap[SV_MAX_REQS], emitted[SV_MAX_REQS], max_new[SV_MAX_REQS];
    uint32_t         eos;
    uint8_t          ignore_eos[SV_MAX_REQS];          /* set after submit */
    Dsv41ServeWait   wait;  void *wait_ctx;
    Dsv41ServeEmit   emit;  void *emit_ctx;
    /* Opt in once after init for synthetic throughput runs only. Keep
     * zero for real output and accuracy. Set synthetic_seed for repeats.
     * Count full-width runs separately from anchor-only and clipped tails. */
    uint32_t synthetic_405;
    uint64_t synthetic_seed, synthetic_full_runs, synthetic_full_accepted;
    /* stats */
    uint64_t steps, seed_steps, verify_steps, mixed_steps, rows, accepted, verify_runs, radix_resumes;
    uint64_t conf_runs, conf_rows;                     /* confidence-scheduled widths chosen (rows incl. anchor) */
    uint64_t conf_lone;                                /* of them: a lone verify request, kept at full width */
    /* host time per phase, ns (CLOCK_MONOTONIC): batch build (scheduler + grouping), text prepare,
     * engine step (bind, plan, kargs, enqueue), device wait, finish (readback + commit + emit) */
    uint64_t ns_batch, ns_prepare, ns_step, ns_wait, ns_finish;
    uint64_t ns_v_prepare, ns_v_step, ns_v_index, ns_v_kargs;   /* steps with verifies only (decode path) */
    struct Dsv41ServeOffload *ofl;   /* KV offload (dsv41_offload.h), NULL = off */
    /* big prefill steps (dsv41_serve_big before init): the scheduler budget is `big` rows; every prefill
     * chunk runs in big mid-prefill steps (no logits, <= big rows, <= 16 runs) except the last row of a
     * prompt-final chunk, which joins the decode rows in the normal step (decode capped at SV_BUDGET) */
    uint32_t  big;
    /* plain decode (dsv41_serve_plain before init): no DSpark. Every request runs as seed runs, a decoder as one
     * row (its pending anchor), all in one logits step of <= the budget rows (big rows if set, else SV_BUDGET)
     * and <= DSV41_MAX_RUNS runs. For high concurrency (C512_PLAN.md). */
    uint32_t  plain;
    uint32_t  carry[SV_MAX_REQS];    /* rows a big step advanced; reported with the final row's completion */
    uint64_t  big_steps, big_rows;
    uint32_t  max_step_rows, max_step_runs;   /* largest step so far */
} Dsv41Serve;

/* cfg: the text config (LUT, Engram specs, plain RoPE table, rot_rows); swa_pages / slots are set here.
 * bt_full / bt_swa: caller memory [max_reqs * max_pages_req] u32 (GPU-visible for a real run). */
int dsv41_serve_init(Dsv41Serve *s, Dsv41Engine *e, Dsv41EngineText *x, const Dsv41TextConfig *cfg,
                     uint32_t max_reqs, uint32_t max_pages_req, uint32_t pool_pages, uint32_t *bt_full,
                     uint32_t *bt_swa, uint32_t eos, const char **why);
/* the same with a separate SWA pool size (16 <= swa_pages <= pool_pages): the SWA pool needs only the
 * window of each running request (<= 9 pages + the chunk being written; give >= 16 x max_reqs to avoid SWA
 * preemption), the full pool the whole context plus the radix cache */
/* rows of a big mid-prefill step (0 = off, else SV_BUDGET < rows <= PL_MAX_M_BIG; needs PL_MID_PREFILL in
 * the engine flags and an engine max_m >= rows). Call before dsv41_serve_init / init2. */
void dsv41_serve_big(uint32_t rows);
/* rows of an iteration while any request decodes, with big steps (0 = the big step rows; else SV_BUDGET..rows):
 * bounds the prefill that a decode step waits for (TPOT). Call before init. */
void dsv41_serve_big_mixed(uint32_t rows);
void dsv41_serve_plain(uint32_t on);
/* DSpark confidence-scheduled verify widths (DSpark Algorithm 1) with
 * SPS(B) = 1e6 / (fixed_us + expert_us * distinct_experts(B)); fixed_us <= 0 turns it off. Any time. */
void dsv41_serve_conf_sched(double fixed_us, double expert_us);
void dsv41_serve_conf_lone(uint32_t on);   /* 1 (default): a lone verify request keeps the full width */
/* STS temperatures per draft position (5 values > 0), or NULL for T = 1 */
void dsv41_serve_conf_temps(const float *t);
/* calibration log (NULL: off): per verified draft, 5 float logits + uint32 width (rows incl. anchor) + uint32
 * accepted (inputs kept incl. anchor), 28 bytes, little endian */
void dsv41_serve_conf_log(void *file);
int dsv41_serve_init2(Dsv41Serve *s, Dsv41Engine *e, Dsv41EngineText *x, const Dsv41TextConfig *cfg,
                      uint32_t max_reqs, uint32_t max_pages_req, uint32_t pool_pages, uint32_t swa_pages,
                      uint32_t *bt_full, uint32_t *bt_swa, uint32_t eos, const char **why);
/* Synthetic benchmark cuts for a single verify. These change the text. */
uint32_t dsv41_synthetic405(uint64_t seed, uint64_t id, uint32_t position, uint32_t width);
/* Both the block table and the RoPE tables must fit the request plus 16 reserved positions. */
static inline uint32_t dsv41_serve_context_limit(const Dsv41Serve *s) {
    const uint32_t table = SV_PAGE * s->max_pages_req;
    const uint32_t cap = table < s->cfg.rot_rows ? table : s->cfg.rot_rows;
    return cap > 16 ? cap - 16 : 0;
}
/* prompt is copied; returns the slot or < 0 (-1 does not fit the limits, -2 no memory, -3 no request slot) */
int dsv41_serve_submit(Dsv41Serve *s, uint64_t req_id, const uint32_t *prompt, uint32_t len, uint32_t max_new);
/* the same with flags (SV_SUBMIT_IGNORE_EOS); with offload on, may return SV_DEFERRED: the request
 * waits for a host restore and enters the scheduler later (emit by req_id as usual) */
#define SV_SUBMIT_IGNORE_EOS 1u
#define SV_DEFERRED (1 << 20)
int dsv41_serve_submit_ex(Dsv41Serve *s, uint64_t req_id, const uint32_t *prompt, uint32_t len, uint32_t max_new,
                          uint32_t flags);
/* internal (offload): submit an owned token buffer of capacity len + max_new + 16; < 0 keeps tok with the caller */
int dsv41_serve_submit_owned(Dsv41Serve *s, uint64_t req_id, uint32_t *tok, uint32_t len, uint32_t max_new,
                             uint32_t ignore_eos);
int  dsv41_offload_defer(Dsv41Serve *s, uint64_t req_id, uint32_t *tok, uint32_t len, uint32_t max_new, uint32_t ignore_eos);
int  dsv41_offload_tick(Dsv41Serve *s);
void dsv41_offload_pressure(Dsv41Serve *s);
void dsv41_offload_idle(Dsv41Serve *s);
/* one scheduler iteration; returns the number of engine steps run (0 = idle), < 0 on an error (*why) */
int dsv41_serve_iteration(Dsv41Serve *s, const char **why);
#endif
