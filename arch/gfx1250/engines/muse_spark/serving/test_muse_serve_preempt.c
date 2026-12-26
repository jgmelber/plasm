// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * arch/gfx1250/engines/muse_spark/serving/test_muse_serve_preempt.c
 *
 * Pure-CPU mock-engine regression test for the continuous-batching preemption /
 * resume contract between serving/scheduler.asm and muse_serve_816b.asm.
 *
 * Links directly against the real muse_serve_816b.o (built with
 * -DMUSE_SERVE_TEST_EXPORTS) + scheduler.o + radix_tree.o + paged_kv.o,
 * providing deterministic CPU mocks for muse_cb_forward_816b,
 * muse_cb_dflash2_step, and plasm_http_write_all.
 *
 * Covers all four required preemption cases (in both B=1 and DFlash2 B=8):
 *   1. Preemption before the first token (emitted == 0, gen_toks == 0)
 *   2. Preemption with emitted == 1 and gen_toks == 0 (first token pending)
 *   3. Preemption after N tokens (emitted == N, gen_toks == N - 1)
 *   4. Multi-chunk prefill after resume (intermediate chunk crosses prompt_len)
 *
 * Verifies in every case that:
 *   - The public SSE token stream is identical to a non-preempted run
 *     (no repeated token, no lost token, single SSE header, single [DONE])
 *   - tok_buf[0 .. prompt_len + max_tokens - 1] is never overwritten/corrupted
 *   - Selective LM head (.sel_lm_lp) never runs too early or on resumed prefill
 *   - DFlash2 draft queueing (.pf_q_draft) uses seq_len (prompt_len + gen_toks)
 *   - ttft_ns is preserved when preemption happens after the first token
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SV_MAX_CONNS       256
#define SV_MAX_PROMPT_TOKS 10240
#define SV_MAX_GEN_TOKS    1024
#define SV_MAX_TOTAL_TOKS  (SV_MAX_PROMPT_TOKS + SV_MAX_GEN_TOKS)
#ifdef MS_SPX_TP4
#define SV_SCHED_MAX_REQS  64
#else
#define SV_SCHED_MAX_REQS  128
#endif
#define SCHED_MAX_REQS     128
#define REQ_STATE_PREFILLING 2
#define REQ_STATE_DECODING   3
#define CONN_FREE          0
#define CONN_QUEUED        2

typedef struct {
    int32_t  fd;
    uint32_t state;
    uint32_t rx_len;
    uint32_t body_off;
    uint32_t content_len;
    uint32_t is_chat;
    uint32_t is_stream;
    uint32_t is_fsm;
    uint32_t max_tokens;
    uint32_t prompt_len;
    int32_t  sched_slot;
    uint32_t radix_hit_toks;
    uint64_t req_id;
    uint64_t t_start_ns;
    uint32_t ignore_eos;
    uint32_t _pad;
} ConnMeta;

typedef struct {
    int32_t  conn_idx;
    uint32_t emitted;
    uint32_t eos_hit;
    uint32_t cur_tok;
    uint32_t sse_hdr_sent;
    uint32_t skip_toks;
    uint64_t ttft_ns;
    uint32_t verify_steps;
    uint32_t reserved_pages;
    uint32_t reserved_swa_pages;
} __attribute__((packed, aligned(4))) CbReqState;

typedef struct {
    uint64_t req_id;
    uint32_t state;
    uint32_t slot_idx;
    uint32_t prompt_len;
    uint32_t prefill_done;
    uint32_t seq_len;
    uint32_t max_new_toks;
    uint32_t gen_toks;
    uint32_t draft_b;
    uint32_t radix_tail_node;
    uint32_t radix_hit_pages;
    uint32_t n_pages_alloc;
    uint32_t pending_toks;
    uint32_t last_tok_start;
    uint32_t flags;
    uint32_t *tok_buf_ptr;
    uint64_t admit_step;
    uint32_t draft_toks[8];
    uint32_t committed_pages;
    uint32_t _pad[3];
} SchedReq;

typedef struct {
    uint32_t M_total;
    uint32_t M_pad16;
    uint32_t n_decode_reqs;
    uint32_t n_prefill_reqs;
    uint32_t n_decode_toks;
    uint32_t n_prefill_toks;
    uint32_t n_lmhead_toks;
    uint32_t n_attn_tiles;
    uint32_t preempted_count;
    uint32_t _pad0;
    uint64_t *tok_meta_ptr;
    void     *attn_tiles_ptr;
    uint32_t *q_offsets_ptr;
    uint32_t *seq_lens_ptr;
    uint32_t req_slots[SCHED_MAX_REQS];
    uint32_t req_tok_start[SCHED_MAX_REQS];
    uint32_t req_tok_count[SCHED_MAX_REQS];
} SchedBatch;

typedef struct {
    SchedReq *reqs;
    uint32_t *bt_full;
    uint32_t *bt_swa;
    void     *full_pool;
    void     *swa_pool;
    void     *radix;
    uint32_t  max_reqs;
    uint32_t  max_pages_req;
    uint32_t  token_budget;
    uint32_t  default_draft_b;
    uint32_t  n_active;
    uint32_t  n_waiting;
    uint32_t  n_finished_total;
    uint32_t  n_preemptions;
    uint64_t  step_counter;
    uint64_t  stat_radix_hits;
    uint64_t  stat_prefill_toks;
    uint64_t  stat_decode_toks;
    uint64_t  stat_swa_evicted;
    uint64_t  stat_radix_commits;
} Scheduler;

typedef struct {
    const uint32_t *tok_ids;
    const uint64_t *tok_meta;
    const void     *attn_tiles;
    const uint32_t *bt_full;
    const uint32_t *bt_swa;
    uint32_t       *out_preds;
    uint32_t        M;
    uint32_t        n_tiles;
    uint32_t        max_reqs;
    uint32_t        max_pages_req;
    uint32_t        capture_taps;
    uint32_t        lm_start_tok;
    uint64_t        n_decode_reqs;
    const uint32_t *lm_row_idx;
    uint32_t        n_lm;
    uint32_t        _pad_lm;
} CbFwdArgs;

typedef struct {
    const uint32_t *ctx_src_idx;
    const uint64_t *ctx_tok_meta;
    const uint32_t *cur_toks;
#ifdef MS_SPX_TP4
    const uint64_t *req_slots;
    const uint64_t *req_base_pos;
#else
    const uint32_t *req_slots;
    const uint32_t *req_base_pos;
#endif
    uint32_t       *out_draft_ids;
    uint32_t        n_ctx;
    uint32_t        c_draft;
} CbDfArgs;

_Static_assert(sizeof(ConnMeta) == 72, "ConnMeta size mismatch");
_Static_assert(sizeof(CbReqState) == 44, "CbReqState size mismatch");
_Static_assert(sizeof(SchedReq) == 128, "SchedReq size mismatch");
_Static_assert(sizeof(Scheduler) == 128, "Scheduler size mismatch");
_Static_assert(sizeof(CbFwdArgs) == 96, "CbFwdArgs size mismatch");
_Static_assert(sizeof(CbDfArgs) == 56, "CbDfArgs size mismatch");

/* --- Symbols exported by muse_serve_816b.o (-DMUSE_SERVE_TEST_EXPORTS) --- */
extern void       sv_reset_cache(void);
extern void       sv_cb_run_engine(void);
extern Scheduler  sv_cb_sched;
extern uint8_t    sv_cb_radix[];
extern SchedBatch sv_cb_batch;
extern SchedReq   sv_cb_sched_reqs[SV_SCHED_MAX_REQS];
extern CbReqState sv_cb_req_st[SV_SCHED_MAX_REQS];
extern ConnMeta   sv_conns[SV_MAX_CONNS];
#ifdef MS_SPX_TP4
extern uint32_t  *sv_tok_bufs_ptr;
static inline uint32_t *sv_tok_buf_conn0(void) { return sv_tok_bufs_ptr; }
#else
extern uint32_t   sv_tok_bufs[SV_MAX_CONNS * SV_MAX_TOTAL_TOKS];
static inline uint32_t *sv_tok_buf_conn0(void) { return sv_tok_bufs; }
#endif
extern uint64_t   sv_cb_tok_meta[];
extern uint8_t    sv_cb_attn_tiles[];
extern int32_t    sv_cb_active_cnt;
extern uint32_t   sv_cb_reserved_pages;
extern uint32_t   sv_stop_flag;

extern int32_t    sched_preempt_req(Scheduler *s, uint32_t slot_idx);
extern uint32_t   radix_evict_lru(void *tree, uint32_t need_full, uint32_t need_swa);

/* --- Externs required by muse_serve_816b.o --- */
uint64_t g_n_gpus = 1;
const char *g_dflash2_dir = NULL;
const char *g_kern_dir = "";
uint64_t g_vocab_per_gpu = 32768;
uint64_t g_argmax_vals = 0;
uint64_t g_argmax_ids = 0;
uint32_t g_draft_len = 8;
void (*cb_df_overlap_fn)(void) = NULL;
uint32_t g_prof_on = 0;
uint32_t g_prof_step = 0;
uint32_t g_prof_tag = 0;
void prof_host_begin(void) {}
void prof_host_end(void) {}

void muse_forward_token(void) {}
void muse_forward_b8(void) {}
void muse_serve_reset_lamport(void) {}
void muse_serve_get_logits_local(void) {}
void muse_print_str(const char *s) { (void)s; }
void muse_print_dec(uint64_t v) { (void)v; }
void df_draft_b8(void) {}
void muse_prefill_init(void) {}
void muse_prefill_chunked_816b(void) {}
void muse_prefill_set_df_committed_pos(void) {}
void muse_cb_init(void) {}
uint64_t kfd_mgpu_alloc_vram(void) { return 0; }
uint64_t kfd_mgpu_alloc_shared(uint64_t size) {
    return (uint64_t)(uintptr_t)calloc(1, (size_t)size);
}
void kfd_mgpu_enqueue(void) {}
void kfd_mgpu_sync_all(void) {}
int64_t plasm_http_listen_tcp(uint32_t port, uint16_t *out_port) { (void)port; (void)out_port; return -1; }
int64_t plasm_sys_epoll_create1(int flags) { (void)flags; return 3; }
int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *ev) { (void)epfd; (void)op; (void)fd; (void)ev; return 0; }
int64_t plasm_sys_accept4(int fd, void *a, void *b, int f) { (void)fd; (void)a; (void)b; (void)f; return -11; }
int64_t plasm_sys_setsockopt(int fd, int l, int n, void *v, int len) { (void)fd; (void)l; (void)n; (void)v; (void)len; return 0; }
int64_t plasm_sys_read(int fd, void *buf, size_t n) { (void)fd; (void)buf; (void)n; return -11; }
int64_t plasm_sys_close(int fd) { (void)fd; return 0; }
uint32_t cb_v16_atom_min_kv = 0;
void muse_cb_atom_reap_slots(void) {}
void muse_cb_atom_release_slot(void) {}
void muse_cb_atom_reset_pool(void) {}
int muse_cb_atom_swa_sync_and_repack(void) { return 0; }
int muse_cb_atom_sync_and_repack(void) { return 0; }
void muse_cb_print_v16_stats(void) {}

/* --- Deterministic mock engine state --- */
#define MOCK_FD 42
#define SSE_CAP 131072

typedef struct {
    uint32_t prompt_len;
    uint32_t max_tokens;
    int      preempt_mode;      /* 0=none, 1=before_tok0, 2=emitted1_gen0, 3=after_N */
    uint32_t preempt_after_n;   /* target emitted count for mode 3 */
    int      evict_radix_on_preempt;
    int      preempt_done;
    uint32_t resume_prefill_chunks;
    uint64_t saved_ttft_ns;
    int      had_error;
    char     err_msg[512];

    char     sse_buf[SSE_CAP];
    size_t   sse_len;
    uint32_t fwd_calls;
    uint32_t df_calls;
} MockState;

static MockState g_mock;

static void mock_fail(const char *msg) {
    if (!g_mock.had_error) {
        g_mock.had_error = 1;
        snprintf(g_mock.err_msg, sizeof(g_mock.err_msg), "%s", msg);
    }
}

/* Deterministic token sequence: pos p -> 1000 + p (strictly unique per position) */
static uint32_t expected_tok(uint32_t pos) {
    return 1000u + pos;
}

int64_t plasm_http_write_all(int fd, const void *buf, size_t len) {
    if (fd == MOCK_FD && len > 0) {
        if (g_mock.sse_len + len < SSE_CAP) {
            memcpy(g_mock.sse_buf + g_mock.sse_len, buf, len);
            g_mock.sse_len += len;
            g_mock.sse_buf[g_mock.sse_len] = '\0';
        } else {
            mock_fail("SSE capture buffer overflow");
        }
    }
    return (int64_t)len;
}

/* Called at the start of every iteration of sv_cb_drain_loop (right before sched_build_batch). */
int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout) {
    (void)epfd; (void)events; (void)maxevents; (void)timeout;
    if (g_mock.preempt_mode == 0 || g_mock.preempt_done) {
        return 0;
    }

    /* Check slot 0 at exact step boundaries (after previous step completed). */
    SchedReq *r = &sv_cb_sched_reqs[0];
    CbReqState *st = &sv_cb_req_st[0];
    if (st->conn_idx < 0) return 0;

    int should_preempt = 0;
    if (g_mock.preempt_mode == 1) {
        /* Case 1: Preempt before the first token (mid-prefill: prefill_done > 0, emitted == 0) */
        if (r->state == REQ_STATE_PREFILLING && r->prefill_done > 0 && st->emitted == 0) {
            should_preempt = 1;
        }
    } else if (g_mock.preempt_mode == 2) {
        /* Case 2: Preempt right after first token emitted (emitted == 1, gen_toks == 0) */
        if (r->state == REQ_STATE_DECODING && st->emitted == 1 && r->gen_toks == 0) {
            g_mock.saved_ttft_ns = st->ttft_ns;
            should_preempt = 1;
        }
    } else if (g_mock.preempt_mode == 3) {
        /* Case 3/4: Preempt after N emitted tokens (emitted >= N, gen_toks == emitted - 1) */
        if (r->state == REQ_STATE_DECODING && st->emitted >= g_mock.preempt_after_n &&
            st->emitted < g_mock.max_tokens) {
            g_mock.saved_ttft_ns = st->ttft_ns;
            should_preempt = 1;
        }
    }

    if (should_preempt) {
        int32_t rc = sched_preempt_req(&sv_cb_sched, 0);
        if (rc != 0) {
            mock_fail("sched_preempt_req returned error");
        }
        if (g_mock.evict_radix_on_preempt) {
            /* Simulate VRAM pressure evicting the preempted request's Radix pages
             * so resume must recompute KV across multiple prefill chunks! */
            radix_evict_lru(sv_cb_radix, 1000000u, 1000000u);
        }
        g_mock.preempt_done = 1;
    }
    return 0;
}

int32_t muse_cb_forward_816b(CbFwdArgs *args) {
    g_mock.fwd_calls++;
    if (g_mock.fwd_calls > 500) {
        mock_fail("Exceeded 500 forward steps (possible infinite loop)");
        sv_stop_flag = 1;
        return -1;
    }

    /* Track resumed prefill chunks */
    if (g_mock.preempt_done && sv_cb_sched_reqs[0].state == REQ_STATE_PREFILLING) {
        if (g_mock.preempt_mode == 1 && !g_mock.evict_radix_on_preempt &&
            sv_cb_sched_reqs[0].radix_hit_pages != 1)
            mock_fail("expected a warm 16-token replay hit after cold admission");
        g_mock.resume_prefill_chunks++;
    }

    /* 1. Verify every input token at (slot, seq_pos) matches deterministic ground truth */
    for (uint32_t m = 0; m < args->M; m++) {
        uint64_t meta = args->tok_meta[m];
        uint32_t seq_pos = (uint32_t)(meta & 0xFFFFFFFFu);
        uint32_t slot = (uint32_t)(meta >> 32);
        SchedReq *r = &sv_cb_sched_reqs[slot];
        uint32_t got_tok = args->tok_ids[m];
        /* For DFlash2 B=8 verify rows, row 0 (pos == r->seq_len) must match expected_tok(pos);
         * speculative rows 1..7 may intentionally mismatch to test partial accept! */
        if (r->state == REQ_STATE_PREFILLING || seq_pos == r->seq_len) {
            uint32_t exp = expected_tok(seq_pos);
            if (got_tok != exp) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "Wrong input tok at slot=%u state=%u seq_pos=%u: got=%u expected=%u",
                         slot, r->state, seq_pos, got_tok, exp);
                mock_fail(msg);
                sv_stop_flag = 1;
                return -1;
            }
        }
    }

    /* 2. Verify selective LM head rows (.sel_lm_lp contract):
     *    - Never request LM head for a PREFILLING row when emitted > 0 (resumed after preemption)
     *    - Never request LM head for an intermediate PREFILLING row before prompt_len - 1 */
    if (args->out_preds != NULL) {
        uint32_t n_rows = (args->lm_row_idx != NULL) ? args->n_lm : args->M;
        for (uint32_t k = 0; k < n_rows; k++) {
            uint32_t row = (args->lm_row_idx != NULL) ? args->lm_row_idx[k] : k;
            uint64_t meta = args->tok_meta[row];
            uint32_t seq_pos = (uint32_t)(meta & 0xFFFFFFFFu);
            uint32_t slot = (uint32_t)(meta >> 32);
            SchedReq *r = &sv_cb_sched_reqs[slot];
            CbReqState *st = &sv_cb_req_st[slot];
            if (r->state == REQ_STATE_PREFILLING) {
                if (st->emitted > 0) {
                    char msg[256];
                    snprintf(msg, sizeof(msg),
                             ".sel_lm_lp requested LM head during resumed prefill (seq_pos=%u emitted=%u gen_toks=%u)",
                             seq_pos, st->emitted, r->gen_toks);
                    mock_fail(msg);
                    sv_stop_flag = 1;
                    return -1;
                }
                if (seq_pos + 1 < r->prompt_len + r->gen_toks) {
                    char msg[256];
                    snprintf(msg, sizeof(msg),
                             ".sel_lm_lp requested LM head too early (seq_pos=%u target=%u)",
                             seq_pos, r->prompt_len + r->gen_toks);
                    mock_fail(msg);
                    sv_stop_flag = 1;
                    return -1;
                }
            }
            args->out_preds[row] = expected_tok(seq_pos + 1);
        }
    }
    return 0;
}

int32_t muse_cb_dflash2_step(CbDfArgs *args) {
    g_mock.df_calls++;
    if (cb_df_overlap_fn) cb_df_overlap_fn();

    for (uint32_t c = 0; c < args->c_draft; c++) {
        uint32_t slot = (uint32_t)(args->req_slots[c] & 0xFFu);
#ifdef MS_SPX_TP4
        uint32_t base_pos = (uint32_t)(args->req_base_pos[c] & 0xFFFFFFFFu);
#else
        uint32_t base_pos = args->req_base_pos[c] & 0xFFFFu;
#endif
        uint32_t cur_tok = args->cur_toks[c];
        SchedReq *r = &sv_cb_sched_reqs[slot];
        uint32_t exp_base = r->prompt_len + r->gen_toks;
        if (base_pos != exp_base) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "DFlash2 base_pos mismatch: got=%u expected=%u (prompt_len=%u gen_toks=%u)",
                     base_pos, exp_base, r->prompt_len, r->gen_toks);
            mock_fail(msg);
            sv_stop_flag = 1;
            return -1;
        }
        uint32_t exp_cur = expected_tok(base_pos);
        if (cur_tok != exp_cur) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "DFlash2 cur_tok mismatch at base_pos=%u: got=%u expected=%u",
                     base_pos, cur_tok, exp_cur);
            mock_fail(msg);
            sv_stop_flag = 1;
            return -1;
        }
        /* Draft 3 matching tokens then mismatch -> deterministic accepted=2 (advances 3 tokens/step) */
        args->out_draft_ids[c * 8 + 0] = cur_tok;
        args->out_draft_ids[c * 8 + 1] = expected_tok(base_pos + 1);
        args->out_draft_ids[c * 8 + 2] = expected_tok(base_pos + 2);
        for (uint32_t k = 3; k < 8; k++) {
            args->out_draft_ids[c * 8 + k] = 999999u + k;
        }
    }
    return 0;
}

typedef struct {
    char     sse[SSE_CAP];
    size_t   sse_len;
    uint32_t toks[256];
    uint32_t total_toks;
    uint32_t emitted;
    uint64_t ttft_ns;
    int      preempt_done;
    uint32_t resume_prefill_chunks;
    int      had_error;
    char     err_msg[512];
} RunResult;

static RunResult run_scenario(
    uint32_t prompt_len,
    uint32_t max_tokens,
    uint32_t token_budget,
    int use_dflash2,
    int preempt_mode,
    uint32_t preempt_after_n,
    int evict_radix_on_preempt
) {
    RunResult res;
    memset(&res, 0, sizeof(res));
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.prompt_len = prompt_len;
    g_mock.max_tokens = max_tokens;
    g_mock.preempt_mode = preempt_mode;
    g_mock.preempt_after_n = preempt_after_n;
    g_mock.evict_radix_on_preempt = evict_radix_on_preempt;

    g_dflash2_dir = use_dflash2 ? "mock_dflash2" : NULL;
    sv_stop_flag = 0;
    sv_cb_active_cnt = 0;
    sv_cb_reserved_pages = 0;

    for (uint32_t i = 0; i < SV_MAX_CONNS; i++) {
        sv_conns[i].fd = -1;
        sv_conns[i].state = CONN_FREE;
    }

    sv_reset_cache();
    for (uint32_t i = 0; i < SV_SCHED_MAX_REQS; ++i)
        if (sv_cb_req_st[i].conn_idx != -1)
            mock_fail("wrong slot stride after reset");
    sv_cb_sched.token_budget = token_budget;
    sv_cb_batch.tok_meta_ptr = sv_cb_tok_meta;
    sv_cb_batch.attn_tiles_ptr = sv_cb_attn_tiles;
    sv_cb_batch.q_offsets_ptr = NULL;
    sv_cb_batch.seq_lens_ptr = NULL;

    /* Queue one streaming request in conn 0 */
    ConnMeta *c = &sv_conns[0];
    memset(c, 0, sizeof(*c));
    c->fd = MOCK_FD;
    c->state = CONN_QUEUED;
    c->is_chat = 1;
    c->is_stream = 1;
    c->is_fsm = 0;
    c->max_tokens = max_tokens;
    c->prompt_len = prompt_len;
    c->sched_slot = -1;
    c->req_id = 777;
    c->t_start_ns = 1;
    c->ignore_eos = 1;

    uint32_t *tb = sv_tok_buf_conn0();
    for (uint32_t p = 0; p < prompt_len; p++) {
        tb[p] = expected_tok(p);
    }
    for (uint32_t p = prompt_len; p < prompt_len + max_tokens + 16; p++) {
        tb[p] = 0xDEADBEEFu;
    }

    sv_cb_run_engine();
    if (c->radix_hit_toks || sv_cb_req_st[0].skip_toks)
        mock_fail("cold admission usage changed after preemption");

    res.sse_len = g_mock.sse_len;
    memcpy(res.sse, g_mock.sse_buf, g_mock.sse_len + 1);
    res.total_toks = prompt_len + max_tokens;
    memcpy(res.toks, tb, res.total_toks * sizeof(uint32_t));
    res.emitted = sv_cb_req_st[0].emitted;
    res.ttft_ns = sv_cb_req_st[0].ttft_ns;
    res.preempt_done = g_mock.preempt_done;
    res.resume_prefill_chunks = g_mock.resume_prefill_chunks;
    res.had_error = g_mock.had_error;
    memcpy(res.err_msg, g_mock.err_msg, sizeof(res.err_msg));
    return res;
}

static size_t sse_token_stream_prefix_len(const char *sse, size_t len) {
    /* Compare all emitted token SSE chunks + HTTP header byte-for-byte up to the
     * final finish_reason/usage summary chunk (usage counters
     * are checked separately against the initial cold admission). */
    const char *fin = strstr(sse, "\"finish_reason\":\"");
    if (!fin) return len;
    return (size_t)(fin - sse);
}

static int check_matches_baseline(const char *name, const RunResult *base, const RunResult *got, int expect_preempt, int check_ttft) {
    if (got->had_error) {
        fprintf(stderr, "FAIL [%s]: mock engine error: %s\n", name, got->err_msg);
        return 1;
    }
    if (expect_preempt && !got->preempt_done) {
        fprintf(stderr, "FAIL [%s]: expected preemption did not trigger!\n", name);
        return 1;
    }
    if (got->emitted != base->emitted) {
        fprintf(stderr, "FAIL [%s]: emitted=%u != baseline=%u\n", name, got->emitted, base->emitted);
        return 1;
    }
    size_t base_pref = sse_token_stream_prefix_len(base->sse, base->sse_len);
    size_t got_pref = sse_token_stream_prefix_len(got->sse, got->sse_len);
    if (got_pref != base_pref || memcmp(got->sse, base->sse, base_pref) != 0) {
        fprintf(stderr, "FAIL [%s]: public SSE token stream differs from baseline (got=%zu, base=%zu)\n",
                name, got_pref, base_pref);
        return 1;
    }
    if (!strstr(got->sse + got_pref, "data: [DONE]")) {
        fprintf(stderr, "FAIL [%s]: missing final [DONE] marker in SSE stream\n", name);
        return 1;
    }
    for (uint32_t p = 0; p < base->total_toks; p++) {
        if (got->toks[p] != base->toks[p]) {
            fprintf(stderr, "FAIL [%s]: tok_buf[%u]=%u != baseline=%u\n",
                    name, p, got->toks[p], base->toks[p]);
            return 1;
        }
    }
    if (check_ttft && g_mock.saved_ttft_ns != 0 && got->ttft_ns != g_mock.saved_ttft_ns) {
        fprintf(stderr, "FAIL [%s]: ttft_ns overwritten after resume (got=%llu, saved=%llu)\n",
                name, (unsigned long long)got->ttft_ns, (unsigned long long)g_mock.saved_ttft_ns);
        return 1;
    }
    printf("  PASS [%s]: public SSE token stream exact (%zu bytes), tok_buf[0..%u] exact, emitted=%u\n",
           name, got_pref, base->total_toks - 1, got->emitted);
    return 0;
}

int main(void) {
    int fails = 0;
    printf("=== muse_serve_816b.asm + scheduler.asm Preemption/Resume Contract Tests ===\n");

    for (int df = 0; df <= 1; df++) {
        const char *mode = df ? "DFlash2-B8" : "B1";
        char label[128];

        /* Prompt=24, max_tokens=20, budget=12 -> initial prefill takes 2 chunks (12+12),
         * and multi-chunk resume after N tokens crosses prompt_len cleanly. */
        RunResult base = run_scenario(24, 20, 12, df, 0, 0, 0);
        if (base.had_error || base.emitted != 20) {
            fprintf(stderr, "FAIL [%s baseline]: err=%d (%s) emitted=%u\n",
                    mode, base.had_error, base.err_msg, base.emitted);
            return 1;
        }
        /* Sanity check baseline tok_buf */
        for (uint32_t p = 0; p < 44; p++) {
            if (base.toks[p] != expected_tok(p)) {
                fprintf(stderr, "FAIL [%s baseline]: tok[%u]=%u\n", mode, p, base.toks[p]);
                return 1;
            }
        }
        printf("Baseline [%s]: OK (SSE=%zu bytes, emitted=%u)\n", mode, base.sse_len, base.emitted);

        /* Case 1: Preemption before first token (emitted == 0, gen_toks == 0) */
        snprintf(label, sizeof(label), "%s / case1: preempt before tok0", mode);
        RunResult c1 = run_scenario(24, 20, 12, df, 1, 0, 1);
        fails += check_matches_baseline(label, &base, &c1, 1, 0);

        /* Keep one committed 16-token page before replay, with no emitted token. */
        snprintf(label, sizeof(label), "%s / case1b: warm replay before tok0", mode);
        RunResult cold = run_scenario(24, 20, 16, df, 0, 0, 0);
        RunResult warm = run_scenario(24, 20, 16, df, 1, 0, 0);
        fails += check_matches_baseline(label, &cold, &warm, 1, 0);

        /* Case 2: Preemption with emitted == 1 and gen_toks == 0 */
        snprintf(label, sizeof(label), "%s / case2: preempt emitted=1 gen_toks=0", mode);
        RunResult c2 = run_scenario(24, 20, 12, df, 2, 0, 1);
        fails += check_matches_baseline(label, &base, &c2, 1, 1);

        /* Case 3: Preemption after N=5 tokens (single-chunk resume with budget=64) */
        RunResult base_big = run_scenario(24, 20, 64, df, 0, 0, 0);
        snprintf(label, sizeof(label), "%s / case3: preempt after N=5 (1-chunk resume)", mode);
        RunResult c3 = run_scenario(24, 20, 64, df, 3, 5, 0);
        fails += check_matches_baseline(label, &base_big, &c3, 1, 1);

        /* Case 4: Multi-chunk prefill after resume (prompt=24, N=13 -> target=36, budget=12 -> 3 chunks!) */
        snprintf(label, sizeof(label), "%s / case4: preempt after N=13 (3-chunk resume crossing prompt_len)", mode);
        RunResult c4 = run_scenario(24, 20, 12, df, 3, 13, 1);
        if (!c4.had_error && c4.resume_prefill_chunks < 3) {
            fprintf(stderr, "FAIL [%s]: expected >=3 resume prefill chunks, got %u\n",
                    label, c4.resume_prefill_chunks);
            fails++;
        }
        fails += check_matches_baseline(label, &base, &c4, 1, 1);
    }

    if (fails == 0) {
        printf("=== ALL 10 MUSE SERVE PREEMPTION/RESUME CONTRACT TESTS PASSED ===\n");
    } else {
        fprintf(stderr, "=== %d PREEMPTION/RESUME CONTRACT TESTS FAILED ===\n", fails);
    }
    return fails ? 1 : 0;
}
