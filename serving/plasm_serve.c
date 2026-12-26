// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/plasm_serve.c
 *
 * Serving RFC Phases 4 & 5:
 *   Minimal OpenAI-Compatible HTTP/1.1 + SSE Server over zero-libc epoll
 *   (http_epoll.o) wired directly to paged_kv.o, radix_tree.o, scheduler.o,
 *   and pluggable GPU backend hooks (scatter, paged/mixed GQA, FSM argmax).
 */
#define _GNU_SOURCE
#include "plasm_serve.h"

#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- Generic VRAM allocation flags passed to PlasmServeBackend.alloc_vram --- */
#define KFD_MEM_VRAM            0x00000001u
#define KFD_MEM_NO_SUBSTITUTE   0x10000000u
#define KFD_MEM_PUBLIC          0x20000000u
#define KFD_MEM_WRITABLE        0x80000000u
#define KFD_ALLOC_VRAM_PUBLIC   (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)

/* --- Linux epoll constants (x86-64 ABI) --- */
#define PLASM_EPOLL_CLOEXEC     0x00080000
#define PLASM_EPOLL_CTL_ADD     1
#define PLASM_EPOLL_CTL_DEL     2
#define PLASM_EPOLLIN           0x00000001u
#define PLASM_EPOLLERR          0x00000008u
#define PLASM_EPOLLHUP          0x00000010u
#define PLASM_SOCK_NONBLOCK     0x00000800
#define PLASM_SOCK_CLOEXEC      0x00080000
#define PLASM_EAGAIN            11
#define PLASM_EINTR             4

typedef struct __attribute__((packed)) {
    uint32_t events;
    uint64_t data;
} PlasmEpollEvent;

/* --- Serving Phase 1-3 NASM Structs --- */
#define KV_PAGE_SIZE            16u
#define RADIX_NULL              0xFFFFFFFFu
#define REQ_STATE_FREE          0u
#define REQ_STATE_WAITING       1u
#define REQ_STATE_PREFILLING    2u
#define REQ_STATE_DECODING      3u
#define REQ_STATE_FINISHED      4u
#define SCHED_MAX_REQS          128u
#define SCHED_MAX_BATCH_TOKS    2048u
#define SCHED_MAX_ATTN_TILES    512u
#define SERVE_MAX_PAGES_REQ     256u
#define SERVE_Q_HEADS           16u
#define SERVE_KV_HEADS          2u
#define SERVE_HEAD_DIM          64u
#define SERVE_VOCAB_LOCAL       1024u   /* 32 u32 words per token for fast serving demo */
#define SERVE_V_WORDS           ((SERVE_VOCAB_LOCAL + 31u) >> 5)

typedef struct {
    uint32_t *free_stack;
    uint16_t *ref_cnt;
    uint32_t  num_pages;
    uint32_t  free_top;
    uint32_t  alloc_count;
    uint32_t  _pad;
} KvPool;

typedef struct {
    void     *nodes;
    void     *hash_tbl;
    uint32_t *tok_arena;
    uint32_t *node_free_stack;
    KvPool   *full_pool;
    KvPool   *swa_pool;
    uint32_t  max_nodes;
    uint32_t  hash_cap;
    uint32_t  hash_mask;
    uint32_t  node_free_top;
    uint32_t  live_nodes;
    uint32_t  lru_head;
    uint32_t  lru_tail;
    uint32_t  lru_count;
    uint64_t  access_step;
    uint32_t  hash_tombstones;
    uint32_t  hash_entries;
    uint64_t  stat_hits;
    uint64_t  stat_lookups;
    uint64_t  stat_evictions;
    uint64_t  _pad;
} RadixTree;

typedef struct {
    uint32_t tok_offset;
    uint32_t seq_pos;
    uint32_t req_slot;
    uint32_t tile_m;
} AttnTileDesc;

typedef struct {
    void      *reqs;
    uint32_t  *bt_full;
    uint32_t  *bt_swa;
    KvPool    *full_pool;
    KvPool    *swa_pool;
    RadixTree *radix;
    uint32_t   max_reqs;
    uint32_t   max_pages_req;
    uint32_t   token_budget;
    uint32_t   default_draft_b;
} SchedConfig;

typedef struct {
    uint64_t  req_id;
    uint32_t  state;
    uint32_t  slot_idx;
    uint32_t  prompt_len;
    uint32_t  prefill_done;
    uint32_t  seq_len;
    uint32_t  max_new_toks;
    uint32_t  gen_toks;
    uint32_t  draft_b;
    uint32_t  radix_tail_node;
    uint32_t  radix_hit_pages;
    uint32_t  n_pages_alloc;
    uint32_t  pending_toks;
    uint32_t  last_tok_start;
    uint32_t  flags;
    uint32_t *tok_buf_ptr;
    uint64_t  admit_step;
    uint32_t  draft_toks[8];
    uint32_t  committed_pages;
    uint32_t  _pad[3];
} SchedReq;

typedef struct {
    uint32_t      M_total;
    uint32_t      M_pad16;
    uint32_t      n_decode_reqs;
    uint32_t      n_prefill_reqs;
    uint32_t      n_decode_toks;
    uint32_t      n_prefill_toks;
    uint32_t      n_lmhead_toks;
    uint32_t      n_attn_tiles;
    uint32_t      preempted_count;
    uint32_t      _pad0;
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

_Static_assert(sizeof(AttnTileDesc) == 16,  "AttnTileDesc size mismatch");
_Static_assert(sizeof(SchedConfig)  == 64,  "SchedConfig size mismatch");
_Static_assert(sizeof(SchedReq)     == 128, "SchedReq size mismatch");
_Static_assert(sizeof(Scheduler)    == 128, "Scheduler size mismatch");

extern void     kv_pool_init(KvPool *pool, uint32_t num_pages, void *mem_arena);
extern uint32_t kv_pool_free_count(const KvPool *pool);
extern int32_t  radix_init(RadixTree *tree, uint32_t max_nodes, uint32_t hash_cap,
                           void *arena_mem, KvPool *full_pool, KvPool *swa_pool);
extern uint32_t radix_evict_lru(RadixTree *tree, uint32_t need_full, uint32_t need_swa);
extern int32_t  sched_init(Scheduler *s, const SchedConfig *cfg);
extern int32_t  sched_submit_req(Scheduler *s, uint64_t req_id, const uint32_t *tok_buf,
                                 uint32_t prompt_len, uint32_t max_new_toks, uint32_t draft_b);
extern uint32_t sched_build_batch(Scheduler *s, SchedBatch *batch);
extern int32_t  sched_step_complete(Scheduler *s, uint32_t slot_idx, uint32_t accepted_len, uint32_t is_eos);
extern void     sched_reap_finished(Scheduler *s, uint32_t slot_idx);

/* --- GPU Kernargs --- */
typedef struct __attribute__((packed)) {
    uint64_t k_in, v_in, k_pool, v_pool, tok_meta_ptr, block_table_ptr;
    uint32_t M, kv_heads_pg, max_pages_req, page_idx_mask;
} KA_Scatter;

typedef struct __attribute__((packed)) {
    uint64_t out_bf16, q_rot, k_pool, v_pool, attn_gate;
    uint32_t max_pages_req, n_tiles, is_full_attn, q_heads_pg, kv_heads_pg, page_idx_mask;
    uint64_t out_f32, block_table_ptr, attn_tiles_ptr, _pad;
} KA_GqaMixed;

typedef struct __attribute__((packed)) {
    uint64_t out_val;
    uint64_t out_idx;
    uint64_t sk_partials;
    uint32_t vocab_local;
    uint32_t vocab_offset;
    uint32_t B;
    uint32_t split_k;
    uint64_t fsm_bitmask_ptr;
} KA_LmheadFsm;

/* --- JSON Object FSM Grammar (Deterministic Byte-Level DFA) ---
 * Produces strictly valid JSON objects: {"ok":1,"engine":"plasm"}
 * Every step builds a real u32[SERVE_V_WORDS] bitmask where only the
 * grammatically valid next ASCII tokens have bit=1, and k_lmhead_reduce_softcap_argmax_fsm
 * selects the top-scoring allowed token in hardware
 */
typedef enum {
    FSM_NONE = 0,
    FSM_JSON_START = 1,      /* '{' */
    FSM_JSON_KEY_OPEN,       /* '"' */
    FSM_JSON_KEY_CHARS,      /* [a-z] or '"' */
    FSM_JSON_COLON,          /* ':' */
    FSM_JSON_VAL_OPEN,       /* '"' or [0-9] */
    FSM_JSON_VAL_STR_CHARS,  /* [a-z0-9_] or '"' */
    FSM_JSON_VAL_NUM_CHARS,  /* [0-9] or ',' or '}' */
    FSM_JSON_AFTER_VAL,      /* ',' or '}' */
    FSM_JSON_DONE            /* EOS */
} FsmState;

static void fsm_set_bit(uint32_t *mask, uint32_t tok) {
    if (tok < SERVE_VOCAB_LOCAL) {
        mask[tok >> 5] |= (1u << (tok & 31u));
    }
}

static void fsm_build_mask(FsmState st, uint32_t step_in_field, uint32_t *mask) {
    memset(mask, 0, SERVE_V_WORDS * sizeof(uint32_t));
    switch (st) {
    case FSM_JSON_START:
        fsm_set_bit(mask, (uint32_t)'{');
        break;
    case FSM_JSON_KEY_OPEN:
        fsm_set_bit(mask, (uint32_t)'"');
        break;
    case FSM_JSON_KEY_CHARS:
        if (step_in_field < 2u) {
            for (uint32_t c = 'a'; c <= 'z'; c++) fsm_set_bit(mask, c);
        } else {
            fsm_set_bit(mask, (uint32_t)'"');
        }
        break;
    case FSM_JSON_COLON:
        fsm_set_bit(mask, (uint32_t)':');
        break;
    case FSM_JSON_VAL_OPEN:
        fsm_set_bit(mask, (uint32_t)'"');
        for (uint32_t c = '1'; c <= '9'; c++) fsm_set_bit(mask, c);
        break;
    case FSM_JSON_VAL_STR_CHARS:
        if (step_in_field < 4u) {
            for (uint32_t c = 'a'; c <= 'z'; c++) fsm_set_bit(mask, c);
        } else {
            fsm_set_bit(mask, (uint32_t)'"');
        }
        break;
    case FSM_JSON_VAL_NUM_CHARS:
        if (step_in_field < 2u) {
            for (uint32_t c = '0'; c <= '9'; c++) fsm_set_bit(mask, c);
        } else {
            fsm_set_bit(mask, (uint32_t)'}');
        }
        break;
    case FSM_JSON_AFTER_VAL:
        fsm_set_bit(mask, (uint32_t)'}');
        break;
    case FSM_JSON_DONE:
    default:
        fsm_set_bit(mask, (uint32_t)' ');
        break;
    }
}

static FsmState fsm_advance(FsmState st, uint32_t tok, uint32_t *step_in_field) {
    switch (st) {
    case FSM_JSON_START:
        *step_in_field = 0;
        return (tok == '{') ? FSM_JSON_KEY_OPEN : FSM_JSON_DONE;
    case FSM_JSON_KEY_OPEN:
        *step_in_field = 0;
        return (tok == '"') ? FSM_JSON_KEY_CHARS : FSM_JSON_DONE;
    case FSM_JSON_KEY_CHARS:
        if (tok == '"') { *step_in_field = 0; return FSM_JSON_COLON; }
        (*step_in_field)++;
        return FSM_JSON_KEY_CHARS;
    case FSM_JSON_COLON:
        *step_in_field = 0;
        return (tok == ':') ? FSM_JSON_VAL_OPEN : FSM_JSON_DONE;
    case FSM_JSON_VAL_OPEN:
        *step_in_field = 1;
        if (tok == '"') { *step_in_field = 0; return FSM_JSON_VAL_STR_CHARS; }
        return FSM_JSON_VAL_NUM_CHARS;
    case FSM_JSON_VAL_STR_CHARS:
        if (tok == '"') { *step_in_field = 0; return FSM_JSON_AFTER_VAL; }
        (*step_in_field)++;
        return FSM_JSON_VAL_STR_CHARS;
    case FSM_JSON_VAL_NUM_CHARS:
        if (tok == '}') { *step_in_field = 0; return FSM_JSON_DONE; }
        if (tok == ',') { *step_in_field = 0; return FSM_JSON_KEY_OPEN; }
        (*step_in_field)++;
        return FSM_JSON_VAL_NUM_CHARS;
    case FSM_JSON_AFTER_VAL:
        *step_in_field = 0;
        if (tok == ',') return FSM_JSON_KEY_OPEN;
        return FSM_JSON_DONE;
    default:
        return FSM_JSON_DONE;
    }
}

/* --- Connection & Request State --- */
#define MAX_CONNS       128
#define CONN_RX_CAP     16384
#define CONN_OUT_CAP    8192
#define MAX_PROMPT_TOKS 1024

typedef enum {
    CONN_FREE = 0,
    CONN_READING,
    CONN_GENERATING
} ConnState;

typedef struct {
    int       fd;
    ConnState state;
    int       sched_slot;
    uint64_t  req_id;
    int       is_chat;
    int       is_stream;
    int       is_fsm_json;
    FsmState  fsm_state;
    uint32_t  fsm_field_step;
    uint32_t  radix_hit_toks;
    size_t    rx_len;
    char      rx_buf[CONN_RX_CAP];
    size_t    out_len;
    char      out_buf[CONN_OUT_CAP];
    uint32_t  prompt_toks[MAX_PROMPT_TOKS];
    uint32_t  prompt_len;
    uint32_t  max_tokens;
} HttpConn;

struct PlasmServer {
    PlasmServerConfig cfg;
    int               listen_fd;
    int               epfd;
    uint16_t          bound_port;
    atomic_int        stop_flag;
    uint64_t          next_req_id;

    /* Serving Phase 1-3 host arenas */
    void             *full_arena;
    void             *swa_arena;
    void             *radix_arena;
    KvPool            full_pool;
    KvPool            swa_pool;
    RadixTree         radix;
    SchedReq         *reqs;
    uint32_t         *bt_full;
    uint32_t         *bt_swa;
    Scheduler         sched;
    SchedBatch        batch;
    uint64_t         *h_tok_meta;
    AttnTileDesc     *h_attn_tiles;
    uint32_t         *h_q_offsets;
    uint32_t         *h_seq_lens;

    /* HTTP connections */
    HttpConn          conns[MAX_CONNS];
    int               slot_to_conn[SCHED_MAX_REQS];

    /* Stats */
    uint64_t          total_requests;
    uint64_t          completed_requests;
    uint64_t          total_tokens_emitted;
    uint64_t          fsm_constrained_reqs;

    /* GPU VRAM buffers (allocated only when gpu_enabled == 1) */
    uint16_t         *v_k_pool;
    uint16_t         *v_v_pool;
    uint16_t         *v_k_in;
    uint16_t         *v_v_in;
    float            *v_q;
    float            *v_gate;
    uint16_t         *v_out_b;
    uint64_t         *v_meta;
    AttnTileDesc     *v_tiles;
    uint32_t         *v_bt;
    float            *v_lm_sk;       /* [2, MAX_CONNS, SERVE_VOCAB_LOCAL] */
    float            *v_lm_out_val;  /* [MAX_CONNS] */
    uint32_t         *v_lm_out_idx;  /* [MAX_CONNS] */
    uint32_t         *v_fsm_mask;    /* [MAX_CONNS, SERVE_V_WORDS] */
    uint8_t          *v_ka;
};

/* --- Tiny Zero-Alloc JSON Helpers --- */
static const char *find_json_key(const char *body, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int parse_json_int(const char *body, const char *key, int def_val) {
    const char *p = find_json_key(body, key);
    if (!p) return def_val;
    int v = atoi(p);
    return (v > 0) ? v : def_val;
}

static int parse_json_bool(const char *body, const char *key, int def_val) {
    const char *p = find_json_key(body, key);
    if (!p) return def_val;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

/* Extracts all "prompt" or "content" string values concatenated into dst */
static size_t extract_prompt_text(const char *body, int is_chat, char *dst, size_t cap) {
    size_t out = 0;
    const char *key = is_chat ? "\"content\"" : "\"prompt\"";
    size_t klen = strlen(key);
    const char *p = body;
    while ((p = strstr(p, key)) != NULL && out + 2 < cap) {
        p += klen;
        while (*p == ' ' || *p == '\t' || *p == ':') p++;
        if (*p != '"') continue;
        p++;
        if (out > 0 && out + 1 < cap) dst[out++] = '\n';
        while (*p && *p != '"' && out + 1 < cap) {
            if (*p == '\\' && p[1]) { p++; }
            dst[out++] = *p++;
        }
    }
    dst[out] = '\0';
    return out;
}

/* Deterministic byte-level tokenizer (so identical prefixes map 1:1 to identical
 * 16-token RadixAttention pages). Minimum 16 tokens if non-empty. */
static uint32_t tokenize_prompt(const char *text, uint32_t *out_toks, uint32_t max_toks) {
    size_t len = strlen(text);
    uint32_t n = 0;
    for (size_t i = 0; i < len && n < max_toks; i++) {
        out_toks[n++] = (uint32_t)((unsigned char)text[i]);
    }
    if (n == 0) {
        out_toks[0] = (uint32_t)' ';
        n = 1;
    }
    return n;
}

static void json_escape_char(char c, char *dst, size_t *pos, size_t cap) {
    if (*pos + 3 >= cap) return;
    if (c == '"' || c == '\\') {
        dst[(*pos)++] = '\\';
        dst[(*pos)++] = c;
    } else if (c == '\n') {
        dst[(*pos)++] = '\\';
        dst[(*pos)++] = 'n';
    } else if ((unsigned char)c >= 32 && (unsigned char)c < 127) {
        dst[(*pos)++] = c;
    }
}

static void conn_close(PlasmServer *srv, HttpConn *c) {
    if (c->fd >= 0) {
        plasm_sys_epoll_ctl(srv->epfd, PLASM_EPOLL_CTL_DEL, c->fd, NULL);
        plasm_sys_close(c->fd);
        c->fd = -1;
    }
    if (c->sched_slot >= 0 && c->sched_slot < (int)SCHED_MAX_REQS) {
        srv->slot_to_conn[c->sched_slot] = -1;
    }
    c->sched_slot = -1;
    c->state = CONN_FREE;
    c->rx_len = 0;
    c->out_len = 0;
}

static void send_http_json(int fd, int status, const char *status_text, const char *json_body) {
    char hdr[512];
    size_t blen = strlen(json_body);
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, blen);
    plasm_http_write_all(fd, hdr, (uint64_t)hlen);
    plasm_http_write_all(fd, json_body, (uint64_t)blen);
}

static void send_sse_headers(int fd) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    plasm_http_write_all(fd, hdr, sizeof(hdr) - 1);
}

static void send_sse_token(HttpConn *c, char tok_ch) {
    char esc[8];
    size_t elen = 0;
    json_escape_char(tok_ch, esc, &elen, sizeof(esc));
    esc[elen] = '\0';

    char frame[512];
    int n;
    if (c->is_chat) {
        n = snprintf(frame, sizeof(frame),
            "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
            (unsigned long long)c->req_id, esc);
    } else {
        n = snprintf(frame, sizeof(frame),
            "data: {\"id\":\"cmpl-%llu\",\"object\":\"text_completion\","
            "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
            (unsigned long long)c->req_id, esc);
    }
    plasm_http_write_all(c->fd, frame, (uint64_t)n);
}

static void finish_connection(PlasmServer *srv, HttpConn *c) {
    if (c->is_stream) {
        static const char done[] = "data: [DONE]\n\n";
        plasm_http_write_all(c->fd, done, sizeof(done) - 1);
    } else {
        char escaped[CONN_OUT_CAP * 2];
        size_t epos = 0;
        for (size_t i = 0; i < c->out_len && epos + 4 < sizeof(escaped); i++) {
            json_escape_char(c->out_buf[i], escaped, &epos, sizeof(escaped));
        }
        escaped[epos] = '\0';

        char resp[CONN_OUT_CAP * 2 + 512];
        if (c->is_chat) {
            snprintf(resp, sizeof(resp),
                "{\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%zu,\"radix_hit_tokens\":%u},"
                "\"fsm_constrained\":%s}",
                (unsigned long long)c->req_id, escaped,
                c->prompt_len, c->out_len, c->radix_hit_toks,
                c->is_fsm_json ? "true" : "false");
        } else {
            snprintf(resp, sizeof(resp),
                "{\"id\":\"cmpl-%llu\",\"object\":\"text_completion\","
                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%zu,\"radix_hit_tokens\":%u},"
                "\"fsm_constrained\":%s}",
                (unsigned long long)c->req_id, escaped,
                c->prompt_len, c->out_len, c->radix_hit_toks,
                c->is_fsm_json ? "true" : "false");
        }
        send_http_json(c->fd, 200, "OK", resp);
    }
    srv->completed_requests++;
    conn_close(srv, c);
}

static void handle_http_request(PlasmServer *srv, HttpConn *c, const char *body) {
    /* GET /health */
    if (strncmp(c->rx_buf, "GET /health", 11) == 0) {
        char resp[512];
        const char *eng = srv->cfg.engine_name ? srv->cfg.engine_name : "plasm-serve";
        snprintf(resp, sizeof(resp),
            "{\"status\":\"ok\",\"engine\":\"%s\","
            "\"active_reqs\":%u,\"free_full_pages\":%u,\"free_swa_pages\":%u,"
            "\"radix_prefix_hits\":%llu,\"gpu_enabled\":%s}",
            eng,
            srv->sched.n_active,
            kv_pool_free_count(&srv->full_pool),
            kv_pool_free_count(&srv->swa_pool),
            (unsigned long long)srv->sched.stat_radix_hits,
            srv->cfg.gpu_enabled ? "true" : "false");
        send_http_json(c->fd, 200, "OK", resp);
        conn_close(srv, c);
        return;
    }

    int is_chat = (strncmp(c->rx_buf, "POST /v1/chat/completions", 25) == 0);
    int is_cmpl = (strncmp(c->rx_buf, "POST /v1/completions", 20) == 0);
    if (!is_chat && !is_cmpl) {
        send_http_json(c->fd, 404, "Not Found", "{\"error\":\"unknown endpoint\"}");
        conn_close(srv, c);
        return;
    }

    c->is_chat   = is_chat;
    c->is_stream = parse_json_bool(body, "stream", 0);
    c->max_tokens = (uint32_t)parse_json_int(body, "max_tokens", 16);
    if (c->max_tokens > 128u) c->max_tokens = 128u;
    c->is_fsm_json = (strstr(body, "json_object") != NULL);
    c->fsm_state = c->is_fsm_json ? FSM_JSON_START : FSM_NONE;
    c->fsm_field_step = 0;

    char prompt_txt[2048];
    extract_prompt_text(body, is_chat, prompt_txt, sizeof(prompt_txt));
    c->prompt_len = tokenize_prompt(prompt_txt, c->prompt_toks, MAX_PROMPT_TOKS);
    c->req_id = ++srv->next_req_id;
    srv->total_requests++;
    if (c->is_fsm_json) srv->fsm_constrained_reqs++;

    /* Submit to zero-libc scheduler.asm (draft_b=1 for clean token-by-token SSE) */
    int slot = sched_submit_req(&srv->sched, c->req_id, c->prompt_toks, c->prompt_len, c->max_tokens, 1u);
    if (slot < 0) {
        send_http_json(c->fd, 503, "Service Unavailable", "{\"error\":\"scheduler full\"}");
        conn_close(srv, c);
        return;
    }

    c->sched_slot = slot;
    srv->slot_to_conn[slot] = (int)(c - srv->conns);
    c->state = CONN_GENERATING;
    c->out_len = 0;
    c->radix_hit_toks = 0;

    if (c->is_stream) {
        send_sse_headers(c->fd);
    }
}

static void accept_new_conns(PlasmServer *srv) {
    for (;;) {
        int64_t cfd = plasm_sys_accept4(srv->listen_fd, NULL, NULL,
                                        PLASM_SOCK_NONBLOCK | PLASM_SOCK_CLOEXEC);
        if (cfd < 0) break;

        int idx = -1;
        for (int i = 0; i < MAX_CONNS; i++) {
            if (srv->conns[i].state == CONN_FREE) { idx = i; break; }
        }
        if (idx < 0) {
            plasm_sys_close((int)cfd);
            continue;
        }
        HttpConn *c = &srv->conns[idx];
        c->fd = (int)cfd;
        c->state = CONN_READING;
        c->sched_slot = -1;
        c->rx_len = 0;
        c->out_len = 0;

        PlasmEpollEvent ev;
        ev.events = PLASM_EPOLLIN;
        ev.data = (uint64_t)(uint32_t)idx;
        plasm_sys_epoll_ctl(srv->epfd, PLASM_EPOLL_CTL_ADD, c->fd, &ev);
    }
}

static void read_conn_data(PlasmServer *srv, int idx) {
    HttpConn *c = &srv->conns[idx];
    if (c->state != CONN_READING || c->fd < 0) return;

    for (;;) {
        if (c->rx_len + 1 >= CONN_RX_CAP) {
            conn_close(srv, c);
            return;
        }
        int64_t n = plasm_sys_read(c->fd, c->rx_buf + c->rx_len, CONN_RX_CAP - 1 - c->rx_len);
        if (n > 0) {
            c->rx_len += (size_t)n;
            c->rx_buf[c->rx_len] = '\0';
        } else if (n == 0) {
            if (c->rx_len == 0) { conn_close(srv, c); return; }
            break;
        } else {
            if (n == -PLASM_EAGAIN || n == -PLASM_EINTR) break;
            conn_close(srv, c);
            return;
        }
    }

    char *hdr_end = strstr(c->rx_buf, "\r\n\r\n");
    if (!hdr_end) return;

    /* Check Content-Length if present */
    size_t body_off = (size_t)(hdr_end + 4 - c->rx_buf);
    size_t content_len = 0;
    const char *cl = strcasestr(c->rx_buf, "Content-Length:");
    if (cl && cl < hdr_end) {
        content_len = (size_t)strtoul(cl + 15, NULL, 10);
    }
    if (c->rx_len < body_off + content_len) return; /* wait for remaining body bytes */

    handle_http_request(srv, c, c->rx_buf + body_off);
}

/* Deterministic synthetic logits for a decode step (high-scoring ASCII chars + noise
 * so unconstrained produces readable text and FSM-masked produces strictly valid JSON) */
static void fill_step_logits(float *sk0, float *sk1, uint32_t b, uint32_t B,
                             uint64_t req_id, uint32_t step, int is_fsm_json) {
    const char *free_msg = "Plasm zero-libc serving OK! ";
    size_t mlen = strlen(free_msg);
    const char *json_hint = "okstatus";
    for (uint32_t v = 0; v < SERVE_VOCAB_LOCAL; v++) {
        /* Deterministic pseudo-random base logit in [-2.0, +2.0] */
        uint32_t h = (uint32_t)((req_id * 2654435761ULL) ^ ((uint64_t)step * 40503ULL) ^ (v * 1103515245u));
        float base = ((float)(h & 1023u) / 256.0f) - 2.0f;
        if (!is_fsm_json && v == (uint32_t)(unsigned char)free_msg[step % mlen]) {
            base = 12.0f;
        }
        if (is_fsm_json) {
            /* Give some non-JSON characters the highest logits, so the output shows
             * whether the GPU FSM bitmask suppresses them to -inf */
            if (v == (uint32_t)'!' || v == (uint32_t)'?' || v == (uint32_t)'@') base = 25.0f;
            if (v == (uint32_t)(unsigned char)json_hint[step % 8u]) base = 8.0f;
        }
        sk0[(size_t)b * SERVE_VOCAB_LOCAL + v] = base * 0.6f;
        sk1[(size_t)b * SERVE_VOCAB_LOCAL + v] = base * 0.4f;
    }
    (void)B;
}

static void run_scheduler_step(PlasmServer *srv) {
    if (srv->sched.n_active == 0 && srv->sched.n_waiting == 0) return;

    uint32_t M = sched_build_batch(&srv->sched, &srv->batch);
    if (M == 0) return;

    uint32_t n_in = srv->batch.n_decode_reqs + srv->batch.n_prefill_reqs;

    /* Record RadixAttention prefix hit counts on first schedule */
    for (uint32_t k = 0; k < n_in; k++) {
        uint32_t sl = srv->batch.req_slots[k];
        int ci = srv->slot_to_conn[sl];
        if (ci >= 0) {
            srv->conns[ci].radix_hit_toks = srv->reqs[sl].radix_hit_pages * KV_PAGE_SIZE;
        }
    }

    /* Collect decode requests in this batch */
    uint32_t dec_slots[SCHED_MAX_REQS];
    uint32_t n_dec = 0;
    for (uint32_t k = 0; k < n_in; k++) {
        uint32_t sl = srv->batch.req_slots[k];
        if (srv->reqs[sl].state == REQ_STATE_DECODING) {
            dec_slots[n_dec++] = sl;
        }
    }

    uint32_t chosen_toks[SCHED_MAX_REQS];
    memset(chosen_toks, 0, sizeof(chosen_toks));

    const PlasmServeBackend *be = &srv->cfg.backend;
    if (srv->cfg.gpu_enabled && be->enqueue && be->kick_all && be->sync_all) {
        /* 1. Copy batch metadata + block table to VRAM */
        memcpy(srv->v_meta,  srv->h_tok_meta,   (size_t)M * sizeof(uint64_t));
        memcpy(srv->v_tiles, srv->h_attn_tiles, (size_t)srv->batch.n_attn_tiles * sizeof(AttnTileDesc));
        memcpy(srv->v_bt,    srv->bt_full,      (size_t)srv->cfg.max_reqs * SERVE_MAX_PAGES_REQ * sizeof(uint32_t));

        /* 2. Enqueue Paged KV Scatter + Mixed-Batch WMMA GQA via backend */
        KA_Scatter *ks = (KA_Scatter *)(srv->v_ka + 0);
        memset(ks, 0, sizeof(*ks));
        ks->k_in = (uint64_t)srv->v_k_in; ks->v_in = (uint64_t)srv->v_v_in;
        ks->k_pool = (uint64_t)srv->v_k_pool; ks->v_pool = (uint64_t)srv->v_v_pool;
        ks->tok_meta_ptr = (uint64_t)srv->v_meta; ks->block_table_ptr = (uint64_t)srv->v_bt;
        ks->M = M; ks->kv_heads_pg = SERVE_KV_HEADS;
        ks->max_pages_req = SERVE_MAX_PAGES_REQ; ks->page_idx_mask = 0xFFFFFFFFu;

        KA_GqaMixed *km = (KA_GqaMixed *)(srv->v_ka + 256);
        memset(km, 0, sizeof(*km));
        km->out_bf16 = (uint64_t)srv->v_out_b; km->q_rot = (uint64_t)srv->v_q;
        km->k_pool = (uint64_t)srv->v_k_pool; km->v_pool = (uint64_t)srv->v_v_pool;
        km->attn_gate = (uint64_t)srv->v_gate; km->max_pages_req = SERVE_MAX_PAGES_REQ;
        km->n_tiles = srv->batch.n_attn_tiles; km->is_full_attn = 1u;
        km->q_heads_pg = SERVE_Q_HEADS; km->kv_heads_pg = SERVE_KV_HEADS;
        km->page_idx_mask = 0xFFFFFFFFu; km->out_f32 = 0;
        km->block_table_ptr = (uint64_t)srv->v_bt; km->attn_tiles_ptr = (uint64_t)srv->v_tiles;

        __asm__ volatile("sfence" ::: "memory");
        be->enqueue(be->ctx, 0, srv->cfg.kernels.k_scat, ks, M * 32u, 32u, 0u);
        be->enqueue(be->ctx, 0, srv->cfg.kernels.k_mix,  km, (srv->batch.n_attn_tiles * SERVE_KV_HEADS) * 256u, 256u, 18432u);

        /* 3. Enqueue In-Kernel FSM-Bitmasked LM Head Argmax for decode tokens */
        if (n_dec > 0 && srv->cfg.kernels.k_lmhead_fsm) {
            float *sk0 = srv->v_lm_sk;
            float *sk1 = srv->v_lm_sk + (size_t)n_dec * SERVE_VOCAB_LOCAL;
            int any_fsm = 0;
            for (uint32_t d = 0; d < n_dec; d++) {
                uint32_t sl = dec_slots[d];
                int ci = srv->slot_to_conn[sl];
                HttpConn *c = (ci >= 0) ? &srv->conns[ci] : NULL;
                int use_fsm = (c && c->is_fsm_json);
                if (use_fsm) any_fsm = 1;
                fill_step_logits(sk0, sk1, d, n_dec,
                                 c ? c->req_id : 0, srv->reqs[sl].gen_toks, use_fsm);
                uint32_t *mrow = srv->v_fsm_mask + (size_t)d * SERVE_V_WORDS;
                if (use_fsm) {
                    fsm_build_mask(c->fsm_state, c->fsm_field_step, mrow);
                } else {
                    memset(mrow, 0xFF, SERVE_V_WORDS * sizeof(uint32_t));
                }
            }
            KA_LmheadFsm *kl = (KA_LmheadFsm *)(srv->v_ka + 512);
            memset(kl, 0, sizeof(*kl));
            kl->out_val         = (uint64_t)srv->v_lm_out_val;
            kl->out_idx         = (uint64_t)srv->v_lm_out_idx;
            kl->sk_partials     = (uint64_t)srv->v_lm_sk;
            kl->vocab_local     = SERVE_VOCAB_LOCAL;
            kl->vocab_offset    = 0u;
            kl->B               = n_dec;
            kl->split_k         = 2u;
            kl->fsm_bitmask_ptr = any_fsm ? (uint64_t)srv->v_fsm_mask : 0ULL;
            __asm__ volatile("sfence" ::: "memory");
            be->enqueue(be->ctx, 0, srv->cfg.kernels.k_lmhead_fsm, kl, n_dec * 256u, 256u, 64u);
        }

        be->kick_all(be->ctx);
        be->sync_all(be->ctx);

        for (uint32_t d = 0; d < n_dec; d++) {
            chosen_toks[d] = srv->v_lm_out_idx[d];
        }
    } else if (n_dec > 0) {
        /* CPU fallback (for local loopback test without GPU) */
        static float h_sk0[SCHED_MAX_REQS * SERVE_VOCAB_LOCAL];
        static float h_sk1[SCHED_MAX_REQS * SERVE_VOCAB_LOCAL];
        uint32_t mask[SERVE_V_WORDS];
        for (uint32_t d = 0; d < n_dec; d++) {
            uint32_t sl = dec_slots[d];
            int ci = srv->slot_to_conn[sl];
            HttpConn *c = (ci >= 0) ? &srv->conns[ci] : NULL;
            int use_fsm = (c && c->is_fsm_json);
            fill_step_logits(h_sk0, h_sk1, d, n_dec,
                             c ? c->req_id : 0, srv->reqs[sl].gen_toks, use_fsm);
            if (use_fsm) fsm_build_mask(c->fsm_state, c->fsm_field_step, mask);
            float best = -INFINITY;
            uint32_t best_v = 0;
            for (uint32_t v = 0; v < SERVE_VOCAB_LOCAL; v++) {
                float val = h_sk0[(size_t)d * SERVE_VOCAB_LOCAL + v] +
                            h_sk1[(size_t)d * SERVE_VOCAB_LOCAL + v];
                if (use_fsm && (((mask[v >> 5] >> (v & 31u)) & 1u) == 0u)) {
                    val = -INFINITY;
                }
                if (val > best) { best = val; best_v = v; }
            }
            chosen_toks[d] = best_v;
        }
    }

    /* Emit tokens and advance scheduler + FSM states */
    uint32_t dec_cursor = 0;
    for (uint32_t k = 0; k < n_in; k++) {
        uint32_t sl = srv->batch.req_slots[k];
        int ci = srv->slot_to_conn[sl];
        HttpConn *c = (ci >= 0) ? &srv->conns[ci] : NULL;

        if (srv->reqs[sl].state == REQ_STATE_DECODING) {
            uint32_t tok = chosen_toks[dec_cursor++];
            uint32_t is_eos = 0;
            if (c) {
                char ch = (char)(tok & 0x7Fu);
                if (c->out_len + 1 < CONN_OUT_CAP) c->out_buf[c->out_len++] = ch;
                if (c->is_stream) send_sse_token(c, ch);
                srv->total_tokens_emitted++;
                if (c->is_fsm_json) {
                    c->fsm_state = fsm_advance(c->fsm_state, tok, &c->fsm_field_step);
                    if (c->fsm_state == FSM_JSON_DONE) is_eos = 1;
                }
            }
            int32_t new_st = sched_step_complete(&srv->sched, sl, 1u, is_eos);
            if ((new_st == (int32_t)REQ_STATE_FINISHED ||
                 srv->reqs[sl].state == REQ_STATE_FINISHED ||
                 srv->reqs[sl].state == REQ_STATE_FREE) && c) {
                if (srv->reqs[sl].state == REQ_STATE_FINISHED) {
                    sched_reap_finished(&srv->sched, sl);
                }
                finish_connection(srv, c);
            }
        } else {
            /* Prefill chunk complete */
            sched_step_complete(&srv->sched, sl, 0u, 0u);
        }
    }
}

PlasmServer *plasm_serve_create(const PlasmServerConfig *cfg) {
    PlasmServer *srv = calloc(1, sizeof(PlasmServer));
    if (!srv) return NULL;
    srv->cfg = *cfg;
    if (srv->cfg.kv_pool_pages == 0) srv->cfg.kv_pool_pages = 2048u;
    if (srv->cfg.max_reqs == 0 || srv->cfg.max_reqs > SCHED_MAX_REQS) srv->cfg.max_reqs = 64u;
    if (srv->cfg.token_budget == 0) srv->cfg.token_budget = 512u;

    for (int i = 0; i < MAX_CONNS; i++) { srv->conns[i].fd = -1; srv->conns[i].sched_slot = -1; }
    for (int i = 0; i < (int)SCHED_MAX_REQS; i++) srv->slot_to_conn[i] = -1;

    /* 1. Zero-libc epoll + TCP listen socket (http_epoll.o) */
    int64_t lfd = plasm_http_listen_tcp(srv->cfg.port, &srv->bound_port);
    if (lfd < 0) { free(srv); return NULL; }
    srv->listen_fd = (int)lfd;

    int64_t epfd = plasm_sys_epoll_create1(PLASM_EPOLL_CLOEXEC);
    if (epfd < 0) { plasm_sys_close(srv->listen_fd); free(srv); return NULL; }
    srv->epfd = (int)epfd;

    PlasmEpollEvent ev;
    ev.events = PLASM_EPOLLIN;
    ev.data = UINT64_MAX; /* sentinel for listen_fd */
    if (plasm_sys_epoll_ctl(srv->epfd, PLASM_EPOLL_CTL_ADD, srv->listen_fd, &ev) < 0) {
        plasm_sys_close(srv->epfd);
        plasm_sys_close(srv->listen_fd);
        free(srv);
        return NULL;
    }

    /* 2. Serving Phase 1-3 arenas (paged_kv.o + radix_tree.o + scheduler.o) */
    const uint32_t N_PG = srv->cfg.kv_pool_pages;
    const uint32_t MAX_ND = 4096u, H_CAP = 8192u;
    srv->full_arena   = calloc(N_PG, 6);
    srv->swa_arena    = calloc(N_PG, 6);
    srv->radix_arena  = calloc(1, (size_t)MAX_ND * 132u + (size_t)H_CAP * 16u);
    srv->reqs         = calloc(SCHED_MAX_REQS, sizeof(SchedReq));
    srv->bt_full      = malloc((size_t)SCHED_MAX_REQS * SERVE_MAX_PAGES_REQ * sizeof(uint32_t));
    srv->bt_swa       = malloc((size_t)SCHED_MAX_REQS * SERVE_MAX_PAGES_REQ * sizeof(uint32_t));
    srv->h_tok_meta   = calloc(SCHED_MAX_BATCH_TOKS, sizeof(uint64_t));
    srv->h_attn_tiles = calloc(SCHED_MAX_ATTN_TILES, sizeof(AttnTileDesc));
    srv->h_q_offsets  = calloc(SCHED_MAX_REQS + 1, sizeof(uint32_t));
    srv->h_seq_lens   = calloc(SCHED_MAX_REQS, sizeof(uint32_t));

    kv_pool_init(&srv->full_pool, N_PG, srv->full_arena);
    kv_pool_init(&srv->swa_pool,  N_PG, srv->swa_arena);
    radix_init(&srv->radix, MAX_ND, H_CAP, srv->radix_arena, &srv->full_pool, &srv->swa_pool);

    SchedConfig scfg = {
        .reqs = srv->reqs, .bt_full = srv->bt_full, .bt_swa = srv->bt_swa,
        .full_pool = &srv->full_pool, .swa_pool = &srv->swa_pool, .radix = &srv->radix,
        .max_reqs = srv->cfg.max_reqs, .max_pages_req = SERVE_MAX_PAGES_REQ,
        .token_budget = srv->cfg.token_budget, .default_draft_b = 1u
    };
    sched_init(&srv->sched, &scfg);
    srv->batch.tok_meta_ptr   = srv->h_tok_meta;
    srv->batch.attn_tiles_ptr = srv->h_attn_tiles;
    srv->batch.q_offsets_ptr  = srv->h_q_offsets;
    srv->batch.seq_lens_ptr   = srv->h_seq_lens;

    /* 3. Optional GPU VRAM buffers via pluggable backend */
    const PlasmServeBackend *be = &srv->cfg.backend;
    if (srv->cfg.gpu_enabled && be->alloc_vram) {
        size_t pg_elems = (size_t)KV_PAGE_SIZE * SERVE_KV_HEADS * SERVE_HEAD_DIM;
        srv->v_k_pool     = be->alloc_vram(be->ctx, 0, (size_t)N_PG * pg_elems * 2u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_v_pool     = be->alloc_vram(be->ctx, 0, (size_t)N_PG * pg_elems * 2u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_k_in       = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_KV_HEADS * SERVE_HEAD_DIM * 2u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_v_in       = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_KV_HEADS * SERVE_HEAD_DIM * 2u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_q          = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_Q_HEADS * SERVE_HEAD_DIM * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_gate       = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_Q_HEADS * SERVE_HEAD_DIM * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_out_b      = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_Q_HEADS * SERVE_HEAD_DIM * 2u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_meta       = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_BATCH_TOKS * 8u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_tiles      = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_ATTN_TILES * sizeof(AttnTileDesc), KFD_ALLOC_VRAM_PUBLIC);
        srv->v_bt         = be->alloc_vram(be->ctx, 0, (size_t)SCHED_MAX_REQS * SERVE_MAX_PAGES_REQ * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_lm_sk      = be->alloc_vram(be->ctx, 0, (size_t)2u * MAX_CONNS * SERVE_VOCAB_LOCAL * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_lm_out_val = be->alloc_vram(be->ctx, 0, (size_t)MAX_CONNS * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_lm_out_idx = be->alloc_vram(be->ctx, 0, (size_t)MAX_CONNS * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_fsm_mask   = be->alloc_vram(be->ctx, 0, (size_t)MAX_CONNS * SERVE_V_WORDS * 4u, KFD_ALLOC_VRAM_PUBLIC);
        srv->v_ka         = be->alloc_vram(be->ctx, 0, 4096u, KFD_ALLOC_VRAM_PUBLIC);
        memset(srv->v_k_pool, 0, (size_t)N_PG * pg_elems * 2u);
        memset(srv->v_v_pool, 0, (size_t)N_PG * pg_elems * 2u);
        memset(srv->v_q,      0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_Q_HEADS * SERVE_HEAD_DIM * 4u);
        memset(srv->v_gate,   0, (size_t)SCHED_MAX_BATCH_TOKS * SERVE_Q_HEADS * SERVE_HEAD_DIM * 4u);
    }

    return srv;
}

uint16_t plasm_serve_port(const PlasmServer *srv) {
    return srv ? srv->bound_port : 0;
}

int plasm_serve_poll_once(PlasmServer *srv, int timeout_ms) {
    PlasmEpollEvent events[64];
    int wait_ms = (srv->sched.n_active > 0 || srv->sched.n_waiting > 0) ? 0 : timeout_ms;
    int64_t n = plasm_sys_epoll_wait(srv->epfd, events, 64, wait_ms);
    if (n > 0) {
        for (int64_t i = 0; i < n; i++) {
            if (events[i].data == UINT64_MAX) {
                accept_new_conns(srv);
            } else {
                int idx = (int)events[i].data;
                if (idx >= 0 && idx < MAX_CONNS) {
                    if (events[i].events & (PLASM_EPOLLERR | PLASM_EPOLLHUP)) {
                        if (srv->conns[idx].state == CONN_READING) conn_close(srv, &srv->conns[idx]);
                    } else if (events[i].events & PLASM_EPOLLIN) {
                        read_conn_data(srv, idx);
                    }
                }
            }
        }
    }
    run_scheduler_step(srv);
    return (int)n;
}

void plasm_serve_request_stop(PlasmServer *srv) {
    if (srv) atomic_store(&srv->stop_flag, 1);
}

void plasm_serve_run(PlasmServer *srv) {
    while (!atomic_load(&srv->stop_flag)) {
        plasm_serve_poll_once(srv, 2);
    }
}

void plasm_serve_drain_and_stats(PlasmServer *srv, PlasmServerStats *out_stats) {
    if (!srv || !out_stats) return;
    radix_evict_lru(&srv->radix, srv->cfg.kv_pool_pages, srv->cfg.kv_pool_pages);
    out_stats->total_requests       = srv->total_requests;
    out_stats->completed_requests   = srv->completed_requests;
    out_stats->total_tokens_emitted = srv->total_tokens_emitted;
    out_stats->radix_prefix_hits    = srv->sched.stat_radix_hits;
    out_stats->fsm_constrained_reqs = srv->fsm_constrained_reqs;
    out_stats->free_full_pages      = kv_pool_free_count(&srv->full_pool);
    out_stats->free_swa_pages       = kv_pool_free_count(&srv->swa_pool);
    out_stats->total_pool_pages     = srv->cfg.kv_pool_pages;
}

void plasm_serve_destroy(PlasmServer *srv) {
    if (!srv) return;
    for (int i = 0; i < MAX_CONNS; i++) {
        if (srv->conns[i].fd >= 0) conn_close(srv, &srv->conns[i]);
    }
    if (srv->epfd >= 0) plasm_sys_close(srv->epfd);
    if (srv->listen_fd >= 0) plasm_sys_close(srv->listen_fd);
    free(srv->full_arena);
    free(srv->swa_arena);
    free(srv->radix_arena);
    free(srv->reqs);
    free(srv->bt_full);
    free(srv->bt_swa);
    free(srv->h_tok_meta);
    free(srv->h_attn_tiles);
    free(srv->h_q_offsets);
    free(srv->h_seq_lens);
    free(srv);
}
