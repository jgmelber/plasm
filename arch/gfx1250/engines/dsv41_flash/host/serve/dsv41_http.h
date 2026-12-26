/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 token-id HTTP front, the backend that plasm serving/openai_proxy.py talks to:
 *   POST /v1/completions {"prompt_token_ids":[...], "max_tokens":N, "ignore_eos":b, "stream":true}
 *   -> 200 text/event-stream, header X-Plasm-Radix-Hit-Tokens, then per iteration
 *      data: {"choices":[{"text":" id id ..."}]}   ...   data: [DONE]   and the connection closes.
 *   GET /health -> 200 {"status":"ok"}
 * Single thread: epoll (plasm serving/http_epoll.asm raw syscalls) + one serve iteration per poll.
 */
#ifndef DSV41_HTTP_H
#define DSV41_HTTP_H
#include "dsv41_serve.h"

#define HT_CONNS   1024     /* > SV_MAX_REQS: streams + queued + new connections */
#define HT_REQ_MAX (1u << 24)      /* request bytes (prompt ids as text): a 1M-token prompt is ~7 MB (AgentX mean 219K) */
#define HT_READS_PER_POLL 16    /* reads of one connection per poll: 64 KiB doubling reaches HT_REQ_MAX in 10 */
#define HT_REQ_START (1u << 16)    /* first buffer of a connection; doubles up to HT_REQ_MAX as the request arrives */
#define HT_OUT_MAX (1u << 16)

typedef struct {
    int      fd;                   /* -1 = free */
    uint32_t n_in, state;          /* 0 reading, 1 submitted, 2 streaming, 4 queued (no free request slot) */
    uint32_t cap_in;               /* bytes of in, excluding its terminating NUL */
    uint64_t qseq;                 /* queue order (state 4) */
    uint64_t req_id;
    int      slot;
    char    *in;
    char     out[HT_OUT_MAX];
    uint32_t n_out, n_tok;         /* pending SSE text, tokens in it */
    int      last;
} Dsv41HttpConn;

typedef struct {
    int           lfd, epfd;
    uint16_t      port;
    Dsv41Serve   *sv;
    Dsv41HttpConn c[HT_CONNS];
    uint64_t      next_id;
    uint32_t     *ids;             /* parse scratch */
    uint64_t      served, rejected, hangups, queued, qseq;   /* served: streams delivered to a connected client */
    uint32_t      max_poll_reads;   /* most body reads one connection got in one poll (test: big bodies in few polls) */
    uint64_t      read_budget;      /* extra body bytes per poll, shared by all connections (0: one read per connection
                                     * per poll, the old behaviour). Opt-in (DSV41_HTTP_READ_BUDGET): helps TTFT spread
                                     * of big-prompt bursts, can cost X; keep off until measured. */
} Dsv41Http;

int  dsv41_http_init(Dsv41Http *h, Dsv41Serve *sv, uint16_t port, const char **why);
/* one round: accept / read / submit, one serve iteration if work is pending, flush streams.
 * timeout_ms applies only when nothing is running. Returns < 0 on a serve error (*why). */
int  dsv41_http_poll(Dsv41Http *h, int timeout_ms, const char **why);
void dsv41_http_fini(Dsv41Http *h);
#endif
