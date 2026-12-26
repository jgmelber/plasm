/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * See LICENSE. */

/* SPDX-License-Identifier: MIT
 * DSv4.1 token-id HTTP front. See dsv41_http.h.
 */
#include "dsv41_http.h"
#include "dsv41_offload.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int64_t plasm_sys_epoll_create1(int flags);
extern int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *event);
extern int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout_ms);
extern int64_t plasm_sys_accept4(int fd, void *addr, uint32_t *addrlen, int flags);
extern int64_t plasm_sys_read(int fd, void *buf, uint64_t count);
extern int64_t plasm_sys_close(int fd);
extern int64_t plasm_http_listen_tcp(uint16_t port_host_order, uint16_t *out_bound_port);
extern int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len);

#define EP_IN 1u
#define EP_ADD 1
#define SOCK_NB 04000
typedef struct __attribute__((packed)) { uint32_t events; uint64_t data; } Ev;

static void wr(int fd, const char *s, size_t n) { if (fd >= 0 && n) plasm_http_write_all(fd, s, n); }
static void wrs(int fd, const char *s) { wr(fd, s, strlen(s)); }

static void conn_free(Dsv41Http *h, Dsv41HttpConn *c) {
    if (c->fd >= 0) plasm_sys_close(c->fd);
    free(c->in);
    memset(c, 0, sizeof *c);
    c->fd = -1; c->slot = -1;
    (void)h;
}

static void reply(Dsv41HttpConn *c, const char *status, const char *json) {
    char hdr[256];
    const int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                           status, strlen(json));
    wr(c->fd, hdr, (size_t)n);
    wrs(c->fd, json);
}

static Dsv41HttpConn *by_req(Dsv41Http *h, uint64_t id) {
    for (int i = 0; i < HT_CONNS; ++i) if (h->c[i].fd != -1 && h->c[i].req_id == id && h->c[i].state >= 1) return &h->c[i];
    return NULL;
}

static void emit(void *ctx, uint64_t req_id, uint32_t token, int last) {
    Dsv41Http *h = ctx;
    Dsv41HttpConn *c = by_req(h, req_id);
    if (!c) return;
    if (c->n_out + 16 < HT_OUT_MAX) c->n_out += (uint32_t)snprintf(c->out + c->n_out, HT_OUT_MAX - c->n_out, " %u", token);
    c->n_tok++;
    if (last) c->last = 1;
}

/* SSE: headers on the first chunk (radix hits are known after admission), one data event per poll */
static void flush(Dsv41Http *h, Dsv41HttpConn *c) {
    if (c->state == 1 && (c->n_tok || c->last)) {
        uint32_t hits = 0;   /* by request id: a deferred request gets its slot after the restore */
        for (uint32_t sl = 0; sl < h->sv->max_reqs; ++sl)
            if (h->sv->tok[sl] && h->sv->reqs[sl].req_id == c->req_id) { hits = h->sv->reqs[sl].radix_hit_pages * SV_PAGE; break; }
        char hdr[256];
        const int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                               "X-Plasm-Radix-Hit-Tokens: %u\r\nConnection: close\r\n\r\n", hits);
        wr(c->fd, hdr, (size_t)n);
        c->state = 2;
    }
    if (c->state == 2 && c->n_out) {
        char ev[HT_OUT_MAX + 64];
        const int n = snprintf(ev, sizeof ev, "data: {\"choices\":[{\"text\":\"%.*s\"}]}\n\n", (int)c->n_out, c->out);
        wr(c->fd, ev, (size_t)n);
        c->n_out = 0; c->n_tok = 0;
    }
    if (c->state == 2 && c->last) {
        wrs(c->fd, "data: [DONE]\n\n");
        h->served += c->fd >= 0;
        conn_free(h, c);
    }
}

/* minimal JSON: an int array and scalars by key (the proxy's fixed request shape) */
static const char *key(const char *b, const char *k) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", k);
    const char *p = strstr(b, pat);
    if (!p) return NULL;
    p = strchr(p + strlen(pat), ':');
    return p ? p + 1 : NULL;
}
static long num(const char *b, const char *k, long def) {
    const char *p = key(b, k);
    if (!p) return def;
    while (*p == ' ') ++p;
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5)) return 0;
    return strtol(p, NULL, 10);
}
static int ids(const char *b, uint32_t *out, uint32_t cap) {
    const char *p = key(b, "prompt_token_ids");
    if (!p || !(p = strchr(p, '['))) return -1;
    ++p;
    uint32_t n = 0;
    for (;;) {
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
        if (*p == ']') return (int)n;
        char *e;
        const unsigned long v = strtoul(p, &e, 10);
        if (e == p || n >= cap || v >= 129280) return -1;
        out[n++] = (uint32_t)v;
        p = e;
    }
}

static void request(Dsv41Http *h, Dsv41HttpConn *c) {
    c->in[c->n_in] = 0;
    if (!strncmp(c->in, "GET /health", 11)) { reply(c, "200 OK", "{\"status\":\"ok\",\"engine\":\"plasm-dsv41\"}"); conn_free(h, c); return; }
    if (strncmp(c->in, "POST /v1/completions", 20)) { reply(c, "404 Not Found", "{\"error\":\"not found\"}"); conn_free(h, c); return; }
    const char *body = strstr(c->in, "\r\n\r\n");
    const int n = body ? ids(body, h->ids, HT_REQ_MAX / 2) : -1;
    const long max_tokens = body ? num(body, "max_tokens", 256) : 0;
    const uint32_t limit = dsv41_serve_context_limit(h->sv);
    if (n > 0 && max_tokens > 0 && (uint64_t)n + max_tokens > limit) {
        char json[384];
        snprintf(json, sizeof json,
                 "{\"error\":{\"message\":\"This model's maximum context length is %u tokens. "
                 "You requested %d input token%s and %ld output token%s.\",\"type\":\"invalid_request_error\","
                 "\"param\":\"%s\",\"code\":\"context_length_exceeded\"}}",
                 limit, n, n == 1 ? "" : "s", max_tokens, max_tokens == 1 ? "" : "s",
                 (uint32_t)n >= limit ? "prompt_token_ids" : "max_tokens");
        h->rejected++;
        reply(c, "400 Bad Request", json);
        conn_free(h, c); return;
    }
    if (n <= 0 || max_tokens <= 0 || max_tokens > 65536) { reply(c, "400 Bad Request", "{\"error\":\"bad request\"}"); conn_free(h, c); return; }
    const uint64_t id = h->next_id + 1;
    const uint32_t flags = num(body, "ignore_eos", 0) != 0 ? SV_SUBMIT_IGNORE_EOS : 0;
    const int slot = dsv41_serve_submit_ex(h->sv, id, h->ids, (uint32_t)n, (uint32_t)max_tokens, flags);
    if (slot == -3) {   /* the scheduler has no room now: wait in FIFO order while other requests run */
        const uint32_t *sc = (const uint32_t *)h->sv->sched;
        if (sc[16] || sc[17]) {
            if (c->state != 4) { c->state = 4; c->qseq = ++h->qseq; h->queued++; }
            return;
        }
    }
    if (slot < 0) {
        h->rejected++;
        if (slot == -1) reply(c, "400 Bad Request", "{\"error\":\"request does not fit the server limits\"}");
        else reply(c, "503 Service Unavailable", "{\"error\":\"no room for the request\"}");
        conn_free(h, c); return;
    }
    h->next_id = id; c->req_id = id;
    c->slot = slot == SV_DEFERRED ? -1 : slot;   /* deferred: waits for a host KV restore, slot comes later */
    c->state = 1;
    free(c->in); c->in = NULL; c->n_in = c->cap_in = 0;   /* submitted: the prompt is copied */
}

/* 1 when the headers and Content-Length bytes are in, 0 when not yet, -1 for a bad length */
static int complete(const Dsv41HttpConn *c) {
    const char *e = strstr(c->in, "\r\n\r\n");
    if (!e) return 0;
    const char *cl = strstr(c->in, "Content-Length:");
    if (!cl || cl > e) cl = strstr(c->in, "content-length:");
    const long len = cl && cl < e ? strtol(cl + 15, NULL, 10) : 0;
    if (len < 0 || len > HT_REQ_MAX) return -1;
    return (long)(c->n_in - (uint32_t)(e + 4 - c->in)) >= len;
}

/* raw syscalls return -errno: only EAGAIN (11) and EINTR (4) are not fatal */
static int fatal(int64_t r) { return r < 0 && r != -11 && r != -4; }

/* a streaming client hung up: close now, keep the slot until the request ends; stop generating at
 * the next token (one more step at most) */
static void hang_up(Dsv41Http *h, Dsv41HttpConn *c) {
    if (c->state == 4) { conn_free(h, c); return; }   /* queued: nothing submitted */
    plasm_sys_close(c->fd);
    c->fd = -2;
    h->hangups++;
    for (uint32_t sl = 0; sl < h->sv->max_reqs; ++sl)   /* by id (a deferred request has no slot yet) */
        if (h->sv->tok[sl] && h->sv->reqs[sl].req_id == c->req_id) { h->sv->max_new[sl] = h->sv->emitted[sl] + 1; break; }
    if (h->sv->ofl)
        for (uint32_t i = 0; i < OFL_MAX_DEFER; ++i)
            if (h->sv->ofl->def[i].used && h->sv->ofl->def[i].req_id == c->req_id) h->sv->ofl->def[i].max_new = 1;
}

int dsv41_http_init(Dsv41Http *h, Dsv41Serve *sv, uint16_t port, const char **why) {
    memset(h, 0, sizeof *h);
    h->lfd = h->epfd = -1;   /* fini closes only what init opened */
    for (int i = 0; i < HT_CONNS; ++i) { h->c[i].fd = -1; h->c[i].slot = -1; }
    h->sv = sv;
    h->ids = malloc(HT_REQ_MAX * 2);
    const int64_t lfd = plasm_http_listen_tcp(port, &h->port);
    if (lfd < 0 || !h->ids) { *why = "listen"; return -1; }
    h->lfd = (int)lfd;
    h->epfd = (int)plasm_sys_epoll_create1(0);
    Ev ev = {EP_IN, (uint64_t)-1};
    if (h->epfd < 0 || plasm_sys_epoll_ctl(h->epfd, EP_ADD, h->lfd, &ev) < 0) { *why = "epoll"; return -1; }
    sv->emit = emit; sv->emit_ctx = h;
    return 0;
}

int dsv41_http_poll(Dsv41Http *h, int timeout_ms, const char **why) {
    int busy = 0;
    for (int i = 0; i < HT_CONNS; ++i) busy |= h->c[i].fd != -1 && h->c[i].state == 1;
    const uint32_t *sc = (const uint32_t *)h->sv->sched;   /* Scheduler.n_active, n_waiting (+0x40, +0x44) */
    busy |= sc[16] != 0 || sc[17] != 0;
    busy |= h->sv->ofl && (h->sv->ofl->n_def || h->sv->ofl->eng.ops_count);   /* restores / copies in flight */
    Ev evs[64];
    uint64_t extra = h->read_budget;   /* bytes left for reads after a connection's first in this poll */
    const int64_t n = plasm_sys_epoll_wait(h->epfd, evs, 64, busy ? 0 : timeout_ms);
    for (int64_t k = 0; k < n; ++k) {
        if (evs[k].data == (uint64_t)-1) {
            for (;;) {
                const int64_t fd = plasm_sys_accept4(h->lfd, NULL, NULL, SOCK_NB);
                if (fd < 0) break;
                int i = 0;
                while (i < HT_CONNS && h->c[i].fd != -1) ++i;   /* -2: hung up, request still in flight */
                if (i == HT_CONNS) { plasm_sys_close((int)fd); continue; }
                Dsv41HttpConn *c = &h->c[i];
                char *in = malloc(HT_REQ_START + 1);
                if (!in) { plasm_sys_close((int)fd); continue; }
                c->fd = (int)fd; c->in = in; c->n_in = 0; c->cap_in = HT_REQ_START; c->state = 0; c->slot = -1;
                Ev ev = {EP_IN, (uint64_t)i};
                plasm_sys_epoll_ctl(h->epfd, EP_ADD, c->fd, &ev);
            }
            continue;
        }
        Dsv41HttpConn *c = &h->c[evs[k].data];
        if (c->fd < 0) continue;
        if (c->state != 0) {   /* client spoke or hung up while streaming: drop it on EOF */
            char tmp[256];
            const int64_t r = plasm_sys_read(c->fd, tmp, sizeof tmp);
            if (r == 0 || fatal(r)) hang_up(h, c);
            continue;
        }
        /* read what is waiting now, not one buffer per engine step: a 0.9 MB prompt took ~5 steps and its request
         * missed admission behind the others. Stop on EAGAIN (socket
         * drained), EOF, an error, a whole request, or after HT_READS_PER_POLL reads (bounded; the rest waits for the next poll). */
        for (int rd = 0; rd < HT_READS_PER_POLL && (rd == 0 || extra > 0); ++rd) {
            if (c->n_in == c->cap_in && c->cap_in < HT_REQ_MAX) {   /* grow: a long prompt arrives in pieces */
                const uint32_t cap = c->cap_in * 2 < HT_REQ_MAX ? c->cap_in * 2 : HT_REQ_MAX;
                char *in = realloc(c->in, (size_t)cap + 1);
                if (!in) { reply(c, "503 Service Unavailable", "{\"error\":\"out of memory\"}"); conn_free(h, c); break; }
                c->in = in; c->cap_in = cap;
            }
            uint32_t room = c->cap_in - c->n_in;
            if (rd > 0 && room > extra) room = (uint32_t)extra;      /* extra reads stay inside the shared budget */
            const int64_t r = plasm_sys_read(c->fd, c->in + c->n_in, room);
            if (r == 0 || fatal(r)) { conn_free(h, c); break; }
            if (r < 0) break;
            c->n_in += (uint32_t)r;
            c->in[c->n_in] = 0;
            if (rd > 0) extra -= (uint64_t)r;
            if ((uint32_t)rd + 1 > h->max_poll_reads) h->max_poll_reads = (uint32_t)rd + 1;
            const int done = complete(c);
            if (done < 0) { reply(c, "400 Bad Request", "{\"error\":\"bad content length\"}"); conn_free(h, c); break; }
            if (done) { request(h, c); break; }
            if (c->n_in >= HT_REQ_MAX) { reply(c, "413 Payload Too Large", "{\"error\":\"too large\"}"); conn_free(h, c); break; }
        }
    }
    /* queued requests, oldest first, until one still does not fit */
    for (;;) {
        Dsv41HttpConn *q = NULL;
        for (int i = 0; i < HT_CONNS; ++i)
            if (h->c[i].fd >= 0 && h->c[i].state == 4 && (!q || h->c[i].qseq < q->qseq)) q = &h->c[i];
        if (!q) break;
        request(h, q);
        if (q->fd >= 0 && q->state == 4) break;
    }
    const int rc = dsv41_serve_iteration(h->sv, why);
    for (int i = 0; i < HT_CONNS; ++i) if (h->c[i].fd != -1) flush(h, &h->c[i]);
    return rc < 0 ? rc : 0;
}

void dsv41_http_fini(Dsv41Http *h) {
    for (int i = 0; i < HT_CONNS; ++i) if (h->c[i].fd != -1) conn_free(h, &h->c[i]);
    if (h->epfd >= 0) plasm_sys_close(h->epfd);
    if (h->lfd >= 0) plasm_sys_close(h->lfd);
    h->epfd = h->lfd = -1;
    free(h->ids);
}
