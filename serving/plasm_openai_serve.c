// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/plasm_openai_serve.c - native OpenAI-compatible HTTP/1.1 + SSE front for Plasm's persistent Qwen4
 * serve engines. C11 + serving/http_epoll.o (raw Linux syscalls: listen, accept4, epoll, read, write, shutdown,
 * close)
 * + serving/tool_call.o + serving/qwen4_tokenizer.o. No Python on the serving path.
 *
 *   plasm_openai_serve --engine ENGINE --gguf GGUF_OR_DIR [--host 127.0.0.1] [--port 18563]
 *                      [--model qwen4-35b-a3b-plasm] [--model-dir DIR (exported as PLASM_MODEL_DIR)]
 *   plasm_openai_serve --gguf GGUF_OR_DIR --tokenize [--special] < text      (ids, one line)
 *   plasm_openai_serve --gguf GGUF_OR_DIR --render < chat-request.json        (prompt ids, one line)
 *
 * Engine wire protocols (the same two that arch/gfx1151/tools/serve/plasm_openai.py speaks; the mode is chosen
 * from the engine's startup lines):
 *   SERVE_STDIN (qwen4_kfd_serve): engine prints "C:<hex>" (most tokens per request) then "READY". Front sends
 *     <II n_prompt, max_new> + n_prompt x u32; engine prints "T:<16 hex>" per token, stats lines, "READY".
 *     One request at a time; no cancel (a stopped request is drained).
 *   SERVE_CB (qwen4_kfd_cb): engine also prints "S:<hex>" (max slots). Front sends <IIII 1, rid, n, max_new>
 *     (greedy) or <IIIIffIfQ 3, rid, n, max_new, temperature, top_p, top_k, min_p, seed>, then the ids; cancel
 *     is <II 2, rid>. Engine prints "T:<rid>:<tid>" per token, "M:"/"F:" speculative stats and "D:<rid>:<cnt>".
 *     Engines with prefix reuse report "P:<rid>:<cached prompt tokens>" before the first token.
 *   Both stop at <|im_end|> / <|endoftext|> (not printed) or after max_new tokens.
 *
 * Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream or not; tools, tool_choice,
 * reasoning_effort, enable_thinking), POST /v1/completions. Chat prompts are rendered with the Qwen4 template
 * (serving/tool_call.c) and tokenized with control tokens as ids and request text with allow_special = false.
 * Generated tokens go through PlasmToolParser before control tokens are dropped.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "qwen4_tokenizer.h"
#include "tool_call.h"

/* serving/http_epoll.asm */
extern int64_t plasm_sys_epoll_create1(int flags);
extern int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *event);
extern int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout_ms);
extern int64_t plasm_sys_accept4(int fd, void *addr, uint32_t *addrlen, int flags);
extern int64_t plasm_sys_setsockopt(int fd, int level, int optname, const void *optval, uint32_t optlen);
extern int64_t plasm_sys_read(int fd, void *buf, uint64_t count);
extern int64_t plasm_sys_write(int fd, const void *buf, uint64_t count);
extern int64_t plasm_sys_close(int fd);
extern int64_t plasm_sys_shutdown(int fd, int how);
extern int64_t plasm_http_listen_tcp4(uint32_t ipv4_net_order, uint16_t port, uint16_t *out_bound_port);
extern int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len);

#define MAX_HEADER (64u << 10)
#define MAX_BODY (64u << 20)
#define IN_CAP (MAX_HEADER + MAX_BODY + 4096u) /* buffered input per connection: one request at its limits */
#define OUT_HIGH (4u << 20)                    /* pending output that pauses reading more requests */
#define OUT_MAX (64u << 20)                    /* a client this far behind is dropped (its request cancelled) */
#define MAX_QUEUE 1024u                        /* requests waiting for the engine */
#define MAX_JSON_VALUES 65536u                 /* JSON values per request body (plus the context for token ids) */
#define MAX_STOPS 16u                          /* stop strings per request */
#define MAX_STOPS_S "16"
#define MAX_STOP_LEN 256u                      /* bytes per stop string */
#define MAX_STOP_LEN_S "256"
#define TAG_LISTEN 1u
#define TAG_ENG_OUT 2u
#define TAG_ENG_IN 3u

/* ============================================================================ logging */

/* stdout and stderr, written until done. plasm_http_write_all is the HTTP writer: it gives up after
   PLASM_HTTP_WRITE_STALL_MS on a peer that stops draining and shuts the descriptor down, which is right for a
   client socket and wrong here - a slow reader on fd 1 or 2 must not truncate the log or the --tokenize /
   --render ids. EAGAIN (a descriptor the caller left non-blocking) is waited out, never a reason to stop.
   Returns 0 when every byte was written, -1 on a fatal error. */
static int write_fd_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    while (len) {
        int64_t r = plasm_sys_write(fd, p, len);
        if (r > 0) {
            p += (size_t)r;
            len -= (size_t)r;
            continue;
        }
        if (r == -EINTR)
            continue;
        if (r == -EAGAIN) {
            struct timespec ts = {0, 1000000}; /* sleep before retrying a full socket */
            nanosleep(&ts, NULL);
            continue;
        }
        return -1;
    }
    return 0;
}

static void logf_(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char *fmt, ...) {
    char b[2048];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    gmtime_r(&ts.tv_sec, &tm);
    int k = (int)strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%SZ ", &tm);
    va_list ap;
    va_start(ap, fmt);
    int m = vsnprintf(b + k, sizeof(b) - (size_t)k - 1, fmt, ap);
    va_end(ap);
    size_t n = (size_t)k + (m < 0 ? 0 : (size_t)m);
    if (n > sizeof(b) - 2)
        n = sizeof(b) - 2;
    b[n++] = '\n';
    write_fd_all(2, b, n);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rand64(void) {
    uint64_t v = 0;
    if (getrandom(&v, sizeof(v), 0) != (ssize_t)sizeof(v)) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        v = (uint64_t)ts.tv_nsec * 0x9E3779B97F4A7C15ULL ^ (uint64_t)getpid();
    }
    return v;
}

/* ============================================================================ state */

typedef struct Conn Conn;
typedef struct Req Req;

struct Conn {
    int fd;
    uint32_t ev; /* registered epoll events */
    PlasmBuf in;
    PlasmBuf out;
    size_t out_off;
    int close_after; /* close once out is flushed */
    int rd_eof;      /* the client half-closed (or input is refused): no more reads; answers still go out */
    int closed;
    int peer_eof; /* read() returned 0 */
    int continue_sent;
    /* Transfer-Encoding: chunked, for the request being read (see chunked_decode). A body arrives over as many
       reads as the client likes, so the decoder's progress lives here; all three are back to 0 between requests. */
    size_t te_in;   /* bytes of the chunked body consumed from c->in, counted from the end of the header block */
    size_t te_out;  /* decoded bytes, written over the front of that same encoding */
    int te_trailer; /* the last chunk is in: what is left is the trailer section */
    int ka;         /* keep-alive for the request being answered */
    Req *req;       /* response in progress */
    Conn *grave_next;
    int lingering;        /* the answer is out and our side is shut: discarding input until EOF (see conn_linger) */
    size_t linger_bytes;  /* input discarded while lingering */
    double linger_until;  /* now_s() deadline */
    Conn *linger_next;
    Conn *all_prev, *all_next; /* G.conns: every open connection */
};

typedef struct {
    float temperature, top_p, min_p;
    uint32_t top_k;
    uint64_t seed;
} Sampling;

struct Req {
    Conn *conn; /* NULL once the response is complete or the client went away */
    int chat, stream, include_usage; /* include_usage: 1, 0, or -1 when not given */
    char id[48];
    long created;
    PlasmIds prompt;
    uint32_t max_new;
    const char *max_param; /* explicit output limit, else max_new is the room left in the context */
    const char *context_param; /* set only on context overflow */
    Sampling samp;
    char **stops;
    size_t nstops, max_stop;
    PlasmBuf hold; /* content held back for stop strings */
    PlasmToolParser *parser;
    PlasmBuf content, reasoning; /* non-streaming accumulation */
    unsigned char u8[4];         /* completions: incomplete UTF-8 tail */
    int nu8;
    size_t calls_sent;
    uint32_t n_tokens;
    int prompt_tokens_cached; /* negative until the engine reports P:<rid>:<count> */
    double t0, t_first;
    int stopped;     /* a stop string matched */
    int responded;   /* the final response went out (or the client is gone) */
    int queued;      /* waiting in the engine queue */
    int submitted;   /* handed to the engine */
    int engine_done; /* the engine finished it */
    int cancel_sent;
    uint32_t rid;
    /* engine stats */
    long st_decoded, st_steps, st_accepts, st_draft_k, st_df_steps, st_df_accepts, st_decode_ms;
    int st_df;
    Req *qnext;
};

enum { E_DOWN = 0, E_LOADING, E_READY };

typedef struct {
    const char *path, *model_dir;
    pid_t pid;
    int in_fd, out_fd;
    int state;
    int ever_ready;
    uint32_t max_total, max_slots;
    int is_cb;
    PlasmBuf line;
    PlasmBuf wbuf; /* pending bytes for the engine's stdin */
    size_t woff;
    int wout;      /* EPOLLOUT armed on in_fd */
    Req *qhead, *qtail;
    Req *active;   /* SERVE_STDIN: the request in flight */
    Req **slots;   /* SERVE_CB requests in flight, indexed independently of engine slots */
    uint32_t nslots;   /* slots the running engine advertised (S:) */
    uint32_t slot_cap; /* allocated entries of slots (never shrinks; nslots <= slot_cap) */
    uint32_t nqueued;
    uint32_t next_rid;
    double t_start;
} Engine;

typedef struct {
    const char *engine, *gguf, *host, *model, *model_dir;
    int port;
} Args;

static struct {
    Args a;
    PlasmVocab *vocab;
    Engine eng;
    int epfd, lfd;
    Conn *grave;
    Conn *linger; /* connections in their lingering close */
    Conn *conns;  /* open connections (closed at shutdown) */
    volatile sig_atomic_t stop;
} G;

/* ============================================================================ epoll helpers */

/* 0, or -errno */
static int ep_set(int fd, uint32_t events, uint64_t data, int op) {
    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = events;
    ev.data.u64 = data;
    return (int)plasm_sys_epoll_ctl(G.epfd, op, fd, &ev);
}

static void set_nonblock(int fd) {
    int fl = fcntl(fd, F_GETFL);
    if (fl >= 0)
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

/* ============================================================================ connections */

static void eng_cancel(Req *r);
static void req_maybe_free(Req *r);

static void conn_close(Conn *c) {
    if (c->closed)
        return;
    c->closed = 1;
    if (c->all_prev)
        c->all_prev->all_next = c->all_next;
    else
        G.conns = c->all_next;
    if (c->all_next)
        c->all_next->all_prev = c->all_prev;
    if (c->lingering) {
        for (Conn **pp = &G.linger; *pp; pp = &(*pp)->linger_next)
            if (*pp == c) {
                *pp = c->linger_next;
                break;
            }
    }
    plasm_sys_epoll_ctl(G.epfd, EPOLL_CTL_DEL, c->fd, NULL);
    plasm_sys_close(c->fd);
    c->grave_next = G.grave;
    G.grave = c;
    Req *r = c->req;
    if (r) { /* the client went away: cancel (SERVE_CB) or drain (SERVE_STDIN) its request */
        c->req = NULL;
        r->conn = NULL;
        if (!r->responded) {
            r->responded = 1;
            eng_cancel(r);
            req_maybe_free(r);
        }
    }
}

/* Reading pauses (no EPOLLIN) while the client is behind on output, while a response is in progress and a
   next request is already buffered, or while the buffer holds a whole request at its limits. */
static int conn_read_paused(const Conn *c) {
    return c->out.n - c->out_off > OUT_HIGH || (c->req && c->in.n >= MAX_HEADER) || c->in.n >= IN_CAP;
}

static void conn_update_events(Conn *c) {
    if (c->closed || c->lingering)
        return;
    uint32_t want = (c->rd_eof || conn_read_paused(c) ? 0 : EPOLLIN | EPOLLRDHUP) | (c->out.n > c->out_off ? EPOLLOUT : 0);
    if (want != c->ev) {
        int rc = ep_set(c->fd, want, (uint64_t)(uintptr_t)c, EPOLL_CTL_MOD);
        if (rc) {
            logf_("epoll_ctl(MOD) on a client failed (%d): closing it", -rc);
            conn_close(c);
            return;
        }
        c->ev = want;
    }
}

/* Closing a socket that still holds unread input makes the kernel send RST, which can destroy an answer that
   is still in flight (a 400/413/431 sent while the client is still sending). So once the last answer is
   written: shut our side (FIN after the queued bytes), then read and discard until the client closes, for at
   most LINGER_S seconds and LINGER_MAX bytes. */
#define LINGER_S 2.0
#define LINGER_MAX (4u << 20)

static void conn_linger(Conn *c) {
    if (c->closed || c->lingering) /* idempotent: one shutdown, one entry in G.linger */
        return;
    if (c->peer_eof) { /* nothing more can arrive that we did not read */
        conn_close(c);
        return;
    }
    if (plasm_sys_shutdown(c->fd, SHUT_WR) != 0 || c->req) {
        conn_close(c);
        return;
    }
    c->lingering = 1;
    c->in.n = 0;
    c->linger_until = now_s() + LINGER_S;
    c->linger_next = G.linger;
    G.linger = c;
    uint32_t want = EPOLLIN | EPOLLRDHUP;
    if (ep_set(c->fd, want, (uint64_t)(uintptr_t)c, EPOLL_CTL_MOD)) {
        conn_close(c);
        return;
    }
    c->ev = want;
}

static void conn_linger_read(Conn *c) {
    char buf[16384];
    for (;;) {
        int64_t r = plasm_sys_read(c->fd, buf, sizeof(buf));
        if (r == -EINTR)
            continue;
        if (r == -EAGAIN)
            break;
        if (r <= 0 || (c->linger_bytes += (size_t)r) > LINGER_MAX) {
            conn_close(c);
            return;
        }
    }
}

/* closes lingering connections past their deadline; the epoll_wait timeout in ms (-1: none pending) */
static int linger_sweep(void) {
    if (!G.linger)
        return -1;
    double t = now_s(), next = 1e30;
    for (Conn *c = G.linger, *nx; c; c = nx) {
        nx = c->linger_next;
        if (t >= c->linger_until)
            conn_close(c);
        else if (c->linger_until < next)
            next = c->linger_until;
    }
    if (!G.linger)
        return -1;
    return (int)((next - t) * 1000.0) + 1;
}

static void conn_flush(Conn *c) {
    if (c->closed || c->lingering) /* a lingering connection has written everything and shut its side */
        return;
    while (!c->closed && c->out_off < c->out.n) {
        int64_t w = plasm_sys_write(c->fd, c->out.p + c->out_off, c->out.n - c->out_off);
        if (w > 0) {
            c->out_off += (size_t)w;
            continue;
        }
        if (w == -EINTR)
            continue;
        if (w == -EAGAIN)
            break;
        conn_close(c); /* EPIPE, ECONNRESET, ... */
        return;
    }
    if (c->closed)
        return;
    if (c->out_off == c->out.n) {
        c->out.n = c->out_off = 0;
        if (c->close_after) {
            conn_linger(c);
            return;
        }
    } else if (c->out_off > (1u << 20)) {
        memmove(c->out.p, c->out.p + c->out_off, c->out.n - c->out_off);
        c->out.n -= c->out_off;
        c->out_off = 0;
    }
    conn_update_events(c);
}

static void conn_send(Conn *c, const void *p, size_t n) {
    if (!c || c->closed)
        return;
    if (c->out.n - c->out_off + n > OUT_MAX) { /* the client stopped reading: drop it (cancels its request) */
        logf_("a client is %zu bytes behind: closing it", c->out.n - c->out_off);
        conn_close(c);
        return;
    }
    plasm_buf_put(&c->out, p, n);
}

static const char *status_text(int code) {
    switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    default: return "Error";
    }
}

static void send_json(Conn *c, int code, const char *body, size_t n, int keep_alive) {
    PlasmBuf h = {0};
    plasm_buf_printf(&h,
                     "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                     "Connection: %s\r\n\r\n",
                     code, status_text(code), n, keep_alive ? "keep-alive" : "close");
    conn_send(c, h.p, h.n);
    conn_send(c, body, n);
    plasm_buf_free(&h);
    if (!keep_alive)
        c->close_after = 1;
    conn_flush(c);
}

static void send_req_error(Conn *c, int code, const char *msg, int keep_alive, int stream, const char *context_param) {
    PlasmBuf b = {0};
    if (stream)
        plasm_buf_puts(&b, "data: ");
    plasm_buf_puts(&b, "{\"error\":{\"message\":");
    plasm_buf_json_str(&b, msg, strlen(msg), 1); /* ASCII escapes: a cut-off UTF-8 tail becomes U+FFFD */
    if (context_param)
        plasm_buf_printf(&b, ",\"type\":\"invalid_request_error\",\"param\":\"%s\",\"code\":\"context_length_exceeded\"}}",
                         context_param);
    else
        plasm_buf_printf(&b, ",\"type\":\"%s\",\"code\":%d}}", code >= 500 ? "server_error" : "invalid_request_error",
                         code);
    if (stream) {
        plasm_buf_puts(&b, "\n\ndata: [DONE]\n\n");
        conn_send(c, b.p, b.n);
        c->close_after = 1;
        conn_flush(c);
    } else {
        send_json(c, code, b.p, b.n, keep_alive);
    }
    plasm_buf_free(&b);
}

static void send_err(Conn *c, int code, const char *msg, int keep_alive) {
    send_req_error(c, code, msg, keep_alive, 0, NULL);
}

/* ============================================================================ engine */

static void eng_write(const void *p, size_t n);
static void eng_dispatch(void);
static void req_token(Req *r, int32_t tid);
static void req_engine_done(Req *r);
static void req_fail(Req *r, const char *msg);

static void eng_flush(void) {
    Engine *e = &G.eng;
    while (e->in_fd >= 0 && e->woff < e->wbuf.n) {
        int64_t w = plasm_sys_write(e->in_fd, e->wbuf.p + e->woff, e->wbuf.n - e->woff);
        if (w > 0) {
            e->woff += (size_t)w;
            continue;
        }
        if (w == -EINTR)
            continue;
        if (w == -EAGAIN)
            break;
        /* EPIPE: the engine is gone; its stdout EOF handles the restart */
        e->woff = e->wbuf.n;
        break;
    }
    if (e->woff == e->wbuf.n) {
        e->wbuf.n = e->woff = 0;
        if (e->wout && e->in_fd >= 0 && ep_set(e->in_fd, 0, TAG_ENG_IN, EPOLL_CTL_MOD) == 0)
            e->wout = 0;
    } else if (!e->wout && e->in_fd >= 0) {
        int rc = ep_set(e->in_fd, EPOLLOUT, TAG_ENG_IN, EPOLL_CTL_MOD);
        if (rc) { /* the rest of the frame could never be written */
            logf_("epoll_ctl(MOD) on the engine's stdin failed (%d): stopping", -rc);
            G.stop = 2;
            return;
        }
        e->wout = 1;
    }
}

static void eng_write(const void *p, size_t n) {
    plasm_buf_put(&G.eng.wbuf, p, n);
    eng_flush();
}

static int eng_spawn(void) {
    Engine *e = &G.eng;
    int ip[2], op[2];
    if (pipe2(ip, O_CLOEXEC) != 0)
        return -1;
    if (pipe2(op, O_CLOEXEC) != 0) {
        close(ip[0]);
        close(ip[1]);
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(ip[0]);
        close(ip[1]);
        close(op[0]);
        close(op[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(ip[0], 0);
        dup2(op[1], 1);
        dup2(op[1], 2);
        if (e->model_dir && e->model_dir[0])
            setenv("PLASM_MODEL_DIR", e->model_dir, 1);
        signal(SIGPIPE, SIG_DFL);
        char *argv[] = {(char *)e->path, NULL};
        execv(e->path, argv);
        static const char m[] = "plasm_openai_serve: cannot exec the engine\n";
        plasm_http_write_all(2, m, sizeof(m) - 1);
        _exit(127);
    }
    close(ip[0]);
    close(op[1]);
    e->pid = pid;
    e->in_fd = ip[1];
    e->out_fd = op[0];
    set_nonblock(e->in_fd);
    set_nonblock(e->out_fd);
    e->state = E_LOADING;
    e->max_total = e->max_slots = 0;
    e->is_cb = 0;
    e->line.n = 0;
    e->wbuf.n = e->woff = 0;
    e->wout = 0;
    e->t_start = now_s();
    int rc = ep_set(e->out_fd, EPOLLIN, TAG_ENG_OUT, EPOLL_CTL_ADD);
    if (!rc)
        rc = ep_set(e->in_fd, 0, TAG_ENG_IN, EPOLL_CTL_ADD);
    if (rc) {
        logf_("epoll_ctl(ADD) for the engine pipes failed (%d)", -rc);
        plasm_sys_epoll_ctl(G.epfd, EPOLL_CTL_DEL, e->out_fd, NULL);
        plasm_sys_close(e->in_fd);
        plasm_sys_close(e->out_fd);
        e->in_fd = e->out_fd = -1;
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
        e->pid = 0;
        e->state = E_DOWN;
        return -1;
    }
    logf_("engine %s started (pid %d)", e->path, (int)pid);
    return 0;
}

static void eng_reap(int block) {
    Engine *e = &G.eng;
    if (e->pid <= 0)
        return;
    int st = 0;
    pid_t r = waitpid(e->pid, &st, WNOHANG);
    /* blocking: the engine closed stdout, so it is exiting; give it 5 s, then SIGKILL, so a hung
       teardown cannot freeze the event loop for longer than that */
    for (int i = 0; block && r == 0 && i < 500; i++) {
        struct timespec ts = {0, 10 * 1000 * 1000};
        nanosleep(&ts, NULL);
        r = waitpid(e->pid, &st, WNOHANG);
    }
    if (block && r == 0) {
        logf_("engine pid %d did not exit 5 s after closing stdout; killing it", (int)e->pid);
        kill(e->pid, SIGKILL);
        r = waitpid(e->pid, &st, 0);
    }
    if (r == e->pid) {
        logf_("engine pid %d exited (%s %d)", (int)e->pid, WIFEXITED(st) ? "rc" : "signal",
              WIFEXITED(st) ? WEXITSTATUS(st) : WTERMSIG(st));
        e->pid = 0;
    }
}

/* the engine's stdout closed: fail what it was running, restart it */
static void eng_died(void) {
    Engine *e = &G.eng;
    int was_loading = e->state == E_LOADING;
    if (e->out_fd >= 0) {
        plasm_sys_epoll_ctl(G.epfd, EPOLL_CTL_DEL, e->out_fd, NULL);
        plasm_sys_close(e->out_fd);
        e->out_fd = -1;
    }
    if (e->in_fd >= 0) {
        plasm_sys_epoll_ctl(G.epfd, EPOLL_CTL_DEL, e->in_fd, NULL);
        plasm_sys_close(e->in_fd);
        e->in_fd = -1;
    }
    eng_reap(1);
    e->state = E_DOWN;
    if (e->active) {
        Req *r = e->active;
        e->active = NULL;
        req_fail(r, "engine exited during a request");
    }
    for (uint32_t i = 0; i < e->slot_cap; i++)
        if (e->slots[i]) {
            Req *r = e->slots[i];
            e->slots[i] = NULL;
            req_fail(r, "engine exited during a request");
        }
    e->nslots = 0; /* the replacement engine advertises its own slots and context */
    if (was_loading || G.stop) {
        if (!G.stop)
            logf_("engine exited while loading; giving up");
        G.stop = was_loading ? 2 : G.stop;
        while (e->qhead) {
            Req *r = e->qhead;
            e->qhead = r->qnext;
            r->queued = 0;
            e->nqueued--;
            req_fail(r, "engine is not available");
        }
        e->qtail = NULL;
        return;
    }
    logf_("engine exited; restarting");
    if (eng_spawn() != 0) {
        logf_("engine restart failed");
        G.stop = 2;
    }
}

static int hexval(const char *s, size_t n, uint64_t *out) {
    if (!n || n > 16)
        return 0;
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (d < 0)
            return 0;
        v = (v << 4) | (uint64_t)d;
    }
    *out = v;
    return 1;
}

/* split "X:a:b[:c[:d]]" fields after the prefix into hex values */
static int hex_fields(const char *s, size_t n, uint64_t *v, int maxv) {
    int k = 0;
    size_t i = 0;
    while (i <= n && k < maxv) {
        size_t j = i;
        while (j < n && s[j] != ':')
            j++;
        if (!hexval(s + i, j - i, &v[k]))
            return -1;
        k++;
        i = j + 1;
        if (j >= n)
            break;
    }
    return k;
}

static Req *cb_find(uint32_t rid, uint32_t *slot) {
    Engine *e = &G.eng;
    for (uint32_t i = 0; i < e->nslots; i++)
        if (e->slots[i] && e->slots[i]->rid == rid) {
            if (slot)
                *slot = i;
            return e->slots[i];
        }
    return NULL;
}

static long stat_after(const char *s, size_t n, const char *key) {
    const char *p = memmem(s, n, key, strlen(key));
    if (!p)
        return -1;
    p += strlen(key);
    long v = 0;
    int any = 0;
    while (p < s + n && *p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        p++;
        any = 1;
    }
    return any ? v : -1;
}

static void eng_line(const char *s, size_t n) {
    Engine *e = &G.eng;
    while (n && (s[n - 1] == '\r' || s[n - 1] == ' '))
        n--;
    if (e->state == E_LOADING) {
        uint64_t v;
        if (n > 2 && !memcmp(s, "C:", 2) && hexval(s + 2, n - 2, &v)) {
            e->max_total = (uint32_t)v;
        } else if (n > 2 && !memcmp(s, "S:", 2) && hexval(s + 2, n - 2, &v)) {
            e->max_slots = (uint32_t)v;
        } else if (n == 5 && !memcmp(s, "READY", 5)) {
            if (!e->max_total) {
                logf_("engine did not print its context size (C: line): not a persistent serve build");
                G.stop = 2;
                return;
            }
            e->is_cb = e->max_slots > 0;
            if (e->is_cb && e->slot_cap < e->max_slots) {
                Req **ns = realloc(e->slots, sizeof(Req *) * e->max_slots);
                if (!ns)
                    abort();
                for (uint32_t i = e->slot_cap; i < e->max_slots; i++)
                    ns[i] = NULL;
                e->slots = ns;
                e->slot_cap = e->max_slots;
            }
            e->nslots = e->is_cb ? e->max_slots : 0; /* dispatch uses what this engine advertised */
            e->state = E_READY;
            e->ever_ready = 1;
            logf_("engine ready in %.1f s, context %u tokens/req, mode=%s (max_slots=%u)", now_s() - e->t_start,
                  e->max_total, e->is_cb ? "SERVE_CB" : "SERVE_STDIN", e->is_cb ? e->max_slots : 1);
            eng_dispatch();
        } else if (memmem(s, n, "FAIL", 4)) {
            logf_("engine: %.*s", (int)n, s);
        }
        return;
    }
    if (e->state != E_READY)
        return;
    if (!e->is_cb) {
        Req *r = e->active;
        uint64_t v;
        if (n == 18 && !memcmp(s, "T:", 2) && hexval(s + 2, 16, &v)) {
            if (r)
                req_token(r, (int32_t)v);
        } else if (n == 5 && !memcmp(s, "READY", 5)) {
            if (r) {
                e->active = NULL;
                req_engine_done(r);
            }
            eng_dispatch();
        } else if (r) {
            long x;
            if ((x = stat_after(s, n, "Decoded tokens: ")) >= 0)
                r->st_decoded = x;
            if ((x = stat_after(s, n, "MTP steps: ")) >= 0)
                r->st_steps = x;
            if ((x = stat_after(s, n, "DFlash2 steps: ")) >= 0)
                r->st_df_steps = x;
            if ((x = stat_after(s, n, "DFlash2 accepts: ")) >= 0)
                r->st_df_accepts = x;
            if ((x = stat_after(s, n, "Decode time (ms): ")) >= 0)
                r->st_decode_ms = x;
            if (memmem(s, n, "FAIL", 4))
                logf_("engine: %.*s", (int)n, s);
        }
        return;
    }
    uint64_t f[5];
    if (n > 2 && s[1] == ':' && (s[0] == 'T' || s[0] == 'D' || s[0] == 'M' || s[0] == 'F' || s[0] == 'P')) {
        int k = hex_fields(s + 2, n - 2, f, 5);
        if (s[0] == 'T' && k == 2) {
            Req *r = cb_find((uint32_t)f[0], NULL);
            if (r)
                req_token(r, (int32_t)f[1]);
        } else if (s[0] == 'P' && k == 2 && f[0] <= UINT32_MAX) {
            Req *r = cb_find((uint32_t)f[0], NULL);
            if (r && f[1] <= r->prompt.n)
                r->prompt_tokens_cached = (int)f[1];
        } else if (s[0] == 'D' && k == 2) {
            uint32_t slot;
            Req *r = cb_find((uint32_t)f[0], &slot);
            if (r) {
                e->slots[slot] = NULL;
                r->st_decoded = (long)f[1];
                /* D:<rid>:0 with no token is a valid empty completion: the first generated token was EOS
                   (PR #104 .pf_finish_zero). Admission is the front's job (slots and context come from the
                   engine's S: / C: lines, checked again at dispatch), so it is never read as a rejection. */
                req_engine_done(r);
            }
            eng_dispatch();
        } else if ((s[0] == 'M' || s[0] == 'F') && (k == 3 || k == 4)) {
            Req *r = cb_find((uint32_t)f[0], NULL);
            if (r) {
                r->st_df = s[0] == 'F';
                r->st_steps = (long)f[1];
                r->st_accepts = (long)f[2];
                r->st_draft_k = s[0] == 'F' ? (k == 4 ? (long)f[3] : 5) : 3;
            }
        }
        return;
    }
    if (memmem(s, n, "FAIL", 4))
        logf_("engine: %.*s", (int)n, s);
}

static void eng_readable(void) {
    Engine *e = &G.eng;
    char buf[65536];
    for (;;) {
        int64_t r = plasm_sys_read(e->out_fd, buf, sizeof(buf));
        if (r > 0) {
            plasm_buf_put(&e->line, buf, (size_t)r);
            size_t start = 0;
            for (size_t i = e->line.n - (size_t)r; i < e->line.n; i++) {
                if (e->line.p[i] == '\n') {
                    eng_line(e->line.p + start, i - start);
                    start = i + 1;
                    if (e->out_fd < 0)
                        return;
                }
            }
            if (start) {
                memmove(e->line.p, e->line.p + start, e->line.n - start);
                e->line.n -= start;
            }
            if (e->line.n > (1u << 20))
                e->line.n = 0; /* a runaway line without newline: drop it */
            continue;
        }
        if (r == -EINTR)
            continue;
        if (r == -EAGAIN)
            return;
        eng_died(); /* EOF or error */
        return;
    }
}

static void put_u32(PlasmBuf *b, uint32_t v) { plasm_buf_put(b, &v, 4); }

static void eng_submit(Req *r) {
    Engine *e = &G.eng;
    PlasmBuf f = {0};
    if (e->is_cb) {
        r->rid = e->next_rid;
        e->next_rid = (e->next_rid + 1) ? e->next_rid + 1 : 1;
        if (r->samp.temperature > 0.0f) {
            put_u32(&f, 3);
            put_u32(&f, r->rid);
            put_u32(&f, (uint32_t)r->prompt.n);
            put_u32(&f, r->max_new);
            plasm_buf_put(&f, &r->samp.temperature, 4);
            plasm_buf_put(&f, &r->samp.top_p, 4);
            put_u32(&f, r->samp.top_k);
            plasm_buf_put(&f, &r->samp.min_p, 4);
            plasm_buf_put(&f, &r->samp.seed, 8);
        } else {
            put_u32(&f, 1);
            put_u32(&f, r->rid);
            put_u32(&f, (uint32_t)r->prompt.n);
            put_u32(&f, r->max_new);
        }
    } else {
        put_u32(&f, (uint32_t)r->prompt.n);
        put_u32(&f, r->max_new);
    }
    plasm_buf_put(&f, r->prompt.v, r->prompt.n * sizeof(int32_t));
    eng_write(f.p, f.n);
    plasm_buf_free(&f);
    r->submitted = 1;
}

static void req_fail_code(Req *r, int code, const char *msg);

/* LiteLLM's code match requires a space after the colon. This phrase also matches compact JSON. */
#define CONTEXT_LIMIT "This model's maximum context length is %u tokens. "

static int prompt_overflow(Req *r, size_t n, char *err, size_t errn) {
    r->context_param = r->chat ? "messages" : "prompt";
    /* The bounded tokenizer stops early, so n == 0 means only the lower bound is known. */
    snprintf(err, errn, CONTEXT_LIMIT "Your %s resulted in %s%zu tokens, leaving no room for a completion.",
             G.eng.max_total, r->context_param, n ? "" : "more than ", n ? n : G.eng.max_total - 1);
    return 400;
}

static int output_overflow(Req *r, const PlasmJson *mt, char *err, size_t errn) {
    char value[44];
    if (!mt) /* dispatch after an engine restart */
        snprintf(value, sizeof(value), "%u", r->max_new);
    else if (mt->len > 40)
        snprintf(value, sizeof(value), "...%s", mt->str + mt->len - 40);
    else
        snprintf(value, sizeof(value), "%s", mt->str);
    r->context_param = r->max_param;
    snprintf(err, errn, CONTEXT_LIMIT "Your %s resulted in %zu token%s and %s was set to %s.",
             G.eng.max_total, r->chat ? "messages" : "prompt", r->prompt.n, r->prompt.n == 1 ? "" : "s",
             r->max_param, value);
    return 400;
}

/* the limits a queued request was checked against may be from an engine that has since been replaced */
static int req_fits_engine(Req *r, char *err, size_t errn) {
    Engine *e = &G.eng;
    if (r->prompt.n >= e->max_total) {
        prompt_overflow(r, r->prompt.n, err, errn);
        return 0;
    }
    uint32_t room = e->max_total - (uint32_t)r->prompt.n;
    if (!r->max_param) {
        r->max_new = room;
    } else if (r->max_new > room) {
        output_overflow(r, NULL, err, errn);
        return 0;
    }
    return 1;
}

static void eng_dispatch(void) {
    Engine *e = &G.eng;
    while (e->state == E_READY && e->qhead) {
        Req *r = e->qhead;
        char err[256];
        if (r->responded || !req_fits_engine(r, err, sizeof(err))) {
            /* the client gave up while it waited (never send it), or it does not fit this engine */
            e->qhead = r->qnext;
            if (!e->qhead)
                e->qtail = NULL;
            r->qnext = NULL;
            r->queued = 0;
            e->nqueued--;
            if (r->responded)
                req_maybe_free(r);
            else
                req_fail_code(r, 400, err);
            continue;
        }
        uint32_t slot = 0;
        if (e->is_cb) {
            while (slot < e->nslots && e->slots[slot])
                slot++;
            if (slot == e->nslots)
                return;
        } else if (e->active) {
            return;
        }
        e->qhead = r->qnext;
        if (!e->qhead)
            e->qtail = NULL;
        r->qnext = NULL;
        r->queued = 0;
        e->nqueued--;
        if (e->is_cb)
            e->slots[slot] = r;
        else
            e->active = r;
        eng_submit(r);
    }
}

static void eng_cancel(Req *r) {
    Engine *e = &G.eng;
    if (!e->is_cb || !r->submitted || r->engine_done || r->cancel_sent || e->state != E_READY)
        return;
    uint32_t f[2] = {2, r->rid};
    eng_write(f, sizeof(f));
    r->cancel_sent = 1;
}

/* ============================================================================ requests */

static void req_free(Req *r) {
    plasm_ids_free(&r->prompt);
    for (size_t i = 0; i < r->nstops; i++)
        free(r->stops[i]);
    free(r->stops);
    plasm_buf_free(&r->hold);
    plasm_buf_free(&r->content);
    plasm_buf_free(&r->reasoning);
    plasm_tool_parser_free(r->parser);
    free(r);
}

static void req_maybe_free(Req *r) {
    if (r->responded && !r->queued && (r->engine_done || !r->submitted))
        req_free(r);
}

static void sse_send(Req *r, const PlasmBuf *json) {
    Conn *c = r->conn;
    if (!c)
        return;
    conn_send(c, "data: ", 6);
    conn_send(c, json->p, json->n);
    conn_send(c, "\n\n", 2);
}

static void chunk_head(Req *r, PlasmBuf *b) {
    plasm_buf_puts(b, "{\"id\":");
    plasm_buf_json_str(b, r->id, strlen(r->id), 0);
    plasm_buf_printf(b, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                     r->chat ? "chat.completion.chunk" : "text_completion", r->created);
    plasm_buf_json_str(b, G.a.model, strlen(G.a.model), 0);
    plasm_buf_puts(b, ",\"choices\":[{\"index\":0,");
}

/* stream one delta: field = "content" / "reasoning_content" (chat) or text (completions) */
static void stream_text(Req *r, const char *field, const char *s, size_t n) {
    PlasmBuf b = {0};
    chunk_head(r, &b);
    if (r->chat) {
        plasm_buf_printf(&b, "\"delta\":{\"%s\":", field);
        plasm_buf_json_str(&b, s, n, 0);
        plasm_buf_puts(&b, "},\"finish_reason\":null}]}");
    } else {
        plasm_buf_puts(&b, "\"text\":");
        plasm_buf_json_str(&b, s, n, 0);
        plasm_buf_puts(&b, ",\"finish_reason\":null}]}");
    }
    sse_send(r, &b);
    plasm_buf_free(&b);
}

static void out_content(Req *r, const char *s, size_t n) {
    if (!n)
        return;
    if (r->stream)
        stream_text(r, "content", s, n);
    else
        plasm_buf_put(&r->content, s, n);
}

static void out_reasoning(Req *r, const char *s, size_t n) {
    if (!n)
        return;
    if (r->stream)
        stream_text(r, "reasoning_content", s, n);
    else
        plasm_buf_put(&r->reasoning, s, n);
}

static void out_calls(Req *r) {
    size_t nc = plasm_tool_parser_num_calls(r->parser);
    if (!r->stream || nc <= r->calls_sent)
        return;
    PlasmBuf b = {0};
    chunk_head(r, &b);
    plasm_buf_puts(&b, "\"delta\":{\"tool_calls\":");
    plasm_tool_parser_calls_json(r->parser, r->calls_sent, nc, &b);
    plasm_buf_puts(&b, "},\"finish_reason\":null}]}");
    sse_send(r, &b);
    plasm_buf_free(&b);
    r->calls_sent = nc;
}

static void req_respond_final(Req *r, int hit_length);
static void conn_process(Conn *c);

/* content (chat) or text (completions) through the stop-string filter */
static void emit_text(Req *r, const char *s, size_t n, int final) {
    if (r->stopped)
        return;
    if (!r->nstops) {
        out_content(r, s, n);
        return;
    }
    plasm_buf_put(&r->hold, s, n);
    const char *h = r->hold.p ? r->hold.p : "";
    size_t best = (size_t)-1;
    for (size_t i = 0; i < r->nstops; i++) {
        const char *m = memmem(h, r->hold.n, r->stops[i], strlen(r->stops[i]));
        if (m && (size_t)(m - h) < best)
            best = (size_t)(m - h);
    }
    if (best != (size_t)-1) {
        out_content(r, h, best);
        r->hold.n = 0;
        r->stopped = 1;
        return;
    }
    size_t keep = final ? 0 : r->max_stop - 1;
    if (r->hold.n > keep) {
        size_t cut = r->hold.n - keep;
        while (cut > 0 && cut < r->hold.n && ((unsigned char)h[cut] & 0xC0) == 0x80)
            cut--;
        out_content(r, h, cut);
        memmove(r->hold.p, r->hold.p + cut, r->hold.n - cut);
        r->hold.n -= cut;
    }
}

/* completions: bytes -> whole UTF-8 characters (invalid -> U+FFFD) */
static void u8_text(Req *r, const unsigned char *s, size_t n, int final, PlasmBuf *out) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i];
        if (r->nu8) {
            unsigned char lead = r->u8[0];
            unsigned lo = 0x80, hi = 0xBF;
            if (r->nu8 == 1) {
                if (lead == 0xE0)
                    lo = 0xA0;
                else if (lead == 0xED)
                    hi = 0x9F;
                else if (lead == 0xF0)
                    lo = 0x90;
                else if (lead == 0xF4)
                    hi = 0x8F;
            }
            int need = lead <= 0xDF ? 2 : lead <= 0xEF ? 3 : 4;
            if (c >= lo && c <= hi) {
                r->u8[r->nu8++] = c;
                if (r->nu8 == need) {
                    plasm_buf_put(out, r->u8, (size_t)need);
                    r->nu8 = 0;
                }
                continue;
            }
            r->nu8 = 0;
            plasm_buf_puts(out, "\xEF\xBF\xBD");
        }
        if (c < 0x80)
            plasm_buf_putc(out, (char)c);
        else if (c >= 0xC2 && c <= 0xF4) {
            r->u8[0] = c;
            r->nu8 = 1;
        } else
            plasm_buf_puts(out, "\xEF\xBF\xBD");
    }
    if (final && r->nu8) {
        r->nu8 = 0;
        plasm_buf_puts(out, "\xEF\xBF\xBD");
    }
}

static void drain_parser(Req *r) {
    size_t n;
    const char *s = plasm_tool_parser_take_reasoning(r->parser, &n);
    if (!r->stopped)
        out_reasoning(r, s, n);
    s = plasm_tool_parser_take_content(r->parser, &n);
    emit_text(r, s, n, 0);
    if (!r->stopped)
        out_calls(r);
}

static void req_token(Req *r, int32_t tid) {
    r->n_tokens++;
    if (r->t_first == 0.0)
        r->t_first = now_s();
    if (r->responded || r->stopped)
        return; /* draining */
    size_t pl;
    const uint8_t *piece = plasm_vocab_piece(G.vocab, tid, &pl);
    if (r->chat) {
        plasm_tool_parser_feed(r->parser, tid, piece, pl);
        drain_parser(r);
    } else {
        PlasmBuf t = {0};
        u8_text(r, piece, pl, 0, &t);
        emit_text(r, t.p, t.n, 0);
        plasm_buf_free(&t);
    }
    if (r->stopped) {
        eng_cancel(r);
        req_respond_final(r, 0);
    } else if (r->conn) {
        conn_flush(r->conn);
    }
}

static void timings_json(Req *r, PlasmBuf *b, double t_end) {
    double tf = r->t_first != 0.0 ? r->t_first : t_end;
    long steps = r->st_df_steps > 0 ? r->st_df_steps : r->st_steps;
    long dec = r->st_decoded >= 0 ? r->st_decoded : (long)r->n_tokens;
    int is_df = r->st_df_steps > 0 || r->st_df;
    long draft_k = r->st_draft_k > 0 ? r->st_draft_k : (is_df ? 5 : 3);
    long drafted = (draft_k > 1 ? draft_k : 1) * (steps > 0 ? steps : 0);
    long accepts = 0;
    if (is_df && r->st_df_accepts >= 0) {
        accepts = r->st_df_accepts;
    } else if (r->st_accepts >= 0) {
        accepts = r->st_accepts;
    } else if (steps > 0) { /* each verify step emits its first token plus the accepted drafts */
        long extra = (dec > 1 ? dec - 1 : 0) - steps;
        accepts = extra > 0 ? extra : 0;
    }
    if (steps > 0)
        logf_("[spec-stats] mode=%s attempts=%ld accepts=%ld drafted=%ld", is_df ? "dflash2" : "mtp3", steps, accepts,
              drafted);
    plasm_buf_printf(b,
                     "{\"prompt_n\":%zu,\"prompt_ms\":%.3f,\"predicted_n\":%u,\"predicted_ms\":%.3f,"
                     "\"mtp_steps\":%ld,\"draft_n\":%ld,\"draft_n_accepted\":%ld}",
                     r->prompt.n, 1000.0 * (tf - r->t0), r->n_tokens, 1000.0 * (t_end - tf), steps > 0 ? steps : 0,
                     drafted, accepts);
}

static void usage_json(Req *r, PlasmBuf *b) {
    plasm_buf_printf(b, "{\"prompt_tokens\":%zu,\"completion_tokens\":%u,\"total_tokens\":%zu", r->prompt.n,
                     r->n_tokens, r->prompt.n + r->n_tokens);
    if (r->prompt_tokens_cached >= 0)
        plasm_buf_printf(b, ",\"prompt_tokens_details\":{\"cached_tokens\":%d}", r->prompt_tokens_cached);
    plasm_buf_puts(b, "}");
}

/* the final chunk / JSON body. hit_length: the engine produced max_new tokens. */
static void req_respond_final(Req *r, int hit_length) {
    if (r->responded)
        return;
    r->responded = 1;
    Conn *c = r->conn;
    const char *finish;
    int truncated = 0;
    if (r->chat) {
        plasm_tool_parser_finish(r->parser, !r->stopped && hit_length);
        drain_parser(r);
        emit_text(r, "", 0, 1);
        finish = plasm_tool_parser_finish_reason(r->parser);
        truncated = plasm_tool_parser_truncated(r->parser);
        if (r->stopped && !strcmp(finish, "length"))
            finish = "stop";
    } else {
        PlasmBuf t = {0};
        u8_text(r, (const unsigned char *)"", 0, 1, &t);
        emit_text(r, t.p, t.n, 0);
        emit_text(r, "", 0, 1);
        plasm_buf_free(&t);
        finish = (!r->stopped && hit_length) ? "length" : "stop";
    }
    if (!c) {
        req_maybe_free(r);
        return;
    }
    double t_end = now_s();
    PlasmBuf b = {0};
    if (r->stream) {
        chunk_head(r, &b);
        plasm_buf_puts(&b, r->chat ? "\"delta\":{}," : "\"text\":\"\",");
        plasm_buf_printf(&b, "\"finish_reason\":\"%s\"%s}]", finish, truncated ? ",\"truncated_tool_call\":true" : "");
        /* stream_options.include_usage true: a separate usage chunk (choices: []) follows (the OpenAI-style
           order); false: no usage; not given: the usage rides on the finish chunk (what openai_proxy.py has
           always sent) */
        if (r->include_usage < 0) {
            plasm_buf_puts(&b, ",\"usage\":");
            usage_json(r, &b);
        }
        plasm_buf_putc(&b, '}');
        sse_send(r, &b);
        if (r->include_usage > 0) {
            b.n = 0;
            plasm_buf_puts(&b, "{\"id\":");
            plasm_buf_json_str(&b, r->id, strlen(r->id), 0);
            plasm_buf_printf(&b, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                             r->chat ? "chat.completion.chunk" : "text_completion", r->created);
            plasm_buf_json_str(&b, G.a.model, strlen(G.a.model), 0);
            plasm_buf_puts(&b, ",\"choices\":[],\"usage\":");
            usage_json(r, &b);
            plasm_buf_puts(&b, ",\"timings\":");
            timings_json(r, &b, t_end);
            plasm_buf_putc(&b, '}');
            sse_send(r, &b);
        }
        conn_send(c, "data: [DONE]\n\n", 14);
        c->close_after = 1;
    } else {
        plasm_buf_puts(&b, "{\"id\":");
        plasm_buf_json_str(&b, r->id, strlen(r->id), 0);
        plasm_buf_printf(&b, ",\"object\":\"%s\",\"created\":%ld,\"model\":", r->chat ? "chat.completion" : "text_completion",
                         r->created);
        plasm_buf_json_str(&b, G.a.model, strlen(G.a.model), 0);
        plasm_buf_puts(&b, ",\"choices\":[{\"index\":0,");
        if (r->chat) {
            size_t nc = plasm_tool_parser_num_calls(r->parser);
            plasm_buf_puts(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
            if (nc && !r->content.n)
                plasm_buf_puts(&b, "null");
            else
                plasm_buf_json_str(&b, r->content.p ? r->content.p : "", r->content.n, 0);
            if (r->reasoning.n) {
                plasm_buf_puts(&b, ",\"reasoning_content\":");
                plasm_buf_json_str(&b, r->reasoning.p, r->reasoning.n, 0);
            }
            if (nc) {
                plasm_buf_puts(&b, ",\"tool_calls\":");
                plasm_tool_parser_calls_json(r->parser, 0, nc, &b);
            }
            plasm_buf_putc(&b, '}');
        } else {
            plasm_buf_puts(&b, "\"text\":");
            plasm_buf_json_str(&b, r->content.p ? r->content.p : "", r->content.n, 0);
        }
        plasm_buf_printf(&b, ",\"finish_reason\":\"%s\"%s}],\"usage\":", finish,
                         truncated ? ",\"truncated_tool_call\":true" : "");
        usage_json(r, &b);
        plasm_buf_puts(&b, ",\"timings\":");
        timings_json(r, &b, t_end);
        plasm_buf_putc(&b, '}');
        PlasmBuf h = {0};
        plasm_buf_printf(&h,
                         "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                         "Connection: %s\r\n\r\n",
                         b.n, c->ka ? "keep-alive" : "close");
        conn_send(c, h.p, h.n);
        conn_send(c, b.p, b.n);
        plasm_buf_free(&h);
        if (!c->ka)
            c->close_after = 1;
    }
    plasm_buf_free(&b);
    c->req = NULL;
    r->conn = NULL;
    conn_flush(c);
    req_maybe_free(r);
    conn_process(c); /* a pipelined request may be waiting */
}

static void req_engine_done(Req *r) {
    r->engine_done = 1;
    if (!r->responded) {
        req_respond_final(r, r->n_tokens >= r->max_new);
        return;
    }
    req_maybe_free(r);
}

static void req_fail(Req *r, const char *msg) { req_fail_code(r, 500, msg); }

static void req_fail_code(Req *r, int code, const char *msg) {
    r->engine_done = 1;
    if (!r->responded) {
        r->responded = 1;
        Conn *c = r->conn;
        if (c) {
            c->req = NULL;
            r->conn = NULL;
            send_req_error(c, code, msg, c->ka, r->stream, r->context_param);
            req_maybe_free(r);
            conn_process(c); /* a pipelined request may be waiting */
            return;
        }
    }
    req_maybe_free(r);
}

/* ============================================================================ request parsing */

/* JSON non-negative integer -> uint64: 1, 0 (not such an integer), -1 (an integer above UINT64_MAX) */
static int json_uint(const PlasmJson *v, uint64_t *out) {
    if (!v || v->type != PLASM_JSON_NUMBER)
        return 0;
    const char *s = v->str;
    if (s[0] == '-' || strpbrk(s, ".eE"))
        return 0;
    uint64_t x = 0;
    for (; *s; s++) {
        uint64_t d = (uint64_t)(*s - '0');
        if (x > (UINT64_MAX - d) / 10)
            return -1;
        x = x * 10 + d;
    }
    *out = x;
    return 1;
}

static int json_num(const PlasmJson *v, double *out) {
    if (!v || v->type != PLASM_JSON_NUMBER)
        return 0;
    *out = strtod(v->str, NULL);
    return isfinite(*out);
}

/* JSON integer -> value mod 2^64 (Python: seed & 0xFFFFFFFFFFFFFFFF) */
static int json_int_mod64(const PlasmJson *v, uint64_t *out) {
    if (!v || v->type != PLASM_JSON_NUMBER || strpbrk(v->str, ".eE"))
        return 0;
    const char *s = v->str;
    int neg = *s == '-';
    if (neg)
        s++;
    uint64_t x = 0;
    for (; *s; s++)
        x = x * 10 + (uint64_t)(*s - '0');
    *out = neg ? (uint64_t)0 - x : x;
    return 1;
}

#define BAD(msg)                                                                                                       \
    do {                                                                                                               \
        snprintf(err, errn, "%s", msg);                                                                                \
        return 400;                                                                                                    \
    } while (0)

static int parse_sampling(const PlasmJson *body, Req *r, char *err, size_t errn) {
    double t = 0.0, tp = 1.0, mp = 0.0;
    /* the ranges are checked on the exact double first (top_p 1.00000001 is out of range even though it
       narrows to 1.0f), then again on the float32 the engine reads (1e100 -> inf, 1e-100 -> 0,
       0.999999999 -> 1 would otherwise reach the wire) */
    const PlasmJson *v = plasm_json_get(body, "temperature");
    if (v && v->type != PLASM_JSON_NULL && (!json_num(v, &t) || t < 0.0 || !isfinite((float)t)))
        BAD("temperature must be a finite number >= 0 (float32)");
    v = plasm_json_get(body, "top_p");
    if (v && v->type != PLASM_JSON_NULL &&
        (!json_num(v, &tp) || !(tp > 0.0) || tp > 1.0 || !((float)tp > 0.0f) || (float)tp > 1.0f))
        BAD("top_p must be a finite number in (0, 1] (float32)");
    uint64_t tk = 0;
    v = plasm_json_get(body, "top_k");
    if (v && v->type != PLASM_JSON_NULL && (json_uint(v, &tk) != 1 || tk > UINT32_MAX))
        BAD("top_k must be an integer >= 0");
    v = plasm_json_get(body, "min_p");
    if (v && v->type != PLASM_JSON_NULL && (!json_num(v, &mp) || mp < 0.0 || !(mp < 1.0) || !((float)mp < 1.0f)))
        BAD("min_p must be a finite number in [0, 1) (float32)");
    uint64_t seed = 0;
    v = plasm_json_get(body, "seed");
    if (v && v->type != PLASM_JSON_NULL) {
        if (!json_int_mod64(v, &seed))
            BAD("seed must be an integer");
    } else if (t > 0.0) {
        seed = rand64();
    }
    r->samp = (Sampling){(float)t, (float)tp, (float)mp, (uint32_t)tk, seed};
    return 0;
}

static int parse_common(const PlasmJson *body, Req *r, char *err, size_t errn) {
    Engine *e = &G.eng;
    if (!r->prompt.n)
        BAD("the prompt has no tokens");
    if (r->prompt.n >= e->max_total)
        return prompt_overflow(r, r->prompt.n, err, errn);
    uint32_t room = e->max_total - (uint32_t)r->prompt.n;
    /* max_completion_tokens, else max_tokens (null = not given) */
    const char *param = "max_completion_tokens";
    const PlasmJson *mt = plasm_json_get(body, param);
    if (!mt || mt->type == PLASM_JSON_NULL) {
        param = "max_tokens";
        mt = plasm_json_get(body, param);
    }
    uint64_t m = room;
    if (mt && mt->type != PLASM_JSON_NULL) {
        int k = json_uint(mt, &m);
        if (k == 0 || (k == 1 && m < 1))
            BAD("max_tokens must be a positive integer");
        r->max_param = param;
        /* compare against the room left before any narrowing: prompt.n + m can wrap */
        if (k < 0 || m > room)
            return output_overflow(r, mt, err, errn);
    }
    r->max_new = (uint32_t)m;
    int rc = parse_sampling(body, r, err, errn);
    if (rc)
        return rc;
    /* at most MAX_STOPS strings of at most MAX_STOP_LEN bytes: stop scanning stays O(1) per generated byte */
    const PlasmJson *st = plasm_json_get(body, "stop");
    const PlasmJson *const *sv = NULL;
    size_t ns = 0;
    if (st && st->type == PLASM_JSON_STRING) {
        sv = &st;
        ns = 1;
    } else if (st && st->type == PLASM_JSON_ARRAY) {
        sv = (const PlasmJson *const *)st->items;
        ns = st->n;
    } else if (st && st->type != PLASM_JSON_NULL) {
        BAD("stop must be a string or a list of strings");
    }
    if (ns > MAX_STOPS)
        BAD("stop holds at most " MAX_STOPS_S " strings");
    for (size_t i = 0; i < ns; i++) {
        if (sv[i]->type != PLASM_JSON_STRING)
            BAD("stop must be a string or a list of strings");
        if (sv[i]->len > MAX_STOP_LEN)
            BAD("each stop string is at most " MAX_STOP_LEN_S " bytes");
    }
    if (ns) {
        r->stops = malloc(sizeof(char *) * ns);
        if (!r->stops)
            abort();
    }
    for (size_t i = 0; i < ns; i++)
        if (sv[i]->len && !memchr(sv[i]->str, 0, sv[i]->len))
            r->stops[r->nstops++] = strdup(sv[i]->str);
    for (size_t i = 0; i < r->nstops; i++)
        if (strlen(r->stops[i]) > r->max_stop)
            r->max_stop = strlen(r->stops[i]);
    const PlasmJson *sm = plasm_json_get(body, "stream");
    if (sm && sm->type != PLASM_JSON_NULL && sm->type != PLASM_JSON_TRUE && sm->type != PLASM_JSON_FALSE)
        BAD("stream must be a boolean");
    r->stream = sm && sm->type == PLASM_JSON_TRUE;
    /* stream_options.include_usage: 1 true (a separate usage chunk, choices: [], after the finish chunk), 0 false
       (no usage), -1 not given (the finish chunk carries the usage) */
    r->include_usage = -1;
    const PlasmJson *so = plasm_json_get(body, "stream_options");
    if (so && so->type != PLASM_JSON_NULL && so->type != PLASM_JSON_OBJECT)
        BAD("stream_options must be an object");
    const PlasmJson *iu = so ? plasm_json_get(so, "include_usage") : NULL;
    if (iu && iu->type != PLASM_JSON_NULL && iu->type != PLASM_JSON_TRUE && iu->type != PLASM_JSON_FALSE)
        BAD("stream_options.include_usage must be a boolean");
    if (iu && (iu->type == PLASM_JSON_TRUE || iu->type == PLASM_JSON_FALSE))
        r->include_usage = iu->type == PLASM_JSON_TRUE;
    return 0;
}

static int build_chat(const PlasmJson *body, size_t json_left, Req *r, char *err, size_t errn) {
    PlasmPrompt p = {0};
    PlasmChatOptions o;
    int rc = plasm_render_qwen4_chat_max(body, &p, &o, json_left, err, errn);
    if (rc)
        return rc;
    /* the prompt must leave room for one output token: stop tokenizing as soon as it cannot */
    int erc = plasm_vocab_encode_prompt_max(G.vocab, &p, G.eng.max_total - 1, &r->prompt, err, errn);
    plasm_prompt_free(&p);
    if (erc == -2)
        return prompt_overflow(r, 0, err, errn);
    if (erc != 0)
        return 500;
    PlasmToolParserConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ids.think = plasm_vocab_ctl(G.vocab, PLASM_CTL_THINK);
    cfg.ids.think_end = plasm_vocab_ctl(G.vocab, PLASM_CTL_THINK_END);
    cfg.ids.tool_call = plasm_vocab_ctl(G.vocab, PLASM_CTL_TOOL_CALL);
    cfg.ids.tool_call_end = plasm_vocab_ctl(G.vocab, PLASM_CTL_TOOL_CALL_END);
    cfg.start_in_reasoning = o.effort != PLASM_EFFORT_OFF;
    cfg.tools_enabled = o.tools_active;
    cfg.max_calls = o.parallel_tool_calls ? 0 : 1;
    cfg.id_seed = rand64();
    PlasmBuf tj = {0};
    const PlasmJson *tools = plasm_json_get(body, "tools");
    if (o.tools_active && tools)
        plasm_json_write(&tj, tools, 0);
    r->parser = plasm_tool_parser_new(&cfg, tj.p, tj.n);
    plasm_buf_free(&tj);
    return 0;
}

static int build_completion(const PlasmJson *body, Req *r, char *err, size_t errn) {
    const PlasmJson *tools = plasm_json_get(body, "tools");
    if (tools && tools->type != PLASM_JSON_NULL && !(tools->type == PLASM_JSON_ARRAY && tools->n == 0))
        BAD("tools are not supported on /v1/completions; use /v1/chat/completions");
    const PlasmJson *p = plasm_json_get(body, "prompt");
    if (p && p->type == PLASM_JSON_ARRAY && p->n) {
        int all_int = 1;
        for (size_t i = 0; i < p->n; i++)
            if (p->items[i]->type != PLASM_JSON_NUMBER || strpbrk(p->items[i]->str, ".eE"))
                all_int = 0;
        if (all_int) {
            if (p->n >= G.eng.max_total)
                return prompt_overflow(r, p->n, err, errn);
            for (size_t i = 0; i < p->n; i++) {
                uint64_t x;
                if (json_uint(p->items[i], &x) != 1 || x >= plasm_vocab_size(G.vocab))
                    BAD("prompt token id out of range");
                plasm_ids_push(&r->prompt, (int32_t)x);
            }
            return 0;
        }
        if (p->n == 1)
            p = p->items[0];
    }
    if (!p || p->type != PLASM_JSON_STRING)
        BAD("prompt must be a string or list of token IDs");
    if (plasm_vocab_encode_max(G.vocab, (const uint8_t *)p->str, p->len, 1, G.eng.max_total - 1, &r->prompt) != 0)
        return prompt_overflow(r, 0, err, errn);
    return 0;
}

static void handle_completion(Conn *c, int chat, const char *body, size_t blen, int keep_alive) {
    char err[512];
    /* refuse before parsing: a request that cannot be queued costs no JSON tree */
    if (G.eng.state != E_READY) {
        send_err(c, 503, "the engine is loading", keep_alive);
        return;
    }
    if (G.eng.nqueued >= MAX_QUEUE) {
        send_err(c, 503, "too many requests are waiting for the engine; retry later", keep_alive);
        return;
    }
    /* The JSON tree allocates memory per value, so the value count is capped: MAX_JSON_VALUES for messages, tools
       and options, plus one value per context token for a completions prompt given as token ids. */
    int too_many = 0;
    size_t max_values = MAX_JSON_VALUES + (chat ? 0 : (size_t)G.eng.max_total);
    PlasmJsonDoc *d = plasm_json_parse_max(body, blen, max_values, &too_many, err, sizeof(err));
    if (!d) {
        send_err(c, too_many ? 413 : 400, err, keep_alive);
        return;
    }
    const PlasmJson *root = plasm_json_root(d);
    if (root->type != PLASM_JSON_OBJECT) {
        plasm_json_free(d);
        send_err(c, 400, "body must be a JSON object", keep_alive);
        return;
    }
    Req *r = calloc(1, sizeof(*r));
    if (!r)
        abort();
    r->chat = chat;
    r->t0 = now_s();
    r->created = (long)time(NULL);
    r->st_decoded = r->st_steps = r->st_accepts = r->st_df_steps = r->st_df_accepts = r->st_decode_ms = -1;
    static const char hx[] = "0123456789abcdef";
    uint64_t a = rand64(), b2 = rand64();
    int k = snprintf(r->id, sizeof(r->id), "%s", chat ? "chatcmpl-" : "cmpl-");
    for (int i = 0; i < 24; i++)
        r->id[k + i] = hx[((i < 16 ? a >> (4 * i) : b2 >> (4 * (i - 16)))) & 15];
    r->id[k + 24] = 0;
    /* string-encoded tool call arguments are parsed again: they share what is left of the value cap (a 413) */
    size_t json_left = max_values - plasm_json_values(d);
    int rc = chat ? build_chat(root, json_left, r, err, sizeof(err)) : build_completion(root, r, err, sizeof(err));
    if (!rc)
        rc = parse_common(root, r, err, sizeof(err));
    plasm_json_free(d);
    if (rc) {
        r->responded = 1;
        send_req_error(c, rc, err, keep_alive, 0, r->context_param);
        req_free(r);
        return;
    }
    r->prompt_tokens_cached = -1;
    r->conn = c;
    c->req = r;
    c->ka = keep_alive;
    Engine *e = &G.eng;
    r->queued = 1;
    e->nqueued++;
    if (e->qtail)
        e->qtail->qnext = r;
    else
        e->qhead = r;
    e->qtail = r;
    if (r->stream) {
        static const char h[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                "Connection: close\r\n\r\n";
        conn_send(c, h, sizeof(h) - 1);
        if (chat) {
            PlasmBuf b = {0};
            chunk_head(r, &b);
            plasm_buf_puts(&b, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}");
            sse_send(r, &b);
            plasm_buf_free(&b);
        }
        conn_flush(c); /* may close c, which marks r responded; dispatch drops it */
    }
    eng_dispatch();
}

static void handle_get(Conn *c, const char *path, int keep_alive) {
    PlasmBuf b = {0};
    Engine *e = &G.eng;
    if (!strcmp(path, "/health")) {
        int ok = e->state == E_READY;
        plasm_buf_printf(&b, "{\"status\":\"%s\",\"max_slots\":%u}", ok ? "ok" : "loading",
                         e->max_slots ? e->max_slots : 1);
        send_json(c, ok ? 200 : 503, b.p, b.n, keep_alive);
    } else if (!strcmp(path, "/v1/models")) {
        plasm_buf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        plasm_buf_json_str(&b, G.a.model, strlen(G.a.model), 0);
        plasm_buf_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"plasm\",\"meta\":{\"n_ctx\":%u}}]}",
                         (long)time(NULL), e->max_total);
        send_json(c, 200, b.p, b.n, keep_alive);
    } else {
        send_err(c, 404, "not found", keep_alive);
    }
    plasm_buf_free(&b);
}

static int hdr_is(const char *s, size_t n, const char *name) {
    size_t l = strlen(name);
    return n == l && !strncasecmp(s, name, l);
}

/* a comma-separated header value holds tok as a whole element (case-insensitive) */
static int has_token(const char *v, size_t n, const char *tok) {
    size_t l = strlen(tok), i = 0;
    while (i < n) {
        while (i < n && (v[i] == ' ' || v[i] == '\t' || v[i] == ','))
            i++;
        size_t j = i;
        while (j < n && v[j] != ',')
            j++;
        size_t e = j;
        while (e > i && (v[e - 1] == ' ' || v[e - 1] == '\t'))
            e--;
        if (e - i == l && !strncasecmp(v + i, tok, l))
            return 1;
        i = j;
    }
    return 0;
}

/* RFC 9110 tchar */
static int is_tchar(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c && strchr("!#$%&'*+-.^_`|~", c));
}

/* The largest body a request can usefully have: every rendered byte is covered by tokens of at most max_cover
   bytes and a JSON escape is at most 6 bytes per input byte, plus room for fields that are not rendered. */
static size_t body_limit(void) {
    Engine *e = &G.eng;
    if (e->state != E_READY || !e->max_total)
        return MAX_BODY;
    uint64_t lim = (uint64_t)e->max_total * plasm_vocab_max_cover(G.vocab) * 6u + (1u << 20);
    return lim < MAX_BODY ? (size_t)lim : MAX_BODY;
}

/* A Transfer-Encoding value whose only transfer-coding is "chunked" (RFC 9112 6.1: a comma-separated list, empty
   elements allowed). "gzip, chunked" and "chunked, chunked" are lists we cannot decode and are not this. */
static int is_chunked_only(const char *v, size_t n) {
    size_t i = 0, seen = 0;
    while (i < n) {
        while (i < n && (v[i] == ' ' || v[i] == '\t' || v[i] == ','))
            i++;
        size_t j = i;
        while (j < n && v[j] != ',')
            j++;
        size_t e = j;
        while (e > i && (v[e - 1] == ' ' || v[e - 1] == '\t'))
            e--;
        if (e > i && (++seen > 1 || e - i != 7 || strncasecmp(v + i, "chunked", 7)))
            return 0;
        i = j;
    }
    return seen == 1;
}

static int hex_val(unsigned char ch) {
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F')
        return ch - 'A' + 10;
    return -1;
}

/* chunk-size and trailer lines. Long enough for any chunk extension a real client sends, short enough that an
   unterminated line is an error instead of a buffer the connection sits on. */
#define TE_LINE_MAX 1024u

enum { TE_DONE = 0, TE_MORE, TE_BAD, TE_BIG };

/* Decode a chunked request body (RFC 9112 7.1), in place over its own encoding: every chunk costs at least five
   bytes of framing ("1\r\n" plus the data's own "\r\n"), so the decoded bytes always stay behind the cursor that
   reads the encoding and no second buffer is needed. On TE_DONE the body is c->in.p[hlen .. hlen + c->te_out) and
   the next request starts at hlen + c->te_in; on TE_MORE nothing is lost and the next call resumes where this one
   stopped. c->in holds the whole request before it is dispatched, exactly as it does for Content-Length. */
static int chunked_decode(Conn *c, size_t hlen) {
    char *p = c->in.p + hlen; /* the encoding, and the decoded body written over its front */
    size_t avail = c->in.n - hlen, limit = body_limit();
    for (;;) {
        const char *le = memmem(p + c->te_in, avail - c->te_in, "\r\n", 2);
        if (!le) /* the line is still arriving - unless there is already more than a line and the CR ending it */
            return avail - c->te_in > TE_LINE_MAX + 1 ? TE_BAD : TE_MORE;
        size_t ll = (size_t)(le - (p + c->te_in)); /* the line, CRLF excluded */
        if (ll > TE_LINE_MAX)
            return TE_BAD;
        /* a lone CR or LF is not a line end here, and a hop that takes it for one frames the same bytes
           differently: refused, as it is in a header line */
        if (memchr(p + c->te_in, '\r', ll) || memchr(p + c->te_in, '\n', ll))
            return TE_BAD;
        if (c->te_trailer) { /* trailer section: field lines we do not need, then an empty line ends the body */
            c->te_in += ll + 2;
            if (!ll)
                return TE_DONE;
            continue;
        }
        uint64_t size = 0;
        size_t d = 0;
        for (; d < ll; d++) {
            int v = hex_val((unsigned char)p[c->te_in + d]);
            if (v < 0)
                break;
            if (size > (UINT64_MAX - (uint64_t)v) / 16u) /* a size past what the protocol can even express */
                return TE_BAD;
            size = size * 16u + (uint64_t)v;
        }
        if (!d || (d < ll && p[c->te_in + d] != ';')) /* chunk-size, then a chunk-ext or the CRLF, nothing else */
            return TE_BAD;
        if (size > limit || c->te_out + (size_t)size > limit)
            return TE_BIG;
        size_t head = c->te_in + ll + 2; /* the chunk's data, or the trailer section after the last chunk */
        if (!size) {
            c->te_in = head;
            c->te_trailer = 1;
            continue;
        }
        if (avail - head < (size_t)size + 2)
            return TE_MORE;
        if (p[head + size] != '\r' || p[head + size + 1] != '\n')
            return TE_BAD;
        memmove(p + c->te_out, p + head, (size_t)size);
        c->te_out += (size_t)size;
        c->te_in = head + (size_t)size + 2;
    }
}

static void conn_process_requests(Conn *c);

/* handle complete requests in c->in, one at a time (a generation in flight blocks the next);
   after a half-close, close once the last answer is out */
static void conn_process(Conn *c) {
    if (!c || c->closed || c->close_after)
        return;
    conn_process_requests(c);
    if (!c->closed && c->rd_eof && !c->req && !c->close_after) {
        c->in.n = 0; /* the peer closed, so an incomplete request cannot complete */
        c->close_after = 1;
        conn_flush(c);
    } else if (!c->closed) {
        conn_update_events(c); /* reading may resume */
    }
}

/* a framing error: answer, then close (the request boundary is unknown, so nothing after it is read) */
static void conn_reject(Conn *c, int code, const char *msg) {
    c->in.n = 0;
    c->te_in = c->te_out = 0;
    c->te_trailer = 0;
    c->rd_eof = 1;
    send_err(c, code, msg, 0);
}

static void conn_process_requests(Conn *c) {
    while (!c->closed && !c->req && !c->close_after && c->in.n) {
        const char *s = c->in.p;
        const char *he = memmem(s, c->in.n, "\r\n\r\n", 4);
        if (!he) {
            if (c->in.n > MAX_HEADER)
                conn_reject(c, 431, "request headers too large");
            return;
        }
        size_t hlen = (size_t)(he - s) + 4;
        if (hlen > MAX_HEADER) { /* the limit holds for a complete header block too */
            conn_reject(c, 431, "request headers too large");
            return;
        }
        const char *eol = memmem(s, hlen, "\r\n", 2);
        const char *sp1 = memchr(s, ' ', (size_t)(eol - s));
        const char *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(eol - sp1 - 1)) : NULL;
        size_t vl0 = sp2 ? (size_t)(eol - sp2 - 1) : 0;
        if (!sp1 || !sp2 || sp1 == s || sp2 == sp1 + 1 || vl0 != 8 ||
            (memcmp(sp2 + 1, "HTTP/1.1", 8) && memcmp(sp2 + 1, "HTTP/1.0", 8)) ||
            memchr(sp1 + 1, '\n', (size_t)(sp2 - sp1 - 1))) {
            conn_reject(c, 400, "bad request line");
            return;
        }
        char method[16], path[1024];
        size_t ml = (size_t)(sp1 - s), pl = (size_t)(sp2 - sp1 - 1);
        int line_bad = ml >= sizeof(method) || pl >= sizeof(path);
        /* method = token; request-target = visible ASCII only (NUL, CTLs, DEL, spaces and non-ASCII octets are
           refused, so "GET /health\0/hidden" cannot pass as /health once the target becomes a C string; the
           Python proxy takes the same grammar) */
        for (size_t i = 0; i < ml && !line_bad; i++)
            line_bad = !is_tchar((unsigned char)s[i]);
        for (size_t i = 0; i < pl && !line_bad; i++)
            line_bad = (unsigned char)sp1[1 + i] <= 0x20 || (unsigned char)sp1[1 + i] >= 0x7f;
        if (line_bad) {
            conn_reject(c, 400, "bad request line");
            return;
        }
        memcpy(method, s, ml);
        method[ml] = 0;
        memcpy(path, sp1 + 1, pl);
        path[pl] = 0;
        char *q = strchr(path, '?');
        if (q)
            *q = 0;
        int http10 = !memcmp(sp2 + 1, "HTTP/1.0", 8);
        int keep_alive = !http10;
        size_t clen = 0;
        int n_len = 0, n_te = 0, chunked_only = 1, expect = 0, len_bad = 0, len_big = 0, hdr_bad = 0;
        const char *h = eol + 2;
        while (h < he && !hdr_bad) {
            const char *le = memmem(h, (size_t)(he + 2 - h), "\r\n", 2);
            const char *colon = memchr(h, ':', (size_t)(le - h));
            /* field-name ":" OWS value: a token name, no obsolete line folding, no bare CR / LF */
            if (!colon || colon == h || memchr(h, '\n', (size_t)(le - h)) || memchr(h, '\r', (size_t)(le - h))) {
                hdr_bad = 1;
                break;
            }
            for (const char *x = h; x < colon; x++)
                if (!is_tchar((unsigned char)*x))
                    hdr_bad = 1;
            if (hdr_bad)
                break;
            const char *v = colon + 1;
            while (v < le && (*v == ' ' || *v == '\t'))
                v++;
            const char *ve = le;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t'))
                ve--;
            size_t vl = (size_t)(ve - v);
            if (hdr_is(h, (size_t)(colon - h), "content-length")) {
                n_len++;
                clen = 0;
                if (!vl)
                    len_bad = 1;
                for (size_t i = 0; i < vl; i++) {
                    if (v[i] < '0' || v[i] > '9') {
                        len_bad = 1;
                        break;
                    }
                    if (clen > MAX_BODY)
                        len_big = 1; /* keep scanning for syntax; the value is too large either way */
                    else
                        clen = clen * 10 + (size_t)(v[i] - '0');
                }
            } else if (hdr_is(h, (size_t)(colon - h), "connection")) {
                if (has_token(v, vl, "close"))
                    keep_alive = 0;
                else if (has_token(v, vl, "keep-alive"))
                    keep_alive = 1;
            } else if (hdr_is(h, (size_t)(colon - h), "transfer-encoding")) {
                n_te++;
                if (!is_chunked_only(v, vl))
                    chunked_only = 0;
            } else if (hdr_is(h, (size_t)(colon - h), "expect")) {
                expect = has_token(v, vl, "100-continue");
            }
            h = le + 2;
        }
        if (hdr_bad) {
            conn_reject(c, 400, "malformed header field");
            return;
        }
        /* request framing must be unambiguous: one Content-Length, or Transfer-Encoding: chunked alone (never both) */
        if (n_te && n_len) {
            conn_reject(c, 400, "both Transfer-Encoding and Content-Length");
            return;
        }
        if (n_te && !(n_te == 1 && chunked_only)) {
            conn_reject(c, 501, "unsupported Transfer-Encoding");
            return;
        }
        if (n_te && http10) { /* chunked is HTTP/1.1 and later: through a 1.0 hop it is a smuggling primitive */
            conn_reject(c, 400, "Transfer-Encoding is not allowed in an HTTP/1.0 request");
            return;
        }
        if (n_len > 1) {
            conn_reject(c, 400, "more than one Content-Length");
            return;
        }
        if (len_bad) {
            conn_reject(c, 400, "bad Content-Length");
            return;
        }
        if (len_big || clen > body_limit()) {
            conn_reject(c, 413, "request body too large");
            return;
        }
        /* bytes of c->in the body occupies: for a chunked body, its encoding is longer than the body itself */
        size_t raw = clen;
        int more = c->in.n < hlen + clen;
        if (n_te) {
            switch (chunked_decode(c, hlen)) {
            case TE_BAD:
                conn_reject(c, 400, "malformed chunked request body");
                return;
            case TE_BIG:
                conn_reject(c, 413, "request body too large");
                return;
            case TE_MORE:
                /* the rest cannot arrive once the buffer is full, so say so rather than wait for a client
                   that is already past any body we would accept */
                if (c->in.n >= IN_CAP) {
                    conn_reject(c, 413, "request body too large");
                    return;
                }
                more = 1;
                break;
            default:
                clen = c->te_out;
                raw = c->te_in;
                more = 0;
                break;
            }
        }
        if (more) {
            if (expect && !c->continue_sent) {
                conn_send(c, "HTTP/1.1 100 Continue\r\n\r\n", 25);
                c->continue_sent = 1;
                conn_flush(c);
            }
            return;
        }
        c->continue_sent = 0;
        c->te_in = c->te_out = 0;
        c->te_trailer = 0;
        char *body = malloc(clen + 1);
        if (!body)
            abort();
        memcpy(body, s + hlen, clen);
        body[clen] = 0;
        memmove(c->in.p, c->in.p + hlen + raw, c->in.n - hlen - raw);
        c->in.n -= hlen + raw;
        if (!keep_alive)
            c->in.n = 0;
        c->ka = keep_alive;
        if (!strcmp(method, "GET")) {
            handle_get(c, path, keep_alive);
        } else if (!strcmp(method, "POST") &&
                   (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/completions"))) {
            handle_completion(c, !strcmp(path, "/v1/chat/completions"), body, clen, keep_alive);
        } else {
            send_err(c, 404, "not found", keep_alive);
        }
        free(body);
    }
}

/* Reads until EAGAIN or until the buffer holds IN_CAP bytes (then reading pauses until requests are consumed).
   EOF is a half-close (`nc -N`, shutdown(SHUT_WR)): the client may still read, so answers and an in-flight
   generation continue; a reset, a read error or a failed write is a disconnect and cancels it. */
static void conn_readable(Conn *c) {
    char buf[65536];
    while (!c->rd_eof && c->in.n < IN_CAP) {
        size_t want = IN_CAP - c->in.n < sizeof(buf) ? IN_CAP - c->in.n : sizeof(buf);
        int64_t r = plasm_sys_read(c->fd, buf, want);
        if (r > 0) {
            plasm_buf_put(&c->in, buf, (size_t)r);
            continue;
        }
        if (r == -EINTR)
            continue;
        if (r == -EAGAIN)
            break;
        if (r < 0) { /* ECONNRESET and friends: the client is gone */
            conn_close(c);
            return;
        }
        c->rd_eof = c->peer_eof = 1;
        break;
    }
    conn_process(c);
}

static void accept_all(void) {
    for (;;) {
        int64_t fd = plasm_sys_accept4(G.lfd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0)
            return;
        int one = 1;
        plasm_sys_setsockopt((int)fd, 6 /* IPPROTO_TCP */, 1 /* TCP_NODELAY */, &one, sizeof(one));
        Conn *c = calloc(1, sizeof(*c));
        if (!c)
            abort();
        c->fd = (int)fd;
        c->ev = EPOLLIN | EPOLLRDHUP;
        int rc = ep_set(c->fd, c->ev, (uint64_t)(uintptr_t)c, EPOLL_CTL_ADD);
        if (rc) { /* not reachable through epoll: do not keep it */
            logf_("epoll_ctl(ADD) for a client failed (%d): closing it", -rc);
            plasm_sys_close(c->fd);
            free(c);
            continue;
        }
        c->all_next = G.conns;
        if (G.conns)
            G.conns->all_prev = c;
        G.conns = c;
    }
}

/* one epoll event on a client. Once a connection lingers (possibly entered while handling EPOLLIN of this very
   event) only its discard-reads remain: no writable processing, so conn_linger can never run twice. */
static void conn_event(Conn *c, uint32_t ev) {
    if (c->closed)
        return;
    if (c->lingering) {
        if (ev & (EPOLLHUP | EPOLLERR))
            conn_close(c);
        else
            conn_linger_read(c);
        return;
    }
    if (ev & (EPOLLIN | EPOLLRDHUP))
        conn_readable(c);
    if (c->closed || c->lingering)
        return;
    if (ev & (EPOLLHUP | EPOLLERR)) { /* reset or fully closed: a disconnect */
        conn_close(c);
        return;
    }
    if (ev & EPOLLOUT)
        conn_flush(c);
}

static void bury(void) {
    while (G.grave) {
        Conn *c = G.grave;
        G.grave = c->grave_next;
        plasm_buf_free(&c->in);
        plasm_buf_free(&c->out);
        free(c);
    }
}

static void on_signal(int sig) {
    (void)sig;
    G.stop = 1;
}

/* ============================================================================ CLI tools */

static int read_all_stdin(PlasmBuf *b) {
    char buf[65536];
    for (;;) {
        int64_t r = plasm_sys_read(0, buf, sizeof(buf));
        if (r > 0) {
            plasm_buf_put(b, buf, (size_t)r);
            continue;
        }
        if (r == -EINTR)
            continue;
        return r < 0 ? -1 : 0;
    }
}

/* 0 when the whole line reached stdout, -1 otherwise (the caller exits non-zero: truncated ids must not look
   like a successful tokenization) */
static int print_ids(const PlasmIds *ids) {
    PlasmBuf o = {0};
    for (size_t i = 0; i < ids->n; i++)
        plasm_buf_printf(&o, i ? " %d" : "%d", ids->v[i]);
    plasm_buf_putc(&o, '\n');
    int rc = write_fd_all(1, o.p, o.n);
    plasm_buf_free(&o);
    return rc;
}

static void usage(void) {
    static const char u[] =
        "usage: plasm_openai_serve --engine ENGINE --gguf GGUF_OR_DIR [--host 127.0.0.1] [--port 18563]\n"
        "                          [--model qwen4-35b-a3b-plasm] [--model-dir DIR]\n"
        "       plasm_openai_serve --gguf GGUF_OR_DIR --tokenize [--special] < text\n"
        "       plasm_openai_serve --gguf GGUF_OR_DIR --render < chat-request.json\n";
    write_fd_all(2, u, sizeof(u) - 1);
}

static int parse_ipv4(const char *s, uint32_t *out) {
    if (!strcmp(s, "localhost"))
        s = "127.0.0.1";
    unsigned a[4];
    int k = 0;
    const char *p = s;
    for (; k < 4; k++) {
        if (*p < '0' || *p > '9')
            return 0;
        unsigned v = 0;
        int nd = 0;
        while (*p >= '0' && *p <= '9' && nd < 4) {
            v = v * 10 + (unsigned)(*p++ - '0');
            nd++;
        }
        if (v > 255)
            return 0;
        a[k] = v;
        if (k < 3) {
            if (*p != '.')
                return 0;
            p++;
        }
    }
    if (*p)
        return 0;
    *out = a[0] | (a[1] << 8) | (a[2] << 16) | (a[3] << 24); /* network byte order in memory */
    return 1;
}

int main(int argc, char **argv) {
    Args a = {NULL, NULL, "127.0.0.1", "qwen4-35b-a3b-plasm", NULL, 18563};
    const char *env_md = getenv("PLASM_MODEL_DIR");
    a.model_dir = env_md;
    int tokenize = 0, special = 0, render = 0;
    for (int i = 1; i < argc; i++) {
        const char *o = argv[i];
        const char *val = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name, dst)                                                                                                 \
    if (!strcmp(o, name)) {                                                                                            \
        if (!val) {                                                                                                    \
            usage();                                                                                                   \
            return 2;                                                                                                  \
        }                                                                                                              \
        dst = val;                                                                                                     \
        i++;                                                                                                           \
        continue;                                                                                                      \
    }
        OPT("--engine", a.engine)
        OPT("--gguf", a.gguf)
        OPT("--host", a.host)
        OPT("--model", a.model)
        OPT("--model-id", a.model)
        OPT("--model-dir", a.model_dir)
#undef OPT
        if (!strcmp(o, "--port") && val) {
            char *end;
            long p = strtol(val, &end, 10);
            if (*end || p < 0 || p > 65535) {
                usage();
                return 2;
            }
            a.port = (int)p;
            i++;
            continue;
        }
        if (!strcmp(o, "--tokenize")) {
            tokenize = 1;
            continue;
        }
        if (!strcmp(o, "--special")) {
            special = 1;
            continue;
        }
        if (!strcmp(o, "--render")) {
            render = 1;
            continue;
        }
        if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            usage();
            return 0;
        }
        usage();
        return 2;
    }
    if (!a.gguf || (!a.engine && !tokenize && !render)) {
        usage();
        return 2;
    }
    char err[1024];
    double t0 = now_s();
    G.vocab = plasm_vocab_load(a.gguf, err, sizeof(err));
    if (!G.vocab) {
        logf_("%s", err);
        return 1;
    }
    if (plasm_vocab_check_qwen4(G.vocab, err, sizeof(err)) != 0) { /* the ids below are Qwen4-35B-A3B ids */
        logf_("%s", err);
        plasm_vocab_free(G.vocab);
        return 1;
    }
    if (tokenize || render) {
        PlasmBuf in = {0};
        if (read_all_stdin(&in) != 0)
            return 1;
        PlasmIds ids = {0};
        if (tokenize) {
            plasm_vocab_encode(G.vocab, (const uint8_t *)(in.p ? in.p : ""), in.n, special, &ids);
        } else {
            PlasmJsonDoc *d = plasm_json_parse(in.p ? in.p : "", in.n, err, sizeof(err));
            PlasmPrompt p = {0};
            if (!d || plasm_render_qwen4_chat(plasm_json_root(d), &p, NULL, err, sizeof(err)) != 0 ||
                plasm_vocab_encode_prompt(G.vocab, &p, &ids, err, sizeof(err)) != 0) {
                logf_("%s", err);
                plasm_prompt_free(&p);
                plasm_json_free(d);
                plasm_ids_free(&ids);
                plasm_buf_free(&in);
                plasm_vocab_free(G.vocab);
                return 3;
            }
            plasm_prompt_free(&p);
            plasm_json_free(d);
        }
        int wrote = print_ids(&ids);
        plasm_ids_free(&ids);
        plasm_buf_free(&in);
        plasm_vocab_free(G.vocab);
        if (wrote != 0) {
            logf_("could not write the ids to stdout");
            return 1;
        }
        return 0;
    }
    logf_("vocabulary %s: %u tokens, eos %d, loaded in %.2f s", plasm_vocab_path(G.vocab), plasm_vocab_size(G.vocab),
          plasm_vocab_eos(G.vocab), now_s() - t0);
    /* The chat template is built in (tool_call.c: the Qwen4-35B-A3B template, pinned); say so when the GGUF
       carries a template that does not look like that one. */
    size_t tl;
    const char *tpl = plasm_vocab_chat_template(G.vocab, &tl);
    if (!memmem(tpl, tl, "Reasoning effort is set to", 26))
        logf_("note: the GGUF chat template does not look like the Qwen4-35B-A3B template this front renders");
    uint32_t addr;
    if (!parse_ipv4(a.host, &addr)) {
        logf_("--host must be an IPv4 address");
        return 2;
    }
    G.a = a;
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal; /* no SA_RESTART: epoll_wait returns -EINTR */
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    G.epfd = (int)plasm_sys_epoll_create1(EPOLL_CLOEXEC);
    if (G.epfd < 0) {
        logf_("epoll_create1 failed");
        return 1;
    }
    uint16_t bound = 0;
    int64_t lfd = plasm_http_listen_tcp4(addr, (uint16_t)a.port, &bound);
    if (lfd < 0) {
        logf_("cannot listen on %s:%d (errno %lld)", a.host, a.port, (long long)-lfd);
        return 1;
    }
    G.lfd = (int)lfd;
    if (ep_set(G.lfd, EPOLLIN, TAG_LISTEN, EPOLL_CTL_ADD) != 0) {
        logf_("epoll_ctl(ADD) for the listening socket failed");
        return 1;
    }

    Engine *e = &G.eng;
    e->path = a.engine;
    e->model_dir = a.model_dir;
    e->in_fd = e->out_fd = -1;
    e->next_rid = 1;
    if (eng_spawn() != 0) {
        logf_("cannot start the engine %s", a.engine);
        return 1;
    }
    logf_("listening on %s:%u", a.host, bound);

    struct epoll_event evs[256];
    while (!G.stop) {
        int64_t n = plasm_sys_epoll_wait(G.epfd, evs, 256, linger_sweep());
        if (n == -EINTR)
            continue;
        if (n < 0) {
            logf_("epoll_wait failed (%lld)", (long long)n);
            break;
        }
        for (int64_t i = 0; i < n && !G.stop; i++) {
            uint64_t tag = evs[i].data.u64;
            uint32_t ev = evs[i].events;
            if (tag == TAG_LISTEN) {
                accept_all();
            } else if (tag == TAG_ENG_OUT) {
                if (e->out_fd >= 0)
                    eng_readable();
            } else if (tag == TAG_ENG_IN) {
                if (e->in_fd >= 0)
                    eng_flush();
            } else {
                conn_event((Conn *)(uintptr_t)tag, ev);
            }
        }
        bury();
    }
    int rc = G.stop == 2 ? 1 : 0;
    logf_("shutting down");
    plasm_sys_close(G.lfd);
    while (G.conns) /* idle keep-alive clients and unfinished answers */
        conn_close(G.conns);
    bury();
    if (e->in_fd >= 0) {
        plasm_sys_close(e->in_fd); /* the engine exits at the next request boundary */
        e->in_fd = -1;
    }
    if (e->pid > 0) {
        for (int k = 0; k < 100 && e->pid > 0; k++) {
            eng_reap(0);
            if (e->pid > 0) {
                struct timespec ts = {0, 50 * 1000 * 1000};
                nanosleep(&ts, NULL);
            }
        }
        if (e->pid > 0) {
            kill(e->pid, SIGKILL);
            eng_reap(1);
        }
    }
    plasm_vocab_free(G.vocab);
    return rc;
}
