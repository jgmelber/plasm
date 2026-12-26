// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_openai_serve_conn.c - the connection state machine of plasm_openai_serve.c with the raw
 * syscalls of http_epoll.o mocked: lingering close, combined EPOLLIN|EPOLLOUT events and request-line checks.
 * Every plasm_sys_* call succeeds; read() returns the scripted input, then EAGAIN.
 */
#define main plasm_openai_serve_main
#include "plasm_openai_serve.c"
#undef main

/* ------------------------------------------------------------------------------------------- syscall mocks */

static struct {
    const char *in;
    size_t in_n, in_off;
    int in_eof;
    PlasmBuf out;
    int shutdown_calls, close_calls;
} M;

int64_t plasm_sys_epoll_create1(int flags) {
    (void)flags;
    return 100;
}
int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *event) {
    (void)epfd, (void)op, (void)fd, (void)event;
    return 0;
}
int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout_ms) {
    (void)epfd, (void)events, (void)maxevents, (void)timeout_ms;
    return 0;
}
int64_t plasm_sys_accept4(int fd, void *addr, uint32_t *addrlen, int flags) {
    (void)fd, (void)addr, (void)addrlen, (void)flags;
    return -EAGAIN;
}
int64_t plasm_sys_setsockopt(int fd, int level, int optname, const void *optval, uint32_t optlen) {
    (void)fd, (void)level, (void)optname, (void)optval, (void)optlen;
    return 0;
}
int64_t plasm_sys_read(int fd, void *buf, uint64_t count) {
    (void)fd;
    if (M.in_off < M.in_n) {
        size_t k = M.in_n - M.in_off < count ? M.in_n - M.in_off : (size_t)count;
        memcpy(buf, M.in + M.in_off, k);
        M.in_off += k;
        return (int64_t)k;
    }
    return M.in_eof ? 0 : -EAGAIN;
}
int64_t plasm_sys_write(int fd, const void *buf, uint64_t count) {
    (void)fd;
    plasm_buf_put(&M.out, buf, (size_t)count);
    return (int64_t)count;
}
int64_t plasm_sys_close(int fd) {
    (void)fd;
    M.close_calls++;
    return 0;
}
int64_t plasm_sys_shutdown(int fd, int how) {
    (void)fd, (void)how;
    M.shutdown_calls++;
    return 0;
}
int64_t plasm_http_listen_tcp4(uint32_t ip, uint16_t port, uint16_t *out_bound_port) {
    (void)ip, (void)port, (void)out_bound_port;
    return -1;
}
int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len) {
    (void)fd, (void)buf, (void)len; /* logs are not checked */
    return (int64_t)len;
}

/* ------------------------------------------------------------------------------------------- harness */

static int checks, failures;
#define CHECK(c)                                                                                                       \
    do {                                                                                                               \
        checks++;                                                                                                      \
        if (!(c)) {                                                                                                    \
            failures++;                                                                                                \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c);                                    \
        }                                                                                                              \
    } while (0)

static Conn *new_conn(const char *in, size_t n) {
    M.in = in;
    M.in_n = n;
    M.in_off = 0;
    M.in_eof = 0;
    M.out.n = 0;
    M.shutdown_calls = M.close_calls = 0;
    Conn *c = calloc(1, sizeof(*c));
    if (!c)
        abort();
    c->fd = 7;
    c->ev = EPOLLIN | EPOLLRDHUP;
    c->all_next = G.conns;
    if (G.conns)
        G.conns->all_prev = c;
    G.conns = c;
    return c;
}

static int linger_list_ok(void) {
    size_t k = 0;
    for (Conn *c = G.linger; c; c = c->linger_next) {
        if (c->linger_next == c || ++k > 1000)
            return 0; /* a self-loop or a cycle */
    }
    return 1;
}

static int out_starts(const char *s) { return M.out.n >= strlen(s) && !memcmp(M.out.p, s, strlen(s)); }

static int out_count(const char *s) {
    size_t l = strlen(s), k = 0;
    for (size_t i = 0; i + l <= M.out.n; i++)
        if (!memcmp(M.out.p + i, s, l))
            k++;
    return (int)k;
}

static int out_has(const char *s) { return out_count(s) > 0; }

/* the reviewed sequence: one EPOLLIN|EPOLLOUT event whose read answers with Connection: close */
static void one_event(const char *req, size_t n, const char *status) {
    Conn *c = new_conn(req, n);
    conn_event(c, EPOLLIN | EPOLLOUT);
    CHECK(out_starts(status));
    CHECK(!c->closed && c->lingering);
    CHECK(M.shutdown_calls == 1);
    CHECK(G.linger == c && c->linger_next == NULL);
    CHECK(linger_list_ok());
    /* more combined events, a direct flush and a second linger: still one shutdown and one list entry */
    conn_event(c, EPOLLIN | EPOLLOUT);
    conn_flush(c);
    conn_linger(c);
    conn_event(c, EPOLLOUT);
    CHECK(M.shutdown_calls == 1);
    CHECK(G.linger == c && c->linger_next == NULL);
    CHECK(linger_list_ok());
    if (linger_list_ok()) /* a corrupted list would make the sweep spin forever */
        CHECK(linger_sweep() > 0); /* the deadline is still ahead */
    /* EOF from the client ends the linger */
    M.in_eof = 1;
    conn_event(c, EPOLLIN);
    CHECK(c->closed && G.linger == NULL);
    CHECK(M.close_calls == 1);
    bury();
}

/* two connections lingering at once: the list keeps both, no cycle */
static void two_lingering(void) {
    static const char req[] = "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
    Conn *a = new_conn(req, sizeof(req) - 1);
    conn_event(a, EPOLLIN | EPOLLOUT);
    Conn *b = new_conn(req, sizeof(req) - 1);
    conn_event(b, EPOLLIN | EPOLLOUT);
    conn_event(a, EPOLLOUT);
    conn_event(b, EPOLLIN | EPOLLOUT);
    CHECK(G.linger == b && b->linger_next == a && a->linger_next == NULL);
    CHECK(linger_list_ok());
    conn_close(b);
    CHECK(G.linger == a && a->linger_next == NULL);
    conn_close(a);
    CHECK(G.linger == NULL);
    bury();
}

static void request_line(const char *req, size_t n, const char *status) {
    Conn *c = new_conn(req, n);
    conn_event(c, EPOLLIN);
    if (!out_starts(status))
        fprintf(stderr, "request %zu bytes: got %.*s\n", n, (int)(M.out.n < 40 ? M.out.n : 40), M.out.p ? M.out.p : "");
    CHECK(out_starts(status));
    if (!c->closed)
        conn_close(c);
    bury();
}

/* a whole request in one read (request_line's shape, named for the cases that are about the body) */
static void one_read(const char *req, size_t n, const char *status) { request_line(req, n, status); }

/* The same request delivered `step` bytes per read, as a client on a slow link sends it: one answer, and for a
   request that is not refused mid-stream it comes only once the last piece is in. */
static void split_reads(const char *req, size_t n, size_t step, const char *status) {
    Conn *c = new_conn(req, 0);
    size_t fed = 0;
    while (fed < n && !M.out.n) { /* a framing error is answered where it is found; feeding past it proves nothing */
        fed = fed + step < n ? fed + step : n;
        M.in_n = fed;
        conn_event(c, EPOLLIN);
    }
    if (!out_starts(status))
        fprintf(stderr, "split %zu bytes by %zu: got %.*s\n", n, step, (int)(M.out.n < 60 ? M.out.n : 60),
                M.out.p ? M.out.p : "");
    CHECK(out_starts(status));
    CHECK(out_count("HTTP/1.1 ") == 1);       /* one answer, not one per read */
    CHECK(status[9] != '2' || fed == n);      /* nothing is served before the whole body is in */
    if (!c->closed)
        conn_close(c);
    bury();
}

/* Transfer-Encoding: chunked request bodies (RFC 9112 7.1). The reference client is lemonnetes' gateway, which
   re-frames every request it forwards as chunked with no Content-Length. */
static void chunked_bodies(void) {
    /* one chunk, and the body reaches the route: GET keeps the answer independent of the engine */
    static const char one[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
    one_read(one, sizeof(one) - 1, "HTTP/1.1 200 ");
    /* several chunks, a chunk extension, leading zeros, upper and lower case hex, and a trailer field */
    static const char many[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                               "5;name=value\r\nhello\r\n00000001\r\n \r\nA\r\n0123456789\r\nb\r\nworld\x21 here\r\n"
                               "0\r\nX-Checksum: 1234\r\n\r\n";
    one_read(many, sizeof(many) - 1, "HTTP/1.1 200 ");
    /* the header name is matched without case, as any field name is */
    static const char mixed_case[] = "GET /health HTTP/1.1\r\ntRaNsFeR-eNcOdInG: ChUnKeD\r\n\r\n1\r\nx\r\n0\r\n\r\n";
    one_read(mixed_case, sizeof(mixed_case) - 1, "HTTP/1.1 200 ");
    /* empty list elements are legal in a transfer-coding list; the coding is still only chunked */
    static const char ows[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: ,  chunked ,\r\n\r\n0\r\n\r\n";
    one_read(ows, sizeof(ows) - 1, "HTTP/1.1 200 ");
    /* an empty body is a body: the 0-size chunk alone, with no trailer field */
    static const char empty[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    one_read(empty, sizeof(empty) - 1, "HTTP/1.1 200 ");

    /* the decoded bytes are what the route sees: anything but an exact reassembly of "[1,2,3,4,5]" is a JSON
       parse error rather than this message, so it checks the content and not just the framing */
    static const char json[] = "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                               "1\r\n[\r\n3\r\n1,2\r\n4\r\n,3,4\r\n2\r\n,5\r\n1\r\n]\r\n0\r\n\r\n";
    Conn *c = new_conn(json, sizeof(json) - 1);
    conn_event(c, EPOLLIN);
    CHECK(out_starts("HTTP/1.1 400 "));
    CHECK(out_has("body must be a JSON object"));
    if (!c->closed)
        conn_close(c);
    bury();

    /* arrival is not framing: the same bodies one byte, then three bytes, at a time */
    split_reads(one, sizeof(one) - 1, 1, "HTTP/1.1 200 ");
    split_reads(many, sizeof(many) - 1, 1, "HTTP/1.1 200 ");
    split_reads(many, sizeof(many) - 1, 3, "HTTP/1.1 200 ");
    split_reads(mixed_case, sizeof(mixed_case) - 1, 1, "HTTP/1.1 200 ");
    split_reads(ows, sizeof(ows) - 1, 1, "HTTP/1.1 200 ");
    split_reads(empty, sizeof(empty) - 1, 1, "HTTP/1.1 200 ");
    split_reads(json, sizeof(json) - 1, 1, "HTTP/1.1 400 ");

    /* the body ends exactly where the encoding says: a second request in the same buffer is answered too */
    static const char pipelined[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
                                    "GET /health HTTP/1.1\r\n\r\n";
    c = new_conn(pipelined, sizeof(pipelined) - 1);
    conn_event(c, EPOLLIN);
    CHECK(out_count("HTTP/1.1 200 ") == 2);
    if (!c->closed)
        conn_close(c);
    bury();
    /* the decoder starts over with each request: a second and a third chunked body on the same connection are
       decoded from their own first byte, whole and one byte per read, and the route sees the third one's bytes */
    static const char again[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
                                "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
                                "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                                "1\r\n[\r\n3\r\n1,2\r\n4\r\n,3,4\r\n2\r\n,5\r\n1\r\n]\r\n0\r\n\r\n";
    static const size_t again_steps[] = {sizeof(again) - 1, 1};
    for (size_t k = 0; k < 2; k++) {
        c = new_conn(again, 0);
        for (size_t fed = 0; fed < sizeof(again) - 1;) {
            fed = fed + again_steps[k] < sizeof(again) - 1 ? fed + again_steps[k] : sizeof(again) - 1;
            M.in_n = fed;
            conn_event(c, EPOLLIN);
        }
        CHECK(out_count("HTTP/1.1 200 ") == 2);
        CHECK(out_count("HTTP/1.1 ") == 3);
        CHECK(out_has("body must be a JSON object"));
        if (!c->closed)
            conn_close(c);
        bury();
    }

    /* Expect: 100-continue is answered once, when the header block is in and the body is not; the request is
       then answered as usual */
    static const char expect_req[] =
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
    size_t expect_head = (size_t)(strstr(expect_req, "\r\n\r\n") + 4 - expect_req);
    c = new_conn(expect_req, expect_head);
    conn_event(c, EPOLLIN);
    CHECK(out_count("HTTP/1.1 100 Continue\r\n\r\n") == 1 && out_count("HTTP/1.1 ") == 1);
    M.in_n = expect_head + 4; /* part of the body */
    conn_event(c, EPOLLIN);
    CHECK(out_count("HTTP/1.1 ") == 1);
    M.in_n = sizeof(expect_req) - 1;
    conn_event(c, EPOLLIN);
    CHECK(out_count("HTTP/1.1 100 Continue\r\n\r\n") == 1 && out_count("HTTP/1.1 200 ") == 1);
    CHECK(out_count("HTTP/1.1 ") == 2);
    if (!c->closed)
        conn_close(c);
    bury();

    /* a body the client cuts short and then half-closes is not answered: the connection closes */
    static const char cut[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab";
    c = new_conn(cut, sizeof(cut) - 1);
    M.in_eof = 1;
    conn_event(c, EPOLLIN);
    CHECK(M.out.n == 0);
    CHECK(c->closed);
    if (!c->closed)
        conn_close(c);
    bury();

    /* malformed framing is a 400, never a body silently cut short */
    static const char *const bad[] = {
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nxx\r\n0\r\n\r\n",   /* not hex */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\r\n0\r\n\r\n",            /* no chunk-size */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2 x\r\n{}\r\n0\r\n\r\n",   /* junk after the size */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n",       /* no CRLF after data */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\r0\r\n\r\n",     /* CR, then not LF */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFFF\r\nx\r\n0\r\n\r\n", /* overflows */
        /* a lone CR or LF is not a line end: a hop that took it for one would frame the same bytes differently */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2;a\nb\r\n{}\r\n0\r\n\r\n", /* LF in a chunk-ext */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2;a\rb\r\n{}\r\n0\r\n\r\n", /* CR in a chunk-ext */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX: a\nb\r\n\r\n",      /* LF in a trailer */
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX: a\rb\r\n\r\n",      /* CR in a trailer */
    };
    for (size_t k = 0; k < sizeof(bad) / sizeof(bad[0]); k++) {
        one_read(bad[k], strlen(bad[k]), "HTTP/1.1 400 ");
        split_reads(bad[k], strlen(bad[k]), 1, "HTTP/1.1 400 ");
    }

    /* the cap on a Content-Length body holds for a chunked one, on the size a chunk declares and on their sum,
       so neither a single oversize chunk nor a run of them can make the front hold more than MAX_BODY */
    static const char big_one[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4000001\r\n";
    one_read(big_one, sizeof(big_one) - 1, "HTTP/1.1 413 ");
    static const char big_sum[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n4000000\r\n";
    one_read(big_sum, sizeof(big_sum) - 1, "HTTP/1.1 413 ");
    /* a chunk-size line that never ends is an error, not a buffer the connection sits on */
    PlasmBuf lb = {0};
    plasm_buf_puts(&lb, "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n");
    for (size_t k = 0; k < TE_LINE_MAX + 8; k++)
        plasm_buf_put(&lb, "0", 1);
    one_read(lb.p, lb.n, "HTTP/1.1 400 ");
    plasm_buf_free(&lb);
    /* the limit is on the line, not on how it arrives: TE_LINE_MAX bytes are taken whole and one byte per read
       (where the CR is in before its LF), and one byte more is refused both ways */
    for (size_t over = 0; over < 2; over++) {
        const char *status = over ? "HTTP/1.1 400 " : "HTTP/1.1 200 ";
        plasm_buf_puts(&lb, "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1;");
        for (size_t k = 2; k < TE_LINE_MAX + over; k++)
            plasm_buf_put(&lb, "x", 1);
        plasm_buf_puts(&lb, "\r\nA\r\n0\r\n\r\n");
        one_read(lb.p, lb.n, status);
        split_reads(lb.p, lb.n, 1, status);
        plasm_buf_free(&lb);
    }
    /* an encoding that cannot finish inside the input buffer is refused rather than waited for. One chunk of
       MAX_BODY bytes is within the cap, so nothing is answered while its trailer section is open; trailer lines
       then fill the buffer, and that is what the 413 is for */
    plasm_buf_puts(&lb, "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4000000\r\n");
    plasm_buf_reserve(&lb, MAX_BODY);
    memset(lb.p + lb.n, 'a', MAX_BODY);
    lb.n += MAX_BODY;
    plasm_buf_puts(&lb, "\r\n0\r\n");
    size_t body_end = lb.n;
    char tline[1000];
    memset(tline, 'a', sizeof(tline));
    memcpy(tline, "X: ", 3);
    memcpy(tline + sizeof(tline) - 2, "\r\n", 2);
    while (lb.n <= IN_CAP)
        plasm_buf_put(&lb, tline, sizeof(tline));
    c = new_conn(lb.p, body_end);
    conn_event(c, EPOLLIN);
    CHECK(M.out.n == 0);
    M.in_n = lb.n;
    conn_event(c, EPOLLIN);
    CHECK(out_starts("HTTP/1.1 413 "));
    CHECK(out_count("HTTP/1.1 ") == 1);
    if (!c->closed)
        conn_close(c);
    bury();
    plasm_buf_free(&lb);

    /* codings we cannot decode, and the framing a 1.0 hop must not be able to disagree about */
    static const char gzip_chunked[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n";
    one_read(gzip_chunked, sizeof(gzip_chunked) - 1, "HTTP/1.1 501 ");
    static const char twice[] = "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n";
    one_read(twice, sizeof(twice) - 1, "HTTP/1.1 501 ");
    static const char two_hdrs[] =
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    one_read(two_hdrs, sizeof(two_hdrs) - 1, "HTTP/1.1 501 ");
    static const char http10[] = "GET /health HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    one_read(http10, sizeof(http10) - 1, "HTTP/1.1 400 ");

    /* Content-Length is untouched by any of it */
    static const char len_body[] = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 11\r\n\r\n[1,2,3,4,5]";
    c = new_conn(len_body, sizeof(len_body) - 1);
    conn_event(c, EPOLLIN);
    CHECK(out_starts("HTTP/1.1 400 "));
    CHECK(out_has("body must be a JSON object"));
    if (!c->closed)
        conn_close(c);
    bury();
    split_reads(len_body, sizeof(len_body) - 1, 1, "HTTP/1.1 400 ");
    static const char len_get[] = "GET /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
    one_read(len_get, sizeof(len_get) - 1, "HTTP/1.1 200 ");
}

int main(void) {
    alarm(30); /* a regression that spins fails instead of hanging the test run */
    G.epfd = 100;
    G.eng.state = E_READY;
    G.eng.max_total = 0; /* body_limit() without a vocabulary */
    G.eng.in_fd = G.eng.out_fd = -1;

    static const char close_req[] = "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
    one_event(close_req, sizeof(close_req) - 1, "HTTP/1.1 200 ");
    static const char dup_len[] = "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}";
    one_event(dup_len, sizeof(dup_len) - 1, "HTTP/1.1 400 ");
    static const char te_len[] =
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}";
    one_event(te_len, sizeof(te_len) - 1, "HTTP/1.1 400 ");
    two_lingering();

    /* NUL, control characters and DEL in the request line are a 400, never a route */
    static const char nul_target[] = "GET /health\0/hidden HTTP/1.1\r\n\r\n";
    request_line(nul_target, sizeof(nul_target) - 1, "HTTP/1.1 400 ");
    static const char nul_method[] = "GE\0T /health HTTP/1.1\r\n\r\n";
    request_line(nul_method, sizeof(nul_method) - 1, "HTTP/1.1 400 ");
    static const char ctl_target[] = "GET /health\x01 HTTP/1.1\r\n\r\n";
    request_line(ctl_target, sizeof(ctl_target) - 1, "HTTP/1.1 400 ");
    static const char del_target[] = "GET /he\x7flth HTTP/1.1\r\n\r\n";
    request_line(del_target, sizeof(del_target) - 1, "HTTP/1.1 400 ");
    static const char nul_version[] = "GET /health HTTP/1.\0\r\n\r\n";
    request_line(nul_version, sizeof(nul_version) - 1, "HTTP/1.1 400 ");
    /* the proxy's request-line grammar: one SP each side of a visible-ASCII target (0x1c, 0x1e, 0x85 and 0xa0 are
       whitespace to Python's str.split, and a target with them must not reach a route on either front) */
    static const char *const bad_lines[] = {
        "POST\x1c/shutdown HTTP/1.1\r\n\r\n", "POST\x1e/shutdown HTTP/1.1\r\n\r\n",
        "POST\x85/shutdown HTTP/1.1\r\n\r\n", "POST\xa0/shutdown HTTP/1.1\r\n\r\n",
        "POST\t/shutdown HTTP/1.1\r\n\r\n",   "POST  /shutdown HTTP/1.1\r\n\r\n",
        "POST /shutdown  HTTP/1.1\r\n\r\n",    "GET /he\x85lth HTTP/1.1\r\n\r\n",
        "GET /he\xa0lth HTTP/1.1\r\n\r\n",     "GET /h\xc3\xa9 HTTP/1.1\r\n\r\n",
        "GET /health HTTP/1.1 \r\n\r\n",        "GET /health HTTP/2.0\r\n\r\n",
    };
    for (size_t k = 0; k < sizeof(bad_lines) / sizeof(bad_lines[0]); k++)
        request_line(bad_lines[k], strlen(bad_lines[k]), "HTTP/1.1 400 ");
    static const char ok_line[] = "GET /health HTTP/1.1\r\n\r\n";
    request_line(ok_line, sizeof(ok_line) - 1, "HTTP/1.1 200 ");

    chunked_bodies();

    plasm_buf_free(&M.out);
    printf("test_openai_serve_conn: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
