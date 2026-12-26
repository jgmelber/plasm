/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * See LICENSE. */

/* SPDX-License-Identifier: MIT
 * CPU test of the DSv4.1 HTTP front: a forked client sends 6 concurrent token-id /v1/completions
 * requests (the openai_proxy.py backend protocol) to the server running the serving core on 4 fake
 * ranks with the simulated model of test_serve.c; every SSE stream must carry exactly its ground truth.
 *   test_http ENGRAM_LUT BLOB_DIR...
 */
#define main serve_main
#include "test_serve.c"
#undef main
#include "dsv41_http.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

static Dsv41Http hs;

/* count the tokens generated for each ground-truth request (wraps the HTTP front's emit) */
static void (*http_emit)(void *, uint64_t, uint32_t, int);
static U toks_of[NREQ];
static void count_emit(void *ctx, uint64_t id, uint32_t t, int last) {
    for (U sl = 0; sl < sv.max_reqs; ++sl)
        if (sv.tok[sl] && sv.reqs[sl].req_id == id) { toks_of[req_of(&sv.st[sl])]++; break; }
    http_emit(ctx, id, t, last);
}

static int dial(uint16_t port) {
    const int f = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(0x7f000001);
    if (f < 0 || connect(f, (struct sockaddr *)&a, sizeof a)) return -1;
    struct timeval tv = {60, 0};
    setsockopt(f, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    return f;
}

/* POST request q of the ground-truth set; returns the socket or -1 */
static int send_req(int f, U q) {
    if (f < 0) return -1;
    static char body[16384], req[20000];
    int n = snprintf(body, sizeof body, "{\"model\":\"m\",\"prompt_token_ids\":[");
    for (U p = 0; p < plen[q]; ++p) n += snprintf(body + n, sizeof body - n, "%s%u", p ? "," : "", truth(q, p));
    n += snprintf(body + n, sizeof body - n, "],\"max_tokens\":%u,\"stream\":true,\"ignore_eos\":false,\"temperature\":0}", gen[q]);
    const int m = snprintf(req, sizeof req, "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", n, body);
    for (int o = 0; o < m;) { const ssize_t w = write(f, req + o, (size_t)(m - o)); if (w <= 0) { close(f); return -1; } o += (int)w; }
    return f;
}

/* read the whole stream of request q and compare it with ground truth; 0 when exact */
static int check_stream(int f, U q) {
    static char buf[1 << 20];
    size_t n = 0;
    for (;;) { const ssize_t r = read(f, buf + n, sizeof buf - 1 - n); if (r <= 0) break; n += (size_t)r; }
    buf[n] = 0;
    close(f);
    U got = 0, wrong = 0;
    const int ok_hdr = strstr(buf, "HTTP/1.1 200 OK") && strstr(buf, "text/event-stream") && strstr(buf, "X-Plasm-Radix-Hit-Tokens:");
    for (char *p = strstr(buf, "data: {"); p; p = strstr(p + 1, "data: {")) {
        char *t = strstr(p, "\"text\":\"") + 8, *e = strchr(t, '"');
        while (t < e) {
            char *x;
            const unsigned long v = strtoul(t, &x, 10);
            if (x == t) { ++t; continue; }
            wrong += got >= gen[q] || v != truth(q, plen[q] + got);
            got++; t = x;
        }
    }
    const int done = strstr(buf, "data: [DONE]") != NULL;
    if (!ok_hdr || !done || wrong || got != gen[q]) {
        printf("  client: request %u header %d done %d tokens %u/%u wrong %u\n", q, ok_hdr, done, got, gen[q], wrong);
        return 1;
    }
    return 0;
}

/* a raw request that must get a 400 */
static int expect_400(uint16_t port, const char *g) {
    const int f = dial(port);
    if (f < 0 || write(f, g, strlen(g)) < 0) return 1;
    char b[512] = {0};
    const ssize_t r = read(f, b, sizeof b - 1);
    close(f);
    if (r < 0 || !strstr(b, "400")) { printf("  client: bad request not rejected: %.40s\n", g); return 1; }
    return 0;
}

/* Even a multi-buffer prompt must be parsed before reporting the token counts. */
static int long_body(uint16_t port, U n, const char *param) {
    const int f = dial(port);
    if (f < 0) return 1;
    const size_t cap = (size_t)n * 8 + 256;
    char *body = malloc(cap), *req = malloc(cap + 256);
    if (!body || !req) { close(f); free(body); free(req); return 1; }
    size_t k = (size_t)snprintf(body, cap, "{\"prompt_token_ids\":[");
    for (U p = 0; p < n; ++p) k += (size_t)snprintf(body + k, cap - k, "%s%u", p ? "," : "", 100000u + p % 29000u);
    k += (size_t)snprintf(body + k, cap - k, "],\"max_tokens\":8}");
    const int m = snprintf(req, cap + 256, "POST /v1/completions HTTP/1.1\r\nContent-Length: %zu\r\n\r\n%s", k, body);
    int bad = 0;
    for (int o = 0; o < m;) { const ssize_t w = write(f, req + o, (size_t)(m - o)); if (w <= 0) break; o += (int)w; }
    char b[1024] = {0};
    size_t r = 0;   /* the reply may come in several writes (header, body): read to EOF */
    for (;;) { const ssize_t q = read(f, b + r, sizeof b - 1 - r); if (q <= 0) break; r += (size_t)q; }
    close(f);
    char want[384];
    snprintf(want, sizeof want,
             "{\"error\":{\"message\":\"This model's maximum context length is 1008 tokens. "
             "You requested %u input tokens and 8 output tokens.\",\"type\":\"invalid_request_error\","
             "\"param\":\"%s\",\"code\":\"context_length_exceeded\"}}", n, param);
    const char *json = strstr(b, "\r\n\r\n");
    if (strncmp(b, "HTTP/1.1 400 ", 13) || !json || strcmp(json + 4, want)) {
        printf("  client: %u-id body (%zu bytes): want %s, got %s\n", n, k, want, r ? b : "(no reply)"); bad = 1;
    }
    free(body); free(req);
    return bad;
}

static int client(uint16_t port) {
    enum { NC = 6 };
    int fd[NC], bad = 0;
    for (U q = 0; q < NC; ++q) if ((fd[q] = send_req(dial(port), q)) < 0) return 10;
    for (U q = 0; q < NC; ++q) bad |= check_stream(fd[q], q);
    /* bad requests: no prompt, negative Content-Length */
    bad |= expect_400(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}");
    bad |= expect_400(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n{}");
    bad |= long_body(port, 300000, "prompt_token_ids");   /* ~2.1 MB */
    bad |= long_body(port, 1001, "max_tokens");            /* one token over the limit with output */
    /* above HT_REQ_MAX: refused from the header, before any body byte is buffered */
    bad |= expect_400(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n{}");
    /* hang up mid-stream (request 3, 60 tokens), then a new client must get an exact stream while
     * the dropped request is still in its slot */
    {
        const int f = send_req(dial(port), 3);
        if (f < 0) return 11;
        char b[4096];
        size_t n = 0;
        while (n < sizeof b - 1) {
            const ssize_t r = read(f, b + n, sizeof b - 1 - n);
            if (r <= 0) break;
            n += (size_t)r; b[n] = 0;
            if (strstr(b, "data: {")) break;
        }
        close(f);
        const int g = send_req(dial(port), 4);
        if (g < 0) return 12;
        bad |= check_stream(g, 4);
    }
    /* a burst above the request slots (16): the extra requests wait in FIFO order, none is refused */
    {
        enum { NB = 18 };
        int b[NB];
        /* A fast simulated engine can finish a request during the next TCP handshake. */
        for (U q = 0; q < NB; ++q) if ((b[q] = dial(port)) < 0) return 13;
        for (U q = 0; q < NB; ++q) if (send_req(b[q], q % 6) < 0) return 13;
        for (U q = 0; q < NB; ++q) bad |= check_stream(b[q], q % 6);
    }
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ENGRAM_LUT BLOB_DIR...\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(lut, sizeof lut, 1, f) != 1) { printf("no LUT\nHTTP_FAIL\n"); return 1; }
    fclose(f);
    const char *why = "";
    if (dsv41_engine_init(&e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD, 4096, (const char *const *)argv + 2, 1, &why)) {
        printf("engine init: %s\nHTTP_FAIL\n", why); return 1;
    }
    rot = malloc(4096ull * 64 * sizeof(float)); rot_yarn = malloc(4096ull * 64 * sizeof(float));
    dsv41_rope_table(rot, 4096, 0); dsv41_rope_table(rot_yarn, 4096, 1);
    uint8_t *dummy = aligned_alloc(4096, 1 << 20);
    memset(dummy, 0, 1 << 20);
    fill(dummy);
    if (dsv41_engram_init_spec(1, 2, spec) || dsv41_engram_init_spec(14, 2, spec + 1)) return 1;
    const Dsv41TextConfig cfg = {lut, spec, rot, 4096, 0, 0};
    if (dsv41_serve_init(&sv, &e, &x, &cfg, NREQ * 2, MPR, POOL, &bt_full[0][0], &bt_swa[0][0], 129200, &why)) {
        printf("serve init: %s\nHTTP_FAIL\n", why); return 1;
    }
    sv.wait = device;
    if (dsv41_http_init(&hs, &sv, 0, &why)) { printf("http init: %s\nHTTP_FAIL\n", why); return 1; }
    const char *rb = getenv("DSV41_HTTP_READ_BUDGET");   /* opt-in extra reads per poll (bytes) */
    hs.read_budget = rb ? strtoull(rb, NULL, 0) : 0;
    http_emit = sv.emit; sv.emit = count_emit;
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { const int rc = client(hs.port); fflush(stdout); _exit(rc); }
    signal(SIGPIPE, SIG_IGN);  /* the hang-up races the next write, as in dsv41_server_main.c */
    int status = -1, polls = 0;
    for (; polls < 200000; ++polls) {
        if (dsv41_http_poll(&hs, 5, &why) < 0) {
            printf("  poll: %s\n", why); ++fails;
            kill(pid, SIGKILL); waitpid(pid, &status, 0);   /* never leave the client blocked */
            break;
        }
        if (waitpid(pid, &status, WNOHANG) == pid) {
            for (int k = 0; k < 64; ++k) if (dsv41_http_poll(&hs, 1, &why) < 0) break;   /* drain the dropped request */
            break;
        }
    }
    if (polls == 200000) { kill(pid, SIGKILL); waitpid(pid, &status, 0); printf("  client timed out\n"); ++fails; }
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "client status %d", status);
    printf("http: port %u, %d polls, %llu streams served, %llu steps, acceptance %.2f\n", hs.port, polls,
           (unsigned long long)hs.served, (unsigned long long)sv.steps, sv.verify_runs ? (double)sv.accepted / sv.verify_runs : 0.0);
    CHECK(hs.served == 25, "served %llu streams (6 + 1 after the hang-up + 18 burst)", (unsigned long long)hs.served);
    CHECK(hs.queued >= 2 && hs.rejected == 2, "burst: %llu queued, %llu refused", (unsigned long long)hs.queued, (unsigned long long)hs.rejected);
    CHECK(hs.hangups == 1, "hang-ups %llu", (unsigned long long)hs.hangups);
    /* the 2.1 MB body: several reads in one poll, not one 64 KiB..1 MiB buffer per engine step */
    /* each extra read takes at least 1 byte of the budget: a 1-byte budget reaches 2 reads, 2+ bytes reach 3 */
    if (hs.read_budget) CHECK(hs.max_poll_reads >= (hs.read_budget >= 2 ? 3u : 2u) && hs.max_poll_reads <= HT_READS_PER_POLL, "reads per poll %u", hs.max_poll_reads);
    else CHECK(hs.max_poll_reads == 1, "budget 0 must keep one read per poll, got %u", hs.max_poll_reads);
    printf("http: up to %u body reads of one connection in one poll\n", hs.max_poll_reads);
    /* request 3 ran 4 times in full (first set + 3 in the burst) and once until its client hung up:
     * the dropped one must stop early */
    CHECK(toks_of[3] < 5 * gen[3] - 20, "dropped request kept generating: %u tokens for request 3", toks_of[3]);
    int open_conns = 0;
    for (int i = 0; i < HT_CONNS; ++i) open_conns += hs.c[i].fd != -1;
    const uint32_t *sc = (const uint32_t *)sv.sched;
    CHECK(!open_conns && !sc[16] && !sc[17], "left over: %d connections, %u active, %u waiting (dropped request not cancelled)",
          open_conns, sc[16], sc[17]);
    dsv41_http_fini(&hs);
    printf(fails ? "HTTP_FAIL (%d)\n" : "HTTP_OK\n", fails);
    return fails != 0;
}
