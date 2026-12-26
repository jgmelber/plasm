// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Single-request loopback backend for serving/openai_proxy.py. The engine owns
// all KFD queues and keeps the previous sequence's actual KV entries resident.
#include "plasm_serve.h"

enum { RX = 65536, MAX_SEQ = 2048, VOCAB = 200064, EOS = 200020 };
extern unsigned forward_one_token(unsigned token, unsigned position);
extern unsigned g_n_prompt, g_decode_steps;
extern uint64_t g_durations[5];

static char rx[RX + 1];
static unsigned prompt[MAX_SEQ], cached[MAX_SEQ], valid;

static uint64_t now_ns(void) {
    long ts[2];
    long ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(228), "D"(1), "S"(ts) : "rcx", "r11", "memory");
    return ret == 0 ? ts[0] * 1000000000UL + ts[1] : 0;
}

static char *str(char *p, const char *s) {
    while (*s)
        *p++ = *s++;
    return p;
}

static char *num(char *p, uint64_t x) {
    if (x >= 10)
        p = num(p, x / 10);
    *p++ = '0' + x % 10;
    return p;
}

static int send_bytes(int fd, char *p, unsigned n) {
    while (n) {
        // MSG_NOSIGNAL keeps client disconnects from killing the resident engine.
        register long flags __asm__("r10") = 0x4000;
        register long addr __asm__("r8") = 0;
        register long len __asm__("r9") = 0;
        long r;
        __asm__ volatile("syscall"
                         : "=a"(r)
                         : "a"(44), "D"(fd), "S"(p), "d"(n), "r"(flags), "r"(addr), "r"(len)
                         : "rcx", "r11", "memory");
        if (r == -4)
            continue;
        if (r <= 0)
            return 0;
        p += r;
        n -= r;
    }
    return 1;
}

#define SEND(fd, s) send_bytes(fd, s, sizeof(s) - 1)
#define REPLY(fd, status, data)                                                                    \
    SEND(fd, "HTTP/1.1 " status                                                                    \
             "\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n" data)

static int consume(char **p, const char *s) {
    char *q = *p;
    while (*s)
        if (*q++ != *s++)
            return 0;
    *p = q;
    return 1;
}

static void ws(char **p) {
    while (**p == ' ' || **p == '\n' || **p == '\t' || **p == '\r')
        ++*p;
}

static int integer(char **p, unsigned *v) {
    ws(p);
    if (**p < '0' || **p > '9')
        return 0;
    *v = 0;
    do {
        if (*v > 10000000)
            return 0;
        *v = *v * 10 + (*(*p)++ - '0');
    } while (**p >= '0' && **p <= '9');
    return 1;
}

static int string_value(char **p) {
    if (!consume(p, "\""))
        return 0;
    while (**p && **p != '"') {
        if (**p == '\\' && !*++*p)
            return 0;
        ++*p;
    }
    return consume(p, "\"");
}

// This private endpoint accepts only the token-ID request shape of the proxy.
// Reject unsupported sampling, overlong contexts and unknown fields explicitly.
static int parse(char *p, unsigned *max, int *ignore) {
    ws(&p);
    if (!consume(&p, "{"))
        return 400;
    unsigned n = 0;
    for (;;) {
        ws(&p);
        char *key = p;
        if (!string_value(&p))
            return 400;
        ws(&p);
        if (!consume(&p, ":"))
            return 400;
        ws(&p);
        if (consume(&key, "\"prompt_token_ids\"")) {
            if (n || !consume(&p, "["))
                return 400;
            do {
                if (n >= MAX_SEQ)
                    return 413;
                if (!integer(&p, &prompt[n]) || prompt[n] >= VOCAB)
                    return 400;
                n++;
                ws(&p);
            } while (consume(&p, ","));
            if (!consume(&p, "]"))
                return 400;
        } else if (consume(&key, "\"max_tokens\"")) {
            if (!integer(&p, max) || !*max)
                return 400;
        } else if (consume(&key, "\"ignore_eos\"")) {
            *ignore = consume(&p, "true");
            if (!*ignore && !consume(&p, "false"))
                return 400;
        } else if (consume(&key, "\"stream\"")) {
            if (!consume(&p, "true"))
                return 400;
        } else if (consume(&key, "\"model\"")) {
            if (!string_value(&p))
                return 400;
        } else if (consume(&key, "\"temperature\"")) {
            if (!consume(&p, "0"))
                return 400;
            if (consume(&p, ".0"))
                while (*p == '0')
                    ++p;
        } else {
            return 400;
        }
        ws(&p);
        if (consume(&p, "}"))
            break;
        if (!consume(&p, ","))
            return 400;
    }
    ws(&p);
    if (*p || !n)
        return 400;
    if (*max > MAX_SEQ - n)
        return 413;
    g_n_prompt = n;
    return 0;
}

static void run(int fd, unsigned max, int ignore) {
    char buf[512];
    unsigned hit = 0;
    // Recompute the last prompt token for logits even on a complete cache hit.
    while (hit < valid && hit + 1 < g_n_prompt && prompt[hit] == cached[hit])
        hit++;
    char *p = str(buf, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: "
                       "text/event-stream\r\nX-Plasm-Radix-Hit-Tokens: ");
    p = str(num(p, hit), "\r\n\r\n");
    if (!send_bytes(fd, buf, p - buf))
        return;
    g_decode_steps = 0;
    for (unsigned i = 0; i < 5; ++i)
        g_durations[i] = 0;
    uint64_t start = now_ns();
    unsigned next = 0;
    valid = hit;
    while (valid < g_n_prompt) {
        cached[valid] = prompt[valid];
        next = forward_one_token(cached[valid], valid);
        valid++;
    }
    uint64_t first = now_ns();
    unsigned sent = 0;
    while (sent < max) {
        p = str(buf, "data: {\"choices\":[{\"text\":\"");
        p = str(num(p, next), "\"}]}\n\n");
        if (!send_bytes(fd, buf, p - buf))
            break;
        sent++;
        if (sent == max || (next == EOS && !ignore))
            break;
        cached[valid] = next;
        ++g_decode_steps;
        next = forward_one_token(next, valid);
        valid++;
    }
    uint64_t end = now_ns();
    SEND(fd, "data: [DONE]\n\n");
    p = str(buf, "{\"prompt\":");
    p = str(num(p, g_n_prompt), ",\"cached\":");
    p = str(num(p, hit), ",\"sent\":");
    p = str(num(p, sent), ",\"prefill_ns\":");
    p = str(num(p, first - start), ",\"decode_ns\":");
    p = str(num(p, end - first), ",\"decode_steps\":");
    p = str(num(p, g_decode_steps), ",\"phase_ns\":[");
    for (unsigned i = 0; i < 5; ++i) {
        if (i)
            *p++ = ',';
        p = num(p, g_durations[i]);
    }
    p = str(p, "]}\n");
    plasm_http_write_all(1, buf, p - buf);
}

static int handle(int fd) {
    unsigned used = 0, body = 0, length = 0;
    for (;;) {
        if (used >= RX)
            goto large;
        long count = plasm_sys_read(fd, rx + used, RX - used);
        if (count <= 0)
            return 0;
        unsigned prev = used;
        used += count;
        rx[used] = 0;
        if (!body) {
            for (unsigned i = prev > 3 ? prev - 3 : 0; i + 4 <= used; i++) {
                char *q = rx + i;
                if (consume(&q, "\r\n\r\n")) {
                    body = i + 4;
                    break;
                }
            }
            if (!body)
                continue;
            for (unsigned i = 0; i < body - 2; ++i) {
                if (rx[i] != '\n')
                    continue;
                char *q = rx + i + 1;
                if (consume(&q, "Content-Length:") || consume(&q, "content-length:")) {
                    if (!integer(&q, &length) || !consume(&q, "\r\n"))
                        goto bad;
                    if (length > RX - body)
                        goto large;
                }
            }
        }
        if (used >= body + length)
            break;
    }
    if (used != body + length)
        goto bad;
    for (unsigned i = 0; i < used; ++i)
        if (!rx[i])
            goto bad;
    char *path = rx;
    if (consume(&path, "GET /health ")) {
        REPLY(fd, "200 OK", "{\"status\":\"ok\",\"max_seq\":2048}");
    } else if (consume(&path, "POST /flush_cache ")) {
        valid = 0;
        REPLY(fd, "200 OK", "{}");
    } else if (consume(&path, "POST /shutdown ")) {
        REPLY(fd, "200 OK", "{}");
        return 1;
    } else if (consume(&path, "POST /v1/completions ")) {
        unsigned max = 16;
        int ignore = 0;
        int status = parse(rx + body, &max, &ignore);
        if (status == 413)
            goto large;
        if (status)
            goto bad;
        run(fd, max, ignore);
    } else {
        REPLY(fd, "404 Not Found", "{\"error\":\"unknown path\"}");
    }
    return 0;
bad:
    REPLY(fd, "400 Bad Request",
          "{\"error\":\"expected streaming prompt_token_ids and greedy decoding\"}");
    return 0;
large:
    REPLY(fd, "413 Content Too Large", "{\"error\":\"prompt and output must fit 2048 positions\"}");
    return 0;
}

int serve_c1(unsigned port, unsigned max_seq, unsigned vocab, unsigned eos) {
    if (max_seq != MAX_SEQ || vocab != VOCAB || eos != EOS)
        return 1;
    int listener = plasm_http_listen_tcp(port, 0);
    int ep = plasm_sys_epoll_create1(0);
    struct __attribute__((packed)) {
        unsigned events;
        uint64_t data;
    } event = {1, 0};
    if (listener < 0 || ep < 0 || plasm_sys_epoll_ctl(ep, 1, listener, &event) < 0)
        return 1;
    int done = 0;
    while (!done) {
        int n = plasm_sys_epoll_wait(ep, &event, 1, -1);
        if (n == -4)
            continue;
        if (n < 0)
            return 1;
        int fd = plasm_sys_accept4(listener, 0, 0, 0);
        if (fd == -11 || fd == -4)
            continue;
        if (fd < 0)
            return 1;
        int one = 1;
        long timeout[2] = {15, 0};
        plasm_sys_setsockopt(fd, 6, 1, &one, sizeof(one)); // TCP_NODELAY
        plasm_sys_setsockopt(fd, 1, 20, timeout, sizeof(timeout));
        plasm_sys_setsockopt(fd, 1, 21, timeout, sizeof(timeout));
        done = handle(fd);
        plasm_sys_close(fd);
    }
    plasm_sys_close(ep);
    plasm_sys_close(listener);
    return 0;
}
