// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/test_http_write_stall.c
 * plasm_http_write_all must not spin forever on a client that stops reading: it waits in
 * poll(POLLOUT), resets its stall clock on progress, and after PLASM_HTTP_WRITE_STALL_MS without
 * progress shuts the socket down and returns -EAGAIN. Pure CPU test.
 */
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

extern int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len);

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void pair(int sv[2]) {
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    int sz = 4096;
    setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
    setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz);
    fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL) | O_NONBLOCK);
}

static int slow_fd; static volatile uint64_t slow_got;
static void *slow_reader(void *arg) {
    (void)arg; char b[16384];
    for (;;) { ssize_t n = read(slow_fd, b, sizeof b); if (n <= 0) break; slow_got += (uint64_t)n; usleep(50000); }
    return NULL;
}

int main(void) {
    enum { N = 4 << 20 };
    char *buf = malloc(N); memset(buf, 'x', N);
    int sv[2];

    /* 1. reader never reads: bounded wait, -EAGAIN, socket shut down */
    pair(sv);
    double t0 = now_s();
    int64_t r = plasm_http_write_all(sv[0], buf, N);
    double dt = now_s() - t0;
    printf("  stalled reader: rc=%lld after %.2f s\n", (long long)r, dt);
    assert(r == -EAGAIN);
    assert(dt > 1.5 && dt < 4.0);
    /* 2. later writes fail at once (EPIPE: SIGPIPE ignored here) */
    signal(SIGPIPE, SIG_IGN);
    t0 = now_s();
    r = plasm_http_write_all(sv[0], "data: x\n\n", 9);
    printf("  after shutdown: rc=%lld in %.3f s\n", (long long)r, now_s() - t0);
    assert(r == -EPIPE && now_s() - t0 < 0.1);
    close(sv[0]); close(sv[1]);

    /* 3. slow but steady reader (16 KB reads, usleep between): completes, progress resets the clock */
    enum { M = 1 << 20 };
    pair(sv); slow_fd = sv[1]; slow_got = 0;
    pthread_t th; pthread_create(&th, NULL, slow_reader, NULL);
    t0 = now_s();
    r = plasm_http_write_all(sv[0], buf, M);
    printf("  slow reader: rc=%lld after %.2f s\n", (long long)r, now_s() - t0);
    assert(r == M);
    close(sv[0]); pthread_join(th, NULL); close(sv[1]);
    assert(slow_got == M);
    printf("[plasm_http_write_all stall] PASS\n");
    return 0;
}
