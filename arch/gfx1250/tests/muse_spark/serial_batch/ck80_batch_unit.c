// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "kfd_vram_flags.h"

typedef uint32_t U;
typedef uint64_t Q;
typedef uint8_t B;

extern const B orig[], fast[];
extern const Q orig_len, fast_len;
extern int64_t kfd_mgpu_init(int);
extern void *kfd_mgpu_alloc_vram(int, Q, U);
extern void *kfd_mgpu_alloc_vram_p2p(int, Q);
extern void kfd_mgpu_enqueue(int, void *, void *, U, U, U);
extern int64_t kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);

enum { P = 4, G = 512, MAX_M = 8, MAX_SLOTS = 64, K = 4096, WARM = 20, COUNT = 200 };

typedef struct {
    void *rs_inbox[4];
    void *pad_peers[4];
    void *dst_out;
    void *tile_dn;
    void *slots;
    void *weights;
    void *w_bf16;
    U m;
    U eps;
    U my_rank;
    U rs_slot_off;
    U pad[2];
} Ck80KA;
_Static_assert(sizeof(Ck80KA) == 128 && offsetof(Ck80KA, dst_out) == 0x40 &&
               offsetof(Ck80KA, m) == 0x68 && offsetof(Ck80KA, rs_slot_off) == 0x74, "CK80 ABI");

typedef struct { B *p; size_t n; } Buf;
typedef struct {
    Buf inbox, tile_dn, slots, weights, w_bf16;
    Buf out[2], ka[2];
    void *code[2];
} Rank;

static Rank rk[P];
static Buf allocated[128];
static unsigned nb;
static volatile sig_atomic_t stop;
static void on_signal(int sig) { stop = sig; }

static _Noreturn void hold(int64_t rc) {
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN); signal(SIGHUP, SIG_IGN);
    fprintf(stderr, "WAIT FAILED ck80_batch_unit rc=%" PRId64 " pid=%ld HOLD\n", rc, (long)getpid());
    for (;;) pause();
}

static Q now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return 0;
    return (Q)t.tv_sec * 1000000000ULL + (Q)t.tv_nsec;
}

static U word(const void *p) { U x; memcpy(&x, p, 4); return x; }

static int valid_desc(const B *p, Q n) {
    return n >= 260 && n < 65536 && word(p) == 256 && !word(p + 4) &&
           word(p + 8) == 128 && word(p + 16) == 256 && !word(p + 20) &&
           word(p + 52) == 0x84 && (word(p + 56) & 0xFFFF) == 0x0408;
}

static void *upload_code(int g, const B *p, Q n) {
    size_t sz = (n + 8191) & ~4095ULL;
    void *a = kfd_mgpu_alloc_vram(g, sz, KFD_ALLOC_VRAM_EXEC);
    if (!a) return NULL;
    memset(a, 0, sz);
    memcpy(a, p, n);
    atomic_thread_fence(memory_order_seq_cst);
    return memcmp(a, p, n) ? NULL : a;
}

static Buf reserve(int g, size_t n, int peer) {
    if (nb >= 128) return (Buf){0};
    B *a = peer ? kfd_mgpu_alloc_vram_p2p(g, n + 2 * G)
                : kfd_mgpu_alloc_vram(g, n + 2 * G, KFD_ALLOC_VRAM_PUBLIC);
    if (!a) return (Buf){0};
    memset(a, 0xb7, G);
    memset(a + G + n, 0xc5, G);
    return allocated[nb++] = (Buf){a + G, n};
}

static int guard_ok(void) {
    for (unsigned i = 0; i < nb; i++) {
        Buf b = allocated[i];
        for (int j = 0; j < G; j++)
            if ((b.p - G)[j] != 0xb7 || b.p[b.n + j] != 0xc5) return 0;
    }
    return 1;
}

static uint16_t *lane(int g, int slot, int peer) {
    return (uint16_t *)(rk[g].inbox.p + ((size_t)slot << 26) + ((size_t)peer << 24));
}

static void reset_inbox(void) {
    for (int g = 0; g < P; g++)
        for (int s = 0; s < 3; s++)
            for (int j = 0; j < P; j++) {
                uint16_t *p = lane(g, s, j);
                for (int k = 0; k < MAX_M * K + 32; k++) p[k] = 0x8000;
            }
    atomic_thread_fence(memory_order_seq_cst);
}

static int clear_ok(void) {
    for (int g = 0; g < P; g++)
        for (int s = 0; s < 3; s++)
            for (int j = 0; j < P; j++) {
                const uint16_t *p = lane(g, s, j);
                for (int k = 0; k < MAX_M * K + 32; k++)
                    if (p[k] != 0x8000) return 0;
            }
    return 1;
}

static U seed = 0x5A3C91F7u;
static U rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

/* Noncontiguous rank assignments per k=0..7, rotated across ranks by token m */
typedef struct {
    const char *name;
    int owner[8]; /* base owner rank in 0..3 for k=0..7 */
} Dist;

static const Dist DISTS[] = {
    {"2_2_2_2", {0, 1, 2, 3, 0, 1, 2, 3}}, /* balanced noncontiguous */
    {"4_2_1_1", {0, 1, 0, 2, 0, 3, 1, 0}}, /* 4 on r0, 2 on r1, 1 on r2, 1 on r3 */
    {"5_2_1_0", {0, 1, 0, 2, 0, 0, 1, 0}}, /* 5 on r0, 2 on r1, 1 on r2, 0 on r3 */
    {"8_0_0_0", {0, 0, 0, 0, 0, 0, 0, 0}}, /* 8 on r0, 0 on r1..r3 */
};
enum { NDISTS = (int)(sizeof(DISTS) / sizeof(DISTS[0])) };

static void fill_data(const Dist *d) {
    uint16_t w_host[K];
    for (int i = 0; i < K; i++) {
        U a = rnd();
        w_host[i] = (uint16_t)((a & 0x807f) | ((120 + ((a >> 8) % 9)) << 7));
    }
    int next_slot[P] = {0, 0, 0, 0};
    for (int g = 0; g < P; g++) {
        memcpy(rk[g].w_bf16.p, w_host, sizeof(w_host));
        float *dn = (float *)rk[g].tile_dn.p;
        for (int i = 0; i < MAX_SLOTS * K; i++)
            dn[i] = ((int)(rnd() % 513) - 256) * 0.005f;
        int32_t *sl = (int32_t *)rk[g].slots.p;
        float *wt = (float *)rk[g].weights.p;
        for (int i = 0; i < MAX_M * 8; i++) { sl[i] = -1; wt[i] = 0.0f; }
    }
    for (int m = 0; m < MAX_M; m++) {
        for (int k = 0; k < 8; k++) {
            /* Rotate heavy rank by token m so every rank sees heavy & empty tokens */
            int owner = (d->owner[k] + m) & 3;
            int32_t *sl = (int32_t *)rk[owner].slots.p;
            float *wt = (float *)rk[owner].weights.p;
            sl[m * 8 + k] = next_slot[owner]++ % MAX_SLOTS;
            wt[m * 8 + k] = 0.05f + 0.1f * (float)((k + m + 1) % 5);
        }
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static int run_one(int v, U m, int slot, Q *dt) {
    for (int g = 0; g < P; g++) {
        Ck80KA x = {0};
        for (int j = 0; j < P; j++) x.rs_inbox[j] = rk[j].inbox.p;
        x.dst_out = rk[g].out[v].p;
        x.tile_dn = rk[g].tile_dn.p;
        x.slots = rk[g].slots.p;
        x.weights = rk[g].weights.p;
        x.w_bf16 = rk[g].w_bf16.p;
        x.m = m;
        x.eps = 0x322bcc77u; /* 1e-8f */
        x.my_rank = (U)g;
        x.rs_slot_off = (U)slot << 26;
        memcpy(rk[g].ka[v].p, &x, sizeof(x));
    }
    atomic_thread_fence(memory_order_seq_cst);
    if (stop) return 0;
    Q t0 = now_ns();
    for (int g = 0; g < P; g++)
        kfd_mgpu_enqueue(g, rk[g].code[v], rk[g].ka[v].p, m * 256, 256, 256);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc) hold(rc);
    Q t1 = now_ns();
    *dt = t1 - t0;
    return !stop;
}

static int check_parity(U m) {
    if (!guard_ok() || !clear_ok()) return 0;
    size_t n = (size_t)m * K * 2;
    size_t tot = (size_t)MAX_M * K * 2;
    for (int g = 0; g < P; g++) {
        if (memcmp(rk[g].out[0].p, rk[g].out[1].p, n) != 0) return 0;
        if (g && memcmp(rk[g].out[0].p, rk[0].out[0].p, n) != 0) return 0;
        for (size_t k = n; k < tot; k++) {
            if (rk[g].out[0].p[k] != 0xA5 || rk[g].out[1].p[k] != 0x5A) return 0;
        }
    }
    return 1;
}

static int cmp64(const void *a, const void *b) {
    Q x = *(const Q *)a, y = *(const Q *)b;
    return (x > y) - (x < y);
}

static double med_us(Q *q) {
    qsort(q, COUNT, sizeof(Q), cmp64);
    return (q[COUNT / 2] + q[COUNT / 2 - 1]) / 2000.0;
}

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--benchmark")) return 64;
    if (getenv("PLASM_WTRACE") || getenv("PLASM_KPROF")) return 64;
    if (!valid_desc(orig, orig_len) || !valid_desc(fast, fast_len)) return 1;
    setbuf(stdout, NULL);
    struct sigaction a = {0};
    a.sa_handler = on_signal;
    sigemptyset(&a.sa_mask);
    if (sigaction(SIGINT, &a, NULL) || sigaction(SIGTERM, &a, NULL) ||
        sigaction(SIGHUP, &a, NULL) || signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 1;
    if (kfd_mgpu_init(P) < 0) return 1;

    for (int g = 0; g < P; g++) {
        rk[g].code[0] = upload_code(g, orig, orig_len);
        rk[g].code[1] = upload_code(g, fast, fast_len);
        if (!rk[g].code[0] || !rk[g].code[1]) { kfd_mgpu_fini(); return 1; }
        rk[g].inbox = reserve(g, 3ULL << 26, 1);
        rk[g].tile_dn = reserve(g, MAX_SLOTS * K * 4, 0);
        rk[g].slots = reserve(g, MAX_M * 8 * 4, 0);
        rk[g].weights = reserve(g, MAX_M * 8 * 4, 0);
        rk[g].w_bf16 = reserve(g, K * 2, 0);
        if (!rk[g].inbox.p || !rk[g].tile_dn.p || !rk[g].slots.p || !rk[g].weights.p || !rk[g].w_bf16.p)
            { kfd_mgpu_fini(); return 1; }
        for (int v = 0; v < 2; v++) {
            rk[g].out[v] = reserve(g, MAX_M * K * 2, 0);
            rk[g].ka[v] = reserve(g, 128, 0);
            if (!rk[g].out[v].p || !rk[g].ka[v].p) { kfd_mgpu_fini(); return 1; }
        }
    }
    reset_inbox();

    /* Parity across all 4 routing distributions x M=1..8 x 3 inbox slots */
    for (int di = 0; di < NDISTS; di++) {
        fill_data(&DISTS[di]);
        for (U m = 1; m <= MAX_M; m++) {
            for (int t = 0; t < 3; t++) {
                for (int g = 0; g < P; g++) {
                    memset(rk[g].out[0].p, 0xA5, rk[g].out[0].n);
                    memset(rk[g].out[1].p, 0x5A, rk[g].out[1].n);
                }
                Q dt;
                for (int step = 0; step < 2; step++) {
                    int v = step ^ (t & 1);
                    if (!run_one(v, m, t % 3, &dt)) { kfd_mgpu_fini(); return 1; }
                }
                if (!check_parity(m)) {
                    fprintf(stderr, "CK80_BATCH PARITY FAIL dist=%s M=%u t=%d\n", DISTS[di].name, m, t);
                    kfd_mgpu_fini();
                    return 1;
                }
            }
        }
    }
    printf("CK80_BATCH bit-exact parity PASS: 4 dists x M=1..8 x 3 slots (distinct canaries + suffix + guards + clear)\n");

    /* Paired interleaved M=8 benchmark across all 4 distributions */
    for (int di = 0; di < NDISTS; di++) {
        fill_data(&DISTS[di]);
        for (int g = 0; g < P; g++) {
            memset(rk[g].out[0].p, 0xA5, rk[g].out[0].n);
            memset(rk[g].out[1].p, 0x5A, rk[g].out[1].n);
        }
        Q dur[2][COUNT];
        for (int i = 0; i < WARM + COUNT; i++) {
            for (int step = 0; step < 2; step++) {
                int v = step ^ (i & 1);
                Q dt;
                if (!run_one(v, 8, i % 3, &dt)) { kfd_mgpu_fini(); return 1; }
                if (i >= WARM) dur[v][i - WARM] = dt;
            }
            if ((i == 0 || i == WARM + COUNT - 1 || i % 50 == 49) && !check_parity(8)) {
                fprintf(stderr, "CK80_BATCH POST-BENCH PARITY FAIL dist=%s i=%d\n", DISTS[di].name, i);
                kfd_mgpu_fini();
                return 1;
            }
        }
        double t0 = med_us(dur[0]), t1 = med_us(dur[1]);
        printf("CK80_BATCH dist=%s M8 equal=1 guards=1 clear=1 n=%d orig_us=%.3f fast_us=%.3f delta_us=%.3f delta_60L_us=%.3f\n",
               DISTS[di].name, COUNT, t0, t1, t0 - t1, (t0 - t1) * 60.0);
    }

    kfd_mgpu_fini();
    return stop != 0;
}
