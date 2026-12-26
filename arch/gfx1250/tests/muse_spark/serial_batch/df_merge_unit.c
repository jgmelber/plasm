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
extern void kfd_mgpu_enqueue(int, void *, void *, U, U, U);
extern int64_t kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);

enum { G = 512, MAX_C = 4, MAX_M = MAX_C * 8, MAX_SPLITS = 32, WARM = 30, COUNT = 400 };

typedef struct {
    void *out_ptr;
    void *out_scale;
    void *o_part;
    void *ml_part;
    U m_df;
    U n_splits;
    Q pad;
} MergeKA;
_Static_assert(sizeof(MergeKA) == 48, "MergeKA ABI");

typedef struct { B *p; size_t n; } Buf;
static Buf allocated[32];
static unsigned nb;
static volatile sig_atomic_t stop;
static void on_signal(int sig) { stop = sig; }

static _Noreturn void hold(int64_t rc) {
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN); signal(SIGHUP, SIG_IGN);
    fprintf(stderr, "WAIT FAILED df_merge_unit rc=%" PRId64 " pid=%ld HOLD\n", rc, (long)getpid());
    for (;;) pause();
}

static Q now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return 0;
    return (Q)t.tv_sec * 1000000000ULL + (Q)t.tv_nsec;
}

static U word(const void *p) { U x; memcpy(&x, p, 4); return x; }

static int valid_desc(const B *p, Q n) {
    return n >= 260 && n < 65536 && word(p) == 64 && !word(p + 4) &&
           word(p + 8) == 48 && word(p + 16) == 256 && !word(p + 20) &&
           word(p + 52) == 0x84 && (word(p + 56) & 0xFFFF) == 0x0408;
}

static void *upload_code(const B *p, Q n) {
    size_t sz = (n + 8191) & ~4095ULL;
    void *a = kfd_mgpu_alloc_vram(0, sz, KFD_ALLOC_VRAM_EXEC);
    if (!a) return NULL;
    memset(a, 0, sz);
    memcpy(a, p, n);
    atomic_thread_fence(memory_order_seq_cst);
    return memcmp(a, p, n) ? NULL : a;
}

static Buf reserve(size_t n) {
    if (nb >= 32) return (Buf){0};
    B *a = kfd_mgpu_alloc_vram(0, n + 2 * G, KFD_ALLOC_VRAM_PUBLIC);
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

static U seed = 0x13579BDFu;
static U rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

static void fill_inputs(Buf o_buf, Buf ml_buf, U c_active, U n_splits, int sparse_mode) {
    /* TP4 layout: [c_active * 2 * n_splits, 8, 8, 128] f32, stride 32768 B per tgid */
    /* ml_part:    [c_active * 2 * n_splits, 8, 8, 2]   f32, stride 512 B per tgid */
    U n_tgid = c_active * 2 * n_splits;
    float *o = (float *)o_buf.p;
    float *ml = (float *)ml_buf.p;
    for (U t = 0; t < n_tgid; t++) {
        U sp = t % n_splits;
        for (U m = 0; m < 8; m++) {
            for (U h = 0; h < 8; h++) {
                U idx = (t * 64 + m * 8 + h);
                int is_empty = sparse_mode && (((sp + h + m) % 3) == 0) && (sp != n_splits - 1);
                if (is_empty) {
                    ml[idx * 2 + 0] = -INFINITY;
                    ml[idx * 2 + 1] = 0.0f;
                } else {
                    float mv = ((int)(rnd() % 401) - 200) * 0.05f;
                    float lv = 0.25f + (float)(rnd() % 1000) * 0.01f;
                    ml[idx * 2 + 0] = mv;
                    ml[idx * 2 + 1] = lv;
                }
                float *oh = o + idx * 128;
                for (U d = 0; d < 128; d++) {
                    oh[d] = is_empty ? 0.0f : (((int)(rnd() % 2001) - 1000) * 0.004f);
                }
            }
        }
    }
    atomic_thread_fence(memory_order_seq_cst);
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
    if (!valid_desc(orig, orig_len) || !valid_desc(fast, fast_len)) {
        fprintf(stderr, "Descriptor validation failed\n");
        return 1;
    }
    setbuf(stdout, NULL);
    struct sigaction a = {0};
    a.sa_handler = on_signal;
    sigemptyset(&a.sa_mask);
    if (sigaction(SIGINT, &a, NULL) || sigaction(SIGTERM, &a, NULL) ||
        sigaction(SIGHUP, &a, NULL) || signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 1;

    if (kfd_mgpu_init(1) < 0) return 1;

    void *code[2] = { upload_code(orig, orig_len), upload_code(fast, fast_len) };
    if (!code[0] || !code[1]) return 1;

    size_t o_bytes = (size_t)MAX_C * 2 * MAX_SPLITS * 32768;
    size_t ml_bytes = (size_t)MAX_C * 2 * MAX_SPLITS * 512;
    size_t out_bytes = (size_t)MAX_M * 4096; /* covers both FP8 (2048B) and BF16 (4096B) */
    size_t sc_bytes = (size_t)MAX_M * 4;

    Buf o_buf = reserve(o_bytes);
    Buf ml_buf = reserve(ml_bytes);
    Buf out[2] = { reserve(out_bytes), reserve(out_bytes) };
    Buf sc[2]  = { reserve(sc_bytes),  reserve(sc_bytes) };
    Buf ka[2]  = { reserve(64),        reserve(64) };
    if (!o_buf.p || !ml_buf.p || !out[0].p || !out[1].p || !sc[0].p || !sc[1].p || !ka[0].p || !ka[1].p)
        return 1;

    const U split_cases[] = { 2, 8, 9, 16, 32 };
    const U c_cases[] = { 1, 4 };
    int total_cases = 0;

    for (unsigned si = 0; si < sizeof(split_cases) / sizeof(split_cases[0]); si++) {
        U ns = split_cases[si];
        for (unsigned ci = 0; ci < sizeof(c_cases) / sizeof(c_cases[0]); ci++) {
            U ca = c_cases[ci];
            U m_df = ca * 8;
            for (int sparse = 0; sparse <= 1; sparse++) {
                fill_inputs(o_buf, ml_buf, ca, ns, sparse);
                for (int fp8 = 0; fp8 <= 1; fp8++) {
                    for (int v = 0; v < 2; v++) {
                        memset(out[v].p, 0xAA, out[v].n);
                        memset(sc[v].p, 0x55, sc[v].n);
                        MergeKA x = {
                            .out_ptr = out[v].p,
                            .out_scale = fp8 ? sc[v].p : NULL,
                            .o_part = o_buf.p,
                            .ml_part = ml_buf.p,
                            .m_df = m_df,
                            .n_splits = ns,
                            .pad = 0,
                        };
                        memcpy(ka[v].p, &x, sizeof(x));
                    }
                    atomic_thread_fence(memory_order_seq_cst);
                    for (int v = 0; v < 2; v++) {
                        if (stop) { kfd_mgpu_fini(); return 1; }
                        kfd_mgpu_enqueue(0, code[v], ka[v].p, m_df * 512, 512, 64);
                        int64_t rc = kfd_mgpu_sync_all();
                        if (rc) hold(rc);
                    }
                    if (!guard_ok()) {
                        fprintf(stderr, "GUARD FAIL splits=%u c=%u sparse=%d fp8=%d\n", ns, ca, sparse, fp8);
                        kfd_mgpu_fini();
                        return 1;
                    }
                    size_t chk_out = (size_t)m_df * (fp8 ? 2048 : 4096);
                    if (memcmp(out[0].p, out[1].p, chk_out) != 0) {
                        fprintf(stderr, "OUT MISMATCH splits=%u c=%u sparse=%d fp8=%d\n", ns, ca, sparse, fp8);
                        kfd_mgpu_fini();
                        return 1;
                    }
                    if (fp8 && memcmp(sc[0].p, sc[1].p, (size_t)m_df * 4) != 0) {
                        fprintf(stderr, "SCALE MISMATCH splits=%u c=%u sparse=%d fp8=%d\n", ns, ca, sparse, fp8);
                        kfd_mgpu_fini();
                        return 1;
                    }
                    /* Verify non-trivial output (not still 0xAA) */
                    U nz = 0;
                    for (size_t k = 0; k < chk_out; k++) nz |= (out[0].p[k] ^ 0xAA);
                    if (!nz) {
                        fprintf(stderr, "TRIVIAL OUTPUT splits=%u\n", ns);
                        kfd_mgpu_fini();
                        return 1;
                    }
                    total_cases++;
                }
            }
        }
    }
    printf("DF_MERGE bit-exact checks passed: %d/%d cases (splits={2,8,9,16,32} x c={1,4} x sparse={0,1} x {BF16,FP8})\n",
           total_cases, total_cases);

    /* Benchmark M_df=8, n_splits=32, FP8 (exact DFlash2 TP4 DF32 shape), 400 alternating pairs */
    fill_inputs(o_buf, ml_buf, 1, 32, 0);
    for (int v = 0; v < 2; v++) {
        MergeKA x = {
            .out_ptr = out[v].p, .out_scale = sc[v].p,
            .o_part = o_buf.p, .ml_part = ml_buf.p,
            .m_df = 8, .n_splits = 32, .pad = 0,
        };
        memcpy(ka[v].p, &x, sizeof(x));
    }
    atomic_thread_fence(memory_order_seq_cst);

    Q dur[2][COUNT];
    for (int i = 0; i < WARM + COUNT; i++) {
        for (int step = 0; step < 2; step++) {
            int v = step ^ (i & 1);
            if (stop) { kfd_mgpu_fini(); return 1; }
            Q t0 = now_ns();
            kfd_mgpu_enqueue(0, code[v], ka[v].p, 8 * 512, 512, 64);
            int64_t rc = kfd_mgpu_sync_all();
            if (rc) hold(rc);
            Q t1 = now_ns();
            if (i >= WARM) dur[v][i - WARM] = t1 - t0;
        }
    }
    if (!guard_ok() || memcmp(out[0].p, out[1].p, 8 * 2048) != 0 || memcmp(sc[0].p, sc[1].p, 8 * 4) != 0) {
        fprintf(stderr, "POST-BENCH PARITY FAIL\n");
        kfd_mgpu_fini();
        return 1;
    }
    double t0 = med_us(dur[0]), t1 = med_us(dur[1]);
    printf("DF_MERGE M8_S32_FP8 equal=1 guards=1 n=%d orig_us=%.3f fast_us=%.3f delta_us=%.3f delta_5L_us=%.3f\n",
           COUNT, t0, t1, t0 - t1, (t0 - t1) * 5.0);

    kfd_mgpu_fini();
    return stop != 0;
}
