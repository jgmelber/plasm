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

enum {
    G = 512,
    Q_PER_GPU = 32,                 /* MS_Q_PER_GPU on TP4 (128 / 4) */
    MAX_M = 8,
    MAX_HEADS = MAX_M * Q_PER_GPU,  /* 256 heads @ M=8 */
    MAX_SPLITS = 64,
    WARM = 20,
    COUNT = 200,
};

typedef struct {
    void *out_bf16;
    void *o_part;
    void *ml_part;
    void *attn_gate;
    U total_heads;
    U n_splits;
    Q pad;
} TgtMergeKA;
_Static_assert(sizeof(TgtMergeKA) == 48 &&
               offsetof(TgtMergeKA, total_heads) == 0x20 &&
               offsetof(TgtMergeKA, n_splits) == 0x24,
               "TgtMergeKA ABI");

typedef struct { B *p; size_t n; } Buf;
static Buf allocated[32];
static unsigned nb;
static volatile sig_atomic_t stop;
static void on_signal(int sig) { stop = sig; }

static _Noreturn void hold(int64_t rc) {
    signal(SIGINT, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    signal(SIGHUP, SIG_IGN);
    fprintf(stderr, "WAIT FAILED tgt_merge_unit rc=%" PRId64 " pid=%ld HOLD\n",
            rc, (long)getpid());
    for (;;) pause();
}

static Q now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return 0;
    return (Q)t.tv_sec * 1000000000ULL + (Q)t.tv_nsec;
}

static U word(const void *p) { U x; memcpy(&x, p, 4); return x; }

static int valid_desc(const B *p, Q n, U expected_vgprs) {
    U exp_rsrc1 = 0xE00F0000u | ((expected_vgprs - 1u) / 8u);
    Q pref_lines = (n > 256) ? ((n - 256 + 127) / 128) : 1;
    if (pref_lines > 255) pref_lines = 255;
    U rsrc3 = word(p + 44);
    int rsrc3_ok = (rsrc3 == 0x10u) || (rsrc3 == ((U)pref_lines << 4));
    return n >= 260 && n < 65536 &&
           word(p) == 0 && !word(p + 4) &&
           word(p + 8) == 48 && word(p + 16) == 256 && !word(p + 20) &&
           rsrc3_ok && word(p + 48) == exp_rsrc1 &&
           word(p + 52) == 0x84 && (word(p + 56) & 0xFFFFu) == 0x0408u;
}

static void *upload_code(const B *p, Q n) {
    size_t sz = (n + 8191ULL) & ~4095ULL;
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

static U seed = 0x2468ACE1u;
static U rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

/*
 * mode == 0: dense (all splits non-empty)
 * mode == 1: mixed sparse stress across heads:
 *            - h == 0: all splits empty (m=-inf, l=0, O_part=NaN)
 *            - h == 1: only split 0 non-empty
 *            - h == 2: only last split (n_splits-1) non-empty
 *            - (h & 3) == 3: empty tail split (sp == n_splits-1 empty, rest non-empty)
 *            - other h: partial-empty (~1/3 splits empty, alternating empty/non-empty tail)
 * mode == 2: empty tail split on all heads (exact SWA S33 empty split 33 layout)
 */
static void fill_inputs(Buf o_buf, Buf ml_buf, Buf gate_buf, U total_heads, U n_splits, int mode) {
    float *o = (float *)o_buf.p;
    float *ml = (float *)ml_buf.p;
    float *gate = (float *)gate_buf.p;

    for (U h = 0; h < total_heads; h++) {
        float *gh = gate + (size_t)h * 64;
        for (U d = 0; d < 64; d++)
            gh[d] = ((int)(rnd() % 2001) - 1000) * 0.005f;
    }

    for (U sp = 0; sp < n_splits; sp++) {
        for (U h = 0; h < total_heads; h++) {
            int is_empty = 0;
            if (mode == 2) {
                is_empty = (sp == n_splits - 1);
            } else if (mode == 1) {
                if (h == 0) {
                    is_empty = 1;
                } else if (h == 1) {
                    is_empty = (sp != 0);
                } else if (h == 2) {
                    is_empty = (sp != n_splits - 1);
                } else if ((h & 3u) == 3u) {
                    is_empty = (sp == n_splits - 1);
                } else {
                    if (sp == n_splits - 1)
                        is_empty = (h & 1u) != 0;
                    else
                        is_empty = (((sp + h) % 3u) == 0u);
                }
            }

            size_t ml_idx = ((size_t)sp * total_heads + h) * 2;
            float *oh = o + ((size_t)sp * total_heads + h) * 64;
            if (is_empty) {
                ml[ml_idx + 0] = -INFINITY;
                ml[ml_idx + 1] = 0.0f;
                /* Poison O_part with NaN so any unintended load corrupts output */
                for (U d = 0; d < 64; d++) oh[d] = NAN;
            } else {
                ml[ml_idx + 0] = ((int)(rnd() % 401) - 200) * 0.05f;
                ml[ml_idx + 1] = 0.25f + (float)(rnd() % 1000) * 0.01f;
                for (U d = 0; d < 64; d++)
                    oh[d] = ((int)(rnd() % 2001) - 1000) * 0.004f;
            }
        }
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static int check_parity(Buf out[2], U total_heads, int expect_nontrivial) {
    if (!guard_ok()) return 0;
    size_t active = (size_t)total_heads * 128;
    size_t tot = out[0].n;
    if (memcmp(out[0].p, out[1].p, active) != 0) return 0;
    for (size_t k = active; k < tot; k++) {
        if (out[0].p[k] != 0xA5 || out[1].p[k] != 0x5A) return 0;
    }
    if (expect_nontrivial) {
        U nz = 0;
        for (size_t k = 0; k < active; k++) nz |= (out[0].p[k] ^ 0xA5u);
        if (!nz) return 0;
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

static int run_bench_case(const char *label, U n_splits, int mode,
                          void *code[2], Buf o_buf, Buf ml_buf, Buf gate_buf,
                          Buf out[2], Buf ka[2], double *out_delta_us) {
    const U total_heads = MAX_M * Q_PER_GPU;
    fill_inputs(o_buf, ml_buf, gate_buf, total_heads, n_splits, mode);
    memset(out[0].p, 0xA5, out[0].n);
    memset(out[1].p, 0x5A, out[1].n);
    for (int v = 0; v < 2; v++) {
        TgtMergeKA x = {
            .out_bf16 = out[v].p,
            .o_part = o_buf.p,
            .ml_part = ml_buf.p,
            .attn_gate = gate_buf.p,
            .total_heads = total_heads,
            .n_splits = n_splits,
            .pad = 0,
        };
        memcpy(ka[v].p, &x, sizeof(x));
    }
    atomic_thread_fence(memory_order_seq_cst);

    Q dur[2][COUNT];
    for (int i = 0; i < WARM + COUNT; i++) {
        for (int step = 0; step < 2; step++) {
            int v = step ^ (i & 1);
            if (stop) return 0;
            Q t0 = now_ns();
            kfd_mgpu_enqueue(0, code[v], ka[v].p, total_heads * 32, 32, 0);
            int64_t rc = kfd_mgpu_sync_all();
            if (rc) hold(rc);
            Q t1 = now_ns();
            if (i >= WARM) dur[v][i - WARM] = t1 - t0;
        }
        if ((i == 0 || i == WARM + COUNT - 1 || i % 50 == 49) &&
            !check_parity(out, total_heads, 1)) {
            fprintf(stderr, "TGT_MERGE POST-BENCH PARITY FAIL case=%s i=%d\n", label, i);
            return 0;
        }
    }

    double t0 = med_us(dur[0]);
    double t1 = med_us(dur[1]);
    double dt = t0 - t1;
    *out_delta_us = dt;
    printf("TGT_MERGE case=%-11s M=8 H=%u S=%u mode=%d equal=1 guards=1 n=%d orig_us=%.3f fast_us=%.3f delta_us=%.3f\n",
           label, total_heads, n_splits, mode, COUNT, t0, t1, dt);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--benchmark")) return 64;
    if (getenv("PLASM_WTRACE") || getenv("PLASM_KPROF")) return 64;
    if (!valid_desc(orig, orig_len, 48) || !valid_desc(fast, fast_len, 80)) {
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
    if (!code[0] || !code[1]) { kfd_mgpu_fini(); return 1; }

    size_t o_bytes = (size_t)MAX_SPLITS * MAX_HEADS * 256;
    size_t ml_bytes = (size_t)MAX_SPLITS * MAX_HEADS * 8;
    size_t gate_bytes = (size_t)MAX_HEADS * 256;
    size_t out_bytes = (size_t)MAX_HEADS * 128;

    Buf o_buf = reserve(o_bytes);
    Buf ml_buf = reserve(ml_bytes);
    Buf gate_buf = reserve(gate_bytes);
    Buf out[2] = { reserve(out_bytes), reserve(out_bytes) };
    Buf ka[2]  = { reserve(64),        reserve(64) };
    if (!o_buf.p || !ml_buf.p || !gate_buf.p ||
        !out[0].p || !out[1].p || !ka[0].p || !ka[1].p) {
        kfd_mgpu_fini();
        return 1;
    }

    const U split_cases[] = { 1, 2, 8, 16, 22, 32, 33, 48, 64 };
    const U m_cases[] = { 1, 4, 8 };
    int total_cases = 0;

    for (unsigned si = 0; si < sizeof(split_cases) / sizeof(split_cases[0]); si++) {
        U ns = split_cases[si];
        for (unsigned mi = 0; mi < sizeof(m_cases) / sizeof(m_cases[0]); mi++) {
            U m = m_cases[mi];
            U total_heads = m * Q_PER_GPU;
            int max_mode = (ns == 33) ? 2 : 1;
            for (int mode = 0; mode <= max_mode; mode++) {
                fill_inputs(o_buf, ml_buf, gate_buf, total_heads, ns, mode);
                memset(out[0].p, 0xA5, out[0].n);
                memset(out[1].p, 0x5A, out[1].n);
                for (int v = 0; v < 2; v++) {
                    TgtMergeKA x = {
                        .out_bf16 = out[v].p,
                        .o_part = o_buf.p,
                        .ml_part = ml_buf.p,
                        .attn_gate = gate_buf.p,
                        .total_heads = total_heads,
                        .n_splits = ns,
                        .pad = 0,
                    };
                    memcpy(ka[v].p, &x, sizeof(x));
                }
                atomic_thread_fence(memory_order_seq_cst);

                for (int step = 0; step < 2; step++) {
                    int v = step ^ (total_cases & 1);
                    if (stop) { kfd_mgpu_fini(); return 1; }
                    kfd_mgpu_enqueue(0, code[v], ka[v].p, total_heads * 32, 32, 0);
                    int64_t rc = kfd_mgpu_sync_all();
                    if (rc) hold(rc);
                }
                if (!check_parity(out, total_heads, 1)) {
                    fprintf(stderr, "TGT_MERGE PARITY FAIL splits=%u M=%u mode=%d\n", ns, m, mode);
                    kfd_mgpu_fini();
                    return 1;
                }
                total_cases++;
            }
        }
    }
    printf("TGT_MERGE bit-exact checks passed: %d/%d cases "
           "(splits={1,2,8,16,22,32,33,48,64} x M={1,4,8} x sparse={0,1} + S33 empty-tail; "
           "distinct canaries + suffix + guards)\n",
           total_cases, total_cases);

    double d_s16 = 0.0, d_s33_dense = 0.0, d_s33_empty = 0.0, d_s64 = 0.0;
    if (!run_bench_case("S16_dense",   16, 0, code, o_buf, ml_buf, gate_buf, out, ka, &d_s16) ||
        !run_bench_case("S33_dense",   33, 0, code, o_buf, ml_buf, gate_buf, out, ka, &d_s33_dense) ||
        !run_bench_case("S33_empty33", 33, 2, code, o_buf, ml_buf, gate_buf, out, ka, &d_s33_empty) ||
        !run_bench_case("S64_dense",   64, 0, code, o_buf, ml_buf, gate_buf, out, ka, &d_s64)) {
        kfd_mgpu_fini();
        return 1;
    }

    double w_empty = (46.0 * d_s33_empty + 16.0 * d_s64) / 62.0;
    double w_dense = (46.0 * d_s33_dense + 16.0 * d_s64) / 62.0;
    printf("TGT_MERGE WEIGHTED (46*S33_empty33 + 16*S64)/62 = %.3f us/layer (62L=%.3f us) | "
           "(46*S33_dense + 16*S64)/62 = %.3f us/layer (62L=%.3f us)\n",
           w_empty, w_empty * 62.0, w_dense, w_dense * 62.0);

    kfd_mgpu_fini();
    return stop != 0;
}
