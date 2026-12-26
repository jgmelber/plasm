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

enum {
    P = 4,
    G = 512,
    MAX_M = 8,
    MAX_SK = 16,
    LOCAL_K = 2048,
    H = 8192,
    SSQ_SLOT_B = 2048,
    SSQ_BYTES = 3 * SSQ_SLOT_B,
    WARM = 20,
    COUNT = 200
};

typedef struct {
    void *ag_inbox[4];   /* +0x00..+0x1F */
    void *sk_partials;   /* +0x20 */
    void *local_in;      /* +0x28 */
    void *x_hidden;      /* +0x30 */
    void *out_bf16;      /* +0x38 */
    void *post_ffn_w;    /* +0x40 */
    void *res_gate_w;    /* +0x48 */
    void *next_inorm_w;  /* +0x50 (or NULL for final layer) */
    void *ssq_scratch;   /* +0x58 */
    U M;                 /* +0x60 */
    U split_k;           /* +0x64 */
    U eps_post;          /* +0x68 (1e-8f = 0x322BCC77) */
    U eps_next;          /* +0x6C (1e-5f = 0x3727C5AC) */
    U inv_temp;          /* +0x70 (1.0/0.3 = 0x40555555) */
    U my_rank;           /* +0x74 */
    U ag_slot_off;       /* +0x78 (ag_slot << 26) */
    U cur_ssq_off;       /* +0x7C (ssq_slot * 2048) */
    U clr_ssq_off;       /* +0x80 (((ssq_slot + 2) % 3) * 2048) */
    U pad[11];           /* +0x84..+0xAF */
} Ck79KA;
_Static_assert(sizeof(Ck79KA) == 176 &&
               offsetof(Ck79KA, sk_partials) == 0x20 &&
               offsetof(Ck79KA, x_hidden) == 0x30 &&
               offsetof(Ck79KA, next_inorm_w) == 0x50 &&
               offsetof(Ck79KA, ssq_scratch) == 0x58 &&
               offsetof(Ck79KA, M) == 0x60 &&
               offsetof(Ck79KA, ag_slot_off) == 0x78 &&
               offsetof(Ck79KA, clr_ssq_off) == 0x80, "CK79 ABI");

typedef struct { B *p; size_t n; } Buf;
typedef struct {
    Buf inbox, sk_partials, local_in, post_ffn_w, res_gate_w, next_inorm_w;
    Buf x_hidden[2], out_bf16[2], ssq[2], ka[2];
    void *code[2];
} Rank;

static Rank rk[P];
static Buf allocated[128];
static unsigned nb;
static float x_init_host[MAX_M * H];
static volatile sig_atomic_t stop;
static void on_signal(int sig) { stop = sig; }

static _Noreturn void hold(int64_t rc) {
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN); signal(SIGHUP, SIG_IGN);
    fprintf(stderr, "WAIT FAILED ck79_unit rc=%" PRId64 " pid=%ld HOLD\n", rc, (long)getpid());
    for (;;) pause();
}

static Q now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return 0;
    return (Q)t.tv_sec * 1000000000ULL + (Q)t.tv_nsec;
}

static U word(const void *p) { U x; memcpy(&x, p, 4); return x; }

static int valid_desc(const B *p, Q n) {
    return n >= 260 && n < 65536 && word(p) == 32 && !word(p + 4) &&
           word(p + 8) == 176 && word(p + 16) == 256 && !word(p + 20) &&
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
                for (int k = 0; k < MAX_M * LOCAL_K + 32; k++) p[k] = 0x8000;
            }
    atomic_thread_fence(memory_order_seq_cst);
}

static int clear_ok(void) {
    for (int g = 0; g < P; g++)
        for (int s = 0; s < 3; s++)
            for (int j = 0; j < P; j++) {
                const uint16_t *p = lane(g, s, j);
                for (int k = 0; k < MAX_M * LOCAL_K + 32; k++)
                    if (p[k] != 0x8000) return 0;
            }
    return 1;
}

static void reset_ssq(void) {
    for (int g = 0; g < P; g++)
        for (int v = 0; v < 2; v++) {
            U *p = (U *)rk[g].ssq[v].p;
            for (size_t i = 0; i < SSQ_BYTES / 4; i++) p[i] = 0x80000000u;
        }
    atomic_thread_fence(memory_order_seq_cst);
}

static int ssq_clear_ok(int clr_slot) {
    for (int g = 0; g < P; g++)
        for (int v = 0; v < 2; v++) {
            const U *p = (const U *)(rk[g].ssq[v].p + (size_t)clr_slot * SSQ_SLOT_B);
            for (int i = 0; i < SSQ_SLOT_B / 4; i++)
                if (p[i] != 0x80000000u) return 0;
        }
    return 1;
}

static U seed = 0x79C5B13Du;
static U rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

static uint16_t rand_bf16(void) {
    U a = rnd();
    /* Finite small BF16s in [-0.5, 0.5], exponent 118..126 */
    return (uint16_t)((a & 0x807Fu) | ((118u + ((a >> 8) % 9u)) << 7));
}

static void fill_data(void) {
    uint16_t post_w[H], gate_w[H], next_w[H];
    for (int i = 0; i < H; i++) {
        post_w[i] = rand_bf16();
        gate_w[i] = rand_bf16();
        next_w[i] = rand_bf16();
    }
    for (int i = 0; i < MAX_M * H; i++)
        x_init_host[i] = ((int)(rnd() % 513) - 256) * 0.005f;

    for (int g = 0; g < P; g++) {
        memcpy(rk[g].post_ffn_w.p, post_w, sizeof(post_w));
        memcpy(rk[g].res_gate_w.p, gate_w, sizeof(gate_w));
        memcpy(rk[g].next_inorm_w.p, next_w, sizeof(next_w));

        /* local_in (split_k == 1): include 0x8000 (-0.0) sentinels to test SANITIZE_B128_BF16 */
        uint16_t *loc = (uint16_t *)rk[g].local_in.p;
        for (int i = 0; i < MAX_M * LOCAL_K; i++)
            loc[i] = ((i % 257) == 0) ? 0x8000u : rand_bf16();

        /* sk_partials: f32[MAX_SK, MAX_M, LOCAL_K] — vary magnitudes across splits to catch FP32 order drift! */
        float *sk = (float *)rk[g].sk_partials.p;
        for (int s = 0; s < MAX_SK; s++) {
            for (int m = 0; m < MAX_M; m++) {
                for (int k = 0; k < LOCAL_K; k++) {
                    size_t idx = ((size_t)s * MAX_M + (size_t)m) * LOCAL_K + (size_t)k;
                    if ((k % 511) == 0) {
                        /* Cancelling large terms + tiny terms: sensitive to exact s=0..7 order */
                        int p = (s + m) & 7;
                        if (p == 0) sk[idx] = 1024.0f;
                        else if (p == 7) sk[idx] = -1024.0f;
                        else sk[idx] = (float)(p + 1) * 1.25e-4f * ((g & 1) ? -1.0f : 1.0f);
                    } else if ((k % 509) == 0) {
                        /* Sums to -0.0f to exercise Lamport sentinel sanitization */
                        sk[idx] = -0.0f;
                    } else {
                        sk[idx] = ((int)(rnd() % 513) - 256) * 0.003f;
                    }
                }
            }
        }
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static void prepare_outputs(U m) {
    size_t x_act = (size_t)m * H * 4;
    size_t x_tot = (size_t)MAX_M * H * 4;
    size_t o_tot = (size_t)MAX_M * H * 2;
    for (int g = 0; g < P; g++) {
        memcpy(rk[g].x_hidden[0].p, x_init_host, x_act);
        memcpy(rk[g].x_hidden[1].p, x_init_host, x_act);
        if (x_act < x_tot) {
            memset(rk[g].x_hidden[0].p + x_act, 0xA5, x_tot - x_act);
            memset(rk[g].x_hidden[1].p + x_act, 0x5A, x_tot - x_act);
        }
        memset(rk[g].out_bf16[0].p, 0xA5, o_tot);
        memset(rk[g].out_bf16[1].p, 0x5A, o_tot);
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static int run_one(int v, U m, U split_k, int has_next, int ag_slot, int ssq_slot, Q *dt) {
    U cur_ssq_off = (U)ssq_slot * SSQ_SLOT_B;
    U clr_ssq_off = (U)((ssq_slot + 2) % 3) * SSQ_SLOT_B;
    for (int g = 0; g < P; g++) {
        Ck79KA x = {0};
        for (int j = 0; j < P; j++) x.ag_inbox[j] = rk[j].inbox.p;
        x.sk_partials = rk[g].sk_partials.p;
        x.local_in = rk[g].local_in.p;
        x.x_hidden = rk[g].x_hidden[v].p;
        x.out_bf16 = rk[g].out_bf16[v].p;
        x.post_ffn_w = rk[g].post_ffn_w.p;
        x.res_gate_w = rk[g].res_gate_w.p;
        x.next_inorm_w = has_next ? rk[g].next_inorm_w.p : NULL;
        x.ssq_scratch = rk[g].ssq[v].p;
        x.M = m;
        x.split_k = split_k;
        x.eps_post = 0x322BCC77u; /* 1e-8f */
        x.eps_next = 0x3727C5ACu; /* 1e-5f */
        x.inv_temp = 0x40555555u; /* 1.0f / 0.3f */
        x.my_rank = (U)g;
        x.ag_slot_off = (U)ag_slot << 26;
        x.cur_ssq_off = cur_ssq_off;
        x.clr_ssq_off = clr_ssq_off;
        memcpy(rk[g].ka[v].p, &x, sizeof(x));
    }
    atomic_thread_fence(memory_order_seq_cst);
    if (stop) return 0;
    Q t0 = now_ns();
    for (int g = 0; g < P; g++)
        kfd_mgpu_enqueue(g, rk[g].code[v], rk[g].ka[v].p, m * 4 * 256, 256, 32);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc) hold(rc);
    Q t1 = now_ns();
    *dt = t1 - t0;
    return !stop;
}

static int check_parity(U m, int has_next, int clr_ssq_slot) {
    if (!guard_ok() || !clear_ok() || !ssq_clear_ok(clr_ssq_slot)) return 0;
    size_t x_act = (size_t)m * H * 4;
    size_t x_tot = (size_t)MAX_M * H * 4;
    size_t o_act = has_next ? (size_t)m * H * 2 : 0;
    size_t o_tot = (size_t)MAX_M * H * 2;
    for (int g = 0; g < P; g++) {
        if (memcmp(rk[g].x_hidden[0].p, rk[g].x_hidden[1].p, x_act) != 0) return 0;
        if (g && memcmp(rk[g].x_hidden[0].p, rk[0].x_hidden[0].p, x_act) != 0) return 0;
        for (size_t k = x_act; k < x_tot; k++)
            if (rk[g].x_hidden[0].p[k] != 0xA5 || rk[g].x_hidden[1].p[k] != 0x5A) return 0;
        if (o_act) {
            if (memcmp(rk[g].out_bf16[0].p, rk[g].out_bf16[1].p, o_act) != 0) return 0;
            if (g && memcmp(rk[g].out_bf16[0].p, rk[0].out_bf16[0].p, o_act) != 0) return 0;
        }
        for (size_t k = o_act; k < o_tot; k++)
            if (rk[g].out_bf16[0].p[k] != 0xA5 || rk[g].out_bf16[1].p[k] != 0x5A) return 0;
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
        rk[g].sk_partials = reserve(g, (size_t)MAX_SK * MAX_M * LOCAL_K * 4, 0);
        rk[g].local_in = reserve(g, (size_t)MAX_M * LOCAL_K * 2, 0);
        rk[g].post_ffn_w = reserve(g, (size_t)H * 2, 0);
        rk[g].res_gate_w = reserve(g, (size_t)H * 2, 0);
        rk[g].next_inorm_w = reserve(g, (size_t)H * 2, 0);
        if (!rk[g].inbox.p || !rk[g].sk_partials.p || !rk[g].local_in.p ||
            !rk[g].post_ffn_w.p || !rk[g].res_gate_w.p || !rk[g].next_inorm_w.p)
            { kfd_mgpu_fini(); return 1; }
        for (int v = 0; v < 2; v++) {
            rk[g].x_hidden[v] = reserve(g, (size_t)MAX_M * H * 4, 0);
            rk[g].out_bf16[v] = reserve(g, (size_t)MAX_M * H * 2, 0);
            rk[g].ssq[v] = reserve(g, SSQ_BYTES, 0);
            rk[g].ka[v] = reserve(g, sizeof(Ck79KA), 0);
            if (!rk[g].x_hidden[v].p || !rk[g].out_bf16[v].p ||
                !rk[g].ssq[v].p || !rk[g].ka[v].p)
                { kfd_mgpu_fini(); return 1; }
        }
    }
    reset_inbox();
    reset_ssq();
    fill_data();

    /* Bit-exact parity: split_k in {8, 4, 1} x {interior, final} x M=1..8 x 3 inbox/ssq slots */
    const U sk_list[] = {8u, 4u, 1u};
    int ssq_slot = 0;
    for (size_t si = 0; si < sizeof(sk_list) / sizeof(sk_list[0]); si++) {
        U sk = sk_list[si];
        for (int has_next = 1; has_next >= 0; has_next--) {
            for (U m = 1; m <= MAX_M; m++) {
                for (int t = 0; t < 3; t++) {
                    prepare_outputs(m);
                    Q dt;
                    for (int step = 0; step < 2; step++) {
                        int v = step ^ (t & 1);
                        if (!run_one(v, m, sk, has_next, t % 3, ssq_slot, &dt))
                            { kfd_mgpu_fini(); return 1; }
                    }
                    if (!check_parity(m, has_next, (ssq_slot + 2) % 3)) {
                        fprintf(stderr, "CK79 PARITY FAIL sk=%u next=%d M=%u slot=%d ssq=%d\n",
                                sk, has_next, m, t, ssq_slot);
                        kfd_mgpu_fini();
                        return 1;
                    }
                    ssq_slot = (ssq_slot + 1) % 3;
                }
            }
        }
    }
    printf("CK79 bit-exact parity PASS: sk={8,4,1} x {interior,final} x M=1..8 x 3 slots (distinct canaries + suffix + guards + inbox/ssq clear)\n");

    /* Paired interleaved M=8 benchmark (sk=8): interior (61L) and final (1L) */
    double delta_mode[2] = {0.0, 0.0}; /* [0]=final, [1]=interior */
    for (int has_next = 1; has_next >= 0; has_next--) {
        prepare_outputs(8);
        Q dur[2][COUNT];
        for (int i = 0; i < WARM + COUNT; i++) {
            for (int step = 0; step < 2; step++) {
                int v = step ^ (i & 1);
                Q dt;
                if (!run_one(v, 8, 8, has_next, i % 3, ssq_slot, &dt))
                    { kfd_mgpu_fini(); return 1; }
                if (i >= WARM) dur[v][i - WARM] = dt;
            }
            if ((i == 0 || i == WARM + COUNT - 1 || i % 50 == 49) &&
                !check_parity(8, has_next, (ssq_slot + 2) % 3)) {
                fprintf(stderr, "CK79 POST-BENCH PARITY FAIL next=%d i=%d\n", has_next, i);
                kfd_mgpu_fini();
                return 1;
            }
            ssq_slot = (ssq_slot + 1) % 3;
        }
        double t0 = med_us(dur[0]), t1 = med_us(dur[1]);
        delta_mode[has_next] = t0 - t1;
        printf("CK79 mode=%s M8 sk=8 equal=1 guards=1 clear=1 n=%d orig_us=%.3f fast_us=%.3f delta_us=%.3f\n",
               has_next ? "interior" : "final", COUNT, t0, t1, t0 - t1);
    }
    double step_delta = 61.0 * delta_mode[1] + 1.0 * delta_mode[0];
    printf("CK79 weighted_61p1_delta_us=%.3f (61*%.3f + 1*%.3f)\n",
           step_delta, delta_mode[1], delta_mode[0]);

    kfd_mgpu_fini();
    return stop != 0;
}
