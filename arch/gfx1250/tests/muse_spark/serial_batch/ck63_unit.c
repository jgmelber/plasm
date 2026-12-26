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
    MAX_M = 8,
    MAX_N_Q = 32,
    MAX_N_KV = 4,
    MAX_TOTAL_HEADS = 2 * MAX_N_Q + 2 * MAX_N_KV, /* 72 */
    HEAD_DIM = 64,
    PAGE_TOKS = 16,
    N_PAGES = 64,
    MAX_REQS = 16,
    MAX_PAGES_REQ = 5120, /* supports seq_pos up to 81919 (covers 74k context) */
    WARM = 20,
    COUNT = 200
};
#define QK_SCALE_BITS 0x40AF230Eu /* 5.4730065f */
#define RADIX_NULL    0xFFFFFFFFu

typedef struct {
    void *qkvg_in;         /* +0x00: f32[M, 2*n_q + 2*n_kv, 64] */
    void *q_out;           /* +0x08: f32[M, n_q, 64] */
    void *attn_gate_out;   /* +0x10: f32[M, n_q, 64] */
    void *k_pool;          /* +0x18: e4m3[N_pages, 16, n_kv, 64] */
    void *v_pool;          /* +0x20: e4m3[N_pages, 16, n_kv, 64] */
    void *tok_meta_ptr;    /* +0x28: u64[M] (lo32=seq_pos, hi32=req_slot) */
    void *block_table_ptr; /* +0x30: u32[MAX_REQS, max_pages_req] */
    U m;                   /* +0x38 */
    U n_q;                 /* +0x3C */
    U n_kv;                /* +0x40 */
    U is_full_attn;        /* +0x44 */
    U max_pages_req;       /* +0x48 */
    U qk_scale;            /* +0x4C */
    void *k_scale_pool;    /* +0x50: f32[N_pages, n_kv, 16] */
    void *v_scale_pool;    /* +0x58: f32[N_pages, n_kv, 16] */
} Ck63KA;

_Static_assert(sizeof(Ck63KA) == 96 &&
               offsetof(Ck63KA, qkvg_in) == 0x00 &&
               offsetof(Ck63KA, q_out) == 0x08 &&
               offsetof(Ck63KA, attn_gate_out) == 0x10 &&
               offsetof(Ck63KA, k_pool) == 0x18 &&
               offsetof(Ck63KA, v_pool) == 0x20 &&
               offsetof(Ck63KA, tok_meta_ptr) == 0x28 &&
               offsetof(Ck63KA, block_table_ptr) == 0x30 &&
               offsetof(Ck63KA, m) == 0x38 &&
               offsetof(Ck63KA, n_q) == 0x3C &&
               offsetof(Ck63KA, n_kv) == 0x40 &&
               offsetof(Ck63KA, is_full_attn) == 0x44 &&
               offsetof(Ck63KA, max_pages_req) == 0x48 &&
               offsetof(Ck63KA, qk_scale) == 0x4C &&
               offsetof(Ck63KA, k_scale_pool) == 0x50 &&
               offsetof(Ck63KA, v_scale_pool) == 0x58,
               "CK63 ABI");

typedef struct { B *p; size_t n; } Buf;
static Buf allocated[64];
static unsigned nb;
static volatile sig_atomic_t stop;
static void on_signal(int sig) { stop = sig; }

static _Noreturn void hold(int64_t rc) {
    signal(SIGINT, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    signal(SIGHUP, SIG_IGN);
    fprintf(stderr, "WAIT FAILED ck63_unit rc=%" PRId64 " pid=%ld HOLD\n", rc, (long)getpid());
    for (;;) pause();
}

static Q now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return 0;
    return (Q)t.tv_sec * 1000000000ULL + (Q)t.tv_nsec;
}

static U word(const void *p) { U x; memcpy(&x, p, 4); return x; }

static int valid_desc(const B *p, Q n) {
    return n >= 260 && n < 65536 &&
           word(p + 0) == 0 &&        /* lds_bytes == 0 */
           word(p + 4) == 0 &&        /* private_segment_fixed_size == 0 */
           word(p + 8) == 96 &&       /* kernarg_size == 96 */
           word(p + 16) == 256 &&     /* entry_byte_offset == 256 */
           word(p + 20) == 0 &&
           (word(p + 48) & 0xFFFF0000u) == 0xE00F0000u && /* rsrc1 prefix */
           word(p + 52) == 0x84u &&   /* rsrc2 = TGID_X_EN | USER_SGPR_COUNT(2) */
           (word(p + 56) & 0xFFFFu) == 0x0408u; /* kernarg + wave32 */
}

static void *upload_code(const B *p, Q n) {
    size_t sz = (size_t)((n + 8191ULL) & ~4095ULL);
    void *a = kfd_mgpu_alloc_vram(0, sz, KFD_ALLOC_VRAM_EXEC);
    if (!a) return NULL;
    memset(a, 0, sz);
    memcpy(a, p, (size_t)n);
    atomic_thread_fence(memory_order_seq_cst);
    return memcmp(a, p, (size_t)n) ? NULL : a;
}

static Buf reserve(size_t n) {
    if (nb >= 64) return (Buf){0};
    B *a = kfd_mgpu_alloc_vram(0, n + 2 * G, KFD_ALLOC_VRAM_PUBLIC);
    if (!a) return (Buf){0};
    memset(a, 0xb7, G);
    memset(a + G + n, 0xc5, G);
    return allocated[nb++] = (Buf){a + G, n};
}

static int guard_ok(void) {
    for (unsigned i = 0; i < nb; i++) {
        Buf b = allocated[i];
        for (int j = 0; j < G; j++) {
            if ((b.p - G)[j] != 0xb7 || b.p[b.n + j] != 0xc5) return 0;
        }
    }
    return 1;
}

static U seed = 0x7E4B29D1u;
static U rnd(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

typedef struct {
    void *code[2];
    Buf qkvg_in;
    Buf tok_meta;
    Buf block_table;
    Buf q_out[2];
    Buf gate_out[2];
    Buf k_pool[2];
    Buf v_pool[2];
    Buf k_sc[2];
    Buf v_sc[2];
    Buf ka[2];
} Ctx;

static U host_seq_pos[MAX_M];
static U host_req_slot[MAX_M];
static U host_phys_page[MAX_M];

static void fill_case(Ctx *c, U m, U n_q, U n_kv, int edge_mode) {
    U total_heads = 2 * n_q + 2 * n_kv;
    float *in = (float *)c->qkvg_in.p;
    size_t n_floats = (size_t)MAX_M * MAX_TOTAL_HEADS * HEAD_DIM;
    for (size_t i = 0; i < n_floats; i++) {
        in[i] = ((int)(rnd() % 4001) - 2000) * 0.0035f;
    }

    if (edge_mode) {
        /* Stress edge values: all-zero K head, all-zero V head, large values, tiny values, -0.0f */
        for (U tok = 0; tok < m; tok++) {
            float *tb = in + (size_t)tok * total_heads * HEAD_DIM;
            if (tok == 1 && n_kv > 0) {
                /* All-zero K head 0 -> amax == 0 path */
                memset(tb + (size_t)n_q * HEAD_DIM, 0, HEAD_DIM * sizeof(float));
            }
            if (tok == 2 && n_kv > 0) {
                /* All-zero V head 0 -> amax == 0 path */
                memset(tb + (size_t)(n_q + n_kv) * HEAD_DIM, 0, HEAD_DIM * sizeof(float));
            }
            if (tok == 4) {
                /* Large magnitude + -0.0f mix across Q, K, V, Gate */
                for (U h = 0; h < total_heads; h++) {
                    for (U d = 0; d < HEAD_DIM; d++) {
                        if ((d & 7) == 0) tb[h * HEAD_DIM + d] = -0.0f;
                        else if ((d & 7) == 1) tb[h * HEAD_DIM + d] = (d & 8) ? 750.0f : -750.0f;
                        else if ((d & 7) == 2) tb[h * HEAD_DIM + d] = 1e-6f;
                    }
                }
            }
        }
    }

    U *bt = (U *)c->block_table.p;
    for (U i = 0; i < MAX_REQS * MAX_PAGES_REQ; i++) bt[i] = RADIX_NULL;

    /* Diverse paged positions: 0, page boundaries (15, 16), mid-range, and 74k context */
    static const U BASE_POS[MAX_M] = { 0, 15, 16, 127, 1025, 4096, 32767, 74000 };
    static const U BASE_REQ[MAX_M] = { 0, 3, 1, 7, 2, 11, 5, 15 };
    static const U BASE_PG[MAX_M]  = { 5, 19, 0, 42, 63, 12, 31, 58 };

    Q *tm = (Q *)c->tok_meta.p;
    for (U tok = 0; tok < MAX_M; tok++) {
        U sp = edge_mode ? ((tok == 5) ? 0u : (tok == 6) ? 15u : BASE_POS[tok]) : BASE_POS[tok];
        U rs = BASE_REQ[tok];
        U lp = sp >> 4;
        U pp = BASE_PG[tok];
        if (edge_mode && (tok == 0 || tok == 3)) {
            pp = RADIX_NULL; /* test RADIX_NULL guard */
        } else if (edge_mode && (tok == 5 || tok == 6)) {
            pp = 7; /* two tokens on SAME phys_page, distinct slots (0 and 15) */
        }
        host_seq_pos[tok] = sp;
        host_req_slot[tok] = rs;
        host_phys_page[tok] = pp;
        tm[tok] = ((Q)rs << 32) | (Q)sp;
        bt[(size_t)rs * MAX_PAGES_REQ + lp] = pp;
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static void reset_outputs(Ctx *c) {
    static const B CANARY[2] = { 0xA5, 0x5A };
    for (int v = 0; v < 2; v++) {
        memset(c->q_out[v].p,    CANARY[v], c->q_out[v].n);
        memset(c->gate_out[v].p, CANARY[v], c->gate_out[v].n);
        memset(c->k_pool[v].p,   CANARY[v], c->k_pool[v].n);
        memset(c->v_pool[v].p,   CANARY[v], c->v_pool[v].n);
        memset(c->k_sc[v].p,     CANARY[v], c->k_sc[v].n);
        memset(c->v_sc[v].p,     CANARY[v], c->v_sc[v].n);
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static void setup_ka(Ctx *c, U m, U n_q, U n_kv, U is_full_attn) {
    for (int v = 0; v < 2; v++) {
        Ck63KA x = {
            .qkvg_in         = c->qkvg_in.p,
            .q_out           = c->q_out[v].p,
            .attn_gate_out   = c->gate_out[v].p,
            .k_pool          = c->k_pool[v].p,
            .v_pool          = c->v_pool[v].p,
            .tok_meta_ptr    = c->tok_meta.p,
            .block_table_ptr = c->block_table.p,
            .m               = m,
            .n_q             = n_q,
            .n_kv            = n_kv,
            .is_full_attn    = is_full_attn,
            .max_pages_req   = MAX_PAGES_REQ,
            .qk_scale        = QK_SCALE_BITS,
            .k_scale_pool    = c->k_sc[v].p,
            .v_scale_pool    = c->v_sc[v].p,
        };
        memcpy(c->ka[v].p, &x, sizeof(x));
    }
    atomic_thread_fence(memory_order_seq_cst);
}

static int run_one(Ctx *c, int v, U m, Q *dt) {
    if (stop) return 0;
    Q t0 = now_ns();
    kfd_mgpu_enqueue(0, c->code[v], c->ka[v].p, m * 256, 256, 0);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc) hold(rc);
    Q t1 = now_ns();
    if (dt) *dt = t1 - t0;
    return !stop;
}

static int check_parity(Ctx *c, U m, U n_q, U n_kv) {
    if (!guard_ok()) {
        fprintf(stderr, "GUARD FAIL\n");
        return 0;
    }

    size_t q_active = (size_t)m * n_q * HEAD_DIM * 4;
    if (memcmp(c->q_out[0].p, c->q_out[1].p, q_active) != 0) {
        fprintf(stderr, "Q_OUT MISMATCH\n");
        return 0;
    }
    if (memcmp(c->gate_out[0].p, c->gate_out[1].p, q_active) != 0) {
        fprintf(stderr, "GATE_OUT MISMATCH\n");
        return 0;
    }

    /* Non-triviality check on q_out and gate_out */
    U nz_q = 0, nz_g = 0;
    for (size_t k = 0; k < q_active; k++) {
        nz_q |= (U)(c->q_out[0].p[k] ^ 0xA5);
        nz_g |= (U)(c->gate_out[0].p[k] ^ 0xA5);
    }
    if (!nz_q || !nz_g) {
        fprintf(stderr, "TRIVIAL Q/GATE OUTPUT\n");
        return 0;
    }

    /* Untouched suffix canary check on q_out and gate_out */
    for (size_t k = q_active; k < c->q_out[0].n; k++) {
        if (c->q_out[0].p[k] != 0xA5 || c->q_out[1].p[k] != 0x5A) {
            fprintf(stderr, "Q_OUT SUFFIX CORRUPT at %zu\n", k);
            return 0;
        }
    }
    for (size_t k = q_active; k < c->gate_out[0].n; k++) {
        if (c->gate_out[0].p[k] != 0xA5 || c->gate_out[1].p[k] != 0x5A) {
            fprintf(stderr, "GATE_OUT SUFFIX CORRUPT at %zu\n", k);
            return 0;
        }
    }

    /* Build exact byte masks for written KV pool & scale pool regions */
    B kv_written[N_PAGES * PAGE_TOKS];
    memset(kv_written, 0, sizeof(kv_written));
    int any_kv = 0;
    for (U tok = 0; tok < m; tok++) {
        U pp = host_phys_page[tok];
        if (pp != RADIX_NULL && pp < N_PAGES) {
            kv_written[pp * PAGE_TOKS + (host_seq_pos[tok] & 15u)] = 1;
            any_kv = 1;
        }
    }

    /* Verify every byte of k_pool and v_pool (layout: [N_pages, 16, n_kv, 64] e4m3) */
    size_t kv_used_bytes = (size_t)N_PAGES * PAGE_TOKS * n_kv * HEAD_DIM;
    U nz_k = 0, nz_v = 0;
    for (U p = 0; p < N_PAGES; p++) {
        for (U s = 0; s < PAGE_TOKS; s++) {
            size_t off = ((size_t)p * PAGE_TOKS + s) * n_kv * HEAD_DIM;
            size_t len = (size_t)n_kv * HEAD_DIM;
            if (kv_written[p * PAGE_TOKS + s]) {
                if (memcmp(c->k_pool[0].p + off, c->k_pool[1].p + off, len) != 0) {
                    fprintf(stderr, "K_POOL MISMATCH page=%u slot=%u\n", p, s);
                    return 0;
                }
                if (memcmp(c->v_pool[0].p + off, c->v_pool[1].p + off, len) != 0) {
                    fprintf(stderr, "V_POOL MISMATCH page=%u slot=%u\n", p, s);
                    return 0;
                }
                for (size_t b = 0; b < len; b++) {
                    nz_k |= (U)(c->k_pool[0].p[off + b] ^ 0xA5);
                    nz_v |= (U)(c->v_pool[0].p[off + b] ^ 0xA5);
                }
            } else {
                for (size_t b = 0; b < len; b++) {
                    if (c->k_pool[0].p[off + b] != 0xA5 || c->k_pool[1].p[off + b] != 0x5A) {
                        fprintf(stderr, "K_POOL UNTOUCHED CORRUPT page=%u slot=%u b=%zu\n", p, s, b);
                        return 0;
                    }
                    if (c->v_pool[0].p[off + b] != 0xA5 || c->v_pool[1].p[off + b] != 0x5A) {
                        fprintf(stderr, "V_POOL UNTOUCHED CORRUPT page=%u slot=%u b=%zu\n", p, s, b);
                        return 0;
                    }
                }
            }
        }
    }
    for (size_t k = kv_used_bytes; k < c->k_pool[0].n; k++) {
        if (c->k_pool[0].p[k] != 0xA5 || c->k_pool[1].p[k] != 0x5A ||
            c->v_pool[0].p[k] != 0xA5 || c->v_pool[1].p[k] != 0x5A) {
            fprintf(stderr, "KV_POOL TAIL CORRUPT at %zu\n", k);
            return 0;
        }
    }
    if (any_kv && (!nz_k || !nz_v)) {
        fprintf(stderr, "TRIVIAL KV OUTPUT\n");
        return 0;
    }

    /* Verify every byte of k_scale_pool and v_scale_pool (layout: [N_pages, n_kv, 16] f32) */
    size_t sc_used_bytes = (size_t)N_PAGES * n_kv * PAGE_TOKS * 4;
    for (U p = 0; p < N_PAGES; p++) {
        for (U h = 0; h < n_kv; h++) {
            for (U s = 0; s < PAGE_TOKS; s++) {
                size_t off = (((size_t)p * n_kv + h) * PAGE_TOKS + s) * 4;
                if (kv_written[p * PAGE_TOKS + s]) {
                    if (memcmp(c->k_sc[0].p + off, c->k_sc[1].p + off, 4) != 0) {
                        fprintf(stderr, "K_SCALE MISMATCH page=%u h=%u slot=%u\n", p, h, s);
                        return 0;
                    }
                    if (memcmp(c->v_sc[0].p + off, c->v_sc[1].p + off, 4) != 0) {
                        fprintf(stderr, "V_SCALE MISMATCH page=%u h=%u slot=%u\n", p, h, s);
                        return 0;
                    }
                } else {
                    for (size_t b = 0; b < 4; b++) {
                        if (c->k_sc[0].p[off + b] != 0xA5 || c->k_sc[1].p[off + b] != 0x5A ||
                            c->v_sc[0].p[off + b] != 0xA5 || c->v_sc[1].p[off + b] != 0x5A) {
                            fprintf(stderr, "KV_SCALE UNTOUCHED CORRUPT page=%u h=%u slot=%u\n", p, h, s);
                            return 0;
                        }
                    }
                }
            }
        }
    }
    for (size_t k = sc_used_bytes; k < c->k_sc[0].n; k++) {
        if (c->k_sc[0].p[k] != 0xA5 || c->k_sc[1].p[k] != 0x5A ||
            c->v_sc[0].p[k] != 0xA5 || c->v_sc[1].p[k] != 0x5A) {
            fprintf(stderr, "KV_SCALE TAIL CORRUPT at %zu\n", k);
            return 0;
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
    if (!valid_desc(orig, orig_len) || !valid_desc(fast, fast_len)) {
        fprintf(stderr, "CK63_UNIT descriptor validation failed\n");
        return 1;
    }

    setbuf(stdout, NULL);
    struct sigaction a = {0};
    a.sa_handler = on_signal;
    sigemptyset(&a.sa_mask);
    if (sigaction(SIGINT, &a, NULL) || sigaction(SIGTERM, &a, NULL) ||
        sigaction(SIGHUP, &a, NULL) || signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
        return 1;
    }

    if (kfd_mgpu_init(1) < 0) return 1;

    Ctx c = {0};
    c.code[0] = upload_code(orig, orig_len);
    c.code[1] = upload_code(fast, fast_len);
    if (!c.code[0] || !c.code[1]) { kfd_mgpu_fini(); return 1; }

    c.qkvg_in     = reserve((size_t)MAX_M * MAX_TOTAL_HEADS * HEAD_DIM * 4);
    c.tok_meta    = reserve((size_t)MAX_M * 8);
    c.block_table = reserve((size_t)MAX_REQS * MAX_PAGES_REQ * 4);
    if (!c.qkvg_in.p || !c.tok_meta.p || !c.block_table.p) { kfd_mgpu_fini(); return 1; }

    for (int v = 0; v < 2; v++) {
        c.q_out[v]    = reserve((size_t)MAX_M * MAX_N_Q * HEAD_DIM * 4);
        c.gate_out[v] = reserve((size_t)MAX_M * MAX_N_Q * HEAD_DIM * 4);
        c.k_pool[v]   = reserve((size_t)N_PAGES * PAGE_TOKS * MAX_N_KV * HEAD_DIM);
        c.v_pool[v]   = reserve((size_t)N_PAGES * PAGE_TOKS * MAX_N_KV * HEAD_DIM);
        c.k_sc[v]     = reserve((size_t)N_PAGES * MAX_N_KV * PAGE_TOKS * 4);
        c.v_sc[v]     = reserve((size_t)N_PAGES * MAX_N_KV * PAGE_TOKS * 4);
        c.ka[v]       = reserve(128);
        if (!c.q_out[v].p || !c.gate_out[v].p || !c.k_pool[v].p || !c.v_pool[v].p ||
            !c.k_sc[v].p || !c.v_sc[v].p || !c.ka[v].p) {
            kfd_mgpu_fini();
            return 1;
        }
    }

    /* 1. Bit-exact parity: TP4 (n_q=32, n_kv=4) x M=1..8 x {SWA, Full} x {normal, edge} */
    int total_cases = 0;
    for (int edge = 0; edge <= 1; edge++) {
        for (U is_full = 0; is_full <= 1; is_full++) {
            for (U m = 1; m <= MAX_M; m++) {
                fill_case(&c, m, 32, 4, edge);
                reset_outputs(&c);
                setup_ka(&c, m, 32, 4, is_full);
                for (int step = 0; step < 2; step++) {
                    int v = step ^ (int)(m & 1);
                    if (!run_one(&c, v, m, NULL)) { kfd_mgpu_fini(); return 1; }
                }
                if (!check_parity(&c, m, 32, 4)) {
                    fprintf(stderr, "CK63_UNIT PARITY FAIL TP4 M=%u full=%u edge=%d\n", m, is_full, edge);
                    kfd_mgpu_fini();
                    return 1;
                }
                total_cases++;
            }
        }
    }

    /* 2. Bit-exact parity: Generic fallback shapes (TP8 n_q=16,n_kv=2 and custom n_q=8,n_kv=1) */
    const U fb_shapes[][3] = {
        {16, 2, 1}, {16, 2, 4}, {16, 2, 8},
        {8,  1, 3}, {8,  1, 8},
    };
    for (unsigned si = 0; si < sizeof(fb_shapes) / sizeof(fb_shapes[0]); si++) {
        U n_q = fb_shapes[si][0], n_kv = fb_shapes[si][1], m = fb_shapes[si][2];
        for (U is_full = 0; is_full <= 1; is_full++) {
            fill_case(&c, m, n_q, n_kv, 1);
            reset_outputs(&c);
            setup_ka(&c, m, n_q, n_kv, is_full);
            for (int v = 0; v < 2; v++) {
                if (!run_one(&c, v, m, NULL)) { kfd_mgpu_fini(); return 1; }
            }
            if (!check_parity(&c, m, n_q, n_kv)) {
                fprintf(stderr, "CK63_UNIT PARITY FAIL FALLBACK n_q=%u n_kv=%u M=%u full=%u\n",
                        n_q, n_kv, m, is_full);
                kfd_mgpu_fini();
                return 1;
            }
            total_cases++;
        }
    }
    printf("CK63_UNIT bit-exact parity PASS: %d/%d cases (TP4 M=1..8 x SWA/Full x normal/edge + TP8/generic fallback, distinct canaries + guards)\n",
           total_cases, total_cases);

    /* 3. Paired interleaved M=8 benchmark (TP4 n_q=32, n_kv=4): SWA+RoPE (primary) & Full+NoPE */
    const U bench_modes[2] = { 0, 1 };
    const char *bench_tags[2] = { "M8", "M8_FULL" };
    for (int bi = 0; bi < 2; bi++) {
        U is_full = bench_modes[bi];
        fill_case(&c, 8, 32, 4, 0);
        reset_outputs(&c);
        setup_ka(&c, 8, 32, 4, is_full);

        Q dur[2][COUNT];
        for (int i = 0; i < WARM + COUNT; i++) {
            int check_now = (i == 0 || i == WARM + COUNT - 1 || i % 50 == 49);
            if (check_now) reset_outputs(&c);
            for (int step = 0; step < 2; step++) {
                int v = step ^ (i & 1);
                Q dt = 0;
                if (!run_one(&c, v, 8, &dt)) { kfd_mgpu_fini(); return 1; }
                if (i >= WARM) dur[v][i - WARM] = dt;
            }
            if (check_now && !check_parity(&c, 8, 32, 4)) {
                fprintf(stderr, "CK63_UNIT POST-BENCH PARITY FAIL mode=%s i=%d\n", bench_tags[bi], i);
                kfd_mgpu_fini();
                return 1;
            }
        }
        double t0 = med_us(dur[0]), t1 = med_us(dur[1]);
        printf("CK63_UNIT %s equal=1 guards=1 n=%d orig_us=%.3f fast_us=%.3f delta_us=%.3f delta_62L_us=%.3f\n",
               bench_tags[bi], COUNT, t0, t1, t0 - t1, (t0 - t1) * 62.0);
    }

    kfd_mgpu_fini();
    return stop != 0;
}
