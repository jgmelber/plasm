/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * GPU check of k_dsv41_router against gen_router_cases.py fixtures.
 *
 *   test_router_gpu KERNEL.bin CASE.bin [CASE.bin ...] [--bench ITERS] [--dry] [--big]
 *
 * One GPU (rank 0). Grid = E/32 * 8 workgroups of 256 lanes, LDS from the blob:
 * 222,212 (M <= 96) or 37,892 (k_dsv41_router_m16: M <= 16; larger M must be
 * rejected with n_tasks = 0xFFFFFFFF and nothing written).
 * Pass: ids exact, weights rel <= 1e-5, n_tasks exact, every task's header,
 * tokens and picks exact and weights rel <= 1e-5, nothing written past
 * n_tasks, counter back to zero, guards intact.
 */
#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdatomic.h>

#define KFD_MEM_VRAM          0x00000001u
#define KFD_MEM_WRITABLE      0x80000000u
#define KFD_MEM_EXECUTABLE    0x40000000u
#define KFD_MEM_PUBLIC        0x20000000u
#define KFD_MEM_NO_SUBSTITUTE 0x10000000u
#define KFD_ALLOC_VRAM_PUBLIC (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_EXEC   (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
_Static_assert(KFD_ALLOC_VRAM_PUBLIC == 0xB0000001u, "flags");
_Static_assert(KFD_ALLOC_VRAM_EXEC == 0xF0000001u, "flags");

extern int64_t kfd_mgpu_init(int);
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void    kfd_mgpu_enqueue(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

#define GUARD 512

typedef struct { uint8_t *p; size_t n; } Buf;
static Buf bufs[512];
static unsigned nbufs;

static void *reserve(size_t n) {
    if (nbufs >= sizeof(bufs) / sizeof(bufs[0])) { fprintf(stderr, "reserve: buffer table full\n"); return NULL; }
    uint8_t *a = kfd_mgpu_alloc_vram(0, n + 2 * GUARD + 64, KFD_ALLOC_VRAM_PUBLIC);
    if (!a) return NULL;
    memset(a, 0xb7, GUARD);
    memset(a + GUARD + n, 0xc5, GUARD);
    bufs[nbufs++] = (Buf){a + GUARD, n};
    return a + GUARD;
}

static int guards_ok(void) {
    for (unsigned i = 0; i < nbufs; i++) {
        for (unsigned j = 0; j < GUARD; j++) {
            if (bufs[i].p[-1 - (int)j] != 0xb7 || bufs[i].p[bufs[i].n + j] != 0xc5) return 0;
        }
    }
    return 1;
}

static uint8_t *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = len > 0 ? malloc((size_t)len) : NULL;
    if (b && fread(b, 1, (size_t)len, f) != (size_t)len) { free(b); b = NULL; }
    fclose(f);
    *n = (size_t)len;
    return b;
}


static uint32_t rd32(const uint8_t *p) { uint32_t x; memcpy(&x, p, 4); return x; }

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}




typedef struct {
    const void *xn, *w, *bias; void *part, *counter, *ids, *wt, *tasks, *n_tasks;
    int M, E, top_k, max_tasks;
    float gate_temp, route_scale;
} Kargs;
_Static_assert(sizeof(Kargs) == 96, "kernarg_size is 96");

#define D 5120
static uint32_t LDS = 222212u, MAXM = 96;
static int BIG;   /* --big: k_dsv41_router_big (M <= 4096 in tiles of 96; grid x tiles, scratch + tile counters) */
static size_t tiles(size_t M) { return BIG ? (M + 95) / 96 : 1; }
typedef struct { uint32_t expert_id, n_toks, slot_id, flags, tok[16]; float wt[16]; uint32_t pick[16]; } Task;
_Static_assert(sizeof(Task) == 208, "task");

typedef struct {
    uint32_t M, E, k, mt, n;
    const uint8_t *xn, *w, *bias;
    const int32_t *ids;
    const float *wt;
    const Task *tasks;
} Case;

static int parse(const uint8_t *b, size_t n, Case *c) {
    if (n < 28 || memcmp(b, "DSV4RTR1", 8)) return 0;
    memcpy(&c->M, b + 8, 4); memcpy(&c->E, b + 12, 4); memcpy(&c->k, b + 16, 4); memcpy(&c->mt, b + 20, 4);
    if (!c->M || c->M > 4096 || !c->E || c->E > 384 || c->E % 32 || !c->k || c->k > 6 || !c->mt || c->mt > 4096u * 6u) return 0;
    size_t M = c->M, E = c->E, k = c->k, off = 24;
    size_t fixed = 24 + M * D * 2 + E * D * 2 + E * 4 + M * k * 8 + 4;
    if (n < fixed) return 0;
    c->xn = b + off; off += M * D * 2;
    c->w = b + off; off += E * D * 2;
    c->bias = b + off; off += E * 4;
    c->ids = (const int32_t *)(b + off); off += M * k * 4;
    c->wt = (const float *)(b + off); off += M * k * 4;
    memcpy(&c->n, b + off, 4); off += 4;
    if (c->n > c->mt || n != fixed + (size_t)c->n * sizeof(Task)) return 0;
    c->tasks = (const Task *)(b + off);
    return 1;
}

static void *up(const void *p, size_t n) {
    uint8_t *d = reserve(n ? n : 1);
    if (d && n) memcpy(d, p, n);
    return d;
}

static int relok(float a, float b) { return fabsf(a - b) <= 1e-5f * fmaxf(fabsf(b), 1e-3f); }

static int time_only;
static int run_case(const char *name, const Case *c, const uint8_t *code, int bench) {
    size_t M = c->M, E = c->E, k = c->k;
    Kargs ka_h;
    memset(&ka_h, 0, sizeof(ka_h));
    ka_h.xn = up(c->xn, M * D * 2); ka_h.w = up(c->w, E * D * 2); ka_h.bias = up(c->bias, E * 4);
    const size_t T = tiles(M);
    /* Big and standard descriptors can match: size both buffers for either layout, and at
     * least 4 counter words (small router: [0] + <= 3 tile counters; the engine's 4 router words). */
    const size_t Tcap = (M + 95) / 96;
    float *part = reserve(8 * M * E * 4 + (Tcap * E + M * k) * 4);   /* big: + cnt [T][E] + rank [M*k] */
    const size_t NC = 1 + Tcap > 4 ? 1 + Tcap : 4;
    uint32_t *ctr = reserve(4 * NC), *nt = reserve(4);
    int32_t *ids = reserve(M * k * 4);
    float *wt = reserve(M * k * 4);
    Task *tasks = reserve((c->mt + 1) * sizeof(Task));
    Kargs *ka = reserve(sizeof(Kargs));
    if (!ka_h.xn || !ka_h.w || !ka_h.bias || !part || !ctr || !nt || !ids || !wt || !tasks || !ka) return -1;
    memset(ctr, 0, 4 * NC); *nt = 0xDEADBEEF;
    memset(ids, 0xFF, M * k * 4); memset(wt, 0xFF, M * k * 4); memset(tasks, 0xCD, (c->mt + 1) * sizeof(Task));
    ka_h.part = part; ka_h.counter = ctr; ka_h.ids = ids; ka_h.wt = wt; ka_h.tasks = tasks; ka_h.n_tasks = nt;
    ka_h.M = (int)M; ka_h.E = (int)E; ka_h.top_k = (int)k; ka_h.max_tasks = (int)c->mt;
    ka_h.gate_temp = 1.0f; ka_h.route_scale = 1.5f;
    memcpy(ka, &ka_h, sizeof(ka_h));
    atomic_thread_fence(memory_order_seq_cst);
    uint32_t wgs = (uint32_t)(E / 32) * 8 * (uint32_t)T;
    kfd_mgpu_enqueue(0, (void *)code, ka, wgs * 256, 256, LDS);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { fprintf(stderr, "%s: sync failed (%lld)\n", name, (long long)rc); return -2; }
    size_t bid = 0, bwt = 0, btask = 0, bpast = 0;
    uint32_t ctr_any = 0;                        /* every tile counter and the global one back to zero */
    for (size_t i = 0; i < NC; i++) ctr_any |= ctr[i];
    for (size_t i = 0; i < M * k; i++) { bid += ids[i] != c->ids[i]; bwt += !relok(wt[i], c->wt[i]); }
    if (M > MAXM) {   /* expect the kernel's shape rejection */
        size_t touched = 0;
        for (size_t i = 0; i < M * k; i++) touched += (uint32_t)ids[i] != 0xFFFFFFFFu;
        for (size_t i = 0; i < (c->mt + 1) * sizeof(Task); i++) touched += ((const uint8_t *)tasks)[i] != 0xCD;
        int ok = *nt == 0xFFFFFFFFu && !touched && !ctr_any && guards_ok();
        printf("%-18s M=%-3zu > %u: n_tasks=%#x touched=%zu -> %s\n", name, M, MAXM, *nt, touched, ok ? "PASS (rejected)" : "FAIL");
        return ok ? 0 : 1;
    }
    int nok = *nt == c->n;
    if (nok)
        for (uint32_t t = 0; t < c->n; t++) {
            const Task *g = &tasks[t], *e = &c->tasks[t];
            int bad = g->expert_id != e->expert_id || g->n_toks != e->n_toks || g->slot_id != e->slot_id || g->flags;
            for (int i = 0; i < 16; i++) bad |= g->tok[i] != e->tok[i] || g->pick[i] != e->pick[i] || !relok(g->wt[i], e->wt[i]);
            btask += bad;
        }
    const uint8_t *past = (const uint8_t *)&tasks[c->n];
    for (size_t i = 0; i < (c->mt + 1 - c->n) * sizeof(Task); i++) bpast += past[i] != 0xCD;
    int ok = !bid && !bwt && nok && !btask && !bpast && !ctr_any && guards_ok();
    printf("%-18s M=%-3zu E=%-3zu k=%zu  ids_diff=%zu wt_diff=%zu n_tasks=%u/%u task_diff=%zu past=%zu ctr=%u guards=%s -> %s\n",
           name, M, E, k, bid, bwt, *nt, c->n, btask, bpast, ctr_any, guards_ok() ? "ok" : "BAD", ok ? "PASS" : "FAIL");
    if (!guards_ok()) return -2;
    if ((ok || time_only) && bench > 0) {   /* --time-only: timing builds (RT_TIME_VARIANT), no cross-WG waits */
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) kfd_mgpu_enqueue(0, (void *)code, ka, wgs * 256, 256, LDS);
        rc = kfd_mgpu_sync_all();
        uint64_t t1 = now_ns();
        if (rc < 0) return -2;
        printf("%-18s bench: %.2f us per launch (host-timed, %d back-to-back)\n", name, (double)(t1 - t0) / 1e3 / bench, bench);
    }
    return ok ? 0 : 1;
}
int main(int argc, char **argv) {
    int bench = 0, ncase = 0, dry = 0;
    const char *cases[32];
    if (argc < 3) { fprintf(stderr, "usage: %s KERNEL.bin CASE.bin... [--bench N] [--dry] [--big]\n", argv[0]); return 64; }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dry")) dry = 1;
        else if (!strcmp(argv[i], "--time-only")) time_only = 1;
        else if (!strcmp(argv[i], "--big")) BIG = 1;
        else if (ncase < 32) cases[ncase++] = argv[i];
    }
    /* A group of repeated launches is followed by one sync packet in a 4096-entry ring. */
    if (!ncase || bench < 0 || bench >= 4096) return 64;
    const char *file = strrchr(argv[1], '/');
    file = file ? file + 1 : argv[1];
    if ((strstr(file, "_big") != NULL) != BIG) {
        fprintf(stderr, "router _big filename and --big must agree\n");
        return 64;
    }
    size_t kn;
    uint8_t *blob = slurp(argv[1], &kn);
    if (blob && kn >= 512) { LDS = rd32(blob + 0); if (time_only && LDS == 0) LDS = 222212u; MAXM = BIG ? 4096 : LDS == 37892u ? 16 : 96; }
    if (!blob || kn < 512 || (LDS != 222212u && LDS != 37892u) || rd32(blob + 8) != 96 || rd32(blob + 16) != 256 ||
        rd32(blob + 20) != 0 || (rd32(blob + 56) & 0xFFFFu) != 0x0408u) {
        fprintf(stderr, "bad kernel blob %s\n", argv[1]);
        return 1;
    }
    static Case cs[32];
    for (int i = 0; i < ncase; i++) {
        size_t n;
        uint8_t *raw = slurp(cases[i], &n);
        if (!raw || !parse(raw, n, &cs[i])) { fprintf(stderr, "bad fixture %s\n", cases[i]); return 1; }
    }
    if (dry) {
        for (int i = 0; i < ncase; i++)
            printf("dry: %s M=%u E=%u top_k=%u max_tasks=%u n_tasks=%u -> %u WGs x 256, LDS %u\n", cases[i], cs[i].M,
                   cs[i].E, cs[i].k, cs[i].mt, cs[i].n, cs[i].E / 32 * 8 * (uint32_t)tiles(cs[i].M), LDS);
        if ((size_t)ncase * 10 > sizeof(bufs) / sizeof(bufs[0])) {   /* 10 buffers per case at most */
            fprintf(stderr, "dry: %d cases need more than %zu buffers\n", ncase, sizeof(bufs) / sizeof(bufs[0]));
            return 1;
        }
        printf("ROUTER_DRY_OK\n");
        return 0;
    }
    if (kfd_mgpu_init(1) < 0) { fprintf(stderr, "kfd_mgpu_init failed\n"); return 1; }
    size_t csz = (kn + 8191) & ~(size_t)4095;
    uint8_t *code = kfd_mgpu_alloc_vram(0, csz, KFD_ALLOC_VRAM_EXEC);
    if (!code) { kfd_mgpu_fini(); return 1; }
    memset(code, 0, csz);
    memcpy(code, blob, kn);
    atomic_thread_fence(memory_order_seq_cst);
    int fails = 0;
    for (int i = 0; i < ncase; i++) {
        const char *nm = strrchr(cases[i], '/') ? strrchr(cases[i], '/') + 1 : cases[i];
        int r = run_case(nm, &cs[i], code, bench);
        if (r) { fails++; break; }
    }
    kfd_mgpu_fini();
    printf(fails ? "ROUTER_GPU_FAIL (%d)\n" : "ROUTER_GPU_PASS\n", fails);
    return fails ? 1 : 0;
}
