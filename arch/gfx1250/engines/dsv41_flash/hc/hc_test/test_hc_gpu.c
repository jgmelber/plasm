/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * GPU check of k_dsv41_hc_seam against gen_hc_cases.py fixtures.
 *
 *   test_hc_gpu KERNEL.bin CASE.bin [CASE.bin ...] [--bench ITERS] [--dry]
 *
 * One GPU (rank 0). Grid = ceil(M/TG)*10 workgroups of 256 lanes, LDS 107,540 (TG 4) or 27,656 (--tg 1).
 * Pass: S and xb bit-exact, coef rel <= 1e-4, xn within 1 bf16 ulp and xq
 * codes off on <= 0.1% of values, every E8M0 scale exact, counters back to
 * zero, guards intact. Fixtures and the descriptor are checked before any
 * GPU access; a sync failure stops further launches.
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
    const void *src[8];
    const void *R; void *S; const void *coef_in; void *coef_out;
    const void *fn, *base, *scale, *norm_w;
    void *xb, *part, *counters, *xq, *xs, *xn;
    long long src_ld;
    int n_src, M;
    float norm_eps, hc_eps;
    int sinkhorn_iters, src_kind;
    void *lamport_err;
} Kargs;
_Static_assert(sizeof(Kargs) == 216, "kernarg_size is 216");

typedef struct { const void *a, *b; void *dst[4]; long long ld; int M, n_dst, zero_src, _pad; } PushKargs;
_Static_assert(sizeof(PushKargs) == 72, "push kernarg_size is 72");

#define D 5120
/* --tg N: tokens per workgroup of the blob (1, 2 or 4); its LDS must be exactly 1024 * (26 N + 1) + 4 N + 4
 * (TG 4: 107,540; TG 1: 27,656), so a blob and its grid cannot disagree. */
static uint32_t TG = 4, LDS = 107540u;

typedef struct {
    uint32_t M, ns, has_fn, kind;
    const uint8_t *src, *R, *coef, *fn, *base, *scale, *w, *R2;   /* R2: kind 2 (Engram split) only */
    const uint16_t *eS, *exb, *exn;
    const float *ecoef;
    const uint8_t *exq, *exs;
} Case;

static int parse(const uint8_t *b, size_t n, Case *c) {
    if (n < 24 || memcmp(b, "DSV4HCS1", 8)) return 0;
    memcpy(&c->M, b + 8, 4); memcpy(&c->ns, b + 12, 4); memcpy(&c->has_fn, b + 16, 4); memcpy(&c->kind, b + 20, 4);
    if (!c->M || c->M > 4096 || c->ns > 8 || c->has_fn > 1 || c->kind > 2 || (c->kind && c->ns != 4) ||
        (c->kind == 2 && !c->has_fn)) return 0;
    size_t M = c->M, off = 24, srcb = c->ns * M * D * 4 * (c->kind == 1 ? 2 : 1);
    size_t want = 24 + srcb + M * 4 * D * 2 + M * 24 * 4 + (c->has_fn ? 24ull * 4 * D * 4 : 0) +
                  24 * 4 + 16 + D * 2 + (c->kind == 2 ? M * 4 * D * 2 : 0) +
                  M * 4 * D * 2 + M * D * 2 + M * 24 * 4 + M * D * 2 + M * D + M * (D / 32);
    if (n != want) return 0;
    c->src = b + off; off += srcb;
    c->R = b + off; off += M * 4 * D * 2;
    c->coef = b + off; off += M * 24 * 4;
    c->fn = c->has_fn ? b + off : NULL; off += c->has_fn ? 24ull * 4 * D * 4 : 0;
    c->base = b + off; off += 96;
    c->scale = b + off; off += 16;
    c->w = b + off; off += D * 2;
    c->R2 = c->kind == 2 ? b + off : NULL; off += c->kind == 2 ? M * 4 * D * 2 : 0;
    c->eS = (const uint16_t *)(b + off); off += M * 4 * D * 2;
    c->exb = (const uint16_t *)(b + off); off += M * D * 2;
    c->ecoef = (const float *)(b + off); off += M * 24 * 4;
    c->exn = (const uint16_t *)(b + off); off += M * D * 2;
    c->exq = b + off; off += M * D;
    c->exs = b + off;
    return 1;
}

static void *up(const void *p, size_t n) {
    uint8_t *d = reserve(n ? n : 1);
    if (d && n) memcpy(d, p, n);
    return d;
}

static const uint8_t *g_push;

static int time_only;
static int run_case(const char *name, const Case *c, const uint8_t *code, int bench) {
    size_t M = c->M, groups = (M + TG - 1) / TG;
    Kargs k;
    memset(&k, 0, sizeof(k));
    uint32_t *inbox[4] = {0}, *err = NULL;
    const float *zsrc[2] = {0};      /* rank 3 partials: pushed with zero_src = 1 */
    PushKargs *push_args[4] = {0};
    if (c->kind == 1) {
        /* one GPU plays all 4 ranks: push rank r's partials into inbox slot r, then the seam reads
         * the 4 slots. Pushes are enqueued before the seam on the same queue (never the reverse). */
        if (!g_push) { fprintf(stderr, "%s: needs --push blob\n", name); return -1; }
        err = reserve(4);
        if (!err) return -1;
        *err = 0;
        for (int r = 0; r < 4; r++) {
            const void *pa = up(c->src + (size_t)(2 * r) * M * D * 4, M * D * 4);
            const void *pb = up(c->src + (size_t)(2 * r + 1) * M * D * 4, M * D * 4);
            inbox[r] = reserve(M * D * 2);
            PushKargs *pk = reserve(sizeof(PushKargs));
            if (!pa || !pb || !inbox[r] || !pk) return -1;
            for (size_t i = 0; i < M * D / 2; i++) inbox[r][i] = 0x80008000u;
            PushKargs h = {pa, pb, {inbox[r], 0, 0, 0}, D, (int)M, 1, r == 3, 0};
            if (r == 3) { zsrc[0] = pa; zsrc[1] = pb; }
            memcpy(pk, &h, sizeof(h));
            push_args[r] = pk;
            k.src[r] = inbox[r];
        }
        k.lamport_err = err;
        k.src_kind = 1;
    } else
        for (uint32_t s = 0; s < c->ns; s++) k.src[s] = up(c->src + s * M * D * 4, M * D * 4);
    k.R = up(c->R, M * 4 * D * 2);
    uint16_t *S = reserve(M * 4 * D * 2);
    k.coef_in = up(c->coef, M * 24 * 4);
    float *co = reserve(M * 24 * 4);
    k.fn = c->has_fn ? up(c->fn, 24ull * 4 * D * 4) : NULL;
    k.base = up(c->base, 96); k.scale = up(c->scale, 12); k.norm_w = up(c->w, D * 2);
    uint16_t *xb = reserve(M * D * 2), *xn = reserve(M * D * 2);
    float *part = reserve(M * 10 * 26 * 4);
    uint32_t *ctr = reserve(groups * 4);
    uint8_t *xq = reserve(M * D), *xs = reserve(M * (D / 32));
    Kargs *ka = reserve(sizeof(Kargs));
    if (!S || !co || !xb || !xn || !part || !ctr || !xq || !xs || !ka || !k.R) return -1;
    if (!k.coef_in || (c->has_fn && !k.fn) || !k.base || !k.scale || !k.norm_w) return -1;
    for (uint32_t s = 0; s < c->ns; ++s) if (!k.src[s]) return -1;
    memset(S, 0xFF, M * 4 * D * 2); memset(co, 0xFF, M * 24 * 4); memset(xn, 0xFF, M * D * 2);
    memset(xq, 0xAA, M * D); memset(xs, 0xFF, M * (D / 32)); memset(ctr, 0, groups * 4);
    k.S = S; k.coef_out = co; k.xb = xb; k.part = part; k.counters = ctr; k.xq = xq; k.xs = xs; k.xn = xn;
    k.src_ld = D; k.n_src = (int)c->ns; k.M = (int)M; k.norm_eps = 1e-20f; k.hc_eps = 1e-6f; k.sinkhorn_iters = 20;
    uint32_t wgs = (uint32_t)groups * 10;
    if (c->kind == 1) {
        atomic_thread_fence(memory_order_seq_cst);
        for (int r = 0; r < 4; ++r)
            kfd_mgpu_enqueue(0, (void *)g_push, push_args[r], (uint32_t)((M * D / 2 + 255) / 256) * 256, 256, 0);
    }
    size_t quiet_bad = 0;
    if (c->kind == 2) {
        /* Engram split. 1) HC_POST: fn = norm_w = null -> S only; xb/xq/xs/xn/coef_out stay untouched. */
        memset(xb, 0xEE, M * D * 2);
        Kargs kp = k;
        kp.fn = NULL; kp.norm_w = NULL;
        memcpy(ka, &kp, sizeof(kp));
        atomic_thread_fence(memory_order_seq_cst);
        kfd_mgpu_enqueue(0, (void *)code, ka, wgs * 256, 256, LDS);
        if (kfd_mgpu_sync_all() < 0) { fprintf(stderr, "%s: post sync failed\n", name); return -2; }
        for (size_t i = 0; i < M * D * 2; i++) quiet_bad += ((uint8_t *)xb)[i] != 0xEE || ((uint8_t *)xn)[i] != 0xFF;
        for (size_t i = 0; i < M * D; i++) quiet_bad += xq[i] != 0xAA;
        for (size_t i = 0; i < M * 24 * 4; i++) quiet_bad += ((uint8_t *)co)[i] != 0xFF;
        if (quiet_bad || !guards_ok()) return -2;
        for (size_t g = 0; g < groups; ++g) if (ctr[g]) return -2;
        /* 2) HC_MIX: src_kind HC_SRC_IDENTITY, n_src 0, R = gated stream R2, S = null. */
        Kargs km = k;
        km.src_kind = 2; km.n_src = 0; km.S = NULL;
        for (int s2 = 0; s2 < 8; s2++) km.src[s2] = NULL;
        km.R = up(c->R2, M * 4 * D * 2);
        Kargs *ka2 = reserve(sizeof(Kargs));
        if (!km.R || !ka2) return -1;
        memcpy(ka2, &km, sizeof(km));
        atomic_thread_fence(memory_order_seq_cst);
        kfd_mgpu_enqueue(0, (void *)code, ka2, wgs * 256, 256, LDS);
    } else {
        memcpy(ka, &k, sizeof(k));
        atomic_thread_fence(memory_order_seq_cst);
        kfd_mgpu_enqueue(0, (void *)code, ka, wgs * 256, 256, LDS);
    }
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { fprintf(stderr, "%s: sync failed (%lld)\n", name, (long long)rc); return -2; }
    size_t bS = 0, bxb = 0, bxn = 0, bxq = 0, bxs = 0, bctr = 0;
    double crel = 0, cmax = 0;
    for (size_t i = 0; i < M * 4 * D; i++) bS += S[i] != c->eS[i];
    for (size_t i = 0; i < M * D; i++) {
        bxb += xb[i] != c->exb[i];
        int dx = (int)xn[i] - (int)c->exn[i];
        bxn += dx > 1 || dx < -1 ? 1000000 : (dx != 0);
        bxq += xq[i] != c->exq[i];
    }
    for (size_t i = 0; i < M * (D / 32); i++) bxs += xs[i] != c->exs[i];
    for (size_t g = 0; g < groups; g++) bctr += ctr[g] != 0;
    if (c->has_fn)
        for (size_t i = 0; i < M * 24; i++) {
            double e = fabs((double)co[i] - c->ecoef[i]);
            if (!(e <= 1e30)) e = 1e30;
            if (e > crel) crel = e;
            if (fabs(c->ecoef[i]) > cmax) cmax = fabs(c->ecoef[i]);
        }
    double rel = c->has_fn ? crel / cmax : 0;
    size_t barm = 0, bzero = 0;
    for (int q = 0; q < 2 && zsrc[q]; q++)
        for (size_t i = 0; i < M * D; i++) bzero += zsrc[q][i] != 0.f;
    for (int r = 0; r < 4 && c->kind == 1; r++)
        for (size_t i = 0; i < M * D / 2; i++) barm += inbox[r][i] != 0x80008000u;
    int lerr = err ? (int)*err : 0;
    int ok = !bS && !bxb && bxn <= M * D / 1000 && bxq <= M * D / 1000 && !bxs && !bctr && rel < 1e-4 && !barm && !bzero && !lerr &&
             !quiet_bad && guards_ok();
    if (c->kind == 2) printf("%-14s engram split: post wrote outside S=%zu\n", name, quiet_bad);
    if (c->kind == 1) printf("%-14s lamport: inbox not re-armed=%zu err=%d zero_src left=%zu\n", name, barm, lerr, bzero);
    printf("%-14s M=%-3zu src=%u fn=%u  S_diff=%zu xb_diff=%zu xn_ulp=%zu xq_diff=%zu xs_diff=%zu coef_rel=%.1e ctr=%zu "
           "guards=%s -> %s\n", name, M, c->ns, c->has_fn, bS, bxb, bxn, bxq, bxs, rel, bctr,
           guards_ok() ? "ok" : "BAD", ok ? "PASS" : "FAIL");
    /* --time-only: bench even when the check fails (timing-only builds, HC_TIME_VARIANT; f32 cases only,
     * which have no cross-workgroup waits, so a wrong result cannot hang) */
    if (!guards_ok()) return -2;
    if ((ok || time_only) && bench > 0 && c->kind == 0) {   /* lamport and split cases are not re-run */
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) kfd_mgpu_enqueue(0, (void *)code, ka, wgs * 256, 256, LDS);
        rc = kfd_mgpu_sync_all();
        uint64_t t1 = now_ns();
        if (rc < 0) return -2;
        printf("%-14s bench: %.2f us per launch (host-timed, %d back-to-back)\n", name,
               (double)(t1 - t0) / 1e3 / bench, bench);
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int bench = 0, ncase = 0, dry = 0;
    const char *cases[32], *push_path = NULL;
    if (argc < 3) { fprintf(stderr, "usage: %s KERNEL.bin CASE.bin... [--bench N] [--dry]\n", argv[0]); return 64; }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--push") && i + 1 < argc) push_path = argv[++i];
        else if (!strcmp(argv[i], "--dry")) dry = 1;
        else if (!strcmp(argv[i], "--time-only")) time_only = 1;
        else if (!strcmp(argv[i], "--tg") && i + 1 < argc) {
            TG = (uint32_t)atoi(argv[++i]);
            if (TG != 1 && TG != 2 && TG != 4) { fprintf(stderr, "--tg must be 1, 2 or 4\n"); return 64; }
            LDS = 1024u * (26u * TG + 1u) + 4u * TG + 4u;
        }
        else if (ncase < 32) cases[ncase++] = argv[i];
    }
    /* A group of repeated launches is followed by one sync packet in a 4096-entry ring. */
    if (!ncase || bench < 0 || bench >= 4096) return 64;
    size_t kn;
    uint8_t *blob = slurp(argv[1], &kn);
    size_t pn = 0;
    uint8_t *pblob = push_path ? slurp(push_path, &pn) : NULL;
    if (push_path && (!pblob || pn < 300 || rd32(pblob + 0) != 0 || rd32(pblob + 8) != 72 || rd32(pblob + 16) != 256)) {
        fprintf(stderr, "bad push blob %s\n", push_path);
        return 1;
    }
    /* --time-only builds may use less LDS (the launch still allocates LDS bytes) and be tiny */
    if (!blob || kn < (time_only ? 260u : 512u) || (time_only ? rd32(blob + 0) > LDS : rd32(blob + 0) != LDS) || rd32(blob + 8) != 216 || rd32(blob + 16) != 256 ||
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
            printf("dry: %s M=%u src=%u fn=%u kind=%u -> %u WGs x 256, LDS %u%s\n", cases[i], cs[i].M, cs[i].ns,
                   cs[i].has_fn, cs[i].kind, (cs[i].M + TG - 1) / TG * 10, LDS, cs[i].kind == 1 ? " (+4 push launches)" : cs[i].kind == 2 ? " (post + mix)" : "");
        for (int i = 0; i < ncase; i++)
            if (cs[i].kind == 1 && !pblob) { fprintf(stderr, "dry: %s needs --push\n", cases[i]); return 1; }
        if ((size_t)ncase * 40 > sizeof(bufs) / sizeof(bufs[0])) {   /* 40 buffers per case at most */
            fprintf(stderr, "dry: %d cases need more than %zu buffers\n", ncase, sizeof(bufs) / sizeof(bufs[0]));
            return 1;
        }
        printf("HC_DRY_OK\n");
        return 0;
    }
    if (kfd_mgpu_init(1) < 0) { fprintf(stderr, "kfd_mgpu_init failed\n"); return 1; }
    size_t csz = (kn + 8191) & ~(size_t)4095;
    uint8_t *code = kfd_mgpu_alloc_vram(0, csz, KFD_ALLOC_VRAM_EXEC);
    if (!code) { kfd_mgpu_fini(); return 1; }
    memset(code, 0, csz);
    memcpy(code, blob, kn);
    if (pblob) {
        size_t psz = (pn + 8191) & ~(size_t)4095;
        uint8_t *pc = kfd_mgpu_alloc_vram(0, psz, KFD_ALLOC_VRAM_EXEC);
        if (!pc) { kfd_mgpu_fini(); return 1; }
        memset(pc, 0, psz);
        memcpy(pc, pblob, pn);
        g_push = pc;
    }
    atomic_thread_fence(memory_order_seq_cst);
    int fails = 0;
    for (int i = 0; i < ncase; i++) {
        const char *nm = strrchr(cases[i], '/') ? strrchr(cases[i], '/') + 1 : cases[i];
        int r = run_case(nm, &cs[i], code, bench);
        if (r) { fails++; break; }
    }
    kfd_mgpu_fini();
    printf(fails ? "HC_GPU_FAIL (%d)\n" : "HC_GPU_PASS\n", fails);
    return fails ? 1 : 0;
}
