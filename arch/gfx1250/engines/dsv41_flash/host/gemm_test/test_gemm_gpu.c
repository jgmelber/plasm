/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * GPU check of k_dsv41_gemm_mxfp8_* against gen_gemm_case.py fixtures.
 *
 *   test_gemm_gpu BLOBDIR CASE.bin [CASE.bin ...] [--bench ITERS] [--dry]
 *
 * One GPU (rank 0). The variant comes from M (m1 <= 16, m2 <= 32, m4 <= 64,
 * m6 <= 96) and, for m1/m2, from the K steps per slice (kw8 if >= 8, else
 * kw4). Grid = groups * N/32 * kslices workgroups of KW*32 lanes.
 * x and its scales are token-major [M][G][Kp] (ldx = G*Kp), as wo_a's
 * producer writes them.
 * Each case runs with kslices = 1 and, for f32 output, with the K-slice
 * split that brings the grid to ~512 workgroups (atomic f32 accumulate).
 * Pass: max|err| / max|ref| <= 1e-3 (f32 out) or 1e-2 (bf16 out), all
 * outputs finite, guard bytes intact. Fixtures and descriptors are checked
 * before any GPU access; a sync failure stops further launches.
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
#include "gemm_epi_cpu.c"      /* CPU build of the fused epilogues (the reference for run_epi) */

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
    const void *x, *xs, *wp, *ws;
    void *y;
    int M, N, Kp, ldy, groups, out_bf16;
    long long x_g, xs_g, wp_g, ws_g, y_g;
    int kslices, ldx;
    Dsv41GemmEpi epi;
} Kargs;
_Static_assert(sizeof(Kargs) == 216, "kernarg_size is 216");
_Static_assert(offsetof(Kargs, M) == 40 && offsetof(Kargs, x_g) == 64, "kargs");

typedef struct { const char *name; int mt, kw; uint8_t *blob; size_t n; void *code; } Variant;
static Variant vars[] = {{"m1_kw8", 1, 8, 0, 0, 0}, {"m1_kw4", 1, 4, 0, 0, 0}, {"m2_kw8", 2, 8, 0, 0, 0},
                         {"m2_kw4", 2, 4, 0, 0, 0}, {"m4_kw4", 4, 4, 0, 0, 0}, {"m6_kw4", 6, 4, 0, 0, 0}};

static int desc_ok(const Variant *v) {
    const uint8_t *k = v->blob;
    /* + 4 B: the epilogue's last-arriver flag */
    uint32_t lds = rd32(k + 0), want = (v->kw > 1 ? (uint32_t)(v->kw * v->mt * 2 * 32 * 8 * 4) : 0) + 4;
    return v->n > 512 && lds == want && rd32(k + 4) == 0 && rd32(k + 8) == 216 && rd32(k + 16) == 256 &&
           rd32(k + 20) == 0 && (rd32(k + 56) & 0xFFFFu) == 0x0408u;
}

typedef struct {
    uint32_t M, N, Kp, G, out_bf16, pad;
    const uint8_t *x, *xs, *wp, *ws;
    const float *y;
    size_t nx, nxs, nwp, nws;
} Case;

static int MGRID;   /* --mgrid: the blobs are the row-slab build; allow M > 96 fixtures */
static int parse(const uint8_t *b, size_t n, Case *c) {
    if (n < 32 || memcmp(b, "DSV4GEM1", 8)) return 0;
    memcpy(&c->M, b + 8, 24);
    if (!c->M || c->M > (MGRID ? 4096u : 96u) || !c->N || c->N % 32 || !c->Kp || c->Kp % 128 || !c->G || c->G > 64) return 0;
    c->nx = (size_t)c->M * c->Kp; c->nxs = (size_t)c->M * c->Kp / 32;
    c->nwp = (size_t)c->N * c->Kp; c->nws = (size_t)(c->N / 32) * (c->Kp / 32);
    size_t want = 32 + c->G * (c->nx + c->nxs + c->nwp + c->nws) + (size_t)c->G * c->M * c->N * 4;
    if (n != want) return 0;
    size_t off = 32;
    c->x = b + off;  off += c->G * c->nx;
    c->xs = b + off; off += c->G * c->nxs;
    c->wp = b + off; off += c->G * c->nwp;
    c->ws = b + off; off += c->G * c->nws;
    c->y = (const float *)(b + off);
    for (size_t i = 0; i < c->G * c->nxs; i++) if (c->xs[i] == 0xFF) return 0;   /* E8M0 NaN */
    for (size_t i = 0; i < c->G * c->nws; i++) if (c->ws[i] == 0xFF) return 0;
    return 1;
}

static Variant *pick_ks(const Case *c, uint32_t ks) {
    uint32_t spw = c->Kp / 128 / ks;               /* K steps per slice (floor) */
    if (c->M <= 16) return spw >= 8 ? &vars[0] : &vars[1];
    if (c->M <= 32) return spw >= 8 ? &vars[2] : &vars[3];
    return c->M <= 64 ? &vars[4] : &vars[5];   /* M > 96: m6 in ceil(M / 96) slabs */
}
/* row slabs of the variant: the kernel derives the same count from M. Only the row-slab build
 * (gemm_build_mgrid, --mgrid) understands M > 96; without --mgrid such fixtures are refused at parse. */
static uint32_t slabs(const Case *c, const Variant *v) { return (c->M + 16u * v->mt - 1) / (16u * v->mt); }

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static Variant *pick_ks(const Case *c, uint32_t ks);
static uint32_t auto_kslices(const Case *c) {
    if (c->out_bf16) return 1;
    /* keep >= 4 steps per slice (the smallest KW) so every wave has work */
    uint32_t wgs = c->G * (c->N / 32), steps = c->Kp / 128, ks = 1;
    while (wgs * ks * 2 <= 512 && (ks * 2) * 4 <= steps) ks *= 2;
    return ks;
}

/* Fused epilogues on the GPU: rerun the case with EPI_MXFP8 and EPI_PUSH (zero_after = 1) and compare
 * with the CPU epilogue applied to the y of the plain run. Exact when ks <= 2 (two f32 atomics into
 * zero commute); else at most 0.1% of the output bytes may differ. */
static int run_epi(const char *name, const Case *c, Variant *v, const Kargs *base, const float *yref, uint32_t ks) {
    const size_t cols = (size_t)c->G * c->N, ny = cols * c->M;
    float *y2 = reserve(ny * 4);
    uint32_t *cnt = reserve(c->G * (c->N / 32) * slabs(c, v) * 4);   /* [groups * N/32][slabs] */
    uint8_t *q = reserve(c->M * cols), *qs = reserve(c->M * cols / 32);
    uint32_t *ib = reserve(c->M * cols * 2);
    Kargs *ka = reserve(sizeof(Kargs));
    /* EPI_QROPE: positions 3 + 37m (distinct, not monotone in sin/cos), table [pos][32][2] */
    const uint32_t npos = 3 + 37 * c->M;
    float *rot = reserve((size_t)npos * 64 * 4);
    uint32_t *pos = reserve(c->M * 4);
    if (!rot || !pos) return -1;
    for (uint32_t p = 0; p < npos; p++)
        for (int j = 0; j < 32; j++) {
            double w = pow(10000.0, -j / 32.0), a = p * w;
            rot[(p * 32 + j) * 2] = (float)cos(a); rot[(p * 32 + j) * 2 + 1] = (float)sin(a);
        }
    for (uint32_t m = 0; m < c->M; m++) pos[m] = 3 + 37 * m;
    float *yh = malloc(ny * 4);
    uint8_t *qh = malloc(c->M * cols), *qsh = malloc(c->M * cols / 32);
    uint32_t *ibh = malloc(c->M * cols * 2);
    if (!y2 || !cnt || !q || !qs || !ib || !ka || !yh || !qh || !qsh || !ibh) return -1;
    int ok = 1;
    for (int mode = EPI_QROPE; mode >= EPI_PUSH; mode--) {
        if (mode == EPI_QROPE && cols % 512) continue;           /* RoPE needs whole 512-column heads */
        memset(y2, 0, ny * 4); memset(cnt, 0, c->G * (c->N / 32) * slabs(c, v) * 4);
        memset(q, 0xEE, c->M * cols); memset(qs, 0xEE, c->M * cols / 32); memset(ib, 0xEE, c->M * cols * 2);
        Kargs k = *base;
        k.y = y2;
        memset(&k.epi, 0, sizeof(k.epi));
        k.epi.mode = mode; k.epi.zero_after = 1; k.epi.cnt = cnt;
        k.epi.q = q; k.epi.qs = qs; k.epi.q_ld = (int)cols; k.epi.qs_ld = (int)(cols / 32);
        k.epi.dst[0] = ib; k.epi.n_dst = 1; k.epi.dst_ld = (int)cols;
        k.epi.rot = rot; k.epi.pos = pos;
        memcpy(ka, &k, sizeof(k));
        atomic_thread_fence(memory_order_seq_cst);
        uint32_t wgs = c->G * (c->N / 32) * ks * slabs(c, v), wg = (uint32_t)v->kw * 32;
        kfd_mgpu_enqueue(0, v->code, ka, wgs * wg, wg, 0);
        if (kfd_mgpu_sync_all() < 0) return -2;
        /* CPU epilogue on the plain run's y */
        Dsv41GemmEpi h = k.epi;
        h.q = qh; h.qs = qsh; h.dst[0] = ibh; h.cnt = 0;
        memcpy(yh, yref, ny * 4);
        gemm_epi_cpu(&h, yh, (long long)c->M * c->N, (int)c->N, (int)c->M, (int)c->N, (int)c->G, 1);
        size_t diff = 0, left = 0, cbad = 0, n = mode == EPI_PUSH ? c->M * cols * 2 : c->M * cols + c->M * cols / 32;
        if (mode == EPI_PUSH) { for (size_t i = 0; i < c->M * cols / 2; i++) diff += ib[i] != ibh[i]; }
        else {
            for (size_t i = 0; i < c->M * cols; i++) diff += q[i] != qh[i];
            for (size_t i = 0; i < c->M * cols / 32; i++) diff += qs[i] != qsh[i];
        }
        for (size_t i = 0; i < ny; i++) left += y2[i] != 0.f;
        for (size_t i = 0; i < c->G * (c->N / 32) * slabs(c, v); i++) cbad += cnt[i] != 0;
        int good = (ks <= 2 ? diff == 0 : diff * 1000 <= n) && !left && !cbad && guards_ok();
        printf("%-12s epi=%s ks=%-2u diff=%zu y_left=%zu counters=%zu -> %s\n", name,
               mode == EPI_PUSH ? "push " : mode == EPI_QROPE ? "qrope" : "mxfp8",
               ks, diff, left, cbad, good ? "PASS" : "FAIL");
        ok &= good;
    }
    free(yh); free(qh); free(qsh); free(ibh);
    return ok ? 0 : 1;
}

static int run_case(const char *name, const Case *c, int bench, uint32_t ks) {
    Variant *v = pick_ks(c, ks);
    uint8_t *x = reserve(c->G * c->nx), *xs = reserve(c->G * c->nxs);
    uint8_t *wp = reserve(c->G * c->nwp), *ws = reserve(c->G * c->nws);
    size_t ysz = (size_t)c->G * c->M * c->N * (c->out_bf16 ? 2 : 4);
    uint8_t *y = reserve(ysz);
    Kargs *ka = reserve(sizeof(Kargs));
    if (!x || !xs || !wp || !ws || !y || !ka) return -1;
    memcpy(x, c->x, c->G * c->nx); memcpy(xs, c->xs, c->G * c->nxs);
    memcpy(wp, c->wp, c->G * c->nwp); memcpy(ws, c->ws, c->G * c->nws);
    memset(y, ks > 1 ? 0x00 : 0xFF, ysz);                 /* NaN pattern unless accumulating */
    Kargs k = {x, xs, wp, ws, y, (int)c->M, (int)c->N, (int)c->Kp, (int)c->N, (int)c->G, (int)c->out_bf16,
               (long long)c->Kp, (long long)c->Kp / 32, (long long)c->nwp, (long long)c->nws,
               (long long)c->M * c->N, (int)ks, (int)(c->G * c->Kp), {0}};
    memcpy(ka, &k, sizeof(k));
    atomic_thread_fence(memory_order_seq_cst);
    uint32_t wgs = c->G * (c->N / 32) * ks * slabs(c, v), wg = (uint32_t)v->kw * 32;
    kfd_mgpu_enqueue(0, v->code, ka, wgs * wg, wg, 0);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { fprintf(stderr, "%s: sync failed (%lld)\n", name, (long long)rc); return -2; }
    size_t cnt = (size_t)c->G * c->M * c->N, bad = 0;
    double maxref = 0, maxerr = 0;
    for (size_t i = 0; i < cnt; i++) {
        float g = c->out_bf16 ? bf2f(((uint16_t *)y)[i]) : ((float *)y)[i];
        double e = c->y[i];
        if (fabs(e) > maxref) maxref = fabs(e);
        if (!isfinite(g)) { bad++; continue; }
        if (fabs(g - e) > maxerr) maxerr = fabs(g - e);
    }
    double rel = maxref > 0 ? maxerr / maxref : maxerr;
    int ok = !bad && rel <= (c->out_bf16 ? 1e-2 : 1e-3) && guards_ok();
    printf("%-12s %s ks=%-2u slabs=%u M=%-3u N=%-5u Kp=%-5u G=%u rel=%.2e nonfinite=%zu guards=%s -> %s\n", name, v->name,
           ks, slabs(c, v), c->M, c->N, c->Kp, c->G, rel, bad, guards_ok() ? "ok" : "BAD", ok ? "PASS" : "FAIL");
    if (ok && !c->out_bf16) ok = run_epi(name, c, v, &k, (const float *)y, ks) == 0;
    if (ok && bench > 0) {
        /* back-to-back launches accumulate when ks > 1: timing only */
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) kfd_mgpu_enqueue(0, v->code, ka, wgs * wg, wg, 0);
        rc = kfd_mgpu_sync_all();
        uint64_t t1 = now_ns();
        if (rc < 0) return -2;
        double us = (double)(t1 - t0) / 1e3 / bench;
        double gb = (double)c->G * (c->nwp + c->nws) / 1e9;
        printf("%-12s ks=%-2u bench: %.2f us per launch, weights %.2f MB -> %.0f GB/s (host-timed, %d back-to-back)\n",
               name, ks, us, gb * 1e3, gb / (us * 1e-6), bench);
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int bench = 0, ncase = 0, dry = 0;
    const char *cases[64];
    if (argc < 3) { fprintf(stderr, "usage: %s BLOBDIR CASE.bin... [--bench N] [--dry]\n", argv[0]); return 64; }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dry")) dry = 1;
        else if (!strcmp(argv[i], "--mgrid")) MGRID = 1;
        else if (ncase < 64) cases[ncase++] = argv[i];
    }
    for (unsigned i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) {
        char p[4096];
        snprintf(p, sizeof(p), "%s/k_dsv41_gemm_mxfp8_%s.bin", argv[1], vars[i].name);
        vars[i].blob = slurp(p, &vars[i].n);
        if (!vars[i].blob || !desc_ok(&vars[i])) { fprintf(stderr, "bad kernel blob %s\n", p); return 1; }
    }
    static Case cs[64];
    for (int i = 0; i < ncase; i++) {
        size_t n;
        uint8_t *raw = slurp(cases[i], &n);
        if (!raw || !parse(raw, n, &cs[i])) { fprintf(stderr, "bad fixture %s\n", cases[i]); return 1; }
    }
    if (dry) {
        for (int i = 0; i < ncase; i++) {
            Variant *v = pick_ks(&cs[i], 1);
            uint32_t ks = auto_kslices(&cs[i]);
            Variant *vk = pick_ks(&cs[i], ks);
            printf("dry: %s M=%u N=%u Kp=%u G=%u -> ks=1 %s %u WGs x %d lanes; ks=%u %s %u WGs x %d lanes\n", cases[i],
                   cs[i].M, cs[i].N, cs[i].Kp, cs[i].G, v->name, cs[i].G * cs[i].N / 32 * slabs(&cs[i], v), v->kw * 32,
                   ks, vk->name, cs[i].G * cs[i].N / 32 * ks * slabs(&cs[i], vk), vk->kw * 32);
        }
        /* reserve() calls: run_case 6, run_epi 8 (f32 only); a second run_case when split-K applies */
        size_t need = 0;
        for (int i = 0; i < ncase; i++)
            need += (size_t)(1 + (auto_kslices(&cs[i]) > 1)) * (6 + (cs[i].out_bf16 ? 0 : 8));
        printf("dry: %zu device buffers of %zu\n", need, sizeof(bufs) / sizeof(bufs[0]));
        if (need > sizeof(bufs) / sizeof(bufs[0])) {
            fprintf(stderr, "dry: %d cases need %zu buffers, table holds %zu\n", ncase, need, sizeof(bufs) / sizeof(bufs[0]));
            return 1;
        }
        printf("GEMM_DRY_OK\n");
        return 0;
    }
    if (kfd_mgpu_init(1) < 0) { fprintf(stderr, "kfd_mgpu_init failed\n"); return 1; }
    for (unsigned i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) {
        size_t csz = (vars[i].n + 8191) & ~(size_t)4095;
        uint8_t *code = kfd_mgpu_alloc_vram(0, csz, KFD_ALLOC_VRAM_EXEC);
        if (!code) { kfd_mgpu_fini(); return 1; }
        memset(code, 0, csz);
        memcpy(code, vars[i].blob, vars[i].n);
        atomic_thread_fence(memory_order_seq_cst);
        if (memcmp(code, vars[i].blob, vars[i].n)) { kfd_mgpu_fini(); return 1; }
        vars[i].code = code;
    }
    int fails = 0;
    for (int i = 0; i < ncase; i++) {
        const char *nm = strrchr(cases[i], '/') ? strrchr(cases[i], '/') + 1 : cases[i];
        int r = run_case(nm, &cs[i], bench, 1);
        if (r == -2) { fails++; break; }
        if (r) fails++;
        uint32_t ks = auto_kslices(&cs[i]);
        if (ks > 1) {
            r = run_case(nm, &cs[i], bench, ks);
            if (r == -2) { fails++; break; }
            if (r) fails++;
        }
    }
    kfd_mgpu_fini();
    printf(fails ? "GEMM_GPU_FAIL (%d)\n" : "GEMM_GPU_PASS\n", fails);
    return fails ? 1 : 0;
}
