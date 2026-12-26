// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// pf_gpu.c - GPU harness for the pf_* prefill kernels on a Halo (gfx1151), through the runtime's kfd.o
// (arch/gfx1151/runtime/kfd.asm: kfd_init/kfd_alloc/kfd_enqueue/kfd_sync, the same calls the engine makes).
// For each kernel: random inputs in Plasm's in-memory formats, the full grid at C = CMAX and at a
// partial C, outputs compared with the float64 references (pf_ref.c), untouched outputs checked,
// then timing (back-to-back dispatches) against the memory and WMMA floors.
//
// Build (on the Strix Halo, or on any x86-64 Linux for a compile check only), from pf_gemm/:
//   ./build_pf.sh                    # kernels -> build/bin/*.bin, build/src/pf_kernels.h
//   nasm -w-reloc-rel -w-reloc-abs -f elf64 -I ../../../../runtime/ ../../../../runtime/kfd.asm -o build/kfd.o
//   gcc -O2 -no-pie -I build/src -I tests tests/pf_gpu.c tests/pf_ref.c build/kfd.o -lm -o build/pf_gpu
// Run: flock /tmp/qwen4-gpu.lock build/pf_gpu build/bin [name-substring ...] [--time N] [--plant]
// Exit 0 only if every selected kernel passes (and, with --plant, every planted failure is caught).
#include "pf_ref.h"
#include "pf_kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int64_t kfd_init(void);
extern uint64_t kfd_alloc(uint64_t size, uint64_t flags);
extern void kfd_enqueue(uint64_t desc, uint64_t kernarg, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
extern int64_t kfd_sync(void);

#define KFD_MEM_VRAM 0x00000001ULL
#define KFD_MEM_GTT 0x00000002ULL
#define KFD_MEM_UNCACHED 0x02000000ULL
#define KFD_MEM_COHERENT 0x04000000ULL
#define KFD_MEM_NO_SUBSTITUTE 0x10000000ULL
#define KFD_MEM_PUBLIC 0x20000000ULL
#define KFD_MEM_EXECUTABLE 0x40000000ULL
#define KFD_MEM_WRITABLE 0x80000000ULL
#define VRAM_PUB (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
#define GTT_COH (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)

static const char *g_bindir;
static uint64_t g_code, g_code_end, g_code_cur, g_ka, g_ka_cur;
static int g_time = 0, g_plant = 0;
static const double BW = 256e9, PEAK = 40.0 * 512 * 2.9e9;

static uint8_t *P(uint64_t va) { return (uint8_t *)(uintptr_t)va; }

static uint64_t gpu_alloc(size_t n) {
    uint64_t v = kfd_alloc((n + 4095) & ~(size_t)4095, VRAM_PUB);
    if (!v) { fprintf(stderr, "kfd_alloc %zu failed\n", n); exit(2); }
    return v;
}

static uint64_t load_blob(const char *name) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", g_bindir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    g_code_cur = (g_code_cur + 255) & ~255ull;
    if (g_code_cur + n > g_code_end) { fprintf(stderr, "code arena full\n"); exit(2); }
    uint64_t at = g_code_cur;
    if (fread(P(at), 1, n, f) != (size_t)n) exit(2);
    fclose(f);
    g_code_cur += n;
    return at;
}

static int karg_off(const pf_kernel *k, const char *field) {
    for (int i = 0; i < k->nk; i++)
        if (!strcmp(k->ka[i].name, field)) return k->ka[i].off;
    fprintf(stderr, "%s has no kernarg %s\n", k->name, field);
    exit(2);
}
static void setk64(const pf_kernel *k, uint8_t *ka, const char *f, uint64_t v) { memcpy(ka + karg_off(k, f), &v, 8); }
static void setk32(const pf_kernel *k, uint8_t *ka, const char *f, uint32_t v) { memcpy(ka + karg_off(k, f), &v, 4); }

static uint64_t new_ka(void) {
    uint64_t a = g_ka + (g_ka_cur++ % 4096) * 128;
    memset(P(a), 0, 128);
    return a;
}

static double run(const pf_kernel *k, uint64_t code, uint64_t ka, int nwg, int reps) {
    kfd_enqueue(code, ka, (uint32_t)nwg * k->block, k->block, k->lds, 2);
    if (kfd_sync() < 0) { fprintf(stderr, "%s: GPU timeout (stop and report; do not retry)\n", k->name); exit(4); }
    if (!reps) return 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) kfd_enqueue(code, ka, (uint32_t)nwg * k->block, k->block, k->lds, 1);
    if (kfd_sync() < 0) exit(4);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / reps / 1e3;   // us per dispatch
}

static void fill_q8_rows(uint8_t *dst, int rows, int K) {
    float *x = malloc(sizeof(float) * K);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < K; i++) x[i] = pf_rand_f(-2, 2) * ((pf_rand_u32() % 50) ? 1.0f : 8.0f);
        pf_quant_q8_1(x, dst + (size_t)r * K / 32 * 40, K);
    }
    free(x);
}

static const uint32_t SENT = 0x7FC00123u;
static void fill_sent(uint8_t *p, size_t nfloats) {
    for (size_t i = 0; i < nfloats; i++) memcpy(p + 4 * i, &SENT, 4);
}
static int is_sent(const float *f) { uint32_t u; memcpy(&u, f, 4); return u == SENT; }

static int sel_col(int c, int n) { return c < 72 || c >= n - 72 || c % 97 == 0; }

typedef struct { long checked, bad; double worst; } chk;

static void cmp_val(chk *c, double got, double ref, double bound, double tol) {
    c->checked++;
    double e = fabs(got - ref);
    if (!(e <= tol * bound + 1e-30)) c->bad++;
    if (bound > 0 && e / bound > c->worst) c->worst = e / bound;
}


// One Q8_1 block of h = silu(g)*u vs float64 (G/U refs, GB/UB = sum|x w| bounds): half a step plus the
// kernel's f32 GEMM error propagated into h (eh_i) plus the resulting shift of the block scale (max eh).
static void chk_q8_block(chk *c, const uint8_t *blk, const double *G, const double *U, const double *GB, const double *UB) {
    float d, s;
    memcpy(&d, blk, 4);
    memcpy(&s, blk + 4, 4);
    double hd[32], eh[32], amax = 0, meh = 0;
    int sum = 0;
    for (int j = 0; j < 32; j++) {
        double g = G[j], sg = g > -700 ? g / (1 + exp(-g)) : 0;
        hd[j] = sg * U[j];
        eh[j] = 1e-5 * (1.1 * GB[j] * fabs(U[j]) + fabs(sg) * UB[j]) + 1e-6 * fabs(hd[j]);
        amax = fmax(amax, fabs(hd[j]));
        meh = fmax(meh, eh[j]);
    }
    for (int j = 0; j < 32; j++) {
        int q = (int8_t)blk[8 + j];
        sum += q;
        c->checked++;
        double e = fabs(d * q - hd[j]);
        if (!(e <= 0.5001 * d + eh[j] + meh)) c->bad++;
        if (amax > 0 && e / amax > c->worst) c->worst = e / amax;
    }
    if (fabs(d - amax / 127) > 1e-6 * amax + meh / 127 || s != d * (float)sum) c->bad++;
}

// ---------------------------------------------------------------------------------------------
static int test_dense(const pf_kernel *k, uint64_t code, int C, double *us_out, double *bytes_out, double *flops_out) {
    int K = k->K;
    size_t xrow = (size_t)K / 32 * 40;
    uint64_t X = gpu_alloc(xrow * C);
    fill_q8_rows(P(X), C, K);
    uint64_t W[4], Y[4];
    size_t wrb[4];
    int swiglu = (k->nseg == 2 && k->kind == 1 && strstr(k->name, "shexp_gu"));
    double bytes = xrow * C, flops = 0;
    for (int s = 0; s < k->nseg; s++) {
        wrb[s] = pf_row_bytes(k->segt[s], K);
        W[s] = gpu_alloc(wrb[s] * k->segn[s]);
        pf_rand_blocks(k->segt[s], P(W[s]), wrb[s] * k->segn[s] / pf_blk_bytes(k->segt[s]));
        bytes += wrb[s] * k->segn[s];
        flops += 2.0 * C * k->segn[s] * K;
        if (!swiglu) {
            Y[s] = gpu_alloc((size_t)k->CMAX * k->segn[s] * 4);
            fill_sent(P(Y[s]), (size_t)k->CMAX * k->segn[s]);
            bytes += (double)C * k->segn[s] * 4;
        }
    }
    uint64_t H = 0;
    if (swiglu) {
        H = gpu_alloc((size_t)k->CMAX * k->segn[0] / 32 * 40);
        bytes += (double)C * k->segn[0] / 32 * 40;
    }
    uint64_t ka = new_ka();
    setk64(k, P(ka), "X", X);
    setk32(k, P(ka), "C", C);
    for (int s = 0; s < k->nseg; s++) {
        char f[8];
        snprintf(f, sizeof f, "W%d", s);
        setk64(k, P(ka), f, W[s]);
        snprintf(f, sizeof f, "Y%d", s);
        setk64(k, P(ka), f, swiglu ? (s == 0 ? H : 0) : Y[s]);
    }
    double us = run(k, code, ka, k->grid_wg, g_time);
    chk c = {0, 0, 0};
    if (swiglu) {
        int n = k->segn[0];
        int nsel = 0;
        int *cols = malloc(sizeof(int) * n);
        for (int j = 0; j < n; j += 32)
            if (sel_col(j, n)) for (int i = 0; i < 32; i++) cols[nsel++] = j + i;
        uint8_t *wg = malloc(wrb[0] * nsel), *wu = malloc(wrb[0] * nsel);
        for (int i = 0; i < nsel; i++) {
            memcpy(wg + i * wrb[0], P(W[0]) + cols[i] * wrb[0], wrb[0]);
            memcpy(wu + i * wrb[0], P(W[1]) + cols[i] * wrb[0], wrb[0]);
        }
        if (g_plant) wg[5 * wrb[0] + 3] ^= 0x40;
        double *G = malloc(sizeof(double) * C * nsel), *U = malloc(sizeof(double) * C * nsel),
               *GB = malloc(sizeof(double) * C * nsel), *UB = malloc(sizeof(double) * C * nsel);
        pf_ref_mm_q8(P(X), C, K, k->segt[0], wg, nsel, G, nsel);
        pf_ref_mm_q8(P(X), C, K, k->segt[1], wu, nsel, U, nsel);
        pf_ref_mm_q8_abs(P(X), C, K, k->segt[0], wg, nsel, GB, nsel);
        pf_ref_mm_q8_abs(P(X), C, K, k->segt[1], wu, nsel, UB, nsel);
        for (int m = 0; m < C; m++)
            for (int i = 0; i < nsel; i += 32)
                chk_q8_block(&c, P(H) + (size_t)m * n / 32 * 40 + cols[i] / 32 * 40, G + m * nsel + i, U + m * nsel + i,
                             GB + m * nsel + i, UB + m * nsel + i);
        free(GB); free(UB);
        free(cols); free(wg); free(wu); free(G); free(U);
    } else {
        for (int s = 0; s < k->nseg; s++) {
            int n = k->segn[s], nsel = 0;
            int *cols = malloc(sizeof(int) * n);
            for (int j = 0; j < n; j++)
                if (sel_col(j, n)) cols[nsel++] = j;
            uint8_t *ws = malloc(wrb[s] * nsel);
            for (int i = 0; i < nsel; i++) memcpy(ws + i * wrb[s], P(W[s]) + cols[i] * wrb[s], wrb[s]);
            if (g_plant && s == 0) ws[7 * wrb[s] + (k->kind == 11 ? 1 : 5)] ^= (k->kind == 11 ? 0x08 : 0x22);  // h16: d exponent
            double *R = malloc(sizeof(double) * C * nsel), *B = malloc(sizeof(double) * C * nsel);
            pf_ref_mm_q8(P(X), C, K, k->segt[s], ws, nsel, R, nsel);
            pf_ref_mm_q8_abs(P(X), C, K, k->segt[s], ws, nsel, B, nsel);
            const float *y = (const float *)P(Y[s]);
            const uint16_t *y16 = strstr(k->name, "_h16o_") ? (const uint16_t *)P(Y[s]) : NULL;  // f16 output rows
            for (int m = 0; m < C; m++)
                for (int i = 0; i < nsel; i++) {
                    size_t ix = (size_t)m * n + cols[i];
                    cmp_val(&c, y16 ? pf_f16(y16[ix]) : y[ix], R[m * nsel + i], B[m * nsel + i], k->kind == 11 ? 2e-3 : 1e-5);
                }
            for (int m = C; m < k->CMAX; m++)           // rows beyond C untouched
                for (int j = 0; j < n; j += 13) {
                    c.checked++;
                    size_t ix = (size_t)m * n + j;
                    if (y16 ? y16[ix] != (ix & 1 ? 0x7FC0 : 0x0123) : !is_sent(&y[ix])) c.bad++;
                }
            free(cols); free(ws); free(R); free(B);
        }
    }
    printf("  C %3d: %ld outputs checked, worst err/bound %.2e, %ld bad%s\n", C, c.checked, c.worst, c.bad,
           g_plant ? " (planted weight-bit flip in the reference copy)" : "");
    *us_out = us;
    *bytes_out = bytes;
    *flops_out = flops;
    return c.bad == 0;
}

static int test_bf16(const pf_kernel *k, uint64_t code, int C, double *us_out, double *bytes_out, double *flops_out) {
    int K = k->K;
    uint64_t X = gpu_alloc((size_t)C * K * 4);
    float *xf = (float *)P(X);
    for (size_t i = 0; i < (size_t)C * K; i++) xf[i] = pf_rand_f(-3, 3);
    uint64_t W[4], Y[4];
    double bytes = (double)C * K * 4, flops = 0;
    uint64_t ka = new_ka();
    setk64(k, P(ka), "X", X);
    setk32(k, P(ka), "C", C);
    for (int s = 0; s < k->nseg; s++) {
        int n = k->segn[s];
        W[s] = gpu_alloc((size_t)n * K * 2);
        pf_rand_blocks(PF_BF16, P(W[s]), (size_t)n * K);
        Y[s] = gpu_alloc((size_t)k->CMAX * n * 4);
        fill_sent(P(Y[s]), (size_t)k->CMAX * n);
        bytes += (double)n * K * 2 + (double)C * n * 4;
        flops += 2.0 * C * n * K;
        char f[8];
        snprintf(f, sizeof f, "W%d", s);
        setk64(k, P(ka), f, W[s]);
        snprintf(f, sizeof f, "Y%d", s);
        setk64(k, P(ka), f, Y[s]);
    }
    double us = run(k, code, ka, k->grid_wg, g_time);
    chk c = {0, 0, 0};
    for (int s = 0; s < k->nseg; s++) {
        int n = k->segn[s];
        const uint16_t *w = (const uint16_t *)P(W[s]);
        const float *y = (const float *)P(Y[s]);
        for (int j = 0; j < n; j++) {
            if (!sel_col(j, n)) continue;
            for (int m = 0; m < C; m++) {
                double r = 0, b = 0;
                for (int kk = 0; kk < K; kk++) {
                    double p = (double)xf[(size_t)m * K + kk] * pf_bf16(w[(size_t)j * K + kk]);
                    r += p;
                    b += fabs(p);
                }
                if (g_plant && j == 3 && m == 1) r += 1e-3 * b;
                cmp_val(&c, y[(size_t)m * n + j], r, b, 4e-5);
            }
        }
    }
    printf("  C %3d: %ld outputs checked, worst err/bound %.2e, %ld bad\n", C, c.checked, c.worst, c.bad);
    *us_out = us;
    *bytes_out = bytes;
    *flops_out = flops;
    return c.bad == 0;
}

// MoE chain: group -> gu -> dn -> combine, one layer type. Each stage checked against the reference
// with the previous stage's GPU output as its input.
static const pf_kernel *find(const char *name) {
    for (int i = 0; i < PF_NKERNELS; i++)
        if (!strcmp(PF_KERNELS[i].name, name)) return &PF_KERNELS[i];
    return NULL;
}

static void routing(int C, uint32_t *ids, float *w) {
    for (int t = 0; t < C; t++) {
        int used[256] = {0};
        float sm = 0;
        for (int j = 0; j < 8; j++) {
            int e;
            do e = (t % 4 == 0) ? (int)(pf_rand_u32() % 16) : (int)(pf_rand_u32() % 256); while (used[e]);
            used[e] = 1;
            ids[t * 8 + j] = e;
            w[t * 8 + j] = pf_rand_f(0.01f, 1);
            sm += w[t * 8 + j];
        }
        for (int j = 0; j < 8; j++) w[t * 8 + j] /= sm;
    }
}

static int test_moe(const pf_kernel *gu, const pf_kernel *dn, int C) {
    const pf_kernel *gk = NULL, *ck = find("pf_gemm_moe_combine");
    char gname[64];
    snprintf(gname, sizeof gname, "pf_gemm_moe_group_c%d", gu->CMAX);
    gk = find(gname);
    uint64_t gcode = load_blob(gk->name), gucode = load_blob(gu->name), dncode = load_blob(dn->name),
             ccode = load_blob(ck->name);
    int K = 2048, ok = 1;
    int CM = gu->CMAX;
    uint64_t ids = gpu_alloc(4 * CM * 8), tw = gpu_alloc(4 * CM * 8), ei = gpu_alloc(2048),
             st = gpu_alloc(4 * (CM * 8 + 64)), sw = gpu_alloc(4 * (CM * 8 + 64)), ts = gpu_alloc(4 * CM * 8);
    routing(C, (uint32_t *)P(ids), (float *)P(tw));
    uint64_t ka = new_ka();
    setk64(gk, P(ka), "topk_ids", ids); setk64(gk, P(ka), "topk_w", tw); setk32(gk, P(ka), "C", C);
    setk64(gk, P(ka), "einfo", ei); setk64(gk, P(ka), "slot_tok", st); setk64(gk, P(ka), "slot_w", sw);
    setk64(gk, P(ka), "tok_slot", ts);
    double us_g = run(gk, gcode, ka, 1, g_time);
    uint32_t *rei = malloc(2048), *rst = malloc(4 * C * 8), *rts = malloc(4 * C * 8);
    float *rsw = malloc(4 * C * 8);
    pf_ref_group((uint32_t *)P(ids), (float *)P(tw), C, rei, rst, rsw, rts);
    int gb = memcmp(rei, P(ei), 2048) || memcmp(rst, P(st), 4 * C * 8) || memcmp(rts, P(ts), 4 * C * 8) ||
             memcmp(rsw, P(sw), 4 * C * 8);
    printf("  %s C %d: einfo/slot_tok/slot_w/tok_slot %s (exact)\n", gk->name, C, gb ? "MISMATCH" : "match");
    ok &= !gb;
    // gate/up
    int gt = gu->segt[0], dt = dn->segt[0];
    size_t grb = pf_row_bytes(gt, K), drb = pf_row_bytes(dt, 512);
    uint64_t X = gpu_alloc((size_t)C * K / 32 * 40), Wg = gpu_alloc(grb * 512 * 256), Wu = gpu_alloc(grb * 512 * 256),
             H = gpu_alloc((size_t)(CM * 8 + 64) * 640), Wd = gpu_alloc(drb * 2048 * 256),
             Yp = gpu_alloc((size_t)CM * 8 * 2048 * 4), out = gpu_alloc((size_t)CM * 2048 * 4);
    fill_q8_rows(P(X), C, K);
    pf_rand_blocks(gt, P(Wg), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(gt, P(Wu), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(dt, P(Wd), drb * 2048 * 256 / pf_blk_bytes(dt));
    ka = new_ka();
    setk64(gu, P(ka), "X", X); setk32(gu, P(ka), "C", C); setk64(gu, P(ka), "Wgate", Wg); setk64(gu, P(ka), "Wup", Wu);
    setk64(gu, P(ka), "H", H); setk64(gu, P(ka), "einfo", ei); setk64(gu, P(ka), "slot_tok", st);
    double us_gu = run(gu, gucode, ka, gu->grid_wg, g_time);
    chk c = {0, 0, 0};
    double *G = malloc(sizeof(double) * C * 8 * 64), *U = malloc(sizeof(double) * C * 8 * 64),
           *GB = malloc(sizeof(double) * C * 8 * 64), *UB = malloc(sizeof(double) * C * 8 * 64);
    uint8_t *xg = malloc((size_t)C * 8 * K / 32 * 40);
    for (int e = 0; e < 256; e++) {
        uint32_t off = rei[2 * e], cnt = rei[2 * e + 1];
        if (!cnt) continue;
        for (uint32_t r = 0; r < cnt; r++)
            memcpy(xg + r * (K / 32 * 40), P(X) + (size_t)rst[off + r] * (K / 32 * 40), K / 32 * 40);
        int c0 = (e % 8) * 64;                     // one 64-column tile per expert (rotating)
        pf_ref_mm_q8(xg, cnt, K, gt, P(Wg) + ((size_t)e * 512 + c0) * grb, 64, G, 64);
        pf_ref_mm_q8(xg, cnt, K, gt, P(Wu) + ((size_t)e * 512 + c0) * grb, 64, U, 64);
        pf_ref_mm_q8_abs(xg, cnt, K, gt, P(Wg) + ((size_t)e * 512 + c0) * grb, 64, GB, 64);
        pf_ref_mm_q8_abs(xg, cnt, K, gt, P(Wu) + ((size_t)e * 512 + c0) * grb, 64, UB, 64);
        if (g_plant && e == 9) G[3] += 0.05 * GB[3];
        for (uint32_t m = 0; m < cnt; m++)
            for (int b = 0; b < 2; b++)
                chk_q8_block(&c, P(H) + (size_t)(off + m) * 640 + (c0 / 32 + b) * 40, G + m * 64 + 32 * b,
                             U + m * 64 + 32 * b, GB + m * 64 + 32 * b, UB + m * 64 + 32 * b);
    }
    printf("  %s C %d: %ld H values checked (one 64-col tile per expert), worst %.2e of block max, %ld bad\n", gu->name,
           C, c.checked, c.worst, c.bad);
    ok &= c.bad == 0;
    // down (input: the GPU's H)
    ka = new_ka();
    setk64(dn, P(ka), "H", H); setk32(dn, P(ka), "C", C); setk64(dn, P(ka), "Wdown", Wd); setk64(dn, P(ka), "Ypair", Yp);
    setk64(dn, P(ka), "einfo", ei); setk64(dn, P(ka), "slot_w", sw);
    double us_dn = run(dn, dncode, ka, dn->grid_wg, g_time);
    chk c2 = {0, 0, 0};
    double *R = malloc(sizeof(double) * C * 8 * 64), *B = malloc(sizeof(double) * C * 8 * 64);
    for (int e = 0; e < 256; e++) {
        uint32_t off = rei[2 * e], cnt = rei[2 * e + 1];
        if (!cnt) continue;
        int c0 = (e % 32) * 64;
        pf_ref_mm_q8(P(H) + (size_t)off * 640, cnt, 512, dt, P(Wd) + ((size_t)e * 2048 + c0) * drb, 64, R, 64);
        pf_ref_mm_q8_abs(P(H) + (size_t)off * 640, cnt, 512, dt, P(Wd) + ((size_t)e * 2048 + c0) * drb, 64, B, 64);
        for (uint32_t m = 0; m < cnt; m++)
            for (int j = 0; j < 64; j++) {
                double wsl = rsw[off + m];
                if (g_plant && e == 9 && m == 0 && j == 1) wsl *= 1.01;
                cmp_val(&c2, ((float *)P(Yp))[(size_t)(off + m) * 2048 + c0 + j], R[m * 64 + j] * wsl, B[m * 64 + j] * wsl, 1e-5);
            }
    }
    printf("  %s C %d: %ld outputs checked, worst err/bound %.2e, %ld bad\n", dn->name, C, c2.checked, c2.worst, c2.bad);
    ok &= c2.bad == 0;
    // combine
    ka = new_ka();
    setk64(ck, P(ka), "out", out); setk64(ck, P(ka), "Ypair", Yp); setk64(ck, P(ka), "tok_slot", ts);
    double us_c = run(ck, ccode, ka, C, g_time);
    long cb = 0;
    for (int t = 0; t < C; t++)
        for (int n = 0; n < 2048; n++) {
            float a = ((float *)P(Yp))[(size_t)rts[t * 8] * 2048 + n];
            for (int j = 1; j < 8; j++) a += ((float *)P(Yp))[(size_t)rts[t * 8 + j] * 2048 + n];
            cb += ((float *)P(out))[(size_t)t * 2048 + n] != a;
        }
    printf("  %s C %d: %d outputs, %ld differ from the in-order f32 sum\n", ck->name, C, C * 2048, cb);
    ok &= cb == 0;
    if (g_time) {
        double touched = 1 - pow(1 - 8.0 / 256, C);
        double bgu = touched * 256 * 1024 * grb + (double)C * K / 32 * 40 + C * 8 * 640.0;
        double bdn = touched * 256 * 2048 * drb + C * 8 * 640.0 + C * 8 * 2048 * 4.0;
        printf("  time: group %.1f us; gate/up %.1f us = %.1f GB/s (%.0f%% of 256); down %.1f us = %.1f GB/s (%.0f%%);"
               " combine %.1f us\n", us_g, us_gu, bgu / us_gu / 1e3, 100 * bgu / us_gu / 1e3 / 256, us_dn,
               bdn / us_dn / 1e3, 100 * bdn / us_dn / 1e3 / 256, us_c);
    }
    free(rei); free(rst); free(rts); free(rsw); free(G); free(U); free(GB); free(UB); free(xg); free(R); free(B);
    return ok;
}


// f16 MoE chain (pf_gemm_moe_hgu_* -> H f16 -> pf_gemm_moe_hdn_*): weights and activations rounded to f16
// once each, f32 accumulate. H[slot][p] holds column sigma(p) (k0 k2 k1 k3 inside every group of 4).

static int sigma4(int c) { return (c & ~3) | ((c & 1) << 1) | ((c >> 1) & 1); }

static int g_uniform = 0;

static int test_moe16(const pf_kernel *gu, const pf_kernel *dn, int C) {
    char gname[64];
    snprintf(gname, sizeof gname, "pf_gemm_moe_group_c%d", gu->CMAX);
    int y16 = strstr(dn->name, "_y16") != NULL;   // f16 Ypair + pf_gemm_moe_combine_h
    const pf_kernel *gk = find(gname), *ck = find(y16 ? "pf_gemm_moe_combine_h" : "pf_gemm_moe_combine");
    uint64_t gcode = load_blob(gk->name), gucode = load_blob(gu->name), dncode = load_blob(dn->name),
             ccode = load_blob(ck->name);
    int K = 2048, ok = 1, CM = gu->CMAX;
    uint64_t ids = gpu_alloc(4 * CM * 8), tw = gpu_alloc(4 * CM * 8), ei = gpu_alloc(2048),
             st = gpu_alloc(4 * (CM * 8 + 64)), sw = gpu_alloc(4 * (CM * 8 + 64)), ts = gpu_alloc(4 * CM * 8);
    if (g_uniform) {
        uint32_t *I = (uint32_t *)P(ids); float *W = (float *)P(tw);
        for (int t = 0; t < C; t++) {
            int used[256] = {0}; float sm = 0;
            for (int j = 0; j < 8; j++) { int e; do e = pf_rand_u32() % 256; while (used[e]); used[e] = 1;
                I[t * 8 + j] = e; W[t * 8 + j] = pf_rand_f(0.01f, 1); sm += W[t * 8 + j]; }
            for (int j = 0; j < 8; j++) W[t * 8 + j] /= sm;
        }
    } else routing(C, (uint32_t *)P(ids), (float *)P(tw));
    uint64_t ka = new_ka();
    setk64(gk, P(ka), "topk_ids", ids); setk64(gk, P(ka), "topk_w", tw); setk32(gk, P(ka), "C", C);
    setk64(gk, P(ka), "einfo", ei); setk64(gk, P(ka), "slot_tok", st); setk64(gk, P(ka), "slot_w", sw);
    setk64(gk, P(ka), "tok_slot", ts);
    run(gk, gcode, ka, 1, 0);
    uint32_t *rei = malloc(2048), *rst = malloc(4 * C * 8), *rts = malloc(4 * C * 8);
    float *rsw = malloc(4 * C * 8);
    pf_ref_group((uint32_t *)P(ids), (float *)P(tw), C, rei, rst, rsw, rts);
    ok &= !(memcmp(rei, P(ei), 2048) || memcmp(rst, P(st), 4 * C * 8));
    int gt = gu->segt[0], dt = dn->segt[0];
    size_t grb = pf_row_bytes(gt, K), drb = pf_row_bytes(dt, 512);
    uint64_t X = gpu_alloc((size_t)C * K / 32 * 40), Wg = gpu_alloc(grb * 512 * 256), Wu = gpu_alloc(grb * 512 * 256),
             H = gpu_alloc((size_t)(CM * 8 + 64) * 1024), Wd = gpu_alloc(drb * 2048 * 256),
             Yp = gpu_alloc((size_t)CM * 8 * 2048 * 4), out = gpu_alloc((size_t)CM * 2048 * 4);
    fill_q8_rows(P(X), C, K);
    pf_rand_blocks(gt, P(Wg), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(gt, P(Wu), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(dt, P(Wd), drb * 2048 * 256 / pf_blk_bytes(dt));
    // f16 H holds |h| < 65504: the shared random blocks give |g|, |u| ~ 100 (|h| ~ 1e4, tails overflow), far
    // above real activations; scale the gate/up super-block scales by 1/16 (|h| ~ 40), values unchanged
    for (int wi = 0; wi < 2; wi++) {
        uint8_t *wb = P(wi ? Wu : Wg);
        size_t nb = grb * 512 * 256 / pf_blk_bytes(gt);
        for (size_t b = 0; b < nb; b++) {
            uint8_t *blk = wb + b * pf_blk_bytes(gt);
            for (int h2 = 0; h2 < (gt == PF_IQ4_XS ? 1 : 2); h2++) {
                uint16_t v; memcpy(&v, blk + 2 * h2, 2);
                v = pf_f32_to_f16((float)(pf_f16(v) / 16));
                memcpy(blk + 2 * h2, &v, 2);
            }
        }
    }
    memset(P(H), 0xFF, (size_t)(CM * 8 + 64) * 1024);   // NaN canary: every slot row must be written
    ka = new_ka();
    setk64(gu, P(ka), "X", X); setk32(gu, P(ka), "C", C); setk64(gu, P(ka), "Wgate", Wg); setk64(gu, P(ka), "Wup", Wu);
    setk64(gu, P(ka), "H", H); setk64(gu, P(ka), "einfo", ei); setk64(gu, P(ka), "slot_tok", st);
    double us_gu = run(gu, gucode, ka, gu->grid_wg, g_time);
    // check one 64-column tile per expert (rotating) plus every value of H for finiteness
    chk c = {0, 0, 0};
    int planted = 0, planted_dn = 0;
    long nonfin = 0;
    for (long i = 0; i < (long)C * 8 * 512; i++) {
        uint16_t v = ((uint16_t *)P(H))[i];
        nonfin += (v & 0x7C00) == 0x7C00;
    }
    double *G = malloc(sizeof(double) * C * 8 * 64), *U = malloc(sizeof(double) * C * 8 * 64),
           *GB = malloc(sizeof(double) * C * 8 * 64), *UB = malloc(sizeof(double) * C * 8 * 64);
    uint8_t *xg = malloc((size_t)C * 8 * K / 32 * 40);
    for (int e = 0; e < 256; e++) {
        uint32_t off = rei[2 * e], cnt = rei[2 * e + 1];
        if (!cnt) continue;
        for (uint32_t r = 0; r < cnt; r++)
            memcpy(xg + r * (K / 32 * 40), P(X) + (size_t)rst[off + r] * (K / 32 * 40), K / 32 * 40);
        int c0 = (e % 8) * 64;
        pf_ref_mm_q8(xg, cnt, K, gt, P(Wg) + ((size_t)e * 512 + c0) * grb, 64, G, 64);
        pf_ref_mm_q8(xg, cnt, K, gt, P(Wu) + ((size_t)e * 512 + c0) * grb, 64, U, 64);
        pf_ref_mm_q8_abs(xg, cnt, K, gt, P(Wg) + ((size_t)e * 512 + c0) * grb, 64, GB, 64);
        pf_ref_mm_q8_abs(xg, cnt, K, gt, P(Wu) + ((size_t)e * 512 + c0) * grb, 64, UB, 64);
        for (uint32_t m = 0; m < cnt; m++)
            for (int j = 0; j < 64; j++) {
                double g = G[m * 64 + j], u = U[m * 64 + j], sg = 1 / (1 + exp(-g)), hr = g * sg * u;
                double got = pf_f16(((uint16_t *)P(H))[(size_t)(off + m) * 512 + c0 + sigma4(j)]);
                // d h / d g <= 1.1 |u|; f16 rounding of A and W (2^-11 each, < 2e-3 of the abs sums), f16 out
                double bound = 2e-3 * (1.1 * fabs(u) * GB[m * 64 + j] + fabs(g * sg) * UB[m * 64 + j]) + 1e-3 * fabs(hr);
                if (g_plant && !planted++) hr += 3 * bound;   // one reference value off by 3 bounds
                cmp_val(&c, got, hr, bound, 1.0);
            }
    }
    printf("  %s C %d: %ld H values checked (one 64-col tile per expert), worst err/bound %.2e, %ld bad, %ld non-finite\n",
           gu->name, C, c.checked, c.worst, c.bad, nonfin);
    ok &= c.bad == 0 && nonfin == 0;
    // down (input: the GPU's H)
    ka = new_ka();
    setk64(dn, P(ka), "H", H); setk32(dn, P(ka), "C", C); setk64(dn, P(ka), "Wdown", Wd); setk64(dn, P(ka), "Ypair", Yp);
    setk64(dn, P(ka), "einfo", ei); setk64(dn, P(ka), "slot_w", sw);
    double us_dn = run(dn, dncode, ka, dn->grid_wg, g_time);
    chk c2 = {0, 0, 0};
    double *hd = malloc(sizeof(double) * 512), *wd = malloc(sizeof(double) * 512);
    for (int e = 0; e < 256; e++) {
        uint32_t off = rei[2 * e], cnt = rei[2 * e + 1];
        if (!cnt) continue;
        int c0 = (e % 16) * 128;
        for (int j = 0; j < 128; j += (e & 1) ? 1 : 3) {
            pf_dequant_row(dt, P(Wd) + ((size_t)e * 2048 + c0 + j) * drb, wd, 512);
            for (uint32_t m = 0; m < cnt; m++) {
                const uint16_t *hr = (const uint16_t *)P(H) + (size_t)(off + m) * 512;
                double r = 0, b = 0;
                for (int q = 0; q < 512; q++) {
                    double x = pf_f16(hr[sigma4(q)]);
                    r += x * wd[q];
                    b += fabs(x * wd[q]);
                }
                double wsl = rsw[off + m];
                if (g_plant && !planted_dn++) r += 4.5e-3 * b;   // one reference value off by 3 bounds
                size_t yi = (size_t)(off + m) * 2048 + c0 + j;
                double got = y16 ? pf_f16(((uint16_t *)P(Yp))[yi]) : ((float *)P(Yp))[yi];
                cmp_val(&c2, got, r * wsl, b * wsl, y16 ? 2e-3 : 1.5e-3);   // f16 Ypair: + 2^-11 |y|
            }
        }
    }
    printf("  %s C %d: %ld outputs checked, worst err/bound %.2e, %ld bad\n", dn->name, C, c2.checked, c2.worst, c2.bad);
    ok &= c2.bad == 0;
    ka = new_ka();
    setk64(ck, P(ka), "out", out); setk64(ck, P(ka), "Ypair", Yp); setk64(ck, P(ka), "tok_slot", ts);
    double us_c = run(ck, ccode, ka, C, g_time);
    long cdiff = 0;   // combine: f32 sum of the 8 slots in j order, bit-exact
    for (int t = 0; t < C; t++)
        for (int n = 0; n < 2048; n++) {
            float a = 0;
            for (int j = 0; j < 8; j++) {
                size_t yi = (size_t)rts[t * 8 + j] * 2048 + n;
                float y = y16 ? (float)pf_f16(((uint16_t *)P(Yp))[yi]) : ((float *)P(Yp))[yi];
                a = j ? a + y : y;
            }
            cdiff += ((float *)P(out))[(size_t)t * 2048 + n] != a;
        }
    printf("  %s C %d: %d outputs, %ld differ from the in-order f32 sum\n", ck->name, C, C * 2048, cdiff);
    ok &= cdiff == 0;
    if (g_time) {
        long rows = (long)C * 8;
        double fl_gu = 2.0 * rows * K * 1024, fl_dn = 2.0 * rows * 512 * 2048;
        printf("  time: gate/up %.1f us = %.2f TFLOP/s (%.0f%% of 54.3); down %.1f us = %.2f TFLOP/s (%.0f%%); combine %.1f us\n",
               us_gu, fl_gu / us_gu / 1e6, 100 * fl_gu / us_gu / 1e6 / 54.3, us_dn, fl_dn / us_dn / 1e6,
               100 * fl_dn / us_dn / 1e6 / 54.3, us_c);
    }
    free(rei); free(rst); free(rts); free(rsw); free(G); free(U); free(GB); free(UB); free(xg); free(hd); free(wd);
    return ok;
}

// --prec: end-to-end error of the iu8 MoE chain (moe_gu -> Q8_1 H -> moe_dn) and the f16 chain (moe_hgu -> f16 H
// -> moe_hdn) against float64 computed from the unquantized f32 activations and exactly dequantized weights, same
// routing, X and weights for both. Ypair checked for every slot of 24 experts on 64 down columns.
static void enq_moe(const pf_kernel *k, uint64_t code, uint64_t X, uint64_t W0, uint64_t W1, uint64_t Y, uint64_t ei,
                    uint64_t sl, int C, int gu) {
    uint64_t ka = new_ka();
    setk64(k, P(ka), gu ? "X" : "H", X); setk32(k, P(ka), "C", C);
    if (gu) { setk64(k, P(ka), "Wgate", W0); setk64(k, P(ka), "Wup", W1); setk64(k, P(ka), "H", Y); setk64(k, P(ka), "slot_tok", sl); }
    else { setk64(k, P(ka), "Wdown", W0); setk64(k, P(ka), "Ypair", Y); setk64(k, P(ka), "slot_w", sl); }
    setk64(k, P(ka), "einfo", ei);
    run(k, code, ka, k->grid_wg, 0);
}

static int test_moe_prec(const char *gt_s, const char *dt_s, int C) {
    char n[6][64];
    snprintf(n[0], 64, "pf_gemm_moe_group_c1024"); snprintf(n[1], 64, "pf_gemm_moe_gu_%s_c1024", gt_s);
    snprintf(n[2], 64, "pf_gemm_moe_dn_%s_c1024", dt_s); snprintf(n[3], 64, "pf_gemm_moe_hgu_%s_c1024", gt_s);
    snprintf(n[4], 64, "pf_gemm_moe_hdn_%s_c1024", dt_s); snprintf(n[5], 64, "pf_gemm_moe_hdn_%s_y16_c1024", dt_s);
    const pf_kernel *K5[6]; uint64_t code[6];
    for (int i = 0; i < 6; i++) { K5[i] = find(n[i]); if (!K5[i]) { printf("missing %s\n", n[i]); return 0; } code[i] = load_blob(n[i]); }
    int K = 2048, gt = K5[1]->segt[0], dt = K5[2]->segt[0];
    size_t grb = pf_row_bytes(gt, K), drb = pf_row_bytes(dt, 512);
    uint64_t ids = gpu_alloc(4 * C * 8), tw = gpu_alloc(4 * C * 8), ei = gpu_alloc(2048), st = gpu_alloc(4 * (C * 8 + 64)),
             sw = gpu_alloc(4 * (C * 8 + 64)), ts = gpu_alloc(4 * C * 8), X = gpu_alloc((size_t)C * K / 32 * 40),
             Wg = gpu_alloc(grb * 512 * 256), Wu = gpu_alloc(grb * 512 * 256), Wd = gpu_alloc(drb * 2048 * 256),
             Hq = gpu_alloc((size_t)(C * 8 + 64) * 640), Hh = gpu_alloc((size_t)(C * 8 + 64) * 1024),
             Yq = gpu_alloc((size_t)C * 8 * 2048 * 4), Yh = gpu_alloc((size_t)C * 8 * 2048 * 4),
             Y16 = gpu_alloc((size_t)C * 8 * 2048 * 2);
    routing(C, (uint32_t *)P(ids), (float *)P(tw));
    float *xf = malloc(sizeof(float) * (size_t)C * K);
    for (long i = 0; i < (long)C * K; i++) xf[i] = pf_rand_f(-2, 2) * ((pf_rand_u32() % 50) ? 1.0f : 8.0f);
    for (int r = 0; r < C; r++) pf_quant_q8_1(xf + (size_t)r * K, P(X) + (size_t)r * K / 32 * 40, K);
    pf_rand_blocks(gt, P(Wg), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(gt, P(Wu), grb * 512 * 256 / pf_blk_bytes(gt));
    pf_rand_blocks(dt, P(Wd), drb * 2048 * 256 / pf_blk_bytes(dt));
    for (int wi = 0; wi < 2; wi++) {   // |h| ~ 40 (see test_moe16)
        uint8_t *wb = P(wi ? Wu : Wg);
        size_t nb = grb * 512 * 256 / pf_blk_bytes(gt);
        for (size_t b = 0; b < nb; b++)
            for (int h2 = 0; h2 < (gt == PF_IQ4_XS ? 1 : 2); h2++) {
                uint16_t v; memcpy(&v, wb + b * pf_blk_bytes(gt) + 2 * h2, 2);
                v = pf_f32_to_f16((float)(pf_f16(v) / 16));
                memcpy(wb + b * pf_blk_bytes(gt) + 2 * h2, &v, 2);
            }
    }
    uint64_t ka = new_ka();
    setk64(K5[0], P(ka), "topk_ids", ids); setk64(K5[0], P(ka), "topk_w", tw); setk32(K5[0], P(ka), "C", C);
    setk64(K5[0], P(ka), "einfo", ei); setk64(K5[0], P(ka), "slot_tok", st); setk64(K5[0], P(ka), "slot_w", sw);
    setk64(K5[0], P(ka), "tok_slot", ts);
    run(K5[0], code[0], ka, 1, 0);
    enq_moe(K5[1], code[1], X, Wg, Wu, Hq, ei, st, C, 1);
    enq_moe(K5[2], code[2], Hq, Wd, 0, Yq, ei, sw, C, 0);
    enq_moe(K5[3], code[3], X, Wg, Wu, Hh, ei, st, C, 1);
    enq_moe(K5[4], code[4], Hh, Wd, 0, Yh, ei, sw, C, 0);
    enq_moe(K5[5], code[5], Hh, Wd, 0, Y16, ei, sw, C, 0);
    const uint32_t *E = (const uint32_t *)P(ei), *ST = (const uint32_t *)P(st);
    const float *SW = (const float *)P(sw);
    double *wg = malloc(sizeof(double) * 512 * K), *wu = malloc(sizeof(double) * 512 * K), *wd = malloc(sizeof(double) * 64 * 512);
    double h[512], se[3] = {0, 0, 0}, sr = 0, mx[3] = {0, 0, 0};
    long cnt_v = 0;
    for (int e = 0; e < 256; e += 11) {
        uint32_t off = E[2 * e], cnt = E[2 * e + 1];
        if (!cnt) continue;
        for (int r = 0; r < 512; r++) {
            pf_dequant_row(gt, P(Wg) + ((size_t)e * 512 + r) * grb, wg + (size_t)r * K, K);
            pf_dequant_row(gt, P(Wu) + ((size_t)e * 512 + r) * grb, wu + (size_t)r * K, K);
        }
        int c0 = (e % 32) * 64;
        for (int j = 0; j < 64; j++) pf_dequant_row(dt, P(Wd) + ((size_t)e * 2048 + c0 + j) * drb, wd + (size_t)j * 512, 512);
        for (uint32_t m = 0; m < cnt; m++) {
            const float *x = xf + (size_t)ST[off + m] * K;
            for (int r = 0; r < 512; r++) {
                double g = 0, u = 0;
                for (int q = 0; q < K; q++) { g += x[q] * wg[(size_t)r * K + q]; u += x[q] * wu[(size_t)r * K + q]; }
                h[r] = g / (1 + exp(-g)) * u;
            }
            for (int j = 0; j < 64; j++) {
                double y = 0, b = 0;
                for (int q = 0; q < 512; q++) { y += h[q] * wd[(size_t)j * 512 + q]; b += fabs(h[q] * wd[(size_t)j * 512 + q]); }
                y *= SW[off + m]; b *= SW[off + m];
                size_t yi = (size_t)(off + m) * 2048 + c0 + j;
                double got[3] = {((float *)P(Yq))[yi], ((float *)P(Yh))[yi], pf_f16(((uint16_t *)P(Y16))[yi])};
                for (int i = 0; i < 3; i++) {
                    double d = got[i] - y;
                    se[i] += d * d;
                    if (b > 0 && fabs(d) / b > mx[i]) mx[i] = fabs(d) / b;
                }
                sr += y * y;
                cnt_v++;
            }
        }
    }
    printf("  prec %s/%s C %d, %ld Ypair values vs float64 from f32 X: iu8 chain rel RMS %.3e, max err/sum|terms| %.3e;"
           " f16 chain rel RMS %.3e, max %.3e; f16 chain + f16 Ypair rel RMS %.3e, max %.3e\n", gt_s, dt_s, C, cnt_v,
           sqrt(se[0] / sr), mx[0], sqrt(se[1] / sr), mx[1], sqrt(se[2] / sr), mx[2]);
    free(xf); free(wg); free(wu); free(wd);
    return sqrt(se[1] / sr) <= sqrt(se[0] / sr);
}

// Shared expert on f16: pf_gemm_h16_shexp_gu (Q8_1 X -> H f16 [C][512], sigma order) then
// pf_gemm_h16a_shexp_dn (H -> Y f32 [C][2048]). H checked on sampled columns against float64 (moe_hgu's bound),
// Y against float64 from the GPU's H (moe_hdn's bound); rows past C untouched. Gate/up block scales / 16 as
// test_moe16 (|h| ~ 40). With PF_SPREC: end-to-end error of this chain and of the iu8 one it replaces
// (pf_gemm_shexp_gu -> Q8_1 -> pf_gemm_h16_shexp_dn) vs float64 from the f32 activations; pass if no worse.
static void scale_q4_0_d(uint8_t *w, size_t nblk, double f) {
    for (size_t b = 0; b < nblk; b++) {
        uint16_t v; memcpy(&v, w + 18 * b, 2);
        v = pf_f32_to_f16((float)(pf_f16(v) * f));
        memcpy(w + 18 * b, &v, 2);
    }
}
static int test_shexp16(const pf_kernel *gu, int C) {
    char dn_n[64], gi_n[64], di_n[64];
    snprintf(dn_n, sizeof dn_n, "pf_gemm_h16a_shexp_dn_c%d", gu->CMAX);
    snprintf(gi_n, sizeof gi_n, "pf_gemm_shexp_gu_c%d", gu->CMAX);
    snprintf(di_n, sizeof di_n, "pf_gemm_h16_shexp_dn_c%d", gu->CMAX);
    const pf_kernel *dn = find(dn_n), *gi = find(gi_n), *di = find(di_n);
    if (!dn || !gi || !di) { printf("  missing %s / %s / %s\n", dn_n, gi_n, di_n); return 0; }
    uint64_t gucode = load_blob(gu->name), dncode = load_blob(dn->name);
    int K = 2048, CM = gu->CMAX, ok = 1, prec = getenv("PF_SPREC") != NULL;
    size_t xrow = (size_t)K / 32 * 40, grb = pf_row_bytes(PF_Q4_0, K), drb = pf_row_bytes(PF_Q4_0, 512);
    uint64_t X = gpu_alloc(xrow * CM), Wg = gpu_alloc(grb * 512), Wu = gpu_alloc(grb * 512), Wd = gpu_alloc(drb * 2048),
             H = gpu_alloc((size_t)CM * 1024), Y = gpu_alloc((size_t)CM * 2048 * 4);
    float *xf = NULL;
    if (prec) {   // f32 activations (2% outliers x8) quantized to Q8_1, as test_dense_prec
        xf = malloc(sizeof(float) * (size_t)C * K);
        for (long i = 0; i < (long)C * K; i++) xf[i] = pf_rand_f(-2, 2) * ((pf_rand_u32() % 50) ? 1.0f : 8.0f);
        for (int r = 0; r < C; r++) pf_quant_q8_1(xf + (size_t)r * K, P(X) + (size_t)r * xrow, K);
    } else fill_q8_rows(P(X), C, K);
    pf_rand_blocks(PF_Q4_0, P(Wg), grb * 512 / 18);
    pf_rand_blocks(PF_Q4_0, P(Wu), grb * 512 / 18);
    pf_rand_blocks(PF_Q4_0, P(Wd), drb * 2048 / 18);
    scale_q4_0_d(P(Wg), grb * 512 / 18, 1.0 / 16);
    scale_q4_0_d(P(Wu), grb * 512 / 18, 1.0 / 16);
    memset(P(H), 0xFF, (size_t)CM * 1024);
    fill_sent(P(Y), (size_t)CM * 2048);
    uint64_t ka = new_ka();
    setk64(gu, P(ka), "X", X); setk32(gu, P(ka), "C", C);
    setk64(gu, P(ka), "W0", Wg); setk64(gu, P(ka), "Y0", H); setk64(gu, P(ka), "W1", Wu); setk64(gu, P(ka), "Y1", 0);
    double us_gu = run(gu, gucode, ka, gu->grid_wg, g_time);
    ka = new_ka();
    setk64(dn, P(ka), "X", H); setk32(dn, P(ka), "C", C); setk64(dn, P(ka), "W0", Wd); setk64(dn, P(ka), "Y0", Y);
    double us_dn = run(dn, dncode, ka, dn->grid_wg, g_time);
    const uint16_t *h = (const uint16_t *)P(H);
    const float *y = (const float *)P(Y);
    if (!prec) {
        chk c = {0, 0, 0}, c2 = {0, 0, 0};
        long nonfin = 0, canary = 0;
        for (long i = 0; i < (long)CM * 512; i++) {
            if (i < (long)C * 512) nonfin += (h[i] & 0x7C00) == 0x7C00;
            else canary += h[i] != 0xFFFF;
        }
        int ncol = 0, cols[512];
        for (int j = 0; j < 512; j++) if (sel_col(j, 512)) cols[ncol++] = j;
        uint8_t *wg = malloc(grb * ncol), *wu = malloc(grb * ncol);
        for (int i = 0; i < ncol; i++) {
            memcpy(wg + i * grb, P(Wg) + cols[i] * grb, grb);
            memcpy(wu + i * grb, P(Wu) + cols[i] * grb, grb);
        }
        if (g_plant) wg[5 * grb + 3] ^= 0x40;
        double *G = malloc(sizeof(double) * C * ncol), *U = malloc(sizeof(double) * C * ncol),
               *GB = malloc(sizeof(double) * C * ncol), *UB = malloc(sizeof(double) * C * ncol);
        pf_ref_mm_q8(P(X), C, K, PF_Q4_0, wg, ncol, G, ncol);
        pf_ref_mm_q8(P(X), C, K, PF_Q4_0, wu, ncol, U, ncol);
        pf_ref_mm_q8_abs(P(X), C, K, PF_Q4_0, wg, ncol, GB, ncol);
        pf_ref_mm_q8_abs(P(X), C, K, PF_Q4_0, wu, ncol, UB, ncol);
        for (int m = 0; m < C; m++)
            for (int i = 0; i < ncol; i++) {
                int j = cols[i];
                double g = G[m * ncol + i], u = U[m * ncol + i], sg = 1 / (1 + exp(-g)), hr = g * sg * u;
                double got = pf_f16(h[(size_t)m * 512 + (j & ~63) + sigma4(j & 63)]);
                double bound = 2e-3 * (1.1 * fabs(u) * GB[m * ncol + i] + fabs(g * sg) * UB[m * ncol + i]) + 1e-3 * fabs(hr);
                cmp_val(&c, got, hr, bound, 1.0);
            }
        double *wd = malloc(sizeof(double) * 512);
        for (int n = 0; n < 2048; n++) {
            if (!sel_col(n, 2048)) continue;
            pf_dequant_row(PF_Q4_0, P(Wd) + (size_t)n * drb, wd, 512);
            if (g_plant && n == 970) wd[7] = -wd[7] + 0.5;
            for (int m = 0; m < C; m++) {
                double r = 0, b = 0;
                for (int q = 0; q < 512; q++) {
                    double x = pf_f16(h[(size_t)m * 512 + (q & ~63) + sigma4(q & 63)]);
                    r += x * wd[q];
                    b += fabs(x * wd[q]);
                }
                cmp_val(&c2, y[(size_t)m * 2048 + n], r, b, 1.5e-3);
            }
        }
        for (int m = C; m < CM; m++)
            for (int n = 0; n < 2048; n += 13) { c2.checked++; if (!is_sent(&y[(size_t)m * 2048 + n])) c2.bad++; }
        printf("  C %4d: H %ld checked, worst err/bound %.2e, %ld bad, %ld non-finite, %ld canary overwritten;"
               " Y %ld checked, worst %.2e, %ld bad%s\n", C, c.checked, c.worst, c.bad, nonfin, canary, c2.checked, c2.worst,
               c2.bad, g_plant ? " (planted)" : "");
        ok = c.bad == 0 && nonfin == 0 && canary == 0 && c2.bad == 0;
        free(wg); free(wu); free(G); free(U); free(GB); free(UB); free(wd);
    } else {
        // the iu8 chain on the same X and weights: shexp_gu -> Q8_1 G (640 B rows) -> h16_shexp_dn
        uint64_t Gq = gpu_alloc((size_t)CM * 640), Yi = gpu_alloc((size_t)CM * 2048 * 4);
        ka = new_ka();
        setk64(gi, P(ka), "X", X); setk32(gi, P(ka), "C", C);
        setk64(gi, P(ka), "W0", Wg); setk64(gi, P(ka), "Y0", Gq); setk64(gi, P(ka), "W1", Wu); setk64(gi, P(ka), "Y1", 0);
        run(gi, load_blob(gi->name), ka, gi->grid_wg, 0);
        ka = new_ka();
        setk64(di, P(ka), "X", Gq); setk32(di, P(ka), "C", C); setk64(di, P(ka), "W0", Wd); setk64(di, P(ka), "Y0", Yi);
        run(di, load_blob(di->name), ka, di->grid_wg, 0);
        // float64 shared expert from the f32 activations: h = silu(x Wg) (x Wu), y = h Wd
        double *wgd = malloc(sizeof(double) * 512 * K), *wud = malloc(sizeof(double) * 512 * K), *wd = malloc(sizeof(double) * 512);
        for (int j = 0; j < 512; j++) {
            pf_dequant_row(PF_Q4_0, P(Wg) + (size_t)j * grb, wgd + (size_t)j * K, K);
            pf_dequant_row(PF_Q4_0, P(Wu) + (size_t)j * grb, wud + (size_t)j * K, K);
        }
        double mx[2] = {0, 0}, se[2] = {0, 0}, sr = 0, hmax = 0;
        double *hd = malloc(sizeof(double) * 512);
        const float *yy[2] = {y, (const float *)P(Yi)};
        for (int m = 0; m < C; m += 3) {
            for (int j = 0; j < 512; j++) {
                double g = 0, u = 0;
                for (int q = 0; q < K; q++) { g += xf[(size_t)m * K + q] * wgd[(size_t)j * K + q]; u += xf[(size_t)m * K + q] * wud[(size_t)j * K + q]; }
                hd[j] = g / (1 + exp(-g)) * u;
                hmax = fmax(hmax, fabs(hd[j]));
            }
            for (int n = 0; n < 2048; n += 7) {
                pf_dequant_row(PF_Q4_0, P(Wd) + (size_t)n * drb, wd, 512);
                double r = 0, b = 0;
                for (int q = 0; q < 512; q++) { r += hd[q] * wd[q]; b += fabs(hd[q] * wd[q]); }
                for (int v = 0; v < 2; v++) {
                    double e = fabs(yy[v][(size_t)m * 2048 + n] - r);
                    if (e / b > mx[v]) mx[v] = e / b;
                    se[v] += e * e;
                }
                sr += r * r;
            }
        }
        double rh = sqrt(se[0] / sr), ri = sqrt(se[1] / sr);
        ok = mx[0] <= 1.02 * mx[1] && rh <= 1.02 * ri;
        printf("  C %4d (max |h| %.1f): max err/sum|hw| f16 %.3e iu8 %.3e; rms rel f16 %.4e iu8 %.4e -> %s\n", C, hmax,
               mx[0], mx[1], rh, ri, ok ? "f16 no worse" : "F16 WORSE");
        free(wgd); free(wud); free(wd); free(hd); free(xf);
    }
    if (g_time)
        printf("  time C %d: gate/up %.1f us (%.2f TFLOP/s), down %.1f us (%.2f TFLOP/s)\n", C, us_gu,
               2.0 * C * K * 1024 / us_gu / 1e6, us_dn, 2.0 * C * 512 * 2048 / us_dn / 1e6);
    return ok;
}

// --prec for the dense f16 kernels: pf_gemm_h16_<x> and the iu8 pf_gemm_<x> on the same Q8_1 rows of
// random f32 activations (2% outliers x8) and the same weights, against float64 from the f32 activations and
// exactly dequantized weights. Per segment, sampled columns: max |err| / sum|x w| and rms err / rms ref.
// Pass if the f16 kernel's max and rms errors are no larger than 1.02x the iu8 kernel's.
static int test_dense_prec(const pf_kernel *kh, int C) {
    char in[64];
    const char *stem = kh->name + strlen(strstr(kh->name, "_h16o_") ? "pf_gemm_h16o_" : "pf_gemm_h16_");
    snprintf(in, sizeof in, "pf_gemm_%s", stem);
    const pf_kernel *ki = find(in);
    if (!ki) { printf("  no iu8 twin %s\n", in); return 0; }
    uint64_t ch = load_blob(kh->name), ci = load_blob(ki->name);
    int K = kh->K, ok = 1;
    size_t xrow = (size_t)K / 32 * 40;
    float *xf = malloc(sizeof(float) * (size_t)C * K);
    for (long i = 0; i < (long)C * K; i++) xf[i] = pf_rand_f(-2, 2) * ((pf_rand_u32() % 50) ? 1.0f : 8.0f);
    uint64_t X = gpu_alloc(xrow * C);
    for (int r = 0; r < C; r++) pf_quant_q8_1(xf + (size_t)r * K, P(X) + (size_t)r * xrow, K);
    uint64_t W[4], Yh[4], Yi[4];
    size_t wrb[4];
    // the iu8 twin may have more segments (gdn_in: + Q8_0 beta/alpha): every segment of both gets W and Y
    for (int s = 0; s < ki->nseg; s++) {
        if (s < kh->nseg && (kh->segt[s] != ki->segt[s] || kh->segn[s] != ki->segn[s])) { printf("  segment mismatch\n"); return 0; }
        wrb[s] = pf_row_bytes(ki->segt[s], K);
        W[s] = gpu_alloc(wrb[s] * ki->segn[s]);
        pf_rand_blocks(ki->segt[s], P(W[s]), wrb[s] * ki->segn[s] / pf_blk_bytes(ki->segt[s]));
        Yh[s] = gpu_alloc((size_t)ki->CMAX * ki->segn[s] * 4);
        Yi[s] = gpu_alloc((size_t)ki->CMAX * ki->segn[s] * 4);
    }
    for (int v = 0; v < 2; v++) {
        const pf_kernel *kk = v ? ki : kh;
        uint64_t ka = new_ka();
        setk64(kk, P(ka), "X", X);
        setk32(kk, P(ka), "C", C);
        for (int s = 0; s < kk->nseg; s++) {
            char f[8];
            snprintf(f, sizeof f, "W%d", s); setk64(kk, P(ka), f, W[s]);
            snprintf(f, sizeof f, "Y%d", s); setk64(kk, P(ka), f, v ? Yi[s] : Yh[s]);
        }
        run(kk, v ? ci : ch, ka, kk->grid_wg, 0);
    }
    double *w = malloc(sizeof(double) * K);
    for (int s = 0; s < kh->nseg; s++) {
        double mx[2] = {0, 0}, se[2] = {0, 0}, sr = 0;
        for (int j = 0; j < kh->segn[s]; j += 61) {
            pf_dequant_row(kh->segt[s], P(W[s]) + (size_t)j * wrb[s], w, K);
            for (int m = 0; m < C; m += 3) {
                double y = 0, b = 0;
                for (int q = 0; q < K; q++) { y += (double)xf[(size_t)m * K + q] * w[q]; b += fabs(xf[(size_t)m * K + q] * w[q]); }
                const float *g[2] = {(const float *)P(Yh[s]), (const float *)P(Yi[s])};
                for (int v = 0; v < 2; v++) {
                    size_t ix = (size_t)m * kh->segn[s] + j;
                    double gv = (!v && strstr(kh->name, "_h16o_")) ? pf_f16(((const uint16_t *)P(Yh[s]))[ix]) : g[v][ix];
                    double e = fabs(gv - y);
                    if (e / b > mx[v]) mx[v] = e / b;
                    se[v] += e * e;
                }
                sr += y * y;
            }
        }
        double rh = sqrt(se[0] / sr), ri = sqrt(se[1] / sr);
        int pass = mx[0] <= 1.02 * mx[1] && rh <= 1.02 * ri;
        printf("  seg %d: max err/sum|xw| f16 %.3e iu8 %.3e; rms rel f16 %.4e iu8 %.4e -> %s\n", s, mx[0], mx[1], rh, ri,
               pass ? "f16 no worse" : "F16 WORSE");
        ok &= pass;
    }
    free(w); free(xf);
    return ok;
}

static int test_dot(const pf_kernel *k, uint64_t code) {
    int C = 77, K = 2048;
    uint64_t y = gpu_alloc(4 * C), X = gpu_alloc((size_t)C * K * 4), w = gpu_alloc(K * 4);
    for (int i = 0; i < C * K; i++) ((float *)P(X))[i] = pf_rand_f(-2, 2);
    for (int i = 0; i < K; i++) ((float *)P(w))[i] = pf_rand_f(-0.1f, 0.1f);
    uint64_t ka = new_ka();
    setk64(k, P(ka), "y", y); setk64(k, P(ka), "X", X); setk64(k, P(ka), "w", w);
    run(k, code, ka, C, 0);
    chk c = {0, 0, 0};
    for (int t = 0; t < C; t++) {
        double r = 0, b = 0;
        for (int i = 0; i < K; i++) {
            double p = (double)((float *)P(X))[t * K + i] * ((float *)P(w))[i];
            r += p;
            b += fabs(p);
        }
        if (g_plant && t == 0) r += 1e-3 * b;
        cmp_val(&c, ((float *)P(y))[t], r, b, 1e-5);
    }
    printf("  C %d: worst err/bound %.2e, %ld bad\n", C, c.worst, c.bad);
    return c.bad == 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: pf_gpu <bin dir> [substr ...] [--time N] [--plant]\n"); return 2; }
    g_bindir = argv[1];
    const char *filt[32];
    int nf = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--time") && i + 1 < argc) g_time = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--plant")) g_plant = 1;
        else if (!strcmp(argv[i], "--uniform")) g_uniform = 1;
        else if (nf < 32) filt[nf++] = argv[i];
    }
    { int64_t irc = kfd_init(); if (irc <= -16 && irc >= -18) { fprintf(stderr, "queue start failed (kfd_init %lld)\n", (long long)irc); return 3; }
      if (irc < 0) { fprintf(stderr, "kfd_init failed\n"); return 2; } }
    g_code = kfd_alloc(32 << 20, VRAM_PUB | KFD_MEM_EXECUTABLE);
    g_code_cur = g_code;
    g_code_end = g_code + (32 << 20);
    g_ka = kfd_alloc(4096 * 128, GTT_COH);
    pf_rand_seed(12345);
    if (getenv("PF_PREC")) {   // precision comparison only: exit 0 if the f16 chain is no less accurate
        int C = atoi(getenv("PF_PREC")), okp = 1;
        okp &= test_moe_prec("q4k", "q5k", C);
        okp &= test_moe_prec("iq4xs", "q5k", C);
        okp &= test_moe_prec("q5k", "q6k", C);
        return okp ? 0 : 1;
    }
    int pass = 0, fail = 0;
    for (int i = 0; i < PF_NKERNELS; i++) {
        const pf_kernel *k = &PF_KERNELS[i];
        int sel = nf == 0;
        for (int f = 0; f < nf; f++) sel |= strstr(k->name, filt[f]) != NULL;
        if (!sel || k->kind == 3 || k->kind == 5 || k->kind == 6 || k->kind == 8) continue;   // gu/group/combine run inside the MoE chain
        if (k->kind == 10) continue;   // hcmix: tests/qwen4ctx/gpu_test_pfhc.c (bit-exact against the kernel chain it replaces)
        printf("%s\n", k->name);
        int ok = 1;
        if (k->kind == 11 && strstr(k->name, "h16a_")) { printf("  (run with pf_gemm_h16_shexp_gu)\n"); continue; }
        if (k->kind == 11 && strstr(k->name, "h16_shexp_gu")) {
            int C = getenv("PF_SPREC") ? atoi(getenv("PF_SPREC")) : 0;
            ok = C ? test_shexp16(k, C) : test_shexp16(k, k->CMAX) && test_shexp16(k, k->CMAX - 37);
        } else if (k->kind == 11 && getenv("PF_DPREC")) {
            ok = test_dense_prec(k, atoi(getenv("PF_DPREC")));
        } else if (k->kind == 1 || k->kind == 2 || k->kind == 11) {
            uint64_t code = load_blob(k->name);
            int Cs[2] = {k->CMAX, k->CMAX - 37};
            for (int ci = 0; ci < 2; ci++) {
                double us, by, fl;
                int r = (k->kind == 2 ? test_bf16 : test_dense)(k, code, Cs[ci], &us, &by, &fl);
                ok &= r;
                if (g_time && ci == 0)
                    printf("  time C %d: %.1f us; %.1f GB/s (%.0f%% of 256); %.2f TFLOP/s (%.0f%% of 59.4); floor %.1f us\n",
                           Cs[ci], us, by / us / 1e3, 100 * by / us / 1e3 / 256, fl / us / 1e6, 100 * fl / us / 1e6 / 59.4,
                           fmax(by / BW, fl / PEAK) * 1e6);
            }
        } else if (k->kind == 4) {
            // pair the down kernel with a gate/up kernel of the same CMAX (layer types: IQ4_XS/Q5_K, Q4_K/Q5_K, Q5_K/Q6_K)
            char gn[64];
            int cm = k->CMAX;
            snprintf(gn, sizeof gn, k->segt[0] == PF_Q6_K ? "pf_gemm_moe_gu_q5k_c%d" : "pf_gemm_moe_gu_q4k_c%d", cm);
            ok = test_moe(find(gn), k, cm) && test_moe(find(gn), k, cm - 37);
            if (k->segt[0] == PF_Q5_K) {
                snprintf(gn, sizeof gn, "pf_gemm_moe_gu_iq4xs_c%d", cm);
                ok &= test_moe(find(gn), k, cm);
            }
        } else if (k->kind == 9) {
            char gn[64];
            int cm = k->CMAX;
            const char *gus[3] = {"q4k", "iq4xs", "q5k"};
            for (int g = 0; g < 3; g++) {
                if ((k->segt[0] == PF_Q6_K) != (g == 2)) continue;
                snprintf(gn, sizeof gn, "pf_gemm_moe_hgu_%s_c%d", gus[g], cm);
                if (getenv("PF_ONLYC")) { ok &= test_moe16(find(gn), k, atoi(getenv("PF_ONLYC"))); continue; }
                ok &= test_moe16(find(gn), k, cm) && test_moe16(find(gn), k, cm - 37);
            }
        } else if (k->kind == 7) {
            ok = test_dot(k, load_blob(k->name));
        }
        if (g_plant) {
            printf("  -> %s\n", ok ? "PLANT MISSED" : "PLANT CAUGHT");
            ok = !ok;
        } else {
            printf("  -> %s\n", ok ? "PASS" : "FAIL");
        }
        ok ? pass++ : fail++;
    }
    printf("pf_gpu: %d pass, %d fail\n", pass, fail);
    return fail ? 1 : 0;
}
