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
    if (kfd_sync() < 0) { fprintf(stderr, "%s: GPU timeout (stop and report; do not retry)\n", k->name); exit(3); }
    if (!reps) return 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) kfd_enqueue(code, ka, (uint32_t)nwg * k->block, k->block, k->lds, 1);
    if (kfd_sync() < 0) exit(3);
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
            if (g_plant && s == 0) ws[7 * wrb[s] + 5] ^= 0x22;
            double *R = malloc(sizeof(double) * C * nsel), *B = malloc(sizeof(double) * C * nsel);
            pf_ref_mm_q8(P(X), C, K, k->segt[s], ws, nsel, R, nsel);
            pf_ref_mm_q8_abs(P(X), C, K, k->segt[s], ws, nsel, B, nsel);
            const float *y = (const float *)P(Y[s]);
            for (int m = 0; m < C; m++)
                for (int i = 0; i < nsel; i++) cmp_val(&c, y[(size_t)m * n + cols[i]], R[m * nsel + i], B[m * nsel + i], 1e-5);
            for (int m = C; m < k->CMAX; m++)           // rows beyond C untouched
                for (int j = 0; j < n; j += 13) {
                    c.checked++;
                    if (!is_sent(&y[(size_t)m * n + j])) c.bad++;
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
    const pf_kernel *gk = find(gname), *ck = find("pf_gemm_moe_combine");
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
                cmp_val(&c2, ((float *)P(Yp))[(size_t)(off + m) * 2048 + c0 + j], r * wsl, b * wsl, 1.5e-3);
            }
        }
    }
    printf("  %s C %d: %ld outputs checked, worst err/bound %.2e, %ld bad\n", dn->name, C, c2.checked, c2.worst, c2.bad);
    ok &= c2.bad == 0;
    ka = new_ka();
    setk64(ck, P(ka), "out", out); setk64(ck, P(ka), "Ypair", Yp); setk64(ck, P(ka), "tok_slot", ts);
    double us_c = run(ck, ccode, ka, C, g_time);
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
    if (kfd_init() < 0) { fprintf(stderr, "kfd_init failed\n"); return 2; }
    g_code = kfd_alloc(32 << 20, VRAM_PUB | KFD_MEM_EXECUTABLE);
    g_code_cur = g_code;
    g_code_end = g_code + (32 << 20);
    g_ka = kfd_alloc(4096 * 128, GTT_COH);
    pf_rand_seed(12345);
    int pass = 0, fail = 0;
    for (int i = 0; i < PF_NKERNELS; i++) {
        const pf_kernel *k = &PF_KERNELS[i];
        int sel = nf == 0;
        for (int f = 0; f < nf; f++) sel |= strstr(k->name, filt[f]) != NULL;
        if (!sel || k->kind == 3 || k->kind == 5 || k->kind == 6 || k->kind == 8) continue;   // gu/group/combine run inside the MoE chain
        printf("%s\n", k->name);
        int ok = 1;
        if (k->kind == 1 || k->kind == 2) {
            uint64_t code = load_blob(k->name);
            int Cs[2] = {k->CMAX, k->CMAX - 37};
            for (int ci = 0; ci < 2; ci++) {
                double us, by, fl;
                int r = (k->kind == 1 ? test_dense : test_bf16)(k, code, Cs[ci], &us, &by, &fl);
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
