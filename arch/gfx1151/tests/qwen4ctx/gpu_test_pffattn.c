// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_pffattn.c - GPU test of pf_qsa_fattn (the fused prefill QSA attention on
 * WMMA, engines/qwen4ctx/gen_pf_qsa_fattn.py) on a Halo.
 * Usage: gpu_test_pffattn <qsa_blob_dir> <pf_blob_dir> [--plant] [--time N] [r0:nrows ...]
 * Each case builds random Q, gate, K/V and sparse selections (as gpu_test_attn.c does) for rows r0 .. r0+nrows-1
 * (uniform random blocks for odd case indices, correlated top-512 sets for even ones) and runs both the decode
 * pipeline k_qsa_attn + k_qsa_combine (8 rows per launch; checked against float64 by run_halo_tests.sh) and
 * pf_qsa_fattn (a K/V hi/lo split launch, then all rows in one launch of ceil(nrows/2) groups x 2 kv heads x 128
 * threads). pf_qsa_fattn forms
 * products from f16 hi/lo splits on WMMA (f32-class, not bit-identical). Checks per case:
 *   1. every output written (out prefilled with NaN), finite;
 *   2. max |fattn - pipeline| <= 2e-6 * max|out| + 1e-7;
 *   3. on sampled rows (first, last, every 61st; PFF_DENSE_REF=1: also every 8th), float64 attention computed
 *      here: the fattn max error is at most 3x the pipeline's + 1e-7 * max|out| (f16 hi/lo products: f32 class,
 *      RMS 1.0-1.4x; with PFF_OLD_BLOB the RMS error must be <= 1.5x the VALU kernel's for an f32-class change).
 * --plant adds 0.5 to one V value of a cell row 0 reads (cell 0 when it is dense, else its first selected
 * cell) before the fattn run only: checks 2 and 3 must fail. --time N: us per launch for each pipeline.
 * Also printed: blocks per 2-row group (the kernel's union; tiles = ceil(union/4)).
 * PFF_OLD_BLOB=<the VALU pf_qsa_fattn.bin (block 32)>: also run it; prints its float64 max / RMS error next to
 *   the new kernel's and its time.
 * PFF_REF_BLOB=<an earlier WMMA pf_qsa_fattn.bin>: also run it and require bit-identical output (schedule rewrites).
 * PFF_PROF=1 with a gen_pf_qsa_fattn.py --prof build of the kernel: per-phase cycles per wave-tile (the run's outputs are not
 *   checked: the counters overwrite some).
 * Exit 0 iff every case passes (with --plant: iff every case's plant is caught). */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <math.h>
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define NCH 33
#define MAXROWS 1024

static float kv_val(uint32_t idx, uint32_t seed) {
    uint32_t x = idx * 0x9E3779B1u + seed;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (float)((double)(x >> 8) * (1.0 / 8388608.0) - 1.0);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

typedef struct { float v; uint32_t j; } bsc_t;
static bsc_t bsc[4200];
static int bsc_cmp(const void *a, const void *b) {
    float x = ((const bsc_t *)a)->v, y = ((const bsc_t *)b)->v;
    return x > y ? -1 : x < y ? 1 : (int)((const bsc_t *)a)->j - (int)((const bsc_t *)b)->j;
}
static int u32_cmp(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

/* cells of row r (qwen4_ctx.inc cell rule) -> list, returns count */
static uint32_t row_cells(uint32_t r, const uint32_t *sel, uint32_t *cells) {
    uint32_t nv = (r + 1) >> 2, n = 0;
    if (nv <= 512) { for (uint32_t i = 0; i <= r; i++) cells[n++] = i; return n; }
    for (uint32_t i = 0; i < 512; i++) for (uint32_t c = 0; c < 4; c++) cells[n++] = 4 * sel[4 + i] + c;
    for (uint32_t i = 0; i < ((r + 1) & 3); i++) cells[n++] = 4 * nv + i;
    return n;
}

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 3) die("usage: gpu_test_pffattn <qsa_blob_dir> <pf_blob_dir> [--plant] [--time N] [r0:nrows ...]");
    int plant = 0, ntime = 0, a = 3;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defcases[] = {"0:8", "1:1", "57:3", "0:1024", "1000:64", "2040:16", "2047:1", "2050:5",
                                     "4096:1024", "4096:1024", "3000:8", "8191:13", "15360:1024", "15360:1024",
                                     "16380:3"};
    const char **cases = (const char **)argv + a;
    int ncase = argc - a;
    if (!ncase) { cases = defcases; ncase = (int)(sizeof defcases / sizeof *defcases); }
    char p[1024];
    gpu_init();
    snprintf(p, sizeof p, "%s/k_qsa_attn.bin", argv[1]);
    uint64_t k_attn = gpu_blob(p);
    snprintf(p, sizeof p, "%s/k_qsa_combine.bin", argv[1]);
    uint64_t k_comb = gpu_blob(p);
    snprintf(p, sizeof p, "%s/pf_qsa_fattn.bin", argv[2]);
    uint64_t k_new = gpu_blob(p);
    const char *refb = getenv("PFF_REF_BLOB");   /* optional A/B: an earlier pf_qsa_fattn must give the same bits */
    uint64_t k_ab = refb && *refb ? gpu_blob(refb) : 0;
    const char *oldb = getenv("PFF_OLD_BLOB");   /* optional: the VALU pf_qsa_fattn (block 32) for error / time */
    uint64_t k_old = oldb && *oldb ? gpu_blob(oldb) : 0;
    const uint32_t maxpos = 16384 + 16;
    float *K = gpu_buf((uint64_t)maxpos * 512 * 4), *V = gpu_buf((uint64_t)maxpos * 512 * 4);
    uint8_t *KSb = gpu_buf((uint64_t)(maxpos / 4 + 1) * 8192), *VSb = gpu_buf((uint64_t)(maxpos / 4 + 1) * 8192);
    float *Q = gpu_buf((uint64_t)MAXROWS * 4096 * 4), *G = gpu_buf((uint64_t)MAXROWS * 4096 * 4);
    float *OUT[4] = {gpu_buf((uint64_t)MAXROWS * 4096 * 4), gpu_buf((uint64_t)MAXROWS * 4096 * 4),
                     gpu_buf((uint64_t)MAXROWS * 4096 * 4), gpu_buf((uint64_t)MAXROWS * 4096 * 4)};
    uint32_t *S = gpu_buf((uint64_t)MAXROWS * 4096);
    uint8_t *PO = gpu_buf(8ull * 16 * NCH * 1024), *PML = gpu_buf(8ull * 16 * NCH * 8 + 512);
    uint8_t *ka = gpu_kernarg();
    uint32_t *cells = malloc(4096 * 4);
    double *sc = malloc(4096 * sizeof(double));
    int fails = 0;
    for (int ci = 0; ci < ncase; ci++) {
        uint32_t r0, nrows;
        if (sscanf(cases[ci], "%u:%u", &r0, &nrows) != 2 || nrows < 1 || nrows > MAXROWS || r0 + nrows + 4 > maxpos)
            die("bad case");
        uint32_t seed = 7 + ci;
        rng_s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0x100000001B3ull + r0);
        uint64_t npos = (uint64_t)r0 + nrows + 4;
        for (uint64_t i = 0; i < npos * 512; i++) {
            K[i] = kv_val((uint32_t)i, seed * 2 + 1);
            V[i] = kv_val((uint32_t)i, seed * 2 + 2);
        }
        for (uint32_t i = 0; i < nrows * 4096; i++) { Q[i] = rng_f(-4.f, 4.f); G[i] = rng_f(-3.f, 3.f); }
        memset(S, 0xFF, (uint64_t)nrows * 4096);
        /* selections: odd cases uniform random blocks per row; even cases the top 512 of a block score shared by
         * the rows plus a small per-row term (neighbouring rows mostly keep the same blocks, as the indexer does) */
        for (uint32_t b = 0; b < nrows; b++) {
            uint32_t r = r0 + b, nv = (r + 1) >> 2;
            if (nv <= 512) continue;
            uint32_t *row = S + b * 1024, need = 512, got = 0;
            if (ci & 1) {
                for (uint32_t j = 0; j < nv && got < 512; j++)
                    if (rng_u64() % (nv - j) < need) { row[4 + got++] = j; need--; }
            } else {
                for (uint32_t j = 0; j < nv; j++) { bsc[j].v = kv_val(j, seed) + 0.2f * kv_val(j * 4099u + r, seed + 9); bsc[j].j = j; }
                qsort(bsc, nv, sizeof *bsc, bsc_cmp);
                for (uint32_t i = 0; i < 512; i++) row[4 + i] = bsc[i].j;
                qsort(row + 4, 512, 4, u32_cmp);
            }
            row[0] = 512; row[1] = nv; row[2] = 2; row[3] = 0;
        }
        /* union statistics: blocks per group of 2 rows (the WMMA kernel's tiles = ceil(union/4)) */
        double usum = 0;
        uint32_t ugroups = 0;
        {
            static uint8_t seen[1u << 16];
            for (uint32_t g0 = 0; g0 < nrows; g0 += 2) {
                uint32_t u = 0, rmax = 0;
                for (uint32_t b = g0; b < g0 + 2 && b < nrows; b++) rmax = r0 + b;
                memset(seen, 0, rmax / 4 + 2);
                for (uint32_t b = g0; b < g0 + 2 && b < nrows; b++) {
                    uint32_t n = row_cells(r0 + b, S + b * 1024, cells);
                    for (uint32_t i = 0; i < n; i += 1) if (!seen[cells[i] / 4]) { seen[cells[i] / 4] = 1; u++; }
                }
                usum += u;
                ugroups++;
            }
        }
        float scale = 0.0625f;
        /* pipeline: k_qsa_attn + k_qsa_combine, 8 rows per launch (kernarg slots 0, 1) */
        for (int k = 0; k < 2; k++) memset(OUT[k], 0xFF, (uint64_t)nrows * 4096 * 4);
        double t_ref = 0, t_new = 0;
        for (int rep = 0; rep < (ntime ? ntime : 1); rep++) {
            double t0 = now_us();
            for (uint32_t b0 = 0; b0 < nrows; b0 += 8) {
                uint32_t nb = nrows - b0 < 8 ? nrows - b0 : 8, p0 = r0 + b0;
                uint8_t *k1 = ka + 256 * (2 * (b0 / 8 % 64)), *k2 = k1 + 256;
                uint64_t *q = (uint64_t *)k1;
                q[0] = (uint64_t)(Q + (uint64_t)b0 * 4096); q[1] = (uint64_t)K; q[2] = (uint64_t)V;
                q[3] = (uint64_t)(S + (uint64_t)b0 * 1024); q[4] = (uint64_t)PO; q[5] = (uint64_t)PML;
                memcpy(k1 + 0x30, &p0, 4); memcpy(k1 + 0x34, &nb, 4); memcpy(k1 + 0x38, &scale, 4);
                uint64_t *c = (uint64_t *)k2;
                c[0] = (uint64_t)(OUT[0] + (uint64_t)b0 * 4096); c[1] = (uint64_t)(G + (uint64_t)b0 * 4096);
                c[2] = (uint64_t)PO; c[3] = (uint64_t)PML;
                memcpy(k2 + 0x20, &p0, 4); memcpy(k2 + 0x24, &nb, 4);
                c_kfd_enqueue(k_attn, (uint64_t)k1, nb * 2 * NCH * 256, 256, 0, 1);
                c_kfd_enqueue(k_comb, (uint64_t)k2, nb * 16 * 32, 32, 0, 1);
                if (b0 / 8 % 64 == 63 && c_kfd_sync() < 0) gpu_hang("sync timeout");
            }
            if (c_kfd_sync() < 0) gpu_hang("sync timeout");
            t_ref += now_us() - t0;
        }
        uint32_t pcell = ((r0 + 1) >> 2) > 512 ? 4 * S[4] : 0;   /* a cell row 0 reads (and every dense row) */
        float saved = V[(uint64_t)pcell * 512 + 5];
        if (plant) V[(uint64_t)pcell * 512 + 5] = saved + 0.5f;
        uint8_t *kf = ka + 256 * 200;
        uint64_t *f = (uint64_t *)kf;
        f[0] = (uint64_t)Q; f[1] = (uint64_t)KSb; f[2] = (uint64_t)VSb; f[3] = (uint64_t)S;
        f[4] = (uint64_t)OUT[1]; f[5] = (uint64_t)G;
        memcpy(kf + 0x30, &r0, 4); memcpy(kf + 0x34, &nrows, 4); memcpy(kf + 0x38, &scale, 4);
        memset(kf + 0x3c, 0, 4);
        /* mode 1 launch: K/V of every block up to the last row -> f16 hi/lo (KS, VS) */
        uint8_t *kx = ka + 256 * 199;
        uint64_t *x = (uint64_t *)kx;
        uint32_t nblk = (r0 + nrows + 3) / 4, one = 1;
        memset(kx, 0, 64);
        x[0] = (uint64_t)KSb; x[1] = (uint64_t)K; x[2] = (uint64_t)V; x[3] = (uint64_t)VSb;
        memcpy(kx + 0x34, &nblk, 4); memcpy(kx + 0x3c, &one, 4);
        for (int rep = 0; rep < (ntime ? ntime : 1); rep++) {
            double t0 = now_us();
            /* in two launches, as the engine appends blocks chunk by chunk (first block at +0x30) */
            uint32_t h = nblk / 2, rest = nblk - h;
            uint8_t *ky = ka + 256 * 198;
            memcpy(ky, kx, 64);
            memcpy(kx + 0x34, &h, 4); memcpy(ky + 0x30, &h, 4); memcpy(ky + 0x34, &rest, 4);
            if (h) c_kfd_enqueue(k_new, (uint64_t)kx, h * 128, 128, 0, 1);
            c_kfd_enqueue(k_new, (uint64_t)ky, rest * 128, 128, 0, 1);
            c_kfd_enqueue(k_new, (uint64_t)kf, (nrows + 1) / 2 * 256, 128, 0, 1);
            if (c_kfd_sync() < 0) gpu_hang("sync timeout");
            t_new += now_us() - t0;
        }
        if (getenv("PFF_PROF")) {   /* --prof kernel: per-wave phase cycles at out[row 2G][head 8g][8w ..] */
            double ph[6] = {0}, tiles = 0;
            const uint32_t *ob = (const uint32_t *)OUT[1];
            for (uint32_t G = 0; G < (nrows + 1) / 2; G++)
                for (uint32_t g = 0; g < 2; g++)
                    for (uint32_t w = 0; w < 4; w++) {
                        const uint32_t *c = ob + ((uint64_t)(2 * G) * 16 + 8 * g) * 256 + 8 * w;
                        for (int k = 0; k < 6; k++) ph[k] += c[k];
                        tiles += c[6];
                    }
            printf("PROF r0=%u: cycles per wave-tile: load-wait %.0f barrier %.0f convert+prefetch %.0f QK %.0f "
                   "softmax %.0f PV+merge %.0f | tiles/WG %.1f\n", r0, ph[0] / tiles, ph[1] / tiles, ph[2] / tiles,
                   ph[3] / tiles, ph[4] / tiles, ph[5] / tiles, tiles / ((nrows + 1) / 2 * 8));
        }
        long abdiff = 0;
        if (k_ab) {

            uint64_t *f2 = (uint64_t *)(ka + 256 * 201);
            memcpy(f2, kf, 64);
            f2[4] = (uint64_t)OUT[2];
            memset(OUT[2], 0xFF, (uint64_t)nrows * 4096 * 4);
            gpu_run(k_ab, f2, (nrows + 1) / 2 * 256, 128, 0);
            for (uint64_t i = 0; i < (uint64_t)nrows * 4096; i++) abdiff += memcmp(&OUT[1][i], &OUT[2][i], 4) != 0;
            
        }
        double t_old = 0;
        if (k_old) {
            uint64_t *f3 = (uint64_t *)(ka + 256 * 202);
            memcpy(f3, kf, 64);
            f3[4] = (uint64_t)OUT[3]; f3[1] = (uint64_t)K; f3[2] = (uint64_t)V;
            memset(OUT[3], 0xFF, (uint64_t)nrows * 4096 * 4);
            for (int rep = 0; rep < (ntime ? ntime : 1); rep++) {
                double t0 = now_us();
                c_kfd_enqueue(k_old, (uint64_t)f3, nrows * 64, 32, 0, 1);
                if (c_kfd_sync() < 0) gpu_hang("sync timeout");
                t_old += now_us() - t0;
            }
        }
        /* checks */
        double amax = 0, dmax = 0;
        long unwritten = 0;
        for (uint64_t i = 0; i < (uint64_t)nrows * 4096; i++) {
            float x = OUT[0][i], y = OUT[1][i];
            if (!isfinite(x) || !isfinite(y)) { unwritten++; continue; }
            if (fabs(x) > amax) amax = fabs(x);
            if (fabs(x - y) > dmax) dmax = fabs(x - y);
        }
        double tol = 2e-6 * amax + 1e-7;
        double e_ref = 0, e_new = 0, e_old = 0, d_old = 0, q_ref = 0, q_new = 0, q_old = 0;
        long nq = 0;
        for (uint32_t b = 0; b < nrows; b++) {
            if (!(b == 0 || b == nrows - 1 || b % 61 == 0 || (getenv("PFF_DENSE_REF") && b % 8 == 3))) continue;
            uint32_t r = r0 + b, n = row_cells(r, S + b * 1024, cells);
            for (uint32_t h = 0; h < 16; h++) {
                const float *q = Q + ((uint64_t)b * 16 + h) * 256;
                uint32_t g = h / 8;
                double m = -1e300, l = 0;
                for (uint32_t i = 0; i < n; i++) {
                    const float *kk = K + (uint64_t)cells[i] * 512 + g * 256;
                    double s = 0;
                    for (int d = 0; d < 256; d++) s += (double)q[d] * kk[d];
                    sc[i] = s * scale;
                    if (sc[i] > m) m = sc[i];
                }
                for (uint32_t i = 0; i < n; i++) { sc[i] = exp(sc[i] - m); l += sc[i]; }
                for (int d = 0; d < 256; d++) {
                    double o = 0;
                    for (uint32_t i = 0; i < n; i++) {
                        double v = V[(uint64_t)cells[i] * 512 + g * 256 + d];
                        if (plant && cells[i] == pcell && g == 0 && d == 5) v = saved; /* the true value */
                        o += sc[i] * v;
                    }
                    double gt = G[((uint64_t)b * 16 + h) * 256 + d];
                    o = o / l / (1 + exp(-gt));
                    uint64_t idx = ((uint64_t)b * 16 + h) * 256 + d;
                    if (fabs(OUT[0][idx] - o) > e_ref) e_ref = fabs(OUT[0][idx] - o);
                    if (fabs(OUT[1][idx] - o) > e_new) e_new = fabs(OUT[1][idx] - o);
                    if (k_old && fabs(OUT[3][idx] - o) > e_old) e_old = fabs(OUT[3][idx] - o);
                    q_ref += (OUT[0][idx] - o) * (OUT[0][idx] - o);
                    q_new += (OUT[1][idx] - o) * (OUT[1][idx] - o);
                    if (k_old) q_old += (OUT[3][idx] - o) * (OUT[3][idx] - o);
                    nq++;
                }
            }
        }
        if (plant) V[(uint64_t)pcell * 512 + 5] = saved;
        int bad = unwritten || dmax > tol || e_new > 3 * e_ref + 1e-7 * amax || abdiff ||
                  (k_old && q_new > 1.5 * 1.5 * q_old);   /* f32-class change: RMS <= 1.5x the replaced kernel */
        printf("pffattn r0=%-6u nrows=%-4u: max|out| %.3g, |fattn-pipeline| %.3g (tol %.3g), f64 err pipeline %.3g "
               "fattn %.3g, unwritten %ld -> %s", r0, nrows, amax, dmax, tol, e_ref, e_new, unwritten,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (k_ab) printf("  | vs PFF_REF_BLOB: %ld words differ", abdiff);
        if (k_old) {
            for (uint64_t i = 0; i < (uint64_t)nrows * 4096; i++)
                if (fabs(OUT[1][i] - OUT[3][i]) > d_old) d_old = fabs(OUT[1][i] - OUT[3][i]);
            printf("  | old fattn: f64 err %.3g, |new-old| %.3g | rms err pipeline %.3g new %.3g old %.3g (new/old %.2f)",
                   e_old, d_old, sqrt(q_ref / nq), sqrt(q_new / nq), sqrt(q_old / nq), sqrt(q_new / q_old));
            if (ntime) printf(", %.1f us (new %.2fx faster)", t_old / ntime, t_old / t_new);
        }
        printf("  | union %.0f blocks/group", usum / ugroups);
        if (ntime) printf("  | attn+combine %.1f us, fattn %.1f us (%.2fx)", t_ref / ntime, t_new / ntime, t_ref / t_new);
        printf("\n");
        fails += plant ? !bad : bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "PFFATTN TEST FAILED" : (plant ? "PFFATTN PLANTS CAUGHT" : "PFFATTN TEST PASSED"));
    return fails ? 1 : 0;
}
