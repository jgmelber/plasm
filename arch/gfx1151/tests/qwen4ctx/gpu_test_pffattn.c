/* arch/gfx1151/tests/qwen4ctx/gpu_test_pffattn.c - GPU test of pf_qsa_fattn (the fused prefill QSA attention,
 * engines/qwen4ctx/gen_pf_qsa_fattn.py) on a Halo.
 * Usage: gpu_test_pffattn <qsa_blob_dir> <pf_blob_dir> [--plant] [--time N] [r0:nrows ...]
 * Each case builds random Q, gate, K/V and sparse selections (as gpu_test_attn.c does) for rows r0 .. r0+nrows-1
 * (uniform random blocks for odd case indices, correlated top-512 sets for even ones) and runs both the decode
 * pipeline k_qsa_attn + k_qsa_combine (8 rows per launch; checked against float64 by run_halo_tests.sh) and pf_qsa_fattn (all rows in one launch). pf_qsa_fattn folds each chunk's partial into
 * running row totals where k_qsa_combine merges all 33 against the global max, so the two differ by float
 * rounding only. Checks per case:
 *   1. every output written (out prefilled with NaN), finite;
 *   2. max |fattn - pipeline| <= 2e-6 * max|out| + 1e-7;
 *   3. on sampled rows (first, last, every 61st), float64 attention computed here: the fattn error is at most
 *      2x the pipeline's error + 1e-7 * max|out| (both accumulate per 64-cell chunk; only the merge differs).
 * --plant adds 0.5 to one V value of a cell row 0 reads (cell 0 when it is dense, else its first selected
 * cell) before the fattn run only: checks 2 and 3 must fail. --time N: us per launch for each pipeline.
 * PFF_REF_BLOB=<an earlier pf_qsa_fattn.bin>: also run it and require bit-identical output (schedule rewrites).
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
    const uint32_t maxpos = 16384 + 16;
    float *K = gpu_buf((uint64_t)maxpos * 512 * 4), *V = gpu_buf((uint64_t)maxpos * 512 * 4);
    float *Q = gpu_buf((uint64_t)MAXROWS * 4096 * 4), *G = gpu_buf((uint64_t)MAXROWS * 4096 * 4);
    float *OUT[3] = {gpu_buf((uint64_t)MAXROWS * 4096 * 4), gpu_buf((uint64_t)MAXROWS * 4096 * 4),
                     gpu_buf((uint64_t)MAXROWS * 4096 * 4)};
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
                if (b0 / 8 % 64 == 63 && c_kfd_sync() < 0) die("timeout");
            }
            if (c_kfd_sync() < 0) die("timeout");
            t_ref += now_us() - t0;
        }
        uint32_t pcell = ((r0 + 1) >> 2) > 512 ? 4 * S[4] : 0;   /* a cell row 0 reads (and every dense row) */
        float saved = V[(uint64_t)pcell * 512 + 5];
        if (plant) V[(uint64_t)pcell * 512 + 5] = saved + 0.5f;
        uint8_t *kf = ka + 256 * 200;
        uint64_t *f = (uint64_t *)kf;
        f[0] = (uint64_t)Q; f[1] = (uint64_t)K; f[2] = (uint64_t)V; f[3] = (uint64_t)S;
        f[4] = (uint64_t)OUT[1]; f[5] = (uint64_t)G;
        memcpy(kf + 0x30, &r0, 4); memcpy(kf + 0x34, &nrows, 4); memcpy(kf + 0x38, &scale, 4);
        for (int rep = 0; rep < (ntime ? ntime : 1); rep++) {
            double t0 = now_us();
            c_kfd_enqueue(k_new, (uint64_t)kf, nrows * 64, 32, 0, 1);
            if (c_kfd_sync() < 0) die("timeout");
            t_new += now_us() - t0;
        }
        long abdiff = 0;
        if (k_ab) {

            uint64_t *f2 = (uint64_t *)(ka + 256 * 201);
            memcpy(f2, kf, 64);
            f2[4] = (uint64_t)OUT[2];
            memset(OUT[2], 0xFF, (uint64_t)nrows * 4096 * 4);
            gpu_run(k_ab, f2, nrows * 64, 32, 0);
            for (uint64_t i = 0; i < (uint64_t)nrows * 4096; i++) abdiff += memcmp(&OUT[1][i], &OUT[2][i], 4) != 0;
            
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
        double e_ref = 0, e_new = 0;
        for (uint32_t b = 0; b < nrows; b++) {
            if (!(b == 0 || b == nrows - 1 || b % 61 == 0)) continue;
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
                }
            }
        }
        if (plant) V[(uint64_t)pcell * 512 + 5] = saved;
        int bad = unwritten || dmax > tol || e_new > 2 * e_ref + 1e-7 * amax || abdiff;
        printf("pffattn r0=%-6u nrows=%-4u: max|out| %.3g, |fattn-pipeline| %.3g (tol %.3g), f64 err pipeline %.3g "
               "fattn %.3g, unwritten %ld -> %s", r0, nrows, amax, dmax, tol, e_ref, e_new, unwritten,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (k_ab) printf("  | vs PFF_REF_BLOB: %ld words differ", abdiff);
        if (ntime) printf("  | attn+combine %.1f us, fattn %.1f us (%.2fx)", t_ref / ntime, t_new / ntime, t_ref / t_new);
        printf("\n");
        fails += plant ? !bad : bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "PFFATTN TEST FAILED" : (plant ? "PFFATTN PLANTS CAUGHT" : "PFFATTN TEST PASSED"));
    return fails ? 1 : 0;
}
