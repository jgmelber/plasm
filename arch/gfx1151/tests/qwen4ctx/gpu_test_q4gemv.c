// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_q4gemv.c - GPU test and microbenchmark for the decode Q4_0 x Q8_1 GEMVs
 * (k_gemv_q4_0: one token; k_gemv_q4_0_b4_fast: B = 4 token rows) on gfx1151, through the runtime's kfd.asm.
 *
 * Inputs are random Q4_0 rows (Plasm's load-time repack format: 18-byte blocks {f16 d, u8 qs[16]}, element j in the
 * low nibble of qs[j], element j+16 in the high nibble, value = d * (nibble - 8)) and Q8_1 activations (40-byte
 * blocks {f32 d, f32 s = d * sum(q), i8 q[32]}), in the kernels' ABI (arch/gfx1201/engines/qwen4/main.asm:
 * run_gemv_q4_0, run_gemv_q4_0_b4). Two checks per shape:
 *   exact:   every output bit-identical to a CPU emulation of the gfx1201 kernels' float32 arithmetic (the same
 *            fma/mul/add sequence and the same balanced 64-leaf (B=4) / 32-leaf (B=1) summation tree), so a kernel
 *            that passes produces the engine's tokens unchanged;
 *   float64: |y - y64| <= 2e-6 * sum|terms| against a float64 reference of the dot product.
 * Every output element must be written and the guard words after y untouched. --plant corrupts one weight block
 * scale on the GPU copy after the references are computed; the run then passes only if both checks catch it.
 *
 * Timing (--time N): best of 5 rounds of N back-to-back dispatches with the engine's barrier (bar=1), cycling through copies of W that
 * together exceed the 32 MB MALL, so W streams from DRAM as in the engine. Reports us/call and W GB/s.
 *
 * Usage: gpu_test_q4gemv [--b1] [--time N] [--plant] [--shapes M:K,...] <blob> <rows_per_wg> <block_threads>
 *   B=4 ABI (default): kernarg {y, W, x, M, K, y_stride, x_stride}, B=1 ABI (--b1): {y, W, x, M, K}.
 *   Grid = ceil(M / rows_per_wg) workgroups of block_threads (the engine: b4_fast 1 / 64, gemv_q4_0 4 / 32).
 * Exit 0 iff every shape passes (with --plant: iff every planted failure is caught).
 * Run under the GPU lock: flock -w 3600 /tmp/qwen4-gpu.lock <build>/gpu_test_q4gemv ... */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <math.h>
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define SENT 0x7FC0DEADu
#define GUARD 64
#define POOL_BYTES (384ull << 20)

static int g_b1 = 0, g_time = 0, g_plant = 0;

static inline float h2f(const uint8_t *p) { return f16_to_f32((uint16_t)(p[0] | (p[1] << 8))); }
static inline float rdf(const uint8_t *p) { float f; memcpy(&f, p, 4); return f; }

/* integer dot of Q4_0 block nibbles with Q8_1 qs over element subset: B=4 uses all 32 elements;
 * B=1 lane sub-block s uses elements 4s..4s+3 (low nibbles) and 16+4s..16+4s+3 (high nibbles) */
static int dot_q4q8(const uint8_t *wq, const int8_t *xq, int j0, int nj) {
    int acc = 0;
    for (int j = j0; j < j0 + nj; j++) acc += (wq[j] & 15) * xq[j] + (wq[j] >> 4) * xq[j + 16];
    return acc;
}

/* float32 emulation of k_gemv_q4_0_b4_fast (gfx1201): leaf b (0..63) = fma chain over blocks b, b+64, ...
 * of dw * fma(-8, sx, dx * float(dot)); y = balanced binary tree over the 64 leaves in block order */
static float emu_b4(const uint8_t *wrow, const uint8_t *xt, int K) {
    float leaf[64];
    int nb = K / 32;
    for (int b = 0; b < 64; b++) {
        float acc = 0.0f;
        for (int blk = b; blk < nb; blk += 64) {
            const uint8_t *w = wrow + (size_t)blk * 18, *x = xt + (size_t)blk * 40;
            float fv = (float)dot_q4q8(w + 2, (const int8_t *)(x + 8), 0, 16);
            fv = rdf(x) * fv;
            fv = fmaf(-8.0f, rdf(x + 4), fv);
            acc = fmaf(h2f(w), fv, acc);
        }
        leaf[b] = acc;
    }
    for (int n = 64; n > 1; n /= 2)
        for (int i = 0; i < n / 2; i++) leaf[i] = leaf[2 * i] + leaf[2 * i + 1];
    return leaf[0];
}

/* float32 emulation of k_gemv_q4_0 (gfx1201): lane L = 4g + s (g = block in a group of 8, s = sub-block);
 * leaf L = fma chain over blocks g, g+8, ... of dw * fma(-2, sx, dx * float(dot over 8 elements));
 * y = balanced binary tree over the 32 leaves in lane order */
static float emu_b1(const uint8_t *wrow, const uint8_t *x0, int K) {
    float leaf[32];
    int nb = K / 32;
    for (int L = 0; L < 32; L++) {
        int g = L >> 2, s = L & 3;
        float acc = 0.0f;
        for (int blk = g; blk < nb; blk += 8) {
            const uint8_t *w = wrow + (size_t)blk * 18, *x = x0 + (size_t)blk * 40;
            float fv = (float)dot_q4q8(w + 2, (const int8_t *)(x + 8), 4 * s, 4);
            fv = rdf(x) * fv;
            fv = fmaf(-2.0f, rdf(x + 4), fv);
            acc = fmaf(h2f(w), fv, acc);
        }
        leaf[L] = acc;
    }
    for (int n = 32; n > 1; n /= 2)
        for (int i = 0; i < n / 2; i++) leaf[i] = leaf[2 * i] + leaf[2 * i + 1];
    return leaf[0];
}

/* float64 reference and the magnitude scale for its tolerance */
static double ref64(const uint8_t *wrow, const uint8_t *xt, int K, double *sumabs) {
    double acc = 0, sa = 0;
    for (int blk = 0; blk < K / 32; blk++) {
        const uint8_t *w = wrow + (size_t)blk * 18, *x = xt + (size_t)blk * 40;
        double dw = h2f(w), dx = rdf(x);
        for (int j = 0; j < 16; j++) {
            double t0 = dw * dx * (double)((w[2 + j] & 15) - 8) * (double)((const int8_t *)(x + 8))[j];
            double t1 = dw * dx * (double)((w[2 + j] >> 4) - 8) * (double)((const int8_t *)(x + 8))[j + 16];
            acc += t0 + t1;
            sa += fabs(t0) + fabs(t1);
        }
        /* the kernels use s = d * sum(q) (exact for the generator below up to float rounding of s) */
        double qs = 0;
        for (int j = 0; j < 32; j++) qs += ((const int8_t *)(x + 8))[j];
        double corr = dw * (8.0 * dx * qs - 8.0 * (double)rdf(x + 4));
        acc += corr;
    }
    *sumabs = sa;
    return acc;
}

static void quant_q8_1(const float *v, uint8_t *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[b * 32 + j]));
        float d = amax / 127.0f, inv = amax > 0 ? 127.0f / amax : 0.0f;
        int8_t q[32];
        int sum = 0;
        for (int j = 0; j < 32; j++) {
            float r = nearbyintf(v[b * 32 + j] * inv);
            r = r > 127 ? 127 : (r < -127 ? -127 : r);
            q[j] = (int8_t)r;
            sum += q[j];
        }
        float s = d * (float)sum;
        uint8_t *o = dst + (size_t)b * 40;
        memcpy(o, &d, 4);
        memcpy(o + 4, &s, 4);
        memcpy(o + 8, q, 32);
    }
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

typedef struct { uint64_t y, w, x; uint32_t m, k, ys, xs; } ka_t;

static int run_shape(uint64_t desc, int rows_per_wg, int block, int M, int K, uint8_t *pool, uint8_t *xg,
                     uint32_t *yg, uint8_t *kapage) {
    int B = g_b1 ? 1 : 4;
    size_t wbytes = (size_t)M * K / 32 * 18, xstride = (size_t)K / 32 * 40;
    size_t ncopy = POOL_BYTES / wbytes;
    if (ncopy < 1) ncopy = 1;
    if (ncopy > 256) ncopy = 256;
    rng_s = 0x51ED270B1D3A11ull ^ ((uint64_t)M << 20) ^ (uint64_t)K;
    /* W: scales ~ 1e-3..2e-2 (signed), random nibbles */
    for (size_t r = 0; r < (size_t)M; r++)
        for (int b = 0; b < K / 32; b++) {
            uint8_t *blk = pool + r * (K / 32) * 18 + (size_t)b * 18;
            uint16_t h = f32_to_f16(rng_f(1e-3f, 2e-2f) * ((rng_u64() & 1) ? -1.0f : 1.0f));
            blk[0] = (uint8_t)h;
            blk[1] = (uint8_t)(h >> 8);
            for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)rng_u64();
        }
    float *xf = malloc(sizeof(float) * K);
    for (int t = 0; t < B; t++) {
        for (int i = 0; i < K; i++) xf[i] = rng_f(-2.0f, 2.0f) * ((rng_u64() % 50) ? 1.0f : 8.0f);
        quant_q8_1(xf, xg + t * xstride, K);
    }
    free(xf);
    /* references */
    float *emu = malloc(sizeof(float) * B * M);
    double *r64 = malloc(sizeof(double) * B * M), *sab = malloc(sizeof(double) * B * M);
    for (int t = 0; t < B; t++)
        for (int r = 0; r < M; r++) {
            const uint8_t *wr = pool + (size_t)r * (K / 32) * 18, *xt = xg + t * xstride;
            emu[t * M + r] = g_b1 ? emu_b1(wr, xt, K) : emu_b4(wr, xt, K);
            r64[t * M + r] = ref64(wr, xt, K, &sab[t * M + r]);
        }
    for (size_t c = 1; c < ncopy; c++) memcpy(pool + c * wbytes, pool, wbytes);
    if (g_plant) { /* double one block scale of row 7 (f16 exponent + 1) */
        uint8_t *blk = pool + 7 * (K / 32) * 18 + 3 * 18;
        uint16_t h = (uint16_t)(blk[0] | (blk[1] << 8));
        h = (uint16_t)(h + 0x400);
        blk[0] = (uint8_t)h;
        blk[1] = (uint8_t)(h >> 8);
    }
    for (size_t i = 0; i < (size_t)B * M + GUARD; i++) yg[i] = SENT;
    uint32_t nwg = (uint32_t)((M + rows_per_wg - 1) / rows_per_wg);
    for (size_t c = 0; c < ncopy; c++) {
        ka_t *ka = (ka_t *)(kapage + c * 64);
        ka->y = (uint64_t)yg;
        ka->w = (uint64_t)(pool + c * wbytes);
        ka->x = (uint64_t)xg;
        ka->m = (uint32_t)M;
        ka->k = (uint32_t)K;
        ka->ys = (uint32_t)M * 4;
        ka->xs = (uint32_t)xstride;
    }
    gpu_run(desc, kapage, nwg * block, block, 0);
    long bad_exact = 0, bad64 = 0, unwritten = 0, guard = 0;
    double worst = 0;
    for (int i = 0; i < B * M; i++) {
        float g;
        memcpy(&g, &yg[i], 4);
        if (yg[i] == SENT) { unwritten++; continue; }
        if (memcmp(&g, &emu[i], 4)) {
            if (bad_exact < 3) fprintf(stderr, "  exact mismatch t%d r%d: gpu %.9g emu %.9g\n", i / M, i % M, g, emu[i]);
            bad_exact++;
        }
        double e = fabs((double)g - r64[i]) / (sab[i] + 1e-30);
        if (e > worst) worst = e;
        if (!(e <= 2e-6)) bad64++;
    }
    for (int i = 0; i < GUARD; i++) guard += yg[B * M + i] != SENT;
    int fail = bad_exact || bad64 || unwritten || guard;
    printf("%s M=%-6d K=%-5d B=%d: exact-mismatch %ld, f64-fail %ld (worst rel %.2e), unwritten %ld, guard %ld -> %s",
           g_b1 ? "b1" : "b4", M, K, B, bad_exact, bad64, worst, unwritten, guard,
           g_plant ? (bad_exact && bad64 ? "PLANT CAUGHT" : "PLANT MISSED") : (fail ? "FAIL" : "PASS"));
    if (g_time) {
        c_kfd_enqueue(desc, (uint64_t)kapage, nwg * block, block, 0, 1);
        if (c_kfd_sync() < 0) gpu_hang("sync timeout");
        double us = 1e30; /* best of 5 rounds of N dispatches */
        for (int round = 0; round < 5; round++) {
            double t0 = now_us();
            for (int i = 0; i < g_time; i++)
                c_kfd_enqueue(desc, (uint64_t)(kapage + (i % ncopy) * 64), nwg * block, block, 0, 1);
            if (c_kfd_sync() < 0) gpu_hang("sync timeout");
            double t = (now_us() - t0) / g_time;
            if (t < us) us = t;
        }
        printf("  | %.2f us  %.1f GB/s (W, %zu copies)", us, wbytes / us / 1e3, ncopy);
    }
    printf("\n");
    free(emu); free(r64); free(sab);
    return g_plant ? !(bad_exact && bad64) : fail;
}

int main(int argc, char **argv) {
    const char *shapes = NULL;
    int a = 1;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--b1")) g_b1 = 1;
        else if (!strcmp(argv[a], "--plant")) g_plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) g_time = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--shapes") && a + 1 < argc) shapes = argv[++a];
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    if (argc - a != 3) {
        fprintf(stderr, "usage: gpu_test_q4gemv [--b1] [--time N] [--plant] [--shapes M:K,...] <blob> <rows_per_wg> <block>\n");
        return 2;
    }
    const char *blob = argv[a];
    int rows_per_wg = atoi(argv[a + 1]), block = atoi(argv[a + 2]);
    if (!shapes) /* the engine's Q4_0 trunk shapes (K=512 only on the B=1 path) */
        shapes = g_b1 ? "12288:2048,2048:4096,8192:2048,512:2048,2048:512" : "12288:2048,2048:4096,8192:2048,512:2048";
    gpu_init();
    uint64_t desc = gpu_blob(blob);
    uint8_t *pool = gpu_buf(POOL_BYTES);
    uint8_t *xg = gpu_buf(4 * 8192 / 32 * 40 + 4096);
    uint32_t *yg = gpu_buf(4 * 262144 * 4 + GUARD * 4);
    uint8_t *kapage = gpu_kernarg();
    int fails = 0;
    char buf[512];
    snprintf(buf, sizeof buf, "%s", shapes);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        int M, K;
        if (sscanf(tok, "%d:%d", &M, &K) != 2 || M <= 0 || K <= 0 || K % 256 || M > 262144 || K > 8192) {
            fprintf(stderr, "bad shape %s\n", tok);
            return 2;
        }
        fails += run_shape(desc, rows_per_wg, block, M, K, pool, xg, yg, kapage);
    }
    c_kfd_fini();
    printf("%s\n", fails ? "Q4GEMV TEST FAILED" : (g_plant ? "Q4GEMV PLANTS CAUGHT" : "Q4GEMV TEST PASSED"));
    return fails ? 1 : 0;
}
