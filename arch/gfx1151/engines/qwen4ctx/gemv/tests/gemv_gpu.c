// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gemv_gpu.c - GPU harness for the gfx1151 dense GEMV kernels of the qwen4 decode (arch/gfx1151/engines/qwen4ctx/gemv).
//
// For every engine call shape: random inputs in Plasm's in-memory formats, run Plasm's translated kernel
// (k_*.bin from arch/gfx1151/translate) and the gfx1151 kernel on the same inputs, then
//   - exact: the gfx1151 output must equal the translated kernel's bit for bit (same per-lane accumulation
//     order and reduction tree), so the engine's token ids do not change;
//   - float64: both outputs are compared with a float64 reference against an error bound;
//   - untouched: output rows/tokens outside the call stay at a sentinel;
//   - BF16 with B > 1: every token equals a B = 1 run of the translated kernel (the PLE_B4 batching);
//   - planted (--plant): one weight byte of a private copy is changed; the exact check must then fail.
// q8_hc_up_mix_b4: the gfx1151 hc_up (k_gemv_q8_b4_k256, -DHC_UP_MIX) against the 3-dispatch chain it replaces
// (k_scale_silu + k_gemv_q8_b4_k256 + k_hc_pre_mix): ACT_CUR and ACT_CUR_Q8 bit-identical, float64, planted weight.
// Shapes without a gfx1151 kernel (Q8_0 hc_dn, Q5_K MTP, the plain hc_up GEMV) run the translated kernel only (float64 check, timing).
// --time N: N back-to-back dispatches with the engine's barrier (bar = 1), weights rotated over copies that
// exceed the 32 MB MALL, so the bandwidth is DRAM bandwidth (as in decode, where every weight is cold).
//
// Run: flock /tmp/qwen4-gpu.lock gemv_gpu <translated bin dir> <gfx1151 gemv bin dir> [substr ...] [--time N] [--plant]
// Build: TEST=1 ../build_gemv.sh. Exit 0 only if every selected case passes.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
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

static uint8_t *P(uint64_t va) { return (uint8_t *)(uintptr_t)va; }
static uint64_t g_code, g_code_cur, g_code_end, g_ka;
static unsigned g_ka_cur;
static int g_time = 0, g_plant = 0;

static uint64_t gpu_alloc(size_t n) {
    uint64_t v = kfd_alloc((n + 4095) & ~(size_t)4095, VRAM_PUB);
    if (!v) { fprintf(stderr, "kfd_alloc %zu failed\n", n); exit(2); }
    return v;
}
static uint64_t load_blob(const char *dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.bin", dir, name);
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
static uint64_t new_ka(void) {
    uint64_t a = g_ka + (g_ka_cur++ % 4096) * 128;
    memset(P(a), 0, 128);
    return a;
}
static void sync_or_die(const char *what) {
    if (kfd_sync() < 0) { fprintf(stderr, "%s: GPU timeout (stop and report; do not retry)\n", what); exit(4); }
}

// ---------------------------------------------------------------- deterministic inputs (splitmix64)
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint64_t rng_u64(void) {
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float rng_f(float lo, float hi) { return lo + (hi - lo) * (float)((rng_u64() >> 40) * (1.0 / 16777216.0)); }
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xFF, m = x & 0x7FFFFFu;
    int32_t ne = (int32_t)e - 127 + 15;
    if (ne <= 0) return (uint16_t)s;
    if (ne >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t r = (uint32_t)ne << 10 | m >> 13, rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (uint16_t)(s | r);
}
static double f16_to_d(uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023;
    double v = e ? ldexp(1024 + m, e - 25) : ldexp(m, -24);
    return (h & 0x8000) ? -v : v;
}
static double bf16_to_d(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

// Q8_1 activation block (40 B): f32 d, f32 s = d*sum(q), int8 q[32]  (k_quant_q8_1)
static void quant_q8_1(const float *x, uint8_t *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
        float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0;
        int sum = 0;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(x[b * 32 + j] * id);
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            dst[b * 40 + 8 + j] = (uint8_t)(int8_t)q;
            sum += q;
        }
        float s = d * (float)sum;
        memcpy(dst + b * 40, &d, 4);
        memcpy(dst + b * 40 + 4, &s, 4);
    }
}

// ---------------------------------------------------------------- weight formats and float64 references
enum { T_BF16 = 0, T_Q8 = 1, T_Q5K = 2 };
static size_t row_bytes(int t, int K) { return t == T_BF16 ? (size_t)K * 2 : t == T_Q8 ? (size_t)K / 32 * 34 : (size_t)K / 256 * 176; }
static size_t xtok_bytes(int t, int K) { return t == T_BF16 ? (size_t)K * 4 : (size_t)K / 32 * 40; }

static void fill_w(int t, uint8_t *w, int M, int K) {
    size_t rb = row_bytes(t, K);
    for (int r = 0; r < M; r++) {
        uint8_t *row = w + r * rb;
        if (t == T_BF16) {
            for (int i = 0; i < K; i++) {
                float f = rng_f(-0.08f, 0.08f) * ((rng_u64() % 61) ? 1.0f : 6.0f);
                uint32_t u; memcpy(&u, &f, 4);
                uint16_t h = (uint16_t)(u >> 16);
                memcpy(row + 2 * i, &h, 2);
            }
        } else if (t == T_Q8) {
            for (int b = 0; b < K / 32; b++) {
                uint16_t d = f32_to_f16(rng_f(0.0005f, 0.004f));
                memcpy(row + b * 34, &d, 2);
                for (int j = 0; j < 32; j++) row[b * 34 + 2 + j] = (uint8_t)(int8_t)((int)(rng_u64() % 255) - 127);
            }
        } else {
            for (int s = 0; s < K / 256; s++) {
                uint8_t *sb = row + s * 176;
                uint16_t d = f32_to_f16(rng_f(0.0002f, 0.002f)), dm = f32_to_f16(rng_f(0.0001f, 0.001f));
                memcpy(sb, &d, 2);
                memcpy(sb + 2, &dm, 2);
                for (int i = 4; i < 176; i++) sb[i] = (uint8_t)rng_u64();
            }
        }
    }
}
static void fill_x(int t, uint8_t *x, int K) {
    float *f = malloc(sizeof(float) * K);
    for (int i = 0; i < K; i++) f[i] = rng_f(-2, 2) * ((rng_u64() % 50) ? 1.0f : 8.0f);
    if (t == T_BF16) memcpy(x, f, sizeof(float) * K);
    else quant_q8_1(f, x, K);
    free(f);
}
// Q5_K scale/min of sub-block j (ggml get_scale_min_k4)
static void q5k_sm(const uint8_t *q, int j, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// float64 dot of one row with one token; *bound = sum |w_i x_i| (dequantized operands)
static double ref_dot(int t, const uint8_t *row, const uint8_t *x, int K, double *bound) {
    double acc = 0, b = 0;
    if (t == T_BF16) {
        const float *xf = (const float *)x;
        for (int i = 0; i < K; i++) {
            uint16_t h; memcpy(&h, row + 2 * i, 2);
            double p = bf16_to_d(h) * xf[i];
            acc += p; b += fabs(p);
        }
    } else if (t == T_Q8) {
        for (int bk = 0; bk < K / 32; bk++) {
            uint16_t dh; memcpy(&dh, row + bk * 34, 2);
            float dx; memcpy(&dx, x + bk * 40, 4);
            double dw = f16_to_d(dh);
            for (int j = 0; j < 32; j++) {
                double p = dw * (int8_t)row[bk * 34 + 2 + j] * ((double)dx * (int8_t)x[bk * 40 + 8 + j]);
                acc += p; b += fabs(p);
            }
        }
    } else {
        for (int s = 0; s < K / 256; s++) {
            const uint8_t *sb = row + s * 176, *sc = sb + 4, *qh = sb + 16, *qs = sb + 48;
            uint16_t dh, mh; memcpy(&dh, sb, 2); memcpy(&mh, sb + 2, 2);
            double d = f16_to_d(dh), dmin = f16_to_d(mh);
            for (int j = 0; j < 8; j++) {
                int scv, mv; q5k_sm(sc, j, &scv, &mv);
                const uint8_t *xb = x + (s * 8 + j) * 40;
                float dx; memcpy(&dx, xb, 4);
                for (int l = 0; l < 32; l++) {
                    int q = (qs[(j / 2) * 32 + l] >> (4 * (j & 1))) & 15;
                    q |= ((qh[l] >> j) & 1) << 4;
                    double w = d * scv * q - dmin * mv;
                    double p = w * ((double)dx * (int8_t)xb[8 + l]);
                    acc += p; b += fabs(p);
                }
            }
        }
    }
    *bound = b;
    return acc;
}

// ---------------------------------------------------------------- kernels and launches
// Plasm's translated kernels (ref) and their launch, as in arch/gfx1201/engines/qwen4/main.asm run_gemv_*.
typedef struct {
    const char *name;   // case name
    int t;              // weight type
    uint32_t M, K, ntok;
    uint32_t ystride, xstride;   // bytes (ntok > 1); ntok == 1: y_stride = 0
    const char *ref;    // translated blob
    const char *neu;    // gfx1151 blob (NULL: the translated kernel only, float64 check and timing)
} case_t;

static const case_t CASES[] = {
    // BF16: PLE key/value (B=4, layer 1), router (B=4 trunk, B=1 MTP), QSA indexer (B=4 trunk, B=1 MTP)
    {"bf16_ple_key_b4", T_BF16, 8192, 2048, 4, 32768, 8192, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_ple_val_b4", T_BF16, 2048, 2048, 4, 8192, 8192, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_router_b4", T_BF16, 256, 2048, 4, 1024, 8192, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_indexer_b4", T_BF16, 640, 2048, 4, 2560, 8192, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_router_b1", T_BF16, 256, 2048, 1, 0, 0, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_indexer_b1", T_BF16, 640, 2048, 1, 0, 0, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_ple_key_b1", T_BF16, 8192, 2048, 1, 0, 0, "k_gemv_bf16", "k_gemv_bf16"},
    // ABI coverage beyond the engine's calls: B = 5, 6 (MTP_K = 4, 5), odd M, K != 2048 (the block loop)
    {"bf16_abi_b5", T_BF16, 330, 2048, 5, 1600, 8448, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_abi_b6_k1152", T_BF16, 77, 1152, 6, 512, 4608, "k_gemv_bf16", "k_gemv_bf16"},
    {"bf16_abi_b1_k4096", T_BF16, 129, 4096, 1, 0, 0, "k_gemv_bf16", "k_gemv_bf16"},
    // Q8_0 hc_* (B=4 trunk): hc_dn (260/256 x 8192), hc_up (8192 x 256)
    {"q8_hc_dn260_b4", T_Q8, 260, 8192, 4, 2048, 10240, "k_gemv_q8_b4_k8192", NULL},
    {"q8_hc_dn256_b4", T_Q8, 256, 8192, 4, 2048, 10240, "k_gemv_q8_b4_k8192", NULL},
    {"q8_hc_up_b4", T_Q8, 8192, 256, 4, 32768, 320, "k_gemv_q8_b4_k256", NULL},
    // Q5_K MTP layer (B=1)
    {"q5k_eh_2048x4096", T_Q5K, 2048, 4096, 1, 0, 0, "k_gemv_q5k", NULL},
    {"q5k_hc_up_8192x256", T_Q5K, 8192, 256, 1, 0, 0, "k_gemv_q5k", NULL},
    {"q5k_hc_dn_260x8192", T_Q5K, 260, 8192, 1, 0, 0, "k_gemv_q5k", NULL},
    {"q5k_q_8192x2048", T_Q5K, 8192, 2048, 1, 0, 0, "k_gemv_q5k", NULL},
    {"q5k_kv_512x2048", T_Q5K, 512, 2048, 1, 0, 0, "k_gemv_q5k", NULL},
    {"q5k_shexp_dn_2048x512", T_Q5K, 2048, 512, 1, 0, 0, "k_gemv_q5k", NULL},
};

// grid/block/lds of the translated kernels (main.asm run_gemv_q8_b4 / run_gemv_bf16 / run_gemv_q5k)
static void ref_launch(const case_t *c, uint32_t *grid, uint32_t *block, uint32_t *lds) {
    *lds = 0;
    if (!strcmp(c->ref, "k_gemv_q8_b4_k8192")) { *grid = c->M * 256; *block = 256; *lds = 128; }
    else if (!strcmp(c->ref, "k_gemv_q8_b4_k256")) { *grid = c->M * 8; *block = 32; }
    else { *grid = c->M * 32; *block = 32; }
}
// launch of the gfx1151 kernels: they keep the launch of the kernels they replace
static void neu_launch(const case_t *c, uint32_t *grid, uint32_t *block, uint32_t *lds) {
    ref_launch(c, grid, block, lds);
}

static void set_ka(uint64_t ka, const case_t *c, uint64_t y, uint64_t w, uint64_t x) {
    uint8_t *k = P(ka);
    memcpy(k + 0x00, &y, 8);
    memcpy(k + 0x08, &w, 8);
    memcpy(k + 0x10, &x, 8);
    memcpy(k + 0x18, &c->M, 4);
    memcpy(k + 0x1C, &c->K, 4);
    uint32_t ys = c->ntok > 1 ? c->ystride : 0, xs = c->ntok > 1 ? c->xstride : 0, nt = c->ntok;
    memcpy(k + 0x20, &ys, 4);
    memcpy(k + 0x24, &xs, 4);
    memcpy(k + 0x28, &nt, 4);
}

static const uint32_t SENT = 0x7FC00123u;

static void run_once(uint64_t code, const case_t *c, int neu, uint64_t y, uint64_t w, uint64_t x) {
    uint32_t g, b, l;
    (neu ? neu_launch : ref_launch)(c, &g, &b, &l);
    uint64_t ka = new_ka();
    set_ka(ka, c, y, w, x);
    kfd_enqueue(code, ka, g, b, l, 2);
    sync_or_die(c->name);
}

// us per dispatch over n back-to-back dispatches (bar = 1, as the engine), weights rotated over ncopy buffers.
// The translated and the gfx1151 kernel (if any) alternate over 7 rounds after a warm-up of at least 150e6 ns (the GPU and
// memory clocks ramp up); the best round of each is reported.
static double t_loop(uint64_t code, const uint64_t *kas, int ncopy, uint32_t g, uint32_t b, uint32_t l, int n, const char *nm) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n; i++) kfd_enqueue(code, kas[i % ncopy], g, b, l, 1);
    sync_or_die(nm);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / n / 1e3;
}
static void time_pair(uint64_t rcode, uint64_t ncode, const case_t *c, uint64_t y, uint64_t wbase, size_t wsz, int ncopy,
                      uint64_t x, int n, double *tr, double *tn) {
    uint32_t g[2], b[2], l[2];
    ref_launch(c, &g[0], &b[0], &l[0]);
    neu_launch(c, &g[1], &b[1], &l[1]);
    uint64_t kas[64];
    for (int i = 0; i < ncopy; i++) { kas[i] = new_ka(); set_ka(kas[i], c, y, wbase + (uint64_t)i * wsz, x); }
    struct timespec w0, w1;
    clock_gettime(CLOCK_MONOTONIC, &w0);
    do {
        t_loop(rcode, kas, ncopy, g[0], b[0], l[0], 256, c->name);
        clock_gettime(CLOCK_MONOTONIC, &w1);
    } while ((w1.tv_sec - w0.tv_sec) * 1e9 + (w1.tv_nsec - w0.tv_nsec) < 150e6);
    *tr = *tn = 1e30;
    for (int rep = 0; rep < 7; rep++) {
        double u = t_loop(rcode, kas, ncopy, g[0], b[0], l[0], n, c->name);
        if (u < *tr) *tr = u;
        if (ncode) {
            u = t_loop(ncode, kas, ncopy, g[1], b[1], l[1], n, c->name);
            if (u < *tn) *tn = u;
        }
    }
}

static int test_case(const case_t *c, const char *refdir, const char *neudir) {
    size_t rb = row_bytes(c->t, c->K), wsz = ((size_t)c->M * rb + 4095) & ~(size_t)4095;
    size_t xs = c->ntok > 1 ? c->xstride : xtok_bytes(c->t, c->K);
    size_t ys = c->ntok > 1 ? c->ystride : (size_t)c->M * 4;
    int ncopy = (int)((96u << 20) / wsz) + 1;
    if (ncopy > 64) ncopy = 64;
    if (!g_time) ncopy = 1;
    uint64_t W = gpu_alloc(wsz * (ncopy + 1)), X = gpu_alloc(xs * c->ntok + 256), Y = gpu_alloc(ys * (c->ntok + 1) + 256);
    uint64_t WP = W + (uint64_t)ncopy * wsz;   // planted copy
    fill_w(c->t, P(W), c->M, c->K);
    for (int i = 1; i < ncopy; i++) memcpy(P(W + (uint64_t)i * wsz), P(W), wsz);
    for (uint32_t t = 0; t < c->ntok; t++) fill_x(c->t, P(X + t * xs), c->K);
    uint64_t rcode = load_blob(refdir, c->ref), ncode = c->neu ? load_blob(neudir, c->neu) : 0;
    size_t ysz = ys * (c->ntok + 1);
    float *yr = malloc(ysz), *yn = malloc(ysz);
    for (size_t i = 0; i < ysz / 4; i++) memcpy(P(Y) + 4 * i, &SENT, 4);
    run_once(rcode, c, 0, Y, W, X);
    memcpy(yr, P(Y), ysz);
    int ok = 1;
    if (ncode) {
        for (size_t i = 0; i < ysz / 4; i++) memcpy(P(Y) + 4 * i, &SENT, 4);
        run_once(ncode, c, 1, Y, W, X);
        memcpy(yn, P(Y), ysz);
    } else memcpy(yn, yr, ysz);
    // exact + untouched: every float of the y region (including the gaps between tokens) equal to ref
    long nexact = 0, written = 0, sent_bad = 0;
    for (size_t i = 0; i < ysz / 4; i++) {
        uint32_t a, b; memcpy(&a, yr + i, 4); memcpy(&b, yn + i, 4);
        if (a != b) nexact++;
        size_t t = (i * 4) / ys, r = ((i * 4) % ys) / 4;
        int in = t < c->ntok && r < c->M;
        if (in) written++;
        else if (b != SENT) sent_bad++;
    }
    // float64
    double worst_r = 0, worst_n = 0;
    long bad64 = 0;
    for (uint32_t t = 0; t < c->ntok; t++)
        for (uint32_t r = 0; r < c->M; r++) {
            double bound, ref = ref_dot(c->t, P(W) + r * rb, P(X + t * xs), c->K, &bound);
            double gr = yr[(t * ys) / 4 + r], gn = yn[(t * ys) / 4 + r];
            double tol = 2e-6 * bound * sqrt((double)c->K) + 1e-30;
            double er = fabs(gr - ref) / tol, en = fabs(gn - ref) / tol;
            if (!(er <= 1)) bad64++;
            if (!(en <= 1)) bad64++;
            if (er > worst_r) worst_r = er;
            if (en > worst_n) worst_n = en;
        }
    // BF16, B > 1: each token equal to a B = 1 run of the translated kernel (what PLE_B4 relies on)
    long nb1 = 0;
    if (c->t == T_BF16 && c->ntok > 1) {
        case_t c1 = *c;
        c1.ntok = 1;
        for (uint32_t t = 0; t < c->ntok; t++) {
            for (uint32_t r = 0; r < c->M; r++) memcpy(P(Y) + 4 * r, &SENT, 4);
            run_once(rcode, &c1, 0, Y, W, X + t * xs);
            nb1 += memcmp(P(Y), yr + (t * ys) / 4, (size_t)c->M * 4) != 0;
        }
        printf("  B=1 runs of the translated kernel per token: %s\n", nb1 ? "DIFFER" : "identical");
    }
    ok = nexact == 0 && sent_bad == 0 && bad64 == 0 && nb1 == 0;
    printf("%-24s M %5u K %5u B %u: exact %s (%ld/%ld differ), untouched %s, float64 %s (worst ref %.3f gfx1151 %.3f of bound)\n",
           c->name, c->M, c->K, c->ntok, nexact ? "FAIL" : "ok", nexact, written, sent_bad ? "FAIL" : "ok",
           bad64 ? "FAIL" : "ok", worst_r, worst_n);
    if (g_plant && ncode) {
        // planted failure: one weight byte changed in a private copy -> the gfx1151 output must differ from ref
        memcpy(P(WP), P(W), wsz);
        uint32_t pr = c->M / 3, pb = (uint32_t)(rb / 2) & ~1u;
        if (c->t == T_Q8) pb = 34 * (c->K / 64) + 9;          // a quant byte, not the scale
        if (c->t == T_Q5K) pb = 48 + 17;                     // qs byte of the first super-block
        P(WP)[(size_t)pr * rb + pb] ^= 0x5A;
        for (size_t i = 0; i < ysz / 4; i++) memcpy(P(Y) + 4 * i, &SENT, 4);
        run_once(ncode, c, 1, Y, WP, X);
        long d = 0, d64 = 0;
        for (size_t i = 0; i < ysz / 4; i++) { uint32_t a, b; memcpy(&a, yr + i, 4); memcpy(&b, P(Y) + 4 * i, 4); d += a != b; }
        for (uint32_t t = 0; t < c->ntok; t++) {   // the float64 check against the unchanged weights
            double bound, ref = ref_dot(c->t, P(W) + (size_t)pr * rb, P(X + t * xs), c->K, &bound);
            double g = ((float *)P(Y))[(t * ys) / 4 + pr];
            d64 += !(fabs(g - ref) <= 2e-6 * bound * sqrt((double)c->K));
        }
        printf("  planted weight change row %u: exact %s (%ld outputs differ), float64 %s (%ld)\n", pr, d ? "caught" : "MISSED", d,
               d64 ? "caught" : "missed", d64);
        if (!d) ok = 0;
    }
    if (g_time) {
        double bytes = (double)c->M * rb + (double)c->ntok * c->K * (c->t == T_BF16 ? 4 : 1.25);
        double tr, tn;
        time_pair(rcode, ncode, c, Y, W, wsz, ncopy, X, g_time, &tr, &tn);
        printf("  time ref     %7.2f us  %6.1f GB/s\n", tr, bytes / tr / 1e3);
        if (ncode) printf("  time gfx1151 %7.2f us  %6.1f GB/s  (%.2fx)\n", tn, bytes / tn / 1e3, tr / tn);
    }
    free(yr); free(yn);
    return ok;
}

// hc_up mix (-DHC_UP_MIX): one gfx1151 dispatch = Plasm's k_scale_silu + k_gemv_q8_b4_k256 + k_hc_pre_mix for the
// 4 verify tokens. Compares ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1) bit for bit with the translated 3-dispatch chain.
static int test_mix(const char *refdir, const char *neudir) {
    const uint32_t M = 8192, K = 256, B = 4;
    size_t rb = row_bytes(T_Q8, K), wsz = ((size_t)M * rb + 4095) & ~(size_t)4095;
    int ncopy = g_time ? 44 : 1;
    uint64_t W = gpu_alloc(wsz * (ncopy + 1)), WP = W + (uint64_t)ncopy * wsz;
    uint64_t LO = gpu_alloc(B * 2048), XQ = gpu_alloc(B * 320), XN = gpu_alloc(B * 32768), G = gpu_alloc(B * 32768);
    uint64_t CUR = gpu_alloc(B * 8192 + 4096), CQ = gpu_alloc(B * 2560 + 4096);
    fill_w(T_Q8, P(W), M, K);
    for (int i = 1; i < ncopy; i++) memcpy(P(W + (uint64_t)i * wsz), P(W), wsz);
    for (uint32_t i = 0; i < B * 512; i++) { float f = rng_f(-6, 6) * ((rng_u64() % 40) ? 1.0f : 5.0f); memcpy(P(LO) + 4 * i, &f, 4); }
    for (uint32_t i = 0; i < B * 8192; i++) { float f = rng_f(-3, 3); memcpy(P(XN) + 4 * i, &f, 4); }
    // DEC_DIR=<qwen4ctx/build/dec>: the reference chain uses the native k_dec_scale_silu / k_dec_hc_pre_mix that the
    // gfx1151 build swaps in (build_dec.sh) instead of the translated ones
    const char *dd = getenv("DEC_DIR");
    uint64_t sc = dd ? load_blob(dd, "k_dec_scale_silu") : load_blob(refdir, "k_scale_silu"),
             gc = load_blob(refdir, "k_gemv_q8_b4_k256"),
             pc = dd ? load_blob(dd, "k_dec_hc_pre_mix") : load_blob(refdir, "k_hc_pre_mix"),
             nc = load_blob(neudir, "k_gemv_q8_b4_k256");
    uint64_t ks = new_ka(), kg[64], kp = new_ka(), kn[64];
    uint32_t n256 = 256, ys = 32768, xs = 320, ls = 2048;
    memcpy(P(ks), &XQ, 8); memcpy(P(ks) + 8, &LO, 8); memcpy(P(ks) + 16, &n256, 4);
    memcpy(P(kp), &CUR, 8); memcpy(P(kp) + 8, &XN, 8); memcpy(P(kp) + 16, &G, 8); memcpy(P(kp) + 24, &CQ, 8);
    for (int i = 0; i <= ncopy; i++) {
        uint64_t w = W + (uint64_t)i * wsz;
        kg[i % 64] = new_ka();
        uint8_t *k = P(kg[i % 64]);
        memcpy(k, &G, 8); memcpy(k + 8, &w, 8); memcpy(k + 16, &XQ, 8); memcpy(k + 24, &M, 4); memcpy(k + 28, &K, 4);
        memcpy(k + 32, &ys, 4); memcpy(k + 36, &xs, 4); memcpy(k + 40, &B, 4);
        kn[i % 64] = new_ka();
        k = P(kn[i % 64]);
        memcpy(k, &G, 8); memcpy(k + 8, &w, 8); memcpy(k + 16, &LO, 8); memcpy(k + 24, &M, 4); memcpy(k + 28, &K, 4);
        memcpy(k + 32, &ys, 4); memcpy(k + 36, &ls, 4); memcpy(k + 40, &B, 4);
        memcpy(k + 48, &XN, 8); memcpy(k + 56, &CUR, 8); memcpy(k + 64, &CQ, 8);
    }
    size_t ncur = B * 8192, ncq = B * 2560;
    uint8_t *rc = malloc(ncur), *rq = malloc(ncq);
    memset(P(CUR), 0x5A, ncur); memset(P(CQ), 0x5A, ncq);
    kfd_enqueue(sc, ks, B * 256, 256, 0, 2);
    kfd_enqueue(gc, kg[0], M * 8, 32, 0, 1);
    kfd_enqueue(pc, kp, B * 2048, 256, 0, 1);
    sync_or_die("mix ref");
    memcpy(rc, P(CUR), ncur); memcpy(rq, P(CQ), ncq);
    memset(P(CUR), 0x5A, ncur); memset(P(CQ), 0x5A, ncq);
    kfd_enqueue(nc, kn[0], M / 128 * 256, 256, 0, 2);
    sync_or_die("mix");
    int dc = memcmp(rc, P(CUR), ncur) != 0, dq = memcmp(rq, P(CQ), ncq) != 0;
    // float64: cur[t][i] = 0.25 * sum_c xn * sigmoid(gate), gate from the float64 GEMV on the reference Q8_1 x
    double worst = 0;
    long bad = 0;
    for (uint32_t t = 0; t < B; t++)
        for (uint32_t i = 0; i < 2048; i++) {
            double acc = 0, bnd = 0;
            for (int c = 0; c < 4; c++) {
                double gb, g = ref_dot(T_Q8, P(W) + (size_t)(c * 2048 + i) * rb, P(XQ + t * 320), K, &gb);
                double x = ((float *)P(XN))[t * 8192 + c * 2048 + i], sg = 1 / (1 + exp(-g));
                acc += x * sg; bnd += fabs(x) * (sg + 1e-4 * gb);
            }
            double e = fabs(((float *)rc)[t * 2048 + i] - 0.25 * acc) / (0.25 * bnd * 1e-3 + 1e-30);
            if (!(e <= 1)) bad++;
            if (e > worst) worst = e;
        }
    printf("%-24s cur %s, cur_q8 %s (bit-identical to k_scale_silu + k_gemv_q8_b4_k256 + k_hc_pre_mix), float64 %s (worst %.3f of bound)\n",
           "q8_hc_up_mix_b4", dc ? "DIFFER" : "ok", dq ? "DIFFER" : "ok", bad ? "FAIL" : "ok", worst);
    int ok = !dc && !dq && !bad;
    if (g_plant) {
        memcpy(P(WP), P(W), wsz);
        P(WP)[(size_t)(2048 + 77) * rb + 34 * 3 + 9] ^= 0x5A;
        memcpy(P(kn[ncopy % 64]) + 8, &WP, 8);
        kfd_enqueue(nc, kn[ncopy % 64], M / 128 * 256, 256, 0, 2);
        sync_or_die("mix plant");
        int caught = memcmp(rc, P(CUR), ncur) != 0;
        printf("  planted weight change row %u: %s\n", 2048 + 77, caught ? "caught" : "MISSED");
        ok &= caught;
    }
    if (g_time) {
        double tr = 1e30, tn = 1e30;
        for (int rep = 0; rep < 8; rep++) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            for (int i = 0; i < g_time; i++) {
                kfd_enqueue(sc, ks, B * 256, 256, 0, 1);
                kfd_enqueue(gc, kg[i % ncopy], M * 8, 32, 0, 1);
                kfd_enqueue(pc, kp, B * 2048, 256, 0, 1);
            }
            sync_or_die("mix time");
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double u = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / g_time / 1e3;
            if (rep && u < tr) tr = u;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            for (int i = 0; i < g_time; i++) kfd_enqueue(nc, kn[i % ncopy], M / 128 * 256, 256, 0, 1);
            sync_or_die("mix time");
            clock_gettime(CLOCK_MONOTONIC, &t1);
            u = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / g_time / 1e3;
            if (rep && u < tn) tn = u;
        }
        printf("  time ref (3 dispatches) %7.2f us, gfx1151 (1) %7.2f us (%.2fx)\n", tr, tn, tr / tn);
    }
    free(rc); free(rq);
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gemv_gpu <translated bin dir> <gfx1151 bin dir> [substr ...] [--time N] [--plant]\n"); return 2; }
    const char *filt[32];
    int nf = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--time") && i + 1 < argc) g_time = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--plant")) g_plant = 1;
        else if (nf < 32) filt[nf++] = argv[i];
    }
    { int64_t irc = kfd_init(); if (irc <= -16 && irc >= -18) { fprintf(stderr, "queue start failed (kfd_init %lld)\n", (long long)irc); return 3; }
      if (irc < 0) { fprintf(stderr, "kfd_init failed\n"); return 2; } }
    g_code = kfd_alloc(4 << 20, VRAM_PUB | KFD_MEM_EXECUTABLE);
    g_code_cur = g_code;
    g_code_end = g_code + (4 << 20);
    g_ka = kfd_alloc(4096 * 128, GTT_COH);
    int pass = 0, fail = 0;
    for (size_t i = 0; i < sizeof CASES / sizeof CASES[0]; i++) {
        int sel = nf == 0;
        for (int f = 0; f < nf; f++) sel |= strstr(CASES[i].name, filt[f]) != NULL;
        if (!sel) continue;
        if (test_case(&CASES[i], argv[1], argv[2])) pass++; else fail++;
    }
    int selm = nf == 0;
    for (int f = 0; f < nf; f++) selm |= strstr("q8_hc_up_mix_b4", filt[f]) != NULL;
    if (selm) { if (test_mix(argv[1], argv[2])) pass++; else fail++; }
    printf("%s: %d passed, %d failed\n", fail ? "FAIL" : "PASS", pass, fail);
    return fail ? 1 : 0;
}
