// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* gpu_test_pfhc.c - GPU test of the fused prefill HC chain (engines/qwen4ctx/gen_pf_hc.py pf_hc_cn / pf_hc_silu and
 * pf_gemm's pf_gemm_hc_upmix) against the kernel chain it replaces (Halo only).
 * Usage: gpu_test_pfhc <dec blob dir> <translated blob dir> <prefill blob dir> <pf_gemm blob dir> <n> <mode> [plant]
 *   n rows (1..CMAX; PFHC_CM = 1024 (default), 2048 or 4096 picks the _c<CMAX> pf_gemm variants), mode 0 = norm only, 1 = combine + norm, 2 = combine with the
 *   gated shared expert + norm, 3 = combine with the shared expert only (no norm: the layer-39 / pre-PLE combine),
 *   4 / 5 = as 2 / 3 with the MoE output formed from 8 Ypair slot rows per token (old chain: pf_gemm_moe_combine_h
 *   first; new chain: pf_hc_cn's Ypair mode).
 * Old chain (prefill_qwen4.asm before): k_hc_combine, k_dec_hc_norm (xn + Q8_1), pf_gemm_hc_dn, pf_misc_rowcopy,
 *   k_dec_scale_silu, pf_gemm_hc_up (gate), k_dec_hc_pre_mix.
 * New chain: pf_hc_cn (combine + norm -> Q8_1 + rstd), pf_gemm_hc_dn, pf_hc_silu, pf_gemm_hc_upmix.
 * Both chains run on the same seeded inputs (random Q8_0 weights; activations uniform with 1 in 64 values x8);
 * every output must be EQUAL bit for bit (res_hc, xn Q8_1, the dn rows, lo Q8_1, cur, cur Q8_1), also when the new chain
 * runs as the engine's two row pieces (pf_hc_mix2). The old chain's
 * gate and cur are also checked against float64 references (so equal outputs are not equal garbage), and with
 * plant = 1 one byte of the new cur Q8_1 is flipped before the comparison, which must then fail.
 * time = N > 0: then us per chain (N back-to-back chains each) and per launch of every kernel (N launches);
 * PFHC_UPMIX=<pf_gemm blob name> swaps another upmix variant into the timed new chain (A/B); PFHC_DN=<name> runs
 * another hc_dn variant in the new chain (checked and timed).
 * Exit 0 = pass, 1 = mismatch, 2 = setup / dispatch failure. */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <time.h>
#include "qsa_gpu.h"

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define SENT 0xA5
static uint32_t CM = 1024;  /* pf_gemm variant (PFHC_CM) and buffer rows */
static char g_nb[64];
static const char *cv(const char *k) { snprintf(g_nb, sizeof g_nb, "%s_c%u", k, CM); return g_nb; }

typedef struct { const char *name; uint64_t k; void *ka; uint32_t grid, block, lds; } Disp;
static Disp g_d[16];
static uint32_t *g_qsilu[8], *g_qup[8];
static int g_nd;
static void run(const char *name, uint64_t kd, void *ka, uint32_t grid, uint32_t block, uint32_t lds) {
    g_d[g_nd++] = (Disp){name, kd, ka, grid, block, lds};
    gpu_run(kd, ka, grid, block, lds);
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static uint64_t blob(const char *dir, const char *name) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s.bin", dir, name);
    return gpu_blob(p);
}
static void fill_act(float *p, uint64_t n, float s) {
    for (uint64_t i = 0; i < n; i++) p[i] = rng_f(-s, s) * ((rng_u64() & 63) == 0 ? 8.f : 1.f);
}
/* Q8_0 rows: {f16 d, i8 q[32]} */
static void fill_q8_0(uint8_t *w, uint64_t rows, uint32_t k) {
    for (uint64_t r = 0; r < rows; r++)
        for (uint32_t b = 0; b < k / 32; b++) {
            uint8_t *blk = w + (r * (k / 32) + b) * 34;
            uint16_t d = f32_to_f16(rng_f(0.001f, 0.02f));
            memcpy(blk, &d, 2);
            for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)(int8_t)((int)(rng_u64() % 255) - 127);
        }
}
static double q8_0_dot_q8_1(const uint8_t *w, const uint8_t *x, uint32_t k) {  /* float64 of the dequantized values */
    double s = 0;
    for (uint32_t b = 0; b < k / 32; b++) {
        uint16_t dh; memcpy(&dh, w + b * 34, 2);
        float dx; memcpy(&dx, x + b * 40, 4);
        double acc = 0;
        for (int i = 0; i < 32; i++) acc += (double)(int8_t)w[b * 34 + 2 + i] * (double)(int8_t)x[b * 40 + 8 + i];
        s += acc * f16_to_f32(dh) * dx;
    }
    return s;
}
static double q8_0_abs_dot(const uint8_t *w, const uint8_t *x, uint32_t k) {
    double s = 0;
    for (uint32_t b = 0; b < k / 32; b++) {
        uint16_t dh; memcpy(&dh, w + b * 34, 2);
        float dx; memcpy(&dx, x + b * 40, 4);
        for (int i = 0; i < 32; i++)
            s += fabs((double)(int8_t)w[b * 34 + 2 + i] * (double)(int8_t)x[b * 40 + 8 + i] * f16_to_f32(dh) * dx);
    }
    return s;
}

static int cmp(const char *name, const void *a, const void *b, uint64_t rows, uint64_t row_bytes, uint64_t stride) {
    uint64_t bad = 0, first = ~0ull;
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t i = 0; i < row_bytes; i++)
            if (((const uint8_t *)a)[r * stride + i] != ((const uint8_t *)b)[r * stride + i]) {
                if (!bad) first = r * stride + i;
                bad++;
            }
    if (bad) printf("  MISMATCH %-8s %llu bytes differ (first at byte %llu)\n", name, (unsigned long long)bad,
                    (unsigned long long)first);
    else printf("  equal    %-8s %llu rows x %llu B\n", name, (unsigned long long)rows, (unsigned long long)row_bytes);
    return bad != 0;
}

int main(int argc, char **argv) {
    if (argc < 7) die("usage: gpu_test_pfhc <dec dir> <translated dir> <prefill dir> <pf_gemm dir> <n> <mode> [plant [time]]");
    uint32_t n = (uint32_t)strtoul(argv[5], 0, 0), mode = (uint32_t)strtoul(argv[6], 0, 0);
    int plant = argc > 7 && atoi(argv[7]), ntime = argc > 8 ? atoi(argv[8]) : 0;
    if (getenv("PFHC_CM")) CM = (uint32_t)atoi(getenv("PFHC_CM"));
    if (CM != 1024 && CM != 2048 && CM != 4096) die("PFHC_CM 1024, 2048 or 4096");
    if (n < 1 || n > CM || mode > 5) die("n 1..CMAX, mode 0..5");
    uint32_t gs = CM / 1024;  /* GEMM grids scale with CMAX (row groups); extra WGs exit */
    int comb = mode >= 1, shexp = mode >= 2, norm = mode != 3 && mode != 5, moe = mode >= 4;
    rng_s ^= (uint64_t)n * 0x100000001B3ull + mode * 7919u;
    gpu_init();
    uint64_t k_comb = blob(argv[2], "k_hc_combine"), k_norm = blob(argv[1], "k_dec_hc_norm");
    uint64_t k_moec = blob(argv[4], "pf_gemm_moe_combine_h");
    uint64_t k_silu_o = blob(argv[1], "k_dec_scale_silu"), k_pre = blob(argv[1], "k_dec_hc_pre_mix");
    uint64_t k_rc = blob(argv[3], "pf_misc_rowcopy"), k_cn = blob(argv[3], "pf_hc_cn"), k_silu = blob(argv[3], "pf_hc_silu");
    uint64_t k_dn = blob(argv[4], cv("pf_gemm_hc_dn")), k_up = blob(argv[4], cv("pf_gemm_hc_up"));
    uint64_t k_upmix = blob(argv[4], cv("pf_gemm_hc_upmix"));
    uint64_t k_dn2 = k_dn;   /* PFHC_DN: another hc_dn variant in the new chain (checked against the old chain's) */
    if (getenv("PFHC_DN") && *getenv("PFHC_DN")) k_dn2 = blob(argv[4], getenv("PFHC_DN"));

    /* buffers sized for CM rows (the GEMMs read up to CMAX rows of X / RES; rows >= n are never stored) */
    float *res0 = gpu_buf((uint64_t)CM * 32768), *resA = gpu_buf((uint64_t)CM * 32768), *resB = gpu_buf((uint64_t)CM * 32768);
    float *blk = gpu_buf((uint64_t)CM * 8192), *sh = gpu_buf((uint64_t)CM * 8192), *sg = gpu_buf((uint64_t)CM * 16);
    float *nw = gpu_buf(32768);
    float *injA = gpu_buf((uint64_t)CM * 2048), *injB = gpu_buf((uint64_t)CM * 1040);  /* previous mix's dn rows */
    uint8_t *wdn = gpu_buf(260ull * 8192 / 32 * 34), *wup = gpu_buf(8192ull * 256 / 32 * 34);
    float *xnA = gpu_buf((uint64_t)CM * 32768);
    uint8_t *xq[2] = {gpu_buf((uint64_t)CM * 10240), gpu_buf((uint64_t)CM * 10240)};
    float *lop[2] = {gpu_buf((uint64_t)CM * 1040), gpu_buf((uint64_t)CM * 1040)};
    float *loiA = gpu_buf((uint64_t)CM * 2048);
    uint8_t *loq[2] = {gpu_buf((uint64_t)CM * 320), gpu_buf((uint64_t)CM * 320)};
    float *gate = gpu_buf((uint64_t)CM * 32768);
    float *cur[2] = {gpu_buf((uint64_t)CM * 8192), gpu_buf((uint64_t)CM * 8192)};
    uint8_t *cq[2] = {gpu_buf((uint64_t)CM * 2560), gpu_buf((uint64_t)CM * 2560)};
    float *rstd = gpu_buf((uint64_t)CM * 16);

    fill_act(res0, (uint64_t)CM * 8192, 3.f);
    fill_act(blk, (uint64_t)CM * 2048, 0.5f);
    fill_act(sh, (uint64_t)CM * 2048, 0.5f);
    /* MoE: Ypair rows of n*8 slots (a random slot order, as the expert grouping makes) and tok_slot[t][8] */
    float *ypair = gpu_buf((uint64_t)CM * 8 * 8192);
    uint32_t *tslot = gpu_buf((uint64_t)CM * 32);
    /* f16 Ypair (pf_gemm_moe_hdn_*_y16): uniform, 1 in 64 values x8 and 1 in 64 f16 denormals */
    for (uint64_t i = 0; i < (uint64_t)CM * 8 * 2048; i++) {
        float v = rng_f(-0.2f, 0.2f);
        uint64_t r = rng_u64() & 63;
        if (r == 0) v *= 8.f;
        else if (r == 1) v *= 1e-4f;
        ((uint16_t *)ypair)[i] = f32_to_f16(v);
    }
    for (uint32_t i = 0; i < n * 8; i++) tslot[i] = i;
    for (uint32_t i = n * 8 - 1; i > 0; i--) { uint32_t j = rng_u64() % (i + 1), x = tslot[i]; tslot[i] = tslot[j]; tslot[j] = x; }
    for (uint32_t t = 0; t < CM; t++) sg[t * 4] = rng_f(-3.f, 3.f);
    for (uint32_t i = 0; i < 8192; i++) nw[i] = rng_f(0.2f, 2.f);
    for (uint32_t t = 0; t < CM; t++)
        for (int c = 0; c < 4; c++) injA[t * 512 + 256 + c] = injB[t * 260 + 256 + c] = rng_f(-6.f, 6.f);
    fill_q8_0(wdn, 260, 8192);
    fill_q8_0(wup, 8192, 256);
    memcpy(resA, res0, (uint64_t)CM * 32768);
    memcpy(resB, res0, (uint64_t)CM * 32768);
    for (int i = 0; i < 2; i++) {
        memset(xq[i], SENT, (uint64_t)CM * 10240); memset(lop[i], SENT, (uint64_t)CM * 1040);
        memset(loq[i], SENT, (uint64_t)CM * 320); memset(cur[i], SENT, (uint64_t)CM * 8192);
        memset(cq[i], SENT, (uint64_t)CM * 2560);
    }
    uint32_t *ka = gpu_kernarg();
    uint64_t *a;
#define KA(i) (a = (uint64_t *)(ka + 32 * (i)), memset(a, 0, 128), (uint32_t *)a)
    /* ---- old chain ---- */
    uint32_t *k;
    if (comb) {
        if (moe) {
            k = KA(11); a[0] = (uint64_t)blk; a[1] = (uint64_t)ypair; a[2] = (uint64_t)tslot;
            run("old pf_gemm_moe_combine_h", k_moec, k, n * 256, 256, 0);
        }
        k = KA(0); a[0] = (uint64_t)resA; a[1] = (uint64_t)blk; a[2] = (uint64_t)(injA + 256);
        a[3] = shexp ? (uint64_t)sh : 0; a[4] = (uint64_t)sg;
        run("old k_hc_combine", k_comb, k, n * 8192, 256, 0);
    }
    if (norm) {
        k = KA(1); a[0] = (uint64_t)xnA; a[1] = (uint64_t)resA; a[2] = (uint64_t)nw; k[6] = 2048; k[7] = 0x358637BDu;
        a[4] = (uint64_t)xq[0];
        run("old k_dec_hc_norm", k_norm, k, n * 4 * 256, 256, 1024);
        k = KA(2); a[0] = (uint64_t)xq[0]; k[2] = n; a[2] = (uint64_t)wdn; a[3] = (uint64_t)lop[0];
        run("old pf_gemm_hc_dn", k_dn, k, gs * 320 * 128, 128, 0);
        k = KA(3); a[0] = (uint64_t)loiA; a[1] = (uint64_t)lop[0]; k[4] = 2048; k[5] = 1040; k[6] = 1040 / 16;
        run("old rowcopy", k_rc, k, n * 256, 256, 0);
        k = KA(4); a[0] = (uint64_t)loq[0]; a[1] = (uint64_t)loiA; k[4] = 256;
        run("old k_dec_scale_silu", k_silu_o, k, n * 256, 256, 0);
        k = KA(5); a[0] = (uint64_t)loq[0]; k[2] = n; a[2] = (uint64_t)wup; a[3] = (uint64_t)gate;
        run("old pf_gemm_hc_up", k_up, k, gs * 2048 * 128, 128, 0);
        k = KA(6); a[0] = (uint64_t)cur[0]; a[1] = (uint64_t)xnA; a[2] = (uint64_t)gate; a[3] = (uint64_t)cq[0];
        run("old k_dec_hc_pre_mix", k_pre, k, n * 2048, 256, 0);
    }
    /* ---- new chain ---- */
    k = KA(7); a[0] = (uint64_t)resB; a[1] = comb ? (uint64_t)blk : 0; a[2] = (uint64_t)(injB + 256);
    a[3] = shexp ? (uint64_t)sh : 0; a[4] = (uint64_t)sg; a[5] = norm ? (uint64_t)nw : 0; a[6] = 0;
    a[7] = (uint64_t)xq[1]; a[8] = (uint64_t)rstd; k[18] = 1040;
    if (moe) { a[10] = (uint64_t)ypair; a[11] = (uint64_t)tslot; }
    run("new pf_hc_cn", k_cn, k, n * 4 * 256, 256, 1024);
    if (norm) {
        k = KA(8); a[0] = (uint64_t)xq[1]; k[2] = n; a[2] = (uint64_t)wdn; a[3] = (uint64_t)lop[1];
        run("new pf_gemm_hc_dn", k_dn2, k, gs * 320 * 128, 128, 0);   /* >= every variant's grid; extra WGs exit */
        k = KA(9); a[0] = (uint64_t)loq[1]; a[1] = (uint64_t)lop[1]; k[4] = 1040;
        run("new pf_hc_silu", k_silu, k, n * 256, 256, 0);
        k = KA(10); a[0] = (uint64_t)loq[1]; k[2] = n; a[2] = (uint64_t)wup; a[3] = (uint64_t)cur[1];
        a[4] = (uint64_t)resB; a[5] = (uint64_t)rstd; a[6] = (uint64_t)nw; a[7] = (uint64_t)cq[1];
        run("new pf_gemm_hc_upmix", k_upmix, k, gs * 2048 * 128, 128, 0);
    }
    printf("gpu_test_pfhc n %u mode %u%s\n", n, mode, plant ? " (planted)" : "");
    if (plant) cq[1][(uint64_t)(n - 1) * 2560 + 2560 - 1] ^= 0x01;
    int bad = cmp("res_hc", resA, resB, n, 32768, 32768);
    if (norm) {
        bad |= cmp("xn_q8", xq[0], xq[1], n, 10240, 10240);
        bad |= cmp("dn", lop[0], lop[1], n, 1040, 1040);
        bad |= cmp("lo_q8", loq[0], loq[1], n, 320, 320);
        bad |= cmp("cur", cur[0], cur[1], n, 8192, 8192);
        bad |= cmp("cur_q8", cq[0], cq[1], n, 2560, 2560);
        /* float64 sanity of the old chain: gate = W_up . lo_q8 and cur = 0.25 sum_c xn sigmoid(gate) */
        double wg = 0, wc = 0;
        uint64_t nbad = 0;
        for (uint32_t t = 0; t < n; t += (n > 64 ? 7 : 1))
            for (uint32_t j = 0; j < 8192; j += 13) {
                const uint8_t *wr = wup + (uint64_t)j * 272;
                double ref = q8_0_dot_q8_1(wr, loq[0] + (uint64_t)t * 320, 256);
                double e = fabs(gate[(uint64_t)t * 8192 + j] - ref) / (q8_0_abs_dot(wr, loq[0] + (uint64_t)t * 320, 256) + 1e-30);
                if (e > wg) wg = e;
                if (e > 1e-5) nbad++;
            }
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t i = 0; i < 2048; i += 5) {
                double s = 0, sa = 0;
                for (int c = 0; c < 4; c++) {
                    double g = gate[(uint64_t)t * 8192 + c * 2048 + i], x = xnA[(uint64_t)t * 8192 + c * 2048 + i];
                    s += x / (1 + exp(-g)); sa += fabs(x);
                }
                double e = fabs(cur[0][(uint64_t)t * 2048 + i] - 0.25 * s) / (0.25 * sa + 1e-30);
                if (e > wc) wc = e;
                if (e > 1e-5) nbad++;
            }
        printf("  float64: gate worst err/bound %.2e, cur worst rel err %.2e, %llu over 1e-5\n", wg, wc,
               (unsigned long long)nbad);
        bad |= nbad != 0;
    }
    if (norm && n >= 2) {
        /* the engine's row pieces (prefill_qwen4.asm pf_hc_mix2): [0, h) then [h, n), h = n/2 rounded up to 16
           rows, every kernel on row-offset pointers; must equal the old chain too */
        uint32_t h = ((n / 2) + 15) & ~15u;
        if (h >= n) h = n / 2;
        memcpy(resB, res0, (uint64_t)CM * 32768);
        memset(xq[1], SENT, (uint64_t)CM * 10240); memset(lop[1], SENT, (uint64_t)CM * 1040);
        memset(loq[1], SENT, (uint64_t)CM * 320); memset(cur[1], SENT, (uint64_t)CM * 8192);
        memset(cq[1], SENT, (uint64_t)CM * 2560);
        for (int pc = 0; pc < 2; pc++) {
            uint64_t r0 = pc ? h : 0;
            uint32_t ns = pc ? n - h : h;
            uint32_t *q = KA(40 + 4 * pc);
            a[0] = (uint64_t)resB + r0 * 32768; a[1] = comb ? (uint64_t)blk + r0 * 8192 : 0;
            a[2] = (uint64_t)(injB + 256) + r0 * 1040; a[3] = shexp ? (uint64_t)sh + r0 * 8192 : 0;
            a[4] = (uint64_t)sg + r0 * 16; a[5] = (uint64_t)nw; a[6] = 0; a[7] = (uint64_t)xq[1] + r0 * 10240;
            a[8] = (uint64_t)rstd + r0 * 16; q[18] = 1040;
            if (moe) { a[10] = (uint64_t)ypair; a[11] = (uint64_t)tslot + r0 * 32; }
            gpu_run(k_cn, q, ns * 1024, 256, 1024);
            q = KA(41 + 4 * pc); a[0] = (uint64_t)xq[1] + r0 * 10240; q[2] = ns; a[2] = (uint64_t)wdn;
            a[3] = (uint64_t)lop[1] + r0 * 1040;
            gpu_run(k_dn2, q, gs * 320 * 128, 128, 0);
            q = KA(42 + 4 * pc); a[0] = (uint64_t)loq[1] + r0 * 320; a[1] = (uint64_t)lop[1] + r0 * 1040; q[4] = 1040;
            gpu_run(k_silu, q, ns * 256, 256, 0);
            q = KA(43 + 4 * pc); a[0] = (uint64_t)loq[1] + r0 * 320; q[2] = ns; a[2] = (uint64_t)wup;
            a[3] = (uint64_t)cur[1] + r0 * 8192; a[4] = (uint64_t)resB + r0 * 32768; a[5] = (uint64_t)rstd + r0 * 16;
            a[6] = (uint64_t)nw; a[7] = (uint64_t)cq[1] + r0 * 2560;
            gpu_run(k_upmix, q, gs * 2048 * 128, 128, 0);
        }
        printf("  two row pieces (h = %u):\n", h);
        if (plant) cq[1][(uint64_t)(n - 1) * 2560 + 2560 - 1] ^= 0x01;
        bad |= cmp("res_hc", resA, resB, n, 32768, 32768);
        bad |= cmp("xn_q8", xq[0], xq[1], n, 10240, 10240);
        bad |= cmp("dn", lop[0], lop[1], n, 1040, 1040);
        bad |= cmp("lo_q8", loq[0], loq[1], n, 320, 320);
        bad |= cmp("cur", cur[0], cur[1], n, 8192, 8192);
        bad |= cmp("cur_q8", cq[0], cq[1], n, 2560, 2560);
    }
    if (ntime > 0 && getenv("PFHC_UPMIX") && *getenv("PFHC_UPMIX")) k_upmix = blob(argv[4], getenv("PFHC_UPMIX"));

    for (int ch = 0; ntime > 0 && ch < 2; ch++) {   /* whole chains back to back: cache effects between kernels */
        double t0 = now_us();
        for (int i = 0; i < ntime; i++)
            for (int d = 0; d < g_nd; d++)
                if ((g_d[d].name[0] == 'n') == ch)
                    c_kfd_enqueue(ch && !strcmp(g_d[d].name, "new pf_gemm_hc_upmix") ? k_upmix
                                  : g_d[d].k,
                                  (uint64_t)g_d[d].ka, g_d[d].grid, g_d[d].block, g_d[d].lds, 1);
        if (c_kfd_sync() < 0) gpu_hang("sync timeout");
        printf("  time %s chain %8.1f us\n", ch ? "new" : "old", (now_us() - t0) / ntime);
    }
    /* PFHC_SPLIT=S (experiment): the new chain as S sub-chunks of n/S rows each, back to back */
    int split = getenv("PFHC_SPLIT") ? atoi(getenv("PFHC_SPLIT")) : 0;
    if (ntime > 0 && norm && split > 0 && n % split == 0) {
        uint32_t ns = n / split;
        double t0 = now_us();
        for (int i = 0; i < ntime; i++)
            for (int sc = 0; sc < split; sc++) {
                uint64_t r0 = (uint64_t)sc * ns;
                uint32_t *q = KA(20 + 4 * sc);
                a[0] = (uint64_t)resB + r0 * 32768; a[1] = comb ? (uint64_t)blk + r0 * 8192 : 0;
                a[2] = (uint64_t)(injB + 256) + r0 * 1040; a[3] = shexp ? (uint64_t)sh + r0 * 8192 : 0;
                a[4] = (uint64_t)sg + r0 * 16; a[5] = (uint64_t)nw; a[6] = 0; a[7] = (uint64_t)xq[1] + r0 * 10240;
                a[8] = (uint64_t)rstd + r0 * 16; q[18] = 1040;
                if (moe) { a[10] = (uint64_t)ypair; a[11] = (uint64_t)tslot + r0 * 32; }
                uint32_t *qcn = q;
                q = KA(21 + 4 * sc); a[0] = (uint64_t)xq[1] + r0 * 10240; q[2] = ns; a[2] = (uint64_t)wdn;
                a[3] = (uint64_t)lop[1] + r0 * 1040;
                uint32_t *qdn = q;
                q = KA(22 + 4 * sc); a[0] = (uint64_t)loq[1] + r0 * 320; a[1] = (uint64_t)lop[1] + r0 * 1040; q[4] = 1040;
                g_qsilu[sc] = q;
                q = KA(23 + 4 * sc); a[0] = (uint64_t)loq[1] + r0 * 320; q[2] = ns; a[2] = (uint64_t)wup;
                a[3] = (uint64_t)cur[1] + r0 * 8192; a[4] = (uint64_t)resB + r0 * 32768; a[5] = (uint64_t)rstd + r0 * 16;
                a[6] = (uint64_t)nw; a[7] = (uint64_t)cq[1] + r0 * 2560;
                g_qup[sc] = q;
                c_kfd_enqueue(k_cn, (uint64_t)qcn, ns * 1024, 256, 1024, 1);
                c_kfd_enqueue(k_dn2, (uint64_t)qdn, gs * 320 * 128, 128, 0, 1);
                c_kfd_enqueue(k_silu, (uint64_t)g_qsilu[sc], ns * 256, 256, 0, 1);
                c_kfd_enqueue(k_upmix, (uint64_t)g_qup[sc], gs * 2048 * 128, 128, 0, 1);
            }
        if (c_kfd_sync() < 0) gpu_hang("sync timeout");
        printf("  time new chain split %d %8.1f us\n", split, (now_us() - t0) / ntime);
    }
    for (int d = 0; ntime > 0 && d < g_nd; d++) {
        Disp *x = &g_d[d];
        double t0 = now_us();
        for (int i = 0; i < ntime; i++) c_kfd_enqueue(x->k, (uint64_t)x->ka, x->grid, x->block, x->lds, 1);
        if (c_kfd_sync() < 0) gpu_hang("sync timeout");
        printf("  time %-24s %8.1f us\n", x->name, (now_us() - t0) / ntime);
    }
    c_kfd_fini();
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
