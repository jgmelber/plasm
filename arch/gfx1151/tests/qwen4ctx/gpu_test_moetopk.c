// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_moetopk.c - GPU test of pf_moe_topk (engines/qwen4ctx/gen_pf_route.py)
 * against Plasm's k_moe_router (translated blob, one 256-thread workgroup per row) on a Halo: topk_ids and topk_w
 * must be identical bit for bit. Logits: random normal rows, plus rows with ties at the top, all-equal rows and
 * rows with repeated values. --plant flips one logit of row 3 for the new kernel only (must be caught).
 * --time N: us per call of each kernel.
 * --dedup-ref: the reference blob is the native decode router k_dec_router_dedup (engines/qwen4ctx/dec_router_dedup.s,
 * built by build_dec.sh; the same bits as k_moe_router, run_dec_tests.sh), run 4 rows per dispatch without the
 * dedup tables, so the test needs no translated kernel (the gate's mode).
 * Usage: gpu_test_moetopk <k_moe_router.bin | k_dec_router_dedup.bin> <pf_moe_topk.bin> [--dedup-ref] [--plant]
 *        [--time N] [C ...] */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <math.h>
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define CMAX 16384

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static float nrm(void) {
    float u = rng_f(1e-7f, 1.f), v = rng_f(0.f, 1.f);
    return sqrtf(-2.f * logf(u)) * cosf(6.2831853f * v);
}

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 3) die("usage: gpu_test_moetopk <k_moe_router.bin | k_dec_router_dedup.bin> <pf_moe_topk.bin> [--dedup-ref] [--plant] [--time N] [C ...]");
    int plant = 0, ntime = 0, dedup = 0, a = 3;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--dedup-ref")) dedup = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defn[] = {"1", "7", "8", "9", "100", "1024", "2048", "4096", "16384"};
    const char **ns = (const char **)argv + a;
    int nn = argc - a;
    if (!nn) { ns = defn; nn = (int)(sizeof defn / sizeof *defn); }
    gpu_init();
    uint64_t kold = gpu_blob(argv[1]), knew = gpu_blob(argv[2]);
    float *lg[2] = {gpu_buf((size_t)CMAX * 1024), gpu_buf((size_t)CMAX * 1024)};
    uint32_t *ids[2] = {gpu_buf((size_t)CMAX * 32), gpu_buf((size_t)CMAX * 32)};
    float *w[2] = {gpu_buf((size_t)CMAX * 32), gpu_buf((size_t)CMAX * 32)};
    uint8_t *ka = gpu_kernarg();
    uint32_t *scr = gpu_buf(256);  /* k_dec_router_dedup's mask / slot tables (unused without dedup) */
    int fails = 0;
    for (int ci = 0; ci < nn; ci++) {
        uint32_t C = (uint32_t)atoi(ns[ci]);
        if (C < 1 || C > CMAX) die("bad C");
        for (uint32_t r = 0; r < C; r++) {
            float *L = lg[0] + (size_t)r * 256;
            int kind = r % 7;
            for (int i = 0; i < 256; i++) L[i] = 2.f * nrm();
            if (kind == 1) { L[10] = L[200] = 20.f; L[77] = 19.f; }        /* tie at the top */
            if (kind == 2) for (int i = 0; i < 256; i++) L[i] = 0.5f;     /* all equal */
            if (kind == 3) for (int i = 0; i < 256; i++) L[i] = (float)(i % 5); /* repeated values */
            if (kind == 4) { for (int i = 0; i < 256; i++) L[i] = -30.f; L[5] = 0.f; } /* one dominant */
        }
        memcpy(lg[1], lg[0], (size_t)C * 1024);
        if (plant && C > 3) lg[1][3 * 256 + 17] += 50.f;
        double t[2] = {0, 0};
        for (int rep = 0; rep < 1 + (ntime ? 1 : 0); rep++) {
            int timing = rep > 0;
            for (int v = 0; v < 2; v++) {
                uint64_t *q = (uint64_t *)(ka + 256 * v);
                q[0] = (uint64_t)ids[v]; q[1] = (uint64_t)w[v]; q[2] = (uint64_t)lg[v];
                memcpy(ka + 256 * v + 0x18, &C, 4);
                if (!timing) { memset(ids[v], 0xA5, (size_t)C * 32); memset(w[v], 0xA5, (size_t)C * 32); }
                double t0 = now_us();
                for (int it = 0; it < (timing ? ntime : 1); it++) {
                    if (!v && dedup) {
                        for (uint32_t r0 = 0; r0 < C; r0 += 4) {  /* k_dec_router_dedup: n_tok <= 4 rows per dispatch */
                            uint32_t n = C - r0 < 4 ? C - r0 : 4;
                            uint64_t *d = (uint64_t *)(ka + 512 + 64 * ((r0 / 4) % 960));
                            d[0] = (uint64_t)(ids[0] + 8 * r0); d[1] = (uint64_t)(w[0] + 8 * r0);
                            d[2] = (uint64_t)(lg[0] + 256 * r0); d[3] = 0; d[4] = (uint64_t)scr; d[5] = (uint64_t)scr;  /* no dedup */
                            memcpy(d + 6, &n, 4);
                            c_kfd_enqueue(kold, (uint64_t)d, n * 32, n * 32, 128, 1);
                            if ((r0 / 4) % 960 == 959 && c_kfd_sync() < 0) gpu_hang("sync timeout");  /* kernarg slots are reused */
                        }
                        if (c_kfd_sync() < 0) gpu_hang("sync timeout");
                    } else if (!v) c_kfd_enqueue(kold, (uint64_t)q, C * 256, 256, 3072, 1);
                    else c_kfd_enqueue(knew, (uint64_t)q, (C + 7) / 8 * 256, 256, 0, 1);
                }
                if (c_kfd_sync() < 0) gpu_hang("sync timeout");
                if (timing) t[v] = (now_us() - t0) / ntime;
            }
        }
        long d = 0;
        for (size_t i = 0; i < (size_t)C * 8; i++) d += ids[0][i] != ids[1][i] || memcmp(&w[0][i], &w[1][i], 4) != 0;
        int bad = d != 0;
        printf("moetopk C=%-6u pairs differing %ld -> %s", C, d,
               plant ? (bad ? "PLANT CAUGHT" : (C > 3 ? "PLANT MISSED" : "PLANT N/A")) : (bad ? "FAIL" : "PASS"));
        if (ntime) printf("  | %s %.1f us, pf_moe_topk %.1f us (%.1fx)", dedup ? "k_dec_router_dedup" : "k_moe_router", t[0], t[1], t[0] / t[1]);
        printf("\n");
        if (plant) fails += C > 3 && !bad; else fails += bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "MOETOPK TEST FAILED" : (plant ? "MOETOPK PLANTS CAUGHT" : "MOETOPK TEST PASSED"));
    return fails ? 1 : 0;
}
