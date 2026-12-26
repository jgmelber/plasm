// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_moedn.c - GPU test of the gfx1151 decode MoE down-reduce kernels
 * (engines/qwen4ctx/gen_moedn.py: k_dec_moe_dn_q5k_b128 / k_dec_moe_dn_q6k_b128) against the translated gfx1201
 * k_moe_dn_q5k_b128 / k_moe_dn_q6k_b128 on a Halo: out[4][2048] must be identical bit for bit.
 * Inputs: random Q5_K / Q6_K expert rows (finite f16 scales), random Q8_1 activations per (token, slot), random
 * topk_w, and expert tables built like k_dec_router_dedup (unique experts in order of first appearance over
 * tok * 8 + slot, token mask, slot nibbles, entries U..47 = -1): random top-8 sets, heavily shared sets (U = 8),
 * all distinct (U = 32), and U = 0. --plant changes one sub-block scale byte of a used expert for the new kernel only.
 * --time N: us per call of each kernel (DRAM-cold: the expert ids rotate over 256 experts).
 * Usage: gpu_test_moedn <q5k|q6k> <translated.bin> <native.bin> [--plant] [--time N] [cases] */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define NE 256
#define ROWS 2048

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static void put_f16(uint8_t *p, float v) { uint16_t h = f32_to_f16(v); memcpy(p, &h, 2); }

/* tables for 4 tokens with picks ids[4][8] (distinct per token) */
static int build_tables(const uint32_t ids[4][8], uint32_t *ui, uint32_t *um, uint32_t *us) {
    int n = 0;
    for (int i = 0; i < 48; i++) { ui[i] = 0xFFFFFFFFu; um[i] = 0; us[i] = 0; }
    for (int t = 0; t < 4; t++)
        for (int j = 0; j < 8; j++) {
            int u = 0;
            while (u < n && ui[u] != ids[t][j]) u++;
            if (u == n) ui[n++] = ids[t][j];
            um[u] |= 1u << t;
            us[u] |= (uint32_t)j << (4 * t);
        }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: gpu_test_moedn <q5k|q6k> <translated.bin> <native.bin> [--plant] [--time N] [cases]");
    int q6 = !strcmp(argv[1], "q6k");
    if (!q6 && strcmp(argv[1], "q5k")) die("type must be q5k or q6k");
    int plant = 0, ntime = 0, a = 4, ncase = 24;
    for (; a < argc; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]), ntime = ntime > 900 ? 900 : ntime;
        else ncase = atoi(argv[a]);
    }
    const uint32_t blk = q6 ? 210 : 176, rowb = 2 * blk;  /* K = 512: 2 super-blocks per row */
    const uint64_t stride = (uint64_t)ROWS * rowb;
    gpu_init();
    uint64_t kk[2] = {gpu_blob(argv[2]), gpu_blob(argv[3])};
    uint8_t *W[2] = {gpu_buf(NE * stride), gpu_buf(NE * stride)};
    uint8_t *X = gpu_buf(4 * 8 * 640);
    float *tw = gpu_buf(32 * 4), *out[2] = {gpu_buf(4 * ROWS * 4), gpu_buf(4 * ROWS * 4)};
    uint32_t *ui = gpu_buf(48 * 4), *um = gpu_buf(48 * 4), *us = gpu_buf(48 * 4);
    uint8_t *ka = gpu_kernarg();
    /* weights: random bytes, finite scales */
    for (uint64_t i = 0; i < NE * stride; i += 8) { uint64_t r = rng_u64(); memcpy(W[0] + i, &r, 8); }
    for (uint64_t b = 0; b < NE * stride / blk; b++) {
        uint8_t *p = W[0] + b * blk;
        if (q6) put_f16(p + 208, rng_f(-0.02f, 0.02f));
        else { put_f16(p, rng_f(0.f, 0.02f)); put_f16(p + 2, rng_f(0.f, 0.02f)); }
    }
    memcpy(W[1], W[0], NE * stride);
    /* x: Q8_1 rows of 512 = 16 blocks x 40 B {f32 d, f32 s, i8 q[32]} per (token, slot) */
    for (int r = 0; r < 32; r++)
        for (int b = 0; b < 16; b++) {
            uint8_t *p = X + r * 640 + b * 40;
            float d = rng_f(0.001f, 0.05f), s = 0;
            for (int i = 0; i < 32; i++) { int8_t q = (int8_t)(rng_u64() & 0xff); p[8 + i] = (uint8_t)q; s += q; }
            s *= d;
            memcpy(p, &d, 4); memcpy(p + 4, &s, 4);
        }
    for (int i = 0; i < 32; i++) tw[i] = rng_f(0.01f, 0.5f);
    int fails = 0;
    for (int c = 0; c < ncase; c++) {
        uint32_t ids[4][8];
        int kind = c % 4;  /* 0 random, 1 shared (U = 8), 2 all distinct (U = 32), 3 U = 0 */
        for (int t = 0; t < 4; t++)
            for (int j = 0; j < 8;) {
                uint32_t e = kind == 1 ? (uint32_t)(rng_u64() % 8) + 40 : kind == 2 ? (uint32_t)(t * 8 + j + 64 * (c % 4))
                                                                                    : (uint32_t)(rng_u64() % 40);
                int dup = 0;
                for (int i = 0; i < j; i++) dup |= ids[t][i] == e;
                if (!dup) ids[t][j++] = e;
            }
        int U = build_tables(ids, ui, um, us);
        if (kind == 3) { for (int i = 0; i < 48; i++) ui[i] = 0xFFFFFFFFu; U = 0; }
        if (plant && U) W[1][(uint64_t)ui[U - 1] * stride + 777 * rowb + (q6 ? 195 : 6)] ^= 0x08;
        for (int v = 0; v < 2; v++) {
            memset(out[v], 0xA5, 4 * ROWS * 4);
            uint64_t *q = (uint64_t *)(ka + 256 * v);
            q[0] = (uint64_t)out[v]; q[1] = (uint64_t)W[v]; q[2] = (uint64_t)X; q[3] = (uint64_t)tw;
            q[4] = (uint64_t)ui; q[5] = (uint64_t)um; q[6] = (uint64_t)us;
            ((uint32_t *)q)[14] = (uint32_t)stride; ((uint32_t *)q)[15] = 4;
            c_kfd_enqueue(kk[v], (uint64_t)q, ROWS * 32, 32, 0, 1);
            if (c_kfd_sync() < 0) gpu_hang("sync timeout");
        }
        if (plant && U) W[1][(uint64_t)ui[U - 1] * stride + 777 * rowb + (q6 ? 195 : 6)] ^= 0x08;
        long d = 0;
        for (int i = 0; i < 4 * ROWS; i++) d += memcmp(&out[0][i], &out[1][i], 4) != 0;
        int bad = d != 0;
        printf("moedn %s case %2d U=%2d differing %ld -> %s\n", argv[1], c, U, d,
               plant ? (U ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : "PLANT N/A") : (bad ? "FAIL" : "PASS"));
        if (plant) fails += U && !bad; else fails += bad;
    }
    if (ntime) {
        /* 16 table sets (4 tokens' top-8 over U0 experts at rotating bases: weights come from DRAM), enqueued back
         * to back with the engine's barrier each, one sync (N <= 900) */
        uint32_t *ti[16], *tm[16], *ts[16];
        for (int i = 0; i < 16; i++) { ti[i] = gpu_buf(192); tm[i] = gpu_buf(192); ts[i] = gpu_buf(192); }
        for (int U0 = 16; U0 <= 32; U0 += 8) {
            for (int i = 0; i < 16; i++) {
                uint32_t ids[4][8];
                int base = (i * 37) & 255, o = (U0 - 8 + 2) / 3;
                for (int tk = 0; tk < 4; tk++)
                    for (int j = 0; j < 8; j++) ids[tk][j] = (uint32_t)((base + (tk * o + j) % U0) & 255);
                build_tables(ids, ti[i], tm[i], ts[i]);
            }
            double t[2];
            for (int v = 0; v < 2; v++) {
                double t0 = 0;
                for (int it = -16; it < ntime; it++) {
                    if (it == 0) { if (c_kfd_sync() < 0) gpu_hang("sync timeout"); t0 = now_us(); }
                    int i = (it + 16) & 15;
                    uint64_t *q = (uint64_t *)(ka + 1024 + 64 * (it + 16));
                    q[0] = (uint64_t)out[v]; q[1] = (uint64_t)W[v]; q[2] = (uint64_t)X; q[3] = (uint64_t)tw;
                    q[4] = (uint64_t)ti[i]; q[5] = (uint64_t)tm[i]; q[6] = (uint64_t)ts[i];
                    ((uint32_t *)q)[14] = (uint32_t)stride; ((uint32_t *)q)[15] = 4;
                    c_kfd_enqueue(kk[v], (uint64_t)q, ROWS * 32, 32, 0, 1);
                }
                if (c_kfd_sync() < 0) gpu_hang("sync timeout");
                t[v] = (now_us() - t0) / ntime;
            }
            printf("moedn %s U=%d: translated %.1f us, native %.1f us (%.2fx), %.0f -> %.0f GB/s\n", argv[1], U0,
                   t[0], t[1], t[0] / t[1], U0 * stride / t[0] / 1e3, U0 * stride / t[1] / 1e3);
        }
    }
    c_kfd_fini();
    printf("%s\n", fails ? "MOEDN TEST FAILED" : (plant ? "MOEDN PLANTS CAUGHT" : "MOEDN TEST PASSED"));
    return fails ? 1 : 0;
}
