// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_lmh.c - GPU test of the LM-head screen (k_lmh_screen_b{4,1} + k_lmh_pick),
 * against the Q4_0 LM head it replaces (k_lmhead_q4_0_b{4,1}_r128 + k_argmax_partials, the translated gfx1201
 * kernels) and against check_lmh.py's references (Halo only).
 * Usage: gpu_test_lmh <blob_dir> <dump> <nt 1|4> <M> <K> <tie 0|1> [seed]
 *   Q4_0 rows and q8_1 tokens are random; tie 1 copies each token's argmax row (found with the Q4_0 head) to
 *   rows of the same chunk, of a chunk with the same residue mod 256 and of another chunk, so the maximum is an
 *   exact tie between rows in different workgroups (both heads must pick the same row).
 * The screen is built by the engine's own load-time routine (lmh_screen.inc, linked in). The translated
 * kernels come from $LMH_REF_BIN (default <blob_dir>/../../../build/isa/bin). */
#include "qsa_gpu.h"

void build_lmh_screen(void *dst, const void *src, uint32_t n_chunks);

static int8_t q8(float v, float id) {
    float r = __builtin_rintf(v * id);
    return (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s blob_dir dump nt M K tie [seed]\n", argv[0]); return 1; }
    const char *bdir = argv[1];
    uint32_t nt = (uint32_t)atoi(argv[3]), M = (uint32_t)atoi(argv[4]), K = (uint32_t)atoi(argv[5]);
    uint32_t tie = (uint32_t)atoi(argv[6]);
    if (argc > 7) rng_s = strtoull(argv[7], 0, 0);
    if ((nt != 1 && nt != 4) || M % 128 || M / 128 > 2048 || M < 128 * 512 || K < 1 || K > M / 128) die("bad args");
    uint32_t nch = M / 128;
    char path[1024], ref[512];
    const char *rb = getenv("LMH_REF_BIN");
    if (rb) snprintf(ref, sizeof ref, "%s", rb);
    else snprintf(ref, sizeof ref, "%s/../../../build/isa/bin", bdir);

    gpu_init();
    snprintf(path, sizeof path, "%s/k_lmh_screen_b%u.bin", bdir, nt);
    uint64_t k_screen = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_lmh_pick.bin", bdir);
    uint64_t k_pick = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_lmhead_q4_0_b%u_r128.bin", ref, nt);
    uint64_t k_head = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_argmax_partials.bin", ref);
    uint64_t k_amax = gpu_blob(path);

    unsigned char *W = gpu_buf((uint64_t)M * 1152 + 4096);
    unsigned char *S = gpu_buf((uint64_t)nch * 73728);
    unsigned char *X = gpu_buf(4 * 2560 + 4096);
    float *T = gpu_buf((uint64_t)nt * M * 4);
    float *CM = gpu_buf((uint64_t)nt * 2048 * 4);
    uint32_t *sync = gpu_buf(4096);
    float *pv = gpu_buf(4 * 256 * 4);
    uint32_t *pi = gpu_buf(4 * 256 * 4);
    float *rv = gpu_buf((uint64_t)4 * 2048 * 4);
    uint32_t *ri = gpu_buf((uint64_t)4 * 2048 * 4);
    uint32_t *out_new = gpu_buf(4096), *out_ref = gpu_buf(4096);
    unsigned char *ka = gpu_kernarg();

    /* Q4_0 rows: d ~ U(0.002, 0.03), nibbles ~ clipped gaussian around 8 (most mass in 5..11, like the repack) */
    for (uint64_t r = 0; r < M; r++) {
        unsigned char *row = W + r * 1152;
        float rs = rng_f(0.6f, 1.4f);
        for (int b = 0; b < 64; b++) {
            uint16_t h = f32_to_f16(rng_f(0.002f, 0.03f) * rs);
            memcpy(row + b * 18, &h, 2);
            for (int i = 0; i < 16; i++) {
                int q[2];
                for (int k = 0; k < 2; k++) {
                    float g = (rng_f(-1, 1) + rng_f(-1, 1) + rng_f(-1, 1)) * 3.2f + 8.0f;
                    int v = (int)__builtin_rintf(g);
                    q[k] = v < 1 ? 1 : v > 15 ? 15 : v;
                }
                row[b * 18 + 2 + i] = (unsigned char)(q[0] | (q[1] << 4));
            }
        }
    }
    /* tokens: q8_1 of a random vector (d = amax / 127, s = d * sum q) */
    for (uint32_t t = 0; t < 4; t++) {
        for (int b = 0; b < 64; b++) {
            float v[32], amax = 0;
            for (int i = 0; i < 32; i++) {
                v[i] = rng_f(-1, 1) * rng_f(0.2f, 3.0f);
                if (__builtin_fabsf(v[i]) > amax) amax = __builtin_fabsf(v[i]);
            }
            float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
            unsigned char *blk = X + t * 2560 + b * 40;
            int sum = 0;
            for (int i = 0; i < 32; i++) { int8_t q = q8(v[i], id); blk[8 + i] = (unsigned char)q; sum += q; }
            float s = d * (float)sum;
            memcpy(blk, &d, 4);
            memcpy(blk + 4, &s, 4);
        }
    }

    /* reference: k_lmhead_q4_0_b*_r128 + k_argmax_partials, as main.asm launches them */
#define RUN_REF()                                                                                              \
    do {                                                                                                       \
        memset(ka, 0, 256);                                                                                    \
        *(uint64_t *)(ka + 0x00) = (uint64_t)rv;                                                               \
        *(uint64_t *)(ka + 0x08) = (uint64_t)ri;                                                               \
        *(uint64_t *)(ka + 0x10) = (uint64_t)W;                                                                \
        *(uint64_t *)(ka + 0x18) = (uint64_t)X;                                                                \
        *(uint32_t *)(ka + 0x20) = M;                                                                          \
        *(uint32_t *)(ka + 0x24) = nch;                                                                        \
        *(uint32_t *)(ka + 0x28) = nt == 4 ? 2560 : 0;                                                         \
        gpu_run(k_head, ka, nch * 64, 64, nt == 4 ? 4096 : 1024);                                              \
        unsigned char *k2 = ka + 128;                                                                          \
        *(uint64_t *)(k2 + 0x00) = (uint64_t)out_ref;                                                          \
        *(uint64_t *)(k2 + 0x08) = (uint64_t)rv;                                                               \
        *(uint64_t *)(k2 + 0x10) = (uint64_t)ri;                                                               \
        *(uint32_t *)(k2 + 0x18) = nch;                                                                        \
        *(uint32_t *)(k2 + 0x1C) = 0;                                                                          \
        gpu_run(k_amax, k2, nt * 256, 256, 2048);                                                              \
    } while (0)

    if (tie) {
        RUN_REF();
        for (uint32_t t = 0; t < nt; t++) {
            uint32_t r = out_ref[t], c = r / 128;
            uint32_t dst[3] = {c * 128 + (r % 128 + 77) % 128,             /* same chunk */
                               ((c + 256 < nch) ? c + 256 : c - 256) * 128 + (r % 128 + 5) % 128,  /* same residue */
                               ((c + 3) % nch) * 128 + 64};                 /* another residue */
            for (int k = 0; k < 3; k++) memcpy(W + (uint64_t)dst[k] * 1152, W + (uint64_t)r * 1152, 1152);
            printf("tie token %u: row %u copied to %u %u %u\n", t, r, dst[0], dst[1], dst[2]);
        }
    }
    RUN_REF();

    build_lmh_screen(S, W, nch);
    memset(sync, 0, 4096);
    memset(T, 0xFF, (uint64_t)nt * M * 4);
    memset(CM, 0xFF, (uint64_t)nt * 2048 * 4);    /* NaN: unwritten chunk maxima are visible to the checker */
    for (int rep = 0; rep < 2; rep++) {           /* twice: the second launch checks the counter reset */
        memset(ka, 0, 256);
        *(uint64_t *)(ka + 0x00) = (uint64_t)T;
        *(uint64_t *)(ka + 0x08) = (uint64_t)CM;
        *(uint64_t *)(ka + 0x10) = (uint64_t)S;
        *(uint64_t *)(ka + 0x18) = (uint64_t)X;
        *(uint32_t *)(ka + 0x20) = M;
        *(uint32_t *)(ka + 0x24) = K;
        *(uint64_t *)(ka + 0x28) = (uint64_t)sync;
        *(uint32_t *)(ka + 0x30) = nch * 4608;
        if (rep) memset(sync + 1, 0, 16);
        gpu_run(k_screen, ka, nch * 128, 128, 128);
        if (sync[0] != 0) die("screen counter not reset");
    }
    unsigned char *k3 = ka + 128;
    *(uint64_t *)(k3 + 0x00) = (uint64_t)pv;
    *(uint64_t *)(k3 + 0x08) = (uint64_t)pi;
    *(uint64_t *)(k3 + 0x10) = (uint64_t)W;
    *(uint64_t *)(k3 + 0x18) = (uint64_t)X;
    *(uint64_t *)(k3 + 0x20) = (uint64_t)T;
    *(uint64_t *)(k3 + 0x28) = (uint64_t)CM;
    *(uint32_t *)(k3 + 0x30) = M;
    *(uint32_t *)(k3 + 0x34) = nch;
    *(uint64_t *)(k3 + 0x38) = (uint64_t)sync;
    gpu_run(k_pick, k3, nt * 256 * 32, 32, 0);
    unsigned char *k4 = ka + 256;
    *(uint64_t *)(k4 + 0x00) = (uint64_t)out_new;
    *(uint64_t *)(k4 + 0x08) = (uint64_t)pv;
    *(uint64_t *)(k4 + 0x10) = (uint64_t)pi;
    *(uint32_t *)(k4 + 0x18) = 256;
    *(uint32_t *)(k4 + 0x1C) = 0;
    gpu_run(k_amax, k4, nt * 256, 256, 2048);

    FILE *f = dump_open(argv[2]);
    uint32_t prm[8] = {nt, M, K, tie, 0, 0, 0, 0};
    dump_sec(f, "params", prm, sizeof prm);
    dump_sec(f, "W", W, (uint64_t)M * 1152);
    dump_sec(f, "x", X, (uint64_t)nt * 2560);
    dump_sec(f, "screen", S, (uint64_t)nch * 73728);
    dump_sec(f, "T", T, (uint64_t)nt * M * 4);
    dump_sec(f, "CM", CM, (uint64_t)nt * 2048 * 4);
    dump_sec(f, "sync", sync, 4 * (1 + nt));
    dump_sec(f, "pval", pv, nt * 256 * 4);
    dump_sec(f, "pidx", pi, nt * 256 * 4);
    dump_sec(f, "rval", rv, (uint64_t)nt * nch * 4);
    dump_sec(f, "ridx", ri, (uint64_t)nt * nch * 4);
    dump_sec(f, "out_new", out_new, nt * 4);
    dump_sec(f, "out_ref", out_ref, nt * 4);
    fclose(f);
    printf("lmh nt=%u M=%u K=%u tie=%u: new", nt, M, K, tie);
    for (uint32_t t = 0; t < nt; t++) printf(" %u", out_new[t]);
    printf(" ref");
    for (uint32_t t = 0; t < nt; t++) printf(" %u", out_ref[t]);
    printf(": dumped %s\n", argv[2]);
    c_kfd_fini();
    return 0;
}
