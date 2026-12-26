// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Check the two-stage GQA against an independent double precision softmax.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern long kfd_mgpu_init(unsigned);
extern void *kfd_mgpu_alloc_vram(unsigned, size_t, unsigned);
extern void *kfd_mgpu_alloc_shared(size_t);
extern void kfd_mgpu_enqueue(unsigned, void *, void *, unsigned, unsigned, unsigned);
extern long kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);
enum { HEADS = 16, DIM = 128, LEN = 2048, RANKS = 4 };
typedef struct {
    float *out, *q, *k, *v;
    unsigned pos, heads, kv_heads, splits;
    float *partial;
} Args;
_Static_assert(sizeof(Args) == 56, "kernel ABI");
static float q[HEADS * DIM], k[LEN * DIM], v[LEN * DIM];
static void *alloc(unsigned g, size_t bytes, void *src) {
    void *p = kfd_mgpu_alloc_vram(g, bytes, 0xb0000001u);
    if (!p)
        exit(1);
    if (src)
        memcpy(p, src, bytes);
    return p;
}
static void load(uint8_t *dst, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || fread(dst, 1, 4096, f) <= 256 || !feof(f))
        exit(1);
    fclose(f);
}
static void check(unsigned n, unsigned heads, unsigned splits, Args *args[RANKS], Args host[RANKS],
                  uint8_t *code) {
    for (int g = 0; g < RANKS; g++) {
        memset(host[g].out, 0xff, sizeof(q));
        host[g].pos = n - 1;
        host[g].heads = heads;
        host[g].splits = splits;
        memcpy(args[g], host + g, sizeof(Args));
        kfd_mgpu_enqueue(g, code, args[g], heads * splits * 32, 32, 0);
        // SPX always records the merge, including for the first 32 positions.
        if (heads == HEADS || splits > 1)
            kfd_mgpu_enqueue(g, code + 4096, args[g], heads * 32, 32, 0);
    }
    if (kfd_mgpu_sync_all())
        exit(2);
    double ref[HEADS * DIM];
    for (unsigned h = 0; h < heads; h++) {
        double s[LEN], peak = -INFINITY, total = 0;
        for (unsigned t = 0; t < n; t++) {
            double dot = 0;
            for (unsigned d = 0; d < DIM; d++)
                dot += (double)q[h * DIM + d] * k[t * DIM + d];
            s[t] = dot / sqrt(DIM);
            peak = fmax(peak, s[t]);
        }
        for (unsigned t = 0; t < n; t++)
            total += (s[t] = exp(s[t] - peak));
        for (unsigned d = 0; d < DIM; d++) {
            double y = 0;
            for (unsigned t = 0; t < n; t++)
                y += s[t] * v[t * DIM + d];
            ref[h * DIM + d] = y / total;
        }
    }
    double worst = 0;
    for (unsigned g = 0; g < RANKS; g++) {
        float out[HEADS * DIM];
        memcpy(out, host[g].out, sizeof(out));
        double err = 0, norm = 0;
        for (unsigned i = 0; i < heads * DIM; i++) {
            double delta = out[i] - ref[i];
            err += delta * delta;
            norm += ref[i] * ref[i];
        }
        double rel = sqrt(err / norm);
        if (!(rel < 1e-5)) {
            fprintf(stderr, "n=%u rank=%u heads=%u error=%g\n", n, g, heads, rel);
            exit(3);
        }
        worst = fmax(worst, rel);
    }
    printf("heads=%u n=%u splits=%u max relative L2 %.4g\n", heads, n, splits, worst);
}
int main(void) {
    if (kfd_mgpu_init(RANKS))
        return 1;
    uint8_t *code = kfd_mgpu_alloc_shared(8192);
    if (!code)
        return 1;
    load(code, "k_gqa_decode.bin");
    load(code + 4096, "k_gqa_merge.bin");
    srand(42);
    for (unsigned i = 0; i < LEN * DIM; i++) {
        if (i < HEADS * DIM)
            q[i] = 4.0f * rand() / RAND_MAX - 2;
        k[i] = 4.0f * rand() / RAND_MAX - 2;
        v[i] = 2.0f * rand() / RAND_MAX - 1;
    }
    Args host[RANKS], *args[RANKS];
    for (int g = 0; g < RANKS; g++) {
        host[g] = (Args){alloc(g, sizeof(q), NULL),
                         alloc(g, sizeof(q), q),
                         alloc(g, sizeof(k), k),
                         alloc(g, sizeof(v), v),
                         0,
                         0,
                         1,
                         0,
                         alloc(g, 528 * HEADS * (LEN / 32), NULL)};
        args[g] = alloc(g, sizeof(Args), NULL);
    }
    unsigned lengths[] = {1, 31, 32, 33, 63, 64, 65, 198, 843, 1025, 2047, 2048};
    for (unsigned h = 8; h <= 16; h *= 2)
        for (unsigned j = 0; j < sizeof(lengths) / sizeof(*lengths); j++)
            check(lengths[j], h, (lengths[j] + 31) / 32, args, host, code);
    // Reproduce the fixed DPX replay grid and its null scratch pointer on SPX hardware.
    for (int g = 0; g < RANKS; g++)
        host[g].partial = NULL;
    check(LEN, 8, 1, args, host, code);
    kfd_mgpu_fini();
}
