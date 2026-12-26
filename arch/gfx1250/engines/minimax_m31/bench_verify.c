// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Verify the eight-row WMMA path independently of the single-token engine.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern long kfd_mgpu_init(unsigned);
extern void *kfd_mgpu_alloc_vram(unsigned, size_t, unsigned);
extern void *kfd_mgpu_alloc_shared(size_t);
extern void kfd_mgpu_enqueue(unsigned, void *, void *, unsigned, unsigned, unsigned);
extern long kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);

enum { RANKS = 4, ROWS = 8, ITERS = 128 };
typedef struct {
    void *y, *a, *b, *sa, *sb;
    uint64_t reserved[3];
} Args;
static void *alloc(int rank, size_t bytes) {
    void *p = kfd_mgpu_alloc_vram(rank, bytes, 0xb0000001u);
    if (!p)
        exit(1);
    return p;
}
static void sync_all(void) {
    if (kfd_mgpu_sync_all()) {
        fprintf(stderr, "sync timeout\n");
        exit(2);
    }
}
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void measure(int n, int k, int experts, void *code) {
    const int waves = k == 768 ? 1 : 4;
    const int lds = waves == 1 ? 0 : 512 * waves;
    const int slots = experts * 4, elements = ROWS * n;
    const int a_bytes = ROWS * k / 2, b_bytes = n * k / 2;
    const int as = a_bytes + a_bytes / 16, bs = b_bytes + b_bytes / 16;
    char path[64];
    snprintf(path, sizeof path, "k_verify_%dx%d.bin", n, k);
    FILE *f = fopen(path, "rb");
    if (!f || fread(code, 1, 4096, f) <= 256 || !feof(f))
        exit(1);
    fclose(f);
    snprintf(path, sizeof path, "verify_%dx%d.dat", n, k);
    f = fopen(path, "rb");
    uint8_t *data = malloc((as + bs) * experts);
    float *expected = malloc(4 * elements * experts), *actual = malloc(4 * elements * experts);
    if (!f || !data || !expected || !actual)
        exit(1);
    for (int i = 0; i < experts; i++) {
        if (fread(data + (as + bs) * i, as + bs, 1, f) != 1 ||
            fread(expected + elements * i, 4 * elements, 1, f) != 1)
            exit(1);
    }
    fclose(f);
    Args *args[RANKS];
    float *out[RANKS];
    for (int g = 0; g < RANKS; g++) {
        uint8_t *base = alloc(g, slots * (as + bs));
        args[g] = alloc(g, slots * sizeof(Args));
        out[g] = alloc(g, 4 * elements * experts);
        Args host[slots];
        for (int i = 0; i < slots; i++) {
            int slot = i % experts;
            uint8_t *a = base + i * (as + bs), *b = a + as;
            memcpy(a, data + slot * (as + bs), as + bs);
            host[i] = (Args){out[g] + slot * elements, a, b, a + a_bytes, b + b_bytes, {0}};
        }
        memcpy(args[g], host, sizeof(host));
    }
    for (int count = 1; count <= experts; count++) {
        for (int g = 0; g < RANKS; g++) {
            memset(out[g], 0xff, 4 * elements * experts);
            kfd_mgpu_enqueue(g, code, args[g], n * 2 * waves * count, 32 * waves, lds);
        }
        sync_all();
        double worst = 0;
        for (int g = 0; g < RANKS; g++) {
            memcpy(actual, out[g], 4 * elements * experts);
            for (int e = 0; e < count; e++) {
                double err = 0, norm = 0;
                for (int i = e * elements; i < (e + 1) * elements; i++) {
                    double diff = actual[i] - expected[i];
                    err += diff * diff;
                    norm += expected[i] * expected[i];
                }
                err = sqrt(err / norm);
                if (!(err < 1e-5)) {
                    fprintf(stderr, "K=%d rank %d expert %d error %.6g\n", k, g, e, err);
                    exit(3);
                }
                worst = fmax(worst, err);
            }
        }
        double times[9];
        for (int t = 0; t < 9; t++) {
            double start = now();
            for (int i = 0; i < ITERS; i++)
                for (int g = 0; g < RANKS; g++)
                    kfd_mgpu_enqueue(g, code, args[g] + (i % (slots / count)) * count,
                                     n * 2 * waves * count, 32 * waves, lds);
            sync_all();
            double us = (now() - start) * 1e6 / ITERS;
            int j = t;
            while (j && times[j - 1] > us) {
                times[j] = times[j - 1];
                j--;
            }
            times[j] = us;
        }
        printf("W4A4 M8 N%d K%d experts %d max rel L2 %.3g median %.3f us, %.3f TB/s/rank\n", n, k,
               count, worst, times[4], count * bs / times[4] / 1e6);
    }
    free(data);
    free(expected);
    free(actual);
}
int main(void) {
    if (kfd_mgpu_init(RANKS))
        return 1;
    uint8_t *code = kfd_mgpu_alloc_shared(4 * 4096);
    if (!code)
        return 1;
    measure(6144, 6144, 12, code);
    measure(6144, 3072, 12, code + 4096);
    measure(1536, 6144, 32, code + 8192);
    measure(6144, 768, 32, code + 12288);
    kfd_mgpu_fini();
}
