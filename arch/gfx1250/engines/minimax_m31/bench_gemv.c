// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU-checked single-process, four-rank GEMV bandwidth test. Run on idle SPX only.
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
extern void gemv(int, int, int, const uint8_t *, const uint8_t *, const float *, float *);

enum { N = 4, SLOTS = 64, ITERS = 128 };
typedef struct {
    float *y;
    uint8_t *w, *s;
    float *x;
    unsigned rows, cols, scale, flags;
    uint8_t pad[16];
} Args;
_Static_assert(sizeof(Args) == 64, "argument stride");
static void *vram(int rank, size_t bytes) {
    void *p = kfd_mgpu_alloc_vram(rank, bytes, 0xb0000001u);
    if (!p) {
        fprintf(stderr, "allocation failed\n");
        exit(1);
    }
    return p;
}
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void sync_all(void) {
    if (kfd_mgpu_sync_all()) {
        fprintf(stderr, "sync timeout\n");
        exit(2);
    }
}
static void measure(int bits, int rows, int cols, void *code, Args **args, uint8_t **pool,
                    float **xs, float **ys) {
    const size_t bytes = (size_t)rows * cols * bits / 8;
    const size_t scales = (size_t)rows * cols / 32;
    const size_t stride = bytes + scales;
    uint8_t *weights = malloc(stride);
    float *input = malloc(cols * 4), *expected = malloc(rows * 4);
    if (!weights || !input || !expected)
        exit(1);
    for (int j = 0; j < cols; j++)
        input[j] = (float)((j * 373) % 997 - 498) / 512;
    unsigned r = 17;
    for (size_t j = 0; j < stride; j++) {
        r = r * 1664525u + 1013904223u;
        uint8_t v = r >> 24;
        if (j >= bytes)
            v = 120 + (v & 7);
        else if (bits == 8 && (v & 127) == 127)
            v--;
        weights[j] = v;
    }
    gemv(bits, rows, cols, weights, weights + bytes, input, expected);
    Args host[SLOTS];
    for (int g = 0; g < N; g++) {
        memcpy(xs[g], input, cols * 4);
        for (int i = 0; i < SLOTS; i++) {
            uint8_t *base = pool[g] + i * stride;
            memcpy(base, weights, stride);
            host[i] = (Args){
                ys[g], base, base + bytes, xs[g], rows, cols, bits == 4 ? 0x3f800000 : 0, 0, {0}};
        }
        memcpy(args[g], host, sizeof(host));
        kfd_mgpu_enqueue(g, code, args[g], rows * 32, 32, 0);
    }
    sync_all();
    double err = 0, norm = 0;
    for (int g = 0; g < N; g++) {
        float *out = malloc(rows * 4);
        memcpy(out, ys[g], rows * 4);
        for (int i = 0; i < rows; i++) {
            double d = out[i] - expected[i];
            err += d * d;
            norm += (double)expected[i] * expected[i];
        }
        free(out);
    }
    err = sqrt(err / norm);
    if (!(err < 1e-5)) {
        fprintf(stderr, "MXFP%d relative error %g\n", bits, err);
        exit(3);
    }
    double times[7];
    for (int trial = 0; trial < 7; trial++) {
        double t = now();
        for (int i = 0; i < ITERS; i++)
            for (int g = 0; g < N; g++)
                kfd_mgpu_enqueue(g, code, args[g] + i % SLOTS, rows * 32, 32, 0);
        sync_all();
        double us = (now() - t) * 1e6 / ITERS;
        int j = trial;
        while (j > 0 && times[j - 1] > us) {
            times[j] = times[j - 1];
            j--;
        }
        times[j] = us;
    }
    printf("MXFP%d %dx%d  L2err %.3g  median %.3f us  %.3f TB/s/rank  (%.1f MiB pool)\n", bits,
           rows, cols, err, times[3], stride / times[3] / 1e6, stride * SLOTS / 1048576.);
    fflush(stdout);
    free(weights);
    free(input);
    free(expected);
}
// The last MXFP4 case filled 612 MiB in each pool. Stream the first
// 512 MiB and sample the lane-zero checksums back over the CPU aperture.
static void stream(void *code, Args **args, uint8_t **pool) {
    enum { BYTES = 512 * 1024 * 1024, BLOCKS = BYTES / 8192, READS = 32 };
    uint32_t *out[N];
    for (int g = 0; g < N; g++) {
        out[g] = vram(g, BLOCKS * 4);
        void *pair[2] = {out[g], pool[g]};
        memcpy(args[g], pair, sizeof(pair));
        kfd_mgpu_enqueue(g, code, args[g], BLOCKS * 32, 32, 0);
    }
    sync_all();
    for (int g = 0; g < N; g++) {
        for (int i = 0; i < BLOCKS; i += 8191) {
            volatile uint32_t *p = (volatile uint32_t *)(pool[g] + i * 8192);
            uint32_t x = 0;
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 4; k++)
                    x ^= p[j * 128 + k];
            if (out[g][i] != x) {
                fprintf(stderr, "stream checksum failed\n");
                exit(3);
            }
        }
    }
    double times[7];
    for (int trial = 0; trial < 7; trial++) {
        double start = now();
        for (int i = 0; i < READS; i++)
            for (int g = 0; g < N; g++)
                kfd_mgpu_enqueue(g, code, args[g], BLOCKS * 32, 32, 0);
        sync_all();
        double us = (now() - start) * 1e6 / READS;
        int j = trial;
        while (j > 0 && times[j - 1] > us) {
            times[j] = times[j - 1];
            j--;
        }
        times[j] = us;
    }
    printf("512 MiB read median %.3f us, %.3f TB/s/rank\n", times[3], BYTES / times[3] / 1e6);
}
static void compute(void *code, Args **args, int bits) {
    enum { WAVES = 16384, REPEATS = 8 };
    unsigned loops = bits == 32 ? 1024 : 64;
    unsigned k = bits == 32 ? 1 : 512 / bits;
    unsigned ops = 2 * k * (bits == 32 ? 32 : 256);
    float *out[N];
    for (int g = 0; g < N; g++) {
        out[g] = vram(g, WAVES * sizeof(float));
        struct {
            float *dst;
            unsigned count, pad;
        } arg = {out[g], loops, 0};
        memcpy(args[g], &arg, sizeof(arg));
        kfd_mgpu_enqueue(g, code, args[g], WAVES * 32, 32, 0);
    }
    sync_all();
    for (int g = 0; g < N; g++)
        for (int i = 0; i < WAVES; i++) {
            float x = out[g][i];
            if (x != (float)(k * 64 * loops)) {
                fprintf(stderr, "compute check failed at width %d rank %d wave %d: %g\n", bits, g,
                        i, x);
                exit(3);
            }
        }
    double times[7];
    for (int t = 0; t < 7; t++) {
        double start = now();
        for (int r = 0; r < REPEATS; r++)
            for (int g = 0; g < N; g++)
                kfd_mgpu_enqueue(g, code, args[g], WAVES * 32, 32, 0);
        sync_all();
        double elapsed = (now() - start) / REPEATS;
        int i = t;
        while (i && times[i - 1] > elapsed) {
            times[i] = times[i - 1];
            i--;
        }
        times[i] = elapsed;
    }
    printf("Compute %d-bit median %.3f us, %.3f TFLOP/s/rank\n", bits, times[3] * 1e6,
           (double)ops * loops * 64 * WAVES / times[3] / 1e12);
}
int main(int argc, char **argv) {
    if (argc != 4 && argc != 8) {
        fprintf(
            stderr,
            "usage: bench_gemv mxfp8.bin mxfp4.bin read.bin [fp4.bin fp8.bin bf16.bin fp32.bin]\n");
        return 1;
    }
    if (kfd_mgpu_init(N))
        return 1;
    uint8_t *code = kfd_mgpu_alloc_shared(argc * 4096);
    if (!code)
        return 1;
    for (int i = 0; i < argc - 1; i++) {
        FILE *file = fopen(argv[i + 1], "rb");
        if (!file || fread(code + i * 4096, 1, 4096, file) <= 256 || !feof(file))
            return 1;
        fclose(file);
    }
    Args *args[N];
    uint8_t *pool[N];
    float *xs[N], *ys[N];
    for (int g = 0; g < N; g++) {
        pool[g] = vram(g, (size_t)SLOTS * 3072 * 6144 * 33 / 32);
        xs[g] = vram(g, 6144 * 4);
        ys[g] = vram(g, 6144 * 4);
        args[g] = vram(g, sizeof(Args) * SLOTS);
    }
    const int cases[][3] = {{8, 2048, 6144}, {8, 128, 6144},  {8, 6144, 2048}, {8, 768, 6144},
                            {8, 6144, 768},  {4, 3072, 6144}, {4, 6144, 3072}};
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        int b = cases[i][0];
        measure(b, cases[i][1], cases[i][2], code + (b == 4 ? 4096 : 0), args, pool, xs, ys);
    }
    stream(code + 8192, args, pool);
    for (int i = 3; i < argc - 1; i++)
        compute(code + i * 4096, args, 4 << (i - 3));
    kfd_mgpu_fini();
}
