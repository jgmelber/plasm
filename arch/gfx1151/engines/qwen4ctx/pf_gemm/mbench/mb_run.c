// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// mb_run.c - time WMMA/VALU microbenchmark blobs: mb_run BINDIR name... ; grid = WGS x 128 threads
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern int64_t kfd_init(void);
extern uint64_t kfd_alloc(uint64_t size, uint64_t flags);
extern void kfd_enqueue(uint64_t desc, uint64_t kernarg, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
extern int64_t kfd_sync(void);
#define VRAM_PUB (0x1ULL | 0x80000000ULL | 0x20000000ULL | 0x10000000ULL)
#define GTT_COH (0x2ULL | 0x80000000ULL | 0x20000000ULL | 0x04000000ULL | 0x02000000ULL)
int main(int argc, char **argv) {
    if (kfd_init() < 0) return 2;
    uint64_t code = kfd_alloc(1 << 20, VRAM_PUB | 0x40000000ULL), ka = kfd_alloc(4096, GTT_COH);
    int wgs = getenv("WGS") ? atoi(getenv("WGS")) : 320, blk = getenv("BLK") ? atoi(getenv("BLK")) : 128;
    for (int i = 2; i < argc; i++) {
        char p[512]; snprintf(p, sizeof p, "%s/%s.bin", argv[1], argv[i]);
        FILE *f = fopen(p, "rb"); if (!f) { perror(p); return 2; }
        size_t n = fread((void *)(uintptr_t)code, 1, 1 << 20, f); fclose(f); (void)n;
        kfd_enqueue(code, ka, wgs * blk, blk, 0, 2); if (kfd_sync() < 0) return 3;
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        int R = 5;
        for (int r = 0; r < R; r++) kfd_enqueue(code, ka, wgs * blk, blk, 0, 1);
        if (kfd_sync() < 0) return 3;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / R / 1e3;
        double waves = (double)wgs * blk / 32;
        // per-wave iterations 4096; clocks per iteration per SIMD assuming 80 SIMDs at 2.9 GHz
        double it = waves * 4096 / 80;
        printf("%-16s %9.1f us  %7.2f clk/iter/SIMD\n", argv[i], us, us * 2.9e3 / it);
    }
    return 0;
}
