// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU-only short-context oracle. No Plasm ISA, tensor sharding or GPU libraries.
// Matrix-vector products over packed checkpoint bytes, one scale per 32 weights.
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float as_float(uint32_t x) {
    union {
        uint32_t u;
        float f;
    } v = {.u = x};
    return v.f;
}

void gemv(int bits, int rows, int cols, const uint8_t *w, const uint8_t *scale, const float *x,
          float *y) {
    const float fp4[] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6};
    float fp8[256];
    for (int i = 0; i < 256; i++) {
        int e = (i >> 3) & 15, m = i & 7;
        fp8[i] = (i & 128 ? -1 : 1) * (e ? ldexpf(1 + m * .125f, e - 7) : m / 512.f);
    }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = w + (size_t)r * cols * bits / 8;
        float sum = 0;
        for (int k = 0; k < cols; k += 32) {
            float block = 0;
            if (bits == 4) {
#pragma omp simd reduction(+ : block)
                for (int j = 0; j < 16; j++) {
                    unsigned q = row[k / 2 + j];
                    block += fp4[q & 15] * x[k + 2 * j] + fp4[q >> 4] * x[k + 2 * j + 1];
                }
            } else if (bits == 8) {
#pragma omp simd reduction(+ : block)
                for (int j = 0; j < 32; j++)
                    block += fp8[row[k + j]] * x[k + j];
            } else {
                const uint16_t *bf = (const uint16_t *)row;
#pragma omp simd reduction(+ : block)
                for (int j = 0; j < 32; j++)
                    block += as_float((uint32_t)bf[k + j] << 16) * x[k + j];
            }
            sum +=
                bits == 16 ? block : block * as_float((uint32_t)scale[(r * cols + k) / 32] << 23);
        }
        y[r] = sum;
    }
}
