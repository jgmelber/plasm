// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// CPU build of the GEMM fused epilogues (test only).
#define GEMM_EPI_CPU 1
#include <stdint.h>
#include <math.h>
#define DEV static inline
DEV uint8_t f2e4m3(float x) {
    uint32_t u; __builtin_memcpy(&u, &x, 4);
    uint8_t sign = (uint8_t)((u >> 24) & 0x80);
    float a = fabsf(x);
    if (!(a < 464.f)) return sign | 0x7e;                 // >= 448 after rounding (NaN never reaches here)
    if (a < 0.015625f) {                                  // subnormal: step 2^-9
        float q = a * 512.f;
        float r = rintf(q);                               // RNE
        return sign | (uint8_t)r;                         // r <= 8 -> 0x08 = min normal
    }
    int e; float m = frexpf(a, &e);                       // a = m * 2^e, m in [0.5, 1)
    float q = m * 16.f;                                   // 4 bits incl. implicit -> [8, 16)
    float r = rintf(q);
    if (r >= 16.f) { r = 8.f; e += 1; }
    int be = e - 1 + 7;                                   // biased exponent
    uint8_t code = (uint8_t)((be << 3) | ((int)r - 8));
    if (code > 0x7e) code = 0x7e;
    return sign | code;
}
uint8_t epi_cvt_e4m3(float x) { return f2e4m3(x); }
#include "../gemm_src/dsv41_gemm_epi.h"
void gemm_epi_cpu(const Dsv41GemmEpi* ep, float* y, long long y_g, int ldy, int M, int N, int G, int nthr) {
    for (int g = 0; g < G; ++g)
        for (int n0 = 0; n0 < N; n0 += 32)
            for (int t = nthr - 1; t >= 0; --t) dsv41_gemm_epilogue(ep, y, y_g, ldy, 0, M, N, g, n0, t, nthr);
}
