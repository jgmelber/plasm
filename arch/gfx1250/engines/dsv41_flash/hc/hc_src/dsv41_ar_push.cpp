// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 TP all-reduce, producer side (Plasm, own source): sums this rank's
// f32 sublayer partials (up to 2, e.g. routed + shared expert output) and
// pushes canonical bf16 into slot `rank` of every rank's Lamport inbox
// (dst[r] = rank r's inbox slot for this rank; the own inbox included). The
// consumer is dsv41_hc_seam with src_kind = 1. bf16 -0.0 (0x8000) is the
// empty marker, so -0.0 is written as +0.0 (same value).
//   grid = ceil(M * 5120 / 512) workgroups of 256 lanes, 2 columns per lane.
// zero_src = 1 zeroes the f32 inputs after reading (the next split-K GEMM or
// DN atomic pass accumulates into them: no separate zero launch).
#include <stdint.h>

#ifdef __clang__
#pragma clang fp contract(off)
#endif

typedef struct {
    const float* a;          // f32 [M][ld]
    const float* b;          // f32 [M][ld] or null
    uint32_t*    dst[4];     // bf16 slot bases (as dwords), [M][ld/2] each
    long long    ld;         // elements (even)
    int          M, n_dst;
    int          zero_src;   // 1: write 0 to the a/b elements read (split-K accumulators ready for reuse)
    int          _pad;
} Dsv41ArPushArgs;

#ifdef PUSH_CPU
#define DEV static inline
#else
#include <hip/hip_runtime.h>
#define DEV static __device__ inline __attribute__((always_inline))
#endif

DEV uint16_t f2bf_canon(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    uint16_t h = (uint16_t)(u >> 16);
    return h == 0x8000u ? 0 : h;                 // -0.0 -> +0.0: never the empty marker
}

DEV void push_item(const Dsv41ArPushArgs& p, long long i) {   // i = dword index over [M][5120/2]
    const long long t = i / 2560, c = (i % 2560) * 2;
    if (t >= p.M) return;
    float v0 = p.a[t * p.ld + c], v1 = p.a[t * p.ld + c + 1];
    if (p.b) { v0 += p.b[t * p.ld + c]; v1 += p.b[t * p.ld + c + 1]; }
    if (p.zero_src) {
        float* a = (float*)p.a + t * p.ld + c;
        a[0] = 0.f; a[1] = 0.f;
        if (p.b) { float* b = (float*)p.b + t * p.ld + c; b[0] = 0.f; b[1] = 0.f; }
    }
    const uint32_t w = (uint32_t)f2bf_canon(v0) | ((uint32_t)f2bf_canon(v1) << 16);
    const long long o = t * (p.ld / 2) + c / 2;
    for (int r = 0; r < p.n_dst; ++r) {
#ifdef PUSH_CPU
        p.dst[r][o] = w;
#else
        __hip_atomic_store(p.dst[r] + o, w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    }
}

#ifdef PUSH_CPU
extern "C" void dsv41_ar_push_cpu(const Dsv41ArPushArgs* p) {
    for (long long i = 0; i < (long long)p->M * 2560; ++i) push_item(*p, i);
}
#else
extern "C" __global__ __launch_bounds__(256) void dsv41_ar_push(Dsv41ArPushArgs p) {
    push_item(p, (long long)blockIdx.x * 256 + threadIdx.x);
}
#endif
