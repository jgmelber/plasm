// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 hyper-connection seam kernel (see dsv41_hc_seam.h). Written as
// phases between workgroup barriers so the same code runs on the GPU and in
// the CPU workgroup simulator (HC_CPU: each phase runs for tid 0..255 in turn,
// workgroups run one after another, so the last-workgroup path is exercised).
#include "dsv41_hc_seam.h"   // ../hc_src via -I

// No FMA contraction: S and xb then match the reference rounding bit for bit
// on the GPU too (the kernel is memory bound, the cost is nil).
#ifdef __clang__
#pragma clang fp contract(off)
#endif

#ifdef HC_CPU
#include <math.h>
#include <string.h>
#define DEV static inline
#define LDS_DECL
extern "C" int lamport_unfilled;
int lamport_unfilled;
#else
#include <hip/hip_runtime.h>
#define DEV static __device__ inline __attribute__((always_inline))
#endif

DEV float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
DEV uint16_t f2bf(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
DEV float bfr(float f) { return bf2f(f2bf(f)); }
// Positive denominators only (Sinkhorn sums + eps, 1 + exp): hardware reciprocal
//.
DEV float inv_pos(float x) {
#ifdef HC_CPU
    return 1.f / x;
#else
    return __builtin_amdgcn_rcpf(x);
#endif
}
DEV float sigm(float x) { return inv_pos(1.f + expf(-x)); }

// float -> e4m3fn, round to nearest even, saturating at 448 (input is already clamped)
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

// ue8m0 scale: 2^ceil(log2(amax / 448)), amax floored at 1e-4 (act_quant round_scale)
DEV int ue8m0_exp(float amax) {
    float s = fmaxf(amax, 1e-4f) * (1.f / 448.f);
    uint32_t u; __builtin_memcpy(&u, &s, 4);
    int e = (int)((u >> 23) & 0xff) - 127;
    if (u & 0x7fffff) e += 1;
    return e;
}

// Lamport receive: wait until both bf16 halves are written, then re-arm.
#ifdef HC_CPU
DEV uint32_t lamport_take(uint32_t* p, uint32_t* err) {
    const uint32_t w = *p;
    if (((w & 0xffffu) == 0x8000u || (w >> 16) == 0x8000u) && err) *err = 1;
    if ((w & 0xffffu) == 0x8000u || (w >> 16) == 0x8000u) lamport_unfilled = 1;   // would spin on the GPU
    *p = HC_LAMPORT_EMPTY;
    return w;
}
#else
DEV uint32_t lamport_take(uint32_t* p, uint32_t* err) {
    uint32_t w;
    for (uint32_t n = 0;; ++n) {
        w = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((w & 0xffffu) != 0x8000u && (w >> 16) != 0x8000u) break;
        if (n == (1u << 20)) {
            if (err) __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            break;
        }
    }
    __hip_atomic_store(p, HC_LAMPORT_EMPTY, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return w;
}
#endif

struct ThreadState {
    float s[HC_TG][HC_MULT][2];   // bf16-rounded S of the thread's 2 columns
    float acc[HC_RED];
};

struct Shared {
    float red[HC_THREADS][HC_RED + 1];
    float rms[HC_TG];
    uint32_t last;
};

// Phase 1: S, xB, partial mixes and sums of squares for the thread's columns.
DEV void phase1(const Dsv41HcSeamArgs& a, int g, int ch, int tid, ThreadState& T, Shared& sh) {
    const int d = ch * HC_CHUNK + 2 * tid;
    for (int i = 0; i < HC_RED; ++i) T.acc[i] = 0.f;
    for (int tt = 0; tt < HC_TG; ++tt) {
        const int t = g * HC_TG + tt;
        if (t >= a.M) {
            for (int k = 0; k < HC_MULT; ++k) T.s[tt][k][0] = T.s[tt][k][1] = 0.f;
            continue;
        }
        const float* c = a.coef_in + (long long)t * HC_MIX;
        const bool ident = (a.src_kind & HC_SRC_IDENTITY) != 0;
        float o[2] = {0.f, 0.f};
        if (ident) {
            // S = R: no sources, no hc_post (Engram HC_MIX)
        } else if (a.src_kind & HC_SRC_LAMPORT) {
            float v0 = 0.f, v1 = 0.f;
            for (int s = 0; s < a.n_src; ++s) {
                uint32_t* p = (uint32_t*)a.src[s] + (((long long)t * a.src_ld + d) >> 1);
                const uint32_t w = lamport_take(p, a.lamport_err);
                v0 += bf2f((uint16_t)(w & 0xffffu));
                v1 += bf2f((uint16_t)(w >> 16));
            }
            o[0] = bfr(v0);
            o[1] = bfr(v1);
        } else {
            for (int dd = 0; dd < 2; ++dd) {
                float v = 0.f;
                for (int s = 0; s < a.n_src; ++s) v += a.src[s][(long long)t * a.src_ld + d + dd];
                o[dd] = bfr(v);
            }
        }
        float r[HC_MULT][2];
        for (int j = 0; j < HC_MULT; ++j)
            for (int dd = 0; dd < 2; ++dd) r[j][dd] = bf2f(a.R[((long long)t * HC_MULT + j) * HC_DIM + d + dd]);
        float ssq = 0.f;
        for (int k = 0; k < HC_MULT; ++k)
            for (int dd = 0; dd < 2; ++dd) {
                float sv;
                if (ident) {
                    sv = r[k][dd];
                } else {
                    float mix = c[8 + 0 * 4 + k] * r[0][dd];
                    mix += c[8 + 1 * 4 + k] * r[1][dd];
                    mix += c[8 + 2 * 4 + k] * r[2][dd];
                    mix += c[8 + 3 * 4 + k] * r[3][dd];
                    sv = bfr(c[4 + k] * o[dd] + mix);
                }
                T.s[tt][k][dd] = sv;
                if (a.S) a.S[((long long)t * HC_MULT + k) * HC_DIM + d + dd] = f2bf(sv);
                ssq += sv * sv;
            }
        float xsq = 0.f;
        if (a.norm_w) for (int dd = 0; dd < 2; ++dd) {
            float x = c[0] * T.s[tt][0][dd];
            x += c[1] * T.s[tt][1][dd];
            x += c[2] * T.s[tt][2][dd];
            x += c[3] * T.s[tt][3][dd];
            const uint16_t xb = f2bf(x);
            a.xb[(long long)t * HC_DIM + d + dd] = xb;
            xsq += bf2f(xb) * bf2f(xb);
        }
        T.acc[tt * 26 + 24] = ssq;
        T.acc[tt * 26 + 25] = xsq;
    }
    if (a.fn) {
        for (int m = 0; m < HC_MIX; ++m) {
            float f[HC_MULT][2];
            for (int k = 0; k < HC_MULT; ++k)
                for (int dd = 0; dd < 2; ++dd) f[k][dd] = a.fn[(long long)m * HC_FLAT + k * HC_DIM + d + dd];
            for (int tt = 0; tt < HC_TG; ++tt) {
                float p = 0.f;
                for (int k = 0; k < HC_MULT; ++k)
                    for (int dd = 0; dd < 2; ++dd) p += T.s[tt][k][dd] * f[k][dd];
                T.acc[tt * 26 + m] = p;
            }
        }
    }
    for (int i = 0; i < HC_RED; ++i) sh.red[tid][i] = T.acc[i];
}

// Phase 2: column sums over the 256 threads (fixed order) -> part[t][ch][26].
DEV void phase2(const Dsv41HcSeamArgs& a, int g, int ch, int tid, Shared& sh) {
    if (tid >= HC_RED) return;
    const int tt = tid / 26, i = tid % 26, t = g * HC_TG + tt;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int r = 0; r < HC_THREADS; r += 4) {
        s0 += sh.red[r + 0][tid]; s1 += sh.red[r + 1][tid];
        s2 += sh.red[r + 2][tid]; s3 += sh.red[r + 3][tid];
    }
    if (t < a.M) a.part[((long long)t * HC_NCH + ch) * 26 + i] = (s0 + s1) + (s2 + s3);
}

// Phase 3 (last workgroup of the group): mixes, Sinkhorn, coef_out; rms of xB.
DEV void phase3(const Dsv41HcSeamArgs& a, int g, int tid, Shared& sh) {
    if (tid >= HC_TG) return;
    const int t = g * HC_TG + tid;
    if (t >= a.M) { sh.rms[tid] = 0.f; return; }
    const float* p = a.part + (long long)t * HC_NCH * 26;
    float mixes[HC_MIX], ssq = 0.f, xsq = 0.f;
    for (int m = 0; m < HC_MIX; ++m) mixes[m] = 0.f;
    for (int c = 0; c < HC_NCH; ++c) {
        for (int m = 0; m < HC_MIX; ++m) mixes[m] += p[c * 26 + m];
        ssq += p[c * 26 + 24];
        xsq += p[c * 26 + 25];
    }
    sh.rms[tid] = 1.f / sqrtf(xsq * (1.f / HC_DIM) + a.norm_eps);
    if (!a.fn) return;
    const float rs = 1.f / sqrtf(ssq * (1.f / HC_FLAT) + a.norm_eps);
    for (int m = 0; m < HC_MIX; ++m) mixes[m] *= rs;
    float* out = a.coef_out + (long long)t * HC_MIX;
    const float eps = a.hc_eps;
    for (int j = 0; j < 4; ++j) out[j] = sigm(mixes[j] * a.scale[0] + a.base[j]) + eps;
    for (int j = 0; j < 4; ++j) out[4 + j] = 2.f * sigm(mixes[4 + j] * a.scale[1] + a.base[4 + j]);
    float cm[4][4];
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k) cm[j][k] = mixes[8 + 4 * j + k] * a.scale[2] + a.base[8 + 4 * j + k];
    for (int j = 0; j < 4; ++j) {                         // row softmax + eps
        float mx = fmaxf(fmaxf(cm[j][0], cm[j][1]), fmaxf(cm[j][2], cm[j][3])), sum = 0.f;
        for (int k = 0; k < 4; ++k) { cm[j][k] = expf(cm[j][k] - mx); sum += cm[j][k]; }
        for (int k = 0; k < 4; ++k) cm[j][k] = cm[j][k] * inv_pos(sum) + eps;
    }
    for (int it = 0; it < a.sinkhorn_iters; ++it) {
        if (it > 0)
            for (int j = 0; j < 4; ++j) {                 // row normalize
                const float rsum = cm[j][0] + cm[j][1] + cm[j][2] + cm[j][3];
                for (int k = 0; k < 4; ++k) cm[j][k] = cm[j][k] * inv_pos(rsum + eps);
            }
        for (int k = 0; k < 4; ++k) {                     // column normalize
            const float csum = cm[0][k] + cm[1][k] + cm[2][k] + cm[3][k];
            for (int j = 0; j < 4; ++j) cm[j][k] = cm[j][k] * inv_pos(csum + eps);
        }
    }
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k) out[8 + 4 * j + k] = cm[j][k];
}

// Phase 4 (last workgroup): RMSNorm + MXFP8 quant, one 32-column group per item.
DEV void phase4(const Dsv41HcSeamArgs& a, int g, int tid, Shared& sh) {
    if (!a.norm_w) return;                                // post only (Engram HC_POST)
    for (int it = tid; it < HC_TG * (HC_DIM / 32); it += HC_THREADS) {
        const int tt = it / (HC_DIM / 32), grp = it % (HC_DIM / 32), t = g * HC_TG + tt;
        if (t >= a.M) continue;
        const float rms = sh.rms[tt];
        float y[32], amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            const int d = grp * 32 + i;
            const float x = bf2f(a.xb[(long long)t * HC_DIM + d]);
            y[i] = bfr(bf2f(a.norm_w[d]) * (x * rms));
            amax = fmaxf(amax, fabsf(y[i]));
            if (a.xn) a.xn[(long long)t * HC_DIM + d] = f2bf(y[i]);
        }
        const int e = ue8m0_exp(amax);
        const float inv = ldexpf(1.f, -e);
        for (int i = 0; i < 32; ++i) {
            const float q = fminf(fmaxf(y[i] * inv, -448.f), 448.f);
            a.xq[(long long)t * HC_DIM + grp * 32 + i] = f2e4m3(q);
        }
        a.xs[(long long)t * (HC_DIM / 32) + grp] = (uint8_t)(e + 127);
    }
}

#ifdef HC_CPU
// CPU workgroup simulator: workgroups in grid order, phases for tid 0..255.
static Shared g_sh;
static ThreadState g_ts[HC_THREADS];
// reductions run by the last call (exactly one per token group is correct)
extern "C" int dsv41_hc_seam_cpu_reductions;
int dsv41_hc_seam_cpu_reductions;
extern "C" void dsv41_hc_seam_cpu(const Dsv41HcSeamArgs* ap, int wg_order_seed) {
    dsv41_hc_seam_cpu_reductions = 0;
    const Dsv41HcSeamArgs& a = *ap;
    const int groups = (a.M + HC_TG - 1) / HC_TG, n = groups * HC_NCH;
    for (int i = 0; i < n; ++i) {
        // a fixed permutation of workgroup order: the last arriver differs per seed
        // stride n-1 is coprime with n: a true permutation for every grid
        const int b = (int)(((long long)i * (n - 1) + wg_order_seed) % n);
        const int g = b / HC_NCH, ch = b % HC_NCH;
        for (int tid = 0; tid < HC_THREADS; ++tid) phase1(a, g, ch, tid, g_ts[tid], g_sh);
        for (int tid = 0; tid < HC_THREADS; ++tid) phase2(a, g, ch, tid, g_sh);
        const uint32_t old = a.counters[g]++;
        if (old != HC_NCH - 1) continue;
        ++dsv41_hc_seam_cpu_reductions;
        for (int tid = 0; tid < HC_THREADS; ++tid) phase3(a, g, tid, g_sh);
        for (int tid = 0; tid < HC_THREADS; ++tid) phase4(a, g, tid, g_sh);
        a.counters[g] = 0;
    }
}
#else
extern "C" __global__ __launch_bounds__(HC_THREADS) void dsv41_hc_seam(Dsv41HcSeamArgs a) {
    __shared__ Shared sh;
    ThreadState T;
    const int tid = threadIdx.x;
    const int g = blockIdx.x / HC_NCH, ch = blockIdx.x % HC_NCH;
    phase1(a, g, ch, tid, T, sh);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    phase2(a, g, ch, tid, sh);
    // publish S, xb, part device-wide, then count this workgroup in
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0)
        sh.last = __hip_atomic_fetch_add(a.counters + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == HC_NCH - 1;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");    // see the other workgroups' xb and part
    phase3(a, g, tid, sh);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    phase4(a, g, tid, sh);
    if (tid == 0) __hip_atomic_store(a.counters + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
