// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 small-M MXFP8 GEMM for gfx1250 (Plasm, own source).
//
//   y[g][m][n] = sum_k x[g][m][k] * w[g][n][k]    (f32 accumulate, f32 or bf16 out)
//
// x : e4m3 rows of Kp bytes, row stride ldx (0 = Kp), + e8m0 rows of Kp/32
//     bytes, row stride ldx/32 (dynamic activation quant, block 1x32). The
//     wo_a producer writes token-major [M][G][Kp]: ldx = G*Kp, x_g = Kp.
//     Scale bytes of K padding must be finite (127); 0xff is NaN.
// w : e4m3 packed in the WMMA operand order (pack_w in gen_gemm_case.py):
//     wp[n/16][Kp/128][lane 0..31][64 B]; lane L holds row n = 16*tile + L%16,
//     bytes k = 128*step + 32*c + 16*(L/16) + [0,16) for c = 0..3
//     (the AITER OPUS make_layout_qk order, proven by its gfx1250 attention)
//   + e8m0 [N/32][Kp/32] (the checkpoint's 32x32 block scales, unchanged)
// Kp = K padded to a multiple of 128 with zero weights (shared_down K = 576 -> 640).
// N must be a multiple of 32 (one scale block row per wave pair of tiles).
//
// One workgroup = KW waves x 32 lanes owns 32 output columns (2 tiles of 16) for
// one slab of 16*MT rows (all M rows when M <= 16*MT); wave w takes K steps w, w + KW, ... and the KW partials are
// summed through LDS. v_wmma_scale_f32_16x16x128_f8f6f4: SRC0 = 16 weight rows,
// SRC1 = 16 token rows, so lane l of the accumulator holds token l % 16 and
// columns (l / 16) * 8 + [0, 8).
// Groups (wo_a: 2 groups per TP4 rank) and K slices are folded into the 1D
// grid: blockIdx.x = ((g * N/32 + column block) * kslices + slice) * mblocks + slab, mblocks =
// ceil(M / (16*MT)) (1 for M <= 16*MT: the layout is unchanged; the slab index varies fastest, so
// neighbouring workgroups read the same weights and share them in L2). With
// kslices > 1 each workgroup adds its f32 partial into y with atomics (y must
// be zeroed first, f32 output only), so small-N shapes still cover the GPU.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "dsv41_gemm_epi.h"

typedef int   i32x16 __attribute__((ext_vector_type(16)));
typedef int   i32x4  __attribute__((ext_vector_type(4)));
typedef float f32x8  __attribute__((ext_vector_type(8)));

struct dsv41_gemm_kargs {
    const uint8_t* x;     // [G][M][Kp]
    const uint8_t* xs;    // [G][M][Kp/32]
    const uint8_t* wp;    // [G][N/16][Kp/128][32][64]
    const uint8_t* ws;    // [G][N/32][Kp/32]
    void*          y;     // [G][M][ldy] f32 or bf16
    int M, N, Kp, ldy;
    int groups, out_bf16;
    long long x_g, xs_g, wp_g, ws_g, y_g;   // per-group strides (bytes; y_g in elements)
    int kslices, ldx;                       // ldx: x row stride in bytes, 0 = Kp
    Dsv41GemmEpi epi;                       // fused epilogue (mode 0 = none); needs f32 y
};
static_assert(sizeof(dsv41_gemm_kargs) == 216, "kernarg layout");

static __device__ inline uint16_t f2bf(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template<int MT, int KW>
__device__ inline void gemm_body(const dsv41_gemm_kargs& a) {
    constexpr int NT = 2;
    __shared__ float red[KW > 1 ? KW * MT * NT * 32 * 8 : 1];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int wg_per_g = a.N >> 5;
    const int mblocks = (a.M + 16 * MT - 1) / (16 * MT);
    const int mb = blockIdx.x % mblocks;
    const int kn = blockIdx.x / mblocks;
    const int ks = kn % a.kslices;
    const int nb = kn / a.kslices;
    const int m0 = mb * 16 * MT;                 // first row of this slab
    const int m_end = m0 + 16 * MT < a.M ? m0 + 16 * MT : a.M;
    const int g  = nb / wg_per_g;
    const int n0 = (nb - g * wg_per_g) << 5;
    const int steps = a.Kp >> 7;
    // balanced slices: no slice is empty while kslices <= steps
    const int s_begin = steps * ks / a.kslices;
    const int s_end = steps * (ks + 1) / a.kslices;
    const long long ldx = a.ldx ? a.ldx : a.Kp;
    const long long ldxs = ldx >> 5;
    const bool atomic = a.kslices > 1;
    const int kb = a.Kp >> 5;                     // scale blocks per row

    const uint8_t* x  = a.x + g * a.x_g;
    const uint8_t* xs = a.xs + g * a.xs_g;
    const uint8_t* wp = a.wp + g * a.wp_g + (long long)(n0 >> 4) * steps * 2048;
    const uint8_t* ws = a.ws + g * a.ws_g + (long long)(n0 >> 5) * kb;

    f32x8 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[mt][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    int rowoff[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = m0 + mt * 16 + (lane & 15);
        r = r < m_end ? r : m_end - 1;            // rows past the slab compute garbage that is never stored
        rowoff[mt] = r;
    }
    const int half = (lane >> 4) * 16;

#pragma unroll 2
    for (int s = s_begin + wave; s < s_end; s += KW) {
        i32x16 bw[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#ifdef GEMM_PLANAR
            const i32x4* p = reinterpret_cast<const i32x4*>(wp + ((long long)t * steps + s) * 2048 + lane * 16);
            const i32x4 q0 = __builtin_nontemporal_load(p + 0), q1 = __builtin_nontemporal_load(p + 32);
            const i32x4 q2 = __builtin_nontemporal_load(p + 64), q3 = __builtin_nontemporal_load(p + 96);
#else
            const i32x4* p = reinterpret_cast<const i32x4*>(wp + ((long long)t * steps + s) * 2048 + lane * 64);
            const i32x4 q0 = __builtin_nontemporal_load(p + 0), q1 = __builtin_nontemporal_load(p + 1);
            const i32x4 q2 = __builtin_nontemporal_load(p + 2), q3 = __builtin_nontemporal_load(p + 3);
#endif
            bw[t] = i32x16{q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3],
                           q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]};
        }
        // the scale operand must be a VGPR: v_wmma_scale_f32_16x16x128_f8f6f4 with an SGPR scaleA (from
        // readfirstlane) gives wrong results on gfx1250 (GPU: rel 3.5e4); keep sw in a VGPR
        int sw = *reinterpret_cast<const int*>(ws + s * 4); asm volatile("" : "+v"(sw));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint8_t* xr = x + (long long)rowoff[mt] * ldx + s * 128 + half;
            const i32x4 q0 = *reinterpret_cast<const i32x4*>(xr + 0);
            const i32x4 q1 = *reinterpret_cast<const i32x4*>(xr + 32);
            const i32x4 q2 = *reinterpret_cast<const i32x4*>(xr + 64);
            const i32x4 q3 = *reinterpret_cast<const i32x4*>(xr + 96);
            const i32x16 ax = i32x16{q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3],
                                     q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]};
            const int sx = *reinterpret_cast<const int*>(xs + (long long)rowoff[mt] * ldxs + s * 4);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[mt][t] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw[t], 0, ax, (short)0, acc[mt][t], 0, 0, sw, 0, 0, sx, false, false);
            }
        }
    }

    // lane l: token m = 16*mt + l%16, columns n0 + 16*t + 8*(l/16) + i
    if constexpr (KW > 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    red[(((wave * MT + mt) * NT + t) * 32 + lane) * 8 + i] = acc[mt][t][i];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        constexpr int E = MT * NT * 32 * 8;
        for (int e = threadIdx.x; e < E; e += KW * 32) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < KW; ++w) v += red[w * E + e];
            const int i = e & 7, l = (e >> 3) & 31, t = (e >> 8) % NT, mt = (e >> 8) / NT;
            const int m = m0 + mt * 16 + (l & 15);
            const int n = n0 + t * 16 + (l >> 4) * 8 + i;
            if (m < m_end) {
                const long long o = g * a.y_g + (long long)m * a.ldy + n;
                if (atomic)          __hip_atomic_fetch_add(reinterpret_cast<float*>(a.y) + o, v, __ATOMIC_RELAXED,
                                                            __HIP_MEMORY_SCOPE_AGENT);
                else if (a.out_bf16) reinterpret_cast<uint16_t*>(a.y)[o] = f2bf(v);
                else                 reinterpret_cast<float*>(a.y)[o] = v;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m = m0 + mt * 16 + (lane & 15);
            if (m >= m_end) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const long long o = g * a.y_g + (long long)m * a.ldy + n0 + t * 16 + (lane >> 4) * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (atomic)          __hip_atomic_fetch_add(reinterpret_cast<float*>(a.y) + o + i, acc[mt][t][i],
                                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    else if (a.out_bf16) reinterpret_cast<uint16_t*>(a.y)[o + i] = f2bf(acc[mt][t][i]);
                    else                 reinterpret_cast<float*>(a.y)[o + i] = acc[mt][t][i];
                }
            }
        }
    }
    if (a.epi.mode == EPI_NONE) return;
    // Fused epilogue on the final f32 block: the last arriving K slice (or the only one) runs it.
    __shared__ uint32_t s_last;
    if (atomic) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __builtin_amdgcn_s_barrier();
        if (threadIdx.x == 0) {
            uint32_t* c = a.epi.cnt + (long long)nb * mblocks + mb;   // [groups * N/32][mblocks]
            const uint32_t old = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = old == (uint32_t)a.kslices - 1;
            if (s_last) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        if (!s_last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    } else {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }
    dsv41_gemm_epilogue(&a.epi, reinterpret_cast<float*>(a.y), a.y_g, a.ldy, m0, m_end, a.N, g, n0, threadIdx.x, KW * 32);
}

#define DSV41_GEMM(MT, KW)                                                                          \
    extern "C" __global__ __launch_bounds__(KW * 32) void dsv41_gemm_mxfp8_m##MT##_kw##KW(dsv41_gemm_kargs a) { \
        gemm_body<MT, KW>(a);                                                                       \
    }

DSV41_GEMM(1, 8)   // M <= 16  (decode B1/B2: 6 / 12 rows)
DSV41_GEMM(1, 4)   // M <= 16, fewer than 8 K steps per slice
DSV41_GEMM(2, 8)   // M <= 32
DSV41_GEMM(2, 4)   // M <= 32, fewer than 8 K steps per slice
DSV41_GEMM(4, 4)   // M <= 64
DSV41_GEMM(6, 4)   // M <= 96 in one slab; M > 96: ceil(M / 96) slabs (prefill and mixed steps)
