// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 MoE unified 32-row-tile router kernel v3 (dsv41_router_v3, M = 1..2048):
//   - Unified across M <= 96 (decode) and M > 96 (prefill, up to 2048):
//     * RT_V3_TILE_M = 32 rows/tile -> nt = ceil(M/32) <= 64 tiles
//     * counter[0..nt] uses <= 65 u32 <= 96 u32 (strictly inside KC_ROUTER)
//     * B_ROUTER_PART scratch: scores at part+0 (M*E), cnt at part+M*E (nt*E),
//       rank at cnt+nt*E (M*top_k) -> always fits inside 8*M*E u32s (even for M <= 96!)
//   - 3x parallelism & 3x less tail work per tile vs 96-row tiles:
//     * tile = mb, tile_wgs = E/32 (12 WGs for E=384) -> 3x less atomic contention
//     * M=96: 3 parallel tile-finisher WGs; M=1024: 32 parallel tile-finisher WGs
//     * RT_MASKW = 6 u32/expert (mask[384][6] = 9,216 B -> 3x faster clear & popc)
//     * rt_phase5_fast: 32 rows / 8 waves = 4 rows/wave (RT_CHOOSE_U=2, 2 iters -> 3x faster)
//     * rt_tile_counts: np <= 192 < 256 -> single-pass rank without outer loop
//   - Compact LDS: 51,460 B (6 WGs/CU on gfx1250 320 KB LDS), <= 96 VGPRs, 0 spills
//   - Fast Phase 7: RT_P7_BATCH=8 overlapped loads, exact magic-multiply token = (p*mul_k)>>17,
//     tile = token >> 5 (zero 64-bit mul/div), aligned u32x4 zero/token tail padding.
//   - 100% bit-exact with k_dsv41_router.bin (M <= 96) and k_dsv41_router_big_v2.bin (M > 96).
#include "dsv41_router.h"

#ifdef __clang__
#pragma clang fp contract(off)
#endif

#ifdef RT_CPU
#include <math.h>
#define DEV static inline
static inline uint32_t popc(uint32_t x) { return (uint32_t)__builtin_popcount(x); }
static inline void lds_or(uint32_t* p, uint32_t v) { *p |= v; }
#else
#include <hip/hip_runtime.h>
#define DEV static __device__ inline __attribute__((always_inline))
static __device__ inline uint32_t popc(uint32_t x) { return (uint32_t)__builtin_popcount(x); }
static __device__ inline void lds_or(uint32_t* p, uint32_t v) {
    __hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
#endif

DEV float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

#define RT_V3_TILE_M    32
#define RT_V3_MAX_M     2048
#define RT_V3_MAX_T     ((RT_V3_MAX_M + RT_V3_TILE_M - 1) / RT_V3_TILE_M)  // 64 row tiles
#define RT_V3_MAX_PICKS (RT_V3_TILE_M * RT_MAX_TOPK)                       // 192 picks/tile
#define RT_V3_MASKW     (RT_V3_MAX_PICKS / 32)                             // 6 u32 words/expert

static_assert(RT_V3_MAX_T == 64, "64 tiles max for M <= 2048");
static_assert(1 + RT_V3_MAX_T <= 96, "counter[0..nt] must fit inside 96-u32 KC_ROUTER");
static_assert(RT_V3_MAX_PICKS <= RT_THREADS, "one pick per thread max in rt_tile_counts");
static_assert((RT_MAX_E * RT_V3_MASKW) % 4 == 0, "16-byte aligned mask clear");

#ifndef RT_CHOOSE_U
#define RT_CHOOSE_U 2
#endif

#ifndef RT_P7_BATCH
#define RT_P7_BATCH 8
#endif

struct RtShared {
    union {
        float red[8][2][16][33];                      // 33,792 B: [kw][mt][j_row][col], 0 bank conflicts
        struct {
            uint32_t mask[RT_MAX_E][RT_V3_MASKW];     //  9,216 B: tile pick bitmasks (6 u32/expert)
            int32_t  ids[RT_V3_MAX_PICKS];            //    768 B: tile pick expert ids (<= 192)
        } b;                                          //  9,984 B
        struct {
            uint16_t pre[RT_V3_MAX_T][RT_MAX_E];      // 49,152 B: prefix pick counts per tile (<= 2048)
            uint16_t tot[RT_MAX_E];                   //    768 B: total picks per expert (<= 2048)
        } f;                                          // 49,920 B
    } u;
    uint16_t ntask[RT_MAX_E];                         //    768 B: tasks per expert (<= 128)
    uint16_t toff[RT_MAX_E];                          //    768 B: exclusive task offset (<= 12288)
    uint32_t last;                                    //      4 B: atomic arrival flag
};

static_assert(sizeof(RtShared) == 51460, "RtShared size must stay compact (51,460 B -> 6 WGs/CU)");

struct RtRows { int m0, n; };

// softplus with torch's threshold 20, from exp/log only (no ocml on the GPU):
DEV float sqrt_softplus(float x) {
    if (x > 20.f) return sqrtf(x);
    const float y = expf(-fabsf(x));
    const float l = y < 1e-2f ? y * (1.f - y * (0.5f - y * (1.f / 3.f))) : logf(1.f + y);
    return sqrtf(fmaxf(x, 0.f) + l);
}

// ------------------------------------------------- 32x32 BF16 WMMA scores (1x1x8)
// Each wave computes 32x32 (2x2 WMMA tiles of 16x16x32) over 640 K columns (20 k-steps).
// Bit-exact K-reduction order with k_dsv41_router and k_dsv41_router_big_v2.
#define RT_KW_V3     (RT_DIM / 8)                     // 640 columns per K-wave
#define RT_KSTEPS_V3 (RT_KW_V3 / 32)                  // 20 WMMA k-steps

#ifndef RT_CPU
typedef __bf16 rt_bf16x16 __attribute__((ext_vector_type(16)));
typedef unsigned short rt_u16x16 __attribute__((ext_vector_type(16)));
typedef float rt_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t rt_u32x4 __attribute__((ext_vector_type(4)));

DEV rt_bf16x16 rt_frag(const uint16_t* p) {
    const rt_u16x16 v = *reinterpret_cast<const rt_u16x16*>(p);
    return __builtin_bit_cast(rt_bf16x16, v);
}

DEV void rt_mma_unit_v3(const Dsv41RouterArgs& a, int eb, int mb, int tid, RtShared& sh) {
    const int wave = tid >> 5, l = tid & 31;
    const int r0 = mb * 32 + (l & 15), r1 = r0 + 16;
    const bool two = mb * 32 + 16 < a.M;
    const long long col = (long long)wave * RT_KW_V3 + (l >> 4) * 16;
    const uint16_t* w0 = a.w + (long long)(eb * 32 + (l & 15)) * RT_DIM + col;
    const uint16_t* w1 = a.w + (long long)(eb * 32 + 16 + (l & 15)) * RT_DIM + col;
    // Clamp out-of-range rows to row 0 (always valid since M >= 1); rows >= M are never stored to a.part.
    const uint16_t* x0 = a.xn + (long long)(r0 < a.M ? r0 : 0) * RT_DIM + col;
    const uint16_t* x1 = a.xn + (long long)(r1 < a.M ? r1 : 0) * RT_DIM + col;
    rt_f32x8 c00 = {}, c10 = {}, c01 = {}, c11 = {};
    if (two) {
#pragma unroll 2
        for (int s = 0; s < RT_KSTEPS_V3; ++s) {
            const rt_bf16x16 wf0 = rt_frag(w0 + 32 * s);
            const rt_bf16x16 wf1 = rt_frag(w1 + 32 * s);
            const rt_bf16x16 xf0 = rt_frag(x0 + 32 * s);
            const rt_bf16x16 xf1 = rt_frag(x1 + 32 * s);
            c00 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf0, false, xf0, (short)0, c00, false, false);
            c10 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf1, false, xf0, (short)0, c10, false, false);
            c01 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf0, false, xf1, (short)0, c01, false, false);
            c11 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf1, false, xf1, (short)0, c11, false, false);
        }
    } else {
#pragma unroll 4
        for (int s = 0; s < RT_KSTEPS_V3; ++s) {
            const rt_bf16x16 wf0 = rt_frag(w0 + 32 * s);
            const rt_bf16x16 wf1 = rt_frag(w1 + 32 * s);
            const rt_bf16x16 xf0 = rt_frag(x0 + 32 * s);
            c00 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf0, false, xf0, (short)0, c00, false, false);
            c10 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf1, false, xf0, (short)0, c10, false, false);
        }
    }
    const int i_hi = l >> 4, j_row = l & 15;
    const int b0 = (i_hi << 4);
    const int b1 = b0 | 8;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        sh.u.red[wave][0][j_row][b0 | v] = c00[v];
        sh.u.red[wave][0][j_row][b1 | v] = c10[v];
    }
    if (two) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            sh.u.red[wave][1][j_row][b0 | v] = c01[v];
            sh.u.red[wave][1][j_row][b1 | v] = c11[v];
        }
    }
}

#else
// CPU reference model of the exact same 32x32 WMMA unit and lane layout
static void rt_mma_unit_v3_cpu(const Dsv41RouterArgs& a, int eb, int mb, RtShared& sh) {
    const bool two = mb * 32 + 16 < a.M;
    for (int kw = 0; kw < 8; ++kw) {
        float c[2][2][32][8] = {};
        for (int s = 0; s < RT_KSTEPS_V3; ++s) {
            float A[2][16][32], B[2][16][32];
            for (int l = 0; l < 32; ++l) {
                const int r0 = mb * 32 + (l & 15), r1 = r0 + 16;
                const bool v0 = r0 < a.M, v1 = r1 < a.M;
                const long long col = (long long)kw * RT_KW_V3 + (l >> 4) * 16 + 32 * s;
                for (int k = 0; k < 16; ++k) {
                    const int kc = (l >> 4) * 16 + k;
                    A[0][l & 15][kc] = bf2f(a.w[(long long)(eb * 32 + (l & 15)) * RT_DIM + col + k]);
                    A[1][l & 15][kc] = bf2f(a.w[(long long)(eb * 32 + 16 + (l & 15)) * RT_DIM + col + k]);
                    B[0][l & 15][kc] = v0 ? bf2f(a.xn[(long long)r0 * RT_DIM + col + k]) : 0.f;
                    B[1][l & 15][kc] = v1 ? bf2f(a.xn[(long long)r1 * RT_DIM + col + k]) : 0.f;
                }
            }
            for (int mt = 0; mt < (two ? 2 : 1); ++mt)
                for (int et = 0; et < 2; ++et)
                    for (int i = 0; i < 16; ++i)
                        for (int j = 0; j < 16; ++j) {
                            float d = 0.f;
                            for (int k = 0; k < 32; ++k) d += A[et][i][k] * B[mt][j][k];
                            c[et][mt][(i / 8) * 16 + j][i & 7] += d;
                        }
        }
        for (int mt = 0; mt < (two ? 2 : 1); ++mt)
            for (int et = 0; et < 2; ++et)
                for (int l = 0; l < 32; ++l) {
                    const int i_hi = l >> 4, j_row = l & 15;
                    const int base = (i_hi << 4) | (et << 3);
                    for (int v = 0; v < 8; ++v) sh.u.red[kw][mt][j_row][base | v] = c[et][mt][l][v];
                }
    }
}
#endif

// 0-bank-conflict LDS reduction + 100% coalesced 128B global stores to part[row][eb*32 + 0..31].
DEV void rt_mma_reduce_v3(const Dsv41RouterArgs& a, int eb, int mb, int tid, RtShared& sh) {
    const int wave = tid >> 5, lane = tid & 31;
    const int col = ((lane & 8) << 1) | ((lane & 16) >> 1) | (lane & 7);
    const int e = eb * 32 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rl = wave + j * 8;
        const int row = mb * 32 + rl;
        if (row < a.M) {
            const int mt = rl >> 4, j_row = rl & 15;
            float s = 0.f;
#pragma unroll
            for (int kw = 0; kw < 8; ++kw) s += sh.u.red[kw][mt][j_row][col];
            a.part[(long long)row * a.E + e] = sqrt_softplus(s / a.gate_temp);
        }
    }
}

// ------------------------------------------------- Wave-collective primitives
#ifdef RT_CPU
#include "dsv41_router_wave_cpu.h"
DEV uint32_t gather32(uint32_t v, uint32_t lane) { return wave::exchange(1, v, lane); }
DEV uint32_t ballot32(bool b) { return wave::exchange(2, b); }
#else
DEV uint32_t gather32(uint32_t v, uint32_t lane) { return __builtin_amdgcn_ds_bpermute(lane * 4, v); }
DEV uint32_t ballot32(bool b) { return __builtin_amdgcn_ballot_w32(b); }
#endif

template<int Mask>
DEV float across(float v, int lane) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
#ifndef RT_CPU
    if constexpr (Mask < 16) u = __builtin_amdgcn_mov_dpp(u, 0x160 + Mask, 15, 15, false);
    else
#endif
    u = gather32(u, lane ^ Mask);
    return __builtin_bit_cast(float, u);
}

DEV void rt_ld4(const float* p, float* o) {
#ifdef RT_CPU
    __builtin_memcpy(o, p, 16);
#else
    typedef float f4 __attribute__((ext_vector_type(4)));
    const f4 v = *reinterpret_cast<const f4*>(p);
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
#endif
}

// Vectorized 16-byte mask clear (9,216 B = 576 uint4 stores -> <= 3 iterations per thread, 3x smaller than v2).
DEV void rt_clear_masks(int tid, RtShared& sh) {
#ifdef RT_CPU
    for (int i = tid; i < RT_MAX_E * RT_V3_MASKW; i += RT_THREADS) (&sh.u.b.mask[0][0])[i] = 0;
#else
    rt_u32x4* dst = reinterpret_cast<rt_u32x4*>(&sh.u.b.mask[0][0]);
    const rt_u32x4 z = {0u, 0u, 0u, 0u};
    constexpr int N4 = (RT_MAX_E * RT_V3_MASKW) / 4;
#pragma unroll
    for (int i = tid; i < N4; i += RT_THREADS) dst[i] = z;
#endif
}

// Fast top-k selection for model pairs (E=384/top_k=6, E=128/top_k=3). Reads scores from a.part directly.
// With RT_V3_TILE_M=32 and RT_CHOOSE_U=2: at most 2 loop iterations per wave (3x fewer than v2's 6 iters).
template<int N, int K>
DEV void choose(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
    static_assert(N % 4 == 0, "16-byte score loads");
    const int lane = tid & 31, first = lane * N;
    float bias[N];
#pragma unroll
    for (int i = 0; i < N; ++i) bias[i] = a.bias[first + i];
    for (int t0 = tid / 32; t0 < R.n; t0 += 8 * RT_CHOOSE_U) {
        float raw[RT_CHOOSE_U][N], scores[RT_CHOOSE_U][N];
        int own_id[RT_CHOOSE_U];
        float own_weight[RT_CHOOSE_U], sum[RT_CHOOSE_U];
#pragma unroll
        for (int u = 0; u < RT_CHOOSE_U; ++u) {
            const int t = t0 + 8 * u, tc = t < R.n ? t : t0;
            const float* row = a.part + (long long)(R.m0 + tc) * a.E + first;
#pragma unroll
            for (int i = 0; i < N; i += 4) rt_ld4(row + i, &raw[u][i]);
        }
#pragma unroll
        for (int u = 0; u < RT_CHOOSE_U; ++u) {
#pragma unroll
            for (int i = 0; i < N; ++i) scores[u][i] = raw[u][i] + bias[i];
            own_id[u] = 0; own_weight[u] = 0.f; sum[u] = 0.f;
        }
#pragma clang loop unroll(disable)
        for (int k = 0; k < K; ++k) {
            float v[RT_CHOOSE_U], best[RT_CHOOSE_U], rsel[RT_CHOOSE_U];
            int local[RT_CHOOSE_U];
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) {
                local[u] = 0; v[u] = scores[u][0]; rsel[u] = raw[u][0];
#pragma unroll
                for (int i = 1; i < N; ++i) {
                    if (scores[u][i] > v[u]) { local[u] = i; v[u] = scores[u][i]; rsel[u] = raw[u][i]; }
                }
                best[u] = fmaxf(v[u], across<1>(v[u], lane));
            }
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) best[u] = fmaxf(best[u], across<2>(best[u], lane));
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) best[u] = fmaxf(best[u], across<4>(best[u], lane));
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) best[u] = fmaxf(best[u], across<8>(best[u], lane));
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) best[u] = fmaxf(best[u], across<16>(best[u], lane));
#pragma unroll
            for (int u = 0; u < RT_CHOOSE_U; ++u) {
                const uint32_t mask = ballot32(v[u] == best[u]);
                const uint32_t src = mask ? __builtin_ctz(mask) : 0u;
                const int e = gather32(first + local[u], src);
                const float w = __builtin_bit_cast(float, gather32(__builtin_bit_cast(uint32_t, rsel[u]), src));
#pragma unroll
                for (int i = 0; i < N; ++i) if (first + i == e) scores[u][i] = -__builtin_inff();
                sum[u] += w;
                if (k == lane) { own_id[u] = e; own_weight[u] = w; }
            }
        }
#pragma unroll
        for (int u = 0; u < RT_CHOOSE_U; ++u) {
            const int t = t0 + 8 * u;
            if (t < R.n && lane < K) {
                const int p = t * K + lane;
                const float w = (own_weight[u] / (sum[u] + 1.e-20f)) * a.route_scale;
                sh.u.b.ids[p] = own_id[u];
                a.topk_ids[(long long)R.m0 * K + p] = own_id[u];
                a.topk_w[(long long)R.m0 * K + p] = w;
                lds_or(&sh.u.b.mask[own_id[u]][p >> 5], 1u << (p & 31));
            }
        }
    }
}

DEV bool rt_fast_pair(const Dsv41RouterArgs& a) {
    return (a.E == 384 && a.top_k == 6) || (a.E == 128 && a.top_k == 3);
}

DEV void rt_phase5_fast(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
    if (a.E == 384) choose<12, 6>(a, R, tid, sh);
    else choose<4, 3>(a, R, tid, sh);
}

// Generic top-k (reads directly from a.part).
DEV void rt_phase5_generic(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
    for (int t = tid; t < R.n; t += RT_THREADS) {
        const float* row = a.part + (long long)(R.m0 + t) * a.E;
        float bv[RT_MAX_TOPK];
        int bi[RT_MAX_TOPK];
        int n = 0;
        for (int e = 0; e < a.E; ++e) {
            const float v = row[e] + a.bias[e];
            if (n == a.top_k && !(v > bv[n - 1])) continue;
            int j = n < a.top_k ? n++ : n - 1;
            while (j > 0 && v > bv[j - 1]) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
            bv[j] = v; bi[j] = e;
        }
        float sum = 0.f;
        for (int k = 0; k < a.top_k; ++k) sum += row[bi[k]];
        for (int k = 0; k < a.top_k; ++k) {
            const int p = t * a.top_k + k;
            float w = row[bi[k]];
            if (a.top_k > 1) w = w / (sum + 1e-20f);
            w = w * a.route_scale;
            sh.u.b.ids[p] = bi[k];
            a.topk_ids[(long long)R.m0 * a.top_k + p] = bi[k];
            a.topk_w[(long long)R.m0 * a.top_k + p] = w;
            lds_or(&sh.u.b.mask[bi[k]][p >> 5], 1u << (p & 31));
        }
    }
}

template<int N>
DEV void offsets(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    if (tid >= 32) return;
    uint32_t total = 0, base[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        base[i] = total;
        total += sh.ntask[tid * N + i];
    }
    uint32_t sum = total;
#pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        const uint32_t prev = gather32(sum, (tid - d) & 31);
        if (tid >= d) sum += prev;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) sh.toff[tid * N + i] = (uint16_t)(base[i] + (sum - total));
    if (tid == 31) *a.n_tasks = sum <= uint32_t(a.max_tasks) ? sum : ~0u;
}

DEV void rt_phase6b_fast(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    if (a.E == 384) offsets<12>(a, tid, sh);
    else offsets<4>(a, tid, sh);
}

DEV void rt_phase6b_generic(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    if (tid != 0) return;
    uint32_t run = 0;
    for (int e = 0; e < a.E; ++e) { sh.toff[e] = (uint16_t)run; run += sh.ntask[e]; }
    *a.n_tasks = run <= (uint32_t)a.max_tasks ? run : 0xFFFFFFFFu;
}

// ------------------------------------------------- Scratch layout inside B_ROUTER_PART (8*M*E u32s)
// scores : a.part + 0                  (M * E floats)
// cnt    : a.part + M * E              (nt * E u32s, nt = ceil(M/32))
// rank   : cnt + nt * E                (M * top_k u32s)
// Total <= M*E + M*E + (6/32)*M*E = 2.1875*M*E << 8*M*E for ALL M >= 1, E >= 32, top_k <= 6.
DEV int rt_v3_tiles(const Dsv41RouterArgs& a) { return (a.M + RT_V3_TILE_M - 1) / RT_V3_TILE_M; }
DEV uint32_t* rt_cnt(const Dsv41RouterArgs& a) {
    return reinterpret_cast<uint32_t*>(a.part + (long long)a.M * a.E);
}
DEV uint32_t* rt_rank(const Dsv41RouterArgs& a) {
    return rt_cnt(a) + (long long)rt_v3_tiles(a) * a.E;
}

DEV void rt_tile_counts(const Dsv41RouterArgs& a, RtRows R, int tile, int tid, RtShared& sh) {
    uint32_t* cnt = rt_cnt(a) + (long long)tile * a.E;
    for (int e = tid; e < a.E; e += RT_THREADS) {
        uint32_t c = 0;
#pragma unroll
        for (int w = 0; w < RT_V3_MASKW; ++w) c += popc(sh.u.b.mask[e][w]);
        cnt[e] = c;
    }
    uint32_t* rank = rt_rank(a) + (long long)R.m0 * a.top_k;
    const int np = R.n * a.top_k;  // <= 32 * 6 = 192 < RT_THREADS (256)
    if (tid < np) {
        const int e = sh.u.b.ids[tid];
        const int pw = tid >> 5;   // wave-uniform in [0, 5]
        uint32_t r = 0;
        for (int w = 0; w < pw; ++w) r += popc(sh.u.b.mask[e][w]);
        rank[tid] = r + popc(sh.u.b.mask[e][pw] & ((1u << (tid & 31)) - 1u));
    }
}

DEV void rt_final_counts(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    const int T = rt_v3_tiles(a);
    const uint32_t* cnt = rt_cnt(a);
    for (int e = tid; e < a.E; e += RT_THREADS) {
        uint32_t run = 0;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const uint32_t c0 = cnt[(long long)(t + 0) * a.E + e];
            const uint32_t c1 = cnt[(long long)(t + 1) * a.E + e];
            const uint32_t c2 = cnt[(long long)(t + 2) * a.E + e];
            const uint32_t c3 = cnt[(long long)(t + 3) * a.E + e];
            sh.u.f.pre[t + 0][e] = (uint16_t)run; run += c0;
            sh.u.f.pre[t + 1][e] = (uint16_t)run; run += c1;
            sh.u.f.pre[t + 2][e] = (uint16_t)run; run += c2;
            sh.u.f.pre[t + 3][e] = (uint16_t)run; run += c3;
        }
        for (; t < T; ++t) {
            sh.u.f.pre[t][e] = (uint16_t)run;
            run += cnt[(long long)t * a.E + e];
        }
        sh.u.f.tot[e] = (uint16_t)run;
        sh.ntask[e] = (uint16_t)((run + 15u) >> 4);
    }
}

// Batched task scatter: RT_P7_BATCH picks in flight per thread so all global loads overlap.
// Exact magic-multiply division for all top_k in 1..6 and p in 0..2048*top_k-1 (zero hardware div);
// tile = token >> 5 because RT_V3_TILE_M == 32 (zero 64-bit multiply!).
// Aligned u32x4 padding stores for slot==0 tail when live < 16 (Dsv41RouterTask is 208 B = 13*16 B).
DEV void rt_tiled_phase7(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    const uint32_t total = (uint32_t)sh.toff[a.E - 1] + (uint32_t)sh.ntask[a.E - 1];
    if (total > uint32_t(a.max_tasks)) return;
    const uint32_t* rank_in = rt_rank(a);
    const uint32_t k_val = (uint32_t)a.top_k;
    const uint32_t mul_k = (131072u + k_val - 1u) / k_val;
    const int P = a.M * a.top_k;
    for (int p0 = 0; p0 < P; p0 += RT_THREADS * RT_P7_BATCH) {
        int      ev[RT_P7_BATCH];
        uint32_t rv[RT_P7_BATCH];
        float    wv[RT_P7_BATCH];
#pragma unroll
        for (int b = 0; b < RT_P7_BATCH; ++b) {
            const int p = p0 + b * RT_THREADS + tid;
            // Clamp out-of-range p to 0 (valid since P >= 1) so all 3*RT_P7_BATCH loads issue unconditionally.
            const int pc = p < P ? p : 0;
            ev[b] = a.topk_ids[pc];
            rv[b] = rank_in[pc];
            wv[b] = a.topk_w[pc];
        }
#pragma unroll
        for (int b = 0; b < RT_P7_BATCH; ++b) {
            const int p = p0 + b * RT_THREADS + tid;
            if (p < P) {
                const int e = ev[b];
                const uint32_t pu = (uint32_t)p;
                const uint32_t token = (pu * mul_k) >> 17;
                const uint32_t tile = token >> 5;
                const uint32_t rank = (uint32_t)sh.u.f.pre[tile][e] + rv[b];
                const uint32_t c = (uint32_t)sh.u.f.tot[e];
                const uint32_t at = (uint32_t)sh.toff[e] + (rank >> 4);
                const uint32_t slot = rank & 15u;
                Dsv41RouterTask* tk = a.tasks + at;
                if (slot == 0) {
                    const uint32_t live = c - rank < 16u ? c - rank : 16u;
#ifdef RT_CPU
                    tk->expert_id = (uint32_t)e;
                    tk->n_toks = live;
                    tk->slot_id = at;
                    tk->flags = 0u;
                    for (uint32_t i = live; i < 16u; ++i) {
                        tk->tok_indices[i] = token;
                        tk->tok_weights[i] = 0.f;
                        tk->pick_indices[i] = 0u;
                    }
#else
                    *reinterpret_cast<rt_u32x4*>(&tk->expert_id) = rt_u32x4{(uint32_t)e, live, at, 0u};
                    if (live < 16u) {
                        const uint32_t next4 = (live + 3u) & ~3u;
#pragma clang loop unroll(disable) vectorize(disable)
                        for (uint32_t i = live; i < next4; ++i) {
                            tk->tok_indices[i] = token;
                            tk->tok_weights[i] = 0.f;
                            tk->pick_indices[i] = 0u;
                        }
                        const rt_u32x4 tv4 = {token, token, token, token};
                        const rt_u32x4 zv4 = {0u, 0u, 0u, 0u};
#pragma clang loop unroll(disable)
                        for (uint32_t q = next4; q < 16u; q += 4u) {
                            *reinterpret_cast<rt_u32x4*>(&tk->tok_indices[q])  = tv4;
                            *reinterpret_cast<rt_u32x4*>(&tk->tok_weights[q])  = zv4;
                            *reinterpret_cast<rt_u32x4*>(&tk->pick_indices[q]) = zv4;
                        }
                    }
#endif
                }
                tk->tok_indices[slot] = token;
                tk->tok_weights[slot] = wv[b];
                tk->pick_indices[slot] = pu;
            }
        }
    }
}

DEV bool rt_v3_bad_shape(const Dsv41RouterArgs& a) {
    return a.M < 1 || a.M > RT_V3_MAX_M || a.E < RT_EPW || a.E > RT_MAX_E || a.E % RT_EPW ||
           a.top_k < 1 || a.top_k > RT_MAX_TOPK || a.top_k > a.E || a.max_tasks < 1;
}

#ifdef RT_CPU
static RtShared g_rsh;
extern "C" int dsv41_router_v3_cpu_reductions;
int dsv41_router_v3_cpu_reductions;
#define RT_RUN(stmt) for (int tid = 0; tid < RT_THREADS; ++tid) { stmt; }
static const Dsv41RouterArgs* wave_args;
static RtRows wave_rows;
static int wave_base;
static void run_choose(int i) { rt_phase5_fast(*wave_args, wave_rows, wave_base + i, g_rsh); }
static void run_offsets(int i) { rt_phase6b_fast(*wave_args, i, g_rsh); }

extern "C" int dsv41_router_v3_grid_wgs(int M, int E) {
    return ((M + 31) / 32) * (E / 32);
}

extern "C" void dsv41_router_v3_cpu(const Dsv41RouterArgs* ap, int seed) {
    const Dsv41RouterArgs& a = *ap;
    dsv41_router_v3_cpu_reductions = 0;
    if (rt_v3_bad_shape(a)) { *a.n_tasks = 0xFFFFFFFFu; return; }
    const int nt = rt_v3_tiles(a);
    const int eb_cnt = a.E / 32;
    const int nwg = nt * eb_cnt;
    // Choose a stride coprime to nwg for deterministic permutation testing
    int stride = nwg > 1 ? nwg - 1 : 1;
    if (seed > 1) {
        int cand = (seed * 7 + 1) % (nwg > 1 ? nwg : 1);
        if (cand < 1) cand = 1;
        auto gcd = [](int x, int y) { while (y) { int t = x % y; x = y; y = t; } return x; };
        while (nwg > 1 && gcd(cand, nwg) != 1) cand = (cand + 1) % nwg + (cand + 1 == nwg ? 1 : 0);
        if (nwg > 1) stride = cand;
    }
    for (int i = 0; i < nwg; ++i) {
        const int b = (int)(((long long)i * stride + seed) % nwg);
        const int eb = b % eb_cnt;
        const int tile = b / eb_cnt;
        const RtRows R = {tile * RT_V3_TILE_M,
                          a.M - tile * RT_V3_TILE_M < RT_V3_TILE_M ? a.M - tile * RT_V3_TILE_M : RT_V3_TILE_M};
        const uint32_t tile_wgs = (uint32_t)eb_cnt;
        rt_mma_unit_v3_cpu(a, eb, tile, g_rsh);
        RT_RUN(rt_mma_reduce_v3(a, eb, tile, tid, g_rsh));
        if (a.counter[1 + tile]++ != tile_wgs - 1) continue;
        a.counter[1 + tile] = 0;
        RT_RUN(rt_clear_masks(tid, g_rsh));
        wave_args = &a; wave_rows = R;
        if (rt_fast_pair(a))
            for (wave_base = 0; wave_base < RT_THREADS; wave_base += 32) wave::execute(run_choose);
        else
            RT_RUN(rt_phase5_generic(a, R, tid, g_rsh));
        RT_RUN(rt_tile_counts(a, R, tile, tid, g_rsh));
        if (a.counter[0]++ != (uint32_t)nt - 1) continue;
        ++dsv41_router_v3_cpu_reductions;
        RT_RUN(rt_final_counts(a, tid, g_rsh));
        if (rt_fast_pair(a))
            wave::execute(run_offsets);
        else
            RT_RUN(rt_phase6b_generic(a, tid, g_rsh));
        RT_RUN(rt_tiled_phase7(a, tid, g_rsh));
        a.counter[0] = 0;
    }
}
#else
#define WG_SYNC() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); \
                       __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)

// Grid = ceil(M/32) * (E/32) workgroups of 256 threads (ZERO dummy WGs).
// eb fastest, tile (=mb) slowest: all E/32 WGs of tile t share the same 32-row X slab in L2
// and immediately launch tile t's Phase 5 + counts in parallel with later tiles' WMMA workgroups.
extern "C" __global__ __launch_bounds__(RT_THREADS) void dsv41_router_v3(Dsv41RouterArgs a) {
    __shared__ RtShared sh;
    const int tid = threadIdx.x;
    if (rt_v3_bad_shape(a)) {
        if (blockIdx.x == 0 && tid == 0) *a.n_tasks = 0xFFFFFFFFu;
        return;
    }
    const int eb_cnt = a.E / 32;
    const int nt = rt_v3_tiles(a);
    if ((int)blockIdx.x >= nt * eb_cnt) return;
    const int eb = (int)blockIdx.x % eb_cnt;
    const int tile = (int)blockIdx.x / eb_cnt;
    const RtRows R = {tile * RT_V3_TILE_M,
                      a.M - tile * RT_V3_TILE_M < RT_V3_TILE_M ? a.M - tile * RT_V3_TILE_M : RT_V3_TILE_M};
    const uint32_t tile_wgs = (uint32_t)eb_cnt;

    rt_mma_unit_v3(a, eb, tile, tid, sh);
    WG_SYNC();
    rt_mma_reduce_v3(a, eb, tile, tid, sh);

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {
        sh.last = __hip_atomic_fetch_add(a.counter + 1 + tile, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                  tile_wgs - 1;
        if (sh.last) __hip_atomic_store(a.counter + 1 + tile, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    rt_clear_masks(tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase5_fast(a, R, tid, sh);
    else rt_phase5_generic(a, R, tid, sh);
    WG_SYNC();
    rt_tile_counts(a, R, tile, tid, sh);

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {
        sh.last = __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                  (uint32_t)nt - 1;
    }
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    rt_final_counts(a, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase6b_fast(a, tid, sh);
    else rt_phase6b_generic(a, tid, sh);
    WG_SYNC();
    rt_tiled_phase7(a, tid, sh);
    if (tid == 0) __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
