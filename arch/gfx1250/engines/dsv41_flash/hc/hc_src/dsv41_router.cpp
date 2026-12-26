// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 MoE router kernel (see dsv41_router.h). Phases between workgroup
// barriers, so the same code runs on the GPU and in the CPU workgroup
// simulator (RT_CPU). Grid = (E/32) x 8 K-slices workgroups of 256 lanes;
// the last workgroup (device-scope counter) sums the slices in fixed order,
// selects, and builds the task list.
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
static __device__ inline void lds_or(uint32_t* p, uint32_t v) { __hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
#endif

DEV float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }

#define RT_MASKW (RT_MAX_PICKS / 32)     // 18 words of pick bits per expert

// Big kernel (dsv41_router_big): M <= RT_BIG_MAX_M rows in T = ceil(M / RT_MAX_M) row tiles.
#define RT_BIG_MAX_M 4096
#define RT_BIG_T ((RT_BIG_MAX_M + RT_MAX_M - 1) / RT_MAX_M)
#define RT_TILE 32                 // small kernel tile rows (96 build): one WMMA row block

struct RtShared {
    union {
        struct {                                    // unused since the WMMA scores (12-19): keeps the LDS
            uint16_t x[RT_MAX_M][RT_KSL];           // size of the scalar router, which the host kernel table
            float red[RT_THREADS][RT_MAX_M + 1];    // checks (222212 / 37892); drop it with the next table change
        } a;
        struct {
            float sc[RT_MAX_M][RT_MAX_E];           // 147,456 B: unbiased scores
            uint32_t mask[RT_MAX_E][RT_MASKW];      //  27,648 B
            int32_t ids[RT_MAX_PICKS];
            float wt[RT_MAX_PICKS];
            uint32_t ntask[RT_MAX_E], toff[RT_MAX_E];
        } b;
#if RT_MAX_M == 96                                  // only the 96 build has the big kernel (RT_BIG_T rows
        struct {                                    // tiles: at RT_MAX_M 16 this table alone is 393 KB)
            uint32_t pre[RT_MAX_E][RT_BIG_T];       // big kernel, last tile (over b.sc only): picks of expert e in tiles before t
            uint32_t tot[RT_MAX_E];                 // picks of expert e
        } f;
#endif
        float red[8][2][32][8];                     // 16 KB: WMMA scores, [wave][M tile][lane][element]
    } u;
    uint32_t last;
};

#if RT_MAX_M == 96
static_assert(sizeof(((RtShared*)0)->u.f) <= sizeof(((RtShared*)0)->u.b.sc), "big tail fits over the scores");
#endif

// The rows one workgroup works on: [m0, m0 + n). The small kernel: {0, M}. The big kernel: one
// tile of <= RT_MAX_M rows. Pick indices in LDS (ids, wt, mask) are tile local (t * top_k + k);
// topk_ids / topk_w / part use global rows.
struct RtRows { int m0, n; };

// softplus with torch's threshold 20, from exp/log only (no ocml on the GPU):
// softplus(x) = max(x, 0) + log1p(exp(-|x|)), log1p by series below 1e-2
DEV float sqrt_softplus(float x) {
    if (x > 20.f) return sqrtf(x);
    const float y = expf(-fabsf(x));
    const float l = y < 1e-2f ? y * (1.f - y * (0.5f - y * (1.f / 3.f))) : logf(1.f + y);
    return sqrtf(fmaxf(x, 0.f) + l);
}

// ------------------------------------------------- WMMA scores (small kernel)
// A unit = one E tile of 16 experts x one block of 32 rows (two 16-row M tiles). Its 8 waves
// split K into 640-column ranges; each does 20 BF16 WMMA k-steps (16x16x32, FP32 accumulate)
// per M tile, A = W rows (experts), B = xn rows (tokens). The 8 wave partials are summed in a
// fixed order in LDS, and the unit writes sqrt(softplus(score / temp)) to part[row][e] (the
// first M x E floats of the scratch). The last workgroup copies them into its LDS and runs the
// unchanged tail. Units = (E/16) x ceil(M/32) <= E/16 x 3 < the (E/32) x 8 workgroups of the
// launch grid, so the grid, kernargs, scratch and LDS are those of the scalar version; spare
// workgroups exit before the counter. D layout (gfx1250 wave32): D[i][j] -> lane (i/8)*16 + j, element i&7.
#define RT_KW (RT_DIM / 8)                  // 640 columns per wave
#define RT_KSTEPS (RT_KW / 32)              // 20 WMMA k-steps
DEV int rt_units(const Dsv41RouterArgs& a) { return (a.E / 16) * ((a.M + 31) / 32); }

// One lane's operand rows at k-step 0 (step s adds 32 * s). Lane l holds row l & 15 of each
// operand and the 16 consecutive columns (l >> 4) * 16 of each 32-column k-step; A and B use the
// same columns, so the sum is that of the hardware's column order. Rows >= M read row 0 and
// are zeroed (valid flag).
struct RtLane { const uint16_t *w, *x0, *x1; bool v0, v1; };
DEV RtLane rt_lane(const Dsv41RouterArgs& a, int et, int mb, int wave, int l) {
    const int r0 = mb * 32 + (l & 15), r1 = r0 + 16;
    const long long col = (long long)wave * RT_KW + (l >> 4) * 16;
    RtLane L;
    L.w = a.w + (long long)(et * 16 + (l & 15)) * RT_DIM + col;
    L.v0 = r0 < a.M; L.v1 = r1 < a.M;
    L.x0 = a.xn + (long long)(L.v0 ? r0 : 0) * RT_DIM + col;
    L.x1 = a.xn + (long long)(L.v1 ? r1 : 0) * RT_DIM + col;
    return L;
}

#ifndef RT_CPU
typedef __bf16 rt_bf16x16 __attribute__((ext_vector_type(16)));
typedef unsigned short rt_u16x16 __attribute__((ext_vector_type(16)));
typedef float rt_f32x8 __attribute__((ext_vector_type(8)));
DEV rt_bf16x16 rt_frag(const uint16_t* p, bool valid) {
    rt_u16x16 v = {};
    if (valid) v = *reinterpret_cast<const rt_u16x16*>(p);
    return __builtin_bit_cast(rt_bf16x16, v);
}
DEV void rt_mma_unit(const Dsv41RouterArgs& a, int et, int mb, int tid, RtShared& sh) {
    const int wave = tid >> 5, l = tid & 31;
    const RtLane L = rt_lane(a, et, mb, wave, l);
#if RT_MAX_M == 16
    // M16 has no second tile. For unused columns L.x0 points to row zero.
    // Those outputs are independent of all live columns and never consumed.
    rt_f32x8 c0 = {};
    constexpr int batch = 10;
    static_assert(RT_KSTEPS % batch == 0);
#pragma clang loop unroll(disable)
    for (int k = 0; k < RT_KSTEPS; k += batch) {
        rt_bf16x16 wf[batch], x0[batch];
#pragma unroll
        for (int j = 0; j < batch; ++j) {
            wf[j] = rt_frag(L.w + 32 * (k+j), true);
            x0[j] = rt_frag(L.x0 + 32 * (k+j), true);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < batch; ++j)
            c0 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf[j], false, x0[j], (short)0, c0, false, false);
    }
    for (int v = 0; v < 8; ++v) sh.u.red[wave][0][l][v] = c0[v];
#else
    const bool two = mb * 32 + 16 < a.M;   // uniform: the second M tile has rows
    rt_f32x8 c0 = {}, c1 = {};
    if (two) {
#pragma unroll 5
        for (int s = 0; s < RT_KSTEPS; ++s) {
            const rt_bf16x16 wf = rt_frag(L.w + 32 * s, true);
            const rt_bf16x16 x0 = rt_frag(L.x0 + 32 * s, L.v0), x1 = rt_frag(L.x1 + 32 * s, L.v1);
            c0 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, x0, (short)0, c0, false, false);
            c1 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, x1, (short)0, c1, false, false);
        }
    } else {
#pragma unroll 5
        for (int s = 0; s < RT_KSTEPS; ++s) {
            const rt_bf16x16 wf = rt_frag(L.w + 32 * s, true), x0 = rt_frag(L.x0 + 32 * s, L.v0);
            c0 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, x0, (short)0, c0, false, false);
        }
    }
    for (int v = 0; v < 8; ++v) { sh.u.red[wave][0][l][v] = c0[v]; sh.u.red[wave][1][l][v] = c1[v]; }
#endif
}
#else
// CPU model of the same lanes: gather each lane's fragments from its own addresses, multiply as
// the hardware does (per k-step a 32-term dot, added to the accumulator), scatter by the D layout.
static void rt_mma_unit_cpu(const Dsv41RouterArgs& a, int et, int mb, RtShared& sh) {
    const bool two = mb * 32 + 16 < a.M;
    for (int wave = 0; wave < 8; ++wave) {
        float c[2][32][8] = {};
        for (int s = 0; s < RT_KSTEPS; ++s) {
            float A[16][32], Bm[2][16][32];
            for (int l = 0; l < 32; ++l) {
                const RtLane L = rt_lane(a, et, mb, wave, l);
                for (int k = 0; k < 16; ++k) {
                    const int col = (l >> 4) * 16 + k;
                    A[l & 15][col] = bf2f(L.w[32 * s + k]);
                    Bm[0][l & 15][col] = (RT_MAX_M == 16 || L.v0) ? bf2f(L.x0[32 * s + k]) : 0.f;
                    Bm[1][l & 15][col] = L.v1 ? bf2f(L.x1[32 * s + k]) : 0.f;
                }
            }
            for (int t = 0; t < (two ? 2 : 1); ++t)
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 16; ++j) {
                        float d = 0.f;
                        for (int k = 0; k < 32; ++k) d += A[i][k] * Bm[t][j][k];
                        c[t][(i / 8) * 16 + j][i & 7] += d;
                    }
        }
        for (int t = 0; t < 2; ++t)
            for (int l = 0; l < 32; ++l)
                for (int v = 0; v < 8; ++v) sh.u.red[wave][t][l][v] = c[t][l][v];
    }
}
#endif

// Sum the 8 wave partials in wave order; rows < M write their final score to part[row][e].
DEV void rt_mma_reduce(const Dsv41RouterArgs& a, int et, int mb, int tid, RtShared& sh) {
    for (int o = tid; o < (RT_MAX_M == 16 ? 256 : 512); o += RT_THREADS) {
        const int t = o >> 8, l = (o >> 3) & 31, v = o & 7;
        float s = 0.f;
        for (int w = 0; w < 8; ++w) s += sh.u.red[w][t][l][v];
        const int row = mb * 32 + t * 16 + (l & 15), e = et * 16 + (l >> 4) * 8 + v;
#if RT_MAX_M == 16 && !defined(RT_CPU)
        if (row < a.M) {
            // The only global writes before election are device-scope stores.
            float* dst = a.part + (long long)row * a.E + e;
            __hip_atomic_store(dst, sqrt_softplus(s / a.gate_temp), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#else
        if (row < a.M) a.part[(long long)row * a.E + e] = sqrt_softplus(s / a.gate_temp);
#endif
    }
}

// Tail start (last workgroup): the scores into LDS; clear the pick masks. 16-byte loads (E % 32 == 0,
// part and rows 16-byte aligned), 12 in flight per thread before their LDS stores (GPU 10:54: the
// element loop waited one L2 round trip per element, 22 us for 147 KB at M = 96).
#define RT_CP_BATCH 12
DEV void rt_phase4_scores(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
    const int q = a.E / 4, n4 = R.n * q;                  // float4 per row, float4 total
    const float* src = a.part + (long long)R.m0 * a.E;
    for (int i0 = 0; i0 < n4; i0 += RT_THREADS * RT_CP_BATCH) {
        float v[RT_CP_BATCH][4];
#pragma unroll
        for (int b = 0; b < RT_CP_BATCH; ++b) {
            const int i = i0 + b * RT_THREADS + tid;
            if (i < n4) for (int c = 0; c < 4; ++c) v[b][c] = src[4LL * i + c];
        }
#pragma unroll
        for (int b = 0; b < RT_CP_BATCH; ++b) {
            const int i = i0 + b * RT_THREADS + tid;
            if (i < n4) {
                const int t = i / q, e = 4 * (i % q);
                for (int c = 0; c < 4; ++c) sh.u.b.sc[t][e + c] = v[b][c];
            }
        }
    }
    for (int i = tid; i < RT_MAX_E * RT_MASKW; i += RT_THREADS) (&sh.u.b.mask[0][0])[i] = 0;
}
// Model pairs read their scores from part (choose): the tail start only clears the pick masks.
DEV void rt_clear_masks(int tid, RtShared& sh) {
    for (int i = tid; i < RT_MAX_E * RT_MASKW; i += RT_THREADS) (&sh.u.b.mask[0][0])[i] = 0;
}
DEV void rt_tail_start(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh);   // after rt_fast_pair

// Phase 5: one thread per token: top_k of scores + bias, weights, pick bits.
DEV void rt_phase5_generic(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
    for (int t = tid; t < R.n; t += RT_THREADS) {
        float bv[RT_MAX_TOPK];
        int bi[RT_MAX_TOPK];
        int n = 0;
        for (int e = 0; e < a.E; ++e) {
            const float v = sh.u.b.sc[t][e] + a.bias[e];
            if (n == a.top_k && !(v > bv[n - 1])) continue;   // strict: ties keep the lower id
            int j = n < a.top_k ? n++ : n - 1;
            while (j > 0 && v > bv[j - 1]) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
            bv[j] = v; bi[j] = e;
        }
        float sum = 0.f;
        for (int k = 0; k < a.top_k; ++k) sum += sh.u.b.sc[t][bi[k]];
        for (int k = 0; k < a.top_k; ++k) {
            const int p = t * a.top_k + k;
            float w = sh.u.b.sc[t][bi[k]];
            if (a.top_k > 1) w = w / (sum + 1e-20f);
            w = w * a.route_scale;
            sh.u.b.ids[p] = bi[k];
            sh.u.b.wt[p] = w;
            a.topk_ids[R.m0 * a.top_k + p] = bi[k];
            a.topk_w[R.m0 * a.top_k + p] = w;
            lds_or(&sh.u.b.mask[bi[k]][p >> 5], 1u << (p & 31));
        }
    }
}

// Phase 6: tasks per expert; exclusive scan (thread 0, E <= 384 adds).
DEV void rt_phase6(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    for (int e = tid; e < a.E; e += RT_THREADS) {
        uint32_t c = 0;
        for (int w = 0; w < RT_MASKW; ++w) c += popc(sh.u.b.mask[e][w]);
        sh.u.b.ntask[e] = (c + 15) / 16;
    }
}
DEV void rt_phase6b_generic(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    if (tid != 0) return;
    uint32_t run = 0;
    for (int e = 0; e < a.E; ++e) { sh.u.b.toff[e] = run; run += sh.u.b.ntask[e]; }
    *a.n_tasks = run <= (uint32_t)a.max_tasks ? run : 0xFFFFFFFFu;   // overflow is reported, nothing written
}

// Phases 5, 6b (model pairs) and 7: the wave-collective tail.
#include "dsv41_router_tail.h"

// ---------------------------------------------------------------- big kernel
// Scratch after part [8][M][E]: cnt [T][E] u32 (picks of expert e in tile t), then rank [M * top_k] u32
// (rank of pick p among the picks of its expert in the same tile). Every tile owns the picks
// [tile * RT_MAX_M * top_k, ...): its LDS bit mask gives exact ranks without atomics.
// counter: [0] tiles finished, [1 + t] workgroups of tile t finished; the last arrivers reset them.
// The small kernel of the 96 build uses the same two levels with 32-row tiles: its cnt / rank
// start after the first M x E floats of part (the WMMA scores; its scratch is 8 x M x E floats).
template<int TR> DEV int rt_tiles(const Dsv41RouterArgs& a) { return (a.M + TR - 1) / TR; }
template<int TR> DEV long long rt_cnt_off(const Dsv41RouterArgs& a) {
    return (TR == RT_MAX_M ? (long long)RT_KS : 1LL) * a.M * a.E;
}
template<int TR> DEV uint32_t* rt_cnt(const Dsv41RouterArgs& a) {
    return reinterpret_cast<uint32_t*>(a.part + rt_cnt_off<TR>(a));
}
template<int TR> DEV uint32_t* rt_rank(const Dsv41RouterArgs& a) { return rt_cnt<TR>(a) + (long long)rt_tiles<TR>(a) * a.E; }
DEV int rt_big_tiles(const Dsv41RouterArgs& a) { return rt_tiles<RT_MAX_M>(a); }

// WMMA units of one tile: its rows are the 32-row blocks 3 * tile .. (RT_MAX_M = 96 = 3 x 32), at most
// 3 x E/16 < the tile's (E/32) x 8 workgroups.
DEV int rt_big_units(const Dsv41RouterArgs& a, RtRows R) { return (a.E / 16) * ((R.n + 31) / 32); }

// Last workgroup of a tile, after phase 5 on the tile's rows: per expert counts and in-tile ranks.
template<int TR>
DEV void rt_tile_counts(const Dsv41RouterArgs& a, RtRows R, int tile, int tid, RtShared& sh) {
    uint32_t* cnt = rt_cnt<TR>(a) + (long long)tile * a.E;
    for (int e = tid; e < a.E; e += RT_THREADS) {
        uint32_t c = 0;
        for (int w = 0; w < RT_MASKW; ++w) c += popc(sh.u.b.mask[e][w]);
        cnt[e] = c;
    }
    uint32_t* rank = rt_rank<TR>(a) + (long long)R.m0 * a.top_k;
    for (int p = tid; p < R.n * a.top_k; p += RT_THREADS) {
        const int e = sh.u.b.ids[p];
        uint32_t r = 0;
        for (int w = 0; w < (p >> 5); ++w) r += popc(sh.u.b.mask[e][w]);
        rank[p] = r + popc(sh.u.b.mask[e][p >> 5] & ((1u << (p & 31)) - 1u));
    }
}

#if RT_MAX_M == 96
// Last tile: prefix of the per tile counts; ntask feeds the phase 6b scan unchanged.
template<int TR>
DEV void rt_final_counts(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    const int T = rt_tiles<TR>(a);
    const uint32_t* cnt = rt_cnt<TR>(a);
    for (int e = tid; e < a.E; e += RT_THREADS) {
        uint32_t run = 0;
        for (int t = 0; t < T; ++t) { sh.u.f.pre[e][t] = run; run += cnt[(long long)t * a.E + e]; }
        sh.u.f.tot[e] = run;
        sh.u.b.ntask[e] = (run + 15) / 16;
    }
}

// Last tile: the task list over all M rows (same layout as phase 7).
template<int TR>
DEV void rt_tiled_phase7(const Dsv41RouterArgs& a, int tid, RtShared& sh) {
    const uint32_t total = sh.u.b.toff[a.E - 1] + sh.u.b.ntask[a.E - 1];
    if (total > uint32_t(a.max_tasks)) return;
    const uint32_t* rank_in = rt_rank<TR>(a);
    const int tile_picks = TR * a.top_k;
    for (int p = tid; p < a.M * a.top_k; p += RT_THREADS) {
        const int e = a.topk_ids[p];
        const uint32_t rank = sh.u.f.pre[e][p / tile_picks] + rank_in[p], c = sh.u.f.tot[e];
        const uint32_t at = sh.u.b.toff[e] + rank / 16, slot = rank % 16;
        Dsv41RouterTask* tk = a.tasks + at;
        const uint32_t token = p / a.top_k;
        if (slot == 0) {
            const uint32_t live = c - rank < 16 ? c - rank : 16;
            tk->expert_id = e;
            tk->n_toks = live;
            tk->slot_id = at;
            tk->flags = 0;
            for (uint32_t i = live; i < 16; i++) {
                tk->tok_indices[i] = token;
                tk->tok_weights[i] = 0.f;
                tk->pick_indices[i] = 0;
            }
        }
        tk->tok_indices[slot] = token;
        tk->tok_weights[slot] = a.topk_w[p];
        tk->pick_indices[slot] = p;
    }
}

#endif

DEV bool rt_fast_pair(const Dsv41RouterArgs& a) {
    return (a.E == 384 && a.top_k == 6) || (a.E == 128 && a.top_k == 3);
}
// Tail start: model pairs only clear the masks (choose reads part); others copy the scores to LDS.
DEV void rt_tail_start(const Dsv41RouterArgs& a, RtRows R, int tid, RtShared& sh) {
#if RT_MAX_M == 16
    if (tid < 12) sh.u.b.ntask[tid] = 0;
    if (tid == 0) sh.u.b.toff[12] = 0;  // 12 live words and one duplicate flag
    (void)rt_fast_pair;                       // m16: every pair reads the LDS copy (RT_CHOOSE_LDS)
    rt_phase4_scores(a, R, tid, sh);
#else
    if (rt_fast_pair(a)) rt_clear_masks(tid, sh);
    else rt_phase4_scores(a, R, tid, sh);
#endif
}

// Small kernel, last tile: every row's picks from topk_ids / topk_w (written by the tile
// tails, visible after the acquire) into the LDS ids / wt / masks of the one-workgroup tail, so phases
// 6, 6b and 7 run unchanged. One batch of loads (v4: tile counts and ranks through global memory, two
// dependent round trips). Ranks follow the pick index as before, so the task list is the same.
#define RT_GATHER ((RT_MAX_PICKS + RT_THREADS - 1) / RT_THREADS)
DEV void rt_gather_picks_load(const Dsv41RouterArgs& a, int tid, int* id, float* w) {
    const int n = a.M * a.top_k;
    for (int j = 0; j < RT_GATHER; ++j) {
        const int p = tid + j * RT_THREADS;
        id[j] = p < n ? a.topk_ids[p] : 0;
        w[j] = p < n ? a.topk_w[p] : 0.f;
    }
}
DEV void rt_gather_picks_store(const Dsv41RouterArgs& a, int tid, const int* id, const float* w, RtShared& sh) {
    const int n = a.M * a.top_k;
    for (int j = 0; j < RT_GATHER; ++j) {
        const int p = tid + j * RT_THREADS;
        if (p >= n) continue;
        sh.u.b.ids[p] = id[j];
        sh.u.b.wt[p] = w[j];
        lds_or(&sh.u.b.mask[id[j]][p >> 5], 1u << (p & 31));
    }
}

// Shapes outside the kernel's limits: every workgroup returns before any write
// except n_tasks = 0xFFFFFFFF (uniform, so no workgroup waits on another).
DEV bool rt_bad_shape(const Dsv41RouterArgs& a) {
    return a.M < 1 || a.M > RT_MAX_M || a.E < RT_EPW || a.E > RT_MAX_E || a.E % RT_EPW || a.top_k < 1 ||
           a.top_k > RT_MAX_TOPK || a.top_k > a.E || a.max_tasks < 1;
}

DEV bool rt_big_bad_shape(const Dsv41RouterArgs& a) {
    return a.M < 1 || a.M > RT_BIG_MAX_M || a.E < RT_EPW || a.E > RT_MAX_E || a.E % RT_EPW || a.top_k < 1 ||
           a.top_k > RT_MAX_TOPK || a.top_k > a.E || a.max_tasks < 1;
}

#ifdef RT_CPU
static RtShared g_rsh;
extern "C" int dsv41_router_cpu_reductions;
int dsv41_router_cpu_reductions;
#define RT_RUN(stmt) for (int tid = 0; tid < RT_THREADS; ++tid) { stmt; }
// wave-collective phases run 32 lanes cooperatively (dsv41_router_wave_cpu.h)
static const Dsv41RouterArgs* wave_args;
static RtRows wave_rows;
static int wave_base;
static void run_choose(int i) { rt_phase5_fast(*wave_args, wave_rows, wave_base + i, g_rsh); }
static void run_offsets(int i) { rt_phase6b_fast(*wave_args, i, g_rsh); }
extern "C" void dsv41_router_cpu(const Dsv41RouterArgs* ap, int seed) {
    const Dsv41RouterArgs& a = *ap;
    const int nwg = (a.E / RT_EPW) * RT_KS;
    dsv41_router_cpu_reductions = 0;
    if (rt_bad_shape(a)) { *a.n_tasks = 0xFFFFFFFFu; return; }
    for (int i = 0; i < nwg; ++i) {
        const int b = (int)(((long long)i * (nwg - 1) + seed) % nwg);   // coprime stride: a permutation
#if RT_MAX_M == 96
        // 32-row tiles (see dsv41_router): spare workgroups return; counter [0] tiles, [1 + t] units of tile t
        if (b >= rt_units(a)) continue;
        const int et = b % (a.E / 16), tile = b / (a.E / 16), nt = rt_tiles<RT_TILE>(a);
        rt_mma_unit_cpu(a, et, tile, g_rsh);
        RT_RUN(rt_mma_reduce(a, et, tile, tid, g_rsh));
        if (a.counter[1 + tile]++ != (uint32_t)(a.E / 16) - 1) continue;
        a.counter[1 + tile] = 0;
        const RtRows R = {tile * RT_TILE, a.M - tile * RT_TILE < RT_TILE ? a.M - tile * RT_TILE : RT_TILE};
        RT_RUN(rt_tail_start(a, R, tid, g_rsh));
        wave_args = &a; wave_rows = R;
        if (rt_fast_pair(a))
            for (wave_base = 0; wave_base < RT_THREADS; wave_base += 32) wave::execute(run_choose);
        else
            RT_RUN(rt_phase5_generic(a, R, tid, g_rsh));
        if (nt > 1) {
            if (a.counter[0]++ != (uint32_t)nt - 1) continue;
            static int gid[RT_THREADS][RT_GATHER];
            static float gw[RT_THREADS][RT_GATHER];
            RT_RUN(rt_gather_picks_load(a, tid, gid[tid], gw[tid]));
            RT_RUN(rt_clear_masks(tid, g_rsh));
            RT_RUN(rt_gather_picks_store(a, tid, gid[tid], gw[tid], g_rsh));
            a.counter[0] = 0;
        }
        ++dsv41_router_cpu_reductions;
        RT_RUN(rt_phase6(a, tid, g_rsh));
        if (rt_fast_pair(a))
            wave::execute(run_offsets);
        else
            RT_RUN(rt_phase6b_generic(a, tid, g_rsh));
        RT_RUN(rt_phase7(a, tid, g_rsh));
#else
        const RtRows R = {0, a.M};
        if (b >= a.E / 16) continue;
        {
            const int et = b, mb = 0;
            rt_mma_unit_cpu(a, et, mb, g_rsh);
            RT_RUN(rt_mma_reduce(a, et, mb, tid, g_rsh));
        }
        if ((*a.counter)++ != (uint32_t)(a.E / 16) - 1) continue;
        ++dsv41_router_cpu_reductions;
        RT_RUN(rt_tail_start(a, R, tid, g_rsh));
        wave_args = &a; wave_rows = R;
        if (rt_fast_pair(a))
            for (wave_base = 0; wave_base < RT_THREADS; wave_base += 32) wave::execute(run_choose);
        else
            RT_RUN(rt_phase5_generic(a, R, tid, g_rsh));
        if (rt_fast_pair(a) && !g_rsh.u.b.toff[12]) {
            RT_RUN(rt_live(a, tid, g_rsh));
        } else {
            RT_RUN(rt_phase6(a, tid, g_rsh));
            if (rt_fast_pair(a))
                wave::execute(run_offsets);
            else
                RT_RUN(rt_phase6b_generic(a, tid, g_rsh));
            RT_RUN(rt_phase7(a, tid, g_rsh));
        }
        *a.counter = 0;
#endif
    }
}
#if RT_MAX_M == 96
extern "C" void dsv41_router_big_cpu(const Dsv41RouterArgs* ap, int seed) {
    const Dsv41RouterArgs& a = *ap;
    dsv41_router_cpu_reductions = 0;
    if (rt_big_bad_shape(a)) { *a.n_tasks = 0xFFFFFFFFu; return; }
    const int nt = rt_big_tiles(a), per_tile = (a.E / RT_EPW) * RT_KS, nwg = per_tile * nt;
    for (int i = 0; i < nwg; ++i) {
        const int b = (int)(((long long)i * (nwg - 1) + seed) % nwg);   // coprime stride: a permutation
        const int tile = b % nt, rest = b / nt;
        const RtRows R = {tile * RT_MAX_M, a.M - tile * RT_MAX_M < RT_MAX_M ? a.M - tile * RT_MAX_M : RT_MAX_M};
        if (rest < rt_big_units(a, R)) {
            const int et = rest % (a.E / 16), mb = 3 * tile + rest / (a.E / 16);
            rt_mma_unit_cpu(a, et, mb, g_rsh);
            RT_RUN(rt_mma_reduce(a, et, mb, tid, g_rsh));
        }
        if (a.counter[1 + tile]++ != (uint32_t)per_tile - 1) continue;
        a.counter[1 + tile] = 0;
        RT_RUN(rt_tail_start(a, R, tid, g_rsh));
        wave_args = &a; wave_rows = R;
        if (rt_fast_pair(a))
            for (wave_base = 0; wave_base < RT_THREADS; wave_base += 32) wave::execute(run_choose);
        else
            RT_RUN(rt_phase5_generic(a, R, tid, g_rsh));
        RT_RUN(rt_tile_counts<RT_MAX_M>(a, R, tile, tid, g_rsh));
        if (a.counter[0]++ != (uint32_t)nt - 1) continue;
        ++dsv41_router_cpu_reductions;
        RT_RUN(rt_final_counts<RT_MAX_M>(a, tid, g_rsh));
        if (rt_fast_pair(a))
            wave::execute(run_offsets);
        else
            RT_RUN(rt_phase6b_generic(a, tid, g_rsh));
        RT_RUN(rt_tiled_phase7<RT_MAX_M>(a, tid, g_rsh));
        a.counter[0] = 0;
    }
}
#endif
#else
#define WG_SYNC() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); \
                       __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
extern "C" __global__ __launch_bounds__(RT_THREADS) void dsv41_router(Dsv41RouterArgs a) {
    __shared__ RtShared sh;
    const int tid = threadIdx.x;
    if (rt_bad_shape(a)) {
        if (blockIdx.x == 0 && tid == 0) *a.n_tasks = 0xFFFFFFFFu;
        return;
    }
    const int u = blockIdx.x;
    // RT_TIME_VARIANT (timing-only builds, wrong results): 1 return at entry, 2 after the scores
    // (no counter, no tail); 96 build: 3 tile tails up to their acquire, 4 tile tails through
    // top-k (no final stage when M > 32). Every counter is back at 0 in each variant.
#ifndef RT_TIME_VARIANT
#define RT_TIME_VARIANT 0
#endif
    if (RT_TIME_VARIANT == 1) return;
#if RT_MAX_M == 96
    // two levels over 32-row tiles. The last of a tile's E/16 units selects for the
    // tile's rows (scores from part, picks to topk_ids / topk_w); the last tile gathers all picks and
    // builds the task list (one tile: the tile tail builds it directly). M = 96: 3 tile tails at once instead of one workgroup
    // for all rows (GPU 11:57: 27 us copy + 15 us top-k in that one workgroup). counter: [0] tiles
    // finished, [1 + t] units of tile t finished (<= 3 tiles: the engine's 4 router words).
    if (u >= rt_units(a)) return;              // spare workgroups (uniform): no counter, no write
    const int et = u % (a.E / 16), tile = u / (a.E / 16), nt = rt_tiles<RT_TILE>(a);
    rt_mma_unit(a, et, tile, tid, sh);
    WG_SYNC();
    rt_mma_reduce(a, et, tile, tid, sh);
    if (RT_TIME_VARIANT == 2) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {
        sh.last = __hip_atomic_fetch_add(a.counter + 1 + tile, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                  (uint32_t)(a.E / 16) - 1;
        if (sh.last) __hip_atomic_store(a.counter + 1 + tile, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (RT_TIME_VARIANT == 3) return;
    const RtRows R = {tile * RT_TILE, a.M - tile * RT_TILE < RT_TILE ? a.M - tile * RT_TILE : RT_TILE};
    rt_tail_start(a, R, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase5_fast(a, R, tid, sh);
    else rt_phase5_generic(a, R, tid, sh);
    WG_SYNC();
    if (nt > 1) {                              // uniform: more tiles, so the last tile builds the tasks
        if (RT_TIME_VARIANT == 4) return;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __builtin_amdgcn_s_barrier();
        if (tid == 0) sh.last = __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (uint32_t)nt - 1;
        WG_SYNC();
        if (!sh.last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        int id[RT_GATHER];
        float w[RT_GATHER];
        rt_gather_picks_load(a, tid, id, w);   // in flight while the masks are cleared
        rt_clear_masks(tid, sh);
        WG_SYNC();
        rt_gather_picks_store(a, tid, id, w, sh);
        WG_SYNC();
        if (tid == 0) __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    // one tile (M <= 32): its tail already holds every pick in LDS (v4 went through the second level)
    rt_phase6(a, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase6b_fast(a, tid, sh);
    else rt_phase6b_generic(a, tid, sh);
    WG_SYNC();
    rt_phase7(a, tid, sh);
#else
    // One workgroup per 16 experts. Extra workgroups exit uniformly.
    const uint32_t nwg = (uint32_t)(a.E / 16);
    if ((uint32_t)u >= nwg) return;
    const RtRows R = {0, a.M};
    rt_mma_unit(a, u, 0, tid, sh);
    WG_SYNC();
    rt_mma_reduce(a, u, 0, tid, sh);
    if (RT_TIME_VARIANT == 2) return;
    // gfx1250 only. Drain each wave's SCOPE_DEV score writes before
    // the entire CTA elects one lane to increment the device counter.
    // Retain the acquire on every wave of the last CTA before part loads.
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    WG_SYNC();
    if (tid == 0)
        sh.last = __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == nwg - 1;
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    rt_tail_start(a, R, tid, sh);
    WG_SYNC();
    if (RT_TIME_VARIANT == 3) { if (tid == 0) __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return; }
    if (rt_fast_pair(a)) rt_phase5_fast(a, R, tid, sh);
    else rt_phase5_generic(a, R, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a) && !sh.u.b.toff[12]) {
        rt_live(a, tid, sh);
    } else {
        rt_phase6(a, tid, sh);
        WG_SYNC();
        if (rt_fast_pair(a)) rt_phase6b_fast(a, tid, sh);
        else rt_phase6b_generic(a, tid, sh);
        WG_SYNC();
        rt_phase7(a, tid, sh);
    }
    if (tid == 0) __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

#if RT_MAX_M == 96
// Grid = (E/32) x 8 x T workgroups, the tile index fastest (workgroups of one expert block and K slice
// read the same weight slice back to back).
extern "C" __global__ __launch_bounds__(RT_THREADS) void dsv41_router_big(Dsv41RouterArgs a) {
    __shared__ RtShared sh;
    const int tid = threadIdx.x;
    if (rt_big_bad_shape(a)) {
        if (blockIdx.x == 0 && tid == 0) *a.n_tasks = 0xFFFFFFFFu;
        return;
    }
    const int nt = rt_big_tiles(a);
    const int tile = blockIdx.x % nt, rest = blockIdx.x / nt;
    const uint32_t per_tile = (uint32_t)(a.E / RT_EPW) * RT_KS;
    const RtRows R = {tile * RT_MAX_M, a.M - tile * RT_MAX_M < RT_MAX_M ? a.M - tile * RT_MAX_M : RT_MAX_M};
    if (rest < rt_big_units(a, R)) {          // uniform per workgroup
        const int et = rest % (a.E / 16), mb = 3 * tile + rest / (a.E / 16);
        rt_mma_unit(a, et, mb, tid, sh);
        WG_SYNC();
        rt_mma_reduce(a, et, mb, tid, sh);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {
        sh.last = __hip_atomic_fetch_add(a.counter + 1 + tile, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                  per_tile - 1;
        if (sh.last) __hip_atomic_store(a.counter + 1 + tile, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    rt_tail_start(a, R, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase5_fast(a, R, tid, sh);
    else rt_phase5_generic(a, R, tid, sh);
    WG_SYNC();
    rt_tile_counts<RT_MAX_M>(a, R, tile, tid, sh);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) sh.last = __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (uint32_t)nt - 1;
    WG_SYNC();
    if (!sh.last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    rt_final_counts<RT_MAX_M>(a, tid, sh);
    WG_SYNC();
    if (rt_fast_pair(a)) rt_phase6b_fast(a, tid, sh);
    else rt_phase6b_generic(a, tid, sh);
    WG_SYNC();
    rt_tiled_phase7<RT_MAX_M>(a, tid, sh);
    if (tid == 0) __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
#endif
