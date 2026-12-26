// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// DSv4.1 small-M (M = 1..16) 4-wave split-K-in-LDS MXFP8 GEMM for gfx1250
// with in-LDS/in-register fused epilogues (Plasm, own source).
//
//   y[g][m][n] = sum_k x[g][m][k] * w[g][n][k]    (f32 accumulate, f32/bf16 or fused epi out)
//
// Exact same 216-byte dsv41_gemm_kargs ABI, planar weight layout, ws [N/32][Kp/32]
// scales, grid layout, and all 4 fused epilogues (EPI_NONE, EPI_PUSH, EPI_MXFP8, EPI_QROPE)
// as k_dsv41_gemm_mxfp8_m1_kw4_plane:
//
//   - Tile per WG: M_TILE = 16 x N_TILE = 32 (MT = 1, NT = 2), block_x = 128 (4 Wave32s).
//   - K-loop: 4 waves split K steps (s = s_begin + wave; s < s_end; s += 4), NT plane W loads,
//     cached X/xs/ws loads, sw VGPR pin (gfx1250 rule), acc[0..1] (16 VGPRs/wave).
//   - Reduction LDS: s_red[4][16][32] (8,192 B) + s_last (4 B) = 8,196 B total.
//     XOR column swizzle col ^ ((r & 7) << 2) guarantees 0 bank conflicts on BOTH:
//       * 4x ds_store_b128 (WMMA acc[0..1] dump per wave)
//       * 4x ds_load_b32   (cooperative 4-wave K-sum per row across all 32 lanes)
//   - Fast path (kslices == 1 && a.epi.mode != EPI_NONE):
//       ZERO global y write, ZERO global y read, ZERO global y zero, ZERO B_COUNTERS atomic!
//       Each wave w in 0..3 owns rows r = w, w+4, ... < active_rows; its 32 lanes own
//       cols 0..31 = 1 full 32-col MXFP8 / RoPE / PUSH block in ONE Wave32:
//         * EPI_PUSH  : optional add2 (+ zero_after on add2 only), canonical bf16, DPP xor1 pack,
//                       16-lane contiguous 64 B coalesced SCOPE_SYS stores per destination.
//         * EPI_MXFP8 : bf16 round -> 5-step Wave32 fmaxf butterfly (DPP row_xmask 1,2,4,8 +
//                       permlane_xor 16) -> E8M0 scale + RNE E4M3FN -> 8-lane packed u32 (32 B
//                       coalesced) q store + lane 0 qs store.
//         * EPI_QROPE : if ((gc & 511) >> 5) >= 14, DPP row_xmask:1 pair swap, exact separate
//                       FP32 GPT-J RoPE (EPI_NO_CONTRACT), bf16 round, then exact MXFP8 quant.
//   - Plain path (kslices == 1 && a.epi.mode == EPI_NONE):
//       Coalesced 32-lane f32 (128 B) or bf16 (64 B) stores directly to global y.
//   - Split-K fallback (kslices > 1):
//       Coalesced 32-lane f32 atomic-add to global y; if epi.mode != 0, last arriving slice
//       runs the exact same 32-lane-per-row wave epilogue reading & optionally zeroing y
//       (bit-exact with dsv41_gemm_epilogue, zero 32-float stack/VGPR bloat).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "dsv41_gemm_epi.h"

typedef int   i32x16 __attribute__((ext_vector_type(16)));
typedef int   i32x4  __attribute__((ext_vector_type(4)));
typedef float f32x8  __attribute__((ext_vector_type(8)));
typedef float f32x4  __attribute__((ext_vector_type(4)));

struct dsv41_gemm_kargs {
    const uint8_t* x;     // [G][M][Kp] (token-major with ldx)
    const uint8_t* xs;    // [G][M][Kp/32]
    const uint8_t* wp;    // [G][N/16][Kp/128][plane 0..3][lane 0..31][16 B]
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

static __device__ inline void wg_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

// Wave32 XOR butterfly exchange: row_xmask for mask in {1,2,4,8}, permlane_xor for 16.
template<int Mask>
static __device__ inline __attribute__((always_inline)) uint32_t wave_xor_u32(uint32_t u) {
    if constexpr (Mask < 16) {
        return (uint32_t)__builtin_amdgcn_mov_dpp((int)u, 0x160 + Mask, 15, 15, false);
    } else {
        return (uint32_t)__builtin_amdgcn_permlane_xor((int)u, 16, 32);
    }
}

template<int Mask>
static __device__ inline __attribute__((always_inline)) float wave_xor_f32(float v) {
    return epi_float(wave_xor_u32<Mask>(epi_bits(v)));
}

// 32-lane-per-row fused epilogue (ALL 32 lanes active, wave-uniform m, 1 full 32-col block).
// Runs bit-exact with dsv41_gemm_epilogue() for EPI_PUSH, EPI_MXFP8, and EPI_QROPE.
static __device__ inline __attribute__((always_inline)) void epi_row_32lanes(
    const dsv41_gemm_kargs& a, float val, int g, int n0, int m, int lane) {
    EPI_NO_CONTRACT
    const long long gc_blk = (long long)g * a.N + n0;   // wave-uniform, multiple of 32

    if (a.epi.mode == EPI_PUSH) {
        if (a.epi.add2) {
            float* a2p = (float*)a.epi.add2 + (long long)g * a.y_g + (long long)m * a.ldy + n0 + lane;
            val += *a2p;
            if (a.epi.zero_after) *a2p = 0.f;
        }
        const uint32_t h0 = epi_bf16_canon(val);
        const uint32_t h1 = wave_xor_u32<1>(h0);
        if ((lane & 1) == 0) {
            const uint32_t packed = h0 | (h1 << 16);
            const long long dst_o = ((long long)m * a.epi.dst_ld + gc_blk + lane) >> 1;
            for (int d = 0; d < a.epi.n_dst; ++d) {
                epi_store_sys(a.epi.dst[d] + dst_o, packed);
            }
        }
        return;
    }

    // EPI_MXFP8 or EPI_QROPE
    float v = epi_bfr(val);

    const int b = ((int)gc_blk & 511) >> 5;   // wave-uniform 32-col block index within 512-col head
    if (a.epi.mode == EPI_QROPE && b >= 14) {
        const float* rr     = a.epi.rot + (long long)a.epi.pos[m] * 64;
        const int    pi     = ((b - 14) << 4) + (lane >> 1);
        const float  c      = rr[2 * pi];
        const float  s      = rr[2 * pi + 1];
        const float  v_peer = wave_xor_f32<1>(v);
        const bool   odd    = (lane & 1) != 0;
        const float  x0     = odd ? v_peer : v;
        const float  x1     = odd ? v : v_peer;
        const float  rot_v  = odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        v = epi_bfr(rot_v);
    }

    // 5-step Wave32 butterfly max reduction across all 32 lanes (0 LDS, 0 barriers)
    float amax = fabsf(v);
    amax = fmaxf(amax, wave_xor_f32<1>(amax));
    amax = fmaxf(amax, wave_xor_f32<2>(amax));
    amax = fmaxf(amax, wave_xor_f32<4>(amax));
    amax = fmaxf(amax, wave_xor_f32<8>(amax));
    amax = fmaxf(amax, wave_xor_f32<16>(amax));

    const float    s    = fmaxf(amax, 1e-4f) * (1.f / 448.f);
    const uint32_t bits = epi_bits(s);
    const int      e    = (int)((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    const float    inv  = epi_float((uint32_t)(254 - e) << 23);

    const float    f0   = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    const float    f1   = wave_xor_f32<1>(f0);
    const uint32_t q16  = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false) & 0xffffu;
    const uint32_t q16p = wave_xor_u32<2>(q16);
    const uint32_t q32  = q16 | (q16p << 16);

    if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(a.epi.q + (long long)m * a.epi.q_ld + gc_blk + lane) = q32;
    }
    if (lane == 0) {
        a.epi.qs[(long long)m * a.epi.qs_ld + (gc_blk >> 5)] = (uint8_t)e;
    }
}

extern "C" __global__ __launch_bounds__(128, 12)
void dsv41_gemm_mxfp8_m16x32_inreg(dsv41_gemm_kargs a) {
    // 4 waves x 16 rows x 32 cols f32 = 8,192 B + s_last 4 B = 8,196 B LDS.
    // Swizzle col ^ ((r & 7) << 2) eliminates all LDS bank conflicts on ds_store_b128 & ds_load_b32.
    __shared__ float    s_red[4][16][32];
    __shared__ uint32_t s_last;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    const int wg_per_g = a.N >> 5;           // N / 32
    const int mblocks  = (a.M + 15) >> 4;    // ceil(M / 16)
    const int mb       = blockIdx.x % mblocks;
    const int kn       = blockIdx.x / mblocks;
    const int ks       = kn % a.kslices;
    const int nb       = kn / a.kslices;
    const int m0       = mb << 4;
    const int m_end    = (m0 + 16 < a.M) ? (m0 + 16) : a.M;
    const int active_r = m_end - m0;         // 1..16 (uniform)
    const int g        = nb / wg_per_g;
    const int n0       = (nb - g * wg_per_g) << 5;

    const int steps    = a.Kp >> 7;
    const int s_begin  = steps * ks / a.kslices;
    const int s_end    = steps * (ks + 1) / a.kslices;
    const uint32_t ldx  = (uint32_t)(a.ldx ? a.ldx : a.Kp);
    const uint32_t ldxs = ldx >> 5;
    const bool atomic   = a.kslices > 1;
    const int kb        = a.Kp >> 5;

    // Wave-uniform 64-bit SGPR pointers advanced by 4 K-steps per iteration
    const int s0        = s_begin + wave;
    const uint8_t* x_p  = a.x  + (long long)g * a.x_g  + (long long)m0 * ldx  + (long long)s0 * 128;
    const uint8_t* xs_p = a.xs + (long long)g * a.xs_g + (long long)m0 * ldxs + (long long)s0 * 4;
    const uint8_t* wp0  = a.wp + (long long)g * a.wp_g + ((long long)(n0 >> 4) * steps + s0) * 2048;
    const uint8_t* wp1  = wp0  + (long long)steps * 2048;
    const uint8_t* ws_p = a.ws + (long long)g * a.ws_g + (long long)(n0 >> 5) * kb + (long long)s0 * 4;

    f32x8 acc0 = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc1 = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    // Per-lane 32-bit offsets for X/xs/W (clamped to active_r - 1 so OOB rows never fault)
    const int wr_r      = lane & 15;
    const int wr_h      = lane >> 4;
    const uint32_t r_cl = (uint32_t)(wr_r < active_r ? wr_r : (active_r - 1));
    const uint32_t x_off    = r_cl * ldx + (uint32_t)(wr_h << 4);
    const uint32_t xs_off   = r_cl * ldxs;
    const uint32_t lane_off = (uint32_t)(lane << 4);

#pragma nounroll
    for (int s = s0; s < s_end; s += 4) {
        // Issue ALL 14 global loads (sw + bw0 + ax + sx + bw1) in one burst so HBM latency
        // is never serialized between bw0 and bw1; WMMA 0 starts at wait_loadcnt(4) while bw1 finishes!
        int sw = *reinterpret_cast<const int*>(ws_p);

        const i32x4* p0 = reinterpret_cast<const i32x4*>(wp0 + lane_off);
        const i32x4 w00 = __builtin_nontemporal_load(p0 + 0);
        const i32x4 w01 = __builtin_nontemporal_load(p0 + 32);
        const i32x4 w02 = __builtin_nontemporal_load(p0 + 64);
        const i32x4 w03 = __builtin_nontemporal_load(p0 + 96);
        const i32x16 bw0 = i32x16{w00[0], w00[1], w00[2], w00[3], w01[0], w01[1], w01[2], w01[3],
                                  w02[0], w02[1], w02[2], w02[3], w03[0], w03[1], w03[2], w03[3]};

        const uint8_t* xr = x_p + x_off;
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(xr + 0);
        const i32x4 a1 = *reinterpret_cast<const i32x4*>(xr + 32);
        const i32x4 a2 = *reinterpret_cast<const i32x4*>(xr + 64);
        const i32x4 a3 = *reinterpret_cast<const i32x4*>(xr + 96);
        const i32x16 ax = i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                 a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
        const int sx = *reinterpret_cast<const int*>(xs_p + xs_off);

        const i32x4* p1 = reinterpret_cast<const i32x4*>(wp1 + lane_off);
        const i32x4 w10 = __builtin_nontemporal_load(p1 + 0);
        const i32x4 w11 = __builtin_nontemporal_load(p1 + 32);
        const i32x4 w12 = __builtin_nontemporal_load(p1 + 64);
        const i32x4 w13 = __builtin_nontemporal_load(p1 + 96);
        const i32x16 bw1 = i32x16{w10[0], w10[1], w10[2], w10[3], w11[0], w11[1], w11[2], w11[3],
                                  w12[0], w12[1], w12[2], w12[3], w13[0], w13[1], w13[2], w13[3]};

        // gfx1250 rule: v_wmma_scale_f32_16x16x128_f8f6f4 scaleA must be a VGPR
        asm volatile("" : "+v"(sw));

        acc0 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, bw0, 0, ax, (short)0, acc0, 0, 0, sw, 0, 0, sx, false, false);
        acc1 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, bw1, 0, ax, (short)0, acc1, 0, 0, sw, 0, 0, sx, false, false);

        x_p  += 4 * 128;
        xs_p += 4 * 4;
        wp0  += 4 * 2048;
        wp1  += 4 * 2048;
        ws_p += 4 * 4;
    }

    // Dump 16x32 partial accumulators into swizzled LDS (4x ds_store_b128, 0 bank conflicts)
    const int wr_swz = (wr_r & 7) << 2;
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r][(wr_h * 8 + 0)      ^ wr_swz]) = f32x4{acc0[0], acc0[1], acc0[2], acc0[3]};
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r][(wr_h * 8 + 4)      ^ wr_swz]) = f32x4{acc0[4], acc0[5], acc0[6], acc0[7]};
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r][(16 + wr_h * 8 + 0) ^ wr_swz]) = f32x4{acc1[0], acc1[1], acc1[2], acc1[3]};
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r][(16 + wr_h * 8 + 4) ^ wr_swz]) = f32x4{acc1[4], acc1[5], acc1[6], acc1[7]};
    wg_barrier();

    // Fast path: kslices == 1 (in-LDS/in-register reduction, ZERO global y round-trip on fused epi!)
    if (!atomic) {
        if (a.epi.mode != EPI_NONE) {
            for (int r = wave; r < active_r; r += 4) {
                const int swz_col = lane ^ ((r & 7) << 2);
                const float v0 = s_red[0][r][swz_col];
                const float v1 = s_red[1][r][swz_col];
                const float v2 = s_red[2][r][swz_col];
                const float v3 = s_red[3][r][swz_col];
                const float val = ((v0 + v1) + v2) + v3;
                epi_row_32lanes(a, val, g, n0, m0 + r, lane);
            }
            return;
        }
        // Plain output (EPI_NONE): coalesced 32-lane stores to global y
        for (int r = wave; r < active_r; r += 4) {
            const int swz_col = lane ^ ((r & 7) << 2);
            const float v0 = s_red[0][r][swz_col];
            const float v1 = s_red[1][r][swz_col];
            const float v2 = s_red[2][r][swz_col];
            const float v3 = s_red[3][r][swz_col];
            const float val = ((v0 + v1) + v2) + v3;
            const long long o = (long long)g * a.y_g + (long long)(m0 + r) * a.ldy + n0 + lane;
            if (a.out_bf16) {
                reinterpret_cast<uint16_t*>(a.y)[o] = f2bf(val);
            } else {
                reinterpret_cast<float*>(a.y)[o] = val;
            }
        }
        return;
    }

    // Split-K path (kslices > 1): coalesced 32-lane f32 atomic add to global y
    for (int r = wave; r < active_r; r += 4) {
        const int swz_col = lane ^ ((r & 7) << 2);
        const float v0 = s_red[0][r][swz_col];
        const float v1 = s_red[1][r][swz_col];
        const float v2 = s_red[2][r][swz_col];
        const float v3 = s_red[3][r][swz_col];
        const float val = ((v0 + v1) + v2) + v3;
        const long long o = (long long)g * a.y_g + (long long)(m0 + r) * a.ldy + n0 + lane;
        __hip_atomic_fetch_add(reinterpret_cast<float*>(a.y) + o, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    if (a.epi.mode == EPI_NONE) return;

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {
        uint32_t* c = a.epi.cnt + (long long)nb * mblocks + mb;
        const uint32_t old = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (old == (uint32_t)a.kslices - 1u);
        if (s_last) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    wg_barrier();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // Last arriving K slice reads finalized f32 y, optionally zeroes y, and runs 32-lane wave epilogue
    for (int r = wave; r < active_r; r += 4) {
        const int m = m0 + r;
        float* yp = reinterpret_cast<float*>(a.y) + (long long)g * a.y_g + (long long)m * a.ldy + n0 + lane;
        const float val = *yp;
        if (a.epi.zero_after) *yp = 0.f;
        epi_row_32lanes(a, val, g, n0, m, lane);
    }
}
