// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// DSv4.1 small-M (M <= 16) 8-wave in-LDS split-K MXFP8 GEMM for gfx1250 (16x16 tile).
//
//   y[g][m][n] = sum_k x[g][m][k] * w[g][n][k]    (f32 accumulate, f32/bf16 or EPI_PUSH out)
//
// Exact 216-byte dsv41_gemm_kargs ABI, plane weight layout, ws [N/32][Kp/32] scales,
// block = 256 (8 Wave32s), M_TILE = 16, N_TILE = 16 (N % 16 == 0), kslices = 1 (0 atomics):
//
//   - Grid: blockIdx.x = (g * (N/16) + nb_local) * mblocks + mb, mblocks = (M + 15) >> 4.
//     2x WG count vs N_TILE=32 for EPI_NONE & EPI_PUSH shapes (WO_B: 320 WGs saturating all
//     256 CUs, WQKV_A: 112 WGs with 0 atomics, W_COMP: 64 WGs).
//     Zero-division fast paths for mblocks == 1 and groups in {1, 2}.
//   - 8-way K-split across all 8 waves:
//       wave = tid >> 5 (0..7) walks K-steps s = wave, wave + 8, ... < Kp / 128.
//       1 WMMA (16x16x128) per K-step per wave, fully double-buffered across K-steps
//       (sw_next, bw_next, ax_next, sx_next issued before WMMA), 0 K-loop barriers, 0 spills.
//   - Single uniform wg_barrier() + 8,192 B XOR-swizzled LDS K-reduction (0 bank conflicts):
//       s_red[8][16][16] with row_phys = r ^ (wave >> 2) and col_phys = col ^ ((r & 6) << 1):
//         * 2x ds_store_b128 (0 bank conflicts) to dump 16x16 partial accumulators per wave
//         * 1 single uniform wg_barrier() in the entire kernel
//         * Strided-by-8 row assignment (r = wave, wave + 8 < active_r): for M <= 8
//           (M=6, M=5), every active row executes on its own dedicated wave in parallel!
//         * Lanes 0..15 read k=0..3 at r_phys=r, lanes 16..31 read k=4..7 at r_phys=r^1:
//           ALL 32 LDS banks hit once per load -> 2x bank-conflict-free ds_load_2addr_stride64_b32
//           followed by 1x v_permlane_xor_b32(16) + f32 add for deterministic 8-way tree sum!
//   - Coalesced 16-col epilogue (EPI_NONE f32/bf16 + EPI_PUSH 4-peer Lamport push):
//       * EPI_NONE : coalesced 64 B f32 or 32 B bf16 store directly to a.y (planar & shared-X)
//       * EPI_PUSH : optional add2 (+ zero_after on add2 only) -> canonical bf16 -> DPP xor:1
//                    -> 8-lane 32 B coalesced SCOPE_SYS stores per peer (ZERO global y touch!)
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
    int kslices, ldx;                       // kslices == 1; ldx: x row stride in bytes, 0 = Kp
    Dsv41GemmEpi epi;                       // fused epilogue (EPI_NONE or EPI_PUSH)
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

// 16-col Lamport push epilogue (all 32 lanes enter uniformly; lanes 0..15 hold cols n0..n0+15).
// Bit-exact with dsv41_gemm_epilogue() for EPI_PUSH; NEVER touches a.y!
static __device__ inline __attribute__((always_inline)) void epi_push_row_16cols(
    const dsv41_gemm_kargs& a, float val, int g, int n0, int m, int lane) {
    EPI_NO_CONTRACT
    if (a.epi.add2 && lane < 16) {
        float* a2p = (float*)a.epi.add2 + (long long)g * a.y_g + (long long)m * a.ldy + n0 + lane;
        val += *a2p;
        if (a.epi.zero_after) *a2p = 0.f;
    }
    const uint32_t h0 = epi_bf16_canon(val);
    const uint32_t h1 = wave_xor_u32<1>(h0);
    if ((lane & 17) == 0) {   // lanes {0, 2, 4, 6, 8, 10, 12, 14} -> 8 dwords = 32 B coalesced
        const uint32_t packed = h0 | (h1 << 16);
        const long long gc_blk = (long long)g * a.N + n0;
        const long long dst_o  = ((long long)m * a.epi.dst_ld + gc_blk + lane) >> 1;
        for (int d = 0; d < a.epi.n_dst; ++d) {
            epi_store_sys(a.epi.dst[d] + dst_o, packed);
        }
    }
}

static __device__ inline __attribute__((always_inline)) i32x16 load_w_plane_nt(const uint8_t* wp, uint32_t lane_off) {
    const i32x4* p  = reinterpret_cast<const i32x4*>(wp + lane_off);
    const i32x4  w0 = __builtin_nontemporal_load(p + 0);
    const i32x4  w1 = __builtin_nontemporal_load(p + 32);
    const i32x4  w2 = __builtin_nontemporal_load(p + 64);
    const i32x4  w3 = __builtin_nontemporal_load(p + 96);
    return i32x16{w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3],
                  w2[0], w2[1], w2[2], w2[3], w3[0], w3[1], w3[2], w3[3]};
}

static __device__ inline __attribute__((always_inline)) i32x16 load_x_tile(const uint8_t* xr) {
    const i32x4 a0 = *reinterpret_cast<const i32x4*>(xr + 0);
    const i32x4 a1 = *reinterpret_cast<const i32x4*>(xr + 32);
    const i32x4 a2 = *reinterpret_cast<const i32x4*>(xr + 64);
    const i32x4 a3 = *reinterpret_cast<const i32x4*>(xr + 96);
    return i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                  a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
}

extern "C" __global__ __launch_bounds__(256, 6)
void dsv41_gemm_mxfp8_m16x16_k8(dsv41_gemm_kargs a) {
    // 8 K-waves x 16 rows x 16 cols f32 = 8,192 B exact (8 KiB).
    // Row parity swizzle r_phys = r ^ (wave >> 2) + col swizzle col ^ ((r & 6) << 1) guarantees
    // 0 bank conflicts on BOTH:
    //   * 2x ds_store_b128 (WMMA acc0 dump per wave)
    //   * 2x ds_load_2addr_stride64_b32 (lanes 0..15 read k=0..3, lanes 16..31 read k=4..7)
    __shared__ float s_red[8][16][16];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);   // 0..7 (8-way K split)

    const int wg_per_g = a.N >> 4;           // N / 16
    const int mblocks  = (a.M + 15) >> 4;    // ceil(M / 16)
    int mb, nb;
    if (mblocks == 1) {
        mb = 0;
        nb = (int)blockIdx.x;
    } else {
        mb = (int)blockIdx.x % mblocks;
        nb = (int)blockIdx.x / mblocks;
    }

    int g, n0;
    if (a.groups == 1) {
        g  = 0;
        n0 = nb << 4;
    } else if (a.groups == 2) {
        g  = (nb >= wg_per_g) ? 1 : 0;
        n0 = (nb - (g ? wg_per_g : 0)) << 4;
    } else {
        g  = nb / wg_per_g;
        n0 = (nb - g * wg_per_g) << 4;
    }

    const int m0       = mb << 4;
    const int m_end    = (m0 + 16 < a.M) ? (m0 + 16) : a.M;
    const int active_r = m_end - m0;         // 1..16 (uniform)

    const int steps     = a.Kp >> 7;
    const uint32_t ldx  = (uint32_t)(a.ldx ? a.ldx : a.Kp);
    const uint32_t ldxs = ldx >> 5;
    const int kb        = a.Kp >> 5;

    const int wr_r = lane & 15;
    const int wr_h = lane >> 4;

    f32x8 acc0 = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    // Wave-uniform guard: handles Kp < 1024 cleanly; all 8 waves still hit wg_barrier().
    if (wave < steps) {
        const uint32_t r_cl     = (uint32_t)(wr_r < active_r ? wr_r : (active_r - 1));
        const uint32_t x_off    = r_cl * ldx + (uint32_t)(wr_h << 4);
        const uint32_t xs_off   = r_cl * ldxs;
        const uint32_t lane_off = (uint32_t)(lane << 4);

        const uint8_t* x_p  = a.x  + (long long)g * a.x_g  + (long long)m0 * ldx  + (long long)wave * 128;
        const uint8_t* xs_p = a.xs + (long long)g * a.xs_g + (long long)m0 * ldxs + (long long)wave * 4;
        const uint8_t* wp0  = a.wp + (long long)g * a.wp_g + ((long long)(n0 >> 4) * steps + wave) * 2048;
        const uint8_t* ws_p = a.ws + (long long)g * a.ws_g + (long long)(n0 >> 5) * kb + (long long)wave * 4;

        // Prologue: issue first K-step (s = wave) loads
        int    sw = *reinterpret_cast<const int*>(ws_p);
        i32x16 bw = load_w_plane_nt(wp0, lane_off);
        i32x16 ax = load_x_tile(x_p + x_off);
        int    sx = *reinterpret_cast<const int*>(xs_p + xs_off);
        asm volatile("" : "+v"(sw) :: "memory");

        // Software-pipelined 8-way split-K loop (0 barriers!):
        // Prefetch next-step HBM weights (sw_next, bw_next) BEFORE WMMA so WMMA overlaps
        // all 4 NT weight loads; load L2-hot (ax, sx) after WMMA frees ax.
#pragma nounroll
        for (int s = wave; s + 8 < steps; s += 8) {
            wp0  += 8 * 2048;
            ws_p += 8 * 4;
            int          sw_next = *reinterpret_cast<const int*>(ws_p);
            const i32x16 bw_next = load_w_plane_nt(wp0, lane_off);
            asm volatile("" : "+v"(sw_next) :: "memory");

            acc0 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                0, bw, 0, ax, (short)0, acc0, 0, 0, sw, 0, 0, sx, false, false);

            x_p  += 8 * 128;
            xs_p += 8 * 4;
            ax    = load_x_tile(x_p + x_off);
            sx    = *reinterpret_cast<const int*>(xs_p + xs_off);
            sw    = sw_next;
            bw    = bw_next;
        }

        // Epilogue K-step (last step for this wave)
        acc0 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, bw, 0, ax, (short)0, acc0, 0, 0, sw, 0, 0, sx, false, false);
    }

    // Dump 16x16 partial accumulators into XOR-swizzled LDS (2x ds_store_b128, 0 bank conflicts)
    const int wr_r_phys = wr_r ^ (wave >> 2);
    const int wr_swz    = (wr_r & 6) << 1;
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r_phys][(wr_h * 8 + 0) ^ wr_swz]) = f32x4{acc0[0], acc0[1], acc0[2], acc0[3]};
    *reinterpret_cast<f32x4*>(&s_red[wave][wr_r_phys][(wr_h * 8 + 4) ^ wr_swz]) = f32x4{acc0[4], acc0[5], acc0[6], acc0[7]};

    // Single uniform wg_barrier() in the entire kernel
    wg_barrier();

    // Cooperative 8-wave reduction + coalesced 16-col epilogue:
    // Lanes 0..15 read k=0..3 (r_phys=r), lanes 16..31 read k=4..7 (r_phys=r^1) -> 0 bank conflicts,
    // only 2x ds_load_2addr_stride64_b32 per row, then 1x permlane_xor(16) finishes 8-way sum!
    const int k_half = lane >> 4;
    const int col    = lane & 15;
    const int k_base = k_half << 2;

    if (a.epi.mode == EPI_PUSH) {
#pragma nounroll
        for (int r = wave; r < active_r; r += 8) {
            const int r_phys  = r ^ k_half;
            const int swz_col = col ^ ((r & 6) << 1);
            const float v0    = s_red[k_base + 0][r_phys][swz_col];
            const float v1    = s_red[k_base + 1][r_phys][swz_col];
            const float v2    = s_red[k_base + 2][r_phys][swz_col];
            const float v3    = s_red[k_base + 3][r_phys][swz_col];
            const float hsum  = (v0 + v1) + (v2 + v3);
            const float val   = hsum + wave_xor_f32<16>(hsum);
            epi_push_row_16cols(a, val, g, n0, m0 + r, lane);
        }
        return;
    }

    // Plain output (EPI_NONE): coalesced 16-lane f32 (64 B) or bf16 (32 B) stores to a.y
    const long long y_g_off = (long long)g * a.y_g + n0 + col;
#pragma nounroll
    for (int r = wave; r < active_r; r += 8) {
        const int r_phys  = r ^ k_half;
        const int swz_col = col ^ ((r & 6) << 1);
        const float v0    = s_red[k_base + 0][r_phys][swz_col];
        const float v1    = s_red[k_base + 1][r_phys][swz_col];
        const float v2    = s_red[k_base + 2][r_phys][swz_col];
        const float v3    = s_red[k_base + 3][r_phys][swz_col];
        const float hsum  = (v0 + v1) + (v2 + v3);
        const float val   = hsum + wave_xor_f32<16>(hsum);
        if (lane < 16) {
            const long long o = y_g_off + (long long)(m0 + r) * a.ldy;
            if (a.out_bf16) {
                reinterpret_cast<uint16_t*>(a.y)[o] = f2bf(val);
            } else {
                reinterpret_cast<float*>(a.y)[o] = val;
            }
        }
    }
}
