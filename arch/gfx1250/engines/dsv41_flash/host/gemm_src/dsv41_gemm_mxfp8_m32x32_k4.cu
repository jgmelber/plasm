// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// DSv4.1 medium-M (M = 33..96) 8-wave (2M x 4K) in-LDS split-K MXFP8 GEMM for gfx1250
// (Plasm, own source).
//
//   y[g][m][n] = sum_k x[g][m][k] * w[g][n][k]    (f32 accumulate, f32/bf16 or fused epi out)
//
// Exact 216-byte dsv41_gemm_kargs ABI, planar weight layout, ws [N/32][Kp/32] scales,
// block = 256 (8 Wave32s), M_TILE = 32, N_TILE = 32 (N % 32 == 0), kslices = 1:
//
//   - Grid: blockIdx.x = (g * (N/32) + nb_local) * mblocks + mb, mblocks = (M + 31) >> 5.
//     Gives 192 WGs on WO_A (75% of 256 CUs), 168 WGs on WQKV_A (66%, ZERO atomics),
//     96 WGs on W_COMP (3x m6's 32 WGs).
//   - 2M x 4K wave decomposition:
//       wave_m = wave & 1  (0..1, owns 16 rows: m_wave = m0 + wave_m * 16)
//       wave_k = wave >> 1 (0..3, owns strided K-steps s = wave_k, wave_k+4, ...)
//     Each wave runs only Kp / 512 K-steps (8 steps for Kp=4096, 10 for Kp=5120) with:
//       * Cached plane W loads (shared 2x in L1 across wave_m=0..1 and 3x in L2 across mblocks!)
//       * Cached X/xs/ws loads (shared in L2 across all N/32 WGs)
//       * Software-pipelined prefetch of (sw_next, bw0_next) into freed bw0 VGPRs between WMMA0 & WMMA1
//       * ZERO s_barrier inside the K-loop, <= 80 VGPRs, 0 spills!
//   - Single uniform wg_barrier() + 16,384 B XOR-swizzled LDS K-reduction (0 bank conflicts):
//       s_red[2][4][16][32] with col_phys = col ^ ((r & 7) << 2):
//         * 4x ds_store_b128 (0 bank conflicts) to dump 16x32 partial accumulators per wave
//         * 1 single uniform wg_barrier() in the entire kernel
//         * Each of the 8 waves owns 4 rows (r = wave * 4 + 0..3), 32 lanes = 32 contiguous cols:
//           4x bank-conflict-free ds_load_b32, deterministic tree sum (v0 + v1) + (v2 + v3)
//   - Wave-native 32-lane coalesced epilogue (ZERO transpose LDS, ZERO global y touch on fused epi):
//       * EPI_NONE  : coalesced 128 B f32 or 64 B bf16 store directly to a.y (supports planar & shared-X)
//       * EPI_MXFP8 : bf16 round -> 5-step Wave32 butterfly max -> E8M0 + RNE E4M3FN -> 32 B coalesced q + 1 B qs
//       * EPI_QROPE : exact separate-FP32 GPT-J RoPE on blocks 14..15 via DPP xor:1 -> bf16 -> MXFP8
//       * EPI_PUSH  : optional add2 (+ zero_after on add2 only) -> canonical bf16 -> DPP xor:1 -> 64 B SCOPE_SYS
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
    Dsv41GemmEpi epi;                       // fused epilogue (mode 0 = none)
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
// Bit-exact with dsv41_gemm_epilogue() for EPI_PUSH, EPI_MXFP8, and EPI_QROPE; NEVER touches a.y!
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

static __device__ inline __attribute__((always_inline)) i32x16 load_w_plane(const uint8_t* wp, uint32_t lane_off) {
    const i32x4* p  = reinterpret_cast<const i32x4*>(wp + lane_off);
    const i32x4  w0 = p[0], w1 = p[32], w2 = p[64], w3 = p[96];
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
void dsv41_gemm_mxfp8_m32x32_k4(dsv41_gemm_kargs a) {
    // 2 M-halves x 4 K-waves x 16 rows x 32 cols f32 = 16,384 B exact (16 KiB).
    // XOR swizzle col ^ ((r & 7) << 2) guarantees 0 bank conflicts on BOTH:
    //   * 4x ds_store_b128 (WMMA acc0/acc1 dump per wave)
    //   * 4x ds_load_b32   (cooperative 4-way K-sum across 32 lanes)
    __shared__ float s_red[2][4][16][32];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);   // 0..7
    const int wave_m = wave & 1;                                    // 0..1 (16 rows each)
    const int wave_k = wave >> 1;                                   // 0..3 (4-way K split)

    const int wg_per_g = a.N >> 5;           // N / 32
    const int mblocks  = (a.M + 31) >> 5;    // ceil(M / 32)
    const int mb       = blockIdx.x % mblocks;
    const int nb       = blockIdx.x / mblocks;
    const int m0       = mb << 5;
    const int m_end    = (m0 + 32 < a.M) ? (m0 + 32) : a.M;
    const int active_r = m_end - m0;         // 1..32 (uniform)
    const int g        = nb / wg_per_g;
    const int n0       = (nb - g * wg_per_g) << 5;

    const int steps     = a.Kp >> 7;
    const uint32_t ldx  = (uint32_t)(a.ldx ? a.ldx : a.Kp);
    const uint32_t ldxs = ldx >> 5;
    const int kb        = a.Kp >> 5;

    const int m_wave    = m0 + (wave_m << 4);
    const int wr_r      = lane & 15;
    const int wr_h      = lane >> 4;

    f32x8 acc0 = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc1 = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    // Wave-uniform guard: skip K-loop for inactive tail M-half (e.g. M=65..80) or Kp < 512 (wave_k >= steps).
    // All 8 waves still participate in the single uniform wg_barrier() below!
    if (m_wave < m_end && wave_k < steps) {
        const int wave_rows = (m_end - m_wave < 16) ? (m_end - m_wave) : 16;
        const uint32_t r_cl = (uint32_t)(wr_r < wave_rows ? wr_r : (wave_rows - 1));
        const uint32_t x_off    = r_cl * ldx + (uint32_t)(wr_h << 4);
        const uint32_t xs_off   = r_cl * ldxs;
        const uint32_t lane_off = (uint32_t)(lane << 4);

        const uint8_t* x_p  = a.x  + (long long)g * a.x_g  + (long long)m_wave * ldx  + (long long)wave_k * 128;
        const uint8_t* xs_p = a.xs + (long long)g * a.xs_g + (long long)m_wave * ldxs + (long long)wave_k * 4;
        const uint8_t* wp0  = a.wp + (long long)g * a.wp_g + ((long long)(n0 >> 4) * steps + wave_k) * 2048;
        const uint8_t* wp1  = wp0  + (long long)steps * 2048;
        const uint8_t* ws_p = a.ws + (long long)g * a.ws_g + (long long)(n0 >> 5) * kb + (long long)wave_k * 4;

        // Prologue: load first K-step (s = wave_k) with bw1 STRICTLY last so WMMA0 starts at wait_loadcnt(4)!
        int    sw  = *reinterpret_cast<const int*>(ws_p);
        i32x16 bw0 = load_w_plane(wp0, lane_off);
        i32x16 ax  = load_x_tile(x_p + x_off);
        int    sx  = *reinterpret_cast<const int*>(xs_p + xs_off);
        asm volatile("" : "+v"(sw) :: "memory");
        i32x16 bw1 = load_w_plane(wp1, lane_off);

        // Software-pipelined K-loop (0 barriers!):
        //   WMMA0 starts at wait_loadcnt(4) (overlapping bw1!), consumes bw0 ->
        //   prefetch (sw_next, bw0_next) into freed bw0 VGPRs ->
        //   WMMA1 starts at wait_loadcnt(5) (overlapping sw_next + bw0_next!), consumes bw1 + ax ->
        //   issue (ax_next, sx_next, bw1_next) with bw1_next strictly last!
#pragma nounroll
        for (int s = wave_k; s + 4 < steps; s += 4) {
            acc0 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                0, bw0, 0, ax, (short)0, acc0, 0, 0, sw, 0, 0, sx, false, false);

            wp0  += 4 * 2048;
            ws_p += 4 * 4;
            int          sw_next  = *reinterpret_cast<const int*>(ws_p);
            const i32x16 bw0_next = load_w_plane(wp0, lane_off);
            asm volatile("" : "+v"(sw_next) :: "memory");

            acc1 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                0, bw1, 0, ax, (short)0, acc1, 0, 0, sw, 0, 0, sx, false, false);

            x_p  += 4 * 128;
            xs_p += 4 * 4;
            wp1  += 4 * 2048;
            ax   = load_x_tile(x_p + x_off);
            sx   = *reinterpret_cast<const int*>(xs_p + xs_off);
            asm volatile("" ::: "memory");
            bw1  = load_w_plane(wp1, lane_off);
            sw   = sw_next;
            bw0  = bw0_next;
        }

        // Epilogue K-step (last step for this wave_k)
        acc0 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, bw0, 0, ax, (short)0, acc0, 0, 0, sw, 0, 0, sx, false, false);
        acc1 = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, bw1, 0, ax, (short)0, acc1, 0, 0, sw, 0, 0, sx, false, false);
    }

    // Dump 16x32 partial accumulators into XOR-swizzled LDS (4x ds_store_b128, 0 bank conflicts)
    const int wr_swz = (wr_r & 7) << 2;
    *reinterpret_cast<f32x4*>(&s_red[wave_m][wave_k][wr_r][(wr_h * 8 + 0)      ^ wr_swz]) = f32x4{acc0[0], acc0[1], acc0[2], acc0[3]};
    *reinterpret_cast<f32x4*>(&s_red[wave_m][wave_k][wr_r][(wr_h * 8 + 4)      ^ wr_swz]) = f32x4{acc0[4], acc0[5], acc0[6], acc0[7]};
    *reinterpret_cast<f32x4*>(&s_red[wave_m][wave_k][wr_r][(16 + wr_h * 8 + 0) ^ wr_swz]) = f32x4{acc1[0], acc1[1], acc1[2], acc1[3]};
    *reinterpret_cast<f32x4*>(&s_red[wave_m][wave_k][wr_r][(16 + wr_h * 8 + 4) ^ wr_swz]) = f32x4{acc1[4], acc1[5], acc1[6], acc1[7]};

    // Single uniform wg_barrier() in the entire kernel
    wg_barrier();

    // Cooperative 8-wave reduction + wave-native epilogue:
    // Each wave owns 4 consecutive rows r = wave * 4 + (0..3), 32 lanes = 32 contiguous cols!
    const int r_base    = wave << 2;
    const int rm_half   = wave >> 2;          // r >> 4, uniform across wave and all 4 rows
    const int r16_base  = (wave & 3) << 2;    // (r & 15) base, uniform

    if (a.epi.mode != EPI_NONE) {
#pragma nounroll
        for (int i = 0; i < 4; ++i) {
            const int r = r_base + i;
            if (r >= active_r) break;
            const int r16     = r16_base + i;
            const int swz_col = lane ^ ((r16 & 7) << 2);
            const float v0    = s_red[rm_half][0][r16][swz_col];
            const float v1    = s_red[rm_half][1][r16][swz_col];
            const float v2    = s_red[rm_half][2][r16][swz_col];
            const float v3    = s_red[rm_half][3][r16][swz_col];
            const float val   = (v0 + v1) + (v2 + v3);
            epi_row_32lanes(a, val, g, n0, m0 + r, lane);
        }
        return;
    }

    // Plain output (EPI_NONE): coalesced 32-lane f32 (128 B) or bf16 (64 B) stores to a.y
    const long long y_g_off = (long long)g * a.y_g + n0 + lane;
#pragma nounroll
    for (int i = 0; i < 4; ++i) {
        const int r = r_base + i;
        if (r >= active_r) break;
        const int r16     = r16_base + i;
        const int swz_col = lane ^ ((r16 & 7) << 2);
        const float v0    = s_red[rm_half][0][r16][swz_col];
        const float v1    = s_red[rm_half][1][r16][swz_col];
        const float v2    = s_red[rm_half][2][r16][swz_col];
        const float v3    = s_red[rm_half][3][r16][swz_col];
        const float val   = (v0 + v1) + (v2 + v3);
        const long long o = y_g_off + (long long)(m0 + r) * a.ldy;
        if (a.out_bf16) {
            reinterpret_cast<uint16_t*>(a.y)[o] = f2bf(val);
        } else {
            reinterpret_cast<float*>(a.y)[o] = val;
        }
    }
}
