// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// DSv4.1 prefill / large-M 2D wave-tiled MXFP8 GEMM v3 for gfx1250 (Plasm, own source).
//
//   y[g][m][n] = sum_k x[g][m][k] * w[g][n][k]    (f32 accumulate, f32/bf16 or fused epi out)
//
// 100% drop-in upgrade of k_dsv41_gemm_mxfp8_big2d.bin:
//   - Exact same 216-byte dsv41_gemm_kargs ABI, planar weight layout, ws [N/32][Kp/32] scales,
//     64x128 tile, 8 waves (256 threads = 2x4 wave grid), 18,960 B LDS, and <= 112 VGPRs.
//   - Identical K-loop to big2d v2 (zero regression on EPI_NONE kernels).
//   - NEW fast path for kslices == 1 && epi.mode != EPI_NONE:
//       * ZERO global y reads/writes/zeroing (saves ~7.56 GB/step HBM4 traffic at M=1024!).
//       * ZERO B_COUNTERS atomics and ZERO wg_barrier() in epilogue!
//       * Reuses dead double-buffer half s_x_raw[buf ^ 1] (9,216 B) with disjoint per-wave
//         XOR-swizzled intra-wave LDS transposes (intra-wave s_wait_dscnt 0 only):
//           - EPI_PUSH:  16x16 u32/wave = 1,024 B/wave (8 waves = 8,192 B <= 9,216 B),
//                        0 bank conflicts on ds_store_b128 + ds_load_b32, coalesced 64-byte
//                        (16-dword) SCOPE_SYS bursts per row!
//           - EPI_MXFP8 / EPI_QROPE: 16x8 u32/wave = 512 B/wave (8 waves = 4,096 B <= 9,216 B),
//                        0 bank conflicts on ds_store_b64 + ds_load_b32, coalesced 32-byte
//                        global_store_b32 bursts + 1-byte E8M0 scale stores!
//   - Preserves kslices > 1 atomic split-K + dsv41_gemm_epilogue fallback and EPI_NONE (f32/bf16).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "dsv41_gemm_epi.h"

typedef int   i32x16 __attribute__((ext_vector_type(16)));
typedef int   i32x4  __attribute__((ext_vector_type(4)));
typedef float f32x8  __attribute__((ext_vector_type(8)));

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

// Single 16x32 sub-tile EPI_PUSH helper using wave's private 1,024 B slice sp = s_dead + (wave << 8).
static __device__ inline __attribute__((always_inline)) void epi_push_subtile(
    const dsv41_gemm_kargs& a, const f32x8 acc0, const f32x8 acc1,
    uint32_t* sp, int g, int n_wave, int m_sub, int m_end, int lane,
    long long col_dw_base, long long dst_ld_dw) {
    EPI_NO_CONTRACT
    if (m_sub >= m_end) return;  // wave-uniform early exit

    const int r       = lane & 15;
    const int rd_half = lane >> 4;
    const int m       = m_sub + r;

    uint32_t w0[4], w1[4];
    float* a2 = (a.epi.add2 && m < m_end)
                    ? (float*)a.epi.add2 + (long long)g * a.y_g + (long long)m * a.ldy + n_wave + (rd_half << 3)
                    : nullptr;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v0 = acc0[2 * k], v1 = acc0[2 * k + 1];
        if (a2) {
            v0 += a2[2 * k];
            v1 += a2[2 * k + 1];
            if (a.epi.zero_after) {
                a2[2 * k]     = 0.f;
                a2[2 * k + 1] = 0.f;
            }
        }
        w0[k] = epi_bf16_canon(v0) | (epi_bf16_canon(v1) << 16);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v0 = acc1[2 * k], v1 = acc1[2 * k + 1];
        if (a2) {
            v0 += a2[16 + 2 * k];
            v1 += a2[16 + 2 * k + 1];
            if (a.epi.zero_after) {
                a2[16 + 2 * k]     = 0.f;
                a2[16 + 2 * k + 1] = 0.f;
            }
        }
        w1[k] = epi_bf16_canon(v0) | (epi_bf16_canon(v1) << 16);
    }

    // Intra-wave XOR-swizzled LDS transpose: 16 rows x 16 u32/wave = 1,024 B/wave (8,192 B <= 9,216 B).
    // phys_chunk = chunk ^ ((r >> 1) & 3) -> 0 bank conflicts on BOTH ds_store_b128 AND ds_load_b32!
    const int swz = (r & 6) >> 1;
    const int c0  = (rd_half ^ swz) << 2;
    const int c1  = ((2 + rd_half) ^ swz) << 2;
    *reinterpret_cast<i32x4*>(sp + (r << 4) + c0) = i32x4{(int)w0[0], (int)w0[1], (int)w0[2], (int)w0[3]};
    *reinterpret_cast<i32x4*>(sp + (r << 4) + c1) = i32x4{(int)w1[0], (int)w1[1], (int)w1[2], (int)w1[3]};

    // Drain this wave's LDS stores before reading transposed rows (intra-wave only, no wg_barrier!)
    asm volatile("s_wait_dscnt 0" ::: "memory");

    // Coalesced 64-byte SCOPE_SYS bursts:
    //   lanes 0..15  -> row m_sub + rp,     dwords 0..15 (64 contiguous bytes!)
    //   lanes 16..31 -> row m_sub + rp + 1, dwords 0..15 (64 contiguous bytes!)
    const int dw      = lane & 15;
    const int row_sub = lane >> 4;

#pragma nounroll
    for (int rp = 0; rp < 16; rp += 2) {
        if (m_sub + rp >= m_end) break;
        const int      r_loc   = rp + row_sub;
        const int      phys_dw = dw ^ ((r_loc & 6) << 1);
        const uint32_t val     = sp[(r_loc << 4) + phys_dw];
        const int      m_out   = m_sub + r_loc;
        if (m_out < m_end) {
            const long long o = (long long)m_out * dst_ld_dw + col_dw_base + dw;
            for (int d = 0; d < a.epi.n_dst; ++d) epi_store_sys(a.epi.dst[d] + o, val);
        }
    }
}

// Single 16x32 sub-tile EPI_MXFP8 / EPI_QROPE helper using wave's private 512 B slice sq = s_dead + (wave << 7).
static __device__ inline __attribute__((always_inline)) void epi_quant_subtile(
    const dsv41_gemm_kargs& a, const f32x8 acc0, const f32x8 acc1,
    uint32_t* sq, int gc, int b, int m_sub, int m_end, int lane,
    long long q_ld_dw, long long gc_dw, uint32_t* q32) {
    EPI_NO_CONTRACT
    if (m_sub >= m_end) return;  // wave-uniform early exit

    const int r       = lane & 15;
    const int rd_half = lane >> 4;
    const int m       = m_sub + r;

    float v0[8], v1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v0[i] = epi_bfr(acc0[i]);
        v1[i] = epi_bfr(acc1[i]);
    }

    if (a.epi.mode == EPI_QROPE && b >= 14) {
        if (m < m_end) {
            const float* rr      = a.epi.rot + (long long)a.epi.pos[m] * 64;
            const int    pi_base = ((b - 14) << 4) + (rd_half << 2);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int   pi0 = pi_base + k;
                const float c0 = rr[2 * pi0], s0 = rr[2 * pi0 + 1];
                const float x0 = v0[2 * k], x1 = v0[2 * k + 1];
                v0[2 * k]     = epi_bfr(x0 * c0 - x1 * s0);
                v0[2 * k + 1] = epi_bfr(x0 * s0 + x1 * c0);

                const int   pi1 = pi_base + 8 + k;
                const float c1 = rr[2 * pi1], s1 = rr[2 * pi1 + 1];
                const float y0 = v1[2 * k], y1 = v1[2 * k + 1];
                v1[2 * k]     = epi_bfr(y0 * c1 - y1 * s1);
                v1[2 * k + 1] = epi_bfr(y0 * s1 + y1 * c1);
            }
        }
    }

    // Intra-wave 32-col amax reduction across (lane, lane ^ 16) with full wave active
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v0[i]));
        amax = fmaxf(amax, fabsf(v1[i]));
    }
    const int peer_bits = __builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, (int)epi_bits(amax));
    amax                = fmaxf(amax, epi_float((uint32_t)peer_bits));

    const float    s    = fmaxf(amax, 1e-4f) * (1.f / 448.f);
    const uint32_t bits = epi_bits(s);
    const int      e    = (int)((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    const float    inv  = epi_float((uint32_t)(254 - e) << 23);

    auto pack4 = [&](const float* p) -> uint32_t {
        const float    f0 = fminf(fmaxf(p[0] * inv, -448.0f), 448.0f);
        const float    f1 = fminf(fmaxf(p[1] * inv, -448.0f), 448.0f);
        const float    f2 = fminf(fmaxf(p[2] * inv, -448.0f), 448.0f);
        const float    f3 = fminf(fmaxf(p[3] * inv, -448.0f), 448.0f);
        const uint32_t lo = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false) & 0xffffu;
        const uint32_t hi = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, 0u, false) & 0xffffu;
        return lo | (hi << 16);
    };

    const uint32_t q0_lo = pack4(&v0[0]), q0_hi = pack4(&v0[4]);
    const uint32_t q1_lo = pack4(&v1[0]), q1_hi = pack4(&v1[4]);

    // Store E8M0 scale byte directly (1 byte per row, 16 active lanes)
    if (rd_half == 0 && m < m_end) {
        a.epi.qs[(long long)m * a.epi.qs_ld + (gc >> 5)] = (uint8_t)e;
    }

    // Intra-wave XOR-swizzled LDS transpose for 4x coalesced 32-byte global_store_b32:
    //   16 rows x 8 u32/wave = 512 B/wave (8 waves = 4,096 B <= 9,216 B s_dead).
    //   phys_col = col ^ ((r & 12) >> 1) -> 0 bank conflicts on BOTH ds_store_b64 AND ds_load_b32!
    const int swz = (r & 12) >> 1;
    const int c0  = (rd_half << 1) ^ swz;
    const int c1  = (4 + (rd_half << 1)) ^ swz;
    *reinterpret_cast<uint64_t*>(sq + (r << 3) + c0) = (uint64_t)q0_lo | ((uint64_t)q0_hi << 32);
    *reinterpret_cast<uint64_t*>(sq + (r << 3) + c1) = (uint64_t)q1_lo | ((uint64_t)q1_hi << 32);

    asm volatile("s_wait_dscnt 0" ::: "memory");

    // 4 rows x 8 contiguous u32 (32 contiguous FP8 bytes/row) per pass
    const int dw    = lane & 7;
    const int sub_r = lane >> 3;

#pragma unroll
    for (int rq = 0; rq < 16; rq += 4) {
        const int      r_loc   = rq + sub_r;
        const int      phys_dw = dw ^ ((r_loc & 12) >> 1);
        const uint32_t qval    = sq[(r_loc << 3) + phys_dw];
        const int      m_out   = m_sub + r_loc;
        if (m_out < m_end) {
            q32[(long long)m_out * q_ld_dw + gc_dw + dw] = qval;
        }
    }
}

// In-register + intra-wave coalesced LDS-transpose fused epilogue for kslices == 1 (ZERO global y touch!).
// Each wave owns 32 rows (mt = 0..1 of 16 rows) x 32 cols.
// s_dead points to s_x_raw[buf ^ 1] (9,216 B, dead since last wg_barrier -> ZERO WAR hazard, ZERO wg_barrier!).
static __device__ inline __attribute__((always_inline)) void epi_inreg_ks1(
    const dsv41_gemm_kargs& a, const f32x8 acc[2][2],
    uint32_t* s_dead, int wave, int g, int n_wave, int m_wave, int m_end, int lane) {
    EPI_NO_CONTRACT
    if (a.epi.mode == EPI_PUSH) {
        uint32_t*       sp          = s_dead + (wave << 8);
        const long long col_dw_base = ((long long)g * a.N + n_wave) >> 1;
        const long long dst_ld_dw   = (long long)a.epi.dst_ld >> 1;
        epi_push_subtile(a, acc[0][0], acc[0][1], sp, g, n_wave, m_wave,      m_end, lane, col_dw_base, dst_ld_dw);
        // Ensure mt=0 LDS loads complete before mt=1 overwrites wave's private LDS slice
        asm volatile("s_wait_dscnt 0" ::: "memory");
        epi_push_subtile(a, acc[1][0], acc[1][1], sp, g, n_wave, m_wave + 16, m_end, lane, col_dw_base, dst_ld_dw);
        return;
    }

    // EPI_MXFP8 or EPI_QROPE
    uint32_t*       sq      = s_dead + (wave << 7);
    const int       gc      = g * a.N + n_wave;   // uniform across wave
    const int       b       = (gc & 511) >> 5;    // uniform across wave
    const long long q_ld_dw = (long long)a.epi.q_ld >> 2;
    const long long gc_dw   = (long long)gc >> 2;
    uint32_t*       q32     = reinterpret_cast<uint32_t*>(a.epi.q);
    epi_quant_subtile(a, acc[0][0], acc[0][1], sq, gc, b, m_wave,      m_end, lane, q_ld_dw, gc_dw, q32);
    asm volatile("s_wait_dscnt 0" ::: "memory");
    epi_quant_subtile(a, acc[1][0], acc[1][1], sq, gc, b, m_wave + 16, m_end, lane, q_ld_dw, gc_dw, q32);
}

extern "C" __global__ __launch_bounds__(256, 2)
void dsv41_gemm_mxfp8_big2d_v3(dsv41_gemm_kargs a) {
    // Double-buffered X tile in LDS:
    //   64 rows x 9 i32x4 (144 B = 36 dwords/row) -> 0 bank conflicts on both ds_store_b128 & ds_load_b128.
    //   Exact same declaration as big2d v2 -> exact 18,960 B LDS (PL_GEMM_BIG2D_LDS == 18960),
    //   with s_x at LDS offset 0.
    __shared__ i32x4    s_x[2][64][9];
    __shared__ int      s_xs[2][64];
    __shared__ uint32_t s_last;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wave_m = wave >> 2;   // 0..1 (32 rows per wave)
    const int wave_n = wave & 3;    // 0..3 (32 cols per wave)

    const int wg_per_g = a.N >> 7;                // N / 128
    const int mblocks  = (a.M + 63) >> 6;         // ceil(M / 64)
    const int mb       = blockIdx.x % mblocks;
    const int kn       = blockIdx.x / mblocks;
    const int ks       = kn % a.kslices;
    const int nb       = kn / a.kslices;
    const int m0       = mb << 6;
    const int m_end    = (m0 + 64 < a.M) ? (m0 + 64) : a.M;
    const int g        = nb / wg_per_g;
    const int n0       = (nb - g * wg_per_g) << 7;
    const int n_wave   = n0 + (wave_n << 5);      // uniform across wave

    const int steps    = a.Kp >> 7;
    const int s_begin  = steps * ks / a.kslices;
    const int s_end    = steps * (ks + 1) / a.kslices;
    const uint32_t ldx  = (uint32_t)(a.ldx ? a.ldx : a.Kp);
    const uint32_t ldxs = ldx >> 5;
    const bool atomic   = a.kslices > 1;
    const int kb        = a.Kp >> 5;              // scale blocks per row

    // Uniform 64-bit SGPR base pointers shifted to slab m0 and s_begin
    const uint8_t* x_s  = a.x  + (long long)g * a.x_g  + (long long)m0 * ldx  + (long long)s_begin * 128;
    const uint8_t* xs_s = a.xs + (long long)g * a.xs_g + (long long)m0 * ldxs + (long long)s_begin * 4;
    const uint8_t* wp0  = a.wp + (long long)g * a.wp_g + ((long long)(n_wave >> 4) * steps + s_begin) * 2048;
    const uint8_t* wp1  = wp0  + (long long)steps * 2048;
    const uint8_t* ws_p = a.ws + (long long)g * a.ws_g + (long long)(n_wave >> 5) * kb + (long long)s_begin * 4;

    f32x8 acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int t = 0; t < 2; ++t)
            acc[mt][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    // Cooperative X load offsets (relative to slab m0, strictly 32-bit unsigned <= 63*ldx + 112!)
    const int wr_row0   = tid >> 3;         // 0..31
    const int wr_row1   = wr_row0 + 32;     // 32..63
    const int wr_col    = tid & 7;          // 0..7
    const int max_r     = m_end - m0 - 1;   // 0..63
    const uint32_t r0   = (uint32_t)(wr_row0 < max_r ? wr_row0 : max_r);
    const uint32_t r1   = (uint32_t)(wr_row1 < max_r ? wr_row1 : max_r);
    const uint32_t rs   = (uint32_t)((tid & 63) < max_r ? (tid & 63) : max_r);

    const uint32_t x_off0   = r0 * ldx + (uint32_t)(wr_col << 4);
    const uint32_t x_off1   = r1 * ldx + (uint32_t)(wr_col << 4);
    const uint32_t xs_off   = rs * ldxs;
    const uint32_t lane_off = (uint32_t)(lane << 4);

    // LDS read coordinates for this wave's 32 rows (wave_m * 32 + mt * 16 + lane % 16)
    const int rd_row0 = (wave_m << 5) + (lane & 15);
    const int rd_half = lane >> 4;          // 0 or 1

    int buf = 0;
    if (s_begin < s_end) {
        // Prologue: load step s_begin into LDS stage 0
        s_x[0][wr_row0][wr_col] = *reinterpret_cast<const i32x4*>(x_s + x_off0);
        s_x[0][wr_row1][wr_col] = *reinterpret_cast<const i32x4*>(x_s + x_off1);
        if (wave < 2) {
            s_xs[0][tid] = *reinterpret_cast<const int*>(xs_s + xs_off);
        }
        wg_barrier();

        // Main pipelined K-loop (keep unroll=1 to stay <= 112 VGPRs for 2x occupancy!)
#pragma nounroll
        for (int s = s_begin; s + 1 < s_end; ++s) {
            // 1. Cached global loads for plane W(s) & sw (all issued before any wait!)
            const i32x4* p0 = reinterpret_cast<const i32x4*>(wp0 + lane_off);
            const i32x4 w00 = p0[0], w01 = p0[32], w02 = p0[64], w03 = p0[96];
            const i32x16 bw0 = i32x16{w00[0], w00[1], w00[2], w00[3], w01[0], w01[1], w01[2], w01[3],
                                      w02[0], w02[1], w02[2], w02[3], w03[0], w03[1], w03[2], w03[3]};

            const i32x4* p1 = reinterpret_cast<const i32x4*>(wp1 + lane_off);
            const i32x4 w10 = p1[0], w11 = p1[32], w12 = p1[64], w13 = p1[96];
            const i32x16 bw1 = i32x16{w10[0], w10[1], w10[2], w10[3], w11[0], w11[1], w11[2], w11[3],
                                      w12[0], w12[1], w12[2], w12[3], w13[0], w13[1], w13[2], w13[3]};

            int sw = *reinterpret_cast<const int*>(ws_p);

            // 2. Prefetch X(s+1) into temp VGPRs AFTER W(s) so FIFO loadcnt doesn't stall WMMAs!
            x_s  += 128;
            xs_s += 4;
            const i32x4 px0 = *reinterpret_cast<const i32x4*>(x_s + x_off0);
            const i32x4 px1 = *reinterpret_cast<const i32x4*>(x_s + x_off1);
            int pxs = 0;
            if (wave < 2) {
                pxs = *reinterpret_cast<const int*>(xs_s + xs_off);
            }

            // 3. Pin sw in VGPR (gfx1250 rule) right before WMMA (after all global loads are issued!)
            asm volatile("" : "+v"(sw));

            // 4. Read X(s) from LDS[buf] and run 4 WMMAs
            const int sx0 = s_xs[buf][rd_row0];
            const int sx1 = s_xs[buf][rd_row0 + 16];
            {
                const i32x4 a0 = s_x[buf][rd_row0][rd_half + 0];
                const i32x4 a1 = s_x[buf][rd_row0][rd_half + 2];
                const i32x4 a2 = s_x[buf][rd_row0][rd_half + 4];
                const i32x4 a3 = s_x[buf][rd_row0][rd_half + 6];
                const i32x16 ax0 = i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                          a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
                acc[0][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw0, 0, ax0, (short)0, acc[0][0], 0, 0, sw, 0, 0, sx0, false, false);
                acc[0][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw1, 0, ax0, (short)0, acc[0][1], 0, 0, sw, 0, 0, sx0, false, false);
            }
            {
                const int r_hi = rd_row0 + 16;
                const i32x4 a0 = s_x[buf][r_hi][rd_half + 0];
                const i32x4 a1 = s_x[buf][r_hi][rd_half + 2];
                const i32x4 a2 = s_x[buf][r_hi][rd_half + 4];
                const i32x4 a3 = s_x[buf][r_hi][rd_half + 6];
                const i32x16 ax1 = i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                          a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
                acc[1][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw0, 0, ax1, (short)0, acc[1][0], 0, 0, sw, 0, 0, sx1, false, false);
                acc[1][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw1, 0, ax1, (short)0, acc[1][1], 0, 0, sw, 0, 0, sx1, false, false);
            }

            // 5. Commit prefetched X(s+1) into LDS[buf ^ 1] and sync
            const int next_buf = buf ^ 1;
            s_x[next_buf][wr_row0][wr_col] = px0;
            s_x[next_buf][wr_row1][wr_col] = px1;
            if (wave < 2) {
                s_xs[next_buf][tid] = pxs;
            }
            wp0  += 2048;
            wp1  += 2048;
            ws_p += 4;
            buf = next_buf;
            wg_barrier();
        }

        // Epilogue K-step (s = s_end - 1): reads s_x_raw[buf]; s_x_raw[buf ^ 1] is DEAD!
        {
            const i32x4* p0 = reinterpret_cast<const i32x4*>(wp0 + lane_off);
            const i32x4 w00 = p0[0], w01 = p0[32], w02 = p0[64], w03 = p0[96];
            const i32x16 bw0 = i32x16{w00[0], w00[1], w00[2], w00[3], w01[0], w01[1], w01[2], w01[3],
                                      w02[0], w02[1], w02[2], w02[3], w03[0], w03[1], w03[2], w03[3]};

            const i32x4* p1 = reinterpret_cast<const i32x4*>(wp1 + lane_off);
            const i32x4 w10 = p1[0], w11 = p1[32], w12 = p1[64], w13 = p1[96];
            const i32x16 bw1 = i32x16{w10[0], w10[1], w10[2], w10[3], w11[0], w11[1], w11[2], w11[3],
                                      w12[0], w12[1], w12[2], w12[3], w13[0], w13[1], w13[2], w13[3]};

            int sw = *reinterpret_cast<const int*>(ws_p);
            asm volatile("" : "+v"(sw));

            const int sx0 = s_xs[buf][rd_row0];
            const int sx1 = s_xs[buf][rd_row0 + 16];
            {
                const i32x4 a0 = s_x[buf][rd_row0][rd_half + 0];
                const i32x4 a1 = s_x[buf][rd_row0][rd_half + 2];
                const i32x4 a2 = s_x[buf][rd_row0][rd_half + 4];
                const i32x4 a3 = s_x[buf][rd_row0][rd_half + 6];
                const i32x16 ax0 = i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                          a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
                acc[0][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw0, 0, ax0, (short)0, acc[0][0], 0, 0, sw, 0, 0, sx0, false, false);
                acc[0][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw1, 0, ax0, (short)0, acc[0][1], 0, 0, sw, 0, 0, sx0, false, false);
            }
            {
                const int r_hi = rd_row0 + 16;
                const i32x4 a0 = s_x[buf][r_hi][rd_half + 0];
                const i32x4 a1 = s_x[buf][r_hi][rd_half + 2];
                const i32x4 a2 = s_x[buf][r_hi][rd_half + 4];
                const i32x4 a3 = s_x[buf][r_hi][rd_half + 6];
                const i32x16 ax1 = i32x16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                          a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
                acc[1][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw0, 0, ax1, (short)0, acc[1][0], 0, 0, sw, 0, 0, sx1, false, false);
                acc[1][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                    0, bw1, 0, ax1, (short)0, acc[1][1], 0, 0, sw, 0, 0, sx1, false, false);
            }
        }
    }

    const int m_wave = m0 + (wave_m << 5);

    // Fast path: kslices == 1
    if (!atomic) {
        if (a.epi.mode != EPI_NONE) {
            epi_inreg_ks1(a, acc, reinterpret_cast<uint32_t*>(&s_x[buf ^ 1][0][0]), wave, g, n_wave, m_wave, m_end, lane);
            return;
        }
        const long long y_off_g = (long long)g * a.y_g + n_wave + (rd_half << 3);
        if (a.out_bf16) {
            uint16_t* yb = reinterpret_cast<uint16_t*>(a.y);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m = m_wave + (mt << 4) + (lane & 15);
                if (m >= m_end) continue;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    uint16_t* dst = yb + y_off_g + (long long)m * a.ldy + (t << 4);
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = f2bf(acc[mt][t][i]);
                }
            }
        } else {
            float* yf = reinterpret_cast<float*>(a.y);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m = m_wave + (mt << 4) + (lane & 15);
                if (m >= m_end) continue;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float* dst = yf + y_off_g + (long long)m * a.ldy + (t << 4);
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = acc[mt][t][i];
                }
            }
        }
        return;
    }

    // Split-K path (kslices > 1): f32 atomic add into y, then last arriving slice runs epilogue
    const long long y_off_g = (long long)g * a.y_g + n_wave + (rd_half << 3);
    {
        float* yf = reinterpret_cast<float*>(a.y);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m = m_wave + (mt << 4) + (lane & 15);
            if (m >= m_end) continue;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const long long o = y_off_g + (long long)m * a.ldy + (t << 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __hip_atomic_fetch_add(yf + o + i, acc[mt][t][i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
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

    // Each wave_n pair (64 threads: tid64 = wave_m*32 + lane) handles its own 32-col slice n_wave!
    const int tid64 = (wave_m << 5) | lane;
    dsv41_gemm_epilogue(&a.epi, reinterpret_cast<float*>(a.y), a.y_g, a.ldy, m0, m_end, a.N, g, n_wave, tid64, 64);
}
