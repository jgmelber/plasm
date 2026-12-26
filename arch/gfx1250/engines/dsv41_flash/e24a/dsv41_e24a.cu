// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1250/engines/dsv41_flash/e24a/dsv41_e24a.cu
// DeepSeek-V4.1-Flash E2-4a TP4 Main Attention Prep/Post, CSA2 Compressor,
// Shared SwiGLU/K640-Pad, and BF16->MXFP8 Glue Kernels for gfx1250 (wave32).
//
// Compiled with ROCm Clang 24:
//   clang++ -x hip --offload-arch=gfx1250 --offload-device-only
//           --no-gpu-bundle-output -O3 -ffp-contract=off
//
// Silicon safety invariants:
//   - Every workgroup barrier uses explicit release/acquire workgroup fences
//     so a zero DS count wait precedes every s_barrier_signal.
//   - Zero scratch memory (private_segment_fixed_size == 0).
//   - Zero function calls (no s_call / s_swappc).
//   - Zero 0xFF UE8M0 scales (active blocks use unified 1e-4f amax floor ->
//     code in [105, 254], 105 + 0x00 bytes for all-zero active blocks; K-tail
//     padded columns emit neutral 127 + 0x00 bytes).
//   - GPT-J interleaved RoPE pairs (2i, 2i+1) on trailing 64 dims [448:512]
//     with -ffp-contract=off and [max_pos, 32, 2] FP32 (cos, sin) rot table.
// ============================================================================

#include <hip/hip_runtime.h>
#include "dsv41_e24a_abi.h"

#define E24A_DEV static __device__ inline __attribute__((always_inline))

E24A_DEV void wg_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

E24A_DEV float bf2f(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    return __builtin_bit_cast(float, u);
}

E24A_DEV uint16_t f2bf(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

E24A_DEV float bfr(float f) {
    return bf2f(f2bf(f));
}

E24A_DEV float load_elem(const void* base, size_t idx, uint32_t is_bf16) {
    if (is_bf16) {
        return bf2f(reinterpret_cast<const uint16_t*>(base)[idx]);
    }
    return reinterpret_cast<const float*>(base)[idx];
}

E24A_DEV float wave_shfl_xor_f32(float v, int lane, int mask) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t r = __builtin_amdgcn_ds_bpermute((lane ^ mask) << 2, u);
    return __builtin_bit_cast(float, r);
}

E24A_DEV float wave_sum_f32(float v, int lane) {
    v += wave_shfl_xor_f32(v, lane, 16);
    v += wave_shfl_xor_f32(v, lane, 8);
    v += wave_shfl_xor_f32(v, lane, 4);
    v += wave_shfl_xor_f32(v, lane, 2);
    v += wave_shfl_xor_f32(v, lane, 1);
    return v;
}

E24A_DEV float wave_max_f32(float v, int lane) {
    v = fmaxf(v, wave_shfl_xor_f32(v, lane, 16));
    v = fmaxf(v, wave_shfl_xor_f32(v, lane, 8));
    v = fmaxf(v, wave_shfl_xor_f32(v, lane, 4));
    v = fmaxf(v, wave_shfl_xor_f32(v, lane, 2));
    v = fmaxf(v, wave_shfl_xor_f32(v, lane, 1));
    return v;
}

// GPT-J interleaved RoPE on a 32-element block inside trailing [448:512]:
//   blk_idx == 14 -> pairs p = 0..15  (dims 448..479)
//   blk_idx == 15 -> pairs p = 16..31 (dims 480..511)
// All 32 lanes of the wave participate; partner is lane ^ 1.
E24A_DEV float apply_gptj_rope_block(float y, int blk_idx, int lane, const float* rot_row, bool inverse) {
    const int p = ((blk_idx - 14) << 4) + (lane >> 1);
    const float c = rot_row[(p << 1) + 0];
    const float s = rot_row[(p << 1) + 1];
    const float partner = wave_shfl_xor_f32(y, lane, 1);
    float out;
    if ((lane & 1) == 0) {
        // Even dim 2i: fwd = x[2i]*c - x[2i+1]*s, inv = x[2i]*c + x[2i+1]*s
        out = inverse ? (y * c + partner * s) : (y * c - partner * s);
    } else {
        // Odd dim 2i+1: fwd = x[2i]*s + x[2i+1]*c, inv = -x[2i]*s + x[2i+1]*c
        out = inverse ? (-partner * s + y * c) : (partner * s + y * c);
    }
    return bfr(out);
}

// 1x32 MXFP8 quantizer (E4M3FN + UE8M0, NEVER 0xFF):
//   - Unified active-block floor for all quantizers.
//       v = max(amax, 1e-4f) / 448.0f  (all-zero active block -> code 105 + 0x00)
//       e = ((bits(v) >> 23) & 0xFF) + ((bits(v) & 0x7FFFFF) != 0)
//       code = clamp(e, 1, 254)
//       inv = (code == 254) ? 2^-127 : bitcast_f32((254 - code) << 23)
//       q_j = cvt_e4m3fn(clamp(x_j * inv, -448.0f, 448.0f)) (hardware RNE)
E24A_DEV void quant_wave32_store(float val, uint8_t* dst_fp8, uint8_t* dst_sc, int lane) {
    const float amax = wave_max_f32(fabsf(val), lane);
    const float v = fmaxf(amax, DSV41_E24A_MXFP8_AMAX_FLOOR_F32) / 448.0f;
    const uint32_t bits = __builtin_bit_cast(uint32_t, v);
    int e = (int)((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    e = (e < 1) ? 1 : ((e > 254) ? 254 : e);
    const uint32_t code = (uint32_t)e;
    const uint32_t inv_bits = (code == 254u) ? 0x00400000u : ((254u - code) << 23);
    const float inv = __builtin_bit_cast(float, inv_bits);
    const float scaled = fminf(fmaxf(val * inv, -448.0f), 448.0f);
    const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(scaled, 0.0f, 0u, false);
    dst_fp8[lane] = (uint8_t)(pk & 0xFFu);
    if (lane == 0) {
        *dst_sc = (uint8_t)code;
    }
}

// Each group of eight lanes quantizes one 32-element block, four values per lane.
E24A_DEV float4 ld_f32x4(const float* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

E24A_DEV void st_f32x4(float* p, float4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

E24A_DEV uint2 ld_bf16x4_raw(const uint16_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

E24A_DEV float4 unpack_bf16x4(uint2 pk) {
    float4 r;
    r.x = __builtin_bit_cast(float, (pk.x & 0xFFFFu) << 16);
    r.y = __builtin_bit_cast(float, pk.x & 0xFFFF0000u);
    r.z = __builtin_bit_cast(float, (pk.y & 0xFFFFu) << 16);
    r.w = __builtin_bit_cast(float, pk.y & 0xFFFF0000u);
    return r;
}

E24A_DEV float dpp_xor1_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t r = __builtin_amdgcn_mov_dpp(u, 0xB1, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

E24A_DEV float dpp_xor2_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t r = __builtin_amdgcn_mov_dpp(u, 0x4E, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

E24A_DEV float dpp_xor4_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    // dpp8:[4,5,6,7,0,1,2,3] swaps halves inside each 8-lane subgroup
    constexpr unsigned sel = 4u | (5u << 3) | (6u << 6) | (7u << 9) |
                             (0u << 12) | (1u << 15) | (2u << 18) | (3u << 21);
    uint32_t r = __builtin_amdgcn_mov_dpp8(u, sel);
    return __builtin_bit_cast(float, r);
}

// Pure VALU/SALU wave32 sum (0 ds_bpermute, 0 s_wait_dscnt)
E24A_DEV float wave_sum_f32_fast(float v) {
    v += dpp_xor1_f32(v);
    v += dpp_xor2_f32(v);
    v += dpp_xor4_f32(v);
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    float s0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(u, 0));
    float s1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(u, 8));
    float s2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(u, 16));
    float s3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(u, 24));
    return (s0 + s1) + (s2 + s3);
}

// Quantize 4 consecutive elements per lane across 8-lane subgroups (4 blocks/wave = 128 elems):
// Returns packed 4 FP8 bytes in uint32_t and sets out_code to the subgroup's UE8M0 code.
E24A_DEV uint32_t quant_subgroup8_pack4(float4 y, uint32_t& out_code) {
    float m = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    m = fmaxf(m, dpp_xor1_f32(m));
    m = fmaxf(m, dpp_xor2_f32(m));
    m = fmaxf(m, dpp_xor4_f32(m));
    const float a = fmaxf(m, DSV41_E24A_MXFP8_AMAX_FLOOR_F32);
    const uint32_t bits = __builtin_bit_cast(uint32_t, a);
    // Exact ceil(log2(a / 448.0f)) + 127: 448 = 1.75 * 2^8, mant(1.75) = 0x600000
    // For finite a >= 1e-4f, ((bits + 0x1fffff) >> 23) - 8 equals (bits - 0x03e00001) >> 23.
    const uint32_t code = (bits >= 0x7F800000u) ? 254u : ((bits - 0x03E00001u) >> 23);
    const uint32_t inv_bits = (code == 254u) ? 0x00400000u : ((254u - code) << 23);
    const float inv = __builtin_bit_cast(float, inv_bits);

    const float s0 = fminf(fmaxf(y.x * inv, -448.0f), 448.0f);
    const float s1 = fminf(fmaxf(y.y * inv, -448.0f), 448.0f);
    const float s2 = fminf(fmaxf(y.z * inv, -448.0f), 448.0f);
    const float s3 = fminf(fmaxf(y.w * inv, -448.0f), 448.0f);

    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(s0, s1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(s2, s3, pk, true);
    out_code = code;
    return pk;
}

E24A_DEV void store_wave4_mxfp8(
    float4 y,
    uint32_t* __restrict__ dst_fp8_u32,
    uint32_t* __restrict__ dst_sc_u32,
    int lane
) {
    uint32_t code;
    const uint32_t pk = quant_subgroup8_pack4(y, code);
    dst_fp8_u32[lane] = pk;
    const uint32_t c0 = __builtin_amdgcn_readlane(code, 0);
    const uint32_t c1 = __builtin_amdgcn_readlane(code, 8);
    const uint32_t c2 = __builtin_amdgcn_readlane(code, 16);
    const uint32_t c3 = __builtin_amdgcn_readlane(code, 24);
    if (lane == 0) {
        *dst_sc_u32 = (c0 & 0xFFu) | ((c1 & 0xFFu) << 8) | ((c2 & 0xFFu) << 16) | ((c3 & 0xFFu) << 24);
    }
}

// In-register GPT-J RoPE on 2 consecutive (even, odd) pairs held by a single lane.
E24A_DEV float4 apply_gptj_rope_2pairs(float4 y, float4 cs) {
    float4 r;
    r.x = bfr(y.x * cs.x - y.y * cs.y);
    r.y = bfr(y.x * cs.y + y.y * cs.x);
    r.z = bfr(y.z * cs.z - y.w * cs.w);
    r.w = bfr(y.z * cs.w + y.w * cs.z);
    return r;
}

// Clamped SwiGLU uses one expf(-|gc|) and a reciprocal of 1 + expf(-|gc|).
E24A_DEV float swiglu_elem_fast(float g, float u, float lim) {
    const float gc = fminf(g, lim);
    const float uc = fminf(fmaxf(u, -lim), lim);
    const float a = fabsf(gc);
    const float e = expf(-a);
    const float d = 1.0f + e;
    const float num = (gc >= 0.0f) ? 1.0f : e;
    // Refine the reciprocal once for d in [1, 2].
    const float r0 = __builtin_amdgcn_rcpf(d);
    const float q0 = num * r0;
    const float sig = fmaf(fmaf(-d, q0, num), r0, q0);
    return bfr((gc * sig) * uc);
}

E24A_DEV float4 swiglu_vec4(float4 g, float4 u, float lim) {
    float4 r;
    r.x = swiglu_elem_fast(g.x, u.x, lim);
    r.y = swiglu_elem_fast(g.y, u.y, lim);
    r.z = swiglu_elem_fast(g.z, u.z, lim);
    r.w = swiglu_elem_fast(g.w, u.w, lim);
    return r;
}

// ============================================================================
// 1. k_dsv41_dual_qkv_prep
//    grid_x = 2 * M, block_x = 128 (4 waves x 32 lanes)
//    wg < M  : q_norm(wqkv_a[m, 0:1280]) -> BF16 -> 1x32 MXFP8 -> qr_x, qr_xs
//    wg >= M : kv_norm(wqkv_a[m, 1280:1792]) -> BF16 -> fwd RoPE[448:512]
//              -> BF16 -> 1x32 MXFP8 -> SWA pool scatter at phys_row
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void k_dsv41_dual_qkv_prep(Dsv41DualQkvPrepArgs a) {
    __shared__ float sm[4];
    const uint32_t wg = blockIdx.x;
    if (wg >= (a.M << 1)) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t ld_in = a.ld_in ? a.ld_in : DSV41_E24A_QKV_A_DIM;
    const bool zero_src = ((a.flags & DSV41_E24A_FLAG_ZERO_SRC) != 0u) && (a.in_bf16 == 0u);

    if (wg < a.M) {
        // Branch A: q_lora [0:1280] = 10 wave-groups of 128 elems
        // Wave w owns groups: g0 = w, g1 = w + 4, and (if w < 2) g2 = w + 8
        const uint32_t m = wg;
        const size_t row_off = (size_t)m * ld_in;
        const uint32_t g0 = (uint32_t)wave;
        const uint32_t g1 = (uint32_t)wave + 4u;
        const uint32_t g2 = (uint32_t)wave + 8u;
        const uint32_t idx0 = (g0 << 5) + (uint32_t)lane;
        const uint32_t idx1 = (g1 << 5) + (uint32_t)lane;
        const uint32_t idx2 = (g2 << 5) + (uint32_t)lane;

        float4 x0, x1, x2;
        float* in_f32 = const_cast<float*>(reinterpret_cast<const float*>(a.wqkv_a_out) + row_off);
        if (a.in_bf16 == 0u) {
            x0 = ld_f32x4(in_f32 + (idx0 << 2));
            x1 = ld_f32x4(in_f32 + (idx1 << 2));
            if (wave < 2) x2 = ld_f32x4(in_f32 + (idx2 << 2));
        } else {
            const uint16_t* __restrict__ in_bf16 = reinterpret_cast<const uint16_t*>(a.wqkv_a_out) + row_off;
            const uint2 p0 = ld_bf16x4_raw(in_bf16 + (idx0 << 2));
            const uint2 p1 = ld_bf16x4_raw(in_bf16 + (idx1 << 2));
            uint2 p2 = {0u, 0u};
            if (wave < 2) p2 = ld_bf16x4_raw(in_bf16 + (idx2 << 2));
            x0 = unpack_bf16x4(p0);
            x1 = unpack_bf16x4(p1);
            if (wave < 2) x2 = unpack_bf16x4(p2);
        }

        // Consume the input values before clearing the source.
        float local_sq = (x0.x * x0.x + x0.y * x0.y) + (x0.z * x0.z + x0.w * x0.w);
        local_sq += (x1.x * x1.x + x1.y * x1.y) + (x1.z * x1.z + x1.w * x1.w);
        if (wave < 2) {
            local_sq += (x2.x * x2.x + x2.y * x2.y) + (x2.z * x2.z + x2.w * x2.w);
        }

        if (zero_src) {
            const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            st_f32x4(in_f32 + (idx0 << 2), z4);
            st_f32x4(in_f32 + (idx1 << 2), z4);
            if (wave < 2) st_f32x4(in_f32 + (idx2 << 2), z4);
        }

        const float w_sq = wave_sum_f32_fast(local_sq);
        if (lane == 0) sm[wave] = w_sq;
        wg_barrier();

        // Issue q_norm_w loads right after barrier to overlap with inv_rms sqrt+div,
        // without keeping weights live across the barrier.
        const uint16_t* __restrict__ qw_bf = a.q_norm_w;
        const uint2 wp0 = ld_bf16x4_raw(qw_bf + (idx0 << 2));
        const uint2 wp1 = ld_bf16x4_raw(qw_bf + (idx1 << 2));
        uint2 wp2 = {0u, 0u};
        if (wave < 2) wp2 = ld_bf16x4_raw(qw_bf + (idx2 << 2));

        const float tot_sq = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        const float inv_rms = 1.0f / sqrtf(tot_sq * (1.0f / 1280.0f) + DSV41_E24A_RMS_EPS_F32);

        uint32_t* __restrict__ dst_x  = reinterpret_cast<uint32_t*>(a.qr_x  + (size_t)m * 1280u);
        uint32_t* __restrict__ dst_xs = reinterpret_cast<uint32_t*>(a.qr_xs + (size_t)m * 40u);

        {
            const float4 w0 = unpack_bf16x4(wp0);
            float4 y0;
            y0.x = bfr((x0.x * inv_rms) * w0.x);
            y0.y = bfr((x0.y * inv_rms) * w0.y);
            y0.z = bfr((x0.z * inv_rms) * w0.z);
            y0.w = bfr((x0.w * inv_rms) * w0.w);
            store_wave4_mxfp8(y0, dst_x + (g0 << 5), dst_xs + g0, lane);
        }
        {
            const float4 w1 = unpack_bf16x4(wp1);
            float4 y1;
            y1.x = bfr((x1.x * inv_rms) * w1.x);
            y1.y = bfr((x1.y * inv_rms) * w1.y);
            y1.z = bfr((x1.z * inv_rms) * w1.z);
            y1.w = bfr((x1.w * inv_rms) * w1.w);
            store_wave4_mxfp8(y1, dst_x + (g1 << 5), dst_xs + g1, lane);
        }
        if (wave < 2) {
            const float4 w2 = unpack_bf16x4(wp2);
            float4 y2;
            y2.x = bfr((x2.x * inv_rms) * w2.x);
            y2.y = bfr((x2.y * inv_rms) * w2.y);
            y2.z = bfr((x2.z * inv_rms) * w2.z);
            y2.w = bfr((x2.w * inv_rms) * w2.w);
            store_wave4_mxfp8(y2, dst_x + (g2 << 5), dst_xs + g2, lane);
        }
    } else {
        // Four waves each cover 128 elements of kv_pre[1280:1792].
        const uint32_t m = wg - a.M;
        const size_t row_off = (size_t)m * ld_in + 1280u;

        // Read the position and physical row before storing the output.
        const uint32_t* __restrict__ pos_p = a.pos;
        const uint32_t* __restrict__ pids_p = a.swa_pids;
        const uint32_t pos_m = pos_p[m];
        const uint32_t phys_row = (a.flags & DSV41_E24A_FLAG_DIRECT_PHYS_ROW)
                                      ? pids_p[m]
                                      : (pids_p[pos_m >> 4] * 16u + (pos_m & 15u));

        float4 xv;
        float* in_f32 = const_cast<float*>(reinterpret_cast<const float*>(a.wqkv_a_out) + row_off);
        if (a.in_bf16 == 0u) {
            xv = ld_f32x4(in_f32 + (tid << 2));
        } else {
            const uint16_t* __restrict__ in_bf16 = reinterpret_cast<const uint16_t*>(a.wqkv_a_out) + row_off;
            xv = unpack_bf16x4(ld_bf16x4_raw(in_bf16 + (tid << 2)));
        }

        // Overlap the kv_norm_w load with the RMS reduction and barrier.
        const uint2 wp = ld_bf16x4_raw(a.kv_norm_w + (tid << 2));

        // Consume the input values before clearing the source.
        const float local_sq = (xv.x * xv.x + xv.y * xv.y) + (xv.z * xv.z + xv.w * xv.w);
        if (zero_src) {
            const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            st_f32x4(in_f32 + (tid << 2), z4);
        }
        const float w_sq = wave_sum_f32_fast(local_sq);
        if (lane == 0) sm[wave] = w_sq;
        wg_barrier();

        const float tot_sq = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        const float inv_rms = 1.0f / sqrtf(tot_sq * (1.0f / 512.0f) + DSV41_E24A_RMS_EPS_F32);

        const float4 w = unpack_bf16x4(wp);
        float4 y;
        y.x = bfr((xv.x * inv_rms) * w.x);
        y.y = bfr((xv.y * inv_rms) * w.y);
        y.z = bfr((xv.z * inv_rms) * w.z);
        y.w = bfr((xv.w * inv_rms) * w.w);

        // Only wave 3 lanes 16..31 cover trailing RoPE dims [448:512]
        if (wave == 3) {
            const float* __restrict__ rot_row = a.rot + (size_t)pos_m * 64u;
            if (lane >= 16) {
                const float4 cs = ld_f32x4(rot_row + ((lane - 16) << 2));
                y = apply_gptj_rope_2pairs(y, cs);
            }
        }

        uint32_t* __restrict__ dst_kv =
            reinterpret_cast<uint32_t*>(a.swa_kv_ptr + (size_t)phys_row * 512u) + (wave << 5);
        uint32_t* __restrict__ dst_sc =
            reinterpret_cast<uint32_t*>(a.swa_kv_sc_ptr + (size_t)phys_row * 16u) + wave;

        store_wave4_mxfp8(y, dst_kv, dst_sc, lane);
    }
}

// ============================================================================
// 2. k_dsv41_q_rope_pack
//    grid_x = M * H (H=16 for TP4), block_x = 128 (4 waves x 32 lanes)
//    Reads wq_b [M, H, 512] -> fwd RoPE [448:512] -> BF16 -> 1x32 MXFP8
//    Zero LDS, zero barriers.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void k_dsv41_q_rope_pack(Dsv41QRopePackArgs a) {
    const uint32_t H = a.H ? a.H : DSV41_E24A_TP4_HEADS;
    const uint32_t wg = blockIdx.x;
    if (wg >= a.M * H) return;

    const uint32_t m = wg / H;
    const uint32_t h = wg - m * H;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    const uint32_t ld_in_m = a.ld_in_m ? a.ld_in_m : (H * 512u);
    const size_t in_base = (size_t)m * ld_in_m + (size_t)h * 512u;
    const uint32_t pos_m = a.pos[m];
    const float* rot_row = a.rot + (size_t)pos_m * 64u;

    const size_t out_row = (size_t)m * H + h;
    uint8_t* dst_q  = a.q_ptr    + out_row * 512u;
    uint8_t* dst_sc = a.q_sc_ptr + out_row * 16u;
    const bool zero_src = ((a.flags & DSV41_E24A_FLAG_ZERO_SRC) != 0u) && (a.in_bf16 == 0u);
    float* q_in_f32 = const_cast<float*>(reinterpret_cast<const float*>(a.q_in));

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = wave + (k << 2);
        const uint32_t d = (uint32_t)(b << 5) + (uint32_t)lane;
        float y = load_elem(a.q_in, in_base + d, a.in_bf16);
        if (!a.in_bf16) y = bfr(y);
        if (b >= 14) {
            y = apply_gptj_rope_block(y, b, lane, rot_row, false);
        }
        quant_wave32_store(y, dst_q + (b << 5), dst_sc + b, lane);
        if (zero_src) {
            q_in_f32[in_base + d] = 0.0f;
        }
    }
}

// ============================================================================
// 3. k_dsv41_csa2_compress
//    grid_x = n_emit + n_tails, block_x = 128 (4 waves x 32 lanes)
//    wg < n_emit  : Ratio-2 softmax pool or Ratio-1 -> RMSNorm ->
//                   writes BOTH pre-RoPE latent_bf16[wg, 512] AND
//                   post-YaRN-RoPE MXFP8 comp_kv_ptr[phys_row, 512] + sc
//    wg >= n_emit : odd-tail save (v_in[src], g_in[src]) -> prev_v_out/g_out
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void k_dsv41_csa2_compress(Dsv41Csa2CompressArgs a) {
    __shared__ float sm[4];
    const uint32_t wg = blockIdx.x;
    if (wg >= a.n_emit + a.n_tails) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    if (wg >= a.n_emit) {
        // Optional odd-tail save (never zero-pad flush!)
        const Dsv41Csa2Tail tl = a.tail_table[wg - a.n_emit];
        const size_t src_base = (size_t)tl.src_idx * 512u;
        const size_t dst_base = (size_t)tl.dst_slot * 512u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t d = (uint32_t)((wave + (k << 2)) << 5) + (uint32_t)lane;
            a.prev_v_out[dst_base + d] = load_elem(a.v_in, src_base + d, a.v_in_bf16);
            a.prev_g_out[dst_base + d] = load_elem(a.g_in, src_base + d, a.g_in_bf16);
        }
        return;
    }

    const Dsv41Csa2Emit em = a.emit_table[wg];
    float pv[4];
    float local_sq = 0.0f;

    if (a.ratio == 2u) {
        const bool from_prev = (em.idx0 < 0);
        const size_t base0 = from_prev ? ((size_t)(-em.idx0 - 1) * 512u) : ((size_t)em.idx0 * 512u);
        const size_t base1 = (size_t)em.idx1 * 512u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t d = (uint32_t)((wave + (k << 2)) << 5) + (uint32_t)lane;
            float v0, g0;
            if (from_prev) {
                v0 = a.prev_v_in[base0 + d];
                g0 = a.prev_g_in[base0 + d];
            } else {
                v0 = load_elem(a.v_in, base0 + d, a.v_in_bf16);
                g0 = load_elem(a.g_in, base0 + d, a.g_in_bf16);
            }
            const float v1 = load_elem(a.v_in, base1 + d, a.v_in_bf16);
            const float g1 = load_elem(a.g_in, base1 + d, a.g_in_bf16);
            const float mx = fmaxf(g0, g1);
            const float e0 = expf(g0 - mx);
            const float e1 = expf(g1 - mx);
            const float pooled = bfr((v0 * e0 + v1 * e1) / (e0 + e1));
            pv[k] = pooled;
            local_sq += pooled * pooled;
        }
    } else {
        const size_t base0 = (size_t)em.idx0 * 512u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t d = (uint32_t)((wave + (k << 2)) << 5) + (uint32_t)lane;
            float v0 = load_elem(a.v_in, base0 + d, a.v_in_bf16);
            if (!a.v_in_bf16) v0 = bfr(v0);
            pv[k] = v0;
            local_sq += v0 * v0;
        }
    }

    const float w_sq = wave_sum_f32(local_sq, lane);
    if (lane == 0) sm[wave] = w_sq;
    wg_barrier();

    const float tot_sq = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    const float inv_rms = 1.0f / sqrtf(tot_sq * (1.0f / 512.0f) + DSV41_E24A_RMS_EPS_F32);

    uint16_t* lat_dst = a.latent_bf16 + (size_t)wg * 512u;
    const float* rot_row = a.rot + (size_t)em.cpos * 64u;
    uint8_t* kv_dst = a.comp_kv_ptr    + (size_t)em.phys_row * 512u;
    uint8_t* sc_dst = a.comp_kv_sc_ptr + (size_t)em.phys_row * 16u;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = wave + (k << 2);
        const uint32_t d = (uint32_t)(b << 5) + (uint32_t)lane;
        const float w = bf2f(a.comp_norm_w[d]);
        const uint16_t h = f2bf((pv[k] * inv_rms) * w);
        lat_dst[d] = h;  // Pre-RoPE normalized BF16 latent (for Index K projection)
        float y = bf2f(h);
        if (b >= 14) {
            y = apply_gptj_rope_block(y, b, lane, rot_row, false);
        }
        quant_wave32_store(y, kv_dst + (b << 5), sc_dst + b, lane);
    }
}

// ============================================================================
// 4. k_dsv41_inv_rope_pack
//    grid_x = M * H (H=16 for TP4), block_x = 128 (4 waves x 32 lanes)
//    Reads attn_out [M, 16, 512] BF16 -> inverse GPT-J RoPE [448:512] -> BF16
//    -> 1x32 MXFP8 token-major wo_a_x [M, 2, 4096] + wo_a_xs [M, 2, 128].
//    Zero LDS, zero barriers.
// ============================================================================
// Each lane owns a quartet. Only the last 16 lanes of wave 3 rotate pairs.
// Keep both BF16 rounding points and disable contraction for the rotation.
struct InvQuartet { float x[4]; };

E24A_DEV InvQuartet inv_unpack(const Dsv41InvRopePackArgs& a, uint32_t m,
                              uint32_t h, uint32_t heads, uint32_t t) {
    InvQuartet v;
    const size_t off = size_t(m) * (a.ld_in_m ? a.ld_in_m : heads * 512u) + h * 512u + t * 4u;
    if (a.in_f32) {
        __builtin_memcpy(v.x, static_cast<const float*>(a.attn_out) + off, 16);
#pragma unroll
        for (int i = 0; i < 4; i++) v.x[i] = bfr(v.x[i]);
    } else {
        uint16_t raw[4];
        __builtin_memcpy(raw, static_cast<const uint16_t*>(a.attn_out) + off, 8);
#pragma unroll
        for (int i = 0; i < 4; i++) v.x[i] = bf2f(raw[i]);
    }
    if (t >= 112u) {
        const float* p = a.rot + size_t(a.pos[m]) * 64 + (t - 112u) * 4;
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            float x = v.x[i], y = v.x[i + 1], c = p[i], s = p[i + 1];
            v.x[i] = bfr(x * c + y * s);
            v.x[i + 1] = bfr(-x * s + y * c);
        }
    }
    return v;
}

E24A_DEV uint32_t inv_pack4(InvQuartet v, uint32_t code) {
    float inv = __builtin_bit_cast(float, (254u - code) << 23);
#pragma unroll
    for (int i = 0; i < 4; i++) v.x[i] *= inv;
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(v.x[0], v.x[1], 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(v.x[2], v.x[3], lo, true);
}

E24A_DEV void inv_output(const Dsv41InvRopePackArgs& a, uint32_t m, uint32_t h, uint32_t t,
                         InvQuartet v, float hi) {
    // 448 = 1.75 * 2^8. Carry only above 1.75 and keep the active scale floor at 105.
    uint32_t e = (__builtin_bit_cast(uint32_t, hi) + 0x1fffffu) >> 23;
    uint32_t code = (e < 113u ? 113u : e) - 8u;
    size_t q = size_t(m) * 8192 + h * 512 + t * 4;
    uint32_t packed = inv_pack4(v, code);
    __builtin_memcpy(a.wo_a_x + q, &packed, 4);
    if ((t & 7) == 0) a.wo_a_xs[q / 32] = uint8_t(code);
}

template<int I> E24A_DEV float inv_pair_max(float x) {
    uint32_t v = __builtin_amdgcn_mov_dpp(__builtin_bit_cast(uint32_t, x), 0x160 + I, 15, 15, false);
    return fmaxf(x, __builtin_bit_cast(float, v));
}

extern "C" __global__ __launch_bounds__(128)
void k_dsv41_inv_rope_pack(Dsv41InvRopePackArgs a) {
    uint32_t heads = a.H ? a.H : 16, idx = blockIdx.x;
    if (idx >= a.M * heads) return;
    uint32_t m = idx >> 4, h = idx & 15u, t = threadIdx.x;
    if (heads != 16) {
        m = idx / heads;
        h = idx - m * heads;
    }
    InvQuartet v = inv_unpack(a, m, h, heads, t);
    float hi = fmaxf(fmaxf(fabsf(v.x[0]), fabsf(v.x[1])), fmaxf(fabsf(v.x[2]), fabsf(v.x[3])));
    hi = inv_pair_max<4>(inv_pair_max<2>(inv_pair_max<1>(hi)));
    inv_output(a, m, h, t, v, hi);
}

// ============================================================================
// 5. k_dsv41_shared_swiglu_pad
//    grid_x = M, block_x = 128 (4 waves x 32 lanes)
//    Reads shared_gate_up [M, 1152] ([gate(576), up(576)]) ->
//    clamped SwiGLU (gc = min(g, lim), uc = clamp(u, -lim, lim)) -> BF16 ->
//    1x32 MXFP8 on [0:576] (18 blocks) + neutral pad [576:640]=0x00, sc[18..19]=127.
//    Zero LDS, zero barriers.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void k_dsv41_shared_swiglu_pad(Dsv41SharedSwigluPadArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t ld_in = a.ld_in ? a.ld_in : 1152u;
    const uint32_t up_off = a.up_offset ? a.up_offset : 576u;
    const float lim = (a.swiglu_limit > 0.0f) ? a.swiglu_limit : DSV41_E24A_SWIGLU_LIMIT_F32;
    const size_t row_in = (size_t)m * ld_in;

    uint32_t* __restrict__ dst_fp8 = reinterpret_cast<uint32_t*>(a.out_fp8 + (size_t)m * 640u);
    uint32_t* __restrict__ dst_sc  = reinterpret_cast<uint32_t*>(a.out_sc  + (size_t)m * 20u);

    if (a.in_bf16 == 0u) {
        const bool zero_src = (a.flags & DSV41_E24A_FLAG_ZERO_SRC) != 0u;
        float* g_f32 = const_cast<float*>(reinterpret_cast<const float*>(a.in_ptr) + row_in);
        float* u_f32 = a.up_ptr
                           ? const_cast<float*>(reinterpret_cast<const float*>(a.up_ptr) + row_in)
                           : (g_f32 + up_off);

        // Pass 0: all 4 waves cover cols [0..511] (16 active blocks = 4 blocks/wave)
        const float4 gv = ld_f32x4(g_f32 + (tid << 2));
        const float4 uv = ld_f32x4(u_f32 + (tid << 2));
        const float4 y = swiglu_vec4(gv, uv, lim);
        store_wave4_mxfp8(y, dst_fp8 + (wave << 5), dst_sc + wave, lane);
        if (zero_src) {
            const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            st_f32x4(g_f32 + (tid << 2), z4);
            st_f32x4(u_f32 + (tid << 2), z4);
        }

        // Pass 1: wave 0 handles blocks 16..17 (lanes 0..15) + pad blocks 18..19 (lanes 16..31)
        if (wave == 0) {
            uint32_t pk = 0u;
            uint32_t code = DSV41_E24A_E8M0_ZERO_CODE;
            if (lane < 16) {
                const uint32_t c_off = (128u + (uint32_t)lane) << 2;
                const float4 gv1 = ld_f32x4(g_f32 + c_off);
                const float4 uv1 = ld_f32x4(u_f32 + c_off);
                const float4 y1 = swiglu_vec4(gv1, uv1, lim);
                pk = quant_subgroup8_pack4(y1, code);
                if (zero_src) {
                    const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
                    st_f32x4(g_f32 + c_off, z4);
                    st_f32x4(u_f32 + c_off, z4);
                }
            }
            dst_fp8[128u + (uint32_t)lane] = pk;
            const uint32_t c0 = __builtin_amdgcn_readlane(code, 0);
            const uint32_t c1 = __builtin_amdgcn_readlane(code, 8);
            if (lane == 0) {
                dst_sc[4] = (c0 & 0xFFu) | ((c1 & 0xFFu) << 8) |
                            (DSV41_E24A_E8M0_ZERO_CODE << 16) | (DSV41_E24A_E8M0_ZERO_CODE << 24);
            }
        }
    } else {
        const uint16_t* __restrict__ g_bf = reinterpret_cast<const uint16_t*>(a.in_ptr) + row_in;
        const uint16_t* __restrict__ u_bf = a.up_ptr
                                                ? (reinterpret_cast<const uint16_t*>(a.up_ptr) + row_in)
                                                : (g_bf + up_off);

        // Pass 0: all 4 waves cover cols [0..511]
        const float4 gv = unpack_bf16x4(ld_bf16x4_raw(g_bf + (tid << 2)));
        const float4 uv = unpack_bf16x4(ld_bf16x4_raw(u_bf + (tid << 2)));
        const float4 y = swiglu_vec4(gv, uv, lim);
        store_wave4_mxfp8(y, dst_fp8 + (wave << 5), dst_sc + wave, lane);

        // Pass 1: wave 0 handles blocks 16..17 + pad 18..19
        if (wave == 0) {
            uint32_t pk = 0u;
            uint32_t code = DSV41_E24A_E8M0_ZERO_CODE;
            if (lane < 16) {
                const uint32_t c_off = (128u + (uint32_t)lane) << 2;
                const float4 gv1 = unpack_bf16x4(ld_bf16x4_raw(g_bf + c_off));
                const float4 uv1 = unpack_bf16x4(ld_bf16x4_raw(u_bf + c_off));
                const float4 y1 = swiglu_vec4(gv1, uv1, lim);
                pk = quant_subgroup8_pack4(y1, code);
            }
            dst_fp8[128u + (uint32_t)lane] = pk;
            const uint32_t c0 = __builtin_amdgcn_readlane(code, 0);
            const uint32_t c1 = __builtin_amdgcn_readlane(code, 8);
            if (lane == 0) {
                dst_sc[4] = (c0 & 0xFFu) | ((c1 & 0xFFu) << 8) |
                            (DSV41_E24A_E8M0_ZERO_CODE << 16) | (DSV41_E24A_E8M0_ZERO_CODE << 24);
            }
        }
    }
}

// ============================================================================
// 6. k_dsv41_bf16_to_mxfp8
//    grid_x = M * ((Kp + 127) / 128), block_x = 128 (4 waves x 32 lanes)
//    Generic 1x32 MXFP8 quantizer for any K % 32 == 0 row-major BF16/F32 tensor
//    (e.g. wo_a [M, 2048] -> wo_b [M, 2048] E4M3 + [M, 64] E8M0) with optional
//    K -> Kp neutral-127 padding (0x00 data, 127 scale).
//    Zero LDS, zero barriers.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void k_dsv41_bf16_to_mxfp8(Dsv41Bf16ToMxfp8Args a) {
    const uint32_t Kp = a.Kp ? a.Kp : a.K;
    const uint32_t n_tiles = (Kp + 127u) >> 7;
    const uint32_t wg = blockIdx.x;
    if (wg >= a.M * n_tiles) return;

    const uint32_t m = wg / n_tiles;
    const uint32_t tile = wg - m * n_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    const uint32_t b = (tile << 2) + (uint32_t)wave;
    const uint32_t nb_pad = Kp >> 5;
    if (b >= nb_pad) return;

    const uint32_t ld_in  = a.ld_in  ? a.ld_in  : a.K;
    const uint32_t ld_out = a.ld_out ? a.ld_out : Kp;
    const uint32_t ld_sc  = a.ld_sc  ? a.ld_sc  : nb_pad;

    uint8_t* dst_fp8 = a.out_fp8 + (size_t)m * ld_out + ((size_t)b << 5);
    uint8_t* dst_sc  = a.out_sc  + (size_t)m * ld_sc  + b;

    const uint32_t nb_act = a.K >> 5;
    if (b < nb_act) {
        const bool zero_src = ((a.flags & DSV41_E24A_FLAG_ZERO_SRC) != 0u) && (a.in_bf16 == 0u);
        const size_t idx = (size_t)m * ld_in + ((size_t)b << 5) + (uint32_t)lane;
        float v = load_elem(a.in_ptr, idx, a.in_bf16);
        if (!a.in_bf16 && (a.flags & DSV41_E24A_FLAG_ROUND_BF16)) {
            v = bfr(v);
        }
        quant_wave32_store(v, dst_fp8, dst_sc, lane);
        if (zero_src) {
            const_cast<float*>(reinterpret_cast<const float*>(a.in_ptr))[idx] = 0.0f;
        }
    } else {
        dst_fp8[lane] = 0u;
        if (lane == 0) *dst_sc = 127u;
    }
}
