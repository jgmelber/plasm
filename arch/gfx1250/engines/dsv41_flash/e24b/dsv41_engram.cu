// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1250/engines/dsv41_flash/e24b/dsv41_engram.cu
// DeepSeek-V4.1-Flash E2-4b Engram GPU Kernels for gfx1250 (wave32)
//
// Kernels:
//   1. k_dsv41_engram_gather (grid_x = M * 24, block_x = 64, LDS = 0 B)
//        Single-copy host-pinned UVA (or VRAM) gather of 256B E4M3 + 8B UE8M0
//        per (token m, col c). Dead/OOB row_id (< 0 or >= total_rows) emits
//        0x00 data + 127 neutral scale without dereferencing the table.
//   2. k_dsv41_engram_gate   (grid_x = M * 4, block_x = 256, LDS = 96 B)
//        Fused RMS-normalized dot product + signed-sqrt sigmoid gate + residual
//        update across 5120 dims (20 elems/thread in registers, wave DPP
//        row_xmask + ds_bpermute(lane^16) + 8-wave 96B LDS reduction).
//        Safe for BOTH in-place (s_out == s_in) and out-of-place.
//
// Compiled with ROCm Clang 24:
//   clang++ -x hip --offload-arch=gfx1250 --offload-device-only
//           --no-gpu-bundle-output -O3 -ffp-contract=off
//
// Silicon safety invariants:
//   - Explicit workgroup release/acquire fences around __builtin_amdgcn_s_barrier()
//     so s_wait_dscnt 0 precedes every s_barrier_signal.
//   - Zero scratch memory (private_segment_fixed_size == 0).
//   - Zero function calls (no s_call / s_swappc).
//   - 64-bit byte addressing for ~92 GiB Engram table (> 4 GiB!).
//   - Zero 0xFF UE8M0 scales.
// ============================================================================

#include <hip/hip_runtime.h>
#include "dsv41_engram_abi.h"

#define E24B_DEV static __device__ inline __attribute__((always_inline))

E24B_DEV void wg_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

E24B_DEV float bf2f(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    return __builtin_bit_cast(float, u);
}

E24B_DEV uint16_t f2bf(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)(u >> 16);
}

template <int DPP_CTRL>
E24B_DEV float dpp_xor_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t r = __builtin_amdgcn_mov_dpp(u, DPP_CTRL, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

// Wave32 all-reduce sum using DPP row_xmask (within 16-lane row) +
// ds_bpermute(lane ^ 16) across the two 16-lane halves.
E24B_DEV float wave_sum_f32_dpp(float v, int lane) {
    // LLVM AMDGPU DPP16 row_xmask:1,2,4,8 (0x160 | mask)
    v += dpp_xor_f32<0x161>(v); // row_xmask:1 (lane ^ 1)
    v += dpp_xor_f32<0x162>(v); // row_xmask:2 (lane ^ 2)
    v += dpp_xor_f32<0x164>(v); // row_xmask:4 (lane ^ 4)
    v += dpp_xor_f32<0x168>(v); // row_xmask:8 (lane ^ 8)
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t partner = __builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, u);
    v += __builtin_bit_cast(float, partner);
    return v;
}

// ============================================================================
// 1. k_dsv41_engram_gather
//    grid_x = M * 24, block_x = 64 (2 waves x 32 lanes)
//    wg = m * 24 + col; gathers table_w[row_id, 0..255] -> out_x[m, col*256..+255]
//    and table_s[row_id, 0..7] -> out_xs[m, col*8..+7].
//    Dead/OOB row_id (< 0 or >= total_rows) emits 0x00 data + 127 neutral scale.
//    Zero LDS, zero barriers.
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void k_dsv41_engram_gather(Dsv41EngramGatherArgs a) {
    const uint32_t wg = blockIdx.x;
    const uint32_t total_wgs = a.M * DSV41_ENGRAM_N_COLS;
    if (wg >= total_wgs) return;

    const uint32_t tid = threadIdx.x; // 0..63
    const int64_t row_id = (a.flags & DSV41_ENGRAM_FLAG_ROW_IDS_I64)
        ? reinterpret_cast<const int64_t*>(a.row_ids)[wg]
        : (int64_t)reinterpret_cast<const int32_t*>(a.row_ids)[wg];

    const bool valid = (row_id >= 0) && ((uint64_t)row_id < a.total_rows);

    // 64 lanes x 4 bytes = 256 bytes (coalesced 2 x 128B transactions)
    uint32_t wval = 0U;
    if (valid) {
        const uint32_t* src_w32 = reinterpret_cast<const uint32_t*>(
            a.table_w + ((uint64_t)row_id << 8));
        wval = src_w32[tid];
    }
    uint32_t* dst_w32 = reinterpret_cast<uint32_t*>(a.out_x + ((size_t)wg << 8));
    dst_w32[tid] = wval;

    // Lanes 0..7 copy 8 UE8M0 scale bytes; neutralize any unexpected 0xFF -> 127
    if (tid < DSV41_ENGRAM_HEAD_SCALES) {
        uint8_t sval = (uint8_t)DSV41_ENGRAM_E8M0_NEUTRAL;
        if (valid) {
            const uint8_t raw_s = a.table_s[((uint64_t)row_id << 3) + tid];
            sval = (raw_s == (uint8_t)DSV41_ENGRAM_E8M0_NAN)
                       ? (uint8_t)DSV41_ENGRAM_E8M0_NEUTRAL
                       : raw_s;
        }
        a.out_xs[((size_t)wg << 3) + tid] = sval;
    }
}

// ============================================================================
// 2. k_dsv41_engram_gate
//    grid_x = M * 4, block_x = 256 (8 waves x 32 lanes), LDS = 96 B (3 * 8 * 4B)
//    wg = m * 4 + k (token m, HC branch k in 0..3).
//    Each thread holds 20 elements h[i] (d = tid + 256*i, i = 0..19) in VGPRs,
//    reduces sum_h2, sum_k2, sum_hgk across 256 threads via DPP row_xmask +
//    ds_bpermute(lane^16) + 96B LDS, computes signed-sqrt sigmoid gate, and
//    writes s_out[m, k, d] = bf16(h[i] + gate * val[m, d]).
//    Safe for BOTH in-place (s_out == s_in) and out-of-place.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void k_dsv41_engram_gate(Dsv41EngramGateArgs a) {
    __shared__ float sm[3][8];

    const uint32_t wg = blockIdx.x;
    if (wg >= (a.M << 2)) return;

    const uint32_t m = wg >> 2;
    const uint32_t k = wg & 3U;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    const size_t s_base = (size_t)wg * DSV41_ENGRAM_HIDDEN;
    const uint16_t* src_row = a.s_in  + s_base;
    uint16_t*       dst_row = a.s_out + s_base;

    // WG-uniform token_mask check: masked/image tokens pass through untouched
    const uint32_t active = (a.token_mask == nullptr) ? 1U : (uint32_t)(a.token_mask[m] != 0U);
    if (!active) {
        if (a.s_out != a.s_in) {
#pragma unroll
            for (int i = 0; i < 20; ++i) {
                const uint32_t d = (uint32_t)tid + (uint32_t)(i << 8);
                dst_row[d] = src_row[d];
            }
        }
        return;
    }

    const size_t kv_base  = (size_t)m * DSV41_ENGRAM_WKV_OUT;
    const size_t key_base = kv_base + (size_t)k * DSV41_ENGRAM_HIDDEN;
    const size_t val_base = kv_base + (size_t)DSV41_ENGRAM_HC_MULT * DSV41_ENGRAM_HIDDEN;
    const float* gw_row   = a.gw + (size_t)k * DSV41_ENGRAM_HIDDEN;

    float h[20];
    float local_h2  = 0.0f;
    float local_k2  = 0.0f;
    float local_hgk = 0.0f;

    if (a.kv_is_f32) {
        const float* key_f32 = reinterpret_cast<const float*>(a.kv) + key_base;
#pragma unroll
        for (int i = 0; i < 20; ++i) {
            const uint32_t d = (uint32_t)tid + (uint32_t)(i << 8);
            const float hv = bf2f(src_row[d]);
            const float kv_v = key_f32[d];
            const float wv = gw_row[d];
            h[i] = hv;
            local_h2  += hv * hv;
            local_k2  += kv_v * kv_v;
            local_hgk += (hv * wv) * kv_v;
        }
    } else {
        const uint16_t* key_bf = reinterpret_cast<const uint16_t*>(a.kv) + key_base;
#pragma unroll
        for (int i = 0; i < 20; ++i) {
            const uint32_t d = (uint32_t)tid + (uint32_t)(i << 8);
            const float hv = bf2f(src_row[d]);
            const float kv_v = bf2f(key_bf[d]);
            const float wv = gw_row[d];
            h[i] = hv;
            local_h2  += hv * hv;
            local_k2  += kv_v * kv_v;
            local_hgk += (hv * wv) * kv_v;
        }
    }

    const float w_h2  = wave_sum_f32_dpp(local_h2, lane);
    const float w_k2  = wave_sum_f32_dpp(local_k2, lane);
    const float w_hgk = wave_sum_f32_dpp(local_hgk, lane);

    if (lane == 0) {
        sm[0][wave] = w_h2;
        sm[1][wave] = w_k2;
        sm[2][wave] = w_hgk;
    }
    wg_barrier();

    const float sum_h2  = ((sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]))
                        + ((sm[0][4] + sm[0][5]) + (sm[0][6] + sm[0][7]));
    const float sum_k2  = ((sm[1][0] + sm[1][1]) + (sm[1][2] + sm[1][3]))
                        + ((sm[1][4] + sm[1][5]) + (sm[1][6] + sm[1][7]));
    const float sum_hgk = ((sm[2][0] + sm[2][1]) + (sm[2][2] + sm[2][3]))
                        + ((sm[2][4] + sm[2][5]) + (sm[2][6] + sm[2][7]));

    const float rstd_h = rsqrtf(sum_h2 * DSV41_ENGRAM_INV_H_F32 + DSV41_ENGRAM_RMS_EPS_F32);
    const float rstd_k = rsqrtf(sum_k2 * DSV41_ENGRAM_INV_H_F32 + DSV41_ENGRAM_RMS_EPS_F32);
    const float dot = sum_hgk * (rstd_h * rstd_k) * DSV41_ENGRAM_INV_SQRT_H_F32;
    const float mag = sqrtf(fmaxf(fabsf(dot), DSV41_ENGRAM_CLAMP_MIN_F32));
    const float sg = (dot < 0.0f) ? -mag : mag;

    float gate;
    if (sg >= 0.0f) {
        gate = 1.0f / (1.0f + expf(-sg));
    } else {
        const float eg = expf(sg);
        gate = eg / (1.0f + eg);
    }

    if (a.kv_is_f32) {
        const float* val_f32 = reinterpret_cast<const float*>(a.kv) + val_base;
#pragma unroll
        for (int i = 0; i < 20; ++i) {
            const uint32_t d = (uint32_t)tid + (uint32_t)(i << 8);
            dst_row[d] = f2bf(h[i] + gate * val_f32[d]);
        }
    } else {
        const uint16_t* val_bf = reinterpret_cast<const uint16_t*>(a.kv) + val_base;
#pragma unroll
        for (int i = 0; i < 20; ++i) {
            const uint32_t d = (uint32_t)tid + (uint32_t)(i << 8);
            dst_row[d] = f2bf(h[i] + gate * bf2f(val_bf[d]));
        }
    }
}
