// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 MXFP8 GEMM fused epilogues (Plasm, own source). Shared by the GPU
// kernel (dsv41_gemm_mxfp8.cu) and the CPU test build (-DGEMM_EPI_CPU).
//
// The epilogue runs once per (group, 32-column block) on the final f32 value
// in y: with kslices > 1 the last arriving slice runs it (device counter per
// block, reset by that slice), else the only slice runs it after a workgroup
// barrier. It replaces the launch that used to follow the GEMM:
//   EPI_PUSH  : v = y (+ add2) -> canonical bf16 (-0.0 written as +0.0) ->
//               system-scope dword stores into n_dst Lamport inbox slots
//               (dsv41_ar_push semantics; consumer dsv41_hc_seam src_kind 1)
//   EPI_MXFP8 : bf16(y) -> 1x32 MXFP8 (k_dsv41_bf16_to_mxfp8 with ROUND_BF16)
//   EPI_QROPE : bf16(y) -> GPT-J RoPE on blocks 14, 15 of each 512-column head
//               -> bf16 -> 1x32 MXFP8 (k_dsv41_q_rope_pack semantics)
// The MXFP8 recipe is the reference act_quant (amax floor 1e-4, x 1/448),
// the same as the hc seam and (after 03:52 change) the e24a kernels. zero_after = 1 writes 0 to every y (and add2)
// element the epilogue read, so the next split-K pass can accumulate into it.
#ifndef DSV41_GEMM_EPI_H
#define DSV41_GEMM_EPI_H
#include <stdint.h>

#define EPI_NONE  0
#define EPI_PUSH  1
#define EPI_MXFP8 2
#define EPI_QROPE 3

typedef struct {
    int             mode, zero_after;
    uint32_t*       cnt;          // [groups * N/32][mblocks] u32, zero before first use (kslices > 1)
    uint32_t*       dst[4];       // EPI_PUSH: bf16 inbox slot bases (as dwords)
    const float*    add2;         // EPI_PUSH: optional second f32 partial, same layout as y
    int             n_dst, dst_ld;// dst row stride in bf16 elements (even)
    uint8_t*        q;            // EPI_MXFP8/QROPE: e4m3 out, row stride q_ld bytes, column g*N + n
    uint8_t*        qs;           // E8M0 out, row stride qs_ld bytes, column (g*N + n)/32
    int             q_ld, qs_ld;
    const float*    rot;          // EPI_QROPE: [max_pos][32][2] f32 (cos, sin)
    const uint32_t* pos;          // EPI_QROPE: [M] positions
} Dsv41GemmEpi;                   // 104 bytes

#ifndef GEMM_EPI_ABI_ONLY         // host tools that only build kernargs stop here
#if defined(__clang__)
#define EPI_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define EPI_NO_CONTRACT
#endif
#ifdef GEMM_EPI_CPU
#include <math.h>
#include <string.h>
#define EPI_DEV static inline
static inline uint32_t epi_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float epi_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline void epi_store_sys(uint32_t* p, uint32_t v) { *p = v; }
uint8_t epi_cvt_e4m3(float x);    // the CPU test supplies an RNE e4m3fn conversion
#else
#define EPI_DEV static __device__ inline __attribute__((always_inline))
EPI_DEV uint32_t epi_bits(float f) { return __builtin_bit_cast(uint32_t, f); }
EPI_DEV float epi_float(uint32_t u) { return __builtin_bit_cast(float, u); }
EPI_DEV void epi_store_sys(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
EPI_DEV uint8_t epi_cvt_e4m3(float x) { return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0u, false) & 0xffu); }
#endif

EPI_DEV float epi_bfr(float f) {                 // round to bf16, keep as f32
    uint32_t u = epi_bits(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return epi_float(u & 0xffff0000u);
}
EPI_DEV uint32_t epi_bf16_canon(float f) {
    uint32_t u = epi_bits(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    const uint32_t h = u >> 16;
    return h == 0x8000u ? 0u : h;
}

// 1x32 MXFP8 of 32 values, reference act_quant (inference/kernel.py: amax floored at 1e-4, scale =
// 2^ceil(log2(amax * (1/448))), clamp +-448, RNE e4m3fn). An all-zero block gets code 105 (2^-22).
// Same recipe as the hc seam quantizer.
EPI_DEV void epi_quant32(const float* v, uint8_t* q, uint8_t* qs) {
    EPI_NO_CONTRACT
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const float s = fmaxf(amax, 1e-4f) * (1.f / 448.f);
    const uint32_t bits = epi_bits(s);
    const int e = (int)((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);   // biased: 105..
    const float inv = epi_float((uint32_t)(254 - e) << 23);                          // 2^-(e - 127)
    for (int j = 0; j < 32; ++j) q[j] = epi_cvt_e4m3(fminf(fmaxf(v[j] * inv, -448.0f), 448.0f));
    *qs = (uint8_t)e;
}

// Epilogue of one (group g, column block n0) for all M rows. y: f32 [G][M][ldy] (y_g elements per
// group). tid / nthr: this thread among the workgroup's threads.
/* rows [m0, m_end) of the 32-column block n0 of group g (one workgroup's slab) */
EPI_DEV void dsv41_gemm_epilogue(const Dsv41GemmEpi* ep, float* y, long long y_g, int ldy, int m0, int m_end, int N,
                                 int g, int n0, int tid, int nthr) {
    EPI_NO_CONTRACT   // no FMA contraction: RoPE and scale math match numpy / the e24a kernels bit for bit
    float* yb = y + (long long)g * y_g;
    if (ep->mode == EPI_PUSH) {
        float* a2 = ep->add2 ? (float*)ep->add2 + (long long)g * y_g : 0;
        for (int e = tid; e < (m_end - m0) * 16; e += nthr) {
            const int m = m0 + (e >> 4), c = n0 + 2 * (e & 15);
            float* p = yb + (long long)m * ldy + c;
            float v0 = p[0], v1 = p[1];
            if (a2) { v0 += a2[(long long)m * ldy + c]; v1 += a2[(long long)m * ldy + c + 1]; }
            if (ep->zero_after) {
                p[0] = 0.f; p[1] = 0.f;
                if (a2) { a2[(long long)m * ldy + c] = 0.f; a2[(long long)m * ldy + c + 1] = 0.f; }
            }
            const uint32_t w = epi_bf16_canon(v0) | (epi_bf16_canon(v1) << 16);
            const long long o = ((long long)m * ep->dst_ld + (long long)g * N + c) >> 1;
            for (int r = 0; r < ep->n_dst; ++r) epi_store_sys(ep->dst[r] + o, w);
        }
        return;
    }
    const int gc = g * N + n0;                       // global output column of this block
    for (int m = m0 + tid; m < m_end; m += nthr) {
        float v[32];
        float* p = yb + (long long)m * ldy + n0;
        for (int j = 0; j < 32; ++j) v[j] = epi_bfr(p[j]);
        if (ep->zero_after)
            for (int j = 0; j < 32; ++j) p[j] = 0.f;
        if (ep->mode == EPI_QROPE && ((gc & 511) >> 5) >= 14) {
            const float* rr = ep->rot + (long long)ep->pos[m] * 64;
            const int b = (gc & 511) >> 5;
            for (int j = 0; j < 32; j += 2) {
                const int pi = ((b - 14) << 4) + (j >> 1);
                const float c = rr[2 * pi], s = rr[2 * pi + 1];
                const float x0 = v[j], x1 = v[j + 1];
                v[j] = epi_bfr(x0 * c - x1 * s);
                v[j + 1] = epi_bfr(x0 * s + x1 * c);
            }
        }
        epi_quant32(v, ep->q + (long long)m * ep->q_ld + gc, ep->qs + (long long)m * ep->qs_ld + (gc >> 5));
    }
}
#endif  // GEMM_EPI_ABI_ONLY
#endif
