// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 hyper-connection seam (Plasm, own source). One launch per sublayer
// boundary A -> B, for M tokens, replicated on every TP rank:
//
//   o[t]      = bf16( sum_s src_s[t] )                       fixed order s = 0..n_src-1
//   S[t][k]   = bf16( post_A[k] * o + sum_j comb_A[j][k] * R[t][j] )   hc_post (next residual)
//   mixes[t]  = (S_flat . fn^T) * rsqrt(mean(S_flat^2) + eps)           hc_mixes of B
//   coef_out  = split_sinkhorn(mixes)  -> (pre_C[4], post_B[4], comb_B[16])
//   xB[t]     = bf16( sum_k pre_B[k] * S[t][k] )                        hc_pre
//   xn[t]     = bf16( w_norm * (xB * rsqrt(mean(xB^2) + eps)) )          RMSNorm of B
//   xq, xs    = MXFP8 (e4m3, E8M0 per 1x32, ue8m0 round-up) of xn       B's GEMM input
//
// coef_in[t] = (pre_B, post_A, comb_A) is what the previous seam wrote. The
// first seam of the model uses R = embedding copies, n_src = 0 and
// coef_in = (1,0,0,0 | 0,0,0,0 | I4). The last seam (before the head) passes
// fn = null: no mixes, no coef_out.
// Every rank sums the same sources in the same order, so the replicated
// stream stays bit-identical across ranks.
//
// Engram layers split the seam (same kernel, other arguments):
//   HC_POST: norm_w = null and fn = null -> only S is written (no xB, norm, quant, coef_out).
//   HC_MIX : src_kind = HC_SRC_IDENTITY, n_src = 0, S = null -> mixes, Sinkhorn, coef_out, xB,
//            norm and quant of the stream R (the Engram-gated stream); coef_in supplies pre_B only.
// S may be null (not written).
// src_kind 0: src[s] are f32 partials (row t at src[s] + t*src_ld).
// src_kind 1: TP all-reduce fused in (Lamport inbox): src[s] is this rank's
//   inbox slot for rank s, bf16 rows of src_ld elements. Producers push
//   canonical bf16 (never 0x8000 = -0.0, see dsv41_ar_push). Each thread polls
//   its dword (2 columns) of every source with system-scope loads until both
//   halves differ from the sentinel 0x8000, then writes 0x80008000 back, so
//   the slot is ready for its next use. Sum in rank order s = 0..n_src-1.
//   A slot still empty after 2^20 polls sets *lamport_err and is read as is
//   (bring-up guard against an endless spin; results are then invalid).
#ifndef DSV41_HC_SEAM_H
#define DSV41_HC_SEAM_H
#include <stdint.h>

#define HC_DIM      5120
#define HC_MULT     4
#define HC_FLAT     (HC_DIM * HC_MULT)
#define HC_MIX      24
#ifndef HC_TG                            // tokens per workgroup (1 or 4; blob-specific, the
#define HC_TG       4                    // LDS size tells them apart: 1024 * (26 * HC_TG + 1) + 4 * HC_TG + 4)
#endif
#define HC_CHUNK    512                  // columns per workgroup
#define HC_NCH      (HC_DIM / HC_CHUNK)  // 10 workgroups per token group
#define HC_THREADS  256
#define HC_RED      (HC_TG * 26)         // per-thread partials: 24 mixes + ssq(S) + ssq(xB)
#define HC_MAX_SRC  8

typedef struct {
    const float*    src[HC_MAX_SRC];     // f32 sublayer output partials, row t at src + t*src_ld
    const uint16_t* R;                   // bf16 [M][4][5120] residual (A's input stream)
    uint16_t*       S;                   // bf16 [M][4][5120] new stream (must not alias R)
    const float*    coef_in;             // [M][24]
    float*          coef_out;            // [M][24] (unused when fn == null)
    const float*    fn;                  // [24][20480] or null
    const float*    base;                // [24]
    const float*    scale;               // [3]
    const uint16_t* norm_w;              // bf16 [5120]
    uint16_t*       xb;                  // bf16 [M][5120] scratch (pre-norm xB)
    float*          part;                // [M][10][26] scratch (HC_PUSH: slots, HC_PART_EMPTY between launches)
    uint32_t*       counters;            // [ceil(M/4)] zero before first use; reset by the kernel
    uint8_t*        xq;                  // e4m3 [M][5120]
    uint8_t*        xs;                  // e8m0 [M][160]
    uint16_t*       xn;                  // bf16 [M][5120] (router input), may be null
    long long       src_ld;              // elements
    int             n_src, M;
    float           norm_eps, hc_eps;
    int             sinkhorn_iters, src_kind;
    uint32_t*       lamport_err;         // src_kind 1: set to 1 if a slot stayed empty for 2^20
                                         // polls (bring-up guard: no endless spin); may be null
} Dsv41HcSeamArgs;

#define HC_LAMPORT_EMPTY 0x80008000u
// HC_PUSH builds (v10): part is a Lamport slot array. Every word holds HC_PART_EMPTY between launches
// (the host fills it once); the group's last chunk polls the other chunks' words, then re-arms them.
// counters is then not used.
#define HC_PART_EMPTY    0xffffffffu
#define HC_SRC_LAMPORT   1   // src_kind bit: sources are Lamport inbox slots (else f32 partials)
#define HC_SRC_IDENTITY  2   // src_kind bit: S = R, no sources and no hc_post (Engram HC_MIX)

#ifdef __cplusplus
static_assert(sizeof(Dsv41HcSeamArgs) == 216, "kernarg layout");
#endif
#endif
