// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/kernels/dsv41_moe_dispatch.c
 * DeepSeek-V4.1-Flash TP4 Routed MoE W4A8 Host Task-List Builder &
 * Bit-Accurate CPU Reference Implementation (ISO C99, zero GPU/KFD/HIP deps).
 * ============================================================================ */

#include "dsv41_moe_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------------------------
 * Bit-exact IEEE-754 / BF16 / OCP E2M1 FP4 / OCP E4M3FN FP8 / UE8M0 helpers
 * ---------------------------------------------------------------------------- */

static inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

float dsv41_bf16_rne_f32(float x) {
    uint32_t b = f32_to_u32(x);
    uint32_t out = (b + 0x7FFFU + ((b >> 16) & 1U)) & 0xFFFF0000U;
    return u32_to_f32(out);
}

static inline uint16_t f32_to_bf16_bits(float x) {
    uint32_t b = f32_to_u32(x);
    return (uint16_t)((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
}

uint16_t dsv41_bf16_canon_u16(float x) {
    uint32_t b = f32_to_u32(x);
    b += 0x7FFFU + ((b >> 16) & 1U);
    uint16_t h = (uint16_t)(b >> 16);
    return (h == 0x8000U) ? 0U : h;
}

static inline float bf16_bits_to_f32(uint16_t h) {
    return u32_to_f32(((uint32_t)h) << 16);
}

/* OCP E2M1 FP4 lookup table (4-bit sign-magnitude: bit 3 = sign, bits 2:0 = mag) */
static const float k_fp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* OCP E4M3FN FP8 decode (code 0..255; 0x7F and 0xFF are NaN -> 0.0f in finite domain) */
static float fp8_e4m3fn_decode(uint8_t code) {
    uint32_t sign = (code >> 7) & 1U;
    uint32_t mag  = code & 0x7FU;
    if (mag == 0x7FU) {
        return 0.0f;
    }
    float val;
    if (mag < 8U) {
        val = (float)mag / 512.0f;
    } else {
        int exp = (int)(mag >> 3) - 7;
        float mant = 1.0f + (float)(mag & 7U) / 8.0f;
        val = ldexpf(mant, exp);
    }
    return sign ? -val : val;
}

/* OCP E4M3FN FP8 encode with exact round-to-nearest-even & finite saturation [-448, +448] */
static uint8_t fp8_e4m3fn_encode(float x) {
    uint32_t bits = f32_to_u32(x);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80U);
    float a = fabsf(x);
    if (a >= 448.0f) {
        return (uint8_t)(sign | 0x7EU);
    }
    /* Binary search over the 127 finite non-negative E4M3FN magnitudes (0..126) */
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        float vm = fp8_e4m3fn_decode((uint8_t)mid);
        if (vm < a) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int idx_hi = lo;
    int idx_lo = (idx_hi > 0) ? (idx_hi - 1) : 0;
    float dh = fp8_e4m3fn_decode((uint8_t)idx_hi) - a;
    float dl = a - fp8_e4m3fn_decode((uint8_t)idx_lo);
    int best;
    if (dh < dl) {
        best = idx_hi;
    } else if (dl < dh) {
        best = idx_lo;
    } else {
        best = ((idx_hi & 1) == 0) ? idx_hi : idx_lo;
    }
    return (uint8_t)(sign | (uint8_t)best);
}

/* UE8M0 power-of-2 decode: scale = 2^(code - 127) */
static inline float ue8m0_decode(uint8_t code) {
    if (code == 0U) {
        return ldexpf(1.0f, -127);
    }
    return u32_to_f32(((uint32_t)code) << 23);
}

/* Exact gfx1250 V_PERM_B32(s, s, 0x03010200): [b0, b1, b2, b3] -> [b0, b2, b1, b3] */
static inline uint32_t v_perm_b32_scale_swap(uint32_t s) {
    uint32_t b0 = (s >>  0) & 0xFFU;
    uint32_t b1 = (s >>  8) & 0xFFU;
    uint32_t b2 = (s >> 16) & 0xFFU;
    uint32_t b3 = (s >> 24) & 0xFFU;
    return b0 | (b2 << 8) | (b1 << 16) | (b3 << 24);
}

/* Exact DSV41_MXFP8_QUANT_SCALE matching golden_math.py (mode='window') & ASM macro */
static uint8_t mxfp8_ue8m0_code(float amax) {
    float v = (amax > 1.0e-4f ? amax : 1.0e-4f) * (1.0f / 448.0f);
    uint32_t bits = f32_to_u32(v);
    uint32_t exp = (bits >> 23) & 0xFFU;
    if ((bits & 0x007FFFFFU) != 0U) {
        exp += 1U;
    }
    if (exp < 1U) exp = 1U;
    if (exp > 254U) exp = 254U;
    return (uint8_t)exp;
}

static void quant_group32_mxfp8(const float vals[32], uint8_t out_fp8[32], uint8_t *out_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        float a = fabsf(vals[i]);
        if (a > amax) amax = a;
    }
    uint8_t code = mxfp8_ue8m0_code(amax);
    float inv_scale = u32_to_f32((uint32_t)(254U - (uint32_t)code) << 23);
    for (int i = 0; i < 32; i++) {
        float q = vals[i] * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        out_fp8[i] = fp8_e4m3fn_encode(q);
    }
    *out_sc = code;
}

void dsv41_mxfp8_quant_rows_cpu(
    const float *x_f32,
    uint32_t     M,
    uint32_t     K,
    uint8_t     *out_fp8,
    uint8_t     *out_scale
) {
    uint32_t ng = K / 32U;
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t g = 0; g < ng; g++) {
            quant_group32_mxfp8(
                x_f32 + (size_t)r * K + (size_t)g * 32U,
                out_fp8 + (size_t)r * K + (size_t)g * 32U,
                out_scale + (size_t)r * ng + g
            );
        }
    }
}

/* ----------------------------------------------------------------------------
 * Compact Active-Expert Task-List Builder
 * ---------------------------------------------------------------------------- */

int dsv41_moe_build_tasks_ex(
    const int32_t *topk_ids,
    const float   *topk_weights,
    uint32_t       M,
    uint32_t       top_k,
    uint32_t       n_experts,
    Dsv41MoeTask  *tasks_out,
    uint32_t       max_tasks,
    uint32_t      *out_active_experts,
    int            emit_shared
) {
    if (!topk_ids || !topk_weights || !tasks_out || n_experts == 0U || top_k == 0U) {
        return -1;
    }
    if (M == 0U) {
        if (out_active_experts) *out_active_experts = 0U;
        return 0;
    }

    uint32_t *counts = (uint32_t *)calloc(n_experts, sizeof(uint32_t));
    uint32_t *offsets = (uint32_t *)calloc(n_experts, sizeof(uint32_t));
    uint32_t *cursor = (uint32_t *)calloc(n_experts, sizeof(uint32_t));
    uint32_t total_picks = M * top_k;
    uint32_t *bucket_picks = (uint32_t *)malloc((size_t)total_picks * sizeof(uint32_t));
    if (!counts || !offsets || !cursor || !bucket_picks) {
        free(counts);
        free(offsets);
        free(cursor);
        free(bucket_picks);
        return -1;
    }

    /* Pass 1: validate expert IDs and count picks per expert */
    for (uint32_t p = 0; p < total_picks; p++) {
        int32_t e = topk_ids[p];
        if (e < 0 || (uint32_t)e >= n_experts) {
            free(counts);
            free(offsets);
            free(cursor);
            free(bucket_picks);
            return -1;
        }
        counts[(uint32_t)e]++;
    }

    /* Pass 2: prefix sum per expert */
    uint32_t running = 0U;
    uint32_t active_experts = 0U;
    uint32_t needed_tasks = 0U;
    for (uint32_t e = 0; e < n_experts; e++) {
        offsets[e] = running;
        cursor[e] = running;
        running += counts[e];
        if (counts[e] > 0U) {
            active_experts++;
            needed_tasks += (counts[e] + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
        }
    }

    uint32_t needed_shared = emit_shared ? ((M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE) : 0U;
    if (needed_tasks + needed_shared > max_tasks) {
        free(counts);
        free(offsets);
        free(cursor);
        free(bucket_picks);
        return -1;
    }

    /* Pass 3: scatter flat pick indices in deterministic ascending pick order */
    for (uint32_t p = 0; p < total_picks; p++) {
        uint32_t e = (uint32_t)topk_ids[p];
        bucket_picks[cursor[e]++] = p;
    }

    /* Pass 4: emit compact active Dsv41MoeTask chunks (<= 16 toks per chunk) */
    uint32_t task_idx = 0U;
    for (uint32_t e = 0; e < n_experts; e++) {
        uint32_t cnt = counts[e];
        if (cnt == 0U) {
            continue;
        }
        uint32_t base = offsets[e];
        for (uint32_t pos = 0; pos < cnt; pos += DSV41_MOE_M_TILE) {
            uint32_t chunk = cnt - pos;
            if (chunk > DSV41_MOE_M_TILE) {
                chunk = DSV41_MOE_M_TILE;
            }
            Dsv41MoeTask *t = &tasks_out[task_idx];
            memset(t, 0, sizeof(*t));
            t->expert_id = e;
            t->n_toks = chunk;
            t->slot_id = task_idx;
            t->flags = 0U;
            uint32_t first_tok = bucket_picks[base + pos] / top_k;
            for (uint32_t i = 0; i < DSV41_MOE_M_TILE; i++) {
                if (i < chunk) {
                    uint32_t pk = bucket_picks[base + pos + i];
                    t->tok_indices[i] = pk / top_k;
                    t->tok_weights[i] = topk_weights[pk];
                    t->pick_indices[i] = pk;
                } else {
                    t->tok_indices[i] = first_tok;
                    t->tok_weights[i] = 0.0f;
                    t->pick_indices[i] = 0U;
                }
            }
            task_idx++;
        }
    }

    /* Pass 5 (optional PL_FUSE_SHARED): append ceil(M / 16) FP8 shared-expert tasks */
    if (emit_shared) {
        for (uint32_t pos = 0U; pos < M; pos += DSV41_MOE_M_TILE) {
            uint32_t chunk = M - pos;
            if (chunk > DSV41_MOE_M_TILE) {
                chunk = DSV41_MOE_M_TILE;
            }
            Dsv41MoeTask *t = &tasks_out[task_idx];
            memset(t, 0, sizeof(*t));
            t->expert_id = 0U;
            t->n_toks = chunk;
            t->slot_id = task_idx;
            t->flags = DSV41_MOE_TASK_FLAG_SHARED_FP8;
            for (uint32_t i = 0U; i < DSV41_MOE_M_TILE; i++) {
                if (i < chunk) {
                    t->tok_indices[i] = pos + i;
                    t->tok_weights[i] = 1.0f;
                    t->pick_indices[i] = total_picks + pos + i;
                } else {
                    t->tok_indices[i] = pos;
                    t->tok_weights[i] = 0.0f;
                    t->pick_indices[i] = 0U;
                }
            }
            task_idx++;
        }
    }

    free(counts);
    free(offsets);
    free(cursor);
    free(bucket_picks);

    if (out_active_experts) {
        *out_active_experts = active_experts;
    }
    return (int)task_idx;
}

int dsv41_moe_build_tasks(
    const int32_t *topk_ids,
    const float   *topk_weights,
    uint32_t       M,
    uint32_t       top_k,
    uint32_t       n_experts,
    Dsv41MoeTask  *tasks_out,
    uint32_t       max_tasks,
    uint32_t      *out_active_experts
) {
    return dsv41_moe_build_tasks_ex(
        topk_ids, topk_weights, M, top_k, n_experts,
        tasks_out, max_tasks, out_active_experts, 0
    );
}

uint32_t dsv41_moe_max_tasks_bound(uint32_t M, uint32_t top_k, uint32_t E) {
    return dsv41_moe_max_tasks(M, top_k, E);
}

uint32_t dsv41_moe_max_tasks_shared_bound(uint32_t M, uint32_t top_k, uint32_t E) {
    return dsv41_moe_max_tasks_shared(M, top_k, E);
}

uint32_t dsv41_moe_gu_grid_threads(uint32_t n_tasks, uint32_t I_local) {
    return n_tasks * (I_local / DSV41_MOE_GU_N_TILE) * 32U;
}

uint32_t dsv41_moe_dn_grid_threads(uint32_t n_tasks, uint32_t H) {
    return n_tasks * (H / DSV41_MOE_DN_N_TILE) * 32U;
}

/* ----------------------------------------------------------------------------
 * Kernel-Exact Hardware K=128 Scaled WMMA Tile Dot Product (FP8 x FP4)
 *
 * Mirrors the EXACT hardware slot ordering after V_PERM_B32(..., 0x03010200):
 *   Hardware slots: [G0 (k=0..31), G2 (k=64..95), G1 (k=32..63), G3 (k=96..127)]
 *   Scales after V_PERM_B32(0x03010200): [s0, s2, s1, s3]
 * ---------------------------------------------------------------------------- */

static float wmma_tile_k128_fp8_fp4(
    const uint8_t *a_fp8,       /* 128 bytes (or 64 bytes if half_k64 != 0) */
    uint32_t       sa_raw,      /* [s0, s1, s2, s3] raw UE8M0 bytes */
    const uint8_t *b_fp4,       /* 64 bytes (or 32 bytes if half_k64 != 0) */
    uint32_t       sb_raw,      /* [s0, s1, s2, s3] raw UE8M0 bytes */
    int            half_k64     /* 0: full 128 elems; 1: upper 64 elems zeroed, s2=s3=127 */
) {
    uint32_t sa_in = half_k64 ? ((sa_raw & 0xFFFFU) | 0x7F7F0000U) : sa_raw;
    uint32_t sb_in = half_k64 ? ((sb_raw & 0xFFFFU) | 0x7F7F0000U) : sb_raw;

    /* Apply V_PERM_B32(..., 0x03010200) ONCE on both scale dwords */
    uint32_t sa_sw = v_perm_b32_scale_swap(sa_in);
    uint32_t sb_sw = v_perm_b32_scale_swap(sb_in);

    /* Hardware K-slot group order matching [s0, s2, s1, s3] */
    static const int slot_group[4] = { 0, 2, 1, 3 };
    float acc = 0.0f;

    for (int sl = 0; sl < 4; sl++) {
        int g = slot_group[sl];
        uint8_t ca = (uint8_t)((sa_sw >> (sl * 8)) & 0xFFU);
        uint8_t cb = (uint8_t)((sb_sw >> (sl * 8)) & 0xFFU);
        float sa = ue8m0_decode(ca);
        float sb = ue8m0_decode(cb);

        if (half_k64 && g >= 2) {
            /* Zeroed upper half (A=0, B=0, sA=1.0, sB=1.0) -> adds exact 0.0f */
            continue;
        }

        float dot = 0.0f;
        const uint8_t *ag = a_fp8 + g * 32;
        const uint8_t *bg = b_fp4 + g * 16;
        for (int i = 0; i < 16; i++) {
            uint8_t packed = bg[i];
            float b0 = k_fp4_lut[packed & 0x0FU];
            float b1 = k_fp4_lut[(packed >> 4) & 0x0FU];
            float a0 = fp8_e4m3fn_decode(ag[2 * i + 0]);
            float a1 = fp8_e4m3fn_decode(ag[2 * i + 1]);
            dot += (a0 * sa) * (b0 * sb);
            dot += (a1 * sa) * (b1 * sb);
        }
        acc += dot;
    }
    return acc;
}

/* Kernel-exact hardware K=128 scaled WMMA tile dot product (FP8 x FP8):
 * Mirrors G1250_WMMA_F8F8_16x16x128 with BOTH A and B in [G0, G2, G1, G3]
 * and BOTH scale dwords permuted via V_PERM_B32(..., 0x03010200) -> [s0, s2, s1, s3].
 */
static float wmma_tile_k128_fp8_fp8(
    const uint8_t *a_fp8,       /* 128 bytes E4M3FN */
    uint32_t       sa_raw,      /* [s0, s1, s2, s3] raw UE8M0 bytes */
    const uint8_t *b_fp8,       /* 128 bytes E4M3FN */
    uint32_t       sb_raw       /* [s0, s1, s2, s3] raw UE8M0 bytes */
) {
    uint32_t sa_sw = v_perm_b32_scale_swap(sa_raw);
    uint32_t sb_sw = v_perm_b32_scale_swap(sb_raw);

    static const int slot_group[4] = { 0, 2, 1, 3 };
    float acc = 0.0f;

    for (int sl = 0; sl < 4; sl++) {
        int g = slot_group[sl];
        uint8_t ca = (uint8_t)((sa_sw >> (sl * 8)) & 0xFFU);
        uint8_t cb = (uint8_t)((sb_sw >> (sl * 8)) & 0xFFU);
        float sa = ue8m0_decode(ca);
        float sb = ue8m0_decode(cb);

        float dot = 0.0f;
        const uint8_t *ag = a_fp8 + g * 32;
        const uint8_t *bg = b_fp8 + g * 32;
        for (int i = 0; i < 32; i++) {
            float a = fp8_e4m3fn_decode(ag[i]);
            float b = fp8_e4m3fn_decode(bg[i]);
            dot += (a * sa) * (b * sb);
        }
        acc += dot;
    }
    return acc;
}

static inline uint32_t load_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint32_t load_u16_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

/* ----------------------------------------------------------------------------
 * Stage-1 GU Kernel-Exact CPU Reference
 * ---------------------------------------------------------------------------- */

static int gu_w4a8_impl(
    const Dsv41MoeGuArgs *args,
    uint64_t              sh_w1_ptr,
    uint64_t              sh_w1s_ptr,
    uint64_t              sh_w3_ptr,
    uint64_t              sh_w3s_ptr,
    uint32_t              sh_M
) {
    if (!args || !args->x_fp8 || !args->x_scale || !args->w1_fp4 || !args->w1_scale
        || !args->w3_fp4 || !args->w3_scale || !args->task_list
        || !args->out_mid_fp8 || !args->out_mid_scale) {
        return -1;
    }
    if ((args->H % 256U) != 0U || (args->I_local % 32U) != 0U) {
        return -1;
    }

    const uint8_t *x_fp8    = (const uint8_t *)(uintptr_t)args->x_fp8;
    const uint8_t *x_scale  = (const uint8_t *)(uintptr_t)args->x_scale;
    const uint8_t *w1_fp4   = (const uint8_t *)(uintptr_t)args->w1_fp4;
    const uint8_t *w1_scale = (const uint8_t *)(uintptr_t)args->w1_scale;
    const uint8_t *w3_fp4   = (const uint8_t *)(uintptr_t)args->w3_fp4;
    const uint8_t *w3_scale = (const uint8_t *)(uintptr_t)args->w3_scale;
    const uint8_t *sh_w1    = (const uint8_t *)(uintptr_t)sh_w1_ptr;
    const uint8_t *sh_w1s   = (const uint8_t *)(uintptr_t)sh_w1s_ptr;
    const uint8_t *sh_w3    = (const uint8_t *)(uintptr_t)sh_w3_ptr;
    const uint8_t *sh_w3s   = (const uint8_t *)(uintptr_t)sh_w3s_ptr;
    const Dsv41MoeTask *tasks = (const Dsv41MoeTask *)(uintptr_t)args->task_list;
    uint8_t *out_fp8   = (uint8_t *)(uintptr_t)args->out_mid_fp8;
    uint8_t *out_scale = (uint8_t *)(uintptr_t)args->out_mid_scale;

    uint32_t eff_n_tasks = args->n_tasks;
    if (args->n_tasks_ptr != 0ULL) {
        eff_n_tasks = *(const uint32_t *)(uintptr_t)args->n_tasks_ptr;
    }
    if (eff_n_tasks == DSV41_MOE_TASKS_OVERFLOW || eff_n_tasks == 0U) {
        return 0;
    }

    uint32_t n_sh = (sh_M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
    uint32_t total_tasks = eff_n_tasks + n_sh;
    if (n_sh > 0U && (!sh_w1 || !sh_w1s || !sh_w3 || !sh_w3s)) {
        return -1;
    }

    uint32_t H = args->H;
    uint32_t H_half = H / 2U;
    uint32_t H_sc = H / 32U;
    uint32_t n_kpairs = H / 256U;
    uint32_t n_ngroups = args->I_local / 32U;
    int do_pad_k640 = (args->flags & DSV41_MOE_GU_FLAG_PAD_K640) != 0U;

    for (uint32_t ti = 0; ti < total_tasks; ti++) {
        int is_implicit_sh = (ti >= eff_n_tasks);
        const Dsv41MoeTask *t = is_implicit_sh ? NULL : &tasks[ti];
        int is_shared = is_implicit_sh || ((t->flags & DSV41_MOE_TASK_FLAG_SHARED_FP8) != 0U);
        if (is_shared && (!sh_w1 || !sh_w1s || !sh_w3 || !sh_w3s)) {
            return -1;
        }

        uint32_t n_toks;
        uint32_t slot_id;
        uint32_t tok_base = 0U;
        if (is_implicit_sh) {
            uint32_t c = ti - eff_n_tasks;
            tok_base = c * DSV41_MOE_M_TILE;
            uint32_t rem = sh_M - tok_base;
            n_toks = (rem < DSV41_MOE_M_TILE) ? rem : DSV41_MOE_M_TILE;
            slot_id = ti;
        } else {
            n_toks = t->n_toks;
            slot_id = t->slot_id;
        }

        const uint8_t *ew1  = is_shared ? NULL : (w1_fp4   + (size_t)t->expert_id * args->exp_w_stride);
        const uint8_t *ew1s = is_shared ? NULL : (w1_scale + (size_t)t->expert_id * args->exp_s_stride);
        const uint8_t *ew3  = is_shared ? NULL : (w3_fp4   + (size_t)t->expert_id * args->exp_w_stride);
        const uint8_t *ew3s = is_shared ? NULL : (w3_scale + (size_t)t->expert_id * args->exp_s_stride);

        for (uint32_t ng = 0; ng < n_ngroups; ng++) {
            uint32_t c_base = ng * 32U;
            const uint8_t *sh_w1s_row = is_shared ? (sh_w1s + (size_t)ng * H_sc) : NULL;
            const uint8_t *sh_w3s_row = is_shared ? (sh_w3s + (size_t)ng * H_sc) : NULL;

            for (uint32_t r = 0; r < n_toks; r++) {
                uint32_t tok = is_implicit_sh ? (tok_base + r) : t->tok_indices[r];
                float w_route = is_implicit_sh ? 1.0f : t->tok_weights[r];
                const uint8_t *xr  = x_fp8   + (size_t)tok * H;
                const uint8_t *xrs = x_scale + (size_t)tok * H_sc;

                float y_group[32];
                for (uint32_t c = 0; c < 32U; c++) {
                    uint32_t col = c_base + c;
                    float acc_g = 0.0f;
                    float acc_u = 0.0f;

                    if (is_shared) {
                        const uint8_t *w1r = sh_w1 + (size_t)col * H;
                        const uint8_t *w3r = sh_w3 + (size_t)col * H;
                        for (uint32_t kp = 0; kp < n_kpairs; kp++) {
                            for (uint32_t kh = 0; kh < 2U; kh++) {
                                uint32_t ks = kp * 2U + kh;
                                uint32_t sa_raw  = load_u32_le(xrs        + ks * 4U);
                                uint32_t sb1_raw = load_u32_le(sh_w1s_row + ks * 4U);
                                uint32_t sb3_raw = load_u32_le(sh_w3s_row + ks * 4U);
                                acc_g += wmma_tile_k128_fp8_fp8(
                                    xr + ks * 128U, sa_raw, w1r + ks * 128U, sb1_raw);
                                acc_u += wmma_tile_k128_fp8_fp8(
                                    xr + ks * 128U, sa_raw, w3r + ks * 128U, sb3_raw);
                            }
                        }
                    } else {
                        const uint8_t *w1r  = ew1  + (size_t)col * H_half;
                        const uint8_t *w1rs = ew1s + (size_t)col * H_sc;
                        const uint8_t *w3r  = ew3  + (size_t)col * H_half;
                        const uint8_t *w3rs = ew3s + (size_t)col * H_sc;

                        /* 2-K-step (256-elem) double-buffered K-loop */
                        for (uint32_t kp = 0; kp < n_kpairs; kp++) {
                            for (uint32_t kh = 0; kh < 2U; kh++) {
                                uint32_t ks = kp * 2U + kh;
                                uint32_t sa_raw  = load_u32_le(xrs  + ks * 4U);
                                uint32_t sb1_raw = load_u32_le(w1rs + ks * 4U);
                                uint32_t sb3_raw = load_u32_le(w3rs + ks * 4U);
                                acc_g += wmma_tile_k128_fp8_fp4(
                                    xr + ks * 128U, sa_raw, w1r + ks * 64U, sb1_raw, 0);
                                acc_u += wmma_tile_k128_fp8_fp4(
                                    xr + ks * 128U, sa_raw, w3r + ks * 64U, sb3_raw, 0);
                            }
                        }
                    }

                    /* Clamped SwiGLU (gate <= 10.0, up in [-10.0, 10.0]) * weight -> BF16 */
                    float gc = (acc_g < 10.0f) ? acc_g : 10.0f;
                    float uc = (acc_u < 10.0f) ? acc_u : 10.0f;
                    if (uc < -10.0f) uc = -10.0f;
                    float sig = 1.0f / (1.0f + expf(-gc));
                    float y = (gc * sig) * uc * w_route;
                    y_group[c] = dsv41_bf16_rne_f32(y);
                }

                uint32_t out_row = slot_id * DSV41_MOE_M_TILE + r;
                uint8_t *dst_fp8 = out_fp8   + (size_t)out_row * args->mid_k_stride + c_base;
                uint8_t *dst_sc  = out_scale + (size_t)out_row * args->mid_s_stride + ng;
                quant_group32_mxfp8(y_group, dst_fp8, dst_sc);

                if (do_pad_k640 && ng == n_ngroups - 1U) {
                    uint32_t pad_bytes = args->mid_k_stride - args->I_local;
                    uint32_t pad_sc    = args->mid_s_stride - n_ngroups;
                    if (pad_bytes > 0U) {
                        memset(out_fp8 + (size_t)out_row * args->mid_k_stride + args->I_local,
                               0, pad_bytes);
                    }
                    if (pad_sc > 0U) {
                        memset(out_scale + (size_t)out_row * args->mid_s_stride + n_ngroups,
                               127, pad_sc);
                    }
                }
            }
        }
    }
    return 0;
}

int dsv41_moe_gu_w4a8_cpu_ref(const Dsv41MoeGuArgs *args) {
    return gu_w4a8_impl(args, 0ULL, 0ULL, 0ULL, 0ULL, 0U);
}

int dsv41_moe_gu_w4a8_sh_cpu_ref(const Dsv41MoeGuSharedArgs *args) {
    if (!args) {
        return -1;
    }
    return gu_w4a8_impl(
        &args->base,
        args->sh_w1_ptr, args->sh_w1s_ptr,
        args->sh_w3_ptr, args->sh_w3s_ptr,
        args->sh_M
    );
}

/* ----------------------------------------------------------------------------
 * Stage-2 DN Kernel-Exact CPU Reference (supports BOTH K=576 and K=640)
 * ---------------------------------------------------------------------------- */

static int dn_w4a8_impl(
    const Dsv41MoeDnArgs *args,
    int                   k640_mode,
    uint64_t              sh_w2_ptr,
    uint64_t              sh_w2s_ptr,
    uint32_t              sh_M
) {
    if (!args || !args->mid_fp8 || !args->mid_scale || !args->w2_fp4
        || !args->w2_scale || !args->task_list || !args->out_ptr) {
        return -1;
    }
    if ((args->H % DSV41_MOE_DN_N_TILE) != 0U || args->I_local != 576U) {
        return -1;
    }

    if (args->out_mode > DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH) {
        return -1;
    }
    if (args->out_mode == DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH) {
        if (args->push_n_dst > 4U) {
            return -1;
        }
        if (args->push_dst_ld != 0U && (args->push_dst_ld & 1U) != 0U) {
            return -1;
        }
        for (uint32_t r = 0; r < args->push_n_dst; r++) {
            if (args->push_dst[r] == 0ULL) {
                return -1;
            }
        }
    }

    const uint8_t *mid_fp8   = (const uint8_t *)(uintptr_t)args->mid_fp8;
    const uint8_t *mid_scale = (const uint8_t *)(uintptr_t)args->mid_scale;
    const uint8_t *w2_fp4    = (const uint8_t *)(uintptr_t)args->w2_fp4;
    const uint8_t *w2_scale  = (const uint8_t *)(uintptr_t)args->w2_scale;
    const uint8_t *sh_w2     = (const uint8_t *)(uintptr_t)sh_w2_ptr;
    const uint8_t *sh_w2s    = (const uint8_t *)(uintptr_t)sh_w2s_ptr;
    const Dsv41MoeTask *tasks = (const Dsv41MoeTask *)(uintptr_t)args->task_list;

    uint32_t eff_n_tasks = args->n_tasks;
    if (args->n_tasks_ptr != 0ULL) {
        eff_n_tasks = *(const uint32_t *)(uintptr_t)args->n_tasks_ptr;
    }
    uint32_t H = args->H;

    if (eff_n_tasks == DSV41_MOE_TASKS_OVERFLOW || eff_n_tasks == 0U) {
        if (args->out_mode != DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH) {
            return 0;
        }
        if (args->push_err_ptr != 0ULL) {
            *(uint32_t *)(uintptr_t)args->push_err_ptr = 1U;
        }
        uint32_t dst_ld = (args->push_dst_ld != 0U) ? args->push_dst_ld : H;
        float *out_f32 = (float *)(uintptr_t)args->out_ptr;
        float *add2 = (args->push_add2_ptr != 0ULL) ? (float *)(uintptr_t)args->push_add2_ptr : NULL;
        int zero_after = (args->push_flags & DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER) != 0U;
        for (uint32_t m = 0; m < args->push_M; m++) {
            for (uint32_t c = 0; c < H; c += 2U) {
                size_t dst_dw = ((size_t)m * dst_ld + c) >> 1;
                for (uint32_t r = 0; r < args->push_n_dst; r++) {
                    ((uint32_t *)(uintptr_t)args->push_dst[r])[dst_dw] = 0U;
                }
                if (zero_after) {
                    size_t src_idx = (size_t)m * H + c;
                    out_f32[src_idx + 0U] = 0.0f;
                    out_f32[src_idx + 1U] = 0.0f;
                    if (add2) {
                        add2[src_idx + 0U] = 0.0f;
                        add2[src_idx + 1U] = 0.0f;
                    }
                }
            }
        }
        return 0;
    }

    if (args->out_mode == DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH && args->push_counters_ptr == 0ULL) {
        return -1;
    }

    uint32_t n_sh = (sh_M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
    uint32_t total_tasks = eff_n_tasks + n_sh;
    if (n_sh > 0U && (!k640_mode || !sh_w2 || !sh_w2s)) {
        return -1;
    }

    for (uint32_t ti = 0; ti < total_tasks; ti++) {
        int is_implicit_sh = (ti >= eff_n_tasks);
        const Dsv41MoeTask *t = is_implicit_sh ? NULL : &tasks[ti];
        int is_shared = is_implicit_sh || ((t->flags & DSV41_MOE_TASK_FLAG_SHARED_FP8) != 0U);
        if (is_shared && (!k640_mode || !sh_w2 || !sh_w2s)) {
            return -1;
        }

        uint32_t n_toks;
        uint32_t slot_id;
        uint32_t tok_base = 0U;
        if (is_implicit_sh) {
            uint32_t c = ti - eff_n_tasks;
            tok_base = c * DSV41_MOE_M_TILE;
            uint32_t rem = sh_M - tok_base;
            n_toks = (rem < DSV41_MOE_M_TILE) ? rem : DSV41_MOE_M_TILE;
            slot_id = ti;
        } else {
            n_toks = t->n_toks;
            slot_id = t->slot_id;
        }

        const uint8_t *ew2  = is_shared ? NULL : (w2_fp4   + (size_t)t->expert_id * args->exp_w_stride);
        const uint8_t *ew2s = is_shared ? NULL : (w2_scale + (size_t)t->expert_id * args->exp_s_stride);

        for (uint32_t r = 0; r < n_toks; r++) {
            uint32_t mid_row = slot_id * DSV41_MOE_M_TILE + r;
            const uint8_t *mr  = mid_fp8   + (size_t)mid_row * args->mid_k_stride;
            const uint8_t *mrs = mid_scale + (size_t)mid_row * args->mid_s_stride;

            /* VGPR-resident MID scale words for all 5 K-steps */
            uint32_t sa_raw[5];
            for (int ks = 0; ks < 4; ks++) {
                sa_raw[ks] = load_u32_le(mrs + ks * 4);
            }
            sa_raw[4] = k640_mode ? load_u32_le(mrs + 16) : load_u16_le(mrs + 16);

            uint32_t out_row;
            if (is_implicit_sh) {
                out_row = tok_base + r;
            } else {
                out_row = (args->out_mode >= DSV41_MOE_DN_OUT_ATOMIC_F32)
                          ? t->tok_indices[r]
                          : t->pick_indices[r];
            }

            for (uint32_t col = 0; col < H; col++) {
                float acc = 0.0f;
                if (is_shared) {
                    const uint8_t *w2r  = sh_w2  + (size_t)col * 640U;
                    const uint8_t *w2rs = sh_w2s + (size_t)(col / 32U) * 20U;
                    for (int ks = 0; ks < 5; ks++) {
                        uint32_t sb_raw = load_u32_le(w2rs + ks * 4);
                        acc += wmma_tile_k128_fp8_fp8(
                            mr + ks * 128, sa_raw[ks], w2r + ks * 128, sb_raw);
                    }
                } else {
                    const uint8_t *w2r  = ew2  + (size_t)col * args->w2_row_bytes;
                    const uint8_t *w2rs = ew2s + (size_t)col * args->w2_s_row_bytes;

                    for (int ks = 0; ks < 4; ks++) {
                        uint32_t sb_raw = load_u32_le(w2rs + ks * 4);
                        acc += wmma_tile_k128_fp8_fp4(
                            mr + ks * 128, sa_raw[ks], w2r + ks * 64, sb_raw, 0);
                    }
                    if (k640_mode) {
                        uint32_t sb_raw = load_u32_le(w2rs + 16);
                        acc += wmma_tile_k128_fp8_fp4(
                            mr + 512, sa_raw[4], w2r + 256, sb_raw, 0);
                    } else {
                        uint32_t sb_raw = load_u16_le(w2rs + 16);
                        acc += wmma_tile_k128_fp8_fp4(
                            mr + 512, sa_raw[4], w2r + 256, sb_raw, 1);
                    }
                }

                size_t idx = (size_t)out_row * H + col;
                if (args->out_mode == DSV41_MOE_DN_OUT_PICK_F32) {
                    float *out_f32 = (float *)(uintptr_t)args->out_ptr;
                    out_f32[idx] = acc;
                } else if (args->out_mode == DSV41_MOE_DN_OUT_PICK_BF16) {
                    uint16_t *out_bf16 = (uint16_t *)(uintptr_t)args->out_ptr;
                    out_bf16[idx] = f32_to_bf16_bits(acc);
                } else if (args->out_mode == DSV41_MOE_DN_OUT_ATOMIC_F32 ||
                           args->out_mode == DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH) {
                    float *out_f32 = (float *)(uintptr_t)args->out_ptr;
                    out_f32[idx] += acc;
                } else {
                    return -1;
                }
            }
        }
    }

    if (args->out_mode == DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH) {
        uint32_t n_tiles = H / DSV41_MOE_DN_N_TILE;
        uint32_t *counters = (uint32_t *)(uintptr_t)args->push_counters_ptr;
        for (uint32_t nt = 0; nt < n_tiles; nt++) {
            uint32_t old = counters[nt];
            counters[nt] = old + total_tasks;
            if (old + total_tasks - 1U == total_tasks - 1U) {
                counters[nt] = 0U;
            }
        }

        uint32_t dst_ld = (args->push_dst_ld != 0U) ? args->push_dst_ld : H;
        float *out_f32 = (float *)(uintptr_t)args->out_ptr;
        float *add2 = (args->push_add2_ptr != 0ULL) ? (float *)(uintptr_t)args->push_add2_ptr : NULL;
        int zero_after = (args->push_flags & DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER) != 0U;
        for (uint32_t m = 0; m < args->push_M; m++) {
            for (uint32_t c = 0; c < H; c += 2U) {
                size_t src_idx = (size_t)m * H + c;
                float v0 = out_f32[src_idx + 0U];
                float v1 = out_f32[src_idx + 1U];
                if (add2) {
                    v0 += add2[src_idx + 0U];
                    v1 += add2[src_idx + 1U];
                }
                uint32_t h0 = (uint32_t)dsv41_bf16_canon_u16(v0);
                uint32_t h1 = (uint32_t)dsv41_bf16_canon_u16(v1);
                uint32_t packed = h0 | (h1 << 16);
                size_t dst_dw = ((size_t)m * dst_ld + c) >> 1;
                for (uint32_t r = 0; r < args->push_n_dst; r++) {
                    ((uint32_t *)(uintptr_t)args->push_dst[r])[dst_dw] = packed;
                }
                if (zero_after) {
                    out_f32[src_idx + 0U] = 0.0f;
                    out_f32[src_idx + 1U] = 0.0f;
                    if (add2) {
                        add2[src_idx + 0U] = 0.0f;
                        add2[src_idx + 1U] = 0.0f;
                    }
                }
            }
        }
    }
    return 0;
}

int dsv41_moe_dn_w4a8_cpu_ref(const Dsv41MoeDnArgs *args, int k640_mode) {
    return dn_w4a8_impl(args, k640_mode, 0ULL, 0ULL, 0U);
}

int dsv41_moe_dn_w4a8_sh_cpu_ref(const Dsv41MoeDnSharedArgs *args, int k640_mode) {
    if (!args) {
        return -1;
    }
    return dn_w4a8_impl(&args->base, k640_mode, args->sh_w2_ptr, args->sh_w2s_ptr, args->sh_M);
}

void dsv41_moe_reduce_picks_cpu(
    const void *partials,
    int         is_bf16,
    uint32_t    M,
    uint32_t    top_k,
    uint32_t    H,
    float      *out_f32
) {
    for (uint32_t r = 0; r < M; r++) {
        float *dst = out_f32 + (size_t)r * H;
        memset(dst, 0, (size_t)H * sizeof(float));
        for (uint32_t k = 0; k < top_k; k++) {
            size_t base = ((size_t)r * top_k + k) * H;
            if (is_bf16) {
                const uint16_t *src = ((const uint16_t *)partials) + base;
                for (uint32_t c = 0; c < H; c++) {
                    dst[c] += bf16_bits_to_f32(src[c]);
                }
            } else {
                const float *src = ((const float *)partials) + base;
                for (uint32_t c = 0; c < H; c++) {
                    dst[c] += src[c];
                }
            }
        }
    }
}
