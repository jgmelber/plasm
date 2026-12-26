/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24a/dsv41_e24a_host.c
 * Host RoPE Table Generator & Exact CPU Reference Implementations for E2-4a
 *
 * Strictly CPU-only (nm -u clean: zero KFD/DRI/HIP/AMDGPU symbols).
 * ============================================================================ */

#include "dsv41_e24a_abi.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float bf16_to_f32(uint16_t h) {
    return u32_to_f32(((uint32_t)h) << 16);
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_to_u32(f);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)(u >> 16);
}

static inline float bf16_round_f32(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

/* Exact IEEE RNE E4M3FN encoding for finite clamped x in [-448, 448]. */
static uint8_t f32_to_e4m3fn_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint8_t sign = (uint8_t)((u >> 24) & 0x80U);
    float a = fabsf(x);
    if (!(a < 464.0f)) {
        return (uint8_t)(sign | 0x7EU);
    }
    if (a < 0.015625f) {
        /* Subnormal: step = 2^-9 = 1/512; RNE */
        float q = a * 512.0f;
        int r = (int)nearbyintf(q);
        if (r > 8) r = 8;
        return (uint8_t)(sign | (uint8_t)r);
    }
    int e = 0;
    float m = frexpf(a, &e); /* a = m * 2^e, m in [0.5, 1.0) */
    float q = m * 16.0f;     /* [8, 16) */
    int r = (int)nearbyintf(q);
    if (r >= 16) {
        r = 8;
        e += 1;
    }
    int be = e - 1 + 7;
    if (be > 15) {
        return (uint8_t)(sign | 0x7EU);
    }
    uint8_t code = (uint8_t)((be << 3) | (r - 8));
    if (code > 0x7EU) code = 0x7EU;
    return (uint8_t)(sign | code);
}

/* 1x32 MXFP8 quantization matching unified 1e-4f floor contract (never emits 0xFF;
 * active all-zero blocks emit code 105 + 0x00 bytes, matching act_quant & E1). */
static void quant_block32(const float x[32], uint8_t q_out[32], uint8_t *sc_out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float v = fmaxf(amax, DSV41_E24A_MXFP8_AMAX_FLOOR_F32) / 448.0f;
    uint32_t bits = f32_to_u32(v);
    int e = (int)((bits >> 23) & 0xFFU) + ((bits & 0x7FFFFFU) != 0U ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t code = (uint32_t)e;
    float inv = (code == 254U) ? u32_to_f32(0x00400000U) : u32_to_f32((254U - code) << 23);
    *sc_out = (uint8_t)code;
    for (int j = 0; j < 32; j++) {
        float scaled = x[j] * inv;
        if (scaled > 448.0f) scaled = 448.0f;
        if (scaled < -448.0f) scaled = -448.0f;
        q_out[j] = f32_to_e4m3fn_rne(scaled);
    }
}

static inline float load_elem(const void *base, size_t idx, uint32_t is_bf16) {
    if (is_bf16) {
        return bf16_to_f32(((const uint16_t *)base)[idx]);
    }
    return ((const float *)base)[idx];
}

/* ---- RoPE Table Generator (FP64 inv_freq, YaRN ramp, and cos/sin -> FP32) ---- */
void dsv41_e24a_gen_rot_table(float *rot_out, uint32_t max_pos, int compressed) {
    const double base = compressed ? 160000.0 : 10000.0;
    double omega[32];

    double low = 0.0, high = 0.0, inv_span = 0.0;
    if (compressed) {
        double log_base = log(base);
        double b_fast = 32.0 * log(65536.0 / (32.0 * 2.0 * M_PI)) / log_base;
        double b_slow = 32.0 * log(65536.0 / (1.0 * 2.0 * M_PI)) / log_base;
        low = floor(b_fast);
        if (low < 0.0) low = 0.0;
        high = ceil(b_slow);
        if (high > 63.0) high = 63.0;
        double span = high - low;
        if (span < 0.001) span = 0.001;
        inv_span = 1.0 / span;
    }

    for (int j = 0; j < 32; j++) {
        double w = 1.0 / pow(base, (double)j / 32.0);
        if (compressed) {
            double ramp = ((double)j - low) * inv_span;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            w = (w / 16.0) * ramp + w * (1.0 - ramp);
        }
        omega[j] = w;
    }

    for (uint32_t p = 0; p < max_pos; p++) {
        double pd = (double)p;
        float *dst = rot_out + (size_t)p * 64U;
        for (int j = 0; j < 32; j++) {
            double ang = pd * omega[j];
            dst[2 * j + 0] = (float)cos(ang);
            dst[2 * j + 1] = (float)sin(ang);
        }
    }
}

/* ---- 1. k_dsv41_dual_qkv_prep CPU Reference ---- */
void dsv41_e24a_dual_qkv_prep_cpu(const Dsv41DualQkvPrepArgs *a) {
    uint32_t ld_in = a->ld_in ? a->ld_in : DSV41_E24A_QKV_A_DIM;
    int zero_src = ((a->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (a->in_bf16 == 0U);
    float *in_f32 = (float *)(uintptr_t)a->wqkv_a_out;
    for (uint32_t m = 0; m < a->M; m++) {
        size_t row_off = (size_t)m * ld_in;

        /* Part A: q_lora [0:1280] -> RMSNorm -> BF16 round -> 1x32 MXFP8 */
        float q_buf[1280];
        float sum_sq = 0.0f;
        for (uint32_t d = 0; d < 1280U; d++) {
            float x = load_elem(a->wqkv_a_out, row_off + d, a->in_bf16);
            if (zero_src) in_f32[row_off + d] = 0.0f;
            q_buf[d] = x;
            sum_sq += x * x;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / 1280.0f) + DSV41_E24A_RMS_EPS_F32);
        for (uint32_t d = 0; d < 1280U; d++) {
            float w = bf16_to_f32(a->q_norm_w[d]);
            q_buf[d] = bf16_round_f32(q_buf[d] * inv_rms * w);
        }
        for (uint32_t b = 0; b < 40U; b++) {
            quant_block32(q_buf + b * 32U,
                          a->qr_x + (size_t)m * 1280U + b * 32U,
                          a->qr_xs + (size_t)m * 40U + b);
        }

        /* Part B: kv_pre [1280:1792] -> RMSNorm -> BF16 round -> fwd RoPE [448:512] -> BF16 round -> SWA scatter */
        float kv_buf[512];
        sum_sq = 0.0f;
        for (uint32_t d = 0; d < 512U; d++) {
            float x = load_elem(a->wqkv_a_out, row_off + 1280U + d, a->in_bf16);
            if (zero_src) in_f32[row_off + 1280U + d] = 0.0f;
            kv_buf[d] = x;
            sum_sq += x * x;
        }
        inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / 512.0f) + DSV41_E24A_RMS_EPS_F32);
        for (uint32_t d = 0; d < 512U; d++) {
            float w = bf16_to_f32(a->kv_norm_w[d]);
            kv_buf[d] = bf16_round_f32(kv_buf[d] * inv_rms * w);
        }
        uint32_t pos_m = a->pos[m];
        const float *rp = a->rot + (size_t)pos_m * 64U;
        for (uint32_t i = 0; i < 32U; i++) {
            float x0 = kv_buf[448U + 2U * i + 0U];
            float x1 = kv_buf[448U + 2U * i + 1U];
            float c  = rp[2U * i + 0U];
            float s  = rp[2U * i + 1U];
            kv_buf[448U + 2U * i + 0U] = bf16_round_f32(x0 * c - x1 * s);
            kv_buf[448U + 2U * i + 1U] = bf16_round_f32(x0 * s + x1 * c);
        }
        uint32_t phys_row = (a->flags & DSV41_E24A_FLAG_DIRECT_PHYS_ROW)
                                ? a->swa_pids[m]
                                : (a->swa_pids[pos_m >> 4] * 16U + (pos_m & 15U));
        for (uint32_t b = 0; b < 16U; b++) {
            quant_block32(kv_buf + b * 32U,
                          a->swa_kv_ptr + (size_t)phys_row * 512U + b * 32U,
                          a->swa_kv_sc_ptr + (size_t)phys_row * 16U + b);
        }
    }
}

/* ---- 2. k_dsv41_q_rope_pack CPU Reference ---- */
void dsv41_e24a_q_rope_pack_cpu(const Dsv41QRopePackArgs *a) {
    uint32_t H = a->H ? a->H : DSV41_E24A_TP4_HEADS;
    uint32_t ld_in_m = a->ld_in_m ? a->ld_in_m : (H * 512U);
    int zero_src = ((a->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (a->in_bf16 == 0U);
    float *in_f32 = (float *)(uintptr_t)a->q_in;
    for (uint32_t m = 0; m < a->M; m++) {
        uint32_t pos_m = a->pos[m];
        const float *rp = a->rot + (size_t)pos_m * 64U;
        for (uint32_t h = 0; h < H; h++) {
            float buf[512];
            size_t in_off = (size_t)m * ld_in_m + (size_t)h * 512U;
            for (uint32_t d = 0; d < 512U; d++) {
                float x = load_elem(a->q_in, in_off + d, a->in_bf16);
                if (zero_src) in_f32[in_off + d] = 0.0f;
                buf[d] = a->in_bf16 ? x : bf16_round_f32(x);
            }
            for (uint32_t i = 0; i < 32U; i++) {
                float x0 = buf[448U + 2U * i + 0U];
                float x1 = buf[448U + 2U * i + 1U];
                float c  = rp[2U * i + 0U];
                float s  = rp[2U * i + 1U];
                buf[448U + 2U * i + 0U] = bf16_round_f32(x0 * c - x1 * s);
                buf[448U + 2U * i + 1U] = bf16_round_f32(x0 * s + x1 * c);
            }
            size_t out_row = (size_t)m * H + h;
            for (uint32_t b = 0; b < 16U; b++) {
                quant_block32(buf + b * 32U,
                              a->q_ptr + out_row * 512U + b * 32U,
                              a->q_sc_ptr + out_row * 16U + b);
            }
        }
    }
}

/* ---- 3. k_dsv41_csa2_compress CPU Reference ---- */
void dsv41_e24a_csa2_compress_cpu(const Dsv41Csa2CompressArgs *a) {
    for (uint32_t row = 0; row < a->n_emit; row++) {
        Dsv41Csa2Emit em = a->emit_table[row];
        float buf[512];
        float sum_sq = 0.0f;

        if (a->ratio == 2U) {
            for (uint32_t d = 0; d < 512U; d++) {
                float v0, g0;
                if (em.idx0 < 0) {
                    uint32_t slot = (uint32_t)(-em.idx0 - 1);
                    v0 = a->prev_v_in[(size_t)slot * 512U + d];
                    g0 = a->prev_g_in[(size_t)slot * 512U + d];
                } else {
                    v0 = load_elem(a->v_in, (size_t)em.idx0 * 512U + d, a->v_in_bf16);
                    g0 = load_elem(a->g_in, (size_t)em.idx0 * 512U + d, a->g_in_bf16);
                }
                float v1 = load_elem(a->v_in, (size_t)em.idx1 * 512U + d, a->v_in_bf16);
                float g1 = load_elem(a->g_in, (size_t)em.idx1 * 512U + d, a->g_in_bf16);
                float mx = fmaxf(g0, g1);
                float e0 = expf(g0 - mx);
                float e1 = expf(g1 - mx);
                float pooled = bf16_round_f32((v0 * e0 + v1 * e1) / (e0 + e1));
                buf[d] = pooled;
                sum_sq += pooled * pooled;
            }
        } else {
            for (uint32_t d = 0; d < 512U; d++) {
                float v0 = load_elem(a->v_in, (size_t)em.idx0 * 512U + d, a->v_in_bf16);
                float vb = a->v_in_bf16 ? v0 : bf16_round_f32(v0);
                buf[d] = vb;
                sum_sq += vb * vb;
            }
        }

        float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / 512.0f) + DSV41_E24A_RMS_EPS_F32);
        uint16_t *lat_dst = a->latent_bf16 + (size_t)row * 512U;
        for (uint32_t d = 0; d < 512U; d++) {
            float w = bf16_to_f32(a->comp_norm_w[d]);
            uint16_t h = f32_to_bf16_rne(buf[d] * inv_rms * w);
            lat_dst[d] = h;
            buf[d] = bf16_to_f32(h);
        }

        const float *rp = a->rot + (size_t)em.cpos * 64U;
        for (uint32_t i = 0; i < 32U; i++) {
            float x0 = buf[448U + 2U * i + 0U];
            float x1 = buf[448U + 2U * i + 1U];
            float c  = rp[2U * i + 0U];
            float s  = rp[2U * i + 1U];
            buf[448U + 2U * i + 0U] = bf16_round_f32(x0 * c - x1 * s);
            buf[448U + 2U * i + 1U] = bf16_round_f32(x0 * s + x1 * c);
        }

        for (uint32_t b = 0; b < 16U; b++) {
            quant_block32(buf + b * 32U,
                          a->comp_kv_ptr + (size_t)em.phys_row * 512U + b * 32U,
                          a->comp_kv_sc_ptr + (size_t)em.phys_row * 16U + b);
        }
    }

    for (uint32_t t = 0; t < a->n_tails; t++) {
        Dsv41Csa2Tail tl = a->tail_table[t];
        float *pv = a->prev_v_out + (size_t)tl.dst_slot * 512U;
        float *pg = a->prev_g_out + (size_t)tl.dst_slot * 512U;
        for (uint32_t d = 0; d < 512U; d++) {
            pv[d] = load_elem(a->v_in, (size_t)tl.src_idx * 512U + d, a->v_in_bf16);
            pg[d] = load_elem(a->g_in, (size_t)tl.src_idx * 512U + d, a->g_in_bf16);
        }
    }
}

/* ---- 4. k_dsv41_inv_rope_pack CPU Reference ---- */
void dsv41_e24a_inv_rope_pack_cpu(const Dsv41InvRopePackArgs *a) {
    uint32_t H = a->H ? a->H : DSV41_E24A_TP4_HEADS;
    uint32_t ld_in_m = a->ld_in_m ? a->ld_in_m : (H * 512U);
    for (uint32_t m = 0; m < a->M; m++) {
        uint32_t pos_m = a->pos[m];
        const float *rp = a->rot + (size_t)pos_m * 64U;
        for (uint32_t h = 0; h < H; h++) {
            float buf[512];
            size_t in_off = (size_t)m * ld_in_m + (size_t)h * 512U;
            for (uint32_t d = 0; d < 512U; d++) {
                float x = load_elem(a->attn_out, in_off + d, a->in_f32 ? 0U : 1U);
                buf[d] = a->in_f32 ? bf16_round_f32(x) : x;
            }
            for (uint32_t i = 0; i < 32U; i++) {
                float x0 = buf[448U + 2U * i + 0U];
                float x1 = buf[448U + 2U * i + 1U];
                float c  = rp[2U * i + 0U];
                float s  = rp[2U * i + 1U];
                buf[448U + 2U * i + 0U] = bf16_round_f32(x0 * c + x1 * s);
                buf[448U + 2U * i + 1U] = bf16_round_f32(-x0 * s + x1 * c);
            }
            /* Token-major [M, 2, 4096] == flat [M, 16, 512] when H=16 */
            uint32_t g = h >> 3;
            uint32_t hg = h & 7U;
            size_t x_base  = ((size_t)m * 2U + g) * 4096U + (size_t)hg * 512U;
            size_t xs_base = ((size_t)m * 2U + g) * 128U  + (size_t)hg * 16U;
            for (uint32_t b = 0; b < 16U; b++) {
                quant_block32(buf + b * 32U,
                              a->wo_a_x + x_base + b * 32U,
                              a->wo_a_xs + xs_base + b);
            }
        }
    }
}

/* ---- 5. k_dsv41_shared_swiglu_pad CPU Reference ---- */
void dsv41_e24a_shared_swiglu_pad_cpu(const Dsv41SharedSwigluPadArgs *a) {
    uint32_t ld_in = a->ld_in ? a->ld_in : 1152U;
    uint32_t up_off = a->up_offset ? a->up_offset : 576U;
    float lim = (a->swiglu_limit > 0.0f) ? a->swiglu_limit : DSV41_E24A_SWIGLU_LIMIT_F32;
    int zero_src = ((a->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (a->in_bf16 == 0U);
    float *in_f32 = (float *)(uintptr_t)a->in_ptr;
    float *up_f32 = (float *)(uintptr_t)a->up_ptr;

    for (uint32_t m = 0; m < a->M; m++) {
        for (uint32_t b = 0; b < 18U; b++) {
            float blk[32];
            for (uint32_t j = 0; j < 32U; j++) {
                uint32_t c = b * 32U + j;
                float g = load_elem(a->in_ptr, (size_t)m * ld_in + c, a->in_bf16);
                float u = a->up_ptr
                              ? load_elem(a->up_ptr, (size_t)m * ld_in + c, a->in_bf16)
                              : load_elem(a->in_ptr, (size_t)m * ld_in + up_off + c, a->in_bf16);
                if (zero_src) {
                    in_f32[(size_t)m * ld_in + c] = 0.0f;
                    if (up_f32) {
                        up_f32[(size_t)m * ld_in + c] = 0.0f;
                    } else {
                        in_f32[(size_t)m * ld_in + up_off + c] = 0.0f;
                    }
                }
                float gc = fminf(g, lim);
                float uc = fminf(fmaxf(u, -lim), lim);
                float sig;
                if (gc >= 0.0f) {
                    sig = 1.0f / (1.0f + expf(-gc));
                } else {
                    float eg = expf(gc);
                    sig = eg / (1.0f + eg);
                }
                blk[j] = bf16_round_f32((gc * sig) * uc);
            }
            quant_block32(blk,
                          a->out_fp8 + (size_t)m * 640U + b * 32U,
                          a->out_sc + (size_t)m * 20U + b);
        }
        /* Pad 576..639 = 0x00 and sc[18..19] = 127 */
        memset(a->out_fp8 + (size_t)m * 640U + 576U, 0, 64U);
        a->out_sc[(size_t)m * 20U + 18U] = (uint8_t)DSV41_E24A_E8M0_ZERO_CODE;
        a->out_sc[(size_t)m * 20U + 19U] = (uint8_t)DSV41_E24A_E8M0_ZERO_CODE;
    }
}

/* ---- 6. k_dsv41_bf16_to_mxfp8 CPU Reference ---- */
void dsv41_e24a_bf16_to_mxfp8_cpu(const Dsv41Bf16ToMxfp8Args *a) {
    uint32_t K = a->K;
    uint32_t Kp = a->Kp ? a->Kp : K;
    uint32_t ld_in  = a->ld_in  ? a->ld_in  : K;
    uint32_t ld_out = a->ld_out ? a->ld_out : Kp;
    uint32_t ld_sc  = a->ld_sc  ? a->ld_sc  : (Kp / 32U);
    uint32_t nb_act = K / 32U;
    uint32_t nb_pad = Kp / 32U;
    int zero_src = ((a->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (a->in_bf16 == 0U);
    float *in_f32 = (float *)(uintptr_t)a->in_ptr;

    for (uint32_t m = 0; m < a->M; m++) {
        for (uint32_t b = 0; b < nb_act; b++) {
            float blk[32];
            for (uint32_t j = 0; j < 32U; j++) {
                size_t idx = (size_t)m * ld_in + b * 32U + j;
                float v = load_elem(a->in_ptr, idx, a->in_bf16);
                if (zero_src) in_f32[idx] = 0.0f;
                if (!a->in_bf16 && (a->flags & DSV41_E24A_FLAG_ROUND_BF16)) {
                    v = bf16_round_f32(v);
                }
                blk[j] = v;
            }
            quant_block32(blk,
                          a->out_fp8 + (size_t)m * ld_out + b * 32U,
                          a->out_sc + (size_t)m * ld_sc + b);
        }
        for (uint32_t b = nb_act; b < nb_pad; b++) {
            memset(a->out_fp8 + (size_t)m * ld_out + b * 32U, 0, 32U);
            a->out_sc[(size_t)m * ld_sc + b] = (uint8_t)DSV41_E24A_E8M0_ZERO_CODE;
        }
    }
}
