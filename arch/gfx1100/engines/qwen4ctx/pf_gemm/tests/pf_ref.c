// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// pf_ref.c - float64 references for the qwen4 prefill matrix kernels. See pf_ref.h.
// Block layouts follow ggml/src/ggml-common.h and the dequantize_row_* functions of
// ggml/src/ggml-quants.c (llama.cpp 3a4d3041): Q4_0 {f16 d; u8 qs[16]}, Q8_0 {f16 d; i8 qs[32]},
// Q4_K {f16 d, dmin; u8 scales[12]; u8 qs[128]}, Q5_K {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]},
// Q6_K {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d}, IQ4_XS {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]}.
#include "pf_ref.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

static const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

int pf_blk_vals(int t) {
    switch (t) {
    case PF_Q4_0: case PF_Q8_0: return 32;
    case PF_Q4_K: case PF_Q5_K: case PF_Q6_K: case PF_IQ4_XS: return 256;
    default: return 1;
    }
}
int pf_blk_bytes(int t) {
    switch (t) {
    case PF_Q4_0: return 18; case PF_Q8_0: return 34; case PF_Q4_K: return 144; case PF_Q5_K: return 176;
    case PF_Q6_K: return 210; case PF_IQ4_XS: return 136; case PF_BF16: return 2; default: return 4;
    }
}
size_t pf_row_bytes(int t, int k) { return (size_t)(k / pf_blk_vals(t)) * pf_blk_bytes(t); }

double pf_f16(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexp((double)(m | 1024), e - 25);
    return s ? -v : v;
}
double pf_bf16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
uint16_t pf_f32_to_f16(float f) {
    // round to nearest even (test data only)
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int e = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (e >= 31) return (uint16_t)(s | 0x7C00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        int sh = 14 - e;
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(s | r);
    }
    uint32_t r = m >> 13, rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
    uint32_t out = ((uint32_t)e << 10) + r;
    return (uint16_t)(s | out);
}

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

static void get_scale_min_k4(int j, const uint8_t *q, int *d, int *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

void pf_dequant_row(int t, const void *row, double *y, int k) {
    const uint8_t *p = (const uint8_t *)row;
    int nb = k / pf_blk_vals(t);
    for (int i = 0; i < nb; i++) {
        const uint8_t *b = p + (size_t)i * pf_blk_bytes(t);
        switch (t) {
        case PF_Q4_0: {
            double d = pf_f16(rd16(b));
            for (int j = 0; j < 16; j++) {
                y[j] = d * ((b[2 + j] & 0xF) - 8);
                y[j + 16] = d * ((b[2 + j] >> 4) - 8);
            }
            y += 32;
        } break;
        case PF_Q8_0: {
            double d = pf_f16(rd16(b));
            for (int j = 0; j < 32; j++) y[j] = d * (int8_t)b[2 + j];
            y += 32;
        } break;
        case PF_Q4_K: case PF_Q5_K: {
            double d = pf_f16(rd16(b)), dmin = pf_f16(rd16(b + 2));
            const uint8_t *sc = b + 4;
            const uint8_t *qh = b + 16;
            const uint8_t *ql = b + (t == PF_Q4_K ? 16 : 48);
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                int s1, m1, s2, m2;
                get_scale_min_k4(is + 0, sc, &s1, &m1);
                get_scale_min_k4(is + 1, sc, &s2, &m2);
                for (int l = 0; l < 32; l++) {
                    int q1 = ql[l] & 0xF, q2 = ql[l] >> 4;
                    if (t == PF_Q5_K) {
                        q1 += (qh[l] >> is & 1) << 4;
                        q2 += (qh[l] >> (is + 1) & 1) << 4;
                    }
                    y[l] = d * s1 * q1 - dmin * m1;
                    y[l + 32] = d * s2 * q2 - dmin * m2;
                }
                y += 64;
                ql += 32;
                is += 2;
            }
        } break;
        case PF_Q6_K: {
            const uint8_t *ql = b, *qh = b + 128;
            const int8_t *sc = (const int8_t *)(b + 192);
            double d = pf_f16(rd16(b + 208));
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        } break;
        case PF_IQ4_XS: {
            double d = pf_f16(rd16(b));
            uint16_t sh = rd16(b + 2);
            const uint8_t *sl = b + 4, *qs = b + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
                double dl = d * (ls - 32);
                for (int j = 0; j < 16; j++) {
                    y[j] = dl * kvalues_iq4nl[qs[j] & 0xF];
                    y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32;
                qs += 16;
            }
        } break;
        case PF_BF16:
            *y++ = pf_bf16(rd16(b));
            break;
        default: {
            float f;
            memcpy(&f, b, 4);
            *y++ = f;
        }
        }
    }
}

void pf_quant_q8_1(const float *x, uint8_t *out, int n) {
    for (int b = 0; b < n / 32; b++) {
        const float *v = x + 32 * b;
        uint8_t *o = out + 40 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
        float d = amax * 0x1.020408p-7f;            // 0x3C010204 = (1/127)f
        float inv = amax > 0.0f ? (1.0f / amax) * 127.0f : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < 32; i++) {
            float q = rintf(v[i] * inv);
            q = fminf(127.0f, q);
            q = fmaxf(-127.0f, q);
            sum += q;
            o[8 + i] = (uint8_t)(int8_t)q;
        }
        float s = d * sum;
        memcpy(o, &d, 4);
        memcpy(o + 4, &s, 4);
    }
}

void pf_deq_q8_1(const uint8_t *in, double *out, int n) {
    for (int b = 0; b < n / 32; b++) {
        float d;
        memcpy(&d, in + 40 * b, 4);
        for (int i = 0; i < 32; i++) out[32 * b + i] = (double)d * (int8_t)in[40 * b + 8 + i];
    }
}

static void mm_core(const uint8_t *X, int C, int K, int type, const uint8_t *W, int N, double *Y, int ldy, int absv) {
    double *xd = malloc(sizeof(double) * (size_t)K * C);
    double *wd = malloc(sizeof(double) * K);
    size_t xrow = (size_t)K / 32 * 40, wrow = pf_row_bytes(type, K);
    for (int m = 0; m < C; m++) pf_deq_q8_1(X + m * xrow, xd + (size_t)m * K, K);
    for (int n = 0; n < N; n++) {
        pf_dequant_row(type, W + n * wrow, wd, K);
        for (int m = 0; m < C; m++) {
            const double *xr = xd + (size_t)m * K;
            double s = 0;
            if (absv)
                for (int k = 0; k < K; k++) s += fabs(xr[k] * wd[k]);
            else
                for (int k = 0; k < K; k++) s += xr[k] * wd[k];
            Y[(size_t)m * ldy + n] = s;
        }
    }
    free(xd);
    free(wd);
}

void pf_ref_mm_q8(const uint8_t *X, int C, int K, int type, const uint8_t *W, int N, double *Y, int ldy) {
    mm_core(X, C, K, type, W, N, Y, ldy, 0);
}
void pf_ref_mm_q8_abs(const uint8_t *X, int C, int K, int type, const uint8_t *W, int N, double *B, int ldy) {
    mm_core(X, C, K, type, W, N, B, ldy, 1);
}

void pf_ref_mm_bf16(const float *X, int C, int K, const uint16_t *W, int N, double *Y, int ldy) {
    for (int n = 0; n < N; n++)
        for (int m = 0; m < C; m++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)X[(size_t)m * K + k] * pf_bf16(W[(size_t)n * K + k]);
            Y[(size_t)m * ldy + n] = s;
        }
}

void pf_ref_swiglu(const double *G, const double *U, int C, int N, double *Hd) {
    for (size_t i = 0; i < (size_t)C * N; i++) Hd[i] = G[i] / (1.0 + exp(-G[i])) * U[i];
}

void pf_ref_group(const uint32_t *ids, const float *w, int C, uint32_t *einfo, uint32_t *slot_tok, float *slot_w,
                  uint32_t *tok_slot) {
    uint32_t cnt[256] = {0}, off[256], fill[256] = {0};
    for (int i = 0; i < C * 8; i++) cnt[ids[i]]++;
    uint32_t acc = 0;
    for (int e = 0; e < 256; e++) {
        off[e] = acc;
        acc += cnt[e];
        einfo[2 * e] = off[e];
        einfo[2 * e + 1] = cnt[e];
    }
    for (int t = 0; t < C; t++)
        for (int j = 0; j < 8; j++) {
            uint32_t e = ids[t * 8 + j];
            uint32_t s = off[e] + fill[e]++;
            slot_tok[s] = (uint32_t)t;
            slot_w[s] = w[t * 8 + j];
            tok_slot[t * 8 + j] = s;
        }
}

int pf_ref_tiles(const uint32_t *einfo, int bm, uint32_t *tiles) {
    int n = 0;
    for (uint32_t e = 0; e < 256; e++) {
        uint32_t off = einfo[2 * e], cnt = einfo[2 * e + 1];
        for (uint32_t r = 0; r < cnt; r += (uint32_t)bm, n++) {
            tiles[4 * n] = e;
            tiles[4 * n + 1] = off + r;
            tiles[4 * n + 2] = cnt - r < (uint32_t)bm ? cnt - r : (uint32_t)bm;
            tiles[4 * n + 3] = 0;
        }
    }
    return n;
}

// ---- deterministic test data (shared by pf_selftest.c and pf_gpu.c)
static uint64_t pf_rs = 0x9E3779B97F4A7C15ull;
void pf_rand_seed(uint64_t s) { pf_rs = s ? s : 1; }
uint32_t pf_rand_u32(void) {
    pf_rs ^= pf_rs << 13; pf_rs ^= pf_rs >> 7; pf_rs ^= pf_rs << 17;
    return (uint32_t)(pf_rs >> 11);
}
float pf_rand_f(float a, float b) { return a + (b - a) * (pf_rand_u32() & 0xFFFFFF) / 16777216.0f; }
static void put16(uint8_t *p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }

// random but well-formed blocks: random quants, finite f16 scales in a model-like range
void pf_rand_blocks(int t, uint8_t *p, size_t nblk) {
    int bb = pf_blk_bytes(t);
    for (size_t i = 0; i < nblk; i++) {
        uint8_t *b = p + i * bb;
        for (int j = 0; j < bb; j++) b[j] = pf_rand_u32() & 0xFF;
        switch (t) {
        case PF_Q4_0: case PF_Q8_0: put16(b, pf_f32_to_f16(pf_rand_f(-0.02f, 0.02f))); break;
        case PF_IQ4_XS: put16(b, pf_f32_to_f16(pf_rand_f(-0.0005f, 0.0005f))); break;
        case PF_Q4_K: case PF_Q5_K:
            put16(b, pf_f32_to_f16(pf_rand_f(1e-4f, 4e-3f)));
            put16(b + 2, pf_f32_to_f16(pf_rand_f(1e-4f, 4e-3f)));
            break;
        case PF_Q6_K: put16(b + 208, pf_f32_to_f16(pf_rand_f(1e-4f, 2e-3f))); break;
        case PF_BF16: { float f = pf_rand_f(-0.05f, 0.05f); uint32_t u; memcpy(&u, &f, 4); put16(b, (uint16_t)(u >> 16)); } break;
        }
    }
}
