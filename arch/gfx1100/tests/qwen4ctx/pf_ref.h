// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* pf_ref.h - float64 references and float32 order models for the chunked-prefill kernels.
 *
 * Shapes are the Qwen4-35B-A3B constants. Layouts match the kernels' kernargs (gen_pf.py) and the
 * engine's per-token activation strides (prefill_qwen4.inc):
 *   qkv_conv row 8192 f32 (Q[2048] | K[2048] | V[4096]); QKVZ row 12288 f32 (qkv 8192 | z 4096);
 *   ba row 64 f32 (beta[32] | alpha[32]); GDN state [32][128][128] (i = k index rows, j = v index);
 *   Q8_1 block = f32 d, f32 s, int8 qs[32] (40 B).
 * The f32 models reproduce the instruction order of Plasm's decode kernel (k_delta128: LDS tree sums,
 * one accumulator) and of pf_gdn_scan (DPP wave sums, 4 accumulators). They set the error budget: the
 * GPU chunk kernel must be no farther from float64 than about the decode order is.
 */
#ifndef PF_REF_H
#define PF_REF_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NHV 32
#define NHK 16
#define DH 128
#define QKV_W 8192
#define QKVZ_W 12288

/* ---------------------------------------------------------------- rng */
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static inline double urand(void) {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
    return (double)(rng_s >> 11) * (1.0 / 9007199254740992.0);
}
static inline float nrand(float sd) {
    double u1 = urand() + 1e-12, u2 = urand();
    return (float)(sd * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* ---------------------------------------------------------------- error metrics */
typedef struct { double max_abs, max_ref, l2_err, l2_ref; long n_bad; } err_t;
static inline void err_init(err_t *e) { memset(e, 0, sizeof(*e)); }
static inline void err_add(err_t *e, double got, double ref) {
    double d = fabs(got - ref);
    if (!(d == d)) d = INFINITY;                     /* NaN counts as infinite error */
    if (d > e->max_abs) e->max_abs = d;
    if (fabs(ref) > e->max_ref) e->max_ref = fabs(ref);
    e->l2_err += d * d; e->l2_ref += ref * ref;
}
static inline double err_rel(const err_t *e) { return e->max_ref > 0 ? e->max_abs / e->max_ref : e->max_abs; }
static inline double err_l2(const err_t *e) { return e->l2_ref > 0 ? sqrt(e->l2_err / e->l2_ref) : sqrt(e->l2_err); }

/* ---------------------------------------------------------------- Q8_1 */
typedef struct { float d, s; int8_t qs[32]; } q8_1_t;
_Static_assert(sizeof(q8_1_t) == 40, "Q8_1 block is 40 bytes");

/* Quantize like WAVE32_QUANT_Q8_1 (f32). */
static inline void q8_1_quant(const float *x, q8_1_t *b) {
    float amax = 0;
    for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float d = amax * 0.0078740157f;                  /* 0x3c010204 */
    float inv = amax > 0 ? 127.0f * (1.0f / amax) : 0.0f;
    float sum = 0;
    for (int i = 0; i < 32; i++) {
        float q = rintf(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        b->qs[i] = (int8_t)q; sum += q;
    }
    b->d = d; b->s = d * sum;
}

/* Check a Q8_1 block against float64 values: each d*q within half a step (plus 0.2% of the step and a
 * relative slack for the f32 path), d within 1e-3 relative of amax/127, s consistent with qs. */
static inline int q8_1_check(const q8_1_t *b, const double *ref, double slack_rel, err_t *e) {
    double amax = 0;
    for (int i = 0; i < 32; i++) if (fabs(ref[i]) > amax) amax = fabs(ref[i]);
    double dref = amax / 127.0;
    int bad = 0;
    if (fabs(b->d - dref) > 1e-3 * dref + 1e-30) bad++;
    double sum = 0;
    for (int i = 0; i < 32; i++) {
        double x = (double)b->d * b->qs[i];
        err_add(e, x, ref[i]);
        if (fabs(x - ref[i]) > 0.502 * dref + slack_rel * amax + 1e-30) bad++;
        sum += b->qs[i];
    }
    if (fabs(b->s - b->d * sum) > 1e-5 * fabs(b->d) * 32 * 127 + 1e-30) bad++;
    e->n_bad += bad;
    return bad;
}

/* ---------------------------------------------------------------- GDN */
typedef struct {
    int n;                       /* tokens */
    const float *qkv;            /* n x 8192 (qkv_conv rows) */
    const float *z;              /* row stride zs floats */
    int zs;
    const float *ba;             /* n x 64 */
    const float *dt_bias, *ssm_a, *ssm_norm;
} gdn_in_t;

static inline double sigm(double x) { return 1.0 / (1.0 + exp(-x)); }

/* float64 reference: per-token sequential math of k_delta128. S: [32][128][128] in/out; y: n x 4096 */
static void gdn_ref64(const gdn_in_t *in, double *S, double *y, int plant) {
    double qn[DH], kn[DH], kv[DH], o[DH];
    for (int t = 0; t < in->n; t++) {
        const float *row = in->qkv + (size_t)t * QKV_W;
        for (int hv = 0; hv < NHV; hv++) {
            int hk = plant == 1 ? (hv >> 1) : (hv & 15);
            const float *q = row + hk * DH, *k = row + 2048 + hk * DH;
            const float *v = row + 4096 + hv * DH;
            if (plant == 4 && t + 1 < in->n) v = in->qkv + (size_t)(t + 1) * QKV_W + 4096 + hv * DH;
            double sq = 0, sk = 0;
            for (int i = 0; i < DH; i++) { sq += (double)q[i] * q[i]; sk += (double)k[i] * k[i]; }
            double rq = 1.0 / sqrt(sq + 1e-6) / sqrt(128.0), rk = 1.0 / sqrt(sk + 1e-6);
            for (int i = 0; i < DH; i++) { qn[i] = q[i] * rq; kn[i] = k[i] * rk; }
            double beta = in->ba[(size_t)t * 64 + hv], alpha = in->ba[(size_t)t * 64 + 32 + hv];
            double x = alpha + in->dt_bias[hv];
            double sp = x > 20.0 ? x : log1p(exp(x));
            double g = exp((double)in->ssm_a[hv] * sp), b = sigm(beta);
            double *Sh = S + (size_t)hv * DH * DH;
            for (int j = 0; j < DH; j++) {
                double a = 0;
                for (int i = 0; i < DH; i++) a += Sh[i * DH + j] * kn[i];
                kv[j] = a;
            }
            for (int j = 0; j < DH; j++) {
                double d = plant == 2 ? (v[j] - kv[j]) * b : (v[j] - g * kv[j]) * b;
                double a = 0;
                for (int i = 0; i < DH; i++) {
                    double s = Sh[i * DH + j] * g + kn[i] * d;
                    Sh[i * DH + j] = s;
                    a += s * qn[i];
                }
                o[j] = a;
            }
            double ss = 0;
            for (int j = 0; j < DH; j++) ss += o[j] * o[j];
            double r = 1.0 / sqrt(ss / 128.0 + 1e-6);
            for (int j = 0; j < DH; j++)
                y[(size_t)t * 4096 + hv * DH + j] =
                    o[j] * r * in->ssm_norm[j] * sigm(in->z[(size_t)t * in->zs + hv * DH + j]);
        }
    }
}

/* 32-lane wave sum in pf_gdn_scan's order (quad 1, quad 2, row_ror 4, row_ror 8, permlanex16). */
static float wave_sum_dpp(const float *v32) {
    float a[32], b[32];
    memcpy(a, v32, sizeof(a));
    for (int l = 0; l < 32; l++) b[l] = a[l ^ 1] + a[l];
    for (int l = 0; l < 32; l++) a[l] = b[l ^ 2] + b[l];
    for (int l = 0; l < 32; l++) b[l] = a[(l & 16) | ((l - 4) & 15)] + a[l];
    for (int l = 0; l < 32; l++) a[l] = b[(l & 16) | ((l - 8) & 15)] + b[l];
    return a[0] + a[16];
}
/* 128-thread LDS tree sum (k_delta128 LDS_SUM_128: stride 64, 32, ..., 1). */
static float lds_sum_128(const float *v) {
    float a[128];
    memcpy(a, v, sizeof(a));
    for (int s = 64; s > 0; s >>= 1)
        for (int l = 0; l < s; l++) a[l] = a[l] + a[l + s];
    return a[0];
}

/* float32 order models. order 0 = k_delta128 (decode), 1 = pf_gdn_scan (chunk). y_pre: n x 4096 */
static void gdn_model32(const gdn_in_t *in, float *S, float *y, int order) {
    float qn[DH], kn[DH], tmp[DH], lane[32], o[DH];
    for (int t = 0; t < in->n; t++) {
        const float *row = in->qkv + (size_t)t * QKV_W;
        for (int hv = 0; hv < NHV; hv++) {
            int hk = hv & 15;
            const float *q = row + hk * DH, *k = row + 2048 + hk * DH, *v = row + 4096 + hv * DH;
            float sq, sk;
            if (order == 0) {
                for (int i = 0; i < DH; i++) tmp[i] = q[i] * q[i];
                sq = lds_sum_128(tmp);
                for (int i = 0; i < DH; i++) tmp[i] = k[i] * k[i];
                sk = lds_sum_128(tmp);
            } else {
                for (int l = 0; l < 32; l++)
                    lane[l] = fmaf(q[4*l+3], q[4*l+3], fmaf(q[4*l+2], q[4*l+2], fmaf(q[4*l+1], q[4*l+1], q[4*l] * q[4*l])));
                sq = wave_sum_dpp(lane);
                for (int l = 0; l < 32; l++)
                    lane[l] = fmaf(k[4*l+3], k[4*l+3], fmaf(k[4*l+2], k[4*l+2], fmaf(k[4*l+1], k[4*l+1], k[4*l] * k[4*l])));
                sk = wave_sum_dpp(lane);
            }
            float rq = (1.0f / sqrtf(sq + 1e-6f)) * 0.08838835f, rk = 1.0f / sqrtf(sk + 1e-6f);
            for (int i = 0; i < DH; i++) { qn[i] = q[i] * rq; kn[i] = k[i] * rk; }
            float beta = in->ba[(size_t)t * 64 + hv], alpha = in->ba[(size_t)t * 64 + 32 + hv];
            float b = 1.0f / (1.0f + exp2f(beta * -1.442695041f));
            float x = in->dt_bias[hv] + alpha;
            float sp = 20.0f < x ? x : log2f(1.0f + exp2f(x * 1.442695041f)) * 0.693147182f;
            float g = exp2f((in->ssm_a[hv] * sp) * 1.442695041f);
            float *Sh = S + (size_t)hv * DH * DH;
            for (int j = 0; j < DH; j++) {
                float kv, acc[4] = {0, 0, 0, 0};
                if (order == 0) { kv = 0; for (int i = 0; i < DH; i++) kv = fmaf(Sh[i*DH+j], kn[i], kv); }
                else { for (int i = 0; i < DH; i++) acc[i & 3] = fmaf(kn[i], Sh[i*DH+j], acc[i & 3]);
                       kv = (acc[0] + acc[1]) + (acc[2] + acc[3]); }
                float d = (v[j] - kv * g) * b;
                float oa[4] = {0, 0, 0, 0}, oo = 0;
                for (int i = 0; i < DH; i++) {
                    float s = fmaf(kn[i], d, Sh[i*DH+j] * g);
                    Sh[i*DH+j] = s;
                    if (order == 0) oo = fmaf(s, qn[i], oo); else oa[i & 3] = fmaf(qn[i], s, oa[i & 3]);
                }
                o[j] = order == 0 ? oo : (oa[0] + oa[1]) + (oa[2] + oa[3]);
            }
            float ss;
            if (order == 0) { for (int j = 0; j < DH; j++) tmp[j] = o[j] * o[j]; ss = lds_sum_128(tmp); }
            else {
                float p[4];
                for (int w = 0; w < 4; w++) { for (int l = 0; l < 32; l++) lane[l] = o[32*w+l] * o[32*w+l]; p[w] = wave_sum_dpp(lane); }
                ss = ((p[0] + p[1]) + p[2]) + p[3];
            }
            float r = 1.0f / sqrtf(ss * 0.0078125f + 1e-6f);
            for (int j = 0; j < DH; j++) {
                float zz = in->z[(size_t)t * in->zs + hv * DH + j];
                float sg = 1.0f / (1.0f + exp2f(zz * -1.442695041f));
                y[(size_t)t * 4096 + hv * DH + j] = ((o[j] * r) * in->ssm_norm[j]) * sg;
            }
        }
    }
}

/* ---------------------------------------------------------------- GDN conv (k = 4) */
/* x rows: stride xs floats (QKVZ: 12288), first 8192 used; state [3][8192] oldest first; w [8192][4] */
static void conv_ref64(int n, const float *x, int xs, double *state, const float *w, double *out, int plant) {
    for (int c = 0; c < 8192; c++) {
        double win[3] = {state[c], state[8192 + c], state[16384 + c]};
        for (int t = 0; t < n; t++) {
            double xt = x[(size_t)t * xs + c];
            const float *wc = w + (size_t)c * 4;
            double y = plant == 1 ? wc[2] * win[0] + wc[1] * win[1] + wc[0] * win[2] + wc[3] * xt
                                  : wc[0] * win[0] + wc[1] * win[1] + wc[2] * win[2] + wc[3] * xt;
            out[(size_t)t * 8192 + c] = y * sigm(y);
            win[0] = win[1]; win[1] = win[2]; win[2] = xt;
        }
        state[c] = win[0]; state[8192 + c] = win[1]; state[16384 + c] = win[2];
    }
}

/* ---------------------------------------------------------------- PLE conv (k = 4, dil 3, hist 9) */
static void ple_conv_ref64(int n, double *hidden, const float *gated, const float *normed, double *hist,
                           const uint16_t *w16, int plant) {
    for (int c = 0; c < 8192; c++) {
        double h[9];
        for (int k = 0; k < 9; k++) h[k] = hist[k * 8192 + c];
        double w[4];
        for (int k = 0; k < 4; k++) {
            uint16_t u = w16[(size_t)c * 4 + k];
            int e = (u >> 10) & 31, m = u & 1023;
            double f = e == 0 ? ldexp(m, -24) : e == 31 ? INFINITY : ldexp(m + 1024, e - 25);
            w[k] = (u & 0x8000) ? -f : f;
        }
        int dil = plant == 1 ? 1 : 3;
        for (int t = 0; t < n; t++) {
            double xt = normed[(size_t)t * 8192 + c];
            double y = w[0] * h[9 - 3 * dil] + w[1] * h[9 - 2 * dil] + w[2] * h[9 - dil] + w[3] * xt;
            hidden[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + y * sigm(y);
            for (int k = 0; k < 8; k++) h[k] = h[k + 1];
            h[8] = xt;
        }
        for (int k = 0; k < 9; k++) hist[k * 8192 + c] = h[k];
    }
}

/* ---------------------------------------------------------------- PLE gate */
static void ple_gate_ref64(int n, const float *key, const float *query, const float *value, double *gated, int plant) {
    for (int t = 0; t < n; t++)
        for (int c = 0; c < 4; c++) {
            const float *kk = key + (size_t)t * 8192 + c * 2048, *qq = query + (size_t)t * 8192 + c * 2048;
            double s = 0;
            for (int i = 0; i < 2048; i++) s += (double)kk[i] * qq[i];
            s /= sqrt(2048.0);
            double mag = sqrt(fmax(fabs(s), 1e-6));
            double gate = s == 0 ? 0.5 : sigm(s < 0 ? -mag : mag);
            const float *v = value + (size_t)(plant == 1 ? 0 : t) * 2048;
            for (int i = 0; i < 2048; i++) gated[(size_t)t * 8192 + c * 2048 + i] = v[i] * gate;
        }
}

/* ---------------------------------------------------------------- dense causal GQA + gate */
/* q, gate, out rows: 16 x 256 per token; cache [pos][2][256]; row t attends 0 .. pos0 + t */
static void attn_ref64(int n, int pos0, const float *q, const float *kc, const float *vc, const float *gate,
                       double scale, double *out, int plant) {
    double *sc = malloc(sizeof(double) * (pos0 + n));
    for (int t = 0; t < n; t++)
        for (int h = 0; h < 16; h++) {
            int kvh = plant == 2 ? (h & 1) : (h >> 3);
            int len = plant == 1 ? pos0 + n : pos0 + t + 1;
            const float *qq = q + (size_t)t * 4096 + h * 256;
            double m = -INFINITY, l = 0;
            for (int p = 0; p < len; p++) {
                const float *kk = kc + (size_t)p * 512 + kvh * 256;
                double s = 0;
                for (int d = 0; d < 256; d++) s += (double)qq[d] * kk[d];
                sc[p] = s * scale;
                if (sc[p] > m) m = sc[p];
            }
            for (int p = 0; p < len; p++) l += exp(sc[p] - m);
            for (int d = 0; d < 256; d++) {
                double a = 0;
                for (int p = 0; p < len; p++) a += exp(sc[p] - m) * vc[(size_t)p * 512 + kvh * 256 + d];
                out[(size_t)t * 4096 + h * 256 + d] = a / l * sigm(gate[(size_t)t * 4096 + h * 256 + d]);
            }
        }
    free(sc);
}

#endif
