// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* pf_cpu_test.c - CPU checks of the chunked-prefill math (no GPU).
 *
 * For each kernel: a float32 model in the kernel's operation order against the float64 reference, the
 * error budget the GPU harness (pf_gpu_check.c) applies, and planted failures that must exceed it.
 * GDN: the chunk order (pf_gdn_scan) must stay within 2x the decode order's (k_delta128) float64
 * distance, on the outputs before Q8_1 and on the final state, over a 50-token chunk + carry.
 * Build: cc -O2 -std=c11 -o pf_cpu_test pf_cpu_test.c -lm    Run: ./pf_cpu_test  (exit 0 = pass)
 */
#include "pf_ref.h"

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } \
                              else { printf("ok:   "); printf(__VA_ARGS__); printf("\n"); } } while (0)

typedef struct { float *qkv, *qkvz, *ba, dt[32], a[32], nrm[128]; float *S0; int n; } gdn_data_t;

static void gdn_gen(gdn_data_t *d, int n) {
    d->n = n;
    d->qkvz = malloc(sizeof(float) * (size_t)n * QKVZ_W);
    d->qkv = malloc(sizeof(float) * (size_t)n * QKV_W);
    d->ba = malloc(sizeof(float) * (size_t)n * 64);
    d->S0 = malloc(sizeof(float) * NHV * DH * DH);
    for (size_t i = 0; i < (size_t)n * QKVZ_W; i++) d->qkvz[i] = nrand(1.0f);
    for (int t = 0; t < n; t++) memcpy(d->qkv + (size_t)t * QKV_W, d->qkvz + (size_t)t * QKVZ_W, sizeof(float) * QKV_W);
    for (size_t i = 0; i < (size_t)n * 64; i++) d->ba[i] = nrand(1.0f);
    for (int h = 0; h < 32; h++) { d->dt[h] = (float)(urand() * 2 - 1); d->a[h] = -(float)exp(urand() * 3 - 1); }
    for (int j = 0; j < 128; j++) d->nrm[j] = (float)(0.5 + urand());
    for (size_t i = 0; i < NHV * DH * DH; i++) d->S0[i] = nrand(0.05f);
}

static void test_gdn(void) {
    gdn_data_t d;
    int n = 50;
    gdn_gen(&d, n);
    gdn_in_t in = {n, d.qkv, d.qkvz + 8192, QKVZ_W, d.ba, d.dt, d.a, d.nrm};
    size_t ns = NHV * DH * DH, ny = (size_t)n * 4096;
    double *S64 = malloc(8 * ns), *y64 = malloc(8 * ny);
    for (size_t i = 0; i < ns; i++) S64[i] = d.S0[i];
    gdn_ref64(&in, S64, y64, 0);
    float *S32[2], *y32[2];
    err_t ey[2], es[2];
    for (int o = 0; o < 2; o++) {
        S32[o] = malloc(4 * ns); y32[o] = malloc(4 * ny);
        memcpy(S32[o], d.S0, 4 * ns);
        /* chunk order runs as two chunks (37 + 13 tokens) with the state carried in memory */
        if (o == 1) {
            gdn_in_t a = in, b = in;
            a.n = 37; b.n = n - 37;
            b.qkv = in.qkv + (size_t)37 * QKV_W; b.z = in.z + (size_t)37 * QKVZ_W; b.ba = in.ba + 37 * 64;
            gdn_model32(&a, S32[o], y32[o], 1);
            gdn_model32(&b, S32[o], y32[o] + (size_t)37 * 4096, 1);
        } else gdn_model32(&in, S32[o], y32[o], 0);
        err_init(&ey[o]); err_init(&es[o]);
        for (size_t i = 0; i < ny; i++) err_add(&ey[o], y32[o][i], y64[i]);
        for (size_t i = 0; i < ns; i++) err_add(&es[o], S32[o][i], S64[i]);
    }
    printf("GDN n=%d: y rel max err decode-order %.3g chunk-order %.3g (l2 %.3g / %.3g); state %.3g / %.3g\n",
           n, err_rel(&ey[0]), err_rel(&ey[1]), err_l2(&ey[0]), err_l2(&ey[1]), err_rel(&es[0]), err_rel(&es[1]));
    double budget_y = 2 * err_rel(&ey[0]) + 1e-6, budget_s = 2 * err_rel(&es[0]) + 1e-6;
    CHECK(err_rel(&ey[1]) <= budget_y, "GDN chunk order: y within 2x decode-order error (%.3g <= %.3g)", err_rel(&ey[1]), budget_y);
    CHECK(err_rel(&es[1]) <= budget_s, "GDN chunk order: state within 2x decode-order error (%.3g <= %.3g)", err_rel(&es[1]), budget_s);
    /* Q8_1 epilogue of the chunk-order output against float64 */
    err_t eq; err_init(&eq);
    long badblk = 0;
    for (int t = 0; t < n; t++)
        for (int b = 0; b < 128; b++) {
            q8_1_t blk;
            q8_1_quant(y32[1] + (size_t)t * 4096 + b * 32, &blk);
            badblk += q8_1_check(&blk, y64 + (size_t)t * 4096 + b * 32, 1e-4, &eq) != 0;
        }
    CHECK(badblk == 0, "GDN Q8_1 epilogue: %ld bad blocks of %d (max |d*q - y| %.3g)", badblk, n * 128, eq.max_abs);
    /* planted failures: wrong k-head map, decay left off kv, v of the next token, lost state carry */
    const char *pname[] = {"", "hk = hv >> 1", "no decay on kv", "", "v of token t+1"};
    for (int p = 1; p <= 4; p++) {
        if (p == 3) continue;
        double *Sp = malloc(8 * ns), *yp = malloc(8 * ny);
        for (size_t i = 0; i < ns; i++) Sp[i] = d.S0[i];
        gdn_ref64(&in, Sp, yp, p);
        err_t e; err_init(&e);
        for (size_t i = 0; i < ny; i++) err_add(&e, yp[i], y64[i]);
        CHECK(err_rel(&e) > budget_y * 100, "GDN planted '%s' caught (rel err %.3g)", pname[p], err_rel(&e));
        free(Sp); free(yp);
    }
    {   /* lost carry: second chunk restarts from the initial state */
        float *Sp = malloc(4 * ns), *yp = malloc(4 * ny);
        memcpy(Sp, d.S0, 4 * ns);
        gdn_in_t a = in, b = in;
        a.n = 37; b.n = n - 37;
        b.qkv = in.qkv + (size_t)37 * QKV_W; b.z = in.z + (size_t)37 * QKVZ_W; b.ba = in.ba + 37 * 64;
        gdn_model32(&a, Sp, yp, 1);
        memcpy(Sp, d.S0, 4 * ns);
        gdn_model32(&b, Sp, yp + (size_t)37 * 4096, 1);
        err_t e; err_init(&e);
        for (size_t i = 0; i < ny; i++) err_add(&e, yp[i], y64[i]);
        CHECK(err_rel(&e) > budget_y * 100, "GDN planted 'state not carried across chunks' caught (rel err %.3g)", err_rel(&e));
        free(Sp); free(yp);
    }
    {   /* a one-step quantization error in one block must fail the Q8_1 check */
        q8_1_t blk; err_t e; err_init(&e);
        q8_1_quant(y32[1] + 5 * 32, &blk);
        blk.qs[7] += (blk.qs[7] < 126) ? 2 : -2;
        CHECK(q8_1_check(&blk, y64 + 5 * 32, 1e-4, &e) != 0, "GDN planted 'Q8_1 qs off by 2' caught");
    }
    free(S64); free(y64);
}

static void test_conv(void) {
    int n = 23;
    float *x = malloc(sizeof(float) * n * QKVZ_W), *w = malloc(sizeof(float) * 8192 * 4), st0[3 * 8192];
    for (int i = 0; i < n * QKVZ_W; i++) x[i] = nrand(1.0f);
    for (int i = 0; i < 8192 * 4; i++) w[i] = nrand(0.5f);
    for (int i = 0; i < 3 * 8192; i++) st0[i] = nrand(1.0f);
    double *st = malloc(8 * 3 * 8192), *out = malloc(8 * (size_t)n * 8192);
    for (int i = 0; i < 3 * 8192; i++) st[i] = st0[i];
    conv_ref64(n, x, QKVZ_W, st, w, out, 0);
    /* f32 model in pf_conv_c order, two chunks (9 + 14) with the state carry */
    float s32[3 * 8192];
    memcpy(s32, st0, sizeof(s32));
    err_t e, es; err_init(&e); err_init(&es);
    int cut = 9;
    for (int part = 0; part < 2; part++) {
        int t0 = part ? cut : 0, t1 = part ? n : cut;
        for (int c = 0; c < 8192; c++) {
            for (int t = t0; t < t1; t++) {
                float xm[4];
                for (int dd = 3; dd >= 0; dd--) {
                    int tt = t - dd;
                    xm[3 - dd] = tt >= t0 ? x[(size_t)tt * QKVZ_W + c] : s32[(3 + tt - t0) * 8192 + c];
                }
                const float *wc = w + (size_t)c * 4;
                float y = fmaf(wc[3], xm[3], fmaf(wc[2], xm[2], fmaf(wc[1], xm[1], wc[0] * xm[0])));
                y = y * (1.0f / (1.0f + exp2f(y * -1.442695041f)));
                err_add(&e, y, out[(size_t)t * 8192 + c]);
            }
            float ns[3];
            for (int k = 0; k < 3; k++) {
                int idx = (t1 - t0) - 3 + k;
                ns[k] = idx >= 0 ? x[(size_t)(t0 + idx) * QKVZ_W + c] : s32[((t1 - t0) + k) * 8192 + c];
            }
            for (int k = 0; k < 3; k++) s32[k * 8192 + c] = ns[k];
        }
    }
    for (int i = 0; i < 3 * 8192; i++) err_add(&es, s32[i], st[i]);
    CHECK(err_rel(&e) < 1e-5 && es.max_abs == 0, "conv k=4: rel err %.3g, state carry exact (max %.3g)", err_rel(&e), es.max_abs);
    double *outp = malloc(8 * (size_t)n * 8192);
    for (int i = 0; i < 3 * 8192; i++) st[i] = st0[i];
    conv_ref64(n, x, QKVZ_W, st, w, outp, 1);
    err_t ep; err_init(&ep);
    for (size_t i = 0; i < (size_t)n * 8192; i++) err_add(&ep, outp[i], out[i]);
    CHECK(err_rel(&ep) > 1e-3, "conv planted 'taps reversed' caught (rel err %.3g)", err_rel(&ep));
    free(x); free(w); free(st); free(out); free(outp);
}

static uint16_t f2h(float f) {   /* round-to-nearest f32 -> f16, normal range only */
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000; int e = ((u >> 23) & 255) - 127 + 15; uint32_t m = u & 0x7fffff;
    if (e <= 0) return (uint16_t)s;
    uint32_t r = (uint32_t)(e << 10) | (m >> 13);
    if ((m & 0x1fff) > 0x1000 || ((m & 0x1fff) == 0x1000 && (r & 1))) r++;
    return (uint16_t)(s | r);
}

static void test_ple(void) {
    int n = 13;
    size_t R = (size_t)n * 8192;
    float *gated = malloc(4 * R), *normed = malloc(4 * R), *hid0 = malloc(4 * R), h0[9 * 8192];
    uint16_t *w16 = malloc(2 * 8192 * 4);
    for (size_t i = 0; i < R; i++) { gated[i] = nrand(1); normed[i] = nrand(1); hid0[i] = nrand(1); }
    for (int i = 0; i < 9 * 8192; i++) h0[i] = nrand(1);
    for (int i = 0; i < 8192 * 4; i++) w16[i] = f2h(nrand(0.5f));
    double *hid = malloc(8 * R), *hist = malloc(8 * 9 * 8192), *hidp = malloc(8 * R);
    for (size_t i = 0; i < R; i++) hid[i] = hidp[i] = hid0[i];
    for (int i = 0; i < 9 * 8192; i++) hist[i] = h0[i];
    ple_conv_ref64(n, hid, gated, normed, hist, w16, 0);
    /* f32 model in pf_misc_ple_conv order */
    err_t e; err_init(&e);
    for (int c = 0; c < 8192; c++) {
        float w[4];
        for (int k = 0; k < 4; k++) { uint16_t u = w16[c * 4 + k]; int ex = (u >> 10) & 31, m = u & 1023;
            w[k] = (float)((u & 0x8000 ? -1 : 1) * (ex ? ldexp(m + 1024, ex - 25) : ldexp(m, -24))); }
        for (int t = 0; t < n; t++) {
            float xs[4];
            int dd[4] = {9, 6, 3, 0};
            for (int k = 0; k < 4; k++) { int tt = t - dd[k]; xs[k] = tt >= 0 ? normed[(size_t)tt * 8192 + c] : h0[(9 + tt) * 8192 + c]; }
            float y = fmaf(w[3], xs[3], fmaf(w[2], xs[2], fmaf(w[1], xs[1], w[0] * xs[0])));
            y = y * (1.0f / (1.0f + exp2f(y * -1.442695041f)));
            float h = (hid0[(size_t)t * 8192 + c] + gated[(size_t)t * 8192 + c]) + y;
            err_add(&e, h, hid[(size_t)t * 8192 + c]);
        }
    }
    CHECK(err_rel(&e) < 1e-5, "PLE conv (k=4, dil 3, hist 9): rel err %.3g", err_rel(&e));
    double *histp = malloc(8 * 9 * 8192);
    for (int i = 0; i < 9 * 8192; i++) histp[i] = h0[i];
    ple_conv_ref64(n, hidp, gated, normed, histp, w16, 1);
    err_t ep; err_init(&ep);
    for (size_t i = 0; i < R; i++) err_add(&ep, hidp[i], hid[i]);
    CHECK(err_rel(&ep) > 1e-3, "PLE conv planted 'dilation 1' caught (rel err %.3g)", err_rel(&ep));
    /* PLE gate */
    float *key = malloc(4 * R), *qry = malloc(4 * R), *val = malloc(4 * (size_t)n * 2048);
    for (size_t i = 0; i < R; i++) { key[i] = nrand(1); qry[i] = nrand(1); }
    for (size_t i = 0; i < (size_t)n * 2048; i++) val[i] = nrand(1);
    double *g64 = malloc(8 * R), *gp = malloc(8 * R);
    ple_gate_ref64(n, key, qry, val, g64, 0);
    ple_gate_ref64(n, key, qry, val, gp, 1);
    err_t eg, egp; err_init(&eg); err_init(&egp);
    for (int t = 0; t < n; t++)
        for (int c = 0; c < 4; c++) {
            float s = 0;
            for (int i = 0; i < 2048; i++) s = fmaf(key[(size_t)t * 8192 + c * 2048 + i], qry[(size_t)t * 8192 + c * 2048 + i], s);
            s *= 0.0220970869f;
            float mag = fmaxf(fabsf(s), 1e-6f); mag = mag * (1.0f / sqrtf(mag));
            float gt = s == 0 ? 0.5f : 1.0f / (1.0f + exp2f((s < 0 ? -mag : mag) * -1.442695041f));
            for (int i = 0; i < 2048; i++) err_add(&eg, val[(size_t)t * 2048 + i] * gt, g64[(size_t)t * 8192 + c * 2048 + i]);
        }
    for (size_t i = 0; i < R; i++) err_add(&egp, gp[i], g64[i]);
    CHECK(err_rel(&eg) < 1e-4, "PLE gate: rel err %.3g", err_rel(&eg));
    CHECK(err_rel(&egp) > 1e-2, "PLE gate planted 'value of row 0' caught (rel err %.3g)", err_rel(&egp));
}

static void test_attn(void) {
    int n = 9, pos0 = 40, P = pos0 + n;
    float *q = malloc(4 * (size_t)n * 4096), *g = malloc(4 * (size_t)n * 4096);
    float *kc = malloc(4 * (size_t)P * 512), *vc = malloc(4 * (size_t)P * 512);
    for (size_t i = 0; i < (size_t)n * 4096; i++) { q[i] = nrand(1); g[i] = nrand(1); }
    for (size_t i = 0; i < (size_t)P * 512; i++) { kc[i] = nrand(1); vc[i] = nrand(1); }
    double *o64 = malloc(8 * (size_t)n * 4096), *op = malloc(8 * (size_t)n * 4096);
    attn_ref64(n, pos0, q, kc, vc, g, 0.0625, o64, 0);
    /* f32 model: online softmax in exp2 form (pf_misc_attn_dense / k_gqa_gate_fast) */
    err_t e; err_init(&e);
    for (int t = 0; t < n; t++)
        for (int h = 0; h < 16; h++) {
            int kvh = h >> 3;
            float m = -6.338253e29f, l = 0, o[256] = {0};
            for (int p = 0; p <= pos0 + t; p++) {
                float s = 0;
                for (int d = 0; d < 256; d++) s = fmaf(q[(size_t)t * 4096 + h * 256 + d], kc[(size_t)p * 512 + kvh * 256 + d], s);
                s *= 0.0625f;
                float nm = fmaxf(m, s), al = exp2f((m - nm) * 1.442695041f), pe = exp2f((s - nm) * 1.442695041f);
                l = l * al + pe; m = nm;
                for (int d = 0; d < 256; d++) o[d] = fmaf(pe, vc[(size_t)p * 512 + kvh * 256 + d], o[d] * al);
            }
            for (int d = 0; d < 256; d++) {
                float gg = g[(size_t)t * 4096 + h * 256 + d];
                err_add(&e, o[d] * (1.0f / l) * (1.0f / (1.0f + exp2f(gg * -1.442695041f))), o64[(size_t)t * 4096 + h * 256 + d]);
            }
        }
    CHECK(err_rel(&e) < 1e-4, "dense causal GQA + gate: rel err %.3g", err_rel(&e));
    for (int p = 1; p <= 2; p++) {
        attn_ref64(n, pos0, q, kc, vc, g, 0.0625, op, p);
        err_t ep; err_init(&ep);
        for (size_t i = 0; i < (size_t)n * 4096; i++) err_add(&ep, op[i], o64[i]);
        CHECK(err_rel(&ep) > 1e-2, "attention planted '%s' caught (rel err %.3g)", p == 1 ? "not causal" : "kv head = h & 1", err_rel(&ep));
    }
}

int main(void) {
    test_gdn();
    test_conv();
    test_ple();
    test_attn();
    printf(fails ? "PF CPU TESTS FAILED (%d)\n" : "PF CPU TESTS PASS\n", fails);
    return fails != 0;
}
