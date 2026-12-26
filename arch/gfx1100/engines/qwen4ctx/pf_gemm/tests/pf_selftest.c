// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// pf_selftest.c - CPU self-test of the float64 references (pf_ref.c). CPU only; no GPU.
//  1. block decoders == llama.cpp's own dequantize_row_* (extracted verbatim by ggml_xcheck_gen.py)
//     on random blocks of every in-memory weight format, within float rounding;
//  2. Q8_1 quantizer invariants (Plasm's math);
//  3. grouping reference invariants;
//  4. planted failures: one flipped weight bit and one wrong nibble order must be caught.
// Build: gcc -O2 -std=c11 -I<ggml dir> pf_selftest.c pf_ref.c ggml_xcheck.c -lm
#include "pf_ref.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ggml_ref_dequantize_row_q4_0(const void *x, float *y, int64_t k);
void ggml_ref_dequantize_row_q8_0(const void *x, float *y, int64_t k);
void ggml_ref_dequantize_row_q4_K(const void *x, float *y, int64_t k);
void ggml_ref_dequantize_row_q5_K(const void *x, float *y, int64_t k);
void ggml_ref_dequantize_row_q6_K(const void *x, float *y, int64_t k);
void ggml_ref_dequantize_row_iq4_xs(const void *x, float *y, int64_t k);

static uint32_t rnd(void) { return pf_rand_u32(); }
static float frand(float a, float b) { return pf_rand_f(a, b); }

static int check_decoders(int plant) {
    static const struct { int t; const char *n; void (*f)(const void *, float *, int64_t); } T[] = {
        {PF_Q4_0, "Q4_0", ggml_ref_dequantize_row_q4_0}, {PF_Q8_0, "Q8_0", ggml_ref_dequantize_row_q8_0},
        {PF_Q4_K, "Q4_K", ggml_ref_dequantize_row_q4_K}, {PF_Q5_K, "Q5_K", ggml_ref_dequantize_row_q5_K},
        {PF_Q6_K, "Q6_K", ggml_ref_dequantize_row_q6_K}, {PF_IQ4_XS, "IQ4_XS", ggml_ref_dequantize_row_iq4_xs}};
    const int K = 2048, R = 64;
    int fails = 0;
    for (size_t i = 0; i < sizeof T / sizeof T[0]; i++) {
        size_t rb = pf_row_bytes(T[i].t, K);
        uint8_t *w = malloc(rb * R), *w2 = malloc(rb * R);
        double *mine = malloc(sizeof(double) * K);
        float *ref = malloc(sizeof(float) * K);
        pf_rand_blocks(T[i].t, w, rb * R / pf_blk_bytes(T[i].t));
        memcpy(w2, w, rb * R);
        if (plant == 1) w2[rb * 3 + 17] ^= 0x10;   // one weight bit (row 3) only in our copy
        double maxe = 0, maxv = 0;
        long bad = 0;
        for (int r = 0; r < R; r++) {
            pf_dequant_row(T[i].t, w2 + r * rb, mine, K);
            T[i].f(w + r * rb, ref, K);
            if (plant == 2 && T[i].t == PF_Q4_0)      // wrong nibble order in the reference side
                for (int j = 0; j < K; j += 32)
                    for (int l = 0; l < 16; l++) { float a = ref[j + l]; ref[j + l] = ref[j + l + 16]; ref[j + l + 16] = a; }
            for (int k = 0; k < K; k++) {
                double e = fabs(mine[k] - ref[k]);
                double tol = 4e-7 * fabs(ref[k]) + 1e-9;
                if (e > tol) bad++;
                if (e > maxe) maxe = e;
                if (fabs(ref[k]) > maxv) maxv = fabs(ref[k]);
            }
        }
        printf("decode %-6s rows %d x K %d: max |pf - ggml| %.3e (max |w| %.3e), %ld over tolerance -> %s\n",
               T[i].n, R, K, maxe, maxv, bad, bad ? "FAIL" : "PASS");
        fails += bad != 0;
        free(w); free(w2); free(mine); free(ref);
    }
    return fails;
}

static int check_q8_1(void) {
    const int n = 4096;
    float *x = malloc(sizeof(float) * n);
    uint8_t *q = malloc(n / 32 * 40);
    double *d = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) x[i] = frand(-3, 3) * (i % 97 == 0 ? 40.0f : 1.0f);
    for (int i = 0; i < 32; i++) x[64 + i] = 0;     // all-zero block
    pf_quant_q8_1(x, q, n);
    pf_deq_q8_1(q, d, n);
    int bad = 0;
    for (int b = 0; b < n / 32; b++) {
        float db, sb;
        memcpy(&db, q + 40 * b, 4);
        memcpy(&sb, q + 40 * b + 4, 4);
        int sum = 0, mx = 0;
        for (int i = 0; i < 32; i++) {
            int v = (int8_t)q[40 * b + 8 + i];
            sum += v;
            if (abs(v) > mx) mx = abs(v);
            if (fabs(d[32 * b + i] - x[32 * b + i]) > 0.5001 * db + 1e-12) bad++;
        }
        if (db > 0 && mx != 127) bad++;
        if (sb != db * (float)sum) bad++;
    }
    printf("q8_1 quantizer: %d blocks, %d violations (|deq-x| <= d/2, max|q| = 127, s = d*sum q) -> %s\n",
           n / 32, bad, bad ? "FAIL" : "PASS");
    free(x); free(q); free(d);
    return bad != 0;
}

static int check_group(void) {
    const int C = 512;
    uint32_t *ids = malloc(4 * C * 8), *ei = malloc(4 * 512), *st = malloc(4 * C * 8), *ts = malloc(4 * C * 8);
    float *w = malloc(4 * C * 8), *sw = malloc(4 * C * 8);
    for (int t = 0; t < C; t++) {
        int used[256] = {0};
        for (int j = 0; j < 8; j++) {
            int e;
            do e = (t % 3 == 0) ? (int)(rnd() % 24) : (int)(rnd() % 256); while (used[e]);
            used[e] = 1;
            ids[t * 8 + j] = e;
            w[t * 8 + j] = frand(0, 1);
        }
    }
    pf_ref_group(ids, w, C, ei, st, sw, ts);
    int bad = 0;
    uint32_t tot = 0;
    for (int e = 0; e < 256; e++) {
        if (ei[2 * e] != tot) bad++;
        tot += ei[2 * e + 1];
        for (uint32_t s = ei[2 * e] + 1; s < ei[2 * e] + ei[2 * e + 1]; s++)
            if (st[s] <= st[s - 1]) bad++;
    }
    if (tot != (uint32_t)C * 8) bad++;
    for (int i = 0; i < C * 8; i++) {
        uint32_t s = ts[i];
        if (st[s] != (uint32_t)(i / 8) || sw[s] != w[i]) bad++;
    }
    // M-tile lists: the tiles follow each other through all slots, each inside its expert's slots, and only the
    // last tile of an expert is short
    uint32_t *tl = malloc(16 * C * 8);
    for (uint32_t bm = 16; bm <= 32; bm += 16) {
        int n = pf_ref_tiles(ei, (int)bm, tl);
        uint32_t row = 0;
        for (int i = 0; i < n; i++) {
            uint32_t e = tl[4 * i], r0 = tl[4 * i + 1], R = tl[4 * i + 2];
            uint32_t end = e < 256 ? ei[2 * e] + ei[2 * e + 1] : 0;
            if (e >= 256 || r0 != row || r0 < ei[2 * e] || !R || R > bm || r0 + R > end || (R < bm && r0 + R != end) ||
                tl[4 * i + 3])
                bad++;
            row += R;
        }
        if (row != (uint32_t)C * 8) bad++;
    }
    printf("group reference: C %d, %d violations (prefix offsets, ascending tokens, slot round trip, M-tile lists) -> %s\n",
           C, bad, bad ? "FAIL" : "PASS");
    free(ids); free(ei); free(st); free(ts); free(w); free(sw); free(tl);
    return bad != 0;
}

int main(void) {
    int f = 0;
    f += check_decoders(0);
    f += check_q8_1();
    f += check_group();
    printf("planted failure 1 (one weight bit flipped in our copy):\n");
    int p1 = check_decoders(1);
    printf("planted failure 2 (Q4_0 nibble halves swapped):\n");
    int p2 = check_decoders(2);
    int caught = p1 >= 1 && p2 >= 1;
    printf("SELFTEST %s: %d real failures; planted failures %s\n", (f == 0 && caught) ? "PASS" : "FAIL", f,
           caught ? "caught" : "NOT caught");
    return (f == 0 && caught) ? 0 : 1;
}
