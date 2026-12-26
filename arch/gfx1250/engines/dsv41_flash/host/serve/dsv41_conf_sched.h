// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* DSpark confidence-scheduled verification (DSpark paper Algorithm 1, the "Hardware-Aware Prefix
 * Scheduler"): prefix lengths from the calibrated confidences (early stop on, the paper's default),
 * host-side, header only, no allocation.
 *
 * Input: per-request confidence logits z[r][j] for draft positions j = 0..4 (B_DCONF of a verify step).
 * c = clamp(sigmoid(z / T_j), 1e-6, 1 - 1e-6); survival a[r][j] = prod_{i<=j} c[r][i]. Admit the global
 * top-m survivals (prefix order holds, since a is non-increasing in j). Theta(m) = (R + sum of the top m)
 * * SPS(R + m). m* = the first m with Theta(m + 1) <= Theta(m), else all. ell[r] = admitted positions of
 * request r; its next verify is 1 + ell[r] rows.
 * Greedy verification is exact for any width, so the width only changes speed. */
#ifndef DSV41_CONF_SCHED_H
#define DSV41_CONF_SCHED_H
#include <math.h>
#include <stdint.h>

#define CS_GAMMA 5
#define CS_MAX_R 64
#define CS_SPS_N 1025

/* SPS(B) in steps/s from a weight-read model of the c16 step: a fixed part plus a cost per
 * distinct routed expert, with E(B) = 384 (1 - (1 - 6/384)^B) distinct experts for B rows. */
static inline void cs_sps_model(float *sps, uint32_t n, double fixed_us, double expert_us) {
    for (uint32_t b = 0; b < n; ++b) {
        const double e = 384.0 * (1.0 - pow(1.0 - 6.0 / 384.0, (double)b));
        sps[b] = (float)(1e6 / (fixed_us + expert_us * e));
    }
}

/* From calibrated probabilities c[R][CS_GAMMA] (after confidence calibration). base: other rows
 * expected in the same step (prefill), so B = base + R + m; base 0 is the plain schedule. Returns 0, or -1 on bad
 * arguments. */
static inline int cs_schedule_probs(const float *cp, uint32_t R, uint32_t base, const float *sps, uint32_t sps_n,
                                    uint32_t *ell) {
    if (!cp || !ell || !sps || !sps_n || R > CS_MAX_R) return -1;
    if (!R) return 0;
    const uint32_t N = R * CS_GAMMA;
    float a[CS_MAX_R * CS_GAMMA];
    uint16_t idx[CS_MAX_R * CS_GAMMA];
    for (uint32_t r = 0; r < R; ++r) {
        float run = 1.0f;
        for (uint32_t j = 0; j < CS_GAMMA; ++j) {
            float c = cp[r * CS_GAMMA + j];
            if (!(c >= 1e-6f)) c = 1e-6f;          /* also catches NaN */
            if (c > 1.0f - 1e-6f) c = 1.0f - 1e-6f;
            run *= c;
            a[r * CS_GAMMA + j] = run;
        }
    }
    /* descending by survival; ties by flat index (only exact ties can differ from torch.sort) */
    for (uint32_t i = 0; i < N; ++i) idx[i] = (uint16_t)i;
    for (uint32_t i = 1; i < N; ++i) {   /* insertion sort: N <= 320 */
        const uint16_t v = idx[i];
        uint32_t k = i;
        while (k && (a[idx[k - 1]] < a[v] || (a[idx[k - 1]] == a[v] && idx[k - 1] > v))) { idx[k] = idx[k - 1]; --k; }
        idx[k] = v;
    }
    const uint32_t last = sps_n - 1;
    if (base > last) base = last;
    float cum = 0.0f, prev = (float)R * sps[base + R < last ? base + R : last];
    uint32_t m_star = N;
    for (uint32_t m = 1; m <= N; ++m) {
        cum += a[idx[m - 1]];                       /* torch: tau = R + cumsum(sorted) */
        const uint32_t b = base + R + m < last ? base + R + m : last;
        const float th = ((float)R + cum) * sps[b];
        if (th <= prev) { m_star = m - 1; break; }
        prev = th;
    }
    for (uint32_t r = 0; r < R; ++r) ell[r] = 0;
    for (uint32_t m = 0; m < m_star; ++m) ell[idx[m] / CS_GAMMA]++;
    return 0;
}

/* From the B_DCONF logits z[R][CS_GAMMA]: c = sigmoid(z / T_j) (T: CS_GAMMA STS temperatures or NULL). */
static inline int cs_schedule(const float *z, uint32_t R, uint32_t base, const float *temps, const float *sps,
                              uint32_t sps_n, uint32_t *ell) {
    if (!z || R > CS_MAX_R) return -1;
    if (temps) for (int q = 0; q < CS_GAMMA; ++q) if (!(temps[q] > 0.0f)) return -1;   /* also NaN */
    float c[CS_MAX_R * CS_GAMMA];
    for (uint32_t i = 0; i < R * CS_GAMMA; ++i) c[i] = 1.0f / (1.0f + expf(-z[i] / (temps ? temps[i % CS_GAMMA] : 1.0f)));
    return cs_schedule_probs(c, R, base, sps, sps_n, ell);
}
#endif
