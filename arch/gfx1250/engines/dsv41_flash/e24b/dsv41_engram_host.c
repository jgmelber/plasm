/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24b/dsv41_engram_host.c
 * DeepSeek-V4.1-Flash E2-4b Engram CPU Host Library (Freestanding C99)
 *
 * Strictly CPU-only (nm -u clean: ZERO kfd/dri/hip/amdgpu symbols):
 *   - dsv41_engram_init_spec      (L1/L14 primes, offsets, exact odd multipliers)
 *   - dsv41_engram_hash_batch     (non-destructive rolling XOR hash, DEAD=-1 barrier)
 *   - dsv41_engram_hash_batch_i64 (int64_t variant)
 *   - dsv41_engram_commit         (exact speculative history[3] commit/rollback)
 *   - dsv41_engram_premultiply_gw (BF16 q_weight * k_weight -> FP32 gw [4, 5120])
 *   - dsv41_engram_cpu_gather     (fast CPU host gather; rejects 0xFF scales)
 *   - dsv41_engram_gate_cpu_ref   (exact FP32/BF16 signed-sqrt sigmoid gate ref)
 * ============================================================================ */

#include "dsv41_engram_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)(u >> 16);
}

static int is_prime_i64(int64_t n) {
    int64_t d;
    if (n < 2) return 0;
    if (n == 2 || n == 3) return 1;
    if ((n & 1) == 0 || (n % 3) == 0) return 0;
    for (d = 5; d * d <= n; d += 6) {
        if ((n % d) == 0 || (n % (d + 2)) == 0) return 0;
    }
    return 1;
}

int dsv41_engram_init_spec(int layer_id, int32_t pad_id, Dsv41EngramSpec *spec) {
    int64_t all_primes[48];
    int64_t cand;
    int64_t acc;
    int found = 0;
    int base_idx;
    int i;

    if (!spec) return -1;
    if (layer_id != DSV41_ENGRAM_LAYER_1 && layer_id != DSV41_ENGRAM_LAYER_14) return -1;
    if (pad_id < 0 || pad_id >= DSV41_ENGRAM_COMP_VOCAB_SIZE) return -1;

    /* Find first 48 distinct ascending primes >= 16,000,000 (matches engram.py & golden_math.py) */
    cand = DSV41_ENGRAM_VOCAB_START;
    while (found < 48) {
        if (is_prime_i64(cand)) {
            all_primes[found++] = cand;
        }
        cand++;
    }

    base_idx = (layer_id == DSV41_ENGRAM_LAYER_1) ? 0 : 24;
    acc = 0;
    for (i = 0; i < (int)DSV41_ENGRAM_N_COLS; ++i) {
        int64_t p = all_primes[base_idx + i];
        spec->primes[i] = p;
        spec->offsets[i] = acc;
        acc += p;
    }
    spec->total_rows = acc;
    spec->layer_id = (int32_t)layer_id;
    spec->pad_id = pad_id;

    if (layer_id == DSV41_ENGRAM_LAYER_1) {
        /* np.random.default_rng(10007 * 1) */
        if ((uint64_t)spec->total_rows != DSV41_ENGRAM_N_EMB_L1) return -1;
        spec->mult[0] = 76632096046245LL;
        spec->mult[1] = 4839876093313LL;
        spec->mult[2] = 35959672319349LL;
        spec->mult[3] = 73987337458391LL;
    } else {
        /* np.random.default_rng(10007 * 14) */
        if ((uint64_t)spec->total_rows != DSV41_ENGRAM_N_EMB_L14) return -1;
        spec->mult[0] = 67716810739261LL;
        spec->mult[1] = 51510806800915LL;
        spec->mult[2] = 30921347202721LL;
        spec->mult[3] = 82619226485591LL;
    }

    return 0;
}

static int hash_token_row(const Dsv41EngramSpec *spec,
                          const Dsv41EngramState *state,
                          const int32_t *comp_tokens,
                          uint32_t m,
                          int64_t row_out[24]) {
    uint64_t vals[4];
    uint64_t rolling;
    int blocked = 0;
    uint32_t shift;
    uint32_t w;

    for (shift = 0; shift < DSV41_ENGRAM_MAX_NGRAM; ++shift) {
        uint32_t comb_idx = 3U + m - shift;
        int32_t tok = (comb_idx < 3U) ? state->history[comb_idx] : comp_tokens[comb_idx - 3U];
        if (tok < DSV41_ENGRAM_DEAD_TOKEN || tok >= DSV41_ENGRAM_COMP_VOCAB_SIZE) {
            return -1;
        }
        if (tok == DSV41_ENGRAM_DEAD_TOKEN) {
            blocked = 1;
        }
        vals[shift] = (uint64_t)(blocked ? spec->pad_id : tok);
    }

    /* All vals[i] >= 0 and vals[i] * mult[i] <= INT64_MAX (sign bit 0), so uint64_t
     * XOR and modulo are bit-identical to Python/PyTorch int64 arithmetic. */
    rolling = vals[0] * (uint64_t)spec->mult[0];
    for (w = 0; w < DSV41_ENGRAM_N_WIDTHS; ++w) {
        uint32_t h;
        rolling ^= vals[w + 1U] * (uint64_t)spec->mult[w + 1U];
        for (h = 0; h < DSV41_ENGRAM_N_HEADS; ++h) {
            uint32_t col = w * DSV41_ENGRAM_N_HEADS + h;
            uint64_t p = (uint64_t)spec->primes[col];
            row_out[col] = (int64_t)(rolling % p) + spec->offsets[col];
        }
    }
    return 0;
}

int dsv41_engram_hash_batch(const Dsv41EngramSpec *spec,
                            const Dsv41EngramState *state,
                            const int32_t *comp_tokens,
                            uint32_t M,
                            int32_t *row_ids_out) {
    uint32_t m;
    if (!spec || !state) return -1;
    if (M == 0U) return 0;
    if (!comp_tokens || !row_ids_out) return -1;

    for (m = 0; m < M; ++m) {
        int64_t tmp[24];
        uint32_t c;
        if (hash_token_row(spec, state, comp_tokens, m, tmp) != 0) return -1;
        for (c = 0; c < DSV41_ENGRAM_N_COLS; ++c) {
            row_ids_out[(size_t)m * DSV41_ENGRAM_N_COLS + c] = (int32_t)tmp[c];
        }
    }
    return 0;
}

int dsv41_engram_hash_batch_i64(const Dsv41EngramSpec *spec,
                                const Dsv41EngramState *state,
                                const int32_t *comp_tokens,
                                uint32_t M,
                                int64_t *row_ids_out) {
    uint32_t m;
    if (!spec || !state) return -1;
    if (M == 0U) return 0;
    if (!comp_tokens || !row_ids_out) return -1;

    for (m = 0; m < M; ++m) {
        if (hash_token_row(spec, state, comp_tokens, m,
                           row_ids_out + (size_t)m * DSV41_ENGRAM_N_COLS) != 0) {
            return -1;
        }
    }
    return 0;
}

int dsv41_engram_commit(Dsv41EngramState *state,
                        const int32_t *comp_tokens,
                        uint32_t M,
                        uint32_t n_accepted) {
    int32_t next_h[3];
    uint32_t k;

    if (!state) return -1;
    if (n_accepted > M) return -1;
    if (n_accepted > 0U && !comp_tokens) return -1;

    for (k = 0; k < 3U; ++k) {
        uint32_t comb_idx = n_accepted + k;
        if (comb_idx < 3U) {
            next_h[k] = state->history[comb_idx];
        } else {
            int32_t tok = comp_tokens[comb_idx - 3U];
            if (tok < DSV41_ENGRAM_DEAD_TOKEN || tok >= DSV41_ENGRAM_COMP_VOCAB_SIZE) {
                return -1;
            }
            next_h[k] = tok;
        }
    }
    state->history[0] = next_h[0];
    state->history[1] = next_h[1];
    state->history[2] = next_h[2];
    return 0;
}

void dsv41_engram_premultiply_gw(const uint16_t *q_w,
                                 const uint16_t *k_w,
                                 float *gw_out) {
    size_t i;
    const size_t n = (size_t)DSV41_ENGRAM_HC_MULT * (size_t)DSV41_ENGRAM_HIDDEN;
    if (!q_w || !k_w || !gw_out) return;
    for (i = 0; i < n; ++i) {
        gw_out[i] = bf16_to_f32(q_w[i]) * bf16_to_f32(k_w[i]);
    }
}

int dsv41_engram_cpu_gather(const Dsv41EngramGatherArgs *a) {
    uint32_t m;
    const int is_i64 = (a && (a->flags & DSV41_ENGRAM_FLAG_ROW_IDS_I64)) ? 1 : 0;

    if (!a) return -1;
    if (a->M == 0U) return 0;
    if (!a->row_ids || !a->out_x || !a->out_xs) return -1;

    for (m = 0; m < a->M; ++m) {
        uint32_t col;
        for (col = 0; col < DSV41_ENGRAM_N_COLS; ++col) {
            const size_t idx = (size_t)m * DSV41_ENGRAM_N_COLS + col;
            const int64_t row_id = is_i64
                ? ((const int64_t *)a->row_ids)[idx]
                : (int64_t)((const int32_t *)a->row_ids)[idx];
            uint8_t *dst_x  = a->out_x  + (idx << 8);
            uint8_t *dst_xs = a->out_xs + (idx << 3);

            if (row_id < 0 || (uint64_t)row_id >= a->total_rows) {
                memset(dst_x, 0x00, DSV41_ENGRAM_HEAD_DIM);
                memset(dst_xs, (int)DSV41_ENGRAM_E8M0_NEUTRAL, DSV41_ENGRAM_HEAD_SCALES);
            } else {
                const uint8_t *src_w;
                const uint8_t *src_s;
                uint32_t b;
                if (!a->table_w || !a->table_s) return -1;
                src_w = a->table_w + ((uint64_t)row_id << 8);
                src_s = a->table_s + ((uint64_t)row_id << 3);
                for (b = 0; b < DSV41_ENGRAM_HEAD_SCALES; ++b) {
                    if (src_s[b] == DSV41_ENGRAM_E8M0_NAN) {
                        return -2; /* reject 0xFF NaN E8M0 scale */
                    }
                }
                memcpy(dst_x, src_w, DSV41_ENGRAM_HEAD_DIM);
                memcpy(dst_xs, src_s, DSV41_ENGRAM_HEAD_SCALES);
            }
        }
    }
    return 0;
}

static float load_kv_elem(const void *kv, size_t idx, uint32_t kv_is_f32) {
    if (kv_is_f32) {
        return ((const float *)kv)[idx];
    }
    return bf16_to_f32(((const uint16_t *)kv)[idx]);
}

void dsv41_engram_gate_cpu_ref(const Dsv41EngramGateArgs *a) {
    uint32_t m;
    if (!a || a->M == 0U || !a->s_in || !a->kv || !a->gw || !a->s_out) return;

    for (m = 0; m < a->M; ++m) {
        const int active = (a->token_mask == NULL) ? 1 : (a->token_mask[m] != 0U);
        const size_t kv_base  = (size_t)m * DSV41_ENGRAM_WKV_OUT;
        const size_t val_base = kv_base + (size_t)DSV41_ENGRAM_HC_MULT * DSV41_ENGRAM_HIDDEN;
        uint32_t k;

        for (k = 0; k < DSV41_ENGRAM_HC_MULT; ++k) {
            const size_t s_base   = ((size_t)m * DSV41_ENGRAM_HC_MULT + k) * DSV41_ENGRAM_HIDDEN;
            const size_t key_base = kv_base + (size_t)k * DSV41_ENGRAM_HIDDEN;
            const size_t gw_base  = (size_t)k * DSV41_ENGRAM_HIDDEN;
            uint32_t d;

            if (!active) {
                if (a->s_out != a->s_in) {
                    memcpy(a->s_out + s_base, a->s_in + s_base,
                           DSV41_ENGRAM_HIDDEN * sizeof(uint16_t));
                }
                continue;
            }

            {
                float sum_h2 = 0.0f;
                float sum_k2 = 0.0f;
                float sum_hgk = 0.0f;
                float rstd_h, rstd_k, dot, abs_dot, mag, sg, gate;

                for (d = 0; d < DSV41_ENGRAM_HIDDEN; ++d) {
                    const float h   = bf16_to_f32(a->s_in[s_base + d]);
                    const float key = load_kv_elem(a->kv, key_base + d, a->kv_is_f32);
                    const float w   = a->gw[gw_base + d];
                    sum_h2  += h * h;
                    sum_k2  += key * key;
                    sum_hgk += (h * w) * key;
                }

                rstd_h = 1.0f / sqrtf(sum_h2 * DSV41_ENGRAM_INV_H_F32 + DSV41_ENGRAM_RMS_EPS_F32);
                rstd_k = 1.0f / sqrtf(sum_k2 * DSV41_ENGRAM_INV_H_F32 + DSV41_ENGRAM_RMS_EPS_F32);
                dot = sum_hgk * (rstd_h * rstd_k) * DSV41_ENGRAM_INV_SQRT_H_F32;
                abs_dot = fabsf(dot);
                mag = sqrtf((abs_dot > DSV41_ENGRAM_CLAMP_MIN_F32) ? abs_dot : DSV41_ENGRAM_CLAMP_MIN_F32);
                sg = (dot < 0.0f) ? -mag : mag;
                if (sg >= 0.0f) {
                    gate = 1.0f / (1.0f + expf(-sg));
                } else {
                    float eg = expf(sg);
                    gate = eg / (1.0f + eg);
                }

                for (d = 0; d < DSV41_ENGRAM_HIDDEN; ++d) {
                    const float h = bf16_to_f32(a->s_in[s_base + d]);
                    const float v = load_kv_elem(a->kv, val_base + d, a->kv_is_f32);
                    a->s_out[s_base + d] = f32_to_bf16_rne(h + gate * v);
                }
            }
        }
    }
}
