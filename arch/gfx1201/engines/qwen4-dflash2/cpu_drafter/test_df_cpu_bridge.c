// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include "dflash2_cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Deterministic synthetic embedder & top-16 LM head mock for 100% reproducible ABI verification
static void mock_embed_token(int tok_id, float *dst_f32_2048) {
    uint32_t s = (uint32_t)tok_id * 2654435761u + 0x9E3779B9u;
    for (int i = 0; i < DF_CPU_HIDDEN_SIZE; ++i) {
        s = s * 1664525u + 1013904223u;
        dst_f32_2048[i] = ((float)(int32_t)(s >> 8) / 8388608.0f) * 0.15f;
    }
}

static int mock_lmhead_topk16(const float *h_out_7x2048,
                              int32_t *top16_ids_7x16,
                              float *top16_logits_7x16) {
    for (int t = 0; t < DF_CPU_DRAFT_TOKS; ++t) {
        const float *h = h_out_7x2048 + (size_t)t * DF_CPU_HIDDEN_SIZE;
        double acc = 0.0;
        for (int i = 0; i < DF_CPU_HIDDEN_SIZE; ++i) acc += h[i] * (double)((i & 7) - 3);
        int32_t base_id = (int32_t)(fabs(acc) * 100.0) % (DF_CPU_VOCAB_SIZE - 32);
        for (int k = 0; k < DF_CPU_SEL_TOPK; ++k) {
            top16_ids_7x16[t * DF_CPU_SEL_TOPK + k] = base_id + k * 2;
            top16_logits_7x16[t * DF_CPU_SEL_TOPK + k] = 12.0f - 0.35f * (float)k + 0.01f * (float)t;
        }
    }
    return 0;
}

static void fill_taps(float *buf, int n_tok, uint32_t seed) {
    uint32_t s = seed;
    size_t n = (size_t)n_tok * DF_CPU_TAPS_DIM;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(int32_t)(s >> 8) / 8388608.0f) * 0.25f;
    }
}

int main(void) {
    df_cpu_bridge_set_hooks(mock_embed_token, mock_lmhead_topk16);

    float *taps0 = (float *)aligned_alloc(64, 8 * DF_CPU_TAPS_DIM * sizeof(float));
    float *taps1 = (float *)aligned_alloc(64, 5 * DF_CPU_TAPS_DIM * sizeof(float));
    float *taps2 = (float *)aligned_alloc(64, 4 * DF_CPU_TAPS_DIM * sizeof(float));
    fill_taps(taps0, 8, 0x1111u);
    fill_taps(taps1, 5, 0x2222u);
    fill_taps(taps2, 4, 0x3333u);

    // 1. Error checks
    int dummy[7];
    if (df_cpu_draft_b8(NULL, 4, 0, -1, NULL) >= 0) {
        fprintf(stderr, "FAIL: expected error on NULL taps with n_acc>0\n"); return 1;
    }
    if (df_cpu_draft_b8(taps0, 9, 0, -1, NULL) >= 0) {
        fprintf(stderr, "FAIL: expected error on n_acc>8\n"); return 1;
    }

    // 2. Prefill absorb-only chunks (anchor_tok == -1, draft_out_7 == NULL)
    if (df_cpu_draft_b8(taps0, 8, 0, -1, NULL) != 0) {
        fprintf(stderr, "FAIL: prefill chunk 0 failed\n"); return 1;
    }
    if (df_cpu_draft_b8(taps1, 5, 8, -1, NULL) != 0) {
        fprintf(stderr, "FAIL: prefill chunk 1 failed\n"); return 1;
    }

    // 3. First decode step immediately after prefill (n_acc == 0, pos0 == 13)
    int bridge_out_step0[7] = {0};
    if (df_cpu_draft_b8(NULL, 0, 13, 1234, bridge_out_step0) != 0) {
        fprintf(stderr, "FAIL: decode step 0 (n_acc=0) failed\n"); return 1;
    }

    // 4. Second decode step with n_acc == 4 at pos0 == 13, anchor at pos 17
    int bridge_out_step1[7] = {0};
    if (df_cpu_draft_b8(taps2, 4, 13, 5678, bridge_out_step1) != 0) {
        fprintf(stderr, "FAIL: decode step 1 (n_acc=4) failed\n"); return 1;
    }

    // 5. Reference comparison using direct low-level API
    df_cpu_reset_kv();
    df_cpu_absorb(taps0, 0, 8);
    df_cpu_absorb(taps1, 8, 5);

    float emb8[8 * DF_CPU_HIDDEN_SIZE];
    float h_out[7 * DF_CPU_HIDDEN_SIZE];
    float hp_out[7 * DF_CPU_SEL_RANK];
    int32_t t16_ids[7 * 16];
    float t16_vals[7 * 16];
    int ref_step0[7] = {0}, ref_step1[7] = {0};

    mock_embed_token(1234, emb8);
    for (int i = 1; i < 8; ++i) mock_embed_token(DF_CPU_MASK_TOK_ID, emb8 + i * DF_CPU_HIDDEN_SIZE);
    df_cpu_forward_b8(emb8, 13, h_out, hp_out);
    mock_lmhead_topk16(h_out, t16_ids, t16_vals);
    df_cpu_select_tokens(hp_out, t16_ids, t16_vals, 1234, ref_step0);

    df_cpu_absorb(taps2, 13, 4);
    mock_embed_token(5678, emb8);
    df_cpu_forward_b8(emb8, 17, h_out, hp_out);
    mock_lmhead_topk16(h_out, t16_ids, t16_vals);
    df_cpu_select_tokens(hp_out, t16_ids, t16_vals, 5678, ref_step1);

    for (int i = 0; i < 7; ++i) {
        if (bridge_out_step0[i] != ref_step0[i] || bridge_out_step1[i] != ref_step1[i]) {
            fprintf(stderr, "FAIL: mismatch at i=%d: s0(%d vs %d) s1(%d vs %d)\n",
                    i, bridge_out_step0[i], ref_step0[i], bridge_out_step1[i], ref_step1[i]);
            return 1;
        }
    }

    printf("PASS: df_cpu_bridge matches DRAFTER_ABI.md 100%% (step0[0..2]=%d,%d,%d; step1[0..2]=%d,%d,%d)\n",
           bridge_out_step0[0], bridge_out_step0[1], bridge_out_step0[2],
           bridge_out_step1[0], bridge_out_step1[1], bridge_out_step1[2]);
    (void)dummy;
    df_cpu_bridge_shutdown();
    free(taps0); free(taps1); free(taps2);
    return 0;
}
