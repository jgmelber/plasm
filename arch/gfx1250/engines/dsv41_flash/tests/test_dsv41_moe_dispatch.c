// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/tests/test_dsv41_moe_dispatch.c
 * CPU-only unit tests for Dsv41Moe ABI, compact task-list builder, and
 * kernel-exact W4A8 GU/DN CPU reference (K=576 unpadded == K=640 padded).
 * ============================================================================ */

#include "../kernels/dsv41_moe_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;

#define CHECK(cond, msg) do {                                                \
    if (!(cond)) {                                                           \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
        exit(1);                                                             \
    }                                                                        \
    g_pass++;                                                                \
} while (0)

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void test_abi_layout(void) {
    CHECK(sizeof(Dsv41MoeTask) == 208, "sizeof(Dsv41MoeTask) == 208");
    CHECK(offsetof(Dsv41MoeTask, expert_id) == 0x00, "task.expert_id == 0x00");
    CHECK(offsetof(Dsv41MoeTask, n_toks) == 0x04, "task.n_toks == 0x04");
    CHECK(offsetof(Dsv41MoeTask, slot_id) == 0x08, "task.slot_id == 0x08");
    CHECK(offsetof(Dsv41MoeTask, flags) == 0x0C, "task.flags == 0x0C");
    CHECK(offsetof(Dsv41MoeTask, tok_indices) == 0x10, "task.tok_indices == 0x10");
    CHECK(offsetof(Dsv41MoeTask, tok_weights) == 0x50, "task.tok_weights == 0x50");
    CHECK(offsetof(Dsv41MoeTask, pick_indices) == 0x90, "task.pick_indices == 0x90");

    CHECK(sizeof(Dsv41MoeGuArgs) == 112, "sizeof(Dsv41MoeGuArgs) == 112");
    CHECK(offsetof(Dsv41MoeGuArgs, x_fp8) == 0x00, "gu.x_fp8");
    CHECK(offsetof(Dsv41MoeGuArgs, x_scale) == 0x08, "gu.x_scale");
    CHECK(offsetof(Dsv41MoeGuArgs, w1_fp4) == 0x10, "gu.w1_fp4");
    CHECK(offsetof(Dsv41MoeGuArgs, w1_scale) == 0x18, "gu.w1_scale");
    CHECK(offsetof(Dsv41MoeGuArgs, w3_fp4) == 0x20, "gu.w3_fp4");
    CHECK(offsetof(Dsv41MoeGuArgs, w3_scale) == 0x28, "gu.w3_scale");
    CHECK(offsetof(Dsv41MoeGuArgs, task_list) == 0x30, "gu.task_list");
    CHECK(offsetof(Dsv41MoeGuArgs, out_mid_fp8) == 0x38, "gu.out_mid_fp8");
    CHECK(offsetof(Dsv41MoeGuArgs, out_mid_scale) == 0x40, "gu.out_mid_scale");
    CHECK(offsetof(Dsv41MoeGuArgs, n_tasks) == 0x48, "gu.n_tasks");
    CHECK(offsetof(Dsv41MoeGuArgs, H) == 0x4C, "gu.H");
    CHECK(offsetof(Dsv41MoeGuArgs, I_local) == 0x50, "gu.I_local");
    CHECK(offsetof(Dsv41MoeGuArgs, mid_k_stride) == 0x54, "gu.mid_k_stride");
    CHECK(offsetof(Dsv41MoeGuArgs, mid_s_stride) == 0x58, "gu.mid_s_stride");
    CHECK(offsetof(Dsv41MoeGuArgs, exp_w_stride) == 0x5C, "gu.exp_w_stride");
    CHECK(offsetof(Dsv41MoeGuArgs, exp_s_stride) == 0x60, "gu.exp_s_stride");
    CHECK(offsetof(Dsv41MoeGuArgs, flags) == 0x64, "gu.flags");
    CHECK(offsetof(Dsv41MoeGuArgs, n_tasks_ptr) == 0x68, "gu.n_tasks_ptr");

    CHECK(sizeof(Dsv41MoeDnArgs) == 176, "sizeof(Dsv41MoeDnArgs) == 176");
    CHECK(offsetof(Dsv41MoeDnArgs, mid_fp8) == 0x00, "dn.mid_fp8");
    CHECK(offsetof(Dsv41MoeDnArgs, mid_scale) == 0x08, "dn.mid_scale");
    CHECK(offsetof(Dsv41MoeDnArgs, w2_fp4) == 0x10, "dn.w2_fp4");
    CHECK(offsetof(Dsv41MoeDnArgs, w2_scale) == 0x18, "dn.w2_scale");
    CHECK(offsetof(Dsv41MoeDnArgs, task_list) == 0x20, "dn.task_list");
    CHECK(offsetof(Dsv41MoeDnArgs, out_ptr) == 0x28, "dn.out_ptr");
    CHECK(offsetof(Dsv41MoeDnArgs, n_tasks) == 0x30, "dn.n_tasks");
    CHECK(offsetof(Dsv41MoeDnArgs, H) == 0x34, "dn.H");
    CHECK(offsetof(Dsv41MoeDnArgs, I_local) == 0x38, "dn.I_local");
    CHECK(offsetof(Dsv41MoeDnArgs, mid_k_stride) == 0x3C, "dn.mid_k_stride");
    CHECK(offsetof(Dsv41MoeDnArgs, mid_s_stride) == 0x40, "dn.mid_s_stride");
    CHECK(offsetof(Dsv41MoeDnArgs, exp_w_stride) == 0x44, "dn.exp_w_stride");
    CHECK(offsetof(Dsv41MoeDnArgs, exp_s_stride) == 0x48, "dn.exp_s_stride");
    CHECK(offsetof(Dsv41MoeDnArgs, out_mode) == 0x4C, "dn.out_mode");
    CHECK(offsetof(Dsv41MoeDnArgs, w2_row_bytes) == 0x50, "dn.w2_row_bytes");
    CHECK(offsetof(Dsv41MoeDnArgs, w2_s_row_bytes) == 0x54, "dn.w2_s_row_bytes");
    CHECK(offsetof(Dsv41MoeDnArgs, n_tasks_ptr) == 0x58, "dn.n_tasks_ptr");
    CHECK(offsetof(Dsv41MoeDnArgs, push_add2_ptr) == 0x60, "dn.push_add2_ptr");
    CHECK(offsetof(Dsv41MoeDnArgs, push_counters_ptr) == 0x68, "dn.push_counters_ptr");
    CHECK(offsetof(Dsv41MoeDnArgs, push_err_ptr) == 0x70, "dn.push_err_ptr");
    CHECK(offsetof(Dsv41MoeDnArgs, push_dst) == 0x78, "dn.push_dst[0]");
    CHECK(offsetof(Dsv41MoeDnArgs, push_n_dst) == 0x98, "dn.push_n_dst");
    CHECK(offsetof(Dsv41MoeDnArgs, push_flags) == 0x9C, "dn.push_flags");
    CHECK(offsetof(Dsv41MoeDnArgs, push_M) == 0xA0, "dn.push_M");
    CHECK(offsetof(Dsv41MoeDnArgs, push_dst_ld) == 0xA4, "dn.push_dst_ld");
    CHECK(offsetof(Dsv41MoeDnArgs, _push_pad) == 0xA8, "dn._push_pad");

    CHECK(DSV41_MOE_TASK_FLAG_SHARED_FP8 == 1U, "DSV41_MOE_TASK_FLAG_SHARED_FP8 == 1");
    CHECK(sizeof(Dsv41MoeGuSharedArgs) == 160, "sizeof(Dsv41MoeGuSharedArgs) == 160");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, base) == 0x00, "gu_sh.base == 0x00");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, sh_w1_ptr) == 0x70, "gu_sh.sh_w1_ptr == 0x70");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, sh_w1s_ptr) == 0x78, "gu_sh.sh_w1s_ptr == 0x78");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, sh_w3_ptr) == 0x80, "gu_sh.sh_w3_ptr == 0x80");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, sh_w3s_ptr) == 0x88, "gu_sh.sh_w3s_ptr == 0x88");
    CHECK(offsetof(Dsv41MoeGuSharedArgs, sh_M) == 0x90, "gu_sh.sh_M == 0x90");

    CHECK(sizeof(Dsv41MoeDnSharedArgs) == 208, "sizeof(Dsv41MoeDnSharedArgs) == 208");
    CHECK(offsetof(Dsv41MoeDnSharedArgs, base) == 0x00, "dn_sh.base == 0x00");
    CHECK(offsetof(Dsv41MoeDnSharedArgs, sh_w2_ptr) == 0xB0, "dn_sh.sh_w2_ptr == 0xB0");
    CHECK(offsetof(Dsv41MoeDnSharedArgs, sh_w2s_ptr) == 0xB8, "dn_sh.sh_w2s_ptr == 0xB8");
    CHECK(offsetof(Dsv41MoeDnSharedArgs, sh_M) == 0xC0, "dn_sh.sh_M == 0xC0");
}

static void test_max_tasks_bound(void) {
    /* Exact worst-case tight upper bound: U + (P - U) / 16 */
    CHECK(dsv41_moe_max_tasks(6U, 6U, 384U) == 36U, "max_tasks(6,6,384) == 36");
    CHECK(dsv41_moe_max_tasks(96U, 6U, 384U) == 396U, "max_tasks(96,6,384) == 396");
    CHECK(dsv41_moe_max_tasks(96U, 3U, 128U) == 138U, "max_tasks(96,3,128) == 138");
    CHECK(dsv41_moe_max_tasks(5U, 3U, 128U) == 15U, "max_tasks(5,3,128) == 15");
    CHECK(dsv41_moe_max_tasks(16U, 1U, 1U) == 1U, "max_tasks(16,1,1) == 1");
    CHECK(dsv41_moe_max_tasks(17U, 1U, 1U) == 2U, "max_tasks(17,1,1) == 2");
    CHECK(dsv41_moe_max_tasks(0U, 6U, 384U) == 0U, "max_tasks(0,6,384) == 0");
    CHECK(dsv41_moe_max_tasks(6U, 0U, 384U) == 0U, "max_tasks(6,0,384) == 0");
    CHECK(dsv41_moe_max_tasks(6U, 6U, 0U) == 0U, "max_tasks(6,6,0) == 0");

    /* Exported library helper matches static inline */
    CHECK(dsv41_moe_max_tasks_bound(6U, 6U, 384U) == 36U, "bound(6,6,384) == 36");
    CHECK(dsv41_moe_max_tasks_bound(96U, 6U, 384U) == 396U, "bound(96,6,384) == 396");
    CHECK(dsv41_moe_max_tasks_bound(96U, 3U, 128U) == 138U, "bound(96,3,128) == 138");

    /* Shared-expert tight upper bound: dsv41_moe_max_tasks + ceil(M / 16) */
    CHECK(dsv41_moe_max_tasks_shared(6U, 6U, 384U) == 37U, "max_tasks_shared(6,6,384) == 37");
    CHECK(dsv41_moe_max_tasks_shared(16U, 6U, 384U) == 97U, "max_tasks_shared(16,6,384) == 97");
    CHECK(dsv41_moe_max_tasks_shared(96U, 6U, 384U) == 402U, "max_tasks_shared(96,6,384) == 402");
    CHECK(dsv41_moe_max_tasks_shared(96U, 3U, 128U) == 144U, "max_tasks_shared(96,3,128) == 144");
    CHECK(dsv41_moe_max_tasks_shared(5U, 3U, 128U) == 16U, "max_tasks_shared(5,3,128) == 16");
    CHECK(dsv41_moe_max_tasks_shared(0U, 6U, 384U) == 0U, "max_tasks_shared(0,6,384) == 0");
    CHECK(dsv41_moe_max_tasks_shared_bound(96U, 6U, 384U) == 402U, "shared_bound(96,6,384) == 402");
    CHECK(dsv41_moe_max_tasks_shared_bound(96U, 3U, 128U) == 144U, "shared_bound(96,3,128) == 144");

    /* Adversarial tightness test: M=96, top_k=6, E=384 can actually reach EXACTLY 396 tasks!
     * Give every expert 0..383 at least 1 pick (384 picks), then concentrate the remaining
     * 576 - 384 = 192 picks onto expert 0 -> expert 0 has 193 picks -> ceil(193/16)=13 tasks,
     * plus 383 single-pick experts -> 383 + 13 = 396 == dsv41_moe_max_tasks(96, 6, 384)!
     * (Wait: with distinct experts per token, expert 0 can get at most M=96 picks, so put
     * 96 on expert 0, 96 on expert 1 -> 1+95=96? Wait: 96+96=192 extra picks -> distribute
     * 16 extra picks across 12 experts: 12 experts get 17 picks each (2 tasks each = 24),
     * 372 experts get 1 pick each (372 tasks) -> 372 + 24 = 396 exact!)
     */
    const uint32_t M = 96U, top_k = 6U, E = 384U;
    int32_t *ids = (int32_t *)malloc((size_t)M * top_k * sizeof(int32_t));
    float   *wts = (float *)malloc((size_t)M * top_k * sizeof(float));
    Dsv41MoeTask *tasks = (Dsv41MoeTask *)calloc(400U, sizeof(Dsv41MoeTask));
    CHECK(ids && wts && tasks, "alloc tightness buffers");
    uint32_t p = 0U;
    for (uint32_t e = 0; e < E; e++) {
        ids[p] = (int32_t)e;
        wts[p] = 0.25f;
        p++;
    }
    for (uint32_t e = 0; e < 12U; e++) {
        for (uint32_t j = 0; j < 16U; j++) {
            ids[p] = (int32_t)e;
            wts[p] = 0.25f;
            p++;
        }
    }
    CHECK(p == M * top_k, "tightness pick count == 576");
    uint32_t act = 0U;
    int nt = dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks, dsv41_moe_max_tasks(M, top_k, E), &act);
    CHECK(nt == 396 && act == 384U, "adversarial M=96,k=6,E=384 hits exact tight bound 396");
    free(ids);
    free(wts);
    free(tasks);
}

static void verify_task_compaction(uint32_t M, uint32_t top_k, uint32_t E, uint32_t seed, int hot_mode) {
    uint32_t total_picks = M * top_k;
    int32_t *ids = (int32_t *)malloc((size_t)total_picks * sizeof(int32_t));
    float   *wts = (float *)malloc((size_t)total_picks * sizeof(float));
    uint32_t *exp_cnt = (uint32_t *)calloc(E, sizeof(uint32_t));
    uint8_t  *pick_seen = (uint8_t *)calloc(total_picks, 1);
    Dsv41MoeTask *tasks = (Dsv41MoeTask *)calloc(total_picks + 16U, sizeof(Dsv41MoeTask));
    CHECK(ids && wts && exp_cnt && pick_seen && tasks, "alloc compaction buffers");

    uint32_t rng = seed;
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t pk = r * top_k + k;
            int32_t e;
            if (hot_mode && k == 0) {
                e = 7; /* force hot expert with M picks (up to 96 -> 6 chunks!) */
            } else if (hot_mode && k == 1 && (r % 2 == 0)) {
                e = 42; /* second hot expert */
            } else {
                e = (int32_t)(xorshift32(&rng) % E);
            }
            /* Ensure unique experts per token */
            int dup = 1;
            while (dup) {
                dup = 0;
                for (uint32_t kk = 0; kk < k; kk++) {
                    if (ids[r * top_k + kk] == e) {
                        e = (e + 1) % (int32_t)E;
                        dup = 1;
                        break;
                    }
                }
            }
            ids[pk] = e;
            wts[pk] = 0.1f + 0.05f * (float)(k + 1);
            exp_cnt[(uint32_t)e]++;
        }
    }

    uint32_t expected_active = 0U;
    uint32_t expected_tasks = 0U;
    for (uint32_t e = 0; e < E; e++) {
        if (exp_cnt[e] > 0U) {
            expected_active++;
            expected_tasks += (exp_cnt[e] + 15U) / 16U;
        }
    }

    uint32_t active_experts = 0U;
    int n_tasks = dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks, total_picks + 16U, &active_experts);
    CHECK(n_tasks == (int)expected_tasks, "exact task count matches ceil(cnt/16) sum");
    CHECK((uint32_t)n_tasks <= dsv41_moe_max_tasks(M, top_k, E), "n_tasks <= dsv41_moe_max_tasks(M, top_k, E)");
    CHECK(active_experts == expected_active, "exact active expert count (0-tok experts skipped)");

    uint32_t seen_sum = 0U;
    uint32_t prev_exp = 0U;
    for (int ti = 0; ti < n_tasks; ti++) {
        const Dsv41MoeTask *t = &tasks[ti];
        CHECK(t->slot_id == (uint32_t)ti, "dense slot_id == ti");
        CHECK(t->n_toks >= 1U && t->n_toks <= 16U, "1 <= n_toks <= 16");
        CHECK(t->expert_id < E && exp_cnt[t->expert_id] > 0U, "no idle expert emitted");
        if (ti > 0) {
            CHECK(t->expert_id >= prev_exp, "monotonic non-decreasing expert_id order");
        }
        prev_exp = t->expert_id;
        for (uint32_t i = 0; i < t->n_toks; i++) {
            uint32_t pk = t->pick_indices[i];
            CHECK(pk < total_picks, "pick in bounds");
            CHECK(pick_seen[pk] == 0, "each pick mapped exactly once");
            pick_seen[pk] = 1;
            CHECK(t->tok_indices[i] == pk / top_k, "tok_index matches pick / top_k");
            CHECK(ids[pk] == (int32_t)t->expert_id, "pick expert matches task.expert_id");
            CHECK(t->tok_weights[i] == wts[pk], "weight matches topk_weights[pick]");
            if (i > 0) {
                CHECK(t->pick_indices[i] > t->pick_indices[i - 1], "strict ascending pick order within chunk");
            }
            seen_sum++;
        }
        for (uint32_t i = t->n_toks; i < 16U; i++) {
            CHECK(t->tok_indices[i] == t->tok_indices[0], "pad tok_indices valid");
            CHECK(t->tok_weights[i] == 0.0f, "pad tok_weights zeroed");
        }
    }
    CHECK(seen_sum == total_picks, "all M*top_k picks accounted for");

    /* Check grid sizes */
    CHECK(dsv41_moe_gu_grid_threads((uint32_t)n_tasks, 576U) == (uint32_t)n_tasks * 18U * 32U, "GU grid threads");
    CHECK(dsv41_moe_dn_grid_threads((uint32_t)n_tasks, 5120U) == (uint32_t)n_tasks * 80U * 32U, "DN grid threads");

    /* Check error handling */
    if (expected_tasks > 1U) {
        CHECK(dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks, expected_tasks - 1U, NULL) == -1,
              "overflow max_tasks returns -1");
    }
    ids[0] = (int32_t)E;
    CHECK(dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks, total_picks + 16U, NULL) == -1,
          "out-of-range expert returns -1");

    free(ids);
    free(wts);
    free(exp_cnt);
    free(pick_seen);
    free(tasks);
}

static void test_k576_vs_k640_bit_identity_and_clamp(void) {
    /* Small synthetic E=4, H=256 (valid multiple of 256 & 64), I_local=576, M=6, top_k=2 */
    const uint32_t M = 6U, top_k = 2U, E = 4U, H = 256U, I_local = 576U;
    const uint32_t H_half = H / 2U, H_sc = H / 32U;
    const uint32_t exp_gu_w = ((I_local * H_half + 65535U) / 65536U) * 65536U;
    const uint32_t exp_gu_s = ((I_local * H_sc + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_w576 = ((H * 288U + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_s576 = ((H * 18U + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_w640 = ((H * 320U + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_s640 = ((H * 20U + 65535U) / 65536U) * 65536U;

    float   *x_f32 = (float *)calloc((size_t)M * H, sizeof(float));
    uint8_t *x_fp8 = (uint8_t *)calloc((size_t)M * H, 1);
    uint8_t *x_sc  = (uint8_t *)calloc((size_t)M * H_sc, 1);
    uint8_t *w1_w  = (uint8_t *)calloc((size_t)E * exp_gu_w, 1);
    uint8_t *w1_s  = (uint8_t *)calloc((size_t)E * exp_gu_s, 1);
    uint8_t *w3_w  = (uint8_t *)calloc((size_t)E * exp_gu_w, 1);
    uint8_t *w3_s  = (uint8_t *)calloc((size_t)E * exp_gu_s, 1);
    uint8_t *w2_w576 = (uint8_t *)calloc((size_t)E * exp_dn_w576, 1);
    uint8_t *w2_s576 = (uint8_t *)calloc((size_t)E * exp_dn_s576, 1);
    uint8_t *w2_w640 = (uint8_t *)calloc((size_t)E * exp_dn_w640, 1);
    uint8_t *w2_s640 = (uint8_t *)calloc((size_t)E * exp_dn_s640, 1);

    uint32_t rng = 0x12345678U;
    for (uint32_t i = 0; i < M * H; i++) {
        x_f32[i] = ((float)(int32_t)(xorshift32(&rng) % 2001U) - 1000.0f) * 0.01f;
    }
    dsv41_mxfp8_quant_rows_cpu(x_f32, M, H, x_fp8, x_sc);

    for (uint32_t e = 0; e < E; e++) {
        for (uint32_t r = 0; r < I_local; r++) {
            for (uint32_t c = 0; c < H_half; c++) {
                w1_w[(size_t)e * exp_gu_w + r * H_half + c] = (uint8_t)(xorshift32(&rng) & 0xFFU);
                w3_w[(size_t)e * exp_gu_w + r * H_half + c] = (uint8_t)(xorshift32(&rng) & 0xFFU);
            }
            for (uint32_t c = 0; c < H_sc; c++) {
                /* Slightly larger scale to exercise SwiGLU clamp (> 10.0) on some outputs */
                w1_s[(size_t)e * exp_gu_s + r * H_sc + c] = (uint8_t)(124U + (xorshift32(&rng) % 5U));
                w3_s[(size_t)e * exp_gu_s + r * H_sc + c] = (uint8_t)(124U + (xorshift32(&rng) % 5U));
            }
        }
        for (uint32_t r = 0; r < H; r++) {
            uint8_t *r576 = w2_w576 + (size_t)e * exp_dn_w576 + r * 288U;
            uint8_t *r640 = w2_w640 + (size_t)e * exp_dn_w640 + r * 320U;
            uint8_t *s576 = w2_s576 + (size_t)e * exp_dn_s576 + r * 18U;
            uint8_t *s640 = w2_s640 + (size_t)e * exp_dn_s640 + r * 20U;
            for (uint32_t c = 0; c < 288U; c++) {
                uint8_t b = (uint8_t)(xorshift32(&rng) & 0xFFU);
                r576[c] = b;
                r640[c] = b;
            }
            for (uint32_t c = 0; c < 18U; c++) {
                uint8_t s = (uint8_t)(122U + (xorshift32(&rng) % 5U));
                s576[c] = s;
                s640[c] = s;
            }
            s640[18] = 127U;
            s640[19] = 127U;
        }
    }

    int32_t ids[12] = { 0, 2,  0, 3,  2, 3,  0, 2,  3, 0,  2, 0 }; /* expert 1 idle! */
    float   wts[12] = { 0.8f, 0.7f,  0.6f, 0.9f,  0.5f, 1.0f,  0.4f, 1.1f,  0.75f, 0.75f,  0.9f, 0.6f };
    Dsv41MoeTask tasks[16];
    uint32_t active_e = 0U;
    int n_tasks = dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks, 16U, &active_e);
    CHECK(n_tasks == 3 && active_e == 3U, "idle expert 1 skipped (3 active experts -> 3 tasks)");

    uint8_t *mid_fp8 = (uint8_t *)calloc((size_t)n_tasks * 16U * 640U, 1);
    uint8_t *mid_sc  = (uint8_t *)calloc((size_t)n_tasks * 16U * 20U, 1);
    Dsv41MoeGuArgs gu;
    memset(&gu, 0, sizeof(gu));
    gu.x_fp8 = (uint64_t)(uintptr_t)x_fp8;
    gu.x_scale = (uint64_t)(uintptr_t)x_sc;
    gu.w1_fp4 = (uint64_t)(uintptr_t)w1_w;
    gu.w1_scale = (uint64_t)(uintptr_t)w1_s;
    gu.w3_fp4 = (uint64_t)(uintptr_t)w3_w;
    gu.w3_scale = (uint64_t)(uintptr_t)w3_s;
    gu.task_list = (uint64_t)(uintptr_t)tasks;
    gu.out_mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
    gu.out_mid_scale = (uint64_t)(uintptr_t)mid_sc;
    gu.n_tasks = (uint32_t)n_tasks;
    gu.H = H;
    gu.I_local = I_local;
    gu.mid_k_stride = 640U;
    gu.mid_s_stride = 20U;
    gu.exp_w_stride = exp_gu_w;
    gu.exp_s_stride = exp_gu_s;
    gu.flags = DSV41_MOE_GU_FLAG_PAD_K640;
    CHECK(dsv41_moe_gu_w4a8_cpu_ref(&gu) == 0, "GU CPU ref succeeded");

    /* Check K=640 pad bytes are 0 and pad scales are 127 */
    for (int ti = 0; ti < n_tasks; ti++) {
        for (uint32_t r = 0; r < tasks[ti].n_toks; r++) {
            uint32_t row = (uint32_t)ti * 16U + r;
            for (uint32_t c = 576U; c < 640U; c++) {
                CHECK(mid_fp8[row * 640U + c] == 0U, "MID pad bytes zeroed");
            }
            CHECK(mid_sc[row * 20U + 18U] == 127U && mid_sc[row * 20U + 19U] == 127U,
                  "MID pad scales == 127");
        }
    }

    float    *out576_f32  = (float *)calloc((size_t)M * top_k * H, sizeof(float));
    float    *out640_f32  = (float *)calloc((size_t)M * top_k * H, sizeof(float));
    uint16_t *out576_bf16 = (uint16_t *)calloc((size_t)M * top_k * H, sizeof(uint16_t));
    uint16_t *out640_bf16 = (uint16_t *)calloc((size_t)M * top_k * H, sizeof(uint16_t));
    float    *out576_atom = (float *)calloc((size_t)M * H, sizeof(float));
    float    *out576_red  = (float *)calloc((size_t)M * H, sizeof(float));

    Dsv41MoeDnArgs dn576, dn640;
    memset(&dn576, 0, sizeof(dn576));
    dn576.mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
    dn576.mid_scale = (uint64_t)(uintptr_t)mid_sc;
    dn576.w2_fp4 = (uint64_t)(uintptr_t)w2_w576;
    dn576.w2_scale = (uint64_t)(uintptr_t)w2_s576;
    dn576.task_list = (uint64_t)(uintptr_t)tasks;
    dn576.out_ptr = (uint64_t)(uintptr_t)out576_f32;
    dn576.n_tasks = (uint32_t)n_tasks;
    dn576.H = H;
    dn576.I_local = I_local;
    dn576.mid_k_stride = 640U;
    dn576.mid_s_stride = 20U;
    dn576.exp_w_stride = exp_dn_w576;
    dn576.exp_s_stride = exp_dn_s576;
    dn576.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
    dn576.w2_row_bytes = 288U;
    dn576.w2_s_row_bytes = 18U;

    dn640 = dn576;
    dn640.w2_fp4 = (uint64_t)(uintptr_t)w2_w640;
    dn640.w2_scale = (uint64_t)(uintptr_t)w2_s640;
    dn640.out_ptr = (uint64_t)(uintptr_t)out640_f32;
    dn640.exp_w_stride = exp_dn_w640;
    dn640.exp_s_stride = exp_dn_s640;
    dn640.w2_row_bytes = 320U;
    dn640.w2_s_row_bytes = 20U;

    CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576, 0) == 0, "DN K=576 F32 succeeded");
    CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn640, 1) == 0, "DN K=640 F32 succeeded");
    CHECK(memcmp(out576_f32, out640_f32, (size_t)M * top_k * H * sizeof(float)) == 0,
          "K=576 unpadded == K=640 padded BIT-IDENTICAL (F32, 0.0 diff)");

    dn576.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
    dn576.out_ptr  = (uint64_t)(uintptr_t)out576_bf16;
    dn640.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
    dn640.out_ptr  = (uint64_t)(uintptr_t)out640_bf16;
    CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576, 0) == 0, "DN K=576 BF16 succeeded");
    CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn640, 1) == 0, "DN K=640 BF16 succeeded");
    CHECK(memcmp(out576_bf16, out640_bf16, (size_t)M * top_k * H * sizeof(uint16_t)) == 0,
          "K=576 unpadded == K=640 padded BIT-IDENTICAL (BF16, 0.0 diff)");

    dn576.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32;
    dn576.out_ptr  = (uint64_t)(uintptr_t)out576_atom;
    CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576, 0) == 0, "DN K=576 ATOMIC_F32 succeeded");
    dsv41_moe_reduce_picks_cpu(out576_f32, 0, M, top_k, H, out576_red);
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < M * H; i++) {
        float d = fabsf(out576_atom[i] - out576_red[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff <= 1e-5f, "ATOMIC_F32 matches deterministic reduced PICK_F32");

    /* ---- Zero-host-sync device n_tasks_ptr & overflow sentinel tests ---- */
    {
        uint32_t grid_tasks = dsv41_moe_max_tasks(M, top_k, E); /* (6,2,4) -> U=4 + (12-4)/16 = 4 > 3 */
        CHECK(grid_tasks > (uint32_t)n_tasks, "grid_tasks = max_tasks(6,2,4) == 4 > actual n_tasks == 3");

        size_t sz_mid_f_ov = (size_t)grid_tasks * 16U * 640U;
        size_t sz_mid_s_ov = (size_t)grid_tasks * 16U * 20U;
        size_t sz_mid_f_act = (size_t)n_tasks * 16U * 640U;
        size_t sz_mid_s_act = (size_t)n_tasks * 16U * 20U;
        uint8_t *mid_fp8_ov = (uint8_t *)malloc(sz_mid_f_ov);
        uint8_t *mid_sc_ov  = (uint8_t *)malloc(sz_mid_s_ov);
        float    *o576_ptr_f32  = (float *)malloc((size_t)M * top_k * H * sizeof(float));
        float    *o640_ptr_f32  = (float *)malloc((size_t)M * top_k * H * sizeof(float));
        uint16_t *o576_ptr_bf16 = (uint16_t *)malloc((size_t)M * top_k * H * sizeof(uint16_t));
        float    *o576_ptr_atom = (float *)calloc((size_t)M * H, sizeof(float));
        CHECK(mid_fp8_ov && mid_sc_ov && o576_ptr_f32 && o640_ptr_f32 && o576_ptr_bf16 && o576_ptr_atom,
              "alloc n_tasks_ptr test buffers");

        /* Case B: n_tasks_ptr != 0 with grid_tasks > *n_tasks_ptr (extra slots stay 0xCD!) */
        uint32_t dev_ntasks = (uint32_t)n_tasks;
        memset(mid_fp8_ov, 0xCD, sz_mid_f_ov);
        memset(mid_sc_ov,  0xCD, sz_mid_s_ov);

        Dsv41MoeGuArgs gu_ptr = gu;
        gu_ptr.out_mid_fp8   = (uint64_t)(uintptr_t)mid_fp8_ov;
        gu_ptr.out_mid_scale = (uint64_t)(uintptr_t)mid_sc_ov;
        gu_ptr.n_tasks       = grid_tasks; /* over-dispatched scalar ignored when n_tasks_ptr != 0 */
        gu_ptr.n_tasks_ptr   = (uint64_t)(uintptr_t)&dev_ntasks;
        CHECK(dsv41_moe_gu_w4a8_cpu_ref(&gu_ptr) == 0, "GU n_tasks_ptr != 0 succeeded");
        for (int ti = 0; ti < n_tasks; ti++) {
            for (uint32_t r = 0; r < tasks[ti].n_toks; r++) {
                size_t row = (size_t)ti * 16U + r;
                CHECK(memcmp(mid_fp8_ov + row * 640U, mid_fp8 + row * 640U, 640U) == 0,
                      "GU n_tasks_ptr active mid_fp8 bit-identical");
                CHECK(memcmp(mid_sc_ov + row * 20U, mid_sc + row * 20U, 20U) == 0,
                      "GU n_tasks_ptr active mid_sc bit-identical");
            }
            for (uint32_t r = tasks[ti].n_toks; r < 16U; r++) {
                size_t row = (size_t)ti * 16U + r;
                for (uint32_t c = 0; c < 640U; c++) CHECK(mid_fp8_ov[row * 640U + c] == 0xCDU, "inactive row untouched");
                for (uint32_t c = 0; c < 20U; c++)  CHECK(mid_sc_ov[row * 20U + c] == 0xCDU, "inactive sc untouched");
            }
        }
        /* Extra task slots [n_tasks .. grid_tasks - 1] MUST remain 100% 0xCD untouched! */
        for (size_t i = sz_mid_f_act; i < sz_mid_f_ov; i++) {
            CHECK(mid_fp8_ov[i] == 0xCDU, "GU extra WG mid_fp8 slot untouched");
        }
        for (size_t i = sz_mid_s_act; i < sz_mid_s_ov; i++) {
            CHECK(mid_sc_ov[i] == 0xCDU, "GU extra WG mid_sc slot untouched");
        }

        /* Also verify n_tasks == 0 in kernarg is overridden by *n_tasks_ptr */
        Dsv41MoeDnArgs dn576_ptr = dn576;
        dn576_ptr.mid_fp8     = (uint64_t)(uintptr_t)mid_fp8_ov;
        dn576_ptr.mid_scale   = (uint64_t)(uintptr_t)mid_sc_ov;
        dn576_ptr.out_mode    = DSV41_MOE_DN_OUT_PICK_F32;
        dn576_ptr.out_ptr     = (uint64_t)(uintptr_t)o576_ptr_f32;
        dn576_ptr.n_tasks     = 0U;
        dn576_ptr.n_tasks_ptr = (uint64_t)(uintptr_t)&dev_ntasks;
        CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN K576 n_tasks_ptr PICK_F32 succeeded");
        CHECK(memcmp(o576_ptr_f32, out576_f32, (size_t)M * top_k * H * sizeof(float)) == 0,
              "DN K576 n_tasks_ptr PICK_F32 bit-identical");

        Dsv41MoeDnArgs dn640_ptr = dn640;
        dn640_ptr.mid_fp8     = (uint64_t)(uintptr_t)mid_fp8_ov;
        dn640_ptr.mid_scale   = (uint64_t)(uintptr_t)mid_sc_ov;
        dn640_ptr.out_mode    = DSV41_MOE_DN_OUT_PICK_F32;
        dn640_ptr.out_ptr     = (uint64_t)(uintptr_t)o640_ptr_f32;
        dn640_ptr.n_tasks     = grid_tasks;
        dn640_ptr.n_tasks_ptr = (uint64_t)(uintptr_t)&dev_ntasks;
        CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn640_ptr, 1) == 0, "DN K640 n_tasks_ptr PICK_F32 succeeded");
        CHECK(memcmp(o640_ptr_f32, out640_f32, (size_t)M * top_k * H * sizeof(float)) == 0,
              "DN K640 n_tasks_ptr PICK_F32 bit-identical");

        dn576_ptr.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
        dn576_ptr.out_ptr  = (uint64_t)(uintptr_t)o576_ptr_bf16;
        CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN K576 n_tasks_ptr PICK_BF16 succeeded");
        CHECK(memcmp(o576_ptr_bf16, out576_bf16, (size_t)M * top_k * H * sizeof(uint16_t)) == 0,
              "DN K576 n_tasks_ptr PICK_BF16 bit-identical");

        dn576_ptr.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32;
        dn576_ptr.out_ptr  = (uint64_t)(uintptr_t)o576_ptr_atom;
        CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN K576 n_tasks_ptr ATOMIC_F32 succeeded");
        CHECK(memcmp(o576_ptr_atom, out576_atom, (size_t)M * H * sizeof(float)) == 0,
              "DN K576 n_tasks_ptr ATOMIC_F32 bit-identical");

        /* Case C: router overflow sentinel 0xFFFFFFFF -> ZERO output writes! */
        uint32_t sentinels[2] = { DSV41_MOE_TASKS_OVERFLOW, 0U };
        for (int si = 0; si < 2; si++) {
            dev_ntasks = sentinels[si];
            memset(mid_fp8_ov, 0xCD, sz_mid_f_ov);
            memset(mid_sc_ov,  0xCD, sz_mid_s_ov);
            uint32_t *nan_f32 = (uint32_t *)o576_ptr_f32;
            uint32_t *nan_f32_640 = (uint32_t *)o640_ptr_f32;
            for (size_t i = 0; i < (size_t)M * top_k * H; i++) {
                nan_f32[i] = 0x7FC00000U;
                nan_f32_640[i] = 0x7FC00000U;
                o576_ptr_bf16[i] = 0x7FC0U;
            }
            memset(o576_ptr_atom, 0xCD, (size_t)M * H * sizeof(float));

            CHECK(dsv41_moe_gu_w4a8_cpu_ref(&gu_ptr) == 0, "GU overflow/zero sentinel returns 0");
            for (size_t i = 0; i < sz_mid_f_ov; i++) CHECK(mid_fp8_ov[i] == 0xCDU, "GU sentinel: mid_fp8 untouched");
            for (size_t i = 0; i < sz_mid_s_ov; i++) CHECK(mid_sc_ov[i] == 0xCDU, "GU sentinel: mid_sc untouched");

            dn576_ptr.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
            dn576_ptr.out_ptr  = (uint64_t)(uintptr_t)o576_ptr_f32;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN576 F32 sentinel returns 0");
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn640_ptr, 1) == 0, "DN640 F32 sentinel returns 0");

            dn576_ptr.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
            dn576_ptr.out_ptr  = (uint64_t)(uintptr_t)o576_ptr_bf16;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN576 BF16 sentinel returns 0");

            dn576_ptr.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32;
            dn576_ptr.out_ptr  = (uint64_t)(uintptr_t)o576_ptr_atom;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&dn576_ptr, 0) == 0, "DN576 ATOMIC sentinel returns 0");

            for (size_t i = 0; i < (size_t)M * top_k * H; i++) {
                CHECK(nan_f32[i] == 0x7FC00000U, "DN576 F32 NaN sentinel untouched");
                CHECK(nan_f32_640[i] == 0x7FC00000U, "DN640 F32 NaN sentinel untouched");
                CHECK(o576_ptr_bf16[i] == 0x7FC0U, "DN576 BF16 NaN sentinel untouched");
            }
            const uint8_t *atom_b = (const uint8_t *)o576_ptr_atom;
            for (size_t i = 0; i < (size_t)M * H * sizeof(float); i++) {
                CHECK(atom_b[i] == 0xCDU, "DN576 ATOMIC 0xCD sentinel untouched");
            }
        }

        free(mid_fp8_ov); free(mid_sc_ov);
        free(o576_ptr_f32); free(o640_ptr_f32);
        free(o576_ptr_bf16); free(o576_ptr_atom);
    }

    /* ---- E2-1 v3 Mode 3 (DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH = 3) tests ---- */
    {
        /* 1. Canonical BF16 RNE unit checks (-0.0 -> +0.0, tie-to-even, subnormals) */
        float f_nzero, f_nsub, f_teven, f_todd;
        uint32_t u_nzero = 0x80000000U; memcpy(&f_nzero, &u_nzero, 4);
        uint32_t u_nsub  = 0x80004000U; memcpy(&f_nsub,  &u_nsub,  4);
        uint32_t u_teven = 0x3F808000U; memcpy(&f_teven, &u_teven, 4);
        uint32_t u_todd  = 0x3F818000U; memcpy(&f_todd,  &u_todd,  4);
        CHECK(dsv41_bf16_canon_u16(f_nzero) == 0x0000U, "canon(-0.0f) == 0x0000");
        CHECK(dsv41_bf16_canon_u16(f_nsub)  == 0x0000U, "canon(tiny -subnormal) == 0x0000");
        CHECK(dsv41_bf16_canon_u16(f_teven) == 0x3F80U, "canon(tie-even) == 0x3F80");
        CHECK(dsv41_bf16_canon_u16(f_todd)  == 0x3F82U, "canon(tie-odd) == 0x3F82");

        const uint32_t n_tiles = H / DSV41_MOE_DN_N_TILE;
        const uint32_t dst_ld_pad = H + 64U;
        uint32_t *counters = (uint32_t *)calloc(n_tiles, sizeof(uint32_t));
        uint32_t  err_word = 0U;
        float    *m3_out   = (float *)calloc((size_t)M * H, sizeof(float));
        float    *m3_add2  = (float *)calloc((size_t)M * H, sizeof(float));
        float    *add2_ref = (float *)calloc((size_t)M * H, sizeof(float));
        uint32_t *dst576[4], *dst640[4], *ref_dw;
        size_t    dw_count_pad = (size_t)M * (dst_ld_pad / 2U);
        for (int r = 0; r < 4; r++) {
            dst576[r] = (uint32_t *)malloc(dw_count_pad * sizeof(uint32_t));
            dst640[r] = (uint32_t *)malloc(dw_count_pad * sizeof(uint32_t));
            CHECK(dst576[r] && dst640[r], "alloc Mode 3 inbox buffers");
        }
        ref_dw = (uint32_t *)malloc(dw_count_pad * sizeof(uint32_t));
        CHECK(counters && m3_out && m3_add2 && add2_ref && ref_dw, "alloc Mode 3 buffers");

        /* Craft add2_ref including exact cancellations and negative subnormal forcing -0.0 -> +0.0 */
        for (uint32_t i = 0; i < M * H; i++) {
            add2_ref[i] = ((float)(int32_t)(xorshift32(&rng) % 2001U) - 1000.0f) * 0.005f;
        }
        /* Force exact cancellation to -0.0f and tiny negative subnormal on first 4 cols of row 0 */
        add2_ref[0] = -out576_atom[0] - 1.0e-42f;
        add2_ref[1] = -out576_atom[1] - 1.0e-42f;
        add2_ref[2] = -out576_atom[2];
        add2_ref[3] = -out576_atom[3] - 1.0e-42f;

        /* Test 2A: K576 & K640 with add2 == NULL, n_dst = 4, ZERO_AFTER = 1, push_dst_ld = 0 */
        /* Test 2B: K576 & K640 with add2 != NULL, n_dst = 4, ZERO_AFTER = 1, push_dst_ld = H + 64 */
        for (int with_add2 = 0; with_add2 < 2; with_add2++) {
            uint32_t cur_ld = with_add2 ? dst_ld_pad : 0U;
            uint32_t eff_ld = cur_ld ? cur_ld : H;
            size_t   dw_n   = (size_t)M * (eff_ld / 2U);

            /* Reference dsv41_ar_push output from Mode 2 out576_atom (+ add2_ref) */
            for (size_t i = 0; i < dw_n; i++) ref_dw[i] = 0x80008000U;
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t c = 0; c < H; c += 2U) {
                    float v0 = out576_atom[(size_t)m * H + c + 0U];
                    float v1 = out576_atom[(size_t)m * H + c + 1U];
                    if (with_add2) {
                        v0 += add2_ref[(size_t)m * H + c + 0U];
                        v1 += add2_ref[(size_t)m * H + c + 1U];
                    }
                    uint32_t h0 = dsv41_bf16_canon_u16(v0);
                    uint32_t h1 = dsv41_bf16_canon_u16(v1);
                    CHECK(h0 != 0x8000U && h1 != 0x8000U, "ref canon never emits 0x8000");
                    ref_dw[((size_t)m * eff_ld + c) >> 1] = h0 | (h1 << 16);
                }
            }

            /* Run K576 Mode 3 */
            memset(m3_out, 0, (size_t)M * H * sizeof(float));
            if (with_add2) memcpy(m3_add2, add2_ref, (size_t)M * H * sizeof(float));
            memset(counters, 0, n_tiles * sizeof(uint32_t));
            err_word = 0U;
            for (int r = 0; r < 4; r++) {
                for (size_t i = 0; i < dw_n; i++) dst576[r][i] = 0x80008000U;
            }
            Dsv41MoeDnArgs m3_576 = dn576;
            m3_576.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
            m3_576.out_ptr           = (uint64_t)(uintptr_t)m3_out;
            m3_576.push_add2_ptr     = with_add2 ? (uint64_t)(uintptr_t)m3_add2 : 0ULL;
            m3_576.push_counters_ptr = (uint64_t)(uintptr_t)counters;
            m3_576.push_err_ptr      = (uint64_t)(uintptr_t)&err_word;
            for (int r = 0; r < 4; r++) m3_576.push_dst[r] = (uint64_t)(uintptr_t)dst576[r];
            m3_576.push_n_dst        = 4U;
            m3_576.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
            m3_576.push_M            = M;
            m3_576.push_dst_ld       = cur_ld;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&m3_576, 0) == 0, "DN K576 Mode 3 succeeded");
            CHECK(err_word == 0U, "Mode 3 active path leaves *err == 0");
            for (uint32_t t = 0; t < n_tiles; t++) CHECK(counters[t] == 0U, "Mode 3 counters self-reset to 0");
            for (uint32_t i = 0; i < M * H; i++) {
                CHECK(m3_out[i] == 0.0f, "Mode 3 ZERO_AFTER clears out_f32");
                if (with_add2) CHECK(m3_add2[i] == 0.0f, "Mode 3 ZERO_AFTER clears add2");
            }
            for (int r = 0; r < 4; r++) {
                CHECK(memcmp(dst576[r], ref_dw, dw_n * sizeof(uint32_t)) == 0,
                      "K576 Mode 3 inbox bit-identical to dsv41_ar_push ref");
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t c = 0; c < H; c += 2U) {
                        uint32_t w = dst576[r][((size_t)m * eff_ld + c) >> 1];
                        CHECK((w & 0xFFFFU) != 0x8000U && (w >> 16) != 0x8000U,
                              "K576 Mode 3 never writes 0x8000");
                    }
                }
            }

            /* Run K640 Mode 3 */
            memset(m3_out, 0, (size_t)M * H * sizeof(float));
            if (with_add2) memcpy(m3_add2, add2_ref, (size_t)M * H * sizeof(float));
            memset(counters, 0, n_tiles * sizeof(uint32_t));
            err_word = 0U;
            for (int r = 0; r < 4; r++) {
                for (size_t i = 0; i < dw_n; i++) dst640[r][i] = 0x80008000U;
            }
            Dsv41MoeDnArgs m3_640 = dn640;
            m3_640.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
            m3_640.out_ptr           = (uint64_t)(uintptr_t)m3_out;
            m3_640.push_add2_ptr     = with_add2 ? (uint64_t)(uintptr_t)m3_add2 : 0ULL;
            m3_640.push_counters_ptr = (uint64_t)(uintptr_t)counters;
            m3_640.push_err_ptr      = (uint64_t)(uintptr_t)&err_word;
            for (int r = 0; r < 4; r++) m3_640.push_dst[r] = (uint64_t)(uintptr_t)dst640[r];
            m3_640.push_n_dst        = 4U;
            m3_640.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
            m3_640.push_M            = M;
            m3_640.push_dst_ld       = cur_ld;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&m3_640, 1) == 0, "DN K640 Mode 3 succeeded");
            CHECK(err_word == 0U, "K640 Mode 3 active path leaves *err == 0");
            for (uint32_t t = 0; t < n_tiles; t++) CHECK(counters[t] == 0U, "K640 Mode 3 counters self-reset to 0");
            for (uint32_t i = 0; i < M * H; i++) {
                CHECK(m3_out[i] == 0.0f, "K640 Mode 3 ZERO_AFTER clears out_f32");
                if (with_add2) CHECK(m3_add2[i] == 0.0f, "K640 Mode 3 ZERO_AFTER clears add2");
            }
            for (int r = 0; r < 4; r++) {
                CHECK(memcmp(dst640[r], dst576[r], dw_n * sizeof(uint32_t)) == 0,
                      "K640 Mode 3 == K576 Mode 3 bit-identical");
            }
        }

        /* Test 2C: Mode 3 overflow (0xFFFFFFFF) & zero-task (0) error-guard fallback! */
        uint32_t ovf_vals[2] = { 0U, DSV41_MOE_TASKS_OVERFLOW };
        for (int si = 0; si < 2; si++) {
            uint32_t dev_nt = ovf_vals[si];
            size_t dw_n = (size_t)M * (H / 2U);
            for (uint32_t i = 0; i < M * H; i++) {
                m3_out[i]  = 123.5f;
                m3_add2[i] = -77.25f;
            }
            memset(counters, 0, n_tiles * sizeof(uint32_t));
            err_word = 0U;
            for (int r = 0; r < 4; r++) {
                for (size_t i = 0; i < dw_n; i++) dst576[r][i] = 0x80008000U;
            }
            Dsv41MoeDnArgs m3_ovf = dn576;
            m3_ovf.n_tasks           = 16U;
            m3_ovf.n_tasks_ptr       = (uint64_t)(uintptr_t)&dev_nt;
            m3_ovf.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
            m3_ovf.out_ptr           = (uint64_t)(uintptr_t)m3_out;
            m3_ovf.push_add2_ptr     = (uint64_t)(uintptr_t)m3_add2;
            m3_ovf.push_counters_ptr = (uint64_t)(uintptr_t)counters;
            m3_ovf.push_err_ptr      = (uint64_t)(uintptr_t)&err_word;
            for (int r = 0; r < 4; r++) m3_ovf.push_dst[r] = (uint64_t)(uintptr_t)dst576[r];
            m3_ovf.push_n_dst        = 4U;
            m3_ovf.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
            m3_ovf.push_M            = M;
            m3_ovf.push_dst_ld       = 0U;
            CHECK(dsv41_moe_dn_w4a8_cpu_ref(&m3_ovf, 0) == 0, "Mode 3 ovf/zero fallback returns 0");
            CHECK(err_word == 1U, "Mode 3 ovf/zero sets *push_err_ptr = 1");
            for (uint32_t t = 0; t < n_tiles; t++) CHECK(counters[t] == 0U, "Mode 3 ovf/zero counters stay 0");
            for (uint32_t i = 0; i < M * H; i++) {
                CHECK(m3_out[i] == 0.0f && m3_add2[i] == 0.0f, "Mode 3 ovf/zero ZERO_AFTER clears out_f32 & add2");
            }
            for (int r = 0; r < 4; r++) {
                for (size_t i = 0; i < dw_n; i++) {
                    CHECK(dst576[r][i] == 0x00000000U, "Mode 3 ovf/zero pushes canonical 0x00000000");
                }
            }
        }

        for (int r = 0; r < 4; r++) { free(dst576[r]); free(dst640[r]); }
        free(counters); free(m3_out); free(m3_add2); free(add2_ref); free(ref_dw);
    }

    free(x_f32); free(x_fp8); free(x_sc);
    free(w1_w); free(w1_s); free(w3_w); free(w3_s);
    free(w2_w576); free(w2_s576); free(w2_w640); free(w2_s640);
    free(mid_fp8); free(mid_sc);
    free(out576_f32); free(out640_f32);
    free(out576_bf16); free(out640_bf16);
    free(out576_atom); free(out576_red);
}

static void test_implicit_shared_fp8_fusion(void) {
    /* Test E2-1 v4 PL_FUSE_SHARED with non-multiple-of-16 M=20 (n_sh=2: chunks 16 + 4),
     * H=256, I_local=576, E=4, top_k=2:
     *   - dsv41_moe_build_tasks_ex(..., emit_shared=1) invariants
     *   - Implicit sh_M=0 == non-shared bit-identical (sh_w* untouched even when NULL)
     *   - Implicit sh_M=20 fused routed+shared (ZERO extra tasks[] entries!)
     *   - Mode 3 with push_add2_ptr=0 pushes exact canonical BF16(routed + shared)
     *   - Mode 3 error-guard (n_tasks=0 / 0xFFFFFFFF) still sets *err=1 & pushes 0x00000000
     */
    const uint32_t M = 20U, top_k = 2U, E = 4U, H = 256U, I_local = 576U;
    const uint32_t H_half = H / 2U, H_sc = H / 32U;
    const uint32_t n_sh = (M + 15U) / 16U; /* 2 */
    const uint32_t exp_gu_w = ((I_local * H_half + 65535U) / 65536U) * 65536U;
    const uint32_t exp_gu_s = ((I_local * H_sc + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_w640 = ((H * 320U + 65535U) / 65536U) * 65536U;
    const uint32_t exp_dn_s640 = ((H * 20U + 65535U) / 65536U) * 65536U;

    float   *x_f32  = (float *)calloc((size_t)M * H, sizeof(float));
    uint8_t *x_fp8  = (uint8_t *)calloc((size_t)M * H, 1);
    uint8_t *x_sc   = (uint8_t *)calloc((size_t)M * H_sc, 1);
    uint8_t *w1_w   = (uint8_t *)calloc((size_t)E * exp_gu_w, 1);
    uint8_t *w1_s   = (uint8_t *)calloc((size_t)E * exp_gu_s, 1);
    uint8_t *w3_w   = (uint8_t *)calloc((size_t)E * exp_gu_w, 1);
    uint8_t *w3_s   = (uint8_t *)calloc((size_t)E * exp_gu_s, 1);
    uint8_t *w2_w640 = (uint8_t *)calloc((size_t)E * exp_dn_w640, 1);
    uint8_t *w2_s640 = (uint8_t *)calloc((size_t)E * exp_dn_s640, 1);
    /* Shared FP8 weights & 32x32 scales */
    uint8_t *sh_w1  = (uint8_t *)calloc((size_t)I_local * H, 1);
    uint8_t *sh_w1s = (uint8_t *)calloc((size_t)(I_local / 32U) * H_sc, 1);
    uint8_t *sh_w3  = (uint8_t *)calloc((size_t)I_local * H, 1);
    uint8_t *sh_w3s = (uint8_t *)calloc((size_t)(I_local / 32U) * H_sc, 1);
    uint8_t *sh_w2  = (uint8_t *)calloc((size_t)H * 640U, 1);
    uint8_t *sh_w2s = (uint8_t *)calloc((size_t)(H / 32U) * 20U, 1);
    CHECK(x_f32 && x_fp8 && x_sc && w1_w && w1_s && w3_w && w3_s && w2_w640 && w2_s640 &&
          sh_w1 && sh_w1s && sh_w3 && sh_w3s && sh_w2 && sh_w2s, "alloc shared test buffers");

    uint32_t rng = 0x5A17C3D1U;
    for (uint32_t i = 0; i < M * H; i++) {
        x_f32[i] = ((float)(int32_t)(xorshift32(&rng) % 2001U) - 1000.0f) * 0.01f;
    }
    dsv41_mxfp8_quant_rows_cpu(x_f32, M, H, x_fp8, x_sc);

    for (uint32_t e = 0; e < E; e++) {
        for (uint32_t r = 0; r < I_local; r++) {
            for (uint32_t c = 0; c < H_half; c++) {
                w1_w[(size_t)e * exp_gu_w + r * H_half + c] = (uint8_t)(xorshift32(&rng) & 0xFFU);
                w3_w[(size_t)e * exp_gu_w + r * H_half + c] = (uint8_t)(xorshift32(&rng) & 0xFFU);
            }
            for (uint32_t c = 0; c < H_sc; c++) {
                w1_s[(size_t)e * exp_gu_s + r * H_sc + c] = (uint8_t)(123U + (xorshift32(&rng) % 5U));
                w3_s[(size_t)e * exp_gu_s + r * H_sc + c] = (uint8_t)(123U + (xorshift32(&rng) % 5U));
            }
        }
        for (uint32_t r = 0; r < H; r++) {
            uint8_t *r640 = w2_w640 + (size_t)e * exp_dn_w640 + r * 320U;
            uint8_t *s640 = w2_s640 + (size_t)e * exp_dn_s640 + r * 20U;
            for (uint32_t c = 0; c < 288U; c++) r640[c] = (uint8_t)(xorshift32(&rng) & 0xFFU);
            for (uint32_t c = 0; c < 18U; c++)  s640[c] = (uint8_t)(122U + (xorshift32(&rng) % 5U));
            s640[18] = 127U; s640[19] = 127U;
        }
    }
    /* Populate valid finite FP8 codes (avoid 0x7F/0xFF NaN) & 32x32 UE8M0 scales */
    for (size_t i = 0; i < (size_t)I_local * H; i++) {
        uint8_t v1 = (uint8_t)(xorshift32(&rng) & 0x7EU);
        uint8_t v3 = (uint8_t)(xorshift32(&rng) & 0x7EU);
        sh_w1[i] = (uint8_t)(((xorshift32(&rng) & 1U) << 7) | (v1 % 64U));
        sh_w3[i] = (uint8_t)(((xorshift32(&rng) & 1U) << 7) | (v3 % 64U));
    }
    for (size_t i = 0; i < (size_t)(I_local / 32U) * H_sc; i++) {
        sh_w1s[i] = (uint8_t)(122U + (xorshift32(&rng) % 5U));
        sh_w3s[i] = (uint8_t)(122U + (xorshift32(&rng) % 5U));
    }
    for (uint32_t r = 0; r < H; r++) {
        for (uint32_t c = 0; c < I_local; c++) {
            uint8_t v2 = (uint8_t)(xorshift32(&rng) % 64U);
            sh_w2[(size_t)r * 640U + c] = (uint8_t)(((xorshift32(&rng) & 1U) << 7) | v2);
        }
    }
    for (uint32_t rb = 0; rb < H / 32U; rb++) {
        for (uint32_t c = 0; c < 18U; c++) {
            sh_w2s[(size_t)rb * 20U + c] = (uint8_t)(122U + (xorshift32(&rng) % 5U));
        }
        sh_w2s[(size_t)rb * 20U + 18U] = 127U;
        sh_w2s[(size_t)rb * 20U + 19U] = 127U;
    }

    int32_t ids[40];
    float   wts[40];
    for (uint32_t m = 0; m < M; m++) {
        ids[m * 2 + 0] = (int32_t)(m % 3U);          /* expert 3 idle */
        ids[m * 2 + 1] = (int32_t)((m + 1U) % 3U);
        wts[m * 2 + 0] = 0.6f;
        wts[m * 2 + 1] = 0.4f;
    }

    /* Verify dsv41_moe_build_tasks_ex(..., emit_shared=1) */
    uint32_t max_sh = dsv41_moe_max_tasks_shared(M, top_k, E);
    Dsv41MoeTask *tasks_routed = (Dsv41MoeTask *)calloc(max_sh, sizeof(Dsv41MoeTask));
    Dsv41MoeTask *tasks_ex     = (Dsv41MoeTask *)calloc(max_sh, sizeof(Dsv41MoeTask));
    CHECK(tasks_routed && tasks_ex, "alloc task buffers");
    uint32_t act_r = 0U, act_ex = 0U;
    int nt_routed = dsv41_moe_build_tasks(ids, wts, M, top_k, E, tasks_routed, max_sh, &act_r);
    int nt_ex     = dsv41_moe_build_tasks_ex(ids, wts, M, top_k, E, tasks_ex, max_sh, &act_ex, 1);
    CHECK(nt_routed > 0 && nt_ex == nt_routed + (int)n_sh && act_r == act_ex,
          "build_tasks_ex appends ceil(M/16) shared tasks");
    CHECK((uint32_t)nt_ex <= max_sh, "nt_ex <= max_tasks_shared");
    CHECK(tasks_ex[nt_routed + 0].flags == DSV41_MOE_TASK_FLAG_SHARED_FP8 &&
          tasks_ex[nt_routed + 0].n_toks == 16U && tasks_ex[nt_routed + 0].tok_weights[15] == 1.0f,
          "shared task 0 covers 16 tokens with weight=1.0");
    CHECK(tasks_ex[nt_routed + 1].flags == DSV41_MOE_TASK_FLAG_SHARED_FP8 &&
          tasks_ex[nt_routed + 1].n_toks == 4U && tasks_ex[nt_routed + 1].tok_indices[3] == 19U &&
          tasks_ex[nt_routed + 1].tok_weights[3] == 1.0f && tasks_ex[nt_routed + 1].tok_weights[4] == 0.0f,
          "shared task 1 covers tail 4 tokens (16..19)");

    /* Now test IMPLICIT sh_M contract (tasks_routed ONLY, ZERO shared entries in tasks[]!) */
    uint32_t grid_tasks = (uint32_t)nt_routed + n_sh + 3U;
    size_t sz_mid_f = (size_t)grid_tasks * 16U * 640U;
    size_t sz_mid_s = (size_t)grid_tasks * 16U * 20U;
    uint8_t *mid_fp8_routed = (uint8_t *)malloc(sz_mid_f);
    uint8_t *mid_sc_routed  = (uint8_t *)malloc(sz_mid_s);
    uint8_t *mid_fp8_sh0    = (uint8_t *)malloc(sz_mid_f);
    uint8_t *mid_sc_sh0     = (uint8_t *)malloc(sz_mid_s);
    uint8_t *mid_fp8_fused  = (uint8_t *)malloc(sz_mid_f);
    uint8_t *mid_sc_fused   = (uint8_t *)malloc(sz_mid_s);
    memset(mid_fp8_routed, 0xCD, sz_mid_f); memset(mid_sc_routed, 0xCD, sz_mid_s);
    memset(mid_fp8_sh0,    0xCD, sz_mid_f); memset(mid_sc_sh0,    0xCD, sz_mid_s);
    memset(mid_fp8_fused,  0xCD, sz_mid_f); memset(mid_sc_fused,  0xCD, sz_mid_s);

    Dsv41MoeGuSharedArgs gu_sh;
    memset(&gu_sh, 0, sizeof(gu_sh));
    gu_sh.base.x_fp8         = (uint64_t)(uintptr_t)x_fp8;
    gu_sh.base.x_scale       = (uint64_t)(uintptr_t)x_sc;
    gu_sh.base.w1_fp4        = (uint64_t)(uintptr_t)w1_w;
    gu_sh.base.w1_scale      = (uint64_t)(uintptr_t)w1_s;
    gu_sh.base.w3_fp4        = (uint64_t)(uintptr_t)w3_w;
    gu_sh.base.w3_scale      = (uint64_t)(uintptr_t)w3_s;
    gu_sh.base.task_list     = (uint64_t)(uintptr_t)tasks_routed;
    gu_sh.base.out_mid_fp8   = (uint64_t)(uintptr_t)mid_fp8_routed;
    gu_sh.base.out_mid_scale = (uint64_t)(uintptr_t)mid_sc_routed;
    gu_sh.base.n_tasks       = (uint32_t)nt_routed;
    gu_sh.base.H             = H;
    gu_sh.base.I_local       = I_local;
    gu_sh.base.mid_k_stride  = 640U;
    gu_sh.base.mid_s_stride  = 20U;
    gu_sh.base.exp_w_stride  = exp_gu_w;
    gu_sh.base.exp_s_stride  = exp_gu_s;
    gu_sh.base.flags         = DSV41_MOE_GU_FLAG_PAD_K640;

    /* 1. sh_M == 0 with NULL sh_w* matches non-shared gu_w4a8_cpu_ref bit-identically */
    CHECK(dsv41_moe_gu_w4a8_cpu_ref(&gu_sh.base) == 0, "routed-only GU ref ok");
    Dsv41MoeGuSharedArgs gu_sh0 = gu_sh;
    gu_sh0.base.out_mid_fp8   = (uint64_t)(uintptr_t)mid_fp8_sh0;
    gu_sh0.base.out_mid_scale = (uint64_t)(uintptr_t)mid_sc_sh0;
    gu_sh0.sh_M = 0U;
    CHECK(dsv41_moe_gu_w4a8_sh_cpu_ref(&gu_sh0) == 0, "GU sh_M=0 succeeds with NULL sh_w*");
    CHECK(memcmp(mid_fp8_routed, mid_fp8_sh0, sz_mid_f) == 0 &&
          memcmp(mid_sc_routed,  mid_sc_sh0,  sz_mid_s) == 0, "GU sh_M=0 bit-identical to routed-only");

    /* 2. Implicit sh_M = M (20 -> n_sh=2 chunks at slots nt_routed, nt_routed+1) */
    uint32_t dev_nt = (uint32_t)nt_routed;
    gu_sh.base.out_mid_fp8   = (uint64_t)(uintptr_t)mid_fp8_fused;
    gu_sh.base.out_mid_scale = (uint64_t)(uintptr_t)mid_sc_fused;
    gu_sh.base.n_tasks       = grid_tasks;
    gu_sh.base.n_tasks_ptr   = (uint64_t)(uintptr_t)&dev_nt;
    gu_sh.sh_w1_ptr          = (uint64_t)(uintptr_t)sh_w1;
    gu_sh.sh_w1s_ptr         = (uint64_t)(uintptr_t)sh_w1s;
    gu_sh.sh_w3_ptr          = (uint64_t)(uintptr_t)sh_w3;
    gu_sh.sh_w3s_ptr         = (uint64_t)(uintptr_t)sh_w3s;
    gu_sh.sh_M               = M;
    CHECK(dsv41_moe_gu_w4a8_sh_cpu_ref(&gu_sh) == 0, "GU implicit sh_M=20 succeeded");
    /* Routed slots match routed-only bit-identically */
    CHECK(memcmp(mid_fp8_fused, mid_fp8_routed, (size_t)nt_routed * 16U * 640U) == 0 &&
          memcmp(mid_sc_fused,  mid_sc_routed,  (size_t)nt_routed * 16U * 20U) == 0,
          "GU fused routed slots bit-identical");
    /* Tail inactive rows of shared chunk 1 (rows 4..15) and extra slots remain 0xCD untouched */
    for (uint32_t r = 4U; r < 16U; r++) {
        size_t row = ((size_t)nt_routed + 1U) * 16U + r;
        for (uint32_t c = 0; c < 640U; c++) CHECK(mid_fp8_fused[row * 640U + c] == 0xCDU, "GU sh tail row untouched");
        for (uint32_t c = 0; c < 20U; c++)  CHECK(mid_sc_fused[row * 20U + c] == 0xCDU, "GU sh tail sc untouched");
    }
    for (size_t i = ((size_t)nt_routed + n_sh) * 16U * 640U; i < sz_mid_f; i++) {
        CHECK(mid_fp8_fused[i] == 0xCDU, "GU extra slots past total_tasks untouched");
    }

    /* 3. DN Mode 2 (routed+shared) & Mode 3 (push_add2_ptr=0, 1-shot push of routed+shared!) */
    float *out_routed = (float *)calloc((size_t)M * H, sizeof(float));
    float *out_fused  = (float *)calloc((size_t)M * H, sizeof(float));
    float *out_m3     = (float *)calloc((size_t)M * H, sizeof(float));
    uint32_t n_tiles  = H / DSV41_MOE_DN_N_TILE;
    uint32_t *counters = (uint32_t *)calloc(n_tiles, sizeof(uint32_t));
    uint32_t err_word  = 0U;
    uint32_t *inboxes[4], *ref_dw;
    size_t dw_n = (size_t)M * (H / 2U);
    for (int r = 0; r < 4; r++) inboxes[r] = (uint32_t *)malloc(dw_n * sizeof(uint32_t));
    ref_dw = (uint32_t *)malloc(dw_n * sizeof(uint32_t));

    Dsv41MoeDnSharedArgs dn_sh;
    memset(&dn_sh, 0, sizeof(dn_sh));
    dn_sh.base.mid_fp8        = (uint64_t)(uintptr_t)mid_fp8_fused;
    dn_sh.base.mid_scale      = (uint64_t)(uintptr_t)mid_sc_fused;
    dn_sh.base.w2_fp4         = (uint64_t)(uintptr_t)w2_w640;
    dn_sh.base.w2_scale       = (uint64_t)(uintptr_t)w2_s640;
    dn_sh.base.task_list      = (uint64_t)(uintptr_t)tasks_routed;
    dn_sh.base.out_ptr        = (uint64_t)(uintptr_t)out_routed;
    dn_sh.base.n_tasks        = grid_tasks;
    dn_sh.base.n_tasks_ptr    = (uint64_t)(uintptr_t)&dev_nt;
    dn_sh.base.H              = H;
    dn_sh.base.I_local        = I_local;
    dn_sh.base.mid_k_stride   = 640U;
    dn_sh.base.mid_s_stride   = 20U;
    dn_sh.base.exp_w_stride   = exp_dn_w640;
    dn_sh.base.exp_s_stride   = exp_dn_s640;
    dn_sh.base.out_mode       = DSV41_MOE_DN_OUT_ATOMIC_F32;
    dn_sh.base.w2_row_bytes   = 320U;
    dn_sh.base.w2_s_row_bytes = 20U;
    dn_sh.sh_M                = 0U;
    CHECK(dsv41_moe_dn_w4a8_sh_cpu_ref(&dn_sh, 1) == 0, "DN sh_M=0 Mode 2 ok");

    dn_sh.base.out_ptr = (uint64_t)(uintptr_t)out_fused;
    dn_sh.sh_w2_ptr    = (uint64_t)(uintptr_t)sh_w2;
    dn_sh.sh_w2s_ptr   = (uint64_t)(uintptr_t)sh_w2s;
    dn_sh.sh_M         = M;
    CHECK(dsv41_moe_dn_w4a8_sh_cpu_ref(&dn_sh, 1) == 0, "DN implicit sh_M=20 Mode 2 ok");

    /* Verify shared actually contributed non-zero delta on every token row */
    for (uint32_t m = 0; m < M; m++) {
        float max_d = 0.0f;
        for (uint32_t c = 0; c < H; c++) {
            float d = fabsf(out_fused[(size_t)m * H + c] - out_routed[(size_t)m * H + c]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d > 1e-6f, "shared chunk contributed to every token row 0..M-1");
    }

    /* Build expected Mode 3 BF16 push from out_fused (routed+shared) */
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t c = 0; c < H; c += 2U) {
            uint32_t h0 = dsv41_bf16_canon_u16(out_fused[(size_t)m * H + c + 0U]);
            uint32_t h1 = dsv41_bf16_canon_u16(out_fused[(size_t)m * H + c + 1U]);
            ref_dw[((size_t)m * H + c) >> 1] = h0 | (h1 << 16);
        }
    }

    /* Run DN Mode 3 with push_add2_ptr == 0 (routed+shared in ONE shot!) */
    for (int r = 0; r < 4; r++) {
        for (size_t i = 0; i < dw_n; i++) inboxes[r][i] = 0x80008000U;
        dn_sh.base.push_dst[r] = (uint64_t)(uintptr_t)inboxes[r];
    }
    dn_sh.base.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
    dn_sh.base.out_ptr           = (uint64_t)(uintptr_t)out_m3;
    dn_sh.base.push_add2_ptr     = 0ULL;
    dn_sh.base.push_counters_ptr = (uint64_t)(uintptr_t)counters;
    dn_sh.base.push_err_ptr      = (uint64_t)(uintptr_t)&err_word;
    dn_sh.base.push_n_dst        = 4U;
    dn_sh.base.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
    dn_sh.base.push_M            = M;
    dn_sh.base.push_dst_ld       = 0U;
    CHECK(dsv41_moe_dn_w4a8_sh_cpu_ref(&dn_sh, 1) == 0, "DN implicit sh_M=20 Mode 3 (add2=0) ok");
    CHECK(err_word == 0U, "DN_sh Mode 3 active leaves *err == 0");
    for (uint32_t t = 0; t < n_tiles; t++) CHECK(counters[t] == 0U, "DN_sh Mode 3 counters self-reset");
    for (uint32_t i = 0; i < M * H; i++) CHECK(out_m3[i] == 0.0f, "DN_sh Mode 3 ZERO_AFTER clears out_f32");
    for (int r = 0; r < 4; r++) {
        CHECK(memcmp(inboxes[r], ref_dw, dw_n * sizeof(uint32_t)) == 0,
              "DN_sh Mode 3 (add2=0) pushes bit-exact routed+shared BF16");
    }

    /* 4. Error-guard fallback: n_tasks == 0 & 0xFFFFFFFF even when sh_M > 0! */
    uint32_t sentinels[2] = { 0U, DSV41_MOE_TASKS_OVERFLOW };
    for (int si = 0; si < 2; si++) {
        dev_nt = sentinels[si];
        memset(mid_fp8_sh0, 0xCD, sz_mid_f);
        memset(mid_sc_sh0,  0xCD, sz_mid_s);
        gu_sh.base.out_mid_fp8   = (uint64_t)(uintptr_t)mid_fp8_sh0;
        gu_sh.base.out_mid_scale = (uint64_t)(uintptr_t)mid_sc_sh0;
        CHECK(dsv41_moe_gu_w4a8_sh_cpu_ref(&gu_sh) == 0, "GU_sh sentinel returns 0");
        for (size_t i = 0; i < sz_mid_f; i++) CHECK(mid_fp8_sh0[i] == 0xCDU, "GU_sh sentinel 0 writes");

        for (uint32_t i = 0; i < M * H; i++) out_m3[i] = 99.0f;
        for (int r = 0; r < 4; r++) for (size_t i = 0; i < dw_n; i++) inboxes[r][i] = 0x80008000U;
        err_word = 0U;
        CHECK(dsv41_moe_dn_w4a8_sh_cpu_ref(&dn_sh, 1) == 0, "DN_sh Mode 3 sentinel returns 0");
        CHECK(err_word == 1U, "DN_sh Mode 3 sentinel sets *err = 1");
        for (uint32_t i = 0; i < M * H; i++) CHECK(out_m3[i] == 0.0f, "DN_sh sentinel zeroes out_f32");
        for (int r = 0; r < 4; r++) {
            for (size_t i = 0; i < dw_n; i++) CHECK(inboxes[r][i] == 0U, "DN_sh sentinel pushes 0x00000000");
        }
    }

    for (int r = 0; r < 4; r++) free(inboxes[r]);
    free(ref_dw); free(counters); free(out_routed); free(out_fused); free(out_m3);
    free(mid_fp8_routed); free(mid_sc_routed); free(mid_fp8_sh0); free(mid_sc_sh0);
    free(mid_fp8_fused); free(mid_sc_fused);
    free(tasks_routed); free(tasks_ex);
    free(x_f32); free(x_fp8); free(x_sc);
    free(w1_w); free(w1_s); free(w3_w); free(w3_s); free(w2_w640); free(w2_s640);
    free(sh_w1); free(sh_w1s); free(sh_w3); free(sh_w3s); free(sh_w2); free(sh_w2s);
}

int main(void) {
    test_abi_layout();
    test_max_tasks_bound();

    /* Backbone Small-M sweep: M = 6, 12, 24, 48, 96 (E=384, top_k=6), normal + hot overflow */
    const uint32_t backbone_ms[] = { 6U, 12U, 24U, 48U, 96U };
    for (size_t i = 0; i < sizeof(backbone_ms) / sizeof(backbone_ms[0]); i++) {
        verify_task_compaction(backbone_ms[i], 6U, 384U, 1001U + (uint32_t)i * 7U, 0);
        verify_task_compaction(backbone_ms[i], 6U, 384U, 2001U + (uint32_t)i * 7U, 1);
    }

    /* DSpark sweep: M = 5, 10, 40 (E=128, top_k=3), normal + hot overflow */
    const uint32_t dspark_ms[] = { 5U, 10U, 40U };
    for (size_t i = 0; i < sizeof(dspark_ms) / sizeof(dspark_ms[0]); i++) {
        verify_task_compaction(dspark_ms[i], 3U, 128U, 3001U + (uint32_t)i * 7U, 0);
        verify_task_compaction(dspark_ms[i], 3U, 128U, 4001U + (uint32_t)i * 7U, 1);
    }

    test_k576_vs_k640_bit_identity_and_clamp();
    test_implicit_shared_fp8_fusion();

    printf("[PASS] test_dsv41_moe_dispatch: %d assertions passed\n", g_pass);
    return 0;
}
