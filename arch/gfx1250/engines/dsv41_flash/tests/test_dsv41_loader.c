// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/tests/test_dsv41_loader.c
 * CPU-Only Unit & Integration Test Suite for DeepSeek-V4.1-Flash Loader/Plan
 *
 * Tests:
 *   1. Constants, layer bitmasks, KV geometry, and Dsv41Layer ABI invariants
 *   2. Real model.safetensors.index.json (96,085 tensors) TP4 Shard Plan:
 *      - 96,085 / 96,085 classified, 0 unknown, 0 duplicate, 0 missing
 *      - Exact 510,286,023,000 B total size agreement
 *      - Exact 4-rank coverage & per-rank HBM / Host-Pinned Engram totals
 *   3. Real model.safetensors.index.json EP4+DPA Shard Plan:
 *      - 96,085 / 96,085 classified, 96 backbone / 32 DSpark experts per rank
 *      - Exact per-rank HBM totals matching capacity analysis
 *   4. Real .safetensors header verification across all present shards in
 *      /mnt/data/models/DeepSeek-V4.1-Flash/ (zero body reads!)
 *   5. Bit-exact MXFP4 expert repack + inverse unpack round-trip across
 *      backbone & DSpark shapes (TP4 w1/w3 576x5120, TP4 w2 5120x576->640 pad,
 *      EP4 whole-expert 2304x5120 & 5120x2304, RAW & WMMA_PRESWAP scales)
 *   6. Real checkpoint MXFP4 byte round-trip on layers.0.ffn.experts.0.{w1,w2}
 *      (if model-00003-of-00048.safetensors is mounted read-only)
 *   7. Synthetic two-shard header verification regression suite (valid, partial
 *      re-scan stale-flag reset, reshuffled/moved shards, repeated tensor across
 *      shards, duplicate tensor within shard, wrong shape, wrong dtype, OOB
 *      data_offsets, extra/unexpected tensor, missing tensor in present shard)
 *   8. Dense FP8 WMMA packer/unpacker & TP4 shard sizing across all 13 DSv4.1
 *      TP4 dense FP8 GEMM shapes (wqkv_a, wq_b, wo_a G=2, wo_b, iq_b,
 *      shared_gate_up, shared_down K=576->640, main_proj, draft_ctx_wkv,
 *      draft_ctx_wkv_stacked, engram_wkv, compressor_r2 G=2, compressor_r1)
 *      + fused concat & slice tests
 *   9. Negative tests for dense FP8 WMMA packer/unpacker (0xFF NaN scale,
 *      invalid N/K alignment & zero, NULL ptrs, small cap, pad corruption)
 *      + E8M0 NaN validator (dsv41_validate_no_nan_e8m0{,_ex})
 *  10. Real checkpoint dense FP8 tensor packing & round-trip verification
 *      (layers.0.ffn.shared_experts.w2 4-rank TP4 K=576->640,
 *      layers.2.attn.indexer.wq_b, mtp.0.main_proj, mtp.0.attn.wkv)
 *  11. BF16 -> 32x32 MXFP8 quantizer + direct WMMA packer unit & negative tests
 *      (all-zero blocks, RNE ties-to-even, ragged K=576->640, compressor_r2 G=2,
 *      NaN/Inf rejection without mutating dst)
 *  12. Real checkpoint BF16 compressor quant+pack verification
 *      (layers.2.attn.compressor.{wkv,wgate,norm}, layers.20.attn.compressor.{wkv,norm})
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../dsv41_consts.h"
#include "../dsv41_weights.h"

#define DEFAULT_INDEX_PATH "model.safetensors.index.json"
#define DEFAULT_MODEL_DIR  "/mnt/data/models/DeepSeek-V4.1-Flash"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);               \
        fprintf(stderr, __VA_ARGS__);                                        \
        fputc('\n', stderr);                                                 \
    }                                                                        \
} while (0)

static int popcount64(uint64_t x) {
    int c = 0;
    while (x) { x &= (x - 1ULL); c++; }
    return c;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* ----------------------------------------------------------------------------
 * Test 1: Constants, Layer Masks, KV Geometry, IEEE-754 F32, Struct ABI
 * ---------------------------------------------------------------------------- */
static void test_constants_and_masks(void) {
    printf("=== Test 1: Constants, Layer Bitmasks & KV Geometry ===\n");

    uint64_t m_a = DSV41_MASK_WINDOW;
    uint64_t m_b = DSV41_MASK_KV_OWNER;
    uint64_t m_c = DSV41_MASK_REINDEX;
    uint64_t m_d = DSV41_MASK_REUSE;
    uint64_t all40 = (1ULL << DSV41_N_LAYER) - 1ULL;

    CHECK((m_a | m_b | m_c | m_d) == all40, "A|B|C|D must cover all 40 backbone layers");
    CHECK((m_a & m_b) == 0 && (m_a & m_c) == 0 && (m_a & m_d) == 0, "Type A disjoint");
    CHECK((m_b & m_c) == 0 && (m_b & m_d) == 0 && (m_c & m_d) == 0, "Types B/C/D disjoint");
    CHECK(popcount64(m_a) == 2,  "Type A (WINDOW) count == 2");
    CHECK(popcount64(m_b) == 4,  "Type B (FULL/KV_OWNER) count == 4");
    CHECK(popcount64(m_c) == 4,  "Type C (REINDEX) count == 4");
    CHECK(popcount64(m_d) == 30, "Type D (REUSE) count == 30");
    CHECK(popcount64(DSV41_MASK_KV_OWNER_R2) == 3, "Ratio-2 KV owners == 3 (L2,8,14)");
    CHECK(popcount64(DSV41_MASK_KV_OWNER_R1) == 1, "Ratio-1 KV owners == 1 (L20)");
    CHECK((DSV41_MASK_KV_OWNER_R2 | DSV41_MASK_KV_OWNER_R1) == m_b, "R2|R1 == KV_OWNER");
    CHECK((m_b | m_c) == DSV41_MASK_INDEX_SOURCE, "INDEX_SOURCE == KV_OWNER | REINDEX");
    CHECK(popcount64(DSV41_MASK_RATIO2) == 18, "Ratio-2 layers == 18 (L2..19)");
    CHECK(popcount64(DSV41_MASK_RATIO1) == 20, "Ratio-1 layers == 20 (L20..39)");
    CHECK((m_a | DSV41_MASK_RATIO2 | DSV41_MASK_RATIO1) == all40, "ratio0|ratio2|ratio1 == 40");
    CHECK(popcount64(DSV41_MASK_ENGRAM) == 2, "Engram layers == 2 (L1, L14)");
    CHECK(popcount64(DSV41_MASK_DSPARK_TARGET) == 3, "DSpark targets == 3 (L37..39)");
    CHECK(popcount64(DSV41_MASK_DRAFT) == 3, "DSpark draft layers == 3 (L40..42)");

    /* KV geometry checks */
    CHECK(DSV41_KV_WIN_ROW_BYTES == 512 + 16, "Window row == 528 B");
    CHECK(DSV41_KV_MAIN_FP4_ROW_BYTES == 256 + 32, "Main FP4 row == 288 B");
    CHECK(DSV41_KV_IDX_FP4_ROW_BYTES == 64 + 4, "Index FP4 row == 68 B");
    CHECK(DSV41_KV_PAGE_FP4_BPT == 890, "FP4/FP4 PAGE == 890 B/tok");
    CHECK(DSV41_KV_PAGE128_FP4_BYTES == (uint64_t)DSV41_KV_BLOCK_SIZE * 890ULL, "128-tok page == 113,920 B");
    CHECK(DSV41_KV_PAGE128_MAIN_ROWS * (DSV41_KV_MAIN_FP4_ROW_BYTES + DSV41_KV_IDX_FP4_ROW_BYTES)
          == DSV41_KV_PAGE128_FP4_BYTES, "320 * (288 + 68) == 113,920 B");
    CHECK(DSV41_SWA_RING_SLOTS == DSV41_SLIDING_WINDOW + DSV41_DSPARK_BLOCK_SIZE, "SWA ring == 133 slots");
    CHECK(DSV41_SWA_RING_BYTES == DSV41_TOTAL_LAYERS * DSV41_SWA_RING_SLOTS * DSV41_KV_WIN_ROW_BYTES,
          "SWA ring bytes == 3,019,632");

    /* Parallelism & padding invariants */
    CHECK(DSV41_TP4_VOCAB * 4 == DSV41_VOCAB, "TP4 vocab exact");
    CHECK(DSV41_TP4_MOE_INTER * 4 == DSV41_MOE_INTER, "TP4 moe_inter == 576 exact");
    CHECK(DSV41_TP4_MOE_INTER_PAD128 == 640 && (DSV41_TP4_MOE_INTER_PAD128 % 128) == 0,
          "TP4 w2 K padded to 640 (multiple of 128)");
    CHECK(DSV41_TP4_ENGRAM_L1_ROWS * 4ULL == DSV41_ENGRAM_NUM_EMB_L1, "Engram L1 divisible by 4");
    CHECK(DSV41_TP4_ENGRAM_L14_ROWS_CEIL * 3ULL + DSV41_TP4_ENGRAM_L14_ROWS_LAST
          == DSV41_ENGRAM_NUM_EMB_L14, "Engram L14 4-rank sum exact");

    /* IEEE-754 F32 bit patterns */
    CHECK(f32_to_bits(1e-20f) == DSV41_RMS_NORM_EPS_F32, "rms_norm_eps 1e-20f hex match");
    CHECK(f32_to_bits(1e-6f)  == DSV41_HC_EPS_F32,       "hc_eps 1e-6f hex match");
    CHECK(f32_to_bits(10.0f)  == DSV41_SWIGLU_LIMIT_F32, "swiglu_limit 10.0f hex match");
    CHECK(f32_to_bits(1.5f)   == DSV41_ROUTED_SCALE_F32, "routed_scale 1.5f hex match");
    CHECK(sizeof(Dsv41Layer) == 512, "sizeof(Dsv41Layer) == 512");

    printf("  Constants & geometry checks complete.\n");
}

/* ----------------------------------------------------------------------------
 * Test 2 & 3: Real 96,085-Tensor Index Parse & Coverage Verification
 * ---------------------------------------------------------------------------- */
static void print_plan_summary(const char *label, const dsv41_index_t *idx) {
    const dsv41_plan_summary_t *s = &idx->summary;
    printf("\n--- %s Summary (%" PRIu64 " tensors, %.6f GB total) ---\n",
           label, s->total_tensors, (double)s->sum_expected_bytes / 1e9);
    for (int p = 1; p <= SHARD_SKIP_VISION; p++) {
        printf("  %-18s : %6" PRIu64 " tensors  | %15" PRIu64 " B (%8.4f GB)\n",
               dsv41_policy_name((dsv41_shard_policy_t)p),
               s->count_by_policy[p], s->bytes_by_policy[p],
               (double)s->bytes_by_policy[p] / 1e9);
    }
    printf("  Backbone routed    : %6" PRIu64 " tensors  | %15" PRIu64 " B (%8.4f GB)\n",
           s->backbone_routed_count, s->backbone_routed_bytes, (double)s->backbone_routed_bytes / 1e9);
    printf("  DSpark MTP (all)   : %6" PRIu64 " tensors  | %15" PRIu64 " B (%8.4f GB) [routed: %" PRIu64 " / %.4f GB]\n",
           s->dspark_count, s->dspark_total_bytes, (double)s->dspark_total_bytes / 1e9,
           s->dspark_routed_count, (double)s->dspark_routed_bytes / 1e9);
    printf("  Engram host tables : %6" PRIu64 " tensors  | %15" PRIu64 " B (%8.4f GB)\n",
           s->engram_table_count, s->engram_table_bytes, (double)s->engram_table_bytes / 1e9);
    printf("  Skipped vision     : %6" PRIu64 " tensors  | %15" PRIu64 " B (%8.4f GB)\n",
           s->vision_skip_count, s->vision_skip_bytes, (double)s->vision_skip_bytes / 1e9);
    for (int r = 0; r < DSV41_TP4_SIZE; r++) {
        printf("  Rank %d: HBM_src=%13" PRIu64 " B (%7.4f GB) | HBM_dst(pad)=%13" PRIu64 " B (%7.4f GB) "
               "| DSpark_src=%10" PRIu64 " B (%6.4f GB) | HostEngram=%13" PRIu64 " B (%7.4f GB) | tensors=%" PRIu64 "\n",
               r,
               s->rank_hbm_src_bytes[r], (double)s->rank_hbm_src_bytes[r] / 1e9,
               s->rank_hbm_dst_bytes[r], (double)s->rank_hbm_dst_bytes[r] / 1e9,
               s->rank_hbm_dspark_src_bytes[r], (double)s->rank_hbm_dspark_src_bytes[r] / 1e9,
               s->rank_host_engram_bytes[r], (double)s->rank_host_engram_bytes[r] / 1e9,
               s->rank_tensor_count[r]);
    }
}

static void verify_plan_coverage(const dsv41_index_t *idx, bool is_tp4) {
    const dsv41_plan_summary_t *s = &idx->summary;

    CHECK(s->total_tensors == DSV41_CKPT_N_TENSORS,
          "Expected %d tensors, got %" PRIu64, DSV41_CKPT_N_TENSORS, s->total_tensors);
    CHECK(s->unknown_tensors == 0, "0 unknown tensors (got %" PRIu64 ")", s->unknown_tensors);
    CHECK(s->duplicate_tensors == 0, "0 duplicate tensors (got %" PRIu64 ")", s->duplicate_tensors);
    CHECK(s->metadata_total_size == DSV41_CKPT_TOTAL_BYTES,
          "metadata.total_size == %" PRIu64, (uint64_t)DSV41_CKPT_TOTAL_BYTES);
    CHECK(s->sum_expected_bytes == DSV41_CKPT_TOTAL_BYTES,
          "sum(expected_bytes) == %" PRIu64 " (got %" PRIu64 ")",
          (uint64_t)DSV41_CKPT_TOTAL_BYTES, s->sum_expected_bytes);

    /* Policy counts must partition all 96,085 tensors */
    uint64_t policy_sum = 0;
    for (int p = 1; p <= SHARD_SKIP_VISION; p++) policy_sum += s->count_by_policy[p];
    CHECK(policy_sum == DSV41_CKPT_N_TENSORS, "Policy counts sum to 96,085");

    /* Verify exact per-tensor rank coverage across all 96,085 tensors */
    uint64_t cov_errs = 0;
    uint64_t engram_l1_w_rows = 0, engram_l14_w_rows = 0;
    for (size_t i = 0; i < idx->num_tensors; i++) {
        const dsv41_tensor_plan_t *tp = &idx->tensors[i];
        int n_present = 0;
        uint64_t sum_src = 0;
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            if (tp->rank[r].present) {
                n_present++;
                sum_src += tp->rank[r].src_bytes;
            }
        }
        if (tp->policy == SHARD_SKIP_VISION) {
            if (n_present != 0 || tp->mem_tier != MEM_NONE) cov_errs++;
        } else if (tp->policy == SHARD_REPLICATED) {
            if (n_present != 4 || sum_src != tp->expected_bytes * 4ULL) cov_errs++;
        } else if (tp->policy == SHARD_COL || tp->policy == SHARD_ROW) {
            if (n_present != 4 || sum_src != tp->expected_bytes) cov_errs++;
        } else if (tp->policy == SHARD_EXPERT_COL || tp->policy == SHARD_EXPERT_ROW) {
            if (is_tp4) {
                if (n_present != 4 || sum_src != tp->expected_bytes) cov_errs++;
            } else {
                if (n_present != 1 || sum_src != tp->expected_bytes) cov_errs++;
            }
        } else {
            cov_errs++;
        }

        if (tp->kind == DSV41_TK_ENGRAM_EMBED && !tp->is_scale) {
            if (tp->mem_tier != MEM_HOST_PINNED) cov_errs++;
            for (int r = 0; r < DSV41_TP4_SIZE; r++) {
                if (tp->layer_idx == DSV41_ENGRAM_LAYER_0) engram_l1_w_rows += tp->rank[r].row_count;
                if (tp->layer_idx == DSV41_ENGRAM_LAYER_1) engram_l14_w_rows += tp->rank[r].row_count;
            }
        }
    }
    CHECK(cov_errs == 0, "Per-tensor rank coverage errors == 0 (got %" PRIu64 ")", cov_errs);
    CHECK(engram_l1_w_rows == DSV41_ENGRAM_NUM_EMB_L1, "Engram L1 4-rank rows exact");
    CHECK(engram_l14_w_rows == DSV41_ENGRAM_NUM_EMB_L14, "Engram L14 4-rank rows exact");

    /* All 4 ranks must have identical HBM byte budgets */
    for (int r = 1; r < DSV41_TP4_SIZE; r++) {
        CHECK(s->rank_hbm_src_bytes[r] == s->rank_hbm_src_bytes[0], "Balanced HBM src bytes across ranks");
        CHECK(s->rank_hbm_dst_bytes[r] == s->rank_hbm_dst_bytes[0], "Balanced HBM dst bytes across ranks");
    }

    /* Sum of host-pinned Engram across 4 ranks == exact Engram table bytes */
    uint64_t total_host_engram = 0;
    for (int r = 0; r < DSV41_TP4_SIZE; r++) total_host_engram += s->rank_host_engram_bytes[r];
    CHECK(total_host_engram == s->engram_table_bytes, "Host Engram sum across 4 ranks exact");

    /* Exact count of vision-only skipped tensors: 259 vision + 4 aligner + 3 image_* + 43 bias_vl = 309 */
    CHECK(s->vision_skip_count == 309, "Skipped vision tensor count == 309 (got %" PRIu64 ")", s->vision_skip_count);
    CHECK(s->backbone_routed_count == 40ULL * 384ULL * 6ULL, "Backbone routed count == 92,160");
    CHECK(s->dspark_routed_count == 3ULL * 128ULL * 6ULL, "DSpark routed count == 2,304");

    /* Verify vocab/Markov sharding policy & exact per-rank HBM byte accounting:
     *   - mtp.2.markov_head.embed.weight [129280, 256] BF16 (66,191,360 B) is REPLICATED even on TP4
     *     (+49,643,520 B/rank vs vocab-sharded, eliminating 5 TP4 exchanges during Markov drafting).
     *   - mtp.2.markov_head.head.weight, main embed.weight, and main head.weight remain vocab-sharded
     *     (SHARD_COL, 32,320 rows/rank) on TP4 and replicated on EP4+DPA. */
    const dsv41_tensor_plan_t *tp_embed = NULL, *tp_head = NULL;
    const dsv41_tensor_plan_t *tp_mk_embed = NULL, *tp_mk_head = NULL;
    for (size_t i = 0; i < idx->num_tensors; i++) {
        const dsv41_tensor_plan_t *tp = &idx->tensors[i];
        if (strcmp(tp->name, "embed.weight") == 0)                   tp_embed = tp;
        if (strcmp(tp->name, "head.weight") == 0)                    tp_head = tp;
        if (strcmp(tp->name, "mtp.2.markov_head.embed.weight") == 0) tp_mk_embed = tp;
        if (strcmp(tp->name, "mtp.2.markov_head.head.weight") == 0)  tp_mk_head = tp;
    }
    CHECK(tp_embed && tp_head && tp_mk_embed && tp_mk_head,
          "Found embed, head, mtp.2.markov_head.{embed,head} in index");
    if (tp_embed && tp_head && tp_mk_embed && tp_mk_head) {
        CHECK(tp_mk_embed->policy == SHARD_REPLICATED &&
              tp_mk_embed->expected_bytes == 66191360ULL,
              "mtp.2.markov_head.embed.weight is SHARD_REPLICATED (66,191,360 B)");
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            CHECK(tp_mk_embed->rank[r].present == 1 &&
                  tp_mk_embed->rank[r].row_start == 0ULL &&
                  tp_mk_embed->rank[r].row_count == DSV41_VOCAB &&
                  tp_mk_embed->rank[r].src_bytes == 66191360ULL &&
                  tp_mk_embed->rank[r].dst_bytes == 66191360ULL,
                  "Rank %d mtp.2.markov_head.embed.weight full 66,191,360 B replica", r);
        }
        if (is_tp4) {
            CHECK(tp_mk_head->policy == SHARD_COL &&
                  tp_embed->policy == SHARD_COL &&
                  tp_head->policy == SHARD_COL,
                  "TP4 keeps markov_head.head, main embed, and main head vocab-sharded (SHARD_COL)");
            for (int r = 0; r < DSV41_TP4_SIZE; r++) {
                CHECK(tp_mk_head->rank[r].row_count == DSV41_TP4_VOCAB &&
                      tp_mk_head->rank[r].src_bytes == 16547840ULL &&
                      tp_embed->rank[r].row_count == DSV41_TP4_VOCAB &&
                      tp_head->rank[r].row_count == DSV41_TP4_VOCAB,
                      "TP4 rank %d vocab-sharded tables have 32,320 rows/rank", r);
            }
            CHECK(s->count_by_policy[SHARD_COL] == 394ULL &&
                  s->count_by_policy[SHARD_REPLICATED] == 746ULL,
                  "TP4 policy counts: SHARD_COL=394, SHARD_REPLICATED=746 (got %" PRIu64 ", %" PRIu64 ")",
                  s->count_by_policy[SHARD_COL], s->count_by_policy[SHARD_REPLICATED]);
            CHECK(s->rank_hbm_src_bytes[0] == 77590461768ULL,
                  "TP4 HBM_src/rank == 77,590,461,768 B (+49,643,520 B) (got %" PRIu64 ")",
                  s->rank_hbm_src_bytes[0]);
            CHECK(s->rank_hbm_dst_bytes[0] == 80345281288ULL,
                  "TP4 HBM_dst/rank == 80,345,281,288 B (+49,643,520 B) (got %" PRIu64 ")",
                  s->rank_hbm_dst_bytes[0]);
            CHECK(s->rank_hbm_dspark_src_bytes[0] == 2124441480ULL,
                  "TP4 DSpark_src/rank == 2,124,441,480 B (+49,643,520 B) (got %" PRIu64 ")",
                  s->rank_hbm_dspark_src_bytes[0]);
        } else {
            CHECK(tp_mk_head->policy == SHARD_REPLICATED &&
                  tp_embed->policy == SHARD_REPLICATED &&
                  tp_head->policy == SHARD_REPLICATED,
                  "EP4+DPA replicates vocab & Markov tables");
            CHECK(s->rank_hbm_src_bytes[0] == 84559433544ULL &&
                  s->rank_hbm_dst_bytes[0] == 84559433544ULL &&
                  s->rank_hbm_dspark_src_bytes[0] == 2518288776ULL,
                  "EP4+DPA per-rank HBM bytes unchanged (got src=%" PRIu64 " dst=%" PRIu64 ")",
                  s->rank_hbm_src_bytes[0], s->rank_hbm_dst_bytes[0]);
        }
    }
}

/* ----------------------------------------------------------------------------
 * Test 5: Bit-Exact MXFP4 Expert Repack & Unpack Round-Trip
 * ---------------------------------------------------------------------------- */
static void run_repack_case(const char                *label,
                            uint32_t                   n_full,
                            uint32_t                   k_full,
                            uint32_t                   n_off,
                            uint32_t                   n_len,
                            uint32_t                   k_off,
                            uint32_t                   k_len,
                            uint32_t                   k_pad,
                            dsv41_mxfp4_scale_layout_t layout) {
    const size_t full_w_sz = (size_t)n_full * (k_full / 2U);
    const size_t full_s_sz = (size_t)n_full * (k_full / 32U);
    const size_t rep_w_sz  = (size_t)n_len  * (k_pad  / 2U);
    const size_t rep_s_sz  = (size_t)n_len  * (k_pad  / 32U);
    const size_t sl_w_sz   = (size_t)n_len  * (k_len  / 2U);
    const size_t sl_s_sz   = (size_t)n_len  * (k_len  / 32U);

    uint8_t *w_src = (uint8_t *)malloc(full_w_sz);
    uint8_t *s_src = (uint8_t *)malloc(full_s_sz);
    uint8_t *w_rep = (uint8_t *)malloc(rep_w_sz);
    uint8_t *s_rep = (uint8_t *)malloc(rep_s_sz);
    uint8_t *w_rec = (uint8_t *)malloc(sl_w_sz);
    uint8_t *s_rec = (uint8_t *)malloc(sl_s_sz);
    CHECK(w_src && s_src && w_rep && s_rep && w_rec && s_rec, "%s: alloc", label);

    /* Fill deterministic non-repeating nibble & UE8M0 patterns (avoiding 0xFF NaN) */
    for (size_t i = 0; i < full_w_sz; i++) {
        w_src[i] = (uint8_t)(((i * 131U) ^ (i >> 5) ^ 0x5AU) & 0xFFU);
    }
    for (size_t i = 0; i < full_s_sz; i++) {
        s_src[i] = (uint8_t)(1U + ((i * 37U + (i >> 4)) % 253U));
    }

    /* Poison destination buffers to catch any unwritten pad bytes */
    memset(w_rep, 0xEE, rep_w_sz);
    memset(s_rep, 0xEE, rep_s_sz);

    int rc1 = dsv41_repack_mxfp4_expert(w_src, s_src, n_full, k_full,
                                        n_off, n_len, k_off, k_len, k_pad,
                                        layout, w_rep, s_rep);
    CHECK(rc1 == 0, "%s: repack rc==0", label);

    /* Directly verify WMMA preswap layout when enabled */
    if (layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP) {
        size_t s_errs = 0;
        const size_t src_s_stride = k_full / 32U;
        const size_t dst_s_stride = k_pad  / 32U;
        const size_t copy_s_bytes = k_len  / 32U;
        const size_t k_off_s      = k_off  / 32U;
        for (uint32_t r = 0; r < n_len; r++) {
            const uint8_t *sr = s_src + (size_t)(n_off + r) * src_s_stride + k_off_s;
            const uint8_t *dr = s_rep + (size_t)r * dst_s_stride;
            for (size_t g = 0; g < dst_s_stride; g += 4) {
                uint8_t b0 = (g + 0 < copy_s_bytes) ? sr[g + 0] : 127;
                uint8_t b1 = (g + 1 < copy_s_bytes) ? sr[g + 1] : 127;
                uint8_t b2 = (g + 2 < copy_s_bytes) ? sr[g + 2] : 127;
                uint8_t b3 = (g + 3 < copy_s_bytes) ? sr[g + 3] : 127;
                if (dr[g + 0] != b0 || dr[g + 1] != b2 || dr[g + 2] != b1 || dr[g + 3] != b3) {
                    s_errs++;
                }
            }
        }
        CHECK(s_errs == 0, "%s: WMMA preswap scale verification (errs=%zu)", label, s_errs);
    }

    int rc2 = dsv41_unpack_mxfp4_expert(w_rep, s_rep, n_len, k_len, k_pad,
                                        layout, w_rec, s_rec, true);
    CHECK(rc2 == 0, "%s: unpack + pad verify rc==0", label);

    /* Bit-exact check on every single nibble and every single UE8M0 scale byte */
    size_t w_mism = 0, s_mism = 0;
    for (uint32_t r = 0; r < n_len; r++) {
        const uint8_t *ew = w_src + (size_t)(n_off + r) * (k_full / 2U) + (k_off / 2U);
        const uint8_t *gw = w_rec + (size_t)r * (k_len / 2U);
        for (uint32_t b = 0; b < k_len / 2U; b++) {
            if ((ew[b] & 0x0F) != (gw[b] & 0x0F) || ((ew[b] >> 4) & 0x0F) != ((gw[b] >> 4) & 0x0F)) {
                w_mism++;
            }
        }
        const uint8_t *es = s_src + (size_t)(n_off + r) * (k_full / 32U) + (k_off / 32U);
        const uint8_t *gs = s_rec + (size_t)r * (k_len / 32U);
        for (uint32_t b = 0; b < k_len / 32U; b++) {
            if (es[b] != gs[b]) s_mism++;
        }
    }
    CHECK(w_mism == 0, "%s: bit-exact FP4 nibble round-trip (mism=%zu)", label, w_mism);
    CHECK(s_mism == 0, "%s: bit-exact UE8M0 scale round-trip (mism=%zu)", label, s_mism);

    free(w_src); free(s_src); free(w_rep); free(s_rep); free(w_rec); free(s_rec);
}

static void test_mxfp4_repacker(void) {
    printf("\n=== Test 5: MXFP4 Expert Repacker Bit-Exact Round-Trips ===\n");

    /* Backbone & DSpark TP4 col-split w1/w3: [2304, 5120] -> rank 2 slice [576, 5120] */
    run_repack_case("TP4 w1/w3 RAW [2304x5120 -> r2 576x5120]",
                    2304, 5120, 2 * 576, 576, 0, 5120, 5120, DSV41_MXFP4_SCALE_RAW);
    run_repack_case("TP4 w1/w3 PRESWAP [2304x5120 -> r3 576x5120]",
                    2304, 5120, 3 * 576, 576, 0, 5120, 5120, DSV41_MXFP4_SCALE_WMMA_PRESWAP);

    /* Backbone & DSpark TP4 row-split w2: [5120, 2304] -> rank 1 slice [5120, 576] (unpadded & 640-padded!) */
    run_repack_case("TP4 w2 RAW unpadded [5120x2304 -> r1 5120x576]",
                    5120, 2304, 0, 5120, 1 * 576, 576, 576, DSV41_MXFP4_SCALE_RAW);
    run_repack_case("TP4 w2 RAW WMMA-pad [5120x2304 -> r1 5120x640]",
                    5120, 2304, 0, 5120, 1 * 576, 576, 640, DSV41_MXFP4_SCALE_RAW);
    run_repack_case("TP4 w2 PRESWAP WMMA-pad [5120x2304 -> r3 5120x640]",
                    5120, 2304, 0, 5120, 3 * 576, 576, 640, DSV41_MXFP4_SCALE_WMMA_PRESWAP);

    /* EP4 whole-expert shapes: [2304, 5120] and [5120, 2304] (0 padding needed) */
    run_repack_case("EP4 w1/w3 RAW [2304x5120]",
                    2304, 5120, 0, 2304, 0, 5120, 5120, DSV41_MXFP4_SCALE_RAW);
    run_repack_case("EP4 w2 PRESWAP [5120x2304]",
                    5120, 2304, 0, 5120, 0, 2304, 2304, DSV41_MXFP4_SCALE_WMMA_PRESWAP);

    /* Negative test: WMMA_PRESWAP with non-128-multiple k_pad=576 must fail cleanly */
    uint8_t dummy[64] = {0};
    int bad_rc = dsv41_repack_mxfp4_expert(dummy, dummy, 1, 576, 0, 1, 0, 576, 576,
                                           DSV41_MXFP4_SCALE_WMMA_PRESWAP, dummy, dummy);
    CHECK(bad_rc != 0, "WMMA_PRESWAP rejects k_pad=576 (must be multiple of 128)");

    printf("  All synthetic MXFP4 round-trip cases passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 6: Real Checkpoint Expert Byte Round-Trip (read-only on real shard)
 * ---------------------------------------------------------------------------- */
static void test_real_checkpoint_expert_repack(const char *model_dir) {
    char shard_path[1024];
    snprintf(shard_path, sizeof(shard_path), "%s/model-00003-of-00048.safetensors", model_dir);

    dsv41_st_hdr_t hdr;
    if (dsv41_parse_safetensors_header(shard_path, &hdr) != 0) {
        printf("\n=== Test 6: Skipped (model-00003-of-00048.safetensors not present) ===\n");
        return;
    }

    printf("\n=== Test 6: Real Checkpoint MXFP4 Byte Round-Trip (layers.0.ffn.experts.0.w2) ===\n");
    const dsv41_st_hdr_entry_t *ew = NULL, *es = NULL;
    for (size_t i = 0; i < hdr.num_entries; i++) {
        if (strcmp(hdr.entries[i].name, "layers.0.ffn.experts.0.w2.weight") == 0) ew = &hdr.entries[i];
        if (strcmp(hdr.entries[i].name, "layers.0.ffn.experts.0.w2.scale") == 0)  es = &hdr.entries[i];
    }
    CHECK(ew != NULL && es != NULL, "Found layers.0.ffn.experts.0.w2.{weight,scale} in shard 3");
    if (ew && es) {
        const size_t w_sz = (size_t)(ew->off_end - ew->off_start);
        const size_t s_sz = (size_t)(es->off_end - es->off_start);
        CHECK(w_sz == DSV41_EXP_FULL_W2_W_BYTES && s_sz == DSV41_EXP_FULL_W2_S_BYTES,
              "Real w2 byte lengths match constants");

        FILE *fp = fopen(shard_path, "rb");
        CHECK(fp != NULL, "Open shard 3 read-only");
        uint8_t *w_raw = (uint8_t *)malloc(w_sz);
        uint8_t *s_raw = (uint8_t *)malloc(s_sz);
        uint8_t *w_rep = (uint8_t *)malloc(DSV41_EXP_TP4_W2_PAD_W_BYTES);
        uint8_t *s_rep = (uint8_t *)malloc(DSV41_EXP_TP4_W2_PAD_S_BYTES);
        uint8_t *w_rec = (uint8_t *)malloc(DSV41_EXP_TP4_W2_RAW_W_BYTES);
        uint8_t *s_rec = (uint8_t *)malloc(DSV41_EXP_TP4_W2_RAW_S_BYTES);
        if (fp && w_raw && s_raw && w_rep && s_rep && w_rec && s_rec) {
            fseek(fp, (long)(hdr.data_section_offset + ew->off_start), SEEK_SET);
            size_t rw = fread(w_raw, 1, w_sz, fp);
            fseek(fp, (long)(hdr.data_section_offset + es->off_start), SEEK_SET);
            size_t rs = fread(s_raw, 1, s_sz, fp);
            CHECK(rw == w_sz && rs == s_sz, "Read real w2 weight + scale bytes");

            /* Repack all 4 TP4 ranks with 576->640 padding & WMMA_PRESWAP, then reconstruct */
            size_t total_diffs = 0;
            for (uint32_t rank = 0; rank < 4; rank++) {
                int r1 = dsv41_repack_mxfp4_expert(w_raw, s_raw, 5120, 2304,
                                                   0, 5120, rank * 576U, 576U, 640U,
                                                   DSV41_MXFP4_SCALE_WMMA_PRESWAP, w_rep, s_rep);
                int r2 = dsv41_unpack_mxfp4_expert(w_rep, s_rep, 5120, 576U, 640U,
                                                   DSV41_MXFP4_SCALE_WMMA_PRESWAP, w_rec, s_rec, true);
                if (r1 != 0 || r2 != 0) total_diffs++;
                for (uint32_t row = 0; row < 5120; row++) {
                    if (memcmp(w_rec + (size_t)row * 288U,
                               w_raw + (size_t)row * 1152U + (size_t)rank * 288U, 288U) != 0) {
                        total_diffs++;
                    }
                    if (memcmp(s_rec + (size_t)row * 18U,
                               s_raw + (size_t)row * 72U + (size_t)rank * 18U, 18U) != 0) {
                        total_diffs++;
                    }
                }
            }
            CHECK(total_diffs == 0, "Real shard-3 w2 4-rank TP4 repack+unpack bit-exact (diffs=%zu)", total_diffs);
            printf("  Verified 4-rank TP4 576->640 repack+unpack on real 5.90 MB w2 weight + 368 KB scales (0 diffs).\n");
        }
        if (fp) fclose(fp);
        free(w_raw); free(s_raw); free(w_rep); free(s_rep); free(w_rec); free(s_rec);
    }
    dsv41_free_safetensors_header(&hdr);
}

/* ----------------------------------------------------------------------------
 * Test 7: Synthetic Two-Shard Safetensors Header Verification Regression Suite
 * Covers all @cdx 167 red-team findings + bounds/dtype/extra/dup edge cases.
 * ---------------------------------------------------------------------------- */
static int write_text_file(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t len = strlen(text);
    size_t nw = fwrite(text, 1, len, fp);
    fclose(fp);
    return (nw == len) ? 0 : -1;
}

static int write_synth_safetensors(const char *path, const char *header_json, size_t payload_bytes) {
    size_t hlen = strlen(header_json);
    size_t pad = (8U - (hlen % 8U)) % 8U;
    uint64_t total_hlen = (uint64_t)(hlen + pad);

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    uint8_t le[8];
    for (int i = 0; i < 8; i++) le[i] = (uint8_t)((total_hlen >> (8 * i)) & 0xFFU);
    if (fwrite(le, 1, 8, fp) != 8) { fclose(fp); return -1; }
    if (fwrite(header_json, 1, hlen, fp) != hlen) { fclose(fp); return -1; }
    for (size_t i = 0; i < pad; i++) {
        if (fputc(' ', fp) == EOF) { fclose(fp); return -1; }
    }
    if (payload_bytes > 0) {
        uint8_t *zeros = (uint8_t *)calloc(1, payload_bytes);
        if (!zeros) { fclose(fp); return -1; }
        size_t nw = fwrite(zeros, 1, payload_bytes, fp);
        free(zeros);
        if (nw != payload_bytes) { fclose(fp); return -1; }
    }
    fclose(fp);
    return 0;
}

static int make_dir_checked(const char *path) {
    if (mkdir(path, 0700) == 0 || errno == EEXIST) return 0;
    return -1;
}

static void remove_case_dir(const char *dir) {
    char p[512];
    snprintf(p, sizeof(p), "%s/a.safetensors", dir);
    unlink(p);
    snprintf(p, sizeof(p), "%s/b.safetensors", dir);
    unlink(p);
    rmdir(dir);
}

static void test_header_verification_regressions(void) {
    printf("\n=== Test 7: Synthetic Two-Shard Header Verification Regressions ===\n");

    char root[256];
    snprintf(root, sizeof(root), "/tmp/dsv41_hdr_reg_%ld", (long)getpid());
    CHECK(make_dir_checked(root) == 0, "Create temp regression dir %s", root);

    /* Two-shard index:
     *   layers.0.attn_norm.weight (BF16 [5120], 10240 B) -> a.safetensors
     *   layers.1.attn_norm.weight (BF16 [5120], 10240 B) -> b.safetensors */
    char idx_path[384];
    snprintf(idx_path, sizeof(idx_path), "%s/index.json", root);
    const char *idx_json =
        "{\"metadata\":{\"total_size\":20480},"
        "\"weight_map\":{"
        "\"layers.0.attn_norm.weight\":\"a.safetensors\","
        "\"layers.1.attn_norm.weight\":\"b.safetensors\"}}";
    CHECK(write_text_file(idx_path, idx_json) == 0, "Write synthetic two-shard index.json");

    dsv41_index_t plan;
    int rc = dsv41_load_index(idx_path, DSV41_MODE_TP4, &plan);
    CHECK(rc == 0 && plan.num_tensors == 2, "Load synthetic two-shard index (rc=%d, n=%zu)", rc, plan.num_tensors);
    if (rc != 0 || plan.num_tensors != 2) {
        unlink(idx_path);
        rmdir(root);
        return;
    }

    const char *hdr_t0_ok =
        "{\"layers.0.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[0,10240]}}";
    const char *hdr_t1_ok =
        "{\"layers.1.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[0,10240]}}";
    const char *hdr_t1_bad_shape =
        "{\"layers.1.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4096],\"data_offsets\":[0,8192]}}";
    const char *hdr_t1_bad_dtype =
        "{\"layers.1.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[5120],\"data_offsets\":[0,20480]}}";
    const char *hdr_t1_bad_dtype_same_bytes =
        "{\"layers.1.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[2560],\"data_offsets\":[0,10240]}}";
    const char *hdr_t0_dup_in_shard =
        "{\"layers.0.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[0,10240]},"
        "\"layers.0.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[10240,20480]}}";
    const char *hdr_t0_with_extra =
        "{\"layers.0.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[0,10240]},"
        "\"layers.2.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[10240,20480]}}";

    char dir_ok[384], dir_partial[384], dir_moved[384], dir_repeat[384], dir_dup_in[384];
    char dir_wshape[384], dir_wdtype[384], dir_wdtype2[384], dir_oob[384], dir_extra[384], dir_empty[384];
    char fa[512], fb[512];

    snprintf(dir_ok,      sizeof(dir_ok),      "%s/ok",          root);
    snprintf(dir_partial, sizeof(dir_partial), "%s/partial",     root);
    snprintf(dir_moved,   sizeof(dir_moved),   "%s/moved",       root);
    snprintf(dir_repeat,  sizeof(dir_repeat),  "%s/repeat",      root);
    snprintf(dir_dup_in,  sizeof(dir_dup_in),  "%s/dup_in",      root);
    snprintf(dir_wshape,  sizeof(dir_wshape),  "%s/wrong_shape", root);
    snprintf(dir_wdtype,  sizeof(dir_wdtype),  "%s/wrong_dtype", root);
    snprintf(dir_wdtype2, sizeof(dir_wdtype2), "%s/wrong_dtype2", root);
    snprintf(dir_oob,     sizeof(dir_oob),     "%s/oob",         root);
    snprintf(dir_extra,   sizeof(dir_extra),   "%s/extra",       root);
    snprintf(dir_empty,   sizeof(dir_empty),   "%s/empty",       root);

    /* (a) Valid two-shard checkpoint */
    CHECK(make_dir_checked(dir_ok) == 0, "mkdir ok");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_ok);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_ok);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write ok/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_ok, 10240) == 0, "write ok/b");

    dsv41_verify_stats_t st;
    rc = dsv41_verify_shard_headers_ex(&plan, dir_ok, &st);
    CHECK(rc == 0 && st.shards_present == 2 && st.shards_missing == 0 &&
          st.verified_tensors == 2 && st.mismatches == 0 &&
          st.missing_in_present_shards == 0 && st.wrong_shard_tensors == 0 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 1 &&
          plan.tensors[0].hdr_dtype == DSV41_DTYPE_BF16 && plan.tensors[1].hdr_bytes == 10240,
          "(a) valid two-shard checkpoint PASS (rc=%d ver=%" PRIu64 " mism=%" PRIu64 " flags=%u%u)",
          rc, st.verified_tensors, st.mismatches,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (e) Partial second scan IMMEDIATELY after valid first scan on SAME plan:
     * must clear stale header_verified=1 & hdr_* on absent shard's tensor! */
    CHECK(make_dir_checked(dir_partial) == 0, "mkdir partial");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_partial);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write partial/a");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_partial, &st);
    CHECK(rc == 0 && st.shards_present == 1 && st.shards_missing == 1 &&
          st.verified_tensors == 1 && st.missing_in_present_shards == 0 && st.mismatches == 0 &&
          plan.tensors[0].header_verified == 1 &&
          plan.tensors[1].header_verified == 0 &&
          plan.tensors[1].hdr_dtype == DSV41_DTYPE_UNKNOWN &&
          plan.tensors[1].hdr_bytes == 0 &&
          plan.tensors[1].hdr_data_end == 0,
          "(e) partial second scan resets stale flag/metadata (rc=%d present=%u missing=%u ver=%" PRIu64 " flags=%u%u)",
          rc, st.shards_present, st.shards_missing, st.verified_tensors,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* Re-run ok first so both flags are 1 before testing failure modes */
    CHECK(dsv41_verify_shard_headers_ex(&plan, dir_ok, &st) == 0 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 1,
          "Prime plan with valid scan before failure checks");

    /* (b) Reshuffled two-shard checkpoint with stale index (tensors swapped between a & b) */
    CHECK(make_dir_checked(dir_moved) == 0, "mkdir moved");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_moved);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_moved);
    CHECK(write_synth_safetensors(fa, hdr_t1_ok, 10240) == 0, "write moved/a (has T1)");
    CHECK(write_synth_safetensors(fb, hdr_t0_ok, 10240) == 0, "write moved/b (has T0)");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_moved, &st);
    CHECK(rc != 0 && st.shards_present == 2 && st.verified_tensors == 0 &&
          st.wrong_shard_tensors == 2 && st.missing_in_present_shards == 2 &&
          st.mismatches > 0 &&
          plan.tensors[0].header_verified == 0 && plan.tensors[1].header_verified == 0,
          "(b) reshuffled/swapped shards FAIL (rc=%d ver=%" PRIu64 " wrong=%" PRIu64 " miss=%" PRIu64 " flags=%u%u)",
          rc, st.verified_tensors, st.wrong_shard_tensors, st.missing_in_present_shards,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (c) Repeated tensor across shards (T0 in a AND T0 in b, replacing T1) */
    CHECK(make_dir_checked(dir_repeat) == 0, "mkdir repeat");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_repeat);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_repeat);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write repeat/a (has T0)");
    CHECK(write_synth_safetensors(fb, hdr_t0_ok, 10240) == 0, "write repeat/b (has T0)");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_repeat, &st);
    CHECK(rc != 0 && st.shards_present == 2 && st.verified_tensors == 0 &&
          st.duplicate_tensors == 1 && st.wrong_shard_tensors == 1 &&
          st.missing_in_present_shards == 1 && st.mismatches > 0 &&
          plan.tensors[0].header_verified == 0 && plan.tensors[1].header_verified == 0,
          "(c) repeated tensor across shards FAIL (rc=%d ver=%" PRIu64 " dup=%" PRIu64 " wrong=%" PRIu64 " miss=%" PRIu64 " flags=%u%u)",
          rc, st.verified_tensors, st.duplicate_tensors, st.wrong_shard_tensors,
          st.missing_in_present_shards, plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (c2) Duplicate tensor inside a single shard (T0 twice in a, valid T1 in b) */
    CHECK(make_dir_checked(dir_dup_in) == 0, "mkdir dup_in");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_dup_in);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_dup_in);
    CHECK(write_synth_safetensors(fa, hdr_t0_dup_in_shard, 20480) == 0, "write dup_in/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_ok, 10240) == 0, "write dup_in/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_dup_in, &st);
    CHECK(rc != 0 && st.shards_present == 2 && st.verified_tensors == 1 &&
          st.duplicate_tensors == 1 && st.mismatches > 0 &&
          plan.tensors[0].header_verified == 0 && plan.tensors[1].header_verified == 1,
          "(c2) duplicate tensor inside single shard FAIL (rc=%d ver=%" PRIu64 " dup=%" PRIu64 " flags=%u%u)",
          rc, st.verified_tensors, st.duplicate_tensors,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (d1) Wrong shape in shard b (prime with valid ok scan first to verify stale-reset on failure) */
    CHECK(dsv41_verify_shard_headers_ex(&plan, dir_ok, &st) == 0, "Re-prime ok before wrong_shape");
    CHECK(make_dir_checked(dir_wshape) == 0, "mkdir wrong_shape");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_wshape);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_wshape);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write wrong_shape/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_bad_shape, 8192) == 0, "write wrong_shape/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_wshape, &st);
    CHECK(rc != 0 && st.shards_present == 2 && st.verified_tensors == 1 &&
          st.schema_mismatches == 1 && st.missing_in_present_shards == 0 && st.mismatches == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0 &&
          plan.tensors[1].hdr_bytes == 0,
          "(d1) wrong shape FAIL & clears header_verified (rc=%d ver=%" PRIu64 " mism=%" PRIu64 " flags=%u%u)",
          rc, st.verified_tensors, st.mismatches,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (d2) Wrong dtype in shard b (F32 [5120] and same-byte-count F32 [2560]) */
    CHECK(make_dir_checked(dir_wdtype) == 0, "mkdir wrong_dtype");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_wdtype);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_wdtype);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write wrong_dtype/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_bad_dtype, 20480) == 0, "write wrong_dtype/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_wdtype, &st);
    CHECK(rc != 0 && st.verified_tensors == 1 && st.schema_mismatches == 1 && st.mismatches == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(d2) wrong dtype F32 [5120] FAIL (rc=%d mism=%" PRIu64 " flags=%u%u)",
          rc, st.mismatches, plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    CHECK(make_dir_checked(dir_wdtype2) == 0, "mkdir wrong_dtype2");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_wdtype2);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_wdtype2);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write wrong_dtype2/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_bad_dtype_same_bytes, 10240) == 0, "write wrong_dtype2/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_wdtype2, &st);
    CHECK(rc != 0 && st.verified_tensors == 1 && st.schema_mismatches == 1 && st.mismatches == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(d3) wrong dtype same-byte-size F32 [2560] FAIL (rc=%d mism=%" PRIu64 " flags=%u%u)",
          rc, st.mismatches, plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (f) Truncated shard / out-of-bounds data_offsets */
    CHECK(make_dir_checked(dir_oob) == 0, "mkdir oob");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_oob);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_oob);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write oob/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_ok, 512) == 0, "write oob/b (truncated payload)");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_oob, &st);
    CHECK(rc != 0 && st.verified_tensors == 1 && st.schema_mismatches == 1 && st.mismatches == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(f) out-of-bounds data_offsets FAIL (rc=%d mism=%" PRIu64 " flags=%u%u)",
          rc, st.mismatches, plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (g) Extra/unexpected tensor in shard header not in index */
    CHECK(make_dir_checked(dir_extra) == 0, "mkdir extra");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_extra);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_extra);
    CHECK(write_synth_safetensors(fa, hdr_t0_with_extra, 20480) == 0, "write extra/a");
    CHECK(write_synth_safetensors(fb, hdr_t1_ok, 10240) == 0, "write extra/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_extra, &st);
    CHECK(rc != 0 && st.verified_tensors == 2 && st.extra_tensors == 1 && st.mismatches == 1,
          "(g) unexpected/extra tensor flagged (rc=%d extra=%" PRIu64 " mism=%" PRIu64 ")",
          rc, st.extra_tensors, st.mismatches);

    /* (h) Present empty shard missing its expected tensor */
    CHECK(make_dir_checked(dir_empty) == 0, "mkdir empty");
    snprintf(fa, sizeof(fa), "%s/a.safetensors", dir_empty);
    snprintf(fb, sizeof(fb), "%s/b.safetensors", dir_empty);
    CHECK(write_synth_safetensors(fa, hdr_t0_ok, 10240) == 0, "write empty/a");
    CHECK(write_synth_safetensors(fb, "{}", 0) == 0, "write empty/b");

    rc = dsv41_verify_shard_headers_ex(&plan, dir_empty, &st);
    CHECK(rc != 0 && st.shards_present == 2 && st.verified_tensors == 1 &&
          st.missing_in_present_shards == 1 && st.mismatches == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(h) present empty shard missing expected tensor FAIL (rc=%d miss=%" PRIu64 " flags=%u%u)",
          rc, st.missing_in_present_shards,
          plan.tensors[0].header_verified, plan.tensors[1].header_verified);

    /* (i) Exact @cdx 167 sequential wrapper check: ok -> partial -> wrong_shape -> moved -> repeat */
    uint32_t w_shards = 0;
    uint64_t w_ver = 0, w_mism = 0;
    rc = dsv41_verify_shard_headers(&plan, dir_ok, &w_shards, &w_ver, &w_mism);
    CHECK(rc == 0 && w_shards == 2 && w_ver == 2 && w_mism == 0 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 1,
          "(i.1) wrapper ok");
    rc = dsv41_verify_shard_headers(&plan, dir_partial, &w_shards, &w_ver, &w_mism);
    CHECK(rc == 0 && w_shards == 1 && w_ver == 1 && w_mism == 0 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(i.2) wrapper partial");
    rc = dsv41_verify_shard_headers(&plan, dir_wshape, &w_shards, &w_ver, &w_mism);
    CHECK(rc != 0 && w_shards == 2 && w_ver == 1 && w_mism == 1 &&
          plan.tensors[0].header_verified == 1 && plan.tensors[1].header_verified == 0,
          "(i.3) wrapper wrong_shape");
    rc = dsv41_verify_shard_headers(&plan, dir_moved, &w_shards, &w_ver, &w_mism);
    CHECK(rc != 0 && w_shards == 2 && w_ver == 0 && w_mism > 0 &&
          plan.tensors[0].header_verified == 0 && plan.tensors[1].header_verified == 0,
          "(i.4) wrapper moved");
    rc = dsv41_verify_shard_headers(&plan, dir_repeat, &w_shards, &w_ver, &w_mism);
    CHECK(rc != 0 && w_shards == 2 && w_ver == 0 && w_mism > 0 &&
          plan.tensors[0].header_verified == 0 && plan.tensors[1].header_verified == 0,
          "(i.5) wrapper repeat");

    /* Clean up synthetic temp files */
    dsv41_free_index(&plan);
    remove_case_dir(dir_ok);
    remove_case_dir(dir_partial);
    remove_case_dir(dir_moved);
    remove_case_dir(dir_repeat);
    remove_case_dir(dir_dup_in);
    remove_case_dir(dir_wshape);
    remove_case_dir(dir_wdtype);
    remove_case_dir(dir_wdtype2);
    remove_case_dir(dir_oob);
    remove_case_dir(dir_extra);
    remove_case_dir(dir_empty);
    unlink(idx_path);
    rmdir(root);

    printf("  All synthetic two-shard header verification regressions passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 8: Dense FP8 WMMA Packer, Unpacker & TP4 Size Calculator
 * ---------------------------------------------------------------------------- */
static void verify_dense_fp8_case(const char *label, uint32_t n, uint32_t k) {
    dsv41_dense_fp8_wmma_info_t info;
    int rc = dsv41_dense_fp8_wmma_calc_sizes(n, k, &info);
    CHECK(rc == 0, "%s: calc_sizes rc==0", label);
    if (rc != 0) return;

    const uint32_t kp = ((k + 127U) / 128U) * 128U;
    CHECK(info.k_pad == kp &&
          info.n_tiles == n / 16U &&
          info.k_steps == kp / 128U &&
          info.scale_rows == n / 32U &&
          info.scale_cols_src == k / 32U &&
          info.scale_cols_pad == kp / 32U &&
          info.src_w_bytes == (uint64_t)n * (uint64_t)k &&
          info.src_s_bytes == (uint64_t)(n / 32U) * (uint64_t)(k / 32U) &&
          info.dst_w_bytes == (uint64_t)n * (uint64_t)kp &&
          info.dst_s_bytes == (uint64_t)(n / 32U) * (uint64_t)(kp / 32U),
          "%s: geometry & byte sizes exact (N=%u K=%u->%u)", label, n, k, kp);

    uint8_t *src_w = (uint8_t *)malloc((size_t)info.src_w_bytes);
    uint8_t *src_s = (uint8_t *)malloc((size_t)info.src_s_bytes);
    uint8_t *dst_w = (uint8_t *)malloc((size_t)info.dst_w_bytes);
    uint8_t *dst_s = (uint8_t *)malloc((size_t)info.dst_s_bytes);
    uint8_t *rec_w = (uint8_t *)malloc((size_t)info.src_w_bytes);
    uint8_t *rec_s = (uint8_t *)malloc((size_t)info.src_s_bytes);
    CHECK(src_w && src_s && dst_w && dst_s && rec_w && rec_s, "%s: alloc", label);
    if (!src_w || !src_s || !dst_w || !dst_s || !rec_w || !rec_s) {
        free(src_w); free(src_s); free(dst_w); free(dst_s); free(rec_w); free(rec_s);
        return;
    }

    for (size_t i = 0; i < (size_t)info.src_w_bytes; i++) {
        src_w[i] = (uint8_t)(((i * 131U) ^ (i >> 7) ^ 0xA5U) & 0xFFU);
    }
    /* Valid UE8M0 scales in [0x00 .. 0xFE], exercising both 0x00 and 0xFE endpoints, never 0xFF */
    for (size_t i = 0; i < (size_t)info.src_s_bytes; i++) {
        src_s[i] = (uint8_t)((i * 37U + (i >> 3)) % 255U);
    }
    src_s[0] = 0x00U;
    src_s[info.src_s_bytes - 1] = 0xFEU;

    /* Poison outputs to detect any unwritten bytes */
    memset(dst_w, 0xEE, (size_t)info.dst_w_bytes);
    memset(dst_s, 0xEE, (size_t)info.dst_s_bytes);

    rc = dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k,
                                   dst_w, (size_t)info.dst_w_bytes,
                                   dst_s, (size_t)info.dst_s_bytes);
    CHECK(rc == 0, "%s: pack rc==0 (got %d)", label, rc);

    /* Direct scalar verification against gen_gemm_case.py:pack_w index formula */
    size_t w_errs = 0, w_pad_errs = 0;
    const size_t k_steps = (size_t)(kp / 128U);
    for (size_t tile = 0; tile < (size_t)(n / 16U); tile++) {
        for (size_t row = 0; row < 16U; row++) {
            const size_t n_idx = tile * 16U + row;
            for (size_t step = 0; step < k_steps; step++) {
                for (size_t c = 0; c < 4U; c++) {
                    for (size_t half = 0; half < 2U; half++) {
                        const size_t lane = half * 16U + row;
                        for (size_t j = 0; j < 16U; j++) {
                            const size_t k_idx = step * 128U + c * 32U + half * 16U + j;
                            const size_t dst_off = ((tile * k_steps + step) * 32U + lane) * 64U + c * 16U + j;
                            if (k_idx < (size_t)k) {
                                if (dst_w[dst_off] != src_w[n_idx * (size_t)k + k_idx]) w_errs++;
                            } else {
                                if (dst_w[dst_off] != 0x00U) w_pad_errs++;
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(w_errs == 0, "%s: bit-exact WMMA weight formula match (errs=%zu)", label, w_errs);
    CHECK(w_pad_errs == 0, "%s: zero-padded weight tail columns == 0x00 (errs=%zu)", label, w_pad_errs);

    /* Verify scales: real scales preserved in order, padded cols == 127, zero 0xFF */
    size_t s_errs = 0, s_pad_errs = 0, s_nan_errs = 0;
    for (size_t nr = 0; nr < (size_t)info.scale_rows; nr++) {
        for (size_t ks = 0; ks < (size_t)info.scale_cols_pad; ks++) {
            const uint8_t got = dst_s[nr * (size_t)info.scale_cols_pad + ks];
            if (got == 0xFFU) s_nan_errs++;
            if (ks < (size_t)info.scale_cols_src) {
                if (got != src_s[nr * (size_t)info.scale_cols_src + ks]) s_errs++;
            } else {
                if (got != 127U) s_pad_errs++;
            }
        }
    }
    CHECK(s_errs == 0, "%s: active scale bytes preserved (errs=%zu)", label, s_errs);
    CHECK(s_pad_errs == 0, "%s: padded scale bytes == 127 (errs=%zu)", label, s_pad_errs);
    CHECK(s_nan_errs == 0, "%s: zero 0xFF NaN scale bytes (errs=%zu)", label, s_nan_errs);

    /* Exact inverse unpack round-trip with verify_pad = true */
    memset(rec_w, 0xCC, (size_t)info.src_w_bytes);
    memset(rec_s, 0xCC, (size_t)info.src_s_bytes);
    rc = dsv41_unpack_dense_fp8_wmma(dst_w, (size_t)info.dst_w_bytes,
                                     dst_s, (size_t)info.dst_s_bytes,
                                     n, k,
                                     rec_w, (size_t)info.src_w_bytes,
                                     rec_s, (size_t)info.src_s_bytes,
                                     true);
    CHECK(rc == 0, "%s: unpack + verify_pad rc==0 (got %d)", label, rc);
    CHECK(memcmp(rec_w, src_w, (size_t)info.src_w_bytes) == 0, "%s: weight unpack bit-identity", label);
    CHECK(memcmp(rec_s, src_s, (size_t)info.src_s_bytes) == 0, "%s: scale unpack bit-identity", label);

    free(src_w); free(src_s); free(dst_w); free(dst_s); free(rec_w); free(rec_s);
}

static void test_dense_fp8_wmma_packer(const dsv41_index_t *tp4_idx,
                                       const dsv41_index_t *ep4_idx) {
    printf("\n=== Test 8: Dense FP8 WMMA Packer, Unpacker & TP4 Size Specs ===\n");

    /* Verify shard plan accounts for TP4 shared_experts.w2 K=576->640 padding */
    const dsv41_tensor_plan_t *tp4_sw2_w = NULL, *tp4_sw2_s = NULL;
    const dsv41_tensor_plan_t *ep4_sw2_w = NULL, *ep4_sw2_s = NULL;
    for (size_t i = 0; i < tp4_idx->num_tensors; i++) {
        if (strcmp(tp4_idx->tensors[i].name, "layers.0.ffn.shared_experts.w2.weight") == 0)
            tp4_sw2_w = &tp4_idx->tensors[i];
        if (strcmp(tp4_idx->tensors[i].name, "layers.0.ffn.shared_experts.w2.scale") == 0)
            tp4_sw2_s = &tp4_idx->tensors[i];
    }
    for (size_t i = 0; i < ep4_idx->num_tensors; i++) {
        if (strcmp(ep4_idx->tensors[i].name, "layers.0.ffn.shared_experts.w2.weight") == 0)
            ep4_sw2_w = &ep4_idx->tensors[i];
        if (strcmp(ep4_idx->tensors[i].name, "layers.0.ffn.shared_experts.w2.scale") == 0)
            ep4_sw2_s = &ep4_idx->tensors[i];
    }
    CHECK(tp4_sw2_w && tp4_sw2_s && ep4_sw2_w && ep4_sw2_s,
          "Found layers.0.ffn.shared_experts.w2.{weight,scale} in TP4 & EP4 plans");
    if (tp4_sw2_w && tp4_sw2_s && ep4_sw2_w && ep4_sw2_s) {
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            CHECK(tp4_sw2_w->rank[r].col_count == 576ULL &&
                  tp4_sw2_w->rank[r].col_padded == 640ULL &&
                  tp4_sw2_w->rank[r].src_bytes == 5120ULL * 576ULL &&
                  tp4_sw2_w->rank[r].dst_bytes == 5120ULL * 640ULL,
                  "TP4 rank %d shared_down weight plan 576->640 padded", r);
            CHECK(tp4_sw2_s->rank[r].col_count == 18ULL &&
                  tp4_sw2_s->rank[r].col_padded == 20ULL &&
                  tp4_sw2_s->rank[r].src_bytes == 160ULL * 18ULL &&
                  tp4_sw2_s->rank[r].dst_bytes == 160ULL * 20ULL,
                  "TP4 rank %d shared_down scale plan 18->20 padded", r);
            CHECK(ep4_sw2_w->rank[r].col_count == 2304ULL &&
                  ep4_sw2_w->rank[r].col_padded == 2304ULL &&
                  ep4_sw2_s->rank[r].col_count == 72ULL &&
                  ep4_sw2_s->rank[r].col_padded == 72ULL,
                  "EP4 rank %d shared_down replicated 2304 (0 pad)", r);
        }
    }

    /* Check all 13 DSv4.1 TP4 dense FP8 GEMM specs and pack/unpack each shape */
    static const struct {
        dsv41_tp4_dense_gemm_t id;
        const char            *name;
        uint32_t               groups;
        uint32_t               n;
        uint32_t               k;
        uint32_t               kp;
    } expected_specs[DSV41_TP4_GEMM_COUNT] = {
        { DSV41_TP4_GEMM_WQKV_A,                "wqkv_a",                1,  1792,  5120,  5120 },
        { DSV41_TP4_GEMM_WQ_B,                  "wq_b",                  1,  8192,  1280,  1280 },
        { DSV41_TP4_GEMM_WO_A,                  "wo_a",                  2,  1024,  4096,  4096 },
        { DSV41_TP4_GEMM_WO_B,                  "wo_b",                  1,  5120,  2048,  2048 },
        { DSV41_TP4_GEMM_IQ_B,                  "iq_b",                  1,  4096,  1280,  1280 },
        { DSV41_TP4_GEMM_SHARED_GATE_UP,        "shared_gate_up",        1,  1152,  5120,  5120 },
        { DSV41_TP4_GEMM_SHARED_DOWN,           "shared_down",           1,  5120,   576,   640 },
        { DSV41_TP4_GEMM_DRAFT_MAIN_PROJ,       "main_proj",             1,  5120, 15360, 15360 },
        { DSV41_TP4_GEMM_DRAFT_CTX_WKV,         "draft_ctx_wkv",         1,   512,  5120,  5120 },
        { DSV41_TP4_GEMM_DRAFT_CTX_WKV_STACKED, "draft_ctx_wkv_stacked", 1,  1536,  5120,  5120 },
        { DSV41_TP4_GEMM_ENGRAM_WKV,            "engram_wkv",            1, 25600,  6144,  6144 },
        { DSV41_TP4_GEMM_COMPRESSOR_R2,         "compressor_r2",         2,   512,  5120,  5120 },
        { DSV41_TP4_GEMM_COMPRESSOR_R1,         "compressor_r1",         1,   512,  5120,  5120 },
    };

    /* Verify exact compressor spec byte sizes (plus norm [512] BF16 = 1,024 B) */
    {
        dsv41_tp4_dense_gemm_spec_t sp_r2, sp_r1;
        CHECK(dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COMPRESSOR_R2, &sp_r2) == 0 &&
              sp_r2.id == 11 && sp_r2.groups == 2U &&
              sp_r2.group_info.dst_w_bytes == 2621440ULL && sp_r2.group_info.dst_s_bytes == 2560ULL &&
              sp_r2.total_dst_w_bytes == 5242880ULL && sp_r2.total_dst_s_bytes == 5120ULL,
              "compressor_r2 spec exact (G=2, W=5,242,880 B, S=5,120 B)");
        CHECK(dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COMPRESSOR_R1, &sp_r1) == 0 &&
              sp_r1.id == 12 && sp_r1.groups == 1U &&
              sp_r1.group_info.dst_w_bytes == 2621440ULL && sp_r1.group_info.dst_s_bytes == 2560ULL &&
              sp_r1.total_dst_w_bytes == 2621440ULL && sp_r1.total_dst_s_bytes == 2560ULL,
              "compressor_r1 spec exact (G=1, W=2,621,440 B, S=2,560 B)");
    }

    for (size_t i = 0; i < DSV41_TP4_GEMM_COUNT; i++) {
        dsv41_tp4_dense_gemm_spec_t sp;
        int rc = dsv41_tp4_dense_fp8_gemm_spec(expected_specs[i].id, &sp);
        CHECK(rc == 0 &&
              sp.name != NULL &&
              strcmp(sp.name, expected_specs[i].name) == 0 &&
              sp.groups == expected_specs[i].groups &&
              sp.group_info.n == expected_specs[i].n &&
              sp.group_info.k == expected_specs[i].k &&
              sp.group_info.k_pad == expected_specs[i].kp &&
              sp.total_dst_w_bytes == (uint64_t)expected_specs[i].groups *
                                      (uint64_t)expected_specs[i].n *
                                      (uint64_t)expected_specs[i].kp &&
              sp.total_dst_s_bytes == (uint64_t)expected_specs[i].groups *
                                      (uint64_t)(expected_specs[i].n / 32U) *
                                      (uint64_t)(expected_specs[i].kp / 32U),
              "TP4 dense GEMM spec %s [G=%u, N=%u, K=%u->%u]",
              sp.name ? sp.name : "?", expected_specs[i].groups,
              expected_specs[i].n, expected_specs[i].k, expected_specs[i].kp);

        printf("  %-22s G=%u  [%5u x %5u -> %5u]  W=%9" PRIu64 " B  S=%6" PRIu64 " B\n",
               sp.name, sp.groups, sp.group_info.n, sp.group_info.k, sp.group_info.k_pad,
               sp.total_dst_w_bytes, sp.total_dst_s_bytes);

        /* Verify every group (2 groups for wo_a) */
        for (uint32_t g = 0; g < sp.groups; g++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s[g%u]", sp.name, g);
            verify_dense_fp8_case(lbl, sp.group_info.n, sp.group_info.k);
        }
    }

    /* Verify 3-layer tile-major row concatenation equivalence:
     * packing 3x draft_ctx_wkv [512, 5120] sequentially == draft_ctx_wkv_stacked [1536, 5120]. */
    {
        const uint32_t n_one = 512, n_tot = 1536, k = 5120;
        const size_t w_one = (size_t)n_one * k;
        const size_t s_one = (size_t)(n_one / 32U) * (k / 32U);
        const size_t w_tot = (size_t)n_tot * k;
        const size_t s_tot = (size_t)(n_tot / 32U) * (k / 32U);
        uint8_t *sw = (uint8_t *)malloc(w_tot);
        uint8_t *ss = (uint8_t *)malloc(s_tot);
        uint8_t *pw_full = (uint8_t *)malloc(w_tot);
        uint8_t *ps_full = (uint8_t *)malloc(s_tot);
        uint8_t *pw_cat  = (uint8_t *)malloc(w_tot);
        uint8_t *ps_cat  = (uint8_t *)malloc(s_tot);
        CHECK(sw && ss && pw_full && ps_full && pw_cat && ps_cat, "draft_ctx_wkv stacked alloc");
        if (sw && ss && pw_full && ps_full && pw_cat && ps_cat) {
            for (size_t i = 0; i < w_tot; i++) sw[i] = (uint8_t)((i * 59U + 17U) & 0xFFU);
            for (size_t i = 0; i < s_tot; i++) ss[i] = (uint8_t)((i * 23U + 5U) % 255U);
            int r0 = dsv41_pack_dense_fp8_wmma(sw, ss, n_tot, k, pw_full, w_tot, ps_full, s_tot);
            int r1 = dsv41_pack_dense_fp8_wmma(sw + 0 * w_one, ss + 0 * s_one, n_one, k,
                                               pw_cat + 0 * w_one, w_one, ps_cat + 0 * s_one, s_one);
            int r2 = dsv41_pack_dense_fp8_wmma(sw + 1 * w_one, ss + 1 * s_one, n_one, k,
                                               pw_cat + 1 * w_one, w_one, ps_cat + 1 * s_one, s_one);
            int r3 = dsv41_pack_dense_fp8_wmma(sw + 2 * w_one, ss + 2 * s_one, n_one, k,
                                               pw_cat + 2 * w_one, w_one, ps_cat + 2 * s_one, s_one);
            CHECK(r0 == 0 && r1 == 0 && r2 == 0 && r3 == 0 &&
                  memcmp(pw_full, pw_cat, w_tot) == 0 &&
                  memcmp(ps_full, ps_cat, s_tot) == 0,
                  "3x draft_ctx_wkv [512, 5120] packed concat == draft_ctx_wkv_stacked [1536, 5120] byte-exact");
        }
        free(sw); free(ss); free(pw_full); free(ps_full); free(pw_cat); free(ps_cat);
    }

    /* Verify tile-major row concatenation equivalence:
     * packing wq_a [1280, 5120] + wkv [512, 5120] sequentially == packing wqkv_a [1792, 5120]. */
    {
        const uint32_t n0 = 1280, n1 = 512, ntot = 1792, k = 5120;
        const size_t w_tot = (size_t)ntot * k;
        const size_t s_tot = (size_t)(ntot / 32U) * (k / 32U);
        uint8_t *sw = (uint8_t *)malloc(w_tot);
        uint8_t *ss = (uint8_t *)malloc(s_tot);
        uint8_t *pw_full = (uint8_t *)malloc(w_tot);
        uint8_t *ps_full = (uint8_t *)malloc(s_tot);
        uint8_t *pw_cat  = (uint8_t *)malloc(w_tot);
        uint8_t *ps_cat  = (uint8_t *)malloc(s_tot);
        CHECK(sw && ss && pw_full && ps_full && pw_cat && ps_cat, "wqkv_a concat alloc");
        if (sw && ss && pw_full && ps_full && pw_cat && ps_cat) {
            for (size_t i = 0; i < w_tot; i++) sw[i] = (uint8_t)((i * 73U + 11U) & 0xFFU);
            for (size_t i = 0; i < s_tot; i++) ss[i] = (uint8_t)((i * 19U + 3U) % 254U);
            int r0 = dsv41_pack_dense_fp8_wmma(sw, ss, ntot, k, pw_full, w_tot, ps_full, s_tot);
            int r1 = dsv41_pack_dense_fp8_wmma(sw, ss, n0, k,
                                               pw_cat, (size_t)n0 * k,
                                               ps_cat, (size_t)(n0 / 32U) * (k / 32U));
            int r2 = dsv41_pack_dense_fp8_wmma(sw + (size_t)n0 * k,
                                               ss + (size_t)(n0 / 32U) * (k / 32U),
                                               n1, k,
                                               pw_cat + (size_t)n0 * k, (size_t)n1 * k,
                                               ps_cat + (size_t)(n0 / 32U) * (k / 32U),
                                               (size_t)(n1 / 32U) * (k / 32U));
            CHECK(r0 == 0 && r1 == 0 && r2 == 0 &&
                  memcmp(pw_full, pw_cat, w_tot) == 0 &&
                  memcmp(ps_full, ps_cat, s_tot) == 0,
                  "wq_a + wkv tile-major packed concat == wqkv_a [1792, 5120] byte-exact");
        }
        free(sw); free(ss); free(pw_full); free(ps_full); free(pw_cat); free(ps_cat);
    }

    /* Verify slice packer equivalence across all 4 TP4 ranks of a [64, 2304] tensor (576->640) */
    {
        const uint32_t nf = 64, kf = 2304, k_rank = 576, kp = 640;
        uint8_t *w_full = (uint8_t *)malloc((size_t)nf * kf);
        uint8_t *s_full = (uint8_t *)malloc((size_t)(nf / 32U) * (kf / 32U));
        uint8_t *w_sl   = (uint8_t *)malloc((size_t)nf * k_rank);
        uint8_t *s_sl   = (uint8_t *)malloc((size_t)(nf / 32U) * (k_rank / 32U));
        uint8_t *pw_a   = (uint8_t *)malloc((size_t)nf * kp);
        uint8_t *ps_a   = (uint8_t *)malloc((size_t)(nf / 32U) * (kp / 32U));
        uint8_t *pw_b   = (uint8_t *)malloc((size_t)nf * kp);
        uint8_t *ps_b   = (uint8_t *)malloc((size_t)(nf / 32U) * (kp / 32U));
        CHECK(w_full && s_full && w_sl && s_sl && pw_a && ps_a && pw_b && ps_b, "slice eq alloc");
        if (w_full && s_full && w_sl && s_sl && pw_a && ps_a && pw_b && ps_b) {
            for (size_t i = 0; i < (size_t)nf * kf; i++) w_full[i] = (uint8_t)((i * 29U + 7U) & 0xFFU);
            for (size_t i = 0; i < (size_t)(nf / 32U) * (kf / 32U); i++) s_full[i] = (uint8_t)(10U + (i * 13U) % 240U);
            size_t diffs = 0;
            for (uint32_t r = 0; r < 4U; r++) {
                for (uint32_t row = 0; row < nf; row++) {
                    memcpy(w_sl + (size_t)row * k_rank, w_full + (size_t)row * kf + (size_t)r * k_rank, k_rank);
                }
                for (uint32_t nr = 0; nr < nf / 32U; nr++) {
                    memcpy(s_sl + (size_t)nr * (k_rank / 32U),
                           s_full + (size_t)nr * (kf / 32U) + (size_t)r * (k_rank / 32U), k_rank / 32U);
                }
                int ra = dsv41_pack_dense_fp8_wmma_slice(w_full, s_full, nf, kf, 0, nf, r * k_rank, k_rank,
                                                         pw_a, (size_t)nf * kp, ps_a, (size_t)(nf / 32U) * (kp / 32U));
                int rb = dsv41_pack_dense_fp8_wmma(w_sl, s_sl, nf, k_rank,
                                                   pw_b, (size_t)nf * kp, ps_b, (size_t)(nf / 32U) * (kp / 32U));
                if (ra != 0 || rb != 0 ||
                    memcmp(pw_a, pw_b, (size_t)nf * kp) != 0 ||
                    memcmp(ps_a, ps_b, (size_t)(nf / 32U) * (kp / 32U)) != 0) {
                    diffs++;
                }
            }
            CHECK(diffs == 0, "slice packer matches contiguous packer across all 4 TP4 ranks (diffs=%zu)", diffs);
        }
        free(w_full); free(s_full); free(w_sl); free(s_sl); free(pw_a); free(ps_a); free(pw_b); free(ps_b);
    }

    printf("  All synthetic dense FP8 WMMA packer/unpacker checks passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 9: Negative Tests for Dense FP8 WMMA Packer & Unpacker
 * ---------------------------------------------------------------------------- */
static void test_dense_fp8_wmma_negative(void) {
    printf("\n=== Test 9: Dense FP8 WMMA Negative & Error-Handling Tests ===\n");

    const uint32_t n = 64U, k = 576U, kp = 640U;
    const size_t sw_sz = (size_t)n * k;
    const size_t ss_sz = (size_t)(n / 32U) * (k / 32U);
    const size_t dw_sz = (size_t)n * kp;
    const size_t ds_sz = (size_t)(n / 32U) * (kp / 32U);

    uint8_t *src_w = (uint8_t *)calloc(1, sw_sz);
    uint8_t *src_s = (uint8_t *)malloc(ss_sz);
    uint8_t *dst_w = (uint8_t *)malloc(dw_sz);
    uint8_t *dst_s = (uint8_t *)malloc(ds_sz);
    uint8_t *rec_w = (uint8_t *)malloc(sw_sz);
    uint8_t *rec_s = (uint8_t *)malloc(ss_sz);
    CHECK(src_w && src_s && dst_w && dst_s && rec_w && rec_s, "neg test alloc");
    if (!src_w || !src_s || !dst_w || !dst_s || !rec_w || !rec_s) {
        free(src_w); free(src_s); free(dst_w); free(dst_s); free(rec_w); free(rec_s);
        return;
    }

    memset(src_s, 127, ss_sz);

    /* 1. Reject 0xFF (OCP E8M0 NaN) at first, middle, and last positions; dst untouched */
    const size_t nan_positions[3] = { 0, ss_sz / 2, ss_sz - 1 };
    for (size_t i = 0; i < 3; i++) {
        memset(src_s, 127, ss_sz);
        src_s[nan_positions[i]] = 0xFFU;
        memset(dst_w, 0xCC, dw_sz);
        memset(dst_s, 0xCC, ds_sz);
        int rc = dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz, dst_s, ds_sz);
        CHECK(rc == -EINVAL && dst_w[0] == 0xCCU && dst_s[0] == 0xCCU,
              "Reject 0xFF NaN scale at pos %zu with -EINVAL (rc=%d)", nan_positions[i], rc);
    }
    memset(src_s, 127, ss_sz);

    /* 2. Reject invalid N/K (0, non-multiple of 32) */
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, 0, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject N==0");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, 0, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject K==0");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, 16, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject N=16");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, 48, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject N=48");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, 33, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject N=33");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, 16, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject K=16");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, 48, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject K=48");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, 577, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject K=577");

    /* 3. Reject NULL pointers */
    CHECK(dsv41_pack_dense_fp8_wmma(NULL, src_s, n, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject NULL src_w");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, NULL, n, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject NULL src_s");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, NULL, dw_sz, dst_s, ds_sz) == -EINVAL, "Reject NULL dst_w");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz, NULL, ds_sz) == -EINVAL, "Reject NULL dst_s");
    CHECK(dsv41_dense_fp8_wmma_calc_sizes(n, k, NULL) == -EINVAL, "Reject NULL calc_sizes out");
    CHECK(dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COUNT, NULL) == -EINVAL, "Reject invalid gemm_id/NULL");
    dsv41_tp4_dense_gemm_spec_t dummy_sp;
    CHECK(dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COUNT, &dummy_sp) == -EINVAL, "Reject out-of-range gemm_id");

    /* 4. Reject insufficient output buffer capacity */
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz - 1, dst_s, ds_sz) == -ENOSPC,
          "Reject dst_w_cap = dst_w_bytes - 1");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, 0, dst_s, ds_sz) == -ENOSPC,
          "Reject dst_w_cap = 0");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz, dst_s, ds_sz - 1) == -ENOSPC,
          "Reject dst_s_cap = dst_s_bytes - 1");
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz, dst_s, 0) == -ENOSPC,
          "Reject dst_s_cap = 0");

    /* 5. Unpack pad-corruption detection */
    CHECK(dsv41_pack_dense_fp8_wmma(src_w, src_s, n, k, dst_w, dw_sz, dst_s, ds_sz) == 0, "Pack clean baseline");
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz, true) == 0,
          "Unpack clean baseline");

    /* Corrupt padded scale col 18 (row 0) from 127 -> 0x00 and -> 0xFF */
    dst_s[18] = 0x00U;
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz, true) == -EILSEQ,
          "Unpack detects padded scale col 18 != 127 (0x00)");
    dst_s[18] = 0xFFU;
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz, true) == -EILSEQ,
          "Unpack detects padded scale col 18 == 0xFF");
    dst_s[18] = 127U;

    /* Corrupt active scale col 0 to 0xFF */
    dst_s[0] = 0xFFU;
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz, true) == -EILSEQ,
          "Unpack detects active scale == 0xFF");
    dst_s[0] = 127U;

    /* Corrupt a padded weight byte at step=4, c=2, half=0, j=0 (k=576) */
    const size_t pad_w_off = ((0U * (kp / 128U) + 4U) * 32U + 0U) * 64U + 2U * 16U + 0U;
    dst_w[pad_w_off] = 0x01U;
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz, true) == -EILSEQ,
          "Unpack detects non-zero padded weight byte at k=576");
    dst_w[pad_w_off] = 0x00U;

    /* Unpack insufficient dst capacity */
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz - 1, rec_s, ss_sz, true) == -ENOSPC,
          "Unpack rejects insufficient dst_w_cap");
    CHECK(dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k, rec_w, sw_sz, rec_s, ss_sz - 1, true) == -ENOSPC,
          "Unpack rejects insufficient dst_s_cap");

    free(src_w); free(src_s); free(dst_w); free(dst_s); free(rec_w); free(rec_s);
    printf("  All dense FP8 WMMA negative & error-handling tests passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 9b: OCP E8M0 Scale NaN Validator (dsv41_validate_no_nan_e8m0{,_ex})
 * ---------------------------------------------------------------------------- */
static void test_validate_no_nan_e8m0(void) {
    printf("\n=== Test 9b: E8M0 Scale NaN Validator (dsv41_validate_no_nan_e8m0) ===\n");

    const size_t n = 4097U; /* non-power-of-two / unaligned tail length */
    uint8_t *buf = (uint8_t *)malloc(n);
    CHECK(buf != NULL, "e8m0 validator test alloc");
    if (!buf) return;

    /* Fill with all 255 valid UE8M0 bytes [0x00 .. 0xFE], zero 0xFF */
    for (size_t i = 0; i < n; i++) {
        buf[i] = (uint8_t)(i % 255U);
    }

    size_t bad_idx = 12345U;
    CHECK(dsv41_validate_no_nan_e8m0(buf, n) == 0, "Clean buffer (2-arg) returns 0");
    CHECK(dsv41_validate_no_nan_e8m0_ex(buf, n, &bad_idx) == 0 && bad_idx == SIZE_MAX,
          "Clean buffer (_ex) returns 0 and sets bad_idx=SIZE_MAX");
    CHECK(dsv41_validate_no_nan_e8m0_ex(buf, n, NULL) == 0,
          "Clean buffer (_ex NULL out) returns 0");

    /* Empty buffer (n == 0) with valid pointer -> clean; NULL pointer -> -EINVAL */
    bad_idx = 99U;
    CHECK(dsv41_validate_no_nan_e8m0(buf, 0) == 0, "Empty buffer (n=0) returns 0");
    CHECK(dsv41_validate_no_nan_e8m0_ex(buf, 0, &bad_idx) == 0 && bad_idx == SIZE_MAX,
          "Empty buffer (_ex) returns 0 and sets bad_idx=SIZE_MAX");
    bad_idx = 99U;
    CHECK(dsv41_validate_no_nan_e8m0(NULL, n) == -EINVAL, "NULL scales (n>0) returns -EINVAL");
    CHECK(dsv41_validate_no_nan_e8m0(NULL, 0) == -EINVAL, "NULL scales (n=0) returns -EINVAL");
    CHECK(dsv41_validate_no_nan_e8m0_ex(NULL, n, &bad_idx) == -EINVAL && bad_idx == SIZE_MAX,
          "NULL scales (_ex) returns -EINVAL and sets bad_idx=SIZE_MAX");

    /* Injected 0xFF at first, middle, and last byte */
    const size_t positions[3] = { 0U, n / 2U, n - 1U };
    for (size_t i = 0; i < 3; i++) {
        const size_t pos = positions[i];
        uint8_t saved = buf[pos];
        buf[pos] = 0xFFU;
        bad_idx = SIZE_MAX;
        int rc2 = dsv41_validate_no_nan_e8m0(buf, n);
        int rcx = dsv41_validate_no_nan_e8m0_ex(buf, n, &bad_idx);
        CHECK(rc2 == -EINVAL && rcx == -EINVAL && bad_idx == pos,
              "Injected 0xFF at pos %zu -> -EINVAL with bad_idx=%zu (got rc2=%d rcx=%d idx=%zu)",
              pos, pos, rc2, rcx, bad_idx);
        buf[pos] = saved;
    }

    /* Multiple 0xFF bytes: must report FIRST offending index */
    buf[17] = 0xFFU;
    buf[2048] = 0xFFU;
    buf[n - 1] = 0xFFU;
    bad_idx = SIZE_MAX;
    CHECK(dsv41_validate_no_nan_e8m0_ex(buf, n, &bad_idx) == -EINVAL && bad_idx == 17U,
          "Multiple 0xFF bytes report FIRST offending index 17 (got %zu)", bad_idx);

    free(buf);
    printf("  All E8M0 NaN validator tests passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 10: Real Checkpoint Dense FP8 Tensor Packing & Verification
 * ---------------------------------------------------------------------------- */
static void test_real_checkpoint_dense_fp8_pack(const char *model_dir) {
    char shard3_path[1024];
    snprintf(shard3_path, sizeof(shard3_path), "%s/model-00003-of-00048.safetensors", model_dir);

    dsv41_st_hdr_t hdr;
    if (dsv41_parse_safetensors_header(shard3_path, &hdr) != 0) {
        printf("\n=== Test 10: Skipped (model-00003-of-00048.safetensors not present) ===\n");
        return;
    }

    printf("\n=== Test 10: Real Checkpoint Dense FP8 WMMA Packing & Round-Trip ===\n");

    /* 10a. layers.0.ffn.shared_experts.w2: [5120, 2304] -> 4 TP4 ranks of [5120, 576->640] */
    const dsv41_st_hdr_entry_t *ew = NULL, *es = NULL;
    for (size_t i = 0; i < hdr.num_entries; i++) {
        if (strcmp(hdr.entries[i].name, "layers.0.ffn.shared_experts.w2.weight") == 0) ew = &hdr.entries[i];
        if (strcmp(hdr.entries[i].name, "layers.0.ffn.shared_experts.w2.scale") == 0)  es = &hdr.entries[i];
    }
    CHECK(ew != NULL && es != NULL, "Found layers.0.ffn.shared_experts.w2.{weight,scale} in shard 3");
    if (ew && es) {
        const size_t w_sz = (size_t)(ew->off_end - ew->off_start);
        const size_t s_sz = (size_t)(es->off_end - es->off_start);
        CHECK(w_sz == 5120ULL * 2304ULL && s_sz == 160ULL * 72ULL,
              "Real shared_experts.w2 byte sizes match [5120,2304] & [160,72]");

        dsv41_dense_fp8_wmma_info_t rinfo;
        CHECK(dsv41_dense_fp8_wmma_calc_sizes(5120U, 576U, &rinfo) == 0, "calc_sizes(5120, 576)");

        FILE *fp = fopen(shard3_path, "rb");
        uint8_t *w_raw = (uint8_t *)malloc(w_sz);
        uint8_t *s_raw = (uint8_t *)malloc(s_sz);
        uint8_t *w_pk  = (uint8_t *)malloc((size_t)rinfo.dst_w_bytes);
        uint8_t *s_pk  = (uint8_t *)malloc((size_t)rinfo.dst_s_bytes);
        uint8_t *w_rec = (uint8_t *)malloc((size_t)rinfo.src_w_bytes);
        uint8_t *s_rec = (uint8_t *)malloc((size_t)rinfo.src_s_bytes);
        CHECK(fp && w_raw && s_raw && w_pk && s_pk && w_rec && s_rec, "Real shared_w2 alloc");
        if (fp && w_raw && s_raw && w_pk && s_pk && w_rec && s_rec) {
            fseek(fp, (long)(hdr.data_section_offset + ew->off_start), SEEK_SET);
            size_t rw = fread(w_raw, 1, w_sz, fp);
            fseek(fp, (long)(hdr.data_section_offset + es->off_start), SEEK_SET);
            size_t rs = fread(s_raw, 1, s_sz, fp);
            CHECK(rw == w_sz && rs == s_sz, "Read real shared_experts.w2 weight + scale bytes");

            size_t bad_idx = 0;
            CHECK(dsv41_validate_no_nan_e8m0_ex(s_raw, s_sz, &bad_idx) == 0 && bad_idx == SIZE_MAX,
                  "Real layers.0.ffn.shared_experts.w2.scale passes dsv41_validate_no_nan_e8m0_ex (bad_idx=%zu)",
                  bad_idx);

            size_t total_diffs = 0;
            for (uint32_t rank = 0; rank < 4U; rank++) {
                int r1 = dsv41_pack_dense_fp8_wmma_slice(
                    w_raw, s_raw, 5120U, 2304U, 0U, 5120U, rank * 576U, 576U,
                    w_pk, (size_t)rinfo.dst_w_bytes, s_pk, (size_t)rinfo.dst_s_bytes);
                int r2 = dsv41_unpack_dense_fp8_wmma(
                    w_pk, (size_t)rinfo.dst_w_bytes, s_pk, (size_t)rinfo.dst_s_bytes,
                    5120U, 576U, w_rec, (size_t)rinfo.src_w_bytes, s_rec, (size_t)rinfo.src_s_bytes, true);
                if (r1 != 0 || r2 != 0) total_diffs++;
                for (uint32_t row = 0; row < 5120U; row++) {
                    if (memcmp(w_rec + (size_t)row * 576U,
                               w_raw + (size_t)row * 2304U + (size_t)rank * 576U, 576U) != 0) {
                        total_diffs++;
                    }
                }
                for (uint32_t nr = 0; nr < 160U; nr++) {
                    if (memcmp(s_rec + (size_t)nr * 18U,
                               s_raw + (size_t)nr * 72U + (size_t)rank * 18U, 18U) != 0) {
                        total_diffs++;
                    }
                    if (s_pk[(size_t)nr * 20U + 18U] != 127U || s_pk[(size_t)nr * 20U + 19U] != 127U) {
                        total_diffs++;
                    }
                }
            }
            CHECK(total_diffs == 0,
                  "Real shared_experts.w2 4-rank TP4 [5120, 576->640] pack+unpack bit-exact (diffs=%zu)",
                  total_diffs);
            printf("  Verified real layers.0.ffn.shared_experts.w2 (11.80 MB W, 11.5 KB S, 0xFF count=0): "
                   "all 4 TP4 ranks 576->640 pack+unpack bit-exact.\n");
        }
        if (fp) fclose(fp);
        free(w_raw); free(s_raw); free(w_pk); free(s_pk); free(w_rec); free(s_rec);
    }
    dsv41_free_safetensors_header(&hdr);

    /* 10b. layers.2.attn.indexer.wq_b: [4096, 1280] (iq_b, replicated) from shard 5 */
    char shard5_path[1024];
    snprintf(shard5_path, sizeof(shard5_path), "%s/model-00005-of-00048.safetensors", model_dir);
    dsv41_st_hdr_t hdr5;
    if (dsv41_parse_safetensors_header(shard5_path, &hdr5) == 0) {
        const dsv41_st_hdr_entry_t *iw = NULL, *is = NULL;
        for (size_t i = 0; i < hdr5.num_entries; i++) {
            if (strcmp(hdr5.entries[i].name, "layers.2.attn.indexer.wq_b.weight") == 0) iw = &hdr5.entries[i];
            if (strcmp(hdr5.entries[i].name, "layers.2.attn.indexer.wq_b.scale") == 0)  is = &hdr5.entries[i];
        }
        CHECK(iw != NULL && is != NULL, "Found layers.2.attn.indexer.wq_b.{weight,scale} in shard 5");
        if (iw && is) {
            const size_t w_sz = (size_t)(iw->off_end - iw->off_start);
            const size_t s_sz = (size_t)(is->off_end - is->off_start);
            CHECK(w_sz == 4096ULL * 1280ULL && s_sz == 128ULL * 40ULL,
                  "Real indexer.wq_b byte sizes match [4096,1280] & [128,40]");
            FILE *fp = fopen(shard5_path, "rb");
            uint8_t *w_raw = (uint8_t *)malloc(w_sz);
            uint8_t *s_raw = (uint8_t *)malloc(s_sz);
            uint8_t *w_pk  = (uint8_t *)malloc(w_sz);
            uint8_t *s_pk  = (uint8_t *)malloc(s_sz);
            uint8_t *w_rec = (uint8_t *)malloc(w_sz);
            uint8_t *s_rec = (uint8_t *)malloc(s_sz);
            CHECK(fp && w_raw && s_raw && w_pk && s_pk && w_rec && s_rec, "Real iq_b alloc");
            if (fp && w_raw && s_raw && w_pk && s_pk && w_rec && s_rec) {
                fseek(fp, (long)(hdr5.data_section_offset + iw->off_start), SEEK_SET);
                size_t rw = fread(w_raw, 1, w_sz, fp);
                fseek(fp, (long)(hdr5.data_section_offset + is->off_start), SEEK_SET);
                size_t rs = fread(s_raw, 1, s_sz, fp);
                CHECK(rw == w_sz && rs == s_sz, "Read real indexer.wq_b weight + scale bytes");

                size_t bad_idx = 0;
                CHECK(dsv41_validate_no_nan_e8m0_ex(s_raw, s_sz, &bad_idx) == 0 && bad_idx == SIZE_MAX,
                      "Real layers.2.attn.indexer.wq_b.scale passes dsv41_validate_no_nan_e8m0_ex (bad_idx=%zu)",
                      bad_idx);

                int r1 = dsv41_pack_dense_fp8_wmma(w_raw, s_raw, 4096U, 1280U, w_pk, w_sz, s_pk, s_sz);
                int r2 = dsv41_unpack_dense_fp8_wmma(w_pk, w_sz, s_pk, s_sz, 4096U, 1280U,
                                                     w_rec, w_sz, s_rec, s_sz, true);
                CHECK(r1 == 0 && r2 == 0 &&
                      memcmp(w_rec, w_raw, w_sz) == 0 &&
                      memcmp(s_rec, s_raw, s_sz) == 0,
                      "Real layers.2.attn.indexer.wq_b [4096,1280] pack+unpack bit-exact");
                printf("  Verified real layers.2.attn.indexer.wq_b (5.24 MB W, 5.1 KB S, 0xFF count=0): "
                       "pack+unpack bit-exact.\n");
            }
            if (fp) fclose(fp);
            free(w_raw); free(s_raw); free(w_pk); free(s_pk); free(w_rec); free(s_rec);
        }
        dsv41_free_safetensors_header(&hdr5);
    }

    /* 10c. DSpark mtp.0.main_proj [5120, 15360] & mtp.0.attn.wkv [512, 5120] from shard 44 */
    char shard44_path[1024];
    snprintf(shard44_path, sizeof(shard44_path), "%s/model-00044-of-00048.safetensors", model_dir);
    dsv41_st_hdr_t hdr44;
    if (dsv41_parse_safetensors_header(shard44_path, &hdr44) == 0) {
        static const struct {
            const char *w_name;
            const char *s_name;
            uint32_t    n;
            uint32_t    k;
        } dspark_tensors[2] = {
            { "mtp.0.main_proj.weight", "mtp.0.main_proj.scale", 5120U, 15360U },
            { "mtp.0.attn.wkv.weight",  "mtp.0.attn.wkv.scale",   512U,  5120U },
        };
        FILE *fp = fopen(shard44_path, "rb");
        CHECK(fp != NULL, "Open shard 44 read-only for DSpark dense FP8 pack check");
        for (size_t t = 0; fp && t < 2; t++) {
            const dsv41_st_hdr_entry_t *tw = NULL, *ts = NULL;
            for (size_t i = 0; i < hdr44.num_entries; i++) {
                if (strcmp(hdr44.entries[i].name, dspark_tensors[t].w_name) == 0) tw = &hdr44.entries[i];
                if (strcmp(hdr44.entries[i].name, dspark_tensors[t].s_name) == 0) ts = &hdr44.entries[i];
            }
            CHECK(tw != NULL && ts != NULL, "Found %s & %s in shard 44",
                  dspark_tensors[t].w_name, dspark_tensors[t].s_name);
            if (tw && ts) {
                const uint32_t n = dspark_tensors[t].n, k = dspark_tensors[t].k;
                const size_t w_sz = (size_t)n * (size_t)k;
                const size_t s_sz = (size_t)(n / 32U) * (size_t)(k / 32U);
                CHECK((size_t)(tw->off_end - tw->off_start) == w_sz &&
                      (size_t)(ts->off_end - ts->off_start) == s_sz,
                      "Real %s byte sizes match [%u,%u]", dspark_tensors[t].w_name, n, k);
                uint8_t *w_raw = (uint8_t *)malloc(w_sz);
                uint8_t *s_raw = (uint8_t *)malloc(s_sz);
                uint8_t *w_pk  = (uint8_t *)malloc(w_sz);
                uint8_t *s_pk  = (uint8_t *)malloc(s_sz);
                uint8_t *w_rec = (uint8_t *)malloc(w_sz);
                uint8_t *s_rec = (uint8_t *)malloc(s_sz);
                CHECK(w_raw && s_raw && w_pk && s_pk && w_rec && s_rec, "Real %s alloc", dspark_tensors[t].w_name);
                if (w_raw && s_raw && w_pk && s_pk && w_rec && s_rec) {
                    fseek(fp, (long)(hdr44.data_section_offset + tw->off_start), SEEK_SET);
                    size_t rw = fread(w_raw, 1, w_sz, fp);
                    fseek(fp, (long)(hdr44.data_section_offset + ts->off_start), SEEK_SET);
                    size_t rs = fread(s_raw, 1, s_sz, fp);
                    CHECK(rw == w_sz && rs == s_sz, "Read real %s bytes", dspark_tensors[t].w_name);

                    size_t bad_idx = 0;
                    CHECK(dsv41_validate_no_nan_e8m0_ex(s_raw, s_sz, &bad_idx) == 0 && bad_idx == SIZE_MAX,
                          "Real %s passes dsv41_validate_no_nan_e8m0_ex", dspark_tensors[t].s_name);

                    int r1 = dsv41_pack_dense_fp8_wmma(w_raw, s_raw, n, k, w_pk, w_sz, s_pk, s_sz);
                    int r2 = dsv41_unpack_dense_fp8_wmma(w_pk, w_sz, s_pk, s_sz, n, k,
                                                         w_rec, w_sz, s_rec, s_sz, true);
                    CHECK(r1 == 0 && r2 == 0 &&
                          memcmp(w_rec, w_raw, w_sz) == 0 &&
                          memcmp(s_rec, s_raw, s_sz) == 0,
                          "Real %s [%u,%u] pack+unpack bit-exact", dspark_tensors[t].w_name, n, k);
                    printf("  Verified real %s ([%u, %u], 0xFF count=0): pack+unpack bit-exact.\n",
                           dspark_tensors[t].w_name, n, k);
                }
                free(w_raw); free(s_raw); free(w_pk); free(s_pk); free(w_rec); free(s_rec);
            }
        }
        if (fp) fclose(fp);
        dsv41_free_safetensors_header(&hdr44);
    }
}

/* ----------------------------------------------------------------------------
 * Test 11: BF16 -> 32x32 MXFP8 Quantizer & Direct WMMA Packer Unit Tests
 * ---------------------------------------------------------------------------- */
static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000U) == 0x7F800000U) {
        return (uint16_t)(u >> 16);
    }
    uint32_t lsb = (u >> 16) & 1U;
    uint32_t rounded = u + 0x7FFFU + lsb;
    return (uint16_t)(rounded >> 16);
}

static double bf16_to_f64(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return (double)f;
}

static double e4m3fn_to_f64(uint8_t c) {
    const double sign = (c & 0x80U) ? -1.0 : 1.0;
    const uint32_t mag = (uint32_t)(c & 0x7FU);
    if (mag < 8U) {
        return sign * ((double)mag / 512.0);
    }
    const int32_t exp_val = (int32_t)(mag >> 3) - 7;
    const double mant = 1.0 + (double)(mag & 7U) / 8.0;
    uint64_t pow2_bits = ((uint64_t)(uint32_t)(exp_val + 1023)) << 52;
    double pow2 = 0.0;
    memcpy(&pow2, &pow2_bits, sizeof(pow2));
    return sign * mant * pow2;
}

static double e8m0_to_f64(uint8_t s) {
    const int32_t exp_val = (int32_t)s - 127;
    uint64_t bits = ((uint64_t)(uint32_t)(exp_val + 1023)) << 52;
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static double newton_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    double g = x;
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    bits = (bits >> 1) + (1023ULL << 51);
    memcpy(&g, &bits, sizeof(g));
    for (int i = 0; i < 8; i++) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

static double compute_bf16_vs_mxfp8_rel_l2(const uint16_t *bf16,
                                           const uint8_t  *fp8_rm,
                                           const uint8_t  *scales_rm,
                                           uint32_t        n,
                                           uint32_t        k,
                                           double         *out_max_abs) {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double max_abs = 0.0;
    const size_t ks_cols = (size_t)(k / 32U);
    for (uint32_t r = 0; r < n; r++) {
        const size_t nb = (size_t)(r / 32U);
        for (uint32_t c = 0; c < k; c++) {
            const size_t kb = (size_t)(c / 32U);
            const size_t idx = (size_t)r * (size_t)k + (size_t)c;
            const double orig = bf16_to_f64(bf16[idx]);
            const double deq  = e4m3fn_to_f64(fp8_rm[idx]) * e8m0_to_f64(scales_rm[nb * ks_cols + kb]);
            const double d = deq - orig;
            const double ad = (d < 0.0) ? -d : d;
            if (ad > max_abs) max_abs = ad;
            err_sq += d * d;
            ref_sq += orig * orig;
        }
    }
    if (out_max_abs) *out_max_abs = max_abs;
    return (ref_sq > 0.0) ? (newton_sqrt(err_sq) / newton_sqrt(ref_sq)) : 0.0;
}

static void test_bf16_quant_pack_dense_fp8_wmma(void) {
    printf("\n=== Test 11: BF16 -> 32x32 MXFP8 Quant+Packer Unit & Negative Tests ===\n");

    /* 11a. All-zero block + RNE tie values + ragged K=576->640 padding */
    {
        const uint32_t n = 64U, k = 576U, kp = 640U;
        const size_t n_elems = (size_t)n * (size_t)k;
        const size_t dw_sz   = (size_t)n * (size_t)kp;
        const size_t ds_sz   = (size_t)(n / 32U) * (size_t)(kp / 32U);
        const size_t ss_sz   = (size_t)(n / 32U) * (size_t)(k / 32U);

        uint16_t *bf16  = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
        uint8_t  *dst_w = (uint8_t *)malloc(dw_sz);
        uint8_t  *dst_s = (uint8_t *)malloc(ds_sz);
        uint8_t  *rec_w = (uint8_t *)malloc(n_elems);
        uint8_t  *rec_s = (uint8_t *)malloc(ss_sz);
        CHECK(bf16 && dst_w && dst_s && rec_w && rec_s, "BF16 quant test alloc");
        if (bf16 && dst_w && dst_s && rec_w && rec_s) {
            /* Block (0, 0): ALL ZEROS -> must emit 0x00 data + scale 127.
             * Block (0, 1): amax = 448.0 -> e = 0 -> scale = 127, test exact RNE ties!
             *   - 448.0       -> 0x7E (max finite)
             *   - -448.0      -> 0xFE
             *   - 1.0625      -> halfway between 1.0 (0x38, even) and 1.125 (0x39, odd) -> ties-to-even 0x38
             *   - 1.1875      -> halfway between 1.125 (0x39, odd) and 1.25 (0x3A, even) -> ties-to-even 0x3A
             *   - -1.1875     -> 0xBA
             *   - 1.0/1024.0  -> halfway between 0 (0x00, even) and 1/512 (0x01, odd) -> ties-to-even 0x00
             *   - 3.0/1024.0  -> halfway between 1/512 (0x01, odd) and 2/512 (0x02, even) -> ties-to-even 0x02
             *   - 15.0/1024.0 -> halfway between 7/512 (0x07, odd) and 8/512 (0x08, even) -> ties-to-even 0x08
             *   - 0x0001      -> BF16 subnormal -> underflows to 0x00
             * Block (1, 0..17): smooth pseudo-random finite values across all K=576 cols. */
            bf16[0 * k + 32 + 0] = f32_to_bf16_rne(448.0f);
            bf16[0 * k + 32 + 1] = f32_to_bf16_rne(-448.0f);
            bf16[0 * k + 32 + 2] = f32_to_bf16_rne(1.0625f);
            bf16[0 * k + 32 + 3] = f32_to_bf16_rne(1.1875f);
            bf16[0 * k + 32 + 4] = f32_to_bf16_rne(-1.1875f);
            bf16[0 * k + 32 + 5] = f32_to_bf16_rne(1.0f / 1024.0f);
            bf16[0 * k + 32 + 6] = f32_to_bf16_rne(3.0f / 1024.0f);
            bf16[0 * k + 32 + 7] = f32_to_bf16_rne(15.0f / 1024.0f);
            bf16[0 * k + 32 + 8] = 0x0001U; /* min positive BF16 subnormal */

            /* Block (0, 2): amax = 224.0 -> e = -1 -> scale = 126 */
            bf16[0 * k + 64 + 0] = f32_to_bf16_rne(224.0f);
            /* Block (0, 3): amax = 225.0 -> e = 0 -> scale = 127 */
            bf16[0 * k + 96 + 0] = f32_to_bf16_rne(225.0f);
            /* Block (0, 4): all -0.0 (0x8000) -> amax == 0 -> must emit 0x00 + scale 127 */
            for (uint32_t r = 0; r < 32U; r++) {
                for (uint32_t kk = 0; kk < 32U; kk++) {
                    bf16[r * k + 128U + kk] = 0x8000U;
                }
            }
            /* Row-block 1 (rows 32..63): deterministic finite distribution */
            for (uint32_t r = 32U; r < 64U; r++) {
                for (uint32_t c = 0; c < k; c++) {
                    int32_t v = (int32_t)(((r * 131U + c * 37U) % 2001U)) - 1000;
                    bf16[(size_t)r * k + c] = f32_to_bf16_rne((float)v * 0.001f);
                }
            }

            memset(dst_w, 0xEE, dw_sz);
            memset(dst_s, 0xEE, ds_sz);
            int rc = dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, dst_w, dw_sz, dst_s, ds_sz);
            CHECK(rc == 0, "quant_pack K=576->640 rc==0 (got %d)", rc);
            CHECK(dsv41_validate_no_nan_e8m0(dst_s, ds_sz) == 0, "quant_pack produces ZERO 0xFF scales");

            int rcu = dsv41_unpack_dense_fp8_wmma(dst_w, dw_sz, dst_s, ds_sz, n, k,
                                                  rec_w, n_elems, rec_s, ss_sz, true);
            CHECK(rcu == 0, "unpack + verify_pad on quant_pack K=576->640 rc==0 (got %d)", rcu);

            /* Verify block (0, 0) all-zero -> scale 127 and all 32x32 bytes == 0x00 */
            CHECK(rec_s[0] == 127U, "All-zero block (0,0) scale == 127 (got %u)", rec_s[0]);
            size_t z_errs = 0;
            for (uint32_t r = 0; r < 32U; r++) {
                for (uint32_t kk = 0; kk < 32U; kk++) {
                    if (rec_w[r * k + kk] != 0x00U) z_errs++;
                    if (rec_w[r * k + 128U + kk] != 0x00U) z_errs++;
                }
            }
            CHECK(z_errs == 0 && rec_s[4] == 127U,
                  "All-zero (+0.0 & -0.0) 32x32 blocks emit 0x00 + scale 127 (errs=%zu, s=%u)",
                  z_errs, rec_s[4]);

            /* Verify block (0, 1) exact RNE ties-to-even codes */
            CHECK(rec_s[1] == 127U, "Block (0,1) amax=448.0 -> scale=127 (got %u)", rec_s[1]);
            CHECK(rec_w[32 + 0] == 0x7EU, "448.0 -> 0x7E (got 0x%02X)", rec_w[32 + 0]);
            CHECK(rec_w[32 + 1] == 0xFEU, "-448.0 -> 0xFE (got 0x%02X)", rec_w[32 + 1]);
            CHECK(rec_w[32 + 2] == 0x38U, "1.0625 tie -> even 0x38 (got 0x%02X)", rec_w[32 + 2]);
            CHECK(rec_w[32 + 3] == 0x3AU, "1.1875 tie -> even 0x3A (got 0x%02X)", rec_w[32 + 3]);
            CHECK(rec_w[32 + 4] == 0xBAU, "-1.1875 tie -> even 0xBA (got 0x%02X)", rec_w[32 + 4]);
            CHECK(rec_w[32 + 5] == 0x00U, "0.5/512 tie -> even 0x00 (got 0x%02X)", rec_w[32 + 5]);
            CHECK(rec_w[32 + 6] == 0x02U, "1.5/512 tie -> even 0x02 (got 0x%02X)", rec_w[32 + 6]);
            CHECK(rec_w[32 + 7] == 0x08U, "7.5/512 subnormal/normal tie -> even 0x08 (got 0x%02X)", rec_w[32 + 7]);
            CHECK(rec_w[32 + 8] == 0x00U, "BF16 min subnormal -> 0x00 (got 0x%02X)", rec_w[32 + 8]);

            /* Verify exact boundary exponents 224.0 vs 225.0 */
            CHECK(rec_s[2] == 126U && rec_w[64] == 0x7EU,
                  "Block (0,2) amax=224.0 -> scale=126, code=0x7E (got s=%u c=0x%02X)", rec_s[2], rec_w[64]);
            CHECK(rec_s[3] == 127U, "Block (0,3) amax=225.0 -> scale=127 (got %u)", rec_s[3]);

            /* Verify padded scale columns [18, 19] == 127 on both row-blocks */
            CHECK(dst_s[18] == 127U && dst_s[19] == 127U &&
                  dst_s[20 + 18] == 127U && dst_s[20 + 19] == 127U,
                  "K=576->640 padded scale tail cols == 127");

            double max_abs = 0.0;
            double rel_l2 = compute_bf16_vs_mxfp8_rel_l2(bf16, rec_w, rec_s, n, k, &max_abs);
            CHECK(rel_l2 < 0.05, "Synthetic K=576->640 dequant rel_L2=%.6f < 0.05", rel_l2);
        }

        /* 11b. Negative tests: NaN / +Inf / -Inf rejection without mutating dst */
        if (bf16 && dst_w && dst_s) {
            memset(bf16, 0, n_elems * sizeof(uint16_t));
            const uint16_t bad_vals[5] = { 0x7FC0U, 0x7F81U, 0xFFFFU, 0x7F80U, 0xFF80U };
            const size_t   bad_pos[3]  = { 0U, n_elems / 2U, n_elems - 1U };
            for (size_t v = 0; v < 5; v++) {
                for (size_t p = 0; p < 3; p++) {
                    bf16[bad_pos[p]] = bad_vals[v];
                    memset(dst_w, 0xCC, dw_sz);
                    memset(dst_s, 0xCC, ds_sz);
                    int rc = dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, dst_w, dw_sz, dst_s, ds_sz);
                    CHECK(rc == -EINVAL && dst_w[0] == 0xCCU && dst_s[0] == 0xCCU,
                          "Reject BF16 0x%04X at pos %zu with -EINVAL without mutating dst (rc=%d)",
                          bad_vals[v], bad_pos[p], rc);
                    bf16[bad_pos[p]] = 0x0000U;
                }
            }

            /* NULL, invalid dims, insufficient capacity */
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(NULL, n, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects NULL src_bf16");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, NULL, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects NULL dst_w");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, dst_w, dw_sz, NULL, ds_sz) == -EINVAL,
                  "quant_pack rejects NULL dst_s");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, 0, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects N==0");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, 0, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects K==0");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, 16, k, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects N=16");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, 577, dst_w, dw_sz, dst_s, ds_sz) == -EINVAL,
                  "quant_pack rejects K=577");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, dst_w, dw_sz - 1, dst_s, ds_sz) == -ENOSPC,
                  "quant_pack rejects dst_w_cap - 1");
            CHECK(dsv41_quant_pack_bf16_to_dense_fp8_wmma(bf16, n, k, dst_w, dw_sz, dst_s, ds_sz - 1) == -ENOSPC,
                  "quant_pack rejects dst_s_cap - 1");
        }
        free(bf16); free(dst_w); free(dst_s); free(rec_w); free(rec_s);
    }

    /* 11c. Multi-group helper dsv41_quant_pack_compressor_r2 (G=2 [512, 5120]) */
    {
        dsv41_tp4_dense_gemm_spec_t sp;
        CHECK(dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COMPRESSOR_R2, &sp) == 0, "compressor_r2 spec");
        const size_t g_elems = (size_t)sp.group_info.src_w_bytes;
        const size_t g_w     = (size_t)sp.group_info.dst_w_bytes;
        const size_t g_s     = (size_t)sp.group_info.dst_s_bytes;
        const size_t tot_w   = (size_t)sp.total_dst_w_bytes;
        const size_t tot_s   = (size_t)sp.total_dst_s_bytes;

        uint16_t *wkv   = (uint16_t *)malloc(g_elems * sizeof(uint16_t));
        uint16_t *wgate = (uint16_t *)malloc(g_elems * sizeof(uint16_t));
        uint8_t  *dw_r2 = (uint8_t *)malloc(tot_w);
        uint8_t  *ds_r2 = (uint8_t *)malloc(tot_s);
        uint8_t  *dw_2  = (uint8_t *)malloc(tot_w);
        uint8_t  *ds_2  = (uint8_t *)malloc(tot_s);
        CHECK(wkv && wgate && dw_r2 && ds_r2 && dw_2 && ds_2, "compressor_r2 synth alloc");
        if (wkv && wgate && dw_r2 && ds_r2 && dw_2 && ds_2) {
            for (size_t i = 0; i < g_elems; i++) {
                int32_t a = (int32_t)((i * 29U) % 1001U) - 500;
                int32_t b = (int32_t)((i * 43U) % 1001U) - 500;
                wkv[i]   = f32_to_bf16_rne((float)a * 0.0002f);
                wgate[i] = f32_to_bf16_rne((float)b * 0.0005f);
            }
            int r0 = dsv41_quant_pack_compressor_r2(wkv, wgate, dw_r2, tot_w, ds_r2, tot_s);
            int r1 = dsv41_quant_pack_bf16_to_dense_fp8_wmma(wkv, 512U, 5120U, dw_2, g_w, ds_2, g_s);
            int r2 = dsv41_quant_pack_bf16_to_dense_fp8_wmma(wgate, 512U, 5120U, dw_2 + g_w, g_w, ds_2 + g_s, g_s);
            CHECK(r0 == 0 && r1 == 0 && r2 == 0 &&
                  memcmp(dw_r2, dw_2, tot_w) == 0 &&
                  memcmp(ds_r2, ds_2, tot_s) == 0,
                  "dsv41_quant_pack_compressor_r2 matches 2x single quant_pack byte-exact");

            /* NaN in wgate (group 1) must reject BEFORE mutating group 0 of dst */
            wgate[g_elems - 1] = 0x7FC0U;
            memset(dw_r2, 0xAA, tot_w);
            memset(ds_r2, 0xAA, tot_s);
            int rnan = dsv41_quant_pack_compressor_r2(wkv, wgate, dw_r2, tot_w, ds_r2, tot_s);
            CHECK(rnan == -EINVAL && dw_r2[0] == 0xAAU && ds_r2[0] == 0xAAU,
                  "compressor_r2 rejects NaN in wgate without mutating group 0 dst (rc=%d)", rnan);
            wgate[g_elems - 1] = 0x0000U;

            CHECK(dsv41_quant_pack_compressor_r2(NULL, wgate, dw_r2, tot_w, ds_r2, tot_s) == -EINVAL,
                  "compressor_r2 rejects NULL wkv");
            CHECK(dsv41_quant_pack_compressor_r2(wkv, NULL, dw_r2, tot_w, ds_r2, tot_s) == -EINVAL,
                  "compressor_r2 rejects NULL wgate");
            CHECK(dsv41_quant_pack_compressor_r2(wkv, wgate, dw_r2, tot_w - 1, ds_r2, tot_s) == -ENOSPC,
                  "compressor_r2 rejects dst_w_cap - 1");
            CHECK(dsv41_quant_pack_compressor_r2(wkv, wgate, dw_r2, tot_w, ds_r2, tot_s - 1) == -ENOSPC,
                  "compressor_r2 rejects dst_s_cap - 1");
        }
        free(wkv); free(wgate); free(dw_r2); free(ds_r2); free(dw_2); free(ds_2);
    }

    printf("  All BF16 -> 32x32 MXFP8 quant+packer unit & negative tests passed.\n");
}

/* ----------------------------------------------------------------------------
 * Test 12: Real Checkpoint Compressor BF16 -> MXFP8 Quant+Pack Verification
 * ---------------------------------------------------------------------------- */
static void test_real_checkpoint_compressor_quant_pack(const char *model_dir) {
    char shard5_path[1024];
    char shard23_path[1024];
    snprintf(shard5_path,  sizeof(shard5_path),  "%s/model-00005-of-00048.safetensors", model_dir);
    snprintf(shard23_path, sizeof(shard23_path), "%s/model-00023-of-00048.safetensors", model_dir);

    dsv41_st_hdr_t hdr5, hdr23;
    int has5  = (dsv41_parse_safetensors_header(shard5_path, &hdr5) == 0);
    int has23 = (dsv41_parse_safetensors_header(shard23_path, &hdr23) == 0);
    if (!has5 && !has23) {
        printf("\n=== Test 12: Skipped (compressor shards 5 & 23 not present) ===\n");
        return;
    }

    printf("\n=== Test 12: Real Checkpoint Compressor BF16 -> 32x32 MXFP8 Quant+Pack ===\n");

    const size_t mat_elems = (size_t)DSV41_HEAD_DIM * (size_t)DSV41_HIDDEN; /* 512 * 5120 */
    const size_t mat_bf16  = mat_elems * sizeof(uint16_t);                  /* 5,242,880 B */
    const size_t mat_fp8   = mat_elems;                                     /* 2,621,440 B */
    const size_t mat_sc    = (size_t)(DSV41_HEAD_DIM / 32U) * (size_t)(DSV41_HIDDEN / 32U); /* 2,560 B */
    const size_t norm_bytes = (size_t)DSV41_HEAD_DIM * sizeof(uint16_t);    /* 1,024 B */

    /* 12a. Ratio-2 owner L2 (shard 5): wkv, wgate, norm */
    if (has5) {
        const dsv41_st_hdr_entry_t *e_wkv = NULL, *e_wgate = NULL, *e_norm = NULL;
        for (size_t i = 0; i < hdr5.num_entries; i++) {
            if (strcmp(hdr5.entries[i].name, "layers.2.attn.compressor.wkv.weight") == 0)   e_wkv   = &hdr5.entries[i];
            if (strcmp(hdr5.entries[i].name, "layers.2.attn.compressor.wgate.weight") == 0) e_wgate = &hdr5.entries[i];
            if (strcmp(hdr5.entries[i].name, "layers.2.attn.compressor.norm.weight") == 0)  e_norm  = &hdr5.entries[i];
        }
        CHECK(e_wkv && e_wgate && e_norm,
              "Found layers.2.attn.compressor.{wkv,wgate,norm}.weight in shard 5");
        if (e_wkv && e_wgate && e_norm) {
            CHECK(e_wkv->dtype == DSV41_DTYPE_BF16 && (size_t)(e_wkv->off_end - e_wkv->off_start) == mat_bf16 &&
                  e_wgate->dtype == DSV41_DTYPE_BF16 && (size_t)(e_wgate->off_end - e_wgate->off_start) == mat_bf16 &&
                  e_norm->dtype == DSV41_DTYPE_BF16 && (size_t)(e_norm->off_end - e_norm->off_start) == norm_bytes,
                  "L2 compressor BF16 sizes match (wkv=5,242,880 B, wgate=5,242,880 B, norm=1,024 B)");

            FILE *fp = fopen(shard5_path, "rb");
            uint16_t *wkv   = (uint16_t *)malloc(mat_bf16);
            uint16_t *wgate = (uint16_t *)malloc(mat_bf16);
            uint16_t *norm  = (uint16_t *)malloc(norm_bytes);
            uint8_t  *pk_w  = (uint8_t *)malloc(2U * mat_fp8);
            uint8_t  *pk_s  = (uint8_t *)malloc(2U * mat_sc);
            uint8_t  *u_w   = (uint8_t *)malloc(mat_fp8);
            uint8_t  *u_s   = (uint8_t *)malloc(mat_sc);
            CHECK(fp && wkv && wgate && norm && pk_w && pk_s && u_w && u_s, "L2 compressor alloc");
            if (fp && wkv && wgate && norm && pk_w && pk_s && u_w && u_s) {
                fseek(fp, (long)(hdr5.data_section_offset + e_wkv->off_start), SEEK_SET);
                size_t r1 = fread(wkv, 1, mat_bf16, fp);
                fseek(fp, (long)(hdr5.data_section_offset + e_wgate->off_start), SEEK_SET);
                size_t r2 = fread(wgate, 1, mat_bf16, fp);
                fseek(fp, (long)(hdr5.data_section_offset + e_norm->off_start), SEEK_SET);
                size_t r3 = fread(norm, 1, norm_bytes, fp);
                CHECK(r1 == mat_bf16 && r2 == mat_bf16 && r3 == norm_bytes, "Read L2 compressor tensors");

                size_t norm_nonfin = 0;
                for (size_t i = 0; i < DSV41_HEAD_DIM; i++) {
                    if ((norm[i] & 0x7F80U) == 0x7F80U) norm_nonfin++;
                }
                CHECK(norm_nonfin == 0, "L2 compressor.norm.weight [512] BF16 all finite");

                int rqp = dsv41_quant_pack_compressor_r2(wkv, wgate, pk_w, 2U * mat_fp8, pk_s, 2U * mat_sc);
                CHECK(rqp == 0, "L2 dsv41_quant_pack_compressor_r2 rc==0 (got %d)", rqp);
                size_t bad_idx = 0;
                CHECK(dsv41_validate_no_nan_e8m0_ex(pk_s, 2U * mat_sc, &bad_idx) == 0 && bad_idx == SIZE_MAX,
                      "L2 compressor_r2 packed scales have ZERO 0xFF bytes");

                int ru0 = dsv41_unpack_dense_fp8_wmma(pk_w, mat_fp8, pk_s, mat_sc,
                                                      DSV41_HEAD_DIM, DSV41_HIDDEN, u_w, mat_fp8, u_s, mat_sc, true);
                double max_abs0 = 0.0;
                double l2_0 = compute_bf16_vs_mxfp8_rel_l2(wkv, u_w, u_s, DSV41_HEAD_DIM, DSV41_HIDDEN, &max_abs0);
                CHECK(ru0 == 0 && l2_0 < 0.035,
                      "L2 compressor.wkv unpack clean & rel_L2=%.6f < 0.035", l2_0);

                int ru1 = dsv41_unpack_dense_fp8_wmma(pk_w + mat_fp8, mat_fp8, pk_s + mat_sc, mat_sc,
                                                      DSV41_HEAD_DIM, DSV41_HIDDEN, u_w, mat_fp8, u_s, mat_sc, true);
                double max_abs1 = 0.0;
                double l2_1 = compute_bf16_vs_mxfp8_rel_l2(wgate, u_w, u_s, DSV41_HEAD_DIM, DSV41_HIDDEN, &max_abs1);
                CHECK(ru1 == 0 && l2_1 < 0.035,
                      "L2 compressor.wgate unpack clean & rel_L2=%.6f < 0.035", l2_1);

                printf("  Real L2 compressor_r2 (G=2, 5,242,880 B W, 5,120 B S, norm 1,024 B, 0xFF=0):\n");
                printf("    layers.2.attn.compressor.wkv   : rel_L2=%.6f (%.4f%%) max_abs=%.6e\n",
                       l2_0, l2_0 * 100.0, max_abs0);
                printf("    layers.2.attn.compressor.wgate : rel_L2=%.6f (%.4f%%) max_abs=%.6e\n",
                       l2_1, l2_1 * 100.0, max_abs1);
            }
            if (fp) fclose(fp);
            free(wkv); free(wgate); free(norm); free(pk_w); free(pk_s); free(u_w); free(u_s);
        }
        dsv41_free_safetensors_header(&hdr5);
    }

    /* 12b. Ratio-1 owner L20 (shard 23): wkv, norm */
    if (has23) {
        const dsv41_st_hdr_entry_t *e_wkv = NULL, *e_norm = NULL;
        for (size_t i = 0; i < hdr23.num_entries; i++) {
            if (strcmp(hdr23.entries[i].name, "layers.20.attn.compressor.wkv.weight") == 0)  e_wkv  = &hdr23.entries[i];
            if (strcmp(hdr23.entries[i].name, "layers.20.attn.compressor.norm.weight") == 0) e_norm = &hdr23.entries[i];
        }
        CHECK(e_wkv && e_norm, "Found layers.20.attn.compressor.{wkv,norm}.weight in shard 23");
        if (e_wkv && e_norm) {
            CHECK(e_wkv->dtype == DSV41_DTYPE_BF16 && (size_t)(e_wkv->off_end - e_wkv->off_start) == mat_bf16 &&
                  e_norm->dtype == DSV41_DTYPE_BF16 && (size_t)(e_norm->off_end - e_norm->off_start) == norm_bytes,
                  "L20 compressor BF16 sizes match (wkv=5,242,880 B, norm=1,024 B)");

            FILE *fp = fopen(shard23_path, "rb");
            uint16_t *wkv  = (uint16_t *)malloc(mat_bf16);
            uint16_t *norm = (uint16_t *)malloc(norm_bytes);
            uint8_t  *pk_w = (uint8_t *)malloc(mat_fp8);
            uint8_t  *pk_s = (uint8_t *)malloc(mat_sc);
            uint8_t  *u_w  = (uint8_t *)malloc(mat_fp8);
            uint8_t  *u_s  = (uint8_t *)malloc(mat_sc);
            CHECK(fp && wkv && norm && pk_w && pk_s && u_w && u_s, "L20 compressor alloc");
            if (fp && wkv && norm && pk_w && pk_s && u_w && u_s) {
                fseek(fp, (long)(hdr23.data_section_offset + e_wkv->off_start), SEEK_SET);
                size_t r1 = fread(wkv, 1, mat_bf16, fp);
                fseek(fp, (long)(hdr23.data_section_offset + e_norm->off_start), SEEK_SET);
                size_t r2 = fread(norm, 1, norm_bytes, fp);
                CHECK(r1 == mat_bf16 && r2 == norm_bytes, "Read L20 compressor tensors");

                size_t norm_nonfin = 0;
                for (size_t i = 0; i < DSV41_HEAD_DIM; i++) {
                    if ((norm[i] & 0x7F80U) == 0x7F80U) norm_nonfin++;
                }
                CHECK(norm_nonfin == 0, "L20 compressor.norm.weight [512] BF16 all finite");

                int rqp = dsv41_quant_pack_bf16_to_dense_fp8_wmma(
                    wkv, DSV41_HEAD_DIM, DSV41_HIDDEN, pk_w, mat_fp8, pk_s, mat_sc);
                CHECK(rqp == 0, "L20 dsv41_quant_pack_bf16_to_dense_fp8_wmma rc==0 (got %d)", rqp);
                size_t bad_idx = 0;
                CHECK(dsv41_validate_no_nan_e8m0_ex(pk_s, mat_sc, &bad_idx) == 0 && bad_idx == SIZE_MAX,
                      "L20 compressor_r1 packed scales have ZERO 0xFF bytes");

                int ru = dsv41_unpack_dense_fp8_wmma(pk_w, mat_fp8, pk_s, mat_sc,
                                                     DSV41_HEAD_DIM, DSV41_HIDDEN, u_w, mat_fp8, u_s, mat_sc, true);
                double max_abs = 0.0;
                double l2 = compute_bf16_vs_mxfp8_rel_l2(wkv, u_w, u_s, DSV41_HEAD_DIM, DSV41_HIDDEN, &max_abs);
                CHECK(ru == 0 && l2 < 0.035,
                      "L20 compressor.wkv unpack clean & rel_L2=%.6f < 0.035", l2);

                printf("  Real L20 compressor_r1 (G=1, 2,621,440 B W, 2,560 B S, norm 1,024 B, 0xFF=0):\n");
                printf("    layers.20.attn.compressor.wkv  : rel_L2=%.6f (%.4f%%) max_abs=%.6e\n",
                       l2, l2 * 100.0, max_abs);
            }
            if (fp) fclose(fp);
            free(wkv); free(norm); free(pk_w); free(pk_s); free(u_w); free(u_s);
        }
        dsv41_free_safetensors_header(&hdr23);
    }
}

int main(int argc, char **argv) {
    const char *index_path = (argc > 1) ? argv[1] : DEFAULT_INDEX_PATH;
    const char *model_dir  = (argc > 2) ? argv[2] : DEFAULT_MODEL_DIR;

    test_constants_and_masks();

    /* Test 2: TP4 Plan */
    printf("\n=== Test 2: TP4 Shard Plan on Real 96,085-Tensor Index ===\n");
    dsv41_index_t tp4_idx;
    int rc = dsv41_load_index(index_path, DSV41_MODE_TP4, &tp4_idx);
    CHECK(rc == 0, "dsv41_load_index(TP4) rc==0 (got %d)", rc);
    if (rc == 0) {
        verify_plan_coverage(&tp4_idx, true);
        print_plan_summary("TP4", &tp4_idx);
    }

    /* Test 3: EP4 + DP Attention Plan */
    printf("\n=== Test 3: EP4+DPA Shard Plan on Real 96,085-Tensor Index ===\n");
    dsv41_index_t ep4_idx;
    rc = dsv41_load_index(index_path, DSV41_MODE_EP4_DPA, &ep4_idx);
    CHECK(rc == 0, "dsv41_load_index(EP4+DPA) rc==0 (got %d)", rc);
    if (rc == 0) {
        verify_plan_coverage(&ep4_idx, false);
        print_plan_summary("EP4+DPA", &ep4_idx);
    }

    /* Test 4: Verify Real Safetensors Headers across all present shards */
    printf("\n=== Test 4: Real Safetensors Header Verification (%s) ===\n", model_dir);
    dsv41_verify_stats_t vst;
    int hrc = dsv41_verify_shard_headers_ex(&tp4_idx, model_dir, &vst);
    printf("  Shards present: %u / %u (missing=%u, corrupt=%u)\n",
           vst.shards_present, vst.shards_total, vst.shards_missing, vst.shards_corrupt);
    printf("  Tensors verified: %" PRIu64 " | Mismatches: %" PRIu64
           " (missing_in_present=%" PRIu64 ", wrong_shard=%" PRIu64
           ", dup=%" PRIu64 ", extra=%" PRIu64 ", schema=%" PRIu64 ")\n",
           vst.verified_tensors, vst.mismatches,
           vst.missing_in_present_shards, vst.wrong_shard_tensors,
           vst.duplicate_tensors, vst.extra_tensors, vst.schema_mismatches);
    CHECK(hrc == 0 && vst.mismatches == 0 &&
          vst.missing_in_present_shards == 0 && vst.wrong_shard_tensors == 0 &&
          vst.duplicate_tensors == 0 && vst.extra_tensors == 0 &&
          vst.schema_mismatches == 0 && vst.shards_corrupt == 0,
          "Real safetensors header verification 0 mismatches across all checks");
    if (vst.shards_present == DSV41_CKPT_N_SHARDS) {
        CHECK(vst.shards_missing == 0 && vst.verified_tensors == DSV41_CKPT_N_TENSORS,
              "All 96,085 tensors verified against all 48 real safetensors headers");
        uint64_t flag_count = 0;
        for (size_t i = 0; i < tp4_idx.num_tensors; i++) {
            if (tp4_idx.tensors[i].header_verified == 1) flag_count++;
        }
        CHECK(flag_count == DSV41_CKPT_N_TENSORS,
              "All 96,085 tensors have header_verified == 1 (got %" PRIu64 ")", flag_count);
    }

    /* Test 5 & 6: MXFP4 Repacker */
    test_mxfp4_repacker();
    test_real_checkpoint_expert_repack(model_dir);

    /* Test 7: Synthetic Two-Shard Header Verification Regressions */
    test_header_verification_regressions();

    /* Test 8-12: Dense FP8 WMMA Packer/Unpacker, Negative Tests, E8M0 Validator,
     * BF16 -> 32x32 MXFP8 Quant+Packer & Real Checkpoint Verification */
    test_dense_fp8_wmma_packer(&tp4_idx, &ep4_idx);
    test_dense_fp8_wmma_negative();
    test_validate_no_nan_e8m0();
    test_real_checkpoint_dense_fp8_pack(model_dir);
    test_bf16_quant_pack_dense_fp8_wmma();
    test_real_checkpoint_compressor_quant_pack(model_dir);

    dsv41_free_index(&tp4_idx);
    dsv41_free_index(&ep4_idx);

    printf("\n============================================================\n");
    printf("DSV41 LOADER TEST RESULT: %d PASS, %d FAIL\n", g_pass, g_fail);
    printf("============================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
