// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/dsv41_weights.c
 * DeepSeek-V4.1-Flash Safetensors Index/Header Parser, TP4/EP4+DPA Shard Plan,
 * and MXFP4 Expert Repacker (CPU-only ISO C99, zero GPU/KFD/HIP dependencies).
 * ============================================================================ */

#include "dsv41_weights.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------------------------
 * Small helpers
 * ---------------------------------------------------------------------------- */

size_t dsv41_dtype_elem_size(dsv41_dtype_t dt) {
    switch (dt) {
        case DSV41_DTYPE_BF16:    return 2;
        case DSV41_DTYPE_F32:     return 4;
        case DSV41_DTYPE_F16:     return 2;
        case DSV41_DTYPE_I8:      return 1;
        case DSV41_DTYPE_U8:      return 1;
        case DSV41_DTYPE_F8_E4M3: return 1;
        case DSV41_DTYPE_F8_E8M0: return 1;
        default:                  return 0;
    }
}

const char *dsv41_dtype_name(dsv41_dtype_t dt) {
    switch (dt) {
        case DSV41_DTYPE_BF16:    return "BF16";
        case DSV41_DTYPE_F32:     return "F32";
        case DSV41_DTYPE_F16:     return "F16";
        case DSV41_DTYPE_I8:      return "I8";
        case DSV41_DTYPE_U8:      return "U8";
        case DSV41_DTYPE_F8_E4M3: return "F8_E4M3";
        case DSV41_DTYPE_F8_E8M0: return "F8_E8M0";
        default:                  return "UNKNOWN";
    }
}

const char *dsv41_policy_name(dsv41_shard_policy_t p) {
    switch (p) {
        case SHARD_COL:         return "SHARD_COL";
        case SHARD_ROW:         return "SHARD_ROW";
        case SHARD_EXPERT_COL:  return "SHARD_EXPERT_COL";
        case SHARD_EXPERT_ROW:  return "SHARD_EXPERT_ROW";
        case SHARD_REPLICATED:  return "SHARD_REPLICATED";
        case SHARD_SKIP_VISION: return "SHARD_SKIP_VISION";
        default:                return "SHARD_UNKNOWN";
    }
}

const char *dsv41_mem_tier_name(dsv41_mem_tier_t m) {
    switch (m) {
        case MEM_NONE:        return "MEM_NONE";
        case MEM_GPU_HBM:     return "MEM_GPU_HBM";
        case MEM_HOST_PINNED: return "MEM_HOST_PINNED";
        default:              return "MEM_UNKNOWN";
    }
}

static dsv41_dtype_t parse_dtype_str(const char *s, size_t len) {
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return DSV41_DTYPE_BF16;
    if (len == 3 && memcmp(s, "F32", 3) == 0)  return DSV41_DTYPE_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0)  return DSV41_DTYPE_F16;
    if (len == 2 && memcmp(s, "I8", 2) == 0)   return DSV41_DTYPE_I8;
    if (len == 2 && memcmp(s, "U8", 2) == 0)   return DSV41_DTYPE_U8;
    if (len == 7 && memcmp(s, "F8_E4M3", 7) == 0) return DSV41_DTYPE_F8_E4M3;
    if (len == 9 && memcmp(s, "F8_E4M3FN", 9) == 0) return DSV41_DTYPE_F8_E4M3;
    if (len == 7 && memcmp(s, "F8_E8M0", 7) == 0) return DSV41_DTYPE_F8_E8M0;
    return DSV41_DTYPE_UNKNOWN;
}

static uint64_t fnv1a_hash(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static int parse_u32_prefix(const char *s, uint32_t *out_val, const char **out_next) {
    if (!isdigit((unsigned char)*s)) return -1;
    uint64_t v = 0;
    while (isdigit((unsigned char)*s)) {
        v = v * 10ULL + (uint64_t)(*s - '0');
        if (v > 0xFFFFFFFFULL) return -1;
        s++;
    }
    *out_val = (uint32_t)v;
    *out_next = s;
    return 0;
}

static void set_expected_1d(dsv41_tensor_plan_t *p, dsv41_dtype_t dt, uint64_t d0) {
    p->expected_dtype = dt;
    p->expected_ndim = 1;
    p->expected_shape[0] = d0;
    p->expected_shape[1] = 0;
    p->expected_shape[2] = 0;
    p->expected_shape[3] = 0;
    p->expected_bytes = d0 * (uint64_t)dsv41_dtype_elem_size(dt);
}

static void set_expected_2d(dsv41_tensor_plan_t *p, dsv41_dtype_t dt, uint64_t d0, uint64_t d1) {
    p->expected_dtype = dt;
    p->expected_ndim = 2;
    p->expected_shape[0] = d0;
    p->expected_shape[1] = d1;
    p->expected_shape[2] = 0;
    p->expected_shape[3] = 0;
    p->expected_bytes = d0 * d1 * (uint64_t)dsv41_dtype_elem_size(dt);
}

/* ----------------------------------------------------------------------------
 * Populate per-rank slices (ranks 0..3) from classified policy & shape
 * ---------------------------------------------------------------------------- */

static void compute_rank_slices(dsv41_tensor_plan_t *p, dsv41_parallel_mode_t mode) {
    memset(p->rank, 0, sizeof(p->rank));
    for (int r = 0; r < DSV41_TP4_SIZE; r++) {
        p->rank[r].local_expert_idx = -1;
    }

    if (p->policy == SHARD_SKIP_VISION || p->policy == SHARD_UNKNOWN) {
        return;
    }

    const uint64_t elem_sz = (uint64_t)dsv41_dtype_elem_size(p->expected_dtype);
    const uint64_t d0 = p->expected_shape[0];
    const uint64_t d1 = (p->expected_ndim >= 2) ? p->expected_shape[1] : 1ULL;

    if (p->policy == SHARD_REPLICATED) {
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            dsv41_rank_slice_t *rs = &p->rank[r];
            rs->present    = 1;
            rs->row_start  = 0;
            rs->row_count  = d0;
            rs->col_start  = 0;
            rs->col_count  = d1;
            rs->col_padded = d1;
            rs->src_bytes  = p->expected_bytes;
            rs->dst_bytes  = p->expected_bytes;
        }
        return;
    }

    if (p->policy == SHARD_COL) {
        /* Split dim 0 across 4 ranks (handles uneven Engram L14 rows via ceil-chunking) */
        const uint64_t chunk = (d0 + (uint64_t)DSV41_TP4_SIZE - 1ULL) / (uint64_t)DSV41_TP4_SIZE;
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            uint64_t start = (uint64_t)r * chunk;
            uint64_t end   = start + chunk;
            if (start > d0) start = d0;
            if (end > d0)   end = d0;
            uint64_t count = end - start;
            dsv41_rank_slice_t *rs = &p->rank[r];
            rs->present    = 1;
            rs->row_start  = start;
            rs->row_count  = count;
            rs->col_start  = 0;
            rs->col_count  = d1;
            rs->col_padded = d1;
            rs->src_bytes  = count * d1 * elem_sz;
            rs->dst_bytes  = rs->src_bytes;
        }
        return;
    }

    if (p->policy == SHARD_ROW) {
        /* Split dim 1 across 4 ranks (exact divisibility for wo_b & shared_experts.w2).
         * For TP4 shared_experts.w2 (K=2304 -> 576/rank), pad K from 576 -> 640
         * (weight 576->640 B/row, scale 18->20 B/row with neutral 127) for gfx1250 WMMA. */
        const uint64_t chunk = d1 / (uint64_t)DSV41_TP4_SIZE;
        uint64_t padded = chunk;
        if (p->kind == DSV41_TK_SHARED_W2) {
            padded = p->is_scale
                         ? (uint64_t)(DSV41_TP4_MOE_INTER_PAD128 / DSV41_FP8_BLOCK_K)
                         : (uint64_t)DSV41_TP4_MOE_INTER_PAD128;
        }
        for (int r = 0; r < DSV41_TP4_SIZE; r++) {
            dsv41_rank_slice_t *rs = &p->rank[r];
            rs->present    = 1;
            rs->row_start  = 0;
            rs->row_count  = d0;
            rs->col_start  = (uint64_t)r * chunk;
            rs->col_count  = chunk;
            rs->col_padded = padded;
            rs->src_bytes  = d0 * chunk * elem_sz;
            rs->dst_bytes  = d0 * padded * elem_sz;
        }
        return;
    }

    if (p->policy == SHARD_EXPERT_COL || p->policy == SHARD_EXPERT_ROW) {
        if (mode == DSV41_MODE_EP4_DPA) {
            /* EP4: whole experts assigned contiguously to owning rank */
            const int32_t n_exp = p->is_mtp ? DSV41_DSPARK_N_EXPERTS : DSV41_N_ROUTED_EXPERTS;
            const int32_t per_rank = n_exp / DSV41_EP4_SIZE;
            const int32_t owner = p->expert_idx / per_rank;
            const int32_t local_e = p->expert_idx % per_rank;
            if (owner >= 0 && owner < DSV41_EP4_SIZE) {
                dsv41_rank_slice_t *rs = &p->rank[owner];
                rs->present          = 1;
                rs->local_expert_idx = local_e;
                rs->row_start        = 0;
                rs->row_count        = d0;
                rs->col_start        = 0;
                rs->col_count        = d1;
                rs->col_padded       = d1; /* EP4 inter=2304=18*128: zero K-padding needed! */
                rs->src_bytes        = p->expected_bytes;
                rs->dst_bytes        = p->expected_bytes;
            }
            return;
        }

        /* TP4: split moe_inter_dim=2304 -> 576/rank across all 4 ranks on every expert */
        if (p->policy == SHARD_EXPERT_COL) {
            /* w1 / w3: split dim 0 (2304 -> 576/rank); K=5120 is already multiple of 128 */
            const uint64_t chunk = d0 / (uint64_t)DSV41_TP4_SIZE;
            for (int r = 0; r < DSV41_TP4_SIZE; r++) {
                dsv41_rank_slice_t *rs = &p->rank[r];
                rs->present          = 1;
                rs->local_expert_idx = p->expert_idx;
                rs->row_start        = (uint64_t)r * chunk;
                rs->row_count        = chunk;
                rs->col_start        = 0;
                rs->col_count        = d1;
                rs->col_padded       = d1;
                rs->src_bytes        = chunk * d1 * elem_sz;
                rs->dst_bytes        = rs->src_bytes;
            }
        } else {
            /* w2: split dim 1 (K=2304 -> 576/rank => 288 W bytes, 18 S bytes).
             * Pad K from 576 -> 640 (ceil(576/128)*128) for gfx1250 WMMA 16x16x128:
             *   weight: 288 -> 320 bytes/row
             *   scale:   18 ->  20 bytes/row */
            const uint64_t chunk = d1 / (uint64_t)DSV41_TP4_SIZE;
            const uint64_t padded = p->is_scale
                                        ? (uint64_t)(DSV41_TP4_MOE_INTER_PAD128 / DSV41_FP4_BLOCK_K)
                                        : (uint64_t)(DSV41_TP4_MOE_INTER_PAD128 / 2);
            for (int r = 0; r < DSV41_TP4_SIZE; r++) {
                dsv41_rank_slice_t *rs = &p->rank[r];
                rs->present          = 1;
                rs->local_expert_idx = p->expert_idx;
                rs->row_start        = 0;
                rs->row_count        = d0;
                rs->col_start        = (uint64_t)r * chunk;
                rs->col_count        = chunk;
                rs->col_padded       = padded;
                rs->src_bytes        = d0 * chunk * elem_sz;
                rs->dst_bytes        = d0 * padded * elem_sz;
            }
        }
    }
}

/* ----------------------------------------------------------------------------
 * Classify any DeepSeek-V4.1-Flash tensor name (100% of 96,085 entries)
 * ---------------------------------------------------------------------------- */

static dsv41_shard_policy_t tp_col_or_rep(dsv41_parallel_mode_t mode) {
    return (mode == DSV41_MODE_TP4) ? SHARD_COL : SHARD_REPLICATED;
}

static dsv41_shard_policy_t tp_row_or_rep(dsv41_parallel_mode_t mode) {
    return (mode == DSV41_MODE_TP4) ? SHARD_ROW : SHARD_REPLICATED;
}

static int classify_vision(const char *name, dsv41_tensor_plan_t *out) {
    out->policy   = SHARD_SKIP_VISION;
    out->mem_tier = MEM_NONE;

    if (strcmp(name, "image_start") == 0 ||
        strcmp(name, "image_end") == 0 ||
        strcmp(name, "image_newline") == 0) {
        out->kind = DSV41_TK_VISION_IMAGE_TOK;
        set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN);
        return 0;
    }

    if (strncmp(name, "aligner.", 8) == 0) {
        out->kind = DSV41_TK_VISION_ALIGNER;
        const char *sub = name + 8;
        if (strcmp(sub, "w1.weight") == 0) { set_expected_2d(out, DSV41_DTYPE_BF16, 5120, 9216); return 0; }
        if (strcmp(sub, "w1.bias") == 0)   { set_expected_1d(out, DSV41_DTYPE_BF16, 5120); return 0; }
        if (strcmp(sub, "w2.weight") == 0) { set_expected_2d(out, DSV41_DTYPE_BF16, 5120, 5120); return 0; }
        if (strcmp(sub, "w2.bias") == 0)   { set_expected_1d(out, DSV41_DTYPE_BF16, 5120); return 0; }
        return -1;
    }

    if (strncmp(name, "vision.", 7) == 0) {
        const char *sub = name + 7;
        if (strcmp(sub, "norm.weight") == 0) {
            out->kind = DSV41_TK_VISION_NORM;
            set_expected_1d(out, DSV41_DTYPE_BF16, 1024);
            return 0;
        }
        if (strcmp(sub, "patch_embed.proj.weight") == 0) {
            out->kind = DSV41_TK_VISION_PATCH;
            set_expected_2d(out, DSV41_DTYPE_BF16, 1024, 588);
            return 0;
        }
        if (strcmp(sub, "patch_embed.proj.bias") == 0) {
            out->kind = DSV41_TK_VISION_PATCH;
            set_expected_1d(out, DSV41_DTYPE_BF16, 1024);
            return 0;
        }
        if (strncmp(sub, "blocks.", 7) == 0) {
            uint32_t blk = 0;
            const char *rest = NULL;
            if (parse_u32_prefix(sub + 7, &blk, &rest) != 0 || blk >= 32 || *rest != '.') {
                return -1;
            }
            rest++;
            out->kind = DSV41_TK_VISION_BLOCK;
            if (strcmp(rest, "attn.wo.weight") == 0)   { set_expected_2d(out, DSV41_DTYPE_BF16, 1024, 1024); return 0; }
            if (strcmp(rest, "attn.wo.bias") == 0)     { set_expected_1d(out, DSV41_DTYPE_BF16, 1024); return 0; }
            if (strcmp(rest, "attn.wqkv.weight") == 0) { set_expected_2d(out, DSV41_DTYPE_BF16, 3072, 1024); return 0; }
            if (strcmp(rest, "attn.wqkv.bias") == 0)   { set_expected_1d(out, DSV41_DTYPE_BF16, 3072); return 0; }
            if (strcmp(rest, "mlp.w1.weight") == 0)    { set_expected_2d(out, DSV41_DTYPE_BF16, 5632, 1024); return 0; }
            if (strcmp(rest, "mlp.w2.weight") == 0)    { set_expected_2d(out, DSV41_DTYPE_BF16, 1024, 2816); return 0; }
            if (strcmp(rest, "norm1.weight") == 0)     { set_expected_1d(out, DSV41_DTYPE_BF16, 1024); return 0; }
            if (strcmp(rest, "norm2.weight") == 0)     { set_expected_1d(out, DSV41_DTYPE_BF16, 1024); return 0; }
        }
    }
    return -1;
}

static int classify_layer_body(const char           *rest,
                               int32_t               layer_idx,
                               uint8_t               is_mtp,
                               dsv41_parallel_mode_t mode,
                               dsv41_tensor_plan_t  *out) {
    out->layer_idx = is_mtp ? (DSV41_N_LAYER + layer_idx) : layer_idx;
    out->is_mtp    = is_mtp;
    out->mem_tier  = MEM_GPU_HBM;

    /* --- mHC weights (F32, replicated) --- */
    if (strcmp(rest, "hc_attn_fn") == 0)    { out->kind = DSV41_TK_HC_ATTN_FN;    out->policy = SHARD_REPLICATED; set_expected_2d(out, DSV41_DTYPE_F32, DSV41_HC_MIX_DIM, DSV41_HC_FN_IN); return 0; }
    if (strcmp(rest, "hc_attn_base") == 0)  { out->kind = DSV41_TK_HC_ATTN_BASE;  out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_F32, DSV41_HC_MIX_DIM); return 0; }
    if (strcmp(rest, "hc_attn_scale") == 0) { out->kind = DSV41_TK_HC_ATTN_SCALE; out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_F32, DSV41_HC_SCALE_DIM); return 0; }
    if (strcmp(rest, "hc_ffn_fn") == 0)     { out->kind = DSV41_TK_HC_FFN_FN;     out->policy = SHARD_REPLICATED; set_expected_2d(out, DSV41_DTYPE_F32, DSV41_HC_MIX_DIM, DSV41_HC_FN_IN); return 0; }
    if (strcmp(rest, "hc_ffn_base") == 0)   { out->kind = DSV41_TK_HC_FFN_BASE;   out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_F32, DSV41_HC_MIX_DIM); return 0; }
    if (strcmp(rest, "hc_ffn_scale") == 0)  { out->kind = DSV41_TK_HC_FFN_SCALE;  out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_F32, DSV41_HC_SCALE_DIM); return 0; }

    /* --- Norms (BF16, replicated) --- */
    if (strcmp(rest, "attn_norm.weight") == 0) { out->kind = DSV41_TK_ATTN_NORM; out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN); return 0; }
    if (strcmp(rest, "ffn_norm.weight") == 0)  { out->kind = DSV41_TK_FFN_NORM;  out->policy = SHARD_REPLICATED; set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN); return 0; }

    /* --- MTP-specific tensors (mtp.0 & mtp.2) --- */
    if (is_mtp) {
        if (layer_idx == 0) {
            if (strcmp(rest, "main_norm.weight") == 0) {
                out->kind = DSV41_TK_MTP_MAIN_NORM; out->policy = SHARD_REPLICATED;
                set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN); return 0;
            }
            if (strcmp(rest, "main_proj.weight") == 0) {
                out->kind = DSV41_TK_MTP_MAIN_PROJ; out->policy = SHARD_REPLICATED;
                set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_HIDDEN, DSV41_DSPARK_MAIN_PROJ_IN); return 0;
            }
            if (strcmp(rest, "main_proj.scale") == 0) {
                out->kind = DSV41_TK_MTP_MAIN_PROJ; out->policy = SHARD_REPLICATED; out->is_scale = 1;
                set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_HIDDEN / 32, DSV41_DSPARK_MAIN_PROJ_IN / 32); return 0;
            }
        }
        if (layer_idx == 2) {
            if (strcmp(rest, "norm.weight") == 0) {
                out->kind = DSV41_TK_MTP_NORM; out->policy = SHARD_REPLICATED;
                set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN); return 0;
            }
            if (strcmp(rest, "confidence_head.proj.weight") == 0) {
                out->kind = DSV41_TK_MTP_CONF_PROJ; out->policy = SHARD_REPLICATED;
                set_expected_2d(out, DSV41_DTYPE_BF16, 1, DSV41_DSPARK_CONF_IN); return 0;
            }
            if (strcmp(rest, "markov_head.embed.weight") == 0) {
                /* Replicated on all 4 ranks (including TP4: +49,643,520 B/rank) to
                 * eliminate 5 TP4 exchanges during DSpark Markov drafting. */
                out->kind = DSV41_TK_MTP_MARKOV_EMBED; out->policy = SHARD_REPLICATED;
                set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_VOCAB, DSV41_DSPARK_MARKOV_RANK); return 0;
            }
            if (strcmp(rest, "markov_head.head.weight") == 0) {
                /* Vocab-sharded on TP4 (32,320 rows/rank); replicated on EP4+DPA. */
                out->kind = DSV41_TK_MTP_MARKOV_HEAD; out->policy = tp_col_or_rep(mode);
                set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_VOCAB, DSV41_DSPARK_MARKOV_RANK); return 0;
            }
        }
    }

    /* --- Attention --- */
    if (strncmp(rest, "attn.", 5) == 0) {
        const char *a = rest + 5;
        if (strcmp(a, "q_norm.weight") == 0)  { out->kind = DSV41_TK_Q_NORM;    out->policy = SHARD_REPLICATED;    set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_Q_LORA_RANK); return 0; }
        if (strcmp(a, "kv_norm.weight") == 0) { out->kind = DSV41_TK_KV_NORM;   out->policy = SHARD_REPLICATED;    set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HEAD_DIM); return 0; }
        if (strcmp(a, "attn_sink") == 0)      { out->kind = DSV41_TK_ATTN_SINK; out->policy = tp_col_or_rep(mode); set_expected_1d(out, DSV41_DTYPE_F32, DSV41_N_HEAD); return 0; }

        if (strcmp(a, "wq_a.weight") == 0) { out->kind = DSV41_TK_WQ_A; out->policy = SHARD_REPLICATED;    set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_Q_LORA_RANK, DSV41_HIDDEN); return 0; }
        if (strcmp(a, "wq_a.scale") == 0)  { out->kind = DSV41_TK_WQ_A; out->policy = SHARD_REPLICATED;    out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_Q_LORA_RANK / 32, DSV41_HIDDEN / 32); return 0; }
        if (strcmp(a, "wq_b.weight") == 0) { out->kind = DSV41_TK_WQ_B; out->policy = tp_col_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_Q_B_OUT_DIM, DSV41_Q_LORA_RANK); return 0; }
        if (strcmp(a, "wq_b.scale") == 0)  { out->kind = DSV41_TK_WQ_B; out->policy = tp_col_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_Q_B_OUT_DIM / 32, DSV41_Q_LORA_RANK / 32); return 0; }
        if (strcmp(a, "wkv.weight") == 0)  { out->kind = DSV41_TK_WKV;  out->policy = SHARD_REPLICATED;    set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_HEAD_DIM, DSV41_HIDDEN); return 0; }
        if (strcmp(a, "wkv.scale") == 0)   { out->kind = DSV41_TK_WKV;  out->policy = SHARD_REPLICATED;    out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_HEAD_DIM / 32, DSV41_HIDDEN / 32); return 0; }
        if (strcmp(a, "wo_a.weight") == 0) { out->kind = DSV41_TK_WO_A; out->policy = tp_col_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_O_A_OUT_DIM, DSV41_O_GROUP_IN_DIM); return 0; }
        if (strcmp(a, "wo_a.scale") == 0)  { out->kind = DSV41_TK_WO_A; out->policy = tp_col_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_O_A_OUT_DIM / 32, DSV41_O_GROUP_IN_DIM / 32); return 0; }
        if (strcmp(a, "wo_b.weight") == 0) { out->kind = DSV41_TK_WO_B; out->policy = tp_row_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_HIDDEN, DSV41_O_A_OUT_DIM); return 0; }
        if (strcmp(a, "wo_b.scale") == 0)  { out->kind = DSV41_TK_WO_B; out->policy = tp_row_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_HIDDEN / 32, DSV41_O_A_OUT_DIM / 32); return 0; }

        /* Compressor (Type B owners only: L2, L8, L14, L20) */
        if (!is_mtp && strncmp(a, "compressor.", 11) == 0) {
            const char *c = a + 11;
            const uint64_t bit = 1ULL << (uint32_t)layer_idx;
            if ((bit & DSV41_MASK_KV_OWNER) == 0) return -1;
            out->policy = SHARD_REPLICATED;
            if (strcmp(c, "norm.weight") == 0)  { out->kind = DSV41_TK_COMP_NORM; set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HEAD_DIM); return 0; }
            if (strcmp(c, "wkv.weight") == 0)   { out->kind = DSV41_TK_COMP_WKV;  set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_HEAD_DIM, DSV41_HIDDEN); return 0; }
            if (strcmp(c, "wgate.weight") == 0 && (bit & DSV41_MASK_KV_OWNER_R2)) {
                out->kind = DSV41_TK_COMP_WGATE; set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_HEAD_DIM, DSV41_HIDDEN); return 0;
            }
            return -1;
        }

        /* Sparse Indexer (Type B+C: L2,8,14,20,24,28,32,36; replicated across ranks) */
        if (!is_mtp && strncmp(a, "indexer.", 8) == 0) {
            const char *ix = a + 8;
            const uint64_t bit = 1ULL << (uint32_t)layer_idx;
            if ((bit & DSV41_MASK_INDEX_SOURCE) == 0) return -1;
            out->policy = SHARD_REPLICATED;
            if (strcmp(ix, "wq_b.weight") == 0)         { out->kind = DSV41_TK_IDX_WQB;          set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_INDEX_WQB_OUT, DSV41_Q_LORA_RANK); return 0; }
            if (strcmp(ix, "wq_b.scale") == 0)          { out->kind = DSV41_TK_IDX_WQB;          out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_INDEX_WQB_OUT / 32, DSV41_Q_LORA_RANK / 32); return 0; }
            if (strcmp(ix, "weights_proj.weight") == 0) { out->kind = DSV41_TK_IDX_WEIGHTS_PROJ; set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_INDEX_N_HEADS, DSV41_HIDDEN); return 0; }
            if ((bit & DSV41_MASK_KV_OWNER) != 0) {
                if (strcmp(ix, "wk.weight") == 0)     { out->kind = DSV41_TK_IDX_WK;     set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_INDEX_HEAD_DIM, DSV41_HEAD_DIM); return 0; }
                if (strcmp(ix, "k_norm.weight") == 0) { out->kind = DSV41_TK_IDX_K_NORM; set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_INDEX_HEAD_DIM); return 0; }
            }
            return -1;
        }
        return -1;
    }

    /* --- Engram (L1 & L14 only) --- */
    if (!is_mtp && strncmp(rest, "engram.", 7) == 0) {
        const char *eg = rest + 7;
        const uint64_t bit = 1ULL << (uint32_t)layer_idx;
        if ((bit & DSV41_MASK_ENGRAM) == 0) return -1;
        const uint64_t n_emb = (layer_idx == DSV41_ENGRAM_LAYER_0)
                                   ? DSV41_ENGRAM_NUM_EMB_L1
                                   : DSV41_ENGRAM_NUM_EMB_L14;
        if (strcmp(eg, "embed.weight") == 0) {
            out->kind = DSV41_TK_ENGRAM_EMBED;
            out->policy = SHARD_COL;
            out->mem_tier = MEM_HOST_PINNED;
            set_expected_2d(out, DSV41_DTYPE_F8_E4M3, n_emb, DSV41_ENGRAM_HEAD_DIM);
            return 0;
        }
        if (strcmp(eg, "embed.scale") == 0) {
            out->kind = DSV41_TK_ENGRAM_EMBED;
            out->policy = SHARD_COL;
            out->mem_tier = MEM_HOST_PINNED;
            out->is_scale = 1;
            set_expected_2d(out, DSV41_DTYPE_F8_E8M0, n_emb, DSV41_ENGRAM_HEAD_DIM / 32);
            return 0;
        }
        if (strcmp(eg, "wkv.weight") == 0) {
            out->kind = DSV41_TK_ENGRAM_WKV; out->policy = SHARD_REPLICATED;
            set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_ENGRAM_WKV_OUT, DSV41_ENGRAM_WKV_IN);
            return 0;
        }
        if (strcmp(eg, "wkv.scale") == 0) {
            out->kind = DSV41_TK_ENGRAM_WKV; out->policy = SHARD_REPLICATED; out->is_scale = 1;
            set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_ENGRAM_WKV_OUT / 32, DSV41_ENGRAM_WKV_IN / 32);
            return 0;
        }
        if (strcmp(eg, "q_weight") == 0) {
            out->kind = DSV41_TK_ENGRAM_Q_WEIGHT; out->policy = SHARD_REPLICATED;
            set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_HC_MULT, DSV41_HIDDEN);
            return 0;
        }
        if (strcmp(eg, "k_weight") == 0) {
            out->kind = DSV41_TK_ENGRAM_K_WEIGHT; out->policy = SHARD_REPLICATED;
            set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_HC_MULT, DSV41_HIDDEN);
            return 0;
        }
        return -1;
    }

    /* --- FFN / MoE --- */
    if (strncmp(rest, "ffn.", 4) == 0) {
        const char *f = rest + 4;
        const uint64_t n_exp = is_mtp ? DSV41_DSPARK_N_EXPERTS : DSV41_N_ROUTED_EXPERTS;

        if (strcmp(f, "gate.weight") == 0) {
            out->kind = DSV41_TK_GATE_WEIGHT; out->policy = SHARD_REPLICATED;
            set_expected_2d(out, DSV41_DTYPE_BF16, n_exp, DSV41_HIDDEN);
            return 0;
        }
        if (strcmp(f, "gate.bias") == 0) {
            out->kind = DSV41_TK_GATE_BIAS; out->policy = SHARD_REPLICATED;
            set_expected_1d(out, DSV41_DTYPE_F32, n_exp);
            return 0;
        }
        if (strcmp(f, "gate.bias_vl") == 0) {
            out->kind = DSV41_TK_VISION_GATE_BIAS_VL;
            out->policy = SHARD_SKIP_VISION;
            out->mem_tier = MEM_NONE;
            set_expected_1d(out, DSV41_DTYPE_F32, n_exp);
            return 0;
        }

        if (strncmp(f, "shared_experts.", 15) == 0) {
            const char *se = f + 15;
            if (strcmp(se, "w1.weight") == 0) { out->kind = DSV41_TK_SHARED_W1; out->policy = tp_col_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_MOE_INTER, DSV41_HIDDEN); return 0; }
            if (strcmp(se, "w1.scale") == 0)  { out->kind = DSV41_TK_SHARED_W1; out->policy = tp_col_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_MOE_INTER / 32, DSV41_HIDDEN / 32); return 0; }
            if (strcmp(se, "w2.weight") == 0) { out->kind = DSV41_TK_SHARED_W2; out->policy = tp_row_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_HIDDEN, DSV41_MOE_INTER); return 0; }
            if (strcmp(se, "w2.scale") == 0)  { out->kind = DSV41_TK_SHARED_W2; out->policy = tp_row_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_HIDDEN / 32, DSV41_MOE_INTER / 32); return 0; }
            if (strcmp(se, "w3.weight") == 0) { out->kind = DSV41_TK_SHARED_W3; out->policy = tp_col_or_rep(mode); set_expected_2d(out, DSV41_DTYPE_F8_E4M3, DSV41_MOE_INTER, DSV41_HIDDEN); return 0; }
            if (strcmp(se, "w3.scale") == 0)  { out->kind = DSV41_TK_SHARED_W3; out->policy = tp_col_or_rep(mode); out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_MOE_INTER / 32, DSV41_HIDDEN / 32); return 0; }
            return -1;
        }

        if (strncmp(f, "experts.", 8) == 0) {
            uint32_t eidx = 0;
            const char *erest = NULL;
            if (parse_u32_prefix(f + 8, &eidx, &erest) != 0 || eidx >= n_exp || *erest != '.') {
                return -1;
            }
            erest++;
            out->expert_idx = (int32_t)eidx;
            if (strcmp(erest, "w1.weight") == 0) { out->kind = DSV41_TK_EXPERT_W1; out->policy = SHARD_EXPERT_COL; set_expected_2d(out, DSV41_DTYPE_I8, DSV41_MOE_INTER, DSV41_HIDDEN / 2); return 0; }
            if (strcmp(erest, "w1.scale") == 0)  { out->kind = DSV41_TK_EXPERT_W1; out->policy = SHARD_EXPERT_COL; out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_MOE_INTER, DSV41_HIDDEN / 32); return 0; }
            if (strcmp(erest, "w2.weight") == 0) { out->kind = DSV41_TK_EXPERT_W2; out->policy = SHARD_EXPERT_ROW; set_expected_2d(out, DSV41_DTYPE_I8, DSV41_HIDDEN, DSV41_MOE_INTER / 2); return 0; }
            if (strcmp(erest, "w2.scale") == 0)  { out->kind = DSV41_TK_EXPERT_W2; out->policy = SHARD_EXPERT_ROW; out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_HIDDEN, DSV41_MOE_INTER / 32); return 0; }
            if (strcmp(erest, "w3.weight") == 0) { out->kind = DSV41_TK_EXPERT_W3; out->policy = SHARD_EXPERT_COL; set_expected_2d(out, DSV41_DTYPE_I8, DSV41_MOE_INTER, DSV41_HIDDEN / 2); return 0; }
            if (strcmp(erest, "w3.scale") == 0)  { out->kind = DSV41_TK_EXPERT_W3; out->policy = SHARD_EXPERT_COL; out->is_scale = 1; set_expected_2d(out, DSV41_DTYPE_F8_E8M0, DSV41_MOE_INTER, DSV41_HIDDEN / 32); return 0; }
            return -1;
        }
    }

    return -1;
}

int dsv41_classify_tensor(const char *name, dsv41_parallel_mode_t mode, dsv41_tensor_plan_t *out) {
    if (!name || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->layer_idx  = -1;
    out->expert_idx = -1;
    out->kind       = DSV41_TK_UNKNOWN;
    out->policy     = SHARD_UNKNOWN;
    out->mem_tier   = MEM_NONE;

    int rc = -1;

    if (strcmp(name, "embed.weight") == 0) {
        out->kind = DSV41_TK_EMBED;
        out->policy = tp_col_or_rep(mode);
        out->mem_tier = MEM_GPU_HBM;
        set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_VOCAB, DSV41_HIDDEN);
        rc = 0;
    } else if (strcmp(name, "head.weight") == 0) {
        out->kind = DSV41_TK_HEAD;
        out->policy = tp_col_or_rep(mode);
        out->mem_tier = MEM_GPU_HBM;
        set_expected_2d(out, DSV41_DTYPE_BF16, DSV41_VOCAB, DSV41_HIDDEN);
        rc = 0;
    } else if (strcmp(name, "norm.weight") == 0) {
        out->kind = DSV41_TK_FINAL_NORM;
        out->policy = SHARD_REPLICATED;
        out->mem_tier = MEM_GPU_HBM;
        set_expected_1d(out, DSV41_DTYPE_BF16, DSV41_HIDDEN);
        rc = 0;
    } else if (strncmp(name, "layers.", 7) == 0) {
        uint32_t lidx = 0;
        const char *rest = NULL;
        if (parse_u32_prefix(name + 7, &lidx, &rest) == 0 && lidx < DSV41_N_LAYER && *rest == '.') {
            rc = classify_layer_body(rest + 1, (int32_t)lidx, 0, mode, out);
        }
    } else if (strncmp(name, "mtp.", 4) == 0) {
        uint32_t midx = 0;
        const char *rest = NULL;
        if (parse_u32_prefix(name + 4, &midx, &rest) == 0 && midx < DSV41_N_MTP_LAYER && *rest == '.') {
            rc = classify_layer_body(rest + 1, (int32_t)midx, 1, mode, out);
        }
    } else if (strncmp(name, "vision.", 7) == 0 ||
               strncmp(name, "aligner.", 8) == 0 ||
               strncmp(name, "image_", 6) == 0) {
        rc = classify_vision(name, out);
    }

    if (rc == 0) {
        compute_rank_slices(out, mode);
    }
    return rc;
}

/* ----------------------------------------------------------------------------
 * Minimal, strict C99 JSON scanner (handles index.json & safetensors headers)
 * ---------------------------------------------------------------------------- */

typedef struct json_cursor {
    const char *p;
    const char *end;
} json_cursor_t;

static void j_skip_ws(json_cursor_t *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            c->p++;
        } else {
            break;
        }
    }
}

static int j_parse_string(json_cursor_t *c, const char **out_s, size_t *out_len) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return -1;
    c->p++;
    const char *start = c->p;
    while (c->p < c->end) {
        char ch = *c->p;
        if (ch == '"') {
            *out_s = start;
            *out_len = (size_t)(c->p - start);
            c->p++;
            return 0;
        }
        if (ch == '\\') {
            c->p += 2;
            continue;
        }
        c->p++;
    }
    return -1;
}

static int j_parse_u64(json_cursor_t *c, uint64_t *out_val) {
    j_skip_ws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return -1;
    uint64_t v = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return -1;
        v = v * 10ULL + d;
        c->p++;
    }
    *out_val = v;
    return 0;
}

static int j_skip_value(json_cursor_t *c);

static int j_skip_object(json_cursor_t *c) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '{') return -1;
    c->p++;
    j_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
    for (;;) {
        const char *k; size_t kl;
        if (j_parse_string(c, &k, &kl) != 0) return -1;
        j_skip_ws(c);
        if (c->p >= c->end || *c->p != ':') return -1;
        c->p++;
        if (j_skip_value(c) != 0) return -1;
        j_skip_ws(c);
        if (c->p >= c->end) return -1;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; return 0; }
        return -1;
    }
}

static int j_skip_array(json_cursor_t *c) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '[') return -1;
    c->p++;
    j_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 0; }
    for (;;) {
        if (j_skip_value(c) != 0) return -1;
        j_skip_ws(c);
        if (c->p >= c->end) return -1;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; return 0; }
        return -1;
    }
}

static int j_skip_value(json_cursor_t *c) {
    j_skip_ws(c);
    if (c->p >= c->end) return -1;
    char ch = *c->p;
    if (ch == '"') {
        const char *s; size_t l;
        return j_parse_string(c, &s, &l);
    }
    if (ch == '{') return j_skip_object(c);
    if (ch == '[') return j_skip_array(c);
    /* number / true / false / null */
    while (c->p < c->end) {
        char x = *c->p;
        if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\t' || x == '\r' || x == '\n') break;
        c->p++;
    }
    return 0;
}

static char *arena_strdup(dsv41_index_t *idx, const char *s, size_t len) {
    if (idx->str_arena_used + len + 1 > idx->str_arena_cap) {
        /* Pre-sized generously on load; fail safely if overflow */
        return NULL;
    }
    char *dst = idx->str_arena + idx->str_arena_used;
    memcpy(dst, s, len);
    dst[len] = '\0';
    idx->str_arena_used += len + 1;
    return dst;
}

/* ----------------------------------------------------------------------------
 * Index loader: parses model.safetensors.index.json & builds 4-rank plan
 * ---------------------------------------------------------------------------- */

static void accumulate_summary(dsv41_index_t *idx, const dsv41_tensor_plan_t *tp) {
    dsv41_plan_summary_t *s = &idx->summary;
    s->total_tensors++;
    if (tp->policy == SHARD_UNKNOWN) {
        s->unknown_tensors++;
        return;
    }
    s->sum_expected_bytes += tp->expected_bytes;
    s->count_by_policy[tp->policy]++;
    s->bytes_by_policy[tp->policy] += tp->expected_bytes;

    if (tp->policy == SHARD_SKIP_VISION) {
        s->vision_skip_count++;
        s->vision_skip_bytes += tp->expected_bytes;
    }
    if (tp->kind == DSV41_TK_ENGRAM_EMBED) {
        s->engram_table_count++;
        s->engram_table_bytes += tp->expected_bytes;
    }
    if (!tp->is_mtp && (tp->policy == SHARD_EXPERT_COL || tp->policy == SHARD_EXPERT_ROW)) {
        s->backbone_routed_count++;
        s->backbone_routed_bytes += tp->expected_bytes;
    }
    if (tp->is_mtp && tp->policy != SHARD_SKIP_VISION) {
        s->dspark_count++;
        s->dspark_total_bytes += tp->expected_bytes;
        if (tp->policy == SHARD_EXPERT_COL || tp->policy == SHARD_EXPERT_ROW) {
            s->dspark_routed_count++;
            s->dspark_routed_bytes += tp->expected_bytes;
        }
    }

    for (int r = 0; r < DSV41_TP4_SIZE; r++) {
        if (!tp->rank[r].present) continue;
        s->rank_tensor_count[r]++;
        if (tp->mem_tier == MEM_GPU_HBM) {
            s->rank_hbm_src_bytes[r] += tp->rank[r].src_bytes;
            s->rank_hbm_dst_bytes[r] += tp->rank[r].dst_bytes;
            if (tp->is_mtp) {
                s->rank_hbm_dspark_src_bytes[r] += tp->rank[r].src_bytes;
                s->rank_hbm_dspark_dst_bytes[r] += tp->rank[r].dst_bytes;
            }
        } else if (tp->mem_tier == MEM_HOST_PINNED) {
            s->rank_host_engram_bytes[r] += tp->rank[r].dst_bytes;
        }
    }
}

int dsv41_load_index(const char *index_path, dsv41_parallel_mode_t mode, dsv41_index_t *out) {
    if (!index_path || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    out->mode = mode;

    FILE *fp = fopen(index_path, "rb");
    if (!fp) return -ENOENT;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz_l = ftell(fp);
    if (fsz_l <= 0) { fclose(fp); return -EIO; }
    size_t fsz = (size_t)fsz_l;
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -EIO; }

    char *buf = (char *)malloc(fsz + 1);
    if (!buf) { fclose(fp); return -ENOMEM; }
    if (fread(buf, 1, fsz, fp) != fsz) { free(buf); fclose(fp); return -EIO; }
    buf[fsz] = '\0';
    fclose(fp);

    /* Allocate generous string arena (file size is 7.4 MB; raw strings are smaller)
     * and initial tensor array (100k slots). */
    out->str_arena_cap = fsz + 65536;
    out->str_arena = (char *)malloc(out->str_arena_cap);
    out->cap_tensors = 100000;
    out->tensors = (dsv41_tensor_plan_t *)calloc(out->cap_tensors, sizeof(dsv41_tensor_plan_t));

    /* Open-addressing hash table for duplicate detection (262144 slots > 2x 96085) */
    const size_t ht_cap = 262144;
    const size_t ht_mask = ht_cap - 1;
    int32_t *ht = (int32_t *)malloc(ht_cap * sizeof(int32_t));
    if (!out->str_arena || !out->tensors || !ht) {
        free(ht);
        free(buf);
        dsv41_free_index(out);
        return -ENOMEM;
    }
    memset(ht, 0xFF, ht_cap * sizeof(int32_t)); /* -1 = empty */

    json_cursor_t c = { buf, buf + fsz };
    j_skip_ws(&c);
    if (c.p >= c.end || *c.p != '{') {
        free(ht); free(buf); dsv41_free_index(out); return -EINVAL;
    }
    c.p++;

    int found_weight_map = 0;
    int parse_err = 0;

    j_skip_ws(&c);
    while (c.p < c.end && *c.p != '}') {
        const char *key = NULL;
        size_t klen = 0;
        if (j_parse_string(&c, &key, &klen) != 0) { parse_err = -EINVAL; break; }
        j_skip_ws(&c);
        if (c.p >= c.end || *c.p != ':') { parse_err = -EINVAL; break; }
        c.p++;
        j_skip_ws(&c);

        if (klen == 8 && memcmp(key, "metadata", 8) == 0) {
            if (c.p >= c.end || *c.p != '{') { parse_err = -EINVAL; break; }
            c.p++;
            j_skip_ws(&c);
            while (c.p < c.end && *c.p != '}') {
                const char *mk; size_t mkl;
                if (j_parse_string(&c, &mk, &mkl) != 0) { parse_err = -EINVAL; break; }
                j_skip_ws(&c);
                if (c.p >= c.end || *c.p != ':') { parse_err = -EINVAL; break; }
                c.p++;
                if (mkl == 10 && memcmp(mk, "total_size", 10) == 0) {
                    if (j_parse_u64(&c, &out->summary.metadata_total_size) != 0) {
                        parse_err = -EINVAL; break;
                    }
                } else {
                    if (j_skip_value(&c) != 0) { parse_err = -EINVAL; break; }
                }
                j_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
            }
            if (parse_err || c.p >= c.end || *c.p != '}') { parse_err = -EINVAL; break; }
            c.p++;
        } else if (klen == 10 && memcmp(key, "weight_map", 10) == 0) {
            found_weight_map = 1;
            if (c.p >= c.end || *c.p != '{') { parse_err = -EINVAL; break; }
            c.p++;
            j_skip_ws(&c);
            while (c.p < c.end && *c.p != '}') {
                const char *tname, *sname;
                size_t tlen, slen;
                if (j_parse_string(&c, &tname, &tlen) != 0) { parse_err = -EINVAL; break; }
                j_skip_ws(&c);
                if (c.p >= c.end || *c.p != ':') { parse_err = -EINVAL; break; }
                c.p++;
                if (j_parse_string(&c, &sname, &slen) != 0) { parse_err = -EINVAL; break; }

                if (out->num_tensors >= out->cap_tensors) {
                    size_t new_cap = out->cap_tensors * 2;
                    dsv41_tensor_plan_t *nt = (dsv41_tensor_plan_t *)realloc(
                        out->tensors, new_cap * sizeof(dsv41_tensor_plan_t));
                    if (!nt) { parse_err = -ENOMEM; break; }
                    out->tensors = nt;
                    out->cap_tensors = new_cap;
                }

                char *name_copy  = arena_strdup(out, tname, tlen);
                char *shard_copy = arena_strdup(out, sname, slen);
                if (!name_copy || !shard_copy) { parse_err = -ENOMEM; break; }

                /* Duplicate check via FNV-1a open-addressing table */
                uint64_t h = fnv1a_hash(name_copy);
                size_t slot = (size_t)(h & ht_mask);
                bool is_dup = false;
                while (ht[slot] != -1) {
                    if (strcmp(out->tensors[ht[slot]].name, name_copy) == 0) {
                        is_dup = true;
                        break;
                    }
                    slot = (slot + 1) & ht_mask;
                }
                if (is_dup) {
                    out->summary.duplicate_tensors++;
                } else {
                    ht[slot] = (int32_t)out->num_tensors;
                }

                dsv41_tensor_plan_t *tp = &out->tensors[out->num_tensors++];
                dsv41_classify_tensor(name_copy, mode, tp);
                tp->name = name_copy;
                tp->shard_file = shard_copy;
                accumulate_summary(out, tp);

                j_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
            }
            if (parse_err || c.p >= c.end || *c.p != '}') { parse_err = -EINVAL; break; }
            c.p++;
        } else {
            if (j_skip_value(&c) != 0) { parse_err = -EINVAL; break; }
        }

        j_skip_ws(&c);
        if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
    }

    free(ht);
    free(buf);
    if (parse_err || !found_weight_map) {
        dsv41_free_index(out);
        return parse_err ? parse_err : -EINVAL;
    }
    return 0;
}

void dsv41_free_index(dsv41_index_t *idx) {
    if (!idx) return;
    free(idx->tensors);
    free(idx->str_arena);
    memset(idx, 0, sizeof(*idx));
}

/* ----------------------------------------------------------------------------
 * Zero-body safetensors JSON header parser
 * ---------------------------------------------------------------------------- */

static const char *path_basename(const char *p) {
    if (!p) return "";
    const char *last = p;
    for (const char *q = p; *q; q++) {
        if (*q == '/' || *q == '\\') last = q + 1;
    }
    return last;
}

static void clear_tensor_hdr_state(dsv41_tensor_plan_t *tp) {
    tp->header_verified = 0;
    tp->hdr_dtype       = DSV41_DTYPE_UNKNOWN;
    tp->hdr_ndim        = 0;
    memset(tp->hdr_shape, 0, sizeof(tp->hdr_shape));
    tp->hdr_data_offset = 0;
    tp->hdr_data_end    = 0;
    tp->hdr_bytes       = 0;
}

int dsv41_parse_safetensors_header(const char *shard_path, dsv41_st_hdr_t *out_hdr) {
    if (!shard_path || !out_hdr) return -EINVAL;
    memset(out_hdr, 0, sizeof(*out_hdr));

    errno = 0;
    FILE *fp = fopen(shard_path, "rb");
    if (!fp) return (errno == ENOENT) ? -ENOENT : -EIO;

    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz_l = ftell(fp);
    if (fsz_l < 8L) { fclose(fp); return -EINVAL; }
    uint64_t file_size = (uint64_t)fsz_l;
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -EIO; }

    uint8_t len_le[8];
    if (fread(len_le, 1, 8, fp) != 8) { fclose(fp); return -EIO; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)len_le[i]) << (8 * i);
    if (hlen == 0 || hlen > (128ULL * 1024ULL * 1024ULL) || hlen > (file_size - 8ULL)) {
        fclose(fp);
        return -EINVAL;
    }

    char *hbuf = (char *)malloc((size_t)hlen + 1);
    if (!hbuf) { fclose(fp); return -ENOMEM; }
    if (fread(hbuf, 1, (size_t)hlen, fp) != (size_t)hlen) { free(hbuf); fclose(fp); return -EIO; }
    hbuf[hlen] = '\0';
    fclose(fp);

    out_hdr->header_len = hlen;
    out_hdr->data_section_offset = 8ULL + hlen;
    out_hdr->file_size = file_size;

    size_t cap = 4096;
    out_hdr->entries = (dsv41_st_hdr_entry_t *)malloc(cap * sizeof(dsv41_st_hdr_entry_t));
    if (!out_hdr->entries) { free(hbuf); return -ENOMEM; }

    json_cursor_t c = { hbuf, hbuf + hlen };
    j_skip_ws(&c);
    if (c.p >= c.end || *c.p != '{') {
        free(hbuf); dsv41_free_safetensors_header(out_hdr); return -EINVAL;
    }
    c.p++;

    int err = 0;
    j_skip_ws(&c);
    while (c.p < c.end && *c.p != '}') {
        const char *tname; size_t tlen;
        if (j_parse_string(&c, &tname, &tlen) != 0) { err = -EINVAL; break; }
        j_skip_ws(&c);
        if (c.p >= c.end || *c.p != ':') { err = -EINVAL; break; }
        c.p++;

        if (tlen == 12 && memcmp(tname, "__metadata__", 12) == 0) {
            if (j_skip_value(&c) != 0) { err = -EINVAL; break; }
        } else {
            j_skip_ws(&c);
            if (c.p >= c.end || *c.p != '{') { err = -EINVAL; break; }
            c.p++;

            if (out_hdr->num_entries >= cap) {
                cap *= 2;
                dsv41_st_hdr_entry_t *ne = (dsv41_st_hdr_entry_t *)realloc(
                    out_hdr->entries, cap * sizeof(dsv41_st_hdr_entry_t));
                if (!ne) { err = -ENOMEM; break; }
                out_hdr->entries = ne;
            }
            dsv41_st_hdr_entry_t *e = &out_hdr->entries[out_hdr->num_entries++];
            memset(e, 0, sizeof(*e));
            if (tlen >= sizeof(e->name)) {
                e->name_truncated = 1;
            }
            size_t copy_len = (tlen < sizeof(e->name) - 1) ? tlen : (sizeof(e->name) - 1);
            memcpy(e->name, tname, copy_len);
            e->name[copy_len] = '\0';

            j_skip_ws(&c);
            while (c.p < c.end && *c.p != '}') {
                const char *fk; size_t fkl;
                if (j_parse_string(&c, &fk, &fkl) != 0) { err = -EINVAL; break; }
                j_skip_ws(&c);
                if (c.p >= c.end || *c.p != ':') { err = -EINVAL; break; }
                c.p++;
                j_skip_ws(&c);

                if (fkl == 5 && memcmp(fk, "dtype", 5) == 0) {
                    const char *dt; size_t dtl;
                    if (j_parse_string(&c, &dt, &dtl) != 0) { err = -EINVAL; break; }
                    e->dtype = parse_dtype_str(dt, dtl);
                    e->has_dtype = 1;
                } else if (fkl == 5 && memcmp(fk, "shape", 5) == 0) {
                    if (c.p >= c.end || *c.p != '[') { err = -EINVAL; break; }
                    c.p++;
                    j_skip_ws(&c);
                    e->ndim = 0;
                    while (c.p < c.end && *c.p != ']') {
                        uint64_t dim = 0;
                        if (j_parse_u64(&c, &dim) != 0) { err = -EINVAL; break; }
                        if (e->ndim < 4) e->shape[e->ndim] = dim;
                        e->ndim++;
                        j_skip_ws(&c);
                        if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
                    }
                    if (err || c.p >= c.end || *c.p != ']') { err = -EINVAL; break; }
                    c.p++;
                    e->has_shape = 1;
                } else if (fkl == 12 && memcmp(fk, "data_offsets", 12) == 0) {
                    if (c.p >= c.end || *c.p != '[') { err = -EINVAL; break; }
                    c.p++;
                    if (j_parse_u64(&c, &e->off_start) != 0) { err = -EINVAL; break; }
                    j_skip_ws(&c);
                    if (c.p >= c.end || *c.p != ',') { err = -EINVAL; break; }
                    c.p++;
                    if (j_parse_u64(&c, &e->off_end) != 0) { err = -EINVAL; break; }
                    j_skip_ws(&c);
                    if (c.p >= c.end || *c.p != ']') { err = -EINVAL; break; }
                    c.p++;
                    e->has_offsets = 1;
                } else {
                    if (j_skip_value(&c) != 0) { err = -EINVAL; break; }
                }

                j_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
            }
            if (err || c.p >= c.end || *c.p != '}') { err = -EINVAL; break; }
            c.p++;
        }

        j_skip_ws(&c);
        if (c.p < c.end && *c.p == ',') { c.p++; j_skip_ws(&c); }
    }

    if (!err && (c.p >= c.end || *c.p != '}')) {
        err = -EINVAL;
    }

    free(hbuf);
    if (err) {
        dsv41_free_safetensors_header(out_hdr);
        return err;
    }
    return 0;
}

void dsv41_free_safetensors_header(dsv41_st_hdr_t *hdr) {
    if (!hdr) return;
    free(hdr->entries);
    memset(hdr, 0, sizeof(*hdr));
}

/* ----------------------------------------------------------------------------
 * Verify available real safetensors headers against the shard plan
 * ---------------------------------------------------------------------------- */

int dsv41_verify_shard_headers_ex(dsv41_index_t        *plan,
                                  const char           *model_dir,
                                  dsv41_verify_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!plan || !model_dir) return -EINVAL;

    /* Always reset per-tensor verified/offset/dtype/shape state at the start of every pass
     * so stale header_verified=1 flags from an earlier scan can NEVER survive. */
    for (size_t i = 0; i < plan->num_tensors; i++) {
        clear_tensor_hdr_state(&plan->tensors[i]);
    }

    if (plan->num_tensors == 0) {
        return 0;
    }

    /* Size open-addressing hash table dynamically (load factor <= 0.5) */
    size_t ht_cap = 256;
    while (ht_cap < (plan->num_tensors * 2 + 16)) {
        if (ht_cap > (SIZE_MAX / 2)) return -ENOMEM;
        ht_cap *= 2;
    }
    const size_t ht_mask = ht_cap - 1;

    int32_t  *ht               = (int32_t *)malloc(ht_cap * sizeof(int32_t));
    uint32_t *seen_total       = (uint32_t *)calloc(plan->num_tensors, sizeof(uint32_t));
    uint8_t  *seen_in_assigned = (uint8_t *)calloc(plan->num_tensors, sizeof(uint8_t));
    int32_t  *tensor_shard_idx = (int32_t *)malloc(plan->num_tensors * sizeof(int32_t));
    size_t    shards_cap       = 64;
    char    **shards           = (char **)malloc(shards_cap * sizeof(char *));
    if (!ht || !seen_total || !seen_in_assigned || !tensor_shard_idx || !shards) {
        free(ht);
        free(seen_total);
        free(seen_in_assigned);
        free(tensor_shard_idx);
        free(shards);
        return -ENOMEM;
    }
    memset(ht, 0xFF, ht_cap * sizeof(int32_t));

    dsv41_verify_stats_t st;
    memset(&st, 0, sizeof(st));

    /* Populate name -> plan index hash table & collect unique shard filenames */
    size_t n_shards = 0;
    int alloc_err = 0;
    for (size_t i = 0; i < plan->num_tensors; i++) {
        dsv41_tensor_plan_t *tp = &plan->tensors[i];
        tensor_shard_idx[i] = -1;

        if (!tp->name || tp->name[0] == '\0') {
            st.schema_mismatches++;
            st.mismatches++;
            continue;
        }

        size_t slot = (size_t)(fnv1a_hash(tp->name) & ht_mask);
        bool index_dup = false;
        while (ht[slot] != -1) {
            if (strcmp(plan->tensors[ht[slot]].name, tp->name) == 0) {
                index_dup = true;
                break;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (index_dup) {
            st.duplicate_tensors++;
            st.mismatches++;
        } else {
            ht[slot] = (int32_t)i;
        }

        if (!tp->shard_file || tp->shard_file[0] == '\0') {
            st.wrong_shard_tensors++;
            st.mismatches++;
            continue;
        }

        int32_t sidx = -1;
        for (size_t s = 0; s < n_shards; s++) {
            if (strcmp(shards[s], tp->shard_file) == 0) {
                sidx = (int32_t)s;
                break;
            }
        }
        if (sidx < 0) {
            if (n_shards >= shards_cap) {
                size_t new_cap = shards_cap * 2;
                char **ns = (char **)realloc(shards, new_cap * sizeof(char *));
                if (!ns) { alloc_err = -ENOMEM; break; }
                shards = ns;
                shards_cap = new_cap;
            }
            sidx = (int32_t)n_shards;
            shards[n_shards++] = tp->shard_file;
        }
        tensor_shard_idx[i] = sidx;
    }

    uint8_t *shard_present = NULL;
    if (!alloc_err && n_shards > 0) {
        shard_present = (uint8_t *)calloc(n_shards, sizeof(uint8_t));
        if (!shard_present) alloc_err = -ENOMEM;
    }
    if (alloc_err) {
        free(shard_present);
        free(shards);
        free(tensor_shard_idx);
        free(seen_in_assigned);
        free(seen_total);
        free(ht);
        return alloc_err;
    }

    st.shards_total = (uint32_t)n_shards;

    for (size_t s = 0; s < n_shards; s++) {
        char path[2048];
        int plen = snprintf(path, sizeof(path), "%s/%s", model_dir, shards[s]);
        if (plen < 0 || (size_t)plen >= sizeof(path)) {
            st.shards_corrupt++;
            st.mismatches++;
            continue;
        }

        dsv41_st_hdr_t hdr;
        int rc = dsv41_parse_safetensors_header(path, &hdr);
        if (rc == -ENOENT) {
            /* Partial-download mode: absent shard skipped cleanly */
            st.shards_missing++;
            continue;
        }
        if (rc != 0) {
            st.shards_corrupt++;
            st.mismatches++;
            continue;
        }

        shard_present[s] = 1;
        st.shards_present++;

        const uint64_t data_section_size = hdr.file_size - hdr.data_section_offset;
        const char *cur_shard_base = path_basename(path);

        for (size_t j = 0; j < hdr.num_entries; j++) {
            const dsv41_st_hdr_entry_t *e = &hdr.entries[j];
            if (e->name_truncated) {
                st.extra_tensors++;
                st.mismatches++;
                continue;
            }

            size_t slot = (size_t)(fnv1a_hash(e->name) & ht_mask);
            int32_t idx = -1;
            while (ht[slot] != -1) {
                if (strcmp(plan->tensors[ht[slot]].name, e->name) == 0) {
                    idx = ht[slot];
                    break;
                }
                slot = (slot + 1) & ht_mask;
            }
            if (idx < 0) {
                /* Unexpected / extra tensor present in shard header but not in index */
                st.extra_tensors++;
                st.mismatches++;
                continue;
            }

            dsv41_tensor_plan_t *tp = &plan->tensors[idx];
            seen_total[idx]++;
            bool is_dup = (seen_total[idx] > 1U);

            const char *exp_shard_base = path_basename(tp->shard_file);
            bool shard_match = (tensor_shard_idx[idx] == (int32_t)s) &&
                               (strcmp(exp_shard_base, cur_shard_base) == 0);
            if (shard_match) {
                seen_in_assigned[idx] = 1;
            }

            if (is_dup) {
                st.duplicate_tensors++;
                st.mismatches++;
                clear_tensor_hdr_state(tp);
            }
            if (!shard_match) {
                st.wrong_shard_tensors++;
                st.mismatches++;
                clear_tensor_hdr_state(tp);
            }
            if (is_dup || !shard_match) {
                continue;
            }

            /* Validate dtype, shape, byte length, and data_offsets bounds BEFORE setting header_verified */
            bool ok = e->has_dtype && e->has_shape && e->has_offsets &&
                      (e->off_start <= e->off_end) &&
                      (e->off_end <= data_section_size) &&
                      (e->dtype == tp->expected_dtype) &&
                      (e->ndim == tp->expected_ndim) &&
                      ((e->off_end - e->off_start) == tp->expected_bytes);
            for (uint32_t d = 0; ok && d < tp->expected_ndim; d++) {
                if (e->shape[d] != tp->expected_shape[d]) ok = false;
            }

            if (!ok) {
                st.schema_mismatches++;
                st.mismatches++;
                clear_tensor_hdr_state(tp);
            } else {
                tp->hdr_dtype       = e->dtype;
                tp->hdr_ndim        = e->ndim;
                memcpy(tp->hdr_shape, e->shape, sizeof(tp->hdr_shape));
                tp->hdr_data_offset = e->off_start;
                tp->hdr_data_end    = e->off_end;
                tp->hdr_bytes       = e->off_end - e->off_start;
                tp->header_verified = 1;
            }
        }
        dsv41_free_safetensors_header(&hdr);
    }

    /* Require EVERY tensor assigned to a PRESENT shard to appear in that shard's header,
     * and compute verified_tensors strictly from tensors that passed all checks. */
    for (size_t i = 0; i < plan->num_tensors; i++) {
        dsv41_tensor_plan_t *tp = &plan->tensors[i];
        int32_t sidx = tensor_shard_idx[i];
        if (sidx >= 0 && shard_present[sidx] && !seen_in_assigned[i]) {
            st.missing_in_present_shards++;
            st.mismatches++;
            clear_tensor_hdr_state(tp);
        }
        if (tp->header_verified) {
            st.verified_tensors++;
        }
    }

    free(shard_present);
    free(shards);
    free(tensor_shard_idx);
    free(seen_in_assigned);
    free(seen_total);
    free(ht);

    if (out_stats) *out_stats = st;
    return (st.mismatches == 0) ? 0 : -1;
}

int dsv41_verify_shard_headers(dsv41_index_t *plan,
                               const char    *model_dir,
                               uint32_t      *out_shards_found,
                               uint64_t      *out_tensors_verified,
                               uint64_t      *out_mismatches) {
    if (out_shards_found)     *out_shards_found = 0;
    if (out_tensors_verified) *out_tensors_verified = 0;
    if (out_mismatches)       *out_mismatches = 0;

    dsv41_verify_stats_t st;
    int rc = dsv41_verify_shard_headers_ex(plan, model_dir, &st);
    if (out_shards_found)     *out_shards_found = st.shards_present;
    if (out_tensors_verified) *out_tensors_verified = st.verified_tensors;
    if (out_mismatches)       *out_mismatches = st.mismatches;
    return rc;
}

/* ----------------------------------------------------------------------------
 * MXFP4 Expert Repacker & Exact Inverse Unpacker
 *
 * Verified against Muse Spark (safetensors_muse.asm + k_cb_moe_* + k_gemm_mxfp4_wmma)
 * and DeepSeek-V4.1-Flash (ref/inference/convert.py + real shard headers):
 *
 *  1. Packed FP4 weights:
 *       DeepSeek-V4.1-Flash safetensors stores [N_full, K_full/2] I8 (bit-identical
 *       to OCP MXFP4 U8: low nibble = even K element, high nibble = odd K element,
 *       E2M1 sign-magnitude).
 *       Muse Spark VRAM stores contiguous row-major [N_out, K_pad/2] U8 in the
 *       EXACT same nibble order (loaded directly via TDM into LDS for
 *       v_wmma_scale_f32_16x16x128_f8f6f4).
 *       For TP4 w2 (K_local = 576 -> not divisible by WMMA K=128), we zero-pad
 *       K to K_pad = 640 (bytes [288..319] = 0x00 -> E2M1 +0.0).
 *
 *  2. UE8M0 block scales (group_size = 32 along K):
 *       Source stores [N_full, K_full/32] F8_E8M0.
 *       Padded K blocks [k_len/32 .. k_pad/32) receive UE8M0 = 127 (2^0 = 1.0f),
 *       which is finite and non-NaN (0xFF is NaN in UE8M0).
 *       - DSV41_MXFP4_SCALE_RAW: preserves [blk0, blk1, blk2, blk3] (exact
 *         Muse Spark VRAM layout; kernels apply V_PERM_B32(..., 0x03010200)).
 *       - DSV41_MXFP4_SCALE_WMMA_PRESWAP: pre-swaps byte 1 <-> byte 2 per 4-byte
 *         K=128 group -> [blk0, blk2, blk1, blk3] directly in gfx1250 WMMA order.
 * ---------------------------------------------------------------------------- */

int dsv41_repack_mxfp4_expert(const uint8_t             *w_src,
                              const uint8_t             *s_src,
                              uint32_t                   n_full,
                              uint32_t                   k_full,
                              uint32_t                   n_off,
                              uint32_t                   n_len,
                              uint32_t                   k_off,
                              uint32_t                   k_len,
                              uint32_t                   k_pad,
                              dsv41_mxfp4_scale_layout_t scale_layout,
                              uint8_t                   *w_dst,
                              uint8_t                   *s_dst) {
    if (!w_src || !s_src || !w_dst || !s_dst) return -EINVAL;
    if ((k_full % 32U) != 0 || (k_off % 32U) != 0 || (k_len % 32U) != 0 || (k_pad % 32U) != 0) {
        return -EINVAL;
    }
    if (k_pad < k_len) return -EINVAL;
    if (n_off > n_full || n_len > (n_full - n_off)) return -EINVAL;
    if (k_off > k_full || k_len > (k_full - k_off)) return -EINVAL;
    if (scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP && (k_pad % 128U) != 0) {
        return -EINVAL;
    }

    const size_t src_w_stride = (size_t)(k_full / 2U);
    const size_t dst_w_stride = (size_t)(k_pad / 2U);
    const size_t copy_w_bytes = (size_t)(k_len / 2U);
    const size_t pad_w_bytes  = dst_w_stride - copy_w_bytes;
    const size_t k_off_w      = (size_t)(k_off / 2U);

    const size_t src_s_stride = (size_t)(k_full / 32U);
    const size_t dst_s_stride = (size_t)(k_pad / 32U);
    const size_t copy_s_bytes = (size_t)(k_len / 32U);
    const size_t pad_s_bytes  = dst_s_stride - copy_s_bytes;
    const size_t k_off_s      = (size_t)(k_off / 32U);

    for (uint32_t r = 0; r < n_len; r++) {
        const size_t sr = (size_t)(n_off + r);

        /* Copy packed FP4 nibbles [k_off/2 .. (k_off+k_len)/2) + zero-pad tail */
        uint8_t *wd = w_dst + (size_t)r * dst_w_stride;
        const uint8_t *ws = w_src + sr * src_w_stride + k_off_w;
        memcpy(wd, ws, copy_w_bytes);
        if (pad_w_bytes > 0) {
            memset(wd + copy_w_bytes, 0x00, pad_w_bytes);
        }

        /* Copy UE8M0 scales [k_off/32 .. (k_off+k_len)/32) + pad with neutral 127 (2^0 = 1.0) */
        uint8_t *sd = s_dst + (size_t)r * dst_s_stride;
        const uint8_t *ss = s_src + sr * src_s_stride + k_off_s;
        memcpy(sd, ss, copy_s_bytes);
        if (pad_s_bytes > 0) {
            memset(sd + copy_s_bytes, 127, pad_s_bytes);
        }

        /* Optional gfx1250 WMMA scale dword preswap: [b0, b1, b2, b3] -> [b0, b2, b1, b3] */
        if (scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP) {
            for (size_t g = 0; g < dst_s_stride; g += 4) {
                uint8_t tmp = sd[g + 1];
                sd[g + 1]   = sd[g + 2];
                sd[g + 2]   = tmp;
            }
        }
    }
    return 0;
}

int dsv41_unpack_mxfp4_expert(const uint8_t             *w_repacked,
                              const uint8_t             *s_repacked,
                              uint32_t                   n_len,
                              uint32_t                   k_len,
                              uint32_t                   k_pad,
                              dsv41_mxfp4_scale_layout_t scale_layout,
                              uint8_t                   *w_out,
                              uint8_t                   *s_out,
                              bool                       verify_pad) {
    if (!w_repacked || !s_repacked || !w_out || !s_out) return -EINVAL;
    if ((k_len % 32U) != 0 || (k_pad % 32U) != 0 || k_pad < k_len) return -EINVAL;
    if (scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP && (k_pad % 128U) != 0) {
        return -EINVAL;
    }

    const size_t rep_w_stride = (size_t)(k_pad / 2U);
    const size_t out_w_stride = (size_t)(k_len / 2U);
    const size_t rep_s_stride = (size_t)(k_pad / 32U);
    const size_t out_s_stride = (size_t)(k_len / 32U);

    uint8_t *row_s_tmp = NULL;
    if (scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP) {
        row_s_tmp = (uint8_t *)malloc(rep_s_stride);
        if (!row_s_tmp) return -ENOMEM;
    }

    int rc = 0;
    for (uint32_t r = 0; r < n_len; r++) {
        const uint8_t *wr = w_repacked + (size_t)r * rep_w_stride;
        uint8_t *wo = w_out + (size_t)r * out_w_stride;
        memcpy(wo, wr, out_w_stride);

        if (verify_pad) {
            for (size_t b = out_w_stride; b < rep_w_stride; b++) {
                if (wr[b] != 0x00) { rc = -EILSEQ; break; }
            }
            if (rc != 0) break;
        }

        const uint8_t *sr = s_repacked + (size_t)r * rep_s_stride;
        const uint8_t *s_linear = sr;
        if (scale_layout == DSV41_MXFP4_SCALE_WMMA_PRESWAP) {
            for (size_t g = 0; g < rep_s_stride; g += 4) {
                row_s_tmp[g + 0] = sr[g + 0];
                row_s_tmp[g + 1] = sr[g + 2];
                row_s_tmp[g + 2] = sr[g + 1];
                row_s_tmp[g + 3] = sr[g + 3];
            }
            s_linear = row_s_tmp;
        }

        memcpy(s_out + (size_t)r * out_s_stride, s_linear, out_s_stride);

        if (verify_pad) {
            for (size_t b = out_s_stride; b < rep_s_stride; b++) {
                if (s_linear[b] != 127) { rc = -EILSEQ; break; }
            }
            if (rc != 0) break;
        }
    }

    free(row_s_tmp);
    return rc;
}

/* ----------------------------------------------------------------------------
 * Dense FP8 E4M3 WMMA Packer, Exact Inverse Unpacker & TP4 Size Calculator
 *
 * Matches gen_gemm_case.py:pack_w byte-for-byte for k_dsv41_gemm_mxfp8_* and
 * k_dsv41_index_q / k_dsv41_index_iqw:
 *   [N, K] -> [N/16][Kp/128][32 lanes][64 B], Kp = ceil(K / 128) * 128
 *   lane = half * 16 + row
 *   dst_off = ((tile * (Kp / 128) + step) * 32 + lane) * 64 + c * 16 + j
 *   k = step * 128 + c * 32 + half * 16 + j
 *   dst_w[dst_off] = (k < K) ? src_w[n * K + k] : 0x00u
 *
 * Scales [N/32, K/32] -> [N/32, Kp/32] (UE8M0):
 *   - Rejects any 0xFF (OCP E8M0 NaN) byte in active source scales with -EINVAL.
 *   - Appends (Kp - K) / 32 neutral 127 (0x7F, 2^0 = 1.0) bytes per row.
 * ---------------------------------------------------------------------------- */

int dsv41_dense_fp8_wmma_calc_sizes(uint32_t                     n,
                                    uint32_t                     k,
                                    dsv41_dense_fp8_wmma_info_t *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (n == 0 || k == 0 || (n % 32U) != 0 || (k % 32U) != 0) {
        return -EINVAL;
    }

    const uint64_t k_pad64 = (((uint64_t)k + 127ULL) / 128ULL) * 128ULL;
    if (k_pad64 > (uint64_t)UINT32_MAX) {
        return -EINVAL;
    }
    if ((uint64_t)n > (UINT64_MAX / k_pad64)) {
        return -EINVAL;
    }
    const uint64_t dst_w_bytes = (uint64_t)n * k_pad64;
    if (dst_w_bytes > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }

    const uint32_t k_pad          = (uint32_t)k_pad64;
    const uint32_t scale_rows     = n / 32U;
    const uint32_t scale_cols_src = k / 32U;
    const uint32_t scale_cols_pad = k_pad / 32U;

    out->n              = n;
    out->k              = k;
    out->k_pad          = k_pad;
    out->n_tiles        = n / 16U;
    out->k_steps        = k_pad / 128U;
    out->scale_rows     = scale_rows;
    out->scale_cols_src = scale_cols_src;
    out->scale_cols_pad = scale_cols_pad;
    out->src_w_bytes    = (uint64_t)n * (uint64_t)k;
    out->src_s_bytes    = (uint64_t)scale_rows * (uint64_t)scale_cols_src;
    out->dst_w_bytes    = dst_w_bytes;
    out->dst_s_bytes    = (uint64_t)scale_rows * (uint64_t)scale_cols_pad;
    return 0;
}

int dsv41_tp4_dense_fp8_gemm_spec(dsv41_tp4_dense_gemm_t       gemm_id,
                                  dsv41_tp4_dense_gemm_spec_t *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    const char *name = NULL;
    uint32_t groups = 1U;
    uint32_t n = 0U;
    uint32_t k = 0U;

    switch (gemm_id) {
        case DSV41_TP4_GEMM_WQKV_A:
            name   = "wqkv_a";
            groups = 1U;
            n      = DSV41_Q_LORA_RANK + DSV41_HEAD_DIM; /* 1280 + 512 = 1792 */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        case DSV41_TP4_GEMM_WQ_B:
            name   = "wq_b";
            groups = 1U;
            n      = DSV41_TP4_Q_B_OUT;                  /* 8192 */
            k      = DSV41_Q_LORA_RANK;                  /* 1280 */
            break;
        case DSV41_TP4_GEMM_WO_A:
            name   = "wo_a";
            groups = DSV41_TP4_O_GROUPS;                 /* 2 groups per rank */
            n      = DSV41_O_LORA_RANK;                  /* 1024 per group */
            k      = DSV41_O_GROUP_IN_DIM;               /* 4096 per group */
            break;
        case DSV41_TP4_GEMM_WO_B:
            name   = "wo_b";
            groups = 1U;
            n      = DSV41_HIDDEN;                       /* 5120 */
            k      = DSV41_TP4_O_B_IN;                   /* 2048 */
            break;
        case DSV41_TP4_GEMM_IQ_B:
            name   = "iq_b";
            groups = 1U;
            n      = DSV41_INDEX_WQB_OUT;                /* 4096 */
            k      = DSV41_Q_LORA_RANK;                  /* 1280 */
            break;
        case DSV41_TP4_GEMM_SHARED_GATE_UP:
            name   = "shared_gate_up";
            groups = 1U;
            n      = 2U * DSV41_TP4_SHARED_INTER;        /* 576 + 576 = 1152 */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        case DSV41_TP4_GEMM_SHARED_DOWN:
            name   = "shared_down";
            groups = 1U;
            n      = DSV41_HIDDEN;                       /* 5120 */
            k      = DSV41_TP4_SHARED_INTER;             /* 576 -> Kp = 640 */
            break;
        case DSV41_TP4_GEMM_DRAFT_MAIN_PROJ:
            name   = "main_proj";
            groups = 1U;
            n      = DSV41_HIDDEN;                       /* 5120 */
            k      = DSV41_DSPARK_MAIN_PROJ_IN;          /* 15360 */
            break;
        case DSV41_TP4_GEMM_DRAFT_CTX_WKV:
            name   = "draft_ctx_wkv";
            groups = 1U;
            n      = DSV41_HEAD_DIM;                     /* 512 */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        case DSV41_TP4_GEMM_DRAFT_CTX_WKV_STACKED:
            name   = "draft_ctx_wkv_stacked";
            groups = 1U;
            n      = DSV41_N_MTP_LAYER * DSV41_HEAD_DIM; /* 3 * 512 = 1536 */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        case DSV41_TP4_GEMM_ENGRAM_WKV:
            name   = "engram_wkv";
            groups = 1U;
            n      = DSV41_ENGRAM_WKV_OUT;               /* 25600 */
            k      = DSV41_ENGRAM_WKV_IN;                /* 6144 */
            break;
        case DSV41_TP4_GEMM_COMPRESSOR_R2:
            name   = "compressor_r2";
            groups = 2U;                                 /* wkv, wgate contiguous */
            n      = DSV41_HEAD_DIM;                     /* 512 per group */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        case DSV41_TP4_GEMM_COMPRESSOR_R1:
            name   = "compressor_r1";
            groups = 1U;                                 /* wkv only */
            n      = DSV41_HEAD_DIM;                     /* 512 */
            k      = DSV41_HIDDEN;                       /* 5120 */
            break;
        default:
            return -EINVAL;
    }

    dsv41_dense_fp8_wmma_info_t info;
    int rc = dsv41_dense_fp8_wmma_calc_sizes(n, k, &info);
    if (rc != 0) return rc;

    out->id                = gemm_id;
    out->name              = name;
    out->groups            = groups;
    out->group_info        = info;
    out->total_src_w_bytes = (uint64_t)groups * info.src_w_bytes;
    out->total_src_s_bytes = (uint64_t)groups * info.src_s_bytes;
    out->total_dst_w_bytes = (uint64_t)groups * info.dst_w_bytes;
    out->total_dst_s_bytes = (uint64_t)groups * info.dst_s_bytes;
    return 0;
}

int dsv41_pack_dense_fp8_wmma_slice(const uint8_t *src_w,
                                    const uint8_t *src_s,
                                    uint32_t       n_full,
                                    uint32_t       k_full,
                                    uint32_t       n_off,
                                    uint32_t       n_len,
                                    uint32_t       k_off,
                                    uint32_t       k_len,
                                    uint8_t       *dst_w,
                                    size_t         dst_w_cap,
                                    uint8_t       *dst_s,
                                    size_t         dst_s_cap) {
    if (!src_w || !src_s || !dst_w || !dst_s) return -EINVAL;
    if (n_full == 0 || k_full == 0 || (n_full % 32U) != 0 || (k_full % 32U) != 0) {
        return -EINVAL;
    }
    if ((n_off % 32U) != 0 || (k_off % 32U) != 0) {
        return -EINVAL;
    }
    if (n_off > n_full || n_len > (n_full - n_off)) {
        return -EINVAL;
    }
    if (k_off > k_full || k_len > (k_full - k_off)) {
        return -EINVAL;
    }

    dsv41_dense_fp8_wmma_info_t info;
    int rc = dsv41_dense_fp8_wmma_calc_sizes(n_len, k_len, &info);
    if (rc != 0) return rc;

    if (dst_w_cap < (size_t)info.dst_w_bytes || dst_s_cap < (size_t)info.dst_s_bytes) {
        return -ENOSPC;
    }

    const size_t src_s_stride = (size_t)(k_full / 32U);
    const size_t n_s_off      = (size_t)(n_off / 32U);
    const size_t k_s_off      = (size_t)(k_off / 32U);
    const size_t n_s_len      = (size_t)info.scale_rows;
    const size_t k_s_len      = (size_t)info.scale_cols_src;
    const size_t k_s_pad      = (size_t)info.scale_cols_pad;

    /* Validate all active source UE8M0 scales up front: reject 0xFF (OCP E8M0 NaN)
     * before modifying destination buffers. */
    for (size_t nr = 0; nr < n_s_len; nr++) {
        const uint8_t *sr = src_s + (n_s_off + nr) * src_s_stride + k_s_off;
        if (dsv41_validate_no_nan_e8m0(sr, k_s_len) != 0) {
            return -EINVAL;
        }
    }

    /* Pack weights: [N/16][Kp/128][32 lanes][64 B], zero-padding k in [k_len, k_pad).
     * Because k_len is a multiple of 32 and k_base = step*128 + c*32 + half*16 is a
     * multiple of 16, each 16-byte chunk j=0..15 is either wholly < k_len or wholly >= k_len. */
    const size_t src_w_stride = (size_t)k_full;
    const size_t n_tiles      = (size_t)info.n_tiles;
    const size_t k_steps      = (size_t)info.k_steps;

    for (size_t tile = 0; tile < n_tiles; tile++) {
        for (size_t row = 0; row < 16U; row++) {
            const size_t n_abs = (size_t)n_off + tile * 16U + row;
            const uint8_t *srow = src_w + n_abs * src_w_stride + (size_t)k_off;
            for (size_t step = 0; step < k_steps; step++) {
                const size_t block_base = (tile * k_steps + step) * 32U;
                for (size_t c = 0; c < 4U; c++) {
                    for (size_t half = 0; half < 2U; half++) {
                        const size_t k_base  = step * 128U + c * 32U + half * 16U;
                        const size_t lane    = half * 16U + row;
                        const size_t dst_off = (block_base + lane) * 64U + c * 16U;
                        if (k_base < (size_t)k_len) {
                            memcpy(dst_w + dst_off, srow + k_base, 16U);
                        } else {
                            memset(dst_w + dst_off, 0x00, 16U);
                        }
                    }
                }
            }
        }
    }

    /* Copy UE8M0 scales and append neutral 127 (0x7F, 2^0 = 1.0) for K-padded tail blocks */
    const size_t pad_s_bytes = k_s_pad - k_s_len;
    for (size_t nr = 0; nr < n_s_len; nr++) {
        const uint8_t *sr = src_s + (n_s_off + nr) * src_s_stride + k_s_off;
        uint8_t       *dr = dst_s + nr * k_s_pad;
        memcpy(dr, sr, k_s_len);
        if (pad_s_bytes > 0) {
            memset(dr + k_s_len, 127, pad_s_bytes);
        }
    }

    return 0;
}

int dsv41_pack_dense_fp8_wmma(const uint8_t *src_w,
                              const uint8_t *src_s,
                              uint32_t       n,
                              uint32_t       k,
                              uint8_t       *dst_w,
                              size_t         dst_w_cap,
                              uint8_t       *dst_s,
                              size_t         dst_s_cap) {
    return dsv41_pack_dense_fp8_wmma_slice(src_w, src_s, n, k, 0U, n, 0U, k,
                                           dst_w, dst_w_cap, dst_s, dst_s_cap);
}

int dsv41_unpack_dense_fp8_wmma(const uint8_t *packed_w,
                                size_t         packed_w_len,
                                const uint8_t *packed_s,
                                size_t         packed_s_len,
                                uint32_t       n,
                                uint32_t       k,
                                uint8_t       *dst_w,
                                size_t         dst_w_cap,
                                uint8_t       *dst_s,
                                size_t         dst_s_cap,
                                bool           verify_pad) {
    if (!packed_w || !packed_s || !dst_w || !dst_s) return -EINVAL;

    dsv41_dense_fp8_wmma_info_t info;
    int rc = dsv41_dense_fp8_wmma_calc_sizes(n, k, &info);
    if (rc != 0) return rc;

    if (packed_w_len < (size_t)info.dst_w_bytes || packed_s_len < (size_t)info.dst_s_bytes) {
        return -EINVAL;
    }
    if (dst_w_cap < (size_t)info.src_w_bytes || dst_s_cap < (size_t)info.src_s_bytes) {
        return -ENOSPC;
    }

    const size_t n_tiles = (size_t)info.n_tiles;
    const size_t k_steps = (size_t)info.k_steps;
    const size_t n_s_len = (size_t)info.scale_rows;
    const size_t k_s_len = (size_t)info.scale_cols_src;
    const size_t k_s_pad = (size_t)info.scale_cols_pad;

    if (verify_pad) {
        for (size_t nr = 0; nr < n_s_len; nr++) {
            const uint8_t *sr = packed_s + nr * k_s_pad;
            for (size_t ks = 0; ks < k_s_len; ks++) {
                if (sr[ks] == 0xFFU) return -EILSEQ;
            }
            for (size_t ks = k_s_len; ks < k_s_pad; ks++) {
                if (sr[ks] != 127U) return -EILSEQ;
            }
        }
    }

    for (size_t tile = 0; tile < n_tiles; tile++) {
        for (size_t row = 0; row < 16U; row++) {
            const size_t n_idx = tile * 16U + row;
            uint8_t *drow = dst_w + n_idx * (size_t)k;
            for (size_t step = 0; step < k_steps; step++) {
                const size_t block_base = (tile * k_steps + step) * 32U;
                for (size_t c = 0; c < 4U; c++) {
                    for (size_t half = 0; half < 2U; half++) {
                        const size_t k_base  = step * 128U + c * 32U + half * 16U;
                        const size_t lane    = half * 16U + row;
                        const size_t src_off = (block_base + lane) * 64U + c * 16U;
                        if (k_base < (size_t)k) {
                            memcpy(drow + k_base, packed_w + src_off, 16U);
                        } else if (verify_pad) {
                            const uint8_t *p = packed_w + src_off;
                            for (size_t j = 0; j < 16U; j++) {
                                if (p[j] != 0x00U) return -EILSEQ;
                            }
                        }
                    }
                }
            }
        }
    }

    for (size_t nr = 0; nr < n_s_len; nr++) {
        memcpy(dst_s + nr * k_s_len, packed_s + nr * k_s_pad, k_s_len);
    }

    return 0;
}

int dsv41_validate_no_nan_e8m0_ex(const uint8_t *scales,
                                  size_t         n,
                                  size_t        *out_first_bad_idx) {
    if (out_first_bad_idx) *out_first_bad_idx = SIZE_MAX;
    if (!scales) return -EINVAL;
    if (n == 0) return 0;

    const uint8_t *hit = (const uint8_t *)memchr(scales, 0xFF, n);
    if (hit) {
        if (out_first_bad_idx) *out_first_bad_idx = (size_t)(hit - scales);
        return -EINVAL;
    }
    return 0;
}

int dsv41_validate_no_nan_e8m0(const uint8_t *scales, size_t n) {
    return dsv41_validate_no_nan_e8m0_ex(scales, n, NULL);
}

/* ----------------------------------------------------------------------------
 * BF16 -> 32x32 Block MXFP8 (OCP E4M3FN + UE8M0) Quantizer & Direct WMMA Packer
 *
 * Pure ISO C99 integer/bit-level implementation (zero libm / GPU dependencies):
 *   - Exact match to gen_gemm_case.py:quant_w + pack_w across all 65,024 finite
 *     BF16 values and all scale exponents.
 *   - Rejects any non-finite BF16 (NaN/Inf: (b & 0x7F80) == 0x7F80) upfront
 *     with -EINVAL before touching dst_w or dst_s.
 *   - All-zero 32x32 block (max_mag == 0) emits 0x00 data + neutral scale 127.
 *   - Non-zero block: e = clamp(ceil_log2(amax / 448.0), -127, 127),
 *     scale = (uint8_t)(e + 127) in [0, 254] (NEVER 0xFF).
 * ---------------------------------------------------------------------------- */

static int validate_bf16_finite(const uint16_t *src, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if ((src[i] & 0x7F80U) == 0x7F80U) {
            return -EINVAL;
        }
    }
    return 0;
}

/* Exact clamp(ceil_log2(amax / 448.0), -127, 127) for non-zero finite BF16 magnitude. */
static int32_t bf16_e8m0_exp(uint16_t max_mag) {
    const int32_t exp_bf16 = (int32_t)(max_mag >> 7);
    uint32_t m = (uint32_t)(max_mag & 0x7FU);
    int32_t p;
    if (exp_bf16 == 0) {
        p = -133;
        while (m < 128U) {
            m <<= 1;
            p--;
        }
    } else {
        m |= 128U;
        p = exp_bf16 - 134;
    }
    /* amax = m * 2^p (128 <= m <= 255); 448 = 224 * 2^1 => amax / 448 = (m / 224) * 2^(p - 1).
     * Since 128/224 > 0.5: ceil_log2(m/224) = 0 if m <= 224 else 1. */
    int32_t e = (m <= 224U) ? (p - 1) : p;
    if (e < -127) e = -127;
    if (e > 127)  e = 127;
    return e;
}

/* Exact OCP FP8 E4M3FN RNE ties-to-even encoding of bf16(b) / 2^scale_exp. */
static uint8_t bf16_quant_e4m3fn(uint16_t b, int32_t scale_exp) {
    const uint8_t  sign = (uint8_t)((b >> 8) & 0x80U);
    const uint16_t mag  = (uint16_t)(b & 0x7FFFU);
    if (mag == 0U) {
        return sign;
    }

    const int32_t exp_bf16 = (int32_t)(mag >> 7);
    uint32_t m = (uint32_t)(mag & 0x7FU);
    int32_t u_exp;
    if (exp_bf16 == 0) {
        u_exp = -126;
        while (m < 128U) {
            m <<= 1;
            u_exp--;
        }
    } else {
        m |= 128U;
        u_exp = exp_bf16 - 127;
    }

    const int32_t se = u_exp - scale_exp;
    uint32_t code;
    if (se >= -6) {
        const uint32_t mant = m & 0x7FU;
        if (se > 8 || (se == 8 && mant >= 96U)) {
            code = 0x7EU; /* clamp to max finite E4M3FN = 448.0 */
        } else {
            const uint32_t q   = mant >> 4;
            const uint32_t rem = mant & 0x0FU;
            code = (((uint32_t)(se + 7)) << 3) | q;
            if (rem > 8U || (rem == 8U && (q & 1U))) {
                code++;
            }
        }
    } else {
        /* Subnormal / underflow: FP8 subnormal ULP = 2^-9, a / 2^-9 = m / 2^(-2 - se). */
        const int32_t shift = -2 - se; /* shift >= 5 */
        if (shift >= 9) {
            code = 0U;
        } else {
            const uint32_t u_shift = (uint32_t)shift;
            const uint32_t q       = m >> u_shift;
            const uint32_t half    = 1U << (u_shift - 1U);
            const uint32_t rem     = m & ((1U << u_shift) - 1U);
            code = q + ((rem > half || (rem == half && (q & 1U))) ? 1U : 0U);
        }
    }
    return (uint8_t)(sign | (uint8_t)code);
}

static void quant_pack_bf16_unchecked(const uint16_t                    *src_bf16,
                                      const dsv41_dense_fp8_wmma_info_t *info,
                                      uint8_t                           *dst_w,
                                      uint8_t                           *dst_s) {
    const size_t k_stride       = (size_t)info->k;
    const size_t k_steps        = (size_t)info->k_steps;
    const size_t scale_rows     = (size_t)info->scale_rows;
    const size_t scale_cols_src = (size_t)info->scale_cols_src;
    const size_t scale_cols_pad = (size_t)info->scale_cols_pad;

    for (size_t nb = 0; nb < scale_rows; nb++) {
        uint8_t *s_row = dst_s + nb * scale_cols_pad;

        /* Active 32x32 blocks covering k in [0, K) */
        for (size_t kb = 0; kb < scale_cols_src; kb++) {
            const size_t n_base = nb * 32U;
            const size_t k_base = kb * 32U;

            uint16_t max_mag = 0U;
            for (size_t r = 0; r < 32U; r++) {
                const uint16_t *srow = src_bf16 + (n_base + r) * k_stride + k_base;
                for (size_t kk = 0; kk < 32U; kk++) {
                    const uint16_t mag = (uint16_t)(srow[kk] & 0x7FFFU);
                    if (mag > max_mag) {
                        max_mag = mag;
                    }
                }
            }

            const size_t step = kb >> 2;
            const size_t c    = kb & 3U;

            if (max_mag == 0U) {
                /* All-zero 32x32 block: emit 0x00 data + neutral scale 127 (NEVER 0xFF) */
                s_row[kb] = 127U;
                for (size_t sub_tile = 0; sub_tile < 2U; sub_tile++) {
                    const size_t tile       = nb * 2U + sub_tile;
                    const size_t block_base = (tile * k_steps + step) * 32U;
                    for (size_t row = 0; row < 16U; row++) {
                        memset(dst_w + (block_base + row) * 64U + c * 16U, 0x00, 16U);
                        memset(dst_w + (block_base + 16U + row) * 64U + c * 16U, 0x00, 16U);
                    }
                }
            } else {
                const int32_t e = bf16_e8m0_exp(max_mag);
                s_row[kb] = (uint8_t)(e + 127);

                for (size_t sub_tile = 0; sub_tile < 2U; sub_tile++) {
                    const size_t tile       = nb * 2U + sub_tile;
                    const size_t block_base = (tile * k_steps + step) * 32U;
                    for (size_t row = 0; row < 16U; row++) {
                        const uint16_t *srow = src_bf16 + (n_base + sub_tile * 16U + row) * k_stride + k_base;
                        uint8_t *d0 = dst_w + (block_base + row) * 64U + c * 16U;
                        uint8_t *d1 = dst_w + (block_base + 16U + row) * 64U + c * 16U;
                        for (size_t j = 0; j < 16U; j++) {
                            d0[j] = bf16_quant_e4m3fn(srow[j], e);
                            d1[j] = bf16_quant_e4m3fn(srow[16U + j], e);
                        }
                    }
                }
            }
        }

        /* K-padding tail blocks covering k in [K, Kp): 0x00 data + neutral 127 scales */
        for (size_t kb = scale_cols_src; kb < scale_cols_pad; kb++) {
            s_row[kb] = 127U;
            const size_t step = kb >> 2;
            const size_t c    = kb & 3U;
            for (size_t sub_tile = 0; sub_tile < 2U; sub_tile++) {
                const size_t tile       = nb * 2U + sub_tile;
                const size_t block_base = (tile * k_steps + step) * 32U;
                for (size_t row = 0; row < 16U; row++) {
                    memset(dst_w + (block_base + row) * 64U + c * 16U, 0x00, 16U);
                    memset(dst_w + (block_base + 16U + row) * 64U + c * 16U, 0x00, 16U);
                }
            }
        }
    }
}

int dsv41_quant_pack_bf16_to_dense_fp8_wmma(const uint16_t *src_bf16,
                                            uint32_t        n,
                                            uint32_t        k,
                                            uint8_t        *dst_w,
                                            size_t          dst_w_cap,
                                            uint8_t        *dst_s,
                                            size_t          dst_s_cap) {
    if (!src_bf16 || !dst_w || !dst_s) return -EINVAL;

    dsv41_dense_fp8_wmma_info_t info;
    int rc = dsv41_dense_fp8_wmma_calc_sizes(n, k, &info);
    if (rc != 0) return rc;

    if (info.src_w_bytes > (uint64_t)(SIZE_MAX / sizeof(uint16_t))) {
        return -EINVAL;
    }
    if (dst_w_cap < (size_t)info.dst_w_bytes || dst_s_cap < (size_t)info.dst_s_bytes) {
        return -ENOSPC;
    }

    /* Validate all source BF16 elements are finite BEFORE mutating dst_w / dst_s. */
    if (validate_bf16_finite(src_bf16, (size_t)info.src_w_bytes) != 0) {
        return -EINVAL;
    }

    quant_pack_bf16_unchecked(src_bf16, &info, dst_w, dst_s);
    return 0;
}

int dsv41_quant_pack_compressor_r2(const uint16_t *src_wkv_bf16,
                                   const uint16_t *src_wgate_bf16,
                                   uint8_t        *dst_w,
                                   size_t          dst_w_cap,
                                   uint8_t        *dst_s,
                                   size_t          dst_s_cap) {
    if (!src_wkv_bf16 || !src_wgate_bf16 || !dst_w || !dst_s) return -EINVAL;

    dsv41_tp4_dense_gemm_spec_t spec;
    int rc = dsv41_tp4_dense_fp8_gemm_spec(DSV41_TP4_GEMM_COMPRESSOR_R2, &spec);
    if (rc != 0) return rc;

    if (dst_w_cap < (size_t)spec.total_dst_w_bytes || dst_s_cap < (size_t)spec.total_dst_s_bytes) {
        return -ENOSPC;
    }

    const size_t group_elems = (size_t)spec.group_info.src_w_bytes;
    if (validate_bf16_finite(src_wkv_bf16, group_elems) != 0 ||
        validate_bf16_finite(src_wgate_bf16, group_elems) != 0) {
        return -EINVAL;
    }

    const size_t group_w = (size_t)spec.group_info.dst_w_bytes;
    const size_t group_s = (size_t)spec.group_info.dst_s_bytes;
    quant_pack_bf16_unchecked(src_wkv_bf16,   &spec.group_info, dst_w,           dst_s);
    quant_pack_bf16_unchecked(src_wgate_bf16, &spec.group_info, dst_w + group_w, dst_s + group_s);
    return 0;
}
