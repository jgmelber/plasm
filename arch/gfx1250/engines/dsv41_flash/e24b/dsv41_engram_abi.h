/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24b/dsv41_engram_abi.h
 * DeepSeek-V4.1-Flash E2-4b Engram (Layers 1 & 14) Host Hasher, Speculative
 * history[3] Planner, GPU UVA/Pinned Gather & Fused Signed-Sqrt Sigmoid Gate ABI
 *
 * Covers 2 gfx1250 Plasm kernels (wave32, ZERO conv1d):
 *   1. k_dsv41_engram_gather (grid_x = M * 24, block_x = 64, LDS = 0 B)
 *        Gathers [M, 24] rows from single-copy host-pinned UVA (or VRAM)
 *        MXFP8 Engram table [N_emb, 256] E4M3 + [N_emb, 8] UE8M0 into
 *        out_x [M, 6144] E4M3 + out_xs [M, 192] UE8M0.
 *        Dead/OOB row_id (< 0 or >= total_rows) emits 0x00 data + 127 scale
 *        without dereferencing the table (NEVER 0xFF).
 *   2. k_dsv41_engram_gate   (grid_x = M * 4, block_x = 256, LDS = 96 B)
 *        Fused RMS-normalized dot product + signed-sqrt sigmoid gate + residual
 *        update: s_out[m, k, d] = bf16(s_in[m, k, d] + gate[m, k] * val[m, d]).
 *        Safe for BOTH in-place (s_out == s_in) and out-of-place (s_out != s_in).
 *
 * Verified against:
 *   - ref/inference/engram.py & ref/inference/model.py
 *   - @cdx E1 golden.py & golden_math.py
 *   - dsv41_consts.h & dsv41_weights.c
 * ============================================================================ */

#ifndef DSV41_ENGRAM_ABI_H
#define DSV41_ENGRAM_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Authoritative DSv4.1-Flash Engram Geometry & Constants ---- */
#define DSV41_ENGRAM_LAYER_1            1
#define DSV41_ENGRAM_LAYER_14           14

#define DSV41_ENGRAM_N_EMB_L1           384006168ULL
#define DSV41_ENGRAM_N_EMB_L14          384016682ULL

#define DSV41_ENGRAM_MAX_NGRAM          4U
#define DSV41_ENGRAM_N_WIDTHS           3U
#define DSV41_ENGRAM_N_HEADS            8U
#define DSV41_ENGRAM_N_COLS             24U     /* 3 widths * 8 heads */
#define DSV41_ENGRAM_HEAD_DIM           256U    /* E4M3 bytes per table row */
#define DSV41_ENGRAM_HEAD_SCALES        8U      /* UE8M0 bytes per table row (256/32) */
#define DSV41_ENGRAM_WKV_IN             6144U   /* 24 * 256 E4M3 */
#define DSV41_ENGRAM_WKV_IN_SCALES      192U    /* 24 * 8 UE8M0 */
#define DSV41_ENGRAM_WKV_OUT            25600U  /* 5 * 5120 (4 keys + 1 value) */

#define DSV41_ENGRAM_HC_MULT            4U
#define DSV41_ENGRAM_HIDDEN             5120U
#define DSV41_ENGRAM_VOCAB_START        16000000LL
#define DSV41_ENGRAM_COMP_VOCAB_SIZE    99092
#define DSV41_ENGRAM_DEFAULT_PAD_ID     2
#define DSV41_ENGRAM_DEAD_TOKEN         (-1)

#define DSV41_ENGRAM_E8M0_NEUTRAL       127U
#define DSV41_ENGRAM_E8M0_NAN           0xFFU

/* Numerical constants */
#define DSV41_ENGRAM_RMS_EPS_F32        1e-20f
#define DSV41_ENGRAM_CLAMP_MIN_F32      1e-6f
#define DSV41_ENGRAM_INV_H_F32          (1.0f / 5120.0f)
#define DSV41_ENGRAM_INV_SQRT_H_F32     0.013975424859373686f /* 1 / sqrt(5120) */

/* Launch workgroup sizes */
#define DSV41_ENGRAM_GATHER_BLOCK_X     64U     /* 2 waves x 32 lanes */
#define DSV41_ENGRAM_GATE_BLOCK_X       256U    /* 8 waves x 32 lanes */
#define DSV41_ENGRAM_GATE_LDS_BYTES     96U     /* 3 * 8 * sizeof(float) */

/* Alignment contracts (bytes) */
#define DSV41_ENGRAM_ALIGN_FP8          16U
#define DSV41_ENGRAM_ALIGN_SCALE        4U
#define DSV41_ENGRAM_ALIGN_BF16         16U
#define DSV41_ENGRAM_ALIGN_F32          16U

/* Gather flags */
#define DSV41_ENGRAM_FLAG_ROW_IDS_I64   (1U << 0) /* row_ids is int64_t[M,24] instead of int32_t[M,24] */

/* ---- Static Assert Helper (C99/C11/C++/HIP) ---- */
#if defined(__cplusplus)
#define DSV41_ENGRAM_STATIC_ASSERT(cond, name) static_assert((cond), #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define DSV41_ENGRAM_STATIC_ASSERT(cond, name) _Static_assert((cond), #name)
#else
#define DSV41_ENGRAM_STATIC_ASSERT(cond, name) typedef char dsv41_engram_sa_##name[(cond) ? 1 : -1]
#endif

/* ---- Host Engram Hash Specification (per layer: L1 or L14) ---- */
typedef struct Dsv41EngramSpec {
    int64_t  primes[24];    /* 24 distinct ascending primes > 16,000,000 */
    int64_t  offsets[24];   /* exclusive prefix sums of primes[0..23] */
    int64_t  mult[4];       /* per-layer odd multipliers for shifts 0..3 */
    int64_t  total_rows;    /* sum(primes): L1=384006168, L14=384016682 */
    int32_t  layer_id;      /* 1 or 14 */
    int32_t  pad_id;        /* compressed vocab pad_id (default 2) */
} Dsv41EngramSpec;

DSV41_ENGRAM_STATIC_ASSERT(sizeof(Dsv41EngramSpec) == 432, engram_spec_size);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramSpec, offsets) == 192, engram_spec_offsets_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramSpec, mult) == 384, engram_spec_mult_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramSpec, total_rows) == 416, engram_spec_total_rows_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramSpec, pad_id) == 428, engram_spec_pad_id_off);

/* ---- Per-Request Speculative Lookback State (zero GPU state!) ---- */
typedef struct Dsv41EngramState {
    int32_t  history[3];    /* chronological [t_{pos-3}, t_{pos-2}, t_{pos-1}]; {-1,-1,-1} at pos=0 */
    int32_t  _pad;
} Dsv41EngramState;

DSV41_ENGRAM_STATIC_ASSERT(sizeof(Dsv41EngramState) == 16, engram_state_size);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramState, history) == 0, engram_state_history_off);

/* ---- 1. k_dsv41_engram_gather (grid_x = M * 24, block_x = 64, LDS = 0 B) ---- */
typedef struct Dsv41EngramGatherArgs {
    const void    *row_ids;     /* [M, 24] int32_t (default) or int64_t (FLAG_ROW_IDS_I64) */
    const uint8_t *table_w;     /* [total_rows, 256] E4M3FN (single-copy host-pinned UVA or VRAM) */
    const uint8_t *table_s;     /* [total_rows, 8]   UE8M0  (single-copy host-pinned UVA or VRAM) */
    uint8_t       *out_x;       /* [M, 6144] E4M3FN, >= 16B aligned */
    uint8_t       *out_xs;      /* [M, 192]  UE8M0,  >= 4B aligned */
    uint32_t       M;           /* number of tokens; grid_x = M * 24 */
    uint32_t       flags;       /* DSV41_ENGRAM_FLAG_ROW_IDS_I64 */
    uint64_t       total_rows;  /* L1: 384006168, L14: 384016682 */
    uint64_t       _pad;
} Dsv41EngramGatherArgs;

DSV41_ENGRAM_STATIC_ASSERT(sizeof(Dsv41EngramGatherArgs) == 64, engram_gather_args_size);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGatherArgs, out_xs) == 32, engram_gather_args_out_xs_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGatherArgs, M) == 40, engram_gather_args_M_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGatherArgs, total_rows) == 48, engram_gather_args_total_rows_off);

/* ---- 2. k_dsv41_engram_gate (grid_x = M * 4, block_x = 256, LDS = 96 B) ---- */
typedef struct Dsv41EngramGateArgs {
    const uint16_t *s_in;       /* [M, 4, 5120] BF16 residual stream input */
    const void     *kv;         /* [M, 25600] BF16 (kv_is_f32=0) or FP32 (kv_is_f32=1) from wkv */
    const float    *gw;         /* [4, 5120] FP32 pre-multiplied q_weight * k_weight */
    const uint8_t  *token_mask; /* [M] optional uint8_t mask (NULL = all active; 0 = gate=0 pass-through) */
    uint16_t       *s_out;      /* [M, 4, 5120] BF16 output (safe for in-place s_out == s_in) */
    uint32_t        M;          /* number of tokens; grid_x = M * 4 */
    uint32_t        kv_is_f32;  /* 0 = BF16 kv, 1 = FP32 kv */
    uint32_t        flags;      /* reserved (0) */
    uint32_t        _pad[3];
} Dsv41EngramGateArgs;

DSV41_ENGRAM_STATIC_ASSERT(sizeof(Dsv41EngramGateArgs) == 64, engram_gate_args_size);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGateArgs, s_out) == 32, engram_gate_args_s_out_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGateArgs, M) == 40, engram_gate_args_M_off);
DSV41_ENGRAM_STATIC_ASSERT(offsetof(Dsv41EngramGateArgs, kv_is_f32) == 44, engram_gate_args_kv_is_f32_off);

/* ---- Host Helper Prototypes (freestanding C99, nm -u clean: dsv41_engram_host.c) ---- */
#ifndef __AMDGCN__

static inline void dsv41_engram_state_init(Dsv41EngramState *state) {
    state->history[0] = DSV41_ENGRAM_DEAD_TOKEN;
    state->history[1] = DSV41_ENGRAM_DEAD_TOKEN;
    state->history[2] = DSV41_ENGRAM_DEAD_TOKEN;
    state->_pad = 0;
}

static inline uint32_t dsv41_engram_gather_wgs(uint32_t M) {
    return M * DSV41_ENGRAM_N_COLS;
}

static inline uint32_t dsv41_engram_gate_wgs(uint32_t M) {
    return M * DSV41_ENGRAM_HC_MULT;
}

/* Initialize layer 1 or layer 14 Engram primes, offsets, and odd multipliers.
 * Returns 0 on success, -1 on invalid arguments. */
int dsv41_engram_init_spec(int layer_id, int32_t pad_id, Dsv41EngramSpec *spec);

/* Non-destructive rolling XOR hash for M compressed tokens (safe for speculative
 * M=6 verify without mutating state->history[3]).
 * comp_tokens[m] == -1 acts as DEAD lookback barrier.
 * Writes [M, 24] int32_t row IDs into row_ids_out. Returns 0 on success, -1 on error. */
int dsv41_engram_hash_batch(const Dsv41EngramSpec *spec,
                            const Dsv41EngramState *state,
                            const int32_t *comp_tokens,
                            uint32_t M,
                            int32_t *row_ids_out);

/* Same as dsv41_engram_hash_batch, writing int64_t[M, 24] row IDs. */
int dsv41_engram_hash_batch_i64(const Dsv41EngramSpec *spec,
                                const Dsv41EngramState *state,
                                const int32_t *comp_tokens,
                                uint32_t M,
                                int64_t *row_ids_out);

/* Exact speculative commit/rollback: advances state->history[0..2] by n_accepted
 * tokens from comb = [old_history[0..2], comp_tokens[0..M-1]] (0 <= n_accepted <= M).
 * Returns 0 on success, -1 on invalid arguments. */
int dsv41_engram_commit(Dsv41EngramState *state,
                        const int32_t *comp_tokens,
                        uint32_t M,
                        uint32_t n_accepted);

/* Pre-multiply BF16 q_weight [4, 5120] * BF16 k_weight [4, 5120] -> FP32 gw [4, 5120]. */
void dsv41_engram_premultiply_gw(const uint16_t *q_w,
                                 const uint16_t *k_w,
                                 float *gw_out);

/* Fast CPU host gather from pinned table into [M, 6144] E4M3 + [M, 192] UE8M0.
 * Handles row_id < 0 or row_id >= total_rows as 0x00 data + 127 neutral scale.
 * Rejects any 0xFF scale byte in valid rows (returns -2). Returns 0 on success, -1 on bad args. */
int dsv41_engram_cpu_gather(const Dsv41EngramGatherArgs *args);

/* Exact FP32/BF16 CPU reference for k_dsv41_engram_gate.
 * Safe for BOTH in-place (s_out == s_in) and out-of-place (s_out != s_in). */
void dsv41_engram_gate_cpu_ref(const Dsv41EngramGateArgs *args);

#endif /* !__AMDGCN__ */

#ifdef __cplusplus
}
#endif

#endif /* DSV41_ENGRAM_ABI_H */
