// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* ============================================================================
 * arch/gfx1250/engines/dsv41_flash/kernels/dsv41_moe_abi.h
 * DeepSeek-V4.1-Flash TP4 Routed MoE W4A8 Small-M Kernel ABI (C99)
 * Lockstep mirror of dsv41_moe_abi.inc — verified by static assertions & tests.
 *
 * Supports:
 *   - Backbone layers L0..L39: E=384, top_k=6, H=5120, I_local=576 (M=6,12,24,48,96)
 *   - DSpark draft layers L40..L42: E=128, top_k=3, H=5120, I_local=576 (M=5..80)
 *   - Both unpadded K=576 (w2_row_bytes=288, w2_s_row_bytes=18) and
 *     padded K=640 (w2_row_bytes=320, w2_s_row_bytes=20) DN variants.
 * ============================================================================ */

#ifndef DSV41_MOE_ABI_H
#define DSV41_MOE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Core Tile & ABI Constants --- */
#define DSV41_MOE_M_TILE                16U
#define DSV41_MOE_GU_N_TILE             32U     /* 1 Wave32 = 32 cols = 1 MXFP8 scale block */
#define DSV41_MOE_DN_N_TILE             64U     /* 1 Wave32 = 64 cols (2 passes x 32 cols) */
#define DSV41_MOE_K_TILE                128U
#define DSV41_MOE_SCALE_GROUP           32U
#define DSV41_MOE_MAX_M                 96U
#define DSV41_MOE_MAX_TOPK              6U
#define DSV41_MOE_MAX_PICKS             (DSV41_MOE_MAX_M * DSV41_MOE_MAX_TOPK) /* 576 */
#define DSV41_MOE_TASKS_OVERFLOW        0xFFFFFFFFU /* router overflow sentinel -> 0 writes */

/* --- Task flags bit definitions (Dsv41MoeTask.flags at +0x0C) --- */
#define DSV41_MOE_TASK_FLAG_SHARED_FP8  (1U << 0) /* FP8 x FP8 shared-expert task (E2-1 v4 PL_FUSE_SHARED) */

/* --- GU flags bit definitions --- */
#define DSV41_MOE_GU_FLAG_PAD_K640      (1U << 0) /* zero cols 576..639 & write 127 to scales 18..19 */

/* --- DN output modes --- */
#define DSV41_MOE_DN_OUT_PICK_F32       0U      /* deterministic out[pick * H + col] as F32 */
#define DSV41_MOE_DN_OUT_PICK_BF16      1U      /* deterministic out[pick * H + col] as BF16 */
#define DSV41_MOE_DN_OUT_ATOMIC_F32     2U      /* atomic_add_f32 into out[tok * H + col] */
#define DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH 3U     /* atomic_add_f32 + fused last-arriver Lamport AR push */

/* --- DN Mode 3 push_flags bit definitions --- */
#define DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER (1U << 0) /* zero out_f32 & non-null push_add2_ptr after read */

/* --- Compact Active-Expert Task Descriptor (208 bytes, 16-byte aligned) ---
 * Zero idle experts are emitted. Each active expert with count <= 16 produces
 * exactly 1 task (weights read ONCE across all tokens routed to it); hot
 * experts with count > 16 split into ceil(count / 16) chunks in ascending
 * deterministic (tok_idx, k_slot) order.
 */
typedef struct Dsv41MoeTask {
    uint32_t expert_id;                 /* +0x00: expert index 0..E-1 */
    uint32_t n_toks;                    /* +0x04: valid tokens in chunk (1..16) */
    uint32_t slot_id;                   /* +0x08: dense task index 0..n_tasks-1 */
    uint32_t flags;                     /* +0x0C: reserved / hint (0) */
    uint32_t tok_indices[16];           /* +0x10..+0x4F: token row [0..M-1], pad=tok_indices[0] */
    float    tok_weights[16];           /* +0x50..+0x8F: routing weight, pad=0.0f */
    uint32_t pick_indices[16];          /* +0x90..+0xCF: flat pick slot tok*top_k+k, pad=0 */
} Dsv41MoeTask;

typedef char dsv41_moe_task_size_check_t[(sizeof(Dsv41MoeTask) == 208) ? 1 : -1];

/* --- Stage-1 GU Kernarg Struct (112 bytes, 16-byte aligned) --- */
typedef struct Dsv41MoeGuArgs {
    uint64_t x_fp8;                     /* +0x00: [M, H] u8 E4M3FN */
    uint64_t x_scale;                   /* +0x08: [M, H/32] u8 UE8M0 */
    uint64_t w1_fp4;                    /* +0x10: [E, I_local, H/2] u8 (exp_w_stride) */
    uint64_t w1_scale;                  /* +0x18: [E, I_local, H/32] u8 (exp_s_stride) */
    uint64_t w3_fp4;                    /* +0x20: [E, I_local, H/2] u8 (exp_w_stride) */
    uint64_t w3_scale;                  /* +0x28: [E, I_local, H/32] u8 (exp_s_stride) */
    uint64_t task_list;                 /* +0x30: const Dsv41MoeTask[n_tasks] */
    uint64_t out_mid_fp8;               /* +0x38: [n_tasks, 16, mid_k_stride] u8 E4M3FN */
    uint64_t out_mid_scale;             /* +0x40: [n_tasks, 16, mid_s_stride] u8 UE8M0 */
    uint32_t n_tasks;                   /* +0x48: active task count */
    uint32_t H;                         /* +0x4C: hidden dim = 5120 */
    uint32_t I_local;                   /* +0x50: local inter dim = 576 */
    uint32_t mid_k_stride;              /* +0x54: 640 (padded) or 576 (unpadded) */
    uint32_t mid_s_stride;              /* +0x58: 20 (padded) or 18 (unpadded) */
    uint32_t exp_w_stride;              /* +0x5C: expert weight byte stride */
    uint32_t exp_s_stride;              /* +0x60: expert scale byte stride */
    uint32_t flags;                     /* +0x64: DSV41_MOE_GU_FLAG_* */
    uint64_t n_tasks_ptr;               /* +0x68: optional device ptr to u32 active n_tasks (0 = use n_tasks) */
} Dsv41MoeGuArgs;

typedef char dsv41_moe_gu_args_size_check_t[(sizeof(Dsv41MoeGuArgs) == 112) ? 1 : -1];

/* --- Stage-2 DN Kernarg Struct (176 bytes, 16-byte aligned) --- */
typedef struct Dsv41MoeDnArgs {
    uint64_t mid_fp8;                   /* +0x00: [n_tasks, 16, mid_k_stride] u8 E4M3FN */
    uint64_t mid_scale;                 /* +0x08: [n_tasks, 16, mid_s_stride] u8 UE8M0 */
    uint64_t w2_fp4;                    /* +0x10: [E, H, w2_row_bytes] u8 (exp_w_stride) */
    uint64_t w2_scale;                  /* +0x18: [E, H, w2_s_row_bytes] u8 (exp_s_stride) */
    uint64_t task_list;                 /* +0x20: const Dsv41MoeTask[n_tasks] */
    uint64_t out_ptr;                   /* +0x28: [M*top_k, H] f32/bf16 or [M, H] f32 */
    uint32_t n_tasks;                   /* +0x30: active task count */
    uint32_t H;                         /* +0x34: output dim N = 5120 */
    uint32_t I_local;                   /* +0x38: logical K = 576 */
    uint32_t mid_k_stride;              /* +0x3C: 640 or 576 */
    uint32_t mid_s_stride;              /* +0x40: 20 or 18 */
    uint32_t exp_w_stride;              /* +0x44: expert weight byte stride */
    uint32_t exp_s_stride;              /* +0x48: expert scale byte stride */
    uint32_t out_mode;                  /* +0x4C: DSV41_MOE_DN_OUT_* */
    uint32_t w2_row_bytes;              /* +0x50: 288 (K576) or 320 (K640) */
    uint32_t w2_s_row_bytes;            /* +0x54: 18 (K576) or 20 (K640) */
    uint64_t n_tasks_ptr;               /* +0x58: optional device ptr to u32 active n_tasks (0 = use n_tasks) */
    /* --- E2-1 v3 Fused Lamport AR Push Epilogue (Mode 3 only; ignored in Modes 0..2) --- */
    uint64_t push_add2_ptr;             /* +0x60: optional second F32 [M, H] partial (e.g. shared_dn; 0 = none) */
    uint64_t push_counters_ptr;         /* +0x68: [H/64] u32 device arrival counters (init 0, self-resetting) */
    uint64_t push_err_ptr;              /* +0x70: optional u32* sticky error (written 1 SCOPE_SYS on 0/overflow) */
    uint64_t push_dst[4];               /* +0x78..+0x97: up to 4 TP4 ranks' Lamport inbox slot bases (u32*) */
    uint32_t push_n_dst;                /* +0x98: number of Lamport destination ranks (1..4) */
    uint32_t push_flags;                /* +0x9C: DSV41_MOE_DN_PUSH_FLAG_* */
    uint32_t push_M;                    /* +0xA0: active token count M (1..96) */
    uint32_t push_dst_ld;               /* +0xA4: destination row stride in BF16 elems (0 = H = 5120) */
    uint64_t _push_pad;                 /* +0xA8: 8-byte alignment pad -> 176 B total */
} Dsv41MoeDnArgs;

/* C99 + C11-compatible compile-time assertion helper */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define DSV41_MOE_STATIC_ASSERT(cond, name) _Static_assert((cond), #name)
#else
#define DSV41_MOE_STATIC_ASSERT(cond, name) typedef char dsv41_moe_sa_##name[(cond) ? 1 : -1]
#endif

typedef char dsv41_moe_dn_args_size_check_t[(sizeof(Dsv41MoeDnArgs) == 176) ? 1 : -1];

/* --- E2-1 v4 (PL_FUSE_SHARED) Additive Implicit Shared-Expert Kernarg Structs ---
 * ZERO router ABI change: tasks[] holds ONLY the n_tasks routed tasks.
 * When sh_M > 0 (1..96), n_sh = (sh_M + 15) / 16 implicit FP8 shared-expert chunks
 * are appended at task_id = n_tasks .. n_tasks + n_sh - 1 (ZERO read of tasks[]!):
 *   - c = task_id - n_tasks, tok_base = c * 16, n_toks = min(16, sh_M - tok_base)
 *   - tok_indices[r] = (r < n_toks) ? (tok_base + r) : tok_base
 *   - tok_weights[r] = (r < n_toks) ? 1.0f : 0.0f
 *   - slot_id = task_id (uses B_MOE_ACT slots [n_tasks .. n_tasks + n_sh - 1])
 *   - DN Mode 3 arrival count = n_tasks + n_sh (last arriver pushes routed+shared!).
 *   - On n_tasks == 0 || n_tasks == 0xFFFFFFFF: preserves exact error-guard path.
 *
 * Weight layout uses raw checkpoint row-major FP8 + 32x32 UE8M0 block scales
 * (ZERO special packing required):
 *   - sh_w1_ptr  : [I_local=576, H=5120] u8 E4M3FN row-major
 *   - sh_w1s_ptr : [I_local/32=18, H/32=160] u8 UE8M0 (32x32 block scales)
 *   - sh_w3_ptr  : [I_local=576, H=5120] u8 E4M3FN row-major
 *   - sh_w3s_ptr : [I_local/32=18, H/32=160] u8 UE8M0 (32x32 block scales)
 *   - sh_w2_ptr  : [H=5120, 640] u8 E4M3FN row-major (K=576 zero-padded to 640)
 *   - sh_w2s_ptr : [H/32=160, 20] u8 UE8M0 (32x32 block scales, cols 18..19 = 127, NEVER 0xFF)
 */
typedef struct Dsv41MoeGuSharedArgs {
    Dsv41MoeGuArgs base;                /* +0x00..+0x6F (112 B) */
    uint64_t       sh_w1_ptr;           /* +0x70: [576, 5120] u8 E4M3FN row-major */
    uint64_t       sh_w1s_ptr;          /* +0x78: [18, 160] u8 UE8M0 (32x32 scales) */
    uint64_t       sh_w3_ptr;           /* +0x80: [576, 5120] u8 E4M3FN row-major */
    uint64_t       sh_w3s_ptr;          /* +0x88: [18, 160] u8 UE8M0 (32x32 scales) */
    uint32_t       sh_M;                /* +0x90: 0 = disabled; 1..96 = active token count M */
    uint32_t       _sh_pad[3];          /* +0x94..+0x9F: 16-byte alignment pad -> 160 B total */
} Dsv41MoeGuSharedArgs;

DSV41_MOE_STATIC_ASSERT(sizeof(Dsv41MoeGuSharedArgs) == 160, gu_sh_size_160);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, base) == 0x00, gu_sh_base_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, sh_w1_ptr) == 0x70, gu_sh_w1_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, sh_w1s_ptr) == 0x78, gu_sh_w1s_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, sh_w3_ptr) == 0x80, gu_sh_w3_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, sh_w3s_ptr) == 0x88, gu_sh_w3s_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeGuSharedArgs, sh_M) == 0x90, gu_sh_m_off);

typedef struct Dsv41MoeDnSharedArgs {
    Dsv41MoeDnArgs base;                /* +0x00..+0xAF (176 B) */
    uint64_t       sh_w2_ptr;           /* +0xB0: [5120, 640] u8 E4M3FN row-major (K576 pad->640) */
    uint64_t       sh_w2s_ptr;          /* +0xB8: [160, 20] u8 UE8M0 (32x32 scales, cols 18..19=127) */
    uint32_t       sh_M;                /* +0xC0: 0 = disabled; 1..96 = active token count M */
    uint32_t       _sh_pad[3];          /* +0xC4..+0xCF: 16-byte alignment pad -> 208 B total */
} Dsv41MoeDnSharedArgs;

DSV41_MOE_STATIC_ASSERT(sizeof(Dsv41MoeDnSharedArgs) == 208, dn_sh_size_208);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeDnSharedArgs, base) == 0x00, dn_sh_base_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeDnSharedArgs, sh_w2_ptr) == 0xB0, dn_sh_w2_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeDnSharedArgs, sh_w2s_ptr) == 0xB8, dn_sh_w2s_off);
DSV41_MOE_STATIC_ASSERT(offsetof(Dsv41MoeDnSharedArgs, sh_M) == 0xC0, dn_sh_m_off);

/* --- Host Dispatch & Bit-Accurate CPU Reference API (dsv41_moe_dispatch.c) --- */

/* Compact active-expert task-list builder.
 * Inputs:
 *   topk_ids     : [M, top_k] int32 expert indices in [0, n_experts - 1]
 *   topk_weights : [M, top_k] float routing weights
 *   M            : batch rows (e.g. 6, 12, 24, 48, 96 or DSpark 5, 10, 40)
 *   top_k        : experts per token (6 backbone, 3 DSpark)
 *   n_experts    : total experts (384 backbone, 128 DSpark)
 *   tasks_out    : caller buffer of capacity max_tasks
 *   max_tasks    : capacity of tasks_out (at least min(M * top_k, n_experts + (M*top_k)/16))
 * Returns number of active tasks written (>= 0), or -1 on invalid input / overflow.
 */
int dsv41_moe_build_tasks(
    const int32_t *topk_ids,
    const float   *topk_weights,
    uint32_t       M,
    uint32_t       top_k,
    uint32_t       n_experts,
    Dsv41MoeTask  *tasks_out,
    uint32_t       max_tasks,
    uint32_t      *out_active_experts
);

/* Extended task-list builder: when emit_shared != 0, appends ceil(M / 16)
 * DSV41_MOE_TASK_FLAG_SHARED_FP8 tasks covering all tokens 0..M-1 with
 * tok_weights[i] = 1.0f (active) and 0.0f (pad).
 */
int dsv41_moe_build_tasks_ex(
    const int32_t *topk_ids,
    const float   *topk_weights,
    uint32_t       M,
    uint32_t       top_k,
    uint32_t       n_experts,
    Dsv41MoeTask  *tasks_out,
    uint32_t       max_tasks,
    uint32_t      *out_active_experts,
    int            emit_shared
);

/* Tight exact worst-case upper bound on active M_TILE=16 tasks for zero-host-sync
 * grid launches (grid_tasks = dsv41_moe_max_tasks(M, top_k, E), actual count in *n_tasks_ptr):
 *   P = M * top_k, U = min(E, P), max_tasks = U + (P - U) / 16.
 *   Examples: (6,6,384)->36, (96,6,384)->396, (96,3,128)->138.
 */
static inline uint32_t dsv41_moe_max_tasks(uint32_t M, uint32_t top_k, uint32_t E) {
    if (M == 0U || top_k == 0U || E == 0U) {
        return 0U;
    }
    uint32_t P = M * top_k;
    uint32_t U = (E < P) ? E : P;
    return U + (P - U) / DSV41_MOE_M_TILE;
}

/* Tight exact worst-case upper bound including ceil(M / 16) FP8 shared-expert tasks:
 *   Examples: (6,6,384)->37, (16,6,384)->97, (96,6,384)->402, (96,3,128)->144.
 */
static inline uint32_t dsv41_moe_max_tasks_shared(uint32_t M, uint32_t top_k, uint32_t E) {
    if (M == 0U) {
        return 0U;
    }
    return dsv41_moe_max_tasks(M, top_k, E) + (M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
}

/* Exported C helpers (libdsv41_moe.{a,so}) mirroring dsv41_moe_max_tasks[_shared](). */
uint32_t dsv41_moe_max_tasks_bound(uint32_t M, uint32_t top_k, uint32_t E);
uint32_t dsv41_moe_max_tasks_shared_bound(uint32_t M, uint32_t top_k, uint32_t E);

/* Compute grid_x (threads) for GU and DN launches (block_x = 32). */
uint32_t dsv41_moe_gu_grid_threads(uint32_t n_tasks, uint32_t I_local);
uint32_t dsv41_moe_dn_grid_threads(uint32_t n_tasks, uint32_t H);

/* Bit-accurate CPU reference simulating the exact gfx1250 W4A8 GU kernel:
 *   - 2-K-step (256-elem) WMMA accumulation with V_PERM_B32(0x03010200) scale layout
 *   - clamped SwiGLU (gate <= 10.0f, up in [-10.0f, 10.0f]) * route_weight -> BF16 RNE
 *   - exact g=32 UE8M0 MXFP8 quantization (amax >= 1e-4, max=448.0)
 *   - optional K=640 zero-padding + neutral scale 127 when flags & DSV41_MOE_GU_FLAG_PAD_K640
 */
int dsv41_moe_gu_w4a8_cpu_ref(const Dsv41MoeGuArgs *args);

/* Bit-accurate CPU reference simulating the exact gfx1250 W4A8 DN kernel:
 *   - k640_mode == 0: unpadded K=576 (4 full K=128 tiles + 1 half K=64 tile with zeroed upper half)
 *   - k640_mode == 1: padded K=640 (5 full K=128 tiles)
 *   - supports all four out_mode values (PICK_F32, PICK_BF16, ATOMIC_F32, ATOMIC_F32_PUSH)
 */
int dsv41_moe_dn_w4a8_cpu_ref(const Dsv41MoeDnArgs *args, int k640_mode);

/* E2-1 v4 (PL_FUSE_SHARED) CPU references: handle both routed W4A8 tasks
 * (flags == 0) and shared-expert FP8xFP8 tasks (flags & DSV41_MOE_TASK_FLAG_SHARED_FP8).
 */
int dsv41_moe_gu_w4a8_sh_cpu_ref(const Dsv41MoeGuSharedArgs *args);
int dsv41_moe_dn_w4a8_sh_cpu_ref(const Dsv41MoeDnSharedArgs *args, int k640_mode);

/* Deterministic route-sum reducer: reduces per-pick partials [M * top_k, H]
 * (either F32 or BF16 depending on is_bf16) into F32 [M, H] partial sum (and
 * optionally adds shared_f32 [M, H] and rounds to BF16).
 */
void dsv41_moe_reduce_picks_cpu(
    const void *partials,
    int         is_bf16,
    uint32_t    M,
    uint32_t    top_k,
    uint32_t    H,
    float      *out_f32
);

/* Quantize F32 [M, K] -> MXFP8 E4M3FN [M, K] + UE8M0 [M, K/32] (exact E1 window mode). */
void dsv41_mxfp8_quant_rows_cpu(
    const float *x_f32,
    uint32_t     M,
    uint32_t     K,
    uint8_t     *out_fp8,
    uint8_t     *out_scale
);

/* Exact BF16 RNE rounding helper (F32 -> F32 with lower 16 bits zeroed). */
float dsv41_bf16_rne_f32(float x);

/* Exact canonical BF16 RNE helper for Lamport AR push (-0.0 [0x8000] -> +0.0 [0x0000]). */
uint16_t dsv41_bf16_canon_u16(float x);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_MOE_ABI_H */
