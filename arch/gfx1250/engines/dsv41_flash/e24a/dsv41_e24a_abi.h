/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24a/dsv41_e24a_abi.h
 * DeepSeek-V4.1-Flash E2-4a Kernel Argument ABI & Host Helpers
 *
 * Covers 6 gfx1250 Plasm kernels:
 *   1. k_dsv41_dual_qkv_prep     (wqkv_a -> q_norm MXFP8 + kv_norm+RoPE SWA scatter)
 *   2. k_dsv41_q_rope_pack       (wq_b -> RoPE + MXFP8 Q for k_dsv41_attn_a8w8_h16)
 *   3. k_dsv41_csa2_compress     (Ratio-2/1 CSA2 -> pre-RoPE BF16 latent + post-YaRN MXFP8 KV)
 *   4. k_dsv41_inv_rope_pack     (attn_out -> inverse RoPE + MXFP8 token-major wo_a_x)
 *   5. k_dsv41_shared_swiglu_pad (shared_gate_up -> clamped SwiGLU + MXFP8 + K=576->640 pad)
 *   6. k_dsv41_bf16_to_mxfp8     (generic 1x32 MXFP8 quantizer + optional K->Kp neutral-127 pad)
 *
 * Alignment & format contracts (verified against @cdx dsv41_index_q.h / dsv41_index_key.h
 * and @cde mla_prefill_kargs.h / dsv41_gemm_mxfp8.cu):
 *   - rot table:   [max_pos, 32, 2] FP32 interleaved (cos_i, sin_i), 256 B/pos, >= 8B aligned
 *   - qr_x:        [M, 1280] E4M3FN, >= 16B aligned
 *   - qr_xs:       [M, 40]   UE8M0,  >= 4B aligned, active codes in [105, 254] (1e-4 floor, never 0xFF);
 *                                   K-tail pad cols use neutral 127 + 0x00 bytes
 *   - latent_bf16: [n_emit, 512] BF16 pre-RoPE normalized latent, >= 32B aligned, stride 1024 B
 * ============================================================================ */

#ifndef DSV41_E24A_ABI_H
#define DSV41_E24A_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Geometry & Numerical Constants ---- */
#define DSV41_E24A_Q_LORA_DIM       1280U
#define DSV41_E24A_KV_DIM           512U
#define DSV41_E24A_QKV_A_DIM        1792U
#define DSV41_E24A_HEAD_DIM         512U
#define DSV41_E24A_ROPE_DIM         64U
#define DSV41_E24A_ROPE_HALF        32U
#define DSV41_E24A_ROPE_START       448U
#define DSV41_E24A_TP4_HEADS        16U
#define DSV41_E24A_WO_A_GROUPS      2U
#define DSV41_E24A_WO_A_GROUP_DIM   4096U
#define DSV41_E24A_SHARED_INTER     576U
#define DSV41_E24A_SHARED_INTER_PAD 640U
#define DSV41_E24A_QUANT_BLK        32U
#define DSV41_E24A_SWA_PAGE_TOKS    16U

#define DSV41_E24A_BLOCK_X          128U

#define DSV41_E24A_RMS_EPS_F32          1e-20f
#define DSV41_E24A_SWIGLU_LIMIT_F32     10.0f
#define DSV41_E24A_MXFP8_AMAX_FLOOR_F32 1e-4f
#define DSV41_E24A_E8M0_FLOOR_CODE      105U /* active all-zero block scale from max(0, 1e-4)/448 */
#define DSV41_E24A_E8M0_ZERO_CODE       127U /* neutral pad scale for K-tail cols (576..639, K..Kp-1) */
#define DSV41_E24A_E8M0_MIN_CODE        1U
#define DSV41_E24A_E8M0_MAX_CODE        254U

/* Required buffer alignments (bytes) */
#define DSV41_E24A_ALIGN_ROT        8U
#define DSV41_E24A_ALIGN_FP8        16U
#define DSV41_E24A_ALIGN_SCALE      4U
#define DSV41_E24A_ALIGN_LATENT     32U

/* Flags */
#define DSV41_E24A_FLAG_DIRECT_PHYS_ROW (1U << 0) /* dual_qkv_prep: swa_pids[m] is direct phys_row */
#define DSV41_E24A_FLAG_ROUND_BF16      (1U << 0) /* bf16_to_mxfp8: round FP32->BF16 before quant */
#define DSV41_E24A_FLAG_ZERO_SRC        (1U << 1) /* dual_qkv_prep, q_rope_pack, shared_swiglu_pad, bf16_to_mxfp8:
                                                   * when in_bf16==0 (FP32 input), zero each read FP32 input element
                                                   * (0.0f / 0x00000000) in-place AFTER reading it into registers.
                                                   * Ignored when in_bf16!=0 (BF16 inputs are never modified). */

/* ---- Static Assert Helper (C99/C11/C++/HIP) ---- */
#if defined(__cplusplus)
#define DSV41_E24A_STATIC_ASSERT(cond, name) static_assert((cond), #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define DSV41_E24A_STATIC_ASSERT(cond, name) _Static_assert((cond), #name)
#else
#define DSV41_E24A_STATIC_ASSERT(cond, name) typedef char dsv41_e24a_sa_##name[(cond) ? 1 : -1]
#endif

/* ---- 1. k_dsv41_dual_qkv_prep (grid_x = 2 * M, block_x = 128) ---- */
typedef struct Dsv41DualQkvPrepArgs {
    const void     *wqkv_a_out;    /* [M, ld_in] FP32 (in_bf16=0) or BF16 (in_bf16=1) */
    const uint16_t *q_norm_w;      /* [1280] BF16 */
    const uint16_t *kv_norm_w;     /* [512] BF16 */
    const float    *rot;           /* [max_pos, 32, 2] FP32 (cos, sin), 8B-aligned */
    const uint32_t *pos;           /* [M] token positions */
    const uint32_t *swa_pids;      /* [n_pages] SWA page IDs (or [M] phys_row if FLAG_DIRECT_PHYS_ROW) */
    uint8_t        *qr_x;          /* [M, 1280] E4M3FN, 16B-aligned */
    uint8_t        *qr_xs;         /* [M, 40] UE8M0, 4B-aligned */
    uint8_t        *swa_kv_ptr;    /* [total_swa_rows, 512] E4M3FN, 16B-aligned */
    uint8_t        *swa_kv_sc_ptr; /* [total_swa_rows, 16] UE8M0, 4B-aligned */
    uint32_t        M;             /* number of tokens; grid_x = 2 * M */
    uint32_t        ld_in;         /* row stride in elements (0 => 1792) */
    uint32_t        in_bf16;       /* 0 = FP32, 1 = BF16 */
    uint32_t        flags;         /* DSV41_E24A_FLAG_DIRECT_PHYS_ROW | DSV41_E24A_FLAG_ZERO_SRC */
} Dsv41DualQkvPrepArgs;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41DualQkvPrepArgs) == 96, dual_qkv_prep_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41DualQkvPrepArgs, M) == 80, dual_qkv_prep_args_M_off);

/* ---- 2. k_dsv41_q_rope_pack (grid_x = M * H, block_x = 128) ---- */
typedef struct Dsv41QRopePackArgs {
    const void     *q_in;          /* [M, H, 512] FP32 or BF16 (wq_b output) */
    const float    *rot;           /* [max_pos, 32, 2] FP32 (cos, sin), 8B-aligned */
    const uint32_t *pos;           /* [M] token positions */
    uint8_t        *q_ptr;         /* [M, H, 512] E4M3FN, 16B-aligned */
    uint8_t        *q_sc_ptr;      /* [M, H, 16] UE8M0, 4B-aligned */
    uint32_t        M;             /* number of tokens */
    uint32_t        H;             /* number of heads (0 => 16) */
    uint32_t        ld_in_m;       /* input token stride in elements (0 => H * 512) */
    uint32_t        in_bf16;       /* 0 = FP32, 1 = BF16 */
    uint32_t        flags;         /* DSV41_E24A_FLAG_ZERO_SRC (when in_bf16==0) */
    uint32_t        _pad;
} Dsv41QRopePackArgs;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41QRopePackArgs) == 64, q_rope_pack_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41QRopePackArgs, M) == 40, q_rope_pack_args_M_off);

/* ---- 3. k_dsv41_csa2_compress (grid_x = n_emit + n_tails, block_x = 128) ---- */
typedef struct Dsv41Csa2Emit {
    int32_t  idx0;      /* >= 0: row in batch v_in/g_in; < 0: -(slot + 1) in prev_v_in/prev_g_in */
    int32_t  idx1;      /* Ratio-2: row in batch v_in/g_in (ignored for Ratio-1) */
    uint32_t cpos;      /* group origin position for YaRN RoPE lookup */
    uint32_t phys_row;  /* destination physical row in comp_kv_ptr / comp_kv_sc_ptr */
} Dsv41Csa2Emit;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41Csa2Emit) == 16, csa2_emit_size);

typedef struct Dsv41Csa2Tail {
    uint32_t src_idx;   /* unpaired trailing row index in batch v_in / g_in */
    uint32_t dst_slot;  /* request partial state slot index in prev_v_out / prev_g_out */
} Dsv41Csa2Tail;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41Csa2Tail) == 8, csa2_tail_size);

typedef struct Dsv41Csa2CompressArgs {
    const void          *v_in;          /* [M, 512] FP32 or BF16 (comp_wkv output) */
    const void          *g_in;          /* [M, 512] FP32 or BF16 (comp_wgate output; NULL for Ratio-1) */
    const float         *prev_v_in;     /* [n_slots, 512] FP32 saved partial v (NULL if unused) */
    const float         *prev_g_in;     /* [n_slots, 512] FP32 saved partial g (NULL if unused) */
    float               *prev_v_out;    /* [n_slots, 512] FP32 odd-tail v save dst (NULL if n_tails==0) */
    float               *prev_g_out;    /* [n_slots, 512] FP32 odd-tail g save dst (NULL if n_tails==0) */
    const uint16_t      *comp_norm_w;   /* [512] BF16 */
    const float         *rot;           /* [max_pos, 32, 2] FP32 YaRN (cos, sin), 8B-aligned */
    const Dsv41Csa2Emit *emit_table;    /* [n_emit] pairing & scatter table */
    const Dsv41Csa2Tail *tail_table;    /* [n_tails] optional odd-tail save table */
    uint16_t            *latent_bf16;   /* [n_emit, 512] BF16 pre-RoPE normalized latent, 32B-aligned */
    uint8_t             *comp_kv_ptr;   /* [total_comp_rows, 512] E4M3FN post-RoPE, 16B-aligned */
    uint8_t             *comp_kv_sc_ptr;/* [total_comp_rows, 16] UE8M0, 4B-aligned */
    uint32_t             n_emit;        /* number of emitted compressed rows */
    uint32_t             n_tails;       /* number of odd-tail saves; grid_x = n_emit + n_tails */
    uint32_t             ratio;         /* 2 (L2, L8, L14) or 1 (L20) */
    uint32_t             v_in_bf16;     /* 0 = FP32 v_in, 1 = BF16 v_in */
    uint32_t             g_in_bf16;     /* 0 = FP32 g_in, 1 = BF16 g_in */
    uint32_t             flags;         /* reserved (0) */
} Dsv41Csa2CompressArgs;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41Csa2CompressArgs) == 128, csa2_compress_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41Csa2CompressArgs, n_emit) == 104, csa2_compress_args_nemit_off);

/* ---- 4. k_dsv41_inv_rope_pack (grid_x = M * H, block_x = 128) ---- */
typedef struct Dsv41InvRopePackArgs {
    const void     *attn_out;      /* [M, H, 512] BF16 (or FP32 if in_f32=1) */
    const float    *rot;           /* [max_pos, 32, 2] FP32 forward (cos, sin), 8B-aligned */
    const uint32_t *pos;           /* [M] token positions */
    uint8_t        *wo_a_x;        /* [M, 2, 4096] E4M3FN token-major (ldx=8192, x_g=4096), 16B-aligned */
    uint8_t        *wo_a_xs;       /* [M, 2, 128] UE8M0 token-major (ldxs=256, xs_g=128), 4B-aligned */
    uint32_t        M;             /* number of tokens */
    uint32_t        H;             /* number of heads (0 => 16) */
    uint32_t        ld_in_m;       /* input token stride in elements (0 => H * 512) */
    uint32_t        in_f32;        /* 0 = BF16 (default), 1 = FP32 */
    uint32_t        flags;         /* reserved (0) */
    uint32_t        _pad;
} Dsv41InvRopePackArgs;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41InvRopePackArgs) == 64, inv_rope_pack_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41InvRopePackArgs, M) == 40, inv_rope_pack_args_M_off);

/* ---- 5. k_dsv41_shared_swiglu_pad (grid_x = M, block_x = 128) ---- */
typedef struct Dsv41SharedSwigluPadArgs {
    const void *in_ptr;            /* [M, ld_in] FP32 or BF16: [gate(576), up(576)] */
    const void *up_ptr;            /* optional separate up tensor (NULL => in_ptr + up_offset) */
    uint8_t    *out_fp8;           /* [M, 640] E4M3FN (0..575 active, 576..639 = 0x00), 16B-aligned */
    uint8_t    *out_sc;            /* [M, 20] UE8M0 (0..17 active, 18..19 = 127), 4B-aligned */
    uint32_t    M;                 /* number of tokens; grid_x = M */
    uint32_t    ld_in;             /* row stride in elements (0 => 1152) */
    uint32_t    up_offset;         /* offset to up in elements when up_ptr==NULL (0 => 576) */
    uint32_t    in_bf16;           /* 0 = FP32, 1 = BF16 */
    float       swiglu_limit;      /* clamp limit (<= 0.0f => 10.0f) */
    uint32_t    flags;             /* DSV41_E24A_FLAG_ZERO_SRC (when in_bf16==0) */
    uint32_t    _pad[2];
} Dsv41SharedSwigluPadArgs;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41SharedSwigluPadArgs) == 64, shared_swiglu_pad_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41SharedSwigluPadArgs, M) == 32, shared_swiglu_pad_args_M_off);

/* ---- 6. k_dsv41_bf16_to_mxfp8 (grid_x = M * ((Kp + 127) / 128), block_x = 128) ---- */
typedef struct Dsv41Bf16ToMxfp8Args {
    const void *in_ptr;            /* [M, ld_in] BF16 (in_bf16=1) or FP32 (in_bf16=0) */
    uint8_t    *out_fp8;           /* [M, ld_out] E4M3FN ([0:K] active, [K:Kp] = 0x00), 16B-aligned */
    uint8_t    *out_sc;            /* [M, ld_sc] UE8M0 ([0:K/32] active, [K/32:Kp/32] = 127), 4B-aligned */
    uint32_t    M;                 /* number of rows */
    uint32_t    K;                 /* active columns (multiple of 32) */
    uint32_t    Kp;                /* padded columns (0 => K; >= K, multiple of 32) */
    uint32_t    ld_in;             /* input row stride in elements (0 => K) */
    uint32_t    ld_out;            /* output FP8 row stride in bytes (0 => Kp) */
    uint32_t    ld_sc;             /* output scale row stride in bytes (0 => Kp / 32) */
    uint32_t    in_bf16;           /* 1 = BF16, 0 = FP32 */
    uint32_t    flags;             /* DSV41_E24A_FLAG_ROUND_BF16 | DSV41_E24A_FLAG_ZERO_SRC */
    uint32_t    _pad[2];
} Dsv41Bf16ToMxfp8Args;

DSV41_E24A_STATIC_ASSERT(sizeof(Dsv41Bf16ToMxfp8Args) == 64, bf16_to_mxfp8_args_size);
DSV41_E24A_STATIC_ASSERT(offsetof(Dsv41Bf16ToMxfp8Args, M) == 24, bf16_to_mxfp8_args_M_off);

/* ---- Host Helper Prototypes (nm -u clean CPU library: dsv41_e24a_host.c) ---- */
#ifndef __AMDGCN__
/* Generate exact [max_pos, 32, 2] FP32 interleaved (cos_i, sin_i) table matching
 * @cdx E1 golden_math.py:79-92 (computed in FP64/double for inv_freq, YaRN ramp,
 * and cos/sin before casting to float32 to eliminate 1M-context powf drift):
 *   compressed == 0: plain theta = 10000 (L0, L1, DSpark L40..42)
 *   compressed != 0: YaRN theta = 160000, orig_len = 65536, factor = 16,
 *                    beta_fast = 32, beta_slow = 1 (L2..39)
 */
void dsv41_e24a_gen_rot_table(float *rot_out, uint32_t max_pos, int compressed);

/* Compute launch grid_x (number of workgroups; total threads = grid_x * 128) */
static inline uint32_t dsv41_e24a_dual_qkv_prep_wgs(uint32_t M) { return 2U * M; }
static inline uint32_t dsv41_e24a_q_rope_pack_wgs(uint32_t M, uint32_t H) { return M * (H ? H : 16U); }
static inline uint32_t dsv41_e24a_csa2_compress_wgs(uint32_t n_emit, uint32_t n_tails) { return n_emit + n_tails; }
static inline uint32_t dsv41_e24a_inv_rope_pack_wgs(uint32_t M, uint32_t H) { return M * (H ? H : 16U); }
static inline uint32_t dsv41_e24a_shared_swiglu_pad_wgs(uint32_t M) { return M; }
static inline uint32_t dsv41_e24a_bf16_to_mxfp8_wgs(uint32_t M, uint32_t Kp) { return M * ((Kp + 127U) / 128U); }

/* CPU reference implementations (bit-accurate to the GPU kernels) */
void dsv41_e24a_dual_qkv_prep_cpu(const Dsv41DualQkvPrepArgs *a);
void dsv41_e24a_q_rope_pack_cpu(const Dsv41QRopePackArgs *a);
void dsv41_e24a_csa2_compress_cpu(const Dsv41Csa2CompressArgs *a);
void dsv41_e24a_inv_rope_pack_cpu(const Dsv41InvRopePackArgs *a);
void dsv41_e24a_shared_swiglu_pad_cpu(const Dsv41SharedSwigluPadArgs *a);
void dsv41_e24a_bf16_to_mxfp8_cpu(const Dsv41Bf16ToMxfp8Args *a);
#endif

#ifdef __cplusplus
}
#endif

#endif /* DSV41_E24A_ABI_H */
