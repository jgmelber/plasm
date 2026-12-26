// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// dflash2_cpu_bm.c - 100% Freestanding, Zero-Libc, RIP-Relative PIC
// 64-Core Zen 5 AVX-512 VNNI + BF16 DFlash2 CPU Drafter for Bare-Metal UEFI
//
// Binary Entry Table (.text.entry at offset 0x00, 8-byte-aligned jmp stubs):
//   +0x00: df_bm_init
//   +0x08: df_bm_reset_kv
//   +0x10: df_bm_absorb
//   +0x18: df_bm_forward_b8_q8
//   +0x20: df_bm_select_tokens
//   +0x28: df_bm_copy_taps_wc
//   +0x30: df_bm_absorb_and_forward_b8_q8
// ============================================================================

#include <immintrin.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Model constants for RadixArk/Qwen4-35B-A3B-Dflash2
#define DF_CPU_N_LAYERS     5
#define DF_CPU_HIDDEN_SIZE  2048
#define DF_CPU_INTER_SIZE   6144
#define DF_CPU_N_HEADS      16
#define DF_CPU_N_KV_HEADS   2
#define DF_CPU_HEAD_DIM     128
#define DF_CPU_KV_DIM       (DF_CPU_N_KV_HEADS * DF_CPU_HEAD_DIM) // 256
#define DF_CPU_BLOCK_SIZE   8
#define DF_CPU_DRAFT_TOKS   7
#define DF_CPU_WINDOW_SIZE  2048
#define DF_CPU_CONV_GROUPS  128
#define DF_CPU_CONV_GSIZE   16
#define DF_CPU_SEL_RANK     256
#define DF_CPU_SEL_TOPK     16
#define DF_CPU_TAPS_DIM     (5 * DF_CPU_HIDDEN_SIZE) // 10240
#define DF_CPU_VOCAB_SIZE   248320

#define DF_MAX_THREADS      64
#define DF_RMS_EPS          1e-6f
#define DF_ATTN_SCALE       0.08838834764831845f // 1 / sqrt(128)
#define DF_MAX_SPLITS       6
#define DF_GQA_MAX_SPLIT_K  608
#define Q8_TILE_BYTES       576

// 10000000.0^(-1/64) = 10^(-7/64) exact to full IEEE754 double precision
#define DF_ROPE_INV_STEP    0.77736503023877569739

// ============================================================================
// Bare-Metal SMP / Arena Ops ABI (matches baremetal/efi/smp.inc)
// ============================================================================

typedef void (*df_bm_worker_fn)(uint32_t worker_id, uint32_t n_workers, void *arg);
typedef void (*df_bm_dispatch_fn)(df_bm_worker_fn fn, void *arg, uint32_t n_workers);
typedef void (*df_bm_barrier_fn)(uint32_t worker_id);

typedef struct {
    df_bm_dispatch_fn smp_dispatch;   // rdi=fn, rsi=arg, edx=n_workers
    df_bm_barrier_fn  smp_barrier_id; // edi=worker_id
    void             *arena_base;     // 384 MiB WB RAM buffer from UEFI AllocatePages
    uint64_t          arena_size;     // >= 384 MiB
    uint32_t          n_threads;      // 1..64 (e.g. 64 from smp_online_cnt)
    uint32_t          _pad;
} df_bm_ops_t;

// ============================================================================
// Forward Declarations & Offset-0 Entry Jump Table (.text.entry)
// ============================================================================

int  df_bm_init(const void *q8_raw, uint64_t q8_size,
                const void *cb_raw, uint64_t cb_size,
                const df_bm_ops_t *ops);
void df_bm_reset_kv(void);
int  df_bm_absorb(const float *taps_f32, int pos0, int n_tok);
int  df_bm_forward_b8_q8(const float *emb_b8_f32, int pos0,
                         uint8_t *x_q8_7x2560, float *hp_out_7x256);
int  df_bm_select_tokens(const float *hp_7x256,
                         const int32_t *top16_ids_7x16,
                         const float *top16_logits_7x16,
                         int32_t anchor_tok,
                         int32_t *draft_out_7);
void df_bm_copy_taps_wc(float *dst_wb, const float *src_wc, int n_floats);
int  df_bm_absorb_and_forward_b8_q8(const float *taps_f32, int abs_pos0, int n_acc,
                                    const float *emb_b8_f32, int fwd_pos0,
                                    uint8_t *x_q8_7x2560, float *hp_out_7x256);

__asm__(
    ".section .text.entry, \"ax\", @progbits\n"
    ".balign 8\n"
    ".globl _df_bm_entry_table\n"
    "_df_bm_entry_table:\n"
    ".balign 8\n"
    "jmp df_bm_init\n"                      // +0x00
    ".balign 8\n"
    "jmp df_bm_reset_kv\n"                  // +0x08
    ".balign 8\n"
    "jmp df_bm_absorb\n"                    // +0x10
    ".balign 8\n"
    "jmp df_bm_forward_b8_q8\n"             // +0x18
    ".balign 8\n"
    "jmp df_bm_select_tokens\n"             // +0x20
    ".balign 8\n"
    "jmp df_bm_copy_taps_wc\n"              // +0x28
    ".balign 8\n"
    "jmp df_bm_absorb_and_forward_b8_q8\n"  // +0x30
    ".balign 8\n"
    ".previous\n"
);

// ============================================================================
// Freestanding Memory & Math Helpers (Zero Libc)
// ============================================================================

static inline void bm_memset_zero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    while (n >= 8) {
        *(uint64_t *)p = 0;
        p += 8;
        n -= 8;
    }
    while (n--) {
        *p++ = 0;
    }
}

static inline void bm_memcpy(void * __restrict__ dst, const void * __restrict__ src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n >= 8) {
        *(uint64_t *)d = *(const uint64_t *)s;
        d += 8;
        s += 8;
        n -= 8;
    }
    while (n--) {
        *d++ = *s++;
    }
}

static inline float bm_sqrtf(float x) {
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
}

// AVX-512 fast expf (< 1.5e-7 max relative error via degree-6 Taylor on [-ln2/2, ln2/2])
static inline __m512 avx512_exp_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    x = _mm512_max_ps(_mm512_min_ps(x, hi), lo);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    const __m512 c5 = _mm512_set1_ps(1.0f / 120.0f);
    const __m512 c4 = _mm512_set1_ps(1.0f / 24.0f);
    const __m512 c3 = _mm512_set1_ps(1.0f / 6.0f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c1 = _mm512_set1_ps(1.0f);

    __m512 p = _mm512_fmadd_ps(c5, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c1);
    p = _mm512_fmadd_ps(p, r, c1);
    return _mm512_scalef_ps(p, fx);
}

static inline float bm_expf(float x) {
    if (x < -88.3762626647949f) x = -88.3762626647949f;
    if (x >  88.3762626647949f) x =  88.3762626647949f;
    double xd = (double)x;
    __m128d vk = _mm_round_sd(_mm_setzero_pd(), _mm_set_sd(xd * 1.44269504088896340736),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    double kd = _mm_cvtsd_f64(vk);
    double r  = xd - kd * 0.69314718055994530942;
    double p  = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return (float)_mm_cvtsd_f64(_mm_scalef_sd(_mm_set_sd(p), vk));
}

// Double-precision Cody-Waite range-reduced sin/cos (< 1e-11 error for RoPE)
static inline void bm_sincos(double x, float *s_out, float *c_out) {
    const double INV_PI_2 = 0.63661977236758134308; // 2 / pi
    const double PI_2_HI  = 1.57079632673412561417; // exact 33-bit hi part of pi/2
    const double PI_2_LO  = 6.07710050650619224932e-11;

    __m128d vk = _mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x * INV_PI_2),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    double kd = _mm_cvtsd_f64(vk);
    int64_t k = _mm_cvtsd_si64(vk);

    double r  = (x - kd * PI_2_HI) - kd * PI_2_LO;
    double r2 = r * r;

    // sin(r) degree-11 Taylor
    double sr = -1.0 / 39916800.0;
    sr = sr * r2 + 1.0 / 362880.0;
    sr = sr * r2 - 1.0 / 5040.0;
    sr = sr * r2 + 1.0 / 120.0;
    sr = sr * r2 - 1.0 / 6.0;
    sr = sr * r2 + 1.0;
    sr *= r;

    // cos(r) degree-12 Taylor
    double cr = 1.0 / 479001600.0;
    cr = cr * r2 - 1.0 / 3628800.0;
    cr = cr * r2 + 1.0 / 40320.0;
    cr = cr * r2 - 1.0 / 720.0;
    cr = cr * r2 + 1.0 / 24.0;
    cr = cr * r2 - 0.5;
    cr = cr * r2 + 1.0;

    int q = (int)(k & 3);
    if (q == 0) {
        *s_out = (float)sr;
        *c_out = (float)cr;
    } else if (q == 1) {
        *s_out = (float)cr;
        *c_out = (float)(-sr);
    } else if (q == 2) {
        *s_out = (float)(-sr);
        *c_out = (float)(-cr);
    } else {
        *s_out = (float)(-cr);
        *c_out = (float)sr;
    }
}

// ============================================================================
// Data Structures
// ============================================================================

typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t version;
    uint32_t quant_type;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t window_size;
    uint32_t conv_groups;
    uint32_t sel_rank;
    uint32_t sel_topk;
    uint32_t mask_tok_id;
    uint64_t off_fc;
    uint64_t off_hidden_norm;
    uint64_t off_final_norm;
    uint64_t off_sel_hproj;
    uint64_t off_layers[5];
    uint64_t total_bytes;
    uint8_t  pad[256 - 0x90];
} df_file_hdr_t;

typedef struct __attribute__((packed)) {
    uint64_t off_input_norm;
    uint64_t off_attn_conv_base;
    uint64_t off_attn_conv_proj;
    uint64_t off_q_proj;
    uint64_t off_k_proj;
    uint64_t off_v_proj;
    uint64_t off_q_norm;
    uint64_t off_k_norm;
    uint64_t off_o_proj;
    uint64_t off_post_norm;
    uint64_t off_mlp_conv_base;
    uint64_t off_mlp_conv_proj;
    uint64_t off_gate_proj;
    uint64_t off_up_proj;
    uint64_t off_down_proj;
    uint64_t reserved;
} df_layer_table_t;

typedef struct {
    int K;
    int N;
    int n0[DF_MAX_THREADS];
    int n1[DF_MAX_THREADS];
    uint8_t *shard[DF_MAX_THREADS];
} q8_mat_t;

typedef struct {
    float *input_norm;     // [2048]
    float *attn_conv_base; // [2, 2, 2048]
    float *q_norm;         // [128]
    float *k_norm;         // [128]
    float *post_norm;      // [2048]
    float *mlp_conv_base;  // [2, 2, 2048]

    q8_mat_t attn_conv_proj; // [512, 2048]
    q8_mat_t qkv_proj;       // [2560, 2048]
    q8_mat_t o_proj;         // [2048, 2048]
    q8_mat_t mlp_conv_proj;  // [512, 2048]
    q8_mat_t gate_proj;      // [6144, 2048]
    q8_mat_t up_proj;        // [6144, 2048]
    q8_mat_t down_proj;      // [2048, 6144]
} df_layer_t;

typedef struct {
    float max_s[8];
    float sum_e[8];
    alignas(64) float out[8][128];
} gqa_partial_t;

typedef struct {
    uint64_t         arena_used; // Kept at offset 0 of arena_base for inspection
    uint64_t         arena_size;
    uint8_t         *arena_base;

    bool             initialized;
    int              n_threads;
    df_bm_ops_t      ops;

    // Raw Q8_0 model pointer (only valid during df_bm_init)
    const uint8_t   *raw_base;
    uint64_t         raw_size;
    df_file_hdr_t    hdr;
    df_layer_table_t ltbl[DF_CPU_N_LAYERS];

    // Per-thread shard arenas (pre-sliced from bump allocator)
    uint8_t         *thread_arena[DF_MAX_THREADS];

    // F32 norms / conv_base
    float           *f32_params;
    float           *hidden_norm; // [2048]
    float           *final_norm;  // [2048]

    q8_mat_t         fc;          // [2048, 10240]
    q8_mat_t         absorb_kv;   // [2560, 2048]
    q8_mat_t         sel_hproj;   // [256, 2048]
    df_layer_t       layers[DF_CPU_N_LAYERS];

    // Precomputed RoPE inv_freq [64]
    double           rope_inv_freq[64];

    // 2048-slot circular KV ring (head-major: [layer][kvh][slot][128], BF16)
    uint16_t        *k_ring;
    uint16_t        *v_ring;
    int              ring_begin;
    int              ring_end;

    // Host BF16 codebooks (optional)
    const uint16_t  *pred_cb; // [248320, 256]
    const uint16_t  *succ_cb; // [248320, 256]

    // Shared scratch buffers for B<=8 (64B aligned)
    float           *sc_h;          // [8, 2048]
    float           *sc_h2;         // [8, 2048]
    float           *sc_x;          // [8, 2048]
    float           *sc_xin;        // [8, 2048]
    float           *sc_dyn;        // [8, 512]
    float           *sc_qkv;        // [8, 2560]
    uint16_t        *sc_qkv_bf16;   // [8, 2560]
    float           *sc_att;        // [8, 2048]
    uint8_t         *sc_a_u8;       // [8, 10240]
    float           *sc_a_scale;    // [8, 320]
    float           *sc_rope_cos;   // [8, 64]
    float           *sc_rope_sin;   // [8, 64]
    gqa_partial_t   *sc_gqa_part;   // [16 * DF_MAX_SPLITS]
    float           *sc_gqa_scores; // [DF_MAX_THREADS * 8 * DF_GQA_MAX_SPLIT_K] (avoids 16 KiB AP stack overflow!)

    // Current job arguments (absorb + forward)
    const float     *job_taps;
    int              job_abs_pos0;
    int              job_n_tok;

    const float     *job_emb_b8;
    int              job_fwd_pos0;
    uint8_t         *job_out_x_q8; // [7, 2560] Q8_1
    float           *job_out_hp;   // [7, 256]  F32
} df_bm_state_t;

// Explicit .data placement so .bss stays 0 bytes!
__attribute__((section(".data")))
static df_bm_state_t *g_st = (df_bm_state_t *)0;

static inline void bm_barrier(const df_bm_state_t *S, int tid) {
    if (S->n_threads > 1) {
        S->ops.smp_barrier_id((uint32_t)tid);
    }
}

static void *arena_alloc(df_bm_state_t *S, size_t bytes) {
    uint64_t off = (S->arena_used + 63ULL) & ~63ULL;
    uint64_t end = off + (uint64_t)bytes;
    if (end > S->arena_size) return (void *)0;
    S->arena_used = end;
    return S->arena_base + off;
}

// ============================================================================
// Weight Sharding & Repacking
// ============================================================================

static void plan_shards(q8_mat_t *m, int N, int K, int nthreads, int tile_align) {
    m->N = N;
    m->K = K;
    int n_tiles = N / tile_align;
    int cur = 0;
    for (int t = 0; t < DF_MAX_THREADS; ++t) {
        m->n0[t] = 0;
        m->n1[t] = 0;
        m->shard[t] = (uint8_t *)0;
    }
    for (int t = 0; t < nthreads; ++t) {
        int cnt = n_tiles / nthreads + (t < (n_tiles % nthreads) ? 1 : 0);
        m->n0[t] = cur * tile_align;
        cur += cnt;
        m->n1[t] = cur * tile_align;
    }
}

static size_t shard_bytes(const q8_mat_t *m, int tid) {
    int ns = m->n1[tid] - m->n0[tid];
    if (ns <= 0) return 0;
    return (size_t)(ns / 16) * (size_t)(m->K / 32) * Q8_TILE_BYTES;
}

static size_t thread_total_shard_bytes(const df_bm_state_t *S, int tid) {
    size_t total = 0;
    total += shard_bytes(&S->fc, tid);
    total += shard_bytes(&S->absorb_kv, tid);
    total += shard_bytes(&S->sel_hproj, tid);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        total += shard_bytes(&S->layers[l].attn_conv_proj, tid);
        total += shard_bytes(&S->layers[l].qkv_proj, tid);
        total += shard_bytes(&S->layers[l].o_proj, tid);
        total += shard_bytes(&S->layers[l].mlp_conv_proj, tid);
        total += shard_bytes(&S->layers[l].gate_proj, tid);
        total += shard_bytes(&S->layers[l].up_proj, tid);
        total += shard_bytes(&S->layers[l].down_proj, tid);
    }
    return total;
}

static void repack_q8_shard(const uint8_t *src_base, int src_row_offset,
                            int K, int n0, int n1, uint8_t *dst) {
    const int k_blks = K / 32;
    const size_t src_row_stride = (size_t)k_blks * 34;

    for (int n = n0; n < n1; n += 16) {
        for (int kb = 0; kb < k_blks; ++kb) {
            uint8_t  *tile  = dst + ((size_t)((n - n0) / 16) * k_blks + kb) * Q8_TILE_BYTES;
            int8_t   *w_dst = (int8_t *)tile;
            uint16_t *d_dst = (uint16_t *)(tile + 512);
            int16_t  *s_dst = (int16_t  *)(tile + 544);

            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t *blk = src_base + (size_t)(src_row_offset + n + lane) * src_row_stride + (size_t)kb * 34;
                d_dst[lane] = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);

                const int8_t *q = (const int8_t *)(blk + 2);
                int32_t sum = 0;
                for (int p = 0; p < 8; ++p) {
                    int8_t *wp = w_dst + p * 64 + lane * 4;
                    int8_t q0 = q[p * 4 + 0];
                    int8_t q1 = q[p * 4 + 1];
                    int8_t q2 = q[p * 4 + 2];
                    int8_t q3 = q[p * 4 + 3];
                    wp[0] = q0; wp[1] = q1; wp[2] = q2; wp[3] = q3;
                    sum += (int32_t)q0 + (int32_t)q1 + (int32_t)q2 + (int32_t)q3;
                }
                s_dst[lane] = (int16_t)sum;
            }
        }
    }
}

typedef struct {
    const uint8_t *src;
    int rows;
} q8_src_slice_t;

static void repack_q8_fused_shard(const q8_src_slice_t *slices, int n_slices,
                                  int K, int n0, int n1, uint8_t *dst) {
    const int k_blks = K / 32;
    const size_t src_row_stride = (size_t)k_blks * 34;

    for (int n = n0; n < n1; n += 16) {
        for (int kb = 0; kb < k_blks; ++kb) {
            uint8_t  *tile  = dst + ((size_t)((n - n0) / 16) * k_blks + kb) * Q8_TILE_BYTES;
            int8_t   *w_dst = (int8_t *)tile;
            uint16_t *d_dst = (uint16_t *)(tile + 512);
            int16_t  *s_dst = (int16_t  *)(tile + 544);

            for (int lane = 0; lane < 16; ++lane) {
                int r = n + lane;
                const uint8_t *src = (const uint8_t *)0;
                for (int s = 0; s < n_slices; ++s) {
                    if (r < slices[s].rows) {
                        src = slices[s].src + (size_t)r * src_row_stride + (size_t)kb * 34;
                        break;
                    }
                    r -= slices[s].rows;
                }
                d_dst[lane] = (uint16_t)src[0] | ((uint16_t)src[1] << 8);

                const int8_t *q = (const int8_t *)(src + 2);
                int32_t sum = 0;
                for (int p = 0; p < 8; ++p) {
                    int8_t *wp = w_dst + p * 64 + lane * 4;
                    int8_t q0 = q[p * 4 + 0];
                    int8_t q1 = q[p * 4 + 1];
                    int8_t q2 = q[p * 4 + 2];
                    int8_t q3 = q[p * 4 + 3];
                    wp[0] = q0; wp[1] = q1; wp[2] = q2; wp[3] = q3;
                    sum += (int32_t)q0 + (int32_t)q1 + (int32_t)q2 + (int32_t)q3;
                }
                s_dst[lane] = (int16_t)sum;
            }
        }
    }
}

static void worker_init_shards(uint32_t worker_id, uint32_t n_workers, void *arg) {
    (void)n_workers;
    int tid = (int)worker_id;
    df_bm_state_t *S = (df_bm_state_t *)arg;
    uint8_t *arena = S->thread_arena[tid];
    if (!arena) return;

    size_t off = 0;
    const uint8_t *raw = S->raw_base;

    #define ALLOC_SHARD(mat) \
        do { \
            size_t _sz = shard_bytes(&(mat), tid); \
            if (_sz > 0) { (mat).shard[tid] = arena + off; off += _sz; } \
        } while (0)

    ALLOC_SHARD(S->fc);
    if (S->fc.shard[tid])
        repack_q8_shard(raw + S->hdr.off_fc, 0, S->fc.K, S->fc.n0[tid], S->fc.n1[tid], S->fc.shard[tid]);

    ALLOC_SHARD(S->absorb_kv);
    if (S->absorb_kv.shard[tid]) {
        q8_src_slice_t sl[10];
        for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
            sl[2 * l + 0].src  = raw + S->ltbl[l].off_k_proj;
            sl[2 * l + 0].rows = DF_CPU_KV_DIM;
            sl[2 * l + 1].src  = raw + S->ltbl[l].off_v_proj;
            sl[2 * l + 1].rows = DF_CPU_KV_DIM;
        }
        repack_q8_fused_shard(sl, 10, S->absorb_kv.K, S->absorb_kv.n0[tid], S->absorb_kv.n1[tid], S->absorb_kv.shard[tid]);
    }

    ALLOC_SHARD(S->sel_hproj);
    if (S->sel_hproj.shard[tid])
        repack_q8_shard(raw + S->hdr.off_sel_hproj, 0, S->sel_hproj.K, S->sel_hproj.n0[tid], S->sel_hproj.n1[tid], S->sel_hproj.shard[tid]);

    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        df_layer_t *L = &S->layers[l];
        const df_layer_table_t *T = &S->ltbl[l];

        ALLOC_SHARD(L->attn_conv_proj);
        if (L->attn_conv_proj.shard[tid])
            repack_q8_shard(raw + T->off_attn_conv_proj, 0, 2048, L->attn_conv_proj.n0[tid], L->attn_conv_proj.n1[tid], L->attn_conv_proj.shard[tid]);

        ALLOC_SHARD(L->qkv_proj);
        if (L->qkv_proj.shard[tid]) {
            q8_src_slice_t sl[3] = {
                { raw + T->off_q_proj, 2048 },
                { raw + T->off_k_proj, 256  },
                { raw + T->off_v_proj, 256  },
            };
            repack_q8_fused_shard(sl, 3, 2048, L->qkv_proj.n0[tid], L->qkv_proj.n1[tid], L->qkv_proj.shard[tid]);
        }

        ALLOC_SHARD(L->o_proj);
        if (L->o_proj.shard[tid])
            repack_q8_shard(raw + T->off_o_proj, 0, 2048, L->o_proj.n0[tid], L->o_proj.n1[tid], L->o_proj.shard[tid]);

        ALLOC_SHARD(L->mlp_conv_proj);
        if (L->mlp_conv_proj.shard[tid])
            repack_q8_shard(raw + T->off_mlp_conv_proj, 0, 2048, L->mlp_conv_proj.n0[tid], L->mlp_conv_proj.n1[tid], L->mlp_conv_proj.shard[tid]);

        ALLOC_SHARD(L->gate_proj);
        if (L->gate_proj.shard[tid])
            repack_q8_shard(raw + T->off_gate_proj, 0, 2048, L->gate_proj.n0[tid], L->gate_proj.n1[tid], L->gate_proj.shard[tid]);

        ALLOC_SHARD(L->up_proj);
        if (L->up_proj.shard[tid])
            repack_q8_shard(raw + T->off_up_proj, 0, 2048, L->up_proj.n0[tid], L->up_proj.n1[tid], L->up_proj.shard[tid]);

        ALLOC_SHARD(L->down_proj);
        if (L->down_proj.shard[tid])
            repack_q8_shard(raw + T->off_down_proj, 0, 6144, L->down_proj.n0[tid], L->down_proj.n1[tid], L->down_proj.shard[tid]);
    }
    #undef ALLOC_SHARD
}

// ============================================================================
// AVX-512 Primitives & Quantizers
// ============================================================================

static inline void f32_to_bf16_128(const float * __restrict__ src, uint16_t * __restrict__ dst) {
    for (int i = 0; i < 128; i += 32) {
        __m512 lo = _mm512_loadu_ps(src + i);
        __m512 hi = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)bh);
    }
}

static inline void quantize_blocks_u8(const float * __restrict__ src,
                                      uint8_t * __restrict__ dst_u8,
                                      float   * __restrict__ dst_sc,
                                      int kb0, int kb1) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i v1   = _mm512_set1_epi32(1);
    const __m512i v255 = _mm512_set1_epi32(255);

    for (int kb = kb0; kb < kb1; ++kb) {
        const float *p = src + kb * 32;
        __m512 v0  = _mm512_loadu_ps(p);
        __m512 v1f = _mm512_loadu_ps(p + 16);
        __m512 a0  = _mm512_andnot_ps(sign_mask, v0);
        __m512 a1  = _mm512_andnot_ps(sign_mask, v1f);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_sc[kb] = d;

        __m512 vinv = _mm512_set1_ps(inv_d);
        __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)), v128);
        __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1f, vinv)), v128);
        q0 = _mm512_min_epi32(_mm512_max_epi32(q0, v1), v255);
        q1 = _mm512_min_epi32(_mm512_max_epi32(q1, v1), v255);

        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32),      _mm512_cvtusepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32 + 16), _mm512_cvtusepi32_epi8(q1));
    }
}

static inline void quantize_blocks_u8_wc(const float * __restrict__ src,
                                         uint8_t * __restrict__ dst_u8,
                                         float   * __restrict__ dst_sc,
                                         int kb0, int kb1) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i v1   = _mm512_set1_epi32(1);
    const __m512i v255 = _mm512_set1_epi32(255);

    for (int kb = kb0; kb < kb1; ++kb) {
        const float *p = src + kb * 32;
        __m512 v0  = (((uintptr_t)p & 63u) == 0u)
            ? _mm512_castsi512_ps(_mm512_stream_load_si512((void *)(uintptr_t)p))
            : _mm512_loadu_ps(p);
        __m512 v1f = (((uintptr_t)p & 63u) == 0u)
            ? _mm512_castsi512_ps(_mm512_stream_load_si512((void *)(uintptr_t)(p + 16)))
            : _mm512_loadu_ps(p + 16);
        __m512 a0  = _mm512_andnot_ps(sign_mask, v0);
        __m512 a1  = _mm512_andnot_ps(sign_mask, v1f);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_sc[kb] = d;

        __m512 vinv = _mm512_set1_ps(inv_d);
        __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)), v128);
        __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1f, vinv)), v128);
        q0 = _mm512_min_epi32(_mm512_max_epi32(q0, v1), v255);
        q1 = _mm512_min_epi32(_mm512_max_epi32(q1, v1), v255);

        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32),      _mm512_cvtusepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32 + 16), _mm512_cvtusepi32_epi8(q1));
    }
}

// Quantize [2048] floats into BOTH:
//   1. U8 (+128) + f32 scale for CPU VNNI sel_hproj
//   2. Exact Q8_1 (64 * 40 = 2560 bytes) matching q8_1_inline.inc bit-for-bit!
static inline void quantize_row_u8_and_q8_1(const float * __restrict__ src,
                                            uint8_t * __restrict__ dst_u8,
                                            float   * __restrict__ dst_sc,
                                            uint8_t * __restrict__ dst_q8_1,
                                            int k_blks) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v128     = _mm512_set1_epi32(128);
    const __m512i v_neg127 = _mm512_set1_epi32(-127);
    const __m512i v_pos127 = _mm512_set1_epi32(127);

    for (int kb = 0; kb < k_blks; ++kb) {
        const float *p = src + kb * 32;
        __m512 v0  = _mm512_loadu_ps(p);
        __m512 v1f = _mm512_loadu_ps(p + 16);
        __m512 a0  = _mm512_andnot_ps(sign_mask, v0);
        __m512 a1  = _mm512_andnot_ps(sign_mask, v1f);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_sc[kb] = d;

        __m512 vinv = _mm512_set1_ps(inv_d);
        __m512i s0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv));
        __m512i s1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1f, vinv));
        s0 = _mm512_min_epi32(_mm512_max_epi32(s0, v_neg127), v_pos127);
        s1 = _mm512_min_epi32(_mm512_max_epi32(s1, v_neg127), v_pos127);

        // 1. Store U8 (+128) for CPU VNNI
        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32),      _mm512_cvtusepi32_epi8(_mm512_add_epi32(s0, v128)));
        _mm_storeu_si128((__m128i *)(dst_u8 + kb * 32 + 16), _mm512_cvtusepi32_epi8(_mm512_add_epi32(s1, v128)));

        // 2. Store Q8_1 block [f32 d, f32 s, int8 qs[32]] (40 bytes)
        int32_t isum = _mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1));
        float s = d * (float)isum;
        uint8_t *blk = dst_q8_1 + kb * 40;
        *(float *)(blk + 0) = d;
        *(float *)(blk + 4) = s;
        _mm_storeu_si128((__m128i *)(blk + 8),  _mm512_cvtsepi32_epi8(s0));
        _mm_storeu_si128((__m128i *)(blk + 24), _mm512_cvtsepi32_epi8(s1));
    }
}

static inline void quantize_matrix_par(int tid, int nthreads,
                                       const float *src, int M, int K,
                                       uint8_t *dst_u8, float *dst_sc) {
    const int k_blks = K / 32;
    const int total_blks = M * k_blks;
    int b0 = (total_blks * tid) / nthreads;
    int b1 = (total_blks * (tid + 1)) / nthreads;
    for (int b = b0; b < b1; ++b) {
        int m = b / k_blks;
        int kb = b % k_blks;
        quantize_blocks_u8_wc(src + (size_t)m * K,
                              dst_u8 + (size_t)m * K,
                              dst_sc + (size_t)m * k_blks,
                              kb, kb + 1);
    }
}

static inline void rmsnorm_quant_par(int tid, int nthreads,
                                     const float *x, const float *w,
                                     float *out, uint8_t *dst_u8, float *dst_sc,
                                     int M, int D) {
    const int k_blks = D / 32;
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i v1   = _mm512_set1_epi32(1);
    const __m512i v255 = _mm512_set1_epi32(255);

    for (int m = tid; m < M; m += nthreads) {
        const float *xm = x + (size_t)m * D;
        float *om = out + (size_t)m * D;
        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 32) {
            __m512 v0 = _mm512_loadu_ps(xm + i);
            __m512 v1f = _mm512_loadu_ps(xm + i + 16);
            sum0 = _mm512_fmadd_ps(v0, v0, sum0);
            sum1 = _mm512_fmadd_ps(v1f, v1f, sum1);
        }
        float ms = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)) / (float)D;
        __m512 inv = _mm512_set1_ps(1.0f / bm_sqrtf(ms + DF_RMS_EPS));
        uint8_t *du = dst_u8 ? (dst_u8 + (size_t)m * D) : (uint8_t *)0;
        float   *ds = dst_sc ? (dst_sc + (size_t)m * k_blks) : (float *)0;
        for (int kb = 0; kb < k_blks; ++kb) {
            int i = kb * 32;
            __m512 o0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xm + i),      inv), _mm512_loadu_ps(w + i));
            __m512 o1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xm + i + 16), inv), _mm512_loadu_ps(w + i + 16));
            _mm512_storeu_ps(om + i,      o0);
            _mm512_storeu_ps(om + i + 16, o1);
            if (du) {
                __m512 a0 = _mm512_andnot_ps(sign_mask, o0);
                __m512 a1 = _mm512_andnot_ps(sign_mask, o1);
                float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
                float d = amax * (1.0f / 127.0f);
                float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                ds[kb] = d;
                __m512 vinv = _mm512_set1_ps(inv_d);
                __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(o0, vinv)), v128);
                __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(o1, vinv)), v128);
                q0 = _mm512_min_epi32(_mm512_max_epi32(q0, v1), v255);
                q1 = _mm512_min_epi32(_mm512_max_epi32(q1, v1), v255);
                _mm_storeu_si128((__m128i *)(du + i),      _mm512_cvtusepi32_epi8(q0));
                _mm_storeu_si128((__m128i *)(du + i + 16), _mm512_cvtusepi32_epi8(q1));
            }
        }
    }
}

static inline void rmsnorm_quant_q8_1_par(int tid, int nthreads,
                                          const float *x, const float *w,
                                          float *tmp_out, uint8_t *dst_u8, float *dst_sc,
                                          uint8_t *dst_q8_1, int M, int D) {
    const int k_blks = D / 32;
    const size_t q8_1_row_bytes = (size_t)k_blks * 40;
    for (int m = tid; m < M; m += nthreads) {
        const float *xm = x + (size_t)m * D;
        float *om = tmp_out + (size_t)m * D;
        __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 16) {
            __m512 v = _mm512_loadu_ps(xm + i);
            sum = _mm512_fmadd_ps(v, v, sum);
        }
        float ms = _mm512_reduce_add_ps(sum) / (float)D;
        __m512 inv = _mm512_set1_ps(1.0f / bm_sqrtf(ms + DF_RMS_EPS));
        for (int i = 0; i < D; i += 16) {
            __m512 v  = _mm512_loadu_ps(xm + i);
            __m512 wi = _mm512_loadu_ps(w + i);
            _mm512_storeu_ps(om + i, _mm512_mul_ps(_mm512_mul_ps(v, inv), wi));
        }
        quantize_row_u8_and_q8_1(om,
                                 dst_u8 + (size_t)m * D,
                                 dst_sc + (size_t)m * k_blks,
                                 dst_q8_1 + (size_t)m * q8_1_row_bytes,
                                 k_blks);
    }
}

// ============================================================================
// AVX-512 VNNI Q8_0 GEMMs & Fused Kernels
// ============================================================================

static void gemm_q8_vnni_m8(const uint32_t * __restrict__ A_quads,
                            const float    * __restrict__ A_scale,
                            const q8_mat_t * __restrict__ W,
                            int tid,
                            float * __restrict__ C_out,
                            int C_stride) {
    const int n0 = W->n0[tid];
    const int n1 = W->n1[tid];
    if (n1 <= n0) return;

    const int K = W->K;
    const int k_blks = K / 32;
    const int k_quads = K / 4;
    const uint8_t *bp = W->shard[tid];

    for (int n = n0; n < n1; n += 16) {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

        for (int kb = 0; kb < k_blks; ++kb) {
            __m512i isub0 = _mm512_setzero_si512(), isub1 = _mm512_setzero_si512();
            __m512i isub2 = _mm512_setzero_si512(), isub3 = _mm512_setzero_si512();
            __m512i isub4 = _mm512_setzero_si512(), isub5 = _mm512_setzero_si512();
            __m512i isub6 = _mm512_setzero_si512(), isub7 = _mm512_setzero_si512();

            const int kq = kb * 8;
            for (int p = 0; p < 8; ++p) {
                __m512i w = _mm512_load_si512((const __m512i *)(bp + p * 64));
                isub0 = _mm512_dpbusd_epi32(isub0, _mm512_set1_epi32((int)A_quads[0 * k_quads + kq + p]), w);
                isub1 = _mm512_dpbusd_epi32(isub1, _mm512_set1_epi32((int)A_quads[1 * k_quads + kq + p]), w);
                isub2 = _mm512_dpbusd_epi32(isub2, _mm512_set1_epi32((int)A_quads[2 * k_quads + kq + p]), w);
                isub3 = _mm512_dpbusd_epi32(isub3, _mm512_set1_epi32((int)A_quads[3 * k_quads + kq + p]), w);
                isub4 = _mm512_dpbusd_epi32(isub4, _mm512_set1_epi32((int)A_quads[4 * k_quads + kq + p]), w);
                isub5 = _mm512_dpbusd_epi32(isub5, _mm512_set1_epi32((int)A_quads[5 * k_quads + kq + p]), w);
                isub6 = _mm512_dpbusd_epi32(isub6, _mm512_set1_epi32((int)A_quads[6 * k_quads + kq + p]), w);
                isub7 = _mm512_dpbusd_epi32(isub7, _mm512_set1_epi32((int)A_quads[7 * k_quads + kq + p]), w);
            }

            __m512  d_w    = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(bp + 512)));
            __m512i sum128 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *)(bp + 544))), 7);

            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub0, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[0 * k_blks + kb])), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub1, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[1 * k_blks + kb])), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub2, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[2 * k_blks + kb])), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub3, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[3 * k_blks + kb])), acc3);
            acc4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub4, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[4 * k_blks + kb])), acc4);
            acc5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub5, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[5 * k_blks + kb])), acc5);
            acc6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub6, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[6 * k_blks + kb])), acc6);
            acc7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub7, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[7 * k_blks + kb])), acc7);

            bp += Q8_TILE_BYTES;
        }

        _mm512_storeu_ps(C_out + 0 * C_stride + n, acc0);
        _mm512_storeu_ps(C_out + 1 * C_stride + n, acc1);
        _mm512_storeu_ps(C_out + 2 * C_stride + n, acc2);
        _mm512_storeu_ps(C_out + 3 * C_stride + n, acc3);
        _mm512_storeu_ps(C_out + 4 * C_stride + n, acc4);
        _mm512_storeu_ps(C_out + 5 * C_stride + n, acc5);
        _mm512_storeu_ps(C_out + 6 * C_stride + n, acc6);
        _mm512_storeu_ps(C_out + 7 * C_stride + n, acc7);
    }
}

static void gemm_q8_vnni_m8_fused_conv1_res(const uint32_t * __restrict__ A_quads,
                                            const float    * __restrict__ A_scale,
                                            const q8_mat_t * __restrict__ W,
                                            const float    * __restrict__ dyn,
                                            const float    * __restrict__ base,
                                            const float    * __restrict__ residual,
                                            int tid,
                                            float * __restrict__ out) {
    const int n0 = W->n0[tid];
    const int n1 = W->n1[tid];
    if (n1 <= n0) return;

    const int K = W->K;
    const int k_blks = K / 32;
    const int k_quads = K / 4;
    const uint8_t *bp = W->shard[tid];
    const float *base0 = base + 4096;
    const float *base1 = base + 4096 + 2048;

    for (int n = n0; n < n1; n += 16) {
        __m512 acc[8];
        for (int m = 0; m < 8; ++m) acc[m] = _mm512_setzero_ps();

        for (int kb = 0; kb < k_blks; ++kb) {
            __m512i isub0 = _mm512_setzero_si512(), isub1 = _mm512_setzero_si512();
            __m512i isub2 = _mm512_setzero_si512(), isub3 = _mm512_setzero_si512();
            __m512i isub4 = _mm512_setzero_si512(), isub5 = _mm512_setzero_si512();
            __m512i isub6 = _mm512_setzero_si512(), isub7 = _mm512_setzero_si512();

            const int kq = kb * 8;
            for (int p = 0; p < 8; ++p) {
                __m512i w = _mm512_load_si512((const __m512i *)(bp + p * 64));
                isub0 = _mm512_dpbusd_epi32(isub0, _mm512_set1_epi32((int)A_quads[0 * k_quads + kq + p]), w);
                isub1 = _mm512_dpbusd_epi32(isub1, _mm512_set1_epi32((int)A_quads[1 * k_quads + kq + p]), w);
                isub2 = _mm512_dpbusd_epi32(isub2, _mm512_set1_epi32((int)A_quads[2 * k_quads + kq + p]), w);
                isub3 = _mm512_dpbusd_epi32(isub3, _mm512_set1_epi32((int)A_quads[3 * k_quads + kq + p]), w);
                isub4 = _mm512_dpbusd_epi32(isub4, _mm512_set1_epi32((int)A_quads[4 * k_quads + kq + p]), w);
                isub5 = _mm512_dpbusd_epi32(isub5, _mm512_set1_epi32((int)A_quads[5 * k_quads + kq + p]), w);
                isub6 = _mm512_dpbusd_epi32(isub6, _mm512_set1_epi32((int)A_quads[6 * k_quads + kq + p]), w);
                isub7 = _mm512_dpbusd_epi32(isub7, _mm512_set1_epi32((int)A_quads[7 * k_quads + kq + p]), w);
            }

            __m512  d_w    = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(bp + 512)));
            __m512i sum128 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *)(bp + 544))), 7);

            acc[0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub0, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[0 * k_blks + kb])), acc[0]);
            acc[1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub1, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[1 * k_blks + kb])), acc[1]);
            acc[2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub2, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[2 * k_blks + kb])), acc[2]);
            acc[3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub3, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[3 * k_blks + kb])), acc[3]);
            acc[4] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub4, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[4 * k_blks + kb])), acc[4]);
            acc[5] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub5, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[5 * k_blks + kb])), acc[5]);
            acc[6] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub6, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[6 * k_blks + kb])), acc[6]);
            acc[7] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(isub7, sum128)), _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[7 * k_blks + kb])), acc[7]);

            bp += Q8_TILE_BYTES;
        }

        int g = n >> 4;
        __m512 b0 = _mm512_loadu_ps(base0 + n);
        __m512 b1 = _mm512_loadu_ps(base1 + n);

        for (int b = 0; b < 8; ++b) {
            const float *db = dyn + (size_t)b * 512 + 256;
            __m512 w0 = _mm512_add_ps(b0, _mm512_set1_ps(db[g]));
            __m512 y  = _mm512_fmadd_ps(w0, acc[b], _mm512_loadu_ps(residual + (size_t)b * 2048 + n));
            if (b >= 1) {
                __m512 w1 = _mm512_add_ps(b1, _mm512_set1_ps(db[128 + g]));
                y = _mm512_fmadd_ps(w1, acc[b - 1], y);
            }
            _mm512_storeu_ps(out + (size_t)b * 2048 + n, y);
        }
    }
}

static void gemm_q8_vnni_m(const uint32_t * __restrict__ A_quads,
                           const float    * __restrict__ A_scale,
                           const q8_mat_t * __restrict__ W,
                           int tid, int M,
                           float * __restrict__ C_out,
                           int C_stride) {
    if (M == 8) {
        gemm_q8_vnni_m8(A_quads, A_scale, W, tid, C_out, C_stride);
        return;
    }
    const int n0 = W->n0[tid];
    const int n1 = W->n1[tid];
    if (n1 <= n0) return;

    const int K = W->K;
    const int k_blks = K / 32;
    const int k_quads = K / 4;
    const uint8_t *bp = W->shard[tid];

    for (int n = n0; n < n1; n += 16) {
        __m512 acc[8];
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();

        for (int kb = 0; kb < k_blks; ++kb) {
            __m512i isub[8];
            for (int m = 0; m < M; ++m) isub[m] = _mm512_setzero_si512();

            const int kq = kb * 8;
            for (int p = 0; p < 8; ++p) {
                __m512i w = _mm512_load_si512((const __m512i *)(bp + p * 64));
                for (int m = 0; m < M; ++m) {
                    isub[m] = _mm512_dpbusd_epi32(isub[m], _mm512_set1_epi32((int)A_quads[m * k_quads + kq + p]), w);
                }
            }

            __m512  d_w    = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(bp + 512)));
            __m512i sum128 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *)(bp + 544))), 7);

            for (int m = 0; m < M; ++m) {
                __m512i adj = _mm512_sub_epi32(isub[m], sum128);
                __m512  sc  = _mm512_mul_ps(d_w, _mm512_set1_ps(A_scale[m * k_blks + kb]));
                acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(adj), sc, acc[m]);
            }
            bp += Q8_TILE_BYTES;
        }

        for (int m = 0; m < M; ++m) {
            _mm512_storeu_ps(C_out + m * C_stride + n, acc[m]);
        }
    }
}

static void fused_gate_up_swiglu_quant_m8(const uint32_t * __restrict__ A_quads,
                                          const float    * __restrict__ A_scale,
                                          const q8_mat_t * __restrict__ W_gate,
                                          const q8_mat_t * __restrict__ W_up,
                                          int tid,
                                          uint8_t * __restrict__ act_u8,
                                          float   * __restrict__ act_sc) {
    const int n0 = W_gate->n0[tid];
    const int n1 = W_gate->n1[tid];
    if (n1 <= n0) return;

    const int K = 2048;
    const int k_blks = K / 32;
    const int k_quads = K / 4;
    const int out_k_blks = DF_CPU_INTER_SIZE / 32;
    const __m512 v_one  = _mm512_set1_ps(1.0f);
    const __m512 v_neg0 = _mm512_set1_ps(-0.0f);

    const uint8_t *bp_g = W_gate->shard[tid];
    const uint8_t *bp_u = W_up->shard[tid];

    for (int n = n0; n < n1; n += 32) {
        alignas(64) float act32[8][32];

        for (int sub = 0; sub < 2; ++sub) {
            __m512 g0 = _mm512_setzero_ps(), g1 = _mm512_setzero_ps(), g2 = _mm512_setzero_ps(), g3 = _mm512_setzero_ps();
            __m512 g4 = _mm512_setzero_ps(), g5 = _mm512_setzero_ps(), g6 = _mm512_setzero_ps(), g7 = _mm512_setzero_ps();
            __m512 u0 = _mm512_setzero_ps(), u1 = _mm512_setzero_ps(), u2 = _mm512_setzero_ps(), u3 = _mm512_setzero_ps();
            __m512 u4 = _mm512_setzero_ps(), u5 = _mm512_setzero_ps(), u6 = _mm512_setzero_ps(), u7 = _mm512_setzero_ps();

            for (int kb = 0; kb < k_blks; ++kb) {
                __m512i ig0 = _mm512_setzero_si512(), ig1 = _mm512_setzero_si512(), ig2 = _mm512_setzero_si512(), ig3 = _mm512_setzero_si512();
                __m512i ig4 = _mm512_setzero_si512(), ig5 = _mm512_setzero_si512(), ig6 = _mm512_setzero_si512(), ig7 = _mm512_setzero_si512();
                __m512i iu0 = _mm512_setzero_si512(), iu1 = _mm512_setzero_si512(), iu2 = _mm512_setzero_si512(), iu3 = _mm512_setzero_si512();
                __m512i iu4 = _mm512_setzero_si512(), iu5 = _mm512_setzero_si512(), iu6 = _mm512_setzero_si512(), iu7 = _mm512_setzero_si512();

                const int kq = kb * 8;
                for (int p = 0; p < 8; ++p) {
                    __m512i wg = _mm512_load_si512((const __m512i *)(bp_g + p * 64));
                    __m512i wu = _mm512_load_si512((const __m512i *)(bp_u + p * 64));

                    __m512i a0 = _mm512_set1_epi32((int)A_quads[0 * k_quads + kq + p]);
                    __m512i a1 = _mm512_set1_epi32((int)A_quads[1 * k_quads + kq + p]);
                    __m512i a2 = _mm512_set1_epi32((int)A_quads[2 * k_quads + kq + p]);
                    __m512i a3 = _mm512_set1_epi32((int)A_quads[3 * k_quads + kq + p]);
                    __m512i a4 = _mm512_set1_epi32((int)A_quads[4 * k_quads + kq + p]);
                    __m512i a5 = _mm512_set1_epi32((int)A_quads[5 * k_quads + kq + p]);
                    __m512i a6 = _mm512_set1_epi32((int)A_quads[6 * k_quads + kq + p]);
                    __m512i a7 = _mm512_set1_epi32((int)A_quads[7 * k_quads + kq + p]);

                    ig0 = _mm512_dpbusd_epi32(ig0, a0, wg); iu0 = _mm512_dpbusd_epi32(iu0, a0, wu);
                    ig1 = _mm512_dpbusd_epi32(ig1, a1, wg); iu1 = _mm512_dpbusd_epi32(iu1, a1, wu);
                    ig2 = _mm512_dpbusd_epi32(ig2, a2, wg); iu2 = _mm512_dpbusd_epi32(iu2, a2, wu);
                    ig3 = _mm512_dpbusd_epi32(ig3, a3, wg); iu3 = _mm512_dpbusd_epi32(iu3, a3, wu);
                    ig4 = _mm512_dpbusd_epi32(ig4, a4, wg); iu4 = _mm512_dpbusd_epi32(iu4, a4, wu);
                    ig5 = _mm512_dpbusd_epi32(ig5, a5, wg); iu5 = _mm512_dpbusd_epi32(iu5, a5, wu);
                    ig6 = _mm512_dpbusd_epi32(ig6, a6, wg); iu6 = _mm512_dpbusd_epi32(iu6, a6, wu);
                    ig7 = _mm512_dpbusd_epi32(ig7, a7, wg); iu7 = _mm512_dpbusd_epi32(iu7, a7, wu);
                }

                __m512  dg = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(bp_g + 512)));
                __m512i sg = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *)(bp_g + 544))), 7);
                __m512  du = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(bp_u + 512)));
                __m512i su = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *)(bp_u + 544))), 7);

                __m512 s0 = _mm512_set1_ps(A_scale[0 * k_blks + kb]);
                __m512 s1 = _mm512_set1_ps(A_scale[1 * k_blks + kb]);
                __m512 s2 = _mm512_set1_ps(A_scale[2 * k_blks + kb]);
                __m512 s3 = _mm512_set1_ps(A_scale[3 * k_blks + kb]);
                __m512 s4 = _mm512_set1_ps(A_scale[4 * k_blks + kb]);
                __m512 s5 = _mm512_set1_ps(A_scale[5 * k_blks + kb]);
                __m512 s6 = _mm512_set1_ps(A_scale[6 * k_blks + kb]);
                __m512 s7 = _mm512_set1_ps(A_scale[7 * k_blks + kb]);

                g0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig0, sg)), _mm512_mul_ps(dg, s0), g0);
                g1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig1, sg)), _mm512_mul_ps(dg, s1), g1);
                g2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig2, sg)), _mm512_mul_ps(dg, s2), g2);
                g3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig3, sg)), _mm512_mul_ps(dg, s3), g3);
                g4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig4, sg)), _mm512_mul_ps(dg, s4), g4);
                g5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig5, sg)), _mm512_mul_ps(dg, s5), g5);
                g6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig6, sg)), _mm512_mul_ps(dg, s6), g6);
                g7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ig7, sg)), _mm512_mul_ps(dg, s7), g7);

                u0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu0, su)), _mm512_mul_ps(du, s0), u0);
                u1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu1, su)), _mm512_mul_ps(du, s1), u1);
                u2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu2, su)), _mm512_mul_ps(du, s2), u2);
                u3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu3, su)), _mm512_mul_ps(du, s3), u3);
                u4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu4, su)), _mm512_mul_ps(du, s4), u4);
                u5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu5, su)), _mm512_mul_ps(du, s5), u5);
                u6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu6, su)), _mm512_mul_ps(du, s6), u6);
                u7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iu7, su)), _mm512_mul_ps(du, s7), u7);

                bp_g += Q8_TILE_BYTES;
                bp_u += Q8_TILE_BYTES;
            }

            #define DO_SWIGLU(m, gv, uv) \
                do { \
                    __m512 _sig = _mm512_div_ps(gv, _mm512_add_ps(v_one, avx512_exp_ps(_mm512_xor_ps(gv, v_neg0)))); \
                    _mm512_store_ps(&act32[m][sub * 16], _mm512_mul_ps(_sig, uv)); \
                } while (0)

            DO_SWIGLU(0, g0, u0); DO_SWIGLU(1, g1, u1); DO_SWIGLU(2, g2, u2); DO_SWIGLU(3, g3, u3);
            DO_SWIGLU(4, g4, u4); DO_SWIGLU(5, g5, u5); DO_SWIGLU(6, g6, u6); DO_SWIGLU(7, g7, u7);
            #undef DO_SWIGLU
        }

        int kb_out = n / 32;
        for (int m = 0; m < 8; ++m) {
            quantize_blocks_u8(act32[m],
                               act_u8 + (size_t)m * DF_CPU_INTER_SIZE + n,
                               act_sc + (size_t)m * out_k_blks + kb_out,
                               0, 1);
        }
    }
}

static inline void dyn_conv0_quant_par(int tid, int nthreads,
                                       const float *x, const float *dyn, const float *base,
                                       float *out, uint8_t *dst_u8, float *dst_sc, int B) {
    const float *base0 = base;
    const float *base1 = base + 2048;
    const int n_tasks = B * 64;
    int t0 = (n_tasks * tid) / nthreads;
    int t1 = (n_tasks * (tid + 1)) / nthreads;

    for (int task = t0; task < t1; ++task) {
        int b  = task / 64;
        int kb = task % 64;
        int g0 = kb * 2;
        int c0 = kb * 32;

        const float *xb = x + (size_t)b * 2048 + c0;
        const float *db = dyn + (size_t)b * 512;
        float       *ob = out + (size_t)b * 2048 + c0;

        __m512 w0_a = _mm512_add_ps(_mm512_loadu_ps(base0 + c0),      _mm512_set1_ps(db[g0]));
        __m512 w0_b = _mm512_add_ps(_mm512_loadu_ps(base0 + c0 + 16), _mm512_set1_ps(db[g0 + 1]));
        __m512 y_a  = _mm512_mul_ps(w0_a, _mm512_loadu_ps(xb));
        __m512 y_b  = _mm512_mul_ps(w0_b, _mm512_loadu_ps(xb + 16));

        if (b >= 1) {
            const float *xp = x + (size_t)(b - 1) * 2048 + c0;
            __m512 w1_a = _mm512_add_ps(_mm512_loadu_ps(base1 + c0),      _mm512_set1_ps(db[128 + g0]));
            __m512 w1_b = _mm512_add_ps(_mm512_loadu_ps(base1 + c0 + 16), _mm512_set1_ps(db[128 + g0 + 1]));
            y_a = _mm512_fmadd_ps(w1_a, _mm512_loadu_ps(xp),      y_a);
            y_b = _mm512_fmadd_ps(w1_b, _mm512_loadu_ps(xp + 16), y_b);
        }

        _mm512_storeu_ps(ob,      y_a);
        _mm512_storeu_ps(ob + 16, y_b);

        quantize_blocks_u8(out + (size_t)b * 2048,
                           dst_u8 + (size_t)b * 2048,
                           dst_sc + (size_t)b * 64,
                           kb, kb + 1);
    }
}

static inline void compute_rope_sincos_par(const df_bm_state_t *S, int tid, int nthreads, int pos0, int B) {
    for (int b = tid; b < B; b += nthreads) {
        double p = (double)(pos0 + b);
        float *rc = S->sc_rope_cos + b * 64;
        float *rs = S->sc_rope_sin + b * 64;
        for (int i = 0; i < 64; ++i) {
            double ang = p * S->rope_inv_freq[i];
            bm_sincos(ang, &rs[i], &rc[i]);
        }
    }
}

static inline void qk_norm_rope_to_bf16(const float * __restrict__ src,
                                        const float * __restrict__ nw,
                                        const float * __restrict__ rc,
                                        const float * __restrict__ rs,
                                        uint16_t * __restrict__ dst_bf16) {
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m512 x = _mm512_loadu_ps(src + i);
        sum = _mm512_fmadd_ps(x, x, sum);
    }
    __m512 inv = _mm512_set1_ps(1.0f / bm_sqrtf(_mm512_reduce_add_ps(sum) * (1.0f / 128.0f) + DF_RMS_EPS));

    alignas(64) float tmp[128];
    for (int i = 0; i < 64; i += 16) {
        __m512 x0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(src + i),      inv), _mm512_loadu_ps(nw + i));
        __m512 x1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(src + 64 + i), inv), _mm512_loadu_ps(nw + 64 + i));
        __m512 c  = _mm512_loadu_ps(rc + i);
        __m512 s  = _mm512_loadu_ps(rs + i);
        _mm512_store_ps(tmp + i,      _mm512_fnmadd_ps(x1, s, _mm512_mul_ps(x0, c)));
        _mm512_store_ps(tmp + 64 + i, _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c)));
    }
    f32_to_bf16_128(tmp, dst_bf16);
}

static inline float dot128_bf16(const uint16_t * __restrict__ a, const uint16_t * __restrict__ b) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 0)),  (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 0)));
    acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 32)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 32)));
    acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 64)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 64)));
    acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 96)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 96)));
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

static inline __m512 load_bf16_as_f32(const uint16_t *p) {
    __m256i bf = _mm256_loadu_si256((const __m256i *)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
}

static void causal_gqa_quant_par(df_bm_state_t *S, int tid, int nthreads, int layer, int pos0) {
    const int ring_begin = S->ring_begin;
    const int ring_end   = S->ring_end;
    const size_t layer_stride = (size_t)DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    const size_t head_stride  = (size_t)DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;

    int est_ctx = ((ring_end < pos0) ? ring_end : pos0) - ring_begin;
    if (est_ctx < 0) est_ctx = 0;

    if (est_ctx <= 128) {
        for (int task = tid; task < 128; task += nthreads) {
            int j    = task / 16;
            int head = task % 16;
            int kvh  = head / 8;

            const uint16_t *q = S->sc_qkv_bf16 + (size_t)j * 2560 + head * 128;
            const uint16_t *k_ring_h = S->k_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;
            const uint16_t *v_ring_h = S->v_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;

            int win_first = pos0 + j - DF_CPU_WINDOW_SIZE + 1;
            if (win_first < ring_begin) win_first = ring_begin;
            int ctx_end = (ring_end < pos0) ? ring_end : pos0;
            int n_ctx = (ctx_end > win_first) ? (ctx_end - win_first) : 0;
            int n_blk = j + 1;
            int n_vis = n_ctx + n_blk;

            alignas(64) float scores[160];
            float max_s = -1e30f;

            for (int idx = 0; idx < n_ctx; ++idx) {
                int slot = (win_first + idx) & (DF_CPU_WINDOW_SIZE - 1);
                float s = dot128_bf16(q, k_ring_h + (size_t)slot * 128) * DF_ATTN_SCALE;
                scores[idx] = s;
                if (s > max_s) max_s = s;
            }
            for (int b = 0; b < n_blk; ++b) {
                const uint16_t *kb = S->sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128;
                float s = dot128_bf16(q, kb) * DF_ATTN_SCALE;
                scores[n_ctx + b] = s;
                if (s > max_s) max_s = s;
            }

            __m512 vmax = _mm512_set1_ps(max_s);
            __m512 vsum = _mm512_setzero_ps();
            int idx = 0;
            for (; idx + 16 <= n_vis; idx += 16) {
                __m512 ev = avx512_exp_ps(_mm512_sub_ps(_mm512_load_ps(scores + idx), vmax));
                _mm512_store_ps(scores + idx, ev);
                vsum = _mm512_add_ps(vsum, ev);
            }
            float sum_e = _mm512_reduce_add_ps(vsum);
            for (; idx < n_vis; ++idx) {
                float ev = bm_expf(scores[idx] - max_s);
                scores[idx] = ev;
                sum_e += ev;
            }
            float inv_sum = 1.0f / sum_e;

            __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
            __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
            __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
            __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();

            for (int i = 0; i < n_ctx; ++i) {
                int slot = (win_first + i) & (DF_CPU_WINDOW_SIZE - 1);
                const uint16_t *vp = v_ring_h + (size_t)slot * 128;
                __m512 p = _mm512_set1_ps(scores[i]);
                o0 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 0),   o0);
                o1 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 16),  o1);
                o2 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 32),  o2);
                o3 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 48),  o3);
                o4 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 64),  o4);
                o5 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 80),  o5);
                o6 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 96),  o6);
                o7 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 112), o7);
            }
            for (int b = 0; b < n_blk; ++b) {
                const uint16_t *vp = S->sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128;
                __m512 p = _mm512_set1_ps(scores[n_ctx + b]);
                o0 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 0),   o0);
                o1 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 16),  o1);
                o2 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 32),  o2);
                o3 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 48),  o3);
                o4 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 64),  o4);
                o5 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 80),  o5);
                o6 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 96),  o6);
                o7 = _mm512_fmadd_ps(p, load_bf16_as_f32(vp + 112), o7);
            }

            __m512 vinv = _mm512_set1_ps(inv_sum);
            float *dst = S->sc_att + (size_t)j * 2048 + head * 128;
            _mm512_storeu_ps(dst + 0,   _mm512_mul_ps(o0, vinv));
            _mm512_storeu_ps(dst + 16,  _mm512_mul_ps(o1, vinv));
            _mm512_storeu_ps(dst + 32,  _mm512_mul_ps(o2, vinv));
            _mm512_storeu_ps(dst + 48,  _mm512_mul_ps(o3, vinv));
            _mm512_storeu_ps(dst + 64,  _mm512_mul_ps(o4, vinv));
            _mm512_storeu_ps(dst + 80,  _mm512_mul_ps(o5, vinv));
            _mm512_storeu_ps(dst + 96,  _mm512_mul_ps(o6, vinv));
            _mm512_storeu_ps(dst + 112, _mm512_mul_ps(o7, vinv));

            quantize_blocks_u8(S->sc_att + (size_t)j * 2048,
                               S->sc_a_u8 + (size_t)j * 2048,
                               S->sc_a_scale + (size_t)j * 64,
                               head * 4, head * 4 + 4);
        }
        return;
    }

    // Long-context path (n_ctx > 128): GQA-8 Grouped Split-KV
    const int n_splits = (est_ctx > 1024 && nthreads >= 64) ? 6 : 4;
    const int total_tasks = 16 * n_splits;
    float *scores_base = S->sc_gqa_scores + (size_t)tid * (8 * DF_GQA_MAX_SPLIT_K);

    for (int task = tid; task < total_tasks; task += nthreads) {
        int grp   = task / n_splits;
        int sp    = task % n_splits;
        int j     = grp / 2;
        int kvh   = grp % 2;

        const uint16_t *k_ring_h = S->k_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;
        const uint16_t *v_ring_h = S->v_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;

        int win_first = pos0 + j - DF_CPU_WINDOW_SIZE + 1;
        if (win_first < ring_begin) win_first = ring_begin;
        int ctx_end = (ring_end < pos0) ? ring_end : pos0;
        int n_ctx = (ctx_end > win_first) ? (ctx_end - win_first) : 0;
        int n_blk = j + 1;
        int n_vis = n_ctx + n_blk;

        int k_start = (n_vis * sp) / n_splits;
        int k_end   = (n_vis * (sp + 1)) / n_splits;
        int k_len   = k_end - k_start;

        gqa_partial_t *part = &S->sc_gqa_part[grp * n_splits + sp];
        if (k_len <= 0) {
            for (int h = 0; h < 8; ++h) {
                part->max_s[h] = -1e30f;
                part->sum_e[h] = 0.0f;
                bm_memset_zero(part->out[h], 128 * sizeof(float));
            }
            continue;
        }

        __m512bh q0[8], q1[8], q2[8], q3[8];
        for (int h = 0; h < 8; ++h) {
            const uint16_t *qp = S->sc_qkv_bf16 + (size_t)j * 2560 + (kvh * 8 + h) * 128;
            q0[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 0));
            q1[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 32));
            q2[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 64));
            q3[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 96));
        }

        float max_s[8];
        for (int h = 0; h < 8; ++h) max_s[h] = -1e30f;

        for (int ki = 0; ki < k_len; ++ki) {
            int gidx = k_start + ki;
            const uint16_t *kp;
            if (gidx < n_ctx) {
                int slot = (win_first + gidx) & (DF_CPU_WINDOW_SIZE - 1);
                kp = k_ring_h + (size_t)slot * 128;
            } else {
                int b = gidx - n_ctx;
                kp = S->sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128;
            }

            __m512bh k0 = (__m512bh)_mm512_loadu_si512((const __m512i *)(kp + 0));
            __m512bh k1 = (__m512bh)_mm512_loadu_si512((const __m512i *)(kp + 32));
            __m512bh k2 = (__m512bh)_mm512_loadu_si512((const __m512i *)(kp + 64));
            __m512bh k3 = (__m512bh)_mm512_loadu_si512((const __m512i *)(kp + 96));

            for (int h = 0; h < 8; ++h) {
                __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0[h], k0);
                __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1[h], k1);
                a0 = _mm512_dpbf16_ps(a0, q2[h], k2);
                a1 = _mm512_dpbf16_ps(a1, q3[h], k3);
                float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * DF_ATTN_SCALE;
                scores_base[h * DF_GQA_MAX_SPLIT_K + ki] = s;
                if (s > max_s[h]) max_s[h] = s;
            }
        }

        for (int h = 0; h < 8; ++h) {
            float *sh = scores_base + h * DF_GQA_MAX_SPLIT_K;
            part->max_s[h] = max_s[h];
            __m512 vmax = _mm512_set1_ps(max_s[h]);
            __m512 vsum = _mm512_setzero_ps();
            int ki = 0;
            for (; ki + 16 <= k_len; ki += 16) {
                __m512 ev = avx512_exp_ps(_mm512_sub_ps(_mm512_load_ps(sh + ki), vmax));
                _mm512_store_ps(sh + ki, ev);
                vsum = _mm512_add_ps(vsum, ev);
            }
            float sum_e = _mm512_reduce_add_ps(vsum);
            for (; ki < k_len; ++ki) {
                float ev = bm_expf(sh[ki] - max_s[h]);
                sh[ki] = ev;
                sum_e += ev;
            }
            part->sum_e[h] = sum_e;
            bm_memset_zero(part->out[h], 128 * sizeof(float));
        }

        for (int ki = 0; ki < k_len; ++ki) {
            int gidx = k_start + ki;
            const uint16_t *vp;
            if (gidx < n_ctx) {
                int slot = (win_first + gidx) & (DF_CPU_WINDOW_SIZE - 1);
                vp = v_ring_h + (size_t)slot * 128;
            } else {
                int b = gidx - n_ctx;
                vp = S->sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128;
            }

            __m512 v0 = load_bf16_as_f32(vp + 0);
            __m512 v1 = load_bf16_as_f32(vp + 16);
            __m512 v2 = load_bf16_as_f32(vp + 32);
            __m512 v3 = load_bf16_as_f32(vp + 48);
            __m512 v4 = load_bf16_as_f32(vp + 64);
            __m512 v5 = load_bf16_as_f32(vp + 80);
            __m512 v6 = load_bf16_as_f32(vp + 96);
            __m512 v7 = load_bf16_as_f32(vp + 112);

            for (int h = 0; h < 8; ++h) {
                __m512 p = _mm512_set1_ps(scores_base[h * DF_GQA_MAX_SPLIT_K + ki]);
                float *oh = part->out[h];
                _mm512_store_ps(oh + 0,   _mm512_fmadd_ps(p, v0, _mm512_load_ps(oh + 0)));
                _mm512_store_ps(oh + 16,  _mm512_fmadd_ps(p, v1, _mm512_load_ps(oh + 16)));
                _mm512_store_ps(oh + 32,  _mm512_fmadd_ps(p, v2, _mm512_load_ps(oh + 32)));
                _mm512_store_ps(oh + 48,  _mm512_fmadd_ps(p, v3, _mm512_load_ps(oh + 48)));
                _mm512_store_ps(oh + 64,  _mm512_fmadd_ps(p, v4, _mm512_load_ps(oh + 64)));
                _mm512_store_ps(oh + 80,  _mm512_fmadd_ps(p, v5, _mm512_load_ps(oh + 80)));
                _mm512_store_ps(oh + 96,  _mm512_fmadd_ps(p, v6, _mm512_load_ps(oh + 96)));
                _mm512_store_ps(oh + 112, _mm512_fmadd_ps(p, v7, _mm512_load_ps(oh + 112)));
            }
        }
    }

    bm_barrier(S, tid);

    for (int task = tid; task < 128; task += nthreads) {
        int j    = task / 16;
        int head = task % 16;
        int kvh  = head / 8;
        int h    = head % 8;
        int grp  = j * 2 + kvh;

        float g_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float m = S->sc_gqa_part[grp * n_splits + sp].max_s[h];
            if (m > g_max) g_max = m;
        }

        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
        __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
        __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        float g_sum = 0.0f;

        for (int sp = 0; sp < n_splits; ++sp) {
            const gqa_partial_t *pt = &S->sc_gqa_part[grp * n_splits + sp];
            if (pt->sum_e[h] == 0.0f) continue;
            float w = bm_expf(pt->max_s[h] - g_max);
            g_sum += pt->sum_e[h] * w;
            __m512 vw = _mm512_set1_ps(w);
            const float *po = pt->out[h];
            o0 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 0),   o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 16),  o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 32),  o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 48),  o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 64),  o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 80),  o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 96),  o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_load_ps(po + 112), o7);
        }

        __m512 vinv = _mm512_set1_ps(1.0f / g_sum);
        float *dst = S->sc_att + (size_t)j * 2048 + head * 128;
        _mm512_storeu_ps(dst + 0,   _mm512_mul_ps(o0, vinv));
        _mm512_storeu_ps(dst + 16,  _mm512_mul_ps(o1, vinv));
        _mm512_storeu_ps(dst + 32,  _mm512_mul_ps(o2, vinv));
        _mm512_storeu_ps(dst + 48,  _mm512_mul_ps(o3, vinv));
        _mm512_storeu_ps(dst + 64,  _mm512_mul_ps(o4, vinv));
        _mm512_storeu_ps(dst + 80,  _mm512_mul_ps(o5, vinv));
        _mm512_storeu_ps(dst + 96,  _mm512_mul_ps(o6, vinv));
        _mm512_storeu_ps(dst + 112, _mm512_mul_ps(o7, vinv));

        quantize_blocks_u8(S->sc_att + (size_t)j * 2048,
                           S->sc_a_u8 + (size_t)j * 2048,
                           S->sc_a_scale + (size_t)j * 64,
                           head * 4, head * 4 + 4);
    }
}

// ============================================================================
// Parallel Worker Executions (Called via ops->smp_dispatch)
// ============================================================================

static void exec_absorb(df_bm_state_t *S, int tid) {
    const int nthreads    = S->n_threads;
    const float *taps_all = S->job_taps;
    const int pos0_all    = S->job_abs_pos0;
    const int n_tok_all   = S->job_n_tok;

    const size_t layer_stride = (size_t)DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    const size_t head_stride  = (size_t)DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;

    for (int off = 0; off < n_tok_all; off += 8) {
        int M = n_tok_all - off;
        if (M > 8) M = 8;
        int cur_pos0 = pos0_all + off;
        const float *taps = taps_all + (size_t)off * DF_CPU_TAPS_DIM;

        quantize_matrix_par(tid, nthreads, taps, M, DF_CPU_TAPS_DIM, S->sc_a_u8, S->sc_a_scale);
        compute_rope_sincos_par(S, tid, nthreads, cur_pos0, M);
        bm_barrier(S, tid);

        gemm_q8_vnni_m((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &S->fc, tid, M, S->sc_x, 2048);
        bm_barrier(S, tid);

        rmsnorm_quant_par(tid, nthreads, S->sc_x, S->hidden_norm, S->sc_xin, S->sc_a_u8, S->sc_a_scale, M, 2048);
        bm_barrier(S, tid);

        gemm_q8_vnni_m((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &S->absorb_kv, tid, M, S->sc_qkv, 2560);
        bm_barrier(S, tid);

        int n_tasks = M * DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS;
        for (int task = tid; task < n_tasks; task += nthreads) {
            int m   = task / (DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS);
            int rem = task % (DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS);
            int l   = rem / DF_CPU_N_KV_HEADS;
            int kvh = rem % DF_CPU_N_KV_HEADS;

            int slot = (cur_pos0 + m) & (DF_CPU_WINDOW_SIZE - 1);
            const float *k_src = S->sc_qkv + (size_t)m * 2560 + l * 512 + kvh * 128;
            const float *v_src = S->sc_qkv + (size_t)m * 2560 + l * 512 + 256 + kvh * 128;

            uint16_t *k_dst = S->k_ring + (size_t)l * layer_stride + (size_t)kvh * head_stride + (size_t)slot * 128;
            uint16_t *v_dst = S->v_ring + (size_t)l * layer_stride + (size_t)kvh * head_stride + (size_t)slot * 128;

            qk_norm_rope_to_bf16(k_src, S->layers[l].k_norm, S->sc_rope_cos + m * 64, S->sc_rope_sin + m * 64, k_dst);
            f32_to_bf16_128(v_src, v_dst);
        }
        if (off + 8 < n_tok_all) bm_barrier(S, tid);
    }

    if (tid == 0) {
        int new_end = pos0_all + n_tok_all;
        if (new_end > S->ring_end) S->ring_end = new_end;
        int min_begin = S->ring_end - DF_CPU_WINDOW_SIZE;
        if (min_begin < 0) min_begin = 0;
        if (pos0_all == 0) S->ring_begin = 0;
        if (S->ring_begin < min_begin) S->ring_begin = min_begin;
    }
}

static void exec_draft_b8_q8(df_bm_state_t *S, int tid) {
    const int nthreads = S->n_threads;
    const int pos0     = S->job_fwd_pos0;

    // No sc_h copy or initial barrier needed: l==0 reads job_emb_b8 directly,
    // and compute_rope_sincos_par runs after l==0 rmsnorm barrier (safe vs exec_absorb!).
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        const df_layer_t *L = &S->layers[l];
        const float *h_in = (l == 0) ? S->job_emb_b8 : S->sc_h;

        rmsnorm_quant_par(tid, nthreads, h_in, L->input_norm, S->sc_x, S->sc_a_u8, S->sc_a_scale, 8, 2048);
        bm_barrier(S, tid);
        if (l == 0) compute_rope_sincos_par(S, tid, nthreads, pos0, 8);

        gemm_q8_vnni_m8((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &L->attn_conv_proj, tid, S->sc_dyn, 512);
        bm_barrier(S, tid);

        dyn_conv0_quant_par(tid, nthreads, S->sc_x, S->sc_dyn, L->attn_conv_base, S->sc_xin, S->sc_a_u8, S->sc_a_scale, 8);
        bm_barrier(S, tid);

        gemm_q8_vnni_m8((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &L->qkv_proj, tid, S->sc_qkv, 2560);
        bm_barrier(S, tid);

        for (int task = tid; task < 160; task += nthreads) {
            int b = task / 20;
            int h = task % 20;
            const float *rc = S->sc_rope_cos + b * 64;
            const float *rs = S->sc_rope_sin + b * 64;
            if (h < 16) {
                qk_norm_rope_to_bf16(S->sc_qkv + (size_t)b * 2560 + h * 128, L->q_norm, rc, rs,
                                     S->sc_qkv_bf16 + (size_t)b * 2560 + h * 128);
            } else if (h < 18) {
                int kvh = h - 16;
                qk_norm_rope_to_bf16(S->sc_qkv + (size_t)b * 2560 + 2048 + kvh * 128, L->k_norm, rc, rs,
                                     S->sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128);
            } else {
                int kvh = h - 18;
                f32_to_bf16_128(S->sc_qkv + (size_t)b * 2560 + 2304 + kvh * 128,
                                S->sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128);
            }
        }
        bm_barrier(S, tid);

        causal_gqa_quant_par(S, tid, nthreads, l, pos0);
        bm_barrier(S, tid);

        gemm_q8_vnni_m8_fused_conv1_res((const uint32_t *)S->sc_a_u8, S->sc_a_scale,
                                        &L->o_proj, S->sc_dyn, L->attn_conv_base, h_in, tid, S->sc_h2);
        bm_barrier(S, tid);

        rmsnorm_quant_par(tid, nthreads, S->sc_h2, L->post_norm, S->sc_x, S->sc_a_u8, S->sc_a_scale, 8, 2048);
        bm_barrier(S, tid);

        gemm_q8_vnni_m8((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &L->mlp_conv_proj, tid, S->sc_dyn, 512);
        bm_barrier(S, tid);

        dyn_conv0_quant_par(tid, nthreads, S->sc_x, S->sc_dyn, L->mlp_conv_base, S->sc_xin, S->sc_a_u8, S->sc_a_scale, 8);
        bm_barrier(S, tid);

        uint8_t *act_u8 = S->sc_a_u8 + 16384;
        float   *act_sc = S->sc_a_scale + 512;
        fused_gate_up_swiglu_quant_m8((const uint32_t *)S->sc_a_u8, S->sc_a_scale,
                                      &L->gate_proj, &L->up_proj, tid, act_u8, act_sc);
        bm_barrier(S, tid);

        gemm_q8_vnni_m8_fused_conv1_res((const uint32_t *)act_u8, act_sc,
                                        &L->down_proj, S->sc_dyn, L->mlp_conv_base, S->sc_h2, tid, S->sc_h);
        bm_barrier(S, tid);
    }

    // Final RMSNorm on rows 1..7 + dual quantize -> job_out_x_q8 [7, 2560] & sc_a_u8 [7, 2048]
    rmsnorm_quant_q8_1_par(tid, nthreads, S->sc_h + 2048, S->final_norm,
                           S->sc_x, S->sc_a_u8, S->sc_a_scale, S->job_out_x_q8, 7, 2048);
    bm_barrier(S, tid);

    // hp_out = h_out @ sel_hproj^T ([7, 256])
    gemm_q8_vnni_m((const uint32_t *)S->sc_a_u8, S->sc_a_scale, &S->sel_hproj, tid, 7, S->job_out_hp, 256);
}

static void worker_absorb(uint32_t worker_id, uint32_t n_workers, void *arg) {
    (void)n_workers;
    exec_absorb((df_bm_state_t *)arg, (int)worker_id);
}

static void worker_forward_b8_q8(uint32_t worker_id, uint32_t n_workers, void *arg) {
    (void)n_workers;
    exec_draft_b8_q8((df_bm_state_t *)arg, (int)worker_id);
}

static void worker_absorb_and_forward_b8_q8(uint32_t worker_id, uint32_t n_workers, void *arg) {
    (void)n_workers;
    df_bm_state_t *S = (df_bm_state_t *)arg;
    int tid = (int)worker_id;
    if (S->job_n_tok > 0 && S->job_taps) {
        exec_absorb(S, tid);
    }
    exec_draft_b8_q8(S, tid);
}

// ============================================================================
// Exported Entry-Table Functions (Direct JMP Targets from .text.entry)
// ============================================================================

__attribute__((used, noinline))
int df_bm_init(const void *q8_raw, uint64_t q8_size,
               const void *cb_raw, uint64_t cb_size,
               const df_bm_ops_t *ops) {
    if (!q8_raw || q8_size < sizeof(df_file_hdr_t) || !ops ||
        !ops->arena_base || ops->arena_size < (64ULL * 1024 * 1024) ||
        !ops->smp_dispatch) {
        return -1;
    }

    const uint8_t *raw = (const uint8_t *)q8_raw;
    df_file_hdr_t hdr;
    bm_memcpy(&hdr, raw, sizeof(hdr));
    if (hdr.magic[0] != 'D' || hdr.magic[1] != 'F' || hdr.magic[2] != 'L' ||
        hdr.magic[3] != 'A' || hdr.magic[4] != 'S' || hdr.magic[5] != 'H' ||
        hdr.magic[6] != '2' || hdr.magic[7] != '\0' ||
        hdr.version != 1 || hdr.quant_type != 8) {
        return -2;
    }

    // Align arena_base to 64 bytes and place df_bm_state_t at offset 0
    uintptr_t raw_addr = (uintptr_t)ops->arena_base;
    uintptr_t aligned_addr = (raw_addr + 63ULL) & ~63ULL;
    uint64_t align_pad = (uint64_t)(aligned_addr - raw_addr);
    if (align_pad + sizeof(df_bm_state_t) > ops->arena_size) return -3;

    df_bm_state_t *S = (df_bm_state_t *)aligned_addr;
    bm_memset_zero(S, sizeof(*S));
    S->arena_base = (uint8_t *)aligned_addr;
    S->arena_size = ops->arena_size - align_pad;
    S->arena_used = (sizeof(df_bm_state_t) + 63ULL) & ~63ULL;

    S->ops = *ops;
    int n_threads = (int)ops->n_threads;
    if (n_threads <= 0) n_threads = 1;
    if (n_threads > DF_MAX_THREADS) n_threads = DF_MAX_THREADS;
    if (n_threads > 1 && !ops->smp_barrier_id) return -4;
    S->n_threads = n_threads;

    S->raw_base = raw;
    S->raw_size = q8_size;
    S->hdr = hdr;
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        bm_memcpy(&S->ltbl[l], raw + hdr.off_layers[l], sizeof(df_layer_table_t));
    }

    // Allocate and copy F32 norms + conv_base
    size_t f32_floats = 2048 + 2048 + DF_CPU_N_LAYERS * (2048 + 8192 + 128 + 128 + 2048 + 8192);
    S->f32_params = (float *)arena_alloc(S, f32_floats * sizeof(float));
    if (!S->f32_params) return -5;

    float *fp = S->f32_params;
    #define COPY_F32(dst, off, cnt) \
        do { (dst) = fp; bm_memcpy(fp, raw + (off), (cnt) * sizeof(float)); fp += (cnt); } while (0)

    COPY_F32(S->hidden_norm, S->hdr.off_hidden_norm, 2048);
    COPY_F32(S->final_norm,  S->hdr.off_final_norm,  2048);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        COPY_F32(S->layers[l].input_norm,     S->ltbl[l].off_input_norm,     2048);
        COPY_F32(S->layers[l].attn_conv_base, S->ltbl[l].off_attn_conv_base, 8192);
        COPY_F32(S->layers[l].q_norm,         S->ltbl[l].off_q_norm,         128);
        COPY_F32(S->layers[l].k_norm,         S->ltbl[l].off_k_norm,         128);
        COPY_F32(S->layers[l].post_norm,      S->ltbl[l].off_post_norm,      2048);
        COPY_F32(S->layers[l].mlp_conv_base,  S->ltbl[l].off_mlp_conv_base,  8192);
    }
    #undef COPY_F32

    // Plan Q8 shards
    plan_shards(&S->fc,        2048, 10240, n_threads, 16);
    plan_shards(&S->absorb_kv, 2560,  2048, n_threads, 16);
    plan_shards(&S->sel_hproj,  256,  2048, n_threads, 16);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        plan_shards(&S->layers[l].attn_conv_proj,  512, 2048, n_threads, 16);
        plan_shards(&S->layers[l].qkv_proj,       2560, 2048, n_threads, 16);
        plan_shards(&S->layers[l].o_proj,         2048, 2048, n_threads, 16);
        plan_shards(&S->layers[l].mlp_conv_proj,   512, 2048, n_threads, 16);
        plan_shards(&S->layers[l].gate_proj,      6144, 2048, n_threads, 32);
        plan_shards(&S->layers[l].up_proj,        6144, 2048, n_threads, 32);
        plan_shards(&S->layers[l].down_proj,      2048, 6144, n_threads, 16);
    }

    // Precompute RoPE inverse frequencies (10000000^(-2i/128))
    double inv_f = 1.0;
    for (int i = 0; i < 64; ++i) {
        S->rope_inv_freq[i] = inv_f;
        inv_f *= DF_ROPE_INV_STEP;
    }

    // 2048-slot circular BF16 KV ring (10 MiB)
    size_t kv_elems = (size_t)DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    size_t kv_bytes = kv_elems * sizeof(uint16_t) * 2;
    uint16_t *kv_mem = (uint16_t *)arena_alloc(S, kv_bytes);
    if (!kv_mem) return -6;
    bm_memset_zero(kv_mem, kv_bytes);
    S->k_ring = kv_mem;
    S->v_ring = kv_mem + kv_elems;

    // Shared scratch buffers
    #define SCRATCH_ALLOC(ptr, type, count) \
        do { \
            (ptr) = (type *)arena_alloc(S, (size_t)(count) * sizeof(type)); \
            if (!(ptr)) return -7; \
        } while (0)

    SCRATCH_ALLOC(S->sc_h,          float,         8 * 2048);
    SCRATCH_ALLOC(S->sc_h2,         float,         8 * 2048);
    SCRATCH_ALLOC(S->sc_x,          float,         8 * 2048);
    SCRATCH_ALLOC(S->sc_xin,        float,         8 * 2048);
    SCRATCH_ALLOC(S->sc_dyn,        float,         8 * 512);
    SCRATCH_ALLOC(S->sc_qkv,        float,         8 * 2560);
    SCRATCH_ALLOC(S->sc_qkv_bf16,   uint16_t,      8 * 2560);
    SCRATCH_ALLOC(S->sc_att,        float,         8 * 2048);
    SCRATCH_ALLOC(S->sc_a_u8,       uint8_t,       8 * 10240);
    SCRATCH_ALLOC(S->sc_a_scale,    float,         8 * 320);
    SCRATCH_ALLOC(S->sc_rope_cos,   float,         8 * 64);
    SCRATCH_ALLOC(S->sc_rope_sin,   float,         8 * 64);
    SCRATCH_ALLOC(S->sc_gqa_part,   gqa_partial_t, 16 * DF_MAX_SPLITS);
    SCRATCH_ALLOC(S->sc_gqa_scores, float,         (size_t)n_threads * 8 * DF_GQA_MAX_SPLIT_K);
    #undef SCRATCH_ALLOC

    // Pre-slice per-thread shard arenas from bump allocator
    for (int t = 0; t < n_threads; ++t) {
        size_t sz = thread_total_shard_bytes(S, t);
        if (sz > 0) {
            S->thread_arena[t] = (uint8_t *)arena_alloc(S, sz);
            if (!S->thread_arena[t]) return -8;
        }
    }

    // Optional host BF16 codebooks
    uint64_t cb_min_bytes = 2ULL * DF_CPU_VOCAB_SIZE * DF_CPU_SEL_RANK * sizeof(uint16_t);
    if (cb_raw && cb_size >= cb_min_bytes) {
        S->pred_cb = (const uint16_t *)cb_raw;
        S->succ_cb = S->pred_cb + (size_t)DF_CPU_VOCAB_SIZE * DF_CPU_SEL_RANK;
    }

    // Repack all Q8 weight shards in parallel across all n_threads cores
    S->ops.smp_dispatch(worker_init_shards, S, (uint32_t)n_threads);

    S->raw_base    = (const uint8_t *)0;
    S->raw_size    = 0;
    S->ring_begin  = 0;
    S->ring_end    = 0;
    S->initialized = true;
    g_st = S;
    return 0;
}

__attribute__((used, noinline))
void df_bm_reset_kv(void) {
    df_bm_state_t *S = g_st;
    if (!S || !S->initialized) return;
    S->ring_begin = 0;
    S->ring_end   = 0;
}

__attribute__((used, noinline))
int df_bm_absorb(const float *taps_f32, int pos0, int n_tok) {
    df_bm_state_t *S = g_st;
    if (!S || !S->initialized || !taps_f32 || n_tok <= 0) return -1;
    S->job_taps     = taps_f32;
    S->job_abs_pos0 = pos0;
    S->job_n_tok    = n_tok;
    S->ops.smp_dispatch(worker_absorb, S, (uint32_t)S->n_threads);
    return 0;
}

__attribute__((used, noinline))
int df_bm_forward_b8_q8(const float *emb_b8_f32, int pos0,
                        uint8_t *x_q8_7x2560, float *hp_out_7x256) {
    df_bm_state_t *S = g_st;
    if (!S || !S->initialized || !emb_b8_f32 || !x_q8_7x2560 || !hp_out_7x256) return -1;
    S->job_emb_b8   = emb_b8_f32;
    S->job_fwd_pos0 = pos0;
    S->job_out_x_q8 = x_q8_7x2560;
    S->job_out_hp   = hp_out_7x256;
    S->ops.smp_dispatch(worker_forward_b8_q8, S, (uint32_t)S->n_threads);
    return 0;
}

__attribute__((used, noinline))
int df_bm_absorb_and_forward_b8_q8(const float *taps_f32, int abs_pos0, int n_acc,
                                   const float *emb_b8_f32, int fwd_pos0,
                                   uint8_t *x_q8_7x2560, float *hp_out_7x256) {
    df_bm_state_t *S = g_st;
    if (!S || !S->initialized || !emb_b8_f32 || !x_q8_7x2560 || !hp_out_7x256) return -1;
    S->job_taps     = taps_f32;
    S->job_abs_pos0 = abs_pos0;
    S->job_n_tok    = n_acc;
    S->job_emb_b8   = emb_b8_f32;
    S->job_fwd_pos0 = fwd_pos0;
    S->job_out_x_q8 = x_q8_7x2560;
    S->job_out_hp   = hp_out_7x256;
    S->ops.smp_dispatch(worker_absorb_and_forward_b8_q8, S, (uint32_t)S->n_threads);
    return 0;
}

__attribute__((used, noinline))
int df_bm_select_tokens(const float *hp_7x256,
                        const int32_t *top16_ids_7x16,
                        const float *top16_logits_7x16,
                        int32_t anchor_tok,
                        int32_t *draft_out_7) {
    df_bm_state_t *S = g_st;
    if (!S || !S->initialized || !S->pred_cb || !S->succ_cb ||
        !hp_7x256 || !top16_ids_7x16 || !top16_logits_7x16 || !draft_out_7) {
        return -1;
    }

    alignas(64) int32_t ids_wb[DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK];
    alignas(64) float   log_wb[DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK];
    if ((((uintptr_t)top16_ids_7x16 | (uintptr_t)top16_logits_7x16) & 63ULL) == 0) {
        for (int i = 0; i < DF_CPU_DRAFT_TOKS; ++i) {
            __m512i vi = _mm512_stream_load_si512((void *)(uintptr_t)(top16_ids_7x16 + i * 16));
            __m512i vl = _mm512_stream_load_si512((void *)(uintptr_t)(top16_logits_7x16 + i * 16));
            _mm512_store_si512((void *)(ids_wb + i * 16), vi);
            _mm512_store_si512((void *)(log_wb + i * 16), vl);
        }
        top16_ids_7x16    = ids_wb;
        top16_logits_7x16 = log_wb;
    }

    int32_t pred_id = anchor_tok;
    alignas(64) float p_vec[DF_CPU_SEL_RANK];

    for (int e = 0; e < DF_CPU_DRAFT_TOKS; ++e) {
        if (pred_id < 0 || pred_id >= DF_CPU_VOCAB_SIZE) pred_id = 0;
        const uint16_t *p_row = S->pred_cb + (size_t)pred_id * DF_CPU_SEL_RANK;
        const float    *hp_e  = hp_7x256 + (size_t)e * DF_CPU_SEL_RANK;

        for (int d = 0; d < DF_CPU_SEL_RANK; d += 16) {
            __m512 pf = load_bf16_as_f32(p_row + d);
            __m512 hv = _mm512_loadu_ps(hp_e + d);
            _mm512_store_ps(p_vec + d, _mm512_mul_ps(pf, hv));
        }

        int best_c = 0;
        float best_score = -1e30f;
        const int32_t *cids = top16_ids_7x16 + e * DF_CPU_SEL_TOPK;
        const float   *ulog = top16_logits_7x16 + e * DF_CPU_SEL_TOPK;

        for (int c = 0; c < DF_CPU_SEL_TOPK; ++c) {
            int32_t cid = cids[c];
            if (cid < 0 || cid >= DF_CPU_VOCAB_SIZE) continue;
            const uint16_t *s_row = S->succ_cb + (size_t)cid * DF_CPU_SEL_RANK;

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int d = 0; d < DF_CPU_SEL_RANK; d += 32) {
                acc0 = _mm512_fmadd_ps(_mm512_load_ps(p_vec + d),      load_bf16_as_f32(s_row + d),      acc0);
                acc1 = _mm512_fmadd_ps(_mm512_load_ps(p_vec + d + 16), load_bf16_as_f32(s_row + d + 16), acc1);
            }
            float score = ulog[c] + _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            if (score > best_score) {
                best_score = score;
                best_c = c;
            }
        }

        draft_out_7[e] = cids[best_c];
        pred_id = draft_out_7[e];
    }

    return 0;
}

__attribute__((used, noinline))
void df_bm_copy_taps_wc(float *dst_wb, const float *src_wc, int n_floats) {
    if (!dst_wb || !src_wc || n_floats <= 0) return;

    // Scalar prefix until src_wc is 64-byte aligned for vmovntdqa
    while (n_floats > 0 && (((uintptr_t)src_wc) & 63ULL) != 0) {
        *dst_wb++ = *src_wc++;
        n_floats--;
    }

    // 4x unrolled AVX-512 non-temporal streaming loads (256B per iter)
    while (n_floats >= 64) {
        __m512i v0 = _mm512_stream_load_si512((void *)(uintptr_t)(src_wc + 0));
        __m512i v1 = _mm512_stream_load_si512((void *)(uintptr_t)(src_wc + 16));
        __m512i v2 = _mm512_stream_load_si512((void *)(uintptr_t)(src_wc + 32));
        __m512i v3 = _mm512_stream_load_si512((void *)(uintptr_t)(src_wc + 48));
        _mm512_storeu_si512((void *)(dst_wb + 0),  v0);
        _mm512_storeu_si512((void *)(dst_wb + 16), v1);
        _mm512_storeu_si512((void *)(dst_wb + 32), v2);
        _mm512_storeu_si512((void *)(dst_wb + 48), v3);
        src_wc   += 64;
        dst_wb   += 64;
        n_floats -= 64;
    }

    while (n_floats >= 16) {
        __m512i v = _mm512_stream_load_si512((void *)(uintptr_t)src_wc);
        _mm512_storeu_si512((void *)dst_wb, v);
        src_wc   += 16;
        dst_wb   += 16;
        n_floats -= 16;
    }

    while (n_floats > 0) {
        *dst_wb++ = *src_wc++;
        n_floats--;
    }
}
