#define _GNU_SOURCE
#include "dflash2_cpu.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef DF_GFX1151
#include <limits.h>
#include <time.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#define DF_MAX_THREADS 96
#define DF_CCD_COUNT   12
#define DF_CORES_CCD   8
#define DF_RMS_EPS     1e-6f
#define DF_ROPE_THETA  10000000.0
#define DF_ATTN_SCALE  0.08838834764831845f // 1 / sqrt(128)
#define DF_MAX_SPLITS  6

// Packed Q8_0 file header (256 bytes, matches pack_dflash2.py)
#ifdef DF_GFX1151
// Strix Halo: 2 CCDs x 8 cores, logical CPUs 0..15 = one thread per physical core (16..31 = SMT siblings).
#define DF_TID_CCD(t) (((t) / DF_CORES_CCD) % DF_CCD_COUNT)
#else
#define DF_TID_CCD(t) ((t) % DF_CCD_COUNT)
#endif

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

// Per-thread repacked Q8_0 matrix shard.
// Layout per (nt in 0..n_tiles-1, kb in 0..K/32-1): 576 bytes (9 cache lines, 64B aligned):
//   [0..511]:   8 x 64B ZMMs; ZMM p holds 16 lanes x 4 signed int8s (N[0..15] x K[4p..4p+3])
//   [512..543]: 16 x uint16_t fp16 scales d_w for N[0..15]
//   [544..575]: 16 x int16_t  sum_w = sum_{k=0..31} q_w[n, k] for N[0..15]
#define Q8_TILE_BYTES 576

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
    q8_mat_t qkv_proj;       // [2560, 2048] (fused Q[2048], K[256], V[256])
    q8_mat_t o_proj;         // [2048, 2048]
    q8_mat_t mlp_conv_proj;  // [512, 2048]
    q8_mat_t gate_proj;      // [6144, 2048] (aligned to 32)
    q8_mat_t up_proj;        // [6144, 2048] (aligned to 32, same shard as gate)
    q8_mat_t down_proj;      // [2048, 6144]
} df_layer_t;

// 2-Level Hierarchical CCD Spin-Barrier:
// Cores within each CCD contend only on their L3-local ccd_arrived[ccd];
// only the 12 CCD leaders touch global_arrived -> cuts 96-core barrier latency ~3x!
typedef struct {
    alignas(64) atomic_int ccd_arrived[DF_CCD_COUNT][16]; // 1 cache line per CCD
    alignas(64) atomic_int global_arrived;
    alignas(64) atomic_int gen;
    int nthreads;
    int n_active_ccds;
    int ccd_size[DF_CCD_COUNT];
} spin_barrier_t;

static inline void barrier_init(spin_barrier_t *b, int n) {
    memset(b, 0, sizeof(*b));
    b->nthreads = n;
    for (int t = 0; t < n; ++t) {
        int ccd = DF_TID_CCD(t);
        b->ccd_size[ccd]++;
    }
    int active = 0;
    for (int c = 0; c < DF_CCD_COUNT; ++c) {
        atomic_store_explicit(&b->ccd_arrived[c][0], 0, memory_order_relaxed);
        if (b->ccd_size[c] > 0) active++;
    }
    b->n_active_ccds = active;
    atomic_store_explicit(&b->global_arrived, 0, memory_order_relaxed);
    atomic_store_explicit(&b->gen, 0, memory_order_relaxed);
}

static inline void barrier_wait(spin_barrier_t *b, int tid) {
    if (b->nthreads <= 1) return;
    int g = atomic_load_explicit(&b->gen, memory_order_relaxed);
    int ccd = DF_TID_CCD(tid);
    if (atomic_fetch_add_explicit(&b->ccd_arrived[ccd][0], 1, memory_order_acq_rel) == b->ccd_size[ccd] - 1) {
        atomic_store_explicit(&b->ccd_arrived[ccd][0], 0, memory_order_relaxed);
        if (atomic_fetch_add_explicit(&b->global_arrived, 1, memory_order_acq_rel) == b->n_active_ccds - 1) {
            atomic_store_explicit(&b->global_arrived, 0, memory_order_relaxed);
            atomic_store_explicit(&b->gen, g + 1, memory_order_release);
            return;
        }
    }
    while (atomic_load_explicit(&b->gen, memory_order_acquire) == g) {
        _mm_pause();
    }
}

typedef enum {
    JOB_NONE = 0,
    JOB_INIT_SHARDS,
    JOB_ABSORB,
    JOB_DRAFT_B8,
    JOB_EXIT
} job_kind_t;

// Partial attention result per (j in 0..7, kvh in 0..1, split in 0..DF_MAX_SPLITS-1)
typedef struct {
    float max_s[8];
    float sum_e[8];
    alignas(64) float out[8][128];
} gqa_partial_t;

// Global CPU drafter state
typedef struct {
    bool initialized;
    int  n_threads;

    // Raw file mmap (only held during init, then unmapped)
    const uint8_t *raw_base;
    size_t         raw_size;
    df_file_hdr_t  hdr;
    df_layer_table_t ltbl[DF_CPU_N_LAYERS];

    // Per-thread hugepage arenas for weight shards
    void  *thread_arena[DF_MAX_THREADS];
    size_t thread_arena_sz[DF_MAX_THREADS];

    // Small F32 norm/conv_base buffer
    float *f32_params;
    size_t f32_params_sz;

    float *hidden_norm; // [2048]
    float *final_norm;  // [2048]

    q8_mat_t   fc;        // [2048, 10240]
    q8_mat_t   absorb_kv; // [2560, 2048] (5 layers x [K:256, V:256])
    q8_mat_t   sel_hproj; // [256, 2048]
    df_layer_t layers[DF_CPU_N_LAYERS];

    // Precomputed RoPE inv_freq [64] (double precision)
    double rope_inv_freq[64];

    // 2048-slot circular KV ring (head-major: [layer][kvh][slot][128], BF16 = 10 MiB total!)
    uint16_t *k_ring; // 5 * 2 * 2048 * 128 uint16_t
    uint16_t *v_ring; // 5 * 2 * 2048 * 128 uint16_t
    size_t    kv_ring_bytes;
    int       ring_begin;
    int       ring_end;

    // Host BF16 codebooks mmap (optional)
    const uint16_t *pred_cb; // [248320, 256]
    const uint16_t *succ_cb; // [248320, 256]
    void           *cb_mmap;
    size_t          cb_mmap_sz;

    // Shared scratch buffers for B<=8 (64-byte aligned)
    float         *sc_h;          // [8, 2048]
    float         *sc_h2;         // [8, 2048]
    float         *sc_x;          // [8, 2048]
    float         *sc_xin;        // [8, 2048]
    float         *sc_dyn;        // [8, 512]
    float         *sc_qkv;        // [8, 2560]
    uint16_t      *sc_qkv_bf16;   // [8, 2560] (BF16 Q, K_blk, V_blk for dpbf16ps)
    float         *sc_att;        // [8, 2048]
    uint8_t       *sc_a_u8;       // [8, 10240]
    float         *sc_a_scale;    // [8, 320]
    float         *sc_rope_cos;   // [8, 64]
    float         *sc_rope_sin;   // [8, 64]
    gqa_partial_t *sc_gqa_part;   // [16 * DF_MAX_SPLITS] (~400 KiB)
    void          *scratch_arena;
    size_t         scratch_sz;

    // Worker pool synchronization
    spin_barrier_t bar;
    pthread_t      workers[DF_MAX_THREADS];
    alignas(64) atomic_int job_gen;
    alignas(64) atomic_int job_kind;
#ifdef DF_GFX1151
    alignas(64) atomic_int sleepers;  // workers parked in futex_wait on job_gen
#endif

    // Current job arguments
    const float *job_in;
    float       *job_out_h;
    float       *job_out_hp;
    int          job_pos0;
    int          job_n_tok;
} df_cpu_state_t;

static df_cpu_state_t G;

// Map worker tid -> physical core on 9995WX, striping across all 12 CCDs
// so any thread count >= 12 spans the full 384 MiB L3 cache.
static inline int tid_to_core(int tid) {
    int n_online = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n_online >= 96) {
        int ccd = tid % DF_CCD_COUNT;
        int sub = tid / DF_CCD_COUNT;
        return ccd * DF_CORES_CCD + sub;
    }
    return tid % (n_online > 0 ? n_online : 1);
}

static void pin_thread(int tid) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(tid_to_core(tid), &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void *alloc_huge(size_t bytes) {
    size_t sz = (bytes + 4095ULL) & ~4095ULL;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    madvise(p, sz, MADV_HUGEPAGE);
    return p;
}

static void plan_shards(q8_mat_t *m, int N, int K, int nthreads, int tile_align) {
    m->N = N;
    m->K = K;
    int n_tiles = N / tile_align;
    int cur = 0;
    for (int t = 0; t < nthreads; ++t) {
        int cnt = n_tiles / nthreads + (t < (n_tiles % nthreads) ? 1 : 0);
        m->n0[t] = cur * tile_align;
        cur += cnt;
        m->n1[t] = cur * tile_align;
        m->shard[t] = NULL;
    }
}

static size_t shard_bytes(const q8_mat_t *m, int tid) {
    int ns = m->n1[tid] - m->n0[tid];
    if (ns <= 0) return 0;
    return (size_t)(ns / 16) * (size_t)(m->K / 32) * Q8_TILE_BYTES;
}

static void repack_q8_shard(const uint8_t *src_base, int src_row_offset,
                            int K, int n0, int n1, uint8_t *dst) {
    const int k_blks = K / 32;
    const size_t src_row_stride = (size_t)k_blks * 34;

    for (int n = n0; n < n1; n += 16) {
        for (int kb = 0; kb < k_blks; ++kb) {
            uint8_t *tile = dst + ((size_t)((n - n0) / 16) * k_blks + kb) * Q8_TILE_BYTES;
            int8_t  *w_dst = (int8_t *)tile;
            uint16_t *d_dst = (uint16_t *)(tile + 512);
            int16_t  *s_dst = (int16_t  *)(tile + 544);

            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t *blk = src_base + (size_t)(src_row_offset + n + lane) * src_row_stride + (size_t)kb * 34;
                uint16_t d16;
                memcpy(&d16, blk, 2);
                d_dst[lane] = d16;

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
            uint8_t *tile = dst + ((size_t)((n - n0) / 16) * k_blks + kb) * Q8_TILE_BYTES;
            int8_t  *w_dst = (int8_t *)tile;
            uint16_t *d_dst = (uint16_t *)(tile + 512);
            int16_t  *s_dst = (int16_t  *)(tile + 544);

            for (int lane = 0; lane < 16; ++lane) {
                int r = n + lane;
                const uint8_t *src = NULL;
                for (int s = 0; s < n_slices; ++s) {
                    if (r < slices[s].rows) {
                        src = slices[s].src + (size_t)r * src_row_stride + (size_t)kb * 34;
                        break;
                    }
                    r -= slices[s].rows;
                }
                uint16_t d16;
                memcpy(&d16, src, 2);
                d_dst[lane] = d16;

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

static void worker_init_shards(int tid) {
    size_t total = 0;
    total += shard_bytes(&G.fc, tid);
    total += shard_bytes(&G.absorb_kv, tid);
    total += shard_bytes(&G.sel_hproj, tid);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        total += shard_bytes(&G.layers[l].attn_conv_proj, tid);
        total += shard_bytes(&G.layers[l].qkv_proj, tid);
        total += shard_bytes(&G.layers[l].o_proj, tid);
        total += shard_bytes(&G.layers[l].mlp_conv_proj, tid);
        total += shard_bytes(&G.layers[l].gate_proj, tid);
        total += shard_bytes(&G.layers[l].up_proj, tid);
        total += shard_bytes(&G.layers[l].down_proj, tid);
    }

    if (total == 0) return;
    uint8_t *arena = (uint8_t *)alloc_huge(total);
    G.thread_arena[tid] = arena;
    G.thread_arena_sz[tid] = (total + 4095ULL) & ~4095ULL;
    size_t off = 0;
    const uint8_t *raw = G.raw_base;

    #define ALLOC_SHARD(mat) \
        do { \
            size_t _sz = shard_bytes(&(mat), tid); \
            if (_sz > 0) { (mat).shard[tid] = arena + off; off += _sz; } \
        } while (0)

    ALLOC_SHARD(G.fc);
    if (G.fc.shard[tid])
        repack_q8_shard(raw + G.hdr.off_fc, 0, G.fc.K, G.fc.n0[tid], G.fc.n1[tid], G.fc.shard[tid]);

    ALLOC_SHARD(G.absorb_kv);
    if (G.absorb_kv.shard[tid]) {
        q8_src_slice_t sl[10];
        for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
            sl[2 * l + 0].src  = raw + G.ltbl[l].off_k_proj;
            sl[2 * l + 0].rows = DF_CPU_KV_DIM;
            sl[2 * l + 1].src  = raw + G.ltbl[l].off_v_proj;
            sl[2 * l + 1].rows = DF_CPU_KV_DIM;
        }
        repack_q8_fused_shard(sl, 10, G.absorb_kv.K, G.absorb_kv.n0[tid], G.absorb_kv.n1[tid], G.absorb_kv.shard[tid]);
    }

    ALLOC_SHARD(G.sel_hproj);
    if (G.sel_hproj.shard[tid])
        repack_q8_shard(raw + G.hdr.off_sel_hproj, 0, G.sel_hproj.K, G.sel_hproj.n0[tid], G.sel_hproj.n1[tid], G.sel_hproj.shard[tid]);

    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        df_layer_t *L = &G.layers[l];
        const df_layer_table_t *T = &G.ltbl[l];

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
// AVX-512 Math Primitives
// ============================================================================

static inline __m512 avx512_exp_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    x = _mm512_max_ps(_mm512_min_ps(x, hi), lo);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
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
        quantize_blocks_u8(src + (size_t)m * K,
                           dst_u8 + (size_t)m * K,
                           dst_sc + (size_t)m * k_blks,
                           kb, kb + 1);
    }
}

// Fused RMSNorm + Q8 quantization on [M, D] (saves 1 barrier!)
static inline void rmsnorm_quant_par(int tid, int nthreads,
                                     const float *x, const float *w,
                                     float *out, uint8_t *dst_u8, float *dst_sc,
                                     int M, int D) {
    const int k_blks = D / 32;
    for (int m = tid; m < M; m += nthreads) {
        const float *xm = x + (size_t)m * D;
        float *om = out + (size_t)m * D;
        __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 16) {
            __m512 v = _mm512_loadu_ps(xm + i);
            sum = _mm512_fmadd_ps(v, v, sum);
        }
        float ms = _mm512_reduce_add_ps(sum) / (float)D;
        __m512 inv = _mm512_set1_ps(1.0f / sqrtf(ms + DF_RMS_EPS));
        for (int i = 0; i < D; i += 16) {
            __m512 v  = _mm512_loadu_ps(xm + i);
            __m512 wi = _mm512_loadu_ps(w + i);
            _mm512_storeu_ps(om + i, _mm512_mul_ps(_mm512_mul_ps(v, inv), wi));
        }
        if (dst_u8) {
            quantize_blocks_u8(om, dst_u8 + (size_t)m * D, dst_sc + (size_t)m * k_blks, 0, k_blks);
        }
    }
}

// Specialized M=8 AVX-512 VNNI Q8_0 GEMM shard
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

// Fused M=8 Q8_0 GEMM (o_proj / down_proj) + DFlashGroupedConv (side=1) + Residual!
// Because each thread computes ALL 8 rows for its 16-channel group `n..n+15` (= 1 conv group g = n/16!),
// we apply dyn_conv(side=1) + residual directly in ZMM registers with ZERO intermediate memory & ZERO barrier!
static void gemm_q8_vnni_m8_fused_conv1_res(const uint32_t * __restrict__ A_quads,
                                            const float    * __restrict__ A_scale,
                                            const q8_mat_t * __restrict__ W,
                                            const float    * __restrict__ dyn,      // [8, 512]
                                            const float    * __restrict__ base,     // [2, 2, 2048]
                                            const float    * __restrict__ residual, // [8, 2048]
                                            int tid,
                                            float * __restrict__ out) {             // [8, 2048]
    const int n0 = W->n0[tid];
    const int n1 = W->n1[tid];
    if (n1 <= n0) return;

    const int K = W->K;
    const int k_blks = K / 32;
    const int k_quads = K / 4;
    const uint8_t *bp = W->shard[tid];
    const float *base0 = base + 4096;        // side=1, tap=0
    const float *base1 = base + 4096 + 2048; // side=1, tap=1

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

        // Apply DFlashGroupedConv (side=1) + residual right in registers!
        int g = n >> 4; // group 0..127 (exact match to 16-col ZMM tile!)
        __m512 b0 = _mm512_loadu_ps(base0 + n);
        __m512 b1 = _mm512_loadu_ps(base1 + n);

        for (int b = 0; b < 8; ++b) {
            const float *db = dyn + (size_t)b * 512 + 256; // side=1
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

static inline void compute_rope_sincos_par(int tid, int nthreads, int pos0, int B) {
    for (int b = tid; b < B; b += nthreads) {
        double p = (double)(pos0 + b);
        float *rc = G.sc_rope_cos + b * 64;
        float *rs = G.sc_rope_sin + b * 64;
        for (int i = 0; i < 64; ++i) {
            double ang = p * G.rope_inv_freq[i];
            rc[i] = (float)cos(ang);
            rs[i] = (float)sin(ang);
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
    __m512 inv = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(sum) * (1.0f / 128.0f) + DF_RMS_EPS));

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

// BF16 128-dim dot product using Zen 5 AVX-512 BF16 (vdpbf16ps: 32 FMAs/cycle!)
static inline float dot128_bf16(const uint16_t * __restrict__ a, const uint16_t * __restrict__ b) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 0)),  (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 0)));
    acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 32)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 32)));
    acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 64)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 64)));
    acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)_mm512_loadu_si512((const __m512i *)(a + 96)), (__m512bh)_mm512_loadu_si512((const __m512i *)(b + 96)));
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// Load 16 BF16s -> 16 F32s
static inline __m512 load_bf16_as_f32(const uint16_t *p) {
    __m256i bf = _mm256_loadu_si256((const __m256i *)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
}

// Causal Sliding-Window GQA-8 Attention + Fused Output Quantization into sc_a_u8 / sc_a_scale!
// Two adaptive paths:
//  - Short context (n_ctx <= 128): 128 (j, head) tasks with BF16 vdpbf16ps, 0 extra barriers!
//  - Long context  (n_ctx >  128): GQA-8 Grouped Split-KV (S=4 or 6 splits -> 64 or 96 tasks),
//    loading each K/V BF16 vector ONCE for all 8 Q heads (16x less KV traffic!) + fast merge + quantize!
static void causal_gqa_quant_par(int tid, int nthreads, int layer, int pos0) {
    const int ring_begin = G.ring_begin;
    const int ring_end   = G.ring_end;
    const size_t layer_stride = (size_t)DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    const size_t head_stride  = (size_t)DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;

    int est_ctx = ((ring_end < pos0) ? ring_end : pos0) - ring_begin;
    if (est_ctx < 0) est_ctx = 0;

    if (est_ctx <= 128) {
        // Short-context fast path: 128 (j, head) tasks, fused quantize, 0 extra barriers
        for (int task = tid; task < 128; task += nthreads) {
            int j    = task / 16;
            int head = task % 16;
            int kvh  = head / 8;

            const uint16_t *q = G.sc_qkv_bf16 + (size_t)j * 2560 + head * 128;
            const uint16_t *k_ring_h = G.k_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;
            const uint16_t *v_ring_h = G.v_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;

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
                const uint16_t *kb = G.sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128;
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
                float ev = expf(scores[idx] - max_s);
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
                const uint16_t *vp = G.sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128;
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
            float *dst = G.sc_att + (size_t)j * 2048 + head * 128;
            _mm512_storeu_ps(dst + 0,   _mm512_mul_ps(o0, vinv));
            _mm512_storeu_ps(dst + 16,  _mm512_mul_ps(o1, vinv));
            _mm512_storeu_ps(dst + 32,  _mm512_mul_ps(o2, vinv));
            _mm512_storeu_ps(dst + 48,  _mm512_mul_ps(o3, vinv));
            _mm512_storeu_ps(dst + 64,  _mm512_mul_ps(o4, vinv));
            _mm512_storeu_ps(dst + 80,  _mm512_mul_ps(o5, vinv));
            _mm512_storeu_ps(dst + 96,  _mm512_mul_ps(o6, vinv));
            _mm512_storeu_ps(dst + 112, _mm512_mul_ps(o7, vinv));

            // Fused quantize of these 128 floats (4 blocks of 32) directly into sc_a_u8 / sc_a_scale!
            quantize_blocks_u8(G.sc_att + (size_t)j * 2048,
                               G.sc_a_u8 + (size_t)j * 2048,
                               G.sc_a_scale + (size_t)j * 64,
                               head * 4, head * 4 + 4);
        }
        return;
    }

    // Long-context path (n_ctx > 128): GQA-8 Grouped Split-KV!
    // Each task processes 1 (j, kvh) group (ALL 8 Q heads simultaneously!) over 1/S of keys.
    const int n_splits = (est_ctx > 1024 && nthreads >= 64) ? 6 : 4;
    const int total_tasks = 16 * n_splits; // 64 or 96 tasks

    for (int task = tid; task < total_tasks; task += nthreads) {
        int grp   = task / n_splits; // 0..15 -> (j, kvh)
        int sp    = task % n_splits;
        int j     = grp / 2;
        int kvh   = grp % 2;

        const uint16_t *k_ring_h = G.k_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;
        const uint16_t *v_ring_h = G.v_ring + (size_t)layer * layer_stride + (size_t)kvh * head_stride;

        int win_first = pos0 + j - DF_CPU_WINDOW_SIZE + 1;
        if (win_first < ring_begin) win_first = ring_begin;
        int ctx_end = (ring_end < pos0) ? ring_end : pos0;
        int n_ctx = (ctx_end > win_first) ? (ctx_end - win_first) : 0;
        int n_blk = j + 1;
        int n_vis = n_ctx + n_blk;

        int k_start = (n_vis * sp) / n_splits;
        int k_end   = (n_vis * (sp + 1)) / n_splits;
        int k_len   = k_end - k_start;

        gqa_partial_t *part = &G.sc_gqa_part[grp * n_splits + sp];
        if (k_len <= 0) {
            for (int h = 0; h < 8; ++h) {
                part->max_s[h] = -1e30f;
                part->sum_e[h] = 0.0f;
                memset(part->out[h], 0, 128 * sizeof(float));
            }
            continue;
        }

        // Load all 8 Q heads (BF16) for this (j, kvh) into stack-resident ZMM arrays
        __m512bh q0[8], q1[8], q2[8], q3[8];
        for (int h = 0; h < 8; ++h) {
            const uint16_t *qp = G.sc_qkv_bf16 + (size_t)j * 2560 + (kvh * 8 + h) * 128;
            q0[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 0));
            q1[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 32));
            q2[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 64));
            q3[h] = (__m512bh)_mm512_loadu_si512((const __m512i *)(qp + 96));
        }

        // Max keys per split <= 520; allocate 608 floats (64B-aligned stride!) x 8 heads = 19.5 KiB (fits in L1d!)
        alignas(64) float scores[8][608];
        float max_s[8];
        for (int h = 0; h < 8; ++h) max_s[h] = -1e30f;

        // Pass 1: Load each K ONCE and dot against all 8 Q heads via vdpbf16ps!
        for (int ki = 0; ki < k_len; ++ki) {
            int gidx = k_start + ki;
            const uint16_t *kp;
            if (gidx < n_ctx) {
                int slot = (win_first + gidx) & (DF_CPU_WINDOW_SIZE - 1);
                kp = k_ring_h + (size_t)slot * 128;
            } else {
                int b = gidx - n_ctx;
                kp = G.sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128;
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
                scores[h][ki] = s;
                if (s > max_s[h]) max_s[h] = s;
            }
        }

        // Softmax exp per head
        for (int h = 0; h < 8; ++h) {
            part->max_s[h] = max_s[h];
            __m512 vmax = _mm512_set1_ps(max_s[h]);
            __m512 vsum = _mm512_setzero_ps();
            int ki = 0;
            for (; ki + 16 <= k_len; ki += 16) {
                __m512 ev = avx512_exp_ps(_mm512_sub_ps(_mm512_load_ps(&scores[h][ki]), vmax));
                _mm512_store_ps(&scores[h][ki], ev);
                vsum = _mm512_add_ps(vsum, ev);
            }
            float sum_e = _mm512_reduce_add_ps(vsum);
            for (; ki < k_len; ++ki) {
                float ev = expf(scores[h][ki] - max_s[h]);
                scores[h][ki] = ev;
                sum_e += ev;
            }
            part->sum_e[h] = sum_e;
            memset(part->out[h], 0, 128 * sizeof(float));
        }

        // Pass 2: Load each V ONCE (8 F32 ZMMs) and FMA into all 8 output heads!
        for (int ki = 0; ki < k_len; ++ki) {
            int gidx = k_start + ki;
            const uint16_t *vp;
            if (gidx < n_ctx) {
                int slot = (win_first + gidx) & (DF_CPU_WINDOW_SIZE - 1);
                vp = v_ring_h + (size_t)slot * 128;
            } else {
                int b = gidx - n_ctx;
                vp = G.sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128;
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
                __m512 p = _mm512_set1_ps(scores[h][ki]);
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

    barrier_wait(&G.bar, tid);

    // Merge splits across 128 (j, head) tasks + fused quantize into sc_a_u8 / sc_a_scale!
    for (int task = tid; task < 128; task += nthreads) {
        int j    = task / 16;
        int head = task % 16;
        int kvh  = head / 8;
        int h    = head % 8;
        int grp  = j * 2 + kvh;

        float g_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float m = G.sc_gqa_part[grp * n_splits + sp].max_s[h];
            if (m > g_max) g_max = m;
        }

        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
        __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
        __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        float g_sum = 0.0f;

        for (int sp = 0; sp < n_splits; ++sp) {
            const gqa_partial_t *pt = &G.sc_gqa_part[grp * n_splits + sp];
            if (pt->sum_e[h] == 0.0f) continue;
            float w = expf(pt->max_s[h] - g_max);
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
        float *dst = G.sc_att + (size_t)j * 2048 + head * 128;
        _mm512_storeu_ps(dst + 0,   _mm512_mul_ps(o0, vinv));
        _mm512_storeu_ps(dst + 16,  _mm512_mul_ps(o1, vinv));
        _mm512_storeu_ps(dst + 32,  _mm512_mul_ps(o2, vinv));
        _mm512_storeu_ps(dst + 48,  _mm512_mul_ps(o3, vinv));
        _mm512_storeu_ps(dst + 64,  _mm512_mul_ps(o4, vinv));
        _mm512_storeu_ps(dst + 80,  _mm512_mul_ps(o5, vinv));
        _mm512_storeu_ps(dst + 96,  _mm512_mul_ps(o6, vinv));
        _mm512_storeu_ps(dst + 112, _mm512_mul_ps(o7, vinv));

        quantize_blocks_u8(G.sc_att + (size_t)j * 2048,
                           G.sc_a_u8 + (size_t)j * 2048,
                           G.sc_a_scale + (size_t)j * 64,
                           head * 4, head * 4 + 4);
    }
}

// ============================================================================
// Parallel Job Implementations (Executed by ALL threads tid = 0 .. n_threads-1)
// ============================================================================

static void exec_absorb(int tid) {
    const int nthreads = G.n_threads;
    const float *taps_all = G.job_in;
    const int pos0_all    = G.job_pos0;
    const int n_tok_all   = G.job_n_tok;

    const size_t layer_stride = (size_t)DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    const size_t head_stride  = (size_t)DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;

    for (int off = 0; off < n_tok_all; off += 8) {
        int M = n_tok_all - off;
        if (M > 8) M = 8;
        int cur_pos0 = pos0_all + off;
        const float *taps = taps_all + (size_t)off * DF_CPU_TAPS_DIM;

        // 1. Quantize taps[M, 10240] + RoPE sincos
        quantize_matrix_par(tid, nthreads, taps, M, DF_CPU_TAPS_DIM, G.sc_a_u8, G.sc_a_scale);
        compute_rope_sincos_par(tid, nthreads, cur_pos0, M);
        barrier_wait(&G.bar, tid);

        // 2. th = taps @ fc^T ([M, 2048])
        gemm_q8_vnni_m((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &G.fc, tid, M, G.sc_x, 2048);
        barrier_wait(&G.bar, tid);

        // 3. Fused hidden_norm + Q8 quantize!
        rmsnorm_quant_par(tid, nthreads, G.sc_x, G.hidden_norm, G.sc_xin, G.sc_a_u8, G.sc_a_scale, M, 2048);
        barrier_wait(&G.bar, tid);

        // 4. Fused 5-layer KV projection: [M, 2560]
        gemm_q8_vnni_m((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &G.absorb_kv, tid, M, G.sc_qkv, 2560);
        barrier_wait(&G.bar, tid);

        // 5. Per-head k_norm + NeoX RoPE -> BF16 KV ring
        int n_tasks = M * DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS;
        for (int task = tid; task < n_tasks; task += nthreads) {
            int m   = task / (DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS);
            int rem = task % (DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS);
            int l   = rem / DF_CPU_N_KV_HEADS;
            int kvh = rem % DF_CPU_N_KV_HEADS;

            int slot = (cur_pos0 + m) & (DF_CPU_WINDOW_SIZE - 1);
            const float *k_src = G.sc_qkv + (size_t)m * 2560 + l * 512 + kvh * 128;
            const float *v_src = G.sc_qkv + (size_t)m * 2560 + l * 512 + 256 + kvh * 128;

            uint16_t *k_dst = G.k_ring + (size_t)l * layer_stride + (size_t)kvh * head_stride + (size_t)slot * 128;
            uint16_t *v_dst = G.v_ring + (size_t)l * layer_stride + (size_t)kvh * head_stride + (size_t)slot * 128;

            qk_norm_rope_to_bf16(k_src, G.layers[l].k_norm, G.sc_rope_cos + m * 64, G.sc_rope_sin + m * 64, k_dst);
            f32_to_bf16_128(v_src, v_dst);
        }
        barrier_wait(&G.bar, tid);
    }

    if (tid == 0) {
        int new_end = pos0_all + n_tok_all;
        if (new_end > G.ring_end) G.ring_end = new_end;
        int min_begin = G.ring_end - DF_CPU_WINDOW_SIZE;
        if (min_begin < 0) min_begin = 0;
        if (pos0_all == 0) G.ring_begin = 0;
        if (G.ring_begin < min_begin) G.ring_begin = min_begin;
    }
}

static void exec_draft_b8(int tid) {
    const int nthreads = G.n_threads;
    const int pos0     = G.job_pos0;

    if (tid < 8) {
        memcpy(G.sc_h + (size_t)tid * 2048, G.job_in + (size_t)tid * 2048, 2048 * sizeof(float));
    }
    compute_rope_sincos_par(tid, nthreads, pos0, 8);
    barrier_wait(&G.bar, tid);

    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        const df_layer_t *L = &G.layers[l];

        // 1. Fused input_norm + Q8 quantize -> sc_x, sc_a_u8
        rmsnorm_quant_par(tid, nthreads, G.sc_h, L->input_norm, G.sc_x, G.sc_a_u8, G.sc_a_scale, 8, 2048);
        barrier_wait(&G.bar, tid);

        // 2. dyn_a = x @ attn_conv_proj^T ([8, 512])
        gemm_q8_vnni_m8((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &L->attn_conv_proj, tid, G.sc_dyn, 512);
        barrier_wait(&G.bar, tid);

        // 3. xin = dyn_conv(x, dyn_a, side=0) + fused Q8 quantize!
        dyn_conv0_quant_par(tid, nthreads, G.sc_x, G.sc_dyn, L->attn_conv_base, G.sc_xin, G.sc_a_u8, G.sc_a_scale, 8);
        barrier_wait(&G.bar, tid);

        // 4. Fused QKV = xin @ qkv_proj^T ([8, 2560])
        gemm_q8_vnni_m8((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &L->qkv_proj, tid, G.sc_qkv, 2560);
        barrier_wait(&G.bar, tid);

        // 5. Per-head q_norm/k_norm + NeoX RoPE + BF16 pack (20 heads * 8 rows = 160 tasks: 16 Q + 2 K + 2 V)
        for (int task = tid; task < 160; task += nthreads) {
            int b = task / 20;
            int h = task % 20;
            const float *rc = G.sc_rope_cos + b * 64;
            const float *rs = G.sc_rope_sin + b * 64;
            if (h < 16) {
                qk_norm_rope_to_bf16(G.sc_qkv + (size_t)b * 2560 + h * 128, L->q_norm, rc, rs,
                                     G.sc_qkv_bf16 + (size_t)b * 2560 + h * 128);
            } else if (h < 18) {
                int kvh = h - 16;
                qk_norm_rope_to_bf16(G.sc_qkv + (size_t)b * 2560 + 2048 + kvh * 128, L->k_norm, rc, rs,
                                     G.sc_qkv_bf16 + (size_t)b * 2560 + 2048 + kvh * 128);
            } else {
                int kvh = h - 18;
                f32_to_bf16_128(G.sc_qkv + (size_t)b * 2560 + 2304 + kvh * 128,
                                G.sc_qkv_bf16 + (size_t)b * 2560 + 2304 + kvh * 128);
            }
        }
        barrier_wait(&G.bar, tid);

        // 6. Causal GQA-8 Attention + Fused Q8 quantize of sc_att -> sc_a_u8 / sc_a_scale!
        causal_gqa_quant_par(tid, nthreads, l, pos0);
        barrier_wait(&G.bar, tid);

        // 7. Fused o_proj + dyn_conv(side=1) + residual -> sc_h2!
        gemm_q8_vnni_m8_fused_conv1_res((const uint32_t *)G.sc_a_u8, G.sc_a_scale,
                                        &L->o_proj, G.sc_dyn, L->attn_conv_base, G.sc_h, tid, G.sc_h2);
        barrier_wait(&G.bar, tid);

        // 8. Fused post_norm + Q8 quantize -> sc_x, sc_a_u8
        rmsnorm_quant_par(tid, nthreads, G.sc_h2, L->post_norm, G.sc_x, G.sc_a_u8, G.sc_a_scale, 8, 2048);
        barrier_wait(&G.bar, tid);

        // 9. dyn_m = x @ mlp_conv_proj^T ([8, 512])
        gemm_q8_vnni_m8((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &L->mlp_conv_proj, tid, G.sc_dyn, 512);
        barrier_wait(&G.bar, tid);

        // 10. xin = dyn_conv(x, dyn_m, side=0) + fused Q8 quantize!
        dyn_conv0_quant_par(tid, nthreads, G.sc_x, G.sc_dyn, L->mlp_conv_base, G.sc_xin, G.sc_a_u8, G.sc_a_scale, 8);
        barrier_wait(&G.bar, tid);

        // 11. Fused gate_proj + up_proj + SwiGLU + Q8 quantize -> act_u8 ([8, 6144])!
        uint8_t *act_u8 = G.sc_a_u8 + 16384;
        float   *act_sc = G.sc_a_scale + 512;
        fused_gate_up_swiglu_quant_m8((const uint32_t *)G.sc_a_u8, G.sc_a_scale,
                                      &L->gate_proj, &L->up_proj, tid, act_u8, act_sc);
        barrier_wait(&G.bar, tid);

        // 12. Fused down_proj + dyn_conv(side=1) + residual -> sc_h!
        gemm_q8_vnni_m8_fused_conv1_res((const uint32_t *)act_u8, act_sc,
                                        &L->down_proj, G.sc_dyn, L->mlp_conv_base, G.sc_h2, tid, G.sc_h);
        barrier_wait(&G.bar, tid);
    }

    // 13. Fused Final RMSNorm on rows 1..7 + Q8 quantize -> G.job_out_h [7, 2048] & sc_a_u8
    rmsnorm_quant_par(tid, nthreads, G.sc_h + 2048, G.final_norm, G.job_out_h, G.sc_a_u8, G.sc_a_scale, 7, 2048);
    barrier_wait(&G.bar, tid);

    // 14. hp_out = h_out @ sel_hproj^T ([7, 256])
    gemm_q8_vnni_m((const uint32_t *)G.sc_a_u8, G.sc_a_scale, &G.sel_hproj, tid, 7, G.job_out_hp, 256);
    barrier_wait(&G.bar, tid);
}

#ifdef DF_GFX1151
// Idle workers spin briefly (absorb and draft are dispatched back to back), then sleep in futex_wait, so they
// don't spin through the GPU verify (~30 ms per step): on Strix Halo the CPU and GPU share one power budget.
// DF_CPU_SPIN_US=<us> overrides the spin window (A/B; a large value spins through verify like the gfx1201 build).
static long g_spin_ns = 200000L;
static inline long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000L + ts.tv_nsec;
}

static int wait_job(int last_gen) {
    int cur;
    long t0 = now_ns();
    for (int i = 0;; ++i) {
        if ((cur = atomic_load_explicit(&G.job_gen, memory_order_acquire)) != last_gen) return cur;
        _mm_pause();
        if ((i & 255) == 255 && now_ns() - t0 > g_spin_ns) break;
    }
    for (;;) {
        atomic_fetch_add_explicit(&G.sleepers, 1, memory_order_seq_cst);
        if ((cur = atomic_load_explicit(&G.job_gen, memory_order_seq_cst)) == last_gen)
            syscall(SYS_futex, &G.job_gen, FUTEX_WAIT_PRIVATE, last_gen, NULL, NULL, 0);
        atomic_fetch_sub_explicit(&G.sleepers, 1, memory_order_relaxed);
        if ((cur = atomic_load_explicit(&G.job_gen, memory_order_acquire)) != last_gen) return cur;
    }
}
#endif

static void *worker_thread_main(void *arg) {
    int tid = (int)(intptr_t)arg;
    pin_thread(tid);

    int last_gen = 0;
    for (;;) {
        int cur_gen;
#ifdef DF_GFX1151
        cur_gen = wait_job(last_gen);
#else
        while ((cur_gen = atomic_load_explicit(&G.job_gen, memory_order_acquire)) == last_gen) {
            _mm_pause();
        }
#endif
        last_gen = cur_gen;

        int kind = atomic_load_explicit(&G.job_kind, memory_order_relaxed);
        if (kind == JOB_EXIT) {
            break;
        } else if (kind == JOB_INIT_SHARDS) {
            worker_init_shards(tid);
            barrier_wait(&G.bar, tid);
        } else if (kind == JOB_ABSORB) {
            exec_absorb(tid);
            barrier_wait(&G.bar, tid);
        } else if (kind == JOB_DRAFT_B8) {
            exec_draft_b8(tid);
            barrier_wait(&G.bar, tid);
        }
    }
    return NULL;
}

static void dispatch_job(job_kind_t kind) {
    atomic_store_explicit(&G.job_kind, (int)kind, memory_order_relaxed);
#ifdef DF_GFX1151
    atomic_fetch_add_explicit(&G.job_gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&G.sleepers, memory_order_seq_cst) > 0)
        syscall(SYS_futex, &G.job_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
    atomic_fetch_add_explicit(&G.job_gen, 1, memory_order_release);
#endif

    if (kind == JOB_INIT_SHARDS) {
        worker_init_shards(0);
        barrier_wait(&G.bar, 0);
    } else if (kind == JOB_ABSORB) {
        exec_absorb(0);
        barrier_wait(&G.bar, 0);
    } else if (kind == JOB_DRAFT_B8) {
        exec_draft_b8(0);
        barrier_wait(&G.bar, 0);
    }
}

// ============================================================================
// Public C API
// ============================================================================

int df_cpu_init_ex(const char *q8_0_path, const char *codebooks_path, int n_threads) {
    if (G.initialized) df_cpu_free();
    memset(&G, 0, sizeof(G));

    int n_online = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int max_phys = (n_online >= 192) ? 96 : (n_online > 0 ? n_online : 1);
    if (max_phys > DF_MAX_THREADS) max_phys = DF_MAX_THREADS;
#ifdef DF_GFX1151
    // Strix Halo: one thread per physical core (CPUs 0..15; the SMT siblings only add contention).
    // DF_CPU_THREADS=<n> overrides (A/B).
    if (n_online >= 32) max_phys = n_online / 2;
    if (n_threads <= 0) { const char *e = getenv("DF_CPU_THREADS"); if (e && e[0]) n_threads = atoi(e); }
    if (n_threads <= 0) n_threads = max_phys;
    { const char *e = getenv("DF_CPU_SPIN_US"); if (e && e[0]) g_spin_ns = atol(e) * 1000L; }
#else
    // Default to 64 threads (sweet spot on 9995WX) if n_threads == 0
    if (n_threads <= 0) n_threads = (max_phys >= 64) ? 64 : max_phys;
#endif
    if (n_threads > max_phys) n_threads = max_phys;
    G.n_threads = n_threads;

    int fd = open(q8_0_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[df_cpu] failed to open %s\n", q8_0_path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(df_file_hdr_t)) {
        close(fd);
        return -2;
    }
    G.raw_size = (size_t)st.st_size;
    void *raw_map = mmap(NULL, G.raw_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw_map == MAP_FAILED) return -3;
    G.raw_base = (const uint8_t *)raw_map;

    memcpy(&G.hdr, G.raw_base, sizeof(df_file_hdr_t));
    if (memcmp(G.hdr.magic, "DFLASH2\0", 8) != 0 || G.hdr.version != 1 || G.hdr.quant_type != 8) {
        fprintf(stderr, "[df_cpu] invalid dflash2_q8_0.bin header (ver=%u qtype=%u)\n",
                G.hdr.version, G.hdr.quant_type);
        munmap(raw_map, G.raw_size);
        return -4;
    }

    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        memcpy(&G.ltbl[l], G.raw_base + G.hdr.off_layers[l], sizeof(df_layer_table_t));
    }

    size_t f32_floats = 2048 + 2048 + DF_CPU_N_LAYERS * (2048 + 8192 + 128 + 128 + 2048 + 8192);
    G.f32_params_sz = (f32_floats * sizeof(float) + 4095ULL) & ~4095ULL;
    G.f32_params = (float *)alloc_huge(G.f32_params_sz);
    if (!G.f32_params) {
        munmap(raw_map, G.raw_size);
        return -5;
    }
    float *fp = G.f32_params;
    #define COPY_F32(dst, off, cnt) \
        do { (dst) = fp; memcpy(fp, G.raw_base + (off), (cnt) * sizeof(float)); fp += (cnt); } while (0)

    COPY_F32(G.hidden_norm, G.hdr.off_hidden_norm, 2048);
    COPY_F32(G.final_norm,  G.hdr.off_final_norm,  2048);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        COPY_F32(G.layers[l].input_norm,     G.ltbl[l].off_input_norm,     2048);
        COPY_F32(G.layers[l].attn_conv_base, G.ltbl[l].off_attn_conv_base, 8192);
        COPY_F32(G.layers[l].q_norm,         G.ltbl[l].off_q_norm,         128);
        COPY_F32(G.layers[l].k_norm,         G.ltbl[l].off_k_norm,         128);
        COPY_F32(G.layers[l].post_norm,      G.ltbl[l].off_post_norm,      2048);
        COPY_F32(G.layers[l].mlp_conv_base,  G.ltbl[l].off_mlp_conv_base,  8192);
    }
    #undef COPY_F32

    plan_shards(&G.fc,        2048, 10240, n_threads, 16);
    plan_shards(&G.absorb_kv, 2560,  2048, n_threads, 16);
    plan_shards(&G.sel_hproj,  256,  2048, n_threads, 16);
    for (int l = 0; l < DF_CPU_N_LAYERS; ++l) {
        plan_shards(&G.layers[l].attn_conv_proj,  512, 2048, n_threads, 16);
        plan_shards(&G.layers[l].qkv_proj,       2560, 2048, n_threads, 16);
        plan_shards(&G.layers[l].o_proj,         2048, 2048, n_threads, 16);
        plan_shards(&G.layers[l].mlp_conv_proj,   512, 2048, n_threads, 16);
        plan_shards(&G.layers[l].gate_proj,      6144, 2048, n_threads, 32);
        plan_shards(&G.layers[l].up_proj,        6144, 2048, n_threads, 32);
        plan_shards(&G.layers[l].down_proj,      2048, 6144, n_threads, 16);
    }

    for (int i = 0; i < 64; ++i) {
        G.rope_inv_freq[i] = 1.0 / pow(DF_ROPE_THETA, (double)(2 * i) / (double)DF_CPU_HEAD_DIM);
    }

    // 2048-slot circular KV ring in BF16 (10 MiB total, hugepage-backed)
    size_t kv_elems = (size_t)DF_CPU_N_LAYERS * DF_CPU_N_KV_HEADS * DF_CPU_WINDOW_SIZE * DF_CPU_HEAD_DIM;
    G.kv_ring_bytes = (kv_elems * sizeof(uint16_t) * 2 + 4095ULL) & ~4095ULL;
    uint16_t *kv_mem = (uint16_t *)alloc_huge(G.kv_ring_bytes);
    if (!kv_mem) {
        munmap(raw_map, G.raw_size);
        return -6;
    }
    memset(kv_mem, 0, G.kv_ring_bytes);
    G.k_ring = kv_mem;
    G.v_ring = kv_mem + kv_elems;

    // Shared scratch arena (2 MiB, fits in L2/L3)
    G.scratch_sz = 2 * 1024 * 1024;
    G.scratch_arena = alloc_huge(G.scratch_sz);
    if (!G.scratch_arena) {
        munmap(raw_map, G.raw_size);
        return -7;
    }
    uint8_t *sp = (uint8_t *)G.scratch_arena;
    #define SCRATCH_ALLOC(ptr, type, count) \
        do { (ptr) = (type *)sp; sp += (((size_t)(count) * sizeof(type) + 63ULL) & ~63ULL); } while (0)

    SCRATCH_ALLOC(G.sc_h,        float,         8 * 2048);
    SCRATCH_ALLOC(G.sc_h2,       float,         8 * 2048);
    SCRATCH_ALLOC(G.sc_x,        float,         8 * 2048);
    SCRATCH_ALLOC(G.sc_xin,      float,         8 * 2048);
    SCRATCH_ALLOC(G.sc_dyn,      float,         8 * 512);
    SCRATCH_ALLOC(G.sc_qkv,      float,         8 * 2560);
    SCRATCH_ALLOC(G.sc_qkv_bf16, uint16_t,      8 * 2560);
    SCRATCH_ALLOC(G.sc_att,      float,         8 * 2048);
    SCRATCH_ALLOC(G.sc_a_u8,     uint8_t,       8 * 10240);
    SCRATCH_ALLOC(G.sc_a_scale,  float,         8 * 320);
    SCRATCH_ALLOC(G.sc_rope_cos, float,         8 * 64);
    SCRATCH_ALLOC(G.sc_rope_sin, float,         8 * 64);
    SCRATCH_ALLOC(G.sc_gqa_part, gqa_partial_t, 16 * DF_MAX_SPLITS);
    #undef SCRATCH_ALLOC

    if (codebooks_path && codebooks_path[0]) {
        int cfd = open(codebooks_path, O_RDONLY);
        if (cfd >= 0) {
            struct stat cst;
            if (fstat(cfd, &cst) == 0 && cst.st_size >= (off_t)(2ULL * DF_CPU_VOCAB_SIZE * DF_CPU_SEL_RANK * 2)) {
                G.cb_mmap_sz = (size_t)cst.st_size;
                void *cmap = mmap(NULL, G.cb_mmap_sz, PROT_READ, MAP_PRIVATE, cfd, 0);
                if (cmap != MAP_FAILED) {
                    G.cb_mmap = cmap;
                    G.pred_cb = (const uint16_t *)cmap;
                    G.succ_cb = G.pred_cb + (size_t)DF_CPU_VOCAB_SIZE * DF_CPU_SEL_RANK;
                }
            }
            close(cfd);
        }
    }

    barrier_init(&G.bar, n_threads);
    atomic_store_explicit(&G.job_gen, 0, memory_order_relaxed);
    atomic_store_explicit(&G.job_kind, JOB_NONE, memory_order_relaxed);

    pin_thread(0);
    for (int t = 1; t < n_threads; ++t) {
        pthread_create(&G.workers[t], NULL, worker_thread_main, (void *)(intptr_t)t);
    }

    dispatch_job(JOB_INIT_SHARDS);

    munmap(raw_map, G.raw_size);
    G.raw_base = NULL;
    G.raw_size = 0;

    G.ring_begin = 0;
    G.ring_end   = 0;
    G.initialized = true;
    return 0;
}

int df_cpu_init(const char *q8_0_path, const char *codebooks_path) {
    return df_cpu_init_ex(q8_0_path, codebooks_path, 0);
}

void df_cpu_reset_kv(void) {
    if (!G.initialized) return;
    G.ring_begin = 0;
    G.ring_end   = 0;
}

int df_cpu_num_threads(void) {
    return G.initialized ? G.n_threads : 0;
}

void df_cpu_free(void) {
    if (!G.initialized) return;

    atomic_store_explicit(&G.job_kind, (int)JOB_EXIT, memory_order_relaxed);
    atomic_fetch_add_explicit(&G.job_gen, 1, memory_order_release);
#ifdef DF_GFX1151
    syscall(SYS_futex, &G.job_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#endif
    for (int t = 1; t < G.n_threads; ++t) {
        pthread_join(G.workers[t], NULL);
    }

    for (int t = 0; t < G.n_threads; ++t) {
        if (G.thread_arena[t]) munmap(G.thread_arena[t], G.thread_arena_sz[t]);
    }
    if (G.f32_params)    munmap(G.f32_params, G.f32_params_sz);
    if (G.k_ring)        munmap(G.k_ring, G.kv_ring_bytes);
    if (G.scratch_arena) munmap(G.scratch_arena, G.scratch_sz);
    if (G.cb_mmap)       munmap(G.cb_mmap, G.cb_mmap_sz);

    memset(&G, 0, sizeof(G));
}

int df_cpu_absorb(const float *taps_f32, int pos0, int n_tok) {
    if (!G.initialized || !taps_f32 || n_tok <= 0) return -1;
    G.job_in    = taps_f32;
    G.job_pos0  = pos0;
    G.job_n_tok = n_tok;
    dispatch_job(JOB_ABSORB);
    return 0;
}

int df_cpu_forward_b8(const float *emb_b8_f32, int pos0,
                      float *h_out_7x2048, float *hp_out_7x256) {
    if (!G.initialized || !emb_b8_f32 || !h_out_7x2048 || !hp_out_7x256) return -1;
    G.job_in     = emb_b8_f32;
    G.job_pos0   = pos0;
    G.job_out_h  = h_out_7x2048;
    G.job_out_hp = hp_out_7x256;
    dispatch_job(JOB_DRAFT_B8);
    return 0;
}

int df_cpu_select_tokens(const float *hp_7x256,
                         const int32_t *top16_ids_7x16,
                         const float *top16_logits_7x16,
                         int32_t anchor_tok,
                         int32_t *draft_out_7) {
    if (!G.initialized || !G.pred_cb || !G.succ_cb ||
        !hp_7x256 || !top16_ids_7x16 || !top16_logits_7x16 || !draft_out_7) {
        return -1;
    }

    int32_t pred_id = anchor_tok;
    alignas(64) float p_vec[DF_CPU_SEL_RANK];

    for (int e = 0; e < DF_CPU_DRAFT_TOKS; ++e) {
        if (pred_id < 0 || pred_id >= DF_CPU_VOCAB_SIZE) pred_id = 0;
        const uint16_t *p_row = G.pred_cb + (size_t)pred_id * DF_CPU_SEL_RANK;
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
            const uint16_t *s_row = G.succ_cb + (size_t)cid * DF_CPU_SEL_RANK;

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
