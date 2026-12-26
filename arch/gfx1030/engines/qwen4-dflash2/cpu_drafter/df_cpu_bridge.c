// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include "dflash2_cpu.h"
#include "df_lmhead_kbin.h"

#include <immintrin.h>
#include <math.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Weakly linked symbols from qwen4_dflash2_kfd (gguf_qwen4.o + kfd.o).
// Resolved automatically when linked into qwen4_dflash2_kfd; NULL in standalone unit tests.
__attribute__((weak)) extern void     qwen4_embed_token(int tok_id, float *dst_f32_2048);
__attribute__((weak)) extern uint64_t g_output_w;
__attribute__((weak)) extern uint64_t kfd_alloc(uint64_t size, uint64_t flags);
__attribute__((weak)) extern void     kfd_enqueue(uint64_t kernel_desc_va, uint64_t kernarg_va,
                                                  uint32_t grid_x, uint32_t block_x,
                                                  uint32_t lds_bytes, uint32_t barrier_flag);
__attribute__((weak)) extern int64_t  kfd_sync(void);

// AMDKFD allocation flags (from ../kfd_consts.inc)
#define KFD_MEM_VRAM            0x00000001ULL
#define KFD_MEM_GTT             0x00000002ULL
#define KFD_MEM_UNCACHED        0x02000000ULL
#define KFD_MEM_COHERENT        0x04000000ULL
#define KFD_MEM_NO_SUBSTITUTE   0x10000000ULL
#define KFD_MEM_PUBLIC          0x20000000ULL
#define KFD_MEM_EXECUTABLE      0x40000000ULL
#define KFD_MEM_WRITABLE        0x80000000ULL
#define KFD_ALLOC_GTT_COHERENT  (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
#define KFD_ALLOC_VRAM_PUBLIC   (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)

#define DF_REL_Q8_PATH "qwen4-dflash2/dflash2_q8_0.bin"
#define DF_REL_CB_PATH "qwen4-dflash2/dflash2_codebooks.bin"

#define DF_LMHEAD_N_CHUNKS (DF_CPU_VOCAB_SIZE / 128) // 1940

static const char *g_q8_path   = NULL;
static const char *g_cb_path   = NULL;
static const char *g_model_dir = NULL;
static int         g_n_threads = 0; // 0 = auto (64T sweet spot on 9995WX)

static df_bridge_embed_fn         g_embed_hook  = NULL;
static df_bridge_lmhead_topk16_fn g_lmhead_hook = NULL;

static bool     g_bridge_ready = false;
static bool     g_gpu_lm_ready = false;

// 64B-aligned host scratch buffers (zero per-call malloc!)
static alignas(64) float g_mask_emb[DF_CPU_HIDDEN_SIZE];
static alignas(64) float g_emb_b8[DF_CPU_BLOCK_SIZE * DF_CPU_HIDDEN_SIZE];
static alignas(64) float g_taps_host[DF_CPU_BLOCK_SIZE * DF_CPU_TAPS_DIM];
static alignas(64) float g_h_out[DF_CPU_DRAFT_TOKS * DF_CPU_HIDDEN_SIZE];
static alignas(64) float g_hp_out[DF_CPU_DRAFT_TOKS * DF_CPU_SEL_RANK];
static alignas(64) int32_t g_top16_ids[DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK];
static alignas(64) float   g_top16_logits[DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK];

// GPU KFD buffers for fused B=7 Q4_0 target lm_head + top-16
static uint64_t g_gpu_code_va = 0; // +0x0000: lmhead_b7_topk16_r128, +0x2000: topk16_s2_r128
static uint64_t g_gpu_xq8_va  = 0; // 7 * 2560 = 17,920 B (GTT_COHERENT)
static uint64_t g_gpu_pv_va   = 0; // 7 * 1940 * 16 * 4 = 869,120 B (VRAM_PUBLIC)
static uint64_t g_gpu_pi_va   = 0; // 7 * 1940 * 16 * 4 = 869,120 B (VRAM_PUBLIC)
static uint64_t g_gpu_io_va   = 0; // 4096 B GTT_COHERENT: +0x000 out_val, +0x400 out_idx, +0x800 ka_s1, +0x900 ka_s2

void df_cpu_bridge_set_paths(const char *q8_0_path, const char *codebooks_path, int n_threads) {
    g_q8_path   = q8_0_path;
    g_cb_path   = codebooks_path;
    g_n_threads = n_threads;
}

void df_cpu_bridge_set_model_dir(const char *model_dir) {
    g_model_dir = model_dir;
}

static const char *resolve_model_path(char *dst, size_t dst_sz, const char *rel) {
    const char *dir = g_model_dir;
    if (!dir || !dir[0]) dir = getenv("PLASM_MODEL_DIR");
    if (dir && dir[0]) {
        snprintf(dst, dst_sz, "%s/%s", dir, rel);
        return dst;
    }
    snprintf(dst, dst_sz, "models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "../../../models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "../../../../models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "models/%s", rel);
    return dst;
}

void df_cpu_bridge_set_hooks(df_bridge_embed_fn embed_fn, df_bridge_lmhead_topk16_fn lmhead_fn) {
    g_embed_hook  = embed_fn;
    g_lmhead_hook = lmhead_fn;
}

void df_cpu_bridge_shutdown(void) {
    if (g_bridge_ready) {
        df_cpu_free();
        g_bridge_ready = false;
    }
    g_gpu_lm_ready = false;
}

// Quantize [7, 2048] FP32 -> [7, 64] Q8_1 blocks (40 bytes/block: f32 d, f32 s, int8 q[32])
static void quantize_b7_q8_1(const float *src_7x2048, uint8_t *dst_q8) {
    for (int t = 0; t < DF_CPU_DRAFT_TOKS; ++t) {
        const float *row = src_7x2048 + (size_t)t * DF_CPU_HIDDEN_SIZE;
        uint8_t *out_row = dst_q8 + (size_t)t * 2560;
        for (int b = 0; b < 64; ++b) {
            const float *x = row + b * 32;
            uint8_t *blk = out_row + b * 40;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(x[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            int8_t *qs = (int8_t *)(blk + 8);
            for (int j = 0; j < 32; ++j) {
                int v = (int)lrintf(x[j] * inv_d);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qs[j] = (int8_t)v;
                sum_q += v;
            }
            float s = d * (float)sum_q;
            memcpy(blk + 0, &d, 4);
            memcpy(blk + 4, &s, 4);
        }
    }
}

static int init_gpu_lmhead(void) {
    if (g_gpu_lm_ready) return 0;
    if (!kfd_alloc || !kfd_enqueue || !kfd_sync || !&g_output_w || g_output_w == 0) {
        return -10;
    }

    g_gpu_code_va = kfd_alloc(16384, KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE);
    g_gpu_xq8_va  = kfd_alloc(DF_CPU_DRAFT_TOKS * 2560, KFD_ALLOC_VRAM_PUBLIC);
    g_gpu_pv_va   = kfd_alloc((uint64_t)DF_CPU_DRAFT_TOKS * DF_LMHEAD_N_CHUNKS * 16 * 4, KFD_ALLOC_VRAM_PUBLIC);
    g_gpu_pi_va   = kfd_alloc((uint64_t)DF_CPU_DRAFT_TOKS * DF_LMHEAD_N_CHUNKS * 16 * 4, KFD_ALLOC_VRAM_PUBLIC);
    g_gpu_io_va   = kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    if (!g_gpu_code_va || !g_gpu_xq8_va || !g_gpu_pv_va || !g_gpu_pi_va || !g_gpu_io_va) {
        return -11;
    }

    memcpy((void *)(g_gpu_code_va + 0x0000), k_df_lmhead_q4_0_b7_topk16_r128_bin,
           sizeof(k_df_lmhead_q4_0_b7_topk16_r128_bin));
    memcpy((void *)(g_gpu_code_va + 0x2000), k_df_topk16_s2_r128_bin,
           sizeof(k_df_topk16_s2_r128_bin));

    // Pre-populate static kernarg packets (only g_gpu_xq8_va contents change per step!)
    uint64_t ka_s1 = g_gpu_io_va + 0x800;
    *(uint64_t *)(ka_s1 + 0x00) = g_gpu_pv_va;
    *(uint64_t *)(ka_s1 + 0x08) = g_gpu_pi_va;
    *(uint64_t *)(ka_s1 + 0x10) = g_output_w;
    *(uint64_t *)(ka_s1 + 0x18) = g_gpu_xq8_va;
    *(uint32_t *)(ka_s1 + 0x20) = DF_CPU_VOCAB_SIZE;
    *(uint32_t *)(ka_s1 + 0x24) = DF_LMHEAD_N_CHUNKS;
    *(uint32_t *)(ka_s1 + 0x28) = 2560;
    *(uint32_t *)(ka_s1 + 0x2C) = 0;

    uint64_t ka_s2 = g_gpu_io_va + 0x900;
    *(uint64_t *)(ka_s2 + 0x00) = g_gpu_io_va + 0x000; // out_val [7*16]
    *(uint64_t *)(ka_s2 + 0x08) = g_gpu_io_va + 0x400; // out_idx [7*16]
    *(uint64_t *)(ka_s2 + 0x10) = g_gpu_pv_va;
    *(uint64_t *)(ka_s2 + 0x18) = g_gpu_pi_va;
    *(uint32_t *)(ka_s2 + 0x20) = DF_LMHEAD_N_CHUNKS * 16;
    *(uint32_t *)(ka_s2 + 0x24) = 0;

    g_gpu_lm_ready = true;
    return 0;
}

static int run_gpu_lmhead_topk16(const float *h_out_7x2048,
                                 int32_t *top16_ids_7x16,
                                 float *top16_logits_7x16) {
    int rc = init_gpu_lmhead();
    if (rc < 0) return rc;

    uint8_t tmp_q8[DF_CPU_DRAFT_TOKS * 2560] __attribute__((aligned(64)));
    quantize_b7_q8_1(h_out_7x2048, tmp_q8);
    memcpy((void *)g_gpu_xq8_va, tmp_q8, sizeof(tmp_q8));
    __builtin_ia32_sfence();

    /* barrier=2 (acq=SYSTEM) invalidates GL2 once so all 1940 WGs read fresh VRAM x_q8 from L2/MALL! */
    kfd_enqueue(g_gpu_code_va + 0x0000, g_gpu_io_va + 0x800,
                DF_LMHEAD_N_CHUNKS * 64, 64, 8448, 2);
    kfd_enqueue(g_gpu_code_va + 0x2000, g_gpu_io_va + 0x900,
                DF_CPU_DRAFT_TOKS * 256, 256, 64, 1);
    if (kfd_sync() < 0) return -12;

    memcpy(top16_logits_7x16, (const void *)(g_gpu_io_va + 0x000),
           DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK * sizeof(float));
    memcpy(top16_ids_7x16, (const void *)(g_gpu_io_va + 0x400),
           DF_CPU_DRAFT_TOKS * DF_CPU_SEL_TOPK * sizeof(int32_t));
    return 0;
}

static int ensure_bridge_init(void) {
    if (g_bridge_ready) return 0;

    char q8_buf[512];
    char cb_buf[512];
    const char *q8 = g_q8_path;
    if (!q8 || !q8[0]) q8 = getenv("DF_Q8_PATH");
    if (!q8 || !q8[0]) q8 = getenv("DF_CPU_Q8_PATH");
    if (!q8 || !q8[0]) q8 = resolve_model_path(q8_buf, sizeof(q8_buf), DF_REL_Q8_PATH);

    const char *cb = g_cb_path;
    if (!cb || !cb[0]) cb = getenv("DF_CB_PATH");
    if (!cb || !cb[0]) cb = getenv("DF_CPU_CB_PATH");
    if (!cb || !cb[0]) cb = resolve_model_path(cb_buf, sizeof(cb_buf), DF_REL_CB_PATH);

    int rc = df_cpu_init_ex(q8, cb, g_n_threads);
    if (rc < 0) return rc;

    df_bridge_embed_fn emb = g_embed_hook ? g_embed_hook : qwen4_embed_token;
    if (!emb) return -2;
    emb(DF_CPU_MASK_TOK_ID, g_mask_emb);

    // Pre-allocate GPU fused LM head buffers during prefill (avoids kfd_alloc on decode step 0)
    if (!g_lmhead_hook && kfd_alloc && &g_output_w && g_output_w != 0) {
        rc = init_gpu_lmhead();
        if (rc < 0) return rc;
    }

    g_bridge_ready = true;
    return 0;
}

// Fast 64-byte burst streaming read from WC PCIe BAR (KFD_ALLOC_VRAM_PUBLIC)
static void stream_read_bar(void *dst, const void *src, size_t nbytes) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)s | (uintptr_t)d) & 63) == 0) {
        size_t n64 = nbytes & ~(size_t)63;
        for (size_t i = 0; i < n64; i += 64) {
            __m512i v = _mm512_stream_load_si512((void *)(s + i));
            _mm512_store_si512((__m512i *)(d + i), v);
        }
        if (n64 < nbytes) memcpy(d + n64, s + n64, nbytes - n64);
    } else {
        memcpy(d, s, nbytes);
    }
}

// ============================================================================
// DRAFTER_ABI.md System V AMD64 Entry Point
// ============================================================================
int df_cpu_draft_b8(
    const float *taps_f32,   // rdi: [n_acc, 10240] FP32 target taps
    int          n_acc,      // esi: number of newly accepted tokens to absorb (0..8)
    int          pos0,       // edx: starting sequence position of those n_acc tokens
    int          anchor_tok, // ecx: verified anchor token ID (t_0) at position pos0 + n_acc
    int         *draft_out_7 // r8 : output array of 7 drafted token IDs (d_0 .. d_6)
) {
    if (n_acc < 0 || n_acc > DF_CPU_BLOCK_SIZE || pos0 < 0) {
        return -1;
    }

    int rc = ensure_bridge_init();
    if (rc < 0) return rc;

    // Reset circular KV ring if starting a fresh sequence at pos0 == 0
    if (pos0 == 0 && n_acc > 0) {
        df_cpu_reset_kv();
    }

    // 1. Absorb newly accepted target taps into CPU KV ring
    if (n_acc > 0) {
        if (!taps_f32) return -3;
        size_t nbytes = (size_t)n_acc * DF_CPU_TAPS_DIM * sizeof(float);
        stream_read_bar(g_taps_host, taps_f32, nbytes);
        rc = df_cpu_absorb(g_taps_host, pos0, n_acc);
        if (rc < 0) return rc;
    }

    // 2. Absorb-only mode (prompt prefill chunks: anchor_tok == -1, draft_out_7 == NULL)
    if (anchor_tok < 0 || draft_out_7 == NULL) {
        return 0;
    }

    // 3. Build B=8 input embeddings: [embed(anchor_tok), mask_emb x 7]
    df_bridge_embed_fn emb = g_embed_hook ? g_embed_hook : qwen4_embed_token;
    if (!emb) return -4;
    emb(anchor_tok, g_emb_b8);
    for (int i = 1; i < DF_CPU_BLOCK_SIZE; ++i) {
        memcpy(g_emb_b8 + (size_t)i * DF_CPU_HIDDEN_SIZE,
               g_mask_emb, DF_CPU_HIDDEN_SIZE * sizeof(float));
    }

    // 4. Run 5-layer L3-resident AVX-512 VNNI DFlash2 drafter on CPU
    int draft_pos0 = pos0 + n_acc;
    rc = df_cpu_forward_b8(g_emb_b8, draft_pos0, g_h_out, g_hp_out);
    if (rc < 0) return rc;

    // 5. Target LM Head + Exact Top-16 (fused R=128 GPU kernel or unit-test hook)
    if (g_lmhead_hook) {
        rc = g_lmhead_hook(g_h_out, g_top16_ids, g_top16_logits);
    } else {
        rc = run_gpu_lmhead_topk16(g_h_out, g_top16_ids, g_top16_logits);
    }
    if (rc < 0) return rc;

    // 6. Exact CPU CandidateSelector greedy bigram lattice walk (< 1 us)
    return df_cpu_select_tokens(g_hp_out, g_top16_ids, g_top16_logits,
                                anchor_tok, draft_out_7);
}
