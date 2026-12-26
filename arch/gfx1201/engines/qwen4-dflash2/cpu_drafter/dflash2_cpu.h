// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef DFLASH2_CPU_H
#define DFLASH2_CPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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
#define DF_CPU_MASK_TOK_ID  248077

// Initialize the 9995WX Zen 5 AVX-512 VNNI CPU DFlash2 drafter.
// - q8_0_path:      path to packed dflash2_q8_0.bin (272 MiB)
// - codebooks_path: path to host BF16 dflash2_codebooks.bin (243 MiB), or NULL if select_tokens unused
// Returns 0 on success, negative error code on failure.
int df_cpu_init(const char *q8_0_path, const char *codebooks_path);

// Extended initializer allowing explicit worker thread count (1..96, 0 = auto).
int df_cpu_init_ex(const char *q8_0_path, const char *codebooks_path, int n_threads);

// Reset the 2048-slot circular KV ring state (call between independent requests).
void df_cpu_reset_kv(void);

// Shut down the persistent worker pool and free all pinned/hugepage buffers.
void df_cpu_free(void);

// Return the active worker thread count.
int df_cpu_num_threads(void);

// Absorb n_tok target tapped hidden states [n_tok, 10240] (5 concatenated target layers)
// at absolute positions pos0 .. pos0 + n_tok - 1.
// Updates the 2048-slot CPU KV ring (ring_end = pos0 + n_tok, ring_begin = max(0, ring_end - 2048)).
// Returns 0 on success, negative on error.
int df_cpu_absorb(const float *taps_f32, int pos0, int n_tok);

// Run all 5 DFlash2 layers on B=8 input embeddings [8, 2048] at positions pos0 .. pos0 + 7
// using causal sliding-window GQA-8 over [ctx_kv | block_kv].
// Outputs:
//   h_out_7x2048: final RMSNormed hidden states for rows 1..7 ([7, 2048] float32, for target lm_head)
//   hp_out_7x256: selector hidden projection for rows 1..7 ([7, 256] float32, for df_cpu_select_tokens)
// Returns 0 on success, negative on error.
int df_cpu_forward_b8(const float *emb_b8_f32, int pos0,
                      float *h_out_7x2048, float *hp_out_7x256);

// High-level DRAFTER_ABI.md entry point called by qwen4_dflash2_kfd --draft cpu:
//   - taps_f32:    [n_acc, 10240] FP32 target taps (layers 20,24,28,32,36 x 2048)
//   - n_acc:       number of newly accepted tokens to absorb (0..8)
//   - pos0:        starting sequence position of those n_acc tokens
//   - anchor_tok:  verified anchor token ID (t_0) at position pos0 + n_acc (-1 = absorb-only)
//   - draft_out_7: output array of 7 drafted token IDs (NULL = absorb-only)
// Returns 0 on success, negative on error.
int df_cpu_draft_b8(const float *taps_f32, int n_acc, int pos0,
                    int anchor_tok, int *draft_out_7);

// Optional bridge configuration hooks (for standalone unit tests or custom model paths):
typedef void (*df_bridge_embed_fn)(int tok_id, float *dst_f32_2048);
typedef int  (*df_bridge_lmhead_topk16_fn)(const float *h_out_7x2048,
                                           int32_t *top16_ids_7x16,
                                           float *top16_logits_7x16);
void df_cpu_bridge_set_paths(const char *q8_0_path, const char *codebooks_path, int n_threads);
void df_cpu_bridge_set_model_dir(const char *model_dir);
void df_cpu_bridge_set_hooks(df_bridge_embed_fn embed_fn, df_bridge_lmhead_topk16_fn lmhead_fn);
void df_cpu_bridge_shutdown(void);

// Run exact CandidateSelector greedy bigram lattice walk on CPU (< 15 us):
//   hp_7x256:          [7, 256] float32 from df_cpu_draft_b8
//   top16_ids_7x16:    [7, 16] int32 token IDs from target lm_head top-16
//   top16_logits_7x16: [7, 16] float32 unary logits from target lm_head top-16
//   anchor_tok:        verified anchor token ID (at position pos0)
//   draft_out_7:       [7] int32 selected draft token IDs
// Returns 0 on success, negative on error.
int df_cpu_select_tokens(const float *hp_7x256,
                         const int32_t *top16_ids_7x16,
                         const float *top16_logits_7x16,
                         int32_t anchor_tok,
                         int32_t *draft_out_7);

#ifdef __cplusplus
}
#endif

#endif // DFLASH2_CPU_H
