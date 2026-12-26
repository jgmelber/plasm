// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// pf_ref.h - float64 references for the qwen4 prefill matrix kernels (pf_*), gfx11.0 port.
// Weight blocks are ggml's in-memory formats exactly as Plasm holds them after its load-time repack
// (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS; BF16; F32). Activations for the iu8 kernels are Plasm's
// Q8_1 blocks {f32 d, f32 s, int8 q[32]} (40 B), produced by pf_quant_q8_1 (Plasm's f32 sequence).
#ifndef PF_REF_H
#define PF_REF_H
#include <stdint.h>
#include <stddef.h>

enum { PF_Q4_0 = 2, PF_Q8_0 = 8, PF_Q4_K = 12, PF_Q5_K = 13, PF_Q6_K = 14, PF_IQ4_XS = 23, PF_BF16 = 30, PF_F32 = 0 };

int pf_blk_vals(int type);                 // values per block (32 or 256; 1 for BF16/F32)
int pf_blk_bytes(int type);                // bytes per block
size_t pf_row_bytes(int type, int k);      // bytes of one row of k values

double pf_f16(uint16_t h);
double pf_bf16(uint16_t b);
uint16_t pf_f32_to_f16(float f);

// Decode one row of k values (exact ggml semantics, computed in float64).
void pf_dequant_row(int type, const void *row, double *out, int k);

// Plasm Q8_1 quantizer (k_quant_q8_1 / WAVE32_QUANT_Q8_1): d = amax * (1/127)f, inv = 127 * (1/amax),
// q = clamp(rint(x * inv), -127, 127), s = d * sum(q). n % 32 == 0. Out: n/32 blocks of 40 B.
void pf_quant_q8_1(const float *x, uint8_t *out, int n);
// Decode Q8_1 to float64 (d * q).
void pf_deq_q8_1(const uint8_t *in, double *out, int n);

// Y[m][n] = sum_k X[m][k] * W[n][k] in float64. X: C rows of Q8_1 (k/32 blocks each), W: N rows of type.
// Y row stride ldy (floats).
void pf_ref_mm_q8(const uint8_t *X, int C, int K, int type, const uint8_t *W, int N, double *Y, int ldy);
// Bound for the error check: B[m][n] = sum_k |X[m][k] * W[n][k]|.
void pf_ref_mm_q8_abs(const uint8_t *X, int C, int K, int type, const uint8_t *W, int N, double *B, int ldy);
// BF16 weights with f32 activations: Y[m][n] = sum_k X[m][k] * W[n][k].
void pf_ref_mm_bf16(const float *X, int C, int K, const uint16_t *W, int N, double *Y, int ldy);
// h = silu(g) * u for gate/up rows (float64): G, U are [C][N] float64.
void pf_ref_swiglu(const double *G, const double *U, int C, int N, double *Hd);

// MoE grouping reference: ids [C][8] (u32), w [C][8]. einfo[e] = {off, cnt}; slot_tok/slot_w by slot;
// tok_slot[C][8]. Slots of expert e in ascending token order.
void pf_ref_group(const uint32_t *ids, const float *w, int C, uint32_t *einfo, uint32_t *slot_tok,
                  float *slot_w, uint32_t *tok_slot);
// M-tile list of pf_gemm_moe_group for tile height bm, from einfo: the slots of each expert, experts ascending,
// cut into tiles {e, first slot, rows <= bm, 0}. tiles: 4 u32 per tile, room for one tile per slot.
// Returns the number of tiles.
int pf_ref_tiles(const uint32_t *einfo, int bm, uint32_t *tiles);
// deterministic test data
void pf_rand_seed(uint64_t s);
uint32_t pf_rand_u32(void);
float pf_rand_f(float a, float b);
void pf_rand_blocks(int type, uint8_t *p, size_t nblk);
#endif
