/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash kernel argument builders (E3-K, Plasm, own source; freestanding C, no libc).
 *
 * dsv41_kargs_build() writes the kernarg block of every launch of a plan for one TP rank. Addresses:
 *  - arena buffers: arena_va[rank] + arena.off[b]. Every rank uses the same arena layout, so a peer's
 *    buffer is arena_va[peer] + off[b] (arena_va[] as mapped in this rank's address space, P2P).
 *  - MXFP8 buffers hold codes [max_m][row] then E8M0 scales [max_m][row/32] at + max_m * row.
 *  - Lamport inbox slot k: 4 source sub-slots of max_m * 5120 bf16; source r at + r * max_m * 10240.
 *    A push from rank r writes sub-slot r of inbox k on every rank (n_dst = 4, dst[q] on rank q);
 *    the seam on rank q reads its 4 sub-slots in rank order.
 *  - grouped GEMM outputs are row major [M][G * N] (ldy = G * N, y_g = N), so the plain
 *    TO_MXFP8 path and the fused epilogue see the same layout.
 *  - inputs that live outside the arena: ext[b]; KV pools per layer: pool[L]; attention CSR per
 *    layer class: csr[ratio class]; weights: w[layer][Dsv41Weight].
 * Launches whose kernel has no builder yet get a zero block and are counted in *unbuilt.
 */
#ifndef DSV41_KARGS_H
#define DSV41_KARGS_H
#include "dsv41_step_plan.h"
#include "dsv41_draft_bind.h"
#include "dsv41_index_plan.h"
struct Dsv41IndexBound;

/* Layer 1 then 14. table_w and table_s are shared across ranks.
 * row_ids: [M][24] int32, generated separately per layer. gw: [4][5120]
 * float32 product of q_weight and k_weight. mask is optional [M] u8. */
typedef struct {
    uint64_t row_ids[2],table_w[2],table_s[2],gw[2],mask;
} Dsv41EngramBind;

/* External weights + KV banks. B_DRUN, B_DROPE and B_DDIRECT are in ext[].
 * B_DDEST is host-filled before a seed plan. B_DTBOX and B_DERR start at
 * zero and remain live across steps. Caller advances parity after a seed
 * plan only (one exchange, vs six for decode). */
typedef struct {
    Dsv41DraftWeights weights;
    uint64_t kv[3],ks[3];
    uint32_t capacity,parity,batch;
    uint32_t seed_end[16];    /* PL_SEED_HEAD: row of each run's last input (run.first + width - 1), batch entries */
} Dsv41DraftInputs;

typedef struct { uint64_t a, b, c, d; } Dsv41WRef;        /* fields per Dsv41Weight, see the enum */

typedef struct {
    uint64_t swa_kv, swa_sc;          /* [rows][512] e4m3, [rows][16] e8m0 */
    uint64_t comp_kv, comp_sc;        /* compressed pool of the layer's owner (0 for layers 0, 1) */
    uint64_t prev_v, prev_g;          /* owners: persistent CSA2 partial state [slots][512] f32, one plane each
                                         (in == out). The host gives every request its own slots (4 for
                                         verify width 6) and never overwrites a slot read in the same step. */
} Dsv41Pool;

typedef struct {                      /* per step, per compression ratio class: written by the host */
    uint64_t emit, tail;              /* Dsv41Csa2Emit [n_emit], Dsv41Csa2Tail [n_tails] */
    uint32_t n_emit, n_tails;
} Dsv41Csa2Step;

typedef struct {
    uint64_t indptr_prefix, indices_prefix, indptr_extend, indices_extend;   /* int32, OPUS CSR */
    int32_t  total_pages, total_tokens;
} Dsv41Csr;

typedef struct {
    int             rank;                 /* 0..3 */
    uint64_t        arena_va[4];          /* arena base of every rank, in this rank's address space */
    uint64_t        ext[B_COUNT];         /* buffers outside the arena (0 = in the arena) */
    uint64_t        rot[2];               /* RoPE [max_pos][32][2] f32 (cos, sin): 0 = theta 1e4, no YaRN
                                             (layers 0, 1); 1 = theta 1.6e5 + YaRN (layers 2..39, SWA too).
                                             Launches declare B_ROT; ext[B_ROT] is not used. */
    uint64_t        first_coef;           /* [max_m][24] f32: pre (1,0,0,0), post (1,1,1,1), comb 0 */
    uint64_t        zero_stream;          /* [max_m][4][5120] bf16 zeros (R of the first seam) */
    Dsv41Pool       pool[PL_LAYERS];
    Dsv41Csr        csr[3];               /* by dsv41_layer_ratio class: 0 window only, 1 ratio 2, 2 ratio 1 */
    Dsv41Csa2Step   csa2[2];              /* 0: ratio-2 owners (2, 8, 14), 1: ratio-1 owner (20) */
    const Dsv41WRef (*w)[W_COUNT];        /* [PL_LAYERS + 4][W_COUNT] */
    const Dsv41DraftInputs *draft; /* required for dsv41_append_draft */
    const struct Dsv41IndexBound *index;
    const Dsv41EngramBind *engram;
} Dsv41Bind;

#define KARGS_ALIGN 64u
/* B_COUNTERS byte offsets (self-resetting u32 counters, zero at engine init) */
#define KC_SEAM   0u      /* ceil(M/4) u32: [0, 96) at M = 96 */
#define KC_ROUTER 128u
#define KC_MOE    512u    /* 80 u32 */
#define KC_GEMM   1024u   /* <= 768 u32 */

/* bytes of kernarg space the plan needs (sum of aligned karg sizes) */
uint64_t dsv41_kargs_bytes(const Dsv41Plan *p);
/* write kernargs into out (cap bytes); off[i] = offset of launch i; grid[i] (optional) = workgroups
 * to launch: l->grid_wgs, or the step-dependent count (CSA2: n_emit + n_tails); 0 = do not launch
 * (also every launch whose builder is not written yet: its block is zero).
 * 0 on success, else -1 (*why). */
/* 1 if launches of this kernel get a real kernarg block with this bind (a builder exists and its
 * inputs are bound: b->index for the index kernels, b->draft for embed/tap/head/exchange/DSpark),
 * else 0. Explicit status: a built launch may still have grid 0 for a step (empty CSA2 table); an
 * unbuilt one always has grid 0 and a zero block. */
int dsv41_kargs_built(const Dsv41Bind *b, int kernel);
int dsv41_kargs_build(const Dsv41Plan *p, const Dsv41Arena *a, const Dsv41Bind *b, uint8_t *out, uint64_t cap,
                      uint32_t *off, uint32_t *grid, uint32_t *unbuilt, const char **why);

/* address helpers (also used by the tests) */
uint64_t dsv41_buf_va(const Dsv41Arena *a, const Dsv41Bind *b, int rank, int buf);
uint64_t dsv41_inbox_sub(const Dsv41Arena *a);   /* bytes of one source sub-slot */

#endif
