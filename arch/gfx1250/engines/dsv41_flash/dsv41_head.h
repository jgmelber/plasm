// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_HEAD_H
#define DSV41_HEAD_H
#if defined(__AMDGCN__)
#define DS_HEAD_PTR __attribute__((address_space(1)))
#else
#define DS_HEAD_PTR
#endif

enum {
    DSV41_HEAD_LOCAL = 32320, DSV41_HEAD_VOCAB = 129280,
    DSV41_HEAD_TILES = 2020, DSV41_HEAD_LIMIT = 96,
    DSV41_DRAFT_ROUNDS = 5, DSV41_DRAFT_LIMIT = 16, DSV41_DRAFT_NOISE = 128799
};
// Embedding lookup for K_EMBED. Grid X = rows, WG256. In target
// mode ids has one token per row. In draft mode rows=5*batch and
// ids[batch,6] supplies the anchors in column 0. Other inputs are noise.
typedef struct {
    const unsigned DS_HEAD_PTR *ids;
    const unsigned short DS_HEAD_PTR *w; // local [32320,5120]
    float DS_HEAD_PTR *partial;          // [rows,5120] before reduction
    unsigned rows, rank_mode;            // rank in low 2 bits, bit 2 for draft
} Dsv41Embed;
typedef char dsv41_embed_size[(sizeof(Dsv41Embed)==32)?1:-1];

// One Markov round. Set top to zero before dispatch. Grid 253, WG256.
// At entry ids[b,step] is valid, and logits holds the base scores.
// The kernel adds the Markov bias for the current step only. Never
// issue the same step twice without restoring the base scores.
typedef struct {
    const unsigned DS_HEAD_PTR *ids;      // [batch,6]
    const unsigned short DS_HEAD_PTR *e;  // replicated [129280,256]
    const unsigned short DS_HEAD_PTR *w;  // local [32320,256]
    float DS_HEAD_PTR *logits;            // [batch,5,32320]
    unsigned long long DS_HEAD_PTR *top;   // [batch]
    unsigned batch, step, rank, reserved;
} Dsv41Markov;
typedef char dsv41_markov_size[(sizeof(Dsv41Markov)==56)?1:-1];

// One workgroup for all rows. Each peer address points to the start
// of a [2,4,96] u64 array initialized to zero. Switch parity on every
// exchange, even across step boundaries. Fail the step on a nonzero
// error flag. Drain all ranks and reset inboxes before reusing them.
typedef struct {
    unsigned long long DS_HEAD_PTR *top;     // local [rows], zeroed here
    unsigned long long DS_HEAD_PTR *peer[4]; // all ranks, including local
    unsigned DS_HEAD_PTR *out;              // [rows] or [rows,6] at column step+1
    unsigned DS_HEAD_PTR *error;            // sticky u32 initialized to 0
    unsigned rows, rank, parity, column;    // column=0 contiguous, 1..5 draft
} Dsv41TopExchange;
typedef char dsv41_top_exchange_size[(sizeof(Dsv41TopExchange)==72)?1:-1];

// Pass the struct by value. All matrices use row major order.
// BF16 bases have 32-byte alignment. A group has 256 threads.
// Grid X = 2020 * ceil(rows / R) with R=16 for head, 48 for head48.
typedef struct {
    const unsigned short DS_HEAD_PTR *x;  // [rows,5120] normalized
    const unsigned short DS_HEAD_PTR *w;  // [32320,5120] vocab shard
    float DS_HEAD_PTR *logits;            // [rows,32320]
    unsigned rows, reserved;
} Dsv41Head;
// Greedy variant. Zero top[0..rows) before launch. Each top word
// contains the ordered FP32 score above the inverted global token ID.
typedef struct {
    const unsigned short DS_HEAD_PTR *x;
    const unsigned short DS_HEAD_PTR *w;
    unsigned long long DS_HEAD_PTR *top;
    unsigned rows, rank;
} Dsv41TopHead;
typedef char dsv41_top_head_size[(sizeof(Dsv41TopHead)==32)?1:-1];
typedef char dsv41_head_size[(sizeof(Dsv41Head)==32)?1:-1];
#endif
