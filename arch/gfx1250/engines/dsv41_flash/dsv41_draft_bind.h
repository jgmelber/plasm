// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_DRAFT_BIND_H
#define DSV41_DRAFT_BIND_H
#include "dsv41_draft.h"
#include "dsv41_advance.h"

// All addresses below are device addresses. The host does not dereference
// them. The caller validates host metadata with dsv41_advance_validate and
// allocates for max(target rows, 5*batch) working rows. Inputs to taps are
// the residual streams *at entry* to layers 37,38,39. The hidden scratch
// planes can be reused between target and draft.
typedef struct {
    const unsigned short *embed,*head;                 // local vocabulary
    const unsigned short *main_norm,*kv_norm;          // [5120], [3,512]
    const unsigned short *markov_embed,*markov_head;   // replicated, local
    const unsigned short *confidence;                  // [5376]
} Dsv41DraftWeights;

typedef struct {
    const unsigned *tokens;                 // [rows] target inputs
    const unsigned short *entry[3];         // [rows,4,5120] each
    const unsigned short *xn,*xb;           // normalized head input, raw collapse
    float *partial;                         // FP32 embedding output before TP4
    unsigned long long *top,*peers[4];      // accumulator, two-generation inboxes
    unsigned *top_ids,*error;               // [rows] and sticky flag
    unsigned char *taps;                    // [max_m,15360] followed by [max_m,480]
    float *proj,*kv;                        // [rows,5120], [rows,3,512]
    unsigned char *main_x;                  // [max_m,5120] followed by [max_m,160]
    const float *rot;                       // compact [rows,32,2]
    unsigned *dest;                         // [rows], host-filled when seed_only
    unsigned char *ring[3],*scales[3];      // physical rows in the three main pools

    // Decode only
    const Dsv41DraftRun *runs;
    const int *swa_ptr,*swa_ids;            // target extend CSR
    unsigned *accepted,*next,*positions;    // [B], [B,6], [B,5]
    int *maps;                              // (675*B+2) int32 words
    float *logits,*scores;                  // [5*B,32320], [B,5]
} Dsv41DraftBuffers;

typedef struct {
    unsigned rows,batch,rank,parity;        // target exchange uses this parity
    unsigned capacity,seed_only,zero_src;   // ring capacity in rows per layer
    unsigned max_m;                         // E3 arena row capacity for scale plane offsets
} Dsv41DraftShape;

typedef struct {
    Dsv41Embed target_embed;
    Dsv41DraftTap tap[3];
    Dsv41TopHead target_head;
    Dsv41TopExchange target_exchange;
    Dsv41DraftNorm norm;
    Dsv41DraftKV kv;
    unsigned top_groups,base_groups,next_parity;
    // Unused fields below are unspecified for seed-only.
    Dsv41Advance advance;
    Dsv41Embed draft_embed;
    Dsv41Head base;
    Dsv41Markov markov[5];
    Dsv41TopExchange exchange[5];
    Dsv41Confidence confidence;
} Dsv41DraftDispatch;

/* Advance covers a leading prefix of the target rows. Zero for pure seed. */
#ifdef __cplusplus
extern "C"
#endif
int dsv41_draft_bind_rows(const Dsv41DraftShape *s,const Dsv41DraftWeights *w,
                     const Dsv41DraftBuffers *b,Dsv41DraftDispatch *out,unsigned verify_rows);
#ifdef __cplusplus
extern "C"
#endif
int dsv41_draft_bind(const Dsv41DraftShape *s,const Dsv41DraftWeights *w,
                     const Dsv41DraftBuffers *b,Dsv41DraftDispatch *out);
#endif
