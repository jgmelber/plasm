// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_PLAN_H
#define DSV41_INDEX_PLAN_H
#include "dsv41_rows.h"
#include "dsv41_index.h"
#include "dsv41_select.h"
#include "dsv41_index_key.h"
#include "dsv41_index_iqw.h"

enum {
    DSV41_INDEX_RATIO2=0,       /* layers 2,8,14 */
    DSV41_INDEX_SOURCE=1,       /* layer 20 */
    DSV41_INDEX_REINDEX=2,      /* layers 24,28,32,36 */
    DSV41_BATCH_ROWS=DSV41_ROWS,   /* dsv41_rows.h (was 96) */
    DSV41_INDEX_LEVELS=3
};

typedef struct {
    const uint32_t *pids;       /* readable full page table on the host */
    const uint32_t *device_pids;/* null means the same address */
    uint32_t n_pages, first_position, rows;
    /* persistent dense tiles (the engine's per-slot tile cache). 1 + offset into the setup's tile array
     * for the ratio-2 / ratio-1 tile list of this run, already filled for n_keys = (first_position+rows)/ratio;
     * 0 = build packed tiles as before. */
    uint32_t cache_r2, cache_r1;
    uint32_t checked_pages;     /* pids[0, checked_pages) already range-checked and unchanged (cache) */
} Dsv41IndexRun;

typedef struct {
    uint32_t rows;              /* all query rows, including short prefixes */
    uint32_t appends;           /* compression groups completed by this batch */
    uint32_t tiles;             /* 32-byte dense gather descriptors */
    uint32_t words;             /* uint32 scratch, reusable at the next layer */
    uint32_t prefix;            /* compact physical rows for OPUS */
    uint32_t candidates;        /* long ratio-one rows only */
    uint32_t scored;            /* rows that actually require scoring */
} Dsv41IndexSize;

typedef struct {
    uint32_t logical[2048], physical[2048];
} Dsv41IndexCandidates;

typedef struct {
    Dsv41IndexTile *tiles;              /* host writable, device readable */
    uint32_t *scratch;                  /* 16-byte aligned */
    uint32_t *prefix;                   /* compact output in OPUS order */
    Dsv41IndexCandidates *candidates;   /* retained from 20 through 36 */
    Dsv41IndexSize capacity;            /* tiles, words, prefix, candidates */
    uint32_t pages;                     /* number of physical full pages */
    uint8_t *q, *qs, *key, *ks;
    float *weights;
    const Dsv41IndexTile *tile_base;    /* base for Dsv41IndexRun.cache_r2/r1 (0 = no cached runs) */
    uint32_t tile_total;                /* tiles readable from tile_base */
} Dsv41IndexBuffers;

typedef struct {
    Dsv41IndexSize size;
    uint32_t phase, score_count, score_groups, select_count[3], select_groups[3];
    uint32_t ends[DSV41_BATCH_ROWS];
    int32_t prefix_ptr[DSV41_BATCH_ROWS+1];
    uint32_t dest[DSV41_BATCH_ROWS], origin[DSV41_BATCH_ROWS];
    Dsv41ScoreArgs score;
    Dsv41SelectArgs select[3];
    Dsv41ScoreRecord scores[DSV41_BATCH_ROWS];
    Dsv41SelectTask tasks[3][2*DSV41_BATCH_ROWS];
} Dsv41IndexPlan;

/* Shape only. Page contents are validated when the actual plan is built. */
int dsv41_index_size(const Dsv41IndexRun *runs,uint32_t count,uint32_t phase,
                     Dsv41IndexSize *size);

/* Construct directly in mapped, 64-byte aligned, stable storage. No allocator,
 * runtime, device read or dispatch. On error discard the result. Execute the
 * score launch (if present), then select[0], [1], [2], skipping zero groups.
 * Each launch must see all preceding writes. Keep the plan, tiles and all
 * page tables live and unchanged until dependent dispatches complete. */
int dsv41_index_plan(const Dsv41IndexRun *runs,uint32_t count,uint32_t phase,
                     const Dsv41IndexBuffers *buffers,Dsv41IndexPlan *plan);
typedef struct {
    const uint8_t *x,*xs,*w,*ws;           /* E2-2 normalized Q LoRA + packed wq_b */
    const float *rot;                      /* row positions [rows,32,2] */
    const uint16_t *hidden,*weights_proj;  /* BF16 [rows,5120] + [32,5120] */
    const uint16_t *latent,*wk,*knorm;     /* BF16 [appends,512] + [128,512] + [128] */
    const float *key_rot;                  /* positions plan.origin [appends,32,2] */
} Dsv41IndexInputs;

typedef struct {
    uint64_t query_arg,key_arg;
    uint32_t query_groups,key_groups;
    Dsv41IndexQW queries[DSV41_BATCH_ROWS/16];
    Dsv41IndexKey keys[DSV41_BATCH_ROWS/8];
} Dsv41IndexProjections;

/* Build the two independent projection dispatches. Pass the addresses of
 * query_arg and key_arg as kernel arguments. Skip zero group counts. Use
 * the same buffers and plan, no relocation, until scoring completes. */
int dsv41_index_bind(const Dsv41IndexInputs *inputs,const Dsv41IndexBuffers *buffers,
                     const Dsv41IndexPlan *plan,Dsv41IndexProjections *out);
#endif
