// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_STEP_H
#define DSV41_INDEX_STEP_H
#include "dsv41_kargs.h"
#include "dsv41_compression.h"

/* Inputs for a rank and a batch. Keep run page tables and tiles live
 * until attention completes. tiles and Dsv41IndexBound use CPU writable
 * memory at the same virtual address on the rank. Device buffers are
 * addresses only. index_ks and index_k have owners 2,8,14,20 in order.
 * All four planes share the physical 16-token page map. */
typedef struct {
    const Dsv41IndexRun *runs;
    uint32_t count, pages;
    const Dsv41TailState *states;
    uint32_t slots;
    Dsv41IndexTile *tiles;               /* sum of phase tile counts */
    uint32_t tile_count;
    uint32_t words;                      /* capacity of ext[B_IDX_SCORE] */
    Dsv41IndexCandidates *candidates;     /* layer 20 writes, layers 24..36 read */
    uint32_t candidate_count;
    uint64_t index_k[4], index_ks[4];
    const float *rot;                    /* CPU mirror of rot[1], cos/sin */
    uint32_t rot_rows;
    uint32_t cache_tiles;                /* persistent tile cache at tiles + tile_count (runs' cache_r2/r1) */
} Dsv41IndexSetup;

typedef struct Dsv41IndexBound {
    Dsv41IndexPlan plans[3];             /* ratio 2, source, reindex */
    Dsv41CompressionPlan compression[2];
    Dsv41IndexProjections proj[8];       /* 2,8,14,20,24,28,32,36 */
    /* rows up to PL_MAX_M_BIG (big mid-prefill steps): a->max_m <= PL_MAX_M_BIG bounds every row loop */
    Dsv41ScoreRecord other[2][PL_MAX_M_BIG]; /* separate key pointers for 8,14 */
    Dsv41ScoreArgs score[8];
    float q_rot[PL_MAX_M_BIG][64], key_rot[2][PL_MAX_M_BIG][64];
    uint32_t rows, rank, max_m;
    uint64_t arena_base;
} Dsv41IndexBound;

/* Prepared from an unmodified template (optionally with DSpark). All
 * nonzero groups are materialized into dst. Zero work is omitted. On
 * success b->index and the two compressed CSR prefix halves are bound.
 * On failure discard dst and out. No writes to the device-only planes. */
int dsv41_index_step(const Dsv41Plan *src, Dsv41Plan *dst, const Dsv41Arena *a,
                     Dsv41Bind *b, const Dsv41IndexSetup *in, Dsv41IndexBound *out);
/* Internal executor path. The caller must validate src first and
 * validate every distinct dst before building kernargs. */
int dsv41_index_expand_checked_template(const Dsv41Plan *src,Dsv41Plan *dst,const Dsv41Arena *a,
                     Dsv41Bind *b,const Dsv41IndexSetup *in,Dsv41IndexBound *out);
#endif
