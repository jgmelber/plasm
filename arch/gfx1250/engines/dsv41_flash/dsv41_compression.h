// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_COMPRESSION_H
#define DSV41_COMPRESSION_H
#include "dsv41_index_plan.h"
#include "dsv41_e24a_abi.h"

#define DSV41_NO_TAIL UINT32_MAX

/* A slot consists of 512 V and 512 gate elements in two FP32 planes.
 * A request keeps the same slot numbers in every ratio-two owner layer.
 * Ranges must belong to live requests and must not overlap. */
typedef struct {
    uint32_t base, count;
    uint32_t prior;         /* committed slot if first_position odd, else NO_TAIL */
    uint32_t verify;        /* 1 = any accepted prefix, 0 = all or none */
} Dsv41TailState;

typedef struct {
    uint32_t n_emit,n_tails,ratio,n_runs;
    Dsv41Csa2Emit emit[DSV41_BATCH_ROWS];
    Dsv41Csa2Tail tails[DSV41_BATCH_ROWS];
    uint32_t start[DSV41_BATCH_ROWS+1],prior[DSV41_BATCH_ROWS];
    uint32_t verify[DSV41_BATCH_ROWS],after[DSV41_BATCH_ROWS];
} Dsv41CompressionPlan;

/* At most 96 rows in batch order. Use the runs that built index. The
 * ratio-one owner takes states=NULL and slots=0. Reindex has no append. */
int dsv41_compression_plan(const Dsv41IndexRun *runs,uint32_t count,
                           const Dsv41IndexPlan *index,const Dsv41TailState *states,
                           uint32_t slots,Dsv41CompressionPlan *out);

/* Return the slot to retain for a request at its accepted token boundary.
 * accepted is the actual number of input rows committed from this run. */
int dsv41_compression_accept(const Dsv41CompressionPlan *plan,uint32_t run,
                             uint32_t accepted,uint32_t *slot);

/* Set the E2-4a table fields and the persistent partial state pointers.
 * Other fields are supplied by the engine. Return the workgroup count. */
int dsv41_compression_bind(const Dsv41CompressionPlan *plan,float *prev_v,float *prev_g,
                           Dsv41Csa2CompressArgs *args);
#endif
