/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Glue between text batch metadata (text/dsv41_text.h) and the step executor.
 *
 *   dsv41_text_prepare(cfg, runs, n, seed, parity, &x.t)      scheduler, host
 *   dsv41_engine_text_step(e, &x, why)                         bind all ranks, inputs to arenas, enqueue + kick
 *   kfd_mgpu_sync_all()                                        caller drains all ranks
 *   dsv41_engine_text_finish(e, &x, res, &parity, why)         read back, check, advance request states
 *
 * Per rank: the wire is copied (dsv41_text_export) to x.wire[r], a GPU-visible copy at the same VA for
 * the rank; B_TOKENS / B_POS / B_SWA_PIDS (+ B_DDEST on seed) are written in the rank's arena; the
 * rank's Dsv41Bind gets the draft / Engram / CSR / ext bindings and the index setup for this step.
 * The draft and Engram bind blocks live in x and must stay unchanged until the step drains.
 * Results: B_TOP_IDS [rows], B_DKEEP [batch], B_DNEXT [batch][6], B_LAMPORT_ERR, B_DERR (exchange).
 */
#ifndef DSV41_ENGINE_TEXT_H
#define DSV41_ENGINE_TEXT_H
#include "dsv41_engine.h"
#include "text/dsv41_text.h"

typedef struct {
    Dsv41TextBatch    t __attribute__((aligned(64)));   /* from dsv41_text_prepare */
    Dsv41TextWire    *wire[EN_RANKS];    /* GPU-visible per-rank wire copies (16 B aligned) */
    Dsv41IndexSetup   in[EN_RANKS];
    Dsv41IndexBound  *out[EN_RANKS];     /* GPU-visible index output per rank */
    Dsv41DraftInputs  d[EN_RANKS];
    Dsv41EngramBind   g[EN_RANKS];
    uint32_t          stepped;           /* 1 between step and finish */
    uint32_t          seed_head;         /* this step used K_SEED_HEAD: TOP_IDS holds T run-end tops */
    uint32_t          top[4][96];        /* run-end tops scattered to their rows (seed head) */
} Dsv41EngineText;

/* the engine's fixed per-rank Engram tables / gate weights are kept: only row_ids and mask come from
 * the batch (pass them in g before the first step: table_w, table_s, gw per rank) */
int dsv41_engine_text_step(Dsv41Engine *e, Dsv41EngineText *x, const char **why);
int dsv41_engine_text_finish(Dsv41Engine *e, Dsv41EngineText *x, Dsv41TextResult *res, uint32_t *parity,
                             const char **why);
#endif
