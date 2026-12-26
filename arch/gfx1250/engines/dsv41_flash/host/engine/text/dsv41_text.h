// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_TEXT_H
#define DSV41_TEXT_H
#include "dsv41_index_step.h"
#include "dsv41_attention_rows.h"
#include "dsv41_engram_abi.h"

/* One live request. Position counts consumed inputs. The next anchor is
 * still pending after either a seed or a verify. Keep the four tail slots
 * assigned to this request while its compressed state is live. */
typedef struct {
    uint64_t id;
    uint32_t position,slot_base,prior,anchor;
    Dsv41EngramState history;
} Dsv41TextState;

typedef struct {
    Dsv41TextState *state;
    const uint32_t *tokens;                 /* prompt chunk or anchor + candidates */
    uint32_t rows,forced;                   /* forced=0 means greedy, else explicit cut */
    const uint32_t *swa;                    /* SWA page table starting at first_page */
    uint32_t first_page,n_swa;
    const uint32_t *pages,*device_pages;    /* full page map, CPU and optional device view */
    uint32_t n_pages;
} Dsv41TextRun;

typedef struct {
    const uint32_t *compressed;             /* [129280] from tokenizer */
    const Dsv41EngramSpec *eng;             /* [2], layers 1 and 14 */
    const float *plain;                     /* CPU copy of theta 10000 table */
    uint32_t rot_rows,swa_pages,slots;
} Dsv41TextConfig;

/* This block may be copied to a different per-rank base. No internal pointers. */
typedef struct {
    Dsv41DraftRun runs[DSV41_MAX_RUNS];     /* <= 16 with DSpark */
    uint32_t direct[5*DSV41_DRAFT_MAX];     /* draft row IDs [0, 5B) (80 at B = 16) */
    int32_t groups[2][DSV41_ROWS*24];
    float rot[DSV41_ROWS][64];
    int32_t empty[DSV41_ROWS+1],extend_ptr[DSV41_ROWS+1],extend_ids[DSV41_ROWS*128];
} Dsv41TextWire;

typedef struct {
    uint32_t rows,batch,seed,parity,swa_rows,slots;
    uint32_t no_logits; /* pure prefill only. No top read or exchange. The caller
                         * must restore any known pending anchor after replay. */
    uint32_t verifies,verify_rows; /* leading runs and rows consumed by ADVANCE */
    uint32_t plain;     /* set after prepare: seed runs without DSpark or seed head, logits on every row;
                         * the only steps with more than 16 runs (<= DSV41_MAX_RUNS) */
    Dsv41TextState *live[DSV41_MAX_RUNS],before[DSV41_MAX_RUNS];
    Dsv41IndexRun runs[DSV41_MAX_RUNS];
    Dsv41TailState tails[DSV41_MAX_RUNS];
    uint32_t tokens[DSV41_ROWS],pos[DSV41_ROWS],phys[DSV41_ROWS];   /* dsv41_rows.h */
    int32_t compressed[DSV41_ROWS];
    Dsv41TextWire wire __attribute__((aligned(64)));
} Dsv41TextBatch;

typedef struct {
    const uint32_t *top_ids;                /* [rows] */
    const uint32_t *keep,*next;             /* [verifies], [verifies,6], absent if seed */
    uint32_t lamport_error,exchange_error;
} Dsv41TextReadback;

typedef struct {
    uint32_t accepted;                      /* count of inputs consumed */
    uint32_t next[6];                       /* valid column 0 only for seed */
    float conf[5];                          /* DSpark confidence logits of next[1..5] (verify runs; else 0) */
} Dsv41TextResult;

void dsv41_text_init(Dsv41TextState *state,uint64_t id,uint32_t base);
/* First verifies runs are decode. All remaining runs are prefill.
 * seed is true only when verifies is zero (one top exchange). Up to 16 runs, or up to
 * DSV41_MAX_RUNS seed runs for a plain step (set plain after prepare). */
int dsv41_text_prepare_mixed(const Dsv41TextConfig *cfg,const Dsv41TextRun *runs,
                       uint32_t count,uint32_t verifies,uint32_t parity,Dsv41TextBatch *out);
int dsv41_text_prepare(const Dsv41TextConfig *cfg,const Dsv41TextRun *runs,
                       uint32_t count,uint32_t seed,uint32_t parity,Dsv41TextBatch *out);
/* Optional copy into a distinct full-size per-rank wire. Returns the
 * bytes written. Inactive elements are untouched. */
int dsv41_text_export(const Dsv41TextBatch *batch,Dsv41TextWire *dst);
/* Run before index_step. Copy tokens, pos, phys to arena B_TOKENS, B_POS,
 * B_SWA_PIDS. Copy phys[verify_rows..rows) to the same B_DDEST slice. Copy wire to wire_va or
 * map in place. Bindings are per rank. Preserve full pages through all reads. */
int dsv41_text_bind(const Dsv41TextBatch *t,uint64_t wire_va,Dsv41Bind *b,
                    Dsv41IndexSetup *i,Dsv41DraftInputs *d,Dsv41EngramBind *g);
/* Call after all ranks drain. Check the whole batch before changing
 * history, positions, or slots. One writer per request. On an error do
 * not retry the queues or reuse inboxes without full recovery. */
int dsv41_text_finish(const Dsv41TextBatch *t,const Dsv41CompressionPlan *tails,
                      const Dsv41TextReadback result[4],Dsv41TextResult *out,
                      uint32_t *parity);
#endif
