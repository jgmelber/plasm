// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_ROWS_H
#define DSV41_ROWS_H
/* Rows of one step for the host planners (index plan, compression, draft bind, text batch).
 * raised from 96 for big mid-prefill steps (PL_MAX_M_BIG). Loops run over the step's rows only;
 * the cost is memory in the per-step host structs. */
#ifndef DSV41_ROWS
#define DSV41_ROWS 1024
#endif
/* Runs of one plain step (seed runs, no DSpark: big decode steps, C512_PLAN.md). DSpark steps stay <= 16. */
#ifndef DSV41_MAX_RUNS
#define DSV41_MAX_RUNS 512
#endif
/* C512_PLAN.md phase 2: DSpark verify runs per step and verify-step rows. The defaults are today's
 * kernels (16 requests, 96 rows); raise both only with the B > 16 draft kernels. */
#ifndef DSV41_DRAFT_MAX
#define DSV41_DRAFT_MAX 16
#endif
#ifndef DSV41_DRAFT_VERIFY_M
#define DSV41_DRAFT_VERIFY_M 96
#endif
/* draft rows are 5B, target rows <= VERIFY_M. The B > 16 kernels (advance, markov, exchange) stop at 192
 * runs and 1024 verify rows, so larger values are rejected here rather than at run time. */
#if DSV41_DRAFT_MAX < 16 || DSV41_DRAFT_MAX > 192 || 5 * DSV41_DRAFT_MAX > DSV41_ROWS || \
    DSV41_DRAFT_MAX > DSV41_MAX_RUNS || DSV41_DRAFT_VERIFY_M < 96 || DSV41_DRAFT_VERIFY_M > 1024 || \
    DSV41_DRAFT_VERIFY_M > DSV41_ROWS
#error "DSV41_DRAFT_MAX / DSV41_DRAFT_VERIFY_M out of range"
#endif
#endif
