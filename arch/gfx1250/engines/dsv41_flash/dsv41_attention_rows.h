// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_ATTENTION_ROWS_H
#define DSV41_ATTENTION_ROWS_H
#include <stdint.h>

/* One run of consecutive query positions within a single request. The
 * SWA block table may omit pages older than the earliest row's window. */
typedef struct {
    const uint32_t *swa_pids;
    uint32_t first_page, n_pages, capacity;
    uint32_t first_position, rows, ratio;  /* 0 = window only */
} Dsv41AttentionRun;

/* Fill OPUS prefix and extend pointers of length rows+1. Extend indices
 * use chronological window order. The prefix indices are filled by the
 * selection root at mapped_out = prefix_indices + prefix_ptr[row].
 * row_ends is the exclusive visible key count used by H32. Retain every
 * page until dependent reads finish. On a negative return discard outputs.
 * Return the number of rows on success. All capacities count elements. */
int dsv41_attention_rows(const Dsv41AttentionRun *runs, uint32_t n_runs,
                         uint32_t row_cap, uint32_t prefix_cap, uint32_t extend_cap,
                         int32_t *prefix_ptr, int32_t *extend_ptr, int32_t *extend_indices,
                         uint32_t *row_ends);
#endif
