// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_ADVANCE_H
#define DSV41_ADVANCE_H
#include "dsv41_head.h"

// Each live request contributes 1..6 contiguous target input rows, starting
// at the anchor. first is its start in the flattened target batch. position
// counts committed main rows before the anchor. forced = 0 is greedy.
// A benchmark may explicitly supply forced=1..width, including the anchor.
typedef struct {
    unsigned first,position,width,forced;
} Dsv41DraftRun;

// Grid X=batch, WG256. Input and output arrays must not overlap. Reuse
// target extend CSR for the physical SWA window at the chosen last query.
// Rows share physical addresses across layers, with different plane bases.
// Prefix indices select main keys. Extend indices select a separate slab
// of 5*batch temporary keys, overwritten at each draft layer.
typedef struct {
    const Dsv41DraftRun DS_HEAD_PTR *runs;  // [batch]
    const unsigned DS_HEAD_PTR *candidates; // [M], current target token IDs
    const unsigned DS_HEAD_PTR *target;     // [M], sampled greedy predictions
    const int DS_HEAD_PTR *swa_ptr;         // [M+1], target extend pointer
    const int DS_HEAD_PTR *swa_ids;         // [<=128*M]
    unsigned DS_HEAD_PTR *accepted;         // [batch], includes anchor
    unsigned DS_HEAD_PTR *next;             // [batch,6], new anchor + noise
    unsigned DS_HEAD_PTR *dest;             // [M], ~0u means rejected
    unsigned DS_HEAD_PTR *pos;              // [5*batch], absolute noise positions
    int DS_HEAD_PTR *prefix_ptr;            // [5*batch+1]
    int DS_HEAD_PTR *prefix_ids;            // capacity >=640*batch
    int DS_HEAD_PTR *extend_ptr;            // [5*batch+1]
    int DS_HEAD_PTR *extend_ids;            // [25*batch]
    unsigned batch,rows;                   // 1..DSV41_DRAFT_MAX requests, 1..DSV41_DRAFT_VERIFY_M target rows (16 / 96)
} Dsv41Advance;
typedef char dsv41_advance_abi[(sizeof(Dsv41Advance)==112)?1:-1];

#ifndef __AMDGCN__
#ifdef __cplusplus
extern "C"
#endif
int dsv41_advance_validate(const Dsv41DraftRun *runs,unsigned batch,unsigned rows,
                           const int *ptr,const int *ids,unsigned count,
                           unsigned capacity,unsigned rot_rows);
#endif
#endif
