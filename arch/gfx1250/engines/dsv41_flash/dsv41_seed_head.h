// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_SEED_HEAD_H
#define DSV41_SEED_HEAD_H
#include "dsv41_head.h"
/* One requested input row for each prompt. Rows is the number of
 * prompts. Pack four little-endian byte indices per word. Each index
 * is a validated XN row below M. Use zero for unused lanes. */
typedef struct {
    Dsv41TopHead head;
    unsigned row[4];
} Dsv41SeedHead;
typedef char dsv41_seed_head_size[(sizeof(Dsv41SeedHead)==48)?1:-1];
#endif
