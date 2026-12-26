// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_IQW_H
#define DSV41_INDEX_IQW_H
#include "dsv41_index_q.h"
// One record per 160 workgroups of 256 lanes. Input BF16 buffers are
// ordinary row-major arrays, each aligned to 32 bytes.
typedef struct {
    Dsv41IndexQuery query;
    const unsigned short IQ_GLOBAL *x;  // normalized hidden [rows,5120]
    const unsigned short IQ_GLOBAL *w;  // weights_proj [32,5120]
    float IQ_GLOBAL *out;               // [rows,32], BF16(sum) / 64
    unsigned long long reserved;
} Dsv41IndexQW;
typedef char dsv41_iqw_size[(sizeof(Dsv41IndexQW)==96)?1:-1];
#endif
