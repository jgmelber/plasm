// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_KEY_H
#define DSV41_INDEX_KEY_H
#include "dsv41_index_q.h"
// One record per workgroup of 256 lanes. All inputs in row order. Only
// the destinations use physical rows, already adjusted for compression.
typedef struct {
    const unsigned short IQ_GLOBAL *latent;   // [rows,512], BF16 before RoPE
    const unsigned short IQ_GLOBAL *w;        // [128,512], BF16
    const unsigned short IQ_GLOBAL *norm;     // [128], BF16
    const float IQ_GLOBAL *rot;               // [rows,32,2], cos and sin at origin
    const unsigned IQ_GLOBAL *dest;           // [rows], physical index key row
    unsigned char IQ_GLOBAL *key;             // [capacity,64], E2M1 pairs
    unsigned char IQ_GLOBAL *scale;           // [capacity,4], UE8M0
    unsigned rows;                            // 1..8
    unsigned capacity;                        // exclusive physical row limit
} Dsv41IndexKey;
typedef char dsv41_ik_size[(sizeof(Dsv41IndexKey)==64)?1:-1];
#endif
