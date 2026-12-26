// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_DRAFT_H
#define DSV41_DRAFT_H
#include "dsv41_head.h"

// Kernargs passed by value. WG256, unit Y/Z. All addresses used in
// vector loads must have at least 16-byte alignment.
typedef struct {
    const unsigned short DS_HEAD_PTR *stream; // BF16 [rows,4,5120]
    unsigned char DS_HEAD_PTR *x;             // E4M3 [rows,15360]
    unsigned char DS_HEAD_PTR *xs;            // E8M0 [rows,480]
    unsigned rows,tap;                       // tap=layer-37, grid 10*rows
} Dsv41DraftTap;

typedef struct {
    float DS_HEAD_PTR *input;                 // FP32 [rows,5120]
    const unsigned short DS_HEAD_PTR *weight; // BF16 [5120]
    unsigned char DS_HEAD_PTR *x;             // E4M3 [rows,5120]
    unsigned char DS_HEAD_PTR *xs;            // E8M0 [rows,160]
    unsigned rows,zero_src;                  // grid rows
} Dsv41DraftNorm;

typedef struct {
    float DS_HEAD_PTR *input;                 // FP32 [rows,3,512]
    const unsigned short DS_HEAD_PTR *weight; // BF16 [3,512]
    const float DS_HEAD_PTR *rot;             // [rows,32,2] compact current rows
    const unsigned DS_HEAD_PTR *dest;         // physical main row at all 3 layers
    unsigned char DS_HEAD_PTR *kv[3];         // E4M3 [capacity,512] each
    unsigned char DS_HEAD_PTR *ks[3];         // E8M0 [capacity,16] each
    unsigned rows,capacity,zero_src,reserved; // grid 3*rows
} Dsv41DraftKV;

typedef struct {
    const unsigned short DS_HEAD_PTR *hidden; // BF16 [5*batch,5120], before norm
    const unsigned short DS_HEAD_PTR *e;      // replicated [129280,256]
    const unsigned short DS_HEAD_PTR *w;      // confidence.proj [5376]
    const unsigned DS_HEAD_PTR *ids;          // [batch,6] anchor + 5 predictions
    float DS_HEAD_PTR *scores;                // [batch,5] raw logits
    unsigned batch,reserved;                 // grid 5*batch
} Dsv41Confidence;

typedef char dsv41_draft_abi[(sizeof(Dsv41DraftTap)==32 && sizeof(Dsv41DraftNorm)==40 &&
    sizeof(Dsv41DraftKV)==96 && sizeof(Dsv41Confidence)==48)?1:-1];
#endif
