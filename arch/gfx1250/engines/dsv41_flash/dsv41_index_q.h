// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_Q_H
#define DSV41_INDEX_Q_H
#if defined(__AMDGCN__)
#define IQ_GLOBAL __attribute__((address_space(1)))
#else
#define IQ_GLOBAL
#endif
// One record per group of up to 16 query rows. The dense weights are
// replicated across ranks. This kernel expects normalized, quantized Q LoRA.
typedef struct {
    const unsigned char IQ_GLOBAL *x;      // [rows,1280], E4M3FN
    const unsigned char IQ_GLOBAL *xs;     // [rows,40], UE8M0
    const unsigned char IQ_GLOBAL *w;      // [256,10,32,64], dense pack_w
    const unsigned char IQ_GLOBAL *ws;     // [128,40], UE8M0
    const float IQ_GLOBAL *rot;            // [rows,32,2], cos and sin
    unsigned char IQ_GLOBAL *q;            // [rows,32,64], E2M1 pairs
    unsigned char IQ_GLOBAL *qs;           // [rows,32,4], UE8M0
    unsigned rows;
    unsigned reserved;
} Dsv41IndexQuery;
typedef char dsv41_iq_size[(sizeof(Dsv41IndexQuery)==64)?1:-1];
#endif
