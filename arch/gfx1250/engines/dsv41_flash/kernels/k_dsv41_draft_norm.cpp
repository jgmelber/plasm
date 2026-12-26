// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_draft_ops.h"
// Main projection has FP32 split-K output. Round once before normalization.
#ifndef DSV41_ROW_GUARD
#define DSV41_ROW_GUARD 96   /* rows guard; the _big build (big_build/) uses 4096 */
#endif
extern "C" IQ_ENTRY void k_dsv41_draft_norm(Dsv41DraftNorm p){
    static IQ_LDS float scratch[8];
    U row=iq_group(),tid=iq_tid();
    if(row>=p.rows || p.rows>DSV41_ROW_GUARD)return;
    auto src=reinterpret_cast<Pair IQ_GLOBAL *>(p.input+row*5120);
    auto weights=reinterpret_cast<const BF2 IQ_GLOBAL *>(p.weight);
    Pair v[10];
    float ss=0;
    #pragma unroll
    for(U j=0;j<10;j++){
        U i=256*j+tid;
        Pair z=src[i];
        if(p.zero_src)src[i]=Pair{};
        v[j]=Pair{bf(z[0]),bf(z[1])};
        ss+=v[j][0]*v[j][0]+v[j][1]*v[j][1];
    }
    float scale=inv_norm(sum256(ss,tid,scratch)*(1.f/5120.f)+1.e-20f);
    #pragma unroll
    for(U j=0;j<10;j++){
        U i=256*j+tid;
        BF2 w=weights[i];
        quant32(bf((v[j][0]*scale)*cv(w[0])),bf((v[j][1]*scale)*cv(w[1])),
                p.x+row*5120,p.xs+row*160,i);
    }
}
