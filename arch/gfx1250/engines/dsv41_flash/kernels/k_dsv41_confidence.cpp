// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_draft_ops.h"
// Confidence uses the prior token, including the anchor at step zero.
extern "C" IQ_ENTRY void k_dsv41_confidence(Dsv41Confidence p){
    static IQ_LDS float scratch[8];
    U row=iq_group(),tid=iq_tid();
#ifdef DSV41_P2
    if(p.batch>192 || row>=p.batch*5)return;
#else
    if(p.batch>16 || row>=p.batch*5)return;
#endif
    U id=p.ids[row+row/5];
    if(id>=DSV41_HEAD_VOCAB)return;
    auto h=p.hidden+row*5120;
    float sum=cv(p.e[256*id+tid])*cv(p.w[5120+tid]);
    #pragma unroll
    for(U j=0;j<20;j++){
        U i=256*j+tid;
        sum+=cv(h[i])*cv(p.w[i]);
    }
    float z=sum256(sum,tid,scratch);
    if(!tid)p.scores[row]=z;
}
