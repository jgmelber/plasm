// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_draft_ops.h"
#ifndef DSV41_ROW_GUARD
#define DSV41_ROW_GUARD 96   /* rows guard; the _big build (big_build/) uses 4096 */
#endif
extern "C" IQ_ENTRY void k_dsv41_draft_tap(Dsv41DraftTap p){
    U g=iq_group(),row=g/10;
    if(row>=p.rows || p.rows>DSV41_ROW_GUARD || p.tap>=3)return;
    U i=g%10*256+iq_tid();
    auto src=reinterpret_cast<const BF2 IQ_GLOBAL *>(p.stream+row*20480);
    float a=0,b=0;
    #pragma unroll
    for(U j=0;j<4;j++){
        BF2 v=src[j*2560+i];
        a+=cv(v[0]);b+=cv(v[1]);
    }
    U dest=(row*3+p.tap);
    quant32(bf(a*.25f),bf(b*.25f),p.x+dest*5120,p.xs+dest*160,i);
}
