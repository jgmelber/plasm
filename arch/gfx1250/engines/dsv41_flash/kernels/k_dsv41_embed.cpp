// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Load local embeddings and expand BF16 to the float all-reduce input.
// Every rank overwrites all rows, including remote rows.
#include "../dsv41_head.h"
#include "dsv41_index_ops.h"

using FourBf=unsigned short __attribute__((ext_vector_type(4)));
using FourF=float __attribute__((ext_vector_type(4)));
#ifndef DSV41_EMBED_GUARD
#define DSV41_EMBED_GUARD DSV41_HEAD_LIMIT
#endif
extern "C" IQ_ENTRY void k_dsv41_embed(Dsv41Embed p){
    U r=iq_group(),tid=iq_tid();
    if(r>=p.rows || p.rows>DSV41_EMBED_GUARD || p.rank_mode>=8)return;
    U draft=p.rank_mode&4;
#ifdef DSV41_P2
    if(draft && (p.rows%5 || p.rows>5*192))return;
#else
    if(draft && (p.rows%5 || p.rows>5*DSV41_DRAFT_LIMIT))return;
#endif
    U id=draft?(r%5?DSV41_DRAFT_NOISE:p.ids[(r/5)*6]):p.ids[r];
    U local=id-(p.rank_mode&3)*DSV41_HEAD_LOCAL;
    auto out=reinterpret_cast<FourF IQ_GLOBAL *>(p.partial+r*5120);
    #pragma unroll
    for(U j=0;j<5;j++){
        U off=j*256+tid;
        FourF f={};
        if(local<DSV41_HEAD_LOCAL){
            auto src=reinterpret_cast<const FourBf IQ_GLOBAL *>(p.w+local*5120);
            FourBf v=src[off];
            #pragma unroll
            for(U i=0;i<4;i++)f[i]=__builtin_bit_cast(float,U(v[i])<<16);
        }
        out[off]=f;
    }
}
