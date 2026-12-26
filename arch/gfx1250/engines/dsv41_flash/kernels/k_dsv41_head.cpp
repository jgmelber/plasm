// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// LM head shared by target and draft. A wave reads 20 of the 160 K
// fragments. Cooperating waves reduce partial dots in a fixed order.
// In the 48-row variant each weight fragment is used three times.
#include "../dsv41_head.h"
#include "dsv41_index_ops.h"

#ifdef DSV41_HEAD_GUARD
#define DSV41_HEAD_GUARD_OVERRIDE
#else
#define DSV41_HEAD_GUARD DSV41_HEAD_LIMIT
#endif

#ifdef DS_HEAD48
static constexpr U mt=3;
#else
static constexpr U mt=1;
#endif

#ifdef DS_GREEDY
#include "dsv41_top.h"
#ifdef DS_SEED
#include "../dsv41_seed_head.h"
using HeadArgs=Dsv41SeedHead;
#define DS_HEAD_KERNEL k_dsv41_seed_head
#else
using HeadArgs=Dsv41TopHead;
#ifdef DS_HEAD48
#define DS_HEAD_KERNEL k_dsv41_top_head48
#else
#define DS_HEAD_KERNEL k_dsv41_top_head
#endif
#endif
#else
using HeadArgs=Dsv41Head;
#ifdef DS_HEAD48
#define DS_HEAD_KERNEL k_dsv41_head48
#else
#define DS_HEAD_KERNEL k_dsv41_head
#endif
#endif

#ifdef DS_SEED
extern "C" IQ_ENTRY void DS_HEAD_KERNEL(HeadArgs arg){
    const Dsv41TopHead &p=arg.head;
    if(p.rows>DSV41_DRAFT_LIMIT)return;
#else
extern "C" IQ_ENTRY void DS_HEAD_KERNEL(HeadArgs p){
#endif
#ifdef DS_GREEDY
    if(p.rank>=4)return;
#endif
    static IQ_LDS float partial[8][mt][8][32];
    const U tid=iq_tid(),lane=tid%32,wave=tid/32;
    const U block=iq_group(), tile=block%DSV41_HEAD_TILES;
    const U first=block/DSV41_HEAD_TILES*(16*mt);
    if(!p.rows || p.rows>DSV41_HEAD_GUARD || first>=p.rows)return;
    const U col=16*tile+(lane&15), half=(lane/16)*16;
    auto weights=p.w+col*5120+half;
    U xr[mt];
    Acc acc[mt]={};
    #pragma unroll
    for(U t=0;t<mt;t++){
#ifdef DS_SEED
        // Uniform packed source indices live in kernargs. Select a word
        // before the K loop. No per-CTA read of the run descriptors.
        U word=lane&8 ? (lane&4 ? arg.row[3] : arg.row[2])
                      : (lane&4 ? arg.row[1] : arg.row[0]);
        U r=(word>>(8*(lane&3)))&255;
        xr[t]=r*5120+half;
#else
        U r=first+16*t+(lane&15);
        xr[t]=(r<p.rows?r:p.rows-1)*5120+half;
#endif
    }
    #pragma unroll 4
    for(U j=0;j<20;j++){
        U k=(j*8+wave)*32;
#if defined(DS_SEED) || defined(DSV41_HEAD_GUARD_OVERRIDE)
        BFFrag w=IQ_NT(reinterpret_cast<const BFFrag IQ_GLOBAL *>(weights+k));
#else
        BFFrag w=*reinterpret_cast<const BFFrag IQ_GLOBAL *>(weights+k);
#endif
        #pragma unroll
        for(U t=0;t<mt;t++){
            BFFrag x=*reinterpret_cast<const BFFrag IQ_GLOBAL *>(p.x+xr[t]+k);
            acc[t]=bf_matrix(x,w,acc[t]);
        }
    }
    #pragma unroll
    for(U t=0;t<mt;t++)
        #pragma unroll
        for(U i=0;i<8;i++)partial[wave][t][i][lane]=acc[t][i];
    iq_barrier();
    // Per half wave, read one contiguous 16-token vocabulary interval.
    #pragma unroll
    for(U t=0;t<mt;t++){
        U row=first+t*16+(lane/16)*8+wave;
        if(row<p.rows){
            float v=0.f;
            #pragma unroll
            for(U w=0;w<8;w++)v+=partial[w][t][wave][lane];
#ifdef DS_GREEDY
            top_sixteen(v,p.rank*DSV41_HEAD_LOCAL+col,lane,p.top+row);
#else
            p.logits[row*DSV41_HEAD_LOCAL+col]=v;
#endif
        }
    }
}
