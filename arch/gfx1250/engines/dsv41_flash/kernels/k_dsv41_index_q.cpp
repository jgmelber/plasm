// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Replicated 4096 x 1280 FP8 index query projection. One workgroup per
// head and 32-value quantization group. Fold BF16 rounding, rotation and
// E2M1 packing into the reduction. Input order matches the dense GEMM.
#include "dsv41_index_ops.h"
static inline U slot(U lane,U pair){
    // Low three bits encode the pair in each half-wave. The high lane
    // bit also toggles bank bit 3 for the transposed read.
    return pair*32+(lane^pair^((lane>>4)<<3));
}
static inline Frag fragment(Quad a,Quad b,Quad c,Quad d){
    return Frag{a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],
                c[0],c[1],c[2],c[3],d[0],d[1],d[2],d[3]};
}
#ifdef IQ_WITH_HEAD
#include "dsv41_weight_projection.h"
extern "C" IQ_ENTRY IQ_BUDGET void k_dsv41_index_iqw(const Dsv41IndexQW IQ_GLOBAL *records){
#else
extern "C" IQ_ENTRY void k_dsv41_index_q(const Dsv41IndexQuery IQ_GLOBAL *records){
#endif
    static IQ_LDS Pair partial[8][256];
    U block=iq_group(),tid=iq_tid(),lane=tid&31,wave=tid/32;
#ifdef IQ_WITH_HEAD
    const auto rec=records+block/160;
    Dsv41IndexQuery q=rec->query;
    U col=block%160;
    if(q.rows==0 || q.rows>16) return;
    if(col>=128){
        head_weights(rec,col-128,q.rows,partial);
        return;
    }
#else
    Dsv41IndexQuery q=records[block/128];
    if(q.rows==0 || q.rows>16) return;
    U col=block%128;
#endif
    U m=(lane&15)<q.rows?(lane&15):q.rows-1;
    Acc accum[2]={Acc{},Acc{}};
    #pragma unroll
    for(U step=wave;step<10;step+=8){
        const auto a=reinterpret_cast<const Quad IQ_GLOBAL *>(q.x+m*1280+step*128+(lane/16)*16);
        Frag x=fragment(a[0],a[2],a[4],a[6]);
        int sx=*reinterpret_cast<const int IQ_GLOBAL *>(q.xs+m*40+step*4);
        int sw=*reinterpret_cast<const int IQ_GLOBAL *>(q.ws+col*40+step*4);
        #pragma unroll
        for(U t=0;t<2;t++){
            U at=((2*col+t)*10+step)*2048+lane*64;
            auto w=reinterpret_cast<const Quad IQ_GLOBAL *>(q.w+at);
            Frag weights=fragment(w[0],w[1],w[2],w[3]);
            accum[t]=IQ_MATRIX(0,weights,0,x,(short)0,accum[t],0,0,sw,0,0,sx,false,false);
        }
    }
    #pragma unroll
    for(U t=0;t<2;t++){
        #pragma unroll
        for(U i=0;i<4;i++){
            U p=t*4+i;
            partial[wave][slot(lane,p)]=Pair{accum[t][i*2],accum[t][i*2+1]};
        }
    }
    iq_barrier();
    // A half-wave now owns one row. Each lane keeps one complex pair.
    U row=tid/16, pair=lane&15;
    if(row>=q.rows)return;
    U from=(pair/4%2)*16+row;
    U index=slot(from,(pair/8)*4+pair%4);
    Pair sum={0,0};
    #pragma unroll
    for(U w=0;w<8;w++)sum+=partial[w][index];
    float x=bf(sum[0]),y=bf(sum[1]);
    if(col&2){
        U rot=row*64+2*((col&1)*16+pair);
        float co=q.rot[rot],si=q.rot[rot+1];
        float xr=bf(x*co-y*si),yr=bf(x*si+y*co);
        x=xr;y=yr;
    }
    U code=scale_code(x,y);
    float inverse=__builtin_bit_cast(float,(254u-code)<<23);
    q.q[(row*128+col)*16+pair]=(B)(nibble(x*inverse)|(nibble(y*inverse)<<4));
    if(!pair)q.qs[row*128+col]=(B)code;
}
