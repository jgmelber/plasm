// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Project up to eight completed compression groups into the index cache.
#include "../dsv41_index_key.h"
#include "dsv41_index_ops.h"

// All 16 lanes in the half-wave must be active. Together they pack
// one contiguous 32-element quantization block.
static inline void put_pair(float x,float y,U pair,B IQ_GLOBAL *data,B IQ_GLOBAL *scale){
    U code=scale_code(x,y);
    float inverse=__builtin_bit_cast(float,(254u-code)<<23);
    data[pair]=(B)(nibble(x*inverse)|(nibble(y*inverse)<<4));
    if(!pair)*scale=(B)code;
}

#ifdef IQ_CPU
static inline float rsqrt_key(float v){return 1.f/std::sqrt(v);}
static inline float other_half(float v,U){return peer<16>(v);}
#else
static inline float rsqrt_key(float v){return __builtin_amdgcn_rsqf(v);}
static inline float other_half(float v,U lane){
    return __builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(
           (lane^16)*4,__builtin_bit_cast(int,v)));
}
#endif

extern "C" IQ_ENTRY void k_dsv41_index_key(const Dsv41IndexKey IQ_GLOBAL *records){
    static IQ_LDS float keys[8][128];
    U tid=iq_tid(),lane=tid&31,wave=tid/32;
    Dsv41IndexKey r=records[iq_group()];
    if(!r.rows || r.rows>8)return;
    // First, each wave owns 16 channels. Replicate rows in the unused
    // operand slots so no load crosses the end of the input allocation.
    U col=wave*16+(lane&15);
    U m=(lane&15)<r.rows?(lane&15):r.rows-1;
    U half=(lane/16)*16;
    auto x=r.latent+m*512+half;
    auto w=r.w+col*512+half;
    Acc acc={};
    #pragma unroll 4
    for(U step=0;step<16;step++){
        auto a=reinterpret_cast<const BFFrag IQ_GLOBAL *>(x+step*32);
        auto b=reinterpret_cast<const BFFrag IQ_GLOBAL *>(w+step*32);
        acc=bf_matrix(*a,*b,acc);
    }
    if(lane<16){
        #pragma unroll
        for(U i=0;i<8;i++)keys[i][col]=acc[i];
    }
    iq_barrier();
    // Now a wave normalizes and rotates one key. Every lane owns one
    // unrotated pair and one pair in the final 64 dimensions.
    if(wave>=r.rows)return;
    U dest=r.dest[wave];
    if(dest>=r.capacity)return;
    U j=2*lane;
    float v[4],ss=0;
    #pragma unroll
    for(U i=0;i<4;i++){
        v[i]=bf(keys[wave][j+64*(i/2)+(i&1)]);
        ss+=v[i]*v[i];
    }
    ss+=peer<1>(ss);
    ss+=peer<2>(ss);
    ss+=peer<4>(ss);
    ss+=peer<8>(ss);
    ss+=other_half(ss,lane);
    float inv=rsqrt_key(ss*0x1p-7f+1.e-20f);
    #pragma unroll
    for(U i=0;i<4;i++){
        float norm=__builtin_bit_cast(float,U(r.norm[j+64*(i/2)+(i&1)])<<16);
        v[i]=bf((v[i]*inv)*norm);
    }
    float co=r.rot[wave*64+j],si=r.rot[wave*64+j+1];
    float real=bf(v[2]*co-v[3]*si),imag=bf(v[2]*si+v[3]*co);
    auto data=r.key+(unsigned long long)dest*64+(lane/16)*16;
    auto scale=r.scale+(unsigned long long)dest*4+lane/16;
    put_pair(v[0],v[1],lane&15,data,scale);
    put_pair(real,imag,lane&15,data+32,scale+2);
}
