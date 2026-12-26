// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once
#include "../dsv41_draft.h"
#include "dsv41_index_ops.h"
using BF2=unsigned short __attribute__((ext_vector_type(2)));
static inline float cv(unsigned short v){return __builtin_bit_cast(float,U(v)<<16);}
#ifdef IQ_CPU
static U pack_pair(float x,float y);
static inline float exchange16(float x,U){return peer<16>(x);}
static inline float inv_norm(float x){return 1.f/std::sqrt(x);}
#else
static inline U pack_pair(float x,float y){
    return __builtin_amdgcn_cvt_pk_fp8_f32(x,y,0u,false);
}
static inline float exchange16(float x,U lane){
    return __builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(
               (lane^16)*4,__builtin_bit_cast(int,x)));
}
static inline float inv_norm(float x){return __builtin_amdgcn_rsqf(x);}
#endif

static inline float sum256(float x,U tid,float IQ_LDS *scratch){
    x+=peer<1>(x);
    x+=peer<2>(x);
    x+=peer<4>(x);
    x+=peer<8>(x);
    x+=exchange16(x,tid&31);
    if(!(tid&31))scratch[tid>>5]=x;
    iq_barrier();
    float s0=(scratch[0]+scratch[1])+(scratch[2]+scratch[3]);
    float s1=(scratch[4]+scratch[5])+(scratch[6]+scratch[7]);
    return s0+s1;
}

// Each half-wave packs a complete 32-channel block.
static inline void quant32(float a,float b,B IQ_GLOBAL *x,B IQ_GLOBAL *xs,U i){
    float peak=max2(__builtin_fabsf(a),__builtin_fabsf(b));
    peak=max2(peak,peer<1>(peak));
    peak=max2(peak,peer<2>(peak));
    peak=max2(peak,peer<4>(peak));
    peak=max2(peak,peer<8>(peak));
    U bits=__builtin_bit_cast(U,max2(peak,1.e-4f)*(1.f/448.f));
    U code=(bits>>23)+U((bits&0x7fffff)!=0);
    float inv=__builtin_bit_cast(float,(254u-code)<<23);
    reinterpret_cast<unsigned short IQ_GLOBAL *>(x)[i]=
            (unsigned short)pack_pair(a*inv,b*inv);
    if(!(i&15))xs[i/16]=B(code);
}
