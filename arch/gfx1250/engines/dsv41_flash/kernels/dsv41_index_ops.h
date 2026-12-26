// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once
#include "../dsv41_index_q.h"
using U=unsigned;
using B=unsigned char;
using Frag=int __attribute__((ext_vector_type(16)));
using Acc=float __attribute__((ext_vector_type(8)));
using Pair=float __attribute__((ext_vector_type(2)));
using Quad=int __attribute__((ext_vector_type(4)));

#ifdef IQ_CPU
#define IQ_LDS
#define IQ_ENTRY
#define IQ_NT(ptr) (*(ptr))
#define IQ_MATRIX cpu_matrix
static U iq_tid(),iq_group();
static void iq_barrier();
template<int D> static float peer(float);

#else
#define IQ_LDS __attribute__((address_space(3)))
#define IQ_ENTRY __attribute__((amdgpu_kernel,amdgpu_flat_work_group_size(256,256)))
#define IQ_NT(ptr) __builtin_nontemporal_load(ptr)
#define IQ_MATRIX __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4
static inline U iq_tid(){return __builtin_amdgcn_workitem_id_x();}
static inline U iq_group(){return __builtin_amdgcn_workgroup_id_x();}
static inline void iq_barrier(){
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");
}
template<int D> static inline float peer(float x){
    return __builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(
           __builtin_bit_cast(int,x),0x160+D,15,15,false));
}
#endif

// Software E2M1 conversion for gfx1250. On [0,1), adding 2^22 in
// binary32 rounds on a grid of 1/2. Above it, retain a single mantissa
// bit with ties to even. Preserve the sign of negative zero.
static inline U nibble(float x){
    U u=__builtin_bit_cast(U,x),a=u&0x7fffffffu;
    U rounded=((a+0x1fffffu+((a>>22)&1))>>22)-252u;
    U small=__builtin_bit_cast(U,__builtin_fabsf(x)+0x1p22f)-0x4a800000u;
    U k=a<0x3f800000u?small:rounded;
    return (k>7?7:k)|((u>>28)&8u);
}

static inline float bf(float x){
    U u=__builtin_bit_cast(U,x);
    u+=0x7fffu+((u>>16)&1);
    return __builtin_bit_cast(float,u&0xffff0000u);
}

#ifdef IQ_CPU
using BFFrag=unsigned short __attribute__((ext_vector_type(16)));
static Acc bf_matrix(BFFrag,BFFrag,Acc);
#else
using BFFrag=__bf16 __attribute__((ext_vector_type(16)));
static inline Acc bf_matrix(BFFrag a,BFFrag b,Acc c){
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(0,a,0,b,0,c,false,false);
}
#endif

static inline float max2(float a,float b){return a>b?a:b;}

// All 16 lanes in the half-wave must be active.
static inline U scale_code(float x,float y){
    float peak=max2(__builtin_fabsf(x),__builtin_fabsf(y));
    peak=max2(peak,peer<1>(peak));
    peak=max2(peak,peer<2>(peak));
    peak=max2(peak,peer<4>(peak));
    peak=max2(peak,peer<8>(peak));
    // The nonzero floor makes the exponent normal even for a zero group.
    U z=__builtin_bit_cast(U,max2(peak,6.f*0x1p-126f)*(1.f/6.f));
    return (z>>23)+U((z&0x7fffff)!=0);
}
