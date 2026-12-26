// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// CPU workgroup harness. Each workitem has a private stack, and yields at
// WMMA, barrier and DPP operations. Only one host thread is used.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <ucontext.h>
using U=unsigned;
using B=uint8_t;
using Vec=int __attribute__((ext_vector_type(16)));
using Out=float __attribute__((ext_vector_type(8)));
static struct {int x;} threadIdx,blockIdx;
static ucontext_t host,lane[256];
alignas(64) static B stack[256][32768];
enum Phase {setup,product,bf_product,barrier,shuffling,done};
static Phase status[256];
static int id;
static void exchange(Phase ev){
    status[id]=ev;
    int rc=swapcontext(&lane[id],&host);
    assert(!rc);
}
alignas(64) static float a[16][128],b[16][128],table[256];
static Out results[32];
static void unpack(Vec v,int scale,int l,float rows[16][128]){
    auto z=reinterpret_cast<const B*>(&v);
    for(int c=0;c<4;c++){
        int e=((U(scale)>>(8*c))&255)-127;
        assert(e<128);
        float sc=std::ldexp(1.f,e);
        for(int k=0;k<16;k++)rows[l&15][32*c+16*(l>>4)+k]=table[z[c*16+k]]*sc;
    }
}
[[maybe_unused]] static Out cpu_matrix(int,Vec wa,int,Vec xb,short,Out c,int,int,int sw,int,int,int sx,bool,bool){
    int l=id&31;
    unpack(wa,sw,l,a);unpack(xb,sx,l,b);
    results[l]=c;
    exchange(product);
    return results[l];
}

#define IQ_CPU
#include "../../engines/dsv41_flash/kernels/dsv41_index_ops.h"
[[maybe_unused]] static Acc bf_matrix(BFFrag xv,BFFrag wv,Acc c){
    int l=id&31;
    for(int k=0;k<16;k++){
        int i=(l>>4)*16+k;
        a[l&15][i]=__builtin_bit_cast(float,U(xv[k])<<16);
        b[l&15][i]=__builtin_bit_cast(float,U(wv[k])<<16);
    }
    results[l]=c;
    exchange(bf_product);
    return results[l];
}
static U iq_group(){return blockIdx.x;}
static U iq_tid(){return threadIdx.x;}
static void iq_barrier(){exchange(barrier);}
static float peaks[17][256];
template<int D> static float peer(float x){
    peaks[D][id]=x;
    exchange(shuffling);
    return peaks[D][id^D];
}

// Simulate a ballot separately for each half wave. This supports kernels
// which only inspect the 16 bits belonging to the calling half.
static bool predicates[256];
[[maybe_unused]] static U top_ballot(bool valid){
    predicates[id]=valid;
    exchange(shuffling);
    U mask=0;
    for(int i=0;i<16;i++)mask|=U(predicates[(id&~15)+i])<<i;
    return mask<<(id&16);
}
static void thread();
static void create(int i){
    int rc=getcontext(&lane[i]);
    assert(!rc);
    lane[i].uc_stack.ss_sp=stack[i];lane[i].uc_stack.ss_size=sizeof(stack[i]);lane[i].uc_link=&host;
    makecontext(&lane[i],thread,0);
}
static void resume(int i){
    id=i;threadIdx.x=i;
    int rc=swapcontext(&host,&lane[i]);
    assert(!rc);
}
[[maybe_unused]] static void group(int g,int kw){
    blockIdx.x=g;
    int no_work=0;
    for(int w=kw-1;w>=0;w--){
        for(int l=0;l<32;l++)create(w*32+l);
        for(;;){
            for(int l=31;l>=0;l--)resume(32*w+l);
            Phase ev=status[w*32];
            for(int l=1;l<32;l++)assert(status[w*32+l]==ev);
            if(ev==barrier)break;
            if(ev==done){no_work++;break;}
            assert(ev==product||ev==bf_product);
            int count=ev==product?128:32;
            for(int i=0;i<16;i++)for(int j=0;j<16;j++){
                float sum=0;
                for(int k=0;k<count;k++)sum+=a[i][k]*b[j][k];
                results[(i/8)*16+j][i&7]+=sum;
            }
        }
    }

    if(no_work){assert(no_work==kw);return;}
    for(int i=0;i<32;i++){
        bool active=false;
        for(int l=255;l>=0;l--){
            if(status[l]==done)continue;
            active=true;
            resume(l);
            assert(status[l]==done || status[l]==shuffling);
        }
        if(!active)break;
        for(int l=0;l<256;l++)assert(status[l]==status[l&~15]);
    }
    for(int l=0;l<256;l++)assert(status[l]==done);
}

