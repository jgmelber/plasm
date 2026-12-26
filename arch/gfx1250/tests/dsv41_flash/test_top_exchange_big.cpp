// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Exchange interleaving test (four virtual ranks, each up to one generation ahead) with
// normal steps (<= 96 rows, [2,4,96] slots) and big steps (97..1024 rows, own [2,4,1024] region at
// word 768) mixed in one generation sequence. Every send asserts that its slots are empty, so an
// overlap between a big send and a peer's earlier clears fails here. BIG_BASE=0 (a shared region)
// is the mutation that must fail.
#include <cassert>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
static unsigned xbase, xstride, xguard;
#define DSV41_XCHG_BASE xbase
#define DSV41_XCHG_STRIDE xstride
#define DSV41_XCHG_GUARD xguard
#define DSV41_XCHG_LOOP 256u
#define IQ_CPU
#include "../../engines/dsv41_flash/kernels/k_dsv41_top_exchange.cpp"
#include "../../engines/dsv41_flash/kernels/dsv41_top.h"
#ifndef BIG_BASE
#define BIG_BASE 768u
#endif
static U tid;
static U iq_tid(){return tid;}
static U iq_group(){return 0;}
static void iq_barrier(){}
[[maybe_unused]] static Acc bf_matrix(BFFrag,BFFrag,Acc v){return v;}
static U top_ballot(bool){return 0;}
template<int D> static float peer(float x){return x;}
enum : U { SLOTS = 768 + 8 * 1024, ROWS = 1024 };
static Word slots[4][SLOTS],src[4][ROWS];
static U out[4][ROWS],err[4];
static bool big(unsigned g){ return g%6==0 && (g/6)%3==1; }
static void layout(unsigned g){
    if(big(g)){ xbase=BIG_BASE; xstride=1024; xguard=1024; }
    else { xbase=0; xstride=96; xguard=96; }
}
static Dsv41TopExchange packet(int r,unsigned g){
    unsigned j=g%6, b=1+(17*(g/6)+3)%16;
    U rows=big(g) ? 97+(g*131)%928 : j?b:b*6;
    return {src[r],{slots[0],slots[1],slots[2],slots[3]},out[r],err+r,rows,U(r),g%2,j};
}
static Word score(unsigned g,unsigned r,unsigned i){
    float z=g%7 ? float((31*r+47*g+7*i)%29)-20.f : (r%2?-0.f:0.f);
    return top_key(z,32320*r+(g*907+17*i+3*r)%32320);
}
int main(){
    std::mt19937 rand(2026);
    constexpr U steps=1536;
    U step[4]={},pending[4]={},finished=0,overlap=0,bigs=0,mixed_overlap=0;
    U count=0;
    while(finished<4){
        U r=rand()%4, g=step[r];
        if(g==steps)continue;
        auto p=packet(r,g);
        layout(g);
        if(!pending[r]){
            if(g>*std::min_element(step,step+4)){
                ++overlap;
                for(U d=0;d<4;d++) if(step[d]==g-1 && big(g)!=big(g-1)) { ++mixed_overlap; break; }
            }
            for(U i=0;i<p.rows;i++){
                for(U d=0;d<4;d++)
                    if(slots[d][xbase+(4*p.parity+r)*xstride+i]){
                        printf("FAIL: slot of rank %u not empty at the send of rank %u generation %u row %u\n",d,r,g,i);
                        return 1;
                    }
                assert(src[r][i]==0);
                src[r][i]=score(g,r,i);
                send_keys(p,i);
            }
            pending[r]=p.rows;
            bigs+=big(g)&&r==0;
        }else{
            U i=pending[r]-1;
            bool ready=true;
            Word key=0;
            for(U d=0;d<4;d++){
                ready&=slots[r][xbase+(4*p.parity+d)*xstride+i]!=0;
                key=std::max(key,score(g,d,i));
            }
            if(!ready)continue;
            take_keys(p,i);
            assert(!err[r]);
            assert(!src[r][i]);
            assert(out[r][p.column?6*i+p.column:i]==~U(key));
            ++count;
            if(!--pending[r] && ++step[r]==steps)++finished;
        }
    }
    assert(overlap>100 && mixed_overlap>10 && bigs>50);
    for(auto &rank:slots)for(auto value:rank)assert(!value);
    // guards: the big layout takes 1024 rows, not 1025; the normal one 96, not 97
    for(U mode=0;mode<2;mode++){
        layout(mode?6:0);
        auto p=packet(0,0);
        p.rows=xguard+1;tid=0;k_dsv41_top_exchange(p);
        for(U d=0;d<4;d++)for(auto value:slots[d])assert(!value);
    }
    printf("TOP_EXCHANGE_BIG_OK rounds=%u rows=%u big steps=%u overlapping sends=%u (%u next to the other kind)\n",
           steps,count,bigs,overlap,mixed_overlap);
}
