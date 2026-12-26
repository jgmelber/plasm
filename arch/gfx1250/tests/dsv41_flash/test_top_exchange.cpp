// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Interleave complete sends and individual receives of four virtual
// ranks. Each local producer may be one generation ahead of a peer.
#include <cassert>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#define IQ_CPU
#include "../../engines/dsv41_flash/kernels/k_dsv41_top_exchange.cpp"
#include "../../engines/dsv41_flash/kernels/dsv41_top.h"
static U tid;
static U iq_tid(){return tid;}
static U iq_group(){return 0;}
static void iq_barrier(){}
[[maybe_unused]] static Acc bf_matrix(BFFrag,BFFrag,Acc v){return v;}
static U top_ballot(bool){return 0;}
template<int D> static float peer(float x){return x;}
static Word slots[4][2*4*96],src[4][96];
static U out[4][96],err[4];
static Dsv41TopExchange packet(int r,unsigned g){
    unsigned j=g%6, b=1+(17*(g/6)+3)%16;
    return {src[r],{slots[0],slots[1],slots[2],slots[3]},out[r],err+r,j?b:b*6,U(r),g%2,j};
}
static Word score(unsigned g,unsigned r,unsigned i){
    float z=g%7 ? float((31*r+47*g+7*i)%29)-20.f : (r%2?-0.f:0.f);
    return top_key(z,32320*r+(g*907+17*i+3*r)%32320);
}
int main(){
    std::mt19937 rand(2026);
    constexpr U steps=4096;
    U step[4]={},pending[4]={},finished=0,overlap=0;
    U count=0;
    while(finished<4){
        U r=rand()%4, g=step[r];
        if(g==steps)continue;
        auto p=packet(r,g);
        if(!pending[r]){
            if(g>*std::min_element(step,step+4))++overlap;
            for(U i=0;i<p.rows;i++){
                for(U d=0;d<4;d++)assert(!slots[d][(4*p.parity+r)*96+i]);
                assert(src[r][i]==0);
                src[r][i]=score(g,r,i);
                send_keys(p,i);
            }
            pending[r]=p.rows;
        }else{
            U i=pending[r]-1;
            bool ready=true;
            Word key=0;
            for(U d=0;d<4;d++){
                ready&=slots[r][(4*p.parity+d)*96+i]!=0;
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
    assert(overlap>100);
    for(auto &rank:slots)for(auto value:rank)assert(!value);
    // One missing sender, one zero local reduction and one wrong-shard ID.
    for(U bad=0;bad<3;bad++){
        auto a=packet(0,0);
        a.rows=1;
        err[0]=0;
        for(U d=0;d<4;d++){
            auto p=packet(d,0);
            src[d][0]=score(0,d,0);
            if(!d&&bad==1)src[d][0]=0;
            if(!d&&bad==2)src[d][0]=score(0,1,0);
            if(d||bad)send_keys(p,0);
        }
        take_keys(a,0);
        assert(err[0] && !out[0][0]);
    }
    auto p=packet(0,0);
    p.rows=97;tid=0;k_dsv41_top_exchange(p);
    p.rows=1;p.rank=4;k_dsv41_top_exchange(p);
    printf("TOP_EXCHANGE_OK rounds=%u rows=%u overlapping sends=%u errors=3\n",steps,count,overlap);
}
