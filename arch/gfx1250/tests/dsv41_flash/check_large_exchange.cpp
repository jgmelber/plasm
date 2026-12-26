// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Drive the two compiled kernel bodies with a CPU workgroup simulator.
// Interleave sends and receives with one rank trailing by a generation.
#include "matrix_cpu.h"
#include "../../engines/dsv41_flash/kernels/dsv41_top.h"
#define k_dsv41_top_exchange small_exchange
#define send_keys small_send
#define take_keys small_take
#define valid_word small_valid
#include "../../engines/dsv41_flash/kernels/k_dsv41_top_exchange.cpp"
#undef valid_word
#undef take_keys
#undef send_keys
#undef k_dsv41_top_exchange
#undef DSV41_XCHG_GUARD
#define DSV41_XCHG_GUARD 1024u
#define DSV41_XCHG_LOOP 256u
#define DSV41_P2
#include "../../engines/dsv41_flash/kernels/k_dsv41_top_exchange.cpp"
#include <random>
enum : U { SLOTS=16640, M=1024, GUARD=0x77777777u };
static Word box[4][SLOTS],top[4][M];
static U out[4][192*6],error[4];
static Dsv41TopExchange p;
static bool large;
static void thread(){
    if(large)k_dsv41_top_exchange(p);
    else small_exchange(p);
    status[id]=done;
}
static Word score(U g,U rank,U row){
    float s=g%5?float((g*5+rank*13+row*7)%47)-23.f:rank&1?-0.f:0.f;
    return top_key(s,rank*32320+(g*123+rank*97+row*41)%32320);
}
static Dsv41TopExchange args(U r,U g,U n,U j){
    return {top[r],{box[0],box[1],box[2],box[3]},out[r],error+r,n,r,g&1,j};
}
static U idx(Dsv41TopExchange a,U rank,U row,bool big){
    U block=4*a.parity+rank;
    if(!big)return block*96+row;
    if(!a.column)return 8*96+block*1024+row;
    return 8*(96+1024)+(8*(a.column-1)+block)*192+row;
}
static void dispatch(U g,U n,U j,bool big){
    large=big;
    U r=(g+n+j)%4;
    p=args(r,g,n,j);
    for(U t=0;t<4;t++)for(U i=0;i<n;i++){
        top[t][i]=score(g,t,i);
        if(t!=r)box[r][idx(p,t,i,big)]=top[t][i];
    }
    std::fill_n(out[r],192*6,GUARD);
    group(0,8);
    assert(!error[r]);
    for(U i=0;i<n;i++){
        Word best=0;
        for(U t=0;t<4;t++){
            if(t!=r){
                auto &v=box[t][idx(p,r,i,big)];
                assert(v==score(g,r,i));v=0;
            }
            best=std::max(best,score(g,t,i));
        }
        assert(!top[r][i]);
        assert(out[r][j?i*6+j:i]==~U(best));
        if(j)for(U c=0;c<6;c++)if(c!=j)assert(out[r][i*6+c]==GUARD);
    }
    for(auto &rank:box)for(Word v:rank)assert(!v);
    memset(top,0,sizeof top);
}
int main(){
    for(U j=0;j<=5;j++)for(U parity=0;parity<2;parity++){
        for(U n:{1u,16u,17u,96u,97u,170u,192u}){
            dispatch(1000+parity,n,j,true);
            if(n<=(j?16:96))dispatch(1000+parity,n,j,false);
        }
        if(!j)for(U n:{255u,256u,257u,1020u,1024u})dispatch(700+parity,n,j,true);
        p=args(0,parity,j?193:1025,j);
        group(0,8);
        assert(!error[0]);
        for(auto &rank:box)for(Word v:rank)assert(!v);
    }
    U it[4]={},left[4]={},finished=0,ahead=0,events=0;
    std::mt19937 rng(401);
    constexpr U end=4096;
    constexpr U widths[]={1,7,16,17,18,32,96,97,170,192};
    while(finished<4){
        U r=rng()%4,g=it[r];
        if(g==end)continue;
        U j=g%6, batch=widths[g/6%10];
        U n=j?batch:std::min(1024u,batch*6);
        bool big=n>(j?16:96);
        auto a=args(r,g,n,j);
        if(!left[r]){
            if(g>*std::min_element(it,it+4))++ahead;
            for(U i=0;i<n;i++){
                assert(!top[r][i]);
                for(auto &rank:box)assert(!rank[idx(a,r,i,big)]);
                top[r][i]=score(g,r,i);
                if(big)send_keys(a,i);else small_send(a,i);
                for(auto &rank:box)assert(rank[idx(a,r,i,big)]==top[r][i]);
            }
            left[r]=n;
        }else{
            bool ready=true;
            U i=left[r]-1;
            Word best=0;
            for(U t=0;t<4;t++){
                ready&=box[r][idx(a,t,i,big)]!=0;
                best=std::max(best,score(g,t,i));
            }
            if(!ready)continue;
            if(big)take_keys(a,i);else small_take(a,i);
            assert(!error[r]&&!top[r][i]&&out[r][j?6*i+j:i]==~U(best));
            ++events;
            if(!--left[r]&&++it[r]==end)++finished;
        }
    }
    for(auto &rank:box)for(Word v:rank)assert(!v);
    assert(ahead>100);
    printf("P2_EXCHANGE_OK rounds=%u rows=%u overlapping sends=%u\n",end,events,ahead);
}
