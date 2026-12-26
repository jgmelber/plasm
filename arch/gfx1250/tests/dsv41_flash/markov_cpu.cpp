// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "matrix_cpu.h"
#include "../../engines/dsv41_flash/kernels/k_dsv41_markov.cpp"
#include "../../engines/dsv41_flash/kernels/k_dsv41_embed.cpp"
static Dsv41Markov args;
static void thread(){
    k_dsv41_markov(args);
    status[id]=done;
}
extern "C" void simulate_markov(const Dsv41Markov *p,const U *groups,U count){
    args=*p;
    for(U i=0;i<count;i++)group(groups[i],8);
}
extern "C" void simulate_embed(const Dsv41Embed *p){
    for(U b=0;b<=p->rows;b++){
        blockIdx.x=b;
        for(int l=255;l>=0;l--){
            threadIdx.x=l;
            k_dsv41_embed(*p);
        }
    }
}
#include "../../engines/dsv41_flash/kernels/k_dsv41_top_exchange.cpp"
extern "C" void simulate_top(const Dsv41TopExchange *p){
    for(U row=0;row<p->rows;row++)send_keys(*p,row);
    for(U row=0;row<p->rows;row++)take_keys(*p,row);
}
