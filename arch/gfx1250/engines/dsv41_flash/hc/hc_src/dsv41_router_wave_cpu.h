// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Cooperative CPU execution of all 32 lanes between collective operations.
#include <ucontext.h>
#include <cassert>
namespace wave {
using U=uint32_t;
static ucontext_t control,work[32];
static U stack[32][8192],idx,send[32],answer[32],other[32],kind[32];
static void (*fn)(int);
static void entry(){fn(idx);kind[idx]=0;}
static void init(U l){
    int r=getcontext(&work[l]);assert(!r);
    work[l].uc_stack.ss_sp=stack[l];
    work[l].uc_stack.ss_size=sizeof(stack[l]);
    work[l].uc_link=&control;
    makecontext(&work[l],entry,0);
}
static U exchange(U op,U v,U l=0){
    send[idx]=v;other[idx]=l;kind[idx]=op;
    int r=swapcontext(&work[idx],&control);assert(!r);
    return answer[idx];
}
static void execute(void (*f)(int)){
    fn=f;
    for(U l=0;l<32;l++)init(l);
    for(;;){
        for(idx=0;idx<32;idx++){
            int r=swapcontext(&control,&work[idx]);assert(!r);
            assert(kind[idx]==kind[0]);
        }
        if(!kind[0])return;
        U mask=0;
        for(U l=0;l<32;l++)mask|=U(send[l]!=0)<<l;
        for(U l=0;l<32;l++)answer[l]=kind[0]==1?send[other[l]]:mask;
    }
}
}
