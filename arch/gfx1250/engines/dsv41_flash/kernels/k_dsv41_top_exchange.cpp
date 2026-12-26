// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Greedy TP4 top-1 exchange. There is one writer per aligned qword.
// Reaching generation g+1 includes completion of the local clears in g.
// Each rank must observe all ranks in g+1 before it can send in g+2.
#include "../dsv41_head.h"
#include "dsv41_index_ops.h"

// Small and large steps alternate parity. Use disjoint regions so a large
// send cannot race a peer clearing an earlier small step.
#ifndef DSV41_XCHG_BASE
#define DSV41_XCHG_BASE 0u
#endif
#ifndef DSV41_XCHG_STRIDE
#define DSV41_XCHG_STRIDE DSV41_HEAD_LIMIT
#endif
#ifndef DSV41_XCHG_GUARD
#define DSV41_XCHG_GUARD DSV41_HEAD_LIMIT
#endif

#ifdef DSV41_P2
// Keep 0..767 for small steps, 768..8959 for big target heads.
// Allocate a separate [2,4,192] region for each draft column.
static inline U phase_slot(const Dsv41TopExchange &p,U rank,U row){
    U base=p.column?8960u+(p.column-1)*8*192:768u;
    U stride=p.column?192u:1024u;
    return base+(4*p.parity+rank)*stride+row;
}
#endif
using Word=unsigned long long;
static inline bool valid_word(Word value){
    return ~U(value)<DSV41_HEAD_VOCAB && U(value>>32)>=0x00800000u &&
           U(value>>32)<0xff800000u;
}
static inline void send_keys(const Dsv41TopExchange &p,U row){
    Word v=p.top[row];
    // 0 means empty. 1 indicates an invalid local reduction, so that
    // peers can fail without a timeout if one producer had no winner.
    if(!valid_word(v) || (~U(v))/DSV41_HEAD_LOCAL!=p.rank)v=1;
#ifdef DSV41_P2
    U offset=phase_slot(p,p.rank,row);
#else
    U offset=DSV41_XCHG_BASE+(4*p.parity+p.rank)*DSV41_XCHG_STRIDE+row;
#endif
    #pragma unroll
    for(U d=0;d<4;d++)
        __atomic_store_n(p.peer[d]+offset,v,__ATOMIC_RELAXED);
}
static inline void take_keys(const Dsv41TopExchange &p,U row){
    p.top[row]=0;
    Word winner=0;
    bool failed=false;
    #pragma unroll 1
    for(U r=0;r<4;r++){
#ifdef DSV41_P2
        auto slot=p.peer[p.rank]+phase_slot(p,r,row);
#else
        auto slot=p.peer[p.rank]+DSV41_XCHG_BASE+(4*p.parity+r)*DSV41_XCHG_STRIDE+row;
#endif
        Word v=0;
        #pragma unroll 1
        for(U retry=0;retry<(1u<<20);retry++){
            v=__atomic_load_n(slot,__ATOMIC_RELAXED);
            if(v)break;
        }
        __atomic_store_n(slot,0,__ATOMIC_RELAXED);
        failed|=!valid_word(v) || (~U(v))/DSV41_HEAD_LOCAL!=r;
        if(v>winner)winner=v;
    }
    if(failed)__atomic_store_n(p.error,1,__ATOMIC_RELAXED);
    p.out[p.column?6*row+p.column:row]=failed?0u:~U(winner);
}
extern "C" IQ_ENTRY void k_dsv41_top_exchange(Dsv41TopExchange p){
    if(iq_group() || !p.rows || p.rows>DSV41_XCHG_GUARD || p.rank>=4 ||
#ifdef DSV41_P2
       p.parity>=2 || p.column>5 || (p.column && p.rows>192))return;
#else
       p.parity>=2 || p.column>5 || (p.column && p.rows>DSV41_DRAFT_LIMIT))return;
#endif
#ifdef DSV41_XCHG_LOOP
    // big rows: DSV41_XCHG_LOOP = the block size; a thread sends all its rows before the barrier
    for(U row=iq_tid();row<p.rows;row+=DSV41_XCHG_LOOP)send_keys(p,row);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    iq_barrier();
    for(U row=iq_tid();row<p.rows;row+=DSV41_XCHG_LOOP)take_keys(p,row);
#else
    U row=iq_tid();
    if(row<p.rows)send_keys(p,row);
    // All sends must leave the local queue before any receive loop.
    __atomic_thread_fence(__ATOMIC_RELEASE);
    iq_barrier();
    if(row<p.rows)take_keys(p,row);
#endif
    __atomic_thread_fence(__ATOMIC_RELEASE);
}
