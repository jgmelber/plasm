// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Finish greedy verification and build all three draft layers' row maps.
// No host readback or grid-wide rendezvous. The input row ranges and
// SWA CSR are built and checked by the host before target dispatch.
#include "../dsv41_advance.h"
#include "dsv41_index_ops.h"
#ifdef DSV41_P2
#include "dsv41_draft_ops.h"
#endif

static inline U window(U count){return count<128?count:128;}
static inline U keep(Dsv41Advance p,Dsv41DraftRun r){
    if(r.forced)return r.forced;
    U n=1;
    #pragma unroll
    for(U j=1;j<6;j++){
        if(j>=r.width || p.candidates[r.first+j]!=p.target[r.first+j-1])break;
        n++;
    }
    return n;
}
extern "C" IQ_ENTRY void k_dsv41_advance(Dsv41Advance p){
#ifdef DSV41_P2
    static IQ_LDS float cuts[16];
    U b=iq_group(),t=iq_tid();
    if(b>=p.batch || p.batch>192 || !p.rows || p.rows>1024)return;
    // Each workgroup reconstructs the offsets independently. Low 16
    // bits count previous SWA entries (<=191*128). High bits carry this
    // run's accepted length. Every partial sum is an integer below 2^19
    // and hence exactly representable in the existing FP32 reduction.
    U part=0;
    if(t<=b){
        Dsv41DraftRun q=p.runs[t];
        U k=keep(p,q);
        part=t==b?k<<16:window(q.position+k);
    }
    U packed=U(sum256(float(part),t,cuts));
    Dsv41DraftRun r=p.runs[b];
    U n=packed>>16,last=r.first+n-1,end=r.position+n;
    U len=window(end),row=b*5,base=5*(packed&65535u);
#else
    static IQ_LDS U cuts[16];
    U b=iq_group(),t=iq_tid();
    if(b>=p.batch || p.batch>16 || !p.rows || p.rows>96)return;
    // Duplicate at most 16 tiny decisions instead of an extra dispatch.
    if(t<=b){
        Dsv41DraftRun r=p.runs[t];
        cuts[t]=keep(p,r);
    }
    iq_barrier();
    Dsv41DraftRun r=p.runs[b];
    U n=cuts[b],last=r.first+n-1,end=r.position+n;
    U len=window(end),row=b*5;
    U base=0;
    #pragma unroll 1
    for(U i=0;i<b;i++)base+=5*window(p.runs[i].position+cuts[i]);
#endif
    if(!t){
        p.accepted[b]=n;
        if(!b){p.prefix_ptr[0]=0;p.extend_ptr[0]=0;}
    }
    if(t<6)p.next[6*b+t]=t?DSV41_DRAFT_NOISE:p.target[last];
    if(t<r.width){
        U q=r.first+t;
        p.dest[q]=t<n?U(p.swa_ids[p.swa_ptr[q+1]-1]):~0u;
    }
    if(t<5){
        p.pos[row+t]=end+t;
        p.prefix_ptr[row+t+1]=int(base+(t+1)*len);
        p.extend_ptr[row+t+1]=int(5*(row+t+1));
    }
    if(t<25)p.extend_ids[5*row+t]=int(row+t%5);
    if(t<len){
        int key=p.swa_ids[p.swa_ptr[last]+t];
        #pragma unroll
        for(U j=0;j<5;j++)p.prefix_ids[base+j*len+t]=key;
    }
}
