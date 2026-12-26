// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_restore_fit.h"

/* H2D takes one descriptor per plane on *every* rank. A partially
 * filled D2H batch can have uneven counts, so its busiest rank limits
 * room. The backend never splits a page between batches. */
static int fits(const Dsv41KvXfer *x,const uint32_t pages[2],
                uint32_t slots,uint32_t fill){
    for(unsigned p=0;p<2;p++){
        uint32_t n=pages[p],cost=x->n_planes[p];
        while(n){
            if(!slots)return 0;
            uint32_t room=(x->seg_cap-fill)/cost;
            if(room>=n){
                fill+=n*cost;
                break;
            }
            n-=room;
            slots--;
            fill=0;
        }
    }
    return 1;
}
int dsv41_restore_fit(const Dsv41KvXfer *x,uint32_t full,uint32_t swa){
    if(!x || x->n_rank!=XF_RANKS || !x->seg_cap || x->seg_cap>UINT32_MAX/256 ||
       x->open>=XF_BATCHES || UINT64_MAX-x->next_ticket<(uint64_t)full+swa)return -1;
    if(!(full|swa))return 1;
    uint32_t pages[]={full,swa};
    uint64_t bytes=0;
    for(unsigned p=0;p<2;p++)if(pages[p]){
        if(!x->n_planes[p] || x->n_planes[p]>XF_MAX_PLANES || x->n_planes[p]>x->seg_cap ||
           !x->page_bytes[p] || pages[p]>x->capacity[p])return -1;
        uint64_t cost=(uint64_t)x->page_bytes[p]*XF_RANKS;
        if(pages[p]>(UINT64_MAX-bytes)/cost)return -1;
        bytes+=cost*pages[p];
    }
    uint64_t cap=x->max_inflight_bytes?x->max_inflight_bytes:UINT64_MAX;
    if(bytes>cap || !fits(x,pages,XF_BATCHES,0))return -1;
    uint32_t fill=0;
    for(unsigned r=0;r<XF_RANKS;r++){
        if(!x->done[r] || x->n_seg[r]>x->seg_cap)return -1;
        if(fill<x->n_seg[r])fill=x->n_seg[r];
    }
    uint64_t done=dsv41_kv_copy_done((void *)x);
    uint64_t outstanding=x->inflight_bytes;
    uint32_t slots=XF_BATCHES;
    for(unsigned j=0;j<XF_BATCHES;j++){
        unsigned k=(x->open+j)%XF_BATCHES;
        if(!x->slot_ticket[k])continue;
        if(x->slot_ticket[k]<=done){
            if(x->slot_bytes[k]>outstanding)return -1;
            outstanding-=x->slot_bytes[k];
        }else if(j<slots)slots=j;
    }
    return outstanding<=cap-bytes && fits(x,pages,slots,fill);
}
