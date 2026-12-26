// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_advance.h"
#include "dsv41_rows.h"   /* DSV41_DRAFT_MAX / DSV41_DRAFT_VERIFY_M (16 / 96 by default) */

// Validate the immutable host arrays used by the device transition.
// swa_ptr and swa_ids come from dsv41_attention_rows(). The page allocator
// guarantees unique destinations for writes and stable physical rows.
int dsv41_advance_validate(const Dsv41DraftRun *runs,unsigned batch,unsigned rows,
                           const int *ptr,const int *ids,unsigned count,
                           unsigned capacity,unsigned rot_rows){
    if(!runs || !ptr || !ids || !capacity || !batch || batch>DSV41_DRAFT_MAX ||
       !rows || rows>DSV41_DRAFT_VERIFY_M || count>128*rows || ptr[0] || rot_rows<6)return -1;
    unsigned cursor=0;
    for(unsigned b=0;b<batch;b++){
        Dsv41DraftRun r=runs[b];
        if(r.first!=cursor || !r.width || r.width>6 || r.width>rows-cursor ||
           r.forced>r.width || r.width>rot_rows-5 ||
           r.position>rot_rows-5-r.width)return -1;
        for(unsigned j=0;j<r.width;j++,cursor++){
            unsigned end=r.position+j+1;
            unsigned n=end<128?end:128;
            if(ptr[cursor+1]!=ptr[cursor]+(int)n ||
               (unsigned)ptr[cursor+1]>count)return -1;
        }
    }
    if(cursor!=rows || (unsigned)ptr[rows]!=count)return -1;
    for(unsigned i=0;i<count;i++)if((unsigned)ids[i]>=capacity)return -1;
    return 0;
}
