// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Offline scheduler probe. Only the pager, radix tree and scheduler are linked.
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint32_t U;
typedef uint64_t L;
extern void kv_pool_init(void *,U,void *);
extern void radix_init(void *,U,U,void *,void *,void *);
extern int sched_init(void *,void *);
extern int sched_submit_req(void *,L,U *,U,U,U);
extern U sched_build_batch(void *,void *);
extern int sched_step_complete(void *,U,U,U);
extern void sched_reap_finished(void *,U);
enum {pages=262144,stride=66560,maxreq=64};
static L tree[64],fp[64],sp[64],sched[64],batch[512],meta[4096],tiles[1152],arena[16<<20],fa[pages],sa[pages];
static U req[maxreq][32],full[maxreq][stride],swa[maxreq][stride],tok[1064960];
static void reset(void){
    kv_pool_init(fp,pages,fa); kv_pool_init(sp,pages,sa);
    radix_init(tree,524288,1048576,arena,fp,sp);
    struct { void *r,*f,*s,*fp,*sp,*tree; U n,st,budget,d; } cfg={req,full,swa,fp,sp,tree,maxreq,stride,4096,8};
    assert(sched_init(sched,&cfg)==0);
    batch[5]=(L)meta; batch[6]=(L)tiles;
}
