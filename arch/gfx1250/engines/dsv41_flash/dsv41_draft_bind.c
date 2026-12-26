// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_rows.h"
#include "dsv41_draft_bind.h"
#include <stdint.h>

static int aligned(const void *p,unsigned n){
    return p && !((uintptr_t)p&(n-1));
}

static unsigned head_groups(unsigned rows){
    return DSV41_HEAD_TILES*((rows+47)/48);   /* 48-row tiles, same as 1 / 2 up to 96 rows; big plain steps */
}

static void exchange(Dsv41TopExchange *out,const Dsv41DraftShape *s,
                     const Dsv41DraftBuffers *b,unsigned column){
    out->top=b->top;
    for(unsigned j=0;j<4;j++)out->peer[j]=b->peers[j];
    out->out=column?b->next:b->top_ids;
    out->error=b->error;
    out->rows=column?s->batch:s->rows;
    out->rank=s->rank;
    out->parity=s->parity^(column&1);
    out->column=column;
}

int dsv41_draft_bind(const Dsv41DraftShape *s,const Dsv41DraftWeights *w,
                     const Dsv41DraftBuffers *b,Dsv41DraftDispatch *o){
    return dsv41_draft_bind_rows(s,w,b,o,s && !s->seed_only?s->rows:0);
}
int dsv41_draft_bind_rows(const Dsv41DraftShape *s,const Dsv41DraftWeights *w,
                     const Dsv41DraftBuffers *b,Dsv41DraftDispatch *o,unsigned v){
    if(!s || !w || !b || !o || !s->rows || s->rows>DSV41_ROWS || s->rank>3 ||
       s->parity>1 || s->zero_src>1 || s->seed_only>1 || !s->capacity ||
       s->capacity>0x7fffffffu || !s->batch || s->batch>DSV41_DRAFT_MAX || s->batch>s->rows)
        return -1;
    unsigned m=s->rows,n=s->batch,k=5*n;
    if(s->seed_only?v!=0:(v<n || v>m || v>6*n || (v<m && n==DSV41_DRAFT_MAX)))return -1;
    if(s->max_m>DSV41_ROWS || s->max_m<m || (!s->seed_only && s->max_m<k) || (!s->seed_only && m>DSV41_DRAFT_VERIFY_M))return -1;
    if(!aligned(w->embed,16) || !aligned(w->head,32) || !aligned(w->main_norm,16) ||
       !aligned(w->kv_norm,16) || !aligned(b->tokens,4) || !aligned(b->xn,32) ||
       !aligned(b->partial,16) || !aligned(b->top,8) || !aligned(b->top_ids,4) ||
       !aligned(b->error,4) || !aligned(b->taps,16) || !aligned(b->proj,16) ||
       !aligned(b->kv,16) || !aligned(b->main_x,16) || !aligned(b->rot,8) ||
       !aligned(b->dest,4) || b->tokens==b->top_ids)return -1;
    for(unsigned i=0;i<4;i++){
        if(!aligned(b->peers[i],8) || b->top==b->peers[i])return -1;
        for(unsigned j=0;j<i;j++)if(b->peers[i]==b->peers[j])return -1;
    }
    for(unsigned i=0;i<3;i++){
        if(!aligned(b->entry[i],16) || !aligned(b->ring[i],16) ||
           !aligned(b->scales[i],4))return -1;
        for(unsigned j=0;j<i;j++)
            if(b->ring[i]==b->ring[j] || b->scales[i]==b->scales[j])return -1;
    }
    if(!s->seed_only && (!aligned(w->markov_embed,32) ||
       !aligned(w->markov_head,32) || !aligned(w->confidence,16) ||
       !aligned(b->xb,16) || !aligned(b->runs,4) || !aligned(b->swa_ptr,4) ||
       !aligned(b->swa_ids,4) || !aligned(b->accepted,4) || !aligned(b->next,4) ||
       !aligned(b->positions,4) || !aligned(b->maps,4) || !aligned(b->logits,32) ||
       !aligned(b->scores,4) || b->tokens==b->next || b->top_ids==b->next ||
       b->swa_ptr==b->maps || b->swa_ids==b->maps))return -1;

    o->target_embed=(Dsv41Embed){b->tokens,w->embed,b->partial,m,s->rank};
    for(unsigned i=0;i<3;i++)
        o->tap[i]=(Dsv41DraftTap){b->entry[i],b->taps,b->taps+15360*s->max_m,m,i};
    o->target_head=(Dsv41TopHead){b->xn,w->head,b->top,m,s->rank};
    o->top_groups=head_groups(m);
    exchange(&o->target_exchange,s,b,0);
    o->norm=(Dsv41DraftNorm){b->proj,w->main_norm,b->main_x,b->main_x+s->max_m*5120,m,s->zero_src};
    o->kv=(Dsv41DraftKV){b->kv,w->kv_norm,b->rot,b->dest,
        {b->ring[0],b->ring[1],b->ring[2]}, {b->scales[0],b->scales[1],b->scales[2]},
        m,s->capacity,s->zero_src,0};
    o->next_parity=s->parity^s->seed_only;
    o->base_groups=0;
    if(s->seed_only)return 0;
    int *pp=b->maps,*ep=pp+k+1,*pi=ep+k+1,*ei=pi+128*k;
    o->advance=(Dsv41Advance){b->runs,b->tokens,b->top_ids,b->swa_ptr,b->swa_ids,
        b->accepted,b->next,b->dest,b->positions,pp,pi,ep,ei,n,v};
    o->draft_embed=(Dsv41Embed){b->next,w->embed,b->partial,k,s->rank|4};
    o->base=(Dsv41Head){b->xn,w->head,b->logits,k,0};
    o->base_groups=head_groups(k);
    for(unsigned i=0;i<5;i++){
        o->markov[i]=(Dsv41Markov){b->next,w->markov_embed,w->markov_head,
                                    b->logits,b->top,n,i,s->rank,0};
        exchange(&o->exchange[i],s,b,i+1);
    }
    o->confidence=(Dsv41Confidence){b->xb,w->markov_embed,w->confidence,b->next,b->scores,n,0};
    return 0;
}
