// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_compression.h"
typedef uint32_t U;

int dsv41_compression_plan(const Dsv41IndexRun *runs,U count,const Dsv41IndexPlan *idx,
                           const Dsv41TailState *states,U slots,Dsv41CompressionPlan *p){
    if(!runs || !count || count>DSV41_BATCH_ROWS || !p || !idx ||
       idx->phase>DSV41_INDEX_SOURCE || idx->size.rows>DSV41_BATCH_ROWS ||
       idx->size.appends>idx->size.rows || slots>INT32_MAX)return -1;
    U ratio=idx->phase==DSV41_INDEX_RATIO2?2:1;
    if(ratio==2 && !states)return -1;
    p->ratio=ratio;
    p->n_runs=count;
    p->start[0]=0;
    U row=0,e=0,t=0;
    for(U i=0;i<count;i++){
        const Dsv41IndexRun *r=runs+i;
        if(!r->pids || !r->rows || r->rows>idx->size.rows-row ||
           r->first_position>1048576u-r->rows)return -1;
        U prior=DSV41_NO_TAIL,verify=0,next=0,limit=0;
        if(ratio==2){
            const Dsv41TailState *a=states+i;
            if(a->base>slots || a->count>slots-a->base || a->verify>1)return -1;
            next=a->base;
            limit=next+a->count;
            prior=a->prior;
            verify=a->verify;
            if(r->first_position&1){
                if(prior<next || prior>=limit)return -1;
            }else if(prior!=DSV41_NO_TAIL)return -1;
            if(a->count)for(U j=0;j<i;j++){
                const Dsv41TailState *b=states+j;
                if(b->count && next<b->base+b->count && b->base<limit)return -1;
            }
        }
        p->prior[i]=prior;
        p->verify[i]=verify;
        for(U j=0;j<r->rows;j++,row++){
            U pos=r->first_position+j;
            if(idx->ends[row]!=(pos+1)/ratio)return -1;
            p->after[row]=DSV41_NO_TAIL;
            if(ratio==2 && !(pos&1)){
                // Every first member of a pair can be the last committed
                // token in verify mode. Do not overwrite the old tail.
                if(verify || j+1==r->rows){
                    if(next==prior)next++;
                    if(next>=limit)return -1;
                    p->tails[t++]=(Dsv41Csa2Tail){row,next};
                    p->after[row]=next++;
                }
                continue;
            }
            U origin=pos-(ratio-1),page=origin>>4;
            if(e>=idx->size.appends || idx->origin[e]!=origin || page>=r->n_pages ||
               r->pids[page]>INT32_MAX/(16/ratio) ||
               idx->dest[e]!=r->pids[page]*(16/ratio)+(origin%16)/ratio)return -1;
            int32_t a=(int32_t)row;
            if(ratio==2)a=j?(int32_t)(row-1):-1-(int32_t)prior;
            p->emit[e]=(Dsv41Csa2Emit){a,(int32_t)row,origin,idx->dest[e]};
            e++;
        }
        p->start[i+1]=row;
    }
    if(row!=idx->size.rows || e!=idx->size.appends)return -1;
    p->n_emit=e;
    p->n_tails=t;
    return 0;
}

int dsv41_compression_accept(const Dsv41CompressionPlan *p,U i,U accepted,U *slot){
    if(!p || !slot || i>=p->n_runs || p->n_runs>DSV41_BATCH_ROWS)return -1;
    U first=p->start[i],end=p->start[i+1];
    if(first>=end || end>DSV41_BATCH_ROWS || accepted>end-first ||
       (!p->verify[i] && p->ratio==2 && accepted && accepted!=end-first))return -1;
    *slot=accepted?p->after[first+accepted-1]:p->prior[i];
    return 0;
}

int dsv41_compression_bind(const Dsv41CompressionPlan *p,float *v,float *g,Dsv41Csa2CompressArgs *a){
    if(!p || !a || (p->ratio!=1 && p->ratio!=2) || p->n_emit>DSV41_BATCH_ROWS ||
       p->n_tails>DSV41_BATCH_ROWS-p->n_emit)return -1;
    U read=0;
    for(U i=0;i<p->n_emit;i++)read|=p->emit[i].idx0<0;
    if((read || p->n_tails) && (!v || !g || v==g))return -1;
    a->prev_v_in=read?v:0;
    a->prev_g_in=read?g:0;
    a->prev_v_out=p->n_tails?v:0;
    a->prev_g_out=p->n_tails?g:0;
    a->n_emit=p->n_emit;
    a->n_tails=p->n_tails;
    a->ratio=p->ratio;
    a->emit_table=p->n_emit?p->emit:0;
    a->tail_table=p->n_tails?p->tails:0;
    return (int)(p->n_emit+p->n_tails);
}
