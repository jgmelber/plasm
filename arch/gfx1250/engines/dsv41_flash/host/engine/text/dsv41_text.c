// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_text.h"

typedef uint32_t U;

void dsv41_text_init(Dsv41TextState *s,uint64_t id,U base){
    s->id=id;s->slot_base=base;s->position=0;s->prior=DSV41_NO_TAIL;s->anchor=UINT32_MAX;
    dsv41_engram_state_init(&s->history);
}

/* A request may share a read-only prefix. A write to a physical row
 * must have no other logical reader or writer, including after wrap. */
/* SWA page references of one step: <= 10 window pages per run + one per 16 rows + run edges */
#define TX_REFS (DSV41_MAX_RUNS*10+DSV41_ROWS/16+16)
/* per-page union of the read / write masks of the step so far, in a hash on the page id (was a scan
 * over every earlier reference: O(refs^2), ~0.5 ms at 300 runs). A new reference conflicts with some earlier
 * one exactly when it conflicts with the union: (OR reads) & write != 0 or (OR writes) & active != 0.
 * Entries are valid for the current epoch only (no clearing per step). Not reentrant: one caller thread. */
#define TX_HASH 16384u
typedef struct { U pid,read,write,epoch; } Slot;
_Static_assert(TX_HASH>=2*TX_REFS, "TX_HASH below twice the references of a step");
static Slot tx_tab[TX_HASH];
static U tx_epoch;
static void tx_begin(void){
    if(!++tx_epoch){ for(U i=0;i<TX_HASH;i++)tx_tab[i].epoch=0; tx_epoch=1; }
}

/* ids distinct and slot ranges [base, base+4) disjoint; heapsort, O(count log count) (was a pairwise
 * scan, ~50 us at 512 runs). Freestanding: no qsort. */
static void tx_heap(uint64_t *a,U n){
    for(U i=n/2;i-->0;){
        for(U r=i;;){U c=2*r+1;if(c>=n)break;if(c+1<n&&a[c+1]>a[c])c++;if(a[r]>=a[c])break;uint64_t x=a[r];a[r]=a[c];a[c]=x;r=c;}
    }
    for(U e=n;e-->1;){
        uint64_t x=a[0];a[0]=a[e];a[e]=x;
        for(U r=0;;){U c=2*r+1;if(c>=e)break;if(c+1<e&&a[c+1]>a[c])c++;if(a[r]>=a[c])break;x=a[r];a[r]=a[c];a[c]=x;r=c;}
    }
}
static int tx_distinct(const Dsv41TextState *b,U n){
    static uint64_t ids[DSV41_MAX_RUNS],bases[DSV41_MAX_RUNS];
    if(n>DSV41_MAX_RUNS)return -1;
    for(U j=0;j<n;j++){ids[j]=b[j].id;bases[j]=b[j].slot_base;}
    tx_heap(ids,n);tx_heap(bases,n);
    for(U j=1;j<n;j++)if(ids[j]==ids[j-1] || bases[j]-bases[j-1]<4)return -1;
    return 0;
}
static int check_window(const Dsv41TextRun *r,U start,U end,U cap,U *num){
    U first=start<127?0:start-127;
    for(U p=first;p<end;){
        U page=p>>4;
        if(page<r->first_page || page-r->first_page>=r->n_swa)return -1;
        U pid=r->swa[page-r->first_page];
        if(pid>=cap || *num>=TX_REFS)return -1;
        U last=(page+1)*16;
        if(last>end)last=end;
        U active=((1u<<(last-p))-1)<<(p&15);
        U write=start<=p ? active : start>=last ? 0 : active & (0xffffu<<(start&15));
        U h=(pid*0x9E3779B1u)>>18;
        while(tx_tab[h].epoch==tx_epoch && tx_tab[h].pid!=pid)h=(h+1)&(TX_HASH-1);
        Slot *e=tx_tab+h;
        if(e->epoch!=tx_epoch)*e=(Slot){pid,0,0,tx_epoch};
        if((e->read&write) || (e->write&active))return -1;
        e->read|=active; e->write|=write;
        (*num)++;
        p=last;
    }
    return 0;
}
int dsv41_text_prepare(const Dsv41TextConfig *cfg,const Dsv41TextRun *runs,
                       U count,U seed,U parity,Dsv41TextBatch *t){
    if(seed>1){if(t)t->rows=0;return -1;}
    return dsv41_text_prepare_mixed(cfg,runs,count,seed?0:count,parity,t);
}

int dsv41_text_prepare_mixed(const Dsv41TextConfig *cfg,const Dsv41TextRun *runs,
                       U count,U v,U parity,Dsv41TextBatch *t){
    if(t)t->rows=0;
    if(!cfg || !cfg->compressed || !cfg->plain || !cfg->eng || !runs || !t ||
       !count || count>(v?(U)DSV41_DRAFT_MAX:DSV41_MAX_RUNS) || v>count || parity>1 || !cfg->swa_pages ||
       cfg->swa_pages>INT32_MAX/16 || !cfg->slots || cfg->slots>INT32_MAX ||
       cfg->eng[0].layer_id!=1 || cfg->eng[1].layer_id!=14)return -1;
    tx_begin();
    Dsv41AttentionRun ar[DSV41_MAX_RUNS];
    U m=0,n=0,nref=0,ends[DSV41_ROWS];
    Dsv41TextWire *w=&t->wire;
    for(U j=0;j<count;j++){
        const U seed=j>=v;
        const Dsv41TextRun *r=runs+j;
        const Dsv41TextState *s=r->state;
        if(!s || !r->tokens || !r->swa || !r->pages || !r->rows || r->rows>DSV41_ROWS-m ||
           (!seed && r->rows>6) || r->forced>r->rows || (seed && r->forced) ||
           s->position>1048576-r->rows || s->slot_base>cfg->slots ||
           cfg->slots-s->slot_base<4 || (!seed && r->tokens[0]!=s->anchor))return -1;
        U start=s->position,end=start+r->rows;
        if(end>cfg->rot_rows || r->n_pages<(end+15)/16 ||
           (start&1 ? (s->prior<s->slot_base || s->prior-s->slot_base>=4) : s->prior!=DSV41_NO_TAIL))return -1;
        if(check_window(r,start,end,cfg->swa_pages,&nref))return -1;
        t->live[j]=r->state;t->before[j]=*s;
        ar[j]=(Dsv41AttentionRun){r->swa,r->first_page,r->n_swa,cfg->swa_pages,start,r->rows,0};
        t->runs[j]=(Dsv41IndexRun){r->pages,r->device_pages,r->n_pages,start,r->rows,0,0,0};
        t->tails[j]=(Dsv41TailState){s->slot_base,4,s->prior,!seed};
        w->runs[j]=(Dsv41DraftRun){m,start,r->rows,r->forced};
        for(U k=0;k<r->rows;k++){
            U id=r->tokens[k];
            if(id>=DSV41_HEAD_VOCAB || cfg->compressed[id]>=DSV41_ENGRAM_COMP_VOCAB_SIZE)return -1;
            t->tokens[m+k]=id;
            t->compressed[m+k]=(int32_t)cfg->compressed[id];
            t->pos[m+k]=start+k;
            for(U h=0;h<64;h++)w->rot[m+k][h]=cfg->plain[(start+k)*64+h];
        }
        for(U l=0;l<2;l++)if(dsv41_engram_hash_batch(cfg->eng+l,&s->history,
            t->compressed+m,r->rows,w->groups[l]+24*m))return -1;
        m+=r->rows;
        if(!seed)n=m;
    }
    if(tx_distinct(t->before,count))return -1;
    for(U j=0;j<5*v;j++)w->direct[j]=j;
    if(dsv41_attention_rows(ar,count,DSV41_ROWS,0,DSV41_ROWS*128,w->empty,w->extend_ptr,w->extend_ids,ends)!=(int)m)return -1;
    if(v && dsv41_advance_validate(w->runs,v,n,w->extend_ptr,w->extend_ids,
        (U)w->extend_ptr[n],16*cfg->swa_pages,cfg->rot_rows))return -1;
    for(U r=0;r<m;r++)t->phys[r]=(U)w->extend_ids[w->extend_ptr[r+1]-1];
    t->no_logits=0;t->plain=0;t->verifies=v;t->verify_rows=n;
    t->batch=count;t->seed=!v;t->parity=parity;t->swa_rows=16*cfg->swa_pages;
    t->slots=cfg->slots;t->rows=m;
    return 0;
}

int dsv41_text_bind(const Dsv41TextBatch *t,uint64_t va,Dsv41Bind *b,
                    Dsv41IndexSetup *i,Dsv41DraftInputs *d,Dsv41EngramBind *g){
    if(!t || !t->rows || !va || va>UINT64_MAX-sizeof t->wire || (va&15) || !b || !i || !d || !g)return -1;
#define W(x) (va+offsetof(Dsv41TextWire,x))
    g->row_ids[0]=W(groups[0]);g->row_ids[1]=W(groups[1]);g->mask=0;
    b->engram=g;
    /* plain: a seed-only dispatch (embed, head, exchange builders); batch 1 is unused without DSpark kernels */
    d->batch=t->plain?1:t->seed?t->batch:t->verifies;d->parity=t->parity;d->capacity=t->swa_rows;
    b->draft=d;
    b->ext[B_DROPE]=W(rot);b->ext[B_DRUN]=W(runs);b->ext[B_DDIRECT]=W(direct);
    for(U j=0;j<3;j++){
        b->csr[j].indptr_extend=W(extend_ptr);b->csr[j].indices_extend=W(extend_ids);
        b->csr[j].total_tokens=(int)t->swa_rows;
    }
    b->csr[0].indptr_prefix=W(empty);b->csr[0].indices_prefix=W(extend_ids);b->csr[0].total_pages=0;
    i->states=t->tails;i->slots=t->slots;i->runs=t->runs;i->count=t->batch;
    b->index=0;
#undef W
    return 0;
}

static int unchanged(const Dsv41TextState *a,const Dsv41TextState *b){
    if(!a || a->id!=b->id || a->position!=b->position || a->prior!=b->prior ||
       a->slot_base!=b->slot_base || a->anchor!=b->anchor)return 0;
    for(U i=0;i<3;i++)if(a->history.history[i]!=b->history.history[i])return 0;
    return 1;
}

int dsv41_text_finish(const Dsv41TextBatch *t,const Dsv41CompressionPlan *tails,
                      const Dsv41TextReadback result[4],Dsv41TextResult *out,
                      U *parity){
    if(!t || !tails || !result || !out || !parity || *parity!=t->parity ||
       !t->batch || t->batch>(t->plain?DSV41_MAX_RUNS:(U)DSV41_DRAFT_MAX) || !t->rows || t->rows>DSV41_ROWS ||
       t->verifies>t->batch || t->seed!=!t->verifies || t->verify_rows>t->rows ||
       t->no_logits>t->seed || (t->plain && (!t->seed || t->no_logits)) ||
       tails->ratio!=2 || tails->n_runs!=t->batch)return -1;
    Dsv41TextState states[DSV41_MAX_RUNS];
    Dsv41TextResult temp[DSV41_MAX_RUNS];
    for(U q=0;q<4;q++){
        const Dsv41TextReadback *r=result+q;
        if(r->lamport_error || r->exchange_error)return -1;
        if(t->no_logits)continue;
        if(!r->top_ids || (!t->seed&&(!r->keep||!r->next)))return -1;
        for(U k=0;k<t->rows;k++)if(r->top_ids[k]>=DSV41_HEAD_VOCAB || r->top_ids[k]!=result[0].top_ids[k])return -1;
    }
    const U *top=result[0].top_ids;
    for(U j=0;j<t->batch;j++){
        const Dsv41DraftRun run=t->wire.runs[j];
        const U seed=j>=t->verifies;
        if(!unchanged(t->live[j],t->before+j) || tails->prior[j]!=t->before[j].prior ||
           tails->verify[j]!=!seed || tails->start[j]!=run.first ||
           tails->start[j+1]!=run.first+run.width || !run.width || run.first>=t->rows ||
           run.width>t->rows-run.first)return -1;
        U keep=seed?run.width:run.forced;
        if(!keep){
            keep=1;
            while(keep<run.width && t->tokens[run.first+keep]==top[run.first+keep-1])keep++;
        }
        if(keep>run.width)return -1;
        temp[j]=(Dsv41TextResult){keep,{t->no_logits?UINT32_MAX:top[run.first+keep-1]},{0}};
        if(!seed){
            for(U q=0;q<4;q++){
                const U *next=result[q].next+j*6;
                if(result[q].keep[j]!=keep || next[0]!=temp[j].next[0])return -1;
                for(U k=1;k<6;k++){
                    if(next[k]>=DSV41_HEAD_VOCAB || next[k]!=result[0].next[j*6+k])return -1;
                    temp[j].next[k]=next[k];
                }
            }
        }
        Dsv41TextState *s=states+j;
        *s=t->before[j];
        if(dsv41_compression_accept(tails,j,keep,&s->prior) ||
           dsv41_engram_commit(&s->history,t->compressed+run.first,run.width,keep))return -1;
        s->position+=keep;
        s->anchor=temp[j].next[0];
        if(s->position&1){
            if(s->prior<s->slot_base || s->prior-s->slot_base>=4 || s->prior==t->before[j].prior)return -1;
            U k=0;
            while(k<tails->n_tails && k<DSV41_BATCH_ROWS && tails->tails[k].src_idx!=run.first+keep-1)k++;
            if(k>=tails->n_tails || k>=DSV41_BATCH_ROWS || tails->tails[k].dst_slot!=s->prior)return -1;
        }else if(s->prior!=DSV41_NO_TAIL)return -1;
    }
    for(U j=0;j<t->batch;j++){
        *t->live[j]=states[j];out[j]=temp[j];
    }
    *parity^=t->seed && !t->no_logits;
    return 0;
}

int dsv41_text_export(const Dsv41TextBatch *t,Dsv41TextWire *dst){
    if(!t || !dst || !t->rows || t->rows>DSV41_ROWS || !t->batch || t->batch>(t->plain?DSV41_MAX_RUNS:(U)DSV41_DRAFT_MAX) ||
       t->verifies>t->batch || t->seed!=!t->verifies || dst==&t->wire)return -1;
    const U m=t->rows,n=t->verifies;
    const Dsv41TextWire *w=&t->wire;
    U ids=(U)w->extend_ptr[m];
    if(ids<m || ids>128*m)return -1;
    if(!t->seed){
        for(U i=0;i<n;i++)dst->runs[i]=w->runs[i];
        for(U i=0;i<5*n;i++)dst->direct[i]=w->direct[i];
    }
    for(U l=0;l<2;l++)for(U i=0;i<24*m;i++)dst->groups[l][i]=w->groups[l][i];
    for(U i=0;i<m;i++)for(U j=0;j<64;j++)dst->rot[i][j]=w->rot[i][j];
    for(U i=0;i<=m;i++)dst->empty[i]=0;
    for(U i=0;i<=m;i++)dst->extend_ptr[i]=w->extend_ptr[i];
    for(U i=0;i<ids;i++)dst->extend_ids[i]=w->extend_ids[i];
    return (int)((t->seed?0:n*(sizeof *w->runs+5*4))+m*(2*96+256)+8*(m+1)+4*ids);
}
