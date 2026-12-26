// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_index_plan.h"
typedef uint32_t U;
enum { LIMIT=1048576, TILE=DSV41_SELECT_TILE };
static U least(U a,U b){return a<b?a:b;}
static U div_up(U a,U b){return (a+b-1)/b;}
static U aligned(const void *p,U n){return p && !((uintptr_t)p&(n-1));}
static U shift_for(U n){
    U s=0;
    while((1u<<s)<n)s++;
    return s;
}
static U merge_count(U n,U k){return ((n-1)/TILE)*k+least((n-1)%TILE+1,k);}
static U levels(U n,U k){
    U depth=1;
    while(n>TILE){n=merge_count(n,k);depth++;}
    return depth;
}
static U merge_words(U n,U k){
    U words=0;
    while(n>TILE){
        words+=2*div_up(n,TILE)*k;
        n=merge_count(n,k);
    }
    return words;
}
static U is_sparse(U phase,U n){return phase==DSV41_INDEX_REINDEX && n>16384;}
static U make_max(U phase,U n){return phase==DSV41_INDEX_SOURCE && n>16384;}
static U sparse_length(U n){return 16377+(n-1)%8;}

/* Group up to six dense rows of one request into a score record. A
 * candidate list is per row. Never cross the 16384 boundary on reindex. */
static U group_rows(U phase,U n,U left){
    if(n<=512 || is_sparse(phase,n))return 1;
    U rows=least(6,left);
    if(phase==DSV41_INDEX_REINDEX)rows=least(rows,16385-n);
    return rows;
}

int dsv41_index_size(const Dsv41IndexRun *runs,U count,U phase,Dsv41IndexSize *z){
    if(!runs || !z || !count || count>DSV41_BATCH_ROWS || phase>DSV41_INDEX_REINDEX)return -1;
    *z=(Dsv41IndexSize){0};
    U ratio=phase==DSV41_INDEX_RATIO2?2:1;
    for(U i=0;i<count;i++){
        const Dsv41IndexRun *r=runs+i;
        if(!r->rows || r->rows>DSV41_BATCH_ROWS-z->rows || r->first_position>LIMIT-r->rows)return -1;
        U end=r->first_position+r->rows,visible=end/ratio;
        if(!r->pids || r->n_pages<div_up(end,16))return -1;
        z->rows+=r->rows;
        if(phase!=DSV41_INDEX_REINDEX)z->appends+=visible-r->first_position/ratio;
        U dense=0;
        for(U j=0;j<r->rows;){
            U n=(r->first_position+j+1)/ratio;
            U m=group_rows(phase,n,r->rows-j);
            U last=(r->first_position+j+m)/ratio;
            U sparse=is_sparse(phase,n);
            if(n>512){
                if(!sparse)dense=last;
                U width=sparse?16384:div_up(last,64)*64;
                z->words+=m*(width+(make_max(phase,last)?width/8:0));
                z->scored+=m;
            }
            for(U t=0;t<m;t++){
                U live=(r->first_position+j+t+1)/ratio;
                z->prefix+=least(live,512);
                z->words+=merge_words(sparse?sparse_length(live):live,512);
                if(make_max(phase,live))z->words+=merge_words(div_up(live,8),2048);
                if(phase!=DSV41_INDEX_RATIO2 && live>16384)z->candidates++;
            }
            j+=m;
        }
        if(!(ratio==2?r->cache_r2:r->cache_r1))z->tiles+=div_up(dense,64);   /* cached tiles are not packed */
    }
    return 0;
}

typedef struct {
    Dsv41IndexPlan *p;
    U *work;
    U max_scores, max_select[3];
} Builder;

/* Right-align trees by depth so short and long rows finish in the same
 * root launch. Each level keeps IDs in strictly increasing logical order. */
static int tree(Builder *b,const U *scores,const U *ids,U n,U k,U flags,
                const U *pids,U *root_ids,U *mapped,U ratio){
    U depth=levels(n,k);
    if(depth>3)return -1;
    for(U l=3-depth;l<3;l++){
        U tiles=n?div_up(n,TILE):1;
        U *vals=0,*out=root_ids;
        if(l<2){
            vals=b->work;
            out=vals+tiles*k;
            b->work=out+tiles*k;
        }else if(k==512){
            flags|=DSV41_SELECT_PHYSICAL;
            if(ratio==2)flags|=DSV41_SELECT_RATIO2;
        }
        Dsv41SelectTask *a=&b->p->tasks[l][b->p->select_count[l]++];
        *a=(Dsv41SelectTask){scores,ids,vals,out,l==2?mapped:0,l==2?pids:0,n,k,flags,0};
        if(!dsv41_select_valid(a))return -1;
        if(tiles>b->max_select[l])b->max_select[l]=tiles;
        if(l<2){
            n=merge_count(n,k);
            scores=vals;
            ids=out;
            flags=0;
        }
    }
    return 0;
}

int dsv41_index_plan(const Dsv41IndexRun *runs,U count,U phase,
                     const Dsv41IndexBuffers *buf,Dsv41IndexPlan *p){
    if(!buf || !p || dsv41_index_size(runs,count,phase,&p->size))return -1;
    U ratio=phase==DSV41_INDEX_RATIO2?2:1,span=16/ratio;
    const Dsv41IndexSize z=p->size, cap=buf->capacity;
    if(!buf->pages || buf->pages>INT32_MAX/span || cap.tiles<z.tiles || cap.words<z.words ||
       cap.prefix<z.prefix || cap.candidates<z.candidates || (z.tiles&&!aligned(buf->tiles,32)) ||
       (z.prefix&&!aligned(buf->prefix,4)) || (z.candidates&&!aligned(buf->candidates,32)))return -1;
    if(z.scored && (!aligned(buf->scratch,16) || !aligned(buf->q,16) || !aligned(buf->qs,4) ||
       !aligned(buf->weights,4) || !aligned(buf->key,16) || !aligned(buf->ks,4)))return -1;
    p->phase=phase;
    p->score_count=0;
    for(U l=0;l<3;l++)p->select_count[l]=0;
    Builder b={p,buf->scratch,0,{0,0,0}};
    U row=0,app=0,used=0,cand=0,pc=0;
    p->prefix_ptr[0]=0;
    for(U i=0;i<count;i++){
        const Dsv41IndexRun *r=runs+i;
        const U *pids=r->device_pids?r->device_pids:r->pids;
        U first=r->first_position,end=first+r->rows;
        if(!aligned(pids,4))return -1;
        U bad=0;   /* OR-reduction (vectorizes), same result as the early return */
        for(U page=least(r->checked_pages,div_up(end,16));page<div_up(end,16);page++)bad|=r->pids[page]>=buf->pages;
        if(bad)return -1;
        if(phase!=DSV41_INDEX_REINDEX){
            for(U key=first/ratio;key<end/ratio;key++){
                p->origin[app]=key*ratio;
                p->dest[app++]=r->pids[key/span]*span+key%span;
            }
        }
        U dense=0;
        const U cached=ratio==2?r->cache_r2:r->cache_r1;   /* 1 + offset of this run's persistent tiles */
        if(cached && (!buf->tile_base || cached-1>buf->tile_total ||
                      div_up(end/ratio,64)>buf->tile_total-(cached-1)))return -1;
        const Dsv41IndexTile *run_tiles=cached?buf->tile_base+(cached-1):buf->tiles+used;
        for(U j=0;j<r->rows;){
            U n=(first+j+1)/ratio;
            U m=group_rows(phase,n,r->rows-j);
            U last=(first+j+m)/ratio;
            U sparse=is_sparse(phase,n),maxima=make_max(phase,last);
            U width=sparse?16384:div_up(last,64)*64;
            U *scores=0,*mx=0;
            if(n>512){
                if(!sparse)dense=last;
                scores=b.work;
                b.work+=width*m;
                if(maxima){mx=b.work;b.work+=m*width/8;}
                Dsv41IndexCandidates *c=sparse?buf->candidates+cand:0;
                U tiles=width/64;
                if(tiles>b.max_scores)b.max_scores=tiles;
                Dsv41ScoreRecord *s=&p->scores[p->score_count++];
                *s=(Dsv41ScoreRecord){
                    (uintptr_t)(buf->q+row*2048),(uintptr_t)(buf->qs+row*128),
                    (uintptr_t)(buf->weights+row*32),(uintptr_t)buf->key,(uintptr_t)buf->ks,
                    sparse?(uintptr_t)c->physical:(uintptr_t)run_tiles,
                    (uintptr_t)scores,(uintptr_t)(p->ends+row),sparse?(uintptr_t)c->logical:0,
                    m,width*4,sparse?2048:div_up(last,8),width/2,(uintptr_t)mx};
            }
            for(U t=0;t<m;t++,row++){
                U live=(first+j+t+1)/ratio;
                p->ends[row]=live;
                Dsv41IndexCandidates *c=(make_max(phase,live)||sparse)?buf->candidates+cand++:0;
                if(live && tree(&b,scores?scores+t*width:0,sparse?c->logical:0,
                   sparse?sparse_length(live):live,512,sparse?DSV41_SELECT_LIFT:0,
                   pids,0,buf->prefix+pc,ratio))return -1;
                if(make_max(phase,live) && tree(&b,mx+t*(width/8),0,div_up(live,8),2048,
                   DSV41_SELECT_BLOCKS,pids,c->logical,c->physical,ratio))return -1;
                pc+=least(live,512);
                p->prefix_ptr[row+1]=(int32_t)pc;
            }
            j+=m;
        }
        if(dense && !cached){
            Dsv41IndexView view={r->pids,r->n_pages,buf->pages,dense,ratio};
            U nt=div_up(dense,64);
            if(dsv41_index_tiles(&view,0,nt,buf->tiles+used,0))return -1;
            used+=nt;
        }
    }
    U s=shift_for(b.max_scores);
    p->score=(Dsv41ScoreArgs){(uintptr_t)p->scores,s,(1u<<s)-1};
    p->score_groups=p->score_count<<s;
    for(U l=0;l<3;l++){
        s=shift_for(b.max_select[l]);
        p->select[l]=(Dsv41SelectArgs){p->tasks[l],s,(1u<<s)-1};
        p->select_groups[l]=p->select_count[l]<<s;
    }
    return row==z.rows && app==z.appends && used==z.tiles && pc==z.prefix &&
           cand==z.candidates && (!z.words || b.work==buf->scratch+z.words)?0:-1;
}

int dsv41_index_bind(const Dsv41IndexInputs *a,const Dsv41IndexBuffers *b,
                     const Dsv41IndexPlan *p,Dsv41IndexProjections *out){
    if(!a || !b || !p || !out || p->size.rows>DSV41_BATCH_ROWS ||
       p->size.appends>p->size.rows || p->phase>DSV41_INDEX_REINDEX)return -1;
    if(p->size.scored && (!aligned(a->x,16) || !aligned(a->w,16) ||
       !aligned(a->xs,4) || !aligned(a->ws,4) || !aligned(a->rot,8) ||
       !aligned(a->hidden,32) || !aligned(a->weights_proj,32)))return -1;
    if(p->size.appends && (!aligned(a->latent,32) || !aligned(a->wk,32) ||
       !aligned(a->knorm,2) || !aligned(a->key_rot,8) || !aligned(b->key,16) ||
       !aligned(b->ks,4)))return -1;
    out->query_arg=(uintptr_t)out->queries;
    out->key_arg=(uintptr_t)out->keys;
    U qn=0,kn=0;
    /* Skip leading and trailing rows with no ranking work. Preserve row
     * order across requests to share the dense projection weights. */
    U first=0,end=p->size.rows;
    while(first<end && p->ends[first]<=512)first++;
    while(end>first && p->ends[end-1]<=512)end--;
    for(U i=first;i<end;i+=16){
        Dsv41IndexQW *q=&out->queries[qn++];
        *q=(Dsv41IndexQW){{a->x+1280*i,a->xs+40*i,a->w,a->ws,a->rot+64*i,
                           b->q+2048*i,b->qs+128*i,least(16,end-i),0},
                          a->hidden+5120*i,a->weights_proj,b->weights+32*i,0};
    }
    U capacity=b->pages*(p->phase==DSV41_INDEX_RATIO2?8:16);
    for(U i=0;i<p->size.appends;i+=8){
        out->keys[kn++]=(Dsv41IndexKey){a->latent+512*i,a->wk,a->knorm,a->key_rot+64*i,
                                       p->dest+i,b->key,b->ks,least(8,p->size.appends-i),capacity};
    }
    out->query_groups=160*qn;
    out->key_groups=kn;
    return 0;
}
