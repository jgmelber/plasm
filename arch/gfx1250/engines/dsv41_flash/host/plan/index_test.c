// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_index_step.h"
#include "dsv41_kargs_abi.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { LIM=1<<20, NT=16*(LIM/64+LIM/128+256) };
static _Alignas(64) Dsv41IndexBound bound;
static _Alignas(64) Dsv41IndexTile tiles[NT];
static Dsv41IndexSetup in;
static Dsv41IndexRun runs[16];
static Dsv41TailState states[16];
static uint32_t grid[PL_MAX_LAUNCH];
static unsigned ids[16][65536];
static Dsv41Plan p,base;
static Dsv41Arena a;
static Dsv41Bind b;
static Dsv41DraftInputs x;
static Dsv41WRef w[44][W_COUNT];
static _Alignas(64) unsigned char out[512*1024];
static uint32_t off[PL_MAX_LAUNCH],nb,checks,zero_skips;
static const char *why;
static float *rot;
#define V(id) ((uintptr_t)dsv41_buf_va(&a,&b,b.rank,(id)))
#define A(x) ((uintptr_t)(x))
#define D(type) type k;memcpy(&k,out+off[j],sizeof k);assert(sizeof(k)==dsv41_kernels[l->kernel].karg_size)
static int bind(void){return dsv41_kargs_build(&p,&a,&b,out,sizeof out,off,grid,&nb,&why);}
static void setup(void){
 b.w=w;b.draft=&x;x.capacity=16384;
 b.rot[0]=0xa00000000;b.rot[1]=0xb00000000;
 for(int j=0;j<4;j++)b.arena_va[j]=0x100000000ull*(1+j);
 for(int j=1;j<B_COUNT;j++)b.ext[j]=0x1000000000ull*(1+j);
 for(int l=0;l<44;l++)for(int j=0;j<W_COUNT;j++){
  uint64_t v=0x30000000000ull+(uint64_t)(l*W_COUNT+j)*0x10000000;
  w[l][j]=(Dsv41WRef){v,v+64,v+128,v+192};
 }
 for(int i=0;i<3;i++){x.kv[i]=0xc00000000ull+0x2000000*i;x.ks[i]=x.kv[i]+0x1000000;}
 b.csr[0].indptr_extend=0x900000000;b.csr[0].indices_extend=0x900010000;
 x.weights=(Dsv41DraftWeights){(void*)0x10000,(void*)0x20000,(void*)0x30000,(void*)0x40000,(void*)0x50000,(void*)0x60000,(void*)0x70000};
 rot=calloc(LIM,64*sizeof(float));assert(rot);
 in.rot=rot;in.rot_rows=LIM;in.pages=16*65536;in.runs=runs;in.tiles=tiles;
 in.states=states;in.slots=64;
 for(unsigned q=0;q<3;q++){
   Dsv41Pool *pl=&b.pool[2+6*q];
   pl->prev_v=0x16000000000ull+q*0x200000;
   pl->prev_g=pl->prev_v+0x100000;
 }
 in.candidates=(void*)0x500000000000ull;
 for(unsigned j=0;j<4;j++){
   in.index_k[j]=0x330000000000ull+j*0x100000000ull;
   in.index_ks[j]=in.index_k[j]+0x80000000;
 }
 for(unsigned q=0;q<16;q++){
   for(unsigned t=0;t<65536;t++)ids[q][t]=(65535-t)*16+q;
   runs[q]=(Dsv41IndexRun){ids[q],(void*)(0x660000000000ull+q*0x100000),65536,0,1,0,0,0};
 }
 for(unsigned cls=1;cls<3;cls++){
    b.csr[cls].indptr_extend=b.csr[0].indptr_extend;
    b.csr[cls].indices_extend=b.csr[0].indices_extend;
    b.csr[cls].total_tokens=8192;
 }
}
static unsigned layers[8]={2,8,14,20,24,28,32,36};
static void cases(unsigned n,unsigned pos,unsigned width,unsigned mixed,unsigned rank,unsigned flags){
 unsigned m=0;
 in.count=n;
 for(unsigned q=0;q<n;q++){
   unsigned len=mixed?1+q%6:width;
   unsigned start=mixed?(q%3==0?0:q%3==1?1021:pos):pos;
   states[q]=(Dsv41TailState){4*q,4,start%2?4*q+2:DSV41_NO_TAIL,width<=6};
   runs[q].first_position=start;runs[q].rows=len;m+=len;
   for(unsigned t=start?start-1:0;t<start+len;t++){
     rot[64*t]=(float)t;rot[64*t+63]=(float)(t+1);
   }
 }
 unsigned max=(rank&1)?96:m<5*n?5*n:m;
 b.rank=(int)rank;x.batch=n;b.index=0;
 assert(!dsv41_arena_init(&a,max,dsv41_moe_tasks_bound(max)));
 assert(!dsv41_plan_step(&base,m,flags));
 assert(!dsv41_append_draft(&base,m,n,width>6));
 in.tile_count=0;in.words=0;in.candidate_count=0;
 for(unsigned f=0;f<3;f++){
   Dsv41IndexSize z;assert(!dsv41_index_size(runs,n,f,&z));
   in.tile_count+=z.tiles;
   if(in.words<z.words)in.words=z.words;
   if(in.candidate_count<z.candidates)in.candidate_count=z.candidates;
 }
 assert(in.tile_count<=NT);
 if(dsv41_index_step(&base,&p,&a,&b,&in,&bound)){
   fprintf(stderr,"index fail n%u pos%u w%u mx%u r%u f%u\n",n,pos,width,mixed,rank,flags);abort();
 }
 assert(!dsv41_plan_check(&p,&a,&why)&&!bind());
 assert(b.index==&bound);
 unsigned mask[8]={0},attn=0;
 for(unsigned j=0;j<p.n;j++){
  Dsv41Launch *l=p.l+j;
  unsigned L=l->layer;
  if(l->kernel==K_CSA2){
    D(Dsv41Csa2CompressArgs);
    Dsv41CompressionPlan *t=&bound.compression[L==20];
    assert(k.n_emit==t->n_emit&&k.n_tails==t->n_tails&&grid[j]==t->n_emit+t->n_tails);
    assert(k.n_emit==bound.plans[L==20].size.appends);
    if(k.n_emit)assert(k.emit_table==t->emit);
    if(k.n_tails)assert(k.tail_table==t->tails&&k.prev_v_out==k.prev_v_in&&k.prev_g_in==k.prev_g_out);
    assert(A(k.v_in)==V(B_COMP_VG)&&A(k.g_in)==(L==20?0:V(B_COMP_VG)+2048*max));
  }else assert(dsv41_kargs_built(&b,l->kernel) ? l->grid_wgs==grid[j] : grid[j]==0);
  if(l->kernel==K_ATTN&&L>=2&&L<40){
    D(AttnKargs);
    unsigned f=L>=20;
    assert(A(k.kv_indices_prefix)==V(B_TOPK)&&k.kv_indptr_prefix==bound.plans[f].prefix_ptr);
    assert(A(k.kv_indices_extend)==b.csr[0].indices_extend&&k.total_tokens==8192);
    assert(k.total_pages==(int)(in.pages*(f?16:8)));attn++;
  }
  if(l->kernel!=K_INDEX_KEY&&l->kernel!=K_INDEX_IQW&&l->kernel!=K_INDEX_H32&&l->kernel!=K_SELECT)continue;
  unsigned ix=0;
  while(ix<8&&layers[ix]!=L)ix++;
  assert(ix<8&&l->grid_wgs>0&&l->M==m);
  unsigned f=ix<3?0:ix==3?1:2,owner=ix<3?ix:3;
  Dsv41IndexPlan *ip=&bound.plans[f];Dsv41IndexProjections *proj=&bound.proj[ix];
  unsigned g=l->grid_wgs;
  if(l->kernel==K_INDEX_KEY){
    D(uint64_t);assert(k==A(proj->keys)&&g==(ip->size.appends+7)/8&&ix<4);
    for(unsigned u=0;u<g;u++){
      Dsv41IndexKey *a0=proj->keys+u;
      assert(A(a0->key)==in.index_k[owner]&&A(a0->scale)==in.index_ks[owner]&&A(a0->w)==w[L][W_INDEX_K].a);
      assert(A(a0->latent)==V(B_LATENT)+8192*u&&a0->dest==ip->dest+8*u);
      for(unsigned t=0;t<a0->rows;t++)assert(a0->rot[64*t]==ip->origin[8*u+t]);
    }
    mask[ix]|=1;
  }else if(l->kernel==K_INDEX_IQW){
    D(uint64_t);assert(k==A(proj->queries)&&g%160==0&&g<=960);
    for(unsigned u=0;u<g/160;u++){
      Dsv41IndexQW *q=proj->queries+u;
      unsigned t=(A(q->query.x)-V(B_QR_X))/1280;
      assert(t<m&&A(q->query.xs)==V(B_QR_X)+1280*max+40*t);
      assert(A(q->query.q)==V(B_IDX_Q)+2048*t&&A(q->query.qs)==V(B_IDX_Q)+2048*max+128*t);
      assert(A(q->query.w)==w[L][W_INDEX_Q].a&&A(q->w)==w[L][W_INDEX_Q].c);
      assert(A(q->x)==V(B_XN)+10240*t&&A(q->out)==V(B_IDX_W)+128*t);
    }
    mask[ix]|=2;
  }else if(l->kernel==K_INDEX_H32){
    D(Dsv41ScoreArgs);
    assert(g==ip->score_count*(1u<<k.tile_shift));
    Dsv41ScoreRecord *rr=(void*)(uintptr_t)k.records;
    for(unsigned u=0;u<ip->score_count;u++){
      assert(rr[u].key==in.index_k[owner]&&rr[u].key_scale==in.index_ks[owner]);
      assert(rr[u].scores>=V(B_IDX_SCORE)&&rr[u].scores+rr[u].rows*rr[u].row_stride<=V(B_IDX_SCORE)+4ull*in.words);
      if(rr[u].blocks)assert(f==2&&rr[u].blocks>=A(in.candidates)&&rr[u].blocks<A(in.candidates+in.candidate_count));
    }
    mask[ix]|=4;
  }else{
    D(Dsv41SelectArgs);
    assert(l->round<=2&&k.tasks==ip->tasks[l->round]);
    assert(g==ip->select_count[l->round]*(1u<<k.shift));
    mask[ix]|=8u<<l->round;
  }
 }
 assert(attn==38);
 for(unsigned ix=0;ix<8;ix++){
   Dsv41IndexPlan *ip=&bound.plans[ix<3?0:ix==3?1:2];
   unsigned want=(!!ip->size.appends)|(ip->size.scored?6u:0u);
   for(unsigned lev=0;lev<3;lev++)if(ip->select_count[lev])want|=8u<<lev;
   assert(mask[ix]==want);
   if(!want)zero_skips++;
   unsigned row=0,pre=0,app=0;
   for(unsigned i=0;i<n;i++)for(unsigned t=0;t<runs[i].rows;t++,row++){
      unsigned position=runs[i].first_position+t,live=(position+1)/(ix<3?2:1);
      assert(bound.q_rot[row][0]==position&&bound.q_rot[row][63]==position+1);
      assert(ip->ends[row]==live&&ip->prefix_ptr[row]==(int)pre);
      pre+=live<512?live:512;
      if(ix<4&&(ix==3||position%2)){
        unsigned gid=ids[i][position/16]*(ix<3?8:16)+(position%16)/(ix<3?2:1);
        assert(ip->dest[app++]==gid);
      }
   }
   assert(ip->prefix_ptr[m]==(int)pre&&app==ip->size.appends);
 }
 checks++;
}
int main(void){
 setup();
 unsigned pos[]={0,1,509,511,512,513,1022,1023,1024,8191,8192,16381,16383,16384,16385,65537,131070,LIM-6};
 for(unsigned i=0;i<sizeof pos/sizeof *pos;i++){
   for(unsigned r=0;r<4;r++)cases(1,pos[i],r+1,0,r,i%8);
   cases(16,pos[i],6,1,i%4,i%8);
 }
 for(unsigned m=7;m<=96;m++)cases(1,16385-m,m,0,m%4,m%8);
 cases(1,LIM-96,96,0,1,7);
 cases(16,LIM-6,6,0,3,7);
 assert(zero_skips);
 assert(dsv41_index_step(&base,&base,&a,&b,&in,&bound));
 unsigned words=in.words;in.words--;assert(dsv41_index_step(&base,&p,&a,&b,&in,&bound));in.words=words;
 in.tile_count--;assert(dsv41_index_step(&base,&p,&a,&b,&in,&bound));in.tile_count++;
 in.candidate_count--;assert(dsv41_index_step(&base,&p,&a,&b,&in,&bound));in.candidate_count++;
 in.rot_rows--;assert(dsv41_index_step(&base,&p,&a,&b,&in,&bound));in.rot_rows++;
 ids[0][0]=in.pages;assert(dsv41_index_step(&base,&p,&a,&b,&in,&bound));ids[0][0]=65535*16;
 assert(!dsv41_index_step(&base,&p,&a,&b,&in,&bound));
 for(unsigned j=0;j<p.n;j++)if(p.l[j].kernel==K_SELECT){
   p.l[j].round=3;assert(bind());break;
 }
 free(rot);
 printf("E3_INDEX_OK %u shapes M1..96 ctx1..1048576, %u empty phases skipped, bound=%zu B\n",checks,zero_skips,sizeof bound);
 return 0;
}
