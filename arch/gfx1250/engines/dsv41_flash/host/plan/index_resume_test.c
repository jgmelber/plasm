// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#define main previous_cases
#include "index_test.c"
#undef main
enum { RQ=16, ROWS=512, PLANE=RQ*ROWS/2 };
static _Alignas(64) float pv[3][64][512],pg[3][64][512];
static _Alignas(64) uint16_t norm[512],latent[512];
static _Alignas(64) uint8_t cache[3][PLANE][512],scales[3][PLANE][16];
static unsigned pos[RQ],slot[RQ],req[RQ],keep[RQ],pairs,resumes,parity[16],mismatches;
static void fill(float *v,float *g,unsigned layer,unsigned q,unsigned t){
 for(unsigned h=0;h<512;h++){
   v[h]=((int)((h*61+t*31+q*17+layer*19)%157)-78)*0.015625f;
   g[h]=((int)((h*11+t*57+q*23+layer*41)%67)-33)*0.03125f;
 }
}
static void step(unsigned it,unsigned n){
 unsigned m=0;
 in.count=n;
 for(unsigned i=0;i<n;i++){
   unsigned q=it<3?(it==1):((it*7+11*i)%RQ);
   req[i]=q;
   unsigned width=it<3?1:1+(it*5+3*i+q)%6;
   assert(pos[q]+width<ROWS);
   runs[i]=(Dsv41IndexRun){ids[q],0,ROWS/16,pos[q],width,0,0,0};
   states[i]=(Dsv41TailState){4*q,4,slot[q],1};
   keep[i]=it<3?1:1+(it*7+5*i)%width;
   if(pos[q]&1){
     resumes++;
     if(parity[q]!=(it&1))mismatches++;
   }
   m+=width;
 }
 x.batch=n;
 assert(!dsv41_plan_step(&base,m,it%8));
 assert(!dsv41_append_draft(&base,m,n,0));
 assert(!dsv41_index_step(&base,&p,&a,&b,&in,&bound)&&!bind());
 unsigned owners=0;
 for(unsigned j=0;j<p.n;j++){
   Dsv41Launch *l=p.l+j;
   if(l->kernel!=K_CSA2||l->layer==20)continue;
   unsigned ix=owners++;
   D(Dsv41Csa2CompressArgs);
   assert(l->layer==layers[ix]&&grid[j]==k.n_emit+k.n_tails);
   unsigned row=0;
   for(unsigned i=0;i<n;i++)for(unsigned t=0;t<runs[i].rows;t++,row++){
     fill((float*)k.v_in+512*row,(float*)k.g_in+512*row,ix,req[i],pos[req[i]]+t);
   }
   dsv41_e24a_csa2_compress_cpu(&k);
   unsigned emit=0;
   for(unsigned i=0;i<n;i++){
     unsigned q=req[i];
     for(unsigned t=0;t<runs[i].rows;t++){
       unsigned abs=pos[q]+t;
       if(!(abs&1))continue;
       unsigned phys=(abs/16*RQ+q)*8+(abs%16)/2;
       assert(emit<k.n_emit&&phys==k.emit_table[emit].phys_row&&abs-1==k.emit_table[emit].cpos);
       float v[1024],g[1024];uint8_t val[512],sc[16];
       fill(v,g,ix,q,abs-1);fill(v+512,g+512,ix,q,abs);
       Dsv41Csa2Emit single={0,1,abs-1,0};
       Dsv41Csa2CompressArgs ref={.v_in=v,.g_in=g,.comp_norm_w=norm,.rot=rot,
         .emit_table=&single,.latent_bf16=latent,.comp_kv_ptr=val,.comp_kv_sc_ptr=sc,.n_emit=1,.ratio=2};
       dsv41_e24a_csa2_compress_cpu(&ref);
       assert(!memcmp(latent,k.latent_bf16+512*emit,1024));
       assert(!memcmp(val,cache[ix][phys],512)&&!memcmp(sc,scales[ix][phys],16));
       emit++;pairs++;
     }
   }
   assert(emit==k.n_emit);
 }
 assert(owners==3);
 for(unsigned i=0;i<n;i++){
   unsigned q=req[i];
   assert(!dsv41_compression_accept(&bound.compression[0],i,keep[i],slot+q));
   pos[q]+=keep[i];
   if(pos[q]&1){
     parity[q]=(it+1)&1;
     assert(slot[q]>=4*q&&slot[q]<4*q+4);
     for(int z=0;z<3;z++){
       float v[512],g[512];fill(v,g,z,q,pos[q]-1);
       assert(!memcmp(pv[z][slot[q]],v,sizeof v)&&!memcmp(pg[z][slot[q]],g,sizeof g));
     }
   }else assert(slot[q]==DSV41_NO_TAIL);
 }
}
int main(void){
 setup();
 assert(!dsv41_arena_init(&a,96,dsv41_moe_tasks_bound(96)));
 void *arena=aligned_alloc(256,(a.total+255ull)&~255ull);assert(arena);
 b.arena_va[0]=A(arena);b.rank=0;
 in.pages=RQ*ROWS/16;
 for(unsigned j=0;j<512;j++)norm[j]=0x3f80;
 for(unsigned t=0;t<ROWS;t++)for(unsigned h=0;h<32;h++){
   rot[64*t+2*h]=(t+h)%2;rot[64*t+2*h+1]=1.f-rot[64*t+2*h];
 }
 b.rot[1]=A(rot);
 for(unsigned i=0;i<3;i++){
   Dsv41Pool *pl=&b.pool[layers[i]];
   pl->prev_v=A(pv[i]);pl->prev_g=A(pg[i]);
   pl->comp_kv=A(cache[i]);pl->comp_sc=A(scales[i]);
   w[layers[i]][W_COMP].c=A(norm);
 }
 for(unsigned q=0;q<RQ;q++){
   slot[q]=DSV41_NO_TAIL;
   for(unsigned j=0;j<ROWS/16;j++)ids[q][j]=j*RQ+q;
 }
 for(unsigned i=0;i<100;i++) step(i,i<3?1:1+(i*3)%16);
 assert(mismatches&&pairs>2000);
 printf("RESUME_OK 100 batches, %u owner pairs, %u odd resumes, %u against opposite global bank parity\n",pairs,resumes,mismatches);
 free(arena);free(rot);return 0;
}
