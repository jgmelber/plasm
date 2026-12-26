// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_kargs.h"
#include "dsv41_kargs_abi.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static Dsv41Plan p;
static Dsv41Arena a;
static Dsv41Bind b;
static Dsv41DraftInputs x;
static Dsv41WRef w[44][W_COUNT];
static _Alignas(64) unsigned char out[512*1024];
static uint32_t off[PL_MAX_LAUNCH], nb;
static unsigned tests;
static const char *why;
#define V(id) ((uintptr_t)dsv41_buf_va(&a,&b,b.rank,(id)))
#define A(x) ((uintptr_t)(x))
#define D(type) type k;memcpy(&k,out+off[j],sizeof k);assert(sizeof(k)==dsv41_kernels[l->kernel].karg_size)
static int bind(void){
 return dsv41_kargs_build(&p,&a,&b,out,sizeof out,off,0,&nb,&why);
}
static void run(int m,int n,int seed,int rank,unsigned flags,int pad){
 int r=n*5,max=pad?96:(seed||m>r?m:r);
 assert(!dsv41_arena_init(&a,max,dsv41_moe_tasks_bound(max)));
 assert(!dsv41_plan_step(&p,m,flags));
 unsigned first=p.n;
 assert(!dsv41_append_draft(&p,m,n,seed));
 b.rank=rank;x.batch=n;x.parity=(m+n+rank)&1;
 assert(!dsv41_plan_check(&p,&a,&why));
 if(bind()){fprintf(stderr,"m=%d n=%d seed=%d %s\n",m,n,seed,why);assert(0);}
 unsigned taps=0,ex=0,att=0,head=0,marks=0,mix=0,routers=0;
 assert(dsv41_kargs_bytes(&p)<sizeof out);
 for(unsigned j=0;j<p.n;j++){
  Dsv41Launch *l=p.l+j;
  int L=l->layer,d=j>=first;
  assert(off[j]%64==0);
  if(d) assert(L>=40 && L<=43);
  switch(l->kernel){
   case K_TAP:{ D(Dsv41DraftTap);
    assert(k.tap==taps++ && k.tap+37==l->layer && A(k.stream)==V(l->rd[0]));
    assert(A(k.x)==V(B_TAP_X) && A(k.xs)==V(B_TAP_X)+15360*max); break; }
   case K_EMBED:{ D(Dsv41Embed);
    assert(k.rank_mode==(unsigned)(rank+4*d)&&A(k.partial)==V(B_PARTIAL)&&A(k.ids)==V(d?B_DNEXT:B_TOKENS));break; }
   case K_HEAD16:case K_HEAD:{ D(Dsv41TopHead);
    assert(A(k.top)==V(B_LOGIT_TOP)&&A(k.x)==V(B_XN)&&k.w==x.weights.head&&k.rank==(unsigned)rank);head++;break; }
   case K_TOP_EXCHANGE:{ D(Dsv41TopExchange);
    assert(k.column==ex && k.parity==(x.parity^(ex&1)) && k.rows==(unsigned)(d?n:m));
    for(int q=0;q<4;q++)assert(A(k.peer[q])==b.arena_va[q]+a.off[B_DTBOX]);
    assert(A(k.error)==V(B_DERR)&&A(k.out)==V(d?B_DNEXT:B_TOP_IDS));ex++;break; }
   case K_ADVANCE:{ D(Dsv41Advance);
    assert(A(k.runs)==V(B_DRUN)&&A(k.candidates)==V(B_TOKENS)&&A(k.target)==V(B_TOP_IDS));
    assert(A(k.swa_ids)==b.csr[0].indices_extend&&A(k.dest)==V(B_DDEST)&&A(k.accepted)==V(B_DKEEP));
    assert(A(k.extend_ids)+20*r<=V(B_DMAP)+a.size[B_DMAP]);break; }
   case K_DNORM:{ D(Dsv41DraftNorm);
    assert(A(k.input)==V(B_DPROJ)&&A(k.xs)==V(B_DX)+5120*max&&k.zero_src==(flags&1));break; }
   case K_DKV:{ D(Dsv41DraftKV);
    for(int q=0;q<3;q++)assert(A(k.kv[q])==x.kv[q]&&A(k.ks[q])==x.ks[q]);
    assert(A(k.input)==V(B_DKV)&&A(k.dest)==V(B_DDEST)&&A(k.rot)==V(B_DROPE)&&k.zero_src==(flags&1));break; }
   case K_DUAL_QKV:{ D(Dsv41DualQkvPrepArgs);
    assert(A(k.rot)==b.rot[L>=2&&L<40]&&A(k.pos)==V(d?B_DPOS:B_POS));
    if(d)assert(A(k.swa_pids)==V(B_DDIRECT)&&A(k.swa_kv_ptr)==V(B_DNOISE)&&A(k.swa_kv_sc_ptr)==V(B_DNOISE)+512*max);
    break; }
   case K_Q_ROPE:{ D(Dsv41QRopePackArgs); assert(A(k.rot)==b.rot[L>=2&&L<40]&&A(k.pos)==V(d?B_DPOS:B_POS));break; }
   case K_INV_ROPE:{ D(Dsv41InvRopePackArgs); assert(A(k.rot)==b.rot[L>=2&&L<40]&&A(k.pos)==V(d?B_DPOS:B_POS));break; }
   case K_ATTN:if(d){ D(AttnKargs);
    assert(A(k.unified_kv_ptr)==x.kv[L-40]&&A(k.unified_kv_scale_ptr)==x.ks[L-40]);
    assert(A(k.kv_ptr)==V(B_DNOISE)&&A(k.kv_scale_ptr)==V(B_DNOISE)+512*max);
    assert(A(k.kv_indptr_prefix)==V(B_DMAP)&&A(k.kv_indptr_extend)==V(B_DMAP)+4*(r+1));
    assert(A(k.kv_indices_prefix)==V(B_DMAP)+8*(r+1)&&A(k.kv_indices_extend)==V(B_DMAP)+8*(r+1)+512*r);
    assert(k.N==r&&k.total_tokens==r&&k.total_pages==(int)x.capacity);att++;}break;
   case K_GEMM_M1:case K_GEMM_M2:case K_GEMM_M4:case K_GEMM_M6:{ D(GemmKargs);
    assert(A(k.wp)==w[L][l->wt].a&&A(k.ws)==w[L][l->wt].b);
    assert(k.out_bf16==(l->wt==W_ENG_WKV));
    if(l->epi==EPI_QROPE)assert(A(k.epi.rot)==b.rot[L>=2&&L<40]&&A(k.epi.pos)==V(d?B_DPOS:B_POS));
    assert(A(k.xs)==V(l->rd[0])+(unsigned)(max*k.ldx));
    assert((uint64_t)(k.out_bf16?2:4)*k.ldy*k.M<=a.size[l->wr[0]]);
    break; }
   case K_MOE_GU:{ D(Dsv41MoeGuArgs);
    unsigned q=(d?3:6)*l->M,e=d?128:384,u=q<e?q:e,t=u+(q-u)/16;
    assert(k.n_tasks_ptr==V(B_TASKS)+208*t && k.n_tasks==t);
    assert(k.out_mid_scale==V(B_MOE_ACT)+16ull*a.max_tasks*640);
    assert(k.w1_fp4==w[L][W_MOE_GU].a && k.w3_fp4==w[L][W_MOE_GU].c);break;}
   case K_MOE_DN:{ D(Dsv41MoeDnArgs);
    unsigned q=(d?3:6)*l->M,e=d?128:384,u=q<e?q:e,t=u+(q-u)/16;
    assert(k.n_tasks_ptr==V(B_TASKS)+208*t && k.n_tasks==t);
    assert(k.mid_scale==V(B_MOE_ACT)+16ull*a.max_tasks*640);
    assert(k.w2_fp4==w[L][W_MOE_DN].a);
    if((flags&4) && l->M<=16){   /* M > 16: mode 2 + K_AR_PUSH */
      assert(k.out_mode==3 && k.push_n_dst==4 && k.push_M==l->M && k.push_counters_ptr==V(B_COUNTERS)+512);
      assert(k.push_add2_ptr==V(B_SH_OUT)&&k.push_err_ptr==V(B_LAMPORT_ERR));
      for(int rank2=0;rank2<4;rank2++)assert(k.push_dst[rank2]==b.arena_va[rank2]+a.off[B_INBOX0+l->lamport_slot]+rank*10240ull*max);
    }else assert(k.out_mode==2);
    break;}
   case K_ROUTER:case K_ROUTER_M16:if(d){ D(Dsv41RouterArgs);
    int q=3*r,u=q<128?q:128,t=u+(q-u)/16;
    assert(k.E==128 && k.top_k==3 && k.max_tasks==t && A(k.n_tasks)==V(B_TASKS)+208*t);
    routers++;}break;
   case K_HC_SEAM:if(d){ D(Dsv41HcSeamArgs);
    int wt=mix==6?W_FINAL:mix%2?W_HC_FFN:W_HC_ATTN;
    assert(l->wt==wt&&A(k.norm_w)==w[L][wt].d&&L==40+(int)mix/2);mix++;}break;
   case K_BASE16:case K_BASE:{ D(Dsv41Head);assert(A(k.logits)==V(B_DLOGITS)&&k.w==x.weights.head);head++;break;}
   case K_MARKOV:{ D(Dsv41Markov);assert(k.step==marks++ && A(k.ids)==V(B_DNEXT)&&A(k.logits)==V(B_DLOGITS));break;}
   case K_CONFIDENCE:{ D(Dsv41Confidence);assert(A(k.scores)==V(B_DCONF));break;}
   default:break;
  }
 }
 assert(taps==3&&ex==(seed?1:6)&&head==(seed?1:2)&&att==(seed?0:3)&&marks==(seed?0:5)&&mix==(seed?0:7)&&routers==att);
 ++tests;
}
int main(void){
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
 for(unsigned f=0;f<8;f++)for(int q=0;q<4;q++){
    for(int n=1;n<=16;n++)for(int m=n;m<=6*n;m++)run(m,n,0,q,f,(q&1));
    for(int m=1;m<=96;m++)run(m,1,1,q,f,q&1);
 }
 run(1,1,0,3,3,0);
 for(unsigned j=0;j<p.n;j++){
  Dsv41Launch *l=p.l+j, orig=*l;
  if(l->kernel==K_ATTN){l->layer=l->wl=43;assert(bind());}
  if(l->kernel==K_MARKOV){l->round=5;assert(bind());}
  if(l->kernel==K_TOP_EXCHANGE){l->round=6;assert(bind());}
  if(l->kernel==K_TAP){l->layer=36;assert(bind());}
  *l=orig;
 }
 x.batch=2;assert(bind());x.batch=1;
 b.draft=0;assert(bind());b.draft=&x;
 p.n=PL_MAX_LAUNCH+1;assert(bind()&&!dsv41_kargs_bytes(&p));
 printf("DRAFT_KARGS_OK %u plans all TP ranks\n",tests);
 return 0;
}
