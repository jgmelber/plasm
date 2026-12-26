// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* CPU test of ergo_sample_merge_host against a C reference + distribution checks.
 * nasm -f elf64 -DMS_SPX_TP4 -I.. -I../../../../runtime ../ergo_sample_host.asm -o esh.o
 * cc -O2 -no-pie test_ergo_sample_merge.c esh.o -lm   (stubs for the hook's externs below) */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { float t, top_p; uint64_t seed; uint32_t pos, slot; uint64_t rsvd; } Row;
typedef struct { void *cand[8]; void *stats[8]; Row *rows; uint32_t *out; uint32_t *row_idx; uint32_t n_rows, Kf, n_gpus, pad; } Args;
typedef struct { float y; uint32_t id; } Cand;
extern int ergo_sample_merge_host(Args *);
extern uint64_t ergo_sample_rng_bits(uint64_t, uint32_t);
#define STUB(n) void n(void){}
STUB(ergo_cb_get_logits) STUB(cb_alloc_ka) STUB(kfd_mgpu_set_inst_pref) STUB(kfd_mgpu_alloc_vram) STUB(kfd_mgpu_alloc_shared) STUB(kfd_mgpu_enqueue) STUB(kfd_mgpu_sync_all)
uint32_t g_n_gpus = 4; char ergo_req_sampling[64 * 16];
extern uint64_t ergo_sample_stat_rows, ergo_sample_stat_greedy, ergo_sample_stat_lowmass, ergo_sample_stat_cand_sum;
static uint64_t rs = 88172645463325252ull;
static double urand(void){ rs ^= rs<<13; rs ^= rs>>7; rs ^= rs<<17; return (rs>>11)*(1.0/9007199254740992.0);}
static int cmpc(const void*a,const void*b){ float x=((Cand*)a)->y,y=((Cand*)b)->y; return x<y?1:x>y?-1:0; }
#define G 4
#define K 64
int main(void){
  int V = 4096; /* per GPU */
  int R = 200;
  Cand *cand[G]; float *stats[G];
  for(int g=0; g<G; g++){ cand[g]=malloc(sizeof(Cand)*R*K); stats[g]=malloc(8*R); }
  Row *rows = calloc(R, sizeof(Row)); uint32_t *out = calloc(R,4);
  float *x = malloc(sizeof(float)*G*V);
  Cand *tmp = malloc(sizeof(Cand)*V);
  int mism = 0;
  uint32_t ref[1000];
  for(int r=0;r<R;r++){
    float T = (r%5==0)?0.0f:(r%5==1?1.0f:(r%5==2?0.7f:(r%5==3?1.3f:1.0f)));
    float tp = (r%3==0)?0.99f:((r%3==1)?1.0f:0.9f);
    double spread = (r%2)?3.0:12.0;
    for(int i=0;i<G*V;i++) x[i]=(float)(spread*(urand()*urand()) - 2.0);
    rows[r].t=T; rows[r].top_p=tp; rows[r].seed=0x1234+r*7; rows[r].pos=r*3;
    float s = (T>1e-4f)? 1.0f/T : 1.0f;
    for(int g=0; g<G; g++){
      float m=-INFINITY; for(int i=0;i<V;i++){ float y=x[g*V+i]*s; tmp[i].y=y; tmp[i].id=g*V+i; if(y>m)m=y; }
      double z=0; for(int i=0;i<V;i++) z+=exp((double)tmp[i].y-m);
      qsort(tmp,V,sizeof(Cand),cmpc);
      memcpy(&cand[g][r*K],tmp,sizeof(Cand)*K);
      stats[g][2*r]=m; stats[g][2*r+1]=(float)z;
    }
    /* reference */
    Cand all[G*K]; int n=0;
    for(int g=0;g<G;g++) for(int k=0;k<K;k++) all[n++]=cand[g][r*K+k];
    /* stable by (y desc, g order) : emulate 4-way merge order */
    if(!(T>1e-4f)){ Cand b=all[0]; for(int i=1;i<n;i++) if(all[i].y>b.y) b=all[i]; ref[r]=b.id; continue; }
    /* merge order */
    int h[G]={0}; Cand mg[G*K]; for(int i=0;i<n;i++){ int bg=-1; for(int g=0;g<G;g++){ if(h[g]>=K) continue; if(bg<0||cand[g][r*K+h[g]].y>cand[bg][r*K+h[bg]].y) bg=g; } mg[i]=cand[bg][r*K+h[bg]]; h[bg]++; }
    double M=-INFINITY; for(int g=0;g<G;g++) if(stats[g][2*r]>M) M=stats[g][2*r];
    double Z=0; for(int g=0;g<G;g++) Z+=stats[g][2*r+1]*exp(stats[g][2*r]-M);
    double th = tp<1.0f? (double)tp*Z : INFINITY;
    double w[G*K], cum=0; int L=0;
    for(int i=0;i<n;i++){ w[i]=exp((double)mg[i].y-M); cum+=w[i]; L=i+1; if(cum>=th) break; }
    double u=(ergo_sample_rng_bits(rows[r].seed,rows[r].pos)>>11)*(1.0/9007199254740992.0);
    double tg=u*cum, acc=0; int pick=L-1; for(int i=0;i<L;i++){ acc+=w[i]; if(acc>tg){pick=i;break;} }
    ref[r]=mg[pick].id;
  }
  Args a; memset(&a,0,sizeof a);
  for(int g=0;g<G;g++){a.cand[g]=cand[g]; a.stats[g]=stats[g];}
  a.rows=rows; a.out=out; a.n_rows=R; a.Kf=K; a.n_gpus=G;
  int rc = ergo_sample_merge_host(&a);
  for(int r=0;r<R;r++) if(out[r]!=ref[r]){ mism++; if(mism<5) printf("row %d got %u ref %u\n",r,out[r],ref[r]); }
  printf("rc=%d mismatches=%d/%d rows=%lu greedy=%lu lowmass=%lu avgL=%.1f\n",rc,mism,R,ergo_sample_stat_rows,ergo_sample_stat_greedy,ergo_sample_stat_lowmass,(double)ergo_sample_stat_cand_sum/(ergo_sample_stat_rows-ergo_sample_stat_greedy));
  /* distribution test: tiny vocab fully covered: V=16 per GPU, K=16 */
  {
    int v=16, KK=16, N=200000; float xs[64]; for(int i=0;i<64;i++) xs[i]=(float)(urand()*4);
    float T=0.8f; double p[64], Zt=0, mx=-1e9; for(int i=0;i<64;i++){ if(xs[i]/T>mx) mx=xs[i]/T; }
    for(int i=0;i<64;i++){ p[i]=exp(xs[i]/T-mx); Zt+=p[i]; }
    Cand *c2[G]; float *s2[G]; Row *r2=calloc(N,sizeof(Row)); uint32_t *o2=calloc(N,4);
    for(int g=0;g<G;g++){ c2[g]=malloc(sizeof(Cand)*N*KK); s2[g]=malloc(8*N);
      Cand t2[16]; float m=-INFINITY; double z=0; float s=1.0f/T;
      for(int i=0;i<v;i++){ t2[i].y=xs[g*v+i]*s; t2[i].id=g*v+i; if(t2[i].y>m) m=t2[i].y; }
      for(int i=0;i<v;i++) z+=exp((double)t2[i].y-m);
      qsort(t2,v,sizeof(Cand),cmpc);
      for(int n=0;n<N;n++){ memcpy(&c2[g][n*KK],t2,sizeof t2); s2[g][2*n]=m; s2[g][2*n+1]=(float)z; } }
    for(int n=0;n<N;n++){ r2[n].t=T; r2[n].top_p=1.0f; r2[n].seed=42; r2[n].pos=n; }
    Args b; memset(&b,0,sizeof b); for(int g=0;g<G;g++){b.cand[g]=c2[g]; b.stats[g]=s2[g];}
    b.rows=r2; b.out=o2; b.n_rows=N; b.Kf=KK; b.n_gpus=G;
    ergo_sample_merge_host(&b);
    int hist[64]={0}; for(int n=0;n<N;n++) hist[o2[n]]++;
    double chi=0; for(int i=0;i<64;i++){ double e=N*p[i]/Zt; chi+=(hist[i]-e)*(hist[i]-e)/e; }
    printf("distribution chi2=%.1f (63 dof, expect ~63 +- 11)\n",chi);
    /* top_p truncation test */
    for(int n=0;n<N;n++) r2[n].top_p=0.5f;
    ergo_sample_merge_host(&b);
    int idx[64]; for(int i=0;i<64;i++) idx[i]=i;
    for(int i=0;i<64;i++) for(int j=i+1;j<64;j++) if(p[idx[j]]>p[idx[i]]){int t=idx[i];idx[i]=idx[j];idx[j]=t;}
    double cum=0; int L=0; for(int i=0;i<64;i++){ cum+=p[idx[i]]/Zt; L=i+1; if(cum>=0.5) break; }
    memset(hist,0,sizeof hist); for(int n=0;n<N;n++) hist[o2[n]]++;
    int outside=0; for(int i=L;i<64;i++) outside+=hist[idx[i]];
    double chi2=0; for(int i=0;i<L;i++){ double e=N*(p[idx[i]]/Zt)/cum; chi2+=(hist[idx[i]]-e)*(hist[idx[i]]-e)/e; }
    printf("top_p=0.5: nucleus L=%d outside=%d chi2=%.1f (%d dof)\n",L,outside,chi2,L-1);
  }
  return mism?1:0;
}
