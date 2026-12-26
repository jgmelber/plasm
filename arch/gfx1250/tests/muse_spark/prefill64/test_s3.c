// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit module for the offline S3 candidate. No runtime entry point.
// Caller supplies a host-writable public allocator and synchronous launch wrapper.
// Stop on any error. The launcher must hold on device wait failure, without teardown.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <stddef.h>

typedef uint32_t U;
typedef uint8_t B;
typedef uint16_t H;
typedef struct {U offset, position, slot, rows;} Tile;
typedef struct {
    float *o,*q;
    B *k,*v;
    float *ml;
    U stride,tiles,full,qh,kh,mask,m,splits;
    U *pages;
    Tile *desc;
    float *ks,*vs;
    uint64_t pad;
} Args;
typedef struct {H *dst;float *o,*ml,*gate;U heads,splits;uint64_t pad;} Merge;
_Static_assert(sizeof(Args)==112 && offsetof(Args,pages)==72 && sizeof(Merge)==48,"ABI");
typedef struct {
    void *(*alloc)(size_t);
    // The wrapper must copy args to a fresh aligned buffer, enqueue, and wait before return.
    int (*run)(const char *image,const void *args,size_t bytes,U groups,U threads,U lds);
} Runner;
enum { GUARD=256, D=64, Q=32, K=4, ST=66560, SH=9728 };
static const char *const ref="k_cb_gqa_mixed_splitkv_fp8.bin";
static const char *const alt="k_cb_gqa_prefill64_fp8.bin";
static const char *const merge="k_cb_gqa_splitkv_merge_bf16.bin";
static U random32(U *x) {
    *x ^= *x << 13; *x ^= *x >> 17; *x ^= *x << 5; return *x;
}
static void *buf(const Runner *r,size_t n) {
    B *p=r->alloc(n+2*GUARD);
    if (!p) return NULL;
    memset(p,0xa9,n+2*GUARD);
    return p+GUARD;
}
static int guards(const void *ptr,size_t n){
    const B *p=ptr;
    for(int i=0;i<GUARD;i++)if(p[i-GUARD]!=0xa9 || p[n+i]!=0xa9)return 1;
    return 0;
}
static void fill32(float *ptr,size_t n,U pattern){
    for(size_t i=0;i<n;i++)memcpy(ptr+i,&pattern,4);
}
static int finite32(const float *x){
    U u;memcpy(&u,x,4);return (u&0x7f800000u)!=0x7f800000u;
}
static float unbf16(H x){U t=(U)x<<16;float v;memcpy(&v,&t,4);return v;}
static int prepare(const Runner *r,Args *a,float **gate,U m,U h,U s,U seed){
    if(s!=2||h%64||!seed||m<64||m>4096||h>ST*16-m)return 1;
    U np=(h+m+15)/16,nt=(m+7)/8;
    size_t q=(size_t)m*Q*D,kv=(size_t)np*16*K*D;
    *a=(Args){0};
    a->q=buf(r,4*q);*gate=buf(r,4*q);
    a->k=buf(r,kv);a->v=buf(r,kv);a->ks=buf(r,4*kv/D);a->vs=buf(r,4*kv/D);
    a->pages=buf(r,2*ST*4);a->desc=buf(r,nt*sizeof(Tile));
    if(!a->q||!*gate||!a->k||!a->v||!a->ks||!a->vs||!a->pages||!a->desc)return 1;
    a->stride=ST;a->tiles=nt;a->full=1;a->qh=Q;a->kh=K;a->mask=~0u;a->m=m;a->splits=s;
    for(U i=0;i<nt;i++)a->desc[i]=(Tile){i*8,h+i*8,1,m-i*8<8?m-i*8:8};
    for(U i=0;i<2*ST;i++)a->pages[i]=0;
    for(U i=0;i<np;i++)a->pages[ST+i]=np-i-1;
    for(U i=1;i<np;i++){
        U j=random32(&seed)%(i+1),v=a->pages[ST+i];
        a->pages[ST+i]=a->pages[ST+j];a->pages[ST+j]=v;
    }
    for(size_t i=0;i<q;i++){
        a->q[i]=((int)(random32(&seed)%2049)-1024)/1024.f;
        (*gate)[i]=((int)(random32(&seed)%2049)-1024)/512.f;
    }
    for(size_t i=0;i<kv;i++){
        U x=random32(&seed),y=random32(&seed);
        a->k[i]=(0x28+(x%48))|(x>>31<<7);
        a->v[i]=(0x28+(y%48))|(y>>31<<7);
    }
    for(size_t i=0;i<kv/D;i++){
        a->ks[i]=(1+random32(&seed)%19)/64.f;
        a->vs[i]=(1+random32(&seed)%23)/64.f;
    }
    return 0;
}
static Args partial[2];
static int eval(const Runner *r,Args a,float *gate,H *dst,int candidate) {
    U m=a.m,s=a.splits,nt=a.tiles,nw=m/64;
    size_t nh=(size_t)m*s*Q;
    a.o=buf(r,nh*D*4);a.ml=buf(r,nh*2*4);
    if(!a.o||!a.ml)return 1;
    U marker=candidate?0x7fc0aaaa:0x7fc05555;
    fill32(a.o,nh*D,marker);fill32(a.ml,nh*2,marker);
    for(size_t i=0;i<(size_t)m*Q*D;i++)dst[i]=candidate?0xffc3:0x7fc5;
    __sync_synchronize();
    if(!candidate){
        if(r->run(ref,&a,sizeof(a),nt*K*s,256,17408))return 1;
    }else{
        Args b=a;b.tiles=nw;
        if(r->run(alt,&b,sizeof(b),nw*K*s,512,SH))return 1;
        if(m%64){
            b.tiles=nt-nw*8;b.desc=a.desc+nw*8;
            if(r->run(ref,&b,sizeof(b),b.tiles*K*s,256,17408))return 1;
        }
    }
    __sync_synchronize();
    if(guards(a.o,nh*D*4)||guards(a.ml,nh*8))return 1;
    for(size_t i=0;i<nh;i++){
        U pos=(i/Q)%m,sp=i/(Q*m);
        U end=a.desc[pos/8].position+a.desc[pos/8].rows;
        U blocks=(end+31)/32;
        int empty=sp*((blocks+s-1)/s)>=blocks;
        if(!finite32(a.ml+2*i+1))return 1;
        if(empty){
            if(a.ml[2*i+1]!=0.f||a.ml[2*i]!=-INFINITY)return 1;
            if(candidate && pos<nw*64){
                for(int d=0;d<D;d++)if(a.o[i*D+d]!=0.f)return 1;
            }
            continue;
        }
        if(!finite32(a.ml+2*i)||!(a.ml[2*i+1]>0.f))return 1;
        for(int d=0;d<D;d++)if(!finite32(a.o+i*D+d))return 1;
    }
    partial[candidate]=a;
    Merge z={dst,a.o,a.ml,gate,m*Q,s,0};
    if(r->run(merge,&z,sizeof(z),m*Q,32,0))return 1;
    __sync_synchronize();
    size_t q=(size_t)m*Q*D,kv=(size_t)((a.desc[0].position+m+15)/16)*16*K*D;
    return guards(dst,q*2)||guards(gate,q*4)||guards(a.q,q*4)
        || guards(a.o,nh*D*4)||guards(a.ml,nh*8)||guards(a.k,kv)||guards(a.v,kv)
        || guards(a.ks,kv/D*4)||guards(a.vs,kv/D*4)
        || guards(a.pages,2*ST*4)||guards(a.desc,nt*sizeof(Tile));
}
static int compare_partials(void){
    const Args *a=partial,*b=partial+1;
    const size_t heads=(size_t)a->m*a->splits*Q;
    size_t diffs=0;
    for(int field=0;field<3;field++){
        size_t changed=0,total=0,first=SIZE_MAX;
        double peak=0,err=0,norm=0;
        for(size_t i=0;i<heads;i++){
            if((a->ml[i*2+1]==0.f)!=(b->ml[i*2+1]==0.f))return 1;
            // The reference leaves O undefined for an empty split.
            if(!a->ml[i*2+1])continue;
            for(int k=0;k<(field==2?D:1);k++){
                size_t j=field==2?i*D+k:i*2+field;
                float x=(field==2?a->o:a->ml)[j],y=(field==2?b->o:b->ml)[j];
                if(!isfinite(x)||!isfinite(y))return 1;
                double d=fabs((double)x-y);
                if(d>peak)peak=d;
                err+=d*d;norm+=(double)x*x;
                if(x!=y){if(!changed)first=j;changed++;}
                total++;
            }
        }
        printf("partial %s checked=%zu different=%zu max_abs=%.9g relative_L2=%.9g",
            field==2?"O":field?"sum":"max",total,changed,peak,sqrt(err/fmax(norm,1.e-20)));
        if(changed)printf(" first_index=%zu",first);
        puts("");
        diffs+=changed;
    }
    return diffs?2:0;
}
// One isolated fixture per call. The caller resets its arena only after a confirmed drain.
int s3_case(const Runner *r,U m,U h,U s,U seed){
    Args a;float *gate;
    if(prepare(r,&a,&gate,m,h,s,seed))return 1;
    size_t n=(size_t)m*Q*D;
    H *gold=buf(r,n*2),*out=buf(r,n*2);
    if(!gold||!out)return 1;
    if(eval(r,a,gate,gold,0)||eval(r,a,gate,out,1))return 1;
    int partial_rc=compare_partials();
    if(partial_rc==1)return 1;
    size_t ndiff=0;double maxerr=0,err2=0,norm=0;
    for(size_t i=0;i<n;i++){
        float x=unbf16(gold[i]),y=unbf16(out[i]);
        if(!isfinite(x)||!isfinite(y))return 1;
        if(gold[i]!=out[i])ndiff++;
        double d=fabs((double)x-y);
        if(d>maxerr)maxerr=d;
        err2+=d*d;norm+=(double)x*x;
    }
    printf("M=%u prefix=%u splits=%u seed=%u checked=%zu different=%zu max_abs=%.9g relative_L2=%.9g\n",
       m,h,s,seed,n,ndiff,maxerr,sqrt(err2/fmax(norm,1.e-20)));
    if(!(norm>0))return 1;
    return (partial_rc||ndiff)?2:0;
}
