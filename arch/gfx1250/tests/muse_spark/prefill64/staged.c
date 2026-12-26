// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Standalone one-case hardware fixture. Build separately. Never invoked by CPU checks.
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include "test_s3.c"
#include "embedded.h"
extern int64_t kfd_mgpu_init(int);
extern void *kfd_mgpu_alloc_vram(int,uint64_t,uint32_t);
extern void kfd_mgpu_enqueue(int,void*,void*,U,U,U);
extern int64_t kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);
enum { PUBLIC=0xB0000001u, EXEC=0xF0000001u };
static volatile sig_atomic_t stopping;
static const char *stage;
static void request_stop(int sig){stopping=sig;}
static void *kernels[3];
static B *args;
static U index_ka;
static uint64_t last_elapsed;
static void *allocate(size_t n){
    if(stopping||n>(512u<<20))return NULL;
    return kfd_mgpu_alloc_vram(0,n,PUBLIC);
}
static void *upload(const B *src,size_t length){
    size_t size=(length+8191)&~(size_t)4095;
    void *dst=kfd_mgpu_alloc_vram(0,size,EXEC);
    if(!dst)return NULL;
    memset(dst,0,size);
    memcpy(dst,src,length);
    __sync_synchronize();
    if(memcmp(src,dst,length))return NULL;
    return dst;
}
static uint64_t clock_ns(void){
    struct timespec ts;
    if(clock_gettime(CLOCK_MONOTONIC_RAW,&ts))return 0;
    return 1000000000ull*ts.tv_sec+ts.tv_nsec;
}
static int dispatch(const char *name,const void *arg,size_t n,U groups,U width,U lds){
    const int id=name==ref?0:name==alt?1:name==merge?2:-1;
    if(stopping||id<0||index_ka>=64||groups==0||groups>131072)return 1;
    if(id==2){
        const Merge *z=arg;
        if(n!=sizeof(*z)||width!=32||lds||groups!=z->heads||z->splits!=2)return 1;
    }else{
        const Args *a=arg;
        if(n!=sizeof(*a)||a->splits!=2||a->qh!=Q||a->kh!=K||a->full!=1||a->mask!=~0u
           ||groups!=a->tiles*8||a->m<64||a->m>4096||a->stride!=ST)return 1;
        if(id==1 && (width!=512||lds!=SH||a->tiles!=a->m/64||a->desc[0].position%64))return 1;
        if(id==0 && (width!=256||lds!=17408))return 1;
    }
    B *ka=args+256*index_ka++;
    memcpy(ka,arg,n);
    __sync_synchronize();
    printf("submit %u %s groups=%u block=%u lds=%u\n",index_ka,name,groups,width,lds);
    if(stopping)return 1;
    uint64_t t=clock_ns();
    if(!t)return 1;
    kfd_mgpu_enqueue(0,kernels[id],ka,groups*width,width,lds);
    int64_t rc=kfd_mgpu_sync_all();
    uint64_t end=clock_ns();
    if(rc!=0){
        signal(SIGINT,SIG_IGN);signal(SIGTERM,SIG_IGN);signal(SIGHUP,SIG_IGN);
        fprintf(stderr,"WAIT FAILED case=%s kernel=%s rc=%lld pid=%ld. HOLD. No more submissions or teardown.\n",
            stage,name,(long long)rc,(long)getpid());
        fflush(NULL);
        for(;;)pause();
    }
    __sync_synchronize();
    if(!end||end<t)return 1;
    last_elapsed=end-t;
    printf("complete %u submit_wait_us=%.3f\n",index_ka,last_elapsed/1e3);
    return stopping!=0;
}
static int timings(void){
    uint64_t dt[2][10];
    for(U k=0;k<10;k++)for(U order=0;order<2;order++){
        U id=(k&1)^order;
        Args a=partial[id];
        if(a.m!=4096)return 1;
        if(id)a.tiles=a.m/64;
        if(dispatch(id?alt:ref,&a,sizeof(a),a.tiles*8,id?512:256,id?SH:17408))return 1;
        dt[id][k]=last_elapsed;
        if(guards(a.o,(size_t)a.m*2*Q*D*4)||guards(a.ml,(size_t)a.m*2*Q*8))return 1;
    }
    for(U i=0;i<10;i++)printf("pair %u CK64_us=%.3f S3_us=%.3f\n",i,dt[0][i]/1e3,dt[1][i]/1e3);
    return compare_partials();
}
static const struct {const char *label;U m,h;} cases[]={
    {"1",64,0},{"2",64,64},{"3a",128,256},{"3b",1600,320},
    {"3c",1601,384},{"3d",4096,448},{"4a",4096,142016},{"4b",4096,366016}
};
int main(int argc,char **argv){
    setbuf(stdout,NULL);
    if(argc!=3||strcmp(argv[1],"--hardware-case"))return 64;
    U i=0;
    for(;i<sizeof(cases)/sizeof(cases[0]);i++)if(!strcmp(argv[2],cases[i].label))break;
    if(i==sizeof(cases)/sizeof(cases[0]))return 64;
    stage=cases[i].label;
    if(getenv("PLASM_KPROF")){fputs("Unset PLASM_KPROF.\n",stderr);return 64;}
    struct sigaction sa={0};
    sa.sa_handler=request_stop;
    sigemptyset(&sa.sa_mask);
    if(sigaction(SIGTERM,&sa,NULL)||sigaction(SIGINT,&sa,NULL)||sigaction(SIGHUP,&sa,NULL)
       ||signal(SIGPIPE,SIG_IGN)==SIG_ERR)return 1;
    printf("pid=%ld case=%s M=%u h=%u\n",(long)getpid(),cases[i].label,cases[i].m,cases[i].h);
    if(kfd_mgpu_init(1)<0){fputs("init error\n",stderr);return 1;}
    int rc=1;
    kernels[0]=upload(ck_image,sizeof(ck_image));
    kernels[1]=upload(s3_image,sizeof(s3_image));
    kernels[2]=upload(merge_image,sizeof(merge_image));
    args=allocate(64*256);
    if(args && kernels[0]&&kernels[1]&&kernels[2]){
        memset(args,0,64*256);
        Runner r={allocate,dispatch};
        rc=s3_case(&r,cases[i].m,cases[i].h,2,42);
        if(!rc && i>=6)rc=timings();
    }
    kfd_mgpu_fini();
    if(stopping)return 1;
    puts(rc==2?"REVIEW: differences, stop":rc?"ERROR: stop":"OK");
    return rc;
}
