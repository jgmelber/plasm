// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Guarded launch fixtures. By default this is a CPU binary with no runtime
// or device symbols. The optional device adapter requires a separate build.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
extern "C" {
#ifdef INDEX_DEVICE
int64_t kfd_mgpu_init(int);
void *kfd_mgpu_alloc_vram(int,uint64_t,uint32_t);
void kfd_mgpu_enqueue_sys(int,void*,void*,uint32_t,uint32_t,uint32_t);
int64_t kfd_mgpu_sync_all(void);
void kfd_mgpu_fini(void);
#endif
}

using U=uint32_t;
using B=uint8_t;
constexpr unsigned MB=1u<<20;
constexpr U EMPTY=~0u, NEG_INF=0xff800000u;
[[noreturn]] static void fail(const char* reason){
    std::fprintf(stderr,"INDEX FAILED %s\n",reason);
    std::exit(1);
}
static void check(bool ok,const char* reason){if(!ok)fail(reason);}
static inline U bits(float x){U u;std::memcpy(&u,&x,4);return u;}
static inline float value(U u){float x;std::memcpy(&x,&u,4);return x;}
static U ceil_div(U x,U d){return (x+d-1)/d;}
static inline U tile_shift(U n){U s=0;while((1u<<s)<n)s++;return s;}
static inline uint64_t addr(void* p){return reinterpret_cast<uintptr_t>(p);}

#ifdef INDEX_DEVICE
static void start_device(){
    check(kfd_mgpu_init(1)>=0,"init");
    if(std::atexit(kfd_mgpu_fini)!=0){
        kfd_mgpu_fini();
        fail("cleanup registration");
    }
}
#endif

struct Blob {
    std::vector<B> bytes;
    void *code=nullptr;
    U wg,lds;
    Blob(const char *path,U wd,U local,U args=16):wg(wd),lds(local){
        auto f=std::fopen(path,"rb");
        check(f && !std::fseek(f,0,SEEK_END),"blob read");
        long n=std::ftell(f);
        check(n>256 && n<4*MB && !(n&3),"blob size");
        std::rewind(f);
        bytes.resize(n);
        check(std::fread(bytes.data(),1,n,f)==size_t(n),"short blob");
        std::fclose(f);
        U kd[16];
        std::memcpy(kd,bytes.data(),64);
        check(kd[0]==lds && kd[1]==0 && kd[2]==args && kd[4]==256 && kd[5]==0 &&
              kd[13]==0x84 && (kd[14]&0xffff)==0x408,"kernel descriptor");
        check(kd[11]==(std::min(255u,ceil_div(n-256,128))<<4),"instruction prefetch");
        if(args==8)check((kd[12]&63)==3,"projection VGPR count");
        if(wg==32)check((kd[12]&63)==7,"score VGPR count");
    }
#ifdef INDEX_DEVICE
    void upload(){
        size_t size=(bytes.size()+8191)&~size_t(4095);
        code=kfd_mgpu_alloc_vram(0,size,0xf0000001u);
        check(code,"code allocation");
        std::memset(code,0,size);
        std::memcpy(code,bytes.data(),bytes.size());
    }
    void dispatch(void* args,U groups){
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kfd_mgpu_enqueue_sys(0,code,args,groups*wg,wg,lds);
        check(kfd_mgpu_sync_all()>=0,"sync");
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
#endif
};

struct Arena {
    static constexpr size_t size=32*MB;
    B* base;
    size_t cursor=0;
    std::vector<B*> guards;
    const size_t capacity;
    explicit Arena(B* p,size_t limit=size):base(p),capacity(limit){check(p,"arena");}
    void reset(){cursor=0;guards.clear();}
    template<class T> T* add(size_t n){
        size_t bytes=n*sizeof(T);
        size_t start=(cursor+127)&~size_t(63);
        check(start+bytes+64<capacity,"arena limit");
        B* p=base+start;
        std::memset(p-64,0xad,64);
        std::memset(p,0xff,bytes);
        std::memset(p+bytes,0xad,64);
        guards.push_back(p-64);
        guards.push_back(p+bytes);
        cursor=start+bytes+64;
        return reinterpret_cast<T*>(p);
    }
    void verify()const{
        for(auto p:guards) for(U j=0;j<64;j++)check(p[j]==0xad,"guard byte");
    }
};

