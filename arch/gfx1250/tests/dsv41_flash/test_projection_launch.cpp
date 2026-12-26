// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Exact fixtures for the index projection kernels. The default executable
// links the host WMMA simulator. A separate adapter is for device testing.
#include "index_launch_util.h"
#include "../../engines/dsv41_flash/dsv41_index_iqw.h"
#include "../../engines/dsv41_flash/dsv41_index_key.h"
using H=uint16_t;
#ifndef INDEX_DEVICE
extern "C" void simulate_q(const Dsv41IndexQuery*,U,U);
extern "C" void simulate_iqw(const Dsv41IndexQW*,U,U);
extern "C" void simulate_key(const Dsv41IndexKey*,U,U);
#endif

template<class T> static T* upload(Arena& mem,const std::vector<T>& vals){
    T* p=mem.add<T>(vals.size());
    std::memcpy(p,vals.data(),vals.size()*sizeof(T));
    return p;
}
template<class T> static void compare(const char* plane,const T* got,const std::vector<T>& ref){
    for(size_t i=0;i<ref.size();i++){
        if(got[i]!=ref[i]){
            std::fprintf(stderr,"%s[%zu] = %g, expected %g\n",plane,i,double(got[i]),double(ref[i]));
            fail("wrong projection");
        }
    }
}

static H bf(float x){U u=bits(x);return H((u+0x7fff+((u>>16)&1))>>16);}
static float unpack(H x){return value(U(x)<<16);}
static float round_bf(float x){return unpack(bf(x));}
static B e2m1(float x){
    constexpr float v[8]={0,.5f,1,1.5f,2,3,4,6};
    float mag=std::abs(x);
    U pick=0;
    for(U i=1;i<8;i++){
        float d=std::abs(mag-v[i]),old=std::abs(mag-v[pick]);
        if(d<old||(d==old && !(i&1)))pick=i;
    }
    return B(pick|(std::signbit(x)?8:0));
}

static void encode(float* row,const float* rot,B* data,B* scales){
    for(U j=0;j<64;j+=2){
        float x=row[64+j],y=row[65+j];
        row[64+j]=round_bf(x*rot[j]-y*rot[j+1]);
        row[65+j]=round_bf(x*rot[j+1]+y*rot[j]);
    }
    for(U g=0;g<4;g++){
        float peak=6.f*0x1p-126f;
        for(U j=0;j<32;j++)peak=std::max(peak,std::abs(row[32*g+j]));
        int e=0;
        float f=std::frexp(peak*(1.f/6),&e);
        if(f==.5f)e--;
        scales[g]=B(127+e);
        for(U j=0;j<32;j+=2){
            B lo=e2m1(std::ldexp(row[32*g+j],-e)),hi=e2m1(std::ldexp(row[32*g+j+1],-e));
            data[16*g+j/2]=B(lo|(hi<<4));
        }
    }
}

// Use dyadic rotation pairs of unit length. Real angles and the compressed
// frequency ramp are covered by the independent Python CPU checks.
static std::vector<float> angles(U rows){
    std::vector<float> a(rows*64);
    for(U i=0;i<rows*32;i++){
        U q=(i+i/32)%4;
        a[2*i]=q==0?1:q==2?-1:0;
        a[2*i+1]=q==1?1:q==3?-1:0;
    }
    return a;
}

static float draw8(std::mt19937& rng,B& byte,B scale){
    constexpr B codes[]={48,56,60,64};
    constexpr float v[]={.5f,1.f,1.5f,2.f};
    U which=rng()&3,neg=rng()&1;
    byte=B(codes[which]|(neg<<7));
    return std::ldexp(neg?-v[which]:v[which],int(scale)-127);
}

static void queries(Blob& q,Blob& iqw,Arena& mem,U rows){
    mem.reset();
    std::mt19937 rng(456+rows);
    std::vector<B> x(rows*1280),xs(rows*40),w(4096*1280),ws(128*40);
    std::vector<float> xr(x.size()),wr(w.size());
    std::vector<H> ax(rows*5120),head(32*5120);
    auto rot=angles(rows);
    for(B& b:xs)b=B(126+rng()%3);
    for(B& b:ws)b=B(126+rng()%3);
    for(U i=0;i<x.size();i++)xr[i]=draw8(rng,x[i],xs[i/32]);
    for(U n=0;n<4096;n++)for(U k=0;k<1280;k++){
        U lane=(n%16)+(k/16%2)*16;
        U at=(((n/16)*10+k/128)*32+lane)*64+(k/32%4)*16+(k%16);
        wr[n*1280+k]=draw8(rng,w[at],ws[(n/32)*40+k/32]);
    }
    for(H& h:ax)h=bf(float(int(rng()%17)-8)/16);
    for(H& h:head)h=bf(float(int(rng()%17)-8)/64);
    std::vector<B> data(rows*2048),scales(rows*128);
    std::vector<float> weights(rows*32);
    for(U m=0;m<rows;m++)for(U h=0;h<32;h++){
        float raw[128]={};
        for(U j=0;j<128;j++){
            float acc=0;
            for(U k=0;k<1280;k++)acc+=xr[m*1280+k]*wr[(128*h+j)*1280+k];
            raw[j]=round_bf(acc);
        }
        U idx=m*32+h;
        encode(raw,&rot[m*64],&data[idx*64],&scales[idx*4]);
        float sum=0;
        for(U k=0;k<5120;k++)sum+=unpack(ax[m*5120+k])*unpack(head[h*5120+k]);
        weights[idx]=round_bf(sum)/64;
    }
    auto a=mem.add<Dsv41IndexQuery>(1);
    *a={upload(mem,x),upload(mem,xs),upload(mem,w),upload(mem,ws),upload(mem,rot),
        mem.add<B>(data.size()),mem.add<B>(scales.size()),rows,0};
    auto b=mem.add<Dsv41IndexQW>(1);
    *b={*a,upload(mem,ax),upload(mem,head),mem.add<float>(weights.size()),0};
    b->query.q=mem.add<B>(data.size());
    b->query.qs=mem.add<B>(scales.size());
#ifdef INDEX_DEVICE
    auto args=mem.add<uint64_t>(16);
    args[0]=addr(a);args[8]=addr(b);
    q.dispatch(args,128);
#else
    (void)q;(void)iqw;
    simulate_q(a,0,128);
#endif
    mem.verify();
    compare("query",a->q,data);compare("query scale",a->qs,scales);
#ifdef INDEX_DEVICE
    iqw.dispatch(args+8,160);
#else
    simulate_iqw(b,0,160);
#endif
    mem.verify();
    compare("combined query",b->query.q,data);compare("combined scale",b->query.qs,scales);
    compare("weights",b->out,weights);
    std::printf("PASS queries rows=%u arena=%zu\n",rows,mem.cursor);
}

static void keys(Blob& kernel,Arena& mem){
    mem.reset();
    // Distinct columns and signs exercise the 16 WMMA steps. Each
    // projected row has a power-of-two RMS, including after BF16 rounding.
    constexpr U n=13,cap=29;
    std::mt19937 rng(8441);
    std::vector<H> latent(n*512),w(128*512,0),norm(128);
    std::vector<U> dest(n);
    std::vector<B> data(cap*64,0xff),scale(cap*4,0xff);
    auto rot=angles(n);
    for(U i=0;i<n;i++){
        dest[i]=(i*17+4)%cap;
        for(U j=0;j<512;j++)latent[512*i+j]=bf(std::ldexp(rng()&1?-1.f:1.f,int(i%5)-2));
    }
    for(U i=0;i<128;i++){
        w[i*512+(i*71+17)%512]=bf(rng()&1?-1.f:1.f);
        norm[i]=bf(float(1+rng()%31)/16);
    }
    for(U m=0;m<n;m++){
        float row[128]={},ss=0;
        for(U j=0;j<128;j++){
            for(U k=0;k<512;k++)row[j]+=unpack(latent[m*512+k])*unpack(w[j*512+k]);
            ss+=row[j]*row[j];
        }
        for(U j=0;j<128;j++)row[j]=round_bf((row[j]/std::sqrt(ss/128+1e-20f))*unpack(norm[j]));
        encode(row,&rot[m*64],&data[64*dest[m]],&scale[4*dest[m]]);
    }
    auto a=mem.add<Dsv41IndexKey>(2);
    a[0]={upload(mem,latent),upload(mem,w),upload(mem,norm),upload(mem,rot),upload(mem,dest),
          mem.add<B>(data.size()),mem.add<B>(scale.size()),8,cap};
    a[1]=a[0];a[1].latent+=8*512;a[1].rot+=8*64;a[1].dest+=8;a[1].rows=n-8;
#ifdef INDEX_DEVICE
    auto args=mem.add<uint64_t>(1);args[0]=addr(a);
    kernel.dispatch(args,2);
#else
    (void)kernel;
    simulate_key(a,0,2);
#endif
    mem.verify();
    compare("key",a->key,data);compare("key scale",a->scale,scale);
    std::printf("PASS scattered keys rows=%u capacity=%u arena=%zu\n",n,cap,mem.cursor);
}

int main(int argc,char** argv){
#ifdef INDEX_DEVICE
    check(argc==5&&!std::strcmp(argv[4],"--device"),"requires q, iqw, key blobs and --device");
#else
    check(argc==4,"requires q, iqw and key blobs");
#endif
    Blob q(argv[1],256,16384,8),iqw(argv[2],256,16384,8),ik(argv[3],256,4096,8);
#ifdef INDEX_DEVICE
    start_device();
    q.upload();iqw.upload();ik.upload();
    Arena mem(static_cast<B*>(kfd_mgpu_alloc_vram(0,Arena::size,0xb0000001u)));
#else
    Arena mem(static_cast<B*>(std::aligned_alloc(4096,Arena::size)));
#endif
    for(U m:{1u,6u,12u,16u})queries(q,iqw,mem,m);
    keys(ik,mem);
#ifdef INDEX_DEVICE
    std::puts("PROJECTION_DEVICE_OK");
#else
    std::free(mem.base);
    std::puts("PROJECTION_DRY_OK");
#endif
}
