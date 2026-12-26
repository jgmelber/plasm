// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Guarded batch tests. Model H32 with known, tied scores and run the real
// selection kernel in the host workgroup simulator. No runtime is linked.
#include <cassert>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <cmath>
extern "C" {
#include "../../engines/dsv41_flash/dsv41_index_plan.h"
void select_cpu(const Dsv41SelectTask*,unsigned,unsigned,unsigned,unsigned);
}
using U=unsigned;

template<class T> struct Guard {
    U n;
    T* p;
    unsigned char* raw;
    explicit Guard(U count):n(count){
        size_t bytes=sizeof(T)*n;
        raw=static_cast<unsigned char*>(std::aligned_alloc(64,(bytes+191)&~size_t(63)));
        assert(raw);
        std::memset(raw,0xde,bytes+128);
        p=reinterpret_cast<T*>(raw+64);
    }
    ~Guard(){
        for(U i=0;i<64;i++){
            assert(raw[i]==0xde);
            assert(raw[64+n*sizeof(T)+i]==0xde);
        }
        std::free(raw);
    }
};
static U bits(float x){U u;std::memcpy(&u,&x,sizeof(u));return u;}
static float score(U phase,U row,U pos){
    U x=(pos+1)*0x9e3779b9u ^ ((row+9)*(phase+3)*0x1359563u);
    return float(int((x^(x>>13))%1997)-1000);
}
static std::vector<U> best(const std::vector<float>& f,U k){
    std::vector<U> a(f.size());
    std::iota(a.begin(),a.end(),0);
    k=std::min(k,U(f.size()));
    auto before=[&](U i,U j){return f[i]>f[j] || (f[i]==f[j]&&i<j);};
    std::partial_sort(a.begin(),a.begin()+k,a.end(),before);
    a.resize(k);
    std::sort(a.begin(),a.end());
    return a;
}
struct Input {U first,rows;};
static void test(const std::vector<Input>& cases,bool ratio2){
    std::mt19937 rng(591);
    U page_count=17,total=0;
    for(Input in:cases){page_count+=(in.first+in.rows+15)/16;total+=in.rows;}
    std::vector<U> pages(page_count);
    std::iota(pages.begin(),pages.end(),0);
    std::shuffle(pages.begin(),pages.end(),rng);
    std::vector<Dsv41IndexRun> runs;
    std::vector<U> ends,dest,origin,req;
    std::vector<int32_t> prefix{0};
    U off=0,ratio=ratio2?2:1,span=16/ratio;
    for(Input in:cases){
        U count=(in.first+in.rows+15)/16;
        runs.push_back({pages.data()+off,nullptr,count,in.first,in.rows,0,0,0});
        for(U j=0;j<in.rows;j++){
            U end=in.first+j+1;
            ends.push_back(end/ratio);
            req.push_back(runs.size()-1);
            prefix.push_back(prefix.back()+std::min(end/ratio,512u));
            if(end%ratio==0){
                origin.push_back(end-ratio);
                U x=end/ratio-1;
                dest.push_back(pages[off+x/span]*span+x%span);
            }
        }
        off+=count;
    }
    Guard<Dsv41IndexCandidates> candidates(total);
    std::vector<std::vector<U>> allowed(total);
    for(U phase=ratio2?0:1;phase<=(ratio2?0u:2u);phase++){
        Dsv41IndexSize z;
        assert(!dsv41_index_size(runs.data(),runs.size(),phase,&z));
        assert(z.rows==total && z.prefix==U(prefix.back()));
        Guard<Dsv41IndexTile> tiles(z.tiles);
        Guard<U> scratch(z.words),out(z.prefix);
        Guard<unsigned char> q(z.rows*2048),qs(z.rows*128),key(64),ks(4);
        Guard<float> weights(z.rows*32);
        Dsv41IndexBuffers buf={tiles.p,scratch.p,out.p,candidates.p,z,page_count,
                              q.p,qs.p,key.p,ks.p,weights.p,nullptr,0};
        alignas(64) Dsv41IndexPlan p;
        auto plan=[&](){return dsv41_index_plan(runs.data(),runs.size(),phase,&buf,&p);};
        for(auto f:{&Dsv41IndexSize::words,&Dsv41IndexSize::tiles,&Dsv41IndexSize::prefix,
                    &Dsv41IndexSize::candidates}){
            if(buf.capacity.*f){buf.capacity.*f-=1;assert(plan()<0);buf.capacity.*f+=1;}
        }
        U first=pages[0];pages[0]=page_count;assert(plan()<0);pages[0]=first;
        assert(!plan());
        assert(std::equal(prefix.begin(),prefix.end(),p.prefix_ptr));
        assert(std::equal(ends.begin(),ends.end(),p.ends));
        if(phase!=2){
            assert(z.appends==dest.size());
            assert(std::equal(dest.begin(),dest.end(),p.dest));
            assert(std::equal(origin.begin(),origin.end(),p.origin));
        }else assert(!z.appends);
        std::vector<U> seen(total);
        Guard<unsigned char> x(z.rows*1280),xs(z.rows*40),w(16),ws(4);
        Guard<uint16_t> ax(z.rows*5120),hw(16),latent(z.appends*512),wk(16),knorm(128);
        Guard<float> qr(z.rows*64),kr(z.appends*64);
        Dsv41IndexInputs in={x.p,xs.p,w.p,ws.p,qr.p,ax.p,hw.p,latent.p,wk.p,knorm.p,kr.p};
        Dsv41IndexProjections jobs;
        if(!z.scored)in.x=nullptr;
        if(!z.appends)in.wk=nullptr;
        if(z.scored){in.x=x.p+1;assert(dsv41_index_bind(&in,&buf,&p,&jobs)<0);in.x=x.p;}
        if(z.appends){in.wk=nullptr;assert(dsv41_index_bind(&in,&buf,&p,&jobs)<0);in.wk=wk.p;}
        assert(!dsv41_index_bind(&in,&buf,&p,&jobs));
        assert(jobs.query_arg==uintptr_t(jobs.queries)&&jobs.key_arg==uintptr_t(jobs.keys));
        U first_q=0,end_q=total;
        while(first_q<total&&ends[first_q]<=512)first_q++;
        while(end_q>first_q&&ends[end_q-1]<=512)end_q--;
        assert(jobs.query_groups==160*((end_q-first_q+15)/16));
        assert(jobs.key_groups==(z.appends+7)/8);
        for(U i=first_q,j=0;i<end_q;i+=16,j++){
            auto& qw=jobs.queries[j];
            auto& iq=qw.query;
            assert(iq.rows==std::min(end_q-i,16u)&&iq.x==x.p+i*1280&&iq.xs==xs.p+i*40);
            assert(iq.rot==qr.p+i*64&&iq.w==w.p&&iq.ws==ws.p);
            assert(iq.q==q.p+i*2048&&iq.qs==qs.p+i*128);
            assert(qw.out==weights.p+i*32&&qw.x==ax.p+i*5120&&qw.w==hw.p);
        }
        for(U j=0;j<jobs.key_groups;j++){
            auto& ik=jobs.keys[j];
            assert(ik.rows==std::min(8u,z.appends-8*j)&&ik.capacity==span*page_count);
            assert(ik.dest==p.dest+8*j&&ik.latent==latent.p+8*j*512&&ik.rot==kr.p+8*j*64);
            assert(ik.key==key.p&&ik.scale==ks.p&&ik.w==wk.p&&ik.norm==knorm.p);
        }
        for(U id=0;id<p.score_count;id++){
            auto& s=p.scores[id];
            U r=(s.q-uintptr_t(q.p))/2048;
            assert(s.rows>=1 && s.rows<=6 && r+s.rows<=total);
            assert(s.q_scale==uintptr_t(qs.p+r*128)&&s.weight==uintptr_t(weights.p+r*32));
            assert(s.row_ends==uintptr_t(p.ends+r)&&s.key==uintptr_t(key.p)&&s.key_scale==uintptr_t(ks.p));
            assert(s.row_stride==256*((s.n_blocks+7)/8));
            assert((s.n_blocks+7)/8<=p.score.tile_mask+1);
            auto tiles_ptr=reinterpret_cast<const U*>(s.tiles);
            auto blocks=reinterpret_cast<const U*>(s.blocks);
            for(U j=0;j<s.rows;j++){
                U m=r+j;
                assert(req[m]==req[r]&&ends[m]>512&&seen[m]++==0);
                bool sparse=phase==2&&ends[m]>16384;
                assert(bool(blocks)==sparse);
                if(sparse)assert(s.rows==1 && s.n_blocks==2048);
                else assert(s.n_blocks==(ends[r+s.rows-1]+7)/8);
                auto ptr=reinterpret_cast<U*>(s.scores+s.row_stride*j);
                auto mx=s.maxima?reinterpret_cast<U*>(s.maxima+s.maxima_stride*j):nullptr;
                for(U b=0;b<s.row_stride/32;b++){
                    float peak=-INFINITY;
                    U logical=sparse?blocks[b]:b;
                    if(b<s.n_blocks){
                        if(sparse)assert(logical==allowed[m][b]);
                        U physical=runs[req[m]].pids[logical*8/span]*(span/8)+logical%(span/8);
                        assert(tiles_ptr[b]==physical);
                    }
                    assert(tiles_ptr[b]<page_count*(span/8));
                    for(U k=0;k<8;k++){
                        U x=8*logical+k;
                        float v=x<ends[m]?score(phase,m,x):-INFINITY;
                        ptr[b*8+k]=bits(v);
                        peak=std::max(peak,v);
                    }
                    if(mx)mx[b]=bits(peak);
                }
            }
        }
        for(U l=0;l<3;l++){
            Dsv41SelectArgs a=p.select[l];
            assert(p.select_groups[l]==p.select_count[l]*(1+a.mask));
            select_cpu(a.tasks,a.shift,a.mask,p.select_groups[l],7+l);
        }
        U long_rows=0;
        for(U m=0;m<total;m++){
            U n=ends[m];
            assert(seen[m]==U(n>512));
            std::vector<float> f(n,-INFINITY);
            if(phase==2&&n>16384){
                for(U b:allowed[m])for(U i=b*8;i<std::min(n,b*8+8);i++)f[i]=score(phase,m,i);
            }else for(U i=0;i<n;i++)f[i]=score(phase,m,i);
            auto ids=best(f,512);
            for(U j=0;j<ids.size();j++){
                U x=ids[j];
                assert(out.p[prefix[m]+j]==runs[req[m]].pids[x/span]*span+x%span);
            }
            if(phase&&n>16384){
                if(phase==1){
                    std::vector<float> block((n+7)/8,-INFINITY);
                    for(U i=0;i<n;i++)block[i/8]=std::max(block[i/8],f[i]);
                    block.back()=INFINITY;
                    allowed[m]=best(block,2048);
                }
                auto& c=candidates.p[long_rows++];
                for(U b=0;b<2048;b++){
                    U logical=allowed[m][b];
                    assert(c.logical[b]==logical);
                    assert(c.physical[b]==runs[req[m]].pids[logical/2]*2+(logical&1));
                }
            }
        }
        assert(long_rows==z.candidates);
        std::printf("PASS phase=%u rows=%u scored=%u candidates=%u scratch=%u score_groups=%u select=%u,%u,%u\n",
                    phase,total,z.scored,z.candidates,4*z.words,p.score_groups,p.select_groups[0],
                    p.select_groups[1],p.select_groups[2]);
    }
}
int main(){
    setbuf(stdout,nullptr);
    test({{0,1}},true);
    test({{0,6},{501,6},{1009,7}},true);
    test({{1021,7},{16381,6},{32117,4}},true);
    test({{0,4},{508,12},{8190,6},{16381,6},{32765,3}},false);
    test({{1048575,1}},false);
    test({{1048574,2}},true);
    test({{37,96}},false);
    std::puts("INDEX_PLAN_OK");
}
