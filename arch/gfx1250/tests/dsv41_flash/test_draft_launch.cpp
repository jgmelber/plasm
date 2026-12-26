// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Exact dyadic fixtures. No runtime dependencies in the CPU build.
// The optional adapter uses one rank with locally pre-filled peers. No
// other queues or GPUs are needed to make progress on a receive.
#include "index_launch_util.h"
#include "../../engines/dsv41_flash/dsv41_draft_bind.h"
#include <string>
using H=unsigned short;
using Word=unsigned long long;
constexpr U V=32320, D=5120, rank_id=2;
static H bf(float v){return H(bits(v)>>16);}
static Word key(float z,U col){
    U u=bits(z==0?0.f:z);
    U score=(u>>31)?~u:u^0x80000000u;
    return (Word(score)<<32)|~col;
}
#ifndef INDEX_DEVICE
extern "C" void simulate_draft(U,const void*,U);
extern "C" void simulate_embed(const Dsv41Embed*);
extern "C" void simulate_markov(const Dsv41Markov*,const U*,U);
extern "C" void simulate_top(const Dsv41TopExchange*);
extern "C" void sim_base(const Dsv41Head*,const U*,U);
extern "C" void sim_base48(const Dsv41Head*,const U*,U);
extern "C" void sim_top(const Dsv41TopHead*,const U*,U);
extern "C" void sim_top48(const Dsv41TopHead*,const U*,U);
#endif
struct Fixture{
    enum Kernel {BASE,BASE48,TOP,TOP48,EMBED,MARKOV,EXCHANGE,TAP,NORM,KV,CONF,ADVANCE};
    std::vector<Blob> blobs;
    Arena &mem;
    Fixture(const char* dir,Arena& a):mem(a){
        struct Meta {const char *name;U lds,args;};
        for(auto m:std::vector<Meta>{{"head",8192,32},{"head48",24576,32},
            {"top_head",8192,32},{"top_head48",24576,32},{"embed",0,32},
            {"markov",2048,56},{"top_exchange",0,72},{"draft_tap",0,32},
            {"draft_norm",32,40},{"draft_kv",32,96},{"confidence",32,48},
            {"advance",64,112}}){
            auto name=std::string(dir)+"/k_dsv41_"+m.name+".bin";
            blobs.emplace_back(name.c_str(),256,m.lds,m.args);
        }
    }
    template<class A> void run(Kernel id,const A& args,U groups){
        auto *p=mem.add<A>(1);
        std::memcpy(p,&args,sizeof(args));
        check(sizeof(args)==blobs[id].bytes[8],"ABI mismatch");
#ifdef INDEX_DEVICE
        blobs[id].dispatch(p,groups);
#else
        const void *v=p;
        std::vector<U> grid(groups);
        std::iota(grid.rbegin(),grid.rend(),0);
        switch(id){
        case BASE:sim_base((const Dsv41Head*)v,grid.data(),groups);break;
        case BASE48:sim_base48((const Dsv41Head*)v,grid.data(),groups);break;
        case TOP:sim_top((const Dsv41TopHead*)v,grid.data(),groups);break;
        case TOP48:sim_top48((const Dsv41TopHead*)v,grid.data(),groups);break;
        case EMBED:simulate_embed((const Dsv41Embed*)v);break;
        case MARKOV:simulate_markov((const Dsv41Markov*)v,grid.data(),groups);break;
        case EXCHANGE:simulate_top((const Dsv41TopExchange*)v);break;
        default:simulate_draft(id-TAP,v,groups);break;
        }
#endif
        mem.verify();
    }

    void exchange(const Dsv41TopExchange& p,const std::vector<Word>& expected){
        // The last row always tests a remote tie. Every pending key is
        // nonzero before dispatch except this rank's own publication.
        for(U r=0;r<4;r++)for(U j=0;j<p.rows;j++){
            U off=(4*p.parity+r)*96+j;
            if(r==rank_id)check(p.peer[rank_id][off]==0,"not rearmed");
            else p.peer[rank_id][off]=(r==0 && j+1==p.rows)?
                ((expected[j] & 0xffffffff00000000ull)|~U(11)):key(-1024.f,r*V);
            check(p.top[j]==expected[j],"local argmax");
        }
        run(EXCHANGE,p,1);
        check(!*p.error,"exchange sticky error");
        for(U j=0;j<p.rows;j++){
            U got=p.out[p.column?j*6+p.column:j];
            check(got==(j+1==p.rows?11u:~U(expected[j])),"TP4 tie");
            check(!p.top[j],"local top not cleared");
            for(U r=0;r<4;r++){
                U off=(4*p.parity+r)*96+j;
                check(!p.peer[rank_id][off],"peer slot not cleared");
                if(r!=rank_id)check(p.peer[r][(4*p.parity+rank_id)*96+j]==expected[j],"peer payload");
            }
        }
    }

    static U feature(U col){return (col*73+5119)%D;}
    static float weight(U col){return float(int(col%31)-15)/8;}
    static float input(U m,U j){return float(int((m*83+j*7)%101)-50)/16;}
    static float prev(U id){return float(1+(id%11))/8;}
    static float delta(U col){return float(int(col%23)-11)/4;}
    static float base(U m,U col){return weight(col)*input(m,feature(col));}

    void test(){
        auto &a=mem;
        constexpr U batch=4,m=6*batch,k=5*batch;
        auto *w=a.add<H>(V*D),*x=a.add<H>(m*D);
        std::fill_n(w,V*D,0);
        for(U i=0;i<V;i++)w[i*D+feature(i)]=bf(weight(i));
        for(U i=0;i<m*D;i++)x[i]=bf(input(i/D,i%D));
        auto *e=a.add<H>(4*V*256),*wh=a.add<H>(V*256);
        std::fill_n(e,4*V*256,0);std::fill_n(wh,V*256,0);
        for(U i=0;i<4*V;i++)e[i*256]=bf(prev(i));
        for(U i=0;i<V;i++)wh[i*256]=bf(delta(i));
        auto *z=a.add<float>(k*V);
        auto *top=a.add<Word>(m);std::fill_n(top,m,0);
        auto *tgt=a.add<U>(m),*err=a.add<U>(1);*err=0;
        Dsv41TopExchange send{top,{},tgt,err,m,rank_id,0,0};
        for(auto &r:send.peer){r=a.add<Word>(768);std::fill_n(r,768,0);}
        for(U rows:{6u,m}){
            std::vector<Word> expected(rows);
            for(U i=0;i<rows;i++)for(U j=0;j<V;j++)
                expected[i]=std::max(expected[i],key(base(i,j),rank_id*V+j));
            run(rows==m?TOP48:TOP,Dsv41TopHead{x,w,top,rows,rank_id},2020);
            send.rows=rows;exchange(send,expected);send.parity^=1;
            std::printf("TOP rows=%u OK\n",rows);
        }
        U *ids=a.add<U>(m),*next=a.add<U>(m),*take=a.add<U>(batch);
        auto *runs=a.add<Dsv41DraftRun>(batch);
        auto *ptr=a.add<int>(m+1),*swa=a.add<int>(128*m);
        auto *dest=a.add<U>(m),*pos=a.add<U>(k);
        auto *pp=a.add<int>(k+1),*pi=a.add<int>(128*k);
        auto *ep=a.add<int>(k+1),*ei=a.add<int>(5*k);
        U count=0;
        ptr[0]=0;
        for(U b=0;b<batch;b++){
            U start=b?125:0;
            runs[b]={6*b,start,6,b==3?6u:0u};
            for(U j=0;j<6;j++){
                U row=6*b+j;
                ids[row]=j?tgt[row-1]:1;
                if(j==b+1)ids[row]^=1;
                U end=start+j+1;
                for(U i=end-std::min(128u,end);i<end;i++)swa[count++]=int(160*b+i);
                ptr[row+1]=int(count);
            }
        }
        check(!dsv41_advance_validate(runs,batch,m,ptr,swa,count,640,256),"metadata");
        run(ADVANCE,Dsv41Advance{runs,ids,tgt,ptr,swa,take,next,dest,pos,pp,pi,ep,ei,batch,m},batch);
        U total=0;
        for(U b=0;b<batch;b++){
            U n=b==3?6:b+1,end=runs[b].position+n,len=std::min(end,128u);
            check(take[b]==n && next[6*b]==tgt[6*b+n-1],"accepted prefix");
            for(U j=0;j<6;j++)check(dest[6*b+j]==(j<n?160*b+end-n+j:~0u),"destination");
            for(U j=0;j<5;j++){
                U q=5*b+j;
                check(pos[q]==end+j && pp[q]==int(total) && ep[q]==int(5*q),"row pointers");
                for(U l=0;l<len;l++)check(pi[total++]==int(b*160+end-len+l),"main keys");
                for(U l=0;l<5;l++)check(ei[5*q+l]==int(b*5+l),"noise keys");
            }
        }
        check(pp[k]==int(total) && ep[k]==int(k*5),"CSR end");
        auto *partial=a.add<float>(k*D);
        run(EMBED,Dsv41Embed{next,w,partial,k,rank_id|4},k);
        for(U i=0;i<k;i++){
            U local=(i%5?128799u:next[i/5*6])-V*rank_id;
            for(U j=0;j<D;j++)check(partial[i*D+j]==(local<V&&feature(local)==j?weight(local):0),"embed");
        }
        for(U rows:{5u,k}){
            run(rows==k?BASE48:BASE,Dsv41Head{x,w,z,rows,0},2020);
            for(U i=0;i<rows;i++)for(U j=0;j<V;j++)check(z[i*V+j]==base(i,j),"LM head");
            std::printf("BASE rows=%u OK\n",rows);
        }
        send.out=next;send.rows=batch;
        for(U step=0;step<5;step++){
            run(MARKOV,Dsv41Markov{next,e,wh,z,top,batch,step,rank_id,0},253);
            std::vector<Word> expected(batch);
            for(U b=0;b<batch;b++)for(U j=0;j<V;j++){
                U row=b*5+step;
                float score=base(row,j)+prev(next[b*6+step])*delta(j);
                check(z[row*V+j]==score,"Markov bias");
                expected[b]=std::max(expected[b],key(score,rank_id*V+j));
            }
            send.column=step+1;exchange(send,expected);send.parity^=1;
        }
        auto *cw=a.add<H>(D+256);
        std::fill_n(cw,D+256,0);
        cw[21]=bf(1);cw[D]=bf(-1);
        auto *conf=a.add<float>(k);
        run(CONF,Dsv41Confidence{x,e,cw,next,conf,batch,0},k);
        for(U i=0;i<k;i++)check(conf[i]==input(i,21)-prev(next[i+i/5]),"confidence");
        std::printf("DRAFT_CHAIN batch=%u bytes=%zu OK\n",batch,a.cursor);
    }
};

static void context(Fixture& f){
    auto &a=f.mem;
    a.reset();
    constexpr U m=6;
    auto *s=a.add<H>(m*4*D);
    auto *q=a.add<B>(m*3*D),*sc=a.add<B>(m*3*160);
    for(U t=0;t<3;t++){
        for(U r=0;r<m;r++)for(U l=0;l<4;l++)
            std::fill_n(s+(r*4+l)*D,D,bf(((t+r)&1?-1.f:1.f)*float(int(l)*2-2)));
        f.run(Fixture::TAP,Dsv41DraftTap{s,q,sc,m,t},10*m);
    }
    for(U i=0;i<m*3*D;i++)check(q[i]==(i/D%2?0xf8:0x78),"tap data");
    for(U i=0;i<m*3*160;i++)check(sc[i]==119,"tap scale");
    auto *w=a.add<H>(D);std::fill_n(w,D,bf(1));
    auto *src=a.add<float>(m*D);
    auto *x=a.add<B>(m*D),*xs=a.add<B>(m*160);
    for(U i=0;i<m*D;i++)src[i]=i%2?-2.f:2.f;
    f.run(Fixture::NORM,Dsv41DraftNorm{src,w,x,xs,m,1},m);
    for(U i=0;i<m*D;i++)check(src[i]==0 && x[i]==(i%2?0xf8:0x78),"norm data");
    for(U i=0;i<m*160;i++)check(xs[i]==119,"norm scale");
    auto *rot=a.add<float>(m*64);
    auto *dest=a.add<U>(m);
    for(U i=0;i<m*64;i++)rot[i]=float(i&1);
    std::fill_n(src,m*1536,1.f);
    for(U i=0;i<m;i++)dest[i]=i==5?~0u:5-i;
    Dsv41DraftKV kv{src,w,rot,dest,{},{},m,m,1,0};
    for(U j=0;j<3;j++){
        kv.kv[j]=a.add<B>(m*512);kv.ks[j]=a.add<B>(m*16);
        for(U r=0;r<m;r++)std::fill_n(src+(3*r+j)*512,512,(j+r)%2?-1.f:1.f);
    }
    f.run(Fixture::KV,kv,m*3);
    for(U i=0;i<m*1536;i++)check(!src[i],"clear KV");
    for(U j=0;j<3;j++)for(U r=0;r<m;r++){
        for(U i=0;i<512;i++){
            bool neg=bool((j+5-r)%2)^(i>=448&&!(i&1));
            check(kv.kv[j][r*512+i]==(!r?0xff:neg?0xf8:0x78),"KV data");
        }
        for(U i=0;i<16;i++)check(kv.ks[j][r*16+i]==(r?119:255),"KV scale");
    }
    std::puts("DRAFT_CONTEXT OK");
}
int main(int argc,char**argv){
    std::setbuf(stdout,nullptr);
    constexpr size_t capacity=432*MB;
#ifdef INDEX_DEVICE
    check(argc==3&&!std::strcmp(argv[2],"--device"),"requires directory and --device");
    start_device();
    Arena arena(static_cast<B*>(kfd_mgpu_alloc_vram(0,capacity,0xb0000001u)),capacity);
#else
    check(argc==2,"requires directory");
    Arena arena(static_cast<B*>(std::aligned_alloc(4096,capacity)),capacity);
#endif
    Fixture f(argv[1],arena);
#ifdef INDEX_DEVICE
    for(auto& b:f.blobs)b.upload();
#endif
    context(f);
    arena.reset();
    f.test();
#ifdef INDEX_DEVICE
    std::puts("DRAFT_DEVICE_OK");
#else
    std::free(arena.base);
    std::puts("DRAFT_DRY_OK");
#endif
}
