// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "index_launch_util.h"
extern "C" {
#include "../../engines/dsv41_flash/dsv41_index.h"
#include "../../engines/dsv41_flash/dsv41_select.h"
#ifndef INDEX_DEVICE
void select_cpu(const Dsv41SelectTask*,unsigned,unsigned,unsigned,unsigned);
#endif
}

// Numbers are dyadic. The exact numerator of every score fits in 24 bits,
// so a different grouping of the sums does not affect these test cases.
static void draw(std::mt19937& rng,B* packed,B* scale,int16_t* four){
    static const int half[8]={0,1,2,3,4,6,8,12};
    for(U i=0;i<4;i++)scale[i]=126+rng()%3;
    for(U i=0;i<128;i+=2){
        B raw=B(rng());
        packed[i/2]=raw;
        for(U j=0;j<2;j++){
            U code=(raw>>(4*j))&15;
            int x=half[code&7]*(1<<(scale[i/32]-126));
            four[i+j]=(code&8)?-x:x;
        }
    }
}
static std::vector<U> top(const std::vector<U>& values,U k){
    std::vector<U> ids(values.size());
    std::iota(ids.begin(),ids.end(),0);
    auto better=[&](U i,U j){
        float a=value(values[i]),b=value(values[j]);
        return a>b || (a==b && i<j);
    };
    k=std::min(k,U(ids.size()));
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),better);
    ids.resize(k);
    std::sort(ids.begin(),ids.end());
    return ids;
}

struct Chosen {U* ids;U* mapped;U count;};
static Chosen select_row(Blob& kernel,Arena& mem,U* input,U n,U* pids,U ratio,
                         U* lift,bool blocks){
    const U k=blocks?2048:512;
    U flags=blocks?U(DSV41_SELECT_BLOCKS):lift?U(DSV41_SELECT_LIFT):0;
    std::vector<U> ref(input,input+n);
    for(U score:ref)check(std::isfinite(value(score)),"nonfinite live input");
    if(blocks && n)ref.back()=bits(INFINITY);
    auto wanted=top(ref,k);
    if(lift)for(auto& pos:wanted)pos=8*lift[pos>>3]+(pos&7);
    U *ids=lift;
    for(U level=0;level<4;level++){
        U tiles=std::max(1u,ceil_div(n,8192));
        U shift=tile_shift(tiles);
        bool root=tiles==1;
        U* out=mem.add<U>(k*tiles);
        U* values=root?nullptr:mem.add<U>(k*tiles);
        U* mapped=root?mem.add<U>(blocks?k:std::max(U(wanted.size()),1u)):nullptr;
        if(root && !blocks)flags|=DSV41_SELECT_PHYSICAL|(ratio==2?DSV41_SELECT_RATIO2:0);
        auto t=mem.add<Dsv41SelectTask>(1);
        *t={input,ids,values,out,mapped,root?pids:nullptr,n,k,flags,0};
        check(dsv41_select_valid(t),"invalid selection descriptor");
        if(root && !blocks){
            auto invalid=*t;
            invalid.n=8193;
            check(!dsv41_select_valid(&invalid),"multi-tile physical selection accepted");
        }
        for(U at=0;at<n;at++)check(std::isfinite(value(input[at])) ||
            (blocks && level && at+1==n && input[at]==bits(INFINITY)),"nonfinite stage input");
        auto args=mem.add<Dsv41SelectArgs>(1);
        *args={t,shift,(1u<<shift)-1};
#ifdef INDEX_DEVICE
        kernel.dispatch(args,1u<<shift);
#else
        (void)kernel;
        select_cpu(args->tasks,args->shift,args->mask,1u<<shift,33);
#endif
        mem.verify();
        if(root){
            U count=U(wanted.size());
            for(U i=0;i<k;i++){
                check(out[i]==(i<count?wanted[i]:EMPTY),"winner ID or tail");
                if(i<count){
                    U id=wanted[i],span=blocks?2:16/ratio;
                    check(mapped[i]==pids[id/span]*span+id%span,"mapped row");
                }else if(blocks && n)check(mapped[i]==pids[0]*2,"candidate tail");
            }
            return {out,mapped,count};
        }
        // Reject a wrong tile before its IDs can be translated by another
        // dispatch. No prior level may have internal padding.
        for(U t=0;t<tiles;t++){
            U first=t*8192, end=std::min(first+8192,n);
            std::vector<U> part(input+first,input+end);
            if((flags&DSV41_SELECT_BLOCKS) && end==n)part.back()=bits(INFINITY);
            auto expected=top(part,k);
            for(U i=0;i<k;i++){
                U at=t*k+i;
                if(i>=expected.size()){
                    check(out[at]==EMPTY && values[at]==NEG_INF,"tile tail");
                    continue;
                }
                U raw=first+expected[i];
                U id=(flags&DSV41_SELECT_LIFT)?8*ids[raw/8]+raw%8:ids?ids[raw]:raw;
                check(out[at]==id && value(values[at])==value(part[expected[i]]),"tile winner");
            }
        }
        n=(tiles-1)*k+std::min(k,n-(tiles-1)*8192);
        for(U i=0;i<n;i++){
            check(std::isfinite(value(values[i])) || (blocks && i+1==n && values[i]==bits(INFINITY)),"stage score");
            check(out[i]!=EMPTY && (!i || out[i]>out[i-1]),"stage order");
        }
        flags=0;input=values;ids=out;
    }
    fail("tree depth");
}

static unsigned run_case(Blob& score,Blob& sel,Arena& mem,U prefix,U rows,U ratio,bool reindex){
    mem.reset();
    std::mt19937 rng(65+prefix+ratio);
    U n=(prefix+rows)/ratio, pages=ceil_div(n*ratio,16), capacity=pages+9;
    U pool=capacity*(16/ratio);
    U* pids=mem.add<U>(capacity);
    std::iota(pids,pids+capacity,0);
    std::shuffle(pids,pids+capacity,rng);
    B* key=mem.add<B>(pool*64);
    B* ks=mem.add<B>(pool*4);
    std::memset(key,0,pool*64);
    std::memset(ks,127,pool*4);
    std::vector<int16_t> keys(128*n);
    for(U i=0;i<n;i++){
        U span=16/ratio;
        U phys=pids[i/span]*span+i%span;
        draw(rng,key+64*phys,ks+4*phys,&keys[i*128]);
    }
    Dsv41IndexView v={pids,pages,capacity,n,ratio};
    Dsv41IndexTile* tiles=mem.add<Dsv41IndexTile>(ceil_div(n,64));
    check(!dsv41_index_tiles(&v,0,ceil_div(n,64),tiles,nullptr),"map");
    U* ends=mem.add<U>(rows);
    for(U j=0;j<rows;j++)ends[j]=(prefix+j+1)/ratio;
    std::vector<Chosen> compact(rows);
    for(U pass=0;pass<1+U(reindex);pass++){
        U records=pass?rows:1;
        auto rec=mem.add<Dsv41ScoreRecord>(records);
        U width=64*ceil_div(pass?std::min(n,16384u):n,64);
        U* out=mem.add<U>(width*rows);
        U* mx=(!pass && ratio==1)?mem.add<U>(width*rows/8):nullptr;
        B* q=mem.add<B>(rows*2048);
        B* qs=mem.add<B>(rows*128);
        float* weights=mem.add<float>(rows*32);
        std::vector<U> expect(rows*width,NEG_INF);
        std::vector<U> lengths(rows);
        for(U j=0;j<rows;j++){
            U count=pass?compact[j].count:ceil_div(n,8);
            U* blocks=pass?compact[j].ids:nullptr;
            if(!j||pass){
                rec[j]={addr(q+j*2048),addr(qs+j*128),addr(weights+j*32),addr(key),addr(ks),
                  pass?addr(compact[j].mapped):addr(tiles),addr(out+j*width),addr(ends+j),addr(blocks),
                  pass?1:rows,width*4,count,width/2,addr(mx)};
            }
            std::vector<int16_t> query(32*128);
            for(U h=0;h<32;h++){
                draw(rng,q+j*2048+h*64,qs+j*128+h*4,&query[128*h]);
                weights[32*j+h]=(rng()&1?1.f:-1.f)/64;
            }
            U valid=pass?8*(count-1)+(ends[j]-1)%8+1:ends[j];
            lengths[j]=valid;
            for(U i=0;i<valid;i++){
                U logical=pass?blocks[i/8]*8+i%8:i;
                check(logical<ends[j],"causal position");
                int sum=0;
                for(U h=0;h<32;h++){
                    int dot=0;
                    for(U t=0;t<128;t++)dot+=int(query[h*128+t])*int(keys[logical*128+t]);
                    sum+=std::max(dot,0)*(weights[32*j+h]>0?1:-1);
                }
                expect[j*width+i]=bits(sum/1024.f);
            }
        }
        U shift=tile_shift(width/64);
        auto args=mem.add<Dsv41ScoreArgs>(1);
        *args={addr(rec),shift,(1u<<shift)-1};
#ifdef INDEX_DEVICE
        score.dispatch(args,records<<shift);
#else
        (void)score;
        // CPU dry path uses oracle scores. The disassembly interpreter
        // separately exercises the score instructions in check_h32_isa.py.
        std::copy(expect.begin(),expect.end(),out);
        if(mx)for(U i=0;i<rows*width/8;i++){
            float m=-INFINITY;
            for(U l=0;l<8;l++)m=std::max(m,value(out[8*i+l]));
            mx[i]=bits(m);
        }
#endif
        mem.verify();
        for(U j=0;j<rows;j++){
            U written=pass?64*ceil_div(compact[j].count,8):width;
            for(U i=0;i<written;i++){
                U at=j*width+i;
                check(value(out[at])==value(expect[at]),"score or mask");
            }
            if(mx){
                for(U i=0;i<width/8;i++){
                    float best=-INFINITY;
                    for(U k=0;k<8;k++)best=std::max(best,value(expect[j*width+8*i+k]));
                    check(value(mx[j*width/8+i])==best,"block maximum");
                }
            }
            select_row(sel,mem,out+j*width,lengths[j],pids,ratio,pass?compact[j].ids:nullptr,false);
            if(mx)compact[j]=select_row(sel,mem,mx+j*width/8,ceil_div(ends[j],8),pids,ratio,nullptr,true);
        }
    }
    std::printf("PASS prefix=%u rows=%u ratio=%u reindex=%d arena=%zu\n",prefix,rows,ratio,int(reindex),mem.cursor);
    return 1;
}

int main(int argc,char** argv){
#ifdef INDEX_DEVICE
    check(argc==4 && !std::strcmp(argv[3],"--device"),"requires two blobs and --device");
#else
    check(argc==3,"requires two blobs");
#endif
    Blob score(argv[1],32,0),sel(argv[2],256,8232);
#ifdef INDEX_DEVICE
    start_device();
    score.upload();sel.upload();
    Arena mem(static_cast<B*>(kfd_mgpu_alloc_vram(0,Arena::size,0xb0000001u)));
#else
    Arena mem(static_cast<B*>(std::aligned_alloc(4096,Arena::size)));
#endif
    run_case(score,sel,mem,0,6,2,false);
    run_case(score,sel,mem,509,6,1,true);
    run_case(score,sel,mem,1021,6,2,false);
    run_case(score,sel,mem,17002,2,1,true);
#ifdef INDEX_DEVICE
    std::puts("INDEX_DEVICE_OK");
#else
    std::free(mem.base);
    std::puts("INDEX_DRY_OK");
#endif
}
