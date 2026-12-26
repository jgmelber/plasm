// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "../../engines/dsv41_flash/dsv41_draft_bind.h"
#include <stdint.h>
#include <assert.h>
#include <stdio.h>

// Only the address calculations are exercised. No model weights needed.
static _Alignas(64) unsigned char bytes[96*15360+96*480];
static _Alignas(64) unsigned char main_x[96*5280];
static _Alignas(64) unsigned short h[128];
static _Alignas(64) float f[128];
static _Alignas(64) unsigned long long top[96],inbox[4][2*4*96];
static unsigned ids[8][96];
static int maps[16*675+2],ptr[97],keys[96*128];
static Dsv41DraftRun runs[16];
static Dsv41DraftDispatch o;

static unsigned prepare(unsigned n,unsigned m){
    unsigned a=0,c=0;
    for(unsigned i=0;i<n;i++){
        unsigned count=m/n+(i<m%n),start=(i*19)%231;
        runs[i]=(Dsv41DraftRun){a,start,count,i%2?count:0};
        for(unsigned j=0;j<count;j++){
            unsigned end=start+j+1;
            for(unsigned x=end>128?end-128:0;x<end;x++)
                keys[c++]=(int)(i*128+x%128);
            ptr[++a]=(int)c;
        }
    }
    assert(a==m);
    return c;
}

int main(void){
    Dsv41DraftWeights w={h,h,h,h,h,h,h};
    Dsv41DraftBuffers b={ids[0],{h,h,h},h,h,f,top,
        {inbox[0],inbox[1],inbox[2],inbox[3]},ids[1],ids[2],
        bytes,f,f,main_x,f,ids[3],{bytes,bytes+16,bytes+32},
        {bytes+64,bytes+80,bytes+96},runs,ptr,keys,ids[4],ids[5],ids[6],maps,f,f};
    unsigned passed=0;
    for(unsigned n=1;n<=16;n++)for(unsigned m=n;m<=6*n;m++){
        unsigned count=prepare(n,m);
        assert(!dsv41_advance_validate(runs,n,m,ptr,keys,count,2048,512));
        int key=keys[0];
        keys[0]=-1;
        assert(dsv41_advance_validate(runs,n,m,ptr,keys,count,2048,512)<0);
        keys[0]=key;
        assert(dsv41_advance_validate(runs,n,m,ptr,keys,count-1,2048,512)<0);
        runs[0].forced=runs[0].width+1;
        assert(dsv41_advance_validate(runs,n,m,ptr,keys,count,2048,512)<0);
        runs[0].forced=0;
        runs[0].position=0xffffffff;
        assert(dsv41_advance_validate(runs,n,m,ptr,keys,count,2048,512)<0);
        for(unsigned rank=0;rank<4;rank++)for(unsigned parity=0;parity<2;parity++){
            Dsv41DraftShape s={m,n,rank,parity,2048,0,rank&1,rank==0?(m>5*n?m:5*n):96};
            assert(!dsv41_draft_bind(&s,&w,&b,&o));
            assert(o.target_exchange.parity==parity&&o.target_exchange.out==b.top_ids);
            assert(o.target_head.rows==m&&o.target_head.rank==rank);
            assert(o.top_groups==2020*((m+47)/48));
            assert(o.base_groups==2020*((5*n+47)/48));
            assert(o.next_parity==parity&&o.advance.rows==m&&o.advance.batch==n);
            assert(o.advance.prefix_ptr==maps&&o.advance.extend_ptr==maps+5*n+1);
            assert(o.advance.prefix_ids==maps+10*n+2);
            assert(o.advance.extend_ids+25*n==maps+675*n+2);
            assert(o.draft_embed.rank_mode==rank+4&&o.draft_embed.rows==n*5);
            assert(o.norm.xs==main_x+s.max_m*5120&&o.norm.zero_src==(rank&1));
            assert(o.tap[2].xs==bytes+s.max_m*15360&&o.tap[2].tap==2);
            for(unsigned i=0;i<5;i++){
                assert(o.exchange[i].parity==(parity^((i+1)&1)));
                assert(o.exchange[i].column==i+1&&o.exchange[i].out==b.next);
                assert(o.markov[i].ids==b.next&&o.markov[i].step==i);
            }
            passed++;
        }
    }
    Dsv41DraftShape s={96,1,0,0,2048,1,0,96};
    assert(!dsv41_draft_bind(&s,&w,&b,&o)&&o.next_parity==1&&!o.base_groups);
    s.seed_only=0;
    assert(dsv41_draft_bind(&s,&w,&b,&o)<0);
    s.batch=16;s.max_m=95;
    assert(dsv41_draft_bind(&s,&w,&b,&o)<0);
    s.max_m=96;b.error=0;
    assert(dsv41_draft_bind(&s,&w,&b,&o)<0);
    b.error=ids[2];b.next=b.top_ids;
    assert(dsv41_draft_bind(&s,&w,&b,&o)<0);
    b.next=ids[5];b.peers[0]=b.peers[1];
    assert(dsv41_draft_bind(&s,&w,&b,&o)<0);
    printf("DRAFT_BIND_OK %u batch/rank/parity combinations\n",passed);
}
