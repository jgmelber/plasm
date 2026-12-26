// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Check all commit cuts against a per-token reference. The same test can
// link the host reference or the CPU simulator for the actual kernel.
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../../engines/dsv41_flash/dsv41_compression.h"
typedef uint32_t U;
enum { ROWS=96, SLOTS=64, D=512, PHYSICAL=1024 };
static U pages[2][32],prefix[ROWS*512];
static float v[ROWS][D],g[ROWS][D],pv[SLOTS][D],pg[SLOTS][D],rot[512][64];
static uint16_t norm[D],latent[ROWS][D];
static uint8_t data[PHYSICAL][D],scales[PHYSICAL][16];
static Dsv41IndexPlan index_plan;
static Dsv41CompressionPlan p;
#ifdef CSA_SIM
extern void schedule(int);
#endif
static U cuts,plans;

static void prepare(const Dsv41IndexRun *r,U count,U phase){
    Dsv41IndexBuffers b={0};
    b.capacity.prefix=ROWS*512;
    b.prefix=prefix;
    b.pages=64;
    assert(!dsv41_index_plan(r,count,phase,&b,&index_plan));
}
static void one(U first,U rows,U prior_slot,U verify){
    Dsv41IndexRun r={pages[0],0,32,first,rows,0,0,0};
    U prior=first&1?prior_slot:DSV41_NO_TAIL;
    U writes=verify?(rows+1-(first&1))/2:((first+rows)&1);
    U slots=writes+(first&1);
    if((first&1) && prior>=slots)return;
    Dsv41TailState a={0,slots,prior,verify};
    prepare(&r,1,DSV41_INDEX_RATIO2);
    assert(!dsv41_compression_plan(&r,1,&index_plan,&a,slots,&p));
    assert(p.n_tails==writes && p.n_emit==(first+rows)/2-first/2);
    U used[SLOTS]={0};
    if(first&1)used[prior]=1;
    for(U i=0;i<p.n_tails;i++){
        U slot=p.tails[i].dst_slot,src=p.tails[i].src_idx;
        assert(slot<slots && !used[slot]++ && src<rows && !((first+src)&1));
        assert(p.after[src]==slot);
    }
    for(U i=0;i<p.n_emit;i++){
        Dsv41Csa2Emit e=p.emit[i];
        U pos=(first&~1u)+2*i;
        assert(e.cpos==pos && e.phys_row==pages[0][pos/16]*8+(pos%16)/2);
        assert(e.idx0==(pos<first?-1-(int)prior:(int)(pos-first)));
        assert(e.idx1==(int)(pos+1-first));
    }
    for(U n=0;n<=rows;n++){
        U got;
        int rc=dsv41_compression_accept(&p,0,n,&got);
        if(!verify && n && n!=rows){assert(rc<0);continue;}
        assert(!rc);
        if(!n)assert(got==prior);
        else if((first+n)&1){
            U matches=0;
            for(U i=0;i<p.n_tails;i++)matches+=p.tails[i].src_idx==n-1 && p.tails[i].dst_slot==got;
            assert(matches==1);
        }else assert(got==DSV41_NO_TAIL);
        cuts++;
    }
    U tmp;
    assert(dsv41_compression_accept(&p,0,rows+1,&tmp)<0);
    if(slots){a.count=slots-1;assert(dsv41_compression_plan(&r,1,&index_plan,&a,slots,&p)<0);}
    plans++;
}
static void batch(int order){
    Dsv41IndexRun r[2]={{pages[0],0,32,15,6,0,0,0},{pages[1],0,32,126,6,0,0,0}};
    Dsv41TailState state[2]={{0,4,2,1},{4,4,DSV41_NO_TAIL,1}};
    prepare(r,2,DSV41_INDEX_RATIO2);
    assert(!dsv41_compression_plan(r,2,&index_plan,state,8,&p));
    assert(p.n_emit==6 && p.n_tails==6);
    Dsv41Csa2CompressArgs a={0};
    for(U j=0;j<D;j++){
        norm[j]=0x3f80;
        for(U i=0;i<12;i++){v[i][j]=(float)(i+1);g[i][j]=0;}
        for(U i=0;i<8;i++){pv[i][j]=(float)(50+i);pg[i][j]=0;}
    }
    for(U i=0;i<512;i++)for(U j=0;j<32;j++)rot[i][j*2]=1.f;
    assert(dsv41_compression_bind(&p,pv[0],pv[0],&a)<0);
    assert(dsv41_compression_bind(&p,pv[0],pg[0],&a)==12);
    a.v_in=v;a.g_in=g;a.comp_norm_w=norm;a.rot=rot[0];
    a.latent_bf16=latent[0];a.comp_kv_ptr=data[0];a.comp_kv_sc_ptr=scales[0];
    // If the old slot gets reused, this nonuniform tail changes the first pair.
    v[1][7]=-73;
#ifdef CSA_SIM
    schedule(order);
#else
    (void)order;
#endif
    dsv41_e24a_csa2_compress_cpu(&a);
    for(U j=0;j<D;j++)assert(latent[0][j]==0x3f80 && pv[2][j]==52);
    for(U n=0;n<=6;n++)for(U i=0;i<2;i++){
        U slot;
        assert(!dsv41_compression_accept(&p,i,n,&slot));
        if(!((r[i].first_position+n) & 1u))assert(slot==DSV41_NO_TAIL);
        else if(!n)assert(slot==2);
        else{
            assert(slot/4==i);
            assert(!memcmp(pv[slot],v[i*6+n-1],D*sizeof(float)));
            assert(!memcmp(pg[slot],g[i*6+n-1],D*sizeof(float)));
        }
    }
    state[1].base=3;
    assert(dsv41_compression_plan(r,2,&index_plan,state,8,&p)<0);
    prepare(r,2,DSV41_INDEX_SOURCE);
    assert(!dsv41_compression_plan(r,2,&index_plan,NULL,0,&p));
    assert(p.n_emit==12 && !p.n_tails);
    for(U i=0;i<12;i++)assert(p.emit[i].idx0==(int)i && p.emit[i].phys_row==index_plan.dest[i]);
    assert(dsv41_compression_bind(&p,NULL,NULL,&a)==12);
    assert(!a.prev_v_in && !a.prev_v_out && !a.tail_table);
}
int main(void){
    for(U i=0;i<32;i++){pages[0][i]=63-i*2;pages[1][i]=2*i;}
    for(U n=1;n<=ROWS;n++){
        one(14,n,0,1);
        one(15,n,0,1);
        one(15,n,n/2,1);
        if(n>2)one(15,n,n/4,1);
        one(14,n,0,0);
        one(15,n,0,0);
    }
    batch(0);batch(1);
    printf("COMPRESSION_OK plans=%u accepted_cuts=%u\n",plans,cuts);
    return 0;
}
