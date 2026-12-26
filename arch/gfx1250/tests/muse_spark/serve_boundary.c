// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "serve_scheduler.h"

static U high,swahigh;
static void check(int slot,U start,U m){
    assert(start+m<=stride*16);
    for(U j=0;j<m;j++){
        assert(meta[j]==(((L)slot<<32)|(start+j)));
        if(j%8==0)assert((tiles[j/4]>>32)==start+j);
        U ix=(start+j)/16;
        U v=full[slot][ix],w=swa[slot][ix];
        assert(v<pages && w<pages);
        if(v>high)high=v;
        if(w>swahigh)swahigh=w;
    }
}
static U freep(L *x){return x[2]>>32;}
static int one(U id,U n,U gen,U b,U step){
    U key=id*17+1;
    for(U i=0;i<n+gen;i++){key=key*1664525u+1013904223u;tok[i]=key%202048;}
    int slot=sched_submit_req(sched,id,tok,n,gen,b);
    assert(slot>=0 && slot<maxreq);
    U *r=req[slot],m,pre=0,dec=0,small=0;
    L ev=tree[14];
    do{
        m=sched_build_batch(sched,batch);
        assert(m && r[2]==2 && r[11]==0);
        if(m<4096 && r[5]+m<n)small++;
        check(slot,r[5],m);
        int status=sched_step_complete(sched,slot,m,0);
        assert(status==2||status==3);
        pre++;
    }while(r[2]==2);
    assert(r[6]==n);
    for(U left=gen-1;left;){
        m=sched_build_batch(sched,batch);
        if(!m){
            printf("STALL id=%u n=%u gen=%u b=%u prefix=%u remaining=%u free=%u/%u\n",id,n,gen,b,r[6],left,freep(fp),freep(sp));
            return 1;
        }
        assert(m==b || (m==1 && r[6]+b>stride*16));check(slot,r[6],m);
        U take=step>left?left:step; if(take>m)take=m;
        left-=take;
        int status=sched_step_complete(sched,slot,take,!left);
        assert(status==(left?3:4));dec++;
    }
    sched_reap_finished(sched,slot);
    printf("%u n=%u out=%u pre=%u reduced=%u dec=%u high=%u/%u free=%u/%u evict=%lu\n",id,n,gen,pre,small,dec,high,swahigh,freep(fp),freep(sp),tree[14]-ev);
    return 0;
}
int main(void){
    setbuf(stdout,NULL);reset();
    assert(!one(1,1048576,16384,8,4));
    assert(!one(2,1048575,16385,8,4));
    assert(!one(3,214080,26571,8,4));
    assert(!one(4,42880,59903,8,4));
    assert(!one(5,999424,65536,8,4));
    assert(!one(6,142000,20000,8,4));
    return 0;
}
