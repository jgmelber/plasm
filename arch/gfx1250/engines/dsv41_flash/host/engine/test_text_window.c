// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* differential test of the text SWA window check. The hash version (dsv41_text.c check_window,
 * per-page union of masks) must accept and reject exactly like the reference scan over every earlier
 * reference (the original O(refs^2) code). Random runs over a small page pool force shared pages. */
#include <stdio.h>
#include <stdlib.h>
#include "text/dsv41_text.c"

typedef struct { U pid,read,write; } RefRef;
static int ref_window(const Dsv41TextRun *r,U start,U end,U cap,RefRef *a,U *num){
    U first=start<127?0:start-127;
    for(U p=first;p<end;){
        U page=p>>4;
        if(page<r->first_page || page-r->first_page>=r->n_swa)return -1;
        U pid=r->swa[page-r->first_page];
        if(pid>=cap || *num>=TX_REFS)return -1;
        U last=(page+1)*16;
        if(last>end)last=end;
        U active=((1u<<(last-p))-1)<<(p&15);
        U write=start<=p ? active : start>=last ? 0 : active & (0xffffu<<(start&15));
        for(U j=0;j<*num;j++)if(a[j].pid==pid && ((a[j].read&write) || (a[j].write&active)))return -1;
        a[(*num)++]=(RefRef){pid,active,write};
        p=last;
    }
    return 0;
}
static uint64_t st=88172645463325252ull;
static U rnd(U n){ st^=st<<13; st^=st>>7; st^=st<<17; return (U)(st%n); }
static RefRef refs[TX_REFS];
int main(void){
    U accepted=0,rejected=0,steps=0,runs_total=0;
    static U swa[64][80];
    for(U trial=0;trial<20000;trial++){
        const U pool=trial%3==0 ? 4000 : 24+rnd(200), nruns=1+rnd(trial%5==0 ? DSV41_MAX_RUNS : 40);
        tx_begin();
        U num_new=0,num_ref=0,step_ok=1,ref_ok=1;
        for(U j=0;j<nruns && step_ok && ref_ok;j++){
            U *pids=swa[j%64];
            const U start=rnd(1500),rows=1+rnd(j%7==0 ? 300 : 6),end=start+rows;
            const U first_page=(start<127?0:start-127)>>4,n_swa=(end+15)/16-first_page;
            if(n_swa>80)continue;
            for(U k=0;k<n_swa;k++)pids[k]=rnd(pool);
            const Dsv41TextRun r={0,0,rows,0,pids,first_page,n_swa,0,0,0};
            const int a=check_window(&r,start,end,4096,&num_new), b=ref_window(&r,start,end,4096,refs,&num_ref);
            if(!!a!=!!b || (!a && num_new!=num_ref)){
                printf("FAIL trial %u run %u: hash %d (%u refs), reference %d (%u refs)\n",trial,j,a,num_new,b,num_ref);
                return 1;
            }
            step_ok=!a; ref_ok=!b; runs_total++;
        }
        steps++;
        if(step_ok)accepted++; else rejected++;
    }
    if(accepted<1000 || rejected<1000){ printf("FAIL: too one-sided (%u accepted, %u rejected)\n",accepted,rejected); return 1; }
    /* tx_distinct vs the original pairwise scan (ids distinct, [slot_base, +4) disjoint) */
    static Dsv41TextState b[DSV41_MAX_RUNS];
    U d_ok=0,d_bad=0;
    for(U trial=0;trial<20000;trial++){
        const U n=1+rnd(trial%4==0 ? DSV41_MAX_RUNS : 24), spread=trial%3 ? 4*n+rnd(8*n) : 1u<<30;
        for(U j=0;j<n;j++){
            b[j].id=trial%5==0 ? rnd(4*n) : (uint64_t)rnd(1u<<30)<<20|j;
            b[j].slot_base=trial%2 ? 4*rnd(spread/4+1) : rnd(spread);
        }
        int ref=0;
        for(U j=0;j<n && !ref;j++)for(U k=0;k<j;k++){
            U base=b[k].slot_base;
            if(b[j].id==b[k].id || (base+4>b[j].slot_base && b[j].slot_base+4>base)){ref=-1;break;}
        }
        const int got=tx_distinct(b,n);
        if(!!got!=!!ref){ printf("FAIL distinct trial %u n %u: sort %d, pairwise %d\n",trial,n,got,ref); return 1; }
        if(ref)d_bad++; else d_ok++;
    }
    if(d_ok<1000 || d_bad<1000){ printf("FAIL: distinct too one-sided (%u ok, %u bad)\n",d_ok,d_bad); return 1; }
    printf("TEXT_DISTINCT_OK 20000 sets (%u ok, %u rejected)\n",d_ok,d_bad);
    printf("TEXT_WINDOW_OK %u steps (%u accepted, %u rejected), %u runs\n",steps,accepted,rejected,runs_total);
    return 0;
}
