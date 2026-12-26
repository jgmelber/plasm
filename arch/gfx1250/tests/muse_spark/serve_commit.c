// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "serve_scheduler.h"

extern U perform(U*,U*,U*,U*,U,U);
extern U queued,streamed[8],sv_cb_df_ctx_idx[8];
extern L sv_cb_df_ctx_meta[8];
static U stop_id;
extern U check_pf(U *,U *,U);
static U test(U n, U lim, U eos, U rate, U k,U cnt,U stream,U ignore,U slot){
    U *r=req[slot], *draft=r+20, preds[8],state[11]={0,1},conn[18]={0};
    conn[6]=stream;conn[8]=lim+1;conn[16]=ignore;
    r[3]=slot;r[4]=n;r[6]=n;
    __builtin_memcpy(r+16,&(U*){tok},8);
    for(U i=0;i<8;i++){draft[i]=i==eos?stop_id:17+i;tok[n+i]=777;preds[i]=100+i;}
    if(k>=cnt)k=cnt-1;
    if(!rate)for(U i=0;i<k;i++)preds[i]=draft[i+1];
    tok[n]=draft[0];
    U got=perform(r,conn,state,preds,rate,cnt);
    U take=k+1;
    if(lim<take)take=lim;
    if(!ignore && eos<=k && eos<take)take=eos;
    assert(state[1]==1+take);
    assert((got>>8)==(take==lim||(!ignore&&eos<=k&&eos<=take)));
    for(U j=0;j<take;j++){
        U want=j<k?draft[j+1]:preds[j];
        assert(tok[n+1+j]==want);
        if(stream)assert(streamed[j]==want);
    }
    for(U j=0;j<queued;j++){
        assert(sv_cb_df_ctx_idx[j]==9+j);
        assert(sv_cb_df_ctx_meta[j]==(((L)slot<<32)|(n+j)));
    }
    assert(queued==(got&255));
    assert((got&255)==take && state[3]==tok[n+take]);
    return got&255;
}
extern U radix_match_prefix(void *,U *,U,U *,U *,U *);
extern int sched_preempt_req(void *,U);
extern U writes,fail;
static U count,pages_checked,edges,failed,preempt;
static void inspect(U *verified,U seq,U *r){
    U p[8],q[8],leaf;
    assert(r[6]==seq);
    U n=radix_match_prefix(tree,verified,seq,p,q,&leaf);
    assert(n==seq/16);
    for(U i=n;i;i--){
        assert(leaf<524288);
        U *node=(U*)tree[0]+16*leaf;
        assert(node[3]==p[i-1] && node[4]==q[i-1] && node[7]<524288);
        assert(!memcmp((U*)tree[2]+node[7]*16,verified+(i-1)*16,64));
        leaf=node[2];pages_checked++;
    }
    assert(leaf==~0u);
}
static void scenario(U n,U take,U by_eos,U broken,U pre){
    U expected[96],st[11]={0,1},conn[18]={0},pred[8];
    U budget=(by_eos?20:1+take)+(pre?8:0);
    ++count;
    for(U j=0;j<90;j++)tok[j]=expected[j]=j<n?1000+count*96+j:777;
    U slot=sched_submit_req(sched,count,tok,n,budget,8);
    assert(slot<64 && sched_build_batch(sched,batch)==n);
    U *r=req[slot],*draft=r+20;
    assert(sched_step_complete(sched,slot,n,0)==3);
    inspect(expected,n,r);
    U retained=0;
    if(pre){
        // First full width step before an explicit preemption. Match the final prefill restart.
        assert(sched_build_batch(sched,batch)==8);
        conn[8]=budget;
        for(U i=0;i<8;i++){draft[i]=17+i;pred[i]=18+i;expected[n+i]=17+i;}
        tok[n]=17;
        U got=perform(r,conn,st,pred,0,8);
        assert(got==8 && st[1]==9);
        assert(sched_step_complete(sched,slot,8,0)==3);
        inspect(expected,n+8,r);
        assert(sched_preempt_req(sched,slot)==0 && r[6]==0 && r[2]==1);
        // This fixture covers decode and the scheduler boundary. The
        // replay fixture exercises the server's actual prefill handler.
        retained=r[8];
        assert(retained==0 || retained==8);
        U m=sched_build_batch(sched,batch);
        assert(m && r[5]+m==n+retained && r[4]==n);
        n+=retained;
        assert(sched_step_complete(sched,slot,m,0)==3);
        inspect(expected,n,r);
        assert(st[1]==9);
        if(retained)assert(tok[n]==st[3] && tok[n]==25);
        st[1]=1+retained;
        preempt++;
    }
    assert(sched_build_batch(sched,batch)==8);
    conn[8]=by_eos?20:1+retained+take;conn[6]=1;
    writes=0;fail=broken;
    for(U i=0;i<8;i++){
        draft[i]=17+retained+i;
        pred[i]=by_eos&&i+1==take?stop_id:18+retained+i;
    }
    if(by_eos&&take<8)draft[take]=stop_id;
    tok[n]=draft[0];
    for(U i=0;i<take;i++)expected[n+i]=draft[i];
    U got=perform(r,conn,st,pred,0,8);
    assert(got==256+take && st[1]==1+retained+take && st[2]==by_eos && writes==1);
    assert(queued==take && st[3]==pred[take-1]);
    for(U i=0;i<take;i++){
        assert(tok[n+1+i]==pred[i] && streamed[i]==pred[i]);
        assert(sv_cb_df_ctx_meta[i]==(((L)slot<<32)|(n+i)));
    }
    if(broken)failed++;
    U prev=r[6];
    assert(sched_step_complete(sched,slot,got&255,got>>8)==4);
    inspect(expected,prev+take,r);
    if((prev+take)%16==0)edges++;
    sched_reap_finished(sched,slot);
}
static void run_suite(void){
    count=pages_checked=edges=failed=preempt=0;
    reset();
    for(U n=24;n<=39;n++)for(U t=1;t<=8;t++)
    for(U eos=0;eos<2;eos++)for(U err=0;err<2;err++)
        scenario(n,t,eos,err,0);
    printf("PASS %u cases, %u exact page ends, %u EPIPE, %u radix page comparisons\n",count,edges,failed,pages_checked);
    for(U n=24;n<=39;n++)for(U t=1;t<=8;t++)
        scenario(n,t,1,0,1);
    printf("PASS %u forced preemptions and restarts, %u cumulative page comparisons.\n",preempt,pages_checked);
    for(U k=0;k<8;k++)for(U lim=1;lim<=9;lim++)for(U eos=1;eos<=8;eos++)
    for(U cnt=1;cnt<=8;cnt++)for(U stream=0;stream<=1;stream++)for(U ign=0;ign<=1;ign++)
        test(13,lim,eos,0,k,cnt,stream,ign,63);
    puts("PASS 18432 separate greedy cases");
}
int main(int argc, char **argv) {
    assert(argc == 2);
    setbuf(stdout,NULL);
    if (strcmp(argv[1], "cache") == 0) {
        // Defensive branch when the output budget was already exhausted.
        U state[11] = {0, 1, 0, 1234}, conn[18] = {0}, pred[8] = {0};
        conn[8] = 1;
        queued = 0;
        assert(perform(req[0], conn, state, pred, 0, 1) == 256);
        assert(state[1] == 1 && state[3] == 1234 && queued == 0);
        stop_id = 200001;
        run_suite();
        return 0;
    }
    for (U id=200000;id<=200009;id++)for(U ig=0;ig<2;ig++)for(U m=1;m<=2;m++){
        U st[11]={0},conn[18]={0};
        conn[8]=m;conn[16]=ig;
        U eos=(!ig&&(id==200001||id==200008));
        assert(check_pf(st,conn,id)==(eos||m==1) && st[2]==eos);
    }
    puts("PASS 40 first-token cases including neighboring tokens, ignore_eos and max_tokens=1");
    for(U id=200001;id<=200008;id+=7) {
        stop_id=id;
        printf("testing stop ID %u\n",id);
        if (id == 200008) run_suite();
        for(U ign=0;ign<2;ign++)for(U i=1;i<=8;i++){
            U conn[18]={0}, st[11]={0,1},pred[8],*r=req[63];
            conn[8]=10;conn[16]=ign;r[3]=63;r[4]=13;r[6]=13;
            __builtin_memcpy(r+16,&(U*){tok},8);
            for(U j=0;j<8;j++){
                r[20+j]=j==i?id:17+j;
                pred[j]=(j+1==i)?id:18+j;
            }
            tok[13]=17;
            U got=perform(r,conn,st,pred,0,8);
            assert(got==(ign?8:256+i));
            assert(st[2]==!ign && queued==(ign?8:i));
            assert(tok[13+i]==id);
        }
        puts("PASS stop and ignore IDs at outputs 1 through 8, including target bonus");
    }
    return 0;
}
