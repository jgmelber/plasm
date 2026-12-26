// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Run the exact selection code on one CPU thread. Workitems yield at each
// barrier or lane shuffle. No runtime libraries or GPU headers are needed.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <ucontext.h>
#define DSV41_TEST_CPU
#include "../../engines/dsv41_flash/kernels/k_dsv41_select.cpp"

namespace {
ucontext_t scheduler,wi[THREADS];
alignas(64) unsigned char stacks[THREADS][32768];
U exchange[2][THREADS],phase,tid,group_id,tile_shift,tile_mask;
const Dsv41SelectTask *jobs;
enum Event {RUNNING,SHUFFLE,BARRIER,DONE} event;
void pause_at(Event e){
    assert(event==RUNNING || event==e);
    event=e;
    int rc=swapcontext(&wi[tid],&scheduler);
    assert(rc==0);
}
void execute(){
    k_dsv41_select(jobs,tile_shift,tile_mask);
    assert(event==RUNNING || event==DONE);
    event=DONE;
}
void start(U i){
    int rc=getcontext(&wi[i]);
    assert(rc==0);
    wi[i].uc_stack.ss_sp=stacks[i];
    wi[i].uc_stack.ss_size=sizeof(stacks[i]);
    wi[i].uc_link=&scheduler;
    makecontext(&wi[i],execute,0);
}
}
static U workitem(){return tid;}
static U groupid(){return group_id;}
static void sync_threads(){pause_at(BARRIER);}
static U shuffle(U x,U lane){
    U bank=phase&1;
    exchange[bank][tid]=x;
    pause_at(SHUFFLE);
    return exchange[bank][(tid&~31u)+lane];
}
extern "C" void select_cpu(const Dsv41SelectTask *tasks,U shift,U mask,U groups,U salt){
    jobs=tasks;
    tile_shift=shift;
    tile_mask=mask;
    for(group_id=0;group_id<groups;group_id++){
        memset(&local,0xa5,sizeof(local));
        for(U i=0;i<THREADS;i++) start(i);
        for(phase=0;phase<100;phase++){
            event=RUNNING;
            for(U i=0;i<THREADS;i++){
                tid=(i*(1+2*salt)+phase*(salt+1))&(THREADS-1);
                int rc=swapcontext(&scheduler,&wi[tid]);
                assert(rc==0);
            }
            if(event==DONE) break;
        }
        assert(event==DONE);
    }
}
