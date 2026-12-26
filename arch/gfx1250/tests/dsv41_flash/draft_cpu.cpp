// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "matrix_cpu.h"
#include "../../engines/dsv41_flash/kernels/k_dsv41_advance.cpp"
#include "../../engines/dsv41_flash/kernels/k_dsv41_draft_tap.cpp"
#include "../../engines/dsv41_flash/kernels/k_dsv41_draft_norm.cpp"
#include "../../engines/dsv41_flash/kernels/k_dsv41_draft_kv.cpp"
#include "../../engines/dsv41_flash/kernels/k_dsv41_confidence.cpp"

static U code(float x){
    float v=std::fabs(x);
    U n=std::lower_bound(table,table+126,v)-table;
    if(n && (v-table[n-1]<table[n]-v ||
              (v-table[n-1]==table[n]-v && (n&1))))--n;
    return n|(std::signbit(x)?128u:0u);
}
static U pack_pair(float x,float y){return code(x)|(code(y)<<8);}
static U kind;
static const void *record;
static void thread(){
    switch(kind){
    case 0:k_dsv41_draft_tap(*static_cast<const Dsv41DraftTap *>(record));break;
    case 1:k_dsv41_draft_norm(*static_cast<const Dsv41DraftNorm *>(record));break;
    case 2:k_dsv41_draft_kv(*static_cast<const Dsv41DraftKV *>(record));break;
    case 3:k_dsv41_confidence(*static_cast<const Dsv41Confidence *>(record));break;
    case 4:k_dsv41_advance(*static_cast<const Dsv41Advance *>(record));break;
    default:assert(false);
    }
    status[id]=done;
}
extern "C" void simulate_draft(U k,const void *args,U count){
    for(int i=0;i<127;i++){
        int e=i>>3;
        table[i]=std::ldexp(float((e?8:0)+(i&7)),(e?e:1)-10);
    }
    kind=k;record=args;
    for(int g=int(count)-1;g>=0;--g){
        blockIdx.x=g;
        for(int l=0;l<256;l++)create(l);
        for(int j=0;j<50;j++){
            for(int l=255;l>=0;l--)resume(l);
            for(int l=1;l<256;l++)assert(status[l]==status[0]);
            if(status[0]==done)break;
            assert(status[0]==shuffling || status[0]==barrier);
        }
        assert(status[0]==done);
    }
}
