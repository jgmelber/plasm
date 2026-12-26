// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// k_dsv41_indexer_topk: DSv4.1-Flash indexer top-k, a drop-in replacement for k_dsv41_select: same task
// records (Dsv41SelectTask), kargs (tasks, shift, mask), grid and block (256), byte-identical output. LDS
// 32808 B (was 8232). Two changes (MQA_INDEXER.md has the numbers):
//  1. Each wave's radix histogram is spread over C = 4 lane-indexed copies, interleaved [bin][copy]. On
//     gfx1250 an LDS atomic serializes on same-address lanes, and with several workgroups a CU the hot bins
//     of pass 0 cost microseconds; the bin sums read the C copies with one wide load.
//  2. Cooperative emit: the winners' tile positions go to an LDS list in output order, then all 256 threads
//     load ids / page ids and store, staged so the loads overlap (was: each thread walked its own winners
//     with dependent global loads).
#include "../dsv41_select.h"

using U = unsigned;
constexpr U THREADS=DSV41_SELECT_THREADS;
constexpr U WAVES=THREADS/32;
constexpr U C=4;             // histogram copies a wave (power of two, <= 32)
constexpr U KMAX=2048;
constexpr U EMIT_R=KMAX/THREADS;
static_assert(THREADS==256 && (C&(C-1))==0 && C<=32, "shape");
struct Local {
    union {
        U histogram[WAVES][256][C];
        U win[KMAX];          // tile positions of the winners, in output order
    };
    U totals[WAVES];
    U prefix;
    U need;
};
static_assert(sizeof(U)*WAVES*256*C>=sizeof(U)*KMAX, "win overlay");
#define GROUP __attribute__((amdgpu_kernel,amdgpu_flat_work_group_size(THREADS,THREADS)))
#define LDS __attribute__((address_space(3)))
#define INLINE inline __attribute__((always_inline))
static INLINE U workitem(){return __builtin_amdgcn_workitem_id_x();}
static INLINE U groupid(){return __builtin_amdgcn_workgroup_id_x();}
static INLINE U shuffle(U x,U lane){return __builtin_amdgcn_ds_bpermute(lane*4,x);}
static INLINE void sync_threads(){
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");
}
static INLINE void bump(LDS U &v){__atomic_fetch_add(&v,1u,__ATOMIC_RELAXED);}


static INLINE U order(U x){
    if((x<<1)==0) x=0; // canonicalize signed zero for stable ties
    return x&0x80000000u ? ~x : x^0x80000000u;
}
static INLINE U bits(U x){return x&0x80000000u ? x^0x80000000u : ~x;}
static INLINE U least(U a,U b){return a<b?a:b;}

// Exclusive prefix over the workgroup (inclusive within each wave, then wave totals).
static INLINE U before(LDS Local &sm,U value,U tid){
    U lane=tid&31, wave=tid>>5, sum=value;
    #pragma unroll
    for(U step=1;step<32;step*=2){
        U prior=shuffle(sum,(lane-step)&31);
        if(lane>=step) sum+=prior;
    }
    if(lane==31) sm.totals[wave]=sum;
    sync_threads();
    #pragma unroll
    for(U i=0;i<WAVES-1;i++) if(i<wave) sum+=sm.totals[i];
    return sum-value;
}

static INLINE U get_key(const Dsv41SelectTask &a,U index){
    if((a.flags & DSV41_SELECT_BLOCKS) && index==a.n-1) return order(0x7f800000u);
    return order(a.scores[index]);
}
// Same as k_dsv41_select's emit(); used by the short path only.
static INLINE void emit(const Dsv41SelectTask &a,U pos,U src,U key,bool live){
    U id=~0u;
    if(live){
        if(a.flags & DSV41_SELECT_LIFT) id=8*a.ids[src/8]+(src&7);
        else id=a.ids?a.ids[src]:src;
    }
    if(a.ids_out) a.ids_out[pos]=id;
    if(a.values_out) a.values_out[pos]=live?bits(key):0xff800000u;
    if(a.flags & DSV41_SELECT_PHYSICAL){
        if(live){
            U shift=(a.flags & DSV41_SELECT_RATIO2)?3:4;
            U pid=a.pids[id>>shift];
            a.mapped_out[pos]=(pid<<shift)+(id&((1u<<shift)-1));
        }
    } else if(a.mapped_out){
        U group=0;
        if(a.n){
            U block=live?id:0;
            group=2*a.pids[block/2]+(block&1);
        }
        a.mapped_out[pos]=group;
    }
}

extern "C" GROUP void k_dsv41_indexer_topk(const Dsv41SelectTask DSV41_GLOBAL *tasks,U shift,U mask){
    static LDS Local local;
    U tid=workitem(),group=groupid();
    const Dsv41SelectTask a=tasks[group>>shift];
    U base=(group&mask)*DSV41_SELECT_TILE;
    U n=a.n;
    if(base>=n && base) return;
    U count=least(n-base,DSV41_SELECT_TILE);
    U dst=(group&mask)*a.k;
    if(count<=a.k){
        for(U i=tid;i<a.k;i+=THREADS){
            bool live=i<count;
            U key=live && a.values_out?get_key(a,base+i):0;
            emit(a,dst+i,base+i,key,live);
        }
        return;
    }
    U row=32*tid, lane=tid&31, wave=tid>>5, copy=tid&(C-1);
    alignas(16) U keys[32];
    U last=(count-1)&~3u;
    #pragma unroll
    for(U i=0;i<32;i+=4){
        U at=base+least(row+i,last);
        __builtin_memcpy(&keys[i],__builtin_assume_aligned(a.scores+at,16),16);
    }
    U pinned=(a.flags & DSV41_SELECT_BLOCKS) ? n-1 : ~0u;
    #pragma unroll
    for(U i=0;i<32;i++){
        U key=order(keys[i]);
        if(base+row+i==pinned) key=order(0x7f800000u);
        keys[i]=row+i<count?key:0;
    }
    U prefix=0, prefix_mask=0, need=a.k;
    U npass=0;
    #pragma unroll
    for(U w=0;w<WAVES;w++)
        #pragma unroll
        for(U c=0;c<C;c++) local.histogram[w][tid][c]=0;
    sync_threads();
    // The first four scores only estimate a magnitude (see k_dsv41_select).
    U pivot=0;
    #pragma unroll
    for(U t=0;t<4;t++){
        U m=a.scores[base+t]&0x7fffffffu;
        pivot=m>pivot?m:pivot;
    }
    pivot>>=18;
    U start=least(8064u,pivot>80?pivot-80:0u);
    U positive=8192u+start,negative=8064u-start;
    #pragma unroll
    for(U i=0;i<32;i++){
        U hi=keys[i]>>18;
        U side=(keys[i]>>31)*128;
        U origin=side ? positive : negative;
        U bucket=side+least(127u,hi>origin?hi-origin:0u);
        if(row+i<count) bump(local.histogram[wave][255-bucket][copy]);
    }
    sync_threads();
    {
        U size=0;
        #pragma unroll
        for(U w=0;w<WAVES;w++)
            #pragma unroll
            for(U c=0;c<C;c++){
                size+=local.histogram[w][tid][c];
                local.histogram[w][tid][c]=0;   // sole owner of bin tid after the barrier
            }
        U initial_prior=before(local,size,tid);
        if(initial_prior<need && need<=initial_prior+size){
            U b=255-tid;
            local.prefix=((b>=128 ? positive : negative)+(b&127))<<18;
            local.need=need==initial_prior+size?~0u:need-initial_prior;
        }
        sync_threads();
        prefix=local.prefix;
        need=local.need;
        need=__builtin_amdgcn_readfirstlane(need);
    }
    U bin=(prefix>>18)-((prefix>>31)?positive:negative);
    bin=__builtin_amdgcn_readfirstlane(bin);
    bool edge=bin==0 || bin==127;
    if(edge){prefix=0;need=a.k;} else prefix_mask=0xfffc0000u;
    if(need!=~0u){
    #pragma clang loop unroll(disable)
    for(U pass=edge?0:1;pass<4;pass++){
        U bit=(edge || pass==3)?24-8*pass:18-8*pass;
        #pragma unroll
        for(U i=0;i<32;i++){
            U key=keys[i];
            if((key&prefix_mask)==prefix && row+i<count)
                bump(local.histogram[wave][255-((key>>bit)&255)][copy]);
        }
        sync_threads();
        U size=0;
        #pragma unroll
        for(U w=0;w<WAVES;w++)
            #pragma unroll
            for(U c=0;c<C;c++){
                size+=local.histogram[w][tid][c];
                if(pass<3) local.histogram[w][tid][c]=0;
            }
        U prior=before(local,size,tid);
        if(prior<need && need<=prior+size){
            local.prefix=prefix|((255-tid)<<bit);
            local.need=need==prior+size?~0u:need-prior;
        }
        sync_threads();
        prefix=local.prefix;
        need=local.need;
        npass++;
        need=__builtin_amdgcn_readfirstlane(need);
        if(need==~0u) break;
        prefix_mask|=255u<<bit;
    }
    }
    U greater=0,equal=0;
    #pragma unroll
    for(U i=0;i<32;i++){
        greater|=U(keys[i]>prefix)<<i;
        equal|=U(keys[i]==prefix)<<i;
    }
    U counts=(U(__builtin_popcount(greater))<<16)+__builtin_popcount(equal);
    U prior=before(local,counts,tid);
    U seen=prior&65535u;
    U pos=(prior>>16)+least(seen,need);
    // Keep exactly the earliest 'need' occurrences of the threshold.
    U keep=greater;
    for(U m=equal; m && seen<need; m&=m-1,seen++) keep|=m&-m;
    // The histograms are dead: every read of them precedes the barrier inside before().
    for(;keep;keep&=keep-1) local.win[pos++]=row+__builtin_ctz(keep);
    sync_threads();
    // Exactly k winners (count > k). Stage: positions -> keys / ids -> page ids -> stores.
    const U k=a.k;
    U src[EMIT_R], id[EMIT_R], key[EMIT_R], map[EMIT_R];
    #pragma unroll
    for(U r=0;r<EMIT_R;r++){
        U j=tid+THREADS*r;
        src[r]=j<k?base+local.win[j]:base;
    }
    const bool lift=a.flags & DSV41_SELECT_LIFT;
    #pragma unroll
    for(U r=0;r<EMIT_R;r++){
        U j=tid+THREADS*r;
        if(j<k){
            key[r]=a.values_out?get_key(a,src[r]):0;
            if(lift) id[r]=8*a.ids[src[r]/8]+(src[r]&7);
            else id[r]=a.ids?a.ids[src[r]]:src[r];
        }
    }
    if(a.flags & DSV41_SELECT_PHYSICAL){
        U sh=(a.flags & DSV41_SELECT_RATIO2)?3:4;
        #pragma unroll
        for(U r=0;r<EMIT_R;r++){
            U j=tid+THREADS*r;
            if(j<k) map[r]=(a.pids[id[r]>>sh]<<sh)+(id[r]&((1u<<sh)-1));
        }
    } else if(a.mapped_out){
        #pragma unroll
        for(U r=0;r<EMIT_R;r++){
            U j=tid+THREADS*r;
            if(j<k) map[r]=2*a.pids[id[r]/2]+(id[r]&1);
        }
    }
    #pragma unroll
    for(U r=0;r<EMIT_R;r++){
        U j=tid+THREADS*r;
        if(j<k){
            U o=dst+j;
            if(a.ids_out) a.ids_out[o]=id[r];
            if(a.values_out) a.values_out[o]=bits(key[r]);
            if(a.mapped_out) a.mapped_out[o]=map[r];
        }
    }
}
