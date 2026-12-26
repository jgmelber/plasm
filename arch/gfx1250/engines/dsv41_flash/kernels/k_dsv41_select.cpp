// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Stable byte-radix selection for 16-token Plasm pages with an 8192-way tree.
// Each task consumes a single ordered row. There is no inter-group wait.
#include "../dsv41_select.h"

using U = unsigned;
constexpr U THREADS=DSV41_SELECT_THREADS;
constexpr U WAVES=THREADS/32;
struct Local {
    U histogram[WAVES][256];
    U totals[WAVES];
    U prefix;
    U need;
};
#ifdef DSV41_TEST_CPU
#define GROUP
#define LDS
#define INLINE inline
static Local local;
static U workitem(), groupid(), shuffle(U, U);
static void sync_threads();
static void bump(U& v) {++v;}
#else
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
#endif

static INLINE U order(U x){
    if((x<<1)==0) x=0; // canonicalize signed zero for stable ties
    return x&0x80000000u ? ~x : x^0x80000000u;
}
static INLINE U bits(U x){return x&0x80000000u ? x^0x80000000u : ~x;}
static INLINE U least(U a,U b){return a<b?a:b;}

// Inclusive sum within each wave. All lanes participate in all exchanges.
// The two 16-bit counters in the last pass cannot carry across each other.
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
    // The H32 score wave emits the block maxima. Only the newest
    // reachable block is pinned, once, before the first tree level.
    if((a.flags & DSV41_SELECT_BLOCKS) && index==a.n-1) return order(0x7f800000u);
    return order(a.scores[index]);
}
static INLINE void emit(const Dsv41SelectTask &a,U pos,U src,U key,bool live){
    U id=~0u;
    if(live){
        if(a.flags & DSV41_SELECT_LIFT) id=8*a.ids[src/8]+(src&7);
        else id=a.ids?a.ids[src]:src;
    }
    if(a.ids_out) a.ids_out[pos]=id;
    if(a.values_out) a.values_out[pos]=live?bits(key):0xff800000u;
    if(a.flags & DSV41_SELECT_PHYSICAL){
        // The scheduler points mapped_out at this row's indptr entry.
        // Never put padding or -1 into attention's gathered KV stream.
        if(live){
            U shift=(a.flags & DSV41_SELECT_RATIO2)?3:4;
            U pid=a.pids[id>>shift];
            a.mapped_out[pos]=(pid<<shift)+(id&((1u<<shift)-1));
        }
    } else if(a.mapped_out){
        // Only the candidate root emits these. Padded loads address page
        // zero of this request, which is retained for every non-empty row.
        U group=0;
        if(a.n){
            U block=live?id:0;
            group=2*a.pids[block/2]+(block&1);
        }
        a.mapped_out[pos]=group;
    }
}

#ifdef DSV41_SELECT_WIDE
#define k_dsv41_select k_dsv41_select_wide
#endif
extern "C" GROUP void k_dsv41_select(const Dsv41SelectTask DSV41_GLOBAL *tasks,U shift,U mask){
#ifndef DSV41_TEST_CPU
    static LDS Local local;
#endif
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
    // Each thread owns 32 adjacent positions so that its placement is
    // determined by two prefix counts, independent of execution order.
    U row=32*tid;
    // Read groups of four from a 16-byte aligned, quad-padded input.
    // Clamp whole unused quads to the last valid quad before any load.
    // Keep the pin and validity checks out of the load instructions.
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
#ifndef DSV41_SELECT_WIDE
    #pragma unroll
    for(U w=0;w<8;w++)local.histogram[w][tid]=0;
    sync_threads();
    // The first four scores only estimate a magnitude. Move the
    // exponent window with the input to avoid a fixed-scale assumption.
    U pivot=0;
    #pragma unroll
    for(U t=0;t<4;t++){
        U m=a.scores[base+t]&0x7fffffffu;
        pivot=m>pivot?m:pivot;
    }
    pivot>>=18;
    U start=least(8064u,pivot>80?pivot-80:0u);
    // 8192 splits the ordered key space by sign. The negative
    // window mirrors the positive window.
    U positive=8192u+start,negative=8064u-start;
    // Preserve order on both sides of zero, saturating the tails
    // independently. A saturated bin triggers a full radix restart.
    #pragma unroll
    for(U i=0;i<32;i++){
        U hi=keys[i]>>18;
        U side=(keys[i]>>31)*128;
        U origin=side ? positive : negative;
        U bucket=side+least(127u,hi>origin?hi-origin:0u);
        if(row+i<count) bump(local.histogram[tid>>5][255-bucket]);
    }
    sync_threads();
    {
        U size=0;
        {
            #pragma unroll
            for(U w=0;w<WAVES;w++){
                size+=local.histogram[w][tid];
                // The reader is the sole owner of these bins after the
                // preceding barrier. Clear before the scan barrier.
                local.histogram[w][tid]=0;
            }
        }
        U initial_prior=before(local,size,tid);
        if(initial_prior<need && need<=initial_prior+size){
            U b=255-tid;
            local.prefix=((b>=128 ? positive : negative)+(b&127))<<18;
            // When the entire bucket is required, its lower bound is
            // sufficient. All exact ties at that bound must be kept.
            local.need=need==initial_prior+size?~0u:need-initial_prior;
        }
        sync_threads();
        prefix=local.prefix;
        need=local.need;
#ifndef DSV41_TEST_CPU
        // All waves observe the same unique winner after the barrier.
        need=__builtin_amdgcn_readfirstlane(need);
#endif
    }
    U bin=(prefix>>18)-((prefix>>31)?positive:negative);
#ifndef DSV41_TEST_CPU
    bin=__builtin_amdgcn_readfirstlane(bin);
#endif
    bool edge=bin==0 || bin==127;
    if(edge){prefix=0;need=a.k;} else prefix_mask=0xfffc0000u;
    // An interior bucket fixes bits 31..18. Next use bits 17..10,
    // 9..2, then 7..0. The six overlapping bits are already fixed.
    if(need!=~0u){
    #pragma clang loop unroll(disable)
    for(U pass=edge?0:1;pass<4;pass++){
        U bit=(edge || pass==3)?24-8*pass:18-8*pass;
#else
    #pragma clang loop unroll(disable)
    for(U pass=0;pass<4;pass++){
        U bit=24-8*pass;
        #pragma unroll
        for(U w=0;w<8;w++)local.histogram[2*w+tid/256][tid%256]=0;
        sync_threads();
#endif
        #pragma unroll
        for(U i=0;i<32;i++){
            U key=keys[i];
            if((key&prefix_mask)==prefix && row+i<count)
                bump(local.histogram[tid>>5][255-((key>>bit)&255)]);
        }
        sync_threads();
        U size=0;
#ifdef DSV41_SELECT_WIDE
        if(tid<256)
#endif
        {
            #pragma unroll
            for(U w=0;w<WAVES;w++){
                size+=local.histogram[w][tid];
#ifndef DSV41_SELECT_WIDE
                // Only this reader owns bin tid after the preceding barrier.
                // Finish the clears before the scan barrier.
                if(pass<3) local.histogram[w][tid]=0;
#endif
            }
        }
        U prior=before(local,size,tid);
        if(prior<need && need<=prior+size){
            local.prefix=prefix|((255-tid)<<bit);
#ifdef DSV41_SELECT_WIDE
            local.need=need-prior;
#else
            // If this whole bucket wins, accept all ties at its lower bound.
            local.need=need==prior+size?~0u:need-prior;
#endif
        }
        sync_threads();
        prefix=local.prefix;
        need=local.need;
#ifndef DSV41_SELECT_WIDE
#ifndef DSV41_TEST_CPU
        need=__builtin_amdgcn_readfirstlane(need);
#endif
        if(need==~0u) break;
#endif
        prefix_mask|=255u<<bit;
    }
#ifndef DSV41_SELECT_WIDE
    }
#endif
    U greater=0,equal=0;
    #pragma unroll
    for(U i=0;i<32;i++){
        greater|=U(keys[i]>prefix)<<i;
        equal|=U(keys[i]==prefix)<<i;
    }
    U counts=(U(__builtin_popcount(greater))<<16)+__builtin_popcount(equal);
    U prior=before(local,counts,tid);
    U seen=prior&65535u;
    U pos=dst+(prior>>16)+least(seen,need);
    // Keep exactly the earliest 'need' occurrences of the threshold.
    U keep=greater;
    for(U m=equal; m && seen<need; m&=m-1,seen++) keep|=m&-m;
    // Re-read winning words only. This avoids a variable register index
    // on the private keys array and keeps scratch use at zero.
    for(;keep;keep&=keep-1){
        U index=base+row+__builtin_ctz(keep);
        U key=a.values_out?get_key(a,index):0;
        emit(a,pos++,index,key,true);
    }
}
