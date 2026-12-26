// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Fast router tail: one wave per token, consecutive experts per
// lane, wave max + ballot (lowest lane = lowest id on ties), wave scan, and the
// first pick of each 16-pick chunk writes its header. Used for the model pairs
// E384/top6 and E128/top3; dsv41_router.cpp keeps the generic phases 5/6b.
// One wave per row. Lanes own adjacent groups of experts so the earliest
// matching lane also owns the lowest winning id on a tie.
#ifdef RT_CPU
#include "dsv41_router_wave_cpu.h"
DEV uint32_t gather32(uint32_t v,uint32_t lane){return wave::exchange(1,v,lane);}
DEV uint32_t ballot32(bool b){return wave::exchange(2,b);}
#else
DEV uint32_t gather32(uint32_t v,uint32_t lane){
    return __builtin_amdgcn_ds_bpermute(lane*4,v);
}
DEV uint32_t ballot32(bool b){return __builtin_amdgcn_ballot_w32(b);}
#endif

template<int Mask>
DEV float across(float v,int lane){
    uint32_t u=__builtin_bit_cast(uint32_t,v);
#ifndef RT_CPU
    if constexpr(Mask<16)u=__builtin_amdgcn_mov_dpp(u,0x160+Mask,15,15,false);
    else
#endif
    u=gather32(u,lane^Mask);
    return __builtin_bit_cast(float,u);
}

// U rows per pass of a wave: the rows are independent, so their shuffle chains overlap.
// Same picks, same order. 4 x 8 waves = one 32-row tile per pass; the m16 build has <= 2 rows a wave.
// The m16 build (<= 16 rows, one tail) reads its scores from LDS after the tail's copy, one row per wave
// pass.
#if RT_MAX_M == 16
#define RT_CHOOSE_U 1
#define RT_CHOOSE_LDS 1
#else
#define RT_CHOOSE_U 4
#define RT_CHOOSE_LDS 0
#endif
// The scores come straight from part (global, written by the WMMA units, visible after the caller's
// acquire): 16-byte loads of the lane's N consecutive experts, all U rows issued before use. The picked weight is the raw score
// held by the winning lane (ds_bpermute), not a reload. Same values as the LDS version, bit for bit.
DEV void rt_ld4(const float* p, float* o) {
#ifdef RT_CPU
    __builtin_memcpy(o, p, 16);
#else
    typedef float f4 __attribute__((ext_vector_type(4)));
    const f4 v = *reinterpret_cast<const f4*>(p);
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
#endif
}
template<int N,int K>
DEV void choose(const Dsv41RouterArgs& a,RtRows R,int tid,RtShared& sh){
    static_assert(N%4==0,"16-byte score loads");
    int lane=tid&31,first=lane*N;
    // the lane's biases once: the stores to topk_ids / topk_w below kept the compiler from
    // hoisting these global loads, so each of a wave's rows paid a memory round trip
    float bias[N];
    #pragma unroll
    for(int i=0;i<N;i++)bias[i]=a.bias[first+i];
    for(int t0=tid/32;t0<R.n;t0+=8*RT_CHOOSE_U){
        float raw[RT_CHOOSE_U][N],scores[RT_CHOOSE_U][N];
#if RT_MAX_M == 16
        bool duplicate=false;
#endif
        int own_id[RT_CHOOSE_U];
        float own_weight[RT_CHOOSE_U],sum[RT_CHOOSE_U];
        #pragma unroll
        for(int u=0;u<RT_CHOOSE_U;u++){
            const int t=t0+8*u, tc=t<R.n?t:t0;          // rows past n: a copy of row t0, never written
#if RT_CHOOSE_LDS
            #pragma unroll
            for(int i=0;i<N;i++)raw[u][i]=sh.u.b.sc[tc][first+i];
#else
            const float* row=a.part+(long long)(R.m0+tc)*a.E+first;
            #pragma unroll
            for(int i=0;i<N;i+=4)rt_ld4(row+i,&raw[u][i]);
#endif
        }
        #pragma unroll
        for(int u=0;u<RT_CHOOSE_U;u++){
            #pragma unroll
            for(int i=0;i<N;i++)scores[u][i]=raw[u][i]+bias[i];
            own_id[u]=0;own_weight[u]=0.f;sum[u]=0.f;
        }
        #pragma clang loop unroll(disable)
        for(int k=0;k<K;k++){
            float v[RT_CHOOSE_U],best[RT_CHOOSE_U],rsel[RT_CHOOSE_U];
            int local[RT_CHOOSE_U];
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++){
                local[u]=0;v[u]=scores[u][0];rsel[u]=raw[u][0];
                #pragma unroll
                for(int i=1;i<N;i++){
                    if(scores[u][i]>v[u]){local[u]=i;v[u]=scores[u][i];rsel[u]=raw[u][i];}
                }
                best[u]=fmaxf(v[u],across<1>(v[u],lane));
            }
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++)best[u]=fmaxf(best[u],across<2>(best[u],lane));
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++)best[u]=fmaxf(best[u],across<4>(best[u],lane));
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++)best[u]=fmaxf(best[u],across<8>(best[u],lane));
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++)best[u]=fmaxf(best[u],across<16>(best[u],lane));
            #pragma unroll
            for(int u=0;u<RT_CHOOSE_U;u++){
                uint32_t mask=ballot32(v[u]==best[u]);
                // NaN scores: no lane matches; lane 0 keeps e inside [0, E) (the MoE indexes by it)
                const uint32_t src=mask?__builtin_ctz(mask):0u;
                int e=gather32(first+local[u],src);
                float w=__builtin_bit_cast(float,gather32(__builtin_bit_cast(uint32_t,rsel[u]),src));
                #pragma unroll
                for(int i=0;i<N;i++)if(first+i==e)scores[u][i]=-__builtin_inff();
                sum[u]+=w;
#if RT_MAX_M == 16
                duplicate |= k>lane && own_id[u]==e;
#endif
                if(k==lane){own_id[u]=e;own_weight[u]=w;}
            }
        }
        #pragma unroll
        for(int u=0;u<RT_CHOOSE_U;u++){
            const int t=t0+8*u;
            if(t<R.n&&lane<K){
                int p=t*K+lane;
                float w=(own_weight[u]/(sum[u]+1.e-20f))*a.route_scale;
                sh.u.b.ids[p]=own_id[u];
                sh.u.b.wt[p]=w;
                a.topk_ids[R.m0*K+p]=own_id[u];
                a.topk_w[R.m0*K+p]=w;
                lds_or(&sh.u.b.mask[own_id[u]][p>>5],1u<<(p&31));
#if RT_MAX_M == 16
                lds_or(&sh.u.b.ntask[own_id[u]>>5],1u<<(own_id[u]&31));
                if (duplicate) lds_or(&sh.u.b.toff[12],1u);
#endif
            }
        }
    }
}

// Model pairs: the scores from part (see choose). Caller cleared the pick masks.
DEV void rt_phase5_fast(const Dsv41RouterArgs& a,RtRows R,int tid,RtShared& sh){
    if(a.E==384)choose<12,6>(a,R,tid,sh);
    else choose<4,3>(a,R,tid,sh);
}

// Each lane owns 4 or 12 consecutive experts. Compute one subtotal
// per lane and an exclusive scan across all 32 lanes.
template<int N>
DEV void offsets(const Dsv41RouterArgs& a,int tid,RtShared& sh){
    if(tid>=32)return;
    uint32_t total=0,base[N];
    #pragma unroll
    for(int i=0;i<N;i++){
        base[i]=total;
        total+=sh.u.b.ntask[tid*N+i];
    }
    uint32_t sum=total;
    #pragma unroll
    for(int d=1;d<=16;d*=2){
        uint32_t prev=gather32(sum,(tid-d)&31);
        if(tid>=d)sum+=prev;
    }
    #pragma unroll
    for(int i=0;i<N;i++)sh.u.b.toff[tid*N+i]=base[i]+(sum-total);
    if(tid==31)*a.n_tasks=sum<=uint32_t(a.max_tasks)?sum:~0u;
}

DEV void rt_phase6b_fast(const Dsv41RouterArgs& a,int tid,RtShared& sh){
    if(a.E==384)offsets<12>(a,tid,sh);
    else offsets<4>(a,tid,sh);
}

// Each pick owns one slot. The first pick of a 16-pick chunk also
// writes the header and any padding. No serial search for the first id.
DEV void rt_phase7(const Dsv41RouterArgs& a,int tid,RtShared& sh){
    uint32_t total=sh.u.b.toff[a.E-1]+sh.u.b.ntask[a.E-1];
    if(total>uint32_t(a.max_tasks))return;
    for(int p=tid;p<a.M*a.top_k;p+=RT_THREADS){
        int e=sh.u.b.ids[p];
        uint32_t rank=0,c=0;
        #pragma unroll
        for(int w=0;w<RT_MASKW;w++){
            uint32_t mask=sh.u.b.mask[e][w];
            uint32_t count=popc(mask);
            c+=count;
            if(w<(p>>5))rank+=count;
        }
        rank+=popc(sh.u.b.mask[e][p>>5]&((1u<<(p&31))-1u));
        uint32_t at=sh.u.b.toff[e]+rank/16,slot=rank%16;
        Dsv41RouterTask *tk=a.tasks+at;
        uint32_t token=p/a.top_k;
        if(slot==0){
            uint32_t live=c-rank<16?c-rank:16;
            tk->expert_id=e;
            tk->n_toks=live;
            tk->slot_id=at;
            tk->flags=0;
            for(uint32_t i=live;i<16;i++){
                tk->tok_indices[i]=token;
                tk->tok_weights[i]=0.f;
                tk->pick_indices[i]=0;
            }
        }
        tk->tok_indices[slot]=token;
        tk->tok_weights[slot]=sh.u.b.wt[p];
        tk->pick_indices[slot]=p;
    }
}

#if RT_MAX_M == 16
static_assert(RT_MAX_PICKS <= RT_THREADS, "rt_live emits one pick per thread");
static_assert(RT_MAX_M <= 16, "rt_live requires one task per expert");
static_assert(RT_MAX_E == 384, "rt_live uses twelve live words and toff[12]");
// Each expert occurs at most once per token on the fast path. Repeated
// selections from degenerate scores take the full scan. No task ABI change.
template<int Words>
DEV void rt_live_emit(const Dsv41RouterArgs& a,int tid,RtShared& sh){
    if (tid >= a.M*a.top_k) return;
    int expert=sh.u.b.ids[tid];
    uint32_t total=0, offset=0;
    #pragma unroll
    for(int w=0;w<Words;w++){
        uint32_t live=sh.u.b.ntask[w];
        uint32_t before=w<(expert>>5)?~0u:w==(expert>>5)?(1u<<(expert&31))-1u:0u;
        total+=popc(live);
        offset+=popc(live&before);
    }
    if (!tid) *a.n_tasks=total<=uint32_t(a.max_tasks)?total:~0u;
    if(total>uint32_t(a.max_tasks))return;
    for(int p=tid;p<a.M*a.top_k;p+=RT_THREADS){
        int e=sh.u.b.ids[p];
        uint32_t rank=0,c=0;
        #pragma unroll
        for(int w=0;w<RT_MASKW;w++){
            uint32_t mask=sh.u.b.mask[e][w];
            uint32_t count=popc(mask);
            c+=count;
            if(w<(p>>5))rank+=count;
        }
        rank+=popc(sh.u.b.mask[e][p>>5]&((1u<<(p&31))-1u));
        uint32_t at=offset,slot=rank;
        Dsv41RouterTask *tk=a.tasks+at;
        uint32_t token=p/a.top_k;
        if(slot==0){
            uint32_t live=c-rank<16?c-rank:16;
            tk->expert_id=e;
            tk->n_toks=live;
            tk->slot_id=at;
            tk->flags=0;
            for(uint32_t i=live;i<16;i++){
                tk->tok_indices[i]=token;
                tk->tok_weights[i]=0.f;
                tk->pick_indices[i]=0;
            }
        }
        tk->tok_indices[slot]=token;
        tk->tok_weights[slot]=sh.u.b.wt[p];
        tk->pick_indices[slot]=p;
    }
}

DEV void rt_live(const Dsv41RouterArgs& a,int tid,RtShared& sh) {
    if(a.E==384) rt_live_emit<12>(a,tid,sh);
    else rt_live_emit<4>(a,tid,sh);
}
#endif
