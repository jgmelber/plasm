// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once
#include "dsv41_index_ops.h"
using Key=unsigned long long;
// Finite inputs. Map -0 and +0 to the same key. An unsigned maximum then
// selects highest score, and lowest absolute token ID for tied scores.
static inline Key top_key(float z,U token){
    U u=__builtin_bit_cast(U,z);
    if(!(u<<1))u=0;
    U ordered=u^((u>>31)?0xffffffffu:0x80000000u);
    return (Key(ordered)<<32)|(~token);
}
static inline void top_update(Key IQ_GLOBAL *o,Key k){
#ifdef IQ_CPU
    if(*o<k)*o=k;
#else
#if defined(DS_GREEDY) && !defined(DS_SEED) && !defined(DSV41_HEAD_GUARD_OVERRIDE)
    // A live slot only increases until the separate exchange starts.
    // A stale value can cause an extra atomic max but cannot hide a winner.
    if(k<=__scoped_atomic_load_n(o,__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE))return;
#endif
    __scoped_atomic_fetch_max(o,k,__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
#endif
}
#ifdef IQ_CPU
static U top_ballot(bool valid);
#else
static inline U top_ballot(bool valid){
    return __builtin_amdgcn_ballot_w32(valid);
}
#endif
// Exactly one lane updates per active half-wave. The low 4 bits of
// the token ID must be the low 4 bits of the lane ID.
static inline void top_sixteen(float z,U token,U lane,Key IQ_GLOBAL *o){
    float peak=z;
    peak=max2(peak,peer<1>(peak));
    peak=max2(peak,peer<2>(peak));
    peak=max2(peak,peer<4>(peak));
    peak=max2(peak,peer<8>(peak));
    U mask=top_ballot(z==peak)>>(lane&16);
    if(mask && U(__builtin_ctz(mask))==(lane&15))top_update(o,top_key(z,token));
}
