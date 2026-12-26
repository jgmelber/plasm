// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_draft_ops.h"
// The stacked Wkv GEMM writes three 512-wide slices per accepted row.
// Only the main KV ring is persistent. Noise keys use a separate slab.
#ifndef DSV41_ROW_GUARD
#define DSV41_ROW_GUARD 96   /* rows guard; the _big build (big_build/) uses 4096 */
#endif
extern "C" IQ_ENTRY void k_dsv41_draft_kv(Dsv41DraftKV p){
    static IQ_LDS float scratch[8];
    U g=iq_group(),row=g/3,layer=g%3,tid=iq_tid();
    if(row>=p.rows || p.rows>DSV41_ROW_GUARD)return;
    U dest=p.dest[row];
    auto src=reinterpret_cast<Pair IQ_GLOBAL *>(p.input+g*512)+tid;
    // A rejected candidate must also clear its split-K accumulator.
    if(dest>=p.capacity){
        if(p.zero_src)*src=Pair{};
        return;
    }
    Pair v=*src;
    if(p.zero_src)*src=Pair{};
    float a=bf(v[0]),b=bf(v[1]);
    float ss=sum256(a*a+b*b,tid,scratch);
    float scale=inv_norm(ss*(1.f/512.f)+1.e-20f);
    BF2 w=reinterpret_cast<const BF2 IQ_GLOBAL *>(p.weight+layer*512)[tid];
    a=bf((a*scale)*cv(w[0]));b=bf((b*scale)*cv(w[1]));
    if(tid>=224){
        Pair r=reinterpret_cast<const Pair IQ_GLOBAL *>(p.rot+row*64)[tid-224];
        float x=bf(a*r[0]-b*r[1]);
        b=bf(a*r[1]+b*r[0]);a=x;
    }
    quant32(a,b,p.kv[layer]+512ull*dest,p.ks[layer]+16ull*dest,tid);
}
