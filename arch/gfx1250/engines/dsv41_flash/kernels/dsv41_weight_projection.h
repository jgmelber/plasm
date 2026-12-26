// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "../dsv41_index_iqw.h"
// One workgroup computes four rows and four heads. Each WMMA operand
// has 4 logical rows x 4 K partitions. Use only the four diagonal
// blocks where both operands have the same K partition.
static inline __attribute__((always_inline))
void head_weights(const Dsv41IndexQW IQ_GLOBAL *rec,U tile,U rows,
                  IQ_LDS Pair (*partial)[256]){
    U tid=iq_tid(),wave=tid/32,lane=tid&31;
    U row=(tile/8)*4,head=(tile%8)*4;
    if(row>=rows)return;
    U local=(lane%16)/4,split=lane%4;
    U m=row+local<rows?row+local:rows-1;
    U h=head+local;
    U k0=wave*640+split*32+(lane/16)*16;
    auto x=rec->x+m*5120+k0;
    auto w=rec->w+h*5120+k0;
    Acc acc={};
    #pragma unroll
    for(U step=0;step<5;step++){
        auto a=reinterpret_cast<const BFFrag IQ_GLOBAL *>(x+step*128);
        auto b=reinterpret_cast<const BFFrag IQ_GLOBAL *>(w+step*128);
        acc=bf_matrix(*a,*b,acc);
    }
    Pair lo=(split&1)?Pair{acc[1],acc[5]}:Pair{acc[0],acc[4]};
    Pair hi=(split&1)?Pair{acc[3],acc[7]}:Pair{acc[2],acc[6]};
    partial[wave][lane]=(split&2)?hi:lo;
    iq_barrier();
    if(wave)return;
    Pair sum={};
    #pragma unroll
    for(U i=0;i<8;i++)sum+=partial[i][lane];
    #pragma unroll
    for(U j=0;j<2;j++){
        float v=sum[j];
        v+=peer<1>(v);
        v+=peer<2>(v);
        U r=row+(lane/16)*2+j;
        if(!split && r<rows)rec->out[r*32+h]=bf(v)*0x1p-6f;
    }
}
