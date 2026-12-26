// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "matrix_cpu.h"
#ifdef TEST_IK
#include "../../engines/dsv41_flash/kernels/k_dsv41_index_key.cpp"
using Record=Dsv41IndexKey;
#elif defined(TEST_IQW)
#include "../../engines/dsv41_flash/kernels/k_dsv41_index_iqw.cpp"
using Record=Dsv41IndexQW;
#else
#include "../../engines/dsv41_flash/kernels/k_dsv41_index_q.cpp"
using Record=Dsv41IndexQuery;
#endif
static const Record *data;
static void thread(){
#ifdef TEST_IK
    k_dsv41_index_key(data);
#elif defined(TEST_IQW)
    k_dsv41_index_iqw(data);
#else
    k_dsv41_index_q(data);
#endif
    status[id]=done;
}
extern "C" void simulate(const Record *records,U start,U count){
    data=records;
    for(int i=0;i<256;i++){
        int exp=(i>>3)&15;
        float mag=std::ldexp(float((exp?8:0)+(i&7)),(exp?exp:1)-10);
        table[i]=i&128?-mag:mag;
    }
    for(U block=start;block<start+count;block++)group(block,8);
}
extern "C" void convert(const float* input,B* output,U n){
    for(U i=0;i<n;i++)output[i]=B(nibble(input[i]));
}
