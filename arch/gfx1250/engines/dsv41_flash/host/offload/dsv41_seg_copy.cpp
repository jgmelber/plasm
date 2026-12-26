// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 KV offload copy kernel (Plasm own source). ABI: dsv41_seg_copy.h.
// Built for gfx1250 (hipcc -> co2plasm) or, with SEG_CPU, as a host function that runs the workgroups
// one after another (CPU tests).
#include "dsv41_seg_copy.h"

#ifdef SEG_CPU
#include <string.h>
struct uint4 { uint32_t x, y, z, w; };
#define DEV static inline
#else
#include <hip/hip_runtime.h>
#define DEV static __device__ inline __attribute__((always_inline))
#endif

// copy segment s with nthr lanes; lane tid
DEV void seg_copy_one(const Dsv41Seg* sg, int tid, int nthr) {
    const uint64_t src = sg->src, dst = sg->dst;
    const uint32_t bytes = sg->bytes;
    if (((src | dst | bytes) & 15u) == 0) {
        const uint4* s = reinterpret_cast<const uint4*>(src);
        uint4* d = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = (uint32_t)tid; i < bytes / 16; i += (uint32_t)nthr) d[i] = s[i];
    } else if (((src | dst | bytes) & 3u) == 0) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d = reinterpret_cast<uint32_t*>(dst);
        for (uint32_t i = (uint32_t)tid; i < bytes / 4; i += (uint32_t)nthr) d[i] = s[i];
    } else {
        const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
        uint8_t* d = reinterpret_cast<uint8_t*>(dst);
        for (uint32_t i = (uint32_t)tid; i < bytes; i += (uint32_t)nthr) d[i] = s[i];
    }
}

#ifdef SEG_CPU
// CPU model: workgroups run in order; the last one publishes.
extern "C" void dsv41_seg_copy_cpu(const Dsv41SegCopyArgs* a) {
    const uint32_t wgs = a->n_segs ? a->n_segs : 1;
    for (uint32_t w = 0; w < wgs; ++w) {
        if (a->n_segs)
            for (int t = 0; t < 256; ++t) seg_copy_one(&a->segs[w], t, 256);
        const uint32_t old = (*a->counter)++;
        if (old == wgs - 1) { *a->counter = 0; *a->done = a->ticket; }
    }
}
#else
extern "C" __global__ void __launch_bounds__(256) k_dsv41_seg_copy(Dsv41SegCopyArgs a) {
    const uint32_t w = blockIdx.x, wgs = a.n_segs ? a.n_segs : 1;
    if (a.n_segs) seg_copy_one(&a.segs[w], (int)threadIdx.x, 256);   // no blockDim: no hidden kernargs
    // every lane's stores reach system scope before this workgroup counts itself done
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");          // system scope
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    if (threadIdx.x == 0) {
        const uint32_t old = __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
        if (old == wgs - 1) {
            __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.done, a.ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}
#endif
