// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pure OpenCL C device kernels for Navi 48 (gfx1201) -> .hsaco
// Compile: /opt/rocm/core-10.0/lib/llvm/bin/clang -x cl -target amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 -cl-std=CL2.0 kernels_gfx1201.cl -o kernels_gfx1201.hsaco

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef int   int32x2_t __attribute__((ext_vector_type(2)));
typedef float floatx8_t __attribute__((ext_vector_type(8)));

// Fast branchless v_perm_b32 unpack: 4 FP4 E2M1 nibbles -> 4 FP8 E4M3 bytes (bit-exact!)
static inline uint unpack4_fp4_to_fp8_perm(uint nib4) {
    const uint LUT_LO = 0x3C383000u; // 0.0, 0.5, 1.0, 1.5 in FP8 E4M3
    const uint LUT_HI = 0x4C484440u; // 2.0, 3.0, 4.0, 6.0 in FP8 E4M3
    uint s0 = (nib4       ) & 7u;
    uint s1 = (nib4 >>  4 ) & 7u;
    uint s2 = (nib4 >>  8 ) & 7u;
    uint s3 = (nib4 >> 12 ) & 7u;
    uint sel = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    uint mag = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
    uint sgn = ((nib4 & 0x0008u) << 4)
             | ((nib4 & 0x0080u) << 8)
             | ((nib4 & 0x0800u) << 12)
             | ((nib4 & 0x8000u) << 16);
    return mag | sgn;
}

static inline float fp4_to_f32(uint nb) {
    const float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nb & 15u];
}

// ============================================================================
// Kernel 1: FP4 (E2M1) -> FP8 (E4M3) WMMA (Wave32, 16x16x16, 4 waves/WG = 64 cols/WG)
// ============================================================================
__attribute__((amdgpu_flat_work_group_size(128, 128)))
__kernel void k_gemm_fp4_wmma_fp8(
    __global const uchar* restrict A_fp8,
    __global const uint*  restrict W_fp4,
    __global const half*  restrict S_w,
    __global float*       restrict C_out,
    int K, int N)
{
    int tid = (int)get_local_id(0);
    int lane = tid & 31;
    int wave = tid >> 5;
    int n_base = ((int)get_group_id(0) * 4 + wave) * 16;
    if (n_base >= N) return;

    int row_or_col = lane & 15;
    int k_half = lane >> 4;
    int n_col = n_base + row_or_col;

    __local uint smem_A[16][16]; // 16 rows x 64 bytes = 1 KB

    floatx8_t acc = (floatx8_t)(0.0f);
    int k_u32_stride = K >> 3;
    int k_grp_stride = K >> 4;

    __global const uint* w_row = W_fp4 + (ulong)n_col * k_u32_stride;
    __global const half* s_row = S_w   + (ulong)n_col * k_grp_stride;

    for (int k0 = 0; k0 < K; k0 += 64) {
        // Cooperative load of A[16, 64] (256 uints across 128 threads)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4;
            int c = idx & 15;
            smem_A[r][c] = ((__global const uint*)(A_fp8 + (ulong)r * K + k0))[c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_grp = (k0 >> 4) + ks;
            int a_u32_off = ks * 4 + k_half * 2;
            int32x2_t a_frag;
            a_frag.x = (int)smem_A[row_or_col][a_u32_off];
            a_frag.y = (int)smem_A[row_or_col][a_u32_off + 1];

            uint w_pack = w_row[k_grp * 2 + k_half];
            int32x2_t b_frag;
            b_frag.x = (int)unpack4_fp4_to_fp8_perm(w_pack & 0xFFFFu);
            b_frag.y = (int)unpack4_fp4_to_fp8_perm(w_pack >> 16);

            floatx8_t zero = (floatx8_t)(0.0f);
            floatx8_t sub = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag, b_frag, zero);

            float sc = (float)s_row[k_grp];
            acc = fma(sub, (floatx8_t)(sc), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int row_base = k_half * 8;
    C_out[(ulong)(row_base + 0) * N + n_col] = acc.s0;
    C_out[(ulong)(row_base + 1) * N + n_col] = acc.s1;
    C_out[(ulong)(row_base + 2) * N + n_col] = acc.s2;
    C_out[(ulong)(row_base + 3) * N + n_col] = acc.s3;
    C_out[(ulong)(row_base + 4) * N + n_col] = acc.s4;
    C_out[(ulong)(row_base + 5) * N + n_col] = acc.s5;
    C_out[(ulong)(row_base + 6) * N + n_col] = acc.s6;
    C_out[(ulong)(row_base + 7) * N + n_col] = acc.s7;
}

// ============================================================================
// Kernel 2: SIMT FP4 Baseline (M=8 and M=16)
// ============================================================================
__attribute__((amdgpu_flat_work_group_size(128, 128)))
__kernel void k_gemm_fp4_simt_m8(
    __global const float* restrict A_f32,
    __global const uint*  restrict W_fp4,
    __global const half*  restrict S_w,
    __global float*       restrict C_out,
    int K, int N)
{
    int n_col = (int)get_global_id(0);
    if (n_col >= N) return;

    float acc[8] = {0,0,0,0,0,0,0,0};
    __global const uint* w_row = W_fp4 + (ulong)n_col * (K >> 3);
    __global const half* s_row = S_w   + (ulong)n_col * (K >> 4);

    for (int kg = 0; kg < (K >> 4); ++kg) {
        float sc = (float)s_row[kg];
        uint w0 = w_row[kg * 2];
        uint w1 = w_row[kg * 2 + 1];
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i]     = fp4_to_f32(w0 >> (i * 4)) * sc;
            wv[i + 8] = fp4_to_f32(w1 >> (i * 4)) * sc;
        }
        int k_base = kg * 16;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            __global const float* a_ptr = A_f32 + (ulong)m * K + k_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[m] = fma(a_ptr[i], wv[i], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) C_out[(ulong)m * N + n_col] = acc[m];
}

__attribute__((amdgpu_flat_work_group_size(128, 128)))
__kernel void k_gemm_fp4_simt_m16(
    __global const float* restrict A_f32,
    __global const uint*  restrict W_fp4,
    __global const half*  restrict S_w,
    __global float*       restrict C_out,
    int K, int N)
{
    int n_col = (int)get_global_id(0);
    if (n_col >= N) return;

    float acc[16] = {0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0};
    __global const uint* w_row = W_fp4 + (ulong)n_col * (K >> 3);
    __global const half* s_row = S_w   + (ulong)n_col * (K >> 4);

    for (int kg = 0; kg < (K >> 4); ++kg) {
        float sc = (float)s_row[kg];
        uint w0 = w_row[kg * 2];
        uint w1 = w_row[kg * 2 + 1];
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i]     = fp4_to_f32(w0 >> (i * 4)) * sc;
            wv[i + 8] = fp4_to_f32(w1 >> (i * 4)) * sc;
        }
        int k_base = kg * 16;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            __global const float* a_ptr = A_f32 + (ulong)m * K + k_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[m] = fma(a_ptr[i], wv[i], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) C_out[(ulong)m * N + n_col] = acc[m];
}

// ============================================================================
// Kernel 3: Coherent Pinned Host Memory Ping-Pong (R9700 <-> 9995WX)
// ============================================================================
__attribute__((amdgpu_flat_work_group_size(128, 128)))
__kernel void k_pcie_pingpong(
    __global uint4* host_gpu2cpu,
    __global const uint4* host_cpu2gpu,
    __global volatile ulong* flag_gpu2cpu,
    __global volatile ulong* flag_cpu2gpu,
    int nvec_g2c, int nvec_c2g, int iters)
{
    int tid = (int)get_local_id(0);
    int bdim = (int)get_local_size(0);
    for (int it = 1; it <= iters; ++it) {
        for (int i = tid; i < nvec_g2c; i += bdim) {
            host_gpu2cpu[i] = (uint4)((uint)it, (uint)i, 0u, 0u);
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        if (tid == 0) {
            __scoped_atomic_store_n((__global ulong*)flag_gpu2cpu, (ulong)it, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            int spins = 0;
            while (__scoped_atomic_load_n((__global ulong*)flag_cpu2gpu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < (ulong)it) {
                __builtin_amdgcn_s_sleep(1);
                if (++spins > 50000000) break;
            }
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        uint sum = 0;
        for (int i = tid; i < nvec_c2g; i += bdim) {
            sum += host_cpu2gpu[i].x;
        }
        if (tid == 0 && sum == 0xFFFFFFFFu) *flag_gpu2cpu = 0;
    }
}
