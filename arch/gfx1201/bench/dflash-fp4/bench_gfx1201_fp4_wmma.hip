// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// R9700 (Navi 48 / gfx1201) FP4 (E2M1) -> FP8 (E4M3) WMMA vs SIMT Benchmark
// + Coherent Pinned Host Memory Round-Trip Latency (R9700 <-> 9995WX)
//
// Benchmarks the exact RadixArk/Qwen4-35B-A3B-Dflash2 5-layer linear stack:
//   fc:      10240 -> 2048 (1x)
//   5 layers of:
//     qkv:     2048 -> 2560
//     o_proj:  2048 -> 2048
//     gate_up: 2048 -> 12288
//     down:    6144 -> 2048
//
// Compile: hipcc -O3 --offload-arch=gfx1201 bench_gfx1201_fp4_wmma.hip -o bench_gfx1201_fp4_wmma
// Run:     flock /tmp/navi48_gpu.lock ./bench_gfx1201_fp4_wmma

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using int32x2_t = int __attribute__((ext_vector_type(2)));
using floatx8_t = float __attribute__((ext_vector_type(8)));

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

// Exact E2M1 FP4 (4-bit) -> FP8 E4M3 (IEEE/OCP FP8: 1 sign, 4 exp bias=7, 3 mant)
// Nibble: bit3=s, bits2:1=e, bit0=m
//   0: +0.0 -> 0x00    8: -0.0 -> 0x80
//   1: +0.5 -> 0x30    9: -0.5 -> 0xB0
//   2: +1.0 -> 0x38   10: -1.0 -> 0xB8
//   3: +1.5 -> 0x3C   11: -1.5 -> 0xBC
//   4: +2.0 -> 0x40   12: -2.0 -> 0xC0
//   5: +3.0 -> 0x44   13: -3.0 -> 0xC4
//   6: +4.0 -> 0x48   14: -4.0 -> 0xC8
//   7: +6.0 -> 0x4C   15: -6.0 -> 0xCC
// Notice: the 8 positive magnitudes fit in 8 bytes (two uint32_t)!
// Bit 3 of each nibble is just the sign bit (shifted left by 4 -> 0x80)!
__device__ __forceinline__ uint32_t unpack4_fp4_to_fp8(uint32_t nib4) {
    // nib4 holds 4 nibbles in bits [3:0], [7:4], [11:8], [15:12]
    // Positive magnitude LUT in two 32-bit constants (0..3 in lut_lo, 4..7 in lut_hi):
    //   lut_lo = 0x3C383000u  (0x00, 0x30, 0x38, 0x3C)
    //   lut_hi = 0x4C484440u  (0x40, 0x44, 0x48, 0x4C)
    constexpr uint32_t LUT_LO = 0x3C383000u;
    constexpr uint32_t LUT_HI = 0x4C484440u;

    uint32_t out = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t nb = (nib4 >> (i * 4)) & 0xFu;
        uint32_t mag = nb & 7u;
        uint32_t sgn = (nb & 8u) << 4; // 0x00 or 0x80
        uint32_t fp8 = (((mag & 4u) ? LUT_HI : LUT_LO) >> ((mag & 3u) * 8)) & 0xFFu;
        out |= (fp8 | sgn) << (i * 8);
    }
    return out;
}

// Fast branchless v_perm_b32 unpack: decodes 4 nibbles into 4 FP8 E4M3 bytes!
// Each byte in sel is a 3-bit magnitude index (0..7) selecting from {LUT_LO, LUT_HI}
// in a single __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) instruction!
__device__ __forceinline__ uint32_t unpack4_fp4_to_fp8_perm(uint32_t nib4) {
    constexpr uint32_t LUT_LO = 0x3C383000u;
    constexpr uint32_t LUT_HI = 0x4C484440u;
    // Pack 4 x 3-bit magnitude indices into 4 bytes of sel:
    uint32_t s0 = (nib4       ) & 7u;
    uint32_t s1 = (nib4 >>  4 ) & 7u;
    uint32_t s2 = (nib4 >>  8 ) & 7u;
    uint32_t s3 = (nib4 >> 12 ) & 7u;
    uint32_t sel = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    uint32_t mag = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
    // Extract 4 sign bits (bits 3, 7, 11, 15) into byte MSBs (bits 7, 15, 23, 31):
    uint32_t sgn = ((nib4 & 0x0008u) << 4)
                 | ((nib4 & 0x0080u) << 8)
                 | ((nib4 & 0x0800u) << 12)
                 | ((nib4 & 0x8000u) << 16);
    return mag | sgn;
}

__device__ __forceinline__ float fp4_to_f32(uint32_t nb) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nb & 15u];
}

// ============================================================================
// Kernel 1: FP4 -> FP8 E4M3 WMMA (Wave32, 16x16x16, 4 waves/WG = 64 output cols/WG)
//   A_fp8: [16, K] row-major uint8 (if M=8, rows 8..15 are zero-padded)
//   W_fp4: [N, K/8] uint32 (each uint32 = 8 FP4 nibbles along K)
//   S_w:   [N, K/16] half (group size = 16, matching K-step of 16x16x16 WMMA!)
//   C_out: [16, N] float
// ============================================================================
__global__ __launch_bounds__(128)
void k_gemm_fp4_wmma_fp8(
    const uint8_t*  __restrict__ A_fp8,
    const uint32_t* __restrict__ W_fp4,
    const __half*   __restrict__ S_w,
    float*          __restrict__ C_out,
    int K, int N)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; // 0..3
    const int n_base = (blockIdx.x * 4 + wave) * 16;
    if (n_base >= N) return;

    const int row_or_col = lane & 15;
    const int k_half = lane >> 4; // 0 or 1 (each half = 8 K elements)
    const int n_col = n_base + row_or_col;

    // Shared memory caches A tile [16, 64] FP8 (1 KB) across all 4 waves!
    __shared__ uint32_t smem_A[16][16]; // 16 rows x 64 bytes = 16 x 16 uint32

    floatx8_t acc = {0,0,0,0,0,0,0,0};
    const int k_u32_stride = K >> 3;  // K / 8
    const int k_grp_stride = K >> 4;  // K / 16

    const uint32_t* w_row = W_fp4 + (size_t)n_col * k_u32_stride;
    const __half*   s_row = S_w   + (size_t)n_col * k_grp_stride;

    // Step K by 64 (4 WMMA steps per smem load)
    for (int k0 = 0; k0 < K; k0 += 64) {
        // Cooperative load of A[16, 64] = 256 uint32s by 128 threads (2 uint32s/thread)
        int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128; // 0..255
            int r = idx >> 4;        // 0..15
            int c = idx & 15;        // 0..15 (uint32 offset -> 64 bytes)
            smem_A[r][c] = ((const uint32_t*)(A_fp8 + (size_t)r * K + k0))[c];
        }
        __syncthreads();

        // 4 K-steps of 16
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_grp = (k0 >> 4) + ks;
            // Load A fragment from smem: row=row_or_col, k_offset = ks*16 + k_half*8
            int a_u32_off = ks * 4 + k_half * 2;
            int32x2_t a_frag;
            a_frag[0] = (int)smem_A[row_or_col][a_u32_off];
            a_frag[1] = (int)smem_A[row_or_col][a_u32_off + 1];

            // Load 8 FP4 weights (1 uint32) for B[n_col, k_grp*16 + k_half*8 .. +7]
            uint32_t w_pack = w_row[k_grp * 2 + k_half];
            int32x2_t b_frag;
            b_frag[0] = (int)unpack4_fp4_to_fp8_perm(w_pack & 0xFFFFu);
            b_frag[1] = (int)unpack4_fp4_to_fp8_perm(w_pack >> 16);

            floatx8_t zero = {0,0,0,0,0,0,0,0};
            floatx8_t sub = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag, b_frag, zero);

            // Group scale (per output col n_col, per K=16 group)
            float sc = __half2float(s_row[k_grp]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = fmaf(sub[r], sc, acc[r]);
        }
        __syncthreads();
    }

    // Store C_out[row, n_col]: in gfx12 Wave32 WMMA, lane l holds col = l&15, rows = (l>>4)*8 + 0..7
    int row_base = k_half * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        C_out[(size_t)(row_base + r) * N + n_col] = acc[r];
    }
}

// ============================================================================
// Kernel 2: SIMT FP4 Baseline (no WMMA, Wave32, 1 thread per output col, loops M)
// ============================================================================
template<int M_TILE>
__global__ __launch_bounds__(128)
void k_gemm_fp4_simt(
    const float*    __restrict__ A_f32, // [M_TILE, K]
    const uint32_t* __restrict__ W_fp4, // [N, K/8]
    const __half*   __restrict__ S_w,   // [N, K/16]
    float*          __restrict__ C_out, // [M_TILE, N]
    int K, int N)
{
    int n_col = blockIdx.x * blockDim.x + threadIdx.x;
    if (n_col >= N) return;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    const uint32_t* w_row = W_fp4 + (size_t)n_col * (K >> 3);
    const __half*   s_row = S_w   + (size_t)n_col * (K >> 4);

    for (int kg = 0; kg < (K >> 4); ++kg) {
        float sc = __half2float(s_row[kg]);
        uint32_t w0 = w_row[kg * 2];
        uint32_t w1 = w_row[kg * 2 + 1];
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i]     = fp4_to_f32(w0 >> (i * 4)) * sc;
            wv[i + 8] = fp4_to_f32(w1 >> (i * 4)) * sc;
        }
        int k_base = kg * 16;
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const float* a_ptr = A_f32 + (size_t)m * K + k_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[m] = fmaf(a_ptr[i], wv[i], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        C_out[(size_t)m * N + n_col] = acc[m];
    }
}

// ============================================================================
// Kernel 3: Coherent Pinned Host Memory Ping-Pong (GPU <-> 9995WX CPU)
// ============================================================================
__global__ void k_pcie_pingpong(
    uint8_t* __restrict__ host_gpu2cpu,
    const uint8_t* __restrict__ host_cpu2gpu,
    volatile uint64_t* __restrict__ flag_gpu2cpu,
    volatile uint64_t* __restrict__ flag_cpu2gpu,
    int bytes_g2c, int bytes_c2g, int iters)
{
    int tid = threadIdx.x;
    for (int it = 1; it <= iters; ++it) {
        // Write payload GPU -> CPU (striped 128-bit stores)
        uint4* dst = (uint4*)host_gpu2cpu;
        int nvec = bytes_g2c / 16;
        for (int i = tid; i < nvec; i += blockDim.x) {
            dst[i] = make_uint4(it, i, 0, 0);
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            *flag_gpu2cpu = (uint64_t)it;
            while (*flag_cpu2gpu < (uint64_t)it) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        // Touch incoming CPU -> GPU payload
        const uint4* src = (const uint4*)host_cpu2gpu;
        int nvec_in = bytes_c2g / 16;
        uint32_t sum = 0;
        for (int i = tid; i < nvec_in; i += blockDim.x) {
            sum += src[i].x;
        }
        if (tid == 0 && sum == 0xFFFFFFFFu) *flag_gpu2cpu = 0; // prevent DCE
    }
}

struct LayerSpec { const char* name; int K, N; };
static const LayerSpec DFLASH2_STACK[] = {
    {"fc",       10240, 2048},
    {"L0.qkv",    2048, 2560}, {"L0.o", 2048, 2048}, {"L0.gate_up", 2048, 12288}, {"L0.down", 6144, 2048},
    {"L1.qkv",    2048, 2560}, {"L1.o", 2048, 2048}, {"L1.gate_up", 2048, 12288}, {"L1.down", 6144, 2048},
    {"L2.qkv",    2048, 2560}, {"L2.o", 2048, 2048}, {"L2.gate_up", 2048, 12288}, {"L2.down", 6144, 2048},
    {"L3.qkv",    2048, 2560}, {"L3.o", 2048, 2048}, {"L3.gate_up", 2048, 12288}, {"L3.down", 6144, 2048},
    {"L4.qkv",    2048, 2560}, {"L4.o", 2048, 2048}, {"L4.gate_up", 2048, 12288}, {"L4.down", 6144, 2048},
};
static constexpr int NUM_LAYERS = sizeof(DFLASH2_STACK) / sizeof(DFLASH2_STACK[0]);

static uint8_t f32_to_fp8_e4m3_simple(float x) {
    // Only used for exact small values in verification test (0.5, 1.0, 1.5, 2.0, -1.0, etc.)
    if (x == 0.0f) return 0x00;
    uint8_t s = x < 0 ? 0x80 : 0x00;
    float a = fabsf(x);
    if (a == 0.5f) return s | 0x30;
    if (a == 1.0f) return s | 0x38;
    if (a == 1.5f) return s | 0x3C;
    if (a == 2.0f) return s | 0x40;
    return s | 0x38;
}

static void verify_wmma() {
    const int K = 128, N = 64;
    std::vector<uint8_t> hA(16 * K);
    std::vector<float>   hA_f32(16 * K);
    std::vector<uint32_t> hW(N * (K / 8));
    std::vector<__half>  hS(N * (K / 16));
    std::vector<float>   hC(16 * N, 0.0f), refC(16 * N, 0.0f);

    const float vals[4] = {-1.0f, 0.5f, 1.0f, 1.5f};
    const float e2m1[16] = {0,0.5,1,1.5,2,3,4,6, -0,-0.5,-1,-1.5,-2,-3,-4,-6};
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) {
            float v = vals[(r * 7 + k * 3) & 3];
            hA_f32[r * K + k] = v;
            hA[r * K + k] = f32_to_fp8_e4m3_simple(v);
        }
    for (int n = 0; n < N; ++n) {
        for (int kg = 0; kg < K / 16; ++kg) hS[n * (K / 16) + kg] = __float2half(0.25f * ((n + kg) % 4 + 1));
        for (int ku = 0; ku < K / 8; ++ku) {
            uint32_t p = 0;
            for (int i = 0; i < 8; ++i) p |= (((n * 5 + ku * 3 + i) & 15u) << (i * 4));
            hW[n * (K / 8) + ku] = p;
        }
    }
    for (int r = 0; r < 16; ++r)
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint32_t p = hW[n * (K / 8) + (k / 8)];
                uint32_t nb = (p >> ((k & 7) * 4)) & 15u;
                float sc = __half2float(hS[n * (K / 16) + (k / 16)]);
                sum += hA_f32[r * K + k] * (e2m1[nb] * sc);
            }
            refC[r * N + n] = sum;
        }

    uint8_t* dA; uint32_t* dW; __half* dS; float* dC;
    HIP_CHECK(hipMalloc(&dA, hA.size()));
    HIP_CHECK(hipMalloc(&dW, hW.size() * 4));
    HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
    HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));

    k_gemm_fp4_wmma_fp8<<<dim3((N + 63) / 64), dim3(128)>>>(dA, dW, dS, dC, K, N);
    HIP_CHECK(hipMemcpy(hC.data(), dC, hC.size() * 4, hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) max_err = fmaxf(max_err, fabsf(hC[i] - refC[i]));
    printf("[Verify] gfx1201 FP4->FP8 WMMA vs CPU FP32 ref: max_abs_err = %.6f (%s)\n\n",
           max_err, max_err < 1e-4f ? "EXACT PASS" : "FAIL");
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dC));
}

static void bench_pcie_roundtrip(int bytes_g2c, int bytes_c2g, const char* label) {
    uint8_t *h_g2c = nullptr, *h_c2g = nullptr;
    uint64_t *f_g2c = nullptr, *f_c2g = nullptr;
    unsigned int flags = hipHostMallocMapped | hipHostMallocCoherent;
    HIP_CHECK(hipHostMalloc(&h_g2c, bytes_g2c, flags));
    HIP_CHECK(hipHostMalloc(&h_c2g, bytes_c2g, flags));
    HIP_CHECK(hipHostMalloc(&f_g2c, 64, flags));
    HIP_CHECK(hipHostMalloc(&f_c2g, 64, flags));
    *f_g2c = 0; *f_c2g = 0;

    const int iters = 200;
    std::atomic<bool> ready{false};
    std::thread cpu_poller([&]() {
        ready.store(true, std::memory_order_release);
        volatile uint64_t* fg = f_g2c;
        volatile uint64_t* fc = f_c2g;
        for (int it = 1; it <= iters; ++it) {
            while (*fg < (uint64_t)it) { /* spin */ }
            // Read 1st & last cacheline of g2c, write c2g payload
            volatile uint8_t sink = h_g2c[0] ^ h_g2c[bytes_g2c - 1];
            (void)sink;
            memset(h_c2g, (uint8_t)it, bytes_c2g);
            std::atomic_thread_fence(std::memory_order_release);
            *fc = (uint64_t)it;
        }
    });
    while (!ready.load(std::memory_order_acquire)) {}

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0));
    k_pcie_pingpong<<<1, 128>>>(h_g2c, h_c2g, f_g2c, f_c2g, bytes_g2c, bytes_c2g, iters);
    HIP_CHECK(hipEventRecord(ev1));
    HIP_CHECK(hipEventSynchronize(ev1));
    cpu_poller.join();

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    printf("[PCIe Coherent Ping-Pong] %-24s (G->C %3d KB + C->G %2d KB): %6.2f us / round-trip\n",
           label, bytes_g2c / 1024, bytes_c2g / 1024, (ms * 1000.0f) / iters);

    HIP_CHECK(hipEventDestroy(ev0)); HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipHostFree(h_g2c)); HIP_CHECK(hipHostFree(h_c2g));
    HIP_CHECK(hipHostFree(f_g2c)); HIP_CHECK(hipHostFree(f_c2g));
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("=== R9700 (%s, %s, %d CUs) FP4->FP8 WMMA vs SIMT Benchmark ===\n\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount);

    verify_wmma();

    // Allocate all 21 matrices of the 5-layer DFlash2 linear stack (~153 MiB FP4-g16)
    uint8_t* dA_fp8; float* dA_f32; float* dC;
    HIP_CHECK(hipMalloc(&dA_fp8, 16 * 10240));
    HIP_CHECK(hipMalloc(&dA_f32, 16 * 10240 * sizeof(float)));
    HIP_CHECK(hipMalloc(&dC,     16 * 12288 * sizeof(float)));
    HIP_CHECK(hipMemset(dA_fp8, 0x38, 16 * 10240));
    HIP_CHECK(hipMemset(dA_f32, 0,    16 * 10240 * sizeof(float)));

    std::vector<uint32_t*> dW(NUM_LAYERS);
    std::vector<__half*>   dS(NUM_LAYERS);
    size_t total_params = 0, total_bytes = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        size_t p = (size_t)DFLASH2_STACK[l].K * DFLASH2_STACK[l].N;
        size_t wb = p / 2;
        size_t sb = (p / 16) * sizeof(__half);
        total_params += p;
        total_bytes += wb + sb;
        HIP_CHECK(hipMalloc(&dW[l], wb));
        HIP_CHECK(hipMalloc(&dS[l], sb));
        HIP_CHECK(hipMemset(dW[l], 0x35, wb));
        HIP_CHECK(hipMemset(dS[l], 0x3C, sb));
    }

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    const int warmup = 10, iters = 50;

    auto run_wmma_stack = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            k_gemm_fp4_wmma_fp8<<<dim3((N + 63) / 64), dim3(128)>>>(dA_fp8, dW[l], dS[l], dC, K, N);
        }
    };
    auto run_simt_m8 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            k_gemm_fp4_simt<8><<<dim3((N + 127) / 128), dim3(128)>>>(dA_f32, dW[l], dS[l], dC, K, N);
        }
    };
    auto run_simt_m16 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            k_gemm_fp4_simt<16><<<dim3((N + 127) / 128), dim3(128)>>>(dA_f32, dW[l], dS[l], dC, K, N);
        }
    };

    auto bench = [&](auto fn) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        HIP_CHECK(hipEventRecord(ev1));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0) / iters;
    };

    double t_wmma    = bench(run_wmma_stack);
    double t_simt_m8 = bench(run_simt_m8);
    double t_simt_m16= bench(run_simt_m16);

    // Also measure hot-cache single layer (gate_up 2048->12288, 15.7 MiB -> fits 64 MiB Infinity Cache)
    auto run_hot_wmma = [&]() {
        k_gemm_fp4_wmma_fp8<<<dim3((12288 + 63) / 64), dim3(128)>>>(dA_fp8, dW[3], dS[3], dC, 2048, 12288);
    };
    auto run_hot_simt16 = [&]() {
        k_gemm_fp4_simt<16><<<dim3((12288 + 127) / 128), dim3(128)>>>(dA_f32, dW[3], dS[3], dC, 2048, 12288);
    };
    double t_hot_wmma   = bench(run_hot_wmma);
    double t_hot_simt16 = bench(run_hot_simt16);

    double flops_m8  = 2.0 * 8  * (double)total_params;
    double flops_m16 = 2.0 * 16 * (double)total_params;
    double hot_flops16 = 2.0 * 16 * 2048.0 * 12288.0;

    printf("Full 5-Layer DFlash2 Stack (%.2f M params, %.1f MiB FP4-g16 > 64 MiB Infinity Cache):\n",
           total_params / 1e6, total_bytes / (1024.0 * 1024.0));
    printf("  FP4->FP8 WMMA (M=8..16): %7.1f us  (M=16: %5.2f TFLOPS | %6.1f GB/s eff)\n",
           t_wmma, (flops_m16 / 1e12) / (t_wmma / 1e6), (total_bytes / 1e9) / (t_wmma / 1e6));
    printf("  SIMT FP4      (M=8)    : %7.1f us  (M=8 : %5.2f TFLOPS | %6.1f GB/s eff)  [WMMA %.2fx faster]\n",
           t_simt_m8, (flops_m8 / 1e12) / (t_simt_m8 / 1e6), (total_bytes / 1e9) / (t_simt_m8 / 1e6), t_simt_m8 / t_wmma);
    printf("  SIMT FP4      (M=16)   : %7.1f us  (M=16: %5.2f TFLOPS | %6.1f GB/s eff)  [WMMA %.2fx faster]\n\n",
           t_simt_m16, (flops_m16 / 1e12) / (t_simt_m16 / 1e6), (total_bytes / 1e9) / (t_simt_m16 / 1e6), t_simt_m16 / t_wmma);

    printf("Infinity-Cache-Hot Single Layer (gate_up 2048x12288, 15.7 MiB FP4-g16):\n");
    printf("  FP4->FP8 WMMA (M=16)   : %7.1f us  (%5.2f TFLOPS | %6.1f GB/s eff)\n",
           t_hot_wmma, (hot_flops16 / 1e12) / (t_hot_wmma / 1e6), (15.72864e-3 * 1e3) / (t_hot_wmma / 1e6));
    printf("  SIMT FP4      (M=16)   : %7.1f us  (%5.2f TFLOPS | %6.1f GB/s eff)  [WMMA %.2fx faster]\n\n",
           t_hot_simt16, (hot_flops16 / 1e12) / (t_hot_simt16 / 1e6), (15.72864e-3 * 1e3) / (t_hot_simt16 / 1e6), t_hot_simt16 / t_hot_wmma);

    // Measure R9700 <-> 9995WX coherent pinned host memory round-trip latency
    bench_pcie_roundtrip(160 * 1024, 32 * 1024, "DFlash2 B=8 (5-layer)");
    bench_pcie_roundtrip(320 * 1024, 64 * 1024, "DFlash2 B=16 (5-layer)");

    return 0;
}
