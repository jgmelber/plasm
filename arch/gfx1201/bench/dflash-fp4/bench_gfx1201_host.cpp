// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Host harness for Navi 48 (gfx1201) FP4->FP8 WMMA vs SIMT + Coherent PCIe Sync
// Links directly against libamdhip64.so (zero ROCm headers required).
//
// Compile: g++ -O3 -pthread bench_gfx1201_host.cpp -L/opt/rocm/core-10.0/lib -Wl,-rpath,/opt/rocm/core-10.0/lib -lamdhip64 -o bench_gfx1201_host
// Run:     flock /tmp/navi48_gpu.lock ./bench_gfx1201_host

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
typedef int hipError_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;

const char* hipGetErrorString(hipError_t err);
hipError_t hipInit(unsigned int flags);
hipError_t hipSetDevice(int deviceId);
hipError_t hipMalloc(void** ptr, size_t size);
hipError_t hipFree(void* ptr);
hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags);
hipError_t hipHostFree(void* ptr);
hipError_t hipMemset(void* dst, int value, size_t sizeBytes);
hipError_t hipMemcpyHtoD(void* dst, const void* src, size_t sizeBytes);
hipError_t hipMemcpyDtoH(void* dst, const void* src, size_t sizeBytes);
hipError_t hipDeviceSynchronize(void);
hipError_t hipModuleLoad(hipModule_t* module, const char* fname);
hipError_t hipModuleGetFunction(hipFunction_t* func, hipModule_t module, const char* kname);
hipError_t hipModuleLaunchKernel(
    hipFunction_t f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, hipStream_t stream,
    void** kernelParams, void** extra);
hipError_t hipEventCreate(hipEvent_t* event);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop);
}

#define HIP_HOST_MALLOC_MAPPED   0x02u
#define HIP_HOST_MALLOC_COHERENT 0x40000000u

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != 0) { \
        fprintf(stderr, "HIP error %s:%d: (%d) %s\n", __FILE__, __LINE__, e, hipGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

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
    if (x == 0.0f) return 0x00;
    uint8_t s = x < 0 ? 0x80 : 0x00;
    float a = fabsf(x);
    if (a == 0.5f) return s | 0x30;
    if (a == 1.0f) return s | 0x38;
    if (a == 1.5f) return s | 0x3C;
    if (a == 2.0f) return s | 0x40;
    return s | 0x38;
}

static void verify_wmma(hipFunction_t fn_wmma) {
    const int K = 128, N = 64;
    std::vector<uint8_t>  hA(16 * K);
    std::vector<float>    hA_f32(16 * K);
    std::vector<uint32_t> hW(N * (K / 8));
    std::vector<_Float16> hS(N * (K / 16));
    std::vector<float>    hC(16 * N, 0.0f), refC(16 * N, 0.0f);

    const float vals[4] = {-1.0f, 0.5f, 1.0f, 1.5f};
    const float e2m1[16] = {0,0.5,1,1.5,2,3,4,6, -0,-0.5,-1,-1.5,-2,-3,-4,-6};
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) {
            float v = vals[(r * 7 + k * 3) & 3];
            hA_f32[r * K + k] = v;
            hA[r * K + k] = f32_to_fp8_e4m3_simple(v);
        }
    for (int n = 0; n < N; ++n) {
        for (int kg = 0; kg < K / 16; ++kg) hS[n * (K / 16) + kg] = (_Float16)(0.25f * ((n + kg) % 4 + 1));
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
                float sc = (float)hS[n * (K / 16) + (k / 16)];
                sum += hA_f32[r * K + k] * (e2m1[nb] * sc);
            }
            refC[r * N + n] = sum;
        }

    void *dA, *dW, *dS, *dC;
    HIP_CHECK(hipMalloc(&dA, hA.size()));
    HIP_CHECK(hipMalloc(&dW, hW.size() * 4));
    HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
    HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
    HIP_CHECK(hipMemcpyHtoD(dA, hA.data(), hA.size()));
    HIP_CHECK(hipMemcpyHtoD(dW, hW.data(), hW.size() * 4));
    HIP_CHECK(hipMemcpyHtoD(dS, hS.data(), hS.size() * 2));

    int k_arg = K, n_arg = N;
    void* args[] = {&dA, &dW, &dS, &dC, &k_arg, &n_arg};
    HIP_CHECK(hipModuleLaunchKernel(fn_wmma, (N + 63) / 64, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpyDtoH(hC.data(), dC, hC.size() * 4));

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) max_err = fmaxf(max_err, fabsf(hC[i] - refC[i]));
    printf("[Verify] gfx1201 FP4->FP8 WMMA vs CPU FP32 ref: max_abs_err = %.6f (%s)\n\n",
           max_err, max_err < 1e-4f ? "EXACT PASS" : "FAIL");
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dC));
}

static void bench_pcie_roundtrip(hipFunction_t fn_pp, int bytes_g2c, int bytes_c2g, const char* label) {
    void *h_g2c = nullptr, *h_c2g = nullptr, *f_g2c = nullptr, *f_c2g = nullptr;
    unsigned int flags = HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT;
    HIP_CHECK(hipHostMalloc(&h_g2c, bytes_g2c, flags));
    HIP_CHECK(hipHostMalloc(&h_c2g, bytes_c2g, flags));
    HIP_CHECK(hipHostMalloc(&f_g2c, 64, flags));
    HIP_CHECK(hipHostMalloc(&f_c2g, 64, flags));
    *(uint64_t*)f_g2c = 0;
    *(uint64_t*)f_c2g = 0;

    const int iters = 200;
    std::atomic<bool> ready{false};
    std::thread cpu_poller([&]() {
        ready.store(true, std::memory_order_release);
        auto* fg = (std::atomic<uint64_t>*)f_g2c;
        auto* fc = (std::atomic<uint64_t>*)f_c2g;
        uint8_t* p_g2c = (uint8_t*)h_g2c;
        uint8_t* p_c2g = (uint8_t*)h_c2g;
        for (int it = 1; it <= iters; ++it) {
            while (fg->load(std::memory_order_acquire) < (uint64_t)it) { /* spin */ }
            volatile uint8_t sink = p_g2c[0] ^ p_g2c[bytes_g2c - 1];
            (void)sink;
            memset(p_c2g, (uint8_t)it, bytes_c2g);
            fc->store((uint64_t)it, std::memory_order_release);
        }
    });
    while (!ready.load(std::memory_order_acquire)) {}

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    int nv_g2c = bytes_g2c / 16, nv_c2g = bytes_c2g / 16, it_arg = iters;
    void* args[] = {&h_g2c, &h_c2g, &f_g2c, &f_c2g, &nv_g2c, &nv_c2g, &it_arg};

    HIP_CHECK(hipEventRecord(ev0, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn_pp, 1, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipEventRecord(ev1, nullptr));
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
    setvbuf(stdout, nullptr, _IONBF, 0);
    HIP_CHECK(hipInit(0));
    HIP_CHECK(hipSetDevice(0));

    hipModule_t mod;
    HIP_CHECK(hipModuleLoad(&mod, "kernels_gfx1201.hsaco"));
    hipFunction_t fn_wmma, fn_simt8, fn_simt16, fn_pp;
    HIP_CHECK(hipModuleGetFunction(&fn_wmma,   mod, "k_gemm_fp4_wmma_fp8"));
    HIP_CHECK(hipModuleGetFunction(&fn_simt8,  mod, "k_gemm_fp4_simt_m8"));
    HIP_CHECK(hipModuleGetFunction(&fn_simt16, mod, "k_gemm_fp4_simt_m16"));
    HIP_CHECK(hipModuleGetFunction(&fn_pp,     mod, "k_pcie_pingpong"));

    printf("=== R9700 (Navi 48 / gfx1201) FP4->FP8 WMMA vs SIMT Benchmark ===\n\n");
    verify_wmma(fn_wmma);

    void *dA_fp8, *dA_f32, *dC;
    HIP_CHECK(hipMalloc(&dA_fp8, 16 * 10240));
    HIP_CHECK(hipMalloc(&dA_f32, 16 * 10240 * sizeof(float)));
    HIP_CHECK(hipMalloc(&dC,     16 * 12288 * sizeof(float)));
    HIP_CHECK(hipMemset(dA_fp8, 0x38, 16 * 10240));
    HIP_CHECK(hipMemset(dA_f32, 0,    16 * 10240 * sizeof(float)));

    std::vector<void*> dW(NUM_LAYERS), dS(NUM_LAYERS);
    size_t total_params = 0, total_bytes = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        size_t p = (size_t)DFLASH2_STACK[l].K * DFLASH2_STACK[l].N;
        size_t wb = p / 2;
        size_t sb = (p / 16) * 2;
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

    auto bench = [&](auto fn) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(ev0, nullptr));
        for (int i = 0; i < iters; ++i) fn();
        HIP_CHECK(hipEventRecord(ev1, nullptr));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0) / iters;
    };

    double t_wmma = bench([&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            void* args[] = {&dA_fp8, &dW[l], &dS[l], &dC, &K, &N};
            HIP_CHECK(hipModuleLaunchKernel(fn_wmma, (N + 63) / 64, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    });
    double t_simt_m8 = bench([&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            void* args[] = {&dA_f32, &dW[l], &dS[l], &dC, &K, &N};
            HIP_CHECK(hipModuleLaunchKernel(fn_simt8, (N + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    });
    double t_simt_m16 = bench([&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
            void* args[] = {&dA_f32, &dW[l], &dS[l], &dC, &K, &N};
            HIP_CHECK(hipModuleLaunchKernel(fn_simt16, (N + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    });

    double t_hot_wmma = bench([&]() {
        int K = 2048, N = 12288;
        void* args[] = {&dA_fp8, &dW[3], &dS[3], &dC, &K, &N};
        HIP_CHECK(hipModuleLaunchKernel(fn_wmma, (N + 63) / 64, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    double t_hot_simt16 = bench([&]() {
        int K = 2048, N = 12288;
        void* args[] = {&dA_f32, &dW[3], &dS[3], &dC, &K, &N};
        HIP_CHECK(hipModuleLaunchKernel(fn_simt16, (N + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });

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
           t_hot_wmma, (hot_flops16 / 1e12) / (t_hot_wmma / 1e6), (15.72864 / (t_hot_wmma / 1e3)));
    printf("  SIMT FP4      (M=16)   : %7.1f us  (%5.2f TFLOPS | %6.1f GB/s eff)  [WMMA %.2fx faster]\n\n",
           t_hot_simt16, (hot_flops16 / 1e12) / (t_hot_simt16 / 1e6), (15.72864 / (t_hot_simt16 / 1e3)), t_hot_simt16 / t_hot_wmma);

    bench_pcie_roundtrip(fn_pp, 160 * 1024, 32 * 1024, "DFlash2 B=8 (5-layer)");
    bench_pcie_roundtrip(fn_pp, 320 * 1024, 64 * 1024, "DFlash2 B=16 (5-layer)");

    return 0;
}
