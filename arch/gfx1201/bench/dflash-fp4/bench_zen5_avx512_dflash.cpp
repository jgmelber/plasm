// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// 96-core Zen 5 (Threadripper PRO 9995WX) L3-Resident AVX-512 DFlash2 Benchmark
// Benchmarks FP4 (E2M1 -> BF16 via vpermw + vdpbf16ps) AND Q8_0 (INT8 via vpdpbusd)
// on the exact RadixArk/Qwen4-35B-A3B-Dflash2 5-layer linear projection stack:
//   fc: 10240 -> 2048 (1x)
//   5 layers of:
//     qkv:     2048 -> 2560
//     o_proj:  2048 -> 2048
//     gate_up: 2048 -> 12288
//     down:    6144 -> 2048
// Total linear weights: 256.9M params
//   FP4 (g=16, FP16 scale): ~144 MiB -> fits 100% in 384 MiB L3 (12 MiB / 32 MiB CCD)
//   Q8_0 (g=32, FP16 scale): ~272 MiB -> fits 100% in 384 MiB L3 (22.7 MiB / 32 MiB CCD)
//
// Compile: g++ -O3 -march=native -pthread bench_zen5_avx512_dflash.cpp -o bench_zen5_avx512_dflash

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int MAX_THREADS = 96;

// E2M1 FP4 LUT in BF16 (16 entries, bit-exact)
// Nibble encoding: bit3=sign, bits2:1=exp, bit0=mant
// 0..7:   0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
// 8..15: -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static const float E2M1_F32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

struct SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<int> gen{0};
    int nthreads = 1;

    void init(int n) { nthreads = n; arrived.store(0); gen.store(0); }

    inline void wait() {
        int g = gen.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthreads - 1) {
            arrived.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
                _mm_pause();
            }
        }
    }
};

// Packed FP4 block layout for AVX-512 (tile N=16, K_blk=32 -> 16*16 = 256 bytes packed + 32 FP32 scales)
// For each K_blk=32:
//   - 16 rows of N, each has 16 pairs of K (32 elements = 16 bytes)
//   - Interleaved for 16 output channels x 2 K-elements (32 BF16 weights per ZMM = 16 N x 2 K)
//   - Layout per (n_tile=16, k_blk=32):
//     16 groups of 16 bytes: group p (0..15) holds 32 nibbles for N[0..15] x K[2p, 2p+1]
//     Specifically: byte i (0..15) has low nibble = W[n=i, k=2p], high nibble = W[n=i, k=2p+1]
//     WAIT: vdpbf16ps expects pairs (k=2p, k=2p+1) adjacent in 32-bit lanes!
//     So lane i (32-bit) holds (BF16(n=i, k=2p), BF16(n=i, k=2p+1))!
//     With byte layout:
//       bytes[0..31] = 32 bytes holding 64 nibbles:
//       - low nibbles of bytes[0..31]  -> 32 BF16s = 16 lanes of (n=0..15, k=2p..2p+1)  [first K-pair]
//       - high nibbles of bytes[0..31] -> 32 BF16s = 16 lanes of (n=0..15, k=2p+2..2p+3) [second K-pair]
//     That decodes TWO full ZMM weight registers (64 weights = 16 N x 4 K) from ONE 32-byte load + 2 vpermw!
struct FP4Layer {
    int K, N;
    // Per-thread shard: each thread owns [n0, n1) where (n1-n0) is multiple of 16
    std::vector<uint8_t*> shard_w;    // aligned 64B, size = (n_shard/16) * (K/32) * 256 bytes
    std::vector<float*>   shard_s;    // aligned 64B, size = (n_shard/16) * (K/32) * 16 floats (1 scale per N per K=32)
    std::vector<int>      n0, n1;
};

struct Q8Layer {
    int K, N;
    // Per-thread shard: layout per (n_tile=16, k_blk=32):
    //   8 groups of 64 bytes: each 64-byte ZMM holds 16 lanes x 4 int8s (N[0..15] x K[4p..4p+3])
    std::vector<int8_t*>  shard_w;
    std::vector<float*>   shard_s;
    std::vector<int>      n0, n1;
};

// Compute C[M, N_shard] += A_bf16[M, K] * W_fp4[N_shard, K]^T
// M is 8 or 16.
template<int M_TILE>
static inline void gemm_fp4_bf16_shard(
    const uint32_t* __restrict__ A_pairs, // [M_TILE, K/2] where each uint32_t = 2 packed BF16s (k=2p, 2p+1)
    const uint8_t*  __restrict__ W_packed,
    const float*    __restrict__ W_scale,
    float*          __restrict__ C_out,   // [M_TILE, N_shard]
    int K, int N_shard,
    const __m512i zmm_lut)
{
    const __m512i zmm_mask = _mm512_set1_epi16(0x000F);
    const int k_blks = K / 32;
    const int k_pairs = K / 2;

    for (int n = 0; n < N_shard; n += 16) {
        __m512 acc[M_TILE];
        #pragma GCC unroll 16
        for (int m = 0; m < M_TILE; ++m) acc[m] = _mm512_setzero_ps();

        const uint8_t* wp = W_packed + (size_t)(n / 16) * k_blks * 256;
        const float*   sp = W_scale  + (size_t)(n / 16) * k_blks * 16;

        for (int kb = 0; kb < k_blks; ++kb) {
            __m512 sub[M_TILE];
            #pragma GCC unroll 16
            for (int m = 0; m < M_TILE; ++m) sub[m] = _mm512_setzero_ps();

            const int kp_base = kb * 16;
            // 8 iterations x 4 K = 32 K
            for (int p = 0; p < 8; ++p) {
                __m256i raw = _mm256_load_si256((const __m256i*)(wp + p * 32));
                __m512i u16 = _mm512_cvtepu8_epi16(raw);
                __m512i lo  = _mm512_and_si512(u16, zmm_mask);
                __m512i hi  = _mm512_srli_epi16(u16, 4);
                __m512bh w0 = (__m512bh)_mm512_permutexvar_epi16(lo, zmm_lut);
                __m512bh w1 = (__m512bh)_mm512_permutexvar_epi16(hi, zmm_lut);

                const int kp0 = kp_base + p * 2;
                const int kp1 = kp0 + 1;

                #pragma GCC unroll 16
                for (int m = 0; m < M_TILE; ++m) {
                    __m512bh a0 = (__m512bh)_mm512_set1_epi32((int)A_pairs[m * k_pairs + kp0]);
                    __m512bh a1 = (__m512bh)_mm512_set1_epi32((int)A_pairs[m * k_pairs + kp1]);
                    sub[m] = _mm512_dpbf16_ps(sub[m], a0, w0);
                    sub[m] = _mm512_dpbf16_ps(sub[m], a1, w1);
                }
            }

            __m512 sc = _mm512_load_ps(sp + kb * 16);
            #pragma GCC unroll 16
            for (int m = 0; m < M_TILE; ++m) {
                acc[m] = _mm512_fmadd_ps(sub[m], sc, acc[m]);
            }
            wp += 256;
        }

        #pragma GCC unroll 16
        for (int m = 0; m < M_TILE; ++m) {
            _mm512_storeu_ps(C_out + m * N_shard + n, acc[m]);
        }
    }
}

// Q8_0 (INT8 via AVX-512 VNNI vpdpbusd): A is uint8 (shifted by +128), W is int8
template<int M_TILE>
static inline void gemm_q8_vnni_shard(
    const uint32_t* __restrict__ A_quads, // [M_TILE, K/4] uint8x4
    const int8_t*   __restrict__ W_q8,
    const float*    __restrict__ W_scale,
    float*          __restrict__ C_out,
    int K, int N_shard)
{
    const int k_blks = K / 32;
    const int k_quads = K / 4;

    for (int n = 0; n < N_shard; n += 16) {
        __m512 acc[M_TILE];
        #pragma GCC unroll 16
        for (int m = 0; m < M_TILE; ++m) acc[m] = _mm512_setzero_ps();

        const int8_t* wp = W_q8    + (size_t)(n / 16) * k_blks * 512;
        const float*  sp = W_scale + (size_t)(n / 16) * k_blks * 16;

        for (int kb = 0; kb < k_blks; ++kb) {
            __m512i isub[M_TILE];
            #pragma GCC unroll 16
            for (int m = 0; m < M_TILE; ++m) isub[m] = _mm512_setzero_si512();

            const int kq_base = kb * 8;
            for (int p = 0; p < 8; ++p) {
                __m512i w = _mm512_load_si512((const __m512i*)(wp + p * 64));
                #pragma GCC unroll 16
                for (int m = 0; m < M_TILE; ++m) {
                    __m512i a = _mm512_set1_epi32((int)A_quads[m * k_quads + kq_base + p]);
                    isub[m] = _mm512_dpbusd_epi32(isub[m], a, w);
                }
            }
            __m512 sc = _mm512_load_ps(sp + kb * 16);
            #pragma GCC unroll 16
            for (int m = 0; m < M_TILE; ++m) {
                acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isub[m]), sc, acc[m]);
            }
            wp += 512;
        }
        #pragma GCC unroll 16
        for (int m = 0; m < M_TILE; ++m) {
            _mm512_storeu_ps(C_out + m * N_shard + n, acc[m]);
        }
    }
}

struct BenchSpec {
    const char* name;
    int K, N;
};

static const BenchSpec DFLASH2_STACK[] = {
    {"fc",       10240, 2048},
    // 5 identical layers
    {"L0.qkv",    2048, 2560}, {"L0.o", 2048, 2048}, {"L0.gate_up", 2048, 12288}, {"L0.down", 6144, 2048},
    {"L1.qkv",    2048, 2560}, {"L1.o", 2048, 2048}, {"L1.gate_up", 2048, 12288}, {"L1.down", 6144, 2048},
    {"L2.qkv",    2048, 2560}, {"L2.o", 2048, 2048}, {"L2.gate_up", 2048, 12288}, {"L2.down", 6144, 2048},
    {"L3.qkv",    2048, 2560}, {"L3.o", 2048, 2048}, {"L3.gate_up", 2048, 12288}, {"L3.down", 6144, 2048},
    {"L4.qkv",    2048, 2560}, {"L4.o", 2048, 2048}, {"L4.gate_up", 2048, 12288}, {"L4.down", 6144, 2048},
};
static constexpr int NUM_LAYERS = sizeof(DFLASH2_STACK) / sizeof(DFLASH2_STACK[0]);

struct WorkerCtx {
    int tid;
    int nthreads;
    SpinBarrier* bar;
    std::vector<FP4Layer>* fp4_layers;
    std::vector<Q8Layer>*  q8_layers;
    uint32_t* A_bf16;
    uint32_t* A_u8;
    int iters;
    int warmup;
    double fp4_m8_us = 0, fp4_m16_us = 0;
    double q8_m8_us = 0, q8_m16_us = 0;
};

static void* worker_fn(void* arg) {
    auto* ctx = (WorkerCtx*)arg;
    // Pin thread to physical core ctx->tid (0..95 on 9995WX)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(ctx->tid, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    // Build BF16 E2M1 LUT in ZMM (replicated across low/high 16 words)
    alignas(64) uint16_t lut16[32];
    for (int i = 0; i < 16; ++i) {
        lut16[i] = f32_to_bf16(E2M1_F32[i]);
        lut16[i + 16] = lut16[i];
    }
    __m512i zmm_lut = _mm512_load_si512((const __m512i*)lut16);

    // First-touch local shard allocations on this core so pages land in local L2/L3
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& fl = (*ctx->fp4_layers)[l];
        int n_shard = fl.n1[ctx->tid] - fl.n0[ctx->tid];
        if (n_shard > 0) {
            size_t wbytes = (size_t)(n_shard / 16) * (fl.K / 32) * 256;
            size_t sfloats = (size_t)(n_shard / 16) * (fl.K / 32) * 16;
            fl.shard_w[ctx->tid] = (uint8_t*)aligned_alloc(64, (wbytes + 63) & ~63ULL);
            fl.shard_s[ctx->tid] = (float*)aligned_alloc(64, (sfloats * 4 + 63) & ~63ULL);
            memset(fl.shard_w[ctx->tid], 0x35, wbytes);
            for (size_t i = 0; i < sfloats; ++i) fl.shard_s[ctx->tid][i] = 0.01f;
        }
        auto& ql = (*ctx->q8_layers)[l];
        if (n_shard > 0) {
            size_t wbytes = (size_t)(n_shard / 16) * (ql.K / 32) * 512;
            size_t sfloats = (size_t)(n_shard / 16) * (ql.K / 32) * 16;
            ql.shard_w[ctx->tid] = (int8_t*)aligned_alloc(64, (wbytes + 63) & ~63ULL);
            ql.shard_s[ctx->tid] = (float*)aligned_alloc(64, (sfloats * 4 + 63) & ~63ULL);
            memset(ql.shard_w[ctx->tid], 3, wbytes);
            for (size_t i = 0; i < sfloats; ++i) ql.shard_s[ctx->tid][i] = 0.01f;
        }
    }

    alignas(64) float C_local[16 * 1024]; // plenty for max N_shard

    auto run_fp4_m8 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& fl = (*ctx->fp4_layers)[l];
            int ns = fl.n1[ctx->tid] - fl.n0[ctx->tid];
            if (ns > 0) gemm_fp4_bf16_shard<8>(ctx->A_bf16, fl.shard_w[ctx->tid], fl.shard_s[ctx->tid], C_local, fl.K, ns, zmm_lut);
            ctx->bar->wait();
        }
    };
    auto run_fp4_m16 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& fl = (*ctx->fp4_layers)[l];
            int ns = fl.n1[ctx->tid] - fl.n0[ctx->tid];
            if (ns > 0) {
                gemm_fp4_bf16_shard<8>(ctx->A_bf16, fl.shard_w[ctx->tid], fl.shard_s[ctx->tid], C_local, fl.K, ns, zmm_lut);
                gemm_fp4_bf16_shard<8>(ctx->A_bf16 + 8 * (fl.K / 2), fl.shard_w[ctx->tid], fl.shard_s[ctx->tid], C_local + 8 * ns, fl.K, ns, zmm_lut);
            }
            ctx->bar->wait();
        }
    };
    auto run_q8_m8 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& ql = (*ctx->q8_layers)[l];
            int ns = ql.n1[ctx->tid] - ql.n0[ctx->tid];
            if (ns > 0) gemm_q8_vnni_shard<8>(ctx->A_u8, ql.shard_w[ctx->tid], ql.shard_s[ctx->tid], C_local, ql.K, ns);
            ctx->bar->wait();
        }
    };
    auto run_q8_m16 = [&]() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& ql = (*ctx->q8_layers)[l];
            int ns = ql.n1[ctx->tid] - ql.n0[ctx->tid];
            if (ns > 0) {
                gemm_q8_vnni_shard<8>(ctx->A_u8, ql.shard_w[ctx->tid], ql.shard_s[ctx->tid], C_local, ql.K, ns);
                gemm_q8_vnni_shard<8>(ctx->A_u8 + 8 * (ql.K / 4), ql.shard_w[ctx->tid], ql.shard_s[ctx->tid], C_local + 8 * ns, ql.K, ns);
            }
            ctx->bar->wait();
        }
    };

    auto time_it = [&](auto fn) -> double {
        for (int i = 0; i < ctx->warmup; ++i) fn();
        ctx->bar->wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ctx->iters; ++i) fn();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / ctx->iters;
    };

    ctx->bar->wait();
    ctx->fp4_m8_us  = time_it(run_fp4_m8);
    ctx->fp4_m16_us = time_it(run_fp4_m16);
    ctx->q8_m8_us   = time_it(run_q8_m8);
    ctx->q8_m16_us  = time_it(run_q8_m16);

    // Prevent dead-code elimination
    volatile float sink = C_local[0];
    (void)sink;
    return nullptr;
}

int main(int argc, char** argv) {
    int nthreads = argc > 1 ? atoi(argv[1]) : 96;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    int warmup = 10, iters = 50;

    std::vector<FP4Layer> fp4_layers(NUM_LAYERS);
    std::vector<Q8Layer>  q8_layers(NUM_LAYERS);

    size_t total_params = 0;
    size_t total_fp4_bytes = 0;
    size_t total_q8_bytes = 0;

    for (int l = 0; l < NUM_LAYERS; ++l) {
        int K = DFLASH2_STACK[l].K, N = DFLASH2_STACK[l].N;
        total_params += (size_t)K * N;
        total_fp4_bytes += (size_t)K * N / 2 + (size_t)(K / 32) * N * 4;
        total_q8_bytes  += (size_t)K * N     + (size_t)(K / 32) * N * 4;

        fp4_layers[l].K = K; fp4_layers[l].N = N;
        fp4_layers[l].shard_w.assign(nthreads, nullptr);
        fp4_layers[l].shard_s.assign(nthreads, nullptr);
        fp4_layers[l].n0.resize(nthreads);
        fp4_layers[l].n1.resize(nthreads);

        q8_layers[l].K = K; q8_layers[l].N = N;
        q8_layers[l].shard_w.assign(nthreads, nullptr);
        q8_layers[l].shard_s.assign(nthreads, nullptr);
        q8_layers[l].n0.resize(nthreads);
        q8_layers[l].n1.resize(nthreads);

        // Divide N in multiples of 16 across nthreads
        int n_tiles = N / 16;
        int cur = 0;
        for (int t = 0; t < nthreads; ++t) {
            int cnt = n_tiles / nthreads + (t < (n_tiles % nthreads) ? 1 : 0);
            fp4_layers[l].n0[t] = q8_layers[l].n0[t] = cur * 16;
            cur += cnt;
            fp4_layers[l].n1[t] = q8_layers[l].n1[t] = cur * 16;
        }
    }

    uint32_t* A_bf16 = (uint32_t*)aligned_alloc(64, 16 * 10240 * 2);
    uint32_t* A_u8   = (uint32_t*)aligned_alloc(64, 16 * 10240);
    for (int i = 0; i < 16 * 5120; ++i) A_bf16[i] = 0x3f803f80u; // 1.0, 1.0 in BF16
    memset(A_u8, 129, 16 * 10240);

    SpinBarrier bar;
    bar.init(nthreads);

    std::vector<pthread_t> threads(nthreads);
    std::vector<WorkerCtx> ctxs(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        ctxs[t] = {t, nthreads, &bar, &fp4_layers, &q8_layers, A_bf16, A_u8, iters, warmup};
        pthread_create(&threads[t], nullptr, worker_fn, &ctxs[t]);
    }
    for (int t = 0; t < nthreads; ++t) pthread_join(threads[t], nullptr);

    double flops_m8  = 2.0 * 8  * (double)total_params;
    double flops_m16 = 2.0 * 16 * (double)total_params;

    printf("=== 9995WX Zen 5 AVX-512 L3-Resident DFlash2 5-Layer Linear Stack (%d cores) ===\n", nthreads);
    printf("Total linear params: %.2f M | FP4 footprint: %.1f MiB | Q8 footprint: %.1f MiB (L3 = 384 MiB)\n\n",
           total_params / 1e6, total_fp4_bytes / (1024.0 * 1024.0), total_q8_bytes / (1024.0 * 1024.0));
    printf("FP4 (E2M1 -> BF16 vpermw+vdpbf16ps)  M=8 : %7.1f us  (%5.2f TFLOPS, %6.1f GB/s eff)\n",
           ctxs[0].fp4_m8_us,  (flops_m8  / 1e12) / (ctxs[0].fp4_m8_us  / 1e6), (total_fp4_bytes / 1e9) / (ctxs[0].fp4_m8_us  / 1e6));
    printf("FP4 (E2M1 -> BF16 vpermw+vdpbf16ps)  M=16: %7.1f us  (%5.2f TFLOPS, %6.1f GB/s eff)\n",
           ctxs[0].fp4_m16_us, (flops_m16 / 1e12) / (ctxs[0].fp4_m16_us / 1e6), (total_fp4_bytes / 1e9) / (ctxs[0].fp4_m16_us / 1e6));
    printf("Q8_0 (INT8 VNNI vpdpbusd)            M=8 : %7.1f us  (%5.2f TOPS,   %6.1f GB/s eff)\n",
           ctxs[0].q8_m8_us,   (flops_m8  / 1e12) / (ctxs[0].q8_m8_us   / 1e6), (total_q8_bytes  / 1e9) / (ctxs[0].q8_m8_us   / 1e6));
    printf("Q8_0 (INT8 VNNI vpdpbusd)            M=16: %7.1f us  (%5.2f TOPS,   %6.1f GB/s eff)\n",
           ctxs[0].q8_m16_us,  (flops_m16 / 1e12) / (ctxs[0].q8_m16_us  / 1e6), (total_q8_bytes  / 1e9) / (ctxs[0].q8_m16_us  / 1e6));

    return 0;
}
