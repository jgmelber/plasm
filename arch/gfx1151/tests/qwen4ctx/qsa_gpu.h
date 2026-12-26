// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/qsa_gpu.h - shared helpers for the QSA kernel GPU tests (Halo only).
 * A test generates inputs with the seeded generator below, runs one kernel blob through the shim
 * (kfd.asm via kfd_c.asm), and writes inputs and outputs to a dump file that the float64 Python
 * checker (test/check_*.py) compares against its reference. Build: test/build_gpu_tests.sh. */
#ifndef QSA_GPU_H
#define QSA_GPU_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int64_t c_kfd_init(void);
uint64_t c_kfd_alloc(uint64_t size, uint32_t flags);
int64_t c_kfd_dispatch(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds);
void c_kfd_fini(void);

/* arch/gfx1151/runtime/kfd_consts.inc */
#define KFD_MEM_VRAM 0x00000001u
#define KFD_MEM_GTT 0x00000002u
#define KFD_MEM_UNCACHED 0x02000000u
#define KFD_MEM_COHERENT 0x04000000u
#define KFD_MEM_NO_SUBSTITUTE 0x10000000u
#define KFD_MEM_PUBLIC 0x20000000u
#define KFD_MEM_EXECUTABLE 0x40000000u
#define KFD_MEM_WRITABLE 0x80000000u
#define KFD_ALLOC_GTT_COHERENT (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
#define KFD_ALLOC_VRAM_PUBLIC (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)

/* Exit codes (tests/qwen4ctx/gpu_run.sh): 2 fatal setup / usage error, 4 GPU dispatch timeout (a hang: the runner
   stops and reports, never retries). 3 is reserved for the runtime's queue-start fault (retried by the runner). */
static inline void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(2); }
static inline void gpu_hang(const char *m) { fprintf(stderr, "GPU TIMEOUT: %s (stop and report; do not retry)\n", m); exit(4); }

/* kfd_init: 0, or a negative error. -16 / -17 / -18 (KFD_E_QSTART_*: create, VM fault at create, start fence) are the
   queue-start fault, which exits 3 so the runners retry it (a runtime that exits by itself on it uses 3 too). */
static inline void gpu_init(void) {
    int64_t rc = c_kfd_init();
    if (rc <= -16 && rc >= -18) { fprintf(stderr, "queue start failed (kfd_init %lld)\n", (long long)rc); exit(3); }
    if (rc < 0) die("kfd_init");
}
/* GPU buffer, CPU-mapped at the same address (Plasm's VRAM_PUBLIC; GTT on the APU) */
static inline void *gpu_buf(uint64_t bytes) {
    uint64_t va = c_kfd_alloc(bytes, KFD_ALLOC_VRAM_PUBLIC);
    if (!va) die("kfd_alloc");
    memset((void *)va, 0, bytes);
    return (void *)va;
}
/* kernarg page: coherent, uncached GTT like Plasm's arena */
static inline void *gpu_kernarg(void) {
    uint64_t va = c_kfd_alloc(65536, KFD_ALLOC_GTT_COHERENT);
    if (!va) die("kfd_alloc kernarg");
    memset((void *)va, 0, 65536);
    return (void *)va;
}
/* load a Plasm blob (descriptor + code at 256) into executable memory */
/* Load a Plasm kernel blob (64-byte descriptor, code at byte 256) into executable GPU memory sized from the file.
   (It used to copy at most 64 KiB, so a bigger blob ran truncated code and faulted on the GPU.) */
static inline uint64_t gpu_blob(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die(path);
    if (fseek(f, 0, SEEK_END) != 0) die(path);
    long size = ftell(f);
    if (size < 256 || fseek(f, 0, SEEK_SET) != 0) { fprintf(stderr, "%s: ", path); die("not a kernel blob (< 256 bytes)"); }
    uint64_t bytes = ((uint64_t)size + 4095) & ~4095ull;  /* whole pages; at least the old 64 KiB */
    if (bytes < (1u << 16)) bytes = 1u << 16;
    uint64_t va = c_kfd_alloc(bytes, KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE);
    if (!va) die("kfd_alloc code");
    size_t n = fread((void *)va, 1, (size_t)size, f);
    fclose(f);
    if (n != (size_t)size) { fprintf(stderr, "%s: read %zu of %ld bytes: ", path, n, size); die("short read"); }
    return va;
}
static inline void gpu_run(uint64_t desc, void *ka, uint32_t grid_threads, uint32_t block, uint32_t lds) {
    if (c_kfd_dispatch(desc, (uint64_t)ka, grid_threads, block, lds) < 0) gpu_hang("dispatch timeout");
}

/* deterministic generator (splitmix64) */
static __attribute__((unused)) uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static inline uint64_t rng_u64(void) {
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline float rng_f(float lo, float hi) { return lo + (hi - lo) * (float)((rng_u64() >> 40) * (1.0 / 16777216.0)); }

/* f32 -> f16 round to nearest even (as v_cvt_f16_f32 and __float2half), f16 -> f32 */
static inline uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xFF, m = x & 0x7FFFFFu;
    if (e == 0xFF) return (uint16_t)(s | 0x7C00u | (m ? 0x200u : 0));
    int32_t ne = (int32_t)e - 127 + 15;
    if (ne >= 31) return (uint16_t)(s | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - ne), r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(s | r);
    }
    uint32_t r = ((uint32_t)ne << 10) | (m >> 13), rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (uint16_t)(s | r);
}
static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FFu, x;
    if (e == 0) {
        if (!m) x = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } x = s | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) x = s | 0x7F800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

/* dump: sequence of named sections {u32 name_len, name, u64 bytes, data} read by test/qsa_dump.py */
static inline FILE *dump_open(const char *path) { FILE *f = fopen(path, "wb"); if (!f) die(path); return f; }
static inline void dump_sec(FILE *f, const char *name, const void *p, uint64_t bytes) {
    uint32_t n = (uint32_t)strlen(name);
    fwrite(&n, 4, 1, f); fwrite(name, 1, n, f); fwrite(&bytes, 8, 1, f); fwrite(p, 1, bytes, f);
}
static inline void dump_u32(FILE *f, const char *name, uint32_t v) { dump_sec(f, name, &v, 4); }
#endif
