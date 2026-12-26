/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Host-memory stand-in for kfd_mgpu (CPU tests of the engine only): allocations come from the heap,
 * enqueues are recorded. Nothing runs.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fake_kfd.h"

FakeEnq  fake_log[FAKE_MAX_ENQ];
uint32_t fake_n;
int      fake_gpus;
uint64_t fake_bytes[8];
void   (*fake_on_alloc)(void *p, uint64_t n);

int64_t kfd_mgpu_init(int n) { fake_gpus = n; fake_n = 0; memset(fake_bytes, 0, sizeof fake_bytes); return 0; }

static void *take(int gpu, uint64_t n) {
    if (gpu < 0 || gpu >= fake_gpus) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 4096, (n + 4095) & ~4095ull)) return NULL;
    memset(p, 0x5a, n);          /* not zero: the engine must initialize what it relies on */
    fake_bytes[gpu] += n;
    if (fake_on_alloc) fake_on_alloc(p, n);
    return p;
}
void *kfd_mgpu_alloc_vram(int gpu, uint64_t n, uint32_t flags) { (void)flags; return take(gpu, n); }
void *kfd_mgpu_alloc_vram_p2p(int gpu, uint64_t n) { return take(gpu, n); }
void *kfd_mgpu_alloc_shared(uint64_t n) { return take(0, n); }
static void overflow(void) { fprintf(stderr, "fake kfd: enqueue log full (%d)\n", FAKE_MAX_ENQ); abort(); }
/* thread-safe: the engine's parallel enqueue fills the 4 GPUs from 4 threads (each GPU's entries stay in order) */
int fake_mt;   /* set when several threads enqueue (parallel enqueue tests): atomic slot index.
                * Timing note: the shared counter and the interleaved log make --par-enqueue 1 look 2x
                * slower in dry runs (enqueue 49 -> 92 us at c16); with per-GPU logs it is 38 -> 19 us. The real
                * kfd rings are per GPU, so judge --par-enqueue on the GPU, not in dry runs. */
static void log_enq(FakeEnq q) {
    const uint32_t i = fake_mt ? __atomic_fetch_add(&fake_n, 1, __ATOMIC_RELAXED) : fake_n++;
    if (i >= FAKE_MAX_ENQ) overflow();
    fake_log[i] = q;
}
void kfd_mgpu_enqueue(int gpu, void *desc, void *karg, uint32_t grid_x, uint32_t block_x, uint32_t lds) {
    log_enq((FakeEnq){gpu, desc, karg, grid_x, block_x, lds, 0});
}
void kfd_mgpu_enqueue_nobar(int gpu, void *desc, void *karg, uint32_t grid_x, uint32_t block_x, uint32_t lds) {
    log_enq((FakeEnq){gpu, desc, karg, grid_x, block_x, lds, 2});
}
void kfd_mgpu_enqueue_sys(int gpu, void *desc, void *karg, uint32_t grid_x, uint32_t block_x, uint32_t lds) {
    log_enq((FakeEnq){gpu, desc, karg, grid_x, block_x, lds, 1});
}
int64_t kfd_mgpu_sync_all(void) { return 0; }
uint32_t fake_kicks, fake_kick_n[64];   /* fake_n (packets so far) at each kick, ring of 64 */
void kfd_mgpu_kick_all(void) { fake_kick_n[fake_kicks % 64] = fake_n; fake_kicks++; }
void kfd_mgpu_fini(void) {}
