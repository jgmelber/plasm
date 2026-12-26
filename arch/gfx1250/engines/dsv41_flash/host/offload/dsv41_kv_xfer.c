/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 KV offload copy backend. See dsv41_kv_xfer.h.
 */
#include "dsv41_kv_xfer.h"

#include <string.h>

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
#define KFD_ALLOC_VRAM_EXEC   0xF0000001u
extern void *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void *kfd_mgpu_alloc_shared(uint64_t);
extern void  kfd_mgpu_enqueue_sys(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern void  kfd_mgpu_kick_all(void);

static int gpu_of(const Dsv41KvXfer *x, int r) { return r % x->n_gpu; }

int dsv41_kv_xfer_init(Dsv41KvXfer *x, int n_gpu, const uint8_t *blob, uint64_t blob_bytes, uint32_t seg_cap,
                       uint64_t max_inflight_bytes, const char **why) {
    memset(x, 0, sizeof *x);
    if (n_gpu != 1 && n_gpu != XF_RANKS) { *why = "n_gpu must be 1 or 4"; return -1; }
    uint32_t karg;
    if (!blob || blob_bytes < 260 || blob_bytes > (1u << 20)) { *why = "no blob"; return -1; }
    uint32_t lds, priv;
    int64_t entry;
    uint16_t kprops;
    memcpy(&lds, blob, 4); memcpy(&priv, blob + 4, 4); memcpy(&karg, blob + 8, 4);
    memcpy(&entry, blob + 16, 8); memcpy(&kprops, blob + 56, 2);
    if (lds != 0 || priv != 0 || entry != 256 || kprops != 0x0408) { *why = "seg copy blob descriptor"; return -1; }
    if (karg != sizeof(Dsv41SegCopyArgs)) { *why = "seg copy blob kernarg size"; return -1; }
    if (!seg_cap) { *why = "seg_cap 0"; return -1; }
    x->n_rank = XF_RANKS; x->n_gpu = n_gpu; x->seg_cap = seg_cap; x->max_inflight_bytes = max_inflight_bytes;
    const uint64_t csz = (blob_bytes + 8191) & ~4095ull;
    for (int g = 0; g < n_gpu; ++g) {
        x->code[g] = kfd_mgpu_alloc_vram(g, csz, KFD_ALLOC_VRAM_EXEC);
        if (!x->code[g]) { *why = "code alloc"; return -2; }
        memset(x->code[g], 0, csz);
        memcpy(x->code[g], blob, blob_bytes);
    }
    for (int r = 0; r < x->n_rank; ++r) {
        const int g = gpu_of(x, r);
        x->segs[r] = kfd_mgpu_alloc_vram(g, (uint64_t)XF_BATCHES * seg_cap * sizeof(Dsv41Seg), KFD_ALLOC_VRAM_PUBLIC);
        x->args[r] = kfd_mgpu_alloc_vram(g, XF_BATCHES * 64ull, KFD_ALLOC_VRAM_PUBLIC);
        x->counter[r] = kfd_mgpu_alloc_vram(g, 4096, KFD_ALLOC_VRAM_PUBLIC);
        x->done[r] = kfd_mgpu_alloc_shared(4096);
        if (!x->segs[r] || !x->args[r] || !x->counter[r] || !x->done[r]) { *why = "alloc"; return -2; }
        *x->counter[r] = 0;
        *x->done[r] = 0;
    }
    return 0;
}

int dsv41_kv_xfer_pool(Dsv41KvXfer *x, uint32_t pool, uint32_t n, const Dsv41Plane planes[][XF_MAX_PLANES],
                       uint32_t capacity) {
    if (pool > 1 || !n || n > XF_MAX_PLANES || n > x->seg_cap) return -1;   /* one H2D page = n segments per rank */
    uint64_t total = 0;
    for (uint32_t p = 0; p < n; ++p) {
        const uint32_t b = planes[0][p].bytes_per_page;
        if (!b) return -1;
        for (int r = 0; r < x->n_rank; ++r)
            if (planes[r][p].bytes_per_page != b || !planes[r][p].base) return -1;
        total += b;
    }
    if (total > 0xffffffffu) return -1;
    for (int r = 0; r < x->n_rank; ++r) memcpy(x->plane[pool][r], planes[r], n * sizeof(Dsv41Plane));
    x->n_planes[pool] = n; x->page_bytes[pool] = (uint32_t)total; x->capacity[pool] = capacity;
    return 0;
}

uint64_t dsv41_kv_copy_done(void *ctx) {
    const Dsv41KvXfer *x = ctx;
    uint64_t lo = ~0ull;
    for (int r = 0; r < x->n_rank; ++r) {
        const uint64_t d = __atomic_load_n(x->done[r], __ATOMIC_ACQUIRE);
        if (d < lo) lo = d;
    }
    return lo;
}

/* retire finished ring slots from the in-flight byte count */
static void retire(Dsv41KvXfer *x) {
    const uint64_t d = dsv41_kv_copy_done(x);
    for (int s = 0; s < XF_BATCHES; ++s)
        if (x->slot_ticket[s] && x->slot_ticket[s] <= d) {
            x->inflight_bytes -= x->slot_bytes[s];
            x->slot_ticket[s] = 0; x->slot_bytes[s] = 0;
        }
}

uint32_t dsv41_kv_xfer_flush(Dsv41KvXfer *x) {
    if (!x->open_last) return 0;
    const uint32_t s = x->open;
    for (int r = 0; r < x->n_rank; ++r) {
        Dsv41SegCopyArgs *a = (Dsv41SegCopyArgs *)((uint8_t *)x->args[r] + s * 64ull);
        a->segs = x->segs[r] + (uint64_t)s * x->seg_cap;
        a->counter = x->counter[r]; a->done = x->done[r];
        a->ticket = x->open_last; a->n_segs = x->n_seg[r]; a->_pad = 0;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    for (int r = 0; r < x->n_rank; ++r) {
        const uint32_t wgs = x->n_seg[r] ? x->n_seg[r] : 1;
        kfd_mgpu_enqueue_sys(gpu_of(x, r), x->code[gpu_of(x, r)], (uint8_t *)x->args[r] + s * 64ull, wgs * 256, 256, 0);
    }
    x->slot_ticket[s] = x->open_last;
    x->slot_bytes[s] = x->open_bytes;
    x->open = (s + 1) % XF_BATCHES;
    x->open_last = 0; x->open_bytes = 0;
    for (int r = 0; r < x->n_rank; ++r) x->n_seg[r] = 0;
    return (uint32_t)x->n_rank;
}

uint64_t dsv41_kv_copy_submit(void *ctx, uint32_t dir, uint32_t pool, uint32_t hbm_pid, uint64_t host_addr) {
    Dsv41KvXfer *x = ctx;
    if (dir > 1 || pool > 1 || !x->n_planes[pool] || hbm_pid >= x->capacity[pool] || !host_addr) { x->refused++; return 0; }
    const uint32_t np = x->n_planes[pool];
    retire(x);
    /* segments this page adds per rank */
    uint32_t add[XF_RANKS] = {0};
    for (uint32_t p = 0; p < np; ++p) {
        if (dir == 0) add[dsv41_kv_xfer_d2h_rank(x, pool, p)]++;
        else for (int r = 0; r < x->n_rank; ++r) add[r]++;
    }
    for (int r = 0; r < x->n_rank; ++r) if (add[r] > x->seg_cap) { x->refused++; return 0; }
    /* all refusals before any side effect: a refused submit never flushes */
    int fits = 1;
    for (int r = 0; r < x->n_rank; ++r) fits &= x->n_seg[r] + add[r] <= x->seg_cap;
    const uint32_t slot = !x->open_last ? x->open : fits ? x->open : (x->open + 1) % XF_BATCHES;
    if (slot != x->open || !x->open_last) {   /* this page opens a ring slot: it must have landed */
        if (x->slot_ticket[slot]) retire(x);
        if (x->slot_ticket[slot]) { x->refused++; return 0; }
    }
    const uint64_t bytes = (uint64_t)x->page_bytes[pool] * (dir == 0 ? 1 : (uint64_t)x->n_rank);   /* physical */
    if (x->max_inflight_bytes && x->inflight_bytes + bytes > x->max_inflight_bytes) { x->refused++; return 0; }
    if (!fits) {   /* the open batch is full: launch it now and ring the doorbells so it overlaps the rest */
        dsv41_kv_xfer_flush(x);
        kfd_mgpu_kick_all();
    }
    uint64_t hoff = 0;
    for (uint32_t p = 0; p < np; ++p) {
        const uint32_t b = x->plane[pool][0][p].bytes_per_page;
        for (int r = 0; r < x->n_rank; ++r) {
            if (dir == 0 && dsv41_kv_xfer_d2h_rank(x, pool, p) != r) continue;
            Dsv41Seg *sg = x->segs[r] + (uint64_t)x->open * x->seg_cap + x->n_seg[r]++;
            const uint64_t dev = x->plane[pool][r][p].base + (uint64_t)hbm_pid * b;
            sg->src = dir == 0 ? dev : host_addr + hoff;
            sg->dst = dir == 0 ? host_addr + hoff : dev;
            sg->bytes = b; sg->_pad = 0;
        }
        hoff += b;
    }
    if (dir == 0) x->d2h_ordinal[pool]++;
    x->inflight_bytes += bytes;
    x->open_bytes += bytes;
    x->open_last = ++x->next_ticket;
    return x->open_last;
}

uint32_t dsv41_kv_xfer_kick(Dsv41KvXfer *x) {
    const uint32_t n = dsv41_kv_xfer_flush(x);
    if (n) kfd_mgpu_kick_all();          /* nothing new: no doorbell (idle loop) */
    return n;
}
