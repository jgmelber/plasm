/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 KV offload copy backend (E4 engine side) for serving/kv_offload.asm:
 *   u64 copy_submit(void *ctx, u32 dir, u32 pool, u32 hbm_pid, u64 host_addr)   dir 0 D2H, 1 H2D
 *   u64 copy_done(void *ctx)                                                      highest completed ticket
 *
 * Layout: a pool (0 full, 1 SWA) is a list of page-major planes per rank: page pid of plane p lives at
 * base + pid * bytes_per_page (compressed KV data and scales of each owner layer, index K data and
 * scales, ...). The packed host page is the planes concatenated in table order (page_bytes in all).
 * KV is replicated on the 4 TP ranks: D2H spreads the planes of a page over the ranks (4 host links):
 * plane p comes from rank ((p >> 1) + ordinal) % n_rank, so a data plane and its scale plane (listed in
 * pairs) stay together and the per-pool page ordinal rotates the owners from page to page;
 * H2D writes every plane on every rank.
 *
 * Copies run as k_dsv41_seg_copy launches on each rank's compute queue, in order with the steps: the
 * engine calls dsv41_kv_xfer_flush before it enqueues a step, so restores land before the step reads
 * them. Every flush launches on every rank (a rank with no segment only publishes the ticket);
 * copy_done is the lowest ticket published by all ranks. Tickets increase by one per submit; a batch
 * publishes the ticket of its last submit. Descriptor batches are a ring: submit refuses (returns 0)
 * when the open batch is full and the ring slot it needs is still in flight, or when the in-flight
 * byte budget (physical bytes: an H2D page counts n_rank times) is used up. A refused submit has no
 * side effect. A submit that fills the open batch launches it and rings the doorbells, so the copies
 * of a long restore overlap its remaining submits (kv_offload begin submits a whole restore at once).
 * Production sizing: seg_cap >= 256; admission via dsv41_restore_fit before restore_begin.
 */
#ifndef DSV41_KV_XFER_H
#define DSV41_KV_XFER_H
#include <stdint.h>

#include "dsv41_seg_copy.h"

#define XF_RANKS      4
#define XF_MAX_PLANES 96   /* SWA page: 43 layers x (data, scales) = 86 planes */
#define XF_BATCHES    16   /* with seg_cap 256: a 256-token restore (16 full + 8 SWA pages) fits an empty ring */

typedef struct { uint64_t base; uint32_t bytes_per_page, _pad; } Dsv41Plane;

typedef struct {
    int       n_rank, n_gpu;                     /* n_gpu 1: virtual ranks on GPU 0 (bring-up) */
    /* layout, per pool */
    Dsv41Plane plane[2][XF_RANKS][XF_MAX_PLANES];
    uint32_t  n_planes[2], page_bytes[2], capacity[2];
    /* device resources per rank */
    void     *code[XF_RANKS];                    /* per GPU */
    Dsv41Seg *segs[XF_RANKS];                    /* [XF_BATCHES][seg_cap] */
    Dsv41SegCopyArgs *args[XF_RANKS];            /* [XF_BATCHES] */
    uint32_t *counter[XF_RANKS];
    uint64_t *done[XF_RANKS];                    /* host-visible (coherent) */
    uint32_t  seg_cap;
    /* batches */
    uint32_t  open;                              /* ring index of the open batch */
    uint32_t  n_seg[XF_RANKS];                   /* segments of the open batch per rank */
    uint64_t  open_bytes;                        /* bytes of the open batch */
    uint64_t  open_last;                         /* last ticket of the open batch, 0 = empty */
    uint64_t  slot_ticket[XF_BATCHES];           /* published ticket of each flushed ring slot */
    uint64_t  slot_bytes[XF_BATCHES];
    uint64_t  next_ticket;                       /* last ticket handed out */
    uint64_t  inflight_bytes, max_inflight_bytes;
    uint64_t  refused;
    uint32_t  d2h_ordinal[2];                    /* per pool: rotates the D2H plane owners */
} Dsv41KvXfer;

/* allocate per-rank descriptors / args / counters (VRAM) and done words (coherent host), copy the blob.
 * seg_cap: segments per batch per rank. 0 or negative (*why). */
int dsv41_kv_xfer_init(Dsv41KvXfer *x, int n_gpu, const uint8_t *blob, uint64_t blob_bytes, uint32_t seg_cap,
                       uint64_t max_inflight_bytes, const char **why);
/* describe pool (0 full, 1 SWA): n planes per rank (same bytes_per_page on every rank), capacity pages */
int dsv41_kv_xfer_pool(Dsv41KvXfer *x, uint32_t pool, uint32_t n, const Dsv41Plane planes[][XF_MAX_PLANES],
                       uint32_t capacity);

uint64_t dsv41_kv_copy_submit(void *ctx, uint32_t dir, uint32_t pool, uint32_t hbm_pid, uint64_t host_addr);
uint64_t dsv41_kv_copy_done(void *ctx);
/* enqueue the open batch on every rank (no kick); returns the number of launches (0 = nothing open) */
uint32_t dsv41_kv_xfer_flush(Dsv41KvXfer *x);
/* idle drain: flush + doorbells, for when no step will run (only blocked restores or demotes remain,
 * 04:57); the scheduler calls it before polling copy_done */
uint32_t dsv41_kv_xfer_kick(Dsv41KvXfer *x);
/* rank that copies plane p of the next D2H page of pool (exposed for tests) */
static inline int dsv41_kv_xfer_d2h_rank(const Dsv41KvXfer *x, uint32_t pool, uint32_t p) {
    return (int)(((p >> 1) + x->d2h_ordinal[pool]) % (uint32_t)x->n_rank);
}
#endif
