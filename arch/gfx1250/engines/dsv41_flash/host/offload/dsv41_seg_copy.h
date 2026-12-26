/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 KV offload copy kernel ABI (Plasm own source: kernels/offload/dsv41_seg_copy.cpp).
 *
 * One launch copies a list of byte segments (HBM page planes <-> packed host pages) and then publishes
 * its ticket: grid = max(n_segs, 1) workgroups of 256 lanes; workgroup s copies segment s; the last
 * workgroup to finish (counter, self-resetting) stores *done = ticket with SYSTEM-scope release, after
 * every workgroup's stores were released at SYSTEM scope. Host memory is coherent GTT
 * (kfd_mgpu_alloc_shared); the launch goes through kfd_mgpu_enqueue_sys.
 */
#ifndef DSV41_SEG_COPY_H
#define DSV41_SEG_COPY_H
#include <stdint.h>

typedef struct {
    uint64_t src, dst;     /* byte addresses; 16-byte aligned with bytes % 16 == 0 uses 16-byte moves */
    uint32_t bytes;
    uint32_t _pad;
} Dsv41Seg;                /* 24 bytes */

typedef struct {
    const Dsv41Seg *segs;  /* [n_segs], device-readable */
    uint32_t       *counter;   /* one u32, zero before the first launch; reset by the kernel */
    uint64_t       *done;      /* host-visible u64: highest completed ticket */
    uint64_t        ticket;
    uint32_t        n_segs;    /* 0: no copy, only publish the ticket (grid 1) */
    uint32_t        _pad;
} Dsv41SegCopyArgs;        /* 40 bytes */

#ifdef __cplusplus
static_assert(sizeof(Dsv41Seg) == 24, "seg");
static_assert(sizeof(Dsv41SegCopyArgs) == 40, "args");
#else
_Static_assert(sizeof(Dsv41Seg) == 24, "seg");
_Static_assert(sizeof(Dsv41SegCopyArgs) == 40, "args");
#endif
#endif
