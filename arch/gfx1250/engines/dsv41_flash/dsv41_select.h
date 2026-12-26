// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_SELECT_H
#define DSV41_SELECT_H

// Each workgroup reduces an ordered tile to k winners. The optional
// 512-lane variant fits an entire reindex row in a single workgroup.
#ifdef DSV41_SELECT_WIDE
#define DSV41_SELECT_THREADS 512
#else
#define DSV41_SELECT_THREADS 256
#endif
// Use SELECT_BLOCKS for layer 20 maxima and SELECT_LIFT for reindex scans.
// A merge task reads prior scores and IDs in order, with neither flag set.
enum {
    DSV41_SELECT_BLOCKS = 1u,  // scores contain n block maxima, pin last
    DSV41_SELECT_LIFT = 2u,    // ids maps compact block index to logical block
    DSV41_SELECT_PHYSICAL = 4u, // root emits a compact OPUS row list
    DSV41_SELECT_RATIO2 = 8u,   // eight compressed rows per physical page
    DSV41_SELECT_TILE = 32u*DSV41_SELECT_THREADS
};
#if defined(__AMDGCN__)
#define DSV41_GLOBAL __attribute__((address_space(1)))
#else
#define DSV41_GLOBAL
#endif

typedef struct {
    const unsigned DSV41_GLOBAL *scores;   // finite float32, align 16 B, pad n to four
    const unsigned DSV41_GLOBAL *ids;      // null means dense, else increasing IDs
    unsigned DSV41_GLOBAL *values_out;     // optional, required for intermediate levels
    unsigned DSV41_GLOBAL *ids_out;        // [workgroups,k], -1 padded, optional for PHYSICAL
    unsigned DSV41_GLOBAL *mapped_out;     // candidate root group IDs or compact OPUS rows
    const unsigned DSV41_GLOBAL *pids;     // retained full page table, required with mapped_out
    unsigned n;               // live input count, excludes padding
    unsigned k;               // 512 or 2048
    unsigned flags;
    unsigned reserved;
} Dsv41SelectTask;

typedef struct {
    const Dsv41SelectTask *tasks;
    unsigned shift;           // tile bits in the low part of group x
    unsigned mask;
} Dsv41SelectArgs;
#if !defined(__AMDGCN__)
#include <stdint.h>
/* Validate the launch record on the host. Data arrays may be device-only.
 * The caller is responsible for finite input scores and live page refs. */
static inline int dsv41_select_valid(const Dsv41SelectTask *a) {
    if (!a || (a->k!=512 && a->k!=2048) || a->n>1048576u || (a->flags&~15u)) return 0;
    const unsigned f=a->flags;
    if ((f&DSV41_SELECT_BLOCKS) && (a->k!=2048 || (f&DSV41_SELECT_LIFT))) return 0;
    if ((f&DSV41_SELECT_LIFT) && (a->k!=512 || (a->n && !a->ids))) return 0;
    if ((f&DSV41_SELECT_RATIO2) && !(f&DSV41_SELECT_PHYSICAL)) return 0;
    if (a->n>DSV41_SELECT_TILE && (!a->values_out || a->mapped_out)) return 0;
    if (a->n && (a->n>a->k || a->values_out) && (!a->scores || ((uintptr_t)a->scores&15))) return 0;
    if (a->mapped_out && a->n && !a->pids) return 0;
    if (f&DSV41_SELECT_PHYSICAL)
        return a->k==512 && a->n<=DSV41_SELECT_TILE && a->mapped_out!=0;
    return a->ids_out && (!a->mapped_out || a->k==2048);
}
#endif
typedef char dsv41_sel_size[(sizeof(Dsv41SelectTask)==64)?1:-1];
typedef char dsv41_sel_args_size[(sizeof(Dsv41SelectArgs)==16)?1:-1];
#endif
