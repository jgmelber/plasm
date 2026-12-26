// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_index.h"

static int valid(const Dsv41IndexView *v) {
    return v && (v->ratio==1 || v->ratio==2) &&
           v->capacity<=(UINT32_C(1)<<(27+v->ratio)) && (!v->n_keys || v->pids) &&
           (uint64_t)v->n_keys*v->ratio <= (uint64_t)v->n_pages*16;
}

static inline uint32_t group_id(const Dsv41IndexView *v, uint32_t block) {
    /* A ratio-one page holds two 8-key groups, a ratio-two page one. */
    uint32_t shift = 2-v->ratio;
    uint32_t pid = v->pids[block >> shift];
    if (pid >= v->capacity) return UINT32_MAX;
    return (pid << shift) + (block & shift);
}

int dsv41_index_tiles(const Dsv41IndexView *v, uint32_t first, uint32_t count,
                      Dsv41IndexTile *tiles, uint8_t *direct) {
    if (!valid(v) || (count && !tiles)) return -1;
    uint32_t limit = (v->n_keys >> 6) + !!(v->n_keys & 63);
    if (first > limit || count > limit-first) return -1;
    /* fast path (no direct flags): full tiles are a straight copy of the page table, ratio 2 one group
     * per page, ratio 1 two (2p, 2p+1); an OR-reduction replaces the per-entry branch, so it vectorizes.
     * Same output and the same -1 on a page at or above capacity as the loop below. */
    uint32_t full = direct ? 0 : (v->n_keys >> 6) > first ? (v->n_keys >> 6) - first : 0;
    if (full > count) full = count;
    if (full) {
        uint32_t bad = 0;
        if (v->ratio == 2) {
            const uint32_t *src = v->pids + ((uint64_t)first << 3);
            uint32_t *dst = (uint32_t *)tiles;   /* the tile array as flat u32 */
            for (uint32_t k = 0; k < full * 8; ++k) { const uint32_t p = src[k]; bad |= p >= v->capacity; dst[k] = p; }
        } else {
            const uint32_t *src = v->pids + ((uint64_t)first << 2);
            uint32_t *dst = (uint32_t *)tiles;   /* the tile array as flat u32 */
            for (uint32_t k = 0; k < full * 4; ++k) {
                const uint32_t p = src[k]; bad |= p >= v->capacity; dst[2 * k] = p << 1; dst[2 * k + 1] = (p << 1) + 1;
            }
        }
        if (bad) return -1;
        tiles += full; first += full; count -= full;
    }
    for (uint32_t i=0;i<count;i++) {
        uint32_t left = v->n_keys - ((first+i)<<6);
        uint32_t block = (first+i)<<3;
        uint32_t linear = left >= 64;
        for (uint32_t j=0;j<8;j++) {
            /* Duplicate a valid group in unused lanes. Even a masked load
             * must never reference the next logical page past the tail. */
            uint32_t g = left>j*8 ? group_id(v,block+j) : tiles[i].gid[0];
            if (g==UINT32_MAX) return -1;
            tiles[i].gid[j]=g;
            linear &= g==tiles[i].gid[0]+j;
        }
        if (direct) direct[i]=(uint8_t)linear;
    }
    return 0;
}

int dsv41_index_candidates(const Dsv41IndexView *v, const uint32_t *blocks,
                           uint32_t count, Dsv41IndexTile *tiles) {
    if (!valid(v) || v->ratio!=1 || count>2048 || (count && (!blocks || !tiles))) return -1;
    uint32_t limit = (v->n_keys >> 3) + !!(v->n_keys & 7);
    if (count>limit) return -1;
    for (uint32_t i=0;i<count;i++) {
        if (blocks[i]>=limit) return -1;
        uint32_t g=group_id(v,blocks[i]);
        if (g==UINT32_MAX) return -1;
        tiles[i>>3].gid[i&7]=g;
    }
    for (uint32_t i=count;i&7;i++) tiles[i>>3].gid[i&7]=tiles[i>>3].gid[0];
    return 0;
}
