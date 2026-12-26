// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

static int ref_valid(const Dsv41IndexView *v) {
    return v && (v->ratio==1 || v->ratio==2) &&
           v->capacity<=(UINT32_C(1)<<(27+v->ratio)) && (!v->n_keys || v->pids) &&
           (uint64_t)v->n_keys*v->ratio <= (uint64_t)v->n_pages*16;
}

static inline uint32_t ref_group_id(const Dsv41IndexView *v, uint32_t block) {
    /* A ratio-one page holds two 8-key groups, a ratio-two page one. */
    uint32_t shift = 2-v->ratio;
    uint32_t pid = v->pids[block >> shift];
    if (pid >= v->capacity) return UINT32_MAX;
    return (pid << shift) + (block & shift);
}

int ref_index_tiles(const Dsv41IndexView *v, uint32_t first, uint32_t count,
                      Dsv41IndexTile *tiles, uint8_t *direct) {
    if (!ref_valid(v) || (count && !tiles)) return -1;
    uint32_t limit = (v->n_keys >> 6) + !!(v->n_keys & 63);
    if (first > limit || count > limit-first) return -1;
    for (uint32_t i=0;i<count;i++) {
        uint32_t left = v->n_keys - ((first+i)<<6);
        uint32_t block = (first+i)<<3;
        uint32_t linear = left >= 64;
        for (uint32_t j=0;j<8;j++) {
            /* Duplicate a valid group in unused lanes. Even a masked load
             * must never reference the next logical page past the tail. */
            uint32_t g = left>j*8 ? ref_group_id(v,block+j) : tiles[i].gid[0];
            if (g==UINT32_MAX) return -1;
            tiles[i].gid[j]=g;
            linear &= g==tiles[i].gid[0]+j;
        }
        if (direct) direct[i]=(uint8_t)linear;
    }
    return 0;
}

int ref_index_candidates(const Dsv41IndexView *v, const uint32_t *blocks,
                           uint32_t count, Dsv41IndexTile *tiles) {
    if (!ref_valid(v) || v->ratio!=1 || count>2048 || (count && (!blocks || !tiles))) return -1;
    uint32_t limit = (v->n_keys >> 3) + !!(v->n_keys & 7);
    if (count>limit) return -1;
    for (uint32_t i=0;i<count;i++) {
        if (blocks[i]>=limit) return -1;
        uint32_t g=ref_group_id(v,blocks[i]);
        if (g==UINT32_MAX) return -1;
        tiles[i>>3].gid[i&7]=g;
    }
    for (uint32_t i=count;i&7;i++) tiles[i>>3].gid[i&7]=tiles[i>>3].gid[0];
    return 0;
}
