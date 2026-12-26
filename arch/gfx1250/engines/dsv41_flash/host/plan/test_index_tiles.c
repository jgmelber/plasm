// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* dsv41_index_tiles (vectorizable full-tile fast path) vs the original loop (ref_index_tiles.inc, a
 * renamed copy of the pre-change file): same return code, same tiles, same direct flags. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsv41_index.h"
#include "ref_index_tiles.inc"
static uint64_t st = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(uint32_t n) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (uint32_t)(st % n); }
int main(void) {
    enum { PAGES = 20000 };
    static uint32_t pids[PAGES];
    static Dsv41IndexTile a[8192], b[8192];
    static uint8_t da[8192], db[8192];
    unsigned ok = 0, err = 0, fails = 0;
    for (int t = 0; t < 200000 && fails < 5; ++t) {
        const uint32_t ratio = 1 + (t & 1), n_pages = 1 + rnd(t % 7 == 0 ? PAGES : 300);
        const uint32_t cap = 1000 + rnd(100000);
        for (uint32_t i = 0; i < n_pages; ++i) pids[i] = rnd(cap);
        if (t % 5 == 0) pids[rnd(n_pages)] = cap + rnd(3);            /* one page out of range */
        if (t % 11 == 0) { const uint32_t s = rnd(cap - 600); for (uint32_t i = 0; i < n_pages; ++i) pids[i] = s + i % 500; }
        const uint32_t max_keys = n_pages * 16 / ratio, n_keys = rnd(max_keys + 1);
        Dsv41IndexView v = {pids, n_pages, cap, n_keys, ratio};
        const uint32_t limit = (n_keys >> 6) + !!(n_keys & 63);
        uint32_t first = rnd(limit + 2), count = rnd(limit + 2);
        if (count > 8192) count = 8192;
        const int use_direct = t % 3 == 0;
        memset(a, 0xab, sizeof a); memset(b, 0xab, sizeof b); memset(da, 7, sizeof da); memset(db, 7, sizeof db);
        const int ra = dsv41_index_tiles(&v, first, count, a, use_direct ? da : NULL);
        const int rb = ref_index_tiles(&v, first, count, b, use_direct ? db : NULL);
        if (ra != rb || (!ra && (memcmp(a, b, count * sizeof a[0]) || memcmp(da, db, count)))) {
            printf("FAIL trial %d ratio %u keys %u first %u count %u: rc %d vs %d\n", t, ratio, n_keys, first, count, ra, rb);
            ++fails; continue;
        }
        if (ra) ++err; else ++ok;
    }
    if (fails || ok < 10000 || err < 10000) { printf("INDEX_TILES_FAIL (%u fails, %u ok, %u rejected)\n", fails, ok, err); return 1; }
    printf("INDEX_TILES_OK 200000 trials (%u ok, %u rejected)\n", ok, err);
    return 0;
}
