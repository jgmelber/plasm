// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Each (slot, ring position) names a distinct destination per KV head and plane.
#include <assert.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t u32;
extern u32 sv_cb_df_ctx_idx[4096], record[4];
extern uint64_t sv_cb_df_ctx_meta[4096];
extern u32 append_rows(u32 slot, u32 pos, u32 start, u32 count, u32 n_ctx, uint64_t draft);

static void check_batch(u32 pos, u32 first, u32 second) {
    const u32 slots[] = {63, 5};
    const u32 starts[] = {pos, pos + 31};
    const u32 counts[] = {first, second};
    unsigned char seen[64][2048] = {{0}};
    u32 total = 0;
    assert(first + second <= 4096);
    memset(record, 0, sizeof record);
    memset(sv_cb_df_ctx_idx, 0xff, sizeof sv_cb_df_ctx_idx);
    memset(sv_cb_df_ctx_meta, 0xff, sizeof sv_cb_df_ctx_meta);
    for (u32 i = 0; i < 2 && counts[i]; ++i) {
        total = append_rows(slots[i], starts[i], i ? first : 0, counts[i], total, 1);
        assert(record[0] == i + 1 && record[1] == slots[i]);
        assert(record[2] == starts[i] && record[3] == starts[i] + counts[i]);
    }

    assert(total <= first + second);
    for (u32 j = 0; j < total; ++j) {
        u32 slot = sv_cb_df_ctx_meta[j] >> 32;
        u32 addr = sv_cb_df_ctx_meta[j] & 2047;
        assert(slot < 64 && !seen[slot][addr]);
        seen[slot][addr] = 1;
    }
    u32 row = 0;
    for (u32 i = 0; i < 2; ++i) {
        u32 keep = counts[i] < 2048 ? counts[i] : 2048;
        for (u32 k = counts[i] - keep; k < counts[i]; ++k) {
            uint64_t meta = ((uint64_t)slots[i] << 32) | (starts[i] + k);
            assert(row < total && sv_cb_df_ctx_meta[row] == meta);
            assert(sv_cb_df_ctx_idx[row] == (i ? first : 0) + k);
            ++row;
        }
    }
    assert(row == total);
    if (row < 4096) {
        assert(sv_cb_df_ctx_idx[row] == UINT32_MAX);
        assert(sv_cb_df_ctx_meta[row] == UINT64_MAX);
    }
}

int main(void) {
    const u32 starts[] = {0, 1, 2047, 2048, 2064, 374800, 1048576};
    const u32 counts[] = {1, 2047, 2048, 2049, 4096};
    assert(append_rows(0, 16, 0, 4096, 0, 0) == 0 && record[0] == 0);
    for (u32 i = 0; i < sizeof starts / sizeof *starts; ++i) {
        for (u32 j = 0; j < sizeof counts / sizeof *counts; ++j) {
            check_batch(starts[i], counts[j], 0);
            check_batch(starts[i], counts[j], 4096 - counts[j]);
        }
        check_batch(starts[i], 13, 3001);
        check_batch(starts[i], 3001, 13);
    }
    return 0;
}
