// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Hash of every plan M = 1..96 for all flag combinations (+ DSpark seed / verify appends) and of the
 * arena layout: the M <= 96 plans must not change when big (M > 96) steps are added. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../dsv41_step_plan.h"
static uint64_t h = 1469598103934665603ull;
static void mix(const void *p, size_t n) { const uint8_t *b = p; while (n--) { h ^= *b++; h *= 1099511628211ull; } }
static Dsv41Plan P;
int main(void) {
    for (uint32_t f = 0; f < 64; ++f)
        for (uint32_t M = 1; M <= 96; ++M) {
            for (int d = 0; d < 3; ++d) {
                memset(&P, 0, sizeof P);
                int rc = dsv41_plan_step(&P, M, f);
                if (!rc && d) {
                    const uint32_t b = M < 16 ? M : 16;
                    rc = 1000 + dsv41_append_draft_rows(&P, M, b, d == 1 ? 0 : (M < 6 * b ? M : 6 * b));
                }
                mix(&rc, sizeof rc);
                if (rc == 0 || rc == 1000) { mix(&P.n, sizeof P.n); mix(P.l, sizeof(P.l[0]) * P.n); mix(&P.flags, sizeof P.flags);
                    mix(&P.n_allreduce, sizeof P.n_allreduce); mix(P.zero_at_init, sizeof P.zero_at_init); }
            }
        }
    const uint32_t ms[] = {1, 6, 16, 48, 96};
    for (unsigned i = 0; i < 5; ++i) {
        Dsv41Arena a; memset(&a, 0, sizeof a);
        int rc = dsv41_arena_init(&a, ms[i], dsv41_moe_tasks_bound(ms[i]));
        mix(&rc, sizeof rc); mix(&a, sizeof a);
    }
    for (int k = 0; k <= K_SEED_HEAD; ++k) {   /* the kernels that exist before big steps */ mix(&dsv41_kernels[k].block, 4); mix(&dsv41_kernels[k].lds, 4); mix(&dsv41_kernels[k].karg_size, 4); }
    printf("PLAN_HASH %016llx\n", (unsigned long long)h);
    return 0;
}
