/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU test (fake kfd) of the DSv4.1 KV memory layout: plane geometry, owner sharing,
 * disjoint allocations, bindings, offload tables accepted by dsv41_kv_xfer_pool, sizing.
 *   test_kvmem BLOB_DIR...
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_kvmem.h"
#include "fake_kfd.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

static Dsv41Engine e;
static Dsv41EngineText x;
static Dsv41KvMem m;
static Dsv41KvXfer xf;

typedef struct { uint64_t a, n; } Reg;
static int cmp(const void *p, const void *q) { const Reg *a = p, *b = q; return a->a < b->a ? -1 : a->a > b->a; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s BLOB_DIR...\n", argv[0]); return 2; }
    const char *why = "";
    const int kv4 = getenv("DSV41_KV4") != NULL;       /* FP4 compressed rows: 256 + 32 B instead of 512 + 16 */
    if (kv4) { dsv41_kernels_use_kv4(1); printf("kvmem: kv4 on\n"); }
    const uint64_t CR = kv4 ? 256 : 512, CS = kv4 ? 32 : 16, FULL_PAGE = kv4 ? 14240 : 23840;
    if (dsv41_engine_init(&e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE, 4096, (const char *const *)argv + 1, 1, &why)) {
        printf("engine init: %s\nKVMEM_FAIL\n", why); return 1;
    }
    const uint32_t FP = 96, SP = 80, SLOTS = 64;
    CHECK(dsv41_kvmem_init(&m, &e, &x, (uint32_t)INT32_MAX, SP, SLOTS, &why) < 0, "huge full pool accepted");
    CHECK(dsv41_kvmem_init(&m, &e, &x, FP, 0, SLOTS, &why) < 0, "empty SWA pool accepted");
    CHECK(dsv41_kvmem_init(NULL, &e, &x, FP, SP, SLOTS, &why) < 0, "NULL kvmem accepted");
    if (dsv41_kvmem_init(&m, &e, &x, FP, SP, SLOTS, &why)) { printf("kvmem: %s\nKVMEM_FAIL\n", why); return 1; }
    CHECK(m.bytes_per_rank == dsv41_kvmem_bytes(FP, SP, SLOTS), "byte count %llu vs %llu", (unsigned long long)m.bytes_per_rank,
          (unsigned long long)dsv41_kvmem_bytes(FP, SP, SLOTS));
    uint64_t fb = 0, sb = 0;
    for (uint32_t p = 0; p < m.n_full; ++p) fb += m.full[0][p].bytes_per_page;
    for (uint32_t p = 0; p < m.n_swa; ++p) sb += m.swa[0][p].bytes_per_page;
    CHECK(m.n_full == 16 && fb == FULL_PAGE, "full page %u planes %llu B vs %llu", m.n_full, (unsigned long long)fb,
          (unsigned long long)FULL_PAGE);
    CHECK(m.n_swa == 86 && sb == 363264, "SWA page %u planes %llu B", m.n_swa, (unsigned long long)sb);
    for (int r = 0; r < EN_RANKS; ++r) {
        const Dsv41Bind *b = &e.bind[r];
        for (int L = 0; L < PL_LAYERS; ++L) {
            const Dsv41Pool *p = &b->pool[L];
            CHECK(p->swa_kv && p->swa_sc && !(p->swa_kv & 255), "rank %d L%d SWA", r, L);
            if (dsv41_layer_ratio(L)) {
                const Dsv41Pool *o = &b->pool[dsv41_owner_of(L)];
                CHECK(p->comp_kv && p->comp_kv == o->comp_kv && p->comp_sc == o->comp_sc, "rank %d L%d not on its owner's pool", r, L);
            } else CHECK(!p->comp_kv && !p->comp_sc, "rank %d L%d window layer with a compressed pool", r, L);
            if (dsv41_layer_owner(L)) CHECK(p->prev_v && p->prev_g && p->prev_v != p->prev_g && !((p->prev_v | p->prev_g) & 15), "rank %d L%d tails", r, L);
            else CHECK(!p->prev_v && !p->prev_g, "rank %d L%d tail planes on a non-owner", r, L);
        }
        for (int i = 0; i < 3; ++i) CHECK(x.d[r].kv[i] == (uint64_t)(uintptr_t)m.swa_kv[r][40 + i], "rank %d DSpark bank %d", r, i);
        CHECK(x.in[r].index_k[3] == (uint64_t)(uintptr_t)m.idx_k[r][3] && x.in[r].pages == FP, "rank %d index setup", r);
        /* every region disjoint (on the rank's GPU) */
        Reg g[KM_SWA_LAYERS * 2 + KM_OWNERS * 6];
        int n = 0;
        for (int L = 0; L < KM_SWA_LAYERS; ++L) { g[n++] = (Reg){(uintptr_t)m.swa_kv[r][L], 8192ull * SP}; g[n++] = (Reg){(uintptr_t)m.swa_sc[r][L], 256ull * SP}; }
        for (int o = 0; o < KM_OWNERS; ++o) {
            const uint64_t q = o == 3 ? 16 : 8;
            g[n++] = (Reg){(uintptr_t)m.comp_kv[r][o], q * CR * FP}; g[n++] = (Reg){(uintptr_t)m.comp_sc[r][o], q * CS * FP};
            g[n++] = (Reg){(uintptr_t)m.idx_k[r][o], q * 64 * FP};    g[n++] = (Reg){(uintptr_t)m.idx_ks[r][o], q * 4 * FP};
            g[n++] = (Reg){(uintptr_t)m.prev_v[r][o], 2048ull * SLOTS}; g[n++] = (Reg){(uintptr_t)m.prev_g[r][o], 2048ull * SLOTS};
        }
        qsort(g, (size_t)n, sizeof g[0], cmp);
        int overlap = 0;
        for (int i = 1; i < n; ++i) overlap += g[i - 1].a + g[i - 1].n > g[i].a;
        CHECK(!overlap, "rank %d: %d overlapping regions", r, overlap);
    }
    /* the offload backend accepts both tables */
    xf.n_rank = EN_RANKS; xf.n_gpu = EN_RANKS; xf.seg_cap = 256;
    CHECK(dsv41_kv_xfer_pool(&xf, 0, m.n_full, (const Dsv41Plane (*)[XF_MAX_PLANES])m.full, FP) == 0, "offload full table");
    CHECK(dsv41_kv_xfer_pool(&xf, 1, m.n_swa, (const Dsv41Plane (*)[XF_MAX_PLANES])m.swa, SP) == 0, "offload SWA table");
    CHECK(xf.page_bytes[0] == FULL_PAGE && xf.page_bytes[1] == 363264, "offload page bytes");
    /* sizing: c16 at 64K context each + 2x radix cache; SWA ~ (window 8 + 1 + chunk 6) pages per request x 4 */
    const uint32_t f16 = 16 * 4096 * 3, s16 = 16 * 64;
    printf("kvmem: test %u full / %u SWA pages = %.1f MB/rank; c16 sizing %u full + %u SWA pages = %.2f GB/rank\n", FP, SP,
           m.bytes_per_rank / 1e6, f16, s16, dsv41_kvmem_bytes(f16, s16, 256) / 1e9);
    printf(fails ? "KVMEM_FAIL (%d)\n" : "KVMEM_OK\n", fails);
    return fails != 0;
}
