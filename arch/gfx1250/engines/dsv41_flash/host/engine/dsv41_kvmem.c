/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 KV memory per rank. See dsv41_kvmem.h.
 */
#include "dsv41_kvmem.h"

#include <string.h>

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
extern void *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);

static const int owners[KM_OWNERS] = {2, 8, 14, 20};
static uint32_t rpp(int o) { return owners[o] == 20 ? 16u : 8u; }   /* compressed rows per 16-token page */
static uint64_t pg(uint64_t b) { return (b + 4095) & ~4095ull; }

uint64_t dsv41_kvmem_bytes(uint32_t full_pages, uint32_t swa_pages, uint32_t slots) {
    uint64_t t = (uint64_t)KM_SWA_LAYERS * (pg(8192ull * swa_pages) + pg(256ull * swa_pages));
    for (int o = 0; o < KM_OWNERS; ++o)
        t += pg((uint64_t)rpp(o) * dsv41_comp_row_bytes() * full_pages) + pg((uint64_t)rpp(o) * dsv41_comp_sc_bytes() * full_pages) +
             pg((uint64_t)rpp(o) * 64 * full_pages) + pg((uint64_t)rpp(o) * 4 * full_pages) + 2 * pg(2048ull * slots);
    return t;
}

static uint8_t *take(int gpu, uint64_t n, uint64_t *sum) {
    uint8_t *p = kfd_mgpu_alloc_vram(gpu, pg(n), KFD_ALLOC_VRAM_PUBLIC);
    if (p) { memset(p, 0, pg(n)); *sum += pg(n); }
    return p;
}

int dsv41_kvmem_init(Dsv41KvMem *m, Dsv41Engine *e, Dsv41EngineText *x, uint32_t full_pages, uint32_t swa_pages,
                     uint32_t slots, const char **why) {
    if (!m || !e || !x || !why) { if (why) *why = "kvmem arguments"; return -1; }
    memset(m, 0, sizeof *m);
    /* page ids are i32 in the kernels; a slot's tail base is slot * 4 rows of 512 f32 */
    if (!full_pages || !swa_pages || !slots || full_pages > INT32_MAX / 16 || swa_pages > INT32_MAX / 16 ||
        slots > (1u << 20) || e->n_rank < 1 || e->n_rank > EN_RANKS) { *why = "kvmem config"; return -1; }
    m->full_pages = full_pages; m->swa_pages = swa_pages; m->slots = slots;
    for (int r = 0; r < e->n_rank; ++r) {
        const int g = dsv41_engine_gpu(e, r);
        uint64_t sum = 0;
        for (int L = 0; L < KM_SWA_LAYERS; ++L) {
            m->swa_kv[r][L] = take(g, 8192ull * swa_pages, &sum);
            m->swa_sc[r][L] = take(g, 256ull * swa_pages, &sum);
            if (!m->swa_kv[r][L] || !m->swa_sc[r][L]) { *why = "SWA pool alloc"; return -2; }
        }
        for (int o = 0; o < KM_OWNERS; ++o) {
            const uint64_t n = (uint64_t)rpp(o) * full_pages;
            m->comp_kv[r][o] = take(g, n * dsv41_comp_row_bytes(), &sum); m->comp_sc[r][o] = take(g, n * dsv41_comp_sc_bytes(), &sum);
            m->idx_k[r][o] = take(g, n * 64, &sum);   m->idx_ks[r][o] = take(g, n * 4, &sum);
            m->prev_v[r][o] = take(g, 2048ull * slots, &sum); m->prev_g[r][o] = take(g, 2048ull * slots, &sum);
            if (!m->comp_kv[r][o] || !m->comp_sc[r][o] || !m->idx_k[r][o] || !m->idx_ks[r][o] || !m->prev_v[r][o] || !m->prev_g[r][o]) {
                *why = "full pool alloc"; return -2;
            }
        }
        m->bytes_per_rank = sum;
        /* bindings */
        Dsv41Bind *b = &e->bind[r];
        for (int L = 0; L < PL_LAYERS; ++L) {
            Dsv41Pool *p = &b->pool[L];
            memset(p, 0, sizeof *p);
            p->swa_kv = (uint64_t)(uintptr_t)m->swa_kv[r][L];
            p->swa_sc = (uint64_t)(uintptr_t)m->swa_sc[r][L];
            if (dsv41_layer_ratio(L)) {
                const int o = dsv41_owner_index(dsv41_owner_of(L));
                p->comp_kv = (uint64_t)(uintptr_t)m->comp_kv[r][o];
                p->comp_sc = (uint64_t)(uintptr_t)m->comp_sc[r][o];
            }
            if (dsv41_layer_owner(L)) {
                const int o = dsv41_owner_index(L);
                p->prev_v = (uint64_t)(uintptr_t)m->prev_v[r][o];
                p->prev_g = (uint64_t)(uintptr_t)m->prev_g[r][o];
            }
        }
        for (int i = 0; i < 3; ++i) {
            x->d[r].kv[i] = (uint64_t)(uintptr_t)m->swa_kv[r][40 + i];
            x->d[r].ks[i] = (uint64_t)(uintptr_t)m->swa_sc[r][40 + i];
        }
        for (int o = 0; o < KM_OWNERS; ++o) {
            x->in[r].index_k[o] = (uint64_t)(uintptr_t)m->idx_k[r][o];
            x->in[r].index_ks[o] = (uint64_t)(uintptr_t)m->idx_ks[r][o];
        }
        x->in[r].pages = full_pages;
        /* offload tables */
        uint32_t n = 0;
        for (int o = 0; o < KM_OWNERS; ++o) {
            const uint32_t q = rpp(o);
            m->full[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->comp_kv[r][o], q * dsv41_comp_row_bytes(), 0};
            m->full[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->comp_sc[r][o], q * dsv41_comp_sc_bytes(), 0};
            m->full[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->idx_k[r][o], q * 64, 0};
            m->full[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->idx_ks[r][o], q * 4, 0};
        }
        m->n_full = n;
        n = 0;
        for (int L = 0; L < KM_SWA_LAYERS; ++L) {
            m->swa[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->swa_kv[r][L], 8192, 0};
            m->swa[r][n++] = (Dsv41Plane){(uint64_t)(uintptr_t)m->swa_sc[r][L], 256, 0};
        }
        m->n_swa = n;
    }
    return 0;
}
