/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 KV memory per rank: one layout feeds the engine bindings, the index setup, the DSpark banks and
 * the KV offload plane tables.
 *
 * Page-major planes (page pid of a plane at base + pid * bytes_per_page), 16 tokens per page:
 *   SWA pool (swa_pages), per layer 0..39 and DSpark 40..42: KV 16 x 512 B = 8192, scales 16 x 16 B = 256
 *   full pool (full_pages), per owner 2, 8, 14 (ratio 2: 8 rows/page) and 20 (ratio 1: 16 rows/page):
 *     compressed KV rows x 512, compressed scales rows x 16, index K rows x 64, index K scales rows x 4
 *   Compressed ratio layers read their owner's pool: 2..7 -> 2, 8..13 -> 8, 14..19 -> 14, 20..39 -> 20.
 *   CSA2 tail planes per owner: slots x 512 f32 (value) and the same for the gate (ratio 2).
 * DSV41_KV4 (dsv41_kv4()): compressed KV rows x 256 (E2M1) and scales rows x 32 (E4M3 per 16), full page 14,240 B.
 * Offload tables: full page = 16 planes [kv, sc, k, ks] x owners 2, 8, 14, 20 (23,840 B);
 *   SWA page = 86 planes [kv, sc] x layers 0..42 (363,264 B). Data and scale planes are adjacent pairs.
 */
#ifndef DSV41_KVMEM_H
#define DSV41_KVMEM_H
#include "dsv41_engine_text.h"
#include "../offload/dsv41_kv_xfer.h"

#define KM_SWA_LAYERS 43
#define KM_OWNERS     4

typedef struct {
    uint32_t full_pages, swa_pages, slots;
    uint64_t bytes_per_rank;
    uint8_t *swa_kv[EN_RANKS][KM_SWA_LAYERS], *swa_sc[EN_RANKS][KM_SWA_LAYERS];
    uint8_t *comp_kv[EN_RANKS][KM_OWNERS], *comp_sc[EN_RANKS][KM_OWNERS];
    uint8_t *idx_k[EN_RANKS][KM_OWNERS], *idx_ks[EN_RANKS][KM_OWNERS];
    uint8_t *prev_v[EN_RANKS][KM_OWNERS], *prev_g[EN_RANKS][KM_OWNERS];
    Dsv41Plane full[EN_RANKS][XF_MAX_PLANES], swa[EN_RANKS][XF_MAX_PLANES];
    uint32_t n_full, n_swa;
} Dsv41KvMem;

static inline int dsv41_owner_of(int L) { return L >= 20 ? 20 : L >= 14 ? 14 : L >= 8 ? 8 : 2; }
static inline int dsv41_owner_index(int L) { return L == 2 ? 0 : L == 8 ? 1 : L == 14 ? 2 : L == 20 ? 3 : -1; }

/* allocate on every rank's GPU (zeroed), bind e->bind[r].pool[0..39], the DSpark banks x->d[r].kv/ks,
 * x->in[r].index_k/ks and x->in[r].pages; fill the offload plane tables */
int dsv41_kvmem_init(Dsv41KvMem *m, Dsv41Engine *e, Dsv41EngineText *x, uint32_t full_pages, uint32_t swa_pages,
                     uint32_t slots, const char **why);
/* device bytes per rank for a configuration (sizing before allocation) */
uint64_t dsv41_kvmem_bytes(uint32_t full_pages, uint32_t swa_pages, uint32_t slots);
#endif
