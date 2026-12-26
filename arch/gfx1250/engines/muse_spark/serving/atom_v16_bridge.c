/*
 * SPDX-License-Identifier: MIT
 * Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * atom_v16_bridge.c — Freestanding Zero-Libc C11 Bridge for comb_v16_cand
 * ATOM Q8 Full-Attention Integration on 4x gfx1250 SPX (TP4/EP4).
 *
 * Adapted from AITER / ATOM (MIT License):
 *   - aiter/csrc/py_itfs_cu/asm_pa_decode_bf16.cu (HmPsKernelArgs + hm_host_meta)
 *   - aiter/aiter/ops/attention.py                (T3b-i 256-tok KV swizzle)
 *   - ATOM/atom/models/muse_spark_ps11.py         (Muse Spark full-attn geometry)
 *
 * Compile with:
 *   -O2 -std=c11 -ffreestanding -fno-builtin -fno-tree-loop-distribute-patterns
 *   -fno-stack-protector -mno-red-zone -fno-pic -fno-pie -Wall -Wextra -Werror
 * Zero external / libc / libm / KFD / DRI symbols (nm -u must be empty).
 */
#include "atom_v16_bridge.h"

/* Exact SchedReq offsets from serving/scheduler_consts.inc */
enum {
    V16_SR_REQ_ID_OFF     = 0x00u,
    V16_SR_STATE_OFF      = 0x08u,
    V16_SR_ADMIT_STEP_OFF = 0x48u,
    V16_SR_SIZE           = 128u,
    V16_REQ_STATE_PREFILL = 2u,
    V16_REQ_STATE_DECODE  = 3u,
    V16_META_CAP          = ATOM_V16_MAX_BATCH + ATOM_V16_WORKERS /* 264 */
};

/* ============================================================================
 * Freestanding zero-libc helpers (64-bit fast loops; -fno-builtin +
 * -fno-tree-loop-distribute-patterns keeps nm -u 100% empty)
 * ============================================================================ */

typedef uint64_t __attribute__((aligned(1), may_alias)) v16_u64_u;

static void v16_zero_bytes(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t q = n >> 3;
    v16_u64_u *p64 = (v16_u64_u *)p;
    for (size_t i = 0; i < q; i++) p64[i] = 0ULL;
    for (size_t i = q << 3; i < n; i++) p[i] = 0u;
}

static void v16_copy_bytes(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t q = n >> 3;
    v16_u64_u *d64 = (v16_u64_u *)d;
    const v16_u64_u *s64 = (const v16_u64_u *)s;
    for (size_t i = 0; i < q; i++) d64[i] = s64[i];
    for (size_t i = q << 3; i < n; i++) d[i] = s[i];
}

static int v16_streq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        a++;
        b++;
    }
    return (*a == *b) ? 1 : 0;
}

static uint16_t v16_rd16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t v16_rd32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t v16_rd64(const uint8_t *p) {
    return (uint64_t)v16_rd32(p) | ((uint64_t)v16_rd32(p + 4) << 32);
}

static int64_t v16_floor_i64(double x) {
    int64_t i = (int64_t)x;
    if ((double)i > x) i--;
    return i;
}

static int64_t v16_meta_up16(int64_t x) {
    return ((x + 15) / 16) * 16;
}

/* ============================================================================
 * 1. Exact AITER Persistent Metadata Layout & Host Generator (Zero-Alloc)
 *    Bit-for-bit identical to atom_hm_meta.h / asm_pa_decode_bf16.cu
 * ============================================================================ */

typedef struct {
    int32_t worker;
    int32_t b;
    int32_t start;
    int32_t end;
} V16MetaCut;

/* Static BSS scratch for atom_v16_build_meta (single-threaded serving engine) */
static int32_t         g_m_p_lo[ATOM_V16_MAX_BATCH];
static int32_t         g_m_p_hi[ATOM_V16_MAX_BATCH];
static int32_t         g_m_p_start[ATOM_V16_MAX_BATCH + 1];
static int32_t         g_m_windptr[ATOM_V16_WORKERS + 1];
static AtomV16WorkInfo g_m_winfo[V16_META_CAP];
static int32_t         g_m_rindptr[ATOM_V16_MAX_BATCH + 1];
static int32_t         g_m_fmap[2 * ATOM_V16_MAX_BATCH];
static int32_t         g_m_pmap[V16_META_CAP];
static V16MetaCut      g_m_cuts[V16_META_CAP];
static int32_t         g_m_pieces[ATOM_V16_MAX_BATCH];
static int32_t         g_m_locs[V16_META_CAP];
static int32_t         g_m_group_of[ATOM_V16_MAX_BATCH];
static int32_t         g_m_mergers[ATOM_V16_MAX_BATCH + 1];

AtomV16MetaLayout atom_v16_meta_layout(int64_t max_batch, int64_t grid_workers) {
    const int64_t cap = max_batch + grid_workers;
    AtomV16MetaLayout l;
    v16_zero_bytes(&l, sizeof(l));
    int64_t o = 0;
    l.work_indptr        = o; o = v16_meta_up16(o + grid_workers + 1);
    l.work_info          = o; o = v16_meta_up16(o + 8 * cap);
    l.reduce_indptr      = o; o = v16_meta_up16(o + max_batch + 1);
    l.reduce_final_map   = o; o = v16_meta_up16(o + 2 * max_batch);
    l.reduce_partial_map = o; o = v16_meta_up16(o + cap);
    l.request_table      = o; o = v16_meta_up16(o + 4 * max_batch);
    l.records            = o; o = v16_meta_up16(o + ATOM_V16_RECORD_DWORDS * grid_workers);
    l.kv_indptr          = o; o = v16_meta_up16(o + max_batch + 1);
    l.info               = o;
    l.total              = o + ATOM_V16_INFO_WORDS;
    return l;
}

int32_t atom_v16_build_meta(int32_t *buf,
                            const int32_t *context_lens,
                            int32_t batch,
                            int32_t q_len,
                            int32_t window_left,
                            int32_t workers,
                            int32_t max_batch,
                            int32_t grid_workers,
                            AtomV16MetaStats *out_stats) {
    if (!buf || !context_lens ||
        batch < 1 || batch > max_batch || max_batch > (int32_t)ATOM_V16_MAX_BATCH ||
        workers < 1 || workers > grid_workers || grid_workers > (int32_t)ATOM_V16_WORKERS ||
        (q_len != 1 && q_len != 8)) {
        return 0;
    }

    const AtomV16MetaLayout L = atom_v16_meta_layout(max_batch, grid_workers);
    const int32_t cap = max_batch + grid_workers;
    const double item_pages = 16.0; /* exact AITER default used in atom_attn_unit */

    /* 1. make_pages */
    g_m_p_start[0] = 0;
    int64_t total_chunks = 0;
    int64_t end = 0;
    for (int32_t b = 0; b < batch; b++) {
        if (context_lens[b] < q_len) return 0;
        int64_t first = 0;
        if (window_left >= 0) {
            int64_t tmp = (int64_t)context_lens[b] - q_len - window_left;
            if (tmp > 0) first = tmp / ATOM_V16_CHUNK_TOKS;
        }
        g_m_p_lo[b] = (int32_t)(end + first);
        g_m_p_hi[b] = (int32_t)(end + ((int64_t)context_lens[b] + ATOM_V16_CHUNK_TOKS - 1) / ATOM_V16_CHUNK_TOKS);
        end += (((int64_t)context_lens[b] + ATOM_V16_PAGE_TOKS - 1) / ATOM_V16_PAGE_TOKS) * ATOM_V16_CHUNKS_PER_PG;
        if (end > 0x3FFFFFFFLL) return 0;
        g_m_p_start[b + 1] = (int32_t)end;
        total_chunks += (g_m_p_hi[b] - g_m_p_lo[b]);
    }

    /* 2. make_serial */
    for (int32_t i = 0; i <= workers; i++) g_m_windptr[i] = 0;
    for (int32_t i = 0; i <= batch; i++)   g_m_rindptr[i] = 0;

    const int32_t average      = (int32_t)(total_chunks / workers);
    const int32_t reminder     = (int32_t)(total_chunks % workers);
    const int32_t q_head_range = ATOM_V16_GQA << 16;
    int32_t cid = 0, num_works = 0, last_reduce = 0, groups = 0, fmap_len = 0, pmap_len = 0;
    int32_t cur = 0, block = 0, n_split = 0, kv_begin = g_m_p_lo[0], kv_end = g_m_p_hi[0], partial = 0;

    while (cid < workers) {
        int32_t payload = (cid < reminder) ? (average + 1) : average;
        while (cur < batch) {
            const int32_t remain = kv_end - kv_begin - block;
            if (payload >= remain) {
                if (n_split > 0) {
                    const int32_t splits = n_split + 1;
                    AtomV16WorkInfo w;
                    v16_zero_bytes(&w, sizeof(w));
                    w.batch_idx      = cur;
                    w.partial_qo_loc = partial;
                    w.qo_start       = cur * q_len;
                    w.qo_end         = w.qo_start + q_len;
                    w.kv_start       = kv_begin + block;
                    w.kv_end         = (w.kv_start + remain < kv_end) ? (w.kv_start + remain) : kv_end;
                    w.q_head_range   = q_head_range;
                    g_m_winfo[num_works++] = w;

                    g_m_rindptr[groups + 1] = last_reduce + splits;
                    g_m_fmap[fmap_len++] = w.qo_start;
                    g_m_fmap[fmap_len++] = w.qo_end;
                    for (int32_t s = 0; s < splits; s++) {
                        g_m_pmap[pmap_len++] = partial - (n_split - s) * q_len;
                    }
                    partial += q_len;
                    last_reduce += splits;
                    groups++;
                } else {
                    AtomV16WorkInfo w;
                    v16_zero_bytes(&w, sizeof(w));
                    w.batch_idx      = cur;
                    w.partial_qo_loc = -1;
                    w.qo_start       = cur * q_len;
                    w.qo_end         = w.qo_start + q_len;
                    w.kv_start       = kv_begin + block;
                    w.kv_end         = (w.kv_start + remain < kv_end) ? (w.kv_start + remain) : kv_end;
                    w.q_head_range   = q_head_range;
                    g_m_winfo[num_works++] = w;
                }
                payload -= remain;
                if (++cur < batch) {
                    kv_begin = g_m_p_lo[cur];
                    kv_end   = g_m_p_hi[cur];
                    block    = 0;
                    n_split  = 0;
                }
            } else {
                if (payload > 0) {
                    AtomV16WorkInfo w;
                    v16_zero_bytes(&w, sizeof(w));
                    w.batch_idx      = cur;
                    w.partial_qo_loc = partial;
                    w.qo_start       = cur * q_len;
                    w.qo_end         = w.qo_start + q_len;
                    w.kv_start       = kv_begin + block;
                    w.kv_end         = (w.kv_start + payload < kv_end) ? (w.kv_start + payload) : kv_end;
                    w.q_head_range   = q_head_range;
                    g_m_winfo[num_works++] = w;
                    partial += q_len;
                    block += payload;
                    n_split++;
                }
                break;
            }
        }
        g_m_windptr[cid + 1] = num_works;
        cid++;
        if (cur == batch) break;
    }
    for (int32_t i = cid; i <= workers; i++) g_m_windptr[i] = num_works;
    for (int32_t i = groups; i <= batch; i++) g_m_rindptr[i] = last_reduce;
    int32_t split_rows = partial;

    /* Balanced fill for multi-batch (exact bit-for-bit match with atom_hm_meta.h) */
    int32_t balanced = 0;
    if (batch > 1 && item_pages > 0.0) {
        double worst_serial = 0.0;
        for (int32_t w = 0; w < workers; w++) {
            double cost = 0.0;
            for (int32_t i = g_m_windptr[w]; i < g_m_windptr[w + 1]; i++) {
                cost += (double)(g_m_winfo[i].kv_end - g_m_winfo[i].kv_start) +
                        ((i > g_m_windptr[w]) ? item_pages : 0.0);
            }
            if (cost > worst_serial) worst_serial = cost;
        }
        double lo = (double)total_chunks / (double)workers;
        double hi = lo + item_pages * (double)batch + 2.0;
        for (int it = 0; it < 48; it++) {
            double mid = 0.5 * (lo + hi);
            int32_t b = 0, at = g_m_p_lo[0];
            for (int32_t w = 0; w < workers && b < batch; w++) {
                double left = mid;
                int first = 1;
                while (b < batch) {
                    if (!first) left -= item_pages;
                    int64_t allow = v16_floor_i64(left + 1e-9);
                    int64_t rem   = (int64_t)(g_m_p_hi[b] - at);
                    int32_t take  = (int32_t)((rem < allow) ? rem : allow);
                    if (take <= 0) break;
                    left -= (double)take;
                    at   += take;
                    first = 0;
                    if (at < g_m_p_hi[b]) break;
                    if (++b < batch) at = g_m_p_lo[b];
                }
            }
            if (b == batch) hi = mid; else lo = mid;
        }
        int32_t n_cuts = 0, b = 0, at = g_m_p_lo[0];
        for (int32_t w = 0; w < workers && b < batch; w++) {
            double left = hi;
            int first = 1;
            while (b < batch) {
                if (!first) left -= item_pages;
                int64_t allow = v16_floor_i64(left + 1e-9);
                int64_t rem   = (int64_t)(g_m_p_hi[b] - at);
                int32_t take  = (int32_t)((rem < allow) ? rem : allow);
                if (take <= 0) break;
                if (n_cuts < cap) {
                    g_m_cuts[n_cuts].worker = w;
                    g_m_cuts[n_cuts].b      = b;
                    g_m_cuts[n_cuts].start  = at;
                    g_m_cuts[n_cuts].end    = at + take;
                    n_cuts++;
                }
                left -= (double)take;
                at   += take;
                first = 0;
                if (at < g_m_p_hi[b]) break;
                if (++b < batch) at = g_m_p_lo[b];
            }
        }
        if (b == batch && hi < worst_serial) {
            for (int32_t i = 0; i < batch; i++) g_m_pieces[i] = 0;
            for (int32_t i = 0; i < n_cuts; i++) g_m_pieces[g_m_cuts[i].b]++;
            for (int32_t i = 0; i <= workers; i++) g_m_windptr[i] = 0;
            for (int32_t i = 0; i <= batch; i++)   g_m_rindptr[i] = 0;
            num_works = 0; fmap_len = 0; pmap_len = 0;
            int32_t b_part = 0, b_grp = 0, b_last_red = 0, n_locs = 0;
            for (int32_t i = 0; i < n_cuts; i++) {
                AtomV16WorkInfo w;
                v16_zero_bytes(&w, sizeof(w));
                w.batch_idx      = g_m_cuts[i].b;
                w.qo_start       = g_m_cuts[i].b * q_len;
                w.qo_end         = w.qo_start + q_len;
                w.kv_start       = g_m_cuts[i].start;
                w.kv_end         = g_m_cuts[i].end;
                w.q_head_range   = q_head_range;
                w.partial_qo_loc = (g_m_pieces[g_m_cuts[i].b] > 1) ? b_part : -1;
                if (g_m_pieces[g_m_cuts[i].b] > 1) {
                    g_m_locs[n_locs++] = b_part;
                    b_part += q_len;
                    if (g_m_cuts[i].end == g_m_p_hi[g_m_cuts[i].b]) {
                        g_m_fmap[fmap_len++] = w.qo_start;
                        g_m_fmap[fmap_len++] = w.qo_end;
                        for (int32_t li = 0; li < n_locs; li++) g_m_pmap[pmap_len++] = g_m_locs[li];
                        b_last_red += n_locs;
                        g_m_rindptr[++b_grp] = b_last_red;
                        n_locs = 0;
                    }
                }
                g_m_winfo[num_works++] = w;
                g_m_windptr[g_m_cuts[i].worker + 1] = i + 1;
            }
            for (int32_t w = 1; w <= workers; w++) {
                if (g_m_windptr[w] < g_m_windptr[w - 1]) g_m_windptr[w] = g_m_windptr[w - 1];
            }
            for (int32_t g = b_grp + 1; g <= batch; g++) g_m_rindptr[g] = b_last_red;
            groups     = b_grp;
            split_rows = b_part;
            balanced   = 1;
        }
    }

    /* 3. Reduce group & merger counts */
    for (int32_t b = 0; b < batch; b++) g_m_group_of[b] = -1;
    for (int32_t g = 0; g <= groups; g++) g_m_mergers[g] = 0;
    for (int32_t g = 0; g < groups; g++) {
        if (g_m_rindptr[g + 1] > g_m_rindptr[g]) {
            g_m_group_of[g_m_fmap[2 * g] / q_len] = g;
        }
    }
    int32_t max_items = 0, max_deferred = 0, active_workers = 0;
    for (int32_t w = 0; w < workers; w++) {
        int32_t cnt = g_m_windptr[w + 1] - g_m_windptr[w];
        if (cnt > 0) active_workers++;
        if (cnt > max_items) max_items = cnt;
        int32_t deferred = 0;
        for (int32_t i = g_m_windptr[w]; i + 1 < g_m_windptr[w + 1]; i++) {
            deferred += (g_m_winfo[i].partial_qo_loc >= 0) ? 1 : 0;
        }
        if (deferred > max_deferred) max_deferred = deferred;
        int32_t last = g_m_windptr[w + 1] - 1;
        if (last >= g_m_windptr[w] && g_m_winfo[last].partial_qo_loc >= 0) {
            g_m_mergers[g_m_group_of[g_m_winfo[last].batch_idx]]++;
        }
    }
    int32_t max_pieces = 0, all_mergers = 1;
    for (int32_t g = 0; g < groups; g++) {
        int32_t pc = g_m_rindptr[g + 1] - g_m_rindptr[g];
        if (pc > max_pieces) max_pieces = pc;
        all_mergers &= (g_m_mergers[g] > 0);
    }

    /* 4. Pack into contiguous metadata buffer matching AtomV16MetaLayout */
    v16_zero_bytes(buf, (size_t)L.total * sizeof(int32_t));
    int32_t *w_indptr = buf + L.work_indptr;
    int32_t *w_info   = buf + L.work_info;
    int32_t *r_indptr = buf + L.reduce_indptr;
    int32_t *f_map    = buf + L.reduce_final_map;
    int32_t *p_map    = buf + L.reduce_partial_map;
    int32_t *table    = buf + L.request_table;
    int32_t *records  = buf + L.records;
    int32_t *kv_ip    = buf + L.kv_indptr;
    int32_t *dev_info = buf + L.info;

    v16_copy_bytes(w_indptr, g_m_windptr, (size_t)(workers + 1) * sizeof(int32_t));
    for (int32_t w = workers + 1; w <= grid_workers; w++) w_indptr[w] = g_m_windptr[workers];
    v16_copy_bytes(w_info, g_m_winfo, (size_t)num_works * sizeof(AtomV16WorkInfo));
    v16_copy_bytes(r_indptr, g_m_rindptr, (size_t)(batch + 1) * sizeof(int32_t));
    for (int32_t b = batch + 1; b <= max_batch; b++) r_indptr[b] = g_m_rindptr[batch];
    v16_copy_bytes(f_map, g_m_fmap, (size_t)fmap_len * sizeof(int32_t));
    v16_copy_bytes(p_map, g_m_pmap, (size_t)pmap_len * sizeof(int32_t));

    for (int32_t b = 0; b < batch; b++) {
        int32_t g = g_m_group_of[b];
        table[4 * b + 0] = g;
        if (g >= 0) {
            table[4 * b + 1] = g_m_rindptr[g + 1] - g_m_rindptr[g];
            table[4 * b + 2] = g_m_rindptr[g];
            table[4 * b + 3] = g_m_mergers[g];
        }
    }
    for (int32_t w = 0; w < grid_workers; w++) {
        int32_t *d = records + (size_t)ATOM_V16_RECORD_DWORDS * (size_t)w;
        int32_t one = w_indptr[w];
        d[8] = one;
        d[9] = w_indptr[w + 1];
        if (d[9] > one) {
            const AtomV16WorkInfo *item = &g_m_winfo[one];
            v16_copy_bytes(d, item, sizeof(AtomV16WorkInfo));
            d[10] = g_m_p_start[item->batch_idx];
            d[11] = context_lens[item->batch_idx];
        }
    }
    v16_copy_bytes(kv_ip, g_m_p_start, (size_t)(batch + 1) * sizeof(int32_t));
    for (int32_t b = batch + 1; b <= max_batch; b++) kv_ip[b] = g_m_p_start[batch];

    dev_info[0] = 0;
    dev_info[1] = split_rows;
    dev_info[2] = num_works;
    dev_info[3] = groups;
    dev_info[4] = max_items;
    dev_info[5] = balanced;

    if (out_stats) {
        out_stats->num_items            = num_works;
        out_stats->split_rows           = split_rows;
        out_stats->groups               = groups;
        out_stats->partial_map_len      = pmap_len;
        out_stats->max_pieces           = max_pieces;
        out_stats->wait_ok              = (all_mergers && max_deferred <= 1) ? 1 : 0;
        out_stats->max_items_per_worker = max_items;
        out_stats->balanced             = balanced;
        out_stats->total_chunks         = (int32_t)total_chunks;
        out_stats->active_workers       = active_workers;
    }
    return 1;
}

/* ============================================================================
 * 2. AMDGPU ELF64 Code-Object (.co) PT_LOAD Parser & Mapper
 * ============================================================================ */

int32_t atom_v16_co_parse(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out) {
    if (!co || co_len < 64ULL || !out) return 0;
    v16_zero_bytes(out, sizeof(*out));

    if (co[0] != 0x7Fu || co[1] != 'E' || co[2] != 'L' || co[3] != 'F') return 0;
    if (co[4] != 2u || co[5] != 1u || co[6] != 1u) return 0;
    if (co[7] != 64u) return 0;
    if (v16_rd16(co + 16) != 3u) return 0;   /* ET_DYN */
    if (v16_rd16(co + 18) != 224u) return 0; /* EM_AMDGPU */

    const uint64_t e_phoff     = v16_rd64(co + 32);
    const uint64_t e_shoff     = v16_rd64(co + 40);
    const uint16_t e_phentsize = v16_rd16(co + 54);
    const uint16_t e_phnum     = v16_rd16(co + 56);
    const uint16_t e_shentsize = v16_rd16(co + 58);
    const uint16_t e_shnum     = v16_rd16(co + 60);
    const uint16_t e_shstrndx  = v16_rd16(co + 62);

    if (e_phentsize != 56u || e_shentsize != 64u || e_shstrndx >= e_shnum) return 0;
    if (e_phoff + (uint64_t)e_phnum * 56ULL > co_len) return 0;
    if (e_shoff + (uint64_t)e_shnum * 64ULL > co_len) return 0;

    for (uint16_t i = 0; i < e_phnum; i++) {
        const uint8_t *ph = co + e_phoff + (uint64_t)i * 56ULL;
        if (v16_rd32(ph + 0) != 1u) continue; /* PT_LOAD */
        if (out->n_loads >= ATOM_V16_ELF_MAX_LOADS) return 0;
        AtomV16ElfLoadSeg s;
        v16_zero_bytes(&s, sizeof(s));
        s.p_flags  = v16_rd32(ph + 4);
        s.p_offset = v16_rd64(ph + 8);
        s.p_vaddr  = v16_rd64(ph + 16);
        s.p_filesz = v16_rd64(ph + 32);
        s.p_memsz  = v16_rd64(ph + 40);
        if (s.p_offset + s.p_filesz > co_len || s.p_filesz > s.p_memsz) return 0;
        out->loads[out->n_loads++] = s;
        if (s.p_vaddr + s.p_memsz > out->mem_extent) {
            out->mem_extent = s.p_vaddr + s.p_memsz;
        }
    }
    if (out->n_loads == 0u || out->mem_extent == 0ULL) return 0;

    const uint8_t *shstr_hdr = co + e_shoff + (uint64_t)e_shstrndx * 64ULL;
    const uint64_t shstr_off = v16_rd64(shstr_hdr + 24);
    const uint64_t shstr_sz  = v16_rd64(shstr_hdr + 32);
    if (shstr_off + shstr_sz > co_len) return 0;
    const char *shstr = (const char *)(co + shstr_off);

    uint64_t kd_file_off = 0, kd_sz = 0;
    int found_rodata = 0, found_text = 0;
    for (uint16_t i = 0; i < e_shnum; i++) {
        const uint8_t *sh = co + e_shoff + (uint64_t)i * 64ULL;
        const uint32_t sh_name = v16_rd32(sh + 0);
        const uint32_t sh_type = v16_rd32(sh + 4);
        const uint64_t sh_addr = v16_rd64(sh + 16);
        const uint64_t sh_off  = v16_rd64(sh + 24);
        const uint64_t sh_size = v16_rd64(sh + 32);
        if (sh_type == 4u || sh_type == 9u) return 0; /* 0 relocations allowed */
        if (sh_name >= shstr_sz) return 0;
        const char *name = shstr + sh_name;
        if (v16_streq(name, ".rodata")) {
            out->kd_vaddr = sh_addr;
            kd_file_off   = sh_off;
            kd_sz         = sh_size;
            found_rodata  = 1;
        } else if (v16_streq(name, ".text")) {
            out->text_vaddr = sh_addr;
            out->text_size  = sh_size;
            found_text      = 1;
        }
    }
    if (!found_rodata || !found_text || kd_sz != 64ULL || kd_file_off + 64ULL > co_len) return 0;
    if ((out->kd_vaddr & 63ULL) != 0ULL || (out->text_vaddr & 255ULL) != 0ULL) return 0;

    const uint8_t *kd = co + kd_file_off;
    out->group_seg_fixed = v16_rd32(kd + 0x00);
    out->priv_seg_fixed  = v16_rd32(kd + 0x04);
    out->kernarg_size    = v16_rd32(kd + 0x08);
    out->entry_byte_off  = (int64_t)v16_rd64(kd + 0x10);
    out->rsrc3           = v16_rd32(kd + 0x2C);
    out->rsrc1           = v16_rd32(kd + 0x30);
    out->rsrc2           = v16_rd32(kd + 0x34);
    out->kernel_props    = v16_rd16(kd + 0x38);
    out->kernarg_preload = v16_rd16(kd + 0x3A);

    if (out->group_seg_fixed != 0u) return 0;
    if (out->priv_seg_fixed  != 0u) return 0;
    if (out->kernarg_size    != (uint32_t)sizeof(AtomV16HmPsKernelArgs)) return 0;
    if (out->kd_vaddr + (uint64_t)out->entry_byte_off != out->text_vaddr) return 0;
    if (out->rsrc3           != 0x00000FF0u) return 0;
    if (out->rsrc1           != 0xC00C001Fu) return 0;
    if (out->rsrc2           != 0x00001384u) return 0;
    if (out->kernel_props    != 0x0408u) return 0;
    if (out->kernarg_preload != 0u) return 0;
    return 1;
}

int32_t atom_v16_co_map(const uint8_t *co, uint64_t co_len, const AtomV16CoInfo *info,
                        uint8_t *vram_base, uint64_t vram_size) {
    if (!co || !info || !vram_base || info->n_loads == 0u || info->mem_extent > vram_size) {
        return 0;
    }
    v16_zero_bytes(vram_base, (size_t)info->mem_extent);
    for (uint32_t i = 0; i < info->n_loads; i++) {
        const AtomV16ElfLoadSeg *s = &info->loads[i];
        if (s->p_offset + s->p_filesz > co_len) return 0;
        if (s->p_vaddr + s->p_memsz > vram_size) return 0;
        if (s->p_filesz > 0ULL) {
            v16_copy_bytes(vram_base + s->p_vaddr, co + s->p_offset, (size_t)s->p_filesz);
        }
    }
    return 1;
}

/* ============================================================================
 * 3. ATOM 256-Token KV Pool Allocator & Preemption-Safe Slot Lifecycle
 * ============================================================================ */

enum {
    V16_SLOT_EMPTY     = 0u,
    V16_SLOT_ACTIVE    = 1u,
    V16_SLOT_OPTED_OUT = 2u
};

typedef struct {
    uint32_t state;
    uint32_t pages_alloc;
    uint64_t req_id;
    uint64_t admit_step;
} V16AtomSlot;

static uint32_t    g_pool_pages = 0;
static uint32_t    g_free_top   = 0;
static uint32_t   *g_bt_host    = (uint32_t *)0;
static uint32_t    g_free_stack[ATOM_V16_MAX_POOL_PAGES];
static V16AtomSlot g_slots[ATOM_V16_MAX_REQS];

static void v16_clear_bt_row(uint32_t req_slot) {
    if (!g_bt_host || req_slot >= ATOM_V16_MAX_REQS) return;
    uint32_t *row = g_bt_host + (size_t)req_slot * ATOM_V16_MAX_PAGES_REQ;
    for (uint32_t i = 0; i < ATOM_V16_MAX_PAGES_REQ; i++) {
        row[i] = ATOM_V16_RADIX_NULL;
    }
}

void atom_v16_pool_init(uint32_t pool_pages, uint32_t *bt_host_64x4160) {
    if (pool_pages > ATOM_V16_MAX_POOL_PAGES) pool_pages = ATOM_V16_MAX_POOL_PAGES;
    g_pool_pages = pool_pages;
    g_bt_host    = bt_host_64x4160;
    atom_v16_pool_reset();
}

void atom_v16_pool_reset(void) {
    g_free_top = g_pool_pages;
    for (uint32_t i = 0; i < g_pool_pages; i++) {
        /* Pop order: 0, 1, 2, ... */
        g_free_stack[i] = g_pool_pages - 1u - i;
    }
    for (uint32_t s = 0; s < ATOM_V16_MAX_REQS; s++) {
        g_slots[s].state       = V16_SLOT_EMPTY;
        g_slots[s].pages_alloc = 0u;
        g_slots[s].req_id      = 0ULL;
        g_slots[s].admit_step  = 0ULL;
        v16_clear_bt_row(s);
    }
}

void atom_v16_release_slot(uint32_t req_slot) {
    if (req_slot >= ATOM_V16_MAX_REQS) return;
    V16AtomSlot *st = &g_slots[req_slot];
    if (st->state == V16_SLOT_ACTIVE && st->pages_alloc > 0u && g_bt_host) {
        uint32_t *row = g_bt_host + (size_t)req_slot * ATOM_V16_MAX_PAGES_REQ;
        for (uint32_t p = 0; p < st->pages_alloc; p++) {
            uint32_t pg = row[p];
            row[p] = ATOM_V16_RADIX_NULL;
            if (pg < g_pool_pages && g_free_top < g_pool_pages) {
                g_free_stack[g_free_top++] = pg;
            }
        }
    }
    st->state       = V16_SLOT_EMPTY;
    st->pages_alloc = 0u;
    st->req_id      = 0ULL;
    st->admit_step  = 0ULL;
}

void atom_v16_reap_slots(const uint8_t *sched_reqs_base, uint32_t max_reqs) {
    if (!sched_reqs_base || g_pool_pages == 0u) return;
    if (max_reqs > ATOM_V16_MAX_REQS) max_reqs = ATOM_V16_MAX_REQS;
    for (uint32_t s = 0; s < max_reqs; s++) {
        V16AtomSlot *st = &g_slots[s];
        if (st->state == V16_SLOT_EMPTY) continue;
        const uint8_t *sr = sched_reqs_base + (size_t)s * V16_SR_SIZE;
        const uint32_t sr_state = v16_rd32(sr + V16_SR_STATE_OFF);
        const uint64_t sr_id    = v16_rd64(sr + V16_SR_REQ_ID_OFF);
        const uint64_t sr_admit = v16_rd64(sr + V16_SR_ADMIT_STEP_OFF);
        if ((sr_state != V16_REQ_STATE_PREFILL && sr_state != V16_REQ_STATE_DECODE) ||
            sr_id != st->req_id || sr_admit != st->admit_step) {
            atom_v16_release_slot(s);
        }
    }
}

int32_t atom_v16_sync_slot(uint32_t req_slot, uint64_t req_id, uint64_t admit_step,
                           uint32_t target_toks, uint32_t radix_hit_pages,
                           uint32_t *out_need_repack_p16) {
    if (out_need_repack_p16) *out_need_repack_p16 = 0u;
    if (req_slot >= ATOM_V16_MAX_REQS || !g_bt_host || g_pool_pages == 0u) return 0;

    V16AtomSlot *st = &g_slots[req_slot];

    /* Detect new request OR same-call preemption + re-admission (admit_step bumped!) */
    if (st->state != V16_SLOT_EMPTY &&
        (st->req_id != req_id || st->admit_step != admit_step)) {
        atom_v16_release_slot(req_slot);
    }

    if (st->state == V16_SLOT_OPTED_OUT) {
        return 0;
    }

    uint32_t need_pages = (target_toks + ATOM_V16_PAGE_TOKS - 1u) / ATOM_V16_PAGE_TOKS;
    if (radix_hit_pages > 0u) {
        uint32_t hit_p256 = (radix_hit_pages + 15u) / 16u;
        if (hit_p256 > need_pages) need_pages = hit_p256;
    }
    if (need_pages == 0u) need_pages = 1u;
    if (need_pages > ATOM_V16_MAX_PAGES_REQ) {
        atom_v16_release_slot(req_slot);
        st->state      = V16_SLOT_OPTED_OUT;
        st->req_id     = req_id;
        st->admit_step = admit_step;
        return 0;
    }

    uint32_t *row = g_bt_host + (size_t)req_slot * ATOM_V16_MAX_PAGES_REQ;

    if (st->state == V16_SLOT_EMPTY) {
        if (need_pages > g_free_top) {
            st->state      = V16_SLOT_OPTED_OUT;
            st->req_id     = req_id;
            st->admit_step = admit_step;
            return 0;
        }
        for (uint32_t p = 0; p < need_pages; p++) {
            row[p] = g_free_stack[--g_free_top];
        }
        st->state       = V16_SLOT_ACTIVE;
        st->pages_alloc = need_pages;
        st->req_id      = req_id;
        st->admit_step  = admit_step;
        if (out_need_repack_p16) *out_need_repack_p16 = radix_hit_pages;
        return 1;
    }

    /* st->state == V16_SLOT_ACTIVE with matching (req_id, admit_step) */
    if (need_pages > st->pages_alloc) {
        uint32_t delta = need_pages - st->pages_alloc;
        if (delta > g_free_top) {
            /* Graceful mid-request OOM opt-out: release pages & fall back to v15 */
            atom_v16_release_slot(req_slot);
            st->state      = V16_SLOT_OPTED_OUT;
            st->req_id     = req_id;
            st->admit_step = admit_step;
            return 0;
        }
        for (uint32_t p = st->pages_alloc; p < need_pages; p++) {
            row[p] = g_free_stack[--g_free_top];
        }
        st->pages_alloc = need_pages;
    }
    return 1;
}

uint32_t atom_v16_pool_free_count(void) {
    return g_free_top;
}

uint32_t atom_v16_pool_alloc_count(void) {
    return (g_pool_pages >= g_free_top) ? (g_pool_pages - g_free_top) : 0u;
}

uint32_t atom_v16_slot_is_valid(uint32_t req_slot) {
    if (req_slot >= ATOM_V16_MAX_REQS) return 0u;
    return (g_slots[req_slot].state == V16_SLOT_ACTIVE) ? 1u : 0u;
}

uint32_t atom_v16_slot_pages_alloc(uint32_t req_slot) {
    if (req_slot >= ATOM_V16_MAX_REQS) return 0u;
    return (g_slots[req_slot].state == V16_SLOT_ACTIVE) ? g_slots[req_slot].pages_alloc : 0u;
}

uint32_t atom_v16_any_slot_active_in_tiles(const AtomV16TileDesc *tiles, uint32_t n_tiles) {
    if (!tiles || n_tiles == 0u || !g_bt_host || g_pool_pages == 0u) return 0u;
    for (uint32_t i = 0; i < n_tiles; i++) {
        uint32_t s = tiles[i].req_slot;
        if (s < ATOM_V16_MAX_REQS && g_slots[s].state == V16_SLOT_ACTIVE) {
            return 1u;
        }
    }
    return 0u;
}

/* ============================================================================
 * 4. Per-Step Dispatch Planner, Kernarg Filler, & 16-Layer Status Verifier
 * ============================================================================ */

int32_t atom_v16_plan_step(const AtomV16PlanIn *in, AtomV16PlanOut *out) {
    if (!out) return 0;
    v16_zero_bytes(out, sizeof(*out));
    if (!in || !in->tiles || !in->meta_dst || !in->ctx_lens_dst || !in->kv_indices_dst) {
        return 0;
    }
    if (!in->atom_full_en || in->sticky_off || in->n_gpus != 4u || !in->fp8_kv_en || !g_bt_host) {
        return 0;
    }

    uint32_t max_b = in->max_batch;
    if (max_b == 0u) max_b = 1u;
    if (max_b > ATOM_V16_MAX_BATCH) max_b = ATOM_V16_MAX_BATCH;

    /* Pure decode/verify Q8 batch: n_tiles in [1..max_b], n_decode_reqs == n_tiles, M == n_tiles * 8 */
    if (in->n_tiles == 0u || in->n_tiles > max_b) return 0;
    if (in->n_decode_reqs != (uint64_t)in->n_tiles) return 0;
    if (in->M != in->n_tiles * ATOM_V16_Q_LEN) return 0;

    const uint32_t eff_min_kv = (in->min_kv < ATOM_V16_Q_LEN) ? ATOM_V16_Q_LEN : in->min_kv;
    const uint32_t batch = in->n_tiles;
    uint32_t kv_idx_pos = 0u;

    for (uint32_t b = 0; b < batch; b++) {
        const AtomV16TileDesc *td = &in->tiles[b];
        if (td->tile_m != ATOM_V16_Q_LEN) return 0;
        if (td->tok_offset != b * ATOM_V16_Q_LEN) return 0;
        if (td->req_slot >= ATOM_V16_MAX_REQS) return 0;
        const V16AtomSlot *st = &g_slots[td->req_slot];
        if (st->state != V16_SLOT_ACTIVE) return 0;

        /* Reject duplicate req_slot in same step */
        for (uint32_t prev = 0; prev < b; prev++) {
            if (out->req_slots[prev] == td->req_slot) return 0;
        }

        const uint32_t ctx_len = td->seq_pos + td->tile_m;
        if (ctx_len < eff_min_kv) return 0;
        const uint32_t n_p256 = (ctx_len + ATOM_V16_PAGE_TOKS - 1u) / ATOM_V16_PAGE_TOKS;
        if (n_p256 == 0u || n_p256 > st->pages_alloc || n_p256 > ATOM_V16_MAX_PAGES_REQ) {
            return 0;
        }

        const uint32_t *row = g_bt_host + (size_t)td->req_slot * ATOM_V16_MAX_PAGES_REQ;
        for (uint32_t p = 0; p < n_p256; p++) {
            const uint32_t phys = row[p];
            if (phys == ATOM_V16_RADIX_NULL || phys >= g_pool_pages) return 0;
            in->kv_indices_dst[kv_idx_pos++] = (int32_t)phys;
        }

        out->req_slots[b] = td->req_slot;
        out->ctx_lens[b]  = ctx_len;
        in->ctx_lens_dst[b] = (int32_t)ctx_len;
    }

    const AtomV16MetaLayout L = atom_v16_meta_layout(ATOM_V16_MAX_BATCH, ATOM_V16_WORKERS);
    if (!atom_v16_build_meta(in->meta_dst,
                             in->ctx_lens_dst,
                             (int32_t)batch,
                             ATOM_V16_Q_LEN,
                             -1,
                             ATOM_V16_WORKERS,
                             ATOM_V16_MAX_BATCH,
                             ATOM_V16_WORKERS,
                             &out->stats)) {
        return 0;
    }
    if (!out->stats.wait_ok || out->stats.split_rows > (int32_t)ATOM_V16_MAX_SP_ROWS) {
        return 0;
    }

    out->active         = 1u;
    out->batch          = batch;
    out->kv_indices_len = kv_idx_pos;
    out->meta_dwords    = (uint32_t)L.total;
    return 1;
}

void atom_v16_fill_ka(AtomV16HmPsKernelArgs *ka, const AtomV16KaParams *p) {
    if (!ka || !p) return;

    /* Precomputed constant layout for default (max_batch=8, grid_workers=256) */
    static const AtomV16MetaLayout k_def_layout = {
        0,    /* work_indptr */
        272,  /* work_info */
        2384, /* reduce_indptr */
        2400, /* reduce_final_map */
        2416, /* reduce_partial_map */
        2688, /* request_table */
        2720, /* records */
        6816, /* kv_indptr */
        6832, /* info */
        6864  /* total */
    };
    const int64_t mb = (p->max_batch > 0u) ? (int64_t)p->max_batch : (int64_t)ATOM_V16_MAX_BATCH;
    const AtomV16MetaLayout L = (mb == (int64_t)ATOM_V16_MAX_BATCH)
                                    ? k_def_layout
                                    : atom_v16_meta_layout(mb, ATOM_V16_WORKERS);
    const uint64_t mva = p->meta_dev_va;
    const uint32_t fl  = p->fl & 15u;

    ka->output              = p->out_bf16;
    ka->query               = p->q_fp8;
    ka->key                 = p->kv_layer_base;
    ka->value               = p->kv_layer_base + (uint64_t)ATOM_V16_V_OFFSET_B;
    ka->page_table          = 0ULL;
    ka->kv_lengths          = p->ctx_lens_va;
    ka->unused_sink         = 0ULL;
    ka->q_len               = ATOM_V16_Q_LEN;
    ka->window_left         = -1;
    ka->scales[0]           = 0.125f;
    ka->scales[1]           = 1.0f;
    ka->scales[2]           = 1.0f;
    ka->scales[3]           = 1.0f;
    ka->chunk_stride        = ATOM_V16_CHUNK_STRIDE_B;
    ka->kv_heads            = ATOM_V16_KV_HEADS;
    ka->table_stride        = 0u;
    ka->token_stride_bytes  = ATOM_V16_KV_HEADS * ATOM_V16_HEAD_DIM;             /* 256 */
    ka->query_stride_bytes  = ATOM_V16_GQA * ka->token_stride_bytes;             /* 2048 */
    ka->output_stride_bytes = 2u * ka->query_stride_bytes;                       /* 4096 */
    ka->page_stride_bytes   = ATOM_V16_PAGE_STRIDE_B;                            /* 131072 */
    ka->ring_slots          = ATOM_V16_Q8_SLOTS;                                 /* 6 */
    ka->reserved_stride     = 1u;                                                /* pipelined verify */
    ka->log2_splits         = 0u;
    ka->partial_o           = mva + (uint64_t)L.records * 4ULL;
    ka->partial_lse         = 0ULL;

    ka->kv_indptr           = mva + (uint64_t)L.kv_indptr * 4ULL;
    ka->kv_indices          = p->kv_indices_va;
    ka->work_indptr         = mva + (uint64_t)L.work_indptr * 4ULL;
    ka->work_info           = mva + (uint64_t)L.work_info * 4ULL;
    ka->split_o             = p->split_o_va;
    ka->split_lse           = p->split_lse_va;
    ka->reduce_indptr       = mva + (uint64_t)L.reduce_indptr * 4ULL;
    ka->reduce_partial_map  = mva + (uint64_t)L.reduce_partial_map * 4ULL;
    ka->request_table       = mva + (uint64_t)L.request_table * 4ULL;
    ka->counters            = p->counters_base + (uint64_t)fl * (uint64_t)(ATOM_V16_MAX_BATCH * ATOM_V16_COUNTER_BYTES);
    ka->sinks               = 0ULL;
    ka->mode                = 1u; /* wait mode: all 256 WGs resident */
    ka->timeout             = ATOM_V16_TIMEOUT_TICKS;
    ka->status              = p->status_base + (uint64_t)fl * (uint64_t)(ATOM_V16_STATUS_WORDS * 4u);
    ka->gate                = p->gate_bf16;
    ka->gate_stride         = 4096u;
    ka->eps                 = 1e-5f;
}

int32_t atom_v16_check_status_16l(const uint32_t *status_16x4) {
    if (!status_16x4) return 1;
    const volatile uint32_t *p = (const volatile uint32_t *)status_16x4;
    for (uint32_t i = 0; i < ATOM_V16_N_FULL_LAYERS * ATOM_V16_STATUS_WORDS; i++) {
        if (p[i] != 0u) return 1;
    }
    return 0;
}

int32_t atom_v16_check_clean_16l(const uint32_t *status_16x4,
                                 const uint32_t *counters_16x8x16,
                                 uint32_t batch) {
    if (atom_v16_check_status_16l(status_16x4) != 0) return 1;
    if (!counters_16x8x16) return 2;
    if (batch == 0u || batch > ATOM_V16_MAX_BATCH) batch = ATOM_V16_MAX_BATCH;
    const volatile uint32_t *c = (const volatile uint32_t *)counters_16x8x16;
    const uint32_t words_per_req = ATOM_V16_COUNTER_BYTES / 4u; /* 16 */
    const uint32_t layer_stride  = ATOM_V16_MAX_BATCH * words_per_req; /* 128 */
    const uint32_t active_words  = batch * words_per_req;
    for (uint32_t fl = 0; fl < ATOM_V16_N_FULL_LAYERS; fl++) {
        const volatile uint32_t *lc = c + (size_t)fl * layer_stride;
        for (uint32_t w = 0; w < active_words; w++) {
            if (lc[w] != 0u) return 2;
        }
    }
    return 0;
}

/*
 * Fast L1-cached coherent GTT verifier check (4 GPUs x 64 B = 256 B total).
 * Each GPU's 64 B slot holds {u32 status_or, u32 counter_or, u32 step_tag, u32 ~step_tag}.
 * Returns:
 *   0 = all 4 GPUs published fresh matching (tag, ~tag) AND status_or == 0 && counter_or == 0
 *   1 = all 4 GPUs published fresh tags, at least one GPU had status_or != 0
 *   2 = all 4 GPUs published fresh tags, status_or == 0, at least one GPU had counter_or != 0
 *   3 = missing/stale publication (tag != expected_tag || tag_inv != ~expected_tag) or null ptr
 */
int32_t atom_v16_check_gtt_16l(const uint32_t *gtt_4x16, uint32_t expected_tag) {
    if (!gtt_4x16 || expected_tag == 0u) return 3;
    const uint32_t expected_inv = ~expected_tag;
    int32_t bad_status  = 0;
    int32_t bad_counter = 0;
    for (uint32_t g = 0; g < 4u; g++) {
        const volatile uint32_t *slot = (const volatile uint32_t *)(gtt_4x16 + (size_t)g * 16u);
        const uint32_t st_or   = slot[0];
        const uint32_t ct_or   = slot[1];
        const uint32_t tag     = slot[2];
        const uint32_t tag_inv = slot[3];
        if (tag != expected_tag || tag_inv != expected_inv) {
            return 3;
        }
        if (st_or != 0u) bad_status  = 1;
        if (ct_or != 0u) bad_counter = 1;
    }
    if (bad_status)  return 1;
    if (bad_counter) return 2;
    return 0;
}

/* ============================================================================
 * 5. v16c ATOM SWA 2tg No-Preload (16-Page/Slot Injective Ring, 46 SWA Layers)
 *    100% decoupled from full-attention pool, min_kv, sticky_off, and metadata
 * ============================================================================ */

typedef struct {
    uint32_t state;
    uint32_t _pad0;
    uint64_t req_id;
    uint64_t admit_step;
} V16AtomSwaSlot;

static V16AtomSwaSlot g_swa_slots[ATOM_V16_MAX_REQS];

int32_t atom_v16_swa_co_parse(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out) {
    return atom_v16_swa_co_parse_rsrc3(co, co_len, out, 0x00000870u); /* 2tg exact */
}

/* v22: same checks, rsrc3 selects the variant: 0x870 = 2tg, 0xE50 = 1tg (both no-preload patched). */
int32_t atom_v16_swa_co_parse_rsrc3(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out,
                                    uint32_t expected_rsrc3) {
    if (expected_rsrc3 != 0x00000870u && expected_rsrc3 != 0x00000E50u) return 0;
    if (!co || co_len < 64ULL || !out) return 0;
    v16_zero_bytes(out, sizeof(*out));

    if (co[0] != 0x7Fu || co[1] != 'E' || co[2] != 'L' || co[3] != 'F') return 0;
    if (co[4] != 2u || co[5] != 1u || co[6] != 1u) return 0;
    if (co[7] != 64u) return 0;
    if (v16_rd16(co + 16) != 3u) return 0;   /* ET_DYN */
    if (v16_rd16(co + 18) != 224u) return 0; /* EM_AMDGPU */

    const uint64_t e_phoff     = v16_rd64(co + 32);
    const uint64_t e_shoff     = v16_rd64(co + 40);
    const uint16_t e_phentsize = v16_rd16(co + 54);
    const uint16_t e_phnum     = v16_rd16(co + 56);
    const uint16_t e_shentsize = v16_rd16(co + 58);
    const uint16_t e_shnum     = v16_rd16(co + 60);
    const uint16_t e_shstrndx  = v16_rd16(co + 62);

    if (e_phentsize != 56u || e_shentsize != 64u || e_shstrndx >= e_shnum) return 0;
    if (e_phoff + (uint64_t)e_phnum * 56ULL > co_len) return 0;
    if (e_shoff + (uint64_t)e_shnum * 64ULL > co_len) return 0;

    for (uint16_t i = 0; i < e_phnum; i++) {
        const uint8_t *ph = co + e_phoff + (uint64_t)i * 56ULL;
        if (v16_rd32(ph + 0) != 1u) continue; /* PT_LOAD */
        if (out->n_loads >= ATOM_V16_ELF_MAX_LOADS) return 0;
        AtomV16ElfLoadSeg s;
        v16_zero_bytes(&s, sizeof(s));
        s.p_flags  = v16_rd32(ph + 4);
        s.p_offset = v16_rd64(ph + 8);
        s.p_vaddr  = v16_rd64(ph + 16);
        s.p_filesz = v16_rd64(ph + 32);
        s.p_memsz  = v16_rd64(ph + 40);
        if (s.p_offset + s.p_filesz > co_len || s.p_filesz > s.p_memsz) return 0;
        out->loads[out->n_loads++] = s;
        if (s.p_vaddr + s.p_memsz > out->mem_extent) {
            out->mem_extent = s.p_vaddr + s.p_memsz;
        }
    }
    if (out->n_loads == 0u || out->mem_extent == 0ULL) return 0;

    const uint8_t *shstr_hdr = co + e_shoff + (uint64_t)e_shstrndx * 64ULL;
    const uint64_t shstr_off = v16_rd64(shstr_hdr + 24);
    const uint64_t shstr_sz  = v16_rd64(shstr_hdr + 32);
    if (shstr_off + shstr_sz > co_len) return 0;
    const char *shstr = (const char *)(co + shstr_off);

    uint64_t kd_file_off = 0, kd_sz = 0, text_file_off = 0;
    int found_rodata = 0, found_text = 0;
    for (uint16_t i = 0; i < e_shnum; i++) {
        const uint8_t *sh = co + e_shoff + (uint64_t)i * 64ULL;
        const uint32_t sh_name = v16_rd32(sh + 0);
        const uint32_t sh_type = v16_rd32(sh + 4);
        const uint64_t sh_addr = v16_rd64(sh + 16);
        const uint64_t sh_off  = v16_rd64(sh + 24);
        const uint64_t sh_size = v16_rd64(sh + 32);
        if (sh_type == 4u || sh_type == 9u) return 0; /* 0 relocations allowed */
        if (sh_name >= shstr_sz) return 0;
        const char *name = shstr + sh_name;
        if (v16_streq(name, ".rodata")) {
            out->kd_vaddr = sh_addr;
            kd_file_off   = sh_off;
            kd_sz         = sh_size;
            found_rodata  = 1;
        } else if (v16_streq(name, ".text")) {
            out->text_vaddr = sh_addr;
            out->text_size  = sh_size;
            text_file_off   = sh_off;
            found_text      = 1;
        }
    }
    if (!found_rodata || !found_text || kd_sz != 64ULL || kd_file_off + 64ULL > co_len) return 0;
    if (out->text_size < 52ULL || text_file_off + 52ULL > co_len) return 0;
    if ((out->kd_vaddr & 63ULL) != 0ULL || (out->text_vaddr & 255ULL) != 0ULL) return 0;

    /* Verify exact s_version + patched 48-byte no-preload prologue */
    static const uint8_t k_swa_entry[52] = {
        0x09, 0x40, 0x80, 0xB0,                                 /* s_version */
        0x01, 0xFF, 0x01, 0x8B, 0xFF, 0xFF, 0xFF, 0x01,         /* s_and_b32 s1, s1, 0x1ffffff */
        0x00, 0x68, 0x00, 0xF4, 0x00, 0x00, 0x00, 0xF8,         /* s_load_b256 s[32:39], s[0:1], 0x0 */
        0x00, 0x6A, 0x00, 0xF4, 0x20, 0x00, 0x00, 0xF8,         /* s_load_b256 s[40:47], s[0:1], 0x20 */
        0x00, 0x44, 0x00, 0xF4, 0x40, 0x00, 0x00, 0xF8,         /* s_load_b128 s[16:19], s[0:1], 0x40 */
        0x00, 0x4F, 0x00, 0xF4, 0x50, 0x00, 0x00, 0xF8,         /* s_load_b128 s[60:63], s[0:1], 0x50 */
        0x00, 0x00, 0xC7, 0xBF,                                 /* s_wait_kmcnt 0x0 */
        0x00, 0x00, 0x80, 0xBF                                  /* s_nop 0 */
    };
    const uint8_t *txt = co + text_file_off;
    for (uint32_t i = 0; i < 52u; i++) {
        if (txt[i] != k_swa_entry[i]) return 0;
    }

    const uint8_t *kd = co + kd_file_off;
    out->group_seg_fixed = v16_rd32(kd + 0x00);
    out->priv_seg_fixed  = v16_rd32(kd + 0x04);
    out->kernarg_size    = v16_rd32(kd + 0x08);
    out->entry_byte_off  = (int64_t)v16_rd64(kd + 0x10);
    out->rsrc3           = v16_rd32(kd + 0x2C);
    out->rsrc1           = v16_rd32(kd + 0x30);
    out->rsrc2           = v16_rd32(kd + 0x34);
    out->kernel_props    = v16_rd16(kd + 0x38);
    out->kernarg_preload = v16_rd16(kd + 0x3A);

    if (out->group_seg_fixed != 0u) return 0;
    if (out->priv_seg_fixed  != 0u) return 0;
    if (out->kernarg_size    != (uint32_t)sizeof(AtomV16HmSwaKernelArgs)) return 0;
    if (out->kd_vaddr + (uint64_t)out->entry_byte_off != out->text_vaddr) return 0;
    if (out->rsrc3           != expected_rsrc3) return 0; /* 2tg 0x870 / 1tg 0xE50 exact */
    if (out->rsrc1           != 0xC00C001Fu) return 0;
    if (out->rsrc2           != 0x00001384u) return 0; /* user_sgpr = 2 (no preload) */
    if (out->kernel_props    != 0x0408u) return 0;
    if (out->kernarg_preload != 0u) return 0;
    return 1;
}

void atom_v16_swa_init_bt(uint32_t *swa_bt_64x4160) {
    if (!swa_bt_64x4160) return;
    /* Static 64 x 4160 table (1,064,960 B): entry[slot * 4160 + j] = 16*slot + (j & 15) */
    v16_u64_u *dst64 = (v16_u64_u *)swa_bt_64x4160;
    size_t idx = 0;
    for (uint32_t slot = 0; slot < ATOM_V16_MAX_REQS; slot++) {
        const uint32_t base = slot << 4;
        for (uint32_t j = 0; j < ATOM_V16_MAX_PAGES_REQ; j += 2u) {
            const uint32_t e0 = base | (j & 15u);
            const uint32_t e1 = base | ((j + 1u) & 15u);
            dst64[idx++] = (uint64_t)e0 | ((uint64_t)e1 << 32);
        }
    }
}

void atom_v16_swa_reset(void) {
    for (uint32_t s = 0; s < ATOM_V16_MAX_REQS; s++) {
        g_swa_slots[s].state      = V16_SLOT_EMPTY;
        g_swa_slots[s].req_id     = 0ULL;
        g_swa_slots[s].admit_step = 0ULL;
    }
}

void atom_v16_swa_release_slot(uint32_t req_slot) {
    if (req_slot >= ATOM_V16_MAX_REQS) return;
    g_swa_slots[req_slot].state      = V16_SLOT_EMPTY;
    g_swa_slots[req_slot].req_id     = 0ULL;
    g_swa_slots[req_slot].admit_step = 0ULL;
}

void atom_v16_swa_reap_slots(const uint8_t *sched_reqs_base, uint32_t max_reqs) {
    if (!sched_reqs_base) return;
    if (max_reqs > ATOM_V16_MAX_REQS) max_reqs = ATOM_V16_MAX_REQS;
    for (uint32_t s = 0; s < max_reqs; s++) {
        V16AtomSwaSlot *st = &g_swa_slots[s];
        if (st->state == V16_SLOT_EMPTY) continue;
        const uint8_t *sr       = sched_reqs_base + (size_t)s * V16_SR_SIZE;
        const uint32_t sr_state = v16_rd32(sr + V16_SR_STATE_OFF);
        const uint64_t sr_id    = v16_rd64(sr + V16_SR_REQ_ID_OFF);
        const uint64_t sr_admit = v16_rd64(sr + V16_SR_ADMIT_STEP_OFF);
        if ((sr_state != V16_REQ_STATE_PREFILL && sr_state != V16_REQ_STATE_DECODE) ||
            sr_id != st->req_id || sr_admit != st->admit_step) {
            atom_v16_swa_release_slot(s);
        }
    }
}

/*
 * Sync a single SWA slot before Stage A3 / forward:
 *   Returns < 0 (-1): slot opted out / invalid (caller falls back to Plasm SWA9/TR)
 *   Returns 0:        slot active, no repack needed
 *   Returns > 0:      slot active, fresh Radix hit needs GPU repack:
 *                     lo32 = count_p16 (1..128), hi32 = start_p16 (max(0, H-128))
 */
int64_t atom_v16_swa_sync_slot(uint32_t req_slot, uint64_t req_id, uint64_t admit_step,
                               uint32_t target_toks, uint32_t radix_hit_pages,
                               const uint32_t *bt_swa_row) {
    if (req_slot >= ATOM_V16_MAX_REQS) return -1;
    V16AtomSwaSlot *st = &g_swa_slots[req_slot];

    /* Detect new request OR same-call preemption + re-admission */
    if (st->state != V16_SLOT_EMPTY &&
        (st->req_id != req_id || st->admit_step != admit_step)) {
        atom_v16_swa_release_slot(req_slot);
    }

    if (st->state == V16_SLOT_OPTED_OUT) {
        return -1;
    }

    const uint32_t max_toks = ATOM_V16_MAX_PAGES_REQ * ATOM_V16_PAGE_TOKS; /* 1,064,960 */
    if (target_toks > max_toks) {
        st->state      = V16_SLOT_OPTED_OUT;
        st->req_id     = req_id;
        st->admit_step = admit_step;
        return -1;
    }

    if (st->state == V16_SLOT_ACTIVE) {
        return 0; /* already synced for this (req_id, admit_step) */
    }

    /* Fresh admission (st->state == V16_SLOT_EMPTY) */
    if (radix_hit_pages > 0u) {
        const uint32_t max_p16 = ATOM_V16_MAX_PAGES_REQ * 16u; /* 66,560 */
        if (!bt_swa_row || radix_hit_pages > max_p16) {
            st->state      = V16_SLOT_OPTED_OUT;
            st->req_id     = req_id;
            st->admit_step = admit_step;
            return -1;
        }
        const uint32_t start_p16 = (radix_hit_pages > ATOM_V16_SWA_REPACK_MAX_P16)
                                       ? (radix_hit_pages - ATOM_V16_SWA_REPACK_MAX_P16)
                                       : 0u;
        const uint32_t count_p16 = radix_hit_pages - start_p16; /* 1..128 */
        for (uint32_t p = start_p16; p < radix_hit_pages; p++) {
            if (bt_swa_row[p] == ATOM_V16_RADIX_NULL) {
                st->state      = V16_SLOT_OPTED_OUT;
                st->req_id     = req_id;
                st->admit_step = admit_step;
                return -1;
            }
        }
        st->state      = V16_SLOT_ACTIVE;
        st->req_id     = req_id;
        st->admit_step = admit_step;
        return ((int64_t)start_p16 << 32) | (int64_t)count_p16;
    }

    /* Cold admission (H == 0): Stage A3 dual-writes all prefill/decode tokens directly */
    st->state      = V16_SLOT_ACTIVE;
    st->req_id     = req_id;
    st->admit_step = admit_step;
    return 0;
}

uint32_t atom_v16_swa_slot_is_valid(uint32_t req_slot) {
    if (req_slot >= ATOM_V16_MAX_REQS) return 0u;
    return (g_swa_slots[req_slot].state == V16_SLOT_ACTIVE) ? 1u : 0u;
}

uint32_t atom_v16_swa_any_slot_active_in_tiles(const AtomV16TileDesc *tiles, uint32_t n_tiles) {
    if (!tiles || n_tiles == 0u) return 0u;
    for (uint32_t i = 0; i < n_tiles; i++) {
        uint32_t s = tiles[i].req_slot;
        if (s < ATOM_V16_MAX_REQS && g_swa_slots[s].state == V16_SLOT_ACTIVE) {
            return 1u;
        }
    }
    return 0u;
}

int32_t atom_v16_swa_plan_step(const AtomV16SwaPlanIn *in, AtomV16SwaPlanOut *out) {
    if (!out) return 0;
    v16_zero_bytes(out, sizeof(*out));
    if (!in || !in->tiles || !in->ctx_lens_dst || !in->kv_indptr_dst) {
        return 0;
    }
    if (!in->atom_swa_en || in->sticky_off || in->n_gpus != 4u || !in->fp8_kv_en) {
        return 0;
    }

    uint32_t max_b = in->max_batch;
    if (max_b == 0u) max_b = 1u;
    if (max_b > ATOM_V16_SWA_MAX_BATCH) max_b = ATOM_V16_SWA_MAX_BATCH; /* v22: SWA-only cap 64 */

    /* Pure decode/verify Q8 batch: n_tiles in [1..max_b], n_decode_reqs == n_tiles, M == n_tiles * 8 */
    if (in->n_tiles == 0u || in->n_tiles > max_b) return 0;
    if (in->n_decode_reqs != (uint64_t)in->n_tiles) return 0;
    if (in->M != in->n_tiles * ATOM_V16_Q_LEN) return 0;

    const uint32_t max_toks = ATOM_V16_MAX_PAGES_REQ * ATOM_V16_PAGE_TOKS;
    const uint32_t batch    = in->n_tiles;
    for (uint32_t b = 0; b < batch; b++) {
        const AtomV16TileDesc *td = &in->tiles[b];
        if (td->tile_m != ATOM_V16_Q_LEN) return 0;
        if (td->tok_offset != b * ATOM_V16_Q_LEN) return 0;
        if (td->req_slot >= ATOM_V16_MAX_REQS) return 0;
        if (g_swa_slots[td->req_slot].state != V16_SLOT_ACTIVE) return 0;

        for (uint32_t prev = 0; prev < b; prev++) {
            if (out->req_slots[prev] == td->req_slot) return 0;
        }

        const uint32_t ctx_len = td->seq_pos + td->tile_m;
        if (ctx_len < ATOM_V16_Q_LEN || ctx_len > max_toks) return 0;

        out->req_slots[b]     = td->req_slot;
        out->ctx_lens[b]      = ctx_len;
        in->ctx_lens_dst[b]   = (int32_t)ctx_len;
        in->kv_indptr_dst[b]  = (int32_t)(td->req_slot * ATOM_V16_MAX_PAGES_REQ);
    }

    out->active = 1u;
    out->batch  = batch;
    return 1;
}

void atom_v16_swa_fill_ka(AtomV16HmSwaKernelArgs *ka, const AtomV16SwaKaParams *p) {
    if (!ka || !p) return;
    ka->output        = p->out_bf16;
    ka->query         = p->q_fp8;
    ka->kv            = p->kv_layer_base;
    ka->context_lens  = p->ctx_lens_va;
    ka->kv_indptr     = p->kv_indptr_va;
    ka->kv_indices    = p->kv_indices_va;
    ka->page_stride   = ATOM_V16_PAGE_STRIDE_B;       /* 131072 */
    ka->kv_heads      = ATOM_V16_KV_HEADS;            /* 4 */
    ka->q_len         = ATOM_V16_Q_LEN;               /* 8 */
    ka->window_left   = ATOM_V16_SWA_WIN_LEFT;        /* 2047 */
    ka->scales[0]     = 0.125f;
    ka->scales[1]     = 1.0f;
    ka->scales[2]     = 1.0f;
    ka->scales[3]     = 1.0f;
    ka->v_offset      = ATOM_V16_V_OFFSET_B;          /* 65536 */
    ka->query_stride  = ATOM_V16_Q_HEADS * ATOM_V16_HEAD_DIM;     /* 2048 */
    ka->output_stride = 2u * ka->query_stride;        /* 4096 */
    ka->batch         = p->batch;                     /* 1..ATOM_V16_SWA_MAX_BATCH */
    ka->order         = 0ULL;
    ka->reserved[0]   = 0ULL;
    ka->reserved[1]   = 0ULL;
    ka->reserved[2]   = 0ULL;
    ka->gate          = p->gate_bf16;
    ka->gate_stride   = 4096u;
    ka->eps           = 1e-5f;
}
