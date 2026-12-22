/*
 * SPDX-License-Identifier: MIT
 * Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * atom_v16_bridge.h — Freestanding Zero-Libc C11 Bridge for comb_v16_cand
 * ATOM Q8 Full-Attention Integration on 4x gfx1250 SPX (TP4/EP4).
 *
 * Adapted from AITER / ATOM (MIT License):
 *   - aiter/csrc/py_itfs_cu/asm_pa_decode_bf16.cu (HmKernelArgs/HmPsKernelArgs/metadata)
 *   - aiter/aiter/ops/attention.py                (T3b-i 256-tok KV swizzle)
 *   - ATOM/atom/models/muse_spark_ps11.py         (Muse Spark full-attn parameters)
 *
 * Linkable into BOTH:
 *   1. -static -nostdlib muse_spark_kfd (zero libc symbols, zero heap allocs)
 *   2. -DCPU_ONLY_CHECK v16_cpu_check   (zero KFD/DRI symbols, device-free bwrap)
 */
#ifndef ATOM_V16_BRIDGE_H
#define ATOM_V16_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

enum {
    ATOM_V16_HEAD_DIM       = 64,
    ATOM_V16_CHUNK_TOKS     = 64,
    ATOM_V16_PAGE_TOKS      = 256,
    ATOM_V16_CHUNKS_PER_PG  = 4,
    ATOM_V16_GQA            = 8,
    ATOM_V16_KV_HEADS       = 4,
    ATOM_V16_Q_HEADS        = 32,
    ATOM_V16_Q_LEN          = 8,
    ATOM_V16_KV_HEAD_BYTES  = ATOM_V16_PAGE_TOKS * ATOM_V16_HEAD_DIM,        /* 16384 B */
    ATOM_V16_PAGE_STRIDE_B  = 2 * ATOM_V16_KV_HEADS * ATOM_V16_KV_HEAD_BYTES,/* 131072 B */
    ATOM_V16_V_OFFSET_B     = ATOM_V16_KV_HEADS * ATOM_V16_KV_HEAD_BYTES,    /* 65536 B */
    ATOM_V16_CHUNK_STRIDE_B = ATOM_V16_CHUNK_TOKS * ATOM_V16_HEAD_DIM,       /* 4096 B */
    ATOM_V16_Q8_WAVES       = 8,
    ATOM_V16_Q8_BLOCK_X     = 32 * ATOM_V16_Q8_WAVES,                        /* 256 (Wave32) */
    ATOM_V16_Q8_SLOTS       = 6,
    ATOM_V16_Q8_LDS_BYTES   = ATOM_V16_Q8_SLOTS * 2 * ATOM_V16_CHUNK_TOKS *
                              (ATOM_V16_KV_HEADS * ATOM_V16_HEAD_DIM + 16),  /* 208896 B */
    ATOM_V16_WORKERS        = 256,
    ATOM_V16_GRID_X         = ATOM_V16_WORKERS * ATOM_V16_Q8_BLOCK_X,        /* 65536 */
    ATOM_V16_RECORD_DWORDS  = 16,
    ATOM_V16_INFO_WORDS     = 32,
    ATOM_V16_COUNTER_BYTES  = 64,
    ATOM_V16_STATUS_WORDS   = 4,
    ATOM_V16_TIMEOUT_TICKS  = 2000 * 100,                                    /* 2000 microseconds @ 100 MHz */
    ATOM_V16_N_FULL_LAYERS  = 16,
    ATOM_V16_MAX_REQS       = 64,
    ATOM_V16_MAX_PAGES_REQ  = 4160,                                          /* 4160 * 256 = 1,064,960 */
    ATOM_V16_MAX_BATCH      = 8,
    ATOM_V16_MAX_POOL_PAGES = 32768,                                         /* up to 64 GiB/GPU */
    ATOM_V16_DEF_POOL_PAGES = 8192,                                          /* 16.00 GiB/GPU safe default */
    ATOM_V16_MAX_SP_ROWS    = ATOM_V16_WORKERS * ATOM_V16_Q_LEN,             /* 2048 */
    ATOM_V16_SPLIT_O_BYTES  = ATOM_V16_MAX_SP_ROWS * ATOM_V16_Q_HEADS * ATOM_V16_HEAD_DIM * 2, /* 8 MiB */
    ATOM_V16_SPLIT_LSE_B    = ATOM_V16_MAX_SP_ROWS * ATOM_V16_Q_HEADS * 4,   /* 256 KiB */
    ATOM_V16_ELF_MAX_LOADS  = 8,
    ATOM_V16_RADIX_NULL     = 0xFFFFFFFFu,

    /* v16c ATOM SWA 2tg no-preload (16-page/slot injective ring across 46 SWA layers) */
    ATOM_V16_N_SWA_LAYERS   = 46,
    ATOM_V16_SWA_RING_PAGES = 16,                                            /* 16 * 256 = 4096 == CB_MAX_M */
    ATOM_V16_SWA_POOL_PAGES = ATOM_V16_MAX_REQS * ATOM_V16_SWA_RING_PAGES,   /* 1024 pages = 5.75 GiB / 46L */
    ATOM_V16_SWA_WINDOW_SZ  = 2048,
    ATOM_V16_SWA_WIN_LEFT   = 2047,
    ATOM_V16_SWA_WAVES      = 8,
    ATOM_V16_SWA_BLOCK_X    = 32 * ATOM_V16_SWA_WAVES,                       /* 256 */
    ATOM_V16_SWA_SLOTS      = 3,
    ATOM_V16_SWA_LDS_BYTES  = ATOM_V16_SWA_WAVES * (ATOM_V16_SWA_SLOTS * 8192), /* 196608 B */
    ATOM_V16_SWA_2TG_WGS_B1 = 2 * ATOM_V16_KV_HEADS,                         /* 8 WGs at B=1 */
    ATOM_V16_SWA_REPACK_MAX_P16 = 128,                                       /* 128 * 16 = 2048 tokens */
    /* v22: SWA-only batch cap (FULL ABI keeps ATOM_V16_MAX_BATCH = 8). 64 = c=64 (M = 512). */
    ATOM_V16_SWA_MAX_BATCH  = 64
};

/* Exact 136 B HmKernelArgs + 120 B extension = 256 B AtomHmPsKernelArgs */
typedef struct {
    uint64_t output;               /* 0x00 BF16 O [batch*q_len, 32, 64] */
    uint64_t query;                /* 0x08 FP8 Q  [batch*q_len, 32, 64] */
    uint64_t key;                  /* 0x10 K base = kv_cache[:, 0] */
    uint64_t value;                /* 0x18 V base = key + 65536 */
    uint64_t page_table;           /* 0x20 unused by ps (0) */
    uint64_t kv_lengths;           /* 0x28 int32 [batch] context_lens */
    uint64_t unused_sink;          /* 0x30 0 */
    uint32_t q_len;                /* 0x38 8 */
    int32_t  window_left;          /* 0x3C -1 (full attention) */
    float    scales[4];            /* 0x40 softmax=0.125, q=1, k=1, v=1 */
    uint32_t chunk_stride;         /* 0x50 4096 */
    uint32_t kv_heads;             /* 0x54 4 */
    uint32_t table_stride;         /* 0x58 0 */
    uint32_t query_stride_bytes;   /* 0x5C 2048 */
    uint32_t output_stride_bytes;  /* 0x60 4096 */
    uint32_t page_stride_bytes;    /* 0x64 131072 */
    uint32_t token_stride_bytes;   /* 0x68 256 */
    uint32_t ring_slots;           /* 0x6C 6 */
    uint32_t reserved_stride;      /* 0x70 1 */
    uint32_t log2_splits;          /* 0x74 0 */
    uint64_t partial_o;            /* 0x78 records ptr (int32 [256, 16]) */
    uint64_t partial_lse;          /* 0x80 0 */
    /* Extension (+0x88..+0xFF) */
    uint64_t kv_indptr;            /* 0x88 int32 [batch+1] */
    uint64_t kv_indices;           /* 0x90 int32 [num_256_pages] */
    uint64_t work_indptr;          /* 0x98 int32 [workers+1] */
    uint64_t work_info;            /* 0xA0 AtomV16WorkInfo [batch+workers] */
    uint64_t split_o;              /* 0xA8 fp16 [2048, 32, 64] */
    uint64_t split_lse;            /* 0xB0 fp32 [2048, 32] */
    uint64_t reduce_indptr;        /* 0xB8 int32 [batch+1] */
    uint64_t reduce_partial_map;   /* 0xC0 int32 [batch+workers] */
    uint64_t request_table;        /* 0xC8 int32 [batch, 4] */
    uint64_t counters;             /* 0xD0 64 B per request (per full layer) */
    uint64_t sinks;                /* 0xD8 0 */
    uint32_t mode;                 /* 0xE0 1 = wait mode */
    uint32_t timeout;              /* 0xE4 200000 ticks @ 100 MHz */
    uint64_t status;               /* 0xE8 uint32 [4] status words (per full layer) */
    uint64_t gate;                 /* 0xF0 bf16 [M, 32, 64] */
    uint32_t gate_stride;          /* 0xF8 4096 */
    float    eps;                  /* 0xFC 1e-5f */
} AtomV16HmPsKernelArgs;

_Static_assert(sizeof(AtomV16HmPsKernelArgs) == 256, "AtomV16HmPsKernelArgs must be 256 B");
_Static_assert(offsetof(AtomV16HmPsKernelArgs, kv_indptr) == 0x88 &&
               offsetof(AtomV16HmPsKernelArgs, counters)  == 0xD0 &&
               offsetof(AtomV16HmPsKernelArgs, status)    == 0xE8 &&
               offsetof(AtomV16HmPsKernelArgs, gate)      == 0xF0 &&
               offsetof(AtomV16HmPsKernelArgs, eps)       == 0xFC,
               "AtomV16HmPsKernelArgs offsets");

typedef struct {
    int32_t batch_idx;
    int32_t partial_qo_loc;
    int32_t qo_start;
    int32_t qo_end;
    int32_t kv_start;
    int32_t kv_end;
    int32_t kv_offset;
    int32_t q_head_range;
} AtomV16WorkInfo;

_Static_assert(sizeof(AtomV16WorkInfo) == 32, "AtomV16WorkInfo must be 32 B");

typedef struct {
    int64_t work_indptr;
    int64_t work_info;
    int64_t reduce_indptr;
    int64_t reduce_final_map;
    int64_t reduce_partial_map;
    int64_t request_table;
    int64_t records;
    int64_t kv_indptr;
    int64_t info;
    int64_t total;
} AtomV16MetaLayout;

typedef struct {
    int32_t num_items;
    int32_t split_rows;
    int32_t groups;
    int32_t partial_map_len;
    int32_t max_pieces;
    int32_t wait_ok;
    int32_t max_items_per_worker;
    int32_t balanced;
    int32_t total_chunks;
    int32_t active_workers;
} AtomV16MetaStats;

typedef struct {
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint32_t p_flags;
    uint32_t _pad;
} AtomV16ElfLoadSeg;

typedef struct {
    uint32_t          n_loads;
    uint32_t          _pad0;
    AtomV16ElfLoadSeg loads[ATOM_V16_ELF_MAX_LOADS];
    uint64_t          mem_extent;
    uint64_t          kd_vaddr;
    uint64_t          text_vaddr;
    uint64_t          text_size;
    uint32_t          group_seg_fixed;
    uint32_t          priv_seg_fixed;
    uint32_t          kernarg_size;
    uint32_t          _pad1;
    int64_t           entry_byte_off;
    uint32_t          rsrc3;
    uint32_t          rsrc1;
    uint32_t          rsrc2;
    uint16_t          kernel_props;
    uint16_t          kernarg_preload;
} AtomV16CoInfo;

_Static_assert(sizeof(AtomV16ElfLoadSeg) == 40, "AtomV16ElfLoadSeg must be 40 B");
_Static_assert(offsetof(AtomV16CoInfo, mem_extent) == 0x148 &&
               offsetof(AtomV16CoInfo, kd_vaddr)   == 0x150 &&
               sizeof(AtomV16CoInfo) <= 512,
               "AtomV16CoInfo ABI offsets");

/* AttnTileDesc matching scheduler_consts.inc */
typedef struct {
    uint32_t tok_offset;
    uint32_t seq_pos;
    uint32_t req_slot;
    uint32_t tile_m;
} AtomV16TileDesc;

/* Input to atom_v16_plan_step() (called from muse_batch_816b.asm) */
typedef struct {
    const AtomV16TileDesc *tiles;          /* +0x00 */
    uint32_t               M;              /* +0x08 */
    uint32_t               n_tiles;        /* +0x0C */
    uint64_t               n_decode_reqs;  /* +0x10 */
    uint32_t               n_gpus;         /* +0x18 */
    uint32_t               fp8_kv_en;      /* +0x1C */
    uint32_t               atom_full_en;   /* +0x20 */
    uint32_t               sticky_off;     /* +0x24 */
    uint32_t               min_kv;         /* +0x28 */
    uint32_t               max_batch;      /* +0x2C */
    int32_t               *meta_dst;       /* +0x30 coherent GTT/VRAM meta buf (>= 32 KiB) */
    int32_t               *ctx_lens_dst;   /* +0x38 int32[8] */
    int32_t               *kv_indices_dst; /* +0x40 int32[8 * 4160] */
} AtomV16PlanIn;

_Static_assert(offsetof(AtomV16PlanIn, tiles)          == 0x00 &&
               offsetof(AtomV16PlanIn, M)              == 0x08 &&
               offsetof(AtomV16PlanIn, n_tiles)        == 0x0C &&
               offsetof(AtomV16PlanIn, n_decode_reqs)  == 0x10 &&
               offsetof(AtomV16PlanIn, n_gpus)         == 0x18 &&
               offsetof(AtomV16PlanIn, fp8_kv_en)      == 0x1C &&
               offsetof(AtomV16PlanIn, atom_full_en)   == 0x20 &&
               offsetof(AtomV16PlanIn, sticky_off)     == 0x24 &&
               offsetof(AtomV16PlanIn, min_kv)         == 0x28 &&
               offsetof(AtomV16PlanIn, max_batch)      == 0x2C &&
               offsetof(AtomV16PlanIn, meta_dst)       == 0x30 &&
               offsetof(AtomV16PlanIn, ctx_lens_dst)   == 0x38 &&
               offsetof(AtomV16PlanIn, kv_indices_dst) == 0x40 &&
               sizeof(AtomV16PlanIn) == 0x48,
               "AtomV16PlanIn ABI offsets");

/* Output from atom_v16_plan_step() */
typedef struct {
    uint32_t active;          /* +0x00 1 iff ATOM Q8 selected for this step */
    uint32_t batch;           /* +0x04 active batch size (1..max_batch) */
    uint32_t kv_indices_len;  /* +0x08 number of int32 entries written to kv_indices_dst */
    uint32_t meta_dwords;     /* +0x0C total int32 dwords in meta_dst */
    uint32_t req_slots[ATOM_V16_MAX_BATCH]; /* +0x10..+0x2F */
    uint32_t ctx_lens[ATOM_V16_MAX_BATCH];  /* +0x30..+0x4F */
    AtomV16MetaStats stats;   /* +0x50 */
} AtomV16PlanOut;

_Static_assert(offsetof(AtomV16PlanOut, active)         == 0x00 &&
               offsetof(AtomV16PlanOut, batch)          == 0x04 &&
               offsetof(AtomV16PlanOut, kv_indices_len) == 0x08 &&
               offsetof(AtomV16PlanOut, meta_dwords)    == 0x0C &&
               sizeof(AtomV16PlanOut) <= 256,
               "AtomV16PlanOut ABI offsets");

/* Parameters for atom_v16_fill_ka() */
typedef struct {
    uint64_t out_bf16;        /* +0x00 */
    uint64_t q_fp8;           /* +0x08 */
    uint64_t gate_bf16;       /* +0x10 */
    uint64_t kv_layer_base;   /* +0x18 */
    uint64_t meta_dev_va;     /* +0x20 */
    uint64_t ctx_lens_va;     /* +0x28 */
    uint64_t kv_indices_va;   /* +0x30 */
    uint64_t split_o_va;      /* +0x38 */
    uint64_t split_lse_va;    /* +0x40 */
    uint64_t counters_base;   /* +0x48 base for all 16 full layers */
    uint64_t status_base;     /* +0x50 base for all 16 full layers */
    uint32_t fl;              /* +0x58 full layer ordinal 0..15 */
    uint32_t max_batch;       /* +0x5C layout max_batch (ATOM_V16_MAX_BATCH = 8) */
} AtomV16KaParams;

_Static_assert(offsetof(AtomV16KaParams, out_bf16)      == 0x00 &&
               offsetof(AtomV16KaParams, q_fp8)         == 0x08 &&
               offsetof(AtomV16KaParams, gate_bf16)     == 0x10 &&
               offsetof(AtomV16KaParams, kv_layer_base) == 0x18 &&
               offsetof(AtomV16KaParams, meta_dev_va)   == 0x20 &&
               offsetof(AtomV16KaParams, ctx_lens_va)   == 0x28 &&
               offsetof(AtomV16KaParams, kv_indices_va) == 0x30 &&
               offsetof(AtomV16KaParams, split_o_va)    == 0x38 &&
               offsetof(AtomV16KaParams, split_lse_va)  == 0x40 &&
               offsetof(AtomV16KaParams, counters_base) == 0x48 &&
               offsetof(AtomV16KaParams, status_base)   == 0x50 &&
               offsetof(AtomV16KaParams, fl)            == 0x58 &&
               offsetof(AtomV16KaParams, max_batch)     == 0x5C &&
               sizeof(AtomV16KaParams) == 0x60,
               "AtomV16KaParams ABI offsets");

/* Freestanding exported API */
AtomV16MetaLayout atom_v16_meta_layout(int64_t max_batch, int64_t grid_workers);
int32_t atom_v16_build_meta(int32_t *buf,
                            const int32_t *context_lens,
                            int32_t batch,
                            int32_t q_len,
                            int32_t window_left,
                            int32_t workers,
                            int32_t max_batch,
                            int32_t grid_workers,
                            AtomV16MetaStats *out_stats);

int32_t atom_v16_co_parse(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out);
int32_t atom_v16_co_map(const uint8_t *co, uint64_t co_len, const AtomV16CoInfo *info,
                        uint8_t *vram_base, uint64_t vram_size);

void    atom_v16_pool_init(uint32_t pool_pages, uint32_t *bt_host_64x4160);
void    atom_v16_pool_reset(void);
void    atom_v16_release_slot(uint32_t req_slot);
void    atom_v16_reap_slots(const uint8_t *sched_reqs_base, uint32_t max_reqs);
int32_t atom_v16_sync_slot(uint32_t req_slot, uint64_t req_id, uint64_t admit_step,
                           uint32_t target_toks, uint32_t radix_hit_pages,
                           uint32_t *out_need_repack_p16);
uint32_t atom_v16_pool_free_count(void);
uint32_t atom_v16_pool_alloc_count(void);
uint32_t atom_v16_slot_is_valid(uint32_t req_slot);
uint32_t atom_v16_slot_pages_alloc(uint32_t req_slot);
uint32_t atom_v16_any_slot_active_in_tiles(const AtomV16TileDesc *tiles, uint32_t n_tiles);

int32_t atom_v16_plan_step(const AtomV16PlanIn *in, AtomV16PlanOut *out);
void    atom_v16_fill_ka(AtomV16HmPsKernelArgs *ka, const AtomV16KaParams *p);
int32_t atom_v16_check_status_16l(const uint32_t *status_16x4);
int32_t atom_v16_check_clean_16l(const uint32_t *status_16x4,
                                 const uint32_t *counters_16x8x16,
                                 uint32_t batch);
int32_t atom_v16_check_gtt_16l(const uint32_t *gtt_4x16, uint32_t expected_tag);

/* ============================================================================
 * v16c ATOM SWA 2tg No-Preload ABI (144 B HmSwaKernelArgs, 16-page/slot ring)
 * ============================================================================ */

typedef struct {
    uint64_t output;        /* 0x00 bf16 [B*q_len, 32, 64] */
    uint64_t query;         /* 0x08 fp8  [B*q_len, 32, 64] */
    uint64_t kv;            /* 0x10 KV page buffer (K base) */
    uint64_t context_lens;  /* 0x18 int32 [B] */
    uint64_t kv_indptr;     /* 0x20 int32 [>=B], first kv_indices entry (256-tok page units) */
    uint64_t kv_indices;    /* 0x28 int32 [64 * 4160] static ring table */
    uint32_t page_stride;   /* 0x30 131072 */
    uint32_t kv_heads;      /* 0x34 4 */
    uint32_t q_len;         /* 0x38 8 */
    int32_t  window_left;   /* 0x3C 2047 (2048-token window inclusive) */
    float    scales[4];     /* 0x40 {0.125f, 1.0f, 1.0f, 1.0f} */
    uint32_t v_offset;      /* 0x50 65536 */
    uint32_t query_stride;  /* 0x54 2048 */
    uint32_t output_stride; /* 0x58 4096 */
    uint32_t batch;         /* 0x5C 1..ATOM_V16_SWA_MAX_BATCH (64) */
    uint64_t order;         /* 0x60 0 */
    uint64_t reserved[3];   /* 0x68 0 */
    uint64_t gate;          /* 0x80 bf16 gate rows [B*q_len, 32, 64] */
    uint32_t gate_stride;   /* 0x88 4096 */
    float    eps;           /* 0x8C 1e-5f */
} AtomV16HmSwaKernelArgs;

_Static_assert(sizeof(AtomV16HmSwaKernelArgs) == 144, "AtomV16HmSwaKernelArgs must be 144 B");
_Static_assert(offsetof(AtomV16HmSwaKernelArgs, output)        == 0x00 &&
               offsetof(AtomV16HmSwaKernelArgs, query)         == 0x08 &&
               offsetof(AtomV16HmSwaKernelArgs, kv)            == 0x10 &&
               offsetof(AtomV16HmSwaKernelArgs, context_lens)  == 0x18 &&
               offsetof(AtomV16HmSwaKernelArgs, kv_indptr)     == 0x20 &&
               offsetof(AtomV16HmSwaKernelArgs, kv_indices)    == 0x28 &&
               offsetof(AtomV16HmSwaKernelArgs, page_stride)   == 0x30 &&
               offsetof(AtomV16HmSwaKernelArgs, kv_heads)      == 0x34 &&
               offsetof(AtomV16HmSwaKernelArgs, q_len)         == 0x38 &&
               offsetof(AtomV16HmSwaKernelArgs, window_left)   == 0x3C &&
               offsetof(AtomV16HmSwaKernelArgs, scales)        == 0x40 &&
               offsetof(AtomV16HmSwaKernelArgs, v_offset)      == 0x50 &&
               offsetof(AtomV16HmSwaKernelArgs, query_stride)  == 0x54 &&
               offsetof(AtomV16HmSwaKernelArgs, output_stride) == 0x58 &&
               offsetof(AtomV16HmSwaKernelArgs, batch)         == 0x5C &&
               offsetof(AtomV16HmSwaKernelArgs, order)         == 0x60 &&
               offsetof(AtomV16HmSwaKernelArgs, gate)          == 0x80 &&
               offsetof(AtomV16HmSwaKernelArgs, gate_stride)   == 0x88 &&
               offsetof(AtomV16HmSwaKernelArgs, eps)           == 0x8C,
               "AtomV16HmSwaKernelArgs offsets");

typedef struct {
    const AtomV16TileDesc *tiles;         /* +0x00 */
    uint32_t               M;             /* +0x08 */
    uint32_t               n_tiles;       /* +0x0C */
    uint64_t               n_decode_reqs; /* +0x10 */
    uint32_t               n_gpus;        /* +0x18 */
    uint32_t               fp8_kv_en;     /* +0x1C */
    uint32_t               atom_swa_en;   /* +0x20 */
    uint32_t               sticky_off;    /* +0x24 */
    uint32_t               max_batch;     /* +0x28 */
    uint32_t               _pad0;         /* +0x2C */
    int32_t               *ctx_lens_dst;  /* +0x30 int32[ATOM_V16_SWA_MAX_BATCH] */
    int32_t               *kv_indptr_dst; /* +0x38 int32[ATOM_V16_SWA_MAX_BATCH] */
} AtomV16SwaPlanIn;

_Static_assert(offsetof(AtomV16SwaPlanIn, tiles)         == 0x00 &&
               offsetof(AtomV16SwaPlanIn, M)             == 0x08 &&
               offsetof(AtomV16SwaPlanIn, n_tiles)       == 0x0C &&
               offsetof(AtomV16SwaPlanIn, n_decode_reqs) == 0x10 &&
               offsetof(AtomV16SwaPlanIn, n_gpus)        == 0x18 &&
               offsetof(AtomV16SwaPlanIn, fp8_kv_en)     == 0x1C &&
               offsetof(AtomV16SwaPlanIn, atom_swa_en)   == 0x20 &&
               offsetof(AtomV16SwaPlanIn, sticky_off)    == 0x24 &&
               offsetof(AtomV16SwaPlanIn, max_batch)     == 0x28 &&
               offsetof(AtomV16SwaPlanIn, ctx_lens_dst)  == 0x30 &&
               offsetof(AtomV16SwaPlanIn, kv_indptr_dst) == 0x38 &&
               sizeof(AtomV16SwaPlanIn) == 0x40,
               "AtomV16SwaPlanIn ABI offsets");

typedef struct {
    uint32_t active;                        /* +0x00 */
    uint32_t batch;                         /* +0x04 */
    uint32_t req_slots[ATOM_V16_SWA_MAX_BATCH]; /* +0x008..+0x107 (v22: 64) */
    uint32_t ctx_lens[ATOM_V16_SWA_MAX_BATCH];  /* +0x108..+0x207 (v22: 64) */
} AtomV16SwaPlanOut;

_Static_assert(offsetof(AtomV16SwaPlanOut, active)    == 0x00 &&
               offsetof(AtomV16SwaPlanOut, batch)     == 0x04 &&
               offsetof(AtomV16SwaPlanOut, req_slots) == 0x08 &&
               offsetof(AtomV16SwaPlanOut, ctx_lens)  == 0x108 &&
               sizeof(AtomV16SwaPlanOut) == 0x208,
               "AtomV16SwaPlanOut ABI offsets (asm reserves 0x240 B at cb_v16_swa_plan_out)");

typedef struct {
    uint64_t out_bf16;      /* +0x00 */
    uint64_t q_fp8;         /* +0x08 */
    uint64_t gate_bf16;     /* +0x10 */
    uint64_t kv_layer_base; /* +0x18 */
    uint64_t ctx_lens_va;   /* +0x20 */
    uint64_t kv_indptr_va;  /* +0x28 */
    uint64_t kv_indices_va; /* +0x30 */
    uint32_t batch;         /* +0x38 */
    uint32_t _pad0;         /* +0x3C */
} AtomV16SwaKaParams;

_Static_assert(offsetof(AtomV16SwaKaParams, out_bf16)      == 0x00 &&
               offsetof(AtomV16SwaKaParams, q_fp8)         == 0x08 &&
               offsetof(AtomV16SwaKaParams, gate_bf16)     == 0x10 &&
               offsetof(AtomV16SwaKaParams, kv_layer_base) == 0x18 &&
               offsetof(AtomV16SwaKaParams, ctx_lens_va)   == 0x20 &&
               offsetof(AtomV16SwaKaParams, kv_indptr_va)  == 0x28 &&
               offsetof(AtomV16SwaKaParams, kv_indices_va) == 0x30 &&
               offsetof(AtomV16SwaKaParams, batch)         == 0x38 &&
               sizeof(AtomV16SwaKaParams) == 0x40,
               "AtomV16SwaKaParams ABI offsets");

int32_t  atom_v16_swa_co_parse(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out);
int32_t  atom_v16_swa_co_parse_rsrc3(const uint8_t *co, uint64_t co_len, AtomV16CoInfo *out,
                                     uint32_t expected_rsrc3); /* v22: 0x870 2tg / 0xE50 1tg */
void     atom_v16_swa_init_bt(uint32_t *swa_bt_64x4160);
void     atom_v16_swa_reset(void);
void     atom_v16_swa_release_slot(uint32_t req_slot);
void     atom_v16_swa_reap_slots(const uint8_t *sched_reqs_base, uint32_t max_reqs);
int64_t  atom_v16_swa_sync_slot(uint32_t req_slot, uint64_t req_id, uint64_t admit_step,
                                uint32_t target_toks, uint32_t radix_hit_pages,
                                const uint32_t *bt_swa_row);
uint32_t atom_v16_swa_slot_is_valid(uint32_t req_slot);
uint32_t atom_v16_swa_any_slot_active_in_tiles(const AtomV16TileDesc *tiles, uint32_t n_tiles);
int32_t  atom_v16_swa_plan_step(const AtomV16SwaPlanIn *in, AtomV16SwaPlanOut *out);
void     atom_v16_swa_fill_ka(AtomV16HmSwaKernelArgs *ka, const AtomV16SwaKaParams *p);

#endif /* ATOM_V16_BRIDGE_H */
