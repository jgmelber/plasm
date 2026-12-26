/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash step executor (E3-X, Plasm, own source; host C).
 *
 * One process drives the 4 TP ranks (one GPU each, kfd_mgpu). Per rank: a step arena (P2P-mapped, so
 * peers can push into its Lamport inboxes), a kernarg buffer, the kernel blobs, the two RoPE tables and
 * the seam constants. A step = plan (cached per M) -> kernargs for every rank (dsv41_kargs_build) ->
 * enqueue every launch with a non-zero grid on its rank's queue, in plan order.
 *
 * The caller owns weights (E0 loader), KV pools, attention CSR and CSA2 tables: it fills
 * Dsv41Engine.bind[r] fields w, pool, csr, csa2 (and ext for buffers outside the arena) before a step.
 * Step inputs that live in the arena (tokens, pos, swa_pids, comp_rows) are written through
 * dsv41_engine_buf().
 */
#ifndef DSV41_ENGINE_H
#define DSV41_ENGINE_H
#include <stdint.h>

#include "dsv41_kargs.h"
#include "dsv41_index_step.h"

#define EN_RANKS 4
#define EN_PRE_PKTS 16   /* = XF_BATCHES */

typedef struct {
    uint32_t lds, karg;           /* from the blob header */
    void    *code[EN_RANKS];      /* code object copy on every GPU (index = gpu) */
} Dsv41EngineKernel;

/* Optional caller-owned, zero-initialized CPU staging. Only the launch
 * headers are populated in rank[]. One instance per engine. */
typedef struct {
    _Alignas(64) Dsv41IndexBound seed;
    Dsv41IndexBound rank[EN_RANKS];
    Dsv41IndexTile *tiles; /* CPU scratch, 32-byte aligned, capacity tiles */
    uint32_t capacity;
} Dsv41IndexStage;

/* persistent per-slot dense index tiles (needs the staged index). The tile array of every rank and the
 * stage hold [packed tiles (tile_count) | cache: slot s at base + s*(t1+t2), ratio-2 list first (t2 tiles),
 * then ratio 1 (t1)]. A tile depends only on the slot's page-table entries; entries below first_position
 * are stable while gen[s] is unchanged, so each step rebuilds only the tiles from first_position on (1-2
 * per list for a decode run) and copies just those to each rank. The caller bumps gen[s] whenever entries
 * below the committed length may change (admission, radix resume, restore, preemption, finish). */
typedef struct {
    const uint32_t *bt;           /* block tables [slots][stride]; runs whose pids point elsewhere stay packed */
    uint32_t stride, slots, t1, t2, base;
    const uint32_t *gen;          /* [slots], caller-owned */
    uint32_t *seen, *valid;       /* [slots]; [slots][2] stable tiles (ratio 2, ratio 1) */
    uint64_t *used_at;            /* [slots] step that last used the region: a second run of a slot in one step
                                   * stays packed (its tail tiles would overwrite the first run's) */
    uint64_t dup_runs;
    int broken;                   /* a failed step: rebuild everything at the next step */
    uint32_t pages;               /* pool capacity the valid tiles were checked against (a change resets all) */
    uint32_t nd, d_off[2 * DSV41_MAX_RUNS], d_n[2 * DSV41_MAX_RUNS];   /* this step's rebuilt ranges */
    uint64_t built, steps;        /* tiles rebuilt, steps */
} Dsv41TileCache;

typedef struct {
    Dsv41IndexStage *index_stage;
    int        n_rank;
    int        n_gpu;             /* 4: rank r on GPU r. 1: four virtual ranks on GPU 0 (bring-up; one queue,
                                     launch-major order, so every push lands before its seam;
                                     layer ranges only: a whole step exceeds half the AQL ring) */
    uint32_t   max_m, flags, max_pos;
    int        allow_missing;     /* CPU tests only: skip hooks and unbuilt launches instead of failing */
    int        overlap;           /* TP4 only, off by default until validated on GPU: a launch with no
                                     hazard against the launches since the last barrier is enqueued
                                     without the AQL barrier bit, so it overlaps its predecessor */
    uint32_t   last_barriers;     /* packets of the last step with the barrier bit, per GPU */
    /* called after all checks pass and before the step's first launch is enqueued: enqueues work that
     * must precede the step on every queue (KV offload copies: dsv41_kv_xfer_flush). At most
     * EN_PRE_PKTS packets per GPU, each with the barrier bit. */
    uint32_t (*pre_step)(void *ctx);
    void      *pre_step_ctx;
    Dsv41Arena arena;
    uint8_t   *arena_va[EN_RANKS];
    uint8_t   *kargs[EN_RANKS];             /* device kernargs (PUBLIC VRAM: write-combined BAR, no reads) */
    uint64_t   kargs_cap;
    /* kargs are built in cached host memory and only changed 64-byte lines go to the BAR; [r][kcur[r]] is
     * built this step, [r][kcur[r] ^ 1] equals the device copy over kshadow_used[r] bytes. Nothing else may
     * write e->kargs (a write there is not seen by the diff). */
    uint8_t   *kshadow[EN_RANKS][2];
    uint32_t   kcur[EN_RANKS], kshadow_used[EN_RANKS];
    uint64_t   karg_bytes_built, karg_bytes_copied;
    void      *pool;                         /* host worker threads (dsv41_engine_threads), NULL = serial */
    /* readback staging (dsv41_engine_readback): after a full step, one seg-copy launch per rank copies the
     * small result buffers (top ids, keep, next, error words) into coherent host memory, so the finish
     * reads cached memory instead of uncached BAR loads */
    void      *rb_code[EN_RANKS];            /* per GPU */
    uint8_t   *rb_stage[EN_RANKS];           /* per rank, coherent GTT */
    void      *rb_args[EN_RANKS];            /* per rank Dsv41SegCopyArgs (kernarg, PUBLIC VRAM) */
    uint32_t   rb_nseg;
    uint64_t   rb_soff[B_COUNT];             /* staging offset per buffer; UINT64_MAX = read on the device */
    int        par_enqueue;                  /* with pool and 4 GPUs: each worker fills its GPU's queue (profiler off) */
    uint8_t    enq_bar[PL_MAX_LAUNCH];       /* parallel enqueue: per launch 0 skip, 1 barrier, 2 no barrier */
    uint64_t   kdiff_lines[64];              /* changed kernarg lines per kernel id, steps with the same template (stats) */
    uint64_t   tmpl_builds, tmpl_builds_seen, kdiff_steps_same, kdiff_steps_rebuilt;
    float     *rot[EN_RANKS][2];
    float     *first_coef[EN_RANKS];
    uint16_t  *zero_stream[EN_RANKS];
    Dsv41EngineKernel kern[K_COUNT];
    Dsv41EngineKernel kern_big[K_COUNT];
    Dsv41EngineKernel kern_tg1[K_COUNT];   /* seam 1-token-group variants (dsv41_launch_tg1) */
    Dsv41EngineKernel kern_tg2[K_COUNT];   /* seam 2-token-group variants (dsv41_launch_tg2) */
    Dsv41EngineKernel kern_kv4[K_COUNT];   /* FP4 compressed-pool variants of attention and CSA2 (dsv41_launch_kv4) */
    Dsv41EngineKernel kern_tg8[K_COUNT];   /* seam 8-token-group variants (dsv41_launch_tg8, push only) */
    Dsv41EngineKernel kern_tg16[K_COUNT];  /* seam 16-token-group prefill variants (dsv41_launch_tg16, push only) */
    uint64_t          early_kicks;             /* DSV41_EARLY_KICK doorbells rung mid-range */
    Dsv41TileCache   *tcache;                  /* NULL: packed tiles every step (default) */
    int               ix_publish_pending;      /* staged index: each rank publishes at the start of its kargs job */     /* "<stem>_big.bin" of dsv41_kernel_needs_big kernels: launches with M > PL_MAX_M */
    Dsv41Bind  bind[EN_RANKS];
    /* per step, set by the caller before dsv41_engine_step */
    uint32_t   draft_batch;       /* DSpark requests appended after the target head (0 = target only) */
    uint32_t   draft_rows; /* mixed steps only, 0 = original uniform API */
    uint32_t   no_logits;         /* per-step, only for PL_MID_PREFILL */
    int        draft_seed_only;   /* prefill: DSpark seed only (no advance / draft attention / head) */
    const Dsv41IndexSetup *index_in[EN_RANKS];   /* all NULL (no compressed layers bound) or all set */
    Dsv41IndexBound       *index_out[EN_RANKS];  /* GPU-visible, same VA on the rank */
    /* plans */
    Dsv41Plan  tmpl;              /* template of (tmpl_m, tmpl_batch, tmpl_seed, tmpl_rows) */
    uint32_t   tmpl_m, tmpl_batch, tmpl_rows;
    int        tmpl_seed;
    Dsv41Plan  plan[EN_RANKS];    /* this step's plan per rank (index groups materialized) */
    uint32_t   off[EN_RANKS][PL_MAX_LAUNCH];
    uint32_t   grid[EN_RANKS][PL_MAX_LAUNCH];
    uint32_t   last_enqueued, last_skipped, last_unbuilt;
    /* host ns totals (CLOCK_MONOTONIC): template plan + check, per-step template check, index expand
     * (+ checks of distinct rank plans), kernargs, launch checks + enqueue */
    uint64_t   ns_plan, ns_tcheck, ns_index, ns_kargs, ns_enqueue, ns_kdiff;   /* kdiff: part of kargs */
} Dsv41Engine;

/* RoPE table [max_pos][32][2] f32 (cos, sin), the reference precompute_freqs_cis in float32:
 * yarn = 0: theta 1e4 (layers 0, 1); yarn = 1: theta 1.6e5, YaRN factor 16 over 65536, beta 32 / 1. */
void dsv41_rope_table(float *out, uint32_t max_pos, int yarn);

/* blob_dirs: NULL-terminated list searched in order for every kernel's blob.
 * Init loads every blob that exists (gaps are fine; a blob that exists must match the kernel table).
 * allow_missing: fake-kfd CPU tests only: launches without a builder or a blob are skipped. Else a step
 * (range) fails before any enqueue if any of its launches has no builder, or an active one has no
 * blob (a consumer of an unwritten buffer, e.g. attention on an unwritten top-k, can fault on a GPU).
 * Always: every rank must have the same grid for every launch.
 * Returns 0, or a negative stage code (*why). */
/* seam push builds: load k_dsv41_hc_seam{,_tg1,_tg2}_push.bin for the seam family (before init) */
void dsv41_engine_use_seam_push(int on);
void dsv41_engine_use_gu_tile(int on);
void dsv41_engine_use_dn_tile(int on);
void dsv41_engine_use_gemm_plane(int on);
void dsv41_engine_use_gemm_big2d(int on);
void dsv41_engine_use_router_big_v2(int on);
void dsv41_engine_use_router_v3(int on);
void dsv41_engine_use_gemm_m16_inreg(int on);
int dsv41_engine_init(Dsv41Engine *e, int n_gpu, uint32_t max_m, uint32_t flags, uint32_t max_pos,
                      const char *const *blob_dirs, int allow_missing, const char **why);
/* host pointer of an arena buffer of a rank (step inputs, debugging) */
void *dsv41_engine_buf(Dsv41Engine *e, int rank, int buf);
/* plan + kernargs + enqueue + doorbell (no sync). One step in flight: the caller calls kfd_mgpu_sync_all
 * before the next step (the kernarg blocks and the AQL ring are reused). 0 or negative (*why). */
int dsv41_engine_step(Dsv41Engine *e, uint32_t M, const char **why);
/* Optional worker copy. The source lives through this synchronous submission.
 * One writer per rank. No copy may depend on another rank or affect preparation. */
typedef int (*Dsv41RankCopy)(const void *src, int rank);
int dsv41_engine_step_copy(Dsv41Engine *e, uint32_t M, const char **why, Dsv41RankCopy copy, const void *src);
/* the same for plan launches [first, last) only (bring-up tests); the unbuilt check covers the range */
int dsv41_engine_step_range(Dsv41Engine *e, uint32_t M, uint32_t first, uint32_t last, const char **why);
/* plan + per-rank index materialization + checks, no kernargs and no enqueue (also used by step) */
int dsv41_engine_prepare(Dsv41Engine *e, uint32_t M, const char **why);
/* hazard rule of the overlap mode: 1 if launch l must wait for the launches since the last barrier,
 * whose reads / writes are rd / wr (updated). Reads that also write count as writes: counters
 * (atomics), Lamport inboxes (re-armed) and zero-after-read sources. */
int dsv41_engine_needs_barrier(const Dsv41Launch *l, uint8_t rd[B_COUNT], uint8_t wr[B_COUNT]);
/* GPU of a rank */
static inline int dsv41_engine_gpu(const Dsv41Engine *e, int rank) { return rank % e->n_gpu; }
void dsv41_engine_fini(Dsv41Engine *e);
/* on: start 3 worker threads that build ranks 1..3's kernargs in parallel with rank 0 (they spin a few ms
 * after each step, then nap); off: stop them. Returns 0 or -1. */
int  dsv41_engine_threads(Dsv41Engine *e, int on);
/* readback staging: blob = k_dsv41_seg_copy.bin (kernels/offload). Returns 0 or < 0 with *why. */
int  dsv41_engine_readback(Dsv41Engine *e, const uint8_t *blob, size_t n, const char **why);
/* where the host reads buffer buf of rank r after the step: the staged copy if there is one */
const void *dsv41_engine_result(Dsv41Engine *e, int r, int buf);

#endif
