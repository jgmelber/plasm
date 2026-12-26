/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash token-id server (Plasm, own source): E0 loader -> engine (4 ranks) -> KV memory
 * (kvmem) -> serving core (scheduler, radix, text) -> HTTP SSE front (openai_proxy.py backend protocol).
 *
 *   dsv41_server --model DIR [--port N] [--max-reqs N] [--ctx N] [--pages N] [--flags N]
 *                [--blobs DIR[:DIR...]] [--lut FILE] [--synthetic-405] [--seed N] [--steps N]
 *
 * Real build (kfd_mgpu): GPU window only. Dry build (-DSV_DRY, fake kfd): the loader verifies the shard
 * headers and assigns every weight a lazily mapped (MAP_NORESERVE) address; nothing runs on a device.
 * The dry build proves the wiring: every weight reference the builders need exists and has the size
 * the builders expect, and the first steps pass plan, index and kernarg checks.
 *
 * Hang safety: one step in flight; kfd_mgpu_sync_all times out (-1) and the server then stops
 * (no further enqueue), reports, and exits non-zero. SIGINT / SIGTERM stop after the current step.
 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "dsv41_http.h"
#include "dsv41_kvmem.h"
#include "dsv41_kv_xfer.h"
#include "dsv41_offload.h"
#include "dsv41_restore_fit.h"
#include "dsv41_model_loader.h"
#include "dsv41_index_plan.h"
#include "dsv41_serve.h"
#ifdef SV_DRY
#include "fake_kfd.h"
#endif

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void   *kfd_mgpu_alloc_shared(uint64_t);
extern int64_t kfd_mgpu_sync_all(void);

static volatile sig_atomic_t stop_flag;
static void on_signal(int s) { (void)s; stop_flag = 1; }

static Dsv41Engine e;
static Dsv41EngineText x;
static Dsv41KvMem km;
static Dsv41Model model;
static Dsv41Serve sv;
static Dsv41Http hs;
static Dsv41EngramSpec spec[2];
static uint32_t lut[SV_VOCAB];
static Dsv41KvXfer xf;
static Dsv41ServeOffload ofl;

/* ---- loader memory: VRAM on the rank's GPU (host-visible BAR), Engram tables in coherent host memory */
#ifdef SV_DRY
/* every dry allocation, so the dry copy engine can check each segment lies inside one */
static struct { uintptr_t a; size_t n; } dry_reg[1 << 18];
static uint32_t dry_nreg;
static void dry_note(void *p, uint64_t n) {
    if (dry_nreg < (1u << 18)) { dry_reg[dry_nreg].a = (uintptr_t)p; dry_reg[dry_nreg++].n = n; }
}
static void *lazy(size_t n) {
    void *p = mmap(NULL, (n + 4095) & ~(size_t)4095, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return NULL;
    dry_note(p, n);
    return p;
}
static int dry_inside(uint64_t a, uint64_t n) {
    for (uint32_t i = 0; i < dry_nreg; ++i)
        if (a >= dry_reg[i].a && a + n <= dry_reg[i].a + dry_reg[i].n) return 1;
    return 0;
}
static void *m_vram(void *c, int r, size_t n, uint64_t *va) { (void)c; (void)r; void *p = lazy(n); *va = (uint64_t)(uintptr_t)p; return p; }
static void *m_host(void *c, size_t n, uint64_t *va) { (void)c; void *p = lazy(n); *va = (uint64_t)(uintptr_t)p; return p; }
static void m_free_vram(void *c, int r, void *p, size_t n) { (void)c; (void)r; if (p) munmap(p, (n + 4095) & ~(size_t)4095); }
static void m_free_host(void *c, void *p, size_t n) { (void)c; if (p) munmap(p, (n + 4095) & ~(size_t)4095); }
#else
static void *m_vram(void *c, int r, size_t n, uint64_t *va) {
    (void)c;
    void *p = kfd_mgpu_alloc_vram(dsv41_engine_gpu(&e, r), (n + 4095) & ~(size_t)4095, KFD_ALLOC_VRAM_PUBLIC);
    *va = (uint64_t)(uintptr_t)p;
    return p;
}
static void *m_host(void *c, size_t n, uint64_t *va) {
    (void)c;
    void *p = kfd_mgpu_alloc_shared((n + 4095) & ~(size_t)4095);
    *va = (uint64_t)(uintptr_t)p;
    return p;
}
/* kfd_mgpu frees everything at fini */
static void m_free_vram(void *c, int r, void *p, size_t n) { (void)c; (void)r; (void)p; (void)n; }
static void m_free_host(void *c, void *p, size_t n) { (void)c; (void)p; (void)n; }
#endif

/* GPU-visible, CPU-writable per-rank buffer (same VA on the rank), zeroed */
static void *gpu_buf(int r, size_t n) {
    uint64_t va;
    void *p = m_vram(NULL, r, (n + 63) & ~(size_t)63, &va);
    if (p) memset(p, 0, n);
    return p;
}

#ifdef SV_DRY
/* no device: run the queued KV copies with the CPU reference of the copy kernel (byte exact on the
 * kvmem planes in host memory); entries [ran, fake_n) of the fake queue log */
extern void dsv41_seg_copy_cpu(const Dsv41SegCopyArgs *a);
static uint32_t ran, dry_rb_seen;
static void dry_copies(void) {
    for (; ran < fake_n; ++ran) {
        const FakeEnq *q = &fake_log[ran];
        if (e.rb_stage[0] && q->desc == e.rb_code[q->gpu]) { ++dry_rb_seen; continue; }   /* run after the mock */
        if (!xf.n_rank || q->desc != xf.code[q->gpu]) continue;
        const Dsv41SegCopyArgs *a = q->karg;
        for (uint32_t k = 0; k < a->n_segs; ++k)
            if (!dry_inside(a->segs[k].src, a->segs[k].bytes) || !dry_inside(a->segs[k].dst, a->segs[k].bytes)) {
                fprintf(stderr, "server: dry copy gpu %d ticket %llu segment %u/%u: src %#llx dst %#llx bytes %u outside every allocation\n",
                        q->gpu, (unsigned long long)a->ticket, k, a->n_segs, (unsigned long long)a->segs[k].src,
                        (unsigned long long)a->segs[k].dst, a->segs[k].bytes);
                abort();
            }
        dsv41_seg_copy_cpu(a);
    }
}
#endif
/* KV copies: queued at the next step (engine pre_step) or, when no step runs, by the idle kick */
static uint32_t xf_flush(void *c) { return dsv41_kv_xfer_flush(c); }
static int xf_fit(void *c, uint32_t full, uint32_t swa) { return dsv41_restore_fit(c, full, swa); }
static uint32_t xf_kick(void *c) {
    const uint32_t n = dsv41_kv_xfer_kick(c);
#ifdef SV_DRY
    dry_copies();
#endif
    return n;
}

/* one step in flight: drain every queue (bounded wait in kfd_mgpu_sync_all) */
#ifdef SV_DRY
static uint64_t dry_skipped_max, dry_unbuilt_max;
#endif
static int wait_device(void *ctx, Dsv41Engine *en, Dsv41EngineText *xt) {
    (void)ctx;
#ifdef SV_DRY
    /* no device: a deterministic model (token at position P = 7 P + 3 + 1009 f mod vocab, f = the request's
     * first prompt token), drafts always right after the anchor; every rank the same, no exchange errors */
    const Dsv41TextBatch *t = &xt->t;
    dry_copies();
    fake_n = 0; ran = 0;   /* the fake queue log is per step here (it aborts when full) */
    if (en->last_skipped > dry_skipped_max) dry_skipped_max = en->last_skipped;
    if (en->last_unbuilt > dry_unbuilt_max) dry_unbuilt_max = en->last_unbuilt;
    for (int r = 0; r < en->n_rank; ++r) {
        uint32_t *top = dsv41_engine_buf(en, r, B_TOP_IDS), *dk = dsv41_engine_buf(en, r, B_DKEEP), *dn = dsv41_engine_buf(en, r, B_DNEXT);
        for (uint32_t j = 0; j < t->batch; ++j) {
            const Dsv41DraftRun *run = &t->wire.runs[j];
            const uint32_t p0 = t->before[j].position, sl = (uint32_t)(t->live[j] - sv.st);
            const uint64_t fo = 1009ull * (sl < SV_MAX_REQS && sv.tok[sl] ? sv.tok[sl][0] : 0) + 3;
#define TOK(P) ((uint32_t)((7ull * (P) + fo) % SV_VOCAB))
            if (xt->seed_head) top[j] = TOK(p0 + run->width);
            else for (uint32_t h = 0; h < run->width; ++h) top[run->first + h] = TOK(p0 + h + 1);
            if (j < t->verifies) {
                uint32_t keep = 1;
                while (keep < run->width && t->tokens[run->first + keep] == top[run->first + keep - 1]) keep++;
                if (run->forced) keep = run->forced;   /* benchmark cut (advance kernel: forced = 1..width) */
                dk[j] = keep;
                for (uint32_t k = 0; k < 6; ++k) dn[6 * j + k] = TOK(p0 + keep + k);
                float *cf = dsv41_engine_buf(en, r, B_DCONF);   /* confidence logits in [-3, 5): mixed widths */
                if (cf) for (uint32_t k = 0; k < 5; ++k) {
                    uint64_t h = (p0 + keep) * 0x9E3779B97F4A7C15ull ^ (fo << 8) ^ k;
                    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
                    cf[5 * j + k] = -3.0f + 8.0f * (float)(h & 0xffff) / 65536.0f;
                }
            }
        }
#undef TOK
        *(uint32_t *)dsv41_engine_buf(en, r, B_LAMPORT_ERR) = 0;
        *(uint32_t *)dsv41_engine_buf(en, r, B_DERR) = 0;
    }
    if (en->rb_stage[0]) {   /* the queued readback copies run after the step's results exist */
        if (dry_rb_seen != (uint32_t)en->n_rank) { fprintf(stderr, "server: dry: %u readback copies queued\n", dry_rb_seen); return -1; }
        for (int r = 0; r < en->n_rank; ++r) dsv41_seg_copy_cpu(en->rb_args[r]);
        dry_rb_seen = 0;
    }
    return 0;
#else
    (void)en; (void)xt;
    const int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { fprintf(stderr, "server: device sync timed out (%lld): stopping, no further enqueue\n", (long long)rc); return -1; }
    return 0;
#endif
}

static uint32_t pages_for(uint64_t tokens) { return (uint32_t)((tokens + SV_PAGE - 1) / SV_PAGE); }

/* Keep all submitted requests in the scheduler, with a separate FIFO
 * limit on active prefill and decode sequences. Zero leaves it uncapped. */
extern uint32_t sched_max_run, sched_batch_prefill;

int main(int argc, char **argv) {
    const char *model_dir = NULL, *lut_path = NULL;
    char blob_arg[8192] = "";
    uint32_t port = 8000, max_reqs = 16, ctx = 65536, pages = 0, swa_pages = 0, flags = PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD;
    uint64_t seed = 0, max_steps = 0;
    uint32_t host_pages = 0, host_swa_pages = 0, host_threads = 1, par_enqueue = 0, readback = 0, big = 0, big_mixed = 0, plain = 0;
    uint32_t conf_sched = 0, conf_has_t = 0;
    float conf_t[5] = {1, 1, 1, 1, 1};
    const char *conf_log_path = NULL;
    double conf_fixed = 380.0, conf_expert = 10.83;   /* c16 weight-read model */
    const char *seg_blob = "../offload/k_dsv41_seg_copy.bin";
    int synth = 0;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(name) (!strcmp(a, name) && v && ++i)
        if (ARG("--model")) model_dir = v;
        else if (ARG("--port")) port = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--max-reqs")) max_reqs = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--max-running")) {
            char *end;
            unsigned long count = strtoul(v, &end, 10);
            if (*v < '0' || *v > '9' || *end || count > SV_MAX_REQS) {
                fprintf(stderr, "server: --max-running needs 0..%u\n", (unsigned)SV_MAX_REQS);
                return 2;
            }
            sched_max_run = (uint32_t)count;
        }
        else if (!strcmp(a, "--batch-prefill") || !strcmp(a, "--burst-prefill")) {
            const uint32_t policy = !strcmp(a, "--burst-prefill") ? 2u : 1u;
            if (sched_batch_prefill && sched_batch_prefill != policy) {
                fprintf(stderr, "server: select only one prefill policy\n");
                return 2;
            }
            sched_batch_prefill = policy;
        }
        else if (ARG("--ctx")) ctx = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--pages")) pages = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--swa-pages")) swa_pages = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--host-pages")) host_pages = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--host-threads")) host_threads = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--par-enqueue")) par_enqueue = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--readback")) readback = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--big-prefill")) big = (uint32_t)strtoul(v, NULL, 0);   /* rows of a big mid-prefill step, 0 = off */
        else if (ARG("--big-prefill-mixed")) big_mixed = (uint32_t)strtoul(v, NULL, 0);   /* iteration rows while decoding */
        else if (ARG("--plain-decode")) plain = (uint32_t)strtoul(v, NULL, 0);   /* 1: no DSpark, one logits step per iteration */
        else if (ARG("--conf-sched")) conf_sched = (uint32_t)strtoul(v, NULL, 0);   /* 1: DSpark confidence-scheduled widths */
        else if (ARG("--conf-lone")) dsv41_serve_conf_lone((uint32_t)strtoul(v, NULL, 0));   /* 0: schedule lone requests too (the plain schedule) */
        else if (ARG("--conf-temps")) {
            if (sscanf(v, "%f,%f,%f,%f,%f", &conf_t[0], &conf_t[1], &conf_t[2], &conf_t[3], &conf_t[4]) != 5) { fprintf(stderr, "bad --conf-temps\n"); return 2; }
            for (int q = 0; q < 5; ++q) if (!(conf_t[q] > 0.01f && conf_t[q] < 100.0f)) { fprintf(stderr, "bad --conf-temps\n"); return 2; }
            conf_has_t = 1;
        }
        else if (ARG("--conf-log")) conf_log_path = v;
        else if (ARG("--conf-model")) { if (sscanf(v, "%lf,%lf", &conf_fixed, &conf_expert) != 2) { fprintf(stderr, "bad --conf-model\n"); return 2; } }
        else if (ARG("--host-swa-pages")) host_swa_pages = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--seg-blob")) seg_blob = v;
        else if (ARG("--flags")) flags = (uint32_t)strtoul(v, NULL, 0);
        else if (ARG("--blobs")) {   /* refuse instead of truncating (a dropped late dir lost seed_head) */
            if (strlen(v) >= sizeof blob_arg) { fprintf(stderr, "server: --blobs longer than %zu bytes\n", sizeof blob_arg - 1); return 2; }
            snprintf(blob_arg, sizeof blob_arg, "%s", v);
        }
        else if (ARG("--lut")) lut_path = v;
        else if (ARG("--seed")) seed = strtoull(v, NULL, 0);
        else if (ARG("--steps")) max_steps = strtoull(v, NULL, 0);
        else if (!strcmp(a, "--synthetic-405")) synth = 1;
        else { fprintf(stderr, "usage: %s --model DIR [--port N] [--max-reqs N] [--ctx N] [--pages N] [--swa-pages N] [--host-pages N] [--host-swa-pages N] [--host-threads 0|1] [--par-enqueue 0|1] [--readback 0|1] [--big-prefill ROWS] [--big-prefill-mixed ROWS] [--plain-decode 0|1] [--conf-sched 0|1] [--conf-lone 0|1] [--conf-model FIXED_US,EXPERT_US] [--conf-temps T1,..,T5] [--conf-log FILE] [--seg-blob F] [--flags N] "
                               "[--blobs D:D] [--lut FILE] [--synthetic-405] [--seed N] [--steps N]\n", argv[0]); return 2; }
#undef ARG
    }
    /* ctx + 64 RoPE / index positions (verify width, noise) stay within the 2^20 index limit */
    if (!model_dir || !lut_path || !blob_arg[0] || !max_reqs || max_reqs > SV_MAX_REQS || ctx < 256 || ctx > (1u << 20) - 64 || port > 65535) {
        fprintf(stderr, "server: --model, --lut, --blobs required; 1 <= max-reqs <= %u; 256 <= ctx <= 2^20 - 64\n", SV_MAX_REQS);
        return 2;
    }
    if (sched_max_run > max_reqs) {
        fprintf(stderr, "server: --max-running exceeds --max-reqs\n");
        return 2;
    }
    if (sched_batch_prefill && (!sched_max_run || sched_max_run > 16)) {
        fprintf(stderr, "server: batch or burst prefill needs --max-running 1..16 for one verify group\n");
        return 2;
    }
    if (sched_batch_prefill == 2)
        fprintf(stderr, "server: burst prefill, share short tails, refill after decode\n");
    else if (sched_batch_prefill)
        fprintf(stderr, "server: shared prefill budget, refill after decode\n");
    if (sched_max_run)
        fprintf(stderr, "server: FIFO allows %u active sequences across %u request slots\n", sched_max_run, max_reqs);
    /* pages per request: submit refuses len + max_new + 16 above 16 * pages and above rot_rows = ctx + 64, so
     * every planned position is below max_pos; the full pool keeps 2x for the radix cache by default */
    const uint32_t max_pages_req = pages_for((uint64_t)ctx + 16);
    if (!pages) pages = 2 * max_reqs * max_pages_req;
    /* SWA: the window of every running request + chunk, twice (radix-cached windows) */
    if (!swa_pages) swa_pages = 32 * max_reqs + 64;
    if (swa_pages > pages) swa_pages = pages;
    enum { MAX_BLOB_DIRS = 32 };
    const char *dirs[MAX_BLOB_DIRS + 1];
    int nd = 0;
    for (char *s = strtok(blob_arg, ":"); s; s = strtok(NULL, ":")) {
        if (nd == MAX_BLOB_DIRS) { fprintf(stderr, "server: --blobs has more than %d directories\n", MAX_BLOB_DIRS); return 2; }
        dirs[nd++] = s;
    }
    dirs[nd] = NULL;

    FILE *f = fopen(lut_path, "rb");
    if (!f || fread(lut, sizeof lut, 1, f) != 1) { fprintf(stderr, "server: Engram LUT %s\n", lut_path); return 1; }
    fclose(f);

    const char *why = "";
#ifdef SV_DRY
    const int allow_missing = 1;
#else
    const int allow_missing = 0;
#endif
    /* RoPE positions: context + the verify width + the DSpark noise positions */
    const uint32_t max_pos = ctx + 64;
#ifdef SV_DRY
    fake_on_alloc = dry_note;
#endif
    if (big && (big <= PL_MAX_M || big > PL_MAX_M_BIG || (!plain && !(flags & PL_MID_PREFILL)))) {
        fprintf(stderr, "server: --big-prefill needs %u < ROWS <= %u and PL_MID_PREFILL (32) in --flags (unless --plain-decode)\n",
                PL_MAX_M, PL_MAX_M_BIG);
        return 2;
    }
    if (plain && (flags & PL_SEED_HEAD)) { fprintf(stderr, "server: --plain-decode needs PL_SEED_HEAD (16) off\n"); return 2; }
    const char *gu_k4 = getenv("DSV41_MOE_GU_SH_K4");   /* opt-in: 4-wave shared GU blob (A/B) */
    if (gu_k4 && !strcmp(gu_k4, "1")) { dsv41_kernels_use_gu_sh_k4(); fprintf(stderr, "server: K_MOE_GU_SH = %s (block 128)\n", dsv41_kernels[K_MOE_GU_SH].blob); }
    const char *gu_big = getenv("DSV41_MOE_GU_BIG");
    if (gu_big && !strcmp(gu_big, "1")) {
        dsv41_kernels_use_gu_big(1);
        fprintf(stderr, "server: routed GU M > %u runs k_dsv41_moe_gu_w4a8_big_tile.bin (block %u)\n",
                (unsigned)PL_MAX_M, PL_GU_BIG_BLOCK);
    }
    const char *gu_tile_env = getenv("DSV41_MOE_GU_TILE");
    const int gu_tile_on = gu_tile_env && !strcmp(gu_tile_env, "1");
    if (gu_tile_on) {
        dsv41_engine_use_gu_tile(1);
        fprintf(stderr, "server: routed MoE GU uses 16xK128 tiled layout (*_tile.bin + loader gu_pack_tp4)\n");
    }
    const char *plane_env = getenv("DSV41_GEMM_PLANE");
    const int plane_on = plane_env && !strcmp(plane_env, "1");
    dsv41_engine_use_gemm_plane(plane_on);
    const char *big2d_env = getenv("DSV41_GEMM_BIG2D");
    const int big2d_on = big2d_env && !strcmp(big2d_env, "1");
    if (big2d_on) {
        if (!plane_on) { fprintf(stderr, "server: DSV41_GEMM_BIG2D=1 requires DSV41_GEMM_PLANE=1\n"); return 2; }
        dsv41_kernels_use_gemm_big2d(1);
        dsv41_engine_use_gemm_big2d(1);
        fprintf(stderr, "server: dense GEMM M > %u runs k_dsv41_gemm_mxfp8_big2d.bin (64x128, block %u, LDS %u)\n",
                (unsigned)PL_MAX_M, PL_GEMM_BIG2D_BLOCK, PL_GEMM_BIG2D_LDS);
    }
    const char *m32_env = getenv("DSV41_GEMM_M32X64");
    if (m32_env && !strcmp(m32_env, "1")) {
        if (!plane_on) { fprintf(stderr, "server: DSV41_GEMM_M32X64=1 requires DSV41_GEMM_PLANE=1\n"); return 2; }
        int mask = 7;
        const char *m32_mask_env = getenv("DSV41_GEMM_M32X64_MASK");
        if (m32_mask_env && *m32_mask_env) {
            char *end;
            unsigned long v = strtoul(m32_mask_env, &end, 0);
            if (*end || v == 0 || v > 7) { fprintf(stderr, "server: invalid DSV41_GEMM_M32X64_MASK (want 1..7)\n"); return 2; }
            mask = (int)v;
        }
        dsv41_kernels_use_gemm_m32_mask(mask);
        fprintf(stderr, "server: fused-epi GEMM M in 65..%u (mask=%d) runs k_dsv41_gemm_mxfp8_m32x64.bin (32x64, block %u, LDS %u, ks=1)\n",
                (unsigned)PL_MAX_M, mask, PL_GEMM_M32_BLOCK, PL_GEMM_M32_LDS);
    }
    const char *k4_env = getenv("DSV41_GEMM_K4");
    if (k4_env && !strcmp(k4_env, "1")) {
        if (!plane_on) { fprintf(stderr, "server: DSV41_GEMM_K4=1 requires DSV41_GEMM_PLANE=1\n"); return 2; }
        int mask = 15;
        const char *k4_mask_env = getenv("DSV41_GEMM_K4_MASK");
        if (k4_mask_env && *k4_mask_env) {
            char *end;
            unsigned long v = strtoul(k4_mask_env, &end, 0);
            if (*end || v == 0 || v > 15) { fprintf(stderr, "server: invalid DSV41_GEMM_K4_MASK (want 1..15)\n"); return 2; }
            mask = (int)v;
        }
        dsv41_kernels_use_gemm_k4_mask(mask);
        fprintf(stderr, "server: GEMM M in 65..%u (mask=%d) runs k_dsv41_gemm_mxfp8_m32x32_k4.bin (32x32, block %u, LDS %u, ks=1)\n",
                (unsigned)PL_MAX_M, mask, PL_GEMM_K4_BLOCK, PL_GEMM_K4_LDS);
    }
    const char *m16_env = getenv("DSV41_GEMM_M16_INREG");
    if (m16_env && !strcmp(m16_env, "1")) {
        if (!plane_on) { fprintf(stderr, "server: DSV41_GEMM_M16_INREG=1 requires DSV41_GEMM_PLANE=1\n"); return 2; }
        dsv41_kernels_use_gemm_m16_inreg(1);
        dsv41_engine_use_gemm_m16_inreg(1);
        fprintf(stderr, "server: GEMM M <= 16 runs k_dsv41_gemm_mxfp8_m16x32_inreg.bin (ks=1 fused epi)\n");
    }
    const char *k8_env = getenv("DSV41_GEMM_K8");
    if (k8_env && *k8_env) {
        char *end = NULL;
        const unsigned long v = strtoul(k8_env, &end, 0);
        if (*end || v == 0 || v > 31) { fprintf(stderr, "server: invalid DSV41_GEMM_K8 (want mask 1..31)\n"); return 2; }
        if (!plane_on) { fprintf(stderr, "server: DSV41_GEMM_K8 requires DSV41_GEMM_PLANE=1\n"); return 2; }
        dsv41_kernels_use_gemm_k8_mask((int)v);
        fprintf(stderr, "server: GEMM M <= 16 mask %lu runs the 8-wave in-LDS split-K blobs (m16x32_k8 / m16x16_k8)\n", v);
    }
    const char *dn_tile_env = getenv("DSV41_MOE_DN_TILE");
    const int dn_tile_on = dn_tile_env && !strcmp(dn_tile_env, "1");
    if (dn_tile_on) {
        dsv41_engine_use_dn_tile(1);
        fprintf(stderr, "server: routed MoE DN uses 16xK128 tiled layout (*_tile.bin + loader dn_pack_tp4)\n");
    }
    const char *dn_big_env = getenv("DSV41_MOE_DN_BIG");
    const int dn_big_on = dn_big_env && !strcmp(dn_big_env, "1");
    if (dn_big_on) {
        if (!dn_tile_on) { fprintf(stderr, "server: DSV41_MOE_DN_BIG=1 requires DSV41_MOE_DN_TILE=1\n"); return 2; }
        dsv41_kernels_use_dn_big(1);
        fprintf(stderr, "server: routed DN M > %u runs k_dsv41_moe_dn_w4a8_k640_big_tile.bin (block %u, LDS %u)\n",
                (unsigned)PL_MAX_M, PL_DN_BIG_BLOCK, PL_DN_BIG_LDS);
    }
    const char *amin = getenv("DSV41_ATTN_INV_MIN_M");
    if (amin && *amin) {
        char *end;
        unsigned long m = strtoul(amin, &end, 10);
        if (*end || m > 4096) { fprintf(stderr, "invalid DSV41_ATTN_INV_MIN_M\n"); return 2; }
        dsv41_kernels_use_attn_inv((uint32_t)m);
    }
    const char *rt_v2_env = getenv("DSV41_ROUTER_BIG_V2");
    const char *rt_v3_env = getenv("DSV41_ROUTER_V3");
    const int rt_v2_on = rt_v2_env && !strcmp(rt_v2_env, "1");
    const int rt_v3_on = rt_v3_env && !strcmp(rt_v3_env, "1");
    if (rt_v2_on && rt_v3_on) {
        fprintf(stderr, "server: DSV41_ROUTER_V3=1 and DSV41_ROUTER_BIG_V2=1 are mutually exclusive\n"); return 2;
    }
    if (rt_v3_on) {
        dsv41_kernels_use_router_v3(1);
        dsv41_engine_use_router_v3(1);
        fprintf(stderr, "server: router M > %u runs k_dsv41_router_v3.bin (LDS %u)\n",
                (unsigned)PL_MAX_M, PL_ROUTER_V3_LDS);
    } else if (rt_v2_on) {
        dsv41_kernels_use_router_big_v2(1);
        dsv41_engine_use_router_big_v2(1);
        fprintf(stderr, "server: router M > %u runs k_dsv41_router_big_v2.bin (LDS %u)\n",
                (unsigned)PL_MAX_M, PL_ROUTER_BIG_V2_LDS);
    }
    const char *tg1 = getenv("DSV41_SEAM_TG1");
    if (tg1 && !strcmp(tg1, "1")) { dsv41_kernels_use_seam_tg1(1); fprintf(stderr, "server: seam M <= %u runs k_dsv41_hc_seam_tg1.bin (1-token groups)\n", PL_SEAM_TG1_MAX_M); }
    const char *scl = getenv("DSV41_SEAM_CLUSTER");
    if (scl && !strcmp(scl, "1")) {
        const char *sp = getenv("DSV41_SEAM_PUSH");
        if (!(tg1 && !strcmp(tg1, "1")) || !(sp && !strcmp(sp, "1"))) {
            fprintf(stderr, "server: DSV41_SEAM_CLUSTER=1 needs DSV41_SEAM_TG1=1 and DSV41_SEAM_PUSH=1\n");
            return 2;
        }
        dsv41_kernels_use_seam_cluster(1);
        fprintf(stderr, "server: seam tg1 launches as 10-workgroup clusters (seam v12 blob, cluster-packet runtime)\n");
    }
    const char *spush = getenv("DSV41_SEAM_PUSH");
    if (spush && !strcmp(spush, "1")) { dsv41_engine_use_seam_push(1); fprintf(stderr, "server: seam runs the push builds (k_dsv41_hc_seam*_push.bin)\n"); }
    const char *tg16 = getenv("DSV41_SEAM_TG16");
    if (tg16 && !strcmp(tg16, "1")) {
        const char *ps = getenv("DSV41_SEAM_PUSH");
        if (!ps || strcmp(ps, "1")) { fprintf(stderr, "server: DSV41_SEAM_TG16=1 needs DSV41_SEAM_PUSH=1 (push-only build)\n"); return 2; }
        dsv41_kernels_use_seam_tg16(1);
        fprintf(stderr, "server: seam M > %u runs k_dsv41_hc_seam_tg16_push.bin (16-token groups, WMMA mixes)\n", PL_SEAM_TG16_MIN_M);
    }
    const char *tg8 = getenv("DSV41_SEAM_TG8");
    if (tg8 && !strcmp(tg8, "1")) {
        const char *ps = getenv("DSV41_SEAM_PUSH");
        if (!ps || strcmp(ps, "1")) { fprintf(stderr, "server: DSV41_SEAM_TG8=1 needs DSV41_SEAM_PUSH=1 (push-only build)\n"); return 2; }
        unsigned long lo = PL_SEAM_TG8_MIN_M, hi = PL_SEAM_TG8_MAX_M;
        const char *s_lo = getenv("DSV41_SEAM_TG8_MIN"), *s_hi = getenv("DSV41_SEAM_TG8_MAX");
        char *end;
        if (s_lo && *s_lo) { lo = strtoul(s_lo, &end, 10); if (*end) lo = 0; else if (!lo) lo = 1; }
        if (s_hi && *s_hi) { hi = strtoul(s_hi, &end, 10); if (*end) hi = 0; }
        if (lo < PL_SEAM_TG1_MAX_M || hi <= lo || hi > PL_MAX_M_BIG) {
            fprintf(stderr, "server: DSV41_SEAM_TG8_MIN/_MAX need %u <= min < max <= %u\n", PL_SEAM_TG1_MAX_M, (unsigned)PL_MAX_M_BIG); return 2;
        }
        dsv41_kernels_use_seam_tg8(1, (uint32_t)lo, (uint32_t)hi);
        fprintf(stderr, "server: seam %lu < M <= %lu runs k_dsv41_hc_seam_tg8_push.bin (8-token groups, wide phase 1)\n", lo, hi);
    }
    const char *kv4 = getenv("DSV41_KV4");
    if (kv4 && !strcmp(kv4, "1")) {   /* before engine init (blob variants) and kvmem init (row sizes) */
        dsv41_kernels_use_kv4(1);
        fprintf(stderr, "server: KV4: compressed pools FP4 (%u + %u B/row), attention + CSA2 of layers 2..39 run the _kv4 blobs\n",
                PL_KV4_ROW, PL_KV4_SC);
    }
    const char *tg2 = getenv("DSV41_SEAM_TG2");
    if (tg2 && !strcmp(tg2, "1")) { dsv41_kernels_use_seam_tg2(1); fprintf(stderr, "server: seam M <= %u (above the tg1 range) runs k_dsv41_hc_seam_tg2.bin (2-token groups)\n", PL_SEAM_TG2_MAX_M); }
    if (dsv41_engine_init(&e, EN_RANKS, big ? big : PL_MAX_M, flags, max_pos, dirs, allow_missing, &why)) {
        fprintf(stderr, "server: engine init: %s\n", why); return 1;
    }
    if (dsv41_attn_inv_enabled() && (!e.kern[K_ATTN_INV].code[0] ||
        (dsv41_kv4() && !e.kern_kv4[K_ATTN_INV].code[0]))) {
        fprintf(stderr, "missing selected H16 fused attention blob\n"); return 2;
    }
    if (dsv41_kv4() && (!e.kern_kv4[K_ATTN].code[0] || !e.kern_kv4[K_CSA2].code[0])) {   /* even with missing blobs allowed:
        an FP8 attention or CSA2 on FP4 pools reads and writes past the rows */
        fprintf(stderr, "server: DSV41_KV4=1 needs k_dsv41_attn_a8w8_h16_kv4.bin and k_dsv41_csa2_compress_kv4.bin in --blobs\n");
        return 2;
    }
    if (host_threads && dsv41_engine_threads(&e, 1)) { fprintf(stderr, "server: host worker threads\n"); return 1; }
    /* each worker fills its GPU's queue (serial while the profiler is attached); off by default until the
     * GPU A/B: a queue-writer race would corrupt AQL packets */
    e.par_enqueue = host_threads && par_enqueue;
    if (readback) {   /* stage step results into coherent host memory with one seg-copy launch per rank */
        FILE *bf = fopen(seg_blob, "rb");
        static uint8_t rblob[1 << 16];
        const size_t rbn = bf ? fread(rblob, 1, sizeof rblob, bf) : 0;
        if (bf) fclose(bf);
        if (dsv41_engine_readback(&e, rblob, rbn, &why)) { fprintf(stderr, "server: readback: %s (%s)\n", why, seg_blob); return 1; }
        fprintf(stderr, "server: readback staging on (%u buffers per rank)\n", e.rb_nseg);
    }
#ifdef SV_DRY
    fake_mt = e.par_enqueue;
#endif
    /* ---- weights */
    const Dsv41MemOps ops = {NULL, m_vram, m_free_vram, m_host, m_free_host, NULL, NULL};
    Dsv41LoadConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.model_dir = model_dir; lc.max_m = big ? big : PL_MAX_M; lc.max_ctx = max_pos;   /* <= 2^20 (ctx limit above) */
    lc.skip_fused_shared_fp8 = !(flags & PL_FUSE_SHARED);
    lc.tile_moe_gu = gu_tile_on;
    lc.tile_moe_dn = dn_tile_on;
    lc.plane_gemm = plane_on;
#ifdef SV_DRY
    lc.dry_plan_only = 1;
#endif
    char err[512] = "";
    if (dsv41_model_load(&lc, &ops, &model, err, sizeof err) < 0) { fprintf(stderr, "server: model load: %s\n", err); return 1; }
    fprintf(stderr, "server: weights %.2f GB + scratch %.2f GB per rank, Engram host %.2f GB, %u tensors\n",
            model.weight_vram_per_rank[0] / 1e9, model.scratch_vram_per_rank[0] / 1e9, model.total_host_engram_bytes / 1e9,
            model.tensors_loaded ? model.tensors_loaded : model.tensors_verified);
    /* ---- KV memory: full pool `pages`, SWA pool the same page ids (the serving core shares them) */
    if (dsv41_kvmem_init(&km, &e, &x, pages, swa_pages, 4 * max_reqs, &why)) { fprintf(stderr, "server: kvmem: %s\n", why); return 1; }
    fprintf(stderr, "server: KV %u full + %u SWA pages (%u per request, %u requests) = %.2f GB per rank\n", pages, swa_pages,
            max_pages_req, max_reqs, km.bytes_per_rank / 1e9);
    /* ---- bindings */
    float *rot_plain = malloc((size_t)max_pos * 64 * sizeof(float)), *rot_yarn = malloc((size_t)max_pos * 64 * sizeof(float));
    if (!rot_plain || !rot_yarn) { fprintf(stderr, "server: RoPE tables\n"); return 1; }
    dsv41_rope_table(rot_plain, max_pos, 0);
    dsv41_rope_table(rot_yarn, max_pos, 1);
    /* index tiles: closed-form bound over all run widths: B live runs x (ratio-2 dense C/128 + source dense C/64 + reindex min(C, 16384)/64), >= 1 */
    /* index tiles of one step: per run, so per step runs (16, or DSV41_MAX_RUNS for plain decode) */
    const uint64_t C = max_pos, R = plain ? DSV41_MAX_RUNS : DSV41_DRAFT_MAX, B = max_reqs < R ? max_reqs : R;   /* DSpark: <= DSV41_DRAFT_MAX runs (16) */
    const uint64_t tiles64 = B * ((C + 127) / 128 + (C + 63) / 64 + ((C < 16384 ? C : 16384) + 63) / 64);
    const uint32_t tiles = tiles64 ? (uint32_t)tiles64 : 1;
    const char *use_stage = getenv("DSV41_INDEX_STAGE"), *use_tc = getenv("DSV41_TILE_CACHE");
    /* index tile cache (opt-in, DSV41_TILE_CACHE=1, needs DSV41_INDEX_STAGE=1): per-slot dense tiles after the
     * packed ones on every rank and in the stage (dsv41_engine.h Dsv41TileCache); one allocation each */
    const int tc_on = use_tc && !strcmp(use_tc, "1");
    const uint32_t tc_t1 = (max_pages_req + 3) / 4, tc_t2 = (max_pages_req + 7) / 8;
    const uint64_t ct = tc_on ? (uint64_t)max_reqs * (tc_t1 + tc_t2) : 0;
    if (ct + tiles > UINT32_MAX / 2) { fprintf(stderr, "server: tile cache too large\n"); return 1; }
    if (tc_on && !(use_stage && !strcmp(use_stage, "1"))) { fprintf(stderr, "server: DSV41_TILE_CACHE=1 needs DSV41_INDEX_STAGE=1\n"); return 2; }
    if (use_stage && !strcmp(use_stage, "1")) {
        static Dsv41IndexStage stage;
        stage.tiles = aligned_alloc(64, ((size_t)(tiles + ct) * sizeof *stage.tiles + 63) & ~(size_t)63);
        if (!stage.tiles) { fprintf(stderr, "server: index staging allocation failed\n"); return 1; }
        stage.capacity = (uint32_t)(tiles + ct);
        e.index_stage = &stage;
    }
    for (int r = 0; r < EN_RANKS; ++r) {
        Dsv41Bind *b = &e.bind[r];
        b->w = (const Dsv41WRef (*)[W_COUNT])model.w[r];
        b->ext[B_IDX_SCORE] = model.idx_score_va[r];
        x.d[r].weights = model.draft_weights[r];
        x.g[r] = model.engram_base[r];
        Dsv41IndexSetup *in = &x.in[r];
        in->tiles = gpu_buf(r, (size_t)(tiles + ct) * sizeof(Dsv41IndexTile));
        in->tile_count = tiles; in->cache_tiles = (uint32_t)ct;   /* tile_count: the packed part */
        in->words = model.idx_score_words;
        in->candidates = (Dsv41IndexCandidates *)(uintptr_t)model.idx_cand_va[r];
        in->candidate_count = model.idx_cand_count;
        in->rot = rot_yarn; in->rot_rows = max_pos;
        x.wire[r] = gpu_buf(r, sizeof(Dsv41TextWire));
        x.out[r] = gpu_buf(r, sizeof(Dsv41IndexBound));
        if (!in->tiles || !x.wire[r] || !x.out[r] || !b->ext[B_IDX_SCORE] || (model.idx_cand_count && !in->candidates)) {
            fprintf(stderr, "server: rank %d buffers: tiles %d wire %d out %d (loader index scratch %d, candidates %d, %u words, %u cands)\n",
                    r, !!in->tiles, !!x.wire[r], !!x.out[r], !!b->ext[B_IDX_SCORE], !!in->candidates, model.idx_score_words,
                    model.idx_cand_count);
            return 1;
        }
    }
    if (dsv41_engram_init_spec(1, 2, spec) || dsv41_engram_init_spec(14, 2, spec + 1)) { fprintf(stderr, "server: Engram spec\n"); return 1; }
    const Dsv41TextConfig cfg = {lut, spec, rot_plain, max_pos, 0, 0};
    /* block tables: the index select kernel reads the full page table on the device (device_pids = pages,
     * 05:38), so both live in coherent host memory mapped on every GPU */
    uint64_t bt_va;
    uint32_t *bt_full = m_host(NULL, (size_t)max_reqs * max_pages_req * 4, &bt_va);
    uint32_t *bt_swa = m_host(NULL, (size_t)max_reqs * max_pages_req * 4, &bt_va);
    if (bt_full) memset(bt_full, 0, (size_t)max_reqs * max_pages_req * 4);
    if (bt_swa) memset(bt_swa, 0, (size_t)max_reqs * max_pages_req * 4);
    if (!bt_full || !bt_swa) { fprintf(stderr, "server: block tables\n"); return 1; }
    dsv41_serve_big(big);
    dsv41_serve_big_mixed(big_mixed);
    dsv41_serve_plain(plain);
    if (conf_sched > 1 || (conf_sched && (plain || conf_fixed <= 0 || conf_expert < 0))) {
        fprintf(stderr, "--conf-sched 1 needs DSpark (not --plain-decode) and a positive --conf-model\n"); return 2;
    }
    dsv41_serve_conf_sched(conf_sched ? conf_fixed : 0.0, conf_expert);
    dsv41_serve_conf_temps(conf_has_t ? conf_t : NULL);
    FILE *conf_log = NULL;
    if (conf_log_path) {
        if (plain) { fprintf(stderr, "--conf-log needs DSpark\n"); return 2; }
        if (!(conf_log = fopen(conf_log_path, "wb"))) { fprintf(stderr, "cannot open --conf-log %s\n", conf_log_path); return 2; }
        dsv41_serve_conf_log(conf_log);
    }
    if (dsv41_serve_init2(&sv, &e, &x, &cfg, max_reqs, max_pages_req, pages, swa_pages, bt_full, bt_swa, 1 /* config.json eos_token_id */, &why)) {
        fprintf(stderr, "server: serve init: %s\n", why); return 1;
    }
    sv.wait = wait_device;
    /* ---- index tile cache (opt-in, DSV41_TILE_CACHE=1, needs DSV41_INDEX_STAGE=1): per-slot dense tiles kept on
     * every rank, rebuilt from first_position on only (dsv41_engine.h Dsv41TileCache) */
    static Dsv41TileCache tcache;
    if (tc_on) {   /* buffers sized above (stage and every rank: tiles + ct) */
        tcache.bt = bt_full; tcache.stride = max_pages_req; tcache.slots = max_reqs;
        tcache.t1 = tc_t1; tcache.t2 = tc_t2; tcache.base = tiles;
        tcache.gen = sv.tc_gen;
        tcache.seen = calloc(max_reqs, 4); tcache.valid = calloc(2ull * max_reqs, 4); tcache.used_at = calloc(max_reqs, 8);
        if (!tcache.seen || !tcache.valid || !tcache.used_at) { fprintf(stderr, "server: tile cache allocation\n"); return 1; }
        memset(tcache.seen, 0xff, max_reqs * 4);   /* never equal to a gen at the first step: valid starts at 0 */
        e.tcache = &tcache;
        fprintf(stderr, "server: index tile cache: %u slots x %u tiles, %.1f MB per rank\n", max_reqs, tcache.t1 + tcache.t2,
                ct * sizeof(Dsv41IndexTile) / 1e6);
    }
    /* ---- KV offload (opt-in): radix pages <-> host tiers in shared GTT, copies by the seg-copy kernel */
    if (host_pages) {
        if (!host_swa_pages) host_swa_pages = host_pages / 8 > 64 ? host_pages / 8 : 64;
        FILE *bf = fopen(seg_blob, "rb");
        static uint8_t blob[1 << 20];
        const size_t bn = bf ? fread(blob, 1, sizeof blob, bf) : 0;
        if (bf) fclose(bf);
        if (!bn) { fprintf(stderr, "server: seg-copy blob %s\n", seg_blob); return 1; }
        /* 8192 segments per batch = 512 full pages (16 planes); 16 batches: a 128K-token restore */
        if (dsv41_kv_xfer_init(&xf, EN_RANKS, blob, bn, 8192, 0, &why) ||
            dsv41_kv_xfer_pool(&xf, 0, km.n_full, (const Dsv41Plane (*)[XF_MAX_PLANES])km.full, pages) ||
            dsv41_kv_xfer_pool(&xf, 1, km.n_swa, (const Dsv41Plane (*)[XF_MAX_PLANES])km.swa, swa_pages)) {
            fprintf(stderr, "server: kv xfer: %s\n", why); return 1;
        }
        uint64_t va;
        void *af = m_host(NULL, (size_t)host_pages * xf.page_bytes[0], &va);
        void *as = m_host(NULL, (size_t)host_swa_pages * xf.page_bytes[1], &va);
        if (!af || !as || dsv41_serve_offload_init(&sv, &ofl, host_pages, host_swa_pages, af, as, xf.page_bytes[0], xf.page_bytes[1],
                                                   &xf, dsv41_kv_copy_submit, dsv41_kv_copy_done, xf_kick, &xf, 0, &why)) {
            fprintf(stderr, "server: offload: %s\n", af && as ? why : "host tier memory"); return 1;
        }
        e.pre_step = xf_flush; e.pre_step_ctx = &xf;
        ofl.fit = xf_fit; ofl.fit_ctx = &xf;
        fprintf(stderr, "server: KV offload on: host %u full + %u SWA pages = %.2f GB (shared GTT)\n", host_pages, host_swa_pages,
                ((double)host_pages * xf.page_bytes[0] + (double)host_swa_pages * xf.page_bytes[1]) / 1e9);
    }
    if (synth) {
        sv.synthetic_405 = 1; sv.synthetic_seed = seed;
        fprintf(stderr, "server: WARNING synthetic acceptance 4.05 is ON: output text is not valid for accuracy\n");
    }
    if (dsv41_http_init(&hs, &sv, (uint16_t)port, &why)) { fprintf(stderr, "server: http: %s\n", why); return 1; }
    const char *rbud = getenv("DSV41_HTTP_READ_BUDGET");   /* opt-in: extra request-body bytes read per poll */
    if (rbud && *rbud) {
        hs.read_budget = strtoull(rbud, NULL, 0);
        fprintf(stderr, "server: http extra reads per poll: %llu B shared, up to %d reads per connection\n",
                (unsigned long long)hs.read_budget, HT_READS_PER_POLL);
    }
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal); signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "server: listening on port %u (max %u requests, context %u, flags %u)\n", hs.port, max_reqs, ctx, flags);
    fflush(stderr);
    int rc = 0;
    while (!stop_flag && (!max_steps || sv.steps < max_steps)) {
        if (dsv41_http_poll(&hs, 50, &why) < 0) { fprintf(stderr, "server: step failed: %s\n", why); rc = 1; break; }
    }
    fprintf(stderr, "server: %llu steps (%llu seed, %llu verify, %llu mixed), %llu rows, acceptance %.3f, %llu streams, %llu radix resumes\n",
            (unsigned long long)sv.steps, (unsigned long long)sv.seed_steps, (unsigned long long)sv.verify_steps,
            (unsigned long long)sv.mixed_steps, (unsigned long long)sv.rows,
            sv.verify_runs ? (double)sv.accepted / sv.verify_runs : 0.0, (unsigned long long)hs.served,
            (unsigned long long)sv.radix_resumes);
    fprintf(stderr, "server: largest step %u rows, %u runs\n", sv.max_step_rows, sv.max_step_runs);
    if (conf_log) { dsv41_serve_conf_log(NULL); fclose(conf_log); }
    if (conf_sched)
        fprintf(stderr, "server: confidence schedule: %llu widths, mean %.2f verify rows (6 without), %llu lone at full width\n",
                (unsigned long long)sv.conf_runs, sv.conf_runs ? (double)sv.conf_rows / (double)sv.conf_runs : 0.0,
                (unsigned long long)sv.conf_lone);
    if (sv.big_steps)
        fprintf(stderr, "server: big prefill steps %llu, %.1f rows each\n", (unsigned long long)sv.big_steps,
                (double)sv.big_rows / (double)sv.big_steps);
    if (sv.steps)
        fprintf(stderr, "server: host us per step: batch %.1f, prepare %.1f, engine step %.1f, wait %.1f, finish %.1f\n",
                sv.ns_batch / 1e3 / sv.steps, sv.ns_prepare / 1e3 / sv.steps, sv.ns_step / 1e3 / sv.steps,
                sv.ns_wait / 1e3 / sv.steps, sv.ns_finish / 1e3 / sv.steps);
    if (sv.steps)
        fprintf(stderr, "server: engine us per step: plan %.1f, template check %.1f, index %.1f, kargs %.1f, enqueue %.1f\n",
                e.ns_plan / 1e3 / sv.steps, e.ns_tcheck / 1e3 / sv.steps, e.ns_index / 1e3 / sv.steps,
                e.ns_kargs / 1e3 / sv.steps, e.ns_enqueue / 1e3 / sv.steps);
    if (e.tcache && e.tcache->steps)
        fprintf(stderr, "server: index tile cache: %.1f tiles rebuilt per step (%llu steps, %llu same-slot runs packed)\n",
                (double)e.tcache->built / e.tcache->steps, (unsigned long long)e.tcache->steps,
                (unsigned long long)e.tcache->dup_runs);
    if (sv.verify_steps)
        fprintf(stderr, "server: decode (verify) steps only, us per step: prepare %.1f, engine step %.1f (index %.1f, kargs %.1f)\n",
                sv.ns_v_prepare / 1e3 / sv.verify_steps, sv.ns_v_step / 1e3 / sv.verify_steps,
                sv.ns_v_index / 1e3 / sv.verify_steps, sv.ns_v_kargs / 1e3 / sv.verify_steps);
    if (sv.steps)
        fprintf(stderr, "server: kernargs per step (4 ranks): %.1f KB built, %.1f KB written to device memory, diff %.1f us\n",
                e.karg_bytes_built / 1024.0 / sv.steps, e.karg_bytes_copied / 1024.0 / sv.steps, e.ns_kdiff / 1e3 / sv.steps);
    if (sv.steps && getenv("SV_KDIFF")) {
        fprintf(stderr, "server: template rebuilt on %llu steps, same on %llu; changed kernarg lines per same-template step:",
                (unsigned long long)e.kdiff_steps_rebuilt, (unsigned long long)e.kdiff_steps_same);
        for (int k = 0; k < K_COUNT; ++k)
            if (e.kdiff_lines[k]) fprintf(stderr, " %s %.2f", dsv41_kernels[k].blob, (double)e.kdiff_lines[k] / (e.kdiff_steps_same ? e.kdiff_steps_same : 1));
        fprintf(stderr, "\n");
    }
    if (sv.ofl)
        fprintf(stderr, "server: offload: %llu demote calls, %llu pages to host (%llu dropped), %llu restores (%llu pages, %llu fallbacks, %llu cancel waits, %llu fit waits), %llu kicks\n",
                (unsigned long long)ofl.demote_calls, (unsigned long long)ofl.eng.stat_demoted, (unsigned long long)ofl.eng.stat_demote_drop,
                (unsigned long long)ofl.restores_done, (unsigned long long)ofl.restore_pages, (unsigned long long)ofl.restore_fallbacks,
                (unsigned long long)ofl.cancel_waits, (unsigned long long)ofl.fit_waits,
                (unsigned long long)ofl.kicks);
    if (sv.ofl) dsv41_serve_offload_fini(&ofl);
#ifdef SV_DRY
    fprintf(stderr, "server: dry: at most %llu launches skipped (no builder or blob), %llu unbuilt per step\n",
            (unsigned long long)dry_skipped_max, (unsigned long long)dry_unbuilt_max);
#endif
    if (synth && sv.synthetic_full_runs)
        fprintf(stderr, "server: synthetic full-width acceptance %.3f over %llu runs\n",
                (double)sv.synthetic_full_accepted / sv.synthetic_full_runs, (unsigned long long)sv.synthetic_full_runs);
    dsv41_http_fini(&hs);
    dsv41_engine_fini(&e);
    return rc;
}
