/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Engine smoke (E3-X): layer-0 attention through the real planner, kernarg builders and step executor,
 * on one GPU playing the 4 TP ranks, against the golden fixture of kernels/smoke (cases/l0_attn.bin).
 *
 * Plan launches [3, 11) at MR = 4: wqkv_a GEMM, dual_qkv, wq_b GEMM + QROPE, attention, inv_rope,
 * wo_a GEMM + MXFP8, wo_b GEMM + Lamport push, seam. Inputs put in each rank's arena from the fixture:
 * XQ (x, xs), S1 = R, coef1 = coef_in, pos, swa_pids; the layer-0 window pool, the CSR lists and the
 * weights are bound through Dsv41Bind exactly as the E0 loader / scheduler will.
 *
 *   test_engine_l0 FIXTURE BLOB_DIR... [--dry]     (--dry needs the fake-kfd build: no GPU)
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_engine.h"
#include "dsv41_kargs_abi.h"

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern int64_t kfd_mgpu_sync_all(void);

#define MR 4u
#define D 5120u

static uint8_t *fx;
static size_t fxn;
static const void *rec(const char *name, size_t want) {
    size_t off = 8;
    while (off + 40 <= fxn) {
        uint64_t n;
        memcpy(&n, fx + off + 32, 8);
        if (!strncmp((const char *)fx + off, name, 32)) {
            if (want && n != want) { fprintf(stderr, "record %s: %llu bytes, want %zu\n", name, (unsigned long long)n, want); exit(1); }
            return fx + off + 40;
        }
        off += 40 + n;
    }
    fprintf(stderr, "record %s missing\n", name);
    exit(1);
}
static void *dev(size_t n) {
    void *p = kfd_mgpu_alloc_vram(0, (n + 4095) & ~(size_t)4095, KFD_ALLOC_VRAM_PUBLIC);
    if (!p) { fprintf(stderr, "alloc %zu failed\n", n); exit(1); }
    memset(p, 0, n);
    return p;
}
static uint64_t up(const char *name, size_t n) { void *d = dev(n); memcpy(d, rec(name, n), n); return (uint64_t)(uintptr_t)d; }
static uint64_t upr(int r, const char *name, size_t n) { char s[32]; snprintf(s, 32, "r%d.%s", r, name); return up(s, n); }
static const void *recr(const char *fmt, int r, size_t n) { char s[32]; snprintf(s, 32, fmt, r); return rec(s, n); }
static uint8_t *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = len > 0 ? malloc((size_t)len) : NULL;
    if (b && fread(b, 1, (size_t)len, f) != (size_t)len) { free(b); b = NULL; }
    fclose(f);
    *n = (size_t)len;
    return b;
}

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float e4m3f(uint8_t c) {
    int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return s ? -v : v;
}
static int fails;
#define FEQ(a, b, what) do { if ((long long)(a) != (long long)(b)) { printf("  FAIL launch %u rank %d %s = %lld, smoke uses %lld\n", li, r, what, (long long)(a), (long long)(b)); ++fails; } } while (0)
#define PEQ(a, b, what) do { if ((uint64_t)(uintptr_t)(a) != (uint64_t)(uintptr_t)(b)) { printf("  FAIL launch %u rank %d %s pointer\n", li, r, what); ++fails; } } while (0)

/* builder kargs vs the scalar values the smoke harness uses for the same stage (smoke/test_layer_smoke.c)
 * and vs the weights bound for this rank; pointers into the arena are covered by plan/test_kargs */
static void compare_with_smoke(const Dsv41Engine *e, const Dsv41WRef (*W)[PL_LAYERS + 1][W_COUNT], const void *pool_kv[4]) {
    for (int r = 0; r < EN_RANKS; ++r)
        for (uint32_t li = 3; li < 11; ++li) {
            const uint8_t *k = e->kargs[r] + e->off[r][li];
            const Dsv41Launch *l = &e->plan[r].l[li];
            const Dsv41WRef *w = &W[r][0][l->wt];
            if (l->kernel == K_GEMM_M1) {
                const GemmKargs *g = (const GemmKargs *)k;
                PEQ(g->wp, w->a, "wp"); PEQ(g->ws, w->b, "ws");
                FEQ(g->M, MR, "MR"); FEQ(g->out_bf16, 0, "out_bf16");
                FEQ(g->epi.zero_after, g->epi.mode != EPI_NONE, "zero_after");
                switch (l->wt) {
                case W_WQKV_A: FEQ(g->N, 1792, "N"); FEQ(g->Kp, D, "Kp"); FEQ(g->groups, 1, "G"); FEQ(g->ldx, D, "ldx");
                    FEQ(g->epi.mode, EPI_NONE, "epi"); break;
                case W_WQ_B: FEQ(g->N, 8192, "N"); FEQ(g->Kp, 1280, "Kp"); FEQ(g->groups, 1, "G"); FEQ(g->ldx, 1280, "ldx");
                    FEQ(g->epi.mode, EPI_QROPE, "epi"); FEQ(g->epi.q_ld, 8192, "q_ld"); FEQ(g->epi.qs_ld, 256, "qs_ld");
                    PEQ(g->epi.rot, e->rot[r][0], "rot (theta 1e4)"); break;
                case W_WO_A: FEQ(g->N, 1024, "N"); FEQ(g->Kp, 4096, "Kp"); FEQ(g->groups, 2, "G"); FEQ(g->ldx, 8192, "ldx");
                    FEQ(g->x_g, 4096, "x_g"); FEQ(g->xs_g, 128, "xs_g"); FEQ(g->wp_g, 1024LL * 4096, "wp_g"); FEQ(g->ws_g, 32 * 128, "ws_g");
                    FEQ(g->epi.mode, EPI_MXFP8, "epi"); FEQ(g->epi.q_ld, 2048, "q_ld"); FEQ(g->epi.qs_ld, 64, "qs_ld"); break;
                case W_WO_B: FEQ(g->N, D, "N"); FEQ(g->Kp, 2048, "Kp"); FEQ(g->groups, 1, "G"); FEQ(g->ldx, 2048, "ldx");
                    FEQ(g->epi.mode, EPI_PUSH, "epi"); FEQ(g->epi.dst_ld, D, "dst_ld"); FEQ(g->epi.n_dst, 4, "n_dst");
                    for (int q = 0; q < 4; ++q)   /* sub-slot r of inbox1 on every rank q */
                        PEQ(g->epi.dst[q], (const uint8_t *)e->arena_va[q] + e->arena.off[B_INBOX1] + (size_t)r * e->arena.max_m * D * 2, "dst");
                    break;
                default: FEQ(l->wt, -1, "GEMM weight id");
                }
                /* the K-slice count the smoke harness picks for this shape */
                uint32_t nb = g->groups * g->N / 32, steps = g->Kp / 128, ks = 1;
                while (steps / (ks * 2) >= 4 && nb * ks * 2 <= 512) ks *= 2;
                FEQ(g->kslices, ks, "kslices");
                FEQ(e->grid[r][li], nb * ks, "grid");
            } else if (l->kernel == K_DUAL_QKV) {
                const Dsv41DualQkvPrepArgs *d = (const Dsv41DualQkvPrepArgs *)k;
                PEQ(d->q_norm_w, w->a, "q_norm"); PEQ(d->kv_norm_w, w->b, "kv_norm"); PEQ(d->swa_kv_ptr, pool_kv[r], "swa_kv");
                PEQ(d->rot, e->rot[r][0], "rot");
                FEQ(d->M, MR, "MR"); FEQ(d->ld_in, 1792, "ld_in"); FEQ(d->in_bf16, 0, "in_bf16");
                FEQ(d->flags & DSV41_E24A_FLAG_DIRECT_PHYS_ROW, DSV41_E24A_FLAG_DIRECT_PHYS_ROW, "DIRECT_PHYS_ROW");
                FEQ(e->grid[r][li], 2 * MR, "grid");
            } else if (l->kernel == K_ATTN) {
                const AttnKargs *a = (const AttnKargs *)k;
                PEQ(a->attn_sink_ptr, w->a, "sink"); PEQ(a->unified_kv_ptr, pool_kv[r], "unified kv"); PEQ(a->kv_ptr, pool_kv[r], "kv");
                FEQ(a->N, MR, "N"); FEQ(a->H, 16, "H"); FEQ(a->total_pages, 0, "total_pages"); FEQ(a->total_tokens, MR, "total_tokens");
                FEQ(a->stride_q_n, 8192, "stride_q_n"); FEQ(a->stride_q_h, 512, "stride_q_h");
                FEQ(a->stride_q_scale_n, 256, "stride_q_scale_n"); FEQ(a->stride_q_scale_h, 16, "stride_q_scale_h");
                FEQ(a->stride_o_n, 8192, "stride_o_n"); FEQ(a->stride_o_h, 512, "stride_o_h");
                FEQ(a->stride_unified_kv_page, 512, "kv page"); FEQ(a->stride_unified_kv_scale_page, 16, "kv sc page");
                FEQ(a->stride_kv_page, 512, "kv page"); FEQ(a->stride_kv_scale_page, 16, "kv sc page");
                FEQ(a->softmax_scale == 1.f / sqrtf(512.f), 1, "softmax_scale");
                FEQ(e->grid[r][li], MR, "grid");
            } else if (l->kernel == K_INV_ROPE) {
                const Dsv41InvRopePackArgs *v = (const Dsv41InvRopePackArgs *)k;
                PEQ(v->rot, e->rot[r][0], "rot");
                FEQ(v->M, MR, "MR"); FEQ(v->H == 0 ? 16 : v->H, 16, "H"); FEQ(v->in_f32, 0, "in_f32");
                FEQ(v->ld_in_m == 0 ? 8192 : v->ld_in_m, 8192, "ld_in_m");
                FEQ(e->grid[r][li], MR * 16, "grid");
            } else if (l->kernel == K_HC_SEAM) {
                const Dsv41HcSeamArgs *h = (const Dsv41HcSeamArgs *)k;
                PEQ(h->fn, w->a, "fn"); PEQ(h->base, w->b, "base"); PEQ(h->scale, w->c, "scale"); PEQ(h->norm_w, w->d, "norm_w");
                for (int q = 0; q < 4; ++q)
                    PEQ(h->src[q], (const uint8_t *)e->arena_va[r] + e->arena.off[B_INBOX1] + (size_t)q * e->arena.max_m * D * 2, "src");
                FEQ(h->src_ld, D, "src_ld"); FEQ(h->n_src, 4, "n_src"); FEQ(h->M, MR, "MR"); FEQ(h->sinkhorn_iters, 20, "iters");
                FEQ(h->src_kind, 1, "src_kind"); FEQ(h->norm_eps == 1e-20f, 1, "norm_eps"); FEQ(h->hc_eps == 1e-6f, 1, "hc_eps");
                FEQ(e->grid[r][li], 10, "grid");
            } else FEQ(l->kernel, -1, "kernel");
        }
}
static void verdict(const char *stage, const char *what, double v, double lim) {
    int ok = v <= lim;
    printf("  %-22s %-30s %10.3e (limit %.1e) %s\n", stage, what, v, lim, ok ? "PASS" : "FAIL");
    fails += !ok;
}
/* E4M3FN 0x7f / 0xff are NaN and E8M0 0xff is NaN: a code or scale like that is a failure, not +-480 */
static int has_nan_mx(const uint8_t *a, const uint8_t *as, size_t rows, size_t n) {
    for (size_t i = 0; i < rows * n; i++) if ((a[i] & 0x7f) == 0x7f) return 1;
    for (size_t i = 0; i < rows * (n / 32); i++) if (as[i] == 0xff) return 1;
    return 0;
}
static double rel_mx(const uint8_t *a, const uint8_t *as, const uint8_t *b, const uint8_t *bs, size_t rows, size_t n) {
    if (has_nan_mx(a, as, rows, n)) return INFINITY;
    double num = 0, den = 0;
    for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < n; i++) {
            double x = e4m3f(a[r * n + i]) * ldexp(1, as[r * (n / 32) + i / 32] - 127);
            double y = e4m3f(b[r * n + i]) * ldexp(1, bs[r * (n / 32) + i / 32] - 127);
            num += (x - y) * (x - y); den += y * y;
        }
    return sqrt(num / (den > 0 ? den : 1e-30));
}
static double rel_bf(const uint16_t *a, const uint16_t *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) { double x = bf2f(a[i]), y = bf2f(b[i]); num += (x - y) * (x - y); den += y * y; }
    return sqrt(num / (den > 0 ? den : 1e-30));
}
static double rel_f(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) { num += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); den += (double)b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1e-30));
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s FIXTURE BLOB_DIR... [--dry]\n", argv[0]); return 64; }
    int dry = !strcmp(argv[argc - 1], "--dry");
    if (dry) argc--;
#ifndef FAKE_KFD
    if (dry) { fprintf(stderr, "--dry needs the fake-kfd build (test_engine_l0_dry)\n"); return 64; }
#endif
    fx = slurp(argv[1], &fxn);
    if (!fx || fxn < 8 || memcmp(fx, "DSV4SMK1", 8)) { fprintf(stderr, "bad fixture %s\n", argv[1]); return 1; }
    const char *dirs[16] = {0};
    for (int i = 2; i < argc && i - 2 < 15; ++i) dirs[i - 2] = argv[i];

    static Dsv41Engine e;
    const char *why = "";
    /* load every blob that exists; the layer-0 range itself must be fully built (checked per step) */
    if (dsv41_engine_init(&e, 1, 16, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE, 4096, dirs, 1, &why)) {
        printf("engine init failed: %s\nENGINE_L0_FAIL\n", why);
        return 1;
    }
    e.allow_missing = 0;

    /* ---- weights (E0 layout = the smoke fixture layout) */
    static Dsv41WRef W[EN_RANKS][PL_LAYERS + 1][W_COUNT];
    const uint64_t wqkv = up("wqkv_a.wp", 1792ull * 5120), wqkvs = up("wqkv_a.ws", 56 * 160);
    const uint64_t qn = up("q_norm_w", 1280 * 2), kvn = up("kv_norm_w", 512 * 2);
    const uint64_t fn = up("hc_fn", 24 * 20480 * 4), base = up("hc_base", 24 * 4), scale = up("hc_scale", 3 * 4);
    const uint64_t fnw = up("ffn_norm_w", D * 2);
    for (int r = 0; r < EN_RANKS; ++r) {
        Dsv41WRef *w = W[r][0];
        w[W_WQKV_A] = (Dsv41WRef){wqkv, wqkvs, 0, 0};
        w[W_QKV_NORMS] = (Dsv41WRef){qn, kvn, 0, 0};
        w[W_HC_FFN] = (Dsv41WRef){fn, base, scale, fnw};
        w[W_WQ_B] = (Dsv41WRef){upr(r, "wq_b.wp", 8192ull * 1280), upr(r, "wq_b.ws", 256 * 40), 0, 0};
        w[W_WO_A] = (Dsv41WRef){upr(r, "wo_a.wp", 2ull * 1024 * 4096), upr(r, "wo_a.ws", 2 * 32 * 128), 0, 0};
        w[W_WO_B] = (Dsv41WRef){upr(r, "wo_b.wp", 5120ull * 2048), upr(r, "wo_b.ws", 160 * 64), 0, 0};
        w[W_SINK] = (Dsv41WRef){upr(r, "sink", 16 * 4), 0, 0, 0};
        e.bind[r].w = (const Dsv41WRef (*)[W_COUNT])W[r];
    }
    /* ---- window pool + CSR (row j attends window rows 0..j) */
    const int ptr_h[MR + 1] = {0, 1, 3, 6, 10}, idx_h[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3}, zero_h[MR + 1] = {0};
    int *ptr_w = dev(sizeof ptr_h), *idx_w = dev(sizeof idx_h), *ptr_c = dev(sizeof zero_h);
    memcpy(ptr_w, ptr_h, sizeof ptr_h); memcpy(idx_w, idx_h, sizeof idx_h); memcpy(ptr_c, zero_h, sizeof zero_h);
    uint8_t *kv[EN_RANKS], *kvs[EN_RANKS];
    for (int r = 0; r < EN_RANKS; ++r) {
        Dsv41Bind *b = &e.bind[r];
        kv[r] = dev(16 * 512); kvs[r] = dev(16 * 16);
        b->pool[0].swa_kv = (uint64_t)(uintptr_t)kv[r]; b->pool[0].swa_sc = (uint64_t)(uintptr_t)kvs[r];
        b->csr[0] = (Dsv41Csr){(uint64_t)(uintptr_t)ptr_c, (uint64_t)(uintptr_t)idx_w, (uint64_t)(uintptr_t)ptr_w,
                               (uint64_t)(uintptr_t)idx_w, 0, (int32_t)MR};
        /* ---- step inputs in the arena */
        uint8_t *xq = dsv41_engine_buf(&e, r, B_XQ);
        memcpy(xq, rec("x", MR * D), MR * D);
        memcpy(xq + (size_t)e.arena.max_m * D, rec("xs", MR * 160), MR * 160);
        memcpy(dsv41_engine_buf(&e, r, B_S1), rec("R", MR * 4 * D * 2), MR * 4 * D * 2);
        memcpy(dsv41_engine_buf(&e, r, B_COEF1), rec("coef_in", MR * 24 * 4), MR * 24 * 4);
        memcpy(dsv41_engine_buf(&e, r, B_POS), rec("pos", MR * 4), MR * 4);
        const uint32_t pids[MR] = {0, 1, 2, 3};
        memcpy(dsv41_engine_buf(&e, r, B_SWA_PIDS), pids, sizeof pids);
    }
    atomic_thread_fence(memory_order_seq_cst);

    /* ---- the step range must be exactly layer-0 attention */
    if (dsv41_engine_prepare(&e, MR, &why)) { printf("prepare failed: %s\nENGINE_L0_FAIL\n", why); return 1; }
    static const int want[8] = {K_GEMM_M1, K_DUAL_QKV, K_GEMM_M1, K_ATTN, K_INV_ROPE, K_GEMM_M1, K_GEMM_M1, K_HC_SEAM};
    for (int i = 0; i < 8; ++i)
        if (e.plan[0].l[3 + i].kernel != want[i] || e.plan[0].l[3 + i].layer != 0) {
            printf("plan launch %d is kernel %u layer %u, want kernel %d layer 0\nENGINE_L0_FAIL\n", 3 + i,
                   e.plan[0].l[3 + i].kernel, e.plan[0].l[3 + i].layer, want[i]);
            return 1;
        }
    if (dsv41_engine_step_range(&e, MR, 3, 11, &why)) { printf("step failed: %s\nENGINE_L0_FAIL\n", why); return 1; }
    printf("enqueued %u launches (8 plan launches x 4 ranks) on GPU 0\n", e.last_enqueued);
    if (e.last_enqueued != 32) { printf("ENGINE_L0_FAIL\n"); return 1; }
    {
        const void *pool_kv[4] = {kv[0], kv[1], kv[2], kv[3]};
        compare_with_smoke(&e, (const Dsv41WRef (*)[PL_LAYERS + 1][W_COUNT])W, pool_kv);
        printf("builder kargs vs smoke harness values: %s\n", fails ? "MISMATCH" : "match");
        if (dry) {   /* self-test: a wrong push destination count on rank 2 must be caught */
            GemmKargs *g = (GemmKargs *)(e.kargs[2] + e.off[2][9]);
            const int keep = fails, nd = g->epi.n_dst;
            g->epi.n_dst = 3;
            compare_with_smoke(&e, (const Dsv41WRef (*)[PL_LAYERS + 1][W_COUNT])W, pool_kv);
            const int caught = fails > keep;
            fails = keep; g->epi.n_dst = nd;
            printf("mutation n_dst 4 -> 3 on rank 2: %s\n", caught ? "caught PASS" : "missed FAIL");
            fails += !caught;
        }
    }
    if (dry) { dsv41_engine_fini(&e); printf(fails ? "ENGINE_L0_FAIL\n" : "ENGINE_L0_DRY_OK\n"); return fails != 0; }
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { printf("sync failed (%lld)\nENGINE_L0_FAIL\n", (long long)rc); return 2; }

    /* ---- checks (limits of the smoke CHAINED pass) */
    for (int r = 0; r < EN_RANKS; ++r) {
        char st[32];
        snprintf(st, 32, "rank %d", r);
        verdict(st, "SWA kv rows MXFP8 rel", rel_mx(kv[r], kvs[r], rec("e.kv", MR * 512), rec("e.kvs", MR * 16), MR, 512), 3e-2);
        const uint8_t *q8 = dsv41_engine_buf(&e, r, B_Q8), *q8s = q8 + (size_t)e.arena.max_m * 8192;
        const uint16_t *eq = recr("e%d.q", r, MR * 8192 * 2);
        double num = 0, den = 0;
        int qnan = 0;
        for (size_t i = 0; i < MR * 8192; i++) qnan |= (q8[i] & 0x7f) == 0x7f;
        for (size_t t = 0; t < MR; t++) for (size_t j = 0; j < 256; j++) qnan |= q8s[t * 256 + j] == 0xff;
        for (size_t i = 0; i < MR * 8192; i++) {
            double v = e4m3f(q8[i]) * ldexp(1, q8s[(i / 8192) * 256 + (i % 8192) / 32] - 127), w = bf2f(eq[i]);
            num += (v - w) * (v - w); den += w * w;
        }
        verdict(st, "FP8 Q rel vs golden bf16 Q", qnan ? INFINITY : sqrt(num / den), 4e-2);
        verdict(st, "attention bf16 rel", rel_bf(dsv41_engine_buf(&e, r, B_ATTN_OUT), recr("e%d.attn", r, MR * 8192 * 2), MR * 8192), 5e-2);
        verdict(st, "seam S rel", rel_bf(dsv41_engine_buf(&e, r, B_S0), rec("e.S", MR * 4 * D * 2), MR * 4 * D), 6e-2);
        verdict(st, "seam xb rel", rel_bf(dsv41_engine_buf(&e, r, B_XB), rec("e.xb", MR * D * 2), MR * D), 6e-2);
        verdict(st, "seam xn rel", rel_bf(dsv41_engine_buf(&e, r, B_XN), rec("e.xn", MR * D * 2), MR * D), 6e-2);
        verdict(st, "seam coef_out rel", rel_f(dsv41_engine_buf(&e, r, B_COEF0), rec("e.coef", MR * 24 * 4), MR * 24), 1e-2);
        /* every rank runs the same replicated seam on the same 4 partials: bitwise equal */
        if (r) verdict(st, "S bytes differ from rank 0", (double)memcmp(dsv41_engine_buf(&e, r, B_S0), dsv41_engine_buf(&e, 0, B_S0), MR * 4 * D * 2) != 0, 0);
        const uint32_t *lerr = dsv41_engine_buf(&e, r, B_LAMPORT_ERR), *cn = dsv41_engine_buf(&e, r, B_COUNTERS);
        const uint32_t *ib = dsv41_engine_buf(&e, r, B_INBOX1);
        size_t unarmed = 0, left = 0;
        for (size_t i = 0; i < e.arena.size[B_INBOX1] / 4; ++i) unarmed += ib[i] != 0x80008000u;
        for (int i = 0; i < 1024; ++i) left += cn[i] != 0;
        verdict(st, "lamport_err + unarmed inbox1", (double)(*lerr + unarmed), 0);
        verdict(st, "counters not reset", (double)left, 0);
        /* PL_FUSE_ZERO: the GEMM f32 blocks are zero again after their epilogues */
        const float *qa = dsv41_engine_buf(&e, r, B_QKV_A), *qb = dsv41_engine_buf(&e, r, B_Q_B);
        const float *oa = dsv41_engine_buf(&e, r, B_WO_A_OUT), *pa = dsv41_engine_buf(&e, r, B_PARTIAL);
        size_t nz = 0;   /* whole buffers: also rows >= M must stay zero */
        for (size_t i = 0; i < e.arena.size[B_QKV_A] / 4; ++i) nz += qa[i] != 0.f;
        for (size_t i = 0; i < e.arena.size[B_Q_B] / 4; ++i) nz += qb[i] != 0.f;
        for (size_t i = 0; i < e.arena.size[B_WO_A_OUT] / 4; ++i) nz += oa[i] != 0.f;
        for (size_t i = 0; i < e.arena.size[B_PARTIAL] / 4; ++i) nz += pa[i] != 0.f;
        verdict(st, "qkv_a/q_b/wo_a_out/partial not zero", (double)nz, 0);
    }
    dsv41_engine_fini(&e);
    printf(fails ? "ENGINE_L0_FAIL (%d checks)\n" : "ENGINE_L0_PASS\n", fails);
    return fails ? 1 : 0;
}
