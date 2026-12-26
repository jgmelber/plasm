/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash step executor (E3-X). See dsv41_engine.h.
 */
#define _GNU_SOURCE   /* pthread_setaffinity_np, sched_getcpu (worker pinning) */
#define _POSIX_C_SOURCE 200809L
#include "dsv41_engine.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <stdatomic.h>
#include <string.h>
#include "../offload/dsv41_seg_copy.h"

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
#define KFD_ALLOC_VRAM_EXEC   0xF0000001u
extern int64_t kfd_mgpu_init(int);
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void   *kfd_mgpu_alloc_vram_p2p(int, uint64_t);
extern void    kfd_mgpu_enqueue(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern void    kfd_mgpu_enqueue_sys(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern void    kfd_mgpu_enqueue_nobar(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern void    kfd_mgpu_kick_all(void);
extern int64_t kfd_mgpu_sync_all(void);
extern void   *kfd_mgpu_alloc_shared(uint64_t);
extern void    kfd_mgpu_fini(void);
#define EN_RING_PKTS 4096u   /* MGPU_AQL_RING_PKTS: enqueue does not check for space */

#define D 5120u

void dsv41_rope_table(float *out, uint32_t max_pos, int yarn) {
    const int dim = 64;
    const float base = yarn ? 160000.0f : 10000.0f;
    float freqs[32];
    for (int j = 0; j < 32; ++j) freqs[j] = 1.0f / powf(base, (float)(2 * j) / (float)dim);
    if (yarn) {
        const double orig = 65536.0, factor = 16.0;
#define CORR(rot) ((double)dim * log(orig / ((rot) * 2.0 * 3.14159265358979323846)) / (2.0 * log((double)base)))
        const int low = (int)fmax(floor(CORR(32.0)), 0.0), high = (int)fmin(ceil(CORR(1.0)), dim - 1);
#undef CORR
        for (int j = 0; j < 32; ++j) {
            float ramp = ((float)j - (float)low) / fmaxf((float)(high - low), 1e-3f);
            ramp = ramp < 0.f ? 0.f : ramp > 1.f ? 1.f : ramp;
            const float smooth = 1.f - ramp;
            freqs[j] = freqs[j] / (float)factor * (1.f - smooth) + freqs[j] * smooth;
        }
    }
    for (uint32_t p = 0; p < max_pos; ++p)
        for (int j = 0; j < 32; ++j) {
            const float a = (float)p * freqs[j];
            out[((size_t)p * 32 + j) * 2] = cosf(a);
            out[((size_t)p * 32 + j) * 2 + 1] = sinf(a);
        }
}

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

/* load every blob that exists (unused registry gaps are fine); a blob that exists must match the kernel
 * table and the Plasm descriptor rules. Whether an active launch has code is checked per step. */
/* the code a launch runs: the big variant for M > PL_MAX_M where the kernel needs one */
static const Dsv41EngineKernel *ekern(const Dsv41Engine *e, const Dsv41Launch *l) {
    if (dsv41_launch_tg1(l)) return &e->kern_tg1[l->kernel];
    if (dsv41_launch_tg2(l)) return &e->kern_tg2[l->kernel];
    if (dsv41_launch_kv4(l)) return &e->kern_kv4[l->kernel];
    if (dsv41_launch_tg16(l)) return &e->kern_tg16[l->kernel];
    if (dsv41_launch_tg8(l)) return &e->kern_tg8[l->kernel];
    return dsv41_launch_big(l) ? &e->kern_big[l->kernel] : &e->kern[l->kernel];
}

/* seam push builds (HC_PUSH, v10): the seam family (HC_SEAM / POST / MIX, every group size) loads the
 * *_push.bin blobs, never the counter builds: the two protocols leave part in different states, so a
 * server must not mix them. Off by default. */
static int g_seam_push, g_gu_tile, g_dn_tile;
void dsv41_engine_use_seam_push(int on) { g_seam_push = on != 0; }
void dsv41_engine_use_gu_tile(int on) { g_gu_tile = on != 0; }
static int g_gemm_plane, g_gemm_big2d, g_gemm_m16_inreg, g_router_big_v2, g_router_v3;
void dsv41_engine_use_gemm_plane(int on) { g_gemm_plane = on != 0; }
void dsv41_engine_use_gemm_big2d(int on) { g_gemm_big2d = on != 0; }
void dsv41_engine_use_gemm_m16_inreg(int on) { g_gemm_m16_inreg = on != 0; }
void dsv41_engine_use_router_big_v2(int on) { g_router_big_v2 = on != 0; }
void dsv41_engine_use_router_v3(int on) { g_router_v3 = on != 0; }
void dsv41_engine_use_dn_tile(int on) { g_dn_tile = on != 0; }

static int load_kernels(Dsv41Engine *e, const char *const *dirs, const char **why) {
    if (g_gemm_big2d && !g_gemm_plane) { *why = "gemm_big2d requires gemm_plane"; return -2; }
    if (dsv41_gemm_m32_enabled() && !g_gemm_plane) { *why = "gemm_m32x64 requires gemm_plane"; return -2; }
    if (dsv41_gemm_k4_enabled() && !g_gemm_plane) { *why = "gemm_k4 requires gemm_plane"; return -2; }
    if (g_gemm_m16_inreg && !g_gemm_plane) { *why = "gemm_m16_inreg requires gemm_plane"; return -2; }
    if (g_router_v3 && g_router_big_v2) { *why = "router_v3 and router_big_v2 are mutually exclusive"; return -2; }
    for (int kv = 0; kv < 7 * K_COUNT; ++kv) {          /* variant kv / K_COUNT: 0 base, 1 big, 2 tg1, 3 tg2, 4 kv4, 5 tg16, 6 tg8 */
        const int k = kv % K_COUNT, var = kv / K_COUNT, big = var == 1, tg1 = var == 2, tg2 = var == 3, kv4 = var == 4, tg16 = var == 5,
                  tg8 = var == 6;
        const Dsv41KernelInfo *ki = &dsv41_kernels[k];
        if (!ki->blob || (big && !dsv41_kernel_needs_big(k)) || ((tg1 || tg2 || tg16 || tg8) && !dsv41_kernel_has_tg1(k))) continue;
        if (k == K_ATTN_INV && !dsv41_attn_inv_enabled()) continue;
        if (k == K_GEMM_M32 && !dsv41_gemm_m32_enabled()) continue;
        if (k == K_GEMM_K4 && !dsv41_gemm_k4_enabled()) continue;
        if (k == K_GEMM_K8 && !(dsv41_gemm_k8_mask() & 7)) continue;
        if (k == K_GEMM_K16 && !(dsv41_gemm_k8_mask() & 24)) continue;
        if ((tg16 || tg8) && !g_seam_push) continue;    /* the tg16 / tg8 builds exist only with the push protocol */
        if (tg8 && !dsv41_seam_tg8_enabled()) continue; /* tg8 blobs only with DSV41_SEAM_TG8 */
        if (kv4 && (!dsv41_kv4() || !dsv41_kernel_has_kv4(k))) continue;   /* KV4 blobs only with DSV41_KV4 */
        char name[256];
        const size_t L = strlen(ki->blob);
        const int push = g_seam_push && dsv41_kernel_has_tg1(k);
        const int tile = (g_gu_tile && (k == K_MOE_GU || k == K_MOE_GU_SH)) ||
                         (g_dn_tile && (k == K_MOE_DN || k == K_MOE_DN_SH));
        const int big2d = g_gemm_big2d && big && k == K_GEMM_M6;
        const int m16_inreg = g_gemm_m16_inreg && !var && k == K_GEMM_M1;
        const int rt_v3 = g_router_v3 && big && k == K_ROUTER;
        const int rt_v2 = !rt_v3 && g_router_big_v2 && big && k == K_ROUTER;
        const int plane = g_gemm_plane && k >= K_GEMM_M1 && k <= K_GEMM_M6;
        if (big2d) {
            snprintf(name, sizeof name, "k_dsv41_gemm_mxfp8_big2d.bin");
        } else if (m16_inreg) {
            snprintf(name, sizeof name, "k_dsv41_gemm_mxfp8_m16x32_inreg.bin");
        } else if (rt_v3) {
            snprintf(name, sizeof name, "k_dsv41_router_v3.bin");
        } else if (rt_v2) {
            snprintf(name, sizeof name, "k_dsv41_router_big_v2.bin");
        } else if (var || push || tile || plane) {
            if (L < 4 || L + 18 >= sizeof name || strcmp(ki->blob + L - 4, ".bin")) { *why = "blob name"; return -2; }
            snprintf(name, sizeof name, "%.*s%s%s%s.bin", (int)(L - 4), ki->blob,
                     !var ? "" : big ? "_big" : tg1 ? "_tg1" : tg2 ? "_tg2" : kv4 ? "_kv4" : tg16 ? "_tg16" : "_tg8",
                     push ? "_push" : "",
                     tile ? "_tile" : plane ? "_plane" : "");
        } else snprintf(name, sizeof name, "%s", ki->blob);
        Dsv41EngineKernel *ek = big ? &e->kern_big[k] : tg1 ? &e->kern_tg1[k] : tg2 ? &e->kern_tg2[k] : kv4 ? &e->kern_kv4[k] : tg16 ? &e->kern_tg16[k] : tg8 ? &e->kern_tg8[k] : &e->kern[k];
        uint8_t *b = NULL;
        size_t n = 0;
        char p[4096];
        for (int d = 0; dirs[d] && !b; ++d) {
            snprintf(p, sizeof p, "%s/%s", dirs[d], name);
            b = slurp(p, &n);
        }
        if (!b && big2d) { *why = "missing k_dsv41_gemm_mxfp8_big2d.bin"; return -2; }
        if (!b && m16_inreg) { *why = "missing k_dsv41_gemm_mxfp8_m16x32_inreg.bin"; return -2; }
        if (!b && k == K_GEMM_M32) { *why = "missing k_dsv41_gemm_mxfp8_m32x64.bin"; return -2; }
        if (!b && k == K_GEMM_K4) { *why = "missing k_dsv41_gemm_mxfp8_m32x32_k4.bin"; return -2; }
        if (!b && k == K_GEMM_K8) { *why = "missing k_dsv41_gemm_mxfp8_m16x32_k8.bin"; return -2; }
        if (!b && k == K_GEMM_K16) { *why = "missing k_dsv41_gemm_mxfp8_m16x16_k8.bin"; return -2; }
        if (!b && rt_v3) { *why = "missing k_dsv41_router_v3.bin"; return -2; }
        if (!b && rt_v2) { *why = "missing k_dsv41_router_big_v2.bin"; return -2; }
        if (!b && big && k == K_MOE_GU) { *why = "missing k_dsv41_moe_gu_w4a8_big_tile.bin"; return -2; }
        if (!b && big && k == K_MOE_DN) { *why = "missing k_dsv41_moe_dn_w4a8_k640_big_tile.bin"; return -2; }
        if (!b && plane) { *why = "missing dense GEMM plane blob"; return -2; }
        if (!b && tg8) { *why = "missing seam tg8 blob (k_dsv41_hc_seam*_tg8_push.bin)"; return -2; }
        if (!b) continue;
        if (n < 260) { free(b); *why = "blob shorter than descriptor + code"; return -2; }
        uint32_t lds, priv, karg;
        int64_t entry;
        uint16_t kprops;
        memcpy(&lds, b, 4); memcpy(&priv, b + 4, 4); memcpy(&karg, b + 8, 4);
        memcpy(&entry, b + 16, 8); memcpy(&kprops, b + 56, 2);
        if (lds != (tg1 ? PL_SEAM_TG1_LDS : tg2 ? PL_SEAM_TG2_LDS : tg16 ? PL_SEAM_TG16_LDS : tg8 ? PL_SEAM_TG8_LDS :
                    big2d ? PL_GEMM_BIG2D_LDS :
                    rt_v3 ? PL_ROUTER_V3_LDS :
                    rt_v2 ? PL_ROUTER_BIG_V2_LDS :
                    big && k == K_MOE_GU ? PL_GU_BIG_LDS :
                    big && k == K_MOE_DN ? PL_DN_BIG_LDS : ki->lds) || karg != ki->karg_size) { free(b); *why = "blob header differs from the kernel table"; return -2; }
        if (priv || entry != 256 || kprops != 0x0408) { free(b); *why = "blob descriptor: scratch, entry or properties unexpected"; return -2; }
        ek->lds = lds;
        ek->karg = karg;
        const size_t csz = (n + 8191) & ~(size_t)4095;
        for (int g = 0; g < e->n_gpu; ++g) {
            uint8_t *c = kfd_mgpu_alloc_vram(g, csz, KFD_ALLOC_VRAM_EXEC);
            if (!c) { free(b); *why = "code allocation failed"; return -3; }
            memset(c, 0, csz);
            memcpy(c, b, n);
            ek->code[g] = c;
        }
        free(b);
    }
    return 0;
}

static void free_shadows(Dsv41Engine *e) {
    for (int r = 0; r < EN_RANKS; ++r) for (int t = 0; t < 2; ++t) { free(e->kshadow[r][t]); e->kshadow[r][t] = NULL; }
}

int dsv41_engine_init(Dsv41Engine *e, int n_gpu, uint32_t max_m, uint32_t flags, uint32_t max_pos,
                      const char *const *blob_dirs, int allow_missing, const char **why) {
    static const char *sink;
    if (!why) why = &sink;
    if (!e || !blob_dirs) { *why = "null argument"; return -1; }
    memset(e, 0, sizeof *e);
    if (n_gpu != EN_RANKS && n_gpu != 1) { *why = "n_gpu must be 4 (TP4) or 1 (4 virtual ranks)"; return -1; }
    /* Only the in-register M1 and big2d M6 variants have the corresponding plane layout. */
    if (g_gemm_plane && (!g_gemm_m16_inreg || !g_gemm_big2d)) {
        *why = "DSV41_GEMM_PLANE=1 requires DSV41_GEMM_M16_INREG=1 and DSV41_GEMM_BIG2D=1";
        return -2;
    }
    if (dsv41_kernel_needs_big(K_MOE_GU) && !g_gu_tile) {
        *why = "DSV41_MOE_GU_BIG=1 requires DSV41_MOE_GU_TILE=1";
        return -2;
    }
    const int n_rank = EN_RANKS;   /* plan and builders are written for TP4 */
    e->n_rank = n_rank; e->n_gpu = n_gpu; e->max_m = max_m; e->flags = flags; e->max_pos = max_pos; e->allow_missing = allow_missing;
    if (dsv41_arena_init(&e->arena, max_m, dsv41_moe_tasks_bound(max_m))) { *why = "arena"; return -2; }
    if (kfd_mgpu_init(n_gpu) < 0) { *why = "kfd_mgpu_init"; return -3; }   /* no fini: nothing is open */
    e->kargs_cap = (uint64_t)PL_MAX_LAUNCH * 256;
    for (int r = 0; r < n_rank; ++r) {
        const int g = dsv41_engine_gpu(e, r);
        e->arena_va[r] = n_gpu > 1 ? kfd_mgpu_alloc_vram_p2p(g, e->arena.total)
                                   : kfd_mgpu_alloc_vram(g, e->arena.total, KFD_ALLOC_VRAM_PUBLIC);
        e->kargs[r] = kfd_mgpu_alloc_vram(g, e->kargs_cap, KFD_ALLOC_VRAM_PUBLIC);
        for (int t = 0; t < 2; ++t) {
            e->kshadow[r][t] = aligned_alloc(64, e->kargs_cap);
            if (!e->kshadow[r][t]) { *why = "kernarg shadow"; free_shadows(e); kfd_mgpu_fini(); return -4; }
            memset(e->kshadow[r][t], 0, e->kargs_cap);
        }
        for (int t = 0; t < 2; ++t) e->rot[r][t] = kfd_mgpu_alloc_vram(g, (uint64_t)max_pos * 256, KFD_ALLOC_VRAM_PUBLIC);
        e->first_coef[r] = kfd_mgpu_alloc_vram(g, (uint64_t)max_m * 96, KFD_ALLOC_VRAM_PUBLIC);
        e->zero_stream[r] = kfd_mgpu_alloc_vram(g, (uint64_t)max_m * 4 * D * 2, KFD_ALLOC_VRAM_PUBLIC);
        if (!e->arena_va[r] || !e->kargs[r] || !e->rot[r][0] || !e->rot[r][1] || !e->first_coef[r] || !e->zero_stream[r]) {
            *why = "allocation failed"; free_shadows(e); kfd_mgpu_fini(); return -4;
        }
        /* arena: zero (counters, accumulators, LOGIT_TOP, lamport_err), then arm every inbox slot */
        memset(e->arena_va[r], 0, e->arena.total);
        for (int s = 0; s < PL_LAMPORT_SLOTS; ++s) {
            uint32_t *ib = (uint32_t *)(e->arena_va[r] + e->arena.off[B_INBOX0 + s]);
            for (uint64_t i = 0; i < e->arena.size[B_INBOX0 + s] / 4; ++i) ib[i] = 0x80008000u;   /* HC_LAMPORT_EMPTY: both bf16 halves = sentinel */
        }
        /* seam part slots: HC_PART_EMPTY for the push builds (they re-arm what they take); the counter
         * builds write every word they read first, so the fill is harmless for them */
        memset(e->arena_va[r] + e->arena.off[B_HC_PART], 0xff, e->arena.size[B_HC_PART]);
        dsv41_rope_table(e->rot[r][0], max_pos, 0);
        dsv41_rope_table(e->rot[r][1], max_pos, 1);
        memset(e->first_coef[r], 0, (size_t)max_m * 96);
        for (uint32_t t = 0; t < max_m; ++t) {
            e->first_coef[r][t * 24 + 0] = 1.f;
            for (int k = 0; k < 4; ++k) e->first_coef[r][t * 24 + 4 + k] = 1.f;
        }
        memset(e->zero_stream[r], 0, (size_t)max_m * 4 * D * 2);
    }
    for (int r = 0; r < n_rank; ++r) {
        Dsv41Bind *b = &e->bind[r];
        b->rank = r;
        for (int q = 0; q < n_rank; ++q) b->arena_va[q] = (uint64_t)(uintptr_t)e->arena_va[q];
        b->rot[0] = (uint64_t)(uintptr_t)e->rot[r][0];
        b->rot[1] = (uint64_t)(uintptr_t)e->rot[r][1];
        b->first_coef = (uint64_t)(uintptr_t)e->first_coef[r];
        b->zero_stream = (uint64_t)(uintptr_t)e->zero_stream[r];
    }
    const int rc = load_kernels(e, blob_dirs, why);
    if (rc) { free_shadows(e); kfd_mgpu_fini(); }
    return rc;
}

static const int rb_bufs[] = {B_TOP_IDS, B_DKEEP, B_DNEXT, B_LAMPORT_ERR, B_DERR, B_DCONF};

int dsv41_engine_readback(Dsv41Engine *e, const uint8_t *b, size_t n, const char **why) {
    uint32_t lds, priv, karg; int64_t entry; uint16_t kprops;
    if (!b || n < 260) { *why = "seg-copy blob missing or short"; return -1; }
    memcpy(&lds, b, 4); memcpy(&priv, b + 4, 4); memcpy(&karg, b + 8, 4); memcpy(&entry, b + 16, 8); memcpy(&kprops, b + 56, 2);
    if (lds || priv || karg != sizeof(Dsv41SegCopyArgs) || entry != 256 || kprops != 0x0408) { *why = "seg-copy blob descriptor"; return -1; }
    uint64_t at = 0;
    uint32_t ns = 0;
    for (int k = 0; k < B_COUNT; ++k) e->rb_soff[k] = UINT64_MAX;
    for (size_t i = 0; i < sizeof rb_bufs / sizeof rb_bufs[0]; ++i) {
        const int k = rb_bufs[i];
        if (!e->arena.size[k]) continue;
        e->rb_soff[k] = at; at += (e->arena.size[k] + 63) & ~63ull; ++ns;
    }
    const size_t csz = (n + 8191) & ~(size_t)4095;
    for (int g = 0; g < e->n_gpu; ++g) {
        uint8_t *c = kfd_mgpu_alloc_vram(g, csz, KFD_ALLOC_VRAM_EXEC);
        if (!c) { *why = "seg-copy code allocation"; return -2; }
        memset(c, 0, csz); memcpy(c, b, n);
        e->rb_code[g] = c;
    }
    for (int r = 0; r < e->n_rank; ++r) {
        const int g = dsv41_engine_gpu(e, r);
        uint8_t *dev = kfd_mgpu_alloc_vram(g, 4096, KFD_ALLOC_VRAM_PUBLIC);   /* args | segs | counter */
        uint8_t *st = kfd_mgpu_alloc_shared(((at + 4095) & ~4095ull) + 4096); /* staging | done */
        if (!dev || !st) { *why = "readback allocation"; return -2; }
        memset(dev, 0, 4096); memset(st, 0, ((at + 4095) & ~4095ull) + 4096);
        Dsv41Seg *seg = (Dsv41Seg *)(dev + 64);
        uint32_t j = 0;
        for (size_t i = 0; i < sizeof rb_bufs / sizeof rb_bufs[0]; ++i) {
            const int k = rb_bufs[i];
            if (e->rb_soff[k] == UINT64_MAX) continue;
            seg[j++] = (Dsv41Seg){(uint64_t)(uintptr_t)(e->arena_va[r] + e->arena.off[k]),
                                  (uint64_t)(uintptr_t)(st + e->rb_soff[k]), (uint32_t)e->arena.size[k], 0};
        }
        Dsv41SegCopyArgs a = {seg, (uint32_t *)(dev + 2048), (uint64_t *)(st + ((at + 4095) & ~4095ull)), 1, ns, 0};
        memcpy(dev, &a, sizeof a);
        e->rb_args[r] = dev;
        e->rb_stage[r] = st;
    }
    e->rb_nseg = ns;
    return 0;
}

const void *dsv41_engine_result(Dsv41Engine *e, int r, int buf) {
    if (e->rb_stage[0] && buf > B_NONE && buf < B_COUNT && e->rb_soff[buf] != UINT64_MAX && r >= 0 && r < e->n_rank)
        return e->rb_stage[r] + e->rb_soff[buf];
    return dsv41_engine_buf(e, r, buf);
}

void *dsv41_engine_buf(Dsv41Engine *e, int rank, int buf) {
    if (rank < 0 || rank >= e->n_rank || buf <= B_NONE || buf >= B_COUNT || !e->arena.size[buf]) return NULL;
    return e->arena_va[rank] + e->arena.off[buf];
}

int dsv41_engine_step(Dsv41Engine *e, uint32_t M, const char **why) {
    return dsv41_engine_step_range(e, M, 0, PL_MAX_LAUNCH, why);
}

int dsv41_engine_needs_barrier(const Dsv41Launch *l, uint8_t rd[B_COUNT], uint8_t wr[B_COUNT]) {
    uint8_t R[B_COUNT] = {0}, W[B_COUNT] = {0};
    for (int j = 0; j < l->n_wr; ++j) W[l->wr[j]] = 1;
    for (int j = 0; j < l->n_rd; ++j) {
        const int b = l->rd[j];
        if (b == B_COUNTERS || b == B_INBOX0 || b == B_INBOX1 || b == B_INBOX2 || ((l->zrd >> j) & 1)) W[b] = 1;
        else R[b] = 1;
    }
    int need = 0;
    for (int b = 0; b < B_COUNT; ++b) need |= (R[b] && wr[b]) || (W[b] && (wr[b] || rd[b]));
    if (need) for (int b = 0; b < B_COUNT; ++b) rd[b] = wr[b] = 0;
    for (int b = 0; b < B_COUNT; ++b) { rd[b] |= R[b]; wr[b] |= W[b]; }
    return need;
}

/* the schedule every rank must share: collectives (pushes, seams, top exchange) pair up by position */
static int same_schedule(const Dsv41Launch *x, const Dsv41Launch *y) {
    return x->kernel == y->kernel && x->layer == y->layer && x->M == y->M && x->grid_wgs == y->grid_wgs &&
           x->lamport_slot == y->lamport_slot && x->round == y->round && x->block == y->block &&
           x->cluster == y->cluster;
}

static uint64_t en_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

#include "index_share.inc"

int dsv41_engine_prepare(Dsv41Engine *e, uint32_t M, const char **why) {
    static const char *sink;
    if (!why) why = &sink;
    if (!e || !e->n_rank) { *why = "engine not initialized"; return -1; }
    if (!M || M > e->max_m) { *why = "M above the engine capacity"; return -1; }
    e->ix_publish_pending = 0;   /* a failed earlier step must not leave a stale publish */
    int checked = 0;
    uint64_t t0 = en_ns(), t1;
    const int seed = e->draft_batch && e->draft_seed_only;
    if (e->no_logits && (!seed || !(e->flags & PL_MID_PREFILL))) { *why = "invalid prefill shortcut"; return -2; }
    /* big steps (M > PL_MAX_M): routed DN mode 2 + ar_push. Mode 3 pushes all M rows serially from its 80
     * last-arriver workgroups, slow at 1024 rows. */
    const uint32_t f = (e->flags & ~(PL_SEED_HEAD | PL_MID_PREFILL | (M > PL_MAX_M ? PL_FUSE_MOE | PL_FUSE_SHARED : 0u))) |
        (e->no_logits ? PL_MID_PREFILL : seed ? (e->flags & PL_SEED_HEAD) : 0u);
    if (e->tmpl.flags != f || e->tmpl_rows != e->draft_rows || e->tmpl_m != M ||
        e->tmpl_batch != e->draft_batch || e->tmpl_seed != e->draft_seed_only) {
        e->tmpl_m = 0;
        if (dsv41_plan_step(&e->tmpl, M, f)) { *why = "plan"; return -2; }
        if (e->draft_rows && (e->draft_seed_only || !e->draft_batch || e->draft_rows>=M)) { *why = "mixed draft shape"; return -2; }
        if (e->draft_batch && dsv41_append_draft_rows(&e->tmpl, M, e->draft_batch,
                e->draft_seed_only ? 0 : e->draft_rows ? e->draft_rows : M)) { *why = "DSpark append"; return -2; }
        if (dsv41_plan_check(&e->tmpl, &e->arena, why)) return -3;
        checked = 1;
        e->tmpl_builds++;
        e->tmpl_rows = e->draft_rows; e->tmpl_m = M; e->tmpl_batch = e->draft_batch; e->tmpl_seed = e->draft_seed_only;
    }
    t1 = en_ns(); e->ns_plan += t1 - t0; t0 = t1;
    int n_idx = 0;
    for (int r = 0; r < e->n_rank; ++r) n_idx += e->index_in[r] != NULL;
    /* the template was validated when it was built (a failed check leaves tmpl_m 0: rebuilt next step)
     * and nothing writes it after that, so the index expansion's "validated src" holds without a re-check */
    (void)checked;
    t1 = en_ns(); e->ns_tcheck += t1 - t0; t0 = t1;
    if (n_idx && (n_idx != e->n_rank)) { *why = "index inputs bound on some ranks only"; return -10; }
    if (n_idx && ix_common(e)) {
        int rc = ix_fanout(e, why);
        e->ns_index += en_ns() - t0;
        return rc;
    }
    for (int r = 0; r < e->n_rank; ++r) {
        if (n_idx) {
            if (!e->index_out[r]) { *why = "index output missing"; return -10; }
            if (dsv41_index_expand_checked_template(&e->tmpl, &e->plan[r], &e->arena, &e->bind[r], e->index_in[r], e->index_out[r])) {
                if (getenv("EN_IXDBG")) {
                    const Dsv41IndexSetup *in = e->index_in[r];
                    for (unsigned f = 0; f < 3; ++f) {
                        Dsv41IndexSize z;
                        int rc = dsv41_index_size(in->runs, in->count, f, &z);
                        fprintf(stderr, "ixdbg f%u rc %d rows %u/%u M %u words %u/%u cand %u/%u tiles %u/%u prefix*4 %llu/%llu\n", f, rc,
                                z.rows, e->arena.max_m, e->tmpl.l[0].M, z.words, in->words, z.candidates, in->candidate_count,
                                z.tiles, in->tile_count, 4ull * z.prefix, (unsigned long long)e->arena.size[B_TOPK]);
                    }
                }
                *why = "index step"; return -11;
            }
            /* Same arena and input template on all ranks. Validate every
             * distinct materialized plan. A padding difference just falls
             * back to validation and the existing schedule check. */
            const Dsv41Plan *p = &e->plan[r];
            if (r && p->n == e->plan[0].n &&
                !memcmp(p, &e->plan[0], offsetof(Dsv41Plan, l) + p->n * sizeof p->l[0]))
                continue;
            if (dsv41_plan_check(p, &e->arena, why)) return -3;
        } else {
            e->bind[r].index = NULL;
            e->plan[r].n = e->tmpl.n; e->plan[r].n_allreduce = e->tmpl.n_allreduce; e->plan[r].flags = e->tmpl.flags;
            memcpy(e->plan[r].zero_at_init, e->tmpl.zero_at_init, sizeof e->tmpl.zero_at_init);
            memcpy(e->plan[r].l, e->tmpl.l, e->tmpl.n * sizeof e->tmpl.l[0]);
        }
    }
    e->ns_index += en_ns() - t0;
    for (int r = 1; r < e->n_rank; ++r) {
        if (e->plan[r].n != e->plan[0].n) { *why = "ranks disagree on the launch count"; return -8; }
        for (uint32_t i = 0; i < e->plan[0].n; ++i)
            if (!same_schedule(&e->plan[r].l[i], &e->plan[0].l[i])) { *why = "ranks disagree on the schedule"; return -8; }
    }
    return 0;
}

/* host worker pool: ranks 1..3 build their kernargs in parallel with rank 0 (opt-in, dsv41_engine_threads) */
typedef struct {
    int rc; const char *why; uint32_t unbuilt;
    uint64_t built, copied, ns_diff, kdiff[64];
    uint32_t enq, skip;                            /* enqueue job */
} EnRankJob;
struct EnPool;
typedef struct { struct EnPool *pool; int rank; } EnWorker;
typedef struct EnPool {
    Dsv41Engine *e;
    pthread_t th[EN_RANKS - 1];
    EnWorker w[EN_RANKS - 1];
    _Atomic uint32_t gen, done, stop;
    int same_tmpl, job;                            /* job 0: kernargs, 1: enqueue [first, last) */
    uint32_t first, last;
    EnRankJob rk[EN_RANKS];
    Dsv41RankCopy copy;
    const void *copy_src;
} EnPool;

/* One coordinator and one step in flight. Each worker acquires gen before
 * reading these fields. All kargs jobs finish before step returns, even on error. */
int dsv41_engine_step_copy(Dsv41Engine *e, uint32_t M, const char **why, Dsv41RankCopy copy, const void *src) {
    EnPool *p = e->pool;
    if (!p || p->copy || !copy || !src) { if (why) *why = "worker copy setup"; return -1; }
    p->copy = copy; p->copy_src = src;
    const int rc = dsv41_engine_step(e, M, why);
    p->copy = NULL; p->copy_src = NULL;
    return rc;
}


/* 64-byte lines differ (both 64-byte aligned): inline, the compiler vectorizes it */
static inline int line_differs(const uint8_t *a, const uint8_t *b) {
    const uint64_t *x = (const uint64_t *)__builtin_assume_aligned(a, 64), *y = (const uint64_t *)__builtin_assume_aligned(b, 64);
    uint64_t d = 0;
    for (int i = 0; i < 8; ++i) d |= x[i] ^ y[i];
    return d != 0;
}

/* rank r: build its kernargs in the host shadow and copy the changed lines to its device copy. Touches
 * only rank r state (plan, off, grid, shadows, kargs) and writes its stats to j: safe on a worker. */
static int kargs_rank(Dsv41Engine *e, int r, int same_tmpl, EnRankJob *j) {
    memset(j, 0, sizeof *j);
    j->why = "";
    if (e->ix_publish_pending && ix_publish_rank(e, r, &j->why)) return j->rc = -11;
    /* Publish the tile deltas on all ranks even if a later export fails. */
    const EnPool *pworker = e->pool;
    if (pworker && pworker->copy && pworker->copy(pworker->copy_src, r) < 0) {
        j->why = "worker text export"; return j->rc = -1;
    }
    uint8_t *cur = e->kshadow[r][e->kcur[r]], *prev = e->kshadow[r][e->kcur[r] ^ 1];
    if (dsv41_kargs_build(&e->plan[r], &e->arena, &e->bind[r], cur, e->kargs_cap, e->off[r], e->grid[r], &j->unbuilt, &j->why))
        return j->rc = -4;
    const uint64_t td = en_ns();
    /* copy the changed lines (runs merged) to the device copy, which holds prev over kshadow_used */
    const Dsv41Plan *p = &e->plan[r];
    const uint32_t ks = dsv41_kernels[p->l[p->n - 1].kernel].karg_size;
    const uint64_t used = (e->off[r][p->n - 1] + (uint64_t)(ks ? ks : 1) + 63) & ~63ull, same = e->kshadow_used[r];
    uint64_t run = UINT64_MAX;
    for (uint64_t o = 0; o <= used; o += 64) {
        const int diff = o < used && (o >= same || line_differs(cur + o, prev + o));
        if (diff && run == UINT64_MAX) run = o;
        if (diff && o < same && same_tmpl) {   /* same template: attribute the line to its launch (stats) */
            uint32_t lo = 0, hi = p->n - 1;
            while (lo < hi) { const uint32_t mid = (lo + hi + 1) / 2; if (e->off[r][mid] <= o) lo = mid; else hi = mid - 1; }
            if (p->l[lo].kernel < 64) j->kdiff[p->l[lo].kernel]++;
        }
        if (!diff && run != UINT64_MAX) {
            memcpy(e->kargs[r] + run, cur + run, o - run);
            j->copied += o - run;
            run = UINT64_MAX;
        }
    }
    e->kshadow_used[r] = (uint32_t)used;
    e->kcur[r] ^= 1;                           /* per rank: an error on a later rank keeps this one right */
    j->built = used;
    j->ns_diff = en_ns() - td;
    return j->rc = 0;
}

/* rank r's packets in plan order on its own GPU's queue (TP4: one rank per GPU), with the per-launch
 * barrier decisions of e->enq_bar (0 skip, 1 barrier, 2 no barrier). kfd_mgpu keeps all enqueue state
 * per GPU (GpuCtx, descriptor cache slice gpu << 10), so the 4 GPUs can be filled in parallel. */
static void enqueue_rank(Dsv41Engine *e, int r, uint32_t first, uint32_t last, EnRankJob *j) {
    const Dsv41Plan *P0 = &e->plan[0];
    const int gpu = dsv41_engine_gpu(e, r);
    int first_pkt = 1;
    j->enq = j->skip = 0;
    for (uint32_t i = first; i < last; ++i) {
        if (!e->enq_bar[i]) { j->skip++; continue; }
        const Dsv41Launch *l = &P0->l[i];
        const Dsv41EngineKernel *k = ekern(e, l);
        const uint32_t g = e->grid[r][i];
        void *ka = e->kargs[r] + e->off[r][i];
        if (!k->code[gpu]) { j->skip++; continue; }
        const uint32_t blk = l->block | (l->cluster > 1 ? (uint32_t)l->cluster << 16 : 0u);   /* runtime: bits 16..23 */
        if (first_pkt) kfd_mgpu_enqueue_sys(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
        else if (e->enq_bar[i] == 1) kfd_mgpu_enqueue(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
        else kfd_mgpu_enqueue_nobar(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
        first_pkt = 0;
        j->enq++;
    }
}

/* the profiler's dispatch hook shares state across GPUs: enqueue serially while it is attached */
extern uint32_t g_prof_on __attribute__((weak));
static int prof_attached(void) { return &g_prof_on != NULL && g_prof_on; }

static void rank_stats(Dsv41Engine *e, const EnRankJob *j) {
    e->karg_bytes_built += j->built; e->karg_bytes_copied += j->copied; e->ns_kdiff += j->ns_diff;
    for (int k = 0; k < 64; ++k) e->kdiff_lines[k] += j->kdiff[k];
}

static void *en_worker(void *arg) {
    EnWorker *w = arg;
    EnPool *p = w->pool;
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        unsigned spins = 0;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            if (++spins < 100000) __builtin_ia32_pause();          /* a few ms: the gap between steps */
            else { const struct timespec ts = {0, 50000}; nanosleep(&ts, NULL); }   /* idle server */
        }
        seen = g;
        if (p->job) enqueue_rank(p->e, w->rank, p->first, p->last, &p->rk[w->rank]);
        else kargs_rank(p->e, w->rank, p->same_tmpl, &p->rk[w->rank]);
        __builtin_ia32_sfence();   /* drain this core's write-combining buffers (BAR kernargs, AQL ring) first */
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
}

int dsv41_engine_threads(Dsv41Engine *e, int on) {
    EnPool *p = e->pool;
    if (p && !on) {
        atomic_store(&p->stop, 1);
        for (int i = 0; i < EN_RANKS - 1; ++i) pthread_join(p->th[i], NULL);
        free(p); e->pool = NULL;
    }
    if (!e->pool && on) {
        p = calloc(1, sizeof *p);
        if (!p) return -1;
        p->e = e;
        /* pin: the caller stays on its core, workers on the next physical cores (never an SMT sibling of the
         * caller, whose spinning would slow it); off with DSV41_NO_PIN */
        const int pin = !getenv("DSV41_NO_PIN"), ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN), c0 = sched_getcpu();
        int cores[EN_RANKS], nc = 0;
        cpu_set_t allowed;   /* only CPUs this process may use (taskset / cpuset) */
        if (pin && c0 >= 0 && ncpu > 2 * EN_RANKS && !sched_getaffinity(0, sizeof allowed, &allowed)) {
            for (int c = c0; nc < EN_RANKS && c < c0 + ncpu; ++c) {
                const int cpu = c % ncpu;
                if (!CPU_ISSET(cpu, &allowed)) continue;
                char path[96]; int first = -1;
                snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
                FILE *f = fopen(path, "r");
                if (!f || fscanf(f, "%d", &first) != 1) { if (f) fclose(f); break; }
                fclose(f);
                int dup = 0;   /* one cpu per physical core */
                for (int k = 0; k < nc; ++k) {
                    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", cores[k]);
                    int id = -2; FILE *g = fopen(path, "r");
                    if (g) { if (fscanf(g, "%d", &id) != 1) id = -2; fclose(g); }
                    dup |= id == first;
                }
                if (!dup) cores[nc++] = cpu;
            }
        }
        if (nc == EN_RANKS) {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cores[0], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
        for (int i = 0; i < EN_RANKS - 1; ++i) {
            p->w[i] = (EnWorker){p, i + 1};
            if (pthread_create(&p->th[i], NULL, en_worker, &p->w[i])) {
                atomic_store(&p->stop, 1);
                for (int k = 0; k < i; ++k) pthread_join(p->th[k], NULL);
                free(p); return -1;
            }
            if (nc == EN_RANKS) {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cores[i + 1], &cs);
                pthread_setaffinity_np(p->th[i], sizeof cs, &cs);
            }
        }
        e->pool = p;
    }
    return 0;
}

int dsv41_engine_step_range(Dsv41Engine *e, uint32_t M, uint32_t first, uint32_t last, const char **why) {
    static const char *sink;
    if (!why) why = &sink;
    const int rc = dsv41_engine_prepare(e, M, why);
    if (rc) return rc;
    const Dsv41Plan *P0 = &e->plan[0];
    if (last > P0->n) last = P0->n;
    if (first >= last) { *why = "empty launch range"; return -7; }
    uint32_t unbuilt = 0, unb_max = 0;
    uint64_t t0 = en_ns();
    const int same_tmpl = e->tmpl_builds == e->tmpl_builds_seen;
    if (same_tmpl) e->kdiff_steps_same++; else e->kdiff_steps_rebuilt++;
    EnPool *pool = e->pool;
    if (pool) {   /* ranks 1..3 on the workers, rank 0 here */
        pool->same_tmpl = same_tmpl; pool->job = 0;
        atomic_store_explicit(&pool->done, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);
        pool->rk[0].rc = kargs_rank(e, 0, same_tmpl, &pool->rk[0]);
        while (atomic_load_explicit(&pool->done, memory_order_acquire) != (uint32_t)e->n_rank - 1) __builtin_ia32_pause();
        for (int r = 0; r < e->n_rank; ++r) rank_stats(e, &pool->rk[r]);
        for (int r = 0; r < e->n_rank; ++r) if (pool->rk[r].rc) { *why = pool->rk[r].why; return -4; }
        for (int r = 0; r < e->n_rank; ++r) if (pool->rk[r].unbuilt > unb_max) unb_max = pool->rk[r].unbuilt;
    } else {
        for (int r = 0; r < e->n_rank; ++r) {
            EnRankJob j;
            const int rr = kargs_rank(e, r, same_tmpl, &j);
            rank_stats(e, &j);
            if (rr) { *why = j.why; return -4; }
            if (j.unbuilt > unb_max) unb_max = j.unbuilt;
        }
    }
    (void)unbuilt;
    e->ix_publish_pending = 0;
    e->tmpl_builds_seen = e->tmpl_builds;
    const uint64_t t1 = en_ns();
    e->ns_kargs += t1 - t0;
    /* every launch of the range, every rank: explicit built status, same grid on all ranks (the
     * collectives need the same schedule everywhere), code present when it will run */
    uint32_t per_gpu[EN_RANKS] = {0}, unb_range = 0;
    for (uint32_t i = first; i < last; ++i) {
        const Dsv41Launch *l = &P0->l[i];
        int built = 1;
        for (int r = 0; r < e->n_rank; ++r) built &= dsv41_kargs_built(&e->bind[r], l->kernel);
        unb_range += !built;
        for (int r = 0; r < e->n_rank; ++r) {
            const int g = dsv41_engine_gpu(e, r);
            if (e->grid[r][i] != e->grid[0][i]) { *why = "ranks disagree on a launch grid"; return -8; }
            /* only CSA2 may skip for a step; index_step drops zero-work groups, so any other built
             * launch with grid 0 means a binder was left unset */
            if (built && !e->grid[r][i] && l->kernel != K_CSA2) { *why = "built launch with grid 0"; return -12; }
            if (built && e->grid[r][i] && !ekern(e, l)->code[g] && !e->allow_missing) {
                *why = dsv41_launch_tg1(l) ? "seam tg1 launch without the _tg1 blob"
                     : dsv41_launch_tg2(l) ? "seam tg2 launch without the _tg2 blob"
                     : dsv41_launch_kv4(l) ? "KV4 launch without the _kv4 blob"
                     : dsv41_launch_tg16(l) ? "seam tg16 launch without the _tg16_push blob"
                     : dsv41_launch_tg8(l) ? "seam tg8 launch without the _tg8_push blob"
                     : dsv41_launch_big(l) ? "big step without the _big blob" : "active launch without a loaded blob";
                return -9;
            }
            per_gpu[g] += e->grid[r][i] && ekern(e, l)->code[g];
        }
    }
    if (unb_range && !e->allow_missing) { *why = "launches without a kernarg builder"; return -6; }
    for (int g = 0; g < e->n_gpu; ++g)
        if (per_gpu[g] + (e->pre_step ? EN_PRE_PKTS : 0) + (e->rb_stage[0] ? EN_RANKS : 0) > EN_RING_PKTS / 2) { *why = "step does not fit half the AQL ring"; return -5; }
    /* plan order on every queue; one queue per GPU, so a seam spinning on its inbox never blocks a
     * peer's push (that push only waits for earlier launches of its own queue). The first packet of
     * every GPU gets a SYSTEM acquire, so host writes (inputs, kargs, CSR) are seen. */
    uint32_t enq = 0, skip = 0, bars = 0;
    int first_pkt[EN_RANKS] = {1, 1, 1, 1};
    if (e->pre_step) e->pre_step(e->pre_step_ctx);
    const int overlap = e->overlap && e->n_gpu == EN_RANKS;   /* virtual ranks share a queue: always barrier */
    uint8_t hz_rd[B_COUNT] = {0}, hz_wr[B_COUNT] = {0};
    EnPool *ep = e->pool;
    static int ktime_on = -1; if (ktime_on < 0) { const char *c = getenv("DSV41_KTIME"); ktime_on = c && atoi(c) > 0; }
    if (ep && e->par_enqueue && e->n_gpu == EN_RANKS && !prof_attached() && !ktime_on) {
        /* decide barriers once (same schedule on every rank, checked above), then fill the 4 queues */
        int any = 0;
        for (uint32_t i = first; i < last; ++i) {
            const Dsv41Launch *l = &P0->l[i];
            if (!e->grid[0][i] || !ekern(e, l)->code[0]) { e->enq_bar[i] = 0; continue; }
            const int bar = !overlap || dsv41_engine_needs_barrier(l, hz_rd, hz_wr) || !any;
            e->enq_bar[i] = bar ? 1 : 2;
            bars += bar; any = 1;
        }
        ep->job = 1; ep->first = first; ep->last = last;
        atomic_store_explicit(&ep->done, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->gen, 1, memory_order_release);
        enqueue_rank(e, 0, first, last, &ep->rk[0]);
        while (atomic_load_explicit(&ep->done, memory_order_acquire) != (uint32_t)e->n_rank - 1) __builtin_ia32_pause();
        ep->job = 0;
        for (int r = 0; r < e->n_rank; ++r) { enq += ep->rk[r].enq; skip += ep->rk[r].skip; }
        first = last;   /* done: skip the serial loop */
    }
    /* DSV41_EARLY_KICK=N (off by default, GPU A/B first): ring the doorbells once after the first N launches
     * of the range, so the GPUs start while this thread writes the remaining packets. Safe: every kernarg of
     * the step is in device memory before the first packet, headers are release-stored last, and
     * kfd_mgpu_kick_all only publishes packets written since the last kick. */
    static int early_kick = -1;
    if (early_kick < 0) { const char *c = getenv("DSV41_EARLY_KICK"); early_kick = c ? atoi(c) : 0; if (early_kick < 0) early_kick = 0; }
    const uint32_t kick_at = (early_kick && !ktime_on) ? first + (uint32_t)early_kick : UINT32_MAX;
    /* DSV41_KTIME_M / DSV41_KTIME_NTH: profile the NTH step (default 5) whose first launch has M rows
     * (default 96); every range of that step is timed, as before */
    static uint32_t kt_seen_m96 = 0, kt_m = 0, kt_nth = 0;
    if (!kt_m) {
        const char *c = getenv("DSV41_KTIME_M"), *d = getenv("DSV41_KTIME_NTH");
        kt_m = c && atoi(c) > 0 ? (uint32_t)atoi(c) : 96u;
        kt_nth = d && atoi(d) > 0 ? (uint32_t)atoi(d) : 5u;
    }
    const uint32_t step_M = (last > first) ? P0->l[first].M : 0u;
    int do_kt = 0;
    if (ktime_on && step_M == kt_m && kt_seen_m96 < kt_nth) {
        ++kt_seen_m96;
        if (kt_seen_m96 == kt_nth) do_kt = 1;
    }
    uint64_t kt_ns[K_COUNT] = {0}, kt_cnt[K_COUNT] = {0};
    if (do_kt) { if (kfd_mgpu_sync_all() < 0) { *why = "ktime pre-sync failed"; return -13; } }
    for (uint32_t i = first; i < last; ++i) {
        uint64_t kt_t0 = do_kt ? en_ns() : 0;
        if (i == kick_at) { kfd_mgpu_kick_all(); e->early_kicks++; }
        const Dsv41Launch *l = &P0->l[i];
        const Dsv41EngineKernel *k = ekern(e, l);
        if (!e->grid[0][i] || !k->code[0]) { skip += e->n_rank; continue; }   /* same on all ranks (checked) */
        const int bar = !overlap || dsv41_engine_needs_barrier(l, hz_rd, hz_wr) || first_pkt[0];
        bars += bar;
        for (int r = 0; r < e->n_rank; ++r) {
            const uint32_t g = e->grid[r][i];
            const int gpu = dsv41_engine_gpu(e, r);
            void *ka = e->kargs[r] + e->off[r][i];
            if (!k->code[gpu]) { ++skip; continue; }   /* fake-kfd tests only (GPU mode refused it above) */
            const uint32_t blk = l->block | (l->cluster > 1 ? (uint32_t)l->cluster << 16 : 0u);
            if (first_pkt[gpu]) kfd_mgpu_enqueue_sys(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
            else if (bar) kfd_mgpu_enqueue(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
            else kfd_mgpu_enqueue_nobar(gpu, k->code[gpu], ka, g * l->block, blk, k->lds);
            first_pkt[gpu] = 0;
            ++enq;
        }
        if (do_kt) {
            if (kfd_mgpu_sync_all() < 0) { *why = "ktime launch sync failed"; return -13; }
            const uint64_t dt = en_ns() - kt_t0;
            kt_ns[l->kernel] += dt;
            kt_cnt[l->kernel] += 1;
            /* DSV41_KTIME_LIST=k1,k2,...: also one line per launch of these kernel ids */
            static int kl_init = 0; static uint64_t kl_mask = 0;
            if (!kl_init) {
                kl_init = 1;
                const char *c = getenv("DSV41_KTIME_LIST");
                while (c && *c) {
                    char *end;
                    const long v = strtol(c, &end, 10);
                    if (end == c) break;
                    if (v >= 0 && v < 64) kl_mask |= 1ull << v;
                    c = *end == ',' ? end + 1 : end;
                }
            }
            if (l->kernel < 64 && (kl_mask >> l->kernel & 1))
                fprintf(stderr, "  KTIME_LAUNCH M=%-4u i=%-4u k=%-2u layer=%-2u round=%-2u wl=%-2u grid=%-6u M_l=%-4u %8.2f us\n",
                        step_M, i, l->kernel, l->layer, l->round, l->wl, e->grid[0][i], l->M, dt / 1e3);
        }
    }
    if (do_kt) {
        uint64_t tot = 0;
        for (int kk = 0; kk < K_COUNT; ++kk) tot += kt_ns[kk];
        fprintf(stderr, "\n=== DSV41_KTIME STEP M=%u (total synced %.3f ms, n_launches=%u) ===\n", step_M, tot / 1e6, last - first);
        for (int kk = 0; kk < K_COUNT; ++kk) {
            if (!kt_cnt[kk]) continue;
            const char *nm = dsv41_kernels[kk].blob ? dsv41_kernels[kk].blob : "hook";
            fprintf(stderr, "  KTIME M=%-4u k=%-2d %-36s cnt=%-4llu total=%7.3f ms (%5.1f%%) avg=%7.2f us\n",
                    step_M, kk, nm, (unsigned long long)kt_cnt[kk],
                    kt_ns[kk] / 1e6, tot ? 100.0 * kt_ns[kk] / tot : 0.0, kt_ns[kk] / 1e3 / kt_cnt[kk]);
        }
        fflush(stderr);
    }
    e->last_barriers = bars;
    if (e->rb_stage[0] && last == P0->n)   /* full step: stage the results after every launch of the queue */
        for (int r = 0; r < e->n_rank; ++r) {
            const int gpu = dsv41_engine_gpu(e, r);
            kfd_mgpu_enqueue(gpu, e->rb_code[gpu], e->rb_args[r], e->rb_nseg * 256, 256, 0);
            ++enq;
        }
    kfd_mgpu_kick_all();   /* doorbells; the caller syncs before the next step (one step in flight) */
    e->ns_enqueue += en_ns() - t1;
    e->last_enqueued = enq;
    e->last_skipped = skip;
    e->last_unbuilt = unb_max;
    return 0;
}

void dsv41_engine_fini(Dsv41Engine *e) {
    dsv41_engine_threads(e, 0);
    free_shadows(e);
    kfd_mgpu_fini();
}
