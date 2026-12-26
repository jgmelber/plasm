/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 layer-0 attention smoke test on ONE GPU playing the 4 TP ranks (GPU window only).
 *
 *   test_layer_smoke FIXTURE.bin GEMM_DIR SEAM_DIR ATTN_DIR E24A_DIR [--dry]
 *
 * Fixture: gen_layer_smoke.py.
 * Kernels: GEMM m1_kw4 (+ fused epilogues), dual_qkv_prep and inv_rope_pack, OPUS
 * attention a8w8 H16, hc seam (src_kind 1, Lamport inboxes).
 *
 * Two runs:
 *  ISOLATED: every stage gets the golden input of that stage, so a failure names the stage whose
 *            contract (layout, stride, scale, rounding) disagrees with the model.
 *  CHAINED : the step order of the planner: wqkv_a GEMM -> dual_qkv -> per rank [wq_b GEMM + QROPE
 *            epilogue -> attention -> inv_rope -> wo_a GEMM + MXFP8 epilogue -> wo_b GEMM + PUSH
 *            epilogue into slot r] -> seam. Compared with golden with FP8-level tolerances.
 * Pushes are enqueued before the seam on the same queue (never the reverse), so nothing can spin.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEMM_EPI_ABI_ONLY 1
#include "../gemm_src/dsv41_gemm_epi.h"
_Static_assert(sizeof(Dsv41GemmEpi) == 104, "epi");

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
#define KFD_ALLOC_VRAM_EXEC   0xF0000001u
extern int64_t kfd_mgpu_init(int);
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void    kfd_mgpu_enqueue(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

#define M 4
#define D 5120
#define GUARD 512

/* ------------------------------------------------------------------ kernel argument mirrors */
typedef struct {
    const void *x, *xs, *wp, *ws;
    void *y;
    int Mr, N, Kp, ldy, groups, out_bf16;
    long long x_g, xs_g, wp_g, ws_g, y_g;
    int kslices, ldx;
    Dsv41GemmEpi epi;
} GemmK;
_Static_assert(sizeof(GemmK) == 216, "gemm kargs");

typedef struct {
    const void *in; const uint16_t *qn, *kvn; const float *rot; const uint32_t *pos, *pids;
    uint8_t *qr_x, *qr_xs, *kv, *kvs;
    uint32_t Mr, ld_in, in_bf16, flags;
} DualK;
_Static_assert(sizeof(DualK) == 96, "dual_qkv kargs");

typedef struct {
    const void *in; const float *rot; const uint32_t *pos; uint8_t *x, *xs;
    uint32_t Mr, H, ld_in_m, in_f32, flags, _pad;
} InvK;
_Static_assert(sizeof(InvK) == 64, "inv_rope kargs");

typedef struct {
    const void *q_ptr, *q_scale_ptr, *unified_kv_ptr, *unified_kv_scale_ptr, *kv_ptr, *kv_scale_ptr;
    const void *attn_sink_ptr;
    void *out_ptr;
    const int *kv_indptr_prefix, *kv_indices_prefix, *kv_indptr_extend, *kv_indices_extend;
    int N, H, total_pages, total_tokens;
    int stride_q_n, stride_q_h, stride_q_scale_n, stride_q_scale_h, stride_o_n, stride_o_h;
    int stride_unified_kv_page, stride_unified_kv_scale_page, stride_kv_page, stride_kv_scale_page;
    float softmax_scale;
} AttnK;
_Static_assert(sizeof(AttnK) == 160, "attn kargs");

typedef struct {
    const void *src[8]; const uint16_t *R; uint16_t *S; const float *coef_in; float *coef_out;
    const float *fn, *base, *scale; const uint16_t *norm_w; uint16_t *xb; float *part; uint32_t *counters;
    uint8_t *xq, *xs; uint16_t *xn; long long src_ld; int n_src, Mr; float norm_eps, hc_eps;
    int sinkhorn_iters, src_kind; uint32_t *lamport_err;
} SeamK;
_Static_assert(sizeof(SeamK) == 216, "seam kargs");

/* ------------------------------------------------------------------ buffers, fixture */
typedef struct { uint8_t *p; size_t n; } Buf;
static Buf bufs[256];
static unsigned nbufs;
static int dry;

static void *dev(size_t n) {
    if (nbufs >= 256) { fprintf(stderr, "buffer table full\n"); exit(1); }
    uint8_t *a = dry ? malloc(n + 2 * GUARD + 64) : kfd_mgpu_alloc_vram(0, n + 2 * GUARD + 64, KFD_ALLOC_VRAM_PUBLIC);
    if (!a) { fprintf(stderr, "alloc %zu failed\n", n); exit(1); }
    memset(a, 0xb7, GUARD);
    memset(a + GUARD, 0, n);
    memset(a + GUARD + n, 0xc5, GUARD);
    bufs[nbufs++] = (Buf){a + GUARD, n};
    return a + GUARD;
}
static int guards_ok(void) {
    for (unsigned i = 0; i < nbufs; i++)
        for (unsigned j = 0; j < GUARD; j++)
            if (bufs[i].p[-1 - (int)j] != 0xb7 || bufs[i].p[bufs[i].n + j] != 0xc5) return 0;
    return 1;
}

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
static void *up(const char *name, size_t n) { void *d = dev(n); memcpy(d, rec(name, n), n); return d; }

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

typedef struct { const char *file; uint32_t lds, karg; void *code; } Kern;
enum { KG, KDUAL, KINV, KATTN, KSEAM, NK };
static Kern kern[NK] = {
    {"k_dsv41_gemm_mxfp8_m1_kw4.bin", 8196, 216, 0}, {"k_dsv41_dual_qkv_prep.bin", 16, 96, 0},
    {"k_dsv41_inv_rope_pack.bin", 0, 64, 0},         {"k_dsv41_attn_a8w8_h16.bin", 152576, 160, 0},
    {"k_dsv41_hc_seam.bin", 107540, 216, 0}};

static int load_kernel(Kern *k, const char *dir) {
    char p[2048];
    snprintf(p, sizeof p, "%s/%s", dir, k->file);
    size_t n;
    uint8_t *b = slurp(p, &n);
    uint32_t lds, karg;
    if (!b || n < 512) { fprintf(stderr, "missing %s\n", p); return 0; }
    memcpy(&lds, b, 4);
    memcpy(&karg, b + 8, 4);
    if (lds != k->lds || karg != k->karg) {
        fprintf(stderr, "%s: header lds %u karg %u, want %u %u\n", p, lds, karg, k->lds, k->karg);
        return 0;
    }
    if (!dry) {
        size_t csz = (n + 8191) & ~(size_t)4095;
        k->code = kfd_mgpu_alloc_vram(0, csz, KFD_ALLOC_VRAM_EXEC);
        if (!k->code) return 0;
        memset(k->code, 0, csz);
        memcpy(k->code, b, n);
    }
    free(b);
    return 1;
}

static void launch(int k, const void *args, size_t asz, uint32_t wgs, uint32_t block) {
    if (dry) return;
    void *ka = dev(asz);
    memcpy(ka, args, asz);
    atomic_thread_fence(memory_order_seq_cst);
    kfd_mgpu_enqueue(0, kern[k].code, ka, wgs * block, block, kern[k].lds);
}
static int sync_ok(const char *what) {
    if (dry) return 1;
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) { fprintf(stderr, "%s: sync failed (%lld)\n", what, (long long)rc); return 0; }
    return 1;
}

/* ------------------------------------------------------------------ comparisons */
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float e4m3f(uint8_t c) {
    int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return s ? -v : v;
}
static int fails;
static void verdict(const char *stage, const char *what, double v, double lim) {
    int ok = v <= lim;
    printf("  %-26s %-28s %10.3e (limit %.1e) %s\n", stage, what, v, lim, ok ? "PASS" : "FAIL");
    fails += !ok;
}
/* relative L2 of (MXFP8 a) vs (MXFP8 b), both dequantized; rows of n bytes with n/32 scales */
static double rel_mx(const uint8_t *a, const uint8_t *as, const uint8_t *b, const uint8_t *bs, size_t rows, size_t n) {
    double num = 0, den = 0;
    for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < n; i++) {
            double x = e4m3f(a[r * n + i]) * ldexp(1, as[r * (n / 32) + i / 32] - 127);
            double y = e4m3f(b[r * n + i]) * ldexp(1, bs[r * (n / 32) + i / 32] - 127);
            num += (x - y) * (x - y);
            den += y * y;
        }
    return sqrt(num / (den > 0 ? den : 1e-30));
}
static double frac_diff(const uint8_t *a, const uint8_t *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; i++) d += a[i] != b[i];
    return (double)d / (double)n;
}
static double rel_bf(const uint16_t *a, const uint16_t *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        double x = bf2f(a[i]), y = bf2f(b[i]);
        num += (x - y) * (x - y);
        den += y * y;
    }
    return sqrt(num / (den > 0 ? den : 1e-30));
}
static double rel_f(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        num += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
        den += (double)b[i] * b[i];
    }
    return sqrt(num / (den > 0 ? den : 1e-30));
}
/* bf16 rows of 2 elements per dword (inbox) vs bf16 codes */
static double rel_inbox(const uint32_t *ib, const uint16_t *e, size_t n) { return rel_bf((const uint16_t *)ib, e, n); }

/* ------------------------------------------------------------------ stage helpers */
static uint32_t *cnt;          /* GEMM epilogue counters (zero, self-resetting) */

static uint32_t kslices(uint32_t G, uint32_t N, uint32_t Kp) {
    uint32_t nb = G * N / 32, steps = Kp / 128, ks = 1;
    while (steps / (ks * 2) >= 4 && nb * ks * 2 <= 512) ks *= 2;
    return ks;
}
static void gemm(const void *x, const void *xs, int ldx, long long x_g, long long xs_g, const void *wp, const void *ws,
                 long long wp_g, long long ws_g, float *y, uint32_t G, uint32_t N, uint32_t Kp, const Dsv41GemmEpi *epi) {
    uint32_t ks = kslices(G, N, Kp);
    GemmK k;
    memset(&k, 0, sizeof k);
    k.x = x; k.xs = xs; k.wp = wp; k.ws = ws; k.y = y;
    k.Mr = M; k.N = (int)N; k.Kp = (int)Kp; k.ldy = (int)N; k.groups = (int)G; k.out_bf16 = 0;
    k.x_g = x_g; k.xs_g = xs_g; k.wp_g = wp_g; k.ws_g = ws_g; k.y_g = (long long)M * N;
    k.kslices = (int)ks; k.ldx = ldx;
    if (epi) { k.epi = *epi; k.epi.cnt = cnt; }
    launch(KG, &k, sizeof k, G * (N / 32) * ks, 128);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s FIXTURE GEMM_DIR SEAM_DIR ATTN_DIR E24A_DIR [--dry]\n", argv[0]); return 64; }
    dry = argc > 6 && !strcmp(argv[6], "--dry");
    fx = slurp(argv[1], &fxn);
    if (!fx || fxn < 8 || memcmp(fx, "DSV4SMK1", 8)) { fprintf(stderr, "bad fixture %s\n", argv[1]); return 1; }
    if (!dry && kfd_mgpu_init(1) < 0) { fprintf(stderr, "kfd_mgpu_init failed\n"); return 1; }
    const char *dirs[NK];   /* argv: GEMM_DIR SEAM_DIR ATTN_DIR E24A_DIR */
    dirs[KG] = argv[2]; dirs[KSEAM] = argv[3]; dirs[KATTN] = argv[4]; dirs[KDUAL] = argv[5]; dirs[KINV] = argv[5];
    for (int i = 0; i < NK; i++)
        if (!load_kernel(&kern[i], dirs[i])) { if (!dry) kfd_mgpu_fini(); return 1; }

    /* ---- inputs */
    const size_t WQKV = 1792ull * 5120, WQB = 8192ull * 1280, WOA = 1024ull * 4096, WOB = 5120ull * 2048;
    uint8_t *x = up("x", M * D), *xs = up("xs", M * 160);
    uint8_t *wqkv = up("wqkv_a.wp", WQKV), *wqkvs = up("wqkv_a.ws", 56 * 160);
    uint16_t *qn = up("q_norm_w", 1280 * 2), *kvn = up("kv_norm_w", 512 * 2);
    float *rot = up("rot", M * 64 * 4);
    uint32_t *pos = up("pos", M * 4);
    uint32_t pids_h[M] = {0, 1, 2, 3};
    uint32_t *pids = dev(sizeof pids_h);
    memcpy(pids, pids_h, sizeof pids_h);
    uint8_t *wqb[4], *wqbs[4], *woa[4], *woas[4], *wob[4], *wobs[4];
    float *sink[4];
    for (int r = 0; r < 4; r++) {
        char n[32];
        snprintf(n, 32, "r%d.wq_b.wp", r); wqb[r] = up(n, WQB);
        snprintf(n, 32, "r%d.wq_b.ws", r); wqbs[r] = up(n, 256 * 40);
        snprintf(n, 32, "r%d.wo_a.wp", r); woa[r] = up(n, 2 * WOA);
        snprintf(n, 32, "r%d.wo_a.ws", r); woas[r] = up(n, 2 * 32 * 128);
        snprintf(n, 32, "r%d.wo_b.wp", r); wob[r] = up(n, WOB);
        snprintf(n, 32, "r%d.wo_b.ws", r); wobs[r] = up(n, 160 * 64);
        snprintf(n, 32, "r%d.sink", r); sink[r] = up(n, 16 * 4);
    }
    /* attention index lists: row j attends window rows 0..j (SWA pool rows = positions) */
    int ptr_h[M + 1] = {0, 1, 3, 6, 10}, idx_h[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3}, zero_h[M + 1] = {0};
    int *ptr_w = dev(sizeof ptr_h), *idx_w = dev(sizeof idx_h), *ptr_c = dev(sizeof zero_h);
    memcpy(ptr_w, ptr_h, sizeof ptr_h); memcpy(idx_w, idx_h, sizeof idx_h); memcpy(ptr_c, zero_h, sizeof zero_h);
    cnt = dev(4096);

    /* ---- work buffers */
    float *y_qkv = dev(M * 1792 * 4), *y_qb = dev(M * 8192 * 4), *y_oa = dev(M * 2048 * 4), *y_ob = dev(M * D * 4);
    uint8_t *qr_x = dev(M * 1280), *qr_xs = dev(M * 40);
    uint8_t *kv = dev(16 * 512), *kvs = dev(16 * 16);
    uint8_t *q8 = dev(M * 8192), *q8s = dev(M * 256);
    uint16_t *att = dev(M * 8192 * 2);
    uint8_t *oax = dev(M * 8192), *oaxs = dev(M * 256);
    uint8_t *obx = dev(M * 2048), *obxs = dev(M * 64);
    uint32_t *inbox[4];
    for (int r = 0; r < 4; r++) inbox[r] = dev(M * D * 2);
    uint16_t *R = up("R", M * 4 * D * 2), *S = dev(M * 4 * D * 2), *xb = dev(M * D * 2), *xn = dev(M * D * 2);
    float *coef_in = up("coef_in", M * 24 * 4), *coef_out = dev(M * 24 * 4), *part = dev(M * 10 * 26 * 4);
    float *fn = up("hc_fn", 24 * 20480 * 4), *base = up("hc_base", 24 * 4), *scale = up("hc_scale", 3 * 4);
    uint16_t *fnw = up("ffn_norm_w", D * 2);
    uint8_t *xq = dev(M * D), *xqs = dev(M * 160);
    uint32_t *seam_cnt = dev(64), *lerr = dev(4);
    if (dry) {
        printf("dry: fixture %zu bytes, %u buffers, 5 kernels with matching headers\nSMOKE_DRY_OK\n", fxn, nbufs);
        return 0;
    }

    for (int pass = 0; pass < 2; pass++) {
        const int chained = pass == 1;
        printf("%s\n", chained ? "CHAINED (planner order, our outputs feed the next stage)" : "ISOLATED (golden input per stage)");
        /* 1. wqkv_a GEMM (replicated) */
        memset(y_qkv, 0, M * 1792 * 4);
        gemm(x, xs, D, 0, 0, wqkv, wqkvs, 0, 0, y_qkv, 1, 1792, D, NULL);
        if (!sync_ok("wqkv_a")) return 2;
        verdict("wqkv_a GEMM", "rel L2 vs golden (bf16)", rel_f(y_qkv, rec("e.wqkv_a", M * 1792 * 4), M * 1792), 5e-3);
        /* 2. dual_qkv_prep: q norm + MXFP8, kv norm + RoPE + MXFP8 into the SWA pool rows 0..3 */
        if (!chained) memcpy(y_qkv, rec("e.wqkv_a", M * 1792 * 4), M * 1792 * 4);
        DualK dq = {y_qkv, qn, kvn, rot, pos, pids, qr_x, qr_xs, kv, kvs, M, 1792, 0, 1 /* DIRECT_PHYS_ROW */};
        launch(KDUAL, &dq, sizeof dq, 2 * M, 128);
        if (!sync_ok("dual_qkv")) return 2;
        verdict("dual_qkv q", "MXFP8 rel vs golden", rel_mx(qr_x, qr_xs, rec("e.qr_x", M * 1280), rec("e.qr_xs", M * 40), M, 1280),
                chained ? 3e-2 : 1e-2);
        verdict("dual_qkv kv (SWA rows)", "MXFP8 rel vs golden", rel_mx(kv, kvs, rec("e.kv", M * 512), rec("e.kvs", M * 16), M, 512),
                chained ? 3e-2 : 1e-2);
        if (!chained) { memcpy(qr_x, rec("e.qr_x", M * 1280), M * 1280); memcpy(qr_xs, rec("e.qr_xs", M * 40), M * 40);
                        memcpy(kv, rec("e.kv", M * 512), M * 512); memcpy(kvs, rec("e.kvs", M * 16), M * 16); }
        for (int r = 0; r < 4; r++) {
            char n[32], st[40];
            /* 3a. wq_b GEMM + EPI_QROPE */
            Dsv41GemmEpi e = {0};
            e.mode = EPI_QROPE; e.zero_after = 1; e.q = q8; e.qs = q8s; e.q_ld = 8192; e.qs_ld = 256; e.rot = rot; e.pos = pos;
            memset(y_qb, 0, M * 8192 * 4);
            gemm(qr_x, qr_xs, 1280, 0, 0, wqb[r], wqbs[r], 0, 0, y_qb, 1, 8192, 1280, &e);
            if (!sync_ok("wq_b")) return 2;
            snprintf(n, 32, "e%d.q", r);
            {   /* golden Q is bf16 (the model does not quantize Q): compare our FP8 Q dequantized */
                const uint16_t *eq = rec(n, M * 8192 * 2);
                double num = 0, den = 0;
                for (size_t i = 0; i < M * 8192; i++) {
                    double v = e4m3f(q8[i]) * ldexp(1, q8s[i / 32] - 127), w = bf2f(eq[i]);
                    num += (v - w) * (v - w); den += w * w;
                }
                snprintf(st, 40, "wq_b+QROPE r%d", r);
                verdict(st, "FP8 Q rel vs golden bf16 Q", sqrt(num / den), 4e-2);
            }
            {   /* golden act_quant of the golden bf16 Q: our bytes should match it almost everywhere */
                char n2[32];
                snprintf(n, 32, "e%d.q8", r); snprintf(n2, 32, "e%d.q8s", r);
                if (!chained) {
                    verdict(st, "Q codes differing (fraction)", frac_diff(q8, rec(n, M * 8192), M * 8192), 2e-2);
                    verdict(st, "Q scales differing (fraction)", frac_diff(q8s, rec(n2, M * 256), M * 256), 2e-2);
                    memcpy(q8, rec(n, M * 8192), M * 8192); memcpy(q8s, rec(n2, M * 256), M * 256);
                }
            }
            /* 3b. attention (window rows only at layer 0) */
            AttnK ak;
            memset(&ak, 0, sizeof ak);
            ak.q_ptr = q8; ak.q_scale_ptr = q8s; ak.unified_kv_ptr = kv; ak.unified_kv_scale_ptr = kvs;
            ak.kv_ptr = kv; ak.kv_scale_ptr = kvs; ak.attn_sink_ptr = sink[r]; ak.out_ptr = att;
            ak.kv_indptr_prefix = ptr_c; ak.kv_indices_prefix = idx_w; ak.kv_indptr_extend = ptr_w; ak.kv_indices_extend = idx_w;
            ak.N = M; ak.H = 16; ak.total_pages = 0; ak.total_tokens = M;
            ak.stride_q_n = 8192; ak.stride_q_h = 512; ak.stride_q_scale_n = 256; ak.stride_q_scale_h = 16;
            ak.stride_o_n = 8192; ak.stride_o_h = 512;
            ak.stride_unified_kv_page = 512; ak.stride_unified_kv_scale_page = 16; ak.stride_kv_page = 512; ak.stride_kv_scale_page = 16;
            ak.softmax_scale = 1.f / sqrtf(512.f);
            launch(KATTN, &ak, sizeof ak, M, 128);
            if (!sync_ok("attention")) return 2;
            snprintf(n, 32, "e%d.attn", r);
            snprintf(st, 40, "attention r%d", r);
            verdict(st, "bf16 rel vs golden", rel_bf(att, rec(n, M * 8192 * 2), M * 8192), 5e-2);
            if (!chained) memcpy(att, rec(n, M * 8192 * 2), M * 8192 * 2);
            /* 3c. inverse RoPE + MXFP8 token-major [M][2][4096] */
            InvK ik = {att, rot, pos, oax, oaxs, M, 16, 0, 0, 0, 0};
            launch(KINV, &ik, sizeof ik, M * 16, 128);
            if (!sync_ok("inv_rope")) return 2;
            char n2[32];
            snprintf(n, 32, "e%d.wo_a_x", r); snprintf(n2, 32, "e%d.wo_a_xs", r);
            snprintf(st, 40, "inv_rope r%d", r);
            verdict(st, chained ? "MXFP8 rel vs golden" : "bytes differing (fraction)",
                    chained ? rel_mx(oax, oaxs, rec(n, M * 8192), rec(n2, M * 256), M, 8192) : frac_diff(oax, rec(n, M * 8192), M * 8192),
                    chained ? 6e-2 : 1e-3);
            if (!chained) {
                verdict(st, "scales differing (fraction)", frac_diff(oaxs, rec(n2, M * 256), M * 256), 1e-3);
                memcpy(oax, rec(n, M * 8192), M * 8192); memcpy(oaxs, rec(n2, M * 256), M * 256);
            }
            /* 3d. wo_a GEMM (2 groups) + EPI_MXFP8 -> wo_b input [M][2048] */
            Dsv41GemmEpi ea = {0};
            ea.mode = EPI_MXFP8; ea.zero_after = 1; ea.q = obx; ea.qs = obxs; ea.q_ld = 2048; ea.qs_ld = 64;
            memset(y_oa, 0, M * 2048 * 4);
            gemm(oax, oaxs, 8192, 4096, 128, woa[r], woas[r], (long long)WOA, 32 * 128, y_oa, 2, 1024, 4096, &ea);
            if (!sync_ok("wo_a")) return 2;
            snprintf(n, 32, "e%d.wo_b_x", r); snprintf(n2, 32, "e%d.wo_b_xs", r);
            snprintf(st, 40, "wo_a+MXFP8 r%d", r);
            verdict(st, chained ? "MXFP8 rel vs golden" : "bytes differing (fraction)",
                    chained ? rel_mx(obx, obxs, rec(n, M * 2048), rec(n2, M * 64), M, 2048) : frac_diff(obx, rec(n, M * 2048), M * 2048),
                    chained ? 6e-2 : 1e-2);
            if (!chained) {
                verdict(st, "scales differing (fraction)", frac_diff(obxs, rec(n2, M * 64), M * 64), 1e-2);
                memcpy(obx, rec(n, M * 2048), M * 2048); memcpy(obxs, rec(n2, M * 64), M * 64);
            }
            /* 3e. wo_b GEMM + EPI_PUSH into slot r of the (single-GPU) inbox set */
            for (size_t i = 0; i < M * D / 2; i++) inbox[r][i] = 0x80008000u;
            Dsv41GemmEpi eb = {0};
            eb.mode = EPI_PUSH; eb.zero_after = 1; eb.dst[0] = inbox[r]; eb.n_dst = 1; eb.dst_ld = D;
            memset(y_ob, 0, M * D * 4);
            gemm(obx, obxs, 2048, 0, 0, wob[r], wobs[r], 0, 0, y_ob, 1, D, 2048, &eb);
            if (!sync_ok("wo_b")) return 2;
            snprintf(n, 32, "e%d.partial", r);
            snprintf(st, 40, "wo_b+PUSH r%d", r);
            verdict(st, "bf16 partial rel vs golden", rel_inbox(inbox[r], rec(n, M * D * 2), M * D), chained ? 6e-2 : 5e-3);
            if (!chained) memcpy(inbox[r], rec(n, M * D * 2), M * D * 2);
        }
        /* 4. seam: sum of the 4 slots + hc_post + mixes + Sinkhorn + hc_pre + RMSNorm + MXFP8 */
        SeamK sk;
        memset(&sk, 0, sizeof sk);
        for (int r = 0; r < 4; r++) sk.src[r] = inbox[r];
        sk.R = R; sk.S = S; sk.coef_in = coef_in; sk.coef_out = coef_out; sk.fn = fn; sk.base = base; sk.scale = scale;
        sk.norm_w = fnw; sk.xb = xb; sk.part = part; sk.counters = seam_cnt; sk.xq = xq; sk.xs = xqs; sk.xn = xn;
        sk.src_ld = D; sk.n_src = 4; sk.Mr = M; sk.norm_eps = 1e-20f; sk.hc_eps = 1e-6f; sk.sinkhorn_iters = 20;
        sk.src_kind = 1; sk.lamport_err = lerr;
        *lerr = 0;
        launch(KSEAM, &sk, sizeof sk, 10, 256);
        if (!sync_ok("seam")) return 2;
        size_t unarmed = 0;
        for (int r = 0; r < 4; r++)
            for (size_t i = 0; i < M * D / 2; i++) unarmed += inbox[r][i] != 0x80008000u;
        const double tol = chained ? 6e-2 : 1e-2;
        verdict("seam", "stream S rel vs golden", rel_bf(S, rec("e.S", M * 4 * D * 2), M * 4 * D), tol);
        verdict("seam", "xb rel vs golden", rel_bf(xb, rec("e.xb", M * D * 2), M * D), tol);
        verdict("seam", "xn rel vs golden", rel_bf(xn, rec("e.xn", M * D * 2), M * D), tol);
        verdict("seam", "coef_out rel vs golden", rel_f(coef_out, rec("e.coef", M * 24 * 4), M * 24), chained ? 1e-2 : 1e-3);
        verdict("seam", "lamport_err + not re-armed", (double)(*lerr + unarmed), 0);
        {
            unsigned left = 0;
            for (int i = 0; i < 1024; i++) left += cnt[i] != 0;
            for (int i = 0; i < 16; i++) left += seam_cnt[i] != 0;
            verdict("all", "GEMM + seam counters not reset", (double)left, 0);
        }
    }
    verdict("all", "guard bands (0 = intact)", guards_ok() ? 0 : 1, 0);
    printf(fails ? "SMOKE_FAIL (%d checks)\n" : "SMOKE_PASS\n", fails);
    kfd_mgpu_fini();
    return fails ? 1 : 0;
}
