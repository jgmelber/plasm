/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * GPU check of k_dsv41_attn_a8w8_h16 against gen_attn_case.py fixtures.
 *
 *   test_attn_gpu KERNEL.bin CASE.bin [CASE.bin ...] [--bench ITERS] [--dry]
 *   --dry: check the blob and fixtures and print the launches; no GPU access.
 *
 * One GPU (rank 0). Grid = N workgroups x 128 threads (H = 16 per rank, so
 * block_id_y = 0). Checks the kernel descriptor first, guard bytes around
 * every buffer after the run, and the output against the fixture's expected
 * BF16 output (max |err| / max |ref| <= 2e-2). Exit 0 only if every case
 * passes. No GPU work is issued if any fixture or descriptor check fails.
 */
#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdatomic.h>

#define KFD_MEM_VRAM          0x00000001u
#define KFD_MEM_WRITABLE      0x80000000u
#define KFD_MEM_EXECUTABLE    0x40000000u
#define KFD_MEM_PUBLIC        0x20000000u
#define KFD_MEM_NO_SUBSTITUTE 0x10000000u
#define KFD_ALLOC_VRAM_PUBLIC (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_EXEC   (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
_Static_assert(KFD_ALLOC_VRAM_PUBLIC == 0xB0000001u, "flags");
_Static_assert(KFD_ALLOC_VRAM_EXEC == 0xF0000001u, "flags");

extern int64_t kfd_mgpu_init(int);
extern void   *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void    kfd_mgpu_enqueue(int, void *, void *, uint32_t, uint32_t, uint32_t);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

/* AITER OPUS opus_mla_v41_prefill_kargs */
typedef struct {
    const void *q_ptr, *q_scale_ptr, *unified_kv_ptr, *unified_kv_scale_ptr, *kv_ptr, *kv_scale_ptr;
    const void *attn_sink_ptr;
    void       *out_ptr;
    const int  *kv_indptr_prefix, *kv_indices_prefix, *kv_indptr_extend, *kv_indices_extend;
    int N, H, total_pages, total_tokens;
    int stride_q_n, stride_q_h, stride_q_scale_n, stride_q_scale_h, stride_o_n, stride_o_h;
    int stride_unified_kv_page, stride_unified_kv_scale_page, stride_kv_page, stride_kv_scale_page;
    float softmax_scale;
} Kargs;
_Static_assert(sizeof(Kargs) == 160, "kernarg_size is 160");
_Static_assert(offsetof(Kargs, N) == 96 && offsetof(Kargs, stride_q_n) == 112, "kargs");
_Static_assert(offsetof(Kargs, softmax_scale) == 152, "kargs");

#define D 512
#define WG 128
#define LDS_BYTES 152576u
#define GUARD 512

typedef struct { uint8_t *p; size_t n; } Buf;
static Buf bufs[256];   /* 13 per case */
static unsigned nbufs;

static void *reserve(size_t n) {
    if (nbufs >= sizeof(bufs) / sizeof(bufs[0])) { fprintf(stderr, "reserve: buffer table full\n"); return NULL; }
    uint8_t *a = kfd_mgpu_alloc_vram(0, n + 2 * GUARD + 64, KFD_ALLOC_VRAM_PUBLIC);
    if (!a) return NULL;
    memset(a, 0xb7, GUARD);
    memset(a + GUARD + n, 0xc5, GUARD);
    bufs[nbufs++] = (Buf){a + GUARD, n};
    return a + GUARD;
}

static int guards_ok(void) {
    for (unsigned i = 0; i < nbufs; i++) {
        for (unsigned j = 0; j < GUARD; j++) {
            if (bufs[i].p[-1 - (int)j] != 0xb7 || bufs[i].p[bufs[i].n + j] != 0xc5) return 0;
        }
    }
    return 1;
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

static uint32_t rd32(const uint8_t *p) { uint32_t x; memcpy(&x, p, 4); return x; }

static int desc_ok(const uint8_t *k, size_t n) {
    if (n < 512) return 0;
    return rd32(k + 0) == LDS_BYTES && rd32(k + 4) == 0 /* no scratch */ && rd32(k + 8) == 160 &&
           rd32(k + 16) == 256 && rd32(k + 20) == 0 &&
           (rd32(k + 52) & 0x180u) == 0x180u /* TGID_X, TGID_Y */ &&
           (rd32(k + 56) & 0xFFFFu) == 0x0408u;
}

typedef struct {
    uint32_t N, H, d, rows_c, rows_w, nnz_c, nnz_w, has_sink, pad;
    float scale;
    const uint8_t *q, *qs, *kc, *kcs, *kw, *kws;
    const float *sink;
    const int32_t *ptr_c, *idx_c, *ptr_w, *idx_w;
    const float *exp;
} Case;

static int parse(const uint8_t *b, size_t n, Case *c) {
    if (n < 48 || memcmp(b, "DSV4ATT1", 8)) return 0;
    memcpy(&c->N, b + 8, 36);
    memcpy(&c->scale, b + 44, 4);
    if (c->d != D || c->H != 16 || !c->N || c->N > 65536) return 0;
    size_t off = 48, NH = (size_t)c->N * c->H;
#define TAKE(dst, type, cnt) do { size_t _s = (size_t)(cnt) * sizeof(type); if (off + _s > n) return 0; \
        dst = (const type *)(b + off); off += _s; } while (0)
    TAKE(c->q, uint8_t, NH * D);
    TAKE(c->qs, uint8_t, NH * 16);
    TAKE(c->kc, uint8_t, (size_t)c->rows_c * D);
    TAKE(c->kcs, uint8_t, (size_t)c->rows_c * 16);
    TAKE(c->kw, uint8_t, (size_t)c->rows_w * D);
    TAKE(c->kws, uint8_t, (size_t)c->rows_w * 16);
    TAKE(c->sink, float, c->H);
    TAKE(c->ptr_c, int32_t, c->N + 1);
    TAKE(c->idx_c, int32_t, c->nnz_c);
    TAKE(c->ptr_w, int32_t, c->N + 1);
    TAKE(c->idx_w, int32_t, c->nnz_w);
    TAKE(c->exp, float, NH * D);
#undef TAKE
    if (off != n) return 0;
    /* indices must be compacted and in range: the kernel does not mask -1 */
    if (c->ptr_c[0] || c->ptr_w[0] || (uint32_t)c->ptr_c[c->N] != c->nnz_c || (uint32_t)c->ptr_w[c->N] != c->nnz_w)
        return 0;
    for (uint32_t i = 0; i < c->nnz_c; i++) if (c->idx_c[i] < 0 || (uint32_t)c->idx_c[i] >= c->rows_c) return 0;
    for (uint32_t i = 0; i < c->nnz_w; i++) if (c->idx_w[i] < 0 || (uint32_t)c->idx_w[i] >= c->rows_w) return 0;
    return 1;
}

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

#define COPY(dst, src, n) do { size_t _n = (size_t)(n); void *_d = reserve(_n ? _n : 4); if (!_d) return -1; \
        if (_n) { memcpy(_d, src, _n); } dst = _d; } while (0)

static int run_case(const char *name, const Case *c, void *code, int bench) {
    size_t NH = (size_t)c->N * c->H;
    Kargs k;
    memset(&k, 0, sizeof(k));
    void *p;
    COPY(p, c->q, NH * D);                         k.q_ptr = p;
    COPY(p, c->qs, NH * 16);                       k.q_scale_ptr = p;
    COPY(p, c->kc, (size_t)c->rows_c * D);         k.unified_kv_ptr = p;
    COPY(p, c->kcs, (size_t)c->rows_c * 16);       k.unified_kv_scale_ptr = p;
    COPY(p, c->kw, (size_t)c->rows_w * D);         k.kv_ptr = p;
    COPY(p, c->kws, (size_t)c->rows_w * 16);       k.kv_scale_ptr = p;
    COPY(p, c->sink, c->H * 4);                    k.attn_sink_ptr = c->has_sink ? p : NULL;
    COPY(p, c->ptr_c, (c->N + 1) * 4);             k.kv_indptr_prefix = p;
    COPY(p, c->idx_c, (size_t)c->nnz_c * 4);       k.kv_indices_prefix = p;
    COPY(p, c->ptr_w, (c->N + 1) * 4);             k.kv_indptr_extend = p;
    COPY(p, c->idx_w, (size_t)c->nnz_w * 4);       k.kv_indices_extend = p;
    uint16_t *out = reserve(NH * D * 2);
    if (!out) return -1;
    memset(out, 0xEE, NH * D * 2);                 /* NaN pattern: unwritten output fails */
    k.out_ptr = out;
    k.N = (int)c->N; k.H = (int)c->H;
    k.total_pages = (int)c->rows_c; k.total_tokens = (int)c->rows_w;
    k.stride_q_n = (int)(c->H * D); k.stride_q_h = D;
    k.stride_q_scale_n = (int)(c->H * 16); k.stride_q_scale_h = 16;
    k.stride_o_n = (int)(c->H * D); k.stride_o_h = D;
    k.stride_unified_kv_page = D; k.stride_unified_kv_scale_page = 16;
    k.stride_kv_page = D; k.stride_kv_scale_page = 16;
    k.softmax_scale = c->scale;
    Kargs *ka = reserve(sizeof(Kargs));
    if (!ka) return -1;
    memcpy(ka, &k, sizeof(k));
    atomic_thread_fence(memory_order_seq_cst);

    kfd_mgpu_enqueue(0, code, ka, c->N * WG, WG, LDS_BYTES);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) {
        fprintf(stderr, "%s: sync failed (%lld)\n", name, (long long)rc);
        return -2;
    }
    double maxref = 0, maxerr = 0;
    size_t bad = 0;
    for (size_t i = 0; i < NH * D; i++) {
        float g = bf2f(out[i]);
        double e = c->exp[i];
        if (fabs(e) > maxref) maxref = fabs(e);
        if (!isfinite(g)) { bad++; continue; }
        if (fabs(g - e) > maxerr) maxerr = fabs(g - e);
    }
    double rel = maxref > 0 ? maxerr / maxref : maxerr;
    int ok = !bad && rel <= 2e-2 && guards_ok();
    printf("%-10s N=%-3u nnz=%-6u max|err|=%.3e rel=%.2e nonfinite=%zu guards=%s -> %s\n", name, c->N,
           c->nnz_c + c->nnz_w, maxerr, rel, bad, guards_ok() ? "ok" : "BAD", ok ? "PASS" : "FAIL");
    if (ok && bench > 0) {
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) kfd_mgpu_enqueue(0, code, ka, c->N * WG, WG, LDS_BYTES);
        rc = kfd_mgpu_sync_all();
        uint64_t t1 = now_ns();
        if (rc < 0) return -2;
        printf("%-10s bench: %.2f us per launch (host-timed, %d back-to-back)\n", name,
               (double)(t1 - t0) / 1e3 / bench, bench);
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int bench = 0, ncase = 0, dry = 0;
    const char *cases[64];
    if (argc < 3) {
        fprintf(stderr, "usage: %s KERNEL.bin CASE.bin... [--bench N]\n", argv[0]);
        return 64;
    }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dry")) dry = 1;
        else if (ncase < 64) cases[ncase++] = argv[i];
    }
    size_t kn;
    uint8_t *kb = slurp(argv[1], &kn);
    if (!kb || !desc_ok(kb, kn)) { fprintf(stderr, "bad kernel blob %s\n", argv[1]); return 1; }
    /* parse every fixture before touching the GPU */
    static Case cs[64];
    static uint8_t *raw[64];
    for (int i = 0; i < ncase; i++) {
        size_t n;
        raw[i] = slurp(cases[i], &n);
        if (!raw[i] || !parse(raw[i], n, &cs[i])) { fprintf(stderr, "bad fixture %s\n", cases[i]); return 1; }
    }
    if (dry) {
        for (int i = 0; i < ncase; i++)
            printf("dry: %s N=%u nnz_c=%u nnz_w=%u sink=%u -> grid %u x %u threads, LDS %u\n", cases[i], cs[i].N,
                   cs[i].nnz_c, cs[i].nnz_w, cs[i].has_sink, cs[i].N, WG, LDS_BYTES);
        if ((size_t)ncase * 13 > sizeof(bufs) / sizeof(bufs[0])) {   /* 13 buffers per case at most */
            fprintf(stderr, "dry: %d cases need more than %zu buffers\n", ncase, sizeof(bufs) / sizeof(bufs[0]));
            return 1;
        }
        printf("ATTN_DRY_OK\n");
        return 0;
    }
    if (kfd_mgpu_init(1) < 0) { fprintf(stderr, "kfd_mgpu_init failed\n"); return 1; }
    size_t csz = (kn + 8191) & ~(size_t)4095;
    uint8_t *code = kfd_mgpu_alloc_vram(0, csz, KFD_ALLOC_VRAM_EXEC);
    if (!code) { kfd_mgpu_fini(); return 1; }
    memset(code, 0, csz);
    memcpy(code, kb, kn);
    atomic_thread_fence(memory_order_seq_cst);
    if (memcmp(code, kb, kn)) { kfd_mgpu_fini(); return 1; }
    int fails = 0;
    for (int i = 0; i < ncase; i++) {
        const char *nm = strrchr(cases[i], '/') ? strrchr(cases[i], '/') + 1 : cases[i];
        int r = run_case(nm, &cs[i], code, bench);
        if (r == -2) { fails++; break; }           /* sync failure: stop issuing work */
        if (r) fails++;
    }
    kfd_mgpu_fini();
    printf(fails ? "ATTN_GPU_FAIL (%d)\n" : "ATTN_GPU_PASS\n", fails);
    return fails ? 1 : 0;
}
