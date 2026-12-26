/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * CPU test of ergo_sample_init + ergo_sample_hook with the runtime stubbed: kfd_mgpu_enqueue checks
 * the launch and computes the candidates in C. --fast-topk 0 and 1 must sample the same tokens, and
 * a missing new image must select the old one.
 *   nasm -f elf64 -DMS_SPX_TP4 -I.. -I../../../../runtime ../ergo_sample_host.asm -o esh.o
 *   cc -O2 -no-pie test_ergo_sample_hook.c esh.o -lm && ./a.out KERNEL_DIR DIR_WITH_ONLY_THE_OLD_IMAGE
 * Run it from a directory without build/: the module looks there next. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { G = 4, V = 65536, K = 64, R = 9, TOK = 40 };
typedef struct { float y; uint32_t id; } Cand;
typedef struct { float t, top_p; uint64_t seed; } Req;
typedef struct { uint64_t p[4]; uint32_t stride, vloc, voff, rows, k; } Ka;
extern int ergo_sample_init(const char *dir);
extern int ergo_sample_hook(const void *fwd_args, uint32_t n_lm, const uint32_t *row_idx);
extern uint32_t ergo_fast_topk;
uint32_t g_n_gpus = G;
Req ergo_req_sampling[64];
static float *logits[G];
static const char *want_image;
static uint32_t want_lds;
static int bad, launches, vram_ka;
static char pool[G][65536] __attribute__((aligned(128)));
static uint32_t ka_bytes;

#define CHECK(c) do { if (!(c)) { bad++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
void *kfd_mgpu_alloc_vram(int g, uint64_t n, uint32_t f) { (void)g; (void)f; return aligned_alloc(4096, (n + 4095) & ~4095ull); }
void *kfd_mgpu_alloc_shared(uint64_t n) { return calloc(1, n); }
void kfd_mgpu_set_inst_pref(void *va, uint64_t n) { (void)va; (void)n; }
int64_t kfd_mgpu_sync_all(void) { return 0; }
void *ergo_cb_get_logits(int g) { return logits[g]; }
void *cb_alloc_ka(int g, uint32_t n)
{
    vram_ka++;
    ka_bytes = n;
    CHECK(n + 64 <= sizeof pool[g]);
    memset(pool[g], 0xEE, sizeof pool[g]);
    return pool[g] + 64;                    /* the least aligned block it may return */
}
static int by_y(const void *a, const void *b)
{
    const Cand *p = a, *q = b;
    return p->y != q->y ? (p->y < q->y ? 1 : -1) : (p->id > q->id) - (p->id < q->id);
}
int64_t kfd_mgpu_enqueue(int g, void *kern, void *kav, uint32_t grid, uint32_t block, uint32_t lds)
{
    static Cand c[V];
    const Ka *ka = kav;
    char img[4096];
    FILE *f = fopen(want_image, "rb");
    CHECK(f && fread(img, 1, sizeof img, f) == sizeof img && !memcmp(img, kern, sizeof img));
    if (f) fclose(f);
    launches++;
    if (vram_ka) {                          /* whole cache lines inside the allocation */
        const char *k = kav, *end = k + 64 + 4 * R, *a = pool[g] + 64;
        CHECK((uintptr_t)k % 128 == 0 && k >= a && k + (end - k + 127) / 128 * 128 <= a + ka_bytes);
        CHECK((const char *)ka->p[1] == k + 64);
    }
    CHECK(block == 1024 && grid == R * 1024 && lds == want_lds && ka->rows == R && ka->k == K);
    CHECK(ka->stride == V * 4 && ka->vloc == V && ka->voff == (uint32_t)g * V && (void *)ka->p[0] == (void *)logits[g]);
    for (int r = 0; r < R; r++) {
        float T = ((float *)ka->p[1])[r], s = T > 1e-4f ? 1 / T : 1, m = -INFINITY;
        double z = 0;
        for (int i = 0; i < V; i++) {
            c[i] = (Cand){ logits[g][(size_t)r * V + i] * s, ka->voff + i };
            m = fmaxf(m, c[i].y);
        }
        for (int i = 0; i < V; i++) z += exp((double)c[i].y - m);
        qsort(c, V, sizeof *c, by_y);
        memcpy((Cand *)ka->p[2] + r * K, c, K * sizeof *c);
        ((float *)ka->p[3])[2 * r] = m;
        ((float *)ka->p[3])[2 * r + 1] = (float)z;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    char hist[512], old[512];
    snprintf(hist, sizeof hist, "%s/k_cb_lmhead_topk_hist_ergo.bin", argv[1]);
    snprintf(old, sizeof old, "%s/k_cb_lmhead_sample_topk_ergo.bin", argv[1]);
    srand(3);
    for (int g = 0; g < G; g++) {
        logits[g] = malloc((size_t)R * V * 4);
        for (int i = 0; i < R * V; i++) logits[g][i] = (float)(12 * pow(rand() / (double)RAND_MAX, 6));
    }
    uint64_t meta[TOK + 16];
    uint32_t idx[R], fwd_n = 0, out[3][64];
    for (int i = 0; i < TOK + 16; i++) meta[i] = (uint64_t)(i % 7) << 32 | (uint32_t)(100 + i);
    for (int i = 0; i < R; i++) idx[i] = 3 * i;
    for (int i = 0; i < 64; i++) ergo_req_sampling[i] = (Req){ i % 3 ? 0.6f + 0.1f * (i % 5) : 0, i % 2 ? 1 : 0.95f, 99 + i };
    const struct { uint32_t fast; const char *dir, *image; uint32_t lds, fast_after; } t[3] = {
        { 0, argv[1], old, 1536, 0 }, { 1, argv[1], hist, 6720, 1 }, { 1, argv[2], old, 1536, 0 } };
    for (int q = 0; q < 3; q++) {
        for (int contiguous = 0; contiguous < 2; contiguous++) {
            uint64_t a[12] = { 0 };
            memset(out[q], 0xFF, sizeof out[q]);
            a[1] = (uint64_t)meta; a[5] = (uint64_t)out[q];
            ((uint32_t *)a)[17] = contiguous ? 5 : 0;           /* lm_start_tok */
            ergo_fast_topk = t[q].fast; want_image = t[q].image; want_lds = t[q].lds;
            launches = vram_ka = 0;
            CHECK(ergo_sample_init(t[q].dir) == 0);
            CHECK(ergo_fast_topk == t[q].fast_after);
            CHECK(ergo_sample_hook(a, R, contiguous ? NULL : idx) == 0);
            CHECK(launches == G && vram_ka == (t[q].fast_after ? G : 0));
            static uint32_t first[2][64];
            if (q == 0) memcpy(first[contiguous], out[q], sizeof out[q]);
            CHECK(!memcmp(first[contiguous], out[q], sizeof out[q]));
            for (int i = 0; i < 64; i++) fwd_n += out[q][i] != 0xFFFFFFFFu;
        }
    }
    CHECK(fwd_n == 6 * R);
    printf(bad ? "%d checks FAILED\n" : "PASSED\n", bad);
    return bad != 0;
}
