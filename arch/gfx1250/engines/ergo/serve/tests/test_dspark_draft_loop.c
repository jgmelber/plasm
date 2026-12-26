/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * CPU test of the DSpark draft step: the real dspark_runner.asm and host merge with the runtime
 * stubbed. At every sync the queued final norm, LM head, Markov and top-K dispatches take effect on
 * host memory: a hidden row is a tag (its slot row), a logit row a hash of the tag, the bias a hash of
 * the previous id. Every combination of the switches must draft the tokens computed directly.
 *   cc -O2 -no-pie test_dspark_draft_loop.c dspark_runner.o ergo_sample_host.o -lm
 *   ./a.out KERNEL_DIR MODE     (MODE: bit 0 --fast-topk, bit 1 --dsp-fast-markov, bit 2 --dsp-lm-rows,
 *                                bit 3 --dsp-fast-norm; needs 5 GiB of memory; run it from a directory
 *                                without build/) */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define STUB __attribute__((force_align_arg_pointer))
enum { G = 4, V = 65536, HID = 16384, MAXR = 64, NKERN = 16, KCOUNT = 12 };   /* KCOUNT = DSK_COUNT */
enum { K_NORM = 4, K_MARKOV = 6, K_TOPK = 7, K_MARKOV_WMMA = 9, K_FINAL_NORM = 10, K_TRUNK_NORM = 11 };
typedef struct { float y; uint32_t id; } Cand;
typedef struct { float t, top_p; uint64_t seed; } Req;
typedef struct {
    const uint32_t *ctx_idx; const uint64_t *ctx_meta; const uint32_t *cur; const uint64_t *slots, *base;
    uint32_t *out; uint32_t n_ctx, c; void **taps; uint32_t K, flags; const float *temps, *top_p;
    const uint64_t *seeds; float *logp, *conf; void **q; uint64_t pad;
} Args;
typedef struct { int g, kid, sys, seq; uint32_t grid, block, lds; uint8_t ka[288]; } Disp;
typedef struct { int g; char *C; const char *A; uint32_t M; int seq; } Gemm;

extern int ergo_cb_dspark_init(const char *dir);
extern int ergo_cb_dspark_step(const Args *);
extern uint32_t ergo_fast_topk, g_dsp_fast_markov, g_dsp_lm_rows, g_dsp_fast_norm;
extern void *dsp_kern[];
uint32_t g_n_gpus = G, g_stamp_tag;
const char *g_kern_dir;
void *g_ergo_output_w[8], *cb_p2p_a[8], *g_dsp_fc[8], *g_dsp_hidden_norm[8], *g_dsp_final_norm[8];
void *g_dsp_markov_w1[8], *g_dsp_markov_w2[8], *g_ergo_embed_host, *cb_df_overlap_fn;
Req ergo_req_sampling[64];

static int bad, seq, nq, ng, norm_rows, count[NKERN], lm_rows_seen, have_hist, have_wmma, have_norm, have_trunk;
static Disp q[8192];
static Gemm gm[256];
static char *br[G], *ka_pool[G];
static size_t ka_at[G];
static void *ws[G][512];
static char layers[G][8][4096];
#define CHECK(c) do { if (!(c)) { bad++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static void *zmap(uint64_t n)
{
    void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return p;
}
STUB void *kfd_mgpu_alloc_vram(int g, uint64_t n, uint32_t f) { (void)g; (void)f; return zmap(n); }
STUB void *kfd_mgpu_alloc_vram_p2p(int g, uint64_t n) { (void)g; return zmap(n); }
STUB void *kfd_mgpu_alloc_shared(uint64_t n) { return zmap(n); }
STUB void kfd_mgpu_set_inst_pref(void *va, uint64_t n) { (void)va; (void)n; }
STUB void muse_print_str(const char *s) { fputs(s, stdout); }
STUB void *cb_get_ws(int g) { return ws[g]; }
STUB void *ergo_cb_get_logits(int g) { (void)g; return 0; }
STUB int dsp_st_load_model_dir(void *d, int n, int s) { (void)d; (void)n; (void)s; return 0; }
STUB void *dsp_st_get_layer(int g, int l) { return layers[g][l]; }
STUB void cb_ar_8k_bf16_to_f32(int m, int off) { (void)m; (void)off; seq++; }
STUB void *cb_alloc_ka(int g, uint32_t n)
{
    void *p = ka_pool[g] + ka_at[g];
    memset(p, 0xEE, n);
    ka_at[g] += (n + 63) & ~63u;
    CHECK(ka_at[g] <= 8 << 20);
    return p;
}
STUB void cb_disp_gemm_bf16_opt(int g, char *C, const char *A, const char *B, uint32_t M, uint32_t N, uint32_t K, uint32_t bf)
{
    seq++;
    if (N != V) return;
    CHECK(K == 8192 && !bf && B == (const char *)g_ergo_output_w[g]);
    lm_rows_seen = (int)M;
    gm[ng++] = (Gemm){ g, C, A, M, seq };
}
static void enq(int g, void *kern, const void *ka, uint32_t grid, uint32_t block, uint32_t lds, int sys)
{
    int kid = 0;
    while (kid < KCOUNT && dsp_kern[g * KCOUNT + kid] != kern) kid++;
    CHECK(kid < KCOUNT && nq < 8192);
    q[nq] = (Disp){ g, kid, sys, ++seq, grid, block, lds, { 0 } };
    memcpy(q[nq].ka, ka, sizeof q[nq].ka);
    count[kid]++;
    nq++;
}
STUB int64_t kfd_mgpu_enqueue(int g, void *k, void *ka, uint32_t gr, uint32_t b, uint32_t l) { enq(g, k, ka, gr, b, l, 0); return 0; }
STUB int64_t kfd_mgpu_enqueue_nobar(int g, void *k, void *ka, uint32_t gr, uint32_t b, uint32_t l) { enq(g, k, ka, gr, b, l, 0); return 0; }
STUB int64_t kfd_mgpu_enqueue_sys(int g, void *k, void *ka, uint32_t gr, uint32_t b, uint32_t l) { enq(g, k, ka, gr, b, l, 1); return 0; }
STUB void kfd_mgpu_kick_all(void) {}

static uint32_t mix(uint64_t x) { x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; return (uint32_t)(x >> 32); }
static float base_logit(uint64_t tag, uint32_t id) { return (float)(16 * pow(mix(tag << 32 | id) / 4294967296.0, 40)); }
static float bias(uint32_t prev, uint32_t id) { return (float)(6 * pow(mix(((uint64_t)prev + 7919) << 20 ^ id) / 4294967296.0, 30)); }
static int by_y(const void *a, const void *b)
{
    const Cand *p = a, *r = b;
    return p->y != r->y ? (p->y < r->y ? 1 : -1) : (p->id > r->id) - (p->id < r->id);
}
#define U64(d, o) (*(uint64_t *)((d)->ka + (o)))
#define U32(d, o) (*(uint32_t *)((d)->ka + (o)))
static void run_gemm(const Gemm *m)
{
    for (uint32_t r = 0; r < m->M; r++) {
        uint64_t tag = *(const uint64_t *)(m->A + (size_t)r * HID);
        for (uint32_t v = 0; v < V; v++) ((float *)m->C)[(size_t)r * V + v] = base_logit(tag, (uint32_t)m->g * V + v);
    }
}
static void run(const Disp *d)
{
    static Cand c[V];
    if (d->kid == K_NORM || d->kid == K_TRUNK_NORM) {       /* tag = row of the all-reduce result */
        int old = d->kid == K_NORM;
        uint32_t rows = d->grid / 256;
        CHECK(U64(d, old ? 0x30 : 0x18) != 0 && U64(d, old ? 0x28 : 0x10) != 0 && U32(d, old ? 0x3C : 0x28) == 0x2B8CBCCC);
        CHECK((!old || U32(d, 0x38) == rows) && rows == (uint32_t)norm_rows && d->block == 256 && d->lds == 32);
        for (uint32_t r = 0; r < rows; r++) *(uint64_t *)(U64(d, 0) + (uint64_t)r * HID) = (U64(d, old ? 0x10 : 8) - (uint64_t)br[d->g]) / 32768 + r;
    } else if (d->kid == K_FINAL_NORM) {
        uint32_t k = U32(d, 0x20), rcp = U32(d, 0x24);
        CHECK(U64(d, 8) == (uint64_t)br[d->g] && U64(d, 0x10) != 0 && U64(d, 0x18) == (uint64_t)g_dsp_final_norm[d->g]);
        CHECK(rcp == (65536 + k - 1) / k && d->block == 256 && d->lds == 32 && U32(d, 0x28) == 0x2B8CBCCC);
        for (uint32_t r = 0; r < d->grid / 256; r++) {
            uint32_t req = r * rcp >> 16;
            *(uint64_t *)(U64(d, 0) + (uint64_t)r * HID) = req * 8 + r - req * k;
        }
    } else if (d->kid == K_MARKOV || d->kid == K_MARKOV_WMMA) {
        const uint32_t *prev = d->kid == K_MARKOV ? (const uint32_t *)U64(d, 0x20) : (const uint32_t *)(d->ka + 0x20);
        CHECK(U64(d, 8) == (uint64_t)g_dsp_markov_w2[d->g] && U64(d, 0x10) == (uint64_t)g_dsp_markov_w1[d->g]);
        CHECK(d->grid == (d->kid == K_MARKOV ? 65536 : 4096 * 32) && d->block == 256 && d->lds == (d->kid == K_MARKOV ? 65536 : 0));
        for (int i = 0; i < 64; i++) CHECK(prev[i] < 4 * V && ((uint32_t)i < U32(d, 0x18) || prev[i] == 0));
        for (uint32_t r = 0; r < U32(d, 0x18); r++) {
            float *y = (float *)(U64(d, 0) + (uint64_t)r * U32(d, 0x1C));
            for (uint32_t v = 0; v < V; v++) y[v] += bias(prev[r], (uint32_t)d->g * V + v);
        }
    } else if (d->kid == K_TOPK) {
        uint32_t R = U32(d, 0x2C);
        CHECK(U32(d, 0x24) == V && U32(d, 0x28) == (uint32_t)d->g * V && U32(d, 0x30) == 64);
        CHECK(d->grid == R * 1024 && d->block == 1024 && d->lds == (have_hist ? 6720 : 1536));
        for (uint32_t r = 0; r < R; r++) {
            const float *x = (const float *)(U64(d, 0) + (uint64_t)r * U32(d, 0x20));
            float T = ((const float *)U64(d, 8))[r], s = T > 1e-4f ? 1 / T : 1;
            for (uint32_t v = 0; v < V; v++) c[v] = (Cand){ x[v] * s, (uint32_t)d->g * V + v };
            qsort(c, V, sizeof *c, by_y);
            double z = 0;
            for (uint32_t v = 0; v < V; v++) z += exp((double)c[v].y - c[0].y);
            memcpy((Cand *)U64(d, 0x10) + r * 64, c, 64 * sizeof *c);
            ((float *)U64(d, 0x18))[2 * r] = c[0].y;
            ((float *)U64(d, 0x18))[2 * r + 1] = (float)z;
        }
    }
}
STUB int64_t kfd_mgpu_sync_all(void)
{
    int a = 0, b = 0;
    while (a < nq || b < ng) {
        if (b >= ng || (a < nq && q[a].seq < gm[b].seq)) run(&q[a++]);
        else run_gemm(&gm[b++]);
    }
    nq = ng = 0;
    return 0;
}

int main(int argc, char **argv)
{
    static const struct { int c, K; } shape[] = { { 1, 6 }, { 3, 6 }, { 6, 6 }, { 2, 7 }, { 3, 1 }, { 9, 2 } };
    int mode = argc > 2 ? atoi(argv[2]) : 0;        /* bit 0 top-K, 1 Markov, 2 LM head rows */
    if (argc < 2) return 2;
    g_kern_dir = argv[1];
    char path[512];
    snprintf(path, sizeof path, "%s/k_cb_lmhead_topk_hist_ergo.bin", argv[1]);
    have_hist = (mode & 1) && !access(path, R_OK);
    snprintf(path, sizeof path, "%s/k_dsp_markov_wmma.bin", argv[1]);
    have_wmma = (mode & 2) && !access(path, R_OK);
    snprintf(path, sizeof path, "%s/k_dsp_final_norm.bin", argv[1]);
    have_norm = (mode & 4) && !access(path, R_OK);
    snprintf(path, sizeof path, "%s/k_dsp_trunk_norm.bin", argv[1]);
    have_trunk = (mode & 8) && !access(path, R_OK);
    for (int g = 0; g < G; g++) {
        br[g] = zmap(512ull * 32768);
        ka_pool[g] = zmap((8 << 20) + 65536);
        for (int i = 0; i < 512; i++) ws[g][i] = br[g];
        g_ergo_output_w[g] = zmap(4096); cb_p2p_a[g] = zmap(4096); g_dsp_fc[g] = zmap(4096);
        g_dsp_hidden_norm[g] = zmap(4096); g_dsp_final_norm[g] = zmap(4096);
        g_dsp_markov_w1[g] = zmap(4096); g_dsp_markov_w2[g] = zmap(4096);
        for (int l = 0; l < 8; l++) for (int i = 0; i < 512; i++) ((void **)layers[g][l])[i] = g_dsp_fc[g];
    }
    g_ergo_embed_host = zmap(262144ull * 8192 * 4);
    ergo_fast_topk = mode & 1; g_dsp_fast_markov = mode >> 1 & 1; g_dsp_lm_rows = mode >> 2 & 1;
    g_dsp_fast_norm = mode >> 3 & 1;
    CHECK(ergo_cb_dspark_init("") == 0);
    for (unsigned t = 0; t < sizeof shape / sizeof *shape; t++) {
        int c = shape[t].c, K = shape[t].K;
        uint32_t cur[MAXR], out[MAXR * 8], want;
        uint64_t slots[MAXR], base[MAXR], seeds[MAXR];
        float temps[MAXR], top_p[MAXR];
        for (int r = 0; r < c; r++) {
            cur[r] = mix(r + 1000 * t) % (4 * V); slots[r] = r + 3; base[r] = 50 + 13 * r;
            seeds[r] = 77 + r; temps[r] = 0; top_p[r] = 1;
        }
        norm_rows = 8 * c;
        memset(ka_at, 0, sizeof ka_at); memset(count, 0, sizeof count); memset(out, 0xFF, sizeof out);
        Args a = { .cur = cur, .slots = slots, .base = base, .out = out, .c = c, .K = K, .temps = temps, .top_p = top_p, .seeds = seeds };
        CHECK(ergo_cb_dspark_step(&a) == 0);
        for (int r = 0; r < c; r++) {
            CHECK(out[r * 8] == cur[r]);
            uint32_t prev = cur[r];
            for (int s = 0; s < K; s++) {           /* greedy: argmax over the four shards */
                float best = -INFINITY; want = 0;
                for (uint32_t id = 0; id < 4 * V; id++) {
                    float y = base_logit(r * 8 + s, id) + bias(prev, id);
                    if (y > best) { best = y; want = id; }
                }
                if (out[r * 8 + 1 + s] != want) { bad++; printf("FAIL c %d K %d request %d step %d: %u expected %u\n", c, K, r, s, out[r * 8 + 1 + s], want); }
                prev = want;
            }
            for (int s = K; s < 7; s++) CHECK(out[r * 8 + 1 + s] >= 4 * V || out[r * 8 + 1 + s] == out[c * 8 - 1] || K == 7);
        }
        CHECK(count[K_TOPK] == G * K && count[have_wmma ? K_MARKOV_WMMA : K_MARKOV] == G * K && count[have_wmma ? K_MARKOV : K_MARKOV_WMMA] == 0);
        CHECK(lm_rows_seen == (have_norm ? K : 8) * c && count[K_FINAL_NORM] == (have_norm ? G : 0));
        CHECK(count[have_trunk ? K_TRUNK_NORM : K_NORM] == G * (have_norm ? 10 : 11) && count[have_trunk ? K_NORM : K_TRUNK_NORM] == 0);
        printf("mode %d: %2d requests, K %d: LM head rows %d\n", mode, c, K, lm_rows_seen);
    }
    printf(bad ? "%d checks FAILED\n" : "PASSED\n", bad);
    return bad != 0;
}
