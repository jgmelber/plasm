// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* pf_gpu_check.c - inputs, dispatch script and float64 checks for the GPU harness (pf_gpu_test).
 *
 *   pf_gpu_check gen <dir>      writes <dir>/in.bin: dispatch script + data region
 *   (pf_gpu_test <dir> runs the script on the GPU and writes <dir>/out.bin = data region after it)
 *   pf_gpu_check verify <dir>   checks out.bin; exit 0 = pass
 *
 * Each prefill kernel runs on the GPU next to Plasm's own decode kernel run token by token on the same
 * inputs (k_delta128, k_conv4_silu, k_ple_conv_add, k_ple_gate, k_gqa_gate_fast, k_gemv_f32), so the
 * check covers "chunk == C sequential steps": the chunk result is compared with float64 and with the
 * decode kernels' GPU result, and its float64 distance must be no worse than about the decode one.
 * Chunks are split unevenly (GDN 37 + 13 tokens, conv 9 + 14, PLE 5 + 8) to cover the state carry and
 * partial 16-token blocks. Every check is repeated on a planted corruption that it must reject.
 * Build: cc -O2 -std=c11 -o pf_gpu_check pf_gpu_check.c -lm
 */
#include "pf_ref.h"

enum { K_GDN = 0, K_CONV, K_PLE_GATE, K_PLE_CONV, K_ATTN, K_ROWDOT, K_PACK,
       K_DELTA128, K_CONV4, K_PLE_CONV_ADD, K_PLE_GATE_DEC, K_GQA_FAST, K_GEMV_F32 };

typedef struct { uint32_t kid, grid, block, lds, mask, pad; uint8_t ka[128]; } disp_t;
typedef struct { uint32_t magic, n_disp; uint64_t data_size; } hdr_t;
_Static_assert(sizeof(disp_t) == 152, "disp_t");

static disp_t disp[4096];
static int nd;
static uint8_t *D;
static size_t dsz, dcap;

static size_t dalloc(size_t n) {
    size_t o = (dsz + 255) & ~(size_t)255;
    if (o + n > dcap) { dcap = (o + n) * 2; D = realloc(D, dcap); if (!D) exit(3); }
    dsz = o + n;
    return o;
}
#define F(o) ((float *)(D + (o)))
static disp_t *dnew(int kid, uint32_t grid, uint32_t block, uint32_t lds) {
    disp_t *d = &disp[nd++];
    memset(d, 0, sizeof(*d));
    d->kid = kid; d->grid = grid; d->block = block; d->lds = lds;
    return d;
}
static void kp(disp_t *d, int off, size_t data_off) { memcpy(d->ka + off, &(uint64_t){data_off}, 8); d->mask |= 1u << (off / 8); }
static void k32(disp_t *d, int off, uint32_t v) { memcpy(d->ka + off, &v, 4); }
static void kf(disp_t *d, int off, float v) { memcpy(d->ka + off, &v, 4); }

/* ---------------------------------------------------------------- layout (fixed by gen, used by verify) */
#define GN 50          /* GDN tokens */
#define GA 37          /* first chunk */
#define GROWS 64       /* rows allocated (chunk reads up to ceil16(n) rows) */
#define CN 23
#define CA 9
#define PN 13
#define PA 5
#define GTN 5
#define AN 9
#define APOS 40
#define RN 7
#define MN 6
typedef struct {
    size_t qkvz, qkv, ba, dt, a, nrm, S0, SA, SB, YA, YB;
    size_t cw, c0, cA, cB, coA, coB, cG, cQ, gscr;
    size_t pgat, pnorm, ph0, phA, phB, phidA, phidB, phid0, pw;
    size_t gkey, gqry, gval, goA, goB;
    size_t aq, ag, akc, avc, aoA, aoB;
    size_t rx, rw, ryA, ryB;
    size_t me, mh, meh;
} lay_t;
static lay_t L;

static void layout_and_fill(int fill) {
    dsz = 0;
    L.qkvz = dalloc(4ul * GROWS * QKVZ_W);
    L.qkv = dalloc(4ul * GROWS * QKV_W);
    L.ba = dalloc(4ul * GROWS * 64);
    L.dt = dalloc(128); L.a = dalloc(128); L.nrm = dalloc(512);
    L.S0 = dalloc(4ul * NHV * DH * DH); L.SA = dalloc(4ul * NHV * DH * DH); L.SB = dalloc(4ul * NHV * DH * DH);
    L.YA = dalloc(5120ul * GN); L.YB = dalloc(5120ul * GN);
    L.cw = dalloc(4ul * 8192 * 4); L.c0 = dalloc(4ul * 3 * 8192); L.cA = dalloc(4ul * 3 * 8192); L.cB = dalloc(4ul * 3 * 8192);
    L.cG = dalloc(4ul * 3 * 8192); L.cQ = dalloc(4ul * 3 * 8192); L.gscr = dalloc(32ul * 16384);
    L.coA = dalloc(32768ul * CN); L.coB = dalloc(32768ul * CN);
    L.pgat = dalloc(32768ul * PN); L.pnorm = dalloc(32768ul * PN);
    L.ph0 = dalloc(4ul * 9 * 8192); L.phA = dalloc(4ul * 9 * 8192); L.phB = dalloc(4ul * 9 * 8192);
    L.phid0 = dalloc(32768ul * PN); L.phidA = dalloc(32768ul * PN); L.phidB = dalloc(32768ul * PN);
    L.pw = dalloc(2ul * 8192 * 4);
    L.gkey = dalloc(32768ul * GTN); L.gqry = dalloc(32768ul * GTN); L.gval = dalloc(8192ul * GTN);
    L.goA = dalloc(32768ul * GTN); L.goB = dalloc(32768ul * GTN);
    L.aq = dalloc(16384ul * AN); L.ag = dalloc(16384ul * AN);
    L.akc = dalloc(2048ul * (APOS + AN)); L.avc = dalloc(2048ul * (APOS + AN));
    L.aoA = dalloc(16384ul * AN); L.aoB = dalloc(16384ul * AN);
    L.rx = dalloc(8192ul * RN); L.rw = dalloc(8192); L.ryA = dalloc(16ul * RN); L.ryB = dalloc(16ul * RN);
    L.me = dalloc(2560ul * MN); L.mh = dalloc(10240ul * MN); L.meh = dalloc(20480ul * MN);
    if (!fill) return;
    memset(D, 0, dsz);
    for (size_t i = 0; i < (size_t)GROWS * QKVZ_W; i++) F(L.qkvz)[i] = nrand(1.0f);
    for (int t = 0; t < GROWS; t++) memcpy(F(L.qkv) + (size_t)t * QKV_W, F(L.qkvz) + (size_t)t * QKVZ_W, 4 * QKV_W);
    for (size_t i = 0; i < (size_t)GROWS * 64; i++) F(L.ba)[i] = nrand(1.0f);
    for (int h = 0; h < 32; h++) { F(L.dt)[h] = (float)(urand() * 2 - 1); F(L.a)[h] = -(float)exp(urand() * 3 - 1); }
    for (int j = 0; j < 128; j++) F(L.nrm)[j] = (float)(0.5 + urand());
    for (size_t i = 0; i < NHV * DH * DH; i++) F(L.S0)[i] = nrand(0.05f);
    memcpy(D + L.SA, D + L.S0, 4ul * NHV * DH * DH); memcpy(D + L.SB, D + L.S0, 4ul * NHV * DH * DH);
    for (int i = 0; i < 8192 * 4; i++) F(L.cw)[i] = nrand(0.5f);
    for (int i = 0; i < 3 * 8192; i++) F(L.c0)[i] = nrand(1.0f);
    memcpy(D + L.cA, D + L.c0, 4 * 3 * 8192); memcpy(D + L.cB, D + L.c0, 4 * 3 * 8192);
    memcpy(D + L.cG, D + L.c0, 4 * 3 * 8192); memcpy(D + L.cQ, D + L.c0, 4 * 3 * 8192);
    for (size_t i = 0; i < 8192ul * PN; i++) { F(L.pgat)[i] = nrand(1); F(L.pnorm)[i] = nrand(1); F(L.phid0)[i] = nrand(1); }
    memcpy(D + L.phidA, D + L.phid0, 32768ul * PN); memcpy(D + L.phidB, D + L.phid0, 32768ul * PN);
    for (int i = 0; i < 9 * 8192; i++) F(L.ph0)[i] = nrand(1);
    memcpy(D + L.phA, D + L.ph0, 4 * 9 * 8192); memcpy(D + L.phB, D + L.ph0, 4 * 9 * 8192);
    for (int i = 0; i < 8192 * 4; i++) { float f = nrand(0.5f); _Float16 h = (_Float16)f; memcpy(D + L.pw + 2 * i, &h, 2); }
    for (size_t i = 0; i < 8192ul * GTN; i++) { F(L.gkey)[i] = nrand(1); F(L.gqry)[i] = nrand(1); }
    for (size_t i = 0; i < 2048ul * GTN; i++) F(L.gval)[i] = nrand(1);
    for (size_t i = 0; i < 4096ul * AN; i++) { F(L.aq)[i] = nrand(1); F(L.ag)[i] = nrand(1); }
    for (size_t i = 0; i < 512ul * (APOS + AN); i++) { F(L.akc)[i] = nrand(1); F(L.avc)[i] = nrand(1); }
    for (size_t i = 0; i < 2048ul * RN; i++) F(L.rx)[i] = nrand(1);
    for (int i = 0; i < 2048; i++) F(L.rw)[i] = nrand(0.05f);
    for (size_t i = 0; i < 2560ul * MN; i++) D[L.me + i] = (uint8_t)(urand() * 256);
    for (size_t i = 0; i < 10240ul * MN; i++) D[L.mh + i] = (uint8_t)(urand() * 256);
}

static void gdn_disp(int kid, size_t out, size_t S, int t0, int n) {
    disp_t *d = kid == K_GDN ? dnew(K_GDN, 32 * 128, 128, 41472) : dnew(K_DELTA128, 32 * 128, 128, 2048);
    kp(d, 0x00, out + 5120ul * t0);
    /* pf_gdn_scan convolves the raw QKVZ rows itself (conv state cG, carried by pf_conv_c mode 1 between
     * chunks); k_delta128 reads the qkv rows pf_conv_c mode 0 made (state cQ) */
    kp(d, 0x08, kid == K_GDN ? L.qkvz + 4ul * QKVZ_W * t0 : L.qkv + 4ul * QKV_W * t0);
    kp(d, 0x10, L.qkvz + 4ul * QKVZ_W * t0 + 32768);
    kp(d, 0x18, L.ba + 256ul * t0);
    kp(d, 0x20, S);
    kp(d, 0x28, L.dt); kp(d, 0x30, L.a); kp(d, 0x38, L.nrm);
    if (kid == K_GDN) { k32(d, 0x40, n); kp(d, 0x48, L.cG); kp(d, 0x50, L.cw); kp(d, 0x58, L.gscr); }
}
static void conv_disp(size_t out, size_t st, int t0, int n, int mode) {
    disp_t *d = dnew(K_CONV, mode ? 2048 : n * 2048, 256, 0);
    kp(d, 0x00, out + 32768ul * t0); kp(d, 0x08, L.qkvz + 4ul * QKVZ_W * t0);
    kp(d, 0x10, st); kp(d, 0x18, L.cw); k32(d, 0x20, n); k32(d, 0x24, mode);
}

static void gen(const char *dir) {
    layout_and_fill(1);
    /* GDN: qkv = conv(qkvz) for the 50 tokens (pf_conv_c mode 0, state cQ: the decode / float64 input);
     * chunk 37 + 13 tokens (state SA, conv state cG + mode 1 after each chunk); decode k_delta128 x 50 (SB) */
    conv_disp(L.qkv, L.cQ, 0, GN, 0);
    gdn_disp(K_GDN, L.YA, L.SA, 0, GA);
    conv_disp(0, L.cG, 0, GA, 1);
    gdn_disp(K_GDN, L.YA, L.SA, GA, GN - GA);
    conv_disp(0, L.cG, GA, GN - GA, 1);
    for (int t = 0; t < GN; t++) gdn_disp(K_DELTA128, L.YB, L.SB, t, 1);
    /* GDN conv: chunk 9 + 14 (mode 0 then 1 each); decode k_conv4_silu x 23 */
    for (int part = 0; part < 2; part++) {
        int t0 = part ? CA : 0, n = part ? CN - CA : CA;
        for (int mode = 0; mode < 2; mode++) {
            disp_t *d = dnew(K_CONV, mode ? 2048 : n * 2048, 256, 0);
            kp(d, 0x00, L.coA + 32768ul * t0); kp(d, 0x08, L.qkvz + 4ul * QKVZ_W * t0);
            kp(d, 0x10, L.cA); kp(d, 0x18, L.cw); k32(d, 0x20, n); k32(d, 0x24, mode);
        }
    }
    for (int t = 0; t < CN; t++) {
        disp_t *d = dnew(K_CONV4, 8192, 256, 0);
        kp(d, 0x00, L.coB + 32768ul * t); kp(d, 0x08, L.qkvz + 4ul * QKVZ_W * t); kp(d, 0x10, L.cB); kp(d, 0x18, L.cw);
    }
    /* PLE conv: chunk 5 + 8; decode k_ple_conv_add x 13 */
    for (int part = 0; part < 2; part++) {
        int t0 = part ? PA : 0, n = part ? PN - PA : PA;
        for (int mode = 0; mode < 2; mode++) {
            disp_t *d = dnew(K_PLE_CONV, mode ? 2048 : n * 2048, 256, 0);
            kp(d, 0x00, L.phidA + 32768ul * t0); kp(d, 0x08, L.pgat + 32768ul * t0); kp(d, 0x10, L.pnorm + 32768ul * t0);
            kp(d, 0x18, L.phA); kp(d, 0x20, L.pw); k32(d, 0x28, n); k32(d, 0x2C, mode);
        }
    }
    for (int t = 0; t < PN; t++) {
        disp_t *d = dnew(K_PLE_CONV_ADD, 8192, 256, 0);
        kp(d, 0x00, L.phidB + 32768ul * t); kp(d, 0x08, L.pgat + 32768ul * t); kp(d, 0x10, L.pnorm + 32768ul * t);
        kp(d, 0x18, L.phB); kp(d, 0x20, L.pw);
    }
    /* PLE gate: one chunk dispatch; decode k_ple_gate per row */
    {
        disp_t *d = dnew(K_PLE_GATE, GTN * 1024, 256, 32);
        kp(d, 0x00, L.goA); kp(d, 0x08, L.gkey); kp(d, 0x10, L.gqry); kp(d, 0x18, L.gval);
        for (int t = 0; t < GTN; t++) {
            d = dnew(K_PLE_GATE_DEC, 4 * 256, 256, 1024);
            kp(d, 0x00, L.goB + 32768ul * t); kp(d, 0x08, L.gkey + 32768ul * t); kp(d, 0x10, L.gqry + 32768ul * t);
            kp(d, 0x18, L.gval + 8192ul * t);
        }
    }
    /* attention: chunk kernel and k_gqa_gate_fast (row-generic) on the same rows */
    {
        disp_t *d = dnew(K_ATTN, AN * 64, 32, 0);
        kp(d, 0x00, L.aoA); kp(d, 0x08, L.aq); kp(d, 0x10, L.akc); kp(d, 0x18, L.avc); kp(d, 0x20, L.ag);
        k32(d, 0x28, APOS); kf(d, 0x2C, 0.0625f);
        d = dnew(K_GQA_FAST, AN * 16 * 32, 32, 0);
        kp(d, 0x00, L.aoB); kp(d, 0x08, L.aq); kp(d, 0x10, L.akc); kp(d, 0x18, L.avc); kp(d, 0x20, L.ag);
        k32(d, 0x28, APOS + 1); kf(d, 0x2C, 0.0625f);
    }
    /* rowdot vs k_gemv_f32 (M = 1) per row */
    {
        disp_t *d = dnew(K_ROWDOT, RN * 32, 32, 0);
        kp(d, 0x00, L.ryA); kp(d, 0x08, L.rw); kp(d, 0x10, L.rx);
        for (int t = 0; t < RN; t++) {
            d = dnew(K_GEMV_F32, 32, 32, 0);
            kp(d, 0x00, L.ryB + 16ul * t); kp(d, 0x08, L.rw); kp(d, 0x10, L.rx + 8192ul * t);
            k32(d, 0x18, 1); k32(d, 0x1C, 2048);
        }
    }
    /* MTP pack */
    {
        disp_t *d = dnew(K_PACK, MN * 1024, 256, 0);
        kp(d, 0x00, L.meh); kp(d, 0x08, L.me); kp(d, 0x10, L.mh);
    }
    char p[1024];
    snprintf(p, sizeof p, "%s/in.bin", dir);
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(2); }
    hdr_t h = {0x31544650, (uint32_t)nd, dsz};
    fwrite(&h, sizeof h, 1, f);
    fwrite(disp, sizeof(disp_t), nd, f);
    fwrite(D, 1, dsz, f);
    fclose(f);
    printf("wrote %s: %d dispatches, %zu data bytes\n", p, nd, dsz);
}

/* ---------------------------------------------------------------- verify */
static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } \
                              else { printf("ok:   "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static long words_differ(size_t a, size_t b, size_t bytes) {
    long n = 0;
    for (size_t i = 0; i < bytes / 4; i++) n += ((uint32_t *)(D + a))[i] != ((uint32_t *)(D + b))[i];
    return n;
}
static err_t cmp_f32(size_t got, const double *ref, size_t n) {
    err_t e; err_init(&e);
    for (size_t i = 0; i < n; i++) err_add(&e, F(got)[i], ref[i]);
    return e;
}
/* Q8_1 rows (n tokens x 128 blocks) vs float64 y: number of bad blocks; e = dequant error */
static long q8_rows_check(const uint8_t *q, const double *y, int n, err_t *e) {
    long bad = 0;
    err_init(e);
    for (int t = 0; t < n; t++)
        for (int b = 0; b < 128; b++)
            bad += q8_1_check((const q8_1_t *)(q + 5120ul * t + 40 * b), y + 4096ul * t + 32 * b, 1e-4, e) != 0;
    return bad;
}

static void verify(const char *dir) {
    char p[1024];
    snprintf(p, sizeof p, "%s/in.bin", dir);
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    hdr_t h;
    if (fread(&h, sizeof h, 1, f) != 1) exit(2);
    fclose(f);
    layout_and_fill(0);
    if (h.data_size != dsz) { printf("layout mismatch %zu vs %llu\n", dsz, (unsigned long long)h.data_size); exit(2); }
    /* inputs: regenerate (same seed) rather than trusting the GPU copy */
    uint8_t *IN;
    layout_and_fill(1);
    IN = malloc(dsz); memcpy(IN, D, dsz);
    snprintf(p, sizeof p, "%s/out.bin", dir);
    f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    if (fread(D, 1, dsz, f) != dsz) { printf("short out.bin\n"); exit(2); }
    fclose(f);
#define INF(o) ((float *)(IN + (o)))

    /* ---- GDN */
    {
        /* q/k/v = the conv the GPU script ran first (pf_conv_c mode 0, checked against float64 below) */
        gdn_in_t in = {GN, F(L.qkv), INF(L.qkvz) + 8192, QKVZ_W, INF(L.ba), INF(L.dt), INF(L.a), INF(L.nrm)};
        size_t ns = NHV * DH * DH;
        double *S = malloc(8 * ns), *y = malloc(8 * 4096ul * GN);
        for (size_t i = 0; i < ns; i++) S[i] = INF(L.S0)[i];
        gdn_ref64(&in, S, y, 0);
        err_t eA, eB, sA, sB;
        long badA = q8_rows_check(D + L.YA, y, GN, &eA), badB = q8_rows_check(D + L.YB, y, GN, &eB);
        sA = cmp_f32(L.SA, S, ns); sB = cmp_f32(L.SB, S, ns);
        long qdiff = 0;
        for (size_t i = 0; i < 5120ul * GN; i++) qdiff += D[L.YA + i] != D[L.YB + i];
        printf("GDN: chunk vs f64: %ld bad Q8_1 blocks, dequant rel %.3g; state rel %.3g (l2 %.3g)\n", badA, err_rel(&eA), err_rel(&sA), err_l2(&sA));
        printf("GDN: decode k_delta128 x %d vs f64: %ld bad blocks, dequant rel %.3g; state rel %.3g (l2 %.3g); chunk vs decode: %ld output bytes differ, state words differ %ld\n",
               GN, badB, err_rel(&eB), err_rel(&sB), err_l2(&sB), qdiff, words_differ(L.SA, L.SB, 4 * ns));
        CHECK(badB == 0, "GDN decode reference (k_delta128 on GPU) passes the Q8_1 bound");
        CHECK(badA == 0, "GDN chunk (37 + 13 tokens) output within the Q8_1 bound of float64");
        CHECK(err_rel(&sA) <= 2 * err_rel(&sB) + 1e-6, "GDN chunk final state no farther from float64 than 2x decode (%.3g vs %.3g)", err_rel(&sA), err_rel(&sB));
        CHECK(err_l2(&sA) <= 2 * err_l2(&sB) + 1e-7, "GDN chunk final state l2 no worse than 2x decode (%.3g vs %.3g)", err_l2(&sA), err_l2(&sB));
        /* planted: second chunk's output from the wrong state (swap token 40 with token 10) */
        uint8_t *Q = malloc(5120ul * GN);
        memcpy(Q, D + L.YA, 5120ul * GN);
        memcpy(Q + 5120ul * 40, D + L.YA + 5120ul * 10, 5120);
        err_t ep;
        CHECK(q8_rows_check(Q, y, GN, &ep) > 0, "GDN planted 'token 40 output replaced' caught");
        /* planted: reference with hk = hv >> 1 must reject the GPU output */
        for (size_t i = 0; i < ns; i++) S[i] = INF(L.S0)[i];
        gdn_ref64(&in, S, y, 1);
        CHECK(q8_rows_check(D + L.YA, y, GN, &ep) > 0, "GDN planted 'reference with hk = hv >> 1' rejects the output");
        free(S); free(y); free(Q);
    }
    /* ---- GDN conv */
    {
        double *st = malloc(8 * 3 * 8192), *out = malloc(8 * 8192ul * CN);
        for (int i = 0; i < 3 * 8192; i++) st[i] = INF(L.c0)[i];
        conv_ref64(CN, INF(L.qkvz), QKVZ_W, st, INF(L.cw), out, 0);
        err_t e, es;
        err_init(&e);
        for (int t = 0; t < CN; t++) for (int c = 0; c < 8192; c++) err_add(&e, F(L.coA)[8192ul * t + c], out[8192ul * t + c]);
        es = cmp_f32(L.cA, st, 3 * 8192);
        long dout = 0;
        for (int t = 0; t < CN; t++) dout += words_differ(L.coA + 32768ul * t, L.coB + 32768ul * t, 32768);
        printf("conv: chunk vs f64 rel %.3g; state max abs %.3g; chunk vs k_conv4_silu x %d: %ld output words differ, state words differ %ld\n",
               err_rel(&e), es.max_abs, CN, dout, words_differ(L.cA, L.cB, 4 * 3 * 8192));
        CHECK(err_rel(&e) < 1e-5 && es.max_abs == 0, "conv chunk (9 + 14) matches float64 and carries the state exactly");
        CHECK(words_differ(L.cA, L.cB, 4 * 3 * 8192) == 0, "conv state after the chunks equals the decode kernel's");
        F(L.coA)[8192 * 12 + 77] += 0.01f;
        err_init(&e);
        for (int t = 0; t < CN; t++) for (int c = 0; c < 8192; c++) err_add(&e, F(L.coA)[8192ul * t + c], out[8192ul * t + c]);
        CHECK(err_rel(&e) >= 1e-5, "conv planted '+0.01 in one output' caught (rel %.3g)", err_rel(&e));
        free(st); free(out);
    }
    /* ---- PLE conv */
    {
        size_t R = 8192ul * PN;
        double *hid = malloc(8 * R), *hist = malloc(8 * 9 * 8192);
        for (size_t i = 0; i < R; i++) hid[i] = INF(L.phid0)[i];
        for (int i = 0; i < 9 * 8192; i++) hist[i] = INF(L.ph0)[i];
        ple_conv_ref64(PN, hid, INF(L.pgat), INF(L.pnorm), hist, (const uint16_t *)(IN + L.pw), 0);
        err_t e = cmp_f32(L.phidA, hid, R), eh = cmp_f32(L.phA, hist, 9 * 8192);
        printf("PLE conv: chunk vs f64 rel %.3g; hist max abs %.3g; chunk vs k_ple_conv_add x %d: %ld words differ, hist %ld\n",
               err_rel(&e), eh.max_abs, PN, words_differ(L.phidA, L.phidB, 4 * R), words_differ(L.phA, L.phB, 4 * 9 * 8192));
        CHECK(err_rel(&e) < 1e-5 && eh.max_abs == 0, "PLE conv chunk (5 + 8) matches float64 and carries the history exactly");
        CHECK(words_differ(L.phA, L.phB, 4 * 9 * 8192) == 0, "PLE history after the chunks equals the decode kernel's");
        ple_conv_ref64(PN, hid, INF(L.pgat), INF(L.pnorm), hist, (const uint16_t *)(IN + L.pw), 0);  /* applied twice = planted */
        e = cmp_f32(L.phidA, hid, R);
        CHECK(err_rel(&e) > 1e-3, "PLE conv planted 'residual added twice' caught (rel %.3g)", err_rel(&e));
        free(hid); free(hist);
    }
    /* ---- PLE gate */
    {
        size_t R = 8192ul * GTN;
        double *g = malloc(8 * R);
        ple_gate_ref64(GTN, INF(L.gkey), INF(L.gqry), INF(L.gval), g, 0);
        err_t eA = cmp_f32(L.goA, g, R), eB = cmp_f32(L.goB, g, R);
        printf("PLE gate: chunk vs f64 rel %.3g, decode k_ple_gate vs f64 rel %.3g, %ld words differ\n", err_rel(&eA), err_rel(&eB), words_differ(L.goA, L.goB, 4 * R));
        CHECK(err_rel(&eA) < 1e-4 && err_rel(&eA) <= 2 * err_rel(&eB) + 1e-6, "PLE gate chunk within 1e-4 of float64, no worse than 2x decode");
        ple_gate_ref64(GTN, INF(L.gkey), INF(L.gqry), INF(L.gval), g, 1);
        eA = cmp_f32(L.goA, g, R);
        CHECK(err_rel(&eA) > 1e-2, "PLE gate planted 'reference with row-0 value' rejects the output");
        free(g);
    }
    /* ---- attention */
    {
        size_t R = 4096ul * AN;
        double *o = malloc(8 * R);
        attn_ref64(AN, APOS, INF(L.aq), INF(L.akc), INF(L.avc), INF(L.ag), 0.0625, o, 0);
        err_t eA = cmp_f32(L.aoA, o, R), eB = cmp_f32(L.aoB, o, R);
        printf("attention: chunk vs f64 rel %.3g; k_gqa_gate_fast vs f64 rel %.3g; %ld words differ\n", err_rel(&eA), err_rel(&eB), words_differ(L.aoA, L.aoB, 4 * R));
        CHECK(err_rel(&eA) < 1e-4 && err_rel(&eA) <= 2 * err_rel(&eB) + 1e-6, "dense chunk attention within 1e-4 of float64, no worse than 2x decode");
        attn_ref64(AN, APOS, INF(L.aq), INF(L.akc), INF(L.avc), INF(L.ag), 0.0625, o, 1);
        eA = cmp_f32(L.aoA, o, R);
        CHECK(err_rel(&eA) > 1e-2, "attention planted 'non-causal reference' rejects the output");
        free(o);
    }
    /* ---- rowdot */
    {
        double y[RN];
        err_t eA, eB; err_init(&eA); err_init(&eB);
        for (int t = 0; t < RN; t++) {
            double s = 0;
            for (int k = 0; k < 2048; k++) s += (double)INF(L.rx)[2048 * t + k] * INF(L.rw)[k];
            y[t] = s;
            err_add(&eA, F(L.ryA)[4 * t], s); err_add(&eB, F(L.ryB)[4 * t], s);
        }
        printf("rowdot: vs f64 rel %.3g; k_gemv_f32 vs f64 rel %.3g\n", err_rel(&eA), err_rel(&eB));
        CHECK(err_rel(&eA) < 1e-5, "rowdot within 1e-5 of float64");
        err_init(&eA);
        for (int t = 0; t < RN; t++) err_add(&eA, F(L.ryA)[4 * ((t + 1) % RN)], y[t]);
        CHECK(err_rel(&eA) > 1e-3, "rowdot planted 'rows rotated' caught");
    }
    /* ---- MTP pack (exact bytes) */
    {
        long bad = 0;
        for (int t = 0; t < MN; t++)
            for (int c = 0; c < 4; c++) {
                bad += memcmp(D + L.meh + 20480ul * t + 5120ul * c, IN + L.me + 2560ul * t, 2560) != 0;
                bad += memcmp(D + L.meh + 20480ul * t + 5120ul * c + 2560, IN + L.mh + 10240ul * t + 2560ul * c, 2560) != 0;
            }
        CHECK(bad == 0, "MTP pack: %d rows exact (%ld bad)", MN * 4, bad);
        D[L.meh + 20480 * 3 + 5120 * 2 + 100] ^= 1;
        bad = memcmp(D + L.meh + 20480 * 3 + 5120 * 2, IN + L.me + 2560 * 3, 2560) != 0;
        CHECK(bad == 1, "MTP pack planted 'one flipped bit' caught");
    }
    printf(fails ? "PF GPU CHECK FAILED (%d)\n" : "PF GPU CHECK PASS\n", fails);
    exit(fails != 0);
}

/* ---------------------------------------------------------------- emul: CPU stand-in for pf_gpu_test
 * Fills out.bin from in.bin with the float32 order models (chunk order for the prefill kernels, decode
 * order for Plasm's kernels). Checks the checker and the layout on a machine without a GPU; it says
 * nothing about the GPU code. */
static void emul(const char *dir) {
    layout_and_fill(1);
    /* GDN: qkv = conv(qkvz) from state c0 (pf_conv_c's float32 order), as the GPU script does */
    for (int ch = 0; ch < 8192; ch++) {
        float w0 = F(L.cw)[4 * ch], w1 = F(L.cw)[4 * ch + 1], w2 = F(L.cw)[4 * ch + 2], w3 = F(L.cw)[4 * ch + 3];
        float s0 = F(L.c0)[ch], s1 = F(L.c0)[8192 + ch], s2 = F(L.c0)[16384 + ch];
        for (int t = 0; t < GN; t++) {
            float x = F(L.qkvz)[(size_t)t * QKVZ_W + ch];
            float yy = fmaf(w3, x, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
            F(L.qkv)[(size_t)t * QKV_W + ch] = yy * (1.0f / (1.0f + exp2f(yy * -1.442695041f)));
            s0 = s1; s1 = s2; s2 = x;
        }
    }
    gdn_in_t a = {GA, F(L.qkv), F(L.qkvz) + 8192, QKVZ_W, F(L.ba), F(L.dt), F(L.a), F(L.nrm)};
    gdn_in_t b = a;
    b.n = GN - GA; b.qkv += (size_t)GA * QKV_W; b.z += (size_t)GA * QKVZ_W; b.ba += GA * 64;
    float *y = malloc(4 * 4096ul * GN);
    gdn_model32(&a, F(L.SA), y, 1);
    gdn_model32(&b, F(L.SA), y + 4096ul * GA, 1);
    for (int t = 0; t < GN; t++) for (int k = 0; k < 128; k++) q8_1_quant(y + 4096ul * t + 32 * k, (q8_1_t *)(D + L.YA + 5120ul * t + 40 * k));
    gdn_in_t c = a; c.n = GN;
    gdn_model32(&c, F(L.SB), y, 0);
    for (int t = 0; t < GN; t++) for (int k = 0; k < 128; k++) q8_1_quant(y + 4096ul * t + 32 * k, (q8_1_t *)(D + L.YB + 5120ul * t + 40 * k));
    free(y);
    /* conv: same float32 order for chunk and decode */
    for (int which = 0; which < 2; which++) {
        float *st = F(which ? L.cB : L.cA), *out = F(which ? L.coB : L.coA);
        for (int ch = 0; ch < 8192; ch++) {
            float w0 = F(L.cw)[4 * ch], w1 = F(L.cw)[4 * ch + 1], w2 = F(L.cw)[4 * ch + 2], w3 = F(L.cw)[4 * ch + 3];
            for (int t = 0; t < CN; t++) {
                float x = F(L.qkvz)[(size_t)t * QKVZ_W + ch];
                float yy = fmaf(w3, x, fmaf(w2, st[16384 + ch], fmaf(w1, st[8192 + ch], w0 * st[ch])));
                out[8192ul * t + ch] = yy * (1.0f / (1.0f + exp2f(yy * -1.442695041f)));
                st[ch] = st[8192 + ch]; st[8192 + ch] = st[16384 + ch]; st[16384 + ch] = x;
            }
        }
    }
    /* PLE conv */
    for (int which = 0; which < 2; which++) {
        float *h = F(which ? L.phB : L.phA), *hid = F(which ? L.phidB : L.phidA);
        for (int ch = 0; ch < 8192; ch++) {
            float w[4];
            for (int k = 0; k < 4; k++) { _Float16 v; memcpy(&v, D + L.pw + 2 * (4 * ch + k), 2); w[k] = (float)v; }
            for (int t = 0; t < PN; t++) {
                float x = F(L.pnorm)[8192ul * t + ch];
                float yy = fmaf(w[3], x, fmaf(w[2], h[6 * 8192 + ch], fmaf(w[1], h[3 * 8192 + ch], w[0] * h[ch])));
                yy = yy * (1.0f / (1.0f + exp2f(yy * -1.442695041f)));
                hid[8192ul * t + ch] = (hid[8192ul * t + ch] + F(L.pgat)[8192ul * t + ch]) + yy;
                for (int k = 0; k < 8; k++) h[k * 8192 + ch] = h[(k + 1) * 8192 + ch];
                h[8 * 8192 + ch] = x;
            }
        }
    }
    /* PLE gate, attention, rowdot: float32 model to both outputs */
    for (int t = 0; t < GTN; t++)
        for (int cc = 0; cc < 4; cc++) {
            float sdot = 0;
            for (int i = 0; i < 2048; i++) sdot = fmaf(F(L.gkey)[8192ul * t + 2048 * cc + i], F(L.gqry)[8192ul * t + 2048 * cc + i], sdot);
            sdot *= 0.0220970869f;
            float mag = fmaxf(fabsf(sdot), 1e-6f); mag = mag * (1.0f / sqrtf(mag));
            float g = sdot == 0 ? 0.5f : 1.0f / (1.0f + exp2f((sdot < 0 ? -mag : mag) * -1.442695041f));
            for (int i = 0; i < 2048; i++) F(L.goA)[8192ul * t + 2048 * cc + i] = F(L.goB)[8192ul * t + 2048 * cc + i] = F(L.gval)[2048ul * t + i] * g;
        }
    for (int t = 0; t < AN; t++)
        for (int hh = 0; hh < 16; hh++) {
            int kvh = hh >> 3;
            float m = -6.338253e29f, l = 0, o[256] = {0};
            for (int p = 0; p <= APOS + t; p++) {
                float sc = 0;
                for (int d = 0; d < 256; d++) sc = fmaf(F(L.aq)[4096ul * t + 256 * hh + d], F(L.akc)[512ul * p + 256 * kvh + d], sc);
                sc *= 0.0625f;
                float nm = fmaxf(m, sc), al = exp2f((m - nm) * 1.442695041f), pe = exp2f((sc - nm) * 1.442695041f);
                l = l * al + pe; m = nm;
                for (int d = 0; d < 256; d++) o[d] = fmaf(pe, F(L.avc)[512ul * p + 256 * kvh + d], o[d] * al);
            }
            for (int d = 0; d < 256; d++) {
                float gg = F(L.ag)[4096ul * t + 256 * hh + d];
                F(L.aoA)[4096ul * t + 256 * hh + d] = F(L.aoB)[4096ul * t + 256 * hh + d] =
                    o[d] * (1.0f / l) * (1.0f / (1.0f + exp2f(gg * -1.442695041f)));
            }
        }
    for (int t = 0; t < RN; t++) {
        float sacc = 0;
        for (int k = 0; k < 2048; k++) sacc = fmaf(F(L.rx)[2048 * t + k], F(L.rw)[k], sacc);
        F(L.ryA)[4 * t] = F(L.ryB)[4 * t] = sacc;
    }
    for (int t = 0; t < MN; t++)
        for (int cc = 0; cc < 4; cc++) {
            memcpy(D + L.meh + 20480ul * t + 5120ul * cc, D + L.me + 2560ul * t, 2560);
            memcpy(D + L.meh + 20480ul * t + 5120ul * cc + 2560, D + L.mh + 10240ul * t + 2560ul * cc, 2560);
        }
    char p[1024];
    snprintf(p, sizeof p, "%s/out.bin", dir);
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(2); }
    fwrite(D, 1, dsz, f);
    fclose(f);
    printf("emul wrote %s\n", p);
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s gen|verify|emul <dir>\n", argv[0]); return 2; }
    if (!strcmp(argv[1], "gen")) gen(argv[2]);
    else if (!strcmp(argv[1], "verify")) verify(argv[2]);
    else if (!strcmp(argv[1], "emul")) emul(argv[2]);
    else return 2;
    return 0;
}
