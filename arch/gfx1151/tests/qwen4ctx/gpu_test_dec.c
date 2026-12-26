// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* gpu_test_dec.c - GPU test of the native decode small kernels (arch/gfx1151/engines/qwen4ctx/dec_*.s) against
 * the translated Plasm kernels they replace (Halo only; checker: check_dec.py).
 * Usage: gpu_test_dec <dec blob dir> <translated blob dir> <dump out> <case> <n> <mode>
 *   case router:    k_dec_router_dedup vs k_moe_router (+ k_moe_dedup_b6 when n_tok > 1); n = tokens, mode below
 *   case comb_norm: k_dec_hc_comb_norm vs k_hc_comb_norm; n = tokens B, mode 1 = with gated shared expert
 *   case hc_norm:   k_dec_hc_norm vs k_hc_norm (dim 2048); n = groups G, mode 1 = with the Q8_1 output
 *   case pre_mix:   k_dec_hc_pre_mix vs k_hc_pre_mix; n = tokens B
 *   case scale_silu: k_dec_scale_silu vs k_scale_silu; n = tokens B
 *   case quant:     k_dec_quant_q8_1 vs k_quant_q8_1; K = n * 1024
 *   case swiglu:    k_dec_swiglu vs k_swiglu; N = n * 512, mode 1 = Q8_1 output (else f32)
 * Both kernels run on the same seeded inputs; outputs start as the same 0xA5 sentinel bytes. The dump holds the
 * inputs and both outputs: check_dec.py requires the native outputs to EQUAL the translated ones bit for bit and
 * checks both against a float64 / exact reference.
 * Activations of the other cases are uniform random with about 1 value in 64 scaled by 8 (outliers).
 * mode (router): 0 random logits N(0, 2^2)-like, 1 ties (logits from 6 values), 2 overlap (all tokens nearly the
 * same logits: heavy dedup), 3 wide (logits +-30). */
#include "qsa_gpu.h"

#define SENT 0xA5

static void fill_logits(float *lg, uint32_t n_tok, uint32_t mode) {
    float base[256];
    for (uint32_t e = 0; e < 256; e++) base[e] = rng_f(-4.f, 4.f);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t e = 0; e < 256; e++) {
            float v;
            switch (mode) {
            case 1: v = (float)(int)(rng_u64() % 6) * 0.75f - 1.5f; break;
            case 2: v = base[e] + rng_f(-0.05f, 0.05f); break;
            case 3: v = rng_f(-30.f, 30.f); break;
            default: v = rng_f(-2.f, 2.f) + rng_f(-2.f, 2.f); break;
            }
            lg[t * 256 + e] = v;
        }
}

static int run_router(const char *ddir, const char *odir, const char *dump, uint32_t n_tok, uint32_t mode) {
    char path[1024];
    snprintf(path, sizeof path, "%s/k_dec_router_dedup.bin", ddir);
    uint64_t k_new = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_moe_router.bin", odir);
    uint64_t k_rt = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_moe_dedup_b6.bin", odir);
    uint64_t k_dd = gpu_blob(path);
    float *lg = gpu_buf(4 * 256 * 4);
    /* [0] translated, [1] native: ids, w (256 B each: the dedup reads 64 ids), uniq ids/mask/slots (48 x u32) */
    uint32_t *ids[2], *uid[2], *umk[2], *usl[2];
    float *w[2];
    for (int i = 0; i < 2; i++) {
        ids[i] = gpu_buf(256); w[i] = gpu_buf(256);
        uid[i] = gpu_buf(256); umk[i] = gpu_buf(256); usl[i] = gpu_buf(256);
        memset(ids[i], SENT, 256); memset(w[i], SENT, 256);
        memset(uid[i], SENT, 256); memset(umk[i], SENT, 256); memset(usl[i], SENT, 256);
    }
    uint32_t *ka = gpu_kernarg();
    fill_logits(lg, n_tok, mode);
    uint32_t dedup = n_tok > 1;
    /* translated: k_moe_router {ids, w, logits}, n_tok WGs of 256; k_moe_dedup_b6 {ids, uid, umask, uslots, n} */
    uint64_t *a = (uint64_t *)ka;
    a[0] = (uint64_t)ids[0]; a[1] = (uint64_t)w[0]; a[2] = (uint64_t)lg;
    gpu_run(k_rt, ka, n_tok * 256, 256, 3072);
    if (dedup) {
        uint32_t *kb = ka + 64;
        uint64_t *b = (uint64_t *)kb;
        b[0] = (uint64_t)ids[0]; b[1] = (uint64_t)uid[0]; b[2] = (uint64_t)umk[0]; b[3] = (uint64_t)usl[0];
        kb[8] = n_tok * 8;
        gpu_run(k_dd, kb, 32, 32, 1024);
    }
    /* native: one WG of n_tok waves */
    uint32_t *kc = ka + 128;
    uint64_t *c = (uint64_t *)kc;
    c[0] = (uint64_t)ids[1]; c[1] = (uint64_t)w[1]; c[2] = (uint64_t)lg;
    c[3] = dedup ? (uint64_t)uid[1] : 0; c[4] = (uint64_t)umk[1]; c[5] = (uint64_t)usl[1]; kc[12] = n_tok;
    gpu_run(k_new, kc, n_tok * 32, n_tok * 32, 0);

    uint32_t prm[4] = {n_tok, mode, dedup, 0};
    FILE *f = dump_open(dump);
    dump_sec(f, "params", prm, sizeof prm);
    dump_sec(f, "logits", lg, n_tok * 256 * 4);
    const char *nm[2] = {"t_", "n_"};
    for (int i = 0; i < 2; i++) {
        char s[32];
        snprintf(s, sizeof s, "%sids", nm[i]); dump_sec(f, s, ids[i], 256);
        snprintf(s, sizeof s, "%sw", nm[i]); dump_sec(f, s, w[i], 256);
        snprintf(s, sizeof s, "%suid", nm[i]); dump_sec(f, s, uid[i], 256);
        snprintf(s, sizeof s, "%sumask", nm[i]); dump_sec(f, s, umk[i], 256);
        snprintf(s, sizeof s, "%suslot", nm[i]); dump_sec(f, s, usl[i], 256);
    }
    fclose(f);
    return 0;
}

/* ---- elementwise / norm kernels: run translated (t) and native (n) on copies of the same inputs ---- */
typedef struct { const char *name; uint32_t bytes; int out; void *t, *n; } Buf;

static void fill_act(float *p, uint32_t n, float scale) {
    for (uint32_t i = 0; i < n; i++) p[i] = rng_f(-scale, scale) * ((rng_u64() & 63) == 0 ? 8.f : 1.f);
}

/* each Buf: input (t == n, one buffer) or output/in-place (two copies, same initial bytes) */
static void bufs_alloc(Buf *b, int nb) {
    for (int i = 0; i < nb; i++) {
        b[i].t = gpu_buf(b[i].bytes);
        b[i].n = b[i].out ? gpu_buf(b[i].bytes) : b[i].t;
    }
}
static void bufs_sync(Buf *b, int nb) {     /* outputs: copy t's initial bytes to n */
    for (int i = 0; i < nb; i++) if (b[i].out) memcpy(b[i].n, b[i].t, b[i].bytes);
}
static void bufs_dump(FILE *f, Buf *b, int nb) {
    char s[64];
    for (int i = 0; i < nb; i++) {
        if (b[i].out) {
            snprintf(s, sizeof s, "t_%s", b[i].name); dump_sec(f, s, b[i].t, b[i].bytes);
            snprintf(s, sizeof s, "n_%s", b[i].name); dump_sec(f, s, b[i].n, b[i].bytes);
        } else dump_sec(f, b[i].name, b[i].t, b[i].bytes);
    }
}
#define P(i, w) ((uint64_t)(w ? b[i].n : b[i].t))

static void blobs(const char *ddir, const char *odir, const char *nn, const char *on, uint64_t *kn, uint64_t *ko) {
    char path[1024];
    snprintf(path, sizeof path, "%s/k_dec_%s.bin", ddir, nn);
    *kn = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_%s.bin", odir, on);
    *ko = gpu_blob(path);
}

static int run_elem(const char *ddir, const char *odir, const char *dump, const char *cs, uint32_t n, uint32_t mode) {
    uint64_t kn, ko;
    Buf b[8];
    int nb = 0;
    uint32_t grid = 0, lds = 0;
    uint32_t *ka = gpu_kernarg();
    memset(b, 0, sizeof b);
    if (!strcmp(cs, "comb_norm")) {
        blobs(ddir, odir, "hc_comb_norm", "hc_comb_norm", &kn, &ko);
        b[0] = (Buf){"res", n * 8192 * 4, 1, 0, 0}; b[1] = (Buf){"blk", n * 2048 * 4, 0, 0, 0};
        b[2] = (Buf){"inj", n * 512 * 4, 0, 0, 0}; b[3] = (Buf){"sh", n * 2048 * 4, 0, 0, 0};
        b[4] = (Buf){"gate", n * 4 * 4, 0, 0, 0}; b[5] = (Buf){"w", 8192 * 4, 0, 0, 0};
        b[6] = (Buf){"xn", n * 8192 * 4, 1, 0, 0}; b[7] = (Buf){"q8", n * 4 * 2560, 1, 0, 0};
        nb = 8; bufs_alloc(b, nb);
        fill_act(b[0].t, n * 8192, 3.f); fill_act(b[1].t, n * 2048, 0.5f); fill_act(b[2].t, n * 512, 4.f);
        fill_act(b[3].t, n * 2048, 0.5f); fill_act(b[4].t, n * 4, 3.f);
        for (uint32_t i = 0; i < 8192; i++) ((float *)b[5].t)[i] = rng_f(0.2f, 2.f);
        memset(b[6].t, SENT, b[6].bytes); memset(b[7].t, SENT, b[7].bytes);
        grid = n * 4 * 256; lds = 1024;
    } else if (!strcmp(cs, "hc_norm")) {
        blobs(ddir, odir, "hc_norm", "hc_norm", &kn, &ko);
        b[0] = (Buf){"out", n * 2048 * 4, 1, 0, 0}; b[1] = (Buf){"x", n * 2048 * 4, 0, 0, 0};
        b[2] = (Buf){"w", 8192 * 4, 0, 0, 0}; b[3] = (Buf){"q8", n * 2560, 1, 0, 0};
        nb = 4; bufs_alloc(b, nb);
        fill_act(b[1].t, n * 2048, 2.f);
        for (uint32_t i = 0; i < 8192; i++) ((float *)b[2].t)[i] = rng_f(0.2f, 2.f);
        memset(b[0].t, SENT, b[0].bytes); memset(b[3].t, SENT, b[3].bytes);
        grid = n * 256; lds = 1024;
    } else if (!strcmp(cs, "pre_mix")) {
        blobs(ddir, odir, "hc_pre_mix", "hc_pre_mix", &kn, &ko);
        b[0] = (Buf){"cur", n * 2048 * 4, 1, 0, 0}; b[1] = (Buf){"xn", n * 8192 * 4, 0, 0, 0};
        b[2] = (Buf){"gate", n * 8192 * 4, 0, 0, 0}; b[3] = (Buf){"q8", n * 2560, 1, 0, 0};
        nb = 4; bufs_alloc(b, nb);
        fill_act(b[1].t, n * 8192, 2.f); fill_act(b[2].t, n * 8192, 6.f);
        memset(b[0].t, SENT, b[0].bytes); memset(b[3].t, SENT, b[3].bytes);
        grid = n * 2048;
    } else if (!strcmp(cs, "scale_silu")) {
        blobs(ddir, odir, "scale_silu", "scale_silu", &kn, &ko);
        b[0] = (Buf){"q8", n * 320, 1, 0, 0}; b[1] = (Buf){"x", n * 512 * 4, 0, 0, 0};
        nb = 2; bufs_alloc(b, nb);
        fill_act(b[1].t, n * 512, 12.f);
        memset(b[0].t, SENT, b[0].bytes);
        grid = n * 256;
    } else if (!strcmp(cs, "quant")) {
        blobs(ddir, odir, "quant_q8_1", "quant_q8_1", &kn, &ko);
        b[0] = (Buf){"q8", n * 32 * 40, 1, 0, 0}; b[1] = (Buf){"x", n * 1024 * 4, 0, 0, 0};
        nb = 2; bufs_alloc(b, nb);
        fill_act(b[1].t, n * 1024, 3.f);
        for (uint32_t i = 0; i < 32; i++) ((float *)b[1].t)[i] = 0.f;   /* an all-zero block: d = 0, inv_d = 0 */
        memset(b[0].t, SENT, b[0].bytes);
        grid = n * 1024;
    } else if (!strcmp(cs, "swiglu")) {
        blobs(ddir, odir, "swiglu", "swiglu", &kn, &ko);
        b[0] = (Buf){"out", n * 512 * 4, 1, 0, 0}; b[1] = (Buf){"g", n * 512 * 4, 0, 0, 0};
        b[2] = (Buf){"u", n * 512 * 4, 0, 0, 0}; b[3] = (Buf){"q8", n * 16 * 40, 1, 0, 0};
        nb = 4; bufs_alloc(b, nb);
        fill_act(b[1].t, n * 512, 6.f); fill_act(b[2].t, n * 512, 2.f);
        memset(b[0].t, SENT, b[0].bytes); memset(b[3].t, SENT, b[3].bytes);
        grid = (n * 512 + 255) / 256 * 256;
    } else die("unknown case");
    bufs_sync(b, nb);
    float *res_in = 0;                       /* comb_norm updates res in place: keep the input for the checker */
    if (!strcmp(cs, "comb_norm")) {
        res_in = malloc(b[0].bytes);
        if (!res_in) die("malloc");
        memcpy(res_in, b[0].t, b[0].bytes);
    }
    for (int w = 0; w < 2; w++) {
        uint32_t *k32 = ka + 64 * w;
        uint64_t *a = (uint64_t *)k32;
        if (!strcmp(cs, "comb_norm")) {
            a[0] = P(0, w); a[1] = P(1, w); a[2] = P(2, w); a[3] = mode ? P(3, w) : 0; a[4] = P(4, w);
            a[5] = P(5, w); a[6] = P(6, w); a[7] = P(7, w);
        } else if (!strcmp(cs, "hc_norm")) {
            a[0] = P(0, w); a[1] = P(1, w); a[2] = P(2, w); k32[6] = 2048; k32[7] = 0x358637BDu;
            a[4] = mode ? P(3, w) : 0;
        } else if (!strcmp(cs, "pre_mix")) {
            a[0] = P(0, w); a[1] = P(1, w); a[2] = P(2, w); a[3] = P(3, w);
        } else if (!strcmp(cs, "quant")) {
            a[0] = P(0, w); a[1] = P(1, w); k32[4] = n * 1024;
        } else if (!strcmp(cs, "swiglu")) {
            a[0] = P(0, w); a[1] = P(1, w); a[2] = P(2, w); k32[6] = n * 512; a[4] = mode ? P(3, w) : 0;
        } else {
            a[0] = P(0, w); a[1] = P(1, w); k32[4] = 256;
        }
        gpu_run(w ? kn : ko, k32, grid, strcmp(cs, "quant") ? 256 : 32, lds);
    }
    uint32_t prm[4] = {n, mode, 0, 0};
    FILE *f = dump_open(dump);
    dump_sec(f, cs, prm, sizeof prm);
    if (res_in) { dump_sec(f, "res_in", res_in, b[0].bytes); free(res_in); }
    bufs_dump(f, b, nb);
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) die("usage: gpu_test_dec <dec dir> <translated dir> <dump> <case> <n> <mode>");
    uint32_t n_tok = (uint32_t)strtoul(argv[5], 0, 0), mode = (uint32_t)strtoul(argv[6], 0, 0);
    if (n_tok < 1 || n_tok > 16) die("n 1..16");
    rng_s ^= (uint64_t)n_tok * 0x100000001B3ull + mode * 7919u + (uint64_t)strlen(argv[4]) * 31u;
    gpu_init();
    int rc;
    if (!strcmp(argv[4], "router")) {
        if (n_tok > 4) die("router n_tok 1..4");
        rc = run_router(argv[1], argv[2], argv[3], n_tok, mode);
    } else rc = run_elem(argv[1], argv[2], argv[3], argv[4], n_tok, mode);
    c_kfd_fini();
    printf("gpu_test_dec %s n %u mode %u: done\n", argv[4], n_tok, mode);
    return rc;
}
