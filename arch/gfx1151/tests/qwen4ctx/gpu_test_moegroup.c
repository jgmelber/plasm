// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_moegroup.c - GPU test of pf_moe_group (engines/qwen4ctx/gen_pf_route.py)
 * against pf_gemm_moe_group_c<CMAX> (pf_gemm/gen/pfgen.py build_group) on a Halo: einfo, slot_tok, slot_w
 * and tok_slot must be identical bit for bit. Each token gets 8 distinct experts; the input mixes uniform random
 * choices, skewed choices (most tokens in a few experts, so counts reach C), and runs of identical rows.
 * --plant swaps two experts of token 5 for the new kernel only (must be caught). --time N: us per call of each.
 * Usage: gpu_test_moegroup <ref_dir with pf_gemm_moe_group_c*.bin | -> <pf_moe_group.bin> [--plant] [--time N] [C ...]
 * ref_dir "-": no GPU reference kernels (the gate's mode): pf_moe_group is checked against the CPU spec only, at
 * every size; the plant must then be caught by the spec check.
 * The new kernel is also checked against the spec computed on the CPU (einfo, tok_slot, slot_tok, slot_w).
 * The reference for C is the smallest c<CMAX> >= C found in ref_dir (1024 .. 16384). */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define CMAX 16384

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

/* qsa_gpu.h's gpu_blob reads at most 64 KiB; the c8192 / c16384 references are 120 / 250 KB */
static uint64_t blob_any(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die(path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint64_t sz = ((uint64_t)n + 65535) & ~(uint64_t)65535;
    uint64_t va = c_kfd_alloc(sz, KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE);
    if (!va) die("kfd_alloc code");
    if (fread((void *)va, 1, (size_t)n, f) != (size_t)n) die("short read");
    fclose(f);
    return va;
}

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 3) die("usage: gpu_test_moegroup <ref_dir> <pf_moe_group.bin> [--plant] [--time N] [C ...]");
    int plant = 0, ntime = 0, a = 3;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defn[] = {"1", "7", "31", "32", "33", "100", "1023", "1024", "1025", "2048", "3000", "4096",
                                 "8192", "12345", "16384"};
    const char **ns = (const char **)argv + a;
    int nn = argc - a;
    if (!nn) { ns = defn; nn = (int)(sizeof defn / sizeof *defn); }
    gpu_init();
    static const int cm[] = {1024, 2048, 4096, 8192, 16384};
    uint64_t kref[5] = {0, 0, 0, 0, 0};
    int noref = !strcmp(argv[1], "-");
    for (int i = 0; i < 5 && !noref; i++) {
        char p[4096];
        snprintf(p, sizeof p, "%s/pf_gemm_moe_group_c%d.bin", argv[1], cm[i]);
        kref[i] = blob_any(p);
    }
    uint64_t knew = blob_any(argv[2]);
    uint32_t *ids[2] = {gpu_buf((size_t)CMAX * 32), gpu_buf((size_t)CMAX * 32)};
    float *w = gpu_buf((size_t)CMAX * 32);
    uint32_t *ei[2], *st[2], *sw[2], *ts[2];
    for (int v = 0; v < 2; v++) {
        ei[v] = gpu_buf(256 * 8); st[v] = gpu_buf((size_t)CMAX * 32);
        sw[v] = gpu_buf((size_t)CMAX * 32); ts[v] = gpu_buf((size_t)CMAX * 32);
    }
    uint8_t *ka = gpu_kernarg();
    int fails = 0;
    const char *only = getenv("ONLY");  /* debug: getenv value 0 runs the reference only, 1 the new kernel only */
    for (int ci = 0; ci < nn; ci++) {
        uint32_t C = (uint32_t)atoi(ns[ci]);
        if (C < 1 || C > CMAX) die("bad C");
        int ri = 0;
        while (cm[ri] < (int)C) ri++;
        for (uint32_t t = 0; t < C; t++) {
            uint32_t *r = ids[0] + (size_t)t * 8;
            int kind = (t / 37) % 4;
            if (kind == 3 && t) { memcpy(r, r - 8, 32); continue; }  /* runs of identical rows */
            for (int j = 0; j < 8;) {
                uint32_t e = kind == 2 ? (uint32_t)(rng_u64() % 12) : (uint32_t)(rng_u64() % 256);  /* skewed: 12 experts */
                int dup = 0;
                for (int i = 0; i < j; i++) dup |= r[i] == e;
                if (!dup) r[j++] = e;
            }
        }
        for (size_t i = 0; i < (size_t)C * 8; i++) w[i] = rng_f(0.f, 1.f);
        memcpy(ids[1], ids[0], (size_t)C * 32);
        if (plant && C > 5) { uint32_t x = ids[1][40]; ids[1][40] = ids[1][41]; ids[1][41] = x; }
        uint32_t ldsr = noref ? 0 : *(uint32_t *)kref[ri], ldsn = *(uint32_t *)knew;
        double tm[2] = {0, 0};
        for (int rep = 0; rep < 1 + (ntime ? 1 : 0); rep++) {
            int timing = rep > 0;
            for (int v = 0; v < 2; v++) {
                if ((only && atoi(only) != v) || (noref && !v)) continue;
                uint64_t *q = (uint64_t *)(ka + 256 * v);
                q[0] = (uint64_t)ids[v]; q[1] = (uint64_t)w; q[2] = 0;
                memcpy(ka + 256 * v + 0x10, &C, 4);
                q[3] = (uint64_t)ei[v]; q[4] = (uint64_t)st[v]; q[5] = (uint64_t)sw[v]; q[6] = (uint64_t)ts[v];
                if (!timing) {
                    memset(ei[v], 0xA5, 256 * 8); memset(st[v], 0xA5, (size_t)C * 32);
                    memset(sw[v], 0xA5, (size_t)C * 32); memset(ts[v], 0xA5, (size_t)C * 32);
                }
                double t0 = now_us();
                for (int it = 0; it < (timing ? ntime : 1); it++)
                    c_kfd_enqueue(v ? knew : kref[ri], (uint64_t)q, 1024, 1024, v ? ldsn : ldsr, 1);
                if (c_kfd_sync() < 0) gpu_hang("sync timeout");
                if (timing) tm[v] = (now_us() - t0) / ntime;
            }
        }
        long d_ei = 0, d_st = 0, d_sw = 0, d_ts = 0;
        for (int i = 0; i < 512 && !noref; i++) d_ei += ei[0][i] != ei[1][i];
        for (size_t i = 0; i < (size_t)C * 8 && !noref; i++) {
            d_st += st[0][i] != st[1][i];
            d_sw += sw[0][i] != sw[1][i];
            d_ts += ts[0][i] != ts[1][i];
        }
        /* spec (CPU): off = exclusive prefix of cnt, slots of e in ascending token order */
        static uint32_t cnt[256], nxt[256], xs[CMAX * 8];
        long d_cpu = 0;
        memset(cnt, 0, sizeof cnt);
        for (size_t i = 0; i < (size_t)C * 8; i++) cnt[ids[0][i]]++;
        for (uint32_t e = 0, o = 0; e < 256; o += cnt[e++]) {
            nxt[e] = o;
            d_cpu += ei[1][2 * e] != o || ei[1][2 * e + 1] != cnt[e];
        }
        for (size_t i = 0; i < (size_t)C * 8; i++) xs[i] = nxt[ids[0][i]]++;
        for (size_t i = 0; i < (size_t)C * 8; i++)
            d_cpu += ts[1][i] != xs[i] || st[1][xs[i]] != i / 8 || memcmp(&sw[1][xs[i]], &w[i], 4) != 0;
        uint32_t mx = 0;
        for (int e = 0; e < 256; e++) mx = ei[1][2 * e + 1] > mx ? ei[1][2 * e + 1] : mx;
        int bad = d_ei || d_st || d_sw || d_ts || d_cpu;
        printf("moegroup C=%-6u ref %s%-5d max cnt %-5u differing einfo %ld slot_tok %ld slot_w %ld tok_slot %ld, vs spec %ld -> %s",
               C, noref ? "none " : "c", noref ? 0 : cm[ri], mx, d_ei, d_st, d_sw, d_ts, d_cpu,
               plant ? (bad ? "PLANT CAUGHT" : (C > 5 ? "PLANT MISSED" : "PLANT N/A")) : (bad ? "FAIL" : "PASS"));
        if (ntime) printf("  | moe_group %.1f us, pf_moe_group %.1f us (%.2fx)", tm[0], tm[1], tm[0] / tm[1]);
        printf("\n");
        if (plant) fails += C > 5 && !bad; else fails += bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "MOEGROUP TEST FAILED" : (plant ? "MOEGROUP PLANTS CAUGHT" : "MOEGROUP TEST PASSED"));
    return fails ? 1 : 0;
}
