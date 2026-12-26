// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_attn.c - GPU test of k_qsa_attn + k_qsa_combine (Halo only).
 * Usage: gpu_test_attn <blob_dir> <dump_out> <r0> <nrows> [seed]
 * Rows r0 .. r0+nrows-1 (one QSA launch). K/V buffers f32 [r0+nrows+4][2][256] filled with kv_val() (the
 * checker regenerates them, see ref_attn.hash_val); Q in [-4,4), gate in [-3,3) random and dumped. Sparse rows
 * (nv > 512) get 512 random distinct ascending blocks below nv in ACT_QSA_SEL layout; dense rows' selection
 * rows are 0xFFFFFFFF (any read of them would address garbage). Partials start as NaN, so a partial that is
 * read but never written shows in the output. Dump: r0, nrows, seed, q, gate, sel, out. */
#include "qsa_gpu.h"

#define NCH 33

static float kv_val(uint32_t idx, uint32_t seed) {
    uint32_t x = idx * 0x9E3779B1u + seed;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (float)((double)(x >> 8) * (1.0 / 8388608.0) - 1.0);
}

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;   /* shared helpers this test does not need */
    if (argc < 5) die("usage: gpu_test_attn <blob_dir> <dump> <r0> <nrows> [seed]");
    const char *bd = argv[1];
    uint32_t r0 = (uint32_t)strtoul(argv[3], 0, 0), nrows = (uint32_t)strtoul(argv[4], 0, 0);
    uint32_t seed = argc > 5 ? (uint32_t)strtoul(argv[5], 0, 0) : 1u;
    if (nrows < 1 || nrows > 8) die("nrows 1..8");
    rng_s ^= (uint64_t)seed * 0x100000001B3ull + r0;
    char p[1024];
    gpu_init();
    snprintf(p, sizeof p, "%s/k_qsa_attn.bin", bd);
    uint64_t k_attn = gpu_blob(p);
    snprintf(p, sizeof p, "%s/k_qsa_combine.bin", bd);
    uint64_t k_comb = gpu_blob(p);

    uint64_t npos = (uint64_t)r0 + nrows + 4;
    float *K = gpu_buf(npos * 512 * 4), *V = gpu_buf(npos * 512 * 4);
    for (uint64_t i = 0; i < npos * 512; i++) {
        K[i] = kv_val((uint32_t)i, seed * 2 + 1);
        V[i] = kv_val((uint32_t)i, seed * 2 + 2);
    }
    float *Q = gpu_buf(nrows * 4096 * 4), *G = gpu_buf(nrows * 4096 * 4), *O = gpu_buf(nrows * 4096 * 4);
    for (uint32_t i = 0; i < nrows * 4096; i++) { Q[i] = rng_f(-4.f, 4.f); G[i] = rng_f(-3.f, 3.f); O[i] = 0.f; }
    uint32_t *S = gpu_buf(nrows * 4096);
    memset(S, 0xFF, nrows * 4096);
    for (uint32_t b = 0; b < nrows; b++) {
        uint32_t r = r0 + b, nv = (r + 1) >> 2;
        if (nv <= 512) continue;
        uint32_t *row = S + b * 1024;
        /* 512 distinct blocks of nv: selection sampling keeps them ascending */
        uint32_t need = 512, got = 0;
        for (uint32_t j = 0; j < nv && got < 512; j++) {
            if (rng_u64() % (nv - j) < need) { row[4 + got++] = j; need--; }
        }
        row[0] = 512; row[1] = nv; row[2] = 2; row[3] = 0;
    }
    uint64_t po_bytes = (uint64_t)nrows * 16 * NCH * 1024, pml_bytes = (uint64_t)nrows * 16 * NCH * 8 + 512;
    uint32_t *PO = gpu_buf(po_bytes), *PML = gpu_buf(pml_bytes);
    memset(PO, 0xFF, po_bytes);
    memset(PML, 0xFF, pml_bytes);

    uint8_t *ka = gpu_kernarg();
    float scale = 0.0625f;
    uint64_t *q64 = (uint64_t *)ka;
    q64[0] = (uint64_t)Q; q64[1] = (uint64_t)K; q64[2] = (uint64_t)V; q64[3] = (uint64_t)S;
    q64[4] = (uint64_t)PO; q64[5] = (uint64_t)PML;
    memcpy(ka + 0x30, &r0, 4); memcpy(ka + 0x34, &nrows, 4); memcpy(ka + 0x38, &scale, 4);
    gpu_run(k_attn, ka, nrows * 2 * NCH * 256, 256, 0);
    uint8_t *kb = ka + 256;
    uint64_t *b64 = (uint64_t *)kb;
    b64[0] = (uint64_t)O; b64[1] = (uint64_t)G; b64[2] = (uint64_t)PO; b64[3] = (uint64_t)PML;
    memcpy(kb + 0x20, &r0, 4); memcpy(kb + 0x24, &nrows, 4);
    gpu_run(k_comb, kb, nrows * 16 * 32, 32, 0);

    FILE *f = dump_open(argv[2]);
    dump_u32(f, "r0", r0); dump_u32(f, "nrows", nrows); dump_u32(f, "seed", seed);
    dump_sec(f, "q", Q, nrows * 4096 * 4);
    dump_sec(f, "gate", G, nrows * 4096 * 4);
    dump_sec(f, "sel", S, nrows * 4096);
    dump_sec(f, "out", O, nrows * 4096 * 4);
    fclose(f);
    c_kfd_fini();
    printf("gpu_test_attn r0=%u nrows=%u done\n", r0, nrows);
    return 0;
}
