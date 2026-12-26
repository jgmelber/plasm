// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_select.c - GPU test of k_qsa_score + k_qsa_topk (Halo only).
 * Usage: gpu_test_select <blob_dir> <dump> <nv> <nrows> <tie_mode> [seed]
 *   nv: visible blocks of the LAST row (rows sit at r = 4*nv - nrows .. 4*nv - 1, so they mix nv-1 and nv
 *   and their tails); tie_mode 1: only ~200 blocks get a positive score, all others have an all-zero pooled
 *   key and score exactly +0, so the 512-boundary falls inside a run of exact ties.
 * Runs score then topk exactly as main.asm launches them and dumps inputs and outputs for check_select.py. */
#include "qsa_gpu.h"

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s blob_dir dump nv nrows tie_mode [seed]\n", argv[0]); return 1; }
    const char *bdir = argv[1];
    uint32_t nv = (uint32_t)atoi(argv[3]), nrows = (uint32_t)atoi(argv[4]), tie = (uint32_t)atoi(argv[5]);
    if (argc > 6) rng_s = strtoull(argv[6], 0, 0);
    if (nrows < 1 || nrows > 8 || nv < 2 || nv > 262144) die("bad nv/nrows");
    uint32_t pos0 = 4 * nv - nrows;                       /* last row r = 4nv - 1 */
    uint32_t nv_max = (pos0 + nrows) >> 2;                /* = nv */
    uint32_t n = nv_max + 1, ncols = (n + 63) / 64 * 64;  /* llama's ncols for this ubatch */
    if (ncols < 64) ncols = 64;
    uint32_t stride = (nv_max + 63) / 64 * 64 + 64;       /* >= nv_max + 64, like QSA_NPOOL_CAP */

    char path[1024];
    gpu_init();
    snprintf(path, sizeof path, "%s/k_qsa_score.bin", bdir);
    uint64_t k_score = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_qsa_topk.bin", bdir);
    uint64_t k_topk = gpu_blob(path);

    float *iq = gpu_buf((uint64_t)nrows * 2048);
    uint16_t *ip = gpu_buf((uint64_t)nv_max * 256 + 4096);
    float *scores = gpu_buf((uint64_t)8 * stride * 4 + 4096);
    uint32_t *sel = gpu_buf(8 * 4096);
    unsigned char *ka = gpu_kernarg();

    for (uint32_t i = 0; i < nrows * 512; i++) iq[i] = rng_f(-1.0f, 1.0f);
    for (uint32_t c = 0; c < nv_max; c++) {
        int zero = tie && (rng_u64() % 1000) >= 40;       /* ~4% positive in tie mode */
        for (uint32_t d = 0; d < 128; d++) ip[(uint64_t)c * 128 + d] = zero ? 0 : f32_to_f16(rng_f(-1.0f, 1.0f));
    }
    memset(scores, 0xFF, (uint64_t)8 * stride * 4);       /* NaN: unwritten columns are visible */
    memset(sel, 0xEE, 8 * 4096);

    /* k_qsa_score (KA_SC_*) */
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0x00) = (uint64_t)iq;
    *(uint64_t *)(ka + 0x08) = (uint64_t)ip;
    *(uint64_t *)(ka + 0x10) = (uint64_t)scores;
    *(uint32_t *)(ka + 0x18) = pos0;
    *(uint32_t *)(ka + 0x1C) = nrows;
    *(uint32_t *)(ka + 0x20) = stride;
    *(uint32_t *)(ka + 0x24) = nv_max;
    gpu_run(k_score, ka, (nv_max + 127) / 128 * 128, 128, nrows * 2048);
    /* k_qsa_topk (KA_TK_*) */
    unsigned char *ka2 = ka + 128;
    *(uint64_t *)(ka2 + 0x00) = (uint64_t)scores;
    *(uint64_t *)(ka2 + 0x08) = (uint64_t)sel;
    *(uint32_t *)(ka2 + 0x10) = pos0;
    *(uint32_t *)(ka2 + 0x14) = nrows;
    *(uint32_t *)(ka2 + 0x18) = stride;
    *(uint32_t *)(ka2 + 0x1C) = ncols;
    gpu_run(k_topk, ka2, nrows * 1024, 1024, 40960);

    FILE *f = dump_open(argv[2]);
    uint32_t prm[8] = {pos0, nrows, stride, nv_max, ncols, tie, 0, 0};
    dump_sec(f, "params", prm, sizeof prm);
    dump_sec(f, "iq", iq, (uint64_t)nrows * 2048);
    dump_sec(f, "ip", ip, (uint64_t)nv_max * 256);
    dump_sec(f, "scores", scores, (uint64_t)nrows * stride * 4);
    dump_sec(f, "sel", sel, (uint64_t)nrows * 4096);
    fclose(f);
    printf("select nv=%u nrows=%u pos0=%u ncols=%u tie=%u: dumped %s\n", nv, nrows, pos0, ncols, tie, argv[2]);
    c_kfd_fini();
    return 0;
}
