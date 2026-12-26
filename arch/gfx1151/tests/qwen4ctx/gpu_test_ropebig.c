// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* gpu_test_ropebig.c - k_qsa_qk_rope at prefill sizes (Halo only): one launch over nrows rows (grid nrows*18
 * WGs, as prefill_qwen4.asm pf_qk_rope launches it) must give the same bits as launches of 8 rows (decode's size,
 * checked against float64 by gpu_test_rope + check_rope.py). Every Q/gate/K/V output word is compared, and outputs
 * start as NaN, so a (row, head) computed twice or never shows up. A k_qsa_qk_rope whose wg -> (row, head) split
 * is wrong past some WG count (the former (wg*3641) >> 16, exact only below 32777 WGs = 1820 rows) fails here.
 * Usage: gpu_test_ropebig <blob dir> [nrows ...]   (default 1024 2048 4096 16384) */
#include "qsa_gpu.h"

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 2) die("usage: gpu_test_ropebig <blob dir> [nrows ...]");
    static const char *defn[] = {"1024", "2048", "4096", "16384"};
    const char **ns = (const char **)argv + 2;
    int nn = argc - 2;
    if (!nn) { ns = defn; nn = 4; }
    char path[1024];
    gpu_init();
    snprintf(path, sizeof path, "%s/k_qsa_qk_rope.bin", argv[1]);
    uint64_t k_qr = gpu_blob(path);
    const uint32_t NMAX = 16384;
    float *qfull = gpu_buf((uint64_t)NMAX * 8192 * 4), *kin = gpu_buf((uint64_t)NMAX * 2048), *vin = gpu_buf((uint64_t)NMAX * 2048);
    float *qn = gpu_buf(1024), *kn = gpu_buf(1024);
    float *out[2][4];
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < 4; i++) out[v][i] = gpu_buf((uint64_t)NMAX * (i < 2 ? 16384 : 2048));
    uint32_t *ka = gpu_kernarg();
    for (uint64_t i = 0; i < (uint64_t)NMAX * 8192; i++) qfull[i] = rng_f(-2.f, 2.f);
    for (uint64_t i = 0; i < (uint64_t)NMAX * 512; i++) { kin[i] = rng_f(-2.f, 2.f); vin[i] = rng_f(-2.f, 2.f); }
    for (int i = 0; i < 256; i++) { qn[i] = rng_f(0.5f, 1.5f); kn[i] = rng_f(0.5f, 1.5f); }
    int fails = 0;
    for (int ci = 0; ci < nn; ci++) {
        uint32_t nrows = (uint32_t)atoi(ns[ci]), p0 = 0;
        if (nrows < 1 || nrows > NMAX) die("bad nrows");
        for (int v = 0; v < 2; v++)
            for (int i = 0; i < 4; i++) memset(out[v][i], 0xFF, (uint64_t)nrows * (i < 2 ? 16384 : 2048));
        /* v = 0: launches of 8 rows; v = 1: one launch (kernarg slots of 128 B, 64 per sync) */
        uint32_t nl = 0;
        for (int v = 0; v < 2; v++) {
            uint32_t step = v ? nrows : 8;
            for (uint32_t r0 = 0; r0 < nrows; r0 += step, nl++) {
                uint32_t n = nrows - r0 < step ? nrows - r0 : step, pos = p0 + r0;
                uint32_t *k = ka + 32 * (nl % 128);
                uint64_t *a = (uint64_t *)k;
                a[0] = (uint64_t)(out[v][0] + (uint64_t)r0 * 4096); a[1] = (uint64_t)(out[v][1] + (uint64_t)r0 * 4096);
                a[2] = (uint64_t)(qfull + (uint64_t)r0 * 8192); a[3] = (uint64_t)(kin + (uint64_t)r0 * 512);
                a[4] = (uint64_t)(vin + (uint64_t)r0 * 512);
                a[5] = (uint64_t)out[v][2] - (uint64_t)p0 * 2048u; a[6] = (uint64_t)out[v][3] - (uint64_t)p0 * 2048u;
                a[7] = (uint64_t)qn; a[8] = (uint64_t)kn; k[18] = pos; k[19] = n;
                gpu_run(k_qr, k, n * 18 * 32, 32, 0);
            }
        }
        long diff[4] = {0, 0, 0, 0}, nan1 = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t nw = (uint64_t)nrows * (i < 2 ? 4096 : 512);
            for (uint64_t w = 0; w < nw; w++) {
                diff[i] += memcmp(&out[0][i][w], &out[1][i][w], 4) != 0;
                nan1 += out[1][i][w] != out[1][i][w];
            }
        }
        int bad = diff[0] || diff[1] || diff[2] || diff[3] || nan1;
        printf("ropebig nrows=%-6u q %ld gate %ld k %ld v %ld words differ, %ld unwritten -> %s\n", nrows, diff[0], diff[1],
               diff[2], diff[3], nan1, bad ? "FAIL" : "PASS");
        fails += bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "ROPEBIG TEST FAILED" : "ROPEBIG TEST PASSED");
    return fails ? 1 : 0;
}
