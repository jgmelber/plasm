// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* arch/gfx1151/tests/qwen4ctx/gpu_test_qsabatch.c - GPU test of the batched launches of k_qsa_iprep and k_qsa_score
 * (Halo only): one launch over nrows > 8 rows must write exactly the bytes that one launch per 8 rows writes (the
 * chunked prefill's former launch sequence), and nothing else.
 * Usage: gpu_test_qsabatch <qsa_blob_dir> [p0:nrows ...]   (p0 % 4 == 0; score cases use groups of <= 512 rows)
 * Per case, random inputs; outputs prefilled with a NaN pattern in both runs:
 *   iprep: iq_out rows, IK rows, IP blocks compared bit for bit (all nrows rows);
 *   score: for each 512-row group, one batched launch vs one launch per 8-row sub-group with nv_max > 512 (as the
 *          engine did), every score word (QSA_NPOOL_CAP-strided rows) compared bit for bit.
 * --plant: the batched iprep and score runs get p0 + 4 (shifted rope positions / masks): both must differ. Exit 0 iff all cases match. */
#include "qsa_gpu.h"

#define STRIDE 8256 /* QSA_NPOOL_CAP at MAX_SEQ 32768 */
#define MAXR 1024
#define MAXPOS 33000

static void fill_nan(void *p, uint64_t bytes) { memset(p, 0x7F, bytes); }

int main(int argc, char **argv) {
    if (argc < 2) die("usage: gpu_test_qsabatch <qsa_blob_dir> [--plant] [p0:nrows ...]");
    int a = 2, plant = 0;
    if (a < argc && !strcmp(argv[a], "--plant")) { plant = 1; a++; }
    static const char *defc[] = {"0:64", "1024:1024", "2048:1024", "7168:1000", "15360:1024", "16000:9"};
    const char **cases = (const char **)argv + a;
    int ncase = argc - a;
    if (!ncase) { cases = defc; ncase = 6; }
    char p[1024];
    gpu_init();
    snprintf(p, sizeof p, "%s/k_qsa_iprep.bin", argv[1]);
    uint64_t kip = gpu_blob(p);
    snprintf(p, sizeof p, "%s/k_qsa_score.bin", argv[1]);
    uint64_t ksc = gpu_blob(p);
    float *iqk = gpu_buf((uint64_t)MAXR * 2560), *qn = gpu_buf(512), *kn = gpu_buf(512);
    float *iq[2] = {gpu_buf((uint64_t)MAXR * 2048), gpu_buf((uint64_t)MAXR * 2048)};
    uint8_t *ik[2] = {gpu_buf((uint64_t)MAXPOS * 256), gpu_buf((uint64_t)MAXPOS * 256)};
    uint8_t *ip[2] = {gpu_buf((uint64_t)MAXPOS / 4 * 256 + 256), gpu_buf((uint64_t)MAXPOS / 4 * 256 + 256)};
    float *sc[2] = {gpu_buf((uint64_t)512 * STRIDE * 4), gpu_buf((uint64_t)512 * STRIDE * 4)};
    uint8_t *ka = gpu_kernarg();
    int fails = 0;
    for (int ci = 0; ci < ncase; ci++) {
        uint32_t p0, n;
        if (sscanf(cases[ci], "%u:%u", &p0, &n) != 2 || p0 % 4 || n < 1 || n > MAXR || p0 + n + 4 > MAXPOS) die("bad case");
        rng_s = 0x1234567ull + ci;
        for (uint32_t i = 0; i < n * 640; i++) iqk[i] = rng_f(-3.f, 3.f);
        for (int i = 0; i < 128; i++) { qn[i] = rng_f(0.5f, 1.5f); kn[i] = rng_f(0.5f, 1.5f); }
        /* history keys below p0 (pooling reads them only through IK rows of this launch here: p0 % 4 == 0) */
        uint16_t *h0 = (uint16_t *)ik[0], *h1 = (uint16_t *)ik[1];
        for (uint64_t i = 0; i < (uint64_t)p0 * 128; i++) h0[i] = h1[i] = f32_to_f16(rng_f(-2.f, 2.f));
        uint16_t *q0 = (uint16_t *)ip[0], *q1 = (uint16_t *)ip[1];
        for (uint64_t i = 0; i < (uint64_t)(p0 / 4) * 128; i++) q0[i] = q1[i] = f32_to_f16(rng_f(-2.f, 2.f));
        for (int r = 0; r < 2; r++) {
            fill_nan(iq[r], (uint64_t)n * 2048);
            fill_nan(ik[r] + (uint64_t)p0 * 256, (uint64_t)(n + 4) * 256);
            fill_nan(ip[r] + (uint64_t)(p0 / 4) * 256, (uint64_t)(n / 4 + 2) * 256);
        }
        /* iprep: run 0 = one launch per 8 rows, run 1 = batched */
        for (int r = 0; r < 2; r++) {
            for (uint32_t f = 0; f < n; f += 8) {
                uint32_t nr = r ? n : (n - f < 8 ? n - f : 8), q0p = p0 + (r ? 0 : f) + (r && plant ? 4 : 0);
                uint64_t *k = (uint64_t *)ka;
                k[0] = (uint64_t)(iqk + (uint64_t)(r ? 0 : f) * 640);
                k[1] = (uint64_t)(iq[r] + (uint64_t)(r ? 0 : f) * 512);
                k[2] = (uint64_t)ik[r]; k[3] = (uint64_t)ip[r]; k[4] = (uint64_t)qn; k[5] = (uint64_t)kn;
                memcpy(ka + 0x30, &q0p, 4); memcpy(ka + 0x34, &nr, 4);
                gpu_run(kip, ka, (nr + 7) / 8 * 256, 256, 4096);
                if (r) break;
            }
        }
        long d_iq = 0, d_ik = 0, d_ip = 0;
        for (uint64_t i = 0; i < (uint64_t)n * 512; i++) d_iq += memcmp(&iq[0][i], &iq[1][i], 4) != 0;
        d_ik = memcmp(ik[0], ik[1], (uint64_t)(p0 + n + 4) * 256) != 0;
        d_ip = memcmp(ip[0], ip[1], (uint64_t)((p0 + n) / 4 + 2) * 256) != 0;
        /* score per 512-row group, on run 0's q and keys (same inputs for both runs) */
        long d_sc = 0, nsc = 0;
        memcpy(iq[1], iq[0], (uint64_t)n * 2048);
        memcpy(ip[1], ip[0], (uint64_t)((p0 + n) / 4 + 2) * 256);
        for (uint32_t g0 = 0; g0 < n; g0 += 512) {
            uint32_t gn = n - g0 < 512 ? n - g0 : 512, gp = p0 + g0;
            uint32_t nvmax = (gp + gn) >> 2;
            if (nvmax <= 512) continue;
            for (int r = 0; r < 2; r++) fill_nan(sc[r], (uint64_t)gn * STRIDE * 4);
            uint32_t stride = STRIDE;
            for (uint32_t f = 0; f < gn; f += 8) {   /* run 0: per sub-group with a sparse row */
                uint32_t nr = gn - f < 8 ? gn - f : 8, sp = gp + f, nv = (sp + nr) >> 2;
                if (nv <= 512) continue;
                uint64_t *k = (uint64_t *)ka;
                k[0] = (uint64_t)(iq[0] + (uint64_t)(g0 + f) * 512); k[1] = (uint64_t)ip[0];
                k[2] = (uint64_t)(sc[0] + (uint64_t)f * STRIDE);
                memcpy(ka + 0x18, &sp, 4); memcpy(ka + 0x1c, &nr, 4); memcpy(ka + 0x20, &stride, 4);
                memcpy(ka + 0x24, &nv, 4);
                gpu_run(ksc, ka, (nv + 127) / 128 * 128, 128, 0);
            }
            uint64_t *k = (uint64_t *)ka;   /* run 1: batched */
            k[0] = (uint64_t)(iq[1] + (uint64_t)g0 * 512); k[1] = (uint64_t)ip[1]; k[2] = (uint64_t)sc[1];
            uint32_t gpp = gp + (plant ? 4 : 0);
            memcpy(ka + 0x18, &gpp, 4); memcpy(ka + 0x1c, &gn, 4); memcpy(ka + 0x20, &stride, 4);
            memcpy(ka + 0x24, &nvmax, 4);
            gpu_run(ksc, ka, (gn > 8 ? (nvmax + 127) / 128 * 64 : (nvmax + 127) / 128) * 128, 128, 0);
            for (uint64_t i = 0; i < (uint64_t)gn * STRIDE; i++) d_sc += memcmp(&sc[0][i], &sc[1][i], 4) != 0;
            nsc++;
        }
        int bad = plant ? (d_iq && (nsc == 0 || d_sc)) : (d_iq || d_ik || d_ip || d_sc);
        printf("qsabatch p0=%-6u nrows=%-4u: iprep iq_out %ld words differ, IK %s, IP %s; score groups %ld, %ld words "
               "differ -> %s\n", p0, n, d_iq, d_ik ? "DIFFER" : "same", d_ip ? "DIFFER" : "same", nsc, d_sc,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        fails += plant ? !bad : bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "QSABATCH TEST FAILED" : (plant ? "QSABATCH PLANTS CAUGHT" : "QSABATCH TEST PASSED"));
    return fails ? 1 : 0;
}
