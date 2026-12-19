/* arch/gfx1151/tests/qwen4ctx/gpu_test_pfattn.c - GPU test of pf_qsa_attn (the prefill QSA attention,
 * engines/qwen4ctx/gen_pf_qsa_attn.py) against k_qsa_attn (Halo only).
 * Usage: gpu_test_pfattn <qsa_blob_dir> <pf_blob_dir> [--plant] [--time N] [r0:nrows ...]
 * For each case: random Q, K/V and sparse selections built as gpu_test_attn.c builds them (k_qsa_attn is
 * checked against float64 by gpu_test_attn + check_attn.py), both kernels run on the same inputs into
 * partial buffers prefilled with 0xFF, and every byte of part_o and part_ml must be equal (bit-identical
 * partials, including which ones are written). --plant changes one V value between the two runs (a cell every
 * case reads), so the comparison must fail. --time N: us per launch for each kernel (N launches).
 * Exit 0 iff every case passes (with --plant: iff every case's plant is caught). */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define NCH 33

static float kv_val(uint32_t idx, uint32_t seed) {
    uint32_t x = idx * 0x9E3779B1u + seed;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (float)((double)(x >> 8) * (1.0 / 8388608.0) - 1.0);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static double timeit(uint64_t k, uint8_t *ka, uint32_t grid, uint32_t block, int n) {
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now_us();
        for (int i = 0; i < n; i++) c_kfd_enqueue(k, (uint64_t)ka, grid, block, 0, 1);
        if (c_kfd_sync() < 0) die("timeout");
        double t = (now_us() - t0) / n;
        if (t < best) best = t;
    }
    return best;
}

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 3) die("usage: gpu_test_pfattn <qsa_blob_dir> <pf_blob_dir> [--plant] [--time N] [r0:nrows ...]");
    int plant = 0, ntime = 0, a = 3;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defcases[] = {"0:8", "1:1", "57:8", "64:3", "1000:8", "2040:8", "2044:8", "2047:1",
                                      "2050:5", "3000:8", "4095:8", "8191:8", "16380:8"};
    const char **cases = (const char **)argv + a;
    int ncase = argc - a;
    if (!ncase) { cases = defcases; ncase = (int)(sizeof defcases / sizeof *defcases); }
    char p[1024];
    gpu_init();
    snprintf(p, sizeof p, "%s/k_qsa_attn.bin", argv[1]);
    uint64_t k_ref = gpu_blob(p);
    snprintf(p, sizeof p, "%s/pf_qsa_attn.bin", argv[2]);
    uint64_t k_new = gpu_blob(p);
    const uint32_t maxpos = 16384 + 16;
    float *K = gpu_buf((uint64_t)maxpos * 512 * 4), *V = gpu_buf((uint64_t)maxpos * 512 * 4);
    float *Q = gpu_buf(8 * 4096 * 4);
    uint32_t *S = gpu_buf(8 * 4096);
    uint64_t po_bytes = 8ull * 16 * NCH * 1024, pml_bytes = 8ull * 16 * NCH * 8 + 512;
    uint8_t *PO[2] = {gpu_buf(po_bytes), gpu_buf(po_bytes)}, *PML[2] = {gpu_buf(pml_bytes), gpu_buf(pml_bytes)};
    uint8_t *ka = gpu_kernarg();
    int fails = 0;
    for (int ci = 0; ci < ncase; ci++) {
        uint32_t r0, nrows;
        if (sscanf(cases[ci], "%u:%u", &r0, &nrows) != 2 || nrows < 1 || nrows > 8 || r0 + nrows + 4 > maxpos)
            die("bad case");
        uint32_t seed = 7 + ci;
        rng_s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0x100000001B3ull + r0);
        uint64_t npos = (uint64_t)r0 + nrows + 4;
        for (uint64_t i = 0; i < npos * 512; i++) {
            K[i] = kv_val((uint32_t)i, seed * 2 + 1);
            V[i] = kv_val((uint32_t)i, seed * 2 + 2);
        }
        for (uint32_t i = 0; i < nrows * 4096; i++) Q[i] = rng_f(-4.f, 4.f);
        memset(S, 0xFF, 8 * 4096);
        for (uint32_t b = 0; b < nrows; b++) {
            uint32_t r = r0 + b, nv = (r + 1) >> 2;
            if (nv <= 512) continue;
            uint32_t *row = S + b * 1024, need = 512, got = 0;
            for (uint32_t j = 0; j < nv && got < 512; j++)
                if (rng_u64() % (nv - j) < need) { row[4 + got++] = j; need--; }
            row[0] = 512; row[1] = nv; row[2] = 2; row[3] = 0;
        }
        float scale = 0.0625f;
        for (int k = 0; k < 2; k++) {
            memset(PO[k], 0xFF, po_bytes);
            memset(PML[k], 0xFF, pml_bytes);
            uint64_t *q64 = (uint64_t *)(ka + 256 * k);
            q64[0] = (uint64_t)Q; q64[1] = (uint64_t)K; q64[2] = (uint64_t)V; q64[3] = (uint64_t)S;
            q64[4] = (uint64_t)PO[k]; q64[5] = (uint64_t)PML[k];
            memcpy(ka + 256 * k + 0x30, &r0, 4); memcpy(ka + 256 * k + 0x34, &nrows, 4);
            memcpy(ka + 256 * k + 0x38, &scale, 4);
        }
        gpu_run(k_ref, ka, nrows * 2 * NCH * 256, 256, 0);
        float saved = V[512 * 0 + 5];
        if (plant) V[5] = saved + 0.25f; /* cell 0, kv head 0, dim 5: every row reads cell 0 (dense) or ... */
        if (plant && r0 + 1 > 2048) {   /* sparse rows: plant in the tail cells, which every row reads */
            uint32_t tail = ((r0 + 1) >> 2) * 4;
            V[(uint64_t)tail * 512 + 5] += 0.25f;
        }
        gpu_run(k_new, ka + 256, nrows * 2 * NCH * 32, 32, 0);
        if (plant) V[5] = saved;
        long dpo = 0, dml = 0, written = 0;
        for (uint64_t i = 0; i < po_bytes; i += 4) {
            dpo += memcmp(PO[0] + i, PO[1] + i, 4) != 0;
            written += *(uint32_t *)(PO[0] + i) != 0xFFFFFFFFu;
        }
        for (uint64_t i = 0; i < pml_bytes; i += 4) dml += memcmp(PML[0] + i, PML[1] + i, 4) != 0;
        int bad = dpo || dml || !written;
        printf("pfattn r0=%-6u nrows=%u: written %ld words, part_o diff %ld, part_ml diff %ld -> %s", r0, nrows,
               written, dpo, dml, plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (ntime) {
            double t0 = timeit(k_ref, ka, nrows * 2 * NCH * 256, 256, ntime);
            double t1 = timeit(k_new, ka + 256, nrows * 2 * NCH * 32, 32, ntime);
            printf("  | k_qsa_attn %.1f us, pf_qsa_attn %.1f us (%.2fx)", t0, t1, t0 / t1);
        }
        printf("\n");
        fails += plant ? !bad : bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "PFATTN TEST FAILED" : (plant ? "PFATTN PLANTS CAUGHT" : "PFATTN TEST PASSED"));
    return fails ? 1 : 0;
}
