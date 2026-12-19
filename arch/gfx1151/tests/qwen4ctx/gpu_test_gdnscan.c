/* arch/gfx1151/tests/qwen4ctx/gpu_test_gdnscan.c - A/B GPU test of pf_gdn_scan (engines/qwen4ctx/gen_pf.py) on a
 * Halo: two blobs of the kernel run on the same random chunk (state carried across chunks of the given sizes) and
 * every output byte (Q8_1 rows and the final state) must be equal; --time N reports us per launch of each.
 * Usage: gpu_test_gdnscan <old.bin> <new.bin> [--plant] [--time N] [n ...]   (n = tokens per chunk, 1..1024)
 * The kernel's arithmetic is checked against float64 and Plasm's k_delta128 by run_halo.sh harness; this test
 * pins a rewrite of its schedule to the same bits. --plant changes one state value before the new blob's run. */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define GDN_LDS 33280
#define NMAX 1024

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static uint64_t blob(const char *p) { return gpu_blob(p); }

int main(int argc, char **argv) {
    (void)f32_to_f16; (void)f16_to_f32;
    if (argc < 3) die("usage: gpu_test_gdnscan <old.bin> <new.bin> [--plant] [--time N] [n ...]");
    int plant = 0, ntime = 0, a = 3;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defn[] = {"1", "5", "16", "37", "1024", "1000", "13"};
    const char **ns = (const char **)argv + a;
    int nn = argc - a;
    if (!nn) { ns = defn; nn = (int)(sizeof defn / sizeof *defn); }
    gpu_init();
    uint64_t k[2] = {blob(argv[1]), blob(argv[2])};
    const uint64_t rows = NMAX + 16;
    float *qkv = gpu_buf(rows * 32768), *z = gpu_buf(rows * 49152), *ba = gpu_buf(rows * 256);
    float *dt = gpu_buf(256), *sa = gpu_buf(256), *sn = gpu_buf(512);
    float *st[2] = {gpu_buf(32 * 128 * 128 * 4), gpu_buf(32 * 128 * 128 * 4)};
    uint8_t *out[2] = {gpu_buf(rows * 5120), gpu_buf(rows * 5120)};
    float *sv = gpu_buf(32 * 128 * 128 * 4);
    uint8_t *ka = gpu_kernarg();
    for (int i = 0; i < 32; i++) { dt[i] = rng_f(-1.f, 1.f); sa[i] = -rng_f(0.05f, 1.f); }
    for (int i = 0; i < 128; i++) sn[i] = rng_f(0.5f, 1.5f);
    for (int i = 0; i < 32 * 128 * 128; i++) st[0][i] = st[1][i] = rng_f(-0.05f, 0.05f);
    int fails = 0;
    for (int ci = 0; ci < nn; ci++) {
        uint32_t n = (uint32_t)atoi(ns[ci]);
        if (n < 1 || n > NMAX) die("bad n");
        for (uint64_t i = 0; i < rows * 8192; i++) qkv[i] = rng_f(-1.f, 1.f);
        for (uint64_t i = 0; i < rows * 12288; i++) z[i] = rng_f(-2.f, 2.f);
        for (uint64_t i = 0; i < rows * 64; i++) ba[i] = rng_f(-2.f, 2.f);
        double t[2] = {0, 0};
        for (int v = 0; v < 2; v++) {
            memset(out[v], 0xA5, rows * 5120);
            uint64_t *q = (uint64_t *)(ka + 256 * v);
            q[0] = (uint64_t)out[v]; q[1] = (uint64_t)qkv; q[2] = (uint64_t)z; q[3] = (uint64_t)ba;
            q[4] = (uint64_t)st[v]; q[5] = (uint64_t)dt; q[6] = (uint64_t)sa; q[7] = (uint64_t)sn;
            memcpy(ka + 256 * v + 0x40, &n, 4);
            if (plant && v == 1) st[1][12345] += 0.01f;
            gpu_run(k[v], ka + 256 * v, 32 * 128, 128, GDN_LDS);
        }
        long dout = 0, dst = 0;
        for (uint64_t i = 0; i < (uint64_t)n * 5120; i++) dout += out[0][i] != out[1][i];
        for (int i = 0; i < 32 * 128 * 128; i++) dst += memcmp(&st[0][i], &st[1][i], 4) != 0;
        if (ntime) {   /* timing runs advance a scratch copy of the state */
            for (int v = 0; v < 2; v++) {
                memcpy(sv, st[v], 32 * 128 * 128 * 4);
                uint64_t *q = (uint64_t *)(ka + 256 * (2 + v));
                memcpy(q, ka + 256 * v, 0x48);
                q[4] = (uint64_t)sv;
                double best = 1e30;
                for (int r = 0; r < 3; r++) {
                    double t0 = now_us();
                    for (int i = 0; i < ntime; i++) c_kfd_enqueue(k[v], (uint64_t)q, 32 * 128, 128, GDN_LDS, 1);
                    if (c_kfd_sync() < 0) die("timeout");
                    double tt = (now_us() - t0) / ntime;
                    if (tt < best) best = tt;
                }
                t[v] = best;
            }
        }
        int bad = dout || dst;
        printf("gdnscan n=%-5u out bytes differing %ld, state words differing %ld -> %s", n, dout, dst,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (ntime) printf("  | old %.1f us, new %.1f us (%.2fx)", t[0], t[1], t[0] / t[1]);
        printf("\n");
        fails += plant ? !bad : bad;
        if (plant) memcpy(st[1], st[0], 32 * 128 * 128 * 4);
    }
    c_kfd_fini();
    printf("%s\n", fails ? "GDNSCAN TEST FAILED" : (plant ? "GDNSCAN PLANTS CAUGHT" : "GDNSCAN TEST PASSED"));
    return fails ? 1 : 0;
}
