/* arch/gfx1151/tests/qwen4ctx/gpu_test_q8hc.c - GPU test of the gfx1151 decode HC low-rank GEMVs
 * (engines/qwen4ctx/gen_q8hc.py: k_dec_q8hc_k256, k_dec_q8hc_k8192) against the translated gfx1201
 * k_gemv_q8_b4_k256 / k_gemv_q8_b4_k8192 on a Halo: y[4][M] must be identical bit for bit.
 * Shapes: the engine's (HC up 8192 x 256: y_stride 32768, x_stride 320; HC down 260 and 256 x 8192: y_stride 2048,
 * x_stride 10240) plus row counts that leave a partial last group (k256: M = 4 * odd; k8192: M = 257, 259).
 * Random Q8_0 weights (finite f16 d), random Q8_1 x. --plant changes one weight block scale for the new kernel.
 * --time N (<= 900): us per call of each, N dispatches back to back with the engine's barrier and one sync,
 * weights rotating over 40 copies (90 MB) so they come from DRAM.
 * Usage: gpu_test_q8hc <k256|k8192> <translated.bin> <native.bin> <rows_or_groups> [--plant] [--time N] */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(int argc, char **argv) {
    (void)f16_to_f32;
    if (argc < 5) die("usage: gpu_test_q8hc <k256|k8192> <translated.bin> <native.bin> <rows_or_groups> [--plant] [--time N]");
    int k8 = !strcmp(argv[1], "k8192");
    if (!k8 && strcmp(argv[1], "k256")) die("kind must be k256 or k8192");
    int R = atoi(argv[4]), plant = 0, ntime = 0;

    for (int a = 5; a < argc; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]), ntime = ntime > 900 ? 900 : ntime;
        else die("bad option");
    }
    const uint32_t K = k8 ? 8192 : 256, ys = k8 ? 2048 : 32768, xs = k8 ? 10240 : 320, MMAX = k8 ? 260 : 8192;
    const uint64_t rowb = K / 32 * 34, wb = (uint64_t)MMAX * rowb;
    gpu_init();
    uint64_t kk[2] = {gpu_blob(argv[2]), gpu_blob(argv[3])};
    uint8_t *W = gpu_buf(41 * wb), *X = gpu_buf(4 * xs);
    float *y[2] = {gpu_buf(4 * ys), gpu_buf(4 * ys)};
    uint8_t *ka = gpu_kernarg();
    for (uint64_t i = 0; i < 40 * wb; i += 8) { uint64_t r = rng_u64(); memcpy(W + i, &r, 8); }
    for (uint64_t b = 0; b < 40 * wb / 34; b++) { uint16_t h = f32_to_f16(rng_f(-0.05f, 0.05f)); memcpy(W + b * 34, &h, 2); }
    for (int t = 0; t < 4; t++)
        for (uint32_t b = 0; b < K / 32; b++) {
            uint8_t *p = X + t * xs + b * 40;
            float d = rng_f(0.001f, 0.05f), s = 0;
            for (int i = 0; i < 32; i++) { int8_t q = (int8_t)(rng_u64() & 0xff); p[8 + i] = (uint8_t)q; s += q; }
            s *= d;
            memcpy(p, &d, 4); memcpy(p + 4, &s, 4);
        }
    static const uint32_t m256[] = {8192, 4092, 12, 4}, m8k[] = {260, 256, 259, 257, 1};
    const uint32_t *ms = k8 ? m8k : m256;
    int nm = k8 ? 5 : 4, fails = 0;
    uint8_t *Wp = W + 40 * wb;  /* planted copy */
    for (int mi = 0; mi < nm; mi++) {
        uint32_t M = ms[mi];
        memcpy(Wp, W, wb);
        if (plant) Wp[(uint64_t)(M - 1) * rowb + 34 * 3 + 1] ^= 0x04;  /* d of block 3 of the last row */
        for (int v = 0; v < 2; v++) {
            memset(y[v], 0xA5, 4 * ys);
            uint8_t *q = ka + 256 * v;
            uint64_t p[3] = {(uint64_t)y[v], (uint64_t)(v ? Wp : W), (uint64_t)X};
            uint32_t u[5] = {M, K, ys, xs, 4};
            memcpy(q, p, 24); memcpy(q + 24, u, 20);
            uint32_t grid = k8 ? (v ? (M + R - 1) / R * 256 : M * 256) : (v ? (M / 4 + R - 1) / R * 32 : M * 8);
            c_kfd_enqueue(kk[v], (uint64_t)q, grid, k8 ? 256 : 32, k8 ? 128 : 0, 1);
            if (c_kfd_sync() < 0) die("timeout");
        }
        long d = 0, untouched = 0;
        for (int t = 0; t < 4; t++)
            for (uint32_t i = 0; i < ys / 4; i++) {
                uint32_t a = t * ys / 4 + i;
                if (i < M) d += memcmp(&y[0][a], &y[1][a], 4) != 0;
                else untouched += memcmp(&y[1][a], "\xA5\xA5\xA5\xA5", 4) != 0;
            }
        int bad = d || untouched;
        printf("q8hc %s M=%-5u differing %ld, written past M %ld -> %s\n", argv[1], M, d, untouched,
               plant ? (d ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (plant) fails += !d || untouched; else fails += bad;
    }
    if (ntime) {
        uint32_t M = ms[0];
        double tm[2];
        for (int v = 0; v < 2; v++) {
            double t0 = 0;
            for (int it = -16; it < ntime; it++) {
                if (it == 0) { if (c_kfd_sync() < 0) die("timeout"); t0 = now_us(); }
                uint8_t *q = ka + 1024 + 64 * (it + 16);
                uint64_t p[3] = {(uint64_t)y[v], (uint64_t)(W + (uint64_t)((it + 16) % 40) * wb), (uint64_t)X};
                uint32_t u[5] = {M, K, ys, xs, 4};
                memcpy(q, p, 24); memcpy(q + 24, u, 20);
                uint32_t grid = k8 ? (v ? (M + R - 1) / R * 256 : M * 256) : (v ? (M / 4 + R - 1) / R * 32 : M * 8);
                c_kfd_enqueue(kk[v], (uint64_t)q, grid, k8 ? 256 : 32, k8 ? 128 : 0, 1);
            }
            if (c_kfd_sync() < 0) die("timeout");
            tm[v] = (now_us() - t0) / ntime;
        }
        printf("q8hc %s M=%u: translated %.2f us, native %.2f us (%.2fx), %.0f -> %.0f GB/s\n", argv[1], M, tm[0],
               tm[1], tm[0] / tm[1], M * rowb / tm[0] / 1e3, M * rowb / tm[1] / 1e3);
    }
    c_kfd_fini();
    printf("%s\n", fails ? "Q8HC TEST FAILED" : (plant ? "Q8HC PLANTS CAUGHT" : "Q8HC TEST PASSED"));
    return fails ? 1 : 0;
}
