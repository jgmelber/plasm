/* arch/gfx1151/tests/qwen4ctx/gpu_test_gdnscan.c - A/B GPU test of pf_gdn_scan (engines/qwen4ctx/gen_pf.py) on a
 * Halo. Old path: pf_conv_c mode 0 (QKVZ rows -> qkv_conv rows) + an earlier pf_gdn_scan blob that reads qkv_conv
 * (72-byte kernarg). New path: the pf_gdn_scan that convolves the QKVZ rows itself (88-byte kernarg). Both carry
 * their own copy of the conv state with pf_conv_c mode 1 after each chunk. Every output byte, GDN state word and
 * conv state word must be equal. --time N: us per chunk of each path (conv + scan vs scan).
 * Usage: gpu_test_gdnscan <old_scan.bin> <new_scan.bin> <pf_conv_c.bin> [--h16] [--plant] [--time N] [n ...]
 * --h16: old = the f32-input pf_gdn_scan (88-byte kernarg) on QKVZ values that are exact f16 numbers, new =
 * pf_gdn_scan_h on the same values stored as f16 rows (24576 B), conv state carried by mode 1 / mode 2.
 * The arithmetic is checked against float64 and Plasm's decode kernels by run_halo.sh harness; this pins a schedule
 * change to the same bits. --plant changes one GDN state value before the new path's run. */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define GDN_LDS 33280
#define NMAX 1024
#define SN (32 * 128 * 128)

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(int argc, char **argv) {
    
    if (argc < 4) die("usage: gpu_test_gdnscan <old_scan.bin> <new_scan.bin> <pf_conv_c.bin> [--plant] [--time N] [n ...]");
    int plant = 0, ntime = 0, a = 4, h16 = 0;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--plant")) plant = 1;
        else if (!strcmp(argv[a], "--h16")) h16 = 1;
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defn[] = {"1", "2", "5", "16", "37", "1024", "1000", "13"};
    const char **ns = (const char **)argv + a;
    int nn = argc - a;
    if (!nn) { ns = defn; nn = (int)(sizeof defn / sizeof *defn); }
    gpu_init();
    uint64_t kold = gpu_blob(argv[1]), knew = gpu_blob(argv[2]), kconv = gpu_blob(argv[3]);
    const uint64_t rows = NMAX + 16;
    float *qkvz = gpu_buf(rows * 49152), *qkv = gpu_buf(rows * 32768), *ba = gpu_buf(rows * 256);
    uint16_t *qkvzh = gpu_buf(rows * 24576);
    float *dt = gpu_buf(256), *sa = gpu_buf(256), *sn = gpu_buf(512), *cw = gpu_buf(8192 * 16);
    float *st[2] = {gpu_buf(SN * 4), gpu_buf(SN * 4)}, *cs[2] = {gpu_buf(3 * 32768), gpu_buf(3 * 32768)};
    float *sv[2] = {gpu_buf(SN * 4), gpu_buf(SN * 4)}, *csv[2] = {gpu_buf(3 * 32768), gpu_buf(3 * 32768)};
    uint8_t *out[2] = {gpu_buf(rows * 5120), gpu_buf(rows * 5120)};
    uint8_t *ka = gpu_kernarg();
    for (int i = 0; i < 32; i++) { dt[i] = rng_f(-1.f, 1.f); sa[i] = -rng_f(0.05f, 1.f); }
    for (int i = 0; i < 128; i++) sn[i] = rng_f(0.5f, 1.5f);
    for (int i = 0; i < 8192 * 4; i++) cw[i] = rng_f(-0.5f, 0.5f);
    for (int i = 0; i < SN; i++) st[0][i] = st[1][i] = rng_f(-0.05f, 0.05f);
    for (int i = 0; i < 3 * 8192; i++) cs[0][i] = cs[1][i] = rng_f(-1.f, 1.f);
    int fails = 0;
    /* path v into kernarg slots 8v.. : old = conv mode 0, scan(old ABI), conv mode 1; new = scan, conv mode 1 */
    for (int ci = 0; ci < nn; ci++) {
        uint32_t n = (uint32_t)atoi(ns[ci]), m0 = 0, m1 = 1, m2 = 2;
        if (n < 1 || n > NMAX) die("bad n");
        for (uint64_t i = 0; i < rows * 12288; i++) {
            qkvz[i] = rng_f(-1.5f, 1.5f);
            if (h16) { qkvzh[i] = f32_to_f16(qkvz[i]); qkvz[i] = f16_to_f32(qkvzh[i]); }
        }
        for (uint64_t i = 0; i < rows * 64; i++) ba[i] = rng_f(-2.f, 2.f);
        double t[2] = {0, 0};
        for (int rep = 0; rep < 1 + (ntime ? 3 : 0); rep++) {
            for (int v = 0; v < 2; v++) {
                int timing = rep > 0;
                float *S = timing ? sv[v] : st[v], *CS = timing ? csv[v] : cs[v];
                if (timing) { memcpy(sv[v], st[v], SN * 4); memcpy(csv[v], cs[v], 3 * 32768); }
                uint8_t *kc0 = ka + 1024 * v, *ks = kc0 + 128, *kc1 = kc0 + 256;
                uint64_t *q;
                q = (uint64_t *)kc0; q[0] = (uint64_t)qkv; q[1] = (uint64_t)qkvz; q[2] = (uint64_t)CS; q[3] = (uint64_t)cw;
                memcpy(kc0 + 0x20, &n, 4); memcpy(kc0 + 0x24, &m0, 4);
                memcpy(kc1, kc0, 0x20); memcpy(kc1 + 0x20, &n, 4); memcpy(kc1 + 0x24, h16 && v ? &m2 : &m1, 4);
                if (h16 && v) ((uint64_t *)kc1)[1] = (uint64_t)qkvzh;
                q = (uint64_t *)ks;
                q[0] = (uint64_t)out[v]; q[1] = v || h16 ? (uint64_t)qkvz : (uint64_t)qkv; q[2] = (uint64_t)qkvz + 32768;
                if (h16 && v) { q[1] = (uint64_t)qkvzh; q[2] = (uint64_t)qkvzh + 16384; }
                q[3] = (uint64_t)ba; q[4] = (uint64_t)S; q[5] = (uint64_t)dt; q[6] = (uint64_t)sa; q[7] = (uint64_t)sn;
                memcpy(ks + 0x40, &n, 4);
                q[9] = (uint64_t)CS; q[10] = (uint64_t)cw;
                if (!timing) {
                    memset(out[v], 0xA5, rows * 5120);
                    if (plant && v == 1) st[1][12345] += 0.01f;
                }
                double t0 = now_us();
                for (int it = 0; it < (timing ? ntime : 1); it++) {
                    if (!v && !h16) c_kfd_enqueue(kconv, (uint64_t)kc0, n * 2048, 256, 0, 1);
                    c_kfd_enqueue(v ? knew : kold, (uint64_t)ks, 32 * 128, 128, GDN_LDS, 1);
                    if (!timing) c_kfd_enqueue(kconv, (uint64_t)kc1, 2048, 256, 0, 1);
                }
                if (c_kfd_sync() < 0) die("timeout");
                if (timing) t[v] += (now_us() - t0) / ntime / 3;
            }
        }
        long dout = 0, dst = 0, dcs = 0;
        for (uint64_t i = 0; i < (uint64_t)n * 5120; i++) dout += out[0][i] != out[1][i];
        for (int i = 0; i < SN; i++) dst += memcmp(&st[0][i], &st[1][i], 4) != 0;
        for (int i = 0; i < 3 * 8192; i++) dcs += memcmp(&cs[0][i], &cs[1][i], 4) != 0;
        int bad = dout || dst || dcs;
        printf("gdnscan n=%-5u out bytes differing %ld, state words %ld, conv state words %ld -> %s", n, dout, dst, dcs,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (ntime) printf("  | conv + old scan %.1f us, fused scan %.1f us (%.2fx)", t[0], t[1], t[0] / t[1]);
        printf("\n");
        fails += plant ? !bad : bad;
        if (plant || bad) { memcpy(st[1], st[0], SN * 4); memcpy(cs[1], cs[0], 3 * 32768); }
    }
    c_kfd_fini();
    printf("%s\n", fails ? "GDNSCAN TEST FAILED" : (plant ? "GDNSCAN PLANTS CAUGHT" : "GDNSCAN TEST PASSED"));
    return fails ? 1 : 0;
}
