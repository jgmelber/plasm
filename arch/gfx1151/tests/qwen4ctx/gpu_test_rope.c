// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* gpu_test_rope.c - GPU test of k_qsa_qk_rope and k_qsa_iprep (Halo only; checker: check_rope.py).
 * Usage: gpu_test_rope <blob dir> <dump out> <p0> <nrows> [trig]
 * One launch of each kernel for rows p0 .. p0+nrows-1 with seeded random inputs. The caches are small
 * buffers addressed through a base pointer shifted by the first position, so p0 up to 2^20 needs no
 * large allocation. IK rows p_lo .. p0-1 (p_lo = max(0, p0-3)) hold earlier raw keys (random f16); the
 * launch's own IK rows start as f16 NaN, so a pooling read of them from global memory shows up as NaN.
 * IP starts as f16 NaN (0x7E00): blocks the launch must not pool have to stay NaN.
 * trig: q dims 32..63 are 0, so the rope outputs are x0*cos and x0*sin (the checker measures the
 * hardware cos/sin of the reduced angle). */
#include "qsa_gpu.h"

int main(int argc, char **argv) {
    if (argc < 5) die("usage: gpu_test_rope <blob dir> <dump> <p0> <nrows> [trig]");
    uint32_t p0 = (uint32_t)strtoul(argv[3], 0, 0), nrows = (uint32_t)strtoul(argv[4], 0, 0);
    uint32_t trig = argc > 5 && !strcmp(argv[5], "trig");
    if (nrows < 1 || nrows > 8) die("nrows 1..8");
    rng_s ^= (uint64_t)p0 * 0x100000001B3ull + nrows * 7919u + trig;
    char path[1024];
    gpu_init();
    snprintf(path, sizeof path, "%s/k_qsa_qk_rope.bin", argv[1]);
    uint64_t k_qr = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_qsa_iprep.bin", argv[1]);
    uint64_t k_ip = gpu_blob(path);

    uint32_t p_lo = p0 >= 3 ? p0 - 3 : 0, jlo = p_lo >> 2, jhi = (p0 + nrows - 1) >> 2, nblk = jhi - jlo + 1;
    uint32_t nik = p0 + nrows - p_lo;
    float *qfull = gpu_buf(nrows * 8192 * 4), *kin = gpu_buf(nrows * 512 * 4), *vin = gpu_buf(nrows * 512 * 4);
    float *qn = gpu_buf(256 * 4), *kn = gpu_buf(256 * 4);
    float *qout = gpu_buf(nrows * 4096 * 4), *gout = gpu_buf(nrows * 4096 * 4);
    float *kc = gpu_buf(nrows * 512 * 4), *vc = gpu_buf(nrows * 512 * 4);
    float *iqk = gpu_buf(nrows * 640 * 4), *iqn = gpu_buf(128 * 4), *ikn = gpu_buf(128 * 4);
    float *iqo = gpu_buf(nrows * 512 * 4);
    uint16_t *ik = gpu_buf(nik * 256), *ip = gpu_buf(nblk * 256);
    uint32_t *ka = gpu_kernarg();

    for (uint32_t i = 0; i < nrows * 8192; i++) qfull[i] = rng_f(-2.f, 2.f);
    for (uint32_t i = 0; i < nrows * 512; i++) { kin[i] = rng_f(-2.f, 2.f); vin[i] = rng_f(-2.f, 2.f); }
    for (uint32_t i = 0; i < 256; i++) { qn[i] = rng_f(0.5f, 1.5f); kn[i] = rng_f(0.5f, 1.5f); }
    for (uint32_t i = 0; i < nrows * 640; i++) iqk[i] = rng_f(-3.f, 3.f);
    for (uint32_t i = 0; i < 128; i++) { iqn[i] = rng_f(0.5f, 1.5f); ikn[i] = rng_f(0.5f, 1.5f); }
    if (trig) {
        for (uint32_t r = 0; r < nrows; r++) {
            for (uint32_t h = 0; h < 16; h++) for (uint32_t d = 32; d < 64; d++) qfull[r * 8192 + h * 512 + d] = 0.f;
            for (uint32_t h = 0; h < 4; h++) for (uint32_t d = 32; d < 64; d++) iqk[r * 640 + h * 128 + d] = 0.f;
        }
    }
    for (uint32_t p = p_lo; p < p0; p++)
        for (uint32_t d = 0; d < 128; d++) ik[(p - p_lo) * 128 + d] = f32_to_f16(rng_f(-3.f, 3.f));
    for (uint32_t p = p0; p < p0 + nrows; p++)
        for (uint32_t d = 0; d < 128; d++) ik[(p - p_lo) * 128 + d] = 0x7E00;
    for (uint32_t i = 0; i < nblk * 128; i++) ip[i] = 0x7E00;

    /* k_qsa_qk_rope kernarg (KA_QR_*) */
    uint64_t *a = (uint64_t *)ka;
    a[0] = (uint64_t)qout; a[1] = (uint64_t)gout; a[2] = (uint64_t)qfull; a[3] = (uint64_t)kin; a[4] = (uint64_t)vin;
    a[5] = (uint64_t)kc - (uint64_t)p0 * 2048u; a[6] = (uint64_t)vc - (uint64_t)p0 * 2048u;
    a[7] = (uint64_t)qn; a[8] = (uint64_t)kn; ka[18] = p0; ka[19] = nrows;
    gpu_run(k_qr, ka, nrows * 18 * 32, 32, 0);
    /* k_qsa_iprep kernarg (KA_IP_*) at +256 */
    uint32_t *kb = ka + 64;
    uint64_t *b = (uint64_t *)kb;
    b[0] = (uint64_t)iqk; b[1] = (uint64_t)iqo; b[2] = (uint64_t)ik - (uint64_t)p_lo * 256u;
    b[3] = (uint64_t)ip - (uint64_t)jlo * 256u; b[4] = (uint64_t)iqn; b[5] = (uint64_t)ikn; kb[12] = p0; kb[13] = nrows;
    gpu_run(k_ip, kb, 256, 256, 4096);

    uint32_t prm[6] = {p0, nrows, trig, p_lo, jlo, nblk};
    FILE *f = dump_open(argv[2]);
    dump_sec(f, "params", prm, sizeof prm);
    dump_sec(f, "qfull", qfull, nrows * 8192 * 4); dump_sec(f, "kin", kin, nrows * 512 * 4);
    dump_sec(f, "vin", vin, nrows * 512 * 4); dump_sec(f, "qn", qn, 256 * 4); dump_sec(f, "kn", kn, 256 * 4);
    dump_sec(f, "qout", qout, nrows * 4096 * 4); dump_sec(f, "gout", gout, nrows * 4096 * 4);
    dump_sec(f, "kc", kc, nrows * 512 * 4); dump_sec(f, "vc", vc, nrows * 512 * 4);
    dump_sec(f, "iqk", iqk, nrows * 640 * 4); dump_sec(f, "iqn", iqn, 128 * 4); dump_sec(f, "ikn", ikn, 128 * 4);
    dump_sec(f, "iqo", iqo, nrows * 512 * 4); dump_sec(f, "ik", ik, nik * 256); dump_sec(f, "ip", ip, nblk * 256);
    fclose(f);
    c_kfd_fini();
    printf("gpu_test_rope p0 %u nrows %u%s: done\n", p0, nrows, trig ? " trig" : "");
    return 0;
}
