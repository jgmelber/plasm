/* arch/gfx1151/tests/qwen4ctx/gpu_test_gdnwy.c - GPU test of the chunked (WY/UT) gated delta rule
 * (pf_gdn_prep + pf_gdn_chunk, engines/qwen4ctx/gen_pf_gdn.py) against float64 and against the token-serial
 * pf_gdn_scan it replaces, on a Halo.
 * Both paths get the same numbers: QKVZ values are f16-representable (the new path may read them as f16 rows,
 * --h16), the conv state is carried on the host between calls (pf_conv_c mode 1's copy), and every case starts
 * from the same GDN state. A case is a token count n or a sequence of prefill calls "a+b+..." (state carry).
 * Reported per case and path: final GDN state error vs float64 (max |d| / max |ref| and l2), Q8_1 blocks whose
 * dequantised values are more than half a quantisation step from the float64 output, the largest error in steps.
 * PASS: no bad blocks on either path and new state l2 error <= 2x the old one (+1e-7, pf_gpu_check's bound).
 * --plant 1 adds 0.25 to P[0][0] of v-head 7's first chunk record after pf_gdn_prep; --plant 2 adds 0.01 to one
 * state value before the new path; each must be reported (PLANT CAUGHT).
 * --time N: us per call sequence for each path (scan; prep + chunk), N repetitions, after the checked run.
 * Usage: gpu_test_gdnwy <pf_gdn_scan.bin> <pf_gdn_prep.bin> <pf_gdn_chunk.bin> [--h16] [--plant K] [--time N]
 *        [case ...] */
#define _POSIX_C_SOURCE 199309L
#include "qsa_gpu.h"
#include <math.h>
#include <time.h>

void c_kfd_enqueue(uint64_t desc, uint64_t ka, uint32_t grid_x, uint32_t block_x, uint32_t lds, uint32_t bar);
int64_t c_kfd_sync(void);

#define NMAX 8192
#define SN (32 * 128 * 128)
#define REC 0x2200 /* gen_pf_gdn.py REC */
#define R_PH 0x1000
#define SC_P 256.0f
#define QW 12288

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static inline float f16r(float x) { return f16_to_f32(f32_to_f16(x)); }
static inline double sg(double x) { return 1.0 / (1.0 + exp(-x)); }

/* inputs */
static float *qkvz, *ba, *cs0, *cw, *dt, *sa, *nrm, *S0;
static uint16_t *qkvz16;
/* float64 reference: conv + recurrence over all rows; y [n][4096], S [32][128][128] */
static void ref64(int n, double *S, double *y) {
    double cs[3][8192];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 8192; c++) cs[r][c] = cs0[r * 8192 + c];
    static double cv[8192];
    for (int i = 0; i < SN; i++) S[i] = S0[i];
    for (int t = 0; t < n; t++) {
        const float *row = qkvz + (size_t)t * QW;
        for (int c = 0; c < 8192; c++) {
            double v = cw[c * 4] * cs[0][c] + cw[c * 4 + 1] * cs[1][c] + cw[c * 4 + 2] * cs[2][c] + cw[c * 4 + 3] * (double)row[c];
            cv[c] = v * sg(v);
            cs[0][c] = cs[1][c]; cs[1][c] = cs[2][c]; cs[2][c] = row[c];
        }
        for (int hv = 0; hv < 32; hv++) {
            int hk = hv & 15;
            double q[128], k[128], kv[128], o[128], sq = 0, sk = 0;
            for (int i = 0; i < 128; i++) { q[i] = cv[hk * 128 + i]; k[i] = cv[2048 + hk * 128 + i]; sq += q[i] * q[i]; sk += k[i] * k[i]; }
            double rq = 1.0 / sqrt(sq + 1e-6) / sqrt(128.0), rk = 1.0 / sqrt(sk + 1e-6);
            for (int i = 0; i < 128; i++) { q[i] *= rq; k[i] *= rk; }
            double x = (double)ba[(size_t)t * 64 + 32 + hv] + dt[hv];
            double sp = x > 20.0 ? x : log1p(exp(x));
            double g = exp((double)sa[hv] * sp), b = sg(ba[(size_t)t * 64 + hv]);
            double *Sh = S + (size_t)hv * 16384;
            for (int j = 0; j < 128; j++) {
                double a = 0;
                for (int i = 0; i < 128; i++) a += Sh[i * 128 + j] * k[i];
                kv[j] = a;
            }
            for (int j = 0; j < 128; j++) {
                double d = (cv[4096 + hv * 128 + j] - g * kv[j]) * b, a = 0;
                for (int i = 0; i < 128; i++) {
                    double s = Sh[i * 128 + j] * g + k[i] * d;
                    Sh[i * 128 + j] = s;
                    a += s * q[i];
                }
                o[j] = a;
            }
            double ss = 0;
            for (int j = 0; j < 128; j++) ss += o[j] * o[j];
            double r = 1.0 / sqrt(ss / 128.0 + 1e-6);
            for (int j = 0; j < 128; j++)
                y[(size_t)t * 4096 + hv * 128 + j] = o[j] * r * nrm[j] * sg(row[8192 + hv * 128 + j]);
        }
    }
}

typedef struct { double smax, sl2, qmax; long bad; } err_t;
static err_t check(int n, const float *S, const uint8_t *out, const double *Sr, const double *y) {
    err_t e = {0, 0, 0, 0};
    double dm = 0, rm = 0, d2 = 0, r2 = 0;
    for (int i = 0; i < SN; i++) {
        double d = fabs(S[i] - Sr[i]);
        if (d > dm || d != d) dm = d != d ? INFINITY : d;
        if (fabs(Sr[i]) > rm) rm = fabs(Sr[i]);
        d2 += d * d; r2 += Sr[i] * Sr[i];
    }
    e.smax = dm / rm; e.sl2 = sqrt(d2 / r2);
    for (int t = 0; t < n; t++)
        for (int b = 0; b < 128; b++) {
            const uint8_t *blk = out + (size_t)t * 5120 + b * 40;
            float d; memcpy(&d, blk, 4);
            const double *ref = y + (size_t)t * 4096 + b * 32;
            double am = 0, em = 0;
            for (int i = 0; i < 32; i++) if (fabs(ref[i]) > am) am = fabs(ref[i]);
            double step = am / 127.0;
            for (int i = 0; i < 32; i++) {
                double err = fabs((int8_t)blk[8 + i] * (double)d - ref[i]);
                if (err > em || err != err) em = err != err ? INFINITY : err;
            }
            double st = step > 0 ? em / step : (em > 0 ? INFINITY : 0);
            if (st > e.qmax) e.qmax = st;
            if (em > 0.5 * step * (1 + 2e-3) + 1e-7) e.bad++;
        }
    return e;
}

static void conv_carry(float *cs, int t0, int nc) {
    /* conv state <- the last 3 conv input rows (pf_conv_c mode 1), rows before t0 + nc - 3 from the old state */
    float nw[3][8192];
    for (int k = 0; k < 3; k++) {
        int idx = nc - 3 + k;
        for (int c = 0; c < 8192; c++) nw[k][c] = idx >= 0 ? qkvz[(size_t)(t0 + idx) * QW + c] : cs[(nc + k) * 8192 + c];
    }
    memcpy(cs, nw, sizeof nw);
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: gpu_test_gdnwy <pf_gdn_scan.bin> <pf_gdn_prep.bin> <pf_gdn_chunk.bin> [--h16] [--plant K] [--time N] [case ...]");
    int h16 = 0, plant = 0, ntime = 0, a = 4;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "--h16")) h16 = 1;
        else if (!strcmp(argv[a], "--plant") && a + 1 < argc) plant = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--time") && a + 1 < argc) ntime = atoi(argv[++a]);
        else die("bad option");
    }
    static const char *defn[] = {"1", "2", "5", "16", "31", "32", "33", "37+13", "63", "64", "100", "1000",
                                 "1024", "1000+24+1024", "2048", "4096"};
    const char **cases = (const char **)argv + a;
    int nn = argc - a;
    if (!nn) { cases = defn; nn = (int)(sizeof defn / sizeof *defn); }
    gpu_init();
    uint64_t kscan = gpu_blob(argv[1]), kprep = gpu_blob(argv[2]), kchunk = gpu_blob(argv[3]);
    uint32_t lds_scan = *(uint32_t *)kscan, lds_prep = *(uint32_t *)kprep, lds_chunk = *(uint32_t *)kchunk;
    const uint64_t rows = NMAX + 32;
    qkvz = gpu_buf(rows * QW * 4); qkvz16 = gpu_buf(rows * QW * 2); ba = gpu_buf(rows * 256);
    cs0 = malloc(3 * 8192 * 4); cw = gpu_buf(8192 * 16); dt = gpu_buf(256); sa = gpu_buf(256); nrm = gpu_buf(512);
    S0 = malloc(SN * 4);
    float *St[2] = {gpu_buf(SN * 4), gpu_buf(SN * 4)}, *cst[2] = {gpu_buf(3 * 32768), gpu_buf(3 * 32768)};
    uint8_t *out[2] = {gpu_buf(rows * 5120), gpu_buf(rows * 5120)}, *rec = gpu_buf((rows / 32 + 1) * 32 * REC);
    uint8_t *ka = gpu_kernarg();
    double *Sr = malloc(SN * 8), *y = malloc(rows * 4096 * 8);
    for (int i = 0; i < 32; i++) { dt[i] = rng_f(-1.f, 1.f); sa[i] = -rng_f(0.05f, 1.f); }
    for (int i = 0; i < 128; i++) nrm[i] = rng_f(0.5f, 1.5f);
    for (int i = 0; i < 8192 * 4; i++) cw[i] = rng_f(-0.5f, 0.5f);
    int fails = 0;
    for (int ci = 0; ci < nn; ci++) {
        int calls[64], ncall = 0, n = 0;
        for (const char *p = cases[ci]; *p;) {
            int v = (int)strtol(p, (char **)&p, 10);
            if (v < 1 || ncall == 64) die("bad case");
            calls[ncall++] = v; n += v;
            if (*p == '+') p++;
            else if (*p) die("bad case");
        }
        if (n > NMAX) die("case too long");
        uint64_t nr = (uint64_t)n + 32;
        for (uint64_t i = 0; i < nr * QW; i++) { float v = f16r(rng_f(-1.5f, 1.5f)); qkvz[i] = v; qkvz16[i] = f32_to_f16(v); }
        for (uint64_t i = 0; i < nr * 64; i++) ba[i] = rng_f(-2.f, 2.f);
        for (int i = 0; i < 3 * 8192; i++) cs0[i] = rng_f(-1.f, 1.f);
        for (int i = 0; i < SN; i++) S0[i] = rng_f(-0.05f, 0.05f);
        ref64(n, Sr, y);
        double tm[2] = {0, 0}, tprep = 0;
        for (int rep = 0; rep < 1 + (ntime ? 1 : 0); rep++) {
            int timing = rep > 0;
            for (int v = 0; v < 2; v++) {
                double tsum = 0;
                for (int it = 0; it < (timing ? ntime : 1); it++) {
                    memcpy(St[v], S0, SN * 4);
                    memcpy(cst[v], cs0, 3 * 32768);
                    if (!timing) memset(out[v], 0xA5, rows * 5120);
                    if (v == 1 && plant == 2 && !timing) St[1][7 * 16384 + 1000] += 0.01f;
                    int t0 = 0;
                    for (int c = 0; c < ncall; c++) {
                        uint32_t nc = (uint32_t)calls[c];
                        uint64_t *q;
                        uint8_t *k0 = ka + 512 * (2 * c % 64), *k1 = k0 + 256;
                        double ts = now_us();
                        if (!v) {
                            q = (uint64_t *)k0;
                            q[0] = (uint64_t)(out[0] + (size_t)t0 * 5120); q[1] = (uint64_t)(qkvz + (size_t)t0 * QW);
                            q[2] = q[1] + 32768; q[3] = (uint64_t)(ba + (size_t)t0 * 64); q[4] = (uint64_t)St[0];
                            q[5] = (uint64_t)dt; q[6] = (uint64_t)sa; q[7] = (uint64_t)nrm;
                            memcpy(k0 + 0x40, &nc, 4);
                            q[9] = (uint64_t)cst[0]; q[10] = (uint64_t)cw;
                            c_kfd_enqueue(kscan, (uint64_t)k0, 32 * 128, 128, lds_scan, 1);
                        } else {
                            uint64_t rows_va = h16 ? (uint64_t)(qkvz16 + (size_t)t0 * QW) : (uint64_t)(qkvz + (size_t)t0 * QW);
                            q = (uint64_t *)k0;
                            q[0] = (uint64_t)rec; q[1] = rows_va; q[2] = (uint64_t)(ba + (size_t)t0 * 64);
                            q[3] = (uint64_t)cst[1]; q[4] = (uint64_t)cw; q[5] = (uint64_t)dt; q[6] = (uint64_t)sa;
                            memcpy(k0 + 0x38, &nc, 4);
                            q = (uint64_t *)k1;
                            q[0] = (uint64_t)(out[1] + (size_t)t0 * 5120); q[1] = rows_va; q[2] = (uint64_t)rec;
                            q[3] = (uint64_t)St[1]; q[4] = (uint64_t)cst[1]; q[5] = (uint64_t)cw; q[6] = (uint64_t)nrm;
                            memcpy(k1 + 0x38, &nc, 4);
                            c_kfd_enqueue(kprep, (uint64_t)k0, 16 * ((nc + 31) / 32) * 128, 128, lds_prep, 1);
                            if (timing) {
                                if (c_kfd_sync() < 0) die("timeout");
                                tprep += now_us() - ts;
                            }
                            if (plant == 1 && !timing && c == 0) {
                                if (c_kfd_sync() < 0) die("timeout");
                                uint16_t *ph = (uint16_t *)(rec + 7 * REC + R_PH);
                                ph[0] = f32_to_f16(f16_to_f32(ph[0]) + 0.25f * SC_P);
                            }
                            c_kfd_enqueue(kchunk, (uint64_t)k1, 32 * 256, 256, lds_chunk, 1);
                        }
                        if (c_kfd_sync() < 0) die("timeout");
                        tsum += now_us() - ts;
                        conv_carry(cst[v], t0, (int)nc);
                        t0 += (int)nc;
                    }
                }
                if (timing) tm[v] = tsum / ntime;
            }
        }
        err_t eo = check(n, St[0], out[0], Sr, y), en = check(n, St[1], out[1], Sr, y);
        int bad = eo.bad || en.bad || !(en.sl2 <= 2 * eo.sl2 + 1e-7);
        printf("gdnwy %-14s old: state max %.3g l2 %.3g, Q8 bad %ld (max %.3f steps) | new: state max %.3g l2 %.3g, "
               "Q8 bad %ld (max %.3f) | l2 new/old %.2f -> %s",
               cases[ci], eo.smax, eo.sl2, eo.bad, eo.qmax, en.smax, en.sl2, en.bad, en.qmax, en.sl2 / eo.sl2,
               plant ? (bad ? "PLANT CAUGHT" : "PLANT MISSED") : (bad ? "FAIL" : "PASS"));
        if (ntime) printf(" | scan %.1f us, prep+chunk %.1f us (prep %.1f) (%.2fx)", tm[0], tm[1], tprep / ntime, tm[0] / tm[1]);
        printf("\n");
        fflush(stdout);
        fails += plant ? !bad : bad;
    }
    c_kfd_fini();
    printf("%s\n", fails ? "GDNWY TEST FAILED" : (plant ? "GDNWY PLANTS CAUGHT" : "GDNWY TEST PASSED"));
    return fails ? 1 : 0;
}
