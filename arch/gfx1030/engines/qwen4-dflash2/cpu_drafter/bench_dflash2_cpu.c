// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include "dflash2_cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *resolve_bench_model_path(char *dst, size_t dst_sz,
                                            const char *cli_dir, const char *rel) {
    const char *dir = cli_dir;
    if (!dir || !dir[0]) dir = getenv("PLASM_MODEL_DIR");
    if (dir && dir[0]) {
        snprintf(dst, dst_sz, "%s/%s", dir, rel);
        return dst;
    }
    snprintf(dst, dst_sz, "models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "../../../models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "../../../../models/%s", rel);
    if (access(dst, R_OK) == 0) return dst;
    snprintf(dst, dst_sz, "models/%s", rel);
    return dst;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int read_f32_file(const char *path, float *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(buf, sizeof(float), n, f);
    fclose(f);
    return (got == n) ? 0 : -2;
}

static int write_f32_file(const char *path, const float *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(buf, sizeof(float), n, f);
    fclose(f);
    return (put == n) ? 0 : -2;
}

static void compare_vec(const char *label, const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
        double d = fabs(x - y);
        if (d > max_diff) max_diff = d;
        sum_sq += d * d;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    double rel_l2  = sqrt(sum_sq) / (sqrt(nb) + 1e-12);
    printf("  %-26s: cos = %.6f | rel_L2 = %.5f | max_abs = %.5f\n",
           label, cos_sim, rel_l2, max_diff);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench_one_config(const char *q8_path, const char *cb_path,
                             const char *ref_dir, int n_threads,
                             int warmup, int iters, int do_verify) {
    double t_init0 = now_us();
    int rc = df_cpu_init_ex(q8_path, cb_path, n_threads);
    double t_init1 = now_us();
    if (rc != 0) {
        fprintf(stderr, "df_cpu_init_ex(n_threads=%d) failed: %d\n", n_threads, rc);
        exit(1);
    }

    int active_t = df_cpu_num_threads();
    printf("\n=== 9995WX CPU DFlash2 (AVX-512 VNNI Q8_0) | threads = %d (init %.1f ms) ===\n",
           active_t, (t_init1 - t_init0) * 1e-3);

    float *h_out  = (float *)aligned_alloc(64, 7 * 2048 * sizeof(float));
    float *hp_out = (float *)aligned_alloc(64, 7 * 256  * sizeof(float));

    // 1. Numerical verification on L_ctx = 16, B = 8
    if (do_verify && ref_dir && ref_dir[0]) {
        char path[512];
        float *taps16 = (float *)aligned_alloc(64, 16 * 10240 * sizeof(float));
        float *emb8   = (float *)aligned_alloc(64, 8  * 2048  * sizeof(float));
        float *ref_xf = (float *)aligned_alloc(64, 7  * 2048  * sizeof(float));
        float *ref_hp = (float *)aligned_alloc(64, 7  * 256   * sizeof(float));

        snprintf(path, sizeof(path), "%s/taps_ctx.f32", ref_dir);
        int ok1 = read_f32_file(path, taps16, 16 * 10240);
        snprintf(path, sizeof(path), "%s/emb_block.f32", ref_dir);
        int ok2 = read_f32_file(path, emb8, 8 * 2048);

        if (ok1 == 0 && ok2 == 0) {
            df_cpu_reset_kv();
            df_cpu_absorb(taps16, 0, 16);
            df_cpu_forward_b8(emb8, 16, h_out, hp_out);

            printf("[Numerical Parity, L_ctx=16, B=8]\n");
            snprintf(path, sizeof(path), "%s/ref_xf_bf16.f32", ref_dir);
            if (read_f32_file(path, ref_xf, 7 * 2048) == 0)
                compare_vec("x_final vs BF16 ref", h_out, ref_xf, 7 * 2048);

            snprintf(path, sizeof(path), "%s/ref_hp_bf16.f32", ref_dir);
            if (read_f32_file(path, ref_hp, 7 * 256) == 0)
                compare_vec("hp      vs BF16 ref", hp_out, ref_hp, 7 * 256);

            snprintf(path, sizeof(path), "%s/ref_xf_q8.f32", ref_dir);
            if (read_f32_file(path, ref_xf, 7 * 2048) == 0)
                compare_vec("x_final vs Q8_0 deq ref", h_out, ref_xf, 7 * 2048);

            snprintf(path, sizeof(path), "%s/ref_hp_q8.f32", ref_dir);
            if (read_f32_file(path, ref_hp, 7 * 256) == 0)
                compare_vec("hp      vs Q8_0 deq ref", hp_out, ref_hp, 7 * 256);

            snprintf(path, sizeof(path), "%s/gpu_xf.f32", ref_dir);
            if (read_f32_file(path, ref_xf, 7 * 2048) == 0)
                compare_vec("x_final vs GPU R9700", h_out, ref_xf, 7 * 2048);

            snprintf(path, sizeof(path), "%s/gpu_hp.f32", ref_dir);
            if (read_f32_file(path, ref_hp, 7 * 256) == 0)
                compare_vec("hp      vs GPU R9700", hp_out, ref_hp, 7 * 256);

            snprintf(path, sizeof(path), "%s/cpu_xf.f32", ref_dir);
            write_f32_file(path, h_out, 7 * 2048);
            snprintf(path, sizeof(path), "%s/cpu_hp.f32", ref_dir);
            write_f32_file(path, hp_out, 7 * 256);
        } else {
            printf("[Verify skipped: could not load taps_ctx.f32 / emb_block.f32 from %s]\n", ref_dir);
        }

        free(taps16);
        free(emb8);
        free(ref_xf);
        free(ref_hp);
    }

    // 2. Latency Benchmarks
    float *taps8 = (float *)aligned_alloc(64, 8 * 10240 * sizeof(float));
    float *emb8  = (float *)aligned_alloc(64, 8 * 2048  * sizeof(float));
    for (int i = 0; i < 8 * 10240; ++i) taps8[i] = ((float)(i % 97) - 48.0f) * 0.01f;
    for (int i = 0; i < 8 * 2048;  ++i) emb8[i]  = ((float)(i % 53) - 26.0f) * 0.005f;

    double *samples = (double *)malloc((size_t)iters * sizeof(double));

    // 2a. absorb(8)
    df_cpu_reset_kv();
    for (int i = 0; i < warmup; ++i) df_cpu_absorb(taps8, (i * 8) & 1023, 8);
    double sum_abs = 0.0;
    for (int i = 0; i < iters; ++i) {
        double t0 = now_us();
        df_cpu_absorb(taps8, (i * 8) & 1023, 8);
        double dt = now_us() - t0;
        samples[i] = dt;
        sum_abs += dt;
    }
    qsort(samples, (size_t)iters, sizeof(double), cmp_double);
    double abs_med = samples[iters / 2];
    double abs_avg = sum_abs / iters;
    printf("  absorb(8 tokens)           : med = %6.1f us | avg = %6.1f us | min = %6.1f us\n",
           abs_med, abs_avg, samples[0]);

    // 2b. draft_b8 at L_ctx = 64, 512, 2048
    const int ctx_lens[3] = {64, 512, 2048};
    for (int ci = 0; ci < 3; ++ci) {
        int L = ctx_lens[ci];
        df_cpu_reset_kv();
        for (int p = 0; p < L; p += 8) {
            int n = (L - p >= 8) ? 8 : (L - p);
            df_cpu_absorb(taps8, p, n);
        }
        for (int i = 0; i < warmup; ++i) {
            df_cpu_forward_b8(emb8, L, h_out, hp_out);
        }
        double sum_d = 0.0;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_us();
            df_cpu_forward_b8(emb8, L, h_out, hp_out);
            double dt = now_us() - t0;
            samples[i] = dt;
            sum_d += dt;
        }
        qsort(samples, (size_t)iters, sizeof(double), cmp_double);
        printf("  draft_b8 (L_ctx = %4d)    : med = %6.1f us | avg = %6.1f us | min = %6.1f us\n",
               L, samples[iters / 2], sum_d / iters, samples[0]);
    }

    // 2c. CandidateSelector bigram walk (if codebooks loaded)
    if (cb_path && cb_path[0]) {
        int32_t top16_ids[7 * 16];
        float   top16_logits[7 * 16];
        int32_t draft_out[7];
        for (int i = 0; i < 7 * 16; ++i) {
            top16_ids[i]    = (i * 1973 + 42) % DF_CPU_VOCAB_SIZE;
            top16_logits[i] = 10.0f - (float)(i % 16) * 0.25f;
        }
        for (int i = 0; i < warmup; ++i) {
            df_cpu_select_tokens(hp_out, top16_ids, top16_logits, 1000, draft_out);
        }
        double sum_sel = 0.0;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_us();
            df_cpu_select_tokens(hp_out, top16_ids, top16_logits, 1000, draft_out);
            double dt = now_us() - t0;
            samples[i] = dt;
            sum_sel += dt;
        }
        qsort(samples, (size_t)iters, sizeof(double), cmp_double);
        printf("  select_tokens (7x16x256)   : med = %6.2f us | avg = %6.2f us | out[0]=%d\n",
               samples[iters / 2], sum_sel / iters, draft_out[0]);
    }

    free(samples);
    free(taps8);
    free(emb8);
    free(h_out);
    free(hp_out);
    df_cpu_free();
}

int main(int argc, char **argv) {
    char q8_buf[512];
    char cb_buf[512];
    const char *q8_path = getenv("DF_Q8_PATH");
    const char *cb_path = getenv("DF_CB_PATH");
    const char *model_dir = NULL;
    const char *ref_dir = "/tmp/df2_cpu_ref";
    int threads_list[16] = {32, 48, 64, 96};
    int n_thread_cfgs = 4;
    int warmup = 15;
    int iters  = 60;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--q8") == 0 && i + 1 < argc) {
            q8_path = argv[++i];
        } else if (strcmp(argv[i], "--codebooks") == 0 && i + 1 < argc) {
            cb_path = argv[++i];
        } else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "--ref-dir") == 0 && i + 1 < argc) {
            ref_dir = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_thread_cfgs = 0;
            char *s = strdup(argv[++i]);
            char *tok = strtok(s, ",");
            while (tok && n_thread_cfgs < 16) {
                threads_list[n_thread_cfgs++] = atoi(tok);
                tok = strtok(NULL, ",");
            }
            free(s);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        }
    }

    if (!q8_path || !q8_path[0]) {
        q8_path = resolve_bench_model_path(q8_buf, sizeof(q8_buf), model_dir,
                                           "qwen4-dflash2/dflash2_q8_0.bin");
    }
    if (!cb_path || !cb_path[0]) {
        cb_path = resolve_bench_model_path(cb_buf, sizeof(cb_buf), model_dir,
                                           "qwen4-dflash2/dflash2_codebooks.bin");
    }

    for (int i = 0; i < n_thread_cfgs; ++i) {
        bench_one_config(q8_path, cb_path, ref_dir, threads_list[i], warmup, iters, (i == 0));
    }

    return 0;
}
