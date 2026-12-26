/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * CPU test of ergo_lm_dense: calls the real cb_disp_gemm_bf16_opt with the runtime stubbed and checks
 * what it enqueues. An LM head of 17..48 rows must become one k_cb_lmhead_m48_ergo dispatch, one of
 * 49..96 rows one k_cb_lmhead_m96_ergo dispatch, a larger one one ergo_dense_lmhead dispatch; a smaller
 * one and every other shape must enqueue the same bytes with and without the switch.
 *   cc -O2 -no-pie -Wl,--unresolved-symbols=ignore-all test_lm_dense_dispatch.c ergo_batch.o */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* CbGpuWs (ergo_batch.asm): qwords a GPU and the fields the function reads */
enum { WS_Q = 28, WS_KERNARGS = 23, WS_PART = 25, WS_DONE = 26, GPUS = 4 };
/* m48, m96, dense: place of the image from the end of the table, block, workgroups, LDS */
static const uint32_t launch[3][4] = { { 3, 64, 512, 126720 }, { 2, 256, 256, 202752 }, { 1, 128, 512, 147424 } };
typedef struct { int g; uint64_t kern; uint32_t grid, block, lds; uint8_t ka[96]; } Disp;

extern void cb_disp_gemm_bf16_opt(int g, void *C, const void *A, const void *B, uint32_t M, uint32_t N, uint64_t K, uint64_t bf16);
extern uint32_t ergo_lm_dense, cb_kern_count;
extern uint64_t cb_ws[], cb_kern_va[];
uint32_t g_n_gpus = GPUS;

static Disp d[8];
static int n, bad;
#define CHECK(c) do { if (!(c)) { bad++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

__attribute__((force_align_arg_pointer))
int64_t kfd_mgpu_enqueue(int g, uint64_t kern, const void *ka, uint32_t grid, uint32_t block, uint32_t lds)
{
    d[n] = (Disp){ g, kern, grid, block, lds, { 0 } };
    memcpy(d[n++].ka, ka, 96);
    return 0;
}

static int call(int on, int g, uint32_t M, uint32_t N, uint32_t K, uint32_t bf, Disp *out)
{
    for (int i = 0; i < GPUS; i++) {
        memset((void *)cb_ws[i * WS_Q + WS_KERNARGS], 0, 4096);
        cb_ws[i * WS_Q + WS_KERNARGS + 1] = 0;
    }
    n = 0;
    ergo_lm_dense = on;
    cb_disp_gemm_bf16_opt(g, (void *)0x111000, (void *)0x222000, (void *)0x333000, M, N, K, bf);
    memcpy(out, d, sizeof d);
    return n;
}

int main(void)
{
    static const uint32_t rows[] = { 1, 7, 8, 16, 17, 42, 48, 49, 64, 70, 84, 96, 97, 98, 127, 128, 129, 192, 224, 256, 448, 512, 2048 };
    static const uint32_t other[][3] = {                /* N, K, bf16 */
        { 65536, 8192, 1 }, { 65536, 4096, 0 }, { 2304, 8192, 0 }, { 8192, 2048, 1 }, { 8192, 4096, 1 }, { 1280, 8192, 0 } };
    Disp a[8], b[8];
    for (uint32_t i = 0; i < GPUS * cb_kern_count; i++) cb_kern_va[i] = 0x1000000 + i;
    for (int g = 0; g < GPUS; g++) {
        cb_ws[g * WS_Q + WS_KERNARGS] = (uint64_t)calloc(1, 4096);
        cb_ws[g * WS_Q + WS_PART] = 0x444000;
        cb_ws[g * WS_Q + WS_DONE] = 0x555000;
    }
    for (int g = 0; g < GPUS; g++)
        for (unsigned i = 0; i < sizeof rows / sizeof *rows; i++) {
            uint32_t M = rows[i];
            int k = call(0, g, M, 65536, 8192, 0, b);
            CHECK(call(1, g, M, 65536, 8192, 0, a) == (M > 16 ? 1 : k) && k >= 1);
            if (M <= 16) { CHECK(!memcmp(a, b, k * sizeof *a)); continue; }
            const uint32_t *l = launch[M <= 48 ? 0 : M <= 96 ? 1 : 2];
            CHECK(a[0].g == g && a[0].kern == 0x1000000 + (uint64_t)(g + 1) * cb_kern_count - l[0] && b[0].kern != a[0].kern);
            CHECK(a[0].block == l[1] && a[0].grid == (M <= 96 ? 1 : (M + 127) / 128) * l[2] * l[1] && a[0].lds == l[3]);
            CHECK(*(uint64_t *)a[0].ka == 0x111000 && *(uint64_t *)(a[0].ka + 8) == 0x222000 && *(uint64_t *)(a[0].ka + 16) == 0x333000);
            if (M <= 96) CHECK(*(uint64_t *)(a[0].ka + 24) == M);
            else CHECK(*(uint32_t *)(a[0].ka + 72) == M && *(uint32_t *)(a[0].ka + 76) == M);
            for (unsigned o = 0; o < sizeof other / sizeof *other; o++) {
                int p = call(0, g, M, other[o][0], other[o][1], other[o][2], a);
                int q = call(1, g, M, other[o][0], other[o][1], other[o][2], b);
                CHECK(p >= 1 && p == q && !memcmp(a, b, p * sizeof *a));
            }
        }
    printf(bad ? "%d checks FAILED\n" : "PASSED\n", bad);
    return bad != 0;
}
