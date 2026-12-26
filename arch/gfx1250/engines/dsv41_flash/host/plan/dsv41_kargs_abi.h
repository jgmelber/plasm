/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Kernarg layouts used by the E3-K builders (private to dsv41_kargs.c and its tests).
 * Kernel-owned ABI headers are included; layouts without a C header are mirrored and size-checked.
 */
#ifndef DSV41_KARGS_ABI_H
#define DSV41_KARGS_ABI_H
#include <stddef.h>

#define GEMM_EPI_ABI_ONLY 1
#include "../gemm_src/dsv41_gemm_epi.h"
#include "../../hc/hc_src/dsv41_hc_seam.h"
#include "../../hc/hc_src/dsv41_router.h"
#include "dsv41_e24a_abi.h"            /* E2-4a (include path from the Makefile) */
#include "dsv41_moe_abi.h"             /* E2-1 */

#define DIM    5120u
#define QLORA  1280u
#define QB_N   8192u
#define HDIM   512u
#define NHEAD  16u
#define WOB_K  2048u

/* MXFP8 GEMM (dsv41_gemm_mxfp8.cu) */
typedef struct {
    const void *x, *xs, *wp, *ws;
    void *y;
    int M, N, Kp, ldy, groups, out_bf16;
    long long x_g, xs_g, wp_g, ws_g, y_g;
    int kslices, ldx;
    Dsv41GemmEpi epi;
} GemmKargs;
_Static_assert(sizeof(GemmKargs) == 216 && offsetof(GemmKargs, x_g) == 64, "gemm kernarg layout");

/* dsv41_ar_push.cpp */
typedef struct {
    const float *a, *b;
    uint32_t *dst[4];
    long long ld;
    int M, n_dst, zero_src, _pad;
} ArPushKargs;
_Static_assert(sizeof(ArPushKargs) == 72, "ar_push kernel layout");

/* AITER OPUS opus_mla_v41_prefill_kargs (opus_build/k_dsv41_attn_a8w8_h16) */
typedef struct {
    const void *q_ptr, *q_scale_ptr, *unified_kv_ptr, *unified_kv_scale_ptr, *kv_ptr, *kv_scale_ptr;
    const void *attn_sink_ptr;
    void *out_ptr;
    const int *kv_indptr_prefix, *kv_indices_prefix, *kv_indptr_extend, *kv_indices_extend;
    int N, H, total_pages, total_tokens;
    int stride_q_n, stride_q_h, stride_q_scale_n, stride_q_scale_h, stride_o_n, stride_o_h;
    int stride_unified_kv_page, stride_unified_kv_scale_page, stride_kv_page, stride_kv_scale_page;
    float softmax_scale;
} AttnKargs;
typedef struct {
    AttnKargs attn;
    const float *rot;
    const uint32_t *pos;
    uint8_t *scale;
} AttnInvKargs;
_Static_assert(sizeof(AttnInvKargs)==184 && offsetof(AttnInvKargs,rot)==160 &&
               offsetof(AttnInvKargs,pos)==168 && offsetof(AttnInvKargs,scale)==176, "H16 fused ABI");
_Static_assert(sizeof(AttnKargs) == 160 && offsetof(AttnKargs, softmax_scale) == 152, "attn kernarg layout");

_Static_assert(sizeof(Dsv41HcSeamArgs) == 216, "seam kernarg layout");
_Static_assert(sizeof(Dsv41RouterArgs) == 96, "router kernarg layout");

#endif
