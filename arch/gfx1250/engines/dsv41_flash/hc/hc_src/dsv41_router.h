// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// DSv4.1 MoE router (Plasm, own source), replicated on every TP rank:
//   scores = sqrt(softplus((xn . W^T) / gate_temp))          xn bf16 [M][5120], W bf16 [E][5120]
//   ids    = top_k(scores + bias)   (descending; ties -> lower expert id)
//   w      = scores[ids] / (sum + 1e-20) * route_scale     (norm_topk_prob)
// and, on the GPU, the routed-MoE task list of dsv41_moe_abi.h (identical to
// dsv41_moe_build_tasks: experts ascending, picks ascending, <= 16 per task,
// pad = first token / weight 0 / pick 0) plus n_tasks in device memory, so no
// host round trip per layer.
#ifndef DSV41_ROUTER_H
#define DSV41_ROUTER_H
#include <stdint.h>

#define RT_DIM      5120
#define RT_KS       8                    // K slices
#define RT_KSL      (RT_DIM / RT_KS)     // 640 columns per slice
#define RT_EPW      32                   // experts per workgroup
#define RT_THREADS  256
#ifndef RT_MAX_M
#define RT_MAX_M    96                   // build with -DRT_MAX_M=16 for the small-batch variant (37.9 KB LDS)
#endif
#define RT_MAX_E    384
#define RT_MAX_TOPK 6
#define RT_MAX_PICKS (RT_MAX_M * RT_MAX_TOPK)

typedef struct {
    uint32_t expert_id, n_toks, slot_id, flags;
    uint32_t tok_indices[16];
    float    tok_weights[16];
    uint32_t pick_indices[16];
} Dsv41RouterTask;                       // == Dsv41MoeTask (208 B)

typedef struct {
    const uint16_t* xn;                  // bf16 [M][5120]
    const uint16_t* w;                   // bf16 [E][5120]
    const float*    bias;                // [E]
    float*          part;                // [8][M][E] scratch
    uint32_t*       counter;             // one u32, zero before first use; reset by the kernel
    int32_t*        topk_ids;            // [M][top_k]
    float*          topk_w;              // [M][top_k]
    Dsv41RouterTask* tasks;              // [max_tasks]
    uint32_t*       n_tasks;             // one u32 (device): tasks written
    int             M, E, top_k, max_tasks;
    float           gate_temp, route_scale;
} Dsv41RouterArgs;

#ifdef __cplusplus
static_assert(sizeof(Dsv41RouterArgs) == 96, "kernarg layout");
static_assert(sizeof(Dsv41RouterTask) == 208, "task layout");
#endif
#endif
