// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Co-dispatch the weight projection with index Q. Both read normalized
// values, use disjoint destinations and depend on no other workgroup.
#define IQ_WITH_HEAD
#ifdef IQ_CPU
#define IQ_BUDGET
#else
#define IQ_BUDGET __attribute__((amdgpu_waves_per_eu(16)))
#endif
#include "k_dsv41_index_q.cpp"
