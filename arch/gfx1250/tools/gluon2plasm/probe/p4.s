// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v9, v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v9, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v2, v9 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, s9, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v2, s9 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v8, v1, v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_mov_b32 v9, v6
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_mov_b32 v5, v9
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_fma_f32 v5, v6, v7, v8
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_fma_f32 v5, v6, s7, v8
v_dual_fma_f32 v4, -v1, v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, -v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v2, -v3 :: v_dual_mov_b32 v5, v6
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_fma_f32 v5, -v6, v7, v8
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_fma_f32 v5, v6, -v7, -v8
v_dual_add_nc_u32 v4, v1, v2 :: v_dual_mov_b32 v5, v6
v_dual_lshlrev_b32 v4, v1, v2 :: v_dual_mov_b32 v5, v6
v_dual_max_num_f32 v4, v1, v2 :: v_dual_mov_b32 v5, v6
v_dual_mul_f32 v4, v1, v2 :: v_dual_mov_b32 v5, v6
v_dual_mov_b32 v4, v1 :: v_dual_mov_b32 v5, v6
v_dual_mov_b32 v4, v1 :: v_dual_lshrrev_b32 v5, v6, v7
v_dual_mov_b32 v4, v1 :: v_dual_ashrrev_i32 v5, v6, v7
v_dual_mov_b32 v4, v1 :: v_dual_add_f32 v5, v6, v7
v_dual_mov_b32 v4, v1 :: v_dual_fmac_f32 v5, v6, v7
v_dual_mov_b32 v4, v1 :: v_dual_cndmask_b32 v5, v6, v7, s3
v_dual_cndmask_b32 v4, v1, v2, vcc_lo :: v_dual_mov_b32 v5, v6
