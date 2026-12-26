// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

v_fma_f32 v1, v2, v3, v4
v_fma_f32 v1, -v2, v3, v4
v_fma_f32 v1, v2, -v3, v4
v_fma_f32 v1, v2, v3, -v4
v_fma_f32 v1, |v2|, v3, v4
v_fma_f32 v1, v2, |v3|, |v4|
v_fma_f32 v1, v2, v3, v4 clamp
v_fma_f32 v1, v2, v3, v4 mul:2
v_fma_f32 v1, v2, v3, v4 div:2
v_fma_f32 v1, v2, v3, 0x3f000001
v_cndmask_b16 v1, v2, v3, s4 op_sel:[1,0,1]
v_add3_u32 v1, v2, v3, v4
v_bitop3_b32 v7, v5, v3, v2 bitop3:0x36
v_bitop3_b32 v7, v5, v3, v2 bitop3:0x1
v_bitop3_b32 v7, v5, v3, v2 bitop3:0x80
v_bitop3_b32 v7, v5, v3, v2 bitop3:0x8
v_permlanex16_b32 v8, v7, -1, -1 op_sel:[1,0]
v_permlanex16_b32 v8, v7, -1, -1 op_sel:[0,1]
v_add_co_ci_u32_e64 v1, s5, v2, v3, s6
v_div_scale_f32 v1, vcc_lo, v2, v3, v4
v_pk_mul_f32 v[0:1], v[2:3], v[4:5]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel:[1,0]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel:[0,1]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel_hi:[0,1]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel_hi:[1,0]
v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel_hi:[1,1,0]
v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel:[0,0,1]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] neg_lo:[1,0] neg_hi:[0,1]
v_pk_mul_f32 v[0:1], v[2:3], v[4:5] clamp
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] neg_lo:[0,0,1]
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] matrix_a_reuse
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] matrix_b_reuse
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_b_fmt:MATRIX_FMT_FP4
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale_fmt:MATRIX_SCALE_FMT_E4M3
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_reuse
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[48:63], v[64:71], s7, v166 matrix_a_fmt:MATRIX_FMT_FP4
