// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

v_dual_mov_b32 v1, v2 :: v_dual_mov_b32 v2, v3
v_dual_mov_b32 v1, v2 :: v_dual_mov_b32 v4, v3
v_dual_max_num_f32 v1, v2, v3 :: v_dual_mov_b32 v2, 0x12345
v_dual_lshlrev_b32 v7, 1, v0 :: v_dual_mov_b32 v1, 0
v_dual_lshlrev_b32 v4, 3, v1 :: v_dual_lshlrev_b32 v5, 8, v1
v_dual_fma_f32 v4, v1, v2, v3 :: v_dual_mov_b32 v5, v6
v_dual_add_nc_u32 v4, v1, v2 :: v_dual_add_nc_u32 v5, v6, v7
v_dual_add_nc_u32 v4, s1, v2 :: v_dual_add_nc_u32 v5, s2, v7
v_dual_cndmask_b32 v4, v1, v2, s3 :: v_dual_cndmask_b32 v5, v6, v7, s3
v_add_f32_dpp v2, v2, v2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_add_f32_dpp v2, v2, v2 row_shr:8 row_mask:0xa bank_mask:0x5 fi:1
v_add_f32_dpp v2, -v2, |v2| quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v2, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v2, v3 dpp8:[1,0,3,2,5,4,7,6]
v_max3_i32_e64_dpp v45, v46, v46, v47 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
ds_load_b128 v[4:7], v1 offset:16
ds_load_2addr_b32 v[4:5], v1 offset0:1 offset1:2
ds_store_b128 v1, v[4:7] offset:32
ds_store_b64 v1, v[4:5] offset:8
s_set_vgpr_msb 0x41
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_wait_alu depctr_va_vdst(0)
v_cmpx_ne_u32_e32 0, v40
v_fmamk_f32 v1, v2, 0x40000000, v3
v_mov_b64_e32 v[2:3], v[4:5]
v_add_nc_u64_e32 v[2:3], s[4:5], v[4:5]
v_cvt_scalef32_pk8_fp8_f32 v[0:1], v[2:9], v10
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_BF8
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:121], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP6
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:121], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_BF6
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:55], v[64:71], v170, v166 matrix_b_fmt:MATRIX_FMT_FP4
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, v166 matrix_b_fmt:MATRIX_FMT_BF8
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, v166 matrix_b_scale_fmt:MATRIX_SCALE_FMT_E4M3
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, v166 matrix_b_reuse
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, v166 neg_lo:[0,0,1]
v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:125], v[48:63], v[64:71], v170, 0x7f7f7f7f
