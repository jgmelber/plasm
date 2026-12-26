// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/qwen4ctx/k_q4_0_wmma_b16_i8.s
// Native RDNA3.5 (gfx1151) Wave32 B=1..16 Q4_0 x Q8_1 Dense GEMM via INT8 WMMA
//
// Exact 48B kernarg ABI of k_q4_0_wmma_b16_i8.asm:
//   +0x00: y_base, +0x08: W_q4_0, +0x10: x_q8_1_base,
//   +0x18: M (mult 64), +0x1C: K (mult 128), +0x20: y_stride, +0x24: x_stride, +0x28: n_tok (1..16)
// Launch: block_x = 128, grid_x = (M / 64) * 128, lds_bytes = 2560, VGPRs = 72
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_q4_0_wmma_b16_i8
.p2align 8
.type k_q4_0_wmma_b16_i8,@function

.macro WMMA_Q4_STEP kb, v_dw, v_qs, wait_vm
    ds_load_b128 v[40:43], v2 offset:(\kb * 256)
    ds_load_b128 v[44:47], v2 offset:(1024 + \kb * 256)
    s_waitcnt vmcnt(\wait_vm)

    // Unpack 16B qs (4 dwords) -> B_lo (v[48:51]) & B_hi (v[52:55])
    .irp j, 0, 1, 2, 3
        v_and_b32_e32     v[48 + \j], s26, v[\v_qs + \j]
        v_lshrrev_b32_e32 v[52 + \j], 4, v[\v_qs + \j]
        v_and_b32_e32     v[52 + \j], s26, v[52 + \j]
    .endr
    v_cvt_f32_f16_e32 v60, v\v_dw
    s_waitcnt lgkmcnt(0)

    v_wmma_i32_16x16x16_iu8 v[32:39], v[40:43], v[48:51], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[32:39], v[44:47], v[52:55], v[32:39] neg_lo:[1,1,0]

    // D11 row = 2*r + half -> load (d_x, s_x) pair at 2048 + kb*128 + half*8 + r*16
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b64 v[56:57], v3 offset:(\kb * 128 + \r * 16)
        s_waitcnt lgkmcnt(0)
        v_cvt_f32_i32_e32 v61, v[32 + \r]
        v_mul_f32_e32     v61, v56, v61
        v_fmac_f32_e32    v61, s27, v57
        v_fmac_f32_e32    v[8 + \r], v60, v61
    .endr
.endm

k_q4_0_wmma_b16_i8:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)

    s_mov_b32 s21, s14                      // n_tok
    s_sub_u32 s22, s21, 1                   // n_tok - 1

    v_lshrrev_b32_e32 v55, 5, v0
    v_readfirstlane_b32 s14, v55            // wave_id (0..3)
    s_lshl_b32 s15, s2, 6
    s_lshl_b32 s28, s14, 4
    s_add_u32  s15, s15, s28                // row_base

    s_lshr_b32 s16, s11, 5
    s_mul_i32  s16, s16, 18                 // w_row_stride
    s_lshr_b32 s17, s11, 7                  // k_iters = K / 128

    s_mul_i32  s28, s15, s16
    s_add_u32  s6, s6, s28
    s_addc_u32 s7, s7, 0

    s_mov_b32 s18, 0
    s_mov_b32 s19, 72
    s_mov_b32 s20, 160
    s_mov_b32 s26, 0x0F0F0F0F
    s_mov_b32 s27, 0xC1000000               // -8.0f

    v_and_b32_e32 v54, 31, v0
    v_and_b32_e32 v55, 15, v54              // col (0..15)
    v_lshrrev_b32_e32 v17, 4, v54           // half (0 or 1)

    v_lshlrev_b32_e32 v2, 4, v55            // col * 16 (16B-aligned A load, replicated)
    v_lshlrev_b32_e32 v3, 3, v17            // half * 8
    v_add_nc_u32_e32  v3, 2048, v3          // 2048 + half * 8 (step +16 per r)

    v_mul_lo_u32 v4, v55, s16               // w_d_off (replicated)
    v_add_nc_u32_e32 v5, 2, v4              // w_q_off (all 16B qs)

    // Cooperative X q_x load addressing (clamped tok_q)
    v_lshrrev_b32_e32 v54, 3, v0            // tok_q
    v_min_u32_e32 v19, s22, v54
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_b32_e32 v55, 3, v55               // kb_q
    v_and_b32_e32 v18, 1, v0                // half_q

    v_mul_lo_u32 v6, v19, s13
    v_mul_lo_u32 v19, v55, 40
    v_add_nc_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v19, 4, v18
    v_add_nc_u32_e32 v19, 8, v19
    v_add_nc_u32_e32 v6, v6, v19

    v_lshlrev_b32_e32 v1, 10, v18
    v_lshlrev_b32_e32 v19, 8, v55
    v_add_nc_u32_e32 v1, v1, v19
    v_lshlrev_b32_e32 v19, 4, v54
    v_add_nc_u32_e32 v1, v1, v19

    // Cooperative X (d_x, s_x) load addressing (clamped tok_d)
    v_lshrrev_b32_e32 v54, 2, v0
    v_min_u32_e32 v19, s22, v54
    v_and_b32_e32 v55, 3, v0
    v_mul_lo_u32 v7, v19, s13
    v_mul_lo_u32 v19, v55, 40
    v_add_nc_u32_e32 v7, v7, v19
    v_lshlrev_b32_e32 v16, 7, v55
    v_lshlrev_b32_e32 v19, 3, v54
    v_add_nc_u32_e32 v16, v16, v19
    v_add_nc_u32_e32 v16, 2048, v16

    .irp r, 8, 9, 10, 11, 12, 13, 14, 15
        v_mov_b32_e32 v\r, 0
    .endr

.Lk_loop:
    global_load_b128 v[48:51], v6, s[8:9]
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc0 .Lno_dxsx_ld
    global_load_b64 v[52:53], v7, s[8:9]
.Lno_dxsx_ld:

    // Prefetch 4 Q4_0 blocks (16B qs each -> v[24:27], v[28:31], v[64:67], v[68:71])
    global_load_u16  v20, v4, s[6:7] offset:0
    global_load_b128 v[24:27], v5, s[6:7] offset:0
    global_load_u16  v21, v4, s[6:7] offset:18
    global_load_b128 v[28:31], v5, s[6:7] offset:18
    global_load_u16  v22, v4, s[6:7] offset:36
    global_load_b128 v[64:67], v5, s[6:7] offset:36
    global_load_u16  v23, v4, s[6:7] offset:54
    global_load_b128 v[68:71], v5, s[6:7] offset:54

    s_waitcnt vmcnt(8)
    ds_store_b128 v1, v[48:51]
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc0 .Lno_dxsx_st
    ds_store_b64 v16, v[52:53]
.Lno_dxsx_st:
    s_waitcnt lgkmcnt(0)
    s_barrier

    WMMA_Q4_STEP 0, 20, 24, 6
    WMMA_Q4_STEP 1, 21, 28, 4
    WMMA_Q4_STEP 2, 22, 64, 2
    WMMA_Q4_STEP 3, 23, 68, 0

    s_barrier

    s_add_u32  s6, s6, s19
    s_addc_u32 s7, s7, 0
    s_add_u32  s8, s8, s20
    s_addc_u32 s9, s9, 0

    s_add_u32 s18, s18, 1
    s_cmp_lt_u32 s18, s17
    s_cbranch_scc1 .Lk_loop

    // Predicated coalesced store Y[2*r + half, row_base + col]
    v_and_b32_e32 v54, 31, v0
    v_and_b32_e32 v55, 15, v54
    v_lshrrev_b32_e32 v17, 4, v54           // m = half (step +2)

    s_lshl_b32 s28, s15, 2
    s_add_u32  s4, s4, s28
    s_addc_u32 s5, s5, 0

    v_mul_lo_u32 v7, v17, s12
    v_lshlrev_b32_e32 v55, 2, v55
    v_add_nc_u32_e32 v7, v7, v55
    s_lshl_b32 s28, s12, 1                  // 2 * y_stride

    s_mov_b32 s29, exec_lo
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s21, v17
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lq4_skip_\r
        global_store_b32 v7, v[8 + \r], s[4:5]
.Lq4_skip_\r:
        s_mov_b32 exec_lo, s29
        .if \r < 7
            v_add_nc_u32_e32 v17, 2, v17
            v_add_nc_u32_e32 v7, s28, v7
        .endif
    .endr

    s_endpgm
.size k_q4_0_wmma_b16_i8, .-k_q4_0_wmma_b16_i8

.rodata
.p2align 6
.amdhsa_kernel k_q4_0_wmma_b16_i8
    .amdhsa_group_segment_fixed_size 2560
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 72
    .amdhsa_next_free_sgpr 36
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
