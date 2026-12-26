// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_q4k_wmma_b16.s
// Native RDNA3.5 (gfx1151) Wave32 Hardware WMMA Q4_K x Q8_1 GEMM (B = 1..16)
//
// Exact ABI & numerical match to arch/gfx1201/engines/muse_glimmer/kernels/k_q4k_wmma_b16.asm!
// Accounts for gfx11 Wave32 WMMA register layouts:
//   - A (X_q8) and B (W_q4k) take 4 VGPRs (16 int8s = full K=16) replicated across half-waves
//   - C/D (8 VGPRs) stores interleaved rows: tok = (lane >> 4) + 2 * r (r = 0..7)
//   - LDS_DX stores even tokens at +0..+63 and odd tokens at +64..+127 per sub-block
//
// Launch: block_x = 128, grid_x = (M / 64) * 128 (= M * 2), lds_bytes = 5120
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_q4k_wmma_b16
.p2align 8
.type k_q4k_wmma_b16,@function

.macro WMMA_Q4K_SUB sb8
    .if \sb8 < 4
        v_bfe_u32 v64, v20, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v19, v21, ((\sb8 & 3) * 8), 8
    .else
        v_bfe_u32 v64, v22, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v19, v23, ((\sb8 & 3) * 8), 8
    .endif
    ds_load_b128 v[40:43], v2 offset:(\sb8 * 256)
    ds_load_b128 v[44:47], v2 offset:(2048 + \sb8 * 256)
    v_cvt_f32_u32_e32 v64, v64
    v_cvt_f32_u32_e32 v19, v19
    v_mul_f32_e32 v64, v17, v64
    v_mul_f32_e32 v19, v18, v19
    s_waitcnt lgkmcnt(0)

    v_wmma_i32_16x16x16_iu8 v[32:39], v[40:43], v[48:51], 0 neg_lo:[1,1,0]
    ds_load_b128 v[56:59], v3 offset:(\sb8 * 128 + 0)
    v_wmma_i32_16x16x16_iu8 v[32:39], v[44:47], v[52:55], v[32:39] neg_lo:[1,1,0]
    ds_load_b128 v[60:63], v3 offset:(\sb8 * 128 + 16)

    // Pair 0 (r = 0, 1)
    s_waitcnt lgkmcnt(1)
    v_cvt_f32_i32_e32 v65, v32
    v_mul_f32_e32 v65, v56, v65
    v_fmac_f32_e32 v8, v64, v65
    v_fmac_f32_e32 v8, v19, v57

    v_cvt_f32_i32_e32 v65, v33
    v_mul_f32_e32 v65, v58, v65
    v_fmac_f32_e32 v9, v64, v65
    v_fmac_f32_e32 v9, v19, v59

    // Pair 1 (r = 2, 3), prefetch Pair 2
    ds_load_b128 v[56:59], v3 offset:(\sb8 * 128 + 32)
    s_waitcnt lgkmcnt(1)
    v_cvt_f32_i32_e32 v65, v34
    v_mul_f32_e32 v65, v60, v65
    v_fmac_f32_e32 v10, v64, v65
    v_fmac_f32_e32 v10, v19, v61

    v_cvt_f32_i32_e32 v65, v35
    v_mul_f32_e32 v65, v62, v65
    v_fmac_f32_e32 v11, v64, v65
    v_fmac_f32_e32 v11, v19, v63

    // Pair 2 (r = 4, 5), prefetch Pair 3
    ds_load_b128 v[60:63], v3 offset:(\sb8 * 128 + 48)
    s_waitcnt lgkmcnt(1)
    v_cvt_f32_i32_e32 v65, v36
    v_mul_f32_e32 v65, v56, v65
    v_fmac_f32_e32 v12, v64, v65
    v_fmac_f32_e32 v12, v19, v57

    v_cvt_f32_i32_e32 v65, v37
    v_mul_f32_e32 v65, v58, v65
    v_fmac_f32_e32 v13, v64, v65
    v_fmac_f32_e32 v13, v19, v59

    // Pair 3 (r = 6, 7)
    s_waitcnt lgkmcnt(0)
    v_cvt_f32_i32_e32 v65, v38
    v_mul_f32_e32 v65, v60, v65
    v_fmac_f32_e32 v14, v64, v65
    v_fmac_f32_e32 v14, v19, v61

    v_cvt_f32_i32_e32 v65, v39
    v_mul_f32_e32 v65, v62, v65
    v_fmac_f32_e32 v15, v64, v65
    v_fmac_f32_e32 v15, v19, v63
.endm

// Process group g (0..3) from 8 VGPRs (q0 in v[qb..qb+3], q1 in v[qb+4..qb+7])
.macro WMMA_Q4K_GROUP g, qb0, qb1, qb2, qb3, qb4, qb5, qb6, qb7, wcnt
    s_waitcnt vmcnt(\wcnt)
    v_and_b32_e32 v48, s26, \qb0
    v_and_b32_e32 v49, s26, \qb1
    v_and_b32_e32 v50, s26, \qb2
    v_and_b32_e32 v51, s26, \qb3
    v_and_b32_e32 v52, s26, \qb4
    v_and_b32_e32 v53, s26, \qb5
    v_and_b32_e32 v54, s26, \qb6
    v_and_b32_e32 v55, s26, \qb7
    WMMA_Q4K_SUB (\g * 2 + 0)

    v_lshrrev_b32_e32 v48, 4, \qb0
    v_lshrrev_b32_e32 v49, 4, \qb1
    v_lshrrev_b32_e32 v50, 4, \qb2
    v_lshrrev_b32_e32 v51, 4, \qb3
    v_lshrrev_b32_e32 v52, 4, \qb4
    v_lshrrev_b32_e32 v53, 4, \qb5
    v_lshrrev_b32_e32 v54, 4, \qb6
    v_lshrrev_b32_e32 v55, 4, \qb7
    v_and_b32_e32 v48, s26, v48
    v_and_b32_e32 v49, s26, v49
    v_and_b32_e32 v50, s26, v50
    v_and_b32_e32 v51, s26, v51
    v_and_b32_e32 v52, s26, v52
    v_and_b32_e32 v53, s26, v53
    v_and_b32_e32 v54, s26, v54
    v_and_b32_e32 v55, s26, v55
    WMMA_Q4K_SUB (\g * 2 + 1)
.endm

k_q4k_wmma_b16:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)

    // wave_id = tid >> 5 (0..3), row_base = tgid * 64 + wave_id * 16
    v_lshrrev_b32_e32 v65, 5, v0
    v_readfirstlane_b32 s21, v65
    s_lshl_b32 s22, s2, 6
    s_lshl_b32 s28, s21, 4
    s_add_u32 s22, s22, s28

    // n_sblks = K >> 8; w_row_stride = n_sblks * 144
    s_lshr_b32 s17, s11, 8
    s_mov_b32 s19, 144
    s_mov_b32 s20, 320
    s_mul_i32 s16, s17, s19

    // Advance W_ptr += row_base * w_row_stride
    s_mul_i32 s28, s22, s16
    s_add_u32 s6, s6, s28
    s_addc_u32 s7, s7, 0

    s_mov_b32 s18, 0
    s_mov_b32 s25, 0x3F3F3F3F
    s_mov_b32 s26, 0x0F0F0F0F
    s_mov_b32 s27, 0x30303030

    // Per-lane addressing: col = lane & 15, half = (lane >> 4) & 1
    v_and_b32_e32 v64, 31, v0
    v_and_b32_e32 v65, 15, v64
    v_lshrrev_b32_e32 v17, 4, v64

    // v2 = v_lds_ld_a = col * 16 (full 16B K=16, replicated across half-waves!)
    v_lshlrev_b32_e32 v2, 4, v65
    // v3 = v_lds_ld_dx = 4096 + half * 64 (even/odd interleaved!)
    v_lshlrev_b32_e32 v3, 6, v17
    v_add_nc_u32_e32 v3, 4096, v3
    // v4 = col * w_row_stride; v5 = v4 + 16
    v_mul_lo_u32 v4, v65, s16
    v_add_nc_u32_e32 v5, 16, v4

    // Cooperative X q_x loads (all 128 threads, 2x b128/thread)
    v_lshrrev_b32_e32 v64, 3, v0          // tok_q (0..15)
    v_lshrrev_b32_e32 v65, 1, v0
    v_and_b32_e32 v65, 3, v65             // sb4 (0..3)
    v_and_b32_e32 v18, 1, v0              // half_q (0..1)

    v_mul_lo_u32 v6, v64, s14
    v_mul_lo_u32 v19, v65, 40
    v_add_nc_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v19, 4, v18
    v_add_nc_u32_e32 v19, 8, v19
    v_add_nc_u32_e32 v6, v6, v19

    v_lshlrev_b32_e32 v1, 11, v18
    v_lshlrev_b32_e32 v19, 8, v65
    v_add_nc_u32_e32 v1, v1, v19
    v_lshlrev_b32_e32 v19, 4, v64
    v_add_nc_u32_e32 v1, v1, v19

    // Cooperative X (d_x, s_x) loads (all 128 threads, 1x b64/thread)
    // Store even tokens at +0..+63, odd tokens at +64..+127!
    v_lshrrev_b32_e32 v64, 3, v0          // tok_d (0..15)
    v_and_b32_e32 v65, 7, v0              // sb8_d (0..7)
    v_mul_lo_u32 v7, v64, s14
    v_mul_lo_u32 v19, v65, 40
    v_add_nc_u32_e32 v7, v7, v19

    v_lshlrev_b32_e32 v16, 7, v65         // sb8_d * 128
    v_and_b32_e32 v19, 1, v64             // tok_d & 1
    v_lshlrev_b32_e32 v19, 6, v19         // (tok_d & 1) * 64
    v_add_nc_u32_e32 v16, v16, v19
    v_lshrrev_b32_e32 v19, 1, v64         // tok_d >> 1
    v_lshlrev_b32_e32 v19, 3, v19         // (tok_d >> 1) * 8
    v_add_nc_u32_e32 v16, v16, v19
    v_add_nc_u32_e32 v16, 4096, v16

    // Zero accumulators v[8:15]
    v_mov_b32_e32 v8, 0
    v_mov_b32_e32 v9, 0
    v_mov_b32_e32 v10, 0
    v_mov_b32_e32 v11, 0
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0

.Lsb_loop:
    // 1. Cooperative X loads (3 loads/thread)
    global_load_b128 v[56:59], v6, s[8:9]
    global_load_b128 v[60:63], v6, s[8:9] offset:160
    global_load_b64  v[64:65], v7, s[8:9]

    // 2. Prefetch Q4_K header (v[20:23]) + g0 (v[24:31]) + g1 (v[66:73]) (5 loads in flight!)
    global_load_b128 v[20:23], v4, s[6:7]
    global_load_b128 v[24:27], v5, s[6:7] offset:0
    global_load_b128 v[28:31], v5, s[6:7] offset:16
    global_load_b128 v[66:69], v5, s[6:7] offset:32
    global_load_b128 v[70:73], v5, s[6:7] offset:48

    s_waitcnt vmcnt(5)
    ds_store_b128 v1, v[56:59] offset:0
    ds_store_b128 v1, v[60:63] offset:1024
    ds_store_b64  v16, v[64:65] offset:0
    s_waitcnt lgkmcnt(0)
    s_barrier

    // 3. Unpack Q4_K header (4 qs loads remain in flight!)
    s_waitcnt vmcnt(4)
    v_cvt_f32_f16_e32 v17, v20
    v_lshrrev_b32_e32 v18, 16, v20
    v_cvt_f32_f16_e32 v18, v18
    v_mul_f32_e32 v18, -1.0, v18

    v_and_b32_e32 v20, s25, v21
    v_and_b32_e32 v64, s25, v22
    v_and_b32_e32 v65, s26, v23
    v_lshrrev_b32_e32 v48, 2, v21
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v65, v65, v48
    v_lshrrev_b32_e32 v23, 4, v23
    v_and_b32_e32 v23, s26, v23
    v_lshrrev_b32_e32 v48, 2, v22
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v23, v23, v48
    v_mov_b32_e32 v21, v64
    v_mov_b32_e32 v22, v65

    // 4. Ping-pong 4 Q4_K groups (16x WMMA per superblock!)
    WMMA_Q4K_GROUP 0, v24, v25, v26, v27, v28, v29, v30, v31, 2
    global_load_b128 v[24:27], v5, s[6:7] offset:64
    global_load_b128 v[28:31], v5, s[6:7] offset:80

    WMMA_Q4K_GROUP 1, v66, v67, v68, v69, v70, v71, v72, v73, 2
    global_load_b128 v[66:69], v5, s[6:7] offset:96
    global_load_b128 v[70:73], v5, s[6:7] offset:112

    WMMA_Q4K_GROUP 2, v24, v25, v26, v27, v28, v29, v30, v31, 2
    WMMA_Q4K_GROUP 3, v66, v67, v68, v69, v70, v71, v72, v73, 0

    s_barrier

    s_add_u32 s6, s6, s19
    s_addc_u32 s7, s7, 0
    s_add_u32 s8, s8, s20
    s_addc_u32 s9, s9, 0
    s_add_u32 s18, s18, 1
    s_cmp_lt_u32 s18, s17
    s_cbranch_scc1 .Lsb_loop

    // Epilogue: tok = half + 2 * r (interleaved!), guarded by tok < B
    v_and_b32_e32 v64, 31, v0
    v_and_b32_e32 v65, 15, v64            // col
    v_lshrrev_b32_e32 v17, 4, v64         // v17 = tok = half (0 or 1)

    s_lshl_b32 s28, s22, 2
    s_add_u32 s4, s4, s28
    s_addc_u32 s5, s5, 0
    s_lshl_b32 s29, s13, 1                // 2 * y_stride

    v_mul_lo_u32 v7, v17, s13
    v_lshlrev_b32_e32 v65, 2, v65
    v_add_nc_u32_e32 v7, v7, v65

    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15
        v_cmp_gt_u32_e32 vcc_lo, s12, v17
        s_and_saveexec_b32 s28, vcc_lo
        global_store_b32 v7, \reg, s[4:5]
        s_mov_b32 exec_lo, s28
        v_add_nc_u32_e32 v17, 2, v17
        v_add_nc_u32_e32 v7, s29, v7
    .endr

    s_endpgm
.Lk_q4k_wmma_b16_end:
.size k_q4k_wmma_b16, .Lk_q4k_wmma_b16_end-k_q4k_wmma_b16

.rodata
.p2align 6
.amdhsa_kernel k_q4k_wmma_b16
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 5120
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 74
    .amdhsa_next_free_sgpr 36
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
