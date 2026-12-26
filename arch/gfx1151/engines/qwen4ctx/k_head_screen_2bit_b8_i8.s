// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/qwen4ctx/k_head_screen_2bit_b8_i8.s
// Native RDNA3.5 (gfx1151) INT8 WMMA 2-Bit Lloyd-Max LM Head Screen
// (B=8 tokens, K=2048, R=128 rows/WG, drop-in ABI of k_head_screen_2bit_b8.asm)
//
// Kernarg (48B):
//   +0x00: u64 partials_val  (f32[8 * n_chunks], stride n_chunks * 4)
//   +0x08: u64 partials_idx  (u32[8 * n_chunks], stride n_chunks * 4)
//   +0x10: u64 W_2bit        (n_chunks * 69632 bytes; 16 groups x 4352 B)
//   +0x18: u64 x_q8_1_base   (8 tokens, stride x_stride = 2560 B)
//   +0x20: u32 M             (248320)
//   +0x24: u32 n_chunks      (1940)
//   +0x28: u32 x_stride      (2560)
//   +0x2C: u32 reserved
// Launch: block_x = 128, grid_x = n_chunks * 128, lds_bytes = 2048
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_head_screen_2bit_b8_i8
.p2align 8
.type k_head_screen_2bit_b8_i8,@function

// One 32-elem block (2 x K=16 RDNA3.5 INT8 WMMA) for one 16-row tile:
//   half 0 (lanes 0..15):  tokens {0, 2, 4, 6} in v_acc[0..3]
//   half 1 (lanes 16..31): tokens {1, 3, 5, 7} in v_acc[0..3]
.macro WMMA_2BIT_TILE_B8 blk, vw_lo, vw_hi, v_scale, v_acc, pf_dst, pf_off
    ds_load_b128      v[44:47], v3 offset:(\blk * 128)
    v_and_b32_e32     v48, s17, \vw_lo
    v_lshrrev_b32_e32 v49, 2, \vw_lo
    v_lshrrev_b32_e32 v50, 4, \vw_lo
    v_lshrrev_b32_e32 v51, 6, \vw_lo
    v_and_b32_e32     v49, s17, v49
    v_and_b32_e32     v50, s17, v50
    v_and_b32_e32     v51, s17, v51
    s_waitcnt         lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[36:43], v[44:47], v[48:51], 0 neg_lo:[1,1,0]

    ds_load_b128      v[44:47], v3 offset:(512 + \blk * 128)
    v_and_b32_e32     v48, s17, \vw_hi
    v_lshrrev_b32_e32 v49, 2, \vw_hi
    v_lshrrev_b32_e32 v50, 4, \vw_hi
    v_lshrrev_b32_e32 v51, 6, \vw_hi
    v_and_b32_e32     v49, s17, v49
    v_and_b32_e32     v50, s17, v50
    v_and_b32_e32     v51, s17, v51
    .if \pf_dst != 0
        global_load_b128 v[\pf_dst:(\pf_dst + 3)], v7, s[8:9] offset:\pf_off
    .endif
    s_waitcnt         lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[36:43], v[44:47], v[48:51], v[36:43] neg_lo:[1,1,0]

    ds_load_b128      v[44:47], v26 offset:(1024 + \blk * 32)
    v_cvt_f32_i32_e32 v36, v36
    v_cvt_f32_i32_e32 v37, v37
    v_cvt_f32_i32_e32 v38, v38
    v_cvt_f32_i32_e32 v39, v39
    s_waitcnt         lgkmcnt(0)
    v_mul_f32_e32     v36, v44, v36
    v_mul_f32_e32     v37, v45, v37
    v_mul_f32_e32     v38, v46, v38
    v_mul_f32_e32     v39, v47, v39
    v_fmac_f32_e32    v[\v_acc + 0], \v_scale, v36
    v_fmac_f32_e32    v[\v_acc + 1], \v_scale, v37
    v_fmac_f32_e32    v[\v_acc + 2], \v_scale, v38
    v_fmac_f32_e32    v[\v_acc + 3], \v_scale, v39
.endm

k_head_screen_2bit_b8_i8:
    s_load_b256 s[4:11],  s[0:1], 0x0       // s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W_2bit, s[10:11]=x0
    s_load_b128 s[12:15], s[0:1], 0x20      // s12=M, s13=n_chunks, s14=x_stride, s15=res
    s_waitcnt   lgkmcnt(0)

    s_lshl_b32   s16, s2, 7                 // row_base = tgid * 128
    s_cmp_ge_u32 s16, s12
    s_cbranch_scc1 .Ldone

    s_mul_i32  s22, s2, 69632
    s_add_u32  s8, s8, s22
    s_addc_u32 s9, s9, 0

    v_lshrrev_b32_e32   v44, 5, v0
    v_readfirstlane_b32 s23, v44            // s23 = wave_id (0..3)
    v_and_b32_e32       v45, 31, v0         // lane (0..31)
    v_and_b32_e32       v46, 15, v45        // col (0..15)
    v_lshrrev_b32_e32   v47, 4, v45         // half (0 or 1)

    v_and_b32_e32     v3, 7, v45
    v_lshlrev_b32_e32 v3, 4, v3             // (lane & 7) * 16 (replicated A)

    s_lshl_b32        s22, s23, 5           // wave * 32
    v_add_nc_u32_e32  v44, s22, v46
    v_lshlrev_b32_e32 v6, 1, v44            // scale byte off
    v_lshlrev_b32_e32 v7, 4, v44            // codes byte off

    // Cooperative X loads (Waves 0..1: q_x; Wave 2: d_x & S_g interleaved by half)
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lsetup_w2
    v_lshrrev_b32_e32 v44, 3, v0            // tok_q (0..7)
    v_lshrrev_b32_e32 v45, 1, v0
    v_and_b32_e32     v45, 3, v45           // blk_q (0..3)
    v_and_b32_e32     v46, 1, v0            // half_q (0..1)
    v_mul_lo_u32      v4, v44, s14
    v_mul_lo_u32      v52, v45, 40
    v_add_nc_u32_e32  v4, v4, v52
    v_lshlrev_b32_e32 v52, 4, v46
    v_add_nc_u32_e32  v52, 8, v52
    v_add_nc_u32_e32  v4, v4, v52
    v_lshlrev_b32_e32 v5, 9, v46
    v_lshlrev_b32_e32 v52, 7, v45
    v_add_nc_u32_e32  v5, v5, v52
    v_lshlrev_b32_e32 v52, 4, v44
    v_add_nc_u32_e32  v5, v5, v52
    s_branch .Lsetup_x_done
.Lsetup_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lsetup_x_done
    v_lshrrev_b32_e32 v44, 2, v45           // tok_d (0..7)
    v_and_b32_e32     v46, 3, v45           // blk_d (0..3)
    v_mul_lo_u32      v4, v44, s14
    v_mul_lo_u32      v52, v46, 40
    v_add_nc_u32_e32  v4, v4, v52
    // Interleaved LDS slot: half_d = tok_d & 1, idx_d = tok_d >> 1 -> half_d*16 + idx_d*4
    v_and_b32_e32     v52, 1, v44
    v_lshrrev_b32_e32 v53, 1, v44
    v_lshlrev_b32_e32 v52, 4, v52
    v_lshlrev_b32_e32 v53, 2, v53
    v_add_nc_u32_e32  v52, v52, v53
    v_lshlrev_b32_e32 v5, 5, v46
    v_add_nc_u32_e32  v5, v5, v52
    v_add_nc_u32_e32  v5, 1024, v5
    v_add_nc_u32_e32  v27, 1152, v52
.Lsetup_x_done:

    v_lshlrev_b32_e32 v26, 4, v47           // half * 16
    s_mov_b32 s17, 0x03030303
    s_mov_b32 s18, 0xBFC00000               // -1.5f
    s_mov_b32 s19, 4352
    s_mov_b32 s20, 160
    s_mov_b32 s21, 0

    .irp r, v8, v9, v10, v11, v16, v17, v18, v19
        v_mov_b32_e32 \r, 0
    .endr

    // Main loop: 16 groups of 128 elements (K = 2048)
.Lg_loop:
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lxld_w2
    global_load_b128 v[44:47], v4, s[10:11]
    s_branch .Lxld_done
.Lxld_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lxld_done
    global_load_b64 v[44:45], v4, s[10:11]
.Lxld_done:

    global_load_u16  v24, v6, s[8:9] offset:0
    global_load_u16  v25, v6, s[8:9] offset:32
    global_load_b128 v[28:31], v7, s[8:9] offset:256
    global_load_b128 v[32:35], v7, s[8:9] offset:512

    s_waitcnt vmcnt(4)
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lxst_w2
    ds_store_b128 v5, v[44:47]
    s_branch .Lxst_done
.Lxst_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lxst_done
    ds_store_b32 v5, v44
    v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mul_f32_e32 v45, s18, v45
    ds_store_b32  v27, v45
.Lxst_done:
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_waitcnt vmcnt(0)
    ds_load_b128 v[44:47], v26 offset:1152
    v_cvt_f32_f16_e64 v24, v24
    v_cvt_f32_f16_e64 v25, v25
    s_waitcnt lgkmcnt(0)
    v_fmac_f32_e32 v8,  v24, v44
    v_fmac_f32_e32 v9,  v24, v45
    v_fmac_f32_e32 v10, v24, v46
    v_fmac_f32_e32 v11, v24, v47
    v_fmac_f32_e32 v16, v25, v44
    v_fmac_f32_e32 v17, v25, v45
    v_fmac_f32_e32 v18, v25, v46
    v_fmac_f32_e32 v19, v25, v47

    WMMA_2BIT_TILE_B8 0, v28, v29, v24, 8,  0,  0
    WMMA_2BIT_TILE_B8 0, v32, v33, v25, 16, 0,  0

    WMMA_2BIT_TILE_B8 1, v30, v31, v24, 8,  28, 2304
    WMMA_2BIT_TILE_B8 1, v34, v35, v25, 16, 32, 2560

    s_waitcnt vmcnt(0)
    WMMA_2BIT_TILE_B8 2, v28, v29, v24, 8,  0,  0
    WMMA_2BIT_TILE_B8 2, v32, v33, v25, 16, 0,  0
    WMMA_2BIT_TILE_B8 3, v30, v31, v24, 8,  0,  0
    WMMA_2BIT_TILE_B8 3, v34, v35, v25, 16, 0,  0

    s_add_u32  s8,  s8,  s19
    s_addc_u32 s9,  s9,  0
    s_add_u32  s10, s10, s20
    s_addc_u32 s11, s11, 0
    s_barrier
    s_add_u32  s21, s21, 1
    s_cmp_lt_u32 s21, 16
    s_cbranch_scc1 .Lg_loop

    // Epilogue: 1-Barrier 16-Lane Argmax for all 8 tokens (both half-waves in parallel)
    v_and_b32_e32     v1, 31, v0
    v_and_b32_e32     v2, 15, v1
    v_lshrrev_b32_e32 v47, 4, v1
    s_lshl_b32        s22, s23, 5
    s_add_u32         s22, s16, s22
    v_add_nc_u32_e32  v28, s22, v2
    v_add_nc_u32_e32  v29, 16, v28
    v_mov_b32_e32     v30, 0xF1000000

    v_cmp_gt_u32_e32 vcc_lo, s12, v28
    .irp idx, 0, 1, 2, 3
        v_cndmask_b32_e32 v[8 + \idx], v30, v[8 + \idx], vcc_lo
    .endr
    v_cmp_gt_u32_e32 vcc_lo, s12, v29
    .irp idx, 0, 1, 2, 3
        v_cndmask_b32_e32 v[16 + \idx], v30, v[16 + \idx], vcc_lo
    .endr

    v_lshlrev_b32_e32 v3, 4, v47
    s_lshl_b32        s22, s23, 2
    v_add_nc_u32_e32  v3, s22, v3

    v_xor_b32_e32 v32, 8, v1
    v_lshlrev_b32_e32 v32, 2, v32
    v_xor_b32_e32 v33, 4, v1
    v_lshlrev_b32_e32 v33, 2, v33
    v_xor_b32_e32 v34, 2, v1
    v_lshlrev_b32_e32 v34, 2, v34
    v_xor_b32_e32 v35, 1, v1
    v_lshlrev_b32_e32 v35, 2, v35

    v_cmp_eq_u32_e32 vcc_lo, 0, v2
    s_mov_b32 s25, vcc_lo

    .irp p, 0, 1, 2, 3
        v_cmp_gt_f32_e32  vcc_lo, v[16 + \p], v[8 + \p]
        v_cndmask_b32_e32 v24, v[8 + \p], v[16 + \p], vcc_lo
        v_cndmask_b32_e32 v25, v28, v29, vcc_lo
        .irp s, 0, 1, 2, 3
            ds_bpermute_b32 v26, v[32 + \s], v24
            ds_bpermute_b32 v27, v[32 + \s], v25
            s_waitcnt lgkmcnt(0)
            v_cmp_gt_f32_e32  vcc_lo, v26, v24
            v_cndmask_b32_e32 v24, v24, v26, vcc_lo
            v_cndmask_b32_e32 v25, v25, v27, vcc_lo
        .endr
        s_and_saveexec_b32 s26, s25
        ds_store_b32 v3, v24 offset:(\p * 32)
        ds_store_b32 v3, v25 offset:(128 + \p * 32)
        s_mov_b32 exec_lo, s26
    .endr

    s_waitcnt lgkmcnt(0)
    s_barrier

    v_cmp_gt_u32_e32 vcc_lo, 8, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Ldone

    v_lshlrev_b32_e32 v3, 4, v0
    ds_load_b32 v20, v3 offset:0
    ds_load_b32 v21, v3 offset:128
    ds_load_b32 v22, v3 offset:4
    ds_load_b32 v23, v3 offset:132
    ds_load_b32 v24, v3 offset:8
    ds_load_b32 v25, v3 offset:136
    ds_load_b32 v26, v3 offset:12
    ds_load_b32 v27, v3 offset:140
    s_waitcnt lgkmcnt(0)

    v_cmp_gt_f32_e32  vcc_lo, v22, v20
    v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    v_cndmask_b32_e32 v21, v21, v23, vcc_lo

    v_cmp_gt_f32_e32  vcc_lo, v26, v24
    v_cndmask_b32_e32 v24, v24, v26, vcc_lo
    v_cndmask_b32_e32 v25, v25, v27, vcc_lo

    v_cmp_gt_f32_e32  vcc_lo, v24, v20
    v_cndmask_b32_e32 v20, v20, v24, vcc_lo
    v_cndmask_b32_e32 v21, v21, v25, vcc_lo

    v_mul_lo_u32      v22, v0, s13
    v_add_nc_u32_e32  v22, s2, v22
    v_lshlrev_b32_e32 v22, 2, v22
    global_store_b32  v22, v20, s[4:5]
    global_store_b32  v22, v21, s[6:7]

.Ldone:
    s_endpgm
.size k_head_screen_2bit_b8_i8, .-k_head_screen_2bit_b8_i8

.rodata
.p2align 6
.amdhsa_kernel k_head_screen_2bit_b8_i8
    .amdhsa_group_segment_fixed_size 2048
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 32
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
