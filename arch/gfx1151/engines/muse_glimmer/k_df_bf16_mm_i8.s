// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_df_bf16_mm_i8.s
// Native RDNA3.5 (gfx1151) 2-Wave Hardware INT8-WMMA BF16 x F32 GEMM
// for DFlash-2 conv_proj (M=1664, K=6656) & selector_hidden (M=256, K=6656)
//
// Shape-optimized BN=32, BM=32, BK=64 INT8 WMMA design:
//   - Exact 32B kernarg ABI of k_df_bf16_mm.asm
//   - Reads W_bf16 once for B<=32 (single BM=32 tile covers DF_B=24)
//   - Half-wave split W quant (half=0 does k=0..31, half=1 does k=32..63) + 8 bpermutes
//     cuts W quant VALU by 2x, plus v_dual_fmaak_f32 + v_cvt_pk_u8_f32 (see PR #172)
//   - Even/odd d_x LDS layout for ds_load_b128 broadcast reads
//
// Launch: block_x = 64, grid_x = (M / 32) * ceil(B / 32) * 64, lds_bytes = 2304
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_df_bf16_mm_i8
.p2align 8
.type k_df_bf16_mm_i8,@function

// Fast 7-instruction symmetric INT8 pack of 4 consecutive floats (f0..f3, f0 even)
// using inv_e (even VGPR), inv_o (odd VGPR), and s25 = 0x80808080.
.macro Q4_FAST dst, f0, inv_e, inv_o
    v_dual_fmaak_f32 v[\f0 + 0], \inv_e, v[\f0 + 0], 0x43008000 :: v_dual_fmaak_f32 v[\f0 + 1], \inv_o, v[\f0 + 1], 0x43008000
    v_dual_fmaak_f32 v[\f0 + 2], \inv_e, v[\f0 + 2], 0x43008000 :: v_dual_fmaak_f32 v[\f0 + 3], \inv_o, v[\f0 + 3], 0x43008000
    v_cvt_pk_u8_f32  \dst, v[\f0 + 0], 0, 0
    v_cvt_pk_u8_f32  \dst, v[\f0 + 1], 1, \dst
    v_cvt_pk_u8_f32  \dst, v[\f0 + 2], 2, \dst
    v_cvt_pk_u8_f32  \dst, v[\f0 + 3], 3, \dst
    v_xor_b32_e32    \dst, s25, \dst
.endm

k_df_bf16_mm_i8:
    s_load_b256 s[4:11], s[0:1], 0x0        // s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=B
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s14, s10, 5                  // n_nb = M / 32
    s_mov_b32 s12, 0
.Ldiv_lp:
    s_cmp_lt_u32 s2, s14
    s_cbranch_scc1 .Ldiv_done
    s_sub_u32 s2, s2, s14
    s_add_u32 s12, s12, 1
    s_branch .Ldiv_lp
.Ldiv_done:
    s_mov_b32 s13, s2                       // nb

    s_lshl_b32 s12, s12, 5                  // b_base = bt * 32
    s_sub_u32 s15, s11, s12
    s_cmp_lt_u32 s15, 32
    s_cbranch_scc1 .Lbcnt_ok
    s_mov_b32 s15, 32
.Lbcnt_ok:

    v_and_b32_e32 v1, 31, v0                // lane
    v_lshrrev_b32_e32 v2, 5, v0
    v_readfirstlane_b32 s16, v2             // wave (0 or 1)
    s_lshl_b32 s17, s13, 5
    s_lshl_b32 s18, s16, 4
    s_add_u32 s17, s17, s18                 // n_wave

    s_mov_b32 s18, 13312
    s_mul_i32 s19, s17, s18
    s_add_u32 s6, s6, s19
    s_addc_u32 s7, s7, 0

    s_mov_b32 s19, 26624
    s_mul_i32 s20, s12, s19
    s_add_u32 s8, s8, s20
    s_addc_u32 s9, s9, 0

    s_lshl_b32 s21, s10, 2                  // y_stride = M * 4
    s_mul_i32 s20, s12, s21
    s_lshl_b32 s22, s17, 2
    s_add_u32 s20, s20, s22
    s_add_u32 s4, s4, s20
    s_addc_u32 s5, s5, 0

    s_mov_b32 s24, 0xFFFF0000
    s_mov_b32 s25, 0x80808080
    s_mov_b32 s26, 0x42FE0000
    s_mov_b32 s28, 0x7FFFFFFF

    v_and_b32_e32 v2, 15, v1                // col (0..15)
    v_lshrrev_b32_e32 v3, 4, v1             // half (0 or 1)

    // W_bf16 offset: half=0 loads k=0..31 (+0..+48), half=1 loads k=32..63 (+64..+112)
    v_mul_lo_u32 v4, s18, v2
    v_lshlrev_b32_e32 v5, 6, v3             // half * 64
    v_add_nc_u32_e32 v4, v4, v5

    // Cooperative X_f32 loader (64 threads = 32 rows x 2 threads/row)
    v_lshrrev_b32_e32 v5, 1, v0             // x_row (0..31)
    v_and_b32_e32 v24, 1, v0                // x_half (0 or 1)
    s_sub_u32 s22, s15, 1
    v_min_u32_e32 v6, s22, v5
    v_mul_lo_u32 v6, s19, v6
    v_lshlrev_b32_e32 v7, 7, v24            // x_half * 128
    v_add_nc_u32_e32 v5, v6, v7             // X_f32 global offset

    // LDS map (2,304 B):
    //   0    .. 2047 : X_i8[32 rows, 64 B] (v6 = x_row * 64 + x_half * 32)
    //   2048 .. 2175 : d_x[32] in even/odd 16-row blocks for ds_load_b128:
    //                  blk = x_row >> 4 (0 or 1), sub = x_row & 15
    //                  offset = 2048 + blk*64 + (sub&1)*32 + (sub>>1)*4
    v_lshrrev_b32_e32 v6, 1, v0             // x_row
    v_and_b32_e32 v7, 16, v6                // blk * 16
    v_lshlrev_b32_e32 v7, 2, v7             // blk * 64
    v_and_b32_e32 v25, 1, v6                // sub & 1
    v_lshlrev_b32_e32 v25, 5, v25           // (sub & 1) * 32
    v_add_nc_u32_e32 v7, v7, v25
    v_and_b32_e32 v25, 15, v6
    v_lshrrev_b32_e32 v25, 1, v25           // sub >> 1
    v_lshlrev_b32_e32 v25, 2, v25           // (sub >> 1) * 4
    v_add_nc_u32_e32 v7, v7, v25
    v_add_nc_u32_e32 v7, 2048, v7           // v7 = LDS d_x store addr

    v_lshlrev_b32_e32 v6, 6, v6             // x_row * 64
    v_lshlrev_b32_e32 v25, 5, v24           // x_half * 32
    v_add_nc_u32_e32 v6, v6, v25            // v6 = LDS X_i8 store addr

    v_lshlrev_b32_e32 v25, 6, v2            // col * 64 (replicated WMMA A read)
    v_lshlrev_b32_e32 v26, 5, v3            // half * 32
    v_add_nc_u32_e32 v26, 2048, v26         // d_x ds_load_b128 base (+0,+16 for t0..15; +64,+80 for t16..31)

    v_xor_b32_e32 v27, 16, v1
    v_lshlrev_b32_e32 v27, 2, v27           // (lane ^ 16) * 4

    .irp r, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
        v_mov_b32_e32 v\r, 0
    .endr

    s_mov_b32 s23, 0
    s_mov_b32 s29, 104

.Lk_loop:
    global_load_b128 v[64:67], v5, s[8:9] offset:0
    global_load_b128 v[68:71], v5, s[8:9] offset:16
    global_load_b128 v[72:75], v5, s[8:9] offset:32
    global_load_b128 v[76:79], v5, s[8:9] offset:48
    global_load_b128 v[80:83], v5, s[8:9] offset:64
    global_load_b128 v[84:87], v5, s[8:9] offset:80
    global_load_b128 v[88:91], v5, s[8:9] offset:96
    global_load_b128 v[92:95], v5, s[8:9] offset:112

    global_load_b128 v[44:47], v4, s[6:7] offset:0
    global_load_b128 v[48:51], v4, s[6:7] offset:16
    global_load_b128 v[52:55], v4, s[6:7] offset:32
    global_load_b128 v[56:59], v4, s[6:7] offset:48

    s_add_u32 s6, s6, 128
    s_addc_u32 s7, s7, 0
    s_add_u32 s8, s8, 256
    s_addc_u32 s9, s9, 0

    // Quantize X_f32 -> X_i8 + d_x in LDS while W loads complete
    s_waitcnt vmcnt(4)
    v_and_b32_e32 v104, s28, v64
    v_and_b32_e32 v105, s28, v65
    .irp k, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30
        v_and_b32_e32 v106, s28, v[64 + \k]
        v_and_b32_e32 v107, s28, v[65 + \k]
        v_dual_max_f32 v104, v104, v106 :: v_dual_max_f32 v105, v105, v107
    .endr
    v_max_f32_e32 v104, v104, v105
    v_max_f32_dpp v104, v104, v104 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

    v_mul_f32_e32 v106, 0x3C010204, v104    // d_x
    v_rcp_f32_e32 v62, v104
    v_mul_f32_e32 v62, s26, v62
    v_cmp_lt_f32_e32 vcc_lo, 0, v104
    v_cndmask_b32_e32 v62, 0, v62, vcc_lo
    v_mov_b32_e32 v63, v62

    .irp q, 0, 1, 2, 3, 4, 5, 6, 7
        Q4_FAST v[96 + \q], (64 + \q * 4), v62, v63
    .endr
    ds_store_b128 v6, v[96:99] offset:0
    ds_store_b128 v6, v[100:103] offset:16

    v_cmp_eq_u32_e32 vcc_lo, 0, v24
    s_and_saveexec_b32 s30, vcc_lo
    ds_store_b32 v7, v106
    s_mov_b32 exec_lo, s30

    // Wait for W_bf16 (v[44:59]) -> each half quantizes 32 bf16s -> 8 dwords -> bpermute to full 16 dwords
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v104, 0
    v_mov_b32_e32 v105, 0
    .irp w, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        v_lshlrev_b32_e32 v106, 16, v[44 + \w]
        v_and_b32_e32     v107, s24, v[44 + \w]
        v_and_b32_e32     v106, s28, v106
        v_and_b32_e32     v107, s28, v107
        v_dual_max_f32 v104, v104, v106 :: v_dual_max_f32 v105, v105, v107
    .endr
    v_max_f32_e32 v104, v104, v105
    ds_bpermute_b32 v105, v27, v104
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v104, v104, v105

    v_mul_f32_e32 v60, 0x3C010204, v104     // d_w (even)
    v_mov_b32_e32 v61, v60                  // d_w (odd)
    v_rcp_f32_e32 v62, v104
    v_mul_f32_e32 v62, s26, v62
    v_cmp_lt_f32_e32 vcc_lo, 0, v104
    v_cndmask_b32_e32 v62, 0, v62, vcc_lo
    v_mov_b32_e32 v63, v62

    .irp q, 0, 1, 2, 3, 4, 5, 6, 7
        v_lshlrev_b32_e32 v64, 16, v[44 + \q * 2 + 0]
        v_and_b32_e32     v65, s24, v[44 + \q * 2 + 0]
        v_lshlrev_b32_e32 v66, 16, v[44 + \q * 2 + 1]
        v_and_b32_e32     v67, s24, v[44 + \q * 2 + 1]
        Q4_FAST v[96 + \q], 64, v62, v63
    .endr

    // Replicate k=0..31 (v[28:35]) and k=32..63 (v[36:43]) across both half-waves
    .irp q, 0, 1, 2, 3, 4, 5, 6, 7
        ds_bpermute_b32 v[104 + \q], v27, v[96 + \q]
    .endr
    s_waitcnt lgkmcnt(0)
    s_barrier

    v_cmp_eq_u32_e32 vcc_lo, 0, v3          // vcc = (half == 0)
    .irp q, 0, 1, 2, 3, 4, 5, 6, 7
        v_cndmask_b32_e32 v[28 + \q], v[104 + \q], v[96 + \q], vcc_lo
        v_cndmask_b32_e32 v[36 + \q], v[96 + \q], v[104 + \q], vcc_lo
    .endr

    // Tokens 0..15: 4x INT8 WMMA + VOPD scale fold
    ds_load_b128 v[44:47], v25 offset:0
    ds_load_b128 v[48:51], v25 offset:16
    ds_load_b128 v[52:55], v25 offset:32
    ds_load_b128 v[56:59], v25 offset:48
    ds_load_b128 v[64:67], v26 offset:0
    ds_load_b128 v[68:71], v26 offset:16
    s_waitcnt lgkmcnt(5)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[44:47], v[28:31], 0 neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(4)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[48:51], v[32:35], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(3)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[52:55], v[36:39], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(2)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[56:59], v[40:43], v[72:79] neg_lo:[1,1,0]

    s_waitcnt lgkmcnt(0)
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \t], v[72 + \t]
    .endr
    .irp t, 0, 2, 4, 6
        v_dual_mul_f32  v[64 + \t], v60, v[64 + \t] :: v_dual_mul_f32  v[65 + \t], v61, v[65 + \t]
        v_dual_fmac_f32 v[8  + \t], v[64 + \t], v[72 + \t] :: v_dual_fmac_f32 v[9 + \t], v[65 + \t], v[73 + \t]
    .endr

    // Tokens 16..31 (if b_cnt > 16): reuse replicated W_i8 in v[28:43]
    s_cmp_gt_u32 s15, 16
    s_cbranch_scc0 .Lskip_hi16

    ds_load_b128 v[44:47], v25 offset:1024
    ds_load_b128 v[48:51], v25 offset:1040
    ds_load_b128 v[52:55], v25 offset:1056
    ds_load_b128 v[56:59], v25 offset:1072
    ds_load_b128 v[64:67], v26 offset:64
    ds_load_b128 v[68:71], v26 offset:80
    s_waitcnt lgkmcnt(5)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[44:47], v[28:31], 0 neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(4)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[48:51], v[32:35], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(3)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[52:55], v[36:39], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(2)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[56:59], v[40:43], v[72:79] neg_lo:[1,1,0]

    s_waitcnt lgkmcnt(0)
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \t], v[72 + \t]
    .endr
    .irp t, 0, 2, 4, 6
        v_dual_mul_f32  v[64 + \t], v60, v[64 + \t] :: v_dual_mul_f32  v[65 + \t], v61, v[65 + \t]
        v_dual_fmac_f32 v[16 + \t], v[64 + \t], v[72 + \t] :: v_dual_fmac_f32 v[17 + \t], v[65 + \t], v[73 + \t]
    .endr

.Lskip_hi16:
    s_barrier
    s_add_u32 s23, s23, 1
    s_cmp_lt_u32 s23, s29
    s_cbranch_scc1 .Lk_loop

    // Store y[b_base + 2*t + half, n_wave + col] for tokens 0..15
    v_lshlrev_b32_e32 v44, 2, v2            // col * 4
    v_mov_b32_e32 v45, v3                   // m = half (step +2)
    v_mul_lo_u32 v46, s21, v45
    v_add_nc_u32_e32 v46, v46, v44
    s_lshl_b32 s22, s21, 1                  // 2 * y_stride

    s_mov_b32 s30, exec_lo
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s15, v45
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lst0_skip_\t
        global_store_b32 v46, v[8 + \t], s[4:5]
.Lst0_skip_\t:
        s_mov_b32 exec_lo, s30
        .if \t < 7
            v_add_nc_u32_e32 v45, 2, v45
            v_add_nc_u32_e32 v46, s22, v46
        .endif
    .endr

    s_cmp_gt_u32 s15, 16
    s_cbranch_scc0 .Ldone
    v_add_nc_u32_e32 v45, 16, v3            // m = 16 + half (step +2)
    v_mul_lo_u32 v46, s21, v45
    v_add_nc_u32_e32 v46, v46, v44

    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s15, v45
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lst1_skip_\t
        global_store_b32 v46, v[16 + \t], s[4:5]
.Lst1_skip_\t:
        s_mov_b32 exec_lo, s30
        .if \t < 7
            v_add_nc_u32_e32 v45, 2, v45
            v_add_nc_u32_e32 v46, s22, v46
        .endif
    .endr

.Ldone:
    s_endpgm
.size k_df_bf16_mm_i8, .-k_df_bf16_mm_i8

.rodata
.p2align 6
.amdhsa_kernel k_df_bf16_mm_i8
    .amdhsa_group_segment_fixed_size 2304
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 32
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 112
    .amdhsa_next_free_sgpr 40
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
