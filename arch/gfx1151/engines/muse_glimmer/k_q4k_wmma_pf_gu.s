// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_q4k_wmma_pf_gu.s
// Native RDNA3.5 (gfx1151) Fused FFN Gate+Up Q4_K x Q8_1 WMMA + SwiGLU + Q8_1
//
// ZERO-EXTRA-LDS, ZERO-EXTRA-VGPR Fused FFN Prefill Kernel (Lever M2):
//   - Same BM=64 x BN_total=128 tile as k_q4k_wmma_pf.s (block_x=256,
//     2M x 4N = 8 waves/WG, 21,504 B LDS, 126 VGPRs -> 24 waves/CU!).
//   - Computes BN_out=64 FFN channels per WG (312 M-tiles for D_FF=19968):
//       * nx = 0, 1: Gate[wg_m*64 + 0..31] and Gate[wg_m*64 + 32..63]
//       * nx = 2, 3: Up  [wg_m*64 + 0..31] and Up  [wg_m*64 + 32..63]
//   - 2-pass epilogue reuses the ALREADY-ALLOCATED 21,504 B LDS (16,384 B/pass
//     = Gate[32,64] + Up[32,64]) to compute exact silu(g)*u + Q8_1 directly
//     into ACT_FFN_Q8 -> eliminates 276 GB ACT_FFN_GU DRAM traffic @ 16K!
//
// Launch: block_x = 256, grid_x = (M / 128) * ceil(B / 64) * 256 (= M * 2 * n_btiles),
//         lds_bytes = 21504
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_q4k_wmma_pf_gu
.p2align 8
.type k_q4k_wmma_pf_gu,@function

.macro VOPD_SCALE_ACC4 c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3, wds
    v_cvt_f32_i32_e32 \c0_0, \c0_0
    v_cvt_f32_i32_e32 \c0_1, \c0_1
    v_cvt_f32_i32_e32 \c0_2, \c0_2
    v_cvt_f32_i32_e32 \c0_3, \c0_3
    v_cvt_f32_i32_e32 \c1_0, \c1_0
    v_cvt_f32_i32_e32 \c1_1, \c1_1
    v_cvt_f32_i32_e32 \c1_2, \c1_2
    v_cvt_f32_i32_e32 \c1_3, \c1_3

    s_waitcnt lgkmcnt(\wds)

    v_dual_mul_f32 \c0_0, v56, \c0_0 :: v_dual_mul_f32 \c0_1, v58, \c0_1
    v_dual_mul_f32 \c0_2, v60, \c0_2 :: v_dual_mul_f32 \c0_3, v62, \c0_3
    v_dual_mul_f32 \c1_0, v56, \c1_0 :: v_dual_mul_f32 \c1_1, v58, \c1_1
    v_dual_mul_f32 \c1_2, v60, \c1_2 :: v_dual_mul_f32 \c1_3, v62, \c1_3

    v_dual_fmac_f32 \a0_0, v118, \c0_0 :: v_dual_fmac_f32 \a1_1, v119, \c1_1
    v_dual_fmac_f32 \a1_0, v119, \c1_0 :: v_dual_fmac_f32 \a0_1, v118, \c0_1
    v_dual_fmac_f32 \a0_2, v118, \c0_2 :: v_dual_fmac_f32 \a1_3, v119, \c1_3
    v_dual_fmac_f32 \a1_2, v119, \c1_2 :: v_dual_fmac_f32 \a0_3, v118, \c0_3

    v_dual_fmac_f32 \a0_0, v120, v57 :: v_dual_fmac_f32 \a1_1, v121, v59
    v_dual_fmac_f32 \a1_0, v121, v57 :: v_dual_fmac_f32 \a0_1, v120, v59
    v_dual_fmac_f32 \a0_2, v120, v61 :: v_dual_fmac_f32 \a1_3, v121, v63
    v_dual_fmac_f32 \a1_2, v121, v61 :: v_dual_fmac_f32 \a0_3, v120, v63
.endm

.macro WMMA_Q4K_MSUB_2N sb8, m_sub, va_lo, va_hi, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7
    s_waitcnt lgkmcnt(0)

    v_wmma_i32_16x16x16_iu8 v[32:39],   v[40:43], v[48:51],   0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[102:109], v[40:43], v[110:113], 0 neg_lo:[1,1,0]
    ds_load_b128 v[56:59], v3 offset:(\m_sub * 5376 + \sb8 * 160 + 0)
    v_wmma_i32_16x16x16_iu8 v[32:39],   v[44:47], v[52:55],   v[32:39]   neg_lo:[1,1,0]
    ds_load_b128 v[60:63], v3 offset:(\m_sub * 5376 + \sb8 * 160 + 16)
    v_wmma_i32_16x16x16_iu8 v[102:109], v[44:47], v[114:117], v[102:109] neg_lo:[1,1,0]

    VOPD_SCALE_ACC4 v32, v33, v34, v35, v102, v103, v104, v105, \a0_0, \a0_1, \a0_2, \a0_3, \a1_0, \a1_1, \a1_2, \a1_3, 0

    ds_load_b128 v[56:59], v3 offset:(\m_sub * 5376 + \sb8 * 160 + 32)
    ds_load_b128 v[60:63], v3 offset:(\m_sub * 5376 + \sb8 * 160 + 48)
    .if \m_sub == 0
        ds_load_b128 v[40:43], \va_lo offset:(5376 + \sb8 * 256)
        ds_load_b128 v[44:47], \va_hi offset:(5376 + \sb8 * 256)
        VOPD_SCALE_ACC4 v36, v37, v38, v39, v106, v107, v108, v109, \a0_4, \a0_5, \a0_6, \a0_7, \a1_4, \a1_5, \a1_6, \a1_7, 2
    .else
        VOPD_SCALE_ACC4 v36, v37, v38, v39, v106, v107, v108, v109, \a0_4, \a0_5, \a0_6, \a0_7, \a1_4, \a1_5, \a1_6, \a1_7, 0
    .endif
.endm

.macro WMMA_Q4K_SUB_PF sb8
    .if (\sb8 & 1) == 0
        ds_load_b128 v[40:43], v2   offset:(\sb8 * 256)
        ds_load_b128 v[44:47], v122 offset:(\sb8 * 256)
    .else
        ds_load_b128 v[40:43], v123 offset:(\sb8 * 256)
        ds_load_b128 v[44:47], v124 offset:(\sb8 * 256)
    .endif
    .if \sb8 < 4
        v_bfe_u32 v118, v20, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v119, v98, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v120, v21, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v121, v99, ((\sb8 & 3) * 8), 8
    .else
        v_bfe_u32 v118, v22,  ((\sb8 & 3) * 8), 8
        v_bfe_u32 v119, v100, ((\sb8 & 3) * 8), 8
        v_bfe_u32 v120, v23,  ((\sb8 & 3) * 8), 8
        v_bfe_u32 v121, v101, ((\sb8 & 3) * 8), 8
    .endif
    v_cvt_f32_u32_e32 v118, v118
    v_cvt_f32_u32_e32 v119, v119
    v_cvt_f32_u32_e32 v120, v120
    v_cvt_f32_u32_e32 v121, v121
    v_dual_mul_f32 v118, v17, v118 :: v_dual_mul_f32 v119, v96, v119
    v_dual_mul_f32 v120, v18, v120 :: v_dual_mul_f32 v121, v97, v121

    .if \sb8 == 7
        s_add_u32 s28, s18, 1
        s_cmp_lt_u32 s28, s17
        s_cbranch_scc0 .Lno_next_w_\@
        global_load_b128 v[20:23],  v4, s[6:7]   offset:144
        global_load_b128 v[98:101], v4, s[30:31] offset:144
        global_load_b128 v[24:27],  v4, s[6:7]   offset:160
        global_load_b128 v[28:31],  v4, s[6:7]   offset:176
        global_load_b128 v[64:67],  v4, s[30:31] offset:160
        global_load_b128 v[68:71],  v4, s[30:31] offset:176
.Lno_next_w_\@:
    .endif

    .if (\sb8 & 1) == 0
        WMMA_Q4K_MSUB_2N \sb8, 0, v2, v122, v8, v9, v10, v11, v12, v13, v14, v15, v72, v73, v74, v75, v76, v77, v78, v79
    .else
        WMMA_Q4K_MSUB_2N \sb8, 0, v123, v124, v8, v9, v10, v11, v12, v13, v14, v15, v72, v73, v74, v75, v76, v77, v78, v79
    .endif

    s_cmp_lt_u32 16, s15
    s_cbranch_scc0 .Lsub_skip_\@
    .if (\sb8 & 1) == 0
        WMMA_Q4K_MSUB_2N \sb8, 1, v2, v122, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95
    .else
        WMMA_Q4K_MSUB_2N \sb8, 1, v123, v124, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95
    .endif
    s_branch .Lsub_done_\@
.Lsub_skip_\@:
    s_waitcnt lgkmcnt(0)
.Lsub_done_\@:
.endm

.macro WMMA_Q4K_GROUP_PF g, next_off
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v48,  s26, v24
    v_and_b32_e32 v49,  s26, v25
    v_and_b32_e32 v50,  s26, v26
    v_and_b32_e32 v51,  s26, v27
    v_and_b32_e32 v52,  s26, v28
    v_and_b32_e32 v53,  s26, v29
    v_and_b32_e32 v54,  s26, v30
    v_and_b32_e32 v55,  s26, v31
    v_and_b32_e32 v110, s26, v64
    v_and_b32_e32 v111, s26, v65
    v_and_b32_e32 v112, s26, v66
    v_and_b32_e32 v113, s26, v67
    v_and_b32_e32 v114, s26, v68
    v_and_b32_e32 v115, s26, v69
    v_and_b32_e32 v116, s26, v70
    v_and_b32_e32 v117, s26, v71
    WMMA_Q4K_SUB_PF (\g * 2 + 0)

    v_lshrrev_b32_e32 v48,  4, v24
    v_lshrrev_b32_e32 v49,  4, v25
    v_lshrrev_b32_e32 v50,  4, v26
    v_lshrrev_b32_e32 v51,  4, v27
    v_lshrrev_b32_e32 v52,  4, v28
    v_lshrrev_b32_e32 v53,  4, v29
    v_lshrrev_b32_e32 v54,  4, v30
    v_lshrrev_b32_e32 v55,  4, v31
    v_lshrrev_b32_e32 v110, 4, v64
    v_lshrrev_b32_e32 v111, 4, v65
    v_lshrrev_b32_e32 v112, 4, v66
    v_lshrrev_b32_e32 v113, 4, v67
    v_lshrrev_b32_e32 v114, 4, v68
    v_lshrrev_b32_e32 v115, 4, v69
    v_lshrrev_b32_e32 v116, 4, v70
    v_lshrrev_b32_e32 v117, 4, v71
    .if \next_off >= 0
        global_load_b128 v[24:27], v4, s[6:7]   offset:(\next_off + 0)
        global_load_b128 v[28:31], v4, s[6:7]   offset:(\next_off + 16)
        global_load_b128 v[64:67], v4, s[30:31] offset:(\next_off + 0)
        global_load_b128 v[68:71], v4, s[30:31] offset:(\next_off + 16)
    .endif
    v_and_b32_e32 v48,  s26, v48
    v_and_b32_e32 v49,  s26, v49
    v_and_b32_e32 v50,  s26, v50
    v_and_b32_e32 v51,  s26, v51
    v_and_b32_e32 v52,  s26, v52
    v_and_b32_e32 v53,  s26, v53
    v_and_b32_e32 v54,  s26, v54
    v_and_b32_e32 v55,  s26, v55
    v_and_b32_e32 v110, s26, v110
    v_and_b32_e32 v111, s26, v111
    v_and_b32_e32 v112, s26, v112
    v_and_b32_e32 v113, s26, v113
    v_and_b32_e32 v114, s26, v114
    v_and_b32_e32 v115, s26, v115
    v_and_b32_e32 v116, s26, v116
    v_and_b32_e32 v117, s26, v117
    WMMA_Q4K_SUB_PF (\g * 2 + 1)
.endm

// Native gfx1151 Wave32 FP32 -> Q8_1 quantizer (val=v20, gid=v21, base=s[34:35],
// uses v[24:35] and s[38:43] — preserves v[8:15] & v[72:95]!)
.macro WAVE32_QUANT_Q8_1_GFX11
    v_and_b32_e32     v24, 31, v0                   // lane
    v_lshrrev_b32_e32 v25, 5, v21
    v_readfirstlane_b32 s40, v25
    s_mul_i32         s40, s40, 40
    s_add_u32         s38, s34, s40
    s_addc_u32        s39, s35, 0

    // amax = max_lane(|val|) -> v25
    v_and_b32_e32     v25, 0x7FFFFFFF, v20
    .irp xor_k, 1, 2, 4, 8, 16
        v_xor_b32_e32     v26, \xor_k, v24
        v_lshlrev_b32_e32 v26, 2, v26
        ds_bpermute_b32   v27, v26, v25
        s_waitcnt         lgkmcnt(0)
        v_max_f32_e32     v25, v25, v27
    .endr

    // d = amax / 127.0 -> v28; inv_d = amax > 0 ? 127/amax : 0 -> v26
    v_mul_f32_e32     v28, 0x3C010204, v25
    v_rcp_f32_e32     v26, v25
    v_mul_f32_e32     v26, 0x42FE0000, v26
    v_cmp_lt_f32_e32  vcc_lo, 0, v25
    v_cndmask_b32_e32 v26, 0, v26, vcc_lo

    // q_f = clamp(rndne(val * inv_d), -127, 127) -> v27; q_i -> v29
    v_mul_f32_e32     v27, v20, v26
    v_rndne_f32_e32   v27, v27
    v_min_f32_e32     v27, 0x42FE0000, v27
    v_max_f32_e32     v27, 0xC2FE0000, v27
    v_cvt_i32_f32_e32 v29, v27

    // s = d * sum(q_f) -> v30
    v_mov_b32_e32     v30, v27
    .irp xor_k, 1, 2, 4, 8, 16
        v_xor_b32_e32     v26, \xor_k, v24
        v_lshlrev_b32_e32 v26, 2, v26
        ds_bpermute_b32   v31, v26, v30
        s_waitcnt         lgkmcnt(0)
        v_add_f32_e32     v30, v30, v31
    .endr
    v_mul_f32_e32     v30, v28, v30

    // Pack 4 bytes into lanes 0..7 -> v32
    v_and_b32_e32     v29, 0xFF, v29
    v_lshlrev_b32_e32 v26, 4, v24
    v_add_nc_u32_e32  v27, 4, v26
    v_add_nc_u32_e32  v31, 8, v26
    v_add_nc_u32_e32  v25, 12, v26
    ds_bpermute_b32   v32, v26, v29
    ds_bpermute_b32   v33, v27, v29
    ds_bpermute_b32   v34, v31, v29
    ds_bpermute_b32   v35, v25, v29
    s_waitcnt         lgkmcnt(0)

    v_lshlrev_b32_e32 v33, 8, v33
    v_or_b32_e32      v32, v32, v33
    v_lshlrev_b32_e32 v34, 16, v34
    v_or_b32_e32      v32, v32, v34
    v_lshlrev_b32_e32 v35, 24, v35
    v_or_b32_e32      v32, v32, v35

    v_lshlrev_b32_e32 v26, 2, v24
    v_cmp_gt_u32_e32  vcc_lo, 8, v24
    s_and_saveexec_b32 s42, vcc_lo
    global_store_b32  v26, v32, s[38:39] offset:8

    v_cmp_eq_u32_e32  vcc_lo, 0, v24
    s_and_saveexec_b32 s43, vcc_lo
    global_store_b32  v26, v28, s[38:39] offset:0
    global_store_b32  v26, v30, s[38:39] offset:4
    s_mov_b32         exec_lo, s42
.endm

k_q4k_wmma_pf_gu:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)

    // Decompose 1D tgid_x (s2) -> wg_m (s2), wg_b (s24)
    s_add_u32 s28, s12, 63
    s_lshr_b32 s28, s28, 6

    s_cmp_eq_u32 s28, 8
    s_cbranch_scc1 .Ldiv_8
    s_cmp_eq_u32 s28, 4
    s_cbranch_scc1 .Ldiv_4
    s_cmp_eq_u32 s28, 2
    s_cbranch_scc1 .Ldiv_2
    s_cmp_eq_u32 s28, 1
    s_cbranch_scc1 .Ldiv_1
    s_cmp_eq_u32 s28, 6
    s_cbranch_scc1 .Ldiv_6
    s_cmp_eq_u32 s28, 3
    s_cbranch_scc1 .Ldiv_3

    s_mov_b32 s24, s2
    s_mov_b32 s2, 0
.Ldiv_gen_lp:
    s_cmp_ge_u32 s24, s28
    s_cbranch_scc0 .Ldiv_done
    s_sub_u32 s24, s24, s28
    s_add_u32 s2, s2, 1
    s_branch .Ldiv_gen_lp

.Ldiv_8:
    s_and_b32 s24, s2, 7
    s_lshr_b32 s2, s2, 3
    s_branch .Ldiv_done
.Ldiv_4:
    s_and_b32 s24, s2, 3
    s_lshr_b32 s2, s2, 2
    s_branch .Ldiv_done
.Ldiv_2:
    s_and_b32 s24, s2, 1
    s_lshr_b32 s2, s2, 1
    s_branch .Ldiv_done
.Ldiv_1:
    s_mov_b32 s24, 0
    s_branch .Ldiv_done
.Ldiv_6:
    s_lshr_b32 s29, s2, 1
    s_mul_i32 s29, s29, 21846
    s_lshr_b32 s29, s29, 16
    s_mul_i32 s24, s29, 6
    s_sub_u32 s24, s2, s24
    s_mov_b32 s2, s29
    s_branch .Ldiv_done
.Ldiv_3:
    s_mul_i32 s29, s2, 21846
    s_lshr_b32 s29, s29, 16
    s_mul_i32 s24, s29, 3
    s_sub_u32 s24, s2, s24
    s_mov_b32 s2, s29

.Ldiv_done:
    // wg_tok_base = wg_b * 64 -> s24; wg_n_tok = min(64, B - wg_tok_base) -> s29
    s_lshl_b32 s24, s24, 6
    s_sub_u32 s29, s12, s24
    s_cmp_lt_u32 s29, 64
    s_cbranch_scc1 .Lwg_ntok_ok
    s_mov_b32 s29, 64
.Lwg_ntok_ok:

    // 2M x 4N wave geometry (Gate/Up paired!)
    v_lshrrev_b32_e32 v55, 5, v0
    v_readfirstlane_b32 s21, v55
    s_lshr_b32 s23, s21, 2                // s23 = my (0..1)
    s_and_b32  s21, s21, 3                // s21 = nx (0..3: bit1=is_up, bit0=blk)

    // wave_n_tok (s15) = clamp(wg_n_tok - my*32, 0, 32)
    s_lshl_b32 s28, s23, 5
    s_cmp_lt_u32 s28, s29
    s_cbranch_scc1 .Lwave_has_tok
    s_mov_b32 s15, 0
    s_branch .Lwave_ntok_ok
.Lwave_has_tok:
    s_sub_u32 s15, s29, s28
    s_cmp_lt_u32 s15, 32
    s_cbranch_scc1 .Lwave_ntok_ok
    s_mov_b32 s15, 32
.Lwave_ntok_ok:

    // row_base = wg_m * 64 + (nx & 1) * 32 + (nx >> 1) * (M >> 1) -> s22
    s_lshl_b32 s22, s2, 6
    s_and_b32  s28, s21, 1
    s_lshl_b32 s28, s28, 5
    s_add_u32  s22, s22, s28
    s_lshr_b32 s28, s21, 1
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lrow_gate
    s_lshr_b32 s28, s10, 1                // M_half = M >> 1 (19968)
    s_add_u32  s22, s22, s28
.Lrow_gate:

    s_lshr_b32 s17, s11, 8
    s_mov_b32 s19, 144
    s_mov_b32 s20, 320
    s_mul_i32 s16, s17, s19

    // W0 (s[6:7]), W1 (s[30:31])
    s_mul_i32 s28, s22, s16
    s_add_u32 s6, s6, s28
    s_addc_u32 s7, s7, 0
    s_lshl_b32 s28, s16, 4
    s_add_u32 s30, s6, s28
    s_addc_u32 s31, s7, 0

    // X_ptr (s[8:9]) += wg_tok_base * x_stride
    s_mul_i32 s28, s24, s14
    s_add_u32 s8, s8, s28
    s_addc_u32 s9, s9, 0

    // out_q8_wg_base (s[4:5]) += wg_tok_base * y_stride
    s_mul_i32 s28, s24, s13
    s_add_u32 s4, s4, s28
    s_addc_u32 s5, s5, 0

    s_mov_b32 s18, 0
    s_mov_b32 s25, 0x3F3F3F3F
    s_mov_b32 s26, 0x0F0F0F0F
    s_mov_b32 s27, 0x30303030

    // Per-lane addressing (0-bank-conflict XOR-swizzled A!)
    s_mul_i32 s28, s23, 10752

    v_and_b32_e32 v54, 31, v0
    v_and_b32_e32 v55, 15, v54
    v_lshrrev_b32_e32 v17, 4, v54

    v_lshlrev_b32_e32 v2, 4, v55
    v_add_nc_u32_e32  v2, s28, v2
    v_xor_b32_e32     v122, 2, v55
    v_lshlrev_b32_e32 v122, 4, v122
    v_add_nc_u32_e32  v122, 2048, v122
    v_add_nc_u32_e32  v122, s28, v122
    v_xor_b32_e32     v123, 4, v55
    v_lshlrev_b32_e32 v123, 4, v123
    v_add_nc_u32_e32  v123, s28, v123
    v_xor_b32_e32     v124, 6, v55
    v_lshlrev_b32_e32 v124, 4, v124
    v_add_nc_u32_e32  v124, 2048, v124
    v_add_nc_u32_e32  v124, s28, v124

    v_lshlrev_b32_e32 v3, 6, v17
    v_add_nc_u32_e32  v3, 4096, v3
    v_add_nc_u32_e32  v3, s28, v3

    v_mul_lo_u32 v4, v55, s16

    // Cooperative BM=64 X load addressing
    v_lshrrev_b32_e32 v54, 2, v0
    v_and_b32_e32     v18, 3, v0
    v_lshrrev_b32_e32 v55, 4, v54
    v_and_b32_e32     v17, 15, v54
    v_mul_lo_u32      v55, v55, 5376

    v_and_b32_e32     v19, 1, v18
    v_lshrrev_b32_e32 v52, 1, v18

    v_mul_lo_u32      v6, v54, s14
    v_mul_lo_u32      v32, v52, 40
    v_add_nc_u32_e32  v6, v6, v32
    v_lshlrev_b32_e32 v32, 4, v19
    v_add_nc_u32_e32  v32, 8, v32
    v_add_nc_u32_e32  v6, v6, v32

    v_lshlrev_b32_e32 v32, 1, v18
    v_xor_b32_e32     v32, v17, v32
    v_lshlrev_b32_e32 v1,  4, v32
    v_lshlrev_b32_e32 v32, 8, v52
    v_add_nc_u32_e32  v1,  v1, v32
    v_lshlrev_b32_e32 v32, 11, v19
    v_add_nc_u32_e32  v1,  v1, v32
    v_add_nc_u32_e32  v1,  v1, v55

    v_mul_lo_u32      v7, v54, s14
    v_mul_lo_u32      v32, v18, 40
    v_add_nc_u32_e32  v7, v7, v32

    v_mul_lo_u32      v16, v18, 160
    v_and_b32_e32     v32, 1, v17
    v_lshlrev_b32_e32 v32, 6, v32
    v_add_nc_u32_e32  v16, v16, v32
    v_lshrrev_b32_e32 v32, 1, v17
    v_lshlrev_b32_e32 v32, 3, v32
    v_add_nc_u32_e32  v16, v16, v32
    v_add_nc_u32_e32  v16, 4096, v16
    v_add_nc_u32_e32  v16, v16, v55

    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15, v72, v73, v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95
        v_mov_b32_e32 \reg, 0
    .endr

    global_load_b128 v[20:23],  v4, s[6:7]   offset:0
    global_load_b128 v[98:101], v4, s[30:31] offset:0
    global_load_b128 v[24:27],  v4, s[6:7]   offset:16
    global_load_b128 v[28:31],  v4, s[6:7]   offset:32
    global_load_b128 v[64:67],  v4, s[30:31] offset:16
    global_load_b128 v[68:71],  v4, s[30:31] offset:32

.Lsb_loop:
    s_cmp_eq_u32 s29, 64
    s_cbranch_scc0 .Lload_x_partial

    global_load_b128 v[32:35], v6, s[8:9]
    global_load_b128 v[36:39], v6, s[8:9] offset:80
    global_load_b128 v[40:43], v6, s[8:9] offset:160
    global_load_b128 v[44:47], v6, s[8:9] offset:240
    global_load_b64  v[48:49], v7, s[8:9]
    global_load_b64  v[50:51], v7, s[8:9] offset:160

    s_waitcnt vmcnt(0)
    ds_store_b128 v1,  v[32:35] offset:0
    ds_store_b128 v1,  v[36:39] offset:512
    ds_store_b128 v1,  v[40:43] offset:1024
    ds_store_b128 v1,  v[44:47] offset:1536
    ds_store_b64  v16, v[48:49] offset:0
    ds_store_b64  v16, v[50:51] offset:640
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_branch .Lx_loaded

.Lload_x_partial:
    .irp reg, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51
        v_mov_b32_e32 \reg, 0
    .endr
    v_lshrrev_b32_e32 v54, 2, v0
    v_cmp_gt_u32_e32 vcc_lo, s29, v54
    s_and_saveexec_b32 s28, vcc_lo
    global_load_b128 v[32:35], v6, s[8:9]
    global_load_b128 v[36:39], v6, s[8:9] offset:80
    global_load_b128 v[40:43], v6, s[8:9] offset:160
    global_load_b128 v[44:47], v6, s[8:9] offset:240
    global_load_b64  v[48:49], v7, s[8:9]
    global_load_b64  v[50:51], v7, s[8:9] offset:160
    s_mov_b32 exec_lo, s28
    s_waitcnt vmcnt(0)
    ds_store_b128 v1,  v[32:35] offset:0
    ds_store_b128 v1,  v[36:39] offset:512
    ds_store_b128 v1,  v[40:43] offset:1024
    ds_store_b128 v1,  v[44:47] offset:1536
    ds_store_b64  v16, v[48:49] offset:0
    ds_store_b64  v16, v[50:51] offset:640
    s_waitcnt lgkmcnt(0)
    s_barrier

.Lx_loaded:
    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Lsb_skip_wave

    v_cvt_f32_f16_e32 v17, v20
    v_lshrrev_b32_e32 v18, 16, v20
    v_cvt_f32_f16_e32 v18, v18
    v_mul_f32_e32 v18, -1.0, v18

    v_and_b32_e32 v20, s25, v21
    v_and_b32_e32 v5,  s25, v22
    v_and_b32_e32 v19, s26, v23
    v_lshrrev_b32_e32 v48, 2, v21
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v19, v19, v48
    v_lshrrev_b32_e32 v23, 4, v23
    v_and_b32_e32 v23, s26, v23
    v_lshrrev_b32_e32 v48, 2, v22
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v23, v23, v48
    v_mov_b32_e32 v21, v5
    v_mov_b32_e32 v22, v19

    v_cvt_f32_f16_e32 v96, v98
    v_lshrrev_b32_e32 v97, 16, v98
    v_cvt_f32_f16_e32 v97, v97
    v_mul_f32_e32 v97, -1.0, v97

    v_and_b32_e32 v98, s25, v99
    v_and_b32_e32 v5,  s25, v100
    v_and_b32_e32 v19, s26, v101
    v_lshrrev_b32_e32 v48, 2, v99
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v19, v19, v48
    v_lshrrev_b32_e32 v101, 4, v101
    v_and_b32_e32 v101, s26, v101
    v_lshrrev_b32_e32 v48, 2, v100
    v_and_b32_e32 v48, s27, v48
    v_or_b32_e32 v101, v101, v48
    v_mov_b32_e32 v99,  v5
    v_mov_b32_e32 v100, v19

    WMMA_Q4K_GROUP_PF 0, 48
    WMMA_Q4K_GROUP_PF 1, 80
    WMMA_Q4K_GROUP_PF 2, 112
    WMMA_Q4K_GROUP_PF 3, -1

.Lsb_skip_wave:
    s_barrier

    s_add_u32  s6,  s6,  s19
    s_addc_u32 s7,  s7,  0
    s_add_u32  s30, s30, s19
    s_addc_u32 s31, s31, 0
    s_add_u32  s8,  s8,  s20
    s_addc_u32 s9,  s9,  0
    s_add_u32  s18, s18, 1
    s_cmp_lt_u32 s18, s17
    s_cbranch_scc1 .Lsb_loop

    // =========================================================================
    // Fused 2-Pass SwiGLU + WAVE32_QUANT_Q8_1 Epilogue (16,384 B <= 21,504 B LDS)
    //   Preserves v[8:15] & v[72:95] across Pass 0 so my=1 waves keep accs!
    // =========================================================================
    s_lshl_b32 s33, s23, 2
    s_or_b32   s33, s33, s21              // s33 = wave_id (0..7)
    s_lshr_b32 s44, s33, 1                // tok_grp (0..3)
    s_lshl_b32 s44, s44, 3                // s44 = tok_grp * 8
    s_and_b32  s45, s33, 1                // blk_local (0..1)

    v_and_b32_e32     v1, 31, v0          // v1 = lane (0..31)
    s_lshl_b32        s28, s2, 1
    s_add_u32         s28, s28, s45       // blk_global
    s_lshl_b32        s28, s28, 5
    v_add_nc_u32_e32  v21, s28, v1        // v21 = gid
    s_lshl_b32        s45, s45, 7         // s45 = blk_local * 128

    // gfx1151 WMMA interleaved store addr:
    //   v36 = (nx >> 1)*8192 + half*256 + ((nx & 1)*32 + col)*4
    v_and_b32_e32     v22, 15, v1         // col (0..15)
    v_lshrrev_b32_e32 v23, 4, v1          // half (0..1)
    v_lshlrev_b32_e32 v36, 2, v22         // col * 4
    v_lshlrev_b32_e32 v23, 8, v23         // half * 256
    v_add_nc_u32_e32  v36, v36, v23
    s_and_b32         s28, s21, 1
    s_lshl_b32        s28, s28, 7         // (nx & 1) * 128
    v_add_nc_u32_e32  v36, s28, v36
    s_lshr_b32        s28, s21, 1
    s_lshl_b32        s28, s28, 13        // (nx >> 1) * 8192
    v_add_nc_u32_e32  v36, s28, v36

    // LDS read base v37 = tok_grp*8*256 + blk_local*128 + lane*4
    s_lshl_b32        s28, s44, 8
    s_add_u32         s28, s28, s45
    v_lshlrev_b32_e32 v37, 2, v1
    v_add_nc_u32_e32  v37, s28, v37

    s_mov_b32         s32, 0              // pass = 0 then 1

.Lepi_pass_lp:
    s_cmp_eq_u32      s23, s32
    s_cbranch_scc0    .Lepi_wait_lds

    // Store interleaved m0 (v8..v15, v72..v79) & m1 (v80..v87, v88..v95) to LDS!
    .macro EPI_ST_R idx, r0, r1, r2, r3
        ds_store_b32 v36, \r0 offset:(\idx * 512)
        ds_store_b32 v36, \r1 offset:(\idx * 512 + 64)
        ds_store_b32 v36, \r2 offset:(4096 + \idx * 512)
        ds_store_b32 v36, \r3 offset:(4096 + \idx * 512 + 64)
    .endm
    EPI_ST_R 0, v8,  v72, v80, v88
    EPI_ST_R 1, v9,  v73, v81, v89
    EPI_ST_R 2, v10, v74, v82, v90
    EPI_ST_R 3, v11, v75, v83, v91
    EPI_ST_R 4, v12, v76, v84, v92
    EPI_ST_R 5, v13, v77, v85, v93
    EPI_ST_R 6, v14, v78, v86, v94
    EPI_ST_R 7, v15, v79, v87, v95
    s_waitcnt lgkmcnt(0)

.Lepi_wait_lds:
    s_barrier

    s_lshl_b32        s37, s32, 5
    s_add_u32         s37, s37, s44       // t_wg
    v_mov_b32_e32     v38, v37            // running LDS read addr
    s_mov_b32         s36, 0              // t_idx = 0..7

.Lepi_tok_lp:
    s_cmp_lt_u32      s37, s29
    s_cbranch_scc0    .Lepi_tok_done

    ds_load_b32       v20, v38 offset:0
    ds_load_b32       v23, v38 offset:8192
    s_waitcnt         lgkmcnt(0)

    v_mul_f32_e32     v22, 0xBFB8AA3B, v20
    v_exp_f32_e32     v22, v22
    v_add_f32_e32     v22, 1.0, v22
    v_rcp_f32_e32     v22, v22
    v_mul_f32_e32     v20, v20, v22
    v_mul_f32_e32     v20, v20, v23

    s_mul_i32         s28, s37, s13
    s_add_u32         s34, s4, s28
    s_addc_u32        s35, s5, 0

    WAVE32_QUANT_Q8_1_GFX11

    v_add_nc_u32_e32  v38, 256, v38
    s_add_u32         s37, s37, 1
    s_add_u32         s36, s36, 1
    s_cmp_lt_u32      s36, 8
    s_cbranch_scc1    .Lepi_tok_lp

.Lepi_tok_done:
    s_cmp_eq_u32      s32, 0
    s_cbranch_scc0    .Lepilogue_done
    s_cmp_lt_u32      32, s29
    s_cbranch_scc0    .Lepilogue_done

    s_barrier
    s_mov_b32         s32, 1
    s_branch          .Lepi_pass_lp

.Lepilogue_done:
    s_endpgm
.Lk_q4k_wmma_pf_gu_end:
.size k_q4k_wmma_pf_gu, .Lk_q4k_wmma_pf_gu_end-k_q4k_wmma_pf_gu

.rodata
.p2align 6
.amdhsa_kernel k_q4k_wmma_pf_gu
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 21504
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 126
    .amdhsa_next_free_sgpr 50
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
