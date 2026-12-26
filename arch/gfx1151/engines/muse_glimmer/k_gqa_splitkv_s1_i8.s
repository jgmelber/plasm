// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_gqa_splitkv_s1_i8.s
// Native RDNA3.5 (gfx1151) 8-Wave Cooperative INT8-WMMA BQ=8 Split-KV Flash-GQA
// Stage 1 (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
//
// Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
//   - Packed FP16 amax (v_and 0x7FFF7FFF + v_pk_max_f16) + 13-inst Q4_F16_FAST
//   - 256-thread cooperative per-dim V quant + transpose (0-way bank conflicts,
//     stride 264 B LDS_V_F16 -> even/odd grouped LDS_V_SCALE -> 2x ds_load_b128)
//   - Ping-pong WMMA_PV_I8_PAIR_FAST with VOPD v_dual_fmac_f32 & O*=alpha skip
//   - Pre-scaled log2 Q, converts m_log2 once in epilogue for k_gqa_splitkv_s2
//
// Kernarg (64B): exact match to k_gqa_splitkv_s1.s.
// Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * (1 << log2_splits) * 256,
//         lds_bytes = 16384
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gqa_splitkv_s1_i8
.p2align 8
.type k_gqa_splitkv_s1_i8,@function

.set LDS_VT_I8,   0
.set LDS_V_SCALE, 2048
.set LDS_K_I8,    2560
.set LDS_K_SCALE, 4864
.set LDS_V_F16,   4992

.macro Q4_F32_FAST dst, fbase
    v_dual_fmaak_f32 v[\fbase + 0], v142, v[\fbase + 0], 0x43007F00 :: v_dual_fmaak_f32 v[\fbase + 1], v143, v[\fbase + 1], 0x43007F00
    v_dual_fmaak_f32 v[\fbase + 2], v142, v[\fbase + 2], 0x43007F00 :: v_dual_fmaak_f32 v[\fbase + 3], v143, v[\fbase + 3], 0x43007F00
    v_cvt_pk_u8_f32  \dst, v[\fbase + 0], 0, 0
    v_cvt_pk_u8_f32  \dst, v[\fbase + 1], 1, \dst
    v_cvt_pk_u8_f32  \dst, v[\fbase + 2], 2, \dst
    v_cvt_pk_u8_f32  \dst, v[\fbase + 3], 3, \dst
    v_xor_b32_e32    \dst, s37, \dst
.endm

.macro Q4_F16_FAST dst, r0, r1
    v_cvt_f32_f16_e64 v132, \r0
    v_lshrrev_b32_e32 v133, 16, \r0
    v_cvt_f32_f16_e64 v133, v133
    v_cvt_f32_f16_e64 v134, \r1
    v_lshrrev_b32_e32 v135, 16, \r1
    v_cvt_f32_f16_e64 v135, v135
    Q4_F32_FAST \dst, 132
.endm

// Online softmax in log2 domain + pack replicated P_u8 [0..255] into v[112:115] + O *= alpha. Preserves v[144:147].
.macro ONLINE_SOFTMAX_U8_RESCALE skip_lbl
    v_dual_max_f32 v124, v72, v73 :: v_dual_max_f32 v125, v74, v75
    v_dual_max_f32 v126, v76, v77 :: v_dual_max_f32 v127, v78, v79
    v_dual_max_f32 v124, v124, v125 :: v_dual_max_f32 v127, v126, v127
    v_max_f32_e32  v124, v124, v127
    ds_bpermute_b32 v125, v4, v124
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32  v124, v124, v125

    v_cmp_lt_f32_e32 vcc_lo, v5, v124
    s_mov_b32      s31, vcc_lo
    v_max_f32_e32  v128, v5, v124
    v_sub_f32_e32  v136, v5, v128
    v_exp_f32_e32  v136, v136
    v_mov_b32_e32  v5, v128
    v_mov_b32_e32  v129, v128

    .irp r, 0, 2, 4, 6
        v_dual_sub_f32 v[72 + \r], v[72 + \r], v128 :: v_dual_sub_f32 v[73 + \r], v[73 + \r], v129
    .endr
    .irp sr, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sr, \sr
    .endr

    v_dual_add_f32 v124, v72, v73 :: v_dual_add_f32 v125, v74, v75
    v_dual_add_f32 v126, v76, v77 :: v_dual_add_f32 v127, v78, v79
    v_dual_add_f32 v124, v124, v125 :: v_dual_add_f32 v127, v126, v127
    v_add_f32_e32  v124, v124, v127
    ds_bpermute_b32 v125, v4, v124
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32  v124, v124, v125
    v_fmac_f32_e32 v124, v6, v136
    v_mov_b32_e32  v6, v124

    v_mov_b32_e32 v124, s33
    v_mov_b32_e32 v125, s33
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v124, v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v125, v[73 + \r]
    .endr
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_rndne_f32_e32 v[72 + \r], v[72 + \r]
    .endr
    v_cvt_pk_u8_f32 v124, v72, 0, 0
    v_cvt_pk_u8_f32 v124, v73, 1, v124
    v_cvt_pk_u8_f32 v124, v74, 2, v124
    v_cvt_pk_u8_f32 v124, v75, 3, v124
    v_cvt_pk_u8_f32 v125, v76, 0, 0
    v_cvt_pk_u8_f32 v125, v77, 1, v125
    v_cvt_pk_u8_f32 v125, v78, 2, v125
    v_cvt_pk_u8_f32 v125, v79, 3, v125

    ds_bpermute_b32 v128, v4, v124
    ds_bpermute_b32 v129, v4, v125
    s_waitcnt lgkmcnt(0)
    v_cmp_eq_u32_e32  vcc_lo, 0, v122
    v_cndmask_b32_e32 v132, v128, v124, vcc_lo
    v_cndmask_b32_e32 v133, v124, v128, vcc_lo
    v_cndmask_b32_e32 v134, v129, v125, vcc_lo
    v_cndmask_b32_e32 v135, v125, v129, vcc_lo
    v_perm_b32 v112, v133, v132, s44
    v_perm_b32 v113, v133, v132, s47
    v_perm_b32 v114, v135, v134, s44
    v_perm_b32 v115, v135, v134, s47

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 \skip_lbl
    s_cmp_eq_u32 s31, 0
    s_cbranch_scc1 \skip_lbl
    v_mov_b32_e32 v137, v136
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v136, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v137, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v136, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v137, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v136, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v137, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v136, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v137, v[\ob + 7]
    .endr
\skip_lbl:
    s_mov_b32 s30, 0
.endm

.macro WMMA_PV_I8_PAIR_FAST o_db0, o_db1, lds_db0, lds_db1
    ds_load_b128 v[124:127], v3   offset:(\lds_db0 * 256)
    ds_load_b128 v[128:131], v3   offset:(\lds_db1 * 256)
    ds_load_b128 v[132:135], v118 offset:(\lds_db0 * 64 + 0)
    ds_load_b128 v[136:139], v118 offset:(\lds_db0 * 64 + 16)
    s_waitcnt lgkmcnt(3)
    v_wmma_i32_16x16x16_iu8 v[72:79],   v[124:127], v[112:115], 0 neg_lo:[1,0,0]
    s_waitcnt lgkmcnt(2)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[128:131], v[112:115], 0 neg_lo:[1,0,0]
    s_waitcnt lgkmcnt(0)

    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \k], v[72 + \k]
    .endr
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + \o_db0 * 8 + \k], v[132 + \k], v[72 + \k] :: v_dual_fmac_f32 v[8 + \o_db0 * 8 + \k + 1], v[133 + \k], v[73 + \k]
    .endr

    ds_load_b128 v[132:135], v118 offset:(\lds_db1 * 64 + 0)
    ds_load_b128 v[136:139], v118 offset:(\lds_db1 * 64 + 16)
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[144 + \k], v[144 + \k]
    .endr
    s_waitcnt lgkmcnt(0)
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + \o_db1 * 8 + \k], v[132 + \k], v[144 + \k] :: v_dual_fmac_f32 v[8 + \o_db1 * 8 + \k + 1], v[133 + \k], v[145 + \k]
    .endr
.endm

k_gqa_splitkv_s1_i8:
    s_load_b256 s[4:11],  s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_load_b128 s[56:59], s[0:1], 0x30
    s_waitcnt lgkmcnt(0)

    s_mov_b32  s38, s56
    s_mov_b32  s60, 1
    s_lshl_b32 s60, s60, s57
    s_sub_u32  s61, s60, 1
    s_and_b32  s61, s2, s61
    s_lshr_b32 s2,  s2, s57

    s_lshr_b32 s39, s2, 1
    s_lshl_b32 s39, s39, 3
    s_and_b32  s18, s2, 1

    v_lshrrev_b32_e32 v124, 5, v0
    v_readfirstlane_b32 s17, v124
    s_add_u32 s16, s39, s17

    s_mov_b32 s40, 0
    s_add_u32 s19, s39, 7
    s_cmp_lt_u32 s19, s38
    s_cbranch_scc0 .Lcoop_chk_done

    s_lshl_b32 s19, s39, 3
    s_add_u32  s32, s12, s19
    s_addc_u32 s33, s13, 0
    s_load_b256 s[40:47], s[32:33], 0x0
    s_load_b256 s[48:55], s[32:33], 0x20
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, s43
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s45
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s47
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s49
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s51
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s53
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s55
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s42, s40
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s44, s42
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s46, s44
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s48, s46
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s50, s48
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s52, s50
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s54, s52
    s_cbranch_scc0 .Lnot_coop
    s_sub_u32 s19, s54, s40
    s_cmp_lt_u32 s19, 16
    s_cbranch_scc0 .Lnot_coop

    s_mov_b32 s28, s54
    s_mov_b32 s24, s40
    s_mov_b32 s40, 1
    s_branch .Lcoop_chk_done
.Lnot_coop:
    s_mov_b32 s40, 0
.Lcoop_chk_done:

    s_cmp_lt_u32 s16, s38
    s_cbranch_scc1 .Lrow_in_bounds
    s_endpgm
.Lrow_in_bounds:

    s_mul_i32  s19, s61, s38
    s_add_u32  s19, s19, s16
    s_lshl_b32 s32, s19, 14
    s_lshl_b32 s33, s18, 13
    s_add_u32  s32, s32, s33
    s_add_u32  s4,  s4, s32
    s_addc_u32 s5,  s5, 0

    s_lshl_b32 s32, s19, 8
    s_lshl_b32 s33, s18, 7
    s_add_u32  s32, s32, s33
    s_add_u32  s58, s58, s32
    s_addc_u32 s59, s59, 0

    // Non-coop (per-row) path splits each row's 16-pos tiles across all n_splits WGs
    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lneed_compute

.Lchk_coop_split:
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lwg_ts_zero
    s_cmp_ge_u32 s24, 2048
    s_cbranch_scc0 .Lwg_ts_zero
    s_sub_u32 s24, s24, 2047
    s_lshr_b32 s24, s24, 4
    s_lshl_b32 s24, s24, 4
    s_branch .Lwg_ts_done
.Lwg_ts_zero:
    s_mov_b32 s24, 0
.Lwg_ts_done:

    s_sub_u32  s62, s28, s24
    s_lshr_b32 s62, s62, 4
    s_add_u32  s62, s62, 1
    s_add_u32  s63, s62, s60
    s_sub_u32  s63, s63, 1
    s_lshr_b32 s63, s63, s57
    s_mul_i32  s64, s61, s63
    s_cmp_lt_u32 s64, s62
    s_cbranch_scc0 .Lstore_empty_ml
    s_add_u32  s65, s64, s63
    s_cmp_lt_u32 s65, s62
    s_cbranch_scc1 .Lthi_ok
    s_mov_b32  s65, s62
.Lthi_ok:
    s_lshl_b32 s64, s64, 4
    s_add_u32  s64, s24, s64
    s_lshl_b32 s65, s65, 4
    s_add_u32  s65, s24, s65
    s_sub_u32  s65, s65, 1
    s_cmp_lt_u32 s65, s28
    s_cbranch_scc0 .Ltend_ok
    s_mov_b32  s28, s65
.Ltend_ok:
    s_mov_b32  s24, s64

.Lneed_compute:
    s_lshl_b32 s19, s16, 3
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_load_b64 s[20:21], s[12:13], 0x0
    s_waitcnt lgkmcnt(0)

    s_mul_i32  s19, s16, 34816
    s_lshl_b32 s32, s18, 13
    s_add_u32  s19, s19, s32
    s_add_u32  s6, s6, s19
    s_addc_u32 s7, s7, 0

    s_mul_i32  s19, s21, s15
    s_lshl_b32 s32, s18, 8
    s_add_u32  s19, s19, s32
    s_add_u32  s8, s8, s19
    s_addc_u32 s9, s9, 0
    s_add_u32  s10, s10, s19
    s_addc_u32 s11, s11, 0

    v_and_b32_e32 v124, 31, v0
    v_and_b32_e32 v1, 15, v124
    v_lshrrev_b32_e32 v122, 4, v124
    v_xor_b32_e32 v4, 16, v124
    v_lshlrev_b32_e32 v4, 2, v4

    s_mov_b32 s33, 0x437F0000
    s_mov_b32 s34, 0x7FFFFFFF
    s_mov_b32 s35, 0x7FFF7FFF
    s_mov_b32 s36, 0x42FE0000
    s_mov_b32 s37, 0x80808080
    s_mov_b32 s44, 0x05010400
    s_mov_b32 s45, 0x05040100
    s_mov_b32 s46, 0x07060302
    s_mov_b32 s47, 0x07030602

    // Quantize Q[16, 128] ONCE (RAW q_scale = amax_q / 127.0f)
    v_lshlrev_b32_e32 v72, 9, v1
    v_mov_b32_e32 v73, v72
    v_mov_b32_e32 v124, 0
    s_mov_b32 s19, 0
.Lq_amax_lp:
    global_load_b128 v[128:131], v73, s[6:7] offset:0
    global_load_b128 v[132:135], v73, s[6:7] offset:16
    global_load_b128 v[136:139], v73, s[6:7] offset:32
    global_load_b128 v[140:143], v73, s[6:7] offset:48
    s_waitcnt vmcnt(0)
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        v_and_b32_e32 v125, s34, v[128 + \j]
        v_max_f32_e32 v124, v124, v125
    .endr
    v_add_nc_u32_e32 v73, 64, v73
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 8
    s_cbranch_scc1 .Lq_amax_lp

    v_mul_f32_e32 v116, 0x3A839B24, v124
    v_rcp_f32_e32 v142, v124
    v_mul_f32_e32 v142, s36, v142
    v_cmp_lt_f32_e32 vcc_lo, 0, v124
    v_cndmask_b32_e32 v142, 0, v142, vcc_lo
    v_mov_b32_e32 v143, v142

    .irp db, 0, 1, 2, 3, 4, 5, 6, 7
        global_load_b128 v[124:127], v72, s[6:7] offset:(\db * 64 + 0)
        global_load_b128 v[128:131], v72, s[6:7] offset:(\db * 64 + 16)
        global_load_b128 v[132:135], v72, s[6:7] offset:(\db * 64 + 32)
        global_load_b128 v[136:139], v72, s[6:7] offset:(\db * 64 + 48)
        s_waitcnt vmcnt(0)
        Q4_F32_FAST v[80 + \db * 4 + 0], 124
        Q4_F32_FAST v[80 + \db * 4 + 1], 128
        Q4_F32_FAST v[80 + \db * 4 + 2], 132
        Q4_F32_FAST v[80 + \db * 4 + 3], 136
    .endr

    s_mov_b32 s26, 0
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lown_ts_done
    s_cmp_ge_u32 s20, 2048
    s_cbranch_scc0 .Lown_ts_done
    s_sub_u32 s26, s20, 2047
.Lown_ts_done:

    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_mov_b32_e32 v[\ob + 0], 0
        v_mov_b32_e32 v[\ob + 1], 0
        v_mov_b32_e32 v[\ob + 2], 0
        v_mov_b32_e32 v[\ob + 3], 0
        v_mov_b32_e32 v[\ob + 4], 0
        v_mov_b32_e32 v[\ob + 5], 0
        v_mov_b32_e32 v[\ob + 6], 0
        v_mov_b32_e32 v[\ob + 7], 0
    .endr
    v_mov_b32_e32 v5, 0xF1000000
    v_mov_b32_e32 v6, 0
    s_mov_b32 s27, 4095
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s30, 1

    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lfallback_path

    // ========================================================================
    // FAST 8-WAVE COOPERATIVE INT8-WMMA PATH
    // ========================================================================
    v_mul_lo_u32 v2, 144, v1
    v_add_nc_u32_e32 v2, LDS_K_I8, v2
    v_lshlrev_b32_e32 v3, 4, v1

    v_lshlrev_b32_e32 v117, 5, v122
    v_add_nc_u32_e32 v118, LDS_V_SCALE, v117
    v_add_nc_u32_e32 v117, LDS_K_SCALE, v117

    v_lshrrev_b32_e32 v124, 4, v0
    v_and_b32_e32     v125, 15, v0
    v_mul_lo_u32      v7, 144, v124
    v_lshlrev_b32_e32 v126, 3, v125
    v_add_nc_u32_e32  v7, v7, v126
    v_add_nc_u32_e32  v7, LDS_K_I8, v7

    v_mul_lo_u32      v119, 264, v124
    v_lshlrev_b32_e32 v126, 4, v125
    v_add_nc_u32_e32  v119, v119, v126
    v_add_nc_u32_e32  v119, LDS_V_F16, v119

.Lcoop_loop:
    v_lshrrev_b32_e32 v128, 4, v0
    v_add_nc_u32_e32  v128, s24, v128
    v_cmp_ge_u32_e32  vcc_lo, s28, v128
    s_mov_b32         s31, vcc_lo

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_nowrap
    v_and_b32_e32 v128, s27, v128
.Lcoop_nowrap:
    v_lshlrev_b32_e32 v128, 9, v128
    v_and_b32_e32     v129, 15, v0
    v_lshlrev_b32_e32 v129, 4, v129
    v_add_nc_u32_e32  v128, v128, v129

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s28, s19
    s_cbranch_scc0 .Lcoop_load_part
    global_load_b128 v[124:127], v128, s[8:9]
    global_load_b128 v[144:147], v128, s[10:11]
    s_branch .Lcoop_k_quant

.Lcoop_load_part:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v144, 0
    v_mov_b32_e32 v145, 0
    v_mov_b32_e32 v146, 0
    v_mov_b32_e32 v147, 0
    s_and_saveexec_b32 s32, s31
    global_load_b128 v[124:127], v128, s[8:9]
    global_load_b128 v[144:147], v128, s[10:11]
    s_mov_b32 exec_lo, s32

.Lcoop_k_quant:
    s_waitcnt vmcnt(1)
    v_and_b32_e32 v132, s35, v124
    v_and_b32_e32 v133, s35, v125
    v_and_b32_e32 v134, s35, v126
    v_and_b32_e32 v135, s35, v127
    v_pk_max_f16  v132, v132, v133
    v_pk_max_f16  v134, v134, v135
    v_pk_max_f16  v132, v132, v134
    v_cvt_f32_f16_e64 v133, v132
    v_lshrrev_b32_e32 v132, 16, v132
    v_cvt_f32_f16_e64 v132, v132
    v_max_f32_e32 v136, v132, v133
    v_max_f32_dpp v136, v136, v136 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v136, v136, v136 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v136, v136, v136 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v136, v136, v136 row_xmask:8 row_mask:0xf bank_mask:0xf

    v_mul_f32_e32 v137, 0x3C010204, v136
    v_rcp_f32_e32 v142, v136
    v_mul_f32_e32 v142, s36, v142
    v_cmp_lt_f32_e32 vcc_lo, 0, v136
    v_cndmask_b32_e32 v142, 0, v142, vcc_lo
    v_mov_b32_e32 v143, v142

    Q4_F16_FAST v128, v124, v125
    Q4_F16_FAST v129, v126, v127
    ds_store_b64 v7, v[128:129]

    v_and_b32_e32 v138, 15, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v138
    s_and_saveexec_b32 s32, vcc_lo
    v_lshrrev_b32_e32 v138, 4, v0
    v_and_b32_e32     v139, 1, v138
    v_lshlrev_b32_e32 v139, 5, v139
    v_lshrrev_b32_e32 v138, 1, v138
    v_lshlrev_b32_e32 v138, 2, v138
    v_or_b32_e32      v138, v138, v139
    ds_store_b32 v138, v137 offset:LDS_K_SCALE
    s_mov_b32 exec_lo, s32

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_v_quant
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_v_quant

    ds_load_b128 v[124:127], v2 offset:0
    ds_load_b128 v[128:131], v2 offset:16
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[80:83], 0 neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:32
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[84:87], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:48
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[88:91], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:64
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[92:95], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:80
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[96:99], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:96
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[100:103], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:112
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[104:107], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[132:135], v117 offset:0
    ds_load_b128 v[136:139], v117 offset:16
    s_waitcnt lgkmcnt(2)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[108:111], v[72:79] neg_lo:[1,1,0]

    v_mov_b32_e32 v124, v116
    v_mov_b32_e32 v125, v116
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v124, v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v125, v[73 + \r]
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v[132 + \r], v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v[133 + \r], v[73 + \r]
    .endr

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lcoop_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lcoop_softmax

.Lcoop_mask:
    v_add_nc_u32_e32 v138, s24, v122
    v_mov_b32_e32 v137, s29
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_le_u32_e32 vcc_lo, s26, v138
        s_mov_b32 s31, vcc_lo
        v_cmp_ge_u32_e32 vcc_lo, s20, v138
        s_and_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32_e32 v[72 + \r], v137, v[72 + \r], vcc_lo
        .if \r < 7
            v_add_nc_u32_e32 v138, 2, v138
        .endif
    .endr

.Lcoop_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .Lcoop_skip_resc

.Lcoop_v_quant:
    s_waitcnt vmcnt(0)
    ds_store_b64 v119, v[144:145] offset:0
    ds_store_b64 v119, v[146:147] offset:8
    s_waitcnt lgkmcnt(0)
    s_barrier

    v_lshrrev_b32_e32 v120, 2, v0
    v_and_b32_e32     v121, 3, v0
    v_mul_lo_u32      v138, 1056, v121
    v_lshlrev_b32_e32 v139, 2, v120
    v_add_nc_u32_e32  v138, v138, v139
    v_add_nc_u32_e32  v138, LDS_V_F16, v138

    ds_load_b32 v128, v138 offset:0
    ds_load_b32 v129, v138 offset:264
    ds_load_b32 v130, v138 offset:528
    ds_load_b32 v131, v138 offset:792
    s_waitcnt lgkmcnt(0)

    v_and_b32_e32 v132, s35, v128
    v_and_b32_e32 v133, s35, v129
    v_and_b32_e32 v134, s35, v130
    v_and_b32_e32 v135, s35, v131
    v_pk_max_f16  v132, v132, v133
    v_pk_max_f16  v134, v134, v135
    v_pk_max_f16  v132, v132, v134
    v_cvt_f32_f16_e64 v136, v132
    v_lshrrev_b32_e32 v137, 16, v132
    v_cvt_f32_f16_e64 v137, v137
    v_max_f32_dpp v136, v136, v136 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v136, v136, v136 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v137, v137, v137 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v137, v137, v137 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

    .irp k, 0, 1, 2, 3
        v_cvt_f32_f16_e64 v[132 + \k], v[128 + \k]
        v_lshrrev_b32_e32 v[144 + \k], 16, v[128 + \k]
        v_cvt_f32_f16_e64 v[144 + \k], v[144 + \k]
    .endr

    v_rcp_f32_e32     v142, v136
    v_mul_f32_e32     v142, s36, v142
    v_cmp_lt_f32_e32  vcc_lo, 0, v136
    v_cndmask_b32_e32 v142, 0, v142, vcc_lo
    v_mov_b32_e32     v143, v142
    Q4_F32_FAST v140, 132

    v_rcp_f32_e32     v142, v137
    v_mul_f32_e32     v142, s36, v142
    v_cmp_lt_f32_e32  vcc_lo, 0, v137
    v_cndmask_b32_e32 v142, 0, v142, vcc_lo
    v_mov_b32_e32     v143, v142
    Q4_F32_FAST v141, 144

    v_lshlrev_b32_e32 v138, 5, v120
    v_lshlrev_b32_e32 v139, 2, v121
    v_add_nc_u32_e32  v138, v138, v139
    ds_store_b32 v138, v140 offset:0
    ds_store_b32 v138, v141 offset:16

    v_cmp_eq_u32_e32 vcc_lo, 0, v121
    s_and_saveexec_b32 s32, vcc_lo
    v_mul_f32_e32     v136, 0x38018388, v136
    v_mul_f32_e32     v137, 0x38018388, v137
    v_lshrrev_b32_e32 v138, 3, v120
    v_lshlrev_b32_e32 v138, 6, v138
    v_and_b32_e32     v139, 7, v120
    v_lshlrev_b32_e32 v139, 2, v139
    v_or_b32_e32      v138, v138, v139
    ds_store_b32 v138, v136 offset:(LDS_V_SCALE + 0)
    ds_store_b32 v138, v137 offset:(LDS_V_SCALE + 32)
    s_mov_b32 exec_lo, s32

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_next_blk
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_next_blk

    WMMA_PV_I8_PAIR_FAST 0, 1, 0, 1
    WMMA_PV_I8_PAIR_FAST 2, 3, 2, 3
    WMMA_PV_I8_PAIR_FAST 4, 5, 4, 5
    WMMA_PV_I8_PAIR_FAST 6, 7, 6, 7

.Lcoop_next_blk:
    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s28, s24
    s_cbranch_scc1 .Lcoop_loop

    s_barrier
    s_branch .Lsplit_epilogue

    // ========================================================================
    // BARRIER-FREE FALLBACK PATH (per-row split-KV, private 2 KiB LDS/wave)
    // ========================================================================
.Lfallback_path:
    s_lshr_b32 s24, s26, 4
    s_lshl_b32 s24, s24, 4
    // Per-row tile range (s66 = end pos; see k_gqa_splitkv_s1.s)
    s_sub_u32  s62, s20, s24
    s_lshr_b32 s62, s62, 4
    s_add_u32  s62, s62, 1
    s_add_u32  s63, s62, s60
    s_sub_u32  s63, s63, 1
    s_lshr_b32 s63, s63, s57
    s_mul_i32  s64, s61, s63
    s_cmp_lt_u32 s64, s62
    s_cbranch_scc0 .Lstore_empty_ml
    s_add_u32  s65, s64, s63
    s_cmp_lt_u32 s65, s62
    s_cbranch_scc1 .Lfb_thi_ok
    s_mov_b32  s65, s62
.Lfb_thi_ok:
    s_lshl_b32 s65, s65, 4
    s_add_u32  s66, s24, s65
    s_sub_u32  s66, s66, 1
    s_cmp_lt_u32 s66, s20
    s_cbranch_scc1 .Lfb_tend_ok
    s_mov_b32  s66, s20
.Lfb_tend_ok:
    s_lshl_b32 s64, s64, 4
    s_add_u32  s24, s24, s64
    s_lshl_b32 s32, s17, 11

    v_lshlrev_b32_e32 v117, 5, v122
    v_add_nc_u32_e32  v118, 1024, v117
    v_add_nc_u32_e32  v118, s32, v118
    v_add_nc_u32_e32  v117, 1280, v117
    v_add_nc_u32_e32  v117, s32, v117

    v_lshlrev_b32_e32 v3, 4, v1
    v_add_nc_u32_e32  v3, s32, v3

.Lfb_loop:
    v_add_nc_u32_e32 v7, s24, v1
    v_cmp_le_u32_e32 vcc_lo, s26, v7
    s_mov_b32 s31, vcc_lo
    v_cmp_ge_u32_e32 vcc_lo, s20, v7
    s_and_b32 s28, vcc_lo, s31
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lfb_nowrap
    v_and_b32_e32 v7, s27, v7
.Lfb_nowrap:
    v_lshlrev_b32_e32 v7, 9, v7

    v_mov_b32_e32 v140, 0
    v_mov_b32_e32 v141, v7
    s_mov_b32 s19, 0
.Lfb_kamax_lp:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v130, 0
    v_mov_b32_e32 v131, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v141, s[8:9] offset:0
    global_load_b128 v[128:131], v141, s[8:9] offset:16
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32 v[124 + \k], s35, v[124 + \k]
    .endr
    v_pk_max_f16 v124, v124, v125
    v_pk_max_f16 v126, v126, v127
    v_pk_max_f16 v128, v128, v129
    v_pk_max_f16 v130, v130, v131
    v_pk_max_f16 v124, v124, v126
    v_pk_max_f16 v128, v128, v130
    v_pk_max_f16 v124, v124, v128
    v_pk_max_f16 v140, v140, v124
    v_add_nc_u32_e32 v141, 32, v141
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 8
    s_cbranch_scc1 .Lfb_kamax_lp

    v_cvt_f32_f16_e64 v132, v140
    v_lshrrev_b32_e32 v140, 16, v140
    v_cvt_f32_f16_e64 v140, v140
    v_max_f32_e32 v140, v140, v132

    v_mul_f32_e32 v132, 0x3C010204, v140
    v_cmp_eq_u32_e32 vcc_lo, 0, v122
    s_and_saveexec_b32 s31, vcc_lo
    v_and_b32_e32     v133, 1, v1
    v_lshlrev_b32_e32 v133, 5, v133
    v_lshrrev_b32_e32 v134, 1, v1
    v_lshlrev_b32_e32 v134, 2, v134
    v_or_b32_e32      v133, v133, v134
    v_add_nc_u32_e32  v133, s32, v133
    ds_store_b32 v133, v132 offset:1280
    s_mov_b32 exec_lo, s31

    v_rcp_f32_e32 v142, v140
    v_mul_f32_e32 v142, s36, v142
    v_cmp_lt_f32_e32 vcc_lo, 0, v140
    v_cndmask_b32_e32 v142, 0, v142, vcc_lo
    v_mov_b32_e32 v143, v142

.macro FB_K_QUANT_WMMA db, is_first
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v130, 0
    v_mov_b32_e32 v131, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v7, s[8:9] offset:(\db * 32 + 0)
    global_load_b128 v[128:131], v7, s[8:9] offset:(\db * 32 + 16)
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    Q4_F16_FAST v136, v124, v125
    Q4_F16_FAST v137, v126, v127
    Q4_F16_FAST v138, v128, v129
    Q4_F16_FAST v139, v130, v131
    .if \is_first
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[80 + \db * 4 : 80 + \db * 4 + 3], 0 neg_lo:[1,1,0]
    .else
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[80 + \db * 4 : 80 + \db * 4 + 3], v[72:79] neg_lo:[1,1,0]
    .endif
.endm

    FB_K_QUANT_WMMA 0, 1
    FB_K_QUANT_WMMA 1, 0
    FB_K_QUANT_WMMA 2, 0
    FB_K_QUANT_WMMA 3, 0
    FB_K_QUANT_WMMA 4, 0
    FB_K_QUANT_WMMA 5, 0
    FB_K_QUANT_WMMA 6, 0
    FB_K_QUANT_WMMA 7, 0

    s_waitcnt lgkmcnt(0)
    ds_load_b128 v[132:135], v117 offset:0
    ds_load_b128 v[136:139], v117 offset:16
    v_mov_b32_e32 v124, v116
    v_mov_b32_e32 v125, v116
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v124, v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v125, v[73 + \r]
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v[132 + \r], v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v[133 + \r], v[73 + \r]
    .endr

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lfb_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lfb_softmax
.Lfb_mask:
    v_add_nc_u32_e32 v138, s24, v122
    v_mov_b32_e32 v137, s29
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_le_u32_e32 vcc_lo, s26, v138
        s_mov_b32 s31, vcc_lo
        v_cmp_ge_u32_e32 vcc_lo, s20, v138
        s_and_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32_e32 v[72 + \r], v137, v[72 + \r], vcc_lo
        .if \r < 7
            v_add_nc_u32_e32 v138, 2, v138
        .endif
    .endr

.Lfb_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .Lfb_skip_resc

    s_mov_b32 s41, 0
    v_cmp_eq_u32_e32 vcc_lo, 0, v1
    s_mov_b32 s42, vcc_lo
.Lfb_vpass:
    v_lshlrev_b32_e32 v140, 4, v122
    s_lshl_b32        s19, s41, 7
    v_add_nc_u32_e32  v140, s19, v140
    v_add_nc_u32_e32  v140, v7, v140

    v_lshlrev_b32_e32 v141, 7, v122
    v_add_nc_u32_e32  v141, v141, v1
    v_add_nc_u32_e32  v141, s32, v141

    v_lshlrev_b32_e32 v142, 4, v122
    v_add_nc_u32_e32  v142, 1024, v142
    v_add_nc_u32_e32  v142, s32, v142
    s_mov_b32 s19, 0
.Lfb_vq_lp:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v140, s[10:11]
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp k, 0, 1, 2, 3
        v_cvt_f32_f16_e64 v[128 + \k * 2 + 0], v[124 + \k]
        v_lshrrev_b32_e32 v137, 16, v[124 + \k]
        v_cvt_f32_f16_e64 v[128 + \k * 2 + 1], v137
    .endr
    .irp d, 0, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32 v124, s34, v[128 + \d]
        v_max_f32_dpp v124, v124, v124 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_e32 v125, 0x38018388, v124
        s_and_saveexec_b32 s31, s42
        ds_store_b32 v142, v125 offset:((\d & 1) * 32 + (\d >> 1) * 4)
        s_mov_b32 exec_lo, s31
        v_rcp_f32_e32 v126, v124
        v_mul_f32_e32 v126, s36, v126
        v_cmp_lt_f32_e32 vcc_lo, 0, v124
        v_cndmask_b32_e32 v126, 0, v126, vcc_lo
        v_mov_b32_e32 v127, 0x43007F00
        v_fmac_f32_e32 v127, v126, v[128 + \d]
        v_cvt_pk_u8_f32 v127, v127, 0, 0
        v_xor_b32_e32 v127, s37, v127
        ds_store_b8 v141, v127 offset:(\d * 16)
    .endr

    v_add_nc_u32_e32 v140, 32, v140
    v_add_nc_u32_e32 v141, 256, v141
    v_add_nc_u32_e32 v142, 64, v142
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lfb_vq_lp
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, 0
    s_cbranch_scc0 .Lfb_vwmma_hi
    WMMA_PV_I8_PAIR_FAST 0, 1, 0, 1
    WMMA_PV_I8_PAIR_FAST 2, 3, 2, 3
    s_mov_b32 s41, 1
    s_branch .Lfb_vpass
.Lfb_vwmma_hi:
    WMMA_PV_I8_PAIR_FAST 4, 5, 0, 1
    WMMA_PV_I8_PAIR_FAST 6, 7, 2, 3

    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s66, s24
    s_cbranch_scc1 .Lfb_loop

    // ========================================================================
    // SPLIT-KV EPILOGUE: store (m, l) to ml_part + unnormalized O_part
    // ========================================================================
.Lsplit_epilogue:
    v_mul_f32_e32     v126, 0x40FAEEC8, v5
    v_cmp_lt_f32_e32  vcc_lo, 0, v6
    v_cndmask_b32_e32 v5, v5, v126, vcc_lo
    v_and_b32_e32     v124, 31, v0
    v_lshlrev_b32_e32 v125, 3, v124
    v_cmp_gt_u32_e32  vcc_lo, 16, v124
    s_and_saveexec_b32 s32, vcc_lo
    global_store_b32  v125, v5, s[58:59] offset:0
    global_store_b32  v125, v6, s[58:59] offset:4
    s_mov_b32 exec_lo, s32

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc1 .Lstore_o_part
    s_endpgm

.Lstore_empty_ml:
    v_and_b32_e32     v124, 31, v0
    v_lshlrev_b32_e32 v125, 3, v124
    v_mov_b32_e32     v5, 0xF1000000
    v_mov_b32_e32     v6, 0
    v_cmp_gt_u32_e32  vcc_lo, 16, v124
    s_and_saveexec_b32 s32, vcc_lo
    global_store_b32  v125, v5, s[58:59] offset:0
    global_store_b32  v125, v6, s[58:59] offset:4
    s_mov_b32 exec_lo, s32
    s_endpgm

.Lstore_o_part:
    s_lshl_b32        s28, s17, 11
    v_lshlrev_b32_e32 v2, 2, v124
    v_lshrrev_b32_e32 v125, 4, v124
    v_lshlrev_b32_e32 v138, 7, v1
    v_lshlrev_b32_e32 v139, 2, v125
    v_add_nc_u32_e32  v138, v138, v139
    v_add_nc_u32_e32  v138, s28, v138

    s_mov_b32 s29, 128
    s_mov_b32 s30, 512
    s_mov_b32 s40, 0
.Lso_ch_lp:
    s_cmp_eq_u32 s40, 0
    s_cbranch_scc0 .Lso_chk1
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[8 + \r]  offset:(\r * 8)
        ds_store_b32 v138, v[16 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk1:
    s_cmp_eq_u32 s40, 1
    s_cbranch_scc0 .Lso_chk2
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[24 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[32 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk2:
    s_cmp_eq_u32 s40, 2
    s_cbranch_scc0 .Lso_chk3
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[40 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[48 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk3:
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[56 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[64 + \r] offset:(64 + \r * 8)
    .endr
.Lso_st_done:
    s_waitcnt lgkmcnt(0)

    v_add_nc_u32_e32 v7, s28, v2
    s_lshl_b32 s24, s40, 7
    s_add_u32  s24, s4, s24
    s_addc_u32 s25, s5, 0
    s_mov_b32  s26, 0
.Loch_lp:
    ds_load_b32 v134, v7
    s_waitcnt lgkmcnt(0)
    global_store_b32 v2, v134, s[24:25]
    v_add_nc_u32_e32 v7, s29, v7
    s_add_u32  s24, s24, s30
    s_addc_u32 s25, s25, 0
    s_add_u32  s26, s26, 1
    s_cmp_lt_u32 s26, 16
    s_cbranch_scc1 .Loch_lp

    s_add_u32 s40, s40, 1
    s_cmp_lt_u32 s40, 4
    s_cbranch_scc1 .Lso_ch_lp

    s_endpgm
.size k_gqa_splitkv_s1_i8, .-k_gqa_splitkv_s1_i8

.rodata
.p2align 6
.amdhsa_kernel k_gqa_splitkv_s1_i8
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 64
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 160
    .amdhsa_next_free_sgpr 72
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
