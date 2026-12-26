// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_gqa_splitkv_s1_i8_kv8.s
// Native RDNA3.5 (gfx1151) 8-Wave Cooperative INT8-WMMA BQ=8 Split-KV Flash-GQA
// Stage 1 reading Sushi 8.5-bit affine KV8 cache directly (no on-the-fly K/V quant)
// (32 Q / 2 KV = 16 Q heads per KV head, HD=128, bits=8, group_size=64)
//
// Opt-in --wmma-i8 + --kv8 path:
//   - Keeps S and m_run in RAW unscaled domain -> 100% compatible with k_gqa_splitkv_s2
//   - Even/odd grouped LDS SB layout -> ds_load_b128 broadcast
//   - Overlapped S0 dequant with Group 1 K@Q WMMAs
//   - Running bias_run_g0/g1 (v128/v129) added ONCE in epilogue (kills 64 adds/tile)
//   - Fused PREP_P_BOTH_GROUPS using v_dual_fmaak_f32 + v_cvt_pk_u8_f32 + 1 bperm wait
//   - Ping-pong WMMA_PV_U8_QUAD with VOPD v_dual_fmac_f32
//   - 64-bit safe slot addressing (supports up to 1M+ context per slot).
//
// Kernarg (64B): exact match to k_gqa_splitkv_s1.s.
// Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * (1 << log2_splits) * 256,
//         lds_bytes = 16384
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gqa_splitkv_s1_i8_kv8
.p2align 8
.type k_gqa_splitkv_s1_i8_kv8,@function

.set LDS_VT_U8,    0
.set LDS_V_U8,     2048
.set LDS_K_U8,     4224
.set LDS_K_SCALE0, 6528
.set LDS_K_BIAS0,  6592
.set LDS_K_SCALE1, 6656
.set LDS_K_BIAS1,  6720
.set LDS_V_SCALE0, 6784
.set LDS_V_BIAS0,  6848
.set LDS_V_SCALE1, 6912
.set LDS_V_BIAS1,  6976

.macro Q4_I8_PACK dst, f0, f1, f2, f3, vinv, vt0, vt1
    v_mul_f32_e32     \vt0, \f0, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \dst, \vt0
    v_and_b32_e32     \dst, s25, \dst

    v_mul_f32_e32     \vt0, \f1, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 8, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f2, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 16, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f3, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 24, \vt1
    v_or_b32_e32      \dst, \dst, \vt1
.endm

// Online softmax in RAW unscaled domain + O[0..63] & bias_run[0..1] *= alpha. (see k_gqa_splitkv_s1_i8.s)
// Preserves v[132:135] (in-flight V_u8 & V_sb).
.macro ONLINE_SOFTMAX_RAW_RESCALE skip_lbl
    v_dual_max_f32 v136, v72, v73 :: v_dual_max_f32 v137, v74, v75
    v_dual_max_f32 v138, v76, v77 :: v_dual_max_f32 v139, v78, v79
    v_dual_max_f32 v136, v136, v137 :: v_dual_max_f32 v139, v138, v139
    v_max_f32_e32  v136, v136, v139
    ds_bpermute_b32 v137, v4, v136
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32  v136, v136, v137

    v_cmp_lt_f32_e32 vcc_lo, v5, v136
    s_mov_b32      s31, vcc_lo
    v_max_f32_e32  v138, v5, v136           // m_new (even)
    v_sub_f32_e32  v130, v5, v138
    v_exp_f32_e32  v130, v130               // alpha (even)
    v_mov_b32_e32  v5, v138
    v_mov_b32_e32  v139, v138               // m_new (odd)

    .irp r, 0, 2, 4, 6
        v_dual_sub_f32 v[72 + \r], v[72 + \r], v138 :: v_dual_sub_f32 v[73 + \r], v[73 + \r], v139
    .endr
    .irp sr, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sr, \sr
    .endr

    v_dual_add_f32 v136, v72, v73 :: v_dual_add_f32 v137, v74, v75
    v_dual_add_f32 v138, v76, v77 :: v_dual_add_f32 v139, v78, v79
    v_dual_add_f32 v136, v136, v137 :: v_dual_add_f32 v139, v138, v139
    v_add_f32_e32  v136, v136, v139
    ds_bpermute_b32 v137, v4, v136
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32  v136, v136, v137
    v_fmac_f32_e32 v136, v6, v130
    v_mov_b32_e32  v6, v136

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 \skip_lbl
    s_cmp_eq_u32 s31, 0
    s_cbranch_scc1 \skip_lbl
    v_mov_b32_e32 v131, v130
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v130, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v131, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v130, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v131, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v130, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v131, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v130, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v131, v[\ob + 7]
    .endr
    v_dual_mul_f32 v128, v130, v128 :: v_dual_mul_f32 v129, v131, v129
\skip_lbl:
    s_mov_b32 s30, 0
.endm

.macro DEQUANT_S_KV8 off_s0, off_b0, off_s1, off_b1
    ds_load_b128 v[152:155], v125 offset:(\off_s0 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_s0 + 16)
    v_mov_b32_e32 v130, v120
    v_mov_b32_e32 v131, v120
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v130, v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v131, v[73 + \r]
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v[152 + \r], v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v[153 + \r], v[73 + \r]
    .endr

    ds_load_b128 v[152:155], v125 offset:(\off_b0 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_b0 + 16)
    v_mov_b32_e32 v130, v122
    v_mov_b32_e32 v131, v122
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[144 + \r], v[144 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[144 + \r], v130, v[144 + \r] :: v_dual_mul_f32 v[145 + \r], v131, v[145 + \r]
    .endr
    v_mov_b32_e32 v130, v121
    v_mov_b32_e32 v131, v121
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v130, v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v131, v[153 + \r]
    .endr

    ds_load_b128 v[152:155], v125 offset:(\off_s1 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_s1 + 16)
    v_mov_b32_e32 v130, v123
    v_mov_b32_e32 v131, v123
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v[144 + \r], v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v[145 + \r], v[153 + \r]
    .endr

    ds_load_b128 v[152:155], v125 offset:(\off_b1 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_b1 + 16)
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v130, v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v131, v[153 + \r]
    .endr
.endm

.macro PREP_P_BOTH_GROUPS off_s0, off_b0, off_s1, off_b1
    ds_load_b128 v[144:147], v125 offset:(\off_b0 + 0)
    ds_load_b128 v[148:151], v125 offset:(\off_b0 + 16)
    ds_load_b128 v[152:155], v125 offset:(\off_b1 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_b1 + 16)
    s_waitcnt lgkmcnt(0)

    v_dual_mul_f32  v132, v72, v144 :: v_dual_mul_f32  v133, v73, v145
    v_dual_fmac_f32 v132, v74, v146 :: v_dual_fmac_f32 v133, v75, v147
    v_dual_fmac_f32 v132, v76, v148 :: v_dual_fmac_f32 v133, v77, v149
    v_dual_fmac_f32 v132, v78, v150 :: v_dual_fmac_f32 v133, v79, v151
    v_add_f32_e32   v132, v132, v133

    v_dual_mul_f32  v134, v72, v152 :: v_dual_mul_f32  v135, v73, v153
    v_dual_fmac_f32 v134, v74, v154 :: v_dual_fmac_f32 v135, v75, v155
    v_dual_fmac_f32 v134, v76, v156 :: v_dual_fmac_f32 v135, v77, v157
    v_dual_fmac_f32 v134, v78, v158 :: v_dual_fmac_f32 v135, v79, v159
    v_add_f32_e32   v134, v134, v135

    ds_bpermute_b32 v133, v4, v132
    ds_bpermute_b32 v135, v4, v134
    ds_load_b128 v[144:147], v125 offset:(\off_s0 + 0)
    ds_load_b128 v[148:151], v125 offset:(\off_s0 + 16)
    ds_load_b128 v[152:155], v125 offset:(\off_s1 + 0)
    ds_load_b128 v[156:159], v125 offset:(\off_s1 + 16)
    s_waitcnt lgkmcnt(4)
    v_dual_add_f32 v132, v132, v133 :: v_dual_add_f32 v135, v134, v135
    v_dual_add_f32 v128, v128, v132 :: v_dual_add_f32 v129, v129, v135

    s_waitcnt lgkmcnt(0)

    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[144 + \r], v[72 + \r], v[144 + \r] :: v_dual_mul_f32 v[145 + \r], v[73 + \r], v[145 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[152 + \r], v[72 + \r], v[152 + \r] :: v_dual_mul_f32 v[153 + \r], v[73 + \r], v[153 + \r]
    .endr

    v_dual_max_f32 v72, v144, v145 :: v_dual_max_f32 v73, v146, v147
    v_dual_max_f32 v74, v148, v149 :: v_dual_max_f32 v75, v150, v151
    v_dual_max_f32 v76, v152, v153 :: v_dual_max_f32 v77, v154, v155
    v_dual_max_f32 v78, v156, v157 :: v_dual_max_f32 v79, v158, v159
    v_dual_max_f32 v72, v72, v73   :: v_dual_max_f32 v75, v74, v75
    v_dual_max_f32 v77, v76, v77   :: v_dual_max_f32 v78, v78, v79
    v_dual_max_f32 v130, v72, v75  :: v_dual_max_f32 v127, v77, v78

    ds_bpermute_b32 v131, v4, v130
    ds_bpermute_b32 v133, v4, v127
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v130, v130, v131
    v_max_f32_e32 v127, v127, v133

    v_rcp_f32_e32     v72, v130
    v_mul_f32_e32     v72, s33, v72
    v_cmp_lt_f32_e32  vcc_lo, 0, v130
    v_cndmask_b32_e32 v72, 0, v72, vcc_lo
    v_mov_b32_e32     v73, v72
    v_mul_f32_e32     v130, 0x3B808081, v130
    v_mov_b32_e32     v131, v130

    .irp r, 0, 2, 4, 6
        v_dual_fmaak_f32 v[144 + \r], v72, v[144 + \r], 0x3F000000 :: v_dual_fmaak_f32 v[145 + \r], v73, v[145 + \r], 0x3F000000
    .endr
    v_cvt_pk_u8_f32 v136, v144, 0, 0
    v_cvt_pk_u8_f32 v136, v145, 1, v136
    v_cvt_pk_u8_f32 v136, v146, 2, v136
    v_cvt_pk_u8_f32 v136, v147, 3, v136
    v_cvt_pk_u8_f32 v137, v148, 0, 0
    v_cvt_pk_u8_f32 v137, v149, 1, v137
    v_cvt_pk_u8_f32 v137, v150, 2, v137
    v_cvt_pk_u8_f32 v137, v151, 3, v137

    v_rcp_f32_e32     v72, v127
    v_mul_f32_e32     v72, s33, v72
    v_cmp_lt_f32_e32  vcc_lo, 0, v127
    v_cndmask_b32_e32 v72, 0, v72, vcc_lo
    v_mov_b32_e32     v73, v72
    v_mul_f32_e32     v127, 0x3B808081, v127

    .irp r, 0, 2, 4, 6
        v_dual_fmaak_f32 v[152 + \r], v72, v[152 + \r], 0x3F000000 :: v_dual_fmaak_f32 v[153 + \r], v73, v[153 + \r], 0x3F000000
    .endr
    v_cvt_pk_u8_f32 v138, v152, 0, 0
    v_cvt_pk_u8_f32 v138, v153, 1, v138
    v_cvt_pk_u8_f32 v138, v154, 2, v138
    v_cvt_pk_u8_f32 v138, v155, 3, v138
    v_cvt_pk_u8_f32 v139, v156, 0, 0
    v_cvt_pk_u8_f32 v139, v157, 1, v139
    v_cvt_pk_u8_f32 v139, v158, 2, v139
    v_cvt_pk_u8_f32 v139, v159, 3, v139

    ds_bpermute_b32 v140, v4, v136
    ds_bpermute_b32 v141, v4, v137
    ds_bpermute_b32 v142, v4, v138
    ds_bpermute_b32 v143, v4, v139
    s_waitcnt lgkmcnt(0)

    v_cmp_eq_u32_e32  vcc_lo, 0, v124
    v_cndmask_b32_e32 v144, v140, v136, vcc_lo
    v_cndmask_b32_e32 v145, v136, v140, vcc_lo
    v_cndmask_b32_e32 v146, v141, v137, vcc_lo
    v_cndmask_b32_e32 v147, v137, v141, vcc_lo
    v_perm_b32 v112, v145, v144, s44
    v_perm_b32 v113, v145, v144, s47
    v_perm_b32 v114, v147, v146, s44
    v_perm_b32 v115, v147, v146, s47

    v_cndmask_b32_e32 v144, v142, v138, vcc_lo
    v_cndmask_b32_e32 v145, v138, v142, vcc_lo
    v_cndmask_b32_e32 v146, v143, v139, vcc_lo
    v_cndmask_b32_e32 v147, v139, v143, vcc_lo
    v_perm_b32 v116, v145, v144, s44
    v_perm_b32 v117, v145, v144, s47
    v_perm_b32 v118, v147, v146, s44
    v_perm_b32 v119, v147, v146, s47
.endm

.macro WMMA_PV_U8_QUAD o_db0, lds_db0, pu8_base
    ds_load_b128 v[136:139], v3 offset:((\lds_db0 + 0) * 256)
    ds_load_b128 v[140:143], v3 offset:((\lds_db0 + 1) * 256)
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79],   v[136:139], v[\pu8_base : \pu8_base + 3], 0 neg_lo:[1,0,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[140:143], v[\pu8_base : \pu8_base + 3], 0 neg_lo:[1,0,0]
    ds_load_b128 v[136:139], v3 offset:((\lds_db0 + 2) * 256)
    ds_load_b128 v[140:143], v3 offset:((\lds_db0 + 3) * 256)

    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \k], v[72 + \k]
    .endr
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + (\o_db0 + 0)*8 + \k], v130, v[72 + \k] :: v_dual_fmac_f32 v[8 + (\o_db0 + 0)*8 + \k + 1], v131, v[73 + \k]
    .endr

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79],   v[136:139], v[\pu8_base : \pu8_base + 3], 0 neg_lo:[1,0,0]

    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[144 + \k], v[144 + \k]
    .endr
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + (\o_db0 + 1)*8 + \k], v130, v[144 + \k] :: v_dual_fmac_f32 v[8 + (\o_db0 + 1)*8 + \k + 1], v131, v[145 + \k]
    .endr

    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[140:143], v[\pu8_base : \pu8_base + 3], 0 neg_lo:[1,0,0]

    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \k], v[72 + \k]
    .endr
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + (\o_db0 + 2)*8 + \k], v130, v[72 + \k] :: v_dual_fmac_f32 v[8 + (\o_db0 + 2)*8 + \k + 1], v131, v[73 + \k]
    .endr

    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[144 + \k], v[144 + \k]
    .endr
    .irp k, 0, 2, 4, 6
        v_dual_fmac_f32 v[8 + (\o_db0 + 3)*8 + \k], v130, v[144 + \k] :: v_dual_fmac_f32 v[8 + (\o_db0 + 3)*8 + \k + 1], v131, v[145 + \k]
    .endr
.endm

k_gqa_splitkv_s1_i8_kv8:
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

    v_lshrrev_b32_e32 v136, 5, v0
    v_readfirstlane_b32 s17, v136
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

    s_mul_i32    s19, s21, s15
    s_mul_hi_u32 s32, s21, s15
    s_add_u32    s8, s8, s19
    s_addc_u32   s9, s9, s32
    s_add_u32    s10, s10, s19
    s_addc_u32   s11, s11, s32

    s_lshr_b32   s19, s15, 4
    s_mul_hi_u32 s19, s19, 0xF0F0F0F1
    s_lshr_b32   s19, s19, 4
    s_lshl_b32   s19, s19, 8

    s_lshl_b32   s32, s18, 3
    s_add_u32    s19, s19, s32
    s_add_u32    s12, s8, s19
    s_addc_u32   s13, s9, 0
    s_add_u32    s42, s10, s19
    s_addc_u32   s43, s11, 0

    s_lshl_b32   s32, s18, 7
    s_add_u32    s8, s8, s32
    s_addc_u32   s9, s9, 0
    s_add_u32    s10, s10, s32
    s_addc_u32   s11, s11, 0

    v_and_b32_e32 v136, 31, v0
    v_and_b32_e32 v1, 15, v136
    v_lshrrev_b32_e32 v124, 4, v136
    v_xor_b32_e32 v4, 16, v136
    v_lshlrev_b32_e32 v4, 2, v4

    s_mov_b32 s25, 0xFF
    s_mov_b32 s33, 0x437F0000
    s_mov_b32 s34, 0x7FFFFFFF
    s_mov_b32 s35, 0xFFFF
    s_mov_b32 s36, 0x42FE0000
    s_mov_b32 s37, 0xC2FE0000
    s_mov_b32 s44, 0x05010400
    s_mov_b32 s45, 0x05040100
    s_mov_b32 s46, 0x07060302
    s_mov_b32 s47, 0x07030602
    s_mov_b32 s48, 0x80808080
    s_mov_b32 s49, 0x43000000

    v_lshlrev_b32_e32 v72, 9, v1

.macro QUANT_Q_GROUP64_RAW grp_id, qdst_base, v_qscale, v_qsum
    v_mov_b32_e32 v136, 0
    v_mov_b32_e32 v137, 0
    .if \grp_id == 0
        v_mov_b32_e32 v73, v72
    .else
        v_add_nc_u32_e32 v73, 256, v72
    .endif
    s_mov_b32 s19, 0
.Lq_amax_\grp_id:
    global_load_b128 v[140:143], v73, s[6:7] offset:0
    global_load_b128 v[144:147], v73, s[6:7] offset:16
    global_load_b128 v[148:151], v73, s[6:7] offset:32
    global_load_b128 v[152:155], v73, s[6:7] offset:48
    s_waitcnt vmcnt(0)
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        v_add_f32_e32 v137, v137, v[140 + \j]
        v_and_b32_e32 v138, s34, v[140 + \j]
        v_max_f32_e32 v136, v136, v138
    .endr
    v_add_nc_u32_e32 v73, 64, v73
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lq_amax_\grp_id

    v_mul_f32_e32 \v_qscale, 0x3A839B24, v136
    v_mul_f32_e32 \v_qsum,   0x3E0295B5, v137
    v_rcp_f32_e32 v138, v136
    v_mul_f32_e32 v138, s36, v138
    v_cmp_lt_f32_e32 vcc_lo, 0, v136
    v_cndmask_b32_e32 v138, 0, v138, vcc_lo

    .irp ldb, 0, 1, 2, 3
        global_load_b128 v[140:143], v72, s[6:7] offset:((\grp_id * 4 + \ldb) * 64 + 0)
        global_load_b128 v[144:147], v72, s[6:7] offset:((\grp_id * 4 + \ldb) * 64 + 16)
        global_load_b128 v[148:151], v72, s[6:7] offset:((\grp_id * 4 + \ldb) * 64 + 32)
        global_load_b128 v[152:155], v72, s[6:7] offset:((\grp_id * 4 + \ldb) * 64 + 48)
        s_waitcnt vmcnt(0)
        Q4_I8_PACK v[\qdst_base + \ldb * 4 + 0], v140, v141, v142, v143, v138, v136, v137
        Q4_I8_PACK v[\qdst_base + \ldb * 4 + 1], v144, v145, v146, v147, v138, v136, v137
        Q4_I8_PACK v[\qdst_base + \ldb * 4 + 2], v148, v149, v150, v151, v138, v136, v137
        Q4_I8_PACK v[\qdst_base + \ldb * 4 + 3], v152, v153, v154, v155, v138, v136, v137
    .endr
.endm

    QUANT_Q_GROUP64_RAW 0, 80, v120, v121
    QUANT_Q_GROUP64_RAW 1, 96, v122, v123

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
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v5, 0xF1000000
    v_mov_b32_e32 v6, 0
    s_mov_b32 s27, 4095
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s30, 1

    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lfallback_path

    // ========================================================================
    // FAST 8-WAVE COOPERATIVE KV8 INT8-WMMA PATH
    // ========================================================================
    v_mul_lo_u32 v2, 144, v1
    v_add_nc_u32_e32 v2, LDS_K_U8, v2
    v_lshlrev_b32_e32 v3, 4, v1
    v_lshlrev_b32_e32 v125, 5, v124

    v_lshrrev_b32_e32 v136, 4, v0
    v_and_b32_e32     v137, 15, v0
    v_mul_lo_u32      v7, 144, v136
    v_lshlrev_b32_e32 v138, 3, v137
    v_add_nc_u32_e32  v7, v7, v138
    v_add_nc_u32_e32  v7, LDS_K_U8, v7

    v_mul_lo_u32      v126, 136, v136
    v_add_nc_u32_e32  v126, v126, v138
    v_add_nc_u32_e32  v126, LDS_V_U8, v126

.Lcoop_loop:
    v_lshrrev_b32_e32 v138, 4, v0
    v_add_nc_u32_e32  v138, s24, v138
    v_cmp_ge_u32_e32  vcc_lo, s28, v138
    s_mov_b32         s31, vcc_lo

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_nowrap
    v_and_b32_e32 v138, s27, v138
.Lcoop_nowrap:
    v_lshlrev_b32_e32 v139, 8, v138
    v_and_b32_e32     v140, 15, v0
    v_lshlrev_b32_e32 v140, 3, v140
    v_add_nc_u32_e32  v139, v139, v140

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s28, s19
    s_cbranch_scc0 .Lcoop_load_part

    global_load_b64 v[136:137], v139, s[8:9]
    s_cmp_eq_u32 s17, 0
    s_cbranch_scc0 .Lcoop_full_v_other
    v_add_nc_u32_e32 v138, s24, v0
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_fsb_nowrap
    v_and_b32_e32 v138, s27, v138
.Lcoop_fsb_nowrap:
    v_lshlrev_b32_e32 v138, 4, v138
    v_cmp_gt_u32_e32 vcc_lo, 16, v0
    s_and_saveexec_b32 s32, vcc_lo
    global_load_b64 v[140:141], v138, s[12:13]
    s_mov_b32 exec_lo, s32
    global_load_b64 v[132:133], v139, s[10:11]
    s_and_saveexec_b32 s32, vcc_lo
    global_load_b64 v[134:135], v138, s[42:43]
    s_mov_b32 exec_lo, s32
    s_waitcnt vmcnt(2)
    s_branch .Lcoop_w0_store_k
.Lcoop_full_v_other:
    global_load_b64 v[132:133], v139, s[10:11]
    s_branch .Lcoop_wait_k_other

.Lcoop_load_part:
    v_mov_b32_e32 v136, 0
    v_mov_b32_e32 v137, 0
    v_mov_b32_e32 v132, 0
    v_mov_b32_e32 v133, 0
    s_and_saveexec_b32 s32, s31
    global_load_b64 v[136:137], v139, s[8:9]
    global_load_b64 v[132:133], v139, s[10:11]
    s_mov_b32 exec_lo, s32

    s_cmp_eq_u32 s17, 0
    s_cbranch_scc0 .Lcoop_wait_k_other

    v_mov_b32_e32 v140, 0
    v_mov_b32_e32 v141, 0
    v_mov_b32_e32 v134, 0
    v_mov_b32_e32 v135, 0
    v_add_nc_u32_e32 v138, s24, v0
    v_cmp_gt_u32_e32 vcc_lo, 16, v0
    s_mov_b32 s31, vcc_lo
    v_cmp_ge_u32_e32 vcc_lo, s28, v138
    s_and_b32 s31, vcc_lo, s31
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_sb_nowrap
    v_and_b32_e32 v138, s27, v138
.Lcoop_sb_nowrap:
    v_lshlrev_b32_e32 v138, 4, v138
    s_and_saveexec_b32 s32, s31
    global_load_b64 v[140:141], v138, s[12:13]
    global_load_b64 v[134:135], v138, s[42:43]
    s_mov_b32 exec_lo, s32

    s_waitcnt vmcnt(1)
.Lcoop_w0_store_k:
    v_xor_b32_e32 v136, s48, v136
    v_xor_b32_e32 v137, s48, v137
    ds_store_b64 v7, v[136:137]

    v_cmp_gt_u32_e32 vcc_lo, 16, v0
    s_and_saveexec_b32 s32, vcc_lo
    v_and_b32_e32     v138, 1, v0
    v_lshlrev_b32_e32 v138, 5, v138
    v_lshrrev_b32_e32 v139, 1, v0
    v_lshlrev_b32_e32 v139, 2, v139
    v_or_b32_e32      v138, v138, v139
    v_cvt_f32_f16_e64 v142, v140
    v_lshrrev_b32_e32 v143, 16, v140
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v138, v142 offset:LDS_K_SCALE0
    ds_store_b32 v138, v143 offset:LDS_K_BIAS0
    v_cvt_f32_f16_e64 v142, v141
    v_lshrrev_b32_e32 v143, 16, v141
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v138, v142 offset:LDS_K_SCALE1
    ds_store_b32 v138, v143 offset:LDS_K_BIAS1
    s_mov_b32 exec_lo, s32
    s_branch .Lcoop_k_bar

.Lcoop_wait_k_other:
    s_waitcnt vmcnt(1)
    v_xor_b32_e32 v136, s48, v136
    v_xor_b32_e32 v137, s48, v137
    ds_store_b64 v7, v[136:137]

.Lcoop_k_bar:
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_v_store
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_v_store

    ds_load_b128 v[136:139], v2 offset:0
    ds_load_b128 v[140:143], v2 offset:16
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[80:83], 0 neg_lo:[1,1,0]
    ds_load_b128 v[136:139], v2 offset:32
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[140:143], v[84:87], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[140:143], v2 offset:48
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[88:91], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[136:139], v2 offset:64
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[140:143], v[92:95], v[72:79] neg_lo:[1,1,0]

    ds_load_b128 v[140:143], v2 offset:80
    ds_load_b128 v[152:155], v125 offset:(LDS_K_SCALE0 + 0)
    ds_load_b128 v[156:159], v125 offset:(LDS_K_SCALE0 + 16)
    s_waitcnt lgkmcnt(3)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[136:139], v[96:99], 0 neg_lo:[1,1,0]
    v_mov_b32_e32 v130, v120
    v_mov_b32_e32 v131, v120
    .irp r, 0, 1, 2, 3
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
    .endr

    ds_load_b128 v[136:139], v2 offset:96
    s_waitcnt lgkmcnt(3)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[140:143], v[100:103], v[144:151] neg_lo:[1,1,0]
    .irp r, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v130, v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v131, v[73 + \r]
    .endr

    ds_load_b128 v[140:143], v2 offset:112
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[136:139], v[104:107], v[144:151] neg_lo:[1,1,0]
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[72 + \r], v[152 + \r], v[72 + \r] :: v_dual_mul_f32 v[73 + \r], v[153 + \r], v[73 + \r]
    .endr
    ds_load_b128 v[152:155], v125 offset:(LDS_K_BIAS0 + 0)
    ds_load_b128 v[156:159], v125 offset:(LDS_K_BIAS0 + 16)
    s_waitcnt lgkmcnt(2)
    v_wmma_i32_16x16x16_iu8 v[144:151], v[140:143], v[108:111], v[144:151] neg_lo:[1,1,0]

    v_mov_b32_e32 v130, v121
    v_mov_b32_e32 v131, v121
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v130, v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v131, v[153 + \r]
    .endr

    ds_load_b128 v[152:155], v125 offset:(LDS_K_SCALE1 + 0)
    ds_load_b128 v[156:159], v125 offset:(LDS_K_SCALE1 + 16)
    v_mov_b32_e32 v130, v122
    v_mov_b32_e32 v131, v122
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[144 + \r], v[144 + \r]
    .endr
    .irp r, 0, 2, 4, 6
        v_dual_mul_f32 v[144 + \r], v130, v[144 + \r] :: v_dual_mul_f32 v[145 + \r], v131, v[145 + \r]
    .endr
    v_mov_b32_e32 v130, v123
    v_mov_b32_e32 v131, v123
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v[144 + \r], v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v[145 + \r], v[153 + \r]
    .endr

    ds_load_b128 v[152:155], v125 offset:(LDS_K_BIAS1 + 0)
    ds_load_b128 v[156:159], v125 offset:(LDS_K_BIAS1 + 16)
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 2, 4, 6
        v_dual_fmac_f32 v[72 + \r], v130, v[152 + \r] :: v_dual_fmac_f32 v[73 + \r], v131, v[153 + \r]
    .endr

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lcoop_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lcoop_softmax

.Lcoop_mask:
    v_add_nc_u32_e32 v138, s24, v124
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
    ONLINE_SOFTMAX_RAW_RESCALE .Lcoop_skip_resc

.Lcoop_v_store:
    s_waitcnt vmcnt(0)
    v_xor_b32_e32 v132, s48, v132
    v_xor_b32_e32 v133, s48, v133
    ds_store_b64 v126, v[132:133]

    s_cmp_eq_u32 s17, 0
    s_cbranch_scc0 .Lcoop_v_bar
    v_cmp_gt_u32_e32 vcc_lo, 16, v0
    s_and_saveexec_b32 s32, vcc_lo
    v_and_b32_e32     v138, 1, v0
    v_lshlrev_b32_e32 v138, 5, v138
    v_lshrrev_b32_e32 v139, 1, v0
    v_lshlrev_b32_e32 v139, 2, v139
    v_or_b32_e32      v138, v138, v139
    v_cvt_f32_f16_e64 v142, v134
    v_lshrrev_b32_e32 v143, 16, v134
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v138, v142 offset:LDS_V_SCALE0
    ds_store_b32 v138, v143 offset:LDS_V_BIAS0
    v_cvt_f32_f16_e64 v142, v135
    v_lshrrev_b32_e32 v143, 16, v135
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v138, v142 offset:LDS_V_SCALE1
    ds_store_b32 v138, v143 offset:LDS_V_BIAS1
    s_mov_b32 exec_lo, s32

.Lcoop_v_bar:
    s_waitcnt lgkmcnt(0)
    s_barrier

    v_lshrrev_b32_e32 v136, 2, v0
    v_and_b32_e32     v137, 3, v0
    v_mul_lo_u32      v144, 544, v137
    v_lshlrev_b32_e32 v145, 1, v136
    v_add_nc_u32_e32  v144, v144, v145
    v_add_nc_u32_e32  v144, LDS_V_U8, v144

    v_lshlrev_b32_e32 v145, 5, v136
    v_lshlrev_b32_e32 v146, 2, v137
    v_add_nc_u32_e32  v145, v145, v146

    ds_load_u16 v138, v144 offset:0
    ds_load_u16 v139, v144 offset:136
    ds_load_u16 v140, v144 offset:272
    ds_load_u16 v141, v144 offset:408
    s_waitcnt lgkmcnt(0)

    v_perm_b32 v142, v139, v138, s44
    v_perm_b32 v143, v141, v140, s44
    v_perm_b32 v146, v143, v142, s45
    v_perm_b32 v147, v143, v142, s46
    ds_store_b32 v145, v146 offset:0
    ds_store_b32 v145, v147 offset:16

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_next_blk
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_next_blk

    PREP_P_BOTH_GROUPS LDS_V_SCALE0, LDS_V_BIAS0, LDS_V_SCALE1, LDS_V_BIAS1

    WMMA_PV_U8_QUAD 0, 0, 112
    v_mov_b32_e32 v130, v127
    v_mov_b32_e32 v131, v127
    WMMA_PV_U8_QUAD 4, 4, 116

.Lcoop_next_blk:
    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s28, s24
    s_cbranch_scc1 .Lcoop_loop

    s_barrier
    s_branch .Lsplit_epilogue

    // ========================================================================
    // BARRIER-FREE FALLBACK PATH (per-row split-KV, private 2 KiB LDS/wave) (see k_gqa_splitkv_s1_i8.s)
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

    v_lshlrev_b32_e32 v125, 5, v124
    v_add_nc_u32_e32  v125, 1536, v125
    v_add_nc_u32_e32  v125, s32, v125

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
    v_lshlrev_b32_e32 v126, 4, v7
    v_lshlrev_b32_e32 v7, 8, v7

    v_mov_b32_e32 v136, 0
    v_mov_b32_e32 v137, 0
    v_mov_b32_e32 v138, 0
    v_mov_b32_e32 v139, 0
    v_cmp_eq_u32_e32 vcc_lo, 0, v124
    s_and_b32 s31, vcc_lo, s28
    s_and_saveexec_b32 s19, s31
    global_load_b64 v[136:137], v126, s[12:13]
    global_load_b64 v[138:139], v126, s[42:43]
    s_mov_b32 exec_lo, s19
    s_waitcnt vmcnt(0)

    v_cmp_eq_u32_e32 vcc_lo, 0, v124
    s_and_saveexec_b32 s19, vcc_lo
    v_and_b32_e32     v140, 1, v1
    v_lshlrev_b32_e32 v140, 5, v140
    v_lshrrev_b32_e32 v141, 1, v1
    v_lshlrev_b32_e32 v141, 2, v141
    v_or_b32_e32      v140, v140, v141
    v_add_nc_u32_e32  v140, s32, v140
    v_cvt_f32_f16_e64 v142, v136
    v_lshrrev_b32_e32 v143, 16, v136
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v140, v142 offset:1536
    ds_store_b32 v140, v143 offset:1600
    v_cvt_f32_f16_e64 v142, v137
    v_lshrrev_b32_e32 v143, 16, v137
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v140, v142 offset:1664
    ds_store_b32 v140, v143 offset:1728
    v_cvt_f32_f16_e64 v142, v138
    v_lshrrev_b32_e32 v143, 16, v138
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v140, v142 offset:1792
    ds_store_b32 v140, v143 offset:1856
    v_cvt_f32_f16_e64 v142, v139
    v_lshrrev_b32_e32 v143, 16, v139
    v_cvt_f32_f16_e64 v143, v143
    v_fmac_f32_e32    v143, s49, v142
    ds_store_b32 v140, v142 offset:1920
    ds_store_b32 v140, v143 offset:1984
    s_mov_b32 exec_lo, s19

.macro FB_K_LOAD_WMMA db, acc_base, is_first
    v_mov_b32_e32 v136, 0
    v_mov_b32_e32 v137, 0
    v_mov_b32_e32 v138, 0
    v_mov_b32_e32 v139, 0
    s_and_saveexec_b32 s19, s28
    global_load_b128 v[136:139], v7, s[8:9] offset:(\db * 16)
    s_mov_b32 exec_lo, s19
    s_waitcnt vmcnt(0)
    v_xor_b32_e32 v136, s48, v136
    v_xor_b32_e32 v137, s48, v137
    v_xor_b32_e32 v138, s48, v138
    v_xor_b32_e32 v139, s48, v139
    .if \is_first
        v_wmma_i32_16x16x16_iu8 v[\acc_base : \acc_base + 7], v[136:139], v[80 + \db * 4 : 80 + \db * 4 + 3], 0 neg_lo:[1,1,0]
    .else
        v_wmma_i32_16x16x16_iu8 v[\acc_base : \acc_base + 7], v[136:139], v[80 + \db * 4 : 80 + \db * 4 + 3], v[\acc_base : \acc_base + 7] neg_lo:[1,1,0]
    .endif
.endm

    FB_K_LOAD_WMMA 0, 72,  1
    FB_K_LOAD_WMMA 1, 72,  0
    FB_K_LOAD_WMMA 2, 72,  0
    FB_K_LOAD_WMMA 3, 72,  0
    FB_K_LOAD_WMMA 4, 144, 1
    FB_K_LOAD_WMMA 5, 144, 0
    FB_K_LOAD_WMMA 6, 144, 0
    FB_K_LOAD_WMMA 7, 144, 0

    s_waitcnt lgkmcnt(0)
    DEQUANT_S_KV8 0, 64, 128, 192

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lfb_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lfb_softmax
.Lfb_mask:
    v_add_nc_u32_e32 v138, s24, v124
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
    ONLINE_SOFTMAX_RAW_RESCALE .Lfb_skip_resc

    PREP_P_BOTH_GROUPS 256, 320, 384, 448

    v_lshlrev_b32_e32 v134, 3, v124
    v_add_nc_u32_e32  v134, v7, v134
    s_mov_b32 s41, 0
.Lfb_vpass:
    v_lshlrev_b32_e32 v135, 7, v124
    v_add_nc_u32_e32  v135, v135, v1
    v_add_nc_u32_e32  v135, s32, v135
    s_mov_b32 s19, 0
.Lfb_vtr_lp:
    v_mov_b32_e32 v136, 0
    v_mov_b32_e32 v137, 0
    s_and_saveexec_b32 s31, s28
    global_load_b64 v[136:137], v134, s[10:11]
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    v_xor_b32_e32 v136, s48, v136
    v_xor_b32_e32 v137, s48, v137

    ds_store_b8 v135, v136 offset:0
    v_lshrrev_b32_e32 v138, 8, v136
    ds_store_b8 v135, v138 offset:16
    v_lshrrev_b32_e32 v138, 16, v136
    ds_store_b8 v135, v138 offset:32
    v_lshrrev_b32_e32 v138, 24, v136
    ds_store_b8 v135, v138 offset:48
    ds_store_b8 v135, v137 offset:64
    v_lshrrev_b32_e32 v138, 8, v137
    ds_store_b8 v135, v138 offset:80
    v_lshrrev_b32_e32 v138, 16, v137
    ds_store_b8 v135, v138 offset:96
    v_lshrrev_b32_e32 v138, 24, v137
    ds_store_b8 v135, v138 offset:112

    v_add_nc_u32_e32 v134, 16, v134
    v_add_nc_u32_e32 v135, 256, v135
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lfb_vtr_lp
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, 0
    s_cbranch_scc0 .Lfb_vwmma_hi
    WMMA_PV_U8_QUAD 0, 0, 112
    s_mov_b32 s41, 1
    s_branch .Lfb_vpass
.Lfb_vwmma_hi:
    v_mov_b32_e32 v130, v127
    v_mov_b32_e32 v131, v127
    WMMA_PV_U8_QUAD 4, 0, 116

    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s66, s24
    s_cbranch_scc1 .Lfb_loop

    // ========================================================================
    // SPLIT-KV EPILOGUE: add bias_run ONCE, store (m, l) + unnormalized O_part (see k_gqa_splitkv_s1_i8.s)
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
    v_mov_b32_e32 v131, v128
    .irp ob, 8, 16, 24, 32
        v_dual_add_f32 v[\ob + 0], v128, v[\ob + 0] :: v_dual_add_f32 v[\ob + 1], v131, v[\ob + 1]
        v_dual_add_f32 v[\ob + 2], v128, v[\ob + 2] :: v_dual_add_f32 v[\ob + 3], v131, v[\ob + 3]
        v_dual_add_f32 v[\ob + 4], v128, v[\ob + 4] :: v_dual_add_f32 v[\ob + 5], v131, v[\ob + 5]
        v_dual_add_f32 v[\ob + 6], v128, v[\ob + 6] :: v_dual_add_f32 v[\ob + 7], v131, v[\ob + 7]
    .endr
    v_mov_b32_e32 v130, v129
    .irp ob, 40, 48, 56, 64
        v_dual_add_f32 v[\ob + 0], v130, v[\ob + 0] :: v_dual_add_f32 v[\ob + 1], v129, v[\ob + 1]
        v_dual_add_f32 v[\ob + 2], v130, v[\ob + 2] :: v_dual_add_f32 v[\ob + 3], v129, v[\ob + 3]
        v_dual_add_f32 v[\ob + 4], v130, v[\ob + 4] :: v_dual_add_f32 v[\ob + 5], v129, v[\ob + 5]
        v_dual_add_f32 v[\ob + 6], v130, v[\ob + 6] :: v_dual_add_f32 v[\ob + 7], v129, v[\ob + 7]
    .endr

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
.size k_gqa_splitkv_s1_i8_kv8, .-k_gqa_splitkv_s1_i8_kv8

.rodata
.p2align 6
.amdhsa_kernel k_gqa_splitkv_s1_i8_kv8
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
