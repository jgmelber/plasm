// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_combine.s - merge the QSA attention chunk partials, normalize, sigmoid gate.
// Contract: arch/gfx1201/engines/qwen4/qwen4_ctx.inc (KA_CB_*, the cell rule, ACT_QSA_PART_*).
//
// One wave per (row, head): wg = row*16 + h. n_chunks = ceil(n_cells/64) from the cell rule.
// Lane c holds chunk c's {m, l} (v4/v5) and chunk c+32's (v6/v7); missing chunks get m = -inf, l = 0.
// M = max m (wave reduction), w_c = exp2(m_c - M) per lane, L = sum l_c*w_c (wave reduction).
// O = sum_c w_c * O_c in batches of 8 chunks (16 b128 loads in flight; w_c by v_readlane; chunks past
// n_chunks read chunk 0 with weight 0). out = (O / L) * sigmoid(gate), the epilogue of k_gqa_gate_fast.
//
// Kernarg (40 B): +0x00 out f32[rows][16][256], +0x08 gate f32[rows][16][256], +0x10 part_o, +0x18 part_ml,
//   +0x20 u32 pos0, +0x24 u32 nrows
// Launch: block_x = 32, grid_x = nrows*16*32, lds 0.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
.text
.globl k_qsa_combine
.p2align 8
.type k_qsa_combine,@function
k_qsa_combine:
    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] out, s[6:7] gate, s[8:9] part_o, s[10:11] part_ml
    s_load_b64      s[12:13], s[0:1], 0x20      // s12 pos0, s13 nrows
    v_and_b32       v0, 31, v0
    v_lshlrev_b32   v2, 4, v0                   // lane*16
    s_lshr_b32      s14, s2, 4                  // row
    s_waitcnt       lgkmcnt(0)
    s_cmp_ge_u32    s14, s13
    s_cbranch_scc1  .Lexit
    s_add_u32       s15, s12, s14
    s_add_u32       s15, s15, 1                 // r+1
    s_lshr_b32      s16, s15, 2                 // nv
    s_and_b32       s17, s15, 3                 // tail
    s_cmp_gt_u32    s16, 512                    // sparse row?
    s_cselect_b32   s18, 2048, 0
    s_cselect_b32   s17, s17, 0
    s_cselect_b32   s15, 0, s15                 // dense: r+1
    s_add_u32       s15, s15, s17
    s_add_u32       s15, s15, s18               // n_cells = dense ? r+1 : 2048 + tail
    s_add_u32       s31, s15, 63
    s_lshr_b32      s31, s31, 6                 // n_chunks
    s_mul_i32       s16, s2, 33                 // first partial of (row, h)
    s_lshl_b32      s17, s16, 3
    s_add_u32       s10, s10, s17
    s_addc_u32      s11, s11, 0
    s_lshl_b32      s17, s16, 10
    s_add_u32       s8, s8, s17
    s_addc_u32      s9, s9, 0
    s_lshl_b32      s17, s2, 10                 // (row*16 + h)*1024
    s_add_u32       s4, s4, s17
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s17
    s_addc_u32      s7, s7, 0
    global_load_b128 v[8:11], v2, s[6:7]        // gate
    global_load_b128 v[12:15], v2, s[6:7] offset:512
    v_lshlrev_b32   v3, 3, v0                   // lane*8
    global_load_b64 v[4:5], v3, s[10:11]        // chunk lane
    global_load_b64 v[6:7], v3, s[10:11] offset:256  // chunk lane+32
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_add_nc_u32_e32 v1, 32, v0
    s_waitcnt       vmcnt(0)
    v_cmp_gt_u32_e32 vcc_lo, s31, v0
    v_cndmask_b32_e32 v4, 0xff800000, v4, vcc_lo
    v_cndmask_b32_e32 v5, 0, v5, vcc_lo
    v_cmp_gt_u32_e32 vcc_lo, s31, v1
    v_cndmask_b32_e32 v6, 0xff800000, v6, vcc_lo
    v_cndmask_b32_e32 v7, 0, v7, vcc_lo
    v_max_f32_e32   v1, v4, v6
    v_max_f32_dpp   v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v3, v1, s38, s39
    v_max_f32_e32   v1, v1, v3                  // M in every lane
    v_sub_f32_e32   v4, v4, v1
    v_exp_f32_e32   v4, v4                      // w_c, c = lane
    v_sub_f32_e32   v6, v6, v1
    v_exp_f32_e32   v6, v6                      // w_c, c = lane + 32
    v_mul_f32_e32   v5, v5, v4
    v_fmac_f32_e32  v5, v7, v6
    v_add_f32_dpp   v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v3, v5, s38, s39
    v_add_f32_e32   v5, v5, v3
                                                // L in every lane
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    s_cmp_ge_u32    s31, 1
    s_cbranch_scc0  .Lfinal                     // batch 0: chunks 0..7
    s_cmp_gt_u32    s31, 0
    s_cselect_b32   s40, 0, 0
    v_add_nc_u32_e32 v88, s40, v2
    s_cmp_gt_u32    s31, 1
    s_cselect_b32   s40, 1024, 0
    v_add_nc_u32_e32 v89, s40, v2
    s_cmp_gt_u32    s31, 2
    s_cselect_b32   s40, 2048, 0
    v_add_nc_u32_e32 v90, s40, v2
    s_cmp_gt_u32    s31, 3
    s_cselect_b32   s40, 3072, 0
    v_add_nc_u32_e32 v91, s40, v2
    s_cmp_gt_u32    s31, 4
    s_cselect_b32   s40, 4096, 0
    v_add_nc_u32_e32 v92, s40, v2
    s_cmp_gt_u32    s31, 5
    s_cselect_b32   s40, 5120, 0
    v_add_nc_u32_e32 v93, s40, v2
    s_cmp_gt_u32    s31, 6
    s_cselect_b32   s40, 6144, 0
    v_add_nc_u32_e32 v94, s40, v2
    s_cmp_gt_u32    s31, 7
    s_cselect_b32   s40, 7168, 0
    v_add_nc_u32_e32 v95, s40, v2
    global_load_b128 v[24:27], v88, s[8:9]
    global_load_b128 v[28:31], v88, s[8:9] offset:512
    global_load_b128 v[32:35], v89, s[8:9]
    global_load_b128 v[36:39], v89, s[8:9] offset:512
    global_load_b128 v[40:43], v90, s[8:9]
    global_load_b128 v[44:47], v90, s[8:9] offset:512
    global_load_b128 v[48:51], v91, s[8:9]
    global_load_b128 v[52:55], v91, s[8:9] offset:512
    global_load_b128 v[56:59], v92, s[8:9]
    global_load_b128 v[60:63], v92, s[8:9] offset:512
    global_load_b128 v[64:67], v93, s[8:9]
    global_load_b128 v[68:71], v93, s[8:9] offset:512
    global_load_b128 v[72:75], v94, s[8:9]
    global_load_b128 v[76:79], v94, s[8:9] offset:512
    global_load_b128 v[80:83], v95, s[8:9]
    global_load_b128 v[84:87], v95, s[8:9] offset:512
    v_readlane_b32  s40, v4, 0
    v_readlane_b32  s41, v4, 1
    v_readlane_b32  s42, v4, 2
    v_readlane_b32  s43, v4, 3
    v_readlane_b32  s44, v4, 4
    v_readlane_b32  s45, v4, 5
    v_readlane_b32  s46, v4, 6
    v_readlane_b32  s47, v4, 7
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, s40, v24
    v_fmac_f32_e32  v17, s40, v25
    v_fmac_f32_e32  v18, s40, v26
    v_fmac_f32_e32  v19, s40, v27
    v_fmac_f32_e32  v20, s40, v28
    v_fmac_f32_e32  v21, s40, v29
    v_fmac_f32_e32  v22, s40, v30
    v_fmac_f32_e32  v23, s40, v31
    v_fmac_f32_e32  v16, s41, v32
    v_fmac_f32_e32  v17, s41, v33
    v_fmac_f32_e32  v18, s41, v34
    v_fmac_f32_e32  v19, s41, v35
    v_fmac_f32_e32  v20, s41, v36
    v_fmac_f32_e32  v21, s41, v37
    v_fmac_f32_e32  v22, s41, v38
    v_fmac_f32_e32  v23, s41, v39
    v_fmac_f32_e32  v16, s42, v40
    v_fmac_f32_e32  v17, s42, v41
    v_fmac_f32_e32  v18, s42, v42
    v_fmac_f32_e32  v19, s42, v43
    v_fmac_f32_e32  v20, s42, v44
    v_fmac_f32_e32  v21, s42, v45
    v_fmac_f32_e32  v22, s42, v46
    v_fmac_f32_e32  v23, s42, v47
    v_fmac_f32_e32  v16, s43, v48
    v_fmac_f32_e32  v17, s43, v49
    v_fmac_f32_e32  v18, s43, v50
    v_fmac_f32_e32  v19, s43, v51
    v_fmac_f32_e32  v20, s43, v52
    v_fmac_f32_e32  v21, s43, v53
    v_fmac_f32_e32  v22, s43, v54
    v_fmac_f32_e32  v23, s43, v55
    v_fmac_f32_e32  v16, s44, v56
    v_fmac_f32_e32  v17, s44, v57
    v_fmac_f32_e32  v18, s44, v58
    v_fmac_f32_e32  v19, s44, v59
    v_fmac_f32_e32  v20, s44, v60
    v_fmac_f32_e32  v21, s44, v61
    v_fmac_f32_e32  v22, s44, v62
    v_fmac_f32_e32  v23, s44, v63
    v_fmac_f32_e32  v16, s45, v64
    v_fmac_f32_e32  v17, s45, v65
    v_fmac_f32_e32  v18, s45, v66
    v_fmac_f32_e32  v19, s45, v67
    v_fmac_f32_e32  v20, s45, v68
    v_fmac_f32_e32  v21, s45, v69
    v_fmac_f32_e32  v22, s45, v70
    v_fmac_f32_e32  v23, s45, v71
    v_fmac_f32_e32  v16, s46, v72
    v_fmac_f32_e32  v17, s46, v73
    v_fmac_f32_e32  v18, s46, v74
    v_fmac_f32_e32  v19, s46, v75
    v_fmac_f32_e32  v20, s46, v76
    v_fmac_f32_e32  v21, s46, v77
    v_fmac_f32_e32  v22, s46, v78
    v_fmac_f32_e32  v23, s46, v79
    v_fmac_f32_e32  v16, s47, v80
    v_fmac_f32_e32  v17, s47, v81
    v_fmac_f32_e32  v18, s47, v82
    v_fmac_f32_e32  v19, s47, v83
    v_fmac_f32_e32  v20, s47, v84
    v_fmac_f32_e32  v21, s47, v85
    v_fmac_f32_e32  v22, s47, v86
    v_fmac_f32_e32  v23, s47, v87
    s_cmp_ge_u32    s31, 9
    s_cbranch_scc0  .Lfinal                     // batch 1: chunks 8..15
    s_cmp_gt_u32    s31, 8
    s_cselect_b32   s40, 8192, 0
    v_add_nc_u32_e32 v88, s40, v2
    s_cmp_gt_u32    s31, 9
    s_cselect_b32   s40, 9216, 0
    v_add_nc_u32_e32 v89, s40, v2
    s_cmp_gt_u32    s31, 10
    s_cselect_b32   s40, 10240, 0
    v_add_nc_u32_e32 v90, s40, v2
    s_cmp_gt_u32    s31, 11
    s_cselect_b32   s40, 11264, 0
    v_add_nc_u32_e32 v91, s40, v2
    s_cmp_gt_u32    s31, 12
    s_cselect_b32   s40, 12288, 0
    v_add_nc_u32_e32 v92, s40, v2
    s_cmp_gt_u32    s31, 13
    s_cselect_b32   s40, 13312, 0
    v_add_nc_u32_e32 v93, s40, v2
    s_cmp_gt_u32    s31, 14
    s_cselect_b32   s40, 14336, 0
    v_add_nc_u32_e32 v94, s40, v2
    s_cmp_gt_u32    s31, 15
    s_cselect_b32   s40, 15360, 0
    v_add_nc_u32_e32 v95, s40, v2
    global_load_b128 v[24:27], v88, s[8:9]
    global_load_b128 v[28:31], v88, s[8:9] offset:512
    global_load_b128 v[32:35], v89, s[8:9]
    global_load_b128 v[36:39], v89, s[8:9] offset:512
    global_load_b128 v[40:43], v90, s[8:9]
    global_load_b128 v[44:47], v90, s[8:9] offset:512
    global_load_b128 v[48:51], v91, s[8:9]
    global_load_b128 v[52:55], v91, s[8:9] offset:512
    global_load_b128 v[56:59], v92, s[8:9]
    global_load_b128 v[60:63], v92, s[8:9] offset:512
    global_load_b128 v[64:67], v93, s[8:9]
    global_load_b128 v[68:71], v93, s[8:9] offset:512
    global_load_b128 v[72:75], v94, s[8:9]
    global_load_b128 v[76:79], v94, s[8:9] offset:512
    global_load_b128 v[80:83], v95, s[8:9]
    global_load_b128 v[84:87], v95, s[8:9] offset:512
    v_readlane_b32  s40, v4, 8
    v_readlane_b32  s41, v4, 9
    v_readlane_b32  s42, v4, 10
    v_readlane_b32  s43, v4, 11
    v_readlane_b32  s44, v4, 12
    v_readlane_b32  s45, v4, 13
    v_readlane_b32  s46, v4, 14
    v_readlane_b32  s47, v4, 15
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, s40, v24
    v_fmac_f32_e32  v17, s40, v25
    v_fmac_f32_e32  v18, s40, v26
    v_fmac_f32_e32  v19, s40, v27
    v_fmac_f32_e32  v20, s40, v28
    v_fmac_f32_e32  v21, s40, v29
    v_fmac_f32_e32  v22, s40, v30
    v_fmac_f32_e32  v23, s40, v31
    v_fmac_f32_e32  v16, s41, v32
    v_fmac_f32_e32  v17, s41, v33
    v_fmac_f32_e32  v18, s41, v34
    v_fmac_f32_e32  v19, s41, v35
    v_fmac_f32_e32  v20, s41, v36
    v_fmac_f32_e32  v21, s41, v37
    v_fmac_f32_e32  v22, s41, v38
    v_fmac_f32_e32  v23, s41, v39
    v_fmac_f32_e32  v16, s42, v40
    v_fmac_f32_e32  v17, s42, v41
    v_fmac_f32_e32  v18, s42, v42
    v_fmac_f32_e32  v19, s42, v43
    v_fmac_f32_e32  v20, s42, v44
    v_fmac_f32_e32  v21, s42, v45
    v_fmac_f32_e32  v22, s42, v46
    v_fmac_f32_e32  v23, s42, v47
    v_fmac_f32_e32  v16, s43, v48
    v_fmac_f32_e32  v17, s43, v49
    v_fmac_f32_e32  v18, s43, v50
    v_fmac_f32_e32  v19, s43, v51
    v_fmac_f32_e32  v20, s43, v52
    v_fmac_f32_e32  v21, s43, v53
    v_fmac_f32_e32  v22, s43, v54
    v_fmac_f32_e32  v23, s43, v55
    v_fmac_f32_e32  v16, s44, v56
    v_fmac_f32_e32  v17, s44, v57
    v_fmac_f32_e32  v18, s44, v58
    v_fmac_f32_e32  v19, s44, v59
    v_fmac_f32_e32  v20, s44, v60
    v_fmac_f32_e32  v21, s44, v61
    v_fmac_f32_e32  v22, s44, v62
    v_fmac_f32_e32  v23, s44, v63
    v_fmac_f32_e32  v16, s45, v64
    v_fmac_f32_e32  v17, s45, v65
    v_fmac_f32_e32  v18, s45, v66
    v_fmac_f32_e32  v19, s45, v67
    v_fmac_f32_e32  v20, s45, v68
    v_fmac_f32_e32  v21, s45, v69
    v_fmac_f32_e32  v22, s45, v70
    v_fmac_f32_e32  v23, s45, v71
    v_fmac_f32_e32  v16, s46, v72
    v_fmac_f32_e32  v17, s46, v73
    v_fmac_f32_e32  v18, s46, v74
    v_fmac_f32_e32  v19, s46, v75
    v_fmac_f32_e32  v20, s46, v76
    v_fmac_f32_e32  v21, s46, v77
    v_fmac_f32_e32  v22, s46, v78
    v_fmac_f32_e32  v23, s46, v79
    v_fmac_f32_e32  v16, s47, v80
    v_fmac_f32_e32  v17, s47, v81
    v_fmac_f32_e32  v18, s47, v82
    v_fmac_f32_e32  v19, s47, v83
    v_fmac_f32_e32  v20, s47, v84
    v_fmac_f32_e32  v21, s47, v85
    v_fmac_f32_e32  v22, s47, v86
    v_fmac_f32_e32  v23, s47, v87
    s_cmp_ge_u32    s31, 17
    s_cbranch_scc0  .Lfinal                     // batch 2: chunks 16..23
    s_cmp_gt_u32    s31, 16
    s_cselect_b32   s40, 16384, 0
    v_add_nc_u32_e32 v88, s40, v2
    s_cmp_gt_u32    s31, 17
    s_cselect_b32   s40, 17408, 0
    v_add_nc_u32_e32 v89, s40, v2
    s_cmp_gt_u32    s31, 18
    s_cselect_b32   s40, 18432, 0
    v_add_nc_u32_e32 v90, s40, v2
    s_cmp_gt_u32    s31, 19
    s_cselect_b32   s40, 19456, 0
    v_add_nc_u32_e32 v91, s40, v2
    s_cmp_gt_u32    s31, 20
    s_cselect_b32   s40, 20480, 0
    v_add_nc_u32_e32 v92, s40, v2
    s_cmp_gt_u32    s31, 21
    s_cselect_b32   s40, 21504, 0
    v_add_nc_u32_e32 v93, s40, v2
    s_cmp_gt_u32    s31, 22
    s_cselect_b32   s40, 22528, 0
    v_add_nc_u32_e32 v94, s40, v2
    s_cmp_gt_u32    s31, 23
    s_cselect_b32   s40, 23552, 0
    v_add_nc_u32_e32 v95, s40, v2
    global_load_b128 v[24:27], v88, s[8:9]
    global_load_b128 v[28:31], v88, s[8:9] offset:512
    global_load_b128 v[32:35], v89, s[8:9]
    global_load_b128 v[36:39], v89, s[8:9] offset:512
    global_load_b128 v[40:43], v90, s[8:9]
    global_load_b128 v[44:47], v90, s[8:9] offset:512
    global_load_b128 v[48:51], v91, s[8:9]
    global_load_b128 v[52:55], v91, s[8:9] offset:512
    global_load_b128 v[56:59], v92, s[8:9]
    global_load_b128 v[60:63], v92, s[8:9] offset:512
    global_load_b128 v[64:67], v93, s[8:9]
    global_load_b128 v[68:71], v93, s[8:9] offset:512
    global_load_b128 v[72:75], v94, s[8:9]
    global_load_b128 v[76:79], v94, s[8:9] offset:512
    global_load_b128 v[80:83], v95, s[8:9]
    global_load_b128 v[84:87], v95, s[8:9] offset:512
    v_readlane_b32  s40, v4, 16
    v_readlane_b32  s41, v4, 17
    v_readlane_b32  s42, v4, 18
    v_readlane_b32  s43, v4, 19
    v_readlane_b32  s44, v4, 20
    v_readlane_b32  s45, v4, 21
    v_readlane_b32  s46, v4, 22
    v_readlane_b32  s47, v4, 23
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, s40, v24
    v_fmac_f32_e32  v17, s40, v25
    v_fmac_f32_e32  v18, s40, v26
    v_fmac_f32_e32  v19, s40, v27
    v_fmac_f32_e32  v20, s40, v28
    v_fmac_f32_e32  v21, s40, v29
    v_fmac_f32_e32  v22, s40, v30
    v_fmac_f32_e32  v23, s40, v31
    v_fmac_f32_e32  v16, s41, v32
    v_fmac_f32_e32  v17, s41, v33
    v_fmac_f32_e32  v18, s41, v34
    v_fmac_f32_e32  v19, s41, v35
    v_fmac_f32_e32  v20, s41, v36
    v_fmac_f32_e32  v21, s41, v37
    v_fmac_f32_e32  v22, s41, v38
    v_fmac_f32_e32  v23, s41, v39
    v_fmac_f32_e32  v16, s42, v40
    v_fmac_f32_e32  v17, s42, v41
    v_fmac_f32_e32  v18, s42, v42
    v_fmac_f32_e32  v19, s42, v43
    v_fmac_f32_e32  v20, s42, v44
    v_fmac_f32_e32  v21, s42, v45
    v_fmac_f32_e32  v22, s42, v46
    v_fmac_f32_e32  v23, s42, v47
    v_fmac_f32_e32  v16, s43, v48
    v_fmac_f32_e32  v17, s43, v49
    v_fmac_f32_e32  v18, s43, v50
    v_fmac_f32_e32  v19, s43, v51
    v_fmac_f32_e32  v20, s43, v52
    v_fmac_f32_e32  v21, s43, v53
    v_fmac_f32_e32  v22, s43, v54
    v_fmac_f32_e32  v23, s43, v55
    v_fmac_f32_e32  v16, s44, v56
    v_fmac_f32_e32  v17, s44, v57
    v_fmac_f32_e32  v18, s44, v58
    v_fmac_f32_e32  v19, s44, v59
    v_fmac_f32_e32  v20, s44, v60
    v_fmac_f32_e32  v21, s44, v61
    v_fmac_f32_e32  v22, s44, v62
    v_fmac_f32_e32  v23, s44, v63
    v_fmac_f32_e32  v16, s45, v64
    v_fmac_f32_e32  v17, s45, v65
    v_fmac_f32_e32  v18, s45, v66
    v_fmac_f32_e32  v19, s45, v67
    v_fmac_f32_e32  v20, s45, v68
    v_fmac_f32_e32  v21, s45, v69
    v_fmac_f32_e32  v22, s45, v70
    v_fmac_f32_e32  v23, s45, v71
    v_fmac_f32_e32  v16, s46, v72
    v_fmac_f32_e32  v17, s46, v73
    v_fmac_f32_e32  v18, s46, v74
    v_fmac_f32_e32  v19, s46, v75
    v_fmac_f32_e32  v20, s46, v76
    v_fmac_f32_e32  v21, s46, v77
    v_fmac_f32_e32  v22, s46, v78
    v_fmac_f32_e32  v23, s46, v79
    v_fmac_f32_e32  v16, s47, v80
    v_fmac_f32_e32  v17, s47, v81
    v_fmac_f32_e32  v18, s47, v82
    v_fmac_f32_e32  v19, s47, v83
    v_fmac_f32_e32  v20, s47, v84
    v_fmac_f32_e32  v21, s47, v85
    v_fmac_f32_e32  v22, s47, v86
    v_fmac_f32_e32  v23, s47, v87
    s_cmp_ge_u32    s31, 25
    s_cbranch_scc0  .Lfinal                     // batch 3: chunks 24..31
    s_cmp_gt_u32    s31, 24
    s_cselect_b32   s40, 24576, 0
    v_add_nc_u32_e32 v88, s40, v2
    s_cmp_gt_u32    s31, 25
    s_cselect_b32   s40, 25600, 0
    v_add_nc_u32_e32 v89, s40, v2
    s_cmp_gt_u32    s31, 26
    s_cselect_b32   s40, 26624, 0
    v_add_nc_u32_e32 v90, s40, v2
    s_cmp_gt_u32    s31, 27
    s_cselect_b32   s40, 27648, 0
    v_add_nc_u32_e32 v91, s40, v2
    s_cmp_gt_u32    s31, 28
    s_cselect_b32   s40, 28672, 0
    v_add_nc_u32_e32 v92, s40, v2
    s_cmp_gt_u32    s31, 29
    s_cselect_b32   s40, 29696, 0
    v_add_nc_u32_e32 v93, s40, v2
    s_cmp_gt_u32    s31, 30
    s_cselect_b32   s40, 30720, 0
    v_add_nc_u32_e32 v94, s40, v2
    s_cmp_gt_u32    s31, 31
    s_cselect_b32   s40, 31744, 0
    v_add_nc_u32_e32 v95, s40, v2
    global_load_b128 v[24:27], v88, s[8:9]
    global_load_b128 v[28:31], v88, s[8:9] offset:512
    global_load_b128 v[32:35], v89, s[8:9]
    global_load_b128 v[36:39], v89, s[8:9] offset:512
    global_load_b128 v[40:43], v90, s[8:9]
    global_load_b128 v[44:47], v90, s[8:9] offset:512
    global_load_b128 v[48:51], v91, s[8:9]
    global_load_b128 v[52:55], v91, s[8:9] offset:512
    global_load_b128 v[56:59], v92, s[8:9]
    global_load_b128 v[60:63], v92, s[8:9] offset:512
    global_load_b128 v[64:67], v93, s[8:9]
    global_load_b128 v[68:71], v93, s[8:9] offset:512
    global_load_b128 v[72:75], v94, s[8:9]
    global_load_b128 v[76:79], v94, s[8:9] offset:512
    global_load_b128 v[80:83], v95, s[8:9]
    global_load_b128 v[84:87], v95, s[8:9] offset:512
    v_readlane_b32  s40, v4, 24
    v_readlane_b32  s41, v4, 25
    v_readlane_b32  s42, v4, 26
    v_readlane_b32  s43, v4, 27
    v_readlane_b32  s44, v4, 28
    v_readlane_b32  s45, v4, 29
    v_readlane_b32  s46, v4, 30
    v_readlane_b32  s47, v4, 31
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, s40, v24
    v_fmac_f32_e32  v17, s40, v25
    v_fmac_f32_e32  v18, s40, v26
    v_fmac_f32_e32  v19, s40, v27
    v_fmac_f32_e32  v20, s40, v28
    v_fmac_f32_e32  v21, s40, v29
    v_fmac_f32_e32  v22, s40, v30
    v_fmac_f32_e32  v23, s40, v31
    v_fmac_f32_e32  v16, s41, v32
    v_fmac_f32_e32  v17, s41, v33
    v_fmac_f32_e32  v18, s41, v34
    v_fmac_f32_e32  v19, s41, v35
    v_fmac_f32_e32  v20, s41, v36
    v_fmac_f32_e32  v21, s41, v37
    v_fmac_f32_e32  v22, s41, v38
    v_fmac_f32_e32  v23, s41, v39
    v_fmac_f32_e32  v16, s42, v40
    v_fmac_f32_e32  v17, s42, v41
    v_fmac_f32_e32  v18, s42, v42
    v_fmac_f32_e32  v19, s42, v43
    v_fmac_f32_e32  v20, s42, v44
    v_fmac_f32_e32  v21, s42, v45
    v_fmac_f32_e32  v22, s42, v46
    v_fmac_f32_e32  v23, s42, v47
    v_fmac_f32_e32  v16, s43, v48
    v_fmac_f32_e32  v17, s43, v49
    v_fmac_f32_e32  v18, s43, v50
    v_fmac_f32_e32  v19, s43, v51
    v_fmac_f32_e32  v20, s43, v52
    v_fmac_f32_e32  v21, s43, v53
    v_fmac_f32_e32  v22, s43, v54
    v_fmac_f32_e32  v23, s43, v55
    v_fmac_f32_e32  v16, s44, v56
    v_fmac_f32_e32  v17, s44, v57
    v_fmac_f32_e32  v18, s44, v58
    v_fmac_f32_e32  v19, s44, v59
    v_fmac_f32_e32  v20, s44, v60
    v_fmac_f32_e32  v21, s44, v61
    v_fmac_f32_e32  v22, s44, v62
    v_fmac_f32_e32  v23, s44, v63
    v_fmac_f32_e32  v16, s45, v64
    v_fmac_f32_e32  v17, s45, v65
    v_fmac_f32_e32  v18, s45, v66
    v_fmac_f32_e32  v19, s45, v67
    v_fmac_f32_e32  v20, s45, v68
    v_fmac_f32_e32  v21, s45, v69
    v_fmac_f32_e32  v22, s45, v70
    v_fmac_f32_e32  v23, s45, v71
    v_fmac_f32_e32  v16, s46, v72
    v_fmac_f32_e32  v17, s46, v73
    v_fmac_f32_e32  v18, s46, v74
    v_fmac_f32_e32  v19, s46, v75
    v_fmac_f32_e32  v20, s46, v76
    v_fmac_f32_e32  v21, s46, v77
    v_fmac_f32_e32  v22, s46, v78
    v_fmac_f32_e32  v23, s46, v79
    v_fmac_f32_e32  v16, s47, v80
    v_fmac_f32_e32  v17, s47, v81
    v_fmac_f32_e32  v18, s47, v82
    v_fmac_f32_e32  v19, s47, v83
    v_fmac_f32_e32  v20, s47, v84
    v_fmac_f32_e32  v21, s47, v85
    v_fmac_f32_e32  v22, s47, v86
    v_fmac_f32_e32  v23, s47, v87
    s_cmp_ge_u32    s31, 33
    s_cbranch_scc0  .Lfinal                     // batch 4: chunks 32..39
    s_cmp_gt_u32    s31, 32
    s_cselect_b32   s40, 32768, 0
    v_add_nc_u32_e32 v88, s40, v2
    s_cmp_gt_u32    s31, 33
    s_cselect_b32   s40, 33792, 0
    v_add_nc_u32_e32 v89, s40, v2
    s_cmp_gt_u32    s31, 34
    s_cselect_b32   s40, 34816, 0
    v_add_nc_u32_e32 v90, s40, v2
    s_cmp_gt_u32    s31, 35
    s_cselect_b32   s40, 35840, 0
    v_add_nc_u32_e32 v91, s40, v2
    s_cmp_gt_u32    s31, 36
    s_cselect_b32   s40, 36864, 0
    v_add_nc_u32_e32 v92, s40, v2
    s_cmp_gt_u32    s31, 37
    s_cselect_b32   s40, 37888, 0
    v_add_nc_u32_e32 v93, s40, v2
    s_cmp_gt_u32    s31, 38
    s_cselect_b32   s40, 38912, 0
    v_add_nc_u32_e32 v94, s40, v2
    s_cmp_gt_u32    s31, 39
    s_cselect_b32   s40, 39936, 0
    v_add_nc_u32_e32 v95, s40, v2
    global_load_b128 v[24:27], v88, s[8:9]
    global_load_b128 v[28:31], v88, s[8:9] offset:512
    global_load_b128 v[32:35], v89, s[8:9]
    global_load_b128 v[36:39], v89, s[8:9] offset:512
    global_load_b128 v[40:43], v90, s[8:9]
    global_load_b128 v[44:47], v90, s[8:9] offset:512
    global_load_b128 v[48:51], v91, s[8:9]
    global_load_b128 v[52:55], v91, s[8:9] offset:512
    global_load_b128 v[56:59], v92, s[8:9]
    global_load_b128 v[60:63], v92, s[8:9] offset:512
    global_load_b128 v[64:67], v93, s[8:9]
    global_load_b128 v[68:71], v93, s[8:9] offset:512
    global_load_b128 v[72:75], v94, s[8:9]
    global_load_b128 v[76:79], v94, s[8:9] offset:512
    global_load_b128 v[80:83], v95, s[8:9]
    global_load_b128 v[84:87], v95, s[8:9] offset:512
    v_readlane_b32  s40, v6, 0
    v_readlane_b32  s41, v6, 1
    v_readlane_b32  s42, v6, 2
    v_readlane_b32  s43, v6, 3
    v_readlane_b32  s44, v6, 4
    v_readlane_b32  s45, v6, 5
    v_readlane_b32  s46, v6, 6
    v_readlane_b32  s47, v6, 7
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, s40, v24
    v_fmac_f32_e32  v17, s40, v25
    v_fmac_f32_e32  v18, s40, v26
    v_fmac_f32_e32  v19, s40, v27
    v_fmac_f32_e32  v20, s40, v28
    v_fmac_f32_e32  v21, s40, v29
    v_fmac_f32_e32  v22, s40, v30
    v_fmac_f32_e32  v23, s40, v31
    v_fmac_f32_e32  v16, s41, v32
    v_fmac_f32_e32  v17, s41, v33
    v_fmac_f32_e32  v18, s41, v34
    v_fmac_f32_e32  v19, s41, v35
    v_fmac_f32_e32  v20, s41, v36
    v_fmac_f32_e32  v21, s41, v37
    v_fmac_f32_e32  v22, s41, v38
    v_fmac_f32_e32  v23, s41, v39
    v_fmac_f32_e32  v16, s42, v40
    v_fmac_f32_e32  v17, s42, v41
    v_fmac_f32_e32  v18, s42, v42
    v_fmac_f32_e32  v19, s42, v43
    v_fmac_f32_e32  v20, s42, v44
    v_fmac_f32_e32  v21, s42, v45
    v_fmac_f32_e32  v22, s42, v46
    v_fmac_f32_e32  v23, s42, v47
    v_fmac_f32_e32  v16, s43, v48
    v_fmac_f32_e32  v17, s43, v49
    v_fmac_f32_e32  v18, s43, v50
    v_fmac_f32_e32  v19, s43, v51
    v_fmac_f32_e32  v20, s43, v52
    v_fmac_f32_e32  v21, s43, v53
    v_fmac_f32_e32  v22, s43, v54
    v_fmac_f32_e32  v23, s43, v55
    v_fmac_f32_e32  v16, s44, v56
    v_fmac_f32_e32  v17, s44, v57
    v_fmac_f32_e32  v18, s44, v58
    v_fmac_f32_e32  v19, s44, v59
    v_fmac_f32_e32  v20, s44, v60
    v_fmac_f32_e32  v21, s44, v61
    v_fmac_f32_e32  v22, s44, v62
    v_fmac_f32_e32  v23, s44, v63
    v_fmac_f32_e32  v16, s45, v64
    v_fmac_f32_e32  v17, s45, v65
    v_fmac_f32_e32  v18, s45, v66
    v_fmac_f32_e32  v19, s45, v67
    v_fmac_f32_e32  v20, s45, v68
    v_fmac_f32_e32  v21, s45, v69
    v_fmac_f32_e32  v22, s45, v70
    v_fmac_f32_e32  v23, s45, v71
    v_fmac_f32_e32  v16, s46, v72
    v_fmac_f32_e32  v17, s46, v73
    v_fmac_f32_e32  v18, s46, v74
    v_fmac_f32_e32  v19, s46, v75
    v_fmac_f32_e32  v20, s46, v76
    v_fmac_f32_e32  v21, s46, v77
    v_fmac_f32_e32  v22, s46, v78
    v_fmac_f32_e32  v23, s46, v79
    v_fmac_f32_e32  v16, s47, v80
    v_fmac_f32_e32  v17, s47, v81
    v_fmac_f32_e32  v18, s47, v82
    v_fmac_f32_e32  v19, s47, v83
    v_fmac_f32_e32  v20, s47, v84
    v_fmac_f32_e32  v21, s47, v85
    v_fmac_f32_e32  v22, s47, v86
    v_fmac_f32_e32  v23, s47, v87
.Lfinal:
    v_rcp_f32_e32   v5, v5                      // 1 / L
    v_mul_f32_e32   v16, v16, v5
    v_mul_f32_e32   v17, v17, v5
    v_mul_f32_e32   v18, v18, v5
    v_mul_f32_e32   v19, v19, v5
    v_mul_f32_e32   v20, v20, v5
    v_mul_f32_e32   v21, v21, v5
    v_mul_f32_e32   v22, v22, v5
    v_mul_f32_e32   v23, v23, v5
    v_mul_f32_e32   v8, 0xbfb8aa3b, v8
    v_exp_f32_e32   v8, v8
    v_add_f32_e32   v8, 1.0, v8
    v_rcp_f32_e32   v8, v8
    v_mul_f32_e32   v16, v16, v8
    v_mul_f32_e32   v9, 0xbfb8aa3b, v9
    v_exp_f32_e32   v9, v9
    v_add_f32_e32   v9, 1.0, v9
    v_rcp_f32_e32   v9, v9
    v_mul_f32_e32   v17, v17, v9
    v_mul_f32_e32   v10, 0xbfb8aa3b, v10
    v_exp_f32_e32   v10, v10
    v_add_f32_e32   v10, 1.0, v10
    v_rcp_f32_e32   v10, v10
    v_mul_f32_e32   v18, v18, v10
    v_mul_f32_e32   v11, 0xbfb8aa3b, v11
    v_exp_f32_e32   v11, v11
    v_add_f32_e32   v11, 1.0, v11
    v_rcp_f32_e32   v11, v11
    v_mul_f32_e32   v19, v19, v11
    v_mul_f32_e32   v12, 0xbfb8aa3b, v12
    v_exp_f32_e32   v12, v12
    v_add_f32_e32   v12, 1.0, v12
    v_rcp_f32_e32   v12, v12
    v_mul_f32_e32   v20, v20, v12
    v_mul_f32_e32   v13, 0xbfb8aa3b, v13
    v_exp_f32_e32   v13, v13
    v_add_f32_e32   v13, 1.0, v13
    v_rcp_f32_e32   v13, v13
    v_mul_f32_e32   v21, v21, v13
    v_mul_f32_e32   v14, 0xbfb8aa3b, v14
    v_exp_f32_e32   v14, v14
    v_add_f32_e32   v14, 1.0, v14
    v_rcp_f32_e32   v14, v14
    v_mul_f32_e32   v22, v22, v14
    v_mul_f32_e32   v15, 0xbfb8aa3b, v15
    v_exp_f32_e32   v15, v15
    v_add_f32_e32   v15, 1.0, v15
    v_rcp_f32_e32   v15, v15
    v_mul_f32_e32   v23, v23, v15
    global_store_b128 v2, v[16:19], s[4:5]
    global_store_b128 v2, v[20:23], s[4:5] offset:512
.Lexit:
    s_endpgm
.Lk_qsa_combine_end:
.size k_qsa_combine, .Lk_qsa_combine_end-k_qsa_combine

.rodata
.p2align 6
.amdhsa_kernel k_qsa_combine
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 40
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 56
.end_amdhsa_kernel
