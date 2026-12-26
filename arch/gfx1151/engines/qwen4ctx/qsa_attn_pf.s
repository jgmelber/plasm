// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_attn_pf.s - Non-split-K KV-head-major QSA prefill attention (gfx1151/gfx1201, wave32).
// Contract: arch/gfx1201/engines/qwen4/qwen4_ctx.inc (KA_APF_*, ACT_QSA_SEL[512], PFA_ATTN_OUT).
//
// Why this replaces split-K k_qsa_attn + k_qsa_combine during chunked prefill (PF_C=512):
//   - Prefill already has nrows*2 = 1,024 workgroups (16 WGs/CU on R9700) without split-K.
//   - Eliminates 2.77 GB/chunk of part_o writes + 2.77 GB/chunk of part_o reads + k_qsa_combine!
//   - KV-head-major dispatch (wg = g * nrows + row): all 512 rows of KV head g=0 execute together
//     (33.55 MB working set at 16K -> 100% resident in R9700's 64 MB Infinity Cache), then g=1!
//   - Fuses final /l * sigmoid(gate) directly into PFA_ATTN_OUT with identical F32 online softmax.
//
// Kernarg (64 B):
//   +0x00 u64 out f32[rows][16][256]      +0x08 u64 Q f32[rows][16][256]
//   +0x10 u64 K_cache f32[pos][2][256]    +0x18 u64 V_cache f32[pos][2][256]
//   +0x20 u64 gate f32[rows][16][256]     +0x28 u64 sel u32[rows][1024] (stride 4096 B)
//   +0x30 u32 pos0                        +0x34 u32 nrows
//   +0x38 f32 scale                       +0x3C u32 pad
// Launch: block_x = 256 (8 waves = 8 Q heads per KV head), grid_x = nrows * 2 * 256, lds 0.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_qsa_attn_pf
.p2align 8
.type k_qsa_attn_pf,@function
k_qsa_attn_pf:
    s_load_b512     s[4:19], s[0:1], 0x0        // s[4:5] out, s[6:7] Q, s[8:9] K, s[10:11] V,
                                                // s[12:13] gate, s[14:15] sel, s16 pos0, s17 nrows, s18 scale
    v_lshrrev_b32   v1, 5, v0
    v_and_b32       v0, 31, v0                  // lane
    v_readfirstlane_b32 s20, v1                 // w (wave 0..7 in workgroup)
    v_lshlrev_b32   v2, 4, v0                   // lane * 16
    s_waitcnt       lgkmcnt(0)

    // KV-head-major: g = (wg >= nrows), row = wg - g * nrows
    s_cmp_ge_u32    s2, s17
    s_cselect_b32   s23, 1, 0                   // g (0 or 1)
    s_cselect_b32   s24, s17, 0
    s_sub_u32       s21, s2, s24                // row (0..nrows-1)
    s_cmp_ge_u32    s21, s17
    s_cbranch_scc1  .Lexit

    s_add_u32       s25, s16, s21               // r = pos0 + row
    s_add_u32       s26, s25, 1                 // r + 1
    s_lshr_b32      s27, s26, 2                 // nv = (r + 1) >> 2
    s_and_b32       s28, s26, 3                 // tail = (r + 1) & 3
    s_cmp_gt_u32    s27, 512
    s_cbranch_scc1  .Lsparse
    s_mov_b32       s30, s26                    // dense: n_cells = r + 1 (1..2051)
    s_mov_b32       s36, 0                      // mode 0 = dense
    s_branch        .Lsetup
.Lsparse:
    s_add_u32       s30, s28, 2048              // sparse: n_cells = 2048 + tail
    s_mov_b32       s36, 1                      // mode 1 = sparse
    // sel_ptr = sel + row * 4096 + 16 (points to sel[row][4], 512 block ids)
    s_lshl_b32      s35, s21, 12
    s_add_u32       s35, s35, 16
    s_add_u32       s14, s14, s35
    s_addc_u32      s15, s15, 0
.Lsetup:
    // h = g*8 + w; rh = row*16 + h; byte offset = rh * 1024
    s_lshl_b32      s32, s23, 3
    s_add_u32       s32, s32, s20               // h
    s_lshl_b32      s33, s21, 4
    s_add_u32       s33, s33, s32               // rh
    s_lshl_b32      s34, s33, 10                // rh * 1024 (< 2^23 for rows <= 512)
    s_add_u32       s4, s4, s34                 // out_ptr
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s34                 // Q_ptr
    s_addc_u32      s7, s7, 0
    s_add_u32       s12, s12, s34               // gate_ptr
    s_addc_u32      s13, s13, 0

    // Load Q[row, h] ONCE into v[8:15]
    global_load_b128 v[8:11], v2, s[6:7]
    global_load_b128 v[12:15], v2, s[6:7] offset:512

.ifdef QSA_KV_F16
    v_lshlrev_b32   v4, 3, v0                   // lane * 8 (F16 K, V)
    // kv head g: F16 K_cache/V_cache += g * 512
    s_lshl_b32      s34, s23, 9
.else
    // kv head g: F32 K_cache/V_cache += g * 1024
    s_lshl_b32      s34, s23, 10
.endif
    s_add_u32       s8, s8, s34
    s_addc_u32      s9, s9, 0
    s_add_u32       s10, s10, s34
    s_addc_u32      s11, s11, 0

    // scale * log2(e) in v7
    v_mov_b32       v7, s18
    v_mul_f32_e32   v7, 0x3fb8aa3b, v7
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_mov_b32       v1, 0xf1000000              // m = -2^99 (log2 domain)
    v_mov_b32       v3, 0                       // l = 0.0f
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    s_mov_b32       s40, 0                      // i = 0 .. n_cells-1 (step 4)

.Lgroup:
    s_cmp_eq_u32    s36, 1
    s_cbranch_scc0  .Lcb_dense
    s_cmp_ge_u32    s40, 2048
    s_cbranch_scc1  .Lcb_tail
    // Every 64 cells (16 blocks), load the next 16 block IDs into s[64:79]
    s_and_b32       s41, s40, 63
    s_cmp_eq_u32    s41, 0
    s_cbranch_scc0  .Lhave_blks
    s_load_b512     s[64:79], s[14:15], 0x0
    s_add_u32       s14, s14, 64
    s_addc_u32      s15, s15, 0
    s_waitcnt       lgkmcnt(0)
.Lhave_blks:
    s_lshr_b32      s41, s40, 2
    s_and_b32       s41, s41, 15
    s_mov_b32       m0, s41
    s_nop           0
    s_movrels_b32   s41, s64                    // block id = s[64 + (i/4)%16]
    s_lshl_b32      s41, s41, 2                 // cell0 = 4 * blk
    s_branch        .Lcb_done
.Lcb_tail:
    s_lshl_b32      s41, s27, 2                 // cell0 = 4 * nv
    s_branch        .Lcb_done
.Lcb_dense:
    s_mov_b32       s41, s40                    // cell0 = i
.Lcb_done:
.ifdef QSA_KV_F16
    // 64-bit byte offset of cell0 (F16): cell0 * 1024
    s_lshl_b32      s42, s41, 10
    s_lshr_b32      s43, s41, 22
    s_add_u32       s48, s8, s42
    s_addc_u32      s49, s9, s43
    s_add_u32       s56, s10, s42
    s_addc_u32      s57, s11, s43

    s_add_u32       s44, s40, 1
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 1024, 0
    s_add_u32       s50, s48, s45
    s_addc_u32      s51, s49, 0
    s_add_u32       s58, s56, s45
    s_addc_u32      s59, s57, 0

    s_add_u32       s44, s40, 2
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 2048, 0
    s_add_u32       s52, s48, s45
    s_addc_u32      s53, s49, 0
    s_add_u32       s60, s56, s45
    s_addc_u32      s61, s57, 0

    s_add_u32       s44, s40, 3
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 3072, 0
    s_add_u32       s54, s48, s45
    s_addc_u32      s55, s49, 0
    s_add_u32       s62, s56, s45
    s_addc_u32      s63, s57, 0

    // Load 4 cells of F16 K -> v[24:39] and 4 cells of F16 V -> v[40:55]
    global_load_b64 v[24:25], v4, s[48:49]
    global_load_b64 v[26:27], v4, s[48:49] offset:256
    global_load_b64 v[28:29], v4, s[50:51]
    global_load_b64 v[30:31], v4, s[50:51] offset:256
    global_load_b64 v[32:33], v4, s[52:53]
    global_load_b64 v[34:35], v4, s[52:53] offset:256
    global_load_b64 v[36:37], v4, s[54:55]
    global_load_b64 v[38:39], v4, s[54:55] offset:256
    global_load_b64 v[40:41], v4, s[56:57]
    global_load_b64 v[42:43], v4, s[56:57] offset:256
    global_load_b64 v[44:45], v4, s[58:59]
    global_load_b64 v[46:47], v4, s[58:59] offset:256
    global_load_b64 v[48:49], v4, s[60:61]
    global_load_b64 v[50:51], v4, s[60:61] offset:256
    global_load_b64 v[52:53], v4, s[62:63]
    global_load_b64 v[54:55], v4, s[62:63] offset:256
    s_waitcnt       vmcnt(8)                    // K (and initial Q) ready; V still in flight

    // F32 Q . F16 K -> F32 via native v_fma_mix_f32
    .irp c, 0,1,2,3
      v_fma_mix_f32   v[56+\c], v8,  v[24+4*\c], 0          op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v9,  v[24+4*\c], v[56+\c]   op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v10, v[25+4*\c], v[56+\c]   op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v11, v[25+4*\c], v[56+\c]   op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v12, v[26+4*\c], v[56+\c]   op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v13, v[26+4*\c], v[56+\c]   op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v14, v[27+4*\c], v[56+\c]   op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v[56+\c], v15, v[27+4*\c], v[56+\c]   op_sel:[0,1,0] op_sel_hi:[0,1,0]
    .endr

    .irp c, 0,1,2,3
      v_add_f32_dpp   v[56+\c], v[56+\c], v[56+\c] quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[56+\c], v[56+\c], v[56+\c] quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[56+\c], v[56+\c], v[56+\c] row_xmask:4 row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[56+\c], v[56+\c], v[56+\c] row_xmask:8 row_mask:0xf bank_mask:0xf
      v_permlanex16_b32 v[60+\c], v[56+\c], s38, s39
      v_add_f32_e32   v[56+\c], v[56+\c], v[60+\c]
    .endr

    v_mul_f32_e32   v56, v56, v7
    v_mul_f32_e32   v57, v57, v7
    v_mul_f32_e32   v58, v58, v7
    v_mul_f32_e32   v59, v59, v7

    s_sub_u32       s44, s30, s40               // entries left
    s_cmp_ge_u32    s44, 4
    s_cbranch_scc1  .Lallvalid_f16
    v_mov_b32       v59, 0xff800000
    s_cmp_le_u32    s44, 2
    s_cbranch_scc0  .Lallvalid_f16
    v_mov_b32       v58, 0xff800000
    s_cmp_le_u32    s44, 1
    s_cbranch_scc0  .Lallvalid_f16
    v_mov_b32       v57, 0xff800000
.Lallvalid_f16:
    v_max3_f32      v5, v1, v56, v57
    v_max3_f32      v5, v5, v58, v59            // m_new
    v_sub_f32_e32   v6, v1, v5
    v_exp_f32_e32   v6, v6                      // alpha = exp2(m - m_new)
    v_sub_f32_e32   v56, v56, v5
    v_exp_f32_e32   v56, v56
    v_sub_f32_e32   v57, v57, v5
    v_exp_f32_e32   v57, v57
    v_sub_f32_e32   v58, v58, v5
    v_exp_f32_e32   v58, v58
    v_sub_f32_e32   v59, v59, v5
    v_exp_f32_e32   v59, v59
    v_mul_f32_e32   v3, v3, v6
    v_add_f32_e32   v3, v3, v56
    v_add_f32_e32   v3, v3, v57
    v_add_f32_e32   v3, v3, v58
    v_add_f32_e32   v3, v3, v59
    v_mov_b32       v1, v5
    v_mul_f32_e32   v16, v16, v6
    v_mul_f32_e32   v17, v17, v6
    v_mul_f32_e32   v18, v18, v6
    v_mul_f32_e32   v19, v19, v6
    v_mul_f32_e32   v20, v20, v6
    v_mul_f32_e32   v21, v21, v6
    v_mul_f32_e32   v22, v22, v6
    v_mul_f32_e32   v23, v23, v6
    s_waitcnt       vmcnt(0)
    // O += F32 p * F16 V via native v_fma_mix_f32
    .irp c, 0,1,2,3
      v_fma_mix_f32   v16, v[56+\c], v[40+4*\c], v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v17, v[56+\c], v[40+4*\c], v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v18, v[56+\c], v[41+4*\c], v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v19, v[56+\c], v[41+4*\c], v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v20, v[56+\c], v[42+4*\c], v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v21, v[56+\c], v[42+4*\c], v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v22, v[56+\c], v[43+4*\c], v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
      v_fma_mix_f32   v23, v[56+\c], v[43+4*\c], v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
    .endr
.else
    // 64-bit byte offset of cell0: cell0 * 2048
    s_lshl_b32      s42, s41, 11
    s_lshr_b32      s43, s41, 21
    s_add_u32       s48, s8, s42
    s_addc_u32      s49, s9, s43
    s_add_u32       s56, s10, s42
    s_addc_u32      s57, s11, s43

    s_add_u32       s44, s40, 1
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 2048, 0
    s_add_u32       s50, s48, s45
    s_addc_u32      s51, s49, 0
    s_add_u32       s58, s56, s45
    s_addc_u32      s59, s57, 0

    s_add_u32       s44, s40, 2
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 4096, 0
    s_add_u32       s52, s48, s45
    s_addc_u32      s53, s49, 0
    s_add_u32       s60, s56, s45
    s_addc_u32      s61, s57, 0

    s_add_u32       s44, s40, 3
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 6144, 0
    s_add_u32       s54, s48, s45
    s_addc_u32      s55, s49, 0
    s_add_u32       s62, s56, s45
    s_addc_u32      s63, s57, 0

    global_load_b128 v[24:27], v2, s[48:49]
    global_load_b128 v[28:31], v2, s[48:49] offset:512
    global_load_b128 v[32:35], v2, s[50:51]
    global_load_b128 v[36:39], v2, s[50:51] offset:512
    global_load_b128 v[40:43], v2, s[52:53]
    global_load_b128 v[44:47], v2, s[52:53] offset:512
    global_load_b128 v[48:51], v2, s[54:55]
    global_load_b128 v[52:55], v2, s[54:55] offset:512
    global_load_b128 v[56:59], v2, s[56:57]
    global_load_b128 v[60:63], v2, s[56:57] offset:512
    global_load_b128 v[64:67], v2, s[58:59]
    global_load_b128 v[68:71], v2, s[58:59] offset:512
    global_load_b128 v[72:75], v2, s[60:61]
    global_load_b128 v[76:79], v2, s[60:61] offset:512
    global_load_b128 v[80:83], v2, s[62:63]
    global_load_b128 v[84:87], v2, s[62:63] offset:512
    s_waitcnt       vmcnt(8)                    // K (and initial Q) ready; V still in flight

    v_mul_f32_e32   v88, v8, v24
    v_fmac_f32_e32  v88, v9, v25
    v_fmac_f32_e32  v88, v10, v26
    v_fmac_f32_e32  v88, v11, v27
    v_fmac_f32_e32  v88, v12, v28
    v_fmac_f32_e32  v88, v13, v29
    v_fmac_f32_e32  v88, v14, v30
    v_fmac_f32_e32  v88, v15, v31
    v_mul_f32_e32   v89, v8, v32
    v_fmac_f32_e32  v89, v9, v33
    v_fmac_f32_e32  v89, v10, v34
    v_fmac_f32_e32  v89, v11, v35
    v_fmac_f32_e32  v89, v12, v36
    v_fmac_f32_e32  v89, v13, v37
    v_fmac_f32_e32  v89, v14, v38
    v_fmac_f32_e32  v89, v15, v39
    v_mul_f32_e32   v90, v8, v40
    v_fmac_f32_e32  v90, v9, v41
    v_fmac_f32_e32  v90, v10, v42
    v_fmac_f32_e32  v90, v11, v43
    v_fmac_f32_e32  v90, v12, v44
    v_fmac_f32_e32  v90, v13, v45
    v_fmac_f32_e32  v90, v14, v46
    v_fmac_f32_e32  v90, v15, v47
    v_mul_f32_e32   v91, v8, v48
    v_fmac_f32_e32  v91, v9, v49
    v_fmac_f32_e32  v91, v10, v50
    v_fmac_f32_e32  v91, v11, v51
    v_fmac_f32_e32  v91, v12, v52
    v_fmac_f32_e32  v91, v13, v53
    v_fmac_f32_e32  v91, v14, v54
    v_fmac_f32_e32  v91, v15, v55

    v_add_f32_dpp   v88, v88, v88 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v88, v88, v88 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v88, v88, v88 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v88, v88, v88 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v92, v88, s38, s39
    v_add_f32_e32   v88, v88, v92
    v_add_f32_dpp   v89, v89, v89 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v89, v89, v89 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v89, v89, v89 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v89, v89, v89 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v93, v89, s38, s39
    v_add_f32_e32   v89, v89, v93
    v_add_f32_dpp   v90, v90, v90 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v90, v90, v90 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v90, v90, v90 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v90, v90, v90 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v94, v90, s38, s39
    v_add_f32_e32   v90, v90, v94
    v_add_f32_dpp   v91, v91, v91 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v91, v91, v91 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v91, v91, v91 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v91, v91, v91 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v95, v91, s38, s39
    v_add_f32_e32   v91, v91, v95

    v_mul_f32_e32   v88, v88, v7
    v_mul_f32_e32   v89, v89, v7
    v_mul_f32_e32   v90, v90, v7
    v_mul_f32_e32   v91, v91, v7

    s_sub_u32       s44, s30, s40               // entries left
    s_cmp_ge_u32    s44, 4
    s_cbranch_scc1  .Lallvalid
    v_mov_b32       v91, 0xff800000
    s_cmp_le_u32    s44, 2
    s_cbranch_scc0  .Lallvalid
    v_mov_b32       v90, 0xff800000
    s_cmp_le_u32    s44, 1
    s_cbranch_scc0  .Lallvalid
    v_mov_b32       v89, 0xff800000
.Lallvalid:
    v_max3_f32      v5, v1, v88, v89
    v_max3_f32      v5, v5, v90, v91            // m_new
    v_sub_f32_e32   v6, v1, v5
    v_exp_f32_e32   v6, v6                      // alpha = exp2(m - m_new)
    v_sub_f32_e32   v88, v88, v5
    v_exp_f32_e32   v88, v88
    v_sub_f32_e32   v89, v89, v5
    v_exp_f32_e32   v89, v89
    v_sub_f32_e32   v90, v90, v5
    v_exp_f32_e32   v90, v90
    v_sub_f32_e32   v91, v91, v5
    v_exp_f32_e32   v91, v91
    v_mul_f32_e32   v3, v3, v6
    v_add_f32_e32   v3, v3, v88
    v_add_f32_e32   v3, v3, v89
    v_add_f32_e32   v3, v3, v90
    v_add_f32_e32   v3, v3, v91
    v_mov_b32       v1, v5
    v_mul_f32_e32   v16, v16, v6
    v_mul_f32_e32   v17, v17, v6
    v_mul_f32_e32   v18, v18, v6
    v_mul_f32_e32   v19, v19, v6
    v_mul_f32_e32   v20, v20, v6
    v_mul_f32_e32   v21, v21, v6
    v_mul_f32_e32   v22, v22, v6
    v_mul_f32_e32   v23, v23, v6
    s_waitcnt       vmcnt(0)
    v_fmac_f32_e32  v16, v88, v56
    v_fmac_f32_e32  v17, v88, v57
    v_fmac_f32_e32  v18, v88, v58
    v_fmac_f32_e32  v19, v88, v59
    v_fmac_f32_e32  v20, v88, v60
    v_fmac_f32_e32  v21, v88, v61
    v_fmac_f32_e32  v22, v88, v62
    v_fmac_f32_e32  v23, v88, v63
    v_fmac_f32_e32  v16, v89, v64
    v_fmac_f32_e32  v17, v89, v65
    v_fmac_f32_e32  v18, v89, v66
    v_fmac_f32_e32  v19, v89, v67
    v_fmac_f32_e32  v20, v89, v68
    v_fmac_f32_e32  v21, v89, v69
    v_fmac_f32_e32  v22, v89, v70
    v_fmac_f32_e32  v23, v89, v71
    v_fmac_f32_e32  v16, v90, v72
    v_fmac_f32_e32  v17, v90, v73
    v_fmac_f32_e32  v18, v90, v74
    v_fmac_f32_e32  v19, v90, v75
    v_fmac_f32_e32  v20, v90, v76
    v_fmac_f32_e32  v21, v90, v77
    v_fmac_f32_e32  v22, v90, v78
    v_fmac_f32_e32  v23, v90, v79
    v_fmac_f32_e32  v16, v91, v80
    v_fmac_f32_e32  v17, v91, v81
    v_fmac_f32_e32  v18, v91, v82
    v_fmac_f32_e32  v19, v91, v83
    v_fmac_f32_e32  v20, v91, v84
    v_fmac_f32_e32  v21, v91, v85
    v_fmac_f32_e32  v22, v91, v86
    v_fmac_f32_e32  v23, v91, v87
.endif

    s_add_u32       s40, s40, 4
    s_cmp_lt_u32    s40, s30
    s_cbranch_scc1  .Lgroup

    // Fused epilogue: O = (O / l) * sigmoid(gate) -> out[row, h] directly!
    global_load_b128 v[8:11], v2, s[12:13]
    global_load_b128 v[12:15], v2, s[12:13] offset:512
    v_rcp_f32_e32   v3, v3
    v_mul_f32_e32   v16, v16, v3
    v_mul_f32_e32   v17, v17, v3
    v_mul_f32_e32   v18, v18, v3
    v_mul_f32_e32   v19, v19, v3
    v_mul_f32_e32   v20, v20, v3
    v_mul_f32_e32   v21, v21, v3
    v_mul_f32_e32   v22, v22, v3
    v_mul_f32_e32   v23, v23, v3
    s_waitcnt       vmcnt(0)

    .irp k, 0,1,2,3,4,5,6,7
      v_mul_f32_e32   v[8+\k], 0xbfb8aa3b, v[8+\k]
      v_exp_f32_e32   v[8+\k], v[8+\k]
      v_add_f32_e32   v[8+\k], 1.0, v[8+\k]
      v_rcp_f32_e32   v[8+\k], v[8+\k]
      v_mul_f32_e32   v[16+\k], v[16+\k], v[8+\k]
    .endr

    global_store_b128 v2, v[16:19], s[4:5]
    global_store_b128 v2, v[20:23], s[4:5] offset:512
.Lexit:
    s_endpgm
.Lk_qsa_attn_pf_end:
.size k_qsa_attn_pf, .Lk_qsa_attn_pf_end-k_qsa_attn_pf

.rodata
.p2align 6
.ifdef QSA_KV_F16
.amdhsa_kernel k_qsa_attn_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 80
.end_amdhsa_kernel
.else
.amdhsa_kernel k_qsa_attn_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 80
.end_amdhsa_kernel
.endif
