// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_attn.s - QSA gathered GQA decode, split-K partials (gfx1151, wave32).
// Contract: arch/gfx1201/engines/qwen4/qwen4_ctx.inc (KA_AT_*, the cell rule, ACT_QSA_PART_*).
//
// Workgroup = 256 threads = 8 waves = the 8 q heads h = g*8 + w that share kv head g.
// wg = (chunk*2 + g)*nrows + row (the rows of one chunk are adjacent workgroups: they read mostly the same
// blocks, so the K/V lines are reused in L2 instead of refetched); a chunk is 64 consecutive entries of the row's
// kept-cell list:
//   r = pos0 + row, nv = (r+1) >> 2
//   dense  (nv <= 512): n_cells = r+1, cell(i) = i
//   sparse (nv  > 512): n_cells = 2048 + ((r+1)&3); cell(i) = 4*sel[4 + (i>>2)] + (i&3) for i < 2048,
//                       then the tail 4*nv + (i-2048)
// Chunks at or past ceil(n_cells/64) and rows >= nrows exit at once (no write).
// Every group of 4 list entries is 4 consecutive cells (one block, or 4 dense cells, or the tail), so a wave
// issues 8 K and 8 V b128 loads per group (16 x 512 B in flight) and the block id comes from SGPRs
// (s_load_b512 of the chunk's 16 block ids, s_movrels by group).
// Per wave: Q[256] in v8..v15 (lane owns dims 4l..4l+3 and 128+4l..), O[256] in v16..v23, m (log2 domain)
// in v1, l in v3. Score t = (q.k) * scale * log2(e); online softmax with v_exp_f32 (exp2).
// Output: part_ml[row][h][chunk] = {m, l}, part_o[row][h][chunk][256] = unnormalized O.
//
// Kernarg (64 B): +0x00 Q f32[rows][16][256], +0x08 K_cache f32[pos][2][256], +0x10 V_cache,
//   +0x18 sel u32[rows][1024], +0x20 part_o, +0x28 part_ml, +0x30 u32 pos0, +0x34 u32 nrows, +0x38 f32 scale
// Launch: block_x = 256, grid_x = nrows*2*33*256, lds 0.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_qsa_attn
.p2align 8
.type k_qsa_attn,@function
k_qsa_attn:
    s_load_b512     s[4:19], s[0:1], 0x0        // s[4:5] Q, s[6:7] K, s[8:9] V, s[10:11] sel, s[12:13] part_o,
                                                // s[14:15] part_ml, s16 pos0, s17 nrows, s18 scale
    v_lshrrev_b32   v1, 5, v0
    v_and_b32       v0, 31, v0                  // lane
    v_readfirstlane_b32 s20, v1                 // w (wave in workgroup)
    v_lshlrev_b32   v2, 4, v0                   // lane*16
    // chunk-major order: wg = (chunk*2 + g)*nrows + row (the nrows rows of one chunk are adjacent workgroups)
    s_waitcnt       lgkmcnt(0)
    v_cvt_f32_u32   v4, s2
    v_add_f32       v4, 0.5, v4
    v_cvt_f32_u32   v5, s17
    v_rcp_f32       v5, v5
    s_waitcnt_depctr depctr_va_vdst(0)
    v_mul_f32       v4, v4, v5
    v_cvt_u32_f32   v4, v4                      // q = wg / nrows (exact for nrows <= 64 = QSA_B_MAX, wg < nrows*66)
    v_readfirstlane_b32 s24, v4
    s_mul_i32       s21, s24, s17
    s_sub_u32       s21, s2, s21                // row
    s_and_b32       s23, s24, 1                 // g
    s_lshr_b32      s22, s24, 1                 // chunk
    s_cmp_ge_u32    s21, s17
    s_cbranch_scc1  .Lexit
    s_add_u32       s25, s16, s21               // r
    s_add_u32       s26, s25, 1                 // r+1
    s_lshr_b32      s27, s26, 2                 // nv
    s_and_b32       s28, s26, 3                 // tail cells
    s_lshl_b32      s31, s22, 6                 // first list entry of the chunk = chunk*64
    s_cmp_gt_u32    s27, 512
    s_cbranch_scc1  .Lsparse
    s_mov_b32       s30, s26                    // dense: n_cells = r+1
    s_mov_b32       s36, 0                      // mode 0: cell base = chunk*64 + i
    s_mov_b32       s37, s31
    s_branch        .Lncells
.Lsparse:
    s_add_u32       s30, s28, 2048              // n_cells = 2048 + tail
    s_cmp_ge_u32    s22, 32
    s_cbranch_scc1  .Ltailchunk
    s_mov_b32       s36, 1                      // mode 1: cell base = 4*blk[i>>2]
    s_lshl_b32      s35, s21, 12                // row*4096 + 16 + chunk*64
    s_add_u32       s35, s35, s31
    s_add_u32       s35, s35, 16
    s_add_u32       s10, s10, s35
    s_addc_u32      s11, s11, 0
    s_load_b512     s[64:79], s[10:11], 0x0     // the chunk's 16 block ids
    s_branch        .Lncells
.Ltailchunk:
    s_mov_b32       s36, 2                      // mode 2: cell base = 4*nv + (i - 2048), i = chunk*64 - 2048 + ...
    s_lshl_b32      s37, s27, 2
.Lncells:
    s_add_u32       s29, s30, 63
    s_lshr_b32      s29, s29, 6                 // n_chunks
    s_cmp_ge_u32    s22, s29
    s_cbranch_scc1  .Lexit
    s_sub_u32       s30, s30, s31
    s_min_u32       s30, s30, 64                // cnt: entries in this chunk
    // h = g*8 + w; Q row (row*16 + h)
    s_lshl_b32      s32, s23, 3
    s_add_u32       s32, s32, s20               // h
    s_lshl_b32      s33, s21, 4
    s_add_u32       s33, s33, s32               // rh = row*16 + h
    s_lshl_b32      s34, s33, 10
    s_add_u32       s4, s4, s34
    s_addc_u32      s5, s5, 0
    global_load_b128 v[8:11], v2, s[4:5]
    global_load_b128 v[12:15], v2, s[4:5] offset:512
.ifdef QSA_KV_F16
    v_lshlrev_b32   v4, 3, v0                   // lane*8 (F16 K, V; set after wg/nrows used v4)
    // kv head g: F16 K/V + g*512
    s_lshl_b32      s34, s23, 9
.else
    // kv head g: F32 K/V + g*1024
    s_lshl_b32      s34, s23, 10
.endif
    s_add_u32       s6, s6, s34
    s_addc_u32      s7, s7, 0
    s_add_u32       s8, s8, s34
    s_addc_u32      s9, s9, 0
    // scale * log2(e) in v7 (uniform)
    v_mov_b32       v7, s18
    v_mul_f32_e32   v7, 0x3fb8aa3b, v7
    s_mov_b32       s38, 0x76543210             // v_permlanex16 selects: lane l reads lane l of the other row
    s_mov_b32       s39, 0xfedcba98
    v_mov_b32       v1, 0xf1000000              // m = -2^99 (log2 domain)
    v_mov_b32       v3, 0                       // l
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    s_mov_b32       s40, 0                      // i: list entry within the chunk (step 4)
    s_waitcnt       lgkmcnt(0)                  // block ids (mode 1)
.Lgroup:
    s_cmp_eq_u32    s36, 1
    s_cbranch_scc0  .Lcb_lin
    s_lshr_b32      s41, s40, 2
    s_mov_b32       m0, s41
    s_nop           0
    s_movrels_b32   s41, s64                    // block id = s[64 + i/4]
    s_lshl_b32      s41, s41, 2                 // first cell of the block
    s_branch        .Lcb_done
.Lcb_lin:
    s_add_u32       s41, s37, s40
.Lcb_done:
.ifdef QSA_KV_F16
    // 64-bit byte offset of cell s41 (F16): cell * 1024
    s_lshl_b32      s42, s41, 10
    s_lshr_b32      s43, s41, 22
    s_add_u32       s48, s6, s42
    s_addc_u32      s49, s7, s43
    s_add_u32       s56, s8, s42
    s_addc_u32      s57, s9, s43
    s_add_u32       s44, s40, 1
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 1024, 0                // invalid slot: reread slot 0 (masked below)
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
    s_waitcnt       vmcnt(8)                    // K rows (and Q) are in; V still loading
    // F32 Q . F16 K -> F32 via native v_fma_mix_f32 (no F16 rounding loss on Q!)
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
    s_sub_u32       s44, s30, s40               // entries left in the chunk
    s_cmp_ge_u32    s44, 4
    s_cbranch_scc1  .Lallvalid_f16
    v_mov_b32       v59, 0xff800000             // slot 3 invalid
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
    v_exp_f32_e32   v56, v56                    // p0 (F32)
    v_sub_f32_e32   v57, v57, v5
    v_exp_f32_e32   v57, v57                    // p1 (F32)
    v_sub_f32_e32   v58, v58, v5
    v_exp_f32_e32   v58, v58                    // p2 (F32)
    v_sub_f32_e32   v59, v59, v5
    v_exp_f32_e32   v59, v59                    // p3 (F32)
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
    // O += F32 p * F16 V via native v_fma_mix_f32 (no F16 underflow on p!)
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
    // 64-bit byte offset of cell s41: cell * 2048
    s_lshl_b32      s42, s41, 11
    s_lshr_b32      s43, s41, 21
    s_add_u32       s48, s6, s42
    s_addc_u32      s49, s7, s43
    s_add_u32       s56, s8, s42
    s_addc_u32      s57, s9, s43
    s_add_u32       s44, s40, 1
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 2048, 0            // invalid slot: reread slot 0 (masked below)
    s_add_u32       s50, s48, s45
    s_addc_u32      s51, s49, 0
    s_add_u32       s58, s56, s45
    s_addc_u32      s59, s57, 0
    s_add_u32       s44, s40, 2
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 4096, 0            // invalid slot: reread slot 0 (masked below)
    s_add_u32       s52, s48, s45
    s_addc_u32      s53, s49, 0
    s_add_u32       s60, s56, s45
    s_addc_u32      s61, s57, 0
    s_add_u32       s44, s40, 3
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 6144, 0            // invalid slot: reread slot 0 (masked below)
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
    s_waitcnt       vmcnt(8)                    // K rows (and Q) are in; V still loading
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
    s_sub_u32       s44, s30, s40               // entries left in the chunk
    s_cmp_ge_u32    s44, 4
    s_cbranch_scc1  .Lallvalid
    v_mov_b32       v91, 0xff800000             // slot 3 invalid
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
    v_exp_f32_e32   v88, v88            // p0
    v_sub_f32_e32   v89, v89, v5
    v_exp_f32_e32   v89, v89            // p1
    v_sub_f32_e32   v90, v90, v5
    v_exp_f32_e32   v90, v90            // p2
    v_sub_f32_e32   v91, v91, v5
    v_exp_f32_e32   v91, v91            // p3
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
    // write the chunk's partials: idx = (row*16 + h)*33 + chunk
    s_mul_i32       s44, s33, 33
    s_add_u32       s44, s44, s22
    s_lshl_b32      s45, s44, 10
    s_add_u32       s12, s12, s45
    s_addc_u32      s13, s13, 0
    global_store_b128 v2, v[16:19], s[12:13]
    global_store_b128 v2, v[20:23], s[12:13] offset:512
    s_lshl_b32      s45, s44, 3
    s_add_u32       s14, s14, s45
    s_addc_u32      s15, s15, 0
    v_mov_b32       v6, v1
    v_mov_b32       v7, v3
    v_mov_b32       v24, 0
    v_cmp_eq_u32_e32 vcc_lo, 0, v0
    s_and_saveexec_b32 s46, vcc_lo
    global_store_b64 v24, v[6:7], s[14:15]
    s_mov_b32       exec_lo, s46
.Lexit:
    s_endpgm
.Lk_qsa_attn_end:
.size k_qsa_attn, .Lk_qsa_attn_end-k_qsa_attn

.rodata
.p2align 6
.ifdef QSA_KV_F16
.amdhsa_kernel k_qsa_attn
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
.amdhsa_kernel k_qsa_attn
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
