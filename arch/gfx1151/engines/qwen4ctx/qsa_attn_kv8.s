// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_attn_kv8.s - QSA gathered GQA decode, split-K partials,
// reading Sushi-style 8.5-bit affine KV cache (bits=8, group_size=64; 544 B/pos vs 1024 B/pos FP16).
// Same 64-byte KA_AT_* kernarg ABI as k_qsa_attn (qwen4_ctx.inc); translated to gfx1201 by gfx12_asm.py.
//
// Per wave32: Q[256] in v[8:15] (lane l owns dims 4l..4l+3 and 128+4l..128+4l+3):
//   lanes 0..15  -> group 0 (v8..11) and group 2 (v12..15)
//   lanes 16..31 -> group 1 (v8..11) and group 3 (v12..15)
// Q sums per 4-dim lane chunk precomputed once in v54 (lo) and v55 (hi):
//   q . (scale*k_u8 + bias) = scale * (q . k_u8) + bias * q_sum
//   O += p * (scale*v_u8 + bias) = (p * scale) * v_u8 + (p * bias)
// Uniform sb_f16 ({f16 scale, f16 bias} x 4 groups = 16 B) loaded via s_load_b128 into SGPRs.
// Launch: block_x = 256, grid_x = nrows*2*33*256, lds 0.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"

// Compute one cell's partial Q.K in dst (v40..v43) from packed u8x4 k_lo/k_hi and 4 scalar sb words s_b..s_b+3.
// Uses s_mov_b32 vcc_lo, 0xffff0000 (lanes 16..31 select group 1/3, lanes 0..15 select group 0/2).
.macro KV8_QDOT dst, k_lo, k_hi, sb0, sb1, sb2, sb3
    v_mov_b32       v48, \sb1
    v_cndmask_b32_e32 v49, \sb0, v48, vcc_lo      // sb_lo: g0 (lanes 0..15) / g1 (lanes 16..31)
    v_and_b32       v50, 0xffff, v49
    v_lshrrev_b32   v51, 16, v49
    v_cvt_f32_f16   v50, v50                      // scale_lo
    v_cvt_f32_f16   v51, v51                      // bias_lo
    v_cvt_f32_ubyte0 v48, \k_lo
    v_mul_f32       v49, v8, v48
    v_cvt_f32_ubyte1 v48, \k_lo
    v_fmac_f32      v49, v9, v48
    v_cvt_f32_ubyte2 v48, \k_lo
    v_fmac_f32      v49, v10, v48
    v_cvt_f32_ubyte3 v48, \k_lo
    v_fmac_f32      v49, v11, v48
    v_mul_f32       \dst, v51, v54                // bias_lo * q_sum_lo
    v_fmac_f32      \dst, v50, v49                // + scale_lo * dot_lo

    v_mov_b32       v48, \sb3
    v_cndmask_b32_e32 v49, \sb2, v48, vcc_lo      // sb_hi: g2 (lanes 0..15) / g3 (lanes 16..31)
    v_and_b32       v50, 0xffff, v49
    v_lshrrev_b32   v51, 16, v49
    v_cvt_f32_f16   v50, v50                      // scale_hi
    v_cvt_f32_f16   v51, v51                      // bias_hi
    v_cvt_f32_ubyte0 v48, \k_hi
    v_mul_f32       v49, v12, v48
    v_cvt_f32_ubyte1 v48, \k_hi
    v_fmac_f32      v49, v13, v48
    v_cvt_f32_ubyte2 v48, \k_hi
    v_fmac_f32      v49, v14, v48
    v_cvt_f32_ubyte3 v48, \k_hi
    v_fmac_f32      v49, v15, v48
    v_fmac_f32      \dst, v51, v55                // + bias_hi * q_sum_hi
    v_fmac_f32      \dst, v50, v49                // + scale_hi * dot_hi
.endm

// Accumulate O[16..23] += p * (scale*v_u8 + bias) for one cell.
.macro KV8_VACC p_reg, v_lo, v_hi, sb0, sb1, sb2, sb3
    v_mov_b32       v48, \sb1
    v_cndmask_b32_e32 v49, \sb0, v48, vcc_lo
    v_and_b32       v50, 0xffff, v49
    v_lshrrev_b32   v51, 16, v49
    v_cvt_f32_f16   v50, v50                      // scale_lo
    v_cvt_f32_f16   v51, v51                      // bias_lo
    v_mul_f32       v50, \p_reg, v50              // p * scale_lo
    v_mul_f32       v51, \p_reg, v51              // p * bias_lo
    v_cvt_f32_ubyte0 v48, \v_lo
    v_add_f32       v16, v16, v51
    v_fmac_f32      v16, v50, v48
    v_cvt_f32_ubyte1 v48, \v_lo
    v_add_f32       v17, v17, v51
    v_fmac_f32      v17, v50, v48
    v_cvt_f32_ubyte2 v48, \v_lo
    v_add_f32       v18, v18, v51
    v_fmac_f32      v18, v50, v48
    v_cvt_f32_ubyte3 v48, \v_lo
    v_add_f32       v19, v19, v51
    v_fmac_f32      v19, v50, v48

    v_mov_b32       v48, \sb3
    v_cndmask_b32_e32 v49, \sb2, v48, vcc_lo
    v_and_b32       v50, 0xffff, v49
    v_lshrrev_b32   v51, 16, v49
    v_cvt_f32_f16   v50, v50                      // scale_hi
    v_cvt_f32_f16   v51, v51                      // bias_hi
    v_mul_f32       v50, \p_reg, v50              // p * scale_hi
    v_mul_f32       v51, \p_reg, v51              // p * bias_hi
    v_cvt_f32_ubyte0 v48, \v_hi
    v_add_f32       v20, v20, v51
    v_fmac_f32      v20, v50, v48
    v_cvt_f32_ubyte1 v48, \v_hi
    v_add_f32       v21, v21, v51
    v_fmac_f32      v21, v50, v48
    v_cvt_f32_ubyte2 v48, \v_hi
    v_add_f32       v22, v22, v51
    v_fmac_f32      v22, v50, v48
    v_cvt_f32_ubyte3 v48, \v_hi
    v_add_f32       v23, v23, v51
    v_fmac_f32      v23, v50, v48
.endm

.text
.globl k_qsa_attn_kv8
.p2align 8
.type k_qsa_attn_kv8,@function
k_qsa_attn_kv8:
    s_load_b512     s[4:19], s[0:1], 0x0        // Q, K, V, sel, part_o, part_ml, pos0, nrows, scale
    v_lshrrev_b32   v1, 5, v0
    v_and_b32       v0, 31, v0                  // lane
    v_readfirstlane_b32 s20, v1                 // w (wave in workgroup)
    v_lshlrev_b32   v2, 4, v0                   // lane*16
    s_waitcnt       lgkmcnt(0)
    // Derive sb_off64 = Q4_MAX_SEQ * 512 from V_cache - K_cache = Q4_MAX_SEQ * 544
    s_sub_u32       s80, s8, s6
    s_subb_u32      s81, s9, s7
    s_lshr_b32      s80, s80, 5
    s_lshl_b32      s81, s81, 27
    s_or_b32        s80, s80, s81
    s_mul_i32       s80, s80, 0xf0f0f0f1        // Q4_MAX_SEQ
    s_lshl_b32      s82, s80, 9                 // sb_off_lo
    s_lshr_b32      s83, s80, 23                // sb_off_hi
    // chunk-major order: wg = (chunk*2 + g)*nrows + row
    v_cvt_f32_u32   v4, s2
    v_add_f32       v4, 0.5, v4
    v_cvt_f32_u32   v5, s17
    v_rcp_f32       v5, v5
    s_waitcnt_depctr depctr_va_vdst(0)
    v_mul_f32       v4, v4, v5
    v_cvt_u32_f32   v4, v4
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
    s_lshl_b32      s31, s22, 6                 // chunk*64
    s_cmp_gt_u32    s27, 512
    s_cbranch_scc1  .Lsparse
    s_mov_b32       s30, s26                    // dense: n_cells = r+1
    s_mov_b32       s36, 0
    s_mov_b32       s37, s31
    s_branch        .Lncells
.Lsparse:
    s_add_u32       s30, s28, 2048              // n_cells = 2048 + tail
    s_cmp_ge_u32    s22, 32
    s_cbranch_scc1  .Ltailchunk
    s_mov_b32       s36, 1
    s_lshl_b32      s35, s21, 12                // row*4096 + 16 + chunk*64
    s_add_u32       s35, s35, s31
    s_add_u32       s35, s35, 16
    s_add_u32       s10, s10, s35
    s_addc_u32      s11, s11, 0
    s_load_b512     s[64:79], s[10:11], 0x0     // chunk's 16 block ids
    s_branch        .Lncells
.Ltailchunk:
    s_mov_b32       s36, 2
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
    // Setup K_sb_base (s[96:97]), V_sb_base (s[98:99]) and K_u8_base (s[6:7]), V_u8_base (s[8:9]) for KV head g
    s_lshl_b32      s34, s23, 4                 // g * 16 (sb)
    s_add_u32       s80, s82, s34
    s_addc_u32      s81, s83, 0
    s_add_u32       s96, s6, s80                // K_sb_base + g*16
    s_addc_u32      s97, s7, s81
    s_add_u32       s98, s8, s80                // V_sb_base + g*16
    s_addc_u32      s99, s9, s81
    s_lshl_b32      s34, s23, 8                 // g * 256 (q_u8)
    s_add_u32       s6, s6, s34
    s_addc_u32      s7, s7, 0
    s_add_u32       s8, s8, s34
    s_addc_u32      s9, s9, 0
    v_lshlrev_b32   v4, 2, v0                   // lane*4 (q_u8 b32 offset)
    v_mov_b32       v7, s18
    v_mul_f32_e32   v7, 0x3fb8aa3b, v7          // scale * log2(e)
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_mov_b32       v1, 0xf1000000              // m = -2^99
    v_mov_b32       v3, 0                       // l
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    s_mov_b32       s40, 0                      // i: list entry in chunk (step 4)
    s_waitcnt       vmcnt(0)                    // wait Q so we can precompute q_sum_lo / q_sum_hi
    v_add_f32       v54, v8, v9
    v_add_f32       v48, v10, v11
    v_add_f32       v54, v54, v48               // v54 = q_sum_lo
    v_add_f32       v55, v12, v13
    v_add_f32       v48, v14, v15
    v_add_f32       v55, v55, v48               // v55 = q_sum_hi
    s_waitcnt       lgkmcnt(0)                  // block ids (mode 1)
.Lgroup:
    s_cmp_eq_u32    s36, 1
    s_cbranch_scc0  .Lcb_lin
    s_lshr_b32      s41, s40, 2
    s_mov_b32       m0, s41
    s_nop           0
    s_movrels_b32   s41, s64                    // block id
    s_lshl_b32      s41, s41, 2                 // first cell of block
    s_branch        .Lcb_done
.Lcb_lin:
    s_add_u32       s41, s37, s40
.Lcb_done:
    // 64-bit byte offset of cell s41 in q_u8 (cell * 512) and 32-bit offset in sb_f16 (cell * 32)
    s_lshl_b32      s42, s41, 9
    s_lshr_b32      s43, s41, 23
    s_add_u32       s48, s6, s42
    s_addc_u32      s49, s7, s43
    s_add_u32       s56, s8, s42
    s_addc_u32      s57, s9, s43
    s_lshl_b32      s84, s41, 5                 // sb_off0 = cell * 32 (<= 32 MiB at 1M ctx)
    s_add_u32       s44, s40, 1
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 512, 0
    s_cselect_b32   s80, 32, 0
    s_add_u32       s50, s48, s45
    s_addc_u32      s51, s49, 0
    s_add_u32       s58, s56, s45
    s_addc_u32      s59, s57, 0
    s_add_u32       s85, s84, s80
    s_add_u32       s44, s40, 2
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 1024, 0
    s_cselect_b32   s80, 64, 0
    s_add_u32       s52, s48, s45
    s_addc_u32      s53, s49, 0
    s_add_u32       s60, s56, s45
    s_addc_u32      s61, s57, 0
    s_add_u32       s86, s84, s80
    s_add_u32       s44, s40, 3
    s_cmp_lt_u32    s44, s30
    s_cselect_b32   s45, 1536, 0
    s_cselect_b32   s80, 96, 0
    s_add_u32       s54, s48, s45
    s_addc_u32      s55, s49, 0
    s_add_u32       s62, s56, s45
    s_addc_u32      s63, s57, 0
    s_add_u32       s87, s84, s80
    // Load 4 cells of q_K_u8 -> v[24:31] (8 x b32), 4 cells of q_V_u8 -> v[32:39] (8 x b32)
    global_load_b32 v24, v4, s[48:49]
    global_load_b32 v25, v4, s[48:49] offset:128
    global_load_b32 v26, v4, s[50:51]
    global_load_b32 v27, v4, s[50:51] offset:128
    global_load_b32 v28, v4, s[52:53]
    global_load_b32 v29, v4, s[52:53] offset:128
    global_load_b32 v30, v4, s[54:55]
    global_load_b32 v31, v4, s[54:55] offset:128
    global_load_b32 v32, v4, s[56:57]
    global_load_b32 v33, v4, s[56:57] offset:128
    global_load_b32 v34, v4, s[58:59]
    global_load_b32 v35, v4, s[58:59] offset:128
    global_load_b32 v36, v4, s[60:61]
    global_load_b32 v37, v4, s[60:61] offset:128
    global_load_b32 v38, v4, s[62:63]
    global_load_b32 v39, v4, s[62:63] offset:128
    // Load sb_K for cells 0 & 1 into s[88:95]
    s_load_b128     s[88:91], s[96:97], s84
    s_load_b128     s[92:95], s[96:97], s85
    s_waitcnt       vmcnt(8) lgkmcnt(0)         // K u8 rows & sb_K[0..1] ready; V still in flight
    s_mov_b32       vcc_lo, 0xffff0000          // lanes 16..31 = 1
    KV8_QDOT        v40, v24, v25, s88, s89, s90, s91
    KV8_QDOT        v41, v26, v27, s92, s93, s94, s95
    // Load sb_K for cells 2 & 3 into s[88:95]
    s_load_b128     s[88:91], s[96:97], s86
    s_load_b128     s[92:95], s[96:97], s87
    s_waitcnt       lgkmcnt(0)
    KV8_QDOT        v42, v28, v29, s88, s89, s90, s91
    KV8_QDOT        v43, v30, v31, s92, s93, s94, s95
    // Start loading sb_V for cells 0 & 1 while reducing scores & running softmax
    s_load_b128     s[88:91], s[98:99], s84
    s_load_b128     s[92:95], s[98:99], s85
    .irp c, 0,1,2,3
      v_add_f32_dpp   v[40+\c], v[40+\c], v[40+\c] quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[40+\c], v[40+\c], v[40+\c] quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[40+\c], v[40+\c], v[40+\c] row_xmask:4 row_mask:0xf bank_mask:0xf
      v_add_f32_dpp   v[40+\c], v[40+\c], v[40+\c] row_xmask:8 row_mask:0xf bank_mask:0xf
      v_permlanex16_b32 v[44+\c], v[40+\c], s38, s39
      v_add_f32_e32   v[40+\c], v[40+\c], v[44+\c]
    .endr
    v_mul_f32_e32   v40, v40, v7
    v_mul_f32_e32   v41, v41, v7
    v_mul_f32_e32   v42, v42, v7
    v_mul_f32_e32   v43, v43, v7
    s_sub_u32       s44, s30, s40
    s_cmp_ge_u32    s44, 4
    s_cbranch_scc1  .Lallvalid_kv8
    v_mov_b32       v43, 0xff800000
    s_cmp_le_u32    s44, 2
    s_cbranch_scc0  .Lallvalid_kv8
    v_mov_b32       v42, 0xff800000
    s_cmp_le_u32    s44, 1
    s_cbranch_scc0  .Lallvalid_kv8
    v_mov_b32       v41, 0xff800000
.Lallvalid_kv8:
    v_max3_f32      v5, v1, v40, v41
    v_max3_f32      v5, v5, v42, v43            // m_new
    v_sub_f32_e32   v6, v1, v5
    v_exp_f32_e32   v6, v6                      // alpha = exp2(m - m_new)
    v_sub_f32_e32   v40, v40, v5
    v_exp_f32_e32   v40, v40
    v_sub_f32_e32   v41, v41, v5
    v_exp_f32_e32   v41, v41
    v_sub_f32_e32   v42, v42, v5
    v_exp_f32_e32   v42, v42
    v_sub_f32_e32   v43, v43, v5
    v_exp_f32_e32   v43, v43
    v_mul_f32_e32   v3, v3, v6
    v_add_f32_e32   v3, v3, v40
    v_add_f32_e32   v3, v3, v41
    v_add_f32_e32   v3, v3, v42
    v_add_f32_e32   v3, v3, v43
    v_mov_b32       v1, v5
    v_mul_f32_e32   v16, v16, v6
    v_mul_f32_e32   v17, v17, v6
    v_mul_f32_e32   v18, v18, v6
    v_mul_f32_e32   v19, v19, v6
    v_mul_f32_e32   v20, v20, v6
    v_mul_f32_e32   v21, v21, v6
    v_mul_f32_e32   v22, v22, v6
    v_mul_f32_e32   v23, v23, v6
    s_waitcnt       vmcnt(0) lgkmcnt(0)         // V u8 rows & sb_V[0..1] ready
    s_mov_b32       vcc_lo, 0xffff0000
    KV8_VACC        v40, v32, v33, s88, s89, s90, s91
    KV8_VACC        v41, v34, v35, s92, s93, s94, s95
    s_load_b128     s[88:91], s[98:99], s86
    s_load_b128     s[92:95], s[98:99], s87
    s_waitcnt       lgkmcnt(0)
    KV8_VACC        v42, v36, v37, s88, s89, s90, s91
    KV8_VACC        v43, v38, v39, s92, s93, s94, s95
    s_add_u32       s40, s40, 4
    s_cmp_lt_u32    s40, s30
    s_cbranch_scc1  .Lgroup
    // Write chunk partials: idx = (row*16 + h)*33 + chunk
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
.Lk_qsa_attn_kv8_end:
.size k_qsa_attn_kv8, .Lk_qsa_attn_kv8_end-k_qsa_attn_kv8

.rodata
.p2align 6
.amdhsa_kernel k_qsa_attn_kv8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 100
.end_amdhsa_kernel
