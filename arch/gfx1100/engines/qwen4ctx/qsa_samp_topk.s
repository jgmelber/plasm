// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_samp_topk.s - Exact Top-512 (tok_id, logit) radix selector per row (gfx1151/gfx1201).
//
// One workgroup of 1024 threads (32 Wave32s) per row t (0..B-1) over logits f32[B][V] (V = 248320).
// Extracts the exact top-512 finite logits (ties broken deterministically by ascending token ID, NaNs -> -inf)
// using the 4-pass 8-bit packed-u16x2 radix select proven in qsa_topk.s (17,920 B LDS -> 3 WG/CU).
//
// Output per row t at out_buf + t * 4096:
//   +0x000..+0x7FF : u32 idx[512]   (token IDs, in ascending ID order)
//   +0x800..+0xFFF : f32 val[512]   (corresponding exact raw f32 logits)
//
// Kernarg (32 B):
//   +0x00 u64 logits    f32[B][V] (row stride V * 4)
//   +0x08 u64 out_buf   [B][4096 B] coherent host buffer (g_arena + HOST_SAMP_BUF)
//   +0x10 u32 V         vocab size (e.g. 248320; > 512, multiple of 4)
//   +0x14 u32 B         number of rows (1..8)
// Launch: block_x = 1024, grid_x = B * 1024, lds_bytes = 17920.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
.text
.globl k_qsa_samp_topk
.p2align 8
.type k_qsa_samp_topk,@function

// LDS map (17,920 B): HIST[256][16] packed u16x2 at 0 (16384 B), HTOT[256] at 16384,
// LSUM[32] at 17408, STATE at 17536, CNT[32][2] at 17552 (ends 17808 -> 17920 B).
.set HTOT, 16384
.set LSUM, 17408
.set STATE, 17536
.set CNT, 17552

.macro WSUM v, tmp
    s_nop 1
    v_add_nc_u32_dpp \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_nc_u32_dpp \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_nc_u32_dpp \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_nc_u32_dpp \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \v, s26, s27
    v_add_nc_u32    \v, \v, \tmp
.endm

.macro WMAXI v, tmp
    s_nop 1
    v_max_i32_dpp   \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_i32_dpp   \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_i32_dpp   \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_i32_dpp   \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \v, s26, s27
    v_max_i32       \v, \v, \tmp
.endm

// NaN-safe order-preserving u32 key of f32 v (in place); tmp clobbered
.macro OKEY v, tmp
    v_cmp_eq_f32    vcc_lo, \v, \v
    v_cndmask_b32   \v, 0xff800000, \v, vcc_lo
    v_ashrrev_i32   \tmp, 31, \v
    v_or_b32        \tmp, 0x80000000, \tmp
    v_xor_b32       \v, \v, \tmp
.endm

// Load 4 tiles (128 floats each) starting at column s25 into v[8:23]
.macro LOAD4
  .irp t, 0,1,2,3
    s_sub_i32       s28, s12, s25
    s_sub_i32       s28, s28, 128*\t
    v_cmp_gt_i32    vcc_lo, s28, v3
    s_and_saveexec_b32 s29, vcc_lo
    s_lshl_b32      s30, s25, 2
    s_add_u32       s30, s30, 512*\t
    v_add_nc_u32    v6, s30, v4
    global_load_b128 v[8 + 4*\t:11 + 4*\t], v6, s[14:15]
    s_mov_b32       exec_lo, s29
  .endr
.endm

.macro VALID m, k
    s_sub_i32       s28, s12, s43
    s_sub_i32       s28, s28, \k
    v_cmp_gt_i32    \m, s28, v3
.endm

.macro TILE_BEGIN lbl
    s_mov_b32       s42, 0
    s_mov_b32       s43, s25
\lbl:
.endm

.macro TILE_END lbl
    v_mov_b32       v8, v12
    v_mov_b32       v9, v13
    v_mov_b32       v10, v14
    v_mov_b32       v11, v15
    v_mov_b32       v12, v16
    v_mov_b32       v13, v17
    v_mov_b32       v14, v18
    v_mov_b32       v15, v19
    v_mov_b32       v16, v20
    v_mov_b32       v17, v21
    v_mov_b32       v18, v22
    v_mov_b32       v19, v23
    s_add_u32       s43, s43, 128
    s_add_u32       s42, s42, 1
    s_cmp_lt_u32    s42, 4
    s_cbranch_scc1  \lbl
.endm

k_qsa_samp_topk:
    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5]=logits, s[6:7]=out_buf, s8=V, s9=B
    v_and_b32       v1, 31, v0                  // lane (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s13, v2                 // wave id w (0..31)
    v_lshlrev_b32   v3, 2, v1                   // 4*lane
    v_lshlrev_b32   v4, 4, v1                   // 16*lane
    v_mov_b32       v5, 1
    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xfedcba98
    s_waitcnt       lgkmcnt(0)
    s_cmp_ge_u32    s2, s9
    s_cbranch_scc1  .Lend
    s_mov_b32       s12, s8                     // V (248320)
    s_mul_i32       s28, s2, s12
    s_lshl_b32      s28, s28, 2                 // row * V * 4
    s_add_u32       s14, s4, s28
    s_addc_u32      s15, s5, 0                  // logits row ptr
    s_lshl_b32      s28, s2, 12                 // row * 4096
    s_add_u32       s16, s6, s28
    s_addc_u32      s17, s7, 0                  // out_buf row ptr

    // segment per wave: seg = ceil(V / (32*512)) * 512 columns
    s_add_u32       s18, s12, 16383
    s_lshr_b32      s18, s18, 14
    s_lshl_b32      s18, s18, 9
    s_mul_i32       s19, s13, s18               // seg_start
    s_add_u32       s24, s19, s18               // seg_end
    s_mov_b32       s20, 0                      // prefix
    s_mov_b32       s21, 0                      // mask
    s_movk_i32      s22, 512                    // rank = 512
    s_mov_b32       s23, 24                     // shift = 24, 16, 8, 0
    // Packed u16x2 histogram helpers: slot = (lane & 15) * 4 in v38; addend = (lane < 16 ? 1 : 0x10000) in v39
    v_and_b32       v38, 15, v1
    v_lshlrev_b32   v38, 2, v38
    v_cmp_gt_u32    vcc_lo, 16, v1
    v_cndmask_b32   v39, 0x10000, v5, vcc_lo
.Lpass:
    v_lshlrev_b32   v6, 4, v0
    v_mov_b32       v8, 0
    v_mov_b32       v9, 0
    v_mov_b32       v10, 0
    v_mov_b32       v11, 0
    ds_store_b128   v6, v[8:11]
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_mov_b32       s25, s19
.Lhist_loop:
    s_cmp_ge_u32    s25, s24
    s_cbranch_scc1  .Lhist_done
    s_cmp_ge_u32    s25, s12
    s_cbranch_scc1  .Lhist_done
    LOAD4
    s_waitcnt       vmcnt(0)
    TILE_BEGIN .Lh_tile
    .irp k, 0,1,2,3
      OKEY          v[8 + \k], v6
      VALID         s30, \k
      v_and_b32     v6, s21, v[8 + \k]
      v_cmp_eq_u32  s31, s20, v6
      s_and_b32     s31, s31, s30
      v_bfe_u32     v6, v[8 + \k], s23, 8
      v_lshl_add_u32 v6, v6, 6, v38
      s_and_saveexec_b32 s29, s31
      ds_add_u32    v6, v39
      s_mov_b32     exec_lo, s29
    .endr
    TILE_END .Lh_tile
    s_add_u32       s25, s25, 512
    s_branch        .Lhist_loop
.Lhist_done:
    s_waitcnt       lgkmcnt(0)
    s_barrier
    v_cmp_gt_u32    vcc_lo, 256, v0
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lhtot_done
    v_lshlrev_b32   v7, 6, v0
    v_mov_b32       v24, 0
  .irp i, 0,1,2,3
    v_add_nc_u32    v6, \i, v0
    v_and_b32       v6, 3, v6
    v_lshl_add_u32  v6, v6, 4, v7
    ds_load_b128    v[8:11], v6
    s_waitcnt       lgkmcnt(0)
    .irp r, 8,9,10,11
      v_and_b32     v12, 0xffff, v\r
      v_lshrrev_b32 v13, 16, v\r
      v_add3_u32    v24, v24, v12, v13
    .endr
  .endr
    v_lshlrev_b32   v6, 2, v0
    ds_store_b32    v6, v24 offset:HTOT
.Lhtot_done:
    s_mov_b32       exec_lo, -1
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc0  .Lsel_wait
    v_lshlrev_b32   v6, 5, v1
    ds_load_b128    v[40:43], v6 offset:HTOT
    ds_load_b128    v[44:47], v6 offset:HTOT+16
    s_waitcnt       lgkmcnt(0)
    v_add3_u32      v24, v40, v41, v42
    v_add3_u32      v24, v24, v43, v44
    v_add3_u32      v24, v24, v45, v46
    v_add_nc_u32    v24, v24, v47
    ds_store_b32    v3, v24 offset:LSUM
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v6, 0
  .irp i, 0,4,8,12,16,20,24,28
    ds_load_b128    v[48 + \i:51 + \i], v6 offset:LSUM + 4*\i
  .endr
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v25, 0
  .irp i, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    v_cmp_gt_u32    vcc_lo, \i, v1
    v_cndmask_b32   v26, 0, v[48 + \i], vcc_lo
    v_add_nc_u32    v25, v25, v26
  .endr
    v_mov_b32       v27, -1
    v_mov_b32       v28, 0
    v_mov_b32       v29, 0
    v_lshlrev_b32   v30, 3, v1
  .irp b, 7,6,5,4,3,2,1,0
    v_add_nc_u32    v25, v25, v[40 + \b]
    v_add_nc_u32    v31, \b, v30
    v_cmp_le_u32    s30, s22, v25
    v_cmp_gt_i32    s31, 0, v27
    s_and_b32       s30, s30, s31
    v_cmp_ne_u32    s31, 0, v31
    s_and_b32       vcc_lo, s30, s31
    s_waitcnt_depctr 0xfffe
    v_cndmask_b32   v27, v27, v31, vcc_lo
    v_cndmask_b32   v28, v28, v25, vcc_lo
    v_cndmask_b32   v29, v29, v[40 + \b], vcc_lo
  .endr
    v_mov_b32       v32, v27
    WMAXI           v32, v33
    v_max_i32       v32, 0, v32
    v_sub_nc_u32    v34, s22, v28
    v_add_nc_u32    v34, v34, v29
    v_sub_nc_u32    v35, s22, v25
    v_add_nc_u32    v35, v35, v40
    v_cmp_eq_u32    vcc_lo, v27, v32
    v_cndmask_b32   v34, v35, v34, vcc_lo
    v_readfirstlane_b32 s28, v32
    s_nop           3
    s_lshr_b32      s29, s28, 3
    v_readlane_b32  s30, v34, s29
    s_nop           3
    s_lshl_b32      s28, s28, s23
    s_or_b32        s20, s20, s28
    s_lshl_b32      s28, 0xff, s23
    s_or_b32        s21, s21, s28
    s_mov_b32       s22, s30
    v_mov_b32       v8, s20
    v_mov_b32       v9, s21
    v_mov_b32       v10, s22
    v_mov_b32       v11, 0
    v_mov_b32       v6, 0
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s29, vcc_lo
    ds_store_b128   v6, v[8:11] offset:STATE
    s_mov_b32       exec_lo, s29
    s_waitcnt       lgkmcnt(0)
.Lsel_wait:
    s_barrier
    v_mov_b32       v6, 0
    ds_load_b128    v[8:11], v6 offset:STATE
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s20, v8
    v_readfirstlane_b32 s21, v9
    v_readfirstlane_b32 s22, v10
    s_nop           3
    s_sub_u32       s23, s23, 8
    s_cmp_ge_i32    s23, 0
    s_cbranch_scc1  .Lpass

    // ---- gather 1: per-wave counts of keys > threshold (s40) and == threshold (s41) ----
    s_mov_b32       s40, 0
    s_mov_b32       s41, 0
    s_mov_b32       s25, s19
.Lcnt_loop:
    s_cmp_ge_u32    s25, s24
    s_cbranch_scc1  .Lcnt_done
    s_cmp_ge_u32    s25, s12
    s_cbranch_scc1  .Lcnt_done
    LOAD4
    s_waitcnt       vmcnt(0)
    TILE_BEGIN .Lc_tile
    .irp k, 0,1,2,3
      OKEY          v[8 + \k], v6
      VALID         s30, \k
      v_cmp_lt_u32  s31, s20, v[8 + \k]
      s_and_b32     s31, s31, s30
      s_bcnt1_i32_b32 s28, s31
      s_add_u32     s40, s40, s28
      v_cmp_eq_u32  s31, s20, v[8 + \k]
      s_and_b32     s31, s31, s30
      s_bcnt1_i32_b32 s28, s31
      s_add_u32     s41, s41, s28
    .endr
    TILE_END .Lc_tile
    s_add_u32       s25, s25, 512
    s_branch        .Lcnt_loop
.Lcnt_done:
    v_mov_b32       v8, s40
    v_mov_b32       v9, s41
    s_lshl_b32      s28, s13, 3
    v_mov_b32       v6, s28
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s29, vcc_lo
    ds_store_b64    v6, v[8:9] offset:CNT
    s_mov_b32       exec_lo, s29
    s_waitcnt       lgkmcnt(0)
    s_barrier
    v_lshlrev_b32   v6, 3, v1
    ds_load_b64     v[8:9], v6 offset:CNT
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_u32    vcc_lo, s13, v1
    v_cndmask_b32   v8, 0, v8, vcc_lo
    v_cndmask_b32   v9, 0, v9, vcc_lo
    WSUM            v8, v33
    WSUM            v9, v33
    v_readfirstlane_b32 s40, v8                 // greater before this wave
    v_readfirstlane_b32 s41, v9                 // ties before this wave
    s_nop           3

    // ---- gather 2: in-order rescan, store BOTH idx (+0) and exact f32 logit (+2048) ----
    s_mov_b32       s25, s19
.Lsc_loop:
    s_cmp_ge_u32    s25, s24
    s_cbranch_scc1  .Lend
    s_cmp_ge_u32    s25, s12
    s_cbranch_scc1  .Lend
    LOAD4
    s_waitcnt       vmcnt(0)
    TILE_BEGIN .Ls_tile
    .irp k, 0,1,2,3
      // Save NaN-sanitized raw f32 logit into v[34+k] before OKEY mutates v[8+k]
      v_cmp_eq_f32  vcc_lo, v[8 + \k], v[8 + \k]
      v_cndmask_b32 v[34 + \k], 0xff800000, v[8 + \k], vcc_lo
      OKEY          v[8 + \k], v6
      VALID         s30, \k
      v_cmp_lt_u32  s[32 + \k], s20, v[8 + \k]
      s_and_b32     s[32 + \k], s[32 + \k], s30
      v_cmp_eq_u32  s[36 + \k], s20, v[8 + \k]
      s_and_b32     s[36 + \k], s[36 + \k], s30
    .endr
    s_waitcnt_depctr 0xfffe
    v_mbcnt_lo_u32_b32 v24, s32, s40
    v_mbcnt_lo_u32_b32 v24, s33, v24
    v_mbcnt_lo_u32_b32 v24, s34, v24
    v_mbcnt_lo_u32_b32 v24, s35, v24
    v_mbcnt_lo_u32_b32 v25, s36, s41
    v_mbcnt_lo_u32_b32 v25, s37, v25
    v_mbcnt_lo_u32_b32 v25, s38, v25
    v_mbcnt_lo_u32_b32 v25, s39, v25
    .irp k, 0,1,2,3
      v_min_u32     v26, s22, v25
      v_add_nc_u32  v26, v24, v26               // slot in 0..511
      v_cmp_gt_u32  s30, s22, v25               // T < rank
      s_and_b32     s30, s30, s[36 + \k]
      s_or_b32      s30, s30, s[32 + \k]        // accepted
      s_add_u32     s28, s43, \k
      v_add_nc_u32  v27, s28, v3                // token id
      v_lshlrev_b32 v26, 2, v26                 // slot * 4
      s_and_saveexec_b32 s29, s30
      global_store_b32 v26, v27, s[16:17]
      global_store_b32 v26, v[34 + \k], s[16:17] offset:2048
      s_mov_b32     exec_lo, s29
      v_cndmask_b32 v28, 0, 1, s[32 + \k]
      v_add_nc_u32  v24, v24, v28
      v_cndmask_b32 v28, 0, 1, s[36 + \k]
      v_add_nc_u32  v25, v25, v28
    .endr
    .irp k, 0,1,2,3
      s_bcnt1_i32_b32 s28, s[32 + \k]
      s_add_u32     s40, s40, s28
      s_bcnt1_i32_b32 s28, s[36 + \k]
      s_add_u32     s41, s41, s28
    .endr
    TILE_END .Ls_tile
    s_add_u32       s25, s25, 512
    s_branch        .Lsc_loop

.Lend:
    s_endpgm
.Lk_qsa_samp_topk_end:
.size k_qsa_samp_topk, .Lk_qsa_samp_topk_end-k_qsa_samp_topk

.rodata
.p2align 6
.amdhsa_kernel k_qsa_samp_topk
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 17920
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 80
    .amdhsa_next_free_sgpr 48
.end_amdhsa_kernel
