// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_topk.s - QSA top-512 block selection per query row (gfx1151), llama.cpp's set.
//
// One workgroup of 1024 threads (32 waves) per row b; row position r = pos0 + b, nv = (r + 1) >> 2 visible
// blocks, scores f32 from k_qsa_score (c < nv finite >= +0). Output row (QSA_SEL_STRIDE 4096 B):
//   [0] n_live  [1] nv  [2] mode  [3] radix threshold key  [4 .. 4 + n_live) selected block ids, ascending.
// llama.cpp v1.1.1 (1579b025) ggml_top_k(score, min(ncols, 512)) on the HIP backend (ggml-cuda/top-k.cu):
//   mode 0, nv <= 512: every visible block is selected; only the header is written (n_live = nv).
//   mode 1, ncols <= 1024 (GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC on HIP): argsort.cu k_argsort_f32_i32,
//     DESC, emulated step for step: ncols_pad = next pow2, values score[c] (c < nv) and -inf (nv <= c < ncols,
//     llama's masked and padded pools), the index >= ncols rule for the padding, then the first min(ncols,512)
//     entries; live = index < nv (finite score). The tie order is the network's, so -inf columns are included.
//   mode 2, ncols > 1024: radix select (top_k_radix_*): u32 key = bits ^ (sign ? ~0 : 0x80000000), passes
//     of 8 bits from bit 24 down, bin = largest b >= 1 whose count from the top reaches the rank (llama's
//     "while (bin > 0 && hist[bin] < rank) rank -= hist[bin--]"), then every key > threshold and the lowest
//     columns among keys == threshold until 512. Only columns c < nv take part: columns nv..ncols-1 are -inf
//     (key 0x007fffff) below every finite key (>= 0x80000000), and nv > 512 finite keys exist, so the chosen
//     bins, the threshold and the tie rank are the same as over all ncols columns.
//
// Radix: each wave owns a contiguous column segment (a multiple of 512 columns) and reads 4 tiles of 128
// columns per step (global_load_b128, 4 consecutive columns per lane). Histogram in LDS as [256 bins][32 lanes]:
// lane l of every wave adds at bin*128 + 4*l, so the 32 lanes of one ds_add_u32 never share a bank even when
// all keys fall in one bin (positive floats crowd the top byte). Gather: per-wave counts, a cross-wave
// exclusive scan, then an in-order rescan that writes each accepted column at its rank (ballot + mbcnt).
//
// Kernarg (KA_TK_*, 32 B): +0x00 u64 scores  +0x08 u64 sel  +0x10 u32 pos0  +0x14 u32 nrows
//                          +0x18 u32 stride (floats)  +0x1C u32 ncols
// Launch: block 1024, grid nrows*1024 threads, lds 40960 (34304 used).
.amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
.text
.globl k_qsa_topk
.p2align 8
.type k_qsa_topk,@function

// LDS map. Radix: HIST [256][16] packed u16x2 (32 lanes/bin) at 0 (16384 B), HTOT [256] at 16384,
// LSUM [32] at 17408, STATE at 17536 (prefix, mask, rank, -), CNT [32][2] at 17552 (ends 17808 -> 17920 B).
// Bitonic: IDX [1024] at 0, VAL [1024] at 4096, FLAG [1024] at 8192, WTOT [32] at 12288.
.set HTOT, 16384
.set LSUM, 17408
.set STATE, 17536
.set CNT, 17552
.set B_VAL, 4096
.set B_FLAG, 8192
.set B_WTOT, 12288

// wave-wide u32 sum of v (all 32 lanes end with the total); tmp clobbered; s[26:27] = permlanex16 identity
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
// order-preserving u32 key of f32 v (in place); tmp clobbered
.macro OKEY v, tmp
    v_ashrrev_i32   \tmp, 31, \v
    v_or_b32        \tmp, 0x80000000, \tmp
    v_xor_b32       \v, \v, \tmp
.endm
// load 4 tiles (128 columns each) starting at column s25 into v[8:23]; tile t only where its first lane
// column is below nv (c = s25 + 128t + 4*lane; a b128 load stays inside the row: stride >= nv + 64)
.macro LOAD4
  .irp t, 0,1,2,3
    s_sub_i32       s28, s12, s25
    s_sub_i32       s28, s28, 128*\t
    v_cmp_gt_i32    vcc_lo, s28, v3           // 4*lane < nv - (s25 + 128t)
    s_and_saveexec_b32 s29, vcc_lo
    s_lshl_b32      s30, s25, 2
    s_add_u32       s30, s30, 512*\t
    v_add_nc_u32    v6, s30, v4               // byte offset (s25 + 128t)*4 + 16*lane
    global_load_b128 v[8 + 4*\t:11 + 4*\t], v6, s[14:15]
    s_mov_b32       exec_lo, s29
  .endr
.endm
// valid mask for element k of the current tile: column s43 + k + 4*lane < nv  ->  SGPR m
.macro VALID m, k
    s_sub_i32       s28, s12, s43
    s_sub_i32       s28, s28, \k
    v_cmp_gt_i32    \m, s28, v3
.endm
// tile loop over the 4 loaded tiles: the current tile is always v[8:11]; s43 = its first column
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

k_qsa_topk:
    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] scores, s[6:7] sel, s8 pos0, s9 nrows, s10 stride, s11 ncols
    v_and_b32       v1, 31, v0                  // lane
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s13, v2                 // wave id w
    v_lshlrev_b32   v3, 2, v1                   // 4*lane (column offset in a tile)
    v_lshlrev_b32   v4, 4, v1                   // 16*lane (byte offset in a tile)
    v_mov_b32       v5, 1
    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xfedcba98
    s_waitcnt       lgkmcnt(0)
    s_add_u32       s12, s8, s2
    s_add_u32       s12, s12, 1
    s_lshr_b32      s12, s12, 2                 // nv
    s_mul_i32       s28, s2, s10
    s_lshl_b32      s28, s28, 2
    s_add_u32       s14, s4, s28
    s_addc_u32      s15, s5, 0                  // score row
    s_lshl_b32      s28, s2, 12
    s_add_u32       s16, s6, s28
    s_addc_u32      s17, s7, 0                  // sel row
    s_cmp_gt_u32    s12, 512
    s_cbranch_scc1  .Lsparse
    // ---- mode 0: dense ----
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lend
    v_mov_b32       v8, s12
    v_mov_b32       v9, s12
    v_mov_b32       v10, 0
    v_mov_b32       v11, 0
    v_mov_b32       v12, 0
    global_store_b128 v12, v[8:11], s[16:17]
    s_branch        .Lend

.Lsparse:
    s_cmp_le_u32    s11, 1024
    s_cbranch_scc1  .Lbitonic

// ============================ mode 2: radix select ============================
    // segment per wave: seg = ceil(nv / (32*512)) * 512 columns
    s_add_u32       s18, s12, 16383
    s_lshr_b32      s18, s18, 14
    s_lshl_b32      s18, s18, 9
    s_mul_i32       s19, s13, s18               // seg_start
    s_add_u32       s24, s19, s18               // seg_end (clipped by the nv checks)
    s_mov_b32       s20, 0                      // prefix
    s_mov_b32       s21, 0                      // mask
    s_movk_i32      s22, 512                    // rank
    s_mov_b32       s23, 24                     // shift
    // Packed u16x2 histogram helpers: slot = (lane & 15) * 4 in v38; addend = (lane < 16 ? 1 : 0x10000) in v39
    v_and_b32       v38, 15, v1
    v_lshlrev_b32   v38, 2, v38
    v_cmp_gt_u32    vcc_lo, 16, v1
    v_cndmask_b32   v39, 0x10000, v5, vcc_lo
.Lpass:
    // clear HIST: 4 dwords per thread (1024 * 16 = 16384 B)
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
      v_cmp_eq_u32  s31, s20, v6                // (key & mask) == prefix
      s_and_b32     s31, s31, s30
      v_bfe_u32     v6, v[8 + \k], s23, 8
      v_lshl_add_u32 v6, v6, 6, v38              // bin*64 + 4*(lane&15)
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
    // HTOT[t] = sum over all 32 packed u16 lane counters of HIST[t][0..15], t < 256
    v_cmp_gt_u32    vcc_lo, 256, v0
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lhtot_done
    v_lshlrev_b32   v7, 6, v0                   // t*64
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
    // ---- wave 0: choose the bin ----
    v_lshlrev_b32   v6, 5, v1                   // 32*lane: bins 8l..8l+7
    ds_load_b128    v[40:43], v6 offset:HTOT
    ds_load_b128    v[44:47], v6 offset:HTOT+16
    s_waitcnt       lgkmcnt(0)
    v_add3_u32      v24, v40, v41, v42
    v_add3_u32      v24, v24, v43, v44
    v_add3_u32      v24, v24, v45, v46
    v_add_nc_u32    v24, v24, v47               // L_l
    ds_store_b32    v3, v24 offset:LSUM
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v6, 0
  .irp i, 0,4,8,12,16,20,24,28
    ds_load_b128    v[48 + \i:51 + \i], v6 offset:LSUM + 4*\i
  .endr
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v25, 0                      // S_l = sum of L_i over i > l
  .irp i, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    v_cmp_gt_u32    vcc_lo, \i, v1
    v_cndmask_b32   v26, 0, v[48 + \i], vcc_lo
    v_add_nc_u32    v25, v25, v26
  .endr
    // walk bins 8l+7 .. 8l: T += h; first (largest) bin >= 1 with T >= rank is this lane's candidate
    v_mov_b32       v27, -1                     // cand
    v_mov_b32       v28, 0                      // T(cand)
    v_mov_b32       v29, 0                      // h(cand)
    v_lshlrev_b32   v30, 3, v1                  // 8l
  .irp b, 7,6,5,4,3,2,1,0
    v_add_nc_u32    v25, v25, v[40 + \b]
    v_add_nc_u32    v31, \b, v30                // bin
    v_cmp_le_u32    s30, s22, v25               // T >= rank
    v_cmp_gt_i32    s31, 0, v27                 // no candidate yet
    s_and_b32       s30, s30, s31
    v_cmp_ne_u32    s31, 0, v31                 // bin >= 1
    s_and_b32       vcc_lo, s30, s31
    s_waitcnt_depctr 0xfffe                     // gfx11 VALU mask-write hazard: SALU wrote a mask VALU reads
    v_cndmask_b32   v27, v27, v31, vcc_lo
    v_cndmask_b32   v28, v28, v25, vcc_lo
    v_cndmask_b32   v29, v29, v[40 + \b], vcc_lo
  .endr
    // v25 = T(8l) = total from bin 8l up; lane 0: T(0) = all keys in play
    v_mov_b32       v32, v27
    WMAXI           v32, v33
    v_max_i32       v32, 0, v32                 // b* (0 when no bin >= 1 reaches the rank)
    // rank' = rank - T(b*) + h(b*); for b* = 0 lane 0 uses T(0) and h(0)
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
    s_or_b32        s20, s20, s28               // prefix |= b* << shift
    s_lshl_b32      s28, 0xff, s23
    s_or_b32        s21, s21, s28               // mask |= 0xff << shift
    s_mov_b32       s22, s30                    // rank'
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
    // after shift 0: s20 = threshold key, s22 = ties to take (lowest columns first)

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
    // exclusive scan over waves: lane i holds wave i's counts; keep i < w
    v_lshlrev_b32   v6, 3, v1
    ds_load_b64     v[8:9], v6 offset:CNT
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v10, v8
    v_mov_b32       v11, v9
    WSUM            v10, v33                    // all waves: total greater
    WSUM            v11, v33                    // total ties
    v_cmp_gt_u32    vcc_lo, s13, v1
    v_cndmask_b32   v8, 0, v8, vcc_lo
    v_cndmask_b32   v9, 0, v9, vcc_lo
    WSUM            v8, v33
    WSUM            v9, v33
    v_readfirstlane_b32 s40, v8                 // greater before this wave
    v_readfirstlane_b32 s41, v9                 // ties before this wave
    s_nop           3
    // header (wave 0 lane 0): n_live = greater + min(ties, rank), nv, 2, threshold
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc0  .Lhdr_done
    v_min_u32       v11, s22, v11
    v_add_nc_u32    v8, v10, v11
    v_mov_b32       v9, s12
    v_mov_b32       v10, 2
    v_mov_b32       v11, s20
    v_mov_b32       v6, 0
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s29, vcc_lo
    global_store_b128 v6, v[8:11], s[16:17]
    s_mov_b32       exec_lo, s29
.Lhdr_done:
    // ---- gather 2: in-order rescan, accepted column c goes to slot G(c) + min(T(c), rank) ----
    s_mov_b32       s25, s19
.Lsc_loop:
    s_cmp_ge_u32    s25, s24
    s_cbranch_scc1  .Lend
    s_cmp_ge_u32    s25, s12
    s_cbranch_scc1  .Lend
    LOAD4
    s_waitcnt       vmcnt(0)
    TILE_BEGIN .Ls_tile
    // masks G_k (greater) in s[32:35], T_k (tie) in s[36:39]
    .irp k, 0,1,2,3
      OKEY          v[8 + \k], v6
      VALID         s30, \k
      v_cmp_lt_u32  s[32 + \k], s20, v[8 + \k]
      s_and_b32     s[32 + \k], s[32 + \k], s30
      v_cmp_eq_u32  s[36 + \k], s20, v[8 + \k]
      s_and_b32     s[36 + \k], s[36 + \k], s30
    .endr
    s_waitcnt_depctr 0xfffe                     // gfx11 VALU mask-write hazard (masks read by mbcnt/cndmask)
    v_mbcnt_lo_u32_b32 v24, s32, s40            // greater before this lane in the tile + before the tile
    v_mbcnt_lo_u32_b32 v24, s33, v24
    v_mbcnt_lo_u32_b32 v24, s34, v24
    v_mbcnt_lo_u32_b32 v24, s35, v24
    v_mbcnt_lo_u32_b32 v25, s36, s41            // ties likewise
    v_mbcnt_lo_u32_b32 v25, s37, v25
    v_mbcnt_lo_u32_b32 v25, s38, v25
    v_mbcnt_lo_u32_b32 v25, s39, v25
    .irp k, 0,1,2,3
      v_min_u32     v26, s22, v25
      v_add_nc_u32  v26, v24, v26               // slot
      v_cmp_gt_u32  s30, s22, v25               // T < rank
      s_and_b32     s30, s30, s[36 + \k]
      s_or_b32      s30, s30, s[32 + \k]        // accepted
      s_add_u32     s28, s43, \k
      v_add_nc_u32  v27, s28, v3                // column c
      v_lshlrev_b32 v26, 2, v26
      s_and_saveexec_b32 s29, s30
      global_store_b32 v26, v27, s[16:17] offset:16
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

// ============================ mode 1: bitonic (argsort.cu) ============================
.Lbitonic:
    // ncols_pad = next pow2 >= ncols
    s_mov_b32       s18, 1
.Lpad:
    s_cmp_ge_u32    s18, s11
    s_cbranch_scc1  .Lpad_done
    s_lshl_b32      s18, s18, 1
    s_branch        .Lpad
.Lpad_done:
    // IDX[t] = t, VAL[t] = t < nv ? score[t] : -inf, FLAG[t] = 0
    v_mov_b32       v8, 0xff800000
    v_cmp_gt_u32    vcc_lo, s12, v0
    s_and_saveexec_b32 s29, vcc_lo
    v_lshlrev_b32   v6, 2, v0
    global_load_b32 v8, v6, s[14:15]
    s_mov_b32       exec_lo, s29
    v_lshlrev_b32   v6, 2, v0
    v_mov_b32       v9, 0
    s_waitcnt       vmcnt(0)
    ds_store_b32    v6, v0
    ds_store_b32    v6, v8 offset:B_VAL
    ds_store_b32    v6, v9 offset:B_FLAG
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_mov_b32       s19, 2                      // k
.Lbk:
    s_lshr_b32      s20, s19, 1                 // j
.Lbj:
    v_xor_b32       v7, s20, v0                 // ixj
    v_cmp_gt_u32    s30, v7, v0                 // ixj > col
    v_cmp_gt_u32    s31, s18, v0                // col < ncols_pad
    s_and_b32       s30, s30, s31
    s_and_saveexec_b32 s29, s30
    s_cbranch_execz .Lbj_skip
    v_lshlrev_b32   v6, 2, v0
    v_lshlrev_b32   v7, 2, v7
    ds_load_b32     v8, v6                      // dst[col]
    ds_load_b32     v9, v7                      // dst[ixj]
    ds_load_b32     v10, v6 offset:B_VAL
    ds_load_b32     v11, v7 offset:B_VAL
    v_and_b32       v12, s19, v0
    v_cmp_eq_u32    s34, 0, v12                 // (col & k) == 0
    s_waitcnt       lgkmcnt(0)
    // ascending half: swap if dst[col] >= ncols || (dst[ixj] < ncols && x[col] < x[ixj])
    v_cmp_le_u32    s35, s11, v8
    v_cmp_gt_u32    s36, s11, v9
    v_cmp_lt_f32    s37, v10, v11
    s_and_b32       s36, s36, s37
    s_or_b32        s35, s35, s36
    s_and_b32       s35, s35, s34
    // descending half: swap if dst[ixj] >= ncols || (dst[col] < ncols && x[col] > x[ixj])
    v_cmp_le_u32    s36, s11, v9
    v_cmp_gt_u32    s37, s11, v8
    v_cmp_gt_f32    s38, v10, v11
    s_and_b32       s37, s37, s38
    s_or_b32        s36, s36, s37
    s_andn2_b32     s36, s36, s34
    s_or_b32        s35, s35, s36
    s_and_b32       exec_lo, exec_lo, s35
    ds_store_b32    v6, v9
    ds_store_b32    v7, v8
    ds_store_b32    v6, v11 offset:B_VAL
    ds_store_b32    v7, v10 offset:B_VAL
.Lbj_skip:
    s_mov_b32       exec_lo, s29
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_lshr_b32      s20, s20, 1
    s_cmp_gt_u32    s20, 0
    s_cbranch_scc1  .Lbj
    s_lshl_b32      s19, s19, 1
    s_cmp_le_u32    s19, s18
    s_cbranch_scc1  .Lbk
    // the first min(ncols, 512) sorted entries; FLAG[index] = 1 for the live ones (index < nv)
    s_min_u32       s21, s11, 512
    v_cmp_gt_u32    vcc_lo, s21, v0
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lb_flag_done
    v_lshlrev_b32   v6, 2, v0
    ds_load_b32     v8, v6
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_u32    vcc_lo, s12, v8
    s_and_b32       exec_lo, exec_lo, vcc_lo
    v_lshlrev_b32   v8, 2, v8
    ds_store_b32    v8, v5 offset:B_FLAG
.Lb_flag_done:
    s_mov_b32       exec_lo, s29
    s_waitcnt       lgkmcnt(0)
    s_barrier
    // ascending compaction: wave w covers columns 32w .. 32w+31, one per lane
    v_lshlrev_b32   v6, 2, v0
    ds_load_b32     v8, v6 offset:B_FLAG
    s_waitcnt       lgkmcnt(0)
    v_cmp_ne_u32    s30, 0, v8
    s_bcnt1_i32_b32 s28, s30
    v_mov_b32       v9, s28
    s_lshl_b32      s28, s13, 2
    v_mov_b32       v6, s28
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s29, vcc_lo
    ds_store_b32    v6, v9 offset:B_WTOT
    s_mov_b32       exec_lo, s29
    s_waitcnt       lgkmcnt(0)
    s_barrier
    ds_load_b32     v8, v3 offset:B_WTOT
    s_waitcnt       lgkmcnt(0)
    v_mov_b32       v10, v8
    WSUM            v10, v33                    // n_live
    v_cmp_gt_u32    vcc_lo, s13, v1
    v_cndmask_b32   v8, 0, v8, vcc_lo
    WSUM            v8, v33                     // live columns before this wave
    v_mbcnt_lo_u32_b32 v8, s30, v8
    v_lshlrev_b32   v8, 2, v8
    s_and_saveexec_b32 s29, s30
    global_store_b32 v8, v0, s[16:17] offset:16
    s_mov_b32       exec_lo, s29
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lend
    v_mov_b32       v8, v10
    v_mov_b32       v9, s12
    v_mov_b32       v10, 1
    v_mov_b32       v11, 0
    v_mov_b32       v6, 0
    global_store_b128 v6, v[8:11], s[16:17]
.Lend:
    s_endpgm
.Lk_qsa_topk_end:
.size k_qsa_topk, .Lk_qsa_topk_end-k_qsa_topk

.rodata
.p2align 6
.amdhsa_kernel k_qsa_topk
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
