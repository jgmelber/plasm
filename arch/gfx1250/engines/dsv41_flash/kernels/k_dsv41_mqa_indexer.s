// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// k_dsv41_mqa_indexer: DSv4.1-Flash MQA indexer scorer (gfx1250 wave32), a persistent-tile replacement for
// k_dsv41_index_h32. Same records (Dsv41ScoreRecord) and the same per-score arithmetic in the same order, so
// scores and maxima are bit-identical. score[key] = sum over 32 heads of w_h * ReLU(q_h . k), one
// v_wmma_scale_f32_32x16x128_f4 per 16 keys; a tile is 64 keys (8 blocks), a record has up to 6 rows.
// Design (MQA_INDEXER.md has the numbers):
//   - a wave scores T = 1 << ushift consecutive tiles of one record; a WG of W = 1 << wshift waves shares one
//     LDS copy of the record's q / q_scale / weight rows (async loads, row r copied by wave r & (W - 1), one
//     barrier); row ends live in SGPRs;
//   - tile i+1's keys and tile i+2's descriptors are loaded while tile i is scored; tile 0's go out before the
//     barrier;
//   - rows are software-pipelined: row r+1's LDS operands load during row r (operand sets A / B), and the wait
//     for row r's score stores is deferred into row r+1;
//   - head sum: two subtiles at a time, 4 packed accumulator chains in flight (v104 / v106, v6 / v102);
//   - key addresses: the 4 key groups interleaved stage by stage, 32-bit offsets on scalar bases;
//   - tiles whose keys are all below every row end run an unmasked copy of the row loop;
//   - layer-20 block maxima are stored by every lane of the block (same value, same address): no exec switch.
// Kernargs (24 B, Dsv41MqaIndexerArgs): u64 records, u32 tile_shift, u32 tile_mask, u32 ushift, u32 wshift,
// with ushift + wshift <= tile_shift. Grid = (score_count << tile_shift) >> (ushift + wshift) WGs of
// 32 << wshift lanes. LDS 13824 B: q rows [0, 12288), q_scale rows [12288, 13056), weight rows [13056, 13824).
// Key offsets are 32-bit: each key pool (groups x 512 B) and scale pool (groups x 32 B) must be < 4 GB.
.text
.p2align 8
.globl k_dsv41_mqa_indexer
.type k_dsv41_mqa_indexer,@function

.set KA_SIZE, 24
.set NSGPR, 96
.set NVGPR, 224
.set LQS, 12288
.set LW, 13056

// --- descriptor loads for tile s7 into gid set \g and logical block set \b ---
.macro issue_gids g, b
    s_lshl_b32 s4, s7, 5
    s_load_b256 s[\g:\g+7], s[18:19], s4
    s_or_b32 s5, s24, s25
    s_cbranch_scc0 1f
    s_load_b256 s[\b:\b+7], s[24:25], s4
    s_branch 2f
1:
    s_lshl_b32 s5, s7, 3
    .irp i,0,1,2,3,4,5,6,7
    s_add_u32 s[\b+\i], s5, \i
    .endr
2:
.endm

// --- key loads for tile s7 from sets \g / \b into data \kd, scales \ks, logical ids \ids (needs kmcnt 0) ---
.macro issue_keys g, b, kd, ks, ids
    s_lshl_b32 s5, s7, 3
    s_add_u32 s4, s5, 8
    s_cmp_ge_u32 s28, s4
    s_cbranch_scc1 3f
    // Mark padded blocks even when the physical descriptor repeats group 0.
    .irp i,0,1,2,3,4,5,6,7
    s_add_u32 s4, s5, \i
    s_cmp_lt_u32 s4, s28
    s_cselect_b32 s[\b+\i], s[\b+\i], -1
    .endr
3:
    s_wait_xcnt 0
    // the 4 groups interleaved stage by stage (dependent VALU >= 4 apart), one compare, 32-bit offsets
    // with the scalar-base load form (key pool and scale pool < 4 GB): t = group id (low / high half-wave),
    // scale off = t * 32 + lane7 * 4 (v191), key off = t * 512 + lane7 * 64 + half * 16 (v5).
    v_cmp_lt_u32_e32 vcc_lo, 7, v1
    .irp j,0,1,2,3
    v_mov_b32_e32 v[168+4*\j], s[\g+1+2*\j]
    .endr
    .irp j,0,1,2,3
    v_mov_b32_e32 v[\ids+\j], s[\b+1+2*\j]
    .endr
    .irp j,0,1,2,3
    v_cndmask_b32_e32 v[168+4*\j], s[\g+2*\j], v[168+4*\j], vcc_lo
    .endr
    .irp j,0,1,2,3
    v_cndmask_b32_e32 v[\ids+\j], s[\b+2*\j], v[\ids+\j], vcc_lo
    .endr
    .irp j,0,1,2,3
    v_lshl_add_u32 v[169+4*\j], v[168+4*\j], 5, v191
    .endr
    .irp j,0,1,2,3
    v_lshl_add_u32 v[170+4*\j], v[168+4*\j], 9, v5
    .endr
    .irp j,0,1,2,3
    global_load_b32 v[\ks+\j], v[169+4*\j], s[16:17]
    .endr
    .irp j,0,1,2,3
    v_lshl_or_b32 v[\ids+\j], v[\ids+\j], 3, v2
    .endr
    .irp j,0,1,2,3
    global_load_b128 v[\kd+8*\j:\kd+8*\j+3], v[170+4*\j], s[14:15]
    global_load_b128 v[\kd+8*\j+4:\kd+8*\j+7], v[170+4*\j], s[14:15] offset:32
    .endr
    // Carry the logical index in the same lanes as the paired output.
    v_permlane16_swap_b32 v[\ids], v[\ids+1]
    v_permlane16_swap_b32 v[\ids+2], v[\ids+3]
.endm

// --- one row of the current tile: operands q (16), w (16), qs (1) already in flight from LDS;
//     row r+1's operands are loaded into (qn, wn, qsn) during this row's math (skipped on the last row) ---
.macro row_body q, w, qs, qn, wn, qsn, kd, ks, ids, m=1
    s_wait_dscnt 0
    s_cmp_eq_u32 s90, 1
    s_cbranch_scc1 1f
    ds_load_b128 v[\qn:\qn+3], v188 offset:2048
    ds_load_b128 v[\qn+4:\qn+7], v188 offset:2080
    ds_load_b128 v[\qn+8:\qn+11], v188 offset:3072
    ds_load_b128 v[\qn+12:\qn+15], v188 offset:3104
    ds_load_b32 v\qsn, v189 offset:LQS+128
    ds_load_b128 v[\wn:\wn+3], v190 offset:LW+128
    ds_load_b128 v[\wn+4:\wn+7], v190 offset:LW+144
    ds_load_b128 v[\wn+8:\wn+11], v190 offset:LW+192
    ds_load_b128 v[\wn+12:\wn+15], v190 offset:LW+208
1:
    v_wmma_scale_f32_32x16x128_f4 v[80:95], v[\q:\q+15], v[\kd:\kd+7], 0, v\qs, v[\ks]
    v_wmma_scale_f32_32x16x128_f4 v[112:127], v[\q:\q+15], v[\kd+8:\kd+15], 0, v\qs, v[\ks+1]
    // two subtiles at a time (j = p from v80, j = p + 1 from v112); each subtile's head sum keeps its own
    // order (products 0,4,8,12 and 2,6,10,14), the two subtiles' chains alternate: 4 packed accumulators in
    // flight (v104 / v106 and v6 / v102)
    .irp p,0,2
    .irp i,0,2,4,6,8,10,12,14
    v_dual_max_num_f32 v[80+\i], 0, v[80+\i] :: v_dual_max_num_f32 v[81+\i], 0, v[81+\i]
    .endr
    .irp i,0,2,4,6,8,10,12,14
    v_dual_max_num_f32 v[112+\i], 0, v[112+\i] :: v_dual_max_num_f32 v[113+\i], 0, v[113+\i]
    .endr
    v_pk_mul_f32 v[104:105], v[80:81], v[\w:\w+1]
    v_pk_mul_f32 v[6:7], v[112:113], v[\w:\w+1]
    v_pk_mul_f32 v[106:107], v[82:83], v[\w+2:\w+3]
    v_pk_mul_f32 v[102:103], v[114:115], v[\w+2:\w+3]
    .irp i,4,8,12
    v_pk_fma_f32 v[104:105], v[80+\i:81+\i], v[\w+\i:\w+\i+1], v[104:105]
    v_pk_fma_f32 v[6:7], v[112+\i:113+\i], v[\w+\i:\w+\i+1], v[6:7]
    v_pk_fma_f32 v[106:107], v[82+\i:83+\i], v[\w+\i+2:\w+\i+3], v[106:107]
    v_pk_fma_f32 v[102:103], v[114+\i:115+\i], v[\w+\i+2:\w+\i+3], v[102:103]
    .endr
    .if \p == 0
    v_wmma_scale_f32_32x16x128_f4 v[80:95], v[\q:\q+15], v[\kd+16:\kd+23], 0, v\qs, v[\ks+2]
    v_wmma_scale_f32_32x16x128_f4 v[112:127], v[\q:\q+15], v[\kd+24:\kd+31], 0, v\qs, v[\ks+3]
    .endif
    v_pk_add_f32 v[104:105], v[104:105], v[106:107]
    v_pk_add_f32 v[6:7], v[6:7], v[102:103]
    .if \p == 0
    // previous row's score stores read v108 / v110 and s[86:87]: wait for them here
    s_wait_xcnt 0
    s_add_u32 s86, s86, s27
    s_addc_u32 s87, s87, 0
    // maxima pointer advanced here too (after the wait), not right after the previous row's maxima stores
    s_add_u32 s88, s88, s29
    s_addc_u32 s89, s89, 0
    .endif
    v_add_f32_e32 v[108+\p], v104, v105
    v_add_f32_e32 v[109+\p], v6, v7
    .endr
    v_permlane16_swap_b32 v108, v109
    v_permlane16_swap_b32 v110, v111
    .if \m
    .irp j,0,2
    v_add_f32_e32 v[108+\j], v[108+\j], v[109+\j]
    v_cmp_gt_u32_e32 vcc_lo, s78, v[\ids+\j]
    v_cndmask_b32_e32 v[108+\j], s49, v[108+\j], vcc_lo
    global_store_b32 v9, v[108+\j], s[86:87] offset:(64*\j)
    .endr
    .else
    // m = 0: every key of this tile is visible to every row, no row-end mask
    v_add_f32_e32 v108, v108, v109
    v_add_f32_e32 v110, v110, v111
    global_store_b32 v9, v108, s[86:87]
    global_store_b32 v9, v110, s[86:87] offset:128
    .endif
    s_or_b32 s4, s30, s31
    s_cbranch_scc0 5f
    // layer-20 block maxima: the reduction runs in v109 / v111 (next written after the next row's xcnt wait) and every lane
    // stores: the 8 lanes of a block hold the same max and v11 gives them the same address, so no exec
    // change and no xcnt waits
    v_mov_b32_e32 v109, v108
    v_mov_b32_e32 v111, v110
    s_nop 0
    .irp bit,1,2,4
    v_max_f32_dpp v109, v109, v109 row_xmask:\bit row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v111, v111, v111 row_xmask:\bit row_mask:0xf bank_mask:0xf
    s_nop 0
    .endr
    global_store_b32 v11, v109, s[88:89]
    global_store_b32 v11, v111, s[88:89] offset:16
5:
    v_add_nc_u32_e32 v188, 2048, v188
    v_add_nc_u32_e32 v189, 128, v189
    v_add_nc_u32_e32 v190, 128, v190
    s_mov_b32 s78, s79
    s_mov_b32 s79, s80
    s_mov_b32 s80, s81
    s_mov_b32 s81, s82
    s_mov_b32 s82, s83
    s_sub_u32 s90, s90, 1
.endm

// --- all rows of tile s85 on key buffer (\kd, \ks, \ids); rows alternate operand sets A (v16 / v64 / v100)
//     and B (v192 / v208 / v101) ---
.macro score_rows kd, ks, ids
    // the previous tile's last-row stores still read s[86:87] (the last tile is not preceded by issue_keys)
    s_wait_xcnt 0
    s_lshl_b32 s4, s85, 8
    s_add_u32 s86, s20, s4
    s_addc_u32 s87, s21, 0
    // pre-decrement: every row advances s[86:87] by one row before its stores
    s_sub_u32 s86, s86, s27
    s_subb_u32 s87, s87, 0
    s_mov_b64 s[88:89], s[30:31]
    s_sub_u32 s88, s88, s29
    s_subb_u32 s89, s89, 0
    s_lshl_b32 s93, s85, 5
    // maxima store offset, constant over the tile
    v_lshrrev_b32_e32 v11, 3, v0
    v_lshlrev_b32_e32 v11, 2, v11
    v_add_nc_u32_e32 v11, s93, v11
    s_mov_b64 s[78:79], s[72:73]
    s_mov_b64 s[80:81], s[74:75]
    s_mov_b64 s[82:83], s[76:77]
    s_mov_b32 s90, s26
    v_mov_b32_e32 v188, v8
    v_mov_b32_e32 v189, v9
    v_mov_b32_e32 v190, v10
    ds_load_b128 v[16:19], v188
    ds_load_b128 v[20:23], v188 offset:32
    ds_load_b128 v[24:27], v188 offset:1024
    ds_load_b128 v[28:31], v188 offset:1056
    ds_load_b32 v100, v189 offset:LQS
    ds_load_b128 v[64:67], v190 offset:LW
    ds_load_b128 v[68:71], v190 offset:LW+16
    ds_load_b128 v[72:75], v190 offset:LW+64
    ds_load_b128 v[76:79], v190 offset:LW+80
    // if every key id of the tile is below the smallest row end (s91), no row needs the mask
    // (padded blocks carry id -1, so they always take the masked loop)
    v_cmp_gt_u32_e64 s92, s91, v[\ids]
    v_cmp_gt_u32_e64 s4, s91, v[\ids+2]
    s_wait_alu depctr_va_sdst(0)
    s_and_b32 s92, s92, s4
    s_cmp_eq_u32 s92, -1
    s_cbranch_scc1 7f
4:
    row_body 16, 64, 100, 192, 208, 101, \kd, \ks, \ids
    s_cmp_eq_u32 s90, 0
    s_cbranch_scc1 6f
    row_body 192, 208, 101, 16, 64, 100, \kd, \ks, \ids
    s_cmp_lg_u32 s90, 0
    s_cbranch_scc1 4b
    s_branch 6f
7:
    row_body 16, 64, 100, 192, 208, 101, \kd, \ks, \ids, 0
    s_cmp_eq_u32 s90, 0
    s_cbranch_scc1 6f
    row_body 192, 208, 101, 16, 64, 100, \kd, \ks, \ids, 0
    s_cmp_lg_u32 s90, 0
    s_cbranch_scc1 7b
6:
.endm

k_dsv41_mqa_indexer:
    s_mov_b64 s[52:53], 0
    v_nop
    global_prefetch_b8 v0, s[52:53] scope:SCOPE_SE
    s_load_b128 s[4:7], s[0:1], 0
    s_load_b64 s[52:53], s[0:1], 16
    s_mov_b32 s2, ttmp9
    // W = 1 << wshift waves a WG share one LDS copy of the record's rows; wave w scores tiles w*T .. w*T+T-1
    v_lshrrev_b32_e32 v191, 5, v0
    v_readfirstlane_b32 s94, v191
    v_and_b32_e32 v0, 31, v0
    v_and_b32_e32 v1, 15, v0
    v_and_b32_e32 v2, 7, v0
    v_lshrrev_b32_e32 v3, 4, v0
    v_lshlrev_b32_e32 v8, 6, v1
    v_lshlrev_b32_e32 v4, 4, v3
    v_add_nc_u32_e32 v8, v4, v8
    v_lshlrev_b32_e32 v9, 2, v0
    v_lshlrev_b32_e32 v10, 5, v3
    v_lshlrev_b32_e32 v184, 4, v0
    v_add_nc_u32_e32 v185, LQS, v9
    v_add_nc_u32_e32 v186, LW, v9
    // per-lane key offsets: v191 = lane7 * 4 (scales), v5 = lane7 * 64 + half * 16 (keys)
    v_lshlrev_b32_e32 v191, 2, v2
    v_lshl_add_u32 v5, v2, 6, v4
    s_wait_kmcnt 0
    s_add_u32 s95, s52, s53
    s_lshl_b32 s50, s2, s95
    s_lshl_b32 s3, s94, s52
    s_add_u32 s50, s50, s3
    s_lshr_b32 s3, s50, s6
    s_and_b32 s85, s50, s7
    s_mul_i32 s3, s3, 96
    s_add_u32 s4, s4, s3
    s_addc_u32 s5, s5, 0
    s_load_b256 s[8:15], s[4:5], 0
    s_load_b256 s[16:23], s[4:5], 32
    s_load_b256 s[24:31], s[4:5], 64
    s_mov_b32 s84, 1
    s_lshl_b32 s84, s84, s52
    s_lshl_b32 s51, s85, 3
    s_mov_b32 s49, 0xff800000
    s_mov_b32 s95, 1
    s_lshl_b32 s95, s95, s53
    s_sub_u32 s95, s95, 1
    s_wait_kmcnt 0
    s_wait_xcnt 0
    // rows is uniform over the WG, so this exit is taken by every wave (before the barrier)
    s_cmp_eq_u32 s26, 0
    s_cbranch_scc1 .Ldone
    // tile 0/1 descriptors go out with the row_end loads, tile 0 keys right after the row copy (before the barrier)
    s_cmp_ge_u32 s51, s28
    s_cbranch_scc1 14f
    s_add_u32 s4, s28, 7
    s_lshr_b32 s4, s4, 3
    s_sub_u32 s4, s4, s85
    s_min_u32 s84, s84, s4
    s_mov_b32 s7, s85
    issue_gids 40, 32
    s_cmp_gt_u32 s84, 1
    s_cbranch_scc0 14f
    s_add_u32 s7, s85, 1
    issue_gids 64, 56
14:
    .irp r,0,1,2,3,4,5
    s_cmp_le_u32 s26, \r
    s_cbranch_scc1 6f
    s_load_b32 s[72+\r], s[22:23], (4*\r)
    .endr
6:
    // rows -> LDS: row r is copied by wave r & (W - 1)
    .irp r,0,1,2,3,4,5
    s_cmp_le_u32 s26, \r
    s_cbranch_scc1 8f
    s_and_b32 s3, \r, s95
    s_cmp_lg_u32 s3, s94
    s_cbranch_scc1 9f
    .irp c,0,1,2,3
    global_load_async_to_lds_b128 v184, v184, s[8:9] offset:(2048*\r+512*\c)
    .endr
    global_load_async_to_lds_b32 v185, v9, s[10:11] offset:(128*\r)
    global_load_async_to_lds_b32 v186, v9, s[12:13] offset:(128*\r)
9:
    .endr
8:
    s_cmp_ge_u32 s51, s28
    s_cbranch_scc1 15f
    s_wait_kmcnt 0
    s_mov_b32 s7, s85
    issue_keys 40, 32, 32, 96, 12
15:
    s_wait_asynccnt 0
    s_barrier_signal -1
    s_barrier_wait -1
    // per-wave exit only after the barrier
    s_cmp_ge_u32 s51, s28
    s_cbranch_scc1 .Ldone
    // s91 = smallest row end over the record's rows (row ends loaded above)
    s_wait_kmcnt 0
    s_mov_b32 s91, s72
    .irp r,1,2,3,4,5
    s_cmp_gt_u32 s26, \r
    s_cselect_b32 s4, s[72+\r], s91
    s_min_u32 s91, s91, s4
    .endr

.LtileA:
    s_cmp_gt_u32 s84, 1
    s_cbranch_scc0 .LA_last
    s_wait_kmcnt 0
    s_add_u32 s7, s85, 1
    issue_keys 64, 56, 128, 160, 164
    s_cmp_gt_u32 s84, 2
    s_cbranch_scc0 .LA_wait
    s_add_u32 s7, s85, 2
    issue_gids 40, 32
.LA_wait:
    s_wait_loadcnt 12
    s_branch .LA_rows
.LA_last:
    s_wait_loadcnt 0
.LA_rows:
    score_rows 32, 96, 12
    s_add_u32 s85, s85, 1
    s_sub_u32 s84, s84, 1
    s_cmp_eq_u32 s84, 0
    s_cbranch_scc1 .Ldone

    s_cmp_gt_u32 s84, 1
    s_cbranch_scc0 .LB_last
    s_wait_kmcnt 0
    s_add_u32 s7, s85, 1
    issue_keys 40, 32, 32, 96, 12
    s_cmp_gt_u32 s84, 2
    s_cbranch_scc0 .LB_wait
    s_add_u32 s7, s85, 2
    issue_gids 64, 56
.LB_wait:
    s_wait_loadcnt 12
    s_branch .LB_rows
.LB_last:
    s_wait_loadcnt 0
.LB_rows:
    score_rows 128, 160, 164
    s_add_u32 s85, s85, 1
    s_sub_u32 s84, s84, 1
    s_cmp_eq_u32 s84, 0
    s_cbranch_scc0 .LtileA
.Ldone:
    s_endpgm
.size k_dsv41_mqa_indexer,.-k_dsv41_mqa_indexer

.Lend_score:
.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel k_dsv41_mqa_indexer
    .amdhsa_group_segment_fixed_size 13824
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size KA_SIZE
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_wavefront_size32 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr NVGPR
    .amdhsa_next_free_sgpr NSGPR
    .amdhsa_reserve_vcc 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
    .amdhsa_inst_pref_size instprefsize(.Lend_score-k_dsv41_mqa_indexer)
.end_amdhsa_kernel
