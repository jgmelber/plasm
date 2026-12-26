// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/dec_router_dedup.s - decode MoE router for n_tok tokens (softmax, top-8,
// renormalize) and, optionally, the expert deduplication of all n_tok * 8 picks, in ONE dispatch.
//
// HAND-WRITTEN: no generator (every other dec_*.s comes from gen_dec.py, gen_moedn.py or gen_q8hc.py and is
// checked against it by build_dec.sh).
//
// Replaces k_moe_router (one 256-thread WG per token, LDS tree reductions with 8 barriers per reduction)
// followed by k_moe_dedup_b6 (one lane walking the picks serially through LDS) on the decode path.
// Same arithmetic, bit for bit: one wave per token holds the 256 logits as v10..v17 = logit[lane + 32*j];
// every reduction keeps the original tree (node i combines node i + s for s = 128, 64, ..., 1): s = 128, 64,
// 32 are the in-lane pairs (j, j+4), (j, j+2), (0, 1); s = 16 .. 1 are the xor-16/8/4/2/1 lane partners
// (lane l < s meets lane l + s), and the result is lane 0's. The argmax keeps its own entry unless the
// partner is strictly greater, as the original, so ties resolve identically. The deduplication gives the
// same tables as k_moe_dedup_b6: unique experts in order of first appearance over i = tok*8 + slot, mask
// bit tok, slot nibble (slot << 4*tok), entries count..47 = (0xFFFFFFFF, 0, 0).
//
// Kernarg (56 B): +0x00 topk_ids u32[n_tok][8], +0x08 topk_w f32[n_tok][8], +0x10 logits f32[n_tok][256],
//   +0x18 uniq_ids u32[48] (0 = no dedup), +0x20 uniq_mask u32[48], +0x28 uniq_slots u32[48],
//   +0x30 u32 n_tok (1..4)
// Launch: block_x = grid_x = n_tok * 32 (one workgroup), lds 128.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_dec_router_dedup
.p2align 8
.type k_dec_router_dedup,@function
k_dec_router_dedup:
    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] ids, s[6:7] w, s[8:9] logits, s[10:11] uniq_ids
    s_load_b128     s[12:15], s[0:1], 0x20      // s[12:13] uniq_mask, s[14:15] uniq_slots
    s_load_b32      s16, s[0:1], 0x30           // n_tok
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s3, v2                  // t = wave = token
    v_and_b32       v1, 31, v0                  // lane
    v_lshlrev_b32   v2, 2, v1                   // lane*4
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s17, s3, 10                 // t*1024
    s_add_u32       s8, s8, s17
    s_addc_u32      s9, s9, 0
    global_load_b32 v10, v2, s[8:9]
    global_load_b32 v11, v2, s[8:9] offset:128
    global_load_b32 v12, v2, s[8:9] offset:256
    global_load_b32 v13, v2, s[8:9] offset:384
    global_load_b32 v14, v2, s[8:9] offset:512
    global_load_b32 v15, v2, s[8:9] offset:640
    global_load_b32 v16, v2, s[8:9] offset:768
    global_load_b32 v17, v2, s[8:9] offset:896
    s_lshl_b32      s17, s3, 5                  // t*32
    s_add_u32       s4, s4, s17
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s17
    s_addc_u32      s7, s7, 0
    v_mov_b32       v50, v1                     // idx_j = lane + 32*j
    v_add_nc_u32    v51, 32, v1
    v_add_nc_u32    v52, 64, v1
    v_add_nc_u32    v53, 0x60, v1
    v_add_nc_u32    v54, 0x80, v1
    v_add_nc_u32    v55, 0xa0, v1
    v_add_nc_u32    v56, 0xc0, v1
    v_add_nc_u32    v57, 0xe0, v1
    s_waitcnt       vmcnt(0)

    // 1. max (exact in any order)
    v_max_f32       v3, v10, v14
    v_max_f32       v4, v11, v15
    v_max_f32       v5, v12, v16
    v_max_f32       v6, v13, v17
    v_max_f32       v3, v3, v5
    v_max_f32       v4, v4, v6
    v_max_f32       v3, v3, v4
    v_permlanex16_b32 v4, v3, s38, s39
    v_max_f32       v3, v3, v4
    v_max_f32_dpp   v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf   // max in every lane

    // 2. e = exp2((x - max) * log2(e))
    v_sub_f32       v10, v10, v3
    v_sub_f32       v11, v11, v3
    v_sub_f32       v12, v12, v3
    v_sub_f32       v13, v13, v3
    v_sub_f32       v14, v14, v3
    v_sub_f32       v15, v15, v3
    v_sub_f32       v16, v16, v3
    v_sub_f32       v17, v17, v3
    v_mul_f32       v10, 0x3fb8aa3b, v10
    v_mul_f32       v11, 0x3fb8aa3b, v11
    v_mul_f32       v12, 0x3fb8aa3b, v12
    v_mul_f32       v13, 0x3fb8aa3b, v13
    v_mul_f32       v14, 0x3fb8aa3b, v14
    v_mul_f32       v15, 0x3fb8aa3b, v15
    v_mul_f32       v16, 0x3fb8aa3b, v16
    v_mul_f32       v17, 0x3fb8aa3b, v17
    v_exp_f32       v10, v10
    v_exp_f32       v11, v11
    v_exp_f32       v12, v12
    v_exp_f32       v13, v13
    v_exp_f32       v14, v14
    v_exp_f32       v15, v15
    v_exp_f32       v16, v16
    v_exp_f32       v17, v17

    // 3. sum, original tree order: s=128 (j, j+4), s=64 (j, j+2), s=32 (0, 1), then lanes 16, 8, 4, 2, 1
    v_add_f32       v4, v10, v14
    v_add_f32       v5, v11, v15
    v_add_f32       v6, v12, v16
    v_add_f32       v7, v13, v17
    v_add_f32       v4, v4, v6
    v_add_f32       v5, v5, v7
    v_add_f32       v4, v4, v5
    v_permlanex16_b32 v5, v4, s38, s39
    v_add_f32       v4, v4, v5
    v_add_f32_dpp   v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_readlane_b32  s20, v4, 0                  // sum (lane 0 = the tree root)
    v_mov_b32       v5, s20
    v_rcp_f32       v5, v5
    v_mul_f32       v10, v10, v5                // prob = e * rcp(sum)
    v_mul_f32       v11, v11, v5
    v_mul_f32       v12, v12, v5
    v_mul_f32       v13, v13, v5
    v_mul_f32       v14, v14, v5
    v_mul_f32       v15, v15, v5
    v_mul_f32       v16, v16, v5
    v_mul_f32       v17, v17, v5

    // 4. top-8: argmax tree (keep own unless partner strictly greater), record, mask with -1.0
    v_mov_b32       v20, 0                      // lane k: id_k
    v_mov_b32       v21, 0                      // lane k: p_k
    v_mov_b32       v22, 0                      // w_sum (uniform)
    s_mov_b32       s19, 0                      // k
.Ltopk:
    v_cmp_gt_f32    vcc_lo, v14, v10
    v_cndmask_b32   v30, v10, v14, vcc_lo
    v_cndmask_b32   v40, v50, v54, vcc_lo
    v_cmp_gt_f32    vcc_lo, v15, v11
    v_cndmask_b32   v31, v11, v15, vcc_lo
    v_cndmask_b32   v41, v51, v55, vcc_lo
    v_cmp_gt_f32    vcc_lo, v16, v12
    v_cndmask_b32   v32, v12, v16, vcc_lo
    v_cndmask_b32   v42, v52, v56, vcc_lo
    v_cmp_gt_f32    vcc_lo, v17, v13
    v_cndmask_b32   v33, v13, v17, vcc_lo
    v_cndmask_b32   v43, v53, v57, vcc_lo
    v_cmp_gt_f32    vcc_lo, v32, v30
    v_cndmask_b32   v30, v30, v32, vcc_lo
    v_cndmask_b32   v40, v40, v42, vcc_lo
    v_cmp_gt_f32    vcc_lo, v33, v31
    v_cndmask_b32   v31, v31, v33, vcc_lo
    v_cndmask_b32   v41, v41, v43, vcc_lo
    v_cmp_gt_f32    vcc_lo, v31, v30
    v_cndmask_b32   v30, v30, v31, vcc_lo
    v_cndmask_b32   v40, v40, v41, vcc_lo
    v_permlanex16_b32 v34, v30, s38, s39
    v_permlanex16_b32 v44, v40, s38, s39
    v_cmp_gt_f32    vcc_lo, v34, v30
    v_cndmask_b32   v30, v30, v34, vcc_lo
    v_cndmask_b32   v40, v40, v44, vcc_lo
    v_mov_b32_dpp   v34, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp   v44, v40 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_cmp_gt_f32    vcc_lo, v34, v30
    v_cndmask_b32   v30, v30, v34, vcc_lo
    v_cndmask_b32   v40, v40, v44, vcc_lo
    v_mov_b32_dpp   v34, v30 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp   v44, v40 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_cmp_gt_f32    vcc_lo, v34, v30
    v_cndmask_b32   v30, v30, v34, vcc_lo
    v_cndmask_b32   v40, v40, v44, vcc_lo
    v_mov_b32_dpp   v34, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp   v44, v40 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_f32    vcc_lo, v34, v30
    v_cndmask_b32   v30, v30, v34, vcc_lo
    v_cndmask_b32   v40, v40, v44, vcc_lo
    v_mov_b32_dpp   v34, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp   v44, v40 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_f32    vcc_lo, v34, v30
    v_cndmask_b32   v30, v30, v34, vcc_lo
    v_cndmask_b32   v40, v40, v44, vcc_lo
    v_readlane_b32  s20, v30, 0                 // best p
    v_readlane_b32  s21, v40, 0                 // best id
    v_writelane_b32 v20, s21, s19
    v_writelane_b32 v21, s20, s19
    v_add_f32       v22, s20, v22               // w_sum += p (k order, as the original thread 0)
    v_cmp_eq_u32    vcc_lo, s21, v50
    v_cndmask_b32_e64 v10, v10, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v51
    v_cndmask_b32_e64 v11, v11, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v52
    v_cndmask_b32_e64 v12, v12, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v53
    v_cndmask_b32_e64 v13, v13, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v54
    v_cndmask_b32_e64 v14, v14, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v55
    v_cndmask_b32_e64 v15, v15, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v56
    v_cndmask_b32_e64 v16, v16, -1.0, vcc_lo
    v_cmp_eq_u32    vcc_lo, s21, v57
    v_cndmask_b32_e64 v17, v17, -1.0, vcc_lo
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, 8
    s_cbranch_scc1  .Ltopk

    // 5. w_k = p_k * rcp(w_sum); lanes 0..7 store ids, weights and the LDS copy of the ids
    v_rcp_f32       v23, v22
    v_mul_f32       v21, v21, v23
    s_lshl_b32      s17, s3, 5
    v_add_nc_u32    v3, s17, v2                 // LDS t*32 + lane*4
    v_cmp_gt_u32    vcc_lo, 8, v1
    s_and_saveexec_b32 s18, vcc_lo
    global_store_b32 v2, v20, s[4:5]
    global_store_b32 v2, v21, s[6:7]
    ds_store_b32    v3, v20
    s_mov_b32       exec_lo, s18
    s_or_b32        s17, s10, s11
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Lexit                      // no dedup (uniform for the workgroup)
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_cmp_lg_u32    s3, 0
    s_cbranch_scc1  .Lexit

    // 6. dedup (wave 0): lane i < n = n_tok*8 holds pick i
    s_lshl_b32      s17, s16, 3                 // n
    v_cmp_gt_u32    vcc_lo, s17, v1
    s_and_saveexec_b32 s18, vcc_lo
    ds_load_b32     v5, v2
    v_mov_b32       v6, 64                      // first occurrence (min k with id_k == id)
    v_mov_b32       v7, 0                       // token mask
    v_mov_b32       v8, 0                       // slot nibbles
    s_waitcnt       lgkmcnt(0)
    s_add_u32       s18, s17, -1                // k = n-1 .. 0
.Ldk:
    v_readlane_b32  s20, v5, s18
    s_lshr_b32      s21, s18, 3                 // tok
    s_lshl_b32      s22, 1, s21                 // 1 << tok
    s_and_b32       s23, s18, 7                 // slot
    s_lshl_b32      s24, s21, 2
    s_lshl_b32      s23, s23, s24               // slot << 4*tok
    v_cmp_eq_u32    vcc_lo, s20, v5
    v_cndmask_b32_e64 v6, v6, s18, vcc_lo
    v_cndmask_b32_e64 v9, 0, s22, vcc_lo
    v_or_b32        v7, v7, v9
    v_cndmask_b32_e64 v9, 0, s23, vcc_lo
    v_or_b32        v8, v8, v9
    s_sub_u32       s18, s18, 1
    s_cmp_lt_i32    s18, 0
    s_cbranch_scc0  .Ldk
    v_cmp_eq_u32    vcc_lo, v6, v1              // first occurrence lanes (active lanes only)
    s_mov_b32       s25, vcc_lo
    s_bcnt1_i32_b32 s26, s25                    // count
    v_mbcnt_lo_u32_b32 v9, s25, 0               // rank among first occurrences
    v_lshlrev_b32   v9, 2, v9
    s_mov_b32       exec_lo, s25
    global_store_b32 v9, v5, s[10:11]
    global_store_b32 v9, v7, s[12:13]
    global_store_b32 v9, v8, s[14:15]
    s_mov_b32       exec_lo, -1
    v_mov_b32       v5, -1
    v_mov_b32       v7, 0
    v_cmp_le_u32    vcc_lo, s26, v1             // entries count..31
    s_and_saveexec_b32 s18, vcc_lo
    global_store_b32 v2, v5, s[10:11]
    global_store_b32 v2, v7, s[12:13]
    global_store_b32 v2, v7, s[14:15]
    s_mov_b32       exec_lo, -1
    v_cmp_gt_u32    vcc_lo, 16, v1              // entries 32..47
    s_and_saveexec_b32 s18, vcc_lo
    global_store_b32 v2, v5, s[10:11] offset:128
    global_store_b32 v2, v7, s[12:13] offset:128
    global_store_b32 v2, v7, s[14:15] offset:128
.Lexit:
    s_endpgm
.Lk_dec_router_dedup_end:
.size k_dec_router_dedup, .Lk_dec_router_dedup_end-k_dec_router_dedup

.rodata
.p2align 6
.amdhsa_kernel k_dec_router_dedup
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 56
    .amdhsa_group_segment_fixed_size 128
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 48
.end_amdhsa_kernel
