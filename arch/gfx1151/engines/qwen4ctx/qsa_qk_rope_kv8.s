// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_qk_rope_kv8.s - k_qsa_qk_rope_kv8 (gfx1151, translated to gfx1201). (see qsa_attn_kv8.s)
// Per-head QK-RMSNorm + partial RoPE (rotary_dim=64, HD=256) + Sushi 8.5-bit KV8 store.
// Grid: (B_tok, 1, 1), block: (32, 1, 1); group_size=64 (4 groups/head, 16 B SB/pos).
// Layout: q_u8[pos,256] (256 B/pos), sb[pos,4] (fp16 scale, bias pairs).

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.include "qsa_rope.inc"

// Quantize 4 contiguous f32 elements per lane (16 lanes x 4 = 64 elements per half-wave group)
// -> packed u8x4 in qdst, packed {f16 scale, f16 bias} in sbdst.
.macro KV8_QUANT4_V x0, x1, x2, x3, qdst, sbdst, t0, t1, t2, t3
    v_min_f32       \t0, \x0, \x1
    v_min_f32       \t2, \x2, \x3
    v_min_f32       \t0, \t0, \t2
    v_max_f32       \t1, \x0, \x1
    v_max_f32       \t2, \x2, \x3
    v_max_f32       \t1, \t1, \t2
    // 16-lane min/max within each half-wave (lanes 0..15 and 16..31 stay independent)
    v_min_f32_dpp   \t0, \t0, \t0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:8 row_mask:0xf bank_mask:0xf
    // Round bias = f16(mn), scale = f16((mx - mn) / 255.0f), quantize using rounded f16 values
    v_sub_f32       \t1, \t1, \t0
    v_mul_f32       \t1, 0x3b808081, \t1          // 1/255.0f
    v_cvt_f16_f32   \t2, \t1                      // scale_f16
    v_cvt_f16_f32   \t3, \t0                      // bias_f16
    v_pack_b32_f16  \sbdst, \t2, \t3              // lo16=scale_f16, hi16=bias_f16
    v_cvt_f32_f16   \t1, \t2                      // scale_r
    v_cvt_f32_f16   \t0, \t3                      // bias_r
    v_rcp_f32       \t2, \t1
    v_cmp_lt_f32_e32 vcc_lo, 0, \t1
    v_cndmask_b32_e32 \t2, 0, \t2, vcc_lo         // inv_scale (0 on constant/underflow)
    // Pack 4 x u8 into qdst
    v_sub_f32       \t3, \x0, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \qdst, \t3
    v_sub_f32       \t3, \x1, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \t3, \t3
    v_lshlrev_b32   \t3, 8, \t3
    v_or_b32        \qdst, \qdst, \t3
    v_sub_f32       \t3, \x2, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \t3, \t3
    v_lshlrev_b32   \t3, 16, \t3
    v_or_b32        \qdst, \qdst, \t3
    v_sub_f32       \t3, \x3, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \t3, \t3
    v_lshlrev_b32   \t3, 24, \t3
    v_or_b32        \qdst, \qdst, \t3
.endm

// Quantize 2 strided f32 elements per lane (32 lanes x 2 = 64 elements = 1 group) (see pfgen.py)
// -> store q_K_u8 at off0 and off1, packed {f16 scale, f16 bias} in sbdst.
.macro KV8_QUANT2_K x0, x1, sbdst, off0, off1, t0, t1, t2, t3
    v_min_f32       \t0, \x0, \x1
    v_max_f32       \t1, \x0, \x1
    v_permlanex16_b32 \t2, \t0, s38, s39
    v_min_f32       \t0, \t0, \t2
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_min_f32_dpp   \t0, \t0, \t0 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \t2, \t1, s38, s39
    v_max_f32       \t1, \t1, \t2
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \t1, \t1, \t1 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_sub_f32       \t1, \t1, \t0
    v_mul_f32       \t1, 0x3b808081, \t1
    v_cvt_f16_f32   \t2, \t1                      // scale_f16
    v_cvt_f16_f32   \t3, \t0                      // bias_f16
    v_pack_b32_f16  \sbdst, \t2, \t3
    v_cvt_f32_f16   \t1, \t2                      // scale_r
    v_cvt_f32_f16   \t0, \t3                      // bias_r
    v_rcp_f32       \t2, \t1
    v_cmp_lt_f32_e32 vcc_lo, 0, \t1
    v_cndmask_b32_e32 \t2, 0, \t2, vcc_lo
    v_sub_f32       \t3, \x0, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \t3, \t3
    global_store_b8 v0, \t3, s[32:33] offset:\off0
    v_sub_f32       \t3, \x1, \t0
    v_mul_f32       \t3, \t3, \t2
    v_rndne_f32     \t3, \t3
    v_max_f32       \t3, 0, \t3
    v_min_f32       \t3, 0x437f0000, \t3
    v_cvt_u32_f32   \t3, \t3
    global_store_b8 v0, \t3, s[32:33] offset:\off1
.endm

.text
.globl k_qsa_qk_rope_kv8
.p2align 8
.type k_qsa_qk_rope_kv8,@function
k_qsa_qk_rope_kv8:
    s_load_b512     s[4:19], s[0:1], 0x0          // Q_out, gate_out, Qfull, K_in, V_in, K_cache, V_cache, q_norm
    s_load_b128     s[20:23], s[0:1], 0x40        // k_norm, p0, nrows
    s_getpc_b64     s[36:37]
.Lpc:
    s_add_u32       s36, s36, .Ltab-.Lpc
    s_addc_u32      s37, s37, 0
    s_mov_b32       s30, 0x6dc9c883               // f64 1/(2 pi)
    s_mov_b32       s31, 0x3fc45f30
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_lshlrev_b32   v1, 2, v0                     // l*4
    v_lshlrev_b32   v2, 4, v0                     // l*16
    global_load_b32 v3, v1, s[36:37]              // freq[l]
    s_mul_hi_u32    s24, s2, 238609295
    s_mul_i32       s25, s24, 18
    s_sub_u32       s25, s2, s25
    s_waitcnt       lgkmcnt(0)
    s_cmp_ge_u32    s24, s23
    s_cbranch_scc1  .Lend
    s_add_u32       s26, s22, s24                 // pos = p0 + row
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lkv

    // ---- Q head h: src = Qfull + row*32768 + h*2048, dst = Q_out + row*16384 + h*1024 ----
    s_mul_i32       s40, s24, 32768
    s_lshl_b32      s41, s25, 11
    s_add_u32       s40, s40, s41
    s_add_u32       s28, s8, s40
    s_addc_u32      s29, s9, 0
    s_mul_i32       s40, s24, 16384
    s_lshl_b32      s41, s25, 10
    s_add_u32       s40, s40, s41
    s_add_u32       s32, s4, s40                  // Q_out row/head
    s_addc_u32      s33, s5, 0
    s_add_u32       s42, s6, s40                  // gate_out row/head
    s_addc_u32      s43, s7, 0
    s_mov_b64       s[34:35], s[18:19]            // q_norm
    global_load_b128 v[24:27], v2, s[28:29] offset:1024
    global_load_b128 v[28:31], v2, s[28:29] offset:1536
    s_branch        .Lnorm

.Lkv:
    // ---- KV head kvh = h-16: src = K_in/V_in + row*2048 + kvh*1024 (F32) ----
    s_sub_u32       s41, s25, 16                  // kvh (0 or 1)
    s_lshl_b32      s46, s41, 10
    s_lshl_b32      s40, s24, 11
    s_add_u32       s40, s40, s46
    s_add_u32       s28, s10, s40
    s_addc_u32      s29, s11, 0
    s_add_u32       s44, s12, s40                 // V_in row/head
    s_addc_u32      s45, s13, 0
    // Derive sb_off64 = Q4_MAX_SEQ * 512 from V_cache - K_cache = Q4_MAX_SEQ * 544
    s_sub_u32       s46, s16, s14
    s_subb_u32      s47, s17, s15
    s_lshr_b32      s46, s46, 5
    s_lshl_b32      s47, s47, 27
    s_or_b32        s46, s46, s47                 // Q4_MAX_SEQ * 17
    s_mul_i32       s46, s46, 0xf0f0f0f1          // Q4_MAX_SEQ (exact: 17 * 0xF0F0F0F1 == 1 mod 2^32)
    s_lshl_b32      s48, s46, 9                   // sb_off_lo = Q4_MAX_SEQ * 512
    s_lshr_b32      s49, s46, 23                  // sb_off_hi
    // q_u8 dst: K_cache/V_cache + pos*512 + kvh*256 (64-bit safe)
    s_lshl_b32      s40, s26, 9
    s_lshr_b32      s47, s26, 23
    s_lshl_b32      s46, s41, 8                   // kvh*256
    s_add_u32       s40, s40, s46
    s_addc_u32      s47, s47, 0
    s_add_u32       s32, s14, s40                 // K_q_ptr
    s_addc_u32      s33, s15, s47
    s_add_u32       s42, s16, s40                 // V_q_ptr
    s_addc_u32      s43, s17, s47
    // sb_f16 dst: K_cache/V_cache + sb_off64 + pos*32 + kvh*16 (64-bit safe)
    s_lshl_b32      s40, s26, 5
    s_lshr_b32      s47, s26, 27
    s_lshl_b32      s46, s41, 4                   // kvh*16
    s_add_u32       s40, s40, s46
    s_addc_u32      s47, s47, 0
    s_add_u32       s40, s40, s48
    s_addc_u32      s47, s47, s49
    s_add_u32       s50, s14, s40                 // K_sb_ptr
    s_addc_u32      s51, s15, s47
    s_add_u32       s52, s16, s40                 // V_sb_ptr
    s_addc_u32      s53, s17, s47
    s_mov_b64       s[34:35], s[20:21]            // k_norm
    global_load_b128 v[24:27], v2, s[44:45]
    global_load_b128 v[28:31], v2, s[44:45] offset:512

.Lnorm:
    global_load_b32 v8,  v1, s[28:29]
    global_load_b32 v9,  v1, s[28:29] offset:128
    global_load_b32 v10, v1, s[28:29] offset:256
    global_load_b32 v11, v1, s[28:29] offset:384
    global_load_b32 v12, v1, s[28:29] offset:512
    global_load_b32 v13, v1, s[28:29] offset:640
    global_load_b32 v14, v1, s[28:29] offset:768
    global_load_b32 v15, v1, s[28:29] offset:896
    global_load_b32 v16, v1, s[34:35]
    global_load_b32 v17, v1, s[34:35] offset:128
    global_load_b32 v18, v1, s[34:35] offset:256
    global_load_b32 v19, v1, s[34:35] offset:384
    global_load_b32 v20, v1, s[34:35] offset:512
    global_load_b32 v21, v1, s[34:35] offset:640
    global_load_b32 v22, v1, s[34:35] offset:768
    global_load_b32 v23, v1, s[34:35] offset:896
    s_waitcnt       vmcnt(0)
    // Pass-through: F32 gate for Q heads, KV8 affine quant for V on KV heads
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_v_kv8
    global_store_b128 v2, v[24:27], s[42:43]
    global_store_b128 v2, v[28:31], s[42:43] offset:512
    s_branch        .Ldo_rms

.Lst_v_kv8:
    // Group 0 (lanes 0..15) & Group 1 (lanes 16..31) from v[24:27] -> q_u8x4 in v24, sb in v32 (disjoint from v25..27)
    KV8_QUANT4_V    v24, v25, v26, v27, v24, v32, v4, v5, v6, v7
    // Group 2 (lanes 0..15) & Group 3 (lanes 16..31) from v[28:31] -> q_u8x4 in v28, sb in v33 (disjoint from v29..31)
    KV8_QUANT4_V    v28, v29, v30, v31, v28, v33, v4, v5, v6, v7
    global_store_b32 v1, v24, s[42:43]
    global_store_b32 v1, v28, s[42:43] offset:128
    // Lane 0 writes sb_0 (+0) & sb_2 (+8); Lane 16 writes sb_1 (+4) & sb_3 (+12)
    v_and_b32       v25, 15, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v25
    v_lshrrev_b32   v25, 4, v0
    v_lshlrev_b32   v25, 2, v25
    s_and_saveexec_b32 s46, vcc_lo
    global_store_b32 v25, v32, s[52:53]
    global_store_b32 v25, v33, s[52:53] offset:8
    s_mov_b32       exec_lo, s46

.Ldo_rms:
    // RMSNorm over 256 dims (exact same order as k_qsa_qk_rope)
    v_mul_f32       v4, v8, v8
    v_fmac_f32      v4, v9, v9
    v_fmac_f32      v4, v10, v10
    v_fmac_f32      v4, v11, v11
    v_fmac_f32      v4, v12, v12
    v_fmac_f32      v4, v13, v13
    v_fmac_f32      v4, v14, v14
    v_fmac_f32      v4, v15, v15
    QSA_RMS_SCALE   v4, 0x3b800000, v5            // 1/256
    v_mul_f32       v8,  v4, v8
    v_mul_f32       v9,  v4, v9
    v_mul_f32       v10, v4, v10
    v_mul_f32       v11, v4, v11
    v_mul_f32       v12, v4, v12
    v_mul_f32       v13, v4, v13
    v_mul_f32       v14, v4, v14
    v_mul_f32       v15, v4, v15
    v_mul_f32       v8,  v8,  v16
    v_mul_f32       v9,  v9,  v17
    v_mul_f32       v10, v10, v18
    v_mul_f32       v11, v11, v19
    v_mul_f32       v12, v12, v20
    v_mul_f32       v13, v13, v21
    v_mul_f32       v14, v14, v22
    v_mul_f32       v15, v15, v23
    // RoPE pair (l, l+32) at pos
    v_cvt_f32_u32   v5, s26
    v_mul_f32       v5, v5, v3                    // theta = f32(pos) * freq[l]
    QSA_ROPE        v8, v9, v5, v[32:33], v6, v7, v4
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_k_kv8
    global_store_b32 v1, v8,  s[32:33]
    global_store_b32 v1, v9,  s[32:33] offset:128
    global_store_b32 v1, v10, s[32:33] offset:256
    global_store_b32 v1, v11, s[32:33] offset:384
    global_store_b32 v1, v12, s[32:33] offset:512
    global_store_b32 v1, v13, s[32:33] offset:640
    global_store_b32 v1, v14, s[32:33] offset:768
    global_store_b32 v1, v15, s[32:33] offset:896
    s_branch        .Lend

.Lst_k_kv8:
    // Each pair (v_{8+2g}, v_{9+2g}) across 32 lanes = 64 dims = exact group g (0..3)
    KV8_QUANT2_K    v8,  v9,  v20, 0,   32,  v4, v5, v6, v7
    KV8_QUANT2_K    v10, v11, v21, 64,  96,  v4, v5, v6, v7
    KV8_QUANT2_K    v12, v13, v22, 128, 160, v4, v5, v6, v7
    KV8_QUANT2_K    v14, v15, v23, 192, 224, v4, v5, v6, v7
    // Lane 0 writes all 4 {scale_f16, bias_f16} words (16 B) in one b128 store
    v_cmp_eq_u32_e32 vcc_lo, 0, v0
    s_and_saveexec_b32 s46, vcc_lo
    global_store_b128 v0, v[20:23], s[50:51]
    s_mov_b32       exec_lo, s46

.Lend:
    s_endpgm
.p2align 2
.Ltab:
.include "qsa_rope_tab.inc"
.Lk_qsa_qk_rope_kv8_end:
.size k_qsa_qk_rope_kv8, .Lk_qsa_qk_rope_kv8_end-k_qsa_qk_rope_kv8

.rodata
.p2align 6
.amdhsa_kernel k_qsa_qk_rope_kv8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 80
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 34
    .amdhsa_next_free_sgpr 56
.end_amdhsa_kernel
