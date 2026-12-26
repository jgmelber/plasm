// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_qk_rope.s - k_qsa_qk_rope (gfx1151): Q/gate split, Q and K RMSNorm, accurate partial NeoX RoPE, K/V store
// for nrows rows at positions p0 .. p0+nrows-1. Replaces Plasm's k_qk_norm_rope in the QSA path: same math,
// but the rope angle is llama.cpp's f32(f32(p) * powf(theta_scale, i)) reduced in f64 (qwen4_ctx.inc, sec. 1).
//
// One wave32 per (row, head): wg = row*18 + h. h < 16: Q head h; h = 16, 17: KV head h - 16.
// Lane l owns dims l + 32k (k = 0..7): coalesced 128-byte rows, rope pair (l, l+32) in-lane, RMSNorm partial
// sums in CUDA rms_norm order (fma chain over k, then xor butterfly 16..1).
// Kernarg (KA_QR_*, 80 B):
//   +0x00 Q_out f32[rows][16][256]   +0x08 gate_out f32[rows][16][256]   +0x10 Qfull f32[rows][16][512]
//   +0x18 K_in f32[rows][2][256]     +0x20 V_in f32[rows][2][256]
//   +0x28 K_cache f32[pos][2][256]   +0x30 V_cache                         +0x38 q_norm f32[256]
//   +0x40 k_norm f32[256]            +0x48 u32 p0                          +0x4C u32 nrows
// Launch: block 32, grid nrows*18*32, lds 0.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.include "qsa_rope.inc"
.text
.globl k_qsa_qk_rope
.p2align 8
.type k_qsa_qk_rope,@function
k_qsa_qk_rope:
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
    // row = wg / 18 = mul_hi(wg, ceil(2^32 / 18)), exact for every wg < 4.7M (checked; prefill passes up to
    // PF_C*18 WGs; the former (wg*3641) >> 16 was exact only below wg 32777, i.e. 1820 rows), h = wg - row*18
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
    // gate: 1 KiB copy, 2 x b128 per lane
    global_load_b128 v[24:27], v2, s[28:29] offset:1024
    global_load_b128 v[28:31], v2, s[28:29] offset:1536
    s_branch        .Lnorm

.Lkv:
    // ---- KV head kvh = h-16: src = K_in + row*2048 + kvh*1024 (F32) ----
    s_sub_u32       s41, s25, 16
    s_lshl_b32      s46, s41, 10                  // kvh*1024 (F32 src)
    s_lshl_b32      s40, s24, 11
    s_add_u32       s40, s40, s46
    s_add_u32       s28, s10, s40
    s_addc_u32      s29, s11, 0
    s_add_u32       s44, s12, s40                 // V_in row/head
    s_addc_u32      s45, s13, 0
.ifdef QSA_KV_F16
    // F16 cache: dst = K_cache/V_cache + pos*1024 + kvh*512 (64-bit safe)
    s_lshl_b32      s40, s26, 10
    s_lshr_b32      s47, s26, 22
    s_lshl_b32      s41, s41, 9                   // kvh*512
    s_add_u32       s40, s40, s41
    s_addc_u32      s47, s47, 0
    s_add_u32       s32, s14, s40                 // K_cache[pos][kvh] (F16)
    s_addc_u32      s33, s15, s47
    s_add_u32       s42, s16, s40                 // V_cache[pos][kvh] (F16)
    s_addc_u32      s43, s17, s47
.else
    // F32 cache: dst = K_cache/V_cache + pos*2048 + kvh*1024 (pos < 2^20)
    s_lshl_b32      s40, s26, 11
    s_add_u32       s40, s40, s46
    s_add_u32       s32, s14, s40                 // K_cache[pos][kvh]
    s_addc_u32      s33, s15, 0
    s_add_u32       s42, s16, s40                 // V_cache[pos][kvh]
    s_addc_u32      s43, s17, 0
.endif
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
    // pass-through copy (gate for Q heads, V for KV heads)
.ifdef QSA_KV_F16
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_v_f16
    global_store_b128 v2, v[24:27], s[42:43]
    global_store_b128 v2, v[28:31], s[42:43] offset:512
    s_branch        .Ldo_rms
.Lst_v_f16:
    v_cvt_f16_f32   v24, v24
    v_cvt_f16_f32   v25, v25
    v_cvt_f16_f32   v26, v26
    v_cvt_f16_f32   v27, v27
    v_cvt_f16_f32   v28, v28
    v_cvt_f16_f32   v29, v29
    v_cvt_f16_f32   v30, v30
    v_cvt_f16_f32   v31, v31
    v_pack_b32_f16  v24, v24, v25
    v_pack_b32_f16  v25, v26, v27
    v_pack_b32_f16  v26, v28, v29
    v_pack_b32_f16  v27, v30, v31
    v_lshlrev_b32   v32, 3, v0                    // l * 8
    global_store_b64 v32, v[24:25], s[42:43]
    global_store_b64 v32, v[26:27], s[42:43] offset:256
.Ldo_rms:
.else
    global_store_b128 v2, v[24:27], s[42:43]
    global_store_b128 v2, v[28:31], s[42:43] offset:512
.endif
    // RMSNorm over 256 dims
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
    // rope pair (l, l+32) at pos
    v_cvt_f32_u32   v5, s26
    v_mul_f32       v5, v5, v3                    // theta = f32(pos) * freq[l]
    QSA_ROPE        v8, v9, v5, v[32:33], v6, v7, v4
.ifdef QSA_KV_F16
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_k_f16
    global_store_b32 v1, v8,  s[32:33]
    global_store_b32 v1, v9,  s[32:33] offset:128
    global_store_b32 v1, v10, s[32:33] offset:256
    global_store_b32 v1, v11, s[32:33] offset:384
    global_store_b32 v1, v12, s[32:33] offset:512
    global_store_b32 v1, v13, s[32:33] offset:640
    global_store_b32 v1, v14, s[32:33] offset:768
    global_store_b32 v1, v15, s[32:33] offset:896
    s_branch        .Lend
.Lst_k_f16:
    v_cvt_f16_f32   v8,  v8
    v_cvt_f16_f32   v9,  v9
    v_cvt_f16_f32   v10, v10
    v_cvt_f16_f32   v11, v11
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_lshlrev_b32   v32, 1, v0                    // l * 2
    global_store_b16 v32, v8,  s[32:33]
    global_store_b16 v32, v9,  s[32:33] offset:64
    global_store_b16 v32, v10, s[32:33] offset:128
    global_store_b16 v32, v11, s[32:33] offset:192
    global_store_b16 v32, v12, s[32:33] offset:256
    global_store_b16 v32, v13, s[32:33] offset:320
    global_store_b16 v32, v14, s[32:33] offset:384
    global_store_b16 v32, v15, s[32:33] offset:448
.else
    global_store_b32 v1, v8,  s[32:33]
    global_store_b32 v1, v9,  s[32:33] offset:128
    global_store_b32 v1, v10, s[32:33] offset:256
    global_store_b32 v1, v11, s[32:33] offset:384
    global_store_b32 v1, v12, s[32:33] offset:512
    global_store_b32 v1, v13, s[32:33] offset:640
    global_store_b32 v1, v14, s[32:33] offset:768
    global_store_b32 v1, v15, s[32:33] offset:896
.endif
.Lend:
    s_endpgm
.p2align 2
.Ltab:
.include "qsa_rope_tab.inc"
.Lk_qsa_qk_rope_end:
.size k_qsa_qk_rope, .Lk_qsa_qk_rope_end-k_qsa_qk_rope

.rodata
.p2align 6
.amdhsa_kernel k_qsa_qk_rope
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
    .amdhsa_next_free_sgpr 48
.end_amdhsa_kernel
