// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_pack_w2bit.s - Pack Q4_0 output.weight -> 2-bit Lloyd-Max W_2bit (gfx1151/gfx1201).
// Runs ONCE at engine startup (~0.8 ms on R9700) to build the 135.1 MB 2-bit chunk-transposed head_screen shadow
// directly from g_output_w (Q4_0 [248320 x 2048], 286.1 MB) with zero offline packing tools!
//
// Exact match to pack_exl3_int8.py:pack_w2bit_row (4-iteration Lloyd-Max per 128-element group):
//   Per chunk (128 rows, 69,632 B = 16 groups x 4,352 B):
//     +0..+255:     f16 scales[128]
//     +256..+2303:  u32 codes_lo[128][4]  (blocks 0..1: w0=el 0..15, w1=el 16..31)
//     +2304..+4351: u32 codes_hi[128][4]  (blocks 2..3: w0=el 0..15, w1=el 16..31)
//
// Kernarg (24 B):
//   +0x00 u64 W_2bit    (n_chunks * 69632 B)
//   +0x08 u64 W_q4_0    (n_chunks * 128 * 1152 B)
//   +0x10 u32 n_chunks  (1940)
//   +0x14 u32 pad
// Launch: block_x = 128 (4 Wave32s = 4 rows/WG), grid_x = (n_chunks * 32 * 16) * 128, static lds 0.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text

.macro WAVE32_SUM vr, vt
    v_add_f32_dpp   \vr, \vr, \vr quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \vr, \vr, \vr quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \vr, \vr, \vr row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \vr, \vr, \vr row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \vt, \vr, s20, s21
    v_add_f32_e32   \vr, \vr, \vt
.endm

.macro PACK_HALF_WORD dst_w0, dst_w1, wreg
    v_mul_f32_e32   v12, \wreg, v10             // w * inv
    v_add_f32_e32   v12, 0x3fc00000, v12        // + 1.5f
    v_rndne_f32_e32 v12, v12
    v_max_f32_e32   v12, 0, v12
    v_min_f32_e32   v12, 0x40400000, v12        // clamp [0, 3]
    v_cvt_u32_f32_e32 \dst_w0, v12
    v_lshlrev_b32   \dst_w0, v3, \dst_w0        // code << bit_pos
    v_or_b32_dpp    \dst_w0, \dst_w0, \dst_w0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_or_b32_dpp    \dst_w0, \dst_w0, \dst_w0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_or_b32_dpp    \dst_w0, \dst_w0, \dst_w0 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_or_b32_dpp    \dst_w0, \dst_w0, \dst_w0 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \dst_w1, \dst_w0, s20, s21
.endm

.globl k_qsa_pack_w2bit
.p2align 8
.type k_qsa_pack_w2bit,@function
k_qsa_pack_w2bit:
    s_load_b128     s[4:7], s[0:1], 0x0         // s[4:5] W_2bit, s[6:7] W_q4_0
    s_load_b32      s8, s[0:1], 0x10            // s8 = n_chunks
    v_lshrrev_b32   v1, 5, v0                   // w (0..3)
    v_and_b32       v0, 31, v0                  // lane (0..31)
    v_readfirstlane_b32 s9, v1                  // s9 = wave (0..3)
    s_waitcnt       lgkmcnt(0)

    // wg = s2 = row4 * 16 + g
    s_and_b32       s10, s2, 15                 // s10 = g (0..15)
    s_lshr_b32      s11, s2, 4                  // s11 = row4
    s_lshl_b32      s12, s11, 2
    s_add_u32       s12, s12, s9                // s12 = row (0..n_chunks*128-1)
    s_lshr_b32      s13, s12, 7                 // s13 = chunk
    s_cmp_ge_u32    s13, s8
    s_cbranch_scc1  .Lexit
    s_and_b32       s14, s12, 127               // s14 = r_in (0..127)

    // q4_ptr = W_q4_0 + row * 1152 + g * 72 (all < 2^29)
    s_mul_i32       s15, s12, 1152
    s_mul_i32       s16, s10, 72
    s_add_u32       s15, s15, s16
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    // g_base = W_2bit + chunk * 69632 + g * 4352 (all < 2^28)
    s_mul_i32       s15, s13, 69632
    s_mul_i32       s16, s10, 4352
    s_add_u32       s15, s15, s16
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0

    // Lane helper regs:
    //   v1 = 2 + (lane & 15)  (byte offset of qs within 18B Q4_0 block)
    //   v2 = (lane >> 4) * 4  (nibble shift: 0 for lane<16, 4 for lane>=16)
    //   v3 = ((lane & 3) << 3) + (((lane >> 2) & 3) << 1)  (2-bit pack bit offset)
    v_and_b32       v1, 15, v0
    v_add_nc_u32    v1, 2, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 2, v2
    v_and_b32       v3, 3, v0
    v_lshlrev_b32   v3, 3, v3
    v_lshrrev_b32   v12, 2, v0
    v_and_b32       v12, 3, v12
    v_lshl_add_u32  v3, v12, 1, v3

    // Load 4 Q4_0 blocks (18 B each) -> dequantize into v4..v7
    v_mov_b32       v12, 0
    global_load_u16 v8,  v12, s[6:7] offset:0
    global_load_u16 v9,  v12, s[6:7] offset:18
    global_load_u16 v10, v12, s[6:7] offset:36
    global_load_u16 v11, v12, s[6:7] offset:54
    global_load_u8  v4,  v1,  s[6:7] offset:0
    global_load_u8  v5,  v1,  s[6:7] offset:18
    global_load_u8  v6,  v1,  s[6:7] offset:36
    global_load_u8  v7,  v1,  s[6:7] offset:54
    s_waitcnt       vmcnt(0)

    .irp b, 0,1,2,3
      v_cvt_f32_f16_e32 v[8+\b], v[8+\b]
      v_lshrrev_b32     v[4+\b], v2, v[4+\b]
      v_and_b32         v[4+\b], 15, v[4+\b]
      v_cvt_f32_u32_e32 v[4+\b], v[4+\b]
      v_add_f32_e32     v[4+\b], 0xc1000000, v[4+\b]  // - 8.0f
      v_mul_f32_e32     v[4+\b], v[8+\b], v[4+\b]
    .endr

    // Identity permlane masks for Wave32 swap-16
    s_mov_b32       s20, 0x76543210
    s_mov_b32       s21, 0xfedcba98

    // Initial Lloyd-Max scale: s = 0.9957f * sqrt(sum(w^2) / 128)
    v_mul_f32_e32   v8, v4, v4
    v_fmac_f32_e32  v8, v5, v5
    v_fmac_f32_e32  v8, v6, v6
    v_fmac_f32_e32  v8, v7, v7
    WAVE32_SUM      v8, v12
    v_mul_f32_e32   v8, 0x3c000000, v8          // * (1/128)
    v_sqrt_f32_e32  v8, v8
    v_mul_f32_e32   v8, 0x3f7ee632, v8          // s = 0.9957f * rms

    // 4 Lloyd-Max refinement iterations
    .rept 4
      v_rcp_f32_e32     v10, v8
      v_cmp_lt_f32_e32  vcc_lo, 0, v8
      v_cndmask_b32_e32 v10, 0, v10, vcc_lo     // inv = (s > 0) ? 1/s : 0
      v_mov_b32         v9, 0                   // num
      v_mov_b32         v11, 0                  // den
      .irp b, 0,1,2,3
        v_mul_f32_e32   v12, v[4+\b], v10
        v_add_f32_e32   v12, 0x3fc00000, v12    // + 1.5f
        v_rndne_f32_e32 v12, v12
        v_max_f32_e32   v12, 0, v12
        v_min_f32_e32   v12, 0x40400000, v12
        v_add_f32_e32   v12, 0xbfc00000, v12    // l = c - 1.5f
        v_fmac_f32_e32  v9, v[4+\b], v12
        v_fmac_f32_e32  v11, v12, v12
      .endr
      WAVE32_SUM        v9, v12
      WAVE32_SUM        v11, v12
      v_rcp_f32_e32     v12, v11
      v_mul_f32_e32     v12, v9, v12            // s_next = num / den
      v_cmp_lt_f32_e64  s22, 0, v9
      v_cmp_lt_f32_e64  s23, 0, v11
      s_and_b32         s22, s22, s23
      v_cmp_lt_f32_e64  s23, 0, v8
      s_and_b32         vcc_lo, s22, s23
      v_cndmask_b32_e32 v8, v8, v12, vcc_lo
    .endr

    // Quantize scale to f16 (sh in v9), dequant back (sq in v8), compute inv in v10
    v_cvt_f16_f32_e32 v9, v8
    v_cvt_f32_f16_e32 v8, v9
    v_rcp_f32_e32     v10, v8
    v_cmp_lt_f32_e32  vcc_lo, 0, v8
    v_cndmask_b32_e32 v10, 0, v10, vcc_lo

    // Pack 4 blocks -> clo = v[16:19], chi = v[20:23] on lane 0
    PACK_HALF_WORD  v16, v17, v4
    PACK_HALF_WORD  v18, v19, v5
    PACK_HALF_WORD  v20, v21, v6
    PACK_HALF_WORD  v22, v23, v7

    // Lane 0 writes f16 scale + clo[0..3] + chi[0..3]
    v_cmp_eq_u32_e32 vcc_lo, 0, v0
    s_and_saveexec_b32 s22, vcc_lo
    s_lshl_b32      s15, s14, 1                 // r_in * 2
    v_mov_b32       v12, s15
    global_store_b16 v12, v9, s[4:5]
    s_lshl_b32      s15, s14, 4                 // r_in * 16
    v_mov_b32       v12, s15
    global_store_b128 v12, v[16:19], s[4:5] offset:256
    global_store_b128 v12, v[20:23], s[4:5] offset:2304
    s_mov_b32       exec_lo, s22

.Lexit:
    s_endpgm
.Lk_qsa_pack_w2bit_end:
.size k_qsa_pack_w2bit, .Lk_qsa_pack_w2bit_end-k_qsa_pack_w2bit

.rodata
.p2align 6
.amdhsa_kernel k_qsa_pack_w2bit
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 24
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 24
    .amdhsa_next_free_sgpr 24
.end_amdhsa_kernel
