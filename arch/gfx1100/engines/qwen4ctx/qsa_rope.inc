// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_rope.inc - shared LLVM-asm macros for the QSA kernels (gfx11.0, wave32, all 32 lanes active).
// Lane-strided head layout: lane l owns dims l, l+32, l+64, ... so the rope pair (i, i+32), i = l, sits in
// one lane and the RMSNorm partial sum is CUDA rms_norm_f32's with a 32-thread block (ggml-cuda/norm.cu).
//
// Register contract (set up by the kernel before any macro use):
//   s[30:31] = f64 1/(2*pi) = 0x3FC45F306DC9C883      s38 = 0x76543210, s39 = 0xfedcba98 (permlanex16 identity)

// QSA_BFLY v, t: v = sum of v over the 32 lanes, xor butterfly 16, 8, 4, 2, 1 (HIP warp_reduce_sum order).
// Every lane ends with the same value. t is a scratch VGPR.
.macro QSA_BFLY v, t
    v_permlanex16_b32 \t, \v, s38, s39
    v_add_f32       \v, \v, \t
    v_add_f32_dpp   \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
.endm

// QSA_ROPE x0, x1, th, d, c, s, t: rotate the pair (x0, x1) by the f32 angle th (radians, VGPR):
//   turns = fract(f64(th) * 1/(2 pi)) in f64, c = cos(2 pi f32(turns)), s = sin(...),
//   x0 <- x0*c - x1*s,  x1 <- x0*s + x1*c   (one rounding per fma, like HIP's contracted form).
// d is a VGPR pair "v[a:a+1]"; c, s, t are scratch VGPRs; th is clobbered.
.macro QSA_ROPE x0, x1, th, d, c, s, t
    v_cvt_f64_f32   \d, \th
    v_mul_f64       \d, \d, s[30:31]
    v_fract_f64     \d, \d
    v_cvt_f32_f64   \th, \d
    v_cos_f32       \c, \th
    v_sin_f32       \s, \th
    v_mul_f32       \t, \x1, \c
    v_fma_f32       \t, \x0, \s, \t
    v_mul_f32       \th, \x1, \s
    v_fma_f32       \x0, \x0, \c, -\th
    v_mov_b32       \x1, \t
.endm

// QSA_RMS_SCALE acc, inv_n_hex, t: acc = rsq(butterfly(acc) * inv_n + 1e-6) (acc holds the lane's sum of squares)
.macro QSA_RMS_SCALE acc, inv_n, t
    QSA_BFLY \acc, \t
    v_mul_f32       \acc, \inv_n, \acc
    v_add_f32       \acc, 0x358637bd, \acc
    v_rsq_f32       \acc, \acc
.endm
