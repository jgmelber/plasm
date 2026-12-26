// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_gqa_wmma_pf_kv8.s
// Native RDNA3.5 (gfx1151) 4-Wave Cooperative FP16-WMMA Flash-GQA Prefill SDPA
// reading Sushi 8.5-bit Affine KV8 Cache (bits=8, group_size=64, 272 B/pos)
// (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV)
// + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
//
// V4 Shape-Optimized 8-Wave Cooperative BQ=8 Design (block_x = 256, 16,384 B LDS, 168 VGPRs):
//   - Exact ABI & bit-identical numerical match to k_gqa_wmma_pf.asm (gfx1201)
//   - 8 consecutive Q tokens (8 Wave32s) share ONE KV head & cooperatively load
//     K[16, 128] (4 KiB XOR-swizzled LDS) + V[16, 128] (4 KiB LDS) in 100% coalesced bursts:
//       * 8-row Q tile shares each KV8 tile across 8 Q rows (see PR #172)
//       * 1 global_load_b128 for K + 1 global_load_b128 for V per thread (half the loads/stores)
//       * 32B-chunk XOR swizzle on K LDS (4x fewer LDS bank conflicts)
//       * Boundary-tile OOB V[t] zero mask for exact RDNA3.5 WMMA batch invariance
//   - Automatic barrier-free fallback path (private 2 KiB LDS/wave = 16 KiB total) for tail/CB WGs
//
// Kernarg (56B):
//   +0x00: u64 out_q8       (Q8_1[B, 128], stride 5120 B)
//   +0x08: u64 qkvg         (float[B, 8704], Q at +0, Gate at +18432, stride 34816 B)
//   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
//   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
//   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
//   +0x28: u32 is_swa
//   +0x2C: u32 slot_bytes
//   +0x30: u32 B
//   +0x34: u32 pad
// Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256 (= n_rtiles << 9), lds_bytes = 16384
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gqa_wmma_pf_kv8
.p2align 8
.type k_gqa_wmma_pf_kv8,@function

// Packed FP16 dequantize: 8 u8s (vlo, vhi) + packed f16x2 vsb -> 4 packed f16x2 (d0..d3).
// Uses s44=0x64006400 (1024.0h), s45=0xE400E400 (-1024.0h), s46=0x05010500, s47=0x05030502.
.macro DEQUANT8_KV8_PK d0, d1, d2, d3, vlo, vhi, vsb
    v_perm_b32   \d3, s44, \vhi, s47
    v_perm_b32   \d2, s44, \vhi, s46
    v_perm_b32   \d1, s44, \vlo, s47
    v_perm_b32   \d0, s44, \vlo, s46
    v_pk_add_f16 \d0, \d0, s45
    v_pk_add_f16 \d1, \d1, s45
    v_pk_add_f16 \d2, \d2, s45
    v_pk_add_f16 \d3, \d3, s45
    v_pk_fma_f16 \d0, \d0, \vsb, \vsb op_sel:[0,0,1] op_sel_hi:[1,0,1]
    v_pk_fma_f16 \d1, \d1, \vsb, \vsb op_sel:[0,0,1] op_sel_hi:[1,0,1]
    v_pk_fma_f16 \d2, \d2, \vsb, \vsb op_sel:[0,0,1] op_sel_hi:[1,0,1]
    v_pk_fma_f16 \d3, \d3, \vsb, \vsb op_sel:[0,0,1] op_sel_hi:[1,0,1]
.endm

// In-place safe variant when vsb aliases d2 (copies vsb -> vsave first).
.macro DEQUANT8_KV8_TO_F16X2 d0, d1, d2, d3, vlo, vhi, vsb, t0, t1, t2, t3, vs, vb, vsave
    v_mov_b32_e32 \vsave, \vsb
    DEQUANT8_KV8_PK \d0, \d1, \d2, \d3, \vlo, \vhi, \vsave
.endm

.macro PACK_RNE_F16 dst, f_lo, f_hi, vtmp
    v_cvt_f16_f32_e64 \dst, \f_lo
    v_cvt_f16_f32_e64 \vtmp, \f_hi
    v_and_b32_e32     \dst, s25, \dst
    v_lshlrev_b32_e32 \vtmp, 16, \vtmp
    v_or_b32_e32      \dst, \dst, \vtmp
.endm

// Pair-pipelined V^T LDS load + WMMA (stride = 256 B/pos in 4 KiB LDS, v3 = 4096 + m*2)
.macro WMMA_PV_PAIR_256 db0, db1, o0_lo, o0_hi, o1_lo, o1_hi
    ds_load_u16        v144, v3 offset:(\db0 * 32 + 0  * 256)
    ds_load_u16        v145, v3 offset:(\db0 * 32 + 2  * 256)
    ds_load_u16        v146, v3 offset:(\db0 * 32 + 4  * 256)
    ds_load_u16        v147, v3 offset:(\db0 * 32 + 6  * 256)
    ds_load_u16        v148, v3 offset:(\db0 * 32 + 8  * 256)
    ds_load_u16        v149, v3 offset:(\db0 * 32 + 10 * 256)
    ds_load_u16        v150, v3 offset:(\db0 * 32 + 12 * 256)
    ds_load_u16        v151, v3 offset:(\db0 * 32 + 14 * 256)
    ds_load_u16        v152, v3 offset:(\db1 * 32 + 0  * 256)
    ds_load_u16        v153, v3 offset:(\db1 * 32 + 2  * 256)
    ds_load_u16        v154, v3 offset:(\db1 * 32 + 4  * 256)
    ds_load_u16        v155, v3 offset:(\db1 * 32 + 6  * 256)
    ds_load_u16        v156, v3 offset:(\db1 * 32 + 8  * 256)
    ds_load_u16        v157, v3 offset:(\db1 * 32 + 10 * 256)
    ds_load_u16        v158, v3 offset:(\db1 * 32 + 12 * 256)
    ds_load_u16        v159, v3 offset:(\db1 * 32 + 14 * 256)
    s_waitcnt lgkmcnt(8)
    ds_load_u16_d16_hi v144, v3 offset:(\db0 * 32 + 1  * 256)
    ds_load_u16_d16_hi v145, v3 offset:(\db0 * 32 + 3  * 256)
    ds_load_u16_d16_hi v146, v3 offset:(\db0 * 32 + 5  * 256)
    ds_load_u16_d16_hi v147, v3 offset:(\db0 * 32 + 7  * 256)
    ds_load_u16_d16_hi v148, v3 offset:(\db0 * 32 + 9  * 256)
    ds_load_u16_d16_hi v149, v3 offset:(\db0 * 32 + 11 * 256)
    ds_load_u16_d16_hi v150, v3 offset:(\db0 * 32 + 13 * 256)
    ds_load_u16_d16_hi v151, v3 offset:(\db0 * 32 + 15 * 256)
    s_waitcnt lgkmcnt(8)
    ds_load_u16_d16_hi v152, v3 offset:(\db1 * 32 + 1  * 256)
    ds_load_u16_d16_hi v153, v3 offset:(\db1 * 32 + 3  * 256)
    ds_load_u16_d16_hi v154, v3 offset:(\db1 * 32 + 5  * 256)
    ds_load_u16_d16_hi v155, v3 offset:(\db1 * 32 + 7  * 256)
    ds_load_u16_d16_hi v156, v3 offset:(\db1 * 32 + 9  * 256)
    ds_load_u16_d16_hi v157, v3 offset:(\db1 * 32 + 11 * 256)
    ds_load_u16_d16_hi v158, v3 offset:(\db1 * 32 + 13 * 256)
    ds_load_u16_d16_hi v159, v3 offset:(\db1 * 32 + 15 * 256)
    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lvmask_do_\@
    s_add_u32 s31, s24, 15
    s_cmp_ge_u32 s20, s31
    s_cbranch_scc1 .Lvmask_fast_\@
.Lvmask_do_\@:
    // On RDNA3.5, v_wmma_f32_16x16x16_f16 rounding depends on V[t] even when P[t]==0.0;
    // zero OOB V[t] (t < t_start_own or t > cur_pos) on boundary tiles for exact batch invariance
    s_waitcnt lgkmcnt(0)
    s_sub_u32 s31, s20, s26
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
        s_add_u32 s32, s24, (\idx * 2)
        s_sub_u32 s32, s32, s26
        s_cmp_le_u32 s32, s31
        s_cselect_b32 s33, 0xFFFF, 0
        s_add_u32 s32, s32, 1
        s_cmp_le_u32 s32, s31
        s_cselect_b32 s32, 0xFFFF0000, 0
        s_or_b32 s33, s33, s32
        v_and_b32_e32 v[144 + \idx], s33, v[144 + \idx]
        v_and_b32_e32 v[152 + \idx], s33, v[152 + \idx]
    .endr
    v_wmma_f32_16x16x16_f16 v[\o0_lo:\o0_hi], v[144:151], v[72:79], v[\o0_lo:\o0_hi]
    v_wmma_f32_16x16x16_f16 v[\o1_lo:\o1_hi], v[152:159], v[72:79], v[\o1_lo:\o1_hi]
    s_branch .Lvmask_done_\@
.Lvmask_fast_\@:
    s_waitcnt lgkmcnt(8)
    v_wmma_f32_16x16x16_f16 v[\o0_lo:\o0_hi], v[144:151], v[72:79], v[\o0_lo:\o0_hi]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[\o1_lo:\o1_hi], v[152:159], v[72:79], v[\o1_lo:\o1_hi]
.Lvmask_done_\@:
.endm

// Fallback half-V^T LDS load + WMMA (stride = 128 B/pos in private 2 KiB LDS, v3 = wave*2048 + m*2)
.macro WMMA_PV_PAIR_128 ldb0, ldb1, o0_lo, o0_hi, o1_lo, o1_hi
    ds_load_u16        v144, v3 offset:(\ldb0 * 32 + 0  * 128)
    ds_load_u16        v145, v3 offset:(\ldb0 * 32 + 2  * 128)
    ds_load_u16        v146, v3 offset:(\ldb0 * 32 + 4  * 128)
    ds_load_u16        v147, v3 offset:(\ldb0 * 32 + 6  * 128)
    ds_load_u16        v148, v3 offset:(\ldb0 * 32 + 8  * 128)
    ds_load_u16        v149, v3 offset:(\ldb0 * 32 + 10 * 128)
    ds_load_u16        v150, v3 offset:(\ldb0 * 32 + 12 * 128)
    ds_load_u16        v151, v3 offset:(\ldb0 * 32 + 14 * 128)
    ds_load_u16        v152, v3 offset:(\ldb1 * 32 + 0  * 128)
    ds_load_u16        v153, v3 offset:(\ldb1 * 32 + 2  * 128)
    ds_load_u16        v154, v3 offset:(\ldb1 * 32 + 4  * 128)
    ds_load_u16        v155, v3 offset:(\ldb1 * 32 + 6  * 128)
    ds_load_u16        v156, v3 offset:(\ldb1 * 32 + 8  * 128)
    ds_load_u16        v157, v3 offset:(\ldb1 * 32 + 10 * 128)
    ds_load_u16        v158, v3 offset:(\ldb1 * 32 + 12 * 128)
    ds_load_u16        v159, v3 offset:(\ldb1 * 32 + 14 * 128)
    s_waitcnt lgkmcnt(8)
    ds_load_u16_d16_hi v144, v3 offset:(\ldb0 * 32 + 1  * 128)
    ds_load_u16_d16_hi v145, v3 offset:(\ldb0 * 32 + 3  * 128)
    ds_load_u16_d16_hi v146, v3 offset:(\ldb0 * 32 + 5  * 128)
    ds_load_u16_d16_hi v147, v3 offset:(\ldb0 * 32 + 7  * 128)
    ds_load_u16_d16_hi v148, v3 offset:(\ldb0 * 32 + 9  * 128)
    ds_load_u16_d16_hi v149, v3 offset:(\ldb0 * 32 + 11 * 128)
    ds_load_u16_d16_hi v150, v3 offset:(\ldb0 * 32 + 13 * 128)
    ds_load_u16_d16_hi v151, v3 offset:(\ldb0 * 32 + 15 * 128)
    s_waitcnt lgkmcnt(8)
    ds_load_u16_d16_hi v152, v3 offset:(\ldb1 * 32 + 1  * 128)
    ds_load_u16_d16_hi v153, v3 offset:(\ldb1 * 32 + 3  * 128)
    ds_load_u16_d16_hi v154, v3 offset:(\ldb1 * 32 + 5  * 128)
    ds_load_u16_d16_hi v155, v3 offset:(\ldb1 * 32 + 7  * 128)
    ds_load_u16_d16_hi v156, v3 offset:(\ldb1 * 32 + 9  * 128)
    ds_load_u16_d16_hi v157, v3 offset:(\ldb1 * 32 + 11 * 128)
    ds_load_u16_d16_hi v158, v3 offset:(\ldb1 * 32 + 13 * 128)
    ds_load_u16_d16_hi v159, v3 offset:(\ldb1 * 32 + 15 * 128)
    s_waitcnt lgkmcnt(8)
    v_wmma_f32_16x16x16_f16 v[\o0_lo:\o0_hi], v[144:151], v[72:79], v[\o0_lo:\o0_hi]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[\o1_lo:\o1_hi], v[152:159], v[72:79], v[\o1_lo:\o1_hi]
.endm

// Online softmax + P_f16 replicated WMMA B pack + VOPD O *= alpha
.macro ONLINE_SOFTMAX_RESCALE skip_lbl
    v_max_f32_e32 v144, v72, v73
    v_max_f32_e32 v145, v74, v75
    v_max_f32_e32 v146, v76, v77
    v_max_f32_e32 v147, v78, v79
    v_max_f32_e32 v144, v144, v145
    v_max_f32_e32 v146, v146, v147
    v_max_f32_e32 v144, v144, v146
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v144, v144, v145

    v_cmp_lt_f32_e32 vcc_lo, v5, v144
    s_mov_b32 s31, vcc_lo
    v_max_f32_e32 v157, v5, v144
    v_sub_f32_e32 v156, v5, v157
    v_mul_f32_e32 v156, 0x3E0295B5, v156
    v_exp_f32_e32 v156, v156
    v_mov_b32_e32 v5, v157

    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_sub_f32_e32 \sreg, \sreg, v157
        v_mul_f32_e32 \sreg, 0x3E0295B5, \sreg
        v_exp_f32_e32 \sreg, \sreg
    .endr

    v_add_f32_e32 v144, v72, v73
    v_add_f32_e32 v145, v74, v75
    v_add_f32_e32 v146, v76, v77
    v_add_f32_e32 v147, v78, v79
    v_add_f32_e32 v144, v144, v145
    v_add_f32_e32 v146, v146, v147
    v_add_f32_e32 v144, v144, v146
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v144, v144, v145

    v_mul_f32_e32 v6, v6, v156
    v_add_f32_e32 v6, v6, v144

    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_cvt_f16_f32_e32 \sreg, \sreg
    .endr
    ds_bpermute_b32 v144, v4, v72
    ds_bpermute_b32 v145, v4, v73
    ds_bpermute_b32 v146, v4, v74
    ds_bpermute_b32 v147, v4, v75
    ds_bpermute_b32 v148, v4, v76
    ds_bpermute_b32 v149, v4, v77
    ds_bpermute_b32 v150, v4, v78
    ds_bpermute_b32 v151, v4, v79
    s_waitcnt lgkmcnt(0)
    v_and_b32_e32 v154, 16, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v154       // vcc = 1 iff half == 0
    .irp pair_idx, 0, 1, 2, 3, 4, 5, 6, 7
        v_cndmask_b32_e32 v152, v[144 + \pair_idx], v[72 + \pair_idx], vcc_lo
        v_cndmask_b32_e32 v153, v[72 + \pair_idx], v[144 + \pair_idx], vcc_lo
        v_and_b32_e32     v152, s25, v152
        v_lshlrev_b32_e32 v153, 16, v153
        v_or_b32_e32      v[72 + \pair_idx], v152, v153
    .endr

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 \skip_lbl
    s_cmp_eq_u32 s31, 0
    s_cbranch_scc1 \skip_lbl
    v_mov_b32_e32 v157, v156
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v156, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v157, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v156, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v157, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v156, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v157, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v156, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v157, v[\ob + 7]
    .endr
\skip_lbl:
    s_mov_b32 s30, 0
.endm

// Inline Wave32 FP32 -> Q8_1 quantizer using v[80..91] (Q is dead in epilogue) & s[32..37]
.macro GATE_QUANT_EP val_v, gate_v
    v_mul_f32_e32 \gate_v, 0xBFB8AA3B, \gate_v
    v_exp_f32_e32 \gate_v, \gate_v
    v_add_f32_e32 \gate_v, 1.0, \gate_v
    v_rcp_f32_e32 \gate_v, \gate_v
    v_mul_f32_e32 \val_v, \val_v, \gate_v

    v_and_b32_e32 v80, 31, v0
    v_lshrrev_b32_e32 v81, 5, v6
    v_readfirstlane_b32 s34, v81
    s_mul_i32 s34, s34, 40
    s_add_u32 s32, s4, s34
    s_addc_u32 s33, s5, 0

    s_mov_b32 s34, 0x7FFFFFFF
    v_and_b32_e32 v81, s34, \val_v
    v_max_f32_dpp v81, v81, v81 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v82, 16, v80
    v_lshlrev_b32_e32 v82, 2, v82
    ds_bpermute_b32 v83, v82, v81
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v81, v81, v83

    v_mul_f32_e32 v84, 0x3C010204, v81
    v_rcp_f32_e32 v82, v81
    v_mul_f32_e32 v82, 0x42FE0000, v82
    v_cmp_lt_f32_e32 vcc_lo, 0, v81
    v_cndmask_b32_e32 v82, 0, v82, vcc_lo

    v_mul_f32_e32 v83, \val_v, v82
    v_rndne_f32_e32 v83, v83
    s_mov_b32 s34, 0x42FE0000
    s_mov_b32 s35, 0xC2FE0000
    v_min_f32_e32 v83, s34, v83
    v_max_f32_e32 v83, s35, v83
    v_cvt_i32_f32_e32 v85, v83

    v_mov_b32_e32 v86, v83
    v_add_f32_dpp v86, v86, v86 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v82, 16, v80
    v_lshlrev_b32_e32 v82, 2, v82
    ds_bpermute_b32 v87, v82, v86
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v86, v86, v87
    v_mul_f32_e32 v86, v84, v86

    s_mov_b32 s34, 0xFF
    v_and_b32_e32 v85, s34, v85
    v_lshlrev_b32_e32 v82, 4, v80
    v_add_nc_u32_e32 v83, 4, v82
    v_add_nc_u32_e32 v87, 8, v82
    v_add_nc_u32_e32 v81, 12, v82
    ds_bpermute_b32 v88, v82, v85
    ds_bpermute_b32 v89, v83, v85
    ds_bpermute_b32 v90, v87, v85
    ds_bpermute_b32 v91, v81, v85
    s_waitcnt lgkmcnt(0)

    v_lshlrev_b32_e32 v89, 8, v89
    v_or_b32_e32 v88, v88, v89
    v_lshlrev_b32_e32 v90, 16, v90
    v_or_b32_e32 v88, v88, v90
    v_lshlrev_b32_e32 v91, 24, v91
    v_or_b32_e32 v88, v88, v91

    v_lshlrev_b32_e32 v82, 2, v80
    v_cmp_gt_u32_e32 vcc_lo, 8, v80
    s_and_saveexec_b32 s36, vcc_lo
    global_store_b32 v82, v88, s[32:33] offset:8

    v_cmp_eq_u32_e32 vcc_lo, 0, v80
    s_and_saveexec_b32 s37, vcc_lo
    global_store_b32 v82, v84, s[32:33]
    global_store_b32 v82, v86, s[32:33] offset:4
    s_mov_b32 exec_lo, s36
.endm

k_gqa_wmma_pf_kv8:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_load_b32  s38, s[0:1], 0x30          // s38 = B
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s39, s2, 1
    s_lshl_b32 s39, s39, 3                 // s39 = r0 = (tgid >> 1) * 8 (BQ=8)
    s_and_b32  s18, s2, 1                  // s18 = kvh (0 or 1)

    v_lshrrev_b32_e32 v144, 5, v0
    v_readfirstlane_b32 s17, v144          // s17 = wave_id (0..7)
    s_add_u32 s16, s39, s17                // s16 = row

    // Cooperative eligibility check (8 consecutive rows in 1 slot, span < 16) (see k_gqa_splitkv_s1_kv8.s)
    s_mov_b32 s40, 0
    s_add_u32 s19, s39, 7
    s_cmp_lt_u32 s19, s38
    s_cbranch_scc0 .Lcoop_chk_done

    s_lshl_b32 s19, s39, 3
    s_add_u32  s32, s12, s19
    s_addc_u32 s33, s13, 0
    s_load_b256 s[40:47], s[32:33], 0x0
    s_load_b256 s[48:55], s[32:33], 0x20
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, s43
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s45
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s47
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s49
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s51
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s53
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s55
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s42, s40
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s44, s42
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s46, s44
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s48, s46
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s50, s48
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s52, s50
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s54, s52
    s_cbranch_scc0 .Lnot_coop
    s_sub_u32 s19, s54, s40
    s_cmp_lt_u32 s19, 16
    s_cbranch_scc0 .Lnot_coop

    s_mov_b32 s28, s54                     // pos_max_wg = p7
    s_mov_b32 s24, s40                     // temp = p0
    s_mov_b32 s40, 1                       // is_coop = 1
    s_branch .Lcoop_chk_done
.Lnot_coop:
    s_mov_b32 s40, 0
.Lcoop_chk_done:

    s_cmp_lt_u32 s16, s38
    s_cbranch_scc1 .Lrow_in_bounds
    s_endpgm
.Lrow_in_bounds:

    // Load own {cur_pos (s20), slot_id (s21)}
    s_lshl_b32 s19, s16, 3
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_load_b64 s[20:21], s[12:13], 0x0
    s_waitcnt lgkmcnt(0)

    // Offset out_q8 += row * 5120
    s_mul_i32  s19, s16, 5120
    s_add_u32  s4, s4, s19
    s_addc_u32 s5, s5, 0

    // Offset qkvg += row * 34816 + kvh * 8192; Gate = Q + 18432
    s_mul_i32  s19, s16, 34816
    s_lshl_b32 s32, s18, 13
    s_add_u32  s19, s19, s32
    s_add_u32  s6, s6, s19
    s_addc_u32 s7, s7, 0
    s_add_u32  s22, s6, 18432
    s_addc_u32 s23, s7, 0

    // 64-bit KV8 slot offset + split-array sb_base = ((slot_bytes >> 4) * 0xF0F0F0F1 >> 36) << 8
    s_mul_i32    s19, s21, s15
    s_mul_hi_u32 s32, s21, s15
    s_add_u32    s8,  s8,  s19
    s_addc_u32   s9,  s9,  s32
    s_add_u32    s10, s10, s19
    s_addc_u32   s11, s11, s32

    s_lshr_b32   s19, s15, 4
    s_mul_hi_u32 s19, s19, 0xF0F0F0F1
    s_lshr_b32   s19, s19, 4
    s_lshl_b32   s19, s19, 8

    s_lshl_b32   s32, s18, 3
    s_add_u32    s19, s19, s32
    s_add_u32    s12, s8,  s19              // s[12:13] = K_sb_base
    s_addc_u32   s13, s9,  0
    s_add_u32    s42, s10, s19              // s[42:43] = V_sb_base
    s_addc_u32   s43, s11, 0

    s_lshl_b32   s32, s18, 7
    s_add_u32    s8,  s8,  s32              // s[8:9] = K_q_base
    s_addc_u32   s9,  s9,  0
    s_add_u32    s10, s10, s32              // s[10:11] = V_q_base
    s_addc_u32   s11, s11, 0

    // Per-lane constants: v1 = m = col = lane & 15, v4 = (lane ^ 16) * 4
    v_and_b32_e32 v144, 31, v0
    v_and_b32_e32 v1, 15, v144
    v_xor_b32_e32 v4, 16, v144
    v_lshlrev_b32_e32 v4, 2, v4

    // Load Q [16 Q heads, 128 F32] ONCE -> pack RNE FP16 into v[80:143]
    v_lshlrev_b32_e32 v72, 9, v1
    s_mov_b32 s25, 0xFFFF
    .macro LOAD_Q_BLK db, q0, q1, q2, q3, q4, q5, q6, q7
        global_load_b128 v[144:147], v72, s[6:7] offset:(\db * 64 + 0)
        global_load_b128 v[148:151], v72, s[6:7] offset:(\db * 64 + 16)
        global_load_b128 v[152:155], v72, s[6:7] offset:(\db * 64 + 32)
        global_load_b128 v[156:159], v72, s[6:7] offset:(\db * 64 + 48)
        s_waitcnt vmcnt(0)
        PACK_RNE_F16 \q0, v144, v145, v73
        PACK_RNE_F16 \q1, v146, v147, v73
        PACK_RNE_F16 \q2, v148, v149, v73
        PACK_RNE_F16 \q3, v150, v151, v73
        PACK_RNE_F16 \q4, v152, v153, v73
        PACK_RNE_F16 \q5, v154, v155, v73
        PACK_RNE_F16 \q6, v156, v157, v73
        PACK_RNE_F16 \q7, v158, v159, v73
    .endm
    LOAD_Q_BLK 0, v80,  v81,  v82,  v83,  v84,  v85,  v86,  v87
    LOAD_Q_BLK 1, v88,  v89,  v90,  v91,  v92,  v93,  v94,  v95
    LOAD_Q_BLK 2, v96,  v97,  v98,  v99,  v100, v101, v102, v103
    LOAD_Q_BLK 3, v104, v105, v106, v107, v108, v109, v110, v111
    LOAD_Q_BLK 4, v112, v113, v114, v115, v116, v117, v118, v119
    LOAD_Q_BLK 5, v120, v121, v122, v123, v124, v125, v126, v127
    LOAD_Q_BLK 6, v128, v129, v130, v131, v132, v133, v134, v135
    LOAD_Q_BLK 7, v136, v137, v138, v139, v140, v141, v142, v143

    // Own t_start -> s26
    s_mov_b32 s26, 0
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lown_ts_done
    s_cmp_ge_u32 s20, 2048
    s_cbranch_scc0 .Lown_ts_done
    s_sub_u32 s26, s20, 2047
.Lown_ts_done:

    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71
        v_mov_b32_e32 \reg, 0
    .endr
    v_mov_b32_e32 v5, 0xF1000000
    v_mov_b32_e32 v6, 0
    s_mov_b32 s27, 4095
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s30, 1
    s_mov_b32 s44, 0x64006400
    s_mov_b32 s45, 0xE400E400
    s_mov_b32 s46, 0x05010500
    s_mov_b32 s47, 0x05030502

    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lfallback_path

    // =========================================================================
    // FAST 8-WAVE COOPERATIVE PATH (XOR-swizzled K @ 0..4095, linear V @ 4096..8191)
    // =========================================================================
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lwg_ts_zero
    s_cmp_ge_u32 s24, 2048
    s_cbranch_scc0 .Lwg_ts_zero
    s_sub_u32 s24, s24, 2047
    s_lshr_b32 s24, s24, 4
    s_lshl_b32 s24, s24, 4
    s_branch .Lwg_ts_done
.Lwg_ts_zero:
    s_mov_b32 s24, 0
.Lwg_ts_done:

    // 32B-chunk XOR-swizzled K LDS read bases for db = 0..3 (+128 for db = 4..7):
    //   v_k[db] = m * 256 + ((db ^ (m & 3)) << 5) -> v2, v164, v165, v166
    v_and_b32_e32     v144, 3, v1
    v_lshlrev_b32_e32 v145, 8, v1
    v_lshlrev_b32_e32 v2,   5, v144
    v_add_nc_u32_e32  v2,   v145, v2
    v_xor_b32_e32     v164, 1, v144
    v_lshlrev_b32_e32 v164, 5, v164
    v_add_nc_u32_e32  v164, v145, v164
    v_xor_b32_e32     v165, 2, v144
    v_lshlrev_b32_e32 v165, 5, v165
    v_add_nc_u32_e32  v165, v145, v165
    v_xor_b32_e32     v166, 3, v144
    v_lshlrev_b32_e32 v166, 5, v166
    v_add_nc_u32_e32  v166, v145, v166

    // v3 = v_lds_v_rd = 4096 + m * 2
    v_lshlrev_b32_e32 v3, 1, v1
    v_add_nc_u32_e32  v3, 4096, v3

    // Cooperative 256-thread store bases: pos_t = tid >> 4 (0..15), col_t = tid & 15 (0..15)
    //   v167 = V LDS linear:   4096 + pos_t*256 + col_t*16
    //   v7   = K LDS swizzled: pos_t*256 + (((col_t>>1) ^ (pos_t&3))<<5) + ((col_t&1)<<4)
    v_lshrrev_b32_e32 v144, 4, v0
    v_and_b32_e32     v145, 15, v0
    v_lshlrev_b32_e32 v7,   8, v144
    v_lshlrev_b32_e32 v167, 4, v145
    v_add_nc_u32_e32  v167, v7, v167
    v_add_nc_u32_e32  v167, 4096, v167
    v_lshrrev_b32_e32 v146, 1, v145
    v_and_b32_e32     v147, 1, v145
    v_and_b32_e32     v144, 3, v144
    v_xor_b32_e32     v146, v146, v144
    v_lshlrev_b32_e32 v146, 5, v146
    v_lshlrev_b32_e32 v147, 4, v147
    v_add_nc_u32_e32  v7,   v7, v146
    v_add_nc_u32_e32  v7,   v7, v147

.Lcoop_loop:
    // 1. Cooperative KV8 loads: K_u8 (b64 -> v[144:145]) + K_sb (b32 -> v146)
    //    + overlapped V_u8 (b64 -> v[160:161]) + V_sb (b32 -> v162)
    v_lshrrev_b32_e32 v144, 4, v0
    v_add_nc_u32_e32  v144, s24, v144
    v_cmp_ge_u32_e32  vcc_lo, s28, v144
    s_mov_b32 s31, vcc_lo

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_nowrap
    v_and_b32_e32 v144, s27, v144
.Lcoop_nowrap:
    v_and_b32_e32     v145, 15, v0
    v_lshlrev_b32_e32 v158, 4, v144
    v_lshrrev_b32_e32 v146, 3, v145
    v_lshlrev_b32_e32 v146, 2, v146
    v_add_nc_u32_e32  v158, v158, v146      // v158 = sb_vaddr (t_slot*16 + g*4)

    v_lshlrev_b32_e32 v144, 8, v144
    v_lshlrev_b32_e32 v145, 3, v145
    v_add_nc_u32_e32  v159, v144, v145      // v159 = q_vaddr (t_slot*256 + col_t*8)

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s28, s19
    s_cbranch_scc0 .Lcoop_load_part

    global_load_b64 v[144:145], v159, s[8:9]   offset:0
    global_load_b32 v146,       v158, s[12:13] offset:0
    global_load_b64 v[160:161], v159, s[10:11] offset:0
    global_load_b32 v162,       v158, s[42:43] offset:0
    s_branch .Lcoop_k_store

.Lcoop_load_part:
    .irp reg, v144, v145, v146, v160, v161, v162
        v_mov_b32_e32 \reg, 0
    .endr
    s_and_saveexec_b32 s32, s31
    global_load_b64 v[144:145], v159, s[8:9]   offset:0
    global_load_b32 v146,       v158, s[12:13] offset:0
    global_load_b64 v[160:161], v159, s[10:11] offset:0
    global_load_b32 v162,       v158, s[42:43] offset:0
    s_mov_b32 exec_lo, s32

.Lcoop_k_store:
    s_waitcnt vmcnt(2)
    DEQUANT8_KV8_TO_F16X2 v144, v145, v146, v147, v144, v145, v146, v148, v149, v150, v151, v152, v153, v154
    ds_store_b128 v7, v[144:147] offset:0
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_v_store
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_v_store

    // S = K @ Q^T reading XOR-swizzled K from LDS 0..4095 (2-buffer ping-pong)
    ds_load_b128 v[144:147], v2   offset:0
    ds_load_b128 v[148:151], v2   offset:16
    ds_load_b128 v[152:155], v164 offset:0
    ds_load_b128 v[156:159], v164 offset:16
    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[80:87], 0
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[88:95], v[72:79]

    ds_load_b128 v[144:147], v165 offset:0
    ds_load_b128 v[148:151], v165 offset:16
    ds_load_b128 v[152:155], v166 offset:0
    ds_load_b128 v[156:159], v166 offset:16
    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[96:103], v[72:79]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[104:111], v[72:79]

    ds_load_b128 v[144:147], v2   offset:128
    ds_load_b128 v[148:151], v2   offset:144
    ds_load_b128 v[152:155], v164 offset:128
    ds_load_b128 v[156:159], v164 offset:144
    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[112:119], v[72:79]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[120:127], v[72:79]

    ds_load_b128 v[144:147], v165 offset:128
    ds_load_b128 v[148:151], v165 offset:144
    ds_load_b128 v[152:155], v166 offset:128
    ds_load_b128 v[156:159], v166 offset:144
    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[128:135], v[72:79]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[136:143], v[72:79]

    // Fast interior check
    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lcoop_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lcoop_softmax

.Lcoop_mask:
    // Exact two-sided mask via single unsigned range check (no VALU->SALU VCC hazard on gfx1151):
    // keep S[r] (t = t_blk + half + 2*r) iff (u32)(t - t_start_own) <= (u32)(cur_pos - t_start_own)
    s_sub_u32         s31, s20, s26        // s31 = cur_pos - t_start_own
    v_and_b32_e32     v158, 16, v0
    v_lshrrev_b32_e32 v158, 4, v158        // half (0 or 1)
    v_add_nc_u32_e32  v158, s24, v158      // t_blk + half
    v_subrev_nc_u32_e32 v158, s26, v158    // (u32)(t_blk + half - t_start_own)
    v_mov_b32_e32     v157, s29            // -inf
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_cmp_ge_u32_e32  vcc_lo, s31, v158
        v_cndmask_b32_e32 \sreg, v157, \sreg, vcc_lo
        v_add_nc_u32_e32  v158, 2, v158
    .endr

.Lcoop_softmax:
    ONLINE_SOFTMAX_RESCALE .Lcoop_skip_resc

.Lcoop_v_store:
    s_waitcnt vmcnt(0)
    DEQUANT8_KV8_TO_F16X2 v160, v161, v162, v163, v160, v161, v162, v144, v145, v146, v147, v148, v149, v150
    ds_store_b128 v167, v[160:163] offset:0
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_next_blk
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_next_blk

    WMMA_PV_PAIR_256 0, 1, 8,  15, 16, 23
    WMMA_PV_PAIR_256 2, 3, 24, 31, 32, 39
    WMMA_PV_PAIR_256 4, 5, 40, 47, 48, 55
    WMMA_PV_PAIR_256 6, 7, 56, 63, 64, 71

.Lcoop_next_blk:
    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s28, s24
    s_cbranch_scc1 .Lcoop_loop

    s_barrier
    s_branch .Lepilogue

    // =========================================================================
    // BARRIER-FREE FALLBACK PATH (<=1% tail or multi-slot boundary WGs)
    // Each active wave uses its private 2 KiB LDS slice (wave_id * 2048)
    // =========================================================================
.Lfallback_path:
    s_lshr_b32 s24, s26, 4
    s_lshl_b32 s24, s24, 4                 // align t_blk to fixed 16-pos grid
    s_lshl_b32 s32, s17, 11                // wave_id * 2048
    v_and_b32_e32     v144, 16, v0
    v_lshrrev_b32_e32 v7, 4, v144          // v7 = half (0 or 1)

    // v2 = wave*2048 + m*128 + half*64 (stores 64 FP16 = 128 B/pos -> 64 B per half-wave)
    v_lshlrev_b32_e32 v2, 7, v1
    v_lshlrev_b32_e32 v144, 6, v7
    v_add_nc_u32_e32  v2, v2, v144
    v_add_nc_u32_e32  v2, s32, v2

    // v3 = wave*2048 + m*2
    v_lshlrev_b32_e32 v3, 1, v1
    v_add_nc_u32_e32  v3, s32, v3

.Lfb_loop:
    s_sub_u32 s31, s20, s26                // s31 = cur_pos - t_start_own
    v_add_nc_u32_e32 v160, s24, v1         // t = t_blk + m
    v_subrev_nc_u32_e32 v158, s26, v160    // (u32)(t - t_start_own)
    v_cmp_ge_u32_e32 vcc_lo, s31, v158     // two-sided valid_kv_mask (zeroes OOB K & V)
    s_mov_b32 s28, vcc_lo
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lfb_nowrap
    v_and_b32_e32 v160, s27, v160
.Lfb_nowrap:
    v_lshlrev_b32_e32 v162, 4, v160         // v162 = t_slot * 16 (sb_vaddr)
    v_lshlrev_b32_e32 v160, 8, v160         // v160 = t_slot * 256 (K_q base)
    v_lshlrev_b32_e32 v161, 5, v7           // half * 32 (for 2-pass 64B V_u8 load)
    v_add_nc_u32_e32  v161, v160, v161

    // Load K_sb -> v[164:165] (g0, g1)
    v_mov_b32_e32 v164, 0
    v_mov_b32_e32 v165, 0
    s_and_saveexec_b32 s31, s28
    global_load_b64 v[164:165], v162, s[12:13] offset:0
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)

    .macro FB_K_BLK db, qlo, qhi, is_first, vsb
        .irp reg, v144, v145, v146, v147
            v_mov_b32_e32 \reg, 0
        .endr
        s_and_saveexec_b32 s31, s28
        global_load_b128 v[144:147], v160, s[8:9] offset:(\db * 16)
        s_mov_b32 exec_lo, s31
        s_waitcnt vmcnt(0)
        DEQUANT8_KV8_PK v148, v149, v150, v151, v146, v147, \vsb
        DEQUANT8_KV8_PK v144, v145, v146, v147, v144, v145, \vsb
        .if \is_first
            v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[\qlo:\qhi], 0
        .else
            v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[\qlo:\qhi], v[72:79]
        .endif
    .endm
    FB_K_BLK 0, 80,  87,  1, v164
    FB_K_BLK 1, 88,  95,  0, v164
    FB_K_BLK 2, 96,  103, 0, v164
    FB_K_BLK 3, 104, 111, 0, v164
    FB_K_BLK 4, 112, 119, 0, v165
    FB_K_BLK 5, 120, 127, 0, v165
    FB_K_BLK 6, 128, 135, 0, v165
    FB_K_BLK 7, 136, 143, 0, v165

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lfb_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lfb_softmax
.Lfb_mask:
    s_sub_u32           s31, s20, s26
    v_add_nc_u32_e32    v158, s24, v7      // t_blk + half
    v_subrev_nc_u32_e32 v158, s26, v158    // (u32)(t_blk + half - t_start_own)
    v_mov_b32_e32       v157, s29
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_cmp_ge_u32_e32  vcc_lo, s31, v158
        v_cndmask_b32_e32 \sreg, v157, \sreg, vcc_lo
        v_add_nc_u32_e32  v158, 2, v158
    .endr

.Lfb_softmax:
    ONLINE_SOFTMAX_RESCALE .Lfb_skip_resc

    // Load V_sb -> v[164:165] (g0, g1)
    v_mov_b32_e32 v164, 0
    v_mov_b32_e32 v165, 0
    s_and_saveexec_b32 s31, s28
    global_load_b64 v[164:165], v162, s[42:43] offset:0
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)

    // Compact 2-pass fallback V load+dequant (keeps binary well below 16 KiB)
    s_mov_b32 s41, 0
    v_mov_b32_e32 v163, v161
    v_mov_b32_e32 v166, v164
.Lfb_vpass:
    v_mov_b32_e32     v158, v2              // running LDS store addr
    s_mov_b32 s19, 0
.Lfb_vchunk:
    v_mov_b32_e32 v144, 0
    v_mov_b32_e32 v145, 0
    s_and_saveexec_b32 s31, s28
    global_load_b64 v[144:145], v163, s[10:11] offset:0
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    DEQUANT8_KV8_PK v148, v149, v150, v151, v144, v145, v166
    ds_store_b128 v158, v[148:151] offset:0
    v_add_nc_u32_e32 v163, 8, v163
    v_add_nc_u32_e32 v158, 16, v158
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lfb_vchunk
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, 0
    s_cbranch_scc0 .Lfb_vhi
    WMMA_PV_PAIR_128 0, 1, 8,  15, 16, 23
    WMMA_PV_PAIR_128 2, 3, 24, 31, 32, 39
    v_add_nc_u32_e32 v163, 32, v163         // advance from +32 to +64 (skip other half-wave)
    v_mov_b32_e32 v166, v165
    s_mov_b32 s41, 1
    s_branch .Lfb_vpass
.Lfb_vhi:
    WMMA_PV_PAIR_128 0, 1, 40, 47, 48, 55
    WMMA_PV_PAIR_128 2, 3, 56, 63, 64, 71

    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s20, s24
    s_cbranch_scc1 .Lfb_loop

    // =========================================================================
    // Parallel 4-wave epilogue (barrier-free; each wave uses wave_id * 2048 B LDS)
    // =========================================================================
.Lepilogue:
    v_rcp_f32_e32 v156, v6
    v_mov_b32_e32 v157, v156
    s_lshl_b32 s28, s17, 11                // s28 = wave_id * 2048
    v_and_b32_e32     v144, 31, v0         // lane
    v_lshlrev_b32_e32 v2, 2, v144          // v2 = lane * 4
    v_lshrrev_b32_e32 v145, 4, v144        // half (0 or 1)

    // v158 = wave_id*2048 + col*128 + half*4 (interleaved RDNA3.5 O[db, r] at db*64 + r*8)
    v_lshlrev_b32_e32 v158, 7, v1
    v_lshlrev_b32_e32 v159, 2, v145
    v_add_nc_u32_e32  v158, v158, v159
    v_add_nc_u32_e32  v158, s28, v158

    // Normalize all 64 O regs in-place ONCE via VOPD
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v156, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v157, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v156, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v157, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v156, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v157, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v156, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v157, v[\ob + 7]
    .endr

    s_mov_b32 s29, 128
    s_mov_b32 s30, 512

    .macro EPILOGUE_CHUNK ch, ob0, ob1
        ds_store_b32 v158, v[\ob0 + 0] offset:0
        ds_store_b32 v158, v[\ob0 + 1] offset:8
        ds_store_b32 v158, v[\ob0 + 2] offset:16
        ds_store_b32 v158, v[\ob0 + 3] offset:24
        ds_store_b32 v158, v[\ob0 + 4] offset:32
        ds_store_b32 v158, v[\ob0 + 5] offset:40
        ds_store_b32 v158, v[\ob0 + 6] offset:48
        ds_store_b32 v158, v[\ob0 + 7] offset:56
        ds_store_b32 v158, v[\ob1 + 0] offset:64
        ds_store_b32 v158, v[\ob1 + 1] offset:72
        ds_store_b32 v158, v[\ob1 + 2] offset:80
        ds_store_b32 v158, v[\ob1 + 3] offset:88
        ds_store_b32 v158, v[\ob1 + 4] offset:96
        ds_store_b32 v158, v[\ob1 + 5] offset:104
        ds_store_b32 v158, v[\ob1 + 6] offset:112
        ds_store_b32 v158, v[\ob1 + 7] offset:120
        s_waitcnt lgkmcnt(0)

        v_add_nc_u32_e32 v7, s28, v2
        s_mov_b32 s24, s22
        s_mov_b32 s25, s23
        s_lshl_b32 s19, s18, 4
        s_mov_b32 s26, 0
    .Lch_lp_\ch:
        ds_load_b32     v114, v7 offset:0
        global_load_b32 v115, v2, s[24:25] offset:(\ch * 128)
        s_waitcnt vmcnt(0) lgkmcnt(0)

        s_lshl_b32 s27, s19, 7
        .if \ch > 0
            s_add_u32 s27, s27, (\ch * 32)
        .endif
        v_and_b32_e32    v6, 31, v0
        v_add_nc_u32_e32 v6, s27, v6

        GATE_QUANT_EP v114, v115

        v_add_nc_u32_e32 v7, s29, v7
        s_add_u32  s24, s24, s30
        s_addc_u32 s25, s25, 0
        s_add_u32  s19, s19, 1
        s_add_u32  s26, s26, 1
        s_cmp_lt_u32 s26, 16
        s_cbranch_scc1 .Lch_lp_\ch
    .endm

    EPILOGUE_CHUNK 0, 8,  16
    EPILOGUE_CHUNK 1, 24, 32
    EPILOGUE_CHUNK 2, 40, 48
    EPILOGUE_CHUNK 3, 56, 64

    s_endpgm
.Lfunc_end0:
.size k_gqa_wmma_pf_kv8, .Lfunc_end0 - k_gqa_wmma_pf_kv8

.rodata
.p2align 6
.amdhsa_kernel k_gqa_wmma_pf_kv8
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 168
    .amdhsa_next_free_sgpr 60
    .amdhsa_reserve_vcc 1
    .amdhsa_wavefront_size32 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .name:           k_gqa_wmma_pf_kv8
    .symbol:         k_gqa_wmma_pf_kv8.kd
    .kernarg_segment_size: 56
    .group_segment_fixed_size: 16384
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     60
    .vgpr_count:     168
    .max_flat_workgroup_size: 256
...
.end_amdgpu_metadata
