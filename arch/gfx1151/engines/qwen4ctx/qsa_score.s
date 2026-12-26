// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/engines/qwen4ctx/qsa_score.s - QSA indexer scoring of pooled blocks for 1..8 query rows (gfx1151).
//
// llama.cpp v1.1.1 (1579b025) ggml_lightning_indexer as qwen4exp's build_qsa_sel calls it, for rows
// b = 0..nrows-1 at positions r = pos0 + b, over pooled blocks c = 0 .. nv_max-1:
//   score[b][c] = sum_{h=0..3} max(q[b][h] . pooled[c], 0) * f32(1/sqrt(128))   if c < nv_b = (r+1) >> 2
//               = -inf                                                           otherwise (llama's pool_mask)
// q: f32 [rows][4][128] (normed, roped; ACT_QSA_IQ, row stride 2048 B), pooled: f16 [blocks][128] (IP).
// Precision: dot in f32 with exact f16 -> f32 conversion (v_fma_mix_f32: one rounding per term, sequential
// over d = 0..127); the head sum as fma(relu, w, acc) from +0, so an all-negative block scores +0 (not -0),
// as llama's "sum + half(0)" does.
//
// Shape (one pooled key per lane, register blocking over rows): workgroup = 128 lanes = 128 blocks. Each lane
// loads its 256 B key once (16 x global_load_b128, the wave's 32 keys are 8 KiB contiguous) into 64 VGPRs and
// applies it to every row. q is wave-uniform, so it comes through the scalar cache (s_load_b256, 8 dims x 4
// heads per step, double-buffered in SGPRs) instead of LDS: same broadcast, no LDS and no ds waits.
// Per row a wave issues 512 v_fma_mix_f32 (4 independent head chains) for 32 keys = 8 KiB of keys: compute
// stays below the 256 GB/s memory floor up to ~14 rows, so the kernel is bound by the key bytes.
//
// Kernarg (KA_SC_*, 40 B):
//   +0x00 u64 iq        +0x08 u64 ip        +0x10 u64 scores (f32 [rows][stride])
//   +0x18 u32 pos0      +0x1C u32 nrows     +0x20 u32 stride (floats)   +0x24 u32 nv_max
// Launch: block 128, lds 0 (the host may pass more; it is not used). nrows 1..8: grid ceil(nv_max/128)*128 threads.
// nrows > 8 (batched, chunked prefill, up to 512 rows): grid ceil(nv_max of all rows/128)*64*128; workgroup g is
// column workgroup g >> 6 of the 8-row sub-group g & 63 (see the prologue); the kernarg nv_max is not used.
// Built with QSA_SCORE_FLAT (build_qsa.sh sets it for MCPU=gfx1201) there is no batched mode: any nrows, grid
// ceil(nv_max/128)*128, every workgroup runs all the rows. arch/gfx1201/engines/qwen4/prefill_qwen4.asm launches
// its groups of up to QSA_B_MAX = 64 rows that way; the batched grid belongs to the gfx1151 prefill
// (arch/gfx1151/engines/qwen4/prefill_qwen4.asm).
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_qsa_score
.p2align 8
.type k_qsa_score,@function

// one q step: 8 dims (chunk k) x 4 heads from SGPR buffer sb (32 SGPRs: head h dims at sb + 8h .. sb + 8h + 7)
// keys: v[8 + d/2] holds dims d (lo half) and d+1 (hi half); accumulators v4..v7 = heads 0..3
.macro QSTEP k, sb
  .irp d, 0,1,2,3,4,5,6,7
    v_fma_mix_f32 v4, v[8 + ((\k)*8 + \d)/2], s[\sb + 0 + \d],  v4 op_sel:[(\d)%2,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v5, v[8 + ((\k)*8 + \d)/2], s[\sb + 8 + \d],  v5 op_sel:[(\d)%2,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v6, v[8 + ((\k)*8 + \d)/2], s[\sb + 16 + \d], v6 op_sel:[(\d)%2,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v7, v[8 + ((\k)*8 + \d)/2], s[\sb + 24 + \d], v7 op_sel:[(\d)%2,0,0] op_sel_hi:[1,0,0]
  .endr
.endm

// scalar loads of q chunk k (dims 8k..8k+7 of the 4 heads) into the 32-SGPR buffer sb
.macro QLOAD k, sb
    s_load_b256 s[\sb + 0:\sb + 7],   s[18:19], 0x000 + (\k)*32
    s_load_b256 s[\sb + 8:\sb + 15],  s[18:19], 0x200 + (\k)*32
    s_load_b256 s[\sb + 16:\sb + 23], s[18:19], 0x400 + (\k)*32
    s_load_b256 s[\sb + 24:\sb + 31], s[18:19], 0x600 + (\k)*32
.endm

k_qsa_score:
    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] iq, s[6:7] ip, s[8:9] scores, s10 pos0, s11 nrows
    s_load_b64      s[12:13], s[0:1], 0x20      // s12 stride, s13 nv_max
    s_waitcnt       lgkmcnt(0)
.ifndef QSA_SCORE_FLAT
    // batched launch (nrows > 8, chunked prefill): workgroup g = column workgroup (g >> 6) of sub-group (g & 63),
    // rows 8 (g & 63) .. +7, each exactly as a launch of its own (its pos0, q / score rows, nv_max); sub-groups
    // whose rows are all dense (nv_max <= 512) write nothing, as the host never launched them
    s_mov_b32       s88, s2
    s_cmp_gt_u32    s11, 8
    s_cbranch_scc0  .Lone
    s_lshr_b32      s88, s2, 6
    s_and_b32       s89, s2, 63
    s_lshl_b32      s89, s89, 3                 // first row of the sub-group
    s_cmp_ge_u32    s89, s11
    s_cbranch_scc1  .Lend
    s_sub_u32       s11, s11, s89
    s_min_u32       s11, s11, 8
    s_add_u32       s10, s10, s89
    s_lshl_b32      s90, s89, 11
    s_add_u32       s4, s4, s90
    s_addc_u32      s5, s5, 0
    s_mul_i32       s90, s89, s12
    s_lshl_b32      s90, s90, 2
    s_add_u32       s8, s8, s90
    s_addc_u32      s9, s9, 0
    s_add_u32       s13, s10, s11
    s_lshr_b32      s13, s13, 2                 // nv_max of the sub-group
    s_cmp_le_u32    s13, 512
    s_cbranch_scc1  .Lend
.Lone:
    s_lshl_b32      s14, s88, 7
.else
    s_lshl_b32      s14, s2, 7
.endif
    v_add_nc_u32    v1, s14, v0                 // v1 = c (block)
    v_cmp_gt_u32    vcc_lo, s13, v1             // c < nv_max
    s_and_saveexec_b32 s15, vcc_lo
    s_cbranch_execz .Lend

    v_lshlrev_b32   v2, 8, v1                   // key byte offset c * 256
    global_load_b128 v[8:11],  v2, s[6:7] offset:0
    global_load_b128 v[12:15], v2, s[6:7] offset:16
    global_load_b128 v[16:19], v2, s[6:7] offset:32
    global_load_b128 v[20:23], v2, s[6:7] offset:48
    global_load_b128 v[24:27], v2, s[6:7] offset:64
    global_load_b128 v[28:31], v2, s[6:7] offset:80
    global_load_b128 v[32:35], v2, s[6:7] offset:96
    global_load_b128 v[36:39], v2, s[6:7] offset:112
    global_load_b128 v[40:43], v2, s[6:7] offset:128
    global_load_b128 v[44:47], v2, s[6:7] offset:144
    global_load_b128 v[48:51], v2, s[6:7] offset:160
    global_load_b128 v[52:55], v2, s[6:7] offset:176
    global_load_b128 v[56:59], v2, s[6:7] offset:192
    global_load_b128 v[60:63], v2, s[6:7] offset:208
    global_load_b128 v[64:67], v2, s[6:7] offset:224
    global_load_b128 v[68:71], v2, s[6:7] offset:240
    v_lshlrev_b32   v3, 2, v1                   // score byte offset c * 4

    s_lshl_b32      s22, s12, 2                 // score row stride in bytes
    s_mov_b32       s16, 0                      // row b
    s_mov_b64       s[18:19], s[4:5]            // q row pointer
    s_mov_b64       s[20:21], s[8:9]            // score row pointer
.Lrow:
    s_add_u32       s17, s10, s16               // r = pos0 + b
    s_add_u32       s17, s17, 1
    s_lshr_b32      s17, s17, 2                 // nv_b = (r + 1) >> 2
    QLOAD 0, 24
    v_mov_b32       v4, 0
    v_mov_b32       v5, 0
    v_mov_b32       v6, 0
    v_mov_b32       v7, 0
    s_waitcnt       vmcnt(0)
    .irp k, 0,2,4,6,8,10,12,14
      s_waitcnt     lgkmcnt(0)
      QLOAD (\k + 1), 56
      QSTEP \k, 24
      s_waitcnt     lgkmcnt(0)
      .if \k < 14
        QLOAD (\k + 2), 24
      .endif
      QSTEP (\k + 1), 56
    .endr
    // score = fma(relu(dot_h), 1/sqrt(128), score) over h = 0..3, from +0
    v_max_f32       v4, 0, v4
    v_max_f32       v5, 0, v5
    v_max_f32       v6, 0, v6
    v_max_f32       v7, 0, v7
    v_fma_f32       v72, v4, 0x3db504f3, 0
    v_fma_f32       v72, v5, 0x3db504f3, v72
    v_fma_f32       v72, v6, 0x3db504f3, v72
    v_fma_f32       v72, v7, 0x3db504f3, v72
    v_cmp_gt_u32    vcc_lo, s17, v1             // c < nv_b: visible
    v_cndmask_b32   v72, 0xff800000, v72, vcc_lo
    global_store_b32 v3, v72, s[20:21]
    s_add_u32       s18, s18, 2048
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, s22
    s_addc_u32      s21, s21, 0
    s_add_u32       s16, s16, 1
    s_cmp_lt_u32    s16, s11
    s_cbranch_scc1  .Lrow
.Lend:
    s_endpgm
.Lk_qsa_score_end:
.size k_qsa_score, .Lk_qsa_score_end-k_qsa_score

.rodata
.p2align 6
.amdhsa_kernel k_qsa_score
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 40
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 73
    .amdhsa_next_free_sgpr 92
.end_amdhsa_kernel
