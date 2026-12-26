// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1201/tests/hotswap/k_hs_gen0.s - hot-swap test kernel, generation 0 (golden)
//
// RDNA4 (gfx1201) AMDGPU assembly, Wave32. Contract HS_TEST (kernarg 16 B):
//   +0x00 u64 out   (u32[n])
//   +0x08 u32 base
//   +0x0C u32 n
// Computes out[i] = i * 3 + base for i < n.
// Launch: 256 threads per workgroup, one thread per element.
// Footprint: 4 VGPRs, no LDS, instruction prefetch 1.
// Hazard waits follow what AMD's compiler emits for gfx1201: `s_wait_alu 0xfffe`
// before a vector instruction that depends on an SGPR (or EXEC) written by a
// scalar instruction, and `s_wait_alu 0xfffd` before a reader of a VCC written
// by a vector compare.
// ============================================================================
        .text
        .globl  k_hs_gen0
        .p2align 8
        .type   k_hs_gen0,@function
k_hs_gen0:
        s_mov_b32       s2, ttmp9                       // workgroup index
        s_load_b128     s[4:7], s[0:1], 0x0             // s[4:5] = out, s6 = base, s7 = n
        s_wait_kmcnt    0x0
        s_lshl_b32      s8, s2, 8                       // workgroup * 256
        s_wait_alu      0xfffe
        v_add_nc_u32    v1, s8, v0                      // i = workgroup * 256 + thread
        v_cmp_gt_u32    vcc_lo, s7, v1                  // i < n
        s_wait_alu      0xfffd
        s_and_saveexec_b32 s9, vcc_lo
        s_cbranch_execz .Ldone
        s_wait_alu      0xfffe
        v_mad_u32_u24   v2, v1, 3, s6                   // i * 3 + base
        v_lshlrev_b32   v3, 2, v1                       // i * 4
        global_store_b32 v3, v2, s[4:5]                 // out[i]
.Ldone:
        s_endpgm
.Lend:
        .size   k_hs_gen0, .Lend-k_hs_gen0

        .rodata
        .p2align 6
        .amdhsa_kernel k_hs_gen0
                .amdhsa_group_segment_fixed_size 0
                .amdhsa_private_segment_fixed_size 0
                .amdhsa_kernarg_size 16
                .amdhsa_user_sgpr_count 2
                .amdhsa_user_sgpr_kernarg_segment_ptr 1
                .amdhsa_next_free_vgpr 4
                .amdhsa_next_free_sgpr 10
                .amdhsa_float_denorm_mode_32 3
                .amdhsa_float_denorm_mode_16_64 3
                .amdhsa_inst_pref_size 1
        .end_amdhsa_kernel
