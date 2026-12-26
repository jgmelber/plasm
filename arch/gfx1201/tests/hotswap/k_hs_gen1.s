// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1201/tests/hotswap/k_hs_gen1.s - hot-swap test kernel, generation 1
//
// RDNA4 (gfx1201) AMDGPU assembly, Wave32. Same contract as k_hs_gen0.s
// (kernarg { u64 out, u32 base, u32 n }), different computation and a different
// resource footprint, so that a stale instruction cache or a stale RSRC register
// from generation 0 changes the output:
//   t(i)   = (i ^ 0x00A5A5A5) * 7 + base
//   out[i] = t(i) + 2 * t(mirror(i)),  mirror(i) = workgroup * 64 + (63 - thread)
// t of the mirror thread travels through LDS across a workgroup barrier, and
// every value that is live across the barrier sits in v40..v47.
// Launch: 64 threads per workgroup (2 waves), one thread per element.
// Footprint: 48 VGPRs, 256 B LDS, instruction prefetch 2.
// Hazard waits follow what AMD's compiler emits for gfx1201: `s_wait_alu 0xfffe`
// before a vector instruction that depends on an SGPR (or EXEC) written by a
// scalar instruction, and `s_wait_alu 0xfffd` before a reader of a VCC written
// by a vector compare.
// ============================================================================
        .text
        .globl  k_hs_gen1
        .p2align 8
        .type   k_hs_gen1,@function
k_hs_gen1:
        s_mov_b32       s2, ttmp9                       // workgroup index
        s_load_b128     s[4:7], s[0:1], 0x0             // s[4:5] = out, s6 = base, s7 = n
        s_wait_kmcnt    0x0
        s_lshl_b32      s8, s2, 6                       // workgroup * 64
        s_mov_b32       s10, 0x00a5a5a5
        s_wait_alu      0xfffe
        v_add_nc_u32    v41, s8, v0                     // i
        v_xor_b32       v44, s10, v41                   // i ^ K
        v_mad_u32_u24   v40, v44, 7, s6                 // t = (i ^ K) * 7 + base
        v_lshlrev_b32   v45, 2, v0                      // thread * 4
        ds_store_b32    v45, v40                        // LDS[thread] = t   (every thread, also past n)
        s_wait_dscnt    0x0
        s_barrier_signal -1
        s_barrier_wait  -1
        v_sub_nc_u32    v46, 63, v0                     // mirror thread
        v_lshlrev_b32   v46, 2, v46
        ds_load_b32     v47, v46                        // t(mirror)
        s_wait_dscnt    0x0
        v_lshlrev_b32   v47, 1, v47
        v_add_nc_u32    v40, v40, v47                   // t + 2 * t(mirror)
        v_cmp_gt_u32    vcc_lo, s7, v41                 // i < n
        s_wait_alu      0xfffd
        s_and_saveexec_b32 s9, vcc_lo
        s_cbranch_execz .Ldone
        s_wait_alu      0xfffe
        v_lshlrev_b32   v45, 2, v41                     // i * 4
        global_store_b32 v45, v40, s[4:5]               // out[i]
.Ldone:
        s_endpgm
.Lend:
        .size   k_hs_gen1, .Lend-k_hs_gen1

        .rodata
        .p2align 6
        .amdhsa_kernel k_hs_gen1
                .amdhsa_group_segment_fixed_size 256
                .amdhsa_private_segment_fixed_size 0
                .amdhsa_kernarg_size 16
                .amdhsa_user_sgpr_count 2
                .amdhsa_user_sgpr_kernarg_segment_ptr 1
                .amdhsa_next_free_vgpr 48
                .amdhsa_next_free_sgpr 11
                .amdhsa_float_denorm_mode_32 3
                .amdhsa_float_denorm_mode_16_64 3
                .amdhsa_inst_pref_size 2
        .end_amdhsa_kernel
