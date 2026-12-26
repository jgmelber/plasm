// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1201/tests/hotswap/k_hs_gen2.s - hot-swap test kernel, generation 2
//
// RDNA4 (gfx1201) AMDGPU assembly, Wave32. Same contract as k_hs_gen0.s
// (kernarg { u64 out, u32 base, u32 n }), a third computation, footprint and
// launch shape (each thread writes four elements):
//   u(t)   = t ^ 0x5A5A5A5A,                 t = workgroup * 128 + thread
//   out[e] = e * 0x9E3779B1 + u(mirror(e / 4)) + base,
//            mirror(t) = workgroup * 128 + (127 - thread)
// u of the mirror thread travels through LDS at byte offsets 3584..4095, which
// lie outside the LDS allocation of generations 0 and 1.
// Launch: 128 threads per workgroup (4 waves), one thread per four elements.
// Footprint: 24 VGPRs, 4096 B LDS, instruction prefetch 3.
// Hazard waits follow what AMD's compiler emits for gfx1201: `s_wait_alu 0xfffe`
// before a vector instruction that depends on an SGPR (or EXEC) written by a
// scalar instruction, and `s_wait_alu 0xfffd` before a reader of a VCC written
// by a vector compare.
// ============================================================================
        .macro  HS_STORE k
        v_add_nc_u32    v20, \k, v17                    // e = 4 * t + k
        v_cmp_gt_u32    vcc_lo, s7, v20                 // e < n
        s_wait_alu      0xfffd
        s_and_saveexec_b32 s9, vcc_lo
        s_wait_alu      0xfffe
        v_mul_lo_u32    v21, v20, s12                   // e * C
        v_add_nc_u32    v21, v21, v18                   // + u(mirror) + base
        v_lshlrev_b32   v22, 2, v20                     // e * 4
        global_store_b32 v22, v21, s[4:5]               // out[e]
        s_mov_b32       exec_lo, s9
        s_wait_alu      0xfffe
        .endm

        .text
        .globl  k_hs_gen2
        .p2align 8
        .type   k_hs_gen2,@function
k_hs_gen2:
        s_mov_b32       s2, ttmp9                       // workgroup index
        s_load_b128     s[4:7], s[0:1], 0x0             // s[4:5] = out, s6 = base, s7 = n
        s_wait_kmcnt    0x0
        s_lshl_b32      s8, s2, 7                       // workgroup * 128
        s_mov_b32       s10, 0x5a5a5a5a
        s_mov_b32       s12, 0x9e3779b1
        s_wait_alu      0xfffe
        v_add_nc_u32    v16, s8, v0                     // t
        v_lshlrev_b32   v17, 2, v16                     // 4 * t
        v_xor_b32       v19, s10, v16                   // u(t)
        v_lshlrev_b32   v23, 2, v0                      // thread * 4
        ds_store_b32    v23, v19 offset:0xe00                // LDS[3584 + thread * 4] = u(t)
        s_wait_dscnt    0x0
        s_barrier_signal -1
        s_barrier_wait  -1
        v_sub_nc_u32    v23, 0x7f, v0                   // mirror thread
        v_lshlrev_b32   v23, 2, v23
        ds_load_b32     v18, v23 offset:0xe00                // u(mirror)
        s_wait_dscnt    0x0
        v_add_nc_u32    v18, s6, v18                    // u(mirror) + base
        HS_STORE 0
        HS_STORE 1
        HS_STORE 2
        HS_STORE 3
        s_endpgm
.Lend:
        .size   k_hs_gen2, .Lend-k_hs_gen2

        .rodata
        .p2align 6
        .amdhsa_kernel k_hs_gen2
                .amdhsa_group_segment_fixed_size 4096
                .amdhsa_private_segment_fixed_size 0
                .amdhsa_kernarg_size 16
                .amdhsa_user_sgpr_count 2
                .amdhsa_user_sgpr_kernarg_segment_ptr 1
                .amdhsa_next_free_vgpr 24
                .amdhsa_next_free_sgpr 13
                .amdhsa_float_denorm_mode_32 3
                .amdhsa_float_denorm_mode_16_64 3
                .amdhsa_inst_pref_size 3
        .end_amdhsa_kernel
