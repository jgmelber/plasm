// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1201/tests/hotswap/k_hs_gen3.s - hot-swap test kernel, generation 3
//
// RDNA4 (gfx1201) AMDGPU assembly, Wave32. Same contract as k_hs_gen0.s
// (kernarg { u64 out, u32 base, u32 n }). This one needs more LDS than its
// descriptor allocates: the launch has to ask for it (hs_enqueue lds_bytes),
// and the bundle allows that up to its dynamic maximum of 8192 bytes.
//   t(i)   = (i ^ 0x003C3C3C) * 5 + base
//   out[i] = t(i) + 3 * t(mirror(i)),  mirror(i) = workgroup * 64 + (63 - thread)
// t of the mirror thread travels through LDS across a workgroup barrier, at byte
// 0x1800 + 4 * thread: beyond the 512 static bytes, inside what the launch asks
// for. The address is computed in a register and is not an instruction offset:
// the static gate holds constant LDS offsets to the static allocation.
// Launched with the static size only, the stores are out of range and the output
// is wrong (t(i) alone), so a launch that lost its LDS request cannot pass.
// Launch: 64 threads per workgroup (2 waves), one thread per element.
// Footprint: 16 VGPRs, 512 B static LDS (at least 6400 B per launch), instruction prefetch 4.
// Hazard waits follow what AMD's compiler emits for gfx1201: `s_wait_alu 0xfffe`
// before a vector instruction that depends on an SGPR (or EXEC) written by a
// scalar instruction, and `s_wait_alu 0xfffd` before a reader of a VCC written
// by a vector compare.
// ============================================================================
        .text
        .globl  k_hs_gen3
        .p2align 8
        .type   k_hs_gen3,@function
k_hs_gen3:
        s_mov_b32       s2, ttmp9                       // workgroup index
        s_load_b128     s[4:7], s[0:1], 0x0             // s[4:5] = out, s6 = base, s7 = n
        s_wait_kmcnt    0x0
        s_lshl_b32      s8, s2, 6                       // workgroup * 64
        s_mov_b32       s10, 0x003c3c3c
        s_mov_b32       s11, 0x1800                     // LDS byte where the mirror slots start
        s_wait_alu      0xfffe
        v_add_nc_u32    v9, s8, v0                      // i
        v_xor_b32       v10, s10, v9                    // i ^ K
        v_mad_u32_u24   v8, v10, 5, s6                  // t = (i ^ K) * 5 + base
        v_lshlrev_b32   v11, 2, v0                      // thread * 4
        v_add_nc_u32    v11, s11, v11                   // 0x1800 + thread * 4
        ds_store_b32    v11, v8                         // LDS slot of this thread = t   (every thread, also past n)
        s_wait_dscnt    0x0
        s_barrier_signal -1
        s_barrier_wait  -1
        v_sub_nc_u32    v12, 63, v0                     // mirror thread
        v_lshlrev_b32   v12, 2, v12
        v_add_nc_u32    v12, s11, v12
        ds_load_b32     v13, v12                        // t(mirror)
        s_wait_dscnt    0x0
        v_lshlrev_b32   v14, 1, v13
        v_add_nc_u32    v14, v14, v13                   // 3 * t(mirror)
        v_add_nc_u32    v8, v8, v14                     // t + 3 * t(mirror)
        v_cmp_gt_u32    vcc_lo, s7, v9                  // i < n
        s_wait_alu      0xfffd
        s_and_saveexec_b32 s9, vcc_lo
        s_cbranch_execz .Ldone
        s_wait_alu      0xfffe
        v_lshlrev_b32   v15, 2, v9                      // i * 4
        global_store_b32 v15, v8, s[4:5]                // out[i]
.Ldone:
        s_endpgm
.Lend:
        .size   k_hs_gen3, .Lend-k_hs_gen3

        .rodata
        .p2align 6
        .amdhsa_kernel k_hs_gen3
                .amdhsa_group_segment_fixed_size 512
                .amdhsa_private_segment_fixed_size 0
                .amdhsa_kernarg_size 16
                .amdhsa_user_sgpr_count 2
                .amdhsa_user_sgpr_kernarg_segment_ptr 1
                .amdhsa_next_free_vgpr 16
                .amdhsa_next_free_sgpr 12
                .amdhsa_float_denorm_mode_32 3
                .amdhsa_float_denorm_mode_16_64 3
                .amdhsa_inst_pref_size 4
        .end_amdhsa_kernel
