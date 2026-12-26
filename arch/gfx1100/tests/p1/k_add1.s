// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1100/tests/p1/k_add1.s - P1 coherence kernel for gfx11.0 (wave32).
// buf[wg*256 + tid] += 1. Kernarg (8 B): { u64 buf }. The build reserves user SGPRs
// and inserts s_mov_b32 s2, s15 to put workgroup id X where this body expects it.
// Each dispatch reads what the previous dispatch wrote, possibly on another CU or shader array,
// so a missing GL0/GL1 invalidate between dispatches shows as a wrong count.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
.text
.globl k_add1
.p2align 8
.type k_add1,@function
k_add1:
    s_load_b64      s[4:5], s[0:1], 0x0
    s_lshl_b32      s3, s2, 8
    v_add_nc_u32    v0, s3, v0
    v_lshlrev_b32   v0, 2, v0
    s_waitcnt       lgkmcnt(0)
    global_load_b32 v1, v0, s[4:5]
    s_waitcnt       vmcnt(0)
    v_add_nc_u32    v1, 1, v1
    global_store_b32 v0, v1, s[4:5]
    s_endpgm
.Lk_add1_end:
.size k_add1, .Lk_add1_end-k_add1

.rodata
.p2align 6
.amdhsa_kernel k_add1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 8
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 8
    .amdhsa_next_free_sgpr 8
.end_amdhsa_kernel

// Code object metadata, needed only by ROCr's loader (hsa_ref.c). mkblob.py ignores it.
.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: k_add1
    .symbol: k_add1.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 8
    .max_flat_workgroup_size: 256
    .args:
      - { .size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global }
...
.end_amdgpu_metadata
