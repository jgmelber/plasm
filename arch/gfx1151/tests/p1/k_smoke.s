// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1151/tests/p1/k_smoke.s - P1 trivial kernel for gfx1151 (wave32), the gfx11.5 form of Plasm's k_smoke.
// out[tid] = tid * 3 + base, one work-group of 256 threads.
// Kernarg (12 B): { u64 out, u32 base }. gfx11 has no s_load_b96 (added in gfx12), so b64 + b32.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_smoke
.p2align 8
.type k_smoke,@function
k_smoke:
    s_load_b64      s[4:5], s[0:1], 0x0
    s_load_b32      s6, s[0:1], 0x8
    s_waitcnt       lgkmcnt(0)
    v_mad_u32_u24   v1, v0, 3, s6
    v_lshlrev_b32   v0, 2, v0
    global_store_b32 v0, v1, s[4:5]
    s_endpgm
.Lk_smoke_end:
.size k_smoke, .Lk_smoke_end-k_smoke

.rodata
.p2align 6
.amdhsa_kernel k_smoke
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_kernarg_size 12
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
  - .name: k_smoke
    .symbol: k_smoke.kd
    .kernarg_segment_size: 12
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 8
    .max_flat_workgroup_size: 256
    .args:
      - { .size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global }
      - { .size: 4, .offset: 8, .value_kind: by_value }
...
.end_amdgpu_metadata
