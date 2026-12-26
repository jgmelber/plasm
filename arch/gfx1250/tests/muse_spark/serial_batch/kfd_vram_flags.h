// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * kfd_vram_flags.h - Canonical C definitions matching arch/gfx1250/runtime/kfd_consts.inc:39-54
 * and serving/muse_batch_816b.asm:43.
 *
 * Single source of truth for all C programs calling kfd_mgpu_alloc_vram().
 */
#ifndef PLASM_KFD_VRAM_FLAGS_H
#define PLASM_KFD_VRAM_FLAGS_H

#define KFD_MEM_VRAM            0x00000001u
#define KFD_MEM_GTT             0x00000002u
#define KFD_MEM_DOORBELL        0x00000008u
#define KFD_MEM_UNCACHED        0x02000000u
#define KFD_MEM_COHERENT        0x04000000u
#define KFD_MEM_AQL_QUEUE       0x08000000u
#define KFD_MEM_NO_SUBSTITUTE   0x10000000u
#define KFD_MEM_PUBLIC          0x20000000u
#define KFD_MEM_EXECUTABLE      0x40000000u
#define KFD_MEM_WRITABLE        0x80000000u

#define KFD_ALLOC_VRAM          (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_PUBLIC   (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_EXEC     (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)

/* Compile-time sanity checks against kfd_consts.inc bit layout */
_Static_assert(KFD_ALLOC_VRAM_PUBLIC == 0xB0000001u, "KFD_ALLOC_VRAM_PUBLIC mismatch");
_Static_assert(KFD_ALLOC_VRAM_EXEC   == 0xF0000001u, "KFD_ALLOC_VRAM_EXEC mismatch");

#endif /* PLASM_KFD_VRAM_FLAGS_H */
