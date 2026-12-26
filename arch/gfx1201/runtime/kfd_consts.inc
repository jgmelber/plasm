; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/runtime/kfd_consts.inc - Linux 7.0 AMDKFD ioctl ABI & HSA AQL Layout
;
; Verified directly against /usr/include/linux/kfd_ioctl.h on the development host.
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_access              21
%define SYS_exit                60
%define SYS_clock_gettime       228
%define SYS_openat              257

%define AT_FDCWD                -100
%define R_OK                    4
%define CLOCK_MONOTONIC         1
%define O_RDONLY                0
%define O_RDWR                  2
%define O_CLOEXEC               0x80000

%define PROT_READ               1
%define PROT_WRITE              2
%define MAP_SHARED              0x01
%define MAP_FIXED               0x10

; --- AMDKFD ioctl command numbers ---
%define AMDKFD_IOC_GET_VERSION              0x80084b01
%define AMDKFD_IOC_CREATE_QUEUE             0xc0604b02
%define AMDKFD_IOC_DESTROY_QUEUE            0xc0084b03
%define AMDKFD_IOC_GET_PROCESS_APERTURES    0xc0104b14
%define AMDKFD_IOC_ACQUIRE_VM               0x40084b15
%define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU      0xc0284b16
%define AMDKFD_IOC_FREE_MEMORY_OF_GPU       0x40084b17
%define AMDKFD_IOC_MAP_MEMORY_TO_GPU        0xc0184b18
%define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU    0xc0184b19

; --- KFD_IOC_ALLOC_MEM_FLAGS ---
%define KFD_MEM_VRAM            0x00000001
%define KFD_MEM_GTT             0x00000002
%define KFD_MEM_DOORBELL        0x00000008
%define KFD_MEM_MMIO_REMAP      0x00000010      ; the HDP flush register page (kfd_hdp_flush)
%define KFD_MEM_UNCACHED        0x02000000
%define KFD_MEM_COHERENT        0x04000000
%define KFD_MEM_AQL_QUEUE       0x08000000
%define KFD_MEM_NO_SUBSTITUTE   0x10000000
%define KFD_MEM_PUBLIC          0x20000000
%define KFD_MEM_EXECUTABLE      0x40000000
%define KFD_MEM_WRITABLE        0x80000000

; --- Convenience allocation flag presets for kfd_alloc ---
%define KFD_ALLOC_GTT_COHERENT  (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
%define KFD_ALLOC_GTT_EXEC      (KFD_ALLOC_GTT_COHERENT | KFD_MEM_EXECUTABLE)
%define KFD_ALLOC_VRAM          (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_NO_SUBSTITUTE)
%define KFD_ALLOC_VRAM_PUBLIC   (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
; Kernel code the GPU may execute but not write (no KFD_MEM_WRITABLE: the GPU page-table entries
; get no write bit; the CPU mapping stays writable for the loader). Used for hot-swap bundles.
%define KFD_ALLOC_VRAM_CODE_RO  (KFD_MEM_VRAM | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE | KFD_MEM_EXECUTABLE)
%define KFD_ALLOC_GTT_CODE_RO   (KFD_MEM_GTT | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED | KFD_MEM_EXECUTABLE)

; --- KFD_PGM_*: the program record of kfd_enqueue_pgm ---
%define KFD_PGM_CODE_VA         0x00            ; u64 GPU address of the first instruction (a multiple of 256);
                                                ;     it identifies the program to the SH-register cache
%define KFD_PGM_RSRC1           0x08            ; u32 compute_pgm_rsrc1
%define KFD_PGM_RSRC2           0x0C            ; u32 compute_pgm_rsrc2 (its LDS_SIZE field is set per launch)
%define KFD_PGM_RSRC3           0x10            ; u32 compute_pgm_rsrc3
%define KFD_PGM_LDS             0x14            ; u32 static LDS bytes (group_segment_fixed_size)
%define KFD_PGM_BYTES           0x18

; --- KFD_IOC_QUEUE_TYPE ---
%define KFD_QUEUE_TYPE_COMPUTE      0
%define KFD_QUEUE_TYPE_COMPUTE_AQL  2

; --- GFX12 (RDNA4) PM4 SH_REG offsets (relative to SET_SH_REG_START 0x2C00) ---
%define SH_COMPUTE_START_X          0x0204
%define SH_COMPUTE_NUM_THREAD_X     0x0207
%define SH_COMPUTE_PGM_LO           0x020C
%define SH_COMPUTE_PGM_RSRC1        0x0212
%define SH_COMPUTE_RESOURCE_LIMITS  0x0215
%define SH_COMPUTE_TMPRING_SIZE     0x0218
%define SH_COMPUTE_RESTART_X        0x021B
%define SH_COMPUTE_PGM_RSRC3        0x0228
%define SH_COMPUTE_USER_DATA_0      0x0240

; --- GFX12 (RDNA4) PM4 Packet Headers & Flags ---
%define PM4_NOP_1DW                 0xFFFF1000
%define PM4_EVENT_WRITE_CS_FLUSH    0xC0004600
%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x80000407
%define PM4_ACQUIRE_MEM_HDR         0xC0065800
%define PM4_RELEASE_MEM_HDR         0xC0064900
%define PM4_DISPATCH_DIRECT_SC      0xC0031502  ; ShaderCompute bit=1
%define PM4_DISPATCH_INIT_WAVE32    0x00008005  ; COMPUTE_SHADER_EN|FORCE_START|WAVE32

; ACQUIRE_MEM dword 7, GCR_CNTL [18:0]: one bit per cache operation
; (Linux drivers/gpu/drm/amd/amdgpu/nvd.h, PACKET3_ACQUIRE_MEM_GCR_CNTL_*).
%define GCR_GLI_INV_ALL             (1 << 0)    ; [1:0] = 1: invalidate the whole instruction cache
%define GCR_GLM_WB                  (1 << 4)    ; metadata cache: write back
%define GCR_GLM_INV                 (1 << 5)    ;                 invalidate
%define GCR_GLK_WB                  (1 << 6)    ; scalar data cache: write back
%define GCR_GLK_INV                 (1 << 7)    ;                    invalidate
%define GCR_GLV_INV                 (1 << 8)    ; vector data cache: invalidate
%define GCR_GL1_INV                 (1 << 9)    ; L1: invalidate
%define GCR_GL2_INV                 (1 << 14)   ; L2: invalidate
%define GCR_GL2_WB                  (1 << 15)   ;     write back
%define GCR_SEQ_FORWARD             (1 << 16)   ; [17:16] = 1 (FORWARD): the operations are sequenced, not parallel

; What the Linux gfx12 driver requests to make memory consistent for the commands that follow
; (gfx_v12_0_emit_mem_sync): L2, metadata, L1, vector, scalar and instruction caches. 0x0000C3B1.
%define PM4_GCR_MEM_SYNC_GFX12      (GCR_GL2_INV | GCR_GL2_WB | GCR_GLM_INV | GCR_GLM_WB | GCR_GL1_INV | \
                                     GCR_GLV_INV | GCR_GLK_INV | GCR_GLI_INV_ALL)
; System-scope acquire of this runtime: every bit of the above, plus the two bits its barriers
; have always carried on this hardware (forward sequencing and the scalar-cache write-back), so
; that it is a superset of both. Used at the start of every batch, for the SYS barrier class and
; by kfd_cache_flush after kernel code changed. 0x0001C3F1.
%define PM4_GCR_SYS_GFX12           (PM4_GCR_MEM_SYNC_GFX12 | GCR_SEQ_FORWARD | GCR_GLK_WB)
; Agent-scope barrier between dispatches of one batch: the data caches a kernel writes. 0x000101C0.
%define PM4_GCR_BAR_GFX12           (GCR_SEQ_FORWARD | GCR_GLV_INV | GCR_GLK_INV | GCR_GLK_WB)

; RELEASE_MEM dword 1 (nvd.h PACKET3_RELEASE_MEM_*), the fence of gfx_v12_0_ring_emit_fence:
; a timestamp event at the end of the pipe that writes L2 back. It invalidates nothing; the
; invalidation after a fence is the ACQUIRE_MEM in front of the next dispatch. 0x06600514.
%define RELEASE_MEM_EVENT_CACHE_FLUSH_AND_INV_TS 0x14   ; [5:0]  event type
%define RELEASE_MEM_EVENT_INDEX_EOP (5 << 8)    ; [11:8] event index 5
%define RELEASE_MEM_GCR_GL2_WB      (1 << 21)   ; L2: write back
%define RELEASE_MEM_GCR_SEQ         (1 << 22)   ; sequence the cache operations
%define RELEASE_MEM_CACHE_POLICY_BYPASS (3 << 25)
%define PM4_RELEASE_MEM_DW1         (RELEASE_MEM_GCR_SEQ | RELEASE_MEM_GCR_GL2_WB | RELEASE_MEM_CACHE_POLICY_BYPASS | \
                                     RELEASE_MEM_EVENT_INDEX_EOP | RELEASE_MEM_EVENT_CACHE_FLUSH_AND_INV_TS)
%define PM4_RELEASE_MEM_DW2         0x40000000  ; DATA_SEL = 2: write the 64-bit value; no interrupt

%if PM4_GCR_MEM_SYNC_GFX12 != 0x0000C3B1 || PM4_GCR_SYS_GFX12 != 0x0001C3F1 || PM4_GCR_BAR_GFX12 != 0x000101C0
%error "kfd_consts.inc: a GCR_CNTL mask is not the reviewed value"
%endif
%if PM4_RELEASE_MEM_DW1 != 0x06600514
%error "kfd_consts.inc: RELEASE_MEM dword 1 is not the reviewed value"
%endif

; --- KFD topology ---
%define KFD_HEAP_FB_PUBLIC          1           ; mem_banks heap_type: all VRAM is CPU-visible (large BAR)

; --- Legacy HSA AQL constants (kept for source compatibility) ---
%define AQL_HDR_KERNEL_DISPATCH         0x0B02
%define AQL_HDR_KERNEL_DISPATCH_NOBAR   0x0A02
%define AQL_HDR_KERNEL_DISPATCH_SYS     0x1502
%define AQL_HDR_BARRIER_AND             0x1503
%define AMD_SIGNAL_KIND_USER            1

; --- runtime: gfx1201 multi-GPU discovery and PM4 memory-to-memory DMA ---
%define KFD_MGPU_ALL_VISIBLE            (1 << 31)
%define PM4_MGPU_DMA_DATA_HDR           0xC0055000
%define PM4_MGPU_DMA_SYNC_L2            ((1 << 31) | (3 << 29) | (3 << 20))

; --- runtime: fence graphics VM initialization before a large-BAR ACQUIRE_VM ---
%define MGPU_DRM_SYNCOBJ_CREATE         0xC00864BF
%define MGPU_DRM_SYNCOBJ_DESTROY        0xC00864C0
%define MGPU_DRM_SYNCOBJ_WAIT           0xC02864C3
%define MGPU_DRM_GEM_CREATE             0xC0206440
%define MGPU_DRM_GEM_VA                 0x40406448
%define MGPU_DRM_GEM_CLOSE              0x40086409
