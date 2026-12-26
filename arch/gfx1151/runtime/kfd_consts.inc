; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1151/runtime/kfd_consts.inc - AMDKFD ioctl ABI and PM4 values for gfx1151 (RDNA 3.5 APU)
;
; Host runtime of the gfx1151 port. Same symbol names as Plasm's arch/gfx1201/runtime/kfd_consts.inc,
; so the engines build unchanged. Sources for every value (Linux a05103f5, 2026-12-09):
;   ioctl numbers, structs, flags : include/uapi/linux/kfd_ioctl.h:414-428, 1596-1668
;   PM4 opcodes and GCR fields    : drivers/gpu/drm/amd/amdgpu/nvd.h:48-61, 326-389, 447-526
;   SH register offsets           : include/asic_reg/gc/gc_11_5_0_offset.h (same dword offsets
;                                   and BASE_IDX as gc_12_0_0_offset.h, so unchanged from gfx12)
;   gfx11 cache flush masks       : drivers/gpu/drm/amd/amdgpu/gfx_v11_0.c gfx_v11_0_emit_mem_sync,
;                                   gfx_v11_0_ring_emit_fence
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
%define SYS_nanosleep           35
%define SYS_fork                57
%define SYS_wait4               61
%define SYS_exit_group          231
%define F_OK                    0
%define SYS_getpid              39
%define SYS_kill                62
%define SYS_close_range         436
%define SYS_prctl               157
%define PR_SET_PDEATHSIG        1
%define WNOHANG                 1
%define WUNTRACED               2
%define SIGKILL                 9
%define SIGSTOP                 19
%define EINTR                   4
%define ENOENT                  2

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
%define AMDKFD_IOC_GET_PROCESS_APERTURES_NEW 0xc0104b14  ; ioctl 0x14 is the _NEW form (kfd_ioctl.h:1653-1655); unused
%define AMDKFD_IOC_ACQUIRE_VM               0x40084b15
%define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU      0xc0284b16
%define AMDKFD_IOC_FREE_MEMORY_OF_GPU       0x40084b17
%define AMDKFD_IOC_MAP_MEMORY_TO_GPU        0xc0184b18
%define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU    0xc0184b19
%define AMDKFD_IOC_CREATE_EVENT             0xc0204b08  ; _IOWR('K', 0x08, 32 B)
%define AMDKFD_IOC_WAIT_EVENTS              0xc0184b0c  ; _IOWR('K', 0x0C, 24 B)
%define KFD_IOC_EVENT_MEMORY                8           ; GPU VM fault (memory exception) event
%define AMDKFD_IOC_DESTROY_EVENT            0x40084b09  ; _IOW('K', 0x09, 8 B)
%define AMDKFD_IOC_RESET_EVENT              0x40084b0b  ; _IOW('K', 0x0B, 8 B)

; --- kfd_init / kfd_queue_start_rc queue-start error codes (distinct from kfd_init's own -1..-14) ---
%define KFD_E_QSTART_CREATE     -16     ; queue memory or CREATE_QUEUE failed
%define KFD_E_QSTART_FAULT      -17     ; GPU VM fault while MES mapped the queue
%define KFD_E_QSTART_FENCE      -18     ; the start fence timed out or faulted

; --- KFD_IOC_ALLOC_MEM_FLAGS ---
%define KFD_MEM_VRAM            0x00000001
%define KFD_MEM_GTT             0x00000002
%define KFD_MEM_DOORBELL        0x00000008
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

; --- KFD_IOC_QUEUE_TYPE ---
%define KFD_QUEUE_TYPE_COMPUTE      0
%define KFD_QUEUE_TYPE_COMPUTE_AQL  2

; --- PM4 SH_REG offsets (relative to SET_SH_REG_START 0x2C00), identical on gfx11.5 and gfx12:
;     regCOMPUTE_PGM_LO 0x1bac + GC base 0x1260 = 0x2e0c -> 0x20c, etc. ---
%define SH_COMPUTE_START_X          0x0204
%define SH_COMPUTE_NUM_THREAD_X     0x0207
%define SH_COMPUTE_PGM_LO           0x020C
%define SH_COMPUTE_PGM_RSRC1        0x0212
%define SH_COMPUTE_RESOURCE_LIMITS  0x0215
%define SH_COMPUTE_TMPRING_SIZE     0x0218
%define SH_COMPUTE_RESTART_X        0x021B
%define SH_COMPUTE_PGM_RSRC3        0x0228
%define SH_COMPUTE_USER_DATA_0      0x0240

; --- PM4 packet headers (nvd.h PACKET3(op,n) = 3<<30 | n<<16 | op<<8; +2 = SHADER_TYPE compute) ---
%define PM4_NOP_1DW                 0xFFFF1000  ; type-3 NOP, count 0x3FFF form used as 1-dword filler
%define PM4_EVENT_WRITE_CS_FLUSH    0xC0004600  ; PACKET3(EVENT_WRITE 0x46, 0)
; Plasm's gfx12 value is 0x80000407 (bit 31 set). nvd.h:326-343 defines no bit 31 field in the gfx11
; EVENT_WRITE dword (bits 30:29 are SAMP_PLST_CNTR_MODE), so the shim uses the plain form.
%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x00000407  ; EVENT_TYPE CS_PARTIAL_FLUSH(7) | EVENT_INDEX(4)
%define PM4_ACQUIRE_MEM_HDR         0xC0065800  ; PACKET3(ACQUIRE_MEM 0x58, 6)
; GCR_CNTL (nvd.h:458-489): GLI_INV b0, GLM_WB b4, GLM_INV b5, GLK_WB b6, GLK_INV b7, GLV_INV b8,
; GL1_INV b9, GL2_INV b14, GL2_WB b15, SEQ b17:16.
; gfx11.5 has a GL1 cache per shader array, so every acquire adds GL1_INV, as the kernel
; (gfx_v11_0_emit_mem_sync) and ROCr (amd_gpu_agent.cpp:3966-3971, gfx10+ invalidate) both do.
; BAR (between dependent dispatches): Plasm's gfx12 0x101C0 + GL1_INV.
%define PM4_GCR_BAR_GFX12           0x000103C0  ; SEQ(1)|GL1_INV|GLV_INV|GLK_INV|GLK_WB
; SYS (start of a batch, after CPU writes): the full gfx_v11_0_emit_mem_sync mask + GLK_WB + SEQ(1).
%define PM4_GCR_SYS_GFX12           0x0001C3F1  ; SEQ(1)|GL2_WB|GL2_INV|GL1_INV|GLV_INV|GLK_INV|GLK_WB|GLM_INV|GLM_WB|GLI_INV
%define PM4_RELEASE_MEM_HDR         0xC0064900  ; PACKET3(RELEASE_MEM 0x49, 6)
; RELEASE_MEM dw1 as gfx_v11_0_ring_emit_fence: EVENT CACHE_FLUSH_AND_INV_TS(0x14) | INDEX(5) |
; GCR_GLM_WB(b12) | GCR_GLM_INV(b13, "must be set with GLM_WB") | GCR_GL2_WB(b21) | GCR_SEQ(b22) | CACHE_POLICY(3)<<25.
%define PM4_RELEASE_MEM_DW1         0x06603514
%define PM4_RELEASE_MEM_DW2         0x40000000  ; DATA_SEL(2) = 64-bit data, INT_SEL(0), DST_SEL(0) memory
%define PM4_DISPATCH_DIRECT_SC      0xC0031502  ; PACKET3_COMPUTE(DISPATCH_DIRECT 0x15, 3)
%define PM4_DISPATCH_INIT_WAVE32    0x00008005  ; COMPUTE_SHADER_EN b0 | FORCE_START_AT_000 b2 | CS_W32_EN b15 (gc_11_5_0_sh_mask.h)

; --- Legacy HSA AQL constants (kept for source compatibility) ---
%define AQL_HDR_KERNEL_DISPATCH         0x0B02
%define AQL_HDR_KERNEL_DISPATCH_NOBAR   0x0A02
%define AQL_HDR_KERNEL_DISPATCH_SYS     0x1502
%define AQL_HDR_BARRIER_AND             0x1503
%define AMD_SIGNAL_KIND_USER            1
