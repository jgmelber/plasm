; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/runtime/kfd_consts.inc - Linux AMDKFD ioctl ABI & GFX1250 PM4 Layout
;
; Target: gfx1250-strict, 256 CUs, Wave32
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_exit                60
%define SYS_openat              257

%define AT_FDCWD                -100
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
; Kernarg segments: executable like code. With kernarg preload (descriptor +0x3A) the CP's fetch unit (CPF) copies
; kernarg dwords into user SGPRs and takes a permission fault (queue hang) on a non-executable mapping.
%define KFD_ALLOC_KERNARG       (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)

; --- KFD_IOC_QUEUE_TYPE ---
%define KFD_QUEUE_TYPE_COMPUTE      0
%define KFD_QUEUE_TYPE_COMPUTE_AQL  2

; --- GFX12 / GFX1250 PM4 SH_REG offsets (relative to SET_SH_REG_START 0x2C00) ---
%define SH_COMPUTE_START_X          0x0204
%define SH_COMPUTE_NUM_THREAD_X     0x0207
%define SH_COMPUTE_PGM_LO           0x020C
%define SH_COMPUTE_PGM_RSRC1        0x0212
%define SH_COMPUTE_RESOURCE_LIMITS  0x0215
%define SH_COMPUTE_TMPRING_SIZE     0x0218
%define SH_COMPUTE_RESTART_X        0x021B
%define SH_COMPUTE_PGM_RSRC3        0x0228
%define SH_COMPUTE_USER_DATA_0      0x0240

; --- GFX12 / GFX1250 PM4 Packet Headers & Flags ---
%define PM4_NOP_1DW                 0xFFFF1000
%define PM4_EVENT_WRITE_CS_FLUSH    0xC0004600
%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x80000407
%define PM4_ACQUIRE_MEM_HDR         0xC0065800
%define PM4_GCR_BAR_GFX12           0x000101C0  ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB
%define PM4_GCR_SYS_GFX12           0x0001C1C1  ; +GL2_WB|GL2_INV|GLI_INV
%define PM4_RELEASE_MEM_HDR         0xC0064900
%define PM4_RELEASE_MEM_DW1         0x06600514  ; EOP_TS + GL2_WB|GL2_INV
%define PM4_RELEASE_MEM_DW2         0x40000000  ; 64-bit immediate write to mem
%define PM4_DISPATCH_DIRECT_SC      0xC0031502  ; ShaderCompute bit=1
%define PM4_DISPATCH_INIT_WAVE32    0x00008005  ; COMPUTE_SHADER_EN|FORCE_START|WAVE32
%define PM4_IT_INDIRECT_BUFFER      0x3F
%define PM4_INDIRECT_BUFFER_HDR     0xC0023F00  ; TYPE3(IT_INDIRECT_BUFFER=0x3F, count=2 -> 4 dws)
%define PM4_IB_SIZE_MASK            0x000FFFFF  ; bits [19:0] = IB_SIZE in dwords
%define PM4_IB_VALID                0x00800000  ; bit 23 = INDIRECT_BUFFER_VALID (GFX12/1250 MEC)

; --- Distinct negative error code for GPU wait/sync timeout (outside Linux -errno [-4095..-1]) ---
%define KFD_ERR_WAIT_TIMEOUT        -4097
