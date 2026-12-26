; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/runtime/kfd_mgpu.asm - Pure x86-64 NASM 8-GPU /dev/kfd 3-XCC AQL
;
; Zero-libc, zero-ROCm, zero-RCCL multi-GPU driver for up to 8x gfx1250
; (gfx1250, SPX 4-GPU or DPX 8-GPU TP8/EP8).
; Uses KFD_QUEUE_TYPE_COMPUTE_AQL (= 2) so every kernel dispatches across ALL
; 3 XCCs (96 CUs/GPU) instead of 1-XCC PM4!
;
; Dynamically parses KFD sysfs topology properties per GPU (drm_render_minor,
; cwsr_size, ctl_stack_size, num_xcc, simd_count, simd_per_cu) to satisfy exact
; amdgpu 7.2.4 kfd_queue_acquire_buffers BO sizing across SPX/DPX/QPX modes.
;
; Exports (exact ABI preserved):
; kfd_mgpu_init(edi = n_gpus [1..8]) -> rax (0 ok, <0 stage error)
; kfd_mgpu_alloc_vram(edi = gpu, rsi = size, edx = flags) -> rax = va
; kfd_mgpu_alloc_vram_p2p(edi = owner_gpu, rsi = size) -> rax = va (HBM4 mapped to ALL GPUs via XGMI P2P)
; kfd_mgpu_alloc_shared(rdi = size) -> rax = va (coherent exec GTT mapped to ALL GPUs, +4 KiB guard pad)
; kfd_mgpu_enqueue(edi = gpu, rsi = desc_va, rdx = kernarg_va,
; ecx = grid_x, r8d = block_x, r9d = lds_bytes)
; kfd_mgpu_enqueue_sys(edi = gpu, rsi = desc_va, rdx = kernarg_va,
; ecx = grid_x, r8d = block_x, r9d = lds_bytes)
; kfd_mgpu_enqueue_nobar(edi = gpu, rsi = desc_va, rdx = kernarg_va,
; ecx = grid_x, r8d = block_x, r9d = lds_bytes)
; kfd_mgpu_enqueue_csbar(edi = gpu, rsi = desc_va, rdx = kernarg_va,
; ecx = grid_x, r8d = block_x, r9d = lds_bytes)
; kfd_mgpu_set_csbar_mode(edi = enable) -> void
; kfd_mgpu_set_grid_yz(edi = groups_y, esi = groups_z) -> void
; grid y/z (in workgroups) of every later dispatch until set back to (1, 1)
; kfd_mgpu_set_cluster(edi = cx, esi = cy, edx = cz) -> void   (2D/3D clusters; for a 1D cluster a caller can
; instead pass the cluster size in r8d bits 16..23 of a single enqueue, which takes precedence)
; workgroup cluster dims (1..16 each) of every later dispatch until set back to (1, 1, 1). Clustered
; dispatches go out as HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH (vendor packet, AmdFormat 3): the grid
; (x in workgroups = grid_x / block_x, y, z) must be a whole number of clusters on every axis. Kernels see
; their place in the cluster in ttmp6 and can use the cluster barrier (s_barrier_signal/wait -3) and
; multicast TDM loads (descriptor group1 dword0[15:0] = mask of workgroups in the cluster).
; kfd_mgpu_kick_all -> void
; kfd_mgpu_sync_all -> rax (0 ok, -1 timeout)
; kfd_mgpu_ib_alloc(edi = gpu, rsi = bytes) -> rax = va (GTT coherent AQL packet buffer)
; kfd_mgpu_ib_begin(edi = gpu, rsi = ib_va, edx = max_bytes) -> void
; kfd_mgpu_ib_end(edi = gpu) -> eax = ib_dw_count
; kfd_mgpu_enqueue_ib(edi = gpu, rsi = ib_va, edx = ib_dw_count) -> void
; kfd_mgpu_fini -> void
;
; Per-dispatch profiler backend (opt-in, PLASM_KPROF=1|2, see
; tools/prof/plasm_prof.inc): sets ENABLE_PROFILING in each amd_queue_t,
; attaches an amd_signal_t ring per GPU to the portable core and gives every
; profiled AQL packet its own completion signal, whose start_ts/end_ts the CP
; fills in. Off: no allocation, no queue property, one branch per enqueue.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "plasm_prof.inc"

%define MGPU_MAX_GPUS           8
%define MGPU_AQL_RING_PKTS      4096                    ; 4096 x 64B = 256 KiB (covers full 62-layer step)
%define MGPU_AQL_RING_SIZE      (MGPU_AQL_RING_PKTS * 64) ; 0x40000 (256 KiB)
%define MGPU_AQL_RING_ALLOC     (MGPU_AQL_RING_SIZE * 2)  ; 0x80000 (512 KiB, KFD_MEM_AQL_QUEUE 2x wrap)
%define MGPU_AQL_RING_MASK      (MGPU_AQL_RING_PKTS - 1)
%ifndef MGPU_RING_HEADROOM
%define MGPU_RING_HEADROOM      16                      ; keep this many slots between wptr and the CP's read index
%endif
%define MGPU_RING_SPIN_MAX      (1 << 28)               ; reserve wait bound (pause iterations), then proceed + count
%ifndef MGPU_SYNC_TIMEOUT_NS
%define MGPU_SYNC_TIMEOUT_NS    90000000000             ; kfd_mgpu_sync_all wall-clock timeout (90 s: longer than a
                                                        ; Lamport poll timeout, ~40 s measured, so its -71 code arrives first)
%endif
%define MGPU_SYS_clock_gettime  228
%define MGPU_CLOCK_MONOTONIC    1
%define MGPU_EOP_SIZE           4096                    ; 4 KiB EOP (exact BO == arg match)
%define MGPU_CWSR_DEF_SZ        29388800                ; gfx1250 DPX default per-XCC CWSR
%define MGPU_CTL_DEF_SZ         28672                   ; gfx1250 DPX default ctl_stack_size

; HSA 1.1 AQL packet header constants:
; bits [7:0] = type (1=INVALID, 2=KERNEL_DISPATCH, 3=BARRIER_AND)
; bit [8] = barrier (1)
; bits [10:9] = scacquire_fence_scope (0=NONE, 1=AGENT, 2=SYSTEM)
; bits [12:11] = screlease_fence_scope (0=NONE, 1=AGENT, 2=SYSTEM)
%define AQL_HDR_INVALID         0x0001
%define AQL_HDR_DISP_AGENT      0x0B02                  ; type=2 | bar=1 | acq=AGENT(1) | rel=AGENT(1)
%define AQL_HDR_DISP_SYS        0x1502                  ; type=2 | bar=1 | acq=SYSTEM(2) | rel=SYSTEM(2)
%define AQL_HDR_DISP_NOBAR      0x0802                  ; type=2 | bar=0 | acq=NONE(0) | rel=AGENT(1)
%define AQL_HDR_DISP_AGENT_NOREL 0x0302                 ; type=2 | bar=1 | acq=AGENT(1) | rel=NONE(0)
%define AQL_HDR_DISP_NOBAR_NOREL 0x0002                 ; type=2 | bar=0 | acq=NONE(0) | rel=NONE(0)
%define AQL_HDR_DISP_CSBAR      0x0B02                  ; type=2 | bar=1 | acq=AGENT(1) | rel=AGENT(1)
%define AQL_HDR_BARRIER_AND_SYS 0x1503
%define AQL_HDR_BARRIER_AND_NOBAR 0x0003               ; type=3 | bar=0 | no fences: completes as soon as the CP reaches it
%define AQL_HDR_BARRIER_AND_AGENT 0x0B03               ; type=3 | bar=1 | acq=AGENT(1) | rel=AGENT(1)                  ; type=3 | bar=1 | acq=SYSTEM(2) | rel=SYSTEM(2)
%define AQL_HDR_DISP_STAMP      0x0102                  ; type=2 | bar=1 | acq=NONE | rel=NONE (timestamp kernel)
%ifndef MGPU_STAMP_MAX
%define MGPU_STAMP_MAX          8192                    ; stamp slots per GPU per sampled step
%endif

; amd_queue_t byte offsets (stored at va_ptrs)
%define AMD_Q_TYPE              0x00                    ; u32 = 0 (HSA_QUEUE_TYPE_MULTI)
%define AMD_Q_FEATURES          0x04                    ; u32 = 1 (KERNEL_DISPATCH)
%define AMD_Q_BASE_ADDR         0x08                    ; u64 = va_ring
%define AMD_Q_DOORBELL_SIG      0x10                    ; u64 = doorbell_ptr
%define AMD_Q_SIZE              0x18                    ; u32 = MGPU_AQL_RING_PKTS
%define AMD_Q_ID                0x20                    ; u64 = queue_id
%define AMD_Q_WRITE_DISP_ID     0x38                    ; u64 = write_dispatch_id
%define AMD_Q_MAX_CU_ID         0x48                    ; u32 = num_cus - 1
%define AMD_Q_MAX_WAVE_ID       0x4C                    ; u32 = 15
%define AMD_Q_READ_DISP_ID      0x80                    ; u64 = read_dispatch_id
%define AMD_Q_READ_DISP_OFF     0x88                    ; u32 = 0x80
%define AMD_Q_PROPERTIES        0xB4                    ; u32 queue_properties
%define AMD_QP_ENABLE_PROFILING 0x8                     ; bit 3: CP writes signal start_ts/end_ts

; amd_signal_t byte offsets (stored at va_sig)
%define AMD_SIG_KIND            0x00                    ; i64 = 1 (AMD_SIGNAL_KIND_USER)
%define AMD_SIG_VALUE           0x08                    ; i64 = 1 -> 0 on completion
%define AMD_SIG_START_TS        0x20                    ; u64 dispatch start (profiling queues)
%define AMD_SIG_END_TS          0x28                    ; u64 dispatch end
%define AMDKFD_IOC_GET_CLOCK_COUNTERS 0xc0284b05        ; _IOWR('K', 0x05, 40 B)
%define KFD_MEM_CONTIGUOUS      0x00800000              ; KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS (1 << 23)
%define VRAM_CONTIG_MIN         0x00200000              ; 2 MiB
%define VRAM_CONTIG_MAX         0x20000000              ; 512 MiB (excludes 3 GiB ws & 124 GiB KV)

; Per-GPU state record (256 bytes per GPU)
struc GpuCtx
    .gpu_id:        resd 1      ; +0x00
    .fd_drm:        resd 1      ; +0x04
    .queue_id:      resd 1      ; +0x08
    .queued_disps:  resd 1      ; +0x0C
    .va_ring:       resq 1      ; +0x10
    .va_eop:        resq 1      ; +0x18
    .va_ptrs:       resq 1      ; +0x20 (amd_queue_t page)
    .va_sig:        resq 1      ; +0x28 (amd_signal_t page)
    .va_cwsr:       resq 1      ; +0x30
    .va_cursor:     resq 1      ; +0x38 (per-GPU VRAM bump allocator)
    .doorbell_ptr:  resq 1      ; +0x40
    .wptr_val:      resq 1      ; +0x48 (monotonic 64-bit AQL packet index)
    .last_kick_wptr: resq 1     ; +0x50 (last kicked wptr_val, skips redundant BAR2 kicks)
    .last_desc_va:  resq 1      ; +0x58
    .last_lds:      resd 1      ; +0x60
    .last_block_x:  resd 1      ; +0x64
    .h_ring:        resq 1      ; +0x68
    .h_eop:         resq 1      ; +0x70
    .h_ptrs:        resq 1      ; +0x78
    .h_sig:         resq 1      ; +0x80
    .h_cwsr:        resq 1      ; +0x88
    .ib_va:         resq 1      ; +0x90 (active IB recording base VA)
    .ib_max_dw:     resd 1      ; +0x98 (max IB capacity in dwords; 16 dws = 1 AQL pkt)
    .ib_dw_count:   resd 1      ; +0x9C (recorded dwords in IB = n_pkts * 16)
    .ib_rec_mode:   resd 1      ; +0xA0 (1 = redirect enqueue* into IB, 0 = live ring)
    ._pad0:         resd 1      ; +0xA4
    .rd_cache:      resq 1      ; +0xA8 (last read_dispatch_id seen; ring backpressure)
    ._pad:          resb (256 - 0xB0)
endstruc

section .rodata
p_kfd_m:            db '/dev/kfd',0
p_m_render_pfx:     db '/dev/dri/renderD',0
k_m_cwsr_sz:        db 'cwsr_size ',0
k_m_ctl_sz:         db 'ctl_stack_size ',0
k_m_num_xcc:        db 'num_xcc ',0
k_m_drm_minor:      db 'drm_render_minor ',0
k_m_simd_cnt:       db 'simd_count ',0
k_m_simd_per_cu:    db 'simd_per_cu ',0
; gfx1250 topology: KFD nodes 2..9 (renderD minor parsed dynamically from properties)
p_gpu_id_tbl:       dq p_gid0, p_gid1, p_gid2, p_gid3, p_gid4, p_gid5, p_gid6, p_gid7
p_props_tbl:        dq p_prp0, p_prp1, p_prp2, p_prp3, p_prp4, p_prp5, p_prp6, p_prp7
p_gid0:             db '/sys/class/kfd/kfd/topology/nodes/2/gpu_id',0
p_gid1:             db '/sys/class/kfd/kfd/topology/nodes/3/gpu_id',0
p_gid2:             db '/sys/class/kfd/kfd/topology/nodes/4/gpu_id',0
p_gid3:             db '/sys/class/kfd/kfd/topology/nodes/5/gpu_id',0
p_gid4:             db '/sys/class/kfd/kfd/topology/nodes/6/gpu_id',0
p_gid5:             db '/sys/class/kfd/kfd/topology/nodes/7/gpu_id',0
p_gid6:             db '/sys/class/kfd/kfd/topology/nodes/8/gpu_id',0
p_gid7:             db '/sys/class/kfd/kfd/topology/nodes/9/gpu_id',0
p_prp0:             db '/sys/class/kfd/kfd/topology/nodes/2/properties',0
p_prp1:             db '/sys/class/kfd/kfd/topology/nodes/3/properties',0
p_prp2:             db '/sys/class/kfd/kfd/topology/nodes/4/properties',0
p_prp3:             db '/sys/class/kfd/kfd/topology/nodes/5/properties',0
p_prp4:             db '/sys/class/kfd/kfd/topology/nodes/6/properties',0
p_prp5:             db '/sys/class/kfd/kfd/topology/nodes/7/properties',0
p_prp6:             db '/sys/class/kfd/kfd/topology/nodes/8/properties',0
p_prp7:             db '/sys/class/kfd/kfd/topology/nodes/9/properties',0

section .bss
alignb 64
g_fd_kfd:           resd 1
g_n_gpus:           resd 1
g_gpu_base:         resd 1      ; kfd_mgpu_set_gpu_base: first physical GPU (default 0)
g_csbar_default:    resd 1
g_shared_cursor:    resq 1              ; Shared coherent GTT VA cursor (0x0000_0040_0000_0000+)
g_all_gpu_ids:      resd MGPU_MAX_GPUS
alignb 64
g_gpus:             resb (MGPU_MAX_GPUS * GpuCtx_size)
m_q2_ctx:           resb (MGPU_MAX_GPUS * GpuCtx_size)   ; the unselected queue's fields (second queue)
g_cur_q:            resd MGPU_MAX_GPUS
g_q2_on:            resd 1
g_q2_want:          resd 1
alignb 16
m_cwsr_sz:          resd 1
m_ctl_sz:           resd 1
m_num_xcc:          resd 1
m_drm_minor:        resd 1
m_simd_cnt:         resd 1
m_simd_pcu:         resd 1
m_max_cu_id:        resd 1
m_cwsr_alloc_sz:    resq 1
alignb 16
m_sysfs_buf:        resb 2048
m_render_path:      resb 32
m_ioc_buf:          resb 128
alignb 64
g_desc_cache:       resq (MGPU_MAX_GPUS * 1024 * 2)     ; Host cache: {desc_va, (priv<<32)|group} to avoid VRAM MMIO reads
kp_want:            resd 1              ; prof_init said profiling is requested
kp_qprop:           resd 1              ; set ENABLE_PROFILING in amd_queue_t (default 1)
g_va_2m:            resd 1              ; 1 by default (0 if PLASM_VA_2M=0)
g_va_log:           resd 1              ; 1 if PLASM_VA_2M is present in env (log >=2 MiB VRAM allocs)
g_vram_contig:      resd 1              ; 1 by default (0 if PLASM_VRAM_CONTIG=0)
kp_sig_bases:       resq MGPU_MAX_GPUS  ; per-GPU VRAM signal rings (default)
alignb 8
kp_clk_args:        resq 5              ; kfd_ioctl_get_clock_counters_args
alignb 8
g_mgpu_ts:          resq 2              ; struct timespec for mgpu_now_ns
g_sync_deadline:    resq 1              ; kfd_mgpu_sync_all wall-clock deadline (ns)
global g_ring_stalls, g_ring_overruns
g_ring_stalls:      resq 1              ; times an enqueue waited for ring space
g_ring_overruns:    resq 1              ; times the wait gave up (packet dropped)
global g_mgpu_fatal
g_mgpu_fatal:       resd 1              ; sticky: a packet was dropped; every later sync fails
; Stamp mode (sampled per-kernel timing; see kfd_mgpu_stamp_* below)
global g_stamp_armed, g_stamp_tag, g_stamp_vals, g_stamp_n, g_stamp_drops, g_stamp_meta
alignb 8
g_stamp_vals:       resq 1              ; coherent GTT u64[MGPU_MAX_GPUS][MGPU_STAMP_MAX] realtime ticks
g_stamp_ka:         resq 1              ; coherent GTT 16 B kernarg per slot (-> its value slot)
g_stamp_desc:       resq MGPU_MAX_GPUS  ; timestamp kernel descriptor VA per GPU
g_stamp_armed:      resd 1              ; 1: every kernel dispatch is followed by a stamp
g_stamp_tag:        resd 1              ; engine tag recorded with each dispatch (e.g. layer << 8 | phase)
g_stamp_n:          resd MGPU_MAX_GPUS  ; slots used since the last arm
g_stamp_drops:      resd MGPU_MAX_GPUS  ; stamps not emitted (slots full / no ring space)
alignb 64
g_stamp_meta:       resb (MGPU_MAX_GPUS * MGPU_STAMP_MAX * 32) ; host metadata per slot (32 B):
                                        ; +0 u64 desc VA of the dispatch this stamp ends (0 = arm stamp)
                                        ; +8 u32 grid_x, +12 u32 block_x, +16 u32 tag, +20 u32 slot index

section .data
align 4
g_grid_y:           dd 1                ; kfd_mgpu_set_grid_yz: workgroups in y / z of later
g_grid_z:           dd 1                ; dispatches (workgroup_size_y = workgroup_size_z = 1)
g_cluster_xyz:      dd 0x00010101       ; kfd_mgpu_set_cluster: cluster_size_x | y << 8 | z << 16
g_cluster_on:       dd 0                ; cluster dims != 1x1x1: emit the extended dispatch packet
align 8
kp_backend:                             ; ProfBackend (plasm_prof.inc)
    dq kp_backend_name                  ; .name
    dq 0                                ; .sig_base (set in kp_setup)
    dd 64, AMD_SIG_VALUE, AMD_SIG_START_TS, AMD_SIG_END_TS
    dq kp_clock                         ; .clock_fn
    dd 0, 0                             ; .n_queues, .ticks_hz (0 = fitted by the tool)
    dq 0                                ; .sig_bases (VRAM rings: kp_sig_bases)
kp_backend_name:    db 'gfx1250-kfd-aql',0
kp_env_sig:         db 'PLASM_KPROF_SIG=',0
kp_env_qprop:       db 'PLASM_KPROF_QPROP=',0
env_va_2m:          db 'PLASM_VA_2M=',0
env_vram_contig:    db 'PLASM_VRAM_CONTIG=',0
msg_vram_contig:    db '[VRAM_CONTIG] enabled=1 range=2M..512M',10
msg_vram_contig_len equ ($ - msg_vram_contig)
kp_n_ib_copy:       db 'ib_copy',0
kp_n_kick:          db 'doorbell',0
kp_n_wait:          db 'sync_wait',0

section .text
global kfd_mgpu_init
global kfd_mgpu_alloc_vram
global kfd_mgpu_alloc_vram_p2p
global kfd_mgpu_alloc_shared
global kfd_mgpu_enqueue
global kfd_mgpu_enqueue_sys
global kfd_mgpu_enqueue_nobar
global kfd_mgpu_enqueue_norel
global kfd_mgpu_enqueue_nobar_norel
global kfd_mgpu_enqueue_csbar
global kfd_mgpu_set_csbar_mode
global kfd_mgpu_set_grid_yz
global kfd_mgpu_set_cluster
global kfd_mgpu_set_gpu_base
global kfd_mgpu_kick_all
global kfd_mgpu_select_queue, kfd_mgpu_select_queue_all, kfd_mgpu_signal, kfd_mgpu_wait_sig
global kfd_mgpu_signal_nobar
global g_q2_want, g_q2_on
global kfd_mgpu_sync_all
global kfd_mgpu_set_inst_pref
global kfd_mgpu_ib_alloc
global kfd_mgpu_ib_begin
global kfd_mgpu_ib_end
global kfd_mgpu_enqueue_ib
global kfd_mgpu_enqueue_ib_all_split
global kfd_mgpu_fini
global kfd_mgpu_stamp_init
global kfd_mgpu_stamp_set_kernel
global kfd_mgpu_stamp_arm
global kfd_mgpu_stamp_disarm
global g_gpus                   ; read/set GpuCtx.va_cursor by dflash2/df_fp8_arena.asm (FP8 drafter arena)
global g_vram_contig

m_parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

m_parse_prop_u32:
    push rbx
.line:
    mov al,[rdi]
    test al,al
    jz .not_found
    mov rbx,rdi
    mov rcx,rsi
.cmp:
    mov dl,[rcx]
    test dl,dl
    jz .matched
    cmp [rbx],dl
    jne .next_line
    inc rbx
    inc rcx
    jmp .cmp
.matched:
    mov rdi,rbx
    call m_parse_u32
    pop rbx
    ret
.next_line:
    mov al,[rdi]
    test al,al
    jz .not_found
    inc rdi
    cmp al,10
    jne .next_line
    jmp .line
.not_found:
    xor eax,eax
    pop rbx
    ret

m_fmt_render_path:
    push rbx
    lea rcx,[p_m_render_pfx]
.cpy:
    mov al,[rcx]
    test al,al
    jz .digits
    mov [rdi],al
    inc rdi
    inc rcx
    jmp .cpy
.digits:
    mov eax,esi
    xor ecx,ecx
    mov ebx,10
.div_lp:
    xor edx,edx
    div ebx
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .div_lp
.pop_lp:
    pop rdx
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .pop_lp
    mov byte [rdi],0
    pop rbx
    ret

; Internal: m_alloc_one(rdi=gpu_ctx, rsi=va, rdx=size, ecx=flags, r8=&handle, r9d=do_mmap)
; Note: if do_mmap == 2, mmaps (size / 2) bytes (used for KFD_MEM_AQL_QUEUE 2x wrap BO).
m_alloc_one:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbp,rdi                 ; GpuCtx*
    mov r12,rsi                 ; va
    mov r13,rdx                 ; size
    mov r14d,ecx                ; flags
    mov r15,r8                  ; &handle
    mov ebx,r9d                 ; do_mmap (0=no, 1=size, 2=size/2)

    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[m_ioc_buf]
    mov [rdx+0],r12
    mov [rdx+8],r13
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+32],eax
    mov [rdx+36],r14d

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jns .alloc_ok
    test r14d,KFD_MEM_CONTIGUOUS
    jz .err
    and r14d,~KFD_MEM_CONTIGUOUS
    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov [rdx+0],r12
    mov [rdx+8],r13
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+32],eax
    mov [rdx+36],r14d
    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err
.alloc_ok:

    lea rdx,[m_ioc_buf]
    mov rax,[rdx+16]
    mov [r15],rax
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rsi,r13
    cmp ebx,2
    jne .do_mmap
    shr rsi,1                   ; AQL_QUEUE_MEM: mmap 1x ring_size
.do_mmap:
    mov rdi,r12
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[rbp + GpuCtx.fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .mmap_err

.map_gpu:
    lea rdx,[m_ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax
    lea rax,[rbp + GpuCtx.gpu_id]
    mov [rdx+8],rax
    mov dword [rdx+16],1
    mov dword [rdx+20],0

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err
    xor eax,eax
    jmp .done
.mmap_err:
    mov rax,-12
.err:
.done:
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_init(edi = n_gpus [1..8]) -> rax (0 ok, <0 error)
; Creates one KFD_QUEUE_TYPE_COMPUTE_AQL (= 2) queue per GPU across all 3 XCCs!
; ----------------------------------------------------------------------------
kfd_mgpu_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    cmp edi,1
    jl .bad_n
    cmp edi,MGPU_MAX_GPUS
    jg .bad_n
    mov [g_n_gpus],edi
    call prof_init              ; eax = 1 if PLASM_KPROF asks for profiling
    mov [kp_want],eax
    mov [kp_qprop],eax
    test eax,eax
    jz .kp_opts_done
    lea rsi,[kp_env_qprop]      ; PLASM_KPROF_QPROP=0: diagnostic, signals without CP timestamps
    call prof_getenv
    test rax,rax
    jz .kp_opts_done
    cmp byte [rax],'0'
    jne .kp_opts_done
    mov dword [kp_qprop],0
.kp_opts_done:
    mov dword [g_va_2m],1
    mov dword [g_va_log],0
    lea rsi,[env_va_2m]
    call pp_env_find
    test rax,rax
    jz .va2m_done
    mov dword [g_va_log],1
    cmp byte [rax],'0'
    jne .va2m_done
    mov dword [g_va_2m],0
.va2m_done:
    mov dword [g_vram_contig],1
    lea rsi,[env_vram_contig]
    call pp_env_find
    test rax,rax
    jz .vram_contig_log
    cmp byte [rax],'0'
    jne .vram_contig_log
    cmp byte [rax+1],0
    jne .vram_contig_log
    mov dword [g_vram_contig],0
.vram_contig_log:
    cmp dword [g_vram_contig],0
    je .vram_contig_done
    mov edi,2
    lea rsi,[msg_vram_contig]
    mov edx,msg_vram_contig_len
    mov eax,SYS_write
    syscall
.vram_contig_done:

    ; Zero host-side kernel descriptor cache
    lea rdi,[g_desc_cache]
    xor eax,eax
    mov ecx,(MGPU_MAX_GPUS * 1024 * 2)
    rep stosq

    ; Open /dev/kfd once
    mov edi,AT_FDCWD
    lea rsi,[p_kfd_m]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [g_fd_kfd],eax

    ; Shared GTT VA range starts at 0x0000_0040_0000_0000 (256 GiB mark)
    mov rax,0x0000004000000000
    mov [g_shared_cursor],rax

    xor r12d,r12d               ; g = 0..n_gpus-1
.gpu_lp:
    cmp r12d,[g_n_gpus]
    jge .ok

    ; rbp = &g_gpus[g]
    mov eax,r12d
    shl eax,8                   ; * 256
    lea rbp,[g_gpus]
    add rbp,rax

    ; 1. Read gpu_id from sysfs
    lea rbx,[p_gpu_id_tbl]
    mov eax,r12d
    add eax,[g_gpu_base]        ; logical GPU g -> KFD node 2 + base + g
    mov rsi,[rbx + rax*8]
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e1
    mov r13,rax
    mov rdi,r13
    lea rsi,[m_sysfs_buf]
    mov edx,63
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .e1
    mov byte [m_sysfs_buf+rax],0
    mov rdi,r13
    mov eax,SYS_close
    syscall
    lea rdi,[m_sysfs_buf]
    call m_parse_u32
    mov [rbp + GpuCtx.gpu_id],eax
    lea rbx,[g_all_gpu_ids]
    mov [rbx + r12*4],eax

    ; 1b. Parse topology properties for this GPU
    mov eax,128
    add eax,r12d
    mov [m_drm_minor],eax
    mov dword [m_cwsr_sz],MGPU_CWSR_DEF_SZ
    mov dword [m_ctl_sz],MGPU_CTL_DEF_SZ
    mov dword [m_num_xcc],1
    mov dword [m_simd_cnt],384
    mov dword [m_simd_pcu],4

    lea rbx,[p_props_tbl]
    mov eax,r12d
    add eax,[g_gpu_base]
    mov rsi,[rbx + rax*8]
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .props_done
    mov r13,rax
    mov rdi,r13
    lea rsi,[m_sysfs_buf]
    mov edx,2047
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .props_close
    mov byte [m_sysfs_buf+rax],0

    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_drm_minor]
    call m_parse_prop_u32
    test eax,eax
    jz .mp_cwsr
    mov [m_drm_minor],eax
.mp_cwsr:
    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_cwsr_sz]
    call m_parse_prop_u32
    test eax,eax
    jz .mp_ctl
    mov [m_cwsr_sz],eax
.mp_ctl:
    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_ctl_sz]
    call m_parse_prop_u32
    test eax,eax
    jz .mp_xcc
    mov [m_ctl_sz],eax
.mp_xcc:
    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_num_xcc]
    call m_parse_prop_u32
    test eax,eax
    jz .mp_simd
    mov [m_num_xcc],eax
.mp_simd:
    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_simd_cnt]
    call m_parse_prop_u32
    test eax,eax
    jz .mp_spcu
    mov [m_simd_cnt],eax
.mp_spcu:
    lea rdi,[m_sysfs_buf]
    lea rsi,[k_m_simd_per_cu]
    call m_parse_prop_u32
    test eax,eax
    jz .props_close
    mov [m_simd_pcu],eax
.props_close:
    mov rdi,r13
    mov eax,SYS_close
    syscall
.props_done:
    ; Exact amdgpu 7.2.4 CWSR BO size + max_cu_id:
    ; total_cu = simd_count / simd_per_cu
    ; max_cu_id = total_cu - 1
    ; cu_per_xcc = total_cu / num_xcc
    ; cwsr_alloc_sz = ALIGN((cwsr_size + cu_per_xcc * 2048) * num_xcc, 4096)
    mov eax,[m_simd_cnt]
    xor edx,edx
    div dword [m_simd_pcu]
    mov ecx,eax
    dec ecx
    mov [m_max_cu_id],ecx
    xor edx,edx
    div dword [m_num_xcc]
    shl eax,11
    add eax,[m_cwsr_sz]
    mov ecx,[m_num_xcc]
    imul rax,rcx
    add rax,4095
    and rax,-4096
    mov [m_cwsr_alloc_sz],rax

    ; 2. Open /dev/dri/renderD<drm_render_minor>
    lea rdi,[m_render_path]
    mov esi,[m_drm_minor]
    call m_fmt_render_path
    mov edi,AT_FDCWD
    lea rsi,[m_render_path]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov [rbp + GpuCtx.fd_drm],eax

    ; 3. Acquire VM for this GPU
    lea rdx,[m_ioc_buf]
    mov eax,[rbp + GpuCtx.fd_drm]
    mov [rdx+0],eax
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+4],eax
    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e4

    ; 4. Assign non-overlapping VA aperture per GPU:
    ; GPU g internal base = 0x10_0000_0000 + g * 0x04_0000_0000 (16 GiB stride for ring/cwsr)
    ; GPU g VRAM bump = 0x100_0000_0000 + g * 0x80_0000_0000 (512 GiB stride per GPU!)
    mov rax,r12
    shl rax,34                  ; g * 16 GiB
    mov rcx,0x0000001000000000
    add rax,rcx
    mov [rbp + GpuCtx.va_ring],rax
    add rax,0x00400000
    mov [rbp + GpuCtx.va_eop],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_ptrs],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_sig],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_cwsr],rax

    mov rax,r12
    shl rax,39                  ; g * 512 GiB
    mov rcx,0x0000010000000000
    add rax,rcx
    mov [rbp + GpuCtx.va_cursor],rax

    ; 5. Allocate AQL ring (2 * MGPU_AQL_RING_SIZE with KFD_MEM_AQL_QUEUE, mmap 1x ring_size)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_ring]
    mov rdx,MGPU_AQL_RING_ALLOC
    mov ecx,(KFD_ALLOC_GTT_EXEC | KFD_MEM_AQL_QUEUE)
    lea r8,[rbp + GpuCtx.h_ring]
    mov r9d,2                   ; do_mmap = 2 -> mmap 1x MGPU_AQL_RING_SIZE
    call m_alloc_one
    test rax,rax
    js .e6

    ; EOP (4 KiB VRAM exec)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_eop]
    mov rdx,MGPU_EOP_SIZE
    mov ecx,(KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE)
    lea r8,[rbp + GpuCtx.h_eop]
    xor r9d,r9d
    call m_alloc_one
    test rax,rax
    js .e7

    ; amd_queue_t page (4 KiB coherent GTT)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_ptrs]
    mov rdx,4096
    mov ecx,KFD_ALLOC_GTT_EXEC
    lea r8,[rbp + GpuCtx.h_ptrs]
    mov r9d,1
    call m_alloc_one
    test rax,rax
    js .e8

    ; amd_signal_t page (4 KiB coherent GTT)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_sig]
    mov rdx,4096
    mov ecx,KFD_ALLOC_GTT_EXEC
    lea r8,[rbp + GpuCtx.h_sig]
    mov r9d,1
    call m_alloc_one
    test rax,rax
    js .e8

    ; CWSR buffer
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_cwsr]
    mov rdx,[m_cwsr_alloc_sz]
    mov ecx,(KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT)
    lea r8,[rbp + GpuCtx.h_cwsr]
    xor r9d,r9d
    call m_alloc_one
    test rax,rax
    js .e9

    ; Zero AQL ring, amd_queue_t, amd_signal_t
    mov rdi,[rbp + GpuCtx.va_ring]
    xor eax,eax
    mov ecx,MGPU_AQL_RING_SIZE / 8
    rep stosq
    mov rdi,[rbp + GpuCtx.va_ptrs]
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[rbp + GpuCtx.va_sig]
    mov ecx,4096 / 8
    rep stosq

    ; Initialize every AQL ring slot header to HSA_PACKET_TYPE_INVALID (1)
    mov rdi,[rbp + GpuCtx.va_ring]
    mov ecx,MGPU_AQL_RING_PKTS
.init_ring_lp:
    mov word [rdi],AQL_HDR_INVALID
    add rdi,64
    dec ecx
    jnz .init_ring_lp

    ; Initialize amd_queue_t at va_ptrs
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov dword [rbx + AMD_Q_TYPE],0
    mov dword [rbx + AMD_Q_FEATURES],1
    mov rax,[rbp + GpuCtx.va_ring]
    mov [rbx + AMD_Q_BASE_ADDR],rax
    mov dword [rbx + AMD_Q_SIZE],MGPU_AQL_RING_PKTS
    mov eax,[m_max_cu_id]
    mov [rbx + AMD_Q_MAX_CU_ID],eax
    mov dword [rbx + AMD_Q_MAX_WAVE_ID],15
    mov dword [rbx + AMD_Q_READ_DISP_OFF],AMD_Q_READ_DISP_ID
    cmp dword [kp_qprop],0
    je .no_qprof
    or dword [rbx + AMD_Q_PROPERTIES],AMD_QP_ENABLE_PROFILING
.no_qprof:

    ; Initialize amd_signal_t at va_sig
    mov rbx,[rbp + GpuCtx.va_sig]
    mov qword [rbx + AMD_SIG_KIND],1
    mov qword [rbx + AMD_SIG_VALUE],0

    mov qword [rbp + GpuCtx.wptr_val],0
    mov qword [rbp + GpuCtx.rd_cache],0
    mov qword [rbp + GpuCtx.last_kick_wptr],0
    mov qword [rbp + GpuCtx.last_desc_va],0
    mov dword [rbp + GpuCtx.last_lds],0xFFFFFFFF
    mov dword [rbp + GpuCtx.last_block_x],0
    mov dword [rbp + GpuCtx.queued_disps],0
    mov qword [rbp + GpuCtx.ib_va],0
    mov dword [rbp + GpuCtx.ib_max_dw],0
    mov dword [rbp + GpuCtx.ib_dw_count],0
    mov dword [rbp + GpuCtx.ib_rec_mode],0

    ; 6. Create 3-XCC AQL compute queue (KFD_QUEUE_TYPE_COMPUTE_AQL = 2)
    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov rax,[rbp + GpuCtx.va_ring]
    mov [rdx+0],rax                         ; ring_base_address
    mov rax,[rbp + GpuCtx.va_ptrs]
    lea rcx,[rax + AMD_Q_WRITE_DISP_ID]
    mov [rdx+8],rcx                         ; write_pointer_address
    lea rcx,[rax + AMD_Q_READ_DISP_ID]
    mov [rdx+16],rcx                        ; read_pointer_address
    mov dword [rdx+32],MGPU_AQL_RING_SIZE   ; ring_size
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+36],eax                        ; gpu_id
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE_AQL ; queue_type = 2
    mov dword [rdx+44],100                  ; queue_percentage
    mov dword [rdx+48],7                    ; queue_priority
    mov rax,[rbp + GpuCtx.va_eop]
    mov [rdx+56],rax                        ; eop_buffer_address
    mov qword [rdx+64],MGPU_EOP_SIZE        ; eop_buffer_size
    mov rax,[rbp + GpuCtx.va_cwsr]
    mov [rdx+72],rax                        ; ctx_save_restore_address
    mov eax,[m_cwsr_sz]
    mov [rdx+80],eax                        ; ctx_save_restore_size
    mov eax,[m_ctl_sz]
    mov [rdx+84],eax                        ; ctl_stack_size

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e10
    mov eax,[m_ioc_buf+52]
    mov [rbp + GpuCtx.queue_id],eax
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov [rbx + AMD_Q_ID],rax

    ; 7. Map BAR2 doorbell
    mov r13,[m_ioc_buf+24]
    mov r9,r13
    and r9,-4096
    and r13,4095
    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[g_fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .e11
    add rax,r13
    mov [rbp + GpuCtx.doorbell_ptr],rax
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov [rbx + AMD_Q_DOORBELL_SIG],rax
    sfence

    inc r12d
    jmp .gpu_lp

.ok:
    cmp dword [g_q2_want],0
    je .ok_noq2
    call m_q2_init
    test rax,rax
    js .ret
.ok_noq2:
    cmp dword [kp_want],0
    je .ok_noprof
    call kp_setup
.ok_noprof:
    xor eax,eax
    jmp .ret
.bad_n: mov rax,-100
        jmp .ret
.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e3:  mov rax,-3
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e6:  mov rax,-6
      jmp .ret
.e7:  mov rax,-7
      jmp .ret
.e8:  mov rax,-8
      jmp .ret
.e9:  mov rax,-9
      jmp .ret
.e10: mov rax,-10
      jmp .ret
.e11: mov rax,-11
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m_va_alloc_step(rbp = GpuCtx*, r12 = size_4k_aligned) -> rbx = va (clobbers rax)
; When g_va_2m != 0 and size >= 2 MiB: start VA at 2 MiB boundary and advance
; cursor by a 2 MiB multiple. Otherwise preserve legacy 64 KiB cursor stride.
; ----------------------------------------------------------------------------
m_va_alloc_step:
    mov rbx,[rbp + GpuCtx.va_cursor]
    cmp dword [g_va_2m],0
    je .s64k
    cmp r12,0x200000
    jb .s64k
    add rbx,0x1FFFFF
    and rbx,-0x200000
    mov rax,r12
    add rax,0x1FFFFF
    and rax,-0x200000
    add rax,rbx
    mov [rbp + GpuCtx.va_cursor],rax
    ret
.s64k:
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [rbp + GpuCtx.va_cursor],rax
    ret

; m_put_hex64(rdi = dst, rax = val) -> rdi += 16 (clobbers rax, rcx, rdx)
m_put_hex64:
    mov ecx,16
.lp:
    rol rax,4
    mov edx,eax
    and edx,0xF
    cmp edx,10
    jb .d
    add edx,('a' - 10)
    jmp .s
.d:
    add edx,'0'
.s:
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .lp
    ret

; m_va_log_large(edi = gpu, rsi = va, rdx = size, ecx = p2p) — preserves all regs
m_va_log_large:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r13
    push r14
    push r15
    sub rsp,128

    mov r13,rsi                 ; va
    mov r14,rdx                 ; size
    mov r15d,edi                ; gpu
    mov ebx,ecx                 ; p2p
    mov rdi,rsp

    ; "[VA_2M] g=X p2p=Y va=0x... sz=0x... al=0x...\n"
    mov dword [rdi],0x5F41565B  ; "[VA_"
    mov dword [rdi+4],0x205D4D32 ; "2M] "
    mov word  [rdi+8],0x3D67    ; "g="
    lea eax,[r15d + '0']
    mov [rdi+10],al
    mov dword [rdi+11],0x70327020 ; " p2p"
    mov byte  [rdi+15],'='
    lea eax,[ebx + '0']
    mov [rdi+16],al
    mov dword [rdi+17],0x3D617620 ; " va="
    mov word  [rdi+21],0x7830   ; "0x"
    add rdi,23
    mov rax,r13
    call m_put_hex64
    mov dword [rdi],0x3D7A7320  ; " sz="
    mov word  [rdi+4],0x7830    ; "0x"
    add rdi,6
    mov rax,r14
    call m_put_hex64
    mov dword [rdi],0x3D6C6120  ; " al="
    mov word  [rdi+4],0x7830    ; "0x"
    add rdi,6
    mov rax,r13
    neg rax
    and rax,r13                 ; exact power-of-2 VA alignment
    call m_put_hex64
    mov byte [rdi],10
    inc rdi

    mov rdx,rdi
    sub rdx,rsp
    mov rsi,rsp
    mov edi,2                   ; stderr
    mov eax,SYS_write
    syscall

    add rsp,128
    pop r15
    pop r14
    pop r13
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_alloc_vram(edi = gpu, rsi = size, edx = flags) -> rax = va (0 fail)
; ----------------------------------------------------------------------------
kfd_mgpu_alloc_vram:
    push rbx
    push rbp
    push r12
    sub rsp,16

    mov [rsp+8],edi
    shl edi,8
    lea rbp,[g_gpus]
    add rbp,rdi

    add rsi,4095
    and rsi,-4096
    mov r12,rsi

    call m_va_alloc_step

    cmp dword [g_vram_contig],0
    je .no_contig
    test edx,KFD_MEM_VRAM
    jz .no_contig
    cmp r12,VRAM_CONTIG_MIN
    jb .no_contig
    cmp r12,VRAM_CONTIG_MAX
    ja .no_contig
    or edx,KFD_MEM_CONTIGUOUS
.no_contig:

    xor r9d,r9d
    test edx,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r9d,1
.no_cpu:
    mov rdi,rbp
    mov rsi,rbx
    mov ecx,edx
    mov rdx,r12
    lea r8,[rsp]
    call m_alloc_one
    test rax,rax
    js .fail
    cmp dword [g_va_log],0
    je .ok_vram
    cmp r12,0x200000
    jb .ok_vram
    mov edi,[rsp+8]
    mov rsi,rbx
    mov rdx,r12
    xor ecx,ecx
    call m_va_log_large
.ok_vram:
    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,16
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_alloc_vram_p2p(edi = owner_gpu, rsi = size) -> rax = va (0 fail)
; Allocates KFD_ALLOC_VRAM_PUBLIC on owner_gpu, mmaps to CPU via owner_gpu's
; fd_drm, and maps into ALL g_n_gpus simultaneously via XGMI P2P.
; ----------------------------------------------------------------------------
kfd_mgpu_alloc_vram_p2p:
    push rbx
    push rbp
    push r12
    sub rsp,16

    cmp edi,[g_n_gpus]
    jae .fail

    mov [rsp+8],edi
    mov eax,edi
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax

    add rsi,4095
    and rsi,-4096
    mov r12,rsi

    call m_va_alloc_step

    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov [rdx+0],rbx
    mov [rdx+8],r12
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+32],eax
    mov ecx,KFD_ALLOC_VRAM_PUBLIC
    cmp dword [g_vram_contig],0
    je .p2p_no_contig
    cmp r12,VRAM_CONTIG_MIN
    jb .p2p_no_contig
    cmp r12,VRAM_CONTIG_MAX
    ja .p2p_no_contig
    or ecx,KFD_MEM_CONTIGUOUS
.p2p_no_contig:
    mov [rdx+36],ecx

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jns .p2p_alloc_ok
    lea rdx,[m_ioc_buf]
    test dword [rdx+36],KFD_MEM_CONTIGUOUS
    jz .fail
    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov [rdx+0],rbx
    mov [rdx+8],r12
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+32],eax
    mov dword [rdx+36],KFD_ALLOC_VRAM_PUBLIC
    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .fail
.p2p_alloc_ok:

    lea rdx,[m_ioc_buf]
    mov rax,[rdx+16]
    mov [rsp],rax               ; handle
    mov r9,[rdx+24]             ; mmap_offset

    ; CPU mmap at identical VA via owner_gpu's fd_drm
    mov rdi,rbx
    mov rsi,r12
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[rbp + GpuCtx.fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,rbx
    jne .fail

    ; Map into ALL g_n_gpus simultaneously (XGMI peer HBM4)
    lea rdx,[m_ioc_buf]
    mov rax,[rsp]
    mov [rdx+0],rax
    lea rax,[g_all_gpu_ids]
    mov [rdx+8],rax
    mov eax,[g_n_gpus]
    mov [rdx+16],eax
    mov dword [rdx+20],0

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .fail

    cmp dword [g_va_log],0
    je .ok_p2p
    cmp r12,0x200000
    jb .ok_p2p
    mov edi,[rsp+8]
    mov rsi,rbx
    mov rdx,r12
    mov ecx,1
    call m_va_log_large
.ok_p2p:
    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,16
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_set_inst_pref(rdi = kernel image VA (256 B descriptor, then code), rsi = image bytes)
; COMPUTE_PGM_RSRC3.INST_PREF_SIZE ([11:4], units of 128 B, at descriptor +0x2C) := the image's code
; without its trailing s_nop / s_code_end / zero padding, unless it already asks for more (hand-written
; images ask for 128 B). Call after the image is in place and before its first dispatch.
; Clobbers rax, rcx, rdx, rsi.
; ----------------------------------------------------------------------------
kfd_mgpu_set_inst_pref:
    and rsi,~3
.trim:
    cmp rsi,256
    jbe .ret
    mov eax,[rdi + rsi - 4]
    test eax,eax
    jz .pad
    cmp eax,0xBF800000                  ; s_nop 0
    je .pad
    cmp eax,0xBF9F0000                  ; s_code_end
    jne .end
.pad:
    sub rsi,4
    jmp .trim
.end:
    lea rax,[rsi - 256 + 127]
    shr rax,7
    cmp rax,255
    jbe .size_ok
    mov eax,255
.size_ok:
    mov ecx,[rdi + 0x2C]
    mov edx,ecx
    shr edx,4
    and edx,0xFF
    cmp edx,eax
    jae .ret
    and ecx,~0xFF0
    shl eax,4
    or ecx,eax
    mov [rdi + 0x2C],ecx
.ret:
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_alloc_shared(rdi = size) -> rax = va (coherent exec GTT mapped to ALL GPUs!)
; Includes +32 KiB zeroed guard padding: the gfx1250 instruction prefetcher reads
; past s_endpgm (a 4 KiB guard faulted at code + 20 KiB on 12-17), and each
; allocation sits alone in a 64 KiB VA slot, so the space after a small kernel
; image is unmapped.
; ----------------------------------------------------------------------------
kfd_mgpu_alloc_shared:
    push rbx
    push r12
    sub rsp,16

    ; Page-align (size + 32 KiB) for the gfx1250 instruction prefetcher guard
    add rdi,32768 + 4095
    and rdi,-4096
    mov r12,rdi

    mov rbx,[g_shared_cursor]
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [g_shared_cursor],rax

    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov [rdx+0],rbx
    mov [rdx+8],r12
    mov eax,[g_gpus + GpuCtx.gpu_id]
    mov [rdx+32],eax
    mov dword [rdx+36],KFD_ALLOC_GTT_EXEC

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .fail

    lea rdx,[m_ioc_buf]
    mov rax,[rdx+16]
    mov [rsp],rax               ; handle
    mov r9,[rdx+24]             ; mmap_offset

    ; CPU mmap at identical VA
    mov rdi,rbx
    mov rsi,r12
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[g_gpus + GpuCtx.fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,rbx
    jne .fail

    ; Zero the trailing 4 KiB guard page
    lea rdi,[rbx + r12 - 4096]
    xor eax,eax
    mov ecx,4096 / 8
    rep stosq

    ; Map into ALL n_gpus simultaneously!
    lea rdx,[m_ioc_buf]
    mov rax,[rsp]
    mov [rdx+0],rax
    lea rax,[g_all_gpu_ids]
    mov [rdx+8],rax
    mov eax,[g_n_gpus]
    mov [rdx+16],eax
    mov dword [rdx+20],0

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .fail

    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,16
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_enqueue(edi = gpu, rsi = desc_va, rdx = kernarg_va,
; ecx = grid_x, r8d = block_x, r9d = lds_bytes)
; Emits a 64-byte HSA_PACKET_TYPE_KERNEL_DISPATCH (type=2) AQL packet onto
; GPU `edi` (or into active IB buffer if ib_rec_mode == 1).
;
; Header fence scopes:
; - First dispatch after sync (queued_disps == 0): SYSTEM acquire & release
; so host-written inputs/kernargs are visible across all 3 XCCs.
; - kfd_mgpu_enqueue: barrier=1, acq=AGENT, rel=AGENT (0x0B02)
; - kfd_mgpu_enqueue_sys: barrier=1, acq=SYSTEM, rel=SYSTEM (0x1502)
; - kfd_mgpu_enqueue_nobar: barrier=0, acq=NONE, rel=AGENT (0x0802)
; - kfd_mgpu_enqueue_csbar: barrier=1, acq=AGENT, rel=AGENT (0x0B02)
; ----------------------------------------------------------------------------
kfd_mgpu_set_csbar_mode:
    mov [g_csbar_default],edi
    ret

; kfd_mgpu_set_gpu_base(edi = k): call before kfd_mgpu_init; logical GPU g opens KFD node 2 + k + g.
; Lets a process skip physical GPUs (e.g. a wedged GPU 0). k + n_gpus must not exceed 8.
kfd_mgpu_set_gpu_base:
    mov [g_gpu_base],edi
    ret

kfd_mgpu_set_grid_yz:
    mov [g_grid_y],edi
    mov [g_grid_z],esi
    ret

kfd_mgpu_set_cluster:
    and edi,0xFF
    and esi,0xFF
    and edx,0xFF
    shl esi,8
    shl edx,16
    or edi,esi
    or edi,edx
    mov [g_cluster_xyz],edi
    xor eax,eax
    cmp edi,0x00010101
    setne al
    mov [g_cluster_on],eax
    ret

kfd_mgpu_enqueue_sys:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_SYS
    jmp kfd_mgpu_enqueue.enq_common

kfd_mgpu_enqueue_nobar:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_NOBAR
    jmp kfd_mgpu_enqueue.enq_common

kfd_mgpu_enqueue_norel:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_AGENT_NOREL
    jmp kfd_mgpu_enqueue.enq_common

kfd_mgpu_enqueue_nobar_norel:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_NOBAR_NOREL
    jmp kfd_mgpu_enqueue.enq_common

kfd_mgpu_enqueue_csbar:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_CSBAR
    jmp kfd_mgpu_enqueue.enq_common

kfd_mgpu_enqueue:
    push rbx
    push rbp
    mov r11d,AQL_HDR_DISP_AGENT

.enq_common:
    mov eax,edi
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax                 ; rbp = &g_gpus[gpu]

    ; First dispatch in a batch uses SYSTEM scope to flush/invalidate host writes
    cmp dword [rbp + GpuCtx.queued_disps],0
    jne .hdr_ready
    mov r11d,AQL_HDR_DISP_SYS
.hdr_ready:

    ; Select destination slot: IB recording buffer or live AQL ring
    cmp dword [rbp + GpuCtx.ib_rec_mode],0
    jne .ib_target

    mov r10,[rbp + GpuCtx.wptr_val]
    call mgpu_ring_reserve      ; slot r10 must be free (CP read past it)
    jc .enq_done                ; no space: packet dropped, g_mgpu_fatal set, next sync fails
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6                   ; slot * 64
    mov rbx,[rbp + GpuCtx.va_ring]
    add rbx,rax
    inc r10
    mov [rbp + GpuCtx.wptr_val],r10
    jmp .emit_pkt

.ib_target:
    mov eax,[rbp + GpuCtx.ib_dw_count]
    lea r10d,[eax + 16]         ; 1 AQL packet = 16 dwords (64 bytes)
    cmp r10d,[rbp + GpuCtx.ib_max_dw]
    ja .enq_done                ; overflow guard
    mov rbx,[rbp + GpuCtx.ib_va]
    lea rbx,[rbx + rax*4]
    mov [rbp + GpuCtx.ib_dw_count],r10d

.emit_pkt:
    ; r8d bits 16..23 = cluster size in workgroups (0 / 1: plain dispatch). > 1: 64-byte
    ; hsa_amd_ext_kernel_dispatch_packet_t (vendor type 0, amd_format 3), grid counted in clusters.
    ; The caller guarantees grid_x % (block_x * cluster) == 0 and cluster <= 16.
    mov r10d,r8d
    shr r10d,16
    and r8d,0xFFFF
    cmp r10d,1
    jbe .plain_pkt
    and r11d,0xFF00                     ; packet type 0 = HSA_PACKET_TYPE_VENDOR_SPECIFIC
    mov word  [rbx + 0x02],0x0103       ; amd_format = 3 (EXT_KERNEL_DISPATCH), setup = 1 (1D)
    mov word  [rbx + 0x04],r8w          ; workgroup_size_x
    mov word  [rbx + 0x06],1
    mov word  [rbx + 0x08],1
    mov word  [rbx + 0x0A],0            ; reserved0
    push rdx
    push r10                            ; cluster size
    mov eax,r8d
    imul eax,r10d                       ; work-items per cluster
    mov r10d,eax
    mov eax,ecx
    xor edx,edx
    div r10d                            ; eax = clusters
    mov dword [rbx + 0x0C],eax          ; cluster_count_x
    pop rax                             ; cluster size
    pop rdx
    mov word  [rbx + 0x10],1            ; cluster_count_y
    mov word  [rbx + 0x12],1            ; cluster_count_z
    or eax,0x00010100                   ; cluster_size_x | y = 1 | z = 1 | perf_hint = 0
    mov dword [rbx + 0x14],eax
    jmp .pkt_desc
.plain_pkt:
    ; Fill 64-byte aql_dispatch_pkt_t at [rbx]; write header LAST!
    mov word  [rbx + 0x04],r8w          ; workgroup_size_x = block_x
    mov word  [rbx + 0x06],1            ; workgroup_size_y = 1
    mov word  [rbx + 0x08],1            ; workgroup_size_z = 1
    mov word  [rbx + 0x0A],0            ; reserved0 = 0
    mov dword [rbx + 0x0C],ecx          ; grid_size_x = grid_x (total work-items)
    mov eax,[g_grid_y]
    mov r10d,[g_grid_z]
    mov dword [rbx + 0x10],eax          ; grid_size_y (1 unless kfd_mgpu_set_grid_yz)
    mov dword [rbx + 0x14],r10d         ; grid_size_z
    or eax,r10d
    cmp eax,1
    mov eax,1                           ; setup = 1 (1D) ...
    mov r10d,3
    cmova eax,r10d                      ; ... or 3 when y or z > 1
    mov word  [rbx + 0x02],ax
.pkt_desc:
    ; Host-cached lookup of desc[0..7] = {group_segment_fixed_size, private_segment_fixed_size}
    mov rax,rsi
    shr rax,12
    mov r10,rsi
    shr r10,22
    xor rax,r10
    and eax,1023
    ; The 512 GiB rank stride disappears in the low 32 bits of this hash.
    ; Give each rank 1024 entries and keep comparing the full descriptor VA.
    mov r10d,edi
    shl r10d,10
    or eax,r10d
    shl rax,4
    lea r10,[g_desc_cache]
    add r10,rax
    cmp qword [r10],rsi
    je .desc_hit
    mov rax,[rsi]                       ; single 64-bit VRAM read on cold miss
    mov [r10],rsi
    mov [r10 + 8],rax
    jmp .desc_ready
.desc_hit:
    mov rax,[r10 + 8]
.desc_ready:
    mov r10,rax
    shr r10,32
    mov dword [rbx + 0x18],r10d         ; private_segment_size
    cmp r9d,eax
    cmova eax,r9d                       ; max(lds_bytes, desc.group_segment_fixed_size)
    mov dword [rbx + 0x1C],eax          ; group_segment_size
    mov qword [rbx + 0x20],rsi          ; kernel_object = desc_va
    mov qword [rbx + 0x28],rdx          ; kernarg_address = kernarg_va
    mov qword [rbx + 0x30],0            ; reserved2 = 0
    mov qword [rbx + 0x38],0            ; completion_signal = 0
    cmp dword [g_prof_on],0
    jne .prof_hook
.prof_back:
    cmp dword [g_cluster_on],0
    jne .cluster_pkt
.store_hdr:
    ; Release-store header LAST (x86-64 TSO guarantees prior stores are visible)
    mov word  [rbx + 0x00],r11w

    inc dword [rbp + GpuCtx.queued_disps]
    cmp dword [g_stamp_armed],0
    jne .stamp_hook

.enq_done:
    pop rbp
    pop rbx
    ret

.cluster_pkt:
    test r11d,0xFF                      ; already an ext packet (1D cluster from r8d bits 16..23): keep it
    jz .store_hdr
    ; Rewrite the packet as hsa_amd_ext_kernel_dispatch_packet_t (hsa_ext_amd.h): header type 0 (vendor
    ; specific) with the same barrier / fence bits, AmdFormat 3 at +2, setup (dims) at +3, workgroup
    ; sizes as before, +0x0C u32 cluster_count_x, +0x10 u16 cluster_count_y, +0x12 u16 cluster_count_z,
    ; +0x14 u8 cluster_size_x/y/z, +0x17 perf hints 0, +0x18.. as the plain packet, +0x30 dependency
    ; signal (must be 0: drop a recorded profiler tag), +0x38 completion signal.
    push rdx
    mov eax,ecx
    xor edx,edx
    div r8d                             ; workgroups in x
    movzx r10d,byte [g_cluster_xyz]
    xor edx,edx
    div r10d
    mov dword [rbx + 0x0C],eax          ; clusters in x
    mov eax,[g_grid_y]
    movzx r10d,byte [g_cluster_xyz + 1]
    xor edx,edx
    div r10d
    mov word  [rbx + 0x10],ax           ; clusters in y
    mov eax,[g_grid_z]
    movzx r10d,byte [g_cluster_xyz + 2]
    xor edx,edx
    div r10d
    mov word  [rbx + 0x12],ax           ; clusters in z
    mov eax,[g_cluster_xyz]
    mov dword [rbx + 0x14],eax          ; cluster sizes, perf_hint = 0
    pop rdx
    mov qword [rbx + 0x30],0
    mov al,[rbx + 0x02]                 ; dims from the plain packet's setup
    mov byte  [rbx + 0x03],al
    mov byte  [rbx + 0x02],3            ; HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH
    and r11d,0xFF00                     ; HSA_PACKET_TYPE_VENDOR_SPECIFIC (0), same fence / barrier bits
    jmp .store_hdr

.prof_hook:
    ; Profiling on. IB recording: park the current tag in reserved2 (+0x30) so
    ; replays keep the layer/phase of the recording. Live ring: own signal.
    cmp dword [rbp + GpuCtx.ib_rec_mode],0
    jne .prof_rec
    push rdx
    push r9
    movzx edx,r11w
    shr edx,8
    and edx,PROF_F_BARRIER
    mov r9d,[g_prof_tag]
    call prof_dispatch_signal           ; edi gpu, rsi desc, ecx grid_x, r8d wg_x
    mov [rbx + 0x38],rax
    pop r9
    pop rdx
    jmp .prof_back
.prof_rec:
    cmp byte [rbx + 0x02],3             ; ext (cluster) packet: +0x30 is dep_signal, never a tag
    je .prof_back
    mov eax,[g_prof_tag]
    mov [rbx + 0x30],rax
    jmp .prof_back

.stamp_hook:
    ; Stamp mode: a timestamp dispatch (barrier bit) after this kernel. Live ring only:
    ; IB recordings are not stamped (the Ergo engine enqueues directly).
    cmp dword [rbp + GpuCtx.ib_rec_mode],0
    jne .enq_done
    call mgpu_stamp_emit                ; edi gpu, rbp ctx, rsi desc, ecx grid, r8d block
    jmp .enq_done

; ----------------------------------------------------------------------------
; kfd_mgpu_ib_alloc(edi = gpu, rsi = bytes) -> rax = va (0 on failure)
; Allocates a GTT-coherent AQL packet replay buffer mapped to CPU and GPU `edi`.
; ----------------------------------------------------------------------------
kfd_mgpu_ib_alloc:
    cmp edi,[g_n_gpus]
    jae .bad
    mov edx,KFD_ALLOC_GTT_EXEC
    jmp kfd_mgpu_alloc_vram
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_ib_begin(edi = gpu, rsi = ib_va, edx = max_bytes) -> void
; Redirects kfd_mgpu_enqueue* on `gpu` into [ib_va .. ib_va+max_bytes).
; ----------------------------------------------------------------------------
kfd_mgpu_ib_begin:
    cmp edi,[g_n_gpus]
    jae .ret
    mov eax,edi
    shl eax,8
    lea rcx,[g_gpus]
    add rcx,rax
    shr edx,2                   ; max_bytes -> max_dwords
    mov [rcx + GpuCtx.ib_va],rsi
    mov [rcx + GpuCtx.ib_max_dw],edx
    mov dword [rcx + GpuCtx.ib_dw_count],0
    mov dword [rcx + GpuCtx.ib_rec_mode],1
    mov dword [rcx + GpuCtx.queued_disps],0
.ret:
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_ib_end(edi = gpu) -> eax = ib_dw_count (n_pkts * 16)
; Restores live AQL ring emission on `gpu` and returns recorded dword count.
; ----------------------------------------------------------------------------
kfd_mgpu_ib_end:
    cmp edi,[g_n_gpus]
    jae .bad
    mov eax,edi
    shl eax,8
    lea rcx,[g_gpus]
    add rcx,rax
    mov eax,[rcx + GpuCtx.ib_dw_count]
    mov dword [rcx + GpuCtx.ib_rec_mode],0
    mov qword [rcx + GpuCtx.ib_va],0
    mov dword [rcx + GpuCtx.queued_disps],0
    sfence
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_enqueue_ib(edi = gpu, rsi = ib_va, edx = ib_dw_count) -> void
; Replays recorded 64-byte AQL packets from `ib_va` into GPU `edi`'s live AQL
; ring, writing each packet's header LAST with release order.
; ----------------------------------------------------------------------------
kfd_mgpu_enqueue_ib:
    push rbx
    push rbp
    push r12

    cmp edi,[g_n_gpus]
    jae .done
    test rsi,rsi
    jz .done
    shr edx,4                   ; ib_dw_count / 16 = n_pkts
    test edx,edx
    jz .done

    mov eax,edi
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax                 ; rbp = &g_gpus[gpu]

    mov r10,[rbp + GpuCtx.wptr_val]
    mov r11,[rbp + GpuCtx.va_ring]
    mov r12d,edx                ; n_pkts
    cmp dword [g_prof_on],0
    jne .prof_copy

.copy_lp:
    mov [rbp + GpuCtx.wptr_val],r10     ; packets < r10 are complete: a kick may publish them
    call mgpu_ring_reserve
    jc .copy_done
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6
    lea rbx,[r11 + rax]         ; dst = &ring[wptr & MASK]

    ; Copy payload bytes +0x08..+0x3F (7 qwords)
    mov rax,[rsi + 0x08]
    mov [rbx + 0x08],rax
    mov rax,[rsi + 0x10]
    mov [rbx + 0x10],rax
    mov rax,[rsi + 0x18]
    mov [rbx + 0x18],rax
    mov rax,[rsi + 0x20]
    mov [rbx + 0x20],rax
    mov rax,[rsi + 0x28]
    mov [rbx + 0x28],rax
    mov rax,[rsi + 0x30]
    mov [rbx + 0x30],rax
    mov rax,[rsi + 0x38]
    mov [rbx + 0x38],rax

    ; Copy setup (+0x02) and wg_x/wg_y (+0x04)
    mov ax,[rsi + 0x02]
    mov [rbx + 0x02],ax
    mov eax,[rsi + 0x04]
    mov [rbx + 0x04],eax

    ; Write header (+0x00) LAST!
    mov ax,[rsi + 0x00]
    mov [rbx + 0x00],ax

    inc r10
    add rsi,64
    dec edx
    jnz .copy_lp

.copy_done:
    mov [rbp + GpuCtx.wptr_val],r10
    add [rbp + GpuCtx.queued_disps],r12d

.done:
    pop r12
    pop rbp
    pop rbx
    ret

.prof_copy:
    ; Profiled replay: same copy, but each packet gets a fresh completion signal
    ; (+0x38) and reserved2 (+0x30, the tag parked at record time) is cleared.
    PROF_HOST prof_host_begin, kp_n_ib_copy
    push rcx
    push r8
    push r9
    push r13
    push r14
    mov r13,rsi
    mov r14d,edx
.prof_copy_lp:
    mov [rbp + GpuCtx.wptr_val],r10
    call mgpu_ring_reserve
    jc .prof_copy_end
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6
    lea rbx,[r11 + rax]
    mov rax,[r13 + 0x08]
    mov [rbx + 0x08],rax
    mov rax,[r13 + 0x10]
    mov [rbx + 0x10],rax
    mov rax,[r13 + 0x18]
    mov [rbx + 0x18],rax
    mov rax,[r13 + 0x20]
    mov [rbx + 0x20],rax
    mov rax,[r13 + 0x28]
    mov [rbx + 0x28],rax
    mov qword [rbx + 0x30],0
    mov rsi,[r13 + 0x20]
    movzx edx,word [r13 + 0x00]
    shr edx,8
    and edx,PROF_F_BARRIER
    or edx,PROF_F_REPLAY
    mov ecx,[r13 + 0x0C]
    movzx r8d,word [r13 + 0x04]
    mov r9d,[r13 + 0x30]
    call prof_dispatch_signal
    mov [rbx + 0x38],rax
    mov ax,[r13 + 0x02]
    mov [rbx + 0x02],ax
    mov eax,[r13 + 0x04]
    mov [rbx + 0x04],eax
    mov ax,[r13 + 0x00]
    mov [rbx + 0x00],ax
    inc r10
    add r13,64
    dec r14d
    jnz .prof_copy_lp
.prof_copy_end:
    pop r14
    pop r13
    pop r9
    pop r8
    pop rcx
    PROF_HOST prof_host_end, kp_n_ib_copy
    jmp .copy_done

; ----------------------------------------------------------------------------
; kfd_mgpu_enqueue_ib_all_split(rdi = ib_va_arr, rsi = ib_dw_arr,
; edx = n_gpus, ecx = head_pkts) -> void
; Enqueues recorded AQL packets across all `n_gpus` GPUs. When `head_pkts > 0`,
; enqueues the first `head_pkts` packets per GPU, calls `kfd_mgpu_kick_all`
; (early doorbell), and then enqueues the remaining tail packets.
; When `head_pkts == 0`, performs a single pass with no early doorbell.
; ----------------------------------------------------------------------------
kfd_mgpu_enqueue_ib_all_split:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; ib_va_arr (qword[n_gpus])
    mov r13,rsi                 ; ib_dw_arr (dword[n_gpus])
    mov r14d,edx                ; n_gpus
    mov r15d,ecx                ; head_pkts

    test r15d,r15d
    jnz .split_path

    ; Baseline single-pass enqueue (head_pkts == 0)
    xor ebx,ebx
.single_lp:
    cmp ebx,r14d
    jge .split_done
    mov edi,ebx
    mov rsi,[r12 + rbx*8]
    mov edx,[r13 + rbx*4]
    call kfd_mgpu_enqueue_ib
    inc ebx
    jmp .single_lp

.split_path:
    cmp r15d,4096               ; guard against 32-bit shift overflow
    jbe .head_ok
    mov r15d,4096
.head_ok:
    mov ebp,r15d
    shl ebp,4                   ; ebp = head_dw = head_pkts * 16

    ; Pass 1: enqueue up to head_dw dwords per GPU
    xor ebx,ebx
.p1_lp:
    cmp ebx,r14d
    jge .p1_kick
    mov edx,[r13 + rbx*4]
    cmp edx,ebp
    jbe .p1_enq
    mov edx,ebp
.p1_enq:
    mov edi,ebx
    mov rsi,[r12 + rbx*8]
    call kfd_mgpu_enqueue_ib
    inc ebx
    jmp .p1_lp

.p1_kick:
    call kfd_mgpu_kick_all

    ; Pass 2: enqueue remaining tail dwords per GPU
    xor ebx,ebx
.p2_lp:
    cmp ebx,r14d
    jge .split_done
    mov edx,[r13 + rbx*4]
    sub edx,ebp
    jbe .p2_next
    mov eax,ebp
    shl rax,2                   ; head_dw * 4 = head_pkts * 64 bytes
    mov rsi,[r12 + rbx*8]
    add rsi,rax
    mov edi,ebx
    call kfd_mgpu_enqueue_ib
.p2_next:
    inc ebx
    jmp .p2_lp

.split_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_kick_all -> updates amd_queue.write_dispatch_id & rings BAR2
; 64-bit AQL doorbell (wptr - 1) on all GPUs with new
; packets. Two-pass batching reduces 10 sfences -> 2
; and tightens 8-GPU Lamport launch lockstep.
; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; m_make_queue(rbp = GpuCtx*, va_ring/eop/ptrs/sig/cwsr set) -> rax = 0 / < 0
; The queue part of kfd_mgpu_init (steps 5-7) for a second AQL queue on the same GPU.
; ----------------------------------------------------------------------------
m_make_queue:
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; 5. Allocate AQL ring (2 * MGPU_AQL_RING_SIZE with KFD_MEM_AQL_QUEUE, mmap 1x ring_size)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_ring]
    mov rdx,MGPU_AQL_RING_ALLOC
    mov ecx,(KFD_ALLOC_GTT_EXEC | KFD_MEM_AQL_QUEUE)
    lea r8,[rbp + GpuCtx.h_ring]
    mov r9d,2                   ; do_mmap = 2 -> mmap 1x MGPU_AQL_RING_SIZE
    call m_alloc_one
    test rax,rax
    js .mq_err

    ; EOP (4 KiB VRAM exec)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_eop]
    mov rdx,MGPU_EOP_SIZE
    mov ecx,(KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE)
    lea r8,[rbp + GpuCtx.h_eop]
    xor r9d,r9d
    call m_alloc_one
    test rax,rax
    js .mq_err

    ; amd_queue_t page (4 KiB coherent GTT)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_ptrs]
    mov rdx,4096
    mov ecx,KFD_ALLOC_GTT_EXEC
    lea r8,[rbp + GpuCtx.h_ptrs]
    mov r9d,1
    call m_alloc_one
    test rax,rax
    js .mq_err

    ; amd_signal_t page (4 KiB coherent GTT)
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_sig]
    mov rdx,4096
    mov ecx,KFD_ALLOC_GTT_EXEC
    lea r8,[rbp + GpuCtx.h_sig]
    mov r9d,1
    call m_alloc_one
    test rax,rax
    js .mq_err

    ; CWSR buffer
    mov rdi,rbp
    mov rsi,[rbp + GpuCtx.va_cwsr]
    mov rdx,[m_cwsr_alloc_sz]
    mov ecx,(KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT)
    lea r8,[rbp + GpuCtx.h_cwsr]
    xor r9d,r9d
    call m_alloc_one
    test rax,rax
    js .mq_err

    ; Zero AQL ring, amd_queue_t, amd_signal_t
    mov rdi,[rbp + GpuCtx.va_ring]
    xor eax,eax
    mov ecx,MGPU_AQL_RING_SIZE / 8
    rep stosq
    mov rdi,[rbp + GpuCtx.va_ptrs]
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[rbp + GpuCtx.va_sig]
    mov ecx,4096 / 8
    rep stosq

    ; Initialize every AQL ring slot header to HSA_PACKET_TYPE_INVALID (1)
    mov rdi,[rbp + GpuCtx.va_ring]
    mov ecx,MGPU_AQL_RING_PKTS
.init_ring_lp:
    mov word [rdi],AQL_HDR_INVALID
    add rdi,64
    dec ecx
    jnz .init_ring_lp

    ; Initialize amd_queue_t at va_ptrs
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov dword [rbx + AMD_Q_TYPE],0
    mov dword [rbx + AMD_Q_FEATURES],1
    mov rax,[rbp + GpuCtx.va_ring]
    mov [rbx + AMD_Q_BASE_ADDR],rax
    mov dword [rbx + AMD_Q_SIZE],MGPU_AQL_RING_PKTS
    mov eax,[m_max_cu_id]
    mov [rbx + AMD_Q_MAX_CU_ID],eax
    mov dword [rbx + AMD_Q_MAX_WAVE_ID],15
    mov dword [rbx + AMD_Q_READ_DISP_OFF],AMD_Q_READ_DISP_ID
    cmp dword [kp_qprop],0
    je .no_qprof
    or dword [rbx + AMD_Q_PROPERTIES],AMD_QP_ENABLE_PROFILING
.no_qprof:

    ; Initialize amd_signal_t at va_sig
    mov rbx,[rbp + GpuCtx.va_sig]
    mov qword [rbx + AMD_SIG_KIND],1
    mov qword [rbx + AMD_SIG_VALUE],0

    mov qword [rbp + GpuCtx.wptr_val],0
    mov qword [rbp + GpuCtx.rd_cache],0
    mov qword [rbp + GpuCtx.last_kick_wptr],0
    mov qword [rbp + GpuCtx.last_desc_va],0
    mov dword [rbp + GpuCtx.last_lds],0xFFFFFFFF
    mov dword [rbp + GpuCtx.last_block_x],0
    mov dword [rbp + GpuCtx.queued_disps],0
    mov qword [rbp + GpuCtx.ib_va],0
    mov dword [rbp + GpuCtx.ib_max_dw],0
    mov dword [rbp + GpuCtx.ib_dw_count],0
    mov dword [rbp + GpuCtx.ib_rec_mode],0

    ; 6. Create 3-XCC AQL compute queue (KFD_QUEUE_TYPE_COMPUTE_AQL = 2)
    lea rdi,[m_ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[m_ioc_buf]
    mov rax,[rbp + GpuCtx.va_ring]
    mov [rdx+0],rax                         ; ring_base_address
    mov rax,[rbp + GpuCtx.va_ptrs]
    lea rcx,[rax + AMD_Q_WRITE_DISP_ID]
    mov [rdx+8],rcx                         ; write_pointer_address
    lea rcx,[rax + AMD_Q_READ_DISP_ID]
    mov [rdx+16],rcx                        ; read_pointer_address
    mov dword [rdx+32],MGPU_AQL_RING_SIZE   ; ring_size
    mov eax,[rbp + GpuCtx.gpu_id]
    mov [rdx+36],eax                        ; gpu_id
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE_AQL ; queue_type = 2
    mov dword [rdx+44],100                  ; queue_percentage
    mov dword [rdx+48],7                    ; queue_priority
    mov rax,[rbp + GpuCtx.va_eop]
    mov [rdx+56],rax                        ; eop_buffer_address
    mov qword [rdx+64],MGPU_EOP_SIZE        ; eop_buffer_size
    mov rax,[rbp + GpuCtx.va_cwsr]
    mov [rdx+72],rax                        ; ctx_save_restore_address
    mov eax,[m_cwsr_sz]
    mov [rdx+80],eax                        ; ctx_save_restore_size
    mov eax,[m_ctl_sz]
    mov [rdx+84],eax                        ; ctl_stack_size

    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .mq_err
    mov eax,[m_ioc_buf+52]
    mov [rbp + GpuCtx.queue_id],eax
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov [rbx + AMD_Q_ID],rax

    ; 7. Map BAR2 doorbell
    mov r13,[m_ioc_buf+24]
    mov r9,r13
    and r9,-4096
    and r13,4095
    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[g_fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .mq_err
    add rax,r13
    mov [rbp + GpuCtx.doorbell_ptr],rax
    mov rbx,[rbp + GpuCtx.va_ptrs]
    mov [rbx + AMD_Q_DOORBELL_SIG],rax
    sfence
    xor eax,eax
    jmp .mq_ret
.mq_err:
    mov rax,-12
.mq_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Second AQL queue per GPU (g_q2_want = 1 before kfd_mgpu_init). g_gpus[g] always holds the
; SELECTED queue's fields (ring, ptrs, signal, doorbell, wptr, caches); m_q2_ctx[g] holds the other
; one's, so every enqueue path works unchanged on the selected queue. kick_all and sync_all cover
; both queues. Cross-queue order: kfd_mgpu_signal / kfd_mgpu_wait_sig.
; ----------------------------------------------------------------------------
; m_q_swap(edi = gpu): exchange the queue fields of g_gpus[g] and m_q2_ctx[g] (clobbers rax rcx rdx rsi)
m_q_swap:
    mov eax,edi
    shl eax,8
    lea rsi,[g_gpus]
    add rsi,rax
    lea rdx,[m_q2_ctx]
    add rdx,rax
    mov rax,[rsi + 0x8]
    mov rcx,[rdx + 0x8]
    mov [rsi + 0x8],rcx
    mov [rdx + 0x8],rax
    mov rax,[rsi + 0x10]
    mov rcx,[rdx + 0x10]
    mov [rsi + 0x10],rcx
    mov [rdx + 0x10],rax
    mov rax,[rsi + 0x18]
    mov rcx,[rdx + 0x18]
    mov [rsi + 0x18],rcx
    mov [rdx + 0x18],rax
    mov rax,[rsi + 0x20]
    mov rcx,[rdx + 0x20]
    mov [rsi + 0x20],rcx
    mov [rdx + 0x20],rax
    mov rax,[rsi + 0x28]
    mov rcx,[rdx + 0x28]
    mov [rsi + 0x28],rcx
    mov [rdx + 0x28],rax
    mov rax,[rsi + 0x30]
    mov rcx,[rdx + 0x30]
    mov [rsi + 0x30],rcx
    mov [rdx + 0x30],rax
    mov rax,[rsi + 0x40]
    mov rcx,[rdx + 0x40]
    mov [rsi + 0x40],rcx
    mov [rdx + 0x40],rax
    mov rax,[rsi + 0x48]
    mov rcx,[rdx + 0x48]
    mov [rsi + 0x48],rcx
    mov [rdx + 0x48],rax
    mov rax,[rsi + 0x50]
    mov rcx,[rdx + 0x50]
    mov [rsi + 0x50],rcx
    mov [rdx + 0x50],rax
    mov rax,[rsi + 0x58]
    mov rcx,[rdx + 0x58]
    mov [rsi + 0x58],rcx
    mov [rdx + 0x58],rax
    mov rax,[rsi + 0x60]
    mov rcx,[rdx + 0x60]
    mov [rsi + 0x60],rcx
    mov [rdx + 0x60],rax
    mov rax,[rsi + 0x68]
    mov rcx,[rdx + 0x68]
    mov [rsi + 0x68],rcx
    mov [rdx + 0x68],rax
    mov rax,[rsi + 0x70]
    mov rcx,[rdx + 0x70]
    mov [rsi + 0x70],rcx
    mov [rdx + 0x70],rax
    mov rax,[rsi + 0x78]
    mov rcx,[rdx + 0x78]
    mov [rsi + 0x78],rcx
    mov [rdx + 0x78],rax
    mov rax,[rsi + 0x80]
    mov rcx,[rdx + 0x80]
    mov [rsi + 0x80],rcx
    mov [rdx + 0x80],rax
    mov rax,[rsi + 0x88]
    mov rcx,[rdx + 0x88]
    mov [rsi + 0x88],rcx
    mov [rdx + 0x88],rax
    mov rax,[rsi + 0xA8]
    mov rcx,[rdx + 0xA8]
    mov [rsi + 0xA8],rcx
    mov [rdx + 0xA8],rax
    mov eax,edi
    xor dword [g_cur_q + rax*4],1
    ret

; kfd_mgpu_select_queue(edi = gpu, esi = 0 | 1): enqueues on GPU edi go to that queue from now on
kfd_mgpu_select_queue:
    cmp dword [g_q2_on],0
    je .ret
    push rsi
    push rdx
    push rcx
    push rax
    mov eax,edi
    cmp [g_cur_q + rax*4],esi
    je .same
    call m_q_swap
.same:
    pop rax
    pop rcx
    pop rdx
    pop rsi
.ret:
    ret

; kfd_mgpu_select_queue_all(esi = 0 | 1)
kfd_mgpu_select_queue_all:
    push rdi
    xor edi,edi
.lp:
    cmp edi,[g_n_gpus]
    jge .done
    call kfd_mgpu_select_queue
    inc edi
    jmp .lp
.done:
    pop rdi
    ret

; m_q2_init: second queue on every GPU (VA: the GPU's internal aperture + 8 GiB)
m_q2_init:
    push rbx
    push rbp
    push r12
    xor r12d,r12d
.lp:
    cmp r12d,[g_n_gpus]
    jge .done
    mov edi,r12d
    call m_q_swap
    mov eax,r12d
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax
    mov rax,r12
    shl rax,34
    mov rcx,0x0000001200000000
    add rax,rcx
    mov [rbp + GpuCtx.va_ring],rax
    add rax,0x00400000
    mov [rbp + GpuCtx.va_eop],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_ptrs],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_sig],rax
    add rax,0x00100000
    mov [rbp + GpuCtx.va_cwsr],rax
    call m_make_queue
    mov rbx,rax
    mov edi,r12d
    call m_q_swap
    test rbx,rbx
    js .err
    inc r12d
    jmp .lp
.done:
    mov dword [g_q2_on],1
    xor eax,eax
    jmp .ret
.err:
    mov rax,rbx
.ret:
    pop r12
    pop rbp
    pop rbx
    ret

; m_barrier_pkt(edi = gpu, rsi = dep signal VA | 0, rdx = completion signal VA | 0) -> CF = 1 on no ring space
; AQL BARRIER_AND, barrier bit, agent-scope acquire / release, on the selected queue.
m_barrier_pkt:
    mov eax,AQL_HDR_BARRIER_AND_AGENT
.hdr:                                   ; eax = header
    push rbx
    push rbp
    push r10
    push rax
    mov eax,edi
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax
    mov r10,[rbp + GpuCtx.wptr_val]
    call mgpu_ring_reserve
    jc .ret
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6
    mov rbx,[rbp + GpuCtx.va_ring]
    add rbx,rax
    mov word  [rbx + 0x02],0
    mov dword [rbx + 0x04],0
    mov qword [rbx + 0x08],rsi
    mov qword [rbx + 0x10],0
    mov qword [rbx + 0x18],0
    mov qword [rbx + 0x20],0
    mov qword [rbx + 0x28],0
    mov qword [rbx + 0x30],0
    mov qword [rbx + 0x38],rdx
    mov eax,[rsp]
    mov word  [rbx + 0x00],ax
    inc r10
    mov [rbp + GpuCtx.wptr_val],r10
    clc
.ret:
    pop rax                             ; (flags kept)
    pop r10
    pop rbp
    pop rbx
    ret

; kfd_mgpu_signal(edi = gpu, rsi = amd_signal_t VA): value := 1 now; the CP decrements it to 0 when
; every packet enqueued before on the selected queue has completed
kfd_mgpu_signal:
    push rdx
    push rsi
    mov qword [rsi + AMD_SIG_KIND],1
    mov qword [rsi + AMD_SIG_VALUE],1
    mov rdx,rsi
    xor esi,esi
    call m_barrier_pkt
    pop rsi
    pop rdx
    ret

; kfd_mgpu_signal_nobar(edi = gpu, rsi = amd_signal_t VA): value := 1 now; the CP decrements it to 0 as soon as it reaches the
; packet (no barrier bit, no fences): after a barrier dispatch that is once that dispatch has launched, i.e. everything
; before it has completed and released.
kfd_mgpu_signal_nobar:
    push rdx
    push rsi
    mov qword [rsi + AMD_SIG_KIND],1
    mov qword [rsi + AMD_SIG_VALUE],1
    mov rdx,rsi
    xor esi,esi
    mov eax,AQL_HDR_BARRIER_AND_NOBAR
    call m_barrier_pkt.hdr
    pop rsi
    pop rdx
    ret

; kfd_mgpu_wait_sig(edi = gpu, rsi = amd_signal_t VA): later packets on the selected queue start
; after that signal reached 0 (and after the packets before on this queue)
kfd_mgpu_wait_sig:
    push rdx
    xor edx,edx
    call m_barrier_pkt
    pop rdx
    ret

kfd_mgpu_kick_all:
    lea r8,[g_gpus]
    call m_kick_arr
    cmp dword [g_q2_on],0
    je .k1
    lea r8,[m_q2_ctx]
    call m_kick_arr
.k1:
    ret

; m_kick_arr(r8 = GpuCtx array): publish wptrs and ring doorbells of g_n_gpus queues
m_kick_arr:
    push r8
    xor r9d,r9d                 ; bitmask of GPUs with new packets to kick
    xor ecx,ecx
.pass1_wptr:
    cmp ecx,[g_n_gpus]
    jge .pass1_done
    mov r10,[r8 + GpuCtx.wptr_val]
    cmp r10,[r8 + GpuCtx.last_kick_wptr]
    je .p1_next
    mov rax,[r8 + GpuCtx.va_ptrs]
    mov [rax + AMD_Q_WRITE_DISP_ID],r10
    bts r9d,ecx
.p1_next:
    add r8,GpuCtx_size
    inc ecx
    jmp .pass1_wptr

.pass1_done:
    test r9d,r9d
    jz .done_nofence
    sfence                      ; flush all AQL packets + write_dispatch_ids once

    xor ecx,ecx
    mov r8,[rsp]
.pass2_db:
    cmp ecx,[g_n_gpus]
    jge .done
    bt r9d,ecx
    jnc .p2_next
    mov r10,[r8 + GpuCtx.wptr_val]
    mov [r8 + GpuCtx.last_kick_wptr],r10
    lea r11,[r10 - 1]
    mov rax,[r8 + GpuCtx.doorbell_ptr]
    mov [rax],r11
.p2_next:
    add r8,GpuCtx_size
    inc ecx
    jmp .pass2_db

.done:
    sfence
    PROF_HOST prof_host_mark, kp_n_kick
.done_nofence:
    pop r8
    ret

; ----------------------------------------------------------------------------
; Stamp mode: sampled per-kernel GPU timing without completion signals or queue
; profiling (the KPROF path hung the GPUs under serving load on 12-19).
;
; kfd_mgpu_stamp_init() -> eax = 0 / -1: allocates the coherent-GTT value and kernarg
;   arrays (MGPU_MAX_GPUS * MGPU_STAMP_MAX slots) and points every kernarg at its slot.
; kfd_mgpu_stamp_set_kernel(edi = gpu, rsi = desc VA of k_cb_ergo_tstamp on that GPU)
; kfd_mgpu_stamp_arm() -> eax = 0 / -1: per GPU resets the slot count and enqueues one
;   start stamp (slot 0, meta desc = 0); from then on every kfd_mgpu_enqueue* kernel
;   dispatch is followed by a stamp dispatch (AQL barrier bit: it starts when the
;   kernel has completed). Stamps do not count in queued_disps, so the engine's
;   first-dispatch system-scope acquire is unchanged.
; kfd_mgpu_stamp_disarm()
; After a successful kfd_mgpu_sync_all, for GPU g and slots 1 .. g_stamp_n[g] - 1:
;   duration of the dispatch in g_stamp_meta[g][k] = vals[g][k] - vals[g][k - 1] ticks
;   (that kernel's launch + execution + the stamp's launch; the queue is serialized).
; ----------------------------------------------------------------------------
kfd_mgpu_stamp_init:
    push rbx
    push r12
    cmp qword [g_stamp_vals],0
    jne .ok
    mov rdi,MGPU_MAX_GPUS * MGPU_STAMP_MAX * 8
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .fail
    mov [g_stamp_vals],rax
    mov rbx,rax
    mov rdi,MGPU_MAX_GPUS * MGPU_STAMP_MAX * 16
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .fail
    mov [g_stamp_ka],rax
    xor ecx,ecx
.ka_lp:
    cmp ecx,MGPU_MAX_GPUS * MGPU_STAMP_MAX
    jge .ka_done
    lea rdx,[rbx + rcx*8]               ; value slot
    mov r12,rcx
    shl r12,4
    mov [rax + r12],rdx
    mov qword [rax + r12 + 8],0
    mov qword [rbx + rcx*8],0
    inc ecx
    jmp .ka_lp
.ka_done:
    sfence
.ok:
    xor eax,eax
    pop r12
    pop rbx
    ret
.fail:
    mov eax,-1
    pop r12
    pop rbx
    ret

kfd_mgpu_stamp_set_kernel:
    cmp edi,MGPU_MAX_GPUS
    jae .ret
    lea rax,[g_stamp_desc]
    mov [rax + rdi*8],rsi
.ret:
    ret

kfd_mgpu_stamp_arm:
    push rbx
    push rbp
    push r12
    mov eax,-1
    cmp qword [g_stamp_vals],0
    je .ret
    xor r12d,r12d
.chk:
    cmp r12d,[g_n_gpus]
    jge .go
    lea rax,[g_stamp_desc]
    cmp qword [rax + r12*8],0
    mov eax,-1
    je .ret
    inc r12d
    jmp .chk
.go:
    xor r12d,r12d
.g_lp:
    cmp r12d,[g_n_gpus]
    jge .armed
    lea rax,[g_stamp_n]
    mov dword [rax + r12*4],0
    lea rax,[g_stamp_drops]
    mov dword [rax + r12*4],0
    mov eax,r12d
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax
    mov edi,r12d
    xor esi,esi                         ; meta desc 0 = arm stamp
    xor ecx,ecx
    xor r8d,r8d
    call mgpu_stamp_emit
    inc r12d
    jmp .g_lp
.armed:
    mov dword [g_stamp_armed],1
    xor eax,eax
.ret:
    pop r12
    pop rbp
    pop rbx
    ret

kfd_mgpu_stamp_disarm:
    mov dword [g_stamp_armed],0
    ret

; mgpu_stamp_emit(edi = gpu, rbp = &g_gpus[gpu], rsi = desc VA of the dispatch it ends,
; ecx = grid_x, r8d = block_x): records the slot metadata and enqueues one stamp packet.
; Preserves every register.
mgpu_stamp_emit:
    push rax
    push rbx
    push rcx
    push rdx
    push r9
    push r10
    push r11
    push r12
    mov eax,edi
    lea rdx,[g_stamp_n]
    mov r9d,[rdx + rax*4]               ; k = slot in this GPU's array
    cmp r9d,MGPU_STAMP_MAX
    jae .drop
    imul r12,rax,MGPU_STAMP_MAX
    add r12,r9                          ; s = gpu * MAX + k
    mov r11,r12
    shl r11,5
    lea rbx,[g_stamp_meta]
    add rbx,r11
    mov [rbx + 0],rsi
    mov [rbx + 8],ecx
    mov [rbx + 12],r8d
    mov r11d,[g_stamp_tag]
    mov [rbx + 16],r11d
    mov [rbx + 20],r9d
    mov r11,[g_stamp_vals]
    mov qword [r11 + r12*8],0           ; an unexecuted stamp reads 0
    mov r10,[rbp + GpuCtx.wptr_val]
    call mgpu_ring_reserve
    jc .drop
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6
    mov rbx,[rbp + GpuCtx.va_ring]
    add rbx,rax
    inc r10
    mov [rbp + GpuCtx.wptr_val],r10
    mov word  [rbx + 0x02],1            ; setup: 1D
    mov word  [rbx + 0x04],32           ; workgroup 32 x 1 x 1
    mov word  [rbx + 0x06],1
    mov word  [rbx + 0x08],1
    mov word  [rbx + 0x0A],0
    mov dword [rbx + 0x0C],32           ; grid 32 x 1 x 1
    mov dword [rbx + 0x10],1
    mov dword [rbx + 0x14],1
    mov dword [rbx + 0x18],0            ; private segment
    mov dword [rbx + 0x1C],0            ; group segment
    mov eax,edi
    lea rdx,[g_stamp_desc]
    mov rax,[rdx + rax*8]
    mov [rbx + 0x20],rax                ; kernel_object
    mov rax,[g_stamp_ka]
    mov r11,r12
    shl r11,4
    add rax,r11
    mov [rbx + 0x28],rax                ; kernarg -> value slot s
    mov qword [rbx + 0x30],0
    mov qword [rbx + 0x38],0
    mov word  [rbx + 0x00],AQL_HDR_DISP_STAMP   ; header last
    mov eax,edi
    lea rdx,[g_stamp_n]
    inc dword [rdx + rax*4]
    jmp .out
.drop:
    mov eax,edi
    lea rdx,[g_stamp_drops]
    inc dword [rdx + rax*4]
.out:
    pop r12
    pop r11
    pop r10
    pop r9
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_snapshot(rdi = u64 out[g_n_gpus * 6]) -> eax = g_n_gpus
; Failure record, host reads only (no sync, no doorbell, no queue teardown). Per GPU:
; queued_disps, software write index (wptr_val), last kicked write index,
; amd_queue_t.read_dispatch_id (+0x80: CP consumption, may run ahead of execution),
; amd_queue_t.write_dispatch_id (+0x38), sync barrier signal value (+0x08).
; ----------------------------------------------------------------------------
global kfd_mgpu_snapshot
kfd_mgpu_snapshot:
    push rbx
    xor ecx,ecx
    lea r8,[g_gpus]
.lp:
    cmp ecx,[g_n_gpus]
    jge .done
    mov eax,[r8 + GpuCtx.queued_disps]
    mov [rdi + 0],rax
    mov rax,[r8 + GpuCtx.wptr_val]
    mov [rdi + 8],rax
    mov rax,[r8 + GpuCtx.last_kick_wptr]
    mov [rdi + 16],rax
    mov rdx,[r8 + GpuCtx.va_ptrs]
    mov rax,[rdx + AMD_Q_READ_DISP_ID]
    mov [rdi + 24],rax
    mov rax,[rdx + AMD_Q_WRITE_DISP_ID]
    mov [rdi + 32],rax
    mov rdx,[r8 + GpuCtx.va_sig]
    mov rax,[rdx + AMD_SIG_VALUE]
    mov [rdi + 40],rax
    add rdi,48
    add r8,GpuCtx_size
    inc ecx
    jmp .lp
.done:
    mov eax,[g_n_gpus]
    pop rbx
    ret

; ----------------------------------------------------------------------------
; mgpu_now_ns -> rax = CLOCK_MONOTONIC in ns. Preserves every other register.
; ----------------------------------------------------------------------------
mgpu_now_ns:
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov eax,MGPU_SYS_clock_gettime
    mov edi,MGPU_CLOCK_MONOTONIC
    lea rsi,[g_mgpu_ts]
    syscall
    mov rax,[g_mgpu_ts]
    imul rax,rax,1000000000
    add rax,[g_mgpu_ts + 8]
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; mgpu_ring_reserve(rbp = &g_gpus[gpu], r10 = index of the packet about to be
; written) -> waits until the CP has read far enough that slot r10 & MASK holds
; no unread packet. The enqueue paths never checked: a step that queued more than
; MGPU_AQL_RING_PKTS packets ahead of the CP overwrote live packets. Fast path:
; one compare against a cached read index. Slow path: refresh it from
; amd_queue_t.read_dispatch_id, kick every GPU's written packets (GpuCtx.wptr_val
; is kept current by all writers) and wait. CF = 0: slot free. CF = 1: gave up
; after MGPU_RING_SPIN_MAX pauses (or an earlier failure): g_mgpu_fatal is set, the
; caller must not write the packet, and kfd_mgpu_sync_all returns -1 from then on.
; Preserves every register.
; ----------------------------------------------------------------------------
mgpu_ring_reserve:
    cmp dword [g_mgpu_fatal],0
    jne .fail_fast
    push rax
    mov rax,r10
    sub rax,[rbp + GpuCtx.rd_cache]
    cmp rax,MGPU_AQL_RING_PKTS - MGPU_RING_HEADROOM
    jb .fast
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    mov rdx,[rbp + GpuCtx.va_ptrs]
    mov rdx,[rdx + AMD_Q_READ_DISP_ID]
    mov [rbp + GpuCtx.rd_cache],rdx
    mov rax,r10
    sub rax,rdx
    cmp rax,MGPU_AQL_RING_PKTS - MGPU_RING_HEADROOM
    jb .out
    inc qword [g_ring_stalls]
    ; Publish every GPU's written packets, not only this one's: the CP here may be
    ; running a collective that waits on a peer whose packets the host has not kicked.
    call kfd_mgpu_kick_all
    mov r10,[rsp + 8]                   ; restore r10 (kick_all clobbers it)
    mov ecx,MGPU_RING_SPIN_MAX
.spin:
    pause
    mov rdx,[rbp + GpuCtx.va_ptrs]
    mov rdx,[rdx + AMD_Q_READ_DISP_ID]
    mov rax,r10
    sub rax,rdx
    cmp rax,MGPU_AQL_RING_PKTS - MGPU_RING_HEADROOM
    jb .seen
    dec ecx
    jnz .spin
    ; No progress: never write over an unread packet. Fail sticky; the caller drops the
    ; packet and the next kfd_mgpu_sync_all returns -1.
    inc qword [g_ring_overruns]
    mov dword [g_mgpu_fatal],1
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rax
    stc
    ret
.seen:
    mov [rbp + GpuCtx.rd_cache],rdx
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
.fast:
    pop rax
    clc
    ret
.fail_fast:
    stc
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu_sync_all -> appends AQL BARRIER_AND(SYSTEM) with completion_signal
; on all GPUs, kicks doorbells, polls sig->value == 0
; ----------------------------------------------------------------------------
; m_sync_emit: one BARRIER_AND(SYS) a GPU, completing the queue's own sync signal
m_sync_emit:
    push rbx
    push rbp
    push r12
    xor r12d,r12d
.emit_lp:
    cmp r12d,[g_n_gpus]
    jge .emit_done
    mov eax,r12d
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax

    ; Reset per-GPU amd_signal_t.value = 1
    mov rdx,[rbp + GpuCtx.va_sig]
    mov qword [rdx + AMD_SIG_VALUE],1

    ; Append 64-byte HSA_PACKET_TYPE_BARRIER_AND (type=3, bar=1, SYS/SYS)
    mov r10,[rbp + GpuCtx.wptr_val]
    call mgpu_ring_reserve
    jc .emit_ret
    mov eax,r10d
    and eax,MGPU_AQL_RING_MASK
    shl rax,6
    mov rbx,[rbp + GpuCtx.va_ring]
    add rbx,rax

    mov word  [rbx + 0x02],0
    mov dword [rbx + 0x04],0
    mov qword [rbx + 0x08],0            ; dep_signal[0]
    mov qword [rbx + 0x10],0            ; dep_signal[1]
    mov qword [rbx + 0x18],0            ; dep_signal[2]
    mov qword [rbx + 0x20],0            ; dep_signal[3]
    mov qword [rbx + 0x28],0            ; dep_signal[4]
    mov qword [rbx + 0x30],0            ; reserved2
    mov qword [rbx + 0x38],rdx          ; completion_signal = va_sig
    ; Write header LAST!
    mov word  [rbx + 0x00],AQL_HDR_BARRIER_AND_SYS

    inc r10
    mov [rbp + GpuCtx.wptr_val],r10
    inc r12d
    jmp .emit_lp
.emit_done:
    clc
.emit_ret:
    pop r12
    pop rbp
    pop rbx
    ret

kfd_mgpu_sync_all:
    push rbx
    push rbp
    push r12

    mov rax,-1
    cmp dword [g_mgpu_fatal],0          ; a dropped packet: this batch is incomplete
    jne .ret

    cmp dword [g_q2_on],0
    je .q0_emit
    mov esi,1
    call kfd_mgpu_select_queue_all
    call m_sync_emit
    jc .sync_fail_q0
    xor esi,esi
    call kfd_mgpu_select_queue_all
.q0_emit:
    xor esi,esi
    call kfd_mgpu_select_queue_all
    call m_sync_emit
    jc .sync_fail
    jmp .kick

.sync_fail_q0:
    xor esi,esi
    call kfd_mgpu_select_queue_all
    jmp .sync_fail

.kick:
    call kfd_mgpu_kick_all
    PROF_HOST prof_host_begin, kp_n_wait

    ; Wait for all GPUs to decrement amd_signal_t.value from 1 -> 0, at most
    ; MGPU_SYNC_TIMEOUT_NS of wall-clock time (a fixed pause count varied 5-20 s with CPU)
    call mgpu_now_ns
    mov rdx,MGPU_SYNC_TIMEOUT_NS
    add rax,rdx
    mov [g_sync_deadline],rax
    xor r12d,r12d
.wait_gpu:
    cmp r12d,[g_n_gpus]
    jge .ok
    mov eax,r12d
    shl eax,8
    lea rbp,[g_gpus]
    add rbp,rax
    mov rbx,[rbp + GpuCtx.va_sig]
.spin_outer:
    mov ecx,65536
.spin:
    cmp qword [rbx + AMD_SIG_VALUE],0
    je .next_gpu
    pause
    dec ecx
    jnz .spin
    call mgpu_now_ns
    cmp rax,[g_sync_deadline]
    jb .spin_outer
.sync_fail:
    mov rax,-1
    jmp .ret
.next_gpu:
    mov dword [rbp + GpuCtx.queued_disps],0
    inc r12d
    jmp .wait_gpu

.ok:
    cmp dword [g_q2_on],0
    je .ok_q
    xor r12d,r12d
.wait_q2:
    cmp r12d,[g_n_gpus]
    jge .ok_q
    mov eax,r12d
    shl eax,8
    lea rbp,[m_q2_ctx]
    add rbp,rax
    mov rbx,[rbp + GpuCtx.va_sig]
.spin2_outer:
    mov ecx,65536
.spin2:
    cmp qword [rbx + AMD_SIG_VALUE],0
    je .next_q2
    pause
    dec ecx
    jnz .spin2
    call mgpu_now_ns
    cmp rax,[g_sync_deadline]
    jb .spin2_outer
    jmp .sync_fail
.next_q2:
    mov dword [rbp + GpuCtx.queued_disps],0
    inc r12d
    jmp .wait_q2
.ok_q:
    lfence
    cmp dword [g_prof_on],0
    jne .prof_sync
.ok_ret:
    xor eax,eax
.ret:
    pop r12
    pop rbp
    pop rbx
    ret

.prof_sync:
    PROF_HOST prof_host_end, kp_n_wait
    call prof_sync_point        ; every queue drained: harvest when rings are filling up
    jmp .ok_ret

; ----------------------------------------------------------------------------
; kfd_mgpu_fini -> destroys all queues and closes fds
; ----------------------------------------------------------------------------
kfd_mgpu_fini:
    call prof_fini              ; no-op unless profiling is on
    push rbx
    push r12
    xor r12d,r12d
.lp:
    cmp r12d,[g_n_gpus]
    jge .close_kfd
    mov eax,r12d
    shl eax,8
    lea rbx,[g_gpus]
    add rbx,rax
    lea rdx,[m_ioc_buf]
    mov eax,[rbx + GpuCtx.queue_id]
    mov [rdx+0],eax
    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall
    mov edi,[rbx + GpuCtx.fd_drm]
    mov eax,SYS_close
    syscall
    inc r12d
    jmp .lp
.close_kfd:
    mov edi,[g_fd_kfd]
    mov eax,SYS_close
    syscall
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Profiler backend (gfx1250 KFD AQL). Only reached when PLASM_KPROF is set.
; ----------------------------------------------------------------------------

; kp_setup() -> allocates PROF_RING amd_signal_t per GPU, marks them
; AMD_SIGNAL_KIND_USER and attaches them to the portable core. Default: one ring
; per GPU in its own CPU-visible VRAM (CP signal writes stay on the device; GTT
; signals incur host-fabric barrier overhead). PLASM_KPROF_SIG=gtt (or VRAM alloc
; failure) uses one coherent GTT block instead. On failure profiling stays off.
kp_setup:
    push rbx
    push r12
    lea rsi,[kp_env_sig]
    call prof_getenv
    test rax,rax
    jz kp_setup_vram
    cmp byte [rax],'g'
    jne kp_setup_vram
kp_setup_gtt:
    mov eax,[g_n_gpus]
    shl rax,PROF_RING_LOG2 + 6
    mov r12,rax
    mov rdi,rax
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .out
    mov rbx,rax
    mov rdi,rax
    mov rcx,r12
    shr rcx,3
    xor eax,eax
    rep stosq
    mov rdi,rbx
    mov rcx,r12
    shr rcx,6
.kind_lp:
    mov qword [rdi + AMD_SIG_KIND],1
    add rdi,64
    dec rcx
    jnz .kind_lp
    sfence
    lea rdi,[kp_backend]
    mov [rdi + ProfBackend.sig_base],rbx
    mov eax,[g_n_gpus]
    mov [rdi + ProfBackend.n_queues],eax
    call prof_backend_attach
.out:
    pop r12
    pop rbx
    ret

; kp_setup_vram (tail of kp_setup; rbx, r12 pushed): one ring per GPU in its own
; CPU-visible VRAM, so the CP's signal writes stay on the device.
kp_setup_vram:
    xor r12d,r12d
.g_lp:
    cmp r12d,[g_n_gpus]
    jge .attach
    mov edi,r12d
    mov rsi,PROF_RING * 64
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz kp_setup_gtt                     ; fall back (earlier rings are left allocated)
    lea rcx,[kp_sig_bases]
    mov [rcx + r12*8],rax
    mov rdi,rax
    mov rbx,rax
    mov ecx,(PROF_RING * 64) / 8
    xor eax,eax
    rep stosq
    mov rdi,rbx
    mov ecx,PROF_RING
.k_lp:
    mov qword [rdi + AMD_SIG_KIND],1
    add rdi,64
    dec ecx
    jnz .k_lp
    inc r12d
    jmp .g_lp
.attach:
    sfence
    lea rdi,[kp_backend]
    lea rax,[kp_sig_bases]
    mov [rdi + ProfBackend.sig_bases],rax
    mov rax,[kp_sig_bases]
    mov [rdi + ProfBackend.sig_base],rax
    mov eax,[g_n_gpus]
    mov [rdi + ProfBackend.n_queues],eax
    call prof_backend_attach
.out:
    pop r12
    pop rbx
    ret

; kp_clock(edi = gpu, rsi = u64 out[4]) -> eax 0 ok
; AMDKFD_IOC_GET_CLOCK_COUNTERS: {gpu_clock_counter, cpu_clock_counter (raw ns),
; system_clock_counter (boottime ns), system_clock_freq}.
kp_clock:
    push rbx
    mov rbx,rsi
    lea rdx,[kp_clk_args]
    xor eax,eax
    mov [rdx + 0],rax
    mov [rdx + 8],rax
    mov [rdx + 16],rax
    mov [rdx + 24],rax
    mov [rdx + 32],rax
    mov eax,edi
    shl eax,8
    lea rcx,[g_gpus]
    mov eax,[rcx + rax + GpuCtx.gpu_id]
    mov [rdx + 32],eax
    mov edi,[g_fd_kfd]
    mov esi,AMDKFD_IOC_GET_CLOCK_COUNTERS
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err
    lea rdx,[kp_clk_args]
    mov rax,[rdx + 0]
    mov [rbx + 0],rax
    mov rax,[rdx + 8]
    mov [rbx + 8],rax
    mov rax,[rdx + 16]
    mov [rbx + 16],rax
    mov rax,[rdx + 24]
    mov [rbx + 24],rax
    xor eax,eax
    pop rbx
    ret
.err:
    mov eax,-1
    pop rbx
    ret

; Portable profiler core (hardware independent)
%include "plasm_prof.asm"
