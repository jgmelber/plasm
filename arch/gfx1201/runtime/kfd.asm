; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/runtime/kfd.asm - Pure x86-64 NASM Zero-Libc /dev/kfd Direct PM4 Driver
;
; Zero ROCm, zero libhsa, zero libc, zero C code.
; Talks directly to /dev/kfd + /dev/dri/renderD<minor> via raw Linux syscalls
; for AMD RDNA4 (gfx1201 / Navi 48) Direct PM4 compute dispatch
; (KFD_QUEUE_TYPE_COMPUTE = 0).
;
; Exports (exact ABI preserved):
;   kfd_init() -> rax (0 on success, <0 negative stage code on error)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
;   kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;               edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
;               -> rax (0 queued, -1 nothing queued)
;   kfd_enqueue_pgm(rdi = program record (KFD_PGM_*, host memory), rsi .. r9d as kfd_enqueue) -> rax
;               the same from a record in host memory: the descriptor in GPU-visible memory is not read
;   kfd_kick() -> void
;   kfd_sync() -> rax (0 ok, -1 timeout, or the batch lost a dispatch)
;   kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;                edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout or not queued)
;   kfd_batch_reset() -> rax (0 ok, -1 the ring is not drained)
;   kfd_fini() -> void
;   kfd_print_str(rdi = zstr) -> void
;   kfd_print_hex64(rdi = val) -> void
;
; Exports for code that is written or replaced after kfd_init (hot-swap):
;   kfd_hdp_flush() -> void            make CPU writes to BAR-mapped VRAM visible to the GPU
;                                      (no-op when kfd_hdp_ptr is 0); preserves all registers
;   kfd_pgm_cache_reset() -> void      forget the cached COMPUTE_PGM_* / NUM_THREAD_X state
;   kfd_cache_flush() -> rax           system-scope ACQUIRE_MEM, fenced (0 ok, -1 as kfd_enqueue or kfd_sync)
;   kfd_cache_flush_next() -> rax (0)  the same acquire, owed to the next dispatch and not fenced
;   kfd_drain() -> rax (as kfd_sync)   kfd_sync, skipped when a completed fence covers all that was written
;   kfd_hdp_ptr (qword), kfd_large_bar (dword, 1 = all VRAM is CPU-visible)
;
; Ring space (ring_floor, kfd_ring_take), fences that are not sent, and the latch for a batch
; that lost a dispatch (batch_err): see docs/HOTSWAP.md, "Linux /dev/kfd".
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%ifndef KFD_RING_SIZE
%define KFD_RING_SIZE       0x80000             ; 512 KiB = 131,072 dwords
%endif
%define KFD_RING_DWORDS     (KFD_RING_SIZE / 4) ; 131,072 dwords
%define KFD_RING_MASK_DW    (KFD_RING_DWORDS - 1)
%define KFD_RING_CHUNK      64                  ; a packet group: at most this many dwords, never across the ring end
%define KFD_RING_RESERVE    (2 * KFD_RING_CHUNK) ; kept free behind every other group for the fence that reclaims
                                                ; the ring: its wrap padding and its own group
%define KFD_GROUP_MAX       (33 + 2 * 8)        ; the largest group: a dispatch that programs everything (flush 2,
                                                ; acquire 8, program 11, kernarg 4, threads 3, dispatch 5), with
                                                ; the profiler's two timestamp packets
%if KFD_GROUP_MAX > KFD_RING_CHUNK
%error "kfd.asm: a dispatch with the profiler's packets does not fit one packet group"
%endif
%if (KFD_RING_SIZE & (KFD_RING_SIZE - 1)) != 0 || KFD_RING_SIZE < 0x1000 || KFD_RING_SIZE > 0x100000
%error "kfd.asm: KFD_RING_SIZE must be a power of two from 4 KiB to 1 MiB"
%endif
%define KFD_CWSR_ALLOC_SZ   0x1d57000
%define KFD_CWSR_SIZE       0x1d47000
%define KFD_CTL_STACK_SZ    0x7000
%define KFD_HDP_VA_OFF      0x02200000          ; HDP flush page VA: free range below the user cursor

; KSYS is `syscall`. A -DKFD_SIM build (CPU-only tests, see arch/gfx1201/tests/hotswap) routes
; system calls and a few events to a device model instead, and checks the stack alignment at
; every exported entry point: nothing else differs.
%ifdef KFD_SIM
extern kfd_sim_syscall
%define KFD_SIM_EV_DOORBELL 0x51D00001
%define KFD_SIM_EV_HDP      0x51D00002
%define KFD_SIM_EV_MISALIGNED 0x51D00100        ; + id of the entry point
%macro KSYS 0
    call kfd_sim_syscall
%endmacro
%macro KFD_SIM_EVENT 1
    push rax
    mov eax,%1
    call kfd_sim_syscall
    pop rax
%endmacro
; KFD_ENTRY id - first thing in an exported routine: rsp + 8 is 16-byte aligned (SysV x86-64).
; Preserves every register.
%macro KFD_ENTRY 1
    push rax
    lea rax,[rsp+16]
    test al,15
    pop rax
    jz %%aligned
    push rcx
    push r11
    KFD_SIM_EVENT (KFD_SIM_EV_MISALIGNED + %1)
    pop r11
    pop rcx
%%aligned:
%endmacro
%else
%macro KSYS 0
    syscall
%endmacro
%macro KFD_SIM_EVENT 1
%endmacro
%macro KFD_ENTRY 1
%endmacro
%endif
%define KFD_ENTRY_INIT          1
%define KFD_ENTRY_ALLOC         2
%define KFD_ENTRY_DISPATCH      3
%define KFD_ENTRY_ENQUEUE       4
%define KFD_ENTRY_KICK          5
%define KFD_ENTRY_SYNC          6
%define KFD_ENTRY_PGM_RESET     7
%define KFD_ENTRY_CACHE_FLUSH   8
%define KFD_ENTRY_HDP_FLUSH     9
%define KFD_ENTRY_FINI          10
%define KFD_ENTRY_BATCH_RESET   11
%define KFD_ENTRY_DRAIN         12
%define KFD_ENTRY_FLUSH_NEXT    13
%define KFD_ENTRY_ENQUEUE_PGM   14

; DRM render node ioctls for kfd_fence_render_vm (drm/drm.h, drm/amdgpu_drm.h)
%define DRM_IOCTL_GEM_CLOSE         0x40086409  ; _IOW ('d', 0x09, struct drm_gem_close)
%define DRM_IOCTL_SYNCOBJ_CREATE    0xc00864bf  ; _IOWR('d', 0xbf, struct drm_syncobj_create)
%define DRM_IOCTL_SYNCOBJ_DESTROY   0xc00864c0  ; _IOWR('d', 0xc0, struct drm_syncobj_destroy)
%define DRM_IOCTL_SYNCOBJ_WAIT      0xc02864c3  ; _IOWR('d', 0xc3, struct drm_syncobj_wait)
%define DRM_IOCTL_AMDGPU_GEM_CREATE 0xc0206440  ; _IOWR('d', 0x40, union drm_amdgpu_gem_create)
%define DRM_IOCTL_AMDGPU_GEM_VA     0x40406448  ; _IOW ('d', 0x48, struct drm_amdgpu_gem_va)
%define AMDGPU_GEM_DOMAIN_GTT       0x2
%define AMDGPU_VA_OP_MAP            1
%define AMDGPU_VA_OP_UNMAP          2
%define AMDGPU_VM_PAGE_READABLE     0x2
%define EINTR                       4
%define EINVAL                      22
%define KFD_VM_FENCE_VA             0x0000001000000000  ; free until kfd_init maps the ring here
%define KFD_VM_FENCE_TIMEOUT_S      15                  ; as kfd_sync

; Optional per-dispatch GPU timestamp profiler (PLASM_KPROF_OUT=<file>).
; After every dispatch a RELEASE_MEM(BOTTOM_OF_PIPE_TS, data_sel=timestamp) is
; appended; kfd_sync appends one record batch to the file:
;   header {u32 'KPRO', u32 n, u64 host_ns_enter, u64 host_ns_done, u64 ts_start}
;   n x    {u64 kernel_desc_va, u32 grid_x, u32 block_x, u64 ts_end}
; The timestamp packet waits for all prior work, so it serialises barrier=0
; dispatches; leave it unset for performance runs.
%define KPROF_MAX           8192
%define KPROF_REC           24
%define PM4_RELEASE_MEM_TS_DW1 0x00000528   ; BOTTOM_OF_PIPE_TS, EOP index, no GCR
%define PM4_RELEASE_MEM_TS_DW2 0x60000000   ; data_sel = 64-bit GPU clock

section .rodata
p_kfd:              db '/dev/kfd',0
p_environ:          db '/proc/self/environ',0
p_kfd_nodes_pfx:    db '/sys/class/kfd/kfd/topology/nodes/',0
p_suf_props:        db '/properties',0
p_suf_gpu_id:       db '/gpu_id',0
p_render_pfx:       db '/dev/dri/renderD',0
k_env_kfd_node:     db 'PLASM_KFD_NODE=',0
k_env_render_node:  db 'PLASM_RENDER_NODE=',0
k_env_kprof:        db 'PLASM_KPROF_OUT=',0
k_prop_gfx_ver:     db 'gfx_target_version ',0
k_prop_drm_minor:   db 'drm_render_minor ',0
p_suf_membank:      db '/mem_banks/0/properties',0
k_prop_heap_type:   db 'heap_type ',0

section .bss
align 16
fd_kfd:         resd 1
fd_drm:         resd 1
gpu_id:         resd 1
queue_id:       resd 1
gpuvm_base:     resq 1
va_cursor:      resq 1
va_ring:        resq 1
va_eop:         resq 1
va_ptrs:        resq 1
va_sig:         resq 1
va_cwsr:        resq 1
doorbell_ptr:   resq 1
wptr_val:       resq 1          ; monotonic 64-bit dword write pointer
ring_floor:     resq 1          ; monotonic: a completed fence proved every dword below it read
fence_wptr:     resq 1          ; wptr_val right behind the last fence packet written
fence_seq:      resq 1          ; monotonic 64-bit RELEASE_MEM fence counter (last fence written)
last_desc_va:   resq 1          ; SH reg cache: last kernel descriptor VA (kfd_enqueue_pgm: code VA | 1)
last_lds_bytes: resd 1          ; SH reg cache: last dynamic LDS bytes
last_block_x:   resd 1          ; SH reg cache: last COMPUTE_NUM_THREAD_X
queued_disps:   resd 1          ; dispatches queued since last kfd_sync
kfd_large_bar:  resd 1          ; 1 = heap_type FB_PUBLIC: all VRAM is CPU-visible
ring_stalled:   resd 1          ; 1 = the last fence timed out: a full ring fails at once, without waiting again
batch_err:      resd 1          ; 1 = a group was refused by a full ring: the batch lost it (kfd_batch_reset)
flush_next:     resd 1          ; 1 = a system-scope acquire is owed to the next dispatch (kfd_cache_flush_next)
                resd 1          ; (the block stays a multiple of 16 bytes)
kprof_ts:       resq 1          ; GTT VA of u64 timestamps [KPROF_MAX + 1] (0 = profiler off)
kprof_fd:       resd 1
kprof_n:        resd 1          ; records in the current batch
kprof_hdr:      resq 4
kprof_rec:      resb KPROF_MAX * KPROF_REC

h_ring:         resq 1
h_eop:          resq 1
h_ptrs:         resq 1
h_sig:          resq 1
h_cwsr:         resq 1

align 16
sysfs_buf:      resb 64
ioc_buf:        resb 128
hex_buf:        resb 32
path_buf:       resb 128
render_path_buf:resb 128
props_buf:      resb 4096
env_buf:        resb 8192
kfd_hdp_ptr:    resq 1          ; HDP_MEM_FLUSH_CNTL mapping (0 = none)

section .text
global kfd_init
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_enqueue_pgm
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_print_str
global kfd_print_hex64
global kfd_hdp_flush
global kfd_pgm_cache_reset
global kfd_cache_flush
global kfd_cache_flush_next
global kfd_drain
global kfd_batch_reset
global kfd_hdp_ptr
global kfd_large_bar

; ----------------------------------------------------------------------------
; Minimal zero-libc print helpers
; ----------------------------------------------------------------------------
kfd_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,1
    mov eax,SYS_write
    KSYS
    pop rdi
    ret

kfd_print_hex64:
    lea rsi,[hex_buf]
    mov ecx,16
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex_buf]
    jmp kfd_print_str

; parse_u32(rdi = ascii) -> eax
parse_u32:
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

; kfd_read_file(rdi = path, rsi = dst, edx = max_len) -> rax (bytes read, <0 on open err)
kfd_read_file:
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; dst
    mov r14d,edx                ; max_len
    mov rsi,rdi                 ; path
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    KSYS
    test rax,rax
    js .err
    mov r12,rax                 ; fd
    xor r15d,r15d               ; total
.rd_lp:
    mov edx,r14d
    sub edx,r15d
    jle .rd_done
    mov rdi,r12
    lea rsi,[r13 + r15]
    mov eax,SYS_read
    KSYS
    test rax,rax
    jle .rd_done
    add r15,rax
    jmp .rd_lp
.rd_done:
    mov byte [r13 + r15],0
    mov rdi,r12
    mov eax,SYS_close
    KSYS
    mov rax,r15
    jmp .out
.err:
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; kfd_copy_str(rdi = dst, rsi = src) -> rax (ptr to NUL terminator in dst)
kfd_copy_str:
.lp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .done
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov rax,rdi
    ret

; kfd_fmt_u32(rdi = dst, esi = val) -> rax (ptr to NUL terminator in dst)
kfd_fmt_u32:
    mov eax,esi
    xor ecx,ecx
    mov r8d,10
.dig:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .dig
.out:
    pop rdx
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .out
    mov byte [rdi],0
    mov rax,rdi
    ret

; kfd_find_env(rdi = buf, rsi = buf_len, rdx = key_with_eq) -> rax (ptr to val or 0)
kfd_find_env:
    lea r8,[rdi + rsi]
.entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    mov r9,rdi
    mov r10,rdx
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp r9,r8
    jae .not_found
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp r9,r8
    jae .not_found
    cmp byte [r9],0
    je .not_found
    mov rax,r9
    ret
.next_entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    inc rdi
    jmp .next_entry
.skip_nul:
    inc rdi
    jmp .entry
.not_found:
    xor eax,eax
    ret

; kfd_parse_prop_u32(rdi = props_buf, rsi = key_with_space) -> rax (u32 value or -1)
kfd_parse_prop_u32:
.line:
    cmp byte [rdi],0
    je .not_found
    mov r9,rdi
    mov r10,rsi
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp [r9],al
    jne .next_line
    inc r9
    inc r10
    jmp .cmp
.matched:
    mov rdi,r9
    call parse_u32
    mov eax,eax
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
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)
; Returns rax = 0 on success, <0 on error
; ----------------------------------------------------------------------------
kfd_alloc_at:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; va
    mov r13,rsi                 ; size
    mov r14d,edx                ; flags
    mov r15,rcx                 ; &handle
    mov ebx,r8d                 ; do_mmap_cpu

    ; Zero ioc_buf
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov eax,[gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    KSYS
    test rax,rax
    js .err

    lea rdx,[ioc_buf]
    mov rax,[rdx+16]            ; handle
    mov [r15],rax
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rdi,r12                 ; addr = va
    mov rsi,r13                 ; length = size
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[fd_drm]
    mov eax,SYS_mmap
    KSYS
    cmp rax,r12
    jne .mmap_err

.map_gpu:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax             ; handle
    lea rax,[gpu_id]
    mov [rdx+8],rax             ; device_ids_array_ptr
    mov dword [rdx+16],1        ; n_devices
    mov dword [rdx+20],0        ; n_success

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    KSYS
    test rax,rax
    js .err

    xor eax,eax
    jmp .done
.mmap_err:
    mov rax,-12
.err:
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; kfd_drm_ioctl(esi = request, rdx = arg) -> rax (>= 0 on success, <0 negative errno)
; ioctl on fd_drm, restarted when a signal interrupts it.
kfd_drm_ioctl:
    mov edi,[fd_drm]
.again:
    mov eax,SYS_ioctl
    KSYS                        ; rdi, rsi, rdx survive
    cmp rax,-EINTR
    je .again
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_fence_render_vm() -> rax (0 on success, <0 negative errno)
; Waits for the page-table clears that opening fd_drm queued on SDMA. Call it
; between that open and AMDKFD_IOC_ACQUIRE_VM.
;
; With all VRAM CPU-visible (large BAR), ACQUIRE_VM switches the VM to CPU
; page-table updates. amdgpu from Linux 6.16 until the 7.4 fix ("wait for
; pending page table updates before switching a VM to CPU updates") does not
; wait for those clears first: they are DMA_RESV_USAGE_BOOKKEEP fences and the
; switch syncs up to READ. A clear that runs late wipes the entries KFD has
; written by then: the ring and wptr/rptr pages are unmapped, the CP faults on
; its first fetch and the first kfd_sync times out.
;
; Map and unmap one scratch page while the VM still updates through SDMA, and
; wait each time for the update fence DRM_IOCTL_AMDGPU_GEM_VA puts into a
; syncobj. VM updates run in submission order, so the clears are done once the
; map is, and the unmap leaves nothing queued behind it. No fence in the
; syncobj (the wait fails at once with EINVAL) means nothing to wait for:
; before 6.16 GEM_VA returns none and ACQUIRE_VM itself still waits, and a VM
; that is already updated from the CPU queued no clear.
; ----------------------------------------------------------------------------
kfd_fence_render_vm:
    push rbx
    push r12
    sub rsp,24                  ; [rsp+0] = ts_now (16B)

    ; ioc_buf: +0  drm_amdgpu_gem_va, first the drm_amdgpu_gem_create whose out.handle
    ;              lands in gem_va.handle, last the drm_gem_close of that handle
    ;          +48 gem_va.vm_timeline_syncobj_out / num_syncobj_handles = drm_syncobj_create
    ;              and drm_syncobj_destroy {handle, 0}
    ;          +64 drm_syncobj_wait
    lea rbx,[ioc_buf]
    mov rdi,rbx
    xor eax,eax
    mov ecx,16
    rep stosq

    ; One absolute CLOCK_MONOTONIC deadline for both waits
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp]               ; &ts_now
    mov eax,SYS_clock_gettime
    KSYS
    mov r12,rax
    test rax,rax
    js .out
    mov rax,[rsp]               ; ts_now.tv_sec
    add rax,KFD_VM_FENCE_TIMEOUT_S
    imul rax,rax,1000000000
    add rax,[rsp+8]             ; + ts_now.tv_nsec
    mov [rbx+72],rax            ; syncobj_wait.timeout_nsec

    mov esi,DRM_IOCTL_SYNCOBJ_CREATE
    lea rdx,[rbx+48]
    call kfd_drm_ioctl
    mov r12,rax
    test rax,rax
    js .out

    mov qword [rbx+0],4096      ; gem_create.in.bo_size
    mov qword [rbx+8],4096      ; gem_create.in.alignment
    mov qword [rbx+16],AMDGPU_GEM_DOMAIN_GTT
    mov esi,DRM_IOCTL_AMDGPU_GEM_CREATE
    mov rdx,rbx
    call kfd_drm_ioctl
    mov r12,rax
    test rax,rax
    js .destroy_syncobj

    mov dword [rbx+8],AMDGPU_VA_OP_MAP          ; gem_va.operation
    mov dword [rbx+12],AMDGPU_VM_PAGE_READABLE  ; gem_va.flags
    mov rax,KFD_VM_FENCE_VA
    mov [rbx+16],rax            ; gem_va.va_address
    mov qword [rbx+24],0        ; gem_va.offset_in_bo
    mov qword [rbx+32],4096     ; gem_va.map_size (vm_timeline_point stays 0)
    lea rax,[rbx+48]
    mov [rbx+64],rax            ; syncobj_wait.handles
    mov dword [rbx+80],1        ; syncobj_wait.count_handles (flags stay 0)
.update:
    mov esi,DRM_IOCTL_AMDGPU_GEM_VA
    mov rdx,rbx
    call kfd_drm_ioctl
    mov r12,rax
    test rax,rax
    js .close_bo
    mov esi,DRM_IOCTL_SYNCOBJ_WAIT
    lea rdx,[rbx+64]
    call kfd_drm_ioctl
    mov r12,rax
    cmp rax,-EINVAL             ; no fence in the syncobj: nothing to wait for
    je .updated
    test rax,rax
    js .close_bo
.updated:
    xor r12d,r12d
    inc dword [rbx+8]           ; AMDGPU_VA_OP_MAP -> AMDGPU_VA_OP_UNMAP
    cmp dword [rbx+8],AMDGPU_VA_OP_UNMAP
    jbe .update

    ; Release both handles on every path; the first error wins
.close_bo:
    mov esi,DRM_IOCTL_GEM_CLOSE
    mov rdx,rbx
    call kfd_drm_ioctl
    test r12,r12
    cmovns r12,rax
.destroy_syncobj:
    mov esi,DRM_IOCTL_SYNCOBJ_DESTROY
    lea rdx,[rbx+48]
    call kfd_drm_ioctl
    test r12,r12
    cmovns r12,rax
.out:
    mov rax,r12
    add rsp,24
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, negative stage code on failure)
; ----------------------------------------------------------------------------
kfd_init:
    KFD_ENTRY KFD_ENTRY_INIT
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    ; Stack locals:
    ;   [rsp+0]  qword env_len
    ;   [rsp+8]  dword node_end
    ;   [rsp+12] dword found_gpu_id
    ;   [rsp+16] dword found_minor
    ;   [rsp+20] dword fallback_gpu_id
    ;   [rsp+24] dword fallback_minor
    ;   [rsp+28] dword found_node
    ;   [rsp+32] dword fallback_node

    ; 1. Read /proc/self/environ for optional PLASM_KFD_NODE / PLASM_RENDER_NODE
    lea rdi,[p_environ]
    lea rsi,[env_buf]
    mov edx,8191
    call kfd_read_file
    test rax,rax
    jns .env_ok
    xor eax,eax
.env_ok:
    mov [rsp+0],rax
    mov dword [rsp+12],0
    mov dword [rsp+16],0
    mov dword [rsp+20],0
    mov dword [rsp+24],0

    ; Check PLASM_KFD_NODE=<N> override
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kfd_node]
    call kfd_find_env
    test rax,rax
    jz .scan_all
    mov rdi,rax
    call parse_u32
    mov r12d,eax                ; node_cur = N
    mov [rsp+8],eax             ; node_end = N
    jmp .node_lp
.scan_all:
    xor r12d,r12d               ; node_cur = 0
    mov dword [rsp+8],15        ; node_end = 15

    ; Dynamic KFD topology scan: prefer gfx_target_version == 120001 (gfx1201)
.node_lp:
    cmp r12d,[rsp+8]
    ja .node_done

    ; Read /sys/class/kfd/kfd/topology/nodes/<N>/gpu_id
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_gpu_id]
    call kfd_copy_str

    lea rdi,[path_buf]
    lea rsi,[sysfs_buf]
    mov edx,63
    call kfd_read_file
    test rax,rax
    jle .node_next
    lea rdi,[sysfs_buf]
    call parse_u32
    test eax,eax
    jz .node_next
    mov r13d,eax                ; cur_gpu_id

    ; Read /sys/class/kfd/kfd/topology/nodes/<N>/properties
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_props]
    call kfd_copy_str

    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .node_next

    lea rdi,[props_buf]
    lea rsi,[k_prop_drm_minor]
    call kfd_parse_prop_u32
    cmp rax,128
    jl .node_next
    mov r14d,eax                ; cur_minor

    lea rdi,[props_buf]
    lea rsi,[k_prop_gfx_ver]
    call kfd_parse_prop_u32
    cmp rax,120001
    jne .save_fallback
    mov [rsp+12],r13d           ; found_gpu_id
    mov [rsp+16],r14d           ; found_minor
    mov [rsp+28],r12d           ; found_node
    jmp .node_done
.save_fallback:
    cmp dword [rsp+20],0
    jne .node_next
    mov [rsp+20],r13d           ; fallback_gpu_id
    mov [rsp+24],r14d           ; fallback_minor
    mov [rsp+32],r12d           ; fallback_node
.node_next:
    inc r12d
    jmp .node_lp

.node_done:
    mov eax,[rsp+12]
    mov r14d,[rsp+16]
    mov r15d,[rsp+28]
    test eax,eax
    jnz .have_node
    mov eax,[rsp+20]
    mov r14d,[rsp+24]
    mov r15d,[rsp+32]
    test eax,eax
    jz .e1
.have_node:
    mov [gpu_id],eax
    mov edi,r15d
    call kfd_probe_bar          ; kfd_large_bar: is all VRAM CPU-visible on this node?

    ; 2. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    KSYS
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 3. Open /dev/dri/renderD<minor> (or PLASM_RENDER_NODE override)
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_render_node]
    call kfd_find_env
    test rax,rax
    jnz .use_env_render
    lea rdi,[render_path_buf]
    lea rsi,[p_render_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r14d
    call kfd_fmt_u32
    lea rax,[render_path_buf]
.use_env_render:
    mov edi,AT_FDCWD
    mov rsi,rax
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    KSYS
    test rax,rax
    js .e3
    mov [fd_drm],eax

    ; 3b. Let the page-table clears queued by that open finish before ACQUIRE_VM
    call kfd_fence_render_vm
    test rax,rax
    js .e5

    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[fd_drm]
    mov [rdx+0],eax
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    KSYS
    test rax,rax
    js .e4

    ; 5. Assign fixed internal VAs inside GPUVM aperture
    mov rax,0x0000001000000000
    mov [gpuvm_base],rax
    mov [va_ring],rax           ; +0x00000000 : 64 KiB AQL ring
    add rax,0x00100000
    mov [va_eop],rax            ; +0x00100000 : 4 KiB EOP in VRAM
    add rax,0x00100000
    mov [va_ptrs],rax           ; +0x00200000 : 4 KiB dedicated wptr/rptr BO
    add rax,0x00100000
    mov [va_sig],rax            ; +0x00300000 : 4 KiB completion signal BO
    add rax,0x00100000
    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer (~30 MiB)
    add rax,0x02000000
    mov [va_cursor],rax         ; +0x02400000 : user bump allocator base

    ; 6. Allocate PM4 ring (512 KiB, executable coherent GTT)
    mov rdi,[va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ring]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e6

    ; 7. Allocate 4 KiB EOP buffer in VRAM
    mov rdi,[va_eop]
    mov rsi,4096
    mov edx,KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE
    lea rcx,[h_eop]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e7

    ; 8. Allocate dedicated 4 KiB wptr/rptr page
    mov rdi,[va_ptrs]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ptrs]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 8b. Allocate 4 KiB completion signal page
    mov rdi,[va_sig]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_sig]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 9. Allocate CWSR buffer
    mov rdi,[va_cwsr]
    mov rsi,KFD_CWSR_ALLOC_SZ
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e9

    ; Zero ring, ptrs, and completion fence page; reset PM4 queue state
    mov rdi,[va_ring]
    xor eax,eax
    mov ecx,KFD_RING_SIZE / 8
    rep stosq
    mov rdi,[va_ptrs]
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[va_sig]
    mov ecx,4096 / 8
    rep stosq
    mov qword [wptr_val],0
    mov qword [ring_floor],0
    mov qword [fence_wptr],0
    mov qword [fence_seq],0
    mov dword [ring_stalled],0
    mov dword [batch_err],0
    mov dword [flush_next],0
    mov qword [last_desc_va],0
    mov dword [last_lds_bytes],0xFFFFFFFF
    mov dword [last_block_x],0
    mov dword [queued_disps],0

    ; 10. Create Direct PM4 compute queue (KFD_QUEUE_TYPE_COMPUTE = 0)
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov rax,[va_ring]
    mov [rdx+0],rax             ; ring_base_address
    mov rax,[va_ptrs]
    mov [rdx+8],rax             ; write_pointer_address
    add rax,0x40
    mov [rdx+16],rax            ; read_pointer_address
    mov dword [rdx+32],KFD_RING_SIZE
    mov eax,[gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE
    mov dword [rdx+44],100
    mov dword [rdx+48],7
    mov rax,[va_eop]
    mov [rdx+56],rax
    mov qword [rdx+64],4096
    mov rax,[va_cwsr]
    mov [rdx+72],rax
    mov dword [rdx+80],KFD_CWSR_SIZE
    mov dword [rdx+84],KFD_CTL_STACK_SZ

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    KSYS
    test rax,rax
    js .e10

    mov eax,[ioc_buf+52]
    mov [queue_id],eax

    ; 11. Map BAR2 hardware doorbell page
    mov r12,[ioc_buf+24]
    mov r9,r12
    and r9,-4096
    and r12,4095

    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    KSYS
    test rax,rax
    js .e11
    add rax,r12
    mov [doorbell_ptr],rax

    ; 11b. HDP flush page (optional; kfd_hdp_ptr stays 0 when the kernel does not offer it)
    call kfd_map_hdp

    ; 12. Emit invariant GFX12 SH compute registers ONCE at init
    ;     (SH_COMPUTE_PGM_RSRC3=0x10, TMPRING_SIZE=0, RESTART_X/Y/Z=0,
    ;      RESOURCE_LIMITS=0, START_X/Y/Z=0, NUM_THREAD_Y/Z=1,1, PARTIAL=0)
    mov rbx,[va_ring]
    mov dword [rbx+ 0*4], 0xC0017602
    mov dword [rbx+ 1*4], SH_COMPUTE_PGM_RSRC3
    mov dword [rbx+ 2*4], 0x00000010

    mov dword [rbx+ 3*4], 0xC0017602
    mov dword [rbx+ 4*4], SH_COMPUTE_TMPRING_SIZE
    mov dword [rbx+ 5*4], 0

    mov dword [rbx+ 6*4], 0xC0037602
    mov dword [rbx+ 7*4], SH_COMPUTE_RESTART_X
    mov dword [rbx+ 8*4], 0
    mov dword [rbx+ 9*4], 0
    mov dword [rbx+10*4], 0

    mov dword [rbx+11*4], 0xC0017602
    mov dword [rbx+12*4], SH_COMPUTE_RESOURCE_LIMITS
    mov dword [rbx+13*4], 0

    mov dword [rbx+14*4], 0xC0087602
    mov dword [rbx+15*4], SH_COMPUTE_START_X
    mov dword [rbx+16*4], 0
    mov dword [rbx+17*4], 0
    mov dword [rbx+18*4], 0
    mov dword [rbx+19*4], 0
    mov dword [rbx+20*4], 1
    mov dword [rbx+21*4], 1
    mov dword [rbx+22*4], 0
    mov dword [rbx+23*4], 0

    mov dword [rbx+24*4], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx+25*4], 0
    mov dword [rbx+26*4], 0xFFFFFFFF
    mov dword [rbx+27*4], 0x00FFFFFF
    mov dword [rbx+28*4], 0
    mov dword [rbx+29*4], 0
    mov dword [rbx+30*4], 10
    mov dword [rbx+31*4], PM4_GCR_SYS_GFX12

    mov qword [wptr_val], 32
    sfence

    ; Optional dispatch profiler
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kprof]
    call kfd_find_env
    test rax,rax
    jz .kprof_off
    mov edi,AT_FDCWD
    mov rsi,rax
    mov edx,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0644o
    mov eax,SYS_openat
    KSYS
    test eax,eax
    js .kprof_off
    mov [kprof_fd],eax
    mov rdi,(KPROF_MAX + 1) * 8
    mov rsi,KFD_ALLOC_GTT_COHERENT
    sub rsp,8                   ; kfd_alloc is an entry point: 16-byte aligned stack at the call
    call kfd_alloc
    add rsp,8
    mov [kprof_ts],rax
    test rax,rax
    jnz .kprof_off
    ; No timestamp buffer: the profiler stays off, so close its output file
    mov edi,[kprof_fd]
    mov eax,SYS_close
    KSYS
.kprof_off:
    xor eax,eax
    jmp .ret

.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e3:  mov rax,-3
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e5:  mov rax,-5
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
      jmp .ret
.e12: mov rax,-12
.ret:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
; ----------------------------------------------------------------------------
kfd_alloc:
    KFD_ENTRY KFD_ENTRY_ALLOC
    push rbx
    push r12
    push r13
    sub rsp,16                  ; [rsp+0] = handle out

    ; Page-align size up to 4096 bytes
    add rdi,4095
    and rdi,-4096
    mov r12,rdi                 ; aligned size
    mov r13d,esi                ; flags

    ; Bump VA cursor (64 KiB aligned)
    mov rbx,[va_cursor]
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [va_cursor],rax

    ; do_mmap_cpu = 1 if (flags & KFD_MEM_PUBLIC)
    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx                 ; va
    mov rsi,r12                 ; size
    mov edx,r13d                ; flags
    lea rcx,[rsp]               ; &handle
    call kfd_alloc_at
    test rax,rax
    js .fail

    mov rax,rbx                 ; return va
    mov rdx,[rsp]               ; return handle
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;              edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
; Blocking single-kernel dispatch with full SYS cache acquire + RELEASE_MEM.
; -1 without a wait when the dispatch was not queued: the ring is full and the GPU does not
; consume it, or the batch lost a dispatch before (see docs/HOTSWAP.md, "Lost dispatches").
; ----------------------------------------------------------------------------
kfd_dispatch:
    KFD_ENTRY KFD_ENTRY_DISPATCH
    sub rsp,8
    mov r9d,2
    call kfd_enqueue
    add rsp,8
    test rax,rax
    js .not_queued
    jmp kfd_sync
.not_queued:
    ret

; ----------------------------------------------------------------------------
; kfd_ring_take(edx = dwords to keep free behind this group) -> rax
;   rax = 0:  rbx -> where the group goes, r10 = producer position there (the caller
;             adds the dwords it wrote and stores wptr_val)
;   rax = -1: no room; nothing was written
; One packet group is at most KFD_RING_CHUNK dwords and never straddles the ring end:
; when fewer than that remain, the tail is filled with one-dword NOPs first. The
; group, its padding and the reserve are counted against ring_floor (see the head
; of this file), with one dword to spare, so no dword the command processor has
; not read is overwritten.
; Preserves rdi, rsi, rcx, r8, r9, rbp, r12..r15. Clobbers rdx, r11.
; ----------------------------------------------------------------------------
kfd_ring_take:
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW            ; position in the ring
    xor r11d,r11d                       ; dwords of padding to the ring end
    cmp eax,(KFD_RING_DWORDS - KFD_RING_CHUNK)
    jbe .sized
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax
.sized:
    mov edx,edx
    lea rdx,[rdx + r11 + KFD_RING_CHUNK]
    add rdx,r10
    sub rdx,[ring_floor]                ; dwords in use once the group is written, plus the reserve
    cmp rdx,KFD_RING_DWORDS - 1
    ja .full
    mov rbx,[va_ring]
    test r11d,r11d
    jz .place
    lea rdx,[rbx + rax*4]
    add r10,r11
.pad:
    mov dword [rdx],PM4_NOP_1DW
    add rdx,4
    dec r11d
    jnz .pad
    xor eax,eax                         ; the group starts at the first dword of the ring
.place:
    lea rbx,[rbx + rax*4]
    xor eax,eax
    ret
.full:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; kfd_ring_reclaim() -> rax (0 the ring has room again, -1 the GPU does not consume it)
; Bounded backpressure for a full ring: a fence behind everything queued, and a wait
; for it (kfd_sync: 15 s at most). After a timeout the ring counts as stalled: later
; calls only look whether that fence has arrived meanwhile and otherwise fail at once.
; -1 means the group of the caller is refused: the batch has lost it, and batch_err is
; set for kfd_enqueue, kfd_cache_flush and kfd_sync to see until kfd_batch_reset.
; Preserves rdi, rsi, rcx, r8, r9 (the arguments of kfd_enqueue) and rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_ring_reclaim:
    push rdi
    push rsi
    push rcx
    push r8
    push r9
    cmp dword [ring_stalled],0
    je .fence
    mov rax,[va_sig]
    mov rax,[rax]
    cmp rax,[fence_seq]
    jb .lost                            ; still not there
    ; The late fence proves only what is in front of it: queued_disps and the SH register cache
    ; stay, so the next dispatch keeps its barrier (see docs/HOTSWAP.md, "Ring space").
    mov rax,[fence_wptr]
    mov [ring_floor],rax
    mov dword [ring_stalled],0
    xor eax,eax
    jmp .out
.fence:
    call kfd_sync
    test rax,rax
    jz .out
.lost:
    mov dword [batch_err],1             ; the group is not queued: its batch cannot succeed any more
    mov rax,-1
.out:
    pop r9
    pop r8
    pop rcx
    pop rsi
    pop rdi
    ret

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;             edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
;             -> rax (0 queued, -1 nothing queued)
; Direct PM4 compute dispatch into the ring with SH register caching.
;   barrier_flag:
;     0 = NOBAR (zero flush/acquire)
;     1 = BAR   (CS_PARTIAL_FLUSH + ACQUIRE_MEM PM4_GCR_BAR_GFX12: vector and scalar data caches)
;     2 = SYS   (CS_PARTIAL_FLUSH + ACQUIRE_MEM PM4_GCR_SYS_GFX12: L2, metadata, L1, vector,
;                scalar and instruction caches; the first dispatch of a batch gets the same acquire)
;   Whatever the flag, a dispatch gets the SYS class when kfd_cache_flush_next asked for it.
; -1: the ring is full and a fence behind everything queued did not come back within
; kfd_sync's timeout. Nothing was written, and the batch stays failed until kfd_batch_reset
; (see docs/HOTSWAP.md, "Lost dispatches").
; Preserves rbx, rbp, r12..r15.
;
; kfd_enqueue_pgm(rdi = program record, rsi .. r9d as above) -> rax
; The same dispatch, with the same packets, from a KFD_PGM_* record (kfd_consts.inc) in
; place of the kernel descriptor, which is not read. The record is the caller's and is
; only read during the call. What it is for: see docs/HOTSWAP.md, "Linux /dev/kfd".
; ----------------------------------------------------------------------------
; KFD_EMIT_PGM base, lds, rsrc1, rsrc2, rsrc3: COMPUTE_PGM_LO/HI from rax (code address >> 8), then
; RSRC1, RSRC2 with the LDS size of this launch (max(r8d, static), 512-byte units) and RSRC3, from
; the dwords at `base` + the given offsets. rbx/rbp = ring cursor. Clobbers rax, r11.
%macro KFD_EMIT_PGM 5
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_LO
    mov dword [rbx + rbp*4 +  8], eax
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    mov eax,[%1 + %2]           ; static LDS bytes
    cmp r8d,eax
    cmova eax,r8d
    add eax,511
    shr eax,9
    and eax,0x1FF
    shl eax,15
    mov r11d,[%1 + %4]          ; compute_pgm_rsrc2
    and r11d,~(0x1FF << 15)
    or r11d,eax
    mov eax,[%1 + %3]           ; compute_pgm_rsrc1
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC1
    mov dword [rbx + rbp*4 +  8], eax
    mov dword [rbx + rbp*4 + 12], r11d
    add ebp,4

    ; COMPUTE_PGM_RSRC3 belongs to the kernel as much as RSRC1/2 (0x10 in every blob built with
    ; RDNA4_KERNEL_DESC)
    mov eax,[%1 + %5]           ; compute_pgm_rsrc3
    mov dword [rbx + rbp*4 +  0], 0xC0017602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC3
    mov dword [rbx + rbp*4 +  8], eax
    add ebp,3
%endmacro

kfd_enqueue_pgm:
    KFD_ENTRY KFD_ENTRY_ENQUEUE_PGM
    cmp dword [batch_err],0
    jne kfd_refused
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8                   ; (calls below are made with a 16-byte aligned stack)
    mov r13,rdi                 ; program record
    mov rdi,[rdi+KFD_PGM_CODE_VA]
    or rdi,1                    ; its key in the SH-register cache: no descriptor address is odd
    jmp kfd_enqueue.keyed

kfd_enqueue:
    KFD_ENTRY KFD_ENTRY_ENQUEUE
    cmp dword [batch_err],0
    jne kfd_refused             ; nothing is queued behind a dispatch that was refused
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    xor r13d,r13d               ; no record: the program state is read from the descriptor at rdi
.keyed:
    mov r12d,edx                ; save grid_x

    ; Room for one packet group (at most 33 dwords here, 49 with the profiler's two timestamp
    ; packets), wrap padding included
.take:
    mov edx,KFD_RING_RESERVE
    call kfd_ring_take
    test rax,rax
    jz .ring_ok
    call kfd_ring_reclaim       ; fence + bounded wait; frees the whole ring
    test rax,rax
    jz .take
    jmp .out                    ; rax = -1
.ring_ok:
    xor ebp,ebp                 ; ebp = dwords emitted

    ; Profiler: batch start timestamp
    cmp qword [kprof_ts],0
    je .kp_nostart
    cmp dword [queued_disps],0
    jne .kp_nostart
    mov dword [kprof_n],0
    mov r11,[kprof_ts]
    call kfd_emit_ts
.kp_nostart:

    ; Barrier / Acquire logic
    cmp dword [queued_disps],0
    je .emit_sys_acq
    cmp dword [flush_next],0
    jne .emit_sys_bar_acq       ; code changed since the last system acquire: this dispatch waits for one
    cmp r9d,2
    je .emit_sys_bar_acq
    test r9d,r9d
    jz .no_bar

    ; barrier_flag == 1: CS_PARTIAL_FLUSH + ACQUIRE_MEM(BAR)
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
    mov eax,PM4_GCR_BAR_GFX12
    jmp .emit_acq_common

.emit_sys_bar_acq:
    ; barrier_flag == 2 mid-batch: CS_PARTIAL_FLUSH + ACQUIRE_MEM(SYS)
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
.emit_sys_acq:
    mov eax,PM4_GCR_SYS_GFX12
    mov dword [flush_next],0    ; the acquire kfd_cache_flush_next ordered is this one
.emit_acq_common:
    mov dword [rbx + rbp*4 +  0], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx + rbp*4 +  4], 0
    mov dword [rbx + rbp*4 +  8], 0xFFFFFFFF
    mov dword [rbx + rbp*4 + 12], 0x00FFFFFF
    mov dword [rbx + rbp*4 + 16], 0
    mov dword [rbx + rbp*4 + 20], 0
    mov dword [rbx + rbp*4 + 24], 10
    mov dword [rbx + rbp*4 + 28], eax
    add ebp,8

.no_bar:
    ; SH register cache: COMPUTE_PGM_LO/HI + RSRC1/2
    cmp rdi,[last_desc_va]
    jne .emit_pgm
    cmp r8d,[last_lds_bytes]
    je .same_pgm
.emit_pgm:
    mov [last_desc_va],rdi
    mov [last_lds_bytes],r8d
    test r13,r13
    jnz .pgm_record

    ; from the kernel descriptor at rdi: code_va = rdi + [rdi + 0x10] (kernel_code_entry_byte_offset),
    ; group_segment_fixed_size at +0x00, compute_pgm_rsrc3 / rsrc1 / rsrc2 at +0x2C / +0x30 / +0x34
    mov rax,[rdi + 0x10]
    add rax,rdi
    shr rax,8
    KFD_EMIT_PGM rdi, 0x00, 0x30, 0x34, 0x2C
    jmp .same_pgm
.pgm_record:
    ; the same values from the caller's record in host memory
    mov rax,[r13 + KFD_PGM_CODE_VA]
    shr rax,8
    KFD_EMIT_PGM r13, KFD_PGM_LDS, KFD_PGM_RSRC1, KFD_PGM_RSRC2, KFD_PGM_RSRC3

.same_pgm:
    ; COMPUTE_USER_DATA_0/1 = kernarg_va (rsi)
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_USER_DATA_0
    mov dword [rbx + rbp*4 +  8], esi
    mov rax,rsi
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    ; SH register cache: COMPUTE_NUM_THREAD_X = block_x (ecx)
    cmp ecx,[last_block_x]
    je .same_bx
    mov [last_block_x],ecx
    mov dword [rbx + rbp*4 + 0], 0xC0017602
    mov dword [rbx + rbp*4 + 4], SH_COMPUTE_NUM_THREAD_X
    mov dword [rbx + rbp*4 + 8], ecx
    add ebp,3

.same_bx:
    ; DISPATCH_DIRECT(num_wg = grid_x / block_x, 1, 1, Wave32)
    mov eax,r12d
    xor edx,edx
    div ecx                     ; eax = num_wg
    mov dword [rbx + rbp*4 +  0], PM4_DISPATCH_DIRECT_SC
    mov dword [rbx + rbp*4 +  4], eax
    mov dword [rbx + rbp*4 +  8], 1
    mov dword [rbx + rbp*4 + 12], 1
    mov dword [rbx + rbp*4 + 16], PM4_DISPATCH_INIT_WAVE32
    add ebp,5

    ; Profiler: end-of-dispatch timestamp + host record
    cmp qword [kprof_ts],0
    je .kp_noend
    mov eax,[kprof_n]
    cmp eax,KPROF_MAX
    jae .kp_noend
    inc dword [kprof_n]
    mov r11,[kprof_ts]
    lea r11,[r11 + rax*8 + 8]
    imul eax,eax,KPROF_REC
    lea rdx,[kprof_rec]
    mov [rdx + rax],rdi
    mov [rdx + rax + 8],r12d
    mov [rdx + rax + 12],ecx
    call kfd_emit_ts
.kp_noend:

    add r10,rbp
    mov [wptr_val],r10
    mov eax,[queued_disps]
    inc eax
    mov [queued_disps],eax
    ; Auto-kick GPU at dispatch #16 and every 64 dispatches thereafter, so the GPU starts on
    ; the queued packets while the CPU is still writing the rest of the verify.
    test eax,63
    jz .auto_kick
    cmp eax,16
    jne .no_kick
.auto_kick:
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    KFD_SIM_EVENT KFD_SIM_EV_DOORBELL
.no_kick:
    xor eax,eax
.out:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; kfd_enqueue, kfd_enqueue_pgm and kfd_cache_flush leave here while the batch has lost a dispatch (batch_err)
kfd_refused:
    mov rax,-1
    ret

; kfd_emit_ts: append RELEASE_MEM(timestamp -> [r11]) at ring dword rbx+ebp*4.
; Clobbers rax; advances ebp by 8.
kfd_emit_ts:
    mov dword [rbx + rbp*4 +  0], PM4_RELEASE_MEM_HDR
    mov dword [rbx + rbp*4 +  4], PM4_RELEASE_MEM_TS_DW1
    mov dword [rbx + rbp*4 +  8], PM4_RELEASE_MEM_TS_DW2
    mov dword [rbx + rbp*4 + 12], r11d
    mov rax,r11
    shr rax,32
    mov dword [rbx + rbp*4 + 16], eax
    mov dword [rbx + rbp*4 + 20], 0
    mov dword [rbx + rbp*4 + 24], 0
    mov dword [rbx + rbp*4 + 28], 0
    add ebp,8
    ret

; kfd_prof_dump: called by kfd_sync after the fence; [rsp+8] (caller frame) holds
; the host timespec taken right after the doorbell. Clobbers caller-saved regs.
kfd_prof_dump:
    push rbx
    push r12
    sub rsp,24
    mov r12,rdi                 ; &ts_enter
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_clock_gettime
    KSYS
    lea rbx,[kprof_hdr]
    mov dword [rbx],0x4F52504B
    mov eax,[kprof_n]
    mov [rbx+4],eax
    mov rax,[r12]
    imul rax,rax,1000000000
    add rax,[r12+8]
    mov [rbx+8],rax
    mov rax,[rsp]
    imul rax,rax,1000000000
    add rax,[rsp+8]
    mov [rbx+16],rax
    mov rsi,[kprof_ts]
    mov rax,[rsi]
    mov [rbx+24],rax
    xor ecx,ecx
    lea rdx,[kprof_rec]
.cp:
    cmp ecx,[kprof_n]
    jae .cp_done
    mov rax,[rsi + rcx*8 + 8]
    imul r8d,ecx,KPROF_REC
    mov [rdx + r8 + 16],rax
    inc ecx
    jmp .cp
.cp_done:
    mov edi,[kprof_fd]
    mov rsi,rbx
    mov edx,32
    mov eax,SYS_write
    KSYS
    mov edi,[kprof_fd]
    lea rsi,[kprof_rec]
    mov edx,[kprof_n]
    imul edx,edx,KPROF_REC
    mov eax,SYS_write
    KSYS
    mov dword [kprof_n],0
    add rsp,24
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void
; Publishes wptr_val (dwords) and rings BAR2 doorbell without waiting.
; ----------------------------------------------------------------------------
kfd_kick:
    KFD_ENTRY KFD_ENTRY_KICK
    mov r10,[wptr_val]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    KFD_SIM_EVENT KFD_SIM_EV_DOORBELL
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout, or the batch lost a dispatch)
; Appends CS_PARTIAL_FLUSH + RELEASE_MEM (64-bit monotonic fence_seq write to
; va_sig in coherent GTT), publishes wptr & rings BAR2 doorbell, spins until
; [va_sig] >= fence_seq, and resets queued_disps = 0. When the fence arrives,
; ring_floor moves up to it. With batch_err set the call still drains and returns -1
; (see docs/HOTSWAP.md, "Lost dispatches").
; ----------------------------------------------------------------------------
kfd_sync:
    KFD_ENTRY KFD_ENTRY_SYNC
    push rbx
    push r12
    push r13
    push r14
    sub rsp,40                  ; [rsp+0] = ts_start (16B), [rsp+16] = ts_now (16B)

    ; Room for the fence group (10 dwords). It may use the reserve every other group leaves.
    xor edx,edx
    call kfd_ring_take
    test rax,rax
    jnz .no_room

    mov r12,[fence_seq]
    inc r12
    mov [fence_seq],r12

    ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE (2 dw)
    mov dword [rbx + 0*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 1*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    ; RELEASE_MEM (8 dw, PM4_RELEASE_MEM_DW1): writes the 64-bit fence number to va_sig
    mov dword [rbx + 2*4], PM4_RELEASE_MEM_HDR
    mov dword [rbx + 3*4], PM4_RELEASE_MEM_DW1
    mov dword [rbx + 4*4], PM4_RELEASE_MEM_DW2
    mov rax,[va_sig]
    mov dword [rbx + 5*4], eax
    shr rax,32
    mov dword [rbx + 6*4], eax
    mov dword [rbx + 7*4], r12d
    mov rax,r12
    shr rax,32
    mov dword [rbx + 8*4], eax
    mov dword [rbx + 9*4], 0

    add r10,10
    mov [wptr_val],r10
    mov [fence_wptr],r10
    jmp .publish
.no_room:
    ; A ring this full ends with a fence: every other group leaves room for one. So everything
    ; queued is already in front of the last fence written, and that is the one to wait for.
    mov r12,[fence_seq]
    mov r10,[wptr_val]
.publish:
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    KFD_SIM_EVENT KFD_SIM_EV_DOORBELL

    mov rbx,[va_sig]
    mov r13,r10                 ; preserve wptr_val across syscalls
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp]               ; &ts_start
    mov eax,SYS_clock_gettime
    KSYS
    xor r14d,r14d               ; spin counter
.wait:
    cmp qword [rbx],r12
    jae .done
    inc r14d
    test r14d,0xFFFF
    jnz .spin_pause
    ; Every 65,536 iterations: check 15s wall-clock timeout
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp+16]            ; &ts_now
    mov eax,SYS_clock_gettime
    KSYS
    mov rax,[rsp+16]            ; ts_now.tv_sec
    sub rax,[rsp]               ; - ts_start.tv_sec
    cmp rax,15
    jge .timeout
    ; Every 1,048,576 iterations: re-knock BAR2 doorbell
    test r14d,0xFFFFF
    jnz .spin_pause
    mov rax,[doorbell_ptr]
    mov [rax],r13
    sfence
    KFD_SIM_EVENT KFD_SIM_EV_DOORBELL
.spin_pause:
    pause
    jmp .wait
.timeout:
    ; Debug: print rptr, wptr, cur_sig, exp_seq on timeout
    mov rax,[va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    mov rdi,[wptr_val]
    call kfd_print_hex64
    mov rdi,[rbx]
    call kfd_print_hex64
    mov rdi,r12
    call kfd_print_hex64
    call kfd_pgm_cache_reset
    mov dword [ring_stalled],1
    mov rax,-1
    jmp .ret
.done:
    lfence
    mov [ring_floor],r13        ; the fence behind everything queued arrived: the ring is free
    mov dword [ring_stalled],0
    mov dword [queued_disps],0
    ; The queue is drained: code and descriptors may change before the next batch.
    ; Forget the cached COMPUTE_PGM_* state, so the next dispatch programs it again.
    call kfd_pgm_cache_reset
    cmp qword [kprof_ts],0
    je .no_prof
    cmp dword [kprof_n],0
    je .no_prof
    lea rdi,[rsp]
    call kfd_prof_dump
.no_prof:
    xor eax,eax
    cmp dword [batch_err],0
    je .ret
    mov rax,-1                  ; drained, but a dispatch of this batch was refused: not a success
.ret:
    add rsp,40
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_pgm_cache_reset() -> void
; Forgets which kernel descriptor, LDS size and workgroup size the queue was last
; programmed with. Clobbers nothing but flags.
; ----------------------------------------------------------------------------
kfd_pgm_cache_reset:
    KFD_ENTRY KFD_ENTRY_PGM_RESET
    mov qword [last_desc_va],0
    mov dword [last_lds_bytes],0xFFFFFFFF
    mov dword [last_block_x],0
    ret

; ----------------------------------------------------------------------------
; kfd_cache_flush() -> rax (0 ok, -1 as kfd_enqueue or kfd_sync)
; Queues a system-scope ACQUIRE_MEM (PM4_GCR_SYS_GFX12) behind everything already queued
; and waits for it with kfd_sync. For kernel code that was rewritten in place.
; ----------------------------------------------------------------------------
kfd_cache_flush:
    KFD_ENTRY KFD_ENTRY_CACHE_FLUSH
    cmp dword [batch_err],0
    jne kfd_refused
    push rbx
.take:
    mov edx,KFD_RING_RESERVE
    call kfd_ring_take
    test rax,rax
    jz .ring_ok
    call kfd_ring_reclaim
    test rax,rax
    jz .take
    pop rbx
    ret                         ; rax = -1: the ring is full and its fence did not come back
.ring_ok:
    xor ecx,ecx
    cmp dword [queued_disps],0
    je .acquire
    mov dword [rbx + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    mov ecx,2
.acquire:
    mov dword [rbx + rcx*4 +  0], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx + rcx*4 +  4], 0
    mov dword [rbx + rcx*4 +  8], 0xFFFFFFFF
    mov dword [rbx + rcx*4 + 12], 0x00FFFFFF
    mov dword [rbx + rcx*4 + 16], 0
    mov dword [rbx + rcx*4 + 20], 0
    mov dword [rbx + rcx*4 + 24], 10
    mov dword [rbx + rcx*4 + 28], PM4_GCR_SYS_GFX12
    add ecx,8
    add r10,rcx
    mov [wptr_val],r10
    mov dword [flush_next],0    ; whatever kfd_cache_flush_next ordered is in the ring now
    pop rbx
    jmp kfd_sync

; ----------------------------------------------------------------------------
; kfd_cache_flush_next() -> rax (0)
; kfd_cache_flush without the fence: it sets flush_next, and kfd_enqueue (or kfd_cache_flush,
; if that comes first) writes the system-scope ACQUIRE_MEM in front of the next dispatch.
; Flush host writes first (kfd_hdp_flush). Why an ordered acquire is enough: see
; docs/HOTSWAP.md, "Linux /dev/kfd". Clobbers nothing but rax and flags.
; ----------------------------------------------------------------------------
kfd_cache_flush_next:
    KFD_ENTRY KFD_ENTRY_FLUSH_NEXT
    mov dword [flush_next],1
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_drain() -> rax (0 everything queued has been executed; -1 as kfd_sync)
; kfd_sync, except that it returns at once when the last fence arrived (ring_floor), nothing
; was written behind it, no dispatch is counted, no fence is overdue and none was lost.
; What that state proves: see docs/HOTSWAP.md, "Linux /dev/kfd".
; ----------------------------------------------------------------------------
kfd_drain:
    KFD_ENTRY KFD_ENTRY_DRAIN
    mov rax,[wptr_val]
    cmp rax,[ring_floor]
    jne kfd_sync
    mov eax,[queued_disps]
    or eax,[ring_stalled]
    or eax,[batch_err]
    jnz kfd_sync
    ret                         ; rax = 0

; ----------------------------------------------------------------------------
; kfd_batch_reset() -> rax (0 the queue takes dispatches again, -1 not yet)
; Ends a batch that lost a dispatch to a full ring (batch_err, see docs/HOTSWAP.md,
; "Lost dispatches"). For the owner of the queue, once it has taken note of the
; failure: no call of this file does it on the caller's behalf. It only succeeds on a
; drained queue: a kfd_sync whose fence arrived, and nothing written since. Then nothing
; of the failed batch is left in the ring and the next batch starts like any other
; (queued_disps is 0: its first dispatch gets the system acquire). Otherwise -1, and the
; latch stays: kfd_sync first. Clobbers nothing but rax and flags.
; ----------------------------------------------------------------------------
kfd_batch_reset:
    KFD_ENTRY KFD_ENTRY_BATCH_RESET
    mov rax,[wptr_val]
    cmp rax,[ring_floor]
    jne .unread
    mov dword [batch_err],0
    xor eax,eax
    ret
.unread:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; kfd_hdp_flush() -> void
; CPU writes to VRAM through the PCI BAR pass the host data path. A write to
; HDP_MEM_FLUSH_CNTL (offset 0 of the remap page) makes the GPU see them before
; it runs anything queued afterwards. The register is write-only for us: the
; Linux driver stopped reading the remapped register back because that read
; faults on some platforms. mfence puts the write on the bus ahead of every
; later load and store, and PCIe keeps it ahead of the doorbell write and of
; reads through the BAR. A no-op when the page is not mapped. Clobbers nothing
; but flags.
; ----------------------------------------------------------------------------
kfd_hdp_flush:
    KFD_ENTRY KFD_ENTRY_HDP_FLUSH
    push rax
    sfence
    mov rax,[kfd_hdp_ptr]
    test rax,rax
    jz .r
    mov dword [rax],1
    mfence                      ; no posting read (see above)
    KFD_SIM_EVENT KFD_SIM_EV_HDP
.r:
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_map_hdp(): allocate the MMIO remap page (KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP)
; and mmap it through /dev/kfd. Silent: kfd_hdp_ptr stays 0 on any failure.
; ----------------------------------------------------------------------------
kfd_map_hdp:
    mov qword [kfd_hdp_ptr],0
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[ioc_buf]
    mov rax,[gpuvm_base]
    add rax,KFD_HDP_VA_OFF
    mov [rdx+0],rax             ; va_addr (GPUVM range; the CPU maps the page elsewhere)
    mov qword [rdx+8],4096
    mov eax,[gpu_id]
    mov [rdx+32],eax
    mov dword [rdx+36],KFD_MEM_MMIO_REMAP | KFD_MEM_WRITABLE | KFD_MEM_COHERENT
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    KSYS
    test rax,rax
    js .none
    mov r9,[ioc_buf+24]         ; mmap_offset
    xor edi,edi
    mov esi,4096
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    KSYS
    cmp rax,-4096
    ja .none
    mov [kfd_hdp_ptr],rax
.none:
    ret

; ----------------------------------------------------------------------------
; kfd_probe_bar(edi = topology node): kfd_large_bar = 1 when the node's first
; memory bank is HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC (all VRAM behind the BAR).
; Preserves r12..r15.
; ----------------------------------------------------------------------------
kfd_probe_bar:
    push rbx
    mov ebx,edi
    mov dword [kfd_large_bar],0
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,ebx
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_membank]
    call kfd_copy_str
    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .r
    lea rdi,[props_buf]
    lea rsi,[k_prop_heap_type]
    call kfd_parse_prop_u32
    cmp rax,KFD_HEAP_FB_PUBLIC
    jne .r
    mov dword [kfd_large_bar],1
.r:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    KFD_ENTRY KFD_ENTRY_FINI
    lea rdx,[ioc_buf]
    mov eax,[queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    KSYS

    ; Profiler output file (open iff the profiler is on)
    cmp qword [kprof_ts],0
    je .no_kprof
    mov edi,[kprof_fd]
    mov eax,SYS_close
    KSYS
.no_kprof:
    mov edi,[fd_drm]
    mov eax,SYS_close
    KSYS
    mov edi,[fd_kfd]
    mov eax,SYS_close
    KSYS
    ret
