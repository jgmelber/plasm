; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; gfx1201 multi-GPU direct PM4 driver. One host producer, one queue per GPU.
; SysV x86-64: rdi, rsi, rdx, rcx, r8, r9 -> rax; preserves rbx, rbp, r12-r15.
;
; kfd_mgpu_init(edi=n) -> 0 or negative stage. n=1..8, or KFD_MGPU_ALL_VISIBLE
;   for up to eight readable gfx1201 nodes. PLASM_KFD_NODES=a,b,... selects
;   the first n nodes in list order. The entire list must be unsigned decimal
;   node IDs separated by commas. PLASM_MGPU_VERBOSE=1 prints each rank.
;   Large BAR: fence a temporary DRM GEM_VA map and unmap on each new render
;   file. The initial SDMA root clear has a BOOKKEEP fence that ACQUIRE_VM's
;   implicit READ wait can miss when switching to CPU page-table updates.
;   Requires GEM_VA output syncobj support; never guess readiness by sleeping.
; kfd_mgpu_count() -> eax = initialized GPU count (indices are zero-based).
; kfd_mgpu_p2p(edi=from, esi=to) -> eax = 1 for a KFD peer link to a
;   large-BAR owner, else 0. Directed, never true for a self-link.
; kfd_mgpu_alloc_vram(edi=gpu, rsi=bytes) -> private GPU VA or 0.
; kfd_mgpu_alloc_vram_p2p(edi=owner, rsi=bytes) -> all-GPU VA or 0.
;   Requires a large BAR and an incoming link from every other rank.
; kfd_mgpu_alloc_shared(rdi=bytes) -> CPU and all-GPU VA or 0. Coherent,
;   uncached executable GTT, padded by one page. VRAM is never CPU-mapped.
; kfd_mgpu_upload(edi=gpu, rsi=GPU dst, rdx=host src, rcx=bytes) -> 0 / <0.
; kfd_mgpu_download(edi=gpu, rsi=host dst, rdx=GPU src, rcx=bytes) -> 0 / <0.
;   Ordered blocking copies. GPU address and size must be dword aligned.
; kfd_mgpu_load_code(rdi=host, rsi=bytes) -> 0 / <0. Replicate up to four
;   256-byte aligned code arenas in executable VRAM. Keep the host descriptors
;   immutable and readable; unregistered descriptors use their own VA as on
;   single GPU (e.g. code in shared GTT).
; kfd_mgpu_enqueue(edi=gpu, rsi=host desc, rdx=kernarg VA, ecx=grid_x,
;   r8d=block_x, r9d=lds_bytes): wait for prior work and invalidate GLV/GLK.
; kfd_mgpu_enqueue_nobar(same): no dependency. kfd_mgpu_enqueue_sys(same):
;   also write back and invalidate GL2. First dispatch after sync is SYS.
;   Grid is a positive multiple of block_x in threads. Kernargs are not copied:
;   keep them stable through sync. All enqueue variants return 0 / -1.
; kfd_mgpu_kick(edi=gpu), kfd_mgpu_kick_all(): publish queued packets.
; kfd_mgpu_sync(edi=gpu), kfd_mgpu_sync_all() -> 0 / -1. Kick and wait on
;   RELEASE_MEM fences. Ring and fence timeouts (15 s) latch until teardown.
; kfd_mgpu_fini(): destroy queues and release allocations. KFD binds the
;   process VM to a DRM file, not its minor: retain one close-on-exec render
;   fd per acquired GPU for re-init (kfd_chardev.c: kfd_ioctl_acquire_vm).
; ============================================================================

bits 64
default rel
%include "kfd_consts.inc"

%define MAX_GPUS             8
%define MAX_ARENAS           4
%define MAX_BUFFERS          32768
%define ENV_CAPACITY         (2 << 20)
%define MAP_FIXED_NOREPLACE  0x100000
%define DOORBELL_BYTES       8192
%define RING_BYTES           0x80000
%define RING_DWORDS          (RING_BYTES / 4)
%define RING_MASK            (RING_DWORDS - 1)
%define RESERVE_DWORDS       64
%define STAGE_BYTES          (8 << 20)
%define CWSR_DEFAULT         0x1d47000
%define CTL_DEFAULT          0x7000
%define CWSR_DEBUG           0x10000
%define INTERNAL_BASE        0x1000000000
%define EOP_OFFSET           0x100000
%define PTRS_OFFSET          0x200000
%define CWSR_OFFSET          0x400000
%define STAGE_OFFSET         0x4000000
%define WPTR_OFFSET          (PTRS_OFFSET + 0)
%define RPTR_OFFSET          (PTRS_OFFSET + 64)
%define FENCE_OFFSET         (PTRS_OFFSET + 128)
%define SHARED_BASE          0x4000000000
%define VRAM_BASE            0x8000000000
%define VRAM_STRIDE_SHIFT    36
%define VM_SYNCOBJ           48
%define VM_WAIT              64
%define VM_SCRATCH_BYTES     (VM_WAIT + 40)
%define GEM_DOMAIN_GTT       2
%define VM_PAGE_READABLE     2
%define VA_OP_MAP            1
%define VA_OP_UNMAP          2
%define LINK_ENABLED         (1 << 0)
%define LINK_NO_PEER_DMA     (1 << 4)

absolute 0
GpuCtx:
    .ring:          resq 1
    .doorbell:      resq 1
    .wptr:          resq 1
    .limit:         resq 1
    .published:     resq 1
    .last_desc:     resq 1
    .last_lds:      resd 1
    .last_block:    resd 1
    .queued:        resd 1
    .failed:        resd 1
    .fence_seq:     resq 1
    .code_va:       resq MAX_ARENAS
    .cursor:        resq 1
    .end_va:        resq 1
    .vram_size:     resq 1
    .rank:          resd 1
    .node:          resd 1
    .gpu_id:        resd 1
    .minor:         resd 1
    .large_bar:     resd 1
    .cwsr_size:     resd 1
    .ctl_size:      resd 1
    .render_fd:     resd 1
    .queue_id:      resd 1
    .created:       resd 1
    .doorbell_map:  resq 1
    .io_links:      resd 1
    .p2p_links:     resd 1
    .peer_from:     resd 1
    .padding:       resb 256 - ($ - GpuCtx)
GpuCtx_size equ $ - GpuCtx

absolute 0
Buffer:
    .handle:        resq 1
    .ids:           resq 1
    .devices:       resd 1
    .success:       resd 1
    .cpu_va:        resq 1
    .bytes:         resq 1
Buffer_size equ $ - Buffer

section .rodata
p_kfd:          db '/dev/kfd',0
p_render:       db '/dev/dri/renderD',0
p_environ:      db '/proc/self/environ',0
p_nodes:        db '/sys/class/kfd/kfd/topology/nodes/',0
p_id:           db '/gpu_id',0
p_properties:   db '/properties',0
p_memory:       db '/mem_banks/0/properties',0
p_io_links:     db '/io_links/',0
p_p2p_links:    db '/p2p_links/',0
env_nodes:      db 'PLASM_KFD_NODES=',0
env_verbose:    db 'PLASM_MGPU_VERBOSE=',0
k_version:      db 'gfx_target_version ',0
k_minor:        db 'drm_render_minor ',0
k_cwsr:         db 'cwsr_size ',0
k_ctl:          db 'ctl_stack_size ',0
k_heap:         db 'heap_type ',0
k_bytes:        db 'size_in_bytes ',0
k_io_count:     db 'io_links_count ',0
k_p2p_count:    db 'p2p_links_count ',0
k_node_to:      db 'node_to ',0
k_link_flags:   db 'flags ',0
m_gpu:          db 'kfd_mgpu gpu=',0
m_node:         db ' node=',0
m_id:           db ' gpu_id=',0
m_minor:        db ' render_minor=',0
m_vram:         db ' vram_bytes=',0
m_large:        db ' BAR=large',10,0
m_small:        db ' BAR=small',10,0
m_error:        db ' failed: ',0
m_errno:        db ' errno=',0
m_bad_count:    db 'kfd_mgpu_init: invalid count or already initialized',10,0
m_nodes:        db 'PLASM_KFD_NODES',0
m_topology:     db 'no readable gfx1201 node',0
m_open:         db 'open /dev/kfd',0
m_render:       db 'open render node',0
m_vm:           db 'ACQUIRE_VM',0
m_drm_SYNCOBJ_CREATE:  db 'DRM SYNCOBJ_CREATE',0
m_drm_SYNCOBJ_DESTROY: db 'DRM SYNCOBJ_DESTROY',0
m_drm_SYNCOBJ_WAIT:    db 'DRM SYNCOBJ_WAIT for GEM_VA',0
m_drm_GEM_CREATE:      db 'DRM GEM_CREATE',0
m_drm_GEM_VA:          db 'DRM GEM_VA',0
m_drm_GEM_CLOSE:       db 'DRM GEM_CLOSE',0
m_limit:        db 'buffer limit',0
m_alloc:        db 'ALLOC_MEMORY_OF_GPU',0
m_mmap:         db 'mmap GTT',0
m_map:          db 'MAP_MEMORY_TO_GPU',0
m_queue:        db 'CREATE_QUEUE',0
m_db:           db 'mmap doorbell',0
m_ring_timeout: db 'ring timeout',0
m_sync_timeout: db 'sync timeout',0

align 16
initial_sh:
    dd 0xC0017602, SH_COMPUTE_PGM_RSRC3, 0x10
    dd 0xC0017602, SH_COMPUTE_TMPRING_SIZE, 0
    dd 0xC0037602, SH_COMPUTE_RESTART_X, 0, 0, 0
    dd 0xC0017602, SH_COMPUTE_RESOURCE_LIMITS, 0
    dd 0xC0087602, SH_COMPUTE_START_X, 0, 0, 0, 0, 1, 1, 0, 0
initial_dw equ ($ - initial_sh) / 4

section .data
kfd_fd:          dd -1

section .bss align=64
contexts:        resb MAX_GPUS * GpuCtx_size
gpu_ids:         resd MAX_GPUS
gpu_count:       resd 1
arena_count:     resd 1
arena_base:      resq MAX_ARENAS
arena_bytes:     resq MAX_ARENAS
shared_cursor:   resq 1
render_files:    resq MAX_GPUS
buffer_count:    resd 1
verbose:         resd 1
buffers:         resb MAX_BUFFERS * Buffer_size
ioctl_args:      resb VM_SCRATCH_BYTES
path:            resb 256
properties:      resb 4097
environment:     resb ENV_CAPACITY + 1

section .text
extern kfd_print_str
global kfd_mgpu_init, kfd_mgpu_count, kfd_mgpu_p2p
global kfd_mgpu_alloc_vram, kfd_mgpu_alloc_vram_p2p, kfd_mgpu_alloc_shared
global kfd_mgpu_upload, kfd_mgpu_download, kfd_mgpu_load_code
global kfd_mgpu_enqueue, kfd_mgpu_enqueue_nobar, kfd_mgpu_enqueue_sys
global kfd_mgpu_kick, kfd_mgpu_kick_all, kfd_mgpu_sync, kfd_mgpu_sync_all
global kfd_mgpu_fini

%macro GET_CTX 2
    mov eax,%2
    shl eax,8
    lea %1,[contexts]
    add %1,rax
%endmacro

%macro KFD_IOCTL 1
    mov edi,[kfd_fd]
    mov esi,%1
    mov eax,SYS_ioctl
    syscall
%endmacro

%macro APPEND 1
    lea rsi,[%1]
    call append_string
%endmacro

append_string:
    lodsb
    mov [rdi],al
    test al,al
    jz .done
    inc rdi
    jmp append_string
.done:
    ret

append_decimal:
    xor ecx,ecx
    mov r8d,10
.divide:
    xor edx,edx
    div r8
    add dl,'0'
    push rdx
    inc ecx
    test rax,rax
    jnz .divide
.digit:
    pop rax
    stosb
    dec ecx
    jnz .digit
    mov byte [rdi],0
    ret

format_gpu:
    lea rdi,[path]
    APPEND m_gpu
    mov eax,[rbp+GpuCtx.rank]
    call append_decimal
    APPEND m_node
    mov eax,[rbp+GpuCtx.node]
    jmp append_decimal

print_gpu:
    call format_gpu
    APPEND m_id
    mov eax,[rbp+GpuCtx.gpu_id]
    call append_decimal
    APPEND m_minor
    mov eax,[rbp+GpuCtx.minor]
    call append_decimal
    APPEND m_vram
    mov rax,[rbp+GpuCtx.vram_size]
    call append_decimal
    lea rsi,[m_small]
    lea rax,[m_large]
    cmp dword [rbp+GpuCtx.large_bar],0
    cmovne rsi,rax
    call append_string
    lea rdi,[path]
    jmp kfd_print_str

print_error:
    push rax
    push rsi
    call format_gpu
    APPEND m_error
    pop rsi
    call append_string
    pop rax
    test rax,rax
    jns .newline
    push rax
    APPEND m_errno
    pop rax
    neg rax
    call append_decimal
.newline:
    mov word [rdi],10
    lea rdi,[path]
    jmp kfd_print_str

read_file:
    mov r8,rsi
    mov r9d,edx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY | O_CLOEXEC
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .done
    mov edi,eax
    xor r10d,r10d
.read:
    lea rsi,[r8+r10]
    mov edx,r9d
    sub edx,r10d
    jz .eof
    mov eax,SYS_read
    syscall
    cmp rax,-4
    je .read
    test rax,rax
    js .failed
    jz .eof
    add r10,rax
    jmp .read
.failed:
    mov r10,rax
    jmp .close
.eof:
    mov byte [r8+r10],0
.close:
    mov eax,SYS_close
    syscall
    mov rax,r10
.done:
    ret

node_path:
    push rsi
    lea rdi,[path]
    APPEND p_nodes
    mov eax,[rbp+GpuCtx.node]
    call append_decimal
    pop rsi
    jmp append_string

read_node:
    call node_path
read_properties:
    lea rdi,[path]
    lea rsi,[properties]
    mov edx,4096
    jmp read_file

; Lookup at line starts in sysfs or NUL-delimited environment records.
find_env:
    lea rdi,[environment]
    add rdx,rdi
    xor r8d,r8d
    jmp find_key
property:
    lea rdi,[properties]
    lea rdx,[properties+4096]
    mov r8d,10
    call find_key
    test rax,rax
    jz .absent
    mov rdi,rax
    jmp parse_decimal
.absent:
    mov rax,-1
    ret

find_key:
    cmp rdi,rdx
    jae .missing
    xor ecx,ecx
.compare:
    mov al,[rsi+rcx]
    test al,al
    jz .found
    cmp al,[rdi+rcx]
    jne .skip
    inc ecx
    jmp .compare
.skip:
    mov al,[rdi]
    inc rdi
    cmp al,r8b
    je find_key
    test al,al
    jnz .skip
.missing:
    xor eax,eax
    ret
.found:
    lea rax,[rdi+rcx]
    ret

parse_decimal:
    xor eax,eax
    mov rdx,rdi
.digit:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .end
    imul rax,rax,10
    jo .invalid
    add rax,rcx
    jo .invalid
    inc rdi
    jmp .digit
.end:
    cmp rdi,rdx
    jne .done
.invalid:
    mov rax,-1
.done:
    ret

probe_node:
    lea rsi,[p_id]
    call read_node
    test rax,rax
    jle .skip
    lea rdi,[properties]
    call parse_decimal
    test rax,rax
    jle .skip
    mov [rbp+GpuCtx.gpu_id],eax
    lea rsi,[p_properties]
    call read_node
    test rax,rax
    jle .skip
    lea rsi,[k_version]
    call property
    cmp rax,120001
    jne .skip
    lea rsi,[k_minor]
    call property
    cmp rax,128
    jl .skip
    mov [rbp+GpuCtx.minor],eax
    lea rsi,[k_cwsr]
    call property
    mov edx,CWSR_DEFAULT
    test rax,rax
    cmovle eax,edx
    mov [rbp+GpuCtx.cwsr_size],eax
    lea rsi,[k_ctl]
    call property
    mov edx,CTL_DEFAULT
    test rax,rax
    cmovle eax,edx
    mov [rbp+GpuCtx.ctl_size],eax
    lea rsi,[k_io_count]
    call property
    mov [rbp+GpuCtx.io_links],eax
    lea rsi,[k_p2p_count]
    call property
    mov [rbp+GpuCtx.p2p_links],eax
    lea rsi,[p_memory]
    call read_node
    test rax,rax
    jle .skip
    lea rsi,[k_bytes]
    call property
    test rax,rax
    jle .skip
    mov [rbp+GpuCtx.vram_size],rax
    lea rsi,[k_heap]
    call property
    cmp eax,1
    sete [rbp+GpuCtx.large_bar]
    mov eax,1
    ret
.skip:
    xor eax,eax
    ret

scan_links:
    push rbx
    push r13
    push r14
    mov r13,rsi
    mov r14d,ecx
    xor ebx,ebx
.link:
    cmp ebx,r14d
    jge .done
    mov rsi,r13
    call node_path
    mov eax,ebx
    inc ebx
    call append_decimal
    APPEND p_properties
    call read_properties
    test rax,rax
    jle .link
    lea rsi,[k_link_flags]
    call property
    and eax,LINK_ENABLED | LINK_NO_PEER_DMA
    cmp eax,LINK_ENABLED
    jne .link
    lea rsi,[k_node_to]
    call property
    cmp eax,[rbp+GpuCtx.node]
    je .link
    lea rdx,[contexts]
    mov ecx,r12d
.owner:
    cmp eax,[rdx+GpuCtx.node]
    je .found
    add rdx,GpuCtx_size
    dec ecx
    jnz .owner
    jmp .link
.found:
    cmp byte [rdx+GpuCtx.large_bar],0
    je .link
    mov eax,[rbp+GpuCtx.rank]
    bts dword [rdx+GpuCtx.peer_from],eax
    jmp .link
.done:
    pop r14
    pop r13
    pop rbx
    ret

discover:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,ENV_CAPACITY
    lea rbp,[contexts]
    lea rdi,[p_environ]
    lea rsi,[environment]
    mov edx,ENV_CAPACITY
    call read_file
    test rax,rax
    js .env_fail
    cmp eax,ENV_CAPACITY
    je .bad_list
    mov r13,rax
    mov rdx,rax
    lea rsi,[env_verbose]
    call find_env
    test rax,rax
    jz .quiet
    cmp word [rax],'1'
    sete [verbose]
.quiet:
    mov rdx,r13
    lea rsi,[env_nodes]
    call find_env
    xor r14d,r14d
    xor ebx,ebx
    xor r15d,r15d
    test rax,rax
    jz .next
    mov rdi,rax
    mov rsi,rbp
.parse_list:
    call parse_decimal
    mov edx,eax
    cmp rax,rdx
    jne .bad_list
    cmp r14d,MAX_GPUS
    je .separator
    mov [rsi+GpuCtx.node],eax
    add rsi,GpuCtx_size
    inc r14d
.separator:
    cmp byte [rdi],0
    je .next
    cmp byte [rdi],','
    jne .bad_list
    inc rdi
    jmp .parse_list
.next:
    mov [rbp+GpuCtx.rank],ebx
    test r14d,r14d
    jz .scan
    call probe_node
    test eax,eax
    jz .missing
    lea rdi,[gpu_ids]
    mov ecx,ebx
    mov eax,[rbp+GpuCtx.gpu_id]
    test ecx,ecx
    jz .found
    repne scasd
    je .bad_list
    jmp .found
.scan:
    mov [rbp+GpuCtx.node],r15d
    inc r15d
    call probe_node
    test eax,eax
    jnz .found
    cmp r15d,256
    jb .scan
    jmp .end
.found:
    lea rdi,[gpu_ids]
    mov eax,[rbp+GpuCtx.gpu_id]
    mov [rdi+rbx*4],eax
    inc ebx
    cmp ebx,r14d
    je .end
    cmp ebx,r12d
    je .ok
    cmp ebx,MAX_GPUS
    je .ok
    add rbp,GpuCtx_size
    jmp .next
.end:
    cmp ebx,r12d
    je .ok
    cmp r12d,KFD_MGPU_ALL_VISIBLE
    jne .missing
    test ebx,ebx
    jz .missing
.ok:
    mov eax,ebx
    jmp .done
.missing:
    lea rsi,[m_topology]
    xor eax,eax
    jmp .error
.bad_list:
    xor eax,eax
.env_fail:
    lea rsi,[m_nodes]
.error:
    call print_error
    mov rax,-1
.done:
    mov rdx,rax
    mov rcx,r13
    lea rdi,[environment]
    xor eax,eax
    rep stosb
    mov rax,rdx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%macro VM_IOCTL 2
    mov edi,[rbp+GpuCtx.render_fd]
    mov esi,MGPU_DRM_%1
    lea rdx,[rbx+%2]
%%retry:
    mov eax,SYS_ioctl
    syscall
%ifidni %1,SYNCOBJ_WAIT
    cmp rax,-4
    je %%retry
%endif
    lea rsi,[m_drm_%1]
    test rax,rax
    js .out
%endmacro

fence_render_vm:
    push rbx
    lea rbx,[ioctl_args]
    mov rdi,rbx
    xor eax,eax
    mov ecx,VM_SCRATCH_BYTES / 8
    rep stosq
    VM_IOCTL SYNCOBJ_CREATE, VM_SYNCOBJ
    mov dword [rbx],4096
    mov dword [rbx+8],4096
    mov dword [rbx+16],GEM_DOMAIN_GTT
    VM_IOCTL GEM_CREATE, 0

    mov dword [rbx+8],VA_OP_MAP
    mov dword [rbx+12],VM_PAGE_READABLE
    mov qword [rbx+16],0x10000
    mov dword [rbx+32],4096
    lea rax,[rbx+VM_SYNCOBJ]
    mov [rbx+VM_WAIT],rax
    call deadline
    mov [rbx+VM_WAIT+8],rax
    mov dword [rbx+VM_WAIT+16],1
.update:
    VM_IOCTL GEM_VA, 0
    VM_IOCTL SYNCOBJ_WAIT, VM_WAIT
    inc dword [rbx+8]
    cmp dword [rbx+8],VA_OP_UNMAP
    jbe .update
    VM_IOCTL GEM_CLOSE, 0
    VM_IOCTL SYNCOBJ_DESTROY, VM_SYNCOBJ
.out:
    pop rbx
    ret

acquire_vm:
    push rbx
    lea rbx,[render_files]
    lea rdx,[render_files+MAX_GPUS*8]
    mov eax,[rbp+GpuCtx.gpu_id]
.lookup:
    cmp eax,[rbx]
    je .cached
    cmp dword [rbx],0
    je .open
    add rbx,8
    cmp rbx,rdx
    jb .lookup
    mov rax,-24
    jmp .open_failed
.cached:
    mov eax,[rbx+4]
    mov [rbp+GpuCtx.render_fd],eax
    jmp .bind
.open:
    lea rdi,[path]
    APPEND p_render
    mov eax,[rbp+GpuCtx.minor]
    call append_decimal
    lea rsi,[path]
    mov edi,AT_FDCWD
    mov edx,O_RDWR | O_CLOEXEC
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .open_failed
    mov [rbp+GpuCtx.render_fd],eax
    cmp byte [rbp+GpuCtx.large_bar],0
    je .bind
    call fence_render_vm
    test rax,rax
    js .close_error
.bind:
    mov eax,[rbp+GpuCtx.render_fd]
    lea rdx,[ioctl_args]
    mov [rdx],eax
    mov eax,[rbp+GpuCtx.gpu_id]
    mov [rdx+4],eax
    KFD_IOCTL AMDKFD_IOC_ACQUIRE_VM
    test rax,rax
    js .bind_failed
    mov eax,[rbp+GpuCtx.gpu_id]
    mov [rbx],eax
    mov eax,[rbp+GpuCtx.render_fd]
    mov [rbx+4],eax
    xor eax,eax
    pop rbx
    ret
.bind_failed:
    lea rsi,[m_vm]
.close_error:
    cmp dword [rbx],0
    jne .vm_error
    push rax
    mov edi,[rbp+GpuCtx.render_fd]
    mov eax,SYS_close
    syscall
    pop rax
.vm_error:
    call print_error
    mov rax,-4
    pop rbx
    ret
.open_failed:
    lea rsi,[m_render]
    call print_error
    mov rax,-3
    pop rbx
    ret

; Buffer starts with the KFD map/unmap ABI, including a restartable prefix
; count. Roll back exactly that prefix on partial map failure.
release_buffer:
    cmp dword [rbx+Buffer.devices],0
    je .cpu
    mov dword [rbx+Buffer.success],0
.unmap:
    mov rdx,rbx
    KFD_IOCTL AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
    cmp rax,-4
    je .unmap
.cpu:
    mov rdi,[rbx+Buffer.cpu_va]
    test rdi,rdi
    jz .free
    mov rsi,[rbx+Buffer.bytes]
    mov eax,SYS_munmap
    syscall
.free:
    mov rdx,rbx
    KFD_IOCTL AMDKFD_IOC_FREE_MEMORY_OF_GPU
    ret

; rbp=owner, rsi=VA, rdx=page-rounded bytes, ecx=flags, r8d=device count.
; Only uncached GTT needs a CPU mapping. Never replace a caller mapping.
alloc_at:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,r8d
    mov eax,[buffer_count]
    cmp eax,MAX_BUFFERS
    jae .limit
    imul eax,Buffer_size
    lea rbx,[buffers]
    add rbx,rax
    mov [rbx+Buffer.bytes],rdx
    mov qword [rbx+Buffer.cpu_va],0
    mov qword [rbx+Buffer.devices],0
    lea rdi,[ioctl_args]
    mov [rdi],rsi
    mov [rdi+8],rdx
    mov qword [rdi+16],0
    mov qword [rdi+24],0
    mov eax,[rbp+GpuCtx.gpu_id]
    mov [rdi+32],eax
    mov [rdi+36],ecx
    mov rdx,rdi
    KFD_IOCTL AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    test rax,rax
    js .alloc_error
    mov rax,[rdx+16]
    mov [rbx+Buffer.handle],rax
    test dword [rdx+36],KFD_MEM_UNCACHED
    jz .gpu_map
    mov r9,[rdx+24]
    mov rdi,r12
    mov rsi,[rbx+Buffer.bytes]
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED_NOREPLACE
    mov r8d,[rbp+GpuCtx.render_fd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .mmap_error
    mov [rbx+Buffer.cpu_va],rax
    cmp rax,r12
    jne .mmap_error
.gpu_map:
    lea rax,[rbp+GpuCtx.gpu_id]
    lea rdx,[gpu_ids]
    cmp r13d,1
    cmova rax,rdx
    mov [rbx+Buffer.ids],rax
    mov [rbx+Buffer.devices],r13d
.map:
    mov rdx,rbx
    KFD_IOCTL AMDKFD_IOC_MAP_MEMORY_TO_GPU
    cmp rax,-4
    je .map
    test rax,rax
    js .map_error
    cmp r13d,[rbx+Buffer.success]
    jne .map_error
    inc dword [buffer_count]
    mov rax,r12
    jmp .done
.map_error:
    mov edx,[rbx+Buffer.success]
    mov [rbx+Buffer.devices],edx
    lea rsi,[m_map]
    jmp .rollback
.mmap_error:
    lea rsi,[m_mmap]
.rollback:
    call print_error
    call release_buffer
    jmp .fail
.limit:
    xor eax,eax
    lea rsi,[m_limit]
    jmp .report
.alloc_error:
    lea rsi,[m_alloc]
.report:
    call print_error
.fail:
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

%macro INTERNAL_BO 3
    lea rsi,[rbx+%1]
    mov edx,%2
    mov ecx,%3
    mov r8d,1
    call alloc_at
    test rax,rax
    jz .alloc_error
%endmacro

create_queue:
    push rbx
    mov ebx,[rbp+GpuCtx.rank]
    mov rax,rbx
    shl rax,VRAM_STRIDE_SHIFT
    mov rdx,VRAM_BASE
    add rax,rdx
    mov [rbp+GpuCtx.cursor],rax
    mov rdx,1 << VRAM_STRIDE_SHIFT
    add rax,rdx
    mov [rbp+GpuCtx.end_va],rax
    shl rbx,34
    mov rax,INTERNAL_BASE
    add rbx,rax
    mov [rbp+GpuCtx.ring],rbx

    INTERNAL_BO 0, RING_BYTES, KFD_ALLOC_GTT_EXEC
    INTERNAL_BO EOP_OFFSET, 4096, KFD_ALLOC_VRAM | KFD_MEM_EXECUTABLE
    INTERNAL_BO PTRS_OFFSET, 4096, KFD_ALLOC_GTT_COHERENT
    mov eax,[rbp+GpuCtx.cwsr_size]
    add eax,CWSR_DEBUG + 4095
    and eax,-4096
    INTERNAL_BO CWSR_OFFSET, eax, KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    INTERNAL_BO STAGE_OFFSET, STAGE_BYTES, KFD_ALLOC_GTT_COHERENT

    lea rdi,[rbx+PTRS_OFFSET]
    xor eax,eax
    mov ecx,4096 / 8
    rep stosq
    lea rdi,[ioctl_args]
    mov ecx,96 / 8
    rep stosq
    lea rdx,[ioctl_args]
    mov [rdx],rbx
    lea rax,[rbx+WPTR_OFFSET]
    mov [rdx+8],rax
    lea rax,[rbx+RPTR_OFFSET]
    mov [rdx+16],rax
    mov dword [rdx+32],RING_BYTES
    mov eax,[rbp+GpuCtx.gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE
    mov dword [rdx+44],100
    mov dword [rdx+48],7
    lea rax,[rbx+EOP_OFFSET]
    mov [rdx+56],rax
    mov qword [rdx+64],4096
    lea rax,[rbx+CWSR_OFFSET]
    mov [rdx+72],rax
    mov eax,[rbp+GpuCtx.cwsr_size]
    mov [rdx+80],eax
    mov eax,[rbp+GpuCtx.ctl_size]
    mov [rdx+84],eax
    KFD_IOCTL AMDKFD_IOC_CREATE_QUEUE
    test rax,rax
    js .create_error
    mov eax,[rdx+52]
    mov [rbp+GpuCtx.queue_id],eax
    mov dword [rbp+GpuCtx.created],1
    mov r9,[rdx+24]
    and r9,-DOORBELL_BYTES
    xor edi,edi
    mov esi,DOORBELL_BYTES
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[kfd_fd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .db_error
    mov [rbp+GpuCtx.doorbell_map],rax
    mov edx,[ioctl_args+24]
    and edx,DOORBELL_BYTES-1
    add rax,rdx
    mov [rbp+GpuCtx.doorbell],rax

    mov rdi,rbx
    lea rsi,[initial_sh]
    mov ecx,initial_dw
    rep movsd
    mov qword [rbp+GpuCtx.wptr],initial_dw
    mov qword [rbp+GpuCtx.limit],RING_DWORDS - 2*RESERVE_DWORDS
    xor eax,eax
    pop rbx
    ret
.alloc_error:
    mov rax,-5
    pop rbx
    ret
.create_error:
    lea rsi,[m_queue]
    call print_error
    mov rax,-6
    pop rbx
    ret
.db_error:
    lea rsi,[m_db]
    call print_error
    mov rax,-7
    pop rbx
    ret

kfd_mgpu_count:
    mov eax,[gpu_count]
    ret

kfd_mgpu_init:
    push rbp
    push rbx
    push r12
    cmp dword [gpu_count],0
    jne .invalid
    cmp edi,KFD_MGPU_ALL_VISIBLE
    je .discover
    lea eax,[rdi-1]
    cmp eax,MAX_GPUS
    jae .invalid
.discover:
    call discover
    mov r12,rax
    test rax,rax
    js .rollback
    lea rbp,[contexts]
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .open_error
    mov [kfd_fd],eax
    mov rax,SHARED_BASE
    mov [shared_cursor],rax
    xor ebx,ebx
.gpu:
    lea rsi,[p_io_links]
    mov ecx,[rbp+GpuCtx.io_links]
    call scan_links
    lea rsi,[p_p2p_links]
    mov ecx,[rbp+GpuCtx.p2p_links]
    call scan_links
    call acquire_vm
    test rax,rax
    js .rollback
    call create_queue
    test rax,rax
    js .rollback
    cmp byte [verbose],0
    je .next
    call print_gpu
.next:
    add rbp,GpuCtx_size
    inc ebx
    cmp ebx,r12d
    jb .gpu
    mov [gpu_count],ebx
    xor eax,eax
    jmp .done
.open_error:
    lea rsi,[m_open]
    call print_error
    mov rax,-2
.rollback:
    mov r12,rax
    call kfd_mgpu_fini
    mov rax,r12
    jmp .done
.invalid:
    lea rdi,[m_bad_count]
    call kfd_print_str
    mov rax,-1
.done:
    pop r12
    pop rbx
    pop rbp
    ret

kfd_mgpu_fini:
    push rbx
    lea rbx,[contexts]
.destroy:
    cmp dword [rbx+GpuCtx.created],0
    je .next
    mov eax,[rbx+GpuCtx.queue_id]
    lea rdx,[ioctl_args]
    mov [rdx],rax
    KFD_IOCTL AMDKFD_IOC_DESTROY_QUEUE
    mov rdi,[rbx+GpuCtx.doorbell_map]
    test rdi,rdi
    jz .next
    mov esi,DOORBELL_BYTES
    mov eax,SYS_munmap
    syscall
.next:
    add rbx,GpuCtx_size
    lea rax,[contexts+MAX_GPUS*GpuCtx_size]
    cmp rbx,rax
    jb .destroy
.free:
    mov eax,[buffer_count]
    test eax,eax
    jz .close
    call release_last
    jmp .free
.close:
    mov edi,[kfd_fd]
    test edi,edi
    js .reset
    mov eax,SYS_close
    syscall
    mov dword [kfd_fd],-1
.reset:
    xor eax,eax
    lea rdi,[contexts]
    mov ecx,MAX_GPUS * GpuCtx_size / 8
    rep stosq
    mov [gpu_count],eax
    mov [arena_count],eax
    mov [verbose],eax
    pop rbx
    ret

release_last:
    dec dword [buffer_count]
    imul eax,[buffer_count],Buffer_size
    lea rbx,[buffers]
    add rbx,rax
    jmp release_buffer

kfd_mgpu_p2p:
    cmp edi,[gpu_count]
    jae allocation_failed
    cmp esi,[gpu_count]
    jae allocation_failed
    GET_CTX rdx,esi
    xor eax,eax
    bt dword [rdx+GpuCtx.peer_from],edi
    setc al
    ret

kfd_mgpu_alloc_vram_p2p:
    mov ecx,[gpu_count]
    cmp edi,ecx
    jae allocation_failed
    GET_CTX rdx,edi
    cmp byte [rdx+GpuCtx.large_bar],0
    je allocation_failed
    mov eax,1
    shl eax,cl
    dec eax
    btr eax,edi
    cmp eax,[rdx+GpuCtx.peer_from]
    jne allocation_failed
    mov r8d,ecx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    jmp allocate

kfd_mgpu_alloc_vram:
    mov edx,KFD_ALLOC_VRAM
    mov r8d,1
    jmp allocate

kfd_mgpu_alloc_shared:
    test rdi,rdi
    jz allocation_failed
    mov rsi,rdi
    add rsi,4096
    jc allocation_failed
    xor edi,edi
    mov edx,KFD_ALLOC_GTT_EXEC
    mov r8d,[gpu_count]
    call allocate
    test rax,rax
    jz allocation_failed
    mov rdx,rax
    lea rdi,[rax+rsi-4096]
    mov ecx,4096 / 8
    xor eax,eax
    rep stosq
    mov rax,rdx
    ret

allocation_failed:
    xor eax,eax
    ret

allocate:
    cmp edi,[gpu_count]
    jae allocation_failed
    add rsi,4095
    jc allocation_failed
    and rsi,-4096
    jz allocation_failed
    push rbp
    push rbx
    push r12
    push r13
    GET_CTX rbp,edi
    lea rbx,[rbp+GpuCtx.cursor]
    mov rax,[rbp+GpuCtx.end_va]
    test edx,KFD_MEM_GTT
    jz .range
    lea rbx,[shared_cursor]
    mov rax,VRAM_BASE
.range:
    mov r13,rsi
    mov rsi,[rbx]
    sub rax,rsi
    cmp r13,rax
    ja .fail
    lea r12,[rsi+r13+0xffff]
    and r12,-0x10000
    mov ecx,edx
    mov rdx,r13
    call alloc_at
    test rax,rax
    jz .fail
    mov [rbx],r12
    mov rsi,r13
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

monotonic_ns:
    sub rsp,16
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_clock_gettime
    syscall
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    add rsp,16
    ret

deadline:
    call monotonic_ns
    mov r11,15000000000
    add rax,r11
    ret

latch_timeout:
    mov dword [rbp+GpuCtx.failed],1
    xor eax,eax
    jmp print_error

; All producers use this reservation. The cached limit is the last safe start
; given the last observed CP rptr. Keep space for a whole emission AND up to
; 63 one-dword NOPs at wrap; never fill the ring and alias the empty state.
; rbp=GpuCtx -> rbx=contiguous packet space, r10=monotonic dword position.
reserve_ring:
    cmp dword [rbp+GpuCtx.failed],0
    jne .fail
    mov r10,[rbp+GpuCtx.wptr]
    cmp r10,[rbp+GpuCtx.limit]
    jbe .ready
    call refresh_limit
    jnc .ready
    call wait_space
    jc .fail
.ready:
    mov eax,r10d
    and eax,RING_MASK
    mov rbx,[rbp+GpuCtx.ring]
    cmp eax,RING_DWORDS - RESERVE_DWORDS
    jbe .position
.pad:
    mov dword [rbx+rax*4],PM4_NOP_1DW
    inc r10
    inc eax
    cmp eax,RING_DWORDS
    jb .pad
    xor eax,eax
.position:
    lea rbx,[rbx+rax*4]
    clc
    ret
.fail:
    stc
    ret

refresh_limit:
    mov rbx,[rbp+GpuCtx.ring]
    mov eax,r10d
    sub eax,[rbx+RPTR_OFFSET]
    and eax,RING_MASK
    mov r11d,RING_DWORDS - 2*RESERVE_DWORDS
    sub r11d,eax
    jc .full
    add r11,r10
    mov [rbp+GpuCtx.limit],r11
.full:
    ret

wait_space:
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    call kfd_mgpu_kick_all
    call deadline
    mov r9,rax
    mov r10,[rbp+GpuCtx.wptr]
    xor r8d,r8d
.wait:
    call refresh_limit
    jnc .done
    pause
    inc r8d
    test r8d,4095
    jnz .wait
    call monotonic_ns
    cmp rax,r9
    jb .wait
    lea rsi,[m_ring_timeout]
    call latch_timeout
    stc
.done:
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    ret

%macro CS_FLUSH 0
    mov dword [rbx],PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx+4],PM4_CS_PARTIAL_FLUSH_OFFLD
    add rbx,8
    add r10,2
%endmacro

%macro ACQUIRE 1
    mov dword [rbx],PM4_ACQUIRE_MEM_HDR
    mov dword [rbx+4],0
    mov dword [rbx+8],0xffffffff
    mov dword [rbx+12],0xffffff
    mov qword [rbx+16],0
    mov dword [rbx+24],10
    mov dword [rbx+28],%1
    add rbx,32
    add r10,8
%endmacro

kfd_mgpu_enqueue_nobar:
    xor r11d,r11d
    jmp enqueue
kfd_mgpu_enqueue_sys:
    mov r11d,2
    jmp enqueue
kfd_mgpu_enqueue:
    mov r11d,1
enqueue:
    cmp edi,[gpu_count]
    jae invalid_request
    push rbp
    push rbx
    push r12
    GET_CTX rbp,edi
    mov edi,r11d
    mov r12,rdx
    test rsi,rsi
    jz .bad_dispatch
    test r8d,r8d
    jz .bad_dispatch
    test ecx,ecx
    jz .bad_dispatch
    mov eax,ecx
    xor edx,edx
    div r8d
    test edx,edx
    jnz .bad_dispatch
    mov ecx,eax
    call reserve_ring
    jc .fail

    mov eax,PM4_GCR_SYS_GFX12
    cmp dword [rbp+GpuCtx.queued],0
    je .acquire
    test edi,edi
    jz .program
    CS_FLUSH
    cmp edi,2
    je .acquire
    mov eax,PM4_GCR_BAR_GFX12
.acquire:
    ACQUIRE eax
.program:
    cmp rsi,[rbp+GpuCtx.last_desc]
    jne .update
    cmp r9d,[rbp+GpuCtx.last_lds]
    je .args
.update:
    mov [rbp+GpuCtx.last_desc],rsi
    mov [rbp+GpuCtx.last_lds],r9d
    mov edi,[arena_count]
    lea rdx,[arena_base]
    lea r11,[arena_bytes]
.lookup:
    test edi,edi
    jz .direct
    dec edi
    mov rax,rsi
    sub rax,[rdx+rdi*8]
    cmp rax,[r11+rdi*8]
    jae .lookup
    add rax,[rbp+GpuCtx.code_va+rdi*8]
    jmp .entry
.direct:
    mov rax,rsi
.entry:
    add rax,[rsi+0x10]
    shr rax,8
    mov dword [rbx],0xC0027602
    mov dword [rbx+4],SH_COMPUTE_PGM_LO
    mov [rbx+8],rax
    mov eax,[rsi]
    cmp r9d,eax
    cmova eax,r9d
    add eax,511
    shr eax,9
    and eax,0x1ff
    shl eax,15
    mov edx,[rsi+0x34]
    and edx,~(0x1ff << 15)
    or edx,eax
    mov eax,[rsi+0x30]
    mov dword [rbx+16],0xC0027602
    mov dword [rbx+20],SH_COMPUTE_PGM_RSRC1
    mov [rbx+24],eax
    mov [rbx+28],edx
    add rbx,32
    add r10,8
.args:
    mov dword [rbx],0xC0027602
    mov dword [rbx+4],SH_COMPUTE_USER_DATA_0
    mov [rbx+8],r12
    add rbx,16
    add r10,4
    cmp r8d,[rbp+GpuCtx.last_block]
    je .dispatch
    mov [rbp+GpuCtx.last_block],r8d
    mov dword [rbx],0xC0017602
    mov dword [rbx+4],SH_COMPUTE_NUM_THREAD_X
    mov [rbx+8],r8d
    add rbx,12
    add r10,3
.dispatch:
    mov dword [rbx],PM4_DISPATCH_DIRECT_SC
    mov [rbx+4],ecx
    mov dword [rbx+8],1
    mov dword [rbx+12],1
    mov dword [rbx+16],PM4_DISPATCH_INIT_WAVE32
    add r10,5
    mov [rbp+GpuCtx.wptr],r10
    inc dword [rbp+GpuCtx.queued]
    mov eax,[rbp+GpuCtx.queued]
    test eax,63
    jz .kick
    cmp eax,16
    jne .ok
.kick:
    call kick_context
.ok:
    xor eax,eax
    jmp .out
.bad_dispatch:
    mov dword [rbp+GpuCtx.failed],1
.fail:
    mov rax,-1
.out:
    pop r12
    pop rbx
    pop rbp
    ret

invalid_request:
    mov rax,-1
    ret

kfd_mgpu_kick:
    cmp edi,[gpu_count]
    jae invalid_request
    push rbp
    GET_CTX rbp,edi
    call kick_context
    pop rbp
    ret

kick_context:
    mov r10,[rbp+GpuCtx.wptr]
    mov rax,[rbp+GpuCtx.ring]
    sfence
    mov [rax+WPTR_OFFSET],r10
    mov [rbp+GpuCtx.published],r10
    sfence
    mov rax,[rbp+GpuCtx.doorbell]
    mov [rax],r10
    sfence
    ret

kfd_mgpu_kick_all:
    mov ecx,[gpu_count]
    test ecx,ecx
    jz .done
    lea rdi,[contexts]
    mov rsi,rdi
    sfence
.publish:
    mov r10,[rdi+GpuCtx.wptr]
    cmp r10,[rdi+GpuCtx.published]
    je .next
    mov rax,[rdi+GpuCtx.ring]
    mov [rax+WPTR_OFFSET],r10
.next:
    add rdi,GpuCtx_size
    dec ecx
    jnz .publish
    sfence
.ring:
    mov r10,[rsi+GpuCtx.wptr]
    cmp r10,[rsi+GpuCtx.published]
    je .skip
    mov [rsi+GpuCtx.published],r10
    mov rax,[rsi+GpuCtx.doorbell]
    mov [rax],r10
.skip:
    add rsi,GpuCtx_size
    cmp rsi,rdi
    jb .ring
    sfence
.done:
    ret

kfd_mgpu_sync:
    cmp edi,[gpu_count]
    jae invalid_request
    lea esi,[rdi+1]
    jmp sync_range
kfd_mgpu_sync_all:
    xor edi,edi
    mov esi,[gpu_count]
    test esi,esi
    jz invalid_request
sync_range:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    GET_CTX r12,edi
    GET_CTX r13,esi
    mov rbp,r12
.emit:
    call reserve_ring
    jc .fail
    CS_FLUSH
    mov dword [rbx],PM4_RELEASE_MEM_HDR
    mov dword [rbx+4],PM4_RELEASE_MEM_DW1
    mov dword [rbx+8],PM4_RELEASE_MEM_DW2
    mov rax,[rbp+GpuCtx.ring]
    add rax,FENCE_OFFSET
    mov [rbx+12],rax
    inc qword [rbp+GpuCtx.fence_seq]
    mov rax,[rbp+GpuCtx.fence_seq]
    mov [rbx+20],rax
    mov dword [rbx+28],0
    add r10,8
    mov [rbp+GpuCtx.wptr],r10
    add rbp,GpuCtx_size
    cmp rbp,r13
    jb .emit

    mov rbp,r12
    lea rax,[r12+GpuCtx_size]
    cmp rax,r13
    jne .all
    call kick_context
    jmp .start
.all:
    call kfd_mgpu_kick_all
.start:
    call deadline
    mov r14,rax
    xor ebx,ebx
.poll:
    mov rbp,r12
    xor r9d,r9d
.scan:
    mov rax,[rbp+GpuCtx.ring]
    mov rdx,[rbp+GpuCtx.fence_seq]
    cmp [rax+FENCE_OFFSET],rdx
    cmovb r9,rbp
    add rbp,GpuCtx_size
    cmp rbp,r13
    jb .scan
    test r9,r9
    jz .complete
    pause
    inc ebx
    test ebx,4095
    jnz .poll
    call monotonic_ns
    cmp rax,r14
    jb .poll
    mov rbp,r9
    lea rsi,[m_sync_timeout]
    call latch_timeout
.fail:
    mov rax,-1
    jmp .out
.complete:
    lfence
.reset:
    mov dword [r12+GpuCtx.queued],0
    add r12,GpuCtx_size
    cmp r12,r13
    jb .reset
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

kfd_mgpu_upload:
    xchg rsi,rdx
    xor r8d,r8d
    jmp transfer
kfd_mgpu_download:
    mov r8d,1
transfer:
    cmp edi,[gpu_count]
    jae invalid_request
    test rcx,rcx
    jz .empty
    test rsi,rsi
    jz invalid_request
    test rdx,rdx
    jz invalid_request
    mov rax,rsi
    add rax,rcx
    jc invalid_request
    mov rax,rdx
    add rax,rcx
    jc invalid_request
    mov rax,rdx
    or rax,rcx
    test al,3
    jnz invalid_request
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    GET_CTX rbp,edi
    mov r12,rsi
    mov r13,rdx
    mov r14,rcx
    mov r15d,r8d
    cmp dword [rbp+GpuCtx.failed],0
    jne .fail
    cmp dword [rbp+GpuCtx.queued],0
    je .chunk
    call kfd_mgpu_sync
    test rax,rax
    js .fail
.chunk:
    mov ecx,STAGE_BYTES
    cmp r14,rcx
    cmovb rcx,r14
    mov [rsp],rcx
    test r15d,r15d
    jnz .dma
    mov rdi,[rbp+GpuCtx.ring]
    add rdi,STAGE_OFFSET
    mov rsi,r12
    rep movsb
.dma:
    call reserve_ring
    jc .fail
    ACQUIRE PM4_GCR_SYS_GFX12
    mov rax,[rbp+GpuCtx.ring]
    add rax,STAGE_OFFSET
    mov rdx,r13
    test r15d,r15d
    jz .emit
    xchg rax,rdx
.emit:
    mov dword [rbx],PM4_MGPU_DMA_DATA_HDR
    mov dword [rbx+4],PM4_MGPU_DMA_SYNC_L2
    mov [rbx+8],rax
    mov [rbx+16],rdx
    mov eax,[rsp]
    mov [rbx+24],eax
    add r10,7
    mov [rbp+GpuCtx.wptr],r10
    mov edi,[rbp+GpuCtx.rank]
    call kfd_mgpu_sync
    test rax,rax
    js .fail
    test r15d,r15d
    jz .advance
    mov rdi,r12
    mov rsi,[rbp+GpuCtx.ring]
    add rsi,STAGE_OFFSET
    mov rcx,[rsp]
    rep movsb
.advance:
    mov rax,[rsp]
    add r12,rax
    add r13,rax
    sub r14,rax
    jnz .chunk
    xor eax,eax
    jmp .out
.fail:
    mov rax,-1
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.empty:
    xor eax,eax
    ret

kfd_mgpu_load_code:
    cmp dword [gpu_count],0
    je invalid_request
    cmp dword [arena_count],MAX_ARENAS
    jae invalid_request
    test rdi,rdi
    jz invalid_request
    test dil,255
    jnz invalid_request
    test sil,3
    jnz invalid_request
    cmp rsi,256
    jb invalid_request
    mov rax,rdi
    add rax,rsi
    jc invalid_request
    mov rax,rsi
    add rax,4096
    jc invalid_request
    lea rcx,[contexts]
    mov edx,[gpu_count]
.preflight:
    cmp dword [rcx+GpuCtx.failed],0
    jne invalid_request
    add rcx,GpuCtx_size
    dec edx
    jnz .preflight
    push rbp
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,[arena_count]
    xor ebx,ebx
    lea rbp,[contexts]
.replicate:
    mov edi,ebx
    lea rsi,[r13+4096]
    mov edx,KFD_ALLOC_VRAM | KFD_MEM_EXECUTABLE
    mov r8d,1
    call allocate
    test rax,rax
    jz .rollback
    mov [rbp+GpuCtx.code_va+r14*8],rax
    mov edi,ebx
    mov rsi,rax
    mov rdx,r12
    mov rcx,r13
    call kfd_mgpu_upload
    test rax,rax
    js .fail
    mov qword [rbp+GpuCtx.last_desc],0
    add rbp,GpuCtx_size
    inc ebx
    cmp ebx,[gpu_count]
    jb .replicate
    lea rax,[arena_base]
    mov [rax+r14*8],r12
    lea rax,[arena_bytes]
    mov [rax+r14*8],r13
    inc dword [arena_count]
    xor eax,eax
    jmp .out
.rollback:
    lea rax,[contexts]
    cmp rbp,rax
    je .fail
    sub rbp,GpuCtx_size
    mov rax,[rbp+GpuCtx.code_va+r14*8]
    mov [rbp+GpuCtx.cursor],rax
    call release_last
    jmp .rollback
.fail:
    mov rax,-1
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
