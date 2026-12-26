; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1100/runtime/kfd.asm - Plasm host runtime for RDNA3 dGPUs (gfx1100, gfx1101, gfx1102).
;
; Same engine ABI as arch/gfx1201. Select the first accessible gfx11.0 node, or restrict the
; scan to PLASM_KFD_NODE=<topology index>. PLASM_RENDER_NODE=<path> overrides its render path.
; Read the queue sizes from KFD topology, or derive them with KFD's formula on drivers that don't
; export them. PUBLIC VRAM is CPU-visible through the large BAR; allocations that don't fit
; spill to host GTT at the same CPU/GPU virtual address, whole weight chunks first so that the
; buffers allocated after them stay in VRAM (kfd_alloc). Linux citations: a05103f5.
;
; Direct PM4 compute queue (KFD_QUEUE_TYPE_COMPUTE = 0), zero libc, raw syscalls.
;
; Exports (exact ABI preserved):
;   kfd_init() -> rax (0 on success, <0 negative stage code on error)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
;   kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;               edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
;   kfd_kick() -> void
;   kfd_sync() -> rax (0 ok, -1 timeout)
;   kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;                edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
;   kfd_fini() -> void
;   kfd_print_str(rdi = zstr) -> void
;   kfd_print_hex64(rdi = val) -> void
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define KFD_RING_SIZE       0x80000             ; 512 KiB = 131,072 dwords
%define KFD_RING_DWORDS     (KFD_RING_SIZE / 4) ; 131,072 dwords
%define KFD_RING_MASK_DW    (KFD_RING_DWORDS - 1)
%define KFD_CWSR_WINDOW     0x04000000          ; VA only; a 96-CU Navi 31 needs over 44 MiB
%define KFD_DOORBELL_SLICE  0x2000              ; kfd_doorbell_mmap requires exactly this size (kfd_doorbell.c:116)
%define PROPS_MAX           8192
%define ENV_MAX             131072
%define DEBUGGER_BYTES_PER_WAVE 32              ; kfd_queue.c:426-427
%define WAVES_PER_CU_GFX11  32                  ; kfd_queue.c:482-490

; KFD_ENSURE_QUEUE: the lazy queue start at every GPU entry point (state 0 -> kfd_queue_start).
; State 1 (created by an explicit kfd_queue_create, P1 diagnostic) is left to its caller.
%macro KFD_ENSURE_QUEUE 0
    cmp dword [q_state],0
    jne %%up
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    push r10
    push r11
    call kfd_queue_start
    pop r11
    pop r10
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
%%up:
%endmacro

section .rodata
p_kfd:          db '/dev/kfd',0
p_environ:      db '/proc/self/environ',0
p_nodes:        db '/sys/class/kfd/kfd/topology/nodes/',0
s_gpu_id:       db '/gpu_id',0
s_props:        db '/properties',0
p_render_pfx:   db '/dev/dri/renderD',0
k_env_kfd_node: db 'PLASM_KFD_NODE=',0
k_env_render_node: db 'PLASM_RENDER_NODE=',0
k_gfxv:         db 'gfx_target_version',0
k_render:       db 'drm_render_minor',0
k_cwsr:         db 'cwsr_size',0
k_ctl:          db 'ctl_stack_size',0
k_simd:         db 'simd_count',0
k_simd_cu:      db 'simd_per_cu',0
k_xcc:          db 'num_xcc',0
m_gtt:          db 'KFD: VRAM is short; trying GTT',10
m_gtt_len       equ $ - m_gtt
m_qfail:        db 'KFD QUEUE START FAILED stage=',0
m_qnl:          db 10,0
m_stmo:         db 'KFD SYNC TIMEOUT rptr wptr fence expected:',0
m_sp:           db ' ',0

section .bss align=16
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
doorbell_raw:   resq 1          ; CREATE_QUEUE doorbell_offset as returned
rt_enable_ret:  resq 1          ; AMDKFD_IOC_RUNTIME_ENABLE result
wptr_val:       resq 1          ; monotonic 64-bit dword write pointer
fence_seq:      resq 1          ; monotonic 64-bit RELEASE_MEM fence counter
last_desc_va:   resq 1          ; SH reg cache: last kernel descriptor VA
last_lds_bytes: resd 1          ; SH reg cache: last dynamic LDS bytes
last_block_x:   resd 1          ; SH reg cache: last COMPUTE_NUM_THREAD_X
queued_disps:   resd 1          ; dispatches queued since last kfd_sync
q_state:        resd 1          ; 0 = no queue yet, 1 = created (not verified), 2 = started (first fence seen)
gtt_warned:     resd 1

node_idx:       resd 1
gfx_ver:        resd 1
cwsr_size:      resd 1          ; ctx_save_restore_size passed to CREATE_QUEUE (node cwsr_size)
ctl_stack_sz:   resd 1          ; node ctl_stack_size
dbg_size:       resd 1          ; debug_memory_size per XCC
num_xcc:        resd 1
cwsr_total:     resq 1          ; BO size = align4k((cwsr_size + dbg_size) * num_xcc)

h_ring:         resq 1
h_eop:          resq 1
h_ptrs:         resq 1
h_sig:          resq 1
h_cwsr:         resq 1

ioc_buf:        resb 128
hex_buf:        resb 32
dec_tmp:        resb 16
path_buf:       resb 128
props_buf:      resb PROPS_MAX
env_buf:        resb ENV_MAX + 1

section .text
global kfd_init
global kfd_queue_start
global kfd_queue_create
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_print_str
global kfd_print_hex64
; diagnostics for the P1 test (data symbols, read-only use)
global gpu_id
global gfx_ver
global cwsr_size
global ctl_stack_sz
global dbg_size
global cwsr_total
global queue_id
global doorbell_raw
global va_ring
global va_ptrs
global va_sig
global kfd_emit_raw
global kfd_clock_probe
global rt_enable_ret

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
    syscall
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

; parse_u32(rdi = ascii) -> eax, rdi at first non-digit or overflowing digit
parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    mov edx,eax
    cmp rdx,rax
    jne .done
    inc rdi
    jmp .lp
.done:
    ret

; emit_u32_dec(eax = value, rdi = dst) -> rdi advanced past the digits (no NUL)
; clobbers rax, rcx, rdx, r8
emit_u32_dec:
    lea r8,[dec_tmp+15]
    mov ecx,10
.lp:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [r8],dl
    dec r8
    test eax,eax
    jnz .lp
    inc r8
.cp:
    mov al,[r8]
    mov [rdi],al
    inc rdi
    inc r8
    lea rax,[dec_tmp+16]
    cmp r8,rax
    jb .cp
    ret

; build_node_path(edi = node, rsi = suffix zstr) -> path_buf = nodes/<node><suffix>
build_node_path:
    mov eax,edi
    lea rdi,[path_buf]
    lea rcx,[p_nodes]
.c1:
    mov dl,[rcx]
    test dl,dl
    jz .num
    mov [rdi],dl
    inc rcx
    inc rdi
    jmp .c1
.num:
    push rsi
    call emit_u32_dec
    pop rsi
.c2:
    mov dl,[rsi]
    mov [rdi],dl
    inc rsi
    inc rdi
    test dl,dl
    jnz .c2
    ret

; read_file(rdi = sysfs path) -> rax = bytes read into props_buf
read_file:
    lea rsi,[props_buf]
    mov edx,PROPS_MAX-1
; kfd_read_file(rdi = path, rsi = dst, edx = max_len) -> bytes read, NUL-terminated, or -errno
kfd_read_file:
    push rbx
    mov rbx,rsi
    mov r8d,edx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .ret
    mov rdi,rax
    mov rsi,rbx
    mov edx,r8d
.read:
    mov eax,SYS_read
    syscall
    test rax,rax
    js .close
    jz .done
    add rsi,rax
    sub edx,eax
    jnz .read
.done:
    mov byte [rsi],0
    mov rax,rsi
    sub rax,rbx
.close:
    push rax
    mov eax,SYS_close
    syscall
    pop rax
.ret:
    pop rbx
    ret

; kfd_find_env(rdi = buf, rsi = buf_len, rdx = key_with_eq) -> rax (ptr to val or 0)
kfd_find_env:
    lea r8,[rdi+rsi]
.entry:
    cmp rdi,r8
    jae .not_found
    mov r9,rdi
    mov r10,rdx
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp byte [r9],0
    je .not_found
    mov rax,r9
    ret
.next_entry:
    cmp byte [rdi],0
    lea rdi,[rdi+1]
    jne .next_entry
    jmp .entry
.not_found:
    xor eax,eax
    ret

; find_prop(rsi = key zstr) -> rax = value of the line "key value" in props_buf, -1 if absent
find_prop:
    lea rdi,[props_buf]
.line:
    cmp byte [rdi],0
    je .miss
    mov rcx,rsi
    mov rdx,rdi
.cmp:
    mov al,[rcx]
    test al,al
    jz .keyend
    cmp al,[rdx]
    jne .next
    inc rcx
    inc rdx
    jmp .cmp
.keyend:
    cmp byte [rdx],' '
    jne .next
    inc rdx
    xor eax,eax
.dig:
    movzx ecx,byte [rdx]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc rdx
    jmp .dig
.done:
    ret
.next:
    mov al,[rdi]
    test al,al
    jz .miss
    inc rdi
    cmp al,10
    jne .next
    jmp .line
.miss:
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
    syscall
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
    syscall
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
    syscall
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

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, negative stage code on failure)
; ----------------------------------------------------------------------------
kfd_init:
    push rbx
    push r12
    push r13

    ; 1. Like arch/gfx1201, read both overrides from the initial environment. Never
    ; silently discard a selection at the end of a truncated environment.
    lea rdi,[p_environ]
    lea rsi,[env_buf]
    mov edx,ENV_MAX
    call kfd_read_file
    cmp rax,ENV_MAX
    jae .e1                     ; read error or truncated
    mov r12,rax
    lea rdi,[env_buf]
    mov rsi,r12
    lea rdx,[k_env_render_node]
    call kfd_find_env
    mov rbx,rax
    lea rdi,[env_buf]
    mov rsi,r12
    lea rdx,[k_env_kfd_node]
    call kfd_find_env
    test rax,rax
    jz .scan_all
    mov rdi,rax
    call parse_u32
    cmp byte [rdi],0
    jne .e1
    mov r13d,eax                ; explicit node: no fallback
    mov r12d,eax
    jmp .node_lp
.scan_all:
    xor r13d,r13d
    mov r12d,63                 ; last node to probe
    jmp .node_lp
.node_next:
    cmp r13d,r12d
    jae .e1
    inc r13d
.node_lp:
    mov edi,r13d
    lea rsi,[s_gpu_id]
    call build_node_path
    lea rdi,[path_buf]
    call read_file
    test rax,rax
    jle .node_next              ; absent or inaccessible in this allocation
    lea rdi,[props_buf]
    call parse_u32
    test eax,eax
    jz .node_next               ; CPU
    mov [gpu_id],eax

    mov edi,r13d
    lea rsi,[s_props]
    call build_node_path
    lea rdi,[path_buf]
    call read_file
    test rax,rax
    jle .node_next
    lea rsi,[k_gfxv]
    call find_prop
    cmp rax,110000
    jb .node_next
    cmp rax,110099              ; gfx11.0 only
    ja .node_next
    mov [gfx_ver],eax

    ; A readable topology entry need not have an accessible render node.
    lea rsi,[k_render]
    call find_prop
    cmp rax,128
    jl .node_next
    mov rsi,rbx
    test rsi,rsi
    jnz .use_render
    lea rdi,[path_buf]
    lea rcx,[p_render_pfx]
.rp:
    mov dl,[rcx]
    test dl,dl
    jz .rn
    mov [rdi],dl
    inc rcx
    inc rdi
    jmp .rp
.rn:
    call emit_u32_dec
    mov byte [rdi],0
    lea rsi,[path_buf]
.use_render:
    mov edi,AT_FDCWD
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    jns .node_found
    test rbx,rbx
    jnz .e3                     ; explicit render path failed
    jmp .node_next
.node_found:
    mov [fd_drm],eax
    mov [node_idx],r13d

    ; 2. Queue sizes per XCC (kfd_queue.c:304-331,520-539).
    lea rsi,[k_xcc]
    call find_prop
    cmp rax,0
    jg .xcc_ok
    mov eax,1
.xcc_ok:
    mov [num_xcc],eax
    ; cu_num = simd_count / simd_per_cu / num_xcc ; dbg = align(cu_num*32*32, 64)
    lea rsi,[k_simd_cu]
    call find_prop
    cmp rax,0
    jle .e13
    mov r12,rax
    lea rsi,[k_simd]
    call find_prop
    cmp rax,0
    jle .e13
    xor edx,edx
    div r12
    xor edx,edx
    mov ecx,[num_xcc]
    div rcx
    test rax,rax
    jz .e13
    mov r12,rax                 ; CU count per XCC
    imul rax,rax,WAVES_PER_CU_GFX11 * DEBUGGER_BYTES_PER_WAVE
    add rax,63
    and rax,-64
    mov [dbg_size],eax

    ; DKMS 6.16.13 checks these sizes but does not expose them in sysfs.
    ; Use the node values when present (kfd_topology.c:493-496), else reproduce
    ; kfd_queue.c:426-506,520-539 (ROCr 7.2 libhsakmt/queues.c:107-124,324-348).
    lea rsi,[k_ctl]
    call find_prop
    test rax,rax
    jg .have_ctl
    imul eax,r12d,WAVES_PER_CU_GFX11 * 12
    add eax,40 + 8 + 4095       ; header + control stack, page aligned (no gfx10 cap)
    and eax,-4096
.have_ctl:
    mov [ctl_stack_sz],eax
    lea rsi,[k_cwsr]
    call find_prop
    test rax,rax
    jg .have_cwsr
    mov eax,0x40000             ; VGPR bytes per CU (Navi 33)
    cmp dword [gfx_ver],110001
    ja .wg_size
    mov eax,0x60000             ; Navi 31 / 32
.wg_size:
    add eax,0x4000 + 0x10000 + 0x1000   ; SGPR + LDS + HW registers
    imul eax,r12d
    add eax,[ctl_stack_sz]
.have_cwsr:
    mov [cwsr_size],eax
    mov eax,[dbg_size]
    mov ecx,[cwsr_size]
    add rax,rcx
    mov ecx,[num_xcc]
    imul rax,rcx
    add rax,4095
    and rax,-4096
    mov [cwsr_total],rax
    cmp rax,KFD_CWSR_WINDOW
    ja .e14

    ; 3. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[fd_drm]
    mov [rdx+0],eax
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e4

    ; 4b. AMDKFD_IOC_RUNTIME_ENABLE (_IOWR('K', 0x25, 16 B) = 0xC0104B25; kfd_ioctl.h:1076-1080,
    ;     1704-1705), as ROCr does before it creates any queue (hsaKmtRuntimeEnable). With MES it
    ;     makes KFD call SET_SHADER_DEBUGGER, which "clears any stale process context data saved
    ;     in MES" (kfd_chardev.c:2980). mode_mask = ENABLE only (no TTMP setup).
    ;     Result kept in rt_enable_ret; a failure is not fatal here (P1 reports it).
    lea rdx,[ioc_buf]
    xor eax,eax
    mov [rdx+0],rax             ; r_debug = NULL
    mov dword [rdx+8],1         ; KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK
    mov dword [rdx+12],0
    mov edi,[fd_kfd]
    mov esi,0xC0104B25
    mov eax,SYS_ioctl
    syscall
    mov [rt_enable_ret],rax

    ; 5. Assign fixed internal VAs inside GPUVM aperture
    mov rax,0x0000001000000000
    mov [gpuvm_base],rax
    mov [va_ring],rax           ; +0x00000000 : 512 KiB PM4 ring
    add rax,0x00100000
    mov [va_eop],rax            ; +0x00100000 : 4 KiB EOP in VRAM
    add rax,0x00100000
    mov [va_ptrs],rax           ; +0x00200000 : 4 KiB dedicated wptr/rptr BO
    add rax,0x00100000
    mov [va_sig],rax            ; +0x00300000 : 4 KiB completion signal BO
    add rax,0x00100000
    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer
    add rax,KFD_CWSR_WINDOW
    mov [va_cursor],rax         ; user bump allocator base
    mov dword [q_state],0

    ; The compute queue is NOT created here. Queue-start rule: the queue and its memory are created on
    ; the first GPU use (kfd_enqueue / kfd_kick / kfd_sync -> kfd_queue_start), after the process's
    ; long-lived allocations and uploads, and the start is verified by a real fence.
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
.e13: mov rax,-13               ; invalid CU topology
      jmp .ret
.e14: mov rax,-14               ; CWSR BO larger than its VA window
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_queue_start() -> rax = 0, or the process exits with status 3.
; The one owner of queue start: creates the queue (kfd_queue_create) and verifies it with one fence
; (kfd_sync). Called by kfd_enqueue, kfd_kick and kfd_sync when no queue exists yet.
; As on gfx1151, a CPF permission fault on the write-pointer page can stall the first fence.
; The cause is unknown; this was also seen on an RX 7800 XT with iommu=pt. A failed start prints
; "KFD QUEUE START FAILED stage=<hex>" and exits 3 before any dispatch. The caller can restart the process.
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_queue_start:
    cmp dword [q_state],2
    je .ok
    call kfd_queue_create
    test rax,rax
    js .fail
    mov dword [q_state],2
    call kfd_sync               ; fence-only batch: init packets + RELEASE_MEM; must complete
    test rax,rax
    js .fail
.ok:
    xor eax,eax
    ret
.fail:
    push rax
    lea rdi,[m_qfail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_qnl]
    call kfd_print_str
    mov edi,3
    mov eax,231                 ; exit_group
    syscall

; ----------------------------------------------------------------------------
; kfd_queue_create() -> rax (0 ok, negative stage code): allocate the queue memory, CREATE_QUEUE, map
; the doorbell, write the init packets (not kicked). Engines never call this directly; kfd_queue_start
; does. The P1 diagnostic calls it to kick the first packets itself (state 1: the lazy start is off).
; ----------------------------------------------------------------------------
kfd_queue_create:
    push rbx
    push r12
    push r13
    cmp dword [q_state],0
    jne .done0

    ; 6. Allocate PM4 ring (512 KiB, executable coherent GTT)
    mov rdi,[va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ring]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e6

    ; 7. Allocate 4 KiB EOP buffer in VRAM (kfd_queue.c:541-546)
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

    ; 9. CPU-mapped, executable host memory for CWSR (ROCr 7.2 libhsakmt/queues.c:564-572,610-619).
    mov rdi,[va_cwsr]
    mov rsi,[cwsr_total]
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e9
    ; HsaUserContextSaveAreaHeader (ROCr 7.2 hsakmttypes.h:704-740, 40 bytes), one XCC:
    ;   +16 DebugOffset = ctx_save_restore_size, +20 DebugSize = debug_memory_size * num_xcc,
    ;   +24 ErrorReason = NULL, +32 ErrorEventId = 0 (fill_cwsr_header, queues.c:511-526)
    mov rdi,[va_cwsr]
    xor eax,eax
    mov ecx,8
    rep stosq
    mov rdi,[va_cwsr]
    mov eax,[cwsr_size]
    mov [rdi+16],eax
    mov eax,[dbg_size]
    imul eax,[num_xcc]
    mov [rdi+20],eax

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
    mov qword [fence_seq],0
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
    mov eax,[cwsr_size]
    mov [rdx+80],eax            ; ctx_save_restore_size = node cwsr_size
    mov eax,[ctl_stack_sz]
    mov [rdx+84],eax            ; ctl_stack_size must equal the node value

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e10

    mov eax,[ioc_buf+52]
    mov [queue_id],eax

    ; 11. Map the process doorbell slice. On SOC15 parts KFD returns the mmap cookie OR'ed with the
    ;     queue's byte offset inside the 8 KiB slice (kfd_chardev.c:455-461). Split it with the
    ;     slice mask as ROCr does (1024 doorbells x 8 B, libhsakmt/queues.c:40-42,769-775).
    mov r12,[ioc_buf+24]
    mov [doorbell_raw],r12
    mov r9,r12
    and r9,-KFD_DOORBELL_SLICE
    and r12,KFD_DOORBELL_SLICE - 1

    xor edi,edi
    mov rsi,KFD_DOORBELL_SLICE
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .e11
    add rax,r12
    mov [doorbell_ptr],rax

    ; 12. Emit invariant SH compute registers ONCE at init (SET_SH_REG, nvd.h:48-52,525-531).
    ;     PGM_RSRC3=INST_PREF_SIZE(1) (gc_11_0_0_sh_mask.h:14822-14826), TMPRING_SIZE=0, RESTART_X/Y/Z=0,
    ;      RESOURCE_LIMITS=0, START_X/Y/Z=0, NUM_THREAD_X/Y/Z=0,1,1,
    ;      PIPELINESTAT_ENABLE=0, PERFCOUNT_ENABLE=0: regs 0x1BA4-0x1BAB, gc_11_0_0_offset.h:3938-3953.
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
    mov dword [q_state],1
.done0:
    xor eax,eax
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
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
; ----------------------------------------------------------------------------
kfd_alloc:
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

    mov qword [rsp],0
    mov qword [rsp+8],0         ; the VRAM request of a chunk placed in GTT below

    ; A coherent GTT buffer is the arena the host fills and every kernel's first scalar loads read:
    ; its kernargs. On a dGPU those loads cross PCIe. Uncached PUBLIC VRAM is as coherent (MTYPE_UC
    ; either way, gmc_v11_0.c:513-516) and the host writes it through the write-combined BAR,
    ; flushed by the sfence that precedes every wptr update. Without VRAM, .gtt restores it.
    cmp r13d,KFD_ALLOC_GTT_COHERENT
    jne .placed
    mov r13d,KFD_ALLOC_VRAM_COHERENT
.placed:

    ; A GPU read of GTT crosses PCIe. On a board smaller than the engine the
    ; allocations that would fail are the last ones, and an engine allocates its bulk data, in whole
    ; KFD_BULK_BO_SIZE chunks, before the buffers every decode step reads in full (repacked weights,
    ; routers). So such a chunk goes to GTT as soon as it would cut into KFD_VRAM_RESERVE. That is
    ; a heuristic: it leaves the reserve to whatever is allocated next. AVAILABLE_MEMORY is KFD's
    ; own accounting (kfd_chardev.c:1108-1128, amdgpu_amdkfd_gpuvm.c:1725-1736); without the
    ; query (KFD < 1.9, kfd_ioctl.h:37) nothing changes.
    test r13d,KFD_MEM_VRAM
    jz .try
    test r12,KFD_BULK_BO_SIZE - 1
    jnz .try
    lea rdx,[ioc_buf]
    mov qword [rdx+0],0         ; available (out)
    mov eax,[gpu_id]
    mov [rdx+8],rax             ; gpu_id, pad = 0
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_AVAILABLE_MEMORY
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .try
    mov rax,r12
    add rax,KFD_VRAM_RESERVE
    cmp [ioc_buf],rax
    jae .try
    mov [rsp+8],r13
    jmp .gtt
.try:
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
    jns .ok

    ; Retry only a failed ALLOC ioctl, not a later mmap or GPU map failure: a live
    ; handle contains the nonzero GPU ID (kfd_priv.h:758-762). Keep the same VA/size.
    cmp qword [rsp],0
    jne .fail
    ; GTT refused a chunk that was placed there above: go back to its VRAM request, once.
    mov rax,[rsp+8]
    test rax,rax
    jz .no_vram
    mov qword [rsp+8],0
    mov r13d,eax
    jmp .try
.no_vram:
    test r13d,KFD_MEM_VRAM
    jz .fail
.gtt:
    ; GTT uses the same DRM mmap_offset (amdgpu_amdkfd_gpuvm.c:1778-1780,1855,1905-1906;
    ; kfd_chardev.c:1196-1200,1258-1259). Cached host pages are snooped (amdgpu_ttm.c:
    ; 1219-1222,1454-1461); SYS acquire and RELEASE_MEM bracket CPU/GPU ownership changes.
    ; COHERENT would force UC on gfx11 (gmc_v11_0.c:483-488,513-516), not needed for these BOs.
    and r13d,~(KFD_MEM_VRAM | KFD_MEM_NO_SUBSTITUTE)
    or r13d,KFD_MEM_GTT
    cmp dword [gtt_warned],0
    jne .try
    mov dword [gtt_warned],1
    mov edi,2                   ; stderr, not the engine's stdout protocol
    lea rsi,[m_gtt]
    mov edx,m_gtt_len
    mov eax,SYS_write
    syscall
    jmp .try

.ok:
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
; ----------------------------------------------------------------------------
kfd_dispatch:
    mov r9d,2
    call kfd_enqueue
    jmp kfd_sync

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;             edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
; Direct PM4 compute dispatch into 512 KiB ring with SH register caching.
;   barrier_flag:
;     0 = NOBAR (zero flush/acquire)
;     1 = BAR   (CS_PARTIAL_FLUSH + ACQUIRE_MEM GL1|GLV|GLK)
;     2 = SYS   (ACQUIRE_MEM +GL2_WB|GL2_INV|GLI_INV; also used on queued_disps==0)
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_enqueue:
    KFD_ENSURE_QUEUE
    push rbx
    push rbp
    push r12

    mov r12d,edx                ; save grid_x

    ; Ring wrap guard: ensure >= 64 contiguous dwords before ring end
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    cmp eax,(KFD_RING_DWORDS - 64)
    jbe .ring_ok
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax                ; remaining dwords to end of ring
    add r10,r11
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
.pad_lp:
    mov dword [rbx],PM4_NOP_1DW
    add rbx,4
    dec r11d
    jnz .pad_lp
    xor eax,eax
.ring_ok:
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]       ; rbx = current PM4 ring write ptr
    xor ebp,ebp                 ; ebp = dwords emitted

    ; Barrier / Acquire logic
    cmp dword [queued_disps],0
    je .emit_sys_acq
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

    ; code_va = rdi + [rdi + 0x10] (kernel_code_entry_byte_offset)
    mov rax,[rdi + 0x10]
    add rax,rdi
    shr rax,8
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_LO
    mov dword [rbx + rbp*4 +  8], eax
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    ; Patch only LDS_SIZE; keep the descriptor's padded USER_SGPR count (gc_11_0_0_sh_mask.h:14695-14703).
    mov eax,[rdi + 0x00]        ; static group_segment_fixed_size
    cmp r8d,eax
    cmova eax,r8d
    add eax,511
    shr eax,9
    and eax,0x1FF
    shl eax,15
    mov r11d,[rdi + 0x34]       ; compute_pgm_rsrc2
    and r11d,~(0x1FF << 15)
    or r11d,eax
    mov eax,[rdi + 0x30]        ; compute_pgm_rsrc1
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC1
    mov dword [rbx + rbp*4 +  8], eax
    mov dword [rbx + rbp*4 + 12], r11d
    add ebp,4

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
.no_kick:

    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_emit_raw(rdi = src dwords, esi = count, 1..60) -> void
; Diagnostic only (P1): appends raw PM4 dwords at wptr, with the same wrap padding as
; kfd_enqueue. No kick, no cache action. The engines never call it.
; ----------------------------------------------------------------------------
kfd_emit_raw:
    push rbx
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    cmp eax,(KFD_RING_DWORDS - 64)
    jbe .ring_ok
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax
    add r10,r11
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
.pad_lp:
    mov dword [rbx],PM4_NOP_1DW
    add rbx,4
    dec r11d
    jnz .pad_lp
    xor eax,eax
.ring_ok:
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
    xor ecx,ecx
.cp:
    cmp ecx,esi
    jae .done
    mov edx,[rdi + rcx*4]
    mov [rbx + rcx*4],edx
    inc ecx
    jmp .cp
.done:
    mov eax,esi
    add r10,rax
    mov [wptr_val],r10
    pop rbx
    ret

; kfd_clock_probe() -> rax = ioctl result. Diagnostic only (P1).
; AMDKFD_IOC_GET_CLOCK_COUNTERS = _IOWR('K', 0x05, 40-byte args) = 0xC0284B05; gpu_id at +32.
kfd_clock_probe:
    lea rdx,[ioc_buf]
    xor eax,eax
    mov [rdx+0],rax
    mov [rdx+8],rax
    mov [rdx+16],rax
    mov [rdx+24],rax
    mov [rdx+32],rax
    mov eax,[gpu_id]
    mov [rdx+32],eax
    mov edi,[fd_kfd]
    mov esi,0xC0284B05
    mov eax,SYS_ioctl
    syscall
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void
; Publishes wptr_val (dwords) and rings BAR2 doorbell without waiting.
; ----------------------------------------------------------------------------
kfd_kick:
    KFD_ENSURE_QUEUE
    mov r10,[wptr_val]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout)
; Appends CS_PARTIAL_FLUSH + RELEASE_MEM (64-bit monotonic fence_seq write to
; va_sig in coherent GTT), publishes wptr & rings BAR2 doorbell, spins until
; [va_sig] >= fence_seq, and resets queued_disps = 0.
; ----------------------------------------------------------------------------
kfd_sync:
    KFD_ENSURE_QUEUE
    push rbx
    push r12

    mov r12,[fence_seq]
    inc r12
    mov [fence_seq],r12

    ; Ring wrap guard (need 10 dwords)
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    cmp eax,(KFD_RING_DWORDS - 64)
    jbe .ring_ok
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax
    add r10,r11
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
.pad_lp:
    mov dword [rbx],PM4_NOP_1DW
    add rbx,4
    dec r11d
    jnz .pad_lp
    xor eax,eax
.ring_ok:
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]

    ; CS_PARTIAL_FLUSH (2 dw)
    mov dword [rbx + 0*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 1*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    ; RELEASE_MEM (8 dw): EOP_TS + GL2_WB|GLM_WB|GLM_INV + 64-bit immediate write to va_sig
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
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence

    mov rbx,[va_sig]
    mov rcx,500000000
.wait:
    cmp qword [rbx],r12
    jae .done
    test ecx,0xFFFFF
    jnz .no_reknock
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
.no_reknock:
    pause
    dec rcx
    jnz .wait
    ; Debug: one whole line "KFD SYNC TIMEOUT rptr wptr fence expected: <4 x hex>" (never glued to the
    ; caller's next line)
    lea rdi,[m_stmo]
    call kfd_print_str
    lea rdi,[m_sp]
    call kfd_print_str
    mov rax,[va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,[wptr_val]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,[rbx]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_hex64
    lea rdi,[m_qnl]
    call kfd_print_str
    mov rax,-1
    jmp .ret
.done:
    lfence
    mov dword [queued_disps],0
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    cmp dword [q_state],0
    je .no_queue
    lea rdx,[ioc_buf]
    mov eax,[queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall
.no_queue:
    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    mov edi,[fd_kfd]
    mov eax,SYS_close
    syscall
    ret
