; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1151/runtime/kfd.asm - host runtime of the gfx1151 (RDNA 3.5 APU) port of Plasm.
;
; Derived from Plasm arch/gfx1201/runtime/kfd.asm (45713d5). Same exported ABI, so the engines link
; unchanged. Changes for gfx1151 (Strix Halo APU, MES-scheduled, KFD ioctl 1.23):
;   1. The GPU node, render node, CWSR size and control-stack size come from KFD topology
;      (/sys/class/kfd/kfd/topology/nodes/N/{gpu_id,properties}), not from gfx1201 constants.
;      KFD rejects a queue whose ctl_stack_size differs from the node value or whose CWSR BO
;      size differs from align(cwsr_size + debug_memory_size, 4K) (kfd_queue.c:304-331).
;   2. The CWSR BO is host GTT, coherent, writable, executable, CPU-mapped, and carries the
;      HsaUserContextSaveAreaHeader that ROCr writes (libhsakmt queues.c fill_cwsr_header).
;   3. PM4 cache-control values are the gfx11 ones (kfd_consts.inc of the runtime): GL1_INV in
;      every acquire, GLM_WB|GLM_INV in RELEASE_MEM, plain CS_PARTIAL_FLUSH event dword.
;   4. VRAM allocations need no change: on an APU whose carve-out is smaller than GTT
;      (adev->apu_prefer_gtt, amdgpu_ttm.c:2246-2249) KFD places VRAM BOs in GTT
;      (amdgpu_amdkfd_gpuvm.c:1759-1766) and treats the device as large-BAR, so PUBLIC is
;      allowed (kfd_chardev.c:1088-1097, amdgpu_amdkfd.c:537-539).
;   The PM4 SH register offsets, packet headers and the dispatch path are unchanged: they are
;   the same on gfx11.5 and gfx12 (gc_11_5_0_offset.h vs gc_12_0_0_offset.h, nvd.h).
;   5. GPU VM faults of this process are reported through a KFD memory-exception event. A queue
;      start that faults fails in ~0.1 s with the fault address instead of spinning to the fence
;      timeout. Queue-start fault (Strix Halo, Linux 6.17/7.0, MES): on an idle GPU, CREATE_QUEUE
;      often faults (NotPresent) on the queue's wptr or ring page while MES maps the queue; KFD
;      then evicts the process's queues for good (rptr stays 0). Root cause not known (kernel/MES
;      side). WORKAROUND, two measured parts: a KFD process torn down just before the queue memory
;      is allocated (kfd_queue_create forks a helper that opens /dev/kfd and the render node, does
;      ACQUIRE_VM and exits), and starting the queue in kfd_init, before the large allocations.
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

; Opt-in per-kernel GPU time (-DKFD_KPROF, see kfd_kprof.inc); the hooks are empty otherwise.
%ifdef KFD_KPROF
%include "kfd_kprof.inc"
%else
%macro KPROF_ALLOC 0
%endmacro
%macro KPROF_MARK_BATCH 0
%endmacro
%macro KPROF_AFTER_DISPATCH 0
%endmacro
%macro KPROF_COLLECT 0
%endmacro
%macro KPROF_REPORT 0
%endmacro
%endif

%define KFD_RING_SIZE       0x80000             ; 512 KiB = 131,072 dwords
%define KFD_RING_DWORDS     (KFD_RING_SIZE / 4) ; 131,072 dwords
%define KFD_RING_MASK_DW    (KFD_RING_DWORDS - 1)
%define KFD_CWSR_WINDOW     0x02000000          ; VA window reserved for the CWSR BO
%define KFD_DOORBELL_SLICE  0x2000              ; kfd_doorbell_mmap requires exactly this size (kfd_doorbell.c:116)
%define PROPS_MAX           8192
%define DEBUGGER_BYTES_PER_WAVE 32              ; kfd_queue.c:427, libhsakmt queues.c:55
%define WAVES_PER_CU_GFX11  32                  ; kfd_queue.c get_num_waves: 100100 <= gfxv < 120500

; KFD_ENSURE_QUEUE: the lazy queue start at every GPU entry point (state 0 -> kfd_queue_start, which
; exits 3 on failure). kfd_init normally starts the queue (state 2), so this only fires for callers that
; set kfd_lazy_start = 1 before kfd_init (the P1 test). State 1 (an explicit kfd_queue_create, P1) is left
; to its caller.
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
p_nodes:        db '/sys/class/kfd/kfd/topology/nodes/',0
s_gpu_id:       db '/gpu_id',0
s_props:        db '/properties',0
p_render_pfx:   db '/dev/dri/renderD',0
k_gfxv:         db 'gfx_target_version',0
k_render:       db 'drm_render_minor',0
k_cwsr:         db 'cwsr_size',0
k_ctl:          db 'ctl_stack_size',0
k_simd:         db 'simd_count',0
k_simd_cu:      db 'simd_per_cu',0
k_xcc:          db 'num_xcc',0
m_qfail:        db 'KFD QUEUE START FAILED stage=',0
m_qnl:          db 10,0
m_stmo:         db 'KFD SYNC TIMEOUT rptr wptr fence expected:',0
m_sp:           db ' ',0
p_kfd_proc:     db '/sys/class/kfd/kfd/proc/',0
m_vmfault:      db 'KFD VM FAULT va:',0
m_noevent:      db 'KFD WARNING: no memory-exception event, GPU VM faults will not be reported',10,0
m_allocq0:      db 'KFD ERROR: kfd_alloc before the queue start (runtime note 5); allocation refused',10,0
m_h_fork:       db 'KFD start helper: fork failed; queue start continues without it',10,0
m_h_tmo:        db 'KFD start helper: no progress within 2 s (child killed); queue start continues',10,0
m_h_gone:       db 'KFD start helper: its KFD proc entry is still there after 2 s (child reaped); queue start continues',10,0
m_h_wait:       db 'KFD start helper: wait4 failed; using a fixed 20 ms wait',10,0
m_h_early:      db 'KFD start helper: child exited before stopping; using a fixed 20 ms wait',10,0
m_h_nosys:      db 'KFD start helper: its KFD proc entry is not visible (PID namespace?); fixed 20 ms wait',10,0
m_h_sysfs:      db 'KFD start helper: teardown poll failed; using a fixed 20 ms wait',10,0
ts_20ms:        dq 0, 20000000
ts_1ms:         dq 0, 1000000

section .data
kfd_lazy_start: dd 0            ; 1 (set by the caller before kfd_init): kfd_init does not start the queue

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
doorbell_raw:   resq 1
rt_enable_ret:  resq 1          ; AMDKFD_IOC_RUNTIME_ENABLE result          ; CREATE_QUEUE doorbell_offset as returned
wptr_val:       resq 1          ; monotonic 64-bit dword write pointer
fence_seq:      resq 1          ; monotonic 64-bit RELEASE_MEM fence counter
last_desc_va:   resq 1          ; SH reg cache: last kernel descriptor VA
last_lds_bytes: resd 1          ; SH reg cache: last dynamic LDS bytes
last_block_x:   resd 1          ; SH reg cache: last COMPUTE_NUM_THREAD_X
queued_disps:   resd 1          ; dispatches queued since last kfd_sync
q_state:        resd 1          ; 0 = no queue yet, 1 = created (not verified), 2 = started (first fence seen)
q_starting:     resd 1          ; 1 while kfd_queue_start waits for the start fence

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

sysfs_buf:      resb 64
ioc_buf:        resb 128
hex_buf:        resb 32
dec_tmp:        resb 16
path_buf:       resb 128
props_buf:      resb PROPS_MAX
render_path:    resb 64         ; /dev/dri/renderD<minor>, for the queue-start helper
mem_event_id:   resd 1          ; KFD memory-exception event id
mem_event_ok:   resd 1          ; 1 when the event exists
ev_data:        resb 48         ; struct kfd_event_data
ev_wait:        resb 24         ; struct kfd_ioctl_wait_events_args
last_fault_va:  resq 1          ; last GPU VM fault VA seen by kfd_fault_check (0 = none pending)
helper_status:  resd 2          ; wait4 status of the start helper
proc_path:      resb 64         ; /sys/class/kfd/kfd/proc/<helper pid>

section .text
global kfd_init
global kfd_lazy_start
global kfd_eprint_str
global kfd_eprint_hex64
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

; kfd_eprint_str / kfd_eprint_hex64: the same, to stderr (runtime diagnostics; stdout is the serve channel)
kfd_eprint_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,2
    mov eax,SYS_write
    syscall
    pop rdi
    ret

kfd_eprint_hex64:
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
    jmp kfd_eprint_str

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

; read_file(rdi = path) -> rax = bytes read into props_buf (NUL-terminated), <= 0 on error
read_file:
    push rbx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .ret
    mov rbx,rax
    mov rdi,rbx
    lea rsi,[props_buf]
    mov edx,PROPS_MAX-1
    mov eax,SYS_read
    syscall
    push rax
    mov rdi,rbx
    mov eax,SYS_close
    syscall
    pop rax
    test rax,rax
    js .ret
    mov byte [props_buf+rax],0
.ret:
    pop rbx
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

    ; 1. Find the first KFD topology node with a non-zero gpu_id (node 0 is the CPU on Halo)
    xor r13d,r13d
.node_lp:
    cmp r13d,64
    jae .e1
    mov edi,r13d
    lea rsi,[s_gpu_id]
    call build_node_path
    lea rdi,[path_buf]
    call read_file
    test rax,rax
    jle .e1                     ; no such node: no GPU found
    lea rdi,[props_buf]
    call parse_u32
    test eax,eax
    jnz .node_found
    inc r13d
    jmp .node_lp
.node_found:
    mov [gpu_id],eax
    mov [node_idx],r13d

    ; 1b. Read the node properties and derive the queue sizes that KFD checks
    mov edi,r13d
    lea rsi,[s_props]
    call build_node_path
    lea rdi,[path_buf]
    call read_file
    test rax,rax
    jle .e13
    lea rsi,[k_gfxv]
    call find_prop
    mov [gfx_ver],eax
    xor edx,edx
    mov ecx,10000
    div ecx
    cmp eax,11                  ; gfx11.x only (gfx1151 = 110501)
    jne .e13
    lea rsi,[k_cwsr]
    call find_prop
    cmp rax,0
    jle .e13
    mov [cwsr_size],eax
    lea rsi,[k_ctl]
    call find_prop
    cmp rax,0
    jle .e13
    mov [ctl_stack_sz],eax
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
    imul rax,rax,WAVES_PER_CU_GFX11 * DEBUGGER_BYTES_PER_WAVE
    add rax,63
    and rax,-64
    mov [dbg_size],eax
    mov ecx,[cwsr_size]
    add rax,rcx
    mov ecx,[num_xcc]
    imul rax,rcx
    add rax,4095
    and rax,-4096
    mov [cwsr_total],rax
    cmp rax,KFD_CWSR_WINDOW
    ja .e14

    ; 2. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 3. Open /dev/dri/renderD<drm_render_minor> (renderD128 on Halo)
    lea rsi,[k_render]
    call find_prop
    cmp rax,0
    jle .e3
    mov r12d,eax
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
    mov eax,r12d
    call emit_u32_dec
    mov byte [rdi],0
    mov edi,AT_FDCWD
    lea rsi,[path_buf]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov [fd_drm],eax
    lea rsi,[path_buf]
    lea rdi,[render_path]
    mov ecx,63
.cp_rp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .cp_done
    inc rsi
    inc rdi
    dec ecx
    jnz .cp_rp
    mov byte [rdi],0
.cp_done:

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
    ;     in MES" (kfd_chardev.c runtime_enable). mode_mask = ENABLE only (no TTMP setup).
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

    ; 4c. Memory-exception event (best effort): reports a GPU VM fault of this process (fault address
    ;     included), used by kfd_queue_start and the sync timeout message.
    call kfd_mem_event_create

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
    mov dword [q_state],0

    ; 5b. Start the compute queue now, before the process's large allocations (note 5): the helper
    ;     teardown, the queue memory, CREATE_QUEUE, a fault check and a verified fence. A failed start
    ;     returns KFD_E_QSTART_* (-16 create, -17 VM fault at create, -18 start fence) after one
    ;     diagnostic line on stderr; the caller decides (the qwen4 engine exits 3, -DKFD_START_RC).
    ;     Measured on a Strix Halo system (engine allocation list + 11.5 GiB file read): started here with the helper
    ;     5/5; after the allocations the engine got 7/16 with the helper, 0/6 without.
    ;     kfd_lazy_start = 1 (P1) skips this; the first GPU entry point then starts the queue.
    xor eax,eax
    cmp dword [kfd_lazy_start],0
    jne .ret
    call kfd_queue_start_rc
    jmp .ret

.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e3:  mov rax,-3
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e13: mov rax,-13               ; topology properties missing or not gfx11
      jmp .ret
.e14: mov rax,-14               ; CWSR BO larger than its VA window
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_queue_start_rc() -> rax = 0, or KFD_E_QSTART_* (-16 queue memory / CREATE_QUEUE failed, -17 GPU VM
; fault while MES mapped the queue, -18 the start fence failed or faulted). The one owner of queue start:
; creates the queue (kfd_queue_create) and verifies it with one fence (kfd_sync). On failure it prints
; "KFD QUEUE START FAILED stage=<hex>" on stderr (after "KFD VM FAULT va: <hex>" for a fault; stage is
; kfd_queue_create's code, -2 for a fault at create, -1 for the fence). Called by kfd_init.
; Rule (note 5): no KFD mapping (kfd_alloc, ALLOC/MAP ioctls) between kfd_init and kfd_queue_create;
; kfd_alloc refuses to allocate while no queue exists.
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_queue_start_rc:
    push rbx
    cmp dword [q_state],2
    je .ok
    call kfd_queue_create
    mov ebx,KFD_E_QSTART_CREATE
    test rax,rax
    js .fail
    mov edi,20                  ; a map-time VM fault is reported within a few ms of CREATE_QUEUE
    call kfd_fault_check
    test rax,rax
    jnz .fault
    mov dword [q_state],2
    mov dword [q_starting],1
    call kfd_sync               ; fence-only batch: init packets + RELEASE_MEM; must complete
    mov dword [q_starting],0
    mov ebx,KFD_E_QSTART_FENCE
    test rax,rax
    js .fail
    ; The KPROF timestamp buffer is mapped only now. A KFD mapping made before kfd_queue_create (that is,
    ; before the helper teardown, note 5) brings the queue-start fault back: 10/10 KPROF starts faulted.
    KPROF_ALLOC
.ok:
    xor eax,eax
    pop rbx
    ret
; A GPU VM fault while MES mapped the new queue: KFD has evicted this process's queues, so no retry
; in this process can work.
.fault:
    call kfd_report_fault
    mov ebx,KFD_E_QSTART_FAULT
    mov rax,-2
.fail:
    push rax
    lea rdi,[m_qfail]
    call kfd_eprint_str
    pop rdi
    call kfd_eprint_hex64
    lea rdi,[m_qnl]
    call kfd_eprint_str
    movsxd rax,ebx
    pop rbx
    ret

; kfd_queue_start() -> rax = 0, or the process exits with status 3 (KFD_ENSURE_QUEUE's lazy start, which
; has no error channel). Preserves rbx, rbp, r12..r15.
kfd_queue_start:
    call kfd_queue_start_rc
    test rax,rax
    jnz .exit3
    ret
.exit3:
    mov edi,3
    mov eax,SYS_exit_group
    syscall

; kfd_report_fault() -> void: prints "KFD VM FAULT va: <hex>" on stderr for last_fault_va (if any) and
; clears it.
kfd_report_fault:
    mov rax,[last_fault_va]
    test rax,rax
    jz .out
    mov qword [last_fault_va],0
    push rax
    lea rdi,[m_vmfault]
    call kfd_eprint_str
    lea rdi,[m_sp]
    call kfd_eprint_str
    pop rdi
    call kfd_eprint_hex64
    lea rdi,[m_qnl]
    call kfd_eprint_str
.out:
    ret

; ----------------------------------------------------------------------------
; kfd_queue_create() -> rax (0 ok, negative stage code): allocate the queue memory, CREATE_QUEUE, map
; the doorbell, write the init packets (not kicked). Engines never call this directly; kfd_queue_start_rc
; does. The P1 diagnostic sets kfd_lazy_start, calls it and kicks the first packets itself (state 1).
; ----------------------------------------------------------------------------
kfd_queue_create:
    push rbx
    push r12
    push r13
    cmp dword [q_state],0
    jne .done0

    ; 5c. Fork a helper that opens and closes its own KFD process now, before the queue memory is
    ;     allocated and mapped (note 5; after the mapping it does not help).
    call kfd_helper_run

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

    ; 9. Allocate the CWSR buffer as ROCr's non-SVM path does (queues.c handle_concrete_asic:
    ;    nonPaged host memory, fine grain, executable -> GTT|COHERENT|WRITABLE|EXECUTABLE),
    ;    CPU-mapped so the header can be written.
    mov rdi,[va_cwsr]
    mov rsi,[cwsr_total]
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e9
    ; HsaUserContextSaveAreaHeader (hsakmttypes.h:731-760, 40 bytes), one XCC:
    ;   +16 DebugOffset = ctx_save_restore_size, +20 DebugSize = debug_memory_size * num_xcc,
    ;   +24 ErrorReason = NULL, +32 ErrorEventId = 0 (fill_cwsr_header, queues.c)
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
    ;     queue's byte offset inside the 8 KiB slice (1024 doorbells x 8 B; kfd_chardev.c:455-461,
    ;     amdgpu_mes.c:37-44). Split it with the slice mask as ROCr does (libhsakmt queues.c:836-846).
    ;     Plasm used a 4 KiB mask. That differs only when the queue's doorbell lies in the second
    ;     page; on the test Strix Halo the first queue's offset is 0 (P1 run), so both agree.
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

    ; 12. Emit invariant SH compute registers ONCE at init (same offsets on gfx11.5)
    ;     (SH_COMPUTE_PGM_RSRC3=0x10, TMPRING_SIZE=0, RESTART_X/Y/Z=0,
    ;      RESOURCE_LIMITS=0, START_X/Y/Z=0, NUM_THREAD_X/Y/Z=0,1,1,
    ;      PIPELINESTAT_ENABLE=0, PERFCOUNT_ENABLE=0: regs 0x1BA4-0x1BAB, gc_11_5_0_offset.h:2917-2931)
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
    cmp dword [q_state],0       ; rule (note 5): no KFD mapping before the queue is created
    je .before_queue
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
.before_queue:
    lea rdi,[m_allocq0]
    call kfd_eprint_str
    xor eax,eax
    xor edx,edx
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
;     1 = BAR   (CS_PARTIAL_FLUSH + ACQUIRE_MEM GLV|GLK|LOWER_WB)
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
    KPROF_MARK_BATCH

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

    ; rsrc2_lds = ([rdi+0x34] & ~(0x1FF << 15)) | (((max(r8d, [rdi+0x00]) + 511) >> 9) << 15)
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
    KPROF_AFTER_DISPATCH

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

    ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE (2 dw)
    mov dword [rbx + 0*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 1*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    ; RELEASE_MEM (8 dw): EOP_TS + GL2_WB|GL2_INV + 64-bit immediate write to va_sig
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
    cmp dword [q_starting],0    ; during the start fence only: a GPU VM fault ends the wait at once
    je .no_reknock
    push rcx
    xor edi,edi
    call kfd_fault_check
    pop rcx
    test rax,rax
    jnz .timeout
.no_reknock:
    pause
    dec rcx
    jnz .wait
.timeout:
    ; A GPU VM fault of this process explains most timeouts: "KFD VM FAULT va: <hex>" first (stderr).
    xor edi,edi
    call kfd_fault_check
    call kfd_report_fault
    ; Debug: one whole line "KFD SYNC TIMEOUT rptr wptr fence expected: <4 x hex>" (never glued to the
    ; caller's next line)
    lea rdi,[m_stmo]
    call kfd_eprint_str
    lea rdi,[m_sp]
    call kfd_eprint_str
    mov rax,[va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_eprint_hex64
    lea rdi,[m_sp]
    call kfd_eprint_str
    mov rdi,[wptr_val]
    call kfd_eprint_hex64
    lea rdi,[m_sp]
    call kfd_eprint_str
    mov rdi,[rbx]
    call kfd_eprint_hex64
    lea rdi,[m_sp]
    call kfd_eprint_str
    mov rdi,r12
    call kfd_eprint_hex64
    lea rdi,[m_qnl]
    call kfd_eprint_str
    mov rax,-1
    jmp .ret
.done:
    lfence
    KPROF_COLLECT
    mov dword [queued_disps],0
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_mem_event_create() -> void. AMDKFD_IOC_CREATE_EVENT(KFD_IOC_EVENT_MEMORY); sets mem_event_ok.
; ----------------------------------------------------------------------------
kfd_mem_event_create:
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,4
    rep stosq
    lea rdx,[ioc_buf]
    mov dword [rdx+12],KFD_IOC_EVENT_MEMORY   ; event_type
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_EVENT
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jnz .out
    mov eax,[ioc_buf+24]                      ; event_id
    mov [mem_event_id],eax
    mov dword [mem_event_ok],1
    ret
.out:
    lea rdi,[m_noevent]                       ; fail-fast is lost; a bad start spins to the fence timeout
    jmp kfd_eprint_str

; ----------------------------------------------------------------------------
; kfd_fault_check(edi = timeout ms) -> rax = faulting VA (1 if KFD gave none), 0 if no GPU VM fault
; of this process was reported within the timeout (or the event is unavailable). A fault is recorded in
; last_fault_va (for kfd_report_fault) and the event is reset, so a later fault reports its own VA.
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_fault_check:
    cmp dword [mem_event_ok],0
    je .none
    push rdi
    lea rdi,[ev_data]
    xor eax,eax
    mov ecx,6
    rep stosq
    pop rdi
    mov eax,[mem_event_id]
    mov [ev_data+40],eax                      ; kfd_event_data.event_id
    lea rax,[ev_data]
    mov [ev_wait+0],rax                       ; events_ptr
    mov dword [ev_wait+8],1                   ; num_events
    mov dword [ev_wait+12],1                  ; wait_for_all
    mov [ev_wait+16],edi                      ; timeout (ms)
    mov dword [ev_wait+20],0xFFFFFFFF         ; wait_result
    lea rdx,[ev_wait]
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_WAIT_EVENTS
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jnz .none
    cmp dword [ev_wait+20],0                  ; KFD_IOC_WAIT_RESULT_COMPLETE
    jne .none
    mov rax,[ev_data+16]                      ; memory_exception_data.va
    test rax,rax
    jnz .got
    mov eax,1
.got:
    mov [last_fault_va],rax
    push rax
    lea rdx,[ioc_buf]
    mov eax,[mem_event_id]
    mov [rdx+0],eax                           ; kfd_ioctl_reset_event_args.event_id
    mov dword [rdx+4],0
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_RESET_EVENT
    mov eax,SYS_ioctl
    syscall
    pop rax
    ret
.none:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_helper_run() -> void (note 5). Forks a helper that closes every inherited fd (so a stuck helper
; cannot hold the engine's stdout/stderr pipes), opens /dev/kfd and the render node, does ACQUIRE_VM and
; stops itself (SIGSTOP). Once it is stopped, the parent checks that KFD lists its process
; (/sys/class/kfd/kfd/proc/<pid>), kills it, reaps it, and polls until that entry is gone (KFD has torn
; the process down). Every poll is non-blocking against one budget of ~2 s. When it runs out
; before the child is reaped, the child is killed and reaped with a blocking wait4 (no zombie, and it has
; exited before the queue memory is allocated); when it runs out in the teardown poll, the child is
; already reaped and nothing is killed. The queue start goes on in both cases. If the entry is not
; visible (a PID namespace: KFD uses the global pid) or a poll fails, a fixed ts_20ms wait replaces the
; teardown poll. Any of these cases prints one "KFD start helper: ..." line on stderr. The helper's first
; syscall is prctl(PR_SET_PDEATHSIG, SIGKILL): if the parent dies first, a stopped helper is killed
; instead of being left behind. Preserves rbx, r12, r13.
; ----------------------------------------------------------------------------
kfd_helper_run:
    push rbx
    push r12
    push r13
    mov eax,SYS_fork
    syscall
    test rax,rax
    jz .child
    jns .forked
    lea rdi,[m_h_fork]
    call kfd_eprint_str
    jmp .out
.forked:
    mov ebx,eax                               ; helper pid (namespace-local)
    mov r12d,2000                             ; poll budget, ts_1ms steps
    lea rsi,[p_kfd_proc]                      ; proc_path = /sys/class/kfd/kfd/proc/<pid>
    lea rdi,[proc_path]
.cp:
    mov al,[rsi]
    test al,al
    jz .cpd
    mov [rdi],al
    inc rsi
    inc rdi
    jmp .cp
.cpd:
    mov eax,ebx
    call emit_u32_dec
    mov byte [rdi],0
    ; 1. Wait until the helper has stopped (its KFD process exists) or exited.
.w_stop:
    mov edi,ebx
    lea rsi,[helper_status]
    mov edx,WNOHANG | WUNTRACED
    xor r10d,r10d
    mov eax,SYS_wait4
    syscall
    cmp rax,-EINTR
    je .w_stop
    test rax,rax
    jz .w_stop_sleep
    js .wait_failed
    movzx eax,byte [helper_status]
    cmp eax,0x7F                              ; WIFSTOPPED
    je .stopped
    lea rdi,[m_h_early]                       ; exited on its own (open/ACQUIRE_VM failed): reaped
    call kfd_eprint_str
    jmp .fixed_wait
.w_stop_sleep:
    call .sleep_1ms
    dec r12d
    jnz .w_stop
    jmp .timeout
    ; 2. Stopped: is its KFD entry visible? Then kill it and reap it.
.stopped:
    lea rdi,[proc_path]
    mov esi,F_OK
    mov eax,SYS_access
    syscall
    mov r13d,eax                              ; 0: entry visible, poll it below
    mov edi,ebx
    mov esi,SIGKILL
    mov eax,SYS_kill
    syscall
.w_exit:
    mov edi,ebx
    lea rsi,[helper_status]
    mov edx,WNOHANG
    xor r10d,r10d
    mov eax,SYS_wait4
    syscall
    cmp rax,-EINTR
    je .w_exit
    test rax,rax
    jz .w_exit_sleep
    js .wait_failed
    test r13d,r13d
    jz .w_gone
    lea rdi,[m_h_nosys]
    call kfd_eprint_str
    jmp .fixed_wait
.w_exit_sleep:
    call .sleep_1ms
    dec r12d
    jnz .w_exit
    jmp .timeout
    ; 3. Reaped: wait until KFD has removed the entry (ENOENT).
.w_gone:
    lea rdi,[proc_path]
    mov esi,F_OK
    mov eax,SYS_access
    syscall
    cmp rax,-ENOENT
    je .out
    test rax,rax
    jnz .sysfs_failed
    call .sleep_1ms
    dec r12d
    jnz .w_gone
    lea rdi,[m_h_gone]                        ; budget spent after the reap: the pid is gone, nothing to kill
    call kfd_eprint_str
    jmp .out
.sysfs_failed:
    lea rdi,[m_h_sysfs]
    call kfd_eprint_str
    jmp .fixed_wait
.wait_failed:                                 ; ECHILD (SIGCHLD ignored by the host) or another error
    lea rdi,[m_h_wait]
    call kfd_eprint_str
.fixed_wait:
    lea rdi,[ts_20ms]
    xor esi,esi
    mov eax,SYS_nanosleep
    syscall
    jmp .out
.timeout:                                     ; from .w_stop / .w_exit: the child is not reaped yet
    mov edi,ebx
    mov esi,SIGKILL
    mov eax,SYS_kill
    syscall
    lea rdi,[m_h_tmo]
    call kfd_eprint_str
.t_reap:                                      ; blocking: no zombie is left, and the helper has exited before
    mov edi,ebx                               ; the queue memory is allocated. Only EINTR retries: the pid
    lea rsi,[helper_status]                   ; ends the wait, and so does ECHILD (already reaped: SIGCHLD
    xor edx,edx                               ; ignored by the host).
    xor r10d,r10d
    mov eax,SYS_wait4
    syscall
    cmp rax,-EINTR
    je .t_reap
.out:
    pop r13
    pop r12
    pop rbx
    ret
.sleep_1ms:
    lea rdi,[ts_1ms]
    xor esi,esi
    mov eax,SYS_nanosleep
    syscall
    ret
.child:
    mov edi,PR_SET_PDEATHSIG                  ; first syscall: SIGKILL when the parent dies, so a helper that
    mov esi,SIGKILL                           ; has stopped itself is not orphaned if the parent dies before
    mov eax,SYS_prctl                         ; killing it
    syscall
    xor edi,edi                               ; close_range(0, ~0, 0): no inherited fds at all
    mov esi,-1
    xor edx,edx
    mov eax,SYS_close_range
    syscall
    test rax,rax
    jz .c_open
    mov edi,[fd_kfd]                          ; close_range unavailable (< 5.9): the known fds
    mov eax,SYS_close
    syscall
    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    xor edi,edi
    mov eax,SYS_close
    syscall
    mov edi,1
    mov eax,SYS_close
    syscall
    mov edi,2
    mov eax,SYS_close
    syscall
.c_open:
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .c_exit
    mov ebx,eax
    mov edi,AT_FDCWD
    lea rsi,[render_path]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .c_exit
    lea rdx,[ioc_buf]
    mov [rdx+0],eax                           ; drm_fd
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,ebx
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jnz .c_exit
    mov eax,SYS_getpid
    syscall
    mov edi,eax
    mov esi,SIGSTOP                           ; the parent checks the KFD entry, then kills us
    mov eax,SYS_kill
    syscall
.c_exit:
    xor edi,edi
    mov eax,SYS_exit_group
    syscall

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    KPROF_REPORT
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
    cmp dword [mem_event_ok],0
    je .no_event
    mov dword [mem_event_ok],0
    lea rdx,[ioc_buf]
    mov eax,[mem_event_id]
    mov [rdx+0],eax
    mov dword [rdx+4],0
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_EVENT
    mov eax,SYS_ioctl
    syscall
.no_event:
    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    mov edi,[fd_kfd]
    mov eax,SYS_close
    syscall
    ret
