; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_kv_tier.asm
; Host-DRAM KV tier, engine side (build flag PLASM_KV_HOST_TIER; without it
; this file assembles to an empty object, so the default Ergo link is
; unchanged). Zero-libc x86-64 NASM, SysV ABI, single-threaded.
;
; The radix tree (serving/radix_tree.asm, same flag) queues page-outs (device
; page -> host slot, on eviction) and page-ins (host slot -> fresh device page,
; on match). ergo_kv_tier_flush() turns them into k_kv_page_copy_ergo
; dispatches on every GPU: page-outs, then page-ins, on the same in-order AQL
; queue the forward uses, so both land before the forward that reuses /
; reads those pages. See KV_TIER.md for the call sites.
;
; Exported ABI:
;
; i32 ergo_kv_tier_init(rdi = RadixTree *tree, rsi = arena bytes per GPU (0 =
;     KV_HOST_ARENA_GIB GiB), edx = max_xfer pages per list (0 = default),
;     rcx = kern_dir (const char*, 0 = "build/"))
;     -> eax = 0, -2 kernel .bin missing, -5 I/O, -12 out of memory,
;        -14 arena VA not contiguous, -22 bad args.
;     Call after ergo_cb_init (cb_kv_base filled, KFD up) and radix_init.
;     Allocates per GPU a host arena (GTT, flags 0xA0000002, in 4 GiB chunks
;     that kfd_mgpu_alloc_vram places back to back in VA), the shared pair
;     list + kernargs (coherent GTT), the RadixHostTier metadata (mmap), loads
;     the kernel, radix_tier_init + radix_tier_attach.
;
; i32 ergo_kv_tier_flush(rdi = RadixTree *tree) -> eax = pages queued (n_out
;     + n_in, 0 = nothing to do). Enqueues the copies (kfd_mgpu_enqueue_sys:
;     barrier + system acquire/release), kicks the queues, then calls
;     radix_tier_xfer_done. Must run after sched_build_batch (and any other
;     radix_match_prefix / radix_evict_lru of the step) and before
;     ergo_cb_forward of that step, outside IB recording.
;
; void ergo_kv_tier_reset(rdi = RadixTree *tree): after radix_init re-ran on
;     the tree (sv_reset_cache), re-initialize the tier metadata (all host
;     slots free) and re-attach. Host arenas and the kernel are kept. No-op
;     before a successful ergo_kv_tier_init.
;
; Globals: ergo_kv_tier_state (RadixHostTier), ergo_kv_tier_stat_out_pages,
;     ergo_kv_tier_stat_in_pages, ergo_kv_tier_stat_flushes (u64),
;     ergo_kv_tier_n_slots (u32), ergo_kv_tier_host_base (u64[CB_MAX_GPUS]).
; ============================================================================
bits 64
default rel

%ifdef PLASM_KV_HOST_TIER

%include "ergo_batch_consts.inc"
%include "kfd_consts.inc"
%include "serving_consts.inc"

%ifndef KV_HOST_ARENA_GIB
%define KV_HOST_ARENA_GIB       112             ; per GPU: x4 = 448 GiB pinned GTT (TTM cap here ~501 GiB total)
%endif
%ifndef KV_HOST_MAX_XFER
%define KV_HOST_MAX_XFER        16384           ; pages per list per flush (95K-token context = 5.9K pages)
%endif
%define KT_N_LAYERS             64
%define KT_LAYER_SHIFT          6
%define KT_PAGE_B               4096
%define KT_SC_PAGE_B            128             ; f32[n_kv=2][16]: the stride the KV kernels use
%define KT_SC_ALLOC_PAGE_B      256             ; CB_KV_FP8_SC_PAGE_B (plane allocation stride)
%define KT_LAYER_HOST_B         (2 * KT_PAGE_B + 2 * KT_SC_PAGE_B)      ; 8448
%define KT_SLOT_B               (KT_N_LAYERS * KT_LAYER_HOST_B)          ; 540,672
%define KT_PLANE_B              (CB_KV_POOL_PAGES * KT_PAGE_B)           ; == CB_KV_FP8_PLANE_B
%define KT_SC_PLANE_B           (CB_KV_POOL_PAGES * KT_SC_ALLOC_PAGE_B)  ; == CB_KV_FP8_SC_PLANE_B
%define KT_FULL_MASK            0x8888888888888888                       ; (il + 1) % 4 == 0 -> full attention
%define KT_CHUNK_B              (4 << 30)
%define KT_ARENA_FLAGS          (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC)   ; 0xA0000002
%define KT_VRAM_EXEC            (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
%define KT_KA_B                 128                                      ; kernarg slot (72 B used)
%define KT_KA_BYTES             (CB_MAX_GPUS * 2 * 2 * KT_KA_B)          ; [gpu][half][dir]
%define KT_BLOCK                32

%define SYS_read        0
%define SYS_open        2
%define SYS_close       3
%define SYS_fstat       5
%define SYS_mmap        9

extern g_n_gpus
extern cb_kv_base                   ; ergo_batch.asm (needs `global cb_kv_base, cb_kv_scale_base`)
extern cb_kv_scale_base
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_kick_all
extern radix_tier_init
extern radix_tier_attach
extern radix_tier_xfer_done

global ergo_kv_tier_init
global ergo_kv_tier_flush
global ergo_kv_tier_reset
global ergo_kv_tier_state
global ergo_kv_tier_stat_out_pages
global ergo_kv_tier_stat_in_pages
global ergo_kv_tier_stat_flushes
global ergo_kv_tier_n_slots
global ergo_kv_tier_host_base

section .rodata
kt_kname:       db 'k_kv_page_copy_ergo.bin',0
kt_kdir2:       db 'build/',0

section .bss
alignb 64
ergo_kv_tier_state:         resb RadixHostTier_size
ergo_kv_tier_host_base:     resq CB_MAX_GPUS
ergo_kv_tier_stat_out_pages: resq 1
ergo_kv_tier_stat_in_pages: resq 1
ergo_kv_tier_stat_flushes:  resq 1
ergo_kv_tier_n_slots:       resd 1
kt_max_xfer:    resd 1
kt_half:        resd 1
kt_inited:      resd 1
kt_meta:        resq 1          ; RadixHostTier metadata arena (mmap)
kt_kern_va:     resq CB_MAX_GPUS
kt_pairs:       resq 1          ; coherent GTT: [half][out | in] KvXfer[max_xfer]
kt_ka:          resq 1          ; coherent GTT: [gpu][half][dir] 128 B
kt_path:        resb 1024
kt_stat:        resb 144

section .text

; kt_strcpy(rdi = dst, rsi = src) -> rax = end (NUL written, not counted)
kt_strcpy:
    mov     rax, rdi
.lp:
    mov     dl, [rsi]
    mov     [rax], dl
    test    dl, dl
    jz      .done
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    ret

; kt_load_kernel(rdi = kern_dir or 0) -> eax = 0 or < 0. Fills kt_kern_va[g].
kt_load_kernel:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13d, 2                 ; attempts: kern_dir, then build/
    test    r12, r12
    jnz     .try_open
    mov     r13d, 1
.try_open:
    lea     rdi, [kt_path]
    cmp     r13d, 2
    jne     .dir2
    mov     rsi, r12
    call    kt_strcpy
    lea     rcx, [kt_path]
    cmp     rax, rcx
    je      .name
    cmp     byte [rax - 1], '/'
    je      .name
    mov     byte [rax], '/'
    inc     rax
    jmp     .name
.dir2:
    lea     rsi, [kt_kdir2]
    call    kt_strcpy
.name:
    mov     rdi, rax
    lea     rsi, [kt_kname]
    call    kt_strcpy
    lea     rdi, [kt_path]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened
    dec     r13d
    jnz     .try_open
    mov     eax, -2
    jmp     .ret
.opened:
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [kt_stat]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .eio_close
    mov     r14, [kt_stat + 48]     ; st_size
    cmp     r14, 256
    jb      .eio_close
    lea     r15, [r14 + 4096 + 4095]
    and     r15, ~4095              ; + 4 KiB guard (the image also carries 16 KiB of s_nop)
    xor     edi, edi
    mov     rsi, r15
    mov     edx, KT_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .enomem_close
    mov     [kt_kern_va], rax
    mov     rdi, rax
    add     rdi, r14
    mov     rcx, r15
    sub     rcx, r14
    xor     eax, eax
    rep     stosb
    mov     rbp, [kt_kern_va]
    mov     r13, r14
.rd_lp:
    test    r13, r13
    jz      .rd_done
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r13
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .eio_close
    add     rbp, rax
    sub     r13, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    sfence
    mov     ebx, 1
.rep_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ok
    mov     edi, ebx
    mov     rsi, r15
    mov     edx, KT_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .enomem
    lea     rdx, [kt_kern_va]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, [kt_kern_va]
    mov     rcx, r15
    shr     rcx, 3
    rep     movsq
    sfence
    inc     ebx
    jmp     .rep_lp
.ok:
    xor     eax, eax
    jmp     .ret
.eio_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     eax, -5
    jmp     .ret
.enomem_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
.enomem:
    mov     eax, -12
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; kt_alloc_arena(edi = gpu, rsi = bytes) -> rax = va (0 = OOM, 1 = not contiguous)
; 4 GiB chunks; kfd_mgpu_alloc_vram bumps the per-GPU VA cursor by the
; 64 KiB-rounded size, so back-to-back chunks of one GPU are VA-contiguous.
kt_alloc_arena:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi                ; remaining
    xor     r13d, r13d              ; base
    xor     r14d, r14d              ; expected next va
.lp:
    test    r12, r12
    jz      .done
    mov     rbp, KT_CHUNK_B
    cmp     r12, rbp
    cmovb   rbp, r12
    mov     edi, ebx
    mov     rsi, rbp
    mov     edx, KT_ARENA_FLAGS
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    test    r13, r13
    jnz     .chk
    mov     r13, rax
    jmp     .adv
.chk:
    cmp     rax, r14
    jne     .noncontig
.adv:
    lea     r14, [rax + rbp]
    sub     r12, rbp
    jmp     .lp
.done:
    mov     rax, r13
    jmp     .ret
.oom:
    xor     eax, eax
    jmp     .ret
.noncontig:
    mov     eax, 1
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 ergo_kv_tier_init(rdi = tree, rsi = arena bytes/GPU, edx = max_xfer, rcx = kern_dir)
; ----------------------------------------------------------------------------
ergo_kv_tier_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                ; tree
    mov     r13, rsi                ; arena bytes
    mov     r14d, edx               ; max_xfer
    mov     r15, rcx                ; kern_dir
    test    r12, r12
    jz      .einval
    test    r13, r13
    jnz     .have_arena
    mov     r13, (KV_HOST_ARENA_GIB << 30)
.have_arena:
    test    r14d, r14d
    jnz     .have_xfer
    mov     r14d, KV_HOST_MAX_XFER
.have_xfer:
    mov     [kt_max_xfer], r14d
    ; n_slots = arena / slot_b (capped below RADIX_NULL); arena = n_slots * slot_b
    mov     rax, r13
    xor     edx, edx
    mov     rcx, KT_SLOT_B
    div     rcx
    test    rax, rax
    jz      .einval
    mov     rcx, 0xFFFFFFF0
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [ergo_kv_tier_n_slots], eax
    imul    r13, rax, KT_SLOT_B

    mov     rdi, r15
    call    kt_load_kernel
    test    eax, eax
    js      .ret

    ; per-GPU host arenas
    xor     ebx, ebx
.ar_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ar_done
    mov     edi, ebx
    mov     rsi, r13
    call    kt_alloc_arena
    test    rax, rax
    jz      .enomem
    cmp     rax, 1
    je      .noncontig
    lea     rdx, [ergo_kv_tier_host_base]
    mov     [rdx + rbx*8], rax
    inc     ebx
    jmp     .ar_lp
.ar_done:

    ; pair lists: [2 halves][out | in][max_xfer] x 16 B; kernargs
    mov     edi, r14d
    shl     rdi, 6                  ; * 16 B * 2 lists * 2 halves
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .enomem
    mov     [kt_pairs], rax
    mov     edi, KT_KA_BYTES
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .enomem
    mov     [kt_ka], rax

    ; RadixHostTier metadata: n_slots * 16 + max_xfer * 32 bytes (mmap, zero-filled)
    mov     esi, [ergo_kv_tier_n_slots]
    shl     rsi, 4
    mov     eax, r14d
    shl     rax, 5
    add     rsi, rax
    xor     edi, edi
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .enomem
    mov     [kt_meta], rax
    lea     rdi, [ergo_kv_tier_state]
    mov     esi, [ergo_kv_tier_n_slots]
    mov     edx, r14d
    mov     rcx, rax
    call    radix_tier_init
    test    eax, eax
    jnz     .einval
    mov     rdi, r12
    lea     rsi, [ergo_kv_tier_state]
    call    radix_tier_attach
    mov     dword [kt_inited], 1
    xor     eax, eax
    jmp     .ret
.einval:
    mov     eax, -22
    jmp     .ret
.noncontig:
    mov     eax, -14
    jmp     .ret
.enomem:
    mov     eax, -12
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void ergo_kv_tier_reset(rdi = tree)
; ----------------------------------------------------------------------------
ergo_kv_tier_reset:
    cmp     dword [kt_inited], 0
    je      .ret
    push    rbx
    mov     rbx, rdi
    lea     rdi, [ergo_kv_tier_state]
    mov     esi, [ergo_kv_tier_n_slots]
    mov     edx, [kt_max_xfer]
    mov     rcx, [kt_meta]
    call    radix_tier_init
    mov     rdi, rbx
    lea     rsi, [ergo_kv_tier_state]
    call    radix_tier_attach
    pop     rbx
.ret:
    ret

; kt_enqueue(edi = gpu, rsi = pairs, edx = n_pairs, ecx = dir, r8 = kernarg slot)
kt_enqueue:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, edx
    mov     r12, r8
    lea     rax, [cb_kv_base]
    mov     rax, [rax + rbx*8]
    mov     [r12 + 0x00], rax
    lea     rax, [cb_kv_scale_base]
    mov     rax, [rax + rbx*8]
    mov     [r12 + 0x08], rax
    lea     rax, [ergo_kv_tier_host_base]
    mov     rax, [rax + rbx*8]
    mov     [r12 + 0x10], rax
    mov     [r12 + 0x18], rsi
    mov     rax, KT_PLANE_B
    mov     [r12 + 0x20], rax
    mov     dword [r12 + 0x28], KT_SC_PLANE_B
    mov     dword [r12 + 0x2C], KT_SLOT_B
    mov     rax, KT_FULL_MASK
    mov     [r12 + 0x30], rax
    mov     [r12 + 0x38], ebp
    mov     dword [r12 + 0x3C], KT_LAYER_SHIFT
    mov     [r12 + 0x40], ecx
    mov     dword [r12 + 0x44], 0
    sfence
    mov     edi, ebx
    lea     rax, [kt_kern_va]
    mov     rsi, [rax + rbx*8]
    mov     rdx, r12
    mov     ecx, ebp
    shl     ecx, (KT_LAYER_SHIFT + 5)   ; grid_x threads = n_pairs * 64 layers * 32 lanes
    mov     r8d, KT_BLOCK
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 ergo_kv_tier_flush(rdi = tree) -> eax = n_out + n_in
; ----------------------------------------------------------------------------
ergo_kv_tier_flush:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    xor     eax, eax
    cmp     dword [kt_inited], 0
    je      .ret
    mov     r13, [r12 + RT_TIER]
    test    r13, r13
    jz      .ret
    mov     ebx, [r13 + RadixHostTier.n_out]
    mov     ebp, [r13 + RadixHostTier.n_in]
    mov     eax, ebx
    or      eax, ebp
    jz      .ret

    ; alternate halves so a list the GPUs may still read is never overwritten
    mov     eax, [kt_half]
    xor     eax, 1
    mov     [kt_half], eax
    mov     r14d, eax               ; half
    mov     ecx, [kt_max_xfer]
    shl     rcx, 5                  ; half stride = 2 lists * max_xfer * 16
    imul    rcx, r14
    mov     r15, [kt_pairs]
    add     r15, rcx                ; r15 = out pairs; in pairs at + max_xfer * 16

    mov     rdi, r15
    mov     rsi, [r13 + RadixHostTier.out_list]
    mov     ecx, ebx
    shl     ecx, 1
    rep     movsq
    mov     edi, [kt_max_xfer]
    shl     rdi, 4
    add     rdi, r15
    mov     rsi, [r13 + RadixHostTier.in_list]
    mov     ecx, ebp
    shl     ecx, 1
    rep     movsq
    sfence

    xor     eax, eax
    mov     [rsp], eax              ; gpu
.g_lp:
    mov     eax, [rsp]
    cmp     eax, [g_n_gpus]
    jge     .g_done
    test    ebx, ebx
    jz      .g_in
    mov     edi, [rsp]
    mov     rsi, r15
    mov     edx, ebx
    xor     ecx, ecx                ; dir 0: page-out (VRAM -> host)
    mov     r8d, [rsp]
    shl     r8d, 2
    lea     r8d, [r8d + r14d*2]
    shl     r8, 7                   ; * 128 B
    add     r8, [kt_ka]
    call    kt_enqueue
.g_in:
    test    ebp, ebp
    jz      .g_next
    mov     edi, [rsp]
    mov     esi, [kt_max_xfer]
    shl     rsi, 4
    add     rsi, r15
    mov     edx, ebp
    mov     ecx, 1                  ; dir 1: page-in (host -> VRAM)
    mov     r8d, [rsp]
    shl     r8d, 2
    lea     r8d, [r8d + r14d*2 + 1]
    shl     r8, 7
    add     r8, [kt_ka]
    call    kt_enqueue
.g_next:
    inc     dword [rsp]
    jmp     .g_lp
.g_done:
    call    kfd_mgpu_kick_all

    mov     rdi, r12
    call    radix_tier_xfer_done
    add     [ergo_kv_tier_stat_out_pages], rbx
    add     [ergo_kv_tier_stat_in_pages], rbp
    inc     qword [ergo_kv_tier_stat_flushes]
    lea     eax, [ebx + ebp]
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; PLASM_KV_HOST_TIER

section .note.GNU-stack noalloc noexec nowrite progbits
