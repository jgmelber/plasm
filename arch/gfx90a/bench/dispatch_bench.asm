; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx90a/bench/dispatch_bench.asm - AQL dispatch overhead on MI250 / MI210 (gfx90a)
; For each (header, kernel, grid) in cfg: 200 warm-up dispatches + sync, then
; N back-to-back dispatches + one sync, timed with CLOCK_MONOTONIC.
; Checks k_store output outside the timed region. Prints hdr grid kern N ns (all hex).
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"
extern kfd_init, kfd_alloc, kfd_enqueue, kfd_sync, kfd_fini, kfd_print_str, kfd_print_hex64
global _start

%macro INCBIN_K 2
%1: incbin %2
%1_SZ equ $ - %1
%endmacro

section .rodata
align 16
INCBIN_K kb_empty, "build/k_empty.bin"
INCBIN_K kb_store, "build/k_store.bin"
INCBIN_K kb_load, "build/k_load.bin"
; header, grid (work-items), kernel (0 empty, 1 store, 2 load; +4 for a VRAM kernarg)
cfg:
    dd 0x0B02, 64, 2
    dd 0x0B02, 4096, 2
    dd 0x0B02, 65536, 2
    dd 0x0B02, 1048576, 2
    dd 0x0B02, 64, 1
    dd 0x0B02, 4096, 1
    dd 0x0B02, 65536, 1
    dd 0x0B02, 1048576, 1
    dd 0x0B02, 64, 6
    dd 0x0B02, 4096, 6
    dd 0x0B02, 65536, 6
    dd 0x0B02, 1048576, 6
    dd 0x0B02, 64, 5
    dd 0x0B02, 4096, 5
    dd 0x0B02, 65536, 5
    dd 0x0B02, 1048576, 5
cfg_end:
m_sp:   db ' ',0
m_nl:   db 10,0
m_err:  db 'bench: init/alloc/sync failed',10,0
m_mis:  db 'bench: k_store mismatch at gid=0x',0

section .bss
code:   resq 1
outb:   resq 1
karg:   resq 1
kargv:  resq 1
ts0:    resq 2
ts1:    resq 2

section .text
%define N_DISP 2000

; rdi = header, esi = grid, edx = kernel, ecx = count
run_n:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov ebx,ecx
.lp:
    mov rdi,[code]
    mov eax,r14d
    and eax,3
    shl eax,12
    add rdi,rax
    mov rsi,[karg]
    test r14d,4
    jz .kg
    mov rsi,[kargv]
.kg:
    mov edx,r13d
    mov ecx,64
    xor r8d,r8d
    mov r9d,r12d
    call kfd_enqueue
    dec ebx
    jnz .lp
    call kfd_sync
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

_start:
    call kfd_init
    test rax,rax
    js .err
    mov rdi,0x10000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .err
    mov [code],rax
    mov rdi,rax
    lea rsi,[kb_empty]
    mov ecx,kb_empty_SZ
    rep movsb
    mov rdi,[code]
    add rdi,0x1000
    lea rsi,[kb_store]
    mov ecx,kb_store_SZ
    rep movsb
    mov rdi,0x1000
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .err
    mov [karg],rax
    mov rdi,(1048576 * 4)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .err
    mov [outb],rax
    mov rdx,[karg]
    mov [rdx],rax
    mov rdi,[code]
    add rdi,0x2000
    lea rsi,[kb_load]
    mov ecx,kb_load_SZ
    rep movsb
    mov rdi,0x1000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .err
    mov [kargv],rax
    mov rdx,[outb]
    mov [rax],rdx

    lea r15,[cfg]
.cfg_lp:
    lea rax,[cfg_end]
    cmp r15,rax
    jae .done
    mov edi,[r15]
    mov esi,[r15+4]
    mov edx,[r15+8]
    mov ecx,200
    call run_n
    test rax,rax
    js .err
    test dword [r15+8],1
    jz .time
    mov rdi,[outb]
    mov ecx,[r15+4]
    mov eax,-1
    rep stosd
    sfence
.time:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts0]
    mov eax,SYS_clock_gettime
    syscall
    mov edi,[r15]
    mov esi,[r15+4]
    mov edx,[r15+8]
    mov ecx,N_DISP
    call run_n
    test rax,rax
    js .err
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts1]
    mov eax,SYS_clock_gettime
    syscall
    test dword [r15+8],1
    jz .print
    mov rdi,[outb]
    xor eax,eax
.check:
    cmp [rdi+rax*4],eax
    jne .mismatch
    inc eax
    cmp eax,[r15+4]
    jb .check
.print:
    mov edi,[r15]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov edi,[r15+4]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov edi,[r15+8]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov edi,N_DISP
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
    mov rax,[ts1]
    sub rax,[ts0]
    imul rax,rax,1000000000
    add rax,[ts1+8]
    sub rax,[ts0+8]
    mov rdi,rax
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    add r15,12
    jmp .cfg_lp
.done:
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
.mismatch:
    push rax
    lea rdi,[m_mis]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    jmp .fail
.err:
    lea rdi,[m_err]
.fail:
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
