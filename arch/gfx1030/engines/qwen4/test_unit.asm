; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

section .rodata
p_in:  db 'build/unit_in.bin',0
p_out: db 'build/unit_out.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_q5, "build/k_moe_q5k.bin"
KBIN bk_q6, "build/k_moe_q6k.bin"
KBIN bk_iq, "build/k_moe_iq4xs.bin"
KBIN bk_rt, "build/k_moe_router.bin"
KBIN bk_dn, "build/k_delta128.bin"

section .text
global _start
_start:
    call kfd_init
    mov rdi,0x300000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax                 ; +0..0x7FFF kernels, +0x8000 kernarg, +0x10000 in, +0x60000 out, +0x100000 gdn_state

    %macro CPK 2
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
    %endmacro
    CPK 0x0000, bk_q5
    CPK 0x1000, bk_q6
    CPK 0x2000, bk_iq
    CPK 0x3000, bk_rt
    CPK 0x4000, bk_dn

    ; Zero GDN state (2 MiB)
    lea rdi,[rbx+0x100000]
    xor eax,eax
    mov ecx,0x200000 / 8
    rep stosq

    ; Read build/unit_in.bin (0x40000 bytes)
    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
    lea r13,[rbx+0x10000]
    mov r14,0x40000
.rd:
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_read
    syscall
    add r13,rax
    sub r14,rax
    jnz .rd
    mov edi,r12d
    mov eax,SYS_close
    syscall

    lea r13,[rbx+0x10000]       ; in
    lea r14,[rbx+0x60000]       ; out
    lea r15,[rbx+0x8000]        ; kernarg

    ; 1. k_moe_q5k (slot=3 -> exp=1, stride=5632)
    lea rax,[r14+0x0000]
    mov [r15+0x00],rax
    lea rax,[r13+0x01000]
    mov [r15+0x08],rax
    lea rax,[r13+0x00000]
    mov [r15+0x10],rax
    lea rax,[r13+0x0D000]
    mov [r15+0x18],rax
    mov qword [r15+0x20],0
    mov dword [r15+0x28],32
    mov dword [r15+0x2C],256
    mov dword [r15+0x30],3
    mov dword [r15+0x34],5632
    lea rdi,[rbx+0x0000]
    mov rsi,r15
    mov edx,32*32
    mov ecx,32
    xor r8d,r8d
    call kfd_dispatch

    ; 2. k_moe_q6k (stride=6720)
    lea rax,[r14+0x1000]
    mov [r15+0x00],rax
    lea rax,[r13+0x05000]
    mov [r15+0x08],rax
    mov dword [r15+0x34],6720
    lea rdi,[rbx+0x1000]
    mov rsi,r15
    mov edx,32*32
    mov ecx,32
    xor r8d,r8d
    call kfd_dispatch

    ; 3. k_moe_iq4xs (stride=4352)
    lea rax,[r14+0x2000]
    mov [r15+0x00],rax
    lea rax,[r13+0x09000]
    mov [r15+0x08],rax
    mov dword [r15+0x34],4352
    lea rdi,[rbx+0x2000]
    mov rsi,r15
    mov edx,32*32
    mov ecx,32
    xor r8d,r8d
    call kfd_dispatch

    ; 4. k_moe_router
    lea rax,[r14+0x3000]
    mov [r15+0x00],rax
    lea rax,[r14+0x3100]
    mov [r15+0x08],rax
    lea rax,[r13+0x0E000]
    mov [r15+0x10],rax
    lea rdi,[rbx+0x3000]
    mov rsi,r15
    mov edx,256
    mov ecx,256
    mov r8d,3072
    call kfd_dispatch

    ; 5. k_delta128
    lea rax,[r14+0x4000]
    mov [r15+0x00],rax
    lea rax,[r13+0x10000]
    mov [r15+0x08],rax
    lea rax,[r13+0x18000]
    mov [r15+0x10],rax
    lea rax,[r13+0x1C000]
    mov [r15+0x18],rax
    lea rax,[rbx+0x100000]
    mov [r15+0x20],rax
    lea rax,[r13+0x1C200]
    mov [r15+0x28],rax
    lea rax,[r13+0x1C400]
    mov [r15+0x30],rax
    lea rax,[r13+0x1C600]
    mov [r15+0x38],rax
    lea rdi,[rbx+0x4000]
    mov rsi,r15
    mov edx,32*128
    mov ecx,128
    mov r8d,2048
    call kfd_dispatch

    ; Write build/unit_out.bin (0x20000 bytes)
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    mov rsi,r14
    mov rdx,0x20000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
