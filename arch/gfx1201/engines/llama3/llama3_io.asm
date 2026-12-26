; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "kfd_consts.inc"

global l3_uint, l3_fixed, l3_print_uint, l3_fail, l3_write

section .rodata
write_error: db 'llama3: write failed',10,0

section .text

l3_uint:
    xor edx,edx
    mov ecx,10
    div rcx
    test rax,rax
    jz .digit
    push rdx
    call l3_uint
    pop rdx
.digit:
    add dl,'0'
    mov [rdi],dl
    inc rdi
    ret

l3_fixed:
    xor edx,edx
    mov ecx,1000000
    div rcx
    push rdx
    call l3_uint
    pop rax
    mov byte [rdi],'.'
    lea r8,[rdi+1]
    add rdi,7
    mov rsi,rdi
    mov ecx,10
.frac:
    xor edx,edx
    div ecx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    cmp rsi,r8
    jne .frac
    ret

l3_print_uint:
    sub rsp,32
    mov rdi,rsp
    call l3_uint
    mov rdx,rdi
    sub rdx,rsp
    mov rsi,rsp
    mov edi,1
    call l3_write
    add rsp,32
    ret

l3_write:
    test rdx,rdx
    jz .done
.pending:
    mov eax,SYS_write
    syscall
    cmp rax,-4
    je .pending
    test rax,rax
    jle .error
    add rsi,rax
    sub rdx,rax
    jnz .pending
.done:
    ret
.error:
    lea rdi,[write_error]

l3_fail:
    mov rsi,rdi
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .print
    inc edx
    jmp .len
.print:
    mov edi,2
    mov eax,SYS_write
    syscall
    mov edi,1
    mov eax,SYS_exit
    syscall
