; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "llama3_consts.inc"

extern ranks, split, kfd_mgpu_download
extern l3_gpu_fail, l3_uint, l3_fixed, l3_write
global l3_dump

section .rodata
err_transfer:   db 'llama3: logit download failed',10,0
err_logit:      db 'llama3: invalid logit',10,0
err_max:        db 'llama3: GPU argmax disagrees with downloaded logits',10,0
million:        dq 1000000.0

section .bss
alignb 64
logits:         resd L3_MAX_VOCAB
top5:           resq 5
line:           resb 256

section .text

l3_dump:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13d,edi
    mov r14d,esi
    mov r15d,edx
    lea rdi,[top5]
    mov rax,0xffffffffff800000
    mov ecx,5
    rep stosq
    lea r12,[ranks]
.rank:
    mov edi,[r12+Rank.index]
    lea rsi,[logits]
    mov rdx,[r12+Rank.logits]
    mov ecx,[r12+Rank.rows]
    shl ecx,2
    call kfd_mgpu_download
    test rax,rax
    js .bad_transfer

    lea rbx,[logits]
    mov ecx,[r12+Rank.rows]
    mov esi,[r12+Rank.first_id]
    lea rdi,[top5]
.scan:
    mov eax,[rbx]
    and eax,0x7fffffff
    cmp eax,0x7f800000
    jae .bad_logit
    movss xmm0,[rbx]
    lea rdx,[rdi+4*8]
    ucomiss xmm0,[rdx]
    jbe .next
.insert:
    cmp rdx,rdi
    je .save
    ucomiss xmm0,[rdx-8]
    jbe .save
    mov rax,[rdx-8]
    mov [rdx],rax
    sub rdx,8
    jmp .insert
.save:
    movss [rdx],xmm0
    mov [rdx+4],esi
.next:
    add rbx,4
    inc esi
    dec ecx
    jnz .scan
    mov eax,[r12+Rank.index]
    inc eax
    add r12,Rank_size
    cmp eax,[split+Split.tp]
    jb .rank
    cmp [top5+4],r15d
    jne .bad_max

    lea rdi,[line]
    mov eax,r14d
    call l3_uint
    lea rbx,[top5]
    mov r12d,5
.pair:
    mov al,' '
    stosb
    mov eax,[rbx+4]
    call l3_uint
    mov al,':'
    stosb
    mov eax,[rbx]
    test eax,eax
    jns .absolute
    mov byte [rdi],'-'
    inc rdi
    and eax,0x7fffffff
.absolute:
    movd xmm0,eax
    cvtss2sd xmm0,xmm0
    mulsd xmm0,[million]
    cvtsd2si rax,xmm0
    test rax,rax
    js .bad_logit
    call l3_fixed
    add rbx,8
    dec r12d
    jnz .pair
    mov al,10
    stosb
    mov rdx,rdi
    lea rsi,[line]
    sub rdx,rsi
    mov edi,r13d
    call l3_write
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad_transfer:
    lea rdi,[err_transfer]
    jmp l3_gpu_fail
.bad_logit:
    lea rdi,[err_logit]
    jmp l3_gpu_fail
.bad_max:
    lea rdi,[err_max]
    jmp l3_gpu_fail
