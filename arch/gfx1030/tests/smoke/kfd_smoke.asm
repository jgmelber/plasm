; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/tests/smoke/kfd_smoke.asm - Zero-libc, Zero-ROCm /dev/kfd Smoke Test
;
; Uses reusable kfd.asm driver library to dispatch hand-assembled RDNA2
; k_smoke (`out[tid] = tid * 3 + 0x1000`, 256 threads) on AMD Navi 21.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
m_start:        db 'KFD-GFX1030: initializing /dev/kfd + PM4 queue...',10,0
m_pass:         db '*** KFD-GFX1030 SMOKE PASS: 256/256 RDNA2 THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***',10,0
m_fail_stage:   db 'KFD-GFX1030 FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX1030 MISMATCH tid=',0
m_nl:           db 10,0

align 64
k_smoke_blob:
    incbin "build/k_smoke.bin"
k_smoke_blob_end:
K_SMOKE_SIZE equ (k_smoke_blob_end - k_smoke_blob)

%define OFF_CODE        0x000000
%define OFF_KERNARG     0x001000
%define OFF_OUT         0x010000

section .text
global _start

fail:
    push rsi
    push rdi
    lea rdi,[m_fail_stage]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_fail_ret]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

_start:
    lea rdi,[m_start]
    call kfd_print_str

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 256 KiB executable coherent GTT arena
    mov rdi,0x40000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov rbx,rax                 ; arena base (CPU VA == GPU VA)

    ; Copy kernel blob at +OFF_CODE
    mov rdi,rbx
    lea rsi,[k_smoke_blob]
    mov ecx,K_SMOKE_SIZE
    rep movsb

    ; Populate kernarg: { u64 out_va, u32 base = 0x1000 }
    lea rax,[rbx+OFF_OUT]
    mov [rbx+OFF_KERNARG+0],rax
    mov dword [rbx+OFF_KERNARG+8],0x1000

    ; Dispatch 256 threads (1 workgroup of 256)
    lea rdi,[rbx+OFF_CODE]
    lea rsi,[rbx+OFF_KERNARG]
    mov edx,256
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e_disp

    ; Verify 256/256 output dwords
    lea rsi,[rbx+OFF_OUT]
    xor ecx,ecx
.chk:
    mov eax,[rsi+rcx*4]
    lea edx,[ecx+ecx*2+0x1000]
    cmp eax,edx
    jne .mismatch
    inc ecx
    cmp ecx,256
    jb .chk

    lea rdi,[m_pass]
    call kfd_print_str

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.mismatch:
    push rax
    push rcx
    lea rdi,[m_fail_mis]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_fail_ret]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    call kfd_fini
    mov edi,2
    mov eax,SYS_exit
    syscall

.e_init:
    mov edi,1
    mov rsi,rax
    jmp fail
.e_alloc:
    mov edi,2
    mov rsi,rax
    jmp fail
.e_disp:
    mov edi,3
    mov rsi,rax
    jmp fail
