; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/tests/hotswap/kfd_sim_glue.asm - system-call hook for the CPU-only test
;
; A -DKFD_SIM build of kfd.asm calls kfd_sim_syscall wherever the real runtime
; executes `syscall`. This glue keeps the register contract of the instruction
; (rax = number, rdi rsi rdx r10 r8 r9 = arguments, result in rax, rcx and r11
; clobbered, everything else preserved, including the SSE state) and forwards the
; call to a C-ABI function pointer that hs_sim.py installs in kfd_sim_hook:
;
;     long hook(long nr, long a1, long a2, long a3, long a4, long a5, long a6)
; ============================================================================

bits 64
default rel

section .data
global kfd_sim_hook
kfd_sim_hook:   dq 0

section .text
global kfd_sim_syscall
kfd_sim_syscall:
    push rbp
    mov rbp,rsp
    push rdi
    push rsi
    push rdx
    push r8
    push r9
    push r10
    and rsp,-16
    sub rsp,512
    fxsave [rsp]
    sub rsp,16
    mov [rsp],r9                ; 7th C argument
    mov r9,r8
    mov r8,r10
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov rdi,rax
    call [kfd_sim_hook]
    add rsp,16
    fxrstor [rsp]
    mov r10,[rbp-48]
    mov r9,[rbp-40]
    mov r8,[rbp-32]
    mov rdx,[rbp-24]
    mov rsi,[rbp-16]
    mov rdi,[rbp-8]
    mov rsp,rbp
    pop rbp
    ret

; kfd_sim_call_misaligned(rdi = routine): call a routine the way the SysV convention forbids
; (rsp + 8 not a multiple of 16 at its entry). Only for the test of the entry check itself.
global kfd_sim_call_misaligned
kfd_sim_call_misaligned:
    push rbx
    sub rsp,8
    call rdi
    add rsp,8
    pop rbx
    ret
