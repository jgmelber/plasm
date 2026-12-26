; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; arch/gfx1151/tests/qwen4ctx/kfd_c.asm - C ABI wrappers around the shim's kfd.asm for the QSA GPU tests.
; Each wrapper saves every SysV callee-saved register (rbx, rbp, r12..r15) around the call, so C code never
; depends on which registers a kfd_* routine happens to preserve.
;   int64_t  c_kfd_init(void);
;   uint64_t c_kfd_alloc(uint64_t size, uint32_t flags);                  /* VA == CPU pointer, 0 on failure */
;   int64_t  c_kfd_dispatch(uint64_t desc_va, uint64_t kernarg_va, uint32_t grid_x_threads,
;                           uint32_t block_x, uint32_t lds_bytes);        /* blocking, 0 ok, <0 timeout */
;   void     c_kfd_enqueue(uint64_t desc_va, uint64_t kernarg_va, uint32_t grid_x_threads,
;                          uint32_t block_x, uint32_t lds_bytes, uint32_t barrier);  /* queue, no wait */
;   int64_t  c_kfd_sync(void);                                            /* 0 ok, <0 timeout */
;   void     c_kfd_fini(void);
bits 64
default rel
extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_enqueue
extern kfd_sync
global c_kfd_init
global c_kfd_alloc
global c_kfd_dispatch
global c_kfd_fini
global c_kfd_enqueue
global c_kfd_sync

%macro SAVE 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
%endmacro
%macro RESTORE 0
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
%endmacro

section .text
c_kfd_init:
    SAVE
    call kfd_init
    RESTORE
    ret
c_kfd_alloc:
    SAVE
    call kfd_alloc
    RESTORE
    ret
c_kfd_dispatch:
    SAVE
    call kfd_dispatch
    RESTORE
    ret
c_kfd_fini:
    SAVE
    call kfd_fini
    RESTORE
    ret
c_kfd_enqueue:
    SAVE
    call kfd_enqueue
    RESTORE
    ret
c_kfd_sync:
    SAVE
    call kfd_sync
    RESTORE
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
