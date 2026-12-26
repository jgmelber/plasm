; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/tests/smoke/kfd_smoke.asm - Zero-libc, Zero-ROCm /dev/kfd Smoke Test
;
; Uses reusable kfd.asm driver library to dispatch hand-assembled gfx1250-strict
; k_smoke (`out[tid] = tid * 3 + 0x1000`, 256 threads) on gfx1250.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%ifdef MGPU_TEST
extern kfd_mgpu_init
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini
extern kfd_print_str
extern kfd_print_hex64

%define MGPU_N_GPUS     8

section .rodata
m_start:        db 'KFD-GFX1250-MGPU: initializing 8x gfx1250 DPX GPUs (KFD nodes 2..9)...',10,0
m_pass:         db '*** KFD-GFX1250 8-GPU MGPU SMOKE PASS: 8x256 (2048/2048) gfx1250 DPX THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***',10,0
m_fail_stage:   db 'KFD-GFX1250-MGPU FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX1250-MGPU MISMATCH idx=',0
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

    mov edi,MGPU_N_GPUS
    call kfd_mgpu_init
    test rax,rax
    js .e_init

    ; Allocate 256 KiB shared coherent executable GTT mapped to all 8 GPUs
    mov rdi,0x40000
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .e_alloc
    mov rbx,rax

    ; Copy k_smoke kernel blob once at shared+OFF_CODE
    mov rdi,rbx
    lea rsi,[k_smoke_blob]
    mov ecx,K_SMOKE_SIZE
    rep movsb

    ; Per-GPU VRAM test alloc + kernarg setup + enqueue on all 8 GPUs
    xor r12d,r12d
.enq_lp:
    cmp r12d,MGPU_N_GPUS
    jge .do_sync

    ; Test private HBM4 allocation on GPU r12d
    mov edi,r12d
    mov rsi,0x10000
    mov edx,KFD_ALLOC_VRAM
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .e_vram

    ; kernarg[g] at rbx + OFF_KERNARG + g*0x100
    ; out[g] at rbx + OFF_OUT + g*0x1000
    ; base[g] = (g + 1) * 0x1000
    mov eax,r12d
    shl eax,8
    lea rdx,[rbx + OFF_KERNARG]
    add rdx,rax                 ; rdx = kernarg_va[g]

    mov eax,r12d
    shl eax,12
    lea rcx,[rbx + OFF_OUT]
    add rcx,rax                 ; rcx = out_va[g]
    mov [rdx+0],rcx

    mov eax,r12d
    inc eax
    shl eax,12
    mov [rdx+8],eax             ; base = (g+1)*0x1000

    mov edi,r12d                ; gpu
    lea rsi,[rbx + OFF_CODE]    ; desc_va
    ; rdx already = kernarg_va
    mov ecx,256                 ; grid_x
    mov r8d,256                 ; block_x
    xor r9d,r9d                 ; lds_bytes
    call kfd_mgpu_enqueue

    inc r12d
    jmp .enq_lp

.do_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .e_sync

    ; Verify 8 x 256 = 2048 dwords
    xor r12d,r12d
.chk_gpu:
    cmp r12d,MGPU_N_GPUS
    jge .all_ok
    mov eax,r12d
    shl eax,12
    lea rsi,[rbx + OFF_OUT]
    add rsi,rax
    mov r8d,r12d
    inc r8d
    shl r8d,12                  ; expected base = (g+1)*0x1000
    xor ecx,ecx
.chk_tid:
    mov eax,[rsi + rcx*4]
    lea edx,[ecx + ecx*2]
    add edx,r8d
    cmp eax,edx
    jne .mismatch
    inc ecx
    cmp ecx,256
    jb .chk_tid
    inc r12d
    jmp .chk_gpu

.all_ok:
    lea rdi,[m_pass]
    call kfd_print_str
    call kfd_mgpu_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.mismatch:
    push rax
    mov eax,r12d
    shl eax,8
    add eax,ecx
    push rax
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
    call kfd_mgpu_fini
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
.e_vram:
    mov edi,3
    mov rsi,r12
    jmp fail
.e_sync:
    mov edi,4
    mov rsi,rax
    jmp fail

%else
extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
m_start:        db 'KFD-GFX1250: initializing /dev/kfd + Direct PM4 queue (gfx1250 GPU0)...',10,0
m_pass:         db '*** KFD-GFX1250 SMOKE PASS: 256/256 gfx1250 THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***',10,0
m_fail_stage:   db 'KFD-GFX1250 FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX1250 MISMATCH tid=',0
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
%endif
