; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/tests/smoke/kfd_smoke.asm - Zero-libc, Zero-ROCm /dev/kfd Smoke Test
;
; Uses reusable kfd.asm driver library to dispatch hand-assembled RDNA4
; k_smoke (`out[tid] = tid * 3 + 0x1000`, 256 threads) on AMD Navi 48.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%ifdef MGPU_TEST
extern kfd_mgpu_init
extern kfd_mgpu_count
extern kfd_mgpu_p2p
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_upload
extern kfd_mgpu_download
extern kfd_mgpu_load_code
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini
extern kfd_print_str
extern kfd_print_hex64

%define SLOT_BYTES      4096
%define PRIVATE_VA      0
%define PRODUCER_ARGS   16
%define CONSUMER_ARGS   64
%define PRODUCER_OUT    (CONSUMER_ARGS + 8)
%define CONSUMER_OUT    2048
%define PRIVATE_BYTES   (16 + 256*4)

section .rodata
m_pass:         db 'kfd_mgpu_smoke PASS gpus=',0
m_fail:         db 'kfd_mgpu_smoke FAIL stage=',0
m_gpu:          db ' gpu=',0
m_peers:        db 'kfd_mgpu_smoke p2p_pairs=0x',0
m_nl:           db 10,0
align 256
k_smoke_blob:
    incbin "build/k_smoke.bin"
K_SMOKE_SIZE equ $ - k_smoke_blob

section .bss
private_data:   resb PRIVATE_BYTES
peer_pairs:     resd 1
count_str:      resb 3

section .text
global _start

enqueue_smoke:
    lea rsi,[k_smoke_blob]
    mov ecx,256
    mov r8d,256
    xor r9d,r9d
    jmp kfd_mgpu_enqueue

check_pattern:
    xor ecx,ecx
.next:
    lea eax,[rcx+rcx*2]
    add eax,esi
    cmp [rdi+rcx*4],eax
    jne .done
    inc ecx
    cmp ecx,256
    jb .next
.done:
    ret

_start:
    xor r12d,r12d
    xor r15d,r15d
    mov edi,KFD_MGPU_ALL_VISIBLE
    cmp qword [rsp],1
    je .init
    cmp qword [rsp],2
    jne .fail
    mov rsi,[rsp+16]
    movzx edi,byte [rsi]
    sub edi,'0'
    lea eax,[rdi-1]
    cmp eax,8
    jae .fail
    cmp byte [rsi+1],0
    jne .fail
.init:
    inc r15d
    call kfd_mgpu_init
    test rax,rax
    js .fail
    call kfd_mgpu_count
    mov r13d,eax
    inc r15d
    lea rdi,[k_smoke_blob]
    mov esi,K_SMOKE_SIZE
    call kfd_mgpu_load_code
    test rax,rax
    js .fail
    inc r15d
    imul edi,r13d,SLOT_BYTES
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .fail
    mov r14,rax
    mov rbx,rax
    mov rdi,rax
    imul ecx,r13d,SLOT_BYTES / 8
    xor eax,eax
    rep stosq

.producer:
    mov r15d,4
    mov edi,r12d
    mov esi,PRIVATE_BYTES
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .fail
    mov [rbx+PRIVATE_VA],rax
    lea ebp,[r12+1]
    shl ebp,12
    lea rdx,[private_data]
    lea rcx,[rax+16]
    mov [rdx],rcx
    mov [rdx+8],ebp
    lea rdi,[rdx+12]
    mov eax,0x5aa51234
    mov ecx,257
    rep stosd
    inc r15d
    mov edi,r12d
    mov rsi,[rbx+PRIVATE_VA]
    mov ecx,PRIVATE_BYTES
    call kfd_mgpu_upload
    test rax,rax
    js .fail
    inc r15d
    mov edi,r12d
    mov rdx,[rbx+PRIVATE_VA]
    call enqueue_smoke
    test rax,rax
    js .fail

    lea rax,[rbx+CONSUMER_OUT]
    mov [rbx+CONSUMER_ARGS],rax
    lea rdx,[rbx+PRODUCER_ARGS]
    lea rax,[rbx+PRODUCER_OUT]
    mov [rdx],rax
    lea eax,[rbp+0x10000]
    mov [rdx+8],eax
    mov edi,r12d
    call enqueue_smoke
    test rax,rax
    js .fail
    add rbx,SLOT_BYTES
    inc r12d
    cmp r12d,r13d
    jb .producer
    inc r15d
    call kfd_mgpu_sync_all
    test rax,rax
    js .fail

    ; The producer wrote the next GPU's kernarg.base, not just a CPU result.
    inc r15d
    xor r12d,r12d
    mov rbx,r14
.consumer:
    lea edi,[r12+1]
    cmp edi,r13d
    jb .dispatch
    xor edi,edi
.dispatch:
    lea rdx,[rbx+CONSUMER_ARGS]
    call enqueue_smoke
    test rax,rax
    js .fail
    add rbx,SLOT_BYTES
    inc r12d
    cmp r12d,r13d
    jb .consumer
    inc r15d
    call kfd_mgpu_sync_all
    test rax,rax
    js .fail

    xor r12d,r12d
    mov rbx,r14
.verify:
    mov r15d,10
    mov edi,r12d
    lea rsi,[private_data]
    mov rdx,[rbx+PRIVATE_VA]
    mov ecx,PRIVATE_BYTES
    call kfd_mgpu_download
    test rax,rax
    js .fail
    inc r15d
    lea ebp,[r12+1]
    shl ebp,12
    cmp [private_data+8],ebp
    jne .fail
    cmp dword [private_data+12],0x5aa51234
    jne .fail
    lea rdi,[private_data+16]
    mov esi,ebp
    call check_pattern
    jne .fail
    inc r15d
    lea rdi,[rbx+PRODUCER_OUT]
    lea esi,[rbp+0x10000]
    call check_pattern
    jne .fail
    inc r15d
    lea rdi,[rbx+CONSUMER_OUT]
    call check_pattern
    jne .fail
    add rbx,SLOT_BYTES
    inc r12d
    cmp r12d,r13d
    jb .verify

    cmp r13d,2
    jb .pass
    xor r12d,r12d
    mov rbx,r14
.peer_owner:
    xor ebp,ebp
.incoming:
    cmp ebp,r12d
    je .next_link
    mov edi,ebp
    mov esi,r12d
    call kfd_mgpu_p2p
    test eax,eax
    jz .next_owner
.next_link:
    inc ebp
    cmp ebp,r13d
    jb .incoming

    mov r15d,14
    mov edi,r12d
    mov esi,8 + 256*4
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .fail
    mov [rbx+PRIVATE_VA],rax
    mov rsi,rax
    add rax,8
    mov [rbx+PRODUCER_ARGS],rax
    mov edi,r12d
    lea rdx,[rbx+CONSUMER_ARGS]
    mov ecx,8
    call kfd_mgpu_upload
    test rax,rax
    js .fail

    xor ebp,ebp
.peer_write:
    cmp ebp,r12d
    je .next_writer
    mov r15d,15
    mov edi,ebp
    lea rdx,[rbx+PRODUCER_ARGS]
    mov eax,ebp
    shl eax,16
    lea eax,[rax+r12+0x200000]
    mov [rdx+8],eax
    call enqueue_smoke
    test rax,rax
    js .fail
    mov edi,ebp
    call kfd_mgpu_sync
    test rax,rax
    js .fail

    inc r15d
    mov edi,r12d
    mov rdx,[rbx+PRIVATE_VA]
    call enqueue_smoke
    test rax,rax
    js .fail
    mov edi,r12d
    lea rsi,[private_data]
    mov rdx,[rbx+PRODUCER_ARGS]
    mov ecx,256*4
    call kfd_mgpu_download
    test rax,rax
    js .fail
    inc r15d
    lea rdi,[private_data]
    mov esi,[rbx+PRODUCER_ARGS+8]
    call check_pattern
    jne .fail
    inc r15d
    lea rdi,[rbx+CONSUMER_OUT]
    call check_pattern
    jne .fail
    inc dword [peer_pairs]
.next_writer:
    inc ebp
    cmp ebp,r13d
    jb .peer_write
.next_owner:
    add rbx,SLOT_BYTES
    inc r12d
    cmp r12d,r13d
    jb .peer_owner
    cmp dword [peer_pairs],0
    je .pass
    lea rdi,[m_peers]
    call kfd_print_str
    mov edi,[peer_pairs]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
.pass:
    call kfd_mgpu_fini
    lea rdi,[m_pass]
    call kfd_print_str
    lea eax,[r13+'0']
    mov [count_str],al
    mov byte [count_str+1],10
    lea rdi,[count_str]
    call kfd_print_str
    xor edi,edi
    mov eax,SYS_exit
    syscall
.fail:
    lea rdi,[m_fail]
    call kfd_print_str
    mov edi,r15d
    call kfd_print_hex64
    lea rdi,[m_gpu]
    call kfd_print_str
    mov edi,r12d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    call kfd_mgpu_fini
    mov edi,1
    mov eax,SYS_exit
    syscall

%else
extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
m_start:        db 'KFD-GFX1201: initializing /dev/kfd + AQL queue...',10,0
m_pass:         db '*** KFD-GFX1201 SMOKE PASS: 256/256 RDNA4 THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***',10,0
m_fail_stage:   db 'KFD-GFX1201 FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX1201 MISMATCH tid=',0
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
