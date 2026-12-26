; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "kfd_consts.inc"
%include "llama3_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini
extern l3_fail, l3_write
global _start

%define ARGS          0x2000
%define PARTIALS      0x3000
%define INPUT         0x4000
%define QKV           1536
%define QKV_BYTES     (12 * 128 * 4)
%define LOGITS        (QKV + QKV_BYTES)
%define ROWS          8
%define BLOCKS        (14336 / 32)
%define ACTIVATION    (LOGITS + 128256 * 4)
%define MATRIX        (ACTIVATION + BLOCKS * 40)
%define MATRIX_BYTES  (ROWS * BLOCKS * 34)
%define INPUT_BYTES   (MATRIX + 4 * MATRIX_BYTES)
%define OUTPUT        (INPUT + INPUT_BYTES)
%define K_CACHE       (4 * QKV_BYTES)
%define V_CACHE       (K_CACHE + 257 * 2 * 128 * 4)
%define RESULTS       (V_CACHE + 257 * 2 * 128 * 4)
%define PROJECTIONS   (RESULTS + 6 * 8)
%define OUTPUT_BYTES  (PROJECTIONS + 15 * ROWS * 4)

section .rodata
input_file:     db 'build/test_inputs.bin',0
output_file:    db 'build/test_outputs.bin',0
err_kfd:        db 'llama3 test: KFD initialization or allocation failed',10,0
err_file:       db 'llama3 test: cannot read input or create output',10,0
err_dispatch:   db 'llama3 test: dispatch failed',10,0

align 256
rope:
    incbin "build/k_l3_rope_kv.bin"
align 256
argmax:
    incbin "build/k_l3_argmax.bin"
align 256
projection:
    incbin "build/k_l3_projection.bin"
code_end:

section .text

%macro run_kernel 3-4 0
    lea rdi,[rbx+(%1-rope)]
    mov rsi,r15
    mov edx,%2
    mov ecx,%3
    mov r8d,%4
    call kfd_dispatch
    test rax,rax
    js .dispatch_error
%endmacro

%macro test_projection 2
%assign rank_id 0
%rep %2
    lea rax,[r14+PROJECTIONS+(%2-1+rank_id)*ROWS*4]
    mov [r15],rax
    lea rax,[r13+MATRIX+%1*MATRIX_BYTES+rank_id*(MATRIX_BYTES/%2)]
    mov [r15+8],rax
    lea rax,[r13+ACTIVATION+rank_id*(BLOCKS*40/%2)]
    mov [r15+16],rax
    mov dword [r15+24],ROWS
    mov dword [r15+28],BLOCKS*32/%2
    mov dword [r15+44],3-%1
    run_kernel projection, ROWS*256/%2, 256/%2, 32
%assign rank_id rank_id+1
%endrep
%endmacro

%macro test_rope 2
    lea rdi,[r14+%1*QKV_BYTES]
    mov [r15],rdi
    lea rsi,[r13+QKV]
    mov ecx,QKV_BYTES/8
    rep movsq
    mov dword [r15+32],%2
    lea rax,[r13+512+%1*256]
    mov [r15+48],rax
    run_kernel rope, 10*64, 64
%endmacro

%macro test_argmax 4
    lea rax,[rbx+PARTIALS]
    mov [r15],rax
    lea rax,[r13+LOGITS+%2*4]
    mov [r15+8],rax
    mov dword [r15+16],%3
    mov dword [r15+20],%4
    mov dword [r15+24],L3_ARGMAX_WAVES*32
    run_kernel argmax, L3_ARGMAX_WAVES*32, 32

    lea rax,[r14+RESULTS+%1*8]
    mov [r15],rax
    lea rax,[rbx+PARTIALS]
    mov [r15+8],rax
    mov dword [r15+16],L3_ARGMAX_WAVES
    mov dword [r15+20],-1
    mov dword [r15+24],32
    run_kernel argmax, 32, 32
%endmacro

_start:
    call kfd_init
    test rax,rax
    js .init_error
    mov edi,OUTPUT+OUTPUT_BYTES
    mov esi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .init_error
    mov rbx,rax
    lea r13,[rbx+INPUT]
    lea r14,[rbx+OUTPUT]
    lea r15,[rbx+ARGS]
    mov rdi,rbx
    lea rsi,[rope]
    mov ecx,code_end-rope
    rep movsb

    mov edi,AT_FDCWD
    lea rsi,[input_file]
    mov edx,O_RDONLY
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .file_error
    mov edi,eax
    mov rsi,r13
    mov edx,INPUT_BYTES
.read:
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .file_error
    add rsi,rax
    sub rdx,rax
    jnz .read
    mov eax,SYS_close
    syscall

    mov rdi,r14
    mov eax,0x7fc00000
    mov ecx,OUTPUT_BYTES/4
    rep stosd
    lea rax,[r14+K_CACHE]
    mov [r15+8],rax
    lea rax,[r14+V_CACHE]
    mov [r15+16],rax
    mov rax,r13
    mov [r15+24],rax
    mov dword [r15+36],8
    mov dword [r15+40],2
    mov dword [r15+44],128
    test_rope 0, 0
    test_rope 1, 19
    test_rope 2, 127
    test_rope 3, 255

    test_argmax 0, 0, 128256, 0
    test_argmax 1, 6000, 122256, 6000
    test_argmax 2, 18000, 110256, 18000
    test_argmax 3, 0, 7, 498
    test_argmax 4, 7, 31, 30100
    test_argmax 5, 4095, 2, 124001

    test_projection 0, 1
    test_projection 1, 2
    test_projection 2, 4
    test_projection 3, 8

    mov edi,AT_FDCWD
    lea rsi,[output_file]
    mov edx,0o1101
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .file_error
    mov edi,eax
    mov rsi,r14
    mov edx,OUTPUT_BYTES
    call l3_write
    mov eax,SYS_close
    syscall
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
.init_error:
    fail err_kfd
.file_error:
    fail err_file
.dispatch_error:
    fail err_dispatch
