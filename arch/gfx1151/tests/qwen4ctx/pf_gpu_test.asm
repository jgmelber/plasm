; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; pf_gpu_test.asm - GPU harness for the chunked-prefill kernels (gfx1151, Plasm's raw /dev/kfd shim).
;
; pf_gpu_test <dir>: reads <dir>/in.bin (pf_gpu_check gen): header {u32 'PFT1', u32 n_disp,
; u64 data_size}, n_disp x 152-byte entries {u32 kid, grid_x, block_x, lds, reloc_mask, pad,
; u8 kernarg[128]} and the data region. Copies the data to a VRAM_PUBLIC BO, adds the BO address to
; every kernarg qword whose bit is set in reloc_mask, runs the entries in order (barrier between
; each), and writes the data region back to <dir>/out.bin. pf_gpu_check verify <dir> checks it.
; Kernel ids: 0..6 prefill kernels (build/pf_*.bin), 7..12 Plasm decode kernels (build/k_*.bin).
; Build (Halo, arch/gfx1151/tests/qwen4ctx/run_halo.sh): nasm -f elf64 + ld -static with kfd.asm.
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_enqueue, kfd_sync, kfd_print_str, kfd_print_hex64

%define MAX_DISP    4096
%define ENT_SZ      152
%define SLOT        0x4000
%define N_KERN      13

section .rodata
m_ok:   db 'PF GPU HARNESS OK dispatches=0x',0
m_fail: db 'PF GPU HARNESS FAIL code=0x',0
m_nl:   db 10,0
s_in:   db '/in.bin',0
s_out:  db '/out.bin',0
%macro KB 2
align 64
%1: incbin %2
%1_end:
%endmacro
KB b0,  "build/pf_gdn_scan.bin"
KB b1,  "build/pf_conv_c.bin"
KB b2,  "build/pf_misc_ple_gate.bin"
KB b3,  "build/pf_misc_ple_conv.bin"
KB b4,  "build/pf_misc_attn_dense.bin"
KB b5,  "build/pf_misc_rowdot.bin"
KB b6,  "build/pf_misc_mtp_pack.bin"
KB b7,  "build/k_delta128.bin"
KB b8,  "build/k_conv4_silu.bin"
KB b9,  "build/k_ple_conv_add.bin"
KB b10, "build/k_ple_gate.bin"
KB b11, "build/k_gqa_gate_fast.bin"
KB b12, "build/k_gemv_f32.bin"
align 8
blobs:  dq b0, b0_end, b1, b1_end, b2, b2_end, b3, b3_end, b4, b4_end, b5, b5_end, b6, b6_end
        dq b7, b7_end, b8, b8_end, b9, b9_end, b10, b10_end, b11, b11_end, b12, b12_end

section .bss
align 16
hdr:        resb 16
ents:       resb MAX_DISP * ENT_SZ
path:       resb 1024
code_bo:    resq 1
ka_bo:      resq 1
data_bo:    resq 1
dir_ptr:    resq 1

section .text
global _start

fail:                               ; rdi = code
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; mkpath(rsi = suffix) -> path = dir + suffix
mkpath:
    lea rdi,[path]
    mov rdx,[dir_ptr]
.c1:
    mov al,[rdx]
    test al,al
    jz .c2
    mov [rdi],al
    inc rdi
    inc rdx
    jmp .c1
.c2:
    mov al,[rsi]
    mov [rdi],al
    inc rdi
    inc rsi
    test al,al
    jnz .c2
    ret

; read_all(edi = fd, rsi = buf, rdx = n): exact read or fail 0x11
read_all:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    mov r14,rdx
.lp:
    test r14,r14
    jz .done
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .err
    add r13,rax
    sub r14,rax
    jmp .lp
.done:
    pop r14
    pop r13
    pop r12
    ret
.err:
    mov edi,0x11
    jmp fail

_start:
    mov rax,[rsp]
    cmp rax,2
    jb .usage
    mov rax,[rsp+16]
    mov [dir_ptr],rax
    call kfd_init
    test rax,rax
    js .e_init

    ; open in.bin, header + entries
    lea rsi,[s_in]
    call mkpath
    mov edi,AT_FDCWD
    lea rsi,[path]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_open
    mov r12,rax
    mov edi,r12d
    lea rsi,[hdr]
    mov edx,16
    call read_all
    cmp dword [hdr],0x31544650
    jne .e_hdr
    mov eax,[hdr+4]
    cmp eax,MAX_DISP
    ja .e_hdr
    imul rdx,rax,ENT_SZ
    mov edi,r12d
    lea rsi,[ents]
    call read_all

    ; buffers: code (13 x 16 KiB), kernargs (128 B each), data
    mov rdi,(N_KERN * SLOT)
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [code_bo],rax
    mov rdi,(MAX_DISP * 128)
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [ka_bo],rax
    mov rdi,[hdr+8]
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [data_bo],rax
    mov edi,r12d
    mov rsi,rax
    mov rdx,[hdr+8]
    call read_all
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; kernel blobs
    xor ecx,ecx
.blob:
    lea rax,[blobs]
    mov r8,rcx
    shl r8,4
    mov rsi,[rax+r8]
    mov rdx,[rax+r8+8]
    sub rdx,rsi
    cmp rdx,SLOT
    ja .e_blob
    mov rdi,rcx
    shl rdi,14
    add rdi,[code_bo]
    push rcx
    mov rcx,rdx
    rep movsb
    pop rcx
    inc ecx
    cmp ecx,N_KERN
    jb .blob

    ; dispatch loop
    xor r13d,r13d                       ; entry index
    lea r14,[ents]
.disp:
    cmp r13d,[hdr+4]
    jae .disp_done
    mov eax,[r14]
    cmp eax,N_KERN
    jae .e_kid
    ; kernarg: copy 128 B, relocate
    mov rdi,r13
    shl rdi,7
    add rdi,[ka_bo]
    mov r15,rdi
    lea rsi,[r14+24]
    mov ecx,128
    rep movsb
    mov ebx,[r14+16]                    ; reloc mask
    xor ecx,ecx
.rel:
    bt ebx,ecx
    jnc .rel_next
    mov rax,[data_bo]
    add [r15+rcx*8],rax
.rel_next:
    inc ecx
    cmp ecx,16
    jb .rel
    mov eax,[r14]
    mov rdi,rax
    shl rdi,14
    add rdi,[code_bo]
    mov rsi,r15
    mov edx,[r14+4]
    mov ecx,[r14+8]
    mov r8d,[r14+12]
    mov r9d,1
    call kfd_enqueue
    inc r13d
    add r14,ENT_SZ
    test r13d,511
    jnz .disp
    call kfd_sync
    test rax,rax
    js .e_sync
    jmp .disp
.disp_done:
    call kfd_sync
    test rax,rax
    js .e_sync

    ; out.bin = data region
    lea rsi,[s_out]
    call mkpath
    mov edi,AT_FDCWD
    lea rsi,[path]
    mov edx,(1 | 64 | 512)              ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_open
    mov r12,rax
    mov r13,[data_bo]
    mov r14,[hdr+8]
.wr:
    test r14,r14
    jz .wr_done
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_write
    syscall
    test rax,rax
    jle .e_write
    add r13,rax
    sub r14,rax
    jmp .wr
.wr_done:
    mov edi,r12d
    mov eax,SYS_close
    syscall
    lea rdi,[m_ok]
    call kfd_print_str
    mov edi,[hdr+4]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    xor edi,edi
    mov eax,SYS_exit
    syscall

.usage:  mov edi,0x01
         jmp fail
.e_init: cmp rax,-18                ; KFD_E_QSTART_* (-16..-18): the queue-start fault, exit 3 (retried)
         jl .e_init2
         cmp rax,-16
         jg .e_init2
         mov edi,3
         mov eax,SYS_exit
         syscall
.e_init2: mov edi,0x02
         jmp fail
.e_open: mov edi,0x03
         jmp fail
.e_hdr:  mov edi,0x04
         jmp fail
.e_alloc: mov edi,0x05
         jmp fail
.e_blob: mov edi,0x06
         jmp fail
.e_kid:  mov edi,0x07
         jmp fail
.e_sync: mov edi,0x08
         jmp fail
.e_write: mov edi,0x09
         jmp fail
