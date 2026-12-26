; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1151/tests/p1/p1_smoke.asm - P1 test of the gfx1151 host runtime (zero libc, raw /dev/kfd).
;
; Stage A: the Plasm smoke test on gfx1151: allocate, create the PM4 queue, dispatch one kernel
;          (out[tid] = tid*3 + 0x1000, 256 threads), wait on the RELEASE_MEM fence, check 256 dwords.
; Stage B: engine-style batches: 20,000 dependent dispatches of k_add1 (8 WG x 256) with the BAR
;          flag and auto-kicks, in 20 fenced batches of 1,000 (about 2.9 ring wraps).
;          Checks 2048 dwords = 20000.
;          The buffer is KFD_ALLOC_VRAM_PUBLIC (GTT, GL2-cached on the APU), as engine activations.
; Stage C: four 1 GiB KFD_ALLOC_VRAM_PUBLIC BOs (the engines' weight allocation); CPU writes the
;          last 8 KiB of the fourth BO, one k_add1 dispatch, CPU checks the result.
; Stage Q: no shader: only the init packets and the fence. Isolates the queue from the kernel.
; Exit code: 0 pass; 19 stage Q fence timeout; 10+stage on a failed call; 20+stage on a wrong value.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"

extern kfd_init
extern kfd_lazy_start
extern kfd_queue_create
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern gpu_id
extern gfx_ver
extern cwsr_size
extern ctl_stack_sz
extern dbg_size
extern cwsr_total
extern queue_id
extern doorbell_raw
extern va_ring
extern va_ptrs
extern va_sig
extern kfd_emit_raw
extern kfd_kick
extern kfd_clock_probe
extern rt_enable_ret

%define N_CHAIN     20000
%define N_BATCH     1000
%define OFF_CODE_S  0x000000            ; k_smoke blob
%define OFF_CODE_A  0x001000            ; k_add1 blob
%define OFF_KARG_S  0x002000
%define OFF_KARG_B  0x002100
%define OFF_KARG_C  0x002200
%define OFF_OUT     0x010000
%define GIB         0x40000000

section .rodata
m_start:  db 'P1 gfx1151: kfd_init...',10,0
m_info1:  db 'gpu_id=0x',0
m_info2:  db ' gfx_target_version=0x',0
m_info3:  db ' cwsr_size=0x',0
m_info4:  db ' ctl_stack=0x',0
m_info5:  db ' dbg=0x',0
m_info6:  db ' cwsr_bo=0x',0
m_info7:  db ' queue_id=0x',0
m_info8:  db ' doorbell_offset=0x',0
m_info9:  db ' runtime_enable=0x',0
m_passQ:  db 'P1 STAGE Q PASS: queue runs (init packets, flush, fence) with no shader',10,0
m_nopi:   db 'mode n: init packets replaced by NOPs',10,0
m_mk_ok:  db 'P1 MARKER seen: CP executed WRITE_DATA; rptr=0x',0
m_mk_no:  db 'P1 MARKER NOT seen after the poll; rptr=0x',0
m_wptr:   db ' wptr=0x',0
m_passA:  db 'P1 STAGE A PASS: 256/256 dwords (one dispatch, fence)',10,0
m_passB:  db 'P1 STAGE B PASS: 2048/2048 dwords = 20000 after 20000 dependent dispatches',10,0
m_passC:  db 'P1 STAGE C PASS: 4 x 1 GiB VRAM_PUBLIC BOs, GPU read-modify-write at +4 GiB-8 KiB',10,0
m_fail:   db 'P1 FAIL stage=',0
m_ret:    db ' value=0x',0
m_idx:    db ' index=0x',0
m_nl:     db 10,0

align 256
k_smoke_blob:
    incbin "build/k_smoke.bin"
k_smoke_end:
align 256
k_add1_blob:
    incbin "build/k_add1.bin"
k_add1_end:

section .bss
mode:     resq 1
mkpkt:    resd 8
arena:    resq 1
bufB:     resq 1
bigC:     resq 1

section .text
global _start

; fail(edi = exit code, rsi = value, rdx = index)
fail:
    push rdx
    push rsi
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    mov rdi,[rsp]
    call kfd_print_hex64
    lea rdi,[m_ret]
    call kfd_print_str
    mov rdi,[rsp+8]
    call kfd_print_hex64
    lea rdi,[m_idx]
    call kfd_print_str
    mov rdi,[rsp+16]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rdi
    add rsp,16
    mov eax,SYS_exit
    syscall

%macro PRINT_KV 2                   ; label, u32 symbol
    lea rdi,[%1]
    call kfd_print_str
    mov edi,[rel %2]
    call kfd_print_hex64
%endmacro

_start:
    mov qword [mode],0
    cmp qword [rsp],2
    jb .nomode
    mov rax,[rsp+16]                ; argv[1]
    movzx eax,byte [rax]
    mov [mode],rax
.nomode:
    lea rdi,[m_start]
    call kfd_print_str
    mov dword [rel kfd_lazy_start],1  ; kfd_init must not start the queue: P1 studies the first kick itself
    call kfd_init
    test rax,rax
    js .e_init
    ; Create the queue now (with the runtime's start helper), without the verified start
    call kfd_queue_create
    test rax,rax
    js .e_init
    PRINT_KV m_info1, gpu_id
    PRINT_KV m_info2, gfx_ver
    PRINT_KV m_info3, cwsr_size
    PRINT_KV m_info4, ctl_stack_sz
    PRINT_KV m_info5, dbg_size
    lea rdi,[m_info6]
    call kfd_print_str
    mov rdi,[rel cwsr_total]
    call kfd_print_hex64
    PRINT_KV m_info7, queue_id
    lea rdi,[m_info8]
    call kfd_print_str
    mov rdi,[rel doorbell_raw]
    call kfd_print_hex64
    lea rdi,[m_info9]
    call kfd_print_str
    mov rdi,[rel rt_enable_ret]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    ; ---------------- Mode n: NOP out the init packets (ring dwords 0..31) ----------------
    cmp qword [mode],'n'
    jne .keep_init
    mov rdi,[rel va_ring]
    mov eax,PM4_NOP_1DW
    mov ecx,32
    rep stosd
    lea rdi,[m_nopi]
    call kfd_print_str
.keep_init:

    ; Mode c: one AMDKFD_IOC_GET_CLOCK_COUNTERS (kfd_ioctl.h, ioctl 0x05) before the first kick.
    ; The kernel reads the GPU clock for it. Diagnostic for the cold-start stall.
    cmp qword [mode],'c'
    jne .no_clk
    call kfd_clock_probe
.no_clk:
    ; Mode a: skip stages M and Q, so the first kick carries init + acquire + dispatch + fence,
    ; exactly as in Plasm's kfd_smoke and in P1 runs 1-2.
    cmp qword [mode],'a'
    je .stageA

    ; ---------------- Stage M: marker ----------------
    ; WRITE_DATA (nvd.h:106-121): DST_SEL(5) memory, WR_CONFIRM; 0x4D4B5231 to fence page + 8.
    mov dword [mkpkt+0],0xC0033700    ; PACKET3(WRITE_DATA 0x37, 3)
    mov dword [mkpkt+4],0x00100500    ; DST_SEL(5) | WR_CONFIRM
    mov rax,[rel va_sig]
    add rax,8
    mov [mkpkt+8],eax
    shr rax,32
    mov [mkpkt+12],eax
    mov dword [mkpkt+16],0x4D4B5231
    lea rdi,[mkpkt]
    mov esi,5
    call kfd_emit_raw
    call kfd_kick
    mov rbx,[rel va_sig]
    mov ecx,200000000
.mk_wait:
    cmp dword [rbx+8],0x4D4B5231
    je .mk_ok
    pause
    dec ecx
    jnz .mk_wait
    lea rdi,[m_mk_no]
    jmp .mk_print
.mk_ok:
    lea rdi,[m_mk_ok]
.mk_print:
    call kfd_print_str
    mov rax,[rel va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    lea rdi,[m_wptr]
    call kfd_print_str
    mov rax,[rel va_ptrs]
    mov rdi,[rax]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    ; ---------------- Stage Q ----------------
    ; No shader: the init packets plus CS_PARTIAL_FLUSH + RELEASE_MEM. A pass proves the queue is
    ; mapped, the CP reads the ring, and the fence reaches host memory.
    call kfd_sync
    test rax,rax
    js .e_syncQ
    lea rdi,[m_passQ]
    call kfd_print_str

    ; ---------------- Stage A ----------------
.stageA:
    mov rdi,0x40000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e_allocA
    mov [arena],rax
    mov rbx,rax
    lea rdi,[rbx+OFF_CODE_S]
    lea rsi,[k_smoke_blob]
    mov ecx,k_smoke_end - k_smoke_blob
    rep movsb
    lea rdi,[rbx+OFF_CODE_A]
    lea rsi,[k_add1_blob]
    mov ecx,k_add1_end - k_add1_blob
    rep movsb
    lea rax,[rbx+OFF_OUT]
    mov [rbx+OFF_KARG_S+0],rax
    mov dword [rbx+OFF_KARG_S+8],0x1000
    lea rdi,[rbx+OFF_CODE_S]
    lea rsi,[rbx+OFF_KARG_S]
    mov edx,256
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e_dispA
    lea rsi,[rbx+OFF_OUT]
    xor ecx,ecx
.chkA:
    mov eax,[rsi+rcx*4]
    lea edx,[ecx+ecx*2+0x1000]
    cmp eax,edx
    jne .misA
    inc ecx
    cmp ecx,256
    jb .chkA
    lea rdi,[m_passA]
    call kfd_print_str

    ; ---------------- Stage B ----------------
    mov rdi,8192
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_allocB
    mov [bufB],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,8192/8
    rep stosq
    mov rbx,[arena]
    mov rax,[bufB]
    mov [rbx+OFF_KARG_B],rax
    ; kfd_enqueue does not check the read pointer, so one batch must fit in the 512 KiB ring
    ; (Plasm's engines queue about 912 dispatches per verify step). 20 batches of 1,000
    ; dispatches x 19 dwords = 380,000 dwords: about 2.9 ring wraps, each across a fence.
    xor r12d,r12d
.loopB:
    lea rdi,[rbx+OFF_CODE_A]
    lea rsi,[rbx+OFF_KARG_B]
    mov edx,2048
    mov ecx,256
    xor r8d,r8d
    mov r9d,1                       ; BAR: CS_PARTIAL_FLUSH + ACQUIRE_MEM(GL1/GLV/GLK)
    call kfd_enqueue
    inc r12d
    mov eax,r12d
    xor edx,edx
    mov ecx,N_BATCH
    div ecx
    test edx,edx
    jnz .nosyncB
    call kfd_sync
    test rax,rax
    js .e_syncB
.nosyncB:
    cmp r12d,N_CHAIN
    jb .loopB
    mov rsi,[bufB]
    xor ecx,ecx
.chkB:
    mov eax,[rsi+rcx*4]
    cmp eax,N_CHAIN
    jne .misB
    inc ecx
    cmp ecx,2048
    jb .chkB
    lea rdi,[m_passB]
    call kfd_print_str

    ; ---------------- Stage C ----------------
    xor r12d,r12d
.allocC:
    mov rdi,GIB
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_allocC
    mov [bigC],rax
    inc r12d
    cmp r12d,4
    jb .allocC
    mov rdi,[bigC]
    add rdi,GIB - 8192
    mov r13,rdi
    mov eax,7
    mov ecx,2048
    rep stosd
    mov rbx,[arena]
    mov [rbx+OFF_KARG_C],r13
    lea rdi,[rbx+OFF_CODE_A]
    lea rsi,[rbx+OFF_KARG_C]
    mov edx,2048
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e_syncC
    xor ecx,ecx
.chkC:
    mov eax,[r13+rcx*4]
    cmp eax,8
    jne .misC
    inc ecx
    cmp ecx,2048
    jb .chkC
    lea rdi,[m_passC]
    call kfd_print_str

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:   mov edi,10
           mov rsi,rax
           xor edx,edx
           jmp fail
.e_syncQ:  mov edi,19
           mov rsi,rax
           xor edx,edx
           jmp fail
.e_allocA: mov edi,11
           xor esi,esi
           xor edx,edx
           jmp fail
.e_dispA:  mov edi,11
           mov rsi,rax
           mov edx,1
           jmp fail
.misA:     mov edi,21
           mov esi,eax
           mov edx,ecx
           jmp fail
.e_allocB: mov edi,12
           xor esi,esi
           xor edx,edx
           jmp fail
.e_syncB:  mov edi,12
           mov rsi,rax
           mov edx,1
           jmp fail
.misB:     mov edi,22
           mov esi,eax
           mov edx,ecx
           jmp fail
.e_allocC: mov edi,13
           xor esi,esi
           mov edx,r12d
           jmp fail
.e_syncC:  mov edi,13
           mov rsi,rax
           mov edx,9
           jmp fail
.misC:     mov edi,23
           mov esi,eax
           mov edx,ecx
           jmp fail
