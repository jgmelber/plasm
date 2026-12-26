; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; test_allreduce TP H [check|bench|dummy|timeout [linear|tree [two|fused [B]]]]
;
; check: 10240 ordered copy -> AR pairs. Keep up to 256 independent batches
; per GPU so every result (not just the last) is compared bitwise on the CPU.
; Rotate 32 input sets, coprime to the slot count, without resetting the ring.
; bench: back-to-back ARs, one final sync. dummy: also copy the next partial
; on the same queue before each AR. Both check the final accumulated residual.
; GPU samples: max over ranks of WG0 entry -> ready, per call, nearest-rank
; percentiles at 100 MHz. Wall time includes enqueue, any dummy, and sync.
; timeout: omit the last rank. Exit 3 only for a decoded missing-rank timeout.
; tree: request balanced addition at power-of-two TP, linear otherwise.
; Default one-shot; two selects k_ar_two_shot; fused adds RMSNorm and Q8_1.
; B=1..32 selects prefill kernels, with a 64-byte gap between FP32 rows.
; Check the padding in x and Q8_1 as well as every active row and slot.
; Alternate fused input sets omit large cancellation pairs so that the
; norm is also tested on small values, independent of the row pitch.
; For fused, also compare each output byte to separate dense/k_rmsnorm and
; qwen4/k_quant_q8_1 dispatches on rank 0 after checking the residuals.
; This reference runs outside timing and uses the same residual batch.
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"

extern kfd_mgpu_init, kfd_mgpu_fini, kfd_mgpu_load_code
extern kfd_mgpu_alloc_shared, kfd_mgpu_alloc_vram, kfd_mgpu_upload, kfd_mgpu_download
extern kfd_mgpu_enqueue, kfd_mgpu_sync_all, kfd_print_str, kfd_print_hex64

%define CHECK       0
%define BENCH       1
%define DUMMY       2
%define TIMEOUT     3
%define TWO         1
%define FUSED       2
%define CALLS       10240
%define BATCH       256
%define SETS        32
%define MAX_BYTES   (8192*4)
%define MAX_ROWS    32
%define PAD         64
%define MAX_FRAME   (MAX_ROWS*(MAX_BYTES+PAD))
%define MAX_LIVE    1024
%define CAPACITY    (MAX_LIVE*(MAX_BYTES+PAD))
%define RING_BYTES  (SETS*MAX_FRAME)
%define PART        RING_BYTES
%define RES         (PART+MAX_FRAME)
%define WEIGHT      (RES+CAPACITY)
%define NORM        (WEIGHT+MAX_BYTES)
%define Q_OUT       (NORM+MAX_BYTES)
%define Q_REF       (Q_OUT+CAPACITY)
%define EPS         0x3727C5AC
%define SLOTS       64
%define REF_ARGS    (SLOTS+3*8*MAX_FRAME)
%define REF_BYTES   64
%define ARGS        (REF_ARGS+MAX_LIVE*REF_BYTES)
%define ARG_COPY    96
%define ARG_BYTES   128
%define STAMPS      (ARGS+CALLS*8*ARG_BYTES)
%define FAULT_TICKS 10000000

section .rodata
usage:      db 'usage: test_allreduce <TP 1..8> <4096|8192> [check|bench|dummy|timeout [linear|tree [two|fused [B 1..32]]]]',10,0
mode_check: db 'check',0
mode_bench: db 'bench',0
mode_dummy: db 'dummy',0
mode_fault: db 'timeout',0
arg_tree:   db 'tree',0
arg_linear: db 'linear',0
arg_two:    db 'two',0
arg_fused:  db 'fused',0
modes:      dq mode_check, mode_bench, mode_dummy, mode_fault
regular:    dq ar, two, fused, batch_two, batch_fused
timed:      dq ar_timed, two_timed, fused_timed, batch_two_timed, batch_fused_timed
msg_tp:     db 'allreduce TP=',0
msg_size:   db ' H=',0
msg_mode:   db ' mode=',0
msg_calls:  db ' calls=',0
msg_rows:   db ' B=',0
msg_stride: db ' stride=',0
msg_tree:   db ' tree=1',0
msg_two:    db ' impl=two',0
msg_fused:  db ' impl=fused',0
msg_q_ok:   db ' Q8_1 exact',0
msg_q_bad:  db ' [FAIL] Q8_1 rank=',0
msg_word:   db ' batch_dword=',0
msg_wall:   db ' wall_ns_per_call=',0
msg_med:    db ' max_rank_ready_median_ns=',0
msg_tail:   db ' p99_ns=',0
msg_ok:     db ' [PASS] all ranks bit-exact, slots OK, status=0',10,0
msg_runtime: db ' [FAIL] runtime stage=',0
msg_bad:    db ' [FAIL] residual rank=',0
msg_slots:  db ' [FAIL] slots dword=',0
msg_got:    db ' got=0x',0
msg_want:   db ' expected=0x',0
msg_clock:  db ' [FAIL] invalid timestamp',10,0
msg_missed: db ' [FAIL] missing rank not detected',10,0
msg_err:    db ' [FAIL] timeout code=',0
msg_rank:   db ' rank=',0
msg_call:   db ' call=',0
msg_index:  db ' element=',0
msg_peer:   db ' peer=',0
msg_slot:   db ' slot=',0
msg_wg:     db ' wg=',0
msg_ticks:  db ' elapsed_ticks=',0
msg_ns:     db ' wall_ns=',0
newline:    db 10,0

align 16
initial:    dd 0, 0, 0, 0x3f000001
edges:      dd 0x80000000, 0x00000001, 0x80000003, 0x807fffff
cancellation: dd 0x67112345, 0xe7112345, 0x3fc00001, 0xbf800001
norm_cancel:  dd 0x4c112345, 0xcc112345, 0x3fc00001, 0xbf800001

align 256
ar:
    incbin "build/k_lamport_ar_res.bin"
align 256
ar_timed:
    incbin "build/k_lamport_ar_res_timed.bin"
align 256
two:
    incbin "build/k_ar_two_shot.bin"
align 256
two_timed:
    incbin "build/k_ar_two_shot_timed.bin"
align 256
fused:
    incbin "build/k_ar_res_norm_q8_1.bin"
align 256
fused_timed:
    incbin "build/k_ar_res_norm_q8_1_timed.bin"
align 256
batch_two:
    incbin "build/k_ar_batch.bin"
align 256
batch_two_timed:
    incbin "build/k_ar_batch_timed.bin"
align 256
batch_fused:
    incbin "build/k_ar_batch_norm_q8_1.bin"
align 256
batch_fused_timed:
    incbin "build/k_ar_batch_norm_q8_1_timed.bin"
align 256
norm:
    incbin "build/k_rmsnorm.bin"
align 256
quant:
    incbin "build/k_quant_q8_1.bin"
align 256
copy:
    incbin "build/k_copy_f32.bin"
code_end:

section .bss
align 64
inputs:     resb 8*RING_BYTES
sums:       resb RING_BYTES
reference:  resb CAPACITY
readback:   resb CAPACITY
weights:    resb MAX_BYTES
q_ref:      resb CAPACITY
samples:    resd CALLS
device:     resq 8
shared:     resq 1
kernel:     resq 1
wall:       resq 1
ranks:      resd 1
hidden:     resd 1
row_bytes:  resd 1
rows:       resd 1
prefill:    resd 1
stride:     resd 1
frame:      resd 1
q_stride:   resd 1
q_frame:    resd 1
mode:       resd 1
flags:      resd 1
variant:    resd 1
calls:      resd 1
batch:      resd 1
res_mask:   resd 1
res_bytes:  resd 1
q_bytes:    resd 1
stage:      resd 1
digits:     resb 24

%macro PRINT 1
    lea rdi,[%1]
    call kfd_print_str
%endmacro

%macro FIELD 2
    PRINT %1
    mov edi,%2
    call print_u64
%endmacro

%macro SUM_PAIR 2
    xorps %1,%1
    addps %1,[inputs+rcx+(%2)*RING_BYTES]
    addps %1,[inputs+rcx+(%2+1)*RING_BYTES]
%endmacro

section .text
global _start

print_u64:
    mov rax,rdi
    lea rdi,[digits+23]
    mov ecx,10
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .digit
    jmp kfd_print_str

now_ns:
    sub rsp,16
    mov eax,SYS_clock_gettime
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    syscall
    test eax,eax
    jnz bad_clock
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    add rsp,16
    ret

parse_u32:
    xor eax,eax
.digit:
    movzx edx,byte [rdi]
    test edx,edx
    jz .done
    sub edx,'0'
    cmp edx,9
    ja bad_args
    imul eax,eax,10
    add eax,edx
    cmp eax,8192
    ja bad_args
    inc rdi
    jmp .digit
.done:
    ret

bad_args:
    PRINT usage
    mov edi,2
    jmp exit

_start:
    cmp qword [rsp],3
    jb bad_args
    mov dword [rows],1
    cmp qword [rsp],7
    ja bad_args
    jb .variant
    mov rdi,[rsp+56]
    call parse_u32
    test eax,eax
    jz bad_args
    cmp eax,MAX_ROWS
    ja bad_args
    mov [rows],eax
    mov dword [prefill],1
.variant:
    cmp qword [rsp],6
    jb .order
    mov rsi,[rsp+48]
    lea rdi,[arg_two]
    mov ecx,4
    repe cmpsb
    jne .fused
    mov dword [variant],TWO
    jmp .order
.fused:
    mov rsi,[rsp+48]
    lea rdi,[arg_fused]
    mov ecx,6
    repe cmpsb
    jne bad_args
    mov dword [variant],FUSED
.order:
    cmp qword [rsp],5
    jb .parse
    mov rsi,[rsp+40]
    lea rdi,[arg_tree]
    mov ecx,5
    repe cmpsb
    jne .linear_arg
    mov dword [flags],1
    jmp .parse
.linear_arg:
    mov rsi,[rsp+40]
    lea rdi,[arg_linear]
    mov ecx,7
    repe cmpsb
    jne bad_args
.parse:
    mov rdi,[rsp+16]
    call parse_u32
    test eax,eax
    jz bad_args
    cmp eax,8
    ja bad_args
    mov [ranks],eax
    mov rdi,[rsp+24]
    call parse_u32
    cmp eax,4096
    je .size
    cmp eax,8192
    jne bad_args
.size:
    mov [hidden],eax
    shl eax,2
    mov [row_bytes],eax
    lea ecx,[rax+rax*4]
    shr ecx,4
    cmp dword [prefill],0
    je .strides
    add eax,PAD
    mov ecx,eax
.strides:
    mov [stride],eax
    mov [q_stride],ecx
    imul eax,[rows]
    imul ecx,[rows]
    mov [frame],eax
    mov [q_frame],ecx
    xor ebx,ebx
    cmp qword [rsp],3
    je .selected
.mode:
    mov rsi,[rsp+32]
    mov rdi,[modes+rbx*8]
.match:
    cmpsb
    jne .next_mode
    cmp byte [rdi-1],0
    jne .match
    jmp .selected
.next_mode:
    inc ebx
    cmp ebx,TIMEOUT
    jbe .mode
    jmp bad_args
.selected:
    mov [mode],ebx
    mov dword [calls],CALLS
    mov dword [batch],CALLS
    mov ecx,[variant]
    mov eax,[prefill]
    lea ecx,[rcx+rax*2]
    mov rdx,[regular+rcx*8]
    cmp ebx,CHECK
    jne .not_check
    mov eax,BATCH
.size_check:
    mov ecx,[rows]
    imul ecx,eax
    cmp ecx,MAX_LIVE
    jbe .fits
    shr eax,1
    jmp .size_check
.fits:
    mov [batch],eax
    dec eax
    mov [res_mask],eax
    jmp .setup
.not_check:
    cmp ebx,TIMEOUT
    jne .timed
    cmp dword [ranks],2
    jb bad_args
    mov dword [calls],1
    mov dword [batch],1
    jmp .setup
.timed:
    mov rdx,[timed+rcx*8]
.setup:
    mov eax,[res_mask]
    inc eax
    mov ecx,eax
    imul eax,[frame]
    imul ecx,[q_frame]
    mov [res_bytes],eax
    mov [q_bytes],ecx
    mov [kernel],rdx
    FIELD msg_tp,[ranks]
    FIELD msg_size,[hidden]
    PRINT msg_mode
    mov rdi,[modes+rbx*8]
    call kfd_print_str
    FIELD msg_calls,[calls]
    cmp dword [prefill],0
    je .order_msg
    FIELD msg_rows,[rows]
    FIELD msg_stride,[stride]
.order_msg:
    cmp dword [flags],0
    je .kind
    PRINT msg_tree
.kind:
    cmp dword [variant],TWO
    jne .norm_arg
    PRINT msg_two
    jmp .init
.norm_arg:
    cmp dword [variant],FUSED
    jne .init
    PRINT msg_fused
    mov ecx,[hidden]
    mov eax,0x71c9238b
.weights:
    imul eax,eax,1664525
    add eax,1013904223
    mov edx,eax
    and edx,0x80ffffff
    or edx,0x3f000000
    dec ecx
    mov [weights+rcx*4],edx
    jnz .weights
.init:
    mov dword [stage],1
    mov edi,[ranks]
    call kfd_mgpu_init
    test rax,rax
    jnz runtime_error
    inc dword [stage]
    lea rdi,[ar]
    mov esi,code_end-ar
    call kfd_mgpu_load_code
    test rax,rax
    jnz runtime_error
    inc dword [stage]
    mov edi,STAMPS+8*CALLS*16
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz runtime_error
    mov [shared],rax
    mov rdi,rax
    mov ecx,SLOTS/4
    xor eax,eax
    rep stosd
    mov ecx,[hidden]
    imul ecx,[ranks]
    imul ecx,[rows]
    imul ecx,3
    mov eax,0x80000000
    rep stosd
    movaps xmm0,[initial]
    xor ecx,ecx
.init_x:
    movaps [reference+rcx],xmm0
    add ecx,16
    cmp ecx,[res_bytes]
    jb .init_x

    inc dword [stage]
    xor ebx,ebx
    mov r12d,0x321ba023
.rank:
    imul r13d,ebx,RING_BYTES
    lea r13,[inputs+r13]
    mov r14d,[frame]
    imul r14d,SETS
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
.set:
    add r8d,[frame]
.element:
    imul r12d,r12d,1664525
    add r12d,1013904223
    mov eax,r12d
    and eax,0x80ffffff
    or eax,0x3e000000
    mov edx,ecx
    and edx,60
    cmp edx,16
    jae .mixed
    mov eax,[edges+rdx]
    jmp .put
.mixed:
    cmp edx,32
    jae .put
    lea edx,[rdx+rbx*4]
    and edx,12
    cmp dword [variant],FUSED
    jne .large
    test r9d,1
    jnz .put
    mov eax,[norm_cancel+rdx]
    jmp .put
.large:
    mov eax,[cancellation+rdx]
.put:
    mov [r13+rcx],eax
    add ecx,4
    cmp ecx,r8d
    jb .element
    inc r9d
    cmp ecx,r14d
    jb .set
    mov edi,ebx
    mov esi,[res_bytes]
    add esi,RES
    cmp dword [variant],FUSED
    jne .allocate
    mov esi,[q_bytes]
    add esi,Q_REF
.allocate:
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz runtime_error
    mov [device+rbx*8],rax
    mov edi,ebx
    mov rsi,rax
    mov rdx,r13
    mov ecx,r14d
    call kfd_mgpu_upload
    test rax,rax
    jnz runtime_error
    cmp dword [variant],FUSED
    jne .upload_x
    mov edi,ebx
    mov rsi,[device+rbx*8]
    add rsi,WEIGHT
    lea rdx,[weights]
    mov ecx,[row_bytes]
    call kfd_mgpu_upload
    test rax,rax
    jnz runtime_error
    cmp dword [prefill],0
    je .upload_x
    mov edi,ebx
    mov rsi,[device+rbx*8]
    add rsi,Q_OUT
    lea rdx,[reference]
    mov ecx,[q_bytes]
    call kfd_mgpu_upload
    test rax,rax
    jnz runtime_error
    test ebx,ebx
    jnz .upload_x
    xor edi,edi
    mov rsi,[device]
    add rsi,Q_REF
    lea rdx,[reference]
    mov ecx,[q_bytes]
    call kfd_mgpu_upload
    test rax,rax
    jnz runtime_error
.upload_x:
    mov edi,ebx
    mov rsi,[device+rbx*8]
    add rsi,RES
    lea rdx,[reference]
    mov ecx,[res_bytes]
    call kfd_mgpu_upload
    test rax,rax
    jnz runtime_error
    inc ebx
    cmp ebx,[ranks]
    jb .rank

    xor ecx,ecx
.reduce:
    cmp dword [flags],0
    je .linear
    cmp dword [ranks],4
    je .tree4
    cmp dword [ranks],8
    jne .linear
.tree4:
    SUM_PAIR xmm0,0
    SUM_PAIR xmm1,2
    addps xmm0,xmm1
    cmp dword [ranks],4
    je .sum
    SUM_PAIR xmm2,4
    SUM_PAIR xmm3,6
    addps xmm2,xmm3
    addps xmm0,xmm2
    jmp .sum
.linear:
    xorps xmm0,xmm0
    lea rsi,[inputs+rcx]
    mov edx,[ranks]
.add_rank:
    addps xmm0,[rsi]
    add rsi,RING_BYTES
    dec edx
    jnz .add_rank
.sum:
    movaps [sums+rcx],xmm0
    add ecx,16
    cmp ecx,r14d
    jb .reduce

    mov r15,[shared]
    cmp dword [variant],FUSED
    jne .args
    call prepare_q8
.args:
    lea rdi,[r15+ARGS]
    lea rsi,[r15+STAMPS]
    xor r12d,r12d
.prepare:
    mov r8d,r12d
    and r8d,SETS-1
    imul r8d,[frame]
    mov r9d,r12d
    and r9d,[res_mask]
    imul r9d,[frame]
    xor ebx,ebx
.arg:
    mov rdx,[device+rbx*8]
    lea rax,[rdx+r9+RES]
    mov [rdi],rax
    lea rax,[rdx+r8]
    mov [rdi+ARG_COPY+8],rax
    cmp dword [mode],BENCH
    je .part
    lea rax,[rdx+PART]
.part:
    mov [rdi+8],rax
    mov [rdi+ARG_COPY],rax
    lea rax,[r15+SLOTS]
    mov [rdi+16],rax
    mov [rdi+24],r15
    mov eax,[hidden]
    mov [rdi+32],eax
    mov eax,[frame]
    shr eax,2
    mov [rdi+ARG_COPY+16],eax
    mov eax,[ranks]
    mov [rdi+36],eax
    mov [rdi+40],ebx
    mov [rdi+44],r12d
    mov dword [rdi+48],0
    mov eax,[flags]
    mov [rdi+52],eax
    mov qword [rdi+56],0
    cmp dword [mode],TIMEOUT
    jne .no_fault
    mov dword [rdi+48],FAULT_TICKS
.no_fault:
    cmp dword [variant],FUSED
    jne .timestamp
    lea rax,[rdx+WEIGHT]
    mov [rdi+56],rax
    mov r10d,r12d
    and r10d,[res_mask]
    imul r10d,[q_frame]
    lea rax,[rdx+r10+Q_OUT]
    mov [rdi+64],rax
    mov dword [rdi+72],EPS
    mov dword [rdi+76],0
.timestamp:
    cmp dword [prefill],0
    je .timing
    lea rax,[rdi+56]
    cmp dword [variant],FUSED
    jne .shape
    lea rax,[rdi+80]
.shape:
    mov ecx,[rows]
    mov [rax],ecx
    mov ecx,[stride]
    mov [rax+4],ecx
    mov qword [rdi+88],0
.timing:
    cmp dword [mode],CHECK
    je .prepared
    cmp dword [mode],TIMEOUT
    je .prepared
    cmp dword [prefill],0
    je .single_stamp
    mov [rdi+88],rsi
    jmp .zero_stamp
.single_stamp:
    cmp dword [variant],FUSED
    jne .short_arg
    mov [rdi+80],rsi
    jmp .zero_stamp
.short_arg:
    mov [rdi+56],rsi
.zero_stamp:
    mov qword [rsi],0
    mov qword [rsi+8],0
    add rsi,16
.prepared:
    add rdi,ARG_BYTES
    inc ebx
    cmp ebx,[ranks]
    jb .arg
    inc r12d
    cmp r12d,[calls]
    jb .prepare
    sfence

    mov dword [stage],5
    lea rbp,[r15+ARGS]
    xor r12d,r12d
    mov r13d,[ranks]
    cmp dword [mode],TIMEOUT
    jne .batch
    dec r13d
.batch:
    mov r14d,r12d
    add r14d,[batch]
    call now_ns
    mov [wall],rax
.dispatch:
    xor ebx,ebx
.enqueue:
    cmp dword [mode],BENCH
    je .ar
    mov edi,ebx
    lea rsi,[copy]
    lea rdx,[rbp+ARG_COPY]
    mov ecx,[rdx+16]
    add ecx,1023
    and ecx,-1024
    shr ecx,2
    mov r8d,256
    xor r9d,r9d
    call kfd_mgpu_enqueue
    test rax,rax
    jnz runtime_error
.ar:
    mov edi,ebx
    mov rsi,[kernel]
    mov rdx,rbp
    mov ecx,1024
    mov r8d,1024
    mov r9d,32768
    cmp dword [variant],FUSED
    je .launch
    mov ecx,[hidden]
    shr ecx,2
    xor r9d,r9d
    mov r8d,256
    cmp dword [variant],TWO
    je .launch
    mov r8d,32
.launch:
    imul ecx,[rows]
    call kfd_mgpu_enqueue
    test rax,rax
    jnz runtime_error
    add rbp,ARG_BYTES
    inc ebx
    cmp ebx,r13d
    jb .enqueue
    inc r12d
    cmp r12d,r14d
    jb .dispatch
    call kfd_mgpu_sync_all
    test rax,rax
    jnz runtime_error
    call now_ns
    sub rax,[wall]
    mov [wall],rax
    cmp dword [r15],0
    jne report_error
    cmp dword [mode],TIMEOUT
    jne .cpu
    PRINT msg_missed
    jmp fail

.cpu:
    mov ebx,r12d
    sub ebx,[batch]
.update:
    mov esi,ebx
    and esi,SETS-1
    imul esi,[frame]
    lea rsi,[sums+rsi]
    mov edi,ebx
    and edi,[res_mask]
    imul edi,[frame]
    lea rdi,[reference+rdi]
    mov r8d,[rows]
    mov r9d,[stride]
.row:
    xor ecx,ecx
.vector:
    movaps xmm0,[rdi+rcx]
    addps xmm0,[rsi+rcx]
    movaps [rdi+rcx],xmm0
    add ecx,16
    cmp ecx,[row_bytes]
    jb .vector
    add rdi,r9
    add rsi,r9
    dec r8d
    jnz .row
    inc ebx
    cmp ebx,r12d
    jb .update

    xor ebx,ebx
.compare:
    mov edi,ebx
    lea rsi,[readback]
    mov rdx,[device+rbx*8]
    add rdx,RES
    mov ecx,[res_bytes]
    call kfd_mgpu_download
    test rax,rax
    jnz runtime_error
    lea rsi,[readback]
    lea rdi,[reference]
    mov ecx,[res_bytes]
    call compare_rows
    jne bad_result
    inc ebx
    cmp ebx,[ranks]
    jb .compare
    cmp dword [variant],FUSED
    jne .last_slot
    call check_q8

.last_slot:
    lea eax,[r12-1]
    mov esi,eax
    and esi,SETS-1
    imul esi,[frame]
    lea rsi,[inputs+rsi]
    xor edx,edx
    mov ecx,3
    div ecx
    cmp dword [ranks],1
    jne .slots
    mov edx,-1
.slots:
    xor r9d,r9d
    mov r14d,[rows]
.slot_row:
    xor r8d,r8d
.slot:
    mov rdi,rsi
    xor ebx,ebx
.peer:
    xor ecx,ecx
.word:
    mov eax,0x80000000
    cmp r8d,edx
    jne .sentinel
    cmp dword [variant],0
    je .partial
    cmp dword [ranks],2
    jbe .partial
    mov eax,ecx
    shr eax,7
    and eax,31
    mov r11d,edx
    xor edx,edx
    div dword [ranks]
    cmp edx,ebx
    mov edx,r11d
    jne .partial
    mov eax,[rsi+rcx*4+sums-inputs]
    jmp .sentinel
.partial:
    mov eax,[rdi+rcx*4]
    cmp eax,0x80000000
    jne .sentinel
    xor eax,eax
.sentinel:
    cmp eax,[r15+r9*4+SLOTS]
    jne bad_slot
    inc r9d
    inc ecx
    cmp ecx,[hidden]
    jb .word
    add rdi,RING_BYTES
    inc ebx
    cmp ebx,[ranks]
    jb .peer
    inc r8d
    cmp r8d,3
    jb .slot
    mov eax,[stride]
    add rsi,rax
    dec r14d
    jnz .slot_row
    cmp r12d,[calls]
    jb .batch
    cmp dword [mode],CHECK
    je .pass

    lea rsi,[r15+STAMPS]
    xor ecx,ecx
.sample:
    xor eax,eax
    mov ebx,[ranks]
.stamp:
    mov rdx,[rsi+8]
    sub rdx,[rsi]
    jbe bad_clock
    cmp rdx,200000000
    ja bad_clock
    cmp rdx,rax
    cmova rax,rdx
    add rsi,16
    dec ebx
    jnz .stamp
    mov [samples+rcx*4],eax
    inc ecx
    cmp ecx,CALLS
    jb .sample
    PRINT msg_wall
    mov rax,[wall]
    xor edx,edx
    mov ecx,CALLS
    div rcx
    mov rdi,rax
    call print_u64
    PRINT msg_med
    mov edi,CALLS/2
    call percentile_ns
    PRINT msg_tail
    mov edi,(CALLS*99+99)/100
    call percentile_ns
.pass:
    cmp dword [variant],FUSED
    jne .ok
    PRINT msg_q_ok
.ok:
    PRINT msg_ok
    call kfd_mgpu_fini
    xor edi,edi
    jmp exit

compare_rows:
    movdqa xmm0,[rsi]
    movdqa xmm1,[rsi+16]
    movdqa xmm2,[rsi+32]
    movdqa xmm3,[rsi+48]
    pcmpeqd xmm0,[rdi]
    pcmpeqd xmm1,[rdi+16]
    pcmpeqd xmm2,[rdi+32]
    pcmpeqd xmm3,[rdi+48]
    pand xmm0,xmm1
    pand xmm2,xmm3
    pand xmm0,xmm2
    pmovmskb eax,xmm0
    cmp eax,0xffff
    jne .locate
    add rdi,64
    add rsi,64
    sub ecx,64
    jnz compare_rows
    ret
.locate:
    shr ecx,2
    repe cmpsd
    ret

prepare_q8:
    lea rdi,[r15+REF_ARGS]
    mov rdx,[device]
    lea rsi,[rdx+RES]
    lea r8,[rdx+Q_REF]
    lea r9,[rdx+WEIGHT]
    lea r10,[rdx+NORM]
    mov ecx,[res_mask]
    inc ecx
    imul ecx,[rows]
.row:
    mov [rdi],r10
    mov [rdi+8],rsi
    mov [rdi+16],r9
    mov eax,[hidden]
    mov [rdi+24],eax
    mov dword [rdi+28],EPS
    mov [rdi+32],r8
    mov [rdi+40],r10
    mov [rdi+48],eax
    mov eax,[stride]
    add rsi,rax
    mov eax,[q_stride]
    add r8,rax
    add rdi,REF_BYTES
    dec ecx
    jnz .row
    ret

check_q8:
    push r13
    mov ebx,[res_mask]
    inc ebx
    imul ebx,[rows]
    lea r13,[r15+REF_ARGS]
.reference:
    xor edi,edi
    lea rsi,[norm]
    mov rdx,r13
    mov ecx,256
    mov r8d,256
    mov r9d,1024
    call kfd_mgpu_enqueue
    test rax,rax
    jnz runtime_error
    xor edi,edi
    lea rsi,[quant]
    lea rdx,[r13+32]
    mov ecx,[hidden]
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue
    test rax,rax
    jnz runtime_error
    add r13,REF_BYTES
    dec ebx
    jnz .reference
    call kfd_mgpu_sync_all
    test rax,rax
    jnz runtime_error
    cmp dword [r15],0
    jne report_error
    xor edi,edi
    lea rsi,[q_ref]
    mov rdx,[device]
    add rdx,Q_REF
    mov ecx,[q_bytes]
    call kfd_mgpu_download
    test rax,rax
    jnz runtime_error
.rank:
    mov edi,ebx
    lea rsi,[readback]
    mov rdx,[device+rbx*8]
    add rdx,Q_OUT
    mov ecx,[q_bytes]
    call kfd_mgpu_download
    test rax,rax
    jnz runtime_error
    lea rsi,[readback]
    lea rdi,[q_ref]
    mov ecx,[q_bytes]
    call compare_rows
    jne .bad
    inc ebx
    cmp ebx,[ranks]
    jb .rank
    pop r13
    ret
.bad:
    mov r13d,[rsi-4]
    mov r14d,[rdi-4]
    mov ebp,[q_bytes]
    shr ebp,2
    sub ebp,ecx
    dec ebp
    FIELD msg_q_bad,ebx
    FIELD msg_word,ebp
    jmp mismatch

percentile_ns:
    xor r8d,r8d
    mov r9d,200000000
.bisect:
    lea eax,[r8+r9]
    shr eax,1
    lea esi,[rax+1]
    xor ecx,ecx
    xor edx,edx
.count:
    cmp [samples+rcx*4],esi
    adc edx,0
    inc ecx
    cmp ecx,CALLS
    jb .count
    cmp edx,edi
    cmovb r8d,esi
    cmovae r9d,eax
    cmp r8d,r9d
    jb .bisect
    imul edi,r8d,10
    jmp print_u64

report_error:
    FIELD msg_err,[r15]
    FIELD msg_rank,[r15+4]
    FIELD msg_call,[r15+8]
    FIELD msg_peer,[r15+12]
    FIELD msg_slot,[r15+16]
    FIELD msg_wg,[r15+20]
    FIELD msg_ticks,[r15+24]
    PRINT msg_ns
    mov rdi,[wall]
    call print_u64
    PRINT newline
    cmp dword [mode],TIMEOUT
    jne fail
    cmp dword [r15],1
    jne fail
    cmp [r15+4],r13d
    jae fail
    cmp dword [r15+8],0
    jne fail
    cmp [r15+12],r13d
    jne fail
    cmp dword [r15+16],0
    jne fail
    mov eax,1
    cmp dword [variant],FUSED
    je .wg_count
    mov eax,[hidden]
    shr eax,7
    cmp dword [variant],TWO
    jne .wg_count
    shr eax,3
.wg_count:
    imul eax,[rows]
    cmp [r15+20],eax
    jae fail
    cmp dword [r15+24],FAULT_TICKS
    jb fail
    cmp dword [r15+24],FAULT_TICKS*2
    ja fail
    cmp qword [wall],1000000000
    ja fail
    call kfd_mgpu_fini
    mov edi,3
    jmp exit

bad_result:
    mov r13d,[rsi-4]
    mov r14d,[rdi-4]
    mov eax,[res_bytes]
    shr eax,2
    sub eax,ecx
    dec eax
    xor edx,edx
    mov ecx,[frame]
    shr ecx,2
    div ecx
    mov ebp,edx
    sub r12d,[batch]
    add r12d,eax
    FIELD msg_bad,ebx
    FIELD msg_call,r12d
    FIELD msg_index,ebp
    jmp mismatch
bad_slot:
    mov r13d,[r15+r9*4+SLOTS]
    mov r14d,eax
    mov ebx,r9d
    FIELD msg_slots,ebx
mismatch:
    PRINT msg_got
    mov edi,r13d
    call kfd_print_hex64
    PRINT msg_want
    mov edi,r14d
    call kfd_print_hex64
    PRINT newline
    jmp fail
bad_clock:
    PRINT msg_clock
    jmp fail
runtime_error:
    FIELD msg_runtime,[stage]
    PRINT newline
fail:
    call kfd_mgpu_fini
    mov edi,1
exit:
    mov eax,SYS_exit
    syscall
