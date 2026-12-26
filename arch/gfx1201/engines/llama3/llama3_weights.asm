; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "llama3_consts.inc"

extern model, layers, split, l3_gpu_fail
extern kfd_mgpu_alloc_vram, kfd_mgpu_alloc_shared, kfd_mgpu_upload
global l3_upload, l3_embed, ranks, ar_slots, ar_status, embedding
global activation_stride, embedding_stride, batch_slots

%define GATHER_BYTES (8 * 1024 * 1024)

section .rodata
err_shared:     db 'llama3: cannot allocate shared GTT',10,0
err_vram:       db 'llama3: cannot allocate private VRAM; increase TP or reduce --ctx',10,0
err_upload:     db 'llama3: weight upload failed',10,0
err_size:       db 'llama3: inconsistent layer size',10,0
err_cache:      db 'llama3: KV cache stride exceeds 32 bits; reduce --ctx',10,0
align 64
ones:           times L3_MAX_HEAD_DIM/2 dd 1.0

section .bss
alignb 64
ranks:          resb Rank_size * L3_MAX_TP
cache_bytes:    resq 1
scratch_bytes:  resq 1
arg_bytes:      resq 1
ar_status:      resq 1
ar_slots:       resq 1
batch_slots:    resq 1
embedding:      resq 1
capacity:       resd 1
activation_stride: resd 1
embedding_stride: resd 1
alignb 64
gather:         resb GATHER_BYTES

section .text

l3_upload:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [capacity],esi
    mov eax,[split+Split.kv]
    imul rax,rdi
    shl rax,2
    mov [cache_bytes],rax
    shr rax,32
    jnz .cache_error
    cmp dword [model+Model.head_dim],128
    jne .args
    mov eax,[model+Model.gqa_shift]
    sub eax,2
    cmp eax,1
    ja .args
    mov eax,[model+Model.kv_heads]
    cmp eax,8
    ja .args
    lea ecx,[rax-1]
    test eax,ecx
    jnz .args
    lea eax,[rdi+7]
    shr eax,3
    mov ecx,[split+Split.heads]
    imul rax,rcx
    imul rax,528
    mov edx,eax
    cmp rax,rdx
    jne .args
    mov [scratch_bytes],rax
.args:
    imul eax,[model+Model.layers],Block_size / Dispatch_size
    inc eax
    imul eax,[capacity]
    add eax,L3_HEAD_DISPATCHES
    imul eax,L3_ARG_BYTES
    mov [arg_bytes],rax
    add eax,64
    mov ecx,[model+Model.hidden]
    mov ebx,1
    cmp dword [capacity],1
    je .slots
    cmp ecx,4096
    je .batch
    cmp ecx,8192
    jne .slots
.batch:
    add ebx,[capacity]
.slots:
    imul edx,ecx,3*4
    imul edx,ebx
    add eax,edx
    imul eax,[split+Split.tp]
    mov edx,[model+Model.head_dim]
    add edx,edx
    lea ecx,[rdx+rcx*4]
    mov [embedding_stride],ecx
    imul ecx,[capacity]
    lea edi,[rax+rcx+64]
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .shared_error
    mov [ar_status],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,64/8
    rep stosq
    mov [ar_slots],rdi
    imul ecx,[split+Split.tp],3
    imul ecx,[model+Model.hidden]
    cmp ebx,1
    je .fill
    lea rax,[rdi+rcx*4]
    mov [batch_slots],rax
    imul ecx,ebx
.fill:
    mov eax,0x80000000
    rep stosd
    mov [embedding],rdi
    mov eax,[embedding_stride]
    imul eax,[capacity]
    lea r13,[rdi+rax]

    lea r12,[ranks]
    xor ebx,ebx
.rank:
    mov [r12+Rank.index],ebx
    mov eax,[split+Split.vocab]
    mov edx,eax
    imul edx,ebx
    mov [r12+Rank.first_id],edx
    inc ebx
    cmp ebx,[split+Split.tp]
    cmove eax,[split+Split.last_vocab]
    mov [r12+Rank.rows],eax
    mov [r12+Rank.result],r13
    add r13,64
    mov [r12+Rank.args],r13
    mov rdi,r13
    mov rcx,[arg_bytes]
    add r13,rcx
    shr rcx,3
    xor eax,eax
    rep stosq
    call alloc_activations
    call upload_rank
    add r12,Rank_size
    cmp ebx,[split+Split.tp]
    jb .rank
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.cache_error:
    lea rdi,[err_cache]
    jmp l3_gpu_fail
.shared_error:
    lea rdi,[err_shared]
    jmp l3_gpu_fail

alloc_vram:
    mov edi,[r12+Rank.index]
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .failed
    ret
.failed:
    lea rdi,[err_vram]
    jmp l3_gpu_fail

alloc_activations:
    mov r14d,[split+Split.qkv]
    cmp r14d,[split+Split.gate_up]
    cmovb r14d,[split+Split.gate_up]
    mov r15d,[model+Model.hidden]
    cmp r15d,[split+Split.ffn]
    cmovb r15d,[split+Split.ffn]
    shr r15d,5
    imul r15d,40
    mov esi,[model+Model.hidden]
    add esi,r14d
    lea esi,[r15+rsi*4]
    add esi,[embedding_stride]
    mov [activation_stride],esi
    imul esi,[capacity]
    mov ecx,[r12+Rank.rows]
    lea esi,[rsi+rcx*4+8*L3_ARGMAX_WAVES]
    call alloc_vram
    mov [r12+Rank.residual],rax
    mov ecx,[model+Model.hidden]
    lea rax,[rax+rcx*4]
    mov [r12+Rank.angles],rax
    mov edx,[model+Model.head_dim]
    lea rax,[rax+rdx*2]
    mov [r12+Rank.vec],rax
    lea rax,[rax+rcx*4]
    mov [r12+Rank.wide],rax
    lea rax,[rax+r14*4]
    mov [r12+Rank.quant],rax
    mov eax,[activation_stride]
    imul eax,[capacity]
    add rax,[r12+Rank.residual]
    mov [r12+Rank.partials],rax
    add rax,8*L3_ARGMAX_WAVES
    mov [r12+Rank.logits],rax
    mov rsi,[scratch_bytes]
    test rsi,rsi
    jz .done
    call alloc_vram
    mov [r12+Rank.attn_scratch],rax
.done:
    ret

upload_bytes:
    mov edi,[r12+Rank.index]
    mov rsi,r15
    add r15,rcx
    call kfd_mgpu_upload
    test rax,rax
    js .failed
    ret
.failed:
    lea rdi,[err_upload]
    jmp l3_gpu_fail

upload_norm:
    mov ecx,[model+Model.hidden]
    shl ecx,2
    jmp upload_bytes

upload_rows:
    imul ecx,[split+Split.row_bytes]
    mov eax,[r12+Rank.index]
    imul rax,rcx
    add rdx,rax
    jmp upload_bytes

upload_columns:
    shr ecx,5
    imul ecx,34
    cmp dword [split+Split.tp],1
    jne .gather
    imul ecx,[model+Model.hidden]
    jmp upload_bytes
.gather:
    push rbx
    push rbp
    push r13
    push r14
    sub rsp,8
    mov r14d,ecx
    imul ecx,[split+Split.tp]
    mov r13d,ecx
    mov ebx,[r12+Rank.index]
    imul rbx,r14
    add rbx,rdx
    mov ebp,[model+Model.hidden]
.chunk:
    lea rdi,[gather]
    lea r8,[rdi+GATHER_BYTES]
    sub r8,r14
.row:
    mov rsi,rbx
    mov ecx,r14d
    rep movsb
    add rbx,r13
    dec ebp
    jz .send
    cmp rdi,r8
    jbe .row
.send:
    lea rdx,[gather]
    mov rcx,rdi
    sub rcx,rdx
    call upload_bytes
    test ebp,ebp
    jnz .chunk
    add rsp,8
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret

%macro rows 2
    mov rdx,[rbp+Layer. %+ %1]
    mov ecx,[split+Split. %+ %2]
    call upload_rows
%endmacro

upload_rank:
    push rbx
    push r13
    lea rbp,[layers]
    lea r14,[r12+Rank.layers]
    xor ebx,ebx
.layer:
    mov esi,[split+Split.layer_bytes]
    mov rax,[cache_bytes]
    lea rsi,[rsi+rax*2]
    call alloc_vram
    mov r15,rax
    mov [r14+GpuLayer.attn_norm],r15
    mov rdx,[rbp+Layer.attn_norm]
    call upload_norm
    mov [r14+GpuLayer.qkv],r15
    rows query, query
    rows key, kv
    rows value, kv
    mov [r14+GpuLayer.attn_output],r15
    mov rdx,[rbp+Layer.attn_output]
    mov ecx,[split+Split.query]
    call upload_columns
    mov [r14+GpuLayer.ffn_norm],r15
    mov rdx,[rbp+Layer.ffn_norm]
    call upload_norm
    mov [r14+GpuLayer.gate_up],r15
    rows gate, ffn
    rows up, ffn
    mov [r14+GpuLayer.down],r15
    mov rdx,[rbp+Layer.down]
    mov ecx,[split+Split.ffn]
    call upload_columns
    mov eax,[split+Split.layer_bytes]
    add rax,[r14+GpuLayer.attn_norm]
    cmp r15,rax
    jne .size_error
    mov [r14+GpuLayer.k_cache],r15
    add r15,[cache_bytes]
    mov [r14+GpuLayer.v_cache],r15
    add rbp,Layer_size
    add r14,GpuLayer_size
    inc ebx
    cmp ebx,[model+Model.layers]
    jb .layer

    mov esi,[r12+Rank.rows]
    imul esi,[split+Split.row_bytes]
    mov ecx,[model+Model.hidden]
    lea esi,[rsi+rcx*4]
    mov edx,[model+Model.head_dim]
    lea esi,[rsi+rdx*2]
    call alloc_vram
    mov r15,rax
    mov [r12+Rank.output_norm],r15
    mov rdx,[model+Model.output_norm]
    call upload_norm
    mov [r12+Rank.factors],r15
    mov rdx,[model+Model.factors]
    lea rax,[ones]
    test rdx,rdx
    cmovz rdx,rax
    mov ecx,[model+Model.head_dim]
    add ecx,ecx
    call upload_bytes
    mov [r12+Rank.output],r15
    mov edx,[r12+Rank.first_id]
    mov ecx,[split+Split.row_bytes]
    imul rdx,rcx
    add rdx,[model+Model.output]
    imul ecx,[r12+Rank.rows]
    call upload_bytes
    pop r13
    pop rbx
    ret
.size_error:
    lea rdi,[err_size]
    jmp l3_gpu_fail

l3_embed:
    mov r8d,esi
    imul edx,[embedding_stride]
    mov esi,[split+Split.row_bytes]
    imul rsi,rdi
    add rsi,[model+Model.embedding]
    mov rdi,[embedding]
    add rdi,rdx
    mov ecx,[model+Model.hidden]
    shr ecx,5
.block:
    movzx eax,word [rsi]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    vbroadcastss ymm0,xmm0
%assign offset 0
%rep 4
    vpmovsxbd ymm1,qword [rsi+2+offset]
    vcvtdq2ps ymm1,ymm1
    vmulps ymm1,ymm1,ymm0
    vmovups [rdi+offset*4],ymm1
%assign offset offset+8
%endrep
    add rsi,34
    add rdi,128
    dec ecx
    jnz .block
    vzeroupper
    mov ecx,[model+Model.head_dim]
    shr ecx,1
    cvtsi2ss xmm0,r8d
    movss xmm1,[model+Model.rope_step]
.angle:
    movss [rdi],xmm0
    mulss xmm0,xmm1
    add rdi,4
    dec ecx
    jnz .angle
    ret
