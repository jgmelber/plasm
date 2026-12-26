; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "llama3_consts.inc"

extern model, split, ranks, ar_status, ar_slots, embedding
extern activation_stride, embedding_stride, batch_slots
extern l3_upload, l3_embed, l3_fail, l3_print_uint, kfd_print_str
extern kfd_mgpu_init, kfd_mgpu_load_code, kfd_mgpu_fini
extern kfd_mgpu_enqueue, kfd_mgpu_kick_all, kfd_mgpu_sync_all
global l3_start, l3_step, l3_gpu_fail

section .rodata
err_init:       db 'llama3: KFD initialization failed; check TP and device visibility',10,0
err_load:       db 'llama3: cannot load kernel code',10,0
err_sync:       db 'llama3: GPU synchronization failed',10,0
err_submit:     db 'llama3: GPU enqueue failed',10,0
err_argmax:     db 'llama3: nonfinite logit or invalid argmax index',10,0
err_ar:         db 'llama3: all-reduce failed',10,0
msg_rank:       db 10,'all-reduce error: rank=',0
msg_call:       db ' call=',0
msg_peer:       db ' peer=',0
newline:        db 10,0

%macro kernel 1
    align 256
    %1:
    %defstr filename build/%1.bin
    incbin filename
%endmacro

align 256
code:
    kernel k_copy_f32
    kernel k_rmsnorm
    kernel k_l3_rmsnorm_q8
    kernel k_quant_q8_1
    kernel k_l3_gemv_q8
    kernel k_l3_prefill_q8
    kernel k_l3_projection
    kernel k_l3_rope_kv
    kernel k_attn
    kernel k_l3_attn_split
    kernel k_l3_attn_merge
    kernel k_lamport_ar_res
    kernel k_ar_two_shot
    kernel k_ar_res_norm_q8_1
    kernel k_ar_batch
    kernel k_ar_batch_norm_q8_1
    kernel k_swiglu
    kernel k_l3_argmax
align 256
code_end:

section .bss
active_batch_slots: resq 1
batch_call:     resd 1
position:       resd 1
compute_head:   resd 1
ar_call:        resd 1
local_slices:   resd 1
plan_stride:    resd 1
batch_count:    resd 1

section .text

l3_gpu_fail:
    mov r12,rdi
    and rsp,-16
    call kfd_mgpu_fini
    mov rdi,r12
    jmp l3_fail

%macro arg_ptr 2
    mov rax,[%2]
    mov [r13+%1],rax
%endmacro

%macro activation 2
    mov rax,[r12+Rank. %+ %2]
    add rax,r8
    mov [r13+%1],rax
%endmacro

%macro arg_val 2
    mov eax,[%2]
    mov [r13+%1],eax
%endmacro

%macro emit 2-3 0
    lea rax,[%1]
    mov [rbx+Dispatch.kernel],rax
    mov [rbx+Dispatch.args],r13
    mov [rbx+Dispatch.grid],ecx
    mov eax,%2
    mov [rbx+Dispatch.block],eax
    mov dword [rbx+Dispatch.lds],%3
    add rbx,Dispatch_size
    add r13,L3_ARG_BYTES
%endmacro

%macro norm 1
    activation 8, residual
    arg_ptr 16, %1
    arg_val 24, model+Model.hidden
    arg_val 28, model+Model.epsilon
    cmp dword [model+Model.hidden],4096
    je %%fuse
    cmp dword [model+Model.hidden],8192
    jne %%generic
%%fuse:
    activation 0, quant
    mov ecx,1024
    emit k_l3_rmsnorm_q8, 1024, 1024
    add rbx,Dispatch_size
    jmp %%done
%%generic:
    activation 0, vec
    mov ecx,256
    emit k_rmsnorm, 256, 1024
    quant model+Model.hidden
%%done:
%endmacro

%macro quant 1
    activation 0, quant
    activation 8, vec
    mov ecx,[%1]
    mov [r13+16],ecx
    emit k_quant_q8_1, 32
%endmacro

%macro gemv 4
    test r8d,r8d
    jnz %%unused
    arg_ptr 0, r12+Rank. %+ %1
    arg_ptr 8, %2
    arg_ptr 16, r12+Rank.quant
    mov ecx,[%3]
    mov [r13+24],ecx
    arg_val 28, %4
    mov eax,[activation_stride]
    mov [r13+32],eax
    mov [r13+36],eax
%ifidni %1, vec
    mov esi,[local_slices]
    bsf eax,esi
    mov [r13+44],eax
    shl esi,5
    imul ecx,esi
    mov eax,ecx
    shr eax,1
    mov [rbx+Dispatch.batch_grid],eax
    emit k_l3_projection, esi, 32
%else
    mov eax,ecx
    shl eax,4
    mov [rbx+Dispatch.batch_grid],eax
    add ecx,3
    shr ecx,2
    shl ecx,5
    emit k_l3_gemv_q8, 32
%endif
    jmp %%done
%%unused:
    add rbx,Dispatch_size
%%done:
%endmacro

%macro reduce_then_norm 1-2
    test r8d,r8d
    jz %%prepare
    cmp qword [batch_slots],0
    je %%prepare
    add rbx,Dispatch_size
%if %0 == 2
    cmp r15d,1
    je %%done
%endif
    add rbx,2*Dispatch_size
    jmp %%done
%%prepare:
    activation 0, residual
    activation 8, vec
    arg_ptr 16, ar_slots
    arg_ptr 24, ar_status
    arg_val 32, model+Model.hidden
    arg_val 36, split+Split.tp
    arg_val 40, r12+Rank.index
    mov dword [r13+52],1
    mov ecx,[model+Model.hidden]
    cmp ecx,4096
    je %%two_shot
    cmp ecx,8192
    je %%two_shot
    shr ecx,2
    emit k_lamport_ar_res, 32
%if %0 == 2
    cmp r15d,1
    je %%done
%endif
    norm %1
    jmp %%done
%%two_shot:
%if %0 == 2
    cmp r15d,1
    jne %%fused
    shr ecx,2
    emit k_ar_two_shot, 256
    jmp %%done
%endif
%%fused:
    arg_ptr 56, %1
    activation 64, quant
    arg_val 72, model+Model.epsilon
    mov ecx,1024
    emit k_ar_res_norm_q8_1, 1024, 32768
    add r13,L3_ARG_BYTES
    add rbx,2*Dispatch_size
%%done:
%endmacro

l3_start:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi
    mov [batch_count],esi
    mov edi,[split+Split.tp]
    call kfd_mgpu_init
    test rax,rax
    js .init_error
    lea rdi,[code]
    mov esi,code_end-code
    call kfd_mgpu_load_code
    test rax,rax
    js .load_error
    mov edi,ebx
    mov esi,[batch_count]
    call l3_upload

    imul eax,[model+Model.layers],Block_size
    add eax,Dispatch_size
    mov [plan_stride],eax

    mov eax,[model+Model.hidden]
    or eax,[model+Model.ffn]
    or eax,L3_MAX_TP*256
    bsf ecx,eax
    mov eax,1
    shl eax,cl
    shr eax,8
    xor edx,edx
    div dword [split+Split.tp]
    mov [local_slices],eax

    lea r12,[ranks]
.rank:
    lea rbx,[r12+Rank.commands]
    mov r13,[r12+Rank.args]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,[batch_count]
.slot:
    activation 0, residual
    mov rax,[embedding]
    add rax,r9
    mov [r13+8],rax
    mov eax,[model+Model.head_dim]
    shr eax,1
    add eax,[model+Model.hidden]
    mov [r13+16],eax
    lea ecx,[rax+1023]
    shr ecx,2
    and ecx,-256
    emit k_copy_f32, 256

    lea r14,[r12+Rank.layers]
    mov r15d,[model+Model.layers]
    norm r14+GpuLayer.attn_norm
.layer:
    gemv wide, r14+GpuLayer.qkv, split+Split.qkv, model+Model.hidden

    activation 0, wide
    arg_ptr 8, r14+GpuLayer.k_cache
    arg_ptr 16, r14+GpuLayer.v_cache
    arg_ptr 24, r12+Rank.factors
    arg_val 36, split+Split.heads
    arg_val 40, split+Split.kv_heads
    arg_val 44, model+Model.head_dim
    activation 48, angles
    mov edx,[model+Model.head_dim]
    add edx,63
    shr edx,1
    and edx,-32
    mov ecx,[split+Split.heads]
    add ecx,[split+Split.kv_heads]
    imul ecx,edx
    emit k_l3_rope_kv, edx

    activation 0, vec
    activation 8, wide
    arg_ptr 16, r14+GpuLayer.k_cache
    arg_ptr 24, r14+GpuLayer.v_cache
    arg_val 36, split+Split.kv_heads
    arg_val 40, model+Model.head_dim
    arg_val 44, model+Model.gqa_shift
    arg_val 48, model+Model.scale
    arg_ptr 56, r12+Rank.attn_scratch
    xor ecx,ecx
    emit k_attn, 32, 1024
    sub r13,L3_ARG_BYTES
    mov ecx,[split+Split.heads]
    shl ecx,10
    emit k_l3_attn_merge, 128

    quant split+Split.query
    gemv vec, r14+GpuLayer.attn_output, model+Model.hidden, split+Split.query
    reduce_then_norm r14+GpuLayer.ffn_norm
    gemv wide, r14+GpuLayer.gate_up, split+Split.gate_up, model+Model.hidden

    mov ecx,[split+Split.ffn]
    activation 8, wide
    lea rax,[rax+rcx*4]
    mov [r13+16],rax
    mov [r13+24],ecx
    activation 32, quant
    emit k_swiglu, 256
    gemv vec, r14+GpuLayer.down, model+Model.hidden, split+Split.ffn
    reduce_then_norm r14+GpuLayer_size+GpuLayer.attn_norm, next_layer

    add r14,GpuLayer_size
    dec r15d
    jnz .layer

    add r8d,[activation_stride]
    add r9d,[embedding_stride]
    dec r10d
    jnz .slot
    lea rbx,[r12+Rank.head]
    xor r8d,r8d
    norm r12+Rank.output_norm
    gemv logits, r12+Rank.output, r12+Rank.rows, model+Model.hidden
    arg_ptr 0, r12+Rank.partials
    arg_ptr 8, r12+Rank.logits
    arg_val 16, r12+Rank.rows
    arg_val 20, r12+Rank.first_id
    mov ecx,L3_ARGMAX_WAVES*32
    mov [r13+24],ecx
    emit k_l3_argmax, 32
    arg_ptr 0, r12+Rank.result
    arg_ptr 8, r12+Rank.partials
    mov dword [r13+16],L3_ARGMAX_WAVES
    mov dword [r13+20],-1
    mov ecx,32
    mov [r13+24],ecx
    emit k_l3_argmax, 32

    mov eax,[r12+Rank.index]
    inc eax
    add r12,Rank_size
    cmp eax,[split+Split.tp]
    jb .rank
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.init_error:
    fail err_init
.load_error:
    lea rdi,[err_load]
    jmp l3_gpu_fail

submit:
    sub rsp,8
.next:
    mov edi,[r12+Rank.index]
    mov rsi,[rbx+Dispatch.kernel]
    test rsi,rsi
    jz .skip
    mov rdx,[rbx+Dispatch.args]
    mov ecx,[rbx+Dispatch.grid]
    mov r8d,[rbx+Dispatch.block]
    mov r9d,[rbx+Dispatch.lds]
    call kfd_mgpu_enqueue
    test rax,rax
    js .failed
.skip:
    add rbx,Dispatch_size
    cmp rbx,r14
    jb .next
    add rsp,8
    ret
.failed:
    lea rdi,[err_submit]
    jmp l3_gpu_fail

patch_layer:
    mov rax,[rbx+Block.rope+Dispatch.args]
    mov [rax+32],ecx
    inc ecx
    mov rax,[rbx+Block.attn+Dispatch.args]
    mov [rax+32],ecx
    cmp qword [r12+Rank.attn_scratch],0
    je .short_context
    cmp ecx,8
    jbe .short_context
    add ecx,7
    shr ecx,3
    mov [rax+52],ecx
    imul ecx,[split+Split.heads]
    shl ecx,5
    mov [rbx+Block.attn+Dispatch.grid],ecx
    lea rax,[k_l3_attn_split]
    mov [rbx+Block.attn+Dispatch.kernel],rax
    lea rax,[k_l3_attn_merge]
    mov [rbx+Block.attn_merge+Dispatch.kernel],rax
    mov ecx,[model+Model.gqa_shift]
    mov eax,32
    shl eax,cl
    mov [rbx+Block.attn+Dispatch.block],eax
    mov dword [rbx+Block.attn+Dispatch.lds],0
    jmp .ar
.short_context:
    lea rax,[k_attn]
    mov [rbx+Block.attn+Dispatch.kernel],rax
    mov qword [rbx+Block.attn_merge+Dispatch.kernel],0
    mov ecx,[split+Split.heads]
    shl ecx,5
    mov [rbx+Block.attn+Dispatch.grid],ecx
    mov dword [rbx+Block.attn+Dispatch.block],32
    mov dword [rbx+Block.attn+Dispatch.lds],1024
.ar:
    cmp qword [active_batch_slots],0
    jne .done
    mov rcx,[ar_slots]
    mov rax,[rbx+Block.attn_ar+Dispatch.args]
    mov [rax+16],rcx
    mov [rax+44],edx
    add edx,[batch_count]
    mov rax,[rbx+Block.ffn_ar+Dispatch.args]
    mov [rax+16],rcx
    mov [rax+44],edx
    cmp dword [rbx+Block.ffn_ar+Dispatch.lds],0
    jne .done
    mov qword [rax+56],0
.done:
    ret

%macro token_group 2
    lea rbx,[r12+rbp+%1]
    mov r13d,[batch_count]
%%slot:
    lea r14,[rbx+%2-(%1)]
    call submit
    mov eax,[plan_stride]
    sub eax,%2-(%1)
    add rbx,rax
    dec r13d
    jnz %%slot
%endmacro

%macro batch_gemv 1
    lea rbx,[r12+rbp+Block. %+ %1]
    mov edi,[r12+Rank.index]
    lea rsi,[k_l3_prefill_q8]
    mov rdx,[rbx+Dispatch.args]
    mov ecx,[batch_count]
    mov [rdx+40],ecx
    mov ecx,[rbx+Dispatch.batch_grid]
    mov r8d,[rbx+Dispatch.block]
    mov r9d,2048
    call kfd_mgpu_enqueue
    test rax,rax
    js submit.failed
%endmacro

%macro batch_reduce 3
    mov rax,[active_batch_slots]
    test rax,rax
    jnz %%batch
    token_group %1, %2
    jmp %%done
%%batch:
    lea rbx,[r12+rbp+%1]
    mov edi,[r12+Rank.index]
    mov rdx,[rbx+Dispatch.args]
    mov [rdx+16],rax
    mov eax,[batch_call]
    add eax,%3
    mov [rdx+44],eax
    mov eax,[activation_stride]
    mov ecx,[batch_count]
    mov r8d,[rbx+Dispatch.block]
    mov r9d,[rbx+Dispatch.lds]
    test r9d,r9d
    jnz %%fused
    lea rsi,[k_ar_batch]
    mov [rdx+56],ecx
    mov [rdx+60],eax
    jmp %%enqueue
%%fused:
    lea rsi,[k_ar_batch_norm_q8_1]
    mov [rdx+80],ecx
    mov [rdx+84],eax
%%enqueue:
    imul ecx,[rbx+Dispatch.grid]
    call kfd_mgpu_enqueue
    test rax,rax
    js submit.failed
%%done:
%endmacro

prefill_rank:
    push r13
    test r13d,r13d
    jnz .patch
    token_group -Dispatch_size, 0
.patch:
    lea rbx,[r12+rbp]
    xor r13d,r13d
.slot:
    mov ecx,[position]
    add ecx,r13d
    mov edx,[ar_call]
    add edx,r13d
    call patch_layer
    mov eax,[plan_stride]
    add rbx,rax
    inc r13d
    cmp r13d,[batch_count]
    jb .slot
    token_group Block.attn_norm, Block.qkv
    batch_gemv qkv
    token_group Block.rope, Block.attn_output
    batch_gemv attn_output
    batch_reduce Block.attn_ar, Block.gate_up, 0
    batch_gemv gate_up
    token_group Block.swiglu, Block.down
    batch_gemv down
    batch_reduce Block.ffn_ar, Block_size, 1
    pop r13
    ret

l3_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [position],esi
    mov [compute_head],edx
    mov [batch_count],ecx
    xor eax,eax
    cmp ecx,1
    cmovne rax,[batch_slots]
    mov [active_batch_slots],rax
    mov r12,rdi
    xor r13d,r13d
.slot:
    mov edi,[r12+r13*4]
    mov esi,[position]
    add esi,r13d
    mov edx,r13d
    call l3_embed
    inc r13d
    cmp r13d,[batch_count]
    jb .slot

    xor r13d,r13d
    mov ebp,Rank.commands + Dispatch_size
.layer:
    lea r12,[ranks]
    mov r15d,[split+Split.tp]
.rank:
    cmp dword [batch_count],1
    je .single
    call prefill_rank
    jmp .next_rank
.single:
    lea rbx,[r12+rbp]
    lea r14,[rbx+Block_size]
    mov ecx,[position]
    mov edx,[ar_call]
    call patch_layer
    test r13d,r13d
    jnz .submit_layer
    sub rbx,Dispatch_size
.submit_layer:
    call submit
.next_rank:
    add r12,Rank_size
    dec r15d
    jnz .rank
    cmp qword [active_batch_slots],0
    je .per_row
    add dword [batch_call],2
    jmp .advance
.per_row:
    mov eax,[batch_count]
    add eax,eax
    add [ar_call],eax
.advance:
    add ebp,Block_size
    inc r13d
    cmp r13d,[model+Model.layers]
    jae .maybe_head
    cmp r13d,1
    je .kick
    test r13d,3
    jnz .layer
.kick:
    call kfd_mgpu_kick_all
    jmp .layer

.maybe_head:
    cmp dword [compute_head],0
    je .sync
    mov ebp,[batch_count]
    dec ebp
    imul ebp,[activation_stride]
    lea r12,[ranks]
    mov r15d,[split+Split.tp]
.head:
    lea rbx,[r12+Rank.head]
    mov rax,[rbx+Dispatch.args]
    mov rdx,[r12+Rank.residual]
    add rdx,rbp
    mov [rax+8],rdx
    lea r14,[rbx+Dispatch_size*L3_HEAD_DISPATCHES]
    call submit
    add r12,Rank_size
    dec r15d
    jnz .head
.sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .sync_error
    mov rbx,[ar_status]
    cmp dword [rbx],0
    jne .ar_error
    cmp dword [compute_head],0
    je .done

    lea r12,[ranks]
    mov r15d,[split+Split.tp]
    mov eax,0xff800000
    movd xmm0,eax
.winner:
    mov rbx,[r12+Rank.result]
    mov ecx,[rbx]
    mov edx,[rbx+4]
    and ecx,0x7fffffff
    cmp ecx,0x7f800000
    jae .bad_result
    mov ecx,edx
    sub ecx,[r12+Rank.first_id]
    cmp ecx,[r12+Rank.rows]
    jae .bad_result
    movss xmm1,[rbx]
    ucomiss xmm1,xmm0
    jbe .keep
    movaps xmm0,xmm1
    mov eax,edx
.keep:
    add r12,Rank_size
    dec r15d
    jnz .winner
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.sync_error:
    lea rdi,[err_sync]
    jmp l3_gpu_fail
.bad_result:
    lea rdi,[err_argmax]
    jmp l3_gpu_fail
.ar_error:
    say msg_rank
    mov eax,[rbx+4]
    call l3_print_uint
    say msg_call
    mov eax,[rbx+8]
    call l3_print_uint
    say msg_peer
    mov eax,[rbx+12]
    call l3_print_uint
    say newline
    lea rdi,[err_ar]
    jmp l3_gpu_fail
