; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "kfd_consts.inc"
%include "llama3_consts.inc"

extern l3_fail, l3_uint
global gg_load, gg_meta, gg_split, gg_suffix
global model, layers, split

%define MAX_META        256
%define MAX_TENSORS     (9 * L3_MAX_LAYERS + 4)
%define GG_UINT16       2
%define GG_UINT32       4
%define GG_INT32        5
%define GG_FLOAT32      6
%define GG_STRING       8
%define GG_ARRAY        9
%define GGML_F32        0
%define GGML_Q8_0       8

struc Tensor
    .name:      resq 1
    .data:      resq 1
    .bytes:     resq 1
    .cols:      resd 1
    .rows:      resd 1
endstruc

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
key_arch:       db 'general.architecture',0
arch_llama:     db 'llama',0
key_align:      db 'general.alignment',0
key_split_no:   db 'split.no',0
key_splits:     db 'split.count',0
key_tensors:    db 'split.tensors.count',0
key_layers:     db 'llama.block_count',0
key_context:    db 'llama.context_length',0
key_hidden:     db 'llama.embedding_length',0
key_ffn:        db 'llama.feed_forward_length',0
key_heads:      db 'llama.attention.head_count',0
key_kv_heads:   db 'llama.attention.head_count_kv',0
key_head_dim:   db 'llama.rope.dimension_count',0
key_freq_base:  db 'llama.rope.freq_base',0
key_epsilon:    db 'llama.attention.layer_norm_rms_epsilon',0
key_vocab:      db 'llama.vocab_size',0
key_tokens:     db 'tokenizer.ggml.tokens',0

embedding:      db 'token_embd.weight',0
output:         db 'output.weight',0
output_norm:    db 'output_norm.weight',0
factors:        db 'rope_freqs.weight',0
attn_norm:      db '.attn_norm.weight',0
query:          db '.attn_q.weight',0
key:            db '.attn_k.weight',0
value:          db '.attn_v.weight',0
attn_output:    db '.attn_output.weight',0
ffn_norm:       db '.ffn_norm.weight',0
gate:           db '.ffn_gate.weight',0
up:             db '.ffn_up.weight',0
down:           db '.ffn_down.weight',0

err_open:       db 'llama3: cannot open or map GGUF: ',0
err_header:     db 'llama3: invalid or truncated GGUF v3 file',10,0
err_meta:       db 'llama3: missing or invalid GGUF key: ',0
err_arch:       db 'llama3: expected general.architecture = llama',10,0
err_split:      db 'llama3: inconsistent GGUF split; pass the first shard',10,0
err_shape:      db 'llama3: unsupported Llama dimensions or RoPE parameters',10,0
err_weight:     db 'llama3: missing tensor or incorrect shape: ',0
err_extra:      db 'llama3: duplicate or unexpected tensor',10,0
err_type:       db 'llama3: expected Q8_0 matrix or F32 vector; tensor ',0
err_is:         db ' has GGML type ',0

section .bss
alignb 16
model:          resb Model_size
layers:         resb Layer_size * L3_MAX_LAYERS
split:          resb Split_size
meta_table:     resq 2 * MAX_META
other_table:    resq 2 * MAX_META
meta_ptr:       resq 1
meta_count:     resd 1
first_count:    resd 1
shard_index:    resd 1
split_total:    resd 1
bound_count:    resd 1
alignb 16
tensors:        resb Tensor_size * MAX_TENSORS
stat_buf:       resb 144
model_path:     resb L3_MAX_PATH
tensor_name:    resb 128
error_buf:      resb L3_MAX_PATH + 128

section .text

copy_str:
    lodsb
    stosb
    test al,al
    jnz copy_str
    dec rdi
    ret

named_error:
    push rdi
    lea rdi,[error_buf]
    call copy_str
    pop rsi
    call copy_str
finish_error:
    mov word [rdi],10
    fail error_buf

bad_header:
    fail err_header
bad_split:
    fail err_split
bad_shape:
    fail err_shape
bad_meta:
    lea rsi,[err_meta]
    jmp named_error

gg_suffix:
    mov eax,1
    xor edx,edx
    cmp esi,20
    jb .done
    cmp byte [rdi-20],'-'
    jne .done
    cmp dword [rdi-14],'-of-'
    jne .done
    cmp dword [rdi-5],'.ggu'
    jne .done
    cmp byte [rdi-1],'f'
    jne .done
    lea rsi,[rdi-19]
    call .five_digits
    jc .plain
    mov edx,eax
    add rsi,4
    call .five_digits
    jc .plain
    test edx,edx
    jz bad_split
    test eax,eax
    jz bad_split
.done:
    ret
.plain:
    mov eax,1
    xor edx,edx
    ret
.five_digits:
    mov ecx,5
    xor eax,eax
.next:
    movzx r9d,byte [rsi]
    sub r9d,'0'
    cmp r9d,9
    ja .not_numeric
    imul eax,eax,10
    add eax,r9d
    inc rsi
    dec ecx
    jnz .next
    clc
    ret
.not_numeric:
    stc
    ret

gg_load:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rsi,rdi
    mov ecx,L3_MAX_PATH
    xor eax,eax
    repne scasb
    jne bad_header
    sub rdi,rsi
    mov rcx,rdi
    lea rdi,[model_path]
    rep movsb
    dec rdi
    mov rbx,rdi
    lea rax,[model_path]
    mov rsi,rdi
    sub rsi,rax
    call gg_suffix
    cmp edx,1
    ja bad_split
    cmp eax,MAX_TENSORS
    ja bad_split
    mov [model+Model.shards],eax
    lea rax,[meta_table]
    mov [meta_ptr],rax
.shard:
    call parse_shard
    lea rax,[other_table]
    mov [meta_ptr],rax
    inc dword [shard_index]
    mov eax,[shard_index]
    cmp eax,[model+Model.shards]
    jae .all_mapped
    inc eax
    lea rdi,[rbx-14]
    mov ecx,10
.number:
    xor edx,edx
    div ecx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test eax,eax
    jnz .number
    jmp .shard
.all_mapped:
    mov eax,[split_total]
    test eax,eax
    jz .bind
    cmp eax,[model+Model.tensors]
    jne bad_split
.bind:
    lea rax,[meta_table]
    mov [meta_ptr],rax
    mov eax,[first_count]
    mov [meta_count],eax
    call read_dimensions
    call bind_weights
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

map_file:
    mov edi,AT_FDCWD
    lea rsi,[model_path]
    mov edx,O_RDONLY
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .failed
    mov r12d,eax
    mov edi,eax
    lea rsi,[stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .failed
    mov rsi,[stat_buf+48]
    cmp rsi,24
    jl bad_header
    xor edi,edi
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .failed
    mov rbp,rax
    lea r8,[rbp+rsi]
    mov edi,r12d
    mov eax,SYS_close
    syscall
    mov rsi,rbp
    ret
.failed:
    lea rdi,[model_path]
    lea rsi,[err_open]
    jmp named_error

%macro need 1
    lea r11,[rsi+%1]
    cmp r11,r8
    ja bad_header
%endmacro

skip_string:
    need 8
    lodsq
    add rsi,rax
    jc bad_header
    cmp rsi,r8
    ja bad_header
    ret

parse_shard:
    call map_file
    lodsd
    cmp eax,'GGUF'
    jne bad_header
    lodsd
    cmp eax,3
    jne bad_header
    lodsq
    cmp rax,MAX_TENSORS
    ja bad_header
    mov r12d,[model+Model.tensors]
    add eax,r12d
    cmp eax,MAX_TENSORS
    ja bad_header
    mov [model+Model.tensors],eax
    lodsq
    cmp rax,MAX_META
    ja bad_header
    mov [meta_count],eax
    mov r14d,eax
    mov r15,[meta_ptr]
.metadata:
    test r14d,r14d
    jz .split
    mov [r15],rsi
    call skip_string
    mov [r15+8],rsi
    need 4
    lodsd
    mov ecx,1
    cmp eax,GG_ARRAY
    jne .scalar
    need 12
    lodsd
    mov rcx,[rsi]
    add rsi,8
    cmp rcx,0x7fffffff
    ja bad_header
.scalar:
    cmp eax,GG_STRING
    je .strings
    cmp eax,12
    ja bad_header
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    test eax,eax
    jz bad_header
    imul rax,rcx
    add rsi,rax
    cmp rsi,r8
    ja bad_header
    jmp .next_key
.strings:
    test ecx,ecx
    jz .next_key
    call skip_string
    dec ecx
    jmp .strings
.next_key:
    add r15,16
    dec r14d
    jmp .metadata
.split:
    cmp dword [shard_index],0
    jne .check_split
    mov eax,[meta_count]
    mov [first_count],eax
    cmp dword [model+Model.shards],1
    jne .check_split
    lea rdi,[key_splits]
    call gg_meta
    test rax,rax
    jnz .check_split
    lea rdi,[key_split_no]
    call gg_meta
    test rax,rax
    jnz bad_split
    lea rdi,[key_tensors]
    call gg_meta
    test rax,rax
    jnz bad_split
    jmp .table
.check_split:
    lea rdi,[key_splits]
    mov edx,GG_UINT16
    call require_meta
    movzx eax,word [rax]
    cmp eax,[model+Model.shards]
    jne bad_split
    lea rdi,[key_split_no]
    call require_meta
    movzx eax,word [rax]
    cmp eax,[shard_index]
    jne bad_split
    lea rdi,[key_tensors]
    mov edx,GG_INT32
    call require_meta
    mov eax,[rax]
    test eax,eax
    jle bad_split
    cmp dword [shard_index],0
    je .first
    cmp eax,[split_total]
    jne bad_split
.first:
    mov [split_total],eax
.table:
    imul r14d,r12d,Tensor_size
    lea r15,[tensors]
    add r15,r14
    mov r13,r15
    mov r14d,[model+Model.tensors]
    sub r14d,r12d
.tensor:
    test r14d,r14d
    jz .align_data
    mov [r15+Tensor.name],rsi
    call skip_string
    cmp rax,127
    ja bad_header
    need 24
    lodsd
    mov ecx,eax
    lodsq
    test rax,rax
    jz bad_header
    cmp rax,L3_MAX_FFN
    ja bad_shape
    mov [r15+Tensor.cols],eax
    cmp ecx,1
    je .vector
    cmp ecx,2
    jne bad_shape
    need 20
    lodsq
    test rax,rax
    jz bad_header
    cmp rax,L3_MAX_VOCAB
    ja bad_shape
    mov [r15+Tensor.rows],eax
    lodsd
    cmp eax,GGML_Q8_0
    jne .type_error
    inc dword [model+Model.q8_count]
    mov eax,[r15+Tensor.cols]
    test eax,31
    jnz bad_shape
    shr eax,5
    imul eax,eax,34
    mov ecx,[r15+Tensor.rows]
    imul rax,rcx
    jmp .size
.vector:
    lodsd
    cmp eax,GGML_F32
    jne .type_error
    inc dword [model+Model.f32_count]
    mov eax,[r15+Tensor.cols]
    shl eax,2
.size:
    mov [r15+Tensor.bytes],rax
    lodsq
    mov [r15+Tensor.data],rax
    add r15,Tensor_size
    dec r14d
    jmp .tensor
.type_error:
    push rax
    lea rdi,[error_buf]
    lea rsi,[err_type]
    call copy_str
    mov rsi,[r15+Tensor.name]
    lodsq
    mov ecx,eax
    rep movsb
    lea rsi,[err_is]
    call copy_str
    pop rax
    call l3_uint
    jmp finish_error
.align_data:
    lea rdi,[key_align]
    call gg_meta
    mov edx,32
    test rax,rax
    jz .default_align
    cmp dword [rax],GG_UINT32
    jne bad_meta
    mov edx,[rax+4]
    cmp edx,8
    jb bad_meta
    lea eax,[rdx-1]
    test edx,eax
    jnz bad_meta
.default_align:
    lea rcx,[rdx-1]
    sub rsi,rbp
    add rsi,rcx
    neg rdx
    and rsi,rdx
    add rsi,rbp
    cmp rsi,r8
    ja bad_header
    sub r8,rsi
    xor r9d,r9d
.resolve:
    cmp r13,r15
    je .done
    mov rax,[r13+Tensor.data]
    cmp rax,r9
    jnz bad_header
    add rax,[r13+Tensor.bytes]
    jc bad_header
    cmp rax,r8
    ja bad_header
    lea r9,[rax+rcx]
    and r9,rdx
    add [r13+Tensor.data],rsi
    add r13,Tensor_size
    jmp .resolve
.done:
    ret

gg_equal:
    xor ecx,ecx
.match:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .different
    cmp al,[rsi+rcx+8]
    jne .different
    inc ecx
    jmp .match
.end:
    cmp byte [rdi+rcx],0
    ret
.different:
    or eax,1
    ret

gg_meta:
    push rsi
    mov r9,[meta_ptr]
    mov r10d,[meta_count]
.next:
    test r10d,r10d
    jz .absent
    mov rsi,[r9]
    call gg_equal
    je .found
    add r9,16
    dec r10d
    jmp .next
.found:
    mov rax,[r9+8]
    pop rsi
    ret
.absent:
    xor eax,eax
    pop rsi
    ret

require_meta:
    call gg_meta
    test rax,rax
    jz bad_meta
    cmp [rax],edx
    jne bad_meta
    add rax,4
    ret

%macro dimension 2-3 GG_UINT32
    lea rdi,[key_ %+ %1]
    mov edx,%3
    call require_meta
    mov eax,[rax]
    test eax,eax
    jle bad_meta
    cmp eax,%2
    ja bad_meta
    mov [model+Model. %+ %1],eax
%endmacro

read_dimensions:
    lea rdi,[key_arch]
    mov edx,GG_STRING
    call require_meta
    mov rsi,rax
    lea rdi,[arch_llama]
    call gg_equal
    jne .not_llama
    dimension layers, L3_MAX_LAYERS
    dimension context, 0x7fffffff
    dimension hidden, L3_MAX_HIDDEN
    dimension ffn, L3_MAX_FFN
    dimension heads, L3_MAX_HIDDEN
    dimension kv_heads, L3_MAX_HIDDEN
    dimension head_dim, L3_MAX_HEAD_DIM
    dimension freq_base, 0x7f7fffff, GG_FLOAT32
    dimension epsilon, 0x7f7fffff, GG_FLOAT32

    lea rdi,[key_vocab]
    call gg_meta
    test rax,rax
    jz .from_tokens
    cmp dword [rax],GG_UINT32
    jne bad_meta
    mov eax,[rax+4]
    mov [model+Model.vocab],eax
.from_tokens:
    lea rdi,[key_tokens]
    call gg_meta
    test rax,rax
    jz .vocab
    cmp dword [rax],GG_ARRAY
    jne bad_meta
    cmp dword [rax+4],GG_STRING
    jne bad_meta
    mov eax,[rax+8]
    cmp dword [model+Model.vocab],0
    je .set_vocab
    cmp [model+Model.vocab],eax
    jne bad_meta
.set_vocab:
    mov [model+Model.vocab],eax
.vocab:
    mov eax,[model+Model.vocab]
    cmp eax,6
    jb bad_shape
    cmp eax,L3_MAX_VOCAB
    ja bad_shape
    test eax,1
    jnz bad_shape
    mov ecx,[model+Model.head_dim]
    test ecx,31
    jnz bad_shape
    mov eax,[model+Model.heads]
    mov edx,eax
    imul edx,ecx
    cmp edx,[model+Model.hidden]
    jne bad_shape
    xor edx,edx
    div dword [model+Model.kv_heads]
    test edx,edx
    jnz bad_shape
    lea edx,[rax-1]
    test eax,edx
    jnz bad_shape
    bsf eax,eax
    mov [model+Model.gqa_shift],eax
    imul ecx,[model+Model.kv_heads]
    mov [model+Model.kv_dim],ecx
    fld1
    fild dword [model+Model.head_dim]
    fsqrt
    fdivp st1,st0
    fstp dword [model+Model.scale]
    fld1
    fld dword [model+Model.freq_base]
    fyl2x
    fadd st0,st0
    fchs
    fidiv dword [model+Model.head_dim]
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp st1,st0
    fscale
    fstp st1
    fstp dword [model+Model.rope_step]
    ret
.not_llama:
    fail err_arch

require_tensor:
    call find_tensor
    test rax,rax
    jz bad_weight
    ret

find_tensor:
    mov r9d,esi
    mov r10d,[model+Model.tensors]
    lea r11,[tensors]
.next:
    mov rsi,[r11+Tensor.name]
    call gg_equal
    je .found
    add r11,Tensor_size
    dec r10d
    jnz .next
    xor eax,eax
    ret
.found:
    cmp [r11+Tensor.cols],r9d
    jne bad_weight
    cmp [r11+Tensor.rows],edx
    jne bad_weight
    inc dword [bound_count]
    mov rax,[r11+Tensor.data]
    ret
bad_weight:
    lea rsi,[err_weight]
    jmp named_error

%macro layer_tensor 2-3
    mov rdi,r13
    lea rsi,[%1]
    call copy_str
    lea rdi,[tensor_name]
    mov esi,[model+Model. %+ %2]
%if %0 == 3
    mov edx,[model+Model. %+ %3]
%else
    xor edx,edx
%endif
    call require_tensor
    mov [r12+Layer. %+ %1],rax
%endmacro

bind_weights:
    cmp dword [model+Model.tensors],0
    je .extra
    lea rdi,[embedding]
    mov esi,[model+Model.hidden]
    mov edx,[model+Model.vocab]
    call require_tensor
    mov [model+Model.embedding],rax
    lea rdi,[output]
    mov esi,[model+Model.hidden]
    mov edx,[model+Model.vocab]
    call find_tensor
    test rax,rax
    cmovz rax,[model+Model.embedding]
    mov [model+Model.output],rax
    lea rdi,[output_norm]
    mov esi,[model+Model.hidden]
    xor edx,edx
    call require_tensor
    mov [model+Model.output_norm],rax
    lea rdi,[factors]
    mov esi,[model+Model.head_dim]
    shr esi,1
    xor edx,edx
    call find_tensor
    mov [model+Model.factors],rax
    test rax,rax
    jz .layers
    mov ecx,[model+Model.head_dim]
    shr ecx,1
.factor:
    mov edx,[rax+rcx*4-4]
    test edx,edx
    jle bad_shape
    cmp edx,0x7f800000
    jae bad_shape
    dec ecx
    jnz .factor
.layers:
    lea r12,[layers]
    xor ebx,ebx
.next:
    lea rdi,[tensor_name]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,ebx
    call l3_uint
    mov r13,rdi
    layer_tensor attn_norm, hidden
    layer_tensor query, hidden, hidden
    layer_tensor key, hidden, kv_dim
    layer_tensor value, hidden, kv_dim
    layer_tensor attn_output, hidden, hidden
    layer_tensor ffn_norm, hidden
    layer_tensor gate, hidden, ffn
    layer_tensor up, hidden, ffn
    layer_tensor down, ffn, hidden
    add r12,Layer_size
    inc ebx
    cmp ebx,[model+Model.layers]
    jb .next
    mov eax,[bound_count]
    cmp eax,[model+Model.tensors]
    jne .extra
    ret
.extra:
    fail err_extra

%macro divide_dim 2
    mov eax,[model+Model. %+ %1]
    xor edx,edx
    div edi
    test edx,edx
    jnz .invalid
    mov [split+Split. %+ %2],eax
%endmacro

gg_split:
    test edi,edi
    jz .invalid
    cmp edi,L3_MAX_TP
    ja .invalid
    lea eax,[rdi-1]
    test edi,eax
    jnz .invalid
    mov [split+Split.tp],edi
    divide_dim heads, heads
    divide_dim kv_heads, kv_heads
    divide_dim hidden, query
    test eax,255
    jnz .invalid
    divide_dim kv_dim, kv
    add eax,eax
    add eax,[split+Split.query]
    mov [split+Split.qkv],eax
    divide_dim ffn, ffn
    test eax,255
    jnz .invalid
    add eax,eax
    mov [split+Split.gate_up],eax

    mov eax,[model+Model.vocab]
    xor edx,edx
    div edi
    and eax,-2
    jz .invalid
    mov [split+Split.vocab],eax
    lea ecx,[rdi-1]
    imul ecx,eax
    mov eax,[model+Model.vocab]
    sub eax,ecx
    mov [split+Split.last_vocab],eax

    mov ecx,[model+Model.hidden]
    mov edx,ecx
    shr edx,5
    imul edx,edx,34
    mov [split+Split.row_bytes],edx
    mov eax,[split+Split.qkv]
    add eax,[split+Split.query]
    add eax,[split+Split.gate_up]
    add eax,[split+Split.ffn]
    imul eax,edx
    lea eax,[rax+rcx*8]
    mov [split+Split.layer_bytes],eax
    mov esi,[model+Model.layers]
    imul rax,rsi
    lea rax,[rax+rcx*4]
    cmp qword [model+Model.factors],0
    je .head
    mov ecx,[model+Model.head_dim]
    lea rax,[rax+rcx*2]
.head:
    mov ecx,[split+Split.vocab]
    imul rcx,rdx
    add rcx,rax
    mov [split+Split.weight_bytes],rcx
    mov ecx,[split+Split.last_vocab]
    imul rcx,rdx
    add rcx,rax
    mov [split+Split.last_bytes],rcx
    xor eax,eax
    ret
.invalid:
    mov eax,-1
    ret
