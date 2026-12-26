; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

bits 64
default rel
%include "kfd_consts.inc"
%include "llama3_consts.inc"
%include "model_paths.inc"

global _start
extern gg_load, gg_split, gg_suffix, model, split
extern l3_fail, l3_print_uint, l3_fixed, l3_write, kfd_print_str
extern l3_start, l3_step, l3_dump, kfd_mgpu_fini
extern tok_init, tok_encode_raw, tok_encode_chat, tok_print, tok_is_eog

%define MAX_PROMPT_BYTES  (1024 * 1024)
%define MAX_CONTEXT       1048576

section .rodata
usage:          db 'Usage: llama3_kfd [--model-dir DIR | --model FILE] [--tp 1|2|4|8] [--ctx N]',10
                db '                  [--info] [--raw] [--ids FILE] [--dump-top5 FILE] [--ignore-eos]',10
                db '                  [prompt | @file] [max_new]',10
                db '  --ids replaces the prompt. Use max_new=0 with --dump-top5 for prompt logits only.',10,0
opt_info:       db '--info',0
opt_help:       db '--help',0
opt_model:      db '--model',0
opt_tp:         db '--tp',0
opt_ctx:        db '--ctx',0
opt_raw:        db '--raw',0
opt_ids:        db '--ids',0
opt_dump:       db '--dump-top5',0
opt_ignore:     db '--ignore-eos',0
default_prompt: db 'Explain in two short sentences what a GPU is.',0
empty:          db 0
err_path:       db 'llama3: cannot scan model directory; use --model FILE',10,0
err_ambiguous:  db 'llama3: expected one GGUF or first shard in model directory',10,0
err_tp:         db 'llama3: incompatible TP; need 1, 2, 4 or 8, whole Q/KV heads and K divisible by 256 per rank',10,0
err_ctx:        db 'llama3: invalid --ctx or prompt and generation exceed context',10,0
err_tokenizer:  db 'llama3: tokenizer initialization or encoding failed',10,0
err_input:      db 'llama3: cannot read prompt file or input exceeds 1 MiB',10,0
err_ids:        db 'llama3: expected one valid decimal token id per line',10,0
err_dump:       db 'llama3: cannot create --dump-top5 file; use a new path',10,0
err_clock:      db 'llama3: monotonic clock failed',10,0
msg_prompt:     db 'Prompt: ',0
msg_ids:        db '[token ids]',0
msg_output:     db 10,'--- Output ---',10,0
stats_tp:       db 10,'[llama3] tp=',0
stats_prompt:   db ' prompt_tokens=',0
stats_gen:      db ' gen_tokens=',0
stats_load:     db ' load_s=',0
stats_ttft:     db ' ttft_ms=',0
stats_prefill:  db ' prefill_tok_s=',0
stats_decode:   db ' decode_tok_s=',0
newline:        db 10,0
msg_model:      db 'llama GGUF v3 shards=',0
msg_tensors:    db ' tensors=',0
msg_q8:         db ' Q8_0=',0
msg_f32:        db ' F32=',0
msg_layers:     db 10,'layers=',0
msg_hidden:     db ' hidden=',0
msg_ffn:        db ' ffn=',0
msg_context:    db ' context=',0
msg_vocab:      db ' vocab=',0
msg_heads:      db 10,'heads=',0
msg_kv:         db ' kv_heads=',0
msg_dim:        db ' head_dim=',0
msg_freq:       db ' rope_base=',0
msg_epsilon:    db ' rms_epsilon=',0
msg_tp:         db 'tp=',0
msg_rank:       db ' rank=',0
msg_bytes:      db ' weight_bytes=',0
msg_invalid:    db ' unsupported split',10,0
million:        dq 1000000.0
billion:        dq 1000000000.0

section .data
max_new:        dd 80
dump_fd:        dd -1

section .bss
path:           resq 1
prompt:         resq 1
length_arg:     resq 1
prompt_len:     resq 1
ids_path:       resq 1
dump_path:      resq 1
load_start:     resq 1
load_ns:        resq 1
encode_ns:      resq 1
prompt_start:   resq 1
first_time:     resq 1
decode_ns:      resq 1
tp:             resd 1
info:           resd 1
ctx:            resd 1
raw:            resd 1
ignore_eos:     resd 1
prompt_count:   resd 1
gen_count:      resd 1
dir_path:       resb L3_MAX_PATH
dir_buf:        resb 8192
number_buf:     resb 32
ids:            resd MAX_CONTEXT
input_buffer:   resb MAX_PROMPT_BYTES+1

section .text

%macro option 2
    mov rdi,r15
    lea rsi,[%1]
    call mp_str_eq
    test eax,eax
    jnz %2
%endmacro

%macro argument 0
    add r14,8
    mov rdi,[r14]
    test rdi,rdi
    jz bad_args
    cmp byte [rdi],0
    je bad_args
%endmacro

bad_args:
    fail usage

parse_uint:
    xor eax,eax
.next:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja bad_args
    imul rax,rax,10
    add rax,rcx
    cmp rax,0x7fffffff
    ja bad_args
    inc rdi
    cmp byte [rdi],0
    jne .next
    ret

_start:
    lea r14,[rsp+8]
.next:
    add r14,8
    mov r15,[r14]
    test r15,r15
    jz .parsed
    option opt_help, .help
    option opt_info, .info
    option opt_model, .model
    option mp_s_opt_model_dir, .dir
    option opt_tp, .tp
    option opt_ctx, .ctx
    option opt_raw, .raw
    option opt_ids, .ids
    option opt_dump, .dump
    option opt_ignore, .ignore
    cmp word [r15],'--'
    je bad_args
    cmp qword [prompt],0
    jne .length
    mov [prompt],r15
    jmp .next
.length:
    cmp qword [length_arg],0
    jne bad_args
    mov [length_arg],r15
    jmp .next
.help:
    say usage
    jmp success
.info:
    mov dword [info],1
    jmp .next
.model:
    argument
    mov [path],rdi
    jmp .next
.dir:
    argument
    call mp_set_model_dir
    jmp .next
.tp:
    argument
    call parse_uint
    test eax,eax
    jz bad_args
    mov [tp],eax
    jmp .next
.ctx:
    argument
    call parse_uint
    test eax,eax
    jz bad_context
    mov [ctx],eax
    jmp .next
.raw:
    mov dword [raw],1
    jmp .next
.ids:
    argument
    mov [ids_path],rdi
    jmp .next
.dump:
    argument
    mov [dump_path],rdi
    jmp .next
.ignore:
    mov dword [ignore_eos],1
    jmp .next
.parsed:
    call clock_ns
    mov [load_start],rax
    mov rdi,[path]
    test rdi,rdi
    jz .resolve
    cmp qword [g_mp_cli_dir],0
    jne bad_args
    jmp .load
.resolve:
    call resolve_model
.load:
    call gg_load
    cmp dword [info],0
    je .decode
    call show_info
    jmp success
.decode:
    mov edi,[tp]
    test edi,edi
    jnz .split
    mov edi,1
    mov [tp],edi
.split:
    call gg_split
    test eax,eax
    jnz bad_tp
    call prepare_prompt
    mov edi,[ctx]
    mov esi,1
    cmp dword [dump_fd],-1
    jne .start
    mov esi,[prompt_count]
    mov eax,L3_BATCH
    cmp esi,eax
    cmova esi,eax
.start:
    call l3_start
    call clock_ns
    sub rax,[load_start]
    sub rax,[encode_ns]
    mov [load_ns],rax
    call generate
    call kfd_mgpu_fini
    call print_stats
success:
    xor edi,edi
    mov eax,SYS_exit
    syscall

resolve_model:
    lea rdi,[dir_path]
    lea rsi,[empty]
    call mp_resolve_path
    lea rsi,[dir_path]
    xor r15d,r15d
.length:
    inc r15d
    cmp r15d,508
    jae .error
    cmp byte [rsi+r15],0
    jne .length
    mov edi,AT_FDCWD
    mov edx,O_RDONLY | O_DIRECTORY
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .error
    mov r12d,eax
    xor ebx,ebx
.read:
    mov edi,r12d
    lea rsi,[dir_buf]
    mov edx,8192
    mov eax,SYS_getdents64
    syscall
    test rax,rax
    js .error
    jz .end
    mov r13,rsi
    lea r14,[rsi+rax]
.entry:
    cmp byte [r13+18],4
    je .skip
    lea rdi,[r13+19]
    xor esi,esi
.name:
    cmp byte [rdi],0
    je .suffix
    inc rdi
    inc esi
    jmp .name
.suffix:
    cmp esi,5
    jb .skip
    cmp dword [rdi-5],'.ggu'
    jne .skip
    cmp byte [rdi-1],'f'
    jne .skip
    call gg_suffix
    cmp edx,1
    ja .skip
    inc ebx
    cmp ebx,1
    jne .ambiguous
    lea rsi,[r13+19]
    mov rcx,rdi
    sub rcx,rsi
    inc rcx
    lea rdi,[dir_path]
    add rdi,r15
    rep movsb
.skip:
    movzx eax,word [r13+16]
    add r13,rax
    cmp r13,r14
    jb .entry
    jmp .read
.end:
    mov edi,r12d
    mov eax,SYS_close
    syscall
    test ebx,ebx
    jz .ambiguous
    lea rdi,[dir_path]
    ret
.ambiguous:
    fail err_ambiguous
.error:
    fail err_path

%macro field 2
    say %1
    mov eax,[model+Model. %+ %2]
    call l3_print_uint
%endmacro

%macro float_field 2
    say %1
    cvtss2sd xmm0,[model+Model. %+ %2]
    mulsd xmm0,[million]
    cvtsd2si rax,xmm0
    lea rdi,[number_buf]
    call l3_fixed
    mov byte [rdi],0
    say number_buf
%endmacro

show_info:
    field msg_model, shards
    field msg_tensors, tensors
    field msg_q8, q8_count
    field msg_f32, f32_count
    field msg_layers, layers
    field msg_hidden, hidden
    field msg_ffn, ffn
    field msg_context, context
    field msg_vocab, vocab
    field msg_heads, heads
    field msg_kv, kv_heads
    field msg_dim, head_dim
    float_field msg_freq, freq_base
    float_field msg_epsilon, epsilon
    say newline
    mov ebx,[tp]
    test ebx,ebx
    jnz .plan
    mov ebx,1
.plan:
    mov edi,ebx
    call gg_split
    test eax,eax
    jnz .invalid
    xor r12d,r12d
.rank:
    say msg_tp
    mov eax,ebx
    call l3_print_uint
    say msg_rank
    mov eax,r12d
    call l3_print_uint
    say msg_bytes
    inc r12d
    mov rax,[split+Split.weight_bytes]
    cmp r12d,ebx
    cmove rax,[split+Split.last_bytes]
    call l3_print_uint
    say newline
    cmp r12d,ebx
    jb .rank
.next:
    cmp dword [tp],0
    jne .done
    add ebx,ebx
    cmp ebx,L3_MAX_TP
    jbe .plan
.done:
    ret
.invalid:
    cmp dword [tp],0
    jne bad_tp
    say msg_tp
    mov eax,ebx
    call l3_print_uint
    say msg_invalid
    jmp .next
bad_tp:
    fail err_tp
bad_context:
    fail err_ctx
bad_tokens:
    fail err_tokenizer
bad_ids:
    fail err_ids

clock_ns:
    sub rsp,16
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_clock_gettime
    syscall
    test rax,rax
    js .error
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    add rsp,16
    ret
.error:
    fail err_clock

read_input:
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .error
    mov edi,eax
    lea rsi,[input_buffer]
    mov edx,MAX_PROMPT_BYTES+1
.read:
    mov eax,SYS_read
    syscall
    cmp rax,-4
    je .read
    test rax,rax
    js .error
    jz .done
    add rsi,rax
    sub rdx,rax
    jnz .read
.error:
    fail err_input
.done:
    mov byte [rsi],0
    mov eax,SYS_close
    syscall
    lea rdi,[input_buffer]
    sub rsi,rdi
    ret

read_ids:
    call read_input
    lea r8,[rdi+rsi]
    lea r9,[ids]
    xor ecx,ecx
.line:
    cmp rdi,r8
    je .end
    cmp ecx,[ctx]
    jae bad_context
    xor eax,eax
.digit:
    movzx edx,byte [rdi]
    sub edx,'0'
    cmp edx,9
    ja bad_ids
    imul eax,10
    add eax,edx
    cmp eax,[model+Model.vocab]
    jae bad_ids
    inc rdi
    cmp rdi,r8
    je .save
    cmp byte [rdi],13
    jne .lf
    inc rdi
    cmp byte [rdi],10
    jne bad_ids
.lf:
    cmp byte [rdi],10
    jne .digit
    inc rdi
.save:
    mov [r9+rcx*4],eax
    inc ecx
    jmp .line
.end:
    test ecx,ecx
    jz bad_ids
    mov eax,ecx
    ret

prepare_prompt:
    push rbx
    mov eax,[ctx]
    test eax,eax
    jnz .check
    mov eax,2048
    cmp eax,[model+Model.context]
    cmova eax,[model+Model.context]
    mov [ctx],eax
.check:
    cmp eax,MAX_CONTEXT
    ja bad_context
    cmp eax,[model+Model.context]
    ja bad_context
    cmp qword [ids_path],0
    je .length
    cmp qword [length_arg],0
    jne bad_args
    mov rax,[prompt]
    mov [length_arg],rax
.length:
    mov rdi,[length_arg]
    test rdi,rdi
    jz .init
    call parse_uint
    mov [max_new],eax
    test eax,eax
    jnz .init
    cmp qword [dump_path],0
    je bad_args
    cmp qword [ids_path],0
    jne .encode
.init:
    call tok_init
    test rax,rax
    js bad_tokens
.encode:
    call clock_ns
    mov rbx,rax
    mov rdi,[ids_path]
    test rdi,rdi
    jz .text
    call read_ids
    jmp .encoded
.text:
    mov rdi,[prompt]
    lea rax,[default_prompt]
    test rdi,rdi
    cmovz rdi,rax
    cmp byte [rdi],'@'
    jne .size
    inc rdi
    call read_input
    jmp .tokenize
.size:
    xor esi,esi
.scan:
    cmp byte [rdi+rsi],0
    je .tokenize
    inc esi
    jmp .scan
.tokenize:
    mov [prompt],rdi
    mov [prompt_len],rsi
    lea rdx,[ids]
    mov ecx,[ctx]
    cmp dword [raw],0
    jne .raw
    call tok_encode_chat
    jmp .encoded
.raw:
    call tok_encode_raw
.encoded:
    test rax,rax
    jle bad_tokens
    mov [prompt_count],eax
    mov edx,[max_new]
    test edx,edx
    jz .capacity
    dec edx
.capacity:
    add rdx,rax
    mov ecx,[ctx]
    cmp rdx,rcx
    ja bad_context
    lea rdi,[ids]
.validate:
    mov ecx,[rdi+rax*4-4]
    cmp ecx,[model+Model.vocab]
    jae bad_ids
    dec eax
    jnz .validate
    call clock_ns
    sub rax,rbx
    mov [encode_ns],rax
    mov rsi,[dump_path]
    test rsi,rsi
    jz .ready
    mov edi,AT_FDCWD
    mov edx,0o301
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .dump_error
    mov [dump_fd],eax
.ready:
    pop rbx
    ret
.dump_error:
    fail err_dump

generate:
    push r12
    push r13
    push r14
    say msg_prompt
    cmp qword [ids_path],0
    je .text
    say msg_ids
    jmp .begin
.text:
    mov edi,1
    mov rsi,[prompt]
    mov rdx,[prompt_len]
    call l3_write
.begin:
    say msg_output
    call clock_ns
    sub rax,[encode_ns]
    mov [prompt_start],rax
    xor r12d,r12d
    lea r13,[ids]
.prefill:
    cmp dword [dump_fd],-1
    jne .single
    mov ecx,[prompt_count]
    sub ecx,r12d
    xor edx,edx
    cmp ecx,L3_BATCH
    setbe dl
    jbe .step
    mov ecx,L3_BATCH
    jmp .step
.single:
    mov ecx,1
    mov edx,1
.step:
    lea rdi,[r13+r12*4]
    mov esi,r12d
    add r12d,ecx
    call l3_step
    mov r14d,eax
    mov edi,[dump_fd]
    cmp edi,-1
    je .next
    lea esi,[r12-1]
    mov edx,r14d
    call l3_dump
.next:
    cmp r12d,[prompt_count]
    jb .prefill
    ja .emit
    call clock_ns
    mov [first_time],rax
    cmp dword [max_new],0
    je .done
.emit:
    inc dword [gen_count]
    cmp dword [ignore_eos],0
    jne .print
    mov edi,r14d
    call tok_is_eog
    test eax,eax
    jnz .done
.print:
    mov edi,r14d
    call tok_print
    mov eax,[gen_count]
    cmp eax,[max_new]
    jae .done
    mov [r13+r12*4],r14d
    jmp .single
.done:
    call clock_ns
    sub rax,[first_time]
    mov [decode_ns],rax
    mov edi,[dump_fd]
    cmp edi,-1
    je .closed
    mov eax,SYS_close
    syscall
    test rax,rax
    js .close_error
.closed:
    pop r14
    pop r13
    pop r12
    ret
.close_error:
    fail err_dump

print_number:
    mulsd xmm0,[million]
    cvtsd2si rax,xmm0
    lea rdi,[number_buf]
    call l3_fixed
    mov byte [rdi],0
    lea rdi,[number_buf]
    jmp kfd_print_str

print_rate:
    xorpd xmm0,xmm0
    test eax,eax
    jle print_number
    test rdx,rdx
    jle print_number
    cvtsi2sd xmm0,eax
    cvtsi2sd xmm1,rdx
    mulsd xmm0,[billion]
    divsd xmm0,xmm1
    jmp print_number

print_stats:
    push rbx
    say stats_tp
    mov eax,[tp]
    call l3_print_uint
    say stats_prompt
    mov eax,[prompt_count]
    call l3_print_uint
    say stats_gen
    mov eax,[gen_count]
    call l3_print_uint
    say stats_load
    cvtsi2sd xmm0,qword [load_ns]
    divsd xmm0,[billion]
    call print_number
    say stats_ttft
    mov rbx,[first_time]
    sub rbx,[prompt_start]
    cvtsi2sd xmm0,rbx
    divsd xmm0,[million]
    call print_number
    say stats_prefill
    mov eax,[prompt_count]
    mov rdx,rbx
    call print_rate
    say stats_decode
    mov eax,[gen_count]
    dec eax
    mov rdx,[decode_ns]
    call print_rate
    say newline
    pop rbx
    ret
