; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/minimax_m31/safetensors_minimax.asm
; Zero-libc x86-64 NASM Multi-Shard HuggingFace Safetensors Loader
; Target: MiniMax M3.1 Flash (amd/MiniMax-M3.1-Flash-Quark-MXFP4) on 4x or 8x gfx1250
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "minimax_consts.inc"

extern kfd_mgpu_alloc_vram

%define SYS_fstat               5
%define MAP_PRIVATE             0x02
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define ST_MAX_GPUS             8
%define ST_MAX_NAME_LEN         256
%define ST_MAX_PATH_LEN         512

; Tensor classification IDs
%define TK_SKIP                 0
%define TK_EMBED_TOKENS         1
%define TK_FINAL_NORM           2
%define TK_LM_HEAD              3

%define TK_INPUT_NORM           10
%define TK_POST_ATTN_NORM       11
%define TK_Q_NORM               12
%define TK_K_NORM               13

%define TK_Q_PROJ_W             20
%define TK_Q_PROJ_S             21
%define TK_K_PROJ_W             22
%define TK_K_PROJ_S             23
%define TK_V_PROJ_W             24
%define TK_V_PROJ_S             25
%define TK_O_PROJ_W             26
%define TK_O_PROJ_S             27

%define TK_MLP_GATE_W           30
%define TK_MLP_GATE_S           31
%define TK_MLP_UP_W             32
%define TK_MLP_UP_S             33
%define TK_MLP_DOWN_W           34
%define TK_MLP_DOWN_S           35

%define TK_ROUTER_W             40
%define TK_ROUTER_BIAS          41

%define TK_EXP_W1_W             50
%define TK_EXP_W1_S             51
%define TK_EXP_W3_W             52
%define TK_EXP_W3_S             53
%define TK_EXP_W2_W             54
%define TK_EXP_W2_S             55

struc StShard
    .base:          resq 1      ; +0x00
    .file_size:     resq 1      ; +0x08
    .header_ptr:    resq 1      ; +0x10
    .header_len:    resq 1      ; +0x18
    .data_base:     resq 1      ; +0x20
    .n_tensors:     resq 1      ; +0x28
    ._pad:          resq 2      ; +0x30..+0x3F
endstruc

struc StEntry
    .off_start:     resq 1      ; +0x00
    .off_end:       resq 1      ; +0x08
    .shape0:        resq 1      ; +0x10
    .shape1:        resq 1      ; +0x18
    .shape2:        resq 1      ; +0x20
    .ndim:          resd 1      ; +0x28
    .kind:          resd 1      ; +0x2C
    .layer_idx:     resd 1      ; +0x30
    .expert_idx:    resd 1      ; +0x34
    ._pad:          resq 1      ; +0x38
endstruc

section .rodata
%ifdef MM_GROUPED_MOE
%include "moe_layout.inc"
global st_expert_layout
st_expert_layout:
    dd MM_EXPERT_LAYOUT
%endif
k_metadata:         db '__metadata__',0
k_shape:            db 'shape',0
k_data_offsets:     db 'data_offsets',0

s_embed:            db 'language_model.model.embed_tokens.weight',0
s_norm:             db 'language_model.model.norm.weight',0
s_lm_head:          db 'language_model.lm_head.weight',0

p_layers:           db 'language_model.model.layers.',0
p_experts:          db '.block_sparse_moe.experts.',0

s_in_ln:            db '.input_layernorm.weight',0
s_pa_ln:            db '.post_attention_layernorm.weight',0
s_q_norm:           db '.self_attn.q_norm.weight',0
s_k_norm:           db '.self_attn.k_norm.weight',0

s_q_w:              db '.self_attn.q_proj.weight',0
s_q_s:              db '.self_attn.q_proj.weight_scale',0
s_k_w:              db '.self_attn.k_proj.weight',0
s_k_s:              db '.self_attn.k_proj.weight_scale',0
s_v_w:              db '.self_attn.v_proj.weight',0
s_v_s:              db '.self_attn.v_proj.weight_scale',0
s_o_w:              db '.self_attn.o_proj.weight',0
s_o_s:              db '.self_attn.o_proj.weight_scale',0

s_mlp_gw:           db '.mlp.gate_proj.weight',0
s_mlp_gs:           db '.mlp.gate_proj.weight_scale',0
s_mlp_uw:           db '.mlp.up_proj.weight',0
s_mlp_us:           db '.mlp.up_proj.weight_scale',0
s_mlp_dw:           db '.mlp.down_proj.weight',0
s_mlp_ds:           db '.mlp.down_proj.weight_scale',0

s_sh_gw:            db '.block_sparse_moe.shared_experts.gate_proj.weight',0
s_sh_gs:            db '.block_sparse_moe.shared_experts.gate_proj.weight_scale',0
s_sh_uw:            db '.block_sparse_moe.shared_experts.up_proj.weight',0
s_sh_us:            db '.block_sparse_moe.shared_experts.up_proj.weight_scale',0
s_sh_dw:            db '.block_sparse_moe.shared_experts.down_proj.weight',0
s_sh_ds:            db '.block_sparse_moe.shared_experts.down_proj.weight_scale',0

s_router_w:         db '.block_sparse_moe.gate.weight',0
s_router_b:         db '.block_sparse_moe.e_score_correction_bias',0

s_w1_w:             db '.w1.weight',0
s_w1_s:             db '.w1.weight_scale',0
s_w3_w:             db '.w3.weight',0
s_w3_s:             db '.w3.weight_scale',0
s_w2_w:             db '.w2.weight',0
s_w2_s:             db '.w2.weight_scale',0

s_shard_pre:        db '/model-',0
s_shard_mid:        db '-of-',0
s_shard_suf:        db '.safetensors',0

s_stat_hdr:         db '[minimax-st] Loaded tensors=',0
s_stat_skip:        db ' skipped=',0
s_stat_mb:          db ' total_vram_MiB=',0
s_nl:               db 10,0

section .bss
alignb 64
global g_layers
g_layers:           resb (ST_MAX_GPUS * MM_N_LAYER * MiniMaxLayer_size)
alignb 8
global g_embed_tokens_vram
g_embed_tokens_vram: resq ST_MAX_GPUS
global g_final_norm
g_final_norm:       resq ST_MAX_GPUS
global g_lm_head
g_lm_head:          resq ST_MAX_GPUS
global g_st_dry_run
g_st_dry_run:       resd 1
alignb 8
global g_st_stats_loaded
g_st_stats_loaded:  resq 1
global g_st_stats_skipped
g_st_stats_skipped: resq 1
global g_st_vram_bytes
g_st_vram_bytes:    resq 1

g_cur_name:         resb ST_MAX_NAME_LEN
g_cur_key:          resb 64
g_cur_entry:        resb StEntry_size
g_shard_path:       resb ST_MAX_PATH_LEN
g_shard_obj:        resb StShard_size
g_stat_buf:         resb STAT_BUF_SIZE
g_num_buf:          resb 32

section .text
global st_open_shard
global st_close_shard
global st_parse_and_load_shard
global st_load_model_dir
global st_get_layer
global st_print_stats

; --- String helpers ---
; st_eq(rdi=a, rsi=b) -> eax (1 if equal, 0 else)
st_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret

; st_starts_with(rdi=str, rsi=prefix) -> rax (pointer past prefix, or 0)
st_starts_with:
.lp:
    mov al,[rsi]
    test al,al
    jz .match
    cmp al,[rdi]
    jne .no
    inc rdi
    inc rsi
    jmp .lp
.match:
    mov rax,rdi
    ret
.no:
    xor eax,eax
    ret

; st_parse_uint(rdi=str) -> rax=val, rdx=end_ptr (or rdx=rdi if no digits)
st_parse_uint:
    xor eax,eax
    mov rdx,rdi
.lp:
    movzx ecx,byte [rdx]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc rdx
    jmp .lp
.done:
    ret

; st_write_str(rdi=cstr)
st_write_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc rdx
    jmp .len
.go:
    pop rsi
    mov eax,SYS_write
    mov edi,1
    syscall
    ret

; st_write_u64(rdi=val)
st_write_u64:
    lea rsi,[g_num_buf + 31]
    mov byte [rsi],0
    mov rax,rdi
    mov rcx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp st_write_str

; st_get_layer(edi=gpu, esi=layer_idx) -> rax = &g_layers[gpu][layer_idx]
st_get_layer:
    mov eax,edi
    imul eax,eax,MM_N_LAYER
    add eax,esi
    imul rax,rax,MiniMaxLayer_size
    lea rcx,[g_layers]
    add rax,rcx
    ret

; st_print_stats()
st_print_stats:
    lea rdi,[s_stat_hdr]
    call st_write_str
    mov rdi,[g_st_stats_loaded]
    call st_write_u64
    lea rdi,[s_stat_skip]
    call st_write_str
    mov rdi,[g_st_stats_skipped]
    call st_write_u64
    lea rdi,[s_stat_mb]
    call st_write_str
    mov rdi,[g_st_vram_bytes]
    shr rdi,20
    call st_write_u64
    lea rdi,[s_nl]
    call st_write_str
    ret

; st_open_shard(rdi=path, rsi=out_shard_ptr) -> rax (0 ok, <0 err)
st_open_shard:
    push rbx
    push r12
    mov r12,rsi
    mov rsi,rdi
    mov edi,AT_FDCWD
    xor edx,edx
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov rbx,rax                 ; fd

    mov edi,ebx
    lea rsi,[g_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err_close
    mov rsi,[g_stat_buf + STAT_ST_SIZE_OFF]
    cmp rsi,16
    jb .err_close
    mov [r12 + StShard.file_size],rsi

    ; mmap(0, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor edi,edi
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,ebx
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4096
    ja .err_close
    mov [r12 + StShard.base],rax

    ; close fd
    push rax
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop rax

    mov rcx,[rax]               ; 8-byte header_len
    mov [r12 + StShard.header_len],rcx
    lea rdx,[rax + 8]
    mov [r12 + StShard.header_ptr],rdx
    add rdx,rcx
    mov [r12 + StShard.data_base],rdx
    mov qword [r12 + StShard.n_tensors],0
    xor eax,eax
    pop r12
    pop rbx
    ret
.err_close:
    push rax
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop rax
.err:
    pop r12
    pop rbx
    ret

; st_close_shard(rdi=shard_ptr) -> rax
st_close_shard:
    mov rsi,[rdi + StShard.file_size]
    mov rdi,[rdi + StShard.base]
    mov eax,SYS_munmap
    syscall
    ret

; --- JSON parser helpers (r12=cur, r13=end) ---
json_skip_ws:
.lp:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,10
    je .adv
    cmp al,13
    je .adv
    ret
.adv:
    inc r12
    jmp .lp
.done:
    ret

; json_read_str(rdi=dst, esi=max_len) -> eax (0 ok, -1 err)
json_read_str:
    call json_skip_ws
    cmp r12,r13
    jae .err
    cmp byte [r12],'"'
    jne .err
    inc r12
    xor ecx,ecx
    dec esi
.lp:
    cmp r12,r13
    jae .err
    mov al,[r12]
    inc r12
    cmp al,'"'
    je .ok
    cmp al,'\'
    jne .store
    cmp r12,r13
    jae .err
    mov al,[r12]
    inc r12
.store:
    cmp ecx,esi
    jae .lp
    mov [rdi + rcx],al
    inc ecx
    jmp .lp
.ok:
    mov byte [rdi + rcx],0
    xor eax,eax
    ret
.err:
    mov eax,-1
    ret

; json_read_u64() -> rax
json_read_u64:
    call json_skip_ws
    xor eax,eax
.lp:
    cmp r12,r13
    jae .done
    movzx ecx,byte [r12]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc r12
    jmp .lp
.done:
    ret

; json_skip_val(): skips string, object, array, or primitive
json_skip_val:
    call json_skip_ws
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,'"'
    je .skip_str
    cmp al,'{'
    je .skip_nest
    cmp al,'['
    je .skip_nest
.prim:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,','
    je .done
    cmp al,'}'
    je .done
    cmp al,']'
    je .done
    inc r12
    jmp .prim
.skip_str:
    inc r12
.ss_lp:
    cmp r12,r13
    jae .done
    mov al,[r12]
    inc r12
    cmp al,'\'
    jne .ss_q
    inc r12
    jmp .ss_lp
.ss_q:
    cmp al,'"'
    jne .ss_lp
    ret
.skip_nest:
    xor ecx,ecx
.sn_lp:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,'"'
    je .sn_str
    cmp al,'{'
    je .sn_inc
    cmp al,'['
    je .sn_inc
    cmp al,'}'
    je .sn_dec
    cmp al,']'
    je .sn_dec
    inc r12
    jmp .sn_lp
.sn_str:
    push rcx
    call .skip_str
    pop rcx
    jmp .sn_lp
.sn_inc:
    inc ecx
    inc r12
    jmp .sn_lp
.sn_dec:
    inc r12
    dec ecx
    jnz .sn_lp
.done:
    ret

; --- Classify g_cur_name -> populates g_cur_entry.{kind, layer_idx, expert_idx} ---
st_classify_name:
    push rbx
    push r12
    lea rbx,[g_cur_entry]
    mov dword [rbx + StEntry.kind],TK_SKIP
    mov dword [rbx + StEntry.layer_idx],-1
    mov dword [rbx + StEntry.expert_idx],-1

    lea rdi,[g_cur_name]
    lea rsi,[s_embed]
    call st_eq
    test eax,eax
    jz .chk_norm
    mov dword [rbx + StEntry.kind],TK_EMBED_TOKENS
    jmp .done
.chk_norm:
    lea rdi,[g_cur_name]
    lea rsi,[s_norm]
    call st_eq
    test eax,eax
    jz .chk_lmh
    mov dword [rbx + StEntry.kind],TK_FINAL_NORM
    jmp .done
.chk_lmh:
    lea rdi,[g_cur_name]
    lea rsi,[s_lm_head]
    call st_eq
    test eax,eax
    jz .chk_layer
    mov dword [rbx + StEntry.kind],TK_LM_HEAD
    jmp .done

.chk_layer:
    lea rdi,[g_cur_name]
    lea rsi,[p_layers]
    call st_starts_with
    test rax,rax
    jz .done
    mov rdi,rax
    call st_parse_uint
    cmp rdx,rdi
    je .done
    cmp rax,MM_N_LAYER
    jae .done
    mov [rbx + StEntry.layer_idx],eax
    mov r12,rdx                 ; r12 = suffix starting with '.'

    ; Check expert prefix first (43,776 of 45,856 tensors!)
    mov rdi,r12
    lea rsi,[p_experts]
    call st_starts_with
    test rax,rax
    jz .not_exp
    mov rdi,rax
    call st_parse_uint
    cmp rdx,rdi
    je .done
    cmp rax,MM_N_EXPERT
    jae .done
    mov [rbx + StEntry.expert_idx],eax
    mov r12,rdx                 ; ".w1.weight", etc.

    %macro CHK_SFX 2
    mov rdi,r12
    lea rsi,[%1]
    call st_eq
    test eax,eax
    jz %%next
    mov dword [rbx + StEntry.kind],%2
    jmp .done
%%next:
    %endmacro

    CHK_SFX s_w1_w, TK_EXP_W1_W
    CHK_SFX s_w1_s, TK_EXP_W1_S
    CHK_SFX s_w3_w, TK_EXP_W3_W
    CHK_SFX s_w3_s, TK_EXP_W3_S
    CHK_SFX s_w2_w, TK_EXP_W2_W
    CHK_SFX s_w2_s, TK_EXP_W2_S
    jmp .done

.not_exp:
    CHK_SFX s_in_ln,    TK_INPUT_NORM
    CHK_SFX s_pa_ln,    TK_POST_ATTN_NORM
    CHK_SFX s_q_norm,   TK_Q_NORM
    CHK_SFX s_k_norm,   TK_K_NORM
    CHK_SFX s_q_w,      TK_Q_PROJ_W
    CHK_SFX s_q_s,      TK_Q_PROJ_S
    CHK_SFX s_k_w,      TK_K_PROJ_W
    CHK_SFX s_k_s,      TK_K_PROJ_S
    CHK_SFX s_v_w,      TK_V_PROJ_W
    CHK_SFX s_v_s,      TK_V_PROJ_S
    CHK_SFX s_o_w,      TK_O_PROJ_W
    CHK_SFX s_o_s,      TK_O_PROJ_S
    CHK_SFX s_mlp_gw,   TK_MLP_GATE_W
    CHK_SFX s_mlp_gs,   TK_MLP_GATE_S
    CHK_SFX s_mlp_uw,   TK_MLP_UP_W
    CHK_SFX s_mlp_us,   TK_MLP_UP_S
    CHK_SFX s_mlp_dw,   TK_MLP_DOWN_W
    CHK_SFX s_mlp_ds,   TK_MLP_DOWN_S
    CHK_SFX s_sh_gw,    TK_MLP_GATE_W
    CHK_SFX s_sh_gs,    TK_MLP_GATE_S
    CHK_SFX s_sh_uw,    TK_MLP_UP_W
    CHK_SFX s_sh_us,    TK_MLP_UP_S
    CHK_SFX s_sh_dw,    TK_MLP_DOWN_W
    CHK_SFX s_sh_ds,    TK_MLP_DOWN_S
    CHK_SFX s_router_w, TK_ROUTER_W
    CHK_SFX s_router_b, TK_ROUTER_BIAS
.done:
    pop r12
    pop rbx
    ret

; --- VRAM Upload Helpers ---

; st_upload_replicated(rdi=src, rsi=len, edx=n_gpus, rcx=out_arr, r8d=layer, r9d=off)
st_upload_replicated:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov r15,rcx
    mov ebx,r8d
    mov ebp,r9d
    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err
    push rcx
    push rax
    mov rdi,rax
    mov rsi,r12
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct
.dry:
    mov eax,1
.acct:
    add [g_st_vram_bytes],r13
    test ebx,ebx
    js .glob
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call st_get_layer
    pop rdx
    pop rcx
    mov [rax + rbp],rdx
    jmp .nxt
.glob:
    mov [r15 + rcx*8],rax
.nxt:
    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_tp_row_split(rdi=src, rsi=total_len, edx=n_gpus, rcx=out_arr, r8d=layer, r9d=off)
st_upload_tp_row_split:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r14d,edx
    mov r15,rcx
    mov ebx,r8d
    mov ebp,r9d
    mov rax,rsi
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r13,rax                 ; chunk = total_len / n_gpus
    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err
    push rcx
    push rax
    mov rdi,rax
    mov rax,rcx
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct
.dry:
    mov eax,1
.acct:
    add [g_st_vram_bytes],r13
    test ebx,ebx
    js .glob
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call st_get_layer
    pop rdx
    pop rcx
    mov [rax + rbp],rdx
    jmp .nxt
.glob:
    mov [r15 + rcx*8],rax
.nxt:
    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_tp_kv_pair(rdi=src, rsi=total_len, edx=n_gpus, r8d=layer, r9d=off)
; Splits dim-0 into 4 KV heads; GPU g gets kv_h = (g * 4) / n_gpus (for n_gpus=8: g >> 1)
st_upload_tp_kv_pair:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r14d,edx
    mov ebx,r8d
    mov ebp,r9d
    mov rax,rsi
    shr rax,2                   ; chunk = total_len / 4
    mov r13,rax
    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err
    push rcx
    push rax
    mov rdi,rax
    mov eax,ecx
%if MM_TP_SIZE == 8
    shr eax,1                   ; only DPX replicates each KV head
%endif
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct
.dry:
    mov eax,1
.acct:
    add [g_st_vram_bytes],r13
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call st_get_layer
    pop rdx
    pop rcx
    mov [rax + rbp],rdx
    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_tp_col_split(rdi=src, rsi=total_len, edx=n_gpus, rcx=rows, r8d=layer, r9d=off)
; Splits dim-1 across n_gpus: row_bytes = total_len / rows, sub = row_bytes / n_gpus
st_upload_tp_col_split:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0]=rows, [rsp+8]=row_bytes, [rsp+16]=sub_bytes, [rsp+24]=layer|off
    mov r12,rdi                 ; src
    mov r14d,edx                ; n_gpus
    mov [rsp+0],rcx             ; rows
    mov [rsp+24],r8d            ; layer
    mov [rsp+28],r9d            ; off

    ; row_bytes = total_len / rows
    mov rax,rsi
    xor edx,edx
    div rcx
    mov [rsp+8],rax
    ; sub_bytes = row_bytes / n_gpus
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov [rsp+16],rax
    ; per_gpu_bytes = rows * sub_bytes
    imul rax,[rsp+0]
    mov r13,rax

    xor ebx,ebx                 ; g = 0
.glp:
    cmp ebx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry
    mov edi,ebx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r15,rax                 ; dst VA

    ; Copy rows: for r = 0..rows-1: memcpy(dst + r*sub, src + r*row_bytes + g*sub, sub)
    mov rdi,r15
    mov rbp,[rsp+16]            ; sub_bytes
    mov rax,rbx
    imul rax,rbp
    lea rsi,[r12 + rax]         ; src + g*sub
    mov rdx,[rsp+0]             ; rows
    mov r8,[rsp+8]              ; row_bytes
    sub r8,rbp                  ; src advance after rep movsb
.rlp:
    mov rcx,rbp
    rep movsb
    add rsi,r8
    dec rdx
    jnz .rlp
    jmp .acct
.dry:
    mov r15d,1
.acct:
    add [g_st_vram_bytes],r13
    mov edi,ebx
    mov esi,[rsp+24]
    call st_get_layer
    mov ecx,[rsp+28]
    mov [rax + rcx],r15
    inc ebx
    jmp .glp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifdef MM_CHUNK_PREFILL
%include "moe_pack.inc"
%elifdef MM_GROUPED_MOE
%include "moe_pack.inc"
%endif

%ifdef MM_CHUNK_PREFILL

; Target MXFP8 weights and E8M0 scales share the same 16-column panel
; order for scalar, verify and chunk dispatches. Pack the shard directly
; into its final allocation.
; rdi=src, rsi=bytes, edx=ranks, r8d=layer, r9d=field, ecx=N, r10d=K.
st_upload_dense:
    cmp edx,MM_TP_SIZE
    jne .bad
    test r9d,8                  ; scale pointer follows weight pointer
    jz .shape
    shr r10d,5
.shape:
    cmp dword [g_cur_entry + StEntry.ndim],2
    jne .bad
    cmp [g_cur_entry + StEntry.shape0],rcx
    jne .bad
    cmp [g_cur_entry + StEntry.shape1],r10
    jne .bad
    mov rax,rcx
    imul rax,r10
    cmp rax,rsi
    jne .bad

    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov r12,rdi
    mov r14d,r8d
    mov r15d,r9d
    mov [rsp+8],r10d            ; full source row pitch
    and r9d,~8
    xor ebp,ebp                 ; replicated index K has zero rank stride
%ifdef MM_SPX_TP4
    cmp r9d,MiniMaxLayer.ik_w
    je .shard
%endif
    cmp r9d,MiniMaxLayer.o_proj_w
    je .columns
    cmp r9d,MiniMaxLayer.mlp_down_w
    je .columns
    shr ecx,2                   ; TP4 splits output columns (weight rows)
    mov rbp,rsi
    shr rbp,2
    jmp .shard
.columns:
    shr r10d,2                  ; TP4 splits input channels (weight columns)
    mov ebp,r10d
.shard:
    mov [rsp],ecx
    mov [rsp+4],r10d
    mov r13d,r10d
    imul r13,rcx
    xor ebx,ebx
.rank:
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    add rax,r15
    cmp dword [g_st_dry_run],0
    je .upload
    mov qword [rax],1
    jmp .next
.upload:
    mov rdi,rbx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    push rax
    call kfd_mgpu_alloc_vram
    pop rdx
    test rax,rax
    jz .err
    mov [rdx],rax
    mov rdi,rax
    mov rsi,r12
    mov edx,[rsp+4]
    mov ecx,[rsp]
    mov r8d,[rsp+8]
    test r15d,8
    jnz .scales
    call pack_dense_weights_strided
    jmp .next
.scales:
    call pack_expert_scales_strided
.next:
    add [g_st_vram_bytes],r13
    add r12,rbp
    inc ebx
    cmp ebx,MM_TP_SIZE
    jb .rank
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.bad:
    mov rax,-1
    ret
%endif

; st_upload_ep_expert(rdi=src, rsi=exp_bytes, edx=n_gpus, ecx=exp_idx, r8d=layer, r9d=off)
st_upload_ep_expert:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; src
    mov r13,rsi                 ; exp_bytes
    mov r14d,r8d                ; layer
    mov r15d,r9d                ; field_off

%ifdef MM_GROUPED_MOE
    ; Check the source shape and size before allocating or reading a panel.
    cmp ecx,MM_N_EXPERT
    jae .err
    mov eax,MM_MOE_INTER
    mov r8d,MM_HIDDEN/2
    cmp r15d,MiniMaxLayer.exp_w2_w
    jb .check_shape
    mov eax,MM_HIDDEN
    mov r8d,MM_MOE_INTER/2
.check_shape:
    test r15d,8                     ; each weight pointer is followed by its scale pointer
    jz .check_bytes
    shr r8d,4
.check_bytes:
    cmp dword [g_cur_entry + StEntry.ndim],2
    jne .err
    cmp [g_cur_entry + StEntry.shape0],rax
    jne .err
    cmp [g_cur_entry + StEntry.shape1],r8
    jne .err
    imul rax,r8
    cmp rax,r13
    jne .err
%endif

%ifdef MM_TP_EXPERTS
    ; Keep the global expert ID. Each GPU owns one quarter of the
    ; intermediate channels of every expert, including its scale groups.
    cmp edx,4
    jne .err
    mov ebx,ecx
    shr r13,2
    xor ebp,ebp
.rank:
    mov edi,ebp
    mov esi,r14d
    call st_get_layer
    mov r8,rax
    mov rax,[r8+r15]
    test rax,rax
    jnz .shard
    imul rsi,r13,MM_N_EXPERT
    cmp dword [g_st_dry_run],0
    mov eax,1
    jne .account
    push r8
    push rsi
    mov edi,ebp
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    sub rsp,8
    call kfd_mgpu_alloc_vram
    add rsp,8
    pop rsi
    pop r8
    test rax,rax
    jz .err
.account:
    mov [r8+r15],rax
    add [g_st_vram_bytes],rsi
.shard:
    cmp dword [g_st_dry_run],0
    jne .next_rank
    mov rdi,rbx
    imul rdi,r13
    add rdi,rax
    mov ecx,[g_cur_entry+StEntry.shape0]
    mov edx,[g_cur_entry+StEntry.shape1]
    mov r8d,edx
    mov esi,ebp
    cmp r15d,MiniMaxLayer.exp_w2_w
    jae .columns
    ; Gate and up are split along N, selecting complete source rows.
    imul rsi,r13
    shr ecx,2
    jmp .pack
.columns:
    ; Down is split along K, packing a subrange of every source row.
    shr edx,2
    imul rsi,rdx
.pack:
    add rsi,r12
    test r15d,8
    jnz .pack_scales
    call pack_expert_weights_strided
    jmp .next_rank
.pack_scales:
    call pack_expert_scales_strided
.next_rank:
    inc ebp
    cmp ebp,4
    jb .rank
%else
    ; epg = MM_N_EXPERT / n_gpus (16 for 8 GPUs)
    mov eax,MM_N_EXPERT
    xor r8d,r8d
    mov r9d,edx
    xor edx,edx
    div r9d
    mov ebx,eax                 ; ebx = epg (16)

    ; gpu = exp_idx / epg, local = exp_idx % epg
    mov eax,ecx
    xor edx,edx
    div ebx
    mov ebp,eax                 ; ebp = gpu
    mov r11d,edx                ; r11d = local slot

    push r11
    mov edi,ebp
    mov esi,r14d
    call st_get_layer
    pop r11
    mov r8,rax                  ; MiniMaxLayer*
    mov rax,[r8 + r15]
    test rax,rax
    jnz .have_buf

    ; Lazy-allocate epg * exp_bytes on gpu
    mov rsi,rbx
    imul rsi,r13
    cmp dword [g_st_dry_run],0
    jne .dry
    push r8
    push r11
    push rsi
    mov edi,ebp
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rsi
    pop r11
    pop r8
    test rax,rax
    jz .err
    jmp .acct
.dry:
    mov eax,1
.acct:
    mov [r8 + r15],rax
    add [g_st_vram_bytes],rsi

.have_buf:
    cmp dword [g_st_dry_run],0
    jne .ok
    mov rdx,r11
    imul rdx,r13
    lea rdi,[rax + rdx]
    mov rsi,r12
%ifdef MM_GROUPED_MOE
    mov ecx,[g_cur_entry + StEntry.shape0]
    mov edx,[g_cur_entry + StEntry.shape1]
    test r15d,8
    jnz .scales
    call pack_expert_weights
    jmp .ok
.scales:
    call pack_expert_scales
%else
    mov rcx,r13
    rep movsb
%endif
%endif
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; --- st_parse_and_load_shard(rdi=shard_ptr, esi=n_gpus) -> rax (loaded count or <0) ---
st_parse_and_load_shard:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14,rdi                 ; shard
    mov r15d,esi                ; n_gpus
    mov r12,[r14 + StShard.header_ptr]
    mov r13,r12
    add r13,[r14 + StShard.header_len]
    xor ebp,ebp                 ; loaded in this shard

    call json_skip_ws
    cmp r12,r13
    jae .done_ok
    cmp byte [r12],'{'
    jne .err
    inc r12

.entry_lp:
    call json_skip_ws
    cmp r12,r13
    jae .done_ok
    cmp byte [r12],'}'
    je .done_ok
    cmp byte [r12],','
    jne .read_name
    inc r12
    call json_skip_ws
    cmp byte [r12],'}'
    je .done_ok

.read_name:
    lea rdi,[g_cur_name]
    mov esi,ST_MAX_NAME_LEN
    call json_read_str
    test eax,eax
    jnz .err
    call json_skip_ws
    cmp byte [r12],':'
    jne .err
    inc r12

    ; Skip __metadata__
    lea rdi,[g_cur_name]
    lea rsi,[k_metadata]
    call st_eq
    test eax,eax
    jz .parse_obj
    call json_skip_val
    jmp .entry_lp

.parse_obj:
    call st_classify_name
    cmp dword [g_cur_entry + StEntry.kind],TK_SKIP
    jne .parse_fields
    call json_skip_val
    inc qword [g_st_stats_skipped]
    jmp .entry_lp

.parse_fields:
    call json_skip_ws
    cmp byte [r12],'{'
    jne .err
    inc r12
    mov qword [g_cur_entry + StEntry.shape0],0
    mov qword [g_cur_entry + StEntry.shape1],0
    mov qword [g_cur_entry + StEntry.off_start],0
    mov qword [g_cur_entry + StEntry.off_end],0

.fld_lp:
    call json_skip_ws
    cmp byte [r12],'}'
    je .fld_done
    cmp byte [r12],','
    jne .fld_key
    inc r12
.fld_key:
    lea rdi,[g_cur_key]
    mov esi,64
    call json_read_str
    test eax,eax
    jnz .err
    call json_skip_ws
    cmp byte [r12],':'
    jne .err
    inc r12

    lea rdi,[g_cur_key]
    lea rsi,[k_data_offsets]
    call st_eq
    test eax,eax
    jnz .read_offs

    lea rdi,[g_cur_key]
    lea rsi,[k_shape]
    call st_eq
    test eax,eax
    jnz .read_shape

    call json_skip_val
    jmp .fld_lp

.read_offs:
    call json_skip_ws
    inc r12                     ; '['
    call json_read_u64
    mov [g_cur_entry + StEntry.off_start],rax
    call json_skip_ws
    inc r12                     ; ','
    call json_read_u64
    mov [g_cur_entry + StEntry.off_end],rax
    call json_skip_ws
    inc r12                     ; ']'
    jmp .fld_lp

.read_shape:
    call json_skip_ws
    inc r12                     ; '['
    xor ebx,ebx
.sh_lp:
    call json_skip_ws
    cmp byte [r12],']'
    je .sh_done
    cmp byte [r12],','
    jne .sh_num
    inc r12
.sh_num:
    call json_read_u64
    cmp ebx,0
    jne .sh1
    mov [g_cur_entry + StEntry.shape0],rax
    jmp .sh_nxt
.sh1:
    cmp ebx,1
    jne .sh_nxt
    mov [g_cur_entry + StEntry.shape1],rax
.sh_nxt:
    inc ebx
    jmp .sh_lp
.sh_done:
    inc r12                     ; ']'
    mov [g_cur_entry + StEntry.ndim],ebx
    jmp .fld_lp

.fld_done:
    inc r12                     ; '}'

    ; Compute src & byte_len
    mov rdi,[r14 + StShard.data_base]
    mov rax,[g_cur_entry + StEntry.off_start]
    add rdi,rax                 ; src
    mov rsi,[g_cur_entry + StEntry.off_end]
    sub rsi,rax                 ; byte_len
    mov edx,r15d                ; n_gpus
    mov r8d,[g_cur_entry + StEntry.layer_idx]
    mov eax,[g_cur_entry + StEntry.kind]

    ; Mark is_moe for layers >= 3
    cmp r8d,MM_N_DENSE_LAYERS
    jl .dispatch_kind
    push rax
    push rdi
    push rsi
    push rdx
    push r8
    xor ecx,ecx
.mark_moe:
    cmp ecx,r15d
    jge .mark_done
    push rcx
    mov edi,ecx
    mov esi,r8d
    call st_get_layer
    mov dword [rax + MiniMaxLayer.is_moe],1
    pop rcx
    inc ecx
    jmp .mark_moe
.mark_done:
    pop r8
    pop rdx
    pop rsi
    pop rdi
    pop rax

.dispatch_kind:
    cmp eax,TK_EMBED_TOKENS
    je .do_embed
    cmp eax,TK_FINAL_NORM
    je .do_fnorm
    cmp eax,TK_LM_HEAD
    je .do_lmh

    cmp eax,TK_INPUT_NORM
    je .do_in_ln
    cmp eax,TK_POST_ATTN_NORM
    je .do_pa_ln
    cmp eax,TK_Q_NORM
    je .do_q_norm
    cmp eax,TK_K_NORM
    je .do_k_norm
    cmp eax,TK_ROUTER_W
    je .do_rw
    cmp eax,TK_ROUTER_BIAS
    je .do_rb

    cmp eax,TK_Q_PROJ_W
    je .do_qw
    cmp eax,TK_Q_PROJ_S
    je .do_qs
    cmp eax,TK_K_PROJ_W
    je .do_kw
    cmp eax,TK_K_PROJ_S
    je .do_ks
    cmp eax,TK_V_PROJ_W
    je .do_vw
    cmp eax,TK_V_PROJ_S
    je .do_vs
    cmp eax,TK_O_PROJ_W
    je .do_ow
    cmp eax,TK_O_PROJ_S
    je .do_os

    cmp eax,TK_MLP_GATE_W
    je .do_mgw
    cmp eax,TK_MLP_GATE_S
    je .do_mgs
    cmp eax,TK_MLP_UP_W
    je .do_muw
    cmp eax,TK_MLP_UP_S
    je .do_mus
    cmp eax,TK_MLP_DOWN_W
    je .do_mdw
    cmp eax,TK_MLP_DOWN_S
    je .do_mds

    cmp eax,TK_EXP_W1_W
    je .do_e1w
    cmp eax,TK_EXP_W1_S
    je .do_e1s
    cmp eax,TK_EXP_W3_W
    je .do_e3w
    cmp eax,TK_EXP_W3_S
    je .do_e3s
    cmp eax,TK_EXP_W2_W
    je .do_e2w
    cmp eax,TK_EXP_W2_S
    je .do_e2s
    jmp .entry_lp

.do_embed:
    lea rcx,[g_embed_tokens_vram]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_replicated
    jmp .after_up
.do_fnorm:
    lea rcx,[g_final_norm]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_replicated
    jmp .after_up
.do_lmh:
    lea rcx,[g_lm_head]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_tp_row_split
    jmp .after_up

; Intercept only target split-K projections. Other builds and global tensors
; use the original upload routines.
%macro TARGET_MX 1
%ifdef MM_CHUNK_PREFILL
    %assign %%field (MiniMaxLayer.%1 & ~8)
%ifdef MM_SPX_TP4
    %if (%%field >= MiniMaxLayer.q_proj_w && %%field <= MiniMaxLayer.mlp_down_w) || %%field == MiniMaxLayer.iq_w || %%field == MiniMaxLayer.ik_w
        %define %%IS_TARGET_MX 1
    %endif
%else
    %if (%%field >= MiniMaxLayer.q_proj_w && %%field <= MiniMaxLayer.mlp_down_w)
        %define %%IS_TARGET_MX 1
    %endif
%endif
    %ifdef %%IS_TARGET_MX
        %undef %%IS_TARGET_MX
        cmp r8d,MM_N_LAYER
        jae %%normal
        mov r10d,MM_HIDDEN
        %if %%field == MiniMaxLayer.q_proj_w
            mov ecx,MM_N_HEAD * MM_HEAD_DIM
        %elif %%field == MiniMaxLayer.k_proj_w || %%field == MiniMaxLayer.v_proj_w
            mov ecx,MM_HEAD_DIM * MM_TP_SIZE
%ifdef MM_SPX_TP4
        %elif %%field == MiniMaxLayer.iq_w
            mov ecx,MM_HEAD_DIM * MM_TP_SIZE
        %elif %%field == MiniMaxLayer.ik_w
            mov ecx,MM_HEAD_DIM
%endif
        %elif %%field == MiniMaxLayer.o_proj_w
            mov ecx,MM_HIDDEN
            mov r10d,MM_N_HEAD * MM_HEAD_DIM
        %elif %%field == MiniMaxLayer.mlp_gate_w || %%field == MiniMaxLayer.mlp_up_w || %%field == MiniMaxLayer.mlp_down_w
            mov ecx,MM_DENSE_INTER
            cmp r8d,MM_N_DENSE_LAYERS
            jb %%width
            mov ecx,MM_SHARED_INTER
%%width:
            %if %%field == MiniMaxLayer.mlp_down_w
                xchg ecx,r10d
            %endif
        %endif
        call st_upload_dense
        jmp .after_up
%%normal:
    %endif
%endif
%endmacro

%macro UP_REP 2
%1:
    xor ecx,ecx
    mov r9d,MiniMaxLayer.%2
    TARGET_MX %2
    call st_upload_replicated
    jmp .after_up
%endmacro
%macro UP_ROW 2
%1:
    xor ecx,ecx
    mov r9d,MiniMaxLayer.%2
    TARGET_MX %2
    call st_upload_tp_row_split
    jmp .after_up
%endmacro
%macro UP_KV 2
%1:
    mov r9d,MiniMaxLayer.%2
    TARGET_MX %2
    call st_upload_tp_kv_pair
    jmp .after_up
%endmacro
%macro UP_COL 2
%1:
    mov rcx,[g_cur_entry + StEntry.shape0]
    mov r9d,MiniMaxLayer.%2
    TARGET_MX %2
    call st_upload_tp_col_split
    jmp .after_up
%endmacro
%macro UP_EXP 2
%1:
    mov ecx,[g_cur_entry + StEntry.expert_idx]
    mov r9d,MiniMaxLayer.%2
    call st_upload_ep_expert
    jmp .after_up
%endmacro

UP_REP .do_in_ln,  input_layernorm
UP_REP .do_pa_ln,  post_attn_layernorm
UP_REP .do_q_norm, q_norm
UP_REP .do_k_norm, k_norm
UP_REP .do_rw,     router_w
UP_REP .do_rb,     router_bias

UP_ROW .do_qw,     q_proj_w
UP_ROW .do_qs,     q_proj_s
UP_KV  .do_kw,     k_proj_w
UP_KV  .do_ks,     k_proj_s
UP_KV  .do_vw,     v_proj_w
UP_KV  .do_vs,     v_proj_s
UP_COL .do_ow,     o_proj_w
UP_COL .do_os,     o_proj_s

UP_ROW .do_mgw,    mlp_gate_w
UP_ROW .do_mgs,    mlp_gate_s
UP_ROW .do_muw,    mlp_up_w
UP_ROW .do_mus,    mlp_up_s
UP_COL .do_mdw,    mlp_down_w
UP_COL .do_mds,    mlp_down_s

UP_EXP .do_e1w,    exp_w1_w
UP_EXP .do_e1s,    exp_w1_s
UP_EXP .do_e3w,    exp_w3_w
UP_EXP .do_e3s,    exp_w3_s
UP_EXP .do_e2w,    exp_w2_w
UP_EXP .do_e2s,    exp_w2_s

.after_up:
    test rax,rax
    js .err
    inc ebp
    inc qword [g_st_stats_loaded]
    jmp .entry_lp

.done_ok:
    mov eax,ebp
    jmp .ret
.err:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Helper: write 5-digit zero-padded decimal into rdi, advance rdi by 5
fmt_5digits:
    mov eax,esi
    mov ecx,10000
    xor edx,edx
    div ecx
    add al,'0'
    mov [rdi],al
    mov eax,edx
    mov ecx,1000
    xor edx,edx
    div ecx
    add al,'0'
    mov [rdi+1],al
    mov eax,edx
    mov ecx,100
    xor edx,edx
    div ecx
    add al,'0'
    mov [rdi+2],al
    mov eax,edx
    mov ecx,10
    xor edx,edx
    div ecx
    add al,'0'
    mov [rdi+3],al
    add dl,'0'
    mov [rdi+4],dl
    add rdi,5
    ret

; st_append_cstr(rdi=dst, rsi=src) -> rdi=new_dst
st_append_cstr:
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov byte [rdi],0
    ret

; st_load_model_dir(rdi=dir_path, esi=n_gpus, edx=n_shards) -> rax (total loaded or <0)
st_load_model_dir:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    cmp esi,MM_TP_SIZE
    jne .err
    mov r12,rdi                 ; dir_path
    mov r13d,esi                ; n_gpus
    mov r14d,edx                ; n_shards
    mov ebx,1                   ; shard = 1..n_shards
    xor ebp,ebp                 ; total

.sh_lp:
    cmp ebx,r14d
    jg .ok
    lea rdi,[g_shard_path]
    mov rsi,r12
    call st_append_cstr
    lea rsi,[s_shard_pre]
    call st_append_cstr
    mov esi,ebx
    call fmt_5digits
    lea rsi,[s_shard_mid]
    call st_append_cstr
    mov esi,r14d
    call fmt_5digits
    lea rsi,[s_shard_suf]
    call st_append_cstr

    lea rdi,[g_shard_path]
    lea rsi,[g_shard_obj]
    call st_open_shard
    test rax,rax
    js .err

    lea rdi,[g_shard_obj]
    mov esi,r13d
    call st_parse_and_load_shard
    push rax
    lea rdi,[g_shard_obj]
    call st_close_shard
    pop rax
    test rax,rax
    js .err
    add ebp,eax
    inc ebx
    jmp .sh_lp

.ok:
    mov eax,ebp
    jmp .ret
.err:
    mov rax,-1
.ret:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
