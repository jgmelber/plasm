; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/gguf_tp.asm
; Zero-Libc GGUF v3 loader for the tensor-parallel Muse Glimmer engine.
;
; tp_load_model(rdi = gguf_path): mmap the GGUF, resolve all tensors and, for
; each rank, upload its weight shards (see muse_tp.inc) plus the replicated
; token_embd, norms and an F16 KV cache for its KV head into private VRAM.
; Uploads go through kfd_mgpu_upload (GTT staging), so a small BAR is fine.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"
%include "muse_tp.inc"

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_upload
extern kfd_print_str
extern kfd_print_hex64

%define MAX_TENSORS     1024
%ifndef MAP_ANONYMOUS
%define MAP_ANONYMOUS   0x20
%endif
%define STAGE_BYTES     (64 << 20)
%define ZERO_BYTES      (1 << 20)

struc GGTensor
    .name:      resq 1          ; ptr to {u64 len, bytes}
    .k:         resd 1
    .n:         resd 1
    .type:      resd 1
    ._pad:      resd 1
    .offset:    resq 1
endstruc

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
k_align:        db 'general.alignment',0
t_tok_embd:     db 'token_embd.weight',0
t_output:       db 'output.weight',0
t_output_norm:  db 'output_norm.weight',0
s_attn_q:       db '.attn_q.weight',0
s_attn_k:       db '.attn_k.weight',0
s_attn_v:       db '.attn_v.weight',0
s_attn_gate:    db '.attn_gate.weight',0
s_attn_o:       db '.attn_output.weight',0
s_ffn_gate:     db '.ffn_gate.weight',0
s_ffn_up:       db '.ffn_up.weight',0
s_ffn_down:     db '.ffn_down.weight',0
s_attn_norm:    db '.attn_norm.weight',0
s_post_attn:    db '.post_attention_norm.weight',0
s_attn_q_norm:  db '.attn_q_norm.weight',0
s_attn_k_norm:  db '.attn_k_norm.weight',0
s_ffn_norm:     db '.ffn_norm.weight',0
s_post_ffn:     db '.post_ffw_norm.weight',0
m_rank:         db 'MUSE-TP: uploading rank ',0
m_done:         db 'MUSE-TP: weights + KV cache ready',10,0
m_err_gguf:     db 'MUSE-TP FATAL: GGUF load error code=0x',0
m_nl:           db 10,0

section .bss
alignb 64
global tp_ranks
tp_ranks:       resb 8 * TPRank_size

file_base:      resq 1
file_end:       resq 1
data_base:      resq 1
tensor_count:   resq 1
tensors:        resb MAX_TENSORS * GGTensor_size
name_buf:       resb 128
stat_buf:       resb 144
stage_ptr:      resq 1          ; host gather buffer (anonymous mmap)
cur_rank:       resd 1
_pad_r:         resd 1
; resolved host pointers of the current layer's tensors
h_q:            resq 1
h_k:            resq 1
h_v:            resq 1
h_g:            resq 1
h_o:            resq 1
h_fg:           resq 1
h_fu:           resq 1
h_down:         resq 1
alignb 4096
zero_buf:       resb ZERO_BYTES

section .text
global tp_load_model
global tp_upload_ffn_shard

gg_fatal:
    push rdi
    lea rdi,[m_err_gguf]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; mmap_ro_file(rdi = path) -> rax = base, rdx = size
mmap_ro_file:
    push r12
    push r13
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax
    mov edi,r12d
    lea rsi,[stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err
    mov r13,[stat_buf+48]
    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .err
    push rax
    mov edi,r12d
    mov eax,SYS_close
    syscall
    pop rax
    mov rdx,r13
    pop r13
    pop r12
    ret
.err:
    mov rdi,rax
    jmp gg_fatal

; gg_skip_val(rsi = ptr, eax = type) -> rsi advanced
gg_skip_val:
    cmp eax,8
    je .str
    cmp eax,9
    je .arr
    cmp eax,12
    ja .bad
    lea rdx,[meta_width]
    movzx eax,byte [rdx+rax]
    add rsi,rax
    ret
.str:
    lodsq
    add rsi,rax
    ret
.arr:
    push rbx
    push r12
    mov ebx,[rsi]
    mov r12,[rsi+4]
    add rsi,12
    cmp ebx,8
    je .arr_loop
    cmp ebx,9
    je .arr_loop
    cmp ebx,12
    ja .bad
    lea rdx,[meta_width]
    movzx eax,byte [rdx+rbx]
    imul rax,r12
    add rsi,rax
    pop r12
    pop rbx
    ret
.arr_loop:
    test r12,r12
    jz .arr_done
    mov eax,ebx
    call gg_skip_val
    dec r12
    jmp .arr_loop
.arr_done:
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xBAD00001
    jmp gg_fatal

; gg_equal(rdi = cstr, rsi = gg_str {u64 len, bytes}) -> ZF=1 if equal
gg_equal:
    xor ecx,ecx
.lp:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[rsi+8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    ret
.ne:
    or eax,1
    ret

; gg_find(rdi = name_cstr) -> rax = host pointer to tensor data (fatal if missing)
gg_find:
    push rbx
    push rsi
    push rdi
    mov rcx,[tensor_count]
    lea rbx,[tensors]
.lp:
    test rcx,rcx
    jz .miss
    mov rsi,[rbx+GGTensor.name]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,GGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax,[rbx+GGTensor.offset]
    add rax,[data_base]
    pop rdi
    pop rsi
    pop rbx
    ret
.miss:
    pop rdi
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xDEAD0001
    jmp gg_fatal

; blk_find(edi = layer, rsi = suffix) -> rax = host pointer
blk_find:
    mov eax,edi
    lea rdi,[name_buf]
    mov dword [rdi],'blk.'
    add rdi,4
    cmp eax,10
    jb .one
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
.cp:
    lodsb
    stosb
    test al,al
    jnz .cp
    lea rdi,[name_buf]
    jmp gg_find

; ----------------------------------------------------------------------------
; Upload helpers. r12 = TPRank, r15 = VRAM cursor (advanced, 256-aligned after
; each call). All preserve rbx, rbp, r12-r14.
; ----------------------------------------------------------------------------
; up(rdx = host src, rcx = bytes)
up:
    push rcx
    mov edi,[r12+TPRank.idx]
    mov rsi,r15
    call kfd_mgpu_upload
    pop rcx
    test rax,rax
    js .fail
    add r15,rcx
    ret
.fail:
    mov rdi,0xDEAD0010
    jmp gg_fatal

; up_zero(rcx = bytes)
up_zero:
    push rbx
    mov rbx,rcx
.lp:
    test rbx,rbx
    jz .done
    mov ecx,ZERO_BYTES
    cmp rbx,rcx
    cmovb rcx,rbx
    sub rbx,rcx
    lea rdx,[zero_buf]
    call up
    jmp .lp
.done:
    pop rbx
    ret

; align_cursor: r15 = align_up(r15, 256)
align_cursor:
    add r15,255
    and r15,-256
    ret

; up_cols(rsi = src base, edx = src row bytes, ecx = column offset bytes,
;         r8d = copy bytes, r9d = zero pad bytes, r10d = rows)
; Gathers per-row column slices (plus zero padding) through the stage buffer.
up_cols:
    push rbx
    push rbp
    push r13
    push r14
    sub rsp,40
    mov [rsp+0],rsi
    mov [rsp+8],edx
    mov [rsp+12],ecx
    mov [rsp+16],r8d
    mov [rsp+20],r9d
    mov [rsp+24],r10d
    lea eax,[r8+r9]
    mov [rsp+28],eax            ; out row bytes
    mov rbx,[rsp+0]
    mov eax,[rsp+12]
    add rbx,rax                 ; rbx = src of the next row's slice
    mov ebp,[rsp+24]            ; rows left
.chunk:
    mov rdi,[stage_ptr]
    mov r13,rdi
    lea r14,[rdi+STAGE_BYTES]
    mov eax,[rsp+28]
    sub r14,rax                 ; last start that still fits
.row:
    mov rsi,rbx
    mov ecx,[rsp+16]
    rep movsb
    mov ecx,[rsp+20]
    xor eax,eax
    rep stosb
    mov eax,[rsp+8]
    add rbx,rax
    dec ebp
    jz .send
    cmp rdi,r14
    jbe .row
.send:
    mov rcx,rdi
    sub rcx,r13
    mov rdx,r13
    call up
    test ebp,ebp
    jnz .chunk
    add rsp,40
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret

; ============================================================================
; tp_load_model(rdi = gguf_path_cstr)
; ============================================================================
tp_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    call mmap_ro_file
    mov [file_base],rax
    lea rcx,[rax+rdx]
    mov [file_end],rcx
    mov rsi,rax
    cmp dword [rsi],'GGUF'
    jne .bad_hdr
    cmp dword [rsi+4],3
    jne .bad_hdr
    mov r12,[rsi+8]
    mov r13,[rsi+16]
    add rsi,24
    cmp r12,MAX_TENSORS
    ja .bad_hdr
    mov [tensor_count],r12
    mov r14d,32
.kv_lp:
    test r13,r13
    jz .kv_done
    mov rbx,rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]
    add rsi,4
    push rax
    push rsi
    lea rdi,[k_align]
    mov rsi,rbx
    call gg_equal
    pop rsi
    pop rax
    jne .kv_skip
    cmp eax,4
    jne .kv_skip
    mov r14d,[rsi]
.kv_skip:
    call gg_skip_val
    dec r13
    jmp .kv_lp
.kv_done:
    lea rbx,[tensors]
    mov rcx,r12
.t_lp:
    test rcx,rcx
    jz .t_done
    mov [rbx+GGTensor.name],rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]
    add rsi,4
    mov dword [rbx+GGTensor.k],1
    mov dword [rbx+GGTensor.n],1
    cmp eax,1
    jb .bad_hdr
    mov rdx,[rsi]
    mov [rbx+GGTensor.k],edx
    add rsi,8
    cmp eax,1
    je .dims_done
    mov rdx,[rsi]
    mov [rbx+GGTensor.n],edx
    add rsi,8
    sub eax,2
    shl eax,3
    add rsi,rax
.dims_done:
    mov eax,[rsi]
    mov [rbx+GGTensor.type],eax
    mov rdx,[rsi+4]
    mov [rbx+GGTensor.offset],rdx
    add rsi,12
    add rbx,GGTensor_size
    dec rcx
    jmp .t_lp
.t_done:
    mov rax,rsi
    sub rax,[file_base]
    mov rcx,r14
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,[file_base]
    mov [data_base],rax

    ; host gather buffer
    xor edi,edi
    mov esi,STAGE_BYTES
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .bad_stage
    mov [stage_ptr],rax

    xor ebx,ebx                 ; rank
.rank_lp:
    cmp ebx,TP_N
    jae .ranks_done
    imul r12,rbx,TPRank_size
    lea rax,[tp_ranks]
    add r12,rax
    mov [r12+TPRank.idx],ebx
    lea rdi,[m_rank]
    call kfd_print_str
    mov edi,ebx
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    call upload_rank
    inc ebx
    jmp .rank_lp
.ranks_done:
    lea rdi,[m_done]
    call kfd_print_str
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.bad_hdr:
    mov rdi,0xDEAD0002
    jmp gg_fatal
.bad_stage:
    mov rdi,0xDEAD0003
    jmp gg_fatal

; alloc(rsi = bytes) -> r15 = VRAM base for this rank (fatal on failure)
alloc_rank_vram:
    mov edi,[r12+TPRank.idx]
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .fail
    mov r15,rax
    ret
.fail:
    mov rdi,0xDEAD0004
    jmp gg_fatal

%define LAYER_W_BYTES  (TP_QKVG * TP_ROW_Q4K + 6656 * TP_O_SB * 144 + TP_GU * TP_ROW_Q4K + 6656 * TP_FSB * 144 + 4 * 6656 * 4 + 2 * 512 + 32 * 256)


; upload_ffn(r12 = TPRank, r15 = cursor; h_fg, h_fu, h_down = host tensors of a
; 19968-wide SwiGLU FFN) -> rax = gate/up shard VA, rdx = down shard VA.
; FFN superblocks [r*FSB, min((r+1)*FSB, 78)) of rank r, zero padded to FSB.
upload_ffn:
    push r13
    push r14
    push rbx
    mov r13d,[r12+TPRank.idx]
    imul r13d,r13d,TP_FSB
    mov r14d,78
    sub r14d,r13d
    cmp r14d,TP_FSB
    jbe .fsb_ok
    mov r14d,TP_FSB
.fsb_ok:
    mov rbx,r15                 ; gate/up: gate rows then up rows
%macro GU_ROWS 1
    mov eax,r13d
    imul rax,rax,256 * TP_ROW_Q4K
    mov rdx,[%1]
    add rdx,rax
    mov eax,r14d
    imul rcx,rax,256 * TP_ROW_Q4K
    call up
    mov ecx,TP_FSB
    sub ecx,r14d
    imul rcx,rcx,256 * TP_ROW_Q4K
    call up_zero
%endmacro
    GU_ROWS h_fg
    GU_ROWS h_fu
    call align_cursor
    push r15                    ; down: the same superblock columns per row
    mov rsi,[h_down]
    mov edx,78 * 144
    imul ecx,r13d,144
    imul r8d,r14d,144
    mov r9d,TP_FSB
    sub r9d,r14d
    imul r9d,r9d,144
    mov r10d,MG_D_MODEL
    call up_cols
    call align_cursor
    pop rdx
    mov rax,rbx
    pop rbx
    pop r14
    pop r13
    ret

%define FFN_SHARD_BYTES (TP_GU * TP_ROW_Q4K + 6656 * TP_FSB * 144 + 1024)

; tp_upload_ffn_shard(edi = rank, rsi = gate host, rdx = up host, rcx = down host)
;   -> rax = gate/up shard VA, rdx = down shard VA (another FFN with the target's
;   shape, e.g. the DFlash-2 drafter's, sharded like the target FFN)
tp_upload_ffn_shard:
    push rbx
    push r12
    push r15
    mov [h_fg],rsi
    mov [h_fu],rdx
    mov [h_down],rcx
    imul r12,rdi,TPRank_size
    lea rax,[tp_ranks]
    add r12,rax
    mov rsi,FFN_SHARD_BYTES
    call alloc_rank_vram
    call upload_ffn
    pop r15
    pop r12
    pop rbx
    ret

; upload_rank(r12 = TPRank): all weights for rank [r12+TPRank.idx]
upload_rank:
    push rbx
    push rbp
    push r13
    push r14

    ; --- global tensors: token_embd (full), output shard, output_norm ---
    mov eax,[r12+TPRank.idx]
    imul eax,eax,MG_LMHEAD_WGS
    xor edx,edx
    mov ecx,TP_N
    div ecx
    mov r13d,eax                ; first group
    mov eax,[r12+TPRank.idx]
    inc eax
    imul eax,eax,MG_LMHEAD_WGS
    xor edx,edx
    div ecx
    sub eax,r13d                ; groups
    mov [r12+TPRank.lm_groups],eax
    mov r14d,eax
    shl r13d,6
    mov [r12+TPRank.lm_first],r13d

    mov rsi,MG_VOCAB * TP_ROW_Q4K + 6656 * 4 + 1024
    mov eax,r14d
    imul rax,rax,64 * TP_ROW_Q4K
    add rsi,rax
    call alloc_rank_vram
    mov [r12+TPRank.tok_embd],r15
    lea rdi,[t_tok_embd]
    call gg_find
    mov rdx,rax
    mov rcx,MG_VOCAB * TP_ROW_Q4K
    call up
    call align_cursor
    mov [r12+TPRank.output_norm],r15
    lea rdi,[t_output_norm]
    call gg_find
    mov rdx,rax
    mov ecx,6656 * 4
    call up
    call align_cursor
    mov [r12+TPRank.output_w],r15
    lea rdi,[t_output]
    call gg_find
    mov edx,r13d
    imul rdx,rdx,TP_ROW_Q4K
    add rdx,rax
    mov eax,r14d
    imul rcx,rax,64 * TP_ROW_Q4K
    call up

    ; --- 52 layers ---
    xor ebx,ebx
    lea rbp,[r12+TPRank.layers]
.layer:
    cmp ebx,MG_N_LAYER
    jae .layers_done

%macro FIND 2
    mov edi,ebx
    lea rsi,[%1]
    call blk_find
    mov [%2],rax
%endmacro
    FIND s_attn_q, h_q
    FIND s_attn_k, h_k
    FIND s_attn_v, h_v
    FIND s_attn_gate, h_g
    FIND s_attn_o, h_o
    FIND s_ffn_gate, h_fg
    FIND s_ffn_up, h_fu
    FIND s_ffn_down, h_down

    ; weights + norms + KV in one allocation: an SWA ring per slot on the local
    ; layers, MG_MAX_SEQ positions per slot on the global ones (every fourth)
    mov rsi,LAYER_W_BYTES + 2 * MG_MAX_SLOTS * TP_SWA_BYTES
    mov eax,ebx
    and eax,3
    cmp eax,3
    jne .kv_bytes
    mov rsi,LAYER_W_BYTES + 2 * MG_MAX_SLOTS * TP_FULL_BYTES
.kv_bytes:
    call alloc_rank_vram

    ; attn_qkvg: Q rows of this rank's heads, its KV head's K and V rows, Gate rows
    mov [rbp+MGLayer.attn_qkvg],r15
    mov eax,[r12+TPRank.idx]
    imul rax,rax,TP_QL * TP_ROW_Q4K
    mov rdx,[h_q]
    add rdx,rax
    mov ecx,TP_QL * TP_ROW_Q4K
    call up
%if TP_NKV == 1
    mov eax,[r12+TPRank.idx]
    imul eax,eax,TP_NQ
    shr eax,4                   ; KV head = first Q head / 16
    imul rax,rax,128 * TP_ROW_Q4K
%else
    xor eax,eax
%endif
    push rax
    mov rdx,[h_k]
    add rdx,rax
    mov ecx,TP_NKV * 128 * TP_ROW_Q4K
    call up
    pop rax
    mov rdx,[h_v]
    add rdx,rax
    mov ecx,TP_NKV * 128 * TP_ROW_Q4K
    call up
    mov eax,[r12+TPRank.idx]
    imul rax,rax,TP_QL * TP_ROW_Q4K
    mov rdx,[h_g]
    add rdx,rax
    mov ecx,TP_QL * TP_ROW_Q4K
    call up
    call align_cursor

    ; attn_o: columns of this rank's Q heads (TP_O_SB superblocks of 16 per row)
    mov [rbp+MGLayer.attn_o],r15
    mov rsi,[h_o]
    mov edx,16 * 144
    mov ecx,[r12+TPRank.idx]
    imul ecx,ecx,TP_O_SB * 144
    mov r8d,TP_O_SB * 144
    xor r9d,r9d
    mov r10d,MG_D_MODEL
    call up_cols
    call align_cursor

    ; FFN gate/up rows and down columns of this rank
    call upload_ffn
    mov [rbp+MGLayer.ffn_gu],rax
    mov [rbp+MGLayer.ffn_down],rdx

%macro NORM 3
    mov [rbp+%2],r15
    mov edi,ebx
    lea rsi,[%1]
    call blk_find
    mov rdx,rax
    mov ecx,%3
    call up
    call align_cursor
%endmacro
    NORM s_attn_norm, MGLayer.attn_norm, 6656 * 4
    NORM s_post_attn, MGLayer.post_attn_norm, 6656 * 4
    NORM s_attn_q_norm, MGLayer.attn_q_norm, 512
    NORM s_attn_k_norm, MGLayer.attn_k_norm, 512
    NORM s_ffn_norm, MGLayer.ffn_norm, 6656 * 4
    NORM s_post_ffn, MGLayer.post_ffn_norm, 6656 * 4

    ; KV cache (contents are written before they are read)
    add r15,0xFFF
    and r15,-0x1000
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .global
    mov dword [rbp+MGLayer.is_swa],1
    mov dword [rbp+MGLayer.kv_cap],MG_SWA_RING
    mov [rbp+MGLayer.k_cache],r15
    add r15,MG_MAX_SLOTS * TP_SWA_BYTES
    mov [rbp+MGLayer.v_cache],r15
    jmp .next
.global:
    mov dword [rbp+MGLayer.is_swa],0
    mov dword [rbp+MGLayer.kv_cap],MG_MAX_SEQ
    mov [rbp+MGLayer.k_cache],r15
    add r15,MG_MAX_SLOTS * TP_FULL_BYTES
    mov [rbp+MGLayer.v_cache],r15
.next:
    add rbp,MGLayer_size
    inc ebx
    jmp .layer
.layers_done:
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret
