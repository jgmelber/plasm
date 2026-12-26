; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/gguf_muse.asm
; Zero-Libc GGUF v3 Loader + Contiguous VRAM Upload + Host Embedding Dequant
;
; Loads Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (731 tensors: Q4_K + F32 norms):
;   - Keeps token_embd.weight (0.705 GiB at data offset 0) in host mmap
;   - Uploads output.weight .. end (13.892 GiB) into contiguous 1 GiB KFD chunks
;   - Verifies Q+K+V+Gate and FFN Gate+Up contiguity for all 52 layers
;   - Allocates F32 KV cache: 39 SWA-2048 rings (164 MiB) + 13 Global layers
;   - Exports muse_embed_tokens(ids, B, dst_gpu): Q4_K row dequant + weightless RMSNorm (1e-5)
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64
extern g_kv8

%define MAX_TENSORS     1024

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

m_uploading:    db 'MUSE-KFD: uploading 13.89 GiB weights to GPU...',10,0
m_uploaded:     db 'MUSE-KFD: weights + KV cache ready!',10,0
m_err_gguf:     db 'MUSE-KFD FATAL: GGUF load error code=0x',0
m_nl:           db 10,0

align 4
f_inv_6656:     dd F32_INV_6656
f_eps_1e5:      dd F32_EPS_1E5
f_one:          dd 0x3F800000

section .bss
align 16
global g_layers
global g_vram_weights
global g_tok_embd_host
global g_tok_embd_gpu
global g_output_w
global g_output_norm
global g_kv_base

g_layers:           resb MG_N_LAYER * MGLayer_size
g_vram_weights:     resq 1
g_tok_embd_host:    resq 1
g_tok_embd_gpu:     resq 1
g_output_w:         resq 1
g_output_norm:      resq 1
g_kv_base:          resq 1

file_base:          resq 1
file_end:           resq 1
data_base:          resq 1
vram_off0:          resq 1
tensor_count:       resq 1
tensors:            resb MAX_TENSORS * GGTensor_size

name_buf:           resb 128
stat_buf:           resb 144
alignb 16
embd_tmp_f32:       resd MG_D_MODEL

section .text
global muse_load_model
global muse_embed_tokens
global muse_embed_tokens_raw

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
    mov r13,[stat_buf+48]       ; st_size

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
    cmp eax,8                   ; string
    je .str
    cmp eax,9                   ; array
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
    mov ebx,[rsi]               ; elem_type
    mov r12,[rsi+4]             ; count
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

; gg_find_tensor_req(rdi = name_cstr) -> rax = ptr to GGTensor
gg_find_tensor_req:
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
    mov rax,rbx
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

; build_blk_name(edi = layer_idx, rsi = suffix_cstr) -> rdi = name_buf
build_blk_name:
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
    ret

; ============================================================================
; muse_load_model(rdi = gguf_path_cstr)
; ============================================================================
muse_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    call mmap_ro_file
    mov [file_base],rax
    lea rcx,[rax+rdx]
    mov [file_end],rcx
    mov rsi,rax

    ; Check magic "GGUF" & version == 3
    cmp dword [rsi],'GGUF'
    jne .bad_hdr
    cmp dword [rsi+4],3
    jne .bad_hdr
    mov r12,[rsi+8]             ; n_tensors
    mov r13,[rsi+16]            ; n_kv
    add rsi,24
    cmp r12,MAX_TENSORS
    ja .bad_hdr
    mov [tensor_count],r12

    ; Default alignment = 32
    mov r14d,32

    ; Scan KV metadata
.kv_lp:
    test r13,r13
    jz .kv_done
    mov rbx,rsi                 ; key gg_str ptr
    lodsq
    add rsi,rax                 ; skip key bytes
    mov eax,[rsi]               ; value type
    add rsi,4
    ; Check if key == "general.alignment" (u32)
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

    ; Parse tensor table
    lea rbx,[tensors]
    mov rcx,r12
.t_lp:
    test rcx,rcx
    jz .t_done
    mov [rbx+GGTensor.name],rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]               ; n_dims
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
    mov eax,[rsi]               ; ggml_type
    mov [rbx+GGTensor.type],eax
    mov rdx,[rsi+4]             ; offset
    mov [rbx+GGTensor.offset],rdx
    add rsi,12
    add rbx,GGTensor_size
    dec rcx
    jmp .t_lp
.t_done:

    ; Compute data_base = align_up(rsi - file_base, align) + file_base
    mov rax,rsi
    sub rax,[file_base]
    mov rcx,r14
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,[file_base]
    mov [data_base],rax

    ; Find token_embd.weight -> keep host mmap AND include in contiguous GPU VRAM upload!
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rbx,[rax+GGTensor.offset]
    mov rdx,rbx
    add rdx,[data_base]
    mov [g_tok_embd_host],rdx

    ; Start contiguous GPU VRAM upload at token_embd.weight (offset 0 -> +0.705 GiB VRAM)
    mov [vram_off0],rbx

    ; upload_bytes = file_end - (data_base + vram_off0)
    mov r14,[file_end]
    mov rax,[data_base]
    add rax,rbx
    sub r14,rax
    jle .bad_hdr

    lea rdi,[m_uploading]
    call kfd_print_str

    ; Allocate contiguous 1 GiB KFD_ALLOC_VRAM_PUBLIC chunks covering r14 bytes
    mov r15,r14
    add r15,0x3FFFFFFF
    shr r15,30                  ; ceil(upload_bytes / 1 GiB) = 14 chunks
    xor ebx,ebx
.alloc_vram:
    mov rdi,0x40000000          ; 1 GiB
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    test ebx,ebx
    jnz .not_first
    mov [g_vram_weights],rax
.not_first:
    inc ebx
    cmp rbx,r15
    jb .alloc_vram

    ; Copy [data_base + vram_off0 .. file_end) to g_vram_weights
    mov rdi,[g_vram_weights]
    mov rsi,[data_base]
    add rsi,[vram_off0]
    mov rcx,r14
    shr rcx,3
    rep movsq
    mov rcx,r14
    and rcx,7
    rep movsb

    ; Resolve global tensors: GPU VA = g_vram_weights + (offset - vram_off0)
    mov r12,[g_vram_weights]
    mov r13,[vram_off0]
    mov [g_tok_embd_gpu],r12

    lea rdi,[t_output]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    sub rax,r13
    add rax,r12
    mov [g_output_w],rax

    lea rdi,[t_output_norm]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    sub rax,r13
    add rax,r12
    mov [g_output_norm],rax

    ; Allocate KV cache for MG_MAX_SLOTS concurrent slots:
    ;   g_kv8 == 0 (FP16): 512 B/pos per K/V (1 KiB/pos/layer), 1 GiB chunks
    ;   g_kv8 == 1 (KV8) : 272 B/pos per K/V (544 B/pos/layer, 17/32 of FP16),
    ;                      1 GiB chunks + exact 64 KiB-aligned tail chunk
    cmp dword [g_kv8],0
    jne .kv_size_kv8
    mov rax,MG_N_SWA_LAYERS * MG_MAX_SLOTS * MG_SWA_SLOT_BYTES * 2
    mov rdx,MG_N_FULL_LAYERS * MG_MAX_SLOTS * MG_FULL_SLOT_BYTES * 2
    add rax,rdx
    mov r14,rax                 ; total FP16 KV bytes
    mov r15,r14
    add r15,0x3FFFFFFF
    shr r15,30                  ; 1 GiB chunks
    xor ebx,ebx
.alloc_kv:
    mov rdi,0x40000000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_kv
    test ebx,ebx
    jnz .kv_not_first
    mov [g_kv_base],rax
.kv_not_first:
    inc ebx
    cmp rbx,r15
    jb .alloc_kv
    jmp .alloc_kv_done

.kv_size_kv8:
    mov rax,MG_N_SWA_LAYERS * MG_MAX_SLOTS * MG_SWA_SLOT_BYTES_KV8 * 2
    mov rdx,MG_N_FULL_LAYERS * MG_MAX_SLOTS * MG_FULL_SLOT_BYTES_KV8 * 2
    add rax,rdx
    mov r14,rax                 ; remaining KV8 bytes
    xor ebx,ebx                 ; chunk index
.alloc_kv8:
    test r14,r14
    jz .alloc_kv_done
    mov rdi,0x40000000
    cmp r14,rdi
    jae .kv8_chunk_ok
    mov rdi,r14
    add rdi,0xFFFF
    and rdi,-0x10000            ; 64 KiB aligned tail chunk (contiguous in kfd_alloc VA)
.kv8_chunk_ok:
    mov r15,rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_kv
    test ebx,ebx
    jnz .kv8_not_first
    mov [g_kv_base],rax
.kv8_not_first:
    inc ebx
    sub r14,r15
    ja .alloc_kv8
.alloc_kv_done:

    ; Resolve all 52 layers + assign KV cache slices + verify contiguity
    xor ebx,ebx                 ; layer idx = 0..51
    lea rbp,[g_layers]
    mov r14,[g_kv_base]         ; running KV VA cursor
.layer_lp:
    cmp ebx,MG_N_LAYER
    jae .layers_done

%macro RESOLVE_BLK 2            ; suffix_label, MGLayer_field
    mov edi,ebx
    lea rsi,[%1]
    call build_blk_name
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    sub rax,r13
    add rax,r12
    mov [rbp+%2],rax
%endmacro

    ; attn_q, attn_k, attn_v, attn_gate: verify exact contiguity!
    mov edi,ebx
    lea rsi,[s_attn_q]
    call build_blk_name
    call gg_find_tensor_req
    mov r15,[rax+GGTensor.offset]
    mov rax,r15
    sub rax,r13
    add rax,r12
    mov [rbp+MGLayer.attn_qkvg],rax

    mov edi,ebx
    lea rsi,[s_attn_k]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    lea rcx,[r15 + 4096 * 26 * 144]
    cmp rdx,rcx
    jne .bad_contig

    mov edi,ebx
    lea rsi,[s_attn_v]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    lea rcx,[r15 + (4096 + 256) * 26 * 144]
    cmp rdx,rcx
    jne .bad_contig

    mov edi,ebx
    lea rsi,[s_attn_gate]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    lea rcx,[r15 + (4096 + 512) * 26 * 144]
    cmp rdx,rcx
    jne .bad_contig

    ; ffn_gate, ffn_up: verify exact contiguity!
    mov edi,ebx
    lea rsi,[s_ffn_gate]
    call build_blk_name
    call gg_find_tensor_req
    mov r15,[rax+GGTensor.offset]
    mov rax,r15
    sub rax,r13
    add rax,r12
    mov [rbp+MGLayer.ffn_gu],rax

    mov edi,ebx
    lea rsi,[s_ffn_up]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    lea rcx,[r15 + 19968 * 26 * 144]
    cmp rdx,rcx
    jne .bad_contig

    RESOLVE_BLK s_attn_o,       MGLayer.attn_o
    RESOLVE_BLK s_ffn_down,     MGLayer.ffn_down
    RESOLVE_BLK s_attn_norm,    MGLayer.attn_norm
    RESOLVE_BLK s_post_attn,    MGLayer.post_attn_norm
    RESOLVE_BLK s_attn_q_norm,  MGLayer.attn_q_norm
    RESOLVE_BLK s_attn_k_norm,  MGLayer.attn_k_norm
    RESOLVE_BLK s_ffn_norm,     MGLayer.ffn_norm
    RESOLVE_BLK s_post_ffn,     MGLayer.post_ffn_norm

    ; is_swa = (ebx & 3) != 3
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .is_global
    mov dword [rbp+MGLayer.is_swa],1
    mov dword [rbp+MGLayer.kv_cap],MG_SWA_RING
    mov rax,MG_MAX_SLOTS * MG_SWA_SLOT_BYTES
    cmp dword [g_kv8],0
    je .swa_stride_ok
    mov rax,MG_MAX_SLOTS * MG_SWA_SLOT_BYTES_KV8
.swa_stride_ok:
    mov [rbp+MGLayer.k_cache],r14
    add r14,rax
    mov [rbp+MGLayer.v_cache],r14
    add r14,rax
    jmp .next_l
.is_global:
    mov dword [rbp+MGLayer.is_swa],0
    mov dword [rbp+MGLayer.kv_cap],MG_MAX_SEQ
    mov rax,MG_MAX_SLOTS * MG_FULL_SLOT_BYTES
    cmp dword [g_kv8],0
    je .full_stride_ok
    mov rax,MG_MAX_SLOTS * MG_FULL_SLOT_BYTES_KV8
.full_stride_ok:
    mov [rbp+MGLayer.k_cache],r14
    add r14,rax
    mov [rbp+MGLayer.v_cache],r14
    add r14,rax
.next_l:
    add rbp,MGLayer_size
    inc ebx
    jmp .layer_lp

.layers_done:
    lea rdi,[m_uploaded]
    call kfd_print_str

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
.bad_vram:
    mov rdi,0xDEAD0003
    jmp gg_fatal
.bad_kv:
    mov rdi,0xDEAD0004
    jmp gg_fatal
.bad_contig:
    mov rdi,0xDEAD0005
    jmp gg_fatal

; ============================================================================
; muse_embed_tokens(rdi = u32* tok_ids, esi = B, rdx = float* dst_gpu)
;
; For each token b = 0..B-1:
;   1. Dequantizes row tok_ids[b] from Q4_K token_embd.weight (26 superblocks = 6656 f32)
;   2. Applies weightless RMSNorm (eps = 1e-5) -> writes 6656 floats to dst_gpu + b*26624
; ============================================================================
muse_embed_tokens_raw:
    xor ecx,ecx
    jmp muse_embed_common
muse_embed_tokens:
    mov ecx,1
muse_embed_common:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rcx                    ; [rsp] = do_norm flag

    mov r12,rdi                 ; tok_ids
    mov r13d,esi                ; B
    mov r14,rdx                 ; dst_gpu
    xor r15d,r15d               ; b = 0

.tok_lp:
    cmp r15d,r13d
    jae .done

    ; src row = g_tok_embd_host + tok_id * (26 * 144 = 3744)
    mov eax,[r12 + r15*4]
    cmp eax,MG_VOCAB
    jb .id_ok
    xor eax,eax
.id_ok:
    imul rax,rax,3744
    add rax,[g_tok_embd_host]
    mov rbx,rax                 ; rbx = Q4_K superblock ptr

    lea rdi,[embd_tmp_f32]      ; dst float ptr
    vxorps xmm7,xmm7,xmm7       ; xmm7 = sum of squares
    xor ebp,ebp                 ; sb = 0..25

.sb_lp:
    ; Load fp16 d -> xmm0, fp16 dmin -> xmm1
    movzx eax,word [rbx+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; d
    movzx eax,word [rbx+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1         ; dmin

    ; Unpack 8 6-bit (sc, m) and dequantize 4 groups of 64 elements
    ; Group g = 0..3: sub-block j0 = 2g (lo nibbles of qs[g*32..+31]),
    ;                 sub-block j1 = 2g+1 (hi nibbles of qs[g*32..+31])
    xor r8d,r8d                 ; g = 0..3
.grp_lp:
    ; Extract (sc0, m0) for j0 = 2*g
    mov ecx,r8d
    shl ecx,1                   ; j0 = 2*g
    call unpack_q4k_sm          ; eax = sc0, edx = m0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0       ; xmm2 = d * sc0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1       ; xmm3 = dmin * m0

    ; Extract (sc1, m1) for j1 = 2*g + 1
    mov ecx,r8d
    shl ecx,1
    inc ecx
    call unpack_q4k_sm          ; eax = sc1, edx = m1
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0       ; xmm4 = d * sc1
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1       ; xmm5 = dmin * m1

    ; Pointer to qs[g*32] = rbx + 16 + g*32
    mov eax,r8d
    shl eax,5
    lea rsi,[rbx + 16 + rax]

    ; 32 bytes -> 32 lo-nibble floats at [rdi + 0..124], 32 hi-nibble floats at [rdi + 128..252]
    xor ecx,ecx
.elem_lp:
    movzx eax,byte [rsi+rcx]
    mov edx,eax
    and eax,15                  ; lo nibble
    shr edx,4                   ; hi nibble

    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [rdi + rcx*4],xmm6
    vmulss xmm6,xmm6,xmm6
    vaddss xmm7,xmm7,xmm6

    vcvtsi2ss xmm6,xmm6,edx
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [rdi + 128 + rcx*4],xmm6
    vmulss xmm6,xmm6,xmm6
    vaddss xmm7,xmm7,xmm6

    inc ecx
    cmp ecx,32
    jb .elem_lp

    add rdi,256                 ; 64 floats = 256 bytes
    inc r8d
    cmp r8d,4
    jb .grp_lp

    add rbx,144
    inc ebp
    cmp ebp,26
    jb .sb_lp

    ; Compute scale = do_norm ? (1/sqrt(ss/6656 + 1e-5)) : 1.0f -> xmm2
    vmovss xmm2,[f_one]
    cmp qword [rsp],0
    je .skip_embd_norm
    vmulss xmm7,xmm7,[f_inv_6656]
    vaddss xmm7,xmm7,[f_eps_1e5]
    vsqrtss xmm7,xmm7,xmm7
    vdivss xmm2,xmm2,xmm7
.skip_embd_norm:

    ; Scale embd_tmp_f32 and store to dst_gpu + b * 26624
    imul rax,r15,MG_D_MODEL * 4
    lea rdi,[r14 + rax]
    lea rsi,[embd_tmp_f32]
    xor ecx,ecx
.norm_st:
    vmovss xmm6,[rsi + rcx*4]
    vmulss xmm6,xmm6,xmm2
    vmovss [rdi + rcx*4],xmm6
    inc ecx
    cmp ecx,MG_D_MODEL
    jb .norm_st

    inc r15d
    jmp .tok_lp

.done:
    pop rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Helper: unpack 6-bit (sc, m) for sub-block ecx (0..7) from [rbx+4 .. rbx+15]
; Returns eax = sc, edx = m (preserves rbx, rdi, rsi, r8, xmm*)
unpack_q4k_sm:
    cmp ecx,4
    jae .hi
    movzx eax,byte [rbx + 4 + rcx]
    and eax,63
    movzx edx,byte [rbx + 8 + rcx]
    and edx,63
    ret
.hi:
    mov r9d,ecx
    sub r9d,4                   ; k = 0..3
    movzx eax,byte [rbx + 12 + r9]
    and eax,15
    movzx r10d,byte [rbx + 4 + r9]
    shr r10d,6
    shl r10d,4
    or eax,r10d                 ; sc

    movzx edx,byte [rbx + 12 + r9]
    shr edx,4
    movzx r10d,byte [rbx + 8 + r9]
    shr r10d,6
    shl r10d,4
    or edx,r10d                 ; m
    ret
