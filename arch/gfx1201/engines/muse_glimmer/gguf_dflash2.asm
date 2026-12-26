; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/gguf_dflash2.asm
; Zero-Libc GGUF v3 Loader + CPU Selector Walk for Muse Glimmer DFlash-2 Drafter
;
; Loads dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (81 tensors, 1.74 GiB):
;   - Keeps selector_predecessor.weight (103 MB BF16) & selector_successor.weight
;     (103 MB BF16) in host mmap (only ~8 KB/step read by CPU selector walk!)
;   - Uploads selector_hidden.weight (3.4 MB BF16) + fc.weight .. output_norm.weight
;     (1.55 GiB) into contiguous KFD VRAM_PUBLIC chunks
;   - Allocates 5-layer SWA-2048 F16 KV cache for MG_MAX_SLOTS (40 MiB/slot)
;   - Exports:
;       dflash_load_model(rdi = path) -> eax (1 if loaded, 0 if file not found)
;       dflash_select_walk(rdi = anchor_tok, rsi = cand_u32[15,16],
;                          rdx = unary_f32[15,16], rcx = gates_f32[15,256],
;                          r8  = out_draft_u32[15])
; With -DDF_MGPU -DMG_TP=n (tensor-parallel engine) every rank holds the
; drafter: VRAM from kfd_mgpu_alloc_vram(rank), filled with kfd_mgpu_upload
; (GTT staging, works with a small BAR). Attention, conv and norms are
; replicated; the FFN gate/up rows and down columns are sharded like the
; target's (tp_upload_ffn_shard). Per-rank tables: g_df_layers_r[rank][5],
; g_df_fc_r / g_df_enc_norm_r / g_df_out_norm_r [rank]; g_df_layers and
; g_df_fc / ... hold rank 0's. selector_hidden is on rank 0 only.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"

%ifdef DF_MGPU
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_upload
extern tp_upload_ffn_shard
; DF_VRAM_ALLOC(bytes) -> rax (VRAM of rank df_rank); DF_UPLOAD(dst, src, bytes)
%macro DF_VRAM_ALLOC 1
    mov edi,[df_rank]
    mov rsi,%1
    call kfd_mgpu_alloc_vram
%endmacro
%macro DF_UPLOAD 3
    mov edi,[df_rank]
    mov rsi,%1
    mov rdx,%2
    mov rcx,%3
    call kfd_mgpu_upload
    test rax,rax
    js .bad_alloc
%endmacro
%else
extern kfd_alloc
%endif
extern kfd_print_str
extern kfd_print_hex64

%define DF_MAX_TENSORS  128

struc DGGTensor
    .name:      resq 1
    .k:         resd 1
    .n:         resd 1
    .type:      resd 1
    ._pad:      resd 1
    .offset:    resq 1
endstruc

section .rodata
df_meta_width:      db 1,1,2,2,4,4,4,1,0,0,8,8,8
df_k_align:         db 'general.alignment',0

df_t_sel_hid:       db 'selector_hidden.weight',0
df_t_sel_prev:      db 'selector_predecessor.weight',0
df_t_sel_next:      db 'selector_successor.weight',0
df_t_fc:            db 'fc.weight',0
df_t_enc_norm:      db 'enc.output_norm.weight',0
df_t_out_norm:      db 'output_norm.weight',0

df_s_attn_norm:     db '.attn_norm.weight',0
df_s_attn_cbase:    db '.attn_conv_base',0
df_s_attn_cproj:    db '.attn_conv_proj.weight',0
df_s_attn_q:        db '.attn_q.weight',0
df_s_attn_k:        db '.attn_k.weight',0
df_s_attn_v:        db '.attn_v.weight',0
df_s_attn_qn:       db '.attn_q_norm.weight',0
df_s_attn_kn:       db '.attn_k_norm.weight',0
df_s_attn_o:        db '.attn_output.weight',0
df_s_ffn_norm:      db '.ffn_norm.weight',0
df_s_ffn_cbase:     db '.ffn_conv_base',0
df_s_ffn_cproj:     db '.ffn_conv_proj.weight',0
df_s_ffn_gate:      db '.ffn_gate.weight',0
df_s_ffn_up:        db '.ffn_up.weight',0
df_s_ffn_down:      db '.ffn_down.weight',0

df_m_loading:       db 'MUSE-KFD: loading DFlash-2 drafter (1.55 GiB VRAM + 206 MiB mmap)...',10,0
df_m_ready:         db 'MUSE-KFD: DFlash-2 drafter ready!',10,0
df_m_err:           db 'MUSE-KFD FATAL: DFlash-2 GGUF error code=0x',0
df_m_nl:            db 10,0

align 4
df_neg_inf:         dd 0xF1000000

section .bss
align 16
global g_df_enabled
global g_df_layers
global g_df_fc
global g_df_enc_norm
global g_df_out_norm
global g_df_sel_hidden
global g_df_sel_prev_host
global g_df_sel_next_host

g_df_enabled:       resd 1
%ifdef DF_MGPU
global g_df_layers_r
global g_df_fc_r
global g_df_enc_norm_r
global g_df_out_norm_r
df_rank:            resd 1
alignb 8
g_df_layers_r:      resb MG_TP * DF_N_LAYER * DFLayer_size
g_df_fc_r:          resq MG_TP
g_df_enc_norm_r:    resq MG_TP
g_df_out_norm_r:    resq MG_TP
%endif
_df_pad0:           resd 1
g_df_layers:        resb DF_N_LAYER * DFLayer_size
g_df_fc:            resq 1
g_df_enc_norm:      resq 1
g_df_out_norm:      resq 1
g_df_sel_hidden:    resq 1
g_df_sel_prev_host: resq 1
g_df_sel_next_host: resq 1

df_file_base:       resq 1
df_file_end:        resq 1
df_data_base:       resq 1
df_vram_off0:       resq 1
df_vram_base:       resq 1
df_tcount:          resq 1
df_tensors:         resb DF_MAX_TENSORS * DGGTensor_size
df_name_buf:        resb 128
df_stat_buf:        resb 144

alignb 16
df_cond_vec:        resd DF_SEL_RANK        ; float[256] = prev[prev_id] * gate[p]

section .text
global dflash_load_model
global dflash_select_walk
global dflash_select_walk_n

df_fatal:
    push rdi
    lea rdi,[df_m_err]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[df_m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

df_skip_val:
    cmp eax,8
    je .str
    cmp eax,9
    je .arr
    cmp eax,12
    ja .bad
    lea rdx,[df_meta_width]
    movzx eax,byte [rdx+rax]
    add rsi,rax
    ret
.str:
    lodsq
    add rsi,rax
    ret
.arr:
    mov eax,[rsi]
    mov rcx,[rsi+4]
    add rsi,12
    cmp eax,8
    je .arr_str
    cmp eax,12
    ja .bad
    lea rdx,[df_meta_width]
    movzx eax,byte [rdx+rax]
    imul rcx,rax
    add rsi,rcx
    ret
.arr_str:
    test rcx,rcx
    jz .done
.as_lp:
    lodsq
    add rsi,rax
    dec rcx
    jnz .as_lp
.done:
    ret
.bad:
    mov rdi,0xDF01
    jmp df_fatal

df_equal:
    mov rcx,[rsi]
    add rsi,8
    xor edx,edx
.lp:
    cmp rdx,rcx
    je .end
    mov al,[rdi+rdx]
    test al,al
    jz .ne
    cmp al,[rsi+rdx]
    jne .ne
    inc rdx
    jmp .lp
.end:
    cmp byte [rdi+rdx],0
    ret
.ne:
    or eax,1
    ret

df_find_req:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,[df_tcount]
    lea rbx,[df_tensors]
.lp:
    test r13,r13
    jz .miss
    mov rdi,r12
    mov rsi,[rbx+DGGTensor.name]
    call df_equal
    je .hit
    add rbx,DGGTensor_size
    dec r13
    jmp .lp
.hit:
    mov rax,rbx
    pop r13
    pop r12
    pop rbx
    ret
.miss:
    mov rdi,r12
    call kfd_print_str
    mov rdi,0xDF02
    jmp df_fatal

df_t_vram:
    call df_find_req
    mov rdx,[rax+DGGTensor.offset]
    sub rdx,[df_vram_off0]
    add rdx,[df_vram_base]
    mov rax,rdx
    ret

df_make_blk_name:
    lea rax,[df_name_buf]
    mov dword [rax],'blk.'
    add rax,4
    add edi,'0'
    mov [rax],dil
    inc rax
.cp:
    mov dl,[rsi]
    mov [rax],dl
    inc rax
    inc rsi
    test dl,dl
    jnz .cp
    lea rax,[df_name_buf]
    ret

; ============================================================================
; dflash_load_model(rdi = path_zstr) -> eax = 1 if loaded, 0 if missing
; ============================================================================
dflash_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov dword [g_df_enabled],0

    ; Try openat; if ENOENT/error return 0 gracefully
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .not_found
    mov r12,rax

    mov edi,r12d
    lea rsi,[df_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .close_miss
    mov r13,[df_stat_buf+48]

    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .close_miss
    mov [df_file_base],rax
    add rax,r13
    mov [df_file_end],rax
    mov edi,r12d
    mov eax,SYS_close
    syscall

    mov rsi,[df_file_base]
    cmp dword [rsi],0x46554747
    jne .bad_hdr
    cmp dword [rsi+4],3
    jne .bad_hdr
    mov r12,[rsi+8]             ; n_tensors
    mov r13,[rsi+16]            ; n_kv
    add rsi,24
    cmp r12,DF_MAX_TENSORS
    ja .bad_hdr
    mov [df_tcount],r12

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
    lea rdi,[df_k_align]
    mov rsi,rbx
    call df_equal
    pop rsi
    pop rax
    jne .kv_skip
    cmp eax,4
    jne .kv_skip
    mov r14d,[rsi]
.kv_skip:
    call df_skip_val
    dec r13
    jmp .kv_lp
.kv_done:

    lea rbx,[df_tensors]
    mov rcx,r12
.t_lp:
    test rcx,rcx
    jz .t_done
    mov [rbx+DGGTensor.name],rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]
    add rsi,4
    mov dword [rbx+DGGTensor.k],1
    mov dword [rbx+DGGTensor.n],1
    cmp eax,1
    jb .bad_hdr
    mov rdx,[rsi]
    mov [rbx+DGGTensor.k],edx
    add rsi,8
    cmp eax,1
    je .dims_done
    mov rdx,[rsi]
    mov [rbx+DGGTensor.n],edx
    add rsi,8
    sub eax,2
    shl eax,3
    add rsi,rax
.dims_done:
    mov eax,[rsi]
    mov [rbx+DGGTensor.type],eax
    mov rdx,[rsi+4]
    mov [rbx+DGGTensor.offset],rdx
    add rsi,12
    add rbx,DGGTensor_size
    dec rcx
    jmp .t_lp
.t_done:

    mov rax,rsi
    sub rax,[df_file_base]
    mov rcx,r14
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,[df_file_base]
    mov [df_data_base],rax

    lea rdi,[df_m_loading]
    call kfd_print_str

    ; Host mmap pointers for selector_predecessor & selector_successor (206 MB total!)
    lea rdi,[df_t_sel_prev]
    call df_find_req
    mov rdx,[rax+DGGTensor.offset]
    add rdx,[df_data_base]
    mov [g_df_sel_prev_host],rdx

    lea rdi,[df_t_sel_next]
    call df_find_req
    mov rdx,[rax+DGGTensor.offset]
    add rdx,[df_data_base]
    mov [g_df_sel_next_host],rdx

    ; Upload selector_hidden.weight (3.4 MB) into its own small VRAM_PUBLIC alloc
    lea rdi,[df_t_sel_hid]
    call df_find_req
    mov r12,[rax+DGGTensor.offset]
    add r12,[df_data_base]
%ifdef DF_MGPU
    mov dword [df_rank],0
    DF_VRAM_ALLOC 0x400000
    test rax,rax
    jz .bad_alloc
    mov [g_df_sel_hidden],rax
    DF_UPLOAD rax, r12, (MG_D_MODEL * DF_SEL_RANK * 2)
%else
    mov rdi,0x400000            ; 4 MiB (>= 6656*256*2 = 3.4 MiB)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_alloc
    mov [g_df_sel_hidden],rax
    mov rdi,rax
    mov rsi,r12
    mov rcx,(MG_D_MODEL * DF_SEL_RANK * 2) / 8
    rep movsq
%endif

    ; Contiguous GPU upload for fc.weight .. end (~1.55 GiB -> 2 x 1 GiB KFD chunks!)
    lea rdi,[df_t_fc]
    call df_find_req
    mov rbx,[rax+DGGTensor.offset]
    mov [df_vram_off0],rbx

    mov r14,[df_file_end]
    mov rax,[df_data_base]
    add rax,rbx
    sub r14,rax
    jle .bad_hdr

%ifdef DF_MGPU
    mov dword [df_rank],0
.rank_lp:
    DF_VRAM_ALLOC r14
    test rax,rax
    jz .bad_alloc
    mov [df_vram_base],rax
    mov rdx,[df_data_base]
    add rdx,[df_vram_off0]
    DF_UPLOAD rax, rdx, r14
%else
    mov r15,r14
    add r15,0x3FFFFFFF
    shr r15,30                  ; 2 chunks
    xor ebx,ebx
.alloc_v:
    mov rdi,0x40000000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_alloc
    test ebx,ebx
    jnz .chk_c
    mov [df_vram_base],rax
    mov r12,rax
    jmp .nxt_c
.chk_c:
    mov rdx,r12
    add rdx,0x40000000
    cmp rax,rdx
    jne .bad_contig
    mov r12,rax
.nxt_c:
    inc ebx
    cmp rbx,r15
    jb .alloc_v

    ; Copy fc.weight..end into VRAM
    mov rdi,[df_vram_base]
    mov rsi,[df_data_base]
    add rsi,[df_vram_off0]
    mov rcx,r14
    shr rcx,3
    rep movsq
    mov rcx,r14
    and rcx,7
    rep movsb
%endif

    ; Resolve top-level GPU tensors
    lea rdi,[df_t_fc]
    call df_t_vram
    mov [g_df_fc],rax
    lea rdi,[df_t_enc_norm]
    call df_t_vram
    mov [g_df_enc_norm],rax
    lea rdi,[df_t_out_norm]
    call df_t_vram
    mov [g_df_out_norm],rax
%ifdef DF_MGPU
    mov ecx,[df_rank]
    lea rdx,[g_df_out_norm_r]
    mov [rdx+rcx*8],rax
    mov rax,[g_df_fc]
    lea rdx,[g_df_fc_r]
    mov [rdx+rcx*8],rax
    mov rax,[g_df_enc_norm]
    lea rdx,[g_df_enc_norm_r]
    mov [rdx+rcx*8],rax
%endif

    ; Resolve all 5 DFlash-2 layers + allocate SWA-2048 F16 KV cache (40 MiB/slot)
    xor r12d,r12d
%ifdef DF_MGPU
    imul r13d,[df_rank],DF_N_LAYER * DFLayer_size
    lea rax,[g_df_layers_r]
    add r13,rax
%else
    lea r13,[g_df_layers]
%endif
.ly_lp:
    cmp r12d,DF_N_LAYER
    jae .ly_done

%macro DF_RES 2
    mov edi,r12d
    lea rsi,[%1]
    call df_make_blk_name
    mov rdi,rax
    call df_t_vram
    mov [r13 + %2],rax
%endmacro

    DF_RES df_s_attn_norm,  DFLayer.attn_norm
    DF_RES df_s_attn_cbase, DFLayer.attn_conv_base
    DF_RES df_s_attn_cproj, DFLayer.attn_conv_proj
    DF_RES df_s_attn_q,     DFLayer.attn_q
    DF_RES df_s_attn_k,     DFLayer.attn_k
    DF_RES df_s_attn_v,     DFLayer.attn_v
    DF_RES df_s_attn_qn,    DFLayer.attn_q_norm
    DF_RES df_s_attn_kn,    DFLayer.attn_k_norm
    DF_RES df_s_attn_o,     DFLayer.attn_o
    DF_RES df_s_ffn_norm,   DFLayer.ffn_norm
    DF_RES df_s_ffn_cbase,  DFLayer.ffn_conv_base
    DF_RES df_s_ffn_cproj,  DFLayer.ffn_conv_proj
    DF_RES df_s_ffn_gate,   DFLayer.ffn_gu
    DF_RES df_s_ffn_down,   DFLayer.ffn_down

    ; Verify ffn_gate + ffn_up contiguity (74,760,192 B)
    mov edi,r12d
    lea rsi,[df_s_ffn_up]
    call df_make_blk_name
    mov rdi,rax
    call df_t_vram
    mov rdx,[r13 + DFLayer.ffn_gu]
    add rdx,74760192
    cmp rax,rdx
    jne .bad_gu
%ifdef DF_MGPU
    ; FFN: this rank's gate/up rows and down columns
%macro DF_HOST 1
    mov edi,r12d
    lea rsi,[%1]
    call df_make_blk_name
    mov rdi,rax
    call df_find_req
    mov rax,[rax+DGGTensor.offset]
    add rax,[df_data_base]
%endmacro
    DF_HOST df_s_ffn_gate
    push rax
    DF_HOST df_s_ffn_up
    push rax
    DF_HOST df_s_ffn_down
    mov rcx,rax
    pop rdx
    pop rsi
    mov edi,[df_rank]
    call tp_upload_ffn_shard
    test rax,rax
    jz .bad_alloc
    mov [r13 + DFLayer.ffn_gu],rax
    mov [r13 + DFLayer.ffn_down],rdx
%endif

    ; Allocate K_cache + V_cache for MG_MAX_SLOTS (2 * MG_MAX_SLOTS * 4 MiB)
%ifdef DF_MGPU
    DF_VRAM_ALLOC MG_MAX_SLOTS * DF_KV_SLOT_BYTES * 2
%else
    mov rdi,MG_MAX_SLOTS * DF_KV_SLOT_BYTES * 2
    mov rsi,KFD_ALLOC_VRAM
    call kfd_alloc
%endif
    test rax,rax
    jz .bad_alloc
    mov [r13 + DFLayer.k_cache],rax
    add rax,MG_MAX_SLOTS * DF_KV_SLOT_BYTES
    mov [r13 + DFLayer.v_cache],rax

    add r13,DFLayer_size
    inc r12d
    jmp .ly_lp
.ly_done:
%ifdef DF_MGPU
    inc dword [df_rank]
    cmp dword [df_rank],MG_TP
    jb .rank_lp
    ; rank 0's tables for single-rank users
    lea rsi,[g_df_layers_r]
    lea rdi,[g_df_layers]
    mov ecx,DF_N_LAYER * DFLayer_size
    rep movsb
    mov rax,[g_df_fc_r]
    mov [g_df_fc],rax
    mov rax,[g_df_enc_norm_r]
    mov [g_df_enc_norm],rax
    mov rax,[g_df_out_norm_r]
    mov [g_df_out_norm],rax
%endif
    mov dword [g_df_enabled],1
    lea rdi,[df_m_ready]
    call kfd_print_str
    mov eax,1
    jmp .ret

.close_miss:
    mov edi,r12d
    mov eax,SYS_close
    syscall
.not_found:
    xor eax,eax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.bad_hdr:
    mov rdi,0xDF10
    jmp df_fatal
.bad_alloc:
    mov rdi,0xDF11
    jmp df_fatal
.bad_contig:
    mov rdi,0xDF12
    jmp df_fatal
.bad_gu:
    mov rdi,0xDF13
    jmp df_fatal

; ============================================================================
; dflash_select_walk(edi = anchor_tok, rsi = u32* cand[DF_N_DRAFT,16],
;                    rdx = f32* unary[DF_N_DRAFT,16], rcx = f32* gates[DF_N_DRAFT,256],
;                    r8  = u32* out_draft[DF_N_DRAFT])
; dflash_select_walk_n(..., r9d = n_draft): variable-length selector walk (1..DF_MAX_B-1)
; ============================================================================
dflash_select_walk:
    mov r9d,DF_N_DRAFT
dflash_select_walk_n:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; r12d = prev_id
    mov r13,rsi                 ; r13  = cand[p, k]
    mov r14,rdx                 ; r14  = unary[p, k]
    mov r15,rcx                 ; r15  = gates[p, r]
    push r9                     ; [rsp+8] = n_draft
    push r8                     ; [rsp]   = out_draft

    xor ebp,ebp                 ; p = 0..n_draft-1
.pos_lp:
    cmp ebp,[rsp+8]
    jae .walk_done

    ; Build cond[0..255] = bf16(sel_prev[prev_id, r]) * gates[p, r]
    mov eax,r12d
    shl rax,9                   ; prev_id * 512 B (256 * BF16)
    add rax,[g_df_sel_prev_host] ; rax = &sel_prev[prev_id, 0]
    mov rbx,rbp
    shl rbx,10                  ; p * 1024 B (256 * F32)
    add rbx,r15                 ; rbx = &gates[p, 0]
    lea rdi,[df_cond_vec]

    xor ecx,ecx
.cond_lp:
    movzx edx,word [rax + rcx*2]
    shl edx,16                  ; exact BF16 -> IEEE-754 F32
    vmovd xmm0,edx
    vmulss xmm0,xmm0,[rbx + rcx*4]
    vmovss [rdi + rcx*4],xmm0
    inc ecx
    cmp ecx,DF_SEL_RANK
    jb .cond_lp

    ; Evaluate all 16 candidates k = 0..15
    vmovss xmm7,[df_neg_inf]    ; xmm7 = best_score
    xor r11d,r11d               ; r11d = best_k
    mov r9,rbp
    shl r9,6                    ; p * 64 B (16 * 4 B)
    lea rsi,[r13 + r9]          ; rsi = &cand[p, 0]
    lea r10,[r14 + r9]          ; r10 = &unary[p, 0]
    mov rbx,[g_df_sel_next_host]

    xor r8d,r8d                 ; k = 0..15
.cand_lp:
    mov eax,[rsi + r8*4]        ; cid = cand[p, k]
    shl rax,9                   ; cid * 512 B
    add rax,rbx                 ; rax = &sel_next[cid, 0]

    vxorps xmm1,xmm1,xmm1       ; dot = 0.0f
    xor ecx,ecx
.dot_lp:
    movzx edx,word [rax + rcx*2]
    shl edx,16
    vmovd xmm0,edx
    vmulss xmm0,xmm0,[rdi + rcx*4]
    vaddss xmm1,xmm1,xmm0
    inc ecx
    cmp ecx,DF_SEL_RANK
    jb .dot_lp

    vaddss xmm1,xmm1,[r10 + r8*4] ; score = unary[p, k] + dot
    vucomiss xmm1,xmm7
    jbe .not_better
    vmovss xmm7,xmm1,xmm1
    mov r11d,r8d
.not_better:
    inc r8d
    cmp r8d,DF_TOP_K
    jb .cand_lp

    ; Choose winning candidate for position p
    mov r12d,[rsi + r11*4]      ; prev_id = cand[p, best_k]
    mov rax,[rsp]               ; out_draft
    mov [rax + rbp*4],r12d

    inc ebp
    jmp .pos_lp

.walk_done:
    pop r8
    pop r9
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
