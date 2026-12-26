; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/exl3_loader.asm - Pure Zero-Libc EXL3 Flat Binary + Engram Loader
;
; Loads:
;   1. qwen4_exl3_v3.bin (18.50 GiB VRAM payload -> contiguous 1 GiB KFD BOs +
;      0.95 GiB host-RAM BF16 embed_tokens mmap)
;   2. Shard 1 GGUF header ONLY (for tokenizer_qwen4.asm & PLE metadata via gg_meta)
;   3. Shard 2 GGUF (11.5 GiB IQ4_NL Engram PLE table mmap'd in host RAM)
;
; Exports exact symbols expected by tokenizer_qwen4.asm and df_cpu_bridge.c:
;   exl3_load_models, gg_meta, qwen4_embed_token, qwen4_ple_lookup,
;   g_layers, g_output_w, g_out_hc_*, g_ple_*, g_lm_*
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "exl3_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64

%define MAX_META        128

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16
kvalues_iq4nl:  db -127, -104, -83, -65, -49, -35, -22, -10
                db    1,   13,  25,  38,  53,  69,  89, 113

k_ple_mult:     db 'qwen4exp.ple.layer_multipliers',0
k_ple_off:      db 'qwen4exp.ple.head_offsets',0
k_ple_voc:      db 'qwen4exp.ple.head_vocab_sizes',0

m_uploading:    db 'QWEN4-EXL3: uploading 18.50 GiB EXL3 weights to Navi 48 VRAM...',10,0
m_uploaded:     db 'QWEN4-EXL3: VRAM upload complete! Embed (BF16) + Engram (11.5 GiB) mmap-ed in host RAM.',10,0
m_err_exl3:     db 'QWEN4-EXL3 FATAL: loader error code=0x',0
m_nl:           db 10,0

section .bss
align 16
global g_layers
global g_vram_weights
global g_tok_embd_host
global g_ple_table_host
global g_output_w
global g_out_hc_norm
global g_out_hc_down
global g_out_hc_up
global g_ple_key
global g_ple_val
global g_ple_nk
global g_ple_nq
global g_ple_nc
global g_ple_conv
global g_lm_trellis
global g_lm_suh
global g_lm_svh
global g_lm_w2bit

g_layers:           resb Q4_N_LAYER * Exl3Layer_size
g_vram_weights:     resq 1
g_tok_embd_host:    resq 1
g_ple_table_host:   resq 1
g_output_w:         resq 1      ; Q4_0 [248320, 2048] for DFlash2 GPU & CPU drafters
g_out_hc_norm:      resq 1
g_out_hc_down:      resq 1
g_out_hc_up:        resq 1
g_ple_key:          resq 1
g_ple_val:          resq 1
g_ple_nk:           resq 1
g_ple_nq:           resq 1
g_ple_nc:           resq 1
g_ple_conv:         resq 1
g_lm_trellis:       resq 1      ; EXL3 K=8 lm_head trellis
g_lm_suh:           resq 1      ; F16 [2048]
g_lm_svh:           resq 1      ; F16 [248320]
g_lm_w2bit:         resq 1      ; 135.1 MB 2-bit head_screen shadow

exl3_base:          resq 1
exl3_size:          resq 1
s1_base:            resq 1
s2_base:            resq 1
meta_count:         resq 1
meta_tbl:           resq MAX_META * 2
ple_mult:           resq 4
ple_off:            resq 16
ple_voc:            resq 16
stat_buf:           resb 144

section .text
global exl3_load_models
global gg_meta
global qwen4_embed_token
global qwen4_ple_lookup

exl3_fatal:
    push rdi
    lea rdi,[m_err_exl3]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,231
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
    jmp exl3_fatal

gg_skip_str:
    lodsq
    add rsi,rax
    ret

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

; gg_meta(rdi = key_cstr) -> rax = ptr to u32 value_type (0 if not found)
gg_meta:
    push rbx
    push rsi
    mov rcx,[meta_count]
    lea rbx,[meta_tbl]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,16
    dec rcx
    jmp .lp
.found:
    mov rax,[rbx+8]
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

; ============================================================================
; exl3_load_models(rdi = exl3_bin_path, rsi = gguf_s1_path, rdx = gguf_s2_path)
; ============================================================================
exl3_load_models:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; exl3_bin_path
    mov r13,rsi                 ; gguf_s1_path
    mov r14,rdx                 ; gguf_s2_path

    ; 1. mmap qwen4_exl3_v3.bin
    mov rdi,r12
    call mmap_ro_file
    mov [exl3_base],rax
    mov [exl3_size],rdx
    mov rbx,rax

    cmp dword [rbx+0x00],EXL3_MAGIC
    jne .bad_magic
    cmp dword [rbx+0x04],1
    jne .bad_magic

    ; Save host-RAM embed_tokens ptr
    mov rax,[rbx+0x18]
    add rax,rbx
    mov [g_tok_embd_host],rax

    ; 2. Allocate contiguous 1 GiB KFD VRAM chunks covering vram_bytes
    lea rdi,[m_uploading]
    call kfd_print_str

    mov r15,[rbx+0x08]          ; vram_bytes
    mov rcx,r15
    add rcx,0x3FFFFFFF
    shr rcx,30                  ; n_chunks (19 chunks for 18.50 GiB)
    push rcx                    ; [rsp] = n_chunks
    xor ebp,ebp
    push rbp                    ; [rsp] = chunk idx (keep stack aligned!)
    pop rbp
    xor r12d,r12d               ; chunk idx
.alloc_vram:
    mov rdi,0x40000000          ; 1 GiB
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    test r12d,r12d
    jnz .not_first
    mov [g_vram_weights],rax
.not_first:
    inc r12d
    cmp r12,[rsp]
    jb .alloc_vram
    add rsp,8

    ; Copy [0 .. vram_bytes) into contiguous VRAM window
    mov rdi,[g_vram_weights]
    mov rsi,rbx
    mov rcx,r15
    shr rcx,3
    rep movsq

    ; 3. Resolve global VRAM VAs from 16 KiB header
    mov r12,[g_vram_weights]
%macro ADD_GLOBAL 2
    mov rax,[rbx+%1]
    add rax,r12
    mov [%2],rax
%endmacro
    ADD_GLOBAL 0x20, g_out_hc_norm
    ADD_GLOBAL 0x28, g_out_hc_down
    ADD_GLOBAL 0x30, g_out_hc_up
    ADD_GLOBAL 0x38, g_ple_key
    ADD_GLOBAL 0x40, g_ple_val
    ADD_GLOBAL 0x48, g_ple_nk
    ADD_GLOBAL 0x50, g_ple_nq
    ADD_GLOBAL 0x58, g_ple_nc
    ADD_GLOBAL 0x60, g_ple_conv
    ADD_GLOBAL 0x68, g_lm_trellis
    ADD_GLOBAL 0x70, g_lm_suh
    ADD_GLOBAL 0x78, g_lm_svh
    ADD_GLOBAL 0x80, g_lm_w2bit
    ADD_GLOBAL 0x88, g_output_w

    ; 4. Copy & relocate 40 Exl3Layer records (43 qword offsets + 4 u32 scalars + 24B pad)
    lea rsi,[rbx+EXL3_LAYER_TABLE_OFF]
    lea rdi,[g_layers]
    mov ecx,Q4_N_LAYER
.reloc_lyr:
    push rcx
    mov edx,43                  ; 43 pointer fields (0x000..0x150)
.reloc_ptr:
    lodsq
    test rax,rax
    jz .is_zero
    add rax,r12
.is_zero:
    stosq
    dec edx
    jnz .reloc_ptr
    ; Copy remaining 40 bytes (4 u32 scalars + 24B pad = 5 qwords) verbatim
    mov ecx,5
    rep movsq
    pop rcx
    dec ecx
    jnz .reloc_lyr

    ; 5. mmap Shard 1 GGUF header ONLY (metadata for tokenizer_qwen4.asm + PLE hash params)
    mov rdi,r13
    call mmap_ro_file
    mov [s1_base],rax
    mov rsi,rax
    lodsd
    cmp eax,0x46554747          ; 'GGUF'
    jne .bad_gguf
    lodsd
    cmp eax,3
    jne .bad_gguf
    lodsq                       ; skip tensor_count
    lodsq                       ; meta_count
    cmp rax,MAX_META
    ja .bad_gguf
    mov [meta_count],rax

    mov r15,rax
    lea r12,[meta_tbl]
.meta_lp:
    test r15,r15
    jz .meta_done
    mov [r12],rsi
    call gg_skip_str
    mov [r12+8],rsi
    lodsd                       ; vt
    mov rcx,1
    cmp eax,9
    jne .m_val
    lodsd                       ; elem_type
    mov rcx,[rsi]
    add rsi,8
.m_val:
    cmp eax,8
    je .m_strs
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    imul rax,rcx
    add rsi,rax
    jmp .m_next
.m_strs:
    test rcx,rcx
    jz .m_next
    call gg_skip_str
    dec rcx
    jmp .m_strs
.m_next:
    add r12,16
    dec r15
    jmp .meta_lp

.meta_done:
    lea rdi,[k_ple_mult]
    call gg_meta
    test rax,rax
    jz .bad_gguf
    lea rsi,[rax+16]
    lea rdi,[ple_mult]
    mov ecx,3
    rep movsq

    lea rdi,[k_ple_off]
    call gg_meta
    test rax,rax
    jz .bad_gguf
    lea rsi,[rax+16]
    lea rdi,[ple_off]
    mov ecx,16
    rep movsq

    lea rdi,[k_ple_voc]
    call gg_meta
    test rax,rax
    jz .bad_gguf
    lea rsi,[rax+16]
    lea rdi,[ple_voc]
    mov ecx,16
    rep movsq

    ; 6. mmap Shard 2 GGUF (11.5 GiB Engram PLE table at +0xc0)
    mov rdi,r14
    call mmap_ro_file
    mov [s2_base],rax
    add rax,0xc0
    mov [g_ple_table_host],rax

    lea rdi,[m_uploaded]
    call kfd_print_str

    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.bad_magic:
    mov rdi,0xE301
    jmp exl3_fatal
.bad_vram:
    mov rdi,0xE302
    jmp exl3_fatal
.bad_gguf:
    mov rdi,0xE303
    jmp exl3_fatal

; ============================================================================
; qwen4_embed_token(edi = tok_id, rsi = dst_f32_2048)
; Converts row `tok_id` of host-RAM BF16 embed_tokens (2048 BF16 -> 2048 F32)
; ============================================================================
qwen4_embed_token:
    mov eax,edi
    shl rax,12                  ; tok_id * 4096 bytes (2048 * 2)
    add rax,[g_tok_embd_host]
    pxor xmm5,xmm5
    xor ecx,ecx
.lp:
    movq xmm0,[rax+rcx*2]       ; 4 BF16s
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0         ; 4 F32s
    movups [rsi+rcx*4],xmm1
    add ecx,4
    cmp ecx,Q4_N_EMBD
    jb .lp
    ret

; ============================================================================
; qwen4_ple_lookup(rdi = tok_history_u32_ptr, esi = pos, rdx = dst_f32_2048)
; Exact 64-bit n-gram hash + 16-row IQ4_NL host-RAM dequantization
; ============================================================================
qwen4_ple_lookup:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdx
    mov eax,[rdi+rsi*4]
    mov r8d,eax
    mov r9d,Q4_PLE_EOS_ID
    mov r10d,Q4_PLE_EOS_ID

    test esi,esi
    jz .ctx_ready
    mov eax,[rdi+rsi*4-4]
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r9d,eax
    cmp esi,1
    jbe .ctx_ready
    mov eax,[rdi+rsi*4-8]
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r10d,eax

.ctx_ready:
    mov eax,r8d
    imul rax,[ple_mult+0]
    mov edx,r9d
    imul rdx,[ple_mult+8]
    xor rax,rdx
    mov r13,rax

    mov edx,r10d
    imul rdx,[ple_mult+16]
    xor rax,rdx
    mov r14,rax

    xor r15d,r15d
    lea r11,[kvalues_iq4nl]
.h_lp:
    mov rax,r13
    cmp r15d,8
    jb .use_m2
    mov rax,r14
.use_m2:
    xor edx,edx
    div qword [ple_voc+r15*8]
    add rdx,[ple_off+r15*8]
    imul rdx,rdx,72
    add rdx,[g_ple_table_host]

    mov ecx,4
.blk_lp:
    movzx eax,word [rdx]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    add rdx,2
    xor ebx,ebx
.j_lp:
    movzx eax,byte [rdx+rbx]
    mov esi,eax
    and esi,15
    movsx esi,byte [r11+rsi]
    vcvtsi2ss xmm1,xmm1,esi
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4],xmm1

    shr eax,4
    movsx eax,byte [r11+rax]
    vcvtsi2ss xmm1,xmm1,eax
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4+64],xmm1

    inc ebx
    cmp ebx,16
    jb .j_lp

    add rdx,16
    add r12,128
    dec ecx
    jnz .blk_lp

    inc r15d
    cmp r15d,16
    jb .h_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
