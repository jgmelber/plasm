; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; pf_host.inc - run-ahead weight prefetch (kernels/pf_runahead.inc) and optional prefill dump.
; In the B = 4 verify pass, the host kernels listed below get extra WGs that stream
; read-only weights of a later layer into cache. Per (layer, host) a list of
; ranges in g_state + ACT_PF_TAB (built once at load). -DPF_CFG=0: off.
; 16-prompt bench (round 4): back-half hosts of layer L win over the front hosts
; (L512 plan). Host index h: 0/1 = hc #1 dn/up, 2/3 = hc #2 dn/up, 4 = conv_delta,
; 5 = shexp_gu, 6 = rtr_dedup, 7 = none.
; ============================================================================
%ifndef PF_CFG
%define PF_CFG 1
%endif

; PF_SET kernarg reg, kernarg offset, host h (imm / reg / mem): if on, write the
; list pointer of (layer, h); eax = extra work-items (0: none). Clobbers rdx.
%macro PF_SET 3
    xor eax,eax
%if PF_CFG
    mov edx,[g_pf_layer]
    test edx,edx
    js %%no
    shl edx,3
    add edx,%3
    mov eax,[g_pf_lanes+rdx*4]
    shl rdx,8
    add rdx,[g_pf_dev]
    mov [%1+(%2)],rdx
%%no:
%endif
%endmacro

; ENQ with grid_x + eax (the PF_SET result)
%macro ENQ_PF 5
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    lea edx,[rax+(%2)]
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro

section .rodata
; bytes of a layer tensor: [field / 8][is_full_attn]
pf_size:
    dq 0, 0                                         ; hc_attn_norm
    dq 260*8704, 260*8704                           ; hc_attn_down_inject (Q8_0)
    dq 8192*272, 8192*272                           ; hc_attn_up (Q8_0)
    dq 0, 0                                         ; hc_ffn_norm
    dq 260*8704, 260*8704                           ; hc_ffn_down_inject
    dq 8192*272, 8192*272                           ; hc_ffn_up
    dq 12288*64*18, 8192*64*18                      ; attn_q (QKVZ / Q, Q4_0)
    dq 64*64*34, 512*64*18                          ; attn_k (BA Q8_0 / K Q4_0)
    dq 4*8192*4, 512*64*18                          ; attn_v (conv_w f32 / V Q4_0)
    dq 2048*128*18, 2048*128*18                     ; attn_out (Q4_0)
    times 16 dq 0                                   ; 0x50 .. 0x88
    dq 512*64*18, 512*64*18                         ; ffn_gate_shexp (0x90)
    dq 512*64*18, 512*64*18                         ; ffn_up_shexp
    dq 2048*16*18, 2048*16*18                       ; ffn_down_shexp
; extra WGs, block_x per host h
pf_nwg:   dd 512, 512, 512, 512, 512, 128, 512, 0
pf_block: dd 256, 256, 256, 256, 256, 1024, 256, 0
; list: h, layer distance, Q4Layer field, part lo, part hi, parts, 1 = full-attn targets only
%macro PFE 6-7 0
    db (%1), (%2), (%3), (%4), (%5), (%6), (%7), 0
%endmacro
pf_cfg:
    ; layer L+1 front, in the back half of L: hc #1, shexp_gu, rtr_dedup
    PFE 0, 1, Q4Layer.hc_attn_down_inject, 0, 1, 1
    PFE 0, 1, Q4Layer.hc_attn_up, 0, 1, 1
    PFE 1, 1, Q4Layer.attn_q, 0, 1, 2
    PFE 5, 1, Q4Layer.attn_q, 1, 2, 2
    PFE 6, 1, Q4Layer.attn_k, 0, 1, 1
    PFE 6, 1, Q4Layer.attn_v, 0, 1, 1
    PFE 6, 1, Q4Layer.attn_out, 0, 1, 1
    ; layer L back half: conv_delta of L (GDN) ...
    PFE 4, 0, Q4Layer.hc_ffn_down_inject, 0, 1, 1
    PFE 4, 0, Q4Layer.hc_ffn_up, 0, 1, 1
    PFE 4, 0, Q4Layer.ffn_gate_shexp, 0, 1, 1
    PFE 4, 0, Q4Layer.ffn_up_shexp, 0, 1, 1
    PFE 4, 0, Q4Layer.ffn_down_shexp, 0, 1, 1
    ; ... or hc #2 of L-1 (full-attn L: no conv_delta)
    PFE 2, 1, Q4Layer.hc_ffn_down_inject, 0, 1, 1, 1
    PFE 3, 1, Q4Layer.hc_ffn_up, 0, 1, 1, 1
    PFE 3, 1, Q4Layer.ffn_gate_shexp, 0, 1, 1, 1
    PFE 3, 1, Q4Layer.ffn_up_shexp, 0, 1, 1, 1
    PFE 3, 1, Q4Layer.ffn_down_shexp, 0, 1, 1, 1
    db 0xFF

section .data
g_pf_layer:  dd -1                  ; B = 4 verify layer index, -1 = off
section .bss
g_pf_dev:    resq 1                 ; GPU VA of the lists
g_pf_h:      resd 1                 ; run_hc_fused_b4 host index
g_pf_lanes:  resd 40*8              ; extra work-items per (layer, host)
section .text

; pf_build_tab: after the weights are loaded. Fills the lists and g_pf_lanes.
pf_build_tab:
%if PF_CFG
    push rbx
    push r12
    push r13
    push r14
    mov rdi,[g_state]
    add rdi,ACT_PF_TAB
    mov [g_pf_dev],rdi
    xor eax,eax
    mov ecx,(40*8*256)/8
    rep stosq
    xor r14d,r14d                   ; source layer i
.lp_l:
    lea r12,[pf_cfg]
.lp_e:
    movzx ebx,byte [r12]            ; h
    cmp ebx,0xFF
    je .next_l
    movzx eax,byte [r12+1]
    add eax,r14d                    ; target layer
    cmp eax,Q4_N_LAYER
    jae .next_e
    imul eax,eax,Q4Layer_size
    lea r13,[g_layers+rax]
    movzx edx,byte [r12+2]          ; field
    mov rsi,[r13+rdx]               ; tensor VA
    mov eax,[r13+Q4Layer.is_full_attn]
    cmp al,[r12+6]
    jb .next_e                      ; full-attn targets only
    lea rdx,[rdx+rax*4]
    mov r8,[pf_size+rdx*2]          ; bytes
    movzx eax,byte [r12+3]
    mul r8
    movzx ecx,byte [r12+5]
    div rcx
    and rax,-16
    mov r9,rax                      ; start
    movzx eax,byte [r12+4]
    mul r8
    div rcx
    and rax,-16                     ; end
    sub rax,r9
    shr rax,4                       ; n16
    add rsi,r9
    lea edx,[r14*8+rbx]             ; slot
    mov ecx,[pf_nwg+rbx*4]
    imul ecx,[pf_block+rbx*4]
    mov [g_pf_lanes+rdx*4],ecx
    shl rdx,8
    add rdx,[g_pf_dev]
    mov [rdx+4],ecx                 ; n_lanes
    mov ecx,[rdx]
    inc dword [rdx]                 ; count
    shl ecx,4
    mov [rdx+rcx+16],rsi
    mov [rdx+rcx+24],eax
.next_e:
    add r12,8
    jmp .lp_e
.next_l:
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .lp_l
    pop r14
    pop r13
    pop r12
    pop rbx
%endif
    ret

%ifdef PF_DUMP
%define PF_DUMP_ALL     128         ; dump: all 40 layers if n <= PF_DUMP_ALL, else layer 39 only
%define PF_DUMP_SIZE 0x14000000 ; 320 MiB: 40 x 128 rows or 10240 rows x 32 KiB

section .rodata
m_pf_dump:      db 'plasm_pf_dump.bin',0

section .bss
pf_bo:          resq 1          ; reserved
pf_dump_bo:     resq 1          ; PF_DUMP BO
pf_n:           resd 1          ; prompt tokens
pf_p0:          resd 1          ; reserved
section .text

pf_init:
    mov rdi,PF_DUMP_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fail
    mov [pf_dump_bo],rax
    ret
.fail:
    mov rdi,0xE0F1
    jmp fatal

; pf_dump_copy(rsi = src res_hc rows, edx = position of the first row, ecx = rows;
; r14d = layer): copy -> dump BO row (n <= PF_DUMP_ALL: layer * n + pos, else layer 39: pos)
pf_dump_copy:
    mov eax,[pf_n]
    cmp eax,PF_DUMP_ALL
    jbe .all
    cmp r14d,Q4_N_LAYER - 1
    jne .ret
    xor eax,eax
.all:
    imul eax,r14d
    add edx,eax
    shl rdx,15
    add rdx,[pf_dump_bo]
    ALLOC_KA r9
    mov [r9+0x00],rdx
    mov [r9+0x08],rsi
    mov eax,ecx
    shl eax,13
    mov [r9+0x10],eax           ; dwords
    shr eax,2                   ; work-items (4 dwords each)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_COPY_F32
    mov rsi,r9
    mov edx,eax
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    jmp kfd_enqueue
.ret:
    ret

; pf_dump_write: plasm_pf_dump.bin = u32 'PFD1', n, layers (40 or 1), 0; rows
; [layers][n][8192] f32 (layer 39 only: [n][8192]); logits row 0 [Q4_N_VOCAB] f32;
; blk.40 K, V cache [n][2][256] bf16 each
pf_dump_write:
    push rbx
    push r12
    mov edi,AT_FDCWD
    lea rsi,[m_pf_dump]
    mov edx,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov ebx,eax                 ; fd
    sub rsp,16
    mov dword [rsp],0x31444650  ; 'PFD1'
    mov eax,[pf_n]
    mov [rsp+4],eax
    mov ecx,1
    cmp eax,PF_DUMP_ALL
    ja .one
    mov ecx,Q4_N_LAYER
.one:
    mov [rsp+8],ecx
    mov dword [rsp+12],0
    imul ecx,eax
    mov r12d,ecx                ; rows
    mov rsi,rsp
    mov edx,16
    call .wr
    add rsp,16
    mov rsi,[pf_dump_bo]
    mov rdx,r12
    shl rdx,15
    call .wr
    mov rsi,[g_state]
    add rsi,ACT_LOGITS
    mov edx,Q4_N_VOCAB * 4
    call .wr
    mov rsi,[g_state]           ; + blk.40 (MTP) K and V cache rows 0 .. n - 1 (bf16 [2][256])
    add rsi,ST_KV_K + (10 << Q4_KV_SHIFT)
    mov edx,[pf_n]
    shl edx,10
    call .wr
    mov rsi,[g_state]
    add rsi,ST_KV_V + (10 << Q4_KV_SHIFT)
    mov edx,[pf_n]
    shl edx,10
    call .wr
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop r12
    pop rbx
    ret
.wr:                            ; write rdx bytes at rsi to fd ebx
    test rdx,rdx
    jz .wr_ret
    push rsi
    push rdx
    mov edi,ebx
    cmp rdx,0x1000000
    jbe .wr_n
    mov edx,0x1000000
.wr_n:
    mov eax,SYS_write
    syscall
    pop rdx
    pop rsi
    test rax,rax
    jle .wr_ret
    add rsi,rax
    sub rdx,rax
    jmp .wr
.wr_ret:
    ret
%endif
