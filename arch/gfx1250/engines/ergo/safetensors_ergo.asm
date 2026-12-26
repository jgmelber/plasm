; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/safetensors_ergo.asm
; Zero-libc x86-64 NASM 65-Shard Safetensors Loader for Amazon Ergo (1.1T MXFP4)
; Target: 4x gfx1250 SPX (TP4 / EP4)
;
; Exports:
;   ergo_load_model(rdi=dir_path) -> rax (0 ok, <0 error)
;   ergo_get_layer(edi=gpu, esi=layer_idx) -> rax (&g_ergo_layers[gpu][layer_idx])
;
; Exported Globals:
;   g_ergo_layers[4][64]    ErgoLayer
;   g_ergo_output_w[4]      u64 (TP4 BF16 [65536, 8192])
;   g_ergo_final_norm[4]    u64 (F32 [8192])
;   g_ergo_embed_host       u64 (host mmap ptr to F32 [262144, 8192])
;   g_ergo_vram_per_gpu[4]  u64
;
; -DERGO_MOE_TEP4 (ergo/serve MOE_TEP4=1): the routed-expert weights and
; scales are relayouted on the host while copying (serve/ergo_moe_shuffle.inc):
; W 16x16 byte-tile preshuffle, scales GFX1250 n32k4 swizzle, the layouts of
; the tep4 A8W4 expert GEMMs (serve/MOE_TEP4.md). Without it they are copied
; as stored (the A4W4 serve kernels and ergo_kfd read the raw layout).
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "ergo_consts.inc"

extern kfd_mgpu_alloc_vram

%define SYS_fstat           5
%define SYS_clone           56
%define SYS_exit_thread     60
%define CLONE_THREAD_FLAGS  0x00010F00      ; CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD
%define MAP_PRIVATE         0x02
%define STAT_BUF_SIZE       144
%define STAT_ST_SIZE_OFF    48

; Tensor classification IDs
%define EK_SKIP                 0
%define EK_TOK_EMBED            1
%define EK_OUTPUT_W             2
%define EK_FINAL_NORM           3

%define EK_ATTN_NORM            10
%define EK_POST_ATTN_NORM       11
%define EK_POST_ATTN_RES        12
%define EK_FFN_NORM             13
%define EK_POST_FFN_NORM        14
%define EK_POST_FFN_RES         15
%define EK_Q_NORM               16
%define EK_K_NORM               17
%define EK_WQKV                 18
%define EK_WO                   19

%define EK_DENSE_UP             20
%define EK_DENSE_DOWN           21

%define EK_GATE_KERNEL          30
%define EK_ROUTER_BIAS          31
%define EK_EXP_UP_W             32
%define EK_EXP_UP_S             33
%define EK_EXP_DN_W             34
%define EK_EXP_DN_S             35
%define EK_EXP_OUT_NORM         36
%define EK_SHARED_UP            37
%define EK_SHARED_DN            38
%define EK_SHARED_OUT_NORM      39

global ergo_load_model
global ergo_get_layer
global g_ergo_layers
global g_ergo_output_w
global g_ergo_final_norm
global g_ergo_embed_host
global g_ergo_vram_per_gpu

section .rodata
s_model_pfx:        db '/model-',0
s_model_sfx:        db '-of-00065.safetensors',0
s_data_offsets:     db '"data_offsets"',0

; Global tensor names
n_tok_embed:        db 'tok_embeddings.weight',0
n_output_w:         db 'output.weight',0
n_final_norm:       db 'norm.weight',0
n_layers_pfx:       db 'layers.',0

; Per-layer suffixes (after "layers.<N>.")
n_attn_norm:        db 'attention_norm.weight',0
n_post_attn_norm:   db 'post_attention_norm.weight',0
n_post_attn_res:    db 'post_attention_residual.scale',0
n_ffn_norm:         db 'ffn_norm.weight',0
n_post_ffn_norm:    db 'post_ffn_norm.weight',0
n_post_ffn_res:     db 'post_ffn_residual.scale',0
n_q_norm:           db 'attention.q_norm.weight',0
n_k_norm:           db 'attention.k_norm.weight',0
n_wqkv:             db 'attention.wqkv.weight',0
n_wo:               db 'attention.wo.weight',0
n_dense_up:         db 'feed_forward.up.weight',0
n_dense_down:       db 'feed_forward.down.weight',0
n_gate_kernel:      db 'feed_forward.gate_kernel',0
n_router_bias:      db 'feed_forward.router_bias',0
n_exp_up_w:         db 'feed_forward.up_proj',0
n_exp_up_s:         db 'feed_forward.up_proj_scale',0
n_exp_dn_w:         db 'feed_forward.down_proj',0
n_exp_dn_s:         db 'feed_forward.down_proj_scale',0
n_exp_out_norm:     db 'feed_forward.expert_output_norm.scale',0
n_shared_up:        db 'feed_forward.shared_up_proj',0
n_shared_dn:        db 'feed_forward.shared_down_proj',0
n_shared_out_norm:  db 'feed_forward.shared_expert_output_norm.scale',0

msg_shard:          db '[ERGO] Loaded shard ',0
msg_of65:           db '/65',10,0
msg_open_err:       db '[ERGO] ERR: failed to open shard: ',0
msg_nl:             db 10,0

section .bss
alignb 64
g_ergo_layers:      resb (ERGO_TP_SIZE * ERGO_N_LAYER * ErgoLayer_size)
alignb 8
g_ergo_output_w:    resq ERGO_TP_SIZE
g_ergo_final_norm:  resq ERGO_TP_SIZE
g_ergo_embed_host:  resq 1
g_ergo_vram_per_gpu: resq ERGO_TP_SIZE

; Keep shard 1 mmap alive for tok_embeddings host lookup
g_shard1_base:      resq 1
g_shard1_size:      resq 1

alignb 16
g_path_buf:         resb 512
g_stat_buf:         resb STAT_BUF_SIZE
g_name_buf:         resb 256
g_num_buf:          resb 32

; 32 MiB host staging buffer for BF16 transposes (shared_up/dn = 32 MiB, gate_kernel = 4 MiB)
alignb 4096
g_stage_buf:        resb (32 * 1024 * 1024)

; 4-GPU parallel copy worker pool state (workers 1..3 + main thread 0)
alignb 64
g_job_gen:          resq 1
g_job_done:         resq 1
g_job_quit:         resq 1
g_job_dst:          resq 4
g_job_src:          resq 4
g_job_len:          resq 4
%ifdef ERGO_MOE_TEP4
g_job_kind:         resq 1          ; 0 = memcpy, 1 = ergo_shuffle_w16, 2 = ergo_shuffle_ws
g_job_rowb:         resq 1          ; source row bytes (KB or KS) for kinds 1, 2
%endif
alignb 4096
g_wstack_1:         resb 16384
g_wstack_2:         resb 16384
g_wstack_3:         resb 16384

section .text

; --- Helper: write_str(rdi=str) ---
write_str:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.len:
    cmp     byte [rsi + rdx], 0
    je      .do
    inc     rdx
    jmp     .len
.do:
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

; --- Helper: write_u64(rdi=val) ---
write_u64:
    push    rbx
    push    rcx
    push    rdx
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .lp
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .pr
.lp:
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .lp
.pr:
    mov     rdi, rbx
    call    write_str
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; --- Helper: streq(rdi=a, rsi=b) -> eax (1 if equal, 0 else) ---
streq:
.lp:
    mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; --- Helper: str_startswith(rdi=str, rsi=pfx) -> rax (ptr after pfx, or 0) ---
str_startswith:
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .ok
    cmp     [rdi], dl
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.ok:
    mov     rax, rdi
    ret
.no:
    xor     eax, eax
    ret

; --- Helper: memcpy_fast(rdi=dst, rsi=src, rdx=bytes) ---
; 64-byte unrolled SSE2 movdqu loop (4x fewer PCIe WC BAR transactions than movsq)
memcpy_fast:
    push    rcx
    mov     rcx, rdx
    shr     rcx, 6                          ; / 64
    jz      .tail
.lp64:
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  xmm2, [rsi + 32]
    movdqu  xmm3, [rsi + 48]
    movdqu  [rdi],      xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    dec     rcx
    jnz     .lp64
.tail:
    mov     rcx, rdx
    and     rcx, 63
    rep     movsb
    pop     rcx
    ret

%ifdef ERGO_MOE_TEP4
; --- copy_job(rdi=dst, rsi=src, rdx=bytes): g_job_kind 0 memcpy, 1 W preshuffle, 2 scale swizzle ---
copy_job:
    mov     rax, [g_job_kind]
    test    rax, rax
    jz      memcpy_fast
    mov     rcx, [g_job_rowb]
    cmp     rax, 1
    je      ergo_shuffle_w16
    jmp     ergo_shuffle_ws

%include "ergo_moe_shuffle.inc"

; --- load_ep4_layer_field_kind(rdi, rsi, edx, ecx as load_ep4_layer_field; r8d = kind, r9d = row bytes) ---
load_ep4_layer_field_kind:
    mov     [g_job_rowb], r9
    mov     [g_job_kind], r8
    call    load_ep4_layer_field
    mov     qword [g_job_kind], 0
    ret
%endif

; --- 4-GPU parallel copy worker thread (r12 = worker_id in 1..3) ---
worker_entry:
    xor     r13, r13                        ; seen_gen = 0
.wait_lp:
    pause
    mov     rax, [g_job_quit]
    test    rax, rax
    jnz     .w_exit
    mov     rax, [g_job_gen]
    cmp     rax, r13
    je      .wait_lp
    mov     r13, rax
    lea     rcx, [g_job_dst]
    mov     rdi, [rcx + r12*8]
    lea     rcx, [g_job_src]
    mov     rsi, [rcx + r12*8]
    lea     rcx, [g_job_len]
    mov     rdx, [rcx + r12*8]
%ifdef ERGO_MOE_TEP4
    call    copy_job
%else
    call    memcpy_fast
%endif
    lock inc qword [g_job_done]
    jmp     .wait_lp
.w_exit:
    mov     eax, SYS_exit_thread
    xor     edi, edi
    syscall

; --- spawn_workers() ---
spawn_workers:
    push    rbx
    mov     qword [g_job_gen], 0
    mov     qword [g_job_done], 0
    mov     qword [g_job_quit], 0
    mov     ebx, 1
.sp_lp:
    lea     rsi, [g_wstack_1]
    mov     rax, rbx
    dec     rax
    shl     rax, 14                         ; * 16384
    add     rsi, rax
    add     rsi, 16384 - 16                 ; top of stack (16B aligned)
    mov     eax, SYS_clone
    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    syscall
    test    rax, rax
    jnz     .parent
    ; Child thread: r12 = rbx (1..3)
    mov     r12, rbx
    jmp     worker_entry
.parent:
    inc     ebx
    cmp     ebx, 4
    jl      .sp_lp
    pop     rbx
    ret

; --- stop_workers() ---
stop_workers:
    mov     qword [g_job_quit], 1
    sfence
    ret

; --- Helper: load_ep4_layer_field(rdi=src, rsi=total_bytes, edx=layer_idx, ecx=field_off) ---
; Splits contiguous [256, ...] into 4 equal EP4 shards and copies to all 4 GPUs IN PARALLEL!
load_ep4_layer_field:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; src
    mov     r13, rsi
    shr     r13, 2                          ; shard_bytes = total_bytes / 4
    mov     r14d, edx                       ; layer_idx
    mov     r15d, ecx                       ; field_off

    ; 1. Allocate VRAM on all 4 GPUs sequentially & record job descriptors
    xor     ebx, ebx
.alloc_lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    lea     rcx, [g_job_dst]
    mov     [rcx + rbx*8], rax
    push    rax
    mov     rax, rbx
    imul    rax, r13
    lea     rcx, [r12 + rax]
    lea     rdx, [g_job_src]
    mov     [rdx + rbx*8], rcx
    lea     rdx, [g_job_len]
    mov     [rdx + rbx*8], r13
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + r15], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .alloc_lp

    ; 2. Kick workers 1..3 & run GPU 0 on main thread simultaneously!
    mov     qword [g_job_done], 0
    sfence
    inc     qword [g_job_gen]
    sfence

    mov     rdi, [g_job_dst]
    mov     rsi, [g_job_src]
    mov     rdx, [g_job_len]
%ifdef ERGO_MOE_TEP4
    call    copy_job
%else
    call    memcpy_fast
%endif

    ; 3. Wait for workers 1..3
.wait_done:
    pause
    cmp     qword [g_job_done], 3
    jl      .wait_done

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- Helper: alloc_vram_tracked(edi=gpu, rsi=bytes) -> rax=va ---
;; sh_full_load_t(rdi = checkpoint BF16 [k 8192, n 8192], esi = layer, edx = ErgoLayer field offset)
;; Every GPU gets dst[n, k] = src[k, n] (BF16 [8192, 8192], 128 MiB), built in four 2048-row chunks
;; through g_stage_buf; the field of each GPU's layer record points at its copy.
sh_full_load_t:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; [rsp + 8 r] = GPU r's copy
    mov     r14, rdi
    mov     r13d, esi
    mov     r15d, edx
    xor     ebx, ebx
.al:
    mov     edi, ebx
    mov     rsi, (8192 * 8192 * 2)
    call    alloc_vram_tracked
    mov     [rsp + rbx*8], rax
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    mov     rcx, [rsp + rbx*8]
    mov     [rax + r15], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .al
    xor     r12d, r12d                      ; chunk c: dst rows n = c*2048 ..
.ch:
    lea     rbp, [g_stage_buf]
    mov     r9, r12
    shl     r9, 12                          ; c * 2048 * 2 (byte column offset in a src row)
    xor     r8d, r8d                        ; k = 0..8191
.k:
    mov     rax, r8
    shl     rax, 14                         ; k * 8192 * 2
    add     rax, r9
    lea     rsi, [r14 + rax]                ; &src[k, c*2048]
    lea     rdx, [rbp + r8*2]               ; &stage[0, k]
    xor     ecx, ecx
.n:
    movzx   eax, word [rsi + rcx*2]
    mov     [rdx], ax
    add     rdx, (8192 * 2)
    inc     ecx
    cmp     ecx, 2048
    jl      .n
    inc     r8d
    cmp     r8d, 8192
    jl      .k
    xor     ebx, ebx
.cp:
    mov     rdi, [rsp + rbx*8]
    mov     rax, r12
    shl     rax, 25                         ; c * 2048 * 8192 * 2
    add     rdi, rax
    lea     rsi, [g_stage_buf]
    mov     rdx, (2048 * 8192 * 2)
    call    memcpy_fast
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .cp
    inc     r12d
    cmp     r12d, 4
    jl      .ch
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

alloc_vram_tracked:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .ret
    lea     rcx, [g_ergo_vram_per_gpu]
    add     [rcx + rbx*8], r12
.ret:
    pop     r12
    pop     rbx
    ret

; --- Helper: ergo_get_layer(edi=gpu, esi=layer_idx) -> rax ---
ergo_get_layer:
    mov     eax, edi
    imul    eax, ERGO_N_LAYER
    add     eax, esi
    shl     rax, 8                          ; * 256 (ErgoLayer_size)
    lea     rcx, [g_ergo_layers]
    add     rax, rcx
    ret

; --- Helper: classify_tensor(rdi=name) -> eax=kind, edx=layer_idx ---
classify_tensor:
    push    rbx
    mov     rbx, rdi

    lea     rsi, [n_tok_embed]
    call    streq
    test    eax, eax
    jnz     .c_embed

    mov     rdi, rbx
    lea     rsi, [n_output_w]
    call    streq
    test    eax, eax
    jnz     .c_out

    mov     rdi, rbx
    lea     rsi, [n_final_norm]
    call    streq
    test    eax, eax
    jnz     .c_fnorm

    ; Check "layers."
    mov     rdi, rbx
    lea     rsi, [n_layers_pfx]
    call    str_startswith
    test    rax, rax
    jz      .c_skip

    ; Parse decimal layer_idx until '.'
    xor     edx, edx
.p_num:
    movzx   ecx, byte [rax]
    cmp     cl, '.'
    je      .p_dot
    cmp     cl, '0'
    jb      .c_skip
    cmp     cl, '9'
    ja      .c_skip
    imul    edx, edx, 10
    sub     ecx, '0'
    add     edx, ecx
    inc     rax
    jmp     .p_num
.p_dot:
    inc     rax
    mov     rbx, rax                        ; rbx = suffix after "layers.<N>."
    push    rdx                             ; save layer_idx

%macro CHK_SFX 2
    mov     rdi, rbx
    lea     rsi, [%1]
    call    streq
    test    eax, eax
    jz      %%next
    pop     rdx
    mov     eax, %2
    pop     rbx
    ret
%%next:
%endmacro

    CHK_SFX n_attn_norm,        EK_ATTN_NORM
    CHK_SFX n_post_attn_norm,   EK_POST_ATTN_NORM
    CHK_SFX n_post_attn_res,    EK_POST_ATTN_RES
    CHK_SFX n_ffn_norm,         EK_FFN_NORM
    CHK_SFX n_post_ffn_norm,    EK_POST_FFN_NORM
    CHK_SFX n_post_ffn_res,     EK_POST_FFN_RES
    CHK_SFX n_q_norm,           EK_Q_NORM
    CHK_SFX n_k_norm,           EK_K_NORM
    CHK_SFX n_wqkv,             EK_WQKV
    CHK_SFX n_wo,               EK_WO
    CHK_SFX n_dense_up,         EK_DENSE_UP
    CHK_SFX n_dense_down,       EK_DENSE_DOWN
    CHK_SFX n_gate_kernel,      EK_GATE_KERNEL
    CHK_SFX n_router_bias,      EK_ROUTER_BIAS
    CHK_SFX n_exp_up_w,         EK_EXP_UP_W
    CHK_SFX n_exp_up_s,         EK_EXP_UP_S
    CHK_SFX n_exp_dn_w,         EK_EXP_DN_W
    CHK_SFX n_exp_dn_s,         EK_EXP_DN_S
    CHK_SFX n_exp_out_norm,     EK_EXP_OUT_NORM
    CHK_SFX n_shared_up,        EK_SHARED_UP
    CHK_SFX n_shared_dn,        EK_SHARED_DN
    CHK_SFX n_shared_out_norm,  EK_SHARED_OUT_NORM

    pop     rdx
.c_skip:
    xor     eax, eax
    xor     edx, edx
    pop     rbx
    ret
.c_embed:
    mov     eax, EK_TOK_EMBED
    xor     edx, edx
    pop     rbx
    ret
.c_out:
    mov     eax, EK_OUTPUT_W
    xor     edx, edx
    pop     rbx
    ret
.c_fnorm:
    mov     eax, EK_FINAL_NORM
    xor     edx, edx
    pop     rbx
    ret

; --- Helper: load_replicated_layer_field(rdi=src, rsi=bytes, edx=layer_idx, ecx=field_off) ---
load_replicated_layer_field:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; src
    mov     r13, rsi                        ; bytes
    mov     r14d, edx                       ; layer_idx
    mov     r15d, ecx                       ; field_off
    xor     ebx, ebx                        ; gpu = 0..3
.lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    push    rax
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    memcpy_fast
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + r15], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .lp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; (load_ep4_layer_field implemented above with 4-GPU parallel worker pool)

; --- Helper: load_col_sharded_bf16(rdi=src, esi=rows, edx=total_cols, ecx=layer_idx, r8d=field_off) ---
; Splits BF16 [rows, total_cols] along dim 1 -> [rows, total_cols/4] per GPU
load_col_sharded_bf16:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; src
    mov     r13d, esi                       ; rows
    mov     r14d, edx                       ; total_cols
    mov     r15d, ecx                       ; layer_idx
    push    r8                              ; [rsp+8] field_off
    mov     eax, r14d
    shr     eax, 2                          ; cols_per_gpu
    shl     eax, 1                          ; col_bytes_per_gpu = (total_cols/4) * 2
    push    rax                             ; [rsp] col_bytes_per_gpu

    xor     ebx, ebx                        ; gpu = 0..3
.gpu_lp:
    mov     rax, [rsp]
    imul    rax, r13                        ; gpu_bytes = rows * col_bytes_per_gpu
    mov     edi, ebx
    mov     rsi, rax
    call    alloc_vram_tracked
    mov     rbp, rax                        ; dst VA

    ; Store pointer in ErgoLayer
    mov     edi, ebx
    mov     esi, r15d
    call    ergo_get_layer
    mov     rcx, [rsp + 8]                  ; field_off
    mov     [rax + rcx], rbp

    ; Copy row by row
    mov     r9, [rsp]                       ; col_bytes_per_gpu
    mov     r10d, r14d
    shl     r10, 1                          ; src_row_stride = total_cols * 2
    mov     rax, rbx
    imul    rax, r9                         ; src_col_off = gpu * col_bytes_per_gpu
    lea     r11, [r12 + rax]                ; src_row_ptr
    xor     r8d, r8d                        ; row = 0
.row_lp:
    mov     rdi, rbp
    mov     rsi, r11
    mov     rdx, r9
    call    memcpy_fast
    add     rbp, r9
    add     r11, r10
    inc     r8d
    cmp     r8d, r13d
    jl      .row_lp

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .gpu_lp

    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; --- Helper: dispatch_tensor(edi=kind, esi=layer_idx, rdx=data_ptr, rcx=nbytes) ---
dispatch_tensor:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                       ; kind
    mov     r13d, esi                       ; layer_idx
    mov     r14, rdx                        ; data_ptr
    mov     r15, rcx                        ; nbytes

    cmp     r12d, EK_TOK_EMBED
    je      .d_tok_embed
    cmp     r12d, EK_OUTPUT_W
    je      .d_output_w
    cmp     r12d, EK_FINAL_NORM
    je      .d_final_norm

    cmp     r12d, EK_ATTN_NORM
    je      .d_attn_norm
    cmp     r12d, EK_POST_ATTN_NORM
    je      .d_post_attn_norm
    cmp     r12d, EK_POST_ATTN_RES
    je      .d_post_attn_res
    cmp     r12d, EK_FFN_NORM
    je      .d_ffn_norm
    cmp     r12d, EK_POST_FFN_NORM
    je      .d_post_ffn_norm
    cmp     r12d, EK_POST_FFN_RES
    je      .d_post_ffn_res
    cmp     r12d, EK_Q_NORM
    je      .d_q_norm
    cmp     r12d, EK_K_NORM
    je      .d_k_norm
    cmp     r12d, EK_WQKV
    je      .d_wqkv
    cmp     r12d, EK_WO
    je      .d_wo

    cmp     r12d, EK_DENSE_UP
    je      .d_dense_up
    cmp     r12d, EK_DENSE_DOWN
    je      .d_dense_down

    cmp     r12d, EK_GATE_KERNEL
    je      .d_gate_kernel
    cmp     r12d, EK_ROUTER_BIAS
    je      .d_router_bias
    cmp     r12d, EK_EXP_UP_W
    je      .d_exp_up_w
    cmp     r12d, EK_EXP_UP_S
    je      .d_exp_up_s
    cmp     r12d, EK_EXP_DN_W
    je      .d_exp_dn_w
    cmp     r12d, EK_EXP_DN_S
    je      .d_exp_dn_s
    cmp     r12d, EK_EXP_OUT_NORM
    je      .d_exp_out_norm
    cmp     r12d, EK_SHARED_UP
    je      .d_shared_up
    cmp     r12d, EK_SHARED_DN
    je      .d_shared_dn
    cmp     r12d, EK_SHARED_OUT_NORM
    je      .d_shared_out_norm
    jmp     .d_done

.d_tok_embed:
    mov     [g_ergo_embed_host], r14
    jmp     .d_done

.d_output_w:
    ; TP4 row-shard BF16 [262144, 8192] -> [65536, 8192] = 1 GiB/GPU
    mov     rbp, r15
    shr     rbp, 2
    xor     ebx, ebx
.ow_lp:
    mov     edi, ebx
    mov     rsi, rbp
    call    alloc_vram_tracked
    lea     rcx, [g_ergo_output_w]
    mov     [rcx + rbx*8], rax
    mov     rdi, rax
    mov     rax, rbx
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdx, rbp
    call    memcpy_fast
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .ow_lp
    jmp     .d_done

.d_final_norm:
    xor     ebx, ebx
.fn_lp:
    mov     edi, ebx
    mov     rsi, r15
    call    alloc_vram_tracked
    lea     rcx, [g_ergo_final_norm]
    mov     [rcx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, r15
    call    memcpy_fast
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .fn_lp
    jmp     .d_done

.d_attn_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.attn_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_post_attn_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.post_attn_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_post_attn_res:
    ; Load raw scale into .attn_res_bc, also allocate .attn_res_rc (GPU kernel computes bc/rc)
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.attn_res_bc
    call    load_replicated_layer_field
    xor     ebx, ebx
.par_rc:
    mov     edi, ebx
    mov     rsi, r15
    call    alloc_vram_tracked
    push    rax
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + ErgoLayer.attn_res_rc], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .par_rc
    jmp     .d_done

.d_ffn_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.ffn_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_post_ffn_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.post_ffn_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_post_ffn_res:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.ffn_res_bc
    call    load_replicated_layer_field
    xor     ebx, ebx
.pfr_rc:
    mov     edi, ebx
    mov     rsi, r15
    call    alloc_vram_tracked
    push    rax
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + ErgoLayer.ffn_res_rc], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .pfr_rc
    jmp     .d_done

.d_q_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.q_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_k_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.k_norm
    call    load_replicated_layer_field
    jmp     .d_done

.d_wqkv:
    ; wqkv is BF16 [10240, 8192] = [Q(8192), K(1024), V(1024)] x 8192
    ; Per GPU r: Q[r*2048..+2048] (32 MiB) + K[8192+r*256..+256] (4 MiB) + V[9216+r*256..+256] (4 MiB) = 40 MiB
    xor     ebx, ebx
.wqkv_lp:
    mov     edi, ebx
    mov     rsi, (2560 * 8192 * 2)
    call    alloc_vram_tracked
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    mov     [rax + ErgoLayer.wqkv], rbp

    ; Copy Q slice (32 MiB)
    mov     rdi, rbp
    mov     rax, rbx
    imul    rax, (2048 * 8192 * 2)
    lea     rsi, [r14 + rax]
    mov     rdx, (2048 * 8192 * 2)
    call    memcpy_fast
    add     rbp, (2048 * 8192 * 2)

    ; Copy K slice (4 MiB) from offset 8192*8192*2 = 128 MiB
    mov     rdi, rbp
    mov     rax, rbx
    imul    rax, (256 * 8192 * 2)
    add     rax, (8192 * 8192 * 2)
    lea     rsi, [r14 + rax]
    mov     rdx, (256 * 8192 * 2)
    call    memcpy_fast
    add     rbp, (256 * 8192 * 2)

    ; Copy V slice (4 MiB) from offset 9216*8192*2 = 144 MiB
    mov     rdi, rbp
    mov     rax, rbx
    imul    rax, (256 * 8192 * 2)
    add     rax, (9216 * 8192 * 2)
    lea     rsi, [r14 + rax]
    mov     rdx, (256 * 8192 * 2)
    call    memcpy_fast

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .wqkv_lp
    jmp     .d_done

.d_wo:
    ; BF16 [8192, 8192] col-sharded -> [8192, 2048]/GPU
    mov     rdi, r14
    mov     esi, 8192
    mov     edx, 8192
    mov     ecx, r13d
    mov     r8d, ErgoLayer.wo
    call    load_col_sharded_bf16
    jmp     .d_done

.d_dense_up:
    ; L0 BF16 [32768, 8192] row-sharded -> [8192, 8192]/GPU (contiguous 128 MiB/GPU)
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.dense_up
    call    load_ep4_layer_field            ; identical contiguous 4-way split!
    jmp     .d_done

.d_dense_down:
    ; L0 BF16 [8192, 32768] col-sharded -> [8192, 8192]/GPU
    mov     rdi, r14
    mov     esi, 8192
    mov     edx, 32768
    mov     ecx, r13d
    mov     r8d, ErgoLayer.dense_down
    call    load_col_sharded_bf16
    jmp     .d_done

.d_gate_kernel:
    ; Checkpoint is BF16 [K=8192, E=256] -> transpose into g_stage_buf [E=256, K=8192] (4 MiB)
    lea     rdi, [g_stage_buf]
    xor     r8d, r8d                        ; k = 0..8191
.gk_k:
    mov     rax, r8
    shl     rax, 9                          ; k * 256 * 2
    lea     rsi, [r14 + rax]                ; src = &ckpt[k, 0]
    lea     rdx, [rdi + r8*2]               ; dst = &stage[0, k]
    xor     ecx, ecx                        ; e = 0..255
.gk_e:
    movzx   eax, word [rsi + rcx*2]
    mov     [rdx], ax
    add     rdx, (8192 * 2)
    inc     ecx
    cmp     ecx, 256
    jl      .gk_e
    inc     r8d
    cmp     r8d, 8192
    jl      .gk_k

    lea     rdi, [g_stage_buf]
    mov     rsi, (256 * 8192 * 2)
    mov     edx, r13d
    mov     ecx, ErgoLayer.gate_kernel
    call    load_replicated_layer_field
    jmp     .d_done

.d_router_bias:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.router_bias
    call    load_replicated_layer_field
    jmp     .d_done

.d_exp_up_w:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.exp_up_w
%ifdef ERGO_MOE_TEP4
    mov     r8d, 1
    mov     r9d, (ERGO_HIDDEN / 2)
    call    load_ep4_layer_field_kind
%else
    call    load_ep4_layer_field
%endif
    jmp     .d_done

.d_exp_up_s:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.exp_up_s
%ifdef ERGO_MOE_TEP4
    mov     r8d, 2
    mov     r9d, (ERGO_HIDDEN / 32)
    call    load_ep4_layer_field_kind
%else
    call    load_ep4_layer_field
%endif
    jmp     .d_done

.d_exp_dn_w:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.exp_dn_w
%ifdef ERGO_MOE_TEP4
    mov     r8d, 1
    mov     r9d, (ERGO_MOE_INTER / 2)
    call    load_ep4_layer_field_kind
%else
    call    load_ep4_layer_field
%endif
    jmp     .d_done

.d_exp_dn_s:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.exp_dn_s
%ifdef ERGO_MOE_TEP4
    mov     r8d, 2
    mov     r9d, (ERGO_MOE_INTER / 32)
    call    load_ep4_layer_field_kind
%else
    call    load_ep4_layer_field
%endif
    jmp     .d_done

.d_exp_out_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.exp_out_norm
    call    load_ep4_layer_field
    jmp     .d_done

.d_shared_up:
%ifdef ERGO_SHARED_TOKPAR
    ; Whole transposed shared up [n 8192, k 8192] on every GPU (see ergo_shtp_min_m);
    ; .shared_up = GPU r's TP4 slice = rows r*2048.. of it (the same bytes the sliced load writes)
    mov     rdi, r14
    mov     esi, r13d
    mov     edx, ErgoLayer.shared_up_full
    call    sh_full_load_t
    xor     ebx, ebx
.suf_gpu:
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    mov     rcx, [rax + ErgoLayer.shared_up_full]
    mov     rdx, rbx
    shl     rdx, 25                         ; r * 2048 * 8192 * 2
    add     rcx, rdx
    mov     [rax + ErgoLayer.shared_up], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .suf_gpu
    jmp     .d_done
%endif
    ; Checkpoint is BF16 [K=8192, N=8192] -> transpose + TP4 row-shard:
    ; GPU r gets dst[n_loc=0..2047, k=0..8191] = src[k, r*2048 + n_loc] (32 MiB/GPU)
    xor     ebx, ebx
.su_gpu:
    lea     rbp, [g_stage_buf]
    mov     r9, rbx
    shl     r9, 12                          ; r * 2048 * 2 (byte col offset in src row)
    xor     r8d, r8d                        ; k = 0..8191
.su_k:
    mov     rax, r8
    shl     rax, 14                         ; k * 8192 * 2
    add     rax, r9
    lea     rsi, [r14 + rax]                ; &src[k, r*2048]
    lea     rdx, [rbp + r8*2]               ; &stage[0, k]
    xor     ecx, ecx                        ; n_loc = 0..2047
.su_n:
    movzx   eax, word [rsi + rcx*2]
    mov     [rdx], ax
    add     rdx, (8192 * 2)
    inc     ecx
    cmp     ecx, 2048
    jl      .su_n
    inc     r8d
    cmp     r8d, 8192
    jl      .su_k

    mov     edi, ebx
    mov     rsi, (2048 * 8192 * 2)
    call    alloc_vram_tracked
    push    rax
    mov     rdi, rax
    lea     rsi, [g_stage_buf]
    mov     rdx, (2048 * 8192 * 2)
    call    memcpy_fast
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + ErgoLayer.shared_up], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .su_gpu
    jmp     .d_done

.d_shared_dn:
    ; Checkpoint is BF16 [K=8192, N=8192] -> transpose + TP4 col-shard:
    ; GPU r gets dst[n=0..8191, k_loc=0..2047] = src[r*2048 + k_loc, n] (32 MiB/GPU)
    xor     ebx, ebx
.sd_gpu:
    lea     rbp, [g_stage_buf]
    mov     r9, rbx
    shl     r9, 11                          ; r * 2048 (k_base)
    xor     r8d, r8d                        ; k_loc = 0..2047
.sd_k:
    lea     rax, [r9 + r8]
    shl     rax, 14                         ; (k_base + k_loc) * 8192 * 2
    lea     rsi, [r14 + rax]                ; &src[k_base + k_loc, 0]
    lea     rdx, [rbp + r8*2]               ; &stage[0, k_loc]
    xor     ecx, ecx                        ; n = 0..8191
.sd_n:
    movzx   eax, word [rsi + rcx*2]
    mov     [rdx], ax
    add     rdx, (2048 * 2)
    inc     ecx
    cmp     ecx, 8192
    jl      .sd_n
    inc     r8d
    cmp     r8d, 2048
    jl      .sd_k

    mov     edi, ebx
    mov     rsi, (8192 * 2048 * 2)
    call    alloc_vram_tracked
    push    rax
    mov     rdi, rax
    lea     rsi, [g_stage_buf]
    mov     rdx, (8192 * 2048 * 2)
    call    memcpy_fast
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    pop     rcx
    mov     [rax + ErgoLayer.shared_dn], rcx
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .sd_gpu
%ifdef ERGO_SHARED_TOKPAR
    mov     rdi, r14                        ; + whole transposed shared down [n 8192, k 8192] on every GPU
    mov     esi, r13d
    mov     edx, ErgoLayer.shared_dn_full
    call    sh_full_load_t
%endif
    jmp     .d_done

.d_shared_out_norm:
    mov     rdi, r14
    mov     rsi, r15
    mov     edx, r13d
    mov     ecx, ErgoLayer.shared_out_norm
    call    load_replicated_layer_field

.d_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; --- Parse & load a single mmap'd safetensors shard ---
; parse_shard(rdi=base_ptr, rsi=file_size)
parse_shard:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                        ; base_ptr
    mov     r13, [r12]                      ; json_len
    lea     r14, [r12 + 8]                  ; json_ptr
    lea     r15, [r14 + r13]                ; data_base = base + 8 + json_len

    mov     rbx, r14                        ; cursor
    ; Skip to opening '{'
.find_open:
    cmp     rbx, r15
    jae     .done
    cmp     byte [rbx], '{'
    je      .in_root
    inc     rbx
    jmp     .find_open

.in_root:
    inc     rbx
.next_key:
    cmp     rbx, r15
    jae     .done
    mov     al, [rbx]
    cmp     al, '}'
    je      .done
    cmp     al, '"'
    je      .read_key
    inc     rbx
    jmp     .next_key

.read_key:
    inc     rbx
    lea     rdi, [g_name_buf]
    xor     ecx, ecx
.rk_lp:
    cmp     rbx, r15
    jae     .done
    mov     al, [rbx]
    inc     rbx
    cmp     al, '"'
    je      .rk_end
    cmp     ecx, 250
    jae     .rk_lp
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .rk_lp
.rk_end:
    mov     byte [rdi + rcx], 0

    ; Find '{' of this tensor's metadata object
.find_val:
    cmp     rbx, r15
    jae     .done
    cmp     byte [rbx], '{'
    je      .in_obj
    inc     rbx
    jmp     .find_val

.in_obj:
    mov     rbp, rbx                        ; save obj start
    ; Find matching '}' (nesting depth)
    xor     ecx, ecx
.find_obj_end:
    cmp     rbx, r15
    jae     .done
    mov     al, [rbx]
    inc     rbx
    cmp     al, '{'
    jne     .foe_1
    inc     ecx
    jmp     .find_obj_end
.foe_1:
    cmp     al, '}'
    jne     .find_obj_end
    dec     ecx
    jnz     .find_obj_end
    ; rbx now points right after '}' of this entry; [rbp .. rbx) is the object

    ; Classify tensor name
    lea     rdi, [g_name_buf]
    call    classify_tensor
    test    eax, eax
    jz      .next_key                       ; EK_SKIP (e.g. __metadata__)

    push    rax                             ; [rsp+8] kind
    push    rdx                             ; [rsp]   layer_idx

    ; Search inside [rbp .. rbx) for "data_offsets"
    mov     rdi, rbp
.find_off:
    cmp     rdi, rbx
    jae     .no_off
    cmp     byte [rdi], '"'
    jne     .fo_next
    push    rdi
    lea     rsi, [s_data_offsets]
    call    str_startswith
    pop     rdi
    test    rax, rax
    jnz     .got_off
.fo_next:
    inc     rdi
    jmp     .find_off

.got_off:
    ; Scan to '['
    mov     rdi, rax
.find_lb:
    cmp     rdi, rbx
    jae     .no_off
    cmp     byte [rdi], '['
    je      .parse_o0
    inc     rdi
    jmp     .find_lb
.parse_o0:
    inc     rdi
    xor     r8, r8                          ; off_start
.p0_lp:
    movzx   eax, byte [rdi]
    cmp     al, '0'
    jb      .p0_skip
    cmp     al, '9'
    ja      .p0_skip
    imul    r8, r8, 10
    sub     eax, '0'
    add     r8, rax
    inc     rdi
    jmp     .p0_lp
.p0_skip:
    cmp     al, ','
    je      .parse_o1
    inc     rdi
    jmp     .p0_lp
.parse_o1:
    inc     rdi
    xor     r9, r9                          ; off_end
.p1_ws:
    movzx   eax, byte [rdi]
    cmp     al, '0'
    jae     .p1_lp
    inc     rdi
    jmp     .p1_ws
.p1_lp:
    movzx   eax, byte [rdi]
    cmp     al, '0'
    jb      .p1_done
    cmp     al, '9'
    ja      .p1_done
    imul    r9, r9, 10
    sub     eax, '0'
    add     r9, rax
    inc     rdi
    jmp     .p1_lp
.p1_done:
    sub     r9, r8                          ; nbytes = off_end - off_start
    lea     rdx, [r15 + r8]                 ; data_ptr = data_base + off_start
    mov     rcx, r9                         ; nbytes
    pop     rsi                             ; layer_idx
    pop     rdi                             ; kind
    call    dispatch_tensor
    jmp     .next_key

.no_off:
    add     rsp, 16
    jmp     .next_key

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; --- ergo_load_model(rdi=dir_path) -> rax (0 ok, <0 err) ---
ergo_load_model:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; dir_path

    ; Initialize per-layer metadata (is_dense, is_full_attn) across all 4 GPUs
    xor     ebx, ebx
.meta_gpu:
    xor     r13d, r13d
.meta_lay:
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    xor     ecx, ecx
    cmp     r13d, 0
    sete    cl
    mov     [rax + ErgoLayer.is_dense], ecx
    mov     edx, r13d
    inc     edx
    and     edx, 3
    xor     ecx, ecx
    test    edx, edx
    setz    cl                              ; (il + 1) % 4 == 0 -> global NoPE
    mov     [rax + ErgoLayer.is_full_attn], ecx
    inc     r13d
    cmp     r13d, ERGO_N_LAYER
    jl      .meta_lay
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .meta_gpu

    ; Spawn 3 background PCIe H2D worker threads for 4-GPU parallel shard loading
    call    spawn_workers

    ; Loop shards 1..65
    mov     r13d, 1
.shard_lp:
    ; Build "<dir>/model-000XX-of-00065.safetensors" in g_path_buf
    lea     rdi, [g_path_buf]
    mov     rsi, r12
.cp_dir:
    mov     al, [rsi]
    test    al, al
    jz      .cp_pfx
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .cp_dir
.cp_pfx:
    lea     rsi, [s_model_pfx]
.cp_p2:
    mov     al, [rsi]
    test    al, al
    jz      .cp_num
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .cp_p2
.cp_num:
    ; 5-digit zero-padded r13d (1..65)
    mov     byte [rdi],   '0'
    mov     byte [rdi+1], '0'
    mov     byte [rdi+2], '0'
    mov     eax, r13d
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rdi+3], al
    mov     [rdi+4], dl
    add     rdi, 5
    lea     rsi, [s_model_sfx]
.cp_sfx:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rdi
    inc     rsi
    test    al, al
    jnz     .cp_sfx

    ; openat(AT_FDCWD, g_path_buf, O_RDONLY, 0)
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [g_path_buf]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .open_fail
    mov     r14, rax                        ; fd

    ; fstat(fd, g_stat_buf)
    mov     eax, SYS_fstat
    mov     rdi, r14
    lea     rsi, [g_stat_buf]
    syscall
    mov     r15, [g_stat_buf + STAT_ST_SIZE_OFF]

    ; mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r15
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r14
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .open_fail
    mov     rbp, rax                        ; base_ptr

    ; close(fd) (mmap keeps file backing alive)
    mov     eax, SYS_close
    mov     rdi, r14
    syscall

    ; Parse and load shard tensors
    mov     rdi, rbp
    mov     rsi, r15
    call    parse_shard

    ; Keep shard 1 mapped for tok_embeddings; unmap shards 2..65
    cmp     r13d, 1
    jne     .do_unmap
    mov     [g_shard1_base], rbp
    mov     [g_shard1_size], r15
    jmp     .log_prog
.do_unmap:
    mov     eax, SYS_munmap
    mov     rdi, rbp
    mov     rsi, r15
    syscall

.log_prog:
    ; Print progress every 8 shards and at 1 & 65
    cmp     r13d, 1
    je      .do_log
    cmp     r13d, 65
    je      .do_log
    mov     eax, r13d
    and     eax, 7
    jnz     .next_shard
.do_log:
    lea     rdi, [msg_shard]
    call    write_str
    mov     edi, r13d
    call    write_u64
    lea     rdi, [msg_of65]
    call    write_str

.next_shard:
    inc     r13d
    cmp     r13d, 65
    jle     .shard_lp

    call    stop_workers
    xor     eax, eax
    jmp     .ret

.open_fail:
    call    stop_workers
    lea     rdi, [msg_open_err]
    call    write_str
    lea     rdi, [g_path_buf]
    call    write_str
    lea     rdi, [msg_nl]
    call    write_str
    mov     rax, -1

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
