; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/minimax_m31/minimax_main.asm
; Zero-libc Static ELF64 TP4/EP4 or TP8/EP8 Inference Engine for MiniMax M3.1 Flash
;
; CLI:
;   minimax_m31_kfd --model-dir <dir> [--prompt-ids <id,id,...>]
;                   [--max-tokens <N>] [--dry-run] [--repeat <N>] [--timings]
;                   [--serve <loopback-port>]
;                   [--dump-hidden] (rank-0 residuals to fd 3 on first pass)
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "minimax_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_enqueue_nobar_norel
extern kfd_mgpu_ib_alloc
extern kfd_mgpu_ib_begin
extern kfd_mgpu_ib_end
extern kfd_mgpu_enqueue_ib
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini

extern serve_c1
global forward_one_token, g_n_prompt, g_decode_steps, g_durations
extern st_load_model_dir
extern st_get_layer
extern st_print_stats
extern g_embed_tokens_vram
extern g_final_norm
extern g_lm_head
extern g_st_dry_run

%define SYS_clock_gettime       228
%define CLOCK_MONOTONIC         1
%define SYS_exit_group          231

%define N_GPUS                  MM_TP_SIZE
%define KSLOT_SIZE              0x1000          ; 4096 B per kernel slot
%define N_KERNELS               17
%define KCODE_TOTAL             (N_KERNELS * KSLOT_SIZE)
%define KCODE_ALLOC             (KCODE_TOTAL + 4096) ; +4096 B executable guard pad!

; Kernel slot IDs
%define KID_EMBED               0
%define KID_RMSNORM             1
%define KID_GEMV_MXFP8          2
%define KID_GEMV_MXFP4          3
%define KID_GEMV_BF16           4
%define KID_GEMV_F32            5
%define KID_QK_ROPE_KV          6
%define KID_GQA_DECODE          7
%define KID_SWIGLUOAI           8
%define KID_ROUTER_TOPK4        9
%define KID_ALLREDUCE_RES       10
%define KID_ARGMAX              11
%define KID_MLP_GU_MXFP8        12
%define KID_MOE_GU_MXFP4        13
%define KID_MOE_DN_MXFP4        14
%define KID_LAMPORT_AR_RES      15
%define KID_GQA_MERGE           16

; Per-GPU activation scratch sizes (F32)
%define SZ_HIDDEN               (MM_HIDDEN * 4)             ; 24576 B
%define SZ_Q                    (MM_Q_DIM_PER_GPU * 4)
%define SZ_KV                   (MM_KV_DIM_PER_GPU * 4)     ; 512 B
%define SZ_INTER                (MM_MOE_INTER * 4)          ; 12288 B (covers 1536, 384, 3072)
%define SZ_ROUTER_LOGITS        (MM_N_EXPERT * 4)           ; 512 B
%define SZ_LM_LOGITS            (MM_VOCAB_PER_GPU * 4)
%define SZ_KV_CACHE_LAYER       (MM_MAX_SEQ * MM_KV_PER_GPU * MM_HEAD_DIM * 4) ; 1 MiB
%define SZ_MOE_ACT              (MM_N_EXPERT_USED * MM_MOE_INTER * 4) ; 49152 B
%define SZ_LAMPORT_SLOT         (N_GPUS * SZ_HIDDEN)
%define SZ_LAMPORT_INBOX        (3 * SZ_LAMPORT_SLOT)
%define SZ_KARG_RING            (512 * 1024)                ; 512 KiB per GPU
%define SZ_IB_BUF               (128 * 1024)                ; 128 KiB per GPU (2048 pkts)
%define N_POS_PATCHES           (N_GPUS * MM_N_LAYER)
%define AQL_DWORDS              16
%define HEAD_DWORDS             (3 * AQL_DWORDS) ; final norm, LM head, argmax
%if (MM_N_LAYER * 2) % 3 != 0
    %error "Lamport slot rotation must wrap between tokens"
%endif

%define MAX_PROMPT              512
%define MAX_GEN                 256

section .rodata
align 64
kbin_embed:         incbin "k_embed_bf16.bin"
kbin_embed_end:
align 64
kbin_rmsnorm:       incbin "k_rmsnorm_gemma.bin"
kbin_rmsnorm_end:
align 64
kbin_mxfp8:         incbin "k_gemv_mxfp8.bin"
kbin_mxfp8_end:
align 64
kbin_mxfp4:         incbin "k_gemv_mxfp4.bin"
kbin_mxfp4_end:
align 64
kbin_bf16:          incbin "k_gemv_bf16.bin"
kbin_bf16_end:
align 64
kbin_f32:           incbin "k_gemv_f32.bin"
kbin_f32_end:
align 64
kbin_qkrope:        incbin "k_qk_norm_rope_kv.bin"
kbin_qkrope_end:
align 64
kbin_gqa:           incbin "k_gqa_decode.bin"
kbin_gqa_end:
align 64
kbin_swiglu:        incbin "k_swigluoai.bin"
kbin_swiglu_end:
align 64
kbin_router:        incbin "k_router_topk4.bin"
kbin_router_end:
align 64
kbin_ar:            incbin "k_allreduce_8gpu_res.bin"
kbin_ar_end:
align 64
kbin_argmax:        incbin "k_argmax_f32.bin"
kbin_argmax_end:
align 64
kbin_mlp_gu:        incbin "k_mlp_gu_swigluoai_mxfp8.bin"
kbin_mlp_gu_end:
align 64
kbin_moe_gu:        incbin "k_moe_gu_swigluoai_mxfp4.bin"
kbin_moe_gu_end:
align 64
kbin_moe_dn:        incbin "k_moe_dn_accum_mxfp4.bin"
kbin_moe_dn_end:
align 64
kbin_lamport_ar:    incbin "k_lamport_ar_8gpu_res.bin"
kbin_lamport_ar_end:
align 64
kbin_merge:         incbin "k_gqa_merge.bin"
kbin_merge_end:

align 8
kbin_ptrs:
    dq kbin_embed, kbin_rmsnorm, kbin_mxfp8, kbin_mxfp4
    dq kbin_bf16, kbin_f32, kbin_qkrope, kbin_gqa
    dq kbin_swiglu, kbin_router, kbin_ar, kbin_argmax
    dq kbin_mlp_gu, kbin_moe_gu, kbin_moe_dn, kbin_lamport_ar
    dq kbin_merge
kbin_lens:
    dq kbin_embed_end - kbin_embed
    dq kbin_rmsnorm_end - kbin_rmsnorm
    dq kbin_mxfp8_end - kbin_mxfp8
    dq kbin_mxfp4_end - kbin_mxfp4
    dq kbin_bf16_end - kbin_bf16
    dq kbin_f32_end - kbin_f32
    dq kbin_qkrope_end - kbin_qkrope
    dq kbin_gqa_end - kbin_gqa
    dq kbin_swiglu_end - kbin_swiglu
    dq kbin_router_end - kbin_router
    dq kbin_ar_end - kbin_ar
    dq kbin_argmax_end - kbin_argmax
    dq kbin_mlp_gu_end - kbin_mlp_gu
    dq kbin_moe_gu_end - kbin_moe_gu
    dq kbin_moe_dn_end - kbin_moe_dn
    dq kbin_lamport_ar_end - kbin_lamport_ar
    dq kbin_merge_end - kbin_merge

s_arg_model:        db '--model-dir',0
s_arg_prompt:       db '--prompt-ids',0
s_arg_maxtok:       db '--max-tokens',0
s_arg_repeat:       db '--repeat',0
s_arg_serve:        db '--serve',0
s_arg_time:         db '--timings',0
s_times:            db '[minimax-m31] phase_ns attention shared_router routed debug_residual head',0
s_arg_dump:         db '--dump-hidden',0
s_arg_dry:          db '--dry-run',0
s_def_model:        db '/mnt/model/MiniMax-M3.1-Flash-Quark-MXFP4',0

%ifdef MM_SPX_TP4
s_banner:           db '[minimax-m31] gfx1250 SPX TP4/EP4',10,0
%else
s_banner:           db '[minimax-m31] gfx1250 DPX TP8/EP8',10,0
%endif
s_err_kfd:          db '[minimax-m31] FATAL: kfd_mgpu_init failed',10,0
s_err_st:           db '[minimax-m31] FATAL: safetensors load failed',10,0
s_err_alloc:        db '[minimax-m31] FATAL: VRAM/GTT alloc failed',10,0
s_err_replay:       db '[minimax-m31] FATAL: invalid replay stream or residual dump failed',10,0
s_err_sync:         db '[minimax-m31] FATAL: GPU sync timeout',10,0
s_tok_pre:          db '[minimax-m31] generated_ids:',0
s_sp:               db ' ',0
s_nl:               db 10,0
s_perf1:            db '[minimax-m31] decode_steps=',0
s_perf2:            db ' elapsed_ms=',0
s_perf3:            db ' us_per_tok=',0
s_dry_ok:           db '[minimax-m31] dry-run complete',10,0

section .bss
alignb 8
g_port:             resq 1
g_decode_steps:     resq 1
g_repeat:           resq 1
g_timing:           resq 1
g_time_start:       resq 1
g_time_now:         resq 2
g_durations:        resq 5
g_dump_hidden:      resq 1
g_model_dir:        resq 1
g_max_tokens:       resd 1
g_n_prompt:         resd 1
g_prompt_ids:       resd MAX_PROMPT
g_gen_ids:          resd MAX_GEN

g_kcode_va:         resq 1
g_karg_base:        resq N_GPUS
g_karg_cur:         resq N_GPUS

; Per-GPU activation buffers (VRAM)
g_hidden:           resq N_GPUS
g_normed:           resq N_GPUS
g_q_buf:            resq N_GPUS
g_k_buf:            resq N_GPUS
g_v_buf:            resq N_GPUS
g_attn_out:         resq N_GPUS
%ifdef MM_SPX_TP4
g_partials:         resq N_GPUS
g_patch_grid:       resq N_POS_PATCHES
%endif
g_ib_va:            resq N_GPUS
g_ib_dw:            resd 1
g_last_splits:      resd 1
g_patch_tok:        resq N_GPUS
g_patch_rope:       resq N_POS_PATCHES
g_patch_gqa:        resq N_POS_PATCHES
g_moe_act:          resq N_GPUS
g_lamport_inbox:    resq N_GPUS
g_act_buf:          resq N_GPUS
g_router_logits:    resq N_GPUS
g_lm_logits:        resq N_GPUS

g_p_attn:           resq N_GPUS
g_p_ffn:            resq N_GPUS
g_local_ids:        resq N_GPUS
g_local_w:          resq N_GPUS
; Coherent host memory for the final readback.
g_argmax_val:       resq N_GPUS
g_argmax_idx:       resq N_GPUS

g_ts0:              resq 2
g_ts1:              resq 2
g_numbuf:           resb 32

section .text
global _start

; --- Tiny string/IO helpers ---
str_eq:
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

write_cstr:
    push rdi
    xor edx,edx
.ln:
    cmp byte [rdi+rdx],0
    je .go
    inc rdx
    jmp .ln
.go:
    pop rsi
    mov eax,SYS_write
    mov edi,1
    syscall
    ret

write_u64:
    lea rsi,[g_numbuf + 31]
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
    jmp write_cstr

parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    cmp eax,MM_VOCAB
    jae parse_prompt_csv.bad
    inc rdi
    jmp .lp
.done:
    ret

; Parse comma-separated prompt IDs from rdi
parse_prompt_csv:
    xor r9d,r9d
    lea r8,[g_prompt_ids]
.lp:
    mov al,[rdi]
    test al,al
    jz .done
    cmp al,','
    jne .num
    test r9d,r9d
    jz .bad
    inc rdi
    mov al,[rdi]
    jmp .num
.num:
    cmp r9d,MAX_PROMPT
    jge .bad
    cmp al,'0'
    jb .bad
    cmp al,'9'
    ja .bad
    call parse_u32
    mov [r8 + r9*4],eax
    inc r9d
    jmp .lp
.done:
    test r9d,r9d
    jnz .store
.bad:
    mov edi,64
    mov eax,SYS_exit_group
    syscall
.store:
    mov [g_n_prompt],r9d
    ret

; Reset per-GPU kernarg cursors
karg_reset_all:
    xor ecx,ecx
.lp:
    lea rax,[g_karg_base]
    mov rdx,[rax + rcx*8]
    lea rax,[g_karg_cur]
    mov [rax + rcx*8],rdx
    inc ecx
    cmp ecx,N_GPUS
    jl .lp
    ret

; karg_alloc(edi=gpu, esi=bytes) -> rax = 64B-aligned VA
karg_alloc:
    lea rcx,[g_karg_cur]
    mov rax,[rcx + rdi*8]
    add esi,63
    and esi,~63
    mov rdx,rax
    add rdx,rsi
    lea r8,[g_karg_base]
    mov r8,[r8 + rdi*8]
    add r8,SZ_KARG_RING
    cmp rdx,r8
    ja replay_error
    mov [rcx + rdi*8],rdx
    ret

; kdesc_va(edi=kid) -> rax = g_kcode_va + kid * KSLOT_SIZE
kdesc_va:
    mov eax,edi
    shl eax,12
    add rax,[g_kcode_va]
    ret

; Optional diagnostic replay splits the stream at phase boundaries.
%macro TIME_MARK 1
    cmp byte [g_timing],0
    je %%skip
    cmp dword [g_decode_steps],0
    je %%skip
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_time_now]
    mov eax,SYS_clock_gettime
    syscall
    imul rax,[g_time_now],1000000000
    add rax,[g_time_now+8]
%if %1 >= 0
    mov rdx,rax
    sub rdx,[g_time_start]
    add [g_durations + 8*%1],rdx
%endif
    mov [g_time_start],rax
%%skip:
%endmacro

; emit_lamport_ar_safe(edi=gpu, rsi=in_local_va, edx=call_idx)
; Enqueues k_lamport_ar_8gpu_res: g_hidden[gpu] += sum_r in_local_r
; ============================================================================
emit_lamport_ar_safe:
    push rbx
    push rbp
    push r12
    push r13
    mov ebx,edi                 ; gpu
    mov r12,rsi                 ; in_local_va
    mov r13d,edx                ; call_idx

    mov edi,ebx
    mov esi,128
    call karg_alloc
    mov rbp,rax                 ; rbp = kernarg

    lea rcx,[g_hidden]
    mov r8,[rcx + rbx*8]
    mov [rbp + 0x00],r8         ; out_f32 = hidden
    mov [rbp + 0x08],r8         ; res_f32 = hidden
    mov [rbp + 0x10],r12        ; in_local_f32

    lea rcx,[g_lamport_inbox]
    xor r9d,r9d
.cp_ibx:
    mov r8,[rcx + r9*8]
    mov [rbp + 0x18 + r9*8],r8
    inc r9d
    cmp r9d,N_GPUS
    jl .cp_ibx

    mov dword [rbp + 0x58],MM_HIDDEN
    mov [rbp + 0x5C],ebx        ; my_rank

    mov eax,r13d
    xor edx,edx
    mov ecx,3
    div ecx                     ; edx = cur_slot (0..2)
    imul eax,edx,SZ_LAMPORT_SLOT
    mov [rbp + 0x60],eax        ; cur_slot_bytes
    lea eax,[edx + 2]
    cmp eax,3
    jl .clr_ok
    sub eax,3
.clr_ok:
    imul eax,eax,SZ_LAMPORT_SLOT
    mov [rbp + 0x64],eax        ; clr_slot_bytes

    mov edi,KID_LAMPORT_AR_RES
    call kdesc_va
    mov rsi,rax
    mov rdx,rbp
    mov edi,ebx
    mov ecx,((MM_HIDDEN / 256) * 64)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; record_step_ib()
; Records the entire 60-layer + embed + lm_head + argmax AQL stream once per GPU.
; ============================================================================
record_step_ib:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    call karg_reset_all

    xor ebx,ebx                 ; ebx = gpu
.gpu_lp:
    mov edi,ebx
    lea rcx,[g_ib_va]
    mov rsi,[rcx + rbx*8]
    mov edx,SZ_IB_BUF
    call kfd_mgpu_ib_begin

    ; 1. Embedding lookup (first packet -> auto-upgraded to SYS by kfd_mgpu_enqueue!)
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_hidden]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_embed_tokens_vram]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    mov dword [rdx + 0x10],0    ; patched per step!
    mov dword [rdx + 0x14],MM_HIDDEN
    lea r8,[rdx + 0x10]
    lea rcx,[g_patch_tok]
    mov [rcx + rbx*8],r8
    mov edi,KID_EMBED
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_HIDDEN / 4)
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    ; 2. 60 Transformer Layers
    xor r12d,r12d               ; r12d = layer (0..59)
    xor r15d,r15d               ; r15d = ar_call_idx (0..119)
.layer_lp:
    cmp r12d,MM_N_LAYER
    jge .layers_done

    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov r13,rax                 ; MiniMaxLayer*

    ; --- 2a. Input GemmaRMSNorm ---
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_hidden]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.input_layernorm]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_HIDDEN
    mov dword [rdx + 0x1C],MM_RMS_EPS_F32
    mov edi,KID_RMSNORM
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,256
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue_norel

%ifdef MM_SPX_TP4
    ; One dispatch for Q/K/V. Descriptors share the normalized input.
    ; First record is a standard GEMV, subsequent records are 32B each.
    %macro PROJECTION 4
        lea rcx,[%2]
        mov r8,[rcx + rbx*8]
        mov [rdx + %1],r8
        mov r8,[r13 + MiniMaxLayer.%3 %+ _w]
        mov [rdx + %1 + 8],r8
        mov r8,[r13 + MiniMaxLayer.%3 %+ _s]
        mov [rdx + %1 + 16],r8
        %if %1 == 0
            lea rcx,[g_normed]
            mov r8,[rcx + rbx*8]
            mov [rdx + 24],r8
            mov dword [rdx + 32],%4
            mov dword [rdx + 36],MM_HIDDEN
            mov qword [rdx + 40],0
        %else
            mov dword [rdx + %1 + 24],%4
        %endif
    %endmacro
    mov edi,ebx
    mov esi,128
    call karg_alloc
    mov rdx,rax
    PROJECTION  0, g_q_buf, q_proj, MM_Q_DIM_PER_GPU
    PROJECTION 48, g_k_buf, k_proj, MM_KV_DIM_PER_GPU
    PROJECTION 80, g_v_buf, v_proj, MM_KV_DIM_PER_GPU
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,((MM_Q_DIM_PER_GPU + 2*MM_KV_DIM_PER_GPU)*32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

%else
    ; --- 2b. Q, K, V MXFP8 GEMVs (K & V run concurrently via NOBAR_NOREL!) ---
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_q_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.q_proj_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.q_proj_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],MM_Q_DIM_PER_GPU
    mov dword [rdx + 0x24],MM_HIDDEN
    mov dword [rdx + 0x28],0
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_Q_DIM_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_k_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.k_proj_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.k_proj_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],MM_KV_DIM_PER_GPU
    mov dword [rdx + 0x24],MM_HIDDEN
    mov dword [rdx + 0x28],0
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_KV_DIM_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar_norel

    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_v_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.v_proj_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.v_proj_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],MM_KV_DIM_PER_GPU
    mov dword [rdx + 0x24],MM_HIDDEN
    mov dword [rdx + 0x28],0
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_KV_DIM_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar_norel

%endif
    ; --- 2c. QK GemmaRMSNorm + Partial RoPE + KV Cache Store ---
    mov edi,ebx
    mov esi,128
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_q_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_k_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    lea rcx,[g_v_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov r8,[r13 + MiniMaxLayer.kv_cache_k]
    mov [rdx + 0x18],r8
    mov r8,[r13 + MiniMaxLayer.kv_cache_v]
    mov [rdx + 0x20],r8
    mov r8,[r13 + MiniMaxLayer.q_norm]
    mov [rdx + 0x28],r8
    mov r8,[r13 + MiniMaxLayer.k_norm]
    mov [rdx + 0x30],r8
    mov dword [rdx + 0x38],0    ; pos: patched per step!
    mov dword [rdx + 0x3C],MM_Q_PER_GPU
    mov dword [rdx + 0x40],MM_KV_PER_GPU
    lea r8,[rdx + 0x38]
    imul eax,ebx,MM_N_LAYER
    add eax,r12d
    lea rcx,[g_patch_rope]
    mov [rcx + rax*8],r8
    mov edi,KID_QK_ROPE_KV
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,((MM_Q_PER_GPU + 2*MM_KV_PER_GPU) * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    ; --- 2d. GQA Online-Softmax Decode ---
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_attn_out]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_q_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.kv_cache_k]
    mov [rdx + 0x10],r8
    mov r8,[r13 + MiniMaxLayer.kv_cache_v]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],0    ; pos: patched per step!
    mov dword [rdx + 0x24],MM_Q_PER_GPU
    mov dword [rdx + 0x28],MM_KV_PER_GPU
    ; SPX patches this count as the context changes. DPX keeps one split.
    mov dword [rdx + 0x2C],1
%ifdef MM_SPX_TP4
    lea rcx,[g_partials]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x30],r8
    mov rbp,rdx
%else
    mov qword [rdx + 0x30],0
%endif
    lea r8,[rdx + 0x20]
    imul eax,ebx,MM_N_LAYER
    add eax,r12d
    lea rcx,[g_patch_gqa]
    mov [rcx + rax*8],r8
    mov edi,KID_GQA_DECODE
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_Q_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

%ifdef MM_SPX_TP4
    ; Both packets reference the same patched position, split count and scratch.
    mov rdx,rbp
    mov edi,KID_GQA_MERGE
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_Q_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel
%endif

    ; --- 2e. O proj [MM_HIDDEN, MM_Q_DIM_PER_GPU] -> local VRAM g_p_attn[ebx] ---
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_p_attn]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.o_proj_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.o_proj_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_attn_out]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],MM_HIDDEN
    mov dword [rdx + 0x24],MM_Q_DIM_PER_GPU
    mov dword [rdx + 0x28],0
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_HIDDEN * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    ; --- 2f. Zero-Barrier Lamport AllReduce (Attn) + Residual ---
    mov edi,ebx
    lea rcx,[g_p_attn]
    mov rsi,[rcx + rbx*8]
    mov edx,r15d
    call emit_lamport_ar_safe
    inc r15d

    ; --- 2g. Post-Attention GemmaRMSNorm ---
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_hidden]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.post_attn_layernorm]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_HIDDEN
    mov dword [rdx + 0x1C],MM_RMS_EPS_F32
    mov edi,KID_RMSNORM
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,256
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue_norel

    ; --- 2h. Dense MLP (L0..2) OR Shared Expert + Routed MoE (L3..59) ---
    mov r14d,MM_DENSE_INTER_GPU
    cmp dword [r13 + MiniMaxLayer.is_moe],0
    je .got_inter
    mov r14d,MM_SHARED_INTER_GPU
.got_inter:

    ; Fused MXFP8 Gate + Up + SwiGLU-OAI -> g_act_buf[ebx]
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_act_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.mlp_gate_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.mlp_gate_s]
    mov [rdx + 0x10],r8
    mov r8,[r13 + MiniMaxLayer.mlp_up_w]
    mov [rdx + 0x18],r8
    mov r8,[r13 + MiniMaxLayer.mlp_up_s]
    mov [rdx + 0x20],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x28],r8
    mov [rdx + 0x30],r14d
    mov dword [rdx + 0x34],MM_HIDDEN
    mov edi,KID_MLP_GU_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,r14d
    shl ecx,7                   ; M * 128 (4 waves/WG!)
    mov r8d,128
    mov r9d,32
    call kfd_mgpu_enqueue_norel

    ; If MoE layer: launch Router F32 GEMV concurrently (NOBAR_NOREL) with Shared Gate+Up!
    cmp dword [r13 + MiniMaxLayer.is_moe],0
    je .mlp_down

    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_router_logits]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.router_w]
    mov [rdx + 0x08],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_N_EXPERT
    mov dword [rdx + 0x1C],MM_HIDDEN
    mov edi,KID_GEMV_F32
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_N_EXPERT * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar_norel

.mlp_down:
    ; Dense / Shared Down Proj [6144, r14d] -> local VRAM g_p_ffn[ebx]
    ; (barrier waits for BOTH shared gate+up AND router GEMV!)
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_p_ffn]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.mlp_down_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.mlp_down_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_act_buf]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    mov dword [rdx + 0x20],MM_HIDDEN
    mov [rdx + 0x24],r14d
    mov dword [rdx + 0x28],0
    mov edi,KID_GEMV_MXFP8
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_HIDDEN * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    cmp dword [r13 + MiniMaxLayer.is_moe],0
    je .ffn_ar

    ; Router Top-4 runs concurrently (NOBAR_NOREL) with Shared Down Proj!
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_local_ids]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_local_w]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    lea rcx,[g_router_logits]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov r8,[r13 + MiniMaxLayer.router_bias]
    mov [rdx + 0x18],r8
    mov [rdx + 0x20],ebx
    mov dword [rdx + 0x24],MM_EXPERTS_PER_GPU
    mov dword [rdx + 0x28],MM_ROUTED_SCALE_F32
    mov edi,KID_ROUTER_TOPK4
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar_norel

    ; GPU-Indirect Routed MoE Gate + Up + SwiGLU-OAI (MXFP4, all 4 slots)
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_moe_act]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.exp_w1_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.exp_w1_s]
    mov [rdx + 0x10],r8
    mov r8,[r13 + MiniMaxLayer.exp_w3_w]
    mov [rdx + 0x18],r8
    mov r8,[r13 + MiniMaxLayer.exp_w3_s]
    mov [rdx + 0x20],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x28],r8
    lea rcx,[g_local_ids]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x30],r8
    mov edi,KID_MOE_GU_MXFP4
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_N_EXPERT_USED * 4096 * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    ; GPU-Indirect Routed MoE Down + Weighted Accumulate into g_p_ffn[ebx]
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_p_ffn]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    mov r8,[r13 + MiniMaxLayer.exp_w2_w]
    mov [rdx + 0x08],r8
    mov r8,[r13 + MiniMaxLayer.exp_w2_s]
    mov [rdx + 0x10],r8
    lea rcx,[g_moe_act]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x18],r8
    lea rcx,[g_local_ids]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x20],r8
    lea rcx,[g_local_w]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x28],r8
    mov edi,KID_MOE_DN_MXFP4
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_HIDDEN * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

.ffn_ar:
    ; --- 2i. Zero-Barrier Lamport AllReduce (FFN) + Residual ---
    mov edi,ebx
    lea rcx,[g_p_ffn]
    mov rsi,[rcx + rbx*8]
    mov edx,r15d
    call emit_lamport_ar_safe
    inc r15d

    inc r12d
    jmp .layer_lp

.layers_done:
    ; 3. Final GemmaRMSNorm + LM Head BF16 GEMV + Local Argmax (SYS)
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_hidden]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    lea rcx,[g_final_norm]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_HIDDEN
    mov dword [rdx + 0x1C],MM_RMS_EPS_F32
    mov edi,KID_RMSNORM
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,256
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue_norel

    ; LM head BF16 GEMV [MM_VOCAB_PER_GPU, MM_HIDDEN]
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_lm_logits]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_lm_head]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    lea rcx,[g_normed]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_VOCAB_PER_GPU
    mov dword [rdx + 0x1C],MM_HIDDEN
    mov edi,KID_GEMV_BF16
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,(MM_VOCAB_PER_GPU * 32)
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_norel

    ; Local argmax over the local logits -> SYS release so host sees result!
    mov edi,ebx
    mov esi,64
    call karg_alloc
    mov rdx,rax
    lea rcx,[g_argmax_val]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x00],r8
    lea rcx,[g_argmax_idx]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x08],r8
    lea rcx,[g_lm_logits]
    mov r8,[rcx + rbx*8]
    mov [rdx + 0x10],r8
    mov dword [rdx + 0x18],MM_VOCAB_PER_GPU
    mov eax,ebx
    imul eax,eax,MM_VOCAB_PER_GPU
    mov [rdx + 0x1C],eax
    mov edi,KID_ARGMAX
    call kdesc_va
    mov rsi,rax
    mov edi,ebx
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    ; End IB recording for GPU ebx
    mov edi,ebx
    call kfd_mgpu_ib_end
    ; The runtime stops appending packets at capacity. Reject truncation
    ; and unequal stream lengths before any rank can enter a collective.
    cmp eax,HEAD_DWORDS
    jbe replay_error
    cmp eax,SZ_IB_BUF / 4
    jae replay_error
    test ebx,ebx
    jz .size_ok
    cmp eax,[g_ib_dw]
    jne replay_error
.size_ok:
    mov [g_ib_dw],eax
%ifdef MM_SPX_TP4
    ; Save grid_size_x addresses in the same rank/layer order as g_patch_gqa.
    ; AQL packets are 64 bytes with kernel_object at +32 and grid_size_x at +12.
    lea rcx,[g_ib_va]
    mov rsi,[rcx + rbx*8]
    lea rdi,[rsi + rax*4]
    mov rdx,[g_kcode_va]
    add rdx,KID_GQA_DECODE * KSLOT_SIZE
    imul eax,ebx,MM_N_LAYER
    lea rcx,[g_patch_grid]
    lea rcx,[rcx + rax*8]
    xor eax,eax
.scan:
    cmp [rsi + 32],rdx
    jne .next
    cmp eax,MM_N_LAYER
    jae replay_error
    lea r8,[rsi + 12]
    mov [rcx + rax*8],r8
    inc eax
.next:
    add rsi,64
    cmp rsi,rdi
    jb .scan
    cmp eax,MM_N_LAYER
    jne replay_error
%endif

    inc ebx
    cmp ebx,N_GPUS
    jl .gpu_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; forward_one_token(edi = token_id, esi = pos) -> eax = next_token_id
; Patches token_id & pos, replays full 60-layer IB on all ranks, one host wait.
; ============================================================================
forward_one_token:
    push rbx
    push r15
    push r14
    push r13
    push r12

    ; Patch token_id on all ranks
    lea rcx,[g_patch_tok]
    xor ebx,ebx
.pt_lp:
    mov rax,[rcx + rbx*8]
    mov [rax],edi
    inc ebx
    cmp ebx,N_GPUS
    jl .pt_lp

    ; Patch both QK/RoPE and attention arguments for each layer.
    lea rcx,[g_patch_gqa]
    lea r8,[g_patch_rope]
    xor ebx,ebx
.pp_lp:
    mov rax,[r8 + rbx*8]
    mov [rax],esi
    mov rax,[rcx + rbx*8]
    mov [rax],esi
    inc ebx
    cmp ebx,N_POS_PATCHES
    jb .pp_lp
%ifdef MM_SPX_TP4
    ; Update the recorded grid only at 32-position boundaries or cache jumps.
    mov edx,esi
    shr edx,5
    inc edx
    cmp edx,[g_last_splits]
    je .grid_ready
    mov [g_last_splits],edx
    imul edi,edx,(MM_Q_PER_GPU * 32)
    lea r8,[g_patch_grid]
    xor ebx,ebx
.grid_lp:
    mov rax,[rcx + rbx*8]
    mov [rax + 12],edx          ; splits at kernarg + 0x2c
    mov rax,[r8 + rbx*8]
    mov [rax],edi
    inc ebx
    cmp ebx,N_POS_PATCHES
    jb .grid_lp
.grid_ready:
%endif
    sfence

    ; All ranks have identical packet counts. Omit final norm, head and
    ; argmax for intermediate prompt rows. Each AQL packet is 16 dwords.
    xor r12d,r12d
    mov r14d,[g_ib_dw]
    inc esi
    cmp esi,[g_n_prompt]
    jae .select
    sub r14d,HEAD_DWORDS
.select:
    cmp byte [g_dump_hidden],0
    jne .debug
    cmp byte [g_timing],0
    je .fast
    cmp dword [g_decode_steps],0
    jne .debug
.fast:
    mov r13d,r14d
    call replay_range
    jmp .result
.debug:
    call replay_diagnostic
.result:
    xor eax,eax
    cmp r14d,[g_ib_dw]
    jne .return
    ; Host-side global argmax
    lea rcx,[g_argmax_val]
    lea rdx,[g_argmax_idx]
    mov rax,[rcx]
    movss xmm0,[rax]
    mov rax,[rdx]
    mov r15d,[rax]
    mov ebx,1
.gm_lp:
    mov rax,[rcx + rbx*8]
    movss xmm1,[rax]
    ucomiss xmm1,xmm0
    jbe .gm_nxt
    movaps xmm0,xmm1
    mov rax,[rdx + rbx*8]
    mov r15d,[rax]
.gm_nxt:
    inc ebx
    cmp ebx,N_GPUS
    jl .gm_lp

    mov eax,r15d
.return:
    pop r12
    pop r13
    pop r14
    pop r15
    pop rbx
    ret

; Replay [r12d, r13d) in dwords on all ranks. sync_all appends a system
; barrier and kicks the queues. The normal path calls this once per token.
replay_range:
    xor ebx,ebx
.rank:
    mov edi,ebx
    lea rcx,[g_ib_va]
    mov rsi,[rcx + rbx*8]
    lea rsi,[rsi + r12*4]
    mov edx,r13d
    sub edx,r12d
    call kfd_mgpu_enqueue_ib
    inc ebx
    cmp ebx,N_GPUS
    jb .rank
    mov r12d,r13d
    call kfd_mgpu_sync_all
    test rax,rax
    jnz sync_error
    ret

; Replay the same packets in smaller ranges for optional phase timings
; and layer dumps. Only split before a barrier packet, never inside a
; group of concurrent dispatches. r14d is the end of this token's stream.
replay_diagnostic:
    TIME_MARK -1
    xor r13d,r13d
    xor r15d,r15d               ; two reductions per layer
.scan:
    mov rax,[g_ib_va]
    mov rax,[rax + r13*4 + 32]  ; kernel_object on rank zero
    sub rax,[g_kcode_va]
    cmp eax,KID_MOE_GU_MXFP4 * KSLOT_SIZE
    jne .check_ar
    call replay_range
    TIME_MARK 1
    jmp .advance
.check_ar:
    cmp eax,KID_LAMPORT_AR_RES * KSLOT_SIZE
    jne .advance
    add r13d,AQL_DWORDS
    call replay_range
    inc r15d
    test r15d,1
    jz .ffn
    TIME_MARK 0
    jmp .next
.ffn:
    cmp r15d,2*MM_N_DENSE_LAYERS
    ja .routed
    TIME_MARK 1
    jmp .dump
.routed:
    TIME_MARK 2
.dump:
    cmp byte [g_dump_hidden],0
    je .next
    mov eax,1
    mov edi,3
    mov rsi,[g_hidden]
    mov edx,SZ_HIDDEN
    syscall
    cmp rax,SZ_HIDDEN
    jne replay_error
    TIME_MARK 3
    jmp .next
.advance:
    add r13d,AQL_DWORDS
.next:
    cmp r13d,r14d
    jb .scan
    cmp r12d,r14d
    je .done
    call replay_range
    TIME_MARK 4
.done:
    ret

replay_error:
    lea rdi,[s_err_replay]
    jmp fatal
sync_error:
    lea rdi,[s_err_sync]
fatal:
    call write_cstr
    mov edi,2
    mov eax,SYS_exit_group
    syscall

_start:
    mov r12,[rsp]               ; argc
    lea r13,[rsp+8]             ; argv

    lea rax,[s_def_model]
    mov [g_model_dir],rax
    mov dword [g_repeat],1
    mov dword [g_max_tokens],32
    mov dword [g_n_prompt],1
    mov dword [g_prompt_ids],MM_BOS_ID

    mov ebx,1
.arg_lp:
    cmp rbx,r12
    jge .arg_done
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_model]
    call str_eq
    test eax,eax
    jz .chk_p
    inc rbx
    cmp rbx,r12
    jge .bad_args
    mov rax,[r13 + rbx*8]
    mov [g_model_dir],rax
    jmp .arg_nxt
.chk_p:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_prompt]
    call str_eq
    test eax,eax
    jz .chk_m
    inc rbx
    cmp rbx,r12
    jge .bad_args
    mov rdi,[r13 + rbx*8]
    call parse_prompt_csv
    jmp .arg_nxt
.chk_m:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_maxtok]
    call str_eq
    test eax,eax
    jz .chk_d
    inc rbx
    cmp rbx,r12
    jge .bad_args
    mov rdi,[r13 + rbx*8]
    call parse_u32
    cmp byte [rdi],0
    jne .bad_args
    cmp eax,MAX_GEN
    jbe .set_m
    mov eax,MAX_GEN
.set_m:
    mov [g_max_tokens],eax
    jmp .arg_nxt
.chk_d:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_dry]
    call str_eq
    test eax,eax
    jz .chk_dump
    mov dword [g_st_dry_run],1
    jmp .arg_nxt
.chk_dump:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_dump]
    call str_eq
    test eax,eax
    jz .chk_time
    mov byte [g_dump_hidden],1
    jmp .arg_nxt
.chk_time:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_time]
    call str_eq
    test eax,eax
    jz .chk_repeat
    mov byte [g_timing],1
    jmp .arg_nxt
.chk_repeat:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_serve]
    call str_eq
    test eax,eax
    jz .repeat_flag
    inc rbx
    cmp rbx,r12
    jae .bad_args
    mov rdi,[r13 + rbx*8]
    call parse_u32
    cmp byte [rdi],0
    jne .bad_args
    test eax,eax
    jz .bad_args
    cmp eax,65535
    ja .bad_args
    mov [g_port],eax
    jmp .arg_nxt
.repeat_flag:
    mov rdi,[r13 + rbx*8]
    lea rsi,[s_arg_repeat]
    call str_eq
    test eax,eax
    jz .bad_args
    inc rbx
    cmp rbx,r12
    jae .bad_args
    mov rdi,[r13 + rbx*8]
    call parse_u32
    cmp byte [rdi],0
    jne .bad_args
    test eax,eax
    jz .bad_args
    mov [g_repeat],eax
.arg_nxt:
    inc rbx
    jmp .arg_lp
.bad_args:
    mov edi,64
    jmp .exit
.arg_done:
    cmp dword [g_port],0
    je .args_ok
    cmp byte [g_dump_hidden],0
    jne .bad_args
    cmp dword [g_repeat],1
    jne .bad_args
.args_ok:

    lea rdi,[s_banner]
    call write_cstr

    cmp dword [g_st_dry_run],0
    jne .load_weights

    ; Init GPUs
    mov edi,N_GPUS
    call kfd_mgpu_init
    test rax,rax
    jz .kfd_ok
    lea rdi,[s_err_kfd]
    call write_cstr
    mov edi,1
    jmp .exit
.kfd_ok:

    ; Upload GPU kernels into shared coherent exec GTT (+4096 B guard pad)
    mov rdi,KCODE_ALLOC
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .alloc_err
    mov [g_kcode_va],rax

    xor ebx,ebx
.kcp_lp:
    mov rdi,[g_kcode_va]
    mov eax,ebx
    shl eax,12
    add rdi,rax
    lea rdx,[kbin_ptrs]
    mov rsi,[rdx + rbx*8]
    lea rdx,[kbin_lens]
    mov rcx,[rdx + rbx*8]
    rep movsb
    inc ebx
    cmp ebx,N_KERNELS
    jl .kcp_lp

    ; Allocate per-GPU scratch and shared buffers
    xor ebx,ebx
.buf_lp:
    %macro ALLOC_VRAM 2
    mov edi,ebx
    mov rsi,%2
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .alloc_err
    lea rcx,[%1]
    mov [rcx + rbx*8],rax
    %endmacro

    %macro ALLOC_SH 2
    mov rdi,%2
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .alloc_err
    lea rcx,[%1]
    mov [rcx + rbx*8],rax
    %endmacro

    ALLOC_VRAM g_hidden,        SZ_HIDDEN
    ALLOC_VRAM g_normed,        SZ_HIDDEN
    ALLOC_VRAM g_q_buf,         SZ_Q
    ALLOC_VRAM g_k_buf,         SZ_KV
    ALLOC_VRAM g_v_buf,         SZ_KV
    ALLOC_VRAM g_attn_out,      SZ_Q
%ifdef MM_SPX_TP4
    ALLOC_VRAM g_partials,      (528 * MM_Q_PER_GPU * ((MM_MAX_SEQ + 31) / 32))
%endif
    ALLOC_VRAM g_act_buf,       SZ_INTER
    ALLOC_VRAM g_moe_act,       SZ_MOE_ACT
    ALLOC_VRAM g_router_logits, SZ_ROUTER_LOGITS
    ALLOC_VRAM g_lm_logits,     SZ_LM_LOGITS
    ALLOC_VRAM g_p_attn,        SZ_HIDDEN
    ALLOC_VRAM g_p_ffn,         SZ_HIDDEN
    ALLOC_VRAM g_local_ids,     64
    ALLOC_VRAM g_local_w,       64

    ; Allocate XGMI P2P VRAM Lamport inbox and pre-fill with SENT = 0x80000000 (-0.0f)
    mov edi,ebx
    mov rsi,SZ_LAMPORT_INBOX
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .alloc_err
    lea rcx,[g_lamport_inbox]
    mov [rcx + rbx*8],rax
    mov rdi,rax
    mov eax,0x80000000
    mov ecx,(SZ_LAMPORT_INBOX / 4)
    rep stosd

    ; Allocate per-GPU AQL IB replay buffer
    mov edi,ebx
    mov rsi,SZ_IB_BUF
    call kfd_mgpu_ib_alloc
    test rax,rax
    jz .alloc_err
    lea rcx,[g_ib_va]
    mov [rcx + rbx*8],rax

    ; The GPU fetches these arguments for every dispatch. Only token,
    ; position and split counts are patched by the host between replays.
    ALLOC_VRAM g_karg_base,     SZ_KARG_RING
    ALLOC_SH   g_argmax_val,    64
    ALLOC_SH   g_argmax_idx,    64

    ; Allocate 60-layer KV caches on GPU ebx
    xor r14d,r14d
.kv_lp:
    mov edi,ebx
    mov esi,r14d
    call st_get_layer
    mov r15,rax
    mov edi,ebx
    mov rsi,SZ_KV_CACHE_LAYER
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .alloc_err
    mov [r15 + MiniMaxLayer.kv_cache_k],rax
    mov edi,ebx
    mov rsi,SZ_KV_CACHE_LAYER
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .alloc_err
    mov [r15 + MiniMaxLayer.kv_cache_v],rax
    inc r14d
    cmp r14d,MM_N_LAYER
    jl .kv_lp

    inc ebx
    cmp ebx,N_GPUS
    jl .buf_lp
    sfence

.load_weights:
    mov rdi,[g_model_dir]
    mov esi,N_GPUS
    mov edx,MM_N_SHARDS
    call st_load_model_dir
    test rax,rax
    jns .st_ok
    lea rdi,[s_err_st]
    call write_cstr
    mov edi,1
    jmp .exit_fini
.st_ok:
    call st_print_stats
    cmp dword [g_st_dry_run],0
    je .prep_decode
    lea rdi,[s_dry_ok]
    call write_cstr
    xor edi,edi
    jmp .exit

.prep_decode:
    call record_step_ib
    mov edi,[g_port]
    test edi,edi
    jz .run_decode
    mov esi,MM_MAX_SEQ
    mov edx,MM_VOCAB
    mov ecx,MM_EOS_ID
    call serve_c1
    mov edi,eax
    jmp .exit_fini
.run_decode:
    ; Prefill from position zero overwrites every KV entry read on each pass.
    mov dword [g_decode_steps],0
    lea rdi,[g_durations]
    xor eax,eax
    mov ecx,5
    rep stosq
    ; Prefill prompt tokens 0..n_prompt-1
    xor r14d,r14d               ; pos = 0
    xor r15d,r15d               ; next_tok
.pf_lp:
    cmp r14d,[g_n_prompt]
    jge .pf_done
    lea rcx,[g_prompt_ids]
    mov edi,[rcx + r14*4]
    mov esi,r14d
    call forward_one_token
    mov r15d,eax
    inc r14d
    jmp .pf_lp
.pf_done:

    ; Time only forward passes after the first token produced by prefill
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_ts0]
    mov eax,SYS_clock_gettime
    syscall

    xor ebx,ebx
.dec_lp:
    cmp ebx,[g_max_tokens]
    jge .dec_done
    lea rcx,[g_gen_ids]
    mov [rcx + rbx*4],r15d
    inc ebx
    cmp ebx,[g_max_tokens]
    jae .dec_done
    cmp r15d,MM_EOS_ID
    je .dec_done
    inc dword [g_decode_steps]
    mov edi,r15d
    mov esi,r14d
    call forward_one_token
    mov r15d,eax
    inc r14d
    jmp .dec_lp
.dec_done:
    mov r12d,ebx                ; generated count

    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_ts1]
    mov eax,SYS_clock_gettime
    syscall

    cmp byte [g_timing],0
    je .no_times
    lea rdi,[s_times]
    call write_cstr
    xor ebx,ebx
.print_times:
    lea rdi,[s_sp]
    call write_cstr
    lea rcx,[g_durations]
    mov rdi,[rcx+rbx*8]
    call write_u64
    inc ebx
    cmp ebx,5
    jb .print_times
    lea rdi,[s_nl]
    call write_cstr
.no_times:
    ; Print generated token IDs
    lea rdi,[s_tok_pre]
    call write_cstr
    xor ebx,ebx
.pr_lp:
    cmp ebx,r12d
    jge .pr_done
    lea rdi,[s_sp]
    call write_cstr
    lea rcx,[g_gen_ids]
    mov edi,[rcx + rbx*4]
    call write_u64
    inc ebx
    jmp .pr_lp
.pr_done:
    lea rdi,[s_nl]
    call write_cstr

    ; Elapsed ns -> ms & per-token latency
    mov rax,[g_ts1]
    sub rax,[g_ts0]
    imul rax,rax,1000000000
    add rax,[g_ts1+8]
    sub rax,[g_ts0+8]
    mov r13,rax                 ; elapsed_ns

    lea rdi,[s_perf1]
    call write_cstr
    mov edi,[g_decode_steps]
    call write_u64
    lea rdi,[s_perf2]
    call write_cstr
    mov rax,r13
    xor edx,edx
    mov rcx,1000000
    div rcx
    mov rdi,rax
    call write_u64
    lea rdi,[s_perf3]
    call write_cstr
    mov rax,r13
    xor edx,edx
    mov rcx,1000
    div rcx                     ; elapsed_us
    mov ecx,[g_decode_steps]
    test ecx,ecx
    jz .zero_tok
    xor edx,edx
    div rcx
    jmp .duration_done
.zero_tok:
    xor eax,eax
.duration_done:
    mov rdi,rax
    call write_u64
    lea rdi,[s_nl]
    call write_cstr

    mov byte [g_dump_hidden],0
    dec dword [g_repeat]
    jnz .run_decode
    xor edi,edi
.exit_fini:
    push rdi
    call kfd_mgpu_fini
    pop rdi
.exit:
    mov eax,SYS_exit_group
    syscall

.alloc_err:
    lea rdi,[s_err_alloc]
    call write_cstr
    mov edi,1
    jmp .exit_fini
