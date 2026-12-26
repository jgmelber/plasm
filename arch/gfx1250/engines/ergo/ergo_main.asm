; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/ergo_main.asm
; Zero-libc 4x gfx1250 SPX TP4/EP4 Zero-Host-Sync Runner for Amazon Ergo (1.1T MXFP4)
;
; Phase 3b Zero-Host-Sync Architecture (1 single kfd_mgpu_sync_all per token!):
;   - 1-launch B=1 BF16 2-Row GEMV with fused relu2+BF16 epilogue (k_ergo_gemv_bf16)
;   - 4-in-1 fused post_norm + spherical residual blend + next_norm + BF16 (k_ergo_blend_norm)
;   - GPU-Indirect parallel hardware OCP MXFP4 WMMA MoE (ZERO host sync after router!)
;   - 1-Hop Zero-Host-Sync 4-GPU FP32 Lamport AllReduce (k_ergo_lamport_ar_4gpu)
;   - 4-thread parallel SSE2 64B PCIe H2D shard loader
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "ergo_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini

extern ergo_load_model
extern ergo_get_layer
extern g_ergo_output_w
extern g_ergo_final_norm
extern g_ergo_embed_host
extern g_ergo_vram_per_gpu

%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define ERGO_MAX_SEQ        2048
%define ERGO_MAX_PROMPT     256

; Embedded kernel IDs (16 total)
%define KID_RMSNORM         0
%define KID_BLEND_NORM      1
%define KID_GEMV_BF16       2
%define KID_QK_ROPE_KV      3
%define KID_GQA_DECODE      4
%define KID_ROUTER          5
%define KID_EXP_NORM_ACC    6
%define KID_LM_ARGMAX       7
%define KID_INIT_RES        8
%define KID_LAMP_AR_4GPU    9
%define KID_FILL_U32        10
%define KID_MOE_WMMA_IND    11
%define KID_MOE_Q4_IND      12
%define KID_MOE_NORM_RED    13
%define KID_QUANT_MXFP4     14
%define KID_F32_TO_BF16     15
%define KID_COUNT           16

global _start

section .rodata
msg_banner:     db '[ERGO] Amazon Ergo 1.1T-A55B MXFP4 4x gfx1250 SPX TP4/EP4 (Phase 3b Zero-Sync)',10,0
msg_init_ok:    db '[ERGO] 4x SPX KFD + 16 kernels initialized',10,0
msg_init_err:   db '[ERGO] ERR: kfd_mgpu_init(4) failed',10,0
msg_load_ok:    db '[ERGO] All 65 shards loaded! Precomputing ErgoResidual + Lamport inboxes...',10,0
msg_ready:      db '[ERGO] Ready! Running prefill + zero-host-sync greedy decode...',10,0
msg_tok_pfx:    db 'TOK ',0
msg_sp:         db ' ',0
msg_nl:         db 10,0
msg_done_1:     db 'DONE gen=',0
msg_done_2:     db ' ms=',0
msg_vram_1:     db '[ERGO] GPU',0
msg_vram_2:     db ' weights_MiB=',0
def_model_dir:  db '/data/ergo/Ergo',0

%macro EMBED_BIN 2
align 16
%1:
    incbin %2
%1_end:
%endmacro

EMBED_BIN bin_rmsnorm,      "build/k_ergo_rmsnorm.bin"
EMBED_BIN bin_blend_norm,   "build/k_ergo_blend_norm.bin"
EMBED_BIN bin_gemv_bf16,    "build/k_ergo_gemv_bf16.bin"
EMBED_BIN bin_qk_rope_kv,   "build/k_ergo_qk_rope_kv.bin"
EMBED_BIN bin_gqa_decode,   "build/k_ergo_gqa_decode.bin"
EMBED_BIN bin_router,       "build/k_ergo_router.bin"
EMBED_BIN bin_exp_norm_acc, "build/k_ergo_expert_norm_accum.bin"
EMBED_BIN bin_lm_argmax,    "build/k_ergo_lmhead_argmax.bin"
EMBED_BIN bin_init_res,     "build/k_ergo_init_res_coeff.bin"
EMBED_BIN bin_lamp_ar,      "build/k_ergo_lamport_ar_4gpu.bin"
EMBED_BIN bin_fill_u32,     "build/k_ergo_fill_u32.bin"
EMBED_BIN bin_moe_wmma_ind, "build/k_ergo_moe_wmma_ind.bin"
EMBED_BIN bin_moe_q4_ind,   "build/k_ergo_moe_q4_ind.bin"
EMBED_BIN bin_moe_norm_red, "build/k_ergo_moe_norm_reduce_ind.bin"
EMBED_BIN bin_quant_fp4,    "build/k_quant_mxfp4.bin"
EMBED_BIN bin_f32_to_bf16,  "build/k_f32_to_bf16.bin"

align 8
kernel_table:
    dq bin_rmsnorm,      bin_rmsnorm_end - bin_rmsnorm
    dq bin_blend_norm,   bin_blend_norm_end - bin_blend_norm
    dq bin_gemv_bf16,    bin_gemv_bf16_end - bin_gemv_bf16
    dq bin_qk_rope_kv,   bin_qk_rope_kv_end - bin_qk_rope_kv
    dq bin_gqa_decode,   bin_gqa_decode_end - bin_gqa_decode
    dq bin_router,       bin_router_end - bin_router
    dq bin_exp_norm_acc, bin_exp_norm_acc_end - bin_exp_norm_acc
    dq bin_lm_argmax,    bin_lm_argmax_end - bin_lm_argmax
    dq bin_init_res,     bin_init_res_end - bin_init_res
    dq bin_lamp_ar,      bin_lamp_ar_end - bin_lamp_ar
    dq bin_fill_u32,     bin_fill_u32_end - bin_fill_u32
    dq bin_moe_wmma_ind, bin_moe_wmma_ind_end - bin_moe_wmma_ind
    dq bin_moe_q4_ind,   bin_moe_q4_ind_end - bin_moe_q4_ind
    dq bin_moe_norm_red, bin_moe_norm_red_end - bin_moe_norm_red
    dq bin_quant_fp4,    bin_quant_fp4_end - bin_quant_fp4
    dq bin_f32_to_bf16,  bin_f32_to_bf16_end - bin_f32_to_bf16

section .bss
alignb 8
g_kdesc:        resq KID_COUNT
g_gpu:          resb (ERGO_TP_SIZE * ErgoGpuState_size)
g_ka_off:       resq ERGO_TP_SIZE
g_lamp_slot_8k: resd 1
g_lamp_slot_16k: resd 1

g_model_dir:    resq 1
g_max_gen:      resd 1
g_n_prompt:     resd 1
g_prompt_ids:   resd ERGO_MAX_PROMPT

alignb 8
g_ts0:          resq 2
g_ts1:          resq 2
g_num_buf:      resb 32

section .text

puts:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.lp:
    cmp     byte [rsi + rdx], 0
    je      .wr
    inc     rdx
    jmp     .lp
.wr:
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

put_u64:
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
    call    puts
    pop     rdx
    pop     rcx
    pop     rbx
    ret

atoi_u32:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    cmp     dl, '0'
    jb      .ret
    cmp     dl, '9'
    ja      .ret
    imul    eax, eax, 10
    sub     edx, '0'
    add     eax, edx
    inc     rdi
    jmp     .lp
.ret:
    ret

gpu_state:
    mov     eax, edi
    imul    eax, ErgoGpuState_size
    lea     rcx, [g_gpu]
    add     rax, rcx
    ret

alloc_ka:
    mov     r8d, edi
    call    gpu_state
    mov     rcx, [rax + ErgoGpuState.kernarg_va]
    lea     rdx, [g_ka_off]
    mov     r9, [rdx + r8*8]
    lea     rax, [rcx + r9]
    add     r9, 128
    and     r9, 0x7FFFF                     ; 512 KiB ring (4096 slots)
    mov     [rdx + r8*8], r9
    ret

reset_ka_all:
    lea     rax, [g_ka_off]
    mov     qword [rax + 0],  0
    mov     qword [rax + 8],  0
    mov     qword [rax + 16], 0
    mov     qword [rax + 24], 0
    ret

load_all_kernels:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.lp:
    lea     r12, [kernel_table]
    mov     rax, rbx
    shl     rax, 4
    mov     r13, [r12 + rax]
    mov     rdi, [r12 + rax + 8]
    push    rdi
    add     rdi, 4096                       ; +4096 B executable guard padding
    call    kfd_mgpu_alloc_shared
    pop     rcx
    lea     rdx, [g_kdesc]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r13
    rep     movsb
    inc     ebx
    cmp     ebx, KID_COUNT
    jl      .lp
    pop     r13
    pop     r12
    pop     rbx
    ret

alloc_workspaces:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.gpu_lp:
    mov     edi, ebx
    call    gpu_state
    mov     r12, rax

    lea     rcx, [g_ergo_output_w]
    mov     rax, [rcx + rbx*8]
    mov     [r12 + ErgoGpuState.output_w], rax
    lea     rcx, [g_ergo_final_norm]
    mov     rax, [rcx + rbx*8]
    mov     [r12 + ErgoGpuState.final_norm], rax

%macro ALLOC_LOCAL 2
    mov     edi, ebx
    mov     rsi, %2
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    mov     [r12 + ErgoGpuState.%1], rax
%endmacro

    ALLOC_LOCAL res_f32,                (8192 * 4)
    ALLOC_LOCAL norm_f32,               (8192 * 4)
    ALLOC_LOCAL x_bf16,                 (8192 * 2)
    ALLOC_LOCAL qkv_f32,                (2560 * 4)
    ALLOC_LOCAL q_f32,                  (2048 * 4)
    ALLOC_LOCAL attn_out_f32,           (2048 * 4)
    ALLOC_LOCAL attn_out_bf16,          (2048 * 2)
    ALLOC_LOCAL wo_partial_f32,         (8192 * 4)
    ALLOC_LOCAL ar_out_f32,             (16384 * 4)
    ALLOC_LOCAL ffn_mid_bf16,           (8192 * 2)
    ALLOC_LOCAL ffn_packed_partial_f32, (16384 * 4)
    ALLOC_LOCAL router_logits_f32,      (256 * 4)
    ALLOC_LOCAL logits_f32,             (65536 * 4)
    ALLOC_LOCAL act_fp4,                4096
    ALLOC_LOCAL act_scale,              256
    ALLOC_LOCAL moe_mid_f32,            (8 * 4096 * 4)
    ALLOC_LOCAL moe_mid_fp4,            (8 * 2048)
    ALLOC_LOCAL moe_mid_s,              (8 * 128)
    ALLOC_LOCAL moe_out_f32,            (8 * 8192 * 4)
    ALLOC_LOCAL router_ids_i32,         256
    ALLOC_LOCAL router_w_f32,           256

    ; 1-hop 4-GPU Lamport P2P inboxes
    mov     edi, ebx
    mov     rsi, (3 * 4 * 65536)
    call    kfd_mgpu_alloc_vram_p2p
    mov     [r12 + ErgoGpuState.lamp_inbox_8k], rax

    mov     edi, ebx
    mov     rsi, (3 * 4 * 65536)
    call    kfd_mgpu_alloc_vram_p2p
    mov     [r12 + ErgoGpuState.lamp_inbox_16k], rax

    ; Host-visible shared GTT (kernargs 512 KiB + argmax)
    mov     rdi, 524288
    call    kfd_mgpu_alloc_shared
    mov     [r12 + ErgoGpuState.kernarg_va], rax

    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    mov     [r12 + ErgoGpuState.argmax_val_f32], rax
    add     rax, 256
    mov     [r12 + ErgoGpuState.argmax_idx_u32], rax

    ; Per-layer KV cache
    xor     r13d, r13d
.kv_lp:
    mov     edi, ebx
    mov     rsi, (ERGO_MAX_SEQ * ERGO_KV_PER_GPU * ERGO_HEAD_DIM * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    push    rax
    mov     edi, ebx
    mov     rsi, (ERGO_MAX_SEQ * ERGO_KV_PER_GPU * ERGO_HEAD_DIM * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    push    rax
    mov     edi, ebx
    mov     esi, r13d
    call    ergo_get_layer
    pop     rdx
    pop     rcx
    mov     [rax + ErgoLayer.kv_cache_k], rcx
    mov     [rax + ErgoLayer.kv_cache_v], rdx
    inc     r13d
    cmp     r13d, ERGO_N_LAYER
    jl      .kv_lp

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .gpu_lp

    pop     r13
    pop     r12
    pop     rbx
    ret

init_gpu_tables:
    push    rbx
    push    r12
    push    r13

    call    reset_ka_all
    xor     ebx, ebx
.ib_lp:
    mov     edi, ebx
    call    gpu_state
    mov     r12, rax

    mov     edi, ebx
    mov     esi, 16
    call    alloc_ka
    mov     rcx, [r12 + ErgoGpuState.lamp_inbox_8k]
    mov     [rax + 0x00], rcx
    mov     dword [rax + 0x08], (3 * 4 * 16384)
    mov     dword [rax + 0x0C], 0x80000000
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_FILL_U32*8]
    mov     rdx, rax
    mov     ecx, (3 * 4 * 16384 / 4)
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    mov     edi, ebx
    mov     esi, 16
    call    alloc_ka
    mov     rcx, [r12 + ErgoGpuState.lamp_inbox_16k]
    mov     [rax + 0x00], rcx
    mov     dword [rax + 0x08], (3 * 4 * 16384)
    mov     dword [rax + 0x0C], 0x80000000
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_FILL_U32*8]
    mov     rdx, rax
    mov     ecx, (3 * 4 * 16384 / 4)
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .ib_lp
    call    kfd_mgpu_sync_all
    mov     dword [g_lamp_slot_8k], 0
    mov     dword [g_lamp_slot_16k], 0

    xor     r12d, r12d
.lay_lp:
    call    reset_ka_all
    xor     ebx, ebx
.gpu_lp:
    mov     edi, ebx
    mov     esi, r12d
    call    ergo_get_layer
    mov     r13, rax

    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [r13 + ErgoLayer.attn_res_bc]
    mov     rdx, [r13 + ErgoLayer.attn_res_rc]
    mov     [rax + 0x00], rcx
    mov     [rax + 0x08], rdx
    mov     [rax + 0x10], rcx
    mov     dword [rax + 0x18], ERGO_HIDDEN
    mov     dword [rax + 0x1C], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_INIT_RES*8]
    mov     rdx, rax
    mov     ecx, ERGO_HIDDEN
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [r13 + ErgoLayer.ffn_res_bc]
    mov     rdx, [r13 + ErgoLayer.ffn_res_rc]
    mov     [rax + 0x00], rcx
    mov     [rax + 0x08], rdx
    mov     [rax + 0x10], rcx
    mov     dword [rax + 0x18], ERGO_HIDDEN
    mov     dword [rax + 0x1C], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_INIT_RES*8]
    mov     rdx, rax
    mov     ecx, ERGO_HIDDEN
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .gpu_lp
    call    kfd_mgpu_sync_all
    inc     r12d
    cmp     r12d, ERGO_N_LAYER
    jl      .lay_lp

    pop     r13
    pop     r12
    pop     rbx
    ret

; --- Dispatch Helpers ---

disp_rmsnorm:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     dword [rax + 0x18], ERGO_HIDDEN
    mov     dword [rax + 0x1C], ERGO_RMS_EPS_F32
    mov     rdi, [g_kdesc + KID_RMSNORM*8]
    mov     rsi, rdi
    mov     edi, ebx
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue_sys
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

disp_f32_to_bf16:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     edi, ebx
    mov     esi, 24
    call    alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14d
    mov     dword [rax + 0x14], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_F32_TO_BF16*8]
    mov     rdx, rax
    mov     ecx, r14d
    shr     ecx, 1
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; disp_gemv_bf16(edi=gpu, rsi=out_ptr, rdx=x_bf16, rcx=W_bf16, r8d=N, r9d=K, r10d=flags)
disp_gemv_bf16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15d, r8d
    push    r9
    push    r10
    mov     edi, ebx
    mov     esi, 40
    call    alloc_ka
    pop     r10
    pop     r9
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     [rax + 0x18], r15d
    mov     [rax + 0x1C], r9d
    mov     [rax + 0x20], r10d
    mov     dword [rax + 0x24], 0
    ; grid_x = (N / 2) * 32 = N * 16, block_x = 32, lds = 0
    mov     ecx, r15d
    shl     ecx, 4
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_GEMV_BF16*8]
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; disp_gemv_bf16_nobar: identical to disp_gemv_bf16 but bar=0 (overlaps with prior kernel!)
disp_gemv_bf16_nobar:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15d, r8d
    push    r9
    push    r10
    mov     edi, ebx
    mov     esi, 40
    call    alloc_ka
    pop     r10
    pop     r9
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     [rax + 0x18], r15d
    mov     [rax + 0x1C], r9d
    mov     [rax + 0x20], r10d
    mov     dword [rax + 0x24], 0
    mov     ecx, r15d
    shl     ecx, 4
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_GEMV_BF16*8]
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_nobar
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; disp_blend_norm(edi=gpu, rsi=br_in, rdx=post_w, rcx=bc, r8=rc, r9=next_w)
; Updates gpu.res_f32 in-place and writes gpu.norm_f32 & gpu.x_bf16!
disp_blend_norm:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12, rsi                        ; br_in
    mov     r13, rdx                        ; post_w
    mov     r14, rcx                        ; bc
    mov     r15, r8                         ; rc
    push    r9                              ; next_w
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, 64
    call    alloc_ka
    pop     r9
    mov     rcx, [rbp + ErgoGpuState.res_f32]
    mov     [rax + 0x00], rcx
    mov     [rax + 0x08], r12
    mov     [rax + 0x10], r13
    mov     [rax + 0x18], r14
    mov     [rax + 0x20], r15
    mov     [rax + 0x28], r9
    mov     rcx, [rbp + ErgoGpuState.norm_f32]
    mov     [rax + 0x30], rcx
    mov     rcx, [rbp + ErgoGpuState.x_bf16]
    mov     [rax + 0x38], rcx
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_BLEND_NORM*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

disp_lamport_ar_4gpu_all:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                       ; N
    mov     r13d, esi                       ; partial field offset

    cmp     r12d, 8192
    jne     .use_16k
    mov     r14d, ErgoGpuState.lamp_inbox_8k
    mov     r15d, [g_lamp_slot_8k]
    mov     eax, r15d
    inc     eax
    cmp     eax, 3
    jl      .s8_ok
    xor     eax, eax
.s8_ok:
    mov     [g_lamp_slot_8k], eax
    jmp     .got_slot
.use_16k:
    mov     r14d, ErgoGpuState.lamp_inbox_16k
    mov     r15d, [g_lamp_slot_16k]
    mov     eax, r15d
    inc     eax
    cmp     eax, 3
    jl      .s16_ok
    xor     eax, eax
.s16_ok:
    mov     [g_lamp_slot_16k], eax
.got_slot:
    mov     ebp, r15d
    add     ebp, 2
    cmp     ebp, 3
    jl      .clr_ok
    sub     ebp, 3
.clr_ok:

    sub     rsp, 32
    xor     ebx, ebx
.ib_g:
    mov     edi, ebx
    call    gpu_state
    mov     rax, [rax + r14]
    mov     [rsp + rbx*8], rax
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .ib_g

    xor     ebx, ebx
.d_lp:
    mov     edi, ebx
    call    gpu_state
    push    rax
    mov     edi, ebx
    mov     esi, 64
    call    alloc_ka
    pop     rcx
    mov     rdx, [rcx + ErgoGpuState.ar_out_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rcx + r13]
    mov     [rax + 0x08], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x10], rdx
    mov     rdx, [rsp + 8]
    mov     [rax + 0x18], rdx
    mov     rdx, [rsp + 16]
    mov     [rax + 0x20], rdx
    mov     rdx, [rsp + 24]
    mov     [rax + 0x28], rdx
    mov     [rax + 0x30], ebx
    mov     [rax + 0x34], r15d
    mov     [rax + 0x38], ebp
    mov     [rax + 0x3C], r12d

    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_LAMP_AR_4GPU*8]
    mov     rdx, rax
    mov     ecx, r12d
    shr     ecx, 2
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .d_lp

    call    kfd_mgpu_kick_all

    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; --- ZERO-HOST-SYNC 64-Layer Forward Pass: ergo_step(edi=token_id, esi=pos) -> eax ---
ergo_step:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi                       ; token_id
    mov     r13d, esi                       ; pos

    ; 1. Copy tok_embeddings[token_id] (F32[8192]) to res_f32 on all 4 GPUs
    mov     rax, r12
    shl     rax, 15
    add     rax, [g_ergo_embed_host]
    mov     r14, rax
    xor     ebx, ebx
.emb_lp:
    mov     edi, ebx
    call    gpu_state
    mov     rdi, [rax + ErgoGpuState.res_f32]
    mov     rsi, r14
    mov     rcx, (8192 * 4 / 8)
    rep     movsq
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .emb_lp
    sfence

    call    reset_ka_all

    ; Initial L0 attention_norm -> x_bf16
    xor     ebx, ebx
.init_norm_lp:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    xor     esi, esi
    call    ergo_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.norm_f32]
    mov     rdx, [rbp + ErgoGpuState.res_f32]
    mov     rcx, [r15 + ErgoLayer.attn_norm]
    call    disp_rmsnorm

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.x_bf16]
    mov     rdx, [rbp + ErgoGpuState.norm_f32]
    mov     ecx, ERGO_HIDDEN
    call    disp_f32_to_bf16

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .init_norm_lp

    ; 2. 64 Transformer Layers — ZERO HOST SYNCS!
    xor     r14d, r14d                      ; il = 0..63
.layer_lp:

    ; --- Attention Sub-layer (x_bf16 already holds pre-attn normalized input!) ---
    xor     ebx, ebx
.attn_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    ; 1. Fused QKV (1 launch!)
    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.qkv_f32]
    mov     rdx, [rbp + ErgoGpuState.x_bf16]
    mov     rcx, [r15 + ErgoLayer.wqkv]
    mov     r8d, ERGO_QKV_DIM_PER_GPU
    mov     r9d, ERGO_HIDDEN
    xor     r10d, r10d
    call    disp_gemv_bf16

    ; 2. QK-Norm + Interleaved RoPE / NoPE + KV Store
    mov     edi, ebx
    mov     esi, 72
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.qkv_f32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.q_f32]
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.kv_cache_k]
    mov     [rax + 0x10], rcx
    mov     rcx, [r15 + ErgoLayer.kv_cache_v]
    mov     [rax + 0x18], rcx
    mov     rcx, [r15 + ErgoLayer.q_norm]
    mov     [rax + 0x20], rcx
    mov     rcx, [r15 + ErgoLayer.k_norm]
    mov     [rax + 0x28], rcx
    mov     [rax + 0x30], r13d
    mov     dword [rax + 0x34], ERGO_Q_PER_GPU
    mov     dword [rax + 0x38], ERGO_KV_PER_GPU
    mov     ecx, [r15 + ErgoLayer.is_full_attn]
    mov     [rax + 0x3C], ecx
    mov     dword [rax + 0x40], 1
    mov     dword [rax + 0x44], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_QK_ROPE_KV*8]
    mov     rdx, rax
    mov     ecx, (20 * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; 3. GQA Decode (outputs attn_out_bf16 directly — eliminates f32_to_bf16 launch!)
    mov     edi, ebx
    mov     esi, 56
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.attn_out_bf16]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.q_f32]
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.kv_cache_k]
    mov     [rax + 0x10], rcx
    mov     rcx, [r15 + ErgoLayer.kv_cache_v]
    mov     [rax + 0x18], rcx
    mov     [rax + 0x20], r13d
    mov     dword [rax + 0x24], ERGO_Q_PER_GPU
    mov     dword [rax + 0x28], ERGO_KV_PER_GPU
    mov     ecx, [r15 + ErgoLayer.is_full_attn]
    mov     [rax + 0x2C], ecx
    mov     dword [rax + 0x30], ERGO_SLIDING_WINDOW
    mov     dword [rax + 0x34], 1
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_GQA_DECODE*8]
    mov     rdx, rax
    mov     ecx, (16 * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; 4. O-Proj (1 launch!)
    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.wo_partial_f32]
    mov     rdx, [rbp + ErgoGpuState.attn_out_bf16]
    mov     rcx, [r15 + ErgoLayer.wo]
    mov     r8d, ERGO_HIDDEN
    mov     r9d, ERGO_Q_DIM_PER_GPU
    xor     r10d, r10d
    call    disp_gemv_bf16

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .attn_gpu

    ; 5. 1-Hop 4-GPU Lamport AllReduce (ZERO host sync!)
    mov     edi, ERGO_HIDDEN
    mov     esi, ErgoGpuState.wo_partial_f32
    call    disp_lamport_ar_4gpu_all

    ; 6. 4-in-1 Fused Post-Attn Norm + Spherical Blend + Pre-FFN Norm -> norm_f32 & x_bf16
    xor     ebx, ebx
.post_attn_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.ar_out_f32]
    mov     rdx, [r15 + ErgoLayer.post_attn_norm]
    mov     rcx, [r15 + ErgoLayer.attn_res_bc]
    mov     r8,  [r15 + ErgoLayer.attn_res_rc]
    mov     r9,  [r15 + ErgoLayer.ffn_norm]
    call    disp_blend_norm

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .post_attn_gpu

    ; --- FFN Sub-layer: L0 Dense vs L1..63 Zero-Sync GPU-Indirect MoE + Shared ---
    test    r14d, r14d
    jnz     .moe_ffn

    ; === Layer 0 Dense FFN (2 launches + 1 Lamport AR!) ===
    xor     ebx, ebx
.l0_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    ; dense_up + fused relu2 + BF16 pack (flags=1)
    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.ffn_mid_bf16]
    mov     rdx, [rbp + ErgoGpuState.x_bf16]
    mov     rcx, [r15 + ErgoLayer.dense_up]
    mov     r8d, ERGO_L0_INTER_PER_GPU
    mov     r9d, ERGO_HIDDEN
    mov     r10d, 1
    call    disp_gemv_bf16

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.wo_partial_f32]
    mov     rdx, [rbp + ErgoGpuState.ffn_mid_bf16]
    mov     rcx, [r15 + ErgoLayer.dense_down]
    mov     r8d, ERGO_HIDDEN
    mov     r9d, ERGO_L0_INTER_PER_GPU
    xor     r10d, r10d
    call    disp_gemv_bf16

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .l0_gpu

    mov     edi, ERGO_HIDDEN
    mov     esi, ErgoGpuState.wo_partial_f32
    call    disp_lamport_ar_4gpu_all
    jmp     .post_ffn

    ; === Layers 1..63 Zero-Sync GPU-Indirect MoE + Shared Expert ===
.moe_ffn:
    xor     ebx, ebx
.moe_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    ; Stage A: shared_up, router_gemv, quant_mxfp4 (all acq=AGENT for 100% L1 coherency!)
    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.ffn_mid_bf16]
    mov     rdx, [rbp + ErgoGpuState.x_bf16]
    mov     rcx, [r15 + ErgoLayer.shared_up]
    mov     r8d, ERGO_SHARED_INTER_PER_GPU
    mov     r9d, ERGO_HIDDEN
    mov     r10d, 1
    call    disp_gemv_bf16

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.router_logits_f32]
    mov     rdx, [rbp + ErgoGpuState.x_bf16]
    mov     rcx, [r15 + ErgoLayer.gate_kernel]
    mov     r8d, ERGO_N_EXPERT
    mov     r9d, ERGO_HIDDEN
    xor     r10d, r10d
    call    disp_gemv_bf16

    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.act_fp4]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.act_scale]
    mov     [rax + 0x08], rcx
    mov     rcx, [rbp + ErgoGpuState.norm_f32]
    mov     [rax + 0x10], rcx
    mov     dword [rax + 0x18], ERGO_HIDDEN
    mov     dword [rax + 0x1C], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_QUANT_MXFP4*8]
    mov     rdx, rax
    mov     ecx, ERGO_HIDDEN
    mov     r8d, 128
    mov     r9d, 16
    call    kfd_mgpu_enqueue

    ; Stage B: shared_dn + k_ergo_router
    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.ffn_packed_partial_f32]
    mov     rdx, [rbp + ErgoGpuState.ffn_mid_bf16]
    mov     rcx, [r15 + ErgoLayer.shared_dn]
    mov     r8d, ERGO_HIDDEN
    mov     r9d, ERGO_SHARED_INTER_PER_GPU
    xor     r10d, r10d
    call    disp_gemv_bf16

    mov     edi, ebx
    mov     esi, 48
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.router_ids_i32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.router_w_f32]
    mov     [rax + 0x08], rcx
    mov     rcx, [rbp + ErgoGpuState.router_logits_f32]
    mov     [rax + 0x10], rcx
    mov     [rax + 0x18], ebx
    mov     dword [rax + 0x1C], ERGO_EXPERTS_PER_GPU
    mov     dword [rax + 0x20], ERGO_ROUTED_SCALE_F32
    mov     dword [rax + 0x24], 1
    mov     rcx, [r15 + ErgoLayer.router_bias]
    mov     [rax + 0x28], rcx
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_ROUTER*8]
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; GPU-Indirect up_proj + fused relu2 (all local hits in parallel, ZERO host sync!)
    mov     edi, ebx
    mov     esi, 64
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.moe_mid_f32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.act_fp4]
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.exp_up_w]
    mov     [rax + 0x10], rcx
    mov     rcx, [rbp + ErgoGpuState.act_scale]
    mov     [rax + 0x18], rcx
    mov     rcx, [r15 + ErgoLayer.exp_up_s]
    mov     [rax + 0x20], rcx
    mov     rcx, [rbp + ErgoGpuState.router_ids_i32]
    mov     [rax + 0x28], rcx
    mov     dword [rax + 0x30], ERGO_MOE_INTER
    mov     dword [rax + 0x34], ERGO_HIDDEN
    mov     dword [rax + 0x38], 1           ; flags = relu2
    mov     dword [rax + 0x3C], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_MOE_WMMA_IND*8]
    mov     rdx, rax
    mov     ecx, (8 * (ERGO_MOE_INTER / 16) * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; GPU-Indirect quantize moe_mid_f32[slot] -> moe_mid_fp4[slot] & moe_mid_s[slot]
    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.moe_mid_fp4]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.moe_mid_s]
    mov     [rax + 0x08], rcx
    mov     rcx, [rbp + ErgoGpuState.moe_mid_f32]
    mov     [rax + 0x10], rcx
    mov     rcx, [rbp + ErgoGpuState.router_ids_i32]
    mov     [rax + 0x18], rcx
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_MOE_Q4_IND*8]
    mov     rdx, rax
    mov     ecx, ERGO_MOE_INTER
    mov     r8d, 128
    mov     r9d, 16
    call    kfd_mgpu_enqueue

    ; GPU-Indirect down_proj (all local hits in parallel!)
    mov     edi, ebx
    mov     esi, 64
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.moe_out_f32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.moe_mid_fp4]
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.exp_dn_w]
    mov     [rax + 0x10], rcx
    mov     rcx, [rbp + ErgoGpuState.moe_mid_s]
    mov     [rax + 0x18], rcx
    mov     rcx, [r15 + ErgoLayer.exp_dn_s]
    mov     [rax + 0x20], rcx
    mov     rcx, [rbp + ErgoGpuState.router_ids_i32]
    mov     [rax + 0x28], rcx
    mov     dword [rax + 0x30], ERGO_HIDDEN
    mov     dword [rax + 0x34], ERGO_MOE_INTER
    mov     dword [rax + 0x38], 2           ; flags = A per-slot
    mov     dword [rax + 0x3C], 0
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_MOE_WMMA_IND*8]
    mov     rdx, rax
    mov     ecx, (8 * (ERGO_HIDDEN / 16) * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; GPU-Indirect per-expert RMSNorm + weighted reduce -> ffn_packed_partial_f32 + 32768
    mov     edi, ebx
    mov     esi, 40
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.ffn_packed_partial_f32]
    add     rcx, (8192 * 4)
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.moe_out_f32]
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.exp_out_norm]
    mov     [rax + 0x10], rcx
    mov     rcx, [rbp + ErgoGpuState.router_ids_i32]
    mov     [rax + 0x18], rcx
    mov     rcx, [rbp + ErgoGpuState.router_w_f32]
    mov     [rax + 0x20], rcx
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_MOE_NORM_RED*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .moe_gpu

    ; 1-Hop Packed 4-GPU Lamport AllReduce (N=16384, ZERO host sync!)
    mov     edi, (ERGO_HIDDEN * 2)
    mov     esi, ErgoGpuState.ffn_packed_partial_f32
    call    disp_lamport_ar_4gpu_all

    ; Shared expert output norm + add into routed_sum
    xor     ebx, ebx
.sh_norm_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.ar_out_f32]
    lea     rdx, [rcx + (8192 * 4)]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rcx
    mov     rcx, [r15 + ErgoLayer.shared_out_norm]
    mov     [rax + 0x10], rcx
    mov     dword [rax + 0x18], 0x3F800000
    mov     dword [rax + 0x1C], ERGO_HIDDEN
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_EXP_NORM_ACC*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .sh_norm_gpu

    ; --- 4-in-1 Fused Post-FFN Norm + Spherical Blend + Next-Layer/Final Norm -> x_bf16 ---
.post_ffn:
    xor     ebx, ebx
.pffn_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    mov     r15, rax

    ; Determine next_w: layers[il+1].attn_norm if il < 63 else final_norm
    mov     r9, [rbp + ErgoGpuState.final_norm]
    cmp     r14d, (ERGO_N_LAYER - 1)
    je      .got_next_w
    mov     edi, ebx
    lea     esi, [r14d + 1]
    call    ergo_get_layer
    mov     r9, [rax + ErgoLayer.attn_norm]
.got_next_w:
    mov     rsi, [rbp + ErgoGpuState.ar_out_f32]
    test    r14d, r14d
    jz      .pffn_is_l0
    add     rsi, (8192 * 4)
.pffn_is_l0:
    mov     edi, ebx
    mov     rdx, [r15 + ErgoLayer.post_ffn_norm]
    mov     rcx, [r15 + ErgoLayer.ffn_res_bc]
    mov     r8,  [r15 + ErgoLayer.ffn_res_rc]
    call    disp_blend_norm

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .pffn_gpu

    inc     r14d
    cmp     r14d, ERGO_N_LAYER
    jl      .layer_lp

    ; 3. TP4 LM Head (x_bf16 ALREADY holds final_norm(res)!) + Local Argmax
    xor     ebx, ebx
.lm_gpu:
    mov     edi, ebx
    call    gpu_state
    mov     rbp, rax

    mov     edi, ebx
    mov     rsi, [rbp + ErgoGpuState.logits_f32]
    mov     rdx, [rbp + ErgoGpuState.x_bf16]
    mov     rcx, [rbp + ErgoGpuState.output_w]
    mov     r8d, ERGO_VOCAB_PER_GPU
    mov     r9d, ERGO_HIDDEN
    xor     r10d, r10d
    call    disp_gemv_bf16

    mov     edi, ebx
    mov     esi, 32
    call    alloc_ka
    mov     rcx, [rbp + ErgoGpuState.argmax_val_f32]
    mov     [rax + 0x00], rcx
    mov     rcx, [rbp + ErgoGpuState.argmax_idx_u32]
    mov     [rax + 0x08], rcx
    mov     rcx, [rbp + ErgoGpuState.logits_f32]
    mov     [rax + 0x10], rcx
    mov     dword [rax + 0x18], ERGO_VOCAB_PER_GPU
    mov     ecx, ebx
    imul    ecx, ERGO_VOCAB_PER_GPU
    mov     [rax + 0x1C], ecx
    mov     edi, ebx
    mov     rsi, [g_kdesc + KID_LM_ARGMAX*8]
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .lm_gpu

    ; THE ONLY HOST SYNC IN THE ENTIRE 64-LAYER FORWARD PASS!
    call    kfd_mgpu_sync_all

    ; Host 4-GPU global argmax
    mov     edi, 0
    call    gpu_state
    mov     rcx, [rax + ErgoGpuState.argmax_val_f32]
    movss   xmm0, [rcx]
    mov     rcx, [rax + ErgoGpuState.argmax_idx_u32]
    mov     r12d, [rcx]

    mov     ebx, 1
.ag_lp:
    mov     edi, ebx
    call    gpu_state
    mov     rcx, [rax + ErgoGpuState.argmax_val_f32]
    movss   xmm1, [rcx]
    ucomiss xmm1, xmm0
    jbe     .ag_next
    movaps  xmm0, xmm1
    mov     rcx, [rax + ErgoGpuState.argmax_idx_u32]
    mov     r12d, [rcx]
.ag_next:
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .ag_lp

    mov     eax, r12d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

_start:
    mov     r12, [rsp]
    lea     r13, [rsp + 8]

    lea     rax, [def_model_dir]
    mov     [g_model_dir], rax
    mov     dword [g_max_gen], 16
    mov     dword [g_n_prompt], 1
    mov     dword [g_prompt_ids], ERGO_BOS_ID

    cmp     r12, 2
    jl      .args_done
    mov     rax, [r13 + 8]
    mov     [g_model_dir], rax
    cmp     r12, 3
    jl      .args_done
    mov     rdi, [r13 + 16]
    call    atoi_u32
    mov     [g_max_gen], eax
    cmp     r12, 4
    jl      .args_done

    xor     ebx, ebx
    mov     rcx, 3
.p_lp:
    cmp     rcx, r12
    jge     .p_done
    cmp     ebx, ERGO_MAX_PROMPT
    jge     .p_done
    push    rcx
    mov     rdi, [r13 + rcx*8]
    call    atoi_u32
    pop     rcx
    lea     rdx, [g_prompt_ids]
    mov     [rdx + rbx*4], eax
    inc     ebx
    inc     rcx
    jmp     .p_lp
.p_done:
    mov     [g_n_prompt], ebx
.args_done:

    lea     rdi, [msg_banner]
    call    puts

    mov     edi, ERGO_TP_SIZE
    call    kfd_mgpu_init
    test    rax, rax
    jns     .kfd_ok
    lea     rdi, [msg_init_err]
    call    puts
    mov     edi, 1
    jmp     .exit
.kfd_ok:

    call    load_all_kernels
    lea     rdi, [msg_init_ok]
    call    puts

    mov     rdi, [g_model_dir]
    call    ergo_load_model
    test    rax, rax
    jns     .load_ok
    mov     edi, 2
    jmp     .exit
.load_ok:

    xor     ebx, ebx
.vram_lp:
    lea     rdi, [msg_vram_1]
    call    puts
    mov     edi, ebx
    call    put_u64
    lea     rdi, [msg_vram_2]
    call    puts
    lea     rax, [g_ergo_vram_per_gpu]
    mov     rdi, [rax + rbx*8]
    shr     rdi, 20
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts
    inc     ebx
    cmp     ebx, ERGO_TP_SIZE
    jl      .vram_lp

    lea     rdi, [msg_load_ok]
    call    puts

    call    alloc_workspaces
    call    init_gpu_tables
    lea     rdi, [msg_ready]
    call    puts

    xor     r14d, r14d
    mov     r15d, [g_n_prompt]
    xor     r12d, r12d
.pf_lp:
    lea     rax, [g_prompt_ids]
    mov     edi, [rax + r14*4]
    mov     esi, r14d
    call    ergo_step
    mov     r12d, eax
    inc     r14d
    cmp     r14d, r15d
    jl      .pf_lp

    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts0]
    syscall

    xor     ebx, ebx
.gen_lp:
    cmp     ebx, [g_max_gen]
    jge     .gen_done

    lea     rdi, [msg_tok_pfx]
    call    puts
    mov     edi, ebx
    call    put_u64
    lea     rdi, [msg_sp]
    call    puts
    mov     edi, r12d
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts

    inc     ebx
    cmp     ebx, [g_max_gen]
    jge     .gen_done
    cmp     r12d, ERGO_EOS_ID
    je      .gen_done

    mov     edi, r12d
    mov     esi, r14d
    call    ergo_step
    mov     r12d, eax
    inc     r14d
    jmp     .gen_lp

.gen_done:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts1]
    syscall

    mov     rax, [g_ts1]
    sub     rax, [g_ts0]
    imul    rax, rax, 1000000000
    add     rax, [g_ts1 + 8]
    sub     rax, [g_ts0 + 8]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     r15, rax

    lea     rdi, [msg_done_1]
    call    puts
    mov     edi, ebx
    call    put_u64
    lea     rdi, [msg_done_2]
    call    puts
    mov     rdi, r15
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts

    call    kfd_mgpu_fini
    xor     edi, edi
.exit:
    mov     eax, SYS_exit
    syscall
