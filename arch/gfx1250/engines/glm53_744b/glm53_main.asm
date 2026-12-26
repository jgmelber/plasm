; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_744b/glm53_main.asm
; Zero-libc 8x gfx1250 DPX TP8/EP8 High-BW B=1 Inference Engine for GLM-5.3 744B
; (amd/GLM-5.3-Quark-MXFP4-AttnFP8: GlmMoeDsaForCausalLM)
;
; B=1 Optimizations:
;   - 1-hop XGMI P2P 8-GPU Lamport AllReduce (exact F32 wire) + fused ResAdd
;     (ZERO per-layer host syncs: 312 host syncs/tok -> 1 host sync/tok!)
;   - Static AQL IB recording & split-kick replay (1399 pkts/GPU/tok) with
;     in-place kernarg patching of token_id & pos
;   - NOBAR parallel overlap for independent Attention & MoE/Shared projections
;   - High-BW Zero-LDS vectorized FP8 (4-row/wave, B64), MXFP4 (2/4-row/wave,
;     B64/B32), fused Dense/Shared Gate+Up+SwiGLU, and BF16 (B128) kernels
;
; CLI Usage:
;   ./glm53_744b_kfd [model_dir] [max_gen=16] [prompt_id_0] [prompt_id_1] ...
;   Default model_dir: ./models/glm-5.3-744b
;   Default prompt:    154820 (BOS/PAD) or user-provided token IDs
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "glm53_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_enqueue_nobar_norel
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_ib_alloc
extern kfd_mgpu_ib_begin
extern kfd_mgpu_ib_end
extern kfd_mgpu_enqueue_ib_all_split
extern kfd_mgpu_fini

extern glm_load_model
extern glm_get_layer
extern g_glm_embed_w
extern g_glm_final_norm
extern g_glm_lm_head
extern g_glm_vram_per_gpu

%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define GLM_MAX_PROMPT      256
%define GLM_IB_MAX_BYTES    131072          ; 2048 AQL pkts max (actual: 1399)
%define GLM_IB_HEAD_PKTS    16              ; early doorbell head packets

; Embedded kernel IDs (14 total)
%define KID_EMBED           0
%define KID_RMSNORM         1
%define KID_GEMV_FP8        2
%define KID_GEMV_BF16       3
%define KID_GEMV_MXFP4      4
%define KID_DENSE_GU_SWIGLU 5
%define KID_MLA_ROPE_KV     6
%define KID_MLA_DECODE      7
%define KID_ROUTER          8
%define KID_MOE_GU_SWIGLU   9
%define KID_MOE_DN_ACCUM    10
%define KID_LAMPORT_AR_RES  11
%define KID_FILL_U32        12
%define KID_LM_ARGMAX       13
%define KID_COUNT           14

global _start

section .rodata
msg_banner:     db '[GLM53] GLM-5.3 744B (Quark MXFP4 + AttnFP8) 8x gfx1250 DPX TP8/EP8 [High-BW IB+Lamport]',10,0
msg_init_ok:    db '[GLM53] 8x DPX KFD + 14 kernels initialized (+4096B exec guard)',10,0
msg_init_err:   db '[GLM53] ERR: kfd_mgpu_init(8) failed',10,0
msg_load_err:   db '[GLM53] ERR: glm_load_model failed',10,0
msg_load_ok:    db '[GLM53] All 141 shards loaded! Allocating KV cache + XGMI P2P Lamport + AQL IB...',10,0
msg_ready:      db '[GLM53] Ready! Running prefill + greedy decode...',10,0
msg_vram_1:     db '[GLM53] GPU',0
msg_vram_2:     db ' weights_MiB=',0
msg_tok_pfx:    db 'TOK ',0
msg_sp:         db ' ',0
msg_nl:         db 10,0
msg_done_1:     db 'DONE gen=',0
msg_done_2:     db ' ms=',0
def_model_dir:  db './models/glm-5.3-744b',0

%macro EMBED_BIN 2
align 16
%1:
    incbin %2
%1_end:
%endmacro

EMBED_BIN bin_embed,        "build/k_glm_embed_lookup.bin"
EMBED_BIN bin_rmsnorm,      "build/k_glm_rmsnorm_bf16.bin"
EMBED_BIN bin_gemv_fp8,     "build/k_glm_gemv_fp8.bin"
EMBED_BIN bin_gemv_bf16,    "build/k_glm_gemv_bf16.bin"
EMBED_BIN bin_gemv_mxfp4,   "build/k_glm_gemv_mxfp4.bin"
EMBED_BIN bin_dense_gu,     "build/k_glm_dense_gu_swiglu_mxfp4.bin"
EMBED_BIN bin_mla_rope_kv,  "build/k_glm_mla_rope_kv.bin"
EMBED_BIN bin_mla_decode,   "build/k_glm_mla_decode.bin"
EMBED_BIN bin_router,       "build/k_ergo_router.bin"
EMBED_BIN bin_moe_gu,       "build/k_glm_moe_gu_swiglu_mxfp4.bin"
EMBED_BIN bin_moe_dn,       "build/k_glm_moe_dn_accum_mxfp4.bin"
EMBED_BIN bin_lamport_ar,   "build/k_glm_lamport_ar_res.bin"
EMBED_BIN bin_fill_u32,     "build/k_glm_fill_u32.bin"
EMBED_BIN bin_argmax,       "build/k_glm_lmhead_argmax.bin"

align 8
kernel_table:
    dq bin_embed,        bin_embed_end        - bin_embed
    dq bin_rmsnorm,      bin_rmsnorm_end      - bin_rmsnorm
    dq bin_gemv_fp8,     bin_gemv_fp8_end     - bin_gemv_fp8
    dq bin_gemv_bf16,    bin_gemv_bf16_end    - bin_gemv_bf16
    dq bin_gemv_mxfp4,   bin_gemv_mxfp4_end   - bin_gemv_mxfp4
    dq bin_dense_gu,     bin_dense_gu_end     - bin_dense_gu
    dq bin_mla_rope_kv,  bin_mla_rope_kv_end  - bin_mla_rope_kv
    dq bin_mla_decode,   bin_mla_decode_end   - bin_mla_decode
    dq bin_router,       bin_router_end       - bin_router
    dq bin_moe_gu,       bin_moe_gu_end       - bin_moe_gu
    dq bin_moe_dn,       bin_moe_dn_end       - bin_moe_dn
    dq bin_lamport_ar,   bin_lamport_ar_end   - bin_lamport_ar
    dq bin_fill_u32,     bin_fill_u32_end     - bin_fill_u32
    dq bin_argmax,       bin_argmax_end       - bin_argmax

section .bss
alignb 8
g_kdesc:        resq KID_COUNT
g_gpu:          resb (GLM_TP_SIZE * GlmGpuState_size)
g_ka_base:      resq GLM_TP_SIZE
g_ka_off:       resq GLM_TP_SIZE

; Static AQL IB replay state & per-token kernarg patch pointers
g_ib_va:        resq GLM_TP_SIZE
g_ib_dw:        resd GLM_TP_SIZE
alignb 8
g_ka_embed_tok: resq GLM_TP_SIZE
g_ka_rope_pos:  resq (GLM_TP_SIZE * GLM_N_LAYER)
g_ka_dec_pos:   resq (GLM_TP_SIZE * GLM_N_LAYER)

g_model_dir:    resq 1
g_max_gen:      resd 1
g_n_prompt:     resd 1
g_prompt_ids:   resd GLM_MAX_PROMPT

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
    imul    eax, GlmGpuState_size
    lea     rcx, [g_gpu]
    add     rax, rcx
    ret

alloc_ka:
    ; edi = gpu (0..7) -> rax = kernarg VA (128B slot in 512 KiB static buffer)
    mov     r8d, edi
    lea     rcx, [g_ka_base]
    mov     rcx, [rcx + r8*8]
    lea     rdx, [g_ka_off]
    mov     r9, [rdx + r8*8]
    lea     rax, [rcx + r9]
    add     r9, 128
    and     r9, 0x7FFFF
    mov     [rdx + r8*8], r9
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
    add     rdi, 4096                       ; +4096B executable guard padding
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

; Helper macros to enqueue kernel on GPU ebx:
; Uses AQL_HDR_DISP_AGENT (bar=1, acq=AGENT, rel=AGENT) for 100% deterministic
; 3-XCC L2 coherence across all 1630 dispatches per token.
%macro ENQ 5
    mov     edi, ebx
    lea     rax, [g_kdesc]
    mov     rsi, [rax + (%1)*8]
    mov     rdx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    kfd_mgpu_enqueue_norel
%endmacro

%macro ENQ_NOBAR 5
    mov     edi, ebx
    lea     rax, [g_kdesc]
    mov     rsi, [rax + (%1)*8]
    mov     rdx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    kfd_mgpu_enqueue_nobar_norel
%endmacro

%macro ENQ_REL 5
    mov     edi, ebx
    lea     rax, [g_kdesc]
    mov     rsi, [rax + (%1)*8]
    mov     rdx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    kfd_mgpu_enqueue
%endmacro

%macro ENQ_NOBAR_REL 5
    mov     edi, ebx
    lea     rax, [g_kdesc]
    mov     rsi, [rax + (%1)*8]
    mov     rdx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    kfd_mgpu_enqueue_nobar
%endmacro

alloc_workspaces:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.gpu_lp:
    mov     edi, ebx
    call    gpu_state
    mov     r12, rax

    lea     rcx, [g_glm_embed_w]
    mov     rax, [rcx + rbx*8]
    mov     [r12 + GlmGpuState.embed_w], rax
    lea     rcx, [g_glm_final_norm]
    mov     rax, [rcx + rbx*8]
    mov     [r12 + GlmGpuState.final_norm], rax
    lea     rcx, [g_glm_lm_head]
    mov     rax, [rcx + rbx*8]
    mov     [r12 + GlmGpuState.lm_head], rax

%macro ALLOC_HBM 2
    mov     edi, ebx
    mov     rsi, %2
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    mov     [r12 + GlmGpuState.%1], rax
%endmacro

    ALLOC_HBM res_f32,           (GLM_HIDDEN * 4)
    ALLOC_HBM norm_f32,          (GLM_HIDDEN * 4)
    ALLOC_HBM q_a_f32,           (GLM_Q_LORA_RANK * 4)
    ALLOC_HBM q_a_norm_f32,      (GLM_Q_LORA_RANK * 4)
    ALLOC_HBM q_b_f32,           (GLM_Q_B_PER_GPU * 4)
    ALLOC_HBM kv_a_f32,          (GLM_KV_A_DIM * 4)
    ALLOC_HBM c_kv_f32,          (GLM_KV_LORA_RANK * 4)
    ALLOC_HBM kv_b_f32,          (GLM_KV_B_PER_GPU * 4)
    ALLOC_HBM attn_out_f32,      (GLM_Q_B_PER_GPU * 4)
    ALLOC_HBM mlp_gate_f32,      (GLM_DENSE_INTER_PER_GPU * 4)
    ALLOC_HBM mlp_up_f32,        (GLM_DENSE_INTER_PER_GPU * 4)
    ALLOC_HBM router_logits_f32, (GLM_N_EXPERT * 4)
    ALLOC_HBM local_ids_i32,     64
    ALLOC_HBM local_w_f32,       64
    ALLOC_HBM exp_h_f32,         (GLM_N_EXPERT_USED * GLM_MOE_INTER * 4)
    ALLOC_HBM logits_f32,        (GLM_VOCAB_PER_GPU * 4)
    ALLOC_HBM ar_partial,        (GLM_HIDDEN * 4)

    ; 3-slot Lamport inbox ring in XGMI P2P VRAM (mapped to ALL 8 GPUs!)
    mov     edi, ebx
    mov     rsi, GLM_LAMPORT_RING_BYTES
    call    kfd_mgpu_alloc_vram_p2p
    mov     [r12 + GlmGpuState.lamport_inbox], rax

    ; Shared coherent GTT buffers (argmax readback + 512 KiB static kernarg buffer)
    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    mov     [r12 + GlmGpuState.argmax_val], rax
    add     rax, 64
    mov     [r12 + GlmGpuState.argmax_idx], rax

    mov     rdi, 524288                     ; 512 KiB static kernarg buffer
    call    kfd_mgpu_alloc_shared
    lea     rcx, [g_ka_base]
    mov     [rcx + rbx*8], rax
    lea     rcx, [g_ka_off]
    mov     qword [rcx + rbx*8], 0

    ; Allocate AQL IB buffer per GPU
    mov     edi, ebx
    mov     rsi, GLM_IB_MAX_BYTES
    call    kfd_mgpu_ib_alloc
    lea     rcx, [g_ib_va]
    mov     [rcx + rbx*8], rax

    ; Per-layer KV cache: F32 [GLM_MAX_SEQ, 8, 256]
    xor     r13d, r13d
.kv_lp:
    mov     edi, ebx
    mov     rsi, (GLM_MAX_SEQ * GLM_HEADS_PER_GPU * GLM_QK_HEAD_DIM * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    push    rax
    mov     edi, ebx
    mov     rsi, (GLM_MAX_SEQ * GLM_HEADS_PER_GPU * GLM_V_HEAD_DIM * 4)
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    push    rax
    mov     edi, ebx
    mov     esi, r13d
    call    glm_get_layer
    pop     rcx
    mov     [rax + GlmLayer.kv_cache_v], rcx
    pop     rcx
    mov     [rax + GlmLayer.kv_cache_k], rcx
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .kv_lp

    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .gpu_lp

    ; Pre-initialize all 8 GPUs' 3-slot Lamport inboxes to 0x80000000 (-0.0f)
    xor     ebx, ebx
.init_lp:
    mov     edi, ebx
    call    gpu_state
    mov     r12, rax
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.lamport_inbox]
    mov     [r13 + 0x00], rax
    mov     dword [r13 + 0x08], (GLM_LAMPORT_RING_BYTES / 4)
    mov     dword [r13 + 0x0C], GLM_LAMPORT_SENT_F32
    ENQ_REL KID_FILL_U32, r13, (GLM_LAMPORT_RING_BYTES / 4), 64, 0
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .init_lp

    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all

    ; Reset kernarg offset to 0 before recording the static per-token IB!
    xor     ebx, ebx
.rst_ka:
    lea     rcx, [g_ka_off]
    mov     qword [rcx + rbx*8], 0
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .rst_ka

    pop     r13
    pop     r12
    pop     rbx
    ret

; Enqueue 1-hop Lamport AllReduce + Fused Residual Add on GPU ebx, slot r15d (0..2)
; Uses r12 = GlmGpuState* for GPU ebx, clobbers r13, rax, rcx, rdx, rdi, rsi, r8, r9
enq_lamport_ar_res:
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax

    mov     rax, [r12 + GlmGpuState.res_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.ar_partial]
    mov     [r13 + 0x08], rax

    ; Fill inbox_p0..inbox_p7
    xor     ecx, ecx
.p_lp:
    push    rcx
    mov     edi, ecx
    call    gpu_state
    mov     rax, [rax + GlmGpuState.lamport_inbox]
    pop     rcx
    mov     [r13 + 0x10 + rcx*8], rax
    inc     ecx
    cmp     ecx, 8
    jl      .p_lp

    mov     dword [r13 + 0x50], GLM_HIDDEN
    mov     [r13 + 0x54], ebx               ; my_rank = 0..7

    ; cur_slot_bytes = slot * GLM_LAMPORT_SLOT_BYTES
    mov     eax, r15d
    imul    eax, GLM_LAMPORT_SLOT_BYTES
    mov     [r13 + 0x58], eax

    ; clr_slot_bytes = ((slot + 2) % 3) * GLM_LAMPORT_SLOT_BYTES
    mov     eax, r15d
    add     eax, 2
    cmp     eax, 3
    jb      .clr_ok
    sub     eax, 3
.clr_ok:
    imul    eax, GLM_LAMPORT_SLOT_BYTES
    mov     [r13 + 0x5C], eax

    ENQ     KID_LAMPORT_AR_RES, r13, ((GLM_HIDDEN / 128) * 64), 64, 0
    ret

; Record the ENTIRE 78-layer + LM head + argmax forward pass into 1 static AQL IB
; per GPU (1399 packets/GPU). Called ONCE at startup!
record_token_ib:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    xor     ebx, ebx                        ; gpu = 0..7
.gpu_lp:
    mov     edi, ebx
    lea     rcx, [g_ib_va]
    mov     rsi, [rcx + rbx*8]
    mov     edx, GLM_IB_MAX_BYTES
    call    kfd_mgpu_ib_begin

    mov     edi, ebx
    call    gpu_state
    mov     r12, rax

    ; 1. Embedding lookup (patchable token_id at +0x10)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.res_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.embed_w]
    mov     [r13 + 0x08], rax
    mov     dword [r13 + 0x10], 0           ; patched per token
    mov     dword [r13 + 0x14], GLM_HIDDEN
    lea     rax, [r13 + 0x10]
    lea     rcx, [g_ka_embed_tok]
    mov     [rcx + rbx*8], rax
    ENQ     KID_EMBED, r13, ((GLM_HIDDEN / 256) * 64), 64, 0

    ; 2. 78 Transformer Layers (156 Lamport ARs total -> 156 % 3 == 0!)
    xor     ebp, ebp                        ; layer = 0..77
    xor     r15d, r15d                      ; lamport slot = 0..2
.layer_lp:
    mov     edi, ebx
    mov     esi, ebp
    call    glm_get_layer
    mov     r14, rax                        ; GlmLayer*

    ; --- Phase A: MLA Attention ---
    ; input_layernorm: res_f32 -> norm_f32
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.res_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.input_norm]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_HIDDEN
    mov     dword [r13 + 0x1C], GLM_RMS_EPS_F32
    ENQ     KID_RMSNORM, r13, 128, 128, 16

    ; q_a_proj (FP8 [2048, 6144]): norm_f32 -> q_a_f32 (2 rows/wave, B128, v_cvt_pk_f32_fp8)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.q_a_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.q_a_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.q_a_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_Q_LORA_RANK
    mov     dword [r13 + 0x24], GLM_HIDDEN
    ENQ     KID_GEMV_FP8, r13, (GLM_Q_LORA_RANK * 8), 32, 0

    ; kv_a_proj (FP8 [576, 6144]): norm_f32 -> kv_a_f32 (NOBAR overlap with q_a_proj!)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.kv_a_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.kv_a_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.kv_a_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_KV_A_DIM
    mov     dword [r13 + 0x24], GLM_HIDDEN
    ENQ_NOBAR KID_GEMV_FP8, r13, (GLM_KV_A_DIM * 8), 32, 0

    ; q_a_layernorm (dim=2048): q_a_f32 -> q_a_norm_f32
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.q_a_norm_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.q_a_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.q_a_norm]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_Q_LORA_RANK
    mov     dword [r13 + 0x1C], GLM_RMS_EPS_F32
    ENQ     KID_RMSNORM, r13, 128, 128, 16

    ; kv_a_layernorm (dim=512): kv_a_f32 -> c_kv_f32 (NOBAR overlap with q_a_norm!)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.c_kv_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.kv_a_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.kv_a_norm]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_KV_LORA_RANK
    mov     dword [r13 + 0x1C], GLM_RMS_EPS_F32
    ENQ     KID_RMSNORM, r13, 128, 128, 16

    ; q_b_proj (FP8 [2048, 2048] TP8): q_a_norm_f32 -> q_b_f32
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.q_b_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.q_b_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.q_b_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.q_a_norm_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_Q_B_PER_GPU
    mov     dword [r13 + 0x24], GLM_Q_LORA_RANK
    ENQ     KID_GEMV_FP8, r13, (GLM_Q_B_PER_GPU * 8), 32, 0

    ; kv_b_proj (FP8 [3584, 512] TP8): c_kv_f32 -> kv_b_f32 (NOBAR overlap with q_b_proj!)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.kv_b_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.kv_b_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.kv_b_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.c_kv_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_KV_B_PER_GPU
    mov     dword [r13 + 0x24], GLM_KV_LORA_RANK
    ENQ_NOBAR KID_GEMV_FP8, r13, (GLM_KV_B_PER_GPU * 8), 32, 0

    ; MLA interleaved RoPE + KV cache write (patchable pos at +0x28)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.q_b_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.kv_a_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.kv_b_f32]
    mov     [r13 + 0x10], rax
    mov     rax, [r14 + GlmLayer.kv_cache_k]
    mov     [r13 + 0x18], rax
    mov     rax, [r14 + GlmLayer.kv_cache_v]
    mov     [r13 + 0x20], rax
    mov     dword [r13 + 0x28], 0           ; patched per token
    mov     dword [r13 + 0x2C], GLM_HEADS_PER_GPU
    mov     eax, ebx
    imul    eax, GLM_N_LAYER
    add     eax, ebp
    lea     rdx, [r13 + 0x28]
    lea     rcx, [g_ka_rope_pos]
    mov     [rcx + rax*8], rdx
    ENQ     KID_MLA_ROPE_KV, r13, (GLM_HEADS_PER_GPU * 64), 64, 0

    ; MLA causal decode attention (patchable pos at +0x20)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.attn_out_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.q_b_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.kv_cache_k]
    mov     [r13 + 0x10], rax
    mov     rax, [r14 + GlmLayer.kv_cache_v]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], 0           ; patched per token
    mov     dword [r13 + 0x24], GLM_HEADS_PER_GPU
    mov     eax, ebx
    imul    eax, GLM_N_LAYER
    add     eax, ebp
    lea     rdx, [r13 + 0x20]
    lea     rcx, [g_ka_dec_pos]
    mov     [rcx + rax*8], rdx
    ENQ     KID_MLA_DECODE, r13, (GLM_HEADS_PER_GPU * 256), 256, 32

    ; o_proj (FP8 [6144, 2048] TP8 col-sharded): attn_out_f32 -> ar_partial
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.ar_partial]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.o_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.o_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.attn_out_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_HIDDEN
    mov     dword [r13 + 0x24], GLM_Q_B_PER_GPU
    ENQ     KID_GEMV_FP8, r13, (GLM_HIDDEN * 8), 32, 0

    ; 1-Hop XGMI Lamport AllReduce + Fused Residual Add (ZERO host sync!)
    call    enq_lamport_ar_res
    inc     r15d
    cmp     r15d, 3
    jb      .slot1_ok
    xor     r15d, r15d
.slot1_ok:

    ; --- Phase B: FFN ---
    ; post_attention_layernorm: res_f32 -> norm_f32
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.res_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.post_attn_norm]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_HIDDEN
    mov     dword [r13 + 0x1C], GLM_RMS_EPS_F32
    ENQ     KID_RMSNORM, r13, 128, 128, 16

    cmp     dword [r14 + GlmLayer.is_dense], 0
    je      .do_moe_ffn

    ; --- Dense SwiGLU MXFP4 (L0..2, fused GU+SwiGLU + 4-row Down) ---
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.mlp_gate_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.mlp_gate_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.mlp_gate_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r14 + GlmLayer.mlp_up_w]
    mov     [r13 + 0x18], rax
    mov     rax, [r14 + GlmLayer.mlp_up_s]
    mov     [r13 + 0x20], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x28], rax
    mov     dword [r13 + 0x30], GLM_DENSE_INTER_PER_GPU
    mov     dword [r13 + 0x34], GLM_HIDDEN
    ENQ     KID_DENSE_GU_SWIGLU, r13, (GLM_DENSE_INTER_PER_GPU * 16), 32, 0

    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.ar_partial]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.mlp_dn_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.mlp_dn_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.mlp_gate_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_HIDDEN
    mov     dword [r13 + 0x24], GLM_DENSE_INTER_PER_GPU
    ENQ     KID_GEMV_MXFP4, r13, (GLM_HIDDEN * 8), 32, 0
    jmp     .ffn_ar

.do_moe_ffn:
    ; 1. Fused Shared Expert Gate+Up+SwiGLU (M=256, K=6144)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.mlp_gate_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.mlp_gate_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.mlp_gate_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r14 + GlmLayer.mlp_up_w]
    mov     [r13 + 0x18], rax
    mov     rax, [r14 + GlmLayer.mlp_up_s]
    mov     [r13 + 0x20], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x28], rax
    mov     dword [r13 + 0x30], GLM_SHARED_INTER_PER_GPU
    mov     dword [r13 + 0x34], GLM_HIDDEN
    ENQ     KID_DENSE_GU_SWIGLU, r13, (GLM_SHARED_INTER_PER_GPU * 16), 32, 0

    ; 2. Router GEMV (BF16 [256, 6144], NOBAR overlap with Shared GU+SwiGLU!)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.router_logits_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.gate_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_N_EXPERT
    mov     dword [r13 + 0x1C], GLM_HIDDEN
    ENQ_NOBAR KID_GEMV_BF16, r13, (GLM_N_EXPERT * 16), 32, 0

    ; 3. Shared Expert Down (M=6144, K=256) -> ar_partial
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.ar_partial]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.mlp_dn_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.mlp_dn_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.mlp_gate_f32]
    mov     [r13 + 0x18], rax
    mov     dword [r13 + 0x20], GLM_HIDDEN
    mov     dword [r13 + 0x24], GLM_SHARED_INTER_PER_GPU
    ENQ     KID_GEMV_MXFP4, r13, (GLM_HIDDEN * 8), 32, 0

    ; 4. Router Top-8 Sigmoid + Bias (NOBAR_REL overlap with Shared Down!)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.local_ids_i32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.local_w_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.router_logits_f32]
    mov     [r13 + 0x10], rax
    mov     [r13 + 0x18], ebx
    mov     dword [r13 + 0x1C], GLM_EXPERTS_PER_GPU
    mov     dword [r13 + 0x20], GLM_ROUTED_SCALE_F32
    mov     dword [r13 + 0x24], 1
    mov     rax, [r14 + GlmLayer.gate_bias]
    mov     [r13 + 0x28], rax
    ENQ_NOBAR_REL KID_ROUTER, r13, 32, 32, 0

    ; 5. Routed Experts Gate+Up+SwiGLU (2 rows/wave, 512 K/iter, Zero-LDS)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.exp_h_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.exp_gate_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.exp_gate_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r14 + GlmLayer.exp_up_w]
    mov     [r13 + 0x18], rax
    mov     rax, [r14 + GlmLayer.exp_up_s]
    mov     [r13 + 0x20], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x28], rax
    mov     rax, [r12 + GlmGpuState.local_ids_i32]
    mov     [r13 + 0x30], rax
    ENQ     KID_MOE_GU_SWIGLU, r13, (GLM_N_EXPERT_USED * (GLM_MOE_INTER / 2) * 32), 32, 0

    ; 6. Routed Experts Down + Accum into ar_partial (4 rows/wave, 512 K/iter, Zero-LDS)
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.ar_partial]
    mov     [r13 + 0x00], rax
    mov     rax, [r14 + GlmLayer.exp_dn_w]
    mov     [r13 + 0x08], rax
    mov     rax, [r14 + GlmLayer.exp_dn_s]
    mov     [r13 + 0x10], rax
    mov     rax, [r12 + GlmGpuState.exp_h_f32]
    mov     [r13 + 0x18], rax
    mov     rax, [r12 + GlmGpuState.local_ids_i32]
    mov     [r13 + 0x20], rax
    mov     rax, [r12 + GlmGpuState.local_w_f32]
    mov     [r13 + 0x28], rax
    ENQ     KID_MOE_DN_ACCUM, r13, ((GLM_HIDDEN / 4) * 32), 32, 0

.ffn_ar:
    ; 1-Hop XGMI Lamport AllReduce + Fused Residual Add (ZERO host sync!)
    call    enq_lamport_ar_res
    inc     r15d
    cmp     r15d, 3
    jb      .slot2_ok
    xor     r15d, r15d
.slot2_ok:

    inc     ebp
    cmp     ebp, GLM_N_LAYER
    jl      .layer_lp

    ; 3. Final RMSNorm + TP8 LM Head + Local Argmax
    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.res_f32]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.final_norm]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_HIDDEN
    mov     dword [r13 + 0x1C], GLM_RMS_EPS_F32
    ENQ     KID_RMSNORM, r13, 128, 128, 16

    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.logits_f32]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.lm_head]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.norm_f32]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_VOCAB_PER_GPU
    mov     dword [r13 + 0x1C], GLM_HIDDEN
    ENQ     KID_GEMV_BF16, r13, (GLM_VOCAB_PER_GPU * 16), 32, 0

    mov     edi, ebx
    call    alloc_ka
    mov     r13, rax
    mov     rax, [r12 + GlmGpuState.argmax_val]
    mov     [r13 + 0x00], rax
    mov     rax, [r12 + GlmGpuState.argmax_idx]
    mov     [r13 + 0x08], rax
    mov     rax, [r12 + GlmGpuState.logits_f32]
    mov     [r13 + 0x10], rax
    mov     dword [r13 + 0x18], GLM_VOCAB_PER_GPU
    mov     eax, ebx
    imul    eax, GLM_VOCAB_PER_GPU
    mov     [r13 + 0x1C], eax
    ENQ_REL KID_LM_ARGMAX, r13, 32, 32, 0

    mov     edi, ebx
    call    kfd_mgpu_ib_end
    lea     rcx, [g_ib_dw]
    mov     [rcx + rbx*4], eax

    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .gpu_lp

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; glm_forward_token(edi=token_id, esi=pos) -> eax=next_token_id
; Patches token_id & pos into static kernargs, replays AQL IBs with early kick,
; and performs ONE single host sync at the end for 8-GPU argmax reduction!
glm_forward_token:
    push    rbx
    push    r12
    push    r15

    ; Patch token_id (8 writes) and pos (8 * 78 * 2 writes) into coherent GTT kernargs
    xor     ebx, ebx
    lea     r8, [g_ka_embed_tok]
    lea     r9, [g_ka_rope_pos]
    lea     r10, [g_ka_dec_pos]
.patch_gpu:
    mov     rax, [r8 + rbx*8]
    mov     [rax], edi                      ; token_id

    mov     ecx, ebx
    imul    ecx, GLM_N_LAYER
    xor     edx, edx
.patch_lyr:
    mov     eax, ecx
    add     eax, edx
    mov     r11, [r9 + rax*8]
    mov     [r11], esi                      ; rope pos
    mov     r11, [r10 + rax*8]
    mov     [r11], esi                      ; decode pos
    inc     edx
    cmp     edx, GLM_N_LAYER
    jl      .patch_lyr

    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .patch_gpu
    sfence

    ; Split-kick IB replay across all 8 GPUs -> 1 single sync at token end!
    lea     rdi, [g_ib_va]
    lea     rsi, [g_ib_dw]
    mov     edx, GLM_TP_SIZE
    mov     ecx, GLM_IB_HEAD_PKTS
    call    kfd_mgpu_enqueue_ib_all_split
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all

    ; Host-side reduction across 8 GPUs' (argmax_val, argmax_idx)
    mov     edi, 0
    call    gpu_state
    mov     rax, [rax + GlmGpuState.argmax_val]
    movss   xmm0, [rax]
    mov     edi, 0
    call    gpu_state
    mov     rax, [rax + GlmGpuState.argmax_idx]
    mov     r15d, [rax]

    mov     ebx, 1
.red_lp:
    mov     edi, ebx
    call    gpu_state
    mov     r12, rax
    mov     rax, [r12 + GlmGpuState.argmax_val]
    movss   xmm1, [rax]
    ucomiss xmm1, xmm0
    jbe     .red_next
    movaps  xmm0, xmm1
    mov     rax, [r12 + GlmGpuState.argmax_idx]
    mov     r15d, [rax]
.red_next:
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .red_lp

    mov     eax, r15d
    pop     r15
    pop     r12
    pop     rbx
    ret

_start:
    ; Parse argv: [0]=prog [1]=model_dir [2]=max_gen [3..]=prompt token IDs
    mov     r12, [rsp]                      ; argc
    lea     r13, [rsp + 8]                  ; argv
    and     rsp, -16

    lea     rax, [def_model_dir]
    mov     [g_model_dir], rax
    mov     dword [g_max_gen], 16
    mov     dword [g_n_prompt], 0

    cmp     r12, 2
    jl      .args_done
    mov     rax, [r13 + 8]
    mov     [g_model_dir], rax
    cmp     r12, 3
    jl      .args_done
    mov     rdi, [r13 + 16]
    call    atoi_u32
    mov     [g_max_gen], eax

    mov     rbx, 3
.p_arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     eax, [g_n_prompt]
    cmp     eax, GLM_MAX_PROMPT
    jge     .args_done
    mov     rdi, [r13 + rbx*8]
    call    atoi_u32
    mov     ecx, [g_n_prompt]
    lea     rdx, [g_prompt_ids]
    mov     [rdx + rcx*4], eax
    inc     ecx
    mov     [g_n_prompt], ecx
    inc     rbx
    jmp     .p_arg_lp

.args_done:
    cmp     dword [g_n_prompt], 0
    jne     .has_prompt
    mov     dword [g_prompt_ids], GLM_PAD_ID
    mov     dword [g_n_prompt], 1
.has_prompt:

    lea     rdi, [msg_banner]
    call    puts

    mov     edi, GLM_TP_SIZE
    call    kfd_mgpu_init
    test    eax, eax
    js      .init_fail

    call    load_all_kernels
    lea     rdi, [msg_init_ok]
    call    puts

    mov     rdi, [g_model_dir]
    call    glm_load_model
    test    rax, rax
    js      .load_fail

    ; Print per-GPU VRAM usage
    xor     ebx, ebx
.vram_lp:
    lea     rdi, [msg_vram_1]
    call    puts
    mov     rdi, rbx
    call    put_u64
    lea     rdi, [msg_vram_2]
    call    puts
    lea     rcx, [g_glm_vram_per_gpu]
    mov     rdi, [rcx + rbx*8]
    shr     rdi, 20
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .vram_lp

    lea     rdi, [msg_load_ok]
    call    puts
    call    alloc_workspaces
    call    record_token_ib
    lea     rdi, [msg_ready]
    call    puts

    ; Prefill prompt tokens (0 .. n_prompt - 1)
    xor     ebx, ebx                        ; pos
    xor     r14d, r14d                      ; next_tok
.pf_lp:
    lea     rdx, [g_prompt_ids]
    mov     edi, [rdx + rbx*4]
    mov     esi, ebx
    call    glm_forward_token
    mov     r14d, eax
    inc     ebx
    cmp     ebx, [g_n_prompt]
    jl      .pf_lp

    ; Start decode timer
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts0]
    syscall

    ; Greedy decode loop (max_gen tokens)
    xor     r15d, r15d                      ; gen_idx = 0
.gen_lp:
    cmp     r15d, [g_max_gen]
    jge     .gen_done

    ; Print "TOK <gen_idx> <token_id>\n"
    lea     rdi, [msg_tok_pfx]
    call    puts
    mov     edi, r15d
    call    put_u64
    lea     rdi, [msg_sp]
    call    puts
    mov     edi, r14d
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts

    inc     r15d
    cmp     r15d, [g_max_gen]
    jge     .gen_done

    mov     edi, r14d
    mov     esi, ebx
    call    glm_forward_token
    mov     r14d, eax
    inc     ebx
    jmp     .gen_lp

.gen_done:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts1]
    syscall

    ; Elapsed ms
    mov     r8, 1000000
    mov     r9, [g_ts1]
    sub     r9, [g_ts0]
    imul    r9, r9, 1000
    mov     rax, [g_ts1 + 8]
    sub     rax, [g_ts0 + 8]
    cqo
    idiv    r8
    add     r9, rax

    lea     rdi, [msg_done_1]
    call    puts
    mov     edi, r15d
    call    put_u64
    lea     rdi, [msg_done_2]
    call    puts
    mov     rdi, r9
    call    put_u64
    lea     rdi, [msg_nl]
    call    puts

    call    kfd_mgpu_fini
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

.init_fail:
    lea     rdi, [msg_init_err]
    call    puts
    mov     eax, SYS_exit
    mov     edi, 1
    syscall

.load_fail:
    lea     rdi, [msg_load_err]
    call    puts
    call    kfd_mgpu_fini
    mov     eax, SYS_exit
    mov     edi, 2
    syscall
