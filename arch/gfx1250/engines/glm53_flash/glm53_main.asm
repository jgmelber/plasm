; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_flash/glm53_main.asm
; Zero-libc Static ELF64 2x gfx1250 DPX EP2 Runner for GLM-5.3-Flash
;
; Features:
;   - Zero libc, zero ROCm, zero libhsa, zero C code (-static -nostdlib)
;   - Exact Glm5NextForConditionalGeneration forward pass:
;       * mHC (hc_mult=4, 20-iter Sinkhorn-Knopp)
;       * 34 KDA Linear Attention layers (conv1d+SiLU, forget gate, 128x128 state)
;       * 11 MLA NoPE Full Attention layers (FP8 128x128 + BF16 weight absorption)
;       * L0..L2 FP8 128x128 Dense MLP + L3..L44 Quark MXFP4 MoE (288E top-8 + 1 shared)
;       * 2-GPU EP2 zero-host-sync P2P Lamport AllReduce (1 single sync per token!)
;   - CLI: --model <dir> --prompt <csv_ids> --tokens <N> --repeat <R>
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
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini

extern glm53_load_model
extern glm53_get_layer
extern g_glm_lm_head
extern g_glm_final_norm
extern g_glm_embed_host
extern g_glm_vram_per_gpu

%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define MAX_PROMPT          256
%define KARG_RING_BYTES     (16 * 1024 * 1024)      ; 16 MiB coherent kernarg ring per GPU

; Kernel IDs (18 total)
%define KID_RMSNORM         0
%define KID_HC_SINKHORN     1
%define KID_HC_COLLAPSE     2
%define KID_HC_EXPAND       3
%define KID_GEMV_BF16       4
%define KID_GEMV_FP8        5
%define KID_CONV1D_SILU     6
%define KID_KDA_STEP        7
%define KID_MLA_Q_ABS       8
%define KID_MLA_ATTN        9
%define KID_MLA_V_EXP       10
%define KID_SWIGLU_CLAMP    11
%define KID_ROUTER_288      12
%define KID_MOE_GU          13
%define KID_MOE_DN          14
%define KID_LAMP_AR2        15
%define KID_ARGMAX          16
%define KID_FILL_U32        17
%define KID_GEMV_BF16_KS    18
%define KID_HC_COL_NORM     19
%define KID_HC_PRE_PROJ     20
%define KID_GEMV_BF16_3W    21
%define KID_GEMV_BF16_KS3W  22
%define KID_CONV1D_3W       23
%define KID_COUNT           24

global _start

section .rodata
msg_banner:     db '[GLM53] GLM-5.3-Flash Quark-MXFP4 2x gfx1250 DPX EP2 (Zero-Libc Static ELF64)',10,0
msg_init_ok:    db '[GLM53] 2x DPX KFD + 24 kernels initialized (TP2+EP2 fused)',10,0
msg_init_err:   db '[GLM53] ERR: kfd_mgpu_init(2) failed',10,0
msg_load_err:   db '[GLM53] ERR: glm53_load_model failed',10,0
msg_load_ok:    db '[GLM53] All 62 shards loaded!',10,0
msg_vram_1:     db '[GLM53] GPU',0
msg_vram_2:     db ' weights_MiB=',0
msg_run_hdr:    db '[GLM53] RUN ',0
msg_tok_pfx:    db 'TOK ',0
msg_sp:         db ' ',0
msg_nl:         db 10,0
msg_done_1:     db 'DONE run=',0
msg_done_2:     db ' gen=',0
msg_done_3:     db ' ms=',0
msg_sync_err:   db '[GLM53] ERR: GPU sync timeout',10,0

def_model_dir:  db '/data/glm-5.3-flash',0
arg_model:      db '--model',0
arg_prompt:     db '--prompt',0
arg_tokens:     db '--tokens',0
arg_repeat:     db '--repeat',0

%macro EMBED_BIN 2
align 16
%1:
    incbin %2
%1_end:
%endmacro

EMBED_BIN bin_rmsnorm,      "build/k_glm_rmsnorm_bf16w.bin"
EMBED_BIN bin_hc_sinkhorn,  "build/k_glm_hc_sinkhorn.bin"
EMBED_BIN bin_hc_collapse,  "build/k_glm_hc_collapse.bin"
EMBED_BIN bin_hc_expand,    "build/k_glm_hc_expand_mix.bin"
EMBED_BIN bin_gemv_bf16,    "build/k_glm_gemv_bf16.bin"
EMBED_BIN bin_gemv_fp8,     "build/k_glm_gemv_fp8.bin"
EMBED_BIN bin_conv1d,       "build/k_glm_conv1d_silu.bin"
EMBED_BIN bin_kda_step,     "build/k_glm_kda_step.bin"
EMBED_BIN bin_mla_qabs,     "build/k_glm_mla_q_absorb.bin"
EMBED_BIN bin_mla_attn,     "build/k_glm_mla_attn.bin"
EMBED_BIN bin_mla_vexp,     "build/k_glm_mla_v_expand.bin"
EMBED_BIN bin_swiglu,       "build/k_glm_swiglu_clamp.bin"
EMBED_BIN bin_router,       "build/k_glm_router_288.bin"
EMBED_BIN bin_moe_gu,       "build/k_glm_moe_mxfp4_gu_swiglu.bin"
EMBED_BIN bin_moe_dn,       "build/k_glm_moe_mxfp4_dn_accum.bin"
EMBED_BIN bin_lamp_ar2,     "build/k_glm_lamport_ar_2gpu.bin"
EMBED_BIN bin_argmax,       "build/k_glm_argmax.bin"
EMBED_BIN bin_fill_u32,     "build/k_glm_fill_u32.bin"
EMBED_BIN bin_gemv_bf16_ks, "build/k_glm_gemv_bf16_ksplit.bin"
EMBED_BIN bin_hc_col_norm,  "build/k_glm_hc_collapse_rmsnorm.bin"
EMBED_BIN bin_hc_pre_proj,  "build/k_glm_hc_pre_proj.bin"
EMBED_BIN bin_bf16_3w,      "build/k_glm_gemv_bf16_3way.bin"
EMBED_BIN bin_bf16_ks3w,    "build/k_glm_gemv_bf16_ksplit_3way.bin"
EMBED_BIN bin_conv1d_3w,    "build/k_glm_conv1d_silu_3way.bin"

align 8
kernel_table:
    dq bin_rmsnorm,     bin_rmsnorm_end     - bin_rmsnorm
    dq bin_hc_sinkhorn, bin_hc_sinkhorn_end - bin_hc_sinkhorn
    dq bin_hc_collapse, bin_hc_collapse_end - bin_hc_collapse
    dq bin_hc_expand,   bin_hc_expand_end   - bin_hc_expand
    dq bin_gemv_bf16,   bin_gemv_bf16_end   - bin_gemv_bf16
    dq bin_gemv_fp8,    bin_gemv_fp8_end    - bin_gemv_fp8
    dq bin_conv1d,      bin_conv1d_end      - bin_conv1d
    dq bin_kda_step,    bin_kda_step_end    - bin_kda_step
    dq bin_mla_qabs,    bin_mla_qabs_end    - bin_mla_qabs
    dq bin_mla_attn,    bin_mla_attn_end    - bin_mla_attn
    dq bin_mla_vexp,    bin_mla_vexp_end    - bin_mla_vexp
    dq bin_swiglu,      bin_swiglu_end      - bin_swiglu
    dq bin_router,      bin_router_end      - bin_router
    dq bin_moe_gu,      bin_moe_gu_end      - bin_moe_gu
    dq bin_moe_dn,      bin_moe_dn_end      - bin_moe_dn
    dq bin_lamp_ar2,    bin_lamp_ar2_end    - bin_lamp_ar2
    dq bin_argmax,      bin_argmax_end      - bin_argmax
    dq bin_fill_u32,    bin_fill_u32_end    - bin_fill_u32
    dq bin_gemv_bf16_ks, bin_gemv_bf16_ks_end - bin_gemv_bf16_ks
    dq bin_hc_col_norm,  bin_hc_col_norm_end  - bin_hc_col_norm
    dq bin_hc_pre_proj,  bin_hc_pre_proj_end  - bin_hc_pre_proj
    dq bin_bf16_3w,      bin_bf16_3w_end      - bin_bf16_3w
    dq bin_bf16_ks3w,    bin_bf16_ks3w_end    - bin_bf16_ks3w
    dq bin_conv1d_3w,    bin_conv1d_3w_end    - bin_conv1d_3w

section .bss
alignb 64
g_kdesc:        resq KID_COUNT
g_gpu:          resb (GLM_EP_SIZE * Glm53GpuState_size)
g_model_dir:    resq 1
g_gen_tokens:   resd 1
g_repeat:       resd 1
g_prompt_len:   resd 1
g_lamp_slot:    resd 1
g_prompt_ids:   resd MAX_PROMPT
g_fp8_lut_host: resd 256
g_ts_start:     resq 2
g_ts_end:       resq 2
g_num_buf:      resb 32
g_embed_f32:    resd GLM_HIDDEN                     ; temp host buffer for BF16->F32 embed lookup

section .text

; --- Zero-libc I/O & helpers ---
print_str:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.l: cmp     byte [rsi + rdx], 0
    je      .w
    inc     rdx
    jmp     .l
.w: mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

print_u64:
    push    rbx
    push    rcx
    push    rdx
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .l
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .p
.l: xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .l
.p: mov     rdi, rbx
    call    print_str
    pop     rdx
    pop     rcx
    pop     rbx
    ret

streq_main:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .n
    test    al, al
    jz      .y
    inc     rdi
    inc     rsi
    jmp     .l
.y: mov     eax, 1
    ret
.n: xor     eax, eax
    ret

parse_u32_main:
    xor     eax, eax
.l: movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .l
.d: ret

; Build exact 256-entry OCP E4M3FN -> F32 LUT in g_fp8_lut_host
init_fp8_lut:
    lea     rdi, [g_fp8_lut_host]
    xor     ecx, ecx
.lp:
    mov     eax, ecx
    mov     edx, eax
    and     edx, 0x80
    shl     edx, 24                                 ; edx = sign bit in bit 31
    mov     r8d, eax
    shr     r8d, 3
    and     r8d, 0xF                                ; r8d = exp (0..15)
    mov     r9d, eax
    and     r9d, 0x7                                ; r9d = mant (0..7)

    test    r8d, r8d
    jz      .subnorm
    cmp     r8d, 15
    jne     .norm
    cmp     r9d, 7
    jne     .norm
    xor     eax, eax                                ; NaN -> 0.0f
    jmp     .st
.norm:
    add     r8d, 120                                ; bias 127 - 7 = 120
    shl     r8d, 23
    shl     r9d, 20
    mov     eax, edx
    or      eax, r8d
    or      eax, r9d
    jmp     .st
.subnorm:
    test    r9d, r9d
    jz      .zero
    ; mant * 2^-9: normalize mant (1..7)
    mov     r8d, 118                                ; 127 - 9 = 118
    bsr     r10d, r9d                               ; bit pos 0..2
    add     r8d, r10d                               ; exp = 118 + bsr(m)
    mov     r11d, 23
    sub     r11d, r10d
    push    rcx
    mov     ecx, r11d
    shl     r9d, cl
    pop     rcx
    and     r9d, 0x7FFFFF
    shl     r8d, 23
    mov     eax, edx
    or      eax, r8d
    or      eax, r9d
    jmp     .st
.zero:
    mov     eax, edx                                ; +-0.0f
.st:
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, 256
    jl      .lp
    ret

; get_gpu_state(edi=gpu) -> rax
get_gpu_state:
    movsxd  rax, edi
    imul    rax, rax, Glm53GpuState_size
    lea     rcx, [g_gpu]
    add     rax, rcx
    ret

; alloc_karg(edi=gpu, esi=bytes) -> rax (64B-aligned kernarg ptr from ring)
alloc_karg:
    call    get_gpu_state
    mov     rcx, [rax + Glm53GpuState.karg_cur]
    add     esi, 63
    and     esi, -64
    movsxd  rdx, esi
    add     rdx, rcx
    mov     [rax + Glm53GpuState.karg_cur], rdx
    mov     rax, rcx
    ret

; Load all 18 kernel binaries into executable shared GTT (+4 KiB guard pad via kfd_mgpu_alloc_shared)
load_kernels:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.lp:
    lea     r12, [kernel_table]
    mov     rax, rbx
    shl     rax, 4
    mov     r13, [r12 + rax]                        ; src
    mov     rdi, [r12 + rax + 8]                    ; len
    push    rdi
    call    kfd_mgpu_alloc_shared
    pop     rcx
    test    rax, rax
    jz      .fail
    lea     rdx, [g_kdesc]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r13
    rep     movsb
    inc     ebx
    cmp     ebx, KID_COUNT
    jl      .lp
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; Allocate per-GPU scratch & P2P Lamport inboxes
alloc_scratch_all:
    push    rbx
    push    r12
    push    r13
    xor     r12d, r12d
.glp:
    mov     edi, r12d
    call    get_gpu_state
    mov     rbx, rax

    %macro AVRAM 2
        mov     edi, r12d
        mov     rsi, (%2)
        mov     edx, KFD_ALLOC_VRAM_PUBLIC
        call    kfd_mgpu_alloc_vram
        mov     [rbx + Glm53GpuState.%1], rax
    %endmacro

    AVRAM streams,       (4 * 4096 * 4)
    AVRAM hc_norm,       (16384 * 4)
    AVRAM hc_proj,       4096
    AVRAM hc_pre,        4096
    AVRAM hc_post,       4096
    AVRAM hc_comb,       4096
    AVRAM x_col,         (4096 * 4)
    AVRAM x_norm,        (4096 * 4)
    AVRAM blk_out,       (4096 * 4)
    AVRAM kda_q,         (8192 * 4)
    AVRAM kda_k,         (8192 * 4)
    AVRAM kda_v,         (8192 * 4)
    AVRAM kda_fa,        4096
    AVRAM kda_g,         (8192 * 4)
    AVRAM kda_b,         4096
    AVRAM kda_ga,        4096
    AVRAM kda_og,        (8192 * 4)
    AVRAM kda_y,         (8192 * 4)
    AVRAM mla_qa,        (1536 * 4)
    AVRAM mla_q,         (16384 * 4)
    AVRAM mla_ckv,       4096
    AVRAM mla_qabs,      (32768 * 4)
    AVRAM mla_olat,      (32768 * 4)
    AVRAM mla_attnv,     (16384 * 4)
    AVRAM mlp_gate,      (16384 * 4)
    AVRAM mlp_up,        (12288 * 4)
    AVRAM router_logits, 4096
    AVRAM topk_ids,      4096
    AVRAM topk_w,        4096
    AVRAM sh_mid,        (2048 * 4)
    AVRAM sh_out,        (4096 * 4)
    AVRAM moe_local,     (4096 * 4)
    AVRAM fp8_lut,       4096
    AVRAM logits,        (GLM_VOCAB * 4 + 4096)
    AVRAM argmax_out,    4096
    AVRAM hc_mean_w,     4096
    AVRAM sh_id_zero,    4096
    AVRAM sh_w_one,      4096

    ; P2P Lamport 3-slot inbox (3 * 16384 = 49152 -> 65536 B)
    mov     edi, r12d
    mov     rsi, 65536
    call    kfd_mgpu_alloc_vram_p2p
    mov     [rbx + Glm53GpuState.inbox_p2p], rax

    ; Kernarg coherent GTT ring
    mov     rdi, KARG_RING_BYTES
    call    kfd_mgpu_alloc_shared
    mov     [rbx + Glm53GpuState.karg_base], rax
    mov     [rbx + Glm53GpuState.karg_cur], rax

    ; Copy FP8 LUT + constant helper vectors to VRAM
    mov     rdi, [rbx + Glm53GpuState.fp8_lut]
    lea     rsi, [g_fp8_lut_host]
    mov     ecx, 256
    rep     movsd

    mov     rdi, [rbx + Glm53GpuState.hc_mean_w]
    mov     dword [rdi],      0x3E800000            ; 0.25f
    mov     dword [rdi + 4],  0x3E800000
    mov     dword [rdi + 8],  0x3E800000
    mov     dword [rdi + 12], 0x3E800000

    mov     rdi, [rbx + Glm53GpuState.sh_id_zero]
    mov     dword [rdi], 0
    mov     rdi, [rbx + Glm53GpuState.sh_w_one]
    mov     dword [rdi], 0x3F800000                 ; 1.0f

    inc     r12d
    cmp     r12d, GLM_EP_SIZE
    jl      .glp
    pop     r13
    pop     r12
    pop     rbx
    ret

; Helper: enqueue_fill(edi=gpu, rsi=dst, edx=count_u32, ecx=val_u32)
enqueue_fill:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
    mov     ebx, ecx
    mov     esi, 16
    call    alloc_karg
    mov     [rax], r13
    mov     [rax + 8], r14d
    mov     [rax + 12], ebx
    mov     edx, r14d
    add     edx, 255
    and     edx, -256                               ; grid_x
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_FILL_U32*8]
    mov     rcx, rdx                                ; grid_x
    mov     rdx, rax                                ; karg
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Reset all KDA states, conv states, and Lamport inboxes between runs
reset_states:
    push    rbx
    push    r12
    push    r13
    mov     dword [g_lamp_slot], 0
    xor     r12d, r12d
.glp:
    mov     edi, r12d
    call    get_gpu_state
    mov     qword [rax + Glm53GpuState.karg_cur], 0
    mov     rcx, [rax + Glm53GpuState.karg_base]
    mov     [rax + Glm53GpuState.karg_cur], rcx

    ; Fill 3-slot Lamport inbox (49152 B = 12288 u32) with 0x80000000 (-0.0f sentinel)
    mov     edi, r12d
    mov     rsi, [rax + Glm53GpuState.inbox_p2p]
    mov     edx, 12288
    mov     ecx, 0x80000000
    call    enqueue_fill

    xor     r13d, r13d
.llp:
    mov     edi, r12d
    mov     esi, r13d
    call    glm53_get_layer
    mov     rbx, rax
    cmp     dword [rbx + Glm53Layer.is_mla], 0
    jne     .nx_l
    mov     edi, r12d
    mov     rsi, [rbx + Glm53Layer.kda_conv_q_st]
    mov     edx, 16384
    xor     ecx, ecx
    call    enqueue_fill
    mov     edi, r12d
    mov     rsi, [rbx + Glm53Layer.kda_conv_k_st]
    mov     edx, 16384
    xor     ecx, ecx
    call    enqueue_fill
    mov     edi, r12d
    mov     rsi, [rbx + Glm53Layer.kda_conv_v_st]
    mov     edx, 16384
    xor     ecx, ecx
    call    enqueue_fill
    mov     edi, r12d
    mov     rsi, [rbx + Glm53Layer.kda_state]
    mov     edx, 524288
    xor     ecx, ecx
    call    enqueue_fill
.nx_l:
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .llp
    inc     r12d
    cmp     r12d, GLM_EP_SIZE
    jl      .glp

    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    pop     r13
    pop     r12
    pop     rbx
    ret

; Convenience enqueue helpers (all take edi=gpu, ...):
; enq_rmsnorm(edi=gpu, rsi=y, rdx=x, rcx=w_or_0, r8d=dim)
enq_rmsnorm:
    xor     r9d, r9d
    jmp     enq_rmsnorm_ex
enq_rmsnorm_nobar:
    mov     r9d, 1
enq_rmsnorm_ex:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    r9
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     ebx, r8d
    mov     esi, 32
    call    alloc_karg
    mov     [rax],      r13
    mov     [rax + 8],  r14
    mov     [rax + 16], r15
    mov     [rax + 24], ebx
    mov     dword [rax + 28], GLM_RMS_EPS_F32
    pop     r10
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_RMSNORM*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    test    r10d, r10d
    jnz     .nb
    call    kfd_mgpu_enqueue_norel
    jmp     .ret
.nb:
    call    kfd_mgpu_enqueue_norel
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_gemv_bf16(edi=gpu, rsi=y, rdx=x, rcx=W, r8d=N, r9d=K)
; Automatically selects 8-wave K-split for small N <= 288 && K >= 2048,
; else 4-row/wave B128 GEMV!
enq_gemv_bf16:
    xor     r10d, r10d
    jmp     enq_gemv_bf16_ex
enq_gemv_bf16_nobar:
    mov     r10d, 1
enq_gemv_bf16_ex:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    r10
    push    r9
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     ebx, r8d
    mov     esi, 32
    call    alloc_karg
    pop     r9                                      ; K
    pop     r10                                     ; nobar flag
    mov     [rax],      r13
    mov     [rax + 8],  r14
    mov     [rax + 16], r15
    mov     [rax + 24], ebx
    mov     [rax + 28], r9d
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rdx, rax
    ; Check if N <= 288 && K >= 2048 -> K-split 8-wave/row
    cmp     ebx, 288
    ja      .use_4row
    cmp     r9d, 2048
    jb      .use_4row
    mov     rsi, [rcx + KID_GEMV_BF16_KS*8]
    mov     ecx, ebx
    shl     ecx, 8                                  ; N * 256
    mov     r8d, 256
    mov     r9d, 32
    jmp     .do_enq
.use_4row:
    mov     rsi, [rcx + KID_GEMV_BF16*8]
    mov     ecx, ebx
    shl     ecx, 3                                  ; (N / 4) * 32
    mov     r8d, 32
    xor     r9d, r9d
.do_enq:
    test    r10d, r10d
    jnz     .nb
    call    kfd_mgpu_enqueue_norel
    jmp     .ret
.nb:
    call    kfd_mgpu_enqueue_norel
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_gemv_fp8(edi=gpu, rsi=y, rdx=x, rcx=W, r8=S, r9d=N, [rsp+8]=K)
enq_gemv_fp8:
    xor     r11d, r11d
    jmp     enq_gemv_fp8_ex
enq_gemv_fp8_nobar:
    mov     r11d, 1
enq_gemv_fp8_ex:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r10d, [rsp + 48]                        ; K (5 pushes * 8 + ret 8 = 48)
    push    r11
    push    r10
    push    r9
    push    r8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     esi, 48
    call    alloc_karg
    pop     r8
    pop     r9
    pop     r10
    pop     r11
    mov     [rax],      r13
    mov     [rax + 8],  r14
    mov     [rax + 16], r15
    mov     [rax + 24], r8
    mov     qword [rax + 32], 0                     ; fp8_lut unused (hardware V_CVT_PK_F32_FP8)
    mov     [rax + 40], r9d
    mov     [rax + 44], r10d
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_GEMV_FP8*8]
    mov     rdx, rax
    mov     ecx, r9d
    shl     ecx, 3                                  ; (N / 4) * 32
    mov     r8d, 32
    xor     r9d, r9d                                ; lds_bytes = 0!
    test    r11d, r11d
    jnz     .nb
    call    kfd_mgpu_enqueue_norel
    jmp     .ret
.nb:
    call    kfd_mgpu_enqueue_norel
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_hc_pre_norm(edi=gpu, rsi=fn, rdx=base, rcx=scale, r8=norm_w)
; Runs unweighted RMSNorm(streams[16384]) -> fn @ hc_norm -> Sinkhorn
;   -> Fused Collapse+RMSNorm -> x_norm[4096]!
enq_hc_pre_norm:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    r8                                      ; [rsp] = norm_w
    mov     r12d, edi
    mov     r13, rsi                                ; fn
    mov     r14, rdx                                ; base
    mov     r15, rcx                                ; scale
    call    get_gpu_state
    mov     rbx, rax

    ; 1+2. Fused Unweighted RMSNorm(streams[16384]) + hc_proj[24] = fn @ hc_norm
    mov     edi, r12d
    mov     esi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.hc_proj]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax + 8],  rcx
    mov     [rax + 16], r13
    mov     dword [rax + 24], GLM_HC_OUT
    mov     dword [rax + 28], GLM_HC_FLAT
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_HC_PRE_PROJ*8]
    mov     rdx, rax
    mov     ecx, (GLM_HC_OUT * 256)
    mov     r8d, 256
    mov     r9d, 64
    call    kfd_mgpu_enqueue_norel

    ; 3. Sinkhorn-Knopp -> hc_pre, hc_post, hc_comb
    mov     edi, r12d
    mov     esi, 48
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.hc_pre]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.hc_post]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_comb]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_proj]
    mov     [rax + 24], rcx
    mov     [rax + 32], r14
    mov     [rax + 40], r15
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_HC_SINKHORN*8]
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; 4. Fused Collapse + RMSNorm -> x_norm[4096]
    mov     edi, r12d
    mov     esi, 48
    call    alloc_karg
    pop     r8                                      ; norm_w
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_pre]
    mov     [rax + 16], rcx
    mov     [rax + 24], r8
    mov     dword [rax + 32], GLM_HIDDEN
    mov     dword [rax + 36], GLM_RMS_EPS_F32
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_HC_COL_NORM*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 16416
    call    kfd_mgpu_enqueue_norel

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_lamport_ar2_hc(edi=gpu, rsi=shared_in_or_0, edx=slot)
; Reduces moe_local[4096] across GPUs 0 & 1 (+ optional shared_in) AND
; applies fused mHC Post-Mix directly into streams[4, 4096] in-place!
enq_lamport_ar2:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                               ; gpu
    mov     r13, rsi                                ; shared_in (0 or ptr)
    mov     r14d, edx                               ; cur_slot
    call    get_gpu_state
    mov     rbx, rax
    mov     edi, r12d
    xor     edi, 1
    call    get_gpu_state
    mov     r10, [rax + Glm53GpuState.inbox_p2p]    ; peer_inbox
    push    r10
    mov     edi, r12d
    mov     esi, 64
    call    alloc_karg
    pop     r10
    mov     rcx, [rbx + Glm53GpuState.streams]      ; out_ptr = streams (fused mHC!)
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.moe_local]
    mov     [rax + 8],  rcx
    mov     [rax + 16], r13
    mov     rcx, [rbx + Glm53GpuState.inbox_p2p]
    mov     [rax + 24], rcx
    mov     [rax + 32], r10
    mov     [rax + 40], r14d                        ; cur_slot
    mov     ecx, r14d
    add     ecx, 2
    cmp     ecx, 3
    jb      .clr_ok
    sub     ecx, 3
.clr_ok:
    mov     [rax + 44], ecx                         ; clr_slot = (cur + 2) % 3
    mov     rcx, [rbx + Glm53GpuState.hc_post]
    mov     [rax + 48], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_comb]
    mov     [rax + 56], rcx
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_LAMP_AR2*8]
    mov     rdx, rax
    mov     ecx, 1024
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_hc_post(edi=gpu) -> updates streams in-place from blk_out, hc_post, hc_comb
enq_hc_post:
    push    rbx
    push    r12
    mov     r12d, edi
    call    get_gpu_state
    mov     rbx, rax
    mov     edi, r12d
    mov     esi, 40
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.blk_out]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_post]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_comb]
    mov     [rax + 24], rcx
    mov     dword [rax + 32], GLM_HIDDEN
    mov     dword [rax + 36], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_HC_EXPAND*8]
    mov     rdx, rax
    mov     ecx, GLM_HIDDEN
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    pop     r12
    pop     rbx
    ret

; Run one full token step(edi=tok_id, esi=pos) -> eax = next_tok_id (or -1 on timeout)
run_token_step:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                                 ; [rsp]=tok_id, [rsp+4]=pos, [rsp+8]=il
    mov     [rsp], edi
    mov     [rsp + 4], esi

    ; 1. Host embed lookup: convert BF16 embed_tokens[tok_id, 0..4095] -> g_embed_f32
    mov     eax, edi
    movsxd  rax, eax
    shl     rax, 13                                 ; tok_id * 4096 * 2 B
    add     rax, [g_glm_embed_host]
    lea     rdi, [g_embed_f32]
    xor     ecx, ecx
.emb_lp:
    movzx   edx, word [rax + rcx*2]
    shl     edx, 16
    mov     [rdi + rcx*4], edx
    inc     ecx
    cmp     ecx, GLM_HIDDEN
    jl      .emb_lp

    ; Copy 4 identical copies into streams[0..3] on BOTH GPUs & reset kernarg cursor
    xor     r12d, r12d
.cp_emb_gpu:
    mov     edi, r12d
    call    get_gpu_state
    mov     rcx, [rax + Glm53GpuState.karg_base]
    mov     [rax + Glm53GpuState.karg_cur], rcx
    mov     r13, [rax + Glm53GpuState.streams]
    xor     r14d, r14d
.cp_s:
    mov     rdi, r13
    lea     rsi, [g_embed_f32]
    mov     ecx, GLM_HIDDEN
    rep     movsd
    add     r13, (GLM_HIDDEN * 4)
    inc     r14d
    cmp     r14d, GLM_HC_MULT
    jl      .cp_s
    inc     r12d
    cmp     r12d, GLM_EP_SIZE
    jl      .cp_emb_gpu

    ; 2. 45-Layer Transformer Loop
    mov     dword [rsp + 8], 0
.layer_lp:
    mov     r15d, [rsp + 8]                         ; r15d = il (0..44)

    ; Enqueue attention + MLP on BOTH GPUs (0 and 1)
    xor     r12d, r12d
.gpu_layer_lp:
    mov     edi, r12d
    call    get_gpu_state
    mov     rbx, rax                                ; rbx = GpuState*
    mov     edi, r12d
    mov     esi, r15d
    call    glm53_get_layer
    mov     r13, rax                                ; r13 = Glm53Layer*

    ; --- A. mHC Attention Pre + fused input_layernorm -> x_norm ---
    mov     edi, r12d
    mov     rsi, [r13 + Glm53Layer.hc_attn_fn]
    mov     rdx, [r13 + Glm53Layer.hc_attn_base]
    mov     rcx, [r13 + Glm53Layer.hc_attn_scale]
    mov     r8,  [r13 + Glm53Layer.in_norm]
    call    enq_hc_pre_norm

    ; --- B. Self-Attention (KDA or MLA) ---
    cmp     dword [r13 + Glm53Layer.is_mla], 0
    jne     .do_mla

    ; === KDA Linear Attention (TP2: 32 heads / 4096 dim per GPU, FUSED!) ===
    ; 1. Fused 3-way q_proj + k_proj + v_proj [4096, 4096]
    mov     edi, r12d
    mov     esi, 80
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.kda_q]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.kda_q_proj]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_k]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.kda_k_proj]
    mov     [rax + 40], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_v]
    mov     [rax + 48], rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 56], rcx
    mov     rcx, [r13 + Glm53Layer.kda_v_proj]
    mov     [rax + 64], rcx
    mov     dword [rax + 72], GLM_KDA_DIM_LOCAL
    mov     dword [rax + 76], GLM_HIDDEN
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_GEMV_BF16_3W*8]
    mov     rdx, rax
    mov     ecx, (3 * (GLM_KDA_DIM_LOCAL / 4) * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel

    ; 2. Fused 3-way K-split f_a[128] + g_a[128] + b_proj[32]
    mov     edi, r12d
    mov     esi, 64
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.kda_fa]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.kda_f_a]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_ga]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.kda_g_a]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_b]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.kda_b_proj]
    mov     [rax + 48], rcx
    mov     dword [rax + 56], GLM_HIDDEN
    mov     dword [rax + 60], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_GEMV_BF16_KS3W*8]
    mov     rdx, rax
    mov     ecx, (288 * 256)
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue_norel

    ; 3. Fused 3-way conv1d_silu(q, k, v)
    mov     edi, r12d
    mov     esi, 80
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.kda_q]
    mov     [rax],      rcx
    mov     rcx, [r13 + Glm53Layer.kda_conv_q_st]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.kda_q_conv]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_k]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.kda_conv_k_st]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.kda_k_conv]
    mov     [rax + 40], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_v]
    mov     [rax + 48], rcx
    mov     rcx, [r13 + Glm53Layer.kda_conv_v_st]
    mov     [rax + 56], rcx
    mov     rcx, [r13 + Glm53Layer.kda_v_conv]
    mov     [rax + 64], rcx
    mov     dword [rax + 72], GLM_KDA_DIM_LOCAL
    mov     dword [rax + 76], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_CONV1D_3W*8]
    mov     rdx, rax
    mov     ecx, (3 * GLM_KDA_DIM_LOCAL)
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel

    ; 4. Fused 2-way f_b + g_b [4096, 128]
    mov     edi, r12d
    mov     esi, 80
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.kda_g]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.kda_fa]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.kda_f_b]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_og]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_ga]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.kda_g_b]
    mov     [rax + 40], rcx
    mov     qword [rax + 48], 0
    mov     qword [rax + 56], 0
    mov     qword [rax + 64], 0
    mov     dword [rax + 72], GLM_KDA_DIM_LOCAL
    mov     dword [rax + 76], GLM_KDA_HDIM
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_GEMV_BF16_3W*8]
    mov     rdx, rax
    mov     ecx, (2 * (GLM_KDA_DIM_LOCAL / 4) * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel

    ; Fused KDA recurrent step (32 local heads) + gated RMSNorm -> kda_y
    mov     edi, r12d
    mov     esi, 96
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.kda_y]
    mov     [rax],      rcx
    mov     rcx, [r13 + Glm53Layer.kda_state]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.kda_q]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_k]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_v]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_g]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.kda_dt_bias]
    mov     [rax + 48], rcx
    mov     rcx, [r13 + Glm53Layer.kda_a_log]
    mov     [rax + 56], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_b]
    mov     [rax + 64], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_og]
    mov     [rax + 72], rcx
    mov     rcx, [r13 + Glm53Layer.kda_o_norm]
    mov     [rax + 80], rcx
    mov     qword [rax + 88], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_KDA_STEP*8]
    mov     rdx, rax
    mov     ecx, (GLM_KDA_HEADS_LOCAL * GLM_KDA_HDIM)
    mov     r8d, GLM_KDA_HDIM
    mov     r9d, 1600
    call    kfd_mgpu_enqueue_norel

    ; TP2 partial o_proj [4096, 4096] -> moe_local, then 1-hop Lamport AR -> blk_out!
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.moe_local]
    mov     rdx, [rbx + Glm53GpuState.kda_y]
    mov     rcx, [r13 + Glm53Layer.kda_o_proj]
    mov     r8d, GLM_HIDDEN
    mov     r9d, GLM_KDA_DIM_LOCAL
    call    enq_gemv_bf16

    mov     edi, r12d
    xor     esi, esi                                ; shared_in = 0
    mov     edx, [g_lamp_slot]                      ; attn slot
    call    enq_lamport_ar2
    jmp     .after_attn

.do_mla:
    ; === MLA NoPE Full Attention ===
    ; Group 1 (concurrent): q_a_proj (FP8 [1536, 4096]) + kv_a_proj (FP8 [512, 4096])
    push    qword GLM_HIDDEN
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mla_qa]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [r13 + Glm53Layer.mla_qa_w]
    mov     r8,  [r13 + Glm53Layer.mla_qa_s]
    mov     r9d, GLM_MLA_Q_RANK
    call    enq_gemv_fp8
    add     rsp, 8

    push    qword GLM_HIDDEN
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mla_ckv]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [r13 + Glm53Layer.mla_kva_w]
    mov     r8,  [r13 + Glm53Layer.mla_kva_s]
    mov     r9d, GLM_MLA_KV_RANK
    call    enq_gemv_fp8_nobar
    add     rsp, 8

    ; Group 2 (concurrent): q_a_layernorm + kv_a_layernorm
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mla_qa]
    mov     rdx, [rbx + Glm53GpuState.mla_qa]
    mov     rcx, [r13 + Glm53Layer.mla_qa_norm]
    mov     r8d, GLM_MLA_Q_RANK
    call    enq_rmsnorm

    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mla_ckv]
    mov     rdx, [rbx + Glm53GpuState.mla_ckv]
    mov     rcx, [r13 + Glm53Layer.mla_kva_norm]
    mov     r8d, GLM_MLA_KV_RANK
    call    enq_rmsnorm_nobar

    ; q_b_proj (TP2 FP8 [8192, 1536])
    push    qword GLM_MLA_Q_RANK
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mla_q]
    mov     rdx, [rbx + Glm53GpuState.mla_qa]
    mov     rcx, [r13 + Glm53Layer.mla_qb_w]
    mov     r8,  [r13 + Glm53Layer.mla_qb_s]
    mov     r9d, GLM_MLA_Q_DIM_LOCAL
    call    enq_gemv_fp8
    add     rsp, 8

    ; Q absorption (TP2: 32 local heads -> 256 WGs of 64)
    mov     edi, r12d
    mov     esi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_qabs]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.mla_q]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.mla_kvb_w]
    mov     [rax + 16], rcx
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MLA_Q_ABS*8]
    mov     rdx, rax
    mov     ecx, (256 * 64)
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; Latent attention (TP2: 32 local heads)
    mov     edi, r12d
    mov     esi, 40
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_olat]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.mla_qabs]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.mla_ckv]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.mla_kv_cache]
    mov     [rax + 24], rcx
    mov     ecx, [rsp + 4]                          ; pos
    mov     [rax + 32], ecx
    mov     dword [rax + 36], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MLA_ATTN*8]
    mov     rdx, rax
    mov     ecx, (GLM_MLA_HEADS_LOCAL * 64)
    mov     r8d, 64
    mov     r9d, 16
    call    kfd_mgpu_enqueue

    ; V expansion (TP2: 32 local heads -> 8192 rows)
    mov     edi, r12d
    mov     esi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_attnv]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.mla_olat]
    mov     [rax + 8],  rcx
    mov     rcx, [r13 + Glm53Layer.mla_kvb_w]
    mov     [rax + 16], rcx
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MLA_V_EXP*8]
    mov     rdx, rax
    mov     ecx, (GLM_MLA_Q_DIM_LOCAL * 32)
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; TP2 partial o_proj (FP8 [4096, 8192]) -> moe_local, then 1-hop Lamport AR -> blk_out!
    push    qword GLM_MLA_Q_DIM_LOCAL
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.moe_local]
    mov     rdx, [rbx + Glm53GpuState.mla_attnv]
    mov     rcx, [r13 + Glm53Layer.mla_o_w]
    mov     r8,  [r13 + Glm53Layer.mla_o_s]
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8
    add     rsp, 8

    mov     edi, r12d
    xor     esi, esi                                ; shared_in = 0
    mov     edx, [g_lamp_slot]                      ; attn slot
    call    enq_lamport_ar2

.after_attn:
    ; --- C. (mHC Attention Post already fused into Attention Lamport AR!)
    ;        mHC FFN Pre + fused post_attention_layernorm ---
    mov     edi, r12d
    mov     rsi, [r13 + Glm53Layer.hc_ffn_fn]
    mov     rdx, [r13 + Glm53Layer.hc_ffn_base]
    mov     rcx, [r13 + Glm53Layer.hc_ffn_scale]
    mov     r8,  [r13 + Glm53Layer.post_norm]
    call    enq_hc_pre_norm

    ; --- D. MLP (Dense L0..L2 or MoE L3..L44) ---
    cmp     dword [r13 + Glm53Layer.is_dense], 0
    je      .do_moe

    ; === Dense FP8 MLP (L0..L2, TP2: 6144 inter/GPU) ===
    push    qword GLM_HIDDEN
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mlp_gate]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [r13 + Glm53Layer.dense_g_w]
    mov     r8,  [r13 + Glm53Layer.dense_g_s]
    mov     r9d, GLM_DENSE_INTER_LOCAL
    call    enq_gemv_fp8
    add     rsp, 8

    push    qword GLM_HIDDEN
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.mlp_up]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [r13 + Glm53Layer.dense_u_w]
    mov     r8,  [r13 + Glm53Layer.dense_u_s]
    mov     r9d, GLM_DENSE_INTER_LOCAL
    call    enq_gemv_fp8_nobar
    add     rsp, 8

    mov     edi, r12d
    mov     esi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax],      rcx
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.mlp_up]
    mov     [rax + 16], rcx
    mov     dword [rax + 24], GLM_DENSE_INTER_LOCAL
    mov     dword [rax + 28], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_SWIGLU_CLAMP*8]
    mov     rdx, rax
    mov     ecx, GLM_DENSE_INTER_LOCAL
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    push    qword GLM_DENSE_INTER_LOCAL
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.moe_local]
    mov     rdx, [rbx + Glm53GpuState.mlp_gate]
    mov     rcx, [r13 + Glm53Layer.dense_d_w]
    mov     r8,  [r13 + Glm53Layer.dense_d_s]
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8
    add     rsp, 8

    ; 1-hop Lamport AR for TP2 Dense MLP (slot = (g_lamp_slot + 1) % 3)
    mov     edx, [g_lamp_slot]
    inc     edx
    cmp     edx, 3
    jb      .d_sl_ok
    xor     edx, edx
.d_sl_ok:
    mov     edi, r12d
    xor     esi, esi                                ; shared_in = 0
    call    enq_lamport_ar2
    jmp     .after_mlp

.do_moe:
    ; === Sparse MoE (288E top-8 EP2 + 1 Shared Expert, Quark MXFP4) ===
    ; Group 1 (concurrent, both read x_norm!): Router GEMV [288, 4096] + Shared Gate+Up+SwiGLU
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.router_logits]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [r13 + Glm53Layer.moe_gate_w]
    mov     r8d, GLM_N_EXPERT
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_bf16

    mov     edi, r12d
    mov     esi, 64
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.sh_mid]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.sh_id_zero]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.sh_g_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.sh_g_s]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.sh_u_w]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.sh_u_s]
    mov     [rax + 48], rcx
    mov     dword [rax + 56], 1
    mov     dword [rax + 60], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MOE_GU*8]
    mov     rdx, rax
    mov     ecx, (GLM_MOE_INTER * 32)
    mov     r8d, 32
    mov     r9d, 64
    call    kfd_mgpu_enqueue

    ; Group 2 (concurrent!): Top-8 Router + Shared Expert Down -> sh_out
    mov     edi, r12d
    mov     esi, 48
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.topk_w]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.router_logits]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.moe_gate_bias]
    mov     [rax + 24], rcx
    mov     [rax + 32], r12d                        ; ep_rank
    mov     dword [rax + 36], GLM_EXPERTS_PER_GPU   ; 144
    mov     dword [rax + 40], GLM_ROUTED_SCALE_F32  ; 2.5f
    mov     dword [rax + 44], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_ROUTER_288*8]
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    mov     edi, r12d
    mov     esi, 56
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.sh_out]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.sh_mid]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.sh_id_zero]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_w_one]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.sh_d_w]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.sh_d_s]
    mov     [rax + 40], rcx
    mov     dword [rax + 48], 1
    mov     dword [rax + 52], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MOE_DN*8]
    mov     rdx, rax
    mov     ecx, (GLM_HIDDEN * 32)
    mov     r8d, 32
    mov     r9d, 64
    call    kfd_mgpu_enqueue

    ; 3. Routed experts Gate+Up+SwiGLU (8 slots)
    mov     edi, r12d
    mov     esi, 64
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.exp_g_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.exp_g_s]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.exp_u_w]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.exp_u_s]
    mov     [rax + 48], rcx
    mov     dword [rax + 56], GLM_N_EXPERT_USED
    mov     dword [rax + 60], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MOE_GU*8]
    mov     rdx, rax
    mov     ecx, (GLM_N_EXPERT_USED * GLM_MOE_INTER * 32)
    mov     r8d, 32
    mov     r9d, 64
    call    kfd_mgpu_enqueue

    ; 4. Routed experts Down+Accum (8 slots) -> moe_local
    mov     edi, r12d
    mov     esi, 56
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.moe_local]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.topk_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.exp_d_w]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.exp_d_s]
    mov     [rax + 40], rcx
    mov     dword [rax + 48], GLM_N_EXPERT_USED
    mov     dword [rax + 52], 0
    mov     edi, r12d
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_MOE_DN*8]
    mov     rdx, rax
    mov     ecx, (GLM_HIDDEN * 32)
    mov     r8d, 32
    mov     r9d, 64
    call    kfd_mgpu_enqueue

    ; 7. 2-GPU Zero-Host-Sync Lamport AllReduce + Shared Add -> blk_out (slot = (g_lamp_slot + 1) % 3)
    mov     edx, [g_lamp_slot]
    inc     edx
    cmp     edx, 3
    jb      .m_sl_ok
    xor     edx, edx
.m_sl_ok:
    mov     edi, r12d
    mov     rsi, [rbx + Glm53GpuState.sh_out]
    call    enq_lamport_ar2

.after_mlp:
    ; --- E. (mHC FFN Post already fused into MLP Lamport AR!) ---

    inc     r12d
    cmp     r12d, GLM_EP_SIZE
    jl      .gpu_layer_lp

    ; Advance Lamport slot by 2 (1 for TP2 Attn AR, 1 for TP2 Dense / EP2 MoE AR)
    mov     eax, [g_lamp_slot]
    add     eax, 2
    cmp     eax, 3
    jb      .sl_ok
    sub     eax, 3
.sl_ok:
    mov     [g_lamp_slot], eax

.next_layer:
    inc     dword [rsp + 8]
    cmp     dword [rsp + 8], GLM_N_LAYER
    jl      .layer_lp

    ; 3. Final Head on GPU 0: mean(streams) -> final_norm -> lm_head -> argmax
    xor     edi, edi
    call    get_gpu_state
    mov     rbx, rax

    ; Fused mean(streams) Collapse + Final RMSNorm -> x_norm
    xor     edi, edi
    mov     esi, 48
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_mean_w]
    mov     [rax + 16], rcx
    mov     rcx, [g_glm_final_norm]
    mov     [rax + 24], rcx
    mov     dword [rax + 32], GLM_HIDDEN
    mov     dword [rax + 36], GLM_RMS_EPS_F32
    xor     edi, edi
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_HC_COL_NORM*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 16416
    call    kfd_mgpu_enqueue_norel

    ; LM head BF16 GEMV [154880, 4096] -> logits
    xor     edi, edi
    mov     rsi, [rbx + Glm53GpuState.logits]
    mov     rdx, [rbx + Glm53GpuState.x_norm]
    mov     rcx, [g_glm_lm_head]
    mov     r8d, GLM_VOCAB
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_bf16

    ; Argmax -> argmax_out[0]
    xor     edi, edi
    mov     esi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.argmax_out]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.logits]
    mov     [rax + 8],  rcx
    mov     dword [rax + 16], GLM_VOCAB
    mov     dword [rax + 20], 0
    xor     edi, edi
    lea     rcx, [g_kdesc]
    mov     rsi, [rcx + KID_ARGMAX*8]
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 64
    call    kfd_mgpu_enqueue_sys

    ; Kick & sync ONCE for the entire token!
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .sync_fail

    mov     rcx, [rbx + Glm53GpuState.argmax_out]
    mov     eax, [rcx]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.sync_fail:
    lea     rdi, [msg_sync_err]
    call    print_str
    mov     eax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Parse CSV prompt IDs into g_prompt_ids
parse_prompt_csv:
    xor     ecx, ecx
.lp:
    cmp     byte [rdi], 0
    je      .done
    cmp     ecx, MAX_PROMPT
    jae     .done
    push    rcx
    call    parse_u32_main
    pop     rcx
    lea     rdx, [g_prompt_ids]
    mov     [rdx + rcx*4], eax
    inc     ecx
    cmp     byte [rdi], ','
    jne     .done
    inc     rdi
    jmp     .lp
.done:
    mov     [g_prompt_len], ecx
    ret

_start:
    ; Defaults
    lea     rax, [def_model_dir]
    mov     [g_model_dir], rax
    mov     dword [g_gen_tokens], 32
    mov     dword [g_repeat], 2
    ; Default prompt: [154820, 9707] (BOS/pad + "Hello")
    mov     dword [g_prompt_ids],     154820
    mov     dword [g_prompt_ids + 4], 9707
    mov     dword [g_prompt_len],     2

    ; Parse argv
    mov     r12, [rsp]                              ; argc
    lea     r13, [rsp + 8]                          ; argv
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [arg_model]
    call    streq_main
    test    eax, eax
    jz      .a_pr
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rax, [r13 + rbx*8]
    mov     [g_model_dir], rax
    jmp     .a_nx
.a_pr:
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [arg_prompt]
    call    streq_main
    test    eax, eax
    jz      .a_tok
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx*8]
    call    parse_prompt_csv
    jmp     .a_nx
.a_tok:
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [arg_tokens]
    call    streq_main
    test    eax, eax
    jz      .a_rep
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx*8]
    call    parse_u32_main
    mov     [g_gen_tokens], eax
    jmp     .a_nx
.a_rep:
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [arg_repeat]
    call    streq_main
    test    eax, eax
    jz      .a_nx
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx*8]
    call    parse_u32_main
    mov     [g_repeat], eax
.a_nx:
    inc     rbx
    jmp     .arg_lp

.args_done:
    lea     rdi, [msg_banner]
    call    print_str

    call    init_fp8_lut

    ; Init 2x gfx1250 DPX KFD
    mov     edi, GLM_EP_SIZE
    call    kfd_mgpu_init
    test    rax, rax
    js      .err_init

    call    load_kernels
    test    rax, rax
    js      .err_init

    call    alloc_scratch_all

    lea     rdi, [msg_init_ok]
    call    print_str

    ; Load 62 safetensors shards
    mov     rdi, [g_model_dir]
    call    glm53_load_model
    test    rax, rax
    js      .err_load

    lea     rdi, [msg_load_ok]
    call    print_str

    ; Print per-GPU VRAM usage
    xor     ebx, ebx
.pv_lp:
    lea     rdi, [msg_vram_1]
    call    print_str
    mov     edi, ebx
    call    print_u64
    lea     rdi, [msg_vram_2]
    call    print_str
    lea     rcx, [g_glm_vram_per_gpu]
    mov     rdi, [rcx + rbx*8]
    shr     rdi, 20
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str
    inc     ebx
    cmp     ebx, GLM_EP_SIZE
    jl      .pv_lp

    ; Run g_repeat back-to-back identical greedy decode passes
    xor     r12d, r12d                              ; run = 0..g_repeat-1
.rep_lp:
    call    reset_states

    lea     rdi, [msg_run_hdr]
    call    print_str
    mov     edi, r12d
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    ; Prefill prompt tokens (0 .. prompt_len-1)
    xor     r13d, r13d                              ; pos = 0
    xor     r14d, r14d                              ; last_out_tok
.pf_lp:
    lea     rcx, [g_prompt_ids]
    mov     edi, [rcx + r13*4]
    mov     esi, r13d
    call    run_token_step
    test    eax, eax
    js      .err_sync
    mov     r14d, eax
    inc     r13d
    cmp     r13d, [g_prompt_len]
    jl      .pf_lp

    ; Decode g_gen_tokens tokens (timed with CLOCK_MONOTONIC)
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts_start]
    syscall

    xor     r15d, r15d                              ; gen_step = 0
.dec_lp:
    ; Print token r14d
    lea     rdi, [msg_tok_pfx]
    call    print_str
    mov     edi, r15d
    call    print_u64
    lea     rdi, [msg_sp]
    call    print_str
    mov     edi, r14d
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    inc     r15d
    cmp     r15d, [g_gen_tokens]
    jge     .dec_done

    mov     edi, r14d
    mov     esi, r13d
    call    run_token_step
    test    eax, eax
    js      .err_sync
    mov     r14d, eax
    inc     r13d
    jmp     .dec_lp

.dec_done:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts_end]
    syscall

    ; elapsed_ms = (end_s - start_s)*1000 + (end_ns - start_ns)/1000000
    mov     rax, [g_ts_end]
    sub     rax, [g_ts_start]
    imul    rax, rax, 1000
    mov     rcx, [g_ts_end + 8]
    sub     rcx, [g_ts_start + 8]
    push    rax
    mov     rax, rcx
    cqo
    mov     rcx, 1000000
    idiv    rcx
    pop     rdx
    add     rax, rdx
    mov     r14, rax

    lea     rdi, [msg_done_1]
    call    print_str
    mov     edi, r12d
    call    print_u64
    lea     rdi, [msg_done_2]
    call    print_str
    mov     edi, r15d
    call    print_u64
    lea     rdi, [msg_done_3]
    call    print_str
    mov     rdi, r14
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    inc     r12d
    cmp     r12d, [g_repeat]
    jl      .rep_lp

    call    kfd_mgpu_fini
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

.err_init:
    lea     rdi, [msg_init_err]
    call    print_str
    mov     eax, SYS_exit
    mov     edi, 1
    syscall

.err_load:
    lea     rdi, [msg_load_err]
    call    print_str
    call    kfd_mgpu_fini
    mov     eax, SYS_exit
    mov     edi, 2
    syscall

.err_sync:
    call    kfd_mgpu_fini
    mov     eax, SYS_exit
    mov     edi, 3
    syscall
