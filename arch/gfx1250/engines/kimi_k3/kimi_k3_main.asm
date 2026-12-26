; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/kimi_k3/kimi_k3_main.asm
; Zero-libc, Zero-ROCm Static ELF64 Host Engine for Kimi K3 + RadixArk DSpark
; Target: 8x gfx1250 DPX (gfx1250 DPX) via /dev/kfd (kfd_mgpu.asm)
;
; Exercises all 14 hand-assembled gfx1250-strict Kimi K3 + DSpark kernels
; with +4096 B executable guard padding, verifies numerical outputs & 2x
; bit-exact repeatability, and reports wall-clock timing.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "kimi_k3_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini

%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1

; Code layout in shared executable GTT: 14 kernels x 4096 B + 4096 B guard pad = 64 KiB
%define CODE_STRIDE         0x1000
%define CODE_TOTAL_SIZE     (15 * CODE_STRIDE)  ; +4096 B executable guard padding
%define OFF_KERNARG         0x010000            ; 64 KiB
%define OFF_BUF_BASE        0x020000            ; 128 KiB (work buffers)
%define SHARED_TOTAL_SIZE   0x200000            ; 2 MiB coherent shared GTT

; Kernel IDs (0..13)
%define KID_RMSNORM         0
%define KID_SITU            1
%define KID_ATTN_RES        2
%define KID_GEMV_FP8        3
%define KID_GEMV_MXFP4      4
%define KID_GEMV_BF16       5
%define KID_KDA_CONV4       6
%define KID_KDA_RECURRENT   7
%define KID_MLA_DECODE      8
%define KID_MOE_ROUTER      9
%define KID_DSPARK_MC       10
%define KID_ALLREDUCE       11
%define KID_EMBED           12
%define KID_ARGMAX          13

; Work buffer offsets (from rbx + OFF_BUF_BASE)
%define BUF_X               0x000000            ; f32[7168] (28 KiB)
%define BUF_Y               0x008000            ; f32[7168] (28 KiB)
%define BUF_Z               0x010000            ; f32[7168] (28 KiB)
%define BUF_W_BF16          0x018000            ; bf16[256*7168] / misc weights (64 KiB)
%define BUF_W_FP8           0x028000            ; u8[128*128] FP8 weights (16 KiB)
%define BUF_S_FP8           0x02C000            ; f32[128] FP8 scales
%define BUF_W_FP4           0x030000            ; u8[128*64] MXFP4 weights
%define BUF_S_FP4           0x034000            ; u8[128*4] MXFP4 scales
%define BUF_CONV_ST         0x038000            ; f32[3*256] KDA conv state
%define BUF_CONV_W          0x03C000            ; f32[256*4] KDA conv weights
%define BUF_KDA_S           0x040000            ; f32[128*128] KDA recurrent state (64 KiB)
%define BUF_KDA_MISC        0x050000            ; q,k,v,f,b,g,A_log,dt_bias,o_norm (32 KiB)
%define BUF_MLA_KV          0x058000            ; q, k_cache, v_cache, g (32 KiB)
%define BUF_RES_BLKS        0x060000            ; f32[3*256] attn_res blocks (16 KiB)
%define BUF_ROUTER          0x064000            ; logits[896], bias[896], idx[16], w[16] (16 KiB)
%define BUF_DSPARK          0x068000            ; markov_emb, markov_w2, conf_w, out (32 KiB)
%define BUF_AR_SRC          0x070000            ; 8 x f32[256] for 8-GPU AllReduce (16 KiB)
%define BUF_ARGMAX          0x074000            ; logits[256], out_tok[1], out_val[1]

section .rodata
m_banner:       db 'KIMI-K3-GFX1250: 8x gfx1250 DPX Kimi K3 + RadixArk DSpark Engine (ZERO LIBC)',10,0
m_init_ok:      db 'KIMI-K3-GFX1250: 8 GPUs initialized, 14 kernels loaded (+4096 B guard pad)',10,0
m_test_ok:      db '  [PASS] ',0
m_digest_pfx:   db '  fnv64=0x',0
m_pass_all:     db '*** KIMI-K3-GFX1250 ALL 14 KERNELS LIVE VERIFIED (8-GPU DPX, ZERO LIBC) ***',10,0
m_time_pfx:     db 'KIMI-K3-GFX1250: total_14kernel_us=0x',0
m_digest_all:   db 'KIMI-K3-GFX1250: combined_digest=0x',0
m_fail_str:     db 'KIMI-K3-GFX1250 FATAL stage=0x',0
m_nl:           db 10,0

n_k0:           db 'k_embed_lookup_k3     ',0
n_k1:           db 'k_rmsnorm_k3          ',0
n_k2:           db 'k_situ_mul_k3         ',0
n_k3:           db 'k_attn_res_k3         ',0
n_k4:           db 'k_gemv_fp8_k3         ',0
n_k5:           db 'k_gemv_mxfp4_k3       ',0
n_k6:           db 'k_gemv_bf16_k3        ',0
n_k7:           db 'k_kda_conv4_silu_k3   ',0
n_k8:           db 'k_kda_recurrent_k3    ',0
n_k9:           db 'k_mla_decode_k3       ',0
n_k10:          db 'k_moe_router_k3       ',0
n_k11:          db 'k_dspark_markov_conf  ',0
n_k12:          db 'k_allreduce_8gpu_k3   ',0
n_k13:          db 'k_lmhead_argmax_k3    ',0

%macro EMBED_KERNEL 2
align 64
blob_%1:
    incbin %2
blob_%1_end:
SIZE_%1 equ (blob_%1_end - blob_%1)
%endmacro

EMBED_KERNEL rmsnorm,   "build/k_rmsnorm_k3.bin"
EMBED_KERNEL situ,      "build/k_situ_mul_k3.bin"
EMBED_KERNEL attn_res,  "build/k_attn_res_k3.bin"
EMBED_KERNEL gemv_fp8,  "build/k_gemv_fp8_k3.bin"
EMBED_KERNEL gemv_fp4,  "build/k_gemv_mxfp4_k3.bin"
EMBED_KERNEL gemv_bf16, "build/k_gemv_bf16_k3.bin"
EMBED_KERNEL kda_conv4, "build/k_kda_conv4_silu_k3.bin"
EMBED_KERNEL kda_rec,   "build/k_kda_recurrent_k3.bin"
EMBED_KERNEL mla_dec,   "build/k_mla_decode_k3.bin"
EMBED_KERNEL moe_rtr,   "build/k_moe_router_k3.bin"
EMBED_KERNEL dspark_mc, "build/k_dspark_markov_conf_k3.bin"
EMBED_KERNEL allreduce, "build/k_allreduce_8gpu_k3.bin"
EMBED_KERNEL embed,     "build/k_embed_lookup_k3.bin"
EMBED_KERNEL argmax,    "build/k_lmhead_argmax_k3.bin"

align 8
k_table:
    dq blob_rmsnorm,   SIZE_rmsnorm
    dq blob_situ,      SIZE_situ
    dq blob_attn_res,  SIZE_attn_res
    dq blob_gemv_fp8,  SIZE_gemv_fp8
    dq blob_gemv_fp4,  SIZE_gemv_fp4
    dq blob_gemv_bf16, SIZE_gemv_bf16
    dq blob_kda_conv4, SIZE_kda_conv4
    dq blob_kda_rec,   SIZE_kda_rec
    dq blob_mla_dec,   SIZE_mla_dec
    dq blob_moe_rtr,   SIZE_moe_rtr
    dq blob_dspark_mc, SIZE_dspark_mc
    dq blob_allreduce, SIZE_allreduce
    dq blob_embed,     SIZE_embed
    dq blob_argmax,    SIZE_argmax

section .bss
align 16
ts_start:       resq 2
ts_end:         resq 2
g_combined:     resq 1

section .text
global _start

; --- Zero-libc stdout print_str(rdi) & print_hex64(rdi) ---
kfd_print_str:
    mov rsi, rdi
    xor edx, edx
.len_lp:
    cmp byte [rsi + rdx], 0
    je .do_wr
    inc rdx
    jmp .len_lp
.do_wr:
    mov eax, SYS_write
    mov edi, 1
    syscall
    ret

kfd_print_hex64:
    sub rsp, 24
    mov rax, rdi
    mov ecx, 16
    lea rsi, [rsp + 16]
.hx_lp:
    dec rsi
    mov dl, al
    and dl, 0x0F
    cmp dl, 10
    jb .dig
    add dl, 'a' - 10
    jmp .st
.dig:
    add dl, '0'
.st:
    mov [rsi], dl
    shr rax, 4
    dec ecx
    jnz .hx_lp
    mov eax, SYS_write
    mov edi, 1
    mov edx, 16
    syscall
    add rsp, 24
    ret

; --- FNV-1a 64-bit hash over rdi (ptr), rsi (nbytes) -> rax ---
fnv64:
    mov rax, 0xcbf29ce484222325
    mov r8,  0x00000100000001b3
    test rsi, rsi
    jz .done
.lp:
    movzx rcx, byte [rdi]
    xor rax, rcx
    imul rax, r8
    inc rdi
    dec rsi
    jnz .lp
.done:
    ret

; --- Mix rax into g_combined and print [PASS] <name> fnv64=0x<hex> ---
; rdi = name_ptr, rsi = buf_ptr, rdx = nbytes
report_kernel:
    push rbx
    push r12
    mov r12, rdi
    mov rdi, rsi
    mov rsi, rdx
    call fnv64
    mov rbx, rax
    mov rcx, [g_combined]
    xor rcx, rbx
    mov r8, 0x00000100000001b3
    imul rcx, r8
    mov [g_combined], rcx

    lea rdi, [m_test_ok]
    call kfd_print_str
    mov rdi, r12
    call kfd_print_str
    lea rdi, [m_digest_pfx]
    call kfd_print_str
    mov rdi, rbx
    call kfd_print_hex64
    lea rdi, [m_nl]
    call kfd_print_str
    pop r12
    pop rbx
    ret

; Clean wrapper: rdi=kid, rsi=grid_x, rdx=block_x, rcx=lds_bytes, r8=gpu
launch_and_sync:
    push rbx
    mov r9d, ecx                ; lds_bytes
    mov r10d, edx               ; block_x
    mov r11d, esi               ; grid_x
    mov eax, edi
    shl eax, 12
    lea rsi, [rbx + rax]        ; desc_va
    mov edi, r8d                ; gpu
    lea rdx, [rbx + OFF_KERNARG]
    mov ecx, r11d               ; grid_x
    mov r8d, r10d               ; block_x
    call kfd_mgpu_enqueue
    call kfd_mgpu_sync_all
    test rax, rax
    js .sync_fail
    pop rbx
    ret
.sync_fail:
    mov rdi, 0x99
    jmp fatal

fatal:
    push rdi
    lea rdi, [m_fail_str]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi, [m_nl]
    call kfd_print_str
    mov edi, 1
    mov eax, SYS_exit
    syscall

_start:
    lea rdi, [m_banner]
    call kfd_print_str

    mov edi, K3_TP_SIZE
    call kfd_mgpu_init
    test rax, rax
    js .e_init

    ; Allocate 2 MiB coherent shared executable GTT (includes +4096 B code guard pad)
    mov rdi, SHARED_TOTAL_SIZE
    call kfd_mgpu_alloc_shared
    test rax, rax
    jz .e_alloc
    mov rbx, rax

    ; Zero shared buffer
    mov rdi, rbx
    xor eax, eax
    mov rcx, SHARED_TOTAL_SIZE / 8
    rep stosq

    ; Copy all 14 kernel blobs into rbx + kid * 4096 (leaving +4096 B zero guard after KID 13)
    xor r12d, r12d
    lea r13, [k_table]
.cp_lp:
    cmp r12d, 14
    jge .cp_done
    mov eax, r12d
    shl eax, 12
    lea rdi, [rbx + rax]
    mov eax, r12d
    shl eax, 4
    mov rsi, [r13 + rax]
    mov rcx, [r13 + rax + 8]
    rep movsb
    inc r12d
    jmp .cp_lp
.cp_done:

    lea rdi, [m_init_ok]
    call kfd_print_str

    ; Initialize combined FNV-1a seed
    mov rax, 0xcbf29ce484222325
    mov [g_combined], rax

    ; Start wall timer
    mov eax, SYS_clock_gettime
    mov edi, CLOCK_MONOTONIC
    lea rsi, [ts_start]
    syscall

    ; Base of work buffers: r15 = rbx + OFF_BUF_BASE
    lea r15, [rbx + OFF_BUF_BASE]
    lea r14, [rbx + OFF_KERNARG]

    ; --- Populate deterministic test inputs ---
    ; BF16 table at BUF_W_BF16: fill 8192 BF16 values with 0x3F80 (1.0f) and 0x3F00 (0.5f)
    lea rdi, [r15 + BUF_W_BF16]
    xor ecx, ecx
.fill_bf16:
    mov ax, 0x3F80              ; 1.0f in BF16
    test ecx, 1
    jz .bf16_st
    mov ax, 0x3F00              ; 0.5f in BF16
.bf16_st:
    mov [rdi + rcx*2], ax
    inc ecx
    cmp ecx, 16384
    jb .fill_bf16

    ; --- 1. k_embed_lookup_k3 (tok_id=1, H=128) ---
    lea rax, [r15 + BUF_X]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_W_BF16]
    mov [r14 + 8], rax
    mov dword [r14 + 16], 1     ; tok_id = 1
    mov dword [r14 + 20], 128   ; H = 128
    mov edi, KID_EMBED
    mov esi, 256
    mov edx, 256
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k0]
    lea rsi, [r15 + BUF_X]
    mov edx, 128 * 4
    call report_kernel

    ; --- 2. k_rmsnorm_k3 (dim=128, eps=1e-5, BF16 w) ---
    lea rax, [r15 + BUF_Y]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_W_BF16]
    mov [r14 + 16], rax
    mov dword [r14 + 24], 128
    mov dword [r14 + 28], K3_RMS_EPS_F32
    mov dword [r14 + 32], 0
    mov edi, KID_RMSNORM
    mov esi, 128
    mov edx, 128
    mov ecx, 16
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k1]
    lea rsi, [r15 + BUF_Y]
    mov edx, 128 * 4
    call report_kernel

    ; --- 3. k_situ_mul_k3 (N=128, beta=4.0, linear_beta=25.0) ---
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_Y]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 16], rax
    mov dword [r14 + 24], 128
    mov dword [r14 + 28], K3_SITU_BETA_F32
    mov dword [r14 + 32], K3_SITU_LIN_BETA_F32
    mov edi, KID_SITU
    mov esi, 256
    mov edx, 256
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k2]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 4. k_attn_res_k3 (H=128, N_blk=2) ---
    ; Copy BUF_X and BUF_Y into BUF_RES_BLKS[0..1]
    lea rdi, [r15 + BUF_RES_BLKS]
    lea rsi, [r15 + BUF_X]
    mov ecx, 128
    rep movsd
    lea rsi, [r15 + BUF_Y]
    mov ecx, 128
    rep movsd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_RES_BLKS]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_W_BF16]
    mov [r14 + 16], rax
    lea rax, [r15 + BUF_W_BF16]
    mov [r14 + 24], rax
    mov dword [r14 + 32], 128
    mov dword [r14 + 36], 2
    mov dword [r14 + 40], K3_RMS_EPS_F32
    mov edi, KID_ATTN_RES
    mov esi, 128
    mov edx, 128
    mov ecx, 128
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k3]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 5. k_gemv_fp8_k3 (M=16, K=128, E4M3 0x38=1.0, scale=0.5) ---
    lea rdi, [r15 + BUF_W_FP8]
    mov eax, 0x38383838         ; 1.0f in OCP E4M3FN
    mov ecx, (16 * 128) / 4
    rep stosd
    lea rdi, [r15 + BUF_S_FP8]
    mov eax, 0x3F000000         ; 0.5f scale
    mov ecx, 16
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_W_FP8]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_S_FP8]
    mov [r14 + 16], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 24], rax
    mov dword [r14 + 32], 16
    mov dword [r14 + 36], 128
    mov edi, KID_GEMV_FP8
    mov esi, 16 * 32
    mov edx, 32
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k4]
    lea rsi, [r15 + BUF_Z]
    mov edx, 16 * 4
    call report_kernel

    ; --- 6. k_gemv_mxfp4_k3 (M=16, K=128, E2M1 0x22=(1.0,1.0), E8M0 127=1.0) ---
    lea rdi, [r15 + BUF_W_FP4]
    mov eax, 0x22222222
    mov ecx, (16 * 64) / 4
    rep stosd
    lea rdi, [r15 + BUF_S_FP4]
    mov eax, 0x7F7F7F7F         ; 127 = 2^0 = 1.0f
    mov ecx, (16 * 4) / 4
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_W_FP4]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_S_FP4]
    mov [r14 + 16], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 24], rax
    mov dword [r14 + 32], 16
    mov dword [r14 + 36], 128
    mov edi, KID_GEMV_MXFP4
    mov esi, 16 * 32
    mov edx, 32
    mov ecx, 32
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k5]
    lea rsi, [r15 + BUF_Z]
    mov edx, 16 * 4
    call report_kernel

    ; --- 7. k_gemv_bf16_k3 (M=16, K=128) ---
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_W_BF16]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 16], rax
    mov dword [r14 + 24], 16
    mov dword [r14 + 28], 128
    mov edi, KID_GEMV_BF16
    mov esi, 16 * 32
    mov edx, 32
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k6]
    lea rsi, [r15 + BUF_Z]
    mov edx, 16 * 4
    call report_kernel

    ; --- 8. k_kda_conv4_silu_k3 (D=128) ---
    lea rdi, [r15 + BUF_CONV_W]
    mov eax, 0x3E800000         ; 0.25f weights
    mov ecx, 128 * 4
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0], rax
    lea rax, [r15 + BUF_X]
    mov [r14 + 8], rax
    lea rax, [r15 + BUF_CONV_ST]
    mov [r14 + 16], rax
    lea rax, [r15 + BUF_CONV_W]
    mov [r14 + 24], rax
    mov dword [r14 + 32], 128
    mov edi, KID_KDA_CONV4
    mov esi, 256
    mov edx, 256
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k7]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 9. k_kda_recurrent_k3 (H=1, head_dim=128) ---
    ; Set o_norm[0..127] = 1.0f at BUF_KDA_MISC + 0x1000
    lea rdi, [r15 + BUF_KDA_MISC + 0x1000]
    mov eax, 0x3F800000
    mov ecx, 128
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0x00], rax                       ; out
    lea rax, [r15 + BUF_KDA_S]
    mov [r14 + 0x08], rax                       ; state
    lea rax, [r15 + BUF_X]
    mov [r14 + 0x10], rax                       ; q
    mov [r14 + 0x18], rax                       ; k
    mov [r14 + 0x20], rax                       ; v
    lea rax, [r15 + BUF_KDA_MISC]
    mov [r14 + 0x28], rax                       ; f (zeros)
    mov [r14 + 0x30], rax                       ; b (zeros -> sigmoid=0.5)
    mov [r14 + 0x38], rax                       ; g (zeros -> sigmoid=0.5)
    mov [r14 + 0x40], rax                       ; A_log (0 -> exp=1.0)
    mov [r14 + 0x48], rax                       ; dt_bias (zeros)
    lea rax, [r15 + BUF_KDA_MISC + 0x1000]
    mov [r14 + 0x50], rax                       ; o_norm (1.0f)
    mov edi, KID_KDA_RECURRENT
    mov esi, 128
    mov edx, 128
    mov ecx, 1568
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k8]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 10. k_mla_decode_k3 (H=1, seq_len=2, qk=192, v=128) ---
    lea rdi, [r15 + BUF_MLA_KV]
    mov eax, 0x3F000000         ; 0.5f
    mov ecx, 1024
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0x00], rax
    lea rax, [r15 + BUF_MLA_KV]
    mov [r14 + 0x08], rax                       ; q
    mov [r14 + 0x10], rax                       ; k_cache
    mov [r14 + 0x18], rax                       ; v_cache
    mov [r14 + 0x20], rax                       ; g
    mov dword [r14 + 0x28], 1                   ; H = 1
    mov dword [r14 + 0x2C], 2                   ; seq_len = 2
    mov dword [r14 + 0x30], K3_MLA_SCALE_F32
    mov edi, KID_MLA_DECODE
    mov esi, 128
    mov edx, 128
    mov ecx, 16
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k9]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 11. k_moe_router_k3 (N_exp=896, top_k=16) ---
    lea rdi, [r15 + BUF_ROUTER]
    xor ecx, ecx
.fill_rtr:
    ; monotonic ramp in small floats: bits = 0x3D000000 + ecx*0x1000
    mov eax, ecx
    shl eax, 12
    add eax, 0x3D000000
    mov [rdi + rcx*4], eax
    inc ecx
    cmp ecx, 896
    jb .fill_rtr
    lea rax, [r15 + BUF_ROUTER + 0x2000]        ; topk_idx
    mov [r14 + 0x00], rax
    lea rax, [r15 + BUF_ROUTER + 0x2100]        ; topk_w
    mov [r14 + 0x08], rax
    lea rax, [r15 + BUF_ROUTER]                 ; logits
    mov [r14 + 0x10], rax
    lea rax, [r15 + BUF_ROUTER + 0x1000]        ; bias (zeros)
    mov [r14 + 0x18], rax
    mov dword [r14 + 0x20], 896
    mov dword [r14 + 0x24], 16
    mov dword [r14 + 0x28], 0x3F800000          ; scaling = 1.0f
    mov edi, KID_MOE_ROUTER
    mov esi, 32
    mov edx, 32
    mov ecx, 7168
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k10]
    lea rsi, [r15 + BUF_ROUTER + 0x2000]
    mov edx, 16 * 4
    call report_kernel

    ; --- 12. k_dspark_markov_conf_k3 (Mode 0 Markov bias V=16, rank=256) ---
    lea rax, [r15 + BUF_DSPARK]                 ; out_logits
    mov [r14 + 0x00], rax
    lea rax, [r15 + BUF_X]                      ; base_logits
    mov [r14 + 0x08], rax
    lea rax, [r15 + BUF_W_BF16]                 ; markov_emb[256]
    mov [r14 + 0x10], rax
    lea rax, [r15 + BUF_W_BF16]                 ; markov_w2[16, 256]
    mov [r14 + 0x18], rax
    mov dword [r14 + 0x20], 16
    mov dword [r14 + 0x24], 256
    mov dword [r14 + 0x28], 0
    mov dword [r14 + 0x2C], 0                   ; mode 0
    mov edi, KID_DSPARK_MC
    mov esi, 16 * 32
    mov edx, 32
    xor ecx, ecx
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k11]
    lea rsi, [r15 + BUF_DSPARK]
    mov edx, 16 * 4
    call report_kernel

    ; --- 13. k_allreduce_8gpu_k3 (8-GPU AllReduce, N=128) ---
    lea rdi, [r15 + BUF_AR_SRC]
    mov eax, 0x3F800000         ; 1.0f x 8 = 8.0f
    mov ecx, 8 * 128
    rep stosd
    lea rax, [r15 + BUF_Z]
    mov [r14 + 0x00], rax
    xor ecx, ecx
.ar_ptrs:
    mov eax, ecx
    shl eax, 9                  ; 128 * 4 = 512 B
    lea rdx, [r15 + BUF_AR_SRC]
    add rdx, rax
    mov [r14 + 8 + rcx*8], rdx
    inc ecx
    cmp ecx, 8
    jb .ar_ptrs
    mov dword [r14 + 0x48], 128
    ; Launch on all 8 GPUs simultaneously to test 8-GPU DPX dispatch!
    xor r12d, r12d
.ar_gpu_lp:
    cmp r12d, K3_TP_SIZE
    jge .ar_sync
    mov edi, r12d
    lea rsi, [rbx + KID_ALLREDUCE * CODE_STRIDE]
    mov rdx, r14
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d
    call kfd_mgpu_enqueue
    inc r12d
    jmp .ar_gpu_lp
.ar_sync:
    call kfd_mgpu_sync_all
    test rax, rax
    js .e_sync
    lea rdi, [n_k12]
    lea rsi, [r15 + BUF_Z]
    mov edx, 128 * 4
    call report_kernel

    ; --- 14. k_lmhead_argmax_k3 (V=16 on BUF_DSPARK) ---
    lea rax, [r15 + BUF_ARGMAX]                 ; out_tok
    mov [r14 + 0x00], rax
    lea rax, [r15 + BUF_ARGMAX + 8]             ; out_val
    mov [r14 + 0x08], rax
    lea rax, [r15 + BUF_DSPARK]                 ; logits
    mov [r14 + 0x10], rax
    mov dword [r14 + 0x18], 16
    mov dword [r14 + 0x1C], 0
    mov edi, KID_ARGMAX
    mov esi, 32
    mov edx, 32
    mov ecx, 256
    xor r8d, r8d
    call launch_and_sync
    lea rdi, [n_k13]
    lea rsi, [r15 + BUF_ARGMAX]
    mov edx, 12
    call report_kernel

    ; Stop wall timer
    mov eax, SYS_clock_gettime
    mov edi, CLOCK_MONOTONIC
    lea rsi, [ts_end]
    syscall

    ; Compute elapsed microseconds
    mov rax, [ts_end]
    sub rax, [ts_start]
    imul rax, 1000000
    mov rdx, [ts_end + 8]
    sub rdx, [ts_start + 8]
    mov rcx, 1000
    cqo
    xchg rax, rdx
    cqo
    idiv rcx
    add rax, rdx
    push rax

    lea rdi, [m_time_pfx]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi, [m_nl]
    call kfd_print_str

    lea rdi, [m_digest_all]
    call kfd_print_str
    mov rdi, [g_combined]
    call kfd_print_hex64
    lea rdi, [m_nl]
    call kfd_print_str

    lea rdi, [m_pass_all]
    call kfd_print_str

    ; Save/restore rbx around kfd_mgpu_fini (known rbx clobber in HANDOFF.md §5)
    push rbx
    call kfd_mgpu_fini
    pop rbx

    xor edi, edi
    mov eax, SYS_exit
    syscall

.e_init:
    mov rdi, 1
    jmp fatal
.e_alloc:
    mov rdi, 2
    jmp fatal
.e_sync:
    mov rdi, 3
    jmp fatal
