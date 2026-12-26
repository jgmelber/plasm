; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; qwen4-dflash2/bench_dflash2.asm - Zero-Libc gfx1201 DFlash2 Validator & Benchmark
;
; Usage: ./build/bench_dflash2 <path/to/dflash2_q8_0.bin or dflash2_q4_0.bin>
;   1. Loads packed DFlash2 weights into VRAM (auto-detects Q4_0 vs Q8_0).
;   2. Loads /tmp/dflash2_golden/{taps_ctx,emb_block}.f32 (L_ctx=16, B=8).
;   3. Runs absorb(16) + 5-layer causal B=8 draft + final norm + sel_hproj on gfx1201.
;   4. Writes /tmp/dflash2_golden/gpu_xf.f32 ([7, 2048]) & gpu_hp.f32 ([7, 256]).
;   5. Benchmarks absorb(8) and 5-layer B=8 draft at L_ctx = 64, 512, 2048 (200 iters).
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_enqueue, kfd_sync, kfd_fini, kfd_print_str

%define SYS_fstat           5
%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define O_WRONLY_CREAT      0x241       ; O_WRONLY | O_CREAT | O_TRUNC

; Kernel arena slots (8 KiB each)
%define KSLOT_QUANT_Q8      0x0000
%define KSLOT_SWIGLU        0x2000
%define KSLOT_RMSNORM       0x4000
%define KSLOT_DYN_CONV      0x6000
%define KSLOT_QK_ROPE       0x8000
%define KSLOT_CAUSAL_GQA    0xA000
%define KSLOT_GEMV_Q8_B8    0xC000
%define KSLOT_GEMV_Q4_B8    0xE000

; State BO offsets (inside 32 MiB VRAM_PUBLIC BO)
%define ST_K_RING           0x0000000   ; 5 * 2 MiB = 10 MiB
%define ST_V_RING           0x0A00000   ; 5 * 2 MiB = 10 MiB
%define ST_TAPS_CTX         0x1400000   ; 16 * 10240 * 4 = 640 KiB
%define ST_TAPS_Q8          0x1500000   ; 16 * 320 * 40 = 200 KiB
%define ST_EMB_BLK          0x1540000   ; 8 * 2048 * 4 = 64 KiB
%define ST_H                0x1560000   ; 64 KiB
%define ST_H2               0x1570000   ; 64 KiB
%define ST_X                0x1580000   ; 64 KiB
%define ST_X_Q8             0x1590000   ; 32 KiB
%define ST_XIN_Q8           0x15A0000   ; 32 KiB
%define ST_DYN              0x15B0000   ; 16 KiB
%define ST_Q                0x15C0000   ; 64 KiB
%define ST_K                0x15D0000   ; 8 KiB
%define ST_V                0x15E0000   ; 8 KiB
%define ST_ATT_Q8           0x15F0000   ; 32 KiB
%define ST_ATTN_OUT         0x1600000   ; 64 KiB
%define ST_GATE             0x1610000   ; 192 KiB
%define ST_UP               0x1640000   ; 192 KiB
%define ST_MLP_Q8           0x1670000   ; 64 KiB
%define ST_DOWN             0x1680000   ; 64 KiB
%define ST_HP               0x1690000   ; 8 KiB
%define ST_TH               0x16A0000   ; 64 KiB
%define ST_THN              0x16B0000   ; 64 KiB
%define ST_THN_Q8           0x16C0000   ; 32 KiB

%define DF_RMS_EPS          0x358637BD  ; 1e-6f
%define DF_LOG2_THETA       0x41BA0727  ; log2(1e7)

section .rodata
p_taps:     db '/tmp/dflash2_golden/taps_ctx.f32',0
p_emb:      db '/tmp/dflash2_golden/emb_block.f32',0
p_out_xf:   db '/tmp/dflash2_golden/gpu_xf.f32',0
p_out_hp:   db '/tmp/dflash2_golden/gpu_hp.f32',0
s_usage:    db 'Usage: bench_dflash2 <dflash2_q4_0.bin|dflash2_q8_0.bin>',10,0
s_loaded:   db '[DFlash2] Loaded weights to VRAM. Quant=',0
s_q4:       db 'Q4_0',10,0
s_q8:       db 'Q8_0',10,0
s_valid:    db '[DFlash2] Validation pass done -> wrote gpu_xf.f32 & gpu_hp.f32',10,0
s_b_abs:    db '[BENCH] absorb(8 tokens):           ',0
s_b_64:     db '[BENCH] draft B=8 (L_ctx=64):       ',0
s_b_512:    db '[BENCH] draft B=8 (L_ctx=512):      ',0
s_b_2048:   db '[BENCH] draft B=8 (L_ctx=2048):     ',0
s_us:       db ' us',10,0
s_err:      db '[DFlash2] Fatal error!',10,0

%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_q8,     "build/k_df_quant_q8_1.bin"
KBIN bk_swiglu, "build/k_df_swiglu.bin"
KBIN bk_rms,    "build/k_df_rmsnorm.bin"
KBIN bk_conv,   "build/k_df_dyn_conv.bin"
KBIN bk_qkr,    "build/k_df_qk_norm_rope.bin"
KBIN bk_gqa,    "build/k_df_causal_gqa.bin"
KBIN bk_gq8,    "build/k_df_gemv_q8_b8.bin"
KBIN bk_gq4,    "build/k_df_gemv_q4_0_b8.bin"

section .bss
align 16
g_arena:        resq 1
g_ka_cur:       resq 1
g_weights:      resq 1
g_state:        resq 1
g_gemv_slot:    resq 1
g_ts0:          resq 2
g_ts1:          resq 2
g_statbuf:      resb 144
g_numbuf:       resb 32

section .text
global _start

%macro ALLOC_KA 1
    mov %1,[g_ka_cur]
    add qword [g_ka_cur],128
%endmacro

%macro RESET_KA 0
    mov rax,[g_arena]
    add rax,0x10000
    mov [g_ka_cur],rax
%endmacro

; Print unsigned 64-bit integer in rdi as decimal
print_u64:
    mov rax,rdi
    lea rcx,[g_numbuf+31]
    mov byte [rcx],0
    mov r8d,10
.lp:
    xor edx,edx
    div r8
    add dl,'0'
    dec rcx
    mov [rcx],dl
    test rax,rax
    jnz .lp
    mov rdi,rcx
    jmp kfd_print_str

; Read entire file (rdi=path, rsi=dst_buf, rdx=max_bytes) -> rax=bytes read
read_file_all:
    push r12
    push r13
    push r14
    mov r13,rsi
    mov r14,rdx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fail
    mov r12,rax
    xor ebx,ebx
.rd:
    mov edi,r12d
    lea rsi,[r13+rbx]
    mov rdx,r14
    sub rdx,rbx
    jz .done
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .done
    add rbx,rax
    jmp .rd
.done:
    mov edi,r12d
    mov eax,SYS_close
    syscall
    mov rax,rbx
    pop r14
    pop r13
    pop r12
    ret
.fail:
    mov rax,-1
    pop r14
    pop r13
    pop r12
    ret

; Write buffer to file (rdi=path, rsi=src, rdx=len)
write_file_all:
    push r12
    push r13
    push r14
    mov r13,rsi
    mov r14,rdx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_WRONLY_CREAT
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .wfail
    mov r12,rax
    xor ebx,ebx
.wr:
    mov edi,r12d
    lea rsi,[r13+rbx]
    mov rdx,r14
    sub rdx,rbx
    jz .wdone
    mov eax,SYS_write
    syscall
    test rax,rax
    jle .wdone
    add rbx,rax
    jmp .wr
.wdone:
    mov edi,r12d
    mov eax,SYS_close
    syscall
.wfail:
    pop r14
    pop r13
    pop r12
    ret

; Enqueue B=8 GEMV (Q4_0 or Q8_0 depending on [g_gemv_slot])
; rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier
enq_gemv_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov eax,ecx
    shl eax,2                   ; y_stride = M * 4
    mov [r11+0x20],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40             ; x_stride = (K/32) * 40
    mov [r11+0x24],eax
    mov edx,ecx
    shl edx,5                   ; grid_x = M * 32
    mov rdi,[g_arena]
    add rdi,[g_gemv_slot]
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Enqueue absorb(8 tokens) from taps_q8_ptr (rdi) into ring starting at pos0 (esi)
run_absorb_8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; taps_q8 ptr (8 tokens * 12800 B)
    mov r13d,esi                ; pos0
    mov rbx,[g_state]
    mov r14,[g_weights]

    ; 1. th = taps @ fc^T ([8, 10240] -> [8, 2048])
    lea rdi,[rbx+ST_TH]
    mov rsi,[r14+0x40]
    add rsi,r14
    mov rdx,r12
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call enq_gemv_b8

    ; 2. thn = rmsnorm(th, hidden_norm) + fused Q8_1 -> ST_THN_Q8
    ALLOC_KA r11
    lea rax,[rbx+ST_THN]
    mov [r11+0x00],rax
    lea rax,[rbx+ST_TH]
    mov [r11+0x08],rax
    mov rax,[r14+0x48]
    add rax,r14
    mov [r11+0x10],rax
    lea rax,[rbx+ST_THN_Q8]
    mov [r11+0x18],rax
    mov dword [r11+0x20],8
    mov dword [r11+0x24],DF_RMS_EPS
    mov rdi,[g_arena]
    add rdi,KSLOT_RMSNORM
    mov rsi,r11
    mov edx,8*256
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    ; 3. For each layer i = 0..4: K, V proj + k_norm + RoPE -> K_ring, V_ring
    xor r15d,r15d
.abs_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14                 ; rax = LayerTable[i]
    push rax

    ; K = thn @ k_proj^T ([8, 256])
    lea rdi,[rbx+ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    pop rax
    push rax
    ; V = thn @ v_proj^T ([8, 256]) (parallel with K!)
    lea rdi,[rbx+ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_gemv_b8

    pop rax
    ; k_norm + RoPE + store into ring layer i (offset = i * 0x200000)
    ALLOC_KA r11
    mov qword [r11+0x00],0
    lea rdx,[rbx+ST_K]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_V]
    mov [r11+0x10],rdx
    mov rcx,r15
    shl rcx,21                  ; i * 2 MiB
    lea rdx,[rbx+ST_K_RING]
    add rdx,rcx
    mov [r11+0x18],rdx
    lea rdx,[rbx+ST_V_RING]
    add rdx,rcx
    mov [r11+0x20],rdx
    mov qword [r11+0x28],0
    mov rdx,[rax+0x38]          ; k_norm
    add rdx,r14
    mov [r11+0x30],rdx
    mov [r11+0x38],r13d         ; pos0
    mov dword [r11+0x3C],1      ; mode = 1 (absorb)
    mov dword [r11+0x40],DF_LOG2_THETA
    mov dword [r11+0x44],0
    mov rdi,[g_arena]
    add rdi,KSLOT_QK_ROPE
    mov rsi,r11
    mov edx,8*2*128
    mov ecx,128
    mov r8d,512
    mov r9d,1
    call kfd_enqueue

    inc r15d
    cmp r15d,5
    jl .abs_lyr

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Enqueue 5-layer causal B=8 draft pass + final norm + sel_hproj
; edi = ring_begin, esi = ring_end (blk_pos0 = ring_end)
run_draft_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                ; ring_begin
    mov r13d,esi                ; ring_end (== blk_pos0)
    mov rbx,[g_state]
    mov r14,[g_weights]

    ; Copy pristine EMB_BLK -> ST_H (64 KiB)
    lea rdi,[rbx+ST_H]
    lea rsi,[rbx+ST_EMB_BLK]
    mov ecx,65536/8
    rep movsq

    xor r15d,r15d
.lyr_loop:
    mov rax,[r14+0x60+r15*8]
    add rax,r14                 ; LayerTable[i]
    push rax

    ; 1. x = rmsnorm(h, input_norm) + fused Q8_1 -> ST_X_Q8
    ALLOC_KA r11
    lea rdx,[rbx+ST_X]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_H]
    mov [r11+0x08],rdx
    mov rdx,[rax+0x00]
    add rdx,r14
    mov [r11+0x10],rdx
    lea rdx,[rbx+ST_X_Q8]
    mov [r11+0x18],rdx
    mov dword [r11+0x20],8
    mov dword [r11+0x24],DF_RMS_EPS
    mov rdi,[g_arena]
    add rdi,KSLOT_RMSNORM
    mov rsi,r11
    mov edx,8*256
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    ; 2. dyn_a = x @ attn_conv_proj^T ([8, 512])
    mov rax,[rsp]
    lea rdi,[rbx+ST_DYN]
    mov rsi,[rax+0x10]
    add rsi,r14
    lea rdx,[rbx+ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    ; 3. xin_q8 = dyn_conv(x, dyn_a, attn_conv_base, side=0) -> fused Q8_1 (ST_XIN_Q8)
    mov rax,[rsp]
    ALLOC_KA r11
    mov qword [r11+0x00],0      ; skip F32 store
    lea rdx,[rbx+ST_X]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_DYN]
    mov [r11+0x10],rdx
    mov rdx,[rax+0x08]          ; attn_conv_base
    add rdx,r14
    mov [r11+0x18],rdx
    mov qword [r11+0x20],0      ; no residual
    lea rdx,[rbx+ST_XIN_Q8]
    mov [r11+0x28],rdx
    mov dword [r11+0x30],0      ; side=0
    mov dword [r11+0x34],8
    mov rdi,[g_arena]
    add rdi,KSLOT_DYN_CONV
    mov rsi,r11
    mov edx,8*2048
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 4. Q, K, V projections (K, V in parallel with Q!)
    mov rax,[rsp]
    lea rdi,[rbx+ST_Q]
    mov rsi,[rax+0x18]
    add rsi,r14
    lea rdx,[rbx+ST_XIN_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_gemv_b8

    ; 5. QK-Norm + NeoX RoPE in-place (mode=0)
    mov rax,[rsp]
    ALLOC_KA r11
    lea rdx,[rbx+ST_Q]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_K]
    mov [r11+0x08],rdx
    mov qword [r11+0x10],0
    mov qword [r11+0x18],0
    mov qword [r11+0x20],0
    mov rdx,[rax+0x30]          ; q_norm
    add rdx,r14
    mov [r11+0x28],rdx
    mov rdx,[rax+0x38]          ; k_norm
    add rdx,r14
    mov [r11+0x30],rdx
    mov [r11+0x38],r13d         ; pos0 = ring_end
    mov dword [r11+0x3C],0      ; mode = 0
    mov dword [r11+0x40],DF_LOG2_THETA
    mov dword [r11+0x44],0
    mov rdi,[g_arena]
    add rdi,KSLOT_QK_ROPE
    mov rsi,r11
    mov edx,8*18*128
    mov ecx,128
    mov r8d,512
    mov r9d,1
    call kfd_enqueue

    ; 6. Causal Sliding-Window GQA -> fused Q8_1 (ST_ATT_Q8)
    ALLOC_KA r11
    mov qword [r11+0x00],0      ; skip F32
    lea rdx,[rbx+ST_ATT_Q8]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_Q]
    mov [r11+0x10],rdx
    lea rdx,[rbx+ST_K]
    mov [r11+0x18],rdx
    lea rdx,[rbx+ST_V]
    mov [r11+0x20],rdx
    mov rcx,r15
    shl rcx,21
    lea rdx,[rbx+ST_K_RING]
    add rdx,rcx
    mov [r11+0x28],rdx
    lea rdx,[rbx+ST_V_RING]
    add rdx,rcx
    mov [r11+0x30],rdx
    mov [r11+0x38],r12d         ; ring_begin
    mov [r11+0x3C],r13d         ; ring_end
    mov rdi,[g_arena]
    add rdi,KSLOT_CAUSAL_GQA
    mov rsi,r11
    mov edx,8*16*128
    mov ecx,128
    mov r8d,16
    mov r9d,1
    call kfd_enqueue

    ; 7. attn_out = att @ o_proj^T ([8, 2048])
    mov rax,[rsp]
    lea rdi,[rbx+ST_ATTN_OUT]
    mov rsi,[rax+0x40]
    add rsi,r14
    lea rdx,[rbx+ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    ; 8. h2 = h + dyn_conv(attn_out, dyn_a, attn_conv_base, side=1)
    mov rax,[rsp]
    ALLOC_KA r11
    lea rdx,[rbx+ST_H2]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_ATTN_OUT]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_DYN]
    mov [r11+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,r14
    mov [r11+0x18],rdx
    lea rdx,[rbx+ST_H]
    mov [r11+0x20],rdx          ; residual = h
    mov qword [r11+0x28],0
    mov dword [r11+0x30],1      ; side=1
    mov dword [r11+0x34],8
    mov rdi,[g_arena]
    add rdi,KSLOT_DYN_CONV
    mov rsi,r11
    mov edx,8*2048
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 9. x = rmsnorm(h2, post_norm) + fused Q8_1 -> ST_X_Q8
    mov rax,[rsp]
    ALLOC_KA r11
    lea rdx,[rbx+ST_X]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_H2]
    mov [r11+0x08],rdx
    mov rdx,[rax+0x48]
    add rdx,r14
    mov [r11+0x10],rdx
    lea rdx,[rbx+ST_X_Q8]
    mov [r11+0x18],rdx
    mov dword [r11+0x20],8
    mov dword [r11+0x24],DF_RMS_EPS
    mov rdi,[g_arena]
    add rdi,KSLOT_RMSNORM
    mov rsi,r11
    mov edx,8*256
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    ; 10. dyn_m = x @ mlp_conv_proj^T ([8, 512])
    mov rax,[rsp]
    lea rdi,[rbx+ST_DYN]
    mov rsi,[rax+0x58]
    add rsi,r14
    lea rdx,[rbx+ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    ; 11. xin_q8 = dyn_conv(x, dyn_m, mlp_conv_base, side=0) -> ST_XIN_Q8
    mov rax,[rsp]
    ALLOC_KA r11
    mov qword [r11+0x00],0
    lea rdx,[rbx+ST_X]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_DYN]
    mov [r11+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r11+0x18],rdx
    mov qword [r11+0x20],0
    lea rdx,[rbx+ST_XIN_Q8]
    mov [r11+0x28],rdx
    mov dword [r11+0x30],0
    mov dword [r11+0x34],8
    mov rdi,[g_arena]
    add rdi,KSLOT_DYN_CONV
    mov rsi,r11
    mov edx,8*2048
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 12. gate & up ([8, 6144]) in parallel!
    mov rax,[rsp]
    lea rdi,[rbx+ST_GATE]
    mov rsi,[rax+0x60]
    add rsi,r14
    lea rdx,[rbx+ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+ST_UP]
    mov rsi,[rax+0x68]
    add rsi,r14
    lea rdx,[rbx+ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    xor r9d,r9d
    call enq_gemv_b8

    ; 13. SwiGLU -> fused Q8_1 (ST_MLP_Q8)
    ALLOC_KA r11
    mov qword [r11+0x00],0
    lea rdx,[rbx+ST_GATE]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_UP]
    mov [r11+0x10],rdx
    mov dword [r11+0x18],8*6144
    mov dword [r11+0x1C],0
    lea rdx,[rbx+ST_MLP_Q8]
    mov [r11+0x20],rdx
    mov rdi,[g_arena]
    add rdi,KSLOT_SWIGLU
    mov rsi,r11
    mov edx,8*6144
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 14. down = act @ down_proj^T ([8, 2048])
    mov rax,[rsp]
    lea rdi,[rbx+ST_DOWN]
    mov rsi,[rax+0x70]
    add rsi,r14
    lea rdx,[rbx+ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call enq_gemv_b8

    ; 15. h = h2 + dyn_conv(down, dyn_m, mlp_conv_base, side=1)
    pop rax
    ALLOC_KA r11
    lea rdx,[rbx+ST_H]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_DOWN]
    mov [r11+0x08],rdx
    lea rdx,[rbx+ST_DYN]
    mov [r11+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r11+0x18],rdx
    lea rdx,[rbx+ST_H2]
    mov [r11+0x20],rdx
    mov qword [r11+0x28],0
    mov dword [r11+0x30],1
    mov dword [r11+0x34],8
    mov rdi,[g_arena]
    add rdi,KSLOT_DYN_CONV
    mov rsi,r11
    mov edx,8*2048
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    inc r15d
    cmp r15d,5
    jl .lyr_loop

    ; Final RMSNorm on all 8 rows (rows 1..7 are x_final!) + fused Q8_1 -> ST_X_Q8
    ALLOC_KA r11
    lea rdx,[rbx+ST_X]
    mov [r11+0x00],rdx
    lea rdx,[rbx+ST_H]
    mov [r11+0x08],rdx
    mov rdx,[r14+0x50]          ; final_norm
    add rdx,r14
    mov [r11+0x10],rdx
    lea rdx,[rbx+ST_X_Q8]
    mov [r11+0x18],rdx
    mov dword [r11+0x20],8
    mov dword [r11+0x24],DF_RMS_EPS
    mov rdi,[g_arena]
    add rdi,KSLOT_RMSNORM
    mov rsi,r11
    mov edx,8*256
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    ; CandidateSelector hidden_projection: hp = x_final @ sel_hproj^T ([8, 256], rows 1..7 used)
    lea rdi,[rbx+ST_HP]
    mov rsi,[r14+0x58]
    add rsi,r14
    lea rdx,[rbx+ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_gemv_b8

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Clock helper: clock_gettime(CLOCK_MONOTONIC, rdi)
get_time:
    mov rsi,rdi
    mov edi,CLOCK_MONOTONIC
    mov eax,SYS_clock_gettime
    syscall
    ret

; Compute elapsed microseconds between g_ts0 and g_ts1 -> rax
elapsed_us:
    mov r8,[g_ts1]
    sub r8,[g_ts0]
    imul r8,r8,1000000
    mov rax,[g_ts1+8]
    sub rax,[g_ts0+8]
    cqo
    mov rcx,1000
    idiv rcx
    add rax,r8
    ret

_start:
    mov rcx,[rsp]               ; argc
    cmp rcx,2
    jge .has_arg
    lea rdi,[s_usage]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.has_arg:
    mov r12,[rsp+16]            ; argv[1] = weights path

    call kfd_init
    test rax,rax
    js .fatal

    ; Allocate 1 MiB GTT_EXEC kernel + kernarg arena
    mov rdi,0x100000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .fatal
    mov [g_arena],rax

    %macro CPK 2
    mov rdi,[g_arena]
    add rdi,%1
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
    %endmacro
    CPK KSLOT_QUANT_Q8,   bk_q8
    CPK KSLOT_SWIGLU,     bk_swiglu
    CPK KSLOT_RMSNORM,    bk_rms
    CPK KSLOT_DYN_CONV,   bk_conv
    CPK KSLOT_QK_ROPE,    bk_qkr
    CPK KSLOT_CAUSAL_GQA, bk_gqa
    CPK KSLOT_GEMV_Q8_B8, bk_gq8
    CPK KSLOT_GEMV_Q4_B8, bk_gq4

    ; Stat weight file to get exact size
    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fatal
    mov r13,rax
    mov edi,r13d
    lea rsi,[g_statbuf]
    mov eax,SYS_fstat
    syscall
    mov r14,[g_statbuf+48]      ; st_size
    mov edi,r13d
    mov eax,SYS_close
    syscall

    ; Allocate VRAM_PUBLIC for weights (rounded up to 2 MiB)
    mov rdi,r14
    add rdi,0x1FFFFF
    and rdi,~0x1FFFFF
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fatal
    mov [g_weights],rax

    ; Read weights directly into VRAM_PUBLIC
    mov rdi,r12
    mov rsi,[g_weights]
    mov rdx,r14
    call read_file_all
    cmp rax,r14
    jne .fatal

    ; Select Q4_0 vs Q8_0 kernel from header +0x0C
    mov rax,[g_weights]
    mov ebx,[rax+0x0C]
    lea rdi,[s_loaded]
    call kfd_print_str
    cmp ebx,2
    je .is_q4
    mov qword [g_gemv_slot],KSLOT_GEMV_Q8_B8
    lea rdi,[s_q8]
    call kfd_print_str
    jmp .alloc_state
.is_q4:
    mov qword [g_gemv_slot],KSLOT_GEMV_Q4_B8
    lea rdi,[s_q4]
    call kfd_print_str

.alloc_state:
    ; Allocate 32 MiB VRAM_PUBLIC state BO
    mov rdi,0x2000000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fatal
    mov [g_state],rax

    ; Load golden taps_ctx (16 * 10240 * 4 = 655360) and emb_block (8 * 2048 * 4 = 65536)
    lea rdi,[p_taps]
    mov rsi,[g_state]
    add rsi,ST_TAPS_CTX
    mov rdx,16*10240*4
    call read_file_all
    cmp rax,16*10240*4
    jne .fatal

    lea rdi,[p_emb]
    mov rsi,[g_state]
    add rsi,ST_EMB_BLK
    mov rdx,8*2048*4
    call read_file_all
    cmp rax,8*2048*4
    jne .fatal

    ; === Validation Pass: quantize taps_ctx -> absorb(0..7) + absorb(8..15) + draft_b8(0..16) ===
    RESET_KA
    mov rbx,[g_state]
    ALLOC_KA r11
    lea rax,[rbx+ST_TAPS_Q8]
    mov [r11+0x00],rax
    lea rax,[rbx+ST_TAPS_CTX]
    mov [r11+0x08],rax
    mov dword [r11+0x10],16*10240
    mov rdi,[g_arena]
    add rdi,KSLOT_QUANT_Q8
    mov rsi,r11
    mov edx,16*10240
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+ST_TAPS_Q8]
    xor esi,esi
    call run_absorb_8

    lea rdi,[rbx+ST_TAPS_Q8+8*320*40]
    mov esi,8
    call run_absorb_8

    xor edi,edi
    mov esi,16
    call run_draft_b8
    call kfd_sync
    test rax,rax
    js .fatal                   ; fence timeout, or a dispatch of the batch was refused (full ring)

    ; Write GPU outputs: rows 1..7 of ST_X (offset +8192) and ST_HP (offset +1024)
    lea rdi,[p_out_xf]
    mov rsi,[g_state]
    add rsi,ST_X+8192
    mov rdx,7*2048*4
    call write_file_all

    lea rdi,[p_out_hp]
    mov rsi,[g_state]
    add rsi,ST_HP+1024
    mov rdx,7*256*4
    call write_file_all

    lea rdi,[s_valid]
    call kfd_print_str

    ; === Benchmark 1: absorb(8 tokens), 50 warmup + 200 timed ===
    mov r15d,50
.w_abs:
    RESET_KA
    mov rdi,[g_state]
    add rdi,ST_TAPS_Q8
    xor esi,esi
    call run_absorb_8
    call kfd_sync
    test rax,rax
    js .fatal                   ; fence timeout, or a dispatch of the batch was refused (full ring)
    dec r15d
    jnz .w_abs

    lea rdi,[g_ts0]
    call get_time
    mov r15d,200
.b_abs:
    RESET_KA
    mov rdi,[g_state]
    add rdi,ST_TAPS_Q8
    xor esi,esi
    call run_absorb_8
    call kfd_sync
    test rax,rax
    js .fatal                   ; fence timeout, or a dispatch of the batch was refused (full ring)
    dec r15d
    jnz .b_abs
    lea rdi,[g_ts1]
    call get_time
    call elapsed_us
    xor edx,edx
    mov rcx,200
    div rcx
    push rax
    lea rdi,[s_b_abs]
    call kfd_print_str
    pop rdi
    call print_u64
    lea rdi,[s_us]
    call kfd_print_str

    ; === Benchmark helper macro for draft B=8 at L_ctx ===
    %macro BENCH_DRAFT 2
    mov r15d,50
.w_%1:
    RESET_KA
    xor edi,edi
    mov esi,%1
    call run_draft_b8
    call kfd_sync
    test rax,rax
    js .fatal                   ; fence timeout, or a dispatch of the batch was refused (full ring)
    dec r15d
    jnz .w_%1

    lea rdi,[g_ts0]
    call get_time
    mov r15d,200
.b_%1:
    RESET_KA
    xor edi,edi
    mov esi,%1
    call run_draft_b8
    call kfd_sync
    test rax,rax
    js .fatal                   ; fence timeout, or a dispatch of the batch was refused (full ring)
    dec r15d
    jnz .b_%1
    lea rdi,[g_ts1]
    call get_time
    call elapsed_us
    xor edx,edx
    mov rcx,200
    div rcx
    push rax
    lea rdi,[%2]
    call kfd_print_str
    pop rdi
    call print_u64
    lea rdi,[s_us]
    call kfd_print_str
    %endmacro

    BENCH_DRAFT 64,   s_b_64
    BENCH_DRAFT 512,  s_b_512
    BENCH_DRAFT 2048, s_b_2048

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.fatal:
    lea rdi,[s_err]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
