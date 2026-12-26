; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_moe_shuffle.inc
; Host (x86-64) weight relayout for the tep4 A8W4 expert GEMMs
; (tep4/gluon/moe_gemm.py, aiter gfx1250 conventions), used by
; safetensors_ergo.asm when assembled with -DERGO_MOE_TEP4 (see MOE_TEP4.md).
;
; The checkpoint stores an expert matrix row-major: W [rows, KB] packed e2m1
; (KB = K/2 bytes a row) and its scales WS [rows, KS] e8m0 (KS = K/32). The
; kernels read
;   W  as [rows/16, KB/16, 16, 16]  (16x16 byte-tile preshuffle):
;        dst[((g * (KB/16) + c) * 16 + r) * 16 + b] = src[(16 g + r) * KB + 16 c + b]
;   WS as [rows/32, KS/4, 32, 4]    (GFX1250 scale swizzle, n32k4):
;        dst[((g * (KS/4) + c) * 32 + r) * 4 + b]   = src[(32 g + r) * KS + 4 c + b]
; = hwtest shuffle_w / shuffle_ws. Expert boundaries (4096 or 8192 rows) are
; multiples of 32 rows, so a whole EP4 shard [64 experts * N rows] relayouts as
; one matrix. Both routines write the destination sequentially (PCIe WC BAR
; friendly) and read 16 / 32 source rows in parallel.
;
; Exported labels (System V: rdi, rsi, rdx, rcx; clobber rax, rcx, rdx, r8-r11,
; xmm0-xmm15; preserve rbx, rbp, r12-r15):
;   ergo_shuffle_w16(rdi = dst, rsi = src, rdx = bytes, rcx = KB)
;   ergo_shuffle_ws (rdi = dst, rsi = src, rdx = bytes, rcx = KS)
; bytes must be a multiple of 16 * KB (resp. 32 * KS); KB % 16 == 0, KS % 4 == 0.
; ============================================================================

ergo_shuffle_w16:
    push    rbx
    push    r12
    mov     r8, rcx                         ; r8 = KB (row stride)
    mov     rax, rdx
    xor     edx, edx
    div     r8                              ; rax = rows
    shr     rax, 4
    mov     r9, rax                         ; r9 = 16-row groups
    test    r9, r9
    jz      .done
    mov     r10, r8
    shr     r10, 4                          ; r10 = 16-byte columns a row
    mov     r12, r8
    shl     r12, 4                          ; r12 = 16 * KB (group stride)
.g_lp:
    mov     r11, rsi                        ; column pointer in row 0 of the group
    mov     rcx, r10
.c_lp:
    mov     rbx, r11
    movdqu  xmm0,  [rbx]
    movdqu  xmm1,  [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm2,  [rbx]
    movdqu  xmm3,  [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm4,  [rbx]
    movdqu  xmm5,  [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm6,  [rbx]
    movdqu  xmm7,  [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm8,  [rbx]
    movdqu  xmm9,  [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm10, [rbx]
    movdqu  xmm11, [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm12, [rbx]
    movdqu  xmm13, [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movdqu  xmm14, [rbx]
    movdqu  xmm15, [rbx + r8]
    movdqu  [rdi],       xmm0
    movdqu  [rdi + 16],  xmm1
    movdqu  [rdi + 32],  xmm2
    movdqu  [rdi + 48],  xmm3
    movdqu  [rdi + 64],  xmm4
    movdqu  [rdi + 80],  xmm5
    movdqu  [rdi + 96],  xmm6
    movdqu  [rdi + 112], xmm7
    movdqu  [rdi + 128], xmm8
    movdqu  [rdi + 144], xmm9
    movdqu  [rdi + 160], xmm10
    movdqu  [rdi + 176], xmm11
    movdqu  [rdi + 192], xmm12
    movdqu  [rdi + 208], xmm13
    movdqu  [rdi + 224], xmm14
    movdqu  [rdi + 240], xmm15
    add     rdi, 256
    add     r11, 16
    dec     rcx
    jnz     .c_lp
    add     rsi, r12
    dec     r9
    jnz     .g_lp
.done:
    pop     r12
    pop     rbx
    ret

ergo_shuffle_ws:
    push    rbx
    push    r12
    mov     r8, rcx                         ; r8 = KS (row stride)
    mov     rax, rdx
    xor     edx, edx
    div     r8                              ; rax = rows
    shr     rax, 5
    mov     r9, rax                         ; r9 = 32-row groups
    test    r9, r9
    jz      .done
    mov     r10, r8
    shr     r10, 2                          ; r10 = 4-byte columns a row
    mov     r12, r8
    shl     r12, 5                          ; r12 = 32 * KS (group stride)
.g_lp:
    mov     r11, rsi
    mov     rcx, r10
.c_lp:
    mov     rbx, r11
    %assign _r 0
    %rep 8
    ; 4 rows -> one 16-byte store
    movd    xmm0, [rbx]
    movd    xmm1, [rbx + r8]
    lea     rbx, [rbx + r8*2]
    movd    xmm2, [rbx]
    movd    xmm3, [rbx + r8]
    lea     rbx, [rbx + r8*2]
    punpckldq xmm0, xmm1
    punpckldq xmm2, xmm3
    punpcklqdq xmm0, xmm2
    movdqu  [rdi + 16 * _r], xmm0
    %assign _r _r + 1
    %endrep
    add     rdi, 128
    add     r11, 4
    dec     rcx
    jnz     .c_lp
    add     rsi, r12
    dec     r9
    jnz     .g_lp
.done:
    pop     r12
    pop     rbx
    ret
