; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/lmh_screen.inc - -DLMH_SCREEN (gfx1151 build): load-time build of the 2-bit LM-head screen.
;
; build_lmh_screen(rdi = dst screen, rsi = src Q4_0 rows (1152 B: 64 x {f16 d, u8 qs[16]}), edx = n_chunks)
; System V ABI (callable from C; preserves rbx): clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm5.
;
; Group g = block / 4 of 128-row chunk c at dst + (g * n_chunks + c) * 4608 (group-major); j = block & 3:
;   +0    u8  scale[row][4]   = E5M2 of 3.5f * d: high byte of the f16, rounded to nearest even
;   +512  u32 codeA[row][4]   = blocks j = 0, 1 (2 words each)    +2560 u32 codeB[row][4] = blocks j = 2, 3
;   word 0 = elements 0..15, word 1 = elements 16..31; element 4q + b at bit 8b + 2q; code of nibble q:
;   0 (0..4), 1 (5..8), 2 (9..11), 3 (12..15)
; The layout and the screen arithmetic are in arch/gfx1151/engines/qwen4ctx/gen_lmh.py.
; ============================================================================

section .rodata
align 16
lmh_code_lut:   db 0,0,0,0,0,1,1,1,1,2,2,2,3,3,3,3
lmh_nib_mask:   times 16 db 0x0F
lmh_shifts:     dd 0, 2, 4, 6
lmh_f_3_5:      dd 0x40600000   ; 3.5f

section .text
build_lmh_screen:
    push rbx
    imul ebx,edx,4608           ; group stride
    vmovdqa xmm3,[rel lmh_code_lut]
    vmovdqa xmm4,[rel lmh_nib_mask]
    vmovdqa xmm5,[rel lmh_shifts]
    mov r8d,edx                 ; chunks left
.chunk:
    xor r9d,r9d                 ; row in chunk
.row:
    xor r10d,r10d               ; block 0..63
.blk:
    ; group base r11 = rdi + (blk >> 2) * group stride; j = blk & 3
    mov eax,r10d
    shr eax,2
    imul eax,ebx
    lea r11,[rdi+rax]
    mov ecx,r10d
    and ecx,3
    ; scale: E5M2(3.5 * d) -> +row*4 + j
    movzx eax,word [rsi]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    vmulss xmm0,xmm0,[rel lmh_f_3_5]
    vcvtps2ph xmm0,xmm0,0
    vmovd eax,xmm0
    movzx edx,al                ; low byte: round the f16 to its high byte, ties to even
    shr eax,8
    and eax,0xFF
    cmp edx,0x80
    jb .rnd_done
    ja .rnd_up
    test eax,1
    jz .rnd_done
.rnd_up:
    inc eax
.rnd_done:
    lea rdx,[r9*4+rcx]
    mov [r11+rdx],al
    ; codes: low nibbles = elements 0..15, high nibbles = elements 16..31
    vmovdqu xmm0,[rsi+2]
    vpand xmm1,xmm0,xmm4
    vpsrlw xmm2,xmm0,4
    vpand xmm2,xmm2,xmm4
    vpshufb xmm1,xmm3,xmm1      ; code bytes of elements 0..15
    vpshufb xmm2,xmm3,xmm2      ; code bytes of elements 16..31
    vpsllvd xmm1,xmm1,xmm5      ; dword q << 2q
    vpsllvd xmm2,xmm2,xmm5
    vpshufd xmm0,xmm1,0x4E
    vpor xmm1,xmm1,xmm0
    vpshufd xmm0,xmm1,0xB1
    vpor xmm1,xmm1,xmm0         ; word 0 in every dword
    vpshufd xmm0,xmm2,0x4E
    vpor xmm2,xmm2,xmm0
    vpshufd xmm0,xmm2,0xB1
    vpor xmm2,xmm2,xmm0         ; word 1
    ; code offset = 512 + (j >> 1) * 2048 + row * 16 + (j & 1) * 8
    mov eax,ecx
    shr eax,1
    shl eax,11
    and ecx,1
    lea rax,[rax+rcx*8+512]
    mov rdx,r9
    shl rdx,4
    add rax,rdx
    vmovd [r11+rax],xmm1
    vmovd [r11+rax+4],xmm2
    add rsi,18
    inc r10d
    cmp r10d,64
    jb .blk
    inc r9d
    cmp r9d,128
    jb .row
    add rdi,4608
    dec r8d
    jnz .chunk
    pop rbx
    ret
