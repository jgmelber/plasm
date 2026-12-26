; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Pack a row-major matrix directly into the mapped device allocation.
; rdi = dst, rsi = src, edx = bytes per row, ecx = output columns.
; Both dimensions are validated before allocation. No temporary tensor.
;
; One panel spans 16 output columns and 128 K elements. For each pair of
; K=32 steps, each half-wave needs the same half of both steps. Interleave
; 8-byte halves so one 16-byte load per lane covers those two steps.
; MXFP8: [N/16, K/32, 16 columns, 32 bytes]
; MXFP4: [N/16, K/128, 2 step pairs, 2 halves, 16 columns, 16 bytes]
; S: [N/16, K/128, 16 columns, 4 scale bytes]
%macro PACK_PANELS 2
%1:
    mov r8d,edx
%1 %+ _strided:
    ; r8d = source pitch, edx = bytes to pack per row. These differ for
    ; column shards of the routed down projection.
.rows:
    xor r9d,r9d
.panel:
    lea r10,[rsi+r9]
    mov r11d,16
.column:
%if %2 == 64
    movdqu xmm0,[r10]
    movdqu xmm1,[r10+16]
    movdqu xmm2,[r10+32]
    movdqu xmm3,[r10+48]
    movdqa xmm4,xmm0
    movdqa xmm5,xmm2
    punpcklqdq xmm0,xmm1
    punpckhqdq xmm4,xmm1
    punpcklqdq xmm2,xmm3
    punpckhqdq xmm5,xmm3
    movdqu [rdi],xmm0
    movdqu [rdi+256],xmm4
    movdqu [rdi+512],xmm2
    movdqu [rdi+768],xmm5
    add rdi,16
%elif %2 == 32
    movdqu xmm0,[r10]
    movdqu xmm1,[r10+16]
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm1
    add rdi,32
%else
    mov eax,[r10]
    mov [rdi],eax
    add rdi,4
%endif
    add r10,r8
    dec r11d
    jnz .column
%if %2 == 64
    add rdi,768
%endif
    add r9d,%2
    cmp r9d,edx
    jb .panel
    lea rsi,[rsi+r8*8]
    lea rsi,[rsi+r8*8]
    sub ecx,16
    jnz .rows
    ret
%endmacro
PACK_PANELS pack_expert_weights, 64
PACK_PANELS pack_expert_scales, 4
%ifdef MM_CHUNK_PREFILL
PACK_PANELS pack_dense_weights, 32
%endif
