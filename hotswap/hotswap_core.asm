; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; hotswap/hotswap_core.asm - live kernel hot-swap core (pure x86-64 NASM)
; Target- and runtime-agnostic: validates kernel bundles, owns the slot registry,
; the staging cells and the epoch tables, and publishes a swap with one atomic
; 64-bit store. Everything device-specific goes through the backend descriptor
; (hotswap/hotswap.inc). No libc, no C, no system calls, no writable static data:
; all state lives in the caller's context. Builds as an ELF64 object (nasm -f elf64,
; Linux engines), or %included into a flat position-independent image after
; `%define HS_FLAT` (bare-metal UEFI; the including file supplies bits 64 / default rel).
;
; Exports (SysV x86-64; preserve rbx, rbp, r12..r15; status in rax, 0 = ok):
;   hs_init(rdi=ctx, rsi=cfg)                                      -> status
;   hs_golden(rdi=ctx, esi=slot, rdx=src, rcx=bytes, r8=receipt)   -> image GPU address, or status < 0
;   hs_seal(rdi=ctx)                                               -> status
;   hs_stage(rdi=ctx, esi=slot, rdx=src, rcx=bytes, r8=receipt)    -> image GPU address, or status < 0
;   hs_commit(rdi=ctx, esi=slot, rdx=image)                        -> status
;   hs_rollback(rdi=ctx, esi=slot)                                 -> status
;   hs_rollback_all(rdi=ctx)                                       -> status
;   hs_quiesce(rdi=ctx)                                            -> status
;   hs_release(rdi=ctx, rsi=image)                                 -> status
;   hs_enqueue(rdi=ctx, esi=slot, rdx=kernarg, ecx=n, r8d=barrier, r9d=lds_bytes) -> status
;   hs_sync(rdi=ctx)                                               -> status
;   hs_entry(rdi=ctx, esi=slot)                        -> rax = published launch record, 0 if none
;   hs_validate_image(rdi=ctx, rsi=src, rdx=bytes, ecx=slot, r8d=KB_F_GOLDEN|KB_F_CANDIDATE,
;                     r9=receipt)                                  -> status
;   hs_image_crc(rdi=image, rsi=bundle_bytes)          -> eax = CRC-32C with the CRC field as zero
;   hs_sha256(rdi=data, rsi=bytes, rdx=out[32]), hs_sha256_x(.., ecx=HS_CPU_*: these extensions only)
;   hs_cpu_features()                                  -> eax = HS_CPU_* of this processor
;
; `receipt` is the host's static-gate receipt for the image (KR_*, kbundle.inc), or 0. It is
; required, and must match the image byte for byte, under HS_POL_REQUIRE_VERIFIED. `src` and
; `receipt` are host memory that does not change during the call. Threads: one control
; thread, any number of dispatch threads (hs_enqueue, hs_sync); the admission gate is
; described in docs/HOTSWAP.md, "Dispatch admission and reclamation".
; Test builds only (never in an engine or in the UEFI image):
;   -DHS_TEST_HOOKS     calls [hs_test_hook](edi = HS_TP_*, rsi = ctx) at the marked points
;   -DHS_TEST_UNGATED   removes the admission gate, to show what the concurrency tests detect
; ============================================================================

%include "hotswap.inc"

%ifndef HS_FLAT
bits 64
default rel
section .text
%macro HS_FN 1
global %1
%1:
%endmacro
%else
%ifdef HS_TEST_HOOKS
%error "hotswap_core.asm: HS_TEST_HOOKS is for the unit-test build, not for a flat image"
%endif
%ifdef HS_TEST_UNGATED
%error "hotswap_core.asm: HS_TEST_UNGATED is for the unit-test build, not for a flat image"
%endif
%macro HS_FN 1
%1:
%endmacro
%endif

; HS_BCALL op - call a mandatory backend operation. rbx = ctx; rsi.. = arguments.
; Every use sits at a 16-byte aligned stack (SysV), which test_hotswap_core.py checks,
; and inside the admission gate.
%macro HS_BCALL 1
    mov r11,[rbx+HSX_BACKEND]
    mov rax,[r11+%1]
    add rax,r11
    mov rdi,[rbx+HSX_BCTX]
    call rax
%endmacro

; HS_TSC reg - reg = time-stamp counter. Clobbers rax, rdx.
%macro HS_TSC 1
    rdtsc
    shl rdx,32
    or rax,rdx
    mov %1,rax
%endmacro

; ----------------------------------------------------------------------------
; Admission gate (protocol: hotswap.inc). rbx = ctx. Clobber eax (ENTER only).
;   HS_DISPATCH_ENTER / _LEAVE   one dispatch: stays out while a control operation
;                                waits or runs, then holds the gate
;   HS_CTL_ENTER / _LEAVE        a control operation: closes admission, waits until
;                                the dispatch inside has left, holds the gate
; ----------------------------------------------------------------------------
%ifndef HS_TEST_UNGATED
%macro HS_DISPATCH_ENTER 0
%%wait:
    cmp dword [rbx+HSX_CLOSING],0
    je %%take
    pause
    jmp %%wait
%%take:
    mov eax,1
    xchg [rbx+HSX_GATE],eax
    test eax,eax
    jz %%inside
    pause
    jmp %%wait
%%inside:
%endmacro
%macro HS_DISPATCH_LEAVE 0
    mov dword [rbx+HSX_GATE],0
%endmacro
%macro HS_CTL_ENTER 0
    lock inc dword [rbx+HSX_CLOSING]
%%take:
    mov eax,1
    xchg [rbx+HSX_GATE],eax
    test eax,eax
    jz %%inside
%%wait:
    pause
    cmp dword [rbx+HSX_GATE],0
    jne %%wait
    jmp %%take
%%inside:
%endmacro
%macro HS_CTL_LEAVE 0
    mov dword [rbx+HSX_GATE],0
    lock dec dword [rbx+HSX_CLOSING]
%endmacro
%else
%macro HS_DISPATCH_ENTER 0
%endmacro
%macro HS_DISPATCH_LEAVE 0
%endmacro
%macro HS_CTL_ENTER 0
%endmacro
%macro HS_CTL_LEAVE 0
%endmacro
%endif

; HS_TEST_POINT id - unit-test build: report that execution reached a marked point.
; Preserves every register and the flags the code after it uses (none).
%define HS_TP_ENQUEUE_LOADED 1              ; hs_enqueue has loaded HSX_ACTIVE
%define HS_TP_VALIDATE_SIZED 2              ; hs_validate has read and checked the sizes of the image
%ifdef HS_TEST_HOOKS
extern hs_test_hook
extern hs_test_cpu                          ; u32: HS_CPU_* the unit test leaves on (hs_cpu_features)
%macro HS_TEST_POINT 1
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rax,[hs_test_hook]
    test rax,rax
    jz %%none
    mov rbp,rsp
    and rsp,-16
    mov edi,%1
    mov rsi,rbx
    call rax
    mov rsp,rbp
%%none:
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
%endmacro
%else
%macro HS_TEST_POINT 1
%endmacro
%endif

; ----------------------------------------------------------------------------
; hs_crc_update(rdi=ptr, rsi=bytes, eax=crc state) -> eax, rdi = ptr + bytes
; Raw CRC-32C update (no initial or final inversion). Clobbers rcx, rsi.
; ----------------------------------------------------------------------------
hs_crc_update:
    mov rcx,rsi
    shr rcx,3
    jz .tail
.qword:
    crc32 rax,qword [rdi]
    add rdi,8
    dec rcx
    jnz .qword
.tail:
    and esi,7
    jz .done
.byte:
    crc32 eax,byte [rdi]
    inc rdi
    dec esi
    jnz .byte
.done:
    ret

; ----------------------------------------------------------------------------
; hs_image_crc(rdi=image, rsi=bundle_bytes) -> eax
; CRC-32C over descriptor + header + code with the header's CRC field as zero.
; ----------------------------------------------------------------------------
HS_FN hs_image_crc
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    mov eax,0xFFFFFFFF
    mov esi,KB_CRC
    call hs_crc_update          ; bytes [0, KB_CRC)
    xor edx,edx
    crc32 eax,edx               ; the CRC field itself counts as zero
    lea rdi,[r12+KB_CODE_OFF]
    lea rsi,[r13-KB_CODE_OFF]
    call hs_crc_update          ; the code
    not eax
    pop r13
    pop r12
    ret

; ----------------------------------------------------------------------------
; SHA-256 (FIPS 180-4), and the read-back of an installed image (see docs/HOTSWAP.md, "Latency").
;   hs_sha256(rdi=data, rsi=bytes, rdx=out)                 out[0..31] = SHA-256(data[0..bytes))
;   hs_sha256_x(rdi=data, rsi=bytes, rdx=out, ecx=HS_CPU_*) the same, with these extensions only
;   hs_cpu_features() -> eax = HS_CPU_*                     CPUID; hs_init keeps it in HSX_CPU
;   hs_digest(rdi=data, rsi=bytes, rdx=out, ecx=flags, r8=header copy) -> eax       (internal)
;     HS_CPU_SHA       sha256rnds2 in place of the scalar rounds: the same digest
;     HS_DG_READBACK   `data` is an installed image (64-byte aligned, at least KB_CODE_OFF + 4
;                      bytes, its cell filled to the end of the last line): each line is fetched
;                      once; the digest, the CRC-32C (eax) and the header copy at r8 use that copy
;     HS_DG_NOSHA      no digest (out is not written)
; ----------------------------------------------------------------------------
%define HS_DG_READBACK  0x100
%define HS_DG_NOSHA     0x200
%define HS_WIN_LINES    64              ; lines fetched ahead of the hashing: one page

; frame of hs_digest (rbp)
%define HS_SHA_W        0               ; message schedule W[64] of the scalar rounds
%define HS_SHA_TAIL     256             ; the last block(s): rest of the data, 0x80, zeros, bit count
%define HS_SHA_H        384             ; state a..h
%define HS_SHA_OUT      416
%define HS_SHA_LEN      424
%define HS_SHA_HDR      432             ; where the descriptor and the header are copied to, or 0
%define HS_SHA_BASE     440             ; start of the data
%define HS_SHA_WBASE    448             ; the window: the lines of the image from here ...
%define HS_SHA_WEND     456             ; ... up to here are in HS_SHA_WIN
%define HS_SHA_FLAGS    464
%define HS_SHA_CRC      468             ; CRC-32C state of the read-back
%define HS_SHA_WIN      480             ; HS_WIN_LINES lines fetched from GPU-visible memory
%define HS_SHA_FRAME    (HS_SHA_WIN + HS_WIN_LINES * 64 + 8)
%if (HS_SHA_FRAME + 56) % 16 != 0       ; six pushes and the return address
%error "hotswap_core.asm: the frame of hs_digest does not keep the stack aligned"
%endif

HS_FN hs_cpu_features
    push rbx
    xor r8d,r8d
    mov eax,1
    cpuid
    mov r9d,ecx
    and ecx,(1 << 19) | (1 << 20)       ; SSE4.1 (movntdqa, pblendw) and SSE4.2 (crc32)
    cmp ecx,(1 << 19) | (1 << 20)
    jne .done
    or r8d,HS_CPU_SSE42                 ; what the loader itself needs
    test r9d,1 << 9                     ; SSSE3 (pshufb, palignr)
    jz .done
    xor eax,eax
    cpuid
    cmp eax,7
    jb .done
    mov eax,7
    xor ecx,ecx
    cpuid
    test ebx,1 << 29                    ; SHA
    jz .done
    or r8d,HS_CPU_SHA
.done:
%ifdef HS_TEST_HOOKS
    and r8d,[hs_test_cpu]               ; unit-test build: the features the test leaves on
%endif
    mov eax,r8d
    pop rbx
    ret

HS_FN hs_sha256
    push rdi
    push rsi
    push rdx
    call hs_cpu_features
    mov ecx,eax
    pop rdx
    pop rsi
    pop rdi
    ; falls through
HS_FN hs_sha256_x
    and ecx,HS_CPU_SHA
    xor r8d,r8d
    ; falls through
hs_digest:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,HS_SHA_FRAME
    mov rbp,rsp
    mov [rbp+HS_SHA_OUT],rdx
    mov [rbp+HS_SHA_LEN],rsi
    mov [rbp+HS_SHA_HDR],r8
    mov [rbp+HS_SHA_BASE],rdi
    mov [rbp+HS_SHA_WBASE],rdi
    mov [rbp+HS_SHA_WEND],rdi   ; nothing fetched yet
    mov [rbp+HS_SHA_FLAGS],ecx
    mov dword [rbp+HS_SHA_CRC],0xFFFFFFFF
    mov dword [rbp+HS_SHA_H+0],0x6a09e667
    mov dword [rbp+HS_SHA_H+4],0xbb67ae85
    mov dword [rbp+HS_SHA_H+8],0x3c6ef372
    mov dword [rbp+HS_SHA_H+12],0xa54ff53a
    mov dword [rbp+HS_SHA_H+16],0x510e527f
    mov dword [rbp+HS_SHA_H+20],0x9b05688c
    mov dword [rbp+HS_SHA_H+24],0x1f83d9ab
    mov dword [rbp+HS_SHA_H+28],0x5be0cd19
    mov r12,rdi                 ; cursor
    mov r13,rsi                 ; bytes left
.whole:
    cmp r13,64
    jb .last
    mov rsi,r12
    test dword [rbp+HS_SHA_FLAGS],HS_DG_READBACK
    jz .compress
    call hs_window_line         ; rsi = the line, in the frame
    test dword [rbp+HS_SHA_FLAGS],HS_DG_NOSHA
    jnz .crc
    call hs_sha256_compress     ; the bytes as they were fetched ...
.crc:
    mov ecx,64
    call hs_crc_line            ; ... then the checksum, which takes its own field as zero
    jmp .next
.compress:
    call hs_sha256_compress
.next:
    add r12,64
    sub r13,64
    jmp .whole
.last:
    mov rsi,r12
    test dword [rbp+HS_SHA_FLAGS],HS_DG_READBACK
    jz .tail
    test r13,r13
    jz .tail
    call hs_window_line         ; a whole line: behind the image it holds the fill of the cell
    mov ecx,r13d
    call hs_crc_line
    call hs_window_line         ; rsi = the line again (it is in the window)
.tail:
    test dword [rbp+HS_SHA_FLAGS],HS_DG_NOSHA
    jnz .done
    ; the rest, 0x80, zeros, and the bit count in the last 8 bytes of a block
    lea rdi,[rbp+HS_SHA_TAIL]
    mov rcx,r13
    rep movsb
    mov byte [rdi],0x80
    inc rdi
    lea rcx,[rbp+HS_SHA_TAIL+128]
    sub rcx,rdi
    xor eax,eax
    rep stosb
    mov rax,[rbp+HS_SHA_LEN]
    shl rax,3
    bswap rax
    cmp r13,56
    jae .two
    mov [rbp+HS_SHA_TAIL+56],rax
    lea rsi,[rbp+HS_SHA_TAIL]
    call hs_sha256_compress
    jmp .emit
.two:
    mov [rbp+HS_SHA_TAIL+120],rax
    lea rsi,[rbp+HS_SHA_TAIL]
    call hs_sha256_compress
    lea rsi,[rbp+HS_SHA_TAIL+64]
    call hs_sha256_compress
.emit:
    mov rdi,[rbp+HS_SHA_OUT]
    xor ecx,ecx
.word:
    mov eax,[rbp+HS_SHA_H+rcx*4]
    bswap eax
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .word
.done:
    mov eax,[rbp+HS_SHA_CRC]
    not eax
    add rsp,HS_SHA_FRAME
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; hs_window_line: r12 = a line of the image (GPU-visible memory), r13 = bytes of the image from
; there on, rbp = frame -> rsi = the copy of that line in the frame.
; When the line is not in the window, the window is refilled from it: up to HS_WIN_LINES lines,
; as far as the image goes, in one loop of streaming loads and nothing else (see docs/HOTSWAP.md,
; "Latency"). The first window holds the descriptor and the header (an image is longer than
; KB_CODE_OFF bytes): they also go to the caller's copy. Clobbers rax, rcx, rdi, xmm0..xmm3.
hs_window_line:
    cmp r12,[rbp+HS_SHA_WEND]
    jb .have
    lea rcx,[r13+63]
    shr rcx,6                   ; lines left, the last one whole
    mov eax,HS_WIN_LINES
    cmp rcx,rax
    cmova rcx,rax
    mov [rbp+HS_SHA_WBASE],r12
    mov rax,rcx
    shl rax,6
    add rax,r12
    mov [rbp+HS_SHA_WEND],rax
    mov rsi,r12
    lea rdi,[rbp+HS_SHA_WIN]
.fetch:
    movntdqa xmm0,[rsi]
    movntdqa xmm1,[rsi+16]
    movntdqa xmm2,[rsi+32]
    movntdqa xmm3,[rsi+48]
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm1
    movdqu [rdi+32],xmm2
    movdqu [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .fetch
    mov rdi,[rbp+HS_SHA_HDR]
    test rdi,rdi
    jz .have
    cmp r12,[rbp+HS_SHA_BASE]
    jne .have
    lea rsi,[rbp+HS_SHA_WIN]
    mov ecx,KB_CODE_OFF / 8
    rep movsq                   ; descriptor + header, as they were read back
.have:
    mov rsi,r12
    sub rsi,[rbp+HS_SHA_WBASE]
    lea rsi,[rbp+HS_SHA_WIN+rsi]
    ret

; hs_crc_line: ecx = bytes of the line at r12 that belong to the image; the line is in the
; window. Updates the read-back checksum; the header's CRC field counts as zero (it is cleared in
; the window's copy: call this after the line was hashed). Clobbers rax, rcx, rsi, rdi.
hs_crc_line:
    mov rdi,r12
    sub rdi,[rbp+HS_SHA_WBASE]
    lea rdi,[rbp+HS_SHA_WIN+rdi]
    mov rax,r12
    sub rax,[rbp+HS_SHA_BASE]
    cmp rax,KB_CRC & -64
    jne .update
    mov dword [rdi+(KB_CRC & 63)],0
.update:
    mov esi,ecx
    mov eax,[rbp+HS_SHA_CRC]
    call hs_crc_update
    mov [rbp+HS_SHA_CRC],eax
    ret

; hs_sha256_compress: rsi = one 64-byte block, rbp = frame. Preserves rbp, r12, r13.
hs_sha256_compress:
    test dword [rbp+HS_SHA_FLAGS],HS_CPU_SHA
    jz hs_sha256_block
    ; falls through

; hs_sha256_block_ni: the same compression with the SHA extensions. xmm1/xmm2 = state as
; ABEF / CDGH, xmm3..xmm6 = the message schedule, four words each. Clobbers rax, xmm0..xmm10.
; HS_NI_QUAD Ma, Mb, Md, k, schedule: rounds k..k+3, with W[k..k+3] in Ma.
;   schedule & 1: Mb = W[k+4..k+7]  (from Mb, Md and Ma)      schedule & 2: Md gets its sigma0 terms
%macro HS_NI_QUAD 5
    movdqa xmm0,%1
    movdqu xmm7,[rax+(%4)*4]
    paddd xmm0,xmm7
    sha256rnds2 xmm2,xmm1
%if (%5) & 1
    movdqa xmm7,%1
    palignr xmm7,%3,4
    paddd %2,xmm7
    sha256msg2 %2,%1
%endif
    pshufd xmm0,xmm0,0x0E
    sha256rnds2 xmm1,xmm2
%if (%5) & 2
    sha256msg1 %3,%1
%endif
%endmacro
hs_sha256_block_ni:
    lea rax,[hs_k256]
    movdqu xmm8,[hs_sha_bswap]
    movdqu xmm7,[rbp+HS_SHA_H]          ; d c b a
    movdqu xmm2,[rbp+HS_SHA_H+16]       ; h g f e
    pshufd xmm7,xmm7,0xB1               ; c d a b
    pshufd xmm2,xmm2,0x1B               ; e f g h
    movdqa xmm1,xmm7
    palignr xmm1,xmm2,8                 ; a b e f
    pblendw xmm2,xmm7,0xF0              ; c d g h
    movdqa xmm9,xmm1
    movdqa xmm10,xmm2
    movdqu xmm3,[rsi]
    movdqu xmm4,[rsi+16]
    movdqu xmm5,[rsi+32]
    movdqu xmm6,[rsi+48]
    pshufb xmm3,xmm8
    pshufb xmm4,xmm8
    pshufb xmm5,xmm8
    pshufb xmm6,xmm8
    HS_NI_QUAD xmm3,xmm3,xmm3,0,0
    HS_NI_QUAD xmm4,xmm4,xmm3,4,2
    HS_NI_QUAD xmm5,xmm5,xmm4,8,2
    HS_NI_QUAD xmm6,xmm3,xmm5,12,3
    HS_NI_QUAD xmm3,xmm4,xmm6,16,3
    HS_NI_QUAD xmm4,xmm5,xmm3,20,3
    HS_NI_QUAD xmm5,xmm6,xmm4,24,3
    HS_NI_QUAD xmm6,xmm3,xmm5,28,3
    HS_NI_QUAD xmm3,xmm4,xmm6,32,3
    HS_NI_QUAD xmm4,xmm5,xmm3,36,3
    HS_NI_QUAD xmm5,xmm6,xmm4,40,3
    HS_NI_QUAD xmm6,xmm3,xmm5,44,3
    HS_NI_QUAD xmm3,xmm4,xmm6,48,3
    HS_NI_QUAD xmm4,xmm5,xmm3,52,1
    HS_NI_QUAD xmm5,xmm6,xmm4,56,1
    HS_NI_QUAD xmm6,xmm6,xmm6,60,0
    paddd xmm1,xmm9
    paddd xmm2,xmm10
    pshufd xmm7,xmm1,0x1B               ; f e b a
    pshufd xmm2,xmm2,0xB1               ; d c h g
    movdqa xmm1,xmm7
    pblendw xmm1,xmm2,0xF0              ; d c b a
    palignr xmm2,xmm7,8                 ; h g f e
    movdqu [rbp+HS_SHA_H],xmm1
    movdqu [rbp+HS_SHA_H+16],xmm2
    ret

; hs_sha256_block: rsi = one 64-byte block, rbp = frame. Preserves rbp, r12, r13.
hs_sha256_block:
    push r12
    push r13
    xor ecx,ecx
.load:
    mov eax,[rsi+rcx*4]
    bswap eax
    mov [rbp+HS_SHA_W+rcx*4],eax
    inc ecx
    cmp ecx,16
    jb .load
.schedule:
    mov eax,[rbp+HS_SHA_W+rcx*4-8]      ; W[i-2]
    mov edx,eax
    mov ebx,eax
    ror eax,17
    ror edx,19
    shr ebx,10
    xor eax,edx
    xor eax,ebx
    add eax,[rbp+HS_SHA_W+rcx*4-28]     ; W[i-7]
    mov edx,[rbp+HS_SHA_W+rcx*4-60]     ; W[i-15]
    mov ebx,edx
    mov edi,edx
    ror edx,7
    ror ebx,18
    shr edi,3
    xor edx,ebx
    xor edx,edi
    add eax,edx
    add eax,[rbp+HS_SHA_W+rcx*4-64]     ; W[i-16]
    mov [rbp+HS_SHA_W+rcx*4],eax
    inc ecx
    cmp ecx,64
    jb .schedule

    mov r8d,[rbp+HS_SHA_H+0]            ; a
    mov r9d,[rbp+HS_SHA_H+4]            ; b
    mov r10d,[rbp+HS_SHA_H+8]           ; c
    mov r11d,[rbp+HS_SHA_H+12]          ; d
    mov r14d,[rbp+HS_SHA_H+16]          ; e
    mov r15d,[rbp+HS_SHA_H+20]          ; f
    mov esi,[rbp+HS_SHA_H+24]           ; g
    mov edi,[rbp+HS_SHA_H+28]           ; h
    lea r12,[hs_k256]
    xor ecx,ecx
.round:
    mov eax,r14d
    mov edx,r14d
    mov ebx,r14d
    ror eax,6
    ror edx,11
    ror ebx,25
    xor eax,edx
    xor eax,ebx                         ; S1(e)
    add eax,edi                         ; + h
    mov edx,r15d
    xor edx,esi
    and edx,r14d
    xor edx,esi                         ; Ch(e,f,g)
    add eax,edx
    add eax,[r12+rcx*4]                 ; + K[i]
    add eax,[rbp+HS_SHA_W+rcx*4]        ; + W[i]   = T1
    mov edx,r8d
    mov ebx,r8d
    mov r13d,r8d
    ror edx,2
    ror ebx,13
    ror r13d,22
    xor edx,ebx
    xor edx,r13d                        ; S0(a)
    mov ebx,r8d
    or ebx,r9d
    and ebx,r10d
    mov r13d,r8d
    and r13d,r9d
    or ebx,r13d                         ; Maj(a,b,c)
    add edx,ebx                         ; T2
    mov edi,esi                         ; h = g
    mov esi,r15d                        ; g = f
    mov r15d,r14d                       ; f = e
    lea r14d,[r11+rax]                  ; e = d + T1
    mov r11d,r10d                       ; d = c
    mov r10d,r9d                        ; c = b
    mov r9d,r8d                         ; b = a
    lea r8d,[rax+rdx]                   ; a = T1 + T2
    inc ecx
    cmp ecx,64
    jb .round
    add [rbp+HS_SHA_H+0],r8d
    add [rbp+HS_SHA_H+4],r9d
    add [rbp+HS_SHA_H+8],r10d
    add [rbp+HS_SHA_H+12],r11d
    add [rbp+HS_SHA_H+16],r14d
    add [rbp+HS_SHA_H+20],r15d
    add [rbp+HS_SHA_H+24],esi
    add [rbp+HS_SHA_H+28],edi
    pop r13
    pop r12
    ret

; ----------------------------------------------------------------------------
; hs_receipt_match(rdi=image, rsi=bundle bytes, rdx=receipt) -> rax; rbx = ctx
; 0 when the receipt's digest is the SHA-256 of exactly these bytes, else
; HS_E_UNVERIFIED. The digest is computed here, never taken from the image.
; ----------------------------------------------------------------------------
hs_receipt_match:
    push r12
    sub rsp,KR_DIGEST_BYTES
    mov r12,rdx
    mov rdx,rsp
    mov ecx,[rbx+HSX_CPU]
    and ecx,HS_CPU_SHA
    xor r8d,r8d
    call hs_digest
    mov rax,[rsp]
    xor rax,[r12+KR_DIGEST]
    mov rcx,[rsp+8]
    xor rcx,[r12+KR_DIGEST+8]
    or rax,rcx
    mov rcx,[rsp+16]
    xor rcx,[r12+KR_DIGEST+16]
    or rax,rcx
    mov rcx,[rsp+24]
    xor rcx,[r12+KR_DIGEST+24]
    or rax,rcx
    jz .out                     ; rax = 0
    mov rax,HS_E_UNVERIFIED
.out:
    add rsp,KR_DIGEST_BYTES
    pop r12
    ret

; ----------------------------------------------------------------------------
; hs_validate_image(rdi=ctx, rsi=src, rdx=bytes, ecx=slot, r8d=kind, r9=receipt) -> status
; kind = KB_F_GOLDEN or KB_F_CANDIDATE (anything else: HS_E_ARG). Reads only host memory;
; changes nothing. A candidate is also checked against the golden image of its slot.
; ----------------------------------------------------------------------------
HS_FN hs_validate_image
    push rbx
    mov rbx,rdi
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_NONE
    je .out
    mov rax,HS_E_ARG
    cmp r8d,KB_F_GOLDEN
    je .kind_ok
    cmp r8d,KB_F_CANDIDATE
    jne .out
.kind_ok:
    mov rax,HS_E_SLOT
    cmp ecx,[rbx+HSX_NSLOTS]
    jae .out
    cmp r8d,KB_F_CANDIDATE
    jne .validate
    ; a candidate is judged against the golden of its slot: there has to be one
    mov eax,ecx
    shl rax,HSR_SHIFT
    cmp qword [rbx+HSX_REG+rax+HSR_GOLDEN_VA],0
    mov rax,HS_E_SLOT
    je .out
.validate:
    call hs_validate
.out:
    pop rbx
    ret

; hs_validate: rbx=ctx, rsi=src, rdx=bytes, ecx=slot, r8d=kind (KB_F_GOLDEN or KB_F_CANDIDATE),
;              r9=receipt -> rax; when rax = 0 also rdx = bundle bytes, rcx = guard bytes
; The two sizes are read from the source once, checked, and kept in the frame ([rsp+0] bundle
; bytes, [rsp+8] guard bytes): the checksum and the digest here, and the copy the caller makes
; with the returned values, all use those, whatever the source holds later.
hs_validate:
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,16
    mov qword [rsp+0],0
    mov qword [rsp+8],0
    mov r12,rsi                 ; image in host memory
    mov rbp,r9                  ; receipt (host-owned), or 0
    mov r9,rdx                  ; bytes available at src
    mov r14d,ecx                ; slot
    mov r15d,r8d                ; kind
    mov r13,[rbx+HSX_TARGET]    ; target row

    mov rax,HS_E_SIZE
    cmp r9,KB_CODE_OFF + 4
    jb .out
    mov rax,HS_E_MAGIC
    cmp dword [r12+KB_MAGIC_OFF],KB_MAGIC
    jne .out
    mov rax,HS_E_ABI
    cmp word [r12+KB_ABI],KB_ABI_VERSION
    jne .out
    cmp word [r12+KB_HDR_SIZE],KB_HDR_BYTES
    jne .out

    ; built for this target and for the queue kind of this backend
    mov rax,HS_E_TARGET
    mov cx,[r12+KB_TARGET]
    cmp cx,[r13+KBT_ID]
    jne .out
    mov cl,[r12+KB_WAVE]
    cmp cl,[r13+KBT_WAVE]
    jne .out
    movzx ecx,byte [r12+KB_QUEUE]
    cmp ecx,[rbx+HSX_QUEUE]
    jne .out
    mov cx,[r12+KB_KCP]
    cmp cx,[r13+KBT_KCP]
    jne .out

    ; flags: nothing unknown, exactly the kind asked for, no waived encoding in a candidate
    mov rax,HS_E_FLAGS
    mov ecx,[r12+KB_FLAGS]
    test ecx,~KB_F_KNOWN
    jnz .out
    cmp dword [r12+KB_RSVD],0
    jne .out
    mov edx,ecx
    and edx,KB_F_GOLDEN | KB_F_CANDIDATE
    cmp edx,r15d
    jne .out
    test ecx,KB_F_CANDIDATE
    jz .flags_ok
    test ecx,KB_F_NONCANONICAL
    jnz .out
.flags_ok:

    ; static-gate receipt: a host-owned record, passed beside the image. Nothing inside the image
    ; counts (see docs/HOTSWAP.md, "Trust boundary: the receipt"). Its digest is compared at the end.
    test dword [rbx+HSX_POLICY],HS_POL_REQUIRE_VERIFIED
    jz .receipt_ok
    mov rax,HS_E_UNVERIFIED
    test rbp,rbp
    jz .out
    cmp dword [rbp+KR_MAGIC_OFF],KR_MAGIC
    jne .out
    cmp dword [rbp+KR_VERSION_OFF],KR_VERSION
    jne .out
    mov rdx,[rbx+HSX_RULESET]
    test rdx,rdx
    jz .receipt_ok
    cmp rdx,[rbp+KR_RULESET]
    jne .out
.receipt_ok:

    ; generation 0 is the golden image and only that
    mov rax,HS_E_GENERATION
    mov rdx,[r12+KB_GENERATION]
    cmp r15d,KB_F_GOLDEN
    jne .gen_candidate
    test rdx,rdx
    jnz .out
    jmp .gen_ok
.gen_candidate:
    test rdx,rdx
    jz .out
.gen_ok:

    ; sizes (read once: see the head of this routine)
    mov rax,HS_E_SIZE
    mov ecx,[r12+KB_BUNDLE_BYTES]
    cmp rcx,r9
    ja .out
    cmp ecx,KB_CODE_OFF + 4
    jb .out
    mov edx,ecx
    sub edx,KB_CODE_OFF
    cmp edx,[r12+KB_CODE_BYTES]
    jne .out
    test edx,3
    jnz .out
    mov edx,[r12+KB_GUARD]
    cmp edx,KB_GUARD_BYTES
    jb .out
    test edx,KB_PAGE - 1
    jnz .out
    mov [rsp+0],rcx
    mov [rsp+8],rdx
    HS_TEST_POINT HS_TP_VALIDATE_SIZED

    ; the header repeats the kernel descriptor exactly; the descriptor uses none of its reserved
    ; bytes and preloads nothing beyond what kernel_code_properties names
    mov rax,HS_E_DESC
    cmp qword [r12+KD_ENTRY_OFF],KB_CODE_OFF
    jne .out
    cmp dword [r12+KD_RSVD0],0
    jne .out
    cmp qword [r12+KD_RSVD1],0
    jne .out
    cmp qword [r12+KD_RSVD1+8],0
    jne .out
    cmp dword [r12+KD_RSVD1+16],0
    jne .out
    cmp word [r12+KD_KERNARG_PRELOAD],0
    jne .out
    cmp dword [r12+KD_RSVD3],0
    jne .out
    mov ecx,[r12+KD_LDS_BYTES]
    cmp ecx,[r12+KB_LDS_BYTES]
    jne .out
    mov ecx,[r12+KD_SCRATCH_BYTES]
    cmp ecx,[r12+KB_SCRATCH_BYTES]
    jne .out
    mov ecx,[r12+KD_KERNARG_BYTES]
    cmp ecx,[r12+KB_KERNARG_BYTES]
    jne .out
    mov ecx,[r12+KD_RSRC1]
    cmp ecx,[r12+KB_RSRC1]
    jne .out
    mov ecx,[r12+KD_RSRC3]
    cmp ecx,[r12+KB_RSRC3]
    jne .out
    mov cx,[r12+KD_KCP]
    cmp cx,[r12+KB_KCP]
    jne .out
    ; RSRC2: a PM4 backend programs the header value, which has the static LDS size folded in
    ; (in the target's unit; a size that does not fit the field is refused, never truncated). On
    ; an AQL queue the command processor reads the descriptor and derives LDS_SIZE itself: the
    ; field is zero there, and the header repeats the descriptor.
    mov edx,[r12+KD_RSRC2]
    mov r11d,[r13+KBT_LDS_FIELD_MASK]
    cmp dword [rbx+HSX_QUEUE],KB_Q_PM4
    je .rsrc2_fold
    movzx ecx,byte [r13+KBT_LDS_FIELD_SHIFT]
    shl r11d,cl
    test edx,r11d
    jnz .out
    jmp .rsrc2_cmp
.rsrc2_fold:
    mov r10d,[r12+KB_LDS_BYTES]
    movzx ecx,byte [r13+KBT_LDS_UNIT_LOG2]
    mov eax,1
    shl rax,cl
    dec rax
    add r10,rax
    shr r10,cl                  ; LDS units, rounded up
    mov rax,HS_E_LDS
    cmp r10,r11
    ja .out                     ; more than RSRC2.LDS_SIZE holds
    mov rax,HS_E_DESC
    movzx ecx,byte [r13+KBT_LDS_FIELD_SHIFT]
    shl r10d,cl
    shl r11d,cl
    not r11d
    and edx,r11d
    or edx,r10d
.rsrc2_cmp:
    cmp edx,[r12+KB_RSRC2]
    jne .out

    ; no priority, privilege, debug, trap, exception or reserved bit, in a golden or a candidate
    mov rax,HS_E_MODE
    mov ecx,[r12+KB_RSRC1]
    test ecx,[r13+KBT_RSRC1_DENY]
    jnz .out
    mov ecx,[r12+KB_RSRC2]
    test ecx,[r13+KBT_RSRC2_DENY]
    jnz .out

    ; RSRC3: the right kind for the target, only the bits it defines, and a value
    ; the backend can actually program
    mov rax,HS_E_RSRC3
    mov cl,[r12+KB_RSRC3_KIND]
    cmp cl,[r13+KBT_RSRC3_KIND]
    jne .out
    mov ecx,[r12+KB_RSRC3]
    mov edx,[r13+KBT_RSRC3_MASK]
    not edx
    test ecx,edx
    jnz .out
    cmp dword [rbx+HSX_QUEUE],KB_Q_AQL
    je .rsrc3_ok                ; the command processor reads RSRC3 from the descriptor
    test dword [rbx+HSX_CAPS],HSB_CAP_RSRC3
    jnz .rsrc3_ok
    cmp ecx,[r13+KBT_RSRC3_LEGACY]
    jne .out                    ; this host programs one RSRC3 value for every kernel
.rsrc3_ok:

    ; registers: declared <= allocated by RSRC1 <= what the target has. (That the code uses
    ; no register above the declared count is a rule of the static gate, which decodes it.)
    mov rax,HS_E_REGS
    movzx ecx,word [r12+KB_VGPRS]
    test ecx,ecx
    jz .out
    movzx edx,word [r12+KB_AGPRS]
    add ecx,edx
    movzx edx,word [r13+KBT_VGPR_MAX]
    cmp ecx,edx
    ja .out
    mov edx,[r12+KB_RSRC1]
    and edx,KD_RSRC1_VGPRS_MASK
    inc edx
    movzx r10d,byte [r13+KBT_VGPR_GRANULE]
    imul edx,r10d                           ; vector registers RSRC1 allocates
    cmp ecx,edx
    ja .out
    movzx r10d,word [r13+KBT_VGPR_MAX]
    cmp edx,r10d
    ja .out                                 ; more allocated than the target has
    ; accumulation registers (CDNA): one register file, VGPRs below RSRC3's accumulation
    ; offset and the accumulation registers from there to the end of the allocation
    movzx r10d,word [r12+KB_AGPRS]
    cmp byte [r13+KBT_RSRC3_KIND],KB_R3_ACCUM
    je .accum
    test r10d,r10d
    jnz .out                                ; the target has no accumulation registers
    jmp .agpr_ok
.accum:
    mov r11d,[r12+KB_RSRC3]
    and r11d,0x3F
    inc r11d
    shl r11d,2                              ; first accumulation register
    movzx ecx,word [r12+KB_VGPRS]
    cmp ecx,r11d
    ja .out
    add r11d,r10d
    cmp r11d,edx
    ja .out
.agpr_ok:
    movzx ecx,word [r12+KB_SGPRS]           ; declared SGPRs
    movzx edx,word [r13+KBT_SGPR_MAX]
    cmp ecx,edx
    ja .out
    mov r10d,[r12+KB_RSRC1]
    shr r10d,KD_RSRC1_SGPRS_SHIFT
    and r10d,KD_RSRC1_SGPRS_MASK            ; RSRC1.SGPRS
    movzx r11d,byte [r13+KBT_SGPR_GRANULE]
    test r11d,r11d
    jnz .sgpr_blocks
    test r10d,r10d                          ; not encoded on this target: the field is 0 and
    jnz .out                                ; every addressable SGPR is allocated
    jmp .sgpr_ok
.sgpr_blocks:
    inc r10d
    imul r10d,r11d                          ; SGPRs RSRC1 allocates
    lea r9d,[rcx+KB_SGPR_RESERVED]          ; the kernel's own and the reserved ones above them
    cmp r9d,r10d
    ja .out                                 ; more than are allocated
    sub r10d,r11d
    add edx,KB_SGPR_RESERVED
    cmp r10d,edx
    jae .out                                ; allocation beyond the target's last block
.sgpr_ok:
    ; user SGPRs: the header repeats RSRC2.USER_SGPR; the contract preloads the kernarg
    ; segment pointer and nothing else; the preloaded registers are among the declared ones
    mov edx,[r12+KB_RSRC2]
    shr edx,KD_RSRC2_USER_SGPR_SHIFT
    and edx,KD_RSRC2_USER_SGPR_MASK
    movzx r10d,word [r12+KB_USER_SGPRS]
    cmp r10d,edx
    jne .out
    cmp r10d,KB_USER_SGPRS_KERNARG
    jne .out
    cmp r10d,ecx
    ja .out

    ; LDS: static size within the target; a larger per-launch size only where the backend
    ; programs the LDS size of each launch
    mov rax,HS_E_LDS
    mov ecx,[r12+KB_LDS_BYTES]
    mov edx,[r13+KBT_LDS_MAX]
    cmp ecx,edx
    ja .out
    mov r10d,[r12+KB_LDS_DYN_MAX]
    test r10d,r10d
    jz .lds_ok
    cmp r10d,edx
    ja .out
    cmp r10d,ecx
    jb .out
    test dword [rbx+HSX_CAPS],HSB_CAP_LDS_DYN
    jz .out
.lds_ok:

    ; scratch: only where the backend provisions it
    mov rax,HS_E_SCRATCH
    test dword [rbx+HSX_CAPS],HSB_CAP_SCRATCH
    jnz .scratch_ok
    cmp dword [r12+KB_SCRATCH_BYTES],0
    jne .out
    test dword [r12+KB_RSRC2],KD_RSRC2_SCRATCH_EN
    jnz .out
.scratch_ok:

    ; launch record
    mov rax,HS_E_LAUNCH
    mov ecx,[r12+KB_WG_SIZE]
    test ecx,ecx
    jz .out
    cmp ecx,[r13+KBT_WG_MAX]
    ja .out
    movzx edx,byte [r13+KBT_WAVE]
    dec edx
    test ecx,edx                ; a whole number of waves (the wave size is a power of two)
    jnz .out
    cmp dword [r12+KB_GRID_MUL],0
    je .out
    cmp dword [r12+KB_GRID_SHR],31
    ja .out
    cmp byte [r12+KB_BARRIER],HS_BAR_SYSTEM
    ja .out

    ; built for this slot (or for any)
    mov rax,HS_E_SLOT
    mov ecx,[r12+KB_SLOT]
    cmp ecx,KB_SLOT_ANY
    je .slot_ok
    cmp ecx,r14d
    jne .out
.slot_ok:

    ; a candidate keeps the slot's contract and may change only what a kernel owns:
    ; register counts in RSRC1, LDS_SIZE in RSRC2, RSRC3. Every other RSRC bit
    ; (privilege, debug, traps, float mode, user SGPRs, scratch, ...) is pinned to the golden.
    cmp r15d,KB_F_CANDIDATE
    jne .crc
    mov ecx,r14d
    shl rcx,HSR_SHIFT
    mov rax,HS_E_CONTRACT
    mov edx,[rbx+HSX_REG+rcx+HSR_CONTRACT]
    cmp edx,[r12+KB_CONTRACT]
    jne .out
    mov ecx,r14d
    shl rcx,HSE_SHIFT
    lea r10,[rbx+HSX_TBL_GOLDEN+HST_ENTRIES]
    add r10,rcx                 ; launch record of the golden image
    mov rax,HS_E_PINNED
    mov ecx,[r12+KB_RSRC1]
    xor ecx,[r10+HSE_RSRC1]
    mov edx,[r13+KBT_RSRC1_COUNTS]
    not edx
    test ecx,edx
    jnz .out
    mov edx,[r13+KBT_LDS_FIELD_MASK]
    movzx ecx,byte [r13+KBT_LDS_FIELD_SHIFT]
    shl edx,cl
    not edx
    mov ecx,[r12+KB_RSRC2]
    xor ecx,[r10+HSE_RSRC2]
    test ecx,edx
    jnz .out
    mov ecx,[r12+KB_KERNARG_BYTES]
    cmp ecx,[r10+HSE_KERNARG_BYTES]
    jne .out

.crc:
    mov rdi,r12
    mov rsi,[rsp+0]
    call hs_image_crc
    cmp eax,[r12+KB_CRC]
    mov rax,HS_E_CRC
    jne .out
    ; the receipt was issued for exactly these bytes
    xor eax,eax
    test dword [rbx+HSX_POLICY],HS_POL_REQUIRE_VERIFIED
    jz .out
    mov rdi,r12
    mov rsi,[rsp+0]
    mov rdx,rbp
    call hs_receipt_match
.out:
    mov rdx,[rsp+0]
    mov rcx,[rsp+8]
    add rsp,16
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ----------------------------------------------------------------------------
; hs_install: rbx=ctx, rdi=destination (CPU mapping of GPU-visible memory),
;             rsi=image in host memory, rdx=bundle bytes, ecx=guard bytes,
;             r8=receipt, r9=header copy (KB_CODE_OFF bytes of host memory) -> rax
; Writes the image and its executable guard, makes the writes visible to the GPU
; and checks the installed copy through the same mapping: its checksum, and under
; HS_POL_REQUIRE_VERIFIED that it is byte for byte what the receipt was issued for.
; The copy is read back once (see hs_digest, HS_DG_READBACK); its descriptor and header
; are left in the caller's header copy, from which the launch record is filled.
; The sizes are the caller's, read once and checked against the cell.
; Frame: [rsp+0] digest of the installed copy.
; ----------------------------------------------------------------------------
hs_install:
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,KR_DIGEST_BYTES     ; the backend operation is called with a 16-byte aligned stack
    mov r12,rdi
    mov r14,rdx
    mov r15,r8
    mov rbp,r9
    mov r13d,ecx                ; guard bytes
    mov rcx,rdx
    rep movsb                   ; descriptor + header + code
    ; from the end of the code to the end of its page, then the guard: s_endpgm
    lea rcx,[r14+KB_PAGE-1]
    and rcx,-KB_PAGE
    sub rcx,r14
    add rcx,r13
    shr rcx,2
    mov r8,[rbx+HSX_TARGET]
    mov eax,[r8+KBT_ENDPGM]
    rep stosd
    sfence
    HS_CTL_ENTER                ; a backend operation: never beside a dispatch
    HS_BCALL HSB_FLUSH_WRITES
    HS_CTL_LEAVE
    ; read the installed copy back, once
    mov rdi,r12
    mov rsi,r14
    mov rdx,rsp
    mov r8,rbp
    mov ecx,[rbx+HSX_CPU]
    and ecx,HS_CPU_SHA
    or ecx,HS_DG_READBACK
    test dword [rbx+HSX_POLICY],HS_POL_REQUIRE_VERIFIED
    jnz .read
    or ecx,HS_DG_NOSHA
.read:
    call hs_digest
    cmp eax,[rbp+KB_CRC]
    mov rax,HS_E_READBACK
    jne .out
    xor eax,eax
    test dword [rbx+HSX_POLICY],HS_POL_REQUIRE_VERIFIED
    jz .out
    mov rax,[rsp]
    xor rax,[r15+KR_DIGEST]
    mov rcx,[rsp+8]
    xor rcx,[r15+KR_DIGEST+8]
    or rax,rcx
    mov rcx,[rsp+16]
    xor rcx,[r15+KR_DIGEST+16]
    or rax,rcx
    mov rcx,[rsp+24]
    xor rcx,[r15+KR_DIGEST+24]
    or rax,rcx
    jz .out                     ; rax = 0
    mov rax,HS_E_READBACK       ; what was installed is not what was verified
.out:
    add rsp,KR_DIGEST_BYTES
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; hs_fill_entry: rdi=launch record, rsi=descriptor + header of the installed image as hs_install read
;                them back (host memory), rdx=GPU address, ecx=cell
hs_fill_entry:
    mov [rdi+HSE_BUNDLE_VA],rdx
    mov rax,[rsi+KB_GENERATION]
    mov [rdi+HSE_GENERATION],rax
    mov eax,[rsi+KB_RSRC1]
    mov [rdi+HSE_RSRC1],eax
    mov eax,[rsi+KB_RSRC2]
    mov [rdi+HSE_RSRC2],eax
    mov eax,[rsi+KB_RSRC3]
    mov [rdi+HSE_RSRC3],eax
    mov eax,[rsi+KB_LDS_BYTES]
    mov [rdi+HSE_LDS_BYTES],eax
    mov eax,[rsi+KB_WG_SIZE]
    mov [rdi+HSE_WG_SIZE],eax
    mov eax,[rsi+KB_GRID_MUL]
    mov [rdi+HSE_GRID_MUL],eax
    mov eax,[rsi+KB_GRID_SHR]
    mov [rdi+HSE_GRID_SHR],eax
    mov al,[rsi+KB_BARRIER]
    mov [rdi+HSE_BARRIER],al
    mov al,[rsi+KB_WAVE]
    mov [rdi+HSE_WAVE],al
    mov ax,[rsi+KB_FLAGS]
    mov [rdi+HSE_FLAGS],ax
    mov eax,[rsi+KB_KERNARG_BYTES]
    mov [rdi+HSE_KERNARG_BYTES],eax
    mov eax,[rsi+KB_SCRATCH_BYTES]
    mov [rdi+HSE_SCRATCH_BYTES],eax
    mov [rdi+HSE_CELL],ecx
    mov eax,[rsi+KB_LDS_DYN_MAX]
    mov [rdi+HSE_LDS_DYN_MAX],eax
    ret

; hs_promote_draining: rbx=ctx. With admission closed, the queue was proved idle and a cache
; invalidate is in effect for whatever is dispatched next: nothing can refer to an unpublished
; image any more, on the GPU or in a cache. Clobbers rax, rcx, rdx.
hs_promote_draining:
    cmp dword [rbx+HSX_DRAINING],0
    je .done
    mov ecx,[rbx+HSX_NCELLS]
    lea rdx,[rbx+HSX_CELLS]
.cell:
    cmp dword [rdx+HSC_STATE],HSC_DRAINING
    jne .next
    mov dword [rdx+HSC_STATE],HSC_RETIRED
.next:
    add rdx,HSC_BYTES
    dec ecx
    jnz .cell
    mov dword [rbx+HSX_DRAINING],0
.done:
    ret

; ----------------------------------------------------------------------------
; hs_init(rdi=ctx, rsi=cfg) -> status
; ----------------------------------------------------------------------------
HS_FN hs_init
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
    mov ecx,HSX_BYTES / 8
    xor eax,eax
    rep stosq
    call hs_cpu_features
    mov [rbx+HSX_CPU],eax
    test eax,HS_CPU_SSE42               ; the image checksum and the read-back use crc32 and movntdqa
    mov rax,HS_E_CPU
    jz .out

    mov rax,HS_E_ARG
    mov rdx,[r12+HSI_BACKEND]
    test rdx,rdx
    jz .out
    mov ecx,[rdx+HSB_TARGET_ID]
    dec ecx
    cmp ecx,KB_TGT_COUNT
    jae .out
    shl ecx,6                   ; KBT_BYTES
    lea r8,[kb_targets]
    add r8,rcx
    mov [rbx+HSX_TARGET],r8
    ; the backend drives one queue kind, and it is one this target is qualified for
    mov ecx,[rdx+HSB_QUEUE]
    cmp ecx,KB_Q_PM4
    je .queue_named
    cmp ecx,KB_Q_AQL
    jne .out
.queue_named:
    test cl,[r8+KBT_QUEUES]
    jz .out
    mov [rbx+HSX_QUEUE],ecx
    ; every mandatory operation is provided (rebind and protect are optional)
    cmp qword [rdx+HSB_FLUSH_WRITES],0
    je .out
    cmp qword [rdx+HSB_DRAIN],0
    je .out
    cmp qword [rdx+HSB_INVALIDATE],0
    je .out
    cmp qword [rdx+HSB_FLUSH_ICACHE],0
    je .out
    cmp qword [rdx+HSB_ENQUEUE],0
    je .out
    cmp qword [rdx+HSB_SYNC],0
    je .out
    mov [rbx+HSX_BACKEND],rdx
    mov rcx,[r12+HSI_BCTX]
    mov [rbx+HSX_BCTX],rcx
    ; capabilities in effect: the backend's, plus the per-context ones its opener obtained
    mov ecx,[r12+HSI_CAPS]
    test ecx,~HSB_CAP_RUNTIME
    jnz .out
    or ecx,[rdx+HSB_CAPS]
    mov [rbx+HSX_CAPS],ecx
    mov r9d,[r12+HSI_POLICY]
    test r9d,~(HS_POL_REQUIRE_VERIFIED | HS_POL_REQUIRE_CODE_RO)
    jnz .out
    test r9d,HS_POL_REQUIRE_CODE_RO
    jz .policy_ok
    mov rax,HS_E_BACKEND
    test ecx,HSB_CAP_CODE_RO
    jz .out                     ; the GPU could write to the code regions
    mov rax,HS_E_ARG
.policy_ok:

    mov ecx,[r12+HSI_NSLOTS]
    test ecx,ecx
    jz .out
    cmp ecx,HS_SLOT_CAP
    ja .out
    mov [rbx+HSX_NSLOTS],ecx
    mov [rbx+HSX_TBL_GOLDEN+HST_NSLOTS],ecx
    mov [rbx+HSX_TBL_A+HST_NSLOTS],ecx
    mov [rbx+HSX_TBL_B+HST_NSLOTS],ecx
    mov dword [rbx+HSX_TBL_GOLDEN+HST_FLAGS],HST_F_GOLDEN

    ; golden region: mapped, page aligned, room for at least one image
    mov rcx,[r12+HSI_GOLD_CPU]
    mov rdx,[r12+HSI_GOLD_GPU]
    mov r8,[r12+HSI_GOLD_BYTES]
    test rcx,rcx
    jz .out
    test rdx,rdx
    jz .out
    mov r9,rcx
    or r9,rdx
    or r9,r8
    test r9,KB_PAGE-1
    jnz .out
    cmp r8,2*KB_PAGE
    jb .out
    mov [rbx+HSX_GOLD_CPU],rcx
    mov [rbx+HSX_GOLD_GPU],rdx
    mov [rbx+HSX_GOLD_BYTES],r8

    ; staging arena: mapped, page aligned, whole cells
    mov rcx,[r12+HSI_STAGE_CPU]
    mov rdx,[r12+HSI_STAGE_GPU]
    mov r8,[r12+HSI_CELL_BYTES]
    test rcx,rcx
    jz .out
    test rdx,rdx
    jz .out
    mov r9,rcx
    or r9,rdx
    or r9,r8
    test r9,KB_PAGE-1
    jnz .out
    cmp r8,2*KB_PAGE
    jb .out
    mov [rbx+HSX_STAGE_CPU],rcx
    mov [rbx+HSX_STAGE_GPU],rdx
    mov [rbx+HSX_CELL_BYTES],r8
    mov rax,[r12+HSI_STAGE_BYTES]
    xor edx,edx
    div r8                      ; cells that fit
    mov ecx,HS_CELL_CAP
    cmp rax,rcx
    cmova rax,rcx
    mov ecx,eax
    mov rax,HS_E_ARG
    test ecx,ecx
    jz .out
    mov [rbx+HSX_NCELLS],ecx

    mov ecx,[r12+HSI_POLICY]
    mov [rbx+HSX_POLICY],ecx
    mov rcx,[r12+HSI_RULESET]
    mov [rbx+HSX_RULESET],rcx
    mov dword [rbx+HSX_STATE],HS_ST_INIT
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_golden(rdi=ctx, esi=slot, rdx=src, rcx=bytes, r8=receipt) -> image GPU address / status < 0
; Installs the reviewed baseline image of a slot into the golden region.
; Frame: [rsp+0] bundle bytes, [rsp+8] guard bytes (as hs_validate read and checked them),
;        [rsp+24] descriptor + header of the installed image, as read back (KB_CODE_OFF bytes).
; ----------------------------------------------------------------------------
%define HS_GOLDEN_FRAME (24 + KB_CODE_OFF)
HS_FN hs_golden
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,HS_GOLDEN_FRAME
    mov rbx,rdi
    mov r12d,esi
    mov r13,rdx
    mov r14,rcx
    mov rbp,r8                  ; receipt
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_INIT
    jne .out
    mov rax,HS_E_SLOT
    cmp r12d,[rbx+HSX_NSLOTS]
    jae .out
    mov ecx,r12d
    shl rcx,HSR_SHIFT
    lea r15,[rbx+HSX_REG+rcx]   ; registry entry
    cmp qword [r15+HSR_GOLDEN_VA],0
    jne .out                    ; a slot has one golden

    mov rsi,r13
    mov rdx,r14
    mov ecx,r12d
    mov r8d,KB_F_GOLDEN
    mov r9,rbp
    call hs_validate
    test rax,rax
    jnz .reject

    ; the sizes hs_validate checked; every later step uses these copies
    mov [rsp+0],rdx
    mov [rsp+8],rcx
    mov rax,rdx
    add rax,KB_PAGE-1
    and rax,-KB_PAGE
    add rax,rcx
    mov r14,rax                 ; bytes this image occupies: code rounded up to a page + guard
    add rax,[rbx+HSX_GOLD_USED]
    cmp rax,[rbx+HSX_GOLD_BYTES]
    mov rdx,HS_E_NOSPACE
    ja .reject_rdx

    mov rdi,[rbx+HSX_GOLD_CPU]
    add rdi,[rbx+HSX_GOLD_USED]
    mov rsi,r13
    mov rdx,[rsp+0]
    mov ecx,[rsp+8]
    mov r8,rbp
    lea r9,[rsp+24]
    call hs_install
    test rax,rax
    jnz .reject

    lea rsi,[rsp+24]            ; descriptor + header of the installed image
    mov rdx,[rbx+HSX_GOLD_GPU]
    add rdx,[rbx+HSX_GOLD_USED] ; its GPU address
    add [rbx+HSX_GOLD_USED],r14
    mov [r15+HSR_GOLDEN_VA],rdx
    mov eax,[rsi+KB_CONTRACT]
    mov [r15+HSR_CONTRACT],eax
    mov dword [r15+HSR_ACTIVE_CELL],HS_CELL_GOLDEN
    mov ecx,r12d
    shl rcx,HSE_SHIFT
    lea rdi,[rbx+HSX_TBL_GOLDEN+HST_ENTRIES]
    add rdi,rcx
    mov ecx,HS_CELL_GOLDEN
    call hs_fill_entry
    mov rax,[r15+HSR_GOLDEN_VA]
    jmp .out
.reject_rdx:
    mov rax,rdx
.reject:
    inc dword [r15+HSR_REJECTS]
    inc qword [rbx+HSX_STAT_REJECTS]
.out:
    add rsp,HS_GOLDEN_FRAME
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_seal(rdi=ctx) -> status
; Ends golden registration: the golden region is made read-only for the GPU where
; the backend can do that, every cache is invalidated once, and epoch 1 (all
; goldens) is published. From here on the golden table never changes.
; ----------------------------------------------------------------------------
HS_FN hs_seal
    push rbx
    mov rbx,rdi
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_INIT
    jne .out

    HS_CTL_ENTER
    mov r11,[rbx+HSX_BACKEND]
    mov rax,[r11+HSB_PROTECT]
    test rax,rax
    jz .no_protect
    add rax,r11
    mov rdi,[rbx+HSX_BCTX]
    mov rsi,[rbx+HSX_GOLD_GPU]
    mov rdx,[rbx+HSX_GOLD_BYTES]
    mov ecx,HS_PROT_RX
    call rax
    test rax,rax
    mov rax,HS_E_BACKEND
    js .leave
.no_protect:
    HS_BCALL HSB_FLUSH_WRITES
    HS_BCALL HSB_DRAIN
    test rax,rax
    mov rax,HS_E_DRAIN
    js .leave
    HS_BCALL HSB_INVALIDATE
    HS_BCALL HSB_FLUSH_ICACHE
    test rax,rax
    mov rax,HS_E_ICACHE
    js .leave

    lea rsi,[rbx+HSX_TBL_GOLDEN]
    lea rdi,[rbx+HSX_TBL_A]
    mov ecx,HST_BYTES / 8
    rep movsq
    mov qword [rbx+HSX_TBL_A+HST_EPOCH],1
    mov dword [rbx+HSX_TBL_A+HST_FLAGS],0
    mov qword [rbx+HSX_EPOCH_SEQ],1
    lea rax,[rbx+HSX_TBL_B]
    mov [rbx+HSX_SPARE],rax
    mov dword [rbx+HSX_SPARE_DIFF],HS_SPARE_UNSYNCED    ; the spare was never a table
    mov dword [rbx+HSX_STATE],HS_ST_LIVE
    lea rax,[rbx+HSX_TBL_A]
    sfence
    mov [rbx+HSX_ACTIVE],rax    ; first publication
    xor eax,eax
.leave:
    HS_CTL_LEAVE
.out:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_stage(rdi=ctx, esi=slot, rdx=src, rcx=bytes, r8=receipt) -> image GPU address / status < 0
; Validates a candidate (see hs_validate) and writes it into a free staging cell.
; Nothing is published and nothing that is live is touched. The returned address
; identifies the image for hs_commit / hs_release.
; Frame: [rsp+0] receipt, [rsp+8] bundle bytes, [rsp+16] guard bytes, [rsp+24] TSC at entry,
;        [rsp+40] descriptor + header of the installed image, as read back (KB_CODE_OFF bytes).
; ----------------------------------------------------------------------------
%define HS_STAGE_FRAME (40 + KB_CODE_OFF)
%if (HS_STAGE_FRAME + 56) % 16 != 0 || (HS_GOLDEN_FRAME + 56) % 16 != 0
%error "hotswap_core.asm: hs_stage / hs_golden would call a backend operation with a misaligned stack"
%endif
HS_FN hs_stage
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,HS_STAGE_FRAME      ; backend operations are called with a 16-byte aligned stack
    mov rbx,rdi
    mov r12d,esi
    mov r13,rdx
    mov r14,rcx
    mov [rsp+0],r8
    HS_TSC rbp
    mov [rsp+24],rbp
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_LIVE
    jne .out
    mov rax,HS_E_SLOT
    cmp r12d,[rbx+HSX_NSLOTS]
    jae .out
    mov ecx,r12d
    shl rcx,HSR_SHIFT
    lea r15,[rbx+HSX_REG+rcx]   ; registry entry
    cmp qword [r15+HSR_GOLDEN_VA],0
    je .out                     ; only a slot with a golden can evolve

    mov rsi,r13
    mov rdx,r14
    mov ecx,r12d
    mov r8d,KB_F_CANDIDATE
    mov r9,[rsp+0]
    call hs_validate
    test rax,rax
    jnz .reject

    ; the sizes hs_validate checked; every later step uses these copies
    mov [rsp+8],rdx
    mov [rsp+16],rcx
    mov rax,rdx
    add rax,KB_PAGE-1
    and rax,-KB_PAGE
    add rax,rcx                 ; code rounded up to a page + guard
    cmp rax,[rbx+HSX_CELL_BYTES]
    mov rdx,HS_E_TOOBIG
    ja .reject_rdx

    ; next-fit over the cells: the address used longest ago is reused first
    mov ecx,[rbx+HSX_NCELLS]
    mov edx,[rbx+HSX_NEXT_CELL]
    mov r8d,ecx
.find:
    mov eax,edx
    shl rax,HSC_SHIFT
    cmp dword [rbx+HSX_CELLS+rax+HSC_STATE],HSC_FREE
    je .found
    inc edx
    cmp edx,ecx
    jb .no_wrap
    xor edx,edx
.no_wrap:
    dec r8d
    jnz .find
    mov rax,HS_E_NOSPACE
    jmp .reject
.found:
    mov r14d,edx                ; cell index
    mov rax,[rbx+HSX_CELL_BYTES]
    imul rax,r14
    mov rbp,[rbx+HSX_STAGE_CPU]
    add rbp,rax                 ; CPU mapping of the cell
    mov rdi,rbp
    mov rsi,r13
    mov rdx,[rsp+8]
    mov ecx,[rsp+16]
    mov r8,[rsp+0]
    lea r9,[rsp+40]
    call hs_install
    test rax,rax
    jnz .reject                 ; the cell stays free

    inc qword [rbx+HSX_STAT_STAGES]
    inc dword [r15+HSR_STAGES]
    mov eax,r14d
    shl rax,HSC_SHIFT
    lea r15,[rbx+HSX_CELLS+rax] ; cell record
    mov dword [r15+HSC_STATE],HSC_STAGED
    mov [r15+HSC_SLOT],r12d
    mov rax,[rbx+HSX_STAT_STAGES]
    mov [r15+HSC_SERIAL],rax
    mov rdx,[rbx+HSX_CELL_BYTES]
    imul rdx,r14
    add rdx,[rbx+HSX_STAGE_GPU] ; GPU address of the image
    lea rdi,[r15+HSC_ENTRY]
    lea rsi,[rsp+40]            ; descriptor + header of the installed image
    mov ecx,r14d
    call hs_fill_entry
    lea eax,[r14+1]
    xor edx,edx
    cmp eax,[rbx+HSX_NCELLS]
    cmovae eax,edx
    mov [rbx+HSX_NEXT_CELL],eax
    HS_TSC rcx
    sub rcx,[rsp+24]
    mov [rbx+HSX_LAST_STAGE_TSC],rcx
    mov rax,[r15+HSC_ENTRY+HSE_BUNDLE_VA]
    jmp .out
.reject_rdx:
    mov rax,rdx
.reject:
    inc dword [r15+HSR_REJECTS]
    inc qword [rbx+HSX_STAT_REJECTS]
.out:
    add rsp,HS_STAGE_FRAME
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_cell_of: rbx=ctx, rsi=image GPU address -> rax = cell record or 0, edx = cell index
; ----------------------------------------------------------------------------
hs_cell_of:
    mov rax,rsi
    sub rax,[rbx+HSX_STAGE_GPU]
    jb .none
    xor edx,edx
    div qword [rbx+HSX_CELL_BYTES]
    test rdx,rdx
    jnz .none                   ; not the start of a cell
    mov edx,[rbx+HSX_NCELLS]
    cmp rax,rdx
    jae .none
    mov edx,eax
    shl rax,HSC_SHIFT
    lea rax,[rbx+HSX_CELLS+rax]
    ret
.none:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; hs_commit(rdi=ctx, esi=slot, rdx=image) -> status
; The swap. `image` is an address returned by hs_stage for this slot (staged, or
; unpublished and not released: a pointer-only flip), or the slot's golden address.
; Admission is closed from before the drain until after the publication.
; ----------------------------------------------------------------------------
HS_FN hs_commit
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8                   ; [rsp] = cell index of the image
    mov rbx,rdi
    mov r12d,esi
    mov r13,rdx
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_LIVE
    jne .out
    mov rax,HS_E_SLOT
    cmp r12d,[rbx+HSX_NSLOTS]
    jae .out
    mov ecx,r12d
    shl rcx,HSR_SHIFT
    lea r15,[rbx+HSX_REG+rcx]   ; registry entry
    cmp qword [r15+HSR_GOLDEN_VA],0
    je .out

    ; already published: nothing to do (only this thread writes tables and HSX_ACTIVE)
    mov rax,[rbx+HSX_ACTIVE]
    mov ecx,r12d
    shl rcx,HSE_SHIFT
    cmp [rax+HST_ENTRIES+rcx+HSE_BUNDLE_VA],r13
    je .ok

    ; resolve the image to its prepared launch record
    cmp r13,[r15+HSR_GOLDEN_VA]
    jne .staged
    mov ecx,r12d
    shl rcx,HSE_SHIFT
    lea r14,[rbx+HSX_TBL_GOLDEN+HST_ENTRIES]
    add r14,rcx
    mov dword [rsp],HS_CELL_GOLDEN
    jmp .resolved
.staged:
    mov rsi,r13
    call hs_cell_of
    mov rcx,rax
    mov rax,HS_E_BADIMAGE
    test rcx,rcx
    jz .out
    cmp dword [rcx+HSC_STATE],HSC_STAGED
    je .state_ok
    cmp dword [rcx+HSC_STATE],HSC_RETIRED
    je .state_ok
    cmp dword [rcx+HSC_STATE],HSC_DRAINING
    jne .out                    ; free, or published in another slot's name
.state_ok:
    cmp [rcx+HSC_SLOT],r12d
    jne .out
    lea r14,[rcx+HSC_ENTRY]
    mov [rsp],edx
.resolved:
    HS_TSC rbp

    ; 0. no dispatch is between its load of HSX_ACTIVE and the ring, and none starts
    HS_CTL_ENTER
    ; 1. host writes to code memory are with the GPU: hs_stage and hs_golden flushed what they
    ;    wrote, before they read it back, and nothing else writes code memory
    ; 2. prove idle  3. drop host caches  4. system-scope cache invalidate, in effect for the next dispatch
    HS_BCALL HSB_DRAIN
    test rax,rax
    mov rax,HS_E_DRAIN
    js .leave
    HS_BCALL HSB_INVALIDATE
    HS_BCALL HSB_FLUSH_ICACHE
    test rax,rax
    mov rax,HS_E_ICACHE
    js .leave
    call hs_promote_draining    ; the queue was proved idle: earlier rollbacks are settled too

    ; 5. next epoch: the published table with this slot's record replaced. The spare is the
    ;    table that was published before this one, so it lacks one record (HSX_SPARE_DIFF: the
    ;    slot the last hs_commit changed); only behind hs_seal and hs_rollback_all, or the
    ;    hs_commit that follows one, is it copied as a whole. Its header is written either way.
    mov rdi,[rbx+HSX_SPARE]
    mov rsi,[rbx+HSX_ACTIVE]
    mov eax,[rbx+HSX_SPARE_DIFF]
    cmp eax,HS_SPARE_UNSYNCED
    jne .one_record
    mov ecx,HST_BYTES / 8
    rep movsq
    jmp .synced
.one_record:
    shl rax,HSE_SHIFT
    lea rsi,[rsi+HST_ENTRIES+rax]
    lea rdi,[rdi+HST_ENTRIES+rax]
    mov ecx,HSE_BYTES / 8
    rep movsq
.synced:
    mov rdi,[rbx+HSX_SPARE]
    mov rax,[rbx+HSX_EPOCH_SEQ]
    inc rax
    mov [rdi+HST_EPOCH],rax
    mov dword [rdi+HST_FLAGS],0
    mov qword [rdi+HST_BAKED],0
    mov ecx,r12d
    shl rcx,HSE_SHIFT
    lea rdi,[rdi+HST_ENTRIES+rcx]
    mov rsi,r14
    mov ecx,HSE_BYTES / 8
    rep movsq
    mov [rbx+HSX_SPARE_DIFF],r12d       ; from here on the spare differs from the published table in this slot

    ; 6. baked streams are derived from an epoch: re-record them, never patch them
    mov r11,[rbx+HSX_BACKEND]
    mov rax,[r11+HSB_REBIND]
    test rax,rax
    jz .publish
    add rax,r11
    mov rdi,[rbx+HSX_BCTX]
    mov rsi,[rbx+HSX_ACTIVE]
    mov rdx,[rbx+HSX_SPARE]
    call rax
    test rax,rax
    jns .publish
    ; the backend had the new table in its hands and failed: nothing of that table is relied
    ; on again, the next commit copies the published one as a whole
    mov dword [rbx+HSX_SPARE_DIFF],HS_SPARE_UNSYNCED
    mov rax,HS_E_REBIND
    jmp .leave

.publish:
    ; 7. the swap: one atomic 64-bit store
    mov rax,[rbx+HSX_SPARE]
    sfence
    xchg [rbx+HSX_ACTIVE],rax           ; rax = the table that was published until now
    inc qword [rbx+HSX_EPOCH_SEQ]
    ; the next commit builds in the buffer that is not published. When that is the table that
    ; was published until now, it differs from the new one in this slot (HSX_SPARE_DIFF, set
    ; above). When the golden table was published (hs_rollback_all), it is an older epoch.
    lea rcx,[rbx+HSX_TBL_A]
    lea rdx,[rbx+HSX_TBL_B]
    cmp [rbx+HSX_ACTIVE],rcx
    cmove rcx,rdx
    mov [rbx+HSX_SPARE],rcx
    cmp rcx,rax
    je .spare_known
    mov dword [rbx+HSX_SPARE_DIFF],HS_SPARE_UNSYNCED
.spare_known:

    ; control-plane bookkeeping. The outgoing image was drained with admission closed and no
    ; dispatch can load its epoch again: it is retired, and releasable.
    mov eax,[r15+HSR_ACTIVE_CELL]
    cmp eax,HS_CELL_GOLDEN
    je .old_golden
    shl rax,HSC_SHIFT
    mov dword [rbx+HSX_CELLS+rax+HSC_STATE],HSC_RETIRED
    dec dword [rbx+HSX_EVOLVED]
.old_golden:
    mov eax,[rsp]
    mov [r15+HSR_ACTIVE_CELL],eax
    cmp eax,HS_CELL_GOLDEN
    je .is_rollback
    inc dword [rbx+HSX_EVOLVED]
    shl rax,HSC_SHIFT
    mov dword [rbx+HSX_CELLS+rax+HSC_STATE],HSC_ACTIVE
    inc dword [r15+HSR_COMMITS]
    inc qword [rbx+HSX_STAT_COMMITS]
    jmp .timed
.is_rollback:
    inc dword [r15+HSR_ROLLBACKS]
    inc qword [rbx+HSX_STAT_ROLLBACKS]
.timed:
    HS_TSC rcx
    sub rcx,rbp
    mov [rbx+HSX_LAST_SWAP_TSC],rcx
    xor eax,eax
.leave:
    HS_CTL_LEAVE
    jmp .out
.ok:
    xor eax,eax
.out:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_rollback(rdi=ctx, esi=slot) -> status
; Publishes the golden image of one slot again (same sequence as hs_commit; no
; copy and no validation: the golden never left its region).
; ----------------------------------------------------------------------------
HS_FN hs_rollback
    mov rax,HS_E_STATE
    cmp dword [rdi+HSX_STATE],HS_ST_LIVE
    jne .out
    mov rax,HS_E_SLOT
    cmp esi,[rdi+HSX_NSLOTS]
    jae .out
    mov ecx,esi
    shl rcx,HSR_SHIFT
    mov rdx,[rdi+HSX_REG+rcx+HSR_GOLDEN_VA]
    test rdx,rdx
    jz .out
    jmp hs_commit
.out:
    ret

; ----------------------------------------------------------------------------
; hs_rollback_all(rdi=ctx) -> status
; Instant rollback of every slot: with admission closed, the immutable golden table
; is published with one store, before anything else. The images it unpublishes become
; DRAINING; the queue is then drained and the cache invalidate put into effect, and
; only when both succeeded are they RETIRED (HS_E_DRAIN / HS_E_ICACHE otherwise: the
; golden table is published, the images stay DRAINING). A backend with baked streams
; re-records them before admission reopens (HS_E_REBIND when it cannot). Why the store
; is safe at any time and what bounds its wait: see docs/HOTSWAP.md, "Dispatch
; admission and reclamation".
; ----------------------------------------------------------------------------
HS_FN hs_rollback_all
    push rbx
    push rbp
    push r12
    mov rbx,rdi
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_LIVE
    jne .out
    HS_CTL_ENTER
    HS_TSC rbp
    lea rax,[rbx+HSX_TBL_GOLDEN]
    sfence
    xchg [rbx+HSX_ACTIVE],rax   ; the rollback
    mov r12,rax                 ; the table that was published
    inc qword [rbx+HSX_EPOCH_SEQ]
    HS_TSC rcx
    sub rcx,rbp
    mov [rbx+HSX_LAST_SWAP_TSC],rcx
    ; neither epoch buffer is a copy of the golden table: the next commit copies it whole
    mov dword [rbx+HSX_SPARE_DIFF],HS_SPARE_UNSYNCED

    ; every evolved image is unpublished. Packets queued before the store may still run it.
    ; (HSX_EVOLVED slots have one: the walk over the registry ends with the last of them.)
    mov r8d,[rbx+HSX_EVOLVED]
    test r8d,r8d
    jz .unpublished
    mov ecx,[rbx+HSX_NSLOTS]
    lea rdx,[rbx+HSX_REG]
.slot:
    mov eax,[rdx+HSR_ACTIVE_CELL]
    cmp eax,HS_CELL_GOLDEN
    je .next
    cmp qword [rdx+HSR_GOLDEN_VA],0
    je .next
    shl rax,HSC_SHIFT
    mov dword [rbx+HSX_CELLS+rax+HSC_STATE],HSC_DRAINING
    inc dword [rbx+HSX_DRAINING]
    mov dword [rdx+HSR_ACTIVE_CELL],HS_CELL_GOLDEN
    inc dword [rdx+HSR_ROLLBACKS]
    dec r8d
    jz .unpublished
.next:
    add rdx,HSR_BYTES
    dec ecx
    jnz .slot
.unpublished:
    mov dword [rbx+HSX_EVOLVED],0
    inc qword [rbx+HSX_STAT_ROLLBACKS]

    HS_BCALL HSB_INVALIDATE
    ; baked streams are derived from an epoch: re-recorded for the golden table, never patched
    xor ebp,ebp                 ; status of the rebind
    lea rdx,[rbx+HSX_TBL_GOLDEN]
    cmp r12,rdx
    je .rebound                 ; the golden table was published already
    mov r11,[rbx+HSX_BACKEND]
    mov rax,[r11+HSB_REBIND]
    test rax,rax
    jz .rebound
    add rax,r11
    mov rdi,[rbx+HSX_BCTX]
    mov rsi,r12
    call rax
    test rax,rax
    jns .rebound
    mov rbp,HS_E_REBIND
.rebound:
    HS_BCALL HSB_DRAIN
    test rax,rax
    mov rax,HS_E_DRAIN
    js .leave
    HS_BCALL HSB_FLUSH_ICACHE
    test rax,rax
    mov rax,HS_E_ICACHE
    js .leave
    call hs_promote_draining
    mov rax,rbp
.leave:
    HS_CTL_LEAVE
.out:
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_quiesce(rdi=ctx) -> status
; Proves the queue idle with admission closed (drain + cache invalidate) and, when
; that succeeded, retires the images an earlier hs_rollback_all left DRAINING.
; Publishes nothing. HS_E_DRAIN / HS_E_ICACHE: nothing changed.
; ----------------------------------------------------------------------------
HS_FN hs_quiesce
    push rbx
    mov rbx,rdi
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_LIVE
    jne .out
    HS_CTL_ENTER
    HS_BCALL HSB_DRAIN          ; (no code memory was written since the last flush: see hs_commit)
    test rax,rax
    mov rax,HS_E_DRAIN
    js .leave
    HS_BCALL HSB_INVALIDATE
    HS_BCALL HSB_FLUSH_ICACHE
    test rax,rax
    mov rax,HS_E_ICACHE
    js .leave
    call hs_promote_draining
    xor eax,eax
.leave:
    HS_CTL_LEAVE
.out:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_release(rdi=ctx, rsi=image) -> status
; Gives the cell of a staged or retired image back to the allocator. A published
; image is HS_E_BUSY; one that hs_rollback_all unpublished and that has not been
; proved idle since is HS_E_PENDING (hs_quiesce).
; ----------------------------------------------------------------------------
HS_FN hs_release
    push rbx
    mov rbx,rdi
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_LIVE
    jne .out
    call hs_cell_of
    mov rcx,rax
    mov rax,HS_E_BADIMAGE
    test rcx,rcx
    jz .out
    mov edx,[rcx+HSC_STATE]
    cmp edx,HSC_FREE
    je .out
    mov rax,HS_E_BUSY
    cmp edx,HSC_ACTIVE
    je .out
    mov rax,HS_E_PENDING
    cmp edx,HSC_DRAINING
    je .out
    mov dword [rcx+HSC_STATE],HSC_FREE
    mov qword [rcx+HSC_ENTRY+HSE_BUNDLE_VA],0
    xor eax,eax
.out:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_entry(rdi=ctx, esi=slot) -> rax = launch record in the published epoch, or 0
; Control thread only: the record is valid until its next commit or rollback.
; ----------------------------------------------------------------------------
HS_FN hs_entry
    mov rax,[rdi+HSX_ACTIVE]
    test rax,rax
    jz .none
    cmp esi,[rax+HST_NSLOTS]
    jae .none
    mov ecx,esi
    shl rcx,HSE_SHIFT
    lea rax,[rax+HST_ENTRIES+rcx]
    cmp qword [rax+HSE_BUNDLE_VA],0
    jne .done
.none:
    xor eax,eax
.done:
    ret

; ----------------------------------------------------------------------------
; hs_enqueue(rdi=ctx, esi=slot, rdx=kernarg, ecx=n, r8d=barrier, r9d=lds_bytes) -> status
; Dispatches the image published for `slot`. n is the contract dimension; the
; launch shape comes from the image:
;   threads = ceil(n * grid_mul / 2^grid_shr), grid_x = threads rounded up to a workgroup
; barrier   = HS_BAR_* (HS_BAR_DEFAULT: the class recorded in the image).
; lds_bytes = HS_LDS_STATIC (0): the image's static LDS; otherwise the LDS of this
;             launch, static <= lds_bytes <= the image's dynamic maximum (HS_E_LDS).
; The whole body runs inside the admission gate: HSX_ACTIVE is loaded once, and the
; packets that name the image are in the ring before a swap can begin.
; HS_E_NOROOM: the backend's enqueue had no room in its ring; nothing was queued.
; ----------------------------------------------------------------------------
HS_FN hs_enqueue
    push rbx
    mov rbx,rdi
    HS_DISPATCH_ENTER
    mov rax,[rbx+HSX_ACTIVE]
    HS_TEST_POINT HS_TP_ENQUEUE_LOADED
    test rax,rax
    jz .e_state
    cmp esi,[rax+HST_NSLOTS]
    jae .e_slot
    mov esi,esi
    shl rsi,HSE_SHIFT
    lea rsi,[rax+HST_ENTRIES+rsi]       ; launch record
    cmp qword [rsi+HSE_BUNDLE_VA],0
    je .e_empty
    ; LDS of this launch
    mov r11d,[rsi+HSE_LDS_BYTES]
    test r9d,r9d
    jz .have_lds                        ; HS_LDS_STATIC
    cmp r9d,r11d
    jb .e_lds                           ; less than the image needs
    mov eax,[rsi+HSE_LDS_DYN_MAX]
    cmp eax,r11d
    cmovb eax,r11d                      ; an image without dynamic LDS takes its static size only
    cmp r9d,eax
    ja .e_lds
    mov r11d,r9d
.have_lds:
    mov r9d,r8d
    cmp r9d,HS_BAR_DEFAULT
    jne .have_barrier
    movzx r9d,byte [rsi+HSE_BARRIER]
.have_barrier:
    mov r8,rdx                          ; kernarg
    mov r10d,ecx                        ; n
    mov eax,[rsi+HSE_GRID_MUL]
    imul rax,r10
    mov ecx,[rsi+HSE_GRID_SHR]
    mov edx,1
    shl rdx,cl
    dec rdx
    add rax,rdx
    shr rax,cl                          ; threads
    mov r10d,[rsi+HSE_WG_SIZE]
    lea rax,[rax+r10-1]
    xor edx,edx
    div r10
    imul rax,r10                        ; grid_x
    mov rcx,rax
    shr rax,32
    jnz .e_launch
    test ecx,ecx
    jz .e_launch
    mov rdx,r8
    mov r8d,r11d
    mov r11,[rbx+HSX_BACKEND]
    mov rax,[r11+HSB_ENQUEUE]
    add rax,r11
    mov rdi,[rbx+HSX_BCTX]
    call rax
    test rax,rax
    mov rax,HS_E_NOROOM
    js .leave
    xor eax,eax
.leave:
    HS_DISPATCH_LEAVE
    pop rbx
    ret
.e_state:
    mov rax,HS_E_STATE
    jmp .leave
.e_slot:
    mov rax,HS_E_SLOT
    jmp .leave
.e_empty:
    mov rax,HS_E_EMPTY
    jmp .leave
.e_lds:
    mov rax,HS_E_LDS
    jmp .leave
.e_launch:
    mov rax,HS_E_LAUNCH
    jmp .leave

; ----------------------------------------------------------------------------
; hs_sync(rdi=ctx) -> status: kick and wait for everything queued (HS_E_DRAIN: it
; did not complete; HS_E_STATE: hs_init has not set this context up). A backend
; operation, so inside the admission gate.
; ----------------------------------------------------------------------------
HS_FN hs_sync
    push rbx
    mov rbx,rdi
    HS_DISPATCH_ENTER
    mov rax,HS_E_STATE
    cmp dword [rbx+HSX_STATE],HS_ST_NONE
    je .leave
    HS_BCALL HSB_SYNC
    test rax,rax
    mov rax,HS_E_DRAIN
    js .leave
    xor eax,eax
.leave:
    HS_DISPATCH_LEAVE
    pop rbx
    ret

; Read-only data, kept next to the code so that the core needs no relocation.
align 16, db 0
hs_sha_bswap:                           ; pshufb mask: the four big-endian words of a block quarter
    db 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12
hs_k256:
    dd 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    dd 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    dd 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    dd 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    dd 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    dd 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    dd 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    dd 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2

%ifndef HS_FLAT
global kb_targets
%endif
    KB_TARGET_TABLE
