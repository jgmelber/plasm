; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/tests/test_prompt_lookup.asm - Standalone Linux x86-64 Unit Test
; for drivers/amd_gfx12/prompt_lookup.inc (pl_draft_tokens)
;
; Build & run on Linux x86-64 (zero libc):
;   nasm -f elf64 -Wall -Werror -I baremetal baremetal/tests/test_prompt_lookup.asm -o test_pl.o
;   ld test_pl.o -o test_pl
;   ./test_pl
;
; Verifies:
;   1. 4-gram exact match (B=8, n_draft=7)
;   2. Most-recent 4-gram preference over older 4-gram and more-recent 3-gram
;   3. 3-gram fallback (B=16, n_draft=15)
;   4. Boundary 3-gram at m=2 (exact minimum hist_len = n_draft + 3)
;   5. Miss fallback on 2048 unique tokens (returns 0)
;   6. Edge cases (short history, n_draft=0, NULL pointers)
;   7. Latency benchmark (RDTSC + CLOCK_MONOTONIC) asserting under 2000 nanoseconds
; ============================================================================

bits 64
default rel

%define SYS_WRITE           1
%define SYS_EXIT            60
%define SYS_CLOCK_GETTIME   228
%define CLOCK_MONOTONIC     1
%define BENCH_ITERS         10000

section .text
global _start

%include "drivers/amd_gfx12/prompt_lookup.inc"

; ----------------------------------------------------------------------------
; Helper: write_zstr(rdi = zstr)
; ----------------------------------------------------------------------------
write_zstr:
    push rdi
    push rsi
    push rdx
    push rcx
    push r11
    mov rsi,rdi
    xor edx,edx
.len_lp:
    cmp byte [rsi+rdx],0
    je .do_wr
    inc rdx
    jmp .len_lp
.do_wr:
    mov eax,SYS_WRITE
    mov edi,1
    syscall
    pop r11
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    ret

; ----------------------------------------------------------------------------
; Helper: write_u64(rdi = val)
; ----------------------------------------------------------------------------
write_u64:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,32
    mov rax,rdi
    lea rsi,[rsp+31]
    mov byte [rsi],0
    xor ecx,ecx
    test rax,rax
    jnz .div_lp
    dec rsi
    mov byte [rsi],'0'
    inc ecx
    jmp .wr
.div_lp:
    test rax,rax
    jz .wr
    xor edx,edx
    mov rbx,10
    div rbx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    inc ecx
    jmp .div_lp
.wr:
    mov eax,SYS_WRITE
    mov edi,1
    mov rdx,rcx
    syscall
    add rsp,32
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Helper: get_ns() -> rax = CLOCK_MONOTONIC nanoseconds
; ----------------------------------------------------------------------------
get_ns:
    push rdi
    push rsi
    push rcx
    push r11
    sub rsp,16
    mov eax,SYS_CLOCK_GETTIME
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    syscall
    mov rax,[rsp+0]                 ; tv_sec
    imul rax,rax,1000000000
    add rax,[rsp+8]                 ; tv_nsec
    add rsp,16
    pop r11
    pop rcx
    pop rsi
    pop rdi
    ret

; ----------------------------------------------------------------------------
; Helper: fail(rdi = msg)
; ----------------------------------------------------------------------------
fail_test:
    call write_zstr
    mov eax,SYS_EXIT
    mov edi,1
    syscall

; ----------------------------------------------------------------------------
; Helper: check_array(rdi = actual, rsi = expected, ecx = count) -> eax (0=ok)
; ----------------------------------------------------------------------------
check_array:
    xor edx,edx
.lp:
    cmp edx,ecx
    jae .ok
    mov eax,[rdi+rdx*4]
    cmp eax,[rsi+rdx*4]
    jne .bad
    inc edx
    jmp .lp
.ok:
    xor eax,eax
    ret
.bad:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; Entry Point
; ----------------------------------------------------------------------------
_start:
    lea rdi,[msg_banner]
    call write_zstr

    ; ========================================================================
    ; Test 1: 4-gram exact hit (B=8, n_draft=7)
    ; ========================================================================
    lea rdi,[t1_hist]
    mov esi,T1_LEN
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .t1_fail
    lea rdi,[out_buf]
    lea rsi,[t1_exp]
    mov ecx,7
    call check_array
    test eax,eax
    jnz .t1_fail
    lea rdi,[msg_t1_ok]
    call write_zstr
    jmp .t2
.t1_fail:
    lea rdi,[msg_t1_fail]
    jmp fail_test

    ; ========================================================================
    ; Test 2: Prefer most-recent 4-gram over older 4-gram & more-recent 3-gram
    ; ========================================================================
.t2:
    lea rdi,[t2_hist]
    mov esi,T2_LEN
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .t2_fail
    lea rdi,[out_buf]
    lea rsi,[t2_exp]
    mov ecx,7
    call check_array
    test eax,eax
    jnz .t2_fail
    lea rdi,[msg_t2_ok]
    call write_zstr
    jmp .t3
.t2_fail:
    lea rdi,[msg_t2_fail]
    jmp fail_test

    ; ========================================================================
    ; Test 3: 3-gram fallback (B=16, n_draft=15)
    ; ========================================================================
.t3:
    lea rdi,[t3_hist]
    mov esi,T3_LEN
    lea rdx,[out_buf]
    mov ecx,15
    call pl_draft_tokens
    cmp eax,15
    jne .t3_fail
    lea rdi,[out_buf]
    lea rsi,[t3_exp]
    mov ecx,15
    call check_array
    test eax,eax
    jnz .t3_fail
    lea rdi,[msg_t3_ok]
    call write_zstr
    jmp .t4
.t3_fail:
    lea rdi,[msg_t3_fail]
    jmp fail_test

    ; ========================================================================
    ; Test 4: Boundary 3-gram at m=2 (exact minimum hist_len = n_draft + 3 = 10)
    ; ========================================================================
.t4:
    lea rdi,[t4_hist]
    mov esi,T4_LEN
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .t4_fail
    lea rdi,[out_buf]
    lea rsi,[t4_exp]
    mov ecx,7
    call check_array
    test eax,eax
    jnz .t4_fail
    lea rdi,[msg_t4_ok]
    call write_zstr
    jmp .t5
.t4_fail:
    lea rdi,[msg_t4_fail]
    jmp fail_test

    ; ========================================================================
    ; Test 5: Miss fallback on 2048 unique tokens
    ; ========================================================================
.t5:
    lea rdi,[bench_hist]
    xor ecx,ecx
.fill_uniq:
    mov [rdi+rcx*4],ecx
    inc ecx
    cmp ecx,2048
    jb .fill_uniq

    lea rdi,[bench_hist]
    mov esi,2048
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    test eax,eax
    jnz .t5_fail
    lea rdi,[msg_t5_ok]
    call write_zstr
    jmp .t6
.t5_fail:
    lea rdi,[msg_t5_fail]
    jmp fail_test

    ; ========================================================================
    ; Test 6: Edge cases (short hist, n_draft=0, NULL pointers)
    ; ========================================================================
.t6:
    lea rdi,[t1_hist]
    mov esi,5
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    test eax,eax
    jnz .t6_fail

    lea rdi,[t1_hist]
    mov esi,T1_LEN
    lea rdx,[out_buf]
    xor ecx,ecx
    call pl_draft_tokens
    test eax,eax
    jnz .t6_fail

    xor edi,edi
    mov esi,T1_LEN
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    test eax,eax
    jnz .t6_fail

    lea rdi,[msg_t6_ok]
    call write_zstr

    ; ========================================================================
    ; Test 7: Latency benchmark on 2048-token edit history (worst-case hit at idx 16)
    ; ========================================================================
    ; Place matching 4-gram at indices 16..19 with continuation 20..26,
    ; matching suffix at indices 2044..2047 (forces ~2020-token backward scan)
    lea rbx,[bench_hist]
    mov dword [rbx+16*4],90001
    mov dword [rbx+17*4],90002
    mov dword [rbx+18*4],90003
    mov dword [rbx+19*4],90004
    mov dword [rbx+2044*4],90001
    mov dword [rbx+2045*4],90002
    mov dword [rbx+2046*4],90003
    mov dword [rbx+2047*4],90004

    ; Warmup
    lea rdi,[bench_hist]
    mov esi,2048
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .t7_fail

    ; Measure BENCH_ITERS calls with CLOCK_MONOTONIC + RDTSC
    call get_ns
    mov r12,rax
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r13,rax

    mov r14d,BENCH_ITERS
.bench_lp:
    lea rdi,[bench_hist]
    mov esi,2048
    lea rdx,[out_buf]
    mov ecx,7
    call pl_draft_tokens
    dec r14d
    jnz .bench_lp

    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r13
    mov r15,rax                     ; total cycles

    call get_ns
    sub rax,r12                     ; total ns
    xor edx,edx
    mov rcx,BENCH_ITERS
    div rcx
    mov r12,rax                     ; avg ns/call

    mov rax,r15
    xor edx,edx
    mov rcx,BENCH_ITERS
    div rcx
    mov r13,rax                     ; avg cycles/call

    lea rdi,[msg_bench0]
    call write_zstr
    mov rdi,r12
    call write_u64
    lea rdi,[msg_bench1]
    call write_zstr
    mov rdi,r13
    call write_u64
    lea rdi,[msg_bench2]
    call write_zstr

    ; Assert under 2000 nanoseconds
    cmp r12,2000
    jae .t7_slow

    lea rdi,[msg_all_pass]
    call write_zstr
    mov eax,SYS_EXIT
    xor edi,edi
    syscall

.t6_fail:
    lea rdi,[msg_t6_fail]
    jmp fail_test
.t7_fail:
    lea rdi,[msg_t7_fail]
    jmp fail_test
.t7_slow:
    lea rdi,[msg_t7_slow]
    jmp fail_test

; ============================================================================
; Test Vectors (Read-Only Data)
; ============================================================================
section .rodata

align 4
; Test 1: 4-gram [101,102,103,104] -> [201..207]
t1_hist:
    dd 1, 2, 3, 101, 102, 103, 104, 201, 202, 203, 204, 205, 206, 207
    dd 50, 51, 52, 53, 54, 101, 102, 103, 104
T1_LEN equ ($ - t1_hist) / 4
t1_exp:
    dd 201, 202, 203, 204, 205, 206, 207

; Test 2: older 4-gram [10,20,30,40]->[111..117], newer 4-gram [10,20,30,40]->[211..217],
;         newest 3-gram [99,20,30,40]->[311..317], suffix [10,20,30,40]
t2_hist:
    dd 10, 20, 30, 40, 111, 112, 113, 114, 115, 116, 117
    dd 7, 8, 10, 20, 30, 40, 211, 212, 213, 214, 215, 216, 217
    dd 9, 99, 20, 30, 40, 311, 312, 313, 314, 315, 316, 317
    dd 10, 20, 30, 40
T2_LEN equ ($ - t2_hist) / 4
t2_exp:
    dd 211, 212, 213, 214, 215, 216, 217

; Test 3: 3-gram fallback [502,503,504] -> [601..615] (B=16, n_draft=15)
t3_hist:
    dd 999, 502, 503, 504
    dd 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615
    dd 77, 78, 79, 501, 502, 503, 504
T3_LEN equ ($ - t3_hist) / 4
t3_exp:
    dd 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615

; Test 4: Boundary 3-gram at m=2 (hist_len = 10, n_draft = 7)
t4_hist:
    dd 1, 2, 3, 40, 50, 60, 70, 1, 2, 3
T4_LEN equ ($ - t4_hist) / 4
t4_exp:
    dd 40, 50, 60, 70, 1, 2, 3

msg_banner:   db '=== test_prompt_lookup (Pure-NASM 0ms N-Gram Drafter) ===',10,0
msg_t1_ok:    db '[PASS] Test 1: 4-gram exact match (B=8, n_draft=7)',10,0
msg_t1_fail:  db '[FAIL] Test 1: 4-gram exact match',10,0
msg_t2_ok:    db '[PASS] Test 2: most-recent 4-gram beats older 4-gram & newer 3-gram',10,0
msg_t2_fail:  db '[FAIL] Test 2: 4-gram priority',10,0
msg_t3_ok:    db '[PASS] Test 3: 3-gram fallback (B=16, n_draft=15)',10,0
msg_t3_fail:  db '[FAIL] Test 3: 3-gram fallback',10,0
msg_t4_ok:    db '[PASS] Test 4: boundary 3-gram at m=2 (min hist_len=10)',10,0
msg_t4_fail:  db '[FAIL] Test 4: boundary 3-gram at m=2',10,0
msg_t5_ok:    db '[PASS] Test 5: miss fallback on 2048 unique tokens -> 0',10,0
msg_t5_fail:  db '[FAIL] Test 5: miss fallback',10,0
msg_t6_ok:    db '[PASS] Test 6: edge cases (short hist, n_draft=0, NULL) -> 0',10,0
msg_t6_fail:  db '[FAIL] Test 6: edge cases',10,0
msg_bench0:   db '[BENCH] 2048-tok scan (10000 iters): ',0
msg_bench1:   db ' ns/call (',0
msg_bench2:   db ' cycles/call)',10,0
msg_t7_fail:  db '[FAIL] Test 7: benchmark match failed',10,0
msg_t7_slow:  db '[FAIL] Test 7: latency >= 2000 ns (2 us)',10,0
msg_all_pass: db 'ALL TESTS PASSED (< 2 us verified)!',10,0

section .bss
align 64
out_buf:      resd 32
bench_hist:   resd 4096
