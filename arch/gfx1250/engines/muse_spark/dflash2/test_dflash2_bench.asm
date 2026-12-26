; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/dflash2/test_dflash2_bench.asm
; Zero-Libc Static ELF64 Standalone Benchmark for DFlash2 (B=8, BF16) Drafter
;
; CLI Usage:
; ./test_dflash2_bench <dflash2_dir> [n_gpus=8] [iters=20] [muse_kern_dir=../build] [df_kern_dir=build] [--dry-run]
;
; Measures end-to-end 5-layer B=8 parallel block draft latency via
; SYS_clock_gettime(CLOCK_MONOTONIC) and prints exact ms/draft + 8 draft IDs.
; Strictly `alignb`-only in `section .bss` and zero 3-operand memory `imul`.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dflash2_consts.inc"

extern kfd_mgpu_init
extern kfd_mgpu_fini
extern df_init
extern df_draft_b8
extern g_df_dry_run
extern g_df_ws

%define SYS_clock_gettime       228
%define CLOCK_MONOTONIC         1
%define DF_DEFAULT_GPUS         8
%define DF_DEFAULT_ITERS        20
%define DF_WARMUP_ITERS         3

section .rodata
s_banner:       db 'DFLASH2-BENCH: B=8 5-layer BF16 drafter (gfx1250 zero-libc)',10,0
s_usage:        db 'Usage: test_dflash2_bench <dflash2_dir> [n_gpus=8] [iters=20] [muse_kern_dir=../build] [df_kern_dir=build] [--dry-run]',10,0
s_flag_dry:     db '--dry-run',0
s_flag_parity:  db '--parity',0
s_par_hdr:      db 'DFLASH2-PARITY: final_norm hex [slot 0, 1, 7] (first 4 f32 each):',10,0
s_par_slot:     db '  slot ',0
s_par_col:      db ': ',0
s_space:        db ' ',0
align 2
c_par_bf16:     dw 0x3E00, 0x3E80, 0x3EC0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80
s_def_mkern:    db '../build',0
s_def_dfkern:   db 'build',0

s_kfd_ok:       db 'DFLASH2-BENCH: kfd_mgpu_init OK, n_gpus=',0
s_kfd_err:      db 'DFLASH2-BENCH FATAL: kfd_mgpu_init failed err=0x',0
s_init_ok:      db 'DFLASH2-BENCH: df_init OK (weights + kernels + workspaces ready)',10,0
s_init_err:     db 'DFLASH2-BENCH FATAL: df_init failed err=0x',0
s_wait_hold:    db 'DFLASH2-BENCH FATAL: GPU wait failed during init; holding process idle without teardown.',10,0
s_dry_done:     db 'DFLASH2-BENCH: --dry-run complete. ',0
s_warm_start:   db 'DFLASH2-BENCH: running warmup & timed B=8 drafts, iters=',0
s_draft_err:    db 'DFLASH2-BENCH FATAL: df_draft_b8 failed err=0x',0
s_res_pfx:      db 'DFLASH2-BENCH: latency=',0
s_res_ms:       db ' ms/draft (B=8, ',0
s_res_tps:      db ' draft_tok/s)',10,0
s_ids_pfx:      db 'DFLASH2-BENCH: draft_ids[0..7] = [',0
s_comma:        db ', ',0
s_ids_sfx:      db ']',10,0
s_dot:          db '.',0
s_zero:         db '0',0
s_nl:           db 10,0
s_hex:          db '0123456789abcdef'

section .bss
global g_early_kick_head
alignb 16
g_early_kick_head: resd 1
alignb 16
g_b_model_dir:  resq 1
g_b_mkern_dir:  resq 1
g_b_dfkern_dir: resq 1
g_b_n_gpus:     resd 1
g_b_iters:      resd 1
g_b_parity:     resd 1

alignb 16
g_ts_start:     resq 2          ; struct timespec { tv_sec, tv_nsec }
g_ts_end:       resq 2
g_draft_ids:    resd DF_BLOCK_SIZE
alignb 16
g_num_buf:      resb 32

section .text
global _start

; ============================================================================
; Minimal zero-libc print & parse helpers
; ============================================================================

; b_print_str(rdi = cstr)
b_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi + rdx],0
    je .wr
    inc rdx
    jmp .len
.wr:
    pop rsi
    mov edi,1
    mov eax,SYS_write
    syscall
    ret

; b_print_stderr(rdi = cstr)
b_print_stderr:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi + rdx],0
    je .wr
    inc rdx
    jmp .len
.wr:
    pop rsi
    mov edi,2
    mov eax,SYS_write
    syscall
    ret

; b_print_dec(rdi = u64)
b_print_dec:
    lea rsi,[g_num_buf + 31]
    mov byte [rsi],0
    mov rax,rdi
    mov r8d,10
    test rax,rax
    jnz .lp
    dec rsi
    mov byte [rsi],'0'
    jmp .wr
.lp:
    xor edx,edx
    div r8
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
.wr:
    mov rdi,rsi
    call b_print_str
    ret

; b_print_dec3(edi = 0..999, zero-padded to 3 digits)
b_print_dec3:
    push rbx
    mov ebx,edi
    cmp ebx,100
    jae .p10
    lea rdi,[s_zero]
    call b_print_str
.p10:
    cmp ebx,10
    jae .p1
    lea rdi,[s_zero]
    call b_print_str
.p1:
    mov edi,ebx
    call b_print_dec
    pop rbx
    ret

; b_print_hex64(rdi = u64)
b_print_hex64:
    lea rsi,[g_num_buf + 16]
    mov byte [rsi],0
    lea r8,[s_hex]
    mov ecx,16
.lp:
    mov rax,rdi
    and eax,0xF
    mov al,[r8 + rax]
    dec rsi
    mov [rsi],al
    shr rdi,4
    dec ecx
    jnz .lp
    mov rdi,rsi
    call b_print_str
    ret

; b_streq(rdi = a, rsi = b) -> eax (1 eq, 0 ne)
b_streq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .no
    test al,al
    jz .yes
    inc rdi
    inc rsi
    jmp .lp
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; b_parse_u32(rdi = cstr) -> eax
b_parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; b_print_ids -> prints g_draft_ids[0..7]
b_print_ids:
    push rbx
    lea rdi,[s_ids_pfx]
    call b_print_str
    xor ebx,ebx
.lp:
    cmp ebx,DF_BLOCK_SIZE
    jge .end
    test ebx,ebx
    jz .val
    lea rdi,[s_comma]
    call b_print_str
.val:
    lea r8,[g_draft_ids]
    mov edi,[r8 + rbx*4]
    call b_print_dec
    inc ebx
    jmp .lp
.end:
    lea rdi,[s_ids_sfx]
    call b_print_str
    pop rbx
    ret

; ============================================================================
; _start - Static ELF64 Entry Point
; ============================================================================
_start:
    mov rbx,[rsp]               ; argc
    lea r12,[rsp + 8]           ; argv

    lea rdi,[s_banner]
    call b_print_str

    cmp rbx,2
    jae .parse_args
    lea rdi,[s_usage]
    call b_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.parse_args:
    mov qword [g_b_model_dir],0
    mov dword [g_b_n_gpus],DF_DEFAULT_GPUS
    mov dword [g_b_iters],DF_DEFAULT_ITERS
    mov dword [g_df_dry_run],0
    mov dword [g_b_parity],0
    lea rax,[s_def_mkern]
    mov [g_b_mkern_dir],rax
    lea rax,[s_def_dfkern]
    mov [g_b_dfkern_dir],rax

    mov r13,1                   ; argv index
    xor r14d,r14d               ; positional arg index
.arg_lp:
    cmp r13,rbx
    jae .args_done
    mov r15,[r12 + r13*8]

    mov rdi,r15
    lea rsi,[s_flag_dry]
    call b_streq
    test eax,eax
    jz .chk_parity
    mov dword [g_df_dry_run],1
    jmp .arg_next
.chk_parity:
    mov rdi,r15
    lea rsi,[s_flag_parity]
    call b_streq
    test eax,eax
    jz .pos_arg
    mov dword [g_b_parity],1
    jmp .arg_next

.pos_arg:
    cmp r14d,0
    je .p0
    cmp r14d,1
    je .p1
    cmp r14d,2
    je .p2
    cmp r14d,3
    je .p3
    cmp r14d,4
    je .p4
    jmp .arg_next
.p0:
    mov [g_b_model_dir],r15
    inc r14d
    jmp .arg_next
.p1:
    mov rdi,r15
    call b_parse_u32
    mov [g_b_n_gpus],eax
    inc r14d
    jmp .arg_next
.p2:
    mov rdi,r15
    call b_parse_u32
    mov [g_b_iters],eax
    inc r14d
    jmp .arg_next
.p3:
    mov [g_b_mkern_dir],r15
    inc r14d
    jmp .arg_next
.p4:
    mov [g_b_dfkern_dir],r15
    inc r14d
.arg_next:
    inc r13
    jmp .arg_lp

.args_done:
    cmp qword [g_b_model_dir],0
    jne .chk_iters
    lea rdi,[s_usage]
    call b_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.chk_iters:
    cmp dword [g_b_iters],0
    jne .maybe_kfd
    mov dword [g_b_iters],1

.maybe_kfd:
    cmp dword [g_df_dry_run],0
    jne .do_init

    ; 1. Initialize multi-GPU KFD
    mov edi,[g_b_n_gpus]
    call kfd_mgpu_init
    test rax,rax
    jns .kfd_ok

    push rax
    lea rdi,[s_kfd_err]
    call b_print_str
    pop rdi
    call b_print_hex64
    lea rdi,[s_nl]
    call b_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

.kfd_ok:
    lea rdi,[s_kfd_ok]
    call b_print_str
    mov edi,[g_b_n_gpus]
    call b_print_dec
    lea rdi,[s_nl]
    call b_print_str

    ; 2. Initialize DFlash2 drafter (weights + kernels + workspaces + P2P AR)
.do_init:
    mov rdi,[g_b_model_dir]
    mov esi,[g_b_n_gpus]
    mov rdx,[g_b_mkern_dir]
    mov rcx,[g_b_dfkern_dir]
    call df_init
    test rax,rax
    jns .init_ok
    cmp rax,KFD_ERR_WAIT_TIMEOUT
    je .wait_hold

    push rax
    lea rdi,[s_init_err]
    call b_print_str
    pop rdi
    call b_print_hex64
    lea rdi,[s_nl]
    call b_print_str
    cmp dword [g_df_dry_run],0
    jne .exit_err
    call kfd_mgpu_fini
.exit_err:
    mov edi,1
    mov eax,SYS_exit
    syscall

.init_ok:
    lea rdi,[s_init_ok]
    call b_print_str

    ; Dry-run path: exercise df_draft_b8 once and exit cleanly
    cmp dword [g_df_dry_run],0
    je .chk_parity_run
    mov edi,1
    mov esi,64
    lea rdx,[g_draft_ids]
    call df_draft_b8
    lea rdi,[s_dry_done]
    call b_print_str
    call b_print_ids
    xor edi,edi
    mov eax,SYS_exit
    syscall

.chk_parity_run:
    ; Parity mode: fill DF_WS_TAPS_BF16 with 0.125*(b+1), run 1 draft (ctx_pos=0), dump final_norm
    cmp dword [g_b_parity],0
    je .run_bench

    ; Compute fc_k_pg = DF_FC_IN / n_gpus
    mov eax,DF_FC_IN
    xor edx,edx
    mov ecx,[g_b_n_gpus]
    div ecx
    mov r12d,eax                ; r12d = fc_k_pg

    xor ebx,ebx                 ; g = 0..n_gpus-1
.par_g:
    cmp ebx,[g_b_n_gpus]
    jge .par_fence
    mov eax,ebx
    shl eax,6                   ; * 64 (DfGpuWs_size)
    lea rdx,[g_df_ws]
    mov r13,[rdx + rax]         ; ws_base[g] (DF_WS_TAPS_BF16 is +0x0)
    xor r14d,r14d               ; b = 0..7
.par_b:
    cmp r14d,DF_BLOCK_SIZE
    jge .par_ng
    lea r8,[c_par_bf16]
    movzx eax,word [r8 + r14*2]
    mov rdi,r13
    mov rcx,r14
    imul rcx,r12
    shl rcx,1
    add rdi,rcx
    mov ecx,r12d
    rep stosw
    inc r14d
    jmp .par_b
.par_ng:
    inc ebx
    jmp .par_g
.par_fence:
    sfence

    mov edi,15
    xor esi,esi
    lea rdx,[g_draft_ids]
    call df_draft_b8
    test rax,rax
    js .draft_fail

    lea rdi,[s_par_hdr]
    call b_print_str

    ; Print slots 0, 1, 7 from GPU 0's DF_WS_NORM_F32
    mov r13,[g_df_ws]           ; GPU 0 ws_base
    add r13,DF_WS_NORM_F32
    xor ebx,ebx
.par_pr:
    cmp ebx,3
    jge .par_done
    mov r14d,0
    cmp ebx,1
    jne .par_s2
    mov r14d,1
    jmp .par_sh
.par_s2:
    cmp ebx,2
    jne .par_sh
    mov r14d,7
.par_sh:
    lea rdi,[s_par_slot]
    call b_print_str
    mov edi,r14d
    call b_print_dec
    lea rdi,[s_par_col]
    call b_print_str
    xor r15d,r15d
.par_el:
    cmp r15d,4
    jge .par_nl
    test r15d,r15d
    jz .par_v
    lea rdi,[s_space]
    call b_print_str
.par_v:
    mov rax,r14
    shl rax,15                  ; b * 8192 * 4
    add rax,r13
    mov edi,[rax + r15*4]
    ; print 32-bit hex using b_print_hex64 (zero-extended)
    mov edi,edi
    call b_print_hex64
    inc r15d
    jmp .par_el
.par_nl:
    lea rdi,[s_nl]
    call b_print_str
    inc ebx
    jmp .par_pr
.par_done:
    call kfd_mgpu_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

    ; 3. Warmup + Timed B=8 Draft Benchmark
.run_bench:
    lea rdi,[s_warm_start]
    call b_print_str
    mov edi,[g_b_iters]
    call b_print_dec
    lea rdi,[s_nl]
    call b_print_str

    xor ebx,ebx
.warm_lp:
    cmp ebx,DF_WARMUP_ITERS
    jge .timed_start
    mov edi,1
    mov esi,64
    lea rdx,[g_draft_ids]
    call df_draft_b8
    test rax,rax
    js .draft_fail
    inc ebx
    jmp .warm_lp

.timed_start:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_ts_start]
    mov eax,SYS_clock_gettime
    syscall

    xor ebx,ebx
.iter_lp:
    cmp ebx,[g_b_iters]
    jge .timed_end
    mov edi,1
    mov esi,ebx
    shl esi,3
    add esi,64                  ; ctx_pos = 64 + iter * 8
    lea rdx,[g_draft_ids]
    call df_draft_b8
    test rax,rax
    js .draft_fail
    inc ebx
    jmp .iter_lp

.timed_end:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[g_ts_end]
    mov eax,SYS_clock_gettime
    syscall

    ; Compute total_ns = (end.sec - start.sec) * 1e9 + (end.nsec - start.nsec)
    mov rax,[g_ts_end]
    sub rax,[g_ts_start]
    mov rcx,1000000000
    imul rax,rcx
    add rax,[g_ts_end + 8]
    sub rax,[g_ts_start + 8]
    cmp rax,1
    jae .ns_ok
    mov rax,1
.ns_ok:
    ; ns_per_draft = total_ns / iters -> r12
    xor edx,edx
    mov ecx,[g_b_iters]
    div rcx
    mov r12,rax
    cmp r12,1
    jae .nsd_ok
    mov r12,1
.nsd_ok:
    ; us_per_draft = ns_per_draft / 1000 -> r13
    mov rax,r12
    xor edx,edx
    mov ecx,1000
    div rcx
    mov r13,rax

    ; ms_int = us_per_draft / 1000 -> r14, ms_frac3 = us_per_draft % 1000 -> r15
    xor edx,edx
    mov ecx,1000
    div rcx
    mov r14,rax
    mov r15,rdx

    ; Print "DFLASH2-BENCH: latency=<ms_int>.<ms_frac3> ms/draft (B=8, <tps> draft_tok/s)"
    lea rdi,[s_res_pfx]
    call b_print_str
    mov rdi,r14
    call b_print_dec
    lea rdi,[s_dot]
    call b_print_str
    mov edi,r15d
    call b_print_dec3
    lea rdi,[s_res_ms]
    call b_print_str

    ; draft_tok/s = (8 * 1_000_000_000) / ns_per_draft
    mov rax,8000000000
    xor edx,edx
    div r12
    mov rdi,rax
    call b_print_dec
    lea rdi,[s_res_tps]
    call b_print_str

    call b_print_ids

    call kfd_mgpu_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.draft_fail:
    cmp rax,KFD_ERR_WAIT_TIMEOUT
    je .wait_hold
    push rax
    lea rdi,[s_draft_err]
    call b_print_str
    pop rdi
    call b_print_hex64
    lea rdi,[s_nl]
    call b_print_str
    call kfd_mgpu_fini
    mov edi,1
    mov eax,SYS_exit
    syscall

.wait_hold:
    lea rdi,[s_wait_hold]
    call b_print_stderr
    sub rsp,16
.wh_lp:
    mov qword [rsp + 0],1           ; tv_sec = 1
    mov qword [rsp + 8],0           ; tv_nsec = 0
    mov rdi,rsp
    xor esi,esi
    mov eax,35                      ; SYS_nanosleep
    syscall
    jmp .wh_lp
