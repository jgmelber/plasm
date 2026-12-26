; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; tools/prof/plasm_prof.asm - Plasm per-dispatch GPU profiler, portable core
;
; Zero-libc x86-64 NASM. Hardware independent: it owns the environment switch,
; the per-queue signal-slot rings, per-dispatch metadata, host ranges, kernel
; names, clock calibration records and the record file. A backend (one per
; target, e.g. arch/gfx1250/runtime/kfd_mgpu.asm for KFD AQL queues) supplies the
; GPU-visible signal memory, the signal field offsets, a clock-sample function
; and writes the returned signal VA into its packets. See plasm_prof.inc for
; the ABI and the record format.
;
; Use: %include this file from the backend (after plasm_prof.inc is on the
; include path) or assemble it standalone with -I tools/prof.
; ============================================================================

%ifndef PLASM_PROF_CORE_ASM
%define PLASM_PROF_CORE_ASM

bits 64
default rel

%ifndef PLASM_PROF_INC
%include "plasm_prof.inc"
%endif

%define PP_SYS_read          0
%define PP_SYS_write         1
%define PP_SYS_close         3
%define PP_SYS_mmap          9
%define PP_SYS_getpid        39
%define PP_SYS_clock_gettime 228
%define PP_SYS_openat        257
%define PP_AT_FDCWD          -100
%define PP_CLOCK_MONOTONIC   1

%define PP_META_STRIDE       64                     ; host metadata bytes per slot
%define PP_OUT_CAP           (32 * 1024 * 1024)     ; record buffer
%define PP_OUT_HIWAT         (PP_OUT_CAP - 65536)   ; flush before passing this
%define PP_SET_LOG2          13                     ; code-VA set (blobs): 8192 entries
%define PP_SET_N             (1 << PP_SET_LOG2)
%define PP_SET_MAX           6144
%define PP_STR_LOG2          10                     ; host-name set: 1024 entries
%define PP_STR_N             (1 << PP_STR_LOG2)
%define PP_ENV_CAP           65536

section .rodata
pp_env_on:          db 'PLASM_KPROF=',0
pp_env_out:         db 'PLASM_KPROF_OUT=',0
pp_def_out:         db 'plasm_kprof.bin',0
pp_environ_path:    db '/proc/self/environ',0
pp_msg_on:          db 'PLASM-KPROF: per-dispatch profiling ON mode=',0
pp_msg_out:         db ' out=',0
pp_msg_nl:          db 10,0
pp_msg_fail:        db 'PLASM-KPROF: setup failed, profiling OFF stage=',0
pp_msg_attach:      db 'PLASM-KPROF: backend attached: ',0
pp_n_flush:         db 'kprof_flush',0

section .bss
alignb 64
g_prof_on:          resd 1              ; 1 once a backend is attached (hot-path test)
g_prof_tag:         resd 1              ; current tag, see plasm_prof.inc
g_prof_step:        resd 1              ; engine step counter (PROF_STEP)
pp_enabled:         resd 1              ; env said on and host buffers exist
pp_mode:            resd 1
pp_fd:              resd 1
pp_nq:              resd 1
pp_slot_bytes:      resd 1
pp_val_off:         resd 1
pp_start_off:       resd 1
pp_end_off:         resd 1
pp_set_cnt:         resd 1
pp_sig_base:        resq 1
pp_qbase:           resq PROF_MAX_QUEUES    ; per-queue signal ring VA
pp_qstride:         resq 1              ; PROF_RING * slot_bytes
pp_clock_fn:        resq 1
pp_meta:            resq 1
pp_out:             resq 1
pp_out_len:         resq 1
pp_drops:           resq 1
alignb 64
pp_head:            resd PROF_MAX_QUEUES
pp_tail:            resd PROF_MAX_QUEUES
pp_ts:              resq 2
pp_clk:             resq 4
pp_xmm:             resq 8
pp_sigl:            resq 8
pp_set:             resq PP_SET_N
pp_strset:          resq PP_STR_N
pp_path:            resb 512
pp_env:             resb PP_ENV_CAP

section .text
global g_prof_on
global g_prof_tag
global g_prof_step
global prof_init
global prof_backend_attach
global prof_register_kernel
global prof_tag
global prof_host_begin
global prof_host_end
global prof_host_mark
global prof_dispatch_signal
global prof_sync_point
global prof_flush
global prof_fini
global prof_getenv

; ---------------------------------------------------------------------------
; small helpers (internal; clobber only what they say)
; ---------------------------------------------------------------------------

; pp_strlen(rdi) -> rax (clobbers nothing else)
pp_strlen:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     rax
    jmp     .lp
.done:
    ret

; pp_eprint(rdi = cstr) -> writes to fd 2. Clobbers rax, rcx, rdx, rsi, r11.
pp_eprint:
    call    pp_strlen
    mov     rdx, rax
    mov     rsi, rdi
    push    rdi
    mov     edi, 2
    mov     eax, PP_SYS_write
    syscall
    pop     rdi
    ret

; pp_eprint_u(edi = value) -> decimal to fd 2. Clobbers rax, rcx, rdx, rsi, rdi, r8, r11.
pp_eprint_u:
    sub     rsp, 32
    lea     r8, [rsp + 31]
    mov     byte [r8], 0
    mov     eax, edi
    mov     ecx, 10
.lp:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    eax, eax
    jnz     .lp
    mov     rdi, r8
    call    pp_eprint
    add     rsp, 32
    ret

; pp_now_mono() -> rax = CLOCK_MONOTONIC ns. Clobbers rcx, rdx, rsi, rdi, r11.
pp_now_mono:
    mov     edi, PP_CLOCK_MONOTONIC
    lea     rsi, [pp_ts]
    mov     eax, PP_SYS_clock_gettime
    syscall
    mov     rax, [pp_ts]
    imul    rax, rax, 1000000000
    add     rax, [pp_ts + 8]
    ret

; pp_tsc() -> rax = TSC. Clobbers rdx.
pp_tsc:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    ret

; pp_write_all() -> writes pp_out[0..len) to pp_fd and resets len.
; Clobbers rax, rcx, rdx, rsi, rdi, r11.
pp_write_all:
    mov     rsi, [pp_out]
    mov     rdx, [pp_out_len]
.lp:
    test    rdx, rdx
    jz      .done
    push    rsi
    push    rdx
    mov     edi, [pp_fd]
    mov     eax, PP_SYS_write
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .done                   ; disk error: drop the buffer rather than spin
    add     rsi, rax
    sub     rdx, rax
    jmp     .lp
.done:
    mov     qword [pp_out_len], 0
    ret

; pp_room() -> ensures at least 64 KiB free in the record buffer.
; Clobbers rax, rcx, rdx, rsi, rdi, r11.
pp_room:
    cmp     qword [pp_out_len], PP_OUT_HIWAT
    jb      .ok
    call    pp_write_all
.ok:
    ret

; pp_put_cstr(rdi = dst, rsi = cstr, rdx = nbytes) -> rax = dst after padding to 8.
; Clobbers rcx, rsi, rdi.
pp_put_bytes:
    mov     rcx, rdx
    rep     movsb
    mov     rax, rdi
.pad:
    test    al, 7
    jz      .done
    mov     byte [rax], 0
    inc     rax
    jmp     .pad
.done:
    ret

; pp_emit_named(eax = kind, rdi = key qword, rsi = cstr) -> record {hdr, key, n, bytes}
; Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r11.
pp_emit_named:
    mov     r8d, eax
    mov     r9, rdi
    push    rsi
    call    pp_room
    pop     rsi
    mov     rdi, rsi
    call    pp_strlen
    mov     rdx, rax
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     [rdi], r8               ; hdr: kind only
    mov     [rdi + 8], r9
    mov     [rdi + 16], rdx
    push    rdi
    add     rdi, 24
    call    pp_put_bytes
    pop     rdi
    sub     rax, [pp_out]
    mov     [pp_out_len], rax
    ret

; ---------------------------------------------------------------------------
; prof_init(edi = n_queues) -> eax = 1 if profiling requested and host side ready
; ---------------------------------------------------------------------------
prof_init:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13

    mov     dword [g_prof_on], 0
    mov     dword [pp_enabled], 0
    mov     dword [g_prof_tag], 0xFF
    mov     dword [g_prof_step], 0
    cmp     edi, PROF_MAX_QUEUES
    jbe     .nq_ok
    mov     edi, PROF_MAX_QUEUES
.nq_ok:
    mov     [pp_nq], edi

    ; read /proc/self/environ
    mov     edi, PP_AT_FDCWD
    lea     rsi, [pp_environ_path]
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, PP_SYS_openat
    syscall
    test    rax, rax
    js      .off
    mov     r12, rax
    xor     ebx, ebx
.rd:
    cmp     ebx, PP_ENV_CAP - 2
    jae     .rd_done
    mov     edi, r12d
    lea     rsi, [pp_env]
    add     rsi, rbx
    mov     edx, PP_ENV_CAP - 2
    sub     edx, ebx
    mov     eax, PP_SYS_read
    syscall
    test    rax, rax
    jle     .rd_done
    add     ebx, eax
    jmp     .rd
.rd_done:
    lea     rax, [pp_env]
    mov     byte [rax + rbx], 0
    mov     byte [rax + rbx + 1], 0
    mov     edi, r12d
    mov     eax, PP_SYS_close
    syscall

    ; mode
    lea     rsi, [pp_env_on]
    call    pp_env_find             ; rax = value ptr or 0
    test    rax, rax
    jz      .off
    movzx   ecx, byte [rax]
    sub     ecx, '0'
    cmp     ecx, 1
    jb      .off
    cmp     ecx, 2
    jbe     .mode_ok
    mov     ecx, 1
.mode_ok:
    mov     [pp_mode], ecx

    ; output path
    lea     rsi, [pp_env_out]
    call    pp_env_find
    test    rax, rax
    jz      .def_path
    cmp     byte [rax], 0
    je      .def_path
    mov     rsi, rax
    jmp     .cp_path
.def_path:
    lea     rsi, [pp_def_out]
.cp_path:
    lea     rdi, [pp_path]
    mov     ecx, 510
.cp_lp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .cp_done
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .cp_lp
    mov     byte [rdi], 0
.cp_done:

    ; host buffers: metadata ring + record buffer (anonymous private mappings)
    mov     eax, [pp_nq]
    shl     rax, PROF_RING_LOG2 + 6         ; nq * RING * 64
    mov     rsi, rax
    call    pp_mmap_anon
    test    rax, rax
    jz      .fail_mm
    mov     [pp_meta], rax
    mov     rsi, PP_OUT_CAP
    call    pp_mmap_anon
    test    rax, rax
    jz      .fail_mm
    mov     [pp_out], rax
    mov     qword [pp_out_len], 0

    mov     edi, PP_AT_FDCWD
    lea     rsi, [pp_path]
    mov     edx, 0x241 | 0x80000          ; O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC
    mov     r10d, 0644o
    mov     eax, PP_SYS_openat
    syscall
    test    rax, rax
    js      .fail_open
    mov     [pp_fd], eax

    ; file header record
    mov     eax, PP_SYS_getpid
    syscall
    mov     rdi, [pp_out]
    mov     qword [rdi], PROF_K_HEADER
    mov     rcx, 'PLASMPRF'
    mov     [rdi + 8], rcx
    mov     qword [rdi + 16], PROF_FILE_VERSION
    mov     ecx, [pp_nq]
    mov     [rdi + 24], rcx
    mov     qword [rdi + 32], PROF_RING
    mov     qword [rdi + 40], PROF_BLOB_BYTES
    mov     [rdi + 48], rax
    mov     ecx, [pp_mode]
    mov     [rdi + 56], rcx
    mov     qword [pp_out_len], 64

    mov     dword [pp_enabled], 1
    lea     rdi, [pp_msg_on]
    call    pp_eprint
    mov     edi, [pp_mode]
    call    pp_eprint_u
    lea     rdi, [pp_msg_out]
    call    pp_eprint
    lea     rdi, [pp_path]
    call    pp_eprint
    lea     rdi, [pp_msg_nl]
    call    pp_eprint
    mov     eax, 1
    jmp     .ret
.fail_mm:
    mov     edi, 1
    jmp     .fail
.fail_open:
    mov     edi, 2
.fail:
    push    rdi
    lea     rdi, [pp_msg_fail]
    call    pp_eprint
    pop     rdi
    call    pp_eprint_u
    lea     rdi, [pp_msg_nl]
    call    pp_eprint
.off:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; prof_getenv(rsi = "KEY=") -> rax = value cstr or 0 (valid after prof_init enabled profiling)
prof_getenv:
    xor     eax, eax
    cmp     dword [pp_enabled], 0
    je      .ret
    push    rcx
    push    rdx
    push    rdi
    call    pp_env_find
    pop     rdi
    pop     rdx
    pop     rcx
.ret:
    ret

; pp_env_find(rsi = "KEY=") -> rax = ptr to value in pp_env or 0. Clobbers rcx, rdx, rdi.
pp_env_find:
    lea     rdi, [pp_env]
.entry:
    cmp     byte [rdi], 0
    je      .none
    xor     ecx, ecx
.cmp:
    mov     dl, [rsi + rcx]
    test    dl, dl
    jz      .hit
    cmp     [rdi + rcx], dl
    jne     .skip
    inc     ecx
    jmp     .cmp
.hit:
    lea     rax, [rdi + rcx]
    ret
.skip:
    cmp     byte [rdi], 0
    je      .next
    inc     rdi
    jmp     .skip
.next:
    inc     rdi
    jmp     .entry
.none:
    xor     eax, eax
    ret

; pp_mmap_anon(rsi = bytes) -> rax = addr or 0. Clobbers rcx, rdx, rdi, r8, r9, r10, r11.
pp_mmap_anon:
    xor     edi, edi
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, PP_SYS_mmap
    syscall
    cmp     rax, -4096
    jb      .ok
    xor     eax, eax
.ok:
    ret

; ---------------------------------------------------------------------------
; prof_backend_attach(rdi = &ProfBackend) -> eax = 0 ok (profiling live), -1 off
; ---------------------------------------------------------------------------
prof_backend_attach:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    cmp     dword [pp_enabled], 0
    je      .off
    mov     rbx, rdi
    mov     rax, [rbx + ProfBackend.sig_base]
    test    rax, rax
    jz      .off
    mov     [pp_sig_base], rax
    mov     eax, [rbx + ProfBackend.slot_bytes]
    mov     [pp_slot_bytes], eax
    shl     rax, PROF_RING_LOG2
    mov     [pp_qstride], rax
    mov     eax, [rbx + ProfBackend.value_off]
    mov     [pp_val_off], eax
    mov     eax, [rbx + ProfBackend.start_off]
    mov     [pp_start_off], eax
    mov     eax, [rbx + ProfBackend.end_off]
    mov     [pp_end_off], eax
    mov     rax, [rbx + ProfBackend.clock_fn]
    mov     [pp_clock_fn], rax
    mov     eax, [rbx + ProfBackend.n_queues]
    cmp     eax, [pp_nq]
    jae     .nq_keep
    mov     [pp_nq], eax
.nq_keep:
    ; per-queue ring bases: explicit array or contiguous rings
    xor     ecx, ecx
    lea     rdi, [pp_qbase]
    mov     rsi, [rbx + ProfBackend.sig_bases]
.qb:
    cmp     ecx, [pp_nq]
    jae     .qb_done
    test    rsi, rsi
    jz      .qb_contig
    mov     rax, [rsi + rcx*8]
    jmp     .qb_set
.qb_contig:
    mov     rax, rcx
    imul    rax, [pp_qstride]
    add     rax, [pp_sig_base]
.qb_set:
    mov     [rdi + rcx*8], rax
    inc     ecx
    jmp     .qb
.qb_done:

    ; backend record
    call    pp_room
    mov     rsi, [rbx + ProfBackend.name]
    mov     rdi, rsi
    call    pp_strlen
    mov     rdx, rax
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     qword [rdi], PROF_K_BACKEND
    mov     eax, [rbx + ProfBackend.ticks_hz]
    mov     [rdi + 8], rax
    mov     [rdi + 16], rdx
    push    rdi
    add     rdi, 24
    call    pp_put_bytes
    pop     rdi
    sub     rax, [pp_out]
    mov     [pp_out_len], rax

    lea     rdi, [pp_msg_attach]
    call    pp_eprint
    mov     rdi, [rbx + ProfBackend.name]
    call    pp_eprint
    lea     rdi, [pp_msg_nl]
    call    pp_eprint

    call    pp_calibrate
    mov     dword [g_prof_on], 1
    xor     eax, eax
    jmp     .ret
.off:
    mov     dword [g_prof_on], 0
    mov     eax, -1
.ret:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; pp_calibrate() -> one CALIB record per queue. Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
pp_calibrate:
    cmp     qword [pp_clock_fn], 0
    je      .none
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    xor     ebx, ebx
.q:
    cmp     ebx, [pp_nq]
    jae     .done
    call    pp_room
    call    pp_tsc
    mov     r12, rax                ; tsc before
    call    pp_now_mono
    mov     r13, rax                ; mono before
    mov     edi, ebx
    lea     rsi, [pp_clk]
    call    [pp_clock_fn]
    mov     r15d, eax
    call    pp_now_mono
    mov     r14, rax                ; mono after
    call    pp_tsc                  ; rax = tsc after
    test    r15d, r15d
    jnz     .next
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     rcx, rbx
    shl     rcx, 8
    or      rcx, PROF_K_CALIB
    mov     [rdi], rcx
    mov     rcx, [pp_clk]
    mov     [rdi + 8], rcx
    mov     rcx, [pp_clk + 8]
    mov     [rdi + 16], rcx
    mov     rcx, [pp_clk + 16]
    mov     [rdi + 24], rcx
    mov     rcx, [pp_clk + 24]
    mov     [rdi + 32], rcx
    mov     [rdi + 40], r13
    mov     [rdi + 48], r14
    mov     [rdi + 56], r12
    mov     [rdi + 64], rax
    add     qword [pp_out_len], 72
.next:
    inc     ebx
    jmp     .q
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.none:
    ret

; ---------------------------------------------------------------------------
; prof_register_kernel(rdi = code_va, rsi = name cstr) -> void
; ---------------------------------------------------------------------------
prof_register_kernel:
    cmp     dword [pp_enabled], 0
    jne     .on
    ret
.on:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r11
    mov     eax, PROF_K_KNAME
    call    pp_emit_named
    pop     r11
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; ---------------------------------------------------------------------------
; prof_tag(edi = layer, esi = phase, edx = step or -1) -> void (no branch on off)
; ---------------------------------------------------------------------------
prof_tag:
    mov     [g_prof_tag], dil
    mov     [g_prof_tag + 1], sil
    cmp     edx, -1
    je      .keep
    mov     [g_prof_step], edx
.keep:
    ret

; ---------------------------------------------------------------------------
; prof_host_begin / prof_host_end / prof_host_mark (rdi = name cstr)
; Callers normally use the PROF_HOST macro, which skips the call when off.
; All registers (including rax) are preserved.
; ---------------------------------------------------------------------------
prof_host_begin:
    push    rax
    xor     eax, eax
    jmp     pp_host_common
prof_host_end:
    push    rax
    mov     eax, 1
    jmp     pp_host_common
prof_host_mark:
    push    rax
    mov     eax, 2
pp_host_common:
    cmp     dword [g_prof_on], 0
    je      .skip
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     ebx, eax                ; flag
    mov     r10, rdi                ; name
    call    pp_room
    mov     rdi, r10
    call    pp_str_once
    call    pp_tsc
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     ecx, [g_prof_tag]
    shl     rcx, 32
    shl     ebx, 16
    or      rcx, rbx
    or      rcx, PROF_K_HOST
    mov     [rdi], rcx
    mov     [rdi + 8], rax
    mov     [rdi + 16], r10
    mov     ecx, [g_prof_step]
    mov     [rdi + 24], rcx
    add     qword [pp_out_len], 32
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
.skip:
    pop     rax
    ret

; pp_str_once(rdi = cstr) -> emits a STRING record the first time a pointer is seen.
; Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r11.
pp_str_once:
    mov     rax, rdi
    mov     rcx, 0x9E3779B97F4A7C15
    imul    rax, rcx
    shr     rax, 64 - PP_STR_LOG2
    mov     ecx, PP_STR_N
.probe:
    lea     rdx, [pp_strset]
    mov     r8, [rdx + rax*8]
    cmp     r8, rdi
    je      .seen
    test    r8, r8
    jz      .insert
    inc     eax
    and     eax, PP_STR_N - 1
    dec     ecx
    jnz     .probe
.seen:
    ret
.insert:
    mov     [rdx + rax*8], rdi
    mov     rsi, rdi
    mov     eax, PROF_K_STRING
    jmp     pp_emit_named

; ---------------------------------------------------------------------------
; prof_dispatch_signal(edi = queue, rsi = code_va, edx = flags, ecx = grid_x,
;                      r8d = wg_x, r9d = tag) -> rax = signal VA, or 0 when the
; dispatch is not profiled (mode 1 before the first step, ring full).
; Only called by backends after testing g_prof_on. Preserves all but rax.
; ---------------------------------------------------------------------------
prof_dispatch_signal:
    cmp     dword [pp_mode], 1
    jne     .take
    cmp     dword [g_prof_step], 0
    jne     .take
    xor     eax, eax
    ret
.take:
    push    rbx
    push    rdx
    push    r10
    push    r11
    push    r12
    mov     r12d, edx               ; flags
    mov     r10d, edi
    cmp     r10d, [pp_nq]
    jae     .none
    lea     rbx, [pp_head]
    mov     eax, [rbx + r10*4]
    mov     edx, eax
    sub     edx, [rbx + PROF_MAX_QUEUES*4 + r10*4]   ; pp_tail follows pp_head
    cmp     edx, PROF_RING
    jae     .drop
    lea     edx, [rax + 1]
    mov     [rbx + r10*4], edx
    and     eax, PROF_RING_MASK
    mov     r11d, eax               ; slot

    ; metadata row = pp_meta + ((queue << RING_LOG2) + slot) * 64
    mov     rbx, r10
    shl     rbx, PROF_RING_LOG2
    add     rbx, r11
    shl     rbx, 6
    add     rbx, [pp_meta]
    mov     eax, r9d
    shl     rax, 32
    mov     edx, r12d
    and     edx, 0xFF
    shl     edx, 16
    or      rax, rdx
    mov     edx, r10d
    shl     edx, 8
    or      rax, rdx
    or      rax, PROF_K_DISPATCH
    mov     [rbx], rax
    mov     [rbx + 24], rsi
    mov     eax, ecx
    shl     rax, 32
    mov     edx, [g_prof_step]
    or      rax, rdx
    mov     [rbx + 40], rax
    mov     eax, r8d
    mov     [rbx + 48], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rbx + 32], rax

    ; signal slot = qbase[queue] + slot * slot_bytes
    mov     edx, [pp_slot_bytes]
    imul    rdx, r11
    lea     rax, [pp_qbase]
    mov     rax, [rax + r10*8]
    add     rax, rdx
    mov     edx, [pp_start_off]
    mov     qword [rax + rdx], 0
    mov     edx, [pp_end_off]
    mov     qword [rax + rdx], 0
    mov     edx, [pp_val_off]
    mov     qword [rax + rdx], 1
    sfence                          ; signal memory may be write-combined (VRAM BAR)
    jmp     .ret
.drop:
    inc     qword [pp_drops]
.none:
    xor     eax, eax
.ret:
    pop     r12
    pop     r11
    pop     r10
    pop     rdx
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; prof_sync_point() -> harvest if any queue has PROF_HARVEST_AT pending slots.
; Call only right after every queue has drained (all signals consumed).
; ---------------------------------------------------------------------------
prof_sync_point:
    cmp     dword [g_prof_on], 0
    je      .ret
    push    rcx
    push    rdx
    xor     ecx, ecx
.q:
    cmp     ecx, [pp_nq]
    jae     .no
    lea     rdx, [pp_head]
    mov     eax, [rdx + rcx*4]
    sub     eax, [rdx + PROF_MAX_QUEUES*4 + rcx*4]
    cmp     eax, PROF_HARVEST_AT
    jae     .yes
    inc     ecx
    jmp     .q
.yes:
    pop     rdx
    pop     rcx
    jmp     prof_flush
.no:
    pop     rdx
    pop     rcx
.ret:
    ret

; ---------------------------------------------------------------------------
; prof_flush() -> harvest every pending slot, recalibrate, write the buffer.
; ---------------------------------------------------------------------------
prof_flush:
    cmp     dword [g_prof_on], 0
    jne     .on
    ret
.on:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    lea     rdi, [pp_n_flush]       ; the profiler's own host cost shows up in the trace
    call    prof_host_begin

    xor     r12d, r12d              ; queue
.q:
    cmp     r12d, [pp_nq]
    jae     .q_done
    lea     rax, [pp_head]
    mov     r13d, [rax + PROF_MAX_QUEUES*4 + r12*4]     ; tail
    mov     r14d, [rax + r12*4]                         ; head
    ; signal base of this queue
    lea     rbp, [pp_qbase]
    mov     rbp, [rbp + r12*8]
.slot:
    cmp     r13d, r14d
    je      .slot_done
    call    pp_room
    mov     eax, r13d
    and     eax, PROF_RING_MASK
    mov     r15d, eax
    ; rbx = metadata row
    mov     rbx, r12
    shl     rbx, PROF_RING_LOG2
    add     rbx, r15
    shl     rbx, 6
    add     rbx, [pp_meta]
    ; r8 = signal
    mov     r8d, [pp_slot_bytes]
    imul    r8, r15
    add     r8, rbp
    ; copy the first 48 bytes of the signal with streaming loads (VRAM BAR is
    ; write-combined; one line fetch instead of three uncached reads)
    movdqu  [pp_xmm], xmm0
    movdqu  [pp_xmm + 16], xmm1
    movdqu  [pp_xmm + 32], xmm2
    movntdqa xmm0, [r8]
    movntdqa xmm1, [r8 + 16]
    movntdqa xmm2, [r8 + 32]
    movdqu  [pp_sigl], xmm0
    movdqu  [pp_sigl + 16], xmm1
    movdqu  [pp_sigl + 32], xmm2
    movdqu  xmm0, [pp_xmm]
    movdqu  xmm1, [pp_xmm + 16]
    movdqu  xmm2, [pp_xmm + 32]
    lea     r8, [pp_sigl]
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     rax, [rbx]
    mov     ecx, [pp_val_off]
    cmp     qword [r8 + rcx], 0
    je      .done_ok
    bts     rax, 17                 ; PROF_F_INCOMPLETE << 16
.done_ok:
    mov     [rdi], rax
    mov     ecx, [pp_start_off]
    mov     rax, [r8 + rcx]
    mov     [rdi + 8], rax
    mov     ecx, [pp_end_off]
    mov     rax, [r8 + rcx]
    mov     [rdi + 16], rax
    mov     rax, [rbx + 24]
    mov     [rdi + 24], rax
    mov     rax, [rbx + 32]
    mov     [rdi + 32], rax
    mov     rax, [rbx + 40]
    mov     [rdi + 40], rax
    mov     rax, [rbx + 48]
    mov     [rdi + 48], rax
    add     qword [pp_out_len], 56
    ; first sighting of this code VA -> capture its bytes
    mov     rdi, [rbx + 24]
    mov     esi, r12d
    call    pp_blob_once
    inc     r13d
    jmp     .slot
.slot_done:
    lea     rax, [pp_head]
    mov     [rax + PROF_MAX_QUEUES*4 + r12*4], r13d
    inc     r12d
    jmp     .q
.q_done:
    ; stats record
    call    pp_room
    call    pp_tsc
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     qword [rdi], PROF_K_STATS
    mov     rcx, [pp_drops]
    mov     [rdi + 8], rcx
    mov     [rdi + 16], rax
    mov     ecx, [g_prof_step]
    mov     [rdi + 24], rcx
    add     qword [pp_out_len], 32
    call    pp_calibrate
    call    pp_write_all
    lea     rdi, [pp_n_flush]
    call    prof_host_end

    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; pp_blob_once(rdi = code_va, esi = queue) -> BLOB record on first sighting.
; Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11.
pp_blob_once:
    test    rdi, rdi
    jz      .ret
    mov     rax, rdi
    mov     rcx, 0x9E3779B97F4A7C15
    imul    rax, rcx
    shr     rax, 64 - PP_SET_LOG2
    mov     ecx, PP_SET_N
    lea     rdx, [pp_set]
.probe:
    mov     r8, [rdx + rax*8]
    cmp     r8, rdi
    je      .ret
    test    r8, r8
    jz      .insert
    inc     eax
    and     eax, PP_SET_N - 1
    dec     ecx
    jnz     .probe
    ret
.insert:
    cmp     dword [pp_set_cnt], PP_SET_MAX
    jae     .ret
    inc     dword [pp_set_cnt]
    mov     [rdx + rax*8], rdi
    mov     r10, rdi
    mov     r9d, esi
    call    pp_room                 ; keeps r9, r10
    mov     rdi, [pp_out]
    add     rdi, [pp_out_len]
    mov     rax, r9
    shl     rax, 8
    or      rax, PROF_K_BLOB
    mov     [rdi], rax
    mov     [rdi + 8], r10
    mov     qword [rdi + 16], PROF_BLOB_BYTES
    add     rdi, 24
    ; streaming loads (code may sit in write-combined VRAM)
    movdqu  [pp_xmm], xmm0
    movdqu  [pp_xmm + 16], xmm1
    mov     rsi, r10
    mov     ecx, PROF_BLOB_BYTES / 32
.cp:
    movntdqa xmm0, [rsi]
    movntdqa xmm1, [rsi + 16]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    add     rsi, 32
    add     rdi, 32
    dec     ecx
    jnz     .cp
    movdqu  xmm0, [pp_xmm]
    movdqu  xmm1, [pp_xmm + 16]
    add     qword [pp_out_len], 24 + PROF_BLOB_BYTES
.ret:
    ret

; ---------------------------------------------------------------------------
; prof_fini() -> final harvest + close
; ---------------------------------------------------------------------------
prof_fini:
    cmp     dword [g_prof_on], 0
    jne     .on
    ret
.on:
    call    prof_flush
    push    rax
    push    rcx
    push    rdi
    push    r11
    mov     dword [g_prof_on], 0
    mov     dword [pp_enabled], 0
    mov     edi, [pp_fd]
    mov     eax, PP_SYS_close
    syscall
    pop     r11
    pop     rdi
    pop     rcx
    pop     rax
    ret

%endif
