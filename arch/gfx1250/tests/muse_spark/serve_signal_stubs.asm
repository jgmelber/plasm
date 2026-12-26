; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Linux x86-64 CPU harness. No device runtime or network is linked.
; argv[1] selects idle, step, wait failure, final sync failure or legacy.
section .data
g_serve_port: dd 1
g_st_dry_run: dd 0
m_sv_drain_ok: db 0
scenario: db 0
signum: dd 15
section .text
%macro trace 1
    push qword %1
    mov eax, 1
    mov edi, 1
    mov rsi, rsp
    mov edx, 1
    syscall
    add rsp, 8
%endmacro

muse_cb_init:
sv_reset_cache:
sv_load_fsm_kernel:
plasm_http_listen_tcp:
plasm_sys_epoll_create1:
plasm_sys_epoll_ctl:
plasm_sys_close:
muse_cb_print_v16_stats:
muse_print_dec:
muse_print_str:
sv_defer_flush:
sv_cb_admit_queued:
sv_close_conn:
    xor eax, eax
    ret

send_signal:
    mov eax, 39
    syscall
    mov edi, eax
    mov esi, [signum]
    mov eax, 62
    syscall
    ret

sv_poll_epoll:
    cmp byte [scenario], 'i'
    je send_signal
    cmp byte [scenario], 'f'
    je send_signal
    mov dword [sv_conns + ConnMeta.state], CONN_QUEUED
    ret

muse_cb_forward_816b:
    trace 'B'
    call send_signal
    trace 'E'
    xor eax, eax
    cmp byte [scenario], 'w'
    jne .ok
    dec rax
.ok:
    ret

kfd_mgpu_sync_all:
    trace 'S'
    xor eax, eax
    cmp byte [scenario], 'f'
    jne .ok
    dec rax
.ok:
    ret

kfd_mgpu_fini:
    trace 'T'
    ret

test_hold:
    trace 'H'
    mov edi, 42
    mov eax, 60
    syscall

global _start
_start:
    mov rax, [rsp+16]
    mov dl, [rax]
    mov [scenario], dl
    cmp byte [rax+1], '2'
    jne .chk_smoke_max
    mov dword [signum], 2
