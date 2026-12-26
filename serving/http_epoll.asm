; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/http_epoll.asm
; Serving RFC Phase 5: Zero-Libc x86-64 Raw Linux Syscall TCP + epoll Layer
;
; ZERO undefined libc symbols (`nm -u http_epoll.o` is completely empty).
; All socket/bind/listen/accept4/epoll_create1/epoll_ctl/epoll_wait/read/write/
; close/shutdown/getsockname/connect calls invoke the Linux x86-64 syscall ABI directly.
; ============================================================================
bits 64
default rel

; Linux x86-64 syscall numbers
%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_socket          41
%define SYS_connect         42
%define SYS_shutdown        48
%define SYS_bind            49
%define SYS_listen          50
%define SYS_getsockname     51
%define SYS_setsockopt      54
%define SYS_epoll_wait      232
%define SYS_poll            7
%define SYS_clock_gettime   228
%define POLLOUT             4
%define SHUT_RDWR           2
%ifndef PLASM_HTTP_WRITE_STALL_MS
%define PLASM_HTTP_WRITE_STALL_MS 2000   ; a client that reads nothing for this long is disconnected
%endif
%define SYS_epoll_ctl       233
%define SYS_accept4         288
%define SYS_epoll_create1   291

; Socket constants (Linux x86-64)
%define AF_INET             2
%define SOCK_STREAM         1
%define SOCK_NONBLOCK       0x00000800
%define SOCK_CLOEXEC        0x00080000
%define SOL_SOCKET          1
%define SO_REUSEADDR        2
%define EAGAIN              11
%define EINTR               4

section .text

global plasm_sys_socket
global plasm_sys_setsockopt
global plasm_sys_bind
global plasm_sys_listen
global plasm_sys_accept4
global plasm_sys_epoll_create1
global plasm_sys_epoll_ctl
global plasm_sys_epoll_wait
global plasm_sys_read
global plasm_sys_write
global plasm_sys_close
global plasm_sys_shutdown
global plasm_sys_getsockname
global plasm_sys_connect
global plasm_http_listen_tcp
global plasm_http_listen_tcp4
global plasm_http_write_all

; int64_t plasm_sys_socket(int domain, int type, int protocol)
plasm_sys_socket:
    mov     eax, SYS_socket
    syscall
    ret

; int64_t plasm_sys_setsockopt(int fd, int level, int optname, const void *optval, uint32_t optlen)
plasm_sys_setsockopt:
    mov     r10, rcx
    mov     eax, SYS_setsockopt
    syscall
    ret

; int64_t plasm_sys_bind(int fd, const void *addr, uint32_t addrlen)
plasm_sys_bind:
    mov     eax, SYS_bind
    syscall
    ret

; int64_t plasm_sys_listen(int fd, int backlog)
plasm_sys_listen:
    mov     eax, SYS_listen
    syscall
    ret

; int64_t plasm_sys_accept4(int fd, void *addr, uint32_t *addrlen, int flags)
plasm_sys_accept4:
    mov     r10, rcx
    mov     eax, SYS_accept4
    syscall
    ret

; int64_t plasm_sys_epoll_create1(int flags)
plasm_sys_epoll_create1:
    mov     eax, SYS_epoll_create1
    syscall
    ret

; int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *event)
plasm_sys_epoll_ctl:
    mov     r10, rcx
    mov     eax, SYS_epoll_ctl
    syscall
    ret

; int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout_ms)
plasm_sys_epoll_wait:
    mov     r10, rcx
    mov     eax, SYS_epoll_wait
    syscall
    ret

; int64_t plasm_sys_read(int fd, void *buf, uint64_t count)
plasm_sys_read:
    mov     eax, SYS_read
    syscall
    ret

; int64_t plasm_sys_write(int fd, const void *buf, uint64_t count)
plasm_sys_write:
    mov     eax, SYS_write
    syscall
    ret

; int64_t plasm_sys_close(int fd)
plasm_sys_close:
    mov     eax, SYS_close
    syscall
    ret

; int64_t plasm_sys_shutdown(int fd, int how)
plasm_sys_shutdown:
    mov     eax, SYS_shutdown
    syscall
    ret

; int64_t plasm_sys_getsockname(int fd, void *addr, uint32_t *addrlen)
plasm_sys_getsockname:
    mov     eax, SYS_getsockname
    syscall
    ret

; int64_t plasm_sys_connect(int fd, const void *addr, uint32_t addrlen)
plasm_sys_connect:
    mov     eax, SYS_connect
    syscall
    ret

; ============================================================================
; int64_t plasm_http_listen_tcp(uint16_t port_host_order, uint16_t *out_bound_port)
; Creates AF_INET SOCK_STREAM|SOCK_NONBLOCK|SOCK_CLOEXEC socket,
; sets SO_REUSEADDR=1, binds 127.0.0.1:port (port=0 => ephemeral),
; writes bound host-order port to *out_bound_port (if non-NULL),
; and calls listen(fd, 512).
; Returns listen_fd >= 0 on success, negative -errno on failure.
; ============================================================================
plasm_http_listen_tcp:
    mov     rdx, rsi                ; out_bound_port
    mov     esi, edi                ; port
    mov     edi, 0x0100007F         ; htonl(127.0.0.1)
    ; fall through

; ============================================================================
; int64_t plasm_http_listen_tcp4(uint32_t ipv4_net_order, uint16_t port_host_order,
;                                uint16_t *out_bound_port)
; plasm_http_listen_tcp on any IPv4 address (network byte order, e.g. 0 = INADDR_ANY).
; ============================================================================
plasm_http_listen_tcp4:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 40                 ; [rsp+0..15]=sockaddr_in, [rsp+16]=optval, [rsp+20]=addrlen

    mov     r14d, edi               ; r14d = IPv4 address (network byte order)
    mov     r12d, esi               ; r12d = port (host byte order)
    mov     r13, rdx                ; r13 = out_bound_port

    ; 1. socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)
    mov     edi, AF_INET
    mov     esi, (SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC)
    xor     edx, edx
    mov     eax, SYS_socket
    syscall
    test    rax, rax
    js      .fail_direct
    mov     rbx, rax                ; rbx = listen_fd

    ; 2. setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, 4)
    mov     dword [rsp + 16], 1
    mov     rdi, rbx
    mov     esi, SOL_SOCKET
    mov     edx, SO_REUSEADDR
    lea     r10, [rsp + 16]
    mov     r8d, 4
    mov     eax, SYS_setsockopt
    syscall
    ; ignore setsockopt error if any

    ; 3. Build sockaddr_in for addr:port
    xor     eax, eax
    mov     qword [rsp + 0], rax
    mov     qword [rsp + 8], rax
    mov     word  [rsp + 0], AF_INET
    mov     eax, r12d
    ror     ax, 8                   ; htons(port) (NASM 2.16 == 3.01)
    mov     word  [rsp + 2], ax
    mov     dword [rsp + 4], r14d   ; sin_addr

    ; 4. bind(fd, &addr, 16)
    mov     rdi, rbx
    lea     rsi, [rsp + 0]
    mov     edx, 16
    mov     eax, SYS_bind
    syscall
    test    rax, rax
    js      .fail_close

    ; 5. listen(fd, 512)
    mov     rdi, rbx
    mov     esi, 512
    mov     eax, SYS_listen
    syscall
    test    rax, rax
    js      .fail_close

    ; 6. If out_bound_port != NULL, query actual bound port via getsockname
    test    r13, r13
    jz      .done_ok
    mov     dword [rsp + 20], 16
    mov     rdi, rbx
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 20]
    mov     eax, SYS_getsockname
    syscall
    test    rax, rax
    js      .fail_close
    movzx   eax, word [rsp + 2]
    ror     ax, 8                   ; ntohs(sin_port) (NASM 2.16 == 3.01)
    mov     word [r13], ax

.done_ok:
    mov     rax, rbx
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.fail_close:
    push    rax                     ; save -errno
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    pop     rax
.fail_direct:
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len)
; Loops SYS_write until len bytes are written (retries on -EINTR). On -EAGAIN
; (socket buffer full) it waits in poll(POLLOUT) instead of spinning, for at most
; PLASM_HTTP_WRITE_STALL_MS without progress; then it shuts the socket down
; (later writes fail at once; epoll reports the hang-up, so the server's normal
; cancel path frees the request) and returns -EAGAIN. A reader that stopped
; reading can no longer stall the single-threaded serve loop indefinitely.
; Returns total bytes written on success, negative -errno on fatal error.
; ============================================================================
plasm_http_write_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi                ; fd
    mov     r12, rsi                ; cur ptr
    mov     r13, rdx                ; remaining
    xor     r14, r14                ; written
    xor     r15d, r15d              ; stall deadline (ms), 0 = none

.w_lp:
    test    r13, r13
    jz      .w_done
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_write
    syscall
    cmp     rax, 0
    jg      .w_adv
    cmp     rax, -EINTR
    je      .w_lp
    cmp     rax, -EAGAIN
    je      .w_retry
    ; fatal error
    jmp     .w_ret
.w_retry:
    ; wait for POLLOUT, at most the time left before the stall deadline
    test    r15, r15
    jnz     .w_have_dl
    call    .now_ms
    lea     r15, [rax + PLASM_HTTP_WRITE_STALL_MS]  ; deadline (ms); reset on progress
.w_have_dl:
    call    .now_ms
    mov     rdx, r15
    sub     rdx, rax
    jle     .w_stalled
    sub     rsp, 16
    mov     [rsp], ebx              ; pollfd.fd
    mov     word [rsp + 4], POLLOUT ; pollfd.events
    mov     word [rsp + 6], 0
    mov     rdi, rsp
    mov     esi, 1
    mov     eax, SYS_poll           ; edx = timeout ms
    syscall
    add     rsp, 16
    jmp     .w_lp
.w_stalled:
    mov     edi, ebx
    mov     esi, SHUT_RDWR
    mov     eax, SYS_shutdown
    syscall
    mov     rax, -EAGAIN
    jmp     .w_ret
.w_adv:
    add     r12, rax
    add     r14, rax
    sub     r13, rax
    xor     r15d, r15d              ; progress: restart the stall clock on the next EAGAIN
    jmp     .w_lp

.w_done:
    mov     rax, r14
.w_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; .now_ms -> rax = CLOCK_MONOTONIC in ms (clobbers rcx, rdx, rsi, rdi, r11)
.now_ms:
    sub     rsp, 24
    mov     edi, 1                  ; CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]
    imul    rax, rax, 1000
    mov     rcx, rax
    mov     rax, [rsp + 8]
    xor     edx, edx
    mov     esi, 1000000
    div     rsi
    add     rax, rcx
    add     rsp, 24
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
