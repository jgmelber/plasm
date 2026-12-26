; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/console.inc - COM1 115200 8N1 Serial Console & Formatters
;
; Plasm (pl.asm) - Standalone AMD RDNA4 (gfx1201) Bare-Metal UEFI Engine
; 100% RIP-relative PIC.
; ============================================================================

%define COM1_BASE   0x03F8

; Initialize 16550A UART on COM1 (0x3F8) to 115200 baud, 8N1, FIFO enabled
serial_init:
    mov dx,COM1_BASE + 1
    xor eax,eax
    out dx,al                       ; Disable interrupts
    mov dx,COM1_BASE + 3
    mov al,0x80
    out dx,al                       ; Enable DLAB
    mov dx,COM1_BASE + 0
    mov al,0x01
    out dx,al                       ; Divisor low = 1 (115200 baud)
    mov dx,COM1_BASE + 1
    xor eax,eax
    out dx,al                       ; Divisor high = 0
    mov dx,COM1_BASE + 3
    mov al,0x03
    out dx,al                       ; 8N1, DLAB = 0
    mov dx,COM1_BASE + 2
    mov al,0xC7
    out dx,al                       ; Enable & clear FIFOs
    mov dx,COM1_BASE + 4
    mov al,0x03
    out dx,al                       ; RTS + DTR
    ret

; emit_serial_only(al = byte) - Transmit 1 byte on COM1
emit_serial_only:
    push rax
    push rdx
    mov ah,al
    mov dx,COM1_BASE + 5
.wait:
    in al,dx
    test al,0x20                    ; THR empty?
    jz .wait
    mov dx,COM1_BASE + 0
    mov al,ah
    out dx,al
    pop rdx
    pop rax
    ret

; emit(al = byte) - Console character output (COM1 serial)
emit:
    jmp emit_serial_only

; nl() - Emit CRLF
nl:
    push rax
    mov al,13
    call emit
    mov al,10
    call emit
    pop rax
    ret

; puts(rdi = zstr) - Emit null-terminated ASCII/UTF-8 string
puts:
    push rax
    push rdi
.lp:
    mov al,[rdi]
    test al,al
    jz .done
    call emit
    inc rdi
    jmp .lp
.done:
    pop rdi
    pop rax
    ret

; hex(rax = u64) - Emit "0x" + minimal hex (at least 1 digit) or 16-digit hex
; Matches amd_probe/amd_m1/amd_m2/amd_m3/amd_qwen4 formatting.
hex:
puthex64:
    push rax
    push rbx
    push rcx
    push rdx
    mov rbx,rax
    mov al,'0'
    call emit
    mov al,'x'
    call emit
    ; Skip leading zero nibbles (leave at least 1 digit)
    mov ecx,60
.skip:
    test ecx,ecx
    jz .emit_lp
    mov rdx,rbx
    shr rdx,cl
    and edx,0xF
    jnz .emit_lp
    sub ecx,4
    jmp .skip
.emit_lp:
    mov rdx,rbx
    shr rdx,cl
    and edx,0xF
    cmp edx,10
    jb .dig
    add dl,'a' - 10
    jmp .out
.dig:
    add dl,'0'
.out:
    mov al,dl
    call emit
    sub ecx,4
    jns .emit_lp
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; putdec64(rax = u64) - Emit unsigned decimal integer
putdec64:
    push rax
    push rbx
    push rcx
    push rdx
    sub rsp,24
    mov rbx,rsp
    xor ecx,ecx
    test rax,rax
    jnz .div_lp
    mov byte [rbx],'0'
    inc ecx
    jmp .pr_lp
.div_lp:
    test rax,rax
    jz .pr_lp
    xor edx,edx
    mov r8d,10
    div r8
    add dl,'0'
    mov [rbx+rcx],dl
    inc ecx
    jmp .div_lp
.pr_lp:
    dec ecx
    mov al,[rbx+rcx]
    call emit
    test ecx,ecx
    jnz .pr_lp
    add rsp,24
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret
