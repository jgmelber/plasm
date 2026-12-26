; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/runtime.inc - UEFI ABI Thunk, Post-EBS GDT/IDT/Paging/PAT/AVX
;
; Plasm (pl.asm) - Standalone AMD RDNA4 (gfx1201) Bare-Metal UEFI Engine
; 100% RIP-relative PIC.
; ============================================================================

; PCI SKU entry offsets (matching drivers/amd_gfx12/pci_ids.inc)
%define GPU_PCI_NAME_OFF    8
%define GPU_PCI_ARCH_OFF    12
%define GPU_PCI_TDP_OFF     16

; ----------------------------------------------------------------------------
; efi_call(rax = fn, rdi..r9 = args 1..6) -> rax = EFI_STATUS
; Translates SysV x86-64 register order into MS x64 UEFI calling convention
; with 16-byte stack alignment and 32-byte shadow space.
; ----------------------------------------------------------------------------
efi_call:
    push rbp
    mov rbp,rsp
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    ; Align rsp to 16 bytes and reserve 64 bytes (32 shadow + stack args 5..6)
    and rsp,~15
    sub rsp,64
    mov [rsp+32],r8                 ; arg 5
    mov [rsp+40],r9                 ; arg 6
    mov r9,rcx                      ; arg 4
    mov r8,rdx                      ; arg 3
    mov rdx,rsi                     ; arg 2
    mov rcx,rdi                     ; arg 1
    call rax
    lea rsp,[rbp-56]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    pop rbp
    ret

efi_fatal:
    push rax
    say k_efi_fatal
    pop rax
    call hex
    call nl
    jmp acpi_shutdown

; ----------------------------------------------------------------------------
; crc32(rsi = buf, rcx = len) -> eax = IEEE 802.3 CRC32
; ----------------------------------------------------------------------------
crc32:
    push rbx
    push rcx
    push rdx
    push rsi
    mov eax,0xFFFFFFFF
    test rcx,rcx
    jz .done
.byte_lp:
    movzx edx,byte [rsi]
    inc rsi
    xor eax,edx
    mov ebx,8
.bit_lp:
    shr eax,1
    jnc .no_poly
    xor eax,0xEDB88320
.no_poly:
    dec ebx
    jnz .bit_lp
    dec rcx
    jnz .byte_lp
.done:
    not eax
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; check_model(rdi = buf, rsi = size) - Verify ASML v2 header (Qwen3-0.6B)
; ----------------------------------------------------------------------------
check_model:
    cmp rsi,128
    jb .bad
    cmp dword [rdi+0],0x4c4d5341    ; 'ASML'
    jne .bad
    ret
.bad:
    say k_model_bad
    jmp acpi_shutdown

; ----------------------------------------------------------------------------
; gpu_match_pci_id(eax = (dev << 16) | ven) -> rax = entry ptr or 0
; ----------------------------------------------------------------------------
gpu_match_pci_id:
    push rbx
    lea rbx,[gpu_pci_id_table]
.lp:
    mov edx,[rbx]
    test edx,edx
    jz .miss
    cmp edx,eax
    je .hit
    add rbx,24
    jmp .lp
.hit:
    mov rax,rbx
    pop rbx
    ret
.miss:
    xor eax,eax
    pop rbx
    ret

; ----------------------------------------------------------------------------
; runtime_init_cpu_and_paging() - Post-ExitBootServices hardware takeover:
;   1. Disable interrupts, load private 64-bit GDT & IDT
;   2. Enable SSE + AVX (CR0/CR4/XCR0)
;   3. Program IA32_PAT (PAT0=WB, PAT1=WC, PAT2=UC-, PAT3=UC)
;   4. Build 4-level identity page tables (2 MiB huge pages):
;        - 0..64 GiB RAM: WB (PAT0)
;        - AMD BAR0 (VRAM): WC (PAT1: PWT=1, PCD=0)
;        - AMD BAR2 (Doorbell), BAR5 (MMIO), ECAM: UC (PAT3: PWT=1, PCD=1)
;   5. Load CR3
; ----------------------------------------------------------------------------
runtime_init_cpu_and_paging:
    cli

    ; 1. Load private 64-bit GDT (GDTR in writable .bss, RIP-relative base)
    mov word [rt_gdtr],(rt_gdt_end - rt_gdt - 1)
    lea rax,[rt_gdt]
    mov [rt_gdtr+2],rax
    lgdt [rt_gdtr]
    ; Far return to reload CS = 0x08
    lea rax,[.cs_ok]
    push qword 0x08
    push rax
    o64 retf
.cs_ok:
    mov ax,0x10
    mov ds,ax
    mov es,ax
    mov fs,ax
    mov gs,ax
    mov ss,ax

    ; 2. Populate minimal 256-entry IDT pointing to rt_exc_handler
    lea rdi,[rt_idt]
    lea rax,[rt_exc_handler]
    mov ecx,256
.idt_lp:
    mov word [rdi+0],ax             ; offset 15:0
    mov word [rdi+2],0x08           ; selector
    mov byte [rdi+4],0              ; IST=0
    mov byte [rdi+5],0x8E           ; Present | DPL=0 | Interrupt Gate
    mov rdx,rax
    shr rdx,16
    mov word [rdi+6],dx             ; offset 31:16
    shr rdx,16
    mov dword [rdi+8],edx           ; offset 63:32
    mov dword [rdi+12],0
    add rdi,16
    dec ecx
    jnz .idt_lp
    mov word [rt_idtr],(256 * 16 - 1)
    lea rax,[rt_idt]
    mov [rt_idtr+2],rax
    lidt [rt_idtr]

    ; 3. Enable SSE + AVX + AVX-512 (XCR0 = 0xE7 if AVX-512F present, else 0x07)
    mov rax,cr0
    and rax,~((1 << 2) | (1 << 3))  ; clear EM & TS
    or rax,(1 << 1)                 ; set MP
    mov cr0,rax

    mov rax,cr4
    or rax,(1 << 9) | (1 << 10)     ; OSFXSR | OSXMMEXCPT
    ; Check CPUID.1:ECX.XSAVE (bit 26) before setting OSXSAVE
    push rax
    push rbx
    mov eax,1
    cpuid
    test ecx,(1 << 26)
    pop rbx
    pop rax
    jz .no_xsave
    or rax,(1 << 18)                ; OSXSAVE
    mov cr4,rax
    ; Check CPUID.7.0:EBX.AVX512F (bit 16) -> XCR0 = 0xE7 else 0x07
    push rbx
    mov eax,7
    xor ecx,ecx
    cpuid
    mov r9d,0x07                    ; x87 | SSE | AVX
    test ebx,(1 << 16)
    pop rbx
    jz .set_xcr0
    mov r9d,0xE7                    ; x87 | SSE | AVX | opmask | ZMM_Hi256 | Hi16_ZMM
.set_xcr0:
    xor ecx,ecx
    xgetbv
    or eax,r9d
    xor edx,edx
    xsetbv
    jmp .pat_init
.no_xsave:
    mov cr4,rax

.pat_init:
    ; 4. Program IA32_PAT MSR (0x277):
    ;    PAT0=06(WB), PAT1=01(WC), PAT2=07(UC-), PAT3=00(UC), PAT4..7=same
    mov ecx,0x277
    mov eax,0x00070106
    mov edx,0x00070106
    wrmsr

    ; 5. Initialize 4-level page-table pool (2 MiB = 512 x 4 KiB pages)
    lea rdi,[rt_pt_pool]
    xor eax,eax
    mov ecx,(512 * 4096) / 8
    rep stosq
    lea rax,[rt_pt_pool]
    add rax,4095
    and rax,~4095                   ; guarantee 4 KiB physical alignment for CR3/PML4/PDPT/PD
    mov [rt_pml4_pa],rax
    add rax,4096
    mov [rt_pt_next],rax

    ; Map 0 .. 64 GiB as WB (PAT0: flags = 0x83 = P|RW|PS)
    xor edi,edi
    mov rsi,0x1000000000            ; 64 GiB
    mov edx,0x83                    ; WB 2 MiB huge page
    call rt_map_2m_range

    ; Map ECAM (256 MiB) as UC (PAT3: flags = 0x9B = P|RW|PWT|PCD|PS)
    mov rdi,[acpi_ecam_base]
    test rdi,rdi
    jz .map_bars
    mov rsi,0x10000000              ; 256 MiB
    mov edx,0x9B                    ; UC
    call rt_map_2m_range

.map_bars:
    ; Scan pci_list for AMD GPU (vendor 0x1002) and map its BAR0 (WC), BAR2/BAR5 (UC)
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov r14d,[pci_count]
    xor ebx,ebx
.bar_lp:
    cmp ebx,r14d
    jae .load_cr3
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jz .bar_next

    ; BAR0 (VRAM) -> PAT1 WC (flags = 0x8B = P|RW|PWT|PS)
    mov rdi,[r12+8]
    mov rsi,[r13+8]
    test rdi,rdi
    jz .b2
    test rsi,rsi
    jz .b2
    mov edx,0x8B                    ; WC 2 MiB huge page
    call rt_map_2m_range

.b2:
    ; BAR2 (Doorbell) -> PAT3 UC (flags = 0x9B)
    mov rdi,[r12+24]
    mov rsi,[r13+24]
    test rdi,rdi
    jz .b5
    cmp rsi,0x200000
    jae .b2_map
    mov rsi,0x200000
.b2_map:
    mov edx,0x9B
    call rt_map_2m_range

.b5:
    ; BAR5 (MMIO) -> PAT3 UC (flags = 0x9B)
    mov rdi,[r12+48]
    mov rsi,[r13+48]
    test rdi,rdi
    jz .bar_next
    cmp rsi,0x200000
    jae .b5_map
    mov rsi,0x200000
.b5_map:
    mov edx,0x9B
    call rt_map_2m_range

.bar_next:
    add r12,64
    add r13,64
    inc ebx
    jmp .bar_lp

.load_cr3:
    mov rax,[rt_pml4_pa]
    mov cr3,rax
    ret

; ----------------------------------------------------------------------------
; rt_map_2m_range(rdi = base_pa, rsi = size_bytes, rdx = leaf_flags)
; Identity-maps [base_pa, base_pa + size_bytes) using 2 MiB huge pages.
; ----------------------------------------------------------------------------
rt_map_2m_range:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Align base down to 2 MiB, end up to 2 MiB
    mov r12,rdi
    and r12,~0x1FFFFF
    lea r13,[rdi+rsi+0x1FFFFF]
    and r13,~0x1FFFFF
    mov r14,rdx                     ; leaf flags

.pg_lp:
    cmp r12,r13
    jae .done

    ; PML4 index = (pa >> 39) & 0x1FF
    mov rax,r12
    shr rax,39
    and eax,0x1FF
    mov rbx,[rt_pml4_pa]
    mov rcx,[rbx+rax*8]
    test rcx,1
    jnz .have_pdpt
    mov rcx,[rt_pt_next]
    add qword [rt_pt_next],4096
    or rcx,0x03                     ; P | RW
    mov [rbx+rax*8],rcx
.have_pdpt:
    and rcx,~0xFFF

    ; PDPT index = (pa >> 30) & 0x1FF
    mov rax,r12
    shr rax,30
    and eax,0x1FF
    mov rbx,[rcx+rax*8]
    test rbx,1
    jnz .have_pd
    mov rbx,[rt_pt_next]
    add qword [rt_pt_next],4096
    or rbx,0x03                     ; P | RW
    mov [rcx+rax*8],rbx
.have_pd:
    and rbx,~0xFFF

    ; PD index = (pa >> 21) & 0x1FF
    mov rax,r12
    shr rax,21
    and eax,0x1FF
    mov rcx,r12
    or rcx,r14
    mov [rbx+rax*8],rcx

    add r12,0x200000
    jmp .pg_lp

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Minimal exception handler: print faulting RIP/RSP and shut down cleanly
rt_exc_handler:
    mov r12,[rsp]
    mov r13,rsp
    say k_rt_exc
    say k_rt_exc_rip
    mov rax,r12
    call hex
    say k_rt_exc_rsp
    mov rax,r13
    call hex
    call nl
    jmp acpi_shutdown

; ----------------------------------------------------------------------------
; acpi_shutdown() / efi_shutdown() - Clean ACPI S5 poweroff (QEMU/hardware)
; ----------------------------------------------------------------------------
efi_shutdown:
acpi_shutdown:
halt:
    cli
    mov dx,[pm1a_cnt_port]
    test dx,dx
    jz .qemu_fallback
    mov ax,[pm1a_slp_typ]
    or ax,0x2000                    ; SLP_EN (bit 13)
    out dx,ax
.qemu_fallback:
    ; QEMU PIIX4 / Q35 ACPI PM1a fallback ports
    mov dx,0x0604
    mov ax,0x2000
    out dx,ax
    mov dx,0xB004
    mov ax,0x2000
    out dx,ax
.halt:
    hlt
    jmp .halt

align 16, db 0
rt_gdt:
    dq 0x0000000000000000           ; 0x00: null
    dq 0x00AF9A000000FFFF           ; 0x08: 64-bit kernel code
    dq 0x00CF92000000FFFF           ; 0x10: 64-bit kernel data
rt_gdt_end:

k_efi_fatal:    db 'PLASM EFI FATAL status=',0
k_model_bad:    db 'PLASM FATAL: invalid MODEL.DAT header',13,10,0
k_rt_exc:       db 13,10,'PLASM FATAL: CPU exception',0
k_rt_exc_rip:   db ' RIP=',0
k_rt_exc_rsp:   db ' RSP=',0
