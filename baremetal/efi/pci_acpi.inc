; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/pci_acpi.inc - UEFI PCIe BAR Discovery & ACPI FADT/MCFG Parser
;
; Plasm (pl.asm) - Standalone AMD RDNA4 (gfx1201) Bare-Metal UEFI Engine
; Uses sequential EFI_PCI_IO_PROTOCOL.GetBarAttributes (OVMF-safe) and parses
; ACPI RSDP -> XSDT/RSDT -> FACP (PM_TMR_BLK, PM1a_CNT_BLK) + MCFG (ECAM).
; 100% RIP-relative PIC.
; ============================================================================

; ----------------------------------------------------------------------------
; acpi_discover() - Parse UEFI ConfigurationTable for RSDP -> XSDT/RSDT ->
;   FACP (PM_TMR_BLK -> timer_port, PM1a_CNT_BLK -> pm1a_cnt_port)
;   MCFG (ECAM base -> acpi_ecam_base)
; ----------------------------------------------------------------------------
acpi_discover:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [acpi_ecam_base],0
    mov word [timer_port],0
    mov word [pm1a_cnt_port],0
    mov word [pm1a_slp_typ],0

    mov r12,[system_table]
    mov r13,[r12+104]               ; NumberOfTableEntries
    mov r14,[r12+112]               ; ConfigurationTable
    xor r15d,r15d                   ; RSDP ptr

    ; Prefer ACPI 2.0 GUID, fall back to ACPI 1.0 GUID
    xor ebx,ebx
.cfg_lp:
    cmp rbx,r13
    jae .have_rsdp
    ; Compare 16-byte GUID at [r14] against acpi20_guid
    mov rax,[r14]
    cmp rax,[acpi20_guid]
    jne .chk_v1
    mov rax,[r14+8]
    cmp rax,[acpi20_guid+8]
    jne .chk_v1
    mov r15,[r14+16]
    jmp .have_rsdp
.chk_v1:
    test r15,r15
    jnz .cfg_next
    mov rax,[r14]
    cmp rax,[acpi10_guid]
    jne .cfg_next
    mov rax,[r14+8]
    cmp rax,[acpi10_guid+8]
    jne .cfg_next
    mov r15,[r14+16]
.cfg_next:
    add r14,24
    inc rbx
    jmp .cfg_lp

.have_rsdp:
    test r15,r15
    jz .done

    ; Check revision >= 2 and non-zero XsdtAddress
    cmp byte [r15+15],2
    jb .use_rsdt
    mov r12,[r15+24]                ; XsdtAddress
    test r12,r12
    jz .use_rsdt
    mov eax,[r12+4]                 ; Length
    cmp eax,36
    jbe .done
    sub eax,36
    shr eax,3                       ; entry count (8 bytes each)
    mov r13d,eax
    lea r14,[r12+36]
    xor ebx,ebx
.xsdt_lp:
    cmp ebx,r13d
    jae .done
    mov rdi,[r14+rbx*8]
    call acpi_check_table
    inc ebx
    jmp .xsdt_lp

.use_rsdt:
    mov r12d,[r15+16]               ; RsdtAddress (32-bit)
    test r12,r12
    jz .done
    mov eax,[r12+4]
    cmp eax,36
    jbe .done
    sub eax,36
    shr eax,2                       ; entry count (4 bytes each)
    mov r13d,eax
    lea r14,[r12+36]
    xor ebx,ebx
.rsdt_lp:
    cmp ebx,r13d
    jae .done
    mov edi,[r14+rbx*4]
    call acpi_check_table
    inc ebx
    jmp .rsdt_lp

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; acpi_check_table(rdi = SDT header ptr)
acpi_check_table:
    test rdi,rdi
    jz .ret
    mov eax,[rdi]
    cmp eax,0x50434146              ; 'FACP'
    je .facp
    cmp eax,0x4746434D              ; 'MCFG'
    je .mcfg
    ret
.facp:
    mov eax,[rdi+64]                ; PM1a_CNT_BLK
    mov [pm1a_cnt_port],ax
    mov eax,[rdi+76]                ; PM_TMR_BLK
    mov [timer_port],ax
    ret
.mcfg:
    cmp dword [rdi+4],60
    jb .ret
    mov rax,[rdi+44]                ; BaseAddress of first ECAM segment
    mov [acpi_ecam_base],rax
.ret:
    ret

; ----------------------------------------------------------------------------
; pci_discover_amd() - Enumerate PCI I/O handles via UEFI, record supported
; AMD devices into pci_list[] + bar_lengths[] using sequential GetBarAttributes,
; and compute gpu_ecam from acpi_ecam_base + BDF.
; ----------------------------------------------------------------------------
pci_discover_amd:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov dword [pci_count],0
    mov qword [gpu_ecam],0

    ; LocateHandleBuffer(ByProtocol=2, &pci_io_guid, NULL, &cnt, &handles)
    mov edi,2
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[pci_hnd_cnt]
    lea r8,[pci_hnd_buf]
    boot_call 312
    test rax,rax
    js .done

    xor ebx,ebx
.dev_lp:
    cmp rbx,[pci_hnd_cnt]
    jae .free_hnds
    cmp dword [pci_count],64
    jae .free_hnds

    ; HandleProtocol(handles[rbx], &pci_io_guid, &protocol)
    mov rax,[pci_hnd_buf]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[protocol]
    boot_call 152
    test rax,rax
    js .dev_next

    mov r12,[protocol]              ; EFI_PCI_IO_PROTOCOL*

    ; Pci.Read(r12, EfiPciIoWidthUint32=2, Offset=0, Count=1, &pci_tmp_id)
    mov rdi,r12
    mov esi,2
    xor edx,edx
    mov ecx,1
    lea r8,[pci_tmp_id]
    mov rax,[r12+48]                ; Pci.Read (+0x30)
    call efi_call
    test rax,rax
    js .dev_next

    ; Only record AMD devices (Vendor ID == 0x1002)
    mov eax,[pci_tmp_id]
    mov edx,eax
    and edx,0xFFFF
    cmp edx,0x1002
    jne .dev_next

    ; GetLocation(r12, &seg, &bus, &dev, &fn)
    mov rdi,r12
    lea rsi,[pci_tmp_seg]
    lea rdx,[pci_tmp_bus]
    lea rcx,[pci_tmp_dev]
    lea r8,[pci_tmp_fn]
    mov rax,[r12+112]               ; GetLocation (+0x70)
    call efi_call
    test rax,rax
    js .dev_next

    ; Slot pointer in pci_list and bar_lengths (64 bytes per entry)
    mov eax,[pci_count]
    shl eax,6
    lea r13,[pci_list]
    add r13,rax
    lea r14,[bar_lengths]
    add r14,rax

    ; Zero slot
    xor eax,eax
    mov [r13+0],rax
    mov [r13+8],rax
    mov [r13+16],rax
    mov [r13+24],rax
    mov [r13+32],rax
    mov [r13+40],rax
    mov [r13+48],rax
    mov [r13+56],rax
    mov [r14+0],rax
    mov [r14+8],rax
    mov [r14+16],rax
    mov [r14+24],rax
    mov [r14+32],rax
    mov [r14+40],rax
    mov [r14+48],rax
    mov [r14+56],rax

    ; Pack BDF = (bus << 8) | (dev << 3) | fn
    mov eax,[pci_tmp_bus]
    shl eax,8
    mov ecx,[pci_tmp_dev]
    shl ecx,3
    or eax,ecx
    or eax,[pci_tmp_fn]
    mov [r13+0],eax

    mov eax,[pci_tmp_id]
    mov [r13+4],eax

    ; If this device matches gpu_pci_id_table, compute gpu_ecam
    call gpu_match_pci_id
    test rax,rax
    jz .read_bars
    mov rdx,[acpi_ecam_base]
    test rdx,rdx
    jz .read_bars
    mov eax,[pci_tmp_bus]
    shl rax,20
    add rdx,rax
    mov eax,[pci_tmp_dev]
    shl rax,15
    add rdx,rax
    mov eax,[pci_tmp_fn]
    shl rax,12
    add rdx,rax
    mov [gpu_ecam],rdx

.read_bars:
    ; Read PCI config BAR0..BAR5 (offset 0x10..0x24) to decode 64-bit vs 32-bit slot bases
    mov rdi,r12
    mov esi,2                       ; Uint32
    mov edx,0x10                    ; BAR0 config offset
    mov ecx,6                       ; 6 dwords
    lea r8,[pci_cfg_bars]
    mov rax,[r12+48]                ; Pci.Read (+0x30)
    call efi_call
    test rax,rax
    js .bar_done

    ; Populate pci_list[slot] bases from PCI config BAR0..BAR5 (100% PIC!)
    lea r9,[pci_cfg_bars]
    xor ecx,ecx
.cfg_bar_lp:
    cmp ecx,6
    jae .bar_sizes
    mov eax,[r9 + rcx*4]
    test eax,1                      ; skip I/O BARs
    jnz .cfg_bar_next
    mov edx,eax
    and edx,0x6                     ; type bits [2:1]: 0x4 = 64-bit MMIO
    and eax,~0xF                    ; mask low 4 flag bits
    cmp edx,0x4
    jne .cfg_bar_32
    cmp ecx,5
    jae .cfg_bar_32
    mov edx,[r9 + rcx*4 + 4]
    shl rdx,32
    or rax,rdx
    mov [r13 + 8 + rcx*8],rax
    add ecx,2
    jmp .cfg_bar_lp
.cfg_bar_32:
    mov [r13 + 8 + rcx*8],rax
.cfg_bar_next:
    inc ecx
    jmp .cfg_bar_lp

.bar_sizes:
    ; Sequential GetBarAttributes(0..5) and match AddrRangeMin against PCI config slot bases (OVMF-safe!)
    xor r15d,r15d
.bar_lp:
    cmp r15d,6
    jae .bar_done
    mov qword [pci_bar_res],0
    mov rdi,r12
    mov esi,r15d
    xor edx,edx                     ; Supports = NULL
    lea rcx,[pci_bar_res]
    mov rax,[r12+128]               ; GetBarAttributes (+0x80)
    call efi_call
    test rax,rax
    js .bar_next
    mov rdx,[pci_bar_res]
    test rdx,rdx
    jz .bar_next
    ; ACPI QWORD Address Space Descriptor: tag 0x8A, type 0 (Memory)
    cmp byte [rdx+0],0x8A
    jne .bar_free
    cmp byte [rdx+3],0
    jne .bar_free
    mov rax,[rdx+14]                ; AddrRangeMin (base)
    mov rcx,[rdx+38]                ; AddrLen (size)
    ; Match base against slots 0..5 in pci_list
    xor esi,esi
.match_bar:
    cmp esi,6
    jae .bar_free
    cmp [r13 + 8 + rsi*8],rax
    jne .match_next
    mov [r14 + 8 + rsi*8],rcx
    jmp .bar_free
.match_next:
    inc esi
    jmp .match_bar
.bar_free:
    mov rdi,[pci_bar_res]
    boot_call 72                    ; FreePool
.bar_next:
    inc r15d
    jmp .bar_lp

.bar_done:
    inc dword [pci_count]

.dev_next:
    inc rbx
    jmp .dev_lp

.free_hnds:
    mov rdi,[pci_hnd_buf]
    test rdi,rdi
    jz .done
    boot_call 72                    ; FreePool

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; UEFI Protocol & Configuration Table GUIDs
align 8, db 0
loaded_image_guid:
    dd 0x5B1B31A1
    dw 0x9562, 0x11D2
    db 0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

simple_fs_guid:
    dd 0x964E5B22
    dw 0x6459, 0x11D2
    db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

file_info_guid:
    dd 0x09576E92
    dw 0x6D3F, 0x11D2
    db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

block_io_guid:
    dd 0x964E5B21
    dw 0x6459, 0x11D2
    db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B

pci_io_guid:
    dd 0x4CF5B200
    dw 0x68B8, 0x4CA5
    db 0x9E, 0xEC, 0xB2, 0x3E, 0x3F, 0x50, 0x02, 0x9A

acpi20_guid:
    dd 0x8868E871
    dw 0xE4F1, 0x11D3
    db 0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81

acpi10_guid:
    dd 0xEB9D2D30
    dw 0x2D88, 0x11D3
    db 0x9A, 0x16, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
