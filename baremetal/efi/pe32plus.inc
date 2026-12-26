; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/pe32plus.inc - Clean-Room Minimal PE32+ EFI_APPLICATION Header
;
; Plasm (pl.asm) - Standalone AMD RDNA4 (gfx1201) Bare-Metal UEFI Engine
; Single RWX section (.text + .bss nobits), 100% RIP-relative PIC (0 relocs),
; safe at any OVMF load address including >4 GiB (0x180000000+).
; ============================================================================

section .hdr start=0 vstart=0

_pe_dos_hdr:
    db 'M','Z'                      ; e_magic
    times 58 db 0
    dd _pe_nt_hdr - _pe_dos_hdr     ; e_lfanew = 0x40

_pe_nt_hdr:
    db 'P','E',0,0                  ; Signature

    ; COFF File Header (20 bytes)
    dw 0x8664                       ; Machine: AMD64
    dw 1                            ; NumberOfSections
    dd 0                            ; TimeDateStamp
    dd 0                            ; PointerToSymbolTable
    dd 0                            ; NumberOfSymbols
    dw _pe_opt_end - _pe_opt_hdr    ; SizeOfOptionalHeader (240)
    dw 0x0022                       ; EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

_pe_opt_hdr:
    dw 0x020B                       ; Magic: PE32+
    db 1, 0                         ; Linker version
    dd _pe_raw_size                 ; SizeOfCode
    dd 0                            ; SizeOfInitializedData
    dd _pe_bss_size                 ; SizeOfUninitializedData
    dd 0x1000                       ; AddressOfEntryPoint (efi_main)
    dd 0x1000                       ; BaseOfCode
    dq 0x0000000010000000           ; ImageBase (PIC: loads anywhere)
    dd 0x1000                       ; SectionAlignment (4 KiB)
    dd 0x0200                       ; FileAlignment (512 B)
    dw 0, 0                         ; OS version
    dw 0, 0                         ; Image version
    dw 0, 0                         ; Subsystem version
    dd 0                            ; Win32VersionValue
    dd _pe_image_size               ; SizeOfImage
    dd 0x1000                       ; SizeOfHeaders (matches VirtualAddress so all align 4096 are exact!)
    dd 0                            ; CheckSum
    dw 10                           ; Subsystem: EFI_APPLICATION
    dw 0x0000                       ; DllCharacteristics
    dq 0x00100000                   ; SizeOfStackReserve (1 MiB)
    dq 0x00010000                   ; SizeOfStackCommit (64 KiB)
    dq 0x00100000                   ; SizeOfHeapReserve
    dq 0x00001000                   ; SizeOfHeapCommit
    dd 0                            ; LoaderFlags
    dd 16                           ; NumberOfRvaAndSizes
    times 16 dq 0                   ; Data Directories (128 bytes, all 0)
_pe_opt_end:

    ; Section Table: 1 section (.text covering code + rodata + nobits BSS)
    db '.text',0,0,0                ; Name (8 bytes)
    dd _pe_virt_size                ; VirtualSize
    dd 0x1000                       ; VirtualAddress
    dd _pe_raw_size                 ; SizeOfRawData
    dd 0x1000                       ; PointerToRawData
    dd 0                            ; PointerToRelocations
    dd 0                            ; PointerToLinenumbers
    dw 0                            ; NumberOfRelocations
    dw 0                            ; NumberOfLinenumbers
    dd 0xE0000020                   ; CODE | EXECUTE | READ | WRITE

    times (0x1000 - ($ - $$)) db 0
