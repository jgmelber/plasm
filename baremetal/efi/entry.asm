; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; baremetal/efi/entry.asm - Plasm (pl.asm) Clean-Room AMD-Only UEFI Entry Point
;
; Pure x86-64 NASM UEFI application for AMD RDNA4 (gfx1201):
;   1. Initialize COM1 115200 serial console
;   2. Open boot volume via LoadedImage -> SimpleFileSystem
;   3. Discover ACPI tables (FADT PM timer + MCFG ECAM) and AMD PCIe BARs
;   4. Load ::/AMDFW.DAT (+ ::/MODEL.DAT or Qwen4 GGUF BlockIO shards)
;   5. Call ExitBootServices
;   6. Take over CPU (GDT, IDT, SSE/AVX, PAT WC on BAR0, 4-level identity PT)
;   7. Execute AMD RDNA4 bring-up & inference:
;        amd_m0_probe -> amd_m1_init -> amd_m2_init -> amd_qwen4_run / amd_m3_run
;   8. Clean ACPI S5 shutdown
;
; 100% RIP-relative PIC (0 relocations, safe at 0x180000000+).
; ============================================================================

bits 64
default rel

%define GUEST 1
%ifdef QWEN4_ENGINE
%define HAVE_QWEN4 1
%endif
%ifdef QWEN4_DFLASH2
%define HAVE_QWEN4 1
%define HAVE_SMP 1
%endif
%ifdef QWEN4_EXL3_INT8
%define HAVE_QWEN4 1
%define HAVE_SMP 1
%endif
%ifdef QWEN4_EXL3_INT8_B16
%define HAVE_QWEN4 1
%define HAVE_SMP 1
%endif

%macro say 1
    lea rdi,[%1]
    call puts
%endmacro

%macro boot_call 1
    mov rax,[boot_services]
    mov rax,[rax+%1]
    call efi_call
%endmacro

%macro checked 0
    test rax,rax
    js efi_fatal
%endmacro

%include "efi/pe32plus.inc"

section .text vstart=0x1000 follows=.hdr

_text_start:

; UEFI Entry Point (MS x64 ABI: rcx = ImageHandle, rdx = SystemTable)
efi_main:
    sub rsp,40                      ; align stack + shadow space
    mov [image_handle],rcx
    mov [system_table],rdx
    mov rax,[rdx+96]                ; SystemTable->BootServices
    mov [boot_services],rax

    call serial_init
    say k_plasm_banner

    ; 1. Open boot volume (LoadedImage -> DeviceHandle -> SimpleFileSystem -> OpenVolume)
    mov rdi,[image_handle]
    lea rsi,[loaded_image_guid]
    lea rdx,[loaded_image]
    boot_call 152                   ; HandleProtocol
    checked

    mov rax,[loaded_image]
    mov rdi,[rax+24]                ; DeviceHandle
    lea rsi,[simple_fs_guid]
    lea rdx,[simple_fs]
    boot_call 152                   ; HandleProtocol
    checked

    mov rdi,[simple_fs]
    lea rsi,[volume]
    mov rax,[rdi+8]                 ; OpenVolume
    call efi_call
    checked

    ; 2. Discover ACPI (PM timer, PM1a S5, PCIe ECAM) and AMD PCIe BARs
    call acpi_discover
    call pci_discover_amd

    ; 3. Load firmware bundle (::/AMDFW.DAT) + model weights pre-ExitBootServices
    call load_amdfw_bundle
%ifdef HAVE_QWEN4
    call amd_qwen4_load_shards_uefi
%endif

    ; 4. ExitBootServices (retry once if MapKey changed)
    mov r12d,4
.ebs_retry:
    mov qword [efi_mmap_sz],32768
    lea rdi,[efi_mmap_sz]
    lea rsi,[efi_mmap_buf]
    lea rdx,[efi_mmap_key]
    lea rcx,[efi_desc_sz]
    lea r8,[efi_desc_ver]
    boot_call 56                    ; GetMemoryMap
    checked

    mov rdi,[image_handle]
    mov rsi,[efi_mmap_key]
    boot_call 232                   ; ExitBootServices
    test rax,rax
    jns .ebs_ok
    dec r12d
    jnz .ebs_retry
    jmp efi_fatal

.ebs_ok:
    ; 5. Take over CPU: GDT, IDT, SSE/AVX/AVX-512, PAT WC on BAR0, 4-level identity PT + private 64 KiB stack
    call runtime_init_cpu_and_paging
    lea rsp,[rt_stack_top]
    and rsp,~15
    sub rsp,8                       ; align for SysV ABI call

%ifdef HAVE_SMP
    ; 5b. Wake all Zen 5 APs (up to 64 cores with AVX-512 XCR0=0xE7) for L3 CPU DFlash2 drafting
    call smp_init
    push rax
    say k_plasm_smp
    pop rax
    call putdec64
    say k_plasm_smp_end
%endif

    ; 6. Run AMD RDNA4 bring-up + inference pipeline:
    ;    gpu_probe -> amd_m1_init -> amd_m2_init -> amd_qwen4_run / amd_m3_run
    call gpu_probe

    ; 7. Clean ACPI S5 shutdown
    say k_plasm_done
    jmp acpi_shutdown

k_plasm_banner:
%ifdef HOTSWAP_TEST
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Live Kernel Hot-Swap Test ===',13,10,0
%elifdef QWEN4_EXL3_INT8_B16
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Qwen4-35B-A3B EXL3-INT8 + DFlash2 (B=16 Full-WMMA) ===',13,10,0
%elifdef QWEN4_EXL3_INT8
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Qwen4-35B-A3B EXL3-INT8 + DFlash2 (B=8) ===',13,10,0
%elifdef QWEN4_DFLASH2
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Qwen4-35B-A3B + DFlash2 (B=8) ===',13,10,0
%elifdef QWEN4_ENGINE
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Qwen4-35B-A3B ===',13,10,0
%else
    db 13,10,'=== Plasm (pl.asm) Bare-Metal RDNA4 (gfx1201) Qwen3-0.6B ===',13,10,0
%endif
k_plasm_done:
    db 'Plasm: inference complete, shutting down via ACPI S5.',13,10,0
%ifdef HAVE_SMP
k_plasm_smp:
    db 'Plasm SMP: ',0
k_plasm_smp_end:
    db ' Zen 5 cores online (AVX-512 XCR0=0xE7)',13,10,0
%endif

; Core clean-room UEFI & CPU runtime modules
%include "efi/console.inc"
%include "efi/runtime.inc"
%include "efi/pci_acpi.inc"
%ifdef HAVE_SMP
%include "efi/smp.inc"
%endif

; 100% original AMD RDNA4 (gfx1201) drivers
%include "drivers/amd_gfx12/pci_ids.inc"
%include "drivers/amd_gfx12/amd_gpuvm.asm"
%include "drivers/amd_gfx12/amd_probe.inc"
%include "drivers/amd_gfx12/amd_m1.inc"
%include "drivers/amd_gfx12/amd_m2.inc"
%ifdef HOTSWAP_TEST
%include "drivers/amd_gfx12/amd_hotswap.inc"
%elifdef QWEN4_EXL3_INT8_B16
%include "drivers/amd_gfx12/amd_qwen4_exl3_int8_b16.inc"
%elifdef QWEN4_EXL3_INT8
%include "drivers/amd_gfx12/amd_qwen4_exl3_int8.inc"
%elifdef QWEN4_DFLASH2
%include "drivers/amd_gfx12/amd_qwen4_dflash2.inc"
%elifdef QWEN4_ENGINE
%include "drivers/amd_gfx12/amd_qwen4.inc"
%else
%include "drivers/amd_gfx12/rdna4_decode_gfx12.inc"
%include "drivers/amd_gfx12/amd_m3.inc"
%endif

; Read-only constants + file end alignment + zero-initialized nobits BSS
%include "efi/state.inc"

; PE32+ computed section & image sizes (pure scalar arithmetic across sections)
_pe_raw_size    equ (_file_end - _text_start)
_pe_bss_size    equ (_bss_end - _bss_start)
_pe_virt_size   equ (_pe_raw_size + _pe_bss_size)
_pe_image_size  equ ((_pe_virt_size + 0xFFF) & ~0xFFF) + 0x1000
