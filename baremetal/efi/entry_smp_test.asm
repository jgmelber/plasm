; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/entry_smp_test.asm - Standalone 64-Core Bare-Metal UEFI SMP Test
;
; Assemble:
;   nasm -Wall -Werror -f bin -o build/BOOTX64_SMP_TEST.EFI efi/entry_smp_test.asm
;
; Verifies in pure-CPU QEMU OVMF (-enable-kvm -cpu host -smp 64 -m 4G):
;   1. ACPI MADT discovery finds all 63 APs (64 CPUs total)
;   2. Batched INIT-SIPI-SIPI brings up all 63 APs (smp_online_cnt == 64)
;   3. Every AP has AVX-512 enabled (XCR0 == 0xE7) and executes ZMM instruction
;   4. 1,000-iter smp_dispatch + 1,000-iter 2-level CCD smp_barrier() benchmark
;      measuring exact ns/dispatch and ns/barrier via RDTSC calibrated to PM timer
; ============================================================================

bits 64
default rel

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
    sub rsp,40
    mov [image_handle],rcx
    mov [system_table],rdx
    mov rax,[rdx+96]                ; SystemTable->BootServices
    mov [boot_services],rax

    call serial_init
    say k_smp_banner

    ; 1. Discover ACPI (PM timer, PM1a S5, ECAM) pre-ExitBootServices
    call acpi_discover

    ; 2. ExitBootServices (retry up to 4 times if MapKey changed)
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
    ; 3. Take over CPU (GDT, IDT, SSE/AVX, PAT, 4-level identity PT, 64 KiB stack)
    call runtime_init_cpu_and_paging
    lea rsp,[rt_stack_top]
    and rsp,~15
    sub rsp,8

    ; 4. Calibrate TSC frequency (MHz) over a 10-millisecond smp_delay_us window
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r12,rax
    mov edi,10000                   ; 10 milliseconds
    call smp_delay_us
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r12
    mov [tsc_ticks_10ms],rax

    say k_tsc_cal
    ; tsc_mhz = tsc_ticks_10ms / 10000
    xor edx,edx
    mov rcx,10000
    div rcx
    call putdec64
    say k_mhz_nl

    ; 5. Discover APs via ACPI MADT & wake all APs via INIT-SIPI-SIPI
    call smp_init
    mov r15d,eax                    ; r15d = smp_online_cnt

    say k_madt_info
    mov eax,[smp_ap_count]
    call putdec64
    say k_madt_x2
    mov eax,[smp_x2apic]
    call putdec64
    say k_madt_bsp
    mov eax,[smp_bsp_apic_id]
    call putdec64
    say k_madt_onl
    mov eax,r15d
    call putdec64
    call nl

    ; 6. Verify all online cores participate & every AP has AVX-512 (XCR0=0xE7)
    mov dword [test_seen_cnt],0
    lea rdi,[worker_check_avx512]
    xor esi,esi
    mov edx,r15d
    call smp_dispatch

    ; Tally APs with (XCR0 & 0xE7) == 0xE7
    xor ebx,ebx                     ; ap_avx512_ok count
    mov ecx,1                       ; start at AP worker_id = 1
    lea r12,[test_xcr0]
.chk_ap_lp:
    cmp ecx,r15d
    jae .chk_ap_done
    mov eax,[r12 + rcx*4]
    and eax,0xE7
    cmp eax,0xE7
    jne .chk_ap_next
    inc ebx
.chk_ap_next:
    inc ecx
    jmp .chk_ap_lp
.chk_ap_done:
    mov r14d,ebx                    ; r14d = APs with XCR0=0xE7

    say k_avx_info
    mov eax,r14d
    call putdec64
    say k_slash
    lea eax,[r15d-1]
    call putdec64
    say k_ap1_xcr0
    mov eax,[r12 + 4]
    call hex
    say k_seen
    mov eax,[test_seen_cnt]
    call putdec64
    call nl

    ; 7. Benchmark A: 1,000 iterations of smp_dispatch (wake + 2-level CCD barrier)
    ; Warm up 10 iterations
    mov ebx,10
.warm_disp:
    lea rdi,[worker_nop]
    xor esi,esi
    mov edx,r15d
    call smp_dispatch
    dec ebx
    jnz .warm_disp

    rdtsc
    shl rdx,32
    or rax,rdx
    mov r12,rax

    mov ebx,1000
.bench_disp:
    lea rdi,[worker_nop]
    xor esi,esi
    mov edx,r15d
    call smp_dispatch
    dec ebx
    jnz .bench_disp

    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r12                     ; rax = total ticks for 1000 dispatches
    mov r13,rax

    say k_disp_bench
    ; ns/dispatch = (ticks * 10000) / tsc_ticks_10ms  (the window is ten million ns; /1000 iters => *10000)
    mov rax,r13
    mov rcx,10000
    mul rcx
    div qword [tsc_ticks_10ms]
    call putdec64
    say k_ns_ticks
    mov rax,r13
    xor edx,edx
    mov rcx,1000
    div rcx
    call putdec64
    say k_ticks_nl

    ; 8. Benchmark B: 1,000 back-to-back 2-level CCD smp_barrier() inside 1 dispatch
    lea rdi,[worker_bar1000]
    xor esi,esi
    mov edx,r15d
    call smp_dispatch

    mov r13,[test_bar_ticks]
    say k_bar_bench
    mov rax,r13
    mov rcx,10000
    mul rcx
    div qword [tsc_ticks_10ms]
    call putdec64
    say k_ns_ticks
    mov rax,r13
    xor edx,edx
    mov rcx,1000
    div rcx
    call putdec64
    say k_ticks_nl

    ; 9. Final verdict: require 64 cores online, 63/63 APs with XCR0=0xE7, 64 seen
    cmp r15d,64
    jne .fail
    cmp r14d,63
    jne .fail
    cmp dword [test_seen_cnt],64
    jne .fail

    say k_pass
    jmp acpi_shutdown

.fail:
    say k_fail
    jmp acpi_shutdown

; ----------------------------------------------------------------------------
; Worker callbacks (SysV ABI: edi = worker_id, esi = n_workers, rdx = arg)
; ----------------------------------------------------------------------------
worker_check_avx512:
    push rbx
    push rcx
    push rdx
    mov ebx,edi
    xor ecx,ecx
    xgetbv                          ; eax = XCR0 low 32
    lea r8,[test_xcr0]
    mov [r8 + rbx*4],eax
    ; Execute an AVX-512 instruction if XCR0 has opmask+ZMM enabled (0xE7)
    mov edx,eax
    and edx,0xE7
    cmp edx,0xE7
    jne .no_zmm
    vpxord zmm0,zmm0,zmm0
.no_zmm:
    lock inc dword [test_seen_cnt]
    pop rdx
    pop rcx
    pop rbx
    ret

worker_nop:
    ret

worker_bar1000:
    push rbx
    push r12
    mov r12d,edi                    ; worker_id

    ; Sync all 64 cores before starting timer
    call smp_barrier

    test r12d,r12d
    jnz .ap_lp
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [test_bar_t0],rax
.ap_lp:
    mov ebx,1000
.lp:
    call smp_barrier
    dec ebx
    jnz .lp

    test r12d,r12d
    jnz .done
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[test_bar_t0]
    mov [test_bar_ticks],rax
.done:
    pop r12
    pop rbx
    ret

; Dummy PCI ID table for runtime.inc (no GPU in pure-CPU SMP test)
align 8, db 0
gpu_pci_id_table:
    dd 0

k_smp_banner:   db 13,10,'=== Plasm 64-Core Bare-Metal UEFI SMP Verification ===',13,10,0
k_tsc_cal:      db 'TSC calibrated: ',0
k_mhz_nl:       db ' MHz',13,10,0
k_madt_info:    db 'MADT APs=',0
k_madt_x2:      db ' x2apic=',0
k_madt_bsp:     db ' bsp_id=',0
k_madt_onl:     db ' online=',0
k_avx_info:     db 'AP AVX-512 (XCR0=0xE7): ',0
k_slash:        db '/',0
k_ap1_xcr0:     db ' ap1_xcr0=',0
k_seen:         db ' seen=',0
k_disp_bench:   db '1000x smp_dispatch (64c): ',0
k_bar_bench:    db '1000x 2-level CCD smp_barrier (64c): ',0
k_ns_ticks:     db ' ns/iter (',0
k_ticks_nl:     db ' ticks/iter)',13,10,0
k_pass:         db 'SMP 64-CORE TEST PASS',13,10,0
k_fail:         db 'SMP 64-CORE TEST FAIL',13,10,0

%include "efi/console.inc"
%include "efi/runtime.inc"
%include "efi/pci_acpi.inc"
%include "efi/smp.inc"

align 4096, db 0
_file_end:

; ============================================================================
; Minimal Zero-Initialized BSS (mirrors required runtime/acpi/smp symbols)
; ============================================================================
absolute _file_end
_bss_start:

image_handle:       resq 1
system_table:       resq 1
boot_services:      resq 1
protocol:           resq 1
efi_mmap_sz:        resq 1
efi_mmap_key:       resq 1
efi_desc_sz:        resq 1
efi_desc_ver:       resq 1
alignb 16
efi_mmap_buf:       resb 32768

acpi_ecam_base:     resq 1
timer_port:         resw 1
pm1a_cnt_port:      resw 1
pm1a_slp_typ:       resw 1
                    resw 1
pci_hnd_cnt:        resq 1
pci_hnd_buf:        resq 1
pci_bar_res:        resq 1
pci_cfg_bars:       resd 6
pci_tmp_id:         resd 1
pci_tmp_seg:        resq 1
pci_tmp_bus:        resq 1
pci_tmp_dev:        resq 1
pci_tmp_fn:         resq 1
pci_count:          resd 1
                    resd 1
gpu_ecam:           resq 1
alignb 64
pci_list:           resb 64 * 64
bar_lengths:        resb 64 * 64

alignb 16
rt_gdtr:            resb 16
rt_idtr:            resb 16
alignb 16
rt_stack:           resb 65536
rt_stack_top:
alignb 4096
rt_idt:             resb 256 * 16
rt_pml4_pa:         resq 1
rt_pt_next:         resq 1
alignb 4096
rt_pt_pool:         resb 513 * 4096

; SMP BSS from efi/smp.inc
smp_bss_reserve

; Test harness state
alignb 64
tsc_ticks_10ms:     resq 1
test_bar_t0:        resq 1
test_bar_ticks:     resq 1
test_seen_cnt:      resd 1
                    resd 1
alignb 64
test_xcr0:          resd SMP_MAX_WORKERS

alignb 4096
_bss_end:

_pe_raw_size    equ (_file_end - _text_start)
_pe_bss_size    equ (_bss_end - _bss_start)
_pe_virt_size   equ (_pe_raw_size + _pe_bss_size)
_pe_image_size  equ ((_pe_virt_size + 0xFFF) & ~0xFFF) + 0x1000
