; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; baremetal/efi/smp.inc - Clean-Room Bare-Metal x86-64 SMP Bring-Up & Barrier
;
; Plasm (pl.asm) - Standalone Bare-Metal UEFI Engine (Zen 5 9995WX / x86-64)
;
; Features:
;   1. ACPI MADT ('APIC') parser (supports both xAPIC Type 0 and x2APIC Type 9
;      + Type 5 LAPIC base override, up to 96 enabled Local APIC IDs, skips BSP)
;   2. 16-bit Real Mode -> 32-bit Protected Mode -> 64-bit Long Mode AP
;      trampoline copied to 0x8000 (< 1 MiB) with 3-page low-RAM bootstrap PT
;      (safe even when BSP's rt_pml4_pa is loaded above 4 GiB by OVMF!)
;   3. Full AP initialization: BSP CR3, GDTR, IDTR, SSE + AVX + AVX-512
;      (XCR0 = 0xE7 when supported, else 0x07), IA32_PAT, per-AP 16 KiB stack,
;      per-CPU GS_BASE worker_id, atomic smp_online_cnt, zero-jitter spin loop
;   4. Batched LAPIC INIT-SIPI-SIPI (xAPIC MMIO 0xFEE00300/310 or x2APIC MSR
;      0x830) waking up to 63 APs (64 cores total = Zen 5 L3 sweet spot)
;   5. 2-level hierarchical Zen 5 CCD spin-barrier (8-core CCD-local -> global)
;   6. Exports:
;        smp_madt_discover() -> eax = discovered AP count (excluding BSP)
;        smp_init()          -> eax = total online CPUs (BSP + woken APs)
;        smp_dispatch(rdi = fn_ptr, rsi = arg_ptr, edx = n_workers)
;        smp_parallel_for(rdi = fn_ptr, esi = n_workers, rdx = arg_ptr)
;        smp_barrier()       (uses [gs:0] worker_id)
;        smp_barrier_id(edi = worker_id)
;
; Worker callback ABI (SysV x86-64):
;   void worker_fn(uint32_t worker_id /*edi*/, uint32_t n_workers /*esi*/,
;                  void *arg /*rdx*/);
;
; Integration:
;   - %include "efi/smp.inc" in .text (after runtime.inc and pci_acpi.inc)
;   - Invoke `smp_bss_reserve` inside state.inc's `absolute _file_end` BSS
;
; 100% RIP-relative PIC in 64-bit code (zero [label + reg] addressing).
; ============================================================================

%define SMP_MAX_CPUS            96
%define SMP_MAX_WORKERS         64          ; 1 BSP + 63 APs (Zen 5 L3 sweet spot)
%define SMP_MAX_CCDS            8           ; 64 / 8 cores per Zen 5 CCD
%define SMP_AP_STACK_SIZE       16384       ; 16 KiB per AP
%define SMP_AP_STACK_SHIFT      14

; Low-RAM (< 1 MiB) trampoline & 3-page bootstrap identity PT physical addresses
%define SMP_TRAMP_PA            0x8000      ; SIPI vector = 0x08 (0x08 << 12)
%define SMP_SIPI_VEC            0x08
%define SMP_MB_BASE             0x8F00      ; 256-byte mailbox at end of 0x8000 page
%define SMP_MB_CR3              (SMP_MB_BASE + 0x00)    ; qword: BSP rt_pml4_pa
%define SMP_MB_ENTRY64          (SMP_MB_BASE + 0x08)    ; qword: &smp_ap_entry64
%define SMP_BOOT_PML4_PA        0x9000      ; 4 KiB bootstrap PML4 (identity 0..2 MiB)
%define SMP_BOOT_PDPT_PA        0xA000      ; 4 KiB bootstrap PDPT
%define SMP_BOOT_PD_PA          0xB000      ; 4 KiB bootstrap PD

; LAPIC / MSR constants
%define MSR_IA32_APIC_BASE      0x0000001B
%define MSR_IA32_PAT            0x00000277
%define MSR_IA32_X2APIC_APICID  0x00000802
%define MSR_IA32_X2APIC_ICR     0x00000830
%define MSR_IA32_EFER           0xC0000080
%define MSR_IA32_GS_BASE        0xC0000101

%define LAPIC_REG_ID            0x020
%define LAPIC_REG_ICR_LO        0x300
%define LAPIC_REG_ICR_HI        0x310
%define LAPIC_ICR_DELIV_BUSY    (1 << 12)
%define LAPIC_ICR_INIT          0x00004500  ; Delivery=INIT(5), Level=Assert(1), Trigger=Edge(0)
%define LAPIC_ICR_SIPI_BASE     0x00004600  ; Delivery=Startup(6), Level=Assert(1)

; ----------------------------------------------------------------------------
; BSS reservation macro (invoke inside state.inc's `absolute _file_end` block)
; Zero bytes emitted on disk; 64-byte cache-line padded to avoid false sharing.
; ----------------------------------------------------------------------------
%macro smp_bss_reserve 0
align 64, resb 1
smp_lapic_base:     resq 1          ; xAPIC MMIO base (default 0xFEE00000)
smp_bsp_apic_id:    resd 1          ; BSP Local APIC / x2APIC ID
smp_x2apic:         resd 1          ; 1 if x2APIC mode enabled, 0 if xAPIC MMIO
smp_ap_count:       resd 1          ; Number of APs discovered in MADT (excluding BSP)
smp_online_cnt:     resd 1          ; Total online CPUs (1 = BSP only, up to 64)
smp_ap_alloc_idx:   resd 1          ; Atomic worker index allocator (starts at 1)
                    resd 1
align 64, resb 1
smp_apic_ids:       resd SMP_MAX_CPUS   ; Discovered AP Local APIC IDs (up to 96)

; Dispatch state (read-mostly during parallel region, own cache line)
align 64, resb 1
smp_work_epoch:     resd 1          ; Monotonic dispatch epoch (APs spin on this)
smp_work_n_workers: resd 1          ; Active workers for current dispatch (1..64)
smp_work_n_ccds:    resd 1          ; Active CCDs = (n_workers + 7) >> 3
                    resd 1
smp_work_fn:        resq 1          ; Current worker callback pointer
smp_work_arg:       resq 1          ; Opaque arg pointer passed in rdx

; 2-level Zen 5 CCD spin-barrier state (each counter on its own 64B cache line)
align 64, resb 1
smp_glob_arr:       resd 1          ; Global CCD-leader arrival counter
                    resb 60
smp_bar_gen:        resd 1          ; Global monotonic barrier release generation
                    resb 60
smp_ccd_arr:        resb SMP_MAX_CCDS * 64  ; Per-CCD local arrival counters
smp_ccd_gen:        resb SMP_MAX_CCDS * 64  ; Per-CCD local release generations

; Per-CPU GS_BASE records (64 bytes each; dword [gs:0] = worker_id)
align 64, resb 1
smp_per_cpu:        resb SMP_MAX_WORKERS * 64

; Per-AP 16 KiB private stacks (64 * 16 KiB = 1 MiB, 4 KiB aligned)
align 4096, resb 1
ap_stacks:          resb SMP_MAX_WORKERS * SMP_AP_STACK_SIZE
%endmacro

; ----------------------------------------------------------------------------
; smp_delay_us(edi = microseconds) - Busy-wait using ACPI PM timer (3.579545 MHz)
; Falls back to calibrated pause loop if timer_port == 0.
; ----------------------------------------------------------------------------
smp_delay_us:
    push rbx
    push rcx
    push rdx
    mov eax,edi
    test eax,eax
    jz .done
    mov dx,[timer_port]
    test dx,dx
    jz .fallback
    ; ticks = (us * 3580 + 999) / 1000
    imul rax,rax,3580
    add rax,999
    xor edx,edx
    mov ecx,1000
    div rcx
    test rax,rax
    jnz .have_ticks
    mov eax,1
.have_ticks:
    mov rcx,rax                     ; total remaining PM timer ticks
    mov dx,[timer_port]
    in eax,dx
    and eax,0x00FFFFFF
    mov ebx,eax                     ; prev sample
.pm_lp:
    pause
    in eax,dx
    and eax,0x00FFFFFF
    mov r8d,eax
    sub r8d,ebx
    and r8d,0x00FFFFFF              ; 24-bit wrap-safe delta
    mov ebx,eax
    sub rcx,r8
    ja .pm_lp
    jmp .done
.fallback:
    mov ecx,edi
    shl rcx,7                       ; ~128 pause iterations per us fallback
.fb_lp:
    pause
    dec rcx
    jnz .fb_lp
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_detect_bsp_apic() - Detect xAPIC vs x2APIC mode, LAPIC base, BSP APIC ID
; ----------------------------------------------------------------------------
smp_detect_bsp_apic:
    push rbx
    push rcx
    push rdx

    mov ecx,MSR_IA32_APIC_BASE
    rdmsr
    shl rdx,32
    or rax,rdx
    mov rbx,rax
    and rax,~0xFFF                  ; physical LAPIC MMIO base (default 0xFEE00000)
    test rax,rax
    jnz .store_base
    mov eax,0xFEE00000
.store_base:
    mov [smp_lapic_base],rax

    test ebx,(1 << 10)              ; IA32_APIC_BASE.EXTD (x2APIC mode)?
    jz .mode_xapic

    mov dword [smp_x2apic],1
    mov ecx,MSR_IA32_X2APIC_APICID
    rdmsr
    mov [smp_bsp_apic_id],eax
    jmp .done

.mode_xapic:
    mov dword [smp_x2apic],0
    ; Read BSP APIC ID from CPUID.1:EBX[31:24] (safe before UC MMIO mapping!)
    mov eax,1
    cpuid
    shr ebx,24
    mov [smp_bsp_apic_id],ebx

.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_madt_discover() -> eax = number of enabled APs discovered (excluding BSP)
; Walks UEFI ConfigurationTable -> RSDP -> XSDT/RSDT -> 'APIC' (MADT).
; Collects up to SMP_MAX_CPUS (96) AP Local APIC IDs (Type 0 xAPIC & Type 9 x2APIC).
; ----------------------------------------------------------------------------
smp_madt_discover:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov dword [smp_ap_count],0
    call smp_detect_bsp_apic

    mov r12,[system_table]
    test r12,r12
    jz .done
    mov r13,[r12+104]               ; NumberOfTableEntries
    mov r14,[r12+112]               ; ConfigurationTable
    xor r15d,r15d                   ; RSDP ptr

    xor ebx,ebx
.cfg_lp:
    cmp rbx,r13
    jae .have_rsdp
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

    ; Check ACPI revision >= 2 and non-zero XsdtAddress
    cmp byte [r15+15],2
    jb .use_rsdt
    mov r12,[r15+24]                ; XsdtAddress
    test r12,r12
    jz .use_rsdt
    mov eax,[r12+4]                 ; Length
    cmp eax,36
    jbe .done
    sub eax,36
    shr eax,3                       ; 8-byte pointers
    mov r13d,eax
    lea r14,[r12+36]
    xor ebx,ebx
.xsdt_lp:
    cmp ebx,r13d
    jae .done
    mov rdi,[r14+rbx*8]
    test rdi,rdi
    jz .xsdt_next
    cmp dword [rdi],0x43495041      ; 'APIC' (MADT)
    je .parse_madt
.xsdt_next:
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
    shr eax,2                       ; 4-byte pointers
    mov r13d,eax
    lea r14,[r12+36]
    xor ebx,ebx
.rsdt_lp:
    cmp ebx,r13d
    jae .done
    mov edi,[r14+rbx*4]
    test rdi,rdi
    jz .rsdt_next
    cmp dword [rdi],0x43495041      ; 'APIC' (MADT)
    je .parse_madt
.rsdt_next:
    inc ebx
    jmp .rsdt_lp

.parse_madt:
    ; rdi = MADT SDT header ptr
    mov eax,[rdi+4]                 ; MADT total length
    cmp eax,44
    jbe .done
    ; Record 32-bit Local APIC address from MADT+36 if not already overridden
    mov edx,[rdi+36]
    test edx,edx
    jz .walk_madt
    mov [smp_lapic_base],rdx

.walk_madt:
    lea r12,[rdi+44]                ; current sub-record ptr
    lea r13,[rdi+rax]               ; end ptr
    lea r14,[smp_apic_ids]          ; output array (PIC!)
    mov r15d,[smp_bsp_apic_id]

.rec_lp:
    lea rax,[r12+2]
    cmp rax,r13
    ja .done
    movzx ecx,byte [r12+0]          ; entry type
    movzx edx,byte [r12+1]          ; entry length
    cmp edx,2
    jb .done                        ; malformed table guard
    lea rax,[r12+rdx]
    cmp rax,r13
    ja .done

    ; Type 0: Processor Local APIC (len >= 8)
    cmp ecx,0
    jne .chk_type5
    cmp edx,8
    jb .rec_next
    mov eax,[r12+4]                 ; Flags: bit 0=Enabled, bit 1=OnlineCapable
    test eax,3
    jz .rec_next
    movzx eax,byte [r12+3]          ; 8-bit APIC ID
    cmp eax,r15d                    ; skip BSP
    je .rec_next
    mov ebx,[smp_ap_count]
    cmp ebx,SMP_MAX_CPUS
    jae .rec_next
    mov [r14+rbx*4],eax
    inc ebx
    mov [smp_ap_count],ebx
    jmp .rec_next

.chk_type5:
    ; Type 5: Local APIC Address Override (len >= 12)
    cmp ecx,5
    jne .chk_type9
    cmp edx,12
    jb .rec_next
    mov rax,[r12+4]
    mov [smp_lapic_base],rax
    jmp .rec_next

.chk_type9:
    ; Type 9: Processor Local x2APIC (len >= 16)
    cmp ecx,9
    jne .rec_next
    cmp edx,16
    jb .rec_next
    mov eax,[r12+8]                 ; Flags: bit 0=Enabled, bit 1=OnlineCapable
    test eax,3
    jz .rec_next
    mov eax,[r12+4]                 ; 32-bit x2APIC ID
    cmp eax,r15d                    ; skip BSP
    je .rec_next
    mov ebx,[smp_ap_count]
    cmp ebx,SMP_MAX_CPUS
    jae .rec_next
    mov [r14+rbx*4],eax
    inc ebx
    mov [smp_ap_count],ebx

.rec_next:
    add r12,rdx
    jmp .rec_lp

.done:
    mov eax,[smp_ap_count]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_lapic_send_ipi(edi = target_apic_id, esi = icr_low)
; Sends an INIT or SIPI IPI via x2APIC MSR (0x830) or xAPIC MMIO (0x300/0x310).
; ----------------------------------------------------------------------------
smp_lapic_send_ipi:
    push rcx
    push rdx
    cmp dword [smp_x2apic],0
    je .xapic
    ; x2APIC: MSR 0x830 = (dest_apic_id << 32) | icr_low
    mov ecx,MSR_IA32_X2APIC_ICR
    mov eax,esi
    mov edx,edi
    wrmsr
    pop rdx
    pop rcx
    ret
.xapic:
    mov rdx,[smp_lapic_base]
.wait0:
    mov eax,[rdx+LAPIC_REG_ICR_LO]
    test eax,LAPIC_ICR_DELIV_BUSY
    jz .send
    pause
    jmp .wait0
.send:
    mov eax,edi
    shl eax,24
    mov [rdx+LAPIC_REG_ICR_HI],eax
    mov [rdx+LAPIC_REG_ICR_LO],esi
.wait1:
    mov eax,[rdx+LAPIC_REG_ICR_LO]
    test eax,LAPIC_ICR_DELIV_BUSY
    jz .done
    pause
    jmp .wait1
.done:
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; smp_init() -> eax = total online CPUs (BSP + woken APs, capped at 64)
; Must be called post-ExitBootServices after runtime_init_cpu_and_paging().
; ----------------------------------------------------------------------------
smp_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Initialize BSP per-CPU GS_BASE (worker_id = 0) and barrier state
    lea rdi,[smp_per_cpu]
    mov dword [rdi],0
    mov ecx,MSR_IA32_GS_BASE
    mov eax,edi
    mov rdx,rdi
    shr rdx,32
    wrmsr

    mov dword [smp_online_cnt],1
    mov dword [smp_ap_alloc_idx],1
    mov dword [smp_work_epoch],0
    mov dword [smp_work_n_workers],1
    mov dword [smp_work_n_ccds],1
    mov dword [smp_glob_arr],0
    mov dword [smp_bar_gen],0

    ; Zero per-CCD barrier lines
    lea rdi,[smp_ccd_arr]
    xor eax,eax
    mov ecx,(SMP_MAX_CCDS * 64) / 8
    rep stosq
    lea rdi,[smp_ccd_gen]
    mov ecx,(SMP_MAX_CCDS * 64) / 8
    rep stosq

    ; Discover enabled APs from ACPI MADT
    call smp_madt_discover
    test eax,eax
    jz .done

    ; Cap APs to SMP_MAX_WORKERS - 1 (63 APs + 1 BSP = 64 cores)
    mov r12d,eax
    cmp r12d,(SMP_MAX_WORKERS - 1)
    jbe .cnt_ok
    mov r12d,(SMP_MAX_WORKERS - 1)
.cnt_ok:

    ; Ensure xAPIC MMIO page is mapped UC (PAT3: flags = 0x9B) in BSP's CR3
    cmp dword [smp_x2apic],0
    jne .prep_tramp
    mov rdi,[smp_lapic_base]
    mov rsi,0x200000
    mov edx,0x9B
    call rt_map_2m_range
    mov rax,[rt_pml4_pa]
    mov cr3,rax

.prep_tramp:
    ; 1. Build 3-page low-RAM bootstrap identity PT at 0x9000..0xBFFF (maps 0..2 MiB)
    mov rdi,SMP_BOOT_PML4_PA
    xor eax,eax
    mov ecx,(3 * 4096) / 8
    rep stosq
    mov edi,SMP_BOOT_PML4_PA
    mov qword [rdi],(SMP_BOOT_PDPT_PA | 0x03)
    mov edi,SMP_BOOT_PDPT_PA
    mov qword [rdi],(SMP_BOOT_PD_PA   | 0x03)
    mov edi,SMP_BOOT_PD_PA
    mov qword [rdi],0x0000000000000083          ; 2 MiB huge page at 0x0

    ; 2. Copy 16->32->64 AP trampoline blob to physical 0x8000
    lea rsi,[smp_trampoline_start]
    mov edi,SMP_TRAMP_PA
    mov ecx,(smp_trampoline_end - smp_trampoline_start)
    rep movsb

    ; 3. Populate 64-bit mailbox at 0x8F00
    mov edi,SMP_MB_BASE
    mov rax,[rt_pml4_pa]
    mov [rdi+0],rax                             ; SMP_MB_CR3
    lea rax,[smp_ap_entry64]
    mov [rdi+8],rax                             ; SMP_MB_ENTRY64
    mfence

    ; 4. Batched INIT-SIPI-SIPI across r12d target APs (wakes 63 APs in ~11 ms)
    lea r13,[smp_apic_ids]

    ; Phase 4a: Send INIT IPI to all target APs
    xor ebx,ebx
.init_lp:
    cmp ebx,r12d
    jae .init_wait
    mov edi,[r13+rbx*4]
    mov esi,LAPIC_ICR_INIT
    call smp_lapic_send_ipi
    inc ebx
    jmp .init_lp
.init_wait:
    mov edi,10000                   ; 10 ms standard INIT-to-SIPI delay
    call smp_delay_us

    ; Phase 4b: Send first SIPI (vector 0x08 -> 0x8000) to all target APs
    xor ebx,ebx
.sipi1_lp:
    cmp ebx,r12d
    jae .sipi1_wait
    mov edi,[r13+rbx*4]
    mov esi,(LAPIC_ICR_SIPI_BASE | SMP_SIPI_VEC)
    call smp_lapic_send_ipi
    inc ebx
    jmp .sipi1_lp
.sipi1_wait:
    mov edi,200                     ; 200 us SIPI-to-SIPI delay
    call smp_delay_us

    ; Phase 4c: Send second SIPI (vector 0x08 -> 0x8000) to all target APs
    xor ebx,ebx
.sipi2_lp:
    cmp ebx,r12d
    jae .sipi2_wait
    mov edi,[r13+rbx*4]
    mov esi,(LAPIC_ICR_SIPI_BASE | SMP_SIPI_VEC)
    call smp_lapic_send_ipi
    inc ebx
    jmp .sipi2_lp
.sipi2_wait:
    mov edi,200
    call smp_delay_us

    ; 5. Wait up to 50 ms for all r12d APs to report online (target = r12d + 1)
    lea r14d,[r12d+1]
    mov r15d,500                    ; 500 * 100 us = 50 ms timeout
.wait_online:
    mov eax,[smp_online_cnt]
    cmp eax,r14d
    jae .done
    mov edi,100
    call smp_delay_us
    dec r15d
    jnz .wait_online

.done:
    mov eax,[smp_online_cnt]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_ap_entry64 - High-address 64-bit AP entry point (jumped to from 0x8000)
; 100% RIP-relative PIC.
; ----------------------------------------------------------------------------
smp_ap_entry64:
    cli

    ; 1. Atomically claim unique worker_id (1 .. SMP_MAX_WORKERS-1) BEFORE using stack!
    mov eax,1
    lock xadd [smp_ap_alloc_idx],eax
    cmp eax,SMP_MAX_WORKERS
    jb .idx_ok
.park_excess:
    cli
    hlt
    jmp .park_excess
.idx_ok:
    mov r12d,eax                    ; r12d = worker_id (preserved forever)

    ; 2. Set per-AP 16 KiB private stack: ap_stacks + (worker_id + 1) * 16384
    lea rsp,[ap_stacks]
    lea rdx,[r12+1]
    shl rdx,SMP_AP_STACK_SHIFT
    add rsp,rdx
    and rsp,~15

    ; 3. Load BSP's 64-bit GDT & reload CS=0x08, DS/ES/FS/GS/SS=0x10
    lgdt [rt_gdtr]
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

    ; 4. Load BSP's 64-bit IDT
    lidt [rt_idtr]

    ; 5. Enable SSE + AVX + AVX-512 (XCR0 = 0xE7 if AVX-512F present, else 0x07)
    mov rax,cr0
    and rax,~((1 << 2) | (1 << 3))  ; clear EM & TS
    or rax,(1 << 1)                 ; set MP
    mov cr0,rax

    mov rax,cr4
    or rax,(1 << 9) | (1 << 10)     ; OSFXSR | OSXMMEXCPT
    mov r8,rax
    mov eax,1
    cpuid
    test ecx,(1 << 26)              ; CPUID.1:ECX.XSAVE?
    jz .no_xsave
    or r8,(1 << 18)                 ; OSXSAVE
    mov cr4,r8

    ; Check CPUID.(EAX=7,ECX=0):EBX.AVX512F (bit 16)
    mov eax,7
    xor ecx,ecx
    cpuid
    mov r9d,0x07                    ; x87 | SSE | AVX
    test ebx,(1 << 16)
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
    mov cr4,r8

.pat_init:
    ; 6. Program IA32_PAT MSR (0x277) identically to BSP
    mov ecx,MSR_IA32_PAT
    mov eax,0x00070106
    mov edx,0x00070106
    wrmsr

    ; 7. Program per-CPU IA32_GS_BASE -> &smp_per_cpu[worker_id * 64]
    lea rdi,[smp_per_cpu]
    mov rax,r12
    shl rax,6
    add rdi,rax
    mov [rdi],r12d                  ; dword [gs:0] = worker_id
    mov ecx,MSR_IA32_GS_BASE
    mov eax,edi
    mov rdx,rdi
    shr rdx,32
    wrmsr

    ; 8. Capture current dispatch epoch & announce online
    mov r13d,[smp_work_epoch]
    lock inc dword [smp_online_cnt]

    ; 9. Zero-jitter spin-barrier worker loop
.worker_lp:
    mov eax,[smp_work_epoch]
    cmp eax,r13d
    jne .do_work
    pause
    jmp .worker_lp

.do_work:
    mov r13d,eax
    mov esi,[smp_work_n_workers]
    cmp r12d,esi
    jae .worker_lp                  ; not participating in this dispatch

    mov edi,r12d                    ; arg1: worker_id
    ; esi already holds n_workers     arg2: n_workers
    mov rdx,[smp_work_arg]          ; arg3: arg_ptr
    mov rax,[smp_work_fn]
    call rax

    ; Join 2-level Zen 5 CCD spin-barrier with BSP + active peers
    mov edi,r12d
    call smp_barrier_id
    jmp .worker_lp

; ----------------------------------------------------------------------------
; smp_barrier() - 2-level Zen 5 CCD spin-barrier (reads worker_id from [gs:0])
; smp_barrier_id(edi = worker_id) - Explicit worker_id entry point
;
; Level 1: 8 cores per CCD arrive on L3-local smp_ccd_arr[ccd_id * 64].
; Level 2: Only 1 leader per CCD arrives on global smp_glob_arr.
; Release: Last CCD leader increments smp_bar_gen; each CCD leader wakes its
;          local peers via smp_ccd_gen[ccd_id * 64].
; ----------------------------------------------------------------------------
smp_barrier:
    mov edi,[gs:0]
smp_barrier_id:
    push rbx
    push rcx
    push rdx
    push r8
    push r9
    push r10

    mov r8d,[smp_work_n_workers]
    cmp r8d,1
    jbe .done

    ; Target monotonic barrier generation = smp_bar_gen + 1
    ; (Comparing == target_gen is safe even when n_workers changes across dispatches!)
    mov r9d,[smp_bar_gen]
    inc r9d                         ; r9d = target_gen

    ; ccd_id = worker_id >> 3; ccd_off = ccd_id << 6
    mov ecx,edi
    shr ecx,3                       ; ecx = ccd_id (0..7)
    mov ebx,ecx
    shl ebx,6                       ; ebx = ccd_id * 64 (cache-line offset)

    ; ccd_size = min(8, n_workers - (ccd_id << 3))
    mov eax,ecx
    shl eax,3
    mov edx,r8d
    sub edx,eax
    cmp edx,8
    jbe .sz_ok
    mov edx,8
.sz_ok:                             ; edx = ccd_size (1..8)

    lea r10,[smp_ccd_arr]
    add r10,rbx                     ; r10 = &smp_ccd_arr[ccd_id]
    lea r11,[smp_ccd_gen]
    add r11,rbx                     ; r11 = &smp_ccd_gen[ccd_id]

    ; Level 1: CCD-local arrival
    mov eax,1
    lock xadd [r10],eax
    inc eax
    cmp eax,edx
    je .ccd_leader

    ; Non-leader spins on L3-local smp_ccd_gen[ccd_id] until == target_gen
.wait_local:
    pause
    mov eax,[r11]
    cmp eax,r9d
    jne .wait_local
    jmp .done

.ccd_leader:
    ; Reset CCD arrival counter before global phase (peers still spinning on r11)
    mov dword [r10],0

    ; Level 2: Global arrival across active CCD leaders
    mov edx,[smp_work_n_ccds]
    mov eax,1
    lock xadd [smp_glob_arr],eax
    inc eax
    cmp eax,edx
    je .global_last

    ; Non-last CCD leader spins on global smp_bar_gen until == target_gen
.wait_global:
    pause
    mov eax,[smp_bar_gen]
    cmp eax,r9d
    jne .wait_global
    jmp .release_ccd

.global_last:
    mov dword [smp_glob_arr],0
    mov [smp_bar_gen],r9d           ; release all waiting CCD leaders

.release_ccd:
    mov [r11],r9d                   ; release L3-local peers in this CCD

.done:
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_dispatch(rdi = fn_ptr, rsi = arg_ptr, edx = n_workers)
; Dispatches fn_ptr across min(n_workers, smp_online_cnt) workers (BSP = 0,
; APs = 1..n-1) and waits at the 2-level Zen 5 CCD spin-barrier.
; ----------------------------------------------------------------------------
smp_dispatch:
    push rbx
    push r12
    push r13

    mov r12,rdi                     ; fn_ptr
    mov r13,rsi                     ; arg_ptr

    ; Clamp n_workers to [1, smp_online_cnt]
    mov eax,[smp_online_cnt]
    test eax,eax
    jnz .have_online
    mov eax,1
.have_online:
    test edx,edx
    jnz .nz_req
    mov edx,eax                     ; 0 => use all online CPUs
.nz_req:
    cmp edx,eax
    jbe .n_ok
    mov edx,eax
.n_ok:
    mov ebx,edx                     ; ebx = actual n_workers

    cmp ebx,1
    ja .parallel

    ; Single-worker fast path: zero barrier overhead
    xor edi,edi                     ; worker_id = 0
    mov esi,1                       ; n_workers = 1
    mov rdx,r13                     ; arg_ptr
    call r12
    jmp .done

.parallel:
    mov [smp_work_fn],r12
    mov [smp_work_arg],r13
    mov [smp_work_n_workers],ebx
    lea eax,[ebx+7]
    shr eax,3
    mov [smp_work_n_ccds],eax

    ; Release APs (atomic lock inc provides full store-release ordering)
    lock inc dword [smp_work_epoch]

    ; BSP runs as worker_id = 0
    xor edi,edi
    mov esi,ebx
    mov rdx,r13
    call r12

    ; Synchronize with all active APs via 2-level CCD barrier
    xor edi,edi
    call smp_barrier_id

.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; smp_parallel_for(rdi = fn_ptr, esi = n_workers, rdx = arg_ptr)
; Convenience wrapper around smp_dispatch with (fn, n_workers, arg) argument order.
; ----------------------------------------------------------------------------
smp_parallel_for:
    mov eax,esi                     ; n_workers
    mov rsi,rdx                     ; arg_ptr -> arg2
    mov edx,eax                     ; n_workers -> arg3
    jmp smp_dispatch

; ============================================================================
; 16-bit Real Mode -> 32-bit Protected Mode -> 64-bit Long Mode AP Trampoline
; Copied verbatim to physical 0x8000 (SIPI vector 0x08). Zero relocations.
; ============================================================================
align 16, db 0
smp_trampoline_start:

bits 16
    cli
    cld
    xor ax,ax
    mov ds,ax
    mov es,ax
    mov ss,ax

    ; Load temporary flat GDT (base = 0x8000 + offset)
    lgdt [SMP_TRAMP_PA + (smp_tramp_gdtr - smp_trampoline_start)]

    ; Enter 32-bit Protected Mode (CR0.PE = 1)
    mov eax,cr0
    or al,1
    mov cr0,eax

    ; 32-bit far jump to 0x08:(0x8000 + smp_tramp_pm32)
    db 0x66, 0xEA
    dd SMP_TRAMP_PA + (smp_tramp_pm32 - smp_trampoline_start)
    dw 0x0008

bits 32
smp_tramp_pm32:
    mov ax,0x0010
    mov ds,ax
    mov es,ax
    mov fs,ax
    mov gs,ax
    mov ss,ax

    ; Enable PAE (CR4.PAE = bit 5) and PGE (CR4.PGE = bit 7)
    mov eax,cr4
    or eax,(1 << 5) | (1 << 7)
    mov cr4,eax

    ; Load low-RAM 3-page bootstrap PML4 at 0x9000 (always < 4 GiB!)
    mov eax,SMP_BOOT_PML4_PA
    mov cr3,eax

    ; Enable Long Mode (IA32_EFER.LME = bit 8)
    mov ecx,MSR_IA32_EFER
    rdmsr
    or eax,(1 << 8)
    wrmsr

    ; Enable Paging (CR0.PG = bit 31) -> activates IA-32e compatibility mode
    mov eax,cr0
    or eax,(1 << 31)
    mov cr0,eax

    ; Far jump to 64-bit Long Mode selector 0x18:(0x8000 + smp_tramp_lm64)
    db 0xEA
    dd SMP_TRAMP_PA + (smp_tramp_lm64 - smp_trampoline_start)
    dw 0x0018

bits 64
smp_tramp_lm64:
    ; Switch to BSP's full 64-bit identity CR3 (safe even if rt_pml4_pa >= 4 GiB!)
    mov eax,SMP_MB_CR3
    mov rax,[rax]
    mov cr3,rax

    ; Jump to high-address RIP-relative smp_ap_entry64
    mov eax,SMP_MB_ENTRY64
    mov rax,[rax]
    jmp rax

align 8, db 0
smp_tramp_gdt:
    dq 0x0000000000000000           ; 0x00: null
    dq 0x00CF9A000000FFFF           ; 0x08: 32-bit flat code
    dq 0x00CF92000000FFFF           ; 0x10: flat data
    dq 0x00AF9A000000FFFF           ; 0x18: 64-bit long-mode code
smp_tramp_gdt_end:

smp_tramp_gdtr:
    dw (smp_tramp_gdt_end - smp_tramp_gdt - 1)
    dd SMP_TRAMP_PA + (smp_tramp_gdt - smp_trampoline_start)

smp_trampoline_end:

; Restore 64-bit RIP-relative defaults for any subsequent included modules
bits 64
default rel
