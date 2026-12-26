; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/amd_probe.inc - M0-AMD Probe + Dynamic IP Base Table + MMIO
;
; Discovers AMD RDNA4 GPU via PCI ECAM, enables Bus Master + Memory Space,
; loads AMDFW.DAT pre-ExitBootServices, reads BAR5 MMIO (RCC_CONFIG_MEMSIZE),
; parses the AMD Binary IP Discovery table at top of VRAM (VRAM_END - 64 KiB)
; and saves segment base arrays for dynamic MMIO/SMN access, then invokes M1.
; ============================================================================

%define AMD_MM_INDEX                0x0000
%define AMD_MM_DATA                 0x0004
%define AMD_MM_INDEX_HI             0x0018
%define AMD_PCIE_INDEX2             0x0038      ; regBIF_BX0_PCIE_INDEX2 (0x000e * 4)
%define AMD_PCIE_DATA2              0x003c      ; regBIF_BX0_PCIE_DATA2  (0x000f * 4)
%define AMD_PCIE_INDEX2_HI          0x0044      ; regBIF_BX0_PCIE_INDEX2_HI (0x0011 * 4)
%define AMD_BAR5_MMIO_LIMIT         0x80000     ; 512 KiB direct BAR5 window
; NBIO RCC_CONFIG_MEMSIZE (dword 0x0de3 -> byte offset 0x378c in BAR5 MMIO)
%define AMD_RCC_CONFIG_MEMSIZE      0x378c

; AMD IP Discovery binary table constants (drivers/gpu/drm/amd/include/discovery.h)
%define AMD_IPD_VRAM_OFFSET         0x10000     ; 64 KiB below end of VRAM
%define AMD_IPD_BIN_SIG             0x28211407  ; BINARY_SIGNATURE
%define AMD_IPD_TBL_SIG             0x53445049  ; "IPDS" (DISCOVERY_TABLE_SIGNATURE)

; Selected HW_IDs of interest for M1/M2 bring-up
%define AMD_HWID_MP1                1           ; SMU
%define AMD_HWID_THM                3           ; Thermal
%define AMD_HWID_GC                 11          ; Graphics / Compute
%define AMD_HWID_MMHUB              34          ; MMHUB
%define AMD_HWID_OSSSYS             40          ; OSSSYS
%define AMD_HWID_SDMA0              42          ; SDMA0
%define AMD_HWID_DF                 46          ; Data Fabric
%define AMD_HWID_NBIF               108         ; NBIF / NBIO
%define AMD_HWID_MP0                255         ; PSP

; Internal IP slot indices in amd_ip_bases[slot * 8 + seg]
%define AMD_IP_GC                   0
%define AMD_IP_MP0                  1
%define AMD_IP_MP1                  2
%define AMD_IP_SDMA0                3
%define AMD_IP_MMHUB                4
%define AMD_IP_OSSSYS               5
%define AMD_IP_THM                  6
%define AMD_IP_DF                   7
%define AMD_IP_NBIO                 8

%define AMDFW_MAGIC                 0x46444D41  ; 'AMDF'

; ----------------------------------------------------------------------------
; load_amdfw_bundle() - Pre-ExitBootServices UEFI loader for ::/AMDFW.DAT
; Non-fatal if AMDFW.DAT is absent (allows M0-only boots to proceed).
; ----------------------------------------------------------------------------
load_amdfw_bundle:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [amd_fw_pa],0
    mov qword [amd_fw_size],0

    ; Open AMDFW.DAT on boot volume
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_amdfw_utf16]
    mov ecx,1                   ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]             ; Open
    call efi_call
    test rax,rax
    js .not_found

    ; Query file size via GetInfo
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]            ; GetInfo
    call efi_call
    test rax,rax
    js .close_fail

    mov r14,[file_info+8]       ; FileSize
    cmp r14,64
    jb .close_fail
    mov [amd_fw_size],r14

    ; Allocate UEFI loader data pages
    mov rdx,r14
    add rdx,4095
    shr rdx,12
    xor edi,edi                 ; AllocateAnyPages
    mov esi,2                   ; EfiLoaderData
    lea rcx,[amd_fw_pa]
    boot_call 40                ; AllocatePages
    test rax,rax
    js .close_fail

    ; Read file in <= 1 MiB chunks
    mov r15,[amd_fw_pa]
    lea r12,[r15+r14]           ; end pointer
.read_lp:
    mov rcx,r12
    sub rcx,r15
    jz .read_done
    mov eax,1048576
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]            ; Read
    call efi_call
    test rax,rax
    js .close_fail
    mov rax,[io_len]
    test rax,rax
    jz .close_fail
    add r15,rax
    jmp .read_lp

.read_done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]            ; Close
    call efi_call

    ; Verify header magic, size, and payload CRC32
    mov r13,[amd_fw_pa]
    cmp dword [r13+0],AMDFW_MAGIC
    jne .bad_hdr
    mov eax,[r13+12]            ; total_size
    cmp rax,r14
    jne .bad_hdr

    lea rsi,[r13+64]
    mov rcx,r14
    sub rcx,64
    call crc32
    cmp eax,[r13+16]            ; payload_crc
    jne .bad_crc

    say k_amdfw_ok
    mov rsi,r14
    lea rdi,[k_bytes]
    call amd_field_reg
    mov eax,[r13+8]
    movzx rsi,eax
    lea rdi,[k_amdfw_cnt]
    call amd_field_reg
    mov eax,[r13+16]
    movzx rsi,eax
    lea rdi,[k_crc]
    call amd_field_reg
    call nl
    jmp .try_model

.bad_crc:
    say k_amdfw_crc_err
    mov qword [amd_fw_pa],0
    mov qword [amd_fw_size],0
    jmp .try_model

.bad_hdr:
    say k_amdfw_hdr_err
    mov qword [amd_fw_pa],0
    mov qword [amd_fw_size],0
    jmp .try_model

.close_fail:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    mov qword [amd_fw_pa],0
    mov qword [amd_fw_size],0
    say k_amdfw_io_err
    jmp .try_model

.not_found:
    say k_amdfw_none

.try_model:
    ; Optionally load ::/MODEL.DAT (ASML v2) into payloads[0..1] for M3-AMD
    mov qword [payloads+0],0
    mov qword [payloads+8],0
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_model_utf16]
    mov ecx,1                   ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]             ; Open
    call efi_call
    test rax,rax
    js .ret

    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]            ; GetInfo
    call efi_call
    test rax,rax
    js .m_close_fail

    mov r14,[file_info+8]       ; FileSize
    cmp r14,128
    jb .m_close_fail
    mov [payloads+8],r14

    mov rdx,r14
    add rdx,4095
    shr rdx,12
    xor edi,edi                 ; AllocateAnyPages
    mov esi,2                   ; EfiLoaderData
    lea rcx,[payloads+0]
    boot_call 40                ; AllocatePages
    test rax,rax
    js .m_close_fail

    ; Read MODEL.DAT in 4 MiB chunks
    mov r15,[payloads+0]
    lea r12,[r15+r14]
.m_read_lp:
    mov rcx,r12
    sub rcx,r15
    jz .m_read_done
    mov eax,4194304
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]            ; Read
    call efi_call
    test rax,rax
    js .m_close_fail
    mov rax,[io_len]
    test rax,rax
    jz .m_close_fail
    add r15,rax
    jmp .m_read_lp

.m_read_done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]            ; Close
    call efi_call

    mov rdi,[payloads+0]
    mov rsi,[payloads+8]
    cmp dword [rdi],0x4c4d5341  ; 'ASML'
    jne .m_bad
    call check_model
    say k_model
    mov rsi,[payloads+8]
    lea rdi,[k_bytes]
    call amd_field_reg
    call nl
    jmp .ret

.m_close_fail:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
.m_bad:
    mov qword [payloads+0],0
    mov qword [payloads+8],0
    say k_model_err

.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Dynamic MMIO & SMN Register Access Helpers (BAR5 direct + MM_INDEX indirect)
; ----------------------------------------------------------------------------

; amd_rreg32(edi = dword_offset) -> eax
amd_rreg32:
    mov r10,[gpu_bar3]
    mov eax,edi
    shl rax,2                   ; byte offset
    cmp rax,AMD_BAR5_MMIO_LIMIT
    jae .indirect
    mov eax,[r10+rax]
    ret
.indirect:
    mov r11,rax
    and eax,0x7fffffff
    shr r11,31
    mov [r10+AMD_MM_INDEX],eax
    mov [r10+AMD_MM_INDEX_HI],r11d
    mov eax,[r10+AMD_MM_DATA]
    ret

; amd_wreg32(edi = dword_offset, esi = value)
amd_wreg32:
    mov r10,[gpu_bar3]
    mov eax,edi
    shl rax,2                   ; byte offset
    cmp rax,AMD_BAR5_MMIO_LIMIT
    jae .indirect
    mov [r10+rax],esi
    ret
.indirect:
    mov r11,rax
    and eax,0x7fffffff
    shr r11,31
    mov [r10+AMD_MM_INDEX],eax
    mov [r10+AMD_MM_INDEX_HI],r11d
    mov [r10+AMD_MM_DATA],esi
    ret

; amd_rreg32_ip(edi = ip_slot, esi = seg_idx, edx = reg_dword_off) -> eax
amd_rreg32_ip:
    shl edi,3
    add edi,esi
    lea r10,[amd_ip_bases]
    mov edi,[r10+rdi*4]
    add edi,edx
    jmp amd_rreg32

; amd_wreg32_ip(edi = ip_slot, esi = seg_idx, edx = reg_dword_off, ecx = value)
amd_wreg32_ip:
    shl edi,3
    add edi,esi
    lea r10,[amd_ip_bases]
    mov edi,[r10+rdi*4]
    add edi,edx
    mov esi,ecx
    jmp amd_wreg32

; amd_smn_rreg32(edi = smn_byte_addr) -> eax
amd_smn_rreg32:
    mov r10,[gpu_bar3]
    mov dword [r10+AMD_PCIE_INDEX2_HI],0
    mov [r10+AMD_PCIE_INDEX2],edi
    mov eax,[r10+AMD_PCIE_DATA2]
    ret

; amd_smn_wreg32(edi = smn_byte_addr, esi = value)
amd_smn_wreg32:
    mov r10,[gpu_bar3]
    mov dword [r10+AMD_PCIE_INDEX2_HI],0
    mov [r10+AMD_PCIE_INDEX2],edi
    mov [r10+AMD_PCIE_DATA2],esi
    ret

; Helper: map IP Discovery hw_id (eax) -> internal slot (0..8) or -1
amd_hwid_to_slot:
    cmp eax,AMD_HWID_GC
    je .gc
    cmp eax,AMD_HWID_MP0
    je .mp0
    cmp eax,AMD_HWID_MP1
    je .mp1
    cmp eax,AMD_HWID_SDMA0
    je .sdma0
    cmp eax,AMD_HWID_MMHUB
    je .mmhub
    cmp eax,AMD_HWID_OSSSYS
    je .osssys
    cmp eax,AMD_HWID_THM
    je .thm
    cmp eax,AMD_HWID_DF
    je .df
    cmp eax,AMD_HWID_NBIF
    je .nbio
    mov eax,-1
    ret
.gc:     mov eax,AMD_IP_GC
    ret
.mp0:    mov eax,AMD_IP_MP0
    ret
.mp1:    mov eax,AMD_IP_MP1
    ret
.sdma0:  mov eax,AMD_IP_SDMA0
    ret
.mmhub:  mov eax,AMD_IP_MMHUB
    ret
.osssys: mov eax,AMD_IP_OSSSYS
    ret
.thm:    mov eax,AMD_IP_THM
    ret
.df:     mov eax,AMD_IP_DF
    ret
.nbio:   mov eax,AMD_IP_NBIO
    ret

; Helper: print label rdi + hex qword rsi
amd_field_reg:
    push rsi
    call puts
    pop rax
    jmp hex

; Helper: print decimal u32 in eax (no leading zeros)
amd_print_dec:
    push rbx
    push rcx
    push rdx
    sub rsp,24
    mov rbx,rsp
    xor ecx,ecx
    test eax,eax
    jnz .div_lp
    mov byte [rbx],'0'
    inc ecx
    jmp .emit_lp
.div_lp:
    xor edx,edx
    mov r8d,10
    div r8d
    add dl,'0'
    mov [rbx+rcx],dl
    inc ecx
    test eax,eax
    jnz .div_lp
.emit_lp:
    dec ecx
    mov al,[rbx+rcx]
    call emit
    test ecx,ecx
    jnz .emit_lp
    add rsp,24
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; gpu_probe() - called automatically after ExitBootServices + via `gpu` cmd
; ----------------------------------------------------------------------------
gpu_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Clear dynamic IP base table
    lea rdi,[amd_ip_bases]
    xor eax,eax
    mov ecx,(16*8)/2
    rep stosq
    lea rdi,[amd_ip_present]
    xor eax,eax
    mov ecx,16
    rep stosb

    ; 1. Locate supported AMD GPU in pci_list via HAL gpu_match_pci_id
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov r14d,[pci_count]
    xor ebx,ebx
.find_gpu:
    cmp ebx,r14d
    jae .no_gpu
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jnz .found_gpu
    add r12,64
    add r13,64
    inc ebx
    jmp .find_gpu

.no_gpu:
    say k_amd_no_gpu
    jmp .done

.found_gpu:
    mov ecx,[r12+4]
    mov [gpu_pci_id],ecx
    lea rsi,[gpu_pci_id_table]
    mov edx,[rax+GPU_PCI_NAME_OFF]
    add rdx,rsi
    mov [gpu_name_ptr],rdx
    mov edx,[rax+GPU_PCI_ARCH_OFF]
    add rdx,rsi
    mov [gpu_arch_ptr],rdx
    mov edx,[rax+GPU_PCI_TDP_OFF]
    add rdx,rsi
    mov [gpu_tdp_ptr],rdx

    ; Save BAR0 (VRAM), BAR2 (Doorbell), BAR5 (MMIO) and BAR0 length
    mov rax,[r12+8]             ; BAR0
    mov [gpu_bar0],rax
    mov rax,[r13+8]             ; BAR0 size
    mov [m1_usable_fb],rax
    mov rax,[r12+24]            ; BAR2
    mov [gpu_bar1],rax          ; reuse slot for BAR2 Doorbell
    mov rax,[r12+48]            ; BAR5
    mov [gpu_bar3],rax          ; reuse slot for BAR5 MMIO

    say k_amd_found
    mov rdi,[gpu_name_ptr]
    call puts
    say k_amd_sp_lp
    mov rdi,[gpu_arch_ptr]
    call puts
    say k_amd_rp_nl

    mov rsi,[gpu_bar0]
    lea rdi,[k_amd_bar0]
    call amd_field_reg
    mov rsi,[m1_usable_fb]
    lea rdi,[k_amd_size]
    call amd_field_reg
    call nl

    mov rsi,[gpu_bar1]
    lea rdi,[k_amd_bar2]
    call amd_field_reg
    mov rsi,[gpu_bar3]
    lea rdi,[k_amd_bar5]
    call amd_field_reg
    call nl

    ; 2. Enable PCI Memory Space (bit 1) + Bus Master (bit 2) via ECAM
    mov r15,[gpu_ecam]
    test r15,r15
    jz .bar5_probe
    mov ax,[r15+4]
    or ax,0x0006
    mov [r15+4],ax
    movzx esi,word [r15+4]
    lea rdi,[k_amd_pci_cmd]
    call amd_field_reg
    call nl

.bar5_probe:
    mov r14,[gpu_bar3]          ; r14 = BAR5 MMIO base (UC)
    test r14,r14
    jz .done

    ; Read RCC_CONFIG_MEMSIZE (VRAM size in MiB)
    mov eax,[r14+AMD_RCC_CONFIG_MEMSIZE]
    movzx rsi,eax
    lea rdi,[k_amd_memsize]
    call amd_field_reg
    say k_amd_mib_nl

    ; Compute actual VRAM byte size: prefer RCC_CONFIG_MEMSIZE if non-zero & <= BAR0 size
    mov eax,[r14+AMD_RCC_CONFIG_MEMSIZE]
    test eax,eax
    jz .use_bar0_sz
    shl rax,20                  ; MiB -> bytes
    cmp rax,[m1_usable_fb]
    ja .use_bar0_sz
    mov r15,rax                 ; r15 = VRAM size in bytes
    jmp .vram_test
.use_bar0_sz:
    mov r15,[m1_usable_fb]

.vram_test:
    mov [amd_vram_size],r15
    ; 3. Direct BAR0 WC VRAM read/write/restore smoke test at offset 0x100000
    mov r12,[gpu_bar0]
    test r12,r12
    jz .done
    add r12,0x100000
    mov rbx,[r12]               ; save original qword
    mov rax,0x55AA4E4156493438  ; "84IVAN\xAA\x55"
    mov [r12],rax
    sfence
    mov rcx,[r12]
    mov [r12],rbx               ; restore original qword
    sfence
    cmp rcx,rax
    jne .vram_fail
    say k_amd_vram_ok
    jmp .ip_discovery
.vram_fail:
    mov rsi,rcx
    lea rdi,[k_amd_vram_fail]
    call amd_field_reg
    call nl
    jmp .done

.ip_discovery:
    ; 4. Parse AMD Binary IP Discovery table at BAR0 + VRAM_SIZE - 0x10000
    cmp r15,AMD_IPD_VRAM_OFFSET
    jb .done
    mov r12,[gpu_bar0]
    add r12,r15
    sub r12,AMD_IPD_VRAM_OFFSET ; r12 = binary_header*

    mov eax,[r12+0]             ; binary_signature
    movzx rsi,eax
    lea rdi,[k_amd_ipd_sig]
    call amd_field_reg
    call nl
    cmp dword [r12+0],AMD_IPD_BIN_SIG
    jne .ipd_bad

    ; table_list[0] (IP_DISCOVERY) offset at +12 (u16)
    movzx eax,word [r12+12]
    lea r13,[r12+rax]           ; r13 = ip_discovery_header*
    mov eax,[r13+0]             ; signature == "IPDS"
    cmp eax,AMD_IPD_TBL_SIG
    jne .ipd_bad

    movzx eax,word [r13+4]      ; version
    movzx rsi,eax
    lea rdi,[k_amd_ipd_ver]
    call amd_field_reg
    movzx eax,word [r13+12]     ; num_dies
    movzx rsi,eax
    lea rdi,[k_amd_ipd_dies]
    call amd_field_reg
    call nl

    ; die_info[0].die_offset at ip_discovery_header + 16 (u16), relative to binary_header
    movzx eax,word [r13+16]
    lea rbx,[r12+rax]           ; rbx = die_header*
    movzx ebp,word [rbx+2]      ; ebp = num_ips
    add rbx,4                   ; rbx = first ip_v4 record

.ip_loop:
    test ebp,ebp
    jz .ipd_done
    movzx eax,word [rbx+0]      ; hw_id
    movzx ecx,byte [rbx+3]      ; num_base_address

    call amd_hwid_to_slot
    cmp eax,-1
    je .next_ip

    ; Save segment bases for instance 0 into amd_ip_bases[slot * 8 + seg]
    cmp byte [rbx+2],0          ; instance_number == 0?
    jne .show_ip
    mov r8d,eax                 ; r8d = slot
    lea r9,[amd_ip_present]
    mov byte [r9+r8],1
    movzx edx,byte [rbx+4]      ; major
    shl edx,16
    movzx r10d,byte [rbx+5]     ; minor
    shl r10d,8
    or edx,r10d
    movzx r10d,byte [rbx+6]     ; rev
    or edx,r10d
    lea r9,[amd_ip_ver]
    mov [r9+r8*4],edx

    ; Copy up to 8 base_address dwords
    mov edx,ecx
    cmp edx,8
    jbe .seg_ok
    mov edx,8
.seg_ok:
    shl r8d,3                   ; slot * 8
    lea r9,[amd_ip_bases]
    lea r9,[r9+r8*4]
    xor r10d,r10d
.copy_seg:
    cmp r10d,edx
    jae .show_ip
    mov eax,[rbx+8+r10*4]
    mov [r9+r10*4],eax
    inc r10d
    jmp .copy_seg

.show_ip:
    push rcx
    say k_amd_ip_pfx
    movzx eax,word [rbx+0]
    call amd_print_dec
    say k_amd_ip_inst
    movzx eax,byte [rbx+2]
    call amd_print_dec
    say k_amd_ip_ver
    movzx eax,byte [rbx+4]      ; major
    call amd_print_dec
    mov al,'.'
    call emit
    movzx eax,byte [rbx+5]      ; minor
    call amd_print_dec
    mov al,'.'
    call emit
    movzx eax,byte [rbx+6]      ; revision
    call amd_print_dec
    pop rcx
    test ecx,ecx
    jz .show_ip_nl
    push rcx
    mov esi,[rbx+8]             ; base_address[0]
    lea rdi,[k_amd_ip_b0]
    call amd_field_reg
    pop rcx
    cmp ecx,2
    jb .show_ip_nl
    push rcx
    mov esi,[rbx+12]            ; base_address[1]
    lea rdi,[k_amd_ip_b1]
    call amd_field_reg
    pop rcx
.show_ip_nl:
    call nl

.next_ip:
    ; Advance past 8-byte ip_v4 header + num_base_address * 4
    lea rbx,[rbx+8+rcx*4]
    dec ebp
    jmp .ip_loop

.ipd_done:
    say k_amd_m0_pass
    ; Proceed directly into M1-AMD cold-boot bring-up
    call amd_m1_init
    jmp .done

.ipd_bad:
    say k_amd_ipd_fail

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 2, db 0
k_amdfw_utf16:   dw 'A','M','D','F','W','.','D','A','T',0
k_model_utf16:   dw 'M','O','D','E','L','.','D','A','T',0
k_model_err:     db 'MODEL.DAT UEFI load/header error',13,10,0
k_amdfw_ok:      db 'Loaded AMDFW.DAT',0
k_amdfw_cnt:     db ' entries=',0
k_amdfw_none:    db 'AMDFW.DAT not found on ESP (M0-only mode)',13,10,0
k_amdfw_io_err:  db 'AMDFW.DAT UEFI read error',13,10,0
k_amdfw_hdr_err: db 'AMDFW.DAT invalid header/size',13,10,0
k_amdfw_crc_err: db 'AMDFW.DAT CRC32 mismatch',13,10,0

k_amd_no_gpu:    db 'AMD GPU: not found in PCI scan',13,10,0
k_amd_found:     db 'AMD GPU: ',0
k_amd_sp_lp:     db ' [',0
k_amd_rp_nl:     db ']',13,10,0
k_amd_bar0:      db '  BAR0(VRAM)=',0
k_amd_size:      db ' size=',0
k_amd_bar2:      db '  BAR2(DB)  =',0
k_amd_bar5:      db ' BAR5(MMIO)=',0
k_amd_pci_cmd:   db '  PCI_CMD   =',0
k_amd_memsize:   db '  RCC_MEMSZ =',0
k_amd_mib_nl:    db ' MiB',13,10,0
k_amd_vram_ok:   db '  BAR0 WC VRAM R/W test: PASS',13,10,0
k_amd_vram_fail: db '  BAR0 WC VRAM R/W test: FAIL got=',0
k_amd_ipd_sig:   db '  IPD bin_sig=',0
k_amd_ipd_ver:   db '  IPD version=',0
k_amd_ipd_dies:  db ' num_dies=',0
k_amd_ipd_fail:  db '  IP Discovery table: INVALID SIGNATURE',13,10,0
k_amd_ip_pfx:    db '    IP hw_id=',0
k_amd_ip_inst:   db ' inst=',0
k_amd_ip_ver:    db ' v',0
k_amd_ip_b0:     db ' base0=',0
k_amd_ip_b1:     db ' base1=',0
k_amd_m0_pass:   db 'M0-AMD PROBE PASS',13,10,0
