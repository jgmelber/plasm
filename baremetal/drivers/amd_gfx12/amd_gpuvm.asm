; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/amd_gpuvm.asm - AMD GFX12 (RDNA4) 4-Level GPUVM & GART
;
; Pure-NASM 4-level page-table builder (PDB2 -> PDB1 -> PDB0 -> PTB) matching
; Linux drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h and gmc_v12_0.c encodings:
;   - 2 MiB VRAM/sysmem huge pages in PDB0 (AMDGPU_PDE_PTE_GFX12 + FRAG(9))
;   - 4 KiB VRAM/sysmem pages in PTB
;   - 1-level flat GART table helper (VMID0, 512 MiB = 128K x 4 KiB pages)
;
; Can be %included directly in bare-metal BOOTX64.EFI (-DGUEST) or assembled
; as standalone ELF64 (-f elf64) for offline unit testing.
; ============================================================================

%ifndef GUEST
bits 64
default rel
section .text
%macro amd_api 1
global %1:function
%1:
%endmacro
%else
%macro amd_api 1
%1:
%endmacro
%endif

; AMD GFX12 PTE / PDE bit definitions (drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h)
%define AMD_PTE_VALID               (1 << 0)
%define AMD_PTE_SYSTEM              (1 << 1)
%define AMD_PTE_SNOOPED             (1 << 2)
%define AMD_PTE_TMZ                 (1 << 3)
%define AMD_PTE_EXECUTABLE          (1 << 4)
%define AMD_PTE_READABLE            (1 << 5)
%define AMD_PTE_WRITEABLE           (1 << 6)
%define AMD_PTE_FRAG_SHIFT          7
%define AMD_PTE_MTYPE_GFX12_SHIFT   54
%define AMD_PTE_PRT_GFX12           (1 << 56)
%define AMD_PDE_BFS_GFX12_SHIFT     58
%define AMD_PDE_PTE_GFX12           (1 << 63)   ; AMDGPU_PTE_IS_PTE

%define AMD_MTYPE_NC                0
%define AMD_MTYPE_WC                1
%define AMD_MTYPE_CC                2
%define AMD_MTYPE_UC                3

%define AMD_PA_MASK                 0x0000FFFFFFFFF000

; Context descriptor (6 qwords, mirroring gmmu_v2.asm):
;   +0  cpu_base        CPU pointer to page-table arena
;   +8  dma_base        GPU/physical base address of arena (4 KiB aligned)
;   +16 capacity_pages  max 4 KiB pages in arena (>= 1)
;   +24 used_pages      allocated pages (page 0 is PDB2 root)
;   +32 table_aperture  0 = VRAM, 1 = coherent system memory
;   +40 flags           bit 0: emit AMDGPU_PDE_BFS_GFX12(9) on PDB1 PDEs

amd_api amd_gpuvm_init
    cmp qword [rdi+32],1
    ja .bad
    mov r8,[rdi+16]
    test r8,r8
    jz .bad
    mov rax,r8
    shr rax,36
    jnz .bad
    mov rdx,[rdi+8]
    test edx,4095
    jnz .bad
    shl r8,12
    add rdx,r8
    jc .bad
    dec rdx
    shr rdx,48
    jnz .bad
    mov qword [rdi+24],1
    mov rdi,[rdi]
    xor eax,eax
    mov ecx,512
    rep stosq
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; amd_gpuvm_map(rdi=ctx, rsi=va, rdx=pa, ecx=leaf_shift (12 or 21),
;               r8d=aperture (0=VRAM, 1=sysmem), r9d=pte_ctrl) -> eax (1=ok)
;   pte_ctrl: bits[1:0]=mtype (0=NC,1=WC,2=CC,3=UC), bit[2]=executable
amd_api amd_gpuvm_map
    ; Validate 48-bit VA and PA
    mov rax,rsi
    shr rax,48
    jnz .bad
    mov rax,rdx
    shr rax,48
    jnz .bad
    ; Validate leaf_shift == 12 or 21
    cmp ecx,12
    je .chk_align
    cmp ecx,21
    jne .bad
.chk_align:
    mov eax,1
    shl eax,cl
    dec eax
    mov r10,rsi
    or r10,rdx
    test r10,rax
    jnz .bad
    cmp r8d,1
    ja .bad

    ; Build leaf PTE in r8 (preserving leaf_shift in r9d)
    mov rax,rdx
    mov r10,AMD_PA_MASK
    and rax,r10
    or rax,(AMD_PTE_VALID | AMD_PTE_READABLE | AMD_PTE_WRITEABLE)
    test r8d,r8d
    jz .pte_vram
    or rax,(AMD_PTE_SYSTEM | AMD_PTE_SNOOPED)
.pte_vram:
    test r9d,4                  ; executable bit
    jz .pte_noexec
    or rax,AMD_PTE_EXECUTABLE
.pte_noexec:
    mov r10d,r9d
    and r10d,3                  ; mtype [1:0]
    shl r10,AMD_PTE_MTYPE_GFX12_SHIFT
    or rax,r10
    ; GFX12: ALL leaf PTEs (4 KiB PTB and 2 MiB PDB0) set AMDGPU_PTE_IS_PTE (bit 63)
    mov r10,AMD_PDE_PTE_GFX12
    or rax,r10
    cmp ecx,21
    jne .pte_ready
    ; 2 MiB huge page leaf in PDB0: additionally set FRAG(9)
    or rax,(9 << AMD_PTE_FRAG_SHIFT)
.pte_ready:
    mov r8,rax                  ; r8 = encoded leaf PTE
    mov r9d,ecx                 ; r9d = leaf_shift (12 or 21)

    ; Walk PDB2 (shift 39) -> PDB1 (shift 30) -> PDB0 (shift 21) -> PTB (shift 12)
    mov r10,[rdi]               ; r10 = current table CPU ptr (PDB2)
    mov ecx,39
.level:
    mov rax,rsi
    shr rax,cl
    and eax,511
    lea r11,[r10+rax*8]         ; r11 = &table[idx]

    cmp ecx,r9d
    je .install_leaf

    ; Need intermediate PDE pointing to child table
    mov rax,[r11]
    test rax,rax
    jnz .existing

    ; Preflight capacity for remaining missing levels
    mov edx,1
    cmp ecx,39
    jne .cnt_30
    mov edx,3                   ; PDB1 + PDB0 + PTB
    jmp .cnt_adj
.cnt_30:
    cmp ecx,30
    jne .cnt_adj
    mov edx,2                   ; PDB0 + PTB
.cnt_adj:
    cmp r9d,21
    jne .cnt_chk
    dec edx                     ; 2 MiB leaf needs no PTB
.cnt_chk:
    add rdx,[rdi+24]
    cmp rdx,[rdi+16]
    ja .bad

    ; Allocate & zero new 4 KiB child page table
    mov r10,[rdi+24]
    inc qword [rdi+24]
    shl r10,12
    mov rax,[rdi+8]
    add rax,r10                 ; rax = child table DMA PA
    add r10,[rdi]               ; r10 = child table CPU ptr
    push rcx
    push rdi
    push rax
    mov rdi,r10
    xor eax,eax
    mov ecx,512
    rep stosq
    pop rax
    pop rdi
    pop rcx

    ; Encode GFX12 PDE: child_pa | VALID | (SYSTEM|SNOOPED if sysmem tables)
    mov rdx,AMD_PA_MASK
    and rax,rdx
    or rax,AMD_PTE_VALID
    cmp qword [rdi+32],1
    jne .pde_vram
    or rax,(AMD_PTE_SYSTEM | AMD_PTE_SNOOPED)
.pde_vram:
    ; Optional BFS=9 on PDB1 PDEs when flags bit 0 is set
    cmp ecx,30
    jne .pde_store
    test byte [rdi+40],1
    jz .pde_store
    mov rdx,9
    shl rdx,AMD_PDE_BFS_GFX12_SHIFT
    or rax,rdx
.pde_store:
    mov [r11],rax
    jmp .descend

.existing:
    call amd_gpuvm_table
    jc .bad

.descend:
    sub ecx,9
    jmp .level

.install_leaf:
    cmp qword [r11],0
    jne .bad                    ; refuse silent overwrite
    mov [r11],r8
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Decode a PDE in rax into child table CPU pointer in r10. CF=1 on invalid.
amd_gpuvm_table:
    test al,AMD_PTE_VALID
    jz .bad
    bt rax,63                   ; reject if IS_PTE leaf
    jc .bad
    mov rdx,rax
    mov r10,AMD_PA_MASK
    and rdx,r10
    sub rdx,[rdi+8]
    jc .bad
    mov rax,rdx
    shr rax,12
    cmp rax,[rdi+24]
    jae .bad
    mov r10,[rdi]
    add r10,rdx
    clc
    ret
.bad:
    stc
    ret

; amd_gpuvm_walk(rdi=ctx, rsi=va, rdx=out[4]) -> eax (1=ok, 0=not mapped)
;   out[0] = physical address (PA)
;   out[1] = aperture (0=VRAM, 1=sysmem)
;   out[2] = leaf size in bytes (4096 or 2097152)
;   out[3] = raw leaf PTE qword
amd_api amd_gpuvm_walk
    mov rax,rsi
    shr rax,48
    jnz .bad
    mov r9,rdx
    mov r10,[rdi]
    mov ecx,39
.walk_dir:
    mov rax,rsi
    shr rax,cl
    and eax,511
    mov rax,[r10+rax*8]
    test al,AMD_PTE_VALID
    jz .bad
    cmp ecx,21
    je .chk_pdb0
    call amd_gpuvm_table
    jc .bad
    sub ecx,9
    jmp .walk_dir

.chk_pdb0:
    bt rax,63                   ; 2 MiB huge page leaf?
    jc .leaf_2m
    call amd_gpuvm_table
    jc .bad
    mov rax,rsi
    shr rax,12
    and eax,511
    mov rax,[r10+rax*8]
    test al,AMD_PTE_VALID
    jz .bad
    mov r8d,4096
    jmp .decode_leaf

.leaf_2m:
    mov r8d,2097152

.decode_leaf:
    mov [r9+24],rax             ; out[3] = raw PTE
    mov rdx,rax
    mov r10,AMD_PA_MASK
    and rdx,r10
    mov [r9+0],rdx              ; out[0] = PA
    xor edx,edx
    test al,AMD_PTE_SYSTEM
    setnz dl
    mov [r9+8],rdx              ; out[1] = aperture
    mov [r9+16],r8              ; out[2] = leaf bytes
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; amd_gart_fill(rdi=gart_pt_cpu, rsi=start_page_idx, rdx=sys_pa,
;               rcx=num_pages, r8d=mtype) -> eax (1=ok)
amd_api amd_gart_fill
    test rcx,rcx
    jz .ok
    test edx,4095
    jnz .bad
    mov rax,rdx
    mov r9,AMD_PA_MASK
    and rax,r9
    or rax,(AMD_PTE_VALID | AMD_PTE_SYSTEM | AMD_PTE_SNOOPED | AMD_PTE_READABLE | AMD_PTE_WRITEABLE | AMD_PTE_EXECUTABLE)
    mov r9d,r8d
    and r9d,3
    shl r9,AMD_PTE_MTYPE_GFX12_SHIFT
    or rax,r9
    mov r9,AMD_PDE_PTE_GFX12    ; GFX12 GART PTE sets AMDGPU_PTE_IS_PTE (bit 63)
    or rax,r9
    lea rdi,[rdi+rsi*8]
.lp:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec rcx
    jnz .lp
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
