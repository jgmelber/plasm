; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/tests/hotswap/kfd_hotswap_test.asm - live kernel hot-swap on an R9700
;
; Zero-libc, zero-ROCm static ELF: pure x86-64 NASM host (kfd.asm, kfd_hotswap.asm,
; hotswap_core.asm) and four AMDGPU-assembly kernels (k_hs_gen0..3.s) packed as
; sealed kernel bundles, each with the static-gate receipt the build wrote for it.
; Runs the shared sequence of hotswap/tests/hs_e2e.inc in ONE process on ONE
; /dev/kfd queue, once per code placement:
;
;   gtt    code in executable system memory          (every node)
;   vram   code in CPU-visible VRAM behind the BAR   (large-BAR nodes; writes pass the HDP)
;
; Usage: kfd_hotswap_test [swap-loop iterations, default 200] [rw | ro]
;        `rw` maps the code regions GPU-writable instead of read + execute only.
;        `ro` insists on read + execute only: no writable fallback where the kernel
;             refuses such a mapping (the placement then fails).
; Exit status: 0 = every check passed, 1 = a check failed, 2 = no GPU / setup failed.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "hotswap.inc"
%include "kfd_hotswap.inc"

%define HT_LOOPS_DEFAULT    200
%define HT_GOLD_BYTES       0x40000                 ; golden region: 256 KiB
%define HT_CELL_BYTES       0x4000                  ; staging cell: 16 KiB (image + 4 KiB guard)
%define HT_CELLS            61                      ; prime: reuse of a cell does not line up with the generations
%define HT_STAGE_BYTES      (HT_CELLS * HT_CELL_BYTES)
%define HT_DATA_BYTES       0x10000                 ; kernarg page + output buffer
%define HT_MODE_RW          1                       ; second argument `rw`
%define HT_MODE_RO          2                       ; second argument `ro`

extern kfd_init
extern kfd_alloc
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern kfd_large_bar
extern kfd_hdp_ptr
extern kfd_hs_open
extern hs_golden
extern hs_seal
extern hs_stage
extern hs_commit
extern hs_rollback
extern hs_rollback_all
extern hs_release
extern hs_enqueue
extern hs_sync
extern hs_image_crc

section .rodata
align 64
ht_gen0:
    incbin "build/k_hs_gen0.kbn"
ht_gen0_end:
align 64
ht_gen1:
    incbin "build/k_hs_gen1.kbn"
ht_gen1_end:
align 64
ht_gen2:
    incbin "build/k_hs_gen2.kbn"
ht_gen2_end:
align 64
ht_gen3:
    incbin "build/k_hs_gen3.kbn"
ht_gen3_end:
; The receipts kbundle.py wrote when its static gate accepted each bundle. They are this
; program's own read-only data, beside the bundles and not inside them.
align 16
ht_rc0:
    incbin "build/k_hs_gen0.rcpt"
ht_rc1:
    incbin "build/k_hs_gen1.rcpt"
ht_rc2:
    incbin "build/k_hs_gen2.rcpt"
ht_rc3:
    incbin "build/k_hs_gen3.rcpt"
ht_rc_end:
%if (ht_rc_end - ht_rc0) != 4 * KR_BYTES
%error "kfd_hotswap_test.asm: a receipt file is not KR_BYTES long"
%endif

m_banner:       db 'HOTSWAP-GFX1201: live kernel hot-swap (pure x86-64 NASM host, AMDGPU assembly kernels, /dev/kfd PM4)',10,0
m_node:         db 'HOTSWAP-GFX1201: BAR ',0
m_bar_large:    db 'large (all VRAM CPU-visible)',0
m_bar_small:    db 'small',0
m_hdp:          db ', HDP flush page ',0
m_hdp_yes:      db 'mapped',10,0
m_hdp_no:       db 'not available',10,0
m_place_gtt:    db 'HOTSWAP-GFX1201: [gtt] code bundles in executable system memory',10,0
m_place_vram:   db 'HOTSWAP-GFX1201: [vram] code bundles in CPU-visible VRAM (host writes pass the HDP)',10,0
m_regions:      db '  code regions: golden ',0
m_stage:        db ' staging ',0
m_ro:           db ' (GPU access: read + execute)',10,0
m_rw:           db ' (GPU access: read + write + execute)',10,0
m_skip:         db '  SKIP  this placement does not exist here (it needs CPU-visible VRAM, i.e. a large BAR, and the HDP flush page)',10,0
m_init_fail:    db 'HOTSWAP-GFX1201 FAIL: kfd_init stage ',0
m_alloc_fail:   db 'HOTSWAP-GFX1201 FAIL: data buffer allocation',10,0
m_none_ran:     db 'HOTSWAP-GFX1201 FAIL: no placement could run',10,0
m_pass:         db '*** HOTSWAP-GFX1201 PASS: live hot-swap gen0 -> gen1 -> gen2 -> gen3 -> golden verified, placements run: ',0
m_fail:         db '*** HOTSWAP-GFX1201 FAIL: failed checks: ',0
m_stars:        db ' ***',10,0
m_0x:           db '0x',0
m_nl:           db 10,0

section .text
global hs_test_main
%ifdef KFD_SIM
; the device-model tests also drive the core directly, on this program's context and bundles
global ht_ctx, ht_open, ht_kernarg_cpu, ht_out_cpu
global ht_gen0, ht_gen1, ht_gen2, ht_gen3, ht_rc0, ht_rc1, ht_rc2, ht_rc3
%endif

%include "hs_e2e.inc"

; --- console and clock for hs_e2e.inc ---------------------------------------------
ht_puts:
    jmp kfd_print_str

ht_puthex:
    push rdi
    lea rdi,[m_0x]
    call kfd_print_str
    pop rdi
    jmp kfd_print_hex64

ht_putdec:
    lea rsi,[ht_dec+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .digit
    mov rdi,rsi
    jmp kfd_print_str

ht_now_ns:
    sub rsp,24
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_clock_gettime
    syscall
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    add rsp,24
    ret

; ht_open(rdi=ctx, esi=placement) -> rax: code regions of that placement + hs_init.
; 0 ok, < 0 failed, 1 = no such placement here: code in VRAM needs CPU-visible VRAM
; (large BAR) and the HDP flush page.
ht_open:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    lea r12,[ht_kho]
    mov [r12+KHO_PLACEMENT],esi
    mov dword [r12+KHO_NSLOTS],HS_SLOT_CAP
    mov qword [r12+KHO_GOLD_BYTES],HT_GOLD_BYTES
    mov qword [r12+KHO_STAGE_BYTES],HT_STAGE_BYTES
    mov qword [r12+KHO_CELL_BYTES],HT_CELL_BYTES
    mov eax,HS_POL_REQUIRE_VERIFIED
    mov ecx,HS_POL_REQUIRE_VERIFIED | HS_POL_REQUIRE_CODE_RO
    cmp dword [ht_mode],HT_MODE_RO
    cmove eax,ecx
    mov [r12+KHO_POLICY],eax
    mov rax,KB_RULESET_HASH
    mov [r12+KHO_RULESET],rax
    xor eax,eax
    cmp dword [ht_mode],HT_MODE_RW
    sete al
    mov [r12+KHO_CODE_RW],eax
    mov rdi,rbx
    mov rsi,r12
    call kfd_hs_open
    test rax,rax
    jns .opened
    cmp rax,HS_E_BACKEND
    jne .out
    cmp dword [r12+KHO_PLACEMENT],KHO_VRAM
    jne .out                                ; system memory must always work
    cmp dword [kfd_large_bar],0
    je .no_placement
    cmp qword [kfd_hdp_ptr],0
    jne .out                                ; CPU-visible VRAM and a flush page: a real failure
.no_placement:
    mov eax,1
    jmp .out
.opened:
    lea rdi,[m_regions]
    call kfd_print_str
    mov rdi,[r12+KHO_GOLD_VA]
    call ht_puthex
    lea rdi,[m_stage]
    call kfd_print_str
    mov rdi,[r12+KHO_STAGE_VA]
    call ht_puthex
    lea rdi,[m_ro]
    lea rax,[m_rw]
    test dword [rbx+HSX_CAPS],HSB_CAP_CODE_RO   ; what the context reports is what was obtained
    cmovz rdi,rax
    call kfd_print_str
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; hs_test_main(edi = swap-loop iterations, 0 = default; esi = 0 | HT_MODE_RW | HT_MODE_RO)
;   -> eax = exit status
; ----------------------------------------------------------------------------
hs_test_main:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov [ht_mode],esi
    test r12d,r12d
    jnz .have_loops
    mov r12d,HT_LOOPS_DEFAULT
.have_loops:
    lea rdi,[m_banner]
    call kfd_print_str

    call kfd_init
    test rax,rax
    js .init_failed

    lea rdi,[m_node]
    call kfd_print_str
    lea rdi,[m_bar_large]
    lea rax,[m_bar_small]
    cmp dword [kfd_large_bar],0
    cmove rdi,rax
    call kfd_print_str
    lea rdi,[m_hdp]
    call kfd_print_str
    lea rdi,[m_hdp_yes]
    lea rax,[m_hdp_no]
    cmp qword [kfd_hdp_ptr],0
    cmove rdi,rax
    call kfd_print_str

    ; kernarg + output: coherent system memory the GPU may write but not execute
    mov rdi,HT_DATA_BYTES
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .alloc_failed
    mov [ht_kernarg_cpu],rax
    mov [ht_kernarg_gpu],rax
    add rax,4096
    mov [ht_out_cpu],rax
    mov [ht_out_gpu],rax

    xor r13d,r13d                           ; failed checks
    xor r14d,r14d                           ; placements run
    xor r15d,r15d                           ; placement
.placement:
    lea rdi,[m_place_gtt]
    lea rax,[m_place_vram]
    cmp r15d,KHO_GTT
    cmovne rdi,rax
    call kfd_print_str
    mov edi,r15d
    mov esi,r12d
    call ht_run
    cmp eax,-1
    jne .ran
    lea rdi,[m_skip]
    call kfd_print_str
    jmp .next
.ran:
    add r13d,eax
    inc r14d
.next:
    inc r15d
    cmp r15d,KHO_VRAM
    jbe .placement

    call kfd_fini
    test r14d,r14d
    jz .none_ran
    test r13d,r13d
    jnz .failed
    lea rdi,[m_pass]
    call kfd_print_str
    mov edi,r14d
    call ht_putdec
    lea rdi,[m_stars]
    call kfd_print_str
    xor eax,eax
    jmp .out
.failed:
    lea rdi,[m_fail]
    call kfd_print_str
    mov edi,r13d
    call ht_putdec
    lea rdi,[m_stars]
    call kfd_print_str
    mov eax,1
    jmp .out
.none_ran:
    lea rdi,[m_none_ran]
    call kfd_print_str
    mov eax,2
    jmp .out
.alloc_failed:
    lea rdi,[m_alloc_fail]
    call kfd_print_str
    call kfd_fini
    mov eax,2
    jmp .out
.init_failed:
    mov rbx,rax
    lea rdi,[m_init_fail]
    call kfd_print_str
    mov rdi,rbx
    call ht_puthex
    lea rdi,[m_nl]
    call kfd_print_str
    mov eax,2
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifndef KFD_SIM
; ----------------------------------------------------------------------------
; Process entry: argv[1] = swap-loop iterations (optional), argv[2] = `rw` or `ro` (optional)
; ----------------------------------------------------------------------------
global _start
_start:
    xor edi,edi
    xor esi,esi
    mov rcx,[rsp]                           ; argc
    cmp rcx,2
    jb .run
    mov rdx,[rsp+16]                        ; argv[1]
.digit:
    movzx eax,byte [rdx]
    sub eax,'0'
    cmp eax,9
    ja .mode
    imul edi,edi,10
    add edi,eax
    inc rdx
    jmp .digit
.mode:
    cmp rcx,3
    jb .run
    mov rdx,[rsp+24]                        ; argv[2]
    cmp word [rdx],'rw'
    jne .not_rw
    mov esi,HT_MODE_RW
    jmp .run
.not_rw:
    cmp word [rdx],'ro'
    jne .run
    mov esi,HT_MODE_RO
.run:
    and rsp,-16
    call hs_test_main
    mov edi,eax
    mov eax,SYS_exit
    syscall
%endif

section .bss align=64
    HT_BSS
ht_kho:         resb KHO_BYTES
ht_mode:        resd 1
ht_dec:         resb 32
