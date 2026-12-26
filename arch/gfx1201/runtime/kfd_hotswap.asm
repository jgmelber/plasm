; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/runtime/kfd_hotswap.asm - Linux /dev/kfd backend of the hot-swap core
;
; Pure x86-64 NASM, zero libc. Plugs the gfx1201 direct-PM4 runtime (kfd.asm) into
; hotswap/hotswap_core.asm:
;
;   flush writes   sfence, and for code in VRAM the HDP flush (kfd_hdp_flush). Code in system
;                  memory does not pass the host data path: nothing else to do
;   drain          kfd_drain: RELEASE_MEM fence behind everything queued, unless a fence that
;                  arrived already covers everything written (then there is nothing to wait for)
;   sync           kfd_sync for the dispatch side, which also ends a batch that lost a dispatch
;                  (kfd_batch_reset) once the core has the failure to report
;   invalidate     kfd_pgm_cache_reset: forget the cached COMPUTE_PGM_* state
;   flush icache   kfd_cache_flush_next: the system-scope ACQUIRE_MEM is ordered in the ring in
;                  front of the next dispatch; no fence of its own
;   enqueue        kfd_enqueue_pgm with the published launch record: PGM_LO/HI and RSRC1/2/3
;                  are programmed from host memory, with the LDS size of the launch in RSRC2.
;                  The bundle in GPU-visible memory is not read on the dispatch path
;
; Design and measurements: docs/HOTSWAP.md, "Linux /dev/kfd" and "Latency".
;
; Capabilities. The descriptor states what this backend always provides: a direct PM4
; queue, RSRC3 from each image, the LDS size of each launch. It provisions no scratch
; memory (COMPUTE_TMPRING_SIZE stays 0), so images with a private segment are refused.
; Two more depend on what an open obtained and are passed to hs_init per context:
;   HSB_CAP_HDP       the HDP flush page is mapped (kfd_hdp_ptr)
;   HSB_CAP_CODE_RO   the code regions were allocated without GPU write permission
;
; Exports:
;   kfd_hs_backend                      backend descriptor (HSB_*)
;   kfd_hs_open(rdi=ctx, rsi=params) -> rax (0 ok, HS_E_BACKEND: no memory of that kind
;                                            (VRAM also needs the HDP flush page), or the
;                                            status of hs_init)
;       Allocates the golden region and the staging arena as ONE buffer, so that both
;       have the same access rights, and calls hs_init. params (KHO_*, kfd_hotswap.inc):
;       placement, slots, region sizes, policy; on return KHO_CODE_RO tells whether the
;       GPU can write to the code regions (the context's HSX_CAPS says the same).
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "hotswap.inc"
%include "kfd_hotswap.inc"

extern kfd_alloc
extern kfd_enqueue_pgm
extern kfd_sync
extern kfd_drain
extern kfd_batch_reset
extern kfd_hdp_flush
extern kfd_hdp_ptr
extern kfd_pgm_cache_reset
extern kfd_cache_flush_next
extern hs_init

%define KFD_HS_BCTX_HDP     1               ; backend context: host writes to the code regions pass the HDP

section .text
global kfd_hs_backend
global kfd_hs_open

align 16, db 0
kfd_hs_backend:
    dd HSB_ID_GFX1201_KFD_PM4
    dd HSB_CAP_RSRC3 | HSB_CAP_LDS_DYN
    dd KB_TGT_GFX1201
    dd KB_Q_PM4
    HSB_OP kfd_hs_backend, kfd_hs_flush_writes
    HSB_OP kfd_hs_backend, kfd_hs_drain
    HSB_OP kfd_hs_backend, kfd_hs_invalidate
    HSB_OP kfd_hs_backend, kfd_hs_flush_icache
    dq 0                                    ; rebind: this runtime bakes no command streams
    HSB_OP kfd_hs_backend, kfd_hs_enqueue
    HSB_OP kfd_hs_backend, kfd_hs_sync
    dq 0                                    ; protect: access rights are fixed when the region is allocated

; The core calls every operation with rsp + 8 aligned to 16 bytes. Most leave by a jump, so the
; runtime routine is entered in the same state; sync and enqueue call, and re-align for it.
; rdi = backend context: KFD_HS_BCTX_HDP when the code regions of this context are in VRAM. Only
; those writes pass the HDP (see docs/HOTSWAP.md, "Linux /dev/kfd").
kfd_hs_flush_writes:
    sfence
    test edi,KFD_HS_BCTX_HDP
    jnz kfd_hdp_flush
    ret

; drain (control plane): kfd_drain. It fails while its fence does not arrive and while the queue
; holds a batch that lost a dispatch, which it does not end (see docs/HOTSWAP.md, "Lost dispatches").
kfd_hs_drain:
    jmp kfd_drain

; sync (dispatch side, hs_sync). A failed kfd_sync is reported by the core to the caller of hs_sync
; (HS_E_DRAIN), who owns the batch; with that report the batch is over, so kfd_batch_reset hands
; the queue back (see docs/HOTSWAP.md, "Lost dispatches").
kfd_hs_sync:
    sub rsp,8
    call kfd_sync
    test rax,rax
    jns .out
    call kfd_batch_reset
    mov rax,-1
.out:
    add rsp,8
    ret

kfd_hs_invalidate:
    jmp kfd_pgm_cache_reset

; flush icache: called on a drained queue with admission closed, before the publication. An
; acquire ordered in front of the next dispatch satisfies it (see docs/HOTSWAP.md, hs_commit step 4).
kfd_hs_flush_icache:
    jmp kfd_cache_flush_next

; (rdi=backend ctx, rsi=launch record, rdx=kernarg, ecx=grid_x, r8d=lds_bytes, r9d=barrier)
;   -> rax = 0 queued, -1 nothing queued (as kfd_enqueue_pgm: no room in the ring, or a dispatch
;      of this batch was refused before and hs_sync has not ended the batch yet)
; The program record of the runtime is built on the stack from the launch record, which the core
; filled from the installed image and keeps in host memory: the code starts KB_CODE_OFF behind the
; bundle (hs_stage refuses any other entry offset), RSRC1/2/3 and the static LDS are the header's.
%define KFD_HS_ENQ_FRAME    (KFD_PGM_BYTES + 16)    ; record + padding: the call below is 16-byte aligned
%if (KFD_HS_ENQ_FRAME + 8) % 16 != 0
%error "kfd_hotswap.asm: the frame of kfd_hs_enqueue does not keep the stack aligned"
%endif
kfd_hs_enqueue:
    sub rsp,KFD_HS_ENQ_FRAME
    mov rax,[rsi+HSE_BUNDLE_VA]
    add rax,KB_CODE_OFF
    mov [rsp+KFD_PGM_CODE_VA],rax
    mov eax,[rsi+HSE_RSRC1]
    mov [rsp+KFD_PGM_RSRC1],eax
    mov eax,[rsi+HSE_RSRC2]
    mov [rsp+KFD_PGM_RSRC2],eax
    mov eax,[rsi+HSE_RSRC3]
    mov [rsp+KFD_PGM_RSRC3],eax
    mov eax,[rsi+HSE_LDS_BYTES]
    mov [rsp+KFD_PGM_LDS],eax
    mov eax,[rsi+HSE_WG_SIZE]
    mov rdi,rsp                             ; program record
    mov rsi,rdx                             ; kernarg
    mov edx,ecx                             ; grid_x
    mov ecx,eax                             ; block_x
    call kfd_enqueue_pgm                    ; r8d = lds_bytes, r9d = barrier
    add rsp,KFD_HS_ENQ_FRAME
    ret

; ----------------------------------------------------------------------------
; kfd_hs_open(rdi=ctx, rsi=params) -> rax
; ----------------------------------------------------------------------------
kfd_hs_open:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,HSI_BYTES
    mov rbx,rdi
    mov r12,rsi

    mov r13d,KFD_ALLOC_GTT_CODE_RO
    cmp dword [r12+KHO_PLACEMENT],KHO_GTT
    je .flags
    ; code written through the BAR is only safe to run after an HDP flush
    cmp qword [kfd_hdp_ptr],0
    je .no_memory
    mov r13d,KFD_ALLOC_VRAM_CODE_RO
.flags:
    mov dword [r12+KHO_CODE_RO],1
    cmp dword [r12+KHO_CODE_RW],0
    je .alloc
    mov dword [r12+KHO_CODE_RO],0
    or r13d,KFD_MEM_WRITABLE
.alloc:
    ; one buffer for both code regions: first without GPU write permission, then (kernels that
    ; refuse such a mapping) with it, unless the caller insists on read-only code
    mov r15,[r12+KHO_GOLD_BYTES]
    mov rax,r15
    or rax,[r12+KHO_STAGE_BYTES]
    test rax,4095
    jnz .no_memory                          ; both regions are whole pages
    mov rdi,r15
    add rdi,[r12+KHO_STAGE_BYTES]
    mov esi,r13d
    call kfd_alloc
    test rax,rax
    jnz .allocated
    test r13d,KFD_MEM_WRITABLE
    jnz .no_memory
    test dword [r12+KHO_POLICY],HS_POL_REQUIRE_CODE_RO
    jnz .no_memory
    mov dword [r12+KHO_CODE_RO],0
    or r13d,KFD_MEM_WRITABLE
    mov rdi,r15
    add rdi,[r12+KHO_STAGE_BYTES]
    mov esi,r13d
    call kfd_alloc
    test rax,rax
    jz .no_memory
.allocated:
    mov r14,rax                             ; golden region
    add r15,rax                             ; staging arena, right behind it
    mov [r12+KHO_GOLD_VA],r14
    mov [r12+KHO_STAGE_VA],r15

    lea rax,[kfd_hs_backend]
    mov [rsp+HSI_BACKEND],rax
    xor eax,eax
    mov ecx,KFD_HS_BCTX_HDP
    cmp dword [r12+KHO_PLACEMENT],KHO_GTT
    cmovne eax,ecx
    mov [rsp+HSI_BCTX],rax                  ; what the backend operations of this context need to know
    mov [rsp+HSI_GOLD_CPU],r14              ; KFD maps a public buffer at the same CPU and GPU address
    mov [rsp+HSI_GOLD_GPU],r14
    mov rax,[r12+KHO_GOLD_BYTES]
    mov [rsp+HSI_GOLD_BYTES],rax
    mov [rsp+HSI_STAGE_CPU],r15
    mov [rsp+HSI_STAGE_GPU],r15
    mov rax,[r12+KHO_STAGE_BYTES]
    mov [rsp+HSI_STAGE_BYTES],rax
    mov rax,[r12+KHO_CELL_BYTES]
    mov [rsp+HSI_CELL_BYTES],rax
    mov eax,[r12+KHO_NSLOTS]
    mov [rsp+HSI_NSLOTS],eax
    mov eax,[r12+KHO_POLICY]
    mov [rsp+HSI_POLICY],eax
    mov rax,[r12+KHO_RULESET]
    mov [rsp+HSI_RULESET],rax
    ; what this open obtained, beyond what the backend always provides
    xor eax,eax
    cmp qword [kfd_hdp_ptr],0
    je .no_hdp
    or eax,HSB_CAP_HDP
.no_hdp:
    cmp dword [r12+KHO_CODE_RO],0
    je .caps
    or eax,HSB_CAP_CODE_RO
.caps:
    mov [rsp+HSI_CAPS],eax
    mov dword [rsp+HSI_CAPS+4],0
    mov rdi,rbx
    mov rsi,rsp
    call hs_init
    jmp .out
.no_memory:
    mov rax,HS_E_BACKEND
.out:
    add rsp,HSI_BYTES
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
