; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; drivers/amd_gfx12/amd_hotswap.inc - bare-metal live kernel hot-swap (gfx1201)
; Pure x86-64 NASM, no OS. Plugs the direct MEC queue of amd_m2.inc into the
; hot-swap core (hotswap/hotswap_core.asm, built flat into this image) and runs
; the shared end-to-end sequence of hotswap/tests/hs_e2e.inc right after the M2
; bring-up (image BOOTX64_HOTSWAP.EFI, -DHOTSWAP_TEST).
;
; VRAM layout (offsets from BAR0; GPU address = M2_VA_BASE + offset), all in the
; 4 KiB-page window that amd_m2_setup_compute_gpuvm maps:
;
;   HSBM_GOLD_OFF    golden region   GPU: read + execute   immutable after hs_seal
;   HSBM_STAGE_OFF   staging arena   GPU: read + execute   one cell per staged image
;   HSBM_DATA_OFF    kernarg + out   GPU: read + write     never executable
;
; The CPU writes code through the BAR0 mapping. No page is both writable and
; executable for the GPU (amd_hs_protect), so a kernel, golden or candidate, cannot
; change any kernel, and rolling back to the golden table is one pointer store.
;
; Backend operations:
;   flush writes   sfence + HDP flush (amd_hdp_flush)
;   drain / sync   CS_PARTIAL_FLUSH + RELEASE_MEM fence, kick, wait (bounded). Both fail for a batch
;                  that lost a dispatch to a full ring; sync (the dispatch side) also ends that batch,
;                  once the ring is drained (amd_m2_batch_reset)
;   invalidate     forget which bundle / workgroup size the queue was programmed with
;   flush icache   system-scope ACQUIRE_MEM (HSBM_GCR_SYSTEM: instruction, L1, L2, metadata,
;                  vector and scalar data caches), ordered in the ring in front of the next
;                  dispatch: no packet and no fence of its own
;   enqueue        fresh PM4 from the published launch record: PGM_LO/HI, RSRC1/2/3 (the
;                  LDS size of the launch in RSRC2), USER_DATA, NUM_THREAD_X,
;                  DISPATCH_DIRECT. Nothing queued is edited; when the ring has no
;                  room (amd_m2_ring_append), nothing is queued and the call fails.
;   protect        clear the write (code) or execute (data) bit of the GPU PTEs, then
;                  invalidate the TLB; fails when the invalidate is not acknowledged
;
; Capabilities: a direct PM4 queue, RSRC3 from each image, the LDS size of each launch,
; an HDP flush, code regions without GPU write access. No scratch memory is provisioned
; (COMPUTE_TMPRING_SIZE stays 0), so the core refuses images with a private segment.
; ============================================================================

%ifdef HAVE_QWEN4
%error "amd_hotswap.inc: the hot-swap image is built without a Qwen4 engine (4 KiB page window)"
%endif

%define HS_FLAT
%include "hotswap_core.asm"

%define HSBM_GOLD_OFF       0x02000000              ; 256 KiB
%define HSBM_GOLD_BYTES     0x00040000
%define HSBM_STAGE_OFF      0x02100000              ; 61 cells of 16 KiB
%define HSBM_CELL_BYTES     0x00004000
%define HSBM_CELLS          61
%define HSBM_STAGE_BYTES    (HSBM_CELLS * HSBM_CELL_BYTES)
%define HSBM_DATA_OFF       0x02200000              ; kernarg page + output buffer
%define HSBM_DATA_BYTES     0x00010000
%define HSBM_WINDOW_LO      0x02000000              ; VRAM offsets mapped with 4 KiB PTEs (PTB pool)
%define HSBM_WINDOW_HI      0x62000000
%define HSBM_LOOPS          200                     ; swap-loop iterations
%define HSBM_SPIN           20000                   ; fence polls before falling back to one-millisecond sleeps
%define HSBM_TIMEOUT_MS     3000
%define HSBM_VRAM           1                       ; the one code placement on bare metal

%define HSBM_TLB_REQ        0x00F80001              ; GCVM_INVALIDATE_ENG0_REQ: VMID 0, legacy flush, L2 PTEs,
                                                    ; L2 PDE0..PDE2 and L1 PTEs
%define HSBM_TLB_SPIN       2000                    ; polls of the acknowledge bit before sleeping
%define HSBM_TLB_TIMEOUT_MS 100                     ; then one-millisecond sleeps (the bound: see docs/HOTSWAP.md, protect)

; ACQUIRE_MEM dword 7, GCR_CNTL: one bit per cache operation (Linux nvd.h, PACKET3_ACQUIRE_MEM_GCR_CNTL_*)
%define HSBM_GCR_GLI_INV_ALL (1 << 0)               ; [1:0] = 1: the whole instruction cache
%define HSBM_GCR_GLM_WB     (1 << 4)                ; metadata cache: write back
%define HSBM_GCR_GLM_INV    (1 << 5)                ;                 invalidate
%define HSBM_GCR_GLK_WB     (1 << 6)                ; scalar data cache: write back
%define HSBM_GCR_GLK_INV    (1 << 7)                ;                    invalidate
%define HSBM_GCR_GLV_INV    (1 << 8)                ; vector data cache: invalidate
%define HSBM_GCR_GL1_INV    (1 << 9)                ; L1: invalidate
%define HSBM_GCR_GL2_INV    (1 << 14)               ; L2: invalidate
%define HSBM_GCR_GL2_WB     (1 << 15)               ;     write back
%define HSBM_GCR_SEQ_FORWARD (1 << 16)              ; [17:16] = 1 (FORWARD): the operations are sequenced
; what the Linux gfx12 driver requests to make memory consistent (gfx_v12_0_emit_mem_sync): 0x0000C3B1
%define HSBM_GCR_MEM_SYNC   (HSBM_GCR_GL2_INV | HSBM_GCR_GL2_WB | HSBM_GCR_GLM_INV | HSBM_GCR_GLM_WB | \
                             HSBM_GCR_GL1_INV | HSBM_GCR_GLV_INV | HSBM_GCR_GLK_INV | HSBM_GCR_GLI_INV_ALL)
; system scope: every bit of that, plus forward sequencing and the scalar-cache write-back that the
; barriers of the gfx1201 runtimes have always carried. 0x0001C3F1
%define HSBM_GCR_SYSTEM     (HSBM_GCR_MEM_SYNC | HSBM_GCR_SEQ_FORWARD | HSBM_GCR_GLK_WB)
; agent scope, between dispatches of one batch: the data caches a kernel writes. 0x000101C0
%define HSBM_GCR_AGENT      (HSBM_GCR_SEQ_FORWARD | HSBM_GCR_GLV_INV | HSBM_GCR_GLK_INV | HSBM_GCR_GLK_WB)
; RELEASE_MEM dword 1: PM4_RELEASE_MEM_DW1 of arch/gfx1201/runtime/kfd_consts.inc, see there
; (event type 0x14, event index 5, bits 22 and 21, cache policy 3).
%define HSBM_FENCE_DW1      ((1 << 22) | (1 << 21) | (3 << 25) | (5 << 8) | 0x14)
%define HSBM_FENCE_DW2      0x40000000              ; DATA_SEL 2: write the 64-bit value; no interrupt
%if HSBM_GCR_MEM_SYNC != 0x0000C3B1 || HSBM_GCR_SYSTEM != 0x0001C3F1 || HSBM_GCR_AGENT != 0x000101C0
%error "amd_hotswap.inc: a GCR_CNTL mask is not the reviewed value"
%endif
%if HSBM_FENCE_DW1 != 0x06600514
%error "amd_hotswap.inc: RELEASE_MEM dword 1 is not the reviewed value"
%endif

%macro HSBM_BSS 0
alignb 64
    HT_BSS
hsbm_last_bundle:   resq 1                          ; bundle the queue was last programmed with (0 = none)
hsbm_tsc_per_ms:    resq 1
hsbm_queued:        resd 1                          ; packets queued since the last fence
hsbm_last_block:    resd 1
hsbm_last_lds:      resd 1
hsbm_ready:         resd 1
hsbm_result:        resd 1
hsbm_flush_next:    resd 1                          ; a system-scope acquire is owed to the next dispatch
%endmacro

%macro HSBM_DW 1
    mov dword [rbx + rbp*4], %1
    inc ebp
%endmacro

align 16, db 0
amd_hs_backend:
    dd HSB_ID_GFX1201_UEFI_PM4
    dd HSB_CAP_RSRC3 | HSB_CAP_HDP | HSB_CAP_CODE_RO | HSB_CAP_LDS_DYN
    dd KB_TGT_GFX1201
    dd KB_Q_PM4
    HSB_OP amd_hs_backend, amd_hs_flush_writes
    HSB_OP amd_hs_backend, amd_hs_drain
    HSB_OP amd_hs_backend, amd_hs_invalidate
    HSB_OP amd_hs_backend, amd_hs_flush_icache
    dq 0                                            ; rebind: this test bakes no indirect buffers
    HSB_OP amd_hs_backend, amd_hs_enqueue
    HSB_OP amd_hs_backend, amd_hs_sync
    HSB_OP amd_hs_backend, amd_hs_protect

amd_hs_flush_writes:
    sfence
    jmp amd_hdp_flush

amd_hs_invalidate:
    mov qword [hsbm_last_bundle],0
    mov dword [hsbm_last_block],0
    mov dword [hsbm_last_lds],-1
    ret

; ----------------------------------------------------------------------------
; amd_hs_drain() -> rax: the drain of the control plane. amd_hs_sync, except that it
; fails for a batch that lost a dispatch and leaves it for amd_hs_sync to end
; (see docs/HOTSWAP.md, "Lost packets").
; ----------------------------------------------------------------------------
amd_hs_drain:
    cmp dword [amd_m2_batch_err],0
    je amd_hs_sync
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; amd_hs_sync() -> rax (0 ok, -1 timeout, no room in the ring for the fence, or the
; batch lost a dispatch)
; Fences everything queued since the last fence and waits for it. With nothing
; queued the queue is already idle. With amd_m2_batch_err set it fails and, the core
; having the failure to report, ends that batch with amd_m2_batch_reset
; (see docs/HOTSWAP.md, "Lost packets").
; ----------------------------------------------------------------------------
amd_hs_sync:
    cmp dword [amd_m2_batch_err],0
    jne .lost
    cmp dword [hsbm_queued],0
    jne .fence
    xor eax,eax
    ret
.lost:
    sub rsp,8
    call amd_m2_batch_reset
    test eax,eax
    jnz .lost_out                                   ; packets of the batch are still unread
    mov dword [hsbm_queued],0
    call amd_hs_invalidate
.lost_out:
    add rsp,8
    mov rax,-1
    ret
.fence:
    push rbx
    push r12
    push r13
    mov r12,[amd_m2_fence_seq]
    inc r12
    mov [amd_m2_fence_seq],r12
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4],0xC0004600
    mov dword [rdi+1*4],0x80000407                  ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rdi+2*4],0xC0064900                  ; RELEASE_MEM: the gfx12 fence
    mov dword [rdi+3*4],HSBM_FENCE_DW1              ; end-of-pipe timestamp event, L2 write-back
    mov dword [rdi+4*4],HSBM_FENCE_DW2              ; 64-bit immediate to memory
    mov rax,[amd_fb_start]
    add rax,M2_VRAM_FENCE_OFF
    mov [rdi+5*4],eax
    shr rax,32
    mov [rdi+6*4],eax
    mov [rdi+7*4],r12d
    mov rax,r12
    shr rax,32
    mov [rdi+8*4],eax
    mov dword [rdi+9*4],0
    mov rsi,rdi
    mov ecx,10
    call amd_m2_submit
    test eax,eax
    jnz .timeout                                    ; no room in the ring: the fence was not queued

    mov rbx,[gpu_bar0]
    add rbx,M2_VRAM_FENCE_OFF
    mov ecx,HSBM_SPIN
.spin:
    cmp [rbx],r12
    jae .done
    pause
    dec ecx
    jnz .spin
    mov r13d,HSBM_TIMEOUT_MS
.sleep:
    cmp [rbx],r12
    jae .done
    mov edi,1
    call amd_delay_ms
    dec r13d
    jnz .sleep
.timeout:
    mov rax,-1
    jmp .out
.done:
    mov dword [hsbm_queued],0
    call amd_hs_invalidate                          ; drained: the next dispatch programs everything again
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_hs_flush_icache() -> rax (0): sets hsbm_flush_next, and amd_hs_enqueue puts the
; system-scope ACQUIRE_MEM in front of the next dispatch it queues. Nothing is queued
; and nothing is waited for here (the same rule as kfd_cache_flush_next: see
; docs/HOTSWAP.md, "Bare-metal UEFI").
; ----------------------------------------------------------------------------
amd_hs_flush_icache:
    mov dword [hsbm_flush_next],1
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; amd_hs_enqueue(rdi=ctx, rsi=launch record, rdx=kernarg, ecx=grid_x,
;                r8d=lds_bytes, r9d=barrier) -> rax (0, or -1: amd_m2_ring_append refused the packets)
; lds_bytes is the LDS of this launch: the image's static size, or what the launch asked for.
; ----------------------------------------------------------------------------
amd_hs_enqueue:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov r13,rdx
    mov r14d,ecx
    mov r15d,r8d
    lea rbx,[amd_m2_pkt_buf]
    xor ebp,ebp

    cmp dword [hsbm_queued],0
    je .first
    cmp dword [hsbm_flush_next],0
    jne .system                                     ; amd_hs_flush_icache: this dispatch waits for a system acquire
    test r9d,r9d
    jz .program
    HSBM_DW 0xC0004600
    HSBM_DW 0x80000407
    mov eax,HSBM_GCR_AGENT
    cmp r9d,HS_BAR_SYSTEM
    jne .acquire
    jmp .first
.system:
    HSBM_DW 0xC0004600
    HSBM_DW 0x80000407
.first:
    mov eax,HSBM_GCR_SYSTEM                         ; first dispatch after a fence: instruction cache included
    mov dword [hsbm_flush_next],0                   ; the acquire amd_hs_flush_icache ordered is this one
.acquire:
    HSBM_DW 0xC0065800
    HSBM_DW 0
    HSBM_DW 0xFFFFFFFF
    HSBM_DW 0x00FFFFFF
    HSBM_DW 0
    HSBM_DW 0
    HSBM_DW 10
    HSBM_DW eax

.program:
    mov rax,[r12+HSE_BUNDLE_VA]
    cmp rax,[hsbm_last_bundle]
    jne .new_kernel
    cmp r15d,[hsbm_last_lds]
    je .same_kernel
.new_kernel:
    mov [hsbm_last_bundle],rax
    mov [hsbm_last_lds],r15d
    add rax,KB_CODE_OFF
    shr rax,8
    HSBM_DW 0xC0027602
    HSBM_DW SH_COMPUTE_PGM_LO
    HSBM_DW eax
    shr rax,32
    HSBM_DW eax
    ; RSRC2: the image's value with the LDS size of this launch in LDS_SIZE (512-byte units)
    mov ecx,[r12+HSE_RSRC2]
    mov eax,r15d
    add eax,511
    shr eax,9
    and eax,0x1FF
    shl eax,15
    and ecx,~(0x1FF << 15)
    or ecx,eax
    mov eax,[r12+HSE_RSRC1]
    HSBM_DW 0xC0027602
    HSBM_DW SH_COMPUTE_PGM_RSRC1
    HSBM_DW eax
    HSBM_DW ecx
    mov eax,[r12+HSE_RSRC3]
    HSBM_DW 0xC0017602
    HSBM_DW SH_COMPUTE_PGM_RSRC3
    HSBM_DW eax
.same_kernel:
    HSBM_DW 0xC0027602
    HSBM_DW SH_COMPUTE_USER_DATA_0
    HSBM_DW r13d
    mov rax,r13
    shr rax,32
    HSBM_DW eax
    mov ecx,[r12+HSE_WG_SIZE]
    cmp ecx,[hsbm_last_block]
    je .dispatch
    mov [hsbm_last_block],ecx
    HSBM_DW 0xC0017602
    HSBM_DW SH_COMPUTE_NUM_THREAD_X
    HSBM_DW ecx
.dispatch:
    mov eax,r14d
    xor edx,edx
    div dword [r12+HSE_WG_SIZE]                     ; workgroups
    HSBM_DW 0xC0031502
    HSBM_DW eax
    HSBM_DW 1
    HSBM_DW 1
    HSBM_DW 0x00008005                              ; COMPUTE_SHADER_EN | FORCE_START | wave32
    mov rsi,rbx
    mov ecx,ebp
    call amd_m2_ring_append
    test eax,eax
    jnz .full
    inc dword [hsbm_queued]
    xor eax,eax
    jmp .out
.full:
    ; nothing was queued: the next dispatch programs everything again, behind a system acquire
    ; (the one this group may have carried is not in the ring)
    mov dword [hsbm_flush_next],1
    call amd_hs_invalidate
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_hs_sh_init() -> rax (0 ok, -1 ring full): compute state that no kernel owns, programmed once.
; COMPUTE_TMPRING_SIZE = 0: no scratch memory (the backend does not have HSB_CAP_SCRATCH).
; ----------------------------------------------------------------------------
amd_hs_sh_init:
    push rbx
    push rbp
    lea rbx,[amd_m2_pkt_buf]
    xor ebp,ebp
    HSBM_DW 0xC0017602
    HSBM_DW SH_COMPUTE_TMPRING_SIZE
    HSBM_DW 0
    HSBM_DW 0xC0037602
    HSBM_DW SH_COMPUTE_RESTART_X
    HSBM_DW 0
    HSBM_DW 0
    HSBM_DW 0
    HSBM_DW 0xC0017602
    HSBM_DW SH_COMPUTE_RESOURCE_LIMITS
    HSBM_DW 0
    HSBM_DW 0xC0087602
    HSBM_DW SH_COMPUTE_START_X
    HSBM_DW 0                                       ; START_X/Y/Z
    HSBM_DW 0
    HSBM_DW 0
    HSBM_DW 0                                       ; NUM_THREAD_X: set by every dispatch
    HSBM_DW 1                                       ; NUM_THREAD_Y/Z
    HSBM_DW 1
    HSBM_DW 0
    HSBM_DW 0
    mov rsi,rbx
    mov ecx,ebp
    call amd_m2_ring_append
    movsxd rbp,eax
    test eax,eax
    jnz .out
    inc dword [hsbm_queued]
.out:
    call amd_hs_invalidate
    mov rax,rbp
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_hs_tlb_flush() -> rax (0 acknowledged, -1 no acknowledge within HSBM_TLB_TIMEOUT_MS)
; Invalidates the VMID 0 TLB: same sequence as the GPUVM setup, with the request the
; Linux driver uses (every cached PTE and PDE level, not only the VMID), and it waits
; for the invalidate engine to acknowledge. Without the acknowledge the GPU may still
; translate through the old entries: the caller must not treat the new access rights
; as in effect.
; ----------------------------------------------------------------------------
amd_hs_tlb_flush:
    push rbx
    push r12
    sub rsp,8
    call amd_hdp_flush
    mov edi,REG_GCVM_INV_ENG0_RNG_LO
    mov esi,0xFFFFFFFF
    call amd_gc0_w
    mov edi,(REG_GCVM_INV_ENG0_RNG_LO + 1)
    mov esi,0x1F
    call amd_gc0_w
    mov edi,REG_GCVM_INV_ENG0_SEM
    mov esi,1
    call amd_gc0_w
    mov edi,REG_GCVM_INV_ENG0_REQ
    mov esi,HSBM_TLB_REQ
    call amd_gc0_w
    xor r12d,r12d                                   ; status: acknowledged
    mov ebx,HSBM_TLB_SPIN
.spin:
    mov edi,REG_GCVM_INV_ENG0_ACK
    call amd_gc0_r
    test eax,1
    jnz .release
    dec ebx
    jnz .spin
    mov ebx,HSBM_TLB_TIMEOUT_MS
.sleep:
    mov edi,1
    call amd_delay_ms
    mov edi,REG_GCVM_INV_ENG0_ACK
    call amd_gc0_r
    test eax,1
    jnz .release
    dec ebx
    jnz .sleep
    mov r12,-1                                      ; the invalidate engine never acknowledged
    lea rdi,[k_hsbm_tlb_timeout]
    call ht_puts
.release:
    mov edi,REG_GCVM_INV_ENG0_SEM
    xor esi,esi
    call amd_gc0_w
    call amd_hdp_flush
    mov rax,r12
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_hs_protect(rdi=ctx, rsi=GPU address, rdx=bytes, ecx=HS_PROT_*) -> rax
;   0 the new rights are in effect; -1 bad range, or the TLB invalidate was not acknowledged
;   (the page-table entries are changed, but the GPU may still use the old translations)
; HS_PROT_RX clears the GPU write bit, HS_PROT_RW the GPU execute bit, of every
; 4 KiB PTE in the range. The CPU keeps writing through BAR0.
; ----------------------------------------------------------------------------
amd_hs_protect:
    push rbx
    push r12
    push r13
    mov rax,M2_VA_BASE
    sub rsi,rax                                     ; VRAM offset
    mov r12,rsi
    mov r13,rdx
    mov rax,-1
    cmp r12,HSBM_WINDOW_LO
    jb .out
    lea rdx,[r12+r13]
    cmp rdx,HSBM_WINDOW_HI
    ja .out
    mov rdx,r12
    or rdx,r13
    test rdx,4095
    jnz .out
    test r13,r13
    jz .out
    mov rdx,~AMD_PTE_WRITEABLE
    cmp ecx,HS_PROT_RX
    je .mask
    mov rdx,~AMD_PTE_EXECUTABLE
    cmp ecx,HS_PROT_RW
    jne .out
.mask:
    mov rbx,[gpu_bar0]
    add rbx,M2_VRAM_PTB_POOL_OFF                    ; consecutive page tables: one PTE per 4 KiB from HSBM_WINDOW_LO
    mov rax,r12
    sub rax,HSBM_WINDOW_LO
    shr rax,12
    lea rbx,[rbx+rax*8]
    shr r13,12
.pte:
    and [rbx],rdx
    add rbx,8
    dec r13
    jnz .pte
    sfence
    call amd_hs_tlb_flush                           ; rax = 0, or -1 without the acknowledge
.out:
    pop r13
    pop r12
    pop rbx
    ret

; --- console and clock for hs_e2e.inc -------------------------------------------
ht_puts:                                            ; LF -> CR LF for the serial console
    push rax
    push rdi
.char:
    mov al,[rdi]
    test al,al
    jz .done
    cmp al,10
    jne .emit
    mov al,13
    call emit
    mov al,10
.emit:
    call emit
    inc rdi
    jmp .char
.done:
    pop rdi
    pop rax
    ret

ht_puthex:
    mov rax,rdi
    jmp hex

ht_putdec:
    mov rax,rdi
    jmp putdec64

ht_now_ns:
    rdtsc
    shl rdx,32
    or rax,rdx
    mov ecx,1000000
    mul rcx
    div qword [hsbm_tsc_per_ms]
    ret

; hsbm_calibrate(): TSC ticks per millisecond, against the ACPI PM timer
hsbm_calibrate:
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r8,rax
    mov edi,20
    call amd_delay_ms
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r8
    xor edx,edx
    mov ecx,20
    div rcx
    test rax,rax
    jnz .store
    mov eax,1
.store:
    mov [hsbm_tsc_per_ms],rax
    ret

; ----------------------------------------------------------------------------
; ht_open(rdi=ctx, esi=placement) -> rax: code regions + hs_init.
; 0 ok, < 0 failed, 1 = no such placement (bare metal has VRAM only)
; ----------------------------------------------------------------------------
ht_open:
    cmp esi,HSBM_VRAM
    je .vram
    mov eax,1
    ret
.vram:
    push rbx
    sub rsp,HSI_BYTES
    mov rbx,rdi
    cmp dword [hsbm_ready],0
    jne .config
    ; staging arena: execute, never write. Kernarg and output: write, never execute.
    mov rsi,M2_VA_BASE + HSBM_STAGE_OFF
    mov edx,HSBM_STAGE_BYTES
    mov ecx,HS_PROT_RX
    call amd_hs_protect
    test rax,rax
    js .failed
    mov rsi,M2_VA_BASE + HSBM_DATA_OFF
    mov edx,HSBM_DATA_BYTES
    mov ecx,HS_PROT_RW
    call amd_hs_protect
    test rax,rax
    js .failed
    call amd_hs_sh_init
    test rax,rax
    js .failed
    mov dword [hsbm_ready],1
.config:
    lea rax,[amd_hs_backend]
    mov [rsp+HSI_BACKEND],rax
    mov qword [rsp+HSI_BCTX],0
    mov rax,[gpu_bar0]
    add rax,HSBM_GOLD_OFF
    mov [rsp+HSI_GOLD_CPU],rax
    mov rax,M2_VA_BASE + HSBM_GOLD_OFF
    mov [rsp+HSI_GOLD_GPU],rax
    mov qword [rsp+HSI_GOLD_BYTES],HSBM_GOLD_BYTES
    mov rax,[gpu_bar0]
    add rax,HSBM_STAGE_OFF
    mov [rsp+HSI_STAGE_CPU],rax
    mov rax,M2_VA_BASE + HSBM_STAGE_OFF
    mov [rsp+HSI_STAGE_GPU],rax
    mov qword [rsp+HSI_STAGE_BYTES],HSBM_STAGE_BYTES
    mov qword [rsp+HSI_CELL_BYTES],HSBM_CELL_BYTES
    mov dword [rsp+HSI_NSLOTS],HS_SLOT_CAP
    ; every image needs the receipt of the static gate; the GPU must not be able to write code
    mov dword [rsp+HSI_POLICY],HS_POL_REQUIRE_VERIFIED | HS_POL_REQUIRE_CODE_RO
    mov rax,KB_RULESET_HASH
    mov [rsp+HSI_RULESET],rax
    mov qword [rsp+HSI_CAPS],0                      ; nothing beyond what the backend always provides
    mov rdi,rbx
    mov rsi,rsp
    call hs_init
    jmp .out
.failed:
    mov rax,HS_E_BACKEND
.out:
    add rsp,HSI_BYTES
    pop rbx
    ret

%include "hs_e2e.inc"

; ----------------------------------------------------------------------------
; amd_hotswap_run(): called by amd_m2_init once the queue and the GPUVM are up
; ----------------------------------------------------------------------------
amd_hotswap_run:
    push rbx
    lea rdi,[k_hsbm_banner]
    call ht_puts
    call hsbm_calibrate
    mov rax,[gpu_bar0]
    add rax,HSBM_DATA_OFF
    mov [ht_kernarg_cpu],rax
    add rax,4096
    mov [ht_out_cpu],rax
    mov rax,M2_VA_BASE + HSBM_DATA_OFF
    mov [ht_kernarg_gpu],rax
    add rax,4096
    mov [ht_out_gpu],rax
    mov edi,HSBM_VRAM
    mov esi,HSBM_LOOPS
    call ht_run
    mov [hsbm_result],eax
    test eax,eax
    jnz .failed
    lea rdi,[k_hsbm_pass]
    call ht_puts
    jmp .out
.failed:
    mov ebx,eax
    lea rdi,[k_hsbm_fail]
    call ht_puts
    movsxd rdi,ebx
    call ht_putdec
    lea rdi,[k_hsbm_stars]
    call ht_puts
.out:
    pop rbx
    ret

k_hsbm_banner:  db 'HOTSWAP-GFX1201: bare-metal live kernel hot-swap (pure x86-64 NASM host, AMDGPU assembly kernels, direct MEC queue)',10
                db 'HOTSWAP-GFX1201: [vram] code regions: GPU read + execute; kernarg and output: GPU read + write, no execute',10,0
k_hsbm_pass:    db '*** HOTSWAP-GFX1201 BARE-METAL PASS: live hot-swap gen0 -> gen1 -> gen2 -> gen3 -> golden verified ***',10,0
k_hsbm_fail:    db '*** HOTSWAP-GFX1201 BARE-METAL FAIL: failed checks: ',0
k_hsbm_stars:   db ' ***',10,0
k_hsbm_tlb_timeout: db 'HOTSWAP-GFX1201: the GPU TLB invalidate was not acknowledged; the new page access rights are NOT in effect',10,0

align 64, db 0
ht_gen0:
    incbin "k_hs_gen0.kbn"
ht_gen0_end:
align 64, db 0
ht_gen1:
    incbin "k_hs_gen1.kbn"
ht_gen1_end:
align 64, db 0
ht_gen2:
    incbin "k_hs_gen2.kbn"
ht_gen2_end:
align 64, db 0
ht_gen3:
    incbin "k_hs_gen3.kbn"
ht_gen3_end:
; The receipts kbundle.py wrote when its static gate accepted each bundle: part of this image,
; beside the bundles and not inside them.
align 16, db 0
ht_rc0:
    incbin "k_hs_gen0.rcpt"
ht_rc1:
    incbin "k_hs_gen1.rcpt"
ht_rc2:
    incbin "k_hs_gen2.rcpt"
ht_rc3:
    incbin "k_hs_gen3.rcpt"
ht_rc_end:
%if (ht_rc_end - ht_rc0) != 4 * KR_BYTES
%error "amd_hotswap.inc: a receipt file is not KR_BYTES long"
%endif
align 4, db 0
