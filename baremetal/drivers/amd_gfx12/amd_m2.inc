; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; drivers/amd_gfx12/amd_m2.inc - M2-AMD Direct MEC HQD + 2 GiB GPUVM + k_smoke
;
; Upgraded for M3-AMD multi-dispatch LLM inference:
;   - 64 KiB PM4 compute ring (16,384 dwords) with TYPE-3 NOP wrap-pad guard
;   - 2 GiB contiguous flat VRAM GPUVM (PDB2->PDB1->2xPDB0 2 MiB huge pages)
;     at VA 0x2000_0200_0000 .. 0x2000_7FFF_FFFF (CPU = BAR0 + (VA - 0x2000_0000_0000))
;   - Batched PM4 dispatch helpers (amd_m2_emit_acquire, amd_m2_queue_dispatch,
;     amd_m2_fence_kick_wait) for single-kick full-token LLM execution
; ============================================================================

; GC 12.0.1 register dword offsets (base_idx 0 or 1, ring_init.py / gmc_init.py)
%define REG_GRBM_CNTL               0x0DA0      ; seg 0
%define REG_GRBM_GFX_CNTL           0x0900      ; seg 1
%define REG_CP_PFP_PC_LO            0x1E44      ; seg 0
%define REG_CP_ME_PC_LO             0x1E45      ; seg 0
%define REG_CP_PFP_PC_HI            0x1E59      ; seg 0
%define REG_CP_ME_PC_HI             0x1E79      ; seg 0
%define REG_CP_ME_CNTL              0x0803      ; seg 1
%define REG_CP_MEC_RS64_PC_LO       0x2900      ; seg 1
%define REG_CP_MEC_RS64_CNTL        0x2904      ; seg 1
%define REG_CP_MEC_RS64_PC_HI       0x2938      ; seg 1
%define REG_CP_MEC_DB_LOWER         0x1DFC      ; seg 0
%define REG_CP_MEC_DB_UPPER         0x1DFD      ; seg 0
%define REG_CP_DEBUG                0x1E1F      ; seg 0
%define REG_RLC_SRM_CNTL            0x4C80      ; seg 1
%define REG_RLC_SPM_MC_CNTL         0x0982      ; seg 1
%define REG_SH_MEM_BASES            0x09E3      ; seg 1
%define REG_SH_MEM_CONFIG           0x09E4      ; seg 1
%define REG_TCP_CNTL                0x19A2      ; seg 1

; CP HQD registers (GC seg 0)
%define REG_CP_MQD_BASE_LO          0x1FA9
%define REG_CP_MQD_BASE_HI          0x1FAA
%define REG_CP_HQD_ACTIVE           0x1FAB
%define REG_CP_HQD_VMID             0x1FAC
%define REG_CP_HQD_PERSIST          0x1FAD
%define REG_CP_HQD_PIPE_PRI         0x1FAE
%define REG_CP_HQD_QUEUE_PRI        0x1FAF
%define REG_CP_HQD_QUANTUM          0x1FB0
%define REG_CP_HQD_PQ_BASE_LO       0x1FB1
%define REG_CP_HQD_PQ_BASE_HI       0x1FB2
%define REG_CP_HQD_PQ_RPTR          0x1FB3
%define REG_CP_HQD_PQ_RPTR_LO       0x1FB4
%define REG_CP_HQD_PQ_RPTR_HI       0x1FB5
%define REG_CP_HQD_PQ_WPTR_POLL_LO  0x1FB6
%define REG_CP_HQD_PQ_WPTR_POLL_HI  0x1FB7
%define REG_CP_HQD_PQ_DB_CNTL       0x1FB8
%define REG_CP_HQD_PQ_CNTL          0x1FBA
%define REG_CP_HQD_IB_CNTL          0x1FBE
%define REG_CP_MQD_CNTL             0x1FCB
%define REG_CP_HQD_EOP_BASE_LO      0x1FCE
%define REG_CP_HQD_EOP_BASE_HI      0x1FCF
%define REG_CP_HQD_EOP_CNTL         0x1FD0
%define REG_CP_HQD_HQ_STATUS0       0x1FC9
%define REG_CP_HQD_AQL_CNTL         0x1FDE
%define REG_CP_HQD_PQ_WPTR_LO       0x1FDF
%define REG_CP_HQD_PQ_WPTR_HI       0x1FE0

; GFXHUB VMID0 & TLB registers (GC seg 0, gmc_init.py)
%define REG_GCMC_VM_FB_LOC_BASE     0x1614
%define REG_GCMC_VM_FB_LOC_TOP      0x1615
%define REG_GCMC_VM_AGP_TOP         0x1616
%define REG_GCMC_VM_AGP_BOT         0x1617
%define REG_GCMC_VM_AGP_BASE        0x1618
%define REG_GCMC_VM_SYS_APER_LO     0x1619
%define REG_GCMC_VM_SYS_APER_HI     0x161A
%define REG_GCMC_VM_L1_TLB_CNTL     0x161B
%define REG_GCVM_L2_CNTL            0x15C4
%define REG_GCVM_L2_CNTL2           0x15C5
%define REG_GCVM_L2_CNTL3           0x15C6
%define REG_GCVM_L2_CNTL5           0x15E3
%define REG_GCVM_CONTEXT0_CNTL      0x1624
%define REG_GCVM_CTX0_PT_BASE_LO    0x168F
%define REG_GCVM_CTX0_PT_BASE_HI    0x1690
%define REG_GCVM_CTX0_PT_START_LO   0x16AF
%define REG_GCVM_CTX0_PT_START_HI   0x16B0
%define REG_GCVM_CTX0_PT_END_LO     0x16CF
%define REG_GCVM_CTX0_PT_END_HI     0x16D0
%define REG_GCVM_INV_ENG0_SEM       0x1635
%define REG_GCVM_INV_ENG0_REQ       0x1647
%define REG_GCVM_INV_ENG0_ACK       0x1659
%define REG_GCVM_INV_ENG0_RNG_LO    0x166B

; VRAM offsets for M2 compute queue & GPUVM page tables (0-based from BAR0)
%define M2_VRAM_RING_OFF            0x01000000  ; 256 KiB PM4 compute ring (65,536 dwords)
%define M2_VRAM_MQD_OFF             0x01040000  ; 4 KiB v12_compute_mqd
%define M2_VRAM_EOP_OFF             0x01041000  ; 4 KiB EOP buffer
%define M2_VRAM_WPTR_OFF            0x01042000  ; 4 KiB WPTR writeback
%define M2_VRAM_RPTR_OFF            0x01043000  ; 4 KiB RPTR writeback
%define M2_VRAM_FENCE_OFF           0x01044000  ; 4 KiB completion fence
%define M2_VRAM_WDATA_OFF           0x01045000  ; 4 KiB WRITE_DATA test target
%define M2_VRAM_PDB2_OFF            0x01050000  ; 4 KiB PDB2 (root)
%define M2_VRAM_PDB1_OFF            0x01051000  ; 4 KiB PDB1
%define M2_VRAM_PDB0_0_OFF          0x01052000  ; 4 KiB PDB0[0] (VA 0x2000_0000_0000..+1G)
%define M2_VRAM_PDB0_1_OFF          0x01053000  ; 4 KiB PDB0[1] (VA 0x2000_4000_0000..+1G)
%define M2_VRAM_PTB_OFF             0x01054000  ; 4 KiB PTB (4K leaves for k_smoke)
%define M2_VRAM_CODE_OFF            0x01060000  ; 4 KiB k_smoke shader code
%define M2_VRAM_KERNARG_OFF         0x01061000  ; 4 KiB k_smoke kernarg
%define M2_VRAM_OUT_OFF             0x01062000  ; 4 KiB k_smoke output
%define M2_VRAM_PTB_POOL_OFF        0x01100000  ; 768 x 4 KiB PTBs (3 MiB -> maps 1.5 GiB VRAM!)

%define M2_RING_SIZE                262144      ; 256 KiB = 65,536 dwords (QUEUE_SIZE = 15)
%define M2_RING_DWORDS              (M2_RING_SIZE / 4)
%define M2_RING_QUEUE_SIZE_LOG2     15          ; log2(65536) - 1 = 15
%define M2_RING_RESERVE             32          ; dwords every append leaves free for the fence that reclaims the
                                                ; ring (its padding to the ring end, at most 9, and its 10 dwords)
%define M2_RING_SPIN                20000       ; polls of that fence before sleeping
%define M2_RING_WAIT_MS             15000       ; then one-millisecond sleeps: how long a full ring waits for its fence
%define M2_DOORBELL_IDX             0x006       ; DOORBELL_MEC_RING_START

; GPUVM virtual address space base (flat 2 GiB VRAM window at +0x0200_0000)
%define M2_VA_BASE                  0x0000200000000000
%define M2_VA_CODE                  0x0000200000000000
%define M2_VA_KERNARG               0x0000200000001000
%define M2_VA_OUT                   0x0000200000002000
%define M3_AMD_VRAM_VA_START        0x0000200002000000  ; 2 GiB flat huge-page VRAM arena!

; PM4 SH_REG offsets relative to PACKET3_SET_SH_REG_START (0x2C00, GC base0 = 0x1260)
%define SH_COMPUTE_START_X          0x0204
%define SH_COMPUTE_NUM_THREAD_X     0x0207
%define SH_COMPUTE_PGM_LO           0x020C
%define SH_COMPUTE_PGM_RSRC1        0x0212
%define SH_COMPUTE_RESOURCE_LIMITS  0x0215
%define SH_COMPUTE_TMPRING_SIZE     0x0218
%define SH_COMPUTE_RESTART_X        0x021B
%define SH_COMPUTE_PGM_RSRC3        0x0228
%define SH_COMPUTE_USER_DATA_0      0x0240

; ----------------------------------------------------------------------------
; amd_grbm_select(edi=me, esi=pipe, edx=queue, ecx=vmid)
; ----------------------------------------------------------------------------
amd_grbm_select:
    and esi,3
    and edi,3
    shl edi,2
    or esi,edi
    and ecx,15
    shl ecx,4
    or esi,ecx
    and edx,7
    shl edx,8
    or esi,edx
    mov ecx,esi
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_GRBM_GFX_CNTL
    jmp amd_wreg32_ip

amd_grbm_deselect:
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    jmp amd_grbm_select

amd_gc0_w:
    mov edx,edi
    mov ecx,esi
    mov edi,AMD_IP_GC
    xor esi,esi
    jmp amd_wreg32_ip

amd_gc0_r:
    mov edx,edi
    mov edi,AMD_IP_GC
    xor esi,esi
    jmp amd_rreg32_ip

amd_gc1_w:
    mov edx,edi
    mov ecx,esi
    mov edi,AMD_IP_GC
    mov esi,1
    jmp amd_wreg32_ip

amd_gc1_r:
    mov edx,edi
    mov edi,AMD_IP_GC
    mov esi,1
    jmp amd_rreg32_ip

; ----------------------------------------------------------------------------
; amd_m2_ring_append(rsi = pm4_dwords_ptr, ecx = num_dwords) -> eax (0 appended, -1 ring full)
; Appends PM4 dwords to the ring with a TYPE-3 NOP wrap-pad guard, so that a packet
; never straddles the end of the ring. Does NOT kick the doorbell.
; An append is placed only if
;     (wptr - rfloor) + padding + dwords + M2_RING_RESERVE <= ring - 1
; where amd_m2_rfloor is a position a completed fence proved read (amd_m2_mark_*, or a
; fence of the writer's own: amd_m2_ring_reclaim, M2_RING_WAIT_MS at most). A refused
; append writes nothing and latches amd_m2_batch_err: every later append fails, the
; fence of the batch included, until amd_m2_batch_reset. The whole rule: see
; docs/HOTSWAP.md, "Bare-metal UEFI" (Ring space, Lost packets).
; Preserves every register except rax, rdx and rsi (advanced past the dwords).
; ----------------------------------------------------------------------------
amd_m2_ring_refused:
    mov eax,-1
    ret
amd_m2_ring_append:
    cmp dword [amd_m2_batch_err],0
    jne amd_m2_ring_refused     ; the batch lost a packet: nothing more goes in
    mov edx,M2_RING_RESERVE
; amd_m2_ring_put(rsi, ecx, edx = dwords to keep free behind the packet) -> eax
; edx = 0 is for the reclaiming fence itself: it may use the reserve, and it does not reclaim.
amd_m2_ring_put:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov ebp,edx                 ; reserve

    mov r12,[gpu_bar0]
    lea r13,[r12+M2_VRAM_RING_OFF]
.again:
    mov r14,[amd_m2_wptr]

    ; a fence number issued since the last append: its packet goes in here or later
    mov rax,[amd_m2_fence_seq]
    cmp rax,[amd_m2_mark_seq]
    je .marked
    mov [amd_m2_mark_seq],rax
    mov [amd_m2_mark_wptr],r14
.marked:

    ; padding: the dwords up to the ring end, if the packet does not fit in front of it
    mov eax,r14d
    and eax,(M2_RING_DWORDS - 1)
    mov edx,M2_RING_DWORDS
    sub edx,eax                 ; edx = dwords remaining until wrap
    cmp ecx,edx
    ja .sized
    xor edx,edx                 ; it fits: no padding
.sized:
    ; room, counted against the position the command processor is known to have passed
    mov rbx,r14
    sub rbx,[amd_m2_rfloor]
    add rbx,rdx
    mov r15d,ecx
    add rbx,r15
    add rbx,rbp
    cmp rbx,M2_RING_DWORDS - 1
    jbe .pad_chunk
    test ebp,ebp
    jz .full                    ; the reclaiming fence itself: never recurse
    cmp r14,[amd_m2_rfloor]
    je .full                    ; nothing is unread and it still does not fit: larger than the ring
    call amd_m2_ring_reclaim
    test eax,eax
    jz .again
.full:
    test ebp,ebp
    jz .refused                 ; the reclaiming fence: the append it was to make room for reports
    mov dword [amd_m2_batch_err],1      ; a packet of the batch is not in the ring
.refused:
    mov eax,-1
    jmp .out

    ; Pad tail of ring with TYPE-3 NOPs (max 16384 dwords per NOP packet) so next packet starts at 0
.pad_chunk:
    mov eax,r14d
    and eax,(M2_RING_DWORDS - 1)
    test edx,edx
    jz .copy_dw
    cmp edx,1
    je .pad1
    mov ebx,edx
    cmp ebx,16384
    jbe .pad_n
    mov ebx,16384
.pad_n:
    sub edx,ebx                 ; remaining after this NOP chunk
    push rdx
    mov edx,ebx
    sub ebx,2
    shl ebx,16
    or ebx,0xC0001000
    mov [r13+rax*4],ebx
    inc rax
    inc r14
    dec edx
.pad_zero:
    mov dword [r13+rax*4],0
    inc rax
    inc r14
    dec edx
    jnz .pad_zero
    pop rdx
    jmp .pad_chunk
.pad1:
    mov dword [r13+rax*4],0xFFFF1000        ; 1-dword TYPE-3 NOP (count=0x3FFF)
    inc r14

.copy_dw:
    ; Fast rep movsd copy into BAR0 WC ring (guaranteed no wrap after pad guard)
    push rdi
    push rcx
    mov rax,r14
    and eax,(M2_RING_DWORDS - 1)
    lea rdi,[r13+rax*4]
    mov eax,ecx
    add r14,rax
    rep movsd
    pop rcx
    pop rdi
    mov [amd_m2_wptr],r14
    xor eax,eax
.out:
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m2_ring_reclaim() -> eax (0 the floor moved up, -1 the GPU does not consume the ring)
; Bounded backpressure for a full ring (see amd_m2_ring_append). Preserves everything but rax.
; Frame: [rsp+0] a fence packet (10 dwords), [rsp+40] milliseconds left.
; ----------------------------------------------------------------------------
amd_m2_ring_reclaim:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    sub rsp,48
    mov rbx,[gpu_bar0]
    add rbx,M2_VRAM_FENCE_OFF

    ; 1. a fence of the engine that has arrived: everything below its mark was read
    mov rax,[amd_m2_mark_seq]
    test rax,rax
    jz .own
    cmp [rbx],rax
    jb .own
    mov rax,[amd_m2_mark_wptr]
    cmp rax,[amd_m2_rfloor]
    jbe .own
    mov [amd_m2_rfloor],rax
    xor eax,eax
    jmp .out

.own:
    ; 2. a fence of our own behind everything queued (one at a time), and a bounded wait for it
    mov r12,[amd_m2_force_seq]
    test r12,r12
    jnz .wait
    mov r12,[amd_m2_fence_seq]
    inc r12
    mov [amd_m2_fence_seq],r12
    mov dword [rsp+0*4],0xC0004600
    mov dword [rsp+1*4],0x80000407          ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rsp+2*4],0xC0064900          ; RELEASE_MEM: end-of-pipe timestamp event, L2 write-back,
    mov dword [rsp+3*4],0x06600514          ; 64-bit value to memory (the fence of the Linux gfx12 driver)
    mov dword [rsp+4*4],0x40000000
    mov rax,[amd_fb_start]
    add rax,M2_VRAM_FENCE_OFF
    mov [rsp+5*4],eax
    shr rax,32
    mov [rsp+6*4],eax
    mov [rsp+7*4],r12d
    mov rax,r12
    shr rax,32
    mov [rsp+8*4],eax
    mov dword [rsp+9*4],0
    mov rsi,rsp
    mov ecx,10
    xor edx,edx
    call amd_m2_ring_put
    test eax,eax
    jnz .dead                               ; (every append leaves room for this fence)
    mov [amd_m2_force_seq],r12
    mov rax,[amd_m2_wptr]
    mov [amd_m2_force_wptr],rax
    call amd_m2_ring_kick
.wait:
    cmp dword [amd_m2_ring_dead],0
    jne .look                               ; it timed out before: look, do not wait again
    mov ecx,M2_RING_SPIN
.spin:
    cmp [rbx],r12
    jae .arrived
    pause
    dec ecx
    jnz .spin
    mov dword [rsp+40],M2_RING_WAIT_MS
.sleep:
    cmp [rbx],r12
    jae .arrived
    mov edi,1
    call amd_delay_ms
    dec dword [rsp+40]
    jnz .sleep
.look:
    cmp [rbx],r12
    jae .arrived
.dead:
    mov dword [amd_m2_ring_dead],1
    mov eax,-1
    jmp .out
.arrived:
    mov rax,[amd_m2_force_wptr]             ; the fence behind everything queued arrived
    cmp rax,[amd_m2_rfloor]
    jbe .kept                               ; (a later fence of the engine already proved more)
    mov [amd_m2_rfloor],rax
.kept:
    mov qword [amd_m2_force_seq],0
    mov dword [amd_m2_ring_dead],0
    xor eax,eax
.out:
    add rsp,48
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m2_batch_reset() -> eax (0 the ring takes packets again, -1 not yet)
; Ends a batch that lost a packet to a full ring (amd_m2_batch_err, see
; amd_m2_ring_append). For the owner of the queue, once it has taken note of the
; failure. It only succeeds when nothing queued is unread: the fence the ring writer
; put behind everything it had queued has arrived (it was the last packet to go in),
; so the next batch starts on an empty ring. It looks and does not wait. Otherwise
; -1, and the latch stays. Clobbers rax, rdx.
; ----------------------------------------------------------------------------
amd_m2_batch_reset:
    cmp dword [amd_m2_batch_err],0
    je .clear
    mov rax,[amd_m2_force_seq]
    test rax,rax
    jz .floor
    mov rdx,[gpu_bar0]
    cmp [rdx+M2_VRAM_FENCE_OFF],rax
    jb .unread
    mov rax,[amd_m2_force_wptr]         ; as in amd_m2_ring_reclaim: everything below that fence was read
    cmp rax,[amd_m2_rfloor]
    jbe .kept
    mov [amd_m2_rfloor],rax
.kept:
    mov qword [amd_m2_force_seq],0
    mov dword [amd_m2_ring_dead],0
.floor:
    mov rax,[amd_m2_wptr]
    cmp rax,[amd_m2_rfloor]
    jne .unread
    mov dword [amd_m2_batch_err],0
.clear:
    xor eax,eax
    ret
.unread:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; amd_m2_ring_kick() - Flush HDP + update WPTR MMIO & Doorbell BAR2
; ----------------------------------------------------------------------------
amd_m2_ring_kick:
    push r12
    push r14
    mov r12,[gpu_bar0]
    mov r14,[amd_m2_wptr]
    mov [r12+M2_VRAM_WPTR_OFF],r14
    call amd_hdp_flush

    mov edi,1
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select

    mov edi,REG_CP_HQD_PQ_WPTR_LO
    mov esi,r14d
    call amd_gc0_w
    mov edi,REG_CP_HQD_PQ_WPTR_HI
    mov rax,r14
    shr rax,32
    mov esi,eax
    call amd_gc0_w
    call amd_grbm_deselect

    mov rax,[gpu_bar1]
    test rax,rax
    jz .done
    mov [rax + M2_DOORBELL_IDX*4],r14
    sfence
.done:
    pop r14
    pop r12
    ret

; amd_m2_submit(rsi = pm4_dwords_ptr, ecx = num_dwords) -> eax (0 appended and kicked, -1 not appended:
; the ring is full, or the batch lost a packet before)
amd_m2_submit:
    call amd_m2_ring_append
    test eax,eax
    jnz .full
    call amd_m2_ring_kick
    xor eax,eax
.full:
    ret

; ----------------------------------------------------------------------------
; amd_m2_wait_fence(rdi = expected_seq, esi = timeout_ms) -> eax (1=ok, 0=to)
; ----------------------------------------------------------------------------
amd_m2_wait_fence:
    push rbx
    push r12
    mov r12,[gpu_bar0]
    add r12,M2_VRAM_FENCE_OFF
    mov ebx,esi
.poll:
    mov rax,[r12]
    cmp rax,rdi
    jae .ok
    test ebx,ebx
    jz .to
    push rdi
    mov edi,1
    call amd_delay_ms
    pop rdi
    dec ebx
    jmp .poll
.ok:
    mov eax,1
    jmp .ret
.to:
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Batched Dispatch Helpers for M3-AMD LLM Inference
; ----------------------------------------------------------------------------

; amd_m2_emit_acquire() - Appends GFX12 ACQUIRE_MEM (GL1_INV|GLV_INV|GLK_INV|GLI_INV = 0x381)
amd_m2_emit_acquire:
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0065800
    mov dword [rdi+1*4], 0
    mov dword [rdi+2*4], 0xFFFFFFFF
    mov dword [rdi+3*4], 0x00FFFFFF
    mov dword [rdi+4*4], 0
    mov dword [rdi+5*4], 0
    mov dword [rdi+6*4], 10
    mov dword [rdi+7*4], 0x00000381         ; GFX12 GCR_CNTL: GL1_INV|GLV_INV|GLK_INV|GLI_INV
    mov rsi,rdi
    mov ecx,8
    jmp amd_m2_ring_append

; amd_m2_queue_dispatch(rdi=code_va, rsi=kernarg_va, edx=grid_x, ecx=block_x,
;                       r8d=rsrc1, r9d=rsrc2)
; Appends SET_SH_REG + DISPATCH_DIRECT(Wave32 0x8045) + CS_PARTIAL_FLUSH (37 dw)
amd_m2_queue_dispatch:
    push rbx
    push rbp
    lea rbx,[amd_m2_pkt_buf]
    xor ebp,ebp

%macro QDW 1
    mov dword [rbx + rbp*4], %1
    inc ebp
%endmacro

    ; COMPUTE_PGM_LO/HI = code_va >> 8
    QDW 0xC0027600
    QDW SH_COMPUTE_PGM_LO
    mov rax,rdi
    shr rax,8
    mov [rbx + rbp*4], eax
    inc ebp
    shr rax,32
    mov [rbx + rbp*4], eax
    inc ebp

    ; COMPUTE_PGM_RSRC1/RSRC2
    QDW 0xC0027600
    QDW SH_COMPUTE_PGM_RSRC1
    mov [rbx + rbp*4], r8d
    inc ebp
    mov [rbx + rbp*4], r9d
    inc ebp

    ; COMPUTE_PGM_RSRC3 = 0x10 (gfx12 default)
    QDW 0xC0017600
    QDW SH_COMPUTE_PGM_RSRC3
    QDW 0x00000010

    ; COMPUTE_TMPRING_SIZE = 0
    QDW 0xC0017600
    QDW SH_COMPUTE_TMPRING_SIZE
    QDW 0

    ; COMPUTE_RESTART_X/Y/Z = 0
    QDW 0xC0037600
    QDW SH_COMPUTE_RESTART_X
    QDW 0
    QDW 0
    QDW 0

    ; COMPUTE_USER_DATA_0/1 = kernarg_va
    QDW 0xC0027600
    QDW SH_COMPUTE_USER_DATA_0
    mov [rbx + rbp*4], esi
    inc ebp
    mov rax,rsi
    shr rax,32
    mov [rbx + rbp*4], eax
    inc ebp

    ; COMPUTE_RESOURCE_LIMITS = 0
    QDW 0xC0017600
    QDW SH_COMPUTE_RESOURCE_LIMITS
    QDW 0

    ; COMPUTE_START_X..NUM_THREAD = 0,0,0, block_x,1,1, 0,0
    QDW 0xC0087600
    QDW SH_COMPUTE_START_X
    QDW 0
    QDW 0
    QDW 0
    mov [rbx + rbp*4], ecx
    inc ebp
    QDW 1
    QDW 1
    QDW 0
    QDW 0

    ; DISPATCH_DIRECT(grid_x, 1, 1, initiator=0x8045 Wave32)
    QDW 0xC0031500
    mov [rbx + rbp*4], edx
    inc ebp
    QDW 1
    QDW 1
    QDW 0x00008045

    ; EVENT_WRITE(CS_PARTIAL_FLUSH=0x07, EVENT_INDEX=4)
    QDW 0xC0004600
    QDW (0x07 | (4 << 8))

    mov rsi,rbx
    mov ecx,ebp
    call amd_m2_ring_append
    pop rbp
    pop rbx
    ret

; amd_m2_fence_kick_wait(edi = timeout_ms) -> eax (1=ok, 0=timeout, or the fence was not queued:
; amd_m2_ring_append refused it. Then there is no fence to wait for, and the batch has failed)
; Increments amd_m2_fence_seq, appends RELEASE_MEM, kicks ring, polls fence!
amd_m2_fence_kick_wait:
    push rbx
    push r12
    mov ebx,edi                 ; timeout_ms
    mov r12,[amd_m2_fence_seq]
    inc r12
    mov [amd_m2_fence_seq],r12

    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0064900
    mov dword [rdi+1*4], 0x06600514
    mov dword [rdi+2*4], 0x40000000
    mov rax,[amd_fb_start]
    add rax,M2_VRAM_FENCE_OFF
    mov [rdi+3*4], eax
    shr rax,32
    mov [rdi+4*4], eax
    mov [rdi+5*4], r12d
    mov rax,r12
    shr rax,32
    mov [rdi+6*4], eax
    mov dword [rdi+7*4], 0

    mov rsi,rdi
    mov ecx,8
    call amd_m2_submit
    test eax,eax
    jnz .not_queued

    mov rdi,r12
    mov esi,ebx
    call amd_m2_wait_fence
.out:
    pop r12
    pop rbx
    ret
.not_queued:
    xor eax,eax
    jmp .out

; ----------------------------------------------------------------------------
; amd_m2_enable_mec() - Mirrors ring_init.py::init_gfx_for_compute()
; ----------------------------------------------------------------------------
amd_m2_enable_mec:
    push rbx
    push r12
    push r13

    mov edi,AMDFW_ID_GC_PFP
    call amd_fw_blob_ptr
    test rax,rax
    jz .skip_pc
    mov r12,[rax+52]
    shr r12,2

    mov edi,AMDFW_ID_GC_ME
    call amd_fw_blob_ptr
    test rax,rax
    jz .skip_pc
    mov r13,[rax+52]
    shr r13,2

    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select
    mov edi,REG_CP_PFP_PC_LO
    mov esi,r12d
    call amd_gc0_w
    mov edi,REG_CP_PFP_PC_HI
    mov rax,r12
    shr rax,32
    mov esi,eax
    call amd_gc0_w
    mov edi,REG_CP_ME_PC_LO
    mov esi,r13d
    call amd_gc0_w
    mov edi,REG_CP_ME_PC_HI
    mov rax,r13
    shr rax,32
    mov esi,eax
    call amd_gc0_w
    call amd_grbm_deselect

    mov edi,REG_CP_ME_CNTL
    call amd_gc1_r
    or eax,0x00140000
    mov esi,eax
    mov edi,REG_CP_ME_CNTL
    call amd_gc1_w
    mov edi,1
    call amd_delay_ms
    mov edi,REG_CP_ME_CNTL
    call amd_gc1_r
    and eax,~0x14140000
    mov esi,eax
    mov edi,REG_CP_ME_CNTL
    call amd_gc1_w

    mov edi,AMDFW_ID_GC_MEC
    call amd_fw_blob_ptr
    test rax,rax
    jz .skip_pc
    mov r12,[rax+52]
    shr r12,2
    xor ebx,ebx
.mec_pc_lp:
    mov edi,1
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select
    mov edi,REG_CP_MEC_RS64_PC_LO
    mov esi,r12d
    call amd_gc1_w
    mov edi,REG_CP_MEC_RS64_PC_HI
    mov rax,r12
    shr rax,32
    mov esi,eax
    call amd_gc1_w
    inc ebx
    cmp ebx,4
    jb .mec_pc_lp
    call amd_grbm_deselect

    mov edi,REG_CP_MEC_RS64_CNTL
    call amd_gc1_r
    or eax,0x000F0000
    mov esi,eax
    mov edi,REG_CP_MEC_RS64_CNTL
    call amd_gc1_w
    mov edi,1
    call amd_delay_ms
.skip_pc:

    mov edi,REG_TCP_CNTL
    call amd_gc1_r
    or eax,0x20000000
    mov esi,eax
    mov edi,REG_TCP_CNTL
    call amd_gc1_w

    mov edi,REG_RLC_CNTL
    mov esi,1
    call amd_gc1_w

    mov edi,REG_RLC_SRM_CNTL
    call amd_gc1_r
    or eax,3
    mov esi,eax
    mov edi,REG_RLC_SRM_CNTL
    call amd_gc1_w

    mov edi,REG_RLC_SPM_MC_CNTL
    mov esi,0xF
    call amd_gc1_w

    mov edi,REG_GRBM_CNTL
    call amd_gc0_r
    and eax,~0xFFF
    or eax,0xFF
    mov esi,eax
    mov edi,REG_GRBM_CNTL
    call amd_gc0_w

    xor ebx,ebx
.shmem_lp:
    xor edi,edi
    xor esi,esi
    xor edx,edx
    mov ecx,ebx
    call amd_grbm_select
    mov edi,REG_SH_MEM_CONFIG
    mov esi,0x0000C00C
    call amd_gc1_w
    mov edi,REG_SH_MEM_BASES
    mov esi,0x00010002
    call amd_gc1_w
    inc ebx
    cmp ebx,16
    jb .shmem_lp
    call amd_grbm_deselect

    mov edi,REG_CP_MEC_DB_LOWER
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_CP_MEC_DB_UPPER
    mov esi,((0x8A * 2) << 2)
    call amd_gc0_w

    mov edi,REG_CP_MEC_RS64_CNTL
    call amd_gc1_r
    and eax,~0x400F0010
    or eax,0x3C000000
    mov esi,eax
    mov edi,REG_CP_MEC_RS64_CNTL
    call amd_gc1_w
    mov edi,50
    call amd_delay_ms

    mov edi,REG_CP_MEC_RS64_CNTL
    call amd_gc1_r
    movzx rsi,eax
    lea rdi,[k_m2a_mec]
    call amd_field_reg
    call nl

    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m2_activate_hqd() - Direct MMIO MEC pipe 0 queue 0 HQD (64 KiB ring)
; ----------------------------------------------------------------------------
amd_m2_activate_hqd:
    push rbx
    push r12
    push r13

    mov r12,[gpu_bar0]
    mov r13,[amd_fb_start]

    ; Zero 64 KiB RING + 6 x 4 KiB control pages (88 KiB total)
    lea rdi,[r12+M2_VRAM_RING_OFF]
    xor eax,eax
    mov ecx,(M2_RING_SIZE + 6 * 4096) / 8
    rep stosq
    mov qword [amd_m2_wptr],0
    mov qword [amd_m2_fence_seq],0
    mov qword [amd_m2_rfloor],0
    mov qword [amd_m2_mark_seq],0
    mov qword [amd_m2_mark_wptr],0
    mov qword [amd_m2_force_seq],0
    mov qword [amd_m2_force_wptr],0
    mov dword [amd_m2_ring_dead],0
    mov dword [amd_m2_batch_err],0

    ; Populate v12_compute_mqd in VRAM
    lea rbx,[r12+M2_VRAM_MQD_OFF]
    mov dword [rbx + 0*4],  0xC0310800
    mov dword [rbx + 1*4],  1
    mov dword [rbx + 11*4], 1
    mov dword [rbx + 23*4], 0xFFFFFFFF
    mov dword [rbx + 24*4], 0xFFFFFFFF
    mov dword [rbx + 26*4], 0xFFFFFFFF
    mov dword [rbx + 27*4], 0xFFFFFFFF
    mov dword [rbx + 32*4], 0x00000007

    lea rax,[r13+M2_VRAM_MQD_OFF]
    mov [rbx + 128*4],eax
    shr rax,32
    mov [rbx + 129*4],eax
    mov dword [rbx + 130*4],1
    mov dword [rbx + 131*4],0
    mov dword [rbx + 132*4],0x0BE05501
    mov dword [rbx + 133*4],2
    mov dword [rbx + 134*4],0xF
    mov dword [rbx + 135*4],0x111

    lea rax,[r13+M2_VRAM_RING_OFF]
    shr rax,8
    mov [rbx + 136*4],eax
    shr rax,32
    mov [rbx + 137*4],eax

    lea rax,[r13+M2_VRAM_RPTR_OFF]
    mov [rbx + 139*4],eax
    shr rax,32
    mov [rbx + 140*4],eax

    lea rax,[r13+M2_VRAM_WPTR_OFF]
    mov [rbx + 141*4],eax
    shr rax,32
    mov [rbx + 142*4],eax

    mov dword [rbx + 143*4],((M2_DOORBELL_IDX << 2) | (1 << 30))
    mov dword [rbx + 145*4],(M2_RING_QUEUE_SIZE_LOG2 | (5 << 8) | (1 << 15) | (3 << 20) | (1 << 27) | (1 << 28) | (1 << 30) | (1 << 31))
    mov dword [rbx + 149*4],(3 << 20)
    mov dword [rbx + 160*4],0x20004000
    mov dword [rbx + 162*4],0x100
    lea rax,[r13+M2_VRAM_EOP_OFF]
    shr rax,8
    mov [rbx + 165*4],eax
    shr rax,32
    mov [rbx + 166*4],eax
    mov dword [rbx + 167*4],9
    mov dword [rbx + 184*4],(1 << 15)

    mov edi,1
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select

    mov edi,REG_CP_HQD_ACTIVE
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_CP_HQD_VMID
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_CP_HQD_PQ_DB_CNTL
    xor esi,esi
    call amd_gc0_w

    lea rax,[r13+M2_VRAM_MQD_OFF]
    mov edi,REG_CP_MQD_BASE_LO
    mov esi,eax
    call amd_gc0_w
    lea rax,[r13+M2_VRAM_MQD_OFF]
    shr rax,32
    mov edi,REG_CP_MQD_BASE_HI
    mov esi,eax
    call amd_gc0_w
    mov edi,REG_CP_MQD_CNTL
    xor esi,esi
    call amd_gc0_w

    lea rax,[r13+M2_VRAM_RING_OFF]
    shr rax,8
    mov edi,REG_CP_HQD_PQ_BASE_LO
    mov esi,eax
    call amd_gc0_w
    lea rax,[r13+M2_VRAM_RING_OFF]
    shr rax,40
    mov edi,REG_CP_HQD_PQ_BASE_HI
    mov esi,eax
    call amd_gc0_w

    lea rax,[r13+M2_VRAM_RPTR_OFF]
    mov edi,REG_CP_HQD_PQ_RPTR_LO
    mov esi,eax
    call amd_gc0_w
    lea rax,[r13+M2_VRAM_RPTR_OFF]
    shr rax,32
    mov edi,REG_CP_HQD_PQ_RPTR_HI
    mov esi,eax
    call amd_gc0_w

    mov edi,REG_CP_HQD_PQ_CNTL
    mov esi,(M2_RING_QUEUE_SIZE_LOG2 | (5 << 8) | (1 << 15) | (3 << 20) | (1 << 27) | (1 << 28) | (1 << 30) | (1 << 31))
    call amd_gc0_w

    lea rax,[r13+M2_VRAM_WPTR_OFF]
    mov edi,REG_CP_HQD_PQ_WPTR_POLL_LO
    mov esi,eax
    call amd_gc0_w
    lea rax,[r13+M2_VRAM_WPTR_OFF]
    shr rax,32
    mov edi,REG_CP_HQD_PQ_WPTR_POLL_HI
    mov esi,eax
    call amd_gc0_w

    mov edi,REG_CP_HQD_PQ_RPTR
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_CP_HQD_PQ_WPTR_LO
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_CP_HQD_PQ_WPTR_HI
    xor esi,esi
    call amd_gc0_w

    mov edi,REG_CP_HQD_PQ_DB_CNTL
    mov esi,((M2_DOORBELL_IDX << 2) | (1 << 30))
    call amd_gc0_w

    mov edi,REG_CP_HQD_PERSIST
    mov esi,0x0BE05501
    call amd_gc0_w
    mov edi,REG_CP_HQD_PIPE_PRI
    mov esi,2
    call amd_gc0_w
    mov edi,REG_CP_HQD_QUEUE_PRI
    mov esi,0xF
    call amd_gc0_w
    mov edi,REG_CP_HQD_QUANTUM
    mov esi,0x111
    call amd_gc0_w
    mov edi,REG_CP_HQD_IB_CNTL
    mov esi,(3 << 20)
    call amd_gc0_w
    mov edi,REG_CP_HQD_HQ_STATUS0
    mov esi,0x20004000
    call amd_gc0_w
    mov edi,REG_CP_HQD_AQL_CNTL
    xor esi,esi
    call amd_gc0_w

    lea rax,[r13+M2_VRAM_EOP_OFF]
    shr rax,8
    mov edi,REG_CP_HQD_EOP_BASE_LO
    mov esi,eax
    call amd_gc0_w
    lea rax,[r13+M2_VRAM_EOP_OFF]
    shr rax,40
    mov edi,REG_CP_HQD_EOP_BASE_HI
    mov esi,eax
    call amd_gc0_w
    mov edi,REG_CP_HQD_EOP_CNTL
    mov esi,9
    call amd_gc0_w

    call amd_hdp_flush
    mov edi,REG_CP_HQD_ACTIVE
    mov esi,1
    call amd_gc0_w
    call amd_grbm_deselect

    say k_m2a_hqd_ok
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m2_setup_compute_gpuvm() - 4-Level GFXHUB GPUVM with 2 GiB VRAM Huge Pages
;   - VA 0x2000_0000_0000..+0x2FFF: 4 KiB leaves for k_smoke (PTB[0..2])
;   - VA 0x2000_0200_0000..0x2000_7FFF_FFFF: 1,008 x 2 MiB VRAM huge pages
;     mapping 0-based VRAM offsets 0x0200_0000 .. 0x7FFF_FFFF directly!
; ----------------------------------------------------------------------------
amd_m2_setup_compute_gpuvm:
    push rbx
    push rcx
    push r12

    mov edi,REG_GCMC_VM_L1_TLB_CNTL
    call amd_gc0_r
    and eax,~0x00000038
    or eax,0x00000059
    mov esi,eax
    mov edi,REG_GCMC_VM_L1_TLB_CNTL
    call amd_gc0_w

    mov edi,REG_GCVM_L2_CNTL
    call amd_gc0_r
    and eax,~(1 << 6)
    or eax,((1 << 0) | (1 << 8))
    mov esi,eax
    mov edi,REG_GCVM_L2_CNTL
    call amd_gc0_w

    mov edi,REG_GCVM_L2_CNTL2
    mov esi,3
    call amd_gc0_w

    mov edi,REG_CP_DEBUG
    call amd_gc0_r
    or eax,(1 << 15)
    mov esi,eax
    mov edi,REG_CP_DEBUG
    call amd_gc0_w

    ; Zero PDB2, PDB1, PDB0_0, PDB0_1, PTB in VRAM (5 x 4 KiB)
    mov r12,[gpu_bar0]
    lea rdi,[r12+M2_VRAM_PDB2_OFF]
    xor eax,eax
    mov ecx,(5 * 4096) / 8
    rep stosq

    ; PDB2[64] -> PDB1
    mov rax,(M2_VRAM_PDB1_OFF | AMD_PTE_VALID)
    mov [r12 + M2_VRAM_PDB2_OFF + 64*8],rax

    ; Leaf flags for 4 KiB PTB entries: VALID | EXEC | READ | WRITE | IS_PTE
    mov rbx,(AMD_PTE_VALID | AMD_PTE_EXECUTABLE | AMD_PTE_READABLE | AMD_PTE_WRITEABLE)
    mov rax,AMD_PDE_PTE_GFX12
    or rbx,rax

    mov rax,M2_VRAM_CODE_OFF
    or rax,rbx
    mov [r12 + M2_VRAM_PTB_OFF + 0*8],rax
    mov rax,M2_VRAM_KERNARG_OFF
    or rax,rbx
    mov [r12 + M2_VRAM_PTB_OFF + 1*8],rax
    mov rax,M2_VRAM_OUT_OFF
    or rax,rbx
    mov [r12 + M2_VRAM_PTB_OFF + 2*8],rax

%ifdef HAVE_QWEN4
    ; Map 26 GiB of contiguous flat VRAM (0x0200_0000 .. 0x6_7FFF_FFFF) via
    ; 26 x 4 KiB PDB0 pages at M2_VRAM_PTB_POOL_OFF using 2 MiB huge-page leaves
    ; (AMDGPU_PDE_PTE_GFX12 | FRAG(9) | MTYPE_NC(0) | VALID|EXEC|READ|WRITE).
    ;   - PDB0[0][0]       -> M2_VRAM_PTB_OFF (4 KiB leaves for k_smoke)
    ;   - PDB0[0][16..511] -> 496 x 2 MiB huge pages (0x0200_0000 .. 0x3FFF_FFFF)
    ;   - PDB0[1..25][0..511] -> 25 * 512 x 2 MiB huge pages (0x4000_0000 .. 0x6_7FFF_FFFF)
    push rdx
    push rsi
    push rdi
    push r8
    ; Zero 26 x 4 KiB PDB0 pool
    lea rdi,[r12 + M2_VRAM_PTB_POOL_OFF]
    xor eax,eax
    mov ecx,(26 * 4096) / 8
    rep stosq

    ; r8 = 2 MiB huge-page leaf flags (rbx | FRAG(9))
    mov r8,rbx
    or r8,(9 << AMD_PTE_FRAG_SHIFT)

    xor edx,edx                         ; g = 0..25 (GiB index)
.q4_gib_lp:
    cmp edx,26
    jae .q4_gib_done
    mov rsi,rdx
    shl rsi,12
    add rsi,M2_VRAM_PTB_POOL_OFF        ; rsi = PDB0[g] 0-based VRAM offset
    mov rax,rsi
    or rax,AMD_PTE_VALID
    mov [r12 + M2_VRAM_PDB1_OFF + rdx*8],rax

    lea rdi,[r12 + rsi]                 ; CPU ptr to PDB0[g]
    xor ecx,ecx                         ; e = 0..511 (2 MiB entry index)
    test edx,edx
    jnz .q4_ent_lp
    ; PDB0[0][0] -> 4 KiB PTB for k_smoke
    mov rax,(M2_VRAM_PTB_OFF | AMD_PTE_VALID)
    mov [rdi],rax
    mov ecx,16                          ; start huge pages at 32 MiB (0x0200_0000)
.q4_ent_lp:
    cmp ecx,512
    jae .q4_gib_next
    mov rax,rdx
    shl rax,9
    add rax,rcx
    shl rax,21                          ; 0-based VRAM PA (2 MiB aligned)
    or rax,r8                           ; | VALID|EXEC|READ|WRITE|FRAG(9)|IS_PTE
    mov [rdi + rcx*8],rax
    inc ecx
    jmp .q4_ent_lp
.q4_gib_next:
    inc edx
    jmp .q4_gib_lp
.q4_gib_done:
    pop r8
    pop rdi
    pop rsi
    pop rdx
%else
    ; PDB1[0] -> PDB0_0 (1 GiB), PDB1[1] -> PDB0_1 (2nd GiB)
    mov rax,(M2_VRAM_PDB0_0_OFF | AMD_PTE_VALID)
    mov [r12 + M2_VRAM_PDB1_OFF + 0*8],rax
    mov rax,(M2_VRAM_PDB0_1_OFF | AMD_PTE_VALID)
    mov [r12 + M2_VRAM_PDB1_OFF + 1*8],rax

    ; PDB0_0[0] -> PTB (4 KiB pages for k_smoke)
    mov rax,(M2_VRAM_PTB_OFF | AMD_PTE_VALID)
    mov [r12 + M2_VRAM_PDB0_0_OFF + 0*8],rax

    ; Map 1.5 GiB of flat VRAM (0x0200_0000 .. 0x61FF_FFFF = 768 x 2 MiB) via
    ; 768 x 4 KiB PTB pages at M2_VRAM_PTB_POOL_OFF (100%-proven 4 KiB GFX12 PTEs!)
    ;   - 496 PTBs under PDB0_0[16..511] (992 MiB: 0x0200_0000 .. 0x3FFF_FFFF)
    ;   - 272 PTBs under PDB0_1[0..271]  (544 MiB: 0x4000_0000 .. 0x61FF_FFFF)
    push rdx
    push rsi
    push rdi
    xor edx,edx                         ; ptb_idx = 0..767
.ptb_lp:
    cmp edx,768
    jae .ptb_done
    ; ptb_vram_off = M2_VRAM_PTB_POOL_OFF + ptb_idx * 4096
    mov rsi,rdx
    shl rsi,12
    add rsi,M2_VRAM_PTB_POOL_OFF        ; rsi = PTB 0-based VRAM offset

    ; Install PDE in PDB0_0[16+ptb_idx] or PDB0_1[ptb_idx-496]
    mov rax,rsi
    or rax,AMD_PTE_VALID
    cmp edx,496
    jae .in_pdb0_1
    lea rcx,[rdx + 16]
    mov [r12 + M2_VRAM_PDB0_0_OFF + rcx*8],rax
    jmp .fill_ptb
.in_pdb0_1:
    lea rcx,[rdx - 496]
    mov [r12 + M2_VRAM_PDB0_1_OFF + rcx*8],rax

.fill_ptb:
    ; Fill 512 x 4 KiB leaf PTEs for VRAM range [(16 + ptb_idx)*2M .. +2M]
    lea rdi,[r12 + rsi]                 ; CPU ptr to this PTB
    lea rax,[rdx + 16]
    shl rax,21                          ; base 0-based VRAM offset (2 MiB aligned)
    or rax,rbx                          ; | VALID | EXEC | READ | WRITE | IS_PTE
    mov ecx,512
.pte_lp:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .pte_lp

    inc edx
    jmp .ptb_lp
.ptb_done:
    pop rdi
    pop rsi
    pop rdx
%endif

    call amd_hdp_flush

    ; Program GCVM_CONTEXT0 (depth=3, 0x03FFFC07)
    mov edi,REG_GCVM_CTX0_PT_BASE_LO
    mov esi,(M2_VRAM_PDB2_OFF | AMD_PTE_VALID)
    call amd_gc0_w
    mov edi,REG_GCVM_CTX0_PT_BASE_HI
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_GCVM_CTX0_PT_START_LO
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_GCVM_CTX0_PT_START_HI
    xor esi,esi
    call amd_gc0_w
    mov edi,REG_GCVM_CTX0_PT_END_LO
    mov esi,0xFFFFFFFF
    call amd_gc0_w
    mov edi,REG_GCVM_CTX0_PT_END_HI
    mov esi,0x00000007
    call amd_gc0_w
    mov edi,REG_GCVM_CONTEXT0_CNTL
    mov esi,0x03FFFC07
    call amd_gc0_w

    ; Flush GFXHUB VMID 0 TLB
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
    mov esi,1
    call amd_gc0_w
    mov ebx,100
.tlb_ack:
    mov edi,REG_GCVM_INV_ENG0_ACK
    call amd_gc0_r
    test eax,1
    jnz .tlb_done
    dec ebx
    jnz .tlb_ack
.tlb_done:
    mov edi,REG_GCVM_INV_ENG0_SEM
    xor esi,esi
    call amd_gc0_w
    call amd_hdp_flush

    pop r12
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m2_init() - Direct MEC HQD + PM4 + Wave32 k_smoke -> invoke M3-AMD
; ----------------------------------------------------------------------------
amd_m2_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    say k_m2a_banner

    call amd_m2_enable_mec
    call amd_m2_activate_hqd

    mov r12,[gpu_bar0]
    mov r13,[amd_fb_start]

    ; --- Test 1: PM4 NOP + RELEASE_MEM fence ---
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0021000
    mov dword [rdi+1*4], 0
    mov dword [rdi+2*4], 0
    mov dword [rdi+3*4], 0
    mov rsi,rdi
    mov ecx,4
    call amd_m2_ring_append

    mov edi,3000
    call amd_m2_fence_kick_wait
    test eax,eax
    jz .nop_fail
    say k_m2a_nop_ok

    ; --- Test 2: PM4 WRITE_DATA (16 dwords) + RELEASE_MEM ---
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0123700
    mov dword [rdi+1*4], ((5 << 8) | (1 << 20))
    lea rax,[r13+M2_VRAM_WDATA_OFF]
    mov [rdi+2*4], eax
    shr rax,32
    mov [rdi+3*4], eax
    xor ecx,ecx
.wd_fill:
    mov eax,0xCAFE0000
    add eax,ecx
    mov [rdi + 16 + rcx*4],eax
    inc ecx
    cmp ecx,16
    jb .wd_fill
    mov rsi,rdi
    mov ecx,20
    call amd_m2_ring_append

    mov edi,3000
    call amd_m2_fence_kick_wait
    test eax,eax
    jz .wd_fail

    xor ecx,ecx
.wd_chk:
    mov eax,0xCAFE0000
    add eax,ecx
    cmp [r12 + M2_VRAM_WDATA_OFF + rcx*4],eax
    jne .wd_fail
    inc ecx
    cmp ecx,16
    jb .wd_chk
    say k_m2a_wd_ok

    ; --- Test 3: Enable 2 GiB 4-level GFXHUB GPUVM & dispatch Wave32 k_smoke ---
    call amd_m2_setup_compute_gpuvm

    lea rdi,[r12+M2_VRAM_CODE_OFF]
    lea rsi,[amd_m2_k_smoke]
    mov ecx,10
    rep movsd

    mov rax,M2_VA_OUT
    mov [r12+M2_VRAM_KERNARG_OFF+0],rax
    mov dword [r12+M2_VRAM_KERNARG_OFF+8],0x1000

    lea rdi,[r12+M2_VRAM_OUT_OFF]
    xor eax,eax
    mov ecx,128
    rep stosq
    call amd_hdp_flush

    call amd_m2_emit_acquire
    mov rdi,M2_VA_CODE
    mov rsi,M2_VA_KERNARG
    mov edx,1
    mov ecx,256
    mov r8d,0xE00F0000
    mov r9d,0x00000084
    call amd_m2_queue_dispatch

    mov edi,3000
    call amd_m2_fence_kick_wait
    test eax,eax
    jz .disp_fail

    xor ecx,ecx
.chk_out:
    lea eax,[rcx + rcx*2 + 0x1000]
    mov edx,[r12 + M2_VRAM_OUT_OFF + rcx*4]
    cmp edx,eax
    jne .out_mismatch
    inc ecx
    cmp ecx,256
    jb .chk_out

    say k_m2a_pass
    mov eax,[r12 + M2_VRAM_OUT_OFF + 0]
    movzx rsi,eax
    lea rdi,[k_m2a_o0]
    call amd_field_reg
    mov eax,[r12 + M2_VRAM_OUT_OFF + 255*4]
    movzx rsi,eax
    lea rdi,[k_m2a_o255]
    call amd_field_reg
    call nl

%ifdef HOTSWAP_TEST
    ; Queue and GPUVM are up: run the live kernel hot-swap test (amd_hotswap.inc)
    call amd_hotswap_run
%elifdef HAVE_QWEN4
    ; Proceed directly into Bare-Metal Qwen4-35B-A3B Inference if GGUF shards loaded!
    call amd_qwen4_run
%else
    ; Proceed directly into M3-AMD Bare-Metal Qwen3-0.6B Inference if MODEL.DAT loaded!
    call amd_m3_run
%endif
    jmp .done

.out_mismatch:
    push rdx
    push rax
    movzx rsi,ecx
    lea rdi,[k_m2a_mis]
    call amd_field_reg
    pop rsi
    lea rdi,[k_m2a_exp]
    call amd_field_reg
    pop rsi
    lea rdi,[k_m2a_got]
    call amd_field_reg
    call nl
    jmp .done

.nop_fail:
    say k_m2a_nop_fail
    jmp .done
.wd_fail:
    say k_m2a_wd_fail
    jmp .done
.disp_fail:
    say k_m2a_disp_fail

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

align 4, db 0
amd_m2_k_smoke:
    dd 0xf400a000, 0xf8000000
    dd 0xbfc70000
    dd 0xd60b0001, 0x00090700
    dd 0x30000082
    dd 0xee068000, 0x00800000, 0x00000000
    dd 0xbfb00000

%ifdef HAVE_QWEN4
k_m2a_banner:    db 'M2-AMD: Starting Direct MEC HQD (256K Ring + 26 GiB Huge-Page GPUVM) + k_smoke...',13,10,0
%else
k_m2a_banner:    db 'M2-AMD: Starting Direct MEC HQD (64K Ring + 2 GiB GPUVM) + k_smoke...',13,10,0
%endif
k_m2a_mec:       db '  GFX: MEC RS64 enabled CP_MEC_RS64_CNTL=',0
k_m2a_hqd_ok:    db '  Compute: Direct MEC pipe0/queue0 HQD ACTIVE (64K ring, VMID0, DB=0x6)',13,10,0
k_m2a_nop_ok:    db '  PASS: PM4 NOP + RELEASE_MEM fence signaled',13,10,0
k_m2a_nop_fail:  db '  FAIL: PM4 NOP + RELEASE_MEM fence timeout',13,10,0
k_m2a_wd_ok:     db '  PASS: PM4 WRITE_DATA 16/16 dwords verified',13,10,0
k_m2a_wd_fail:   db '  FAIL: PM4 WRITE_DATA timeout or mismatch',13,10,0
k_m2a_disp_fail: db '  FAIL: Wave32 k_smoke DISPATCH_DIRECT fence timeout',13,10,0
k_m2a_mis:       db '  FAIL: k_smoke mismatch tid=',0
k_m2a_exp:       db ' exp=',0
k_m2a_got:       db ' got=',0
k_m2a_pass:      db '*** M2-AMD PASS: 256/256 GFX1201 WAVE32 THREADS VERIFIED (ZERO LINUX!) ***',0
k_m2a_o0:        db ' out[0]=',0
k_m2a_o255:      db ' out[255]=',0
