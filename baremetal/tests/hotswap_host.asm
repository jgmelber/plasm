; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; baremetal/tests/hotswap_host.asm - host the bare-metal hot-swap path in a Linux process
; CPU-only test fixture for test_hotswap_bm.py. It %includes the real bare-metal
; sources (amd_gpuvm.asm, amd_m2.inc, amd_hotswap.inc with the flat hot-swap core
; and hs_e2e.inc), exactly as BOOTX64_HOTSWAP.EFI does, and replaces only what
; touches hardware:
;   BAR0 (VRAM), BAR2 (doorbell)   memory the test allocates (gpu_bar0, gpu_bar1)
;   MMIO register access           a table (bm_gc_regs); TLB invalidate requests reach the hook
;   HDP flush, delays, console     events to the Python device model (bm_hook)
;
; bm_test_main() runs amd_m2_init: MEC/HQD bring-up, the M2 self tests, GPUVM setup
; and then amd_hotswap_run. Returns the number of failed hot-swap checks (0 = pass,
; -2 = the hot-swap test never ran).
; For the ring tests, after bm_test_main:
;   bm_ring_flood(edi=packets, esi=kick every n, 0 = never) -> eax = packets appended
;       appends numbered WRITE_DATA packets of varying length through amd_m2_ring_append,
;       the routine under test, until one is refused. bm_flood_data != 0: every packet has
;       that many data dwords (1..60) instead
;   bm_ring_sync() -> eax (1 fence arrived, 0 timeout)       amd_m2_fence_kick_wait
;   bm_hs_flood(edi=dispatches) -> eax = dispatches queued; bm_hs_status = status of the last call
;       hs_enqueue of the published golden, without a sync in between
;   bm_hs_sync() -> rax                                       hs_sync
;   bm_ring_reset() -> eax (0 the lost batch is over, -1 the ring is not drained)   amd_m2_batch_reset
; and the core itself (hs_stage, hs_commit, hs_rollback, hs_rollback_all, hs_quiesce, hs_release,
; hs_enqueue, hs_sync: SysV, as hotswap_core.asm documents them) on the context, the bundles and the
; receipts of the end-to-end test (ht_ctx, ht_gen0..3, ht_rc0..3), for the swap/* scenarios.
;
; For the engine tests, after bm_test_main: the queue routines of the existing engines, taken from
; their sources (engine_paths.inc, written by test_hotswap_bm.py from amd_m3.inc and from one of
; amd_qwen4.inc, amd_qwen4_dflash2.inc, amd_qwen4_exl3_int8.inc, amd_qwen4_exl3_int8_b16.inc)
;   bm_q4_start(rdi=VRAM offset of the arena) -> rax        q4_init_sh_state on an idle queue state
;   bm_q4_batch(edi=dispatches, esi=number of the first) -> rax; bm_q4_done = dispatches queued
;       q4_ka_alloc + q4_dispatch_b for each: dispatch j runs kernel j & 1 with 32 << (j & 1) threads
;       and writes j to out[j]
;   bm_q4_flush() -> rax                                      q4_flush_ring
;       rax = 0, or the code the engine ended with in q4_fatal (which halts the machine)
;   bm_m3_forward(edi=token, esi=position, edx=with logits) -> eax    amd_m3_forward
; ============================================================================

bits 64
default rel

%define GUEST 1
%define HOTSWAP_TEST 1

; constants the included drivers take from amd_probe.inc / amd_m1.inc
%define AMD_IP_GC           0
%define AMDFW_ID_GC_MEC     7
%define AMDFW_ID_GC_ME      8
%define AMDFW_ID_GC_PFP     9
%define REG_RLC_CNTL        0x4C00

%define BM_REG_TLB_REQ      0x1647          ; GCVM_INVALIDATE_ENG0_REQ (checked against amd_m2.inc below)

%define BM_EV_EMIT          1               ; arg = byte for the console
%define BM_EV_DELAY         2               ; arg = milliseconds: the GPU gets time to run
%define BM_EV_HDP           3               ; host data path flush
%define BM_EV_TLB           4               ; VMID 0 TLB invalidate request

%macro say 1
    lea rdi,[%1]
    call puts
%endmacro

section .data
global bm_hook
bm_hook:        dq 0                        ; long hook(long event, long arg)

section .text
global bm_test_main, bm_ring_flood, bm_ring_sync, bm_hs_flood, bm_hs_sync, bm_ring_reset
global hs_stage, hs_commit, hs_rollback, hs_rollback_all, hs_quiesce, hs_release, hs_enqueue, hs_sync
global ht_gen0, ht_gen1, ht_gen2, ht_gen3, ht_rc0, ht_rc1, ht_rc2, ht_rc3
global bm_q4_start, bm_q4_batch, bm_q4_flush, bm_m3_forward

; bm_event(edi=event, rsi=arg): preserves every register
bm_event:
    push rbp
    mov rbp,rsp
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    and rsp,-16
    sub rsp,512
    fxsave [rsp]
    call [bm_hook]
    fxrstor [rsp]
    mov r11,[rbp-72]
    mov r10,[rbp-64]
    mov r9,[rbp-56]
    mov r8,[rbp-48]
    mov rdi,[rbp-40]
    mov rsi,[rbp-32]
    mov rdx,[rbp-24]
    mov rcx,[rbp-16]
    mov rax,[rbp-8]
    mov rsp,rbp
    pop rbp
    ret

; --- console (same contracts as efi/console.inc) ------------------------------------
emit:                                       ; al = byte
    push rdi
    push rsi
    movzx esi,al
    mov edi,BM_EV_EMIT
    call bm_event
    pop rsi
    pop rdi
    ret

nl:
    push rax
    mov al,13
    call emit
    mov al,10
    call emit
    pop rax
    ret

puts:                                       ; rdi = zstr
    push rax
    push rdi
.char:
    mov al,[rdi]
    test al,al
    jz .done
    call emit
    inc rdi
    jmp .char
.done:
    pop rdi
    pop rax
    ret

hex:                                        ; rax = value: "0x" + at least one digit
    push rax
    push rbx
    push rcx
    push rdx
    mov rbx,rax
    mov al,'0'
    call emit
    mov al,'x'
    call emit
    mov ecx,60
.skip:
    test ecx,ecx
    jz .digit
    mov rdx,rbx
    shr rdx,cl
    and edx,0xF
    jnz .digit
    sub ecx,4
    jmp .skip
.digit:
    mov rdx,rbx
    shr rdx,cl
    and edx,0xF
    lea eax,[rdx+'0']
    cmp edx,10
    jb .out
    lea eax,[rdx+'a'-10]
.out:
    call emit
    sub ecx,4
    jns .digit
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

putdec64:                                   ; rax = value
    push rax
    push rbx
    push rcx
    push rdx
    sub rsp,32
    mov rbx,rsp
    xor ecx,ecx
    mov r8d,10
.div:
    xor edx,edx
    div r8
    add dl,'0'
    mov [rbx+rcx],dl
    inc ecx
    test rax,rax
    jnz .div
.print:
    dec ecx
    mov al,[rbx+rcx]
    call emit
    test ecx,ecx
    jnz .print
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

amd_field_reg:                              ; rdi = label, rsi = value
    push rsi
    call puts
    pop rax
    jmp hex

; --- hardware access ------------------------------------------------------------------
; amd_wreg32_ip(edi=ip slot, esi=segment, edx=register, ecx=value)
amd_wreg32_ip:
    test edi,edi
    jnz .done                               ; only the GC block is modelled
    and esi,1
    shl esi,16
    and edx,0xFFFF
    or edx,esi
    lea r10,[bm_gc_regs]
    mov [r10+rdx*4],ecx
    cmp edx,BM_REG_TLB_REQ                  ; segment 0
    jne .done
    mov edi,BM_EV_TLB
    mov esi,ecx
    call bm_event
.done:
    ret

; amd_rreg32_ip(edi=ip slot, esi=segment, edx=register) -> eax
amd_rreg32_ip:
    xor eax,eax
    test edi,edi
    jnz .done
    and esi,1
    shl esi,16
    and edx,0xFFFF
    or edx,esi
    lea r10,[bm_gc_regs]
    mov eax,[r10+rdx*4]
.done:
    ret

amd_hdp_flush:
    sfence
    mov edi,BM_EV_HDP
    xor esi,esi
    jmp bm_event

amd_delay_ms:                               ; edi = milliseconds
    push rsi
    mov esi,edi
    mov edi,BM_EV_DELAY
    call bm_event
    pop rsi
    ret

amd_fw_blob_ptr:                            ; no firmware bundle here: the caller skips the PC setup
    xor eax,eax
    ret

%include "drivers/amd_gfx12/amd_gpuvm.asm"
%include "drivers/amd_gfx12/amd_m2.inc"
%include "drivers/amd_gfx12/amd_hotswap.inc"

%if BM_REG_TLB_REQ != REG_GCVM_INV_ENG0_REQ
%error "hotswap_host.asm: BM_REG_TLB_REQ is not the TLB invalidate request register of amd_m2.inc"
%endif

bm_test_main:
    sub rsp,8
    mov dword [hsbm_result],-2
    call amd_m2_init
    mov eax,[hsbm_result]
    add rsp,8
    ret

; bm_ring_flood(edi=packets, esi=kick interval) -> eax = packets appended before the first refusal
; Packet k: WRITE_DATA of 1 + (k % 7) dwords (or of bm_flood_data dwords, when that is set) to the
; M2 WRITE_DATA page, every data dword = BM_FLOOD_MARK | sequence number, so the device model can
; tell that each packet ran once, in order and unchanged.
%define BM_FLOOD_MARK   0x5EC00000
%define BM_FLOOD_MAX    60                  ; data dwords: with the 4 header dwords one 64-dword packet
bm_ring_flood:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,264                             ; one packet: 4 header dwords + up to BM_FLOOD_MAX data dwords
    mov r12d,edi
    mov r13d,esi
    xor ebx,ebx
.next:
    cmp ebx,r12d
    jae .done
    mov eax,[bm_flood_seq]
    xor edx,edx
    mov ecx,7
    div ecx
    lea r14d,[rdx+1]                        ; data dwords of this packet
    mov eax,[bm_flood_data]
    test eax,eax
    jz .sized
    mov r14d,BM_FLOOD_MAX
    cmp eax,r14d
    cmovb r14d,eax
.sized:
    lea eax,[r14+2]                         ; PACKET3 count = body dwords - 1 = (3 + data) - 1
    shl eax,16
    or eax,0xC0003700
    mov [rsp],eax
    mov dword [rsp+4],((5 << 8) | (1 << 20)) ; destination memory, confirm the write
    mov rax,[amd_fb_start]
    add rax,M2_VRAM_WDATA_OFF
    mov [rsp+8],eax
    shr rax,32
    mov [rsp+12],eax
    mov eax,[bm_flood_seq]
    or eax,BM_FLOOD_MARK
    xor ecx,ecx
.data:
    mov [rsp+16+rcx*4],eax
    inc ecx
    cmp ecx,r14d
    jb .data
    mov rsi,rsp
    lea ecx,[r14+4]
    call amd_m2_ring_append
    test eax,eax
    jnz .done                               ; refused: no room in the ring
    inc dword [bm_flood_seq]
    inc ebx
    test r13d,r13d
    jz .next
    mov eax,ebx
    xor edx,edx
    div r13d
    test edx,edx
    jnz .next
    call amd_m2_ring_kick
    jmp .next
.done:
    mov eax,ebx
    add rsp,264
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

bm_ring_sync:
    sub rsp,8
    mov edi,3000
    call amd_m2_fence_kick_wait
    add rsp,8
    ret

; bm_hs_flood(edi=dispatches) -> eax = dispatches queued before the first refusal
bm_hs_flood:
    push rbx
    push r12
    sub rsp,8
    mov r12d,edi
    xor ebx,ebx
.next:
    cmp ebx,r12d
    jae .done
    lea rdi,[ht_ctx]
    mov esi,HT_SLOT
    mov rdx,[ht_kernarg_gpu]
    mov ecx,1                               ; one element: one workgroup
    mov r8d,HS_BAR_DEFAULT
    xor r9d,r9d
    call hs_enqueue
    mov [bm_hs_status],rax
    test rax,rax
    jnz .done
    inc ebx
    jmp .next
.done:
    mov eax,ebx
    add rsp,8
    pop r12
    pop rbx
    ret

bm_hs_sync:
    sub rsp,8
    lea rdi,[ht_ctx]
    call hs_sync
    add rsp,8
    ret

bm_ring_reset:
    sub rsp,8
    call amd_m2_batch_reset
    add rsp,8
    ret

; --- the queue routines of the existing engines ---------------------------------------------------
; engine_paths.inc: q4_flush_ring, q4_ka_alloc, q4_init_sh_state, q4_dispatch_b and what they call
; (one of the four Qwen4 engines), amd_m3_forward (amd_m3.inc) - the text the EFI images are
; assembled from. The state they use is declared below as efi/state.inc declares it.

; q4_fatal(rdi = code): the engine prints the code and halts the machine. Here the routine of this
; file that entered the engine returns the code.
q4_fatal:
    mov rax,rdi
    mov rsp,[bm_engine_sp]
    jmp bm_engine_leave

; what the fence-timeout report of the dflash2 and exl3 engines names (they do not get that far here)
%define DF_KID_DYN_CONV 0
k_df_to_hdr:        db 'fence timeout: fence=',0
k_df_to_exp:        db ' expected=',0
k_df_to_rptr:       db ' rptr=',0
k_df_to_wptr:       db ' wptr=',0

%include "engine_paths.inc"

%macro BM_ENGINE_ENTER 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [bm_engine_sp],rsp
%endmacro

bm_engine_leave:                            ; rax = result
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; bm_q4_start(rdi = VRAM offset of the engine's arena): what amd_qwen4_run does before its first dispatch
bm_q4_start:
    BM_ENGINE_ENTER
    mov rax,[gpu_bar0]
    add rax,rdi
    mov [q4_arena_cpu],rax
    mov rax,M2_VA_BASE
    add rax,rdi
    mov [q4_arena_va],rax
    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
    call q4_init_sh_state
    xor eax,eax
    jmp bm_engine_leave

; bm_q4_batch(edi = dispatches, esi = number of the first one). Dispatch j: the kernarg slot of
; q4_ka_alloc holds {out + 4j, j, 1} for the test kernel (it writes j to out[j]); kernel j & 1 of
; q4_k_meta, 32 << (j & 1) threads in one workgroup, so that every dispatch programs another kernel
; and another workgroup size than the one before it.
bm_q4_batch:
    BM_ENGINE_ENTER
    mov r12d,edi
    mov r13d,esi
    mov dword [bm_q4_done],0
.next:
    cmp [bm_q4_done],r12d
    jae .done
    call q4_ka_alloc                        ; r9 = the slot through BAR0, [q4_cur_ka_va] = its GPU address
    mov eax,[bm_q4_done]
    add eax,r13d
    mov rdx,[bm_q4_out_va]
    lea rdx,[rdx+rax*4]
    mov [r9+0],rdx
    mov [r9+8],eax
    mov dword [r9+12],1
    mov edi,eax
    and edi,1                               ; kernel
    mov ecx,edi
    mov eax,32
    shl eax,cl
    mov ecx,eax                             ; threads per workgroup
    mov edx,1                               ; workgroups
    mov r8d,1                               ; barrier
    call q4_dispatch_b
    inc dword [bm_q4_done]
    jmp .next
.done:
    xor eax,eax
    jmp bm_engine_leave

bm_q4_flush:
    BM_ENGINE_ENTER
    call q4_flush_ring
    xor eax,eax
    jmp bm_engine_leave

bm_m3_forward:
    BM_ENGINE_ENTER
    mov esi,esi                             ; amd_m3_forward compares the position as a qword
    call amd_m3_forward
    jmp bm_engine_leave

section .bss align=64
global gpu_bar0, gpu_bar1, amd_fb_start, bm_gc_regs, bm_hs_status, amd_m2_wptr, amd_m2_rfloor, bm_flood_data
global amd_m2_fence_seq, amd_m2_batch_err, bm_q4_out_va, bm_q4_done, ht_ctx
global q4_ka_idx, q4_queued_disps, q4_last_kid, q4_last_block_x, q4_k_meta
global m3_vocab_size, m3_max_seq, amd_m3_state_cpu, amd_m3_pm4_dec_dw, amd_m3_pm4_pref_dw, amd_m3_pm4_buf
    HSBM_BSS
gpu_bar0:           resq 1
gpu_bar1:           resq 1
amd_fb_start:       resq 1
bm_hs_status:       resq 1
bm_flood_seq:       resd 1
bm_flood_data:      resd 1                  ; 0, or the data dwords of every flood packet
                    resd 1
; the M2 queue state of efi/state.inc
amd_m2_wptr:        resq 1
amd_m2_fence_seq:   resq 1
amd_m2_pkt_buf:     resd 64
amd_m2_rfloor:      resq 1
amd_m2_mark_seq:    resq 1
amd_m2_mark_wptr:   resq 1
amd_m2_force_seq:   resq 1
amd_m2_force_wptr:  resq 1
amd_m2_ring_dead:   resd 1
amd_m2_batch_err:   resd 1
; the engine tests
bm_engine_sp:       resq 1                  ; stack pointer of the routine that entered the engine, for q4_fatal
bm_q4_out_va:       resq 1                  ; GPU address of the outputs of the bm_q4_batch dispatches
bm_q4_done:         resd 1
                    resd 1
; the Qwen4 queue state of efi/state.inc (the q4_ib_* part: engines that also record indirect buffers)
q4_ib_rec_mode:     resd 1
q4_ib_ka_idx:       resd 1
q4_ib_pm4_dw:       resd 1
                    resd 1
q4_ib_pm4_cpu:      resq 1
q4_ib_ka_cpu:       resq 1
q4_ib_ka_va:        resq 1
q4_arena_cpu:       resq 1
q4_arena_va:        resq 1
q4_cur_ka_va:       resq 1
q4_ka_idx:          resq 1
q4_queued_disps:    resd 1
q4_last_kid:        resd 1
q4_last_block_x:    resd 1
                    resd 1
q4_k_meta:          resq 128 * 4
; the M3 state amd_m3_forward uses (amd_m3.inc)
m3_vocab_size:      resd 1
m3_max_seq:         resd 1
                    resq 1
amd_m3_state_cpu:   resq 1
amd_m3_pm4_dec_dw:  resd 1
amd_m3_pm4_pref_dw: resd 1
amd_m3_pm4_buf:     resd 65536
bm_gc_regs:         resd 2 * 0x10000        ; GC registers, [segment][dword offset]
