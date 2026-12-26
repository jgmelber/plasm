; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1151/runtime/kfd_kprof.inc - opt-in per-kernel GPU time for the gfx1151 PM4 runtime.
;
; Build kfd.asm with -DKFD_KPROF (build_qwen4.sh: KPROF=1). Off by default: kfd.asm then does not
; include this file and its hooks expand to nothing, so kfd.o is byte-identical to the plain build.
;
; tools/prof/plasm_prof.asm needs AQL signals; this runtime drives a PM4 ring, so it records
; GPU timestamps itself:
;   - the first dispatch of a batch is preceded by a marker RELEASE_MEM (slot desc = 0);
;   - every DISPATCH_DIRECT is followed by RELEASE_MEM(BOTTOM_OF_PIPE_TS, DATA_SEL=3), which
;     writes the 64-bit GPU clock counter into the next slot when the dispatch has drained;
;   - kfd_sync, once its fence has landed, walks the slots and adds ts[i] - ts[i-1] to the
;     per-descriptor totals (so a dispatch is charged its barrier wait as well as its run time);
;   - kfd_fini prints one line per descriptor to stderr:
;       KPROF <desc_va> <dispatches> <gpu_ticks>
;     plus "KPROF_DROPPED <n>" for dispatches beyond the slot buffer of one batch.
; arch/gfx1151/tools/kprof_report.py maps desc_va to kernel names (KSLOT_* table) and ticks to
; time (gfx11 GPU clock counter: 100 MHz).
; Dispatches of one batch without a barrier may overlap; their split of the time is approximate.
; ============================================================================

%ifdef KFD_KPROF

%define KPROF_SLOTS        65536            ; timestamps per batch (between two kfd_sync)
%define KPROF_TAB          512              ; distinct kernel descriptors
%define KPROF_EOP_DW1      0x00000528       ; EVENT BOTTOM_OF_PIPE_TS(0x28) | INDEX(5), no GCR action
%define KPROF_EOP_DW2      0x60000000       ; DATA_SEL(3) = 64-bit GPU clock counter, INT_SEL(0), DST_SEL(0)

section .rodata
kp_m_tag:       db 'KPROF ',0
kp_m_drop:      db 'KPROF_DROPPED ',0
kp_m_sp:        db ' ',0
kp_m_nl:        db 10,0

section .bss align=16                       ; same attributes as kfd.asm's .bss; 8-byte fields first
kp_ts_va:       resq 1                      ; GTT (coherent, uncached) KPROF_SLOTS x u64
kp_dropped:     resq 1
kp_desc:        resq KPROF_SLOTS            ; descriptor of each slot (0 = batch marker)
kp_tab_desc:    resq KPROF_TAB
kp_tab_cnt:     resq KPROF_TAB
kp_tab_ticks:   resq KPROF_TAB
kp_n:           resd 1                      ; slots used in the current batch
kp_ntab:        resd 1
resd 2

section .text

; kp_alloc: once, after the queue has started (kfd_queue_start_rc: a KFD mapping made before the queue
; exists brings the queue-start fault back). Clobbers caller-saved regs only.
kp_alloc:
    cmp qword [kp_ts_va],0
    jne .ok
    mov rdi,KPROF_SLOTS * 8
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    mov [kp_ts_va],rax
.ok:
    ret

; kp_emit: append RELEASE_MEM(timestamp) at [rbx + rbp*4], record rdx as the slot's descriptor.
; In: rbx ring ptr, ebp dwords emitted, rdx desc (0 = marker). Clobbers rax, rdx, r11.
kp_emit:
    mov r11,[kp_ts_va]
    test r11,r11
    jz .skip
    mov eax,[kp_n]
    cmp eax,KPROF_SLOTS
    jae .drop
    inc dword [kp_n]
    lea r11,[kp_desc]
    mov [r11 + rax*8],rdx
    mov r11,[kp_ts_va]
    lea r11,[r11 + rax*8]
    mov dword [rbx + rbp*4 +  0], PM4_RELEASE_MEM_HDR
    mov dword [rbx + rbp*4 +  4], KPROF_EOP_DW1
    mov dword [rbx + rbp*4 +  8], KPROF_EOP_DW2
    mov dword [rbx + rbp*4 + 12], r11d
    shr r11,32
    mov dword [rbx + rbp*4 + 16], r11d
    mov dword [rbx + rbp*4 + 20], 0
    mov dword [rbx + rbp*4 + 24], 0
    mov dword [rbx + rbp*4 + 28], 0
    add ebp,8
    ret
.drop:
    test rdx,rdx
    jz .skip
    inc qword [kp_dropped]
.skip:
    ret

; kp_collect: after the batch fence has landed. Preserves all regs except flags.
kp_collect:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    mov ecx,[kp_n]
    mov dword [kp_n],0
    mov rsi,[kp_ts_va]
    test rsi,rsi
    jz .done
    xor r8d,r8d                 ; i
    xor edi,edi                 ; prev ts (0: none yet)
.lp:
    cmp r8d,ecx
    jae .done
    lea rax,[kp_desc]
    mov rdx,[rax + r8*8]        ; desc
    mov rax,[rsi + r8*8]        ; ts
    inc r8d
    mov rbx,rdi
    mov rdi,rax
    test rdx,rdx
    jz .lp                      ; marker: only sets prev
    test rbx,rbx
    jz .lp                      ; no reference timestamp
    sub rax,rbx                 ; ticks for this dispatch
    ; find or add descriptor
    push rcx
    mov ecx,[kp_ntab]
    xor ebx,ebx
.find:
    cmp ebx,ecx
    jae .add
    lea r9,[kp_tab_desc]
    cmp [r9 + rbx*8],rdx
    je .hit
    inc ebx
    jmp .find
.add:
    cmp ecx,KPROF_TAB
    jae .full
    lea r9,[kp_tab_desc]
    mov [r9 + rbx*8],rdx
    inc dword [kp_ntab]
.hit:
    lea r9,[kp_tab_cnt]
    inc qword [r9 + rbx*8]
    lea r9,[kp_tab_ticks]
    add [r9 + rbx*8],rax
    pop rcx
    jmp .lp
.full:
    inc qword [kp_dropped]
    pop rcx
    jmp .lp
.done:
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; kp_puts(rdi = zstr) / kp_puthex(rdi = u64): stderr, so a serve build's stdout stays clean.
kp_puts:
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,2
    mov eax,SYS_write
    syscall
    ret

kp_puthex:
    sub rsp,24
    mov ecx,16
    mov rsi,rsp
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    mov rdi,rsp
    call kp_puts
    add rsp,24
    ret

; kp_report: one line per descriptor, then the drop count. Preserves rbx, r12.
kp_report:
    push rbx
    push r12
    xor ebx,ebx
.lp:
    cmp ebx,[kp_ntab]
    jae .tail
    lea rdi,[kp_m_tag]
    call kp_puts
    lea r12,[kp_tab_desc]
    mov rdi,[r12 + rbx*8]
    call kp_puthex
    lea rdi,[kp_m_sp]
    call kp_puts
    lea r12,[kp_tab_cnt]
    mov rdi,[r12 + rbx*8]
    call kp_puthex
    lea rdi,[kp_m_sp]
    call kp_puts
    lea r12,[kp_tab_ticks]
    mov rdi,[r12 + rbx*8]
    call kp_puthex
    lea rdi,[kp_m_nl]
    call kp_puts
    inc ebx
    jmp .lp
.tail:
    lea rdi,[kp_m_drop]
    call kp_puts
    mov rdi,[kp_dropped]
    call kp_puthex
    lea rdi,[kp_m_nl]
    call kp_puts
    pop r12
    pop rbx
    ret

; Hooks used by kfd.asm
%macro KPROF_ALLOC 0
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    push r10
    push r11
    call kp_alloc
    pop r11
    pop r10
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
%endmacro
%macro KPROF_MARK_BATCH 0               ; in kfd_enqueue before the acquire; eax, rdx, r11 are free
    cmp dword [queued_disps],0
    jne %%no
    xor edx,edx
    call kp_emit
%%no:
%endmacro
%macro KPROF_AFTER_DISPATCH 0           ; in kfd_enqueue after DISPATCH_DIRECT; rdi = desc
    mov rdx,rdi
    call kp_emit
%endmacro
%macro KPROF_COLLECT 0
    call kp_collect
%endmacro
%macro KPROF_REPORT 0
    call kp_report
%endmacro

%endif
