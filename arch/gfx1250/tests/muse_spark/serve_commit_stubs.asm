; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

section .bss
sv_synth_al_x100: resd 1
sv_cb_synth_acc: resd 256
sv_cb_preds: resd 20
sv_tx_buf: resb 512
sv_def_n: resd 1
sv_def_cur: resq 1
sv_def_buf: resb SV_DEF_SZ
sv_def_rec: resb (SV_DEF_MAX * 16)
sv_req_start: resq 1
sv_cb_df_ctx_idx: resd 8
sv_cb_df_ctx_meta: resq 8
sv_cb_sched: resq 1
global writes,fail
writes: resd 1
fail: resd 1
global queued,streamed,sv_cb_df_ctx_idx,sv_cb_df_ctx_meta
queued: resd 1
streamed: resd 8
section .data
g_dflash2_dir: dq 1
section .text
global perform
sv_synth_draw:
    ud2  ; synthetic acceptance must stay off in output tests
sv_df_ring_on_write:
    sub edx,esi
    mov [queued],edx
    ret
sv_fmt_sse_chunk:
    lea rax,[sv_def_buf]
    mov rcx,rdi
    sub rcx,rax
    mov [streamed+rcx],edx
    lea rax,[rdi+4]
    ret
plasm_http_write_all:
    inc dword [writes]
    mov rax,rdx
    cmp dword [fail],0
    je .done
    mov rax,-32
.done:
    ret
perform:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,56
    mov rbp,rdi
    mov r14,rsi
    mov rbx,rdx
    mov [sv_synth_al_x100],r8d
    mov r13d,[rbp+SchedReq.slot_idx]
    mov dword [sv_cb_synth_acc+r13*4],0
    mov [rsp+24],r9d
    mov dword [rsp+20],9
    mov dword [rsp+4],3
    mov dword [rsp+8],0
    mov qword [sv_def_cur],0
    mov dword [sv_def_n],0
    lea rdi,[sv_cb_preds+24]
    mov rsi,rcx
    mov ecx,8
    rep movsd
; INSERT_DECODE
    mov eax,edx
    shl ecx,8
    or eax,ecx
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
section .note.GNU-stack noalloc noexec nowrite progbits

section .text
global check_pf
check_pf:
    push rbx
    push r14
    push r15
    sub rsp,32
    mov rbx,rdi
    mov r14,rsi
    mov r15d,edx
; INSERT_PREFILL
.pf_step_comp:
    mov eax,[rsp+28]
    add rsp,32
    pop r15
    pop r14
    pop rbx
    ret
