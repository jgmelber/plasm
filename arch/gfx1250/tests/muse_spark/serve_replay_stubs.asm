; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Single-request driver for the real host batch and completion code.
; Only the scheduler, radix tree and page allocator are linked.
section .data
cb_v16_atom_min_kv: dd 0
global g_dflash2_dir
g_dflash2_dir: dq 1
section .bss
global sv_cb_sched, sv_cb_batch, sv_cb_sched_reqs, sv_cb_req_st
global sv_cb_preds, sv_cb_tok_ids, sv_cb_lm_rows, sv_conns
global sv_cb_df_ctx_idx, sv_cb_df_ctx_meta, sv_cb_df_base_pos, sv_cb_df_cur_toks
global seen, n_seen, headers, clock_reads, n_lm, n_ctx, n_draft, donor_skip
seen: resd 128
n_seen: resd 1
headers: resd 1
clock_reads: resd 1
n_lm: resd 1
n_ctx: resd 1
n_draft: resd 1
donor_skip: resd 1
section .text
extern sched_step_complete

sv_synth_draw:
    ud2  ; synthetic acceptance must stay off in replay tests
muse_cb_atom_reap_slots:
muse_cb_atom_sync_and_repack:
muse_cb_atom_swa_sync_and_repack:
    xor eax, eax
    ret
sv_cb_send_sse_hdr:
    cmp dword [rsi + CbReqState.sse_hdr_sent], 0
    jne .done
    inc dword [headers]
    mov dword [rsi + CbReqState.sse_hdr_sent], 1
.done:
    ret
sv_now_ns:
    inc dword [clock_reads]
    mov eax, [clock_reads]
    add eax, 100
    ret
sv_send_sse_chunk:
    mov edx, esi
    call record
    ret
sv_fmt_sse_chunk:
    call record
    lea rax, [rdi+4]
    ret
record:
    mov eax, [n_seen]
    cmp eax, 128
    jae .overflow
    mov [seen+rax*4], edx
    inc dword [n_seen]
    ret
.overflow:
    ud2
sv_df_find_donor:
    mov [donor_skip], esi
    mov eax, edi
    mov edx, esi
    ret
sv_df_ring_on_write:
plasm_http_write_all:
sv_cb_finish_slot:
    ret

global serve_step
serve_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    mov dword [sv_def_n], 0
    mov qword [sv_def_cur], 0
    ; INSERT_INPUT_AND_LM
    mov [n_lm], ecx
    mov dword [rsp+4], 0
    ; INSERT_OUTPUT
    mov eax, [rsp+8]
    mov [n_ctx], eax
    mov eax, [rsp+12]
    mov [n_draft], eax
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.cb_gpu_fault:
    ud2  ; mocked repack cannot fail
section .note.GNU-stack noalloc noexec nowrite progbits
