; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

global parse,output,reply,reply_bytes,read_length
read_length:
    jmp sv_parse_content_length
parse:
    ; rdi=input, esi=len, rdx=dest, rcx=result
    mov [sv_rx_bufs_ptr],rdi
    mov [sv_tok_bufs_ptr],rdx
    mov [sv_conns+ConnMeta.rx_len],esi
    mov dword [sv_conns+ConnMeta.body_off],0
    push rcx
    xor edi,edi
    call sv_parse_request_json
    pop rcx
    mov edx,[sv_conns+ConnMeta.prompt_len]
    mov [rcx],edx
    mov edx,[sv_conns+ConnMeta.max_tokens]
    mov [rcx+4],edx
    ret
output:
    mov [sv_cb_req_st+CbReqState.emitted],edi
    mov dword [sv_cb_req_st+CbReqState.conn_idx],0
    mov dword [sv_conns+ConnMeta.is_stream],0
    mov dword [sv_conns+ConnMeta.is_chat],0
    xor edi,edi
    jmp sv_cb_finish_slot
plasm_http_write_all:
    mov [reply],rsi
    mov [reply_bytes],rdx
    ret
muse_cb_atom_release_slot:
sched_reap_finished:
sv_close_conn:
    ret
section .bss
reply: resq 1
reply_bytes: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
