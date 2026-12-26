; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/serve_tp.inc
; Continuous-batching server of the tensor-parallel engine (-DTP_SERVE), on the
; single-GPU SERVE_CB stdin/stdout protocol: C:<max_total>, S:<MG_MAX_SLOTS>,
; READY; cmd=1/3 ADD, cmd=2 CANCEL; T:<rid>:<tok>, R:<rid>:<rounds>:<acc>:<dft>,
; D:<rid>:<n>.
;
; Each scheduler step is one of:
;   - a prefill step: up to TP_BMAX prompt rows taken from the prefilling
;     requests oldest first (several requests per forward), or, while other
;     requests are decoding, a mixed step: up to CB_MIX_CHUNK prompt rows
;     followed by one decode row per decoding request (no request stalls
;     during a long prefill);
;   - a DFlash-2 round, when exactly one request is decoding (sampled rounds
;     draw each verify row from the target distribution and accept while the
;     draw equals the greedy draft, like the single-GPU server);
;   - one decode row for every decoding request (B <= MG_MAX_SLOTS), greedy or
;     sampled per row (seeded top-k / top-p / min-p draw of the single-GPU
;     server over the ranks' merged candidates).
; Every target forward saves the drafter taps and injects them, so the drafter
; KV of each request stays in sync and a request that ends up alone can switch
; to DFlash-2 at any time.
; ============================================================================
%define CB_FREE         0
%define CB_PREFILL      1
%define CB_DECODE       2

%define CBS_STATE       0
%define CBS_RID         4
%define CBS_NPROMPT     8
%define CBS_MAXNEW      12
%define CBS_PFPOS       16
%define CBS_POS         20
%define CBS_EMITTED     24
%define CBS_LAST        28
%define CBS_PARAMS      32              ; f32 temp, f32 top_p, u32 top_k, f32 min_p, u64 rng
%define CBS_ATT         56
%define CBS_ACC         60
%define CBS_DFT         64
%define CBS_ORDER       68
%define CBS_SIZE        96
%ifndef CB_MIX_CHUNK
%define CB_MIX_CHUNK    256             ; prompt rows of a mixed step
%endif

section .bss
alignb 16
cb_slots:       resb MG_MAX_SLOTS * CBS_SIZE
cb_prompt:      resd MG_MAX_SLOTS * MG_MAX_SEQ
cb_rows:        resd MG_MAX_SLOTS       ; slot of each decode row
cb_seg:         resd MG_MAX_SLOTS * 4   ; prompt segments: slot, rows, final, pad
cb_active:      resd 1
cb_seq:         resd 1
cb_pfd:         resq 1

section .text

; cb_slot(edi = index) -> rax = slot record
%macro CB_SLOT 2                        ; dst reg (64-bit), index reg (32-bit); clobbers r10, r11
    mov r11d,%2
    imul r11,r11,CBS_SIZE
    lea r10,[cb_slots]
    lea %1,[r10+r11]
%endmacro

; cb_emit_tok(rdi = slot, esi = tok): "T:<rid>:<tok>"
cb_emit_tok:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,esi
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,[rbx+CBS_RID]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r12
    pop rbx
    ret

; cb_finish(rdi = slot): R: line (if DFlash ran), D: line, free the slot
cb_finish:
    push rbx
    mov rbx,rdi
    cmp dword [rbx+CBS_ATT],0
    je .done
    lea rdi,[m_spec]
    call kfd_print_str
    mov edi,[rbx+CBS_RID]
    call print_hex32
%assign f 0
%rep 3
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[rbx+CBS_ATT+4*f]
    call print_hex32
%assign f f+1
%endrep
    lea rdi,[m_nl]
    call kfd_print_str
.done:
    mov edi,[rbx+CBS_RID]
    mov esi,[rbx+CBS_EMITTED]
    call srv_emit_done
    mov dword [rbx+CBS_STATE],CB_FREE
    dec dword [cb_active]
    pop rbx
    ret

; cb_produce(rdi = slot, esi = tok) -> eax = 1 if the request continues
; The token is the one at the slot's current position [CBS_POS].
cb_produce:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
    cmp r12d,MG_TOK_EOS
    je .end
    cmp r12d,MG_TOK_EOT
    je .end
    mov rdi,rbx
    mov esi,r12d
    call cb_emit_tok
    inc dword [rbx+CBS_EMITTED]
    mov [rbx+CBS_LAST],r12d
    mov eax,[rbx+CBS_EMITTED]
    cmp eax,[rbx+CBS_MAXNEW]
    jae .end
    cmp dword [rbx+CBS_POS],MG_MAX_TOTAL - 1
    jae .end
    mov eax,1
    jmp .out
.end:
    mov rdi,rbx
    call cb_finish
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; cb_poll(edi = block): read every available frame (block only for the first)
cb_poll:
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    mov r12d,edi
.again:
    cmp dword [srv_eof],0
    jne .out
    mov dword [cb_pfd],0
    mov word [cb_pfd+4],POLLIN
    mov word [cb_pfd+6],0
    lea rdi,[cb_pfd]
    mov esi,1
    xor edx,edx
    test r12d,r12d
    jz .p
    mov edx,-1
.p:
    mov eax,SYS_poll
    syscall
    test eax,eax
    jle .out
    xor r12d,r12d
    xor edi,edi
    lea rsi,[srv_frame]
    mov edx,8
    call read_exact
    test rax,rax
    jz .eof
    js .proto
    mov eax,[srv_frame]
    cmp eax,2
    je .cancel
    cmp eax,1
    je .add
    cmp eax,3
    jne .proto
.add:
    ; free slot (rbp) or none (rbp = 0: read into the scratch buffer, reject)
    xor ebp,ebp
    xor ebx,ebx
.find:
    CB_SLOT rax,ebx
    cmp dword [rax+CBS_STATE],CB_FREE
    je .found
    inc ebx
    cmp ebx,MG_MAX_SLOTS
    jb .find
    lea rsi,[pending_ids]
    jmp .read
.found:
    mov rbp,rax
    imul rsi,rbx,MG_MAX_SEQ * 4
    lea rax,[cb_prompt]
    add rsi,rax
.read:
    call srv_read_add
    test eax,eax
    jz .again                   ; rejected and answered
    test rbp,rbp
    jnz .init
    mov edi,[srv_frame+4]
    xor esi,esi
    call srv_emit_done
    jmp .again
.init:
    mov dword [rbp+CBS_STATE],CB_PREFILL
    mov eax,[srv_frame+4]
    mov [rbp+CBS_RID],eax
    mov eax,[srv_frame+8]
    mov [rbp+CBS_NPROMPT],eax
    mov eax,[srv_frame+12]
    mov [rbp+CBS_MAXNEW],eax
    xor eax,eax
    mov [rbp+CBS_PFPOS],eax
    mov [rbp+CBS_POS],eax
    mov [rbp+CBS_EMITTED],eax
    mov [rbp+CBS_ATT],eax
    mov [rbp+CBS_ACC],eax
    mov [rbp+CBS_DFT],eax
    mov [rbp+CBS_PARAMS],eax    ; greedy unless cmd=3 with temp > 0
    mov eax,[cb_seq]
    inc dword [cb_seq]
    mov [rbp+CBS_ORDER],eax
    cmp dword [srv_frame],3
    jne .act
    movss xmm0,[srv_frame+16]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .act
    mov rax,[srv_frame+16]
    mov [rbp+CBS_PARAMS],rax
    mov rax,[srv_frame+24]
    mov [rbp+CBS_PARAMS+8],rax
    mov rdi,[srv_frame+32]
    mov rax,0x9E3779B97F4A7C15
    xor rdi,rax
    call splitmix64_mix
    mov [rbp+CBS_PARAMS+16],rax
.act:
    inc dword [cb_active]
    jmp .again
.cancel:
    xor ebx,ebx
.fc:
    CB_SLOT rax,ebx
    cmp dword [rax+CBS_STATE],CB_FREE
    je .fc_next
    mov ecx,[srv_frame+4]
    cmp [rax+CBS_RID],ecx
    jne .fc_next
    mov rdi,rax
    call cb_finish
    jmp .again
.fc_next:
    inc ebx
    cmp ebx,MG_MAX_SLOTS
    jb .fc
    jmp .again
.eof:
    mov dword [srv_eof],1
.out:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.proto:
    mov rdi,0xE031
    jmp fail_exit

; cb_step(edi = decode rows in cb_rows): prompt rows of the prefilling requests,
; oldest first, then one decode row per decoding request. Prompt budget TP_BMAX
; rows (CB_MIX_CHUNK while requests decode). A segment that does not complete
; its prompt covers a multiple of 8 positions, so every segment starts on the
; 8-position grid; each takes its own attention dispatch (fw_pf_end), so its
; 8-row blocks are the ones of a solo prefill (batch invariance). A segment
; that completes its prompt gets its first token from tp_lm_row.
cb_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    ; [rsp+0] decode rows, +4 budget, +8 segments,
    ; +16 order threshold, +20 prompt rows, +24 LM mode, +28 B, +32 taps
    mov [rsp+0],edi
    mov eax,TP_BMAX
    test edi,edi
    jz .b
    mov eax,CB_MIX_CHUNK
.b:
    mov [rsp+4],eax
    mov dword [rsp+8],0
    mov dword [rsp+16],0
.pick:
    cmp dword [rsp+4],0
    je .picked
    mov r12d,-1
    mov r13d,-1
    xor ebx,ebx
.ps:
    CB_SLOT rax,ebx
    cmp dword [rax+CBS_STATE],CB_PREFILL
    jne .pn
    mov edx,[rax+CBS_ORDER]
    cmp edx,[rsp+16]
    jb .pn
    cmp edx,r13d
    jae .pn
    mov r13d,edx
    mov r12d,ebx
.pn:
    inc ebx
    cmp ebx,MG_MAX_SLOTS
    jb .ps
    cmp r12d,-1
    je .picked
    lea eax,[r13+1]
    mov [rsp+16],eax
    CB_SLOT rbx,r12d
    mov ecx,[rbx+CBS_NPROMPT]
    sub ecx,[rbx+CBS_PFPOS]
    xor edx,edx
    cmp ecx,[rsp+4]
    ja .partial
    mov edx,1                   ; completes the prompt
    jmp .take
.partial:
    mov ecx,[rsp+4]
    and ecx,~7
    xor edx,edx
.take:
    test ecx,ecx
    jz .pick
    mov eax,[rsp+8]
    shl eax,4
    lea r8,[cb_seg]
    add r8,rax
    mov [r8],r12d
    mov [r8+4],ecx
    mov [r8+8],edx
    inc dword [rsp+8]
    sub [rsp+4],ecx
    jmp .pick
.picked:
    mov rbp,[g_sh]
    xor r15d,r15d               ; row
    xor r14d,r14d               ; segment
    mov dword [rsp+32],0
.fs:
    cmp r14d,[rsp+8]
    jae .fdec
    mov eax,r14d
    shl eax,4
    lea r8,[cb_seg]
    add r8,rax
    mov r12d,[r8]
    mov r13d,[r8+4]
    CB_SLOT rbx,r12d
    ; drafter taps for the last 2048 prompt positions
    mov eax,[rbx+CBS_PFPOS]
    lea eax,[rax+r13+2048]
    cmp eax,[rbx+CBS_NPROMPT]
    jb .nt1
    mov dword [rsp+32],1
.nt1:
    imul rsi,r12,MG_MAX_SEQ * 4
    lea rax,[cb_prompt]
    add rsi,rax
    mov r9d,[rbx+CBS_PFPOS]
    xor r8d,r8d
.fr:
    mov eax,[rsi+r9*4]
    mov [rbp+SH_TOK_IDS+r15*4],eax
    mov [rbp+SH_ROW_META+r15*8],r9d
    mov [rbp+SH_ROW_META+r15*8+4],r12d
    inc r9d
    inc r15d
    inc r8d
    cmp r8d,r13d
    jb .fr
    lea rax,[fw_pf_end]
    mov [rax+r14*4],r15d
    inc r14d
    jmp .fs
.fdec:
    mov [rsp+20],r15d
    xor ecx,ecx                 ; any sampled decode row
    xor r9d,r9d
.dr:
    cmp r9d,[rsp+0]
    jae .ddone
    lea rax,[cb_rows]
    mov r8d,[rax+r9*4]
    CB_SLOT rax,r8d
    mov edx,[rax+CBS_LAST]
    mov [rbp+SH_TOK_IDS+r15*4],edx
    mov edx,[rax+CBS_POS]
    mov [rbp+SH_ROW_META+r15*8],edx
    mov [rbp+SH_ROW_META+r15*8+4],r8d
    or ecx,[rax+CBS_PARAMS]
    inc r15d
    inc r9d
    jmp .dr
.ddone:
    mov [rsp+28],r15d
    xor eax,eax                 ; no LM rows without decode rows
    cmp dword [rsp+0],0
    je .md
    mov eax,2
    test ecx,ecx
    jz .md
    mov eax,4
.md:
    mov [rsp+24],eax
    mov dword [fw_taps],0
    cmp dword [g_df_enabled],0
    je .go
    cmp dword [rsp+0],0
    jne .tp
    cmp dword [rsp+32],0
    je .go
.tp:
    mov dword [fw_taps],1
    mov ecx,r15d
    call copy_row_meta_df
.go:
    mov edi,[rsp+28]
    mov esi,[rsp+24]
    mov edx,[rsp+20]
    mov [fw_pf_rows],edx
    mov eax,[rsp+8]
    mov [fw_pf_nseg],eax
    call tp_forward
    cmp dword [fw_taps],0
    je .ni
    mov edi,[rsp+28]
    call dflash_inject_taps
    mov dword [fw_taps],0
.ni:
    ; decode rows first: tp_lm_row reuses the LM outputs
    xor r13d,r13d
.row:
    cmp r13d,[rsp+0]
    jae .segs
    lea rax,[cb_rows]
    mov ecx,[rax+r13*4]
    CB_SLOT rbx,ecx
    lea rax,[out_ids]
    mov r14d,[rax+r13*4]
    cmp dword [rsp+24],4
    jne .tok
    mov edi,r13d
    lea rsi,[rbx+CBS_PARAMS]
    call samp_merge_row         ; greedy rows (temp 0) get the exact argmax
    mov r14d,eax
.tok:
    inc dword [rbx+CBS_POS]
    mov rdi,rbx
    mov esi,r14d
    call cb_produce
    inc r13d
    jmp .row
.segs:
    xor r14d,r14d
    xor r15d,r15d               ; end row of the segment
.sg:
    cmp r14d,[rsp+8]
    jae .out
    mov eax,r14d
    shl eax,4
    lea r8,[cb_seg]
    add r8,rax
    mov r12d,[r8]
    mov r13d,[r8+4]
    mov ebp,[r8+8]
    add r15d,r13d
    CB_SLOT rbx,r12d
    add [rbx+CBS_PFPOS],r13d
    test ebp,ebp
    jz .sgn
    mov dword [rbx+CBS_STATE],CB_DECODE
    mov eax,[rbx+CBS_NPROMPT]
    mov [rbx+CBS_POS],eax
    lea edi,[r15-1]
    lea rsi,[rbx+CBS_PARAMS]
    call tp_lm_row
    mov rdi,rbx
    mov esi,eax
    call cb_produce
.sgn:
    inc r14d
    jmp .sg
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; cb_decode(edi = rows): one decode row per decoding slot (cb_rows)
cb_decode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r13d,edi
    mov rbp,[g_sh]
    xor r12d,r12d
    mov r15d,2                  ; LM mode: 2 greedy rows, 4 per-row candidates
.fill:
    lea rax,[cb_rows]
    mov ecx,[rax+r12*4]
    CB_SLOT rbx,ecx
    mov eax,[rbx+CBS_LAST]
    mov [rbp+SH_TOK_IDS+r12*4],eax
    mov eax,[rbx+CBS_POS]
    mov [rbp+SH_ROW_META+r12*8],eax
    mov [rbp+SH_ROW_META+r12*8+4],ecx
    cmp dword [rbx+CBS_PARAMS],0
    je .g
    mov r15d,4
.g:
    inc r12d
    cmp r12d,r13d
    jb .fill
    mov dword [fw_taps],0
    cmp dword [g_df_enabled],0
    je .fwd
    mov dword [fw_taps],1
    mov ecx,r13d
    call copy_row_meta_df
.fwd:
    mov edi,r13d
    mov esi,r15d
    xor edx,edx
    call tp_forward
    cmp dword [fw_taps],0
    je .emit
    mov edi,r13d
    call dflash_inject_taps
    mov dword [fw_taps],0
.emit:
    xor r12d,r12d
.row:
    lea rax,[cb_rows]
    mov ecx,[rax+r12*4]
    CB_SLOT rbx,ecx
    lea rax,[out_ids]
    mov r14d,[rax+r12*4]
    cmp r15d,4
    jne .tok
    mov edi,r12d
    lea rsi,[rbx+CBS_PARAMS]
    call samp_merge_row         ; greedy rows (temp 0) get the exact argmax
    mov r14d,eax
.tok:
    inc dword [rbx+CBS_POS]
    mov rdi,rbx
    mov esi,r14d
    call cb_produce
    inc r12d
    cmp r12d,r13d
    jb .row
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; cb_df_round(rdi = slot, esi = slot index): greedy DFlash-2 draft + verify
cb_df_round:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
    mov edi,[rbx+CBS_LAST]
    mov esi,[rbx+CBS_POS]
    mov edx,r12d
    call dflash_draft_block
    mov rbp,[g_sh]
    xor ecx,ecx
.vf:
    mov eax,[rbx+CBS_LAST]
    test ecx,ecx
    jz .vt
    lea rax,[df_draft_ids]
    mov eax,[rax+rcx*4-4]
.vt:
    mov [rbp+SH_TOK_IDS+rcx*4],eax
    mov eax,[rbx+CBS_POS]
    add eax,ecx
    mov [rbp+SH_ROW_META+rcx*8],eax
    mov [rbp+SH_ROW_META+rcx*8+4],r12d
    inc ecx
    cmp ecx,DF_BLOCK_SIZE
    jb .vf
    mov ecx,DF_BLOCK_SIZE
    call copy_row_meta_df
    mov dword [fw_taps],1
    mov edi,DF_BLOCK_SIZE
    mov esi,2
    cmp dword [rbx+CBS_PARAMS],0
    je .vgo
    mov esi,4                   ; sampled: per-row candidates
.vgo:
    xor edx,edx
    call tp_forward
    mov dword [fw_taps],0
    cmp dword [rbx+CBS_PARAMS],0
    jne .sampled
    xor ecx,ecx
    lea rsi,[df_draft_ids]
.acc:
    cmp ecx,DF_N_DRAFT
    jae .acc_done
    lea rax,[out_ids]
    mov eax,[rax+rcx*4]
    cmp eax,[rsi+rcx*4]
    jne .acc_done
    inc ecx
    jmp .acc
    jmp .acc_done
    ; Sampled: draw row k from the target distribution with the request's RNG
    ; (one draw per emitted token); accept while it equals the (greedy) draft.
    ; P(token) is exactly the target's, as in the single-GPU server.
.sampled:
    xor r13d,r13d
.sl:
    mov edi,r13d
    lea rsi,[rbx+CBS_PARAMS]
    call samp_merge_row
    lea rcx,[out_ids]
    mov [rcx+r13*4],eax
    cmp r13d,DF_N_DRAFT
    jae .s_done
    lea rcx,[df_draft_ids]
    cmp eax,[rcx+r13*4]
    jne .s_done
    inc r13d
    jmp .sl
.s_done:
    mov ecx,r13d
.acc_done:
    mov r13d,ecx                ; accepted drafts
    inc dword [rbx+CBS_ATT]
    add [rbx+CBS_ACC],ecx
    add dword [rbx+CBS_DFT],DF_N_DRAFT
    lea edi,[rcx+1]
    call dflash_inject_taps
    xor r14d,r14d
.em:
    lea rax,[out_ids]
    mov esi,[rax+r14*4]
    inc dword [rbx+CBS_POS]
    mov rdi,rbx
    call cb_produce
    test eax,eax
    jz .out
    inc r14d
    cmp r14d,r13d
    jbe .em
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; run_cb_server: scheduler loop until stdin EOF and no active request
run_cb_server:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov dword [srv_mode],1
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,MG_MAX_TOTAL
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_slots_n]
    call kfd_print_str
    mov edi,MG_MAX_SLOTS
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_ready]
    call kfd_print_str
.loop:
    xor edi,edi
    cmp dword [cb_active],0
    sete dil
    call cb_poll
    cmp dword [cb_active],0
    jne .work
    cmp dword [srv_eof],0
    jne .done
    jmp .loop
.work:
    xor r12d,r12d               ; any prefilling
    xor ebx,ebx
    xor r14d,r14d               ; decoding count
.scan:
    CB_SLOT rax,ebx
    mov ecx,[rax+CBS_STATE]
    cmp ecx,CB_PREFILL
    jne .dec
    mov r12d,1
    jmp .next
.dec:
    cmp ecx,CB_DECODE
    jne .next
    lea rdx,[cb_rows]
    mov [rdx+r14*4],ebx
    inc r14d
.next:
    inc ebx
    cmp ebx,MG_MAX_SLOTS
    jb .scan
    test r12d,r12d
    jz .decode
    mov edi,r14d
    call cb_step
    jmp .loop
.decode:
    test r14d,r14d
    jz .loop
    cmp r14d,1
    jne .batch
    cmp dword [g_df_enabled],0
    je .batch
    mov ebx,[cb_rows]
    CB_SLOT rbp,ebx
    mov eax,[rbp+CBS_POS]
    add eax,DF_BLOCK_SIZE
    cmp eax,MG_MAX_TOTAL
    ja .batch
    mov eax,[rbp+CBS_MAXNEW]
    sub eax,[rbp+CBS_EMITTED]
    cmp eax,2
    jb .batch
    mov rdi,rbp
    mov esi,ebx
    call cb_df_round
    jmp .loop
.batch:
    mov edi,r14d
    call cb_decode
    jmp .loop
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
