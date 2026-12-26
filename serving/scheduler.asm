; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/scheduler.asm
; Zero-Libc Continuous Batching Iteration-Level Scheduler (Phase 3)
;
; Pure x86-64 NASM 2.16+ (System V ABI, 0 undefined libc symbols).
; Coordinates:
; - paged_kv.asm (FullKvPool + SwaKvPool, page_size=16, SWA window=2048)
; - radix_tree.asm (RadixAttention prefix match, pin/unpin, incremental insert, LRU evict)
; - Request lifecycle: FREE -> WAITING -> PREFILLING -> DECODING -> FINISHED
; - Iteration-level mixed-batch planner: packs batched DFlash2 (B=1..8) decode/verify
; tokens + chunked prefill tokens into M_TILE=16 padded ragged GPU batches with
; tok_meta_ptr, AttnTileDesc[], q_offsets, seq_lens, and VRAM pressure preemption.
;
; Exports:
; - sched_init(Scheduler *s, const SchedConfig *cfg) -> i32
; - sched_submit_req(Scheduler *s, u64 req_id, const u32 *tok_buf,
; u32 prompt_len, u32 max_new_toks, u32 draft_b) -> i32 slot_idx
; - sched_build_batch(Scheduler *s, SchedBatch *batch) -> u32 M_total
; - sched_step_complete(Scheduler *s, u32 slot_idx, u32 accepted_len, u32 is_eos) -> i32 state
; - sched_preempt_req(Scheduler *s, u32 slot_idx) -> i32
; - sched_reap_finished(Scheduler *s, u32 slot_idx) -> void
; ============================================================================

bits 64
default rel

%include "scheduler_consts.inc"

extern kv_pool_alloc
extern kv_pool_retain
extern kv_pool_release
extern kv_pool_free_count
extern kv_hybrid_evict_swa_window

extern radix_match_prefix
extern radix_insert
extern radix_insert_resume
; Pages a page-aligned resume reads: position 16 h looks back WINDOW - 1 tokens, i.e. to page h - WINDOW / 16.
%define SCHED_SWA_WIN_PAGES ((KV_SWA_WINDOW_DEFAULT + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE)
; Last two spare words of the 128-byte request. H1 owns the first.
%define RX_TAIL  (SchedReq._pad + 4)
%define RX_EPOCH (SchedReq._pad + 8)
section .data
global sched_fast_radix
sched_fast_radix: dd 0                 ; configure once before admission
global sched_swa_radix_commit_first
sched_swa_radix_commit_first: dd 0     ; opt-in prefill SWA commit-before-evict fix (0=legacy default, 1=fix)
global sched_swa_pressure
sched_swa_pressure: dd 0              ; opt in only for sliding-window callers with private page references
global sched_swa_trim_keep
sched_swa_trim_keep: dd 192            ; eager SWA trim keep window (0=off, or 128..65536; default 192 = 128+64 margin)
global sched_swa_ckpt
sched_swa_ckpt: dd 0                  ; != 0: strict SWA trim. Of a cached prompt only the keep window at its end and one window
                                      ; in front of every multiple of this many pages stay (power of two > the window; needs
                                      ; sched_swa_radix_commit_first), of a cached reply only its last window. 0 = legacy trim
global sched_evict_batch
sched_evict_batch: dd 0               ; extra pages an eviction frees. Every eviction resets all append cursors, so under
                                      ; pressure many small ones make each append walk its path from the root
extern radix_pin_path
extern radix_unpin_path
extern radix_evict_lru
extern radix_swa_trim
extern radix_swa_trim_span

section .data
align 4
global sched_batch_prefill
sched_batch_prefill: dd 0  ; opt in with a finite sched_max_run
global sched_max_run
sched_max_run:   dd 0
align 8
global radix_swa_cuts, radix_swa_cut_pages
radix_swa_cuts:      dq 0           ; prefix hits shortened by radix_match_prefix_swa
radix_swa_cut_pages: dq 0           ; pages dropped by those cuts
align 4
global sched_decode_cap, sched_mixed_budget
sched_mixed_budget: dd 0                ; batch rows while any request decodes (0 = token_budget): caps the
                                        ; prefill added to an iteration with decode, to bound TPOT
sched_decode_cap: dd 0                  ; decode rows per batch (0 = token_budget): with a large token_budget
                                        ; for big prefill chunks, decode stays at the engine's verify step size

%ifdef CB_H1
%ifndef MS_SPX_TP4
%error "CB_H1 requires MS_SPX_TP4"
%endif
; TP4 CB uses at most 64 slots. Inactive for larger generic schedulers.
; First dword of the existing 12 padding bytes. No ABI size change.
%define H1_MISSES SchedReq._pad
section .data
global sched_h1, sched_mixed_cap, sched_h1_limit
sched_h1:        dd 0
sched_h1_limit:  dd 4       ; misses before a skipped prefill outranks shorter ones
sched_mixed_cap: dd 1024
global sched_align64
global sched_pd_interval, sched_pd_burst, sched_pd_wait, sched_pd_run
sched_align64:   dd 0
sched_pd_interval: dd 0     ; v22: 0 = off. Else decode-only steps after each prefill burst while requests decode
sched_pd_burst:  dd 1       ; v22: steps that may carry prefill per burst (1..64)
sched_pd_wait:   dd 0       ; v22 state: decode-only steps still owed
sched_pd_run:    dd 0       ; v22 state: prefill steps used in the current burst

; At both reservation sites, r14d holds a positive feasible grant and edx
; its target page count. Align only a nonfinal end. Keep at least 65 rows.
; No change to slot priority, final chunks or fragments smaller than 128.
%macro SCHED_ALIGN_PF_END 0
    cmp     dword [sched_align64], 1
    jne     %%done
    cmp     r14d, 128
    jb      %%done
    mov     eax, [rbp + SchedReq.prefill_done]
    add     eax, r14d
    mov     r11d, [rbp + SchedReq.prompt_len]
    add     r11d, [rbp + SchedReq.gen_toks]
    cmp     eax, r11d
    jae     %%done
    and     eax, -64
    mov     edx, eax
    shr     edx, KV_PAGE_SHIFT
    sub     eax, [rbp + SchedReq.prefill_done]
    mov     r14d, eax
%%done:
%endmacro
%endif
section .text

global sched_init
global sched_submit_req
global sched_build_batch
global sched_build_batch_rr
global sched_step_complete
global sched_preempt_req
global sched_reap_finished

; ============================================================================
; Internal Helpers
; ============================================================================

; ----------------------------------------------------------------------------
; void sched_get_bt_rows(Scheduler *s [rdi], u32 slot [esi])
; Returns rax = &bt_full[slot * max_pages_req]
; rdx = &bt_swa[slot * max_pages_req]
; Clobbers: rax, rcx, rdx
; ----------------------------------------------------------------------------
sched_get_bt_rows:
    mov     eax, esi
    mov     ecx, [rdi + Scheduler.max_pages_req]
    imul    rax, rcx
    shl     rax, 2                          ; byte offset = slot * max_pages_req * 4
    mov     rdx, [rdi + Scheduler.bt_swa]
    add     rdx, rax
    add     rax, [rdi + Scheduler.bt_full]
    ret

; ----------------------------------------------------------------------------
; void sched_release_slot_pages(Scheduler *s [rdi], u32 slot [esi])
; Releases every non-NULL page in bt_full_row and bt_swa_row for [0..n_pages_alloc),
; unpins radix_tail_node, and resets page counters on SchedReq.
; ----------------------------------------------------------------------------
sched_release_slot_pages:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                          ; 16B stack alignment

    mov     r12, rdi                        ; s
    mov     r13d, esi                       ; slot

    ; rbp = &s->reqs[slot]
    mov     rbp, r13
    shl     rbp, 7                          ; * 128 (SchedReq_size)
    add     rbp, [r12 + Scheduler.reqs]

    ; Get bt_full_row (r14) and bt_swa_row (r15)
    mov     rdi, r12
    mov     esi, r13d
    call    sched_get_bt_rows
    mov     r14, rax                        ; bt_full_row
    mov     r15, rdx                        ; bt_swa_row

    mov     ebx, [rbp + SchedReq.n_pages_alloc]
    test    ebx, ebx
    jz      .unpin_radix

    xor     ecx, ecx                        ; p = 0
.rel_loop:
    push    rcx
    mov     esi, [r14 + rcx*4]
    cmp     esi, RADIX_NULL
    je      .rel_swa
    mov     dword [r14 + rcx*4], RADIX_NULL
    mov     rdi, [r12 + Scheduler.full_pool]
    test    rdi, rdi
    jz      .rel_swa
    call    kv_pool_release

.rel_swa:
    mov     rcx, [rsp]
    mov     esi, [r15 + rcx*4]
    cmp     esi, RADIX_NULL
    je      .rel_next
    mov     dword [r15 + rcx*4], RADIX_NULL
    mov     rdi, [r12 + Scheduler.swa_pool]
    test    rdi, rdi
    jz      .rel_next
    call    kv_pool_release

.rel_next:
    pop     rcx
    inc     ecx
    cmp     ecx, ebx
    jb      .rel_loop

.unpin_radix:
    mov     esi, [rbp + SchedReq.radix_tail_node]
    cmp     esi, RADIX_NULL
    je      .clear_meta
    mov     dword [rbp + SchedReq.radix_tail_node], RADIX_NULL
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .clear_meta
    call    radix_unpin_path

.clear_meta:
    mov     dword [rbp + SchedReq.n_pages_alloc], 0
    mov     dword [rbp + SchedReq.radix_hit_pages], 0
    mov     dword [rbp + SchedReq.committed_pages], 0
    mov     qword [rbp + RX_TAIL], 0

    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 sched_find_preempt_victim(Scheduler *s [rdi], u32 exclude_slot [esi])
; Finds the youngest active (PREFILLING or DECODING) request slot != exclude_slot
; that has pending_toks == 0 (not yet emitted into the current batch) and
; n_pages_alloc > 0. Returns eax = victim_slot, or -1 if none.
; ----------------------------------------------------------------------------
sched_find_preempt_victim:
    mov     r8, [rdi + Scheduler.reqs]
    mov     r9d, [rdi + Scheduler.max_reqs]
    xor     ecx, ecx                        ; i = 0
    mov     eax, -1                         ; best_slot = -1
    xor     r10, r10                        ; best_step = 0 (unsigned)
    xor     r11d, r11d                      ; found = 0

.scan_loop:
    cmp     ecx, r9d
    jae     .done
    cmp     ecx, esi
    je      .next

    mov     rdx, rcx
    shl     rdx, 7
    add     rdx, r8                         ; &reqs[i]

    mov     edi, [rdx + SchedReq.state]
    cmp     edi, REQ_STATE_PREFILLING
    je      .check_cand
    cmp     edi, REQ_STATE_DECODING
    jne     .next

.check_cand:
    cmp     dword [rdx + SchedReq.pending_toks], 0
    jne     .next                           ; already emitted in this batch
    cmp     dword [rdx + SchedReq.n_pages_alloc], 0
    je      .next                           ; holds no pages to free

    test    r11d, r11d
    jz      .take
    cmp     [rdx + SchedReq.admit_step], r10
    jb      .next                           ; prefer youngest (largest admit_step)

.take:
    mov     r10, [rdx + SchedReq.admit_step]
    mov     eax, ecx
    mov     r11d, 1

.next:
    inc     ecx
    jmp     .scan_loop

.done:
    ret

; ----------------------------------------------------------------------------
; i32 sched_ensure_pages(Scheduler *s [rdi], u32 slot [esi], u32 target_pages [edx],
; u32 allow_preempt [ecx], SchedBatch *batch [r8])
; Ensures req[slot].n_pages_alloc >= target_pages by allocating (full, swa)
; page pairs, triggering radix_evict_lru and optional preemption on pressure.
; Returns eax = 0 on success, -1 on failure (leaves pool unchanged on failure).
; ----------------------------------------------------------------------------
sched_ensure_pages:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; 6 pushes + 40B = 88B -> 16B aligned
    ; Stack locals:
    ; [rsp + 0x00] = target_pages (u32)
    ; [rsp + 0x04] = allow_preempt (u32)
    ; [rsp + 0x08] = batch (u64)
    ; [rsp + 0x10] = bt_full_row (u64)
    ; [rsp + 0x18] = bt_swa_row (u64)

    mov     r12, rdi                        ; s
    mov     r13d, esi                       ; slot
    mov     [rsp + 0x00], edx
    mov     [rsp + 0x04], ecx
    mov     [rsp + 0x08], r8

    cmp     edx, [r12 + Scheduler.max_pages_req]
    ja      .fail

    mov     rbp, r13
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]     ; rbp = &reqs[slot]

    mov     r14d, [rbp + SchedReq.n_pages_alloc]
    cmp     r14d, edx
    jae     .ok                             ; already have enough pages

    mov     r15d, edx
    sub     r15d, r14d                      ; r15d = need_pages (> 0)

.check_avail:
    ; Check full_pool free count
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_free_count
    mov     ebx, eax                        ; ebx = free_full

    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_free_count              ; eax = free_swa

    cmp     ebx, r15d
    jb      .try_evict
    cmp     eax, r15d
    jae     .do_alloc

.try_evict:
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .try_preempt
    xor     esi, esi
    cmp     ebx, r15d
    jae     .ev_calc_swa
    mov     esi, r15d                       ; target free_top for full_pool
    add     esi, [sched_evict_batch]
.ev_calc_swa:
    xor     edx, edx
    cmp     eax, r15d
    jae     .ev_call
    mov     edx, r15d                       ; target free_top for swa_pool
    add     edx, [sched_evict_batch]
.ev_call:
    call    radix_evict_lru

    ; Re-check after LRU eviction
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_free_count
    mov     ebx, eax
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_free_count
    cmp     ebx, r15d
    jb      .try_preempt
    cmp     eax, r15d
    jae     .do_alloc

    ; A full-path pin removes even unused SWA ancestors from the SWA LRU.
    ; Only after ordinary eviction fails, drop singly owned cached SWA
    ; pages. Live request windows have their own retained references.
    cmp     dword [sched_swa_pressure], 1
    jne     .try_preempt
    mov     rdi, [r12 + Scheduler.radix]
    mov     rdx, [r12 + Scheduler.swa_pool]
    cmp     [rdi + RadixTree.swa_pool], rdx
    jne     .try_preempt
    mov     esi, r15d
    call    sched_swa_reclaim
    cmp     eax, r15d
    jae     .do_alloc

.try_preempt:
    cmp     dword [rsp + 0x04], 0
    je      .fail
    mov     rdi, r12
    mov     esi, r13d
    call    sched_find_preempt_victim
    cmp     eax, 0
    jl      .fail

    ; Preempt victim
    mov     rdi, r12
    mov     esi, eax
    call    sched_preempt_req
    mov     rcx, [rsp + 0x08]
    test    rcx, rcx
    jz      .check_avail
    inc     dword [rcx + SchedBatch.preempted_count]
    jmp     .check_avail

.do_alloc:
    mov     rdi, r12
    mov     esi, r13d
    call    sched_get_bt_rows
    mov     [rsp + 0x10], rax               ; bt_full_row
    mov     [rsp + 0x18], rdx               ; bt_swa_row

    mov     ebx, r14d                       ; p = old n_pages_alloc
    mov     r15d, [rsp + 0x00]              ; target_pages
.alloc_loop:
    cmp     ebx, r15d
    jae     .alloc_done

    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_alloc
    cmp     eax, 0
    jl      .fail
    mov     rcx, [rsp + 0x10]
    mov     [rcx + rbx*4], eax

    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_alloc
    cmp     eax, 0
    jl      .fail
    mov     rcx, [rsp + 0x18]
    mov     [rcx + rbx*4], eax

    inc     ebx
    mov     [rbp + SchedReq.n_pages_alloc], ebx
    jmp     .alloc_loop

.alloc_done:
.ok:
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.fail:
    mov     eax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sched_finish_slot(Scheduler *s [rdi], u32 slot [esi])
; Commits full completed 16-token blocks to RadixTree, unpins path, releases
; request's private page refs, marks REQ_STATE_FINISHED, updates counts.
; ----------------------------------------------------------------------------
sched_finish_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8

    mov     r12, rdi                        ; s
    mov     r13d, esi                       ; slot

    mov     rbp, r13
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]

    ; Final commit of completed 16-token pages into RadixTree
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .do_release
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    test    rsi, rsi
    jz      .do_release
    mov     edx, [rbp + SchedReq.seq_len]
    cmp     edx, KV_PAGE_SIZE
    jb      .do_release

    ; Get bt_full_row and bt_swa_row
    mov     rdi, r12
    mov     esi, r13d
    call    sched_get_bt_rows
    mov     rcx, rax                        ; full_pages
    mov     r8,  rdx                        ; swa_pages
    mov     rdi, [r12 + Scheduler.radix]
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    mov     edx, [rbp + SchedReq.seq_len]
    call    sched_radix_append
    cmp     eax, 0
    jl      .do_release
    or      dword [rbp + SchedReq.flags], REQ_FLAG_RADIX_COMMIT
    inc     qword [r12 + Scheduler.stat_radix_commits]

.do_release:
    mov     rdi, r12
    mov     esi, r13d
    call    sched_release_slot_pages

    mov     dword [rbp + SchedReq.state], REQ_STATE_FINISHED
    mov     dword [rbp + SchedReq.pending_toks], 0
    dec     dword [r12 + Scheduler.n_active]
    inc     dword [r12 + Scheduler.n_finished_total]

    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Public Exported API
; ============================================================================

; ----------------------------------------------------------------------------
; i32 sched_init(Scheduler *s [rdi], const SchedConfig *cfg [rsi])
; ----------------------------------------------------------------------------
sched_init:
    mov     eax, [rsi + SchedConfig.max_reqs]
    test    eax, eax
    jz      .bad_cfg
    cmp     eax, SCHED_MAX_REQS
    ja      .bad_cfg
    mov     ecx, [rsi + SchedConfig.max_pages_req]
    test    ecx, ecx
    jz      .bad_cfg

    ; Copy config pointers & fields
    mov     rax, [rsi + SchedConfig.reqs]
    mov     [rdi + Scheduler.reqs], rax
    mov     rax, [rsi + SchedConfig.bt_full]
    mov     [rdi + Scheduler.bt_full], rax
    mov     rax, [rsi + SchedConfig.bt_swa]
    mov     [rdi + Scheduler.bt_swa], rax
    mov     rax, [rsi + SchedConfig.full_pool]
    mov     [rdi + Scheduler.full_pool], rax
    mov     rax, [rsi + SchedConfig.swa_pool]
    mov     [rdi + Scheduler.swa_pool], rax
    mov     rax, [rsi + SchedConfig.radix]
    mov     [rdi + Scheduler.radix], rax

    mov     eax, [rsi + SchedConfig.max_reqs]
    mov     [rdi + Scheduler.max_reqs], eax
    mov     eax, [rsi + SchedConfig.max_pages_req]
    mov     [rdi + Scheduler.max_pages_req], eax
    mov     eax, [rsi + SchedConfig.token_budget]
    test    eax, eax
    jnz     .set_budget
    mov     eax, SCHED_MAX_BATCH_TOKS
.set_budget:
    mov     [rdi + Scheduler.token_budget], eax
    mov     eax, [rsi + SchedConfig.default_draft_b]
    test    eax, eax
    jnz     .set_draftb
    mov     eax, SCHED_DFLASH_B
.set_draftb:
    mov     [rdi + Scheduler.default_draft_b], eax

    ; Zero runtime counters & stats
    xor     eax, eax
    mov     [rdi + Scheduler.n_active], eax
    mov     [rdi + Scheduler.n_waiting], eax
    mov     [rdi + Scheduler.n_finished_total], eax
    mov     [rdi + Scheduler.n_preemptions], eax
    mov     [rdi + Scheduler.step_counter], rax
    mov     [rdi + Scheduler.stat_radix_hits], rax
    mov     [rdi + Scheduler.stat_prefill_toks], rax
    mov     [rdi + Scheduler.stat_decode_toks], rax
    mov     [rdi + Scheduler.stat_swa_evicted], rax
    mov     [rdi + Scheduler.stat_radix_commits], rax

    ; Zero SchedReq[0 .. max_reqs-1] and set slot_idx + radix_tail_node = RADIX_NULL
    mov     r8, [rdi + Scheduler.reqs]
    mov     r9d, [rdi + Scheduler.max_reqs]
    xor     ecx, ecx
.zero_reqs:
    mov     rdx, rcx
    shl     rdx, 7
    add     rdx, r8
    xor     r10d, r10d
.zero_req_qwords:
    mov     qword [rdx + r10*8], 0
    inc     r10d
    cmp     r10d, 16                        ; 128 / 8 = 16 qwords
    jb      .zero_req_qwords
    mov     [rdx + SchedReq.slot_idx], ecx
    mov     dword [rdx + SchedReq.radix_tail_node], RADIX_NULL
    inc     ecx
    cmp     ecx, r9d
    jb      .zero_reqs

    ; Fill bt_full and bt_swa with RADIX_NULL
    mov     eax, [rdi + Scheduler.max_reqs]
    mov     ecx, [rdi + Scheduler.max_pages_req]
    imul    rax, rcx                        ; total u32 entries
    mov     r8, [rdi + Scheduler.bt_full]
    mov     r9, [rdi + Scheduler.bt_swa]
    xor     rcx, rcx
.fill_bt:
    mov     dword [r8 + rcx*4], RADIX_NULL
    mov     dword [r9 + rcx*4], RADIX_NULL
    inc     rcx
    cmp     rcx, rax
    jb      .fill_bt

    xor     eax, eax
    ret

.bad_cfg:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; i32 sched_submit_req(Scheduler *s [rdi], u64 req_id [rsi], const u32 *tok_buf [rdx],
; u32 prompt_len [ecx], u32 max_new_toks [r8d], u32 draft_b [r9d])
; Returns eax = slot_idx (>= 0), or -1 if table full.
; ----------------------------------------------------------------------------
sched_submit_req:
    mov     r10, [rdi + Scheduler.reqs]
    mov     r11d, [rdi + Scheduler.max_reqs]

    ; Pass 1: find REQ_STATE_FREE
    xor     eax, eax
.find_free:
    cmp     eax, r11d
    jae     .pass2
    push    rax
    shl     rax, 7
    cmp     dword [r10 + rax + SchedReq.state], REQ_STATE_FREE
    pop     rax
    je      .found
    inc     eax
    jmp     .find_free

.pass2:
    ; Pass 2: reuse REQ_STATE_FINISHED
    xor     eax, eax
.find_fin:
    cmp     eax, r11d
    jae     .full
    push    rax
    shl     rax, 7
    cmp     dword [r10 + rax + SchedReq.state], REQ_STATE_FINISHED
    pop     rax
    je      .found
    inc     eax
    jmp     .find_fin

.found:
    push    rax                             ; save slot_idx
    shl     rax, 7
    add     r10, rax                        ; r10 = &reqs[slot_idx]

    ; Clamp draft_b to [1..8]
    test    r9d, r9d
    jnz     .chk_b_hi
    mov     r9d, [rdi + Scheduler.default_draft_b]
.chk_b_hi:
    cmp     r9d, SCHED_DFLASH_B
    jbe     .b_ok
    mov     r9d, SCHED_DFLASH_B
.b_ok:

    mov     [r10 + SchedReq.req_id], rsi
    mov     dword [r10 + SchedReq.state], REQ_STATE_WAITING
    mov     [r10 + SchedReq.prompt_len], ecx
    mov     dword [r10 + SchedReq.prefill_done], 0
    mov     dword [r10 + SchedReq.seq_len], 0
    mov     [r10 + SchedReq.max_new_toks], r8d
    mov     dword [r10 + SchedReq.gen_toks], 0
    mov     [r10 + SchedReq.draft_b], r9d
    mov     dword [r10 + SchedReq.radix_tail_node], RADIX_NULL
    mov     dword [r10 + SchedReq.radix_hit_pages], 0
    mov     dword [r10 + SchedReq.n_pages_alloc], 0
    mov     dword [r10 + SchedReq.pending_toks], 0
    mov     dword [r10 + SchedReq.last_tok_start], 0
    mov     dword [r10 + SchedReq.flags], 0
    mov     [r10 + SchedReq.tok_buf_ptr], rdx
    mov     qword [r10 + SchedReq.admit_step], 0
    mov     dword [r10 + SchedReq.committed_pages], 0
    mov     qword [r10 + RX_TAIL], 0

    inc     dword [rdi + Scheduler.n_waiting]
    pop     rax                             ; return slot_idx
    ret

.full:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; i32 sched_preempt_req(Scheduler *s [rdi], u32 slot_idx [esi])
; ----------------------------------------------------------------------------
sched_preempt_req:
    cmp     esi, [rdi + Scheduler.max_reqs]
    jae     .fail

    push    rbp
    push    r12
    push    r13

    mov     r12, rdi
    mov     r13d, esi

    mov     rbp, r13
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]

    mov     eax, [rbp + SchedReq.state]
    cmp     eax, REQ_STATE_PREFILLING
    je      .do_preempt
    cmp     eax, REQ_STATE_DECODING
    jne     .fail_pop

.do_preempt:
    mov     rdi, r12
    mov     esi, r13d
    call    sched_release_slot_pages

    mov     dword [rbp + SchedReq.prefill_done], 0
    mov     dword [rbp + SchedReq.seq_len], 0
    ; Preserve the committed output count across every replay, including partial replays.
    mov     dword [rbp + SchedReq.pending_toks], 0
    or      dword [rbp + SchedReq.flags], REQ_FLAG_PREEMPTED
    mov     dword [rbp + SchedReq.state], REQ_STATE_WAITING

    dec     dword [r12 + Scheduler.n_active]
    inc     dword [r12 + Scheduler.n_waiting]
    inc     dword [r12 + Scheduler.n_preemptions]

    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbp
    ret

.fail_pop:
    pop     r13
    pop     r12
    pop     rbp
.fail:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; void sched_reap_finished(Scheduler *s [rdi], u32 slot_idx [esi])
; ----------------------------------------------------------------------------
sched_reap_finished:
    cmp     esi, [rdi + Scheduler.max_reqs]
    jae     .ret
    mov     eax, esi
    shl     rax, 7
    add     rax, [rdi + Scheduler.reqs]
    cmp     dword [rax + SchedReq.state], REQ_STATE_FINISHED
    jne     .ret
    mov     dword [rax + SchedReq.state], REQ_STATE_FREE
.ret:
    ret

; ----------------------------------------------------------------------------
; u32 sched_build_batch(Scheduler *s [rdi], SchedBatch *batch [rsi])
; Builds one mixed-batch iteration:
; 1. Schedules all active DECODING requests (DFlash2 B=1..8) with preemption
; fallback on KV pool pressure.
; 2. Admits WAITING requests into PREFILLING using RadixAttention prefix cache
; hits when KV pages & token budget are available.
; 3. Schedules chunked PREFILLING requests up to token_budget.
; Populates tok_meta_ptr, attn_tiles_ptr, q_offsets_ptr, seq_lens_ptr, and
; returns eax = M_total.
; ----------------------------------------------------------------------------
sched_build_batch:
    xor     edx, edx
    xor     ecx, ecx
; u32 sched_build_batch_rr(s, batch, u32 *next_slot, u32 min_tail)
; A zero-initialized caller-owned cursor names the first slot to visit.
; On the first decode skipped for budget, save its slot for next time.
; With min_tail > 0 a partial final draft of at least that size can run.
; The ordinary entry keeps the fixed scan and never clips a width.
sched_build_batch_rr:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; 6 pushes + 40B = 88B -> 16B aligned
    ; Stack locals:
    ; [rsp + 0x00] = M_total (u32)
    ; [rsp + 0x04] = n_reqs_in_batch (u32)
    ; [rsp + 0x08] = last_node (u32) for radix_match_prefix
    ; [rsp + 0x0C] = tmp_u32
    ; [rsp + 0x10] = bt_full_row (u64)
    ; [rsp + 0x18] = bt_swa_row (u64)
    ; [rsp + 0x20] = chunk (u32)

    mov     r12, rdi                        ; s
    mov     r13, rsi                        ; batch
    ; These scratch slots are reused for block table pointers in pass 2.
    mov     [rsp + 0x10], rdx               ; cursor, NULL for fixed order
    mov     [rsp + 0x18], ecx               ; minimum partial width
    mov     eax, [r12 + Scheduler.max_reqs]
    mov     [rsp + 0x24], eax               ; visits remaining

    ; Reset batch output counters (preserving caller buffer pointers at +0x28..+0x47)
    xor     eax, eax
    mov     [r13 + SchedBatch.M_total], eax
    mov     [r13 + SchedBatch.M_pad16], eax
    mov     [r13 + SchedBatch.n_decode_reqs], eax
    mov     [r13 + SchedBatch.n_prefill_reqs], eax
    mov     [r13 + SchedBatch.n_decode_toks], eax
    mov     [r13 + SchedBatch.n_prefill_toks], eax
    mov     [r13 + SchedBatch.n_lmhead_toks], eax
    mov     [r13 + SchedBatch.n_attn_tiles], eax
    mov     [r13 + SchedBatch.preempted_count], eax
    mov     [rsp + 0x00], eax               ; M_total = 0
    mov     [rsp + 0x04], eax               ; n_reqs_in_batch = 0

    ; Clear pending_toks across all slots
    mov     r8, [r12 + Scheduler.reqs]
    mov     r9d, [r12 + Scheduler.max_reqs]
    xor     ecx, ecx
.clr_pend:
    mov     rdx, rcx
    shl     rdx, 7
    mov     dword [r8 + rdx + SchedReq.pending_toks], 0
    inc     ecx
    cmp     ecx, r9d
    jb      .clr_pend

    ; ========================================================================
    ; PASS 1: Schedule active DECODING requests (batched DFlash2 B=1..8)
    ; ========================================================================
    xor     ebx, ebx
    mov     rdx, [rsp + 0x10]
    test    rdx, rdx
    jz      .dec_loop
    mov     eax, [rdx]
    cmp     eax, [r12 + Scheduler.max_reqs]
    cmovb   ebx, eax
    mov     dword [rdx], 0                  ; all fit: return to normal order
.dec_loop:

    mov     rbp, rbx
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]     ; rbp = &reqs[r]

    cmp     dword [rbp + SchedReq.state], REQ_STATE_DECODING
    jne     .dec_next

    mov     r14d, [rbp + SchedReq.draft_b]  ; b_req (1..8)
    mov     eax, [rsp + 0x00]               ; M_total
    add     eax, r14d
    mov     ecx, [r12 + Scheduler.token_budget]
    mov     edx, [sched_decode_cap]
    test    edx, edx
    jz      .dec_cap_ok
    cmp     edx, ecx
    cmovb   ecx, edx                        ; decode budget = min(token_budget, sched_decode_cap)
.dec_cap_ok:
    cmp     eax, ecx
    jbe     .dec_budget_ok
    mov     rdx, [rsp + 0x10]
    test    rdx, rdx
    jz      .dec_next
    sub     ecx, [rsp + 0x00]
    cmp     dword [rsp + 0x18], 0
    je      .dec_save
    cmp     ecx, [rsp + 0x18]
    jb      .dec_save
    mov     r14d, ecx                       ; clip this attempt only
    jmp     .dec_budget_ok
.dec_save:
    mov     [rdx], ebx
    mov     qword [rsp + 0x10], 0           ; keep the first skipped slot
    test    ecx, ecx
    jz      .pass2_admit
    jmp     .dec_next
.dec_budget_ok:

    ; target_pages = (seq_len + b_req + 15) >> 4
    mov     edx, [rbp + SchedReq.seq_len]
    add     edx, r14d
    add     edx, 15
    shr     edx, KV_PAGE_SHIFT
    cmp     edx, [r12 + Scheduler.max_pages_req]
%ifdef MS_SPX_TP4
    jbe     .dec_width_ok
    ; The remaining logical context can fit a real token but not B=8.
    ; Emit the ordinary B=1 path only for this step. Leave draft_b unchanged.
    mov     r14d, 1
    mov     edx, [rbp + SchedReq.seq_len]
    shr     edx, KV_PAGE_SHIFT
    inc     edx
    cmp     edx, [r12 + Scheduler.max_pages_req]
    ja      .dec_next
.dec_width_ok:
%else
    ja      .dec_next
%endif

    ; Ensure pages (allow_preempt = 1)
    mov     rdi, r12
    mov     esi, ebx
    mov     ecx, 1
    mov     r8, r13
    call    sched_ensure_pages
    test    eax, eax
    js      .dec_next

    ; Emit b_req tok_meta entries: lo32 = seq_len + k, hi32 = r
    mov     r15d, [rsp + 0x00]              ; tok_start = M_total
    mov     r8, [r13 + SchedBatch.tok_meta_ptr]
    test    r8, r8
    jz      .dec_emit_tile
    mov     r9d, [rbp + SchedReq.seq_len]
    xor     ecx, ecx
.dec_meta_lp:
    mov     eax, r9d
    add     eax, ecx                        ; seq_pos = seq_len + k
    mov     rdx, rbx
    shl     rdx, 32
    or      rax, rdx
    mov     edx, r15d
    add     edx, ecx
    mov     [r8 + rdx*8], rax
    inc     ecx
    cmp     ecx, r14d
    jb      .dec_meta_lp

.dec_emit_tile:
    ; Emit 1 AttnTileDesc (tok_offset=r15d, seq_pos=seq_len, req_slot=r, tile_m=b_req)
    mov     r8, [r13 + SchedBatch.attn_tiles_ptr]
    test    r8, r8
    jz      .dec_record
    mov     eax, [r13 + SchedBatch.n_attn_tiles]
    cmp     eax, SCHED_MAX_ATTN_TILES
    jae     .dec_record
    mov     rcx, rax
    shl     rcx, 4                          ; * 16 (AttnTileDesc_size)
    mov     [r8 + rcx + AttnTileDesc.tok_offset], r15d
    mov     edx, [rbp + SchedReq.seq_len]
    mov     [r8 + rcx + AttnTileDesc.seq_pos], edx
    mov     [r8 + rcx + AttnTileDesc.req_slot], ebx
    mov     [r8 + rcx + AttnTileDesc.tile_m], r14d
    inc     dword [r13 + SchedBatch.n_attn_tiles]

.dec_record:
    mov     eax, [rsp + 0x04]               ; idx = n_reqs_in_batch
    mov     [r13 + SchedBatch.req_slots + rax*4], ebx
    mov     [r13 + SchedBatch.req_tok_start + rax*4], r15d
    mov     [r13 + SchedBatch.req_tok_count + rax*4], r14d

    mov     r8, [r13 + SchedBatch.q_offsets_ptr]
    test    r8, r8
    jz      .dec_seqlens
    mov     [r8 + rax*4], r15d
.dec_seqlens:
    mov     r8, [r13 + SchedBatch.seq_lens_ptr]
    test    r8, r8
    jz      .dec_upd
    mov     edx, [rbp + SchedReq.seq_len]
    add     edx, r14d
    mov     [r8 + rax*4], edx

.dec_upd:
    inc     eax
    mov     [rsp + 0x04], eax
    mov     [rbp + SchedReq.pending_toks], r14d
    mov     [rbp + SchedReq.last_tok_start], r15d
    add     r15d, r14d
    mov     [rsp + 0x00], r15d
    inc     dword [r13 + SchedBatch.n_decode_reqs]
    add     [r13 + SchedBatch.n_decode_toks], r14d
    add     [r13 + SchedBatch.n_lmhead_toks], r14d

.dec_next:
    dec     dword [rsp + 0x24]
    jz      .pass2_admit
    inc     ebx
    cmp     ebx, [r12 + Scheduler.max_reqs]
    jb      .dec_loop
    xor     ebx, ebx
    jmp     .dec_loop

    ; ========================================================================
    ; PASS 2: Admit WAITING requests -> PREFILLING (with RadixAttention hit!)
    ; ========================================================================
.pass2_admit:
    mov     eax, [rsp + 0x00]
    cmp     eax, [r12 + Scheduler.token_budget]
    jae     .pass3_prefill
    cmp     dword [r12 + Scheduler.n_waiting], 0
    je      .pass3_prefill

    cmp     dword [sched_max_run], 0
    je      .admit_uncapped
    ; Fill to the active limit during prefill. Once decoding starts,
    ; let this batch finish before admitting further waiting requests.
    cmp     dword [sched_batch_prefill], 0
    je      .admit_capped_loop
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    jne     .pass3_prefill
.admit_capped_loop:
    mov     eax, [r12 + Scheduler.n_active]
    cmp     eax, [sched_max_run]
    jae     .pass3_prefill
    cmp     dword [r12 + Scheduler.n_waiting], 0
    je      .pass3_prefill
    ; Pick WAITING request with minimum req_id (strict FIFO, avoids slot starvation)
    mov     r8, [r12 + Scheduler.reqs]
    xor     r9d, r9d
    mov     ebx, -1
    mov     r10, -1
.mr_scan:
    cmp     r9d, [r12 + Scheduler.max_reqs]
    jae     .mr_done
    cmp     dword [r8 + SchedReq.state], REQ_STATE_WAITING
    jne     .mr_next
    mov     r11, [r8 + SchedReq.req_id]
    cmp     r11, r10
    jae     .mr_next
    mov     r10, r11
    mov     ebx, r9d
.mr_next:
    add     r8, SchedReq_size
    inc     r9d
    jmp     .mr_scan
.mr_done:
    cmp     ebx, -1
    je      .pass3_prefill
    mov     rbp, rbx
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]
    jmp     .admit_have_slot
.admit_uncapped:
    xor     ebx, ebx                        ; slot r = 0
.admit_loop:
    cmp     ebx, [r12 + Scheduler.max_reqs]
    jae     .pass3_prefill

    mov     rbp, rbx
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]
    cmp     dword [rbp + SchedReq.state], REQ_STATE_WAITING
    jne     .admit_next
.admit_have_slot:

    ; Ensure at least 1 free page in both pools before admitting (backpressure!)
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_free_count
    mov     r14d, eax
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_free_count
    test    r14d, r14d
    jz      .admit_evict
    test    eax, eax
    jnz     .admit_match

.admit_evict:
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .pass3_prefill                  ; no radix to evict -> stop admitting
    mov     esi, 1
    mov     edx, 1
    call    radix_evict_lru
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_free_count
    test    eax, eax
    jz      .pass3_prefill
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_free_count
    test    eax, eax
    jz      .pass3_prefill

.admit_match:
    ; Get bt_full_row and bt_swa_row
    mov     rdi, r12
    mov     esi, ebx
    call    sched_get_bt_rows
    mov     [rsp + 0x10], rax
    mov     [rsp + 0x18], rdx

    xor     r14d, r14d                      ; hit_pages = 0
    mov     dword [rsp + 0x08], RADIX_NULL  ; last_node = RADIX_NULL

    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .admit_done_match
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    test    rsi, rsi
    jz      .admit_done_match
    mov     edx, [rbp + SchedReq.prompt_len]
    add     edx, [rbp + SchedReq.gen_toks]  ; replay excludes the pending input token
    cmp     edx, KV_PAGE_SIZE
    jbe     .admit_done_match               ; need > 16 tokens to leave >= 1 uncached token
    dec     edx                             ; match up to replay end - 1 so final token runs!
    mov     rcx, [rsp + 0x10]               ; out_full_pages
    mov     r8,  [rsp + 0x18]               ; out_swa_pages
    lea     r9,  [rsp + 0x08]               ; &last_node
    call    radix_match_prefix_swa          ; usable hit: live SWA window before the first new token
    mov     r14d, eax                       ; hit_pages

    ; Hybrid SWA window guard: ensure every trailing page in [max(0, hit-window) .. hit-1]
    ; has a live pid_swa (!= RADIX_NULL). Same page count as radix_match_prefix_swa and the
    ; reclaim (WINDOW / 16): asking for one page more (129 for 128) walks every hit whose
    ; tree keeps exactly one window back to zero.
.swa_guard_lp:
    test    r14d, r14d
    jz      .admit_done_match
    xor     ecx, ecx
    cmp     r14d, SCHED_SWA_WIN_PAGES
    jbe     .swa_g_scan
    lea     ecx, [r14d - SCHED_SWA_WIN_PAGES]
.swa_g_scan:
    mov     rdx, [rsp + 0x18]               ; out_swa_pages
.swa_g_inner:
    cmp     ecx, r14d
    jae     .swa_guard_ok
    cmp     dword [rdx + rcx*4], RADIX_NULL
    je      .swa_g_backoff
    inc     ecx
    jmp     .swa_g_inner
.swa_g_backoff:
    mov     eax, r14d
    sub     eax, ecx                        ; steps = old_hit - q
    mov     r14d, ecx                       ; new hit_pages = q
    mov     r8d, [rsp + 0x08]               ; last_node
    mov     r9, [r12 + Scheduler.radix]
    mov     r9, [r9 + RadixTree.nodes]
.swa_g_up:
    test    eax, eax
    jz      .swa_g_up_done
    cmp     r8d, RADIX_NULL
    je      .swa_g_up_done
    mov     r10, r8
    shl     r10, 6
    mov     r8d, [r9 + r10 + RadixNode.parent_idx]
    dec     eax
    jmp     .swa_g_up
.swa_g_up_done:
    mov     [rsp + 0x08], r8d
    jmp     .swa_guard_lp
.swa_guard_ok:

    ; Retain the full path. A sliding-window request only reads the trailing
    ; SWA window at a page-aligned resume. Earlier SWA references could keep
    ; the whole pool busy before a single prefill gets a chance to run.
    cmp     dword [sched_swa_pressure], 1
    jne     .ret_hit_start
    cmp     r14d, KV_SWA_MAX_PAGES_DEFAULT
    jbe     .ret_hit_start
    mov     rdi, [rsp + 0x18]
    lea     ecx, [r14d - KV_SWA_MAX_PAGES_DEFAULT]
    mov     eax, RADIX_NULL
    rep stosd
.ret_hit_start:
    xor     r15d, r15d                      ; p = 0
.ret_hit_lp:
    mov     rcx, [rsp + 0x10]
    mov     esi, [rcx + r15*4]
    cmp     esi, RADIX_NULL
    je      .ret_hit_swa
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_retain
.ret_hit_swa:
    mov     rcx, [rsp + 0x18]
    mov     esi, [rcx + r15*4]
    cmp     esi, RADIX_NULL
    je      .ret_hit_next
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_retain
.ret_hit_next:
    inc     r15d
    cmp     r15d, r14d
    jb      .ret_hit_lp

    ; Pin RadixTree path so matched nodes cannot be evicted while active
    mov     esi, [rsp + 0x08]
    cmp     esi, RADIX_NULL
    je      .admit_done_match
    mov     rdi, [r12 + Scheduler.radix]
    call    radix_pin_path

.admit_done_match:
    mov     [rbp + SchedReq.radix_hit_pages], r14d
    mov     eax, [rsp + 0x08]
    mov     [rbp + SchedReq.radix_tail_node], eax
    mov     [rbp + SchedReq.n_pages_alloc], r14d
    mov     [rbp + SchedReq.committed_pages], r14d
    mov     qword [rbp + RX_TAIL], 0

    mov     eax, r14d
    shl     eax, KV_PAGE_SHIFT              ; hit_toks = hit_pages * 16
    mov     [rbp + SchedReq.prefill_done], eax
    mov     [rbp + SchedReq.seq_len], eax
    mov     rcx, [r12 + Scheduler.step_counter]
    mov     [rbp + SchedReq.admit_step], rcx
%ifdef CB_H1
    ; New admission, including re-prefill after preemption.
    mov     dword [rbp + H1_MISSES], 0
%endif
    mov     dword [rbp + SchedReq.state], REQ_STATE_PREFILLING

    dec     dword [r12 + Scheduler.n_waiting]
    inc     dword [r12 + Scheduler.n_active]
    mov     eax, eax
    add     [r12 + Scheduler.stat_radix_hits], rax

.admit_next:
    cmp     dword [sched_max_run], 0
    jne     .admit_capped_loop
    inc     ebx
    jmp     .admit_loop

    ; ========================================================================
    ; PASS 3: Schedule chunked PREFILLING requests with remaining token_budget
    ; Under MS_SPX_TP4: use full token_budget (4096) for pure prefill,
    ; and cap total batch to 1024 by default when decoding requests are active.
    ; ========================================================================
.pass3_prefill:
%ifdef CB_H1
    ; Reuse the dead admission locals. Bit k is set before attempting
    ; slot k, even when its page allocation fails or the chunk shrinks.
    mov     qword [rsp + 0x10], 0
    mov     dword [rsp + 0x08], 0
    cmp     dword [sched_h1], 1
    jne     .h1_ready
    cmp     dword [r12 + Scheduler.max_reqs], 64
    ja      .h1_ready
    mov     dword [rsp + 0x08], 1
.h1_ready:
    ; v22 prefill-decode interval (TokenSpeed prefill-decode-interval; InferenceX musespark/tokenspeed/mi355x-fp4/README.md:41-46)
    cmp     dword [sched_pd_interval], 0
    je      .pd_go
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    jne     .pd_have_dec
    mov     dword [sched_pd_wait], 0        ; nobody decodes: prefill at once, start a fresh burst
    mov     dword [sched_pd_run], 0
    jmp     .pd_go
.pd_have_dec:
    cmp     dword [sched_pd_wait], 0
    je      .pd_go
    dec     dword [sched_pd_wait]
    mov     dword [rsp + 0x08], 0           ; suppressed prefill must not age H1_MISSES
    jmp     .finalize                       ; decode-only step (H1 locals are already initialised above)
.pd_go:
%endif
    xor     ebx, ebx                        ; slot r = 0
    ; The decoders no longer use the visit count. A zero quantum
    ; selects the original scan and its original grant policy.
    mov     dword [rsp + 0x20], 0
%ifdef CB_H1
    ; H1 uses a different slot-selection scheme and a visited mask.
    cmp     dword [rsp + 0x08], 0
    jne     .pref_loop
%endif
    cmp     dword [sched_batch_prefill], 2
    jne     .pref_loop
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    jne     .pref_loop
    ; Make one long contiguous chunk instead of rebuilding a page
    ; map and issuing a small chunk for every active prompt. Start
    ; with the longest remaining prompt. Break ties by slot number.
    mov     r8, [r12 + Scheduler.reqs]
    xor     r9d, r9d
    xor     r10d, r10d
.burst_scan:
    cmp     dword [r8 + SchedReq.state], REQ_STATE_PREFILLING
    jne     .burst_next
    mov     eax, [r8 + SchedReq.prompt_len]
    add     eax, [r8 + SchedReq.gen_toks]
    sub     eax, [r8 + SchedReq.prefill_done]
    jbe     .burst_next
    cmp     eax, r10d
    cmova   r10d, eax
    cmova   ebx, r9d
.burst_next:
    add     r8, SchedReq_size
    inc     r9d
    cmp     r9d, [r12 + Scheduler.max_reqs]
    jb      .burst_scan
    mov     eax, [r12 + Scheduler.token_budget]
    cmp     r10d, eax
    ja      .burst_use
    ; With less than a full budget remaining per prompt, two
    ; half-sized grants retain locality. Share smaller tails evenly.
    shr     eax, 1
    jz      .burst_short
    cmp     r10d, eax
    ja      .burst_use
.burst_short:
    xor     ebx, ebx
    jmp     .pref_loop
.burst_use:
    mov     [rsp + 0x24], r9d
    mov     [rsp + 0x20], eax
.pref_loop:
    mov     ecx, [r12 + Scheduler.token_budget]
%ifdef MS_SPX_TP4
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    je      .p3_bud_ok
%ifdef CB_H1
    cmp     ecx, [sched_mixed_cap]
    cmova   ecx, [sched_mixed_cap]
%else
    cmp     ecx, 1024
    jbe     .p3_bud_ok
    mov     ecx, 1024
%endif
.p3_bud_ok:
%endif
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    je      .p3_mix_ok
    mov     edx, [sched_mixed_budget]
    test    edx, edx
    jz      .p3_mix_ok
    cmp     edx, ecx
    cmovb   ecx, edx                        ; eff budget = min(eff budget, sched_mixed_budget)
.p3_mix_ok:
    mov     eax, [rsp + 0x00]               ; M_total
    cmp     eax, ecx
    jae     .finalize
%ifdef CB_H1
    cmp     dword [rsp + 0x08], 0
    je      .h1_selected
    ; Key is (-overdue_misses, remaining, slot). Miss counts below
    ; sched_h1_limit compare as zero. Keep the first equal slot in scan order.
    mov     r8, [r12 + Scheduler.reqs]
    xor     r9d, r9d
    xor     r10d, r10d
    mov     r11d, -1
    mov     ebx, -1
.h1_scan:
    bt      qword [rsp + 0x10], r9
    jc      .h1_skip
    cmp     dword [r8 + SchedReq.state], REQ_STATE_PREFILLING
    jne     .h1_skip
    mov     r14d, [r8 + SchedReq.prompt_len]
    add     r14d, [r8 + SchedReq.gen_toks]
    sub     r14d, [r8 + SchedReq.prefill_done]
    jbe     .h1_skip
    mov     r15d, [r8 + H1_MISSES]
    cmp     r15d, [sched_h1_limit]
    jae     .h1_age
    xor     r15d, r15d
.h1_age:
    cmp     r15d, r10d
    jb      .h1_skip
    ja      .h1_better
    cmp     r14d, r11d
    jae     .h1_skip
.h1_better:
    mov     ebx, r9d
    mov     r10d, r15d
    mov     r11d, r14d
.h1_skip:
    add     r8, SchedReq_size
    inc     r9d
    cmp     r9d, [r12 + Scheduler.max_reqs]
    jb      .h1_scan
    cmp     ebx, -1
    je      .finalize
    bts     qword [rsp + 0x10], rbx
.h1_selected:
%endif
    cmp     ebx, [r12 + Scheduler.max_reqs]
    jae     .finalize

    mov     rbp, rbx
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]
    cmp     dword [rbp + SchedReq.state], REQ_STATE_PREFILLING
    jne     .pref_next

    ; The original prompt boundary remains immutable for output indexing and SWA trim.
    mov     r14d, [rbp + SchedReq.prompt_len]
    add     r14d, [rbp + SchedReq.gen_toks]
    sub     r14d, [rbp + SchedReq.prefill_done]
    jbe     .pref_next

    ; chunk = min(rem, eff_budget - M_total)
    sub     ecx, [rsp + 0x00]
    ; Divide the remaining budget among the active prefills. When an
    ; earlier prompt ends, give its unused share to later prompts.
    ; Skipped decodes overestimate the denominator, never the grant.
    cmp     dword [sched_batch_prefill], 0
    je      .share_done
    mov     edx, [rsp + 0x20]
    test    edx, edx
    jz      .equal_shares
    cmp     ecx, edx
    cmova   ecx, edx
    jmp     .share_done
.equal_shares:
    mov     edi, [r12 + Scheduler.n_active]
    sub     edi, [r13 + SchedBatch.n_decode_reqs]
    jbe     .share_done
    sub     edi, [r13 + SchedBatch.n_prefill_reqs]
    jbe     .share_done
    cmp     edi, 1
    je      .share_done
    mov     eax, ecx
    xor     edx, edx
    div     edi
    cmp     edx, 1
    sbb     eax, -1                       ; ceil(remaining / shares)
    mov     ecx, eax
.share_done:
    cmp     r14d, ecx
    jbe     .pref_chk_pages
%ifdef CB_H1
    ; A tiny leftover must not repeatedly reset a second long request's age.
    ; Always allow a first prefill and any final grant which fits the budget.
    cmp     ecx, 64
    jae     .pf_room
    cmp     dword [sched_align64], 1
    jne     .pf_room
    cmp     dword [r13 + SchedBatch.n_prefill_reqs], 0
    jne     .pref_next
.pf_room:
%endif
    mov     r14d, ecx

.pref_chk_pages:
    ; target_pages = (prefill_done + chunk + 15) >> 4
    mov     edx, [rbp + SchedReq.prefill_done]
    add     edx, r14d
    add     edx, 15
    shr     edx, KV_PAGE_SHIFT
    cmp     edx, [r12 + Scheduler.max_pages_req]
    jbe     .pref_ensure
    mov     edx, [r12 + Scheduler.max_pages_req]
    mov     r14d, edx
    shl     r14d, KV_PAGE_SHIFT
    sub     r14d, [rbp + SchedReq.prefill_done]
    jbe     .pref_next

.pref_ensure:
%ifdef CB_H1
    SCHED_ALIGN_PF_END
%endif
    mov     rdi, r12
    mov     esi, ebx
    xor     ecx, ecx                        ; allow_preempt = 0 (shrink chunk instead!)
    mov     r8, r13
    call    sched_ensure_pages
    test    eax, eax
    jns     .pref_emit

    ; Pool was tight -> shrink chunk to fit available pages in both pools
    mov     rdi, [r12 + Scheduler.full_pool]
    call    kv_pool_free_count
    mov     r15d, eax
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_free_count
    cmp     eax, r15d
    cmova   eax, r15d                       ; eax = min(free_full, free_swa)

    mov     edx, [rbp + SchedReq.n_pages_alloc]
    add     edx, eax                        ; max_pages
    mov     ecx, edx
    shl     ecx, KV_PAGE_SHIFT              ; max_pos
    sub     ecx, [rbp + SchedReq.prefill_done]
    jle     .pref_next                      ; 0 tokens fit right now
    cmp     ecx, r14d
    jae     .pref_next
    mov     r14d, ecx
%ifdef CB_H1
    SCHED_ALIGN_PF_END
%endif

    mov     rdi, r12
    mov     esi, ebx
    xor     ecx, ecx
    mov     r8, r13
    call    sched_ensure_pages
    test    eax, eax
    js      .pref_next

.pref_emit:
    ; Emit r14d tok_meta entries: lo32 = prefill_done + k, hi32 = r
    mov     r15d, [rsp + 0x00]              ; tok_start = M_total
    mov     r8, [r13 + SchedBatch.tok_meta_ptr]
    test    r8, r8
    jz      .pref_emit_tiles
    mov     r9d, [rbp + SchedReq.prefill_done]
    xor     ecx, ecx
.pref_meta_lp:
    mov     eax, r9d
    add     eax, ecx
    mov     rdx, rbx
    shl     rdx, 32
    or      rax, rdx
    mov     edx, r15d
    add     edx, ecx
    mov     [r8 + rdx*8], rax
    inc     ecx
    cmp     ecx, r14d
    jb      .pref_meta_lp

.pref_emit_tiles:
    ; Emit ceil(chunk / 8) AttnTileDescs
    mov     r8, [r13 + SchedBatch.attn_tiles_ptr]
    test    r8, r8
    jz      .pref_record
    xor     ecx, ecx                        ; off = 0
.pref_tile_lp:
    cmp     ecx, r14d
    jae     .pref_record
    mov     eax, [r13 + SchedBatch.n_attn_tiles]
    cmp     eax, SCHED_MAX_ATTN_TILES
    jae     .pref_record
    mov     edx, r14d
    sub     edx, ecx
    cmp     edx, SCHED_ATTN_TILE_M
    jbe     .tile_m_ok
    mov     edx, SCHED_ATTN_TILE_M
.tile_m_ok:
    mov     r9, rax
    shl     r9, 4                           ; * 16
    mov     r10d, r15d
    add     r10d, ecx                       ; tok_offset = tok_start + off
    mov     [r8 + r9 + AttnTileDesc.tok_offset], r10d
    mov     r10d, [rbp + SchedReq.prefill_done]
    add     r10d, ecx                       ; seq_pos = prefill_done + off
    mov     [r8 + r9 + AttnTileDesc.seq_pos], r10d
    mov     [r8 + r9 + AttnTileDesc.req_slot], ebx
    mov     [r8 + r9 + AttnTileDesc.tile_m], edx
    inc     dword [r13 + SchedBatch.n_attn_tiles]
    add     ecx, edx
    jmp     .pref_tile_lp

.pref_record:
    mov     eax, [rsp + 0x04]               ; idx = n_reqs_in_batch
    mov     [r13 + SchedBatch.req_slots + rax*4], ebx
    mov     [r13 + SchedBatch.req_tok_start + rax*4], r15d
    mov     [r13 + SchedBatch.req_tok_count + rax*4], r14d

    mov     r8, [r13 + SchedBatch.q_offsets_ptr]
    test    r8, r8
    jz      .pref_seqlens
    mov     [r8 + rax*4], r15d
.pref_seqlens:
    mov     r8, [r13 + SchedBatch.seq_lens_ptr]
    test    r8, r8
    jz      .pref_upd
    mov     edx, [rbp + SchedReq.prefill_done]
    add     edx, r14d
    mov     [r8 + rax*4], edx

.pref_upd:
    inc     eax
    mov     [rsp + 0x04], eax
    mov     [rbp + SchedReq.pending_toks], r14d
    mov     [rbp + SchedReq.last_tok_start], r15d
    add     r15d, r14d
    mov     [rsp + 0x00], r15d
    inc     dword [r13 + SchedBatch.n_prefill_reqs]
    add     [r13 + SchedBatch.n_prefill_toks], r14d

    ; Selective LM head: only if this chunk completes the prompt!
    mov     edx, [rbp + SchedReq.prefill_done]
    add     edx, r14d
    mov     eax, [rbp + SchedReq.prompt_len]
    add     eax, [rbp + SchedReq.gen_toks]
    cmp     edx, eax
    jb      .pref_next
    inc     dword [r13 + SchedBatch.n_lmhead_toks]

.pref_next:
    inc     ebx
    cmp     dword [rsp + 0x20], 0
    je      .pref_loop
    ; Wrap at most once, including when the preferred slot failed
    ; an allocation. No prefill request can appear twice.
    dec     dword [rsp + 0x24]
    jz      .finalize
    cmp     ebx, [r12 + Scheduler.max_reqs]
    jb      .pref_loop
    xor     ebx, ebx
    jmp     .pref_loop

    ; ========================================================================
    ; FINALIZE BATCH
    ; ========================================================================
.finalize:
%ifdef CB_H1
    ; v22: count prefill-carrying steps that also decode; after BURST of them owe INTERVAL decode-only steps
    cmp     dword [sched_pd_interval], 0
    je      .pd_acct_done
    cmp     dword [r13 + SchedBatch.n_decode_reqs], 0
    je      .pd_acct_done
    cmp     dword [r13 + SchedBatch.n_prefill_reqs], 0
    jne     .pd_acct_inc
    mov     dword [sched_pd_run], 0         ; decode-only step: an unfinished burst does not carry over
    jmp     .pd_acct_done
.pd_acct_inc:
    inc     dword [sched_pd_run]
    mov     eax, [sched_pd_run]
    cmp     eax, [sched_pd_burst]
    jb      .pd_acct_done
    mov     eax, [sched_pd_interval]
    mov     [sched_pd_wait], eax
    mov     dword [sched_pd_run], 0
.pd_acct_done:
    cmp     dword [rsp + 0x08], 0
    je      .h1_counted
    mov     r8, [r12 + Scheduler.reqs]
    mov     ecx, [r12 + Scheduler.max_reqs]
.h1_count:
    cmp     dword [r8 + SchedReq.state], REQ_STATE_PREFILLING
    jne     .h1_continue
    cmp     dword [r8 + SchedReq.pending_toks], 0
    jne     .h1_served
    cmp     dword [r8 + H1_MISSES], -1
    je      .h1_continue
    inc     dword [r8 + H1_MISSES]
    jmp     .h1_continue
.h1_served:
    mov     dword [r8 + H1_MISSES], 0
.h1_continue:
    add     r8, SchedReq_size
    dec     ecx
    jnz     .h1_count
.h1_counted:
%endif
    mov     eax, [rsp + 0x00]               ; M_total
    mov     [r13 + SchedBatch.M_total], eax
    mov     edx, eax
    add     edx, 15
    and     edx, ~15
    mov     [r13 + SchedBatch.M_pad16], edx

    ; Final sentinel entry in q_offsets_ptr[n_reqs_in_batch] = M_total
    mov     r8, [r13 + SchedBatch.q_offsets_ptr]
    test    r8, r8
    jz      .inc_step
    mov     ecx, [rsp + 0x04]
    mov     [r8 + rcx*4], eax

.inc_step:
    inc     qword [r12 + Scheduler.step_counter]

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 sched_step_complete(Scheduler *s [rdi], u32 slot_idx [esi],
; u32 accepted_len [edx], u32 is_eos [ecx])
; Advances prefill or speculative decode state for slot_idx:
; - PREFILLING: advances prefill_done/seq_len, evicts SWA window, commits
; full 16-tok blocks to RadixTree, transitions to DECODING (or FINISHED).
; - DECODING: advances seq_len/gen_toks by accepted_len (1..pending_toks),
; rolls back unused speculative tail pages, evicts SWA window (2048),
; commits newly completed 16-tok blocks to RadixTree, finishes on EOS/budget.
; Returns eax = new REQ_STATE_* (or -1 on invalid slot).
; ----------------------------------------------------------------------------
sched_step_complete:
    cmp     esi, [rdi + Scheduler.max_reqs]
    jae     .invalid

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                         ; 6 pushes + 24B = 72B -> 16B aligned
    ; Stack locals:
    ; [rsp + 0x00] = bt_full_row (u64)
    ; [rsp + 0x08] = bt_swa_row (u64)

    mov     r12, rdi                        ; s
    mov     r13d, esi                       ; slot
    mov     r14d, edx                       ; accepted_len
    mov     r15d, ecx                       ; is_eos

    mov     rbp, r13
    shl     rbp, 7
    add     rbp, [r12 + Scheduler.reqs]

    mov     rdi, r12
    mov     esi, r13d
    call    sched_get_bt_rows
    mov     [rsp + 0x00], rax
    mov     [rsp + 0x08], rdx

    mov     eax, [rbp + SchedReq.state]
    cmp     eax, REQ_STATE_PREFILLING
    je      .complete_prefill
    cmp     eax, REQ_STATE_DECODING
    je      .complete_decode
    jmp     .ret_state

.complete_prefill:
    mov     ebx, [rbp + SchedReq.pending_toks]
    mov     dword [rbp + SchedReq.pending_toks], 0
    add     [rbp + SchedReq.prefill_done], ebx
    mov     eax, [rbp + SchedReq.prefill_done]
    mov     [rbp + SchedReq.seq_len], eax
    mov     ebx, ebx
    add     [r12 + Scheduler.stat_prefill_toks], rbx

    cmp     dword [sched_swa_radix_commit_first], 1
    je      .pref_commit_first_cap

    ; Default (PLASM_SWA_RADIX_COMMIT_FIRST=0): evict rolled-over SWA pages outside window=2048
    mov     rdi, [r12 + Scheduler.swa_pool]
    test    rdi, rdi
    jz      .pref_commit
    mov     rsi, [rsp + 0x08]
    mov     edx, [rbp + SchedReq.seq_len]
    call    sched_swa_advance
    mov     eax, eax
    add     [r12 + Scheduler.stat_swa_evicted], rax
    jmp     .pref_commit

.pref_commit_first_cap:
    ; Opt-in (PLASM_SWA_RADIX_COMMIT_FIRST=1): capture the PREVIOUS expiry boundary
    ; before either cursor changes, then commit to RadixTree before SWA eviction.
    xor     ebx, ebx
    cmp     dword [sched_fast_radix], 1
    jne     .pref_commit
    cmp     dword [rbp + RX_TAIL], 0
    je      .pref_commit
    mov     eax, [rbp + SchedReq.committed_pages]
    sub     eax, ((KV_SWA_WINDOW_DEFAULT + KV_PAGE_SIZE - 1) >> KV_PAGE_SHIFT)
    cmova   ebx, eax

.pref_commit:
    ; Incrementally commit newly completed 16-tok pages to RadixTree
    mov     eax, [rbp + SchedReq.seq_len]
    shr     eax, KV_PAGE_SHIFT
    cmp     eax, [rbp + SchedReq.committed_pages]
    jbe     .pref_after_commit
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .pref_after_commit
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    test    rsi, rsi
    jz      .pref_after_commit
    mov     edx, [rbp + SchedReq.seq_len]
    mov     rcx, [rsp + 0x00]
    mov     r8,  [rsp + 0x08]
    call    sched_radix_append
    cmp     eax, 0
    jl      .pref_after_commit
    mov     eax, [rbp + SchedReq.seq_len]
    shr     eax, KV_PAGE_SHIFT
    mov     [rbp + SchedReq.committed_pages], eax
    inc     qword [r12 + Scheduler.stat_radix_commits]

.pref_after_commit:
    cmp     dword [sched_swa_radix_commit_first], 1
    jne     .pref_check_done

.pref_evict:
    mov     rdi, [r12 + Scheduler.swa_pool]
    test    rdi, rdi
    jz      .pref_check_done
    mov     rsi, [rsp + 0x08]
    mov     edx, [rbp + SchedReq.seq_len]
    mov     rax, rbx
    shl     rax, KV_PAGE_SHIFT
    cmp     rdx, rax
    jb      .pref_evict_call
    lea     rsi, [rsi + rbx*4]
    sub     edx, eax
.pref_evict_call:
    call    kv_hybrid_evict_swa_window
    mov     eax, eax
    add     [r12 + Scheduler.stat_swa_evicted], rax

.pref_check_done:
    mov     eax, [rbp + SchedReq.prefill_done]
    mov     r11d, [rbp + SchedReq.prompt_len]
    add     r11d, [rbp + SchedReq.gen_toks]
    cmp     eax, r11d
    jb      .ret_state

    ; Honor the original generation limit after a replay.
    test    r15d, r15d
    jnz     .do_finish
    mov     eax, [rbp + SchedReq.gen_toks]
    cmp     eax, [rbp + SchedReq.max_new_toks]
    jae     .do_finish
    mov     dword [rbp + SchedReq.state], REQ_STATE_DECODING
    jmp     .ret_state

.complete_decode:
    mov     ebx, [rbp + SchedReq.pending_toks]
    mov     dword [rbp + SchedReq.pending_toks], 0
    ; Clamp accepted_len to [0 .. pending_toks]
    cmp     r14d, ebx
    jbe     .acc_ok
    mov     r14d, ebx
.acc_ok:
    add     [rbp + SchedReq.seq_len], r14d
    add     [rbp + SchedReq.gen_toks], r14d
    mov     eax, r14d
    add     [r12 + Scheduler.stat_decode_toks], rax

    ; Speculative rollback: release any allocated tail pages >= ceil(seq_len / 16)
    mov     ebx, [rbp + SchedReq.seq_len]
    add     ebx, 15
    shr     ebx, KV_PAGE_SHIFT              ; keep_pages
.rb_loop:
    mov     ecx, [rbp + SchedReq.n_pages_alloc]
    cmp     ecx, ebx
    jbe     .rb_done
    dec     ecx
    mov     [rbp + SchedReq.n_pages_alloc], ecx

    ; Release bt_full_row[ecx]
    mov     rax, [rsp + 0x00]
    mov     esi, [rax + rcx*4]
    cmp     esi, RADIX_NULL
    je      .rb_swa
    mov     dword [rax + rcx*4], RADIX_NULL
    mov     rdi, [r12 + Scheduler.full_pool]
    push    rcx
    call    kv_pool_release
    pop     rcx

.rb_swa:
    mov     rax, [rsp + 0x08]
    mov     esi, [rax + rcx*4]
    cmp     esi, RADIX_NULL
    je      .rb_loop
    mov     dword [rax + rcx*4], RADIX_NULL
    mov     rdi, [r12 + Scheduler.swa_pool]
    call    kv_pool_release
    jmp     .rb_loop

.rb_done:
    ; SWA window=2048 rolling eviction
    mov     rdi, [r12 + Scheduler.swa_pool]
    test    rdi, rdi
    jz      .dec_commit
    mov     rsi, [rsp + 0x08]
    mov     edx, [rbp + SchedReq.seq_len]
    call    sched_swa_advance
    mov     eax, eax
    add     [r12 + Scheduler.stat_swa_evicted], rax

.dec_commit:
    ; Incremental RadixAttention commit of newly completed 16-tok pages
    mov     eax, [rbp + SchedReq.seq_len]
    shr     eax, KV_PAGE_SHIFT
    cmp     eax, [rbp + SchedReq.committed_pages]
    jbe     .dec_check_done
    mov     rdi, [r12 + Scheduler.radix]
    test    rdi, rdi
    jz      .dec_check_done
    mov     rsi, [rbp + SchedReq.tok_buf_ptr]
    test    rsi, rsi
    jz      .dec_check_done
    mov     edx, [rbp + SchedReq.seq_len]
    mov     rcx, [rsp + 0x00]
    mov     r8,  [rsp + 0x08]
    call    sched_radix_append
    cmp     eax, 0
    jl      .dec_check_done
    mov     eax, [rbp + SchedReq.seq_len]
    shr     eax, KV_PAGE_SHIFT
    mov     [rbp + SchedReq.committed_pages], eax
    inc     qword [r12 + Scheduler.stat_radix_commits]

.dec_check_done:
    test    r15d, r15d
    jnz     .do_finish
    mov     eax, [rbp + SchedReq.gen_toks]
    cmp     eax, [rbp + SchedReq.max_new_toks]
    jb      .ret_state

.do_finish:
    mov     rdi, r12
    mov     esi, r13d
    call    sched_finish_slot

.ret_state:
    mov     eax, [rbp + SchedReq.state]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.invalid:
    mov     eax, -1
    ret

; Cancel an owned request when no batch is in flight. Never commit a
; pending chunk. Leave a finished slot for the usual response and reap.
; rdi = scheduler, esi = slot. A second call has no effect.
global sched_cancel_req
sched_cancel_req:
    cmp     esi, [rdi + Scheduler.max_reqs]
    jae     .done
    mov     eax, esi
    shl     rax, 7
    add     rax, [rdi + Scheduler.reqs]
    mov     edx, [rax + SchedReq.state]
    cmp     edx, REQ_STATE_WAITING
    je      .waiting
    cmp     edx, REQ_STATE_PREFILLING
    je      .active
    cmp     edx, REQ_STATE_DECODING
    jne     .done
.active:
    push    rdi
    push    rax
    sub     rsp, 8
    call    sched_release_slot_pages
    add     rsp, 8
    pop     rax
    pop     rdi
    dec     dword [rdi + Scheduler.n_active]
    jmp     .finish
.waiting:
    ; Initial waiting slots have no pages. Preemption releases all pages
    ; and unpins the prefix before it makes a slot wait again.
    dec     dword [rdi + Scheduler.n_waiting]
.finish:
    mov     dword [rax + SchedReq.pending_toks], 0
    mov     dword [rax + SchedReq.state], REQ_STATE_FINISHED
    inc     dword [rdi + Scheduler.n_finished_total]
.done:
    ret

; Internal helper. Same ABI as radix_insert, plus rbp = current request.
; The cursor starts empty even for cached admissions: a first full walk
; handles any SWA refill. Previously inserted tokens never change, and
; earlier BT entries can only go from live to absent until slot release.
sched_radix_append:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2 pushes + 8B -> 16B aligned for nested calls
    mov     rbx, rdi                        ; save tree
    mov     eax, [rbp + RX_TAIL]
    mov     [rsp], eax                      ; 0: first append of this request
    cmp     dword [sched_fast_radix], 1
    jne     .slow_ins
    xor     r9d, r9d
    mov     eax, [rbp + RX_TAIL]
    test    eax, eax
    jz      .insert
    mov     r10d, [rbp + RX_EPOCH]
    ; A 64-bit comparison disables reuse after 2^32 evictions. An evicted
    ; index can already have been recycled, even if its flags look valid.
    cmp     r10, [rdi + RadixTree.stat_evictions]
    jne     .insert
    mov     r9d, [rbp + SchedReq.committed_pages]
    shl     r9, 32
    or      r9, rax
.insert:
    call    radix_insert_resume
    ; Failure (-1) clears the cursor, even after a partial insertion.
    lea     ecx, [rax + 1]
    mov     [rbp + RX_TAIL], ecx
    mov     ecx, [rbx + RadixTree.stat_evictions]
    mov     [rbp + RX_EPOCH], ecx
    jmp     .after_ins
.slow_ins:
    call    radix_insert
.after_ins:
    mov     r12d, eax                       ; preserve leaf_node_id (or -1)
    test    r12d, r12d
    js      .append_ret
    ; Eagerly trim dead interior SWA pages strictly above the trailing keep window
    ; (default 192 = 128-page SWA window + 64-page margin; 0 disables eager trim)
    mov     edx, [sched_swa_trim_keep]
    test    edx, edx
    jz      .append_ret
    ; Also keep the window that ends at the prompt end: the next turn of a conversation re-sends the recorded
    ; reply, so it diverges from our cache where our prompt ended. keep += full pages committed past the prompt.
    mov     eax, [rbp + SchedReq.seq_len]
    shr     eax, KV_PAGE_SHIFT
    mov     ecx, [rbp + SchedReq.prompt_len]
    shr     ecx, KV_PAGE_SHIFT
    mov     r9d, [sched_swa_ckpt]
    test    r9d, r9d
    jnz     .trim_strict
    sub     eax, ecx
    jbe     .trim_keep_ok
    add     edx, eax
.trim_keep_ok:
    mov     rdi, rbx
    mov     esi, r12d
    call    radix_swa_trim
    jmp     .append_ret

    ; Strict: eax = pages now, ecx = prompt pages, committed_pages = pages before this append. Exactly the
    ; pages that left a kept window with this append are visited, whether or not they are live.
.trim_strict:
    mov     r8d, [rbp + SchedReq.committed_pages]
    cmp     eax, ecx
    ja      .trim_reply
    ; prompt: [before - keep, now - keep), checkpoints stay
    mov     ecx, eax
    sub     ecx, r8d                        ; pages appended = pages that left the window
    jbe     .append_ret
    mov     r8d, eax
    sub     r8d, edx
    jbe     .append_ret                     ; still inside the first window
    dec     r8d                             ; page index of the first candidate (deepest)
    cmp     dword [rsp], 0
    jne     .trim_span
    or      ecx, -1                         ; first append: down to the root, whatever earlier turns left there
    jmp     .trim_span
.trim_reply:
    ; reply: [max(prompt end, before - window), now - window). The keep window at the prompt end stays.
    mov     edx, SCHED_SWA_WIN_PAGES
    sub     r8d, edx
    jb      .trim_reply_lo
    cmp     r8d, ecx
    cmovb   r8d, ecx
    jmp     .trim_reply_n
.trim_reply_lo:
    mov     r8d, ecx
.trim_reply_n:
    sub     eax, edx                        ; now - window
    jbe     .append_ret
    mov     ecx, eax
    sub     ecx, r8d
    jbe     .append_ret
    lea     r8d, [rax - 1]
    xor     r9d, r9d                        ; no checkpoints
.trim_span:
    mov     rdi, rbx
    mov     esi, r12d
    call    radix_swa_trim_span
.append_ret:
    mov     eax, r12d
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; A successful insertion follows SWA eviction. Pages strictly below the
; prior cutoff are already null. Shift the BT row and the token length by
; the same number of pages, retaining release order and the partial tail.
sched_swa_advance:
    cmp     dword [sched_fast_radix], 1
    jne     kv_hybrid_evict_swa_window
    cmp     dword [rbp + RX_TAIL], 0
    je      kv_hybrid_evict_swa_window
    mov     eax, [rbp + SchedReq.committed_pages]
    sub     eax, ((KV_SWA_WINDOW_DEFAULT + KV_PAGE_SIZE - 1) >> KV_PAGE_SHIFT)
    jbe     kv_hybrid_evict_swa_window
    lea     rsi, [rsi + rax*4]
    shl     eax, KV_PAGE_SHIFT
    sub     edx, eax
    jmp     kv_hybrid_evict_swa_window

; Tree in rdi, desired free SWA count in esi. Bounded by max_nodes.
; Keep the full page, tree links, pin and both LRU lists unchanged.
sched_swa_reclaim:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, [rdi + RadixTree.swa_pool]
    mov     r13, [rdi + RadixTree.nodes]
    mov     r14d, [rdi + RadixTree.max_nodes]
    mov     r15d, esi
    mov     rbx, [r12 + KvPool.ref_cnt]
.loop:
    test    r14d, r14d
    jz      .done
    mov     eax, [r13 + RadixNode.flags]
    and     eax, RADIX_NODE_VALID | RADIX_NODE_SWA_LIVE | RADIX_NODE_PINNED_SYS | RADIX_NODE_IN_SWA_LRU
    cmp     eax, RADIX_NODE_VALID | RADIX_NODE_SWA_LIVE
    jne     .next
    cmp     dword [r13 + RadixNode.ref_cnt], 0
    je      .next
    mov     esi, [r13 + RadixNode.pid_swa]
    cmp     esi, [r12 + KvPool.num_pages]
    jae     .next
    cmp     word [rbx + rsi*2], 1
    jne     .next
    mov     dword [r13 + RadixNode.pid_swa], RADIX_NULL
    and     dword [r13 + RadixNode.flags], ~RADIX_NODE_SWA_LIVE
    mov     rdi, r12
    call    kv_pool_release
    cmp     [r12 + KvPool.free_top], r15d
    jae     .done
.next:
    add     r13, RadixNode_size
    dec     r14d
    jmp     .loop
.done:
    mov     eax, [r12 + KvPool.free_top]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 radix_match_prefix_swa(RadixTree *tree [rdi], const u32 *tokens [rsi], u32 n_tokens [edx],
;                            u32 *out_full_pages [rcx], u32 *out_swa_pages [r8], u32 *out_last_node [r9])
; radix_match_prefix, shortened to a hit the engine can resume from. The scheduler releases a
; request's SWA pages outside the sliding window before radix_insert, so cached nodes keep a
; RADIX_NULL pid_swa except near the end of each inserted sequence. The first new token at
; position 16*H attends to SWA keys from 16*H - (window - 1), i.e. logical pages
; H - SWA_WIN_PAGES .. H - 1: those must be live, and every full page 0 .. H - 1 must be live.
; Otherwise attention reads page 0xffffffff (base - 4 KiB). Backs H off to the largest usable
; length (each null page j inside the window forces H <= j), clears out_*[H .. hit) and re-matches
; at H so *out_last_node is the node of page H - 1 (RADIX_NULL for H = 0). out_swa_pages NULL =
; no SWA pool: only the full check applies. Counts cuts in radix_swa_cuts / radix_swa_cut_pages.
; ----------------------------------------------------------------------------
global radix_match_prefix_swa
radix_match_prefix_swa:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                         ; 16-byte aligned for the calls
    mov     r12, rdi                        ; tree
    mov     r13, rsi                        ; tokens
    mov     r14, rcx                        ; out_full_pages
    mov     r15, r8                         ; out_swa_pages
    mov     [rsp + 0x00], r9                ; out_last_node
    call    radix_match_prefix              ; same arguments
    mov     ebx, eax                        ; h = raw hit pages
    mov     ebp, eax                        ; H = usable hit pages

    ; every full page live
    test    r14, r14
    jz      .swa
    xor     ecx, ecx
.full_lp:
    cmp     ecx, ebp
    jae     .swa
    cmp     dword [r14 + rcx*4], RADIX_NULL
    je      .full_cut
    inc     ecx
    jmp     .full_lp
.full_cut:
    mov     ebp, ecx

.swa:
    test    r15, r15
    jz      .settle
.win_lp:
    test    ebp, ebp
    jz      .settle
    mov     ecx, ebp
    sub     ecx, SCHED_SWA_WIN_PAGES        ; lo = max(0, H - window pages)
    jae     .lo_ok
    xor     ecx, ecx
.lo_ok:
    mov     edx, ebp
.scan_lp:
    dec     edx                             ; j = H - 1 .. lo
    cmp     dword [r15 + rdx*4], RADIX_NULL
    je      .win_cut
    cmp     edx, ecx
    ja      .scan_lp
    jmp     .settle                         ; window live
.win_cut:
    mov     ebp, edx                        ; H = j, then check the new window
    jmp     .win_lp

.settle:
    cmp     ebp, ebx
    je      .ret
    mov     ecx, ebp
.clr_lp:
    cmp     ecx, ebx
    jae     .clr_done
    test    r14, r14
    jz      .clr_swa
    mov     dword [r14 + rcx*4], RADIX_NULL
.clr_swa:
    test    r15, r15
    jz      .clr_next
    mov     dword [r15 + rcx*4], RADIX_NULL
.clr_next:
    inc     ecx
    jmp     .clr_lp
.clr_done:
    inc     qword [radix_swa_cuts]
    mov     eax, ebx
    sub     eax, ebp
    add     [radix_swa_cut_pages], rax
    test    ebp, ebp
    jnz     .rematch
    mov     rax, [rsp + 0x00]
    test    rax, rax
    jz      .ret
    mov     dword [rax], RADIX_NULL
    jmp     .ret
.rematch:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebp
    shl     edx, KV_PAGE_SHIFT
    mov     rcx, r14
    mov     r8, r15
    mov     r9, [rsp + 0x00]
    call    radix_match_prefix              ; exactly H pages: sets *out_last_node
.ret:
    mov     eax, ebp
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
