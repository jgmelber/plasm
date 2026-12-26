; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kv_offload.asm
; Zero-Libc KV Offload Engine: moves radix pages between HBM and the host
; tiers (kv_host_tier.asm) through an abstract copy queue.
;
; Pure x86-64 NASM 2.16+ (System V ABI, zero libc dependencies).
;
; Copy backend (filled in by the engine; SDMA queue or copy kernel):
;   u64 copy_submit(void *ctx, u32 dir, u32 pool, u32 hbm_pid, u64 host_addr)
;       Copies one whole page between HBM page hbm_pid of pool (0 full,
;       1 SWA) and the contiguous host page at host_addr. dir 0 = D2H,
;       1 = H2D. The backend owns the HBM layout: a page may be spread over
;       many planes (per layer, data and scales), gathered to / scattered
;       from the packed host page. Returns a ticket > 0, or 0 if refused.
;       Tickets increase with each submit.
;   u64 copy_done(void *ctx)
;       Returns the highest completed ticket. Completion is in order.
;
; Demote (best effort): radix_evict_lru_ex hands evicted pages over, and
; SWA pages it tombstones under SWA pressure. Each full page (and its live
; SWA page) goes to its host tier: put_begin
; (WRITING), D2H copy, and at completion put_end (READY) and the HBM page
; is released. A duplicate, a full host tier, the in-flight byte budget or
; a full op ring releases the HBM page at once (the cached copy is lost).
;
; Restore: kv_offload_plan_restore (kv_host_tier.asm) gives the plan and
; pins the host pages and the HBM prefix path. kv_offload_restore_begin
; takes over those pins, allocates HBM pages, and queues the H2D copies.
; kv_offload_poll retires copies; a restore becomes READY when its last
; copy lands. kv_offload_restore_finish inserts the pages into the radix
; tree (the scheduler's radix match then returns k for exact plans) and
; drops every reference the restore held. kv_offload_restore_cancel is
; safe while copies are in flight: the pages are freed when they land.
;
; Exports:
; - kv_offload_init(eng) -> i32
; - kv_offload_demote(eng, need_full, need_swa) -> u32 pages evicted from HBM
; - kv_offload_poll(eng) -> u32 ops retired
; - kv_offload_restore_begin(eng, req, plan, full_pages, swa_pages) -> i32 id,
;   -1 (nothing consumed: the caller still owns the plan), -3 (too large for
;   the op ring: plan fewer tokens)
; - kv_offload_restore_state(eng, id) -> u32 (0 free or stale id, 1 copying, 2 ready, 3 cancelled)
; - kv_offload_restore_finish(eng, id) -> i32 leaf node, -1 none, -2 not ready
; - kv_offload_restore_cancel(eng, id)
; ============================================================================

bits 64
default rel

%include "serving_consts.inc"

extern kv_pool_alloc
extern kv_pool_release
extern kv_pool_free_count
extern radix_evict_lru_ex
extern radix_insert
extern radix_unpin_path
extern host_tier_put_begin
extern host_tier_put_end
extern host_tier_put_abort
extern host_tier_page_ptr
extern host_tier_unpin

%define OFL_OP_DEMOTE       1
%define OFL_OP_RESTORE      2

%define RS_FREE             0
%define RS_COPYING          1
%define RS_READY            2
%define RS_CANCELLED        3

%define OFL_DIR_D2H         0
%define OFL_DIR_H2D         1

; ----------------------------------------------------------------------------
; OffloadEngine (192 bytes). The engine fills every field up to and
; including restores / rs_cap, then calls kv_offload_init.
; ----------------------------------------------------------------------------
struc OffloadEngine
    .tree:              resq 1      ; +0x00 RadixTree*
    .host_full:         resq 1      ; +0x08 HostTier* (NULL: full pages are not kept)
    .host_swa:          resq 1      ; +0x10 HostTier* (NULL: SWA pages are not kept)
    .full_pool:         resq 1      ; +0x18 KvPool* HBM full pages
    .swa_pool:          resq 1      ; +0x20 KvPool* HBM SWA pages
    .pend_full:         resd 1      ; +0x28 queued D2H full pages that free when they land
    .pend_swa:          resd 1      ; +0x2C queued D2H SWA pages that free when they land
    ._rsv1:             resq 1      ; +0x30
    .full_page_bytes:   resq 1      ; +0x38 host page bytes (all planes)
    .swa_page_bytes:    resq 1      ; +0x40
    .copy_ctx:          resq 1      ; +0x48
    .copy_submit:       resq 1      ; +0x50
    .copy_done:         resq 1      ; +0x58
    .ops:               resq 1      ; +0x60 OffloadOp[ops_cap]
    .recs:              resq 1      ; +0x68 RadixDemoteRec[rec_cap]
    .restores:          resq 1      ; +0x70 RestoreRec[rs_cap]
    .ops_cap:           resd 1      ; +0x78 power of two
    .rec_cap:           resd 1      ; +0x7C
    .rs_cap:            resd 1      ; +0x80
    .ops_head:          resd 1      ; +0x84 oldest op
    .ops_count:         resd 1      ; +0x88
    ._pad:              resd 1      ; +0x8C
    .inflight_bytes:    resq 1      ; +0x90
    .max_inflight:      resq 1      ; +0x98 demote budget in bytes (0 = no limit)
    .stat_demoted:      resq 1      ; +0xA0 pages queued to host
    .stat_demote_drop:  resq 1      ; +0xA8 pages released without a host copy
    .stat_restored:     resq 1      ; +0xB0 pages queued to HBM
    .stat_restores:     resq 1      ; +0xB8 restores begun
endstruc

; OffloadOp (32 bytes), ring entry in submit order
struc OffloadOp
    .ticket:            resq 1      ; +0x00
    .kind:              resd 1      ; +0x08 OFL_OP_*
    .pool:              resd 1      ; +0x0C 0 full, 1 SWA
    .hbm:               resd 1      ; +0x10 HBM page
    .host:              resd 1      ; +0x14 host page
    .rid:               resd 1      ; +0x18 restore id (restore ops)
    .bytes:             resd 1      ; +0x1C
endstruc

; RestoreRec (80 bytes)
struc RestoreRec
    .state:             resd 1      ; +0x00 RS_*
    .pending:           resd 1      ; +0x04 copies in flight
    .k:                 resd 1      ; +0x08 resume pages
    .host_pages:        resd 1      ; +0x0C
    .tokens:            resq 1      ; +0x10 const u32*
    .full_pages:        resq 1      ; +0x18 u32[k] (engine-owned until finish)
    .swa_pages:         resq 1      ; +0x20 u32[k] (engine-owned until finish)
    .host_pids:         resq 1      ; +0x28 req->host_pids
    .swa_src:           resq 1      ; +0x30 req->swa_src
    .swa_n:             resd 1      ; +0x38
    .win_first:         resd 1      ; +0x3C
    .last_node:         resd 1      ; +0x40 pinned HBM path, or RADIX_NULL
    .walk:              resd 1      ; +0x44 W
    .gen:               resd 1      ; +0x48 generation in the restore id
    ._pad:              resd 1      ; +0x4C
endstruc

; restore id = (gen << 16) | slot, gen 1..0x7FFF: a stale id never names a
; reused record
%define RID_SLOT_MASK       0xFFFF
%define RID_GEN_MAX         0x7FFF
%define HT_PAGE_BYTES       0x28        ; HostTier.page_bytes (kv_host_tier.asm)

; Mirrors of the kv_host_tier.asm plan structs (offsets only)
%define PREQ_TOKENS         0x18
%define PREQ_HOST_PIDS      0x28
%define PREQ_SWA_SRC        0x48
%define PREQ_SWA_HBM        0x50
%define PLAN_WALK           0x00
%define PLAN_REUSE          0x04
%define PLAN_HOST_PAGES     0x08
%define PLAN_K              0x0C
%define PLAN_LAST_NODE      0x14
%define PLAN_WIN_FIRST      0x20
%define PLAN_SWA_N          0x24

; op template on the caller's stack
%define T_KIND              0x00
%define T_POOL              0x04
%define T_HBM               0x08
%define T_HOST              0x0C
%define T_RID               0x10

section .text

global kv_offload_init
global kv_offload_demote
global kv_offload_poll
global kv_offload_restore_begin
global kv_offload_restore_state
global kv_offload_restore_finish
global kv_offload_restore_cancel

; ----------------------------------------------------------------------------
; i32 kv_offload_init(OffloadEngine *eng [rdi]) -> 0, or -1 on a bad field
; ----------------------------------------------------------------------------
kv_offload_init:
    mov     eax, [rdi + OffloadEngine.ops_cap]
    test    eax, eax
    jz      .bad
    lea     ecx, [eax - 1]
    test    eax, ecx
    jnz     .bad                            ; not a power of two
    cmp     qword [rdi + OffloadEngine.tree], 0
    je      .bad
    cmp     qword [rdi + OffloadEngine.full_pool], 0
    je      .bad
    cmp     qword [rdi + OffloadEngine.copy_submit], 0
    je      .bad
    cmp     qword [rdi + OffloadEngine.copy_done], 0
    je      .bad
    cmp     qword [rdi + OffloadEngine.ops], 0
    je      .bad
    cmp     qword [rdi + OffloadEngine.recs], 0
    je      .bad
    cmp     dword [rdi + OffloadEngine.rec_cap], 0
    je      .bad
    cmp     dword [rdi + OffloadEngine.rs_cap], RID_SLOT_MASK + 1
    ja      .bad
    ; the pools are the tree's pools
    mov     rax, [rdi + OffloadEngine.tree]
    mov     rcx, [rax + RadixTree.full_pool]
    cmp     rcx, [rdi + OffloadEngine.full_pool]
    jne     .bad
    mov     rcx, [rax + RadixTree.swa_pool]
    cmp     rcx, [rdi + OffloadEngine.swa_pool]
    jne     .bad
    ; page geometry: nonzero, and the host tiers use the same page size
    cmp     qword [rdi + OffloadEngine.full_page_bytes], 0
    je      .bad
    mov     rax, [rdi + OffloadEngine.host_full]
    test    rax, rax
    jz      .hf_geo
    mov     rcx, [rax + HT_PAGE_BYTES]
    cmp     rcx, [rdi + OffloadEngine.full_page_bytes]
    jne     .bad
.hf_geo:
    mov     rax, [rdi + OffloadEngine.host_swa]
    test    rax, rax
    jz      .hs_geo
    cmp     qword [rdi + OffloadEngine.swa_page_bytes], 0
    je      .bad
    mov     rcx, [rax + HT_PAGE_BYTES]
    cmp     rcx, [rdi + OffloadEngine.swa_page_bytes]
    jne     .bad
.hs_geo:
    ; one record (a copy per kept tier) must fit the ring and a nonzero byte
    ; budget, or demote back-pressure would stall for ever
    xor     ecx, ecx
    xor     edx, edx
    cmp     qword [rdi + OffloadEngine.host_full], 0
    je      .rec_f
    inc     ecx
    add     rdx, [rdi + OffloadEngine.full_page_bytes]
.rec_f:
    cmp     qword [rdi + OffloadEngine.host_swa], 0
    je      .rec_s
    inc     ecx
    add     rdx, [rdi + OffloadEngine.swa_page_bytes]
.rec_s:
    cmp     ecx, [rdi + OffloadEngine.ops_cap]
    ja      .bad
    mov     rax, [rdi + OffloadEngine.max_inflight]
    test    rax, rax
    jz      .rec_ok
    cmp     rax, rdx
    jb      .bad
.rec_ok:
    ; OffloadOp.bytes is u32
    mov     rax, [rdi + OffloadEngine.full_page_bytes]
    shr     rax, 32
    jnz     .bad
    mov     rax, [rdi + OffloadEngine.swa_page_bytes]
    shr     rax, 32
    jnz     .bad
    xor     eax, eax
    mov     [rdi + OffloadEngine.ops_head], eax
    mov     [rdi + OffloadEngine.ops_count], eax
    mov     [rdi + OffloadEngine.pend_full], eax
    mov     [rdi + OffloadEngine.pend_swa], eax
    mov     [rdi + OffloadEngine.inflight_bytes], rax
    mov     [rdi + OffloadEngine.stat_demoted], rax
    mov     [rdi + OffloadEngine.stat_demote_drop], rax
    mov     [rdi + OffloadEngine.stat_restored], rax
    mov     [rdi + OffloadEngine.stat_restores], rax
    ; all restore records free
    mov     rdx, [rdi + OffloadEngine.restores]
    mov     ecx, [rdi + OffloadEngine.rs_cap]
    test    ecx, ecx
    jz      .ok
    test    rdx, rdx
    jz      .bad
.rs_clr:
    mov     dword [rdx + RestoreRec.state], RS_FREE
    mov     dword [rdx + RestoreRec.pending], 0
    mov     dword [rdx + RestoreRec.gen], 0
    add     rdx, RestoreRec_size
    dec     ecx
    jnz     .rs_clr
.ok:
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; i32 ofl_submit(eng [rdi], tmpl [rsi], dir [edx], host_addr [rcx], bytes [r8])
; Submits one page copy (pool and HBM page from the template) and appends
; its op. 0 ok, -1 refused (ring full or the backend said no). Called with
; RSP 16-byte aligned.
; ----------------------------------------------------------------------------
ofl_submit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, r8
    mov     eax, [r12 + OffloadEngine.ops_count]
    cmp     eax, [r12 + OffloadEngine.ops_cap]
    jae     .fail
    mov     r8, rcx                         ; host_addr
    mov     esi, edx                        ; dir
    mov     edx, [r13 + T_POOL]             ; pool
    mov     ecx, [r13 + T_HBM]              ; hbm_pid
    mov     rdi, [r12 + OffloadEngine.copy_ctx]
    call    [r12 + OffloadEngine.copy_submit]
    test    rax, rax
    jz      .fail
    mov     ecx, [r12 + OffloadEngine.ops_head]
    add     ecx, [r12 + OffloadEngine.ops_count]
    mov     edx, [r12 + OffloadEngine.ops_cap]
    dec     edx
    and     ecx, edx
    shl     rcx, 5
    add     rcx, [r12 + OffloadEngine.ops]
    mov     [rcx + OffloadOp.ticket], rax
    mov     eax, [r13 + T_KIND]
    mov     [rcx + OffloadOp.kind], eax
    mov     eax, [r13 + T_POOL]
    mov     [rcx + OffloadOp.pool], eax
    mov     eax, [r13 + T_HBM]
    mov     [rcx + OffloadOp.hbm], eax
    mov     eax, [r13 + T_HOST]
    mov     [rcx + OffloadOp.host], eax
    mov     eax, [r13 + T_RID]
    mov     [rcx + OffloadOp.rid], eax
    mov     [rcx + OffloadOp.bytes], r14d
    inc     dword [r12 + OffloadEngine.ops_count]
    add     [r12 + OffloadEngine.inflight_bytes], r14
    xor     eax, eax
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 ofl_demote_one(eng [rdi], RadixDemoteRec *rec [rsi], u32 which [edx])
; which 0 = the record's full page, 1 = its SWA page. The record's reference
; to the HBM page is either queued with a D2H copy or released here.
; Returns 1 if queued and the page frees when the copy lands, else 0.
; ----------------------------------------------------------------------------
ofl_demote_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x28                       ; template at [rsp]; aligned
    mov     r12, rdi
    mov     rbp, rsi
    mov     r15d, edx
    test    edx, edx
    jnz     .swa
    mov     r13, [r12 + OffloadEngine.host_full]
    mov     r14, [r12 + OffloadEngine.full_pool]
    mov     ebx, [rbp + RadixDemoteRec.pid_full]
    mov     rax, [r12 + OffloadEngine.full_page_bytes]
    jmp     .have
.swa:
    mov     r13, [r12 + OffloadEngine.host_swa]
    mov     r14, [r12 + OffloadEngine.swa_pool]
    mov     ebx, [rbp + RadixDemoteRec.pid_swa]
    mov     rax, [r12 + OffloadEngine.swa_page_bytes]
.have:
    mov     [rsp + 0x18], rax               ; bytes
    test    r13, r13
    jz      .release                        ; tier not kept
    ; budget and ring space
    mov     rax, [r12 + OffloadEngine.max_inflight]
    test    rax, rax
    jz      .budget_ok
    mov     rdx, [r12 + OffloadEngine.inflight_bytes]
    add     rdx, [rsp + 0x18]
    cmp     rdx, rax
    ja      .drop
.budget_ok:
    mov     eax, [r12 + OffloadEngine.ops_count]
    cmp     eax, [r12 + OffloadEngine.ops_cap]
    jae     .drop
    mov     rdi, r13
    mov     rsi, [rbp + RadixDemoteRec.block_hash]
    lea     rdx, [rbp + RadixDemoteRec.tok]
    call    host_tier_put_begin
    cmp     eax, -2
    je      .release                        ; already on the host
    test    eax, eax
    js      .drop                           ; host tier full
    mov     dword [rsp + T_KIND], OFL_OP_DEMOTE
    mov     [rsp + T_POOL], r15d
    mov     [rsp + T_HBM], ebx
    mov     [rsp + T_HOST], eax
    ; T_RID of a demote op: 1 if the HBM page frees when the copy lands
    mov     rdx, [r14 + KvPool.ref_cnt]
    xor     ecx, ecx
    cmp     word [rdx + rbx*2], 1
    sete    cl
    mov     [rsp + T_RID], ecx
    mov     rdi, r13
    mov     esi, eax
    call    host_tier_page_ptr
    mov     rcx, rax                        ; host page
    mov     rdi, r12
    mov     rsi, rsp
    mov     edx, OFL_DIR_D2H
    mov     r8, [rsp + 0x18]
    call    ofl_submit
    test    eax, eax
    jz      .queued
    mov     rdi, r13
    mov     esi, [rsp + T_HOST]
    call    host_tier_put_abort
    jmp     .drop
.queued:
    inc     qword [r12 + OffloadEngine.stat_demoted]
    mov     eax, [rsp + T_RID]
    test    eax, eax
    jz      .out
    lea     rcx, [r12 + OffloadEngine.pend_full]
    lea     rdx, [r12 + OffloadEngine.pend_swa]
    test    r15d, r15d
    cmovnz  rcx, rdx
    inc     dword [rcx]
    jmp     .out
.drop:
    inc     qword [r12 + OffloadEngine.stat_demote_drop]
.release:
    mov     rdi, r14
    mov     esi, ebx
    call    kv_pool_release
    xor     eax, eax
.out:
    add     rsp, 0x28
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 kv_offload_demote(eng [rdi], u32 need_full [esi], u32 need_swa [edx])
; Evicts radix leaves until the HBM pools will have need_* free pages once
; queued copies land, and queues each evicted page to its host tier. Runs
; radix_evict_lru_ex in rounds of rec_cap records (it stops when the list is
; full). Queued D2H pages that free on landing, from this call or earlier
; ones (eng->pend_*), count toward the need.
; Back-pressure: a round evicts only as many records as the op ring and the
; in-flight byte budget can take copies for, so a page is never dropped for
; lack of copy capacity (a dropped shallow page would make the deeper host
; pages of its branch unreachable). With no capacity left it returns early;
; the caller polls and calls again.
; Returns the number of evicted radix nodes.
; ----------------------------------------------------------------------------
kv_offload_demote:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x18
    ; [rsp+0x00] n records  [rsp+0x04] evicted total  [rsp+0x08] need_full
    ; [rsp+0x0C] need_swa   [rsp+0x10] record cap of this round
    ; r14d / r15d outstanding frees at round start
    mov     r12, rdi
    mov     [rsp + 0x08], esi
    mov     [rsp + 0x0C], edx
    mov     dword [rsp + 0x04], 0
.round:
    ; record cap: copies per record (one per kept tier) must fit the ring
    ; and the byte budget
    xor     ecx, ecx                        ; ops per record
    xor     r8d, r8d                        ; bytes per record
    cmp     qword [r12 + OffloadEngine.host_full], 0
    je      .cap_f
    inc     ecx
    add     r8, [r12 + OffloadEngine.full_page_bytes]
.cap_f:
    cmp     qword [r12 + OffloadEngine.host_swa], 0
    je      .cap_s
    inc     ecx
    add     r8, [r12 + OffloadEngine.swa_page_bytes]
.cap_s:
    mov     r9d, [r12 + OffloadEngine.rec_cap]
    test    ecx, ecx
    jz      .cap_done                       ; no tier kept: nothing to copy
    mov     eax, [r12 + OffloadEngine.ops_cap]
    sub     eax, [r12 + OffloadEngine.ops_count]
    xor     edx, edx
    div     ecx
    cmp     eax, r9d
    cmovb   r9d, eax
    mov     rax, [r12 + OffloadEngine.max_inflight]
    test    rax, rax
    jz      .cap_done
    sub     rax, [r12 + OffloadEngine.inflight_bytes]
    jae     .cap_room
    xor     eax, eax
.cap_room:
    xor     edx, edx
    div     r8                              ; r8 > 0: init checks page bytes
    cmp     rax, r9
    cmovb   r9, rax
.cap_done:
    mov     [rsp + 0x10], r9d
    test    r9d, r9d
    jz      .finish
    mov     r14d, [r12 + OffloadEngine.pend_full]
    mov     r15d, [r12 + OffloadEngine.pend_swa]
    mov     dword [rsp + 0x00], 0
    mov     esi, [rsp + 0x08]
    sub     esi, r14d
    jae     .nf_ok
    xor     esi, esi
.nf_ok:
    mov     edx, [rsp + 0x0C]
    sub     edx, r15d
    jae     .ns_ok
    xor     edx, edx
.ns_ok:
    mov     rdi, [r12 + OffloadEngine.tree]
    mov     rcx, [r12 + OffloadEngine.recs]
    mov     r8d, [rsp + 0x10]
    lea     r9, [rsp + 0x00]
    call    radix_evict_lru_ex
    add     [rsp + 0x04], eax
    mov     r13, [r12 + OffloadEngine.recs]
    xor     ebx, ebx
.loop:
    cmp     ebx, [rsp + 0x00]
    jae     .round_done
    imul    rbp, rbx, RadixDemoteRec_size
    add     rbp, r13
    cmp     dword [rbp + RadixDemoteRec.pid_full], RADIX_NULL
    je      .swa_rec                        ; SWA-only record (tombstone)
    mov     rdi, r12
    mov     rsi, rbp
    xor     edx, edx
    call    ofl_demote_one
.swa_rec:
    cmp     dword [rbp + RadixDemoteRec.pid_swa], RADIX_NULL
    je      .next
    mov     rdi, r12
    mov     rsi, rbp
    mov     edx, 1
    call    ofl_demote_one
.next:
    inc     ebx
    jmp     .loop
.round_done:
    mov     eax, [rsp + 0x00]
    cmp     eax, [rsp + 0x10]
    jae     .round                          ; list was full: more may be needed
.finish:
    mov     eax, [rsp + 0x04]
    add     rsp, 0x18
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void ofl_restore_release(eng [rdi], u32 slot [esi])
; Drops every reference a restore holds: its HBM pages (radix_insert took its
; own), the host pins, and the HBM path pin. The record becomes free.
; ----------------------------------------------------------------------------
ofl_restore_release:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     esi, esi                        ; u32 slot: upper half unspecified
    imul    r13, rsi, RestoreRec_size
    add     r13, [r12 + OffloadEngine.restores]
    ; HBM full pages [W, W + host_pages)
    xor     ebx, ebx
.full_lp:
    cmp     ebx, [r13 + RestoreRec.host_pages]
    jae     .swa
    mov     eax, [r13 + RestoreRec.walk]
    add     eax, ebx
    mov     rcx, [r13 + RestoreRec.full_pages]
    mov     esi, [rcx + rax*4]
    cmp     esi, RADIX_NULL
    je      .full_nx
    mov     dword [rcx + rax*4], RADIX_NULL
    mov     rdi, [r12 + OffloadEngine.full_pool]
    call    kv_pool_release
.full_nx:
    inc     ebx
    jmp     .full_lp
.swa:
    ; window: host SWA pins; every HBM SWA reference the restore holds
    ; (pages copied from the host, and the plan's references to live pages)
    xor     ebx, ebx
.swa_lp:
    cmp     ebx, [r13 + RestoreRec.swa_n]
    jae     .host
    mov     rcx, [r13 + RestoreRec.swa_src]
    mov     esi, [rcx + rbx*4]
    test    esi, esi
    js      .swa_ref
    mov     rdi, [r12 + OffloadEngine.host_swa]
    lea     rsi, [rcx + rbx*4]
    mov     edx, 1
    call    host_tier_unpin
.swa_ref:
    mov     eax, [r13 + RestoreRec.win_first]
    add     eax, ebx
    mov     rcx, [r13 + RestoreRec.swa_pages]
    mov     esi, [rcx + rax*4]
    cmp     esi, RADIX_NULL
    je      .swa_nx
    mov     dword [rcx + rax*4], RADIX_NULL
    mov     rdi, [r12 + OffloadEngine.swa_pool]
    call    kv_pool_release
.swa_nx:
    inc     ebx
    jmp     .swa_lp
.host:
    mov     edx, [r13 + RestoreRec.host_pages]
    test    edx, edx
    jz      .path
    mov     rdi, [r12 + OffloadEngine.host_full]
    mov     rsi, [r13 + RestoreRec.host_pids]
    call    host_tier_unpin
.path:
    mov     esi, [r13 + RestoreRec.last_node]
    cmp     esi, RADIX_NULL
    je      .free
    mov     rdi, [r12 + OffloadEngine.tree]
    call    radix_unpin_path
.free:
    mov     dword [r13 + RestoreRec.state], RS_FREE
    mov     dword [r13 + RestoreRec.pending], 0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 kv_offload_poll(eng [rdi]) -> ops retired
; ----------------------------------------------------------------------------
kv_offload_poll:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    xor     ebp, ebp
    cmp     dword [r12 + OffloadEngine.ops_count], 0
    je      .done
    mov     rdi, [r12 + OffloadEngine.copy_ctx]
    call    [r12 + OffloadEngine.copy_done]
    mov     r13, rax                        ; highest completed ticket
.loop:
    cmp     dword [r12 + OffloadEngine.ops_count], 0
    je      .done
    mov     ebx, [r12 + OffloadEngine.ops_head]
    shl     rbx, 5
    add     rbx, [r12 + OffloadEngine.ops]
    cmp     [rbx + OffloadOp.ticket], r13
    ja      .done
    mov     eax, [rbx + OffloadOp.bytes]
    sub     [r12 + OffloadEngine.inflight_bytes], rax
    ; pop the op first: the handlers below may not touch the ring
    mov     eax, [r12 + OffloadEngine.ops_head]
    inc     eax
    mov     ecx, [r12 + OffloadEngine.ops_cap]
    dec     ecx
    and     eax, ecx
    mov     [r12 + OffloadEngine.ops_head], eax
    dec     dword [r12 + OffloadEngine.ops_count]
    inc     ebp
    cmp     dword [rbx + OffloadOp.kind], OFL_OP_DEMOTE
    jne     .restore_op
    ; demote landed: publish READY, release the HBM page
    mov     r14, [r12 + OffloadEngine.host_full]
    mov     r15, [r12 + OffloadEngine.full_pool]
    cmp     dword [rbx + OffloadOp.pool], 0
    je      .dm_have
    mov     r14, [r12 + OffloadEngine.host_swa]
    mov     r15, [r12 + OffloadEngine.swa_pool]
.dm_have:
    cmp     dword [rbx + OffloadOp.rid], 0
    je      .dm_nofree
    lea     rcx, [r12 + OffloadEngine.pend_full]
    lea     rdx, [r12 + OffloadEngine.pend_swa]
    cmp     dword [rbx + OffloadOp.pool], 0
    cmovne  rcx, rdx
    dec     dword [rcx]
.dm_nofree:
    mov     rdi, r14
    mov     esi, [rbx + OffloadOp.host]
    call    host_tier_put_end
    mov     rdi, r15
    mov     esi, [rbx + OffloadOp.hbm]
    call    kv_pool_release
    jmp     .loop
.restore_op:
    mov     esi, [rbx + OffloadOp.rid]
    imul    rax, rsi, RestoreRec_size
    add     rax, [r12 + OffloadEngine.restores]
    dec     dword [rax + RestoreRec.pending]
    jnz     .loop
    cmp     dword [rax + RestoreRec.state], RS_CANCELLED
    je      .rs_cancelled
    mov     dword [rax + RestoreRec.state], RS_READY
    jmp     .loop
.rs_cancelled:
    mov     rdi, r12
    call    ofl_restore_release             ; esi = rid
    jmp     .loop
.done:
    mov     eax, ebp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 kv_offload_restore_begin(eng [rdi], const OffloadPlanReq *req [rsi],
;                              const OffloadPlan *plan [rdx],
;                              u32 *full_pages [rcx], u32 *swa_pages [r8])
; Ownership contract:
;   -1  nothing was consumed (no record, ring space or HBM pages, a missing
;       host tier, or the backend refused the first copy). The caller still
;       owns every plan reference: kv_offload_plan_release, demote, re-plan.
;   -3  the restore needs more copies than the op ring holds: release the
;       plan and plan fewer tokens.
;   id >= 0  the engine owns every plan reference. State COPYING or READY,
;       or CANCELLED if the backend refused a later copy (it is freed when
;       the queued copies land). req->tokens, req->host_pids, req->swa_src,
;       full_pages and swa_pages (u32[k]) must stay valid until
;       kv_offload_restore_state(id) returns 0 (free).
; ----------------------------------------------------------------------------
kv_offload_restore_begin:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x38
    ; [rsp+0x00] template  [rsp+0x18] req  [rsp+0x20] rr  [rsp+0x28] rid
    ; [rsp+0x2C] swa copies  [rsp+0x30] i
    mov     r12, rdi
    mov     [rsp + 0x18], rsi
    mov     r13, rdx                        ; plan
    mov     r14, rcx                        ; full_pages
    mov     r15, r8                         ; swa_pages
    ; free record
    xor     ebx, ebx
    mov     rbp, [r12 + OffloadEngine.restores]
.find_rs:
    cmp     ebx, [r12 + OffloadEngine.rs_cap]
    jae     .fail
    cmp     dword [rbp + RestoreRec.state], RS_FREE
    je      .got_rs
    add     rbp, RestoreRec_size
    inc     ebx
    jmp     .find_rs
.got_rs:
    mov     [rsp + 0x28], ebx               ; slot
    mov     [rsp + 0x20], rbp
    ; count SWA copies
    mov     rsi, [rsp + 0x18]
    mov     rsi, [rsi + PREQ_SWA_SRC]
    xor     ecx, ecx
    xor     edx, edx
.cnt_swa:
    cmp     ecx, [r13 + PLAN_SWA_N]
    jae     .cnt_done
    cmp     dword [rsi + rcx*4], 0
    jl      .cnt_nx
    inc     edx
.cnt_nx:
    inc     ecx
    jmp     .cnt_swa
.cnt_done:
    mov     [rsp + 0x2C], edx
    ; can it ever fit in the ring?
    mov     ecx, edx
    add     ecx, [r13 + PLAN_HOST_PAGES]
    cmp     ecx, [r12 + OffloadEngine.ops_cap]
    ja      .too_large
    ; ring space for all copies
    mov     eax, [r12 + OffloadEngine.ops_cap]
    sub     eax, [r12 + OffloadEngine.ops_count]
    cmp     eax, ecx
    jb      .fail
    ; the host tiers the copies read from
    cmp     dword [r13 + PLAN_HOST_PAGES], 0
    je      .hf_ok
    cmp     qword [r12 + OffloadEngine.host_full], 0
    je      .fail
.hf_ok:
    test    edx, edx
    jz      .hs_ok
    cmp     qword [r12 + OffloadEngine.host_swa], 0
    je      .fail
.hs_ok:
    ; HBM pages
    mov     ecx, [r13 + PLAN_HOST_PAGES]
    test    ecx, ecx
    jz      .full_ok
    mov     rdi, [r12 + OffloadEngine.full_pool]
    call    kv_pool_free_count
    cmp     eax, [r13 + PLAN_HOST_PAGES]
    jb      .fail
.full_ok:
    mov     ecx, [rsp + 0x2C]
    test    ecx, ecx
    jz      .swa_ok
    mov     rdi, [r12 + OffloadEngine.swa_pool]
    test    rdi, rdi
    jz      .fail
    call    kv_pool_free_count
    cmp     eax, [rsp + 0x2C]
    jb      .fail
.swa_ok:
    ; output arrays start empty
    mov     ecx, [r13 + PLAN_K]
    xor     eax, eax
.clr:
    cmp     eax, ecx
    jae     .clr_done
    mov     dword [r14 + rax*4], RADIX_NULL
    mov     dword [r15 + rax*4], RADIX_NULL
    inc     eax
    jmp     .clr
.clr_done:
    ; the plan's references to live HBM SWA pages go into swa_pages
    mov     rsi, [rsp + 0x18]
    mov     rsi, [rsi + PREQ_SWA_HBM]
    xor     eax, eax
.hbm_ref:
    cmp     eax, [r13 + PLAN_SWA_N]
    jae     .hbm_ref_done
    mov     edx, [rsi + rax*4]
    cmp     edx, RADIX_NULL
    je      .hbm_ref_nx
    mov     ecx, [r13 + PLAN_WIN_FIRST]
    add     ecx, eax
    mov     [r15 + rcx*4], edx
.hbm_ref_nx:
    inc     eax
    jmp     .hbm_ref
.hbm_ref_done:
    ; fill the record
    mov     dword [rbp + RestoreRec.state], RS_COPYING
    mov     dword [rbp + RestoreRec.pending], 0
    mov     eax, [r13 + PLAN_K]
    mov     [rbp + RestoreRec.k], eax
    mov     eax, [r13 + PLAN_HOST_PAGES]
    mov     [rbp + RestoreRec.host_pages], eax
    mov     rsi, [rsp + 0x18]
    mov     rax, [rsi + PREQ_TOKENS]
    mov     [rbp + RestoreRec.tokens], rax
    mov     [rbp + RestoreRec.full_pages], r14
    mov     [rbp + RestoreRec.swa_pages], r15
    mov     rax, [rsi + PREQ_HOST_PIDS]
    mov     [rbp + RestoreRec.host_pids], rax
    mov     rax, [rsi + PREQ_SWA_SRC]
    mov     [rbp + RestoreRec.swa_src], rax
    mov     eax, [r13 + PLAN_SWA_N]
    mov     [rbp + RestoreRec.swa_n], eax
    mov     eax, [r13 + PLAN_WIN_FIRST]
    mov     [rbp + RestoreRec.win_first], eax
    mov     eax, [r13 + PLAN_WALK]
    mov     [rbp + RestoreRec.walk], eax
    ; take over the plan's HBM path pin (RADIX_NULL if none)
    mov     eax, [r13 + PLAN_LAST_NODE]
    mov     [rbp + RestoreRec.last_node], eax
    mov     eax, [rsp + 0x28]
    mov     [rsp + T_RID], eax              ; ops carry the slot
    mov     dword [rsp + T_KIND], OFL_OP_RESTORE
    ; full pages: host_pids[i] -> new HBM page W + i
    mov     dword [rsp + 0x30], 0
.full_lp:
    mov     ebx, [rsp + 0x30]
    cmp     ebx, [r13 + PLAN_HOST_PAGES]
    jae     .swa_copies
    mov     rdi, [r12 + OffloadEngine.full_pool]
    call    kv_pool_alloc
    mov     ecx, [r13 + PLAN_WALK]
    add     ecx, ebx
    mov     [r14 + rcx*4], eax
    mov     dword [rsp + T_POOL], 0
    mov     [rsp + T_HBM], eax
    mov     rsi, [rbp + RestoreRec.host_pids]
    mov     esi, [rsi + rbx*4]
    mov     [rsp + T_HOST], esi
    mov     rdi, [r12 + OffloadEngine.host_full]
    call    host_tier_page_ptr
    mov     rcx, rax                        ; host page
    mov     r8, [r12 + OffloadEngine.full_page_bytes]
    mov     rdi, r12
    lea     rsi, [rsp]
    mov     edx, OFL_DIR_H2D
    call    ofl_submit
    test    eax, eax
    jnz     .submit_failed
    inc     dword [rbp + RestoreRec.pending]
    inc     qword [r12 + OffloadEngine.stat_restored]
    inc     dword [rsp + 0x30]
    jmp     .full_lp
.swa_copies:
    mov     dword [rsp + 0x30], 0
.swa_lp:
    mov     ebx, [rsp + 0x30]
    cmp     ebx, [r13 + PLAN_SWA_N]
    jae     .begun
    mov     rax, [rbp + RestoreRec.swa_src]
    mov     esi, [rax + rbx*4]
    test    esi, esi
    js      .swa_nx
    mov     [rsp + T_HOST], esi
    mov     rdi, [r12 + OffloadEngine.swa_pool]
    call    kv_pool_alloc
    mov     ecx, [r13 + PLAN_WIN_FIRST]
    add     ecx, ebx
    mov     [r15 + rcx*4], eax
    mov     dword [rsp + T_POOL], 1
    mov     [rsp + T_HBM], eax
    mov     rdi, [r12 + OffloadEngine.host_swa]
    mov     esi, [rsp + T_HOST]
    call    host_tier_page_ptr
    mov     rcx, rax                        ; host page
    mov     r8, [r12 + OffloadEngine.swa_page_bytes]
    mov     rdi, r12
    lea     rsi, [rsp]
    mov     edx, OFL_DIR_H2D
    call    ofl_submit
    test    eax, eax
    jnz     .submit_failed
    inc     dword [rbp + RestoreRec.pending]
    inc     qword [r12 + OffloadEngine.stat_restored]
.swa_nx:
    inc     dword [rsp + 0x30]
    jmp     .swa_lp
.begun:
    inc     qword [r12 + OffloadEngine.stat_restores]
    cmp     dword [rbp + RestoreRec.pending], 0
    jne     .ret_id
    mov     dword [rbp + RestoreRec.state], RS_READY
.ret_id:
    ; admitted: new generation, so ids handed out for earlier uses of this
    ; slot go stale (a refused begin hands out no id and burns none). An id
    ; can alias only after 32,767 admissions to the same slot while the
    ; caller still holds it.
    mov     eax, [rbp + RestoreRec.gen]
    cmp     eax, RID_GEN_MAX
    jb      .gen_ok
    xor     eax, eax
.gen_ok:
    inc     eax
    mov     [rbp + RestoreRec.gen], eax
    shl     eax, 16
    or      eax, [rsp + 0x28]
    jmp     .out
.submit_failed:
    cmp     dword [rbp + RestoreRec.pending], 0
    je      .undo
    ; copies are queued: the engine keeps every reference and frees the
    ; restore when they land. The caller gets the id in state CANCELLED.
    mov     dword [rbp + RestoreRec.state], RS_CANCELLED
    inc     qword [r12 + OffloadEngine.stat_restores]
    jmp     .ret_id
.undo:
    ; nothing queued: give back the HBM pages begin allocated, leave every
    ; plan reference with the caller, free the record
    xor     ebx, ebx
.undo_full:
    cmp     ebx, [r13 + PLAN_HOST_PAGES]
    jae     .undo_swa
    mov     eax, [r13 + PLAN_WALK]
    add     eax, ebx
    mov     esi, [r14 + rax*4]
    mov     dword [r14 + rax*4], RADIX_NULL
    cmp     esi, RADIX_NULL
    je      .undo_full_nx
    mov     rdi, [r12 + OffloadEngine.full_pool]
    call    kv_pool_release
.undo_full_nx:
    inc     ebx
    jmp     .undo_full
.undo_swa:
    xor     ebx, ebx
.undo_swa_lp:
    cmp     ebx, [r13 + PLAN_SWA_N]
    jae     .undo_done
    mov     eax, [r13 + PLAN_WIN_FIRST]
    add     eax, ebx
    mov     esi, [r15 + rax*4]
    mov     dword [r15 + rax*4], RADIX_NULL
    mov     rcx, [rbp + RestoreRec.swa_src]
    cmp     dword [rcx + rbx*4], 0
    jl      .undo_swa_nx                    ; plan's own reference (or none)
    cmp     esi, RADIX_NULL
    je      .undo_swa_nx
    mov     rdi, [r12 + OffloadEngine.swa_pool]
    call    kv_pool_release
.undo_swa_nx:
    inc     ebx
    jmp     .undo_swa_lp
.undo_done:
    mov     dword [rbp + RestoreRec.state], RS_FREE
    mov     dword [rbp + RestoreRec.pending], 0
.fail:
    mov     eax, -1
    jmp     .out
.too_large:
    mov     eax, -3
.out:
    add     rsp, 0x38
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 kv_offload_restore_state(eng [rdi], u32 rid [esi])
; ----------------------------------------------------------------------------
kv_offload_restore_state:
    call    ofl_rid_rec
    test    rax, rax
    jz      .free
    mov     eax, [rax + RestoreRec.state]
    ret
.free:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; RestoreRec *ofl_rid_rec(eng [rdi], u32 id [esi]) -> record, or NULL if the
; id is out of range or stale. Leaves the slot in esi (zero-extended rsi).
; Private leaf: no stack use, no calls, so callers may call it with the
; stack 8 mod 16 (state and cancel do). Keep it a leaf.
; ----------------------------------------------------------------------------
ofl_rid_rec:
    mov     edx, esi                        ; u32 id: upper half unspecified
    shr     edx, 16                         ; generation
    and     esi, RID_SLOT_MASK
    xor     eax, eax
    cmp     esi, [rdi + OffloadEngine.rs_cap]
    jae     .ret
    imul    rcx, rsi, RestoreRec_size
    add     rcx, [rdi + OffloadEngine.restores]
    cmp     edx, [rcx + RestoreRec.gen]
    jne     .ret
    test    edx, edx
    jz      .ret
    mov     rax, rcx
.ret:
    ret

; ----------------------------------------------------------------------------
; i32 kv_offload_restore_finish(eng [rdi], u32 rid [esi])
; READY restores only: radix_insert of tokens [0, 16k) with the restored
; pages, then every restore reference is dropped. Returns the leaf node,
; -1 if nothing was inserted (k = 0 or insert failed), -2 if not READY.
; ----------------------------------------------------------------------------
kv_offload_restore_finish:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    call    ofl_rid_rec
    mov     ebx, esi                        ; slot
    mov     r13, rax
    mov     eax, -2
    test    r13, r13
    jz      .out
    cmp     dword [r13 + RestoreRec.state], RS_READY
    jne     .out
    mov     eax, -1
    mov     edx, [r13 + RestoreRec.k]
    test    edx, edx
    jz      .release
    shl     edx, 4
    mov     rdi, [r12 + OffloadEngine.tree]
    mov     rsi, [r13 + RestoreRec.tokens]
    mov     rcx, [r13 + RestoreRec.full_pages]
    mov     r8, [r13 + RestoreRec.swa_pages]
    call    radix_insert
    test    eax, eax
    jns     .release
    mov     eax, -1
.release:
    mov     r13d, eax                       ; keep the result
    mov     rdi, r12
    mov     esi, ebx
    call    ofl_restore_release
    mov     eax, r13d
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void kv_offload_restore_cancel(eng [rdi], u32 rid [esi])
; ----------------------------------------------------------------------------
kv_offload_restore_cancel:
    call    ofl_rid_rec                     ; esi = slot
    test    rax, rax
    jz      .ret
    mov     ecx, [rax + RestoreRec.state]
    cmp     ecx, RS_COPYING
    je      .copying
    cmp     ecx, RS_READY
    jne     .ret
    jmp     ofl_restore_release             ; tail call (esi = slot)
.copying:
    mov     dword [rax + RestoreRec.state], RS_CANCELLED
.ret:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
