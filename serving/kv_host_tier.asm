; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kv_host_tier.asm
; Zero-Libc Host-Memory KV Offload Tier (L2 below the HBM radix prefix cache)
;
; Pure x86-64 NASM 2.16+ (System V ABI, zero libc dependencies).
;
; Model:
; - One host page holds the bytes of one 16-token radix page of one pool
;   (page_bytes is set by the engine). DeepSeek-V4.1 uses two tiers keyed by
;   the same hash: full pages (compressed KV + index) and SWA pages (window
;   KV of 43 layers). A resume point is exact iff its trailing 8 SWA pages
;   exist in HBM or in the SWA tier: the hybrid radix rule.
; - Page size is Plasm's 16 tokens (KV_PAGE_SIZE); the shifts assume it.
; - Pages are keyed by the radix chained block hash. The chained hash covers
;   the whole prefix, so a flat open-addressed map is enough: no host tree.
;   Each page also stores its 16 tokens; a lookup verifies them, so a hash
;   collision on the last page cannot return wrong KV.
; - Host pages come from an ordinary KvPool (paged_kv.asm) over a host arena
;   that the engine allocates (pinned, GPU-visible for SDMA).
; - Page states: WRITING (after put_begin: the map entry exists, so a second
;   put of the same hash is suppressed, but find / lookup_run / pin ignore
;   it) and READY (after put_end, once the D2H copy has been fenced). Only a
;   WRITING page can be aborted. Readers pin READY pages only.
; - Intrusive LRU over READY unpinned pages. A page with pin > 0 has a copy
;   in flight (the writer's D2H, or readers' H2D) and is never evicted.
; - The ht_* helpers are internal leaf-style routines: they use no
;   alignment-sensitive instructions, so they do not require a 16-byte
;   aligned RSP. Every call that leaves this file is made with RSP aligned.
;
; Lifecycle:
;   demote : radix_evict_lru_ex -> host_tier_put_begin -> (D2H copy)
;            -> host_tier_put_end ; then the engine releases the HBM page
;   restore: kv_offload_plan_restore -> (H2D copies of the plan's host full
;            and SWA pages into new HBM pages) -> radix_insert -> unpin
;
; Exports:
; - host_tier_init(ht, mem, cap_pow2, host_pool, arena, page_bytes) -> i32
; - host_tier_find(ht, hash) -> i32 pid or -1
; - host_tier_put_begin(ht, hash, tok16) -> i32 pid, -2 already present,
;   -1 full or bad argument (hash < 2, tok16 NULL)
; - host_tier_put_end(ht, pid)
; - host_tier_put_abort(ht, pid)
; - host_tier_lookup_run(ht, parent_hash, tokens, n_pages, out_pids) -> u32 run
; - host_tier_unpin(ht, pids, n)
; - host_tier_evict(ht, need_free_pages) -> u32 evicted
; - host_tier_page_ptr(ht, pid) -> void*
; - host_tier_pin(ht, pid)                       (pin a page found by find)
; - host_tier_drop(ht, pid) -> i32               (remove a READY unpinned page)
; - kv_offload_plan_restore(req, plan) -> u32 resume_pages (pins what it plans)
; - kv_offload_plan_release(req, plan)            (drops a plan's pins)
;
; Memory required at `mem`: cap * 16 + num_pages * 96 bytes, where
; num_pages = host_pool->num_pages and cap is a power of two > num_pages.
; ============================================================================

bits 64
default rel

%include "serving_consts.inc"

extern kv_pool_alloc
extern kv_pool_release
extern kv_pool_retain
extern radix_hash_block
extern radix_match_prefix
extern radix_match_walk
extern radix_pin_path
extern radix_unpin_path

%define HT_NULL             0xFFFFFFFF
%define HT_PAGE_VALID       1
%define HT_PAGE_IN_LRU      2
%define HT_PAGE_READY       4           ; D2H finished: readable by find / lookup_run / pin

; ----------------------------------------------------------------------------
; HostSlot (16 bytes): open-addressed map entry, hash 0 = empty
; ----------------------------------------------------------------------------
struc HostSlot
    .hash:              resq 1
    .pid:               resd 1
    ._pad:              resd 1
endstruc

; ----------------------------------------------------------------------------
; HostPageMeta (32 bytes): indexed by host page id
; ----------------------------------------------------------------------------
struc HostPageMeta
    .hash:              resq 1      ; +0x00 chained block hash (0 = page unused)
    .lru_prev:          resd 1      ; +0x08 towards MRU head
    .lru_next:          resd 1      ; +0x0C towards LRU tail
    .pin:               resd 1      ; +0x10 copies in flight
    .flags:             resd 1      ; +0x14 HT_PAGE_VALID | HT_PAGE_IN_LRU | HT_PAGE_READY
    ._pad:              resq 1      ; +0x18
endstruc

; ----------------------------------------------------------------------------
; HostTier (128 bytes)
; ----------------------------------------------------------------------------
struc HostTier
    .tbl:               resq 1      ; +0x00 HostSlot[cap]
    .meta:              resq 1      ; +0x08 HostPageMeta[num_pages]
    .toks:              resq 1      ; +0x10 u32[num_pages * 16]
    .pool:              resq 1      ; +0x18 KvPool* over host pages
    .arena:             resq 1      ; +0x20 host page arena base
    .page_bytes:        resq 1      ; +0x28 bytes per host page
    .cap:               resd 1      ; +0x30
    .mask:              resd 1      ; +0x34
    .entries:           resd 1      ; +0x38 live map entries
    .num_pages:         resd 1      ; +0x3C
    .lru_head:          resd 1      ; +0x40
    .lru_tail:          resd 1      ; +0x44
    .lru_count:         resd 1      ; +0x48
    ._pad:              resd 1      ; +0x4C
    .stat_puts:         resq 1      ; +0x50
    .stat_lookups:      resq 1      ; +0x58 pages queried by lookup_run
    .stat_hits:         resq 1      ; +0x60 pages returned by lookup_run
    .stat_evictions:    resq 1      ; +0x68
    .stat_dups:         resq 1      ; +0x70 put_begin on a present hash
    .stat_put_fail:     resq 1      ; +0x78 put_begin with no evictable page
endstruc

; ----------------------------------------------------------------------------
; OffloadPlanReq (88 bytes): input to kv_offload_plan_restore
; Built for the hybrid radix (KV_SWA_WINDOW_DEFAULT = 128 for DSv4.1): full
; pages hold compressed KV + index, SWA pages hold the window KV. Both host
; tiers are keyed by the same chained page hash.
; ----------------------------------------------------------------------------
struc OffloadPlanReq
    .tree:              resq 1      ; +0x00 RadixTree* (HBM prefix cache)
    .host_full:         resq 1      ; +0x08 HostTier* full pages, or NULL
    .host_swa:          resq 1      ; +0x10 HostTier* SWA pages, or NULL
    .tokens:            resq 1      ; +0x18 const u32* prompt tokens
    .nodes:             resq 1      ; +0x20 scratch u32[n_full]
    .host_pids:         resq 1      ; +0x28 out u32[n_full]: host full pids to load
    .hashes:            resq 1      ; +0x30 scratch u64[n_full]
    .n_tokens:          resd 1      ; +0x38
    .min_load_tokens:   resd 1      ; +0x3C recompute instead of loading a short host part
    .approx_rewind:     resd 1      ; +0x40 0 = exact only; else w pages (ATOM bounded replay)
    ._pad0:             resd 1      ; +0x44
    .swa_src:           resq 1      ; +0x48 out i32[KV_SWA_WINDOW_PAGES]: per window page,
                                    ;       host SWA pid (pinned), PLAN_SWA_HBM or PLAN_SWA_NONE
    .swa_hbm:           resq 1      ; +0x50 out u32[KV_SWA_WINDOW_PAGES]: for PLAN_SWA_HBM, the
                                    ;       HBM SWA page with a reference held by the plan
                                    ;       (radix_swa_trim cannot take it); else RADIX_NULL
endstruc

; ----------------------------------------------------------------------------
; OffloadPlan (40 bytes): output of kv_offload_plan_restore
; Resume at token 16k: reuse HBM pages [0, reuse_hbm_pages), load
; host_pids[0, host_pages) as pages [walk_pages, k), give the window pages
; [win_first, k) their SWA pages (req->swa_src), radix_insert the result, then
; prefill tokens [16k, n_tokens). At least one token is always replayed.
; approx = 1: windows are incomplete (not exact). The request's new pages
; must not enter the exact caches.
; ----------------------------------------------------------------------------
%define PLAN_SWA_HBM    -1          ; window page SWA is live in HBM
%define PLAN_SWA_NONE   -2          ; window page SWA missing (approx only)
struc OffloadPlan
    .walk_pages:        resd 1      ; +0x00 W: leading pages present in HBM (any SWA state)
    .reuse_hbm_pages:   resd 1      ; +0x04 min(W, k)
    .host_pages:        resd 1      ; +0x08 max(0, k - W) host full pages (pinned)
    .resume_pages:      resd 1      ; +0x0C k
    .approx:            resd 1      ; +0x10 1 = approximate resume
    .last_node:         resd 1      ; +0x14 HBM node of page min(W, k) - 1, or RADIX_NULL
    .replay_from_tok:   resd 1      ; +0x18 16k
    .n_tokens:          resd 1      ; +0x1C
    .win_first:         resd 1      ; +0x20 k - swa_n
    .swa_n:             resd 1      ; +0x24 min(k, KV_SWA_WINDOW_PAGES)
endstruc

; The window comes from the same define as the radix hit rule, so a plan's k
; is exactly what radix_match_prefix returns after the restore. DSv4.1 builds
; with KV_SWA_WINDOW_DEFAULT = 128 (8 pages).
%define PLAN_WIN_PAGES  KV_SWA_WINDOW_PAGES

; planner context (on the planner's stack), read by the two helpers
%define PC_NODES_BASE   0x00        ; RadixNode*
%define PC_NODES        0x08        ; u32* walked node ids
%define PC_HASHES       0x10        ; u64* page hashes
%define PC_HOST_SWA     0x18        ; HostTier* or NULL
%define PC_W            0x20        ; walked pages
%define PC_TOKENS       0x28        ; const u32* prompt tokens

section .text

global host_tier_init
global host_tier_find
global host_tier_put_begin
global host_tier_put_end
global host_tier_put_abort
global host_tier_lookup_run
global host_tier_unpin
global host_tier_evict
global host_tier_page_ptr
global host_tier_pin
global host_tier_drop
global kv_offload_plan_restore
global kv_offload_plan_release

; ============================================================================
; Internal helpers (rdi = HostTier* unless stated; clobber caller-saved only)
; ============================================================================

; ----------------------------------------------------------------------------
; i32 ht_slot_find(HostTier *ht [rdi], u64 hash [rsi]) -> eax slot or -1
; Clobbers: rax, rcx, r8, r9, r10
; ----------------------------------------------------------------------------
ht_slot_find:
    mov     r8,  [rdi + HostTier.tbl]
    mov     r9d, [rdi + HostTier.mask]
    mov     r10d, [rdi + HostTier.cap]
    mov     eax, esi
    and     eax, r9d
.loop:
    mov     rcx, rax
    shl     rcx, 4
    mov     rcx, [r8 + rcx + HostSlot.hash]
    test    rcx, rcx
    jz      .miss
    cmp     rcx, rsi
    je      .hit
    inc     eax
    and     eax, r9d
    dec     r10d
    jnz     .loop
.miss:
    mov     eax, -1
.hit:
    ret

; ----------------------------------------------------------------------------
; void ht_slot_insert(HostTier *ht [rdi], u64 hash [rsi], u32 pid [edx])
; Caller guarantees the hash is absent and the map has a free slot.
; Clobbers: rax, rcx, r8, r9
; ----------------------------------------------------------------------------
ht_slot_insert:
    mov     r8,  [rdi + HostTier.tbl]
    mov     r9d, [rdi + HostTier.mask]
    mov     eax, esi
    and     eax, r9d
.loop:
    mov     rcx, rax
    shl     rcx, 4
    cmp     qword [r8 + rcx + HostSlot.hash], 0
    je      .place
    inc     eax
    and     eax, r9d
    jmp     .loop
.place:
    mov     [r8 + rcx + HostSlot.hash], rsi
    mov     [r8 + rcx + HostSlot.pid], edx
    inc     dword [rdi + HostTier.entries]
    ret

; ----------------------------------------------------------------------------
; void ht_slot_delete(HostTier *ht [rdi], u64 hash [rsi])
; Knuth backward-shift deletion (no tombstones).
; Clobbers: rax, rcx, rdx, r8, r9, r10, r11
; ----------------------------------------------------------------------------
ht_slot_delete:
    call    ht_slot_find
    cmp     eax, -1
    je      .ret
    mov     r8,  [rdi + HostTier.tbl]
    mov     r9d, [rdi + HostTier.mask]
    mov     r10d, eax                       ; j = i
.scan:
    inc     r10d
    and     r10d, r9d
    cmp     r10d, eax
    je      .clear
    mov     r11, r10
    shl     r11, 4
    mov     rdx, [r8 + r11 + HostSlot.hash]
    test    rdx, rdx
    jz      .clear
    mov     ecx, edx                        ; k = home(j)
    and     ecx, r9d
    sub     ecx, eax                        ; dist_ik = (k - i) & mask
    and     ecx, r9d
    mov     edx, r10d                       ; dist_ij = (j - i) & mask
    sub     edx, eax
    and     edx, r9d
    test    ecx, ecx
    jz      .move
    cmp     ecx, edx
    jbe     .scan
.move:
    mov     rcx, rax
    shl     rcx, 4
    mov     rdx, [r8 + r11 + 0]
    mov     [r8 + rcx + 0], rdx
    mov     rdx, [r8 + r11 + 8]
    mov     [r8 + rcx + 8], rdx
    mov     eax, r10d                       ; i = j
    jmp     .scan
.clear:
    mov     rcx, rax
    shl     rcx, 4
    mov     qword [r8 + rcx + HostSlot.hash], 0
    mov     dword [r8 + rcx + HostSlot.pid], HT_NULL
    dec     dword [rdi + HostTier.entries]
.ret:
    ret

; ----------------------------------------------------------------------------
; rax = &meta[pid]   (pid in esi)
; ----------------------------------------------------------------------------
%macro META_PTR 1                           ; %1 = 32-bit pid register
    mov     eax, %1
    shl     rax, 5
    add     rax, [rdi + HostTier.meta]
%endmacro

; ----------------------------------------------------------------------------
; void ht_lru_unlink(HostTier *ht [rdi], u32 pid [esi])
; Clobbers: rax, rcx, rdx, r8
; ----------------------------------------------------------------------------
ht_lru_unlink:
    META_PTR esi
    test    dword [rax + HostPageMeta.flags], HT_PAGE_IN_LRU
    jz      .ret
    mov     r8, [rdi + HostTier.meta]
    mov     ecx, [rax + HostPageMeta.lru_prev]
    mov     edx, [rax + HostPageMeta.lru_next]
    cmp     ecx, HT_NULL
    je      .no_prev
    push    rax
    mov     eax, ecx
    shl     rax, 5
    mov     [r8 + rax + HostPageMeta.lru_next], edx
    pop     rax
    jmp     .fix_next
.no_prev:
    mov     [rdi + HostTier.lru_head], edx
.fix_next:
    cmp     edx, HT_NULL
    je      .no_next
    push    rax
    mov     eax, edx
    shl     rax, 5
    mov     [r8 + rax + HostPageMeta.lru_prev], ecx
    pop     rax
    jmp     .done
.no_next:
    mov     [rdi + HostTier.lru_tail], ecx
.done:
    mov     dword [rax + HostPageMeta.lru_prev], HT_NULL
    mov     dword [rax + HostPageMeta.lru_next], HT_NULL
    and     dword [rax + HostPageMeta.flags], ~HT_PAGE_IN_LRU
    dec     dword [rdi + HostTier.lru_count]
.ret:
    ret

; ----------------------------------------------------------------------------
; void ht_lru_push_head(HostTier *ht [rdi], u32 pid [esi])
; Clobbers: rax, rcx, rdx
; ----------------------------------------------------------------------------
ht_lru_push_head:
    META_PTR esi
    test    dword [rax + HostPageMeta.flags], HT_PAGE_IN_LRU
    jnz     .ret
    mov     ecx, [rdi + HostTier.lru_head]
    mov     dword [rax + HostPageMeta.lru_prev], HT_NULL
    mov     [rax + HostPageMeta.lru_next], ecx
    or      dword [rax + HostPageMeta.flags], HT_PAGE_IN_LRU
    cmp     ecx, HT_NULL
    je      .empty
    mov     edx, ecx
    shl     rdx, 5
    add     rdx, [rdi + HostTier.meta]
    mov     [rdx + HostPageMeta.lru_prev], esi
    jmp     .set_head
.empty:
    mov     [rdi + HostTier.lru_tail], esi
.set_head:
    mov     [rdi + HostTier.lru_head], esi
    inc     dword [rdi + HostTier.lru_count]
.ret:
    ret

; ----------------------------------------------------------------------------
; void ht_evict_page(HostTier *ht [rdi], u32 pid [esi])
; Removes the page from LRU and map, returns it to the host pool.
; Preserves rbx, rbp, r12-r15 (uses them per ABI via push).
; ----------------------------------------------------------------------------
ht_evict_page:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    call    ht_lru_unlink                   ; rdi/esi intact
    mov     rdi, r12
    META_PTR r13d
    mov     rbx, rax
    mov     rsi, [rbx + HostPageMeta.hash]
    call    ht_slot_delete
    mov     qword [rbx + HostPageMeta.hash], 0
    mov     dword [rbx + HostPageMeta.pin], 0
    mov     dword [rbx + HostPageMeta.flags], 0
    mov     rdi, [r12 + HostTier.pool]
    mov     esi, r13d
    call    kv_pool_release
    mov     rdi, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Public API
; ============================================================================

; ----------------------------------------------------------------------------
; i32 host_tier_init(HostTier *ht [rdi], void *mem [rsi], u32 cap [edx],
;                    KvPool *host_pool [rcx], void *arena [r8], u64 page_bytes [r9])
; host_pool must already be initialized (kv_pool_init) with its num_pages.
; Returns 0, or -1 if cap is not a power of two or cap <= num_pages.
; ----------------------------------------------------------------------------
host_tier_init:
    test    rcx, rcx
    jz      .bad
    test    edx, edx
    jz      .bad
    lea     eax, [rdx - 1]
    test    eax, edx
    jnz     .bad                            ; not a power of two
    mov     r10d, [rcx + KvPool.num_pages]
    cmp     edx, r10d
    jbe     .bad                            ; need at least one empty slot

    mov     [rdi + HostTier.pool], rcx
    mov     [rdi + HostTier.arena], r8
    mov     [rdi + HostTier.page_bytes], r9
    mov     [rdi + HostTier.cap], edx
    mov     [rdi + HostTier.mask], eax
    mov     [rdi + HostTier.num_pages], r10d
    mov     dword [rdi + HostTier.entries], 0
    mov     dword [rdi + HostTier.lru_head], HT_NULL
    mov     dword [rdi + HostTier.lru_tail], HT_NULL
    mov     dword [rdi + HostTier.lru_count], 0
    mov     dword [rdi + HostTier._pad], 0
    xor     eax, eax
    mov     [rdi + HostTier.stat_puts], rax
    mov     [rdi + HostTier.stat_lookups], rax
    mov     [rdi + HostTier.stat_hits], rax
    mov     [rdi + HostTier.stat_evictions], rax
    mov     [rdi + HostTier.stat_dups], rax
    mov     [rdi + HostTier.stat_put_fail], rax

    ; tbl = mem ; zero cap slots
    mov     [rdi + HostTier.tbl], rsi
    mov     ecx, edx
    xor     r11d, r11d
.zero_tbl:
    mov     qword [rsi + r11 + HostSlot.hash], 0
    mov     dword [rsi + r11 + HostSlot.pid], HT_NULL
    mov     dword [rsi + r11 + HostSlot._pad], 0
    add     r11, 16
    dec     ecx
    jnz     .zero_tbl

    ; meta = mem + cap*16 ; zero num_pages metas
    mov     eax, edx
    shl     rax, 4
    add     rax, rsi
    mov     [rdi + HostTier.meta], rax
    mov     ecx, r10d
    test    ecx, ecx
    jz      .toks
.zero_meta:
    mov     qword [rax + HostPageMeta.hash], 0
    mov     dword [rax + HostPageMeta.lru_prev], HT_NULL
    mov     dword [rax + HostPageMeta.lru_next], HT_NULL
    mov     dword [rax + HostPageMeta.pin], 0
    mov     dword [rax + HostPageMeta.flags], 0
    mov     qword [rax + HostPageMeta._pad], 0
    add     rax, 32
    dec     ecx
    jnz     .zero_meta
.toks:
    mov     [rdi + HostTier.toks], rax      ; toks follow meta
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; i32 host_tier_find(HostTier *ht [rdi], u64 hash [rsi]) -> pid or -1
; ----------------------------------------------------------------------------
host_tier_find:
    call    ht_slot_find
    cmp     eax, -1
    je      .ret
    mov     rcx, rax
    shl     rcx, 4
    add     rcx, [rdi + HostTier.tbl]
    mov     eax, [rcx + HostSlot.pid]
    mov     ecx, eax
    shl     rcx, 5
    add     rcx, [rdi + HostTier.meta]
    test    dword [rcx + HostPageMeta.flags], HT_PAGE_READY
    jnz     .ret
    mov     eax, -1                         ; WRITING: not visible yet
.ret:
    ret

; ----------------------------------------------------------------------------
; u32 host_tier_evict(HostTier *ht [rdi], u32 need_free [esi]) -> evicted
; Evicts LRU-tail unpinned pages until host_pool.free_top >= need_free.
; ----------------------------------------------------------------------------
host_tier_evict:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    xor     ebx, ebx
.loop:
    mov     rax, [r12 + HostTier.pool]
    cmp     [rax + KvPool.free_top], r13d
    jae     .done
    mov     esi, [r12 + HostTier.lru_tail]
    cmp     esi, HT_NULL
    je      .done
    mov     rdi, r12
    call    ht_evict_page
    inc     qword [r12 + HostTier.stat_evictions]
    inc     ebx
    jmp     .loop
.done:
    mov     eax, ebx
    mov     rdi, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 host_tier_put_begin(HostTier *ht [rdi], u64 hash [rsi], const u32 *tok16 [rdx])
; Reserves a host page for a D2H copy of the page with this hash.
; Returns pid (pinned, pin = 1, not in LRU), -2 if the hash is already present,
; or -1 if no host page could be freed.
; ----------------------------------------------------------------------------
host_tier_put_begin:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    cmp     rsi, 2
    jb      .bad                            ; 0 = empty slot, 1 = reserved
    test    rdx, rdx
    jz      .bad

    call    ht_slot_find
    cmp     eax, -1
    je      .absent
    inc     qword [r12 + HostTier.stat_dups]
    mov     eax, -2
    jmp     .out

.absent:
    mov     rax, [r12 + HostTier.pool]
    cmp     dword [rax + KvPool.free_top], 0
    jne     .alloc
    mov     rdi, r12
    mov     esi, 1
    call    host_tier_evict
    mov     rax, [r12 + HostTier.pool]
    cmp     dword [rax + KvPool.free_top], 0
    jne     .alloc
    inc     qword [r12 + HostTier.stat_put_fail]
    mov     eax, -1
    jmp     .out
.bad:
    inc     qword [r12 + HostTier.stat_put_fail]
    mov     eax, -1
    jmp     .out

.alloc:
    mov     rdi, rax
    call    kv_pool_alloc
    mov     ebx, eax                        ; pid
    mov     rdi, r12
    META_PTR ebx
    mov     [rax + HostPageMeta.hash], r13
    mov     dword [rax + HostPageMeta.lru_prev], HT_NULL
    mov     dword [rax + HostPageMeta.lru_next], HT_NULL
    mov     dword [rax + HostPageMeta.pin], 1
    mov     dword [rax + HostPageMeta.flags], HT_PAGE_VALID

    ; copy 16 tokens to toks[pid]
    mov     eax, ebx
    shl     rax, 6
    add     rax, [r12 + HostTier.toks]
    xor     ecx, ecx
.copy:
    mov     rdx, [r14 + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jb      .copy

    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    ht_slot_insert
    inc     qword [r12 + HostTier.stat_puts]
    mov     eax, ebx
.out:
    mov     rdi, r12
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void host_tier_put_end(HostTier *ht [rdi], u32 pid [esi])
; The writer's D2H copy has been fenced: the page becomes READY and drops the
; writer's pin. No effect on a page that is not WRITING.
; ----------------------------------------------------------------------------
host_tier_put_end:
    cmp     esi, [rdi + HostTier.num_pages]
    jae     .ret
    META_PTR esi
    mov     ecx, [rax + HostPageMeta.flags]
    and     ecx, HT_PAGE_VALID | HT_PAGE_READY
    cmp     ecx, HT_PAGE_VALID
    jne     .ret                            ; not WRITING
    or      dword [rax + HostPageMeta.flags], HT_PAGE_READY
    jmp     ht_reader_unpin.drop            ; drop the writer's pin
.ret:
    ret

; ----------------------------------------------------------------------------
; void ht_reader_unpin(HostTier *ht [rdi], u32 pid [esi])
; Drops one reader pin of a READY page; at zero the page joins the LRU head.
; ----------------------------------------------------------------------------
ht_reader_unpin:
    cmp     esi, [rdi + HostTier.num_pages]
    jae     .ret
    META_PTR esi
    test    dword [rax + HostPageMeta.flags], HT_PAGE_READY
    jz      .ret
.drop:
    mov     ecx, [rax + HostPageMeta.pin]
    test    ecx, ecx
    jz      .ret
    dec     ecx
    mov     [rax + HostPageMeta.pin], ecx
    jnz     .ret
    jmp     ht_lru_push_head                ; tail call
.ret:
    ret

; ----------------------------------------------------------------------------
; void host_tier_put_abort(HostTier *ht [rdi], u32 pid [esi])
; The D2H copy failed: drop a WRITING page from the tier. No effect on a
; READY page (readers may hold it).
; ----------------------------------------------------------------------------
host_tier_put_abort:
    cmp     esi, [rdi + HostTier.num_pages]
    jae     .ret
    META_PTR esi
    mov     ecx, [rax + HostPageMeta.flags]
    and     ecx, HT_PAGE_VALID | HT_PAGE_READY
    cmp     ecx, HT_PAGE_VALID
    jne     .ret
    jmp     ht_evict_page                   ; tail call
.ret:
    ret

; ----------------------------------------------------------------------------
; u32 host_tier_lookup_run(HostTier *ht [rdi], u64 parent_hash [rsi],
;                          const u32 *tokens [rdx], u32 n_pages [ecx],
;                          u32 *out_pids [r8])
; Walks pages 0..n_pages-1 of `tokens` (16 tokens each), chaining the radix
; block hash from parent_hash (RADIX_FNV_OFFSET for the root, else the last
; matched HBM node's block_hash). Stops at the first page that is absent or
; whose stored tokens differ. Each returned page is pinned and leaves the LRU
; until host_tier_unpin. Returns the run length.
; ----------------------------------------------------------------------------
host_tier_lookup_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi                        ; ht
    mov     r13, rsi                        ; chained parent hash
    mov     r14, rdx                        ; token cursor
    mov     [rsp + 0], ecx                  ; n_pages
    mov     r15, r8                         ; out_pids
    xor     ebx, ebx                        ; run = 0
    mov     eax, ecx
    add     [r12 + HostTier.stat_lookups], rax

.loop:
    cmp     ebx, [rsp + 0]
    jae     .done
    mov     rdi, r13
    mov     rsi, r14
    call    radix_hash_block                ; clobbers rax, rcx, rdx, r8
    mov     rbp, rax                        ; h
    mov     rdi, r12
    mov     rsi, rbp
    call    ht_slot_find
    cmp     eax, -1
    je      .done
    shl     rax, 4
    add     rax, [r12 + HostTier.tbl]
    mov     esi, [rax + HostSlot.pid]
    mov     [rsp + 4], esi                  ; pid
    mov     eax, esi
    shl     rax, 5
    add     rax, [r12 + HostTier.meta]
    test    dword [rax + HostPageMeta.flags], HT_PAGE_READY
    jz      .done                           ; WRITING: stop the run

    ; verify 16 tokens
    mov     eax, esi
    shl     rax, 6
    add     rax, [r12 + HostTier.toks]
    xor     ecx, ecx
.cmp:
    mov     rdx, [rax + rcx*8]
    cmp     rdx, [r14 + rcx*8]
    jne     .done
    inc     ecx
    cmp     ecx, 8
    jb      .cmp

    ; pin and leave LRU
    mov     rdi, r12
    mov     esi, [rsp + 4]
    call    ht_lru_unlink
    mov     esi, [rsp + 4]
    mov     rdi, r12
    META_PTR esi
    inc     dword [rax + HostPageMeta.pin]
    mov     [r15 + rbx*4], esi
    inc     ebx
    mov     r13, rbp                        ; parent = h
    add     r14, 64
    jmp     .loop

.done:
    mov     eax, ebx
    add     [r12 + HostTier.stat_hits], rax
    mov     rdi, r12
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void host_tier_unpin(HostTier *ht [rdi], const u32 *pids [rsi], u32 n [edx])
; The H2D copies finished. Unpins in reverse order so the first (shallowest)
; page ends at the MRU head: deeper pages are evicted before their ancestors.
; ----------------------------------------------------------------------------
host_tier_unpin:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
.loop:
    test    ebx, ebx
    jz      .done
    dec     ebx
    mov     esi, [r13 + rbx*4]
    mov     rdi, r12
    call    ht_reader_unpin
    jmp     .loop
.done:
    mov     rdi, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void *host_tier_page_ptr(HostTier *ht [rdi], u32 pid [esi])
; ----------------------------------------------------------------------------
host_tier_page_ptr:
    mov     eax, esi
    imul    rax, [rdi + HostTier.page_bytes]
    add     rax, [rdi + HostTier.arena]
    ret

; ----------------------------------------------------------------------------
; void host_tier_pin(HostTier *ht [rdi], u32 pid [esi])
; Pins a READY page (H2D in flight) and removes it from the LRU.
; Release with host_tier_unpin.
; ----------------------------------------------------------------------------
host_tier_pin:
    cmp     esi, [rdi + HostTier.num_pages]
    jae     .ret
    META_PTR esi
    test    dword [rax + HostPageMeta.flags], HT_PAGE_READY
    jz      .ret
    inc     dword [rax + HostPageMeta.pin]
    jmp     ht_lru_unlink                   ; tail call
.ret:
    ret

; ----------------------------------------------------------------------------
; i32 host_tier_drop(HostTier *ht [rdi], u32 pid [esi])
; Removes a READY page with no pins (invalidation). Returns 0, or -1 if the
; page is not READY or is pinned.
; ----------------------------------------------------------------------------
host_tier_drop:
    cmp     esi, [rdi + HostTier.num_pages]
    jae     .no
    META_PTR esi
    test    dword [rax + HostPageMeta.flags], HT_PAGE_READY
    jz      .no
    cmp     dword [rax + HostPageMeta.pin], 0
    jne     .no
    sub     rsp, 8                          ; align for the call
    call    ht_evict_page
    add     rsp, 8
    xor     eax, eax
    ret
.no:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; i32 ht_plan_swa_src(ctx [rdi], u32 page [esi])
; PLAN_SWA_HBM if the page is walked and its SWA is live in HBM, else the
; READY host SWA pid (not pinned), else PLAN_SWA_NONE.
; ----------------------------------------------------------------------------
ht_plan_swa_src:
    cmp     esi, [rdi + PC_W]
    jae     .host
    mov     rax, [rdi + PC_NODES]
    mov     eax, [rax + rsi*4]
    shl     rax, 6
    add     rax, [rdi + PC_NODES_BASE]
    cmp     dword [rax + RadixNode.pid_swa], RADIX_NULL
    je      .host
    mov     eax, PLAN_SWA_HBM
    ret
.host:
    mov     rcx, [rdi + PC_HOST_SWA]
    test    rcx, rcx
    jz      .none
    push    rbx
    push    r12
    push    r13
    mov     r12, rcx                        ; host_swa
    mov     eax, esi
    shl     rax, 6
    mov     rbx, [rdi + PC_TOKENS]
    add     rbx, rax                        ; this page's 16 tokens
    mov     rax, [rdi + PC_HASHES]
    mov     rsi, [rax + rsi*8]
    mov     rdi, r12
    call    host_tier_find
    cmp     eax, -1
    je      .pop_none
    ; the stored tokens must match, as in the full tier
    mov     ecx, eax
    shl     rcx, 6
    add     rcx, [r12 + HostTier.toks]
    xor     edx, edx
.tok:
    mov     r8, [rcx + rdx*8]
    cmp     r8, [rbx + rdx*8]
    jne     .pop_none
    inc     edx
    cmp     edx, 8
    jb      .tok
    pop     r13
    pop     r12
    pop     rbx
    ret
.pop_none:
    pop     r13
    pop     r12
    pop     rbx
.none:
    mov     eax, PLAN_SWA_NONE
    ret

; ----------------------------------------------------------------------------
; u32 ht_plan_exact_le(ctx [rdi], u32 L [esi])
; Deepest L' <= L whose window pages [L' - min(L', window), L') all have SWA.
; L' = 0 (cold start) is always exact. Each page is examined at most once.
; ----------------------------------------------------------------------------
ht_plan_exact_le:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     ebx, esi
.outer:
    test    ebx, ebx
    jz      .done
    mov     r13d, ebx
    sub     r13d, PLAN_WIN_PAGES
    jae     .lim_ok
    xor     r13d, r13d                      ; window = min(L, window)
.lim_ok:
    lea     ebp, [ebx - 1]
.inner:
    mov     rdi, r12
    mov     esi, ebp
    call    ht_plan_swa_src
    cmp     eax, PLAN_SWA_NONE
    je      .fail
    cmp     ebp, r13d
    je      .done
    dec     ebp
    jmp     .inner
.fail:
    mov     ebx, ebp                        ; windows ending above ebp need it
    jmp     .outer
.done:
    mov     eax, ebx
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 kv_offload_plan_restore(const OffloadPlanReq *req [rdi], OffloadPlan *plan [rsi])
;
; 1. n_full = (n_tokens - 1) / 16 pages may be resumed (one token is always
;    replayed so the step produces logits).
; 2. W = radix_match_walk over n_full pages (HBM, any SWA state).
; 3. r = host_tier_lookup_run(host_full) from page W; T = W + r.
; 4. Lx = deepest exact point <= T: its trailing min(L, window) pages have SWA in
;    HBM or in host_swa. 0 (cold) is always exact.
; 5. Approximate mode (w = approx_rewind > 0): if T > w and Lx < T - w,
;    best = T - w with approx = 1. An exact point within w pages wins.
; 6. min_load: if best > W and (best - W) * 16 < min_load_tokens, take
;    L' = deepest exact point <= W instead, but only when the extra replay
;    (best - L') * 16 <= min_load_tokens.
; 7. Host full pages past k are unpinned; host SWA pages of the window are
;    pinned; window pages whose SWA is in HBM get a plan-held SWA reference
;    (req->swa_hbm), so radix_swa_trim cannot take them; the HBM path
;    [0, min(W, k)) is pinned (radix_pin_path), so no eviction can
;    invalidate the plan. kv_offload_restore_begin takes over
;    these pins; kv_offload_plan_release drops them.
; Returns k (resume_pages).
; ----------------------------------------------------------------------------
kv_offload_plan_restore:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x58
    ; [rsp+0x00..0x2F] planner context   [rsp+0x30] n_full  [rsp+0x34] r
    ; [rsp+0x38] T  [rsp+0x3C] best  [rsp+0x40] approx  [rsp+0x44] W
    mov     r12, rdi                        ; req
    mov     r13, rsi                        ; plan
    mov     rdi, [r12 + OffloadPlanReq.tree]
    mov     rax, [rdi + RadixTree.nodes]
    mov     [rsp + PC_NODES_BASE], rax
    mov     rax, [r12 + OffloadPlanReq.nodes]
    mov     [rsp + PC_NODES], rax
    mov     rax, [r12 + OffloadPlanReq.hashes]
    mov     [rsp + PC_HASHES], rax
    mov     rax, [r12 + OffloadPlanReq.host_swa]
    mov     [rsp + PC_HOST_SWA], rax
    mov     rax, [r12 + OffloadPlanReq.tokens]
    mov     [rsp + PC_TOKENS], rax
    mov     dword [rsp + 0x34], 0
    mov     dword [rsp + 0x40], 0

    ; ---- 1. n_full ----
    mov     edx, [r12 + OffloadPlanReq.n_tokens]
    sub     edx, 1
    jae     .nf_ok
    xor     edx, edx
.nf_ok:
    shr     edx, 4
    mov     [rsp + 0x30], edx

    ; ---- 2. HBM walk ----
    mov     rsi, [r12 + OffloadPlanReq.tokens]
    mov     rcx, [r12 + OffloadPlanReq.nodes]
    call    radix_match_walk                ; rdi = tree
    mov     [rsp + PC_W], eax
    mov     [rsp + 0x44], eax
    ; hashes[p] = nodes[p].block_hash for p < W
    xor     ebx, ebx
    mov     r14, [r12 + OffloadPlanReq.nodes]
    mov     r15, [r12 + OffloadPlanReq.hashes]
.hw_loop:
    cmp     ebx, eax
    jae     .hw_done
    mov     ecx, [r14 + rbx*4]
    shl     rcx, 6
    add     rcx, [rsp + PC_NODES_BASE]
    mov     rdx, [rcx + RadixNode.block_hash]
    mov     [r15 + rbx*8], rdx
    inc     ebx
    jmp     .hw_loop
.hw_done:

    ; ---- 3. host full run from page W ----
    mov     rdi, [r12 + OffloadPlanReq.host_full]
    test    rdi, rdi
    jz      .run_done
    mov     ecx, [rsp + 0x30]
    sub     ecx, eax                        ; n_full - W
    jz      .run_done
    mov     rsi, RADIX_FNV_OFFSET
    test    eax, eax
    jz      .parent_ok
    mov     rsi, [r15 + rax*8 - 8]
.parent_ok:
    mov     rdx, rax
    shl     rdx, 6
    add     rdx, [r12 + OffloadPlanReq.tokens]
    mov     r8, [r12 + OffloadPlanReq.host_pids]
    call    host_tier_lookup_run
    mov     [rsp + 0x34], eax
    ; chain hashes for [W, W + r)
    mov     ebx, [rsp + 0x44]
    mov     ebp, ebx
    add     ebp, eax                        ; T
.hh_loop:
    cmp     ebx, ebp
    jae     .run_done
    mov     rdi, RADIX_FNV_OFFSET
    test    ebx, ebx
    jz      .hh_parent
    mov     rdi, [r15 + rbx*8 - 8]
.hh_parent:
    mov     rsi, rbx
    shl     rsi, 6
    add     rsi, [r12 + OffloadPlanReq.tokens]
    call    radix_hash_block
    mov     [r15 + rbx*8], rax
    inc     ebx
    jmp     .hh_loop
.run_done:
    mov     eax, [rsp + 0x44]
    add     eax, [rsp + 0x34]
    mov     [rsp + 0x38], eax               ; T

    ; ---- 4. deepest exact point <= T ----
    mov     rdi, rsp
    mov     esi, eax
    call    ht_plan_exact_le
    mov     [rsp + 0x3C], eax               ; best = Lx

    ; ---- 5. approximate mode ----
    mov     ecx, [r12 + OffloadPlanReq.approx_rewind]
    test    ecx, ecx
    jz      .minload
    mov     edx, [rsp + 0x38]
    sub     edx, ecx                        ; T - w
    jbe     .minload
    cmp     eax, edx
    jae     .minload                        ; exact point close to the end
    mov     [rsp + 0x3C], edx
    mov     dword [rsp + 0x40], 1

    ; ---- 6. short host part: recompute instead, with a bounded rewind ----
.minload:
    mov     eax, [rsp + 0x3C]
    mov     ecx, [rsp + 0x44]
    cmp     eax, ecx
    jbe     .chosen
    sub     eax, ecx
    shl     eax, 4                          ; host tokens
    cmp     eax, [r12 + OffloadPlanReq.min_load_tokens]
    jae     .chosen
    mov     rdi, rsp
    mov     esi, ecx
    call    ht_plan_exact_le                ; L' <= W
    mov     ecx, [rsp + 0x3C]
    sub     ecx, eax
    shl     ecx, 4                          ; replay tokens added
    cmp     ecx, [r12 + OffloadPlanReq.min_load_tokens]
    ja      .chosen
    mov     [rsp + 0x3C], eax
    mov     dword [rsp + 0x40], 0

    ; ---- 7. unpin host full pages past k; pin the window's host SWA ----
.chosen:
    mov     ebx, [rsp + 0x3C]               ; k
    mov     eax, [rsp + 0x44]               ; W
    xor     ecx, ecx
    cmp     ebx, eax
    jbe     .keep_ok
    mov     ecx, ebx
    sub     ecx, eax                        ; host pages kept
.keep_ok:
    mov     [r13 + OffloadPlan.host_pages], ecx
    mov     edx, [rsp + 0x34]
    sub     edx, ecx
    jz      .unpinned
    mov     rdi, [r12 + OffloadPlanReq.host_full]
    mov     rsi, [r12 + OffloadPlanReq.host_pids]
    lea     rsi, [rsi + rcx*4]
    call    host_tier_unpin
.unpinned:
    mov     ecx, ebx
    cmp     ecx, PLAN_WIN_PAGES
    jbe     .swn_ok
    mov     ecx, PLAN_WIN_PAGES
.swn_ok:
    mov     [r13 + OffloadPlan.swa_n], ecx
    mov     eax, ebx
    sub     eax, ecx
    mov     [r13 + OffloadPlan.win_first], eax
    xor     ebp, ebp
.win_loop:
    cmp     ebp, [r13 + OffloadPlan.swa_n]
    jae     .win_pad
    mov     rdi, rsp
    mov     esi, [r13 + OffloadPlan.win_first]
    add     esi, ebp
    call    ht_plan_swa_src
    mov     rcx, [r12 + OffloadPlanReq.swa_src]
    mov     [rcx + rbp*4], eax
    mov     rcx, [r12 + OffloadPlanReq.swa_hbm]
    mov     dword [rcx + rbp*4], RADIX_NULL
    cmp     eax, PLAN_SWA_HBM
    je      .win_hbm
    test    eax, eax
    js      .win_next
    mov     rdi, [r12 + OffloadPlanReq.host_swa]
    mov     esi, eax
    call    host_tier_pin
    jmp     .win_next
.win_hbm:
    ; hold our own reference to the node's live SWA page
    mov     eax, [r13 + OffloadPlan.win_first]
    add     eax, ebp
    mov     rdx, [r12 + OffloadPlanReq.nodes]
    mov     eax, [rdx + rax*4]
    shl     rax, 6
    mov     rdi, [r12 + OffloadPlanReq.tree]
    add     rax, [rdi + RadixTree.nodes]
    mov     esi, [rax + RadixNode.pid_swa]
    mov     [rcx + rbp*4], esi
    mov     rdi, [rdi + RadixTree.swa_pool]
    call    kv_pool_retain
.win_next:
    inc     ebp
    jmp     .win_loop
.win_pad:
    cmp     ebp, PLAN_WIN_PAGES
    jae     .fill
    mov     rcx, [r12 + OffloadPlanReq.swa_src]
    mov     dword [rcx + rbp*4], PLAN_SWA_NONE
    mov     rcx, [r12 + OffloadPlanReq.swa_hbm]
    mov     dword [rcx + rbp*4], RADIX_NULL
    inc     ebp
    jmp     .win_pad

.fill:
    mov     eax, [rsp + 0x44]
    mov     [r13 + OffloadPlan.walk_pages], eax
    cmp     eax, ebx
    jbe     .reuse_ok
    mov     eax, ebx
.reuse_ok:
    mov     [r13 + OffloadPlan.reuse_hbm_pages], eax
    mov     edx, RADIX_NULL
    test    eax, eax
    jz      .ln_ok
    mov     rcx, [r12 + OffloadPlanReq.nodes]
    mov     edx, [rcx + rax*4 - 4]
.ln_ok:
    mov     [r13 + OffloadPlan.last_node], edx
    cmp     edx, RADIX_NULL
    je      .no_path_pin
    mov     rdi, [r12 + OffloadPlanReq.tree]
    mov     esi, edx
    call    radix_pin_path
.no_path_pin:
    mov     [r13 + OffloadPlan.resume_pages], ebx
    mov     eax, [rsp + 0x40]
    mov     [r13 + OffloadPlan.approx], eax
    mov     eax, ebx
    shl     eax, 4
    mov     [r13 + OffloadPlan.replay_from_tok], eax
    mov     eax, [r12 + OffloadPlanReq.n_tokens]
    mov     [r13 + OffloadPlan.n_tokens], eax
    mov     eax, ebx
    add     rsp, 0x58
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void kv_offload_plan_release(const OffloadPlanReq *req [rdi], const OffloadPlan *plan [rsi])
; Drops every pin a plan holds (host full pages, window host SWA pages, HBM
; SWA references, HBM path) when the plan is not handed to
; kv_offload_restore_begin, or when begin returned -1.
; ----------------------------------------------------------------------------
kv_offload_plan_release:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     edx, [r13 + OffloadPlan.host_pages]
    test    edx, edx
    jz      .swa
    mov     rdi, [r12 + OffloadPlanReq.host_full]
    mov     rsi, [r12 + OffloadPlanReq.host_pids]
    call    host_tier_unpin
.swa:
    xor     ebx, ebx
.swa_lp:
    cmp     ebx, [r13 + OffloadPlan.swa_n]
    jae     .path
    mov     rsi, [r12 + OffloadPlanReq.swa_src]
    lea     rsi, [rsi + rbx*4]
    cmp     dword [rsi], 0
    jl      .swa_nx
    mov     rdi, [r12 + OffloadPlanReq.host_swa]
    mov     edx, 1
    call    host_tier_unpin
.swa_nx:
    mov     rsi, [r12 + OffloadPlanReq.swa_hbm]
    mov     esi, [rsi + rbx*4]
    cmp     esi, RADIX_NULL
    je      .swa_nx2
    mov     rdi, [r12 + OffloadPlanReq.tree]
    mov     rdi, [rdi + RadixTree.swa_pool]
    call    kv_pool_release
.swa_nx2:
    inc     ebx
    jmp     .swa_lp
.path:
    mov     esi, [r13 + OffloadPlan.last_node]
    cmp     esi, RADIX_NULL
    je      .out
    mov     rdi, [r12 + OffloadPlanReq.tree]
    call    radix_unpin_path
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
