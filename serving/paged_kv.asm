; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/paged_kv.asm
; Zero-Libc Hybrid Paged KV Allocator (FullKvPool + SwaKvPool, page_size = 16)
;
; Pure x86-64 NASM 2.16+ (System V ABI, zero libc dependencies).
; Exports:
; - kv_pool_init(KvPool *pool, u32 num_pages, void *mem_arena)
; - kv_pool_alloc(KvPool *pool) -> i32 page_id (-1 if empty, ref_cnt = 1)
; - kv_pool_retain(KvPool *pool, u32 page_id)
; - kv_pool_release(KvPool *pool, u32 page_id) -> i32 freed (1 if freed, 0 else)
; - kv_pool_free_count(const KvPool *pool) -> u32
; - kv_hybrid_evict_swa_window(KvPool *swa_pool, u32 *swa_block_table, u32 seq_len) -> u32 evicted
; - kv_hybrid_evict_swa_window_ex(KvPool *swa_pool, u32 *swa_block_table, u32 seq_len, u32 swa_window) -> u32 evicted
; ============================================================================

bits 64
default rel

%include "serving_consts.inc"

section .text

global kv_pool_init
global kv_pool_alloc
global kv_pool_retain
global kv_pool_release
global kv_pool_free_count
global kv_hybrid_evict_swa_window
global kv_hybrid_evict_swa_window_ex

; ----------------------------------------------------------------------------
; void kv_pool_init(KvPool *pool, u32 num_pages, void *mem_arena)
; rdi = pool
; esi = num_pages
; rdx = mem_arena (size >= num_pages * 6 bytes)
; ----------------------------------------------------------------------------
kv_pool_init:
    mov     [rdi + KvPool.free_stack], rdx
    mov     eax, esi                        ; zero-extended num_pages
    lea     rcx, [rdx + rax*4]              ; ref_cnt starts right after u32[num_pages]
    mov     [rdi + KvPool.ref_cnt], rcx
    mov     [rdi + KvPool.num_pages], esi
    mov     [rdi + KvPool.free_top], esi
    mov     dword [rdi + KvPool.alloc_count], 0
    mov     dword [rdi + KvPool._pad], 0

    test    esi, esi
    jz      .done

    ; Populate free_stack[i] = num_pages - 1 - i (so alloc pops 0, 1, 2, ...)
    ; and zero ref_cnt[i] = 0 for i = 0 .. num_pages - 1
    xor     r8d, r8d                        ; i = 0
    mov     r9d, esi
    dec     r9d                             ; val = num_pages - 1
.init_loop:
    mov     [rdx + r8*4], r9d
    mov     word [rcx + r8*2], 0
    inc     r8
    dec     r9d
    cmp     r8d, esi
    jb      .init_loop

.done:
    ret

; ----------------------------------------------------------------------------
; i32 kv_pool_alloc(KvPool *pool)
; rdi = pool
; returns eax = page_id (>= 0), or -1 if pool is empty
; ----------------------------------------------------------------------------
kv_pool_alloc:
    mov     eax, [rdi + KvPool.free_top]
    test    eax, eax
    jz      .empty

    dec     eax
    mov     [rdi + KvPool.free_top], eax
    mov     rcx, [rdi + KvPool.free_stack]
    mov     edx, [rcx + rax*4]              ; edx = page_id
    mov     r8,  [rdi + KvPool.ref_cnt]
    mov     word [r8 + rdx*2], 1            ; ref_cnt[page_id] = 1
    inc     dword [rdi + KvPool.alloc_count]
    mov     eax, edx
    ret

.empty:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; void kv_pool_retain(KvPool *pool, u32 page_id)
; rdi = pool
; esi = page_id
; ----------------------------------------------------------------------------
kv_pool_retain:
    cmp     esi, [rdi + KvPool.num_pages]
    jae     .ret                            ; unsigned bounds check (rejects RADIX_NULL / OOB)
    mov     rax, [rdi + KvPool.ref_cnt]
    movzx   ecx, word [rax + rsi*2]
    test    ecx, ecx
    jz      .ret                            ; do not retain unallocated page
    inc     ecx
    mov     [rax + rsi*2], cx
.ret:
    ret

; ----------------------------------------------------------------------------
; i32 kv_pool_release(KvPool *pool, u32 page_id)
; rdi = pool
; esi = page_id
; returns eax = 1 if ref_cnt reached 0 and page was pushed back to free_stack, else 0
; ----------------------------------------------------------------------------
kv_pool_release:
    cmp     esi, [rdi + KvPool.num_pages]
    jae     .not_freed
    mov     rax, [rdi + KvPool.ref_cnt]
    movzx   ecx, word [rax + rsi*2]
    test    ecx, ecx
    jz      .not_freed                      ; guard against double-free
    dec     ecx
    mov     [rax + rsi*2], cx
    test    ecx, ecx
    jnz     .not_freed

    ; ref_cnt reached 0 -> push page_id onto free_stack
    mov     edx, [rdi + KvPool.free_top]
    mov     r8,  [rdi + KvPool.free_stack]
    mov     [r8 + rdx*4], esi
    inc     edx
    mov     [rdi + KvPool.free_top], edx
    dec     dword [rdi + KvPool.alloc_count]
    mov     eax, 1
    ret

.not_freed:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; u32 kv_pool_free_count(const KvPool *pool)
; rdi = pool
; returns eax = free_top
; ----------------------------------------------------------------------------
kv_pool_free_count:
    mov     eax, [rdi + KvPool.free_top]
    ret

; ----------------------------------------------------------------------------
; u32 kv_hybrid_evict_swa_window(KvPool *swa_pool, u32 *swa_block_table, u32 seq_len)
; rdi = swa_pool
; rsi = swa_block_table (u32 array indexed by logical page = pos >> KV_PAGE_SHIFT)
; edx = seq_len
; Releases any SWA page with logical_page < (seq_len - KV_SWA_WINDOW_DEFAULT) / KV_PAGE_SIZE,
; setting swa_block_table[p] = RADIX_NULL without touching FullKvPool.
; Returns eax = number of SWA pages released from the block table.
; ----------------------------------------------------------------------------
kv_hybrid_evict_swa_window:
    mov     ecx, KV_SWA_WINDOW_DEFAULT
    ; fall through to kv_hybrid_evict_swa_window_ex

; ----------------------------------------------------------------------------
; u32 kv_hybrid_evict_swa_window_ex(KvPool *swa_pool, u32 *swa_block_table, u32 seq_len, u32 swa_window)
; rdi = swa_pool
; rsi = swa_block_table
; edx = seq_len
; ecx = swa_window (sliding window length in tokens)
; ----------------------------------------------------------------------------
kv_hybrid_evict_swa_window_ex:
    cmp     edx, ecx
    jbe     .none                           ; seq_len <= swa_window -> nothing outside window

    sub     edx, ecx
    shr     edx, KV_PAGE_SHIFT              ; cutoff_page = (seq_len - swa_window) / KV_PAGE_SIZE
    test    edx, edx
    jz      .none

    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                        ; swa_pool
    mov     r13, rsi                        ; swa_block_table
    mov     r14d, edx                       ; cutoff_page
    xor     ebx, ebx                        ; p = 0
    xor     r15d, r15d                      ; evicted = 0

.evict_loop:
    mov     esi, [r13 + rbx*4]              ; pid = swa_block_table[p]
    cmp     esi, RADIX_NULL
    je      .next_page

    mov     dword [r13 + rbx*4], RADIX_NULL
    mov     rdi, r12
    call    kv_pool_release
    inc     r15d

.next_page:
    inc     ebx
    cmp     ebx, r14d
    jb      .evict_loop

    mov     eax, r15d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.none:
    xor     eax, eax
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
