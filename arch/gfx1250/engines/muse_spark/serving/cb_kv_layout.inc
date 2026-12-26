; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/cb_kv_layout.inc
; Split FULL/SWA KV Pool Layout Offset Tables (62 x u64) & Runtime Bounds Guard
; Shared by muse_batch_816b.asm and CPU-only unit test harness (zero KFD refs).
; ============================================================================
%ifndef CB_KV_LAYOUT_INC
%define CB_KV_LAYOUT_INC

%ifndef RADIX_NODE_IN_SWA_LRU
    %error "02_kv_vram_layout_split requires 01_radix_swa_tombstone (RADIX_NODE_IN_SWA_LRU missing)"
%endif
%if MS_FULL_ATTN_MASK != 0x2222222222222222
    %error "KV_SWA_SPLIT assumes MS_FULL_ATTN_MASK == 0x2222222222222222 ((il & 3) == 1)"
%endif

section .rodata
m_cb_kv_oob_err:    db '[KV_BOUNDS_ERR] block_table page_id out of bounds (rejecting forward step)',10
m_cb_kv_oob_err_end:

; 62-entry u64 KV layer/plane offset tables:
;   [0 .. 16 * FULL_LAYER_B)                 : 16 contiguous FULL layers (idx_full = il >> 2)
;   [16 * FULL_LAYER_B .. + 46 * SWA_LAYER_B): 46 contiguous SWA layers  (idx_swa  = il - ((il + 2) >> 2))
%macro CB_EMIT_KV_OFF_TABLE 4
    %assign _il 0
    %rep MS_N_LAYER
        %if (_il & 3) == 1
            dq ((_il >> 2) * (%1) + (%3))
        %else
            dq (CB_KV_N_FULL_LAYERS * (%1) + (_il - ((_il + 2) >> 2)) * (%2) + (%4))
        %endif
        %assign _il _il + 1
    %endrep
%endmacro

align 64
cb_kv_fp8_k_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_FP8_FULL_LAYER_B, CB_KV_FP8_SWA_LAYER_B, 0, 0
cb_kv_fp8_v_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_FP8_FULL_LAYER_B, CB_KV_FP8_SWA_LAYER_B, CB_KV_FP8_FULL_PLANE_B, CB_KV_FP8_SWA_PLANE_B
cb_kv_fp8_sc_k_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_FP8_SC_FULL_LAYER_B, CB_KV_FP8_SC_SWA_LAYER_B, 0, 0
cb_kv_fp8_sc_v_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_FP8_SC_FULL_LAYER_B, CB_KV_FP8_SC_SWA_LAYER_B, CB_KV_FP8_SC_FULL_PLANE_B, CB_KV_FP8_SC_SWA_PLANE_B
cb_kv_bf16_k_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_BF16_FULL_LAYER_B, CB_KV_BF16_SWA_LAYER_B, 0, 0
cb_kv_bf16_v_off:
    CB_EMIT_KV_OFF_TABLE CB_KV_BF16_FULL_LAYER_B, CB_KV_BF16_SWA_LAYER_B, CB_KV_BF16_FULL_PLANE_B, CB_KV_BF16_SWA_PLANE_B

section .text
global cb_kv_fp8_k_off
global cb_kv_fp8_v_off
global cb_kv_fp8_sc_k_off
global cb_kv_fp8_sc_v_off
global cb_kv_bf16_k_off
global cb_kv_bf16_v_off
global muse_cb_validate_bt_bounds

; ============================================================================
; i32 muse_cb_validate_bt_bounds(rdi = const CbFwdArgs *args) -> eax = 0 or -22
; Runtime host bounds guard: verifies every non-RADIX_NULL page_id in active
; KV write targets (tok_meta[0..M-1]) and active attention read windows
; (attn_tiles[0..n_tiles-1]) satisfies:
;   bt_full page_id < CB_KV_FULL_PAGES
;   bt_swa  page_id < CB_KV_SWA_PAGES
; Pure CPU, O(M + active_reqs * window), zero GPU/KFD calls.
; ============================================================================
muse_cb_validate_bt_bounds:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, (CB_MAX_REQS * 4 + 8)      ; [rsp]: u32 max_end_page[CB_MAX_REQS], 16B aligned

    test    rdi, rdi
    jz      .oob_silent
    mov     r12, rdi
    mov     r13, [r12 + CbFwdArgs.bt_full]
    test    r13, r13
    jz      .oob_silent
    mov     r14, [r12 + CbFwdArgs.bt_swa]
    test    r14, r14
    jz      .oob_silent
    mov     rsi, [r12 + CbFwdArgs.tok_meta]
    test    rsi, rsi
    jz      .oob_silent
    cmp     qword [r12 + CbFwdArgs.attn_tiles], 0
    je      .oob_silent

    mov     ebx, [r12 + CbFwdArgs.M]
    test    ebx, ebx
    jle     .oob_silent
    cmp     ebx, CB_MAX_M
    ja      .oob_silent

    mov     eax, [r12 + CbFwdArgs.n_tiles]
    test    eax, eax
    jle     .oob_silent
    cmp     eax, CB_MAX_ATTN_TILES
    ja      .oob_silent

    mov     ebp, [r12 + CbFwdArgs.max_reqs]
    test    ebp, ebp
    jle     .oob_silent
    cmp     ebp, CB_MAX_REQS
    ja      .oob_silent

    mov     r15d, [r12 + CbFwdArgs.max_pages_req]
    test    r15d, r15d
    jle     .oob_silent
    cmp     r15d, CB_MAX_PAGES_REQ
    ja      .oob_silent

    ; 1. Check all M KV-write pages from tok_meta[0..M-1]
    xor     ecx, ecx
.chk_tok_lp:
    cmp     ecx, ebx
    jae     .chk_tiles_init
    mov     rax, [rsi + rcx*8]
    mov     edx, eax                        ; seq_pos
    shr     edx, KV_PAGE_SHIFT              ; page = seq_pos >> 4
    shr     rax, 32                         ; req_slot
    cmp     eax, ebp
    jae     .oob
    cmp     edx, r15d
    jae     .oob
    imul    rax, r15                        ; req_slot * max_pages_req
    add     rax, rdx                        ; + page
    mov     r8d, [r13 + rax*4]
    cmp     r8d, RADIX_NULL
    je      .chk_tok_swa
    cmp     r8d, CB_KV_FULL_PAGES
    jae     .oob
.chk_tok_swa:
    mov     r8d, [r14 + rax*4]
    cmp     r8d, RADIX_NULL
    je      .chk_tok_next
    cmp     r8d, CB_KV_SWA_PAGES
    jae     .oob
.chk_tok_next:
    inc     ecx
    jmp     .chk_tok_lp

    ; 2. Deduplicate active slots & max end_page from attn_tiles[0..n_tiles-1]
.chk_tiles_init:
    mov     rdi, rsp
    mov     eax, RADIX_NULL
    mov     ecx, ebp
    rep     stosd

    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ebx, [r12 + CbFwdArgs.n_tiles]
    xor     ecx, ecx
.chk_tile_lp:
    cmp     ecx, ebx
    jae     .chk_slots_start
    mov     r8, rcx
    shl     r8, 4
    add     r8, rsi                         ; &attn_tiles[t]
    mov     eax, [r8 + AttnTileDesc.req_slot]
    cmp     eax, ebp
    jae     .oob
    mov     r9d, [r8 + AttnTileDesc.tile_m]
    test    r9d, r9d
    jz      .oob
    mov     edx, [r8 + AttnTileDesc.seq_pos]
    add     edx, r9d
    dec     edx
    shr     edx, KV_PAGE_SHIFT              ; end_page = (seq_pos + tile_m - 1) >> 4
    cmp     edx, r15d
    jae     .oob
    mov     r10d, [rsp + rax*4]
    cmp     r10d, RADIX_NULL
    je      .set_max_end
    cmp     edx, r10d
    jbe     .chk_tile_next
.set_max_end:
    mov     [rsp + rax*4], edx
.chk_tile_next:
    inc     ecx
    jmp     .chk_tile_lp

    ; 3. Verify active SWA read window [max(0, end_p - 256) .. end_p] and FULL page 0 + tail window
.chk_slots_start:
    xor     ebx, ebx                        ; slot = 0
.chk_slot_lp:
    cmp     ebx, ebp
    jae     .ok
    mov     edx, [rsp + rbx*4]              ; end_p
    cmp     edx, RADIX_NULL
    je      .chk_slot_next

    mov     r8, rbx
    imul    r8, r15                         ; row_off = slot * max_pages_req
    ; Check FULL page 0
    mov     eax, [r13 + r8*4]
    cmp     eax, RADIX_NULL
    je      .chk_win_start
    cmp     eax, CB_KV_FULL_PAGES
    jae     .oob
.chk_win_start:
    xor     ecx, ecx
    cmp     edx, (KV_SWA_WINDOW_PAGES + 128)
    jbe     .chk_win_lp
    lea     ecx, [edx - (KV_SWA_WINDOW_PAGES + 128)]
.chk_win_lp:
    cmp     ecx, edx
    ja      .chk_slot_next
    lea     r9, [r8 + rcx]
    mov     eax, [r14 + r9*4]               ; bt_swa[slot, p]
    cmp     eax, RADIX_NULL
    je      .chk_win_full
    cmp     eax, CB_KV_SWA_PAGES
    jae     .oob
.chk_win_full:
    mov     eax, [r13 + r9*4]               ; bt_full[slot, p]
    cmp     eax, RADIX_NULL
    je      .chk_win_next
    cmp     eax, CB_KV_FULL_PAGES
    jae     .oob
.chk_win_next:
    inc     ecx
    jmp     .chk_win_lp

.chk_slot_next:
    inc     ebx
    jmp     .chk_slot_lp

.ok:
    xor     eax, eax
    jmp     .ret
.oob:
    mov     edi, 2
    lea     rsi, [m_cb_kv_oob_err]
    mov     edx, (m_cb_kv_oob_err_end - m_cb_kv_oob_err)
    mov     eax, 1                          ; SYS_write
    syscall
.oob_silent:
    mov     eax, -22
.ret:
    add     rsp, (CB_MAX_REQS * 4 + 8)
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; CB_KV_LAYOUT_INC
