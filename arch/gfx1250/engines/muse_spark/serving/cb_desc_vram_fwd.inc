; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/cb_desc_vram_fwd.inc
; MS_SPX_TP4 per-GPU BAR VRAM descriptor + block-table slab layout and
; forward upload helper (shared by muse_batch_816b.asm and CPU regression test).
; ============================================================================
%ifndef CB_DESC_VRAM_FWD_INC
%define CB_DESC_VRAM_FWD_INC

%define CB_SM_SIZE              524288          ; 512 KiB
%define CB_SM_TOK_IDS           0x00000         ; u32[4096] (16 KiB)
%define CB_SM_TOK_META          0x04000         ; u64[4096] (32 KiB)
%define CB_SM_ATTN_TILES        0x0C000         ; AttnTileDesc[576] (9 KiB, 16 KiB slot)
%define CB_SM_DF_CTX_IDX        0x10000         ; u32[4096] (16 KiB)
%define CB_SM_DF_CTX_META       0x14000         ; u64[4096] (32 KiB)
%define CB_SM_DF_TOK_IDS        0x1C000         ; u32[512]  ( 2 KiB)
%define CB_SM_DF_SLOTS          0x1D000         ; u64[64]   (512 B, full 32-bit prefix_len)
%define CB_SM_DF_BASEPOS        0x1D400         ; u64[64]   (512 B, full 32-bit ring_end/begin)
%define CB_SM_LM_ROWS           0x1E000         ; u32[4096] (16 KiB, selective LM row map)
%define CB_SM_BT_FULL           0x22000         ; unused in TP4 GTT fallback
%define CB_SM_BT_SWA            0x4A000         ; unused in TP4 GTT fallback

%define CB_DESC_VRAM_SIZE       1048576         ; 1 MiB per-GPU BAR VRAM descriptor + block-table slab
%define CB_DESC_BT_FULL_OFF     0x22000         ; 440 KiB BT_FULL [0x22000, 0x90000) (up to 112,640 u32 entries)
%define CB_DESC_BT_SWA_OFF      0x90000         ; 448 KiB BT_SWA  [0x90000, 0x100000) (capped to CB_DESC_BT_MAX_B)
%define CB_DESC_BT_MAX_B        (CB_DESC_BT_SWA_OFF - CB_DESC_BT_FULL_OFF) ; 450,560 B (440 KiB) max per table
%define CB_DESC_BT_MAX_ENTRIES  (CB_DESC_BT_MAX_B / 4)                     ; 112,640 u32 entries (64 * 1760)

%if (CB_SM_LM_ROWS + (CB_MAX_M * 4)) > CB_DESC_BT_FULL_OFF
    %error "CB_SM_LM_ROWS overlaps CB_DESC_BT_FULL_OFF"
%endif
%if (CB_DESC_BT_MAX_B & 3) != 0
    %error "CB_DESC_BT_MAX_B must be a multiple of 4 bytes"
%endif
%if (CB_DESC_BT_FULL_OFF + CB_DESC_BT_MAX_B) > CB_DESC_BT_SWA_OFF
    %error "CB_DESC_BT_FULL slot overlaps CB_DESC_BT_SWA_OFF"
%endif
%if (CB_DESC_BT_SWA_OFF + CB_DESC_BT_MAX_B) > CB_DESC_VRAM_SIZE
    %error "CB_DESC_BT_SWA slot overflows CB_DESC_VRAM_SIZE"
%endif

; ----------------------------------------------------------------------------
; DEFINE_CB_DESC_VRAM_UPLOAD_FWD
; Emits cb_desc_vram_upload_fwd(rdi = const CbFwdArgs *args, rsi = void *gtt_sm)
; Mirrors forward descriptors & block tables into per-GPU BAR VRAM when
; cb_desc_vram_on != 0 and total block-table size <= CB_DESC_BT_MAX_B
; (450,560 B = 112,640 u32 entries); otherwise falls back cleanly to host GTT.
; ----------------------------------------------------------------------------
%macro DEFINE_CB_DESC_VRAM_UPLOAD_FWD 0
cb_desc_vram_upload_fwd:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi

    ; Default fallback pointers = host GTT
    mov     rax, [r12 + CbFwdArgs.bt_full]
    mov     [cb_cur_bt_full], rax
    mov     r8,  rax
    mov     rax, [r12 + CbFwdArgs.bt_swa]
    mov     [cb_cur_bt_swa], rax
    mov     r9,  rax

    ; Populate per-GPU descriptor & block-table pointers (local BAR VRAM when PLASM_CB_DESC_VRAM=1)
    xor     ebx, ebx
.desc_fwd_g:
    cmp     ebx, [g_n_gpus]
    jge     .desc_fwd_done
    cmp     dword [cb_desc_vram_on], 0
    je      .desc_fwd_gtt
    mov     r14, [cb_desc_vram + rbx*8]
    mov     [cb_cur_desc_ptr + rbx*8], r14

    lea     rdi, [r14 + CB_SM_TOK_IDS]
    mov     rsi, [r12 + CbFwdArgs.tok_ids]
    mov     ecx, [r12 + CbFwdArgs.M]
    rep     movsd

    lea     rdi, [r14 + CB_SM_TOK_META]
    mov     rsi, [r12 + CbFwdArgs.tok_meta]
    mov     ecx, [r12 + CbFwdArgs.M]
    rep     movsq

    lea     rdi, [r14 + CB_SM_ATTN_TILES]
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [r12 + CbFwdArgs.n_tiles]
    shl     ecx, 1
    rep     movsq

    mov     rsi, [r12 + CbFwdArgs.lm_row_idx]
    test    rsi, rsi
    jz      .desc_fwd_bt
    mov     ecx, [r12 + CbFwdArgs.n_lm]
    test    ecx, ecx
    jle     .desc_fwd_bt
    lea     rdi, [r14 + CB_SM_LM_ROWS]
    rep     movsd
.desc_fwd_bt:
    mov     eax, [r12 + CbFwdArgs.max_reqs]
    mov     edx, [r12 + CbFwdArgs.max_pages_req]
    imul    rax, rdx                ; total u32 entries in block_table (exact u64, no wrap)
    cmp     rax, CB_DESC_BT_MAX_ENTRIES
    ja      .desc_fwd_bt_gtt
    lea     rdi, [r14 + CB_DESC_BT_FULL_OFF]
    mov     [cb_cur_bt_full_gpu + rbx*8], rdi
    mov     rsi, r8
    mov     ecx, eax
    rep     movsd
    lea     rdi, [r14 + CB_DESC_BT_SWA_OFF]
    mov     [cb_cur_bt_swa_gpu + rbx*8], rdi
    mov     rsi, r9
    mov     ecx, eax
    rep     movsd
    jmp     .desc_fwd_next
.desc_fwd_bt_gtt:
    mov     [cb_cur_bt_full_gpu + rbx*8], r8
    mov     [cb_cur_bt_swa_gpu + rbx*8], r9
    jmp     .desc_fwd_next
.desc_fwd_gtt:
    mov     [cb_cur_desc_ptr + rbx*8], r13
    mov     [cb_cur_bt_full_gpu + rbx*8], r8
    mov     [cb_cur_bt_swa_gpu + rbx*8], r9
.desc_fwd_next:
    inc     ebx
    jmp     .desc_fwd_g
.desc_fwd_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%endmacro

%endif ; CB_DESC_VRAM_FWD_INC
