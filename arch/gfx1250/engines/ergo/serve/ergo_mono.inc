; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ergo_mono.inc: engine side of the monokernel (one resident kernel a layer), decode steps of 1..16 rows. Included at the end of
; ergo_batch.asm. The hooks in ergo_batch.asm: ergo_cb_forward (wrapper + repeat of a failed step), cb_mono_setup (once a step),
; cb_mono_layer (at .layer_go), .ffn_start (cut ffn), cb_mono_failed (behind the step's last sync).
;
; --mono N (ergo_mono)           steps of up to N rows (at most 16) take it; 0 = off (default): nothing is loaded, allocated or sent
; --mono-cut attn|ffn|all        (ergo_mono_cut 1 | 2 | 3) which half of a layer it replaces
; --mono-sliding / --mono-global 0|1: the layer type at all
; --mono-reqs R                  steps of up to R requests (default 2)
; --mono-off MASK                bit M set: steps of M rows keep today's path
;
; Images (all optional, loaded on first use): an image holds the phases of one cut and refuses another cut word. k_cb_mono_r01_ergo.bin = the whole
; layer (k_cb_mono_r01g_ergo.bin, if it exists, for the global ones), r01a = cut attn, r01f = cut ffn. A step whose image is missing takes today's path. Grid 256 x 512 threads, LDS 327,680, barrier bit. Layers 1..63, one layer a launch.
;
; Kernarg (256 B):
;   00 u64 layer_tab (64 x 256 B, indexed by il)      08 u64 units ([2 types: 0 sliding, 1 global][256 CUs][16 B])
;   10 u32 L0, L1 = L0 + 1                            18 u32 M, M_prev (rows of monokernel layer seq - 1, 0 = boxes clean)
;   20 u32 seq, rank                                  28 u32 flags, cut (first phase [7:0], last [15:8])
;   30 u32 bound (REALTIME ticks a layer), sleep      38 u64 mono_err      40 u64 mono_dbg [4][256][16][16 B]
;   48 u64 ws (slab)                                  50 u64 inbox[4] (24 MiB each)
;   70 u64 x_hidden, x_bf16                           80 u64 bt_full, bt_swa      90 u64 tok_meta
;   98 u32 max_pages_req, nreq                        A0 u64 taps (0: the engine captures them as today)   A8 u64 stamps   B0 0
; Unit record: u8 slot, u8 rows, u8 first row of the request in the step, u8 last unit of the request, u32 first page,
;   u32 pages (0 = no unit on this CU), u32 pos (tokens cached before this step).
; Layer descriptor: DESIGN.md section 2; D8 tap = 0xFFFFFFFF (taps stay with the engine), DC w2_layout = 0 (today's w2).

%define CB_MONO_MAX_M           16
%define CB_MONO_CUS             256
%define CB_MONO_WS_B            (256 * 1024 * 1024)     ; boxes end at 0x0EB02000
%define CB_MONO_IN_B            (24 * 1024 * 1024)
%define CB_MONO_DBG_B           (4 * 256 * 16 * 16)
%define CB_MONO_META_B          (2 * CB_MONO_CUS * 16)
%define CB_MONO_GRID            (CB_MONO_CUS * 512)
%define CB_MONO_BLOCK           512
%define CB_MONO_LDS             327680

section .data
align 8
global ergo_mono, ergo_mono_cut, ergo_mono_sliding, ergo_mono_global, ergo_mono_reqs, ergo_mono_off
global ergo_mono_flags, ergo_mono_bound, ergo_mono_sleep, ergo_mono_stamps
ergo_mono:          dd 0
ergo_mono_cut:      dd 3
ergo_mono_sliding:  dd 1
ergo_mono_global:   dd 1
ergo_mono_reqs:     dd 2
ergo_mono_off:      dd 0
ergo_mono_flags:    dd 6                ; bit 0 row skip (needs a K-major w2: off), 1 two TDMs a loader, 2 read-back landing flag
ergo_mono_bound:    dd 5000000          ; wait limit a layer in REALTIME ticks (100 MHz); 0 = none (emulator)
ergo_mono_sleep:    dd 1                ; s_sleep of the poll loops
ergo_mono_stamps:   dq 0
cb_mono_cutw:       dw 0, 0x0601, 0x0E07, 0x0E01        ; kernarg cut by ergo_mono_cut
cb_mono_cutk:       dd 0, CK_MONO_ATTN, CK_MONO_FFN, CK_MONO    ; its image
m_mono_on:          db 'ERGO-MONO: ready',10,0
m_mono_noimg:       db 'ERGO-MONO: no kernel image, the switch has no effect',10,0
m_mono_oom:         db 'ERGO-MONO: allocation failed, the switch has no effect',10,0
m_mono_err:         db 'ERGO-MONO ERR: step failed: gpu=',0
m_mono_lay:         db ' layer=',0
m_mono_ph:          db ' phase=',0
m_mono_rec:         db 'ERGO-MONO ERR: earliest record: gpu=',0
m_mono_cu:          db ' cu=',0
m_mono_wave:        db ' wave=',0
m_mono_site:        db ' site=',0
m_mono_idx:         db ' missing=',0
m_mono_again:       db 'ERGO-MONO: repeating the step on the usual kernels',10,0
m_mono_dead:        db 'ERGO-MONO: third failure, off for the rest of the run',10,0

section .bss
alignb 64
global cb_mono_ws, cb_mono_in, cb_mono_meta, cb_mono_ltab, cb_mono_err_va, cb_mono_dbg_va, cb_mono_seq, cb_mono_mprev
global cb_mono_fail, cb_mono_launches, cb_mono_fills
cb_mono_ws:         resq CB_MAX_GPUS
cb_mono_in:         resq CB_MAX_GPUS
cb_mono_meta:       resq CB_MAX_GPUS
cb_mono_ltab:       resq CB_MAX_GPUS
cb_mono_err_va:     resq 1              ; u32, coherent GTT; 0 before the first use
cb_mono_dbg_va:     resq 1
cb_mono_launches:   resq 1              ; layers enqueued (diagnostics)
cb_mono_fills:      resq 1
cb_mono_state:      resd 1              ; 0 not set up, 1 ready, -1 cannot
cb_mono_allow:      resd 1              ; 0 while a failed step is repeated
cb_mono_now:        resd 1              ; this step: ergo_mono_cut's value, 0 = today's path
cb_mono_lay:        resd 1              ; this layer: the same
cb_mono_used:       resd 1              ; launches of this step
cb_mono_M:          resd 1
cb_mono_mpr:        resd 1              ; max_pages_req
cb_mono_nreq:       resd 1
cb_mono_seq:        resd 1
cb_mono_mprev:      resd 1
cb_mono_lastcut:    resd 1
cb_mono_fail:       resd 1
cb_mono_rq:         resd 4 * 64         ; a request: slot, rows, first row, pos
alignb 16
cb_mono_plan:       resb CB_MONO_META_B

section .text

; cb_mono_fill: slabs and inboxes of all GPUs to 0xFF ("not written"); GPUs idle. Clobbers rax, rcx, rdx, rdi.
cb_mono_fill:
    xor     edx, edx
.g:
    cmp     edx, [g_n_gpus]
    jae     .done
    mov     rax, -1
    mov     rdi, [cb_mono_ws + rdx*8]
    mov     ecx, CB_MONO_WS_B / 8
    rep     stosq
    mov     rdi, [cb_mono_in + rdx*8]
    mov     ecx, CB_MONO_IN_B / 8
    rep     stosq
    inc     edx
    jmp     .g
.done:
    sfence
    mov     dword [cb_mono_mprev], 0
    inc     qword [cb_mono_fills]
    ret

; cb_mono_init -> eax = 1 ready, 0 not. Images, then memory, then the layer tables. Called while the GPUs are idle.
cb_mono_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     eax, [cb_mono_state]
    test    eax, eax
    jnz     .out
    mov     dword [cb_mono_state], -1
    cmp     dword [g_n_gpus], 4
    jne     .fail
    xor     ebx, ebx                ; images found
    mov     ebp, CK_MONO
.img:
    mov     edi, ebp
    call    cb_load_kern_one
    test    eax, eax
    jnz     .img_next
    cmp     ebp, CK_MONO_GL         ; of use only beside the others
    je      .img_next
    inc     ebx
.img_next:
    inc     ebp
    cmp     ebp, CK_MONO_FFN
    jbe     .img
    test    ebx, ebx
    jnz     .mem
    lea     rdi, [m_mono_noimg]
    call    muse_print_str
    jmp     .fail
.mem:
    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .oom
    mov     dword [rax], 0
    mov     [cb_mono_err_va], rax
    mov     rdi, CB_MONO_DBG_B
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .oom
    mov     [cb_mono_dbg_va], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, CB_MONO_DBG_B / 8
    rep     stosq
    xor     ebx, ebx
.g:
    cmp     ebx, [g_n_gpus]
    jae     .tabs
    mov     edi, ebx
    mov     rsi, CB_MONO_WS_B
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     [cb_mono_ws + rbx*8], rax
    mov     edi, ebx
    mov     rsi, CB_MONO_IN_B
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .oom
    mov     [cb_mono_in + rbx*8], rax
    mov     edi, ebx
    mov     rsi, CB_MONO_META_B
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     [cb_mono_meta + rbx*8], rax
    mov     edi, ebx
    mov     rsi, MS_N_LAYER * 256
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     [cb_mono_ltab + rbx*8], rax
    inc     ebx
    jmp     .g

.tabs:                              ; 64 layer descriptors a GPU
    xor     ebx, ebx
.tg:
    cmp     ebx, [g_n_gpus]
    jae     .ready
    xor     r12d, r12d              ; il
.tl:
    mov     edi, ebx
    mov     esi, r12d
    call    ergo_get_layer
    mov     r13, rax
    mov     rbp, [g_ergo_final_norm + rbx*8]
    lea     esi, [r12d + 1]
    cmp     esi, MS_N_LAYER
    jae     .nn
    mov     edi, ebx
    call    ergo_get_layer
    mov     rbp, [rax + ErgoLayer.attn_norm]
.nn:
    mov     rdi, r12
    shl     rdi, 8
    add     rdi, [cb_mono_ltab + rbx*8]
    mov     r14, rdi
    xor     eax, eax
    mov     ecx, 32
    rep     stosq
%macro CB_MF 2                          ; descriptor offset, ErgoLayer field
    mov     rax, [r13 + ErgoLayer.%2]
    mov     [r14 + %1], rax
%endmacro
    CB_MF   0x00, wqkv
    CB_MF   0x08, wo
    CB_MF   0x10, q_norm
    CB_MF   0x18, k_norm
    CB_MF   0x40, post_attn_norm
    CB_MF   0x48, attn_res_bc
    CB_MF   0x50, attn_res_rc
    CB_MF   0x58, ffn_norm
    CB_MF   0x60, gate_kernel
    CB_MF   0x68, router_bias
    CB_MF   0x70, shared_up
    CB_MF   0x78, shared_dn
    CB_MF   0x80, exp_up_w
    CB_MF   0x88, exp_up_s
    CB_MF   0x90, exp_dn_w
    CB_MF   0x98, exp_dn_s
    CB_MF   0xA0, exp_out_norm
    CB_MF   0xA8, shared_out_norm
    CB_MF   0xB0, post_ffn_norm
    CB_MF   0xB8, ffn_res_bc
    CB_MF   0xC0, ffn_res_rc
%unmacro CB_MF 2
    mov     [r14 + 0xC8], rbp
    mov     eax, [r13 + ErgoLayer.is_full_attn]
    mov     [r14 + 0xD0], eax
    mov     [r14 + 0xD4], r12d
    mov     dword [r14 + 0xD8], -1
    mov     eax, ebx                ; KV planes: K, V, K scales, V scales
    imul    eax, eax, MS_N_LAYER
    add     eax, r12d
    shl     eax, 5
%assign mono_i 0
%rep 4
    mov     rdx, [cb_kv_lptr + rax + 8 * mono_i]
    mov     [r14 + 0x20 + 8 * mono_i], rdx
%assign mono_i mono_i + 1
%endrep
    inc     r12d
    cmp     r12d, MS_N_LAYER
    jb      .tl
    inc     ebx
    jmp     .tg

.ready:
    sfence
    call    cb_mono_fill
    mov     dword [cb_mono_state], 1
    lea     rdi, [m_mono_on]
    call    muse_print_str
    jmp     .state
.oom:
    lea     rdi, [m_mono_oom]
    call    muse_print_str
.fail:
.state:
    mov     eax, [cb_mono_state]
.out:
    cmp     eax, 1
    sete    al
    movzx   eax, al
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_mono_setup(rdi = CbFwdArgs*, esi = M): once a step, GPUs idle, behind cb_publish_meta and the tile split. Decides the step's path
; (cb_mono_now) and writes the unit plan. Keeps rbx, rbp, r12-r15.
cb_mono_setup:
    mov     dword [cb_mono_now], 0
    mov     dword [cb_mono_lay], 0
    mov     dword [cb_mono_used], 0
    cmp     dword [ergo_mono], 0
    je      .ret0
%ifndef ERGO_MOE_TEP4
    ret                             ; a cut hands x_bf16 to the TEP4 FFN
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13d, esi               ; M
    cmp     dword [cb_mono_allow], 0
    je      .no
    cmp     r13d, CB_MONO_MAX_M
    ja      .no
    cmp     r13d, [ergo_mono]
    ja      .no
    mov     eax, [ergo_mono_off]
    bt      eax, r13d
    jc      .no
    mov     eax, [ergo_mono_cut]
    dec     eax
    cmp     eax, 3
    jae     .no
    cmp     dword [cb_ar_tail_now], 0       ; 4 GPUs, the fused tail: a cut ffn starts behind it, a cut attn skips its blend
    je      .no
    cmp     dword [cb_n_pf_tiles], 0
    jne     .no
    cmp     dword [ergo_cb_debug_layers], 0
    jne     .no
    cmp     dword [ergo_sh8], 1             ; the shared expert's weights are MXFP8 then
    je      .no
    mov     rax, [ergo_lamp_err_va]
    cmp     dword [rax], 0
    jne     .no
    mov     rax, [cb_mono_err_va]
    test    rax, rax
    jz      .noerr
    cmp     dword [rax], 0
    jne     .no
.noerr:
    mov     eax, [r12 + CbFwdArgs.max_pages_req]
    mov     [cb_mono_mpr], eax

    ; requests: runs of rows of one slot with consecutive positions, at most 8 rows, every slot once
    mov     rsi, [r12 + CbFwdArgs.tok_meta]
    xor     ecx, ecx                ; row
    xor     ebx, ebx                ; requests
.row:
    mov     rax, [rsi + rcx*8]      ; lo pos, hi slot
    mov     rdx, rax
    shr     rdx, 32                 ; slot
    cmp     edx, CB_MAX_REQS
    jae     .no
    test    ebx, ebx
    jz      .newreq
    lea     edi, [rbx - 1]
    shl     edi, 4
    cmp     edx, [cb_mono_rq + rdi]
    jne     .newreq
    mov     r8d, [cb_mono_rq + rdi + 4]
    cmp     r8d, 8
    jae     .no
    mov     r9d, r8d
    add     r9d, [cb_mono_rq + rdi + 12]
    cmp     eax, r9d
    jne     .no
    inc     dword [cb_mono_rq + rdi + 4]
    jmp     .rownext
.newreq:
    cmp     ebx, [ergo_mono_reqs]
    jae     .no
    cmp     ebx, CB_MAX_REQS
    jae     .no
    xor     edi, edi
.dup:
    cmp     edi, ebx
    jae     .nodup
    mov     r8d, edi
    shl     r8d, 4
    cmp     edx, [cb_mono_rq + r8]
    je      .no
    inc     edi
    jmp     .dup
.nodup:
    mov     edi, ebx
    shl     edi, 4
    mov     [cb_mono_rq + rdi], edx
    mov     dword [cb_mono_rq + rdi + 4], 1
    mov     [cb_mono_rq + rdi + 8], ecx
    mov     [cb_mono_rq + rdi + 12], eax
    inc     ebx
.rownext:
    inc     ecx
    cmp     ecx, r13d
    jb      .row
    mov     [cb_mono_nreq], ebx
    xor     ecx, ecx                ; every key of a request lies inside its block table
.bounds:
    mov     edi, ecx
    shl     edi, 4
    mov     eax, [cb_mono_rq + rdi + 12]
    add     eax, [cb_mono_rq + rdi + 4]
    jc      .no
    mov     edx, [cb_mono_mpr]
    shl     rdx, 4
    cmp     rax, rdx
    ja      .no
    inc     ecx
    cmp     ecx, ebx
    jb      .bounds

    cmp     dword [cb_mono_state], 1
    je      .ready
    call    cb_mono_init
    test    eax, eax
    jz      .no
.ready:
    mov     eax, [ergo_mono_cut]
    mov     esi, [cb_mono_cutk + rax*4]
    xor     edi, edi
    call    cb_get_kern
    test    rax, rax                ; no image for this cut
    jz      .no
    mov     eax, [ergo_mono_cut]
    cmp     eax, [cb_mono_lastcut]
    je      .samecut
    cmp     dword [cb_mono_lastcut], 0
    je      .firstcut
    call    cb_mono_fill            ; another cut would read what the last one left in its boxes
.firstcut:
    mov     eax, [ergo_mono_cut]
    mov     [cb_mono_lastcut], eax
.samecut:

    ; unit plan of both layer types: one unit = a CU x a request x a range of pages; W = smallest even number of pages a unit
    ; with at most 256 units
    lea     rdi, [cb_mono_plan]
    xor     eax, eax
    mov     ecx, CB_MONO_META_B / 8
    rep     stosq
    xor     ebp, ebp                ; type: 0 sliding, 1 global
.type:
    mov     r8d, 2                  ; W
.tryw:
    xor     r9d, r9d                ; units
    xor     ebx, ebx
.cnt:
    mov     edi, ebx
    shl     edi, 4
    mov     esi, [cb_mono_rq + rdi + 12]    ; pos
    call    .pages                  ; -> r10d first page, r11d pages
    lea     eax, [r11d + r8d - 1]
    xor     edx, edx
    div     r8d
    add     r9d, eax
    inc     ebx
    cmp     ebx, [cb_mono_nreq]
    jb      .cnt
    cmp     r9d, CB_MONO_CUS
    jbe     .wok
    add     r8d, 2
    jmp     .tryw
.wok:
    mov     r14d, ebp
    imul    r14d, r14d, CB_MONO_CUS * 16    ; write offset
    xor     ebx, ebx
.emit:
    mov     r15d, ebx
    shl     r15d, 4
    mov     esi, [cb_mono_rq + r15 + 12]
    call    .pages
.unit:
    mov     eax, [cb_mono_rq + r15]         ; slot
    mov     [cb_mono_plan + r14], al
    mov     eax, [cb_mono_rq + r15 + 4]
    mov     [cb_mono_plan + r14 + 1], al
    mov     eax, [cb_mono_rq + r15 + 8]
    mov     [cb_mono_plan + r14 + 2], al
    cmp     r11d, r8d
    setbe   [cb_mono_plan + r14 + 3]
    mov     [cb_mono_plan + r14 + 4], r10d
    mov     eax, r11d
    cmp     eax, r8d
    cmova   eax, r8d
    mov     [cb_mono_plan + r14 + 8], eax
    mov     [cb_mono_plan + r14 + 12], esi
    add     r14d, 16
    add     r10d, r8d
    sub     r11d, r8d
    jg      .unit
    inc     ebx
    cmp     ebx, [cb_mono_nreq]
    jb      .emit
    inc     ebp
    cmp     ebp, 2
    jb      .type

    xor     edx, edx
.pub:
    mov     rdi, [cb_mono_meta + rdx*8]
    lea     rsi, [cb_mono_plan]
    mov     ecx, CB_MONO_META_B / 8
    rep     movsq
    inc     edx
    cmp     edx, [g_n_gpus]
    jb      .pub
    sfence
    mov     [cb_mono_M], r13d
    mov     eax, [ergo_mono_cut]
    mov     [cb_mono_now], eax
.no:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret0:
    ret
; (ebp = type, esi = pos) -> r10d = first page, r11d = pages. Keys pos-511 .. pos-1 (sliding), 0 .. pos-1 (global), at least one page
.pages:
    xor     r10d, r10d
    test    ebp, ebp
    jnz     .pg_last
    mov     eax, esi
    sub     eax, MS_SLIDING_WINDOW - 1
    jbe     .pg_last
    shr     eax, 4
    mov     r10d, eax
.pg_last:
    xor     r11d, r11d
    test    esi, esi
    jz      .pg_one
    lea     r11d, [esi - 1]
    shr     r11d, 4
.pg_one:
    sub     r11d, r10d
    inc     r11d
    ret

; cb_mono_layer(r14d = il) -> eax = [cb_mono_lay]: 0 = this layer runs as today, else its cut (1 attn, 2 ffn, 3 all)
cb_mono_layer:
    xor     eax, eax
    cmp     [cb_mono_now], eax
    je      .set
    test    r14d, r14d
    jz      .set
    push    rax
    xor     edi, edi
    mov     esi, r14d
    call    ergo_get_layer
    mov     rdx, rax
    pop     rax
    cmp     dword [rdx + ErgoLayer.is_dense], 0
    jne     .set
    mov     ecx, [ergo_mono_sliding]
    cmp     dword [rdx + ErgoLayer.is_full_attn], 0
    je      .typed
    mov     ecx, [ergo_mono_global]
.typed:
    test    ecx, ecx
    jz      .set
    mov     eax, [cb_mono_now]
.set:
    mov     [cb_mono_lay], eax
    ret

; cb_mono_enqueue(r14d = il): the layer's packet on every GPU. Keeps rbx, rbp, r12-r15.
cb_mono_enqueue:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     ebx, ebx
.g:
    cmp     ebx, [g_n_gpus]
    jae     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, 256
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 32
    rep     stosq
    mov     rax, [cb_mono_ltab + rbx*8]
    mov     [r12 + 0x00], rax
    mov     rax, [cb_mono_meta + rbx*8]
    mov     [r12 + 0x08], rax
    mov     [r12 + 0x10], r14d
    lea     eax, [r14d + 1]
    mov     [r12 + 0x14], eax
    mov     eax, [cb_mono_M]
    mov     [r12 + 0x18], eax
    mov     eax, [cb_mono_mprev]
    mov     [r12 + 0x1C], eax
    mov     eax, [cb_mono_seq]
    mov     [r12 + 0x20], eax
    mov     [r12 + 0x24], ebx
    mov     eax, [ergo_mono_flags]
    mov     [r12 + 0x28], eax
    mov     eax, [cb_mono_lay]
    movzx   eax, word [cb_mono_cutw + rax*2]
    mov     [r12 + 0x2C], eax
    mov     eax, [ergo_mono_bound]
    mov     [r12 + 0x30], eax
    mov     eax, [ergo_mono_sleep]
    mov     [r12 + 0x34], eax
    mov     rax, [cb_mono_err_va]
    mov     [r12 + 0x38], rax
    mov     rax, [cb_mono_dbg_va]
    mov     [r12 + 0x40], rax
    mov     rax, [cb_mono_ws + rbx*8]
    mov     [r12 + 0x48], rax
%assign mono_i 0
%rep 4
    mov     rax, [cb_mono_in + 8 * mono_i]
    mov     [r12 + 0x50 + 8 * mono_i], rax
%assign mono_i mono_i + 1
%endrep
    mov     rax, [rbp + CbGpuWs.x_hidden]
    mov     [r12 + 0x70], rax
    mov     rax, [rbp + CbGpuWs.x_bf16]
    mov     [r12 + 0x78], rax
    mov     rax, [cb_bt_full_dev + rbx*8]
    mov     [r12 + 0x80], rax
    mov     rax, [cb_bt_swa_dev + rbx*8]
    mov     [r12 + 0x88], rax
    mov     rax, [cb_meta_dev + rbx*8]
    add     rax, CB_SM_TOK_META
    mov     [r12 + 0x90], rax
    mov     eax, [cb_mono_mpr]
    mov     [r12 + 0x98], eax
    mov     eax, [cb_mono_nreq]
    mov     [r12 + 0x9C], eax
    mov     rax, [ergo_mono_stamps]
    mov     [r12 + 0xA8], rax

    mov     eax, [cb_mono_lay]
    mov     r13d, [cb_mono_cutk + rax*4]
    cmp     r13d, CK_MONO
    jne     .img
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
    cmp     dword [rax + ErgoLayer.is_full_attn], 0
    je      .img
    mov     edi, ebx
    mov     esi, CK_MONO_GL
    call    cb_get_kern
    test    rax, rax
    jz      .img
    mov     r13d, CK_MONO_GL
.img:
    mov     edi, ebx
    mov     esi, r13d
    call    cb_get_kern
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, CB_MONO_GRID
    mov     edi, ebx
    mov     r8d, CB_MONO_BLOCK
    mov     r9d, CB_MONO_LDS
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .g
.done:
    inc     dword [cb_mono_seq]
    xor     eax, eax                ; a cut launch resets its own boxes before it ends
    cmp     dword [cb_mono_lay], 3
    jne     .mp
    mov     eax, [cb_mono_M]
.mp:
    mov     [cb_mono_mprev], eax
    inc     dword [cb_mono_used]
    inc     qword [cb_mono_launches]
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_mono_at_attn(r14d = il): cut attn skips the attention tail's host loop; the FFN's all-reduces find cb_at as that loop leaves it
; (CK_AR2_NORM sets only .in, .res, .pw: .add must be 0)
cb_mono_at_attn:
    push    rbx
    mov     ebx, [g_n_gpus]
    dec     ebx
    mov     edi, ebx
    mov     esi, r14d
    call    ergo_get_layer
%macro CB_MA 2
    mov     rdx, [rax + ErgoLayer.%2]
    mov     [cb_at + CbAt.%1], rdx
%endmacro
    CB_MA   pw, post_attn_norm
    CB_MA   bc, attn_res_bc
    CB_MA   rc, attn_res_rc
    CB_MA   nw, ffn_norm
%unmacro CB_MA 2
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [cb_at + CbAt.in], rdx
    mov     edi, ebx
    call    cb_get_ws
    mov     rdx, [rax + CbGpuWs.x_hidden]
    mov     [cb_at + CbAt.res], rdx
    mov     rdx, [rax + CbGpuWs.x_bf16]
    mov     [cb_at + CbAt.out], rdx
    mov     qword [cb_at + CbAt.add], 0
    pop     rbx
    ret

; cb_mono_failed -> eax = 1: a kernel of this step reported an error (call behind kfd_mgpu_sync_all)
cb_mono_failed:
    xor     eax, eax
    cmp     [cb_mono_used], eax
    je      .ret
    mov     rcx, [cb_mono_err_va]
    cmp     dword [rcx], 0
    setne   al
.ret:
    ret

; cb_mono_say(rdi = text, rsi = number)
cb_mono_say:
    push    rbx
    mov     rbx, rsi
    call    muse_print_str
    mov     rdi, rbx
    call    muse_print_dec
    pop     rbx
    ret

%macro CB_SAY 2
    lea     rdi, [%1]
    mov     esi, %2
    call    cb_mono_say
%endmacro

; cb_mono_recover: the queues are empty. Name the cause, refill, clear the word.
cb_mono_recover:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rax, [cb_mono_err_va]
    mov     r12d, [rax]             ; 0x90000000 | g << 16 | layer << 8 | phase
    mov     eax, r12d
    shr     eax, 16
    and     eax, 255
    CB_SAY  m_mono_err, eax
    mov     eax, r12d
    shr     eax, 8
    and     eax, 255
    CB_SAY  m_mono_lay, eax
    mov     eax, r12d
    and     eax, 255
    CB_SAY  m_mono_ph, eax
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    ; the record with the smallest (layer, site) names the cause: {u32 site = phase * 16 + n, layer | own time-out << 16, missing, time}, [gpu][cu][wave]
    mov     rsi, [cb_mono_dbg_va]
    mov     r13d, -1                ; best record
    mov     r14, -1                 ; its (layer << 32 | site)
    xor     ecx, ecx
.rec:
    mov     eax, ecx
    shl     rax, 4
    mov     edx, [rsi + rax]        ; site
    test    edx, edx
    jz      .next
    movzx   edi, word [rsi + rax + 4]       ; layer (bit 16: the wave's own wait ended; the earliest wait names the cause either way)
    shl     rdi, 32
    or      rdi, rdx
    cmp     rdi, r14
    jae     .next
    mov     r14, rdi
    mov     r13d, ecx
.next:
    inc     ecx
    cmp     ecx, CB_MONO_DBG_B / 16
    jb      .rec
    cmp     r13d, -1
    je      .norec
    mov     eax, r13d
    shr     eax, 12
    CB_SAY  m_mono_rec, eax
    mov     eax, r13d
    shr     eax, 4
    and     eax, 255
    CB_SAY  m_mono_cu, eax
    mov     eax, r13d
    and     eax, 15
    CB_SAY  m_mono_wave, eax
    mov     r15d, r13d
    shl     r15, 4
    add     r15, [cb_mono_dbg_va]
    movzx   eax, word [r15 + 4]
    CB_SAY  m_mono_lay, eax
    CB_SAY  m_mono_site, dword [r15]
    CB_SAY  m_mono_idx, dword [r15 + 8]
    lea     rdi, [m_cb_nl]
    call    muse_print_str
.norec:
    mov     rdi, [cb_mono_dbg_va]
    xor     eax, eax
    mov     ecx, CB_MONO_DBG_B / 8
    rep     stosq
    call    cb_mono_fill
    mov     rax, [cb_mono_err_va]
    mov     dword [rax], 0
    sfence
    inc     dword [cb_mono_fail]
    cmp     dword [cb_mono_fail], 3
    jb      .again
    mov     dword [ergo_mono], 0
    lea     rdi, [m_mono_dead]
    call    muse_print_str
.again:
    lea     rdi, [m_mono_again]
    call    muse_print_str
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%unmacro CB_SAY 2
