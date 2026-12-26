; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/qwen4/prefill_qwen4.asm - chunked prompt prefill (gfx1151 port)
;
; qwen4_prefill_chunk(rdi = &tok_hist[0], esi = n, edx = pos0, ecx = n_prompt) -> eax
;   Runs prompt tokens tok_hist[pos0 .. pos0+n-1] (1 <= n <= PF_C) through the 40 trunk layers as
;   n-row chunks, and writes the blk.40 (MTP) KV for the same positions (row i uses token pos0+i+1
;   and the trunk h of row i; the prompt's last position has none). On the chunk that ends the
;   prompt (pos0 + n == n_prompt) it also runs the last token's output HC mix, LM head and argmax,
;   writes ACT_H_MTP (post-L39 h of the last token) as qwen4_forward_token does, and returns the
;   argmax token id; other chunks return 0. One kfd_sync per call (plus one per PF_SYNC_DISPS).
;
; State after the call is exactly what decode reads: GDN state, GDN conv state and PLE history are
; updated in place in the active slot (g_gdn_cur, g_conv_cur, g_ple_cur, as qwen4_forward_token
; does), the trunk and MTP KV caches hold positions 0 .. pos0+n-1 (MTP: 0 .. pos0+n-2 at the end).
;
; Per-op order per layer = qwen4_forward_token (main.asm:701-1247), on n rows:
;   [il == 1: PLE key/val GEMMs, norms, gate, norm, dilated conv + residual]
;   HC mix (norm, down 260, scale-silu, up, pre-mix) ->
;   GDN: QKVZ + BA GEMMs, conv4+SiLU (pf_conv_c), delta rule + norm + gate + Q8_1 (pf_gdn_scan),
;        ssm_out GEMM                                                  | QSA: Q/K/V GEMMs,
;        q/k norm + RoPE + KV store (k_qk_norm_rope), attention (seam), Q8_1, out GEMM
;   HC combine -> HC mix -> router GEMM, shexp gate/up GEMMs, shexp gate dot (pf_misc_rowdot),
;   top-8, shexp SwiGLU, experts (seam), shexp down GEMM, HC combine with shexp.
;
; Seams (one function each, replaced when the owners' kernels land):
;   pf_dense        dense GEMM over rows (pf_gemm_* kernels). Default: Plasm's B=1 GEMV
;                   per row, the same kernels qwen4_forward_token uses (correct, not fast).
;   pf_moe_experts  routed experts gate/up/SwiGLU/down over rows (pf_gemm grouped GEMM). Default: Plasm's
;                   B=1 MoE kernels per row.
;   pf_attn         attention over the cache for n rows (QSA chunk attention, qwen4_ctx.inc).
;                   Default: pf_misc_attn_dense (positions < Q4_MAX_SEQ of the dense f32 cache).
;   pf_kv_base      K/V cache base of an attention layer (the QSA build keeps it in g_ctx).
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%include "prefill_qwen4.inc"
%ifdef PF_QSA
%include "qwen4_ctx.inc"                ; QSA context store and kernel ABI
%endif
%ifndef PF_GEMV_FALLBACK
%include "pf_abi.inc"                   ; pf_gemm matrix kernel ABI (arch/gfx1151/engines/qwen4ctx/pf_gemm)
; field offset / grid of pf_gemm kernel k (pf_abi.inc names) at the build's PF_C variant
%define PGF(k,f) PFK_PF_GEMM_ %+ k %+ _C %+ PF_C %+ _ %+ f
%define PGGRID(k) PFK_PF_GEMM_ %+ k %+ _C %+ PF_C %+ _GRID_WG
; every dense pf_gemm_* kernel: X 0x00, C 0x08, (W_i, Y_i) at 0x10 + 16 i
%if PGF(QSA_IN,X) != 0 || PGF(QSA_IN,C) != 8 || PGF(QSA_IN,W0) != 0x10 || PGF(QSA_IN,Y2) != 0x38
%error "pf_abi.inc dense kernarg layout changed"
%endif
%if PGF(BF16_PLE,Y1) != 0x28 || PGF(BF16_INDEXER,Y1) != 0x28 || PGF(SHEXP_GU,W1) != 0x20
%error "pf_abi.inc dense kernarg layout changed"
%endif
%endif

extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_print_str
extern kfd_print_hex64
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_out_hc_norm
extern g_out_hc_down
extern g_out_hc_up
extern g_ple_key
extern g_ple_val
extern g_ple_nk
extern g_ple_nq
extern g_ple_nc
extern g_ple_conv
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
; main.asm (exported under PF_CHUNK)
extern g_state
extern g_code_vram
extern g_arena
extern g_ka_ptr
extern g_gdn_cur
extern g_conv_cur
extern g_ple_cur
%ifdef PF_QSA
extern g_ctx, g_ctx_v_off, g_ctx_ik_off, g_ctx_ip_off, g_ctx_layer_stride, g_ctx_scores_off
%endif
extern g_df_enabled
extern g_wmma_i8, g_kv8
extern g_pf_df_taps
extern g_samp_active
extern df_absorb_from

global qwen4_prefill_chunk

section .rodata
pf_m_fail:      db 'QWEN4-PREFILL FAIL code=0x',0
pf_m_nl:        db 10,0

%ifndef KBIN_DIR
%define KBIN_DIR build
%endif
%defstr KBIN_DIR_S KBIN_DIR

%macro PF_INCBIN 2
%strcat %%p KBIN_DIR_S, "/", %2
align 256
%1:
    incbin %%p
%1_end:
%endmacro
PF_INCBIN pfb_gdn_scan,   "pf_gdn_scan.bin"
PF_INCBIN pfb_conv_c,     "pf_conv_c.bin"
PF_INCBIN pfb_ple_gate,   "pf_misc_ple_gate.bin"
PF_INCBIN pfb_ple_conv,   "pf_misc_ple_conv.bin"
PF_INCBIN pfb_attn_dense, "pf_misc_attn_dense.bin"
PF_INCBIN pfb_rowdot,     "pf_misc_rowdot.bin"
PF_INCBIN pfb_mtp_pack,   "pf_misc_mtp_pack.bin"
PF_INCBIN pfb_rowcopy,    "pf_misc_rowcopy.bin"
%ifndef PF_GEMV_FALLBACK
%defstr PF_C_STR PF_C
%macro PF_INCBIN_PG 2               ; label, kernel name without _c<PF_C>
  %strcat %%f %2, "_c", PF_C_STR, ".bin"
  PF_INCBIN %1, %%f
%endmacro
PF_INCBIN_PG pfb_g_gdn_in,    "pf_gemm_gdn_in"
PF_INCBIN_PG pfb_g_qsa_in,    "pf_gemm_qsa_in"
PF_INCBIN_PG pfb_g_out,       "pf_gemm_out"
PF_INCBIN_PG pfb_g_hc_dn,     "pf_gemm_hc_dn"
PF_INCBIN_PG pfb_g_hc_up,     "pf_gemm_hc_up"
PF_INCBIN_PG pfb_g_shexp_gu,  "pf_gemm_shexp_gu"
PF_INCBIN_PG pfb_g_shexp_dn,  "pf_gemm_shexp_dn"
PF_INCBIN_PG pfb_g_router,    "pf_gemm_bf16_router"
PF_INCBIN_PG pfb_g_ple,       "pf_gemm_bf16_ple"
PF_INCBIN_PG pfb_g_indexer,   "pf_gemm_bf16_indexer"
PF_INCBIN_PG pfb_g_moe_group, "pf_gemm_moe_group"
PF_INCBIN_PG pfb_g_gu_q4k,    "pf_gemm_moe_gu_q4k"
PF_INCBIN_PG pfb_g_gu_q5k,    "pf_gemm_moe_gu_q5k"
PF_INCBIN_PG pfb_g_gu_iq4xs,  "pf_gemm_moe_gu_iq4xs"
PF_INCBIN_PG pfb_g_dn_q5k,    "pf_gemm_moe_dn_q5k"
PF_INCBIN_PG pfb_g_dn_q6k,    "pf_gemm_moe_dn_q6k"
PF_INCBIN pfb_g_combine, "pf_gemm_moe_combine.bin"
PF_INCBIN_PG pfb_g_mtp_eh,    "pf_gemm_mtp_eh"
PF_INCBIN_PG pfb_g_mtp_hc_dn, "pf_gemm_mtp_hc_dn"
PF_INCBIN_PG pfb_g_mtp_hc_up, "pf_gemm_mtp_hc_up"
PF_INCBIN_PG pfb_g_mtp_qsa_in,"pf_gemm_mtp_qsa_in"
PF_INCBIN_PG pfb_g_gdn_ba,    "pf_gemm_gdn_ba"
PF_INCBIN_PG pfb_g_router_i8, "pf_gemm_i8_router"
PF_INCBIN_PG pfb_g_ple_i8,    "pf_gemm_i8_ple"
PF_INCBIN_PG pfb_g_indexer_i8,"pf_gemm_i8_indexer"
%endif
PF_INCBIN pfb_qsa_f16_kv8,    "k_qsa_attn_pf_f16_kv8.bin"
; blob table in PFK_* order: {start, end}; a fallback build has no pf_gemm entries (end = start = 0)
align 8
pf_blob_tab:
    dq pfb_gdn_scan, pfb_gdn_scan_end, pfb_conv_c, pfb_conv_c_end, pfb_ple_gate, pfb_ple_gate_end
    dq pfb_ple_conv, pfb_ple_conv_end, pfb_attn_dense, pfb_attn_dense_end, pfb_rowdot, pfb_rowdot_end
    dq pfb_mtp_pack, pfb_mtp_pack_end, pfb_rowcopy, pfb_rowcopy_end
%ifndef PF_GEMV_FALLBACK
    dq pfb_g_gdn_in, pfb_g_gdn_in_end, pfb_g_qsa_in, pfb_g_qsa_in_end, pfb_g_out, pfb_g_out_end
    dq pfb_g_hc_dn, pfb_g_hc_dn_end, pfb_g_hc_up, pfb_g_hc_up_end, pfb_g_shexp_gu, pfb_g_shexp_gu_end
    dq pfb_g_shexp_dn, pfb_g_shexp_dn_end, pfb_g_router, pfb_g_router_end, pfb_g_ple, pfb_g_ple_end
    dq pfb_g_indexer, pfb_g_indexer_end, pfb_g_moe_group, pfb_g_moe_group_end
    dq pfb_g_gu_q4k, pfb_g_gu_q4k_end, pfb_g_gu_q5k, pfb_g_gu_q5k_end, pfb_g_gu_iq4xs, pfb_g_gu_iq4xs_end
    dq pfb_g_dn_q5k, pfb_g_dn_q5k_end, pfb_g_dn_q6k, pfb_g_dn_q6k_end, pfb_g_combine, pfb_g_combine_end
    dq pfb_g_mtp_eh, pfb_g_mtp_eh_end, pfb_g_mtp_hc_dn, pfb_g_mtp_hc_dn_end, pfb_g_mtp_hc_up, pfb_g_mtp_hc_up_end
    dq pfb_g_mtp_qsa_in, pfb_g_mtp_qsa_in_end, pfb_g_gdn_ba, pfb_g_gdn_ba_end
    dq pfb_g_router_i8, pfb_g_router_i8_end, pfb_g_ple_i8, pfb_g_ple_i8_end, pfb_g_indexer_i8, pfb_g_indexer_i8_end
%else
    times (2 * (PF_NKERN - 9)) dq 0
%endif
    dq pfb_qsa_f16_kv8, pfb_qsa_f16_kv8_end
%if ($ - pf_blob_tab) != PF_NKERN * 16
%error "pf_blob_tab does not match PF_NKERN"
%endif

section .bss
align 16
pf_bo:          resq 1          ; activation rows (PF_BO_SIZE)
pf_host:        resq 1          ; host-written embedding / PLE rows (GTT coherent)
pf_code:        resq 1          ; prefill kernel blobs
pf_kva:         resq PF_NKERN   ; descriptor VA per PFK_* entry
pf_ndisp:       resd 1          ; dispatches since the last sync
pf_inited:      resd 1
pf_tok:         resq 1          ; &tok_hist[0]
pf_n:           resd 1
pf_pos0:        resd 1
pf_nprompt:     resd 1
pf_m:           resd 1          ; MTP rows this chunk
pf_final:       resd 1          ; 1 if this chunk ends the prompt
pf_df_active:   resd 1          ; 1 if DFlash2 taps & absorb needed for this chunk
; pf_dense arguments
pfg_y:          resq 1
pfg_w:          resq 1
pfg_x:          resq 1
pfg_m:          resd 1
pfg_k:          resd 1
pfg_rows:       resd 1
pfg_ys:         resd 1
pfg_xs:         resd 1
pfg_wt:         resd 1          ; GGML type of W (Q4_0 = 2 after Plasm's repack, Q8_0, Q5_K, BF16, F32)
pfg_bar:        resd 1          ; barrier flag of the first dispatch
; pf_pg_dense arguments (pf_gemm dense kernel: X, C, up to 3 (W, Y) segments)
pg_x:           resq 1
pg_w:           resq 3
pg_y:           resq 3
pg_c:           resd 1

section .text

%define PF_WT_F32   0
%define PF_WT_Q4_0  2
%define PF_WT_Q8_0  8
%define PF_WT_Q5_K  13
%define PF_WT_BF16  30

pf_fatal:
    push rdi
    lea rdi,[pf_m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[pf_m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; Kernarg slot from the shared ring (main.asm ALLOC_KA)
%macro PF_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Enqueue a main.asm kernel slot (edx = grid_x set by the caller, kernarg in r9)
%macro ENQM 4                   ; kslot, block_x, lds, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov ecx,(%2)
    mov r8d,(%3)
    mov r9d,(%4)
    call pf_enq
%endmacro

; Enqueue a prefill kernel (PFK_* entry), edx = grid_x, kernarg in r9
%macro ENQP 4
    mov rdi,[pf_kva + (%1)]
    mov rsi,r9
    mov ecx,(%2)
    mov r8d,(%3)
    mov r9d,(%4)
    call pf_enq
%endmacro

; edx = r12d (rows) * %1
%macro GRID_ROWS 1
    mov edx,r12d
    imul edx,edx,(%1)
%endmacro

%ifndef PF_GEMV_FALLBACK
; pf_gemm X, segments: PGSET x_operand, w0, y0 [, w1, y1 [, w2, y2]] (operands: registers or memory)
%macro PGSET 3-7
    mov rax,%1
    mov [pg_x],rax
    mov [pg_c],r12d
    mov rax,%2
    mov [pg_w],rax
    mov rax,%3
    mov [pg_y],rax
  %if %0 >= 5
    mov rax,%4
    mov [pg_w+8],rax
    mov rax,%5
    mov [pg_y+8],rax
  %endif
  %if %0 >= 7
    mov rax,%6
    mov [pg_w+16],rax
    mov rax,%7
    mov [pg_y+16],rax
  %endif
%endmacro
%macro PGGO 3                           ; PFK entry, pf_gemm name (pf_abi.inc), barrier
    mov edi,(%1)
    mov esi,PGGRID(%2)
    mov edx,(%3)
    call pf_pg_dense
%endmacro

%endif

; pf_enq(rdi, rsi, edx, ecx, r8d, r9d): kfd_enqueue with a dispatch count
pf_enq:
    inc dword [pf_ndisp]
    jmp kfd_enqueue

; pf_sync: wait for the queue, reset the kernarg ring
pf_sync:
    call kfd_sync
    test rax,rax
    js .err
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    mov dword [pf_ndisp],0
    ret
.err:
    mov rdi,0xE040
    jmp pf_fatal

pf_maybe_sync:
    cmp dword [pf_ndisp],PF_SYNC_DISPS
    jae pf_sync
    ret

; ----------------------------------------------------------------------------
; pf_init: buffers and kernel blobs (first call only)
; ----------------------------------------------------------------------------
pf_init:
    push rbx
    call qwen4_prefill_alloc
    jmp pf_init_gpu

; ----------------------------------------------------------------------------
; qwen4_prefill_alloc: the prefill's long-lived buffers and kernel blobs (no GPU work; idempotent).
; main.asm calls it before the first GPU use, so the shim's lazy queue start (kfd_queue_start) comes
; after every long-lived allocation (queue-start rule).
; ----------------------------------------------------------------------------
global qwen4_prefill_alloc
qwen4_prefill_alloc:
    cmp qword [pf_bo],0
    jne .done
    push rbx
    mov rdi,PF_BO_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .err
    mov [pf_bo],rax
    mov rdi,PF_HOST_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .err
    mov [pf_host],rax
    mov rdi,PF_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .err
    mov [pf_code],rax
    ; pack the blobs at 256-byte alignment (descriptor at 0, code at 256 of each blob)
    xor r8d,r8d                             ; offset in pf_code
    xor r10d,r10d                           ; kernel index
.blob:
    mov rax,r10
    shl rax,4
    lea r11,[pf_blob_tab]
    mov rsi,[r11+rax]
    mov rcx,[r11+rax+8]
    sub rcx,rsi
    jz .blob_next                           ; not in this build
    lea rax,[r8+rcx]
    cmp rax,PF_CODE_SIZE
    ja .err_code
    mov rdi,[pf_code]
    add rdi,r8
    mov [pf_kva+r10*8],rdi
    add r8,rcx
    add r8,255
    and r8,~255
    rep movsb
.blob_next:
    inc r10d
    cmp r10d,PF_NKERN
    jb .blob
    pop rbx
.done:
    ret
.err:
    mov rdi,0xE041
    jmp pf_fatal
.err_code:
    mov rdi,0xE046
    jmp pf_fatal

pf_init_gpu:
    ; blk.40 enorm repeated 4x, so k_hc_norm (weight row = group & 3) can norm one 2048 group per token
    mov rbx,[pf_bo]
%assign _c 0
%rep 4
    PF_KA r9
    lea rdx,[rbx + PFA_ENORM4 + _c*8192]
    mov [r9+0x00],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    mov edx,(Q4_N_EMBD / 4)
    ENQM KSLOT_COPY_F32, 256, 0, 1
%assign _c (_c + 1)
%endrep
    call pf_sync
    mov dword [pf_inited],1
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Seam: pf_dense - y[r] = W x[r] for r < pfg_rows
; Default: Plasm's B=1 GEMV per row (kernel and grid as main.asm run_gemv_*).
; ----------------------------------------------------------------------------
pf_dense:
%ifdef PF_PG_GEMM
    jmp pf_gemm_pg                          ; unused seam: an external dense GEMM with the same pfg_* arguments
%else
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d                           ; row
    mov r13,[pfg_y]
    mov r14,[pfg_x]
.row:
    cmp r12d,[pfg_rows]
    jae .done
    call pf_maybe_sync
    PF_KA r9
    mov [r9+0x00],r13
    mov rax,[pfg_w]
    mov [r9+0x08],rax
    mov [r9+0x10],r14
    mov eax,[pfg_m]
    mov [r9+0x18],eax
    mov eax,[pfg_k]
    mov [r9+0x1C],eax
    mov qword [r9+0x20],0                   ; GEMV F32/BF16: y_stride 0 = B=1 mode
    mov r15d,[pfg_bar]
    test r12d,r12d
    jz .bar_ok
    xor r15d,r15d
.bar_ok:
    mov edx,[pfg_m]
    mov eax,[pfg_wt]
    mov rdi,[g_code_vram]
    cmp eax,PF_WT_Q4_0
    je .q4_0
    cmp eax,PF_WT_Q8_0
    je .q8_0
    cmp eax,PF_WT_Q5_K
    je .q5k
    cmp eax,PF_WT_BF16
    je .bf16
    cmp eax,PF_WT_F32
    je .f32
    mov rdi,0xE042
    jmp pf_fatal
.q4_0:
    shl edx,3
    add rdi,KSLOT_GEMV_Q4_0
    jmp .go
.q8_0:
    shl edx,4
    add rdi,KSLOT_GEMV_Q8
    jmp .go
.q5k:
    shl edx,5
    add rdi,KSLOT_GEMV_Q5K
    jmp .go
.bf16:
    shl edx,5
    add rdi,KSLOT_GEMV_BF16
    jmp .go
.f32:
    shl edx,5
    add rdi,KSLOT_GEMV_F32
.go:
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,r15d
    call pf_enq
    mov eax,[pfg_ys]
    add r13,rax
    mov eax,[pfg_xs]
    add r14,rax
    inc r12d
    jmp .row
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; Plasm MoE kernel slot by GGML type (main.asm run_moe_by_type) -> rdi
pf_moe_slot:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4
    mov rdi,0xE043
    jmp pf_fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    ret
.q5k:
    add rdi,KSLOT_MOE_Q5K
    ret
.q6k:
    add rdi,KSLOT_MOE_Q6K
    ret
.iq4:
    add rdi,KSLOT_MOE_IQ4XS
    ret

; ----------------------------------------------------------------------------
; Seam: pf_moe_experts(r15 = layer, ecx = rows): routed experts for the rows.
;   In: PFA_CUR_Q8 rows, PFA_TOPK_IDS / PFA_TOPK_W rows. Out: PFA_MOE_OUT rows (weighted sum of the
;   8 experts; the shared expert is added by k_hc_combine). The pf_gemm build uses grouped GEMMs.
; Default: Plasm's B=1 MoE kernels per row (same kernargs as qwen4_forward_token).
; ----------------------------------------------------------------------------
pf_moe_experts:
%ifdef PF_PG_GEMM
    jmp pf_moe_pg
%else
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,[pf_bo]
    mov r12d,ecx                            ; rows
    mov r14,r15                             ; layer
    xor r13d,r13d
.gu_row:
    cmp r13d,r12d
    jae .gu_done
    call pf_maybe_sync
    mov r15d,r13d                           ; row
%assign _p 0
%rep 2
    PF_KA r9
    mov eax,r15d
    shl eax,14                              ; * PFS_EXP
  %if _p == 0
    lea rdx,[rbx+PFA_EXP_GATE+rax]
    mov [r9+0x00],rdx
    mov rdx,[r14+Q4Layer.ffn_gate_exps]
  %else
    lea rdx,[rbx+PFA_EXP_UP+rax]
    mov [r9+0x00],rdx
    mov rdx,[r14+Q4Layer.ffn_up_exps]
  %endif
    mov [r9+0x08],rdx
    imul eax,r15d,PFS_CUR_Q8
    lea rdx,[rbx+PFA_CUR_Q8+rax]
    mov [r9+0x10],rdx
    mov eax,r15d
    shl eax,5
    lea rdx,[rbx+PFA_TOPK_IDS+rax]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
  %if _p == 0
    mov edx,[r14+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov eax,[r14+Q4Layer.t_gate_exps]
  %else
    mov edx,[r14+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov eax,[r14+Q4Layer.t_up_exps]
  %endif
    call pf_moe_slot
    mov rsi,r9
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov ecx,32
    xor r8d,r8d
  %if _p == 0
    xor r9d,r9d
    test r15d,r15d
    setz r9b                                ; first row waits for the router
  %else
    xor r9d,r9d
  %endif
    call pf_enq
%assign _p (_p + 1)
%endrep
    inc r13d
    jmp .gu_row
.gu_done:
    ; SwiGLU over rows x 8 x 512 -> Q8_1 (k_swiglu is row-generic over contiguous values)
    call pf_maybe_sync
    PF_KA r9
    lea rdx,[rbx+PFA_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_EXP_UP]
    mov [r9+0x10],rdx
    mov edx,r12d
    imul edx,edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov [r9+0x18],edx
    lea rax,[rbx+PFA_EXP_G_Q8]
    mov [r9+0x20],rax
    ENQM KSLOT_SWIGLU, 256, 0, 1
    xor r13d,r13d
.dn_row:
    cmp r13d,r12d
    jae .dn_done
    call pf_maybe_sync
    PF_KA r9
    mov eax,r13d
    shl eax,13                              ; * PFS_MOE_OUT
    lea rdx,[rbx+PFA_MOE_OUT+rax]
    mov [r9+0x00],rdx
    mov rdx,[r14+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    imul eax,r13d,PFS_EXP_G_Q8
    lea rdx,[rbx+PFA_EXP_G_Q8+rax]
    mov [r9+0x10],rdx
    mov eax,r13d
    shl eax,5
    lea rdx,[rbx+PFA_TOPK_IDS+rax]
    mov [r9+0x18],rdx
    lea rdx,[rbx+PFA_TOPK_W+rax]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r14+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov eax,[r14+Q4Layer.t_down_exps]
    call pf_moe_slot
    mov rsi,r9
    mov edx,(Q4_N_EMBD * 32)
    mov ecx,32
    xor r8d,r8d
    xor r9d,r9d
    test r13d,r13d
    setz r9b
    call pf_enq
    inc r13d
    jmp .dn_row
.dn_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Seam: pf_kv_base(eax = attention state_idx) -> rax = K cache base, rdx = V cache base
; Dense f32 cache [Q4_MAX_SEQ][2][256] per layer (main.asm). The QSA build uses the context store.
; ----------------------------------------------------------------------------
pf_kv_base:
%ifdef PF_QSA
    mov rdx,[g_ctx_layer_stride]            ; QSA: g_ctx + layer * stride (+ CTX_K_OFF / g_ctx_v_off)
    imul rax,rdx
    add rax,[g_ctx]
    mov rdx,[g_ctx_v_off]
    add rdx,rax
    mov rcx,CTX_K_OFF
    add rax,rcx
    ret
%else
    mov rdx,[g_state]
    shl rax,22
    add rax,rdx
    lea rdx,[rax+ST_KV_V]
    add rax,ST_KV_K
    ret
%endif

; ----------------------------------------------------------------------------
; Seam: pf_attn(r15 = layer, r12d = rows, r13d = pos0): attention over the cache for the rows.
;   In: PFA_ATTN_Q, PFA_ATTN_GATE rows (after k_qk_norm_rope; K/V of the rows already stored).
;   Out: PFA_ATTN_OUT rows = softmax(q K^T / 16) V * sigmoid(gate), f32 [16][256] per row.
; Default: pf_misc_attn_dense over the dense cache (pos0 + rows <= Q4_MAX_SEQ).
; ----------------------------------------------------------------------------
pf_attn:
%ifdef PF_QSA
    mov ecx,1
    jmp pf_qsa_groups
%else
    mov eax,r13d
    add eax,r12d
    cmp eax,Q4_MAX_SEQ
    ja .too_long
    mov rbx,[pf_bo]
    mov eax,[r15+Q4Layer.state_idx]
    call pf_kv_base
    PF_KA r9
    mov [r9+0x10],rax
    mov [r9+0x18],rdx
    lea rdx,[rbx+PFA_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_ATTN_Q]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ATTN_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],r13d
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    GRID_ROWS 64
    ENQP PFK_ATTN_DENSE, 32, 0, 1
    ret
.too_long:
    mov rdi,0xE044
    jmp pf_fatal
%endif

%ifdef PF_QSA
; ----------------------------------------------------------------------------
; pf_qsa_groups(ecx = 1: attention too, 0: indexer keys only), r15 = layer, r12d rows, r13d pos0.
; QSA launch sequence (qwen4_ctx.inc section 4, c..f) per group of <= QSA_B_MAX rows in position
; order, so each group sees the raw and pooled indexer keys of the groups before it. Inputs: PFA_IQK
; rows (indexer GEMV), K/V already stored (pf_qk_rope). Outputs: IK/IP in the context store;
; with ecx = 1 also PFA_ATTN_OUT rows. Top-k ncols = llama's value for a ubatch ending at pos0 + rows
; (llama's prefill ubatch is 512 = PF_C).
; ----------------------------------------------------------------------------
pf_qsa_groups:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov [rsp],ecx                           ; with attention
    lea eax,[r13d+r12d]
    cmp eax,Q4_MAX_SEQ
    ja .e_seq
    shr eax,2
    add eax,64
    and eax,~63
    mov ecx,64
    cmp eax,ecx
    cmovb eax,ecx
    mov [rsp+4],eax                         ; ncols
    mov eax,[r15+Q4Layer.state_idx]
    mov rdx,[g_ctx_layer_stride]
    imul rax,rdx
    add rax,[g_ctx]
    mov r14,rax                             ; layer context store
    mov rbx,[g_state]                       ; ACT_QSA_* scratch
    mov rbp,[pf_bo]
    mov r12d,r12d
    ; c. k_qsa_iprep over ALL r12d rows -> ACT_QSA_IQ[0..r12d-1] + IK + IP.
    ; When (pos0 & 3) == 0 (always true for PF_C=512 prefill chunks), every 4-cell pooled block lies
    ; within one 8-row WG's LDS, so ONE multi-WG launch (ceil(r12d/8) WGs) processes all rows at once!
    test r13d,3
    jnz .iprep_seq
    call pf_maybe_sync
    PF_KA r9
    lea rdx,[rbp+PFA_IQK]
    mov [r9+KA_IP_IQK],rdx
    lea rdx,[rbx+ACT_QSA_IQ]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,[g_ctx_ik_off]
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r13d
    mov [r9+KA_IP_NROWS],r12d
    lea edx,[r12d+7]
    shr edx,3
    shl edx,8                               ; ceil(r12d / 8) * 256 threads
    ENQM KSLOT_QSA_IPREP, 256, 4096, 1
    jmp .iprep_done
.iprep_seq:
    ; Fallback when pos0 is not 4-aligned: sequential 8-row WGs so cross-WG IK->IP sees prior IK
    xor r10d,r10d
    mov [rsp+8],r10d
.iprep_seq_lp:
    mov r10d,[rsp+8]
    mov eax,r12d
    sub eax,r10d
    jbe .iprep_done
    mov ecx,8
    cmp eax,ecx
    cmova eax,ecx
    mov [rsp+12],eax
    call pf_maybe_sync
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    PF_KA r9
    mov eax,r10d
    imul eax,eax,PFS_IQK
    lea rdx,[rbp+PFA_IQK+rax]
    mov [r9+KA_IP_IQK],rdx
    mov eax,r10d
    shl eax,11                              ; * ACT_QSA_IQ_STRIDE (2048)
    lea rdx,[rbx+ACT_QSA_IQ+rax]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,[g_ctx_ik_off]
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r11d
    mov eax,[rsp+12]
    mov [r9+KA_IP_NROWS],eax
    mov edx,256
    ENQM KSLOT_QSA_IPREP, 256, 4096, 1
    mov eax,[rsp+12]
    add [rsp+8],eax
    jmp .iprep_seq_lp
.iprep_done:
    cmp dword [rsp],0
    je .done
    xor r10d,r10d                           ; first row of the group (steps of QSA_B_MAX = 64)
    mov [rsp+8],r10d
.grp:
    mov r10d,[rsp+8]
    mov eax,r12d
    sub eax,r10d
    jbe .run_attn_pf
    mov ecx,QSA_B_MAX
    cmp eax,ecx
    cmova eax,ecx
    mov [rsp+12],eax                        ; nr
    call pf_maybe_sync
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    mov eax,[rsp+12]
    lea eax,[r11d+eax]
    shr eax,2                               ; nv_max
    cmp eax,QSA_DENSE_NV
%ifdef PF_QSA_SPLITK
    jbe .splitk_attn
%else
    jbe .next
%endif
    ; d. scores + top-k (some row of the group is sparse) -> write sel into ACT_QSA_SEL[r10..r10+nr-1]
    push rax
    PF_KA r9
    pop rax
    mov ecx,[rsp+8]
    shl ecx,11                              ; r10 * ACT_QSA_IQ_STRIDE (2048)
    lea rdx,[rbx+ACT_QSA_IQ+rcx]
    mov [r9+KA_SC_IQ],rdx
    mov rdx,[g_ctx_ip_off]
    add rdx,r14
    mov [r9+KA_SC_IP],rdx
    mov rdx,[g_ctx_scores_off]
    add rdx,[g_ctx]
    mov [r9+KA_SC_SCORES],rdx
    mov [r9+KA_SC_POS0],r11d
    mov ecx,[rsp+12]
    mov [r9+KA_SC_NROWS],ecx
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],eax
    lea edx,[rax+127]
    and edx,~127
    ENQM KSLOT_QSA_SCORE, 128, 0, 1
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    PF_KA r9
    mov rdx,[g_ctx_scores_off]
    add rdx,[g_ctx]
    mov [r9+KA_TK_SCORES],rdx
    mov eax,r10d
    shl eax,12                              ; r10 * QSA_SEL_STRIDE (4096)
    lea rdx,[rbx+ACT_QSA_SEL+rax]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r11d
    mov ecx,[rsp+12]
    mov [r9+KA_TK_NROWS],ecx
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
    mov eax,[rsp+4]
    mov [r9+KA_TK_NCOLS],eax
    mov edx,ecx
    shl edx,10
    ENQM KSLOT_QSA_TOPK, 1024, 17920, 1
%ifdef PF_QSA_SPLITK
.splitk_attn:
    ; Row-major split-K gathered attention + combine per 64-row group (optimal on gfx1151 APU GTT/4KB pages:
    ; keeps both interleaved KV heads g=0,1 of 1..2 adjacent rows hot together in L2/MALL without TLB thrashing).
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    PF_KA r9
    mov eax,r10d
    shl eax,14                              ; r10 * PFS_ATTN_Q (16384)
    lea rdx,[rbp+PFA_ATTN_Q+rax]
    mov [r9+KA_AT_Q],rdx
    mov rdx,CTX_K_OFF
    add rdx,r14
    mov [r9+KA_AT_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_AT_V_CACHE],rdx
    mov eax,r10d
    shl eax,12                              ; r10 * QSA_SEL_STRIDE (4096)
    lea rdx,[rbx+ACT_QSA_SEL+rax]
    mov [r9+KA_AT_SEL],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_AT_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_AT_PART_ML],rdx
    mov [r9+KA_AT_POS0],r11d
    mov ecx,[rsp+12]
    mov [r9+KA_AT_NROWS],ecx
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0
    imul edx,ecx,(2*QSA_NCH*256)
    cmp dword [g_kv8],0
    jne .splitk_at_kv8
    ENQM KSLOT_QSA_ATTN, 256, 0, 1
    jmp .splitk_at_done
.splitk_at_kv8:
    ENQM KSLOT_QSA_ATTN_KV8, 256, 0, 1
.splitk_at_done:
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    PF_KA r9
    mov eax,r10d
    shl eax,14                              ; r10 * PFS_ATTN_OUT (= PFS_ATTN_GATE)
    lea rdx,[rbp+PFA_ATTN_OUT+rax]
    mov [r9+KA_CB_OUT],rdx
    lea rdx,[rbp+PFA_ATTN_GATE+rax]
    mov [r9+KA_CB_GATE],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_CB_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_CB_PART_ML],rdx
    mov [r9+KA_CB_POS0],r11d
    mov ecx,[rsp+12]
    mov [r9+KA_CB_NROWS],ecx
    imul edx,ecx,(16*32)
    ENQM KSLOT_QSA_COMBINE, 32, 0, 1
%endif
.next:
    mov eax,[rsp+12]
    add [rsp+8],eax
    jmp .grp
.run_attn_pf:
%ifndef PF_QSA_SPLITK
    ; ONE non-split-K KV-head-major launch for ALL r12d rows -> PFA_ATTN_OUT directly!
    ; Eliminates 2.77 GB/chunk part_o writes/reads + k_qsa_combine, keeps 33.5 MB KV head MALL-resident on R9700!
    PF_KA r9
    lea rdx,[rbp+PFA_ATTN_OUT]
    mov [r9+KA_APF_OUT],rdx
    lea rdx,[rbp+PFA_ATTN_Q]
    mov [r9+KA_APF_Q],rdx
    mov rdx,CTX_K_OFF
    add rdx,r14
    mov [r9+KA_APF_K_CACHE],rdx
    mov rdx,[g_ctx_v_off]
    add rdx,r14
    mov [r9+KA_APF_V_CACHE],rdx
    lea rdx,[rbp+PFA_ATTN_GATE]
    mov [r9+KA_APF_GATE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_APF_SEL],rdx
    mov [r9+KA_APF_POS0],r13d
    mov [r9+KA_APF_NROWS],r12d
    mov dword [r9+KA_APF_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_APF_SCALE+4],0
    cmp dword [g_wmma_i8],1
    je .run_attn_pf_i8
    cmp dword [g_kv8],0
    jne .run_attn_pf_kv8
    mov edx,r12d
    shl edx,9                               ; r12d * 2 * 256
    ENQM KSLOT_QSA_ATTN_PF, 256, 0, 1
    jmp .done
.run_attn_pf_kv8:
    lea edx,[r12d+1]
    shr edx,1
    shl edx,8                               ; ceil(nrows/2) * 2 * 128
    ENQP PFK_QSA_F16_KV8, 128, 14352, 1
    jmp .done
.run_attn_pf_i8:
    lea edx,[r12d+1]
    shr edx,1
    shl edx,8                               ; ceil(nrows/2) * 2 * 128
    cmp dword [g_kv8],0
    jne .run_attn_pf_i8_kv8
    ENQM KSLOT_QSA_ATTN_PF_I8, 128, 14352, 1
    jmp .done
.run_attn_pf_i8_kv8:
    ENQM KSLOT_QSA_ATTN_PF_I8_KV8, 128, 14352, 1
%endif
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_seq:
    mov rdi,0xE044
    jmp pf_fatal

; pf_qsa_index_gemv: indexer GEMV (BF16 [640 x 2048], Q4Layer.idx_qk) on PFA_CUR rows -> PFA_IQK rows,
; parallel with the Q/K/V GEMVs (r15 = layer, r12d rows)
pf_qsa_index_gemv:
%ifndef PF_GEMV_FALLBACK
    ; pf_gemm bf16 indexer writes directly into [rows][640] PFA_IQK (ldy = 2560 B; q at +0, k at +2048)
    ; Keep exact BF16_INDEXER under g_wmma_i8=1 to avoid sparse top-512 block flips (see PR #172)
    mov rcx,[r15+Q4Layer.idx_qk]
    add rcx,(512 * Q4_N_EMBD * 2)           ; BF16 rows 512..639 = index_k_proj
    lea r8,[rbx+PFA_CUR]
    lea r10,[rbx+PFA_IQK]
    lea r11,[rbx+PFA_IQK+2048]
    PGSET r8, [r15+Q4Layer.idx_qk], r10, rcx, r11
    PGGO PFK_G_INDEXER, BF16_INDEXER, 0     ; parallel with the q/k/v GEMM
    ret
%endif
    lea rax,[rbx+PFA_IQK]
    mov [pfg_y],rax
    mov rax,[r15+Q4Layer.idx_qk]
    mov [pfg_w],rax
    lea rax,[rbx+PFA_CUR]
    mov [pfg_x],rax
    mov dword [pfg_m],QSA_IDX_ROWS
    mov dword [pfg_k],Q4_N_EMBD
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_IQK
    mov dword [pfg_xs],PFS_CUR
    mov dword [pfg_wt],PF_WT_BF16
    mov dword [pfg_bar],0
    jmp pf_dense
%endif

%ifndef PF_GEMV_FALLBACK
; ----------------------------------------------------------------------------
; pf_pg_dense(rdi = PFK_* entry, esi = grid in workgroups, edx = barrier): one pf_gemm dense launch with
; X = pg_x, C = pg_c, (W_i, Y_i) = pg_w / pg_y (unused segments are ignored by the kernel). Block 128.
; ----------------------------------------------------------------------------
pf_pg_dense:
    PF_KA r9
    mov rax,[pg_x]
    mov [r9+0x00],rax
    mov eax,[pg_c]
    mov [r9+0x08],eax
    mov dword [r9+0x0C],0
%assign _i 0
%rep 3
    mov rax,[pg_w + _i*8]
    mov [r9+0x10 + _i*16],rax
    mov rax,[pg_y + _i*8]
    mov [r9+0x18 + _i*16],rax
%assign _i (_i + 1)
%endrep
    mov rdi,[pf_kva + rdi]
    mov eax,esi
    shl eax,7                               ; workgroups * 128 threads
    mov r8d,edx
    mov rsi,r9
    mov edx,eax
    mov ecx,128
    mov r9d,r8d
    xor r8d,r8d                             ; LDS from the descriptor
    jmp pf_enq
%endif

; pf_rowcopy(rdi = dst, rsi = src, edx = dst_stride, ecx = src_stride, r8d = n16, r10d = barrier), rows r12d
; (also in PF_GEMV_FALLBACK builds: the DFlash2 tap capture of qwen4_prefill_chunk uses it)
pf_rowcopy:
    PF_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx
    mov [r9+0x14],ecx
    mov [r9+0x18],r8d
    GRID_ROWS 256
    mov rdi,[pf_kva + PFK_ROWCOPY]
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,r10d
    jmp pf_enq

%ifndef PF_GEMV_FALLBACK
; pf_gemm MoE kernel entry by GGML type: eax = type, ecx = 0 gate/up, 1 down -> edi = PFK entry
pf_pg_moe_kernel:
    test ecx,ecx
    jnz .dn
    mov edi,PFK_G_GU_Q4K
    cmp eax,GGML_TYPE_Q4_K
    je .ok
    mov edi,PFK_G_GU_Q5K
    cmp eax,GGML_TYPE_Q5_K
    je .ok
    mov edi,PFK_G_GU_IQ4XS
    cmp eax,GGML_TYPE_IQ4_XS
    je .ok
    jmp .bad
.dn:
    mov edi,PFK_G_DN_Q5K
    cmp eax,GGML_TYPE_Q5_K
    je .ok
    mov edi,PFK_G_DN_Q6K
    cmp eax,GGML_TYPE_Q6_K
    je .ok
.bad:
    mov rdi,0xE047
    jmp pf_fatal
.ok:
    ret
%endif

; ----------------------------------------------------------------------------
; pf_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = wtype (Q8_0 trunk, Q5_K blk.40)), rows r12d
; PFA_RES_HC rows -> PFA_CUR and PFA_CUR_Q8 rows (main.asm run_hc_mix, n rows)
; ----------------------------------------------------------------------------
pf_hc_mix:
    push rbx
    push r13
    push r14
    push r15
    mov rbx,[pf_bo]
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    push rdi
    call pf_maybe_sync
    pop rdi
    PF_KA r9
    lea rdx,[rbx+PFA_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],rdi
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+PFA_XN_Q8]
    mov [r9+0x20],rdx
    GRID_ROWS (4*256)
    ENQM KSLOT_HC_NORM, 256, 1024, 1
    jmp pf_hc_mix_body

; pf_hc_mix_after_norm(rsi = down_w, rdx = up_w, ecx = wtype): PFA_XN + PFA_XN_Q8 already computed by KSLOT_HC_COMB_NORM!
pf_hc_mix_after_norm:
    push rbx
    push r13
    push r14
    push r15
    mov rbx,[pf_bo]
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    call pf_maybe_sync
pf_hc_mix_body:
    ; down + inject (260 x 8192)
%ifdef PF_GEMV_FALLBACK
    lea rax,[rbx+PFA_LO_INJ]
    mov [pfg_y],rax
    mov [pfg_w],r13
    lea rax,[rbx+PFA_XN_Q8]
    mov [pfg_x],rax
    mov dword [pfg_m],260
    mov dword [pfg_k],Q4_HC_DIM
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_LO_INJ
    mov dword [pfg_xs],PFS_XN_Q8
    mov [pfg_wt],r15d
    mov dword [pfg_bar],1
    call pf_dense
%else
    ; pf_gemm hc_dn writes directly into [rows][260] with ldy = 2048 B (PFA_LO_INJ)
    lea rcx,[rbx+PFA_LO_INJ]
    lea rdx,[rbx+PFA_XN_Q8]
    PGSET rdx, r13, rcx
    cmp r15d,PF_WT_Q8_0
    jne .dn_mtp
    PGGO PFK_G_HC_DN, HC_DN, 1
    jmp .dn_done
.dn_mtp:
    PGGO PFK_G_MTP_HC_DN, MTP_HC_DN, 1
.dn_done:
%endif
    PF_KA r9
    lea rdx,[rbx+PFA_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    GRID_ROWS 256
    ENQM KSLOT_SCALE_SILU, 256, 0, 1
    ; up (8192 x 256)
%ifdef PF_GEMV_FALLBACK
    lea rax,[rbx+PFA_HC_GATE]
    mov [pfg_y],rax
    mov [pfg_w],r14
    lea rax,[rbx+PFA_LO_Q8]
    mov [pfg_x],rax
    mov dword [pfg_m],Q4_HC_DIM
    mov dword [pfg_k],Q4_HC_LR
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_HC_GATE
    mov dword [pfg_xs],PFS_LO_Q8
    mov [pfg_wt],r15d
    mov dword [pfg_bar],1
    call pf_dense
%else
    lea rcx,[rbx+PFA_HC_GATE]
    lea rdx,[rbx+PFA_LO_Q8]
    PGSET rdx, r14, rcx
    cmp r15d,PF_WT_Q8_0
    jne .up_mtp
    PGGO PFK_G_HC_UP, HC_UP, 1
    jmp .up_done
.up_mtp:
    PGGO PFK_G_MTP_HC_UP, MTP_HC_UP, 1
.up_done:
%endif
    PF_KA r9
    lea rdx,[rbx+PFA_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+PFA_CUR_Q8]
    mov [r9+0x18],rdx
    GRID_ROWS Q4_N_EMBD
    ENQM KSLOT_HC_PRE_MIX, 256, 0, 1
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

; Dense GEMM over the chunk rows from PF BO offsets: DENSE y_off, w_operand, x_off, M, K, ys, xs, wt, bar
%macro DENSE 9
    lea rax,[rbx+(%1)]
    mov [pfg_y],rax
    mov rax,%2
    mov [pfg_w],rax
    lea rax,[rbx+(%3)]
    mov [pfg_x],rax
    mov dword [pfg_m],(%4)
    mov dword [pfg_k],(%5)
    mov [pfg_rows],r12d
    mov dword [pfg_ys],(%6)
    mov dword [pfg_xs],(%7)
    mov dword [pfg_wt],(%8)
    mov dword [pfg_bar],(%9)
    call pf_dense
%endmacro

; HC combine over rows: res_hc += (block_out [+ sigmoid(gate) shexp]) * 2 sigmoid(inject / 4)
%macro HC_COMBINE 2                     ; block_out offset, with_shexp
    PF_KA r9
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+(%1)]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_LO_INJ+1024]
    mov [r9+0x10],rdx
  %if %2
    lea rdx,[rbx+PFA_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+PFA_SHEXP_GATE]
    mov [r9+0x20],rdx
  %else
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
  %endif
    GRID_ROWS Q4_HC_DIM
    ENQM KSLOT_HC_COMBINE, 256, 0, 1
%endmacro

; Fused HC combine + next RMSNorm + Q8_1 (1-barrier k_hc_comb_norm, kills 78x 16 MB roundtrips!)
%macro HC_COMB_NORM 3                   ; block_out offset, with_shexp, next_norm_w operand
    PF_KA r9
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+(%1)]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_LO_INJ+1024]
    mov [r9+0x10],rdx
  %if %2
    lea rdx,[rbx+PFA_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+PFA_SHEXP_GATE]
    mov [r9+0x20],rdx
  %else
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
  %endif
    mov rdx,%3
    mov [r9+0x28],rdx
    lea rdx,[rbx+PFA_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+PFA_XN_Q8]
    mov [r9+0x38],rdx
    GRID_ROWS (4*256)
    ENQM KSLOT_HC_COMB_NORM, 256, 1024, 1
%endmacro

; ============================================================================
; qwen4_prefill_chunk(rdi = &tok_hist[0], esi = n, edx = pos0, ecx = n_prompt) -> eax
; ============================================================================
qwen4_prefill_chunk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [pf_tok],rdi
    mov [pf_n],esi
    mov [pf_pos0],edx
    mov [pf_nprompt],ecx
    test esi,esi
    jz .bad
    cmp esi,PF_C
    ja .bad
    lea eax,[rdx+rsi]
    cmp eax,ecx
    ja .bad
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    mov dword [pf_ndisp],0
    cmp dword [pf_inited],0
    jne .inited
    call pf_init
.inited:
    mov r12d,[pf_n]
    mov r13d,[pf_pos0]
    mov rbx,[pf_bo]
    ; MTP rows: every row has a next token except the prompt's last position
    lea eax,[r13d+r12d]
    xor ecx,ecx
    cmp eax,[pf_nprompt]
    sete cl
    mov [pf_final],ecx
    mov eax,r12d
    sub eax,ecx
    mov [pf_m],eax
    ; DFlash2 tail window: capture 5 trunk taps if g_df_enabled && pos0 + n > max(0, n_prompt - 2048)
    mov dword [pf_df_active],0
    cmp dword [g_df_enabled],0
    je .df_chk_done
    mov eax,[pf_nprompt]
    sub eax,2048
    jns .df_wstart_ok
    xor eax,eax
.df_wstart_ok:
    lea ecx,[r13d+r12d]
    cmp ecx,eax
    jbe .df_chk_done
    mov dword [pf_df_active],1
.df_chk_done:

    ; 1. Host rows: embeddings (n rows + the next token for the MTP), PLE n-gram lookups
    xor r14d,r14d
.host_lp:
    mov rax,[pf_tok]
    lea ecx,[r13d+r14d]
    mov edi,[rax+rcx*4]
    mov rsi,r14
    shl rsi,13
    add rsi,[pf_host]
    add rsi,PFH_EMB
    call qwen4_embed_token
    mov rdi,[pf_tok]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,[pf_host]
    add rdx,PFH_PLE
    call qwen4_ple_lookup
    inc r14d
    cmp r14d,r12d
    jb .host_lp
    cmp dword [pf_final],0
    jne .host_done
    mov rax,[pf_tok]
    lea ecx,[r13d+r12d]
    mov edi,[rax+rcx*4]
    mov rsi,r12
    shl rsi,13
    add rsi,[pf_host]
    add rsi,PFH_EMB
    call qwen4_embed_token
.host_done:

    ; 2. res_hc[t][c] = emb[t] for c = 0..3 (k_init_hc, row-generic)
    PF_KA r9
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[pf_host]
    add rdx,PFH_EMB
    mov [r9+0x08],rdx
    GRID_ROWS Q4_N_EMBD
    ENQM KSLOT_INIT_HC, 256, 0, 2

    ; 3. 40 trunk layers
    xor r14d,r14d
    lea r15,[g_layers]
.layer_loop:
    call pf_maybe_sync
    cmp r14d,1
    jne .skip_ple
    call pf_ple_block
.skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,PF_WT_Q8_0
    cmp r14d,2
    jae .pre_attn_fused
    call pf_hc_mix
    jmp .pre_attn_done
.pre_attn_fused:
    call pf_hc_mix_after_norm
.pre_attn_done:
    ; DFlash2 trunk tap capture at layers 20, 24, 28, 32, 36 (last <= 2048 prompt tokens only!)
    cmp dword [pf_df_active],0
    je .no_df_tap
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .no_df_tap
    test eax,3
    jnz .no_df_tap
    shr eax,2                               ; col = 0..4
    shl rax,13                              ; col * 8192
    mov rdi,[g_pf_df_taps]
    add rdi,rax
    push rdi
    lea rsi,[rbx+PFA_CUR]
    mov edx,40960
    mov ecx,8192
    mov r8d,256                             ; first 4096 B (dims 0..1023; pf_rowcopy max n16 = 256)
    mov r10d,1
    call pf_rowcopy
    pop rdi
    add rdi,4096
    lea rsi,[rbx+PFA_CUR+4096]
    mov edx,40960
    mov ecx,8192
    mov r8d,256                             ; second 4096 B (dims 1024..2047) in parallel!
    xor r10d,r10d
    call pf_rowcopy
.no_df_tap:
    call pf_maybe_sync
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .full_attn

    ; === Gated DeltaNet ===
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_QKVZ, [r15+Q4Layer.attn_q], PFA_CUR_Q8, 12288, Q4_N_EMBD, PFS_QKVZ, PFS_CUR_Q8, PF_WT_Q4_0, 1
    DENSE PFA_BA, [r15+Q4Layer.attn_k], PFA_CUR_Q8, 64, Q4_N_EMBD, PFS_BA, PFS_CUR_Q8, PF_WT_Q8_0, 0
%else
    ; Split Q4_0 QKVZ (30,208 B LDS -> 2 WG/CU on R9700) + Q8_0 BA (28,160 B LDS) in parallel!
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_QKVZ]
    PGSET r8, [r15+Q4Layer.attn_q], r10
    PGGO PFK_G_GDN_IN, GDN_IN, 1
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_BA]
    PGSET r8, [r15+Q4Layer.attn_k], r10
    PGGO PFK_G_GDN_BA, GDN_BA, 0
%endif
    ; conv1d (k=4) + SiLU over the rows, then the conv-state carry
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    PF_KA r9
    lea rdx,[rbx+PFA_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],rax
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov [r9+0x20],r12d
    mov dword [r9+0x24],0
    GRID_ROWS 2048
    ENQP PFK_CONV_C, 256, 0, 1
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    PF_KA r9
    lea rdx,[rbx+PFA_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],rax
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov [r9+0x20],r12d
    mov dword [r9+0x24],1
    mov edx,2048
    ENQP PFK_CONV_C, 256, 0, 1
    ; delta rule over the rows (state in place in the active slot) + RMSNorm * sigmoid(z) -> Q8_1
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    add rax,[g_gdn_cur]
    PF_KA r9
    lea rdx,[rbx+PFA_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+PFA_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],rax
    mov rdx,[r15+Q4Layer.attn_q_norm]       ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]       ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov [r9+0x40],r12d
    push r9
    mov edx,(64*64)
    ENQP PFK_GDN_SCAN, 64, PF_GDN_LDS, 0    ; 64 WGs fill all 64 CUs, LDS 20,736 B; parallel with conv-state copy
    ; Epilogue: RMSNorm + ssm_norm * sigmoid(z) -> Q8_1 (reuses exact same kernarg!)
    pop rsi
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GDN_NORM_GATE_Q8
    GRID_ROWS (32*32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call pf_enq
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_BLOCK_OUT, [r15+Q4Layer.attn_out], PFA_MIX_Q8, Q4_N_EMBD, Q4_SSM_VAL_DIM, PFS_BLOCK_OUT, PFS_MIX_Q8, PF_WT_Q4_0, 1
%else
    call pf_pg_out
%endif
    jmp .after_mixer

.full_attn:
    ; === Full attention ===
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_QFULL, [r15+Q4Layer.attn_q], PFA_CUR_Q8, 8192, Q4_N_EMBD, PFS_QFULL, PFS_CUR_Q8, PF_WT_Q4_0, 1
    DENSE PFA_ATTN_K, [r15+Q4Layer.attn_k], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_K, PFS_CUR_Q8, PF_WT_Q4_0, 0
    DENSE PFA_ATTN_V, [r15+Q4Layer.attn_v], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_V, PFS_CUR_Q8, PF_WT_Q4_0, 0
%else
    mov edi,PFK_G_QSA_IN
    mov esi,PGGRID(QSA_IN)
    call pf_pg_qkv
%endif
%ifdef PF_QSA
    call pf_qsa_index_gemv
%endif
    call pf_qk_rope
    call pf_attn
    PF_KA r9
    lea rdx,[rbx+PFA_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_ATTN_OUT]
    mov [r9+0x08],rdx
    mov edx,r12d
    shl edx,12
    mov [r9+0x10],edx
    ENQM KSLOT_QUANT_Q8_1, 32, 0, 1
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_BLOCK_OUT, [r15+Q4Layer.attn_out], PFA_MIX_Q8, Q4_N_EMBD, 4096, PFS_BLOCK_OUT, PFS_MIX_Q8, PF_WT_Q4_0, 1
%else
    call pf_pg_out
%endif

.after_mixer:
    HC_COMB_NORM PFA_BLOCK_OUT, 0, [r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,PF_WT_Q8_0
    call pf_hc_mix_after_norm
    call pf_ffn_block

    add r15,Q4Layer_size
    inc r14d
    call kfd_kick                           ; let the GPU run this layer while the next is queued
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    ; 4. Last chunk: post-L39 h of the last token -> ACT_RES_HC (LM head input) and ACT_H_MTP
    cmp dword [pf_final],0
    je .no_copy
    mov rax,r12
    dec rax
    shl rax,15
    lea rsi,[rbx+PFA_RES_HC+rax]
    call pf_copy_last_hidden
.no_copy:
    ; 5. blk.40 MTP KV for the rows that have a next token
    ;    Skipped when DFlash2 is active and MTP cannot run (non-CB, or single-slot CB MAX_SLOTS==1).
    cmp dword [pf_m],0
    je .no_mtp
%ifndef SERVE_CB
    cmp dword [g_df_enabled],0
    jne .no_mtp
%elif Q4_MAX_SLOTS == 1
    cmp dword [g_df_enabled],0
    jne .no_mtp
%endif
    call pf_mtp_block
.no_mtp:
    ; 6. Last chunk: output HC mix + LM head + argmax for the last token (main.asm B=1 tail)
    xor eax,eax
    cmp dword [pf_final],0
    je .sync
    call pf_lm_tail
.sync:
    call pf_sync
    xor r15d,r15d
    cmp dword [pf_final],0
    je .no_argmax
    mov rax,[g_arena]
    mov r15d,[rax+KSLOT_HOST_ARGMAX]
.no_argmax:
    ; 7. DFlash2 absorb: project & store captured trunk taps for tail window [max(0, n_prompt-2048) .. pos0+n-1]
    cmp dword [pf_df_active],0
    je .ret_r15
    mov eax,[pf_nprompt]
    sub eax,2048
    jns .abs_ws_ok
    xor eax,eax
.abs_ws_ok:
    sub eax,r13d                            ; start offset t in chunk
    jns .abs_t_ok
    xor eax,eax
.abs_t_ok:
    mov r14d,eax                            ; r14d = t (0 .. r12d-1)
.abs_lp:
    cmp r14d,r12d
    jae .ret_r15
    mov esi,r12d
    sub esi,r14d
    cmp esi,8
    jbe .abs_cnt_ok
    mov esi,8
.abs_cnt_ok:
    lea edi,[r13d+r14d]                     ; pos0 + t
    imul rdx,r14,40960
    add rdx,[g_pf_df_taps]                  ; taps VA for row t
    add r14d,esi
    call df_absorb_from
    jmp .abs_lp
.ret_r15:
    mov eax,r15d
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xE045
    jmp pf_fatal

; ----------------------------------------------------------------------------
; pf_qk_rope: Q/gate split + q/k RMSNorm + partial RoPE + K/V store for rows r12d at pos0 r13d
; (k_qk_norm_rope is row-generic: tgid = row*32 + wg, pos = pos0 + row). r15 = layer.
; ----------------------------------------------------------------------------
pf_qk_rope:
    mov eax,[r15+Q4Layer.state_idx]
    call pf_kv_base
    PF_KA r9
%ifdef PF_QSA
    ; k_qsa_qk_rope (accurate RoPE; the K/V the QSA decode reads), all rows in one launch
    mov [r9+KA_QR_K_CACHE],rax
    mov [r9+KA_QR_V_CACHE],rdx
    lea rdx,[rbx+PFA_ATTN_Q]
    mov [r9+KA_QR_Q_OUT],rdx
    lea rdx,[rbx+PFA_ATTN_GATE]
    mov [r9+KA_QR_GATE_OUT],rdx
    lea rdx,[rbx+PFA_QFULL]
    mov [r9+KA_QR_QFULL],rdx
    lea rdx,[rbx+PFA_ATTN_K]
    mov [r9+KA_QR_K_IN],rdx
    lea rdx,[rbx+PFA_ATTN_V]
    mov [r9+KA_QR_V_IN],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+KA_QR_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+KA_QR_K_NORM],rdx
    mov [r9+KA_QR_POS0],r13d
    mov [r9+KA_QR_NROWS],r12d
    GRID_ROWS (18*32)
    cmp dword [g_kv8],0
    jne .pf_qr_kv8
    ENQM KSLOT_QSA_QK_ROPE, 32, 0, 1
    ret
.pf_qr_kv8:
    ENQM KSLOT_QSA_QK_ROPE_KV8, 32, 0, 1
    ret
%endif
    mov [r9+0x28],rax
    mov [r9+0x30],rdx
    lea rdx,[rbx+PFA_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+PFA_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+PFA_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    GRID_ROWS (32*256)
    ENQM KSLOT_QK_NORM_ROPE, 256, 1024, 1
    ret

; ----------------------------------------------------------------------------
; pf_ple_block: layer-1 PLE / Engram over the rows (main.asm qwen4_forward_token, il == 1)
; ----------------------------------------------------------------------------
pf_ple_block:
    ; Stage host PLE rows from uncached GTT (pf_host) into VRAM (PFA_QKVZ, dead at layer 1 entry)
    ; once so the 2,560-WG BF16 PLE GEMM reads L2-cached VRAM instead of 160x uncached PCIe GTT!
    PF_KA r9
    lea rdx,[rbx+PFA_QKVZ]
    mov [r9+0x00],rdx
    mov rdx,[pf_host]
    add rdx,PFH_PLE
    mov [r9+0x08],rdx
    mov eax,r12d
    shl eax,11                              ; r12d * Q4_N_EMBD dwords
    mov [r9+0x10],eax
    GRID_ROWS (Q4_N_EMBD / 4)
    ENQM KSLOT_COPY_F32, 256, 0, 1
%ifdef PF_GEMV_FALLBACK
    ; key = W_key (BF16 8192 x 2048) @ ple rows, val = W_val (BF16 2048 x 2048) @ ple rows
    lea rax,[rbx+PFA_PLE_KEY]
    mov [pfg_y],rax
    mov rax,[g_ple_key]
    mov [pfg_w],rax
    lea rax,[rbx+PFA_QKVZ]
    mov [pfg_x],rax
    mov dword [pfg_m],Q4_HC_DIM
    mov dword [pfg_k],Q4_N_EMBD
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_PLE_KEY
    mov dword [pfg_xs],8192
    mov dword [pfg_wt],PF_WT_BF16
    mov dword [pfg_bar],1
    call pf_dense
    lea rax,[rbx+PFA_PLE_VAL]
    mov [pfg_y],rax
    mov rax,[g_ple_val]
    mov [pfg_w],rax
    lea rax,[rbx+PFA_QKVZ]
    mov [pfg_x],rax
    mov dword [pfg_m],Q4_N_EMBD
    mov dword [pfg_k],Q4_N_EMBD
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_PLE_VAL
    mov dword [pfg_xs],8192
    mov dword [pfg_wt],PF_WT_BF16
    mov dword [pfg_bar],0
    call pf_dense
%else
    ; key (BF16 8192 x 2048) and val (BF16 2048 x 2048) in one launch on the VRAM-staged f32 PLE rows
    ; Keep exact BF16_PLE under g_wmma_i8=1 to preserve PLE precision (see PR #172)
    lea r8,[rbx+PFA_QKVZ]
    lea r10,[rbx+PFA_PLE_KEY]
    lea r11,[rbx+PFA_PLE_VAL]
    PGSET r8, [g_ple_key], r10, [g_ple_val], r11
    PGGO PFK_G_PLE, BF16_PLE, 1
%endif
    call pf_maybe_sync
%macro PF_NORM 4                ; out_off, x_off, w_operand, barrier (4 groups of 2048 per row, no Q8)
    PF_KA r9
    lea rdx,[rbx+(%1)]
    mov [r9+0x00],rdx
    lea rdx,[rbx+(%2)]
    mov [r9+0x08],rdx
    mov rdx,%3
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    GRID_ROWS (4*256)
    ENQM KSLOT_HC_NORM, 256, 1024, (%4)
%endmacro
    PF_NORM PFA_XN, PFA_PLE_KEY, [g_ple_nk], 1
    PF_NORM PFA_HC_GATE, PFA_RES_HC, [g_ple_nq], 0
    PF_KA r9
    lea rdx,[rbx+PFA_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+PFA_PLE_VAL]
    mov [r9+0x18],rdx
    GRID_ROWS (4*256)
    ENQP PFK_PLE_GATE, 256, 32, 1
    PF_NORM PFA_PLE_NORMED, PFA_PLE_GATED, [g_ple_nc], 1
%assign _md 0
%rep 2
    PF_KA r9
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    mov [r9+0x28],r12d
    mov dword [r9+0x2C],_md
  %if _md == 0
    GRID_ROWS 2048
  %else
    mov edx,2048
  %endif
    ENQP PFK_PLE_CONV, 256, 0, 1
%assign _md (_md + 1)
%endrep
    ret

; ----------------------------------------------------------------------------
; pf_ffn_block: router + shared expert + routed experts + combine over the rows (r15 = layer)
; ----------------------------------------------------------------------------
pf_ffn_block:
%ifdef PF_GEMV_FALLBACK
    call pf_maybe_sync
    lea rax,[rbx+PFA_ROUTER]
    mov [pfg_y],rax
    mov rax,[r15+Q4Layer.ffn_gate_inp]
    mov [pfg_w],rax
    lea rax,[rbx+PFA_CUR]
    mov [pfg_x],rax
    mov dword [pfg_m],Q4_N_EXPERT
    mov dword [pfg_k],Q4_N_EMBD
    mov [pfg_rows],r12d
    mov dword [pfg_ys],PFS_ROUTER
    mov dword [pfg_xs],PFS_CUR
    mov dword [pfg_wt],PF_WT_BF16
    mov dword [pfg_bar],1
    call pf_dense
    DENSE PFA_SHEXP_G, [r15+Q4Layer.ffn_gate_shexp], PFA_CUR_Q8, Q4_N_FF_SHEXP, Q4_N_EMBD, PFS_SHEXP, PFS_CUR_Q8, PF_WT_Q4_0, 0
    DENSE PFA_SHEXP_U, [r15+Q4Layer.ffn_up_shexp], PFA_CUR_Q8, Q4_N_FF_SHEXP, Q4_N_EMBD, PFS_SHEXP, PFS_CUR_Q8, PF_WT_Q4_0, 0
    call pf_maybe_sync
    ; shared-expert gate input (F32 2048 dot per row)
    PF_KA r9
    lea rdx,[rbx+PFA_SHEXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_CUR]
    mov [r9+0x10],rdx
    GRID_ROWS 32
    ENQP PFK_ROWDOT, 32, 0, 0
    ; top-8 softmax per row
    PF_KA r9
    lea rdx,[rbx+PFA_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ROUTER]
    mov [r9+0x10],rdx
    GRID_ROWS 256
    ENQM KSLOT_MOE_ROUTER, 256, 3072, 1
    ; shared expert SwiGLU -> Q8_1 (rows x 512 contiguous)
    PF_KA r9
    lea rdx,[rbx+PFA_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_SHEXP_U]
    mov [r9+0x10],rdx
    mov edx,r12d
    shl edx,9
    mov [r9+0x18],edx
    lea rdx,[rbx+PFA_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    GRID_ROWS Q4_N_FF_SHEXP
    ENQM KSLOT_SWIGLU, 256, 0, 0
    ; routed experts (seam)
    mov ecx,r12d
    call pf_moe_experts
    DENSE PFA_SHEXP_OUT, [r15+Q4Layer.ffn_down_shexp], PFA_SHEXP_G_Q8, Q4_N_EMBD, Q4_N_FF_SHEXP, PFS_SHEXP_OUT, PFS_SHEXP_G_Q8, PF_WT_Q4_0, 1
%else
    call pf_maybe_sync
    ; router logits (BF16 256 x 2048 on f32 rows), shexp gate input dot, shexp gate/up + SwiGLU -> Q8_1
    ; Keep exact BF16_ROUTER under g_wmma_i8=1 to avoid expert routing flips (see PR #172)
    lea r8,[rbx+PFA_CUR]
    lea r10,[rbx+PFA_ROUTER]
    PGSET r8, [r15+Q4Layer.ffn_gate_inp], r10
    PGGO PFK_G_ROUTER, BF16_ROUTER, 1
    PF_KA r9
    lea rdx,[rbx+PFA_SHEXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_CUR]
    mov [r9+0x10],rdx
    GRID_ROWS 32
    ENQP PFK_ROWDOT, 32, 0, 0               ; (kept: k_hc_combine reads the gate at 16 B per row)
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_SHEXP_G_Q8]
    PGSET r8, [r15+Q4Layer.ffn_gate_shexp], r10, [r15+Q4Layer.ffn_up_shexp], r10
    PGGO PFK_G_SHEXP_GU, SHEXP_GU, 0
    ; top-8 softmax per row (Plasm's k_moe_router, grid rows x 256)
    PF_KA r9
    lea rdx,[rbx+PFA_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ROUTER]
    mov [r9+0x10],rdx
    GRID_ROWS 256
    ENQM KSLOT_MOE_ROUTER, 256, 3072, 1
    ; group the (token, expert) slots by expert
    PF_KA r9
    lea rdx,[rbx+PFA_TOPK_IDS]
    mov [r9+PGF(MOE_GROUP,TOPK_IDS)],rdx
    lea rdx,[rbx+PFA_TOPK_W]
    mov [r9+PGF(MOE_GROUP,TOPK_W)],rdx
    mov [r9+PGF(MOE_GROUP,C)],r12d
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_GROUP,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_TOK]
    mov [r9+PGF(MOE_GROUP,SLOT_TOK)],rdx
    lea rdx,[rbx+PFA_SLOT_W]
    mov [r9+PGF(MOE_GROUP,SLOT_W)],rdx
    lea rdx,[rbx+PFA_TOK_SLOT]
    mov [r9+PGF(MOE_GROUP,TOK_SLOT)],rdx
    mov edx,(PGGRID(MOE_GROUP) * PGF(MOE_GROUP,BLOCK))
    ENQP PFK_G_MOE_GROUP, PGF(MOE_GROUP,BLOCK), 0, 1
    ; routed experts gate/up + SwiGLU -> H (Q8_1 per slot)
    mov eax,[r15+Q4Layer.t_gate_exps]
    cmp eax,[r15+Q4Layer.t_up_exps]
    jne .e_types
    xor ecx,ecx
    call pf_pg_moe_kernel
    PF_KA r9
    lea rdx,[rbx+PFA_CUR_Q8]
    mov [r9+PGF(MOE_GU_Q4K,X)],rdx
    mov [r9+PGF(MOE_GU_Q4K,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+PGF(MOE_GU_Q4K,WGATE)],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+PGF(MOE_GU_Q4K,WUP)],rdx
    lea rdx,[rbx+PFA_H_MOE]
    mov [r9+PGF(MOE_GU_Q4K,H)],rdx
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_GU_Q4K,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_TOK]
    mov [r9+PGF(MOE_GU_Q4K,SLOT_TOK)],rdx
    mov edx,(PGGRID(MOE_GU_Q4K) * 128)
    mov rdi,[pf_kva + rdi]
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call pf_enq
    ; routed experts down, times the routing weight -> Ypair per slot
    mov eax,[r15+Q4Layer.t_down_exps]
    mov ecx,1
    call pf_pg_moe_kernel
    PF_KA r9
    lea rdx,[rbx+PFA_H_MOE]
    mov [r9+PGF(MOE_DN_Q5K,H)],rdx
    mov [r9+PGF(MOE_DN_Q5K,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+PGF(MOE_DN_Q5K,WDOWN)],rdx
    lea rdx,[rbx+PFA_YPAIR]
    mov [r9+PGF(MOE_DN_Q5K,YPAIR)],rdx
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_DN_Q5K,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_W]
    mov [r9+PGF(MOE_DN_Q5K,SLOT_W)],rdx
    mov edx,(PGGRID(MOE_DN_Q5K) * 128)
    mov rdi,[pf_kva + rdi]
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call pf_enq
    ; shared expert down (parallel with the routed down)
    lea r8,[rbx+PFA_SHEXP_G_Q8]
    lea r10,[rbx+PFA_SHEXP_OUT]
    PGSET r8, [r15+Q4Layer.ffn_down_shexp], r10
    PGGO PFK_G_SHEXP_DN, SHEXP_DN, 0
    ; sum of the 8 slots per token (in j order) -> MOE_OUT rows
    PF_KA r9
    lea rdx,[rbx+PFA_MOE_OUT]
    mov [r9+PFK_PF_GEMM_MOE_COMBINE_OUT],rdx
    lea rdx,[rbx+PFA_YPAIR]
    mov [r9+PFK_PF_GEMM_MOE_COMBINE_YPAIR],rdx
    lea rdx,[rbx+PFA_TOK_SLOT]
    mov [r9+PFK_PF_GEMM_MOE_COMBINE_TOK_SLOT],rdx
    GRID_ROWS PFK_PF_GEMM_MOE_COMBINE_BLOCK
    ENQP PFK_G_COMBINE, PFK_PF_GEMM_MOE_COMBINE_BLOCK, 0, 1
%endif
    test r14d,r14d
    jz .ffn_plain_comb
    cmp r14d,(Q4_N_LAYER - 1)
    je .ffn_plain_comb
    HC_COMB_NORM PFA_MOE_OUT, 1, [r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
    ret
.ffn_plain_comb:
    HC_COMBINE PFA_MOE_OUT, 1
    ret
%ifndef PF_GEMV_FALLBACK
.e_types:
    mov rdi,0xE048                          ; gate and up experts of different types
    jmp pf_fatal

; pf_pg_out: attn_out / ssm_out (Q4_0 2048 x 4096) on the MIX_Q8 rows -> BLOCK_OUT
pf_pg_out:
    lea r8,[rbx+PFA_MIX_Q8]
    lea r10,[rbx+PFA_BLOCK_OUT]
    PGSET r8, [r15+Q4Layer.attn_out], r10
    PGGO PFK_G_OUT, OUT, 1
    ret

; pf_pg_qkv(edi = PFK entry, esi = grid): q (8192), k (512), v (512) on the CUR_Q8 rows in one launch
pf_pg_qkv:
    push rdi
    push rsi
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_QFULL]
    lea r11,[rbx+PFA_ATTN_K]
    lea rcx,[rbx+PFA_ATTN_V]
    PGSET r8, [r15+Q4Layer.attn_q], r10, [r15+Q4Layer.attn_k], r11, [r15+Q4Layer.attn_v], rcx
    pop rsi
    pop rdi
    mov edx,1
    jmp pf_pg_dense
%endif

; ----------------------------------------------------------------------------
; pf_mtp_block: blk.40 K/V for positions pos0 .. pos0+m-1 (main.asm qwen4_mtp_step, do_lm_head = 0,
; reduced to what the KV needs: e/h norms, eh_proj, pre-attention HC mix, K/V GEMMs, k-norm + RoPE).
; Row i: e = enorm(emb(token pos0+i+1)), h = trunk res_hc of row i (still in PFA_RES_HC).
; ----------------------------------------------------------------------------
pf_mtp_block:
    push r12
    push r15
    mov r12d,[pf_m]
    lea r15,[g_layers + 40 * Q4Layer_size]
    call pf_maybe_sync
    ; e rows (host embeddings 1..m) -> Q8_1, h rows (4 groups) -> Q8_1
    PF_KA r9
    lea rdx,[rbx+PFA_DUMMY]
    mov [r9+0x00],rdx
    mov rdx,[pf_host]
    add rdx,(PFH_EMB + 8192)
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ENORM4]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+PFA_MTP_E_Q8]
    mov [r9+0x20],rdx
    GRID_ROWS 256
    ENQM KSLOT_HC_NORM, 256, 1024, 1
    PF_KA r9
    lea rdx,[rbx+PFA_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+PFA_MTP_H_Q8]
    mov [r9+0x20],rdx
    GRID_ROWS (4*256)
    ENQM KSLOT_HC_NORM, 256, 1024, 0
    PF_KA r9
    lea rdx,[rbx+PFA_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_MTP_H_Q8]
    mov [r9+0x10],rdx
    GRID_ROWS 1024
    ENQP PFK_MTP_PACK, 256, 0, 1
%ifdef PF_GEMV_FALLBACK
    ; eh_proj (Q5_K 2048 x 4096) on 4m rows -> res_hc rows (row (t, c) at t*32768 + c*8192)
    lea rax,[rbx+PFA_RES_HC]
    mov [pfg_y],rax
    mov rax,[g_mtp_eh_proj]
    mov [pfg_w],rax
    lea rax,[rbx+PFA_MTP_EH_Q8]
    mov [pfg_x],rax
    mov dword [pfg_m],Q4_N_EMBD
    mov dword [pfg_k],4096
    lea eax,[r12d*4]
    mov [pfg_rows],eax
    mov dword [pfg_ys],8192
    mov dword [pfg_xs],5120
    mov dword [pfg_wt],PF_WT_Q5_K
    mov dword [pfg_bar],1
    call pf_dense
%else
    ; eh_proj (Q5_K 2048 x 4096) on the 4m rows (t, c), in launches of <= PF_C rows -> res_hc rows
    push r13
    push r12
    lea r13d,[r12d*4]                       ; rows left
    xor r12d,r12d
.eh_lp:
    mov eax,r13d
    sub eax,r12d
    jbe .eh_done
    mov ecx,PF_C
    cmp eax,ecx
    cmova eax,ecx
    push rax
    call pf_maybe_sync
    pop rax
    mov ecx,r12d
    imul rdx,rcx,5120
    lea r8,[rbx+PFA_MTP_EH_Q8+rdx]
    imul rdx,rcx,8192
    lea r10,[rbx+PFA_RES_HC+rdx]
    add r12d,eax
    push r12
    mov r12d,eax                            ; C of this launch
    PGSET r8, [g_mtp_eh_proj], r10
    PGGO PFK_G_MTP_EH, MTP_EH, 1
    pop r12
    jmp .eh_lp
.eh_done:
    pop r12
    pop r13
%endif
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,PF_WT_Q5_K
    call pf_hc_mix
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_ATTN_K, [r15+Q4Layer.attn_k], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_K, PFS_CUR_Q8, PF_WT_Q5_K, 1
    DENSE PFA_ATTN_V, [r15+Q4Layer.attn_v], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_V, PFS_CUR_Q8, PF_WT_Q5_K, 0
%else
    mov edi,PFK_G_MTP_QSA_IN                ; q rows too (pf_gemm fuses q/k/v; the q output is not used)
    mov esi,PGGRID(MTP_QSA_IN)
    call pf_pg_qkv
%endif
%ifdef PF_QSA
    call pf_qsa_index_gemv                  ; blk.40 indexer keys (decode's MTP QSA reads them)
%endif
    ; the K/V kernel also runs its 16 q-head groups on PFA_QFULL (stale rows; outputs unused)
    call pf_qk_rope
%ifdef PF_QSA
    xor ecx,ecx
    call pf_qsa_groups                      ; IK/IP of the MTP positions, no attention
%endif
    pop r15
    pop r12
    ret

pf_copy_last_hidden:
    mov rdi,[g_state]
%assign _d 0
%rep 2
    PF_KA r9
  %if _d == 0
    lea rdx,[rdi+ACT_RES_HC]
  %else
    lea rdx,[rdi+ACT_H_MTP]
  %endif
    mov [r9+0x00],rdx
    mov [r9+0x08],rsi
    mov dword [r9+0x10],Q4_HC_DIM
    push rdi
    push rsi
    mov edx,(Q4_HC_DIM / 4)
    ENQM KSLOT_COPY_F32, 256, 0, (1 - _d)
    pop rsi
    pop rdi
%assign _d (_d + 1)
%endrep
    ret

%ifdef CB_PREFIX_CACHE
global qwen4_prefill_head
qwen4_prefill_head:
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    mov dword [pf_ndisp],0
    call pf_copy_last_hidden
    call pf_lm_tail
    call pf_sync
    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]
    ret
%endif

; ----------------------------------------------------------------------------
; pf_lm_tail: output HC mix + LM head + 2-stage argmax for ACT_RES_HC (main.asm:1193-1235, B=1)
; ----------------------------------------------------------------------------
pf_lm_tail:
    push rbx
    mov rbx,[g_state]
    call pf_maybe_sync
    PF_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_out_hc_norm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    mov edx,(4*256)
    ENQM KSLOT_HC_NORM, 256, 1024, 1
    PF_KA r9
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x00],rdx
    mov rdx,[g_out_hc_down]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],256
    mov dword [r9+0x1C],Q4_HC_DIM
    mov edx,(256*16)
    ENQM KSLOT_GEMV_Q8, 32, 0, 1
    PF_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    mov edx,256
    ENQM KSLOT_SCALE_SILU, 256, 0, 1
    PF_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    mov rdx,[g_out_hc_up]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_HC_DIM
    mov dword [r9+0x1C],Q4_HC_LR
    mov edx,(Q4_HC_DIM*16)
    ENQM KSLOT_GEMV_Q8, 32, 0, 1
    PF_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov edx,Q4_N_EMBD
    ENQM KSLOT_HC_PRE_MIX, 256, 0, 1
    PF_KA r9
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],Q4_N_EMBD
    mov edx,(Q4_N_VOCAB*8)
    ENQM KSLOT_GEMV_Q4_0, 32, 0, 1
%ifdef QSA_CTX
    cmp dword [g_samp_active],0
    je .lm_greedy
    mov rax,[g_arena]
    PF_KA r9
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_SAMP_BUF]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_VOCAB
    mov dword [r9+0x14],1
    mov qword [r9+0x18],0
    mov edx,1024
    ENQM KSLOT_QSA_SAMP_TOPK, 1024, 17920, 1
    pop rbx
    ret
.lm_greedy:
%endif
    PF_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov edx,(256*256)
    ENQM KSLOT_ARGMAX_S1, 256, 2048, 1
    mov rax,[g_arena]
    PF_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov edx,256
    ENQM KSLOT_ARGMAX_S2, 256, 2048, 1
    pop rbx
    ret
