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
;   Other chunks write the host rows (embeddings, PLE) of the next chunk, as main.asm calls it, into the
;   other half of the host BO while the GPU runs this one; the next call uses them if pos0/n match.
;
; State after the call is exactly what decode reads: GDN state, GDN conv state and PLE history are
; updated in place in the active slot (g_gdn_cur, g_conv_cur, g_ple_cur, as qwen4_forward_token
; does), the trunk and MTP KV caches hold positions 0 .. pos0+n-1 (MTP: 0 .. pos0+n-2 at the end).
;
; Per-op order per layer = qwen4_forward_token (main.asm:701-1247), on n rows:
;   [il == 1: PLE key/val GEMMs, norms, gate, norm, dilated conv + residual]
;   HC mix (norm, down 260, scale-silu, up, pre-mix; pf_gemm build: pf_hc_cn, hc_dn, pf_hc_silu, hc_upmix) ->
;   GDN: QKVZ + BA GEMMs, conv4+SiLU + delta rule + norm + gate + Q8_1 (pf_gdn_scan), conv state (pf_conv_c),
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
%if PFS_QSA_SC != QSA_NPOOL_CAP * 4 || PFS_QSA_SEL != QSA_SEL_STRIDE || PFS_QSA_IQ != ACT_QSA_IQ_STRIDE
%error "prefill QSA scratch strides differ from qwen4_ctx.inc"
%endif
%define KA_FA_OUT       KA_AT_PART_O    ; pf_qsa_fattn: k_qsa_attn's kernarg with out / gate for part_o / part_ml
%define KA_FA_GATE      KA_AT_PART_ML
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
%if PGF(GDN_IN,Y1) != 0x28 || PGF(BF16_PLE,Y1) != 0x28 || PGF(BF16_INDEXER,Y1) != 0x28 || PGF(SHEXP_GU,W1) != 0x20
%error "pf_abi.inc dense kernarg layout changed"
%endif
%if PGF(H16_SHEXP_GU,W1) != 0x20 || PGF(H16A_SHEXP_DN,Y0) != 0x18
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
extern g_ctx
%endif

global qwen4_prefill_chunk

section .rodata
pf_m_fail:      db 'QWEN4-PREFILL FAIL code=0x',0
pf_m_nl:        db 10,0

%macro PF_INCBIN 2
align 256
%1:
    incbin %2
%1_end:
%endmacro
%ifdef PF_H16                          ; f16 QKVZ rows (pf_gemm_h16o_gdn_in -> pf_gdn_scan_h, pf_conv_c mode 2)
PF_INCBIN pfb_gdn_scan,   "build/pf_gdn_scan_h.bin"
%else
PF_INCBIN pfb_gdn_scan,   "build/pf_gdn_scan.bin"
%endif
PF_INCBIN pfb_conv_c,     "build/pf_conv_c.bin"
PF_INCBIN pfb_ple_gate,   "build/pf_misc_ple_gate.bin"
PF_INCBIN pfb_ple_conv,   "build/pf_misc_ple_conv.bin"
PF_INCBIN pfb_attn_dense, "build/pf_misc_attn_dense.bin"
PF_INCBIN pfb_rowdot,     "build/pf_misc_rowdot.bin"
PF_INCBIN pfb_mtp_pack,   "build/pf_misc_mtp_pack.bin"
PF_INCBIN pfb_rowcopy,    "build/pf_misc_rowcopy.bin"
PF_INCBIN pfb_qsa_fattn,  "build/pf_qsa_fattn.bin"
PF_INCBIN pfb_hc_cn,      "build/pf_hc_cn.bin"
PF_INCBIN pfb_hc_silu,    "build/pf_hc_silu.bin"
PF_INCBIN pfb_moe_topk,   "build/pf_moe_topk.bin"
PF_INCBIN pfb_moe_group,  "build/pf_moe_group.bin"
%ifndef PF_GEMV_FALLBACK
%defstr PF_C_STR PF_C
%macro PF_INCBIN_PG 2               ; label, kernel name without _c<PF_C>
  %strcat %%f "build/", %2, "_c", PF_C_STR, ".bin"
  PF_INCBIN %1, %%f
%endmacro
%ifdef PF_H16                          ; dense f16 GEMMs (gdn_in's Q8_0 beta/alpha rows: pf_gemm_ba)
PF_INCBIN_PG pfb_g_gdn_in,    "pf_gemm_h16o_gdn_in"
PF_INCBIN_PG pfb_g_qsa_in,    "pf_gemm_h16_qsa_in"
PF_INCBIN_PG pfb_g_out,       "pf_gemm_h16_out"
%else
PF_INCBIN_PG pfb_g_gdn_in,    "pf_gemm_gdn_in"
PF_INCBIN_PG pfb_g_qsa_in,    "pf_gemm_qsa_in"
PF_INCBIN_PG pfb_g_out,       "pf_gemm_out"
%endif
PF_INCBIN_PG pfb_g_hc_dn,     "pf_gemm_hc_dn"
PF_INCBIN_PG pfb_g_hc_up,     "pf_gemm_hc_up"
%ifdef PF_H16                          ; shared expert on f16: gate/up + SwiGLU -> H f16, down from H
PF_INCBIN_PG pfb_g_shexp_gu,  "pf_gemm_h16_shexp_gu"
PF_INCBIN_PG pfb_g_shexp_dn,  "pf_gemm_h16a_shexp_dn"
%else
PF_INCBIN_PG pfb_g_shexp_gu,  "pf_gemm_shexp_gu"
PF_INCBIN_PG pfb_g_shexp_dn,  "pf_gemm_shexp_dn"
%endif
PF_INCBIN_PG pfb_g_router,    "pf_gemm_bf16_router"
PF_INCBIN_PG pfb_g_ple,       "pf_gemm_bf16_ple"
PF_INCBIN_PG pfb_g_indexer,   "pf_gemm_bf16_indexer"
PF_INCBIN_PG pfb_g_moe_group, "pf_gemm_moe_group"
PF_INCBIN_PG pfb_g_gu_q4k,    "pf_gemm_moe_hgu_q4k"
PF_INCBIN_PG pfb_g_gu_q5k,    "pf_gemm_moe_hgu_q5k"
PF_INCBIN_PG pfb_g_gu_iq4xs,  "pf_gemm_moe_hgu_iq4xs"
PF_INCBIN_PG pfb_g_dn_q5k,    "pf_gemm_moe_hdn_q5k_y16"
PF_INCBIN_PG pfb_g_dn_q6k,    "pf_gemm_moe_hdn_q6k_y16"
PF_INCBIN pfb_g_combine, "build/pf_gemm_moe_combine_h.bin"
PF_INCBIN_PG pfb_g_mtp_eh,    "pf_gemm_mtp_eh"
PF_INCBIN_PG pfb_g_mtp_hc_dn, "pf_gemm_mtp_hc_dn"
PF_INCBIN_PG pfb_g_mtp_hc_up, "pf_gemm_mtp_hc_up"
PF_INCBIN_PG pfb_g_mtp_kv,    "pf_gemm_mtp_kv"
PF_INCBIN_PG pfb_g_hc_upmix,  "pf_gemm_hc_upmix"
PF_INCBIN_PG pfb_g_ba,        "pf_gemm_ba"
%endif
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
    dq pfb_g_mtp_kv, pfb_g_mtp_kv_end
%else
    times (2 * (PFK_QSA_FATTN / 8 - 8)) dq 0
%endif
    dq pfb_qsa_fattn, pfb_qsa_fattn_end
    dq pfb_hc_cn, pfb_hc_cn_end, pfb_hc_silu, pfb_hc_silu_end
%ifndef PF_GEMV_FALLBACK
    dq pfb_g_hc_upmix, pfb_g_hc_upmix_end
    dq pfb_g_ba, pfb_g_ba_end
%else
    dq 0, 0, 0, 0
%endif
    dq pfb_moe_topk, pfb_moe_topk_end
    dq pfb_moe_group, pfb_moe_group_end
%if ($ - pf_blob_tab) != PF_NKERN * 16
%error "pf_blob_tab does not match PF_NKERN"
%endif

%ifdef DUMP_EINFO
section .data
pf_einfo_tag: db "EINF"
%endif
section .bss
align 16
pf_bo:          resq 1          ; activation rows (PF_BO_SIZE)
%ifdef PF_QSA
pf_kvs:         resq 1          ; K/V f16 hi/lo split, PF_KVS_LAYERS x PF_KVS_STRIDE (prefill_qwen4.inc)
pf_kvs_hw:      resd QSA_CTX_LAYERS ; complete blocks of the layer converted (PF_KVS_LAYERS > 1 only)
%endif
%if PF_MOE_C != PF_C
pf_obo:         resq 1          ; outer-chunk MoE buffers (PF_OBO_SIZE, PFO_*)
pf_hbase:       resq 1          ; host rows of the outer chunk (pf_host is shifted to the current piece)
pf_pidx:        resd 1          ; current trunk piece
pf_np:          resd 1          ; trunk pieces in this call
pf_mall:        resd 1          ; pf_m of the whole call
%endif
%ifdef DUMP_YMAX
pf_ymax_tag:    resd 1
pf_ymax_v:      resd 2
pf_smax_tag:    resd 1
pf_smax_v:      resd 1
%endif
%ifdef DUMP_QKVZMAX
pf_qkvzmax_buf: resd 2
%endif
pf_host:        resq 1          ; host-written embedding / PLE rows of this chunk (GTT coherent)
pf_hbuf:        resq 2          ; the two halves of the host rows BO (chunk k uses one, k + 1 is written to the other)
pf_host_fill:   resq 1          ; half pf_host_rows writes
pf_pre_tok:     resq 1          ; rows prepared in the other half during the previous chunk: tok_hist,
pf_pre_pos:     resd 1          ;   pos0,
pf_pre_n:       resd 1          ;   n,
pf_pre_ok:      resd 1          ;   valid
pf_hcur:        resd 1          ; half in use (0, 1)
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
phc_nw:         resq 1          ; pf_hc_mix2 arguments and the current row piece
phc_blk:        resq 1
phc_wdn:        resq 1
phc_wup:        resq 1
phc_sh:         resd 1
phc_all:        resd 1
phc_r0:         resd 1
phc_n:          resd 1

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

%ifdef DUMP_QKVZMAX
; ----------------------------------------------------------------------------
; pf_qkvzmax (rule-10 range check for the f16 QKVZ rows, build option DUMP_QKVZMAX=1, PF_H16 builds): wait for
; the queue, then write "QKVZ" + u32 (max |half| bits over the chunk's (or trunk piece's) r12d rows x 12288) to stderr.
; ----------------------------------------------------------------------------
pf_qkvzmax:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call pf_sync
    mov rsi,rbx                             ; the activation block of the rows (the trunk piece's)
    add rsi,PFA_QKVZ
    mov ecx,r12d
    imul ecx,ecx,(12288 * 2 / 16)           ; rows * 24576 B / 16 B per xmm
    pcmpeqw xmm2,xmm2
    psrlw xmm2,1                            ; 0x7fff
    pxor xmm0,xmm0
.q:
    movdqu xmm1,[rsi]
    pand xmm1,xmm2
    pmaxuw xmm0,xmm1
    add rsi,16
    dec ecx
    jnz .q
    pshufd xmm1,xmm0,0x4e
    pmaxuw xmm0,xmm1
    pshufd xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    movdqa xmm1,xmm0
    psrld xmm1,16
    pmaxuw xmm0,xmm1
    movd eax,xmm0
    and eax,0xffff
    mov dword [pf_qkvzmax_buf],0x5a564b51   ; "QKVZ"
    mov [pf_qkvzmax_buf+4],eax
    mov eax,1                               ; write(2, buf, 8)
    mov edi,2
    lea rsi,[pf_qkvzmax_buf]
    mov edx,8
    syscall
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret
%endif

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
%if PF_MOE_C != PF_C
    mov rdi,PF_OBO_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .err
    mov [pf_obo],rax
    mov rdi,(PF_NPIECE * PF_BLOCK)          ; one activation block per trunk piece
%else
    mov rdi,PF_BO_SIZE
%endif
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .err
%if PF_BO_BIAS
    add rax,PF_BO_BIAS
%endif
    mov [pf_bo],rax
    mov rdi,(2 * PF_HOST_SIZE)
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .err
    mov [pf_host],rax
%ifdef PF_QSA
    ; pf_kvs: one contiguous VA from 1 GiB BOs (as g_ctx; fatal 0xE041 if not contiguous)
    push r14
    push r15
    mov r14,PF_KVS_LAYERS * PF_KVS_STRIDE
    xor r15d,r15d
.kvs_alloc:
    mov rdi,CTX_CHUNK
    cmp r14,rdi
    cmovb rdi,r14
    push rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    pop rdi
    test rax,rax
    jz .kvs_err
    test r15,r15
    jnz .kvs_chk
    mov [pf_kvs],rax
    mov r15,rax
.kvs_chk:
    cmp rax,r15
    jne .kvs_err
    add r15,rdi
    sub r14,rdi
    jnz .kvs_alloc
    pop r15
    pop r14
    mov rax,[pf_host]
%endif
    mov [pf_hbuf],rax
    add rax,PF_HOST_SIZE
    mov [pf_hbuf+8],rax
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
%ifdef PF_QSA
.kvs_err:
    mov rdi,0xE049                          ; pf_kvs: allocation failed or not one contiguous VA
    jmp pf_fatal
%endif

pf_init_gpu:
    ; blk.40 enorm repeated 4x, so k_hc_norm (weight row = group & 3) can norm one 2048 group per token
    ; (in every activation block: one per trunk piece when PF_MOE_C > PF_C)
    mov rbx,[pf_bo]
%assign _p 0
%rep PF_NPIECE
  %if _p > 0
    mov rax,PF_BLOCK
    add rbx,rax
  %endif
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
%assign _p (_p + 1)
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
%ifdef DUMP_YMAX
; ----------------------------------------------------------------------------
; pf_ymax (range check for rule 10, build option DUMP_YMAX=1): after a layer's MoE, wait for the queue and
; write "YMAX" + u32 max|Ypair| + u32 max|H| (f16 bits, both f16) of the chunk's r12d rows to stderr;
; PF_H16 builds then write "SMAX" + u32 max|shared expert H| (f16 bits, PFA_SHEXP_G).
; PF_MOE_C > PF_C: called from pf_moe_all (r12d = all rows of the call); Ypair and H from pf_obo, the
; shared expert H from each trunk piece's block.
; ----------------------------------------------------------------------------
pf_ymax:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call pf_sync
%if PF_MOE_C != PF_C
    push rbx
    mov rbx,[pf_obo]
    pcmpeqw xmm2,xmm2
    psrlw xmm2,1                            ; 0x7fff (|f16|)
    lea rsi,[rbx+PFO_YPAIR]                 ; f16 [rows][8][2048]
%else
    mov rbx,[pf_bo]
    pcmpeqw xmm2,xmm2
    psrlw xmm2,1                            ; 0x7fff (|f16|)
    lea rsi,[rbx+PFA_YPAIR]                 ; f16 [rows][8][2048]
%endif
    mov ecx,r12d
    shl ecx,11                              ; / 8 halves per xmm
    pxor xmm0,xmm0
.ly:
    movdqu xmm1,[rsi]
    pand xmm1,xmm2
    pmaxuw xmm0,xmm1
    add rsi,16
    dec ecx
    jnz .ly
    pshufd xmm1,xmm0,0x4e
    pmaxuw xmm0,xmm1
    pshufd xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pshuflw xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pextrw eax,xmm0,0
    mov [pf_ymax_v + 0],eax
%if PF_MOE_C != PF_C
    lea rsi,[rbx+PFO_H_MOE]                 ; f16 [rows][8][512]
%else
    lea rsi,[rbx+PFA_H_MOE]                 ; f16 [rows][8][512]
%endif
    mov ecx,r12d
    shl ecx,9                              ; / 8 halves per xmm
    pxor xmm0,xmm0
.lh:
    movdqu xmm1,[rsi]
    pand xmm1,xmm2
    pmaxuw xmm0,xmm1
    add rsi,16
    dec ecx
    jnz .lh
    pshufd xmm1,xmm0,0x4e
    pmaxuw xmm0,xmm1
    pshufd xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pshuflw xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pextrw eax,xmm0,0
    mov [pf_ymax_v + 4],eax
    mov dword [pf_ymax_tag],'YMAX'
    mov eax,1                               ; write(2, "YMAX" y h, 12)
    mov edi,2
    lea rsi,[pf_ymax_tag]
    mov edx,12
    syscall
%ifdef PF_H16
%if PF_MOE_C != PF_C
    mov rbx,[pf_bo]                         ; trunk piece blocks in order, min(PF_C, rows left) rows each
    mov r8d,r12d
    pxor xmm0,xmm0
.lsp:
    mov ecx,r8d
    cmp ecx,PF_C
    jbe .lsr
    mov ecx,PF_C
.lsr:
    sub r8d,ecx
    lea rsi,[rbx+PFA_SHEXP_G]               ; f16 [rows][512]
    shl ecx,6                               ; / 8 halves per xmm
.ls:
    movdqu xmm1,[rsi]
    pand xmm1,xmm2
    pmaxuw xmm0,xmm1
    add rsi,16
    dec ecx
    jnz .ls
    mov rax,PF_BLOCK
    add rbx,rax
    test r8d,r8d
    jnz .lsp
%else
    lea rsi,[rbx+PFA_SHEXP_G]               ; f16 [rows][512]
    mov ecx,r12d
    shl ecx,6                               ; / 8 halves per xmm
    pxor xmm0,xmm0
.ls:
    movdqu xmm1,[rsi]
    pand xmm1,xmm2
    pmaxuw xmm0,xmm1
    add rsi,16
    dec ecx
    jnz .ls
%endif
    pshufd xmm1,xmm0,0x4e
    pmaxuw xmm0,xmm1
    pshufd xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pshuflw xmm1,xmm0,0xb1
    pmaxuw xmm0,xmm1
    pextrw eax,xmm0,0
    mov [pf_smax_v],eax
    mov dword [pf_smax_tag],'SMAX'
    mov eax,1                               ; write(2, "SMAX" s, 8)
    mov edi,2
    lea rsi,[pf_smax_tag]
    mov edx,8
    syscall
%endif
%if PF_MOE_C != PF_C
    pop rbx
%endif
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret
%endif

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
    mov rdx,CTX_LAYER_STRIDE                ; QSA: g_ctx + layer * CTX_LAYER_STRIDE (+ CTX_K_OFF / CTX_V_OFF)
    imul rax,rdx
    add rax,[g_ctx]
    mov rdx,CTX_V_OFF                       ; 64-bit: CTX_*_OFF exceed 2^31 at large Q4_MAX_SEQ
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
; QSA launch sequence (qwen4_ctx.inc section 4, c..f) for the chunk, with prefill scratch in the PF BO:
;   c. k_qsa_iprep on every row, QSA_B_MAX rows per launch (its limit); the first launch waits for the
;      indexer GEMV, the others run with it: with pos0 % 4 == 0 every pooled block lies inside one launch,
;      so no launch reads an IK row another one writes (else each launch waits for the previous one).
;      Indexer q rows -> PFA_QSA_IQ, raw/pooled keys -> IK/IP.
;   d. per group of <= PF_QSA_G rows with a sparse row: k_qsa_score per QSA_B_MAX rows (sub-groups with a
;      sparse row only; top-k reads no scores for dense rows), then k_qsa_topk -> the group's PFA_QSA_SEL rows.
;      Each row's selection uses only keys of rows <= itself, all written by c., so grouping changes nothing.
;   e. pf_qsa_fattn mode 1: K/V of the blocks the chunk appends -> f16 hi/lo (pf_kvs, persistent per layer).
;   f. pf_qsa_fattn mode 0 on every row (WMMA, groups of 2 rows): attention + normalize + gate -> PFA_ATTN_OUT.
; Top-k ncols = llama's value for a ubatch ending at pos0 + rows (llama's prefill ubatch is 512 = PF_C);
; with PF_C > 512, for the 512-row ubatch holding the group (PF_QSA_G divides 512).
; ----------------------------------------------------------------------------
pf_qsa_groups:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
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
    mov rdx,CTX_LAYER_STRIDE
    imul rax,rdx
    add rax,[g_ctx]
    mov r14,rax                             ; layer context store
    mov rbp,rbx                             ; activation block of the rows
    mov r12d,r12d
    ; c. k_qsa_iprep, QSA_B_MAX rows per launch
    xor r10d,r10d
    mov [rsp+8],r10d                        ; first row of the launch
    mov dword [rsp+20],1                    ; barrier
    test r13d,3
    jnz .ip                                 ; a pooled block may span two 8-row launches: one launch each
    ; every 8-row group of the chunk in one launch (k_qsa_iprep's batched mode: workgroup g = rows 8g .. 8g+7)
    call pf_maybe_sync
    PF_KA r9
    lea rdx,[rbp+PFA_IQK]
    mov [r9+KA_IP_IQK],rdx
    lea rdx,[rbp+PFA_QSA_IQ]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,CTX_IK_OFF
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,CTX_IP_OFF
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r13d
    mov [r9+KA_IP_NROWS],r12d
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_IPREP
    mov rsi,r9
    lea edx,[r12+7]
    shr edx,3
    shl edx,8                               ; ceil(rows/8) workgroups of 256
    mov ecx,256
    mov r8d,4096
    mov r9d,1
    call pf_enq
    jmp .ip_done
.ip:
    mov r10d,[rsp+8]
    mov eax,r12d
    sub eax,r10d
    jbe .ip_done
    mov ecx,QSA_B_MAX
    cmp eax,ecx
    cmova eax,ecx
    mov [rsp+12],eax                        ; rows of the launch
    call pf_maybe_sync
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]                    ; p = pos0 + first row
    PF_KA r9
    mov eax,r10d
    imul eax,eax,PFS_IQK
    lea rdx,[rbp+PFA_IQK+rax]
    mov [r9+KA_IP_IQK],rdx
    mov eax,r10d
    shl eax,11                              ; * PFS_QSA_IQ
    lea rdx,[rbp+PFA_QSA_IQ+rax]
    mov [r9+KA_IP_IQ_OUT],rdx
    mov rdx,CTX_IK_OFF
    add rdx,r14
    mov [r9+KA_IP_IK],rdx
    mov rdx,CTX_IP_OFF
    add rdx,r14
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r11d
    mov eax,[rsp+12]
    mov [r9+KA_IP_NROWS],eax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_IPREP
    mov rsi,r9
    mov edx,256
    mov ecx,256
    mov r8d,4096
    mov r9d,[rsp+20]
    call pf_enq
    xor eax,eax
    test r13d,3
    setnz al
    mov [rsp+20],eax                        ; later launches: barrier only if a block can span two launches
    mov eax,[rsp+12]
    add [rsp+8],eax
    jmp .ip
.ip_done:
    cmp dword [rsp],0
    je .done
    lea eax,[r13d+r12d]
    shr eax,2
    cmp eax,QSA_DENSE_NV
    jbe .attn                               ; every row dense: no selection
    xor r10d,r10d
    mov [rsp+8],r10d                        ; first row of the group
.grp:
    mov r10d,[rsp+8]
    mov eax,r12d
    sub eax,r10d
    jbe .attn
    mov ecx,PF_QSA_G
    cmp eax,ecx
    cmova eax,ecx
    mov [rsp+12],eax                        ; nr
    call pf_maybe_sync
    mov r10d,[rsp+8]
    lea eax,[r13d+r10d]
    add eax,[rsp+12]
    shr eax,2                               ; nv_max of the group
    cmp eax,QSA_DENSE_NV
    jbe .grp_next                           ; every row of the group dense
    ; d. scores of the group in one launch (k_qsa_score's batched mode: 64 sub-groups of 8 rows x column
    ;    workgroups; dense sub-groups write nothing; it waits for c. and the previous group's top-k, which read
    ;    the score rows), then top-k on the group -> its SEL rows
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]                    ; p
    mov eax,[rsp+12]                        ; rows of the group
    lea edx,[r11d+eax]
    shr edx,2                               ; nv_max of the group
    PF_KA r9
    mov ecx,r10d
    shl ecx,11
    lea rcx,[rbp+PFA_QSA_IQ+rcx]
    mov [r9+KA_SC_IQ],rcx
    mov rcx,CTX_IP_OFF
    add rcx,r14
    mov [r9+KA_SC_IP],rcx
    lea rcx,[rbp+PFA_QSA_SC]
    mov [r9+KA_SC_SCORES],rcx
    mov [r9+KA_SC_POS0],r11d
    mov [r9+KA_SC_NROWS],eax
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],edx
    add edx,127
    and edx,~127
    cmp eax,QSA_B_MAX
    jbe .sc_one
    shl edx,6                               ; x 64 sub-groups
.sc_one:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_SCORE
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call pf_enq
.sc_done:
    mov r10d,[rsp+8]
    lea r11d,[r13d+r10d]
    PF_KA r9
    lea rdx,[rbp+PFA_QSA_SC]
    mov [r9+KA_TK_SCORES],rdx
    mov eax,r10d
    shl eax,12                              ; * PFS_QSA_SEL
    lea rdx,[rbp+PFA_QSA_SEL+rax]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r11d
    mov ecx,[rsp+12]
    mov [r9+KA_TK_NROWS],ecx
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
%if PF_C > 512
    ; llama's prefill ubatch is 512 rows: ncols as for the 512-row ubatch holding this group (chunks start at
    ; multiples of PF_C), so 1024-row chunks select exactly what 512-row chunks do
    mov eax,[rsp+8]
    and eax,~511
    add eax,512
    cmp eax,r12d
    cmova eax,r12d
    add eax,r13d
    shr eax,2
    add eax,64
    and eax,~63
    mov edx,64
    cmp eax,edx
    cmovb eax,edx
%else
    mov eax,[rsp+4]
%endif
    mov [r9+KA_TK_NCOLS],eax
    mov edx,ecx
    shl edx,10
    ENQM KSLOT_QSA_TOPK, 1024, 40960, 1
.grp_next:
    mov eax,[rsp+12]
    add [rsp+8],eax
    jmp .grp
.attn:
    ; e. K/V blocks this chunk appends -> f16 hi/lo pairs (pf_kvs, layer slot): from min(high-water, pos0/4) to the
    ;    block of the last position; the partial last block is reconverted by the next chunk
%if PF_KVS_LAYERS > 1
    mov eax,[r15+Q4Layer.state_idx]
%else
    xor eax,eax
%endif
    mov [rsp+16],eax                        ; layer slot
    mov rdx,PF_KVS_STRIDE
    imul rdx,rax
    add rdx,[pf_kvs]
    mov [rsp+24],rdx                        ; KS (VS = KS + Q4_MAX_SEQ * 2048)
%if PF_KVS_LAYERS > 1
    mov ecx,[pf_kvs_hw+rax*4]
%else
    xor ecx,ecx
%endif
    mov edx,r13d
    shr edx,2
    cmp ecx,edx
    cmova ecx,edx                           ; first block
    lea edx,[r13+r12]
%if PF_KVS_LAYERS > 1
    mov esi,edx
    shr esi,2
    mov [pf_kvs_hw+rax*4],esi               ; complete blocks after this chunk
%endif
    add edx,3
    shr edx,2
    sub edx,ecx                             ; blocks to convert
    jbe .attn_f
    PF_KA r9
    mov rax,[rsp+24]
    mov [r9+KA_AT_Q],rax                    ; KS
    mov rsi,Q4_MAX_SEQ * 2048
    add rax,rsi
    mov [r9+KA_AT_SEL],rax                  ; VS
    mov rax,CTX_K_OFF
    add rax,r14
    mov [r9+KA_AT_K_CACHE],rax
    mov rax,CTX_V_OFF
    add rax,r14
    mov [r9+KA_AT_V_CACHE],rax
    mov [r9+KA_AT_POS0],ecx                 ; first block
    mov [r9+KA_AT_NROWS],edx
    mov dword [r9+KA_AT_SCALE+4],1          ; mode 1
    shl edx,7
    ENQP PFK_QSA_FATTN, 128, 0, 1
.attn_f:
    ; f. gathered attention over every row (WMMA, groups of 2 rows) -> PFA_ATTN_OUT rows
    PF_KA r9
    lea rdx,[rbp+PFA_ATTN_Q]
    mov [r9+KA_AT_Q],rdx
    mov rdx,[rsp+24]
    mov [r9+KA_AT_K_CACHE],rdx              ; KS
    mov rax,Q4_MAX_SEQ * 2048
    add rdx,rax
    mov [r9+KA_AT_V_CACHE],rdx              ; VS
    lea rdx,[rbp+PFA_QSA_SEL]
    mov [r9+KA_AT_SEL],rdx
    lea rdx,[rbp+PFA_ATTN_OUT]
    mov [r9+KA_FA_OUT],rdx
    lea rdx,[rbp+PFA_ATTN_GATE]
    mov [r9+KA_FA_GATE],rdx
    mov [r9+KA_AT_POS0],r13d
    mov [r9+KA_AT_NROWS],r12d
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0          ; mode 0
    lea edx,[r12+1]
    shr edx,1
    shl edx,8                               ; ceil(rows/2) row pairs * 2 kv heads * 128
    ENQP PFK_QSA_FATTN, 128, 0, 1
.done:
    add rsp,32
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
    ; pf_gemm bf16 indexer: q [rows][512] and k [rows][128], packed into the [rows][640] IQK rows
    mov rcx,[r15+Q4Layer.idx_qk]
    add rcx,(512 * Q4_N_EMBD * 2)           ; BF16 rows 512..639 = index_k_proj
    lea r8,[rbx+PFA_CUR]
    lea r10,[rbx+PFA_IQ_Q]
    lea r11,[rbx+PFA_IQ_K]
    PGSET r8, [r15+Q4Layer.idx_qk], r10, rcx, r11
    PGGO PFK_G_INDEXER, BF16_INDEXER, 0     ; parallel with the q/k/v GEMM
    lea rdi,[rbx+PFA_IQK]
    lea rsi,[rbx+PFA_IQ_Q]
    mov edx,PFS_IQK
    mov ecx,PFS_IQ_Q
    mov r8d,(PFS_IQ_Q / 16)
    mov r10d,1
    call pf_rowcopy
    lea rdi,[rbx+PFA_IQK+2048]
    lea rsi,[rbx+PFA_IQ_K]
    mov edx,PFS_IQK
    mov ecx,PFS_IQ_K
    mov r8d,(PFS_IQ_K / 16)
    xor r10d,r10d
    jmp pf_rowcopy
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

; pf_rowcopy(rdi = dst, rsi = src, edx = dst_stride, ecx = src_stride, r8d = n16, r10d = barrier), rows r12d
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
; PFA_RES_HC rows -> PFA_CUR and PFA_CUR_Q8 rows of the activation block rbx (main.asm run_hc_mix, n rows)
; ----------------------------------------------------------------------------
pf_hc_mix:
    push rbx
    push r13
    push r14
    push r15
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
    ; pf_gemm hc_dn writes [rows][260]; Plasm's scale-silu and combine read 2048-byte LO_INJ rows
    lea rcx,[rbx+PFA_LO_PACK]
    lea rdx,[rbx+PFA_XN_Q8]
    PGSET rdx, r13, rcx
    cmp r15d,PF_WT_Q8_0
    jne .dn_mtp
    PGGO PFK_G_HC_DN, HC_DN, 1
    jmp .dn_done
.dn_mtp:
    PGGO PFK_G_MTP_HC_DN, MTP_HC_DN, 1
.dn_done:
    lea rdi,[rbx+PFA_LO_INJ]
    lea rsi,[rbx+PFA_LO_PACK]
    mov edx,PFS_LO_INJ
    mov ecx,PFS_LO_PACK
    mov r8d,(PFS_LO_PACK / 16)
    mov r10d,1
    call pf_rowcopy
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

%ifndef PF_GEMV_FALLBACK
; ----------------------------------------------------------------------------
; The trunk HC chain (pf_gemm build; pf_hc_mix stays for blk.40 and the fallback). Per mix:
;   pf_hc_cn   [HC combine of the previous block +] grouped RMSNorm -> PFA_XN_Q8 rows, PFA_HC_RSTD
;   hc_dn GEMM -> PFA_LO_PACK ([C][260]; inject[0..3] at +1024), pf_hc_silu -> PFA_LO_Q8,
;   hc_upmix GEMM (up + k_hc_pre_mix, xn recomputed from PFA_RES_HC and rstd) -> PFA_CUR, PFA_CUR_Q8
; Same arithmetic as k_hc_combine / k_hc_norm / k_scale_silu / k_hc_pre_mix, bit for bit
; (tests/qwen4ctx/run_pfhc_tests.sh); PFA_XN, PFA_HC_GATE and the 2048-byte LO_INJ rows are not written.
; The four kernels run on row pieces of PF_HC_PIECE rows in turn, so a piece's res_hc rows (16 MB at
; 512 rows) are read back by its up + pre-mix while still in the 32 MB MALL, at any PF_C.
; (Overlapping the pieces' kernels without the barrier bit measured slower.)
; The FFN combine (pf_hc_mix2 edx bit 1) forms the MoE output itself from the 8 Ypair slot rows of each
; token (pf_gemm_moe_combine's j-order f32 sum), so MOE_OUT is neither written nor read.
; ----------------------------------------------------------------------------
%ifndef PF_HC_PIECE
%define PF_HC_PIECE 512
%endif

; enqueue prefill kernel %1 (PFK_*) with block %2, LDS %3, barrier r10d; edx = grid, kernarg r9
%macro ENQPB 3
    mov rdi,[pf_kva + (%1)]
    mov rsi,r9
    mov ecx,(%2)
    mov r8d,(%3)
    mov r9d,r10d
    call pf_enq
%endmacro

; pf_hc_mix2(rdi = norm_w (0: combine only), rsi = block_out BO offset (-1: norm only),
;            edx = bit 0: + gated shexp, bit 1: block_out = sum of the MoE Ypair slots (rsi ignored),
;            rcx = down_w, r8 = up_w), rows r12d
pf_hc_mix2:
    mov [phc_nw],rdi
    mov [phc_blk],rsi
    mov [phc_sh],edx
    mov [phc_wdn],rcx
    mov [phc_wup],r8
    push r12
    mov [phc_all],r12d
    mov dword [phc_r0],0
    mov [phc_n],r12d
    cmp qword [phc_nw],0
    jne .piece
    mov r10d,1                              ; combine only: one launch
    call phc_cn
    jmp .done
.piece:
    mov eax,[phc_all]
    sub eax,[phc_r0]
    jbe .done
    mov ecx,PF_HC_PIECE
    cmp eax,ecx
    cmova eax,ecx
    mov [phc_n],eax
    mov r10d,1
    call phc_cn
    mov r10d,1
    call phc_dn
    mov r10d,1
    call phc_silu
    mov r10d,1
    call phc_up
    mov eax,[phc_n]
    add [phc_r0],eax
    jmp .piece
.done:
    pop r12
    ret

; phc_cn: pf_hc_cn on rows [phc_r0, phc_r0 + phc_n), barrier r10d (helpers clobber r10, r11, r12)
phc_cn:
    mov r11d,[phc_r0]
    mov r12d,[phc_n]
    PF_KA r9
    imul rax,r11,PFS_RES_HC
    lea rax,[rbx+PFA_RES_HC+rax]
    mov [r9+0x00],rax
    xor eax,eax
    test dword [phc_sh],2
    jz .noy
    lea rax,[rbx+PFA_YPAIR]                 ; MoE: combine flag (the kernel reads the slots via +0x50)
    jmp .nocomb
.noy:
    mov rsi,[phc_blk]
    cmp rsi,-1
    je .nocomb
    imul rax,r11,PFS_BLOCK_OUT              ; (= PFS_MOE_OUT)
    add rax,rsi
    add rax,rbx
.nocomb:
    mov [r9+0x08],rax
    imul rax,r11,PFS_LO_PACK
    lea rax,[rbx+PFA_LO_PACK+1024+rax]      ; inject[0..3] of the last hc_dn rows
    mov [r9+0x10],rax
    xor eax,eax
    test dword [phc_sh],1
    jz .nosh
    imul rax,r11,PFS_SHEXP_OUT
    lea rax,[rbx+PFA_SHEXP_OUT+rax]
.nosh:
    mov [r9+0x18],rax
    imul rax,r11,PFS_SHEXP_GATE
    lea rax,[rbx+PFA_SHEXP_GATE+rax]
    mov [r9+0x20],rax
    mov rax,[phc_nw]
    mov [r9+0x28],rax
    mov qword [r9+0x30],0
    imul rax,r11,PFS_XN_Q8
    lea rax,[rbx+PFA_XN_Q8+rax]
    mov [r9+0x38],rax
    imul rax,r11,PFS_HC_RSTD
    lea rax,[rbx+PFA_HC_RSTD+rax]
    mov [r9+0x40],rax
    mov dword [r9+0x48],PFS_LO_PACK
    xor eax,eax
    xor edx,edx
    test dword [phc_sh],2
    jz .noy2
%if PF_MOE_C != PF_C
    mov rax,[pf_obo]                        ; outer-chunk Ypair (slots are outer-chunk global) and
    mov edx,[pf_pidx]                       ; tok_slot rows of this piece
    imul edx,edx,PF_C
    add edx,r11d
    imul rdx,rdx,PFS_SLOT
    add rdx,rax
    add rdx,PFO_TOK_SLOT
    add rax,PFO_YPAIR
%else
    lea rax,[rbx+PFA_YPAIR]                 ; slots are chunk-global: no row offset
    imul rdx,r11,PFS_SLOT
    lea rdx,[rbx+PFA_TOK_SLOT+rdx]
%endif
.noy2:
    mov [r9+0x50],rax
    mov [r9+0x58],rdx
    GRID_ROWS (4*256)
    ENQPB PFK_HC_CN, 256, 1024
    ret

; phc_dn: hc_dn GEMM, XN_Q8 rows -> LO_PACK rows
phc_dn:
    mov r11d,[phc_r0]
    PF_KA r9
    imul rax,r11,PFS_XN_Q8
    lea rax,[rbx+PFA_XN_Q8+rax]
    mov [r9+PGF(HC_DN,X)],rax
    mov eax,[phc_n]
    mov [r9+PGF(HC_DN,C)],eax
    mov rax,[phc_wdn]
    mov [r9+PGF(HC_DN,W0)],rax
    imul rax,r11,PFS_LO_PACK
    lea rax,[rbx+PFA_LO_PACK+rax]
    mov [r9+PGF(HC_DN,Y0)],rax
    mov edx,(PGGRID(HC_DN) * PGF(HC_DN,BLOCK))
    ENQPB PFK_G_HC_DN, PGF(HC_DN,BLOCK), 0
    ret

; phc_silu: k_scale_silu on the LO_PACK rows -> LO_Q8 rows
phc_silu:
    mov r11d,[phc_r0]
    mov r12d,[phc_n]
    PF_KA r9
    imul rax,r11,PFS_LO_Q8
    lea rax,[rbx+PFA_LO_Q8+rax]
    mov [r9+0x00],rax
    imul rax,r11,PFS_LO_PACK
    lea rax,[rbx+PFA_LO_PACK+rax]
    mov [r9+0x08],rax
    mov dword [r9+0x10],PFS_LO_PACK
    GRID_ROWS 256
    ENQPB PFK_HC_SILU, 256, 0
    ret

; phc_up: hc_upmix GEMM -> CUR, CUR_Q8 rows
phc_up:
    mov r11d,[phc_r0]
    PF_KA r9
    imul rax,r11,PFS_LO_Q8
    lea rax,[rbx+PFA_LO_Q8+rax]
    mov [r9+PGF(HC_UPMIX,X)],rax
    mov eax,[phc_n]
    mov [r9+PGF(HC_UPMIX,C)],eax
    mov rax,[phc_wup]
    mov [r9+PGF(HC_UPMIX,W0)],rax
    imul rax,r11,PFS_CUR
    lea rax,[rbx+PFA_CUR+rax]
    mov [r9+PGF(HC_UPMIX,Y0)],rax
    imul rax,r11,PFS_RES_HC
    lea rax,[rbx+PFA_RES_HC+rax]
    mov [r9+PGF(HC_UPMIX,RES)],rax
    imul rax,r11,PFS_HC_RSTD
    lea rax,[rbx+PFA_HC_RSTD+rax]
    mov [r9+PGF(HC_UPMIX,RSTD)],rax
    mov rax,[phc_nw]
    mov [r9+PGF(HC_UPMIX,NW)],rax
    imul rax,r11,PFS_CUR_Q8
    lea rax,[rbx+PFA_CUR_Q8+rax]
    mov [r9+PGF(HC_UPMIX,CQ8)],rax
    mov edx,(PGGRID(HC_UPMIX) * PGF(HC_UPMIX,BLOCK))
    ENQPB PFK_G_HC_UPMIX, PGF(HC_UPMIX,BLOCK), 0
    ret
%if PFS_BLOCK_OUT != PFS_MOE_OUT || PGF(HC_DN,X) != 0 || PGF(HC_DN,Y0) != 0x18
%error "pf_hc_mix2 row strides / hc_dn kernarg layout changed"
%endif
%if PGF(HC_UPMIX,KARGS) > KSLOT_KERNARG_STRIDE
%error "pf_gemm_hc_upmix kernarg does not fit a kernarg slot"
%endif
%endif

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

; One layer's trunk (attn HC mix, mixer, out) on rows rbx/r12d/r13d of the current chunk or piece;
; r14d = layer, r15 = &g_layers[layer] (expanded inline: default path, and per piece with PF_MOE_C > PF_C).
; PF_LAYER_TRUNK in pieces (the GDN piece pipeline, PF_GDN_PIPE, issues them per piece): PFT_HEAD = PLE block
; (layer 1) + attn HC mix; GDN: PFT_GDN_IN b = gdn_in (+ beta/alpha), the first launch with barrier b;
; PFT_GDN_SCAN; PFT_GDN_TAIL = conv-state carry + out.
%macro PFT_HEAD 0
    call pf_maybe_sync
    cmp r14d,1
    jne %%skip_ple
    call pf_ple_block
%%skip_ple:
%ifdef PF_GEMV_FALLBACK
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,PF_WT_Q8_0
    call pf_hc_mix
%else
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,-1                              ; layers 0, 1 (after the PLE block): norm only
    xor edx,edx
    cmp r14d,1
    jbe %%attn_cn
    mov edx,3                               ; layers 2..39: the previous FFN's combine first (MoE Ypair
                                            ; slots + gated shexp)
%%attn_cn:
    mov rcx,[r15+Q4Layer.hc_attn_down_inject]
    mov r8,[r15+Q4Layer.hc_attn_up]
    call pf_hc_mix2
%endif
    call pf_maybe_sync
%endmacro
%macro PFT_GDN_IN 1
    ; === Gated DeltaNet ===
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_QKVZ, [r15+Q4Layer.attn_q], PFA_CUR_Q8, 12288, Q4_N_EMBD, PFS_QKVZ, PFS_CUR_Q8, PF_WT_Q4_0, 1
    DENSE PFA_BA, [r15+Q4Layer.attn_k], PFA_CUR_Q8, 64, Q4_N_EMBD, PFS_BA, PFS_CUR_Q8, PF_WT_Q8_0, 0
%else
    ; one launch: QKVZ (Q4_0 12288) and beta/alpha (Q8_0 64) on the same Q8_1 rows
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_QKVZ]
    lea r11,[rbx+PFA_BA]
%ifdef PF_H16
    ; QKVZ (Q4_0 12288, f16 GEMM), beta/alpha (Q8_0 64, iu8) in parallel on the same Q8_1 rows
    PGSET r8, [r15+Q4Layer.attn_q], r10
    PGGO PFK_G_GDN_IN, H16_GDN_IN, %1
    lea r8,[rbx+PFA_CUR_Q8]
    lea r11,[rbx+PFA_BA]
    PGSET r8, [r15+Q4Layer.attn_k], r11
    PGGO PFK_G_BA, BA, 0
%ifdef DUMP_QKVZMAX
    call pf_qkvzmax
%endif
%else
    PGSET r8, [r15+Q4Layer.attn_q], r10, [r15+Q4Layer.attn_k], r11
    PGGO PFK_G_GDN_IN, GDN_IN, %1
%endif
%endif
%endmacro
%macro PFT_GDN_SCAN 0
    ; conv1d (k=4) + SiLU on the QKVZ rows, delta rule over the rows (state in place in the active slot),
    ; RMSNorm * sigmoid(z) -> Q8_1, all in pf_gdn_scan; it reads the old conv state
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    add rax,[g_gdn_cur]
    PF_KA r9
    lea rdx,[rbx+PFA_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_QKVZ]
    mov [r9+0x08],rdx
%ifdef PF_H16
    lea rdx,[rbx+PFA_QKVZ+16384]            ; z: halves 8192.. of the f16 row
%else
    lea rdx,[rbx+PFA_QKVZ+32768]
%endif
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
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    mov [r9+0x48],rax                       ; conv state
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x50],rdx                       ; conv weights
    lea rdx,[rbx+PFA_GDN_SCR]
    mov [r9+0x58],rdx                       ; q/k rows for the scalar loads (16 KiB per v-head)
    mov edx,(32*128)
    ENQP PFK_GDN_SCAN, 128, PF_GDN_LDS, 1
%endmacro
%macro PFT_GDN_TAIL 0
    ; then the conv-state carry (pf_conv_c mode 1: the last 3 QKVZ rows), after the scan read the old state
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    PF_KA r9
    mov qword [r9+0x00],0                   ; mode 1 writes no output rows
    lea rdx,[rbx+PFA_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],rax
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov [r9+0x20],r12d
%ifdef PF_H16
    mov dword [r9+0x24],2                   ; mode 2: f16 QKVZ rows
%else
    mov dword [r9+0x24],1
%endif
    mov edx,2048
    ENQP PFK_CONV_C, 256, 0, 1
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_BLOCK_OUT, [r15+Q4Layer.attn_out], PFA_MIX_Q8, Q4_N_EMBD, Q4_SSM_VAL_DIM, PFS_BLOCK_OUT, PFS_MIX_Q8, PF_WT_Q4_0, 1
%else
    call pf_pg_out
%endif
%endmacro
%macro PF_LAYER_TRUNK 0
    PFT_HEAD
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne %%full_attn

    PFT_GDN_IN 1
    PFT_GDN_SCAN
    PFT_GDN_TAIL
    jmp %%after_mixer

%%full_attn:
    ; === Full attention ===
%ifdef PF_GEMV_FALLBACK
    DENSE PFA_QFULL, [r15+Q4Layer.attn_q], PFA_CUR_Q8, 8192, Q4_N_EMBD, PFS_QFULL, PFS_CUR_Q8, PF_WT_Q4_0, 1
    DENSE PFA_ATTN_K, [r15+Q4Layer.attn_k], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_K, PFS_CUR_Q8, PF_WT_Q4_0, 0
    DENSE PFA_ATTN_V, [r15+Q4Layer.attn_v], PFA_CUR_Q8, 512, Q4_N_EMBD, PFS_ATTN_V, PFS_CUR_Q8, PF_WT_Q4_0, 0
%else
    mov edi,PFK_G_QSA_IN
%ifdef PF_H16
    mov esi,PGGRID(H16_QSA_IN)
%else
    mov esi,PGGRID(QSA_IN)
%endif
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

%%after_mixer:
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
    cmp esi,PF_MOE_C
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

    ; 1. Host rows: embeddings (n rows + the next token for the MTP), PLE n-gram lookups. The previous
    ;    chunk wrote them into the other half while the GPU ran it (step 7) when it predicted this call.
    cmp dword [pf_pre_ok],0
    je .host_now
    mov dword [pf_pre_ok],0
    cmp [pf_pre_pos],r13d
    jne .host_now
    cmp [pf_pre_n],r12d
    jne .host_now
    mov rax,[pf_tok]
    cmp [pf_pre_tok],rax
    jne .host_now
    xor dword [pf_hcur],1
    mov eax,[pf_hcur]
    mov rax,[pf_hbuf+rax*8]
    mov [pf_host],rax
    jmp .host_done
.host_now:
    mov eax,[pf_hcur]
    mov rax,[pf_hbuf+rax*8]
    mov [pf_host],rax
    mov [pf_host_fill],rax
    mov edi,r13d
    mov esi,r12d
    call pf_host_rows
.host_done:

%if PF_MOE_C != PF_C
    ; PF_MOE_C > PF_C (tasks/PF_MOE_C.md): steps 2-5 in trunk pieces of PF_C rows, in token order. Piece p
    ; uses activation block p (rbx), rows r12d, positions r13d and its host rows; the MoE block of each
    ; layer runs once over all rows (pf_moe_all) between the pieces of that layer and of the next.
    mov rax,[pf_host]
    mov [pf_hbase],rax
    mov eax,[pf_m]
    mov [pf_mall],eax
    mov eax,[pf_n]
    add eax,PF_C - 1
    shr eax,PF_C_LOG2
    mov [pf_np],eax
    ; 2. res_hc rows per piece
    mov dword [pf_pidx],0
.w_init:
    call pf_set_piece
    PF_KA r9
    lea rdx,[rbx+PFA_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[pf_host]
    add rdx,PFH_EMB
    mov [r9+0x08],rdx
    GRID_ROWS Q4_N_EMBD
    ENQM KSLOT_INIT_HC, 256, 0, 2
    inc dword [pf_pidx]
    mov eax,[pf_pidx]
    cmp eax,[pf_np]
    jb .w_init
    ; 3. 40 trunk layers
    xor r14d,r14d
    lea r15,[g_layers]
.w_layer:
%ifdef PF_GDN_PIPE
    cmp dword [pf_np],1
    je .w_one                               ; one piece: nothing to overlap
    cmp dword [r15+Q4Layer.is_full_attn],0
    je .p_layer                             ; GDN layer: the piece pipeline below
.w_one:
%endif
    mov dword [pf_pidx],0
.w_piece:
    call pf_set_piece
    PF_LAYER_TRUNK                          ; (layers 2..39: its attn mix sums the previous layer's Ypair slots)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,PFA_BLOCK_OUT
    xor edx,edx
    mov rcx,[r15+Q4Layer.hc_ffn_down_inject]
    mov r8,[r15+Q4Layer.hc_ffn_up]
    call pf_hc_mix2
    call pf_ffn_piece                       ; router, top-k, shared expert; CUR_Q8 rows -> pf_obo
    inc dword [pf_pidx]
    mov eax,[pf_pidx]
    cmp eax,[pf_np]
    jb .w_piece
.w_moe:
    call pf_moe_all                         ; grouping and the routed expert GEMMs on all rows
    ; after layer 0 (before the layer-1 PLE block) and after the last layer: the combine-only HC mix
    ; (routed sum from the Ypair slots + gated shexp) now, per piece
    test r14d,r14d
    jz .w_comb
    cmp r14d,Q4_N_LAYER - 1
    jne .w_next
.w_comb:
    mov dword [pf_pidx],0
.w_comb_lp:
    call pf_set_piece
    xor edi,edi
    mov edx,3                               ; combine only, MoE Ypair slots + gated shexp
    call pf_hc_mix2
    inc dword [pf_pidx]
    mov eax,[pf_pidx]
    cmp eax,[pf_np]
    jb .w_comb_lp
.w_next:
    add r15,Q4Layer_size
    inc r14d
    call kfd_kick
    cmp r14d,Q4_N_LAYER
    jb .w_layer
%ifdef PF_GDN_PIPE
    jmp .p_end
    ; GDN layer, pieces in a software pipeline: piece p+1's head (attn HC mix) is issued before
    ; scan(p), and its gdn_in right after scan(p) without a barrier, so the GEMM runs beside the latency-bound
    ; scan (32 WGs). Piece p+1 only depends on scan(p) through the GDN and conv state, which scan(p+1) reads
    ; after conv_c(p) (barrier). Every kernel and its rows are the same as in the plain loop.
.p_layer:
    mov dword [pf_pidx],0
    call pf_set_piece
    call .p_head
    PFT_GDN_IN 1
.p_piece:
    call pf_set_piece                       ; piece p (rbx, r12d, r13d, pf_host)
    mov eax,[pf_pidx]
    inc eax
    cmp eax,[pf_np]
    jae .p_last1
    mov [pf_pidx],eax
    call pf_set_piece
    call .p_head                            ; head of piece p+1 (barriers: after gdn_in(p))
    dec dword [pf_pidx]
    call pf_set_piece
.p_last1:
    PFT_GDN_SCAN                            ; scan(p), barrier
    mov eax,[pf_pidx]
    inc eax
    cmp eax,[pf_np]
    jae .p_last2
    mov [pf_pidx],eax
    call pf_set_piece
    PFT_GDN_IN 0                            ; gdn_in(p+1) beside scan(p): no barrier
    dec dword [pf_pidx]
    call pf_set_piece
.p_last2:
    PFT_GDN_TAIL                            ; conv_c(p) (barrier), out(p)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,PFA_BLOCK_OUT
    xor edx,edx
    mov rcx,[r15+Q4Layer.hc_ffn_down_inject]
    mov r8,[r15+Q4Layer.hc_ffn_up]
    call pf_hc_mix2
    call pf_ffn_piece
    inc dword [pf_pidx]
    mov eax,[pf_pidx]
    cmp eax,[pf_np]
    jb .p_piece
    jmp .w_moe
.p_head:                                    ; PLE block (layer 1) + attn HC mix (its cn sums the routed Ypair)
    PFT_HEAD
    ret
.p_end:
%endif
    ; 4. last chunk: the last row of the last piece -> ACT_RES_HC and ACT_H_MTP
    mov eax,[pf_np]
    dec eax
    mov [pf_pidx],eax
    call pf_set_piece
    cmp dword [pf_final],0
    je .w_no_copy
    mov rax,r12
    dec rax
    shl rax,15
    lea rsi,[rbx+PFA_RES_HC+rax]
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
.w_no_copy:
    ; 5. blk.40 MTP KV per piece, for its rows that have a next token
    mov dword [pf_pidx],0
.w_mtp:
    call pf_set_piece
    mov eax,r12d
    mov ecx,[pf_pidx]
    inc ecx
    cmp ecx,[pf_np]
    jne .w_mtp_m
    sub eax,[pf_final]                      ; last piece of the last chunk: no next token for its last row
.w_mtp_m:
    mov [pf_m],eax
    test eax,eax
    jz .w_mtp_next
    call pf_mtp_block
.w_mtp_next:
    inc dword [pf_pidx]
    mov eax,[pf_pidx]
    cmp eax,[pf_np]
    jb .w_mtp
    mov eax,[pf_mall]
    mov [pf_m],eax
    ; the LM tail runs on the last piece (rbx, r12d, r13d, pf_host of it)
    mov eax,[pf_np]
    dec eax
    mov [pf_pidx],eax
    call pf_set_piece
%else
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
    PF_LAYER_TRUNK
%ifdef PF_GEMV_FALLBACK
    HC_COMBINE PFA_BLOCK_OUT, 0
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,PF_WT_Q8_0
    call pf_hc_mix
    call pf_ffn_block
%else
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,PFA_BLOCK_OUT
    xor edx,edx
    mov rcx,[r15+Q4Layer.hc_ffn_down_inject]
    mov r8,[r15+Q4Layer.hc_ffn_up]
    call pf_hc_mix2
    call pf_ffn_block
    ; the FFN combine (+ gated shexp) runs in the next layer's attn mix, except before the layer-1
    ; PLE block and after the last layer (combine only)
    test r14d,r14d
    jz .ffn_comb
    cmp r14d,Q4_N_LAYER - 1
    jne .ffn_comb_done
.ffn_comb:
    xor edi,edi
    mov edx,3
    call pf_hc_mix2
.ffn_comb_done:
%endif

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
.no_copy:
    ; 5. blk.40 MTP KV for the rows that have a next token
    cmp dword [pf_m],0
    je .no_mtp
    call pf_mtp_block
.no_mtp:
%endif
    ; 6. Last chunk: output HC mix + LM head + argmax for the last token (main.asm B=1 tail)
    xor eax,eax
    cmp dword [pf_final],0
    je .next_rows
    call pf_lm_tail
    jmp .sync
.next_rows:
    ; 7. The next chunk's host rows (as main.asm will call it: min(PF_MOE_C, rest) rows) into the other half
    ;    while the GPU runs this chunk
    call kfd_kick
    mov edi,[pf_pos0]
    add edi,[pf_n]
    mov esi,[pf_nprompt]
    sub esi,edi
    mov eax,PF_MOE_C
    cmp esi,eax
    cmova esi,eax
    mov [pf_pre_pos],edi
    mov [pf_pre_n],esi
    mov rax,[pf_tok]
    mov [pf_pre_tok],rax
    mov eax,[pf_hcur]
    xor eax,1
    mov rax,[pf_hbuf+rax*8]
    mov [pf_host_fill],rax
    call pf_host_rows
    mov dword [pf_pre_ok],1
.sync:
    call pf_sync
    xor eax,eax
    cmp dword [pf_final],0
    je .ret
    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]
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
; pf_host_rows(edi = pos0, esi = n): embedding and PLE rows of prompt positions pos0 .. pos0+n-1 into the
; host half [pf_host_fill], plus the embedding of token pos0+n as row n when pos0+n < n_prompt (MTP input)
; ----------------------------------------------------------------------------
pf_host_rows:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13d,edi
    mov r12d,esi
    mov rbx,[pf_host_fill]
    xor r14d,r14d
.lp:
    mov rax,[pf_tok]
    lea ecx,[r13d+r14d]
    mov edi,[rax+rcx*4]
    mov rsi,r14
    shl rsi,13
    add rsi,rbx
    add rsi,PFH_EMB
    call qwen4_embed_token
    mov rdi,[pf_tok]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,rbx
    add rdx,PFH_PLE
    call qwen4_ple_lookup
    inc r14d
    cmp r14d,r12d
    jb .lp
    lea eax,[r13d+r12d]
    cmp eax,[pf_nprompt]
    jae .done
    mov rax,[pf_tok]
    lea ecx,[r13d+r12d]
    mov edi,[rax+rcx*4]
    mov rsi,r12
    shl rsi,13
    add rsi,rbx
    add rsi,PFH_EMB
    call qwen4_embed_token
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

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
    ENQM KSLOT_QSA_QK_ROPE, 32, 0, 1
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
%ifdef PF_GEMV_FALLBACK
    ; key = W_key (BF16 8192 x 2048) @ ple rows, val = W_val (BF16 2048 x 2048) @ ple rows
    lea rax,[rbx+PFA_PLE_KEY]
    mov [pfg_y],rax
    mov rax,[g_ple_key]
    mov [pfg_w],rax
    mov rax,[pf_host]
    add rax,PFH_PLE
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
    mov rax,[pf_host]
    add rax,PFH_PLE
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
    ; key (BF16 8192 x 2048) and val (BF16 2048 x 2048) in one launch on the f32 PLE rows
    mov r8,[pf_host]
    add r8,PFH_PLE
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
    HC_COMBINE PFA_MOE_OUT, 1
%else
    call pf_maybe_sync
    ; router logits (BF16 256 x 2048 on f32 rows), shexp gate input dot, shexp gate/up + SwiGLU -> Q8_1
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
%ifdef PF_H16
    lea r10,[rbx+PFA_SHEXP_G]               ; H f16 [rows][512], sigma order, 1 KiB rows (the fallback path's f32 G buffer)
    PGSET r8, [r15+Q4Layer.ffn_gate_shexp], r10, [r15+Q4Layer.ffn_up_shexp], r10
    PGGO PFK_G_SHEXP_GU, H16_SHEXP_GU, 0
%else
    lea r10,[rbx+PFA_SHEXP_G_Q8]
    PGSET r8, [r15+Q4Layer.ffn_gate_shexp], r10, [r15+Q4Layer.ffn_up_shexp], r10
    PGGO PFK_G_SHEXP_GU, SHEXP_GU, 0
%endif
    ; top-8 softmax per row: pf_moe_topk, one wave per row (k_moe_router's output bits)
    PF_KA r9
    lea rdx,[rbx+PFA_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PFA_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ROUTER]
    mov [r9+0x10],rdx
    mov [r9+0x18],r12d
    lea edx,[r12d+7]
    shr edx,3
    shl edx,8                               ; ceil(rows / 8) x 256
    ENQP PFK_MOE_TOPK, 256, 0, 1
    ; group the (token, expert) slots by expert
    PF_KA r9
    lea rdx,[rbx+PFA_TOPK_IDS]
    mov [r9+PFK_PF_GEMM_MOE_GROUP_C512_TOPK_IDS],rdx
    lea rdx,[rbx+PFA_TOPK_W]
    mov [r9+PFK_PF_GEMM_MOE_GROUP_C512_TOPK_W],rdx
    mov [r9+PGF(MOE_GROUP,C)],r12d
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_GROUP,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_TOK]
    mov [r9+PGF(MOE_GROUP,SLOT_TOK)],rdx
    lea rdx,[rbx+PFA_SLOT_W]
    mov [r9+PGF(MOE_GROUP,SLOT_W)],rdx
    lea rdx,[rbx+PFA_TOK_SLOT]
    mov [r9+PGF(MOE_GROUP,TOK_SLOT)],rdx
    mov edx,1024                            ; one workgroup of 1024 (pf_moe_group: same kernarg and outputs)
    ENQP PFK_MOE_GROUP, 1024, 0, 1
    ; routed experts gate/up + SwiGLU -> H (f16 per slot, pf_abi.inc: k0 k2 k1 k3 order in each group of 4)
    mov eax,[r15+Q4Layer.t_gate_exps]
    cmp eax,[r15+Q4Layer.t_up_exps]
    jne .e_types
    xor ecx,ecx
    call pf_pg_moe_kernel
    PF_KA r9
    lea rdx,[rbx+PFA_CUR_Q8]
    mov [r9+PGF(MOE_HGU_Q4K,X)],rdx
    mov [r9+PGF(MOE_HGU_Q4K,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+PGF(MOE_HGU_Q4K,WGATE)],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+PGF(MOE_HGU_Q4K,WUP)],rdx
    lea rdx,[rbx+PFA_H_MOE]
    mov [r9+PGF(MOE_HGU_Q4K,H)],rdx
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_HGU_Q4K,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_TOK]
    mov [r9+PGF(MOE_HGU_Q4K,SLOT_TOK)],rdx
    mov edx,(PGGRID(MOE_HGU_Q4K) * 128)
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
    mov [r9+PGF(MOE_HDN_Q5K_Y16,H)],rdx
    mov [r9+PGF(MOE_HDN_Q5K_Y16,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,WDOWN)],rdx
    lea rdx,[rbx+PFA_YPAIR]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,YPAIR)],rdx
    lea rdx,[rbx+PFA_EINFO]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,EINFO)],rdx
    lea rdx,[rbx+PFA_SLOT_W]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,SLOT_W)],rdx
    mov edx,(PGGRID(MOE_HDN_Q5K_Y16) * 128)
    mov rdi,[pf_kva + rdi]
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call pf_enq
    ; shared expert down (parallel with the routed down)
    lea r10,[rbx+PFA_SHEXP_OUT]
%ifdef PF_H16
    lea r8,[rbx+PFA_SHEXP_G]
    PGSET r8, [r15+Q4Layer.ffn_down_shexp], r10
    PGGO PFK_G_SHEXP_DN, H16A_SHEXP_DN, 0
%else
    lea r8,[rbx+PFA_SHEXP_G_Q8]
    PGSET r8, [r15+Q4Layer.ffn_down_shexp], r10
    PGGO PFK_G_SHEXP_DN, SHEXP_DN, 0
%endif
    ; the sum of the 8 slots per token (j order) and the HC combine with the shared expert are
    ; pf_hc_cn in the layer loop (pf_hc_mix2 edx bit 1); pf_gemm_moe_combine_h is not launched
%ifdef DUMP_YMAX
    call pf_ymax
%endif
%endif
    ret
%ifndef PF_GEMV_FALLBACK
.e_types:
    mov rdi,0xE048                          ; gate and up experts of different types
    jmp pf_fatal

%if PF_MOE_C != PF_C
; ----------------------------------------------------------------------------
; PF_MOE_C > PF_C helpers (tasks/PF_MOE_C.md). Trunk piece p = [pf_pidx]: activation block p, rows
; [p*PF_C, min((p+1)*PF_C, n)), positions from pos0 + p*PF_C; the outer MoE buffers are in pf_obo.
; ----------------------------------------------------------------------------
; pf_set_piece: rbx, r12d, r13d and pf_host for piece [pf_pidx] (clobbers rax, rcx, rdx)
pf_set_piece:
    mov eax,[pf_pidx]
    mov rbx,PF_BLOCK                        ; (> 2 GiB at PF_C 4096)
    imul rbx,rax
    add rbx,[pf_bo]
    shl eax,PF_C_LOG2                       ; first row of the piece
    mov r12d,[pf_n]
    sub r12d,eax
    cmp r12d,PF_C
    jbe .rows
    mov r12d,PF_C
.rows:
    mov r13d,[pf_pos0]
    add r13d,eax
    imul rcx,rax,8192                       ; host rows: embeddings and PLE are both 8 KiB per row
    add rcx,[pf_hbase]
    mov [pf_host],rcx
    ret

; pf_ffn_piece: router logits, top-8 (-> pf_obo rows of the piece), shexp gate dot, shared expert
; gate/up and down (-> SHEXP_OUT of the block), and the CUR_Q8 rows -> pf_obo for the expert GEMMs
pf_ffn_piece:
    call pf_maybe_sync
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
    ENQP PFK_ROWDOT, 32, 0, 0
    lea r8,[rbx+PFA_CUR_Q8]
%ifdef PF_H16
    lea r10,[rbx+PFA_SHEXP_G]               ; H f16 [rows][512] (as pf_ffn_block)
    PGSET r8, [r15+Q4Layer.ffn_gate_shexp], r10, [r15+Q4Layer.ffn_up_shexp], r10
    PGGO PFK_G_SHEXP_GU, H16_SHEXP_GU, 0
%else
    lea r10,[rbx+PFA_SHEXP_G_Q8]
    PGSET r8, [r15+Q4Layer.ffn_gate_shexp], r10, [r15+Q4Layer.ffn_up_shexp], r10
    PGGO PFK_G_SHEXP_GU, SHEXP_GU, 0
%endif
    mov eax,[pf_pidx]
    shl eax,PF_C_LOG2
    imul eax,eax,PFS_TOPK
    PF_KA r9
    mov rdx,[pf_obo]
    lea rdx,[rdx+PFO_TOPK_IDS+rax]
    mov [r9+0x00],rdx
    mov rdx,[pf_obo]
    lea rdx,[rdx+PFO_TOPK_W+rax]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PFA_ROUTER]
    mov [r9+0x10],rdx
    mov [r9+0x18],r12d
    lea edx,[r12d+7]
    shr edx,3
    shl edx,8                               ; ceil(rows / 8) x 256
    ENQP PFK_MOE_TOPK, 256, 0, 1
    lea r10,[rbx+PFA_SHEXP_OUT]
%ifdef PF_H16
    lea r8,[rbx+PFA_SHEXP_G]
    PGSET r8, [r15+Q4Layer.ffn_down_shexp], r10
    PGGO PFK_G_SHEXP_DN, H16A_SHEXP_DN, 0
%else
    lea r8,[rbx+PFA_SHEXP_G_Q8]
    PGSET r8, [r15+Q4Layer.ffn_down_shexp], r10
    PGGO PFK_G_SHEXP_DN, SHEXP_DN, 0
%endif
    cmp dword [pf_np],1
    je .one                                 ; one piece: the expert GEMMs read the block's CUR_Q8
    mov eax,[pf_pidx]
    shl eax,PF_C_LOG2
    imul eax,eax,PFS_CUR_Q8
    mov rdi,[pf_obo]
    lea rdi,[rdi+PFO_CUR_Q8+rax]
    lea rsi,[rbx+PFA_CUR_Q8]
    mov edx,PFS_CUR_Q8
    mov ecx,PFS_CUR_Q8
    mov r8d,(PFS_CUR_Q8 / 16)
    xor r10d,r10d
    jmp pf_rowcopy
.one:
    ret

; pf_moe_all: group the (token, expert) slots of all rows, routed gate/up + SwiGLU -> H, down x weight
; -> Ypair, all in pf_obo
pf_moe_all:
    mov r12d,[pf_n]
    mov rcx,[pf_obo]
    PF_KA r9
    lea rdx,[rcx+PFO_TOPK_IDS]
    mov [r9+PFK_PF_GEMM_MOE_GROUP_C512_TOPK_IDS],rdx
    lea rdx,[rcx+PFO_TOPK_W]
    mov [r9+PFK_PF_GEMM_MOE_GROUP_C512_TOPK_W],rdx
    mov [r9+PGF(MOE_GROUP,C)],r12d
    lea rdx,[rcx+PFO_EINFO]
    mov [r9+PGF(MOE_GROUP,EINFO)],rdx
    lea rdx,[rcx+PFO_SLOT_TOK]
    mov [r9+PGF(MOE_GROUP,SLOT_TOK)],rdx
    lea rdx,[rcx+PFO_SLOT_W]
    mov [r9+PGF(MOE_GROUP,SLOT_W)],rdx
    lea rdx,[rcx+PFO_TOK_SLOT]
    mov [r9+PGF(MOE_GROUP,TOK_SLOT)],rdx
    mov edx,1024
    ENQP PFK_MOE_GROUP, 1024, 0, 1
    mov eax,[r15+Q4Layer.t_gate_exps]
    cmp eax,[r15+Q4Layer.t_up_exps]
    jne pf_ffn_block.e_types
    xor ecx,ecx
    call pf_pg_moe_kernel
    mov rcx,[pf_obo]
    PF_KA r9
    lea rdx,[rcx+PFO_CUR_Q8]
    cmp dword [pf_np],1
    jne .x
    lea rdx,[rbx+PFA_CUR_Q8]                ; one piece (rbx = block 0): no row copy
.x:
    mov [r9+PGF(MOE_HGU_Q4K,X)],rdx
    mov [r9+PGF(MOE_HGU_Q4K,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+PGF(MOE_HGU_Q4K,WGATE)],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+PGF(MOE_HGU_Q4K,WUP)],rdx
    lea rdx,[rcx+PFO_H_MOE]
    mov [r9+PGF(MOE_HGU_Q4K,H)],rdx
    lea rdx,[rcx+PFO_EINFO]
    mov [r9+PGF(MOE_HGU_Q4K,EINFO)],rdx
    lea rdx,[rcx+PFO_SLOT_TOK]
    mov [r9+PGF(MOE_HGU_Q4K,SLOT_TOK)],rdx
    mov edx,(PGGRID(MOE_HGU_Q4K) * 128)
    mov rdi,[pf_kva + rdi]
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call pf_enq
    mov eax,[r15+Q4Layer.t_down_exps]
    mov ecx,1
    call pf_pg_moe_kernel
    mov rcx,[pf_obo]
    PF_KA r9
    lea rdx,[rcx+PFO_H_MOE]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,H)],rdx
    mov [r9+PGF(MOE_HDN_Q5K_Y16,C)],r12d
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,WDOWN)],rdx
    lea rdx,[rcx+PFO_YPAIR]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,YPAIR)],rdx
    lea rdx,[rcx+PFO_EINFO]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,EINFO)],rdx
    lea rdx,[rcx+PFO_SLOT_W]
    mov [r9+PGF(MOE_HDN_Q5K_Y16,SLOT_W)],rdx
    mov edx,(PGGRID(MOE_HDN_Q5K_Y16) * 128)
    mov rdi,[pf_kva + rdi]
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
%ifdef DUMP_EINFO
    call pf_enq
    ; DUMP_EINFO (measurement only): this pass's EINFO {off, cnt}[256] -> stderr as "EINF" + 2048 B
    push rbx
    call pf_sync
    mov eax,1
    mov edi,2
    lea rsi,[pf_einfo_tag]
    mov edx,4
    syscall
    mov eax,1
    mov edi,2
    mov rsi,[pf_obo]
    add rsi,PFO_EINFO
    mov edx,2048
    syscall
    pop rbx
    ret
%elifdef DUMP_YMAX
    call pf_enq
    jmp pf_ymax                             ; Ypair / H of all rows, shared expert H of every piece
%else
    jmp pf_enq
%endif
%endif

; pf_pg_out: attn_out / ssm_out (Q4_0 2048 x 4096) on the MIX_Q8 rows -> BLOCK_OUT
pf_pg_out:
    lea r8,[rbx+PFA_MIX_Q8]
    lea r10,[rbx+PFA_BLOCK_OUT]
    PGSET r8, [r15+Q4Layer.attn_out], r10
%ifdef PF_H16
    PGGO PFK_G_OUT, H16_OUT, 1
%else
    PGGO PFK_G_OUT, OUT, 1
%endif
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
    ; blk.40 K and V (Q5_K 512 + 512) on the CUR_Q8 rows; the MTP K/V needs no q
    lea r8,[rbx+PFA_CUR_Q8]
    lea r10,[rbx+PFA_ATTN_K]
    lea r11,[rbx+PFA_ATTN_V]
    PGSET r8, [r15+Q4Layer.attn_k], r10, [r15+Q4Layer.attn_v], r11
    PGGO PFK_G_MTP_KV, MTP_KV, 1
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
