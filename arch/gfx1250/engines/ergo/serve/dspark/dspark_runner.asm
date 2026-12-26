; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/dspark/dspark_runner.asm
; Batched DSpark drafter step for the Ergo TP4 serving engine (4x gfx1250). Zero-libc NASM.
;
; Port of muse_cb_dflash2_step (muse_spark/serving/muse_batch_816b.asm) with the DFlash2 runner's
; Phase A / Phase B structure (muse_spark/dflash2/dflash2_runner.asm), BF16 v1 (no FP8 drafter
; weights, no dynamic conv), plus the DSpark Markov head and probabilistic draft sampling.
; Math: dspark/tools/dspark_ref_step.py (CPU numpy reference on the real checkpoint).
;
; Exports:
;   i32 ergo_cb_dspark_init(rdi = dspark dir, e.g. "/mnt/data/models/Ergo-dspark")
;       loads the checkpoint (safetensors_dspark.asm), allocates per GPU the workspace (635 MiB),
;       the context-KV rings (DSP_RING_TOTAL_BYTES: 10 GiB at window 32768) and a coherent GTT
;       metadata block, builds a BF16 copy of the target's F32 tok_embeddings in GPU 0 VRAM
;       mapped to all GPUs over xGMI (4 GiB; HF casts the embedding to the draft's BF16), and
;       loads the 9 drafter kernels from g_kern_dir (fallback build/). Call after ergo_cb_init.
;   void ergo_cb_dspark_capture(edi = layer, esi = M): tap capture from ergo_cb_forward
;   i32 ergo_cb_dspark_step_df(rdi = const CbDfArgs *): drop-in for ergo_cb_dflash2_step (the
;       serve layer's existing drafting flow); fills the DSpark extensions (taps, K = g_dsp_k,
;       sampling params from ergo_req_sampling[slot]) and calls:
;   i32 ergo_cb_dspark_step(rdi = const CbDsArgs *)        (dspark_consts.inc)
;       Phase A (n_ctx > 0): commit the context K/V of n_ctx accepted target positions:
;         A1 k_cb_df_taps_pack mode 2 (TP4): taps_bf16[g][ctx_src_idx[i]][g*10240 .. +10239]
;            -> CTX_TAPS [n_ctx, 10240]  (the fc input-column slice of GPU g)
;         A2 fc GEMM [n_ctx,10240] x fc[8192,10240]^T -> BF16 partial cb_p2p_a[g]; Lamport AR
;            -> br_f32 [n_ctx, 8192] (Ergo workspace)
;         A3 k_df_dyn_conv_res_rmsnorm as plain RMSNorm (identity conv: x_ar = zeros):
;            CTX_H_BF16 = bf16(hidden_norm(br))
;         A4 per layer: kv GEMM -> KV_OUT f32 [n_ctx, 512]; k_dsp_qkv_rope_ring mode 0: k_norm,
;            NeoX RoPE at seq_pos, BF16 into ring[slot][seq_pos & (W-1)] (K and V)
;       Phase B (c_draft > 0): M = 8 * c_draft rows, one 8-row slot per request:
;            rows [anchor, mask(4) x 7] at positions ring_end + 0..7; K live rows (args.K)
;         B1 k_cb_embed_lookup over the BF16 embedding table -> X_F32
;         B2 per layer l (5): RMSNorm(input_ln) -> QKV GEMM (N 2560) -> k_dsp_qkv_rope_ring
;            mode 1 (q/k norm + RoPE; Q f32, block K/V BF16) -> k_dsp_gqa_splitkv (ring window +
;            the K live block keys, causal inside the block) -> k_cb_df_gqa_splitkv_merge_fp8 (BF16) ->
;            o_proj GEMM -> AR -> residual add + RMSNorm(post_attn_ln) -> gate;up GEMM (N 8192,
;            stacked) -> k_df_swiglu_gu_bf16 -> down GEMM -> AR -> residual add + RMSNorm(next
;            input_ln, or the final norm after layer 4 -> HID_BF16)
;         B3 base logits: HID_BF16 [M, 8192] x output.weight shard [65536, 8192]^T -> LOGITS f32
;         B4 Markov + sampling, s = 0 .. K-1 (sequential):
;            k_dsp_markov_bias: LOGITS[r*8+s] += W2_shard . W1[prev_r] (prev_0 = anchor)
;            k_cb_lmhead_sample_topk_ergo over those c rows (row stride 8 * 256 KiB)
;            sync; ergo_sample_merge_host (temperature, top_p, RNG(seed ^ DSP_DRAFT_SEED_XOR,
;            pos = ring_end + s)) -> draft[r][s] -> out_draft_ids[r*8+1+s] (row 0 = anchor, the
;            Muse layout the serve layer verifies), next prev
;       eax = 0, -5 (GPU sync timeout), -22 (bad args), -38 (not initialised)
;
; Needs from ergo_batch.asm (add `global` lines; see DSPARK.md): cb_get_ws, cb_alloc_ka,
; cb_disp_gemm_bf16_opt, cb_ar_8k_bf16_to_f32, cb_p2p_a. ERGO_WS_BR_F32 below must equal
; CbGpuWs.br_f32 (0x30 on 2026-12-18).
;
; v1 limits / TODO (DSPARK.md): confidence head not computed on GPU (reference only);
; out_draft_logp = 0 (acceptance = target sample == draft, exact without q); all 8 slot rows go
; through the GEMMs and the LM head (K live); drafter KV is not part of the radix cache / host
; offload (a resumed session re-commits only the context it prefills).
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "dspark_consts.inc"
%include "ergo_sample.inc"

%define SYS_read                0
%define SYS_open                2
%define SYS_close               3
%define SYS_fstat               5
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define ERGO_WS_BR_F32          0x30            ; CbGpuWs.br_f32 (ergo_batch.asm)
%define DSP_MAX_GPUS            8
%define DSP_DRAFT_SEED_XOR      0x5D5A9C0F3B1E7D29 ; draft RNG domain (differs from target sampling)
%define DSP_ROW_BYTES           (DSP_VOCAB_PER_GPU * 4)          ; 262144
%define DSP_EMBED_BYTES         (DSP_VOCAB * DSP_HIDDEN * 2)     ; 4 GiB
%define DSP_SM_PREV             DSP_SM_E_ROWS   ; u32[8 steps][64] Markov prev ids
%define DSP_SM_SPLITS_MAX       32

; kernel ids
%define DSK_TAPS_PACK           0
%define DSK_QKV_ROPE_RING       1
%define DSK_GQA_SPLITKV         2
%define DSK_GQA_MERGE           3
%define DSK_RES_RMSNORM         4
%define DSK_SWIGLU_GU           5
%define DSK_MARKOV_BIAS         6
%define DSK_SAMPLE_TOPK         7
%define DSK_EMBED_LOOKUP        8
%define DSK_REQUIRED            9               ; ids below: always loaded; the others with their switch
%define DSK_ATTN2               9
%define DSK_ATTN2_MERGE         10
%define DSK_MARKOV_WMMA         11
%define DSK_FINAL_NORM          12
%define DSK_TRUNK_NORM          13
%define DSK_COUNT               14

; --dsp-attn2 (dsp_build_map)
%define DSP_AT_WG               1024            ; attention workgroups a step, at most
%define DSP_AT_TMIN             8               ; tiles of 32 keys a split, at least
%define DSP_AT_MCH              20              ; splits a merge wave loads at once (CH in gen_dsp_attn_bf16.py)
%define DSP_AT_NW_MAX           8               ; waves a merge workgroup, at most
%if DSP_AT_WG * 32768 > DSP_WS_MLPART - DSP_WS_OPART
%error "DSP_WS_OPART holds fewer partials than DSP_AT_WG"
%endif

extern cb_get_ws
extern cb_alloc_ka
extern cb_disp_gemm_bf16_opt
extern cb_ar_8k_bf16_to_f32
extern cb_p2p_a
extern cb_df_overlap_fn
extern ergo_req_sampling
extern g_n_gpus
extern g_kern_dir
extern g_ergo_output_w
extern g_ergo_embed_host
extern muse_print_str
extern ergo_sample_merge_host
extern ergo_fast_topk
extern dsp_st_load_model_dir
extern dsp_st_get_layer
extern g_dsp_fc
extern g_dsp_hidden_norm
extern g_dsp_final_norm
extern g_dsp_markov_w1
extern g_dsp_markov_w2
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_set_inst_pref
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all

section .rodata
%defstr DSP_WINDOW_TEXT DSP_WINDOW
dk_00: db 'k_cb_df_taps_pack.bin',0
dk_01: db 'k_dsp_qkv_rope_ring.bin',0
dk_02: db 'k_dsp_gqa_splitkv.bin',0
dk_03: db 'k_cb_df_gqa_splitkv_merge_fp8.bin',0
dk_04: db 'k_df_dyn_conv_res_rmsnorm.bin',0
dk_05: db 'k_df_swiglu_gu_bf16.bin',0
dk_06: db 'k_dsp_markov_bias.bin',0
dk_07: db 'k_cb_lmhead_sample_topk_ergo.bin',0
dk_08: db 'k_cb_embed_lookup.bin',0
dk_09: db 'k_dsp_attn_bf16.bin',0
dk_10: db 'k_dsp_attn_merge_bf16.bin',0
dk_11: db 'k_dsp_markov_wmma.bin',0
dk_12: db 'k_dsp_final_norm.bin',0
dk_13: db 'k_dsp_trunk_norm.bin',0
dk_07_hist: db 'k_cb_lmhead_topk_hist_ergo.bin',0
align 8
dsp_kname_tbl: dq dk_00, dk_01, dk_02, dk_03, dk_04, dk_05, dk_06, dk_07, dk_08, dk_09, dk_10, dk_11, dk_12, dk_13
dsp_opt_tbl:   dq g_dsp_fast_markov, DSK_MARKOV_WMMA    ; switch, the image it needs
               dq g_dsp_lm_rows, DSK_FINAL_NORM
               dq g_dsp_fast_norm, DSK_TRUNK_NORM
               dq 0
s_dsp_dir2:    db 'build/',0
m_dsp_ok:      db 'DSPARK: drafter ready (5 layers, window ', DSP_WINDOW_TEXT, ', TP4)',10,0
m_dsp_kerr:    db 'DSPARK FATAL: missing kernel: ',0
m_dsp_a2on:    db 'DSPARK: attention by k_dsp_attn_bf16 (--dsp-attn2)',10,0
m_dsp_a2off:   db 'DSPARK: --dsp-attn2 has no effect, its kernels did not load',10,0
m_dsp_kwarn:   db 'DSPARK WARNING: kernel not loaded, its switch is off: ',0
m_dsp_err:     db 'DSPARK FATAL: init failed',10,0
m_dsp_nl:      db 10,0

section .bss
alignb 8
global g_dsp_ws
global g_dsp_rings
global g_dsp_sm
global g_dsp_embed_bf16
global g_dsp_inited
g_dsp_ws:          resq DSP_MAX_GPUS
g_dsp_rings:       resq DSP_MAX_GPUS
g_dsp_sm:          resq 1
g_dsp_embed_bf16:  resq 1
g_dsp_inited:      resd 1
global g_dsp_taps
global g_dsp_k
global g_dsp_smd_on
g_dsp_taps:        resq DSP_MAX_GPUS   ; bf16[4096, 40960] tap rows of the current target forward
g_dsp_k:           resd 1              ; drafts per request for the CbDfArgs entry (0 = 6)
dsp_ovl_done:      resd 1
alignb 8
dsp_df_args:       resb CbDsArgs_size
dsp_df_temps:      resd DSP_MAX_REQS
dsp_df_top_p:      resd DSP_MAX_REQS
dsp_df_seeds:      resq DSP_MAX_REQS
alignb 8
global dsp_kern
dsp_kern:          resq (DSP_MAX_GPUS * DSK_COUNT)
dsp_attn2_ok:      resd 1              ; both --dsp-attn2 kernels are loaded on every GPU
dsp_ids:           resd DSP_MAX_REQS
dsp_sargs:         resb ErgoSampleArgs_size
dsp_path:          resb 512
dsp_stat:          resb STAT_BUF_SIZE

section .data
; 1: kernels read the step metadata (ctx idx/meta, tok ids, slots, base pos, temps, Markov prev ids)
; from a per-GPU VRAM mirror the host fills over the BAR (DSP_WS_SMD); 0: from the GTT block, over
; PCIe. --dsp-smd 0|1.
g_dsp_smd_on:      dd 1
; 1: context attention by k_dsp_attn_bf16 + k_dsp_attn_merge_bf16, 0: by k_dsp_gqa_splitkv + its merge. --dsp-attn2 0|1, read
; at init (loads the kernels) and at every step.
global g_dsp_attn2
g_dsp_attn2:       dd 1
; 1: k_dsp_markov_wmma adds the Markov bias, 0: k_dsp_markov_bias. Read by ergo_cb_dspark_init, which
; clears it when the image is missing.
global g_dsp_fast_markov
g_dsp_fast_markov: dd 1
; 1: the final norm and the LM head run on the K drafted rows of a request, packed; the logit rows of a
; request are then K rows apart. 0: on all 8 slot rows. Cleared like g_dsp_fast_markov.
global g_dsp_lm_rows
g_dsp_lm_rows:     dd 1
; 1: dsp_norm runs k_dsp_trunk_norm, 0: k_df_dyn_conv_res_rmsnorm. Same bits. Cleared like g_dsp_fast_markov.
global g_dsp_fast_norm
g_dsp_fast_norm:   dd 1
dsp_topk_lds:      dd 1536                      ; LDS bytes of the DSK_SAMPLE_TOPK image
global dsp_kern_count
dsp_kern_count:    dd DSK_COUNT                 ; dsp_kern entries a GPU, for the kernel stamps

section .text

; rdx = metadata base for GPU-side reads of GPU ebx (VRAM mirror or GTT)
%macro SMB_RDX 0
    mov     rdx, [g_dsp_sm]
    cmp     dword [g_dsp_smd_on], 0
    je      %%h
    mov     rdx, [g_dsp_ws + rbx*8]
    add     rdx, DSP_WS_SMD
%%h:
%endmacro
global ergo_cb_dspark_init
global ergo_cb_dspark_step
global ergo_cb_dspark_step_df
global ergo_cb_dspark_capture

; ----------------------------------------------------------------------------
; helpers
; kernel-stamp phase of the dispatches that follow (0x60 + n; ergo_kstamp_dsp)
extern g_stamp_tag
%macro DTAG 1
    mov     dword [g_stamp_tag], (0xFF60 + %1)
%endmacro

; ----------------------------------------------------------------------------
; dsp_ka(edi = g, esi = bytes) -> rax = zeroed VRAM kernarg block
dsp_ka:
    push    rsi
    call    cb_alloc_ka
    pop     rcx
    push    rax
    mov     rdi, rax
    xor     eax, eax
    rep     stosb
    pop     rax
    ret

; dsp_enq(edi = g, esi = kid, rdx = ka, ecx = grid_x, r8d = block_x, r9d = lds)
dsp_enq:
    imul    eax, edi, DSK_COUNT
    add     eax, esi
    lea     r10, [dsp_kern]
    mov     rsi, [r10 + rax*8]
    jmp     kfd_mgpu_enqueue

; dsp_enq_sys: same, system-scope acquire (first kernel after host metadata writes)
dsp_enq_sys:
    imul    eax, edi, DSK_COUNT
    add     eax, esi
    lea     r10, [dsp_kern]
    mov     rsi, [r10 + rax*8]
    jmp     kfd_mgpu_enqueue_sys

; dsp_gemm(edi = g, rsi = C, rdx = A, rcx = B, r8d = M, r9d = N, r10d = K, r11d = out_bf16)
dsp_gemm:
    sub     rsp, 24
    mov     [rsp + 0], r10d
    mov     [rsp + 8], r11d
    call    cb_disp_gemm_bf16_opt
    add     rsp, 24
    ret

; dsp_norm(edi = g, rsi = y_bf16, rdx = x_ar, rcx = res_x (in place), r8 = w_bf16, r9d = B)
; res_x += x_ar; y = bf16(RMSNorm(res_x) * w), eps 1e-12. k_df_dyn_conv_res_rmsnorm with the
; identity conv (base[1][0] = 1.0, base[1][1] = 0, dyn = 0): acc = 1 * x_t + 0 * x_{t-1}.
dsp_norm:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     ebp, r9d
    cmp     dword [g_dsp_fast_norm], 0
    jne     .trunk
    mov     esi, 96
    call    dsp_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x10], r13
    mov     rdx, [g_dsp_ws + rbx*8]
    lea     rcx, [rdx + DSP_WS_ZERO_DYN]
    mov     [rax + 0x18], rcx
    lea     rcx, [rdx + DSP_WS_IDENT_BASE]
    mov     [rax + 0x20], rcx
    mov     [rax + 0x28], r14
    mov     [rax + 0x30], r15
    mov     [rax + 0x38], ebp
    mov     dword [rax + 0x3C], DSP_RMS_EPS_F32
    mov     esi, DSK_RES_RMSNORM
.enq:
    mov     edi, ebx
    mov     rdx, rax
    mov     ecx, ebp
    shl     ecx, 8                  ; B * 256
    mov     r8d, 256
    mov     r9d, 32
    call    dsp_enq
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.trunk:
    mov     esi, 48
    call    dsp_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     [rax + 0x18], r15
    mov     dword [rax + 0x28], DSP_RMS_EPS_F32
    mov     esi, DSK_TRUNK_NORM
    jmp     .enq

; dsp_br(edi = g) -> rax = Ergo ws br_f32 of GPU g (all-reduce destination)
dsp_br:
    call    cb_get_ws
    mov     rax, [rax + ERGO_WS_BR_F32]
    ret

; ----------------------------------------------------------------------------
; kernel loading: g_kern_dir/<name>, fallback build/<name>; image + 16 KiB guard in exec VRAM
; ----------------------------------------------------------------------------
dsp_strcat:                         ; rdi = dst, rsi = src -> rax = end
    mov     rax, rdi
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .done
    mov     [rax], dl
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    mov     byte [rax], 0
    ret

dsp_open_kern:                      ; r12 = name -> rax = fd or < 0
    mov     rsi, [g_kern_dir]
    test    rsi, rsi
    jz      .fallback
    lea     rdi, [dsp_path]
    call    dsp_strcat
    mov     byte [rax], '/'
    lea     rdi, [rax + 1]
    mov     rsi, r12
    call    dsp_strcat
    lea     rdi, [dsp_path]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .ret
.fallback:
    lea     rdi, [dsp_path]
    lea     rsi, [s_dsp_dir2]
    call    dsp_strcat
    mov     rdi, rax
    mov     rsi, r12
    call    dsp_strcat
    lea     rdi, [dsp_path]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
.ret:
    ret

; dsp_load_kern(edi = kid) -> eax = 0 / -1. One image per GPU.
dsp_load_kern:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r15d, edi
    lea     rax, [dsp_kname_tbl]
    mov     r12, [rax + rdi*8]
    cmp     edi, DSK_SAMPLE_TOPK
    jne     .open
    cmp     dword [ergo_fast_topk], 0
    je      .open
    mov     r14, r12
    lea     r12, [dk_07_hist]
    call    dsp_open_kern
    mov     dword [dsp_topk_lds], ERGO_TOPK_HIST_LDS
    test    rax, rax
    jns     .opened
    lea     rdi, [m_dsp_kwarn]
    call    muse_print_str
    mov     rdi, r12
    call    muse_print_str
    lea     rdi, [m_dsp_nl]
    call    muse_print_str
    mov     dword [dsp_topk_lds], 1536      ; the table's image has the same interface
    mov     r12, r14
.open:
    call    dsp_open_kern
    test    rax, rax
    jns     .opened
    lea     rdi, [m_dsp_kerr]
    lea     rax, [m_dsp_kwarn]
    cmp     r15d, DSK_REQUIRED
    cmovae  rdi, rax
    call    muse_print_str
    mov     rdi, r12
    call    muse_print_str
    lea     rdi, [m_dsp_nl]
    call    muse_print_str
    mov     eax, -1
    jmp     .ret
.opened:
    mov     rbp, rax                ; fd
    mov     rdi, rax
    lea     rsi, [dsp_stat]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .err
    mov     r13, [dsp_stat + STAT_ST_SIZE_OFF]
    cmp     r13, 256
    jb      .err
    xor     ebx, ebx
.g:
    cmp     ebx, [g_n_gpus]
    jge     .done
    ; +32 KiB zeroed guard, as cb_load_kern_one: instruction prefetch reads past s_endpgm (a 4 KiB guard
    ; faulted at code + 20 KiB on 12-17) and two of these images are unpadded
    lea     rsi, [r13 + 32768 + 4095]
    and     rsi, ~4095
    mov     [rsp + 0], rsi
    mov     edi, ebx
    mov     edx, (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err
    mov     r14, rax
    lea     rdi, [r14 + r13]        ; zero [size, alloc)
    mov     rcx, [rsp + 0]
    sub     rcx, r13
    xor     eax, eax
    rep     stosb
    ; pread the whole file into the image (lseek-free: reopen offset via pread64 = 17)
    mov     rdi, rbp
    mov     rsi, r14
    mov     rdx, r13
    xor     r10d, r10d
    mov     eax, 17                 ; SYS_pread64
    syscall
    cmp     rax, r13
    jne     .err
    mov     rdi, r14
    mov     rsi, r13
    call    kfd_mgpu_set_inst_pref
    sfence
    imul    eax, ebx, DSK_COUNT
    add     eax, r15d
    lea     rcx, [dsp_kern]
    mov     [rcx + rax*8], r14
    inc     ebx
    jmp     .g
.done:
    mov     rdi, rbp
    mov     eax, SYS_close
    syscall
    xor     eax, eax
    jmp     .ret
.err:
    mov     rdi, rbp
    mov     eax, SYS_close
    syscall
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 ergo_cb_dspark_init(rdi = dspark dir)
; ----------------------------------------------------------------------------
ergo_cb_dspark_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cmp     dword [g_dsp_inited], 0
    jne     .ok

    mov     esi, [g_n_gpus]
    mov     edx, DSP_N_SHARDS
    call    dsp_st_load_model_dir
    test    rax, rax
    js      .err

    ; kernels
    xor     ebx, ebx
.k:
    cmp     ebx, DSK_REQUIRED
    jge     .k_done
    mov     edi, ebx
    call    dsp_load_kern
    test    eax, eax
    js      .err
    inc     ebx
    jmp     .k
.k_done:
    cmp     dword [g_dsp_attn2], 0
    je      .k2_done
%if DSP_KV_PER_GPU == 2 && DSP_Q_PER_GPU == 16
.k2:
    cmp     ebx, DSK_ATTN2_MERGE + 1
    jge     .k2_ok
    mov     edi, ebx
    call    dsp_load_kern
    test    eax, eax
    js      .k2_off
    inc     ebx
    jmp     .k2
.k2_ok:
    mov     dword [dsp_attn2_ok], 1
    lea     rdi, [m_dsp_a2on]
    jmp     .k2_msg
%endif
.k2_off:
    lea     rdi, [m_dsp_a2off]
.k2_msg:
    call    muse_print_str
.k2_done:
    lea     rbx, [dsp_opt_tbl]
.k_opt:
    mov     rbp, [rbx]
    test    rbp, rbp
    jz      .k_opt_done
    cmp     dword [rbp], 0
    je      .k_next
    mov     edi, [rbx + 8]
    call    dsp_load_kern
    test    eax, eax
    jns     .k_next
    mov     dword [rbp], 0
.k_next:
    add     rbx, 16
    jmp     .k_opt
.k_opt_done:

    ; metadata block (coherent GTT, all GPUs)
    mov     rdi, DSP_SM_TOTAL
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .err
    mov     [g_dsp_sm], rax
    mov     rdi, rax
    mov     ecx, DSP_SM_TOTAL
    xor     eax, eax
    rep     stosb

    ; per GPU: workspace + rings
    xor     ebx, ebx
.g:
    cmp     ebx, [g_n_gpus]
    jge     .g_done
    mov     edi, ebx
    mov     rsi, DSP_WS_TOTAL_BYTES
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err
    mov     [g_dsp_ws + rbx*8], rax
    mov     r12, rax
    ; zero ZERO_F32 .. end (zeros + identity base), then base[1][0][:] = 1.0 bf16
    lea     rdi, [r12 + DSP_WS_ZERO_F32]
    mov     rcx, DSP_WS_TOTAL_BYTES - DSP_WS_ZERO_F32
    xor     eax, eax
    rep     stosb
    lea     rdi, [r12 + DSP_WS_IDENT_BASE + 2 * DSP_HIDDEN * 2]
    mov     ecx, DSP_HIDDEN
    mov     ax, 0x3F80
    rep     stosw

    mov     edi, ebx
    mov     rsi, DSP_RING_TOTAL_BYTES
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err
    mov     [g_dsp_rings + rbx*8], rax
    mov     r13, rax
    mov     edi, ebx
    mov     rsi, (DSP_MAX_CTX * DSP_FC_IN * 2)      ; 320 MiB
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err
    mov     [g_dsp_taps + rbx*8], rax
    xor     r14d, r14d
.l:
    cmp     r14d, DSP_N_LAYER
    jge     .l_done
    mov     edi, ebx
    mov     esi, r14d
    call    dsp_st_get_layer
    mov     rcx, r14
    mov     rdx, DSP_RING_LAYER_BYTES       ; 2 GiB: imm64 (imul imm32 would sign-extend)
    imul    rcx, rdx
    add     rcx, r13
    mov     [rax + DSparkLayer.k_ring], rcx
    mov     rdx, DSP_RING_HALF_BYTES
    add     rcx, rdx
    mov     [rax + DSparkLayer.v_ring], rcx
    inc     r14d
    jmp     .l
.l_done:
    inc     ebx
    jmp     .g
.g_done:

    ; BF16 embedding table on GPU 0, mapped to all GPUs (RNE from the target's F32 mmap)
    xor     edi, edi
    mov     rsi, DSP_EMBED_BYTES
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .err
    mov     [g_dsp_embed_bf16], rax
    mov     rdi, rax
    mov     rsi, [g_ergo_embed_host]
    test    rsi, rsi
    jz      .err
    mov     rcx, (DSP_VOCAB * DSP_HIDDEN)
.cv:
    mov     eax, [rsi]
    mov     edx, eax
    shr     edx, 16
    and     edx, 1
    add     eax, 0x7FFF
    add     eax, edx
    shr     eax, 16
    mov     [rdi], ax
    add     rsi, 4
    add     rdi, 2
    dec     rcx
    jnz     .cv

    mov     dword [g_dsp_inited], 1
    lea     rdi, [m_dsp_ok]
    call    muse_print_str
.ok:
    xor     eax, eax
    jmp     .ret
.err:
    lea     rdi, [m_dsp_err]
    call    muse_print_str
    mov     eax, -12
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; dsp_sync -> rax (0 ok): the first sync of a step runs the serve layer's deferred SSE flush
; (cb_df_overlap_fn, Muse contract: called once after the drafter's kick, before its sync)
dsp_sync:
    sub     rsp, 8
    cmp     dword [dsp_ovl_done], 0
    jne     .s
    mov     dword [dsp_ovl_done], 1
    mov     rax, [cb_df_overlap_fn]
    test    rax, rax
    jz      .s
    call    kfd_mgpu_kick_all
    call    [cb_df_overlap_fn]
.s:
    call    kfd_mgpu_sync_all
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void ergo_cb_dspark_capture(edi = target layer il, esi = M)
; Called by ergo_cb_forward after layer il's FFN tail when CbFwdArgs.capture_taps != 0: on a tap
; layer (1, 16, 31, 46, 61) packs the F32 residual x_hidden [M, 8192] of every GPU as BF16 into
; g_dsp_taps[g][m][tap * 8192 ..] (k_cb_df_taps_pack mode 0). No-op on other layers / before init.
; ----------------------------------------------------------------------------
ergo_cb_dspark_capture:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    cmp     dword [g_dsp_inited], 0
    je      .r
    mov     r13d, esi
    mov     r12d, -1
    cmp     edi, DSP_TAP_0
    jne     .t1
    mov     r12d, 0
.t1:
    cmp     edi, DSP_TAP_1
    jne     .t2
    mov     r12d, 1
.t2:
    cmp     edi, DSP_TAP_2
    jne     .t3
    mov     r12d, 2
.t3:
    cmp     edi, DSP_TAP_3
    jne     .t4
    mov     r12d, 3
.t4:
    cmp     edi, DSP_TAP_4
    jne     .t5
    mov     r12d, 4
.t5:
    test    r12d, r12d
    js      .r
    xor     ebx, ebx
.g:
    cmp     ebx, [g_n_gpus]
    jge     .r
    mov     edi, ebx
    call    cb_get_ws
    mov     r14, [rax + 0]                          ; CbGpuWs.x_hidden (F32 residual)
    mov     edi, ebx
    mov     esi, 40
    call    dsp_ka
    mov     rdx, [g_dsp_taps + rbx*8]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], r14
    mov     [rax + 0x18], r13d                      ; count = M
    mov     [rax + 0x1C], r12d                      ; tap_idx
    mov     ecx, r13d
    shl     ecx, 10                                 ; M * 16 * 64
    mov     edi, ebx
    mov     esi, DSK_TAPS_PACK
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    dsp_enq
    inc     ebx
    jmp     .g
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; i32 ergo_cb_dspark_step_df(rdi = const CbDfArgs *)  -- drop-in for ergo_cb_dflash2_step
; Extends the serve layer's CbDfArgs with taps = g_dsp_taps, K = g_dsp_k (0 -> 6), and per-request
; temperature / top_p / seed from ergo_req_sampling[slot] (ergo_serve.asm).
; ----------------------------------------------------------------------------
ergo_cb_dspark_step_df:
    push    rbx
    lea     rdx, [dsp_df_args]
    mov     rsi, rdi
    mov     rdi, rdx
    mov     ecx, CbDsArgs.taps_bf16                 ; = CbDfArgs_size (56): shared prefix
    rep     movsb
    lea     rdx, [dsp_df_args]
    lea     rax, [g_dsp_taps]
    mov     [rdx + CbDsArgs.taps_bf16], rax
    mov     eax, [g_dsp_k]
    mov     [rdx + CbDsArgs.K], eax
    mov     dword [rdx + CbDsArgs.flags], 0
    lea     rax, [dsp_df_temps]
    mov     [rdx + CbDsArgs.temps], rax
    lea     rax, [dsp_df_top_p]
    mov     [rdx + CbDsArgs.top_p], rax
    lea     rax, [dsp_df_seeds]
    mov     [rdx + CbDsArgs.seeds], rax
    mov     qword [rdx + CbDsArgs.out_draft_logp], 0
    mov     qword [rdx + CbDsArgs.out_conf], 0
    mov     qword [rdx + CbDsArgs.out_q_logits], 0
    mov     r8, [rdx + CbDsArgs.req_slots]
    xor     ecx, ecx
.lp:
    cmp     ecx, [rdx + CbDsArgs.c_draft]
    jae     .go
    cmp     ecx, DSP_MAX_REQS
    jae     .go
    mov     eax, [r8 + rcx*8]
    and     eax, 0xFF                               ; req_slot
    shl     eax, 4                                  ; ErgoReqSampling 16 B
    lea     r9, [ergo_req_sampling]
    add     r9, rax
    mov     eax, [r9 + ErgoReqSampling.temperature]
    mov     [dsp_df_temps + rcx*4], eax
    mov     eax, [r9 + ErgoReqSampling.top_p]
    mov     [dsp_df_top_p + rcx*4], eax
    mov     rax, [r9 + ErgoReqSampling.seed]
    mov     [dsp_df_seeds + rcx*8], rax
    inc     ecx
    jmp     .lp
.go:
    lea     rdi, [dsp_df_args]
    call    ergo_cb_dspark_step
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dsp_build_map(rdi = const CbDsArgs *, rsi = map) -> eax = workgroups, edx = tiles a split T, ecx = waves a merge workgroup;
; eax = 0: no map, the step takes the other attention.
; Work map of k_dsp_attn_bf16 (records: gen/gen_dsp_attn_bf16.py). The context keys of a request, [max(ring_begin, ring_end -
; DSP_WINDOW), ring_end), are cut at the donor prefix; each part goes in splits of T tiles, T being the smallest number >=
; DSP_AT_TMIN that keeps the step within DSP_AT_WG workgroups.
; Self-contained (no relocations): tests/dsp_attn_test.py map runs these bytes on the CPU.
; ----------------------------------------------------------------------------
global dsp_build_map
global dsp_build_map_end
dsp_build_map:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8 * DSP_MAX_REQS + 8       ; a request: u32 tiles in the donor's ring, u32 tiles in its own
    mov     r12, [rdi + CbDsArgs.req_slots]
    mov     r13, [rdi + CbDsArgs.req_base_pos]
    mov     r14d, [rdi + CbDsArgs.c_draft]
    mov     rbp, rsi
    test    r14d, r14d
    jz      .no
    lea     r15d, [r14 + r14]               ; workgroups besides the full splits: 2 a block, 2 a part
    xor     ebx, ebx                        ; tiles of all parts
    xor     ecx, ecx
.part:
    mov     eax, [r13 + rcx*8]              ; ring_end
    test    eax, eax
    js      .no
    mov     edx, [r13 + rcx*8 + 4]          ; ring_begin
    mov     r8d, eax
    sub     r8d, DSP_WINDOW
    jae     .win
    xor     r8d, r8d
.win:
    cmp     r8d, edx
    cmovb   r8d, edx
    cmp     r8d, eax
    cmova   r8d, eax                        ; first key
    mov     r9d, [r12 + rcx*8 + 4]          ; donor prefix
    cmp     r9d, r8d
    cmovb   r9d, r8d
    cmp     r9d, eax
    cmova   r9d, eax                        ; first key from its own ring
    movzx   r10d, word [r12 + rcx*8]        ; slot | donor << 8
    mov     rdi, rcx
    shl     rdi, 5
    mov     [rbp + rdi + 8], r10d
    mov     [rbp + rdi + 12], r8d
    mov     [rbp + rdi + 16], r9d
    mov     [rbp + rdi + 20], eax
    mov     qword [rbp + rdi + 24], 0
    xor     edx, edx
    cmp     r9d, r8d
    je      .donor_ok
    lea     edx, [r9 + 31]
    shr     edx, 5
    shr     r8d, 5
    sub     edx, r8d
    add     r15d, 2
.donor_ok:
    mov     [rsp + rcx*8], edx
    add     ebx, edx
    xor     edx, edx
    cmp     eax, r9d
    je      .own_ok
    lea     edx, [rax + 31]
    shr     edx, 5
    shr     r9d, 5
    sub     edx, r9d
    add     r15d, 2
.own_ok:
    mov     [rsp + rcx*8 + 4], edx
    add     ebx, edx
    inc     ecx
    cmp     ecx, r14d
    jb      .part

    mov     r8d, DSP_AT_WG
    sub     r8d, r15d
    jle     .no
    lea     eax, [r8 + rbx*2 - 1]
    xor     edx, edx
    div     r8d
    mov     r8d, DSP_AT_TMIN
    cmp     eax, r8d
    cmova   r8d, eax                        ; T
    xor     r9d, r9d                        ; workgroups
    xor     r10d, r10d                      ; most splits of a kv head
    xor     ecx, ecx
.rec:
    mov     rdi, rcx
    shl     rdi, 5
    mov     [rbp + rdi], r9d
    mov     eax, [rsp + rcx*8]
    lea     eax, [rax + r8 - 1]
    xor     edx, edx
    div     r8d
    mov     r11d, eax                       ; splits in the donor's ring
    mov     eax, [rsp + rcx*8 + 4]
    lea     eax, [rax + r8 - 1]
    xor     edx, edx
    div     r8d                             ; splits in its own
    lea     edx, [r11 + rax + 1]            ; + the block
    cmp     edx, r10d
    cmova   r10d, edx
    lea     r9d, [r9 + rdx*2]
    shl     eax, 16
    or      eax, r11d
    mov     [rbp + rdi + 4], eax
    inc     ecx
    cmp     ecx, r14d
    jb      .rec
    mov     edx, 32                         ; the kernel reads 32 records, 64 for more than 32 requests
    mov     eax, DSP_MAX_REQS
    cmp     ecx, edx
    cmova   edx, eax
.fill:
    cmp     ecx, edx
    jae     .filled
    mov     rdi, rcx
    shl     rdi, 5
    mov     dword [rbp + rdi], -1
    inc     ecx
    jmp     .fill
.filled:
    lea     eax, [r10 + DSP_AT_MCH - 1]
    xor     edx, edx
    mov     ecx, DSP_AT_MCH
    div     ecx
    mov     ecx, DSP_AT_NW_MAX
    cmp     eax, ecx
    cmovb   ecx, eax
    mov     edx, r8d
    mov     eax, r9d
    jmp     .out
.no:
    xor     eax, eax
.out:
    add     rsp, 8 * DSP_MAX_REQS + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
dsp_build_map_end:

; ----------------------------------------------------------------------------
; i32 ergo_cb_dspark_step(rdi = const CbDsArgs *)
; ----------------------------------------------------------------------------
; stack locals
%define L_ARGS      0       ; q CbDsArgs*
%define L_NCTX      8       ; d
%define L_C         12      ; d
%define L_M         16      ; d  8 * c
%define L_K         20      ; d
%define L_SPLITS    24      ; d
%define L_LAYER     28      ; d
%define L_STEP      32      ; d
%define L_A2WG      36      ; d  --dsp-attn2: attention workgroups, 0 = this step takes k_dsp_gqa_splitkv
%define L_TMP       40      ; q
%define L_A2T       48      ; d  tiles a split
%define L_A2NW      52      ; d  waves a merge workgroup
%define L_LM_M      56      ; d  rows of the LM head
%define L_LM_STRIDE 60      ; d  bytes between the logit rows of two requests
%define L_SIZE      72

ergo_cb_dspark_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, L_SIZE
    mov     [rsp + L_ARGS], rdi
    mov     r12, rdi
    mov     dword [rsp + L_A2WG], 0
    mov     dword [dsp_ovl_done], 0
    mov     eax, -38
    cmp     dword [g_dsp_inited], 0
    je      .ret

    mov     eax, [r12 + CbDsArgs.n_ctx]
    cmp     eax, DSP_MAX_CTX
    ja      .einval
    mov     [rsp + L_NCTX], eax
    mov     ecx, [r12 + CbDsArgs.c_draft]
    cmp     ecx, DSP_MAX_REQS
    ja      .einval
    mov     [rsp + L_C], ecx
    shl     ecx, DSP_BLOCK_SHIFT
    mov     [rsp + L_M], ecx
    mov     eax, [r12 + CbDsArgs.K]
    test    eax, eax
    jnz     .k_set
    mov     eax, DSP_K_DEFAULT
.k_set:
    cmp     eax, DSP_BLOCK_SLOT - 1 ; out_draft_ids rows hold [anchor, K drafts]: K <= 7 (K = 8 overran
    ja      .einval                 ; into the next request's anchor; agy 12-21)
    mov     [rsp + L_K], eax
    mov     ecx, DSP_BLOCK_SLOT
    cmp     dword [g_dsp_lm_rows], 0
    cmovne  ecx, eax                ; rows of a request in HID_BF16 and LOGITS
    imul    eax, ecx, DSP_ROW_BYTES
    mov     [rsp + L_LM_STRIDE], eax
    imul    ecx, [rsp + L_C]
    mov     [rsp + L_LM_M], ecx
    mov     eax, [rsp + L_NCTX]
    or      eax, [rsp + L_C]
    jz      .ok

    ; ---- host metadata into GTT ----
    mov     r13, [g_dsp_sm]
    mov     ecx, [rsp + L_NCTX]
    test    ecx, ecx
    jz      .md_b
    lea     rdi, [r13 + DSP_SM_CTX_IDX]
    mov     rsi, [r12 + CbDsArgs.ctx_src_idx]
    rep     movsd
    mov     ecx, [rsp + L_NCTX]
    lea     rdi, [r13 + DSP_SM_CTX_META]
    mov     rsi, [r12 + CbDsArgs.ctx_tok_meta]
    rep     movsq
.md_b:
    mov     ecx, [rsp + L_C]
    test    ecx, ecx
    jz      .md_done
    lea     rdi, [r13 + DSP_SM_SLOTS]
    mov     rsi, [r12 + CbDsArgs.req_slots]
    rep     movsq
    mov     ecx, [rsp + L_C]
    lea     rdi, [r13 + DSP_SM_BASEPOS]
    mov     rsi, [r12 + CbDsArgs.req_base_pos]
    rep     movsq
    ; token ids [anchor, mask x 7]; temps (0 = greedy when flags bit0); n_splits from the
    ; longest live window
    mov     rsi, [r12 + CbDsArgs.cur_toks]
    lea     rdi, [r13 + DSP_SM_TOK_IDS]
    xor     ecx, ecx
    xor     r8d, r8d                ; max ring length
.mk:
    cmp     ecx, [rsp + L_C]
    jge     .mk_done
    mov     eax, [rsi + rcx*4]
    mov     [rdi], eax
    mov     eax, DSP_MASK_TOKEN_ID
    mov     [rdi + 4], eax
    mov     [rdi + 8], eax
    mov     [rdi + 12], eax
    mov     [rdi + 16], eax
    mov     [rdi + 20], eax
    mov     [rdi + 24], eax
    mov     [rdi + 28], eax
    add     rdi, 32
    ; temperature
    xor     eax, eax
    test    dword [r12 + CbDsArgs.flags], 1
    jnz     .t_set
    mov     r9, [r12 + CbDsArgs.temps]
    test    r9, r9
    jz      .t_set
    mov     eax, [r9 + rcx*4]
.t_set:
    mov     [r13 + DSP_SM_TEMPS + rcx*4], eax
    ; live ring length = ring_end - max(ring_begin, ring_end - W)
    mov     r9, [r12 + CbDsArgs.req_base_pos]
    mov     eax, [r9 + rcx*8]       ; ring_end
    mov     edx, [r9 + rcx*8 + 4]   ; ring_begin
    mov     r10d, eax
    sub     r10d, DSP_WINDOW
    jae     .w_ok
    xor     r10d, r10d
.w_ok:
    cmp     edx, r10d
    cmovb   edx, r10d
    sub     eax, edx
    jbe     .len0
    cmp     eax, r8d
    cmova   r8d, eax
.len0:
    inc     ecx
    jmp     .mk
.mk_done:
    ; n_splits: keys per split ~ 1024 (64 tiles of 16), 2..32
    mov     eax, 2
    cmp     r8d, 4096
    jb      .sp_ok
    mov     eax, 4
    cmp     r8d, 8192
    jb      .sp_ok
    mov     eax, 8
    cmp     r8d, 16384
    jb      .sp_ok
    mov     eax, 16
    cmp     r8d, 24576
    jb      .sp_ok
    mov     eax, DSP_SM_SPLITS_MAX
.sp_ok:
    mov     [rsp + L_SPLITS], eax
    cmp     dword [g_dsp_attn2], 0
    je      .md_done
    cmp     dword [dsp_attn2_ok], 0
    je      .md_done
    mov     rdi, r12
    lea     rsi, [r13 + DSP_SM_DMAP]
    call    dsp_build_map
    mov     [rsp + L_A2WG], eax
    mov     [rsp + L_A2T], edx
    mov     [rsp + L_A2NW], ecx
.md_done:
    sfence
    ; GPU-read metadata -> each GPU's VRAM mirror (same offsets)
    cmp     dword [g_dsp_smd_on], 0
    je      .smd_done
    xor     r11d, r11d
.smd_g:
    cmp     r11d, [g_n_gpus]
    jge     .smd_fence
    mov     r10, [g_dsp_ws + r11*8]
    add     r10, DSP_WS_SMD
    mov     r9, [g_dsp_sm]
    mov     ecx, [rsp + L_NCTX]
    lea     rsi, [r9 + DSP_SM_CTX_IDX]
    lea     rdi, [r10 + DSP_SM_CTX_IDX]
    rep     movsd
    mov     ecx, [rsp + L_NCTX]
    lea     rsi, [r9 + DSP_SM_CTX_META]
    lea     rdi, [r10 + DSP_SM_CTX_META]
    rep     movsq
    mov     ecx, (DSP_SM_TEMPS + 256 - DSP_SM_TOK_IDS) / 8
    lea     rsi, [r9 + DSP_SM_TOK_IDS]
    lea     rdi, [r10 + DSP_SM_TOK_IDS]
    rep     movsq
    cmp     dword [rsp + L_A2WG], 0
    je      .smd_nx
    mov     ecx, 32 * 32 / 8                ; the records the kernel reads
    mov     eax, DSP_MAX_REQS * 32 / 8
    cmp     dword [rsp + L_C], 32
    cmova   ecx, eax
    lea     rsi, [r9 + DSP_SM_DMAP]
    lea     rdi, [r10 + DSP_SM_DMAP]
    rep     movsq
.smd_nx:
    inc     r11d
    jmp     .smd_g
.smd_fence:
    sfence
.smd_done:

    ; ========================================================================
    ; PHASE A: context K/V commit
    ; ========================================================================
    cmp     dword [rsp + L_NCTX], 0
    je      .phase_b
    xor     ebx, ebx
.a1_g:
    cmp     ebx, [g_n_gpus]
    jge     .a1_ar
    mov     rbp, [g_dsp_ws + rbx*8]
    DTAG    0
    mov     edi, ebx
    mov     esi, 40
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_CTX_TAPS]
    mov     [rax + 0x00], rdx
    mov     rdx, [r12 + CbDsArgs.taps_bf16]
    mov     rdx, [rdx + rbx*8]
    mov     [rax + 0x08], rdx
    SMB_RDX
    add     rdx, DSP_SM_CTX_IDX
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + L_NCTX]
    mov     [rax + 0x18], ecx
    mov     [rax + 0x1C], ebx       ; tp_rank
    mov     dword [rax + 0x20], 2   ; mode 2: GPU g's 10240-column slice (TP4 build)
    imul    ecx, ecx, 1280          ; n_ctx * 20 * 64
    mov     edi, ebx
    mov     esi, DSK_TAPS_PACK
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    dsp_enq_sys
    ; fc GEMM -> BF16 partial
    DTAG    1
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    lea     rdx, [rbp + DSP_WS_CTX_TAPS]
    mov     rcx, [g_dsp_fc + rbx*8]
    mov     r8d, [rsp + L_NCTX]
    mov     r9d, DSP_HIDDEN
    mov     r10d, DSP_FC_IN_PER_GPU
    mov     r11d, 1
    call    dsp_gemm
    inc     ebx
    jmp     .a1_g
.a1_ar:
    DTAG    2
    call    kfd_mgpu_kick_all
    mov     edi, [rsp + L_NCTX]
    mov     esi, ERGO_WS_BR_F32
    call    cb_ar_8k_bf16_to_f32

    xor     ebx, ebx
.a3_g:
    cmp     ebx, [g_n_gpus]
    jge     .phase_b
    mov     rbp, [g_dsp_ws + rbx*8]
    mov     edi, ebx
    call    dsp_br
    mov     rcx, rax                ; res_x = fc output (in place)
    DTAG    3
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_CTX_H_BF16]
    lea     rdx, [rbp + DSP_WS_ZERO_F32]
    mov     r8, [g_dsp_hidden_norm + rbx*8]
    mov     r9d, [rsp + L_NCTX]
    call    dsp_norm
    xor     r14d, r14d
.a4_l:
    cmp     r14d, DSP_N_LAYER
    jge     .a4_next_g
    mov     edi, ebx
    mov     esi, r14d
    call    dsp_st_get_layer
    mov     r15, rax
    DTAG    4
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_KV_OUT]
    lea     rdx, [rbp + DSP_WS_CTX_H_BF16]
    mov     rcx, [r15 + DSparkLayer.kv_proj]
    mov     r8d, [rsp + L_NCTX]
    mov     r9d, (2 * DSP_KV_DIM_PER_GPU)
    mov     r10d, DSP_HIDDEN
    xor     r11d, r11d
    call    dsp_gemm
    DTAG    5
    mov     edi, ebx
    mov     esi, 80
    call    dsp_ka
    mov     rdx, [r15 + DSparkLayer.k_ring]
    mov     [rax + 0x08], rdx
    mov     rdx, [r15 + DSparkLayer.v_ring]
    mov     [rax + 0x10], rdx
    lea     rdx, [rbp + DSP_WS_KV_OUT]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + DSparkLayer.q_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + DSparkLayer.k_norm]
    mov     [rax + 0x28], rdx
    SMB_RDX
    add     rdx, DSP_SM_CTX_META
    mov     [rax + 0x30], rdx
    mov     ecx, [rsp + L_NCTX]
    mov     [rax + 0x38], ecx
    mov     dword [rax + 0x3C], 0                   ; n_q = 0: mode 0 (ring commit)
    mov     dword [rax + 0x40], DSP_KV_PER_GPU
    mov     dword [rax + 0x44], DSP_RING_STRIDE
    shl     ecx, 7                                  ; n_ctx * (2 * n_kv) * 32
    mov     edi, ebx
    mov     esi, DSK_QKV_ROPE_RING
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    dsp_enq
    inc     r14d
    jmp     .a4_l
.a4_next_g:
    inc     ebx
    jmp     .a3_g

    ; ========================================================================
    ; PHASE B: block forward
    ; ========================================================================
.phase_b:
    cmp     dword [rsp + L_C], 0
    je      .sync_ok
    xor     ebx, ebx
.b1_g:
    cmp     ebx, [g_n_gpus]
    jge     .b2
    mov     rbp, [g_dsp_ws + rbx*8]
    DTAG    6
    mov     edi, ebx
    mov     esi, 32
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_X_F32]
    mov     [rax + 0x00], rdx
    mov     rdx, [g_dsp_embed_bf16]
    mov     [rax + 0x08], rdx
    SMB_RDX
    add     rdx, DSP_SM_TOK_IDS
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], DSP_HIDDEN
    mov     ecx, [rsp + L_M]
    mov     [rax + 0x1C], ecx
    shl     ecx, 10                                 ; M * 16 * 64
    mov     edi, ebx
    mov     esi, DSK_EMBED_LOOKUP
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    dsp_enq_sys
    ; layer 0 input norm (x_ar = zeros)
    DTAG    7
    mov     edi, ebx
    xor     esi, esi
    call    dsp_st_get_layer
    mov     r8, [rax + DSparkLayer.input_layernorm]
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_XN_BF16]
    lea     rdx, [rbp + DSP_WS_ZERO_F32]
    lea     rcx, [rbp + DSP_WS_X_F32]
    mov     r9d, [rsp + L_M]
    call    dsp_norm
    inc     ebx
    jmp     .b1_g

.b2:
    call    kfd_mgpu_kick_all
    mov     dword [rsp + L_LAYER], 0
.b2_l:
    cmp     dword [rsp + L_LAYER], DSP_N_LAYER
    jge     .b3
    ; ---- attention sub-block, per GPU ----
    xor     ebx, ebx
.att_g:
    cmp     ebx, [g_n_gpus]
    jge     .att_ar
    mov     rbp, [g_dsp_ws + rbx*8]
    mov     edi, ebx
    mov     esi, [rsp + L_LAYER]
    call    dsp_st_get_layer
    mov     r15, rax
    ; QKV GEMM
    DTAG    8
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_QKV_F32]
    lea     rdx, [rbp + DSP_WS_XN_BF16]
    mov     rcx, [r15 + DSparkLayer.qkv_proj]
    mov     r8d, [rsp + L_M]
    mov     r9d, DSP_QKV_N_PER_GPU
    mov     r10d, DSP_HIDDEN
    xor     r11d, r11d
    call    dsp_gemm
    ; q/k norm + RoPE (mode 1)
    DTAG    9
    mov     edi, ebx
    mov     esi, 80
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_Q_F32]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_K_BLK]
    mov     [rax + 0x08], rdx
    lea     rdx, [rbp + DSP_WS_V_BLK]
    mov     [rax + 0x10], rdx
    lea     rdx, [rbp + DSP_WS_QKV_F32]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + DSparkLayer.q_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + DSparkLayer.k_norm]
    mov     [rax + 0x28], rdx
    SMB_RDX
    add     rdx, DSP_SM_BASEPOS
    mov     [rax + 0x30], rdx
    mov     ecx, [rsp + L_M]
    mov     [rax + 0x38], ecx
    mov     dword [rax + 0x3C], DSP_Q_PER_GPU
    mov     dword [rax + 0x40], DSP_KV_PER_GPU
    mov     dword [rax + 0x44], DSP_RING_STRIDE
    imul    ecx, ecx, ((DSP_Q_PER_GPU + 2 * DSP_KV_PER_GPU) * 32)
    mov     edi, ebx
    mov     esi, DSK_QKV_ROPE_RING
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    dsp_enq
    ; attention over the context ring + K live block keys -> partials per split, then their merge -> BF16 [M, 2048]
    cmp     dword [rsp + L_A2WG], 0
    je      .att_old
    DTAG    10
    mov     edi, ebx
    mov     esi, 80
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_OPART]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_MLPART]
    mov     [rax + 0x08], rdx
    lea     rdx, [rbp + DSP_WS_Q_F32]
    mov     [rax + 0x10], rdx
    lea     rdx, [rbp + DSP_WS_K_BLK]
    mov     [rax + 0x18], rdx
    lea     rdx, [rbp + DSP_WS_V_BLK]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + DSparkLayer.k_ring]
    mov     [rax + 0x28], rdx
    mov     rdx, [r15 + DSparkLayer.v_ring]
    mov     [rax + 0x30], rdx
    SMB_RDX
    add     rdx, DSP_SM_DMAP
    mov     [rax + 0x38], rdx
    mov     ecx, [rsp + L_C]
    mov     [rax + 0x40], ecx
    mov     ecx, [rsp + L_A2T]
    mov     [rax + 0x44], ecx
    mov     ecx, [rsp + L_K]
    mov     [rax + 0x48], ecx
    mov     dword [rax + 0x4C], DSP_RING_STRIDE
    mov     ecx, [rsp + L_A2WG]
    shl     ecx, 5
    mov     edi, ebx
    mov     esi, DSK_ATTN2
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d                                ; LDS: the descriptor's
    call    dsp_enq
    DTAG    11
    mov     edi, ebx
    mov     esi, 48
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_ATT_BF16]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_OPART]
    mov     [rax + 0x08], rdx
    lea     rdx, [rbp + DSP_WS_MLPART]
    mov     [rax + 0x10], rdx
    SMB_RDX
    add     rdx, DSP_SM_DMAP
    mov     [rax + 0x18], rdx
    mov     ecx, [rsp + L_C]
    mov     [rax + 0x20], ecx
    mov     r8d, [rsp + L_A2NW]
    mov     [rax + 0x24], r8d
    shl     r8d, 5                                  ; block 32 NW, c * 64 workgroups
    shl     ecx, 6
    imul    ecx, r8d
    mov     edi, ebx
    mov     esi, DSK_ATTN2_MERGE
    mov     rdx, rax
    xor     r9d, r9d
    call    dsp_enq
    jmp     .att_o
.att_old:
    DTAG    10
    mov     edi, ebx
    mov     esi, 96
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_OPART]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_Q_F32]
    mov     [rax + 0x08], rdx
    lea     rdx, [rbp + DSP_WS_K_BLK]
    mov     [rax + 0x10], rdx
    lea     rdx, [rbp + DSP_WS_V_BLK]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + DSparkLayer.k_ring]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + DSparkLayer.v_ring]
    mov     [rax + 0x28], rdx
    SMB_RDX
    lea     rcx, [rdx + DSP_SM_SLOTS]
    mov     [rax + 0x30], rcx
    lea     rcx, [rdx + DSP_SM_BASEPOS]
    mov     [rax + 0x38], rcx
    mov     ecx, [rsp + L_C]
    mov     [rax + 0x40], ecx
    mov     dword [rax + 0x44], DSP_Q_PER_GPU
    mov     dword [rax + 0x48], DSP_RING_STRIDE
    mov     edx, [rsp + L_SPLITS]
    mov     [rax + 0x4C], edx
    lea     rdx, [rbp + DSP_WS_MLPART]
    mov     [rax + 0x50], rdx
    mov     edx, [rsp + L_K]
    mov     [rax + 0x58], edx                       ; n_blk = K live block keys
    imul    ecx, [rsp + L_SPLITS]
    shl     ecx, 9                                  ; c * 2 kv heads * n_splits * 256
    mov     edi, ebx
    mov     esi, DSK_GQA_SPLITKV
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 12800
    call    dsp_enq
    ; LSE merge -> BF16 [M, 2048]
    DTAG    11
    mov     edi, ebx
    mov     esi, 48
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_ATT_BF16]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_OPART]
    mov     [rax + 0x10], rdx
    lea     rdx, [rbp + DSP_WS_MLPART]
    mov     [rax + 0x18], rdx
    mov     ecx, [rsp + L_M]
    mov     [rax + 0x20], ecx
    mov     edx, [rsp + L_SPLITS]
    mov     [rax + 0x24], edx
    shl     ecx, 9
    mov     edi, ebx
    mov     esi, DSK_GQA_MERGE
    mov     rdx, rax
    mov     r8d, 512
    mov     r9d, 64
    call    dsp_enq
.att_o:
    ; o_proj -> BF16 partial
    DTAG    12
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    lea     rdx, [rbp + DSP_WS_ATT_BF16]
    mov     rcx, [r15 + DSparkLayer.o_proj]
    mov     r8d, [rsp + L_M]
    mov     r9d, DSP_HIDDEN
    mov     r10d, DSP_Q_DIM_PER_GPU
    mov     r11d, 1
    call    dsp_gemm
    inc     ebx
    jmp     .att_g
.att_ar:
    DTAG    13
    call    kfd_mgpu_kick_all
    mov     edi, [rsp + L_M]
    mov     esi, ERGO_WS_BR_F32
    call    cb_ar_8k_bf16_to_f32

    ; ---- MLP sub-block, per GPU ----
    xor     ebx, ebx
.mlp_g:
    cmp     ebx, [g_n_gpus]
    jge     .mlp_ar
    mov     rbp, [g_dsp_ws + rbx*8]
    mov     edi, ebx
    mov     esi, [rsp + L_LAYER]
    call    dsp_st_get_layer
    mov     r15, rax
    mov     edi, ebx
    call    dsp_br
    mov     rdx, rax
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_XN_BF16]
    lea     rcx, [rbp + DSP_WS_X_F32]
    mov     r8, [r15 + DSparkLayer.post_attn_layernorm]
    DTAG    14
    mov     r9d, [rsp + L_M]
    call    dsp_norm
    DTAG    15
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_GU_F32]
    lea     rdx, [rbp + DSP_WS_XN_BF16]
    mov     rcx, [r15 + DSparkLayer.gate_up_proj]
    mov     r8d, [rsp + L_M]
    mov     r9d, (2 * DSP_INTER_PER_GPU)
    mov     r10d, DSP_HIDDEN
    xor     r11d, r11d
    call    dsp_gemm
    DTAG    16
    mov     edi, ebx
    mov     esi, 56
    call    dsp_ka
    lea     rdx, [rbp + DSP_WS_ACT_BF16]
    mov     [rax + 0x00], rdx
    lea     rdx, [rbp + DSP_WS_GU_F32]
    mov     [rax + 0x08], rdx
    mov     dword [rax + 0x10], DSP_INTER_PER_GPU
    mov     ecx, [rsp + L_M]
    mov     [rax + 0x14], ecx
    mov     dword [rax + 0x18], 1                   ; split_k
    shl     ecx, 9
    mov     edi, ebx
    mov     esi, DSK_SWIGLU_GU
    mov     rdx, rax
    mov     r8d, 512
    mov     r9d, 64
    call    dsp_enq
    DTAG    17
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    lea     rdx, [rbp + DSP_WS_ACT_BF16]
    mov     rcx, [r15 + DSparkLayer.down_proj]
    mov     r8d, [rsp + L_M]
    mov     r9d, DSP_HIDDEN
    mov     r10d, DSP_INTER_PER_GPU
    mov     r11d, 1
    call    dsp_gemm
    inc     ebx
    jmp     .mlp_g
.mlp_ar:
    DTAG    18
    call    kfd_mgpu_kick_all
    mov     edi, [rsp + L_M]
    mov     esi, ERGO_WS_BR_F32
    call    cb_ar_8k_bf16_to_f32
    ; residual + next norm (input_ln of layer+1, or the final norm -> HID_BF16)
    xor     ebx, ebx
.tail_g:
    cmp     ebx, [g_n_gpus]
    jge     .tail_done
    mov     rbp, [g_dsp_ws + rbx*8]
    lea     r13, [rbp + DSP_WS_XN_BF16]
    mov     esi, [rsp + L_LAYER]
    inc     esi
    cmp     esi, DSP_N_LAYER
    jb      .tail_next_ln
    lea     r13, [rbp + DSP_WS_HID_BF16]
    mov     r15, [g_dsp_final_norm + rbx*8]
    cmp     dword [g_dsp_lm_rows], 0
    je      .tail_w
    DTAG    19
    mov     edi, ebx
    mov     esi, 48
    call    dsp_ka
    mov     [rsp + L_TMP], rax
    mov     edi, ebx
    call    dsp_br
    mov     r9, [rsp + L_TMP]
    mov     [r9 + 0x00], r13
    mov     [r9 + 0x08], rax
    lea     rdx, [rbp + DSP_WS_X_F32]               ; not updated: it has no reader after the last layer
    mov     [r9 + 0x10], rdx
    mov     [r9 + 0x18], r15
    mov     ecx, [rsp + L_K]
    mov     [r9 + 0x20], ecx
    mov     eax, 65535
    xor     edx, edx
    div     ecx
    inc     eax
    mov     [r9 + 0x24], eax                        ; ceil(65536 / K)
    mov     dword [r9 + 0x28], DSP_RMS_EPS_F32
    mov     edi, ebx
    mov     esi, DSK_FINAL_NORM
    mov     rdx, r9
    mov     ecx, [rsp + L_LM_M]
    shl     ecx, 8                                  ; a 256-thread workgroup a row
    mov     r8d, 256
    mov     r9d, 32
    call    dsp_enq
    inc     ebx
    jmp     .tail_g
.tail_next_ln:
    mov     edi, ebx
    call    dsp_st_get_layer
    mov     r15, [rax + DSparkLayer.input_layernorm]
.tail_w:
    DTAG    19
    mov     edi, ebx
    call    dsp_br
    mov     rdx, rax
    mov     edi, ebx
    mov     rsi, r13
    lea     rcx, [rbp + DSP_WS_X_F32]
    mov     r8, r15
    mov     r9d, [rsp + L_M]
    call    dsp_norm
    inc     ebx
    jmp     .tail_g
.tail_done:
    inc     dword [rsp + L_LAYER]
    jmp     .b2_l

    ; ---- B3 base logits (target LM head shard) ----
.b3:
    xor     ebx, ebx
.lm_g:
    cmp     ebx, [g_n_gpus]
    jge     .b4
    DTAG    20
    mov     rbp, [g_dsp_ws + rbx*8]
    mov     edi, ebx
    lea     rsi, [rbp + DSP_WS_LOGITS]
    lea     rdx, [rbp + DSP_WS_HID_BF16]
    mov     rcx, [g_ergo_output_w + rbx*8]
    mov     r8d, [rsp + L_LM_M]
    mov     r9d, DSP_VOCAB_PER_GPU
    mov     r10d, DSP_HIDDEN
    xor     r11d, r11d
    call    dsp_gemm
    inc     ebx
    jmp     .lm_g

    ; ---- B4 Markov + sampling, sequential over s ----
.b4:
    mov     dword [rsp + L_STEP], 0
    ; prev ids of step 0 = anchors (entries >= c = 0)
    mov     r13, [g_dsp_sm]
    lea     rdi, [r13 + DSP_SM_PREV]
    mov     ecx, (DSP_MAX_REQS * DSP_K_MAX)
    xor     eax, eax
    rep     stosd
    mov     rsi, [r12 + CbDsArgs.cur_toks]
    lea     rdi, [r13 + DSP_SM_PREV]
    mov     ecx, [rsp + L_C]
    rep     movsd
    ; out_draft_ids rows: [anchor, mask x 7]; drafts overwrite 1..K (a filler can only be
    ; "accepted" when it equals the target's own sample, which is still exact)
    mov     rsi, [r12 + CbDsArgs.cur_toks]
    mov     rdi, [r12 + CbDsArgs.out_draft_ids]
    xor     ecx, ecx
.pf:
    cmp     ecx, [rsp + L_C]
    jge     .b4_s
    mov     eax, [rsi + rcx*4]
    mov     [rdi], eax
    mov     eax, DSP_MASK_TOKEN_ID
    mov     [rdi + 4], eax
    mov     [rdi + 8], eax
    mov     [rdi + 12], eax
    mov     [rdi + 16], eax
    mov     [rdi + 20], eax
    mov     [rdi + 24], eax
    mov     [rdi + 28], eax
    add     rdi, 32
    inc     ecx
    jmp     .pf
.b4_s:
    mov     eax, [rsp + L_STEP]
    cmp     eax, [rsp + L_K]
    jge     .sync_ok
    sfence
    xor     ebx, ebx
.mk_g:
    cmp     ebx, [g_n_gpus]
    jge     .mk_sync
    mov     rbp, [g_dsp_ws + rbx*8]
    mov     edi, ebx
    mov     esi, 40
    cmp     dword [g_dsp_fast_markov], 0
    je      .mk_ka
    mov     esi, 288                                ; + u32[64] prev ids
.mk_ka:
    call    dsp_ka
    mov     ecx, [rsp + L_STEP]
    imul    rcx, rcx, DSP_ROW_BYTES
    lea     rdx, [rbp + DSP_WS_LOGITS]
    add     rdx, rcx
    mov     [rsp + L_TMP], rdx                      ; this step's row of request 0
    mov     [rax + 0x00], rdx
    mov     rdx, [g_dsp_markov_w2 + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [g_dsp_markov_w1 + rbx*8]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + L_C]
    mov     [rax + 0x18], ecx
    mov     ecx, [rsp + L_LM_STRIDE]
    mov     [rax + 0x1C], ecx
    mov     ecx, [rsp + L_STEP]
    shl     ecx, 8                                  ; step * 64 * 4
    cmp     dword [g_dsp_fast_markov], 0
    jne     .mk_wmma
    cmp     dword [g_dsp_smd_on], 0
    je      .mkp_m
    mov     r11, rax                                ; this step's prev ids -> the VRAM mirror
    mov     r10d, ecx
    mov     rsi, [g_dsp_sm]
    lea     rsi, [rsi + r10 + DSP_SM_PREV]
    lea     rdi, [rbp + r10 + DSP_WS_SMD + DSP_SM_PREV]
    mov     ecx, 32
    rep     movsq
    sfence
    mov     rax, r11
    mov     ecx, r10d
.mkp_m:
    DTAG    21
    SMB_RDX
    add     rdx, DSP_SM_PREV
    add     rdx, rcx
    mov     [rax + 0x20], rdx
    mov     edi, ebx
    mov     esi, DSK_MARKOV_BIAS
    mov     rdx, rax
    mov     ecx, (DSP_VOCAB_PER_GPU)                ; 256 WGs * 256
    mov     r8d, 256
    mov     r9d, 65536
    call    dsp_enq_sys
    jmp     .mk_topk
.mk_wmma:
    mov     rsi, [g_dsp_sm]
    lea     rsi, [rsi + rcx + DSP_SM_PREV]          ; this step's prev ids, 0 from entry c on
    lea     rdi, [rax + 0x20]
    mov     ecx, 32
    rep     movsq
    DTAG    21
    mov     edi, ebx
    mov     esi, DSK_MARKOV_WMMA
    mov     rdx, rax
    mov     ecx, 4096 * 32                          ; one wave per 16 columns
    mov     r8d, 256
    xor     r9d, r9d
    call    dsp_enq_sys
.mk_topk:
    ; shard sampling prologue over the c corrected rows
    DTAG    22
    mov     edi, ebx
    mov     esi, 64
    call    dsp_ka
    mov     rdx, [rsp + L_TMP]
    mov     [rax + 0x00], rdx
    SMB_RDX
    lea     rcx, [rdx + DSP_SM_TEMPS]
    mov     [rax + 0x08], rcx
    mov     rdx, [g_dsp_sm]                         ; candidates / stats: host-read GTT
    mov     ecx, ebx
    shl     ecx, 15
    lea     rcx, [rdx + rcx + DSP_SM_CAND]
    mov     [rax + 0x10], rcx
    mov     ecx, ebx
    shl     ecx, 9
    lea     rcx, [rdx + rcx + DSP_SM_STATS]
    mov     [rax + 0x18], rcx
    mov     ecx, [rsp + L_LM_STRIDE]
    mov     [rax + 0x20], ecx
    mov     dword [rax + 0x24], DSP_VOCAB_PER_GPU
    mov     ecx, ebx
    shl     ecx, 16
    mov     [rax + 0x28], ecx                       ; vocab_offset
    mov     ecx, [rsp + L_C]
    mov     [rax + 0x2C], ecx
    mov     dword [rax + 0x30], ERGO_SAMPLE_K
    shl     ecx, 10
    mov     edi, ebx
    mov     esi, DSK_SAMPLE_TOPK
    mov     rdx, rax
    mov     r8d, 1024
    mov     r9d, [dsp_topk_lds]
    call    dsp_enq
    inc     ebx
    jmp     .mk_g
.mk_sync:
    call    dsp_sync
    test    rax, rax
    jnz     .eio
    ; rows for the 4-shard merge
    mov     r13, [g_dsp_sm]
    lea     r14, [r13 + DSP_SM_ROWS]
    xor     ecx, ecx
.rw:
    cmp     ecx, [rsp + L_C]
    jge     .rw_done
    mov     rdi, rcx
    shl     rdi, 5                                  ; ErgoSampleRow 32 B
    add     rdi, r14
    mov     eax, [r13 + DSP_SM_TEMPS + rcx*4]
    mov     [rdi + ErgoSampleRow.temperature], eax
    mov     eax, ERGO_F32_ONE
    mov     r9, [r12 + CbDsArgs.top_p]
    test    r9, r9
    jz      .tp_set
    mov     eax, [r9 + rcx*4]
.tp_set:
    mov     [rdi + ErgoSampleRow.top_p], eax
    xor     eax, eax
    mov     r9, [r12 + CbDsArgs.seeds]
    test    r9, r9
    jz      .sd_set
    mov     rax, [r9 + rcx*8]
.sd_set:
    mov     r10, DSP_DRAFT_SEED_XOR
    xor     rax, r10
    mov     [rdi + ErgoSampleRow.seed], rax
    mov     r9, [r12 + CbDsArgs.req_base_pos]
    mov     eax, [r9 + rcx*8]
    add     eax, [rsp + L_STEP]
    mov     [rdi + ErgoSampleRow.pos], eax          ; seq_pos of the step's input token
    mov     r9, [r12 + CbDsArgs.req_slots]
    mov     eax, [r9 + rcx*8]
    and     eax, 0xFF
    mov     [rdi + ErgoSampleRow.req_slot], eax
    mov     qword [rdi + ErgoSampleRow._rsvd], 0
    inc     ecx
    jmp     .rw
.rw_done:
    lea     rdi, [dsp_sargs]
    xor     ecx, ecx
.sa_g:
    cmp     ecx, [g_n_gpus]
    jge     .sa_done
    mov     eax, ecx
    shl     eax, 15
    lea     rdx, [r13 + rax + DSP_SM_CAND]
    mov     [rdi + ErgoSampleArgs.cand + rcx*8], rdx
    mov     eax, ecx
    shl     eax, 9
    lea     rdx, [r13 + rax + DSP_SM_STATS]
    mov     [rdi + ErgoSampleArgs.stats + rcx*8], rdx
    inc     ecx
    jmp     .sa_g
.sa_done:
    mov     [rdi + ErgoSampleArgs.rows], r14
    lea     rdx, [dsp_ids]
    mov     [rdi + ErgoSampleArgs.out_ids], rdx
    mov     qword [rdi + ErgoSampleArgs.row_idx], 0
    mov     eax, [rsp + L_C]
    mov     [rdi + ErgoSampleArgs.n_rows], eax
    mov     dword [rdi + ErgoSampleArgs.K], ERGO_SAMPLE_K
    mov     eax, [g_n_gpus]
    mov     [rdi + ErgoSampleArgs.n_gpus], eax
    call    ergo_sample_merge_host
    test    eax, eax
    js      .ret
    ; drafts out + next step's prev ids
    mov     r13, [g_dsp_sm]
    mov     r8, [r12 + CbDsArgs.out_draft_ids]
    mov     r9, [r12 + CbDsArgs.out_draft_logp]
    mov     r10, [r12 + CbDsArgs.out_conf]
    mov     r11d, [rsp + L_STEP]
    lea     rsi, [r13 + DSP_SM_PREV + 256]
    mov     eax, r11d
    shl     eax, 8
    add     rsi, rax                                ; prev ids of step s+1
    xor     ecx, ecx
.out:
    cmp     ecx, [rsp + L_C]
    jge     .out_done
    mov     eax, [dsp_ids + rcx*4]
    mov     [rsi + rcx*4], eax
    lea     edx, [ecx * 8 + 1]
    add     edx, r11d                               ; r*8 + 1 + s
    mov     [r8 + rdx*4], eax
    test    r9, r9
    jz      .no_lp
    mov     dword [r9 + rdx*4], 0                   ; TODO log q (block rejection)
.no_lp:
    test    r10, r10
    jz      .no_cf
    mov     dword [r10 + rdx*4], 0                  ; TODO confidence head
.no_cf:
    inc     ecx
    jmp     .out
.out_done:
    inc     dword [rsp + L_STEP]
    jmp     .b4_s

.sync_ok:
    cmp     dword [rsp + L_C], 0
    jne     .ok                                     ; Phase B ended in a sync
    call    dsp_sync                                ; Phase A only: commit before return
    test    rax, rax
    jnz     .eio
.ok:
    xor     eax, eax
    jmp     .ret
.eio:
    mov     eax, -5
    jmp     .ret
.einval:
    mov     eax, -22
.ret:
    add     rsp, L_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
