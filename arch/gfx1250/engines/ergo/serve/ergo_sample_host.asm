; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/ergo_sample_host.asm
; Ergo exact temperature + top-p sampling: host-side 4-GPU candidate merge.
; (Zero-libc x86-64 NASM, SysV ABI, single-threaded: uses static scratch.)
;
; Exported ABI (structs in ergo_sample.inc):
;
; i32 ergo_sample_merge_host(rdi = const ErgoSampleArgs *a) -> eax = 0 or -22
;   Drop-in for cb_reduce_argmax_host: writes one u32 token id per LM row to
;   a->out_ids[row_idx ? row_idx[t] : t]. Inputs are the per-GPU outputs of
;   k_cb_lmhead_sample_topk_ergo (cand sorted descending, stats {m, Z}) in
;   coherent memory, after kfd_mgpu_sync_all.
;   Per row t (params from a->rows[t]):
;     T <= 1e-4 or NaN (greedy): id = argmax over the n_gpus cand[g][t][0]
;       (strict >, lowest GPU wins ties).
;     else: M = max_g m_g;  Z = sum_g Z_g * exp(m_g - M)          (exact)
;           4-way merge of the sorted per-GPU lists; w_i = exp(y_i - M)
;           keep the smallest prefix with sum w >= top_p * Z (top_p >= 1:
;           every candidate); u = splitmix64(seed, pos) in [0,1);
;           pick first i with prefix(w_0..w_i) > u * sum(prefix).
;     If all n_gpus*K candidates hold less than top_p of the mass, sample
;     among them and count ergo_sample_stat_lowmass.
;
; void ergo_sample_build_rows(rdi = ErgoSampleRow *rows_out,
;                             rsi = const u64 *tok_meta (lo32 seq_pos, hi32 req_slot),
;                             rdx = const u32 *row_idx (0 = contiguous),
;                             ecx = lm_start_tok, r8d = n_rows,
;                             r9  = const ErgoReqSampling *slot_table)
;   rows_out[t] = slot_table[slot] + {pos, slot} for token
;   i = lm_start_tok + (row_idx ? row_idx[t] : t).
;
; void ergo_sample_fill_temps(rdi = f32 *temps_out, rsi = const ErgoSampleRow *rows,
;                             edx = n_rows)
;   temps_out[t] = rows[t].temperature (kernarg +0x08 of the sampling kernel;
;   the same array serves all GPUs, so put it in coherent memory).
;
; i32 ergo_sample_init(rdi = const char *kern_dir or 0) -> eax = 0 or < 0
;   Loads k_cb_lmhead_sample_topk_ergo.bin, or k_cb_lmhead_topk_hist_ergo.bin when
;   ergo_fast_topk is set (kern_dir/, else build/), into
;   executable VRAM on each of g_n_gpus GPUs and allocates one coherent GTT
;   block for kernargs, temps, candidates and stats (~8.2 MiB). Call after
;   kfd_mgpu_init / ergo_cb_init, then install the hook:
;     mov qword [ergo_cb_sample_hook], ergo_sample_hook
;
; i32 ergo_sample_hook(rdi = const CbFwdArgs *a, esi = n_lm, rdx = lm_row_idx or 0)
;   The ergo_batch.asm ergo_cb_sample_hook contract: called after the LM-head
;   GEMMs are enqueued and kicked. Builds rows from a->tok_meta (token index
;   a->lm_start_tok + (row_idx ? row_idx[j] : j)) and ergo_req_sampling[slot]
;   (ergo_serve.asm), launches the sampling kernel on each GPU over
;   ergo_cb_get_logits(g) (row stride 262144 B), kfd_mgpu_sync_all, then
;   ergo_sample_merge_host into a->out_preds. eax = 0, -5 (GPU sync), -22.
;
; u64 ergo_sample_rng_bits(rdi = seed, esi = pos) -> rax  (splitmix64 of
;   seed + (pos + 1) * 0x9E3779B97F4A7C15; u = (rax >> 11) * 2^-53)
;
; Counters (u64, global): ergo_sample_stat_rows, _greedy, _lowmass, _cand_sum
; (sum of nucleus sizes over sampled rows).
;
; Speculative decoding: accept drafts while the sampled target id == draft id.
; Drafts are one-hot proposals, so this is exact speculative sampling, and
; with the RNG keyed on (seed, pos) the stream is identical with or without
; speculation (given identical logits).
; ============================================================================
bits 64
default rel

%include "ergo_batch_consts.inc"
%include "kfd_consts.inc"
%include "ergo_sample.inc"

%define ES_MAX_ROWS     CB_MAX_M                        ; 4096 LM rows per step
%define ES_CAND_STRIDE  (ES_MAX_ROWS * ERGO_SAMPLE_K * 8) ; 2 MiB per GPU
%define ES_STATS_STRIDE (ES_MAX_ROWS * 8)
%define ES_OFF_KA       0                               ; 8 x 64 B kernargs
%define ES_OFF_TEMPS    4096
%define ES_OFF_STATS    (ES_OFF_TEMPS + ES_MAX_ROWS * 4)
%define ES_OFF_CAND     (ES_OFF_STATS + ERGO_SAMPLE_MAX_GPUS * ES_STATS_STRIDE)
%define ES_GTT_BYTES    (ES_OFF_CAND + ERGO_SAMPLE_MAX_GPUS * ES_CAND_STRIDE)
%define ES_ROW_STRIDE_B (65536 * 4)
%define ES_KERN_BLOCK   1024
%define ES_KERN_LDS     1536
%define ES_VRAM_EXEC    (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
%define SYS_read        0
%define SYS_open        2
%define SYS_close       3
%define SYS_fstat       5

extern g_n_gpus
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_set_inst_pref
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_sync_all
extern ergo_cb_get_logits
extern cb_alloc_ka
extern ergo_req_sampling

section .rodata
align 8
c_golden:       dq 0x9E3779B97F4A7C15
c_mix1:         dq 0xBF58476D1CE4E5B9
c_mix2:         dq 0x94D049BB133111EB
c_2m53:         dq 0x3CA0000000000000          ; 2^-53
c_m700:         dq 0xC085E00000000000          ; -700.0
c_inf:          dq 0x7FF0000000000000
c_one_d:        dq 0x3FF0000000000000          ; 1.0
c_tgreedy:      dd ERGO_T_GREEDY_F32
c_ninf_f:       dd 0xFF800000
s_kname:        db 'k_cb_lmhead_sample_topk_ergo.bin',0
s_kname_hist:   db 'k_cb_lmhead_topk_hist_ergo.bin',0
s_kdir2:        db 'build/',0

section .data
align 4
global ergo_fast_topk
; read by ergo_sample_init and ergo_cb_dspark_init. 1: k_cb_lmhead_topk_hist_ergo finds the
; candidates of target and drafter rows, 0: k_cb_lmhead_sample_topk_ergo
ergo_fast_topk: dd 1
s_kern_lds:     dd ES_KERN_LDS

section .bss
align 16
s_w:            resq ERGO_SAMPLE_MAX_CAND      ; f64 weights of the merged prefix
s_id:           resd ERGO_SAMPLE_MAX_CAND
s_head:         resd ERGO_SAMPLE_MAX_GPUS
alignb 16
s_rows:         resb (ES_MAX_ROWS * ErgoSampleRow_size)
s_args:         resb ErgoSampleArgs_size
s_kern_va:      resq ERGO_SAMPLE_MAX_GPUS
s_gtt:          resq 1
s_kname_p:      resq 1                          ; image name to open
s_path:         resb 1024
s_stat:         resb 144
global ergo_sample_stat_rows
global ergo_sample_stat_greedy
global ergo_sample_stat_lowmass
global ergo_sample_stat_cand_sum
ergo_sample_stat_rows:      resq 1
ergo_sample_stat_greedy:    resq 1
ergo_sample_stat_lowmass:   resq 1
ergo_sample_stat_cand_sum:  resq 1

section .text
global ergo_sample_merge_host
global ergo_sample_build_rows
global ergo_sample_fill_temps
global ergo_sample_rng_bits
global ergo_sample_init
global ergo_sample_hook

; ----------------------------------------------------------------------------
; xmm0 = exp(xmm0) for xmm0 <= 0 (double, x87 extended); x < -700 -> 0.
; Leaf, uses the red zone. Clobbers x87 stack (left empty).
; ----------------------------------------------------------------------------
ergo_exp_neg:
    ucomisd xmm0, [c_m700]
    jb      .zero                   ; x < -700 or NaN
    movsd   [rsp - 8], xmm0
    fld     qword [rsp - 8]         ; x
    fldl2e
    fmulp   st1, st0                ; y = x * log2(e)
    fld     st0                     ; y, y
    frndint                         ; n, y
    fsub    st1, st0                ; n, f = y - n
    fxch    st1                     ; f, n
    f2xm1                           ; 2^f - 1, n
    fld1
    faddp   st1, st0                ; 2^f, n
    fscale                          ; 2^(f+n), n
    fstp    st1                     ; result
    fstp    qword [rsp - 8]
    movsd   xmm0, [rsp - 8]
    ret
.zero:
    xorpd   xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
ergo_sample_rng_bits:
    mov     eax, esi
    inc     rax
    imul    rax, [c_golden]
    add     rax, rdi
    mov     rdx, rax
    shr     rdx, 30
    xor     rax, rdx
    imul    rax, [c_mix1]
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    imul    rax, [c_mix2]
    mov     rdx, rax
    shr     rdx, 31
    xor     rax, rdx
    ret

; ----------------------------------------------------------------------------
ergo_sample_build_rows:
    xor     r10d, r10d              ; t
.lp:
    cmp     r10d, r8d
    jge     .done
    mov     eax, r10d
    test    rdx, rdx
    jz      .contig
    mov     eax, [rdx + r10*4]
.contig:
    add     eax, ecx                ; token index
    mov     r11, [rsi + rax*8]      ; lo32 pos, hi32 slot
    mov     rax, r11
    shr     rax, 32                 ; slot
    shl     rax, 4                  ; * sizeof(ErgoReqSampling)
    mov     [rdi + ErgoSampleRow.pos], r11d
    shr     r11, 32
    mov     [rdi + ErgoSampleRow.req_slot], r11d
    mov     r11d, [r9 + rax + ErgoReqSampling.temperature]
    mov     [rdi + ErgoSampleRow.temperature], r11d
    mov     r11d, [r9 + rax + ErgoReqSampling.top_p]
    mov     [rdi + ErgoSampleRow.top_p], r11d
    mov     r11, [r9 + rax + ErgoReqSampling.seed]
    mov     [rdi + ErgoSampleRow.seed], r11
    mov     qword [rdi + ErgoSampleRow._rsvd], 0
    add     rdi, ErgoSampleRow_size
    inc     r10d
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
ergo_sample_fill_temps:
    xor     ecx, ecx
.lp:
    cmp     ecx, edx
    jge     .done
    mov     eax, [rsi + ErgoSampleRow.temperature]
    mov     [rdi + rcx*4], eax
    add     rsi, ErgoSampleRow_size
    inc     ecx
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; Register plan (merge):
;   rbx = args, r12d = t, r13d = K, r14d = n_gpus, r15 = row ptr
;   rbp = t*K*8 (byte offset of row t in each cand buffer)
; Stack: [rsp+0] f64 M, [rsp+8] f64 thresh, [rsp+16] f64 cum, [rsp+24] u32 n,
;        [rsp+28] u32 total = K*n_gpus, [rsp+32] u32 lowmass flag
; ----------------------------------------------------------------------------
ergo_sample_merge_host:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     rbx, rdi
    mov     r13d, [rbx + ErgoSampleArgs.K]
    mov     r14d, [rbx + ErgoSampleArgs.n_gpus]
    lea     eax, [r13 - 1]
    cmp     eax, ERGO_SAMPLE_K
    jae     .einval                 ; K in 1..64
    lea     eax, [r14 - 1]
    cmp     eax, ERGO_SAMPLE_MAX_GPUS
    jae     .einval                 ; n_gpus in 1..8
    mov     eax, r13d
    imul    eax, r14d
    mov     [rsp + 28], eax
    xor     r12d, r12d

.row_lp:
    cmp     r12d, [rbx + ErgoSampleArgs.n_rows]
    jge     .ok
    inc     qword [ergo_sample_stat_rows]
    mov     r15, [rbx + ErgoSampleArgs.rows]
    mov     eax, r12d
    shl     rax, 5                  ; * sizeof(ErgoSampleRow)
    add     r15, rax
    mov     eax, r12d
    imul    eax, r13d
    shl     rax, 3
    mov     rbp, rax                ; row byte offset in cand buffers

    movss   xmm0, [r15 + ErgoSampleRow.temperature]
    ucomiss xmm0, [c_tgreedy]
    ja      .sample                 ; T > 1e-4 (NaN -> greedy)

    ; ---------------- greedy ----------------
    inc     qword [ergo_sample_stat_greedy]
    movss   xmm1, [c_ninf_f]
    xor     edi, edi                ; best id
    xor     ecx, ecx
.g_lp:
    cmp     ecx, r14d
    jge     .store
    mov     rsi, [rbx + ErgoSampleArgs.cand + rcx*8]
    movss   xmm2, [rsi + rbp]
    ucomiss xmm2, xmm1
    jbe     .g_next
    movaps  xmm1, xmm2
    mov     edi, [rsi + rbp + 4]
.g_next:
    inc     ecx
    jmp     .g_lp

    ; ---------------- sampling ----------------
.sample:
    ; M = max_g m_g
    mov     eax, r12d
    shl     rax, 3
    mov     r8, rax                 ; stats byte offset
    movsd   xmm1, [c_inf]
    xorpd   xmm2, xmm2
    subsd   xmm2, xmm1              ; -inf
    xor     ecx, ecx
.m_lp:
    cmp     ecx, r14d
    jge     .m_done
    mov     rsi, [rbx + ErgoSampleArgs.stats + rcx*8]
    cvtss2sd xmm3, [rsi + r8]
    maxsd   xmm2, xmm3
    inc     ecx
    jmp     .m_lp
.m_done:
    movsd   [rsp + 0], xmm2         ; M
    ; Z = sum_g Z_g * exp(m_g - M)
    xorpd   xmm4, xmm4
    movsd   [rsp + 16], xmm4
    xor     ecx, ecx
.z_lp:
    cmp     ecx, r14d
    jge     .z_done
    mov     rsi, [rbx + ErgoSampleArgs.stats + rcx*8]
    cvtss2sd xmm0, [rsi + r8]
    subsd   xmm0, [rsp + 0]
    mov     [rsp + 24], ecx
    mov     [rsp + 40], r8
    call    ergo_exp_neg
    mov     ecx, [rsp + 24]
    mov     r8, [rsp + 40]
    mov     rsi, [rbx + ErgoSampleArgs.stats + rcx*8]
    cvtss2sd xmm1, [rsi + r8 + 4]
    mulsd   xmm0, xmm1
    addsd   xmm0, [rsp + 16]
    movsd   [rsp + 16], xmm0
    inc     ecx
    jmp     .z_lp
.z_done:
    ; thresh = top_p < 1 ? top_p * Z : +inf
    movss   xmm0, [r15 + ErgoSampleRow.top_p]
    cvtss2sd xmm0, xmm0
    movsd   xmm1, [c_inf]
    ucomisd xmm0, [c_one_d]
    jae     .th_set                 ; top_p >= 1 (NaN -> below, handled next)
    jp      .th_set                 ; NaN top_p -> all candidates
    mulsd   xmm0, [rsp + 16]
    movapd  xmm1, xmm0
.th_set:
    movsd   [rsp + 8], xmm1
    ; 4-way merge with early stop
    xor     ecx, ecx
.h_clr:
    mov     dword [s_head + rcx*4], 0
    inc     ecx
    cmp     ecx, ERGO_SAMPLE_MAX_GPUS
    jb      .h_clr
    xorpd   xmm0, xmm0
    movsd   [rsp + 16], xmm0        ; cum
    mov     dword [rsp + 24], 0     ; n
    mov     dword [rsp + 32], 1     ; lowmass until thresh reached
.mg_lp:
    mov     eax, [rsp + 24]
    cmp     eax, [rsp + 28]
    jge     .mg_end
    ; pick g with the largest head value
    mov     r9d, -1                 ; best g
    xor     ecx, ecx
.pk_lp:
    cmp     ecx, r14d
    jge     .pk_done
    mov     edx, [s_head + rcx*4]
    cmp     edx, r13d
    jge     .pk_next
    mov     rsi, [rbx + ErgoSampleArgs.cand + rcx*8]
    add     rsi, rbp
    movss   xmm2, [rsi + rdx*8]
    test    r9d, r9d
    js      .pk_take
    ucomiss xmm2, xmm1
    jbe     .pk_next
.pk_take:
    movaps  xmm1, xmm2
    mov     r9d, ecx
.pk_next:
    inc     ecx
    jmp     .pk_lp
.pk_done:
    test    r9d, r9d
    js      .mg_end
    mov     edx, [s_head + r9*4]
    mov     rsi, [rbx + ErgoSampleArgs.cand + r9*8]
    add     rsi, rbp
    mov     r10d, [rsi + rdx*8 + 4] ; id
    inc     edx
    mov     [s_head + r9*4], edx
    mov     eax, [rsp + 24]
    mov     [s_id + rax*4], r10d
    cvtss2sd xmm0, xmm1
    subsd   xmm0, [rsp + 0]         ; y - M (<= 0)
    call    ergo_exp_neg
    mov     eax, [rsp + 24]
    movsd   [s_w + rax*8], xmm0
    addsd   xmm0, [rsp + 16]
    movsd   [rsp + 16], xmm0
    inc     eax
    mov     [rsp + 24], eax
    ucomisd xmm0, [rsp + 8]
    jb      .mg_lp                  ; cum < thresh: keep going
    mov     dword [rsp + 32], 0     ; nucleus complete
.mg_end:
    mov     eax, [rsp + 24]
    add     [ergo_sample_stat_cand_sum], rax
    cmp     dword [rsp + 32], 0
    je      .draw
    ; thresh not reached: count only when top_p < 1 (thresh finite)
    movsd   xmm0, [rsp + 8]
    ucomisd xmm0, [c_inf]
    je      .draw
    inc     qword [ergo_sample_stat_lowmass]
.draw:
    mov     rdi, [r15 + ErgoSampleRow.seed]
    mov     esi, [r15 + ErgoSampleRow.pos]
    call    ergo_sample_rng_bits
    shr     rax, 11
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [c_2m53]          ; u in [0, 1)
    mulsd   xmm0, [rsp + 16]        ; target = u * cum
    mov     ecx, [rsp + 24]         ; L >= 1
    xorpd   xmm1, xmm1
    xor     eax, eax
.dr_lp:
    addsd   xmm1, [s_w + rax*8]
    ucomisd xmm1, xmm0
    ja      .dr_hit
    inc     eax
    cmp     eax, ecx
    jb      .dr_lp
    lea     eax, [rcx - 1]          ; rounding: last kept candidate
.dr_hit:
    mov     edi, [s_id + rax*4]

.store:
    mov     rax, [rbx + ErgoSampleArgs.row_idx]
    mov     rsi, [rbx + ErgoSampleArgs.out_ids]
    mov     ecx, r12d
    test    rax, rax
    jz      .st
    mov     ecx, [rax + rcx*4]
.st:
    mov     [rsi + rcx*4], edi
    inc     r12d
    jmp     .row_lp

.ok:
    xor     eax, eax
    jmp     .ret
.einval:
    mov     eax, -22
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; es_strcpy(rdi = dst, rsi = src) -> rax = dst end (at the NUL written)
es_strcpy:
.lp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .done
    inc     rdi
    inc     rsi
    jmp     .lp
.done:
    mov     rax, rdi
    ret

; ----------------------------------------------------------------------------
ergo_sample_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                ; kern_dir or 0
    mov     eax, [g_n_gpus]
    lea     ecx, [rax - 1]
    cmp     ecx, ERGO_SAMPLE_MAX_GPUS
    jae     .einval
    lea     rax, [s_kname]
    cmp     dword [ergo_fast_topk], 0
    je      .named
    lea     rax, [s_kname_hist]
    mov     dword [s_kern_lds], ERGO_TOPK_HIST_LDS
.named:
    mov     [s_kname_p], rax
    ; path = kern_dir + '/' + name, else build/ + name
.try_name:
    mov     r13d, 2                 ; attempts left
.try_open:
    lea     rdi, [s_path]
    test    r12, r12
    jz      .dir2
    cmp     r13d, 2
    jne     .dir2
    mov     rsi, r12
    call    es_strcpy
    lea     rcx, [s_path]
    cmp     rax, rcx
    je      .name
    cmp     byte [rax - 1], '/'
    je      .name
    mov     byte [rax], '/'
    inc     rax
    jmp     .name
.dir2:
    mov     r13d, 1
    lea     rsi, [s_kdir2]
    call    es_strcpy
.name:
    mov     rdi, rax
    mov     rsi, [s_kname_p]
    call    es_strcpy
    lea     rdi, [s_path]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened
    dec     r13d
    jnz     .try_open
    cmp     dword [ergo_fast_topk], 0
    je      .enoent
    mov     dword [ergo_fast_topk], 0       ; image missing: the older one has the same interface
    mov     dword [s_kern_lds], ES_KERN_LDS
    lea     rax, [s_kname]
    mov     [s_kname_p], rax
    jmp     .try_name
.enoent:
    mov     eax, -2                 ; ENOENT
    jmp     .ret
.opened:
    mov     rbx, rax                ; fd
    mov     rdi, rbx
    lea     rsi, [s_stat]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .eio_close
    mov     r14, [s_stat + 48]      ; st_size
    cmp     r14, 256
    jb      .eio_close
    lea     r15, [r14 + 4096 + 4095]
    and     r15, ~4095              ; + 4 KiB guard, page rounded
    ; GPU 0 copy: read the file straight into VRAM
    xor     edi, edi
    mov     rsi, r15
    mov     edx, ES_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .enomem_close
    mov     [s_kern_va], rax
    mov     rdi, rax
    add     rdi, r14
    mov     rcx, r15
    sub     rcx, r14
    xor     eax, eax
    rep     stosb
    mov     rbp, [s_kern_va]
    mov     r13, r14
.rd_lp:
    test    r13, r13
    jz      .rd_done
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r13
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .eio_close
    add     rbp, rax
    sub     r13, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rdi, [s_kern_va]
    mov     rsi, r14
    call    kfd_mgpu_set_inst_pref
    sfence
    ; replicate to GPUs 1..n-1
    mov     ebx, 1
.rep_lp:
    cmp     ebx, [g_n_gpus]
    jge     .rep_done
    mov     edi, ebx
    mov     rsi, r15
    mov     edx, ES_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .enomem
    lea     rdx, [s_kern_va]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, [s_kern_va]
    mov     rcx, r15
    shr     rcx, 3
    rep     movsq
    sfence
    inc     ebx
    jmp     .rep_lp
.rep_done:
    mov     rdi, ES_GTT_BYTES
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .enomem
    mov     [s_gtt], rax
    xor     eax, eax
    jmp     .ret
.eio_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     eax, -5
    jmp     .ret
.enomem_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
.enomem:
    mov     eax, -12
    jmp     .ret
.einval:
    mov     eax, -22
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
; Register plan: rbx = CbFwdArgs*, r12d = n_lm, r13 = row_idx, r14 = GTT base,
; r15d = g
ergo_sample_hook:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14, [s_gtt]
    test    r12d, r12d
    jz      .sync_ok_empty
    cmp     r12d, ES_MAX_ROWS
    ja      .einval
    test    r14, r14
    jz      .einval                 ; ergo_sample_init not run

    ; 1. rows + temps (host-written; the first sampling dispatch's acquire
    ;    and the uncached coherent GTT mapping make them visible)
    lea     rdi, [s_rows]
    mov     rsi, [rbx + CbFwdArgs.tok_meta]
    mov     rdx, r13
    mov     ecx, [rbx + CbFwdArgs.lm_start_tok]
    mov     r8d, r12d
    lea     r9, [ergo_req_sampling]
    call    ergo_sample_build_rows
    lea     rdi, [r14 + ES_OFF_TEMPS]
    lea     rsi, [s_rows]
    mov     edx, r12d
    call    ergo_sample_fill_temps

    ; 2. kernargs + launch per GPU (behind the LM-head GEMM on each queue)
    xor     r15d, r15d
.g_lp:
    cmp     r15d, [g_n_gpus]
    jge     .g_done
    mov     ecx, r15d
    shl     ecx, 6
    lea     rbp, [r14 + ES_OFF_KA + rcx]    ; kernarg slot g
    lea     rax, [r14 + ES_OFF_TEMPS]
    cmp     dword [ergo_fast_topk], 0
    je      .ka_set
    ; kernargs, then the temps, in VRAM; in 128-byte cache lines of their own, so that no other
    ; kernel's kernarg load can bring them into L2 before they are written
    mov     edi, r15d
    lea     esi, [r12*4 + 64 + 127]
    and     esi, ~127
    add     esi, 64                         ; cb_alloc_ka aligns to 64
    call    cb_alloc_ka
    lea     rbp, [rax + 127]
    and     rbp, ~127
    lea     rdi, [rbp + 64]
    lea     rsi, [s_rows]
    mov     edx, r12d
    call    ergo_sample_fill_temps
    lea     rax, [rbp + 64]
.ka_set:
    mov     [rbp + 0x08], rax               ; temps
    mov     edi, r15d
    call    ergo_cb_get_logits
    mov     [rbp + 0x00], rax               ; logits
    mov     eax, r15d
    imul    rax, rax, ES_CAND_STRIDE
    lea     rax, [r14 + ES_OFF_CAND + rax]
    mov     [rbp + 0x10], rax               ; out_cand
    mov     eax, r15d
    imul    rax, rax, ES_STATS_STRIDE
    lea     rax, [r14 + ES_OFF_STATS + rax]
    mov     [rbp + 0x18], rax               ; out_stats
    mov     dword [rbp + 0x20], ES_ROW_STRIDE_B
    mov     dword [rbp + 0x24], 65536       ; vocab_local
    mov     eax, r15d
    shl     eax, 16
    mov     [rbp + 0x28], eax               ; vocab_offset = g * 65536
    mov     [rbp + 0x2C], r12d              ; R = n_lm
    mov     dword [rbp + 0x30], ERGO_SAMPLE_K
    mov     dword [rbp + 0x34], 0
    mov     qword [rbp + 0x38], 0
    sfence
    mov     edi, r15d
    mov     rsi, [s_kern_va + r15*8]
    mov     rdx, rbp
    mov     ecx, r12d
    shl     ecx, 10                         ; n_lm * 1024 work-items
    mov     r8d, ES_KERN_BLOCK
    mov     r9d, [s_kern_lds]
    call    kfd_mgpu_enqueue
    inc     r15d
    jmp     .g_lp
.g_done:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .eio

    ; 3. merge
    lea     rdi, [s_args]
    xor     r15d, r15d
.a_lp:
    cmp     r15d, ERGO_SAMPLE_MAX_GPUS
    jge     .a_done
    mov     eax, r15d
    imul    rax, rax, ES_CAND_STRIDE
    lea     rax, [r14 + ES_OFF_CAND + rax]
    mov     [rdi + ErgoSampleArgs.cand + r15*8], rax
    mov     eax, r15d
    imul    rax, rax, ES_STATS_STRIDE
    lea     rax, [r14 + ES_OFF_STATS + rax]
    mov     [rdi + ErgoSampleArgs.stats + r15*8], rax
    inc     r15d
    jmp     .a_lp
.a_done:
    lea     rax, [s_rows]
    mov     [rdi + ErgoSampleArgs.rows], rax
    mov     rax, [rbx + CbFwdArgs.out_preds]
    mov     [rdi + ErgoSampleArgs.out_ids], rax
    mov     [rdi + ErgoSampleArgs.row_idx], r13
    mov     [rdi + ErgoSampleArgs.n_rows], r12d
    mov     dword [rdi + ErgoSampleArgs.K], ERGO_SAMPLE_K
    mov     eax, [g_n_gpus]
    mov     [rdi + ErgoSampleArgs.n_gpus], eax
    mov     dword [rdi + ErgoSampleArgs._pad], 0
    call    ergo_sample_merge_host
    jmp     .ret
.sync_ok_empty:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .eio
    xor     eax, eax
    jmp     .ret
.eio:
    mov     eax, -5
    jmp     .ret
.einval:
    call    kfd_mgpu_sync_all       ; leave no GPU work behind on error
    test    rax, rax
    js      .eio                    ; GPU work still pending: report a GPU failure, not -22
    mov     eax, -22
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
