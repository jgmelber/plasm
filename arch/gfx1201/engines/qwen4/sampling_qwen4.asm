; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/qwen4/sampling_qwen4.asm - Zero-libc x86-64 SSE2
; Seeded Stochastic Sampling (temperature, top_k, min_p, top_p, splitmix64)
; + Exact Maximal-Coupling Speculative Verification Helper for Qwen4-35B-A3B
;
; Included by main.asm. Reads Top-512 exact (idx, val) pairs produced by
; KSLOT_QSA_SAMP_TOPK in [g_arena + HOST_SAMP_BUF + row * 4096]:
;   +0x000..+0x7FF : u32 idx[512]
;   +0x800..+0xFFF : f32 val[512]
;
; Candidate set (what top_k = 0 means here):
;   - The host never sees the 248,320 logits of a row. The GPU collector
;     (arch/gfx1151/engines/qwen4ctx/qsa_samp_topk.s) radix-selects the exact
;     512 largest and writes only those, 4 KiB per row, to the coherent host
;     buffer; reading back ~1 MiB of logits per row per step is what it avoids.
;   - Every filter below (top_k, temperature softmax, min_p, top_p) and the final
;     draw therefore work inside that top-512 set and renormalize over it. A token
;     ranked 513th or lower is never sampled, whatever the parameters.
;   - top_k = 0 (the "off" value of OpenAI-style APIs) and any top_k > 512 mean
;     "all 512 candidates", i.e. an implicit top_k = 512, not the full vocabulary.
;     The probability mass below rank 512 is dropped; it grows with temperature.
;
; Exactness & Batch Invariance:
;   - Every emitted token consumes exactly 1 splitmix64 draw u in [0, 1) and
;     samples x = inverse_cdf(p_filtered, u).
;   - For deterministic drafters (DFlash2 & MTP=3, q(d_i) = 1), accepting iff
;     x_i == d_i achieves the exact maximal acceptance rate P(accept) = p_i(d_i)
;     and exact target distribution P(emit x) = p_i(x) while guaranteeing
;     bit-for-bit identical sequences across N=1 DFlash2, N=1 MTP=3, N=2 RR-MTP,
;     N=4 CB, and N=8 CB for the same seed!
; ============================================================================

section .rodata
align 8
samp_c_inv2p53: dq 0x3CA0000000000000   ; 2^-53 = 1.0 / 9007199254740992.0
samp_c_neg88:   dq -88.0
samp_c_zero:    dq 0.0
samp_c_one:     dq 1.0
samp_c_log2e:   dq 1.44269504088896340736
samp_c_ln2:     dq 0.69314718055994530942
samp_c_p7:      dq 0.00019841269841269841   ; 1/5040
samp_c_p6:      dq 0.00138888888888888889   ; 1/720
samp_c_p5:      dq 0.00833333333333333333   ; 1/120
samp_c_p4:      dq 0.04166666666666666667   ; 1/24
samp_c_p3:      dq 0.16666666666666666667   ; 1/6
samp_c_p2:      dq 0.5                      ; 1/2
samp_c_min_t:   dq 1.0e-6
samp_c_f32_one: dd 0x3F800000               ; 1.0f

section .bss
align 16
samp_id:        resd 512                    ; working token IDs (2 KiB)
samp_val:       resd 512                    ; working f32 logits (2 KiB)
samp_p:         resq 512                    ; working f64 probabilities (4 KiB)

section .text

; ----------------------------------------------------------------------------
; samp_splitmix64_mix(rdi = z) -> rax
; ----------------------------------------------------------------------------
samp_splitmix64_mix:
    mov rax,rdi
    mov rcx,rax
    shr rcx,30
    xor rax,rcx
    mov rdx,0xBF58476D1CE4E5B9
    imul rax,rdx
    mov rcx,rax
    shr rcx,27
    xor rax,rcx
    mov rdx,0x94D049BB133111EB
    imul rax,rdx
    mov rcx,rax
    shr rcx,31
    xor rax,rcx
    ret

; ----------------------------------------------------------------------------
; samp_init_rng(rdi = seed_u64) -> rax = splitmix64(seed ^ 0x9E3779B97F4A7C15)
; ----------------------------------------------------------------------------
samp_init_rng:
    mov rax,0x9E3779B97F4A7C15
    xor rdi,rax
    jmp samp_splitmix64_mix

; ----------------------------------------------------------------------------
; samp_uniform_f64(rbp = CBSlot*) -> xmm0 in [0.0, 1.0)
; Clobbers: rax, rcx, rdx, rdi
; ----------------------------------------------------------------------------
samp_uniform_f64:
    mov rax,0x9E3779B97F4A7C15
    add [rbp+CBSlot.rng_state],rax
    mov rdi,[rbp+CBSlot.rng_state]
    call samp_splitmix64_mix
    shr rax,11
    cvtsi2sd xmm0,rax
    mulsd xmm0,[samp_c_inv2p53]
    ret

; ----------------------------------------------------------------------------
; samp_exp_f64(xmm0 = x <= 0.0) -> xmm0 = exp(x) (relative err < 6e-9)
; Clobbers: rax, xmm1, xmm2
; ----------------------------------------------------------------------------
samp_exp_f64:
    ucomisd xmm0,[samp_c_neg88]
    ja .not_under
    xorpd xmm0,xmm0
    ret
.not_under:
    ucomisd xmm0,[samp_c_zero]
    jb .in_range
    movsd xmm0,[samp_c_one]
    ret
.in_range:
    ; k = round(x * log2(e)) in [-127..0]
    movapd xmm1,xmm0
    mulsd xmm1,[samp_c_log2e]
    cvtsd2si rax,xmm1
    cvtsi2sd xmm2,rax
    mulsd xmm2,[samp_c_ln2]
    subsd xmm0,xmm2                 ; r = x - k * ln(2), |r| <= 0.347

    ; Degree-7 Horner polynomial for exp(r)
    movsd xmm1,[samp_c_p7]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_p6]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_p5]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_p4]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_p3]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_p2]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_one]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c_one]

    ; Multiply by 2^k via IEEE-754 exponent ((k + 1023) << 52)
    add rax,1023
    shl rax,52
    movq xmm2,rax
    mulsd xmm1,xmm2
    movapd xmm0,xmm1
    ret

; ----------------------------------------------------------------------------
; samp_argmax_row(edi = row_idx in 0..7) -> eax = best_tok_id
; Deterministic exact argmax over HOST_SAMP_BUF[row_idx] (used for greedy
; slots sharing a mixed CB batch with sampled slots).
; ----------------------------------------------------------------------------
samp_argmax_row:
    mov rax,[g_arena]
    add rax,HOST_SAMP_BUF
    mov ecx,edi
    shl rcx,12                      ; row_idx * 4096
    add rax,rcx                     ; rax = idx[512], rax+2048 = val[512]
    mov edx,[rax]                   ; best_idx = idx[0]
    movss xmm0,[rax+2048]           ; best_val = val[0]
    mov ecx,1
.am_lp:
    cmp ecx,512
    jae .am_done
    movss xmm1,[rax+2048+rcx*4]
    ucomiss xmm1,xmm0
    jb .am_next
    ja .am_take
    ; Equal logit: break tie by smaller token ID
    cmp [rax+rcx*4],edx
    jae .am_next
.am_take:
    movaps xmm0,xmm1
    mov edx,[rax+rcx*4]
.am_next:
    inc ecx
    jmp .am_lp
.am_done:
    mov eax,edx
    ret

; ----------------------------------------------------------------------------
; samp_sample_row(rbp = CBSlot*, edi = row_idx in 0..7) -> eax = sampled tok_id
; Sorts the 512 exact top candidates descending (val desc, id asc), applies
; top_k -> temperature softmax (f64) -> min_p -> top_p -> renormalize ->
; inverse-CDF draw using slot.rng_state (exact 1 draw per call).
; ----------------------------------------------------------------------------
samp_sample_row:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; 1. Copy 512 idx & 512 val from coherent g_arena into local BSS
    mov rsi,[g_arena]
    add rsi,HOST_SAMP_BUF
    mov eax,edi
    shl rax,12                      ; row_idx * 4096
    add rsi,rax
    lea rdi,[samp_id]
    mov rcx,256                     ; 256 qwords = 2048 B (512 u32)
    rep movsq
    lea rdi,[samp_val]
    mov rcx,256                     ; 256 qwords = 2048 B (512 f32)
    rep movsq

    ; 2. Shell sort (gap = 256, 128, ..., 1): descending by val, ascending by id
    lea r14,[samp_val]
    lea r15,[samp_id]
    mov r12d,256                    ; gap
.gap_lp:
    test r12d,r12d
    jz .sort_done
    mov r13d,r12d                   ; i = gap
.i_lp:
    cmp r13d,512
    jae .gap_next
    movss xmm0,[r14+r13*4]          ; v = samp_val[i]
    mov eax,[r15+r13*4]             ; id = samp_id[i]
    mov ecx,r13d                    ; j = i
.j_lp:
    cmp ecx,r12d
    jb .j_done
    mov edx,ecx
    sub edx,r12d                    ; j - gap
    movss xmm1,[r14+rdx*4]          ; samp_val[j - gap]
    ucomiss xmm1,xmm0
    jb .j_shift                     ; val[j-gap] < v -> shift down
    ja .j_done                      ; val[j-gap] > v -> in order
    cmp [r15+rdx*4],eax             ; equal val: larger id shifts down
    jbe .j_done
.j_shift:
    movss [r14+rcx*4],xmm1
    mov ebx,[r15+rdx*4]
    mov [r15+rcx*4],ebx
    mov ecx,edx
    jmp .j_lp
.j_done:
    movss [r14+rcx*4],xmm0
    mov [r15+rcx*4],eax
    inc r13d
    jmp .i_lp
.gap_next:
    shr r12d,1
    jmp .gap_lp
.sort_done:

    ; 3. Apply top_k -> m in r12d (1..512)
    ; top_k = 0 or >= 512 keeps all 512 candidates, never the full vocabulary (see the file header)
    mov r12d,512
    mov eax,[rbp+CBSlot.top_k]
    test eax,eax
    jz .topk_ok
    cmp eax,r12d
    jae .topk_ok
    mov r12d,eax
.topk_ok:
    ; Fast path: top_k == 1 (consume 1 RNG draw for lockstep invariance, return argmax)
    cmp r12d,1
    ja .do_softmax
    call samp_uniform_f64
    mov eax,[r15]
    jmp .ret_tok

.do_softmax:
    ; 4. Softmax in f64: w[i] = exp((val[i] - max_v) / temp)
    xorps xmm3,xmm3
    cvtss2sd xmm3,[r14]             ; xmm3 = max_v (f64)
    xorps xmm4,xmm4
    cvtss2sd xmm4,[rbp+CBSlot.temp] ; xmm4 = temp (f64)
    ucomisd xmm4,[samp_c_min_t]
    ja .temp_ok
    movsd xmm4,[samp_c_min_t]
.temp_ok:
    movsd xmm5,[samp_c_one]
    divsd xmm5,xmm4                 ; xmm5 = inv_T (f64)

    lea rbx,[samp_p]
    xorpd xmm6,xmm6                 ; xmm6 = sum_w
    xor r13d,r13d
.sm_lp:
    cmp r13d,r12d
    jae .sm_norm
    xorps xmm0,xmm0
    cvtss2sd xmm0,[r14+r13*4]
    subsd xmm0,xmm3                 ; val[i] - max_v <= 0
    mulsd xmm0,xmm5                 ; * inv_T
    call samp_exp_f64               ; clobbers rax, xmm1, xmm2 (preserves xmm3..xmm6!)
    movsd [rbx+r13*8],xmm0
    addsd xmm6,xmm0
    inc r13d
    jmp .sm_lp

.sm_norm:
    movsd xmm1,[samp_c_one]
    divsd xmm1,xmm6                 ; 1.0 / sum_w
    xor r13d,r13d
.norm1_lp:
    cmp r13d,r12d
    jae .do_min_p
    movsd xmm0,[rbx+r13*8]
    mulsd xmm0,xmm1
    movsd [rbx+r13*8],xmm0
    inc r13d
    jmp .norm1_lp

    ; 5. Apply min_p (if > 0.0): keep i where p[i] >= min_p * p[0] (always >= 1)
.do_min_p:
    xorps xmm0,xmm0
    cvtss2sd xmm0,[rbp+CBSlot.min_p]
    ucomisd xmm0,[samp_c_zero]
    jbe .do_top_p
    mulsd xmm0,[rbx]                ; min_thr = min_p * p[0]
    mov r13d,1
.minp_lp:
    cmp r13d,r12d
    jae .do_top_p
    ucomisd xmm0,[rbx+r13*8]        ; min_thr > p[i] ?
    ja .minp_cut
    inc r13d
    jmp .minp_lp
.minp_cut:
    mov r12d,r13d

    ; 6. Apply top_p nucleus cutoff (if < 1.0): include first token pushing cumsum >= top_p
.do_top_p:
    xorps xmm0,xmm0
    cvtss2sd xmm0,[rbp+CBSlot.top_p]
    ucomisd xmm0,[samp_c_one]
    jae .renorm2
    xorpd xmm1,xmm1                 ; cumsum
    xor r13d,r13d
.topp_lp:
    cmp r13d,r12d
    jae .renorm2
    addsd xmm1,[rbx+r13*8]
    ucomisd xmm1,xmm0               ; cumsum >= top_p ?
    jae .topp_cut
    inc r13d
    jmp .topp_lp
.topp_cut:
    lea r12d,[r13d+1]

    ; 7. Renormalize p[0..m-1]
.renorm2:
    xorpd xmm6,xmm6
    xor r13d,r13d
.sum2_lp:
    cmp r13d,r12d
    jae .div2
    addsd xmm6,[rbx+r13*8]
    inc r13d
    jmp .sum2_lp
.div2:
    movsd xmm1,[samp_c_one]
    divsd xmm1,xmm6
    xor r13d,r13d
.norm2_lp:
    cmp r13d,r12d
    jae .draw_tok
    movsd xmm0,[rbx+r13*8]
    mulsd xmm0,xmm1
    movsd [rbx+r13*8],xmm0
    inc r13d
    jmp .norm2_lp

    ; 8. Draw u ~ Uniform[0, 1) and inverse-CDF sample
.draw_tok:
    call samp_uniform_f64           ; xmm0 = u in [0, 1)
    xorpd xmm1,xmm1                 ; cumsum
    xor r13d,r13d
.cdf_lp:
    cmp r13d,r12d
    jae .cdf_fallback
    addsd xmm1,[rbx+r13*8]
    ucomisd xmm1,xmm0               ; cumsum > u (i.e. u < cumsum) ?
    ja .cdf_hit
    inc r13d
    jmp .cdf_lp
.cdf_hit:
    mov eax,[r15+r13*4]
    jmp .ret_tok
.cdf_fallback:
    lea ecx,[r12d-1]
    mov eax,[r15+rcx*4]
.ret_tok:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; run_samp_topk(edi = n_rows in 1..8)
; Enqueues KSLOT_QSA_SAMP_TOPK on ACT_LOGITS -> [g_arena + HOST_SAMP_BUF].
; ----------------------------------------------------------------------------
%if SAMP_TOPK
run_samp_topk:
    push rbx
    mov rbx,[g_state]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x00],rdx               ; logits
    lea rdx,[rax+HOST_SAMP_BUF]
    mov [r9+0x08],rdx               ; out_buf
    mov dword [r9+0x10],Q4_N_VOCAB  ; V = 248320
    mov [r9+0x14],edi               ; B = n_rows
    mov qword [r9+0x18],0
    mov edx,edi
    shl edx,10                      ; n_rows * 1024 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QSA_SAMP_TOPK
    mov rsi,r9
    mov ecx,1024
    mov r8d,17920
    mov r9d,1
    call kfd_enqueue
    pop rbx
    ret
%endif
