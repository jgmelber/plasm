; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/sample_tp.asm
; Host sampler of the tensor-parallel engine: the seeded top-k / top-p / min-p
; inverse-CDF draw of the single-GPU SERVE_CB build (cb_sample_row), over the
; merged per-rank k_logit_sample candidates.
;
;   tp_sample(edi = count, rsi = params, edx = argmax id) -> eax = token
;     candidates in samp_vals / samp_ids [0 .. count-1] (count <= TP_SAMP_MAX);
;     params: f32 temp, f32 top_p, u32 top_k, f32 min_p, u64 rng_state.
;     They are sorted (value descending, id ascending), cut to SAMP_MAX_CAND,
;     then sampled exactly as cb_sample_row.
;   tp_samp_max: u32 TP_SAMP_MAX, the capacity of samp_vals / samp_ids (the
;     merge in main_tp.asm stops there)
;   splitmix64_mix(rdi) -> rax (seeding: state = mix(seed ^ 0x9E3779B97F4A7C15))
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"

%define TP_SAMP_MAX     (8 * SAMP_MAX_CAND)         ; SAMP_MAX_CAND per rank, up to 8 ranks

global tp_sample
global splitmix64_mix
global samp_vals
global samp_ids
global tp_samp_max

section .rodata
align 8
samp_zero:      dq 0x0000000000000000       ; 0.0
samp_one:       dq 0x3FF0000000000000       ; 1.0
samp_inv_ln2:   dq 0x3FF71547652B82FE       ; 1.0 / ln(2)
samp_ln2:       dq 0x3FE62E42FEFA39EF       ; ln(2)
samp_neg88:     dq 0xC056000000000000       ; -88.0
samp_c2:        dq 0x3FE0000000000000       ; 1/2
samp_c3:        dq 0x3FC5555555555555       ; 1/6
samp_c4:        dq 0x3FA5555555555555       ; 1/24
samp_c5:        dq 0x3F81111111111111       ; 1/120
samp_c6:        dq 0x3F56C16C16C16C17       ; 1/720
samp_c7:        dq 0x3F2A01A01A01A01A       ; 1/5040
samp_inv_2p53:  dq 0x3CA0000000000000       ; 2^-53
samp_one_f32:   dd 0x3F800000               ; 1.0f
samp_zero_f32:  dd 0x00000000               ; 0.0f
tp_samp_max:    dd TP_SAMP_MAX              ; entries of samp_vals / samp_ids

section .bss
alignb 16
samp_vals:      resd TP_SAMP_MAX
samp_ids:       resd TP_SAMP_MAX
samp_probs:     resq TP_SAMP_MAX

section .text
splitmix64_mix:
    mov rax,rdi
    mov rdx,rax
    shr rdx,30
    xor rax,rdx
    mov rcx,0xBF58476D1CE4E5B9
    imul rax,rcx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov rcx,0x94D049BB133111EB
    imul rax,rcx
    mov rdx,rax
    shr rdx,31
    xor rax,rdx
    ret

splitmix64_u01:
    mov rax,[rdi]
    mov rcx,0x9E3779B97F4A7C15
    add rax,rcx
    mov [rdi],rax
    mov rdi,rax
    call splitmix64_mix
    shr rax,11
    cvtsi2sd xmm0,rax
    mulsd xmm0,[samp_inv_2p53]
    ret

exp_f64_le0:
    minsd xmm0,[samp_zero]
    ucomisd xmm0,[samp_neg88]
    jb .exp_zero
    movsd xmm1,xmm0
    mulsd xmm1,[samp_inv_ln2]
    cvtsd2si eax,xmm1
    cvtsi2sd xmm2,eax
    mulsd xmm2,[samp_ln2]
    subsd xmm0,xmm2
    movsd xmm1,[samp_c7]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c6]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c5]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c4]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c3]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_c2]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_one]
    mulsd xmm1,xmm0
    addsd xmm1,[samp_one]
    add eax,1023
    movsxd rax,eax
    shl rax,52
    movq xmm2,rax
    mulsd xmm1,xmm2
    movsd xmm0,xmm1
    ret
.exp_zero:
    xorpd xmm0,xmm0
    ret

tp_sample:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15d,edi                ; count
    mov r12,rsi                 ; params
    mov ebp,edx                 ; exact argmax id
    cmp dword [r12 + 0],0
    je .ret_argmax
    test r15d,r15d
    jz .ret_argmax_rng
    cmp dword [r12 + 8],1
    je .ret_argmax_rng
    ; Shell sort descending by samp_vals (f32), tie-break ascending by samp_ids (u32)
    mov ebx,TP_SAMP_MAX / 2
.sh_gap:
    cmp ebx,r15d
    jae .sh_next_gap
    mov ecx,ebx                 ; i = gap
.sh_i:
    cmp ecx,r15d
    jae .sh_next_gap
    movss xmm1,[samp_vals + rcx*4]
    mov r9d,[samp_ids + rcx*4]
    mov edx,ecx                 ; j = i
.sh_j:
    cmp edx,ebx
    jb .sh_ins
    mov r8d,edx
    sub r8d,ebx                 ; j - gap
    movss xmm0,[samp_vals + r8*4]
    mov r10d,[samp_ids + r8*4]
    ucomiss xmm1,xmm0
    ja .sh_shift                ; cur_val > prev_val
    jb .sh_ins                  ; cur_val < prev_val
    jp .sh_ins                  ; NaN guard
    cmp r10d,r9d
    jbe .sh_ins                 ; equal val: keep smaller id first
.sh_shift:
    movss [samp_vals + rdx*4],xmm0
    mov [samp_ids + rdx*4],r10d
    mov edx,r8d
    jmp .sh_j
.sh_ins:
    movss [samp_vals + rdx*4],xmm1
    mov [samp_ids + rdx*4],r9d
    inc ecx
    jmp .sh_i
.sh_next_gap:
    shr ebx,1
    jnz .sh_gap

    cmp r15d,SAMP_MAX_CAND
    jbe .cap_ok
    mov r15d,SAMP_MAX_CAND
.cap_ok:
    ; 1. top_k truncation (if top_k > 0 and top_k < count)
    mov eax,[r12 + 8]
    test eax,eax
    jz .topk_done
    cmp eax,r15d
    jae .topk_done
    mov r15d,eax
.topk_done:

    ; 2. Compute FP64 unnormalized softmax weights w[i] = exp((v[i] - v[0]) / temp)
    cvtss2sd xmm6,[samp_vals]           ; xmm6 = v_max
    cvtss2sd xmm7,[r12 + 0]
    movsd xmm0,[samp_one]
    divsd xmm0,xmm7
    movsd xmm7,xmm0                     ; xmm7 = 1.0 / temp
    xorpd xmm8,xmm8                     ; xmm8 = Z = 0.0
    xor ebx,ebx
.sm_lp:
    cmp ebx,r15d
    jae .sm_done
    cvtss2sd xmm0,[samp_vals + rbx*4]
    subsd xmm0,xmm6
    mulsd xmm0,xmm7
    call exp_f64_le0
    movsd [samp_probs + rbx*8],xmm0
    addsd xmm8,xmm0
    inc ebx
    jmp .sm_lp
.sm_done:

    ; 3. min_p truncation (w[0]==1.0, monotonic -> keep i while w[i] >= min_p, always >= 1)
    cvtss2sd xmm3,[r12 + 12]
    ucomisd xmm3,[samp_zero]
    jbe .minp_done
    movsd xmm8,[samp_probs]             ; Z = w[0]
    mov ebx,1
.minp_lp:
    cmp ebx,r15d
    jae .minp_cut
    movsd xmm0,[samp_probs + rbx*8]
    ucomisd xmm0,xmm3
    jb .minp_cut
    addsd xmm8,xmm0
    inc ebx
    jmp .minp_lp
.minp_cut:
    mov r15d,ebx
.minp_done:

    ; 4. top_p nucleus cutoff (smallest prefix with cumsum >= top_p * Z, always >= 1)
    cvtss2sd xmm3,[r12 + 4]
    ucomisd xmm3,[samp_one]
    jae .topp_done
    movsd xmm4,xmm3
    mulsd xmm4,xmm8                     ; thresh = top_p * Z
    xorpd xmm5,xmm5                     ; cum = 0.0
    xor ebx,ebx
.topp_lp:
    cmp ebx,r15d
    jae .topp_cut
    addsd xmm5,[samp_probs + rbx*8]
    inc ebx
    ucomisd xmm5,xmm4
    jae .topp_cut
    jmp .topp_lp
.topp_cut:
    mov r15d,ebx
    movsd xmm8,xmm5                     ; updated Z = sum of kept prefix
.topp_done:

    ; 5. Coupled Inverse-CDF draw: u ~ Uniform[0, 1) from slot.rng_state
    lea rdi,[r12 + 16]
    call splitmix64_u01
    mulsd xmm0,xmm8                     ; target = u * Z
    xorpd xmm5,xmm5                     ; cum = 0.0
    xor ebx,ebx
.cdf_lp:
    cmp ebx,r15d
    jae .cdf_last
    addsd xmm5,[samp_probs + rbx*8]
    ucomisd xmm5,xmm0
    ja .cdf_pick
    inc ebx
    jmp .cdf_lp
.cdf_last:
    lea ebx,[r15d - 1]
.cdf_pick:
    mov eax,[samp_ids + rbx*4]
    jmp .samp_ret

.ret_argmax_rng:
    lea rdi,[r12 + 16]
    call splitmix64_u01
.ret_argmax:
    mov eax,ebp
.samp_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
