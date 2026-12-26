; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx90a/engines/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B CDNA2 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on AMD Instinct MI250 / MI210 (gfx90a, wave64)
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%if B_VERIFY == 8               ; MTP_K=7: the verify runs rows 0..3 and 4..7 as two B=4
%define B8_HALVES               ; halves per layer (B8_TOGGLE); all B=4 kernels as they are
%undef B_VERIFY
%define B_VERIFY 4
%endif

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern kfd_prof_mark
extern kfd_hdp_ptr
%ifdef N_SEQ
extern kfd_grid_y
%endif

extern qwen4_load_models
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_head_split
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
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4
extern g_tok_embd_dev
extern g_ple_table_dev
extern ple_mult

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0
m_env_hsplit:   db 'PLASM_HEAD_LAYOUT=split',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM CDNA2 (gfx90a) ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_sum_isl:      db 'Summary: ISL ',0
m_sum_osl:      db '  OSL ',0
m_sum_ttft:     db '  TTFT (ms): ',0
m_synth:        db 'Prompt: synthetic token ids (xorshift32, seed 0x2545F491, 256 + x % 240000)',10,0
s_opt_synth:    db '--synth-isl',0
s_opt_maxtok:   db '--max-tokens',0
s_opt_noeos:    db '--ignore-eos',0
m_bad_num:      db 'ERROR: --synth-isl / --max-tokens expect an integer in 1..2048.',10,0
m_bad_len:      db 'ERROR: prompt + --max-tokens + MTP_K + 1 exceeds Q4_MAX_SEQ (2048 positions).',10,0
section .data
g_max_tokens:   dd 80          ; --max-tokens N (output cap)
section .rodata
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

; Slot guard: each kernel copy to the code arena (LOAD_K, NSG_LOAD,
; DF_LOAD_K) records its slot and size; the end of this file stops the build
; if a kernel is larger than the distance to the next slot.
%assign SG_N 0
%macro SG_REC 2                    ; slot, size
%assign SG_N (SG_N + 1)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2)
%endmacro

INCBIN_K bk_gemv_q8,     "build/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,    "build/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,   "build/k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,    "build/k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,     "build/k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,     "build/k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,     "build/k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,   "build/k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,     "build/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,  "build/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,  "build/k_hc_combine.bin"
INCBIN_K bk_ple_gate,    "build/k_ple_gate.bin"
INCBIN_K bk_ple_conv,    "build/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,  "build/k_conv4_silu.bin"
INCBIN_K bk_delta128,    "build/k_delta128.bin"
INCBIN_K bk_qk_norm_rope,"build/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,    "build/k_gqa_gate.bin"
INCBIN_K bk_moe_router,  "build/k_moe_router.bin"
INCBIN_K bk_swiglu,      "build/k_swiglu.bin"
INCBIN_K bk_scale_silu,  "build/k_scale_silu.bin"
INCBIN_K bk_add_shexp,   "build/k_add_shexp.bin"
INCBIN_K bk_argmax_s1,   "build/k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,   "build/k_argmax_s2.bin"
INCBIN_K bk_zero_f32,    "build/k_zero_f32.bin"
INCBIN_K bk_init_hc,     "build/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,  "build/k_quant_q8_1.bin"
INCBIN_K bk_mtp_pack_eh, "build/k_mtp_pack_eh.bin"
INCBIN_K bk_copy_f32,    "build/k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,  "build/k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4, "build/k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,    "build/k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,   "build/k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,"build/k_hc_comb_norm.bin"
INCBIN_K bk_moe_gu_q4k,  "build/k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,  "build/k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,"build/k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,"build/k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,"build/k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,  "build/k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,  "build/k_moe_dn_q6k.bin"
INCBIN_K bk_hc_up_mix,   "build/k_hc_up_mix_b4.bin"
INCBIN_K bk_rtr_dedup,   "build/k_router_select_dedup_b4.bin"
INCBIN_K bk_gemv_q4_0_b6,"build/k_gemv_q4_0_b6.bin"
INCBIN_K bk_gemv_q8_b6,  "build/k_gemv_q8_b6.bin"
INCBIN_K bk_conv4_b6,    "build/k_conv4_silu_b6.bin"
%ifdef N_SEQ                     ; no B = 6 verify: the slot holds k_delta128 -DVCOL
INCBIN_K bk_delta128_b6, "build/k_delta128_vcol.bin"
%else
INCBIN_K bk_delta128_b6, "build/k_delta128_b6.bin"
%endif
INCBIN_K bk_moe_dedup_b6,"build/k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128,"build/k_moe_gu_q4k_b128.bin"
INCBIN_K bk_moe_gu_q5k_b128,"build/k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"build/k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128,"build/k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128,"build/k_moe_dn_q6k_b128.bin"
INCBIN_K bk_gemv_q4_0_b4_fast,"build/k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast,"build/k_gemv_q8_b4_fast.bin"
INCBIN_K bk_delta128_b4_fast,"build/k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"build/k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,"build/k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_lmhead_b4_hs, "build/k_lmhead_q4_0_b4_r128_hs.bin"
INCBIN_K bk_gemv_q4_0_hs, "build/k_gemv_q4_0_hs.bin"
INCBIN_K bk_lmhead_b1_r128,"build/k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"build/k_argmax_partials.bin"
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast.bin"
INCBIN_K bk_gdn_conv_delta_b4, "build/k_gdn_conv_delta_b4.bin"
INCBIN_K bk_gemv_q8_b4_k256,"build/k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"build/k_gemv_q8_b4_k8192.bin"
INCBIN_K bk_shexp_gu_swiglu_b4,"build/k_shexp_gu_swiglu_b4.bin"
INCBIN_K bk_gemv_q4_0_b4_dual,"build/k_gemv_q4_0_b4_dual.bin"
INCBIN_K bk_hc_dn_b4,    "build/k_hc_dn_b4.bin"
INCBIN_K bk_hc_up_mix2,  "build/k_hc_up_c8_b4.bin"
INCBIN_K bk_gemv_q4_0_b4_lx,"build/k_gemv_q4_0_b4_lx.bin"
INCBIN_K bk_gemv_q5k_sk,"build/k_gemv_q5k_sk.bin"
INCBIN_K bk_tok_embed,  "build/k_tok_embed.bin"
INCBIN_K bk_ple_lookup, "build/k_ple_lookup.bin"
%ifdef SAMPLING
INCBIN_K bk_sample, "build/k_sample.bin"
INCBIN_K bk_lmhead_smp, "build/k_lmhead_q4_0_b4_r128_smp.bin"
INCBIN_K bk_lmhead_hs_smp, "build/k_lmhead_q4_0_b4_r128_hs_smp.bin"
%endif
%ifdef B8_HALVES
INCBIN_K bk_step_accept, "build/k_step_accept7.bin"
INCBIN_K bk_gemv_q4_0_b8_lx, "build/k_gemv_q4_0_b8_lx.bin"
INCBIN_K bk_hc_dn_b8, "build/k_hc_dn_b8.bin"
INCBIN_K bk_shexp_gu_b8, "build/k_shexp_gu_swiglu_b8.bin"
INCBIN_K bk_gdn_norm_gate_b8, "build/k_gdn_norm_gate_b8.bin"
INCBIN_K bk_gemv_q8_b8_fast, "build/k_gemv_q8_b8_fast.bin"
INCBIN_K bk_gemv_bf16_b8, "build/k_gemv_bf16_b8.bin"
INCBIN_K bk_hc_up_b8, "build/k_hc_up_c8_b8.bin"
INCBIN_K bk_shexp_dn_b8, "build/k_gemv_q4_0_b8.bin"
INCBIN_K bk_rtr_dedup_b8, "build/k_router_select_dedup_b8.bin"
INCBIN_K bk_moe_gu_q4k_b8, "build/k_moe_gu_q4k_b128_b8.bin"
INCBIN_K bk_moe_gu_q5k_b8, "build/k_moe_gu_q5k_b128_b8.bin"
INCBIN_K bk_moe_gu_iq4xs_b8, "build/k_moe_gu_iq4xs_b128_b8.bin"
INCBIN_K bk_moe_dn_q5k_b8, "build/k_moe_dn_q5k_b128_b8.bin"
INCBIN_K bk_moe_dn_q6k_b8, "build/k_moe_dn_q6k_b128_b8.bin"
INCBIN_K bk_qk_norm_rope_b8, "build/k_qk_norm_rope_b8.bin"
INCBIN_K bk_gqa_gate_fast_b8, "build/k_gqa_gate_fast_b8.bin"
INCBIN_K bk_gemv_q4_0_b4_dual_b8, "build/k_gemv_q4_0_b4_dual_b8.bin"
INCBIN_K bk_lmhead_b8_r128, "build/k_lmhead_q4_0_b4_r128_b8.bin"
INCBIN_K bk_quant_q8_1_b8, "build/k_quant_q8_1_b8.bin"
INCBIN_K bk_hc_norm_b8, "build/k_hc_norm_b8.bin"
INCBIN_K bk_ple_gate_b8, "build/k_ple_gate_b8.bin"
INCBIN_K bk_ple_conv8, "build/k_ple_conv8.bin"
INCBIN_K bk_gdn_conv_delta_b8, "build/k_gdn_conv_delta_b4_b8.bin"
%else
INCBIN_K bk_step_accept, "build/k_step_accept.bin"
%endif
%ifdef N_SEQ
INCBIN_K bk_gemv_q4_0_bn_lx, "build/k_gemv_q4_0_bn_lx.bin"
INCBIN_K bk_ns_g4, "build/k_ns_g4.bin"
INCBIN_K bk_ns_dedup4, "build/k_ns_dedup4.bin"
INCBIN_K bk_gemv_q4_0_mf, "build/k_gemv_q4_0_mf.bin"
INCBIN_K bk_gemv_q4_0_mfc, "build/k_gemv_q4_0_mfc.bin"
INCBIN_K bk_gemv_q8_0_mf, "build/k_gemv_q8_0_mf.bin"
%ifdef NS_GQA
INCBIN_K bk_gqa_ns, "build/k_gqa_ns.bin"
%endif
%ifdef NS_HEAD
INCBIN_K bk_ns_head, "build/k_lmhead_q4_0_ns.bin"
INCBIN_K bk_ns_afin, "build/k_ns_argmax_fin.bin"
INCBIN_K bk_ns_bf16, "build/k_ns_gemv_bf16.bin"
%endif
%endif

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; cached executable VRAM for all kernel binaries
g_ka_base:      resq 1          ; kernarg ring base (VRAM if the HDP flush page exists, else GTT arena)
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; ST_TOTAL_SIZE bytes of VRAM_PUBLIC state + activations
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_wgrp:         resq 1          ; base VA of the checkpoint group the next verify writes
g_hc8_ctr:      resq 1          ; k_hc_up_c8_b4 counter VA (real g_state + ACT_HC8_CTR)
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
%ifdef B8_HALVES
g_b4_bases:     resq 8
%else
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
%endif
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
tok_hist:       resd Q4_MAX_SEQ
g_synth_isl:    resd 1          ; --synth-isl N (0: chat prompt)
g_ignore_eos:   resd 1          ; --ignore-eos
g_ttft_ms:      resq 1
%ifdef MULTI_PROMPT
g_mp_cur:       resq 1          ; MULTI_PROMPT: next line in mp_buf (0: file not read yet)
g_mp_n:         resq 1          ; prompts done
mp_buf:         resb 0x1000000  ; prompt file: per line "max_tokens,id,id,..."
%endif
ts_pf:          resq 2
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
path_s1:        resb 512
path_s2:        resb 512
g_pt_ptr:       resq 1          ; GPU decode loop: next kernarg patch entry (VRAM table)
g_stage_n:      resq 1          ; staged packets
g_stage_buf:    resb 4096*32    ; staged kfd_enqueue arguments
g_pt_on:        resb 1          ; 1: PREG records patch entries
g_stage:        resb 1          ; 1: q4_enqueue stages the packet
%ifdef B8_HALVES
alignb 8
g_b8_other:     resq 4          ; the other half's g_state, g_gdn_cur, g_conv_cur, g_ple_cur
g_b8_real:      resq 1          ; g_state of half 0 (token history, KV, H_TRUNK)
g_b8_pf:        resd 1          ; g_pf_layer of the other half (half 1: -1, no run-ahead prefetch)
g_half:         resb 1          ; 1: half 1 (rows 4..7) is set up
%endif
%ifdef N_SEQ
alignb 64
ns_ka_shadow:   resb (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) ; host kernarg ring (ALLOC_KA)
g_ns_ka_vram:   resq 1          ; VRAM kernarg ring: N_SEQ copies of each 128 B kernarg
g_ns_stub:      resq 1          ; next kernel entry stub (256 B each, after the kernels)
ns_np:          resq 1          ; prompt tokens
ns_mode:        resb 1          ; ns_ka_expand mode of the next dispatch (0 per sequence, 1 once, 2 per 4 sequences)
alignb 8
ns_shift:       resq 1
ns_cnt:         resd 1
ns_out:         resd N_SEQ * Q4_MAX_SEQ
%endif

section .text
global _start

fatal:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; print_u64(rdi = val)
print_u64:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

; GPU decode loop: q4_enqueue = kfd_enqueue, but with g_stage = 1 it stores the
; packet; q4_flush enqueues the stored packets (after the step's accept packet)
q4_enqueue:
%ifdef N_SEQ
    call ns_ka_expand
%endif
    cmp byte [g_stage],0
    je kfd_enqueue
    mov rax,[g_stage_n]
    inc qword [g_stage_n]
    shl rax,5
    mov [g_stage_buf+rax],rdi
    mov [g_stage_buf+rax+8],rsi
    mov [g_stage_buf+rax+16],edx
    mov [g_stage_buf+rax+20],ecx
    mov [g_stage_buf+rax+24],r8d
    mov [g_stage_buf+rax+28],r9d
    ret
q4_flush:
    push rbx
    xor ebx,ebx
.lp:
    cmp rbx,[g_stage_n]
    jae .done
    mov rax,rbx
    shl rax,5
    mov rdi,[g_stage_buf+rax]
    mov rsi,[g_stage_buf+rax+8]
    mov edx,[g_stage_buf+rax+16]
    mov ecx,[g_stage_buf+rax+20]
    mov r8d,[g_stage_buf+rax+24]
    mov r9d,[g_stage_buf+rax+28]
    call kfd_enqueue
    inc rbx
    jmp .lp
.done:
    mov qword [g_stage_n],0
    pop rbx
    jmp kfd_kick
%define kfd_enqueue q4_enqueue

; GPU decode loop: kernarg field %1 of this step gets + K*%2 (kind 0: u32,
; 1: u64) or + k_last*%2 (kind 2: u64) from k_step_accept. Keeps all registers.
%macro PREG 3
    cmp byte [g_pt_on],0
    je %%no
    push rax
    push rdx
    lea rdx,[%1]
    mov rax,[g_pt_ptr]
    mov [rax],rdx
    mov dword [rax+8],%2
    mov dword [rax+12],%3
    add qword [g_pt_ptr],16
    pop rdx
    pop rax
%%no:
%endmacro

; Helper: allocate a 96-byte kernarg slot from the per-token arena into %1
%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Helper: enqueue kernel at KSLOT_%1 with kernarg in r9
; Preserves rbx, r12..r15
%macro ENQ 5                    ; kslot, grid_x, block_x, lds_bytes, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro
%include "pf_host.inc"
%ifdef DRAFT_DF2
%include "df_host.inc"        ; DFlash2 block drafter (make MTP_K=7 DF2=1)
%endif
%ifdef SAMPLING
%include "smp_host.inc"
%endif
%ifdef N_SEQ
%include "ns_host.inc"
%ifdef NS_GMOE
%include "ns_moe.inc"
%endif
%ifdef NS_PF
%include "ns_pf.inc"
%endif
%endif

; checkpoint read pointer (patch kind 2); B=8 half 1 reads slot 3 of half 0: no patch
%macro PREG_RD 1
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne %%no
%endif
    PREG %1, 0x04000000, 2
%%no:
%endmacro

%ifdef B8_HALVES
; swap half 0 <-> half 1: activation base (g_state, rbx), positions (r13d +- 4),
; checkpoint write slots (g_b4_bases 0..3 <-> 4..7), read slots (*_cur)
%macro B8_XCHG 2
    mov rax,[%1]
    xchg rax,[%2]
    mov [%1],rax
%endmacro
%macro B8_TOGGLE 0
    xor byte [g_half],1
    B8_XCHG g_b8_other, g_state
    B8_XCHG g_b8_other+8, g_gdn_cur
    B8_XCHG g_b8_other+16, g_conv_cur
    B8_XCHG g_b8_other+24, g_ple_cur
%assign _i 0
%rep 4
    B8_XCHG g_b4_bases + _i*8, g_b4_bases + (_i + 4)*8
%assign _i (_i + 1)
%endrep
    mov rbx,[g_state]
    lea eax,[r13d - 4]
    add r13d,4
    cmp byte [g_half],0
    cmove r13d,eax
    mov eax,[g_b8_pf]
    xchg eax,[g_pf_layer]
    mov [g_b8_pf],eax
%endmacro

; end of a per-half segment that started at %1: run it for half 1, then go on in half 0
%macro B8_SEG 1
    B8_TOGGLE
    cmp byte [g_half],0
    jne %1
%endmacro

; B = 8 Q4_0 GEMV (x via LDS) over both halves: args of run_gemv_q4_0_b4 in half 0,
; half 1 x / y at +ACT_H1_OFF (k_gemv_q4_0_b8_lx: per row the code of the B = 4 kernel)
run_gemv_q4_0_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],8
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    imul edx,r8d
    add edx,32767
    shr edx,15                  ; ceil(M*K / 32768) WGs
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_B8_LX
    mov rsi,r11
    mov ecx,256
    imul r8d,r8d,10             ; LDS = 8 tokens * K/32 * 40 B
    jmp kfd_enqueue
%define Q4LX run_gemv_q4_0_b8

; B = 8 Q8_0 GEMV, K = 2048 (k_gemv_q8_b8_fast), args of run_gemv_q8_b4 in half 0
run_gemv_q8_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],8
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    shl edx,6                   ; M * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_B8_FAST
    mov rsi,r11
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
%define Q8BA run_gemv_q8_b8

; B = 8 router GEMV BF16 (k_gemv_bf16_b8, K = 2048): args of run_gemv_bf16_b4 in half 0;
; in half 1 nothing (the half 0 dispatch did both halves)
run_gemv_bf16_b8:
    cmp byte [g_half],0
    jne .ret
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4      ; fast4 path, tokens 4..7 from x1 / y1
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    shl edx,6                   ; M * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16_B8
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.ret:
    ret
%define RTRBF run_gemv_bf16_b8
%else
%define RTRBF run_gemv_bf16_b4
%define Q4LX run_gemv_q4_0_b4
%define Q8BA run_gemv_q8_b4
%macro B8_SEG 1
%endmacro
%endif

%define DX_CUR  ACT_CUR_Q8
%define DXS_CUR 2560
%define DX_MIX  ACT_MIX_Q8
%define DXS_MIX 5120
%define DX_SHG  ACT_SHEXP_G_Q8
%define DXS_SHG 640
%define KS_HC_DN KSLOT_HC_DN_B4
%define KS_HC_UP KSLOT_HC_UP_MIX2_B4
%define LDS_HC_DN 2560
%define LDS_HC_UP 1668
%define KS_GDN_NG KSLOT_GDN_NORM_GATE_Q8
%define SHDN run_gemv_q4_0_b4
%define Q5KD run_gemv_q5k
%define Q40D run_gemv_q4_0
%define Q8D  run_gemv_q8
%define HCMIX1 run_hc_mix
%define KS_DELTA128 KSLOT_DELTA128
%define HEADD run_gemv_q4_0_head
%define PLEBF RTRBF

; Helper: quantize FP32 vector -> Q8_1 (rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
%ifdef N_SEQ
%ifdef NS_MF
    cmp r8d,256
    je run_gemv_q8_mf           ; hc_up: k_gemv_q8_0_mf (ns_host.inc)
%if N_SEQ >= 32                  ; hc_dn: B4 is faster at N = 16
    cmp r8d,8192
    je run_gemv_q8_mf           ; hc_dn
%endif
%endif
    NS_GROUP4 run_gemv_q8_b4
%endif
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,5                   ; M * 32 (gfx90a: 2 rows/wave64, K-split halves)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,6                   ; gfx90a: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 Batched (reads W ONCE for B_VERIFY tokens!)
; rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,6                   ; gfx90a: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Batched DP4A GEMV Q8 (reads W ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q8_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax          ; y_stride_bytes
    mov [r11+0x24],r10d         ; x_stride_bytes
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,8192
    je .q8_k8192
    cmp r8d,256
    je .q8_k256
    cmp r8d,2048
    jb .q8_slow
    shl edx,6                   ; M * 64 (1 wave64 per row)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_k8192:
    shl edx,8                   ; M * 256 (4 wave64s per row, K=8192 hc_dn)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    jmp kfd_enqueue
.q8_k256:
    shl edx,3                   ; M * 8 work-items, gfx90a: 8 rows/wave64 (M/8 WGs)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.q8_slow:
    shl edx,6                   ; gfx90a: M * 64
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,6                   ; gfx90a: M * 64
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q5_K (rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q5k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    mov r9d,r10d
    cmp r8d,8192
    je .q5k_sk
    shl edx,6                   ; gfx90a: M * 64 (1 row/wave64, K-split)
    add rdi,KSLOT_GEMV_Q5K
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.q5k_sk:
    shl edx,8                   ; perf bw: K = 8192 split over 4 waves, 1 row/WG
    add rdi,KSLOT_GEMV_Q5K_SK
    mov ecx,256
    mov r8d,16
    jmp kfd_enqueue

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
%ifdef N_SEQ
%ifdef NS_BF16                  ; opt-in: k_ns_gemv_bf16 is 5-8x slower with cold W in the engine (scalar-load latency)
    cmp ecx,1024                ; M >= 1024, K = 2048 (PLE): all sequences, W once (ns_host.inc);
    jb .b4                      ; the router (M = 256) is faster as B = 4 groups
    cmp r8d,2048
    je run_ns_bf16
.b4:
%endif
    NS_GROUP4 run_gemv_bf16_b4
%endif
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,6                   ; gfx90a: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 Batched (reads W_bf16 ONCE for B_VERIFY tokens!)
run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,6                   ; gfx90a: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 Batched (reads W_q4_0 ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W_q4_0, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,2048
    je .q4_fast
    cmp r8d,4096
    jne .q4_slow
.q4_fast:
    ; gfx90a: 4 virtual rows (2048-element segments) per wave64, K = 2048 / 4096
    imul edx,r8d
    cmp edx,(4096*2048)
    jae .q4_lx
    add edx,8191
    shr edx,13                  ; ceil(M*K / 8192) waves
    shl edx,6
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_lx:
    ; perf bw: M*K >= 4096*2048: x through LDS, WG = 4 waves = 16 vrows
    add edx,32767
    shr edx,15                  ; ceil(M*K / 32768) WGs
    shl edx,8
    add rdi,KSLOT_GEMV_Q4_0_B4_LX
    mov ecx,256
    imul r8d,r8d,5              ; LDS = 4 tokens * K/32 * 40 B = 5 K
    jmp kfd_enqueue
.q4_slow:
    shl edx,6                   ; gfx90a: M * 64
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,6                   ; gfx90a: M * 64
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0_head:             ; LM head: the split-layout kernel if g_head_split
%ifndef N_SEQ                   ; N_SEQ: fall through to the batched (BN / MF) head
    movzx eax,byte [g_head_split]
    imul eax,eax,(KSLOT_GEMV_Q4_0_HS - KSLOT_GEMV_Q4_0)
    jmp run_gemv_q4_0.k
%endif
%ifdef NS_HEAD
    jmp run_ns_head             ; LM head + argmax (ns_host.inc)
%endif
run_gemv_q4_0:
%if %isdef(N_SEQ) && !%isdef(NS_NOBN)
    cmp r8d,2048
    je run_gemv_q4_0_bn
    cmp r8d,4096
    je run_gemv_q4_0_bn
    NS_GROUP4 run_gemv_q4_0_b4
%endif
    xor eax,eax
.k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; gfx90a: M * 16 (4 rows/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    add rdi,rax
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call Deduplicated B=4 MoE Down-Reduce by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q5K_B128
%else
    add rdi,KSLOT_MOE_DN_Q5K
%endif
    jmp .go
.q6k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q6K_B128
%else
    add rdi,KSLOT_MOE_DN_Q6K
%endif
.go:
%if B_VERIFY == 4
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_skip                ; half 1: the B = 8 dispatch of half 0 did it
    add rdi,KSLOT_MOE_B8_D
    add edx,edx                 ; WGs >= 512: half 1
%endif
    mov ecx,512                 ; gfx90a b128 dn: 8 waves x 4 rows per WG
    mov r8d,33408
%else
    mov ecx,64
    xor r8d,r8d
%endif
    jmp kfd_enqueue
%ifdef B8_HALVES
.b8_skip:
    ret
%endif

; Helper: call Fused MoE Gate+Up+SwiGLU by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_gu_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp fatal
.q4k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q4K_B128
%else
    add rdi,KSLOT_MOE_GU_Q4K
%endif
    jmp .go
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q5K_B128
%else
    add rdi,KSLOT_MOE_GU_Q5K
%endif
    jmp .go
.iq4xs:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_IQ4XS_B128
%else
    add rdi,KSLOT_MOE_GU_IQ4XS
%endif
.go:
%if B_VERIFY == 4
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_skip
    add rdi,KSLOT_MOE_B8_D
    add edx,edx
%endif
    mov ecx,512                 ; gfx90a b128 gu: 32 rows of one expert per WG
    mov r8d,16896
%else
    mov ecx,64
    xor r8d,r8d
%endif
    jmp kfd_enqueue
%ifdef B8_HALVES
.b8_skip:
    ret
%endif

; Helper: call MoE expert GEMV by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_Q5K
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_Q6K
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_IQ4XS
.go:
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: run_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Reads ACT_RES_HC -> writes ACT_CUR (2048) & ACT_HC_LO_INJ (260 or 256)
run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ; 1. Grouped RMSNorm + Fused Q8_1: ACT_XN & ACT_XN_Q8 = rms_norm(ACT_RES_HC, norm_w)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; 2. Down + inject matmul (Q8_0): ACT_HC_LO_INJ = down_w @ ACT_XN_Q8
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q8

    ; 3. Scale 0.25 + SiLU + Fused Q8_1 -> ACT_LO_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    ; 4. Up matmul (Q8_0): ACT_HC_GATE = up_w @ ACT_LO_Q8
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q8

    ; 5. Pre-mix + Fused Q8_1: writes BOTH ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1)!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: run_hc_mix_q5k(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Same as run_hc_mix, using Q5_K dense weights for blk.40 (MTP)!
run_hc_mix_q5k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov rbx,[g_state]

    ; Reset per-token kernarg bump pointer
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
%ifdef N_SEQ
    ; N_SEQ: GPU embedding of ACT_TOK_HIST[pos] -> ACT_RES_HC (4 copies) and
    ; GPU PLE lookup -> ACT_PLE_EMB, per sequence (as the B = 4 path)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+r13*4+ACT_TOK_HIST]
    mov [r9+0x08],rdx
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOK_HIST]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_table_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_PARAMS]
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
    mov dword [r9+0x24],1
%ifdef NS_PF
    NSP_ENQB KSLOT_PLE_LOOKUP, (16*64), (16*64), 64, 0, 0, 0x24
%else
    ENQ KSLOT_PLE_LOOKUP, (16*64), 64, 0, 0
%endif
%define NS_PLE_IN lea rdx,[rbx+ACT_PLE_EMB-KSLOT_HOST_PLE]
%else
%define NS_PLE_IN mov rdx,[g_arena]
    ; 1. Host-side token embedding (Q5_K) & Layer-1 PLE n-gram lookup (IQ4_NL)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2
%endif

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d               ; il = 0..39
    lea r15,[g_layers]

.layer_loop:
    ; --- Layer 1 PLE / Engram ---
    cmp r14d,1
    jne .skip_ple

    ; ple_key = g_ple_key @ host_ple (BF16: 8192 x 2048)
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    NS_PLE_IN
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    NS_PLE_IN
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

    ; Grouped RMSNorm on key -> ACT_XN, and on res_hc -> ACT_HC_GATE (parallel!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; Signed-sqrt sigmoid gate -> ACT_PLE_GATED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1

    ; Grouped RMSNorm on ple_gated -> ACT_PLE_NORMED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; Dilated conv1d + silu + residual add into ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
%ifdef NS_PF
    NSP_PLE_CONV
%else
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%endif

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call HCMIX1
%ifdef DRAFT_DF2
    mov edi,r14d                ; DFlash2 tap: ACT_CUR -> tap row pos & 7
    lea rsi,[rbx+ACT_CUR]
    mov edx,1
    mov ecx,r13d
    and ecx,7
    call df_enq_tap
%endif

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q40D

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with QKVZ
    call Q8D

%ifdef NS_PF
    NSP_GDN .ns_gdn_done
%endif
    ; Conv1d (k=4) + SiLU
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000        ; 3 * 8192 * 4
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    ; DeltaNet 128x128 step + RMSNorm * sigmoid(z) + Fused Q8_1 -> ACT_MIX_Q8
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768] ; z starts at +8192*4
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm] ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm] ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%ifdef N_SEQ
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1  ; k_delta128 -DVCOL (B6 slot)
%else
    ENQ KS_DELTA128, (32*128), 128, 2048, 1
%endif
%ifdef NS_PF
.ns_gdn_done:
%endif

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call Q40D
    jmp .after_mixer

.do_full_attn:
    ; === Full Attention ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q40D

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q
    call Q40D

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+DX_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call Q40D

    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT         ; 2 MiB per attention layer (bf16 K / V)
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef NS_PF
    NSP_ENQB KSLOT_QK_NORM_ROPE, (18*256), (32*256), 256, 1024, 1, -1
%else
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1
%endif

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx90a: split-K workspace
    mov [r9+0x30],rdx
%ifdef NS_GQA
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    ja .gqa_pf                  ; PF step: T positions per sequence (NSP_ENQB + quant)
%endif
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x48],rdx
    call ns_gqa                 ; one dispatch for all sequences (k_gqa_ns), Q8_1 out fused
%ifdef NS_PF
    jmp .gqa_done
.gqa_pf:
%endif
%endif
%if %isndef(NS_GQA) || %isdef(NS_PF)
%ifdef NS_PF
    NSP_ENQB KSLOT_GQA_GATE_FAST, (2*32*512), (2*32*512), 512, 40960, 1, -1
%else
    ENQ KSLOT_GQA_GATE_FAST, (2*32*512), 512, 40960, 1     ; gfx90a split-K: 2 kv heads x 32 chunks
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1
%endif
%if %isdef(NS_GQA) && %isdef(NS_PF)
.gqa_done:
%endif

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call Q40D

.after_mixer:
    ; --- Post-Attention HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024] ; inject[0..3] at +256*4
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; --- Pre-FFN HC Mix ---
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call HCMIX1

    ; --- MoE Router (BF16: 256 x 2048) + Shared Expert Gate/Up/Inp ---
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Top-8 Router Softmax + Shared Expert SwiGLU->Q8_1 (IN PARALLEL!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
%ifdef NS_PF
    NSP_PTR 0x00, NSG_TK2       ; PF step: router rows (s, t) -> NSG_TK2 / NSG_TW2
    NSP_PTR 0x08, NSG_TW2
%endif
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1
%ifdef NS_GMOE
    NSG_PRE
%elifdef NS_MOE4_ON
    NS_MOE4_PRE
%endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
%ifdef NS_GMOE
    NSG_GU
%elifdef NS_MOE4_ON
    NS_MOE4_GU
%else
    ; 1. Batched Gate experts: ACT_EXP_GATE[8, 512] = W_gate[topk] @ ACT_CUR_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0       ; batched gate/up mode
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_by_type

    ; 2. Batched Up experts: ACT_EXP_UP[8, 512] = W_up[topk] @ ACT_CUR_Q8 (parallel with gate!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    xor r9d,r9d
    call run_moe_by_type
%endif

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call Q40D

%ifdef NS_GMOE
    NSG_DN
%elifdef NS_MOE4_ON
    NS_MOE4_DN
%else
    ; 3. Batched MoE SwiGLU + Fused Q8_1 -> ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ; 4. Fused 8-Expert DP4A Down-Reduce on ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 64)
    mov r9d,1
    call run_moe_by_type
%endif

    ; --- Fused Add Shared Expert + Post-FFN HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
%ifdef NS_PF
    NSP_PTR 0x08, NSG_MO2       ; PF step: grouped MoE out of the rows (s, t)
%endif
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1
%ifdef PF_DUMP
    lea rsi,[rbx+ACT_RES_HC]    ; post-layer res_hc of this position
    mov edx,r13d
    mov ecx,1
    call pf_dump_copy
%endif

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    ja .ns_no_head              ; PF step: no output HC mix, no LM head
%endif

    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats) for MTP draft!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    ; 4. Final Output HC Mix (replaces output_norm)
    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call HCMIX1

%ifdef N_SEQ
    test r12d,r12d              ; N_SEQ: edi = 0: prefill step, no LM head
    jz .ns_no_head
%endif
%ifdef SAMPLING
    cmp r13d,[g_smp_pos]        ; last prefill position: sample the first token
    jne .no_smp_t
    ALLOC_KA r9                 ; B = 4 SMP head, x stride 0 (4 equal rows)
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov qword [r9+0x28],0
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x30],rdx
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1
    xor edi,edi
    mov esi,r13d
    call smp_enq
    jmp .smp_t_done
.no_smp_t:
%endif
    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+DX_CUR]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call HEADD
%ifndef NS_HEAD                 ; NS_HEAD: the head did the argmax

    ; 6. 2-Stage Vocab Argmax -> KSLOT_HOST_ARGMAX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
%endif

%ifdef N_SEQ
.ns_no_head:
%endif
%ifdef SAMPLING
.smp_t_done:
%endif
    ; Single GPU sync per token!
    call kfd_sync
    test rax,rax
    js .disp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.disp_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_mtp_step(edi = tok_id (unused), esi = pos, rdx = h_in_va, ecx = flags)
;   flags bit 0 = do_lm_head: draft argmax -> device ACT_TOK_HIST[pos + 2]
;   flags bit 1 = decode: no host sync (packets staged, the host loop enqueues them)
;   flags bit 2 = decode KV fill: stop after the KV store; bit 3 = decode draft 1:
;   h_in = ACT_H_TRUNK[k_last] (patch entry)
; Embeds ACT_TOK_HIST[pos + 1] on the GPU, writes h_next -> ACT_H_MTP.
; Uses the kernarg ring from g_ka_ptr (no reset: callers reset after a sync).
; Runs 1-layer blk.40 (MTP / NextN) with its own KV cache (state_idx=10).
; ============================================================================
qwen4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov r14,rdx                 ; h_in_va
    push rcx                    ; [rsp] = flags
    mov rbx,[g_state]

    ; 1. GPU token embedding of ACT_TOK_HIST[pos + 1] -> ACT_TOK_EMB
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 4)]
    mov [r9+0x08],rdx
    PREG r9+0x08, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    test byte [rsp],8           ; decode draft 1: h_in = ACT_H_TRUNK[k_last]
    jz .mtp_h_fixed
    PREG r9+0x08, 32768, 2
.mtp_h_fixed:
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 in ONE dispatch
    ;    (k_gemv_q5k batch mode: row >= M -> stream c) -> ACT_RES_HC!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[g_mtp_eh_proj]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],4096
    mov dword [r9+0x20],5120    ; x stride (Q8_1 of 4096)
    ENQ KSLOT_GEMV_Q5K, (4*Q4_N_EMBD*64), 64, 0, 1

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; Q, K, V in parallel (Q5_K)
    test byte [rsp],4           ; decode KV fill: no Q (K waits for the hc mix)
    jnz .mtp_no_q
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q5KD
.mtp_no_q:

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    movzx r9d,byte [rsp]
    shr r9d,2
    and r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +20 MiB)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    PREG r9+0x48, 1, 0
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1
    test byte [rsp],4           ; decode KV fill: the KV store is all it needs
    jnz .mtp_tail

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    PREG r9+0x28, 1, 0
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx90a: split-K workspace
    mov [r9+0x30],rdx
    ENQ KSLOT_GQA_GATE_FAST, (2*32*512), 512, 40960, 1     ; gfx90a split-K: 2 kv heads x 32 chunks

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call Q5KD

    ; Post-Attention HC Combine
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Pre-FFN HC Mix (Q5_K)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; MoE Router (BF16) + Shared Expert (Q5_K)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; Batched 8-Expert MoE Gate/Up + Shared Expert Down
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_by_type

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    xor r9d,r9d
    call run_moe_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call Q5KD

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 64)
    mov r9d,1
    call run_moe_by_type

    ; Fused Add Shared Expert + Post-FFN HC Combine -> ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Save h_next -> ACT_H_MTP
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

.mtp_tail:
    pop rcx                     ; flags
    mov r12d,ecx
    test ecx,1                  ; do_lm_head
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k

    ; Chunked R=128 64K Q4_0 Draft LM Head (512 WGs) + Stage-2 Argmax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 8)]     ; draft token -> device history [pos + 2]
    mov [r9+0x00],rdx
    PREG r9+0x00, 4, 1
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1

.mtp_sync:
    test r12d,2                 ; decode step: staged, the host loop enqueues it
    jnz .mtp_ret
    call kfd_sync
    test rax,rax
    js .mtp_err
.mtp_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.mtp_err:
    mov rdi,0xE021
    jmp fatal

; ============================================================================
; run_hc_mix_b4(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M)
; Runs Hyper-Connections HC-4 mix for ALL 4 tokens simultaneously, reading
; down_w and up_w ONCE via k_gemv_q8_b4!
; ============================================================================
run_hc_mix_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M (260 or 256)
    mov rbx,[g_state]

    ; 1. ONE batched k_hc_norm (16 groups = 4 tokens x 4 streams, fused Q8_1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (B_VERIFY*4*256), 256, 1024, 1
    jmp hc_b4_body

; Entry when ACT_XN & ACT_XN_Q8 were ALREADY computed by fused k_hc_comb_norm!
run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

hc_b4_body:
    ; 2. ONE batched down_w (Q8_0) @ ACT_XN_Q8[0..B-1] -> ACT_HC_LO_INJ[0..B-1] (stride 2048B)
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

%if B_VERIFY == 4
    ; 3+4+5. gfx90a: ONE fused k_hc_up_mix_b4 (silu(0.25*lo) -> Q8_1, up_w @ lo_q8
    ; -> sigmoid gate -> pre-mix -> ACT_CUR & ACT_CUR_Q8): one dispatch, not three
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_UP_MIX_B4, (64*1024), 1024, 1792, 1
%else
    ; 3. ONE batched k_scale_silu (B_VERIFY workgroups -> ACT_LO_Q8[0..B-1]!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (B_VERIFY*256), 256, 0, 1

    ; 4. ONE batched up_w (Q8_0) @ ACT_LO_Q8[0..B-1] -> ACT_HC_GATE[0..B-1]
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ; 5. ONE batched k_hc_pre_mix -> ACT_CUR & ACT_CUR_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (B_VERIFY*Q4_N_EMBD), 256, 0, 1
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%if B_VERIFY == 4
; ============================================================================
; run_hc_fused_b4(rdi = block_out (0: no combine, k_hc_norm mode), rsi = down_w,
;                 rdx = up_w, ecx = down_M (260 / 256), r8 = norm_w,
;                 r9 = shexp_out (0: none; else gate = ACT_SHEXP_GATE))
; perf_hc2: k_hc_dn_b4 (HC combine of ACT_RES_HC + grouped RMSNorm + Q8_1 +
; split-K down/inject GEMV -> ACT_HC_PART, ACT_XN, ACT_HC_RES_NEW) then
; k_hc_up_c8_b4 (up + mix -> ACT_CUR / ACT_CUR_Q8, ACT_HC_RES_NEW ->
; ACT_RES_HC, inject -> ACT_HC_LO_INJ + 1024). Same results as k_hc_comb_norm |
; k_hc_norm + k_gemv_q8_b4_k8192 + k_hc_up_mix_b4 (bit-identical), 2 dispatches.
; ============================================================================
run_hc_fused_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; block_out (0 = norm only)
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ALLOC_KA r11
    lea rax,[rbx+ACT_RES_HC]
    mov [r11+0x00],rax
    mov [r11+0x08],r12
    lea rax,[rbx+ACT_HC_LO_INJ+1024]
    mov [r11+0x10],rax
    mov [r11+0x18],r9
    xor eax,eax
    test r9,r9
    jz .no_sg
    lea rax,[rbx+ACT_SHEXP_GATE]
.no_sg:
    mov [r11+0x20],rax
    mov [r11+0x28],r8
    lea rax,[rbx+ACT_XN]
    mov [r11+0x30],rax
    lea rax,[rbx+ACT_HC_RES_NEW]
    mov [r11+0x38],rax
    mov [r11+0x40],r13
    lea rax,[rbx+ACT_HC_PART]
    mov [r11+0x48],rax
    mov [r11+0x50],r15d
    mov dword [r11+0x54],Q4_RMS_EPS_F32
    xor r10d,r10d               ; run-ahead host: 0 = hc #1, 2 = hc #2 (shexp), 7 = none (norm only)
    test r9,r9
    setnz r10b
    add r10d,r10d
    mov eax,7
    test r12,r12
    cmovz r10d,eax
    mov [g_pf_h],r10d
    PF_SET r11, 0x58, [g_pf_h]
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .dn_done                ; half 1: the B = 8 dispatch of half 0 did it
    mov rdx,ACT_H1_OFF
    mov [r11+0x60],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_DN_B8
    mov rsi,r11
    lea edx,[r15d+15]
    shr edx,4
    shl edx,13                  ; 2 halves * 16 * ceil(M / 16) WGs * 256
    add edx,eax
    mov ecx,256
    mov r8d,2560
    mov r9d,1
    call kfd_enqueue
    jmp .dn_done
.dn_b4:
%endif
    mov rdi,[g_code_vram]
    add rdi,KS_HC_DN
    mov rsi,r11
    lea edx,[r15d+15]
    shr edx,4
    shl edx,12                  ; 16 * ceil(M / 16) WGs * 256 work-items
    add edx,eax
    mov ecx,256
    mov r8d,LDS_HC_DN
    mov r9d,1
    call kfd_enqueue
.dn_done:

    ALLOC_KA r9
    lea rax,[rbx+ACT_CUR]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rax
    mov [r9+0x10],r14
    lea rax,[rbx+ACT_HC_PART]
    mov [r9+0x18],rax
    lea rax,[rbx+ACT_XN]
    mov [r9+0x20],rax
    xor eax,eax
    test r12,r12
    jz .no_copy
    lea rax,[rbx+ACT_HC_RES_NEW]
.no_copy:
    mov [r9+0x28],rax
    lea rax,[rbx+ACT_RES_HC]
    mov [r9+0x30],rax
    xor eax,eax
    cmp r15d,256
    jbe .no_inj
    lea rax,[rbx+ACT_HC_LO_INJ]
.no_inj:
    mov [r9+0x38],rax
    mov rax,[g_hc8_ctr]          ; real base (B = 8 half 1 moves rbx)
    mov [r9+0x40],rax
    or dword [g_pf_h],1
    PF_SET r9, 0x48, [g_pf_h]
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .up_done                ; half 1: the B = 8 dispatch of half 0 did it
    ENQ_PF KSLOT_HC_UP_B8, (512*256), 256, 1668, 1
    jmp .up_done
%endif
    ENQ_PF KS_HC_UP, (256*256), 256, LDS_HC_UP, 1
%ifdef B8_HALVES
.up_done:
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
;   - Embeds + PLE-looks-up ACT_TOK_HIST[base_pos .. +B-1] on the GPU (toks unused)
;     and copies those token ids to [g_arena + KSLOT_HOST_DRAFTS] for the host
;   - Uses the kernarg ring from g_ka_ptr; decode only: staged, no sync (host loop)
; ============================================================================
qwen4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; &toks[4]
    mov r13d,esi                ; base_pos
    mov rbx,[g_state]

    ; 2. Checkpoint slots: write group g_wgrp (B_VERIFY slots, 64 MiB apart);
    ;    the reads (*_cur) use slot k_last of the other group (k_step_accept patch)
    mov rax,[g_wgrp]
    xor r8d,r8d
.init_slots:
    mov [g_b4_bases+r8*8],rax
    add rax,0x04000000
    inc r8d
    cmp r8d,(MTP_K + 1)
    jb .init_slots
%ifdef B8_HALVES
    mov [g_b8_real],rbx
    lea rax,[rbx+ACT_H1_OFF]
    mov [g_b8_other],rax
    mov rax,[g_b4_bases + 3*8]
    mov [g_b8_other+8],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_b8_other+16],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_b8_other+24],rdx
    mov byte [g_half],0
    mov dword [g_b8_pf],-1
.b8_emb:
%endif

    ; 1. GPU embeddings of ACT_TOK_HIST[base_pos + t] -> ACT_RES_HC (4 streams,
    ;    replaces k_init_hc) + token copy for the host; PLE lookups -> ACT_PLE_EMB
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    lea rdx,[rdx+r13*4+ACT_TOK_HIST]
%else
    lea rdx,[rbx+r13*4+ACT_TOK_HIST]
%endif
    mov [r9+0x08],rdx
    PREG r9+0x08, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x18],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_DRAFTS
%ifdef B8_HALVES
    movzx eax,byte [g_half]
    lea rdx,[rdx+rax*8]
    lea rdx,[rdx+rax*8]         ; + 16 B for half 1
%endif
    mov [r9+0x20],rdx
    ENQ KSLOT_TOK_EMBED, (B_VERIFY*Q4_N_EMBD), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,ACT_TOK_HIST
%else
    lea rdx,[rbx+ACT_TOK_HIST]
%endif
    mov [r9+0x08],rdx
    mov rdx,[g_ple_table_dev]
    mov [r9+0x10],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,ACT_PLE_PARAMS
%else
    lea rdx,[rbx+ACT_PLE_PARAMS]
%endif
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
    PREG r9+0x20, 1, 0
    mov dword [r9+0x24],B_VERIFY
    ENQ KSLOT_PLE_LOOKUP, (B_VERIFY*16*64), 64, 0, 0
%ifdef B8_HALVES
    B8_TOGGLE
    cmp byte [g_half],0
    jne .b8_emb
%endif

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    mov [g_pf_layer],r14d       ; run-ahead prefetch lists of this layer
.b8_half_lp:
    ; --- Layer 1 PLE / Engram (B_VERIFY tokens) ---
    cmp r14d,1
    jne .b4_skip_ple

    ; ONE batched GEMV per matrix on the k_ple_lookup output ACT_PLE_EMB
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call PLEBF                  ; B = 8: both halves in half 0

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call PLEBF

%ifdef B8_HALVES
    ; B = 8: the norms and the gate of all 8 tokens in 4 dispatches of half 0
    cmp byte [g_half],0
    jne .b8_ple_conv
%macro B8_PLE_NORM 4             ; out, x, w, barrier
    ALLOC_KA r9
    lea rdx,[rbx+%1]
    mov [r9+0x00],rdx
    lea rdx,[rbx+%2]
    mov [r9+0x08],rdx
    mov rdx,[%3]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM_B8, (32*256), 256, 1024, %4
%endmacro
    B8_PLE_NORM ACT_XN, ACT_PLE_KEY, g_ple_nk, 1
    B8_PLE_NORM ACT_HC_GATE, ACT_RES_HC, g_ple_nq, 0
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE_B8, (32*256), 256, 1024, 1
    B8_PLE_NORM ACT_PLE_NORMED, ACT_PLE_GATED, g_ple_nc, 1
    jmp .b8_ple_conv
%endif
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
%else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
%else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
%else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%ifdef B8_HALVES
.b8_ple_conv:                   ; conv + add of all 8 tokens in one dispatch of half 0
    cmp byte [g_half],0
    jne .b4_skip_ple
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    PREG_RD r9+0x18
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x28 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV8, Q4_HC_DIM, 256, 0, 1
    jmp .b4_skip_ple
%endif
    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
        PREG_RD r9+0x08
%else
        mov rdx,[g_b4_bases + (_t-1)*8]
        add rdx,ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    ENQ KSLOT_COPY_F32, ((9 * 8192) / 4), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%assign _t (_t + 1)
%endrep

.b4_skip_ple:
%if B_VERIFY == 4
    ; --- Pre-Attention HC mix: layers >= 2 ran it at the end of the previous
    ; layer (fused with its post-FFN combine); layers 0 / 1: norm only ---
    cmp r14d,2
    jae .b4_pre_attn_done
    xor edi,edi
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    mov r8,[r15+Q4Layer.hc_attn_norm]
    xor r9d,r9d
    call run_hc_fused_b4
%else
    ; --- Pre-Attention Batched HC Mix (layers >= 2 skip k_hc_norm via fused k_hc_comb_norm!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call run_hc_mix_b4_after_norm
%endif
.b4_pre_attn_done:
    B8_SEG .b8_half_lp
%ifdef DRAFT_DF2
    mov edi,r14d                ; DFlash2 taps: ACT_CUR of both halves -> tap rows 0..7
    lea rsi,[rbx+ACT_CUR]
%ifdef B8_HALVES
    mov edx,8
%else
    mov edx,4                   ; MTP_K=3 DF2=1: B=4 verify of [anchor, d0..d2]
%endif
    xor ecx,ecx
    call df_enq_tap
%endif

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet ===
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,DXS_CUR
    call Q4LX

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,DXS_CUR
    call Q8BA
.b8_g1:

%if B_VERIFY != 4
    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
    ; (gfx90a B=4: fused into k_gdn_conv_delta_b4 below)
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    PREG r9+0x10, 0x04000000, 2
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    PREG_RD r9+0x20
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx  ; S_out[_t]
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ; gfx90a: fused conv4 + SiLU (+ conv checkpoints) + delta rule. The kernel
    ; reads the conv input at [+0x10] - 32768 (= ACT_QKVZ).
    mov ecx,[r15+Q4Layer.state_idx]
    imul rcx,rcx,0x18000
    mov rdx,[g_conv_cur]
    add rdx,rcx
    mov [r9+0x60],rdx           ; conv_state_in
    PREG_RD r9+0x60
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x68],rdx           ; conv_w
    lea rdx,[rcx+ST_GDN_CONV]
    sub rdx,rax
    mov [r9+0x70],rdx           ; S_out[t] + this = g_b4_bases[t] + ST_GDN_CONV + idx*0x18000
%ifdef B8_HALVES
    PF_SET r9, 0x78, 4
    push r9
    ENQ_PF KSLOT_GDN_CONV_DELTA_B8, (256*256), 256, 7424, 1   ; both halves: tokens 4..7 in a second pass
    pop r9
%else
    PF_SET r9, 0x78, 4
    push r9
    ENQ_PF KSLOT_GDN_CONV_DELTA_B4, (256*256), 256, 7424, 1
    pop r9
    ENQ KS_GDN_NG, (128*64), 64, 0, 1
%endif
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
%ifndef B8_HALVES                ; B = 8: k_gdn_conv_delta_b4_b8 did both halves
    B8_SEG .b8_g1
%endif
%ifdef B8_HALVES
    ALLOC_KA r9                 ; norm + gate + Q8_1 of both halves (half 1 at +ACT_H1_OFF)
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov rdx,ACT_H1_OFF
    mov [r9+0x60],rdx
    ENQ KSLOT_GDN_NORM_GATE_B8, (256*64), 64, 0, 1
%endif
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,DXS_MIX
    call Q4LX
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (Q4_0) ===
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,DXS_CUR
    call Q4LX
.b8_a1:
%if B_VERIFY == 4
    ; gfx90a: K and V (same shape, same x) in ONE dispatch (k_gemv_q4_0_b4_dual)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x38],rdx
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_kv_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ KSLOT_GEMV_Q4_0_B4_DUAL_B8, (4*(512/4)*64), 64, 0, 0
.b8_kv_skip:
%else
    ENQ KSLOT_GEMV_Q4_0_B4_DUAL, (2*(512/4)*64), 64, 0, 0
%endif
%else
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4
%endif

    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
%ifdef B8_HALVES
    add rax,[g_b8_real]         ; one KV cache for both halves
    sub rax,rbx
%endif
    lea r10,[rbx+ST_KV_K]
    add r10,rax
    lea r11,[rbx+ST_KV_V]
    add r11,rax
    push r10
    push r11
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; base pos
    PREG r9+0x48, 1, 0
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_qk_skip
    ENQ KSLOT_QK_NORM_ROPE_B8, (2*B_VERIFY*32*256), 256, 1024, 1
.b8_qk_skip:
%else
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1
%endif

    ; ONE batched causal GQA decode + fused inline Q8_1 -> ACT_MIX_Q8 across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    PREG r9+0x28, 1, 0
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx90a: split-K workspace
    mov [r9+0x30],rdx
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_gq_skip
    ENQ KSLOT_GQA_GATE_FAST_B8, (2*B_VERIFY*2*32*512), 512, 40960, 1
.b8_gq_skip:
%else
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*2*32*512), 512, 40960, 1
%endif
    add rsp,16

%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_aq_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY*4096)
    ENQ KSLOT_QUANT_Q8_1_B8, (2*B_VERIFY*4096), 64, 0, 1
.b8_aq_skip:
%else
    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1
%endif

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    B8_SEG .b8_a1
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,DXS_MIX
    call Q4LX

.b4_after_mixer:
%if B_VERIFY == 4
    ; --- Post-Attention HC combine + Pre-FFN HC mix ---
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    mov r8,[r15+Q4Layer.hc_ffn_norm]
    xor r9d,r9d
    call run_hc_fused_b4
    B8_SEG .b4_after_mixer
.b8_sx:
%else
    ; --- Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!) ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

    ; --- Pre-FFN Batched HC Mix (skips k_hc_norm!) ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b4_after_norm
%endif

%if B_VERIFY == 4
    ; --- gfx90a: ONE fused Shared Expert Gate/Up GEMV + SwiGLU + Q8_1 (k_shexp_gu_swiglu_b4,
    ; writes ACT_SHEXP_G_Q8; no f32 G/U) IN PARALLEL with Router BF16 ---
    ALLOC_KA r9
    mov qword [r9+0x00],0               ; no f32 gate store
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x28],rdx
    mov qword [r9+0x30],0               ; no f32 up store
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x38],rdx
    PF_SET r9, 0x40, 5
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_sh_skip             ; half 1: the B = 8 dispatch of half 0 did it
    lea rdx,[rbx+ACT_CUR_Q8+ACT_H1_OFF]
    mov [r9+0x48],rdx
    lea rdx,[rbx+ACT_SHEXP_G_Q8+ACT_H1_OFF]
    mov [r9+0x50],rdx
    ENQ_PF KSLOT_SHEXP_GU_B8, (2*(Q4_N_FF_SHEXP/32)*1024), 1024, 11264, 1
.b8_sh_skip:
%else
    ENQ_PF KSLOT_SHEXP_GU_SWIGLU_B4, ((Q4_N_FF_SHEXP/32)*1024), 1024, 11264, 1
%endif
%else
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4
%endif

    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call RTRBF

    ; gfx90a: ONE fused Router Top-8 + expert dedup + shexp gate GEMV (B_VERIFY
    ; waves, k_router_select_dedup_b4) in place of GEMV F32 + router + dedup
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],B_VERIFY
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x40],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x48],rdx
    mov dword [r9+0x50],16
    mov dword [r9+0x54],8192
    PF_SET r9, 0x58, 6
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_rd_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ_PF KSLOT_RTR_DEDUP_B8, (2*B_VERIFY*64), (B_VERIFY*64), 1280, 1
.b8_rd_skip:
%else
    ENQ_PF KSLOT_RTR_DEDUP_B4, (B_VERIFY*64), (B_VERIFY*64), 1280, 1
%endif

%if B_VERIFY != 4
    ; Shexp SwiGLU->Q8_1 IN PARALLEL with the router!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 0
%endif

    ; Shexp Down (reads the SwiGLU Q8_1 output: barrier; dedup is in the router now)
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_sd_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_N_FF_SHEXP
    mov dword [r9+0x20],8192
    mov dword [r9+0x24],640
    ENQ KSLOT_SHEXP_DN_B8, (2*Q4_N_EMBD*64), 64, 0, 1
.b8_sd_skip:
%else
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,1
    mov eax,8192
    mov r10d,DXS_SHG
    call SHDN
%endif

    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
%if B_VERIFY == 4
    ; gfx90a b128 gu also writes the Q8_1 blocks (no separate quant dispatch)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x40],rdx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * 16 * 512)    ; 32 rows per 512-thread WG
    mov r9d,1
    call run_moe_gu_by_type
%else
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1
%endif

    ; ONE Deduplicated MoE Down-Reduce across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],B_VERIFY
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
%if B_VERIFY == 4
    mov edx,((Q4_N_EMBD / 4) * 512)    ; gfx90a b128 dn: 4 rows per 512-thread WG
%else
    mov edx,(Q4_N_EMBD * 64)
%endif
    mov r9d,1
    call run_moe_dn_by_type

    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
    B8_SEG .b8_sx
.b8_post_ffn:
    test r14d,r14d
    jnz .b4_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (B_VERIFY*Q4_HC_DIM), 256, 0, 1
    jmp .b4_layer_next

.b4_post_ffn_fused:
%if B_VERIFY == 4
    ; perf_hc2: post-FFN HC combine fused with the NEXT layer's pre-attention
    ; HC mix (or, after L39, the final output HC mix)
    lea rdi,[rbx+ACT_MOE_OUT]
    lea r9,[rbx+ACT_SHEXP_OUT]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_post_ffn_final
    mov rsi,[r15 + Q4Layer_size + Q4Layer.hc_attn_down_inject]
    mov rdx,[r15 + Q4Layer_size + Q4Layer.hc_attn_up]
    mov ecx,260
    mov r8,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
    call run_hc_fused_b4
    jmp .b4_layer_next
.b4_post_ffn_final:
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    mov r8,[g_out_hc_norm]
    call run_hc_fused_b4
%else
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax           ; next layer's hc_attn_norm or g_out_hc_norm!
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1
%endif

.b4_layer_next:
    B8_SEG .b8_post_ffn
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp
    mov dword [g_pf_layer],-1

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK (only used by blk.40 MTP, unused in DRAFT_DF2!)
%ifdef B8_HALVES
.b8_out:
%ifndef DRAFT_DF2
    ALLOC_KA r9
    movzx edx,byte [g_half]
    shl edx,17                  ; half 1: ACT_H_TRUNK[4..7]
    add rdx,[g_b8_real]
    add rdx,ACT_H_TRUNK
%endif
%else
%ifndef DRAFT_DF2
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
%endif
%endif
%ifndef DRAFT_DF2
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1
%endif

%if B_VERIFY != 4
    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm
%endif  ; B=4: the final output HC mix ran after L39 (run_hc_fused_b4); ACT_RES_HC was final there

    ; 5. Chunked R=128 248K Q4_0 LM Head (1940 WGs) + 1-dispatch Stage-2 Argmax
%if B_VERIFY == 4
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
%ifdef SAMPLING
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x30],rdx           ; SMP head: logits
%endif
%ifdef B8_HALVES
    cmp byte [g_head_split],0
    jne .b8_lm_b4               ; split head layout: per half
    cmp byte [g_half],0
    jne .b8_lm_done             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ KSLOT_LMHEAD_B8_R128, (2*1944*64), 64, 4096, 1
    jmp .b8_lm_done
.b8_lm_b4:
%endif
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1
%ifdef B8_HALVES
.b8_lm_done:
%endif

%ifdef SAMPLING
    cmp byte [g_smp_on],0
    je .no_smp_v
    mov edi,MTP_K
    xor esi,esi
    call smp_enq                ; k_sample: tokens for k_step_accept
    jmp .smp_v_done
.no_smp_v:
%endif
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
%ifdef B8_HALVES
    movzx eax,byte [g_half]
    shl eax,4                   ; half 1: argmax[4..7]
    add rdx,rax
%endif
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
%ifdef SAMPLING
.smp_v_done:
%endif
%ifdef B8_HALVES
    B8_TOGGLE
    cmp byte [g_half],0
    jne .b8_out
%endif
%else
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; 6. B_VERIFY parallel 2-Stage Argmax -> KSLOT_HOST_ARGMAX[0..B-1]
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS + _t*(Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    %if _t == 0
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1
%else
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX + _t*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x10],rdx
    %if _t == 0
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
%else
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%include "model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    lea rdi,[m_banner]
    call kfd_print_str

    ; Parse argv: [--model-dir <dir>] [prompt]
    lea r12,[def_prompt]
    xor ebx,ebx                 ; positional arg count
    mov r13,[rsp]               ; argc
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .arg_opt
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
.arg_err:
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_opt:
    mov rdi,r15
    lea rsi,[s_opt_noeos]
    call mp_str_eq
    or [g_ignore_eos],eax
    test eax,eax
    jnz .arg_next
    lea rbp,[g_synth_isl]
    mov rdi,r15
    lea rsi,[s_opt_synth]
    call mp_str_eq
    test eax,eax
    jnz .arg_num
    lea rbp,[g_max_tokens]
    mov rdi,r15
    lea rsi,[s_opt_maxtok]
    call mp_str_eq
    test eax,eax
    jz .arg_pos
.arg_num:                       ; [rbp] = positive integer argv[++i]
    inc r14
    cmp r14,r13
    jae .arg_bad_num
    mov rsi,[rsp + 8 + r14*8]
    xor eax,eax
.num_lp:
    movzx ecx,byte [rsi]
    inc rsi
    sub ecx,'0'
    cmp ecx,9
    ja .num_end
    imul eax,eax,10
    add eax,ecx
    cmp eax,Q4_MAX_SEQ
    ja .arg_bad_num
    jmp .num_lp
.num_end:
    cmp ecx,-'0'                ; stopped at the NUL
    jne .arg_bad_num
    test eax,eax
    jz .arg_bad_num
    mov [rbp],eax
    jmp .arg_next
.arg_bad_num:
    lea rdi,[m_bad_num]
    jmp .arg_err
.arg_pos:
    test ebx,ebx
    jnz .arg_next
    mov r12,r15
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:
%if B_VERIFY == 4 && !%isdef(N_SEQ) ; PLASM_HEAD_LAYOUT=split: LM head as [all qs] + [all d]
    lea r14,[rsp + 16 + r13*8]  ; envp
.env_lp:
    mov rdi,[r14]
    test rdi,rdi
    jz .env_done
    add r14,8
%ifdef SAMPLING
    mov rdi,[r14-8]
    call smp_env
    mov rdi,[r14-8]
%endif
    lea rsi,[m_env_hsplit]
    call mp_str_eq
    test eax,eax
    jz .env_lp
    mov byte [g_head_split],1
.env_done:
%ifdef SAMPLING
    call smp_check
%endif
%endif

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 1 MiB coherent GTT arena for kernargs & host exchange (HOST_EMB/PLE/ARGMAX)
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_base],rax         ; GTT kernarg ring (fallback)
    cmp qword [kfd_hdp_ptr],0
    je .ka_gtt
    ; Kernargs in VRAM avoid per-workgroup PCIe reads from uncached GTT.
    mov rdi,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_ka_base],rax
.ka_gtt:

    ; Allocate cached executable VRAM for this build's kernel binaries
%ifdef NS_GQA
%if NS_STUB_SIZE > KSLOT_NS_GQA - KSLOT_CODE_SIZE
%error "KSLOT_NS_GQA overlaps the N_SEQ code"
%endif
    mov rdi,KSLOT_NS_GQA + 0x3000            ; + k_gqa_ns
%elifdef N_SEQ
    mov rdi,KSLOT_CODE_SIZE + NS_STUB_SIZE   ; + kernel entry stubs
%else
    mov rdi,KSLOT_CODE_SIZE
%endif
%ifdef NS_HEAD
    mov rdi,KSLOT_CODE_SIZE + NS_HEAD_END    ; + LM head, argmax fin, BF16 GEMV (after k_gqa_ns)
%endif
%ifdef DRAFT_DF2
    add rdi,DF_CODE_SIZE
%endif
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax
    mov rdi,rax
    call kfd_prof_mark          ; PLASM_PROF: code base
%ifdef N_SEQ
    lea rax,[rbx+KSLOT_CODE_SIZE+0x2000]
    mov [g_ns_stub],rax
    mov dword [kfd_grid_y],1
    mov rdi,NS_KA_N * (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    push rbx
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc              ; VRAM kernarg ring (N_SEQ copies)
    pop rbx
    test rax,rax
    jz .e_alloc
    mov [g_ns_ka_vram],rax
    lea rax,[ns_ka_shadow]
    mov [g_ka_base],rax
%endif

%macro LOAD_K 2
%assign SG_N (SG_N + 1)           ; SG_REC inline (a macro call renumbers ..@ labels)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2_SZ)
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%ifdef N_SEQ
    lea rdi,[rbx+%1]
    call ns_stub
%endif
%endmacro

    LOAD_K KSLOT_GEMV_Q8,      bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,     bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,    bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,     bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,      bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,      bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,      bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,    bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,      bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,   bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,   bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,     bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD, bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,   bk_conv4_silu
    LOAD_K KSLOT_DELTA128,     bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE, bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,     bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,   bk_moe_router
    LOAD_K KSLOT_SWIGLU,       bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,   bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,    bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,    bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,    bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,     bk_zero_f32
    LOAD_K KSLOT_INIT_HC,      bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,   bk_quant_q8_1
    LOAD_K KSLOT_MTP_PACK_EH,  bk_mtp_pack_eh
    LOAD_K KSLOT_COPY_F32,     bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,   bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,  bk_delta128_b4
    LOAD_K KSLOT_CONV4_SILU_B4, bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,    bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM, bk_hc_comb_norm
    LOAD_K KSLOT_MOE_GU_Q4K,   bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,   bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS, bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4, bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4, bk_moe_dedup_b4
    LOAD_K KSLOT_MOE_DN_Q5K,   bk_moe_dn_q5k
    LOAD_K KSLOT_MOE_DN_Q6K,   bk_moe_dn_q6k
    LOAD_K KSLOT_HC_UP_MIX_B4, bk_hc_up_mix
    LOAD_K KSLOT_RTR_DEDUP_B4, bk_rtr_dedup
    LOAD_K KSLOT_GEMV_Q4_0_B6, bk_gemv_q4_0_b6
    LOAD_K KSLOT_GEMV_Q8_B6,   bk_gemv_q8_b6
    LOAD_K KSLOT_CONV4_SILU_B6, bk_conv4_b6
    LOAD_K KSLOT_DELTA128_B6,  bk_delta128_b6
    LOAD_K KSLOT_MOE_DEDUP_B6, bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128,  bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST, bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8, bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_r128
    LOAD_K KSLOT_LMHEAD_B1_R128,   bk_lmhead_b1_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS,  bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128,  bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128,  bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128,  bk_moe_dn_q6k_b128
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST,  bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GQA_GATE_FAST,    bk_gqa_gate_fast
    LOAD_K KSLOT_GDN_CONV_DELTA_B4, bk_gdn_conv_delta_b4
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192
    LOAD_K KSLOT_SHEXP_GU_SWIGLU_B4, bk_shexp_gu_swiglu_b4
    LOAD_K KSLOT_GEMV_Q4_0_B4_DUAL, bk_gemv_q4_0_b4_dual
    LOAD_K KSLOT_HC_DN_B4,     bk_hc_dn_b4
    LOAD_K KSLOT_HC_UP_MIX2_B4, bk_hc_up_mix2
    LOAD_K KSLOT_GEMV_Q4_0_B4_LX,  bk_gemv_q4_0_b4_lx
    LOAD_K KSLOT_GEMV_Q5K_SK,      bk_gemv_q5k_sk
    LOAD_K KSLOT_TOK_EMBED,        bk_tok_embed
    LOAD_K KSLOT_PLE_LOOKUP,       bk_ple_lookup
    LOAD_K KSLOT_STEP_ACCEPT,      bk_step_accept
    cmp byte [g_head_split],0
    je .no_hsplit
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_hs
    LOAD_K KSLOT_GEMV_Q4_0_HS,     bk_gemv_q4_0_hs
.no_hsplit:
%ifdef SAMPLING
    LOAD_K KSLOT_SAMPLE,           bk_sample
    cmp byte [g_smp_on],0
    je .no_smp_k
    cmp byte [g_head_split],0
    jne .smp_hs
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_smp
    jmp .no_smp_k
.smp_hs:
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_hs_smp
.no_smp_k:
%endif
%ifdef B8_HALVES
    LOAD_K KSLOT_GEMV_Q4_0_B8_LX,  bk_gemv_q4_0_b8_lx
    LOAD_K KSLOT_HC_DN_B8,         bk_hc_dn_b8
    LOAD_K KSLOT_SHEXP_GU_B8,      bk_shexp_gu_b8
    LOAD_K KSLOT_GDN_NORM_GATE_B8, bk_gdn_norm_gate_b8
    LOAD_K KSLOT_GEMV_Q8_B8_FAST,  bk_gemv_q8_b8_fast
    LOAD_K KSLOT_GEMV_BF16_B8,     bk_gemv_bf16_b8
    LOAD_K KSLOT_HC_UP_B8,         bk_hc_up_b8
    LOAD_K KSLOT_SHEXP_DN_B8,      bk_shexp_dn_b8
    LOAD_K KSLOT_RTR_DEDUP_B8,     bk_rtr_dedup_b8
    LOAD_K KSLOT_MOE_GU_Q4K_B8,    bk_moe_gu_q4k_b8
    LOAD_K KSLOT_MOE_GU_Q5K_B8,    bk_moe_gu_q5k_b8
    LOAD_K KSLOT_MOE_GU_IQ4XS_B8,  bk_moe_gu_iq4xs_b8
    LOAD_K KSLOT_MOE_DN_Q5K_B8,    bk_moe_dn_q5k_b8
    LOAD_K KSLOT_MOE_DN_Q6K_B8,    bk_moe_dn_q6k_b8
    LOAD_K KSLOT_QK_NORM_ROPE_B8,  bk_qk_norm_rope_b8
    LOAD_K KSLOT_GQA_GATE_FAST_B8, bk_gqa_gate_fast_b8
    LOAD_K KSLOT_GEMV_Q4_0_B4_DUAL_B8, bk_gemv_q4_0_b4_dual_b8
    LOAD_K KSLOT_LMHEAD_B8_R128,   bk_lmhead_b8_r128
    LOAD_K KSLOT_QUANT_Q8_1_B8,    bk_quant_q8_1_b8
    LOAD_K KSLOT_HC_NORM_B8,       bk_hc_norm_b8
    LOAD_K KSLOT_PLE_GATE_B8,      bk_ple_gate_b8
    LOAD_K KSLOT_PLE_CONV8,        bk_ple_conv8
    LOAD_K KSLOT_GDN_CONV_DELTA_B8, bk_gdn_conv_delta_b8
%endif
%ifdef N_SEQ
    LOAD_K KSLOT_GEMV_Q4_0_BN_LX,  bk_gemv_q4_0_bn_lx
    LOAD_K KSLOT_NS_G4,        bk_ns_g4
    LOAD_K KSLOT_NS_DEDUP4,    bk_ns_dedup4
    LOAD_K KSLOT_GEMV_Q4_0_MF, bk_gemv_q4_0_mf
    LOAD_K KSLOT_GEMV_Q4_0_MFC, bk_gemv_q4_0_mfc
    LOAD_K KSLOT_GEMV_Q8_0_MF, bk_gemv_q8_0_mf
%ifdef NS_GQA
    LOAD_K KSLOT_NS_GQA,       bk_gqa_ns
%endif
%ifdef NS_HEAD
    LOAD_K KSLOT_NS_HEAD,      bk_ns_head
    LOAD_K KSLOT_NS_AFIN,      bk_ns_afin
    LOAD_K KSLOT_NS_BF16,      bk_ns_bf16
%endif
%ifdef NS_GMOE
    call ns_gm_load
%endif
%endif
%ifdef DRAFT_DF2
    call df_load_kernels
%endif

    ; Allocate VRAM state, activations and checkpoints
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax
%ifdef PF_DUMP
    call pf_init                ; dump BO
    mov rax,[g_state]
%endif

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq
    mov rdi,[g_state]
    add rdi,ACT_GQA_WS
    xor eax,eax
    mov rcx,0x1000 / 8          ; gfx90a: GQA split-K counters (kernel leaves them 0)
    rep stosq
%ifdef B8_HALVES
    mov rdi,[g_state]
    add rdi,ACT_GQA_WS + ACT_H1_OFF
    mov rcx,0x1000 / 8
    rep stosq
%endif

    ; Load both GGUF shards (weights and Engram table)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

    ; GPU decode loop: k_ple_lookup params (u64 mult[4], off[16], voc[16]) -> VRAM
    mov rdi,[g_state]
    add rdi,ACT_PLE_PARAMS
    lea rsi,[ple_mult]
    mov ecx,36
    rep movsq
    call pf_build_tab           ; run-ahead prefetch lists (g_state + ACT_PF_TAB)
%ifdef DRAFT_DF2
    call df_init                ; drafter blob -> VRAM, state, mask embedding
    test rax,rax
    js .e_alloc
%endif
    mov rdi,[g_state]
    add rdi,ACT_HC8_CTR
    mov [g_hc8_ctr],rdi
    xor eax,eax
%ifdef B8_HALVES
    mov ecx,1024/8              ; + the half 1 counters of k_hc_up_c8_b8
%else
    mov ecx,512/8               ; k_hc_up_c8_b4 counters: zero once (generation-counted)
%endif
    rep stosq

    ; Warm up AQL queue (1 empty BARRIER_AND) so first prefill packet never hits cold MES wakeup
    call kfd_sync

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

    mov r10d,[g_synth_isl]
    test r10d,r10d
    jz .chat_prompt
    lea rdi,[m_synth]
    call kfd_print_str
    xor r11d,r11d
    mov r9d,0x2545F491          ; tok_hist[i] = 256 + xorshift32() % 240000 (regular vocab)
.synth_lp:
    mov eax,r9d
    shl eax,13
    xor r9d,eax
    mov eax,r9d
    shr eax,17
    xor r9d,eax
    mov eax,r9d
    shl eax,5
    xor r9d,eax
    mov eax,r9d
    xor edx,edx
    mov ecx,240000
    div ecx
    add edx,256
    mov [tok_hist+r11*4],edx
    inc r11d
    cmp r11d,r10d
    jb .synth_lp
    mov eax,r10d
    jmp .have_prompt
.chat_prompt:
%ifdef MULTI_PROMPT               ; argv prompt = file, one request per line: max_tokens,id,id,...
    mov eax,SYS_openat
    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY
    xor r10d,r10d
    syscall
    test rax,rax
    js .ids_bad
    mov r12,rax                 ; fd
    xor ebx,ebx                 ; bytes read
.mp_rd:
    mov eax,SYS_read
    mov edi,r12d
    lea rsi,[mp_buf+rbx]
    mov edx,0x1000000 - 1
    sub edx,ebx
    jz .ids_bad
    syscall
    test rax,rax
    js .ids_bad
    add rbx,rax
    test rax,rax
    jnz .mp_rd
    mov byte [mp_buf+rbx],0
    mov eax,SYS_close
    mov edi,r12d
    syscall
    lea rax,[mp_buf]
    mov [g_mp_cur],rax
.mp_next:
    mov r12,[g_mp_cur]
    cmp byte [r12],0
    je .mp_exit
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,[g_mp_n]
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
%else
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
%endif

%ifdef PROMPT_IDS               ; prompt = pre-templated token ids, decimal, any non-digit separates
    xor eax,eax                 ; n tokens
    mov rsi,r12
.ids_skip:
    movzx ecx,byte [rsi]
    test ecx,ecx
    jz .ids_eol
    inc rsi
%ifdef MULTI_PROMPT
    cmp ecx,10
    je .ids_eol
%endif
    sub ecx,'0'
    cmp ecx,9
    ja .ids_skip
    cmp eax,Q4_MAX_SEQ
    jae .ids_bad
    mov edx,ecx                 ; id
.ids_dig:
    movzx ecx,byte [rsi]
    sub ecx,'0'
    cmp ecx,9
    ja .ids_end
    inc rsi
    imul edx,edx,10
    add edx,ecx
    jmp .ids_dig
.ids_end:
    mov [tok_hist+rax*4],edx
    inc eax
    jmp .ids_skip
.ids_eol:
%ifdef MULTI_PROMPT
    mov [g_mp_cur],rsi
    sub eax,1                   ; tok_hist[0] = max_tokens
    jbe .ids_bad
    mov ecx,[tok_hist]
    mov [g_max_tokens],ecx
    lea rdi,[tok_hist]
    lea rsi,[tok_hist+4]
    mov ecx,eax
    rep movsd
%endif
    jmp .have_prompt
.ids_bad:
    lea rdi,[m_bad_len]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
%else
    mov rdi,r12
    lea rsi,[tok_hist]
    call tok_encode_chat_prompt
%endif
.have_prompt:
    mov r13,rax                 ; n_prompt
    mov eax,[g_max_tokens]
%ifdef N_SEQ
    add rax,r13                 ; N_SEQ: no MTP positions past the end
%else
    lea rax,[rax + r13 + MTP_K + 1]
%endif
    cmp rax,Q4_MAX_SEQ
    jbe .len_ok
    lea rdi,[m_bad_len]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.len_ok:
%ifdef SAMPLING
    cmp byte [g_smp_on],0
    je .smp_pos_ok
    lea eax,[r13 - 1]
    mov [g_smp_pos],eax         ; sample the token after the last prompt position
%ifdef MULTI_PROMPT
    mov rax,[g_mp_n]
    mov [g_smp_req],rax         ; request k (0-based): seed = PLASM_SEED + k
%endif
.smp_pos_ok:
%endif
    mov rdi,[g_state]           ; prompt -> device token history
    add rdi,ACT_TOK_HIST
    lea rsi,[tok_hist]
    mov rcx,r13
    rep movsd

%ifdef N_SEQ
%include "ns_run.inc"
%endif
    lea rdi,[m_prefill]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_pf]
    mov eax,SYS_clock_gettime
    syscall

%ifdef PF_DUMP
    mov [pf_n],r13d
%endif
    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    xor r14d,r14d               ; pos
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
%ifdef DRAFT_DF2
    ; DFlash2: absorb the taps of each chunk of 8 prompt tokens (and the last chunk)
    lea eax,[r14+1]
    test eax,7
    jz .pf_abs
    cmp rax,r13
    jb .pf_no_mtp
.pf_abs:
    mov edi,r14d
    and edi,~7                  ; pos0
    mov esi,r14d
    and esi,7
    inc esi                     ; n
    xor edx,edx
    call df_enq_absorb
    call kfd_sync
%else
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    mov edi,[tok_hist+rax*4]    ; next token in prompt
    mov esi,r14d                ; pos
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
    xor ecx,ecx                 ; do_lm_head = 0 (KV only!)
    call qwen4_mtp_step
%endif
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp

    mov edi,CLOCK_MONOTONIC     ; TTFT = prefill wall time (first token = its argmax)
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts_start]
    sub rax,[ts_pf]
    imul rax,rax,1000000000
    add rax,[ts_start+8]
    sub rax,[ts_pf+8]
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov [g_ttft_ms],rax
%ifdef PF_DUMP
    call pf_dump_write
%endif
    mov qword [mtp_steps],0
    mov rax,[g_state]
    add rax,ACT_H_MTP
    mov [g_h_mtp_ptr],rax

    ; Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov edi,1
    call kfd_prof_mark          ; PLASM_PROF: decode start

    ; === GPU decode loop, MTP=3 speculative, exact greedy: k_step_accept
    ; accepts, emits into the GTT ring and patches the kernargs of the next
    ; step; the host enqueues step N+1 before step N ends and prints the ring ===
    xor r12d,r12d               ; printed tokens
    cmp dword [g_ignore_eos],0
    jne .t0_ok
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done
.t0_ok:
    mov rbx,[g_state]
    mov [rbx+r14*4+ACT_TOK_HIST],r15d   ; t_0
    mov [rbx+ACT_STEP_STATE],r14        ; P = pos of t_0, K = 0
    mov rax,1 << 32
    mov [rbx+ACT_STEP_STATE+8],rax      ; k_last = 0, count = 1
    xor eax,eax
    mov [rbx+ACT_STEP_STATE+16],rax     ; stop, steps
    mov [rbx+ACT_STEP_STATE+24],eax     ; acc
    mov rcx,[g_arena]
    mov [rcx+KSLOT_STEP_MIRROR],rax     ; acc, stop
    mov qword [rcx+KSLOT_STEP_MIRROR+8],1   ; count = 1, steps = 0
    mov edi,r15d
    call tok_print
    inc r12d
    mov r15d,3                  ; draft 1 flags: lm_head | staged (step 0: h = ACT_H_MTP)
    xor ebp,ebp                 ; step N
.dec_lp:
    ; Print the ring. Step N reuses the kernarg half of step N-2: wait until
    ; the accept packet of step N-2 (first packet of step N-1) ran (acc >= N-1)
    mov r8,[g_arena]
    mov ecx,[r8+KSLOT_STEP_MIRROR+4]        ; stop (read before count)
    cmp r12d,[r8+KSLOT_STEP_MIRROR+8]       ; count
    jae .dec_printed
    mov edi,[r8+r12*4+KSLOT_STEP_RING]
    call tok_print
    inc r12d
    jmp .dec_lp
.dec_printed:
    test ecx,ecx
    jnz .dec_stop
    mov eax,[r8+KSLOT_STEP_MIRROR]          ; acc
    inc eax
    cmp eax,ebp
    jae .dec_build
    pause
    jmp .dec_lp
.dec_build:
    ; Step N: kernarg half N & 1, patch table N & 1; the verify reads checkpoint
    ; group N & 1 (slot k_last: patch) and writes group (N + 1) & 1
    mov eax,ebp
    and eax,1
    imul rcx,rax,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) / 2
    add rcx,[g_ka_base]
    mov [g_ka_ptr],rcx
    mov rbx,rax
    shl rbx,12
    add rbx,[g_state]
    add rbx,ACT_PATCH_TAB       ; rbx = patch table of step N
    mov [g_pt_ptr],rbx
    imul rax,rax,ST_GROUP1
    add rax,[g_state]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    mov ecx,ebp
    not ecx
    and ecx,1
    imul rcx,rcx,ST_GROUP1
    add rcx,[g_state]
    mov [g_wgrp],rcx
    test ebp,ebp
    jz .dec_no_acc
    ALLOC_KA r13                ; k_step_accept of step N-1 (enqueued first)
    mov rax,[g_state]
    lea rdx,[rax+ACT_STEP_STATE]
    mov [r13+0x00],rdx
    lea rdx,[rax+ACT_TOK_HIST]
    mov [r13+0x08],rdx
    mov rax,[g_arena]
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r13+0x10],rdx
    lea rdx,[rax+KSLOT_STEP_MIRROR]
    mov [r13+0x18],rdx
    lea rdx,[rax+KSLOT_STEP_RING]
    mov [r13+0x20],rdx
    mov [r13+0x28],rbx
    mov dword [r13+0x34],MTP_K
    mov eax,[g_tok_im_end]
    cmp dword [g_ignore_eos],0
    je .eos_ok
    or eax,-1                   ; --ignore-eos
.eos_ok:
    mov [r13+0x38],eax
    mov eax,[g_max_tokens]
    mov [r13+0x3C],eax          ; cap
    mov qword [r13+0x40],0
.dec_no_acc:
    mov byte [g_pt_on],1
    mov byte [g_stage],1

%ifdef DRAFT_DF2
    ; DFlash2: absorb the accepted rows of the last verify (positions from the
    ; accept state), then draft the block at P from the anchor hist[P] into hist[P..P+7]
    test ebp,ebp
    jz .df_no_abs
    mov rdx,[g_state]
    add rdx,ACT_STEP_STATE
    call df_enq_absorb
.df_no_abs:
    lea edi,[r14 + rbp]
    mov rsi,[g_state]
    lea rsi,[rsi + rdi*4 + ACT_TOK_HIST]
    call df_enq_draft
%else
    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP): draft d embeds device token
    ; [pos + 1] and writes its argmax to [pos + 2]. Host positions assume all
    ; previous k = 0; k_step_accept adds K (PREG)
%assign _d 1
%rep MTP_K
    lea esi,[r14 + rbp + (_d - 2)]
    %if _d == 1
        mov rdx,[g_h_mtp_ptr]
        mov ecx,r15d
%else
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
        mov ecx,3               ; do_lm_head | staged
    %endif
    call qwen4_mtp_step
%assign _d (_d + 1)
%endrep
%endif

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea esi,[r14 + rbp]
    call qwen4_forward_batch4

%ifndef DRAFT_DF2
    ; blk.40 KV at P + MTP_K - 1 from (d_{MTP_K}, ACT_H_TRUNK[MTP_K - 1]): needed
    ; for k == MTP_K; for k < MTP_K the next drafts overwrite it before they read it
    lea esi,[r14 + rbp + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    mov ecx,6                   ; KV only | staged
    call qwen4_mtp_step
%endif
    mov byte [g_stage],0
    test ebp,ebp
    jz .dec_flush
    mov rax,[g_pt_ptr]
    sub rax,rbx
    shr eax,4
    mov [r13+0x30],eax          ; n_entries
    mov rdi,[g_code_vram]
    add rdi,KSLOT_STEP_ACCEPT
    mov rsi,r13
    mov edx,256
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.dec_flush:
    call q4_flush               ; the packets of step N + doorbell
%ifdef GPU_LOOP_SYNC
    call kfd_sync               ; A/B: no host / GPU overlap
%endif
    mov rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax       ; next draft 1: ACT_H_TRUNK[k_last] (patch)
    mov r15d,11                 ; | bit 3: register that patch
    inc ebp
    jmp .dec_lp

.dec_stop:
    mov eax,[r8+KSLOT_STEP_MIRROR+12]       ; steps
    mov [mtp_steps],rax
.dec_done:
    mov edi,2
    call kfd_prof_mark          ; PLASM_PROF: decode end
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall
    call kfd_sync               ; drain the speculative next step

    lea rdi,[m_gen_end]
    call kfd_print_str

    ; Compute elapsed ms = (ts_end - ts_start) in ms
    mov rax,[ts_end+0]
    sub rax,[ts_start+0]
    imul rax,rax,1000
    mov rcx,[ts_end+8]
    sub rcx,[ts_start+8]
    mov rdx,rcx
    cqo
    mov r8,1000000
    xchg rax,rcx
    cqo
    idiv r8
    add rax,rcx                 ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax                 ; r13 = elapsed_ms

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    ; tok/s * 100 = decoded * 100000 / elapsed_ms
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    mov rbx,rax                 ; tok/s x100
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[mtp_steps]
    test rcx,rcx
    jz .no_div
    xor edx,edx
    div rcx
.no_div:
    mov rdi,rax
    mov rbp,rax                 ; tok/step x100
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_sum_isl]         ; Summary: ISL, OSL, TTFT, decode ms, tok/s, MTP steps, tok/step
    call kfd_print_str
    mov rdi,r14
    call print_u64
    lea rdi,[m_sum_osl]
    call kfd_print_str
    mov rdi,r12
    call print_u64
    lea rdi,[m_sum_ttft]
    call kfd_print_str
    mov rdi,[g_ttft_ms]
    call print_u64
    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rdi,rbx
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rdi,rbp
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

%ifdef MULTI_PROMPT
    inc qword [g_mp_n]
    mov byte [g_pt_on],0
    mov dword [g_cur_slot],0
    mov rax,[g_state]
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (slot 0), as at init
    rep stosq
    jmp .mp_next
.mp_exit:
%endif
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
    mov rdi,0xE100
    jmp fatal
.e_alloc:
    mov rdi,0xE101
    jmp fatal

; Slot guard (SG_REC): the limit of a kernel is the next recorded slot, the
; end of the main code (KSLOT_CODE_SIZE), the N_SEQ entry stubs (256 B per
; kernel) or the end of the code arena.
%ifdef N_SEQ
    SG_REC KSLOT_CODE_SIZE + 0x2000, SG_N * 256
%endif
%assign SG_E KSLOT_CODE_SIZE
%ifdef N_SEQ
%assign SG_E (SG_E + NS_STUB_SIZE)
%endif
%ifdef NS_GQA
%assign SG_E (KSLOT_NS_GQA + 0x3000)  ; as the code arena allocation
%endif
%ifdef NS_HEAD
%assign SG_E (KSLOT_CODE_SIZE + NS_HEAD_END)  ; as the code arena allocation
%endif
%ifdef DRAFT_DF2
%assign SG_E (SG_E + DF_CODE_SIZE)
%endif
    SG_REC KSLOT_CODE_SIZE, 0
    SG_REC SG_E, 0
%assign SG_I 1
%rep SG_N
%assign SG_X 0x7FFFFFFF
%assign SG_J 1
%rep SG_N
%if SG_S%[SG_J] > SG_S%[SG_I] && SG_S%[SG_J] < SG_X
%assign SG_X SG_S%[SG_J]
%endif
%assign SG_J (SG_J + 1)
%endrep
    times -SG_I * (SG_Z%[SG_I] > SG_X - SG_S%[SG_I]) db 0 ; "TIMES value -N": copy N (source order) > its slot
%assign SG_I (SG_I + 1)
%endrep
