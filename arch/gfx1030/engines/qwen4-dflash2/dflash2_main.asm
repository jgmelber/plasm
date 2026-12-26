; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/dflash2_main.asm - End-to-End Pure-NASM Zero-Libc /dev/kfd
; Qwen4-35B-A3B + DFlash2 (B=8 Block Drafting) Engine on RDNA4 (gfx1201)
;
; Usage: ./build_e2e/qwen4_dflash2_kfd [prompt] [max_tokens]
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern kfd_hdp_ptr

extern qwen4_load_models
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

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

; --- DFlash2 Executable Kernel Slots inside g_code_vram (512 KiB) ---
%define DF_KSLOT_QUANT_Q8       0x5A000
%define DF_KSLOT_SWIGLU         0x5C000
%define DF_KSLOT_RMSNORM        0x5E000
%define DF_KSLOT_DYN_CONV       0x60000
%define DF_KSLOT_QK_ROPE        0x62000
%define DF_KSLOT_CAUSAL_GQA     0x64000
%define DF_KSLOT_GEMV_Q8_B8     0x66000
%define DF_KSLOT_GEMV_Q4_B8     0x68000
%define DF_KSLOT_TOPK16_S1      0x6A000
%define DF_KSLOT_TOPK16_S2      0x6C000
%define DF_CODE_VRAM_SIZE       0x80000

; --- Host Exchange Slots read by the CPU, inside the g_argmax page (4 KiB GTT_COHERENT, argmax at +0) ---
%define HOST_DF_TOPK_VAL        0x400       ; float[7 * 16] (448 B)
%define HOST_DF_TOPK_IDX        0x800       ; u32[7 * 16]   (448 B)

%ifdef WITH_CPU_DRAFTER
extern df_cpu_draft_b8
extern df_cpu_bridge_set_model_dir
%endif

; --- DFlash2 State BO Offsets (inside 32 MiB VRAM_PUBLIC BO g_df_state) ---
%define DF_ST_K_RING            0x0000000   ; 5 * 2 MiB = 10 MiB
%define DF_ST_V_RING            0x0A00000   ; 5 * 2 MiB = 10 MiB
%define DF_ST_TAPS_CTX          0x1400000   ; 8 * 10240 * 4 = 320 KiB
%define DF_ST_TAPS_Q8           0x1480000   ; 8 * 320 * 40  = 100 KiB
%define DF_ST_H                 0x14A0000   ; 64 KiB
%define DF_ST_H2                0x14B0000   ; 64 KiB
%define DF_ST_X                 0x14C0000   ; 64 KiB
%define DF_ST_X_Q8              0x14D0000   ; 32 KiB
%define DF_ST_XIN_Q8            0x14E0000   ; 32 KiB
%define DF_ST_DYN               0x14F0000   ; 16 KiB
%define DF_ST_Q                 0x1500000   ; 64 KiB
%define DF_ST_K                 0x1510000   ; 8 KiB
%define DF_ST_V                 0x1520000   ; 8 KiB
%define DF_ST_ATT_Q8            0x1530000   ; 32 KiB
%define DF_ST_ATTN_OUT          0x1540000   ; 64 KiB
%define DF_ST_GATE              0x1550000   ; 192 KiB
%define DF_ST_UP                0x1580000   ; 192 KiB
%define DF_ST_MLP_Q8            0x15B0000   ; 64 KiB
%define DF_ST_DOWN              0x15C0000   ; 64 KiB
%define DF_ST_HP                0x15D0000   ; 8 KiB (8 * 256 * 4)
%define DF_ST_TH                0x15E0000   ; 64 KiB
%define DF_ST_THN               0x15F0000   ; 64 KiB
%define DF_ST_THN_Q8            0x1600000   ; 32 KiB
%define DF_ST_TOPK_PVAL         0x1610000   ; 7 * 64 * 16 * 4 = 28 KiB
%define DF_ST_TOPK_PIDX         0x1620000   ; 28 KiB
%define DF_ST_LOGITS            0x1640000   ; 8 * 248320 * 4 = 7.95 MiB
%define DF_ST_TOTAL_SIZE        0x2000000   ; 32 MiB

%define DF_MASK_TOK_ID          248077
%define DF_RMS_EPS              0x358637BD  ; 1e-6f
%define DF_LOG2_THETA           0x41BA0727  ; log2(1e7)
%define DF_CB_STRIDE_BYTES      127139840   ; 248320 * 256 * 2 (BF16)

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
rel_df_w:       db 'qwen4-dflash2/dflash2_q8_0.bin',0
rel_df_cb:      db 'qwen4-dflash2/dflash2_codebooks.bin',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

m_banner:       db '=== QWEN4-35B-A3B + DFLASH2 (B=8 SINGLE-READ VERIFY) PURE-NASM RDNA2 (gfx1030) ENGINE ===',10,0
m_df_loaded:    db '[DFlash2] Loaded Q8_0 weights (VRAM) + BF16 codebooks (host mmap).',10,0
m_draft_gpu:    db '[DFlash2] Drafter backend: GPU (gfx1030)',10,0
m_draft_cpu:    db '[DFlash2] Drafter backend: CPU (df_cpu_draft_b8 ABI)',10,0
m_cpu_nolink:   db '[DFlash2] ERROR: --draft cpu selected, but CPU drafter object is not linked.',10
                db '          Rebuild with: make -f Makefile_e2e CPU_DRAFTER_OBJ=<path.o> (see DRAFTER_ABI.md)',10,0
m_bad_draft:    db '[DFlash2] ERROR: --draft expects "gpu" or "cpu".',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens + absorbing DFlash2 taps...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_steps:  db '  DFlash2 steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_stats_vpass:  db '  Verify B=8 passes: ',0
m_stats_brk:    db '  Breakdown (us/step): draft=',0
m_stats_abs:    db ' absorb=',0
m_stats_ver:    db ' verify=',0
%ifdef PROFILE_VERIFY
m_prof_hdr:     db '  [PROFILE us/step] emb=',0
m_prof_1:       db ' ple=',0
m_prof_2:       db ' hc_dn=',0
m_prof_3:       db ' hc_up=',0
m_prof_4:       db ' gdn_qkv=',0
m_prof_5:       db ' gdn_s=',0
m_prof_6:       db ' gdn_out=',0
m_prof_7:       db ' attn=',0
m_prof_8:       db ' hc_rtr=',0
m_prof_9:       db ' moe_gu=',0
m_prof_10:      db ' moe_dn=',0
m_prof_11:      db ' lmhead=',0
%endif
m_fail:         db 'QWEN4-DFLASH2 FAIL code=0x',0
m_nl:           db 10,0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

; Qwen4 trunk kernels
INCBIN_K bk_gemv_q8,         "build_e2e/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,        "build_e2e/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,       "build_e2e/k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,        "build_e2e/k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,         "build_e2e/k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,         "build_e2e/k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,         "build_e2e/k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,       "build_e2e/k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,         "build_e2e/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,      "build_e2e/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,      "build_e2e/k_hc_combine.bin"
INCBIN_K bk_ple_gate,        "build_e2e/k_ple_gate.bin"
INCBIN_K bk_ple_conv,        "build_e2e/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,      "build_e2e/k_conv4_silu.bin"
INCBIN_K bk_delta128,        "build_e2e/k_delta128.bin"
INCBIN_K bk_qk_norm_rope,    "build_e2e/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,        "build_e2e/k_gqa_gate.bin"
INCBIN_K bk_moe_router,      "build_e2e/k_moe_router.bin"
INCBIN_K bk_swiglu,          "build_e2e/k_swiglu.bin"
INCBIN_K bk_scale_silu,      "build_e2e/k_scale_silu.bin"
INCBIN_K bk_add_shexp,       "build_e2e/k_add_shexp.bin"
INCBIN_K bk_argmax_s1,       "build_e2e/k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,       "build_e2e/k_argmax_s2.bin"
INCBIN_K bk_zero_f32,        "build_e2e/k_zero_f32.bin"
INCBIN_K bk_init_hc,         "build_e2e/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,      "build_e2e/k_quant_q8_1.bin"
INCBIN_K bk_copy_f32,        "build_e2e/k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,      "build_e2e/k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4,     "build_e2e/k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,        "build_e2e/k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,       "build_e2e/k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,    "build_e2e/k_hc_comb_norm.bin"
INCBIN_K bk_moe_gu_q4k,      "build_e2e/k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,      "build_e2e/k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,    "build_e2e/k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,    "build_e2e/k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,    "build_e2e/k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,      "build_e2e/k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,      "build_e2e/k_moe_dn_q6k.bin"
INCBIN_K bk_moe_dedup_b6,    "build_e2e/k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128, "build_e2e/k_moe_gu_q4k_b128.bin"
INCBIN_K bk_delta128_b4_fast,"build_e2e/k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"build_e2e/k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,  "build_e2e/k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_argmax_partials, "build_e2e/k_argmax_partials.bin"
INCBIN_K bk_moe_gu_q5k_b128, "build_e2e/k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"build_e2e/k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128, "build_e2e/k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128, "build_e2e/k_moe_dn_q6k_b128.bin"
INCBIN_K bk_gemv_q4_0_b4_fast,"build_e2e/k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast, "build_e2e/k_gemv_q8_b4_fast.bin"
INCBIN_K bk_gemv_q4_0_b8,    "build_e2e/k_gemv_q4_0_b8.bin"
INCBIN_K bk_gemv_q8_b8,      "build_e2e/k_gemv_q8_b8.bin"
INCBIN_K bk_gemv_f32_b8,     "build_e2e/k_gemv_f32_b8.bin"
INCBIN_K bk_gemv_bf16_b8,    "build_e2e/k_gemv_bf16_b8.bin"
INCBIN_K bk_conv4_b8,        "build_e2e/k_conv4_silu_b8.bin"
INCBIN_K bk_delta128_b8_fast,"build_e2e/k_delta128_b8_fast.bin"
INCBIN_K bk_moe_dedup_b8,    "build_e2e/k_moe_dedup_b8.bin"
INCBIN_K bk_moe_dn_q5k_b8,   "build_e2e/k_moe_dn_q5k_b8.bin"
INCBIN_K bk_moe_dn_q6k_b8,   "build_e2e/k_moe_dn_q6k_b8.bin"
INCBIN_K bk_lmhead_b8_r128,  "build_e2e/k_lmhead_q4_0_b8_r128.bin"
INCBIN_K bk_gemv_q4_0_b8_fast,"build_e2e/k_gemv_q4_0_b8_fast.bin"
INCBIN_K bk_moe_gu_q4k_b8_sr, "build_e2e/k_moe_gu_q4k_b8_sr.bin"
INCBIN_K bk_moe_gu_q5k_b8_sr, "build_e2e/k_moe_gu_q5k_b8_sr.bin"
INCBIN_K bk_moe_gu_iq4xs_b8_sr,"build_e2e/k_moe_gu_iq4xs_b8_sr.bin"
INCBIN_K bk_gqa_gate_fast,   "build_e2e/k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b8_fast, "build_e2e/k_gemv_q8_b8_fast.bin"
INCBIN_K bk_gemv_q8_b8_k256, "build_e2e/k_gemv_q8_b8_k256.bin"
INCBIN_K bk_gemv_q8_b8_k8192,"build_e2e/k_gemv_q8_b8_k8192.bin"
INCBIN_K bk_moe_router_fast, "build_e2e/k_moe_router_fast.bin"
INCBIN_K bk_shexp_gu_b8,     "build_e2e/k_shexp_gu_q4_0_b8.bin"
INCBIN_K bk_ple_conv_b8,     "build_e2e/k_ple_conv_add_b8.bin"
INCBIN_K bk_gemv_bf16_b8_fast,"build_e2e/k_gemv_bf16_b8_fast.bin"
INCBIN_K bk_gemv_q4_0_b8_k512,"build_e2e/k_gemv_q4_0_b8_k512.bin"
INCBIN_K bk_hc_up_mix_b8,    "build_e2e/k_hc_up_mix_b8.bin"
INCBIN_K bk_router_dedup_b8, "build_e2e/k_router_dedup_b8.bin"

; DFlash2 kernels
INCBIN_K bk_df_q8,           "build_e2e/k_df_quant_q8_1.bin"
INCBIN_K bk_df_swiglu,       "build_e2e/k_df_swiglu.bin"
INCBIN_K bk_df_rms,          "build_e2e/k_df_rmsnorm.bin"
INCBIN_K bk_df_conv,         "build_e2e/k_df_dyn_conv.bin"
INCBIN_K bk_df_qkr,          "build_e2e/k_df_qk_norm_rope.bin"
INCBIN_K bk_df_gqa,          "build_e2e/k_df_causal_gqa.bin"
INCBIN_K bk_df_gq8,          "build_e2e/k_df_gemv_q8_b8.bin"
INCBIN_K bk_df_gq4,          "build_e2e/k_df_gemv_q4_0_b8.bin"
INCBIN_K bk_df_topk1,        "build_e2e/k_df_topk16_s1.bin"
INCBIN_K bk_df_topk2,        "build_e2e/k_df_topk16_s2.bin"

section .bss
align 16
g_arena:        resq 1          ; 1 MiB kernarg ring + HOST_EMB/PLE: VRAM_PUBLIC with the HDP flush page, else GTT
g_code_vram:    resq 1          ; 512 KiB executable VRAM for all kernels
g_ka_ptr:       resq 1
g_state:        resq 1          ; 640 MiB Qwen4 trunk state + activations
g_df_weights:   resq 1          ; 272 MiB DFlash2 Q8_0 weights BO
g_df_state:     resq 1          ; 32 MiB DFlash2 KV ring + scratch + logits
g_df_taps:      resq 1          ; 512 KiB VRAM_PUBLIC tap buffer BO
g_df_codebooks: resq 1          ; 243 MiB host mmap of dflash2_codebooks.bin
g_df_gemv_slot: resq 1          ; DF_KSLOT_GEMV_Q8_B8
g_cur_slot:     resd 1
g_b8_slots:     resd 8
g_gdn_cur:      resq 1
g_conv_cur:     resq 1
g_ple_cur:      resq 1
g_b8_bases:     resq 8
g_max_tokens:   resq 1
g_draft_mode:   resd 1          ; 0 = GPU drafter (default), 1 = CPU drafter (df_cpu_draft_b8)
g_pending_nacc: resd 1          ; pending n_acc for CPU drafter absorb+draft
g_pending_pos0: resd 1          ; pending pos0 for CPU drafter absorb+draft
g_ring_end:     resd 1          ; number of absorbed positions in DFlash2 KV ring
tok_hist:       resd Q4_MAX_SEQ
df_blk_toks:    resd 8          ; [t_anchor, d0, d1, d2, d3, d4, d5, d6]
g_mask_emb:     resb 8192       ; cached target embedding of token 248077
alignb 16
g_pvec:         resd 256        ; CPU CandidateSelector scratch: pred_cb[pred] * hp[e]
g_df_steps:     resq 1
g_v4_passes:    resq 1
g_draft_us:     resq 1
g_absorb_us:    resq 1
g_verify_us:    resq 1
ts_start:       resq 2
ts_end:         resq 2
ts_t0:          resq 2
ts_t1:          resq 2
%ifdef PROFILE_VERIFY
ts_p0:          resq 2
ts_p1:          resq 2
g_prof_us:      resq 12
%endif
g_statbuf:      resb 144
dec_buf:        resb 32
path_s1:        resb 512
path_s2:        resb 512
path_df_w:      resb 512
path_df_cb:     resb 512
g_argmax:       resq 1          ; 4 KiB GTT_COHERENT page for what the GPU writes and the host reads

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
    mov eax,231                 ; SYS_exit_group (cleanly terminates CPU drafter worker threads too!)
    syscall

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

parse_u64:
    xor eax,eax
.plp:
    movzx edx,byte [rdi]
    sub dl,'0'
    cmp dl,9
    ja .pdone
    imul rax,rax,10
    movzx edx,dl
    add rax,rdx
    inc rdi
    jmp .plp
.pdone:
    ret

get_time:
    mov rsi,rdi
    mov edi,CLOCK_MONOTONIC
    mov eax,SYS_clock_gettime
    syscall
    ret

; elapsed_us(rdi=&t0, rsi=&t1) -> rax
elapsed_us_pair:
    mov r8,[rsi+0]
    sub r8,[rdi+0]
    imul r8,r8,1000000
    mov rax,[rsi+8]
    sub rax,[rdi+8]
    cqo
    mov rcx,1000
    idiv rcx
    add rax,r8
    ret

%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

%macro ENQ 5
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro

%ifdef PROFILE_VERIFY
prof_mark_start:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call kfd_sync
    lea rdi,[ts_p0]
    call get_time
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

; prof_acc(edi = bucket 0..11)
prof_acc:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rdi
    call kfd_sync
    lea rdi,[ts_p1]
    call get_time
    lea rdi,[ts_p0]
    lea rsi,[ts_p1]
    call elapsed_us_pair
    pop rdi
    add [g_prof_us + rdi*8],rax
    mov rax,[ts_p1+0]
    mov [ts_p0+0],rax
    mov rax,[ts_p1+8]
    mov [ts_p0+8],rax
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
%macro PROF_START 0
    call prof_mark_start
%endmacro
%macro PROF_ACC 1
    push rdi
    mov edi,(%1)
    call prof_acc
    pop rdi
%endmacro
%else
%macro PROF_START 0
%endmacro
%macro PROF_ACC 1
%endmacro
%endif

; Read file into buffer (rdi=path, rsi=dst, rdx=max_bytes) -> rax=bytes read
read_file_all:
    push rbx
    push r12
    push r13
    push r14
    mov r13,rsi
    mov r14,rdx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fail
    mov r12,rax
    xor ebx,ebx
.rd:
    mov edi,r12d
    lea rsi,[r13+rbx]
    mov rdx,r14
    sub rdx,rbx
    jz .done
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .done
    add rbx,rax
    jmp .rd
.done:
    mov edi,r12d
    mov eax,SYS_close
    syscall
    mov rax,rbx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    mov rax,-1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Qwen4 Trunk Helper Dispatches
; ============================================================================
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

run_gemv_q8:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q8_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,2048
    jb .q8_slow
    shl edx,6
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B4
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,2048
    jb .q4_slow
    shl edx,6
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B4
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q4_0:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,3
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

run_gemv_f32_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32_B8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_bf16_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,1024
    jb .bf16b8_slow
    test r8d,1023
    jnz .bf16b8_slow
    shl edx,7
    add rdi,KSLOT_GEMV_BF16_B8_FAST
    mov ecx,128
    mov r8d,128
    jmp kfd_enqueue
.bf16b8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_BF16_B8
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q8_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,8192
    je .q8b8_k8192
    cmp r8d,256
    je .q8b8_k256
    cmp r8d,2048
    jb .q8b8_slow
    shl edx,6
    add rdi,KSLOT_GEMV_Q8_B8_FAST
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue
.q8b8_k8192:
    shl edx,8
    add rdi,KSLOT_GEMV_Q8_B8_K8192
    mov ecx,256
    mov r8d,256
    jmp kfd_enqueue
.q8b8_k256:
    test edx,3
    jnz .q8b8_slow
    shl edx,3
    add rdi,KSLOT_GEMV_Q8_B8_K256
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q8b8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B8
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_gemv_q4_0_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    cmp r8d,512
    je .q4b8_k512
    cmp r8d,2048
    jb .q4b8_slow
    shl edx,6
    add rdi,KSLOT_GEMV_Q4_0_B8_FAST
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue
.q4b8_k512:
    test edx,1
    jnz .q4b8_slow
    shl edx,4
    add rdi,KSLOT_GEMV_Q4_0_B8_K512
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q4b8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B8
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_moe_dn_b8_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k_b8
    cmp eax,GGML_TYPE_Q6_K
    je .q6k_b8
    mov rdi,0xE007
    jmp fatal
.q5k_b8:
    add rdi,KSLOT_MOE_DN_Q5K_B8
    jmp .go_b8
.q6k_b8:
    add rdi,KSLOT_MOE_DN_Q6K_B8
.go_b8:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
    add rdi,KSLOT_MOE_DN_Q5K_B128
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_DN_Q6K_B128
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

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
    add rdi,KSLOT_MOE_GU_Q4K_B8_SR
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_GU_Q5K_B8_SR
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_GU_IQ4XS_B8_SR
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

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
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

run_hc_mix:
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
    call run_gemv_q8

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
    call run_gemv_q8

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

run_hc_mix_b8:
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
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
    jmp hc_b8_body

run_hc_mix_b8_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

hc_b8_body:
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b8
    PROF_ACC 2

    ; Fused scale_silu + HC up + HC pre_mix + parallel 8-wave Q8_1 (1 dispatch instead of 3!)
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
    ENQ KSLOT_HC_UP_MIX_B8, (64*1024), 1024, 3328, 1
    PROF_ACC 3

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

run_hc_mix_b4:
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
    ENQ KSLOT_HC_NORM, (4*4*256), 256, 1024, 1
    jmp hc_b4_body

run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

hc_b4_body:
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (4*256), 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (4*Q4_N_EMBD), 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos, edx = do_lm_head) -> eax = next_tok_id
;   do_lm_head = 0 skips the output HC mix, LM head and argmax (eax is then undefined).
; Captures DFlash2 taps at layers 20, 24, 28, 32, 36 into
;   g_df_state + DF_ST_TAPS_CTX + (pos & 7) * 40960 + col * 8192!
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
    push rdx                    ; [rsp] = do_lm_head
    mov rbx,[g_state]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2

    xor r14d,r14d
    lea r15,[g_layers]

.layer_loop:
    cmp r14d,1
    jne .skip_ple

    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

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
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

.skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; --- DFlash2 Tap Capture at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .pf_no_tap
    test eax,3
    jnz .pf_no_tap
    shr eax,2                   ; col = 0..4
    shl rax,13                  ; col * 8192
    mov ecx,r13d
    and ecx,7                   ; row = pos & 7
    imul rcx,rcx,40960          ; row * 10240 * 4
    add rcx,rax
    add rcx,[g_df_taps]
    ALLOC_KA r9
    mov [r9+0x00],rcx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
.pf_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q8

    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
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

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    ENQ KSLOT_DELTA128, (32*128), 128, 2048, 1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call run_gemv_q4_0
    jmp .after_mixer

.do_full_attn:
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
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
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; Unfused out_q8=0 + run_quant_q8_1 for 100% clean output!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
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
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE, (16*32), 32, 1024, 1

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q4_0

.after_mixer:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix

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
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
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
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q4_0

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
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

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

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    ; Prefill needs the next-token prediction only after the last prompt token
    cmp dword [rsp],0
    je .tok_sync

    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix

    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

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
    mov rdx,[g_argmax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1

.tok_sync:
    call kfd_sync
    test rax,rax
    js .pf_err

    mov rax,[g_argmax]
    mov eax,[rax]

    pop rdx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.pf_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_verify_b8(rdi = &toks[8], esi = base_pos)
; True single-read B=8 verify pass (1x kfd_sync per 8-token verify!):
;   - Reads EVERY weight matrix ONCE from GDDR6 for all 8 tokens!
;   - Writes 8 checkpoints (GDN + Conv + PLE) into 9-slot ring for 0.000ms O(1) rollback!
;   - Captures DFlash2 taps at layers 20, 24, 28, 32, 36 into
;     g_df_state + DF_ST_TAPS_CTX + t * 40960 + col * 8192 (t = 0..7)!
;   - Writes argmax[0..7] into g_argmax!
; ============================================================================
qwen4_verify_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi
    mov r13d,esi
    mov rbx,[g_state]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    PROF_START

    xor r14d,r14d
.b8_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,8
    jb .b8_emb

    ; Allocate 8 candidate checkpoint slots in the 9-slot ring (ST_N_SLOTS = 9)
    mov ecx,[g_cur_slot]
    xor r8d,r8d
.init_slots_b8:
    inc ecx
    cmp ecx,ST_N_SLOTS
    jb .sl_ok_b8
    xor ecx,ecx
.sl_ok_b8:
    mov [g_b8_slots+r8*4],ecx
    mov rax,rcx
    shl rax,26
    add rax,rbx
    mov [g_b8_bases+r8*8],rax
    inc r8d
    cmp r8d,8
    jb .init_slots_b8

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (8*Q4_N_EMBD), 256, 0, 2
    PROF_ACC 0

    xor r14d,r14d
    lea r15,[g_layers]

.b8_layer_lp:
    cmp r14d,1
    jne .b8_skip_ple

    ; Layer 1 PLE: stage 64 KiB host-written PLE emb -> VRAM ACT_PLE_EMB ONCE so 10K WGs hit L2!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(8 * Q4_N_EMBD)
    ENQ KSLOT_COPY_F32, ((8 * Q4_N_EMBD) / 4), 256, 0, 1

    ; Layer 1 PLE: single-read B=8 BF16 GEMVs for ple_key & ple_val from VRAM!
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call run_gemv_bf16_b8

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call run_gemv_bf16_b8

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
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1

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
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 0

%assign _t 0
%rep 8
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
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1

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
    mov qword [r9+0x28],0
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x30 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV_ADD_B8, Q4_HC_DIM, 256, 0, 1
    PROF_ACC 1

.b8_skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b8_pre_attn_fused
    call run_hc_mix_b8
    jmp .b8_pre_attn_done
.b8_pre_attn_fused:
    call run_hc_mix_b8_after_norm
.b8_pre_attn_done:

    ; --- DFlash2 Tap Capture for ALL 8 tokens at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .b8_no_tap
    test eax,3
    jnz .b8_no_tap
    shr eax,2                   ; col = 0..4
    shl rax,13                  ; col * 8192
    add rax,[g_df_taps]         ; base dst for t=0
    push rax
%assign _t 0
%rep 8
    ALLOC_KA r9
    mov rdx,[rsp]
    add rdx,(_t * 40960)
    mov [r9+0x00],rdx
    lea rdx,[rbx + ACT_CUR + _t*8192]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    %if _t == 0
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
    %else
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 0
    %endif
%assign _t (_t + 1)
%endrep
    pop rax
.b8_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b8_full_attn

    ; === Gated DeltaNet (B = 8, single-read!) ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_b8

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b8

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
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_CONV4_SILU_B8, Q4_SSM_CONV_DIM, 256, 0, 1
    PROF_ACC 4

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    push r9
    ENQ KSLOT_DELTA128_B8_FAST, (256*32), 32, 0, 1
    PROF_ACC 5
    pop r9
    ENQ KSLOT_GDN_NORM_GATE_Q8, (256*32), 32, 0, 1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b8
    PROF_ACC 6
    jmp .b8_after_mixer

.b8_full_attn:
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b8

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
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
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (8*32*256), 256, 1024, 1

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
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (8*16*32), 32, 0, 1
    add rsp,16

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(8*4096)
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b8
    PROF_ACC 7

.b8_after_mixer:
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
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1

    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b8_after_norm

    ; Fused Shared-Expert Gate + Up + SwiGLU (1 dispatch instead of 2 + SwiGLU!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    ENQ KSLOT_SHEXP_GU_Q4_0_B8, (Q4_N_FF_SHEXP * 64), 64, 64, 1

    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b8

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b8

    ; Fused 1-WG MoE Router + 32-Wide Vectorized Dedup (eliminates 40 dispatches + 40 barriers!)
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
    ENQ KSLOT_ROUTER_DEDUP_B8, 256, 256, 256, 1

    lea rdi,[rbx+ACT_SHEXP_G_Q8]
    lea rsi,[rbx+ACT_SHEXP_G]
    mov edx,(8*Q4_N_FF_SHEXP)
    xor r9d,r9d
    call run_quant_q8_1

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,1
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b8
    PROF_ACC 8

    ; Overlap k_moe_gu (barrier=0!) with ffn_down_shexp — k_moe_gu doesn't read ACT_SHEXP_OUT!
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
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(8 * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_gu_by_type
    PROF_ACC 9

    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(8 * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1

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
    mov dword [r9+0x3C],8
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_b8_by_type
    PROF_ACC 10

    test r14d,r14d
    jnz .b8_post_ffn_fused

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
    ENQ KSLOT_HC_COMBINE, (8*Q4_HC_DIM), 256, 0, 1
    jmp .b8_layer_next

.b8_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b8_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b8_next_norm_ok:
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
    mov [r9+0x28],rax
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1

.b8_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b8_layer_lp

    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b8_after_norm

    ; Single-read R=128 LM head (reads 286 MB output.weight ONCE for all 8 tokens!)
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
    ENQ KSLOT_LMHEAD_B8_R128, (1940*64), 64, 8192, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    mov rdx,[g_argmax]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (8*256), 256, 2048, 1
    PROF_ACC 11

    call kfd_sync
    test rax,rax
    js .b8_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b8_err:
    mov rdi,0xE022
    jmp fatal

; ============================================================================
; DFlash2 Engine Functions
; ============================================================================

; enq_df_gemv_b8(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier)
enq_df_gemv_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov eax,ecx
    shl eax,2
    mov [r11+0x20],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r11+0x24],eax
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,[g_df_gemv_slot]
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; df_absorb_n(edi = pos0, esi = n_toks in 1..8)
; Quantizes DF_ST_TAPS_CTX[0..n_toks-1] -> DF_ST_TAPS_Q8, runs fc + hidden_norm
; + 5x(K, V + k_norm + NeoX RoPE) -> DF_ST_K_RING / DF_ST_V_RING, and syncs!
df_absorb_n:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; pos0
    mov r13d,esi                ; n_toks (1..8)
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 0. Quantize n_toks * 10240 floats -> DF_ST_TAPS_Q8
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov [r9+0x00],rdx
    mov rdx,[g_df_taps]
    mov [r9+0x08],rdx
    mov eax,r13d
    imul eax,eax,10240
    mov [r9+0x10],eax
    mov edx,eax                 ; grid_x = n_toks * 10240
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QUANT_Q8
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 1. th = taps @ fc^T ([8, 10240] -> [8, 2048])
    lea rdi,[rbx+DF_ST_TH]
    mov rsi,[r14+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call enq_df_gemv_b8

    ; 2. thn = rmsnorm(th, hidden_norm) + fused Q8_1 -> DF_ST_THN_Q8
    ALLOC_KA r9
    lea rax,[rbx+DF_ST_THN]
    mov [r9+0x00],rax
    lea rax,[rbx+DF_ST_TH]
    mov [r9+0x08],rax
    mov rax,[r14+0x48]
    add rax,r14
    mov [r9+0x10],rax
    lea rax,[rbx+DF_ST_THN_Q8]
    mov [r9+0x18],rax
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8*256), 256, 32, 1

    ; 3. 5 layers: K, V + k_norm + NeoX RoPE -> ring[pos0 .. pos0 + n_toks - 1]
    xor r15d,r15d
.abs_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14
    push rax

    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    pop rax
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x10],rdx
    mov rcx,r15
    shl rcx,21
    lea rdx,[rbx+DF_ST_K_RING]
    add rdx,rcx
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_V_RING]
    add rdx,rcx
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov rdx,[rax+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov [r9+0x38],r12d          ; pos0
    mov dword [r9+0x3C],1       ; mode = 1 (absorb)
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,r13d
    shl edx,8                   ; grid_x = n_toks * 2 * 128
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QK_ROPE
    mov rsi,r9
    mov ecx,128
    mov r8d,512
    mov r9d,1
    call kfd_enqueue

    inc r15d
    cmp r15d,5
    jl .abs_lyr

    call kfd_sync
    test rax,rax
    js .abs_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.abs_err:
    mov rdi,0xE030
    jmp fatal

; df_draft_b8(edi = anchor_tok, esi = ring_end)
; Writes df_blk_toks[0..7] = [anchor_tok, d0, d1, d2, d3, d4, d5, d6]!
df_draft_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; ring_end (== blk_pos0)
    mov [df_blk_toks + 0],r12d
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Stage [anchor_tok, MASK x 7] embeddings into DF_ST_H
    mov edi,r12d
    lea rsi,[rbx+DF_ST_H]
    call qwen4_embed_token

    mov ecx,1
.cp_mask:
    mov rax,rcx
    shl rax,13                  ; t * 8192
    lea rdi,[rbx+DF_ST_H]
    add rdi,rax
    lea rsi,[g_mask_emb]
    push rcx
    mov ecx,8192/8
    rep movsq
    pop rcx
    inc ecx
    cmp ecx,8
    jb .cp_mask

    ; Compute ring_begin = max(0, ring_end - 2048) in eax -> save on stack
    mov eax,r13d
    sub eax,2048
    jns .rb_ok
    xor eax,eax
.rb_ok:
    push rax                    ; [rsp] = ring_begin (stays at [rsp] across layer loop!)

    ; 2. 5 DFlash2 layers
    xor r15d,r15d
.df_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14
    push rax                    ; [rsp] = LayerTable[i], [rsp+8] = ring_begin

    ; 2.1 rmsnorm(h, input_norm) + Q8_1 -> DF_ST_X_Q8 (layer 0 uses barrier=2 for CPU->GPU H!)
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x00]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_RMSNORM
    mov rsi,r9
    mov edx,8*256
    mov ecx,256
    mov r8d,32
    mov r9d,1
    test r15d,r15d
    jnz .rms_b1
    mov r9d,2
.rms_b1:
    call kfd_enqueue

    ; 2.2 dyn_a = x @ attn_conv_proj^T ([8, 512])
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x10]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ; 2.3 xin_q8 = dyn_conv(x, dyn_a, attn_conv_base, side=0)
    mov rax,[rsp]
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],0
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8*2048), 256, 0, 1

    ; 2.4 Q, K, V in parallel
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_Q]
    mov rsi,[rax+0x18]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    ; 2.5 QK-Norm + NeoX RoPE (mode=0)
    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[rax+0x30]
    add rdx,r14
    mov [r9+0x28],rdx
    mov rdx,[rax+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov [r9+0x38],r13d
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    ENQ DF_KSLOT_QK_ROPE, (8*18*128), 128, 512, 1

    ; 2.6 Causal Sliding-Window GQA -> DF_ST_ATT_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x20],rdx
    mov rcx,r15
    shl rcx,21
    lea rdx,[rbx+DF_ST_K_RING]
    add rdx,rcx
    mov [r9+0x28],rdx
    lea rdx,[rbx+DF_ST_V_RING]
    add rdx,rcx
    mov [r9+0x30],rdx
    mov eax,[rsp+8]             ; ring_begin
    mov [r9+0x38],eax
    mov [r9+0x3C],r13d          ; ring_end
    ENQ DF_KSLOT_CAUSAL_GQA, (8*16*128), 128, 16, 1

    ; 2.7 attn_out = att @ o_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_ATTN_OUT]
    mov rsi,[rax+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ; 2.8 h2 = h + dyn_conv(attn_out, dyn_a, attn_conv_base, side=1)
    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_ATTN_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8*2048), 256, 0, 1

    ; 2.9 rmsnorm(h2, post_norm) + Q8_1
    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x48]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8*256), 256, 32, 1

    ; 2.10 dyn_m = x @ mlp_conv_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ; 2.11 xin_q8 = dyn_conv(x, dyn_m, mlp_conv_base, side=0)
    mov rax,[rsp]
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],0
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8*2048), 256, 0, 1

    ; 2.12 gate & up in parallel
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_GATE]
    mov rsi,[rax+0x60]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_UP]
    mov rsi,[rax+0x68]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    ; 2.13 SwiGLU + Q8_1
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(8*6144)
    mov dword [r9+0x1C],0
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov [r9+0x20],rdx
    ENQ DF_KSLOT_SWIGLU, (8*6144), 256, 0, 1

    ; 2.14 down = act @ down_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DOWN]
    mov rsi,[rax+0x70]
    add rsi,r14
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call enq_df_gemv_b8

    ; 2.15 h = h2 + dyn_conv(down, dyn_m, mlp_conv_base, side=1)
    pop rax
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_DOWN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8*2048), 256, 0, 1

    inc r15d
    cmp r15d,5
    jl .df_lyr

    pop rax                     ; discard ring_begin

    ; 3. Final RMSNorm -> DF_ST_X_Q8
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[r14+0x50]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8*256), 256, 32, 1

    ; 4. sel_hproj ([8, 256]) AND target lm_head (Q4_0 [8, 248320]) IN PARALLEL!
    lea rdi,[rbx+DF_ST_HP]
    mov rsi,[r14+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ; Target lm_head via k_df_gemv_q4_0_b8 (reads 286 MB Q4_0 output.weight ONCE for all 8 rows!)
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_LOGITS]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],(Q4_N_VOCAB * 4)
    mov dword [r9+0x24],2560
    ENQ DF_KSLOT_GEMV_Q4_B8, (Q4_N_VOCAB * 32), 32, 0, 0

    ; 5. Exact Top-16 extraction on rows 1..7 (7 mask slots) -> HOST_DF_TOPK_VAL & HOST_DF_TOPK_IDX
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_LOGITS + (Q4_N_VOCAB * 4)]  ; start at row 1!
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],0
    ENQ DF_KSLOT_TOPK16_S1, (7 * 64 * 256), 256, 6144, 1

    mov rax,[g_argmax]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    ENQ DF_KSLOT_TOPK16_S2, (7 * 256), 256, 10240, 1

    call kfd_sync
    test rax,rax
    js .dr_err

    ; 6. CPU CandidateSelector Greedy Bigram Walk (SSE2, < 20 us!)
    ; pred_id = r12d (anchor_tok)
    mov r8,[g_df_codebooks]     ; pred_cb base
    mov r9,r8
    add r9,DF_CB_STRIDE_BYTES   ; succ_cb base
    mov r10,[g_argmax]
    lea r11,[r10+HOST_DF_TOPK_IDX]
    add r10,HOST_DF_TOPK_VAL    ; r10 = cand_vals[7,16], r11 = cand_ids[7,16]

    xor r15d,r15d               ; e = 0..6
.sel_slot:
    ; Compute g_pvec[0..255] = bf16_to_f32(pred_cb[pred_id]) * hp[e+1]
    mov eax,r12d
    shl rax,9                   ; pred_id * 512 bytes
    lea rsi,[r8+rax]            ; pred_cb row (BF16[256])
    lea rdx,[r15+1]
    shl rdx,10                  ; (e + 1) * 1024 bytes
    lea rdx,[rbx+DF_ST_HP+rdx]  ; hp[e+1] (F32[256])
    lea rdi,[g_pvec]
    xor ecx,ecx
    pxor xmm5,xmm5
.pvec_lp:
    movq xmm0,[rsi+rcx*2]       ; 4 BF16s
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0         ; 4 F32s
    movups xmm2,[rdx+rcx*4]     ; 4 hp F32s
    mulps xmm1,xmm2
    movaps [rdi+rcx*4],xmm1
    add ecx,4
    cmp ecx,256
    jb .pvec_lp

    ; Scan c = 0..15 candidates for slot e
    mov eax,0xF1000000          ; -2^99
    movd xmm6,eax               ; xmm6 = best_score
    xor r14d,r14d               ; r14d = best_tok
    xor r13d,r13d               ; c = 0..15
.cand_lp:
    mov eax,r15d
    shl eax,4
    add eax,r13d                ; idx = e * 16 + c
    mov edx,[r11+rax*4]         ; cand_id
    movss xmm4,[r10+rax*4]      ; unary_logit

    mov rax,rdx
    shl rax,9                   ; cand_id * 512
    lea rsi,[r9+rax]            ; succ_cb[cand_id] (BF16[256])
    lea rdi,[g_pvec]
    pxor xmm3,xmm3              ; dot accumulator (4 lanes)
    xor ecx,ecx
.dot_lp:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    mulps xmm1,[rdi+rcx*4]
    addps xmm3,xmm1
    add ecx,4
    cmp ecx,256
    jb .dot_lp

    ; Horizontal sum of xmm3 -> xmm3[0]
    movhlps xmm0,xmm3
    addps xmm3,xmm0
    movaps xmm0,xmm3
    shufps xmm0,xmm0,1
    addss xmm3,xmm0
    addss xmm3,xmm4             ; score = unary_logit + dot

    ucomiss xmm3,xmm6
    jbe .not_best
    movss xmm6,xmm3
    mov r14d,edx
.not_best:
    inc r13d
    cmp r13d,16
    jb .cand_lp

    mov [df_blk_toks + 4 + r15*4],r14d
    mov r12d,r14d               ; pred_id = draft[e]
    inc r15d
    cmp r15d,7
    jb .sel_slot

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.dr_err:
    mov rdi,0xE031
    jmp fatal

; str_eq(rdi = s1, rsi = s2) -> eax = 1 if equal else 0
str_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret

s_opt_draft:    db '--draft',0
s_val_gpu:      db 'gpu',0
s_val_cpu:      db 'cpu',0

%include "model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    lea rdi,[m_banner]
    call kfd_print_str

    ; Parse argv: [--draft gpu|cpu] [--model-dir <dir>] [prompt] [max_tokens]
    lea r12,[def_prompt]
    mov qword [g_max_tokens],80
    mov dword [g_draft_mode],0  ; default: GPU drafter
    xor ebx,ebx                 ; positional arg count (0=prompt, 1=max_tokens)
    mov r13,[rsp]               ; argc
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[s_opt_draft]
    call str_eq
    test eax,eax
    jz .arg_chk_mdir
    inc r14
    cmp r14,r13
    jae .arg_bad_draft
    mov r15,[rsp + 8 + r14*8]
    mov rdi,r15
    lea rsi,[s_val_gpu]
    call str_eq
    test eax,eax
    jnz .set_gpu
    mov rdi,r15
    lea rsi,[s_val_cpu]
    call str_eq
    test eax,eax
    jnz .set_cpu
.arg_bad_draft:
    lea rdi,[m_bad_draft]
    call kfd_print_str
    mov edi,1
    mov eax,231                 ; SYS_exit_group (cleanly terminates CPU drafter worker threads too!)
    syscall
.arg_chk_mdir:
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call str_eq
    test eax,eax
    jz .arg_pos
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
%ifdef WITH_CPU_DRAFTER
    mov rdi,[rsp + 8 + r14*8]
    call df_cpu_bridge_set_model_dir
%endif
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
    call kfd_print_str
    mov edi,1
    mov eax,231
    syscall
.set_gpu:
    mov dword [g_draft_mode],0
    jmp .arg_next
.set_cpu:
    mov dword [g_draft_mode],1
    jmp .arg_next
.arg_pos:
    test ebx,ebx
    jnz .arg_pos1
    mov r12,r15
    inc ebx
    jmp .arg_next
.arg_pos1:
    cmp ebx,1
    jne .arg_next
    mov rdi,r15
    call parse_u64
    test rax,rax
    jz .arg_pos1_done
    mov [g_max_tokens],rax
.arg_pos1_done:
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:
    cmp dword [g_draft_mode],0
    je .show_gpu_mode
%ifndef WITH_CPU_DRAFTER
    lea rdi,[m_cpu_nolink]
    call kfd_print_str
    mov edi,1
    mov eax,231                 ; SYS_exit_group (cleanly terminates CPU drafter worker threads too!)
    syscall
%else
    lea rdi,[m_draft_cpu]
    call kfd_print_str
    jmp .mode_shown
%endif
.show_gpu_mode:
    lea rdi,[m_draft_gpu]
    call kfd_print_str
.mode_shown:

    call kfd_init
    test rax,rax
    js .e_init

    ; 1. Allocate 1 MiB arena for kernargs & the host-written vectors (HOST_EMB/PLE)
    ; With the runtime's HDP flush page the arena lives in CPU-visible VRAM (coherent GTT otherwise):
    ; kernels load a kernarg per dispatch and the host vectors per token, and a GTT page is host memory
    ; behind the bus. The host only writes it: the runtime flushes the writes (sfence + HDP) before each
    ; doorbell and the first acquire of a batch invalidates the GPU caches.
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    cmp qword [kfd_hdp_ptr],0
    je .arena_alloc
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
.arena_alloc:
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    ; The argmax results, written by the GPU and read by the host, stay in coherent GTT
    mov rdi,4096
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_argmax],rax

    ; 2. Allocate 512 KiB executable VRAM for all Qwen4 + DFlash2 kernels
    mov rdi,DF_CODE_VRAM_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax

%macro LOAD_K 2
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

    ; Load Qwen4 trunk kernels
    LOAD_K KSLOT_GEMV_Q8,         bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,        bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,       bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,        bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,         bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,         bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,         bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,       bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,         bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,      bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,      bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,        bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD,    bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,      bk_conv4_silu
    LOAD_K KSLOT_DELTA128,        bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE,    bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,        bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,      bk_moe_router
    LOAD_K KSLOT_SWIGLU,          bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,      bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,       bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,       bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,       bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,        bk_zero_f32
    LOAD_K KSLOT_INIT_HC,         bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,      bk_quant_q8_1
    LOAD_K KSLOT_COPY_F32,        bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,      bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,     bk_delta128_b4
    LOAD_K KSLOT_CONV4_SILU_B4,   bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,       bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM,    bk_hc_comb_norm
    LOAD_K KSLOT_MOE_GU_Q4K,      bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,      bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS,    bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4,    bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4,    bk_moe_dedup_b4
    LOAD_K KSLOT_MOE_DN_Q5K,      bk_moe_dn_q5k
    LOAD_K KSLOT_MOE_DN_Q6K,      bk_moe_dn_q6k
    LOAD_K KSLOT_MOE_DEDUP_B6,    bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128, bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST,bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8,bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,  bk_lmhead_b4_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS, bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128, bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128, bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128, bk_moe_dn_q6k_b128
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST, bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GEMV_Q4_0_B8,    bk_gemv_q4_0_b8
    LOAD_K KSLOT_GEMV_Q8_B8,      bk_gemv_q8_b8
    LOAD_K KSLOT_GEMV_F32_B8,     bk_gemv_f32_b8
    LOAD_K KSLOT_GEMV_BF16_B8,    bk_gemv_bf16_b8
    LOAD_K KSLOT_CONV4_SILU_B8,   bk_conv4_b8
    LOAD_K KSLOT_DELTA128_B8_FAST,bk_delta128_b8_fast
    LOAD_K KSLOT_MOE_DEDUP_B8,    bk_moe_dedup_b8
    LOAD_K KSLOT_MOE_DN_Q5K_B8,   bk_moe_dn_q5k_b8
    LOAD_K KSLOT_MOE_DN_Q6K_B8,   bk_moe_dn_q6k_b8
    LOAD_K KSLOT_LMHEAD_B8_R128,  bk_lmhead_b8_r128
    LOAD_K KSLOT_GEMV_Q4_0_B8_FAST,bk_gemv_q4_0_b8_fast
    LOAD_K KSLOT_MOE_GU_Q4K_B8_SR,bk_moe_gu_q4k_b8_sr
    LOAD_K KSLOT_MOE_GU_Q5K_B8_SR,bk_moe_gu_q5k_b8_sr
    LOAD_K KSLOT_MOE_GU_IQ4XS_B8_SR,bk_moe_gu_iq4xs_b8_sr
    LOAD_K KSLOT_GQA_GATE_FAST,   bk_gqa_gate_fast
    LOAD_K KSLOT_GEMV_Q8_B8_FAST, bk_gemv_q8_b8_fast
    LOAD_K KSLOT_GEMV_Q8_B8_K256, bk_gemv_q8_b8_k256
    LOAD_K KSLOT_GEMV_Q8_B8_K8192,bk_gemv_q8_b8_k8192
    LOAD_K KSLOT_MOE_ROUTER_FAST, bk_moe_router_fast
    LOAD_K KSLOT_SHEXP_GU_Q4_0_B8,bk_shexp_gu_b8
    LOAD_K KSLOT_PLE_CONV_ADD_B8, bk_ple_conv_b8
    LOAD_K KSLOT_GEMV_BF16_B8_FAST,bk_gemv_bf16_b8_fast
    LOAD_K KSLOT_GEMV_Q4_0_B8_K512,bk_gemv_q4_0_b8_k512
    LOAD_K KSLOT_HC_UP_MIX_B8,    bk_hc_up_mix_b8
    LOAD_K KSLOT_ROUTER_DEDUP_B8, bk_router_dedup_b8

    ; Load DFlash2 kernels
    LOAD_K DF_KSLOT_QUANT_Q8,     bk_df_q8
    LOAD_K DF_KSLOT_SWIGLU,       bk_df_swiglu
    LOAD_K DF_KSLOT_RMSNORM,      bk_df_rms
    LOAD_K DF_KSLOT_DYN_CONV,     bk_df_conv
    LOAD_K DF_KSLOT_QK_ROPE,      bk_df_qkr
    LOAD_K DF_KSLOT_CAUSAL_GQA,   bk_df_gqa
    LOAD_K DF_KSLOT_GEMV_Q8_B8,   bk_df_gq8
    LOAD_K DF_KSLOT_GEMV_Q4_B8,   bk_df_gq4
    LOAD_K DF_KSLOT_TOPK16_S1,    bk_df_topk1
    LOAD_K DF_KSLOT_TOPK16_S2,    bk_df_topk2

    ; 3. Allocate 640 MiB Qwen4 trunk state BO
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8
    rep stosq

    ; 4. Allocate 32 MiB DFlash2 state/ring/logits BO
    mov rdi,DF_ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_df_state],rax

    ; 4b. Allocate 512 KiB VRAM_PUBLIC tap buffer (keeps verify at 17.5ms; df_cpu_bridge uses AVX-512 vmovntdqa!)
    mov rdi,0x80000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_df_taps],rax

    ; 5. Load DFlash2 Q8_0 weights into VRAM BO
    lea rdi,[path_df_w]
    lea rsi,[rel_df_w]
    call mp_resolve_path
    mov edi,AT_FDCWD
    lea rsi,[path_df_w]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_df_w
    mov r13,rax
    mov edi,r13d
    lea rsi,[g_statbuf]
    mov eax,SYS_fstat
    syscall
    mov r14,[g_statbuf+48]      ; file size
    mov edi,r13d
    mov eax,SYS_close
    syscall

    mov rdi,r14
    add rdi,0xFFFF
    and rdi,~0xFFFF
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_df_weights],rax

    lea rdi,[path_df_w]
    mov rsi,rax
    mov rdx,r14
    call read_file_all
    cmp rax,r14
    jne .e_df_w

    mov rax,[g_df_weights]
    cmp dword [rax+0x0C],8      ; Q8_0
    je .use_q8
    mov qword [g_df_gemv_slot],DF_KSLOT_GEMV_Q4_B8
    jmp .q_ok
.use_q8:
    mov qword [g_df_gemv_slot],DF_KSLOT_GEMV_Q8_B8
.q_ok:

    ; 6. mmap DFlash2 BF16 codebooks (243 MiB) in host RAM
    lea rdi,[path_df_cb]
    lea rsi,[rel_df_cb]
    call mp_resolve_path
    mov edi,AT_FDCWD
    lea rsi,[path_df_cb]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_df_cb
    mov r13,rax
    mov edi,r13d
    lea rsi,[g_statbuf]
    mov eax,SYS_fstat
    syscall
    mov r14,[g_statbuf+48]
    xor edi,edi
    mov rsi,r14
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8,r13
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4095
    jae .e_df_cb
    mov [g_df_codebooks],rax
    mov edi,r13d
    mov eax,SYS_close
    syscall

    lea rdi,[m_df_loaded]
    call kfd_print_str

    ; 7. Load Qwen4-35B-A3B GGUF shards
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

    ; Cache target embedding of <|MASK|> token (248077) once!
    mov edi,DF_MASK_TOK_ID
    lea rsi,[g_mask_emb]
    call qwen4_embed_token

    call kfd_sync
    call tok_init

    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str

    mov rdi,r12
    lea rsi,[tok_hist]
    call tok_encode_chat_prompt
    mov r13,rax                 ; n_prompt

    lea rdi,[m_prefill]
    call kfd_print_str

    ; 8. Prefill prompt tokens & absorb taps into DFlash2 KV ring in chunks of 8!
    xor r14d,r14d               ; pos
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    lea rax,[r14+1]
    xor edx,edx
    cmp rax,r13
    setae dl                    ; do_lm_head = 1 on the last prompt token only
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token

    ; Check if we just completed an 8-token chunk OR the last prompt token
    mov eax,r14d
    and eax,7
    cmp eax,7
    je .pf_abs_chunk
    lea rcx,[r14+1]
    cmp rcx,r13
    jne .pf_next
.pf_abs_chunk:
    ; n_toks = (pos & 7) + 1, pos0 = pos - (pos & 7)
    mov esi,eax
    inc esi
    mov edi,r14d
    sub edi,eax
    cmp dword [g_draft_mode],0
    je .pf_abs_gpu
%ifdef WITH_CPU_DRAFTER
    ; df_cpu_draft_b8(taps_f32, n_acc=esi, pos0=edi, anchor_tok=-1, draft_out=NULL)
    mov edx,edi
    mov rdi,[g_df_taps]
    mov ecx,-1
    xor r8d,r8d
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
%endif
    jmp .pf_next
.pf_abs_gpu:
    call df_absorb_n
.pf_next:
    inc r14d
    cmp r14,r13
    jb .pf_lp

    mov [g_ring_end],r14d
    mov dword [g_pending_nacc],0
    mov [g_pending_pos0],r14d
    mov qword [g_df_steps],0
    mov qword [g_v4_passes],0
    mov qword [g_draft_us],0
    mov qword [g_absorb_us],0
    mov qword [g_verify_us],0

    ; 9. Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    lea rdi,[ts_start]
    call get_time

    ; === DFlash2 (B=8) Speculative Decode Loop (Single-Read B=8 Verify, 100% Exact Greedy!) ===
    xor r12d,r12d               ; decoded token count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit verified anchor token t_0
    mov [tok_hist+r14*4],r15d
    mov edi,r15d
    call tok_print
    inc r12d
    cmp r12,[g_max_tokens]
    jae .dec_done

    ; --- Phase A: DFlash2 B=8 Draft (GPU or CPU backend) ---
    lea rdi,[ts_t0]
    call get_time

    cmp dword [g_draft_mode],0
    je .do_draft_gpu
%ifdef WITH_CPU_DRAFTER
    mov [df_blk_toks + 0],r15d
    mov rdi,[g_df_taps]
    mov esi,[g_pending_nacc]
    mov edx,[g_pending_pos0]
    mov ecx,r15d
    lea r8,[df_blk_toks + 4]
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
%endif
    jmp .draft_done
.do_draft_gpu:
    mov edi,r15d
    mov esi,r14d                ; ring_end == pos
    call df_draft_b8
.draft_done:

    lea rdi,[ts_t1]
    call get_time
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call elapsed_us_pair
    add [g_draft_us],rax

    inc qword [g_df_steps]

    ; --- Phase B: Single-Read B=8 Verify Pass (1x kfd_sync per 8-token verify!) ---
    lea rdi,[ts_t0]
    call get_time

    lea rdx,[tok_hist+r14*4]
    xor ecx,ecx
.cp_hist8:
    mov eax,[df_blk_toks+rcx*4]
    mov [rdx+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .cp_hist8

    lea rdi,[df_blk_toks]
    mov esi,r14d
    call qwen4_verify_b8
    inc qword [g_v4_passes]

    ; Count accepted drafts m in 0..7
    mov r8,[g_argmax]
    xor ebx,ebx                 ; m = 0..7
.m_chk:
    cmp ebx,7
    jae .m_done
    mov eax,[r8+rbx*4]          ; target pred[m]
    cmp eax,[df_blk_toks+4+rbx*4] ; draft[m]
    jne .m_done
    inc ebx
    jmp .m_chk
.m_done:
    ; 0.000 ms O(1) checkpoint commit for slot m in 0..7!
    mov eax,[g_b8_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b8_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    mov r15d,[r8+rbx*4]         ; bonus next anchor token pred[m]

    push rbx
    lea rdi,[ts_t1]
    call get_time
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call elapsed_us_pair
    add [g_verify_us],rax
    pop rbx

    ; Emit accepted draft tokens df_blk_toks[1 .. ebx]
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    mov eax,[df_blk_toks + 4 + rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    mov edi,eax
    call tok_print
    pop rbx
    pop rcx
    inc r12d
    cmp r12,[g_max_tokens]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:

    ; --- Phase C: Absorb n_acc = ebx + 1 accepted taps into DFlash2 KV ring ---
    cmp dword [g_draft_mode],0
    je .abs_gpu_step
    lea eax,[ebx+1]
    mov [g_pending_nacc],eax
    mov [g_pending_pos0],r14d
    jmp .abs_step_done
.abs_gpu_step:
    push rbx
    lea rdi,[ts_t0]
    call get_time

    mov edi,r14d                ; pos0
    lea esi,[ebx+1]             ; n_acc in 1..8
    call df_absorb_n

    lea rdi,[ts_t1]
    call get_time
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call elapsed_us_pair
    add [g_absorb_us],rax
    pop rbx
.abs_step_done:

    lea r14d,[r14d+ebx+1]
    mov [g_ring_end],r14d
    jmp .dec_lp

.dec_done:
    lea rdi,[ts_end]
    call get_time

    lea rdi,[m_gen_end]
    call kfd_print_str

    lea rdi,[ts_start]
    lea rsi,[ts_end]
    call elapsed_us_pair
    mov rcx,1000
    xor edx,edx
    div rcx                     ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64

    lea rdi,[m_stats_steps]
    call kfd_print_str
    mov rdi,[g_df_steps]
    call print_u64

    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[g_df_steps]
    test rcx,rcx
    jz .no_div1
    xor edx,edx
    div rcx
.no_div1:
    mov rdi,rax
    call print_u64

    lea rdi,[m_stats_vpass]
    call kfd_print_str
    mov rdi,[g_v4_passes]
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

    ; Print per-step breakdown (us/step)
    mov r13,[g_df_steps]
    test r13,r13
    jz .skip_brk
    lea rdi,[m_stats_brk]
    call kfd_print_str
    mov rax,[g_draft_us]
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64

    lea rdi,[m_stats_abs]
    call kfd_print_str
    mov rax,[g_absorb_us]
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64

    lea rdi,[m_stats_ver]
    call kfd_print_str
    mov rax,[g_verify_us]
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
%ifdef PROFILE_VERIFY
%macro PRINT_PROF_B 2
    lea rdi,[%1]
    call kfd_print_str
    mov rax,[g_prof_us + (%2)*8]
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64
%endmacro
    PRINT_PROF_B m_prof_hdr, 0
    PRINT_PROF_B m_prof_1,   1
    PRINT_PROF_B m_prof_2,   2
    PRINT_PROF_B m_prof_3,   3
    PRINT_PROF_B m_prof_4,   4
    PRINT_PROF_B m_prof_5,   5
    PRINT_PROF_B m_prof_6,   6
    PRINT_PROF_B m_prof_7,   7
    PRINT_PROF_B m_prof_8,   8
    PRINT_PROF_B m_prof_9,   9
    PRINT_PROF_B m_prof_10,  10
    PRINT_PROF_B m_prof_11,  11
    lea rdi,[m_nl]
    call kfd_print_str
%endif
.skip_brk:

    call kfd_fini
    xor edi,edi
    mov eax,231                 ; SYS_exit_group (cleanly terminates CPU drafter worker threads too!)
    syscall

.e_init:
    mov rdi,0xE100
    jmp fatal
.e_alloc:
    mov rdi,0xE101
    jmp fatal
.e_df_w:
    mov rdi,0xE102
    jmp fatal
.e_df_cb:
    mov rdi,0xE103
    jmp fatal
.e_cpu_df:
    mov rdi,0xE032
    jmp fatal
