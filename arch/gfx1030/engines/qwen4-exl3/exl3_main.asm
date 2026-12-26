; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/exl3_main.asm - End-to-End Pure-NASM Zero-Libc /dev/kfd
; Qwen4-35B-A3B-EXL3-4.36bpw-v3 + DFlash2 (B=8 GPU & CPU Drafting) Engine
; on RDNA4 (gfx1201)
;
; Usage:
;   ./build_exl3/qwen4_exl3_kfd [--draft gpu] [prompt] [max_tokens]
;   ./build_exl3/qwen4_exl3_kfd_cpu [--draft gpu|cpu] [prompt] [max_tokens]
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "exl3_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern exl3_load_models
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
extern g_lm_trellis
extern g_lm_suh
extern g_lm_svh
extern g_lm_w2bit

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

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
%ifdef EXL3_INT8
rel_exl3:       db 'qwen4-exl3-int8-4bpw/qwen4_exl3_int8.bin',0
%else
rel_exl3:       db 'qwen4-exl3-v3/qwen4_exl3_v3.bin',0
%endif
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
rel_df_w:       db 'qwen4-dflash2/dflash2_q8_0.bin',0
rel_df_cb:      db 'qwen4-dflash2/dflash2_codebooks.bin',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

%ifdef EXL3_INT8_B16
m_banner:       db '=== QWEN4-35B-A3B-EXL3-INT8-4BPW + 2xDFLASH2 (B=16) PURE-NASM RDNA2 (gfx1030) ENGINE ===',10,0
%elifdef EXL3_INT8
m_banner:       db '=== QWEN4-35B-A3B-EXL3-INT8-4BPW + DFLASH2 (B=8) PURE-NASM RDNA2 (gfx1030) ENGINE ===',10,0
%else
m_banner:       db '=== QWEN4-35B-A3B-EXL3-4.36BPW-V3 + DFLASH2 (B=8) PURE-NASM RDNA2 (gfx1030) ENGINE ===',10,0
%endif
m_df_loaded:    db '[DFlash2] Loaded Q8_0 weights (VRAM) + BF16 codebooks (host mmap).',10,0
m_draft_gpu:    db '[DFlash2] Drafter backend: GPU (gfx1030)',10,0
m_draft_cpu:    db '[DFlash2] Drafter backend: CPU (9995WX L3 VNNI df_cpu_draft_b8)',10,0
m_cpu_nolink:   db '[DFlash2] ERROR: --draft cpu selected, but CPU drafter object is not linked.',10
                db '          Build with: make -f Makefile_exl3 cpu',10,0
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
%ifdef EXL3_INT8_B16
m_stats_vpass:  db '  Verify B=16 passes: ',0
%else
m_stats_vpass:  db '  Verify B=8 passes: ',0
%endif
m_stats_brk:    db '  Breakdown (us/step): draft=',0
m_stats_abs:    db ' absorb=',0
m_stats_ver:    db ' verify=',0
m_fail:         db 'QWEN4-EXL3 FAIL code=0x',0
m_nl:           db 10,0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

; Non-EXL3 trunk kernels
INCBIN_K bk_gemv_q8,         "build_exl3/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,        "build_exl3/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,       "build_exl3/k_gemv_bf16.bin"
INCBIN_K bk_hc_norm,         "build_exl3/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,      "build_exl3/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,      "build_exl3/k_hc_combine.bin"
INCBIN_K bk_ple_gate,        "build_exl3/k_ple_gate.bin"
INCBIN_K bk_ple_conv,        "build_exl3/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,      "build_exl3/k_conv4_silu.bin"
INCBIN_K bk_delta128_f32,    "build_exl3/k_delta128_f32.bin"
INCBIN_K bk_qk_norm_rope,    "build_exl3/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,        "build_exl3/k_gqa_gate.bin"
INCBIN_K bk_moe_router,      "build_exl3/k_moe_router.bin"
INCBIN_K bk_swiglu,          "build_exl3/k_swiglu.bin"
INCBIN_K bk_scale_silu,      "build_exl3/k_scale_silu.bin"
INCBIN_K bk_init_hc,         "build_exl3/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,      "build_exl3/k_quant_q8_1.bin"
INCBIN_K bk_copy_f32,        "build_exl3/k_copy_f32.bin"
INCBIN_K bk_hc_comb_norm,    "build_exl3/k_hc_comb_norm.bin"
INCBIN_K bk_gemv_q8_b8,      "build_exl3/k_gemv_q8_b8.bin"
INCBIN_K bk_gemv_f32_b8,     "build_exl3/k_gemv_f32_b8.bin"
INCBIN_K bk_gemv_bf16_b8,    "build_exl3/k_gemv_bf16_b8.bin"
INCBIN_K bk_conv4_b8,        "build_exl3/k_conv4_silu_b8.bin"
INCBIN_K bk_delta128_b8_fast,"build_exl3/k_delta128_b8_fast.bin"
INCBIN_K bk_gdn_norm_f32,    "build_exl3/k_gdn_norm_gate_f32.bin"
INCBIN_K bk_gqa_gate_fast,   "build_exl3/k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b8_fast, "build_exl3/k_gemv_q8_b8_fast.bin"
INCBIN_K bk_gemv_q8_b8_k256, "build_exl3/k_gemv_q8_b8_k256.bin"
INCBIN_K bk_gemv_q8_b8_k8192,"build_exl3/k_gemv_q8_b8_k8192.bin"
INCBIN_K bk_ple_conv_b8,     "build_exl3/k_ple_conv_add_b8.bin"
INCBIN_K bk_gemv_bf16_b8_fast,"build_exl3/k_gemv_bf16_b8_fast.bin"
INCBIN_K bk_hc_up_mix_b8,    "build_exl3/k_hc_up_mix_b8.bin"
INCBIN_K bk_router_dedup_b8, "build_exl3/k_router_dedup_b8.bin"
INCBIN_K bk_moe_dedup_b1,    "build_exl3/k_moe_dedup_b1.bin"

; EXL3 kernels
INCBIN_K bk_exl3_had128,     "build_exl3/k_exl3_had128_suh.bin"
%ifdef EXL3_INT8_B16
INCBIN_K bk_exl3_k8_b8,      "build_exl3/k_exl3_i8_k4_b16.bin"
INCBIN_K bk_exl3_k4_b8,      "build_exl3/k_exl3_i8_k6_b16.bin"
INCBIN_K bk_exl3_moe_gu_k4,  "build_exl3/k_exl3_i8_moe_gu_k4_b16.bin"
INCBIN_K bk_exl3_moe_gu_k5,  "build_exl3/k_exl3_i8_moe_gu_k4_b16.bin"
INCBIN_K bk_exl3_moe_dn_k4,  "build_exl3/k_exl3_i8_moe_dn_k4_b16.bin"
INCBIN_K bk_exl3_moe_dn_k5,  "build_exl3/k_exl3_i8_moe_dn_k4_b16.bin"
INCBIN_K bk_reduce_split_u,  "build_exl3/k_reduce_split_u_b16.bin"
INCBIN_K bk_reduce_split_k,  "build_exl3/k_reduce_split_k_b16.bin"
INCBIN_K bk_router_dedup_b16,"build_exl3/k_router_dedup_b16.bin"
INCBIN_K bk_head_screen,     "build_exl3/k_head_screen_2bit_b8.bin"
INCBIN_K bk_head_pick,       "build_exl3/k_head_pick_toph.bin"
INCBIN_K bk_head_verify_k8,  "build_exl3/k_head_verify_rows_q4_0_b8.bin"
INCBIN_K bk_head_argmax_red, "build_exl3/k_head_argmax_reduce.bin"
%elifdef EXL3_INT8
INCBIN_K bk_exl3_k8_b8,      "build_exl3/k_exl3_i8_k4_b8.bin"
INCBIN_K bk_exl3_k4_b8,      "build_exl3/k_exl3_i8_k6_b8.bin"
INCBIN_K bk_exl3_moe_gu_k4,  "build_exl3/k_exl3_i8_moe_gu_k4_b8.bin"
INCBIN_K bk_exl3_moe_gu_k5,  "build_exl3/k_exl3_i8_moe_gu_k4_b8.bin"
INCBIN_K bk_exl3_moe_dn_k4,  "build_exl3/k_exl3_i8_moe_dn_k4_b8.bin"
INCBIN_K bk_exl3_moe_dn_k5,  "build_exl3/k_exl3_i8_moe_dn_k4_b8.bin"
INCBIN_K bk_reduce_split_u,  "build_exl3/k_reduce_split_u.bin"
INCBIN_K bk_reduce_split_k,  "build_exl3/k_reduce_split_k.bin"
INCBIN_K bk_head_screen,     "build_exl3/k_head_screen_2bit_b8.bin"
INCBIN_K bk_head_pick,       "build_exl3/k_head_pick_toph.bin"
INCBIN_K bk_head_verify_k8,  "build_exl3/k_head_verify_rows_q4_0_b8.bin"
INCBIN_K bk_head_argmax_red, "build_exl3/k_head_argmax_reduce.bin"
%else
INCBIN_K bk_exl3_k8_b8,      "build_exl3/k_exl3_k8_b8.bin"
INCBIN_K bk_exl3_k4_b8,      "build_exl3/k_exl3_k4_b8.bin"
INCBIN_K bk_exl3_moe_gu_k4,  "build_exl3/k_exl3_moe_gu_k4_b8.bin"
INCBIN_K bk_exl3_moe_gu_k5,  "build_exl3/k_exl3_moe_gu_k5_b8.bin"
INCBIN_K bk_exl3_moe_dn_k4,  "build_exl3/k_exl3_moe_dn_k4_b8.bin"
INCBIN_K bk_exl3_moe_dn_k5,  "build_exl3/k_exl3_moe_dn_k5_b8.bin"
INCBIN_K bk_reduce_split_u,  "build_exl3/k_reduce_split_u.bin"
INCBIN_K bk_reduce_split_k,  "build_exl3/k_reduce_split_k.bin"
INCBIN_K bk_head_screen,     "build_exl3/k_head_screen_2bit_b8.bin"
INCBIN_K bk_head_pick,       "build_exl3/k_head_pick_toph.bin"
INCBIN_K bk_head_verify_k8,  "build_exl3/k_head_verify_exl3_k8_b8.bin"
INCBIN_K bk_head_argmax_red, "build_exl3/k_head_argmax_reduce.bin"
%endif

; DFlash2 kernels
INCBIN_K bk_df_q8,           "build_exl3/k_df_quant_q8_1.bin"
INCBIN_K bk_df_swiglu,       "build_exl3/k_df_swiglu.bin"
INCBIN_K bk_df_rms,          "build_exl3/k_df_rmsnorm.bin"
INCBIN_K bk_df_conv,         "build_exl3/k_df_dyn_conv.bin"
INCBIN_K bk_df_qkr,          "build_exl3/k_df_qk_norm_rope.bin"
INCBIN_K bk_df_gqa,          "build_exl3/k_df_causal_gqa.bin"
INCBIN_K bk_df_gq8,          "build_exl3/k_df_gemv_q8_b8.bin"
INCBIN_K bk_df_gq4,          "build_exl3/k_df_gemv_q4_0_b8.bin"
INCBIN_K bk_df_topk1,        "build_exl3/k_df_topk16_s1.bin"
INCBIN_K bk_df_topk2,        "build_exl3/k_df_topk16_s2.bin"

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 512 KiB executable VRAM for all kernels
g_ka_ptr:       resq 1
g_state:        resq 1          ; 768 MiB Qwen4 trunk state + activations
g_df_weights:   resq 1          ; 272 MiB DFlash2 Q8_0 weights BO
g_df_state:     resq 1          ; 32 MiB DFlash2 KV ring + scratch + logits
g_df_taps:      resq 1          ; 512 KiB VRAM_PUBLIC tap buffer BO
g_df_codebooks: resq 1          ; 243 MiB host mmap of dflash2_codebooks.bin
g_df_gemv_slot: resq 1
g_exl3_dslot:   resq 1
g_cur_slot:     resd 1
%ifdef EXL3_INT8_B16
g_b8_slots:     resd 16
g_gdn_cur:      resq 1
g_conv_cur:     resq 1
g_ple_cur:      resq 1
g_b8_bases:     resq 16
%else
g_b8_slots:     resd 8
g_gdn_cur:      resq 1
g_conv_cur:     resq 1
g_ple_cur:      resq 1
g_b8_bases:     resq 8
%endif
g_max_tokens:   resq 1
g_draft_mode:   resd 1          ; 0 = GPU drafter, 1 = CPU drafter
g_pending_nacc: resd 1
g_pending_pos0: resd 1
g_ring_end:     resd 1
tok_hist:       resd Q4_MAX_SEQ
%ifdef EXL3_INT8_B16
df_blk_toks:    resd 16
df_blk_save:    resd 8
%else
df_blk_toks:    resd 8
%endif
g_mask_emb:     resb 8192
alignb 16
g_pvec:         resd 256
g_df_steps:     resq 1
g_v4_passes:    resq 1
g_draft_us:     resq 1
g_absorb_us:    resq 1
g_verify_us:    resq 1
ts_start:       resq 2
ts_end:         resq 2
ts_t0:          resq 2
ts_t1:          resq 2
path_exl3:      resb 512
path_s1:        resb 512
path_s2:        resb 512
path_df_w:      resb 512
path_df_cb:     resb 512
g_statbuf:      resb 144
dec_buf:        resb 32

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
    mov eax,231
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
; EXL3 Dense K=8 Matvec Helper (Had128+suh pre-rotate + k_exl3_k8_b8)
;   rdi = y_f32
;   rsi = trellis
;   rdx = suh_fp16
;   rcx = svh_fp16
;   r8  = x_f32 (stride K*4)
;   r9d = N (output cols, mult of 128)
;   eax = K (input rows, mult of 128)
;   r10d = y_stride_bytes
;   r11d = n_tok (1..8)
; ============================================================================
%ifdef EXL3_INT8
run_exl3_dense_k6:
    mov qword [g_exl3_dslot],KSLOT_EXL3_K4_B8
    jmp run_exl3_dense_common
%endif
run_exl3_dense_k8:
    mov qword [g_exl3_dslot],KSLOT_EXL3_K8_B8
run_exl3_dense_common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; y_f32
    mov r13,rsi                 ; trellis
    mov r14,rcx                 ; svh_fp16
    mov r15d,r9d                ; N
    push r8                     ; [rsp+32] = x_f32
    push rdx                    ; [rsp+24] = suh_fp16
    push rax                    ; [rsp+16] = K
    push r10                    ; [rsp+8]  = y_stride
    push r11                    ; [rsp+0]  = n_tok
    mov rbx,[g_state]

    ; Fused EXL3 K=8 matvec with on-the-fly H_128(x * suh) + adaptive Split-K (targets 64 WGs!)
    ;   n_blocks = N >> 7, k_blocks = K >> 7
    ;   split_k = min(k_blocks, max(1, 64 / n_blocks))
    mov ecx,r15d
    shr ecx,7                   ; ecx = n_blocks (4, 16, 32, 64)
    mov eax,256
    xor edx,edx
    div ecx                     ; eax = 256 / n_blocks (64, 16, 8, 4)
    test eax,eax
    jnz .sk_nz
    mov eax,1
.sk_nz:
    mov edx,[rsp+16]            ; K
    shr edx,7                   ; edx = k_blocks (4, 16, 32)
    cmp eax,edx
    jbe .sk_ok
    mov eax,edx                 ; cap split_k <= k_blocks
.sk_ok:
    mov r10d,eax                ; r10d = split_k (1, 2, 4, 16)
    mov eax,edx
    xor edx,edx
    div r10d                    ; eax = kb_per_split = k_blocks / split_k
    mov r11d,eax                ; r11d = kb_per_split

    mov ecx,r15d
    shr ecx,7                   ; n_blocks
    bsf edx,ecx                 ; edx = nb_shift (2, 4, 5, 6)
    dec ecx                     ; ecx = nb_mask  (3, 15, 31, 63)

    push r10                    ; [rsp+8] = split_k
    push rdx                    ; [rsp+0] = nb_shift

    ALLOC_KA r9
    cmp r10d,1
    je .sk_direct
    lea rax,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x00],rax           ; partials
    mov eax,r15d
    shl eax,2                   ; N * 4
    mov [r9+0x28],eax           ; y_stride = N * 4 (packed)
%ifdef EXL3_INT8_B16
    shl eax,4                   ; 16 * N * 4
%else
    shl eax,3                   ; 8 * N * 4
%endif
    mov [r9+0x3C],eax           ; split_out_stride
    jmp .sk_fill
.sk_direct:
    mov [r9+0x00],r12           ; y_f32 directly
    mov eax,[rsp+24]            ; orig y_stride ([rsp+8] + 16)
    mov [r9+0x28],eax
    mov dword [r9+0x3C],0
.sk_fill:
    mov [r9+0x08],r13           ; trellis
    mov rax,[rsp+48]            ; x_f32 ([rsp+32] + 16)
    mov [r9+0x10],rax
    mov [r9+0x18],r14           ; svh_fp16
    mov [r9+0x20],r15d          ; N
    mov eax,[rsp+32]            ; K ([rsp+16] + 16)
    mov [r9+0x24],eax
    mov eax,[rsp+16]            ; n_tok ([rsp+0] + 16)
    mov [r9+0x2C],eax
    mov [r9+0x30],ecx           ; nb_mask
    mov eax,[rsp+0]             ; nb_shift
    mov [r9+0x34],eax
    mov [r9+0x38],r11d          ; kb_per_split
    mov rax,[rsp+40]            ; suh_fp16 ([rsp+24] + 16)
    mov [r9+0x40],rax

    mov edx,r15d
    shl edx,1                   ; (N / 128) * 256
    imul edx,r10d               ; * split_k
    mov rdi,[g_code_vram]
    add rdi,[g_exl3_dslot]
    mov rsi,r9
    mov ecx,256
%ifdef EXL3_INT8_B16
    mov r8d,8192
%else
    mov r8d,4096
%endif
    mov r9d,1
    call kfd_enqueue

    pop rdx                     ; nb_shift
    pop r10                     ; split_k
    cmp r10d,1
    je .sk_done

    ; Reduce split_k partials -> y_f32 (stride y_stride)
    ALLOC_KA r9
    mov [r9+0x00],r12           ; out_f32
    lea rax,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x08],rax           ; in_partials
    mov [r9+0x10],r15d          ; N
    mov eax,[rsp+8]             ; y_stride
    mov [r9+0x14],eax
    mov [r9+0x18],r10d          ; split_k
    sub edx,2                   ; blk_shift = nb_shift - 2 = log2(N / 512)
    mov [r9+0x1C],edx
    mov edx,[rsp+0]             ; n_tok
    imul edx,r15d               ; n_tok * N
    shr edx,2                   ; grid_x = n_tok * (N / 512) * 128
    mov rdi,[g_code_vram]
    add rdi,KSLOT_REDUCE_SPLIT_K
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.sk_done:

    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; enq_exl3_k8_split (B=8):
;   rdi=partials_ptr, rsi=trellis, rdx=suh, rcx=svh, r8=x_f32,
;   r9d=N, eax=K, r10d=split_k, r11d=barrier
%ifdef EXL3_INT8
enq_exl3_k6_split:
    mov qword [g_exl3_dslot],KSLOT_EXL3_K4_B8
    jmp enq_exl3_split_common
%endif
enq_exl3_k8_split:
    mov qword [g_exl3_dslot],KSLOT_EXL3_K8_B8
enq_exl3_split_common:
    push rbx
    push r12
    mov r12d,r11d               ; barrier
    ALLOC_KA rbx
    mov [rbx+0x00],rdi          ; partials
    mov [rbx+0x08],rsi          ; trellis
    mov [rbx+0x10],r8           ; x_f32
    mov [rbx+0x18],rcx          ; svh
    mov [rbx+0x20],r9d          ; N
    mov [rbx+0x24],eax          ; K
    mov ecx,r9d
    shl ecx,2                   ; N * 4
    mov [rbx+0x28],ecx          ; y_stride (packed)
%ifdef EXL3_INT8_B16
    mov dword [rbx+0x2C],15     ; n_tok = 15 (1 anchor + 7 + 7 cascaded DFlash2)
    shl ecx,4                   ; 16 * N * 4
%else
    mov dword [rbx+0x2C],8      ; n_tok = 8
    shl ecx,3                   ; 8 * N * 4
%endif
    mov [rbx+0x3C],ecx          ; split_out_stride
    mov [rbx+0x40],rdx          ; suh
    mov ecx,r9d
    shr ecx,7                   ; n_blocks
    bsf edx,ecx                 ; nb_shift
    dec ecx                     ; nb_mask
    mov [rbx+0x30],ecx
    mov [rbx+0x34],edx
    shr eax,7                   ; k_blocks
    xor edx,edx
    div r10d                    ; kb_per_split = k_blocks / split_k
    mov [rbx+0x38],eax
    mov edx,r9d
    shl edx,1                   ; (N/128) * 256
    imul edx,r10d               ; * split_k
    mov rdi,[g_code_vram]
    add rdi,[g_exl3_dslot]
    mov rsi,rbx
    mov ecx,256
%ifdef EXL3_INT8_B16
    mov r8d,8192
%else
    mov r8d,4096
%endif
    mov r9d,r12d                ; barrier
    call kfd_enqueue
    pop r12
    pop rbx
    ret

; enq_exl3_red_split (B=8):
;   rdi=out_f32, rsi=partials_ptr, edx=N, ecx=y_stride, r8d=split_k, r9d=barrier
enq_exl3_red_split:
    push rbx
    push r12
    mov r12d,r9d                ; barrier
    ALLOC_KA rbx
    mov [rbx+0x00],rdi
    mov [rbx+0x08],rsi
    mov [rbx+0x10],edx          ; N
    mov [rbx+0x14],ecx          ; y_stride
    mov [rbx+0x18],r8d          ; split_k
    mov eax,edx
    shr eax,9                   ; N / 512
    bsf eax,eax                 ; blk_shift
    mov [rbx+0x1C],eax
%ifdef EXL3_INT8_B16
    imul edx,edx,15             ; grid_x = 15 * (N / 512) * 128 = 15 * N / 4
    shr edx,2
%else
    shl edx,1                   ; grid_x = 8 * (N / 512) * 128 = N * 2
%endif
    mov rdi,[g_code_vram]
    add rdi,KSLOT_REDUCE_SPLIT_K
    mov rsi,rbx
    mov ecx,128
    xor r8d,r8d
    mov r9d,r12d                ; barrier
    call kfd_enqueue
    pop r12
    pop rbx
    ret

; ============================================================================
; Non-EXL3 Trunk Helper Dispatches
; ============================================================================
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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_NORM, (15*4*256), 256, 1024, 1
%else
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
%endif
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

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_HC_LO_INJ + 8*2048]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8 + 8*10240]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    xor r9d,r9d                 ; barrier=0 (overlaps with tok 0..7!)
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b8
%endif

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

%ifdef EXL3_INT8_B16
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR + 8*8192]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8 + 8*2560]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+ACT_HC_LO_INJ + 8*2048]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_XN + 8*32768]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_UP_MIX_B8, (64*1024), 1024, 3328, 0
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; run_lm_head_exl3(edi = n_tok in 1..8)
;   2-bit head_screen (135.1 MB) -> top-256 picker -> exact EXL3 K=8 verify!
;   Writes argmax[0..n_tok-1] to g_arena + KSLOT_HOST_ARGMAX!
; ============================================================================
run_lm_head_exl3:
    push rbx
    push r12
    mov r12d,edi                ; n_tok
    mov rbx,[g_state]

    ; Stage 1: 2-bit head_screen over ACT_CUR_Q8 -> ACT_ARGMAX_VAL/IDX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 1

%ifdef EXL3_INT8_B16
    cmp r12d,8
    jbe .lm_screen_done
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + 8*1940*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + 8*1940*4]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8 + 8*2560]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 0
.lm_screen_done:
%endif

%ifdef EXL3_INT8
    ; Stage 2: Pick global top-128 candidate rows per token -> ACT_HEAD_CAND_ROWS
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HEAD_CANDS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_HEAD_CAND_ROWS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],128
    mov edx,r12d
    shl edx,6                   ; n_tok * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_PICK_TOPH
    mov rsi,r9
    mov ecx,64
    mov r8d,8704
    mov r9d,1
    call kfd_enqueue

    ; Stage 3: Exact Q4_0 candidate-row verify on top-128 rows -> KSLOT_HOST_ARGMAX
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_HEAD_CAND_ROWS]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],128
    mov dword [r9+0x2C],2560
    mov edx,r12d
    shl edx,6                   ; n_tok * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_VERIFY_EXL3
    mov rsi,r9
    mov ecx,64
    mov r8d,2048
    mov r9d,1
    call kfd_enqueue

    pop r12
    pop rbx
    ret
%else
    ; Stage 2a: Pre-rotate ACT_CUR with lm_head.suh -> ACT_EXL3_XH (overlaps with Stage 1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXL3_XH]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_suh]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],(Q4_N_EMBD * 4)
    mov edx,r12d
    shl edx,11                  ; n_tok * 2048
    mov rdi,[g_code_vram]
    add rdi,KSLOT_EXL3_HAD128_SUH
    mov rsi,r9
    mov ecx,128
    xor r8d,r8d
    xor r9d,r9d                 ; barrier=0 (overlaps with Stage 1!)
    call kfd_enqueue

    ; Stage 2b: Pick global top-32 chunks per token -> ACT_HEAD_CANDS
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HEAD_CANDS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_HEAD_CAND_ROWS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],32
    mov edx,r12d
    shl edx,6                   ; n_tok * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_PICK_TOPH
    mov rsi,r9
    mov ecx,64
    mov r8d,8704
    mov r9d,1
    call kfd_enqueue

    ; Stage 3: Parallel exact EXL3 K=8 verify on n_tok * 32 WGs -> ACT_ARGMAX_VAL/IDX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HEAD_CANDS]
    mov [r9+0x10],rdx
    mov rdx,[g_lm_trellis]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_EXL3_XH]
    mov [r9+0x20],rdx
    mov rdx,[g_lm_svh]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],5       ; H_shift = log2(32) = 5
    mov eax,r12d
    shl eax,5                   ; total_wgs = n_tok * 32
    mov [r9+0x34],eax
    mov edx,r12d
    shl edx,13                  ; n_tok * 32 * 256
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_VERIFY_EXL3
    mov rsi,r9
    mov ecx,256
%ifdef EXL3_INT8_B16
    mov r8d,8192
%else
    mov r8d,4096
%endif
    mov r9d,1
    call kfd_enqueue

    ; Stage 4: 8-WG (32-lane) argmax reduce -> KSLOT_HOST_ARGMAX[0..n_tok-1]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],32      ; H = 32
    mov [r9+0x1C],r12d          ; n_tok
    mov edx,r12d
    shl edx,5                   ; n_tok * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_ARGMAX_RED
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
%endif

    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id (B=1 prefill)
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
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
    mov rdi,[r15+Exl3Layer.hc_attn_norm]
    mov rsi,[r15+Exl3Layer.hc_attn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; --- DFlash2 Tap Capture at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .pf_no_tap
    test eax,3
    jnz .pf_no_tap
    shr eax,2
    shl rax,13
    mov ecx,r13d
    and ecx,7
    imul rcx,rcx,40960
    add rcx,rax
    add rcx,[g_df_taps]
    ALLOC_KA r9
    mov [r9+0x00],rcx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
.pf_no_tap:

    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet (EXL3 K=8) ===
    ; in_proj_qkv: [2048 -> 8192] -> ACT_QKVZ
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,49152
    mov r11d,1
    call run_exl3_dense_k8

    ; in_proj_z: [2048 -> 4096] -> ACT_QKVZ + 32768
    lea rdi,[rbx+ACT_QKVZ+32768]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,4096
    mov eax,Q4_N_EMBD
    mov r10d,49152
    mov r11d,1
    call run_exl3_dense_k8

    ; ssm_beta_alpha (Q8_0 [64, 2048])
    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Exl3Layer.mix_aux0]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q8

    mov eax,[r15+Exl3Layer.state_idx]
    imul rax,rax,0x18000
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,21
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_GDN_OUT]   ; F32 output!
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx
    mov rdx,[r15+Exl3Layer.mix_aux4]
    mov [r9+0x38],rdx
    ENQ KSLOT_DELTA128, (32*128), 128, 2048, 1

    ; out_proj: EXL3 K=8 [4096 -> 2048]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+ACT_GDN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_SSM_VAL_DIM
    mov r10d,8192
    mov r11d,1
    call run_exl3_dense_k8
    jmp .after_mixer

.do_full_attn:
    ; q_proj: EXL3 K=8 [2048 -> 8192]
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,32768
    mov r11d,1
    call run_exl3_dense_k8

    ; k_proj: EXL3 K=8 (or EXL3-INT8 K=6) [2048 -> 512]
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
%ifdef EXL3_INT8
    call run_exl3_dense_k6
%else
    call run_exl3_dense_k8
%endif

    ; v_proj: EXL3 K=8 (or EXL3-INT8 K=6) [2048 -> 512]
    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Exl3Layer.mix_v_trellis]
    mov rdx,[r15+Exl3Layer.mix_v_suh]
    mov rcx,[r15+Exl3Layer.mix_v_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
%ifdef EXL3_INT8
    call run_exl3_dense_k6
%else
    call run_exl3_dense_k8
%endif

    mov eax,[r15+Exl3Layer.state_idx]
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
    mov rdx,[r15+Exl3Layer.mix_aux0]
    mov [r9+0x38],rdx
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    mov eax,[r15+Exl3Layer.state_idx]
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

    ; o_proj: EXL3 K=8 (or EXL3-INT8 K=6) [4096 -> 2048]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+ACT_ATTN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,4096
    mov r10d,8192
    mov r11d,1
%ifdef EXL3_INT8
    call run_exl3_dense_k6
%else
    call run_exl3_dense_k8
%endif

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

    mov rdi,[r15+Exl3Layer.hc_ffn_norm]
    mov rsi,[r15+Exl3Layer.hc_ffn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix

    ; Router (BF16) + Shared Expert Gate (F32)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Shared Expert gate & up (EXL3 K=8)
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Exl3Layer.shexp_g_trellis]
    mov rdx,[r15+Exl3Layer.shexp_g_suh]
    mov rcx,[r15+Exl3Layer.shexp_g_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call run_exl3_dense_k8

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Exl3Layer.shexp_u_trellis]
    mov rdx,[r15+Exl3Layer.shexp_u_suh]
    mov rcx,[r15+Exl3Layer.shexp_u_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call run_exl3_dense_k8

    ; SwiGLU(shexp_g, shexp_u) -> F32 ACT_SHEXP_G (out_q8 = 0!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    mov qword [r9+0x20],0
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 1

    ; Shared Expert down (EXL3 K=8 [512 -> 2048])
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Exl3Layer.shexp_d_trellis]
    mov rdx,[r15+Exl3Layer.shexp_d_suh]
    mov rcx,[r15+Exl3Layer.shexp_d_svh]
    lea r8,[rbx+ACT_SHEXP_G]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_N_FF_SHEXP
    mov r10d,8192
    mov r11d,1
    call run_exl3_dense_k8

    ; MoE Router top-8 + B=1 dedup -> ACT_UNIQ_*
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    ENQ KSLOT_MOE_DEDUP_B8, 32, 32, 0, 1

    ; EXL3 MoE Gate+Up+SwiGLU (K=4 or K=5)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_g_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_u_trellis]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_g_suh]
    mov [r9+0x18],rdx
    mov rdx,[r15+Exl3Layer.exp_g_svh]
    mov [r9+0x20],rdx
    mov rdx,[r15+Exl3Layer.exp_u_suh]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.exp_u_svh]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x40],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x48],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x50],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x58],eax
    mov dword [r9+0x5C],Q4_N_EMBD
    mov rdi,[g_code_vram]
    cmp dword [r15+Exl3Layer.moe_bits],5
    je .pf_gu_k5
    add rdi,KSLOT_EXL3_MOE_GU_K4_B8
    jmp .pf_gu_go
.pf_gu_k5:
    add rdi,KSLOT_EXL3_MOE_GU_K5_B8
.pf_gu_go:
    mov rsi,r9
    mov edx,(64*4*256)
    mov ecx,256
    mov r8d,4096
    mov r9d,1
    call kfd_enqueue

    ; EXL3 MoE Down-Reduce (K=4 or K=5, n_tok=1, Split-U S=8 -> 128 WGs!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_d_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_d_suh]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_d_svh]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x40],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],1
    mov dword [r9+0x50],8       ; split_u = 8
    mov rdi,[g_code_vram]
    cmp dword [r15+Exl3Layer.moe_bits],5
    je .pf_dn_k5
    add rdi,KSLOT_EXL3_MOE_DN_K4_B8
    jmp .pf_dn_go
.pf_dn_k5:
    add rdi,KSLOT_EXL3_MOE_DN_K5_B8
.pf_dn_go:
    mov rsi,r9
    mov edx,(16*8*256)
    mov ecx,256
    mov r8d,4096
    mov r9d,1
    call kfd_enqueue

    ; Reduce Split-U partials -> ACT_MOE_OUT (n_tok=1)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],8
    mov dword [r9+0x14],1
    ENQ KSLOT_REDUCE_SPLIT_U, (1*2*256), 256, 0, 1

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

    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix

    mov edi,1
    call run_lm_head_exl3

    call kfd_sync
    test rax,rax
    js .pf_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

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
; True single-read B=8 EXL3 verify pass (1x kfd_sync per 8-token verify!)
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
%ifdef EXL3_INT8_B16
    cmp r14d,15
%else
    cmp r14d,8
%endif
    jb .b8_emb

    ; Allocate candidate checkpoint slots in the ring (16 for B=16 in 17-slot ring; 8 for B=8 in 9-slot ring)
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
%ifdef EXL3_INT8_B16
    cmp r8d,16
%else
    cmp r8d,8
%endif
    jb .init_slots_b8

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
%ifdef EXL3_INT8_B16
    ENQ KSLOT_INIT_HC, (15*Q4_N_EMBD), 256, 0, 2
%else
    ENQ KSLOT_INIT_HC, (8*Q4_N_EMBD), 256, 0, 2
%endif

    xor r14d,r14d
    lea r15,[g_layers]

.b8_layer_lp:
    cmp r14d,1
    jne .b8_skip_ple

    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov [r9+0x08],rdx
%ifdef EXL3_INT8_B16
    mov dword [r9+0x10],(15 * Q4_N_EMBD)
    ENQ KSLOT_COPY_F32, ((15 * Q4_N_EMBD) / 4), 256, 0, 1
%else
    mov dword [r9+0x10],(8 * Q4_N_EMBD)
    ENQ KSLOT_COPY_F32, ((8 * Q4_N_EMBD) / 4), 256, 0, 1
%endif

    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call run_gemv_bf16_b8

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_PLE_KEY + 8*32768]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB + 8*8192]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,32768
    mov r10d,8192
    call run_gemv_bf16_b8
%endif

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call run_gemv_bf16_b8

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_PLE_VAL + 8*8192]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB + 8*8192]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call run_gemv_bf16_b8
%endif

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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_NORM, (15*4*256), 256, 1024, 1
%else
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
%endif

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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_NORM, (15*4*256), 256, 1024, 0
%else
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 0
%endif

%assign _t 0
%ifdef EXL3_INT8_B16
%define _VER_NTOK 15
%else
%define _VER_NTOK 8
%endif
%rep _VER_NTOK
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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_NORM, (15*4*256), 256, 1024, 1
%else
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
%endif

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

%ifdef EXL3_INT8_B16
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + 8*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + 8*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + 8*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b8_bases + 7*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + (8 + _t)*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x30 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV_ADD_B8, Q4_HC_DIM, 256, 0, 1
%endif

.b8_skip_ple:
    mov rdi,[r15+Exl3Layer.hc_attn_norm]
    mov rsi,[r15+Exl3Layer.hc_attn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_attn_up]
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
    shr eax,2
    shl rax,13
    add rax,[g_df_taps]
    push rax
%assign _t 0
%ifdef EXL3_INT8_B16
%define _VER_NTOK 15
%else
%define _VER_NTOK 8
%endif
%rep _VER_NTOK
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

    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .b8_full_attn

    ; === Gated DeltaNet (B = 8, EXL3 K=8, overlapped qkv + z + beta_alpha!) ===
    lea rdi,[rbx+ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,2
    mov r11d,1
    call enq_exl3_k8_split

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x100000]
%else
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x80000]
%endif
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,4096
    mov eax,Q4_N_EMBD
    mov r10d,4
    xor r11d,r11d               ; barrier=0 (overlaps with qkv!)
    call enq_exl3_k8_split

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Exl3Layer.mix_aux0]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; barrier=0 (overlaps with qkv+z!)
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b8

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_BA + 8*256]
    mov rsi,[r15+Exl3Layer.mix_aux0]
    lea rdx,[rbx+ACT_CUR_Q8 + 8*2560]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b8
%endif

    lea rdi,[rbx+ACT_QKVZ]
    lea rsi,[rbx+ACT_MOE_PARTIALS]
    mov edx,8192
    mov ecx,49152
    mov r8d,2
    mov r9d,1
    call enq_exl3_red_split

    lea rdi,[rbx+ACT_QKVZ+32768]
%ifdef EXL3_INT8_B16
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x100000]
%else
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x80000]
%endif
    mov edx,4096
    mov ecx,49152
    mov r8d,4
    xor r9d,r9d                 ; barrier=0 (overlaps with qkv reduce!)
    call enq_exl3_red_split

    mov eax,[r15+Exl3Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x18],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    push rax
    ENQ KSLOT_CONV4_SILU_B8, Q4_SSM_CONV_DIM, 256, 0, 1
    pop rax

%ifdef EXL3_INT8_B16
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV + 8*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ + 8*49152]
    mov [r9+0x08],rdx
    mov rdx,[g_b8_bases + 7*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x18],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + (8 + _t)*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_CONV4_SILU_B8, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_GDN_OUT]   ; F32 output!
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
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx
    mov rdx,[r15+Exl3Layer.mix_aux4]
    mov [r9+0x38],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    push rax
    push r9
    ENQ KSLOT_DELTA128_B8_FAST, (256*32), 32, 0, 1
%ifdef EXL3_INT8_B16
    mov rax,[rsp+8]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_GDN_OUT + 8*16384]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV + 8*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768 + 8*49152]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA + 8*256]
    mov [r9+0x18],rdx
    mov rdx,[g_b8_bases + 7*8]
    add rdx,rax
    mov [r9+0x20],rdx
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx
    mov rdx,[r15+Exl3Layer.mix_aux4]
    mov [r9+0x38],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + (8 + _t)*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_DELTA128_B8_FAST, (256*32), 32, 0, 1
    pop r9
    add rsp,8
    ENQ KSLOT_GDN_NORM_GATE_Q8, (15*32*32), 32, 0, 1
%else
    pop r9
    add rsp,8
    ENQ KSLOT_GDN_NORM_GATE_Q8, (256*32), 32, 0, 1
%endif

    ; out_proj: EXL3 K=8 [4096 -> 2048]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+ACT_GDN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_SSM_VAL_DIM
    mov r10d,8192
%ifdef EXL3_INT8_B16
    mov r11d,15
%else
    mov r11d,8
%endif
    call run_exl3_dense_k8
    jmp .b8_after_mixer

.b8_full_attn:
    ; q_proj, k_proj, v_proj (EXL3 K=8, ALL 3 overlapped!)
    lea rdi,[rbx+ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,2
    mov r11d,1
    call enq_exl3_k8_split

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x100000]
%else
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x80000]
%endif
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d
%ifdef EXL3_INT8
    call enq_exl3_k6_split
%else
    call enq_exl3_k8_split
%endif

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x180000]
%else
    lea rdi,[rbx+ACT_MOE_PARTIALS+0xC0000]
%endif
    mov rsi,[r15+Exl3Layer.mix_v_trellis]
    mov rdx,[r15+Exl3Layer.mix_v_suh]
    mov rcx,[r15+Exl3Layer.mix_v_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d
%ifdef EXL3_INT8
    call enq_exl3_k6_split
%else
    call enq_exl3_k8_split
%endif

    lea rdi,[rbx+ACT_ATTN_QFULL]
    lea rsi,[rbx+ACT_MOE_PARTIALS]
    mov edx,8192
    mov ecx,32768
    mov r8d,2
    mov r9d,1
    call enq_exl3_red_split

    lea rdi,[rbx+ACT_ATTN_K]
%ifdef EXL3_INT8_B16
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x100000]
%else
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x80000]
%endif
    mov edx,512
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d
    call enq_exl3_red_split

    lea rdi,[rbx+ACT_ATTN_V]
%ifdef EXL3_INT8_B16
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x180000]
%else
    lea rsi,[rbx+ACT_MOE_PARTIALS+0xC0000]
%endif
    mov edx,512
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d
    call enq_exl3_red_split

    mov eax,[r15+Exl3Layer.state_idx]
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
    mov rdx,[r15+Exl3Layer.mix_aux0]
    mov [r9+0x38],rdx
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef EXL3_INT8_B16
    ENQ KSLOT_QK_NORM_ROPE, (15*32*256), 256, 1024, 1
%else
    ENQ KSLOT_QK_NORM_ROPE, (8*32*256), 256, 1024, 1
%endif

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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_GQA_GATE_FAST, (15*16*32), 32, 0, 1
%else
    ENQ KSLOT_GQA_GATE_FAST, (8*16*32), 32, 0, 1
%endif
    add rsp,16

    ; o_proj: EXL3 K=8 (or EXL3-INT8 K=6) [4096 -> 2048]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+ACT_ATTN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,4096
    mov r10d,8192
%ifdef EXL3_INT8_B16
    mov r11d,15
%else
    mov r11d,8
%endif
%ifdef EXL3_INT8
    call run_exl3_dense_k6
%else
    call run_exl3_dense_k8
%endif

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
    mov rdx,[r15+Exl3Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_COMB_NORM, (15*4*256), 256, 1024, 1
%else
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1
%endif

    mov rsi,[r15+Exl3Layer.hc_ffn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b8_after_norm

    ; Router (BF16) + Shared Expert Gate (F32)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b8

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_ROUTER_LOGITS + 8*1024]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR + 8*8192]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b8
%endif

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b8

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_SHEXP_GATE + 8*16]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR + 8*8192]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b8
%endif

    ; Fused 1-WG MoE Router + 32-Wide Dedup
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
%ifdef EXL3_INT8_B16
    mov dword [r9+0x30],15
    mov dword [r9+0x34],0
    ENQ KSLOT_ROUTER_DEDUP_B16, 256, 256, 512, 1
%else
    ENQ KSLOT_ROUTER_DEDUP_B8, 256, 256, 256, 1
%endif

    ; Shared Expert gate & up (EXL3 K=8, overlapped with router_dedup + each other!)
    lea rdi,[rbx+ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.shexp_g_trellis]
    mov rdx,[r15+Exl3Layer.shexp_g_suh]
    mov rcx,[r15+Exl3Layer.shexp_g_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d               ; overlaps with router_dedup!
    call enq_exl3_k8_split

%ifdef EXL3_INT8_B16
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x80000]
%else
    lea rdi,[rbx+ACT_MOE_PARTIALS+0x40000]
%endif
    mov rsi,[r15+Exl3Layer.shexp_u_trellis]
    mov rdx,[r15+Exl3Layer.shexp_u_suh]
    mov rcx,[r15+Exl3Layer.shexp_u_svh]
    lea r8,[rbx+ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d               ; overlaps with router_dedup + shexp_g!
    call enq_exl3_k8_split

    lea rdi,[rbx+ACT_SHEXP_G]
    lea rsi,[rbx+ACT_MOE_PARTIALS]
    mov edx,Q4_N_FF_SHEXP
    mov ecx,2048
    mov r8d,16
    mov r9d,1
    call enq_exl3_red_split

    lea rdi,[rbx+ACT_SHEXP_U]
%ifdef EXL3_INT8_B16
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x80000]
%else
    lea rsi,[rbx+ACT_MOE_PARTIALS+0x40000]
%endif
    mov edx,Q4_N_FF_SHEXP
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d                 ; overlaps with shexp_g reduce!
    call enq_exl3_red_split

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
%ifdef EXL3_INT8_B16
    mov dword [r9+0x18],(15 * Q4_N_FF_SHEXP)
    mov qword [r9+0x20],0
    ENQ KSLOT_SWIGLU, (15 * Q4_N_FF_SHEXP), 256, 0, 1
%else
    mov dword [r9+0x18],(8 * Q4_N_FF_SHEXP)
    mov qword [r9+0x20],0
    ENQ KSLOT_SWIGLU, (8 * Q4_N_FF_SHEXP), 256, 0, 1
%endif

    ; shexp_down (overlapped with moe_gu!)
    lea rdi,[rbx+ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.shexp_d_trellis]
    mov rdx,[r15+Exl3Layer.shexp_d_suh]
    mov rcx,[r15+Exl3Layer.shexp_d_svh]
    lea r8,[rbx+ACT_SHEXP_G]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_N_FF_SHEXP
    mov r10d,4
    mov r11d,1
    call enq_exl3_k8_split

    ; EXL3 MoE Gate+Up+SwiGLU (K=4 or K=5, B=8 single-read, overlaps with shexp_down!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_g_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_u_trellis]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_g_suh]
    mov [r9+0x18],rdx
    mov rdx,[r15+Exl3Layer.exp_g_svh]
    mov [r9+0x20],rdx
    mov rdx,[r15+Exl3Layer.exp_u_suh]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.exp_u_svh]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x40],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x48],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x50],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x58],eax
    mov dword [r9+0x5C],Q4_N_EMBD
    mov rdi,[g_code_vram]
    cmp dword [r15+Exl3Layer.moe_bits],5
    je .b8_gu_k5
    add rdi,KSLOT_EXL3_MOE_GU_K4_B8
    jmp .b8_gu_go
.b8_gu_k5:
    add rdi,KSLOT_EXL3_MOE_GU_K5_B8
.b8_gu_go:
    mov rsi,r9
%ifdef EXL3_INT8_B16
    mov edx,(128*4*256)
    mov ecx,256
    mov r8d,8192
%else
    mov edx,(64*4*256)
    mov ecx,256
    mov r8d,4096
%endif
    xor r9d,r9d                 ; overlaps with shexp_down!
    call kfd_enqueue

    ; Reduce shexp_down partials -> ACT_SHEXP_OUT (barrier=1 waits for shexp_d + moe_gu!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    lea rsi,[rbx+ACT_MOE_PARTIALS]
    mov edx,Q4_N_EMBD
    mov ecx,8192
    mov r8d,4
    mov r9d,1
    call enq_exl3_red_split

    ; EXL3 MoE Down-Reduce (K=4 or K=5, Split-U S=16 -> 256 WGs!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_d_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_d_suh]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_d_svh]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x40],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x48],eax
%ifdef EXL3_INT8_B16
    mov dword [r9+0x4C],15
%else
    mov dword [r9+0x4C],8
%endif
    mov dword [r9+0x50],16      ; split_u = 16
    mov rdi,[g_code_vram]
    cmp dword [r15+Exl3Layer.moe_bits],5
    je .b8_dn_k5
    add rdi,KSLOT_EXL3_MOE_DN_K4_B8
    jmp .b8_dn_go
.b8_dn_k5:
    add rdi,KSLOT_EXL3_MOE_DN_K5_B8
.b8_dn_go:
    mov rsi,r9
    mov edx,(16*16*256)
    mov ecx,256
%ifdef EXL3_INT8_B16
    mov r8d,8192
%else
    mov r8d,4096
%endif
    mov r9d,1
    call kfd_enqueue

    ; Reduce Split-U partials -> ACT_MOE_OUT
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],16
%ifdef EXL3_INT8_B16
    mov dword [r9+0x14],15
    ENQ KSLOT_REDUCE_SPLIT_U, (15*2*256), 256, 0, 1
%else
    mov dword [r9+0x14],8
    ENQ KSLOT_REDUCE_SPLIT_U, (8*2*256), 256, 0, 1
%endif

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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_COMBINE, (15*Q4_HC_DIM), 256, 0, 1
%else
    ENQ KSLOT_HC_COMBINE, (8*Q4_HC_DIM), 256, 0, 1
%endif
    jmp .b8_layer_next

.b8_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b8_next_norm_ok
    mov rax,[r15 + Exl3Layer_size + Exl3Layer.hc_attn_norm]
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
%ifdef EXL3_INT8_B16
    ENQ KSLOT_HC_COMB_NORM, (15*4*256), 256, 1024, 1
%else
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1
%endif

.b8_layer_next:
    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b8_layer_lp

    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b8_after_norm

    ; 2-bit head_screen + exact candidate verify for all tokens!
%ifdef EXL3_INT8_B16
    mov edi,15
%else
    mov edi,8
%endif
    call run_lm_head_exl3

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
; DFlash2 Engine Functions (identical to qwen4-dflash2/dflash2_main.asm!)
; ============================================================================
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

df_absorb_n:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov [r9+0x00],rdx
    mov rdx,[g_df_taps]
    mov [r9+0x08],rdx
    mov eax,r13d
    imul eax,eax,10240
    mov [r9+0x10],eax
    mov edx,eax
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QUANT_Q8
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+DF_ST_TH]
    mov rsi,[r14+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call enq_df_gemv_b8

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
    mov [r9+0x38],r12d
    mov dword [r9+0x3C],1
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,r13d
    shl edx,8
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

df_draft_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
    mov [df_blk_toks + 0],r12d
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    mov edi,r12d
    lea rsi,[rbx+DF_ST_H]
    call qwen4_embed_token

    mov ecx,1
.cp_mask:
    mov rax,rcx
    shl rax,13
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

    mov eax,r13d
    sub eax,2048
    jns .rb_ok
    xor eax,eax
.rb_ok:
    push rax

    xor r15d,r15d
.df_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14
    push rax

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

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x10]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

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
    mov eax,[rsp+8]
    mov [r9+0x38],eax
    mov [r9+0x3C],r13d
    ENQ DF_KSLOT_CAUSAL_GQA, (8*16*128), 128, 16, 1

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_ATTN_OUT]
    mov rsi,[rax+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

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

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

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

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DOWN]
    mov rsi,[rax+0x70]
    add rsi,r14
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call enq_df_gemv_b8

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

    pop rax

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

    lea rdi,[rbx+DF_ST_HP]
    mov rsi,[r14+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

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

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_LOGITS + (Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],0
    ENQ DF_KSLOT_TOPK16_S1, (7 * 64 * 256), 256, 6144, 1

    mov rax,[g_arena]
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

    mov r8,[g_df_codebooks]
    mov r9,r8
    add r9,DF_CB_STRIDE_BYTES
    mov r10,[g_arena]
    lea r11,[r10+HOST_DF_TOPK_IDX]
    add r10,HOST_DF_TOPK_VAL

    xor r15d,r15d
.sel_slot:
    mov eax,r12d
    shl rax,9
    lea rsi,[r8+rax]
    lea rdx,[r15+1]
    shl rdx,10
    lea rdx,[rbx+DF_ST_HP+rdx]
    lea rdi,[g_pvec]
    xor ecx,ecx
    pxor xmm5,xmm5
.pvec_lp:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    movups xmm2,[rdx+rcx*4]
    mulps xmm1,xmm2
    movaps [rdi+rcx*4],xmm1
    add ecx,4
    cmp ecx,256
    jb .pvec_lp

    mov eax,0xF1000000
    movd xmm6,eax
    xor r14d,r14d
    xor r13d,r13d
.cand_lp:
    mov eax,r15d
    shl eax,4
    add eax,r13d
    mov edx,[r11+rax*4]
    movss xmm4,[r10+rax*4]

    mov rax,rdx
    shl rax,9
    lea rsi,[r9+rax]
    lea rdi,[g_pvec]
    pxor xmm3,xmm3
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

    movhlps xmm0,xmm3
    addps xmm3,xmm0
    movaps xmm0,xmm3
    shufps xmm0,xmm0,1
    addss xmm3,xmm0
    addss xmm3,xmm4

    ucomiss xmm3,xmm6
    jbe .not_best
    movss xmm6,xmm3
    mov r14d,edx
.not_best:
    inc r13d
    cmp r13d,16
    jb .cand_lp

    mov [df_blk_toks + 4 + r15*4],r14d
    mov r12d,r14d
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

    lea r12,[def_prompt]
    mov qword [g_max_tokens],80
    mov dword [g_draft_mode],0
    xor ebx,ebx
    mov r13,[rsp]
    mov r14d,1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]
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
    mov eax,231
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
    mov eax,231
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

    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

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

    ; Non-EXL3 trunk kernels
    LOAD_K KSLOT_GEMV_Q8,         bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,        bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,       bk_gemv_bf16
    LOAD_K KSLOT_HC_NORM,         bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,      bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,      bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,        bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD,    bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,      bk_conv4_silu
    LOAD_K KSLOT_DELTA128,        bk_delta128_f32
    LOAD_K KSLOT_QK_NORM_ROPE,    bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,        bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,      bk_moe_router
    LOAD_K KSLOT_SWIGLU,          bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,      bk_scale_silu
    LOAD_K KSLOT_INIT_HC,         bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,      bk_quant_q8_1
    LOAD_K KSLOT_COPY_F32,        bk_copy_f32
    LOAD_K KSLOT_HC_COMB_NORM,    bk_hc_comb_norm
    LOAD_K KSLOT_GEMV_Q8_B8,      bk_gemv_q8_b8
    LOAD_K KSLOT_GEMV_F32_B8,     bk_gemv_f32_b8
    LOAD_K KSLOT_GEMV_BF16_B8,    bk_gemv_bf16_b8
    LOAD_K KSLOT_CONV4_SILU_B8,   bk_conv4_b8
    LOAD_K KSLOT_DELTA128_B8_FAST,bk_delta128_b8_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8,bk_gdn_norm_f32
    LOAD_K KSLOT_GQA_GATE_FAST,   bk_gqa_gate_fast
    LOAD_K KSLOT_GEMV_Q8_B8_FAST, bk_gemv_q8_b8_fast
    LOAD_K KSLOT_GEMV_Q8_B8_K256, bk_gemv_q8_b8_k256
    LOAD_K KSLOT_GEMV_Q8_B8_K8192,bk_gemv_q8_b8_k8192
    LOAD_K KSLOT_PLE_CONV_ADD_B8, bk_ple_conv_b8
    LOAD_K KSLOT_GEMV_BF16_B8_FAST,bk_gemv_bf16_b8_fast
    LOAD_K KSLOT_HC_UP_MIX_B8,    bk_hc_up_mix_b8
    LOAD_K KSLOT_ROUTER_DEDUP_B8, bk_router_dedup_b8
    LOAD_K KSLOT_MOE_DEDUP_B8,    bk_moe_dedup_b1

    ; EXL3 kernels
    LOAD_K KSLOT_EXL3_HAD128_SUH,   bk_exl3_had128
    LOAD_K KSLOT_EXL3_K8_B8,        bk_exl3_k8_b8
    LOAD_K KSLOT_EXL3_K4_B8,        bk_exl3_k4_b8
    LOAD_K KSLOT_EXL3_MOE_GU_K4_B8, bk_exl3_moe_gu_k4
    LOAD_K KSLOT_EXL3_MOE_GU_K5_B8, bk_exl3_moe_gu_k5
    LOAD_K KSLOT_EXL3_MOE_DN_K4_B8, bk_exl3_moe_dn_k4
    LOAD_K KSLOT_EXL3_MOE_DN_K5_B8, bk_exl3_moe_dn_k5
    LOAD_K KSLOT_HEAD_SCREEN_2BIT,  bk_head_screen
    LOAD_K KSLOT_HEAD_PICK_TOPH,    bk_head_pick
    LOAD_K KSLOT_HEAD_VERIFY_EXL3,  bk_head_verify_k8
    LOAD_K KSLOT_HEAD_ARGMAX_RED,   bk_head_argmax_red
    LOAD_K KSLOT_REDUCE_SPLIT_U,    bk_reduce_split_u
    LOAD_K KSLOT_REDUCE_SPLIT_K,    bk_reduce_split_k
%ifdef EXL3_INT8_B16
    LOAD_K KSLOT_ROUTER_DEDUP_B16,  bk_router_dedup_b16
%endif

    ; DFlash2 kernels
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

    mov rdi,DF_ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_df_state],rax

%ifdef EXL3_INT8_B16
    mov rdi,0x100000
%else
    mov rdi,0x80000
%endif
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_df_taps],rax

    ; Load DFlash2 Q8_0 weights into VRAM BO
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
    mov r14,[g_statbuf+48]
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
    cmp dword [rax+0x0C],8
    je .use_q8
    mov qword [g_df_gemv_slot],DF_KSLOT_GEMV_Q4_B8
    jmp .q_ok
.use_q8:
    mov qword [g_df_gemv_slot],DF_KSLOT_GEMV_Q8_B8
.q_ok:

    ; mmap DFlash2 BF16 codebooks (243 MiB)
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

    ; Load Qwen4-EXL3 flat binary + Shard 1 GGUF header (tokenizer/PLE) + Shard 2 Engram
    lea rdi,[path_exl3]
    lea rsi,[rel_exl3]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_exl3]
    lea rsi,[path_s1]
    lea rdx,[path_s2]
    call exl3_load_models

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
    mov r13,rax

    lea rdi,[m_prefill]
    call kfd_print_str

    xor r14d,r14d
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax

    mov eax,r14d
    and eax,7
    cmp eax,7
    je .pf_abs_chunk
    lea rcx,[r14+1]
    cmp rcx,r13
    jne .pf_next
.pf_abs_chunk:
    mov esi,eax
    inc esi
    mov edi,r14d
    sub edi,eax
    cmp dword [g_draft_mode],0
    je .pf_abs_gpu
%ifdef WITH_CPU_DRAFTER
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

    lea rdi,[m_gen_hdr]
    call kfd_print_str

    lea rdi,[ts_start]
    call get_time

    xor r12d,r12d
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    mov [tok_hist+r14*4],r15d
    mov edi,r15d
    call tok_print
    inc r12d
    cmp r12,[g_max_tokens]
    jae .dec_done

    lea rdi,[ts_t0]
    call get_time

    cmp dword [g_draft_mode],0
    je .do_draft_gpu
%ifdef WITH_CPU_DRAFTER
    mov [df_blk_toks + 0],r15d
%ifdef EXL3_INT8_B16
    ; Cascaded 2x DFlash2 B=8 CPU drafting:
    ;   1. Absorb pending taps (split into 8 + rem if > 8) & draft tok 1..7 from anchor r15d
    mov eax,[g_pending_nacc]
    cmp eax,8
    jbe .cpu_b16_single_abs
    ; Absorb first 8 tokens (absorb-only)
    mov rdi,[g_df_taps]
    mov esi,8
    mov edx,[g_pending_pos0]
    mov ecx,-1
    xor r8d,r8d
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
    ; Absorb remaining (n_acc - 8) tokens + draft tok 1..7
    mov rdi,[g_df_taps]
    add rdi,(8 * 40960)
    mov esi,[g_pending_nacc]
    sub esi,8
    mov edx,[g_pending_pos0]
    add edx,8
    mov ecx,r15d
    lea r8,[df_blk_toks + 4]
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
    jmp .cpu_b16_cascade2
.cpu_b16_single_abs:
    mov rdi,[g_df_taps]
    mov esi,eax
    mov edx,[g_pending_pos0]
    mov ecx,r15d
    lea r8,[df_blk_toks + 4]
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
.cpu_b16_cascade2:
    ;   2. Cascaded 2nd DFlash2 B=8 rollout using df_blk_toks[7] as anchor at pos = r14d + 7!
    mov rdi,[g_df_taps]
    xor esi,esi
    lea edx,[r14d + 7]
    mov ecx,[df_blk_toks + 7*4]
    lea r8,[df_blk_toks + 8*4]
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
%else
    mov rdi,[g_df_taps]
    mov esi,[g_pending_nacc]
    mov edx,[g_pending_pos0]
    mov ecx,r15d
    lea r8,[df_blk_toks + 4]
    call df_cpu_draft_b8
    test eax,eax
    js .e_cpu_df
%endif
%endif
    jmp .draft_done
.do_draft_gpu:
%ifdef EXL3_INT8_B16
    ; Cascaded 2x DFlash2 B=8 GPU drafting:
    mov edi,r15d
    mov esi,r14d
    call df_draft_b8
    ; Save block 0 (tok 0..7)
    xor ecx,ecx
.cp_sv8:
    mov eax,[df_blk_toks + rcx*4]
    mov [df_blk_save + rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .cp_sv8
    ; 2nd rollout using df_blk_save[7] as anchor at pos = r14d + 7!
    mov edi,[df_blk_save + 7*4]
    lea esi,[r14d + 7]
    call df_draft_b8
    ; Copy draft_2 (tok 1..7) -> df_blk_toks[8..14] and restore df_blk_toks[0..7]
    xor ecx,ecx
.cp_c2:
    mov eax,[df_blk_toks + 4 + rcx*4]
    mov [df_blk_toks + 32 + rcx*4],eax
    inc ecx
    cmp ecx,7
    jb .cp_c2
    xor ecx,ecx
.cp_rst8:
    mov eax,[df_blk_save + rcx*4]
    mov [df_blk_toks + rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .cp_rst8
%else
    mov edi,r15d
    mov esi,r14d
    call df_draft_b8
%endif
.draft_done:

    lea rdi,[ts_t1]
    call get_time
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call elapsed_us_pair
    add [g_draft_us],rax

    inc qword [g_df_steps]

    lea rdi,[ts_t0]
    call get_time

    lea rdx,[tok_hist+r14*4]
    xor ecx,ecx
.cp_hist8:
    mov eax,[df_blk_toks+rcx*4]
    mov [rdx+rcx*4],eax
    inc ecx
%ifdef EXL3_INT8_B16
    cmp ecx,15
%else
    cmp ecx,8
%endif
    jb .cp_hist8

    lea rdi,[df_blk_toks]
    mov esi,r14d
    call qwen4_verify_b8
    inc qword [g_v4_passes]

    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
.m_chk:
%ifdef EXL3_INT8_B16
    cmp ebx,14
%else
    cmp ebx,7
%endif
    jae .m_done
    mov eax,[r8+rbx*4]
    cmp eax,[df_blk_toks+4+rbx*4]
    jne .m_done
    inc ebx
    jmp .m_chk
.m_done:
    mov eax,[g_b8_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b8_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    mov r15d,[r8+rbx*4]

    push rbx
    lea rdi,[ts_t1]
    call get_time
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call elapsed_us_pair
    add [g_verify_us],rax
    pop rbx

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

%ifdef EXL3_INT8_B16
    lea esi,[ebx+1]
    cmp esi,8
    jbe .abs_gpu_single
    mov edi,r14d
    mov esi,8
    call df_absorb_n
    add qword [g_df_taps],(8 * 40960)
    lea edi,[r14d + 8]
    lea esi,[ebx + 1 - 8]
    call df_absorb_n
    sub qword [g_df_taps],(8 * 40960)
    jmp .abs_gpu_done
.abs_gpu_single:
    mov edi,r14d
    call df_absorb_n
.abs_gpu_done:
%else
    mov edi,r14d
    lea esi,[ebx+1]
    call df_absorb_n
%endif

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
    div rcx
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
.skip_brk:

    call kfd_fini
    xor edi,edi
    mov eax,231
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
