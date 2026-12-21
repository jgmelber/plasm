; ============================================================================
; arch/gfx1201/engines/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B RDNA4 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on live AMD Navi 48 (gfx1201)!
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%ifdef QSA_CTX
%include "qwen4_ctx.inc"
%endif
%ifdef PF_CHUNK
%ifndef QSA_CTX
%error "PF_CHUNK (chunked prefill) needs -DQSA_CTX"
%endif
%endif

; gfx1151 (-DGFX1151_DEC): the verify step routes and deduplicates its experts in one dispatch (k_dec_router_dedup,
; up to 4 tokens); 0 = Plasm's k_moe_router + k_moe_dedup_b6.
%ifdef GFX1151_DEC
%if B_VERIFY <= 4
%define B4_DEC_RTR      1
%else
%define B4_DEC_RTR      0
%endif
%else
%define B4_DEC_RTR      0
%endif

; Most prompt + output tokens: one MTP verify step writes MTP_K + 1 positions from its base.
%define Q4_MAX_TOTAL    (Q4_MAX_SEQ - MTP_K - 1)

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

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
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4
%ifdef LMH_SCREEN
extern g_lmh_screen
%endif

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM RDNA4 (gfx1201) ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0
m_pid:          db 'P:',0
; gfx1151 port, serve build (-DSERVE_STDIN): persistent; requests on stdin, token ids on stdout.
m_ready:        db 'READY',10,0
%ifdef DUMP_PF_LOGITS
%ifdef PF_CHUNK
%assign PFLOGITS_BYTES Q4_N_VOCAB * 4
%defstr PFLOGITS_STR PFLOGITS_BYTES
m_pflogits:     db 'PFLOGITS ',PFLOGITS_STR,10
m_pflogits_len  equ $ - m_pflogits
%endif
%endif
m_ctx:          db 'C:',0
m_tok:          db 'T:',0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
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
INCBIN_K bk_delta128_b6, "build/k_delta128_b6.bin"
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
INCBIN_K bk_lmhead_b1_r128,"build/k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"build/k_argmax_partials.bin"
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b4_k256,"build/k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"build/k_gemv_q8_b4_k8192.bin"
%ifdef QSA_CTX
; QSA long-context kernels (gfx1151 LLVM asm, arch/gfx1151/engines/qwen4ctx/build_qsa.sh)
INCBIN_K bk_qsa_qk_rope, "build/k_qsa_qk_rope.bin"
INCBIN_K bk_qsa_iprep,   "build/k_qsa_iprep.bin"
INCBIN_K bk_qsa_score,   "build/k_qsa_score.bin"
INCBIN_K bk_qsa_topk,    "build/k_qsa_topk.bin"
INCBIN_K bk_qsa_attn,    "build/k_qsa_attn.bin"
INCBIN_K bk_qsa_combine, "build/k_qsa_combine.bin"
%endif
%ifdef GFX1151_DEC
%ifndef QSA_CTX
%error "GFX1151_DEC (native gfx1151 decode kernels) needs -DQSA_CTX"
%endif
; native gfx1151 decode kernels (LLVM asm, arch/gfx1151/engines/qwen4ctx/build_dec.sh)
INCBIN_K bk_dec_router_dedup, "build/k_dec_router_dedup.bin"
%endif
%ifdef LMH_SCREEN
%ifndef QSA_CTX
%error "LMH_SCREEN (LM-head screen kernels) needs -DQSA_CTX"
%endif
; LM-head screen kernels (gfx1151 LLVM asm, arch/gfx1151/engines/qwen4ctx/build_lmh.sh)
INCBIN_K bk_lmh_screen_b1, "build/k_lmh_screen_b1.bin"
INCBIN_K bk_lmh_pick,      "build/k_lmh_pick.bin"
%endif

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 320 KiB cached executable VRAM for all kernel binaries
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; 640 MiB VRAM_PUBLIC state + activations (7 x 64 MiB slots)
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_b4_slots:     resd 6          ; up to 6 target slot indices for current batch
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
g_ctx:          resq 1          ; context store (qwen4_ctx.inc): K/V + indexer keys, Q4_MAX_SEQ positions
tok_hist:       resd Q4_MAX_SEQ
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
g_max_new:      resd 1          ; most tokens to emit (2nd CLI positional, default 80; from the request when SERVE_STDIN)
srv_hdr:        resd 2          ; SERVE_STDIN request header: n_prompt, max_new (u32 little-endian)
%define PROMPT_FILE_MAX (8 << 20) ; CLI @path prompt text bound (8 MiB)
prompt_buf:     resb PROMPT_FILE_MAX
path_s1:        resb 512
path_s2:        resb 512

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

%ifdef LMH_SCREEN
; run_draft_lmh: the MTP draft head's argmax (first LMH_DRAFT_ROWS rows of output.weight) for the token in
; ACT_CUR_Q8 -> KSLOT_HOST_ARGMAX[0], through the 2-bit screen (lmh_screen.inc): k_lmh_screen_b1 (screen scores,
; threshold = LMH_K-th largest per-128-row maximum), k_lmh_pick (exact Q4_0 scores of the candidates, 256 partials),
; k_argmax_partials. The draft only proposes tokens; the verify head (exact Q4_0) decides every output token, so a
; screen miss can cost acceptance but never changes the generated ids. rbx = g_state; preserves rbx, r12..r15.
run_draft_lmh:
    ALLOC_KA r9
    lea rax,[rbx+ACT_LMH_T]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_LMH_CM]
    mov [r9+0x08],rax
    mov rax,[g_lmh_screen]
    mov [r9+0x10],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rax
    mov dword [r9+0x20],LMH_DRAFT_ROWS
    mov dword [r9+0x24],LMH_K
    lea rax,[rbx+ACT_LMH_SYNC]
    mov [r9+0x28],rax
    mov dword [r9+0x30],((LMH_DRAFT_ROWS / 128) * 4608)   ; group stride of the screen
    mov rdi,[g_code_vram]
    add rdi,KSLOT_LMH_SCREEN_B1
    mov rsi,r9
    mov edx,LMH_DRAFT_ROWS      ; grid: M / 128 workgroups of 128
    mov ecx,128
    mov r8d,128
    mov r9d,1
    call kfd_enqueue

    ALLOC_KA r9
    lea rax,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rax
    mov rax,[g_draft_output_q4]
    mov [r9+0x10],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rax
    lea rax,[rbx+ACT_LMH_T]
    mov [r9+0x20],rax
    lea rax,[rbx+ACT_LMH_CM]
    mov [r9+0x28],rax
    mov dword [r9+0x30],LMH_DRAFT_ROWS
    mov dword [r9+0x34],(LMH_DRAFT_ROWS / 128)
    lea rax,[rbx+ACT_LMH_SYNC]
    mov [r9+0x38],rax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_LMH_PICK
    mov rsi,r9
    mov edx,(256 * 32)          ; 256 workgroups of 32
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],256
    mov dword [r9+0x1C],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_ARGMAX_PARTIALS
    mov rsi,r9
    mov edx,256                 ; one workgroup of 256
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call kfd_enqueue
    ret
%endif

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
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2 rows/wave32 2x-unrolled DP4A)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,32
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
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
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
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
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
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, 0 K-loop for K=8192 hc_dn!)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    jmp kfd_enqueue
.q8_k256:
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/Wave32, 0% idle lanes for K=256 hc_up!)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,32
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
    shl edx,5                   ; M * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q5K
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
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
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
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
    jb .q4_slow
%ifdef Q4GEMV_ROWS_LOG2
    ; gfx1151 port: the gfx1151 kernel (arch/gfx1151/engines/qwen4ctx/gen_q4gemv.py) does 2^Q4GEMV_ROWS_LOG2
    ; rows per 64-thread workgroup at K = 2048, 2^Q4GEMV_ROWS_LOG2_K4096 at K = 4096: grid = ceil(M / rows).
    ; It handles only K = 2048 and 4096; any other K takes the k_gemv_q4_0_b4 path.
    mov ecx,Q4GEMV_ROWS_LOG2
    cmp r8d,2048
    je .q4_rows
    mov ecx,Q4GEMV_ROWS_LOG2_K4096
    cmp r8d,4096
    jne .q4_slow
.q4_rows:
    mov eax,1
    shl eax,cl
    lea edx,[edx+eax-1]
    shr edx,cl
%endif
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/wave32 Q4_0)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    mov rsi,r11
    mov ecx,32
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
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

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
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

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
    mov ecx,32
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

%ifdef QSA_CTX
; ============================================================================
; qsa_attn_layer(edi = p0, esi = nrows) - QSA attention of one full-attention layer (qwen4_ctx.inc section 4)
; for rows at positions p0 .. p0 + nrows - 1; nrows is 1 or B_VERIFY. Needs rbx = g_state, r15 = layer record
; (trunk QSA layer or blk.40); the caller has queued the Q/K/V GEMVs into ACT_ATTN_QFULL/K/V. Queues:
;   a. indexer GEMV (BF16 [640 x 2048] . ACT_CUR f32 -> ACT_QSA_IQK), parallel with the Q/K/V GEMVs
;   b. k_qsa_qk_rope: Q/gate split, Q/K RMSNorm, RoPE, K/V store into the layer's context store
;   c. k_qsa_iprep: indexer q norm + rope, raw keys, pooled keys of the blocks this launch completes
;   d. k_qsa_score + k_qsa_topk, only when some row has more than 512 visible blocks
;   e. k_qsa_attn (gathered split-K attention), f. k_qsa_combine -> ACT_ATTN_OUT f32 [nrows][16][256]
; -DQSA_LEGACY_DENSE: b, e and f are Plasm's k_qk_norm_rope + k_gqa_gate_fast instead (dense attention over
; every cell, valid only while p0 + nrows <= 2048; for A/B checks on a Halo). a and c still run.
; Fatal 0xE041 on a position or row count out of bounds, 0xE042 if the kernarg ring would overflow.
; Preserves rbx, rbp, r12..r15.
; ============================================================================
%macro QENQ 5                   ; kslot, grid_x (eax or imm), block_x, lds_bytes (r10d or imm), barrier
    mov edx,%2
    mov r8d,%4
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov ecx,(%3)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro
%macro CTXP 2                   ; dst reg64, offset in the layer's context store (r14)
    mov %1,%2
    add %1,r14
%endmacro

qsa_attn_layer:
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; p0
    mov r13d,esi                ; nrows
    lea eax,[r12d+r13d]
    cmp eax,Q4_MAX_SEQ
    ja .e_seq
    cmp r13d,1
    je .n_ok
    cmp r13d,B_VERIFY
    jne .e_seq
.n_ok:
    ; kernarg ring: this routine takes at most 8 slots
    mov rax,[g_arena]
    add rax,(KSLOT_ARENA_SIZE - 8 * KSLOT_KERNARG_STRIDE)
    cmp [g_ka_ptr],rax
    ja .e_ka
    ; r14 = this layer's context store
    mov eax,[r15+Q4Layer.state_idx]
    cmp eax,QSA_CTX_LAYERS
    jae .e_seq
    mov rcx,CTX_LAYER_STRIDE
    imul rax,rcx
    add rax,[g_ctx]
    mov r14,rax

    ; a. indexer GEMV
    lea rdi,[rbx+ACT_QSA_IQK]
    mov rsi,[r15+Q4Layer.idx_qk]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,QSA_IDX_ROWS
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K, V
    cmp r13d,1
    jne .gemv_b
    call run_gemv_bf16
    jmp .gemv_done
.gemv_b:
    mov eax,ACT_QSA_IQK_STRIDE  ; y row stride
    mov r10d,(Q4_N_EMBD * 4)    ; x row stride (ACT_CUR)
    call run_gemv_bf16_b4       ; n_tok = B_VERIFY
.gemv_done:

%ifdef QSA_LEGACY_DENSE
    lea eax,[r12d+r13d]
    cmp eax,2048
    ja .e_seq
    ; b'. Plasm's Q/gate split + QK RMSNorm + RoPE (f32 turns) + K/V store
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
    CTXP rdx,CTX_K_OFF
    mov [r9+0x28],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r12d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    mov eax,(18*256)            ; B = 1: 18 workgroups; B: tok*32 + wg
    cmp r13d,1
    je .lg_grid
    imul eax,r13d,(32*256)
.lg_grid:
    QENQ KSLOT_QK_NORM_ROPE, eax, 256, 1024, 1
%else
    ; b. k_qsa_qk_rope
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+KA_QR_Q_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+KA_QR_GATE_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+KA_QR_QFULL],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+KA_QR_K_IN],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+KA_QR_V_IN],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_QR_K_CACHE],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+KA_QR_V_CACHE],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+KA_QR_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+KA_QR_K_NORM],rdx
    mov [r9+KA_QR_POS0],r12d
    mov [r9+KA_QR_NROWS],r13d
    imul eax,r13d,(18*32)
    QENQ KSLOT_QSA_QK_ROPE, eax, 32, 0, 1
%endif

    ; c. k_qsa_iprep (needs only a; the barrier above already waited for it)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QSA_IQK]
    mov [r9+KA_IP_IQK],rdx
    lea rdx,[rbx+ACT_QSA_IQ]
    mov [r9+KA_IP_IQ_OUT],rdx
    CTXP rdx,CTX_IK_OFF
    mov [r9+KA_IP_IK],rdx
    CTXP rdx,CTX_IP_OFF
    mov [r9+KA_IP_IP],rdx
    mov rdx,[r15+Q4Layer.idx_q_norm]
    mov [r9+KA_IP_Q_NORM],rdx
    mov rdx,[r15+Q4Layer.idx_k_norm]
    mov [r9+KA_IP_K_NORM],rdx
    mov [r9+KA_IP_POS0],r12d
    mov [r9+KA_IP_NROWS],r13d
    QENQ KSLOT_QSA_IPREP, 256, 256, 4096, 0

%ifdef QSA_LEGACY_DENSE
    ; e'. Plasm's dense causal GQA + sigmoid gate over every cell -> ACT_ATTN_OUT
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+0x10],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r12d+1]            ; seq_len of row 0
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    imul eax,r13d,(16*32)
    QENQ KSLOT_GQA_GATE_FAST, eax, 32, 0, 1
%else
    ; d. selection, only when some row is sparse (nv_max = (p0 + nrows) >> 2 > 512)
    lea eax,[r12d+r13d]
    shr eax,2
    cmp eax,QSA_DENSE_NV
    jbe .dense
    mov ebp,eax                 ; nv_max
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QSA_IQ]
    mov [r9+KA_SC_IQ],rdx
    CTXP rdx,CTX_IP_OFF
    mov [r9+KA_SC_IP],rdx
    mov rdx,CTX_SCORES_OFF
    add rdx,[g_ctx]
    mov [r9+KA_SC_SCORES],rdx
    mov [r9+KA_SC_POS0],r12d
    mov [r9+KA_SC_NROWS],r13d
    mov dword [r9+KA_SC_STRIDE],QSA_NPOOL_CAP
    mov [r9+KA_SC_NV_MAX],ebp
    lea eax,[rbp+127]
    and eax,~127                ; one key per lane, 128 per workgroup (q rows come through the scalar cache)
    QENQ KSLOT_QSA_SCORE, eax, 128, 0, 1

    ALLOC_KA r9
    mov rdx,CTX_SCORES_OFF
    add rdx,[g_ctx]
    mov [r9+KA_TK_SCORES],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_TK_SEL],rdx
    mov [r9+KA_TK_POS0],r12d
    mov [r9+KA_TK_NROWS],r13d
    mov dword [r9+KA_TK_STRIDE],QSA_NPOOL_CAP
    lea eax,[rbp+64]            ; ncols = max(64, pad64(nv_max + 1))
    and eax,~63
    mov ecx,64
    cmp eax,ecx
    cmovb eax,ecx
    mov [r9+KA_TK_NCOLS],eax
    mov eax,r13d
    shl eax,10
    QENQ KSLOT_QSA_TOPK, eax, 1024, 40960, 1
.dense:
    ; e. gathered split-K attention
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+KA_AT_Q],rdx
    CTXP rdx,CTX_K_OFF
    mov [r9+KA_AT_K_CACHE],rdx
    CTXP rdx,CTX_V_OFF
    mov [r9+KA_AT_V_CACHE],rdx
    lea rdx,[rbx+ACT_QSA_SEL]
    mov [r9+KA_AT_SEL],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_AT_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_AT_PART_ML],rdx
    mov [r9+KA_AT_POS0],r12d
    mov [r9+KA_AT_NROWS],r13d
    mov dword [r9+KA_AT_SCALE],Q4_ATTN_SCALE_F32
    mov dword [r9+KA_AT_SCALE+4],0
    imul eax,r13d,(2*QSA_NCH*256)
    QENQ KSLOT_QSA_ATTN, eax, 256, 0, 1

    ; f. merge chunks, normalize, sigmoid gate -> ACT_ATTN_OUT
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+KA_CB_OUT],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+KA_CB_GATE],rdx
    lea rdx,[rbx+ACT_QSA_PART_O]
    mov [r9+KA_CB_PART_O],rdx
    lea rdx,[rbx+ACT_QSA_PART_ML]
    mov [r9+KA_CB_PART_ML],rdx
    mov [r9+KA_CB_POS0],r12d
    mov [r9+KA_CB_NROWS],r13d
    imul eax,r13d,(16*32)
    QENQ KSLOT_QSA_COMBINE, eax, 32, 0, 1
%endif

    pop r14
    pop r13
    pop r12
    pop rbp
    ret
.e_seq:
    mov rdi,0xE041
    jmp fatal
.e_ka:
    mov rdi,0xE042
    jmp fatal
%endif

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
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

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
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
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
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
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
    xor r9d,r9d                 ; parallel with QKVZ
    call run_gemv_q8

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
    lea rdx,[rbx+ACT_MIX_Q8]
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
    ; === Full Attention ===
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
    xor r9d,r9d                 ; parallel with Q
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call run_gemv_q4_0

%ifdef QSA_CTX
    ; QSA attention (indexer, Q/K norm + RoPE + K/V store, selection, gathered attention) -> ACT_ATTN_OUT
    mov edi,r13d                ; pos
    mov esi,1                   ; nrows
    call qsa_attn_layer
%else
    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22                  ; 4 MiB per attention layer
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
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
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
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

%endif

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
    call run_hc_mix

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

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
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
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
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
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q4_0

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
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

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
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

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
    call run_hc_mix

    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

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
; qwen4_mtp_step(edi = tok_id, esi = pos, rdx = h_in_va, ecx = do_lm_head)
;   -> eax = predicted draft token id (also writes h_next -> ACT_H_MTP!)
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
    push rcx                    ; [rsp] = do_lm_head
    mov rbx,[g_state]

    ; Reset kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding -> KSLOT_HOST_EMB
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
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

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 IN PARALLEL -> ACT_RES_HC!
    lea rdi,[rbx+ACT_RES_HC+0*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+1*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+2*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+3*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; Q, K, V in parallel (Q5_K)
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

%ifdef QSA_CTX
    ; QSA attention of blk.40 (ctx layer 10, its own position space) -> ACT_ATTN_OUT
    mov edi,r13d                ; MTP pos
    mov esi,1
    call qsa_attn_layer
%else
    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +40 MiB!)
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
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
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
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

%endif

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
    call run_gemv_q5k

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
%ifdef GFX1151_DEC
    mov qword [r9+0x18],0       ; no dedup
    mov dword [r9+0x30],1       ; one token
    ENQ KSLOT_DEC_ROUTER_DEDUP, 32, 32, 0, 1
%else
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1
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
    call run_gemv_q5k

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

    pop rcx                     ; do_lm_head
    test ecx,ecx
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k

%ifdef LMH_SCREEN
    ; 64K draft head through its 2-bit screen + exact Q4_0 scores of the candidates (drafts only: run_draft_lmh)
    call run_draft_lmh
%else
    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s = 98.4% roofline!) + Stage-2 Argmax!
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

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1
%endif

.mtp_sync:
    call kfd_sync
    test rax,rax
    js .mtp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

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

%ifdef HC_UP_MIX
%if B_VERIFY != 4 || Q4_HC_DIM != 8192 || Q4_HC_LR != 256
%error "HC_UP_MIX: the gfx1151 k_gemv_q8_b4_k256 is built for 4 tokens (MTP_K = 3), hc_up 8192 x 256"
%endif
    ; 3+4+5. ACT_CUR / ACT_CUR_Q8 = pre_mix(ACT_XN, up_w @ Q8_1(silu(0.25 * ACT_HC_LO_INJ))) for all
    ; B_VERIFY tokens in one dispatch: the gfx1151 k_gemv_q8_b4_k256 does k_scale_silu and k_hc_pre_mix
    ; itself (same results bit for bit; the gate stays in LDS)
    ALLOC_KA r9
    mov [r9+0x08],r14           ; up_w
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_HC_DIM
    mov dword [r9+0x1C],Q4_HC_LR
    mov dword [r9+0x24],2048    ; lo row stride (ACT_HC_LO_INJ)
    mov dword [r9+0x28],B_VERIFY
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x40],rdx
    ENQ KSLOT_GEMV_Q8_B4_K256, ((Q4_N_EMBD / 32) * 256), 256, 0, 1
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

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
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

    ; Reset per-batch kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side embeddings & PLE lookups for all B_VERIFY tokens
    xor r14d,r14d               ; t = 0..B_VERIFY-1
.b4_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13                  ; t * 8192
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
%ifdef PLE_B4
    lea rdx,[rbx+rdx+ACT_PLE_EMB] ; VRAM: the GEMVs below read it from every wave (L2-cached)
%else
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
%endif
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,B_VERIFY
    jb .b4_emb

    ; 2. Compute B_VERIFY target slot bases (cur_slot + 1..B_VERIFY) % ST_N_SLOTS + k_init_hc!
    mov ecx,[g_cur_slot]
    xor r8d,r8d
.init_slots:
    inc ecx
    cmp ecx,ST_N_SLOTS
    jb .sl_ok
    xor ecx,ecx
.sl_ok:
    mov [g_b4_slots+r8*4],ecx
    mov rax,rcx
    shl rax,26                  ; slot * 64 MiB (0x04000000)
    add rax,rbx
    mov [g_b4_bases+r8*8],rax
    inc r8d
    cmp r8d,B_VERIFY
    jb .init_slots

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (B_VERIFY*Q4_N_EMBD), 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    ; --- Layer 1 PLE / Engram (B_VERIFY tokens) ---
    cmp r14d,1
    jne .b4_skip_ple

%ifdef PLE_B4
    ; ple_key / ple_val for all B_VERIFY tokens: the batched BF16 GEMV reads each weight once
    ; (32 + 8 MiB) instead of once per token; per-token arithmetic is identical to the B=1 path.
    ; x = the PLE lookups the CPU wrote to ACT_PLE_EMB (VRAM) before this batch, not to the
    ; uncached host arena: every wave of the GEMV reads all of x.
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768               ; y row stride (ACT_PLE_KEY)
    mov r10d,8192               ; x row stride (ACT_PLE_EMB)
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192                ; y row stride (ACT_PLE_VAL)
    mov r10d,8192
    call run_gemv_bf16_b4
%else
%assign _t 0
%rep B_VERIFY
    lea rdi,[rbx+ACT_PLE_KEY + _t*32768]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    %if _t == 0
        mov r9d,1
    %else
        xor r9d,r9d
    %endif
    call run_gemv_bf16

    lea rdi,[rbx+ACT_PLE_VAL + _t*8192]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16
%assign _t (_t + 1)
%endrep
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

    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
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
.b4_pre_attn_done:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4) ===
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b4

    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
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
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 1
%else
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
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
    mov [r9+0x20],rdx           ; S_in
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
    push r9
    ENQ KSLOT_DELTA128_B4_FAST, (256*32), 32, 0, 1
    pop r9
    ENQ KSLOT_GDN_NORM_GATE_Q8, (128*32), 32, 0, 1
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4, Q4_0!) ===
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_b4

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

%ifdef QSA_CTX
    ; QSA attention for all B_VERIFY rows at base_pos .. base_pos + B_VERIFY - 1 -> ACT_ATTN_OUT[0..B-1]
    mov edi,r13d                ; base pos
    mov esi,B_VERIFY
    call qsa_attn_layer
%else
    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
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
    mov [r9+0x48],r13d          ; base pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1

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
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*16*32), 32, 0, 1
    add rsp,16

%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4

.b4_after_mixer:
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

    ; --- Batched Shared Expert Gate/Up (Q4_0 B=4!) + Router BF16 + Shexp Gate Inp IN PARALLEL! ---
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

    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b4

%if B4_DEC_RTR
    ; gfx1151: Shexp SwiGLU->Q8_1 + ONE-dispatch Router Top-8 + Dedup (k_dec_router_dedup) IN PARALLEL;
    ; Shexp Down waits for both (BAR), so the deduplicated MoE Gate+Up needs no barrier of its own.
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 1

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
    ENQ KSLOT_DEC_ROUTER_DEDUP, (B_VERIFY*32), (B_VERIFY*32), 0, 0

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,1
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b4
%else
    ; ONE batched Router Top-8 Softmax (B_VERIFY parallel WGs!) + Shexp SwiGLU->Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, (B_VERIFY*256), 256, 3072, 1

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

    ; Deduplicate B_VERIFY*8 expert slots + Shexp Down IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],(B_VERIFY * Q4_N_EXPERT_USED)
    ENQ KSLOT_MOE_DEDUP_B6, 32, 32, 1024, 1

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b4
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
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,(1 - B4_DEC_RTR)
    call run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1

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
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_by_type

    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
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

.b4_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1

    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm

    ; 5. B3: Chunked R=128 248K Q4_0 LM Head (1940 WGs, 577 GB/s!) + 1-dispatch Stage-2 Argmax!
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
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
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

    call kfd_sync
    test rax,rax
    js .b4_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b4_err:
    mov rdi,0xE022
    jmp fatal

%ifdef SERVE_STDIN
; ----------------------------------------------------------------------------
; gfx1151 port, serve build. Request on stdin after "READY": u32 n_prompt, u32 max_new, then n_prompt u32 token
; ids (little-endian). Limits: n_prompt >= 1, max_new >= 1, n_prompt + max_new <= SERVE_MAX_TOTAL (the KV and
; history buffers hold Q4_MAX_SEQ positions; one MTP verify step writes MTP_K + 1 positions ahead). Every id
; must be below Q4_N_VOCAB. Output: one line "T:<16 hex digits>" per emitted token, then the stats lines.
; A request outside the limits ends the process with QWEN4-KFD FAIL code=0xE031 (header) or 0xE032 (id).
; ----------------------------------------------------------------------------
%define SERVE_MAX_TOTAL Q4_MAX_TOTAL

; read_full(rdi = buf, esi = bytes): read exactly that many bytes from fd 0, else fatal 0xE030.
read_full:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,esi
.lp:
    test r12d,r12d
    jz .ok
    xor edi,edi
    mov rsi,rbx
    mov edx,r12d
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .lp
    test rax,rax
    jle .fail
    add rbx,rax
    sub r12d,eax
    jmp .lp
.ok:
    pop r12
    pop rbx
    ret
.fail:
    mov rdi,0xE030
    jmp fatal

; read_hdr_or_eof() -> eax = 1 with srv_hdr filled, or 0 on EOF before the first header byte.
; EOF inside the header is fatal 0xE030 (read_full).
read_hdr_or_eof:
.lp:
    xor edi,edi
    lea rsi,[srv_hdr]
    mov edx,8
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .lp
    test rax,rax
    jz .eof
    js .fail
    cmp eax,8
    je .ok
    lea rdi,[srv_hdr+rax]
    mov esi,8
    sub esi,eax
    call read_full
.ok:
    mov eax,1
    ret
.eof:
    xor eax,eax
    ret
.fail:
    mov rdi,0xE030
    jmp fatal

; serve_print_tok(edi = token id): "T:<hex64>\n"
serve_print_tok:
    push rbx
    mov ebx,edi
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,ebx
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rbx
    ret
%define EMIT_TOK serve_print_tok
%else
%define EMIT_TOK tok_print
%endif

; parse_u32(rdi = decimal string) -> eax; fatal 0xE033 unless 1 <= value <= 0x7FFFFFFF with digits only
parse_u32:
    xor eax,eax
    xor ecx,ecx
.lp:
    movzx edx,byte [rdi+rcx]
    test edx,edx
    jz .end
    sub edx,'0'
    cmp edx,9
    ja .bad
    imul rax,rax,10
    add rax,rdx
    cmp rax,0x7FFFFFFF
    ja .bad
    inc ecx
    cmp ecx,10
    ja .bad
    jmp .lp
.end:
    test ecx,ecx
    jz .bad
    test eax,eax
    jz .bad
    ret
.bad:
    mov rdi,0xE033
    jmp fatal

; read_prompt_file(rdi = path) -> rax = NUL-terminated prompt text in prompt_buf
; Fatal 0xE035 if the file cannot be read or is PROMPT_FILE_MAX bytes or longer.
read_prompt_file:
    push rbx
    push r12
    mov rsi,rdi
    mov edi,-100                ; AT_FDCWD
    xor edx,edx                 ; O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .bad
    mov ebx,eax                 ; fd
    xor r12d,r12d               ; bytes read
.rd:
    mov edi,ebx
    lea rsi,[prompt_buf+r12]
    mov edx,PROMPT_FILE_MAX
    sub edx,r12d                ; room, including one byte that must stay unused
    mov eax,SYS_read
    syscall
    cmp rax,-4                  ; EINTR
    je .rd
    test rax,rax
    js .bad
    jz .eof
    add r12,rax
    cmp r12,PROMPT_FILE_MAX
    jae .bad                    ; no room left for the terminator: too long
    jmp .rd
.eof:
    mov byte [prompt_buf+r12],0
    mov edi,ebx
    mov eax,SYS_close
    syscall
    lea rax,[prompt_buf]
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xE035
    jmp fatal
%include "model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    mov dword [g_max_new],80     ; upstream's default output length
    lea rdi,[m_banner]
    call kfd_print_str

    ; CLI: [--model-dir <dir>] [prompt | @path] [max_new]
    ;   prompt: the prompt text, or @path to read it from a file (argv strings stop at 128 KiB)
    ;   max_new: most new tokens (default 80). Both are bounded below (Q4_MAX_TOTAL).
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
    jz .arg_pos
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_pos:
    test ebx,ebx
    jnz .arg_max
    mov r12,r15                 ; 1st positional: prompt
    inc ebx
    jmp .arg_next
.arg_max:
    cmp ebx,1
    jne .arg_next
    mov rdi,r15                 ; 2nd positional: max_new
    call parse_u32
    mov [g_max_new],eax
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:
    cmp byte [r12],'@'
    jne .no_file
    lea rdi,[r12+1]
    call read_prompt_file
    mov r12,rax
.no_file:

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

    ; Allocate 384 KiB cached executable VRAM for all kernel binaries
    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax

; LOAD_K slot, blob: copy a kernel blob into its code slot and record the slot for KSLOT_CHECK.
%assign KS_N 0
%macro LOAD_K 2
%assign KS_AT%[KS_N] (%1)
%xdefine KS_BLOB%[KS_N] %2
%assign KS_N KS_N + 1
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

; KSLOT_CHECK, after the last LOAD_K: a code slot ends where the next loaded slot (or the code arena) starts.
; Two blobs loaded at the same offset stop the assembly with %error. A blob larger than its slot stops it
; with "label `bk_..._SZ' inconsistently redefined": KS_FIT redefines bk_..._SZ as its size, plus 1 if the
; blob does not fit, so the check names the blob and adds no symbol and no byte.
%macro KS_FIT 3                 ; blob, slot, slot end
[warning push]
[warning -label-redef]
%1_SZ equ (%1_end - %1) + ((%1_end - %1) > ((%3) - (%2)))
[warning pop]
%endmacro
%macro KSLOT_CHECK 0
%assign %%i 0
%rep KS_N
%assign %%end KSLOT_CODE_SIZE
%assign %%j 0
%rep KS_N
%if %%j != %%i && KS_AT%[%%j] == KS_AT%[%%i]
%if %%j > %%i
%defstr %%a KS_BLOB%[%%i]
%defstr %%b KS_BLOB%[%%j]
%error code slot conflict: %%a and %%b both load at %hex(KS_AT%[%%i])
%endif
%elif KS_AT%[%%j] > KS_AT%[%%i] && KS_AT%[%%j] < %%end
%assign %%end KS_AT%[%%j]
%endif
%assign %%j %%j + 1
%endrep
%if KS_AT%[%%i] >= KSLOT_CODE_SIZE
%defstr %%a KS_BLOB%[%%i]
%error %%a loads at %hex(KS_AT%[%%i]), outside the code arena (KSLOT_CODE_SIZE %hex(KSLOT_CODE_SIZE))
%endif
    KS_FIT KS_BLOB%[%%i], KS_AT%[%%i], %%end
%assign %%i %%i + 1
%endrep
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
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192

%ifdef QSA_CTX
; QSA blobs: each must fit its 8 KiB slot (checked at load: fatal 0xE043; KSLOT_CHECK also checks the map
; at assembly time). Same instructions as before KSLOT_CHECK, so the QSA_CTX builds of other targets
; (gfx1100) keep their bytes.
%macro LOAD_QSA 2
%assign KS_AT%[KS_N] (%1)
%xdefine KS_BLOB%[KS_N] %2
%assign KS_N KS_N + 1
    mov ecx,%2_SZ
    cmp ecx,KSLOT_QSA_SLOT_SIZE
    ja .e_slot
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    rep movsb
%endmacro
    LOAD_QSA KSLOT_QSA_QK_ROPE, bk_qsa_qk_rope
    LOAD_QSA KSLOT_QSA_IPREP,   bk_qsa_iprep
    LOAD_QSA KSLOT_QSA_SCORE,   bk_qsa_score
    LOAD_QSA KSLOT_QSA_TOPK,    bk_qsa_topk
    LOAD_QSA KSLOT_QSA_ATTN,    bk_qsa_attn
    LOAD_QSA KSLOT_QSA_COMBINE, bk_qsa_combine
%endif
%ifdef GFX1151_DEC
    LOAD_K KSLOT_DEC_ROUTER_DEDUP, bk_dec_router_dedup
%endif
%ifdef LMH_SCREEN
    LOAD_K KSLOT_LMH_SCREEN_B1, bk_lmh_screen_b1
    LOAD_K KSLOT_LMH_PICK,      bk_lmh_pick
%endif
    KSLOT_CHECK

    ; Allocate 512 MiB VRAM state + activation + 5-slot checkpoint ring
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
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq
%ifdef LMH_SCREEN
    mov rdi,[g_state]
    add rdi,ACT_LMH_SYNC        ; screen workgroup counter starts at 0 (the last workgroup resets it)
    xor eax,eax
    mov ecx,8
    rep stosd
%endif

%ifdef QSA_CTX
    ; Context store g_ctx (qwen4_ctx.inc): K/V + indexer keys of 11 layers for Q4_MAX_SEQ positions and the
    ; score scratch, as contiguous 1 GiB BOs (the last one smaller). Every read is of a written position,
    ; so it is not cleared. Fatal 0xE040 if the VA range is not contiguous.
    mov r14,CTX_TOTAL           ; bytes left
    xor r15d,r15d               ; expected next VA (0 = first chunk)
.ctx_alloc:
    mov rdi,CTX_CHUNK
    cmp r14,rdi
    cmovb rdi,r14
    push rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    pop rdi
    test rax,rax
    jz .e_alloc
    test r15,r15
    jnz .ctx_chk
    mov [g_ctx],rax
    mov r15,rax
.ctx_chk:
    cmp rax,r15
    jne .e_ctx
    add r15,rdi
    sub r14,rdi
    jnz .ctx_alloc
%endif

    ; Load both GGUF shards (uploads 21.7 GiB to VRAM + mmaps 11.5 GiB Shard 2)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

%ifdef PF_CHUNK
    ; Queue-start rule: every long-lived allocation (the prefill's buffers too) before the first GPU use
    extern qwen4_prefill_alloc
    call qwen4_prefill_alloc
%endif
    ; First GPU use: the shim creates the compute queue now (after all allocations and uploads) and
    ; verifies it with one fence; a failed start exits 3 inside the shim. READY comes only after this.
    call kfd_sync
    test rax,rax
    js .e_warm

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

%ifdef SERVE_STDIN
    ; Serve build: the model is loaded once; then one request after another on stdin (persistent).
    ; "C:<hex SERVE_MAX_TOTAL>" once, then "READY" before every request. EOF at a request boundary = exit 0.
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,SERVE_MAX_TOTAL
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
.srv_next:
    lea rdi,[m_ready]
    call kfd_print_str
    call read_hdr_or_eof
    test eax,eax
    jz .srv_eof
    ; Per-request reset: GDN, conv and PLE state back to slot 0, zeroed (as at load). K/V, indexer keys,
    ; pooled keys and the MTP layer's K/V need no clearing: every read is of a position this request wrote.
    mov rax,[g_state]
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
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB), as at load
    rep stosq
    mfence
    mov r13d,[srv_hdr]          ; n_prompt (zero-extends r13)
    mov eax,[srv_hdr+4]         ; max_new
    test r13d,r13d
    jz .e_req
    test eax,eax
    jz .e_req
    cmp r13d,SERVE_MAX_TOTAL
    jae .e_req
    mov ecx,SERVE_MAX_TOTAL
    sub ecx,r13d                ; room left for output
    cmp eax,ecx
    ja .e_req
    mov [g_max_new],eax
    lea rdi,[tok_hist]
    mov esi,r13d
    shl esi,2
    call read_full
    xor ecx,ecx
.srv_ids:
    cmp ecx,r13d
    jae .srv_ids_ok
    cmp dword [tok_hist+rcx*4],Q4_N_VOCAB
    jae .e_id
    inc ecx
    jmp .srv_ids
.srv_ids_ok:
    ; The queue may have idled since the model load: one empty barrier before the first dispatch.
    call kfd_sync
%else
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
    ; Bound: 1 <= n_prompt < Q4_MAX_TOTAL; max_new clamped to the room left (fatal 0xE034 otherwise)
    test r13,r13
    jz .e_prompt
    cmp r13,Q4_MAX_TOTAL
    jae .e_prompt
    mov eax,Q4_MAX_TOTAL
    sub eax,r13d
    cmp eax,[g_max_new]
    jae .max_ok
    mov [g_max_new],eax
.max_ok:
%endif
%ifdef PRINT_IDS
    ; gfx1151 port, parity build only: print the prompt token ids ("P:" + one hex id per line).
    xor r14d,r14d
.pid_lp:
    cmp r14,r13
    jae .pid_done
    lea rdi,[m_pid]
    call kfd_print_str
    mov edi,[tok_hist+r14*4]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    inc r14d
    jmp .pid_lp
.pid_done:
%endif

    lea rdi,[m_prefill]
    call kfd_print_str

    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    xor r14d,r14d               ; pos
%ifdef PF_CHUNK
    ; gfx1151 port, chunked prefill (prefill_qwen4.asm): PF_C prompt tokens per call; the call also
    ; writes the blk.40 KV of its positions and, on the last chunk, ACT_H_MTP and the next token.
    ; (gfx1151 prefill overlay: PF_MOE_C prompt tokens per call.)
%include "prefill_qwen4.inc"
%ifndef PF_MOE_C
%define PF_MOE_C        PF_C
%endif
    extern qwen4_prefill_chunk
    global g_state, g_code_vram, g_arena, g_ka_ptr, g_gdn_cur, g_conv_cur, g_ple_cur
%ifdef PF_QSA
    global g_ctx
%endif
.pf_chunk_lp:
    mov esi,r13d
    sub esi,r14d                ; tokens left
    cmp esi,PF_MOE_C
    jbe .pf_chunk_n
    mov esi,PF_MOE_C
.pf_chunk_n:
    lea rdi,[tok_hist]
    mov edx,r14d                ; pos0
    mov ecx,r13d                ; n_prompt
    add r14d,esi
    call qwen4_prefill_chunk
    mov r15d,eax                ; argmax after the last prompt token (last chunk)
    cmp r14,r13
    jb .pf_chunk_lp
    jmp .pf_done
%endif
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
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
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp
.pf_done:
%ifdef DUMP_PF_LOGITS
%ifdef PF_CHUNK
    ; A/B accuracy check (gfx1151 build option DUMP_PF_LOGITS=1, chunked prefill): the f32 logits of the first
    ; generated token (ACT_LOGITS row 0 after the prompt) to stderr, after a line "PFLOGITS <bytes>\n"
    ; (bytes = Q4_N_VOCAB * 4). Each write is repeated until complete; it stops on an error other than EINTR.
%macro PF_WRITE_ALL 0           ; write(2, rsi, rdx) until done
%%lp:
    mov eax,1
    mov edi,2
    syscall
    cmp rax,-4                  ; EINTR: retry
    je %%lp
    test rax,rax
    jle %%done                  ; error or nothing written: give up
    add rsi,rax
    sub rdx,rax
    jnz %%lp
%%done:
%endmacro
    lea rsi,[m_pflogits]
    mov edx,m_pflogits_len
    PF_WRITE_ALL
    mov rsi,[g_state]
    add rsi,ACT_LOGITS
    mov edx,PFLOGITS_BYTES
    PF_WRITE_ALL
%endif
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

    ; === MTP=3 Speculative Decode Loop (100% Exact Greedy!) ===
    xor r12d,r12d               ; decoded count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit t_0 (already verified!)
    mov [tok_hist+r14*4],r15d
    mov [batch_toks+0],r15d
    mov edi,r15d
    call EMIT_TOK
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done

    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP)
%assign _d 1
%rep MTP_K
    mov edi,[batch_toks + (_d - 1)*4]
    %if _d == 1
        lea esi,[r14d - 1]
        mov rdx,[g_h_mtp_ptr]
    %elif _d == 2
        mov esi,r14d
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %else
        lea esi,[r14d + (_d - 2)]
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %endif
    mov ecx,1
    call qwen4_mtp_step
    mov [batch_toks + _d*4],eax
    mov [tok_hist + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea rdi,[batch_toks]
    mov esi,r14d
    call qwen4_forward_batch4
    inc qword [mtp_steps]

    ; Count accepted drafts k (0..MTP_K) in ebx
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
%assign _d 0
%rep MTP_K
    mov eax,[r8 + _d*4]
    cmp eax,[batch_toks + (_d + 1)*4]
    jne .acc_done
    inc ebx
%assign _d (_d + 1)
%endrep
.acc_done:
    ; Emit accepted draft tokens d_1..d_k
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    mov eax,[batch_toks+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call EMIT_TOK
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:
    ; Bonus token r15d = v_{k+1}
    mov r15d,[r8+rbx*4]

    ; === 0.000 ms O(1) Checkpoint Commit for EVERY k in {0, 1, 2, 3}! ===
    mov eax,[g_b4_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    ; If k == MTP_K, populate blk.40 KV at r14+(MTP_K-1) with (d_{MTP_K}, ACT_H_TRUNK[MTP_K-1], do_lm_head=0)
    cmp ebx,MTP_K
    jne .skip_kv3
    push rbx
    mov edi,[batch_toks + MTP_K*4]
    lea esi,[r14d + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    xor ecx,ecx
    call qwen4_mtp_step
    pop rbx
.skip_kv3:
    ; Next MTP Draft 1 uses exact trunk hidden state ACT_H_TRUNK[k]!
    mov rax,rbx
    shl rax,15                  ; k * 32768
    add rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall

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
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

%ifdef SERVE_STDIN
    jmp .srv_next
.srv_eof:
%endif
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
%ifdef KFD_START_RC
    ; gfx1151 runtime: kfd_init starts the queue and returns KFD_E_QSTART_* (-16..-18) when the start
    ; fails (the cause is already on stderr). Exit 3 for those, the "restart me" status the serve unit
    ; and the test scripts retry on; "QWEN4-KFD FAIL code=0xE110..E112" on stdout as for other errors.
    lea rdx,[rax+18]
    cmp rdx,2
    ja .e_init_other
    mov rdi,0xE100
    sub rdi,rax
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,3
    mov eax,SYS_exit
    syscall
.e_init_other:
%endif
    mov rdi,0xE100
    jmp fatal
%ifdef SERVE_STDIN
.e_req:
    mov rdi,0xE031
    jmp fatal
.e_id:
    mov rdi,0xE032
    jmp fatal
%endif
.e_alloc:
    mov rdi,0xE101
    jmp fatal
.e_ctx:
    mov rdi,0xE040
    jmp fatal
.e_slot:
    mov rdi,0xE043
    jmp fatal
.e_warm:
    mov rdi,0xE045
    jmp fatal
%ifndef SERVE_STDIN
.e_prompt:
    mov rdi,0xE034
    jmp fatal
%endif
