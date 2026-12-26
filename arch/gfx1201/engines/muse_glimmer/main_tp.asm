; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/main_tp.asm
; Tensor-parallel Muse-Glimmer-1.5-30B engine: one process drives MG_TP GPUs
; through the multi-GPU runtime (kfd_mgpu.asm), PCIe all-reduce through
; coherent GTT (k_ar_sandwich_q8).
;
; CLI: muse_glimmer_tp<N> --ids-file <u32 file> [max_new] [--model-dir d]
;   [--no-dflash] [--check] [--tf N] [--gemm mask] [--ar-gtt | --ar-p2p |
;   --ar-inbox] [--ar-linear]. Chunked prefill (up to MG_PF_CHUNK rows per
;   forward), then greedy decode with DFlash-2 (or B=1 with --no-dflash).
;   Prints "T:<hex>" per token and the single-GPU CLI timing lines.
;   --check compares the residual of every rank after every forward bitwise.
;   --tf N: teacher forcing, the last N ids of the file are forced; one
;   "F:" line per position (argmax, top-1 / top-2 logits, NLL fields), as the
;   single-GPU --tf.
;   --gemm mask: B <= 16 GEMM routes (bit 0 qkvg, 1 o, 3 down -> single-tile
;   k_q4k_wmma_sk; bit 2 gate/up -> fused k_q4k_wmma_pf_gu), default 15.
; -DTP_SERVE (muse_glimmer_tp<N>_serve): continuous-batching server on the
;   single-GPU SERVE_CB stdin/stdout protocol (plasm_openai.py), MG_MAX_SLOTS
;   concurrent requests, greedy or seeded sampling (cmd=3), DFlash-2 when one
;   request is decoding; see serve_tp.inc.
; GPUs: PLASM_KFD_NODES=a,b,... (first MG_TP nodes), see kfd_mgpu.asm.
; All-reduce: by default the two-shot exchange through coherent GTT (--ar-gtt).
;   --ar-p2p: one-shot, each rank polls an inbox in its own VRAM that its peers
;   write directly (needs large BAR and P2P links between all ranks; measured
;   slower than GTT on 4x R9700). --ar-inbox: one-shot with GTT inboxes.
;   --ar-linear: rank-order sum instead of the tree order.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"
%include "muse_tp.inc"

%define KA_BYTES        128
%define MG_MAX_TOTAL    (MG_MAX_SEQ - DF_MAX_B)

extern kfd_mgpu_init
extern kfd_mgpu_p2p
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_load_code
extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_upload
extern kfd_mgpu_download
extern kfd_mgpu_enqueue
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_fini
extern kfd_print_str
extern kfd_print_hex64
extern tp_load_model
extern tp_ranks
extern dflash_load_model
extern dft_setup
extern dflash_inject_taps
extern dflash_draft_block
extern g_df_enabled
extern dft_act_r
extern g_df_arena
extern df_draft_ids
extern tp_sample
extern splitmix64_mix
extern samp_vals
extern samp_ids
extern tp_samp_max

section .rodata
rel_gguf:       db 'muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',0
opt_ids_file:   db '--ids-file',0
opt_check:      db '--check',0
opt_gemm:       db '--gemm',0
opt_tf:         db '--tf',0
m_tf:           db 'F:',0
opt_ar_gtt:     db '--ar-gtt',0
opt_ar_inbox:   db '--ar-inbox',0
opt_ar_p2p:     db '--ar-p2p',0
opt_ar_linear:  db '--ar-linear',0
m_ar_mode:      db 'MUSE-TP: all-reduce = ',0
m_ar_twoshot:   db 'two-shot through GTT',10,0
m_ar_p2p:       db 'one-shot into peer VRAM inboxes (P2P)',10,0
m_ar_gttinbox:  db 'one-shot through GTT inboxes',10,0
opt_no_dflash:  db '--no-dflash',0
rel_df_gguf:    db 'muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',0
m_df_acc:       db 'DFlash-2 accepted/drafted: ',0
m_df_timing:    db 'DFlash-2 rounds/draft_us/verify_us/inject_us: ',0
m_slash:        db '/',0
m_colon:        db ':',0
m_ctx:          db 'C:',0
m_slots_n:      db 'S:',0
m_ready:        db 'READY',10,0
m_spec:         db 'R:',0
m_done:         db 'D:',0
m_banner:       db '=== MUSE-GLIMMER-1.5-30B TENSOR-PARALLEL /dev/kfd ENGINE (TP=',0
m_banner2:      db ') ===',10,0
m_fail:         db 'MUSE-TP FAIL code=0x',0
m_ar_fail:      db 'MUSE-TP all-reduce error: rank/call/peer/slot = ',0
m_check_bad:    db 'MUSE-TP CHECK: residual differs on rank ',0
m_check_ok:     db 'MUSE-TP CHECK: all ranks bit-identical, forwards=',0
m_nl:           db 10,0
m_sp:           db ' ',0
m_tok:          db 'T:',0
m_pf_ms:        db 'Prefill time (ms): ',0
m_dec_tok:      db 'Decoded tokens: ',0
m_dec_ms:       db '  Decode time (ms): ',0
m_dec_tps:      db '  Speed (tok/s x100): ',0

; Exact IEEE-754 float32 table: 500000^(-2i/128) / (2*pi) for i = 0..63
align 16
rope_freq_table:
    dd 0x3E22F983, 0x3E04C310, 0x3DD84CE5, 0x3DB033B7, 0x3D8F8986, 0x3D69DB12, 0x3D3E80C0, 0x3D1B2FDD
    dd 0x3CFCD601, 0x3CCDF6EB, 0x3CA7C841, 0x3C88ADA6, 0x3C5EAE57, 0x3C356659, 0x3C13C57A, 0x3BF0C117
    dd 0x3BC41F60, 0x3B9FC3CB, 0x3B8225AD, 0x3B540A4F, 0x3B2CBB4E, 0x3B0CB5CF, 0x3AE53FF8, 0x3ABAC03B
    dd 0x3A982169, 0x3A77DB34, 0x3A49E872, 0x3A247A4C, 0x3A05FC84, 0x39DA4B95, 0x39B1D3BB, 0x3990DC6A
    dd 0x396C0335, 0x39404287, 0x391C9E42, 0x38FF2AF3, 0x38CFDD33, 0x38A95464, 0x3889F058, 0x3860BC17
    dd 0x383712A2, 0x3815225E, 0x37F2F983, 0x37C5EE6C, 0x37A13D00, 0x378358F5, 0x3755FEF0, 0x372E5320
    dd 0x370E0206, 0x36E75D3B, 0x36BC7927, 0x36998897, 0x367A2464, 0x364BC526, 0x3625FEA1, 0x360738DB
    dd 0x35DC4EFA, 0x35B37794, 0x3592326E, 0x356E306E, 0x35420874, 0x351E1009, 0x3500C2B3, 0x34D1C7F8

; Kernel code arena: every kernel 256-byte aligned, registered once with
; kfd_mgpu_load_code and dispatched by its host descriptor address.
%macro KERNEL 2
    align 256
    %1:
    incbin %2
%endmacro
%defstr TP_NSTR MG_TP
%strcat TP_K_QKROPE "build/tp", TP_NSTR, "/k_qk_norm_rope_kv.bin"
%strcat TP_K_GQA "build/tp", TP_NSTR, "/k_gqa_gate_q8.bin"
%strcat TP_K_SWIGLU "build/tp", TP_NSTR, "/k_swiglu_q8.bin"
%strcat TP_K_SKV1 "build/tp", TP_NSTR, "/k_gqa_splitkv_s1.bin"
%strcat TP_K_SKV2 "build/tp", TP_NSTR, "/k_gqa_splitkv_s2.bin"
align 256
code:
    KERNEL k_embed,      "build/k_embed_q4k.bin"
    KERNEL k_rmsnorm,    "build/k_rmsnorm_q8.bin"
    KERNEL k_mm_b16,     "build/k_q4k_wmma_b16.bin"
    KERNEL k_mm_pf,      "build/k_q4k_wmma_pf.bin"
    KERNEL k_mm_sk,      "build/k_q4k_wmma_sk.bin"
    KERNEL k_mm_pfgu,    "build/k_q4k_wmma_pf_gu.bin"
    KERNEL k_qkrope,     TP_K_QKROPE
    KERNEL k_gqa,        TP_K_GQA
    KERNEL k_swiglu,     TP_K_SWIGLU
    KERNEL k_skv1,       TP_K_SKV1
    KERNEL k_skv2,       TP_K_SKV2
    KERNEL k_ar,         "build/k_ar_sandwich_q8.bin"
    KERNEL k_lmhead,     "build/k_lmhead_q4k_argmax.bin"
    KERNEL k_argmax,     "build/k_argmax_partials.bin"
    KERNEL k_topk1,      "build/k_df_topk16_s1.bin"
    KERNEL k_topk2,      "build/k_df_topk16_s2.bin"
    KERNEL k_row_nll,    "build/k_row_nll.bin"
    KERNEL k_lsample,    "build/k_logit_sample.bin"
align 256
code_end:

section .bss
alignb 64
g_sh:           resq 1          ; shared coherent GTT
fw_rowcalls:    resq 1
fw_parity:      resd 1
fw_b:           resd 1
fw_lm_row:      resd 1
fw_lm_n:        resd 1
fw_pf_rows:     resd 1          ; leading prompt rows of the next forward (cooperative attention)
fw_pf_nseg:     resd 1          ; > 0: they form that many segments (one request each)
fw_pf_end:      resd MG_MAX_SLOTS ; end row of each segment
fw_nll:         resd 1          ; --tf: LM rows [0, fw_nll) get the per-rank log-sum-exp + forced logit
fw_count:       resd 1
cli_check:      resd 1
cli_gemm:       resd 1          ; B <= 16 kernel choice: bit 0 qkvg, 1 o, 3 down -> k_q4k_wmma_sk; bit 2 gu -> fused pf_gu
gm_sk:          resd 1          ; next gemm() call uses k_q4k_wmma_sk at B <= 16
cli_ar:         resd 1          ; 0 default (GTT two-shot), 1 --ar-gtt, 2 --ar-inbox, 3 --ar-p2p
cli_ar_linear:  resd 1          ; --ar-linear: add the ranks left to right (perturbation control)
g_ar_flags:     resd 1
g_ar_slots:     resq 1
g_samp:         resq 1          ; shared GTT: per rank SAMP_RANK_BYTES of k_logit_sample rows          ; shared slots, or the inbox table (flags bit 1)
alignb 4096
neg0_buf:       resd 0x40000    ; 1 MiB of -0.0
cli_no_dflash:  resd 1
srv_mode:       resd 1          ; 1: tokens go out as T:<rid>:<tok>
srv_rid:        resd 1
srv_eof:        resd 1
srv_pending:    resd 1          ; an ADD frame read while a request was running
srv_frame:      resb 48
srv_pfd:        resq 1
hex8_buf:       resb 16
pending_ids:    resd MG_MAX_SEQ
fw_taps:        resd 1          ; rank 0 saves the DFlash-2 taps in this forward
fw_lm:          resd 1          ; 0 none, 1 row fw_lm_row, 2 every row -> out_ids, 3 sample row
samp_params:    resd 4          ; f32 temp (0 = greedy), f32 top_p, u32 top_k, f32 min_p
samp_rng:       resq 1          ; u64 splitmix64 state (follows samp_params)
out_ids:        resd 64
out_v1:         resd 64          ; per-row top-1 / top-2 logits (multi-row LM head)
out_v2:         resd 64
cli_tf_n:       resd 1           ; --tf N: last N ids of --ids-file are teacher-forced
df_tot_acc:     resq 1
df_tot_dft:     resq 1
df_tot_rnd:     resq 1
df_draft_us:    resq 1
df_verify_us:   resq 1
df_inject_us:   resq 1
ts_df0:         resq 2
ts_df1:         resq 2
ts_df2:         resq 2
ts_df3:         resq 2
df_gguf_buf:    resb 512
cli_max_new:    resd 1
cli_ids_path:   resq 1
row_call:       resd TP_BMAX    ; per-row AR call counters (host copy)
prompt_ids:     resd MG_MAX_SEQ
gguf_path_buf:  resb 512
dec_buf:        resb 32
ts_t0:          resq 2
ts_t1:          resq 2
ts_t2:          resq 2
alignb 64
check_ref:      resb 26624
check_buf:      resb 26624

%include "model_paths.inc"

section .text
global _start
global g_sh
global g_ar_slots
global g_ar_flags
global tp_ar_bases

; print_dec(rdi = u64)
print_dec:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov rcx,10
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

parse_u32_zstr:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; diff_time_ms(rdi = ts_start, rsi = ts_end) -> rax
diff_time_ms:
    mov rax,[rsi]
    sub rax,[rdi]
    imul rax,rax,1000
    mov rcx,[rsi+8]
    sub rcx,[rdi+8]
    push rax
    mov rax,rcx
    cqo
    mov rcx,1000000
    idiv rcx
    pop rdx
    add rax,rdx
    ret

; fail_exit(rdi = code)
fail_exit:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    and rsp,-16
    call kfd_mgpu_fini
    mov edi,1
    mov eax,SYS_exit
    syscall

; ----------------------------------------------------------------------------
; Dispatch helpers for the current rank r12 (TPRank).
; KA r9: allocate one kernarg record. ENQ: enqueue (ecx = grid, r9 = kernarg).
; ----------------------------------------------------------------------------
%macro KA 0
    mov r9,[r12+TPRank.ka_ptr]
    add qword [r12+TPRank.ka_ptr],KA_BYTES
%endmacro

%macro ENQ 3                    ; kernel, block, lds
    mov edi,[r12+TPRank.idx]
    lea rsi,[%1]
    mov rdx,r9
    mov r8d,%2
    mov r9d,%3
    call kfd_mgpu_enqueue
    test rax,rax
    js enq_fail
%endmacro

enq_fail:
    mov rdi,0xE020
    jmp fail_exit

; gemm(rdi = y, rsi = W, rdx = x_q8, ecx = M, r8d = K, r10d = B) on rank r12
gemm:
    push rbx
    mov ebx,ecx
    KA
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],r10d
    lea eax,[rbx*4]
    mov [r9+0x24],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r9+0x28],eax
    mov dword [r9+0x2C],0
    cmp r10d,MG_MAX_B
    ja .pf
    cmp dword [gm_sk],0
    jne .sk
    lea ecx,[rbx*2]             ; (M / 64) * 128
    ENQ k_mm_b16, 128, 5120
    pop rbx
    ret
.sk:
    mov dword [gm_sk],0
    mov dword [r9+0x30],0
    lea ecx,[rbx+127]
    shr ecx,7
    shl ecx,8
    ENQ k_mm_sk, 256, 21504
    pop rbx
    ret
.pf:
    mov dword [gm_sk],0
    lea eax,[r10d+63]
    shr eax,6
    lea ecx,[rbx+127]
    shr ecx,7
    shl ecx,8
    imul ecx,eax
    ENQ k_mm_pf, 256, 21504
    pop rbx
    ret

; ar(rbp = layer, ebx = call offset, rsi = post_w, rdx = pre_w) on rank r12
ar_sandwich:
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_X]
    mov [r9+0x00],rax
    lea rax,[r13+TA_SUB]
    mov [r9+0x08],rax
    mov rcx,[g_ar_slots]
    mov [r9+0x10],rcx
    mov rax,[g_sh]
    lea rcx,[rax+SH_AR_STATUS]
    mov [r9+0x18],rcx
    mov dword [r9+0x20],MG_D_MODEL
    mov dword [r9+0x24],TP_N
    mov eax,[r12+TPRank.idx]
    mov [r9+0x28],eax
    mov [r9+0x2C],ebx
    mov dword [r9+0x30],0
    mov eax,[g_ar_flags]
    mov [r9+0x34],eax
    mov [r9+0x38],rsi
    mov [r9+0x40],rdx
    lea rax,[r13+TA_X_Q8]
    mov [r9+0x48],rax
    xor eax,eax
    cmp dword [fw_taps],0
    je .tap
    test ebx,1
    jz .tap
    lea eax,[r14-1]             ; il - 1 = 0, 12, 24, 36, 48 -> tap 0..4
    xor edx,edx
    mov ecx,12
    div ecx
    test edx,edx
    jnz .no_tap
    cmp eax,4
    ja .no_tap
    imul rax,rax,MG_TAP_STRIDE
    mov ecx,[r12+TPRank.idx]
    lea rdx,[dft_act_r]
    add rax,[rdx+rcx*8]         ; this rank's drafter slab
    add rax,ACT_TAPS
    jmp .tap
.no_tap:
    xor eax,eax
.tap:
    mov [r9+0x50],rax
    mov rax,[fw_rowcalls]
    mov [r9+0x58],rax
    mov eax,[fw_b]
    mov [r9+0x60],eax
    mov dword [r9+0x64],0
    imul ecx,eax,832
    ENQ k_ar, 832, 26656
    ret

; emit_embed(r12 = rank): embedding + layer-0 pre-norm
emit_embed:
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_X]
    mov [r9+0x00],rax
    mov rax,[r12+TPRank.tok_embd]
    mov [r9+0x08],rax
    mov rax,[g_sh]
    add rax,SH_TOK_IDS
    mov [r9+0x10],rax
    mov dword [r9+0x18],1
    mov dword [r9+0x1C],0
    mov ecx,[fw_b]
    shl ecx,8
    ENQ k_embed, 256, 26656
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r13+TA_X]
    mov [r9+0x08],rax
    mov rax,[r12+TPRank.layers+MGLayer.attn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    mov qword [r9+0x20],0
    mov ecx,[fw_b]
    shl ecx,8
    ENQ k_rmsnorm, 256, 32
    ret

; emit_layer(r12 = rank, r14d = il)
emit_layer:
    push rbx
    push rbp
    push r13
    imul rbp,r14,MGLayer_size
    lea rbp,[r12+TPRank.layers+rbp]
    mov r13,[r12+TPRank.act]

    ; Q + K + V + Gate
    mov eax,[cli_gemm]
    and eax,1
    mov [gm_sk],eax
    lea rdi,[r13+TA_QKVG]
    mov rsi,[rbp+MGLayer.attn_qkvg]
    lea rdx,[r13+TA_X_Q8]
    mov ecx,TP_QKVG
    mov r8d,MG_D_MODEL
    mov r10d,[fw_b]
    call gemm

    ; QK-RMSNorm + RoPE (SWA) + F16 KV store
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_QKVG]
    mov [r9+0x00],rax
    mov rax,[rbp+MGLayer.k_cache]
    mov [r9+0x08],rax
    mov rax,[rbp+MGLayer.v_cache]
    mov [r9+0x10],rax
    mov rax,[rbp+MGLayer.attn_q_norm]
    mov [r9+0x18],rax
    mov rax,[rbp+MGLayer.attn_k_norm]
    mov [r9+0x20],rax
    lea rax,[r13+TA_ROPE_FREQ]
    mov [r9+0x28],rax
    mov rax,[g_sh]
    add rax,SH_ROW_META
    mov [r9+0x30],rax
    mov eax,[rbp+MGLayer.is_swa]
    mov [r9+0x38],eax
    mov edx,TP_FULL_BYTES
    test eax,eax
    jz .sb1
    mov edx,TP_SWA_BYTES
.sb1:
    mov [r9+0x3C],edx
    mov ecx,[fw_b]
    shl ecx,MG_L_QKR_SH + 5
    ENQ k_qkrope, 32, 0

    ; GQA SDPA + sigmoid gate + Q8_1 (split-KV flash attention)
    call emit_splitkv

    ; O projection (partial over this rank's heads)
    mov eax,[cli_gemm]
    shr eax,1
    and eax,1
    mov [gm_sk],eax
    mov r13,[r12+TPRank.act]
    lea rdi,[r13+TA_SUB]
    mov rsi,[rbp+MGLayer.attn_o]
    lea rdx,[r13+TA_ATTN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,TP_QL
    mov r10d,[fw_b]
    call gemm

    ; all-reduce + post-attn norm + residual + pre-FFN norm + Q8_1
    lea ebx,[r14*2]
    mov rsi,[rbp+MGLayer.post_attn_norm]
    mov rdx,[rbp+MGLayer.ffn_norm]
    call ar_sandwich

    ; FFN gate + up (this rank's superblocks)
    cmp dword [fw_b],MG_MAX_B
    ja .ffn_fused
    test dword [cli_gemm],4
    jnz .ffn_fused
    mov r13,[r12+TPRank.act]
    lea rdi,[r13+TA_FFN_GU]
    mov rsi,[rbp+MGLayer.ffn_gu]
    lea rdx,[r13+TA_X_Q8]
    mov ecx,TP_GU
    mov r8d,MG_D_MODEL
    mov r10d,[fw_b]
    call gemm

    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r13+TA_FFN_GU]
    mov [r9+0x08],rax
    mov ecx,[fw_b]
    imul ecx,ecx,TP_FSB * 256
    ENQ k_swiglu, 256, 0
    jmp .ffn_down
.ffn_fused:
    ; B > 16: fused gate+up GEMM + SwiGLU + Q8_1
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_FFN_Q8]
    mov [r9+0x00],rax
    mov rax,[rbp+MGLayer.ffn_gu]
    mov [r9+0x08],rax
    lea rax,[r13+TA_X_Q8]
    mov [r9+0x10],rax
    mov dword [r9+0x18],TP_GU
    mov dword [r9+0x1C],MG_D_MODEL
    mov eax,[fw_b]
    mov [r9+0x20],eax
    mov dword [r9+0x24],TP_FL / 32 * 40
    mov dword [r9+0x28],MG_D_Q8_BYTES
    mov dword [r9+0x2C],0
    add eax,63
    shr eax,6
    imul ecx,eax,(TP_GU / 128) * 256
    ENQ k_mm_pfgu, 256, 21504
.ffn_down:

    ; FFN down (partial over this rank's superblocks)
    mov eax,[cli_gemm]
    shr eax,3
    and eax,1
    mov [gm_sk],eax
    mov r13,[r12+TPRank.act]
    lea rdi,[r13+TA_SUB]
    mov rsi,[rbp+MGLayer.ffn_down]
    lea rdx,[r13+TA_FFN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,TP_FL
    mov r10d,[fw_b]
    call gemm

    ; all-reduce + post-FFN norm + residual + next pre-norm + Q8_1
    lea ebx,[r14*2+1]
    mov rsi,[rbp+MGLayer.post_ffn_norm]
    mov rdx,[r12+TPRank.output_norm]
    cmp r14d,MG_N_LAYER - 1
    je .last
    mov rdx,[rbp+MGLayer_size+MGLayer.attn_norm]
.last:
    call ar_sandwich

    pop r13
    pop rbp
    pop rbx
    ret

; emit_splitkv(r12 = rank, rbp = layer): split-KV flash GQA (stage 1 + merge,
; gate and Q8_1). Prompt rows [0, fw_pf_rows) take cooperative 8-row blocks
; with a fixed split count (one pass on SWA layers, four on global layers);
; the other rows (decode and DFlash-2 verify) take the per-row path with 64
; splits, each covering a span fixed by the row's own position. A row's
; result therefore does not depend on the batch it runs in. Prompt rows of
; several requests (fw_pf_nseg segments) take one dispatch per segment, so
; every 8-row block, including a prompt's partial tail block, is the one a
; solo prefill would form.
emit_splitkv:
    push rbx
    push r14
    push r15
    sub rsp,8
    cmp dword [fw_pf_rows],0
    je .decode
    xor r14d,r14d               ; start row
    mov dword [rsp],0           ; segment
.seg:
    mov r15d,[fw_pf_rows]
    cmp dword [fw_pf_nseg],0
    je .one
    mov eax,[rsp]
    lea rcx,[fw_pf_end]
    mov r15d,[rcx+rax*4]
.one:
    sub r15d,r14d
    xor ebx,ebx
    cmp dword [rbp+MGLayer.is_swa],0
    jne .pf
    mov ebx,2
.pf:
    xor eax,eax                 ; flags
    call skv_dispatch
    add r14d,r15d
    inc dword [rsp]
    mov eax,[rsp]
    cmp eax,[fw_pf_nseg]
    jb .seg
.decode:
    mov r14d,[fw_pf_rows]
    mov r15d,[fw_b]
    sub r15d,r14d
    jz .done
    mov ebx,6
    mov eax,1                   ; no cooperative blocks
    call skv_dispatch
.done:
    add rsp,8
    pop r15
    pop r14
    pop rbx
    ret

; skv_dispatch(r14d = first row, r15d = rows, ebx = log2 splits, eax = s1 flags)
skv_dispatch:
    push rax
    mov r13,[r12+TPRank.act]
    KA
    pop rax
    mov [r9+0x40],eax
    lea rax,[r13+TA_ATT_O]
    mov [r9+0x00],rax
    mov eax,r14d
    imul rax,rax,TP_QKVG * 4
    lea rax,[r13+TA_QKVG+rax]
    mov [r9+0x08],rax
    mov rax,[rbp+MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp+MGLayer.v_cache]
    mov [r9+0x18],rax
    mov rax,[g_sh]
    lea rax,[rax+SH_ROW_META+r14*8]
    mov [r9+0x20],rax
    mov eax,[rbp+MGLayer.is_swa]
    mov [r9+0x28],eax
    mov edx,TP_FULL_BYTES
    test eax,eax
    jz .sb
    mov edx,TP_SWA_BYTES
.sb:
    mov [r9+0x2C],edx
    mov [r9+0x30],r15d
    mov [r9+0x34],ebx
    lea rax,[r13+TA_ATT_ML]
    mov [r9+0x38],rax
    lea ecx,[r15+7]
    shr ecx,3                   ; row blocks of 8
%if TP_NKV == 2
    shl ecx,1                   ; x 2 KV heads
%endif
    shl ecx,8
    push rcx
    mov ecx,ebx
    pop rax
    shl eax,cl
    mov ecx,eax
    ENQ k_skv1, 256, 16384
    mov r13,[r12+TPRank.act]
    KA
    mov eax,r14d
    imul rax,rax,TP_NQ * 160
    lea rax,[r13+TA_ATTN_Q8+rax]
    mov [r9+0x00],rax
    mov eax,r14d
    imul rax,rax,TP_QKVG * 4
    lea rax,[r13+TA_QKVG+rax]
    mov [r9+0x08],rax
    lea rax,[r13+TA_ATT_O]
    mov [r9+0x10],rax
    lea rax,[r13+TA_ATT_ML]
    mov [r9+0x18],rax
    mov [r9+0x20],r15d
    mov edx,1
    mov ecx,ebx
    shl edx,cl
    mov [r9+0x24],edx
    mov ecx,r15d
    shl ecx,MG_L_QSH + 7        ; rows * NQ * 128
    ENQ k_skv2, 128, 0
    ret

; emit_lm(r12 = rank): fused LM head shard + argmax over this rank's rows
emit_lm:
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r13+TA_LM_PID]
    mov [r9+0x08],rax
    mov rax,[r12+TPRank.output_w]
    mov [r9+0x10],rax
    mov eax,[fw_lm_row]
    imul rax,rax,MG_D_Q8_BYTES
    lea rax,[r13+TA_X_Q8+rax]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    mov ecx,[r12+TPRank.lm_groups]
    shl ecx,5
    ENQ k_lmhead, 32, 0
    mov r13,[r12+TPRank.act]
    KA
    mov eax,[r12+TPRank.idx]
    shl eax,6
    mov rcx,[g_sh]
    lea rcx,[rcx+SH_OUT+rax]
    mov [r9+0x00],rcx
    add rcx,4
    mov [r9+0x08],rcx
    lea rax,[r13+TA_LM_PVAL]
    mov [r9+0x10],rax
    lea rax,[r13+TA_LM_PID]
    mov [r9+0x18],rax
    mov eax,[r12+TPRank.lm_groups]
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    mov ecx,32
    ENQ k_argmax, 32, 0
    ret

; emit_lm_sample(r12 = rank): logits of this rank's vocab rows for row
; fw_lm_row and their exact top candidates (k_logit_sample) into SH_SAMP
emit_lm_sample:
    mov r13,[r12+TPRank.act]
    lea rdi,[r13+TA_FFN_GU]
    mov rsi,[r12+TPRank.output_w]
    mov eax,[fw_lm_row]
    mov r10d,[fw_lm_n]
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r13+TA_X_Q8+rax]
    mov ecx,[r12+TPRank.lm_groups]
    shl ecx,6
    mov r8d,MG_D_MODEL
    push r10
    sub rsp,8
    call gemm
    add rsp,8
    pop r10
    mov r13,[r12+TPRank.act]
    KA
    mov eax,[r12+TPRank.idx]
    imul eax,eax,SAMP_RANK_BYTES
    mov rcx,[g_samp]
    add rcx,rax
    mov [r9+0x00],rcx
    lea rax,[rcx+0x10000]
    mov [r9+0x08],rax
    lea rax,[rcx+0x20000]
    mov [r9+0x10],rax
    lea rax,[r13+TA_FFN_GU]
    mov [r9+0x18],rax
    mov eax,[r12+TPRank.lm_groups]
    shl eax,6
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    mov ecx,r10d
    shl ecx,8
    ENQ k_lsample, 256, 3072
    ret

; samp_merge_row(edi = row, rsi = params: f32 temp, top_p, u32 top_k, f32 min_p,
; u64 rng) -> eax: merge the ranks' candidates of the row (global ids, at most
; SAMP_MAX_CAND per rank and TP_SAMP_MAX in total) and draw
samp_merge_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r14,rsi                 ; params
    mov r15d,edi                ; row
    lea r12,[tp_ranks]
    mov rbx,[g_samp]            ; rank base
    xor ebp,ebp                 ; merged count
    mov r13d,TP_N
    mov eax,0xFF800000
    movd xmm0,eax
    xor edx,edx                 ; global argmax
.rank:
    mov eax,r15d
    shl eax,4
    movss xmm1,[rbx+rax+0x20000] ; meta: max, argmax, count
    ucomiss xmm1,xmm0
    jbe .cands
    movaps xmm0,xmm1
    mov edx,[rbx+rax+0x20004]
    add edx,[r12+TPRank.lm_first]
.cands:
    mov ecx,[rbx+rax+0x20008]
    cmp ecx,SAMP_MAX_CAND
    jbe .cnt
    mov ecx,SAMP_MAX_CAND
.cnt:
    mov r10d,r15d
    shl r10d,11                 ; row * 512 * 4
    add r10,rbx
    xor r8d,r8d
.cp:
    cmp r8d,ecx
    jae .next
    cmp ebp,[tp_samp_max]       ; samp_vals / samp_ids are full (TP_SAMP_MAX entries)
    jae .next
    mov eax,[r10+r8*4]
    mov r9,samp_vals
    mov [r9+rbp*4],eax
    mov eax,[r10+0x10000+r8*4]
    add eax,[r12+TPRank.lm_first]
    mov r9,samp_ids
    mov [r9+rbp*4],eax
    inc ebp
    inc r8d
    jmp .cp
.next:
    add rbx,SAMP_RANK_BYTES
    add r12,TPRank_size
    dec r13d
    jnz .rank
    mov edi,ebp
    mov rsi,r14
    call tp_sample
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; emit_lm_multi(r12 = rank): logits of this rank's vocab rows for all B rows,
; then exact per-row top-16 (k_df_topk16_s1/s2) into SH_TOPK of this rank.
emit_lm_multi:
    mov r13,[r12+TPRank.act]
    lea rdi,[r13+TA_FFN_GU]
    mov rsi,[r12+TPRank.output_w]
    mov eax,[fw_lm_row]
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r13+TA_X_Q8+rax]
    mov ecx,[r12+TPRank.lm_groups]
    shl ecx,6
    mov r8d,MG_D_MODEL
    mov r10d,[fw_lm_n]
    call gemm
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_ATT_ML]
    mov [r9+0x00],rax
    add rax,0x80000
    mov [r9+0x08],rax
    lea rax,[r13+TA_FFN_GU]
    mov [r9+0x10],rax
    mov eax,[r12+TPRank.lm_groups]
    shl eax,6
    mov [r9+0x18],eax
    mov dword [r9+0x1C],0
    mov ecx,[fw_lm_n]
    shl ecx,14                  ; rows * 64 * 256
    ENQ k_topk1, 256, 6144
    mov r13,[r12+TPRank.act]
    KA
    mov eax,[r12+TPRank.idx]
    shl eax,13
    mov rcx,[g_sh]
    lea rcx,[rcx+SH_TOPK+rax]
    mov [r9+0x00],rcx
    add rcx,0x1000
    mov [r9+0x08],rcx
    lea rax,[r13+TA_ATT_ML]
    mov [r9+0x10],rax
    add rax,0x80000
    mov [r9+0x18],rax
    mov ecx,[fw_lm_n]
    shl ecx,8
    ENQ k_topk2, 256, 10240
    cmp dword [fw_nll],0
    je .no_nll
    ; rows [0, fw_nll): log-sum-exp over this rank's vocab rows and the logit of
    ; the forced token (local index, 0 when another rank owns it)
    mov r13,[r12+TPRank.act]
    KA
    lea rax,[r13+TA_FFN_GU]
    mov [r9+0x00],rax
    mov eax,[r12+TPRank.idx]
    shl eax,13
    mov rcx,[g_sh]
    lea rcx,[rcx+SH_TOPK+rax]
    lea rax,[rcx+0x800]
    mov [r9+0x08],rax
    lea rax,[rcx+0x1800]
    mov [r9+0x10],rax
    mov eax,[r12+TPRank.lm_groups]
    shl eax,6
    mov [r9+0x18],eax
    mov dword [r9+0x1C],0
    mov ecx,[fw_nll]
    shl ecx,8                   ; one 256-thread WG per row
    ENQ k_row_nll, 256, 1040
.no_nll:
    ret

; tp_ar_bases(edi = B, esi = AR calls per row) -> rax = GPU-visible u32[B]
; call bases for the next batch (double-buffered; each buffer is consumed by a
; synchronized batch before it is rewritten). A row's counter wraps at
; 0xC0000000 = 3 * 2^30: the kernel's slot (call % 3) stays continuous across
; the wrap, and base + call offset (< TP_AR_PER_FWD) never overflows u32.
tp_ar_bases:
    mov rax,[g_sh]
    mov ecx,[fw_parity]
    xor dword [fw_parity],1
    shl ecx,11
    lea r8,[rax+SH_ROW_CALLS+rcx]
    xor ecx,ecx
.rc:
    lea rdx,[row_call]
    mov eax,[rdx+rcx*4]
    mov [r8+rcx*4],eax
    add eax,esi
    cmp eax,0xC0000000
    jb .keep
    sub eax,0xC0000000
.keep:
    mov [rdx+rcx*4],eax
    inc ecx
    cmp ecx,edi
    jb .rc
    sfence
    mov rax,r8
    ret

; tp_lm_row(edi = row, rsi = sampling params or 0) -> eax: LM head on one row of
; the last forward's final hidden state (still in TA_X_Q8): greedy argmax, or a
; draw with the given parameters (f32 temp, top_p, u32 top_k, f32 min_p, u64 rng)
tp_lm_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [fw_lm_row],edi
    mov dword [fw_lm_n],1
    mov r14,rsi
    mov r15d,1
    test rsi,rsi
    jz .m
    cmp dword [rsi],0
    je .m
    mov r15d,3
.m:
    mov [fw_lm],r15d
    lea r12,[tp_ranks]
    mov ebx,TP_N
.rk:
    mov rax,[r12+TPRank.ka_base]
    mov [r12+TPRank.ka_ptr],rax
    cmp r15d,3
    je .s
    call emit_lm
    jmp .n
.s:
    call emit_lm_sample
.n:
    add r12,TPRank_size
    dec ebx
    jnz .rk
    call kfd_mgpu_sync_all
    test rax,rax
    js .fail
    cmp r15d,3
    jne .argmax
    xor edi,edi
    mov rsi,r14
    call samp_merge_row
    jmp .out
.argmax:
    lea r12,[tp_ranks]
    mov rbx,[g_sh]
    add rbx,SH_OUT
    mov ecx,TP_N
    mov eax,0xFF800000
    movd xmm0,eax
    xor eax,eax
.am:
    movss xmm1,[rbx+4]
    ucomiss xmm1,xmm0
    jbe .am_next
    movaps xmm0,xmm1
    mov eax,[rbx]
    add eax,[r12+TPRank.lm_first]
.am_next:
    add rbx,64
    add r12,TPRank_size
    dec ecx
    jnz .am
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail:
    mov rdi,0xE001
    jmp fail_exit

; ============================================================================
; tp_forward(edi = B, esi = lm mode, edx = lm_row) -> eax = argmax token
; lm mode 0: no LM head; 1: row lm_row (eax); 2: rows lm_row..B-1 -> out_ids[0..];
; 3: sample row lm_row (samp_params); 4: candidates of rows lm_row..B-1 in g_samp.
; Expects SH_TOK_IDS[0..B-1] and SH_ROW_META[0..B-1] filled.
; ============================================================================
tp_forward:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [fw_b],edi
    mov [fw_lm_row],edx
    mov r15d,esi
    mov [fw_lm],esi
    mov eax,1                   ; LM rows: [lm_row, B) for modes 2 and 4, else one
    cmp esi,2
    je .lmn
    cmp esi,4
    jne .lmn1
.lmn:
    mov eax,edi
    sub eax,edx
.lmn1:
    mov [fw_lm_n],eax

    ; per-row AR call bases
    mov edi,[fw_b]
    mov esi,TP_AR_PER_FWD
    call tp_ar_bases
    mov [fw_rowcalls],rax

    ; reset kernarg rings, embed
    lea r12,[tp_ranks]
    mov ebx,TP_N
.r0:
    mov rax,[r12+TPRank.ka_base]
    mov [r12+TPRank.ka_ptr],rax
    call emit_embed
    add r12,TPRank_size
    dec ebx
    jnz .r0

    xor r14d,r14d
.layer:
    lea r12,[tp_ranks]
    mov ebx,TP_N
.rl:
    call emit_layer
    add r12,TPRank_size
    dec ebx
    jnz .rl
    call kfd_mgpu_kick_all
    inc r14d
    cmp r14d,MG_N_LAYER
    jb .layer

    test r15d,r15d
    jz .sync
    lea r12,[tp_ranks]
    mov ebx,TP_N
.rlm:
    cmp r15d,2
    je .rlm_multi
    cmp r15d,3
    jae .rlm_sample
    call emit_lm
    jmp .rlm_next
.rlm_sample:
    call emit_lm_sample
    jmp .rlm_next
.rlm_multi:
    call emit_lm_multi
.rlm_next:
    add r12,TPRank_size
    dec ebx
    jnz .rlm
.sync:
    mov dword [fw_pf_rows],0    ; the next forward's prompt rows are set by its caller
    mov dword [fw_pf_nseg],0
    call kfd_mgpu_sync_all
    test rax,rax
    js .sync_fail
    mov rax,[g_sh]
    cmp dword [rax+SH_AR_STATUS],0
    jne .ar_fail
    inc dword [fw_count]
    cmp dword [cli_check],0
    je .no_check
    call check_ranks
.no_check:
    xor eax,eax
    test r15d,r15d
    jz .out
    cmp r15d,2
    je .merge_rows
    cmp r15d,4
    je .out                     ; per-row candidates left in g_samp
    cmp r15d,3
    jne .argmax1
    xor edi,edi
    lea rsi,[samp_params]
    call samp_merge_row
    jmp .out
.argmax1:

    ; distributed argmax: largest value, ties to the lowest vocab id (lowest rank)
    lea r12,[tp_ranks]
    mov rbx,[g_sh]
    add rbx,SH_OUT
    mov ecx,TP_N
    mov eax,0xFF800000
    movd xmm0,eax
    xor eax,eax
.am:
    movss xmm1,[rbx+4]
    ucomiss xmm1,xmm0
    jbe .am_next
    movaps xmm0,xmm1
    mov eax,[rbx]
    add eax,[r12+TPRank.lm_first]
.am_next:
    add rbx,64
    add r12,TPRank_size
    dec ecx
    jnz .am
    jmp .out

    ; per row: top-1 over the ranks' top-16 heads, ties to the lowest vocab id
.merge_rows:
    xor ebp,ebp
.mr_row:
    lea r12,[tp_ranks]
    mov rbx,[g_sh]
    add rbx,SH_TOPK
    mov ecx,TP_N
    mov eax,0xFF800000
    movd xmm0,eax
    movd xmm2,eax               ; second best value
    xor eax,eax
    mov edx,ebp
    shl edx,6                   ; row * 16 * 4
.mr_rank:
    movss xmm3,[rbx+rdx+4]      ; this rank's second value
    maxss xmm2,xmm3
    movss xmm1,[rbx+rdx]
    ucomiss xmm1,xmm0
    jbe .mr_lose
    maxss xmm2,xmm0             ; the old best becomes a runner-up
    movaps xmm0,xmm1
    mov eax,[rbx+rdx+0x1000]
    add eax,[r12+TPRank.lm_first]
    jmp .mr_next
.mr_lose:
    maxss xmm2,xmm1
.mr_next:
    add rbx,0x2000
    add r12,TPRank_size
    dec ecx
    jnz .mr_rank
    lea rcx,[out_ids]
    mov [rcx+rbp*4],eax
    lea rcx,[out_v1]
    movss [rcx+rbp*4],xmm0
    lea rcx,[out_v2]
    movss [rcx+rbp*4],xmm2
    inc ebp
    cmp ebp,[fw_lm_n]
    jb .mr_row
    xor eax,eax
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.sync_fail:
    mov rdi,0xE001
    jmp fail_exit
.ar_fail:
    mov rbx,rax
    lea rdi,[m_ar_fail]
    call kfd_print_str
%assign w 1
%rep 4
    mov edi,[rbx+SH_AR_STATUS+4*w]
    call kfd_print_hex64
    lea rdi,[m_sp]
    call kfd_print_str
%assign w w+1
%endrep
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xE002
    jmp fail_exit

; check_ranks: residual rows of every rank must equal rank 0's bitwise
check_ranks:
    push rbx
    push rbp
    push r12
    xor ebp,ebp                 ; row
.row:
    cmp ebp,[fw_b]
    jae .done
    lea r12,[tp_ranks]
    xor ebx,ebx
.rank:
    cmp ebx,TP_N
    jae .next_row
    mov edi,ebx
    lea rsi,[check_buf]
    test ebx,ebx
    jnz .dl
    lea rsi,[check_ref]
.dl:
    mov rdx,[r12+TPRank.act]
    imul eax,ebp,26624
    add rdx,rax
    mov ecx,26624
    call kfd_mgpu_download
    test rax,rax
    js .bad_dl
    test ebx,ebx
    jz .next_rank
    lea rsi,[check_buf]
    lea rdi,[check_ref]
    mov ecx,26624
    repe cmpsb
    jne .mismatch
.next_rank:
    inc ebx
    add r12,TPRank_size
    jmp .rank
.next_row:
    inc ebp
    jmp .row
.mismatch:
    lea rdi,[m_check_bad]
    call kfd_print_str
    mov edi,ebx
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xE003
    jmp fail_exit
.bad_dl:
    mov rdi,0xE004
    jmp fail_exit
.done:
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; run_cli(edi = n_prompt, esi = max_new)
; ============================================================================
emit_token:
    push rdi
    lea rdi,[m_tok]
    call kfd_print_str
    pop rdi
    cmp dword [srv_mode],0
    je .cli
    push rdi
    mov edi,[srv_rid]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    pop rdi
    call print_hex32
    lea rdi,[m_nl]
    jmp kfd_print_str
.cli:
    call kfd_print_hex64
    lea rdi,[m_nl]
    jmp kfd_print_str

; print_hex32(edi)
print_hex32:
    lea rsi,[hex8_buf]
    mov ecx,8
.lp:
    rol edi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,'a' - '0' - 10
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex8_buf]
    jmp kfd_print_str

; read_exact(edi = fd, rsi = buf, rdx = len) -> rax = len, 0 on EOF at 0, <0 error
read_exact:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    mov r14,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r14
    jae .ok
    mov edi,r12d
    lea rsi,[r13+rbx]
    mov rdx,r14
    sub rdx,rbx
    mov eax,SYS_read
    syscall
    test rax,rax
    js .out
    jz .eof
    add rbx,rax
    jmp .lp
.eof:
    test rbx,rbx
    jz .ok
    mov rax,-1
    jmp .out
.ok:
    mov rax,rbx
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; srv_read_add(rsi = ids buffer): rest of an ADD frame whose 8-byte header is
; in srv_frame -> srv_frame+8 = {n_prompt, max_new}, ids in the buffer.
; Returns eax = 1 ok, 0 rejected (frame drained, D:<rid>:0 written).
srv_read_add:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov edx,8
    cmp dword [srv_frame],3
    jne .hdr
    mov edx,32
.hdr:
    xor edi,edi
    lea rsi,[srv_frame+8]
    call read_exact
    test rax,rax
    jle .proto
    mov ebx,[srv_frame+8]       ; n_prompt
    mov r13d,ebx
    cmp ebx,MG_MAX_TOTAL
    jae .reject
    test ebx,ebx
    jz .reject
    cmp dword [srv_frame+12],0
    je .reject
    xor edi,edi
    mov rsi,r12
    mov edx,ebx
    shl rdx,2
    call read_exact
    test rax,rax
    jle .proto
    ; max_new = min(max_new, MG_MAX_TOTAL - n_prompt)
    mov eax,MG_MAX_TOTAL
    sub eax,ebx
    cmp [srv_frame+12],eax
    jbe .ok
    mov [srv_frame+12],eax
.ok:
    mov eax,1
    jmp .out
.reject:
    shl r13,2                   ; drain the ids so framing stays in sync
.drain:
    test r13,r13
    jz .drained
    mov rdx,r13
    cmp rdx,MG_MAX_SEQ * 4
    jbe .dsz
    mov rdx,MG_MAX_SEQ * 4
.dsz:
    sub r13,rdx
    xor edi,edi
    lea rsi,[pending_ids]
    call read_exact
    test rax,rax
    jle .proto
    jmp .drain
.drained:
    mov edi,[srv_frame+4]
    xor esi,esi
    call srv_emit_done
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret
.proto:
    mov rdi,0xE031
    jmp fail_exit

; srv_emit_done(edi = rid, esi = emitted) -> "D:<rid>:<n>"
srv_emit_done:
    push rbx
    push r12
    mov ebx,edi
    mov r12d,esi
    lea rdi,[m_done]
    call kfd_print_str
    mov edi,ebx
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r12
    pop rbx
    ret

; srv_poll() -> eax = 1 if the running request must stop (CANCEL of it, EOF)
srv_poll:
    push rbx
.again:
    mov dword [srv_pfd],0
    mov word [srv_pfd+4],POLLIN
    mov word [srv_pfd+6],0
    lea rdi,[srv_pfd]
    mov esi,1
    xor edx,edx
    mov eax,SYS_poll
    syscall
    test eax,eax
    jle .none
    cmp dword [srv_pending],0
    jne .none                   ; keep a queued ADD for later; at most one
    xor edi,edi
    lea rsi,[srv_frame]
    mov edx,8
    call read_exact
    test rax,rax
    jz .eof
    js .proto
    mov eax,[srv_frame]
    cmp eax,2
    je .cancel
    cmp eax,1
    je .add
    cmp eax,3
    jne .proto
.add:
    lea rsi,[pending_ids]
    call srv_read_add
    mov [srv_pending],eax
    jmp .again
.cancel:
    mov eax,[srv_frame+4]
    cmp eax,[srv_rid]
    jne .again
    mov eax,1
    pop rbx
    ret
.eof:
    mov dword [srv_eof],1
    mov eax,1
    pop rbx
    ret
.none:
    xor eax,eax
    pop rbx
    ret
.proto:
    mov rdi,0xE031
    jmp fail_exit

; srv_next() -> eax = n_prompt of the next request (ids in prompt_ids,
; max_new in [srv_frame+12], rid in srv_rid), 0 on EOF
srv_next:
    push rbx
    cmp dword [srv_pending],0
    je .read
    mov dword [srv_pending],0
    mov ecx,[srv_frame+8]
    lea rsi,[pending_ids]
    lea rdi,[prompt_ids]
    rep movsd
    jmp .got
.read:
    cmp dword [srv_eof],0
    jne .eof
    xor edi,edi
    lea rsi,[srv_frame]
    mov edx,8
    call read_exact
    test rax,rax
    jz .eof
    js .proto
    mov eax,[srv_frame]
    cmp eax,2
    je .read                    ; CANCEL of a finished request
    cmp eax,1
    je .add
    cmp eax,3
    jne .proto
.add:
    lea rsi,[prompt_ids]
    call srv_read_add
    test eax,eax
    jz .read
.got:
    ; sampling: cmd=3 with temp > 0 (NaN/<= 0 -> greedy), seeded like SERVE_CB
    mov dword [samp_params],0
    cmp dword [srv_frame],3
    jne .greedy
    movss xmm0,[srv_frame+16]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .greedy
    mov eax,[srv_frame+16]
    mov [samp_params],eax
    mov eax,[srv_frame+20]
    mov [samp_params+4],eax
    mov eax,[srv_frame+24]
    mov [samp_params+8],eax
    mov eax,[srv_frame+28]
    mov [samp_params+12],eax
    mov rdi,[srv_frame+32]
    mov rax,0x9E3779B97F4A7C15
    xor rdi,rax
    call splitmix64_mix
    mov [samp_rng],rax
.greedy:
    mov eax,[srv_frame+4]
    mov [srv_rid],eax
    mov eax,[srv_frame+8]
    pop rbx
    ret
.eof:
    xor eax,eax
    pop rbx
    ret
.proto:
    mov rdi,0xE031
    jmp fail_exit

; now(rdi = timespec)
now:
    mov rsi,rdi
    mov edi,CLOCK_MONOTONIC
    mov eax,SYS_clock_gettime
    syscall
    ret

; diff_time_us(rdi = ts_start, rsi = ts_end) -> rax
diff_time_us:
    mov rax,[rsi]
    sub rax,[rdi]
    imul rax,rax,1000000
    mov rcx,[rsi+8]
    sub rcx,[rdi+8]
    push rax
    mov rax,rcx
    cqo
    mov rcx,1000
    idiv rcx
    pop rdx
    add rax,rdx
    ret

; copy_row_meta_df(ecx = rows): the drafter reads positions from its own arena
copy_row_meta_df:
    push rsi
    push rdi
    push rcx
    mov rsi,[g_sh]
    add rsi,SH_ROW_META
    mov rdi,[g_df_arena]
    add rdi,ARENA_ROW_META
    rep movsq
    pop rcx
    pop rdi
    pop rsi
    ret

run_cli:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12d,edi
    mov r13d,esi
    xor eax,eax
    mov [df_tot_acc],rax
    mov [df_tot_dft],rax
    mov [df_tot_rnd],rax
    mov [df_draft_us],rax
    mov [df_verify_us],rax
    mov [df_inject_us],rax
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t0]
    mov eax,SYS_clock_gettime
    syscall

    xor ebx,ebx                 ; pos
.pf:
    mov ecx,r12d
    sub ecx,ebx
    cmp ecx,TP_BMAX
    jbe .pf_fill
    mov ecx,TP_BMAX
.pf_fill:
    mov rbp,[g_sh]
    xor r8d,r8d
.f:
    lea r9d,[rbx+r8]
    mov r10d,[prompt_ids+r9*4]
    mov [rbp+SH_TOK_IDS+r8*4],r10d
    mov [rbp+SH_ROW_META+r8*8],r9d
    mov dword [rbp+SH_ROW_META+r8*8+4],0
    inc r8d
    cmp r8d,ecx
    jb .f
    ; DFlash-2: save and inject taps for prompt positions in the last 2048
    mov dword [fw_taps],0
    cmp dword [g_df_enabled],0
    je .pf_go
    lea eax,[rbx+rcx+2048]
    cmp eax,r12d
    jb .pf_go
    mov dword [fw_taps],1
    call copy_row_meta_df
.pf_go:
    lea edx,[rbx+rcx]
    xor esi,esi
    cmp edx,r12d
    sete sil                    ; LM head only on the final chunk
    jne .pf_lm
    cmp dword [samp_params],0
    je .pf_lm
    mov esi,3                   ; sampled request: draw the first token
.pf_lm:
    lea edx,[rcx-1]
    mov edi,ecx
    mov [fw_pf_rows],ecx
    push rcx
    sub rsp,8
    call tp_forward
    add rsp,8
    pop rcx
    mov r14d,eax
    cmp dword [fw_taps],0
    je .pf_next
    push rcx
    sub rsp,8
    mov edi,ecx
    call dflash_inject_taps
    add rsp,8
    pop rcx
    mov dword [fw_taps],0
.pf_next:
    add ebx,ecx
    cmp ebx,r12d
    jb .pf

    cmp dword [cli_tf_n],0
    jne run_cli_tf
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t1]
    mov eax,SYS_clock_gettime
    syscall

    xor r15d,r15d               ; emitted
.dec:
    cmp r15d,r13d
    jae .dec_done
    cmp r14d,MG_TOK_EOS
    je .dec_done
    cmp r14d,MG_TOK_EOT
    je .dec_done
    mov edi,r14d
    call emit_token
    inc r15d
    cmp r15d,r13d
    jae .dec_done
    cmp ebx,MG_MAX_TOTAL
    jae .dec_done
    cmp dword [srv_mode],0
    je .no_poll
    call srv_poll
    test eax,eax
    jnz .dec_done
.no_poll:
    cmp dword [g_df_enabled],0
    je .dec_b1
    cmp dword [samp_params],0
    jne .dec_b1
    lea eax,[rbx+DF_BLOCK_SIZE]
    cmp eax,MG_MAX_TOTAL
    ja .dec_b1
    mov eax,r13d
    sub eax,r15d
    cmp eax,2
    jb .dec_b1

    ; 1. draft DF_B - 1 tokens on rank 0
    lea rdi,[ts_df0]
    call now
    mov edi,r14d
    mov esi,ebx
    xor edx,edx
    call dflash_draft_block
    lea rdi,[ts_df1]
    call now
    lea rdi,[ts_df0]
    lea rsi,[ts_df1]
    call diff_time_us
    add [df_draft_us],rax

    ; 2. verify [anchor, drafts] in one B = DF_B forward on all ranks
    mov rbp,[g_sh]
    xor ecx,ecx
.vf:
    mov eax,r14d
    test ecx,ecx
    jz .vf_tok
    lea rax,[df_draft_ids]
    mov eax,[rax+rcx*4-4]
.vf_tok:
    mov [rbp+SH_TOK_IDS+rcx*4],eax
    lea eax,[rbx+rcx]
    mov [rbp+SH_ROW_META+rcx*8],eax
    mov dword [rbp+SH_ROW_META+rcx*8+4],0
    inc ecx
    cmp ecx,DF_BLOCK_SIZE
    jb .vf
    mov ecx,DF_BLOCK_SIZE
    call copy_row_meta_df
    mov dword [fw_taps],1
    mov edi,DF_BLOCK_SIZE
    mov esi,2
    xor edx,edx
    call tp_forward
    mov dword [fw_taps],0
    lea rdi,[ts_df2]
    call now
    lea rdi,[ts_df1]
    lea rsi,[ts_df2]
    call diff_time_us
    add [df_verify_us],rax

    ; 3. accepted prefix
    xor ecx,ecx
    lea rsi,[df_draft_ids]
.acc:
    cmp ecx,DF_N_DRAFT
    jae .acc_done
    mov eax,[out_ids+rcx*4]
    cmp eax,[rsi+rcx*4]
    jne .acc_done
    inc ecx
    jmp .acc
.acc_done:
    inc qword [df_tot_rnd]
    add [df_tot_acc],rcx
    add qword [df_tot_dft],DF_N_DRAFT

    ; 4. inject taps of the anchor and accepted drafts
    mov ebp,ecx
    lea edi,[rcx+1]
    call dflash_inject_taps
    lea rdi,[ts_df3]
    call now
    lea rdi,[ts_df2]
    lea rsi,[ts_df3]
    call diff_time_us
    add [df_inject_us],rax

    ; 5. emit accepted drafts; the next anchor is out_ids[n_accept]
    xor ecx,ecx
.em:
    cmp ecx,ebp
    jae .em_bonus
    mov r14d,[out_ids+rcx*4]
    inc ebx
    cmp r14d,MG_TOK_EOS
    je .dec_done
    cmp r14d,MG_TOK_EOT
    je .dec_done
    push rcx
    sub rsp,8
    mov edi,r14d
    call emit_token
    add rsp,8
    pop rcx
    inc r15d
    cmp r15d,r13d
    jae .dec_done
    cmp ebx,MG_MAX_TOTAL
    jae .dec_done
    inc ecx
    jmp .em
.em_bonus:
    mov r14d,[out_ids+rbp*4]
    inc ebx
    jmp .dec

.dec_b1:
    mov rbp,[g_sh]
    mov [rbp+SH_TOK_IDS],r14d
    mov [rbp+SH_ROW_META],ebx
    mov dword [rbp+SH_ROW_META+4],0
    mov edi,1
    mov esi,1
    cmp dword [samp_params],0
    je .b1_lm
    mov esi,3
.b1_lm:
    xor edx,edx
    call tp_forward
    mov r14d,eax
    inc ebx
    jmp .dec
.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t2]
    mov eax,SYS_clock_gettime
    syscall
    cmp dword [srv_mode],0
    je .cli_stats
    cmp qword [df_tot_rnd],0
    je .srv_done
    lea rdi,[m_spec]
    call kfd_print_str
    mov edi,[srv_rid]
    call print_hex32
%macro SRV_FIELD 1
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[%1]
    call print_hex32
%endmacro
    SRV_FIELD df_tot_rnd
    SRV_FIELD df_tot_acc
    SRV_FIELD df_tot_dft
    lea rdi,[m_nl]
    call kfd_print_str
.srv_done:
    mov edi,[srv_rid]
    mov esi,r15d
    call srv_emit_done
    jmp .ret
.cli_stats:

    lea rdi,[m_pf_ms]
    call kfd_print_str
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call diff_time_ms
    mov rdi,rax
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_dec_tok]
    call kfd_print_str
    mov edi,r15d
    call print_dec
    lea rdi,[m_dec_ms]
    call kfd_print_str
    lea rdi,[ts_t1]
    lea rsi,[ts_t2]
    call diff_time_ms
    mov rbp,rax
    mov rdi,rax
    call print_dec
    lea rdi,[m_dec_tps]
    call kfd_print_str
    xor eax,eax
    cmp r15d,2
    jb .tps
    test rbp,rbp
    jz .tps
    lea eax,[r15-1]
    imul rax,rax,100000
    xor edx,edx
    div rbp
.tps:
    mov rdi,rax
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str
    cmp qword [df_tot_dft],0
    je .no_df_stats
    lea rdi,[m_df_acc]
    call kfd_print_str
    mov rdi,[df_tot_acc]
    call print_dec
    lea rdi,[m_slash]
    call kfd_print_str
    mov rdi,[df_tot_dft]
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_df_timing]
    call kfd_print_str
    mov rdi,[df_tot_rnd]
    call print_dec
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,[df_draft_us]
    call print_dec
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,[df_verify_us]
    call print_dec
    lea rdi,[m_sp]
    call kfd_print_str
    mov rdi,[df_inject_us]
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str
.no_df_stats:
    cmp dword [cli_check],0
    je .ret
    lea rdi,[m_check_ok]
    call kfd_print_str
    mov edi,[fw_count]
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


    ; Teacher forcing (--tf N): the forced ids run through multi-row forwards in
    ; blocks of 16 rows (the last block holds the N % 16 remainder); per row
    ; "F:<argmax>:<top1 logit>:<top2 logit>" (hex), as the single-GPU CLI prints,
    ; then per rank ":<lse>:<logit of the next forced id>". Row i predicts the
    ; token after forced id i; the first line is the prefill argmax. The last
    ; forced id has no next id: its row ends after the top-2 logit, like the first
    ; line. (Part of run_cli: same stack frame and registers.)
run_cli_tf:
    mov edi,r14d
    xor esi,esi
    xor edx,edx
    call tf_line
    xor r15d,r15d               ; forced ids consumed
.tf_lp:
    mov r12d,[cli_tf_n]
    sub r12d,r15d               ; forced ids left
    jbe run_cli.ret
    lea r14d,[r12-1]            ; r14d = rows with a next forced id (all but the last forced id)
    cmp r12d,16
    jbe .tf_rows
    mov r12d,16                 ; r12d = B = min(16, left)
    mov r14d,16
.tf_rows:
    mov rbp,[g_sh]
    xor ecx,ecx
.tf_fill:
    lea edx,[rbx+r15]
    add edx,ecx
    mov [rbp+SH_ROW_META+rcx*8],edx
    mov dword [rbp+SH_ROW_META+rcx*8+4],0
    lea rax,[prompt_ids]
    mov eax,[rax+rdx*4]
    mov [rbp+SH_TOK_IDS+rcx*4],eax
    inc ecx
    cmp ecx,r12d
    jb .tf_fill
    ; forced next ids of rows [0, r14d) as per-rank local targets for k_row_nll
    xor ecx,ecx
    test r14d,r14d
    jz .tf_fwd                  ; 1-row last block: no next forced id
.tf_tgt:
    lea edx,[rbx+r15+1]
    add edx,ecx
    lea rax,[prompt_ids]
    mov edx,[rax+rdx*4]
    lea r8,[tp_ranks]
    mov rax,[g_sh]
    lea r9,[rax+SH_TOPK+0x800]
    xor r10d,r10d
.tf_rk:
    mov eax,edx
    sub eax,[r8+TPRank.lm_first]
    mov r11d,[r8+TPRank.lm_groups]
    shl r11d,6
    cmp eax,r11d
    jb .tf_own
    xor eax,eax
.tf_own:
    mov [r9+rcx*4],eax
    add r9,0x2000
    add r8,TPRank_size
    inc r10d
    cmp r10d,TP_N
    jb .tf_rk
    inc ecx
    cmp ecx,r14d
    jb .tf_tgt
.tf_fwd:
    ; B = 1..16 rows through the multi-row LM head (mode 2: logits + top-16 on
    ; every row, also for B = 1), k_row_nll on the rows with a target
    mov [fw_nll],r14d
    mov edi,r12d
    mov esi,2
    xor edx,edx
    call tp_forward
    mov dword [fw_nll],0
    xor r13d,r13d
.tf_pr:
    lea rax,[out_ids]
    mov edi,[rax+r13*4]
    lea rax,[out_v1]
    mov esi,[rax+r13*4]
    lea rax,[out_v2]
    mov edx,[rax+r13*4]
    call tf_line_nn
    cmp r13d,r14d
    jae .tf_pr_nl               ; last forced id: no NLL fields
    ; per rank ":<lse>:<logit>" (logit 0xffffffff where the rank does not own the id)
    xor ebp,ebp
.tf_rp:
    lea rdi,[m_colon]
    call kfd_print_str
    mov eax,ebp
    shl eax,13
    mov rcx,[g_sh]
    lea rcx,[rcx+SH_TOPK+0x1800+rax]
    mov edi,[rcx+r13*8]
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    imul rax,rbp,TPRank_size
    lea r8,[tp_ranks]
    add r8,rax
    lea edx,[rbx+r15+1]
    add edx,r13d
    lea rax,[prompt_ids]
    mov eax,[rax+rdx*4]         ; next forced id
    sub eax,[r8+TPRank.lm_first]
    mov ecx,[r8+TPRank.lm_groups]
    shl ecx,6
    mov edi,0xFFFFFFFF
    cmp eax,ecx
    jae .tf_nown
    mov eax,ebp
    shl eax,13
    mov rcx,[g_sh]
    lea rcx,[rcx+SH_TOPK+0x1800+rax]
    mov edi,[rcx+r13*8+4]
.tf_nown:
    call kfd_print_hex64
    inc ebp
    cmp ebp,TP_N
    jb .tf_rp
.tf_pr_nl:
    lea rdi,[m_nl]
    call kfd_print_str
    inc r13d
    cmp r13d,r12d
    jb .tf_pr
    add r15d,r12d
    jmp .tf_lp

; tf_line(edi = id, esi = top1 bits, edx = top2 bits); tf_line_nn: no newline
tf_line:
    call tf_line_nn
    lea rdi,[m_nl]
    jmp kfd_print_str
tf_line_nn:
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
    mov r13d,edx
    lea rdi,[m_tf]
    call kfd_print_str
    mov edi,ebx
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r12d
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call kfd_print_hex64
    pop r13
    pop r12
    pop rbx
    ret

%ifdef TP_SERVE
%include "serve_tp.inc"
%endif

; ar_setup: choose the all-reduce exchange (see the header) and set
; g_ar_slots / g_ar_flags
%define AR_INBOX_BYTES  (TP_BMAX * SH_SLOT_ROW)
%define SH_INBOX_TAB    0x3100
ar_setup:
    push rbx
    push r12
    push r13
    mov rax,[g_sh]
    lea rcx,[rax+SH_SLOTS]
    mov [g_ar_slots],rcx
    mov dword [g_ar_flags],1
    lea r13,[m_ar_twoshot]
%if TP_N > 1
    cmp dword [cli_ar],2
    je .gtt_inbox
    cmp dword [cli_ar],3
    jne .done                   ; default: two-shot through GTT (P2P one-shot measured slower at TP4)
    ; P2P needs a link from every rank to every other rank
    xor ebx,ebx
.from:
    xor r12d,r12d
.to:
    cmp ebx,r12d
    je .next_to
    mov edi,ebx
    mov esi,r12d
    call kfd_mgpu_p2p
    test eax,eax
    jz .done
.next_to:
    inc r12d
    cmp r12d,TP_N
    jb .to
    inc ebx
    cmp ebx,TP_N
    jb .from
    ; VRAM inboxes, filled with -0 through uploads
    lea rdi,[neg0_buf]
    mov eax,0x80000000
    mov ecx,0x40000
    rep stosd
    xor ebx,ebx
.vram:
    mov edi,ebx
    mov rsi,AR_INBOX_BYTES
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .done                    ; no P2P memory: stay on GTT
    mov rcx,[g_sh]
    mov [rcx+SH_INBOX_TAB+rbx*8],rax
    mov r12,rax
    push rbp
    xor ebp,ebp
.fill:
    mov edi,ebx
    lea rsi,[r12+rbp]
    lea rdx,[neg0_buf]
    mov ecx,0x100000
    call kfd_mgpu_upload
    test rax,rax
    js .fill_fail
    add rbp,0x100000
    cmp rbp,AR_INBOX_BYTES
    jb .fill
    pop rbp
    inc ebx
    cmp ebx,TP_N
    jb .vram
    lea r13,[m_ar_p2p]
    jmp .table
.fill_fail:
    pop rbp
    jmp .done
.gtt_inbox:
    xor ebx,ebx
.gtt:
    mov rdi,AR_INBOX_BYTES
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .done
    mov rcx,[g_sh]
    mov [rcx+SH_INBOX_TAB+rbx*8],rax
    mov rdi,rax
    mov eax,0x80000000
    mov rcx,AR_INBOX_BYTES / 4
    rep stosd
    inc ebx
    cmp ebx,TP_N
    jb .gtt
    lea r13,[m_ar_gttinbox]
.table:
    mov rax,[g_sh]
    add rax,SH_INBOX_TAB
    mov [g_ar_slots],rax
    mov dword [g_ar_flags],3
%endif
.done:
    cmp dword [cli_ar_linear],0
    je .tree
    and dword [g_ar_flags],~1
.tree:
    lea rdi,[m_ar_mode]
    call kfd_print_str
    mov rdi,r13
    call kfd_print_str
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
_start:
    mov r12,[rsp]
    lea r13,[rsp+8]
    mov dword [cli_max_new],64
    mov dword [cli_gemm],15     ; default: sk for qkvg/o/down, fused pf_gu (measured best)
    mov rbx,1
.arg:
    cmp rbx,r12
    jae .args_done
    mov rdi,[r13+rbx*8]
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .a_ids
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13+rbx*8]
    call mp_set_model_dir
    inc rbx
    jmp .arg
.a_ids:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_ids_file]
    call mp_str_eq
    test eax,eax
    jz .a_check
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13+rbx*8]
    mov [cli_ids_path],rax
    inc rbx
    jmp .arg
.a_check:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_no_dflash]
    call mp_str_eq
    test eax,eax
    jz .a_check2
    mov dword [cli_no_dflash],1
    inc rbx
    jmp .arg
.a_check2:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_ar_gtt]
    call mp_str_eq
    test eax,eax
    jz .a_ar2
    mov dword [cli_ar],1
    inc rbx
    jmp .arg
.a_ar2:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_ar_p2p]
    call mp_str_eq
    test eax,eax
    jz .a_ar4
    mov dword [cli_ar],3
    inc rbx
    jmp .arg
.a_ar4:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_ar_linear]
    call mp_str_eq
    test eax,eax
    jz .a_ar5
    mov dword [cli_ar_linear],1
    inc rbx
    jmp .arg
.a_ar5:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_ar_inbox]
    call mp_str_eq
    test eax,eax
    jz .a_check4
    mov dword [cli_ar],2
    inc rbx
    jmp .arg
.a_check4:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_tf]
    call mp_str_eq
    test eax,eax
    jz .a_check5
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13+rbx*8]
    call parse_u32_zstr
    mov [cli_tf_n],eax
    inc rbx
    jmp .arg
.a_check5:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_gemm]
    call mp_str_eq
    test eax,eax
    jz .a_check6
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13+rbx*8]
    call parse_u32_zstr
    mov [cli_gemm],eax
    inc rbx
    jmp .arg
.a_check6:
    mov rdi,[r13+rbx*8]
    lea rsi,[opt_check]
    call mp_str_eq
    test eax,eax
    jz .a_num
    mov dword [cli_check],1
    inc rbx
    jmp .arg
.a_num:
    mov rdi,[r13+rbx*8]
    call parse_u32_zstr
    test eax,eax
    jz .a_next
    mov [cli_max_new],eax
.a_next:
    inc rbx
    jmp .arg
.args_done:
    lea rdi,[m_banner]
    call kfd_print_str
    mov edi,TP_N
    call print_dec
    lea rdi,[m_banner2]
    call kfd_print_str

    mov edi,TP_N
    call kfd_mgpu_init
    test rax,rax
    js .e_init
    lea rdi,[code]
    mov esi,code_end - code
    call kfd_mgpu_load_code
    test rax,rax
    js .e_init

    ; shared GTT: exchange area, kernarg rings, all-reduce slots (-0)
    mov rdi,SH_BYTES
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .e_alloc
    mov [g_sh],rax
    mov rdi,rax
    xor eax,eax
    mov rcx,SH_SLOTS / 8
    rep stosq
    mov eax,0x80000000
    mov rcx,(SH_BYTES - SH_SLOTS) / 4
    rep stosd
    call ar_setup
    mov rdi,TP_N * SAMP_RANK_BYTES
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .e_alloc
    mov [g_samp],rax

    lea rdi,[gguf_path_buf]
    lea rsi,[rel_gguf]
    call mp_resolve_path
    lea rdi,[gguf_path_buf]
    call tp_load_model

    ; per-rank activations, rope table, kernarg ring
    lea r12,[tp_ranks]
    xor ebx,ebx
.rk:
    mov edi,ebx
    mov rsi,TA_BYTES
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .e_alloc
    mov [r12+TPRank.act],rax
    mov edi,ebx
    lea rsi,[rax+TA_ROPE_FREQ]
    lea rdx,[rope_freq_table]
    mov ecx,256
    call kfd_mgpu_upload
    test rax,rax
    js .e_alloc
    mov eax,ebx
    shl eax,19                  ; SH_KA_BYTES
    add rax,[g_sh]
    add rax,SH_KA
    mov [r12+TPRank.ka_base],rax
    add r12,TPRank_size
    inc ebx
    cmp ebx,TP_N
    jb .rk

    ; DFlash-2 drafter on rank 0 (auto-enabled unless --no-dflash)
    cmp dword [cli_no_dflash],0
    jne .no_df
    lea rdi,[df_gguf_buf]
    lea rsi,[rel_df_gguf]
    call mp_resolve_path
    lea rdi,[df_gguf_buf]
    call dflash_load_model
    cmp dword [g_df_enabled],0
    je .no_df
    call dft_setup
    test rax,rax
    js .e_alloc
.no_df:

    ; prompt
    mov rsi,[cli_ids_path]
    test rsi,rsi
    jz .def_tok
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_ids
    mov r14,rax
    xor r12,r12
    mov r13,MG_MAX_TOTAL * 4
.rd:
    cmp r12,r13
    jae .rd_done
    mov edi,r14d
    lea rsi,[prompt_ids+r12]
    mov rdx,r13
    sub rdx,r12
    mov eax,SYS_read
    syscall
    test rax,rax
    js .e_ids
    jz .rd_done
    add r12,rax
    jmp .rd
.rd_done:
    cmp r12,4
    jb .e_ids
    shr r12,2
    mov edi,r14d
    mov eax,SYS_close
    syscall
    jmp .go
.def_tok:
    mov dword [prompt_ids],MG_TOK_BOS
    mov r12d,1
.go:
%ifdef TP_SERVE
    call run_cb_server
%else
    mov edi,r12d
    sub edi,[cli_tf_n]
    jbe .e_ids                  ; --tf N needs at least one prompt id before the forced ids
    mov esi,[cli_max_new]
    call run_cli
%endif
    call kfd_mgpu_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_args:
    mov rdi,0xE010
    jmp fail_exit
.e_init:
    mov rdi,0xE011
    jmp fail_exit
.e_alloc:
    mov rdi,0xE012
    jmp fail_exit
.e_ids:
    mov rdi,0xE013
    jmp fail_exit
