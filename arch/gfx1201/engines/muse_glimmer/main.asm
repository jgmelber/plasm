; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/main.asm
; Zero-Libc Muse-Glimmer-1.5-30B /dev/kfd Engine (gfx1201 + gfx1151)
;
; Modes (compile-time):
;   - Default (CLI): --ids-file <u32_file> [max_new], chunked B=16 prefill + B=1 decode
;   - -DSERVE_CB   : Continuous-Batching Parallel Decode Server (up to 16 concurrent slots!)
;     Multiplexed stdin/stdout protocol:
;       Startup -> "C:<max_total_hex>\n", "S:<max_slots_hex>\n", "READY\n"
;       Stdin frames (binary LE):
;         cmd=1 (ADD):    u32 1, u32 req_id, u32 n_prompt, u32 max_new, u32 ids[n_prompt]
;         cmd=2 (CANCEL): u32 2, u32 req_id
;       Stdout lines:
;         "T:<req_id_hex8>:<tok_hex8>\n"   emitted token for req_id
;         "D:<req_id_hex8>:<emitted_hex8>\n" request completed / cancelled
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"

%define MG_MAX_TOTAL    (MG_MAX_SEQ - DF_MAX_B)

; Kernel slot offsets in g_code_vram (16 KiB per slot -> 256 KiB total)
%define KSLOT_RMSNORM_Q8        0x00000
%define KSLOT_POSTNORM_RES      0x04000
%define KSLOT_Q4K_WMMA_B16      0x08000
%define KSLOT_QK_NORM_ROPE_KV   0x0C000
%define KSLOT_GQA_GATE_Q8       0x10000
%define KSLOT_SWIGLU_Q8         0x14000
%define KSLOT_LMHEAD_ARGMAX     0x18000
%define KSLOT_ARGMAX_PARTIALS   0x1C000
%define KSLOT_DF_CONCAT_Q8      0x20000
%define KSLOT_DF_BF16_MM        0x24000
%define KSLOT_DF_DYN_CONV_Q8    0x28000
%define KSLOT_DF_QK_ROPE_KV     0x2C000
%define KSLOT_DF_GQA_Q8         0x30000
%define KSLOT_DF_TOPK16_S1      0x34000
%define KSLOT_DF_TOPK16_S2      0x38000
%define KSLOT_Q4K_WMMA_PF       0x3C000
%define KSLOT_GQA_WMMA_PF       0x40000
%define KSLOT_GQA_SPLITKV_S1    0x44000
%define KSLOT_GQA_SPLITKV_S2    0x48000
%define KSLOT_Q4K_WMMA_PF_GU    0x4C000
%define KSLOT_EMBED_Q4K         0x50000
%define KSLOT_LOGIT_SAMPLE      0x54000
%define KSLOT_GQA_DEC_S1        0x58000
%define KSLOT_GQA_DEC_S2        0x5C000
%define KSLOT_Q4K_WMMA_SK       0x60000
%define KSLOT_GATHER_ROWS       0x64000
%define KSLOT_ROW_NLL           0x68000
%define KSLOT_GQA_WMMA_PF_I8    0x6C000
%define KSLOT_DF_BF16_MM_I8     0x70000
%define KSLOT_GQA_SPLITKV_S1_I8 0x74000
%define KSLOT_GQA_DEC_S1_I8       0x78000
%define KSLOT_QK_NORM_ROPE_KV_KV8 0x7C000
%define KSLOT_GQA_GATE_Q8_KV8     0x80000
%define KSLOT_GQA_WMMA_PF_KV8     0x84000
%define KSLOT_GQA_WMMA_PF_I8_KV8  0x88000
%define KSLOT_GQA_SPLITKV_S1_KV8  0x8C000
%define KSLOT_GQA_SPLITKV_S1_I8_KV8 0x90000
%define KSLOT_GQA_DEC_S1_KV8      0x94000
%define KSLOT_GQA_DEC_S1_I8_KV8   0x98000
%define KSLOT_CODE_SIZE           0x9C000       ; 624 KiB (39 slots x 16 KiB)
; -DGFX1151 (arch/gfx1151/tools/build_muse_glimmer.sh): gfx1151 has no k_q4k_wmma_sk,
; k_gqa_dec_sk_s1/_s2 or k_gather_rows (their slots stay empty). It keeps the forward
; of its own kernels: b16 GEMM + k_swiglu_q8 up to MG_MAX_B rows and pf above, k_gqa_gate_q8
; decode attention, coop Split-KV verify from pos0 512, the unpacked LM head and, with it,
; unmixed CB batches (a mixed step packs its LM rows with k_gather_rows).
%ifdef GFX1151
%ifndef MG_B16_MAX_B
%define MG_B16_MAX_B            MG_MAX_B
%endif
%ifndef MG_VERIFY_COOP_MIN_POS
%define MG_VERIFY_COOP_MIN_POS  512
%endif
%ifndef MG_CB_NO_MIXED
%define MG_CB_NO_MIXED
%endif
%if MG_O_LOG2_KSPLIT || MG_DOWN_LOG2_KSPLIT
%fatal "GFX1151: MG_O_LOG2_KSPLIT / MG_DOWN_LOG2_KSPLIT must be 0 (no split-K in the gfx1151 GEMMs)"
%endif
%endif
%ifndef MG_B16_MAX_B
%define MG_B16_MAX_B            0               ; B <= this: k_q4k_wmma_b16 + k_swiglu_q8 path
%endif
%define KSLOT_ARENA_SIZE        0x200000        ; 2 MiB
%define KA_STRIDE               96

; Slot states for continuous batching
%define SLOT_FREE       0
%define SLOT_PREFILL    1
%define SLOT_DECODE     2

; Per-slot control record (96 bytes per slot)
struc CBSlot
    .state:         resd 1      ; 0=FREE, 1=PREFILL, 2=DECODE
    .req_id:        resd 1
    .n_prompt:      resd 1
    .max_new:       resd 1
    .pf_pos:        resd 1      ; prompt tokens already prefilled
    .pos:           resd 1      ; current sequence position
    .emitted:       resd 1      ; output tokens emitted so far
    .last_tok:      resd 1      ; next token to feed in DECODE
    .prompt_ptr:    resq 1      ; pointer to slot's prompt_ids buffer
    .df_synced:     resd 1      ; 1 iff DFlash-2 KV cache is synced for this slot
    .df_attempts:   resd 1      ; DFlash-2 verify rounds for this request
    .df_acc:        resd 1      ; DFlash-2 accepted draft tokens
    .df_dft:        resd 1      ; DFlash-2 drafted tokens
    .temp:          resd 1      ; f32 sampling temperature (0.0 => greedy fast path!)
    .top_p:         resd 1      ; f32 nucleus cutoff (default 1.0)
    .top_k:         resd 1      ; u32 top-k cutoff (0 => disabled)
    .min_p:         resd 1      ; f32 min-p cutoff (default 0.0)
    .rng_state:     resq 1      ; u64 splitmix64 per-request PRNG state
    ._pad2:         resq 1
endstruc

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern muse_load_model
extern muse_embed_tokens
extern muse_embed_tokens_raw
extern g_layers
extern g_tok_embd_gpu
extern g_output_w
extern g_output_norm

extern dflash_load_model
extern dflash_select_walk
extern dflash_select_walk_n
extern g_df_enabled
extern g_df_layers
extern g_df_fc
extern g_df_enc_norm
extern g_df_out_norm
extern g_df_sel_hidden

section .rodata
rel_gguf:       db 'muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',0
rel_df_gguf:    db 'muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',0
opt_ids_file:   db '--ids-file',0
opt_no_dflash:  db '--no-dflash',0
opt_wmma_i8:     db '--wmma-i8',0
opt_wmma_i8_dec: db '--wmma-i8-decode',0
opt_kv8:         db '--kv8',0
env_wmma_i8_1:   db 'PLASM_WMMA_I8=1',0
env_wmma_i8_2:   db 'PLASM_WMMA_I8=2',0
env_wmma_i8_dec: db 'PLASM_WMMA_I8_DECODE=1',0
env_wmma_i8_0:   db 'PLASM_WMMA_I8=0',0
env_kv8_1:       db 'PLASM_KV8=1',0
env_kv8_0:       db 'PLASM_KV8=0',0
env_kld_dump:    db 'PLASM_KLD_DUMP=',0
m_wmma_i8_on:     db '[WMMA-I8] Enabled (INT8 WMMA attention + DFlash-2 BF16->INT8 GEMM)',10,0
m_wmma_i8_dec_on: db '[WMMA-I8] Decode-only mode (INT8 WMMA DFlash-2 GEMM; FP16 attention)',10,0
m_kv8_on:         db '[KV8] Enabled (8.5-bit affine KV cache: bits=8, group_size=64, 272 B/pos)',10,0
opt_tf:         db '--tf',0
m_tf:           db 'F:',0
m_banner:       db '=== MUSE-GLIMMER-1.5-30B PURE-NASM ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_fail:         db 'MUSE-KFD FAIL code=0x',0
m_nl:           db 10,0
m_colon:        db ':',0
m_ctx:          db 'C:',0
m_slots:        db 'S:',0
m_ready:        db 'READY',10,0
m_tok:          db 'T:',0
m_spec:         db 'R:',0
m_margin:       db 'M:',0
m_done:         db 'D:',0
m_pf_ms:        db 'Prefill time (ms): ',0
m_dec_tok:      db 'Decoded tokens: ',0
m_dec_ms:       db '  Decode time (ms): ',0
m_dec_tps:      db '  Speed (tok/s x100): ',0
m_df_acc:       db 'DFlash-2 accepted/drafted: ',0
m_df_timing:    db 'DFlash-2 rounds/draft_us/verify_us/inject_us: ',0
m_sp:           db ' ',0
m_slash:        db '/',0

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

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_K bk_rmsnorm_q8,       "build/k_rmsnorm_q8.bin"
INCBIN_K bk_postnorm_res,     "build/k_postnorm_res_prenorm_q8.bin"
INCBIN_K bk_q4k_wmma_b16,     "build/k_q4k_wmma_b16.bin"
INCBIN_K bk_qk_norm_rope_kv,     "build/k_qk_norm_rope_kv.bin"
INCBIN_K bk_qk_norm_rope_kv_kv8, "build/k_qk_norm_rope_kv_kv8.bin"
INCBIN_K bk_gqa_gate_q8,         "build/k_gqa_gate_q8.bin"
INCBIN_K bk_gqa_gate_q8_kv8,     "build/k_gqa_gate_q8_kv8.bin"
INCBIN_K bk_swiglu_q8,        "build/k_swiglu_q8.bin"
INCBIN_K bk_lmhead_argmax,    "build/k_lmhead_q4k_argmax.bin"
INCBIN_K bk_argmax_partials,  "build/k_argmax_partials.bin"
INCBIN_K bk_df_concat_q8,     "build/k_df_concat_q8.bin"
INCBIN_K bk_df_bf16_mm,       "build/k_df_bf16_mm.bin"
INCBIN_K bk_df_bf16_mm_i8,    "build/k_df_bf16_mm_i8.bin"
INCBIN_K bk_df_dyn_conv_q8,   "build/k_df_dyn_conv_q8.bin"
INCBIN_K bk_df_qk_rope_kv,    "build/k_df_qk_rope_kv.bin"
INCBIN_K bk_df_gqa_q8,        "build/k_df_noncausal_gqa_q8.bin"
INCBIN_K bk_df_topk16_s1,     "build/k_df_topk16_s1.bin"
INCBIN_K bk_df_topk16_s2,     "build/k_df_topk16_s2.bin"
INCBIN_K bk_q4k_wmma_pf,      "build/k_q4k_wmma_pf.bin"
INCBIN_K bk_gqa_wmma_pf,        "build/k_gqa_wmma_pf.bin"
INCBIN_K bk_gqa_wmma_pf_i8,     "build/k_gqa_wmma_pf_i8.bin"
INCBIN_K bk_gqa_wmma_pf_kv8,    "build/k_gqa_wmma_pf_kv8.bin"
INCBIN_K bk_gqa_wmma_pf_i8_kv8, "build/k_gqa_wmma_pf_i8_kv8.bin"
INCBIN_K bk_gqa_splitkv_s1,        "build/k_gqa_splitkv_s1.bin"
INCBIN_K bk_gqa_splitkv_s1_i8,     "build/k_gqa_splitkv_s1_i8.bin"
INCBIN_K bk_gqa_splitkv_s1_kv8,    "build/k_gqa_splitkv_s1_kv8.bin"
INCBIN_K bk_gqa_splitkv_s1_i8_kv8, "build/k_gqa_splitkv_s1_i8_kv8.bin"
INCBIN_K bk_gqa_splitkv_s2,   "build/k_gqa_splitkv_s2.bin"
INCBIN_K bk_q4k_wmma_pf_gu,   "build/k_q4k_wmma_pf_gu.bin"
INCBIN_K bk_embed_q4k,        "build/k_embed_q4k.bin"
%ifndef GFX1151
INCBIN_K bk_q4k_wmma_sk,      "build/k_q4k_wmma_sk.bin"
%endif
INCBIN_K bk_logit_sample,     "build/k_logit_sample.bin"
%ifndef GFX1151
INCBIN_K bk_gqa_dec_s1,        "build/k_gqa_dec_sk_s1.bin"
INCBIN_K bk_gqa_dec_s1_i8,     "build/k_gqa_dec_sk_s1_i8.bin"
INCBIN_K bk_gqa_dec_s1_kv8,    "build/k_gqa_dec_sk_s1_kv8.bin"
INCBIN_K bk_gqa_dec_s1_i8_kv8, "build/k_gqa_dec_sk_s1_i8_kv8.bin"
INCBIN_K bk_gqa_dec_s2,       "build/k_gqa_dec_sk_s2.bin"
INCBIN_K bk_gather_rows,      "build/k_gather_rows.bin"
%endif
INCBIN_K bk_row_nll,          "build/k_row_nll.bin"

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

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT
g_code_vram:    resq 1          ; 128 KiB executable VRAM
g_act:          resq 1          ; 9 MiB VRAM_PUBLIC activations
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring

gguf_path_buf:  resb 512
dec_buf:        resb 32
hex8_buf:       resb 16
ts_t0:          resq 2
ts_t1:          resq 2
ts_t2:          resq 2

; Batch descriptors for current step (up to MG_PF_CHUNK = 256 rows)
b_tok_ids:      resd MG_PF_CHUNK ; token id per row
b_row_slot:     resd MG_PF_CHUNK ; slot index per row
b_row_is_out:   resd MG_PF_CHUNK ; 1 if row produces an output token

; DFlash-2 & prefill runtime state
g_save_taps:    resd 1          ; 1 => save target layers [2,14,26,38,50] inputs into ACT_TAPS
g_is_prefill:   resd 1          ; 1 => pure prefill batch (BQ=8 Flash-GQA / Split-KV)
g_is_df_verify: resd 1          ; 1 => single-slot DFlash-2 verify (Split-KV Flash-GQA!)
g_want_logits:  resd 1          ; 1 => extract top-256..512 candidates into ARENA_SAMP_* for sampling
g_n_mixdec:     resd 1          ; decode rows appended after the prefill rows of a CB batch
g_fwd_b_save:   resd 1          ; muse_forward_cb: full B while the prefill rows are attended
g_dec_row0:     resd 1          ; dispatch_dec_attn: first attended row
g_lm_mode:      resd 1          ; CB LM head: 0 legacy, 1 rows 0..n-1, 2 gathered (ARENA_LM_ROW_IDX)
b_lm_g:         resd MG_PF_CHUNK ; CB gathered LM head: packed index of each output row
g_sampled_inline: resd 1        ; 1 => muse_forward_cb already sampled multi-row B>64 into ARENA_OUT_IDS
cli_no_dflash:  resd 1          ; 1 if --no-dflash passed
global g_wmma_i8
global g_kv8
g_wmma_i8:      resd 1          ; 1 if --wmma-i8 or PLASM_WMMA_I8=1
g_kv8:          resd 1          ; 1 if --kv8 or PLASM_KV8=1 (orthogonal 8.5-bit KV cache)
df_inp_ids:     resd DF_BLOCK_SIZE
df_draft_ids:   resd DF_N_DRAFT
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

%ifdef SERVE_CB
cb_slots:       resb MG_MAX_SLOTS * CBSlot_size
cb_prompts:     resd MG_MAX_SLOTS * MG_MAX_SEQ  ; 16 * 32K * 4B = 2 MiB host BSS
cb_pollfd:      resq 1          ; struct pollfd { i32 fd, i16 events, i16 revents }
cb_frame:       resb 48         ; cmd=1 (16B) or cmd=3 (40B) frame header
cb_active:      resd 1
cb_eof:         resd 1
cb_pf_budget:   resd 1          ; prefill rows allowed in this step (MG_PF_CHUNK - decode rows)
cb_pf_rows:     resd 1          ; prefill rows packed in this step (decode rows follow)
cb_inj_dec_only: resd 1         ; 1 => mixed step injects only the decode tail rows
cb_inj_cnt:     resd 1          ; decode tail row count for cb_inj_dec_only
cb_df_m:        resd 1          ; active slot count M in current batched DFlash-2 step
cb_df_k:        resd 1          ; block size K per slot in current batched DFlash-2 step
cb_df_slots:    resd MG_MAX_SLOTS
cb_df_nacc:     resd MG_MAX_SLOTS
b_df_inp_ids:   resd DF_MAX_B
b_df_draft_ids: resd DF_MAX_B
alignb 8
cb_inj_meta:    resq DF_MAX_B   ; compacted {u32 pos, u32 slot} for batched tap injection
cb_drain_buf:   resb 4096
alignb 16
samp_vals:      resd SAMP_MAX_CAND
samp_ids:       resd SAMP_MAX_CAND
samp_probs:     resq SAMP_MAX_CAND
%else
prompt_ids:     resd MG_MAX_SEQ
next_tok_buf:   resd 1
%endif

cli_ids_path:   resq 1
cli_max_new:    resd 1
cli_tf_n:       resd 1          ; --tf N: last N ids of --ids-file are teacher-forced
g_kld_dump_fd:  resd 1          ; fd for PLASM_KLD_DUMP (-1 if disabled)
g_kld_dump_path: resq 1         ; path from PLASM_KLD_DUMP=<path> env var
%ifndef SERVE_CB
alignb 16
kld_copy_buf:   resb 65536      ; 64 KiB host staging buffer for VRAM->file logit dump
%endif

%include "model_paths.inc"

section .text
global _start

; print_dec(rdi = u64 val)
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

; print_hex32(edi = u32 val)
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
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex8_buf]
    jmp kfd_print_str

; parse_u32_zstr(rdi = zstr) -> eax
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

; diff_time_ms(rdi = ts_start, rsi = ts_end) -> rax = ms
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

; diff_time_us(rdi = ts_start, rsi = ts_end) -> rax = us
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

; read_exact(edi = fd, rsi = buf, rdx = len) -> rax (len on ok, 0 on EOF at 0, <0 on err)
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
    js .err
    jz .eof
    add rbx,rax
    jmp .lp
.eof:
    test rbx,rbx
    jz .ok
    mov rax,-1
    jmp .out
.err:
    jmp .out
.ok:
    mov rax,rbx
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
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
    mov edi,1
    mov eax,SYS_exit
    syscall

%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KA_STRIDE
%endmacro

%macro ENQ_REG 5
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,%2
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro

; dispatch_q4k_mm(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r10d=B)
;   B <= MG_B16_MAX_B (default 0)     : k_q4k_wmma_b16 (BN=64, BM=16, 5120 B LDS)
;   B <= 64 (decode, DFlash-2 rows)   : k_q4k_wmma_sk  (BN=128, BM=64, one B-tile, deep W prefetch)
;   B >  64 (prefill chunks)          : k_q4k_wmma_pf  (BN=128, BM=64, 21504 B LDS)
;   All three share the FP32 accumulation order (bit-identical per output).
; dispatch_q4k_mm_nb: identical to dispatch_q4k_mm with AQL barrier=0 (concurrent with prior disjoint Q4_K!)
; dispatch_q4k_mm_pf: dispatch_q4k_mm that never takes the b16 GEMM (the target forward;
;   sk at B <= 64, pf above)
; dispatch_q4k_mm_pf_ks: dispatch_q4k_mm_pf with split-K, r11d = 1 | (log2_parts << 8):
;   part p is written to y + p * B * M * 4; the consumer sums the parts in order.
; -DGFX1151 (no k_q4k_wmma_sk, MG_B16_MAX_B = MG_MAX_B, no split-K): every entry takes b16 at
;   B <= MG_B16_MAX_B and pf above.
dispatch_q4k_mm_nb:
    push rbx
    xor ebx,ebx
    xor r11d,r11d
    jmp dispatch_q4k_mm_common
dispatch_q4k_mm:
    xor r11d,r11d
    jmp dispatch_q4k_mm_bar
dispatch_q4k_mm_pf:
    mov r11d,1
dispatch_q4k_mm_pf_ks:
dispatch_q4k_mm_bar:
    push rbx
    mov ebx,1
dispatch_q4k_mm_common:
    push r12
    mov r12d,ecx
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],r10d          ; B (1..256)
    mov eax,r12d
    shl eax,2
    mov [r9+0x24],eax           ; y_stride_bytes = M * 4
    mov eax,r8d
    shr eax,5
    imul eax,eax,40             ; x_stride_bytes = (K/32)*40
    mov [r9+0x28],eax
    mov eax,r11d
    shr eax,8
    mov [r9+0x2C],eax           ; log2_ksplit (pf path only)
    mov eax,r12d
    imul eax,r10d
    shl eax,2
    mov [r9+0x30],eax           ; part_stride = B * M * 4

%ifndef GFX1151                 ; gfx1151: the _pf entries take b16 up to MG_B16_MAX_B rows too
    test r11d,r11d
    jnz .use_pf
%endif
    cmp r10d,MG_B16_MAX_B
    ja .use_pf

    ; B <= 16: hardware WMMA Q4_K decode/verify kernel
    mov dword [r9+0x2C],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_Q4K_WMMA_B16
    mov rsi,r9
    mov edx,r12d
    shl edx,1                   ; (M / 64) * 128 = M * 2
    mov ecx,128
    mov r8d,5120
    mov r9d,ebx
    call kfd_enqueue
    pop r12
    pop rbx
    ret

.use_pf:
    ; B > 16: shape-optimized BM=64 x BN=128 (block_x=256, 2Mx4N waves, 21504B LDS) WMMA prefill!
    ; Supports M multiples of 64 (including M=202048 LM head via ceil(M/128) & row_base<M guard)!
    lea eax,[r10d + 63]
    shr eax,6                   ; n_btiles = ceil(B / 64)
    lea edx,[r12d + 127]
    shr edx,7                   ; n_mtiles = ceil(M / 128)
    shl edx,8                   ; n_mtiles * 256
    imul edx,eax                ; grid_x = ceil(M / 128) * n_btiles * 256
    mov ecx,r11d
    shr ecx,8
    shl edx,cl                  ; * split-K parts
    mov rdi,[g_code_vram]
    add rdi,KSLOT_Q4K_WMMA_PF
%ifndef GFX1151                 ; gfx1151: no k_q4k_wmma_sk, pf for every B > MG_B16_MAX_B
    cmp r10d,64
    ja .pf_slot_ok
    ; One B-tile (DFlash-2 draft/verify rows): same tile and FP32 order, deeper W prefetch
    add rdi,(KSLOT_Q4K_WMMA_SK - KSLOT_Q4K_WMMA_PF)
.pf_slot_ok:
%endif
    mov rsi,r9
    mov ecx,256
    mov r8d,21504
    mov r9d,ebx
    call kfd_enqueue
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; dispatch_dec_attn: per-row Split-KV GQA decode attention for the current layer
;   (k_gqa_dec_sk_s1 + k_gqa_dec_sk_s2). Each row's KV range is cut into fixed
;   (1 << MG_DEC_LOG2_CHUNK)-position chunks on the absolute position grid, so a
;   row's result does not depend on the other rows in the batch.
; In: rbp = MGLayer*, r12d = B, r15 = g_act, [g_dec_row0] = first row (rows row0..B-1 are
;     attended; 0 except for the decode rows of a mixed prefill + decode batch).
; Preserves rbx, rbp, r12..r15.
; -DGFX1151: k_gqa_gate_q8 for max_pos < MG_VERIFY_COOP_MIN_POS, k_gqa_splitkv_s1/_s2 from 512 on.
; ----------------------------------------------------------------------------
dispatch_dec_attn:
%ifdef GFX1151
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r14d,[g_dec_row0]
    sub r12d,r14d               ; rows row0..B-1
    mov r10,[g_arena]
    lea r10,[r10 + ARENA_ROW_META + r14*8]
    xor ebx,ebx                 ; max_pos across attended rows
    xor ecx,ecx
.g11_mp_lp:
    cmp ecx,r12d
    jae .g11_mp_done
    mov eax,[r10 + rcx*8]
    cmp eax,ebx
    cmova ebx,eax
    inc ecx
    jmp .g11_mp_lp
.g11_mp_done:
    cmp ebx,MG_VERIFY_COOP_MIN_POS
    jae .g11_splitkv

    ALLOC_KA r9
    imul rdx,r14,MG_Q_Q8_BYTES
    lea rax,[r15 + ACT_ATTN_Q8 + rdx]
    mov [r9+0x00],rax
    imul rdx,r14,MG_QKVG_DIM * 4
    lea rax,[r15 + ACT_QKVG + rdx]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x18],rax
    mov [r9+0x20],r10
    mov eax,[rbp + MGLayer.is_swa]
    mov [r9+0x28],eax
    cmp dword [g_kv8],0
    jne .sb_kv8_gate
    mov edx,MG_FULL_SLOT_BYTES
    test eax,eax
    jz .sb_set_gate
    mov edx,MG_SWA_SLOT_BYTES
    jmp .sb_set_gate
.sb_kv8_gate:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test eax,eax
    jz .sb_set_gate
    mov edx,MG_SWA_SLOT_BYTES_KV8
.sb_set_gate:
    mov [r9+0x2C],edx
    mov [r9+0x30],r12d
    mov dword [r9+0x34],0
    mov eax,r12d
    shl eax,10                  ; rows * 32 Q heads * 32 lanes
    cmp dword [g_kv8],0
    jne .enq_gate_kv8
    ENQ_REG KSLOT_GQA_GATE_Q8, eax, 32, 0, 1
    jmp .g11_ret
.enq_gate_kv8:
    ENQ_REG KSLOT_GQA_GATE_Q8_KV8, eax, 32, 0, 1
.g11_ret:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.g11_splitkv:
    mov r13d,4                  ; n_splits = 16 for SWA or global < 8192
    cmp dword [rbp + MGLayer.is_swa],0
    jne .g11_skv_go
    cmp ebx,8192
    jb .g11_skv_go
    mov r13d,5                  ; n_splits = 32 for global >= 8192
.g11_skv_go:
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x00],rax           ; O_part
    imul rdx,r14,MG_QKVG_DIM * 4
    lea rax,[r15 + ACT_QKVG + rdx]
    mov [r9+0x08],rax           ; qkvg
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x18],rax
    mov [r9+0x20],r10           ; row_meta + row0
    mov eax,[rbp + MGLayer.is_swa]
    mov [r9+0x28],eax
    cmp dword [g_kv8],0
    jne .g11_sb_skv_kv8
    mov edx,MG_FULL_SLOT_BYTES
    test eax,eax
    jz .g11_sb_skv
    mov edx,MG_SWA_SLOT_BYTES
    jmp .g11_sb_skv
.g11_sb_skv_kv8:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test eax,eax
    jz .g11_sb_skv
    mov edx,MG_SWA_SLOT_BYTES_KV8
.g11_sb_skv:
    mov [r9+0x2C],edx
    mov [r9+0x30],r12d          ; B
    mov [r9+0x34],r13d          ; log2_splits
    lea rax,[r15 + ACT_FFN_GU + 0x4000000]
    mov [r9+0x38],rax           ; ml_part
    mov eax,r12d
    add eax,7
    shr eax,3                   ; n_rtiles = ceil(B / 8)
    shl eax,9                   ; n_rtiles * 2 * 256
    mov ecx,r13d
    shl eax,cl                  ; * n_splits
    cmp dword [g_kv8],0
    jne .g11_skv_kv8_sel
    cmp dword [g_wmma_i8],1
    je .g11_skv_i8
    ENQ_REG KSLOT_GQA_SPLITKV_S1, eax, 256, 16384, 1
    jmp .g11_skv_s2
.g11_skv_i8:
    ENQ_REG KSLOT_GQA_SPLITKV_S1_I8, eax, 256, 16384, 1
    jmp .g11_skv_s2
.g11_skv_kv8_sel:
    cmp dword [g_wmma_i8],1
    je .g11_skv_i8_kv8
    ENQ_REG KSLOT_GQA_SPLITKV_S1_KV8, eax, 256, 16384, 1
    jmp .g11_skv_s2
.g11_skv_i8_kv8:
    ENQ_REG KSLOT_GQA_SPLITKV_S1_I8_KV8, eax, 256, 16384, 1
.g11_skv_s2:

    mov ecx,r13d
    mov edx,1
    shl edx,cl                  ; n_splits
    ALLOC_KA r9
    imul r8,r14,MG_Q_Q8_BYTES
    lea rax,[r15 + ACT_ATTN_Q8 + r8]
    mov [r9+0x00],rax           ; out_q8
    imul r8,r14,MG_QKVG_DIM * 4
    lea rax,[r15 + ACT_QKVG + r8]
    mov [r9+0x08],rax           ; qkvg
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x10],rax           ; O_part
    lea rax,[r15 + ACT_FFN_GU + 0x4000000]
    mov [r9+0x18],rax           ; ml_part
    mov [r9+0x20],r12d          ; B
    mov [r9+0x24],edx           ; n_splits
    mov eax,r12d
    shl eax,12                  ; B * 32 * 128
    ENQ_REG KSLOT_GQA_SPLITKV_S2, eax, 128, 0, 1
    jmp .g11_ret
%else
    push rbx
    push r13
    push r12
    push r14
    ; rows row0..B-1: r12d = count, r14 = row0; pointers below are offset by row0
    mov r14d,[g_dec_row0]
    sub r12d,r14d
    ; r13d = n_splits = max over rows of chunks spanned by [t_start, pos]
    mov r10,[g_arena]
    add r10,ARENA_ROW_META
    lea r10,[r10 + r14*8]
    mov r11d,[rbp + MGLayer.is_swa]
    xor r13d,r13d
    xor ecx,ecx
.ns_lp:
    cmp ecx,r12d
    jae .ns_done
    mov eax,[r10 + rcx*8]
    xor edx,edx
    test r11d,r11d
    jz .ns_ts
    cmp eax,MG_SWA_WINDOW
    jb .ns_ts
    lea edx,[eax - (MG_SWA_WINDOW - 1)]
.ns_ts:
    shr eax,MG_DEC_LOG2_CHUNK
    shr edx,MG_DEC_LOG2_CHUNK
    sub eax,edx
    inc eax
    cmp eax,r13d
    cmova r13d,eax
    inc ecx
    jmp .ns_lp
.ns_done:
    ; ebx = log2_rows = ceil(log2(B))
    xor ebx,ebx
.l2_lp:
    mov eax,1
    mov ecx,ebx
    shl eax,cl
    cmp eax,r12d
    jae .l2_done
    inc ebx
    jmp .l2_lp
.l2_done:
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x00],rax           ; O_part
    imul rcx,r14,MG_QKVG_DIM * 4
    lea rax,[r15 + ACT_QKVG + rcx]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x18],rax
    mov [r9+0x20],r10           ; row_meta + row0
    mov [r9+0x28],r11d
    cmp dword [g_kv8],0
    jne .sb_kv8_dec
    mov edx,MG_FULL_SLOT_BYTES
    test r11d,r11d
    jz .sb_set
    mov edx,MG_SWA_SLOT_BYTES
    jmp .sb_set
.sb_kv8_dec:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test r11d,r11d
    jz .sb_set
    mov edx,MG_SWA_SLOT_BYTES_KV8
.sb_set:
    mov [r9+0x2C],edx
    mov [r9+0x30],r12d
    mov dword [r9+0x34],MG_DEC_LOG2_CHUNK
    lea rax,[r15 + ACT_FFN_GU + MG_DEC_ML_OFF]
    mov [r9+0x38],rax           ; ml_part
    mov [r9+0x40],ebx           ; log2_rows
    xor eax,eax
    cmp r13d,1
    sete al
    mov [r9+0x44],eax           ; finalize in stage 1 iff one split
    imul rcx,r14,MG_Q_Q8_BYTES
    lea rax,[r15 + ACT_ATTN_Q8 + rcx]
    mov [r9+0x48],rax
    lea ecx,[ebx + 6]
    mov eax,r13d
    shl eax,cl                  ; n_splits * (1 << log2_rows) * 2 * 32
    cmp dword [g_kv8],0
    jne .dec_s1_kv8_sel
    cmp dword [g_wmma_i8],1
    je .dec_s1_i8
    ENQ_REG KSLOT_GQA_DEC_S1, eax, 32, 4096, 1
    jmp .dec_s1_done
.dec_s1_i8:
    ENQ_REG KSLOT_GQA_DEC_S1_I8, eax, 32, 4096, 1
    jmp .dec_s1_done
.dec_s1_kv8_sel:
    cmp dword [g_wmma_i8],1
    je .dec_s1_i8_kv8
    ENQ_REG KSLOT_GQA_DEC_S1_KV8, eax, 32, 4096, 1
    jmp .dec_s1_done
.dec_s1_i8_kv8:
    ENQ_REG KSLOT_GQA_DEC_S1_I8_KV8, eax, 32, 4096, 1
.dec_s1_done:
    cmp r13d,1
    je .done

    ALLOC_KA r9
    imul rcx,r14,MG_Q_Q8_BYTES
    lea rax,[r15 + ACT_ATTN_Q8 + rcx]
    mov [r9+0x00],rax
    imul rcx,r14,MG_QKVG_DIM * 4
    lea rax,[r15 + ACT_QKVG + rcx]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_FFN_GU + MG_DEC_ML_OFF]
    mov [r9+0x18],rax
    mov [r9+0x20],r12d
    mov [r9+0x24],r13d
    mov eax,r12d
    shl eax,12                  ; B * 32 * 128
    ENQ_REG KSLOT_GQA_DEC_S2, eax, 128, 0, 1
.done:
    pop r14
    pop r12
    pop r13
    pop rbx
    ret
%endif

; ============================================================================
; muse_forward_cb(edi = B (1..16), esi = n_lm_rows (0..B), edx = single_lm_row)
;
; Expects:
;   - b_tok_ids[0..B-1] populated with token IDs
;   - [g_arena + ARENA_ROW_META] populated with {u32 pos, u32 slot}[0..B-1]
; Runs all 52 layers ONCE across all B rows, then LM head:
;   - n_lm_rows == 0 : skip LM head
;   - n_lm_rows == 1 : fast B=1 LM head on row `single_lm_row` -> ARENA_OUT_IDS[single_lm_row]
;   - n_lm_rows >= 2 : multi-row B=16 LM head on all B rows -> ARENA_OUT_IDS[0..B-1]
; ============================================================================
muse_forward_cb:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; r12d = B (1..16)
    mov r13d,esi                ; r13d = n_lm_rows
    mov r14d,edx                ; r14d = single_lm_row
    mov r15,[g_act]             ; r15  = g_act base VA

    ; Reset kernarg bump pointer
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; 1. GPU Q4_K embed + weightless RMSNorm (eps=1e-5) -> ACT_X
    mov rdi,[g_arena]
    add rdi,ARENA_TOK_IDS
    lea rsi,[b_tok_ids]
    mov ecx,r12d
    rep movsd
    ALLOC_KA r9
    lea rax,[r15 + ACT_X]
    mov [r9+0x00],rax
    mov rax,[g_tok_embd_gpu]
    mov [r9+0x08],rax
    mov rax,[g_arena]
    add rax,ARENA_TOK_IDS
    mov [r9+0x10],rax
    mov dword [r9+0x18],1       ; do_norm = 1
    mov dword [r9+0x1C],0
    mov eax,r12d
    shl eax,8                   ; B * 256
    ENQ_REG KSLOT_EMBED_Q4K, eax, 256, 26656, 1

    ; 2. Initial pre-attention RMSNorm (Layer 0 attn_norm, eps=1e-5) + inline Q8_1
    ALLOC_KA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_X]
    mov [r9+0x08],rax
    lea rbx,[g_layers]
    mov rax,[rbx + MGLayer.attn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    mov qword [r9+0x20],0
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 3. 52 Transformer layers
    xor ebx,ebx                 ; il = 0..51
    lea rbp,[g_layers]
.layer_lp:
    cmp ebx,MG_N_LAYER
    jae .layers_done

    ; 3a. Q+K+V+Gate (8704 x 6656)
    lea rdi,[r15 + ACT_QKVG]
    mov rsi,[rbp + MGLayer.attn_qkvg]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_QKVG_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dispatch_q4k_mm_pf

    ; 3b. QK-RMSNorm + conditional RoPE (SWA) + Multi-Slot F16 KV store
    ALLOC_KA r9
    lea rax,[r15 + ACT_QKVG]
    mov [r9+0x00],rax
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.attn_q_norm]
    mov [r9+0x18],rax
    mov rax,[rbp + MGLayer.attn_k_norm]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x28],rax
    mov rax,[g_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x30],rax
    mov eax,[rbp + MGLayer.is_swa]
    mov [r9+0x38],eax
    cmp dword [g_kv8],0
    jne .sb_kv8_1
    mov edx,MG_FULL_SLOT_BYTES
    test eax,eax
    jz .sb_set1
    mov edx,MG_SWA_SLOT_BYTES
    jmp .sb_set1
.sb_kv8_1:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test eax,eax
    jz .sb_set1
    mov edx,MG_SWA_SLOT_BYTES_KV8
.sb_set1:
    mov [r9+0x3C],edx
    mov eax,r12d
    shl eax,11                  ; B * 64 * 32
    cmp dword [g_kv8],0
    jne .enq_qkr_kv8
    ENQ_REG KSLOT_QK_NORM_ROPE_KV, eax, 32, 0, 1
    jmp .qkr_done
.enq_qkr_kv8:
    ENQ_REG KSLOT_QK_NORM_ROPE_KV_KV8, eax, 32, 0, 1
.qkr_done:

    ; 3c. Multi-Slot GQA SDPA (F16 KV) + Sigmoid Gate + inline Q8_1
    ;   - Single-slot B=16 DFlash-2 verify (g_is_df_verify != 0): Split-KV BQ=8 Flash-GQA!
    ;     (8x KV DRAM reuse + up to 128 WGs across CUs -> ~2x 16K-128K decode!)
    ;   - Prefill (g_is_prefill != 0): Split-KV (n_splits=4) on global layers >= 4096,
    ;     else single-pass BQ=8 cooperative k_gqa_wmma_pf!
    ;   - Multi-slot / B=1 decode (both 0) and verify at pos0 < 512: per-row Split-KV
    ;     GQA decode (k_gqa_dec_sk_s1/_s2, chunk partition fixed by position)
    cmp dword [g_is_df_verify],0
    jne .gqa_df_verify
    cmp dword [g_is_prefill],0
    jne .gqa_pf_dispatch
    call dispatch_dec_attn
    jmp .gqa_done

.gqa_df_verify:
    ; Batched DFlash-2 verify (g_is_df_verify == 2), and all -DGFX1151 verifies, dispatch
    ; through dispatch_dec_attn so pos0 vs max_pos split thresholds are uniform.
%ifdef GFX1151
    jmp .gqa_use_scalar_dec
%endif
    cmp dword [g_is_df_verify],2
    je .gqa_use_scalar_dec
    ; Single-slot contiguous verify rows use the per-row Split-KV GQA decode kernels at every
    ; position, exactly like CB / B=1 decode, so DFlash-2 greedy output equals the no-DFlash
    ; output and N=1 equals N>1. (MG_VERIFY_COOP_MIN_POS re-enables the shared-KV BQ=8 coop
    ; Split-KV path from that pos0 on, which breaks those equalities.)
%ifdef MG_VERIFY_COOP_MIN_POS
    mov rax,[g_arena]
    mov eax,[rax + ARENA_ROW_META]  ; pos0
    cmp eax,MG_VERIFY_COOP_MIN_POS
    jb .gqa_use_scalar_dec
%else
    jmp .gqa_use_scalar_dec
%endif
    mov ecx,4                   ; n_splits = 16 (64 WGs -> 100% R9700 CUs!) for SWA >= 512 or global 512..8191
    cmp dword [rbp + MGLayer.is_swa],0
    jne .gqa_do_splitkv
    cmp eax,8192
    jb .gqa_do_splitkv
    mov ecx,5                   ; n_splits = 32 (128 WGs, 2 WGs/CU!) for global >= 8192
    jmp .gqa_do_splitkv

.gqa_use_scalar_dec:
    call dispatch_dec_attn
    jmp .gqa_done

.gqa_pf_dispatch:
    ; Mixed batch (g_n_mixdec decode rows after the prefill rows): prefill attention on the
    ; first B - g_n_mixdec rows here, the decode rows at .gqa_done.
    mov eax,[g_n_mixdec]
    test eax,eax
    jz .gqa_pf_rows_set
    mov [g_fwd_b_save],r12d
    sub r12d,eax
.gqa_pf_rows_set:
    ; Global prefill at max_pos >= 4096 uses Split-KV (n_splits=4) to kill causal stragglers!
    cmp dword [rbp + MGLayer.is_swa],0
    jne .gqa_use_wmma_pf
    mov rax,[g_arena]
    mov ecx,r12d
    dec ecx
    mov eax,[rax + ARENA_ROW_META + rcx*8] ; max_pos in chunk
    cmp eax,4096
    jb .gqa_use_wmma_pf
    mov ecx,2                   ; log2_splits = 2 (n_splits = 4; O_part <= 32 MiB)

.gqa_do_splitkv:
    ; ecx = log2_splits (1..5), r12d = B; scratch O_part = ACT_FFN_GU, ml_part = ACT_FFN_GU + 64 MiB
    push rcx                    ; save log2_splits across Stage 1 enqueue
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x00],rax           ; O_part
    lea rax,[r15 + ACT_QKVG]
    mov [r9+0x08],rax           ; qkvg
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x18],rax
    mov rax,[g_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x20],rax
    mov eax,[rbp + MGLayer.is_swa]
    mov [r9+0x28],eax
    cmp dword [g_kv8],0
    jne .sb_kv8_skv
    mov edx,MG_FULL_SLOT_BYTES
    test eax,eax
    jz .sb_set_skv
    mov edx,MG_SWA_SLOT_BYTES
    jmp .sb_set_skv
.sb_kv8_skv:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test eax,eax
    jz .sb_set_skv
    mov edx,MG_SWA_SLOT_BYTES_KV8
.sb_set_skv:
    mov [r9+0x2C],edx
    mov [r9+0x30],r12d          ; B
    mov [r9+0x34],ecx           ; log2_splits
    lea rax,[r15 + ACT_FFN_GU + 0x4000000]
    mov [r9+0x38],rax           ; ml_part
    mov eax,r12d
    add eax,7
    shr eax,3                   ; n_rtiles = ceil(B / 8)
    shl eax,9                   ; n_rtiles * 2 * 256
    shl eax,cl                  ; * n_splits
    cmp dword [g_kv8],0
    jne .gqa_skv_kv8_sel
    cmp dword [g_wmma_i8],1
    je .gqa_skv_i8
    ENQ_REG KSLOT_GQA_SPLITKV_S1, eax, 256, 16384, 1
    jmp .gqa_do_splitkv_s2
.gqa_skv_i8:
    ENQ_REG KSLOT_GQA_SPLITKV_S1_I8, eax, 256, 16384, 1
    jmp .gqa_do_splitkv_s2
.gqa_skv_kv8_sel:
    cmp dword [g_wmma_i8],1
    je .gqa_skv_i8_kv8
    ENQ_REG KSLOT_GQA_SPLITKV_S1_KV8, eax, 256, 16384, 1
    jmp .gqa_do_splitkv_s2
.gqa_skv_i8_kv8:
    ENQ_REG KSLOT_GQA_SPLITKV_S1_I8_KV8, eax, 256, 16384, 1

.gqa_do_splitkv_s2:
    pop rcx
    mov edx,1
    shl edx,cl                  ; edx = n_splits
    ALLOC_KA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax           ; out_q8
    lea rax,[r15 + ACT_QKVG]
    mov [r9+0x08],rax           ; qkvg
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x10],rax           ; O_part
    lea rax,[r15 + ACT_FFN_GU + 0x4000000]
    mov [r9+0x18],rax           ; ml_part
    mov [r9+0x20],r12d          ; B
    mov [r9+0x24],edx           ; n_splits
    mov eax,r12d
    shl eax,12                  ; B * 32 * 128
    ENQ_REG KSLOT_GQA_SPLITKV_S2, eax, 128, 0, 1
    jmp .gqa_done

.gqa_use_wmma_pf:
    ALLOC_KA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_QKVG]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.k_cache]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.v_cache]
    mov [r9+0x18],rax
    mov rax,[g_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x20],rax
    mov eax,[rbp + MGLayer.is_swa]
    mov [r9+0x28],eax
    cmp dword [g_kv8],0
    jne .sb_kv8_pf
    mov edx,MG_FULL_SLOT_BYTES
    test eax,eax
    jz .sb_set_pf
    mov edx,MG_SWA_SLOT_BYTES
    jmp .sb_set_pf
.sb_kv8_pf:
    mov edx,MG_FULL_SLOT_BYTES_KV8
    test eax,eax
    jz .sb_set_pf
    mov edx,MG_SWA_SLOT_BYTES_KV8
.sb_set_pf:
    mov [r9+0x2C],edx
    mov [r9+0x30],r12d
    mov dword [r9+0x34],0
    mov eax,r12d
    add eax,7
    shr eax,3                   ; n_rtiles = ceil(B / 8)
    shl eax,9                   ; n_rtiles * 2 * 256 (8-wave BQ=8 cooperative Flash-GQA!)
    cmp dword [g_kv8],0
    jne .gqa_pf_kv8_sel
    cmp dword [g_wmma_i8],1
    je .gqa_enq_i8
    ENQ_REG KSLOT_GQA_WMMA_PF, eax, 256, 16384, 1
    jmp .gqa_done
.gqa_enq_i8:
    ENQ_REG KSLOT_GQA_WMMA_PF_I8, eax, 256, 16384, 1
    jmp .gqa_done
.gqa_pf_kv8_sel:
    cmp dword [g_wmma_i8],1
    je .gqa_enq_i8_kv8
    ENQ_REG KSLOT_GQA_WMMA_PF_KV8, eax, 256, 16384, 1
    jmp .gqa_done
.gqa_enq_i8_kv8:
    ENQ_REG KSLOT_GQA_WMMA_PF_I8_KV8, eax, 256, 16384, 1
.gqa_done:
    cmp dword [g_fwd_b_save],0
    je .gqa_mix_done
    mov [g_dec_row0],r12d       ; decode rows start after the prefill rows
    mov r12d,[g_fwd_b_save]
    mov dword [g_fwd_b_save],0
    call dispatch_dec_attn
    mov dword [g_dec_row0],0
.gqa_mix_done:

    ; 3d. O_proj (6656 x 4096), split-K partials into the free ACT_FFN_GU scratch
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + MGLayer.attn_o]
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_Q_DIM
    mov r10d,r12d
    mov r11d,1 | (MG_O_LOG2_KSPLIT << 8)
    call dispatch_q4k_mm_pf_ks

    ; 3e. Post-Attn RMSNorm (1e-8) + Residual + Pre-FFN RMSNorm (1e-5) + inline Q8_1
    ALLOC_KA r9
    lea rax,[r15 + ACT_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.post_attn_norm]
    mov [r9+0x10],rax
    mov rax,[rbp + MGLayer.ffn_norm]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1 << MG_O_LOG2_KSPLIT
    imul eax,r12d,MG_D_MODEL * 4
    mov [r9+0x34],eax
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_POSTNORM_RES, eax, 256, 32, 1

    ; 3f+3g. FFN Gate + Up (39936 x 6656) + SwiGLU + inline Q8_1 (fused pf GEMM at every B)
%ifdef GFX1151
    ; gfx1151: b16 GEMM + k_swiglu_q8 up to MG_B16_MAX_B rows, the fused pf GEMM above
    cmp r12d,MG_B16_MAX_B
    ja .ffn_gu_fused_pf
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + MGLayer.ffn_gu]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_GU_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dispatch_q4k_mm

    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov eax,r12d
    imul eax,eax,78 * 256       ; B * 78 * 256 (exact 8-wave SwiGLU, 0% empty WGs!)
    ENQ_REG KSLOT_SWIGLU_Q8, eax, 256, 0, 1
    jmp .ffn_gu_done
.ffn_gu_fused_pf:
%endif
    ; ZERO-EXTRA-LDS Fused FFN Gate+Up + SwiGLU + Q8_1 -> ACT_FFN_Q8 directly!
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax           ; out_q8
    mov rax,[rbp + MGLayer.ffn_gu]
    mov [r9+0x08],rax           ; W_q4k (Gate[0..19967] then Up[19968..39935])
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x10],rax           ; x_q8
    mov dword [r9+0x18],MG_GU_DIM
    mov dword [r9+0x1C],MG_D_MODEL
    mov [r9+0x20],r12d          ; B
    mov dword [r9+0x24],MG_FF_Q8_BYTES
    mov dword [r9+0x28],MG_D_Q8_BYTES
    mov dword [r9+0x2C],0
    lea eax,[r12d + 63]
    shr eax,6                   ; n_btiles = ceil(B / 64)
    imul eax,eax,(MG_GU_DIM / 128) * 256 ; 312 * 256 * n_btiles
    ENQ_REG KSLOT_Q4K_WMMA_PF_GU, eax, 256, 21504, 1
.ffn_gu_done:

    ; 3h. FFN Down (6656 x 19968), split-K partials into ACT_FFN_GU (unused by the fused GU)
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + MGLayer.ffn_down]
    lea rdx,[r15 + ACT_FFN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_D_FF
    mov r10d,r12d
    mov r11d,1 | (MG_DOWN_LOG2_KSPLIT << 8)
    call dispatch_q4k_mm_pf_ks

    ; 3i. Post-FFN RMSNorm (1e-8) + Residual + Next Pre-Norm + Q8_1
    ALLOC_KA r9
    lea rax,[r15 + ACT_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov rax,[rbp + MGLayer.post_ffn_norm]
    mov [r9+0x10],rax
    cmp ebx,(MG_N_LAYER - 1)
    je .use_out_norm
    mov rax,[rbp + MGLayer_size + MGLayer.attn_norm]
    jmp .set_pre_w
.use_out_norm:
    mov rax,[g_output_norm]
.set_pre_w:
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x20],rax
    ; Save DFlash-2 target layer tap if g_save_taps != 0 and il in {1, 13, 25, 37, 49}
    ; (output of layer il == t_layer_inp[il+1] == target_layers [2, 14, 26, 38, 50]!)
    xor rax,rax
    cmp dword [g_save_taps],0
    je .tap_set
    cmp ebx,1
    je .tap0
    cmp ebx,13
    je .tap1
    cmp ebx,25
    je .tap2
    cmp ebx,37
    je .tap3
    cmp ebx,49
    je .tap4
    jmp .tap_set
.tap0:
    lea rax,[r15 + ACT_TAPS + 0 * MG_TAP_STRIDE]
    jmp .tap_set
.tap1:
    lea rax,[r15 + ACT_TAPS + 1 * MG_TAP_STRIDE]
    jmp .tap_set
.tap2:
    lea rax,[r15 + ACT_TAPS + 2 * MG_TAP_STRIDE]
    jmp .tap_set
.tap3:
    lea rax,[r15 + ACT_TAPS + 3 * MG_TAP_STRIDE]
    jmp .tap_set
.tap4:
    lea rax,[r15 + ACT_TAPS + 4 * MG_TAP_STRIDE]
.tap_set:
    mov [r9+0x28],rax
    mov dword [r9+0x30],1 << MG_DOWN_LOG2_KSPLIT
    imul eax,r12d,MG_D_MODEL * 4
    mov [r9+0x34],eax
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_POSTNORM_RES, eax, 256, 32, 1

    add rbp,MGLayer_size
    inc ebx
    jmp .layer_lp

.layers_done:
    mov dword [g_sampled_inline],0
    mov dword [g_lm_mode],0
    test r13d,r13d
    jz .sync_only
%ifdef SERVE_CB
%ifndef GFX1151                 ; gfx1151: no k_gather_rows, g_lm_mode stays 0 (LM heads below)
    ; CB server: every output row (decode or final prompt row) goes through the same multi-row
    ; GEMM LM head, on packed rows, so a row's token never depends on the batch composition.
    cmp r13d,DF_MAX_B
    ja .lm_legacy
    mov dword [g_lm_mode],1
    lea rdx,[r15 + ACT_X_Q8]
    cmp r13d,r12d
    je .lm_packed
    mov dword [g_lm_mode],2
    mov rbx,[g_arena]
    xor ecx,ecx
    xor eax,eax
.lm_g_lp:
    cmp ecx,r12d
    jae .lm_g_done
    cmp dword [b_row_is_out + rcx*4],0
    je .lm_g_next
    mov [rbx + ARENA_LM_ROW_IDX + rax*4],ecx
    mov [b_lm_g + rcx*4],eax
    inc eax
.lm_g_next:
    inc ecx
    jmp .lm_g_lp
.lm_g_done:
    ALLOC_KA r9
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x08],rax
    lea rax,[rbx + ARENA_LM_ROW_IDX]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_D_Q8_BYTES
    mov dword [r9+0x1C],0
    mov eax,r13d
    shl eax,8
    ENQ_REG KSLOT_GATHER_ROWS, eax, 256, 0, 1
    lea rdx,[r15 + ACT_SUB]
.lm_packed:
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,r13d
    call dispatch_q4k_mm_pf
    cmp dword [g_want_logits],0
    jne .lm_packed_sample
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_VOCAB
    mov dword [r9+0x1C],0
    mov eax,r13d
    shl eax,14
    ENQ_REG KSLOT_DF_TOPK16_S1, eax, 256, 6144, 1
    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_DF_UNARY]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_DF_CAND]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,r13d
    shl eax,8
    ENQ_REG KSLOT_DF_TOPK16_S2, eax, 256, 10240, 1
    jmp .sync_only
.lm_packed_sample:
    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_SAMP_VAL]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_SAMP_IDX]
    mov [r9+0x08],rax
    lea rax,[rbx + ARENA_SAMP_META]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_VOCAB
    mov dword [r9+0x24],0
    mov eax,r13d
    shl eax,8
    ENQ_REG KSLOT_LOGIT_SAMPLE, eax, 256, 3072, 1
    jmp .sync_only
.lm_legacy:
%endif
%endif
    cmp r13d,1
    ja .lm_multi

    ; Single output row (`r14d`):
    ; If g_want_logits != 0 -> full LM logits (row 0) + exact GPU candidate extraction!
    cmp dword [g_want_logits],0
    jne .lm_single_sample

    ; Fast B=1 greedy LM head on ACT_X_Q8 + r14d*8320
    mov eax,r14d
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r15 + ACT_X_Q8 + rax]

    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x08],rax
    mov rax,[g_output_w]
    mov [r9+0x10],rax
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov eax,MG_LMHEAD_WGS * 32
    ENQ_REG KSLOT_LMHEAD_ARGMAX, eax, 32, 0, 1

    ; Store result directly into ARENA_OUT_IDS[r14d]
    ALLOC_KA r9
    mov rbx,[g_arena]
    mov eax,r14d
    shl eax,2
    lea rcx,[rbx + ARENA_OUT_IDS + rax]
    mov [r9+0x00],rcx
    lea rcx,[rbx + ARENA_OUT_VALS + rax]
    mov [r9+0x08],rcx
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_LMHEAD_WGS
    mov dword [r9+0x24],0
    mov eax,32
    ENQ_REG KSLOT_ARGMAX_PARTIALS, eax, 32, 0, 1
    jmp .sync_only

.lm_single_sample:
    mov eax,r14d
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r15 + ACT_X_Q8 + rax]
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,1
    call dispatch_q4k_mm

    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_SAMP_VAL]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_SAMP_IDX]
    mov [r9+0x08],rax
    lea rax,[rbx + ARENA_SAMP_META]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_VOCAB
    mov dword [r9+0x24],0
    ENQ_REG KSLOT_LOGIT_SAMPLE, 256, 256, 3072, 1
    jmp .sync_only

.lm_multi:
    ; If B > DF_MAX_B (64), ACT_DF_LOGITS holds 64 rows -> fall back to exact B=1 per active row.
    cmp r12d,DF_MAX_B
    ja .lm_multi_b1

    ; Multiple output rows (B <= 64: parallel decode / DFlash-2 verify!):
    ; Hardware WMMA LM head (202048 x 6656) -> ACT_DF_LOGITS
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dispatch_q4k_mm_pf

    cmp dword [g_want_logits],0
    jne .lm_multi_sample

    ; Greedy fast path: 2-stage topk16 argmax
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_VOCAB
    mov dword [r9+0x1C],0
    mov eax,r12d
    shl eax,14                  ; B * 64 * 256
    ENQ_REG KSLOT_DF_TOPK16_S1, eax, 256, 6144, 1

    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_DF_UNARY]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_DF_CAND]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,r12d
    shl eax,8                   ; B * 256
    ENQ_REG KSLOT_DF_TOPK16_S2, eax, 256, 10240, 1
    jmp .sync_only

.lm_multi_sample:
    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_SAMP_VAL]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_SAMP_IDX]
    mov [r9+0x08],rax
    lea rax,[rbx + ARENA_SAMP_META]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_VOCAB
    mov dword [r9+0x24],0
    mov eax,r12d
    shl eax,8                   ; B * 256
    ENQ_REG KSLOT_LOGIT_SAMPLE, eax, 256, 3072, 1
    jmp .sync_only

.lm_multi_b1:
%ifdef SERVE_CB
    cmp dword [g_want_logits],0
    jne .lm_multi_b1_sample
%endif
    xor ebx,ebx                 ; row r = 0..B-1
.lm_b1_lp:
    cmp ebx,r12d
    jae .sync_only
    cmp dword [b_row_is_out + rbx*4],0
    je .lm_b1_next
    mov eax,ebx
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r15 + ACT_X_Q8 + rax]

    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x08],rax
    mov rax,[g_output_w]
    mov [r9+0x10],rax
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov eax,MG_LMHEAD_WGS * 32
    ENQ_REG KSLOT_LMHEAD_ARGMAX, eax, 32, 0, 1

    ALLOC_KA r9
    mov rbp,[g_arena]
    mov eax,ebx
    shl eax,2
    lea rcx,[rbp + ARENA_OUT_IDS + rax]
    mov [r9+0x00],rcx
    lea rcx,[rbp + ARENA_OUT_VALS + rax]
    mov [r9+0x08],rcx
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_LMHEAD_WGS
    mov dword [r9+0x24],0
    mov eax,32
    ENQ_REG KSLOT_ARGMAX_PARTIALS, eax, 32, 0, 1
.lm_b1_next:
    inc ebx
    jmp .lm_b1_lp

%ifdef SERVE_CB
.lm_multi_b1_sample:
    ; Simultaneous multi-slot prefill completion with B > 64 and >=1 sampled slot:
    ; sync trunk first, then compute & sample each output row sequentially into ARENA_OUT_IDS[r]!
    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync
    xor ebx,ebx
.lm_b1s_lp:
    cmp ebx,r12d
    jae .lm_b1s_done
    cmp dword [b_row_is_out + rbx*4],0
    je .lm_b1s_next
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax
    mov eax,ebx
    imul rax,rax,MG_D_Q8_BYTES
    lea rdx,[r15 + ACT_X_Q8 + rax]
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,1
    call dispatch_q4k_mm
    ALLOC_KA r9
    mov rbp,[g_arena]
    lea rax,[rbp + ARENA_SAMP_VAL]
    mov [r9+0x00],rax
    lea rax,[rbp + ARENA_SAMP_IDX]
    mov [r9+0x08],rax
    lea rax,[rbp + ARENA_SAMP_META]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x18],rax
    mov dword [r9+0x20],MG_VOCAB
    mov dword [r9+0x24],0
    ENQ_REG KSLOT_LOGIT_SAMPLE, 256, 256, 3072, 1
    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync
    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rsi,[cb_slots + rax]
    xor edi,edi
    call cb_sample_row
    mov rbp,[g_arena]
    mov [rbp + ARENA_OUT_IDS + rbx*4],eax
.lm_b1s_next:
    inc ebx
    jmp .lm_b1s_lp
.lm_b1s_done:
    mov dword [g_sampled_inline],1
    jmp .fwd_ret
%endif

.sync_only:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync

    ; If B<=DF_MAX_B multi-row greedy WMMA LM head ran, copy top-1 cand[b, 0] -> ARENA_OUT_IDS[b]
    cmp dword [g_want_logits],0
    jne .fwd_ret
%ifdef SERVE_CB
    cmp dword [g_lm_mode],0
    je .cp_legacy
    ; packed LM head: OUT_IDS[row(g)] = cand[g, 0], row(g) = g or ARENA_LM_ROW_IDX[g]
    mov rbx,[g_arena]
    xor ecx,ecx
.cp_pk:
    cmp ecx,r13d
    jae .fwd_ret
    mov eax,ecx
    shl eax,6
    mov edx,[rbx + ARENA_DF_CAND + rax]
    mov eax,ecx
    cmp dword [g_lm_mode],2
    jne .cp_pk_st
    mov eax,[rbx + ARENA_LM_ROW_IDX + rcx*4]
.cp_pk_st:
    mov [rbx + ARENA_OUT_IDS + rax*4],edx
    inc ecx
    jmp .cp_pk
.cp_legacy:
%endif
    cmp r13d,1
    jbe .fwd_ret
    cmp r12d,DF_MAX_B
    ja .fwd_ret
    mov rbx,[g_arena]
    xor ecx,ecx
.cp_top1:
    cmp ecx,r12d
    jae .fwd_ret
    mov eax,ecx
    shl eax,6                   ; b * 16 * 4
    mov edx,[rbx + ARENA_DF_CAND + rax]
    mov [rbx + ARENA_OUT_IDS + rcx*4],edx
    inc ecx
    jmp .cp_top1

.fwd_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

fatal_sync:
    mov rdi,0xE001
    jmp fail_exit

; ============================================================================
; DFlash-2 GPU Driver:
;   dflash_inject_taps(edi = B)
;   dflash_inject_taps_ex(edi = B, esi = row0, rdx = row_idx_or_0)
;   dflash_draft_block(edi = anchor_tok, esi = base_pos, edx = slot_id)
;   dflash_draft_batch(edi = M, esi = K)  [SERVE_CB]
; ============================================================================
dflash_inject_taps:
    xor esi,esi
    xor edx,edx
dflash_inject_taps_ex:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov r12d,edi                ; B
    mov r13d,esi                ; row0 (used when row_idx == 0)
    mov r14,rdx                 ; optional u32* row_idx for gathered inject
    mov r15,[g_act]

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; 1. Concat 5 target taps [5, 512, 6656] -> Q8_1 [B, 33280]
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_FC_Q8]
    mov [r9+0x00],rax
    imul rcx,r13,MG_D_MODEL * 4
    lea rax,[r15 + ACT_TAPS + rcx]
    mov [r9+0x08],rax
    mov [r9+0x10],r12d
    xor eax,eax
    test r14,r14
    setnz al
    mov [r9+0x14],eax           ; use_idx
    mov [r9+0x18],r14           ; row_idx
    mov eax,r12d
    shl eax,16                  ; B * 2048 * 32
    ENQ_REG KSLOT_DF_CONCAT_Q8, eax, 32, 0, 1

    ; 2. fc.weight (6656 x 33280 Q4_K) -> ACT_DF_X
    lea rdi,[r15 + ACT_DF_X]
    mov rsi,[g_df_fc]
    lea rdx,[r15 + ACT_DF_FC_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,(MG_D_MODEL * 5)
    mov r10d,r12d
    call dispatch_q4k_mm

    ; 3. enc.output_norm (eps=1e-5) -> ACT_X_Q8
    ALLOC_KA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[g_df_enc_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    mov qword [r9+0x20],0
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 4. For each of 5 draft layers: K_ctx, V_ctx -> k_norm + RoPE -> F16 KV cache
    xor ebx,ebx
    lea rbp,[g_df_layers]
.inj_lp:
    cmp ebx,DF_N_LAYER
    jae .inj_sync

    lea rdi,[r15 + ACT_DF_K]
    mov rsi,[rbp + DFLayer.attn_k]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dispatch_q4k_mm

    lea rdi,[r15 + ACT_DF_V]
    mov rsi,[rbp + DFLayer.attn_v]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dispatch_q4k_mm_nb     ; concurrent with K_ctx!

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_V]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.k_cache]
    mov [r9+0x18],rax
    mov rax,[rbp + DFLayer.v_cache]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov rax,[rbp + DFLayer.attn_k_norm]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x38],rax
    mov rax,[g_arena]
    lea rax,[rax + ARENA_ROW_META + r13*8]
    mov [r9+0x40],rax
    mov dword [r9+0x48],0       ; mode = 0 (inject)
    mov dword [r9+0x4C],0
    mov eax,r12d
    shl eax,9                   ; B * 16 * 32
    ENQ_REG KSLOT_DF_QK_ROPE_KV, eax, 32, 0, 1

    add rbp,DFLayer_size
    inc ebx
    jmp .inj_lp

.inj_sync:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dflash_draft_block(edi = anchor_tok, esi = base_pos, edx = slot_id)
; Produces 15 draft tokens in df_draft_ids[0..14].
dflash_draft_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; base_pos
    mov r14d,edx                ; slot_id
    mov r15,[g_act]

    ; 1. Build df_inp_ids = [anchor_tok, MASK, ..., MASK] and ARENA_ROW_META
    mov [df_inp_ids],r12d
    mov rbp,[g_arena]
    add rbp,ARENA_ROW_META
    xor ecx,ecx
.init_b:
    cmp ecx,DF_BLOCK_SIZE
    jae .init_b_done
    test ecx,ecx
    jz .set_rm
    mov dword [df_inp_ids + rcx*4],MG_TOK_MASK
.set_rm:
    lea eax,[r13d + ecx]
    mov [rbp + rcx*8 + 0],eax
    mov [rbp + rcx*8 + 4],r14d
    inc ecx
    jmp .init_b
.init_b_done:

    ; 2. GPU raw Q4_K embedding (NO weightless RMSNorm!) -> ACT_DF_X
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    mov rdi,[g_arena]
    add rdi,ARENA_TOK_IDS
    lea rsi,[df_inp_ids]
    mov ecx,DF_BLOCK_SIZE
    rep movsd
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    mov rax,[g_tok_embd_gpu]
    mov [r9+0x08],rax
    mov rax,[g_arena]
    add rax,ARENA_TOK_IDS
    mov [r9+0x10],rax
    mov dword [r9+0x18],0       ; do_norm = 0 (raw!)
    mov dword [r9+0x1C],0
    ENQ_REG KSLOT_EMBED_Q4K, (DF_BLOCK_SIZE * 256), 256, 26656, 1

    ; 3. 5 DFlash-2 layers (all B = 16)
    xor ebx,ebx
    lea rbp,[g_df_layers]
.df_lp:
    cmp ebx,DF_N_LAYER
    jae .df_layers_done

    ; 3a. attn_norm (F32 only -> ACT_DF_NORM)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.attn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 3b. attn_conv_proj (BF16 1664 x 6656) -> ACT_DF_DYN
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.attn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov dword [r9+0x1C],DF_BLOCK_SIZE
    cmp dword [g_wmma_i8],0
    jne .df_attn_conv_i8
    mov eax,(DF_CONV_PROJ_DIM / 8) * ((DF_BLOCK_SIZE + 7) >> 3) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .df_attn_conv_done
.df_attn_conv_i8:
    mov eax,(DF_CONV_PROJ_DIM / 32) * ((DF_BLOCK_SIZE + 31) >> 5) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.df_attn_conv_done:

    ; 3c. attn_conv side=0 + inline Q8_1 -> ACT_X_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0       ; side = 0
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3d. Q (4096), K (1024), V (1024) via hardware WMMA
    lea rdi,[r15 + ACT_DF_Q]
    mov rsi,[rbp + DFLayer.attn_q]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_Q_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm

    lea rdi,[r15 + ACT_DF_K]
    mov rsi,[rbp + DFLayer.attn_k]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm_nb     ; concurrent with Q_proj!

    lea rdi,[r15 + ACT_DF_V]
    mov rsi,[rbp + DFLayer.attn_v]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm_nb     ; concurrent with Q_proj & K_proj!

    ; 3e. QK-norm + RoPE in-place (mode = 1)
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DFLayer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DFLayer.attn_k_norm]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x38],rax
    mov rax,[g_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x40],rax
    mov dword [r9+0x48],1       ; mode = 1 (draft)
    mov dword [r9+0x4C],0
    mov eax,DF_BLOCK_SIZE * 64 * 32
    ENQ_REG KSLOT_DF_QK_ROPE_KV, eax, 32, 0, 1

    ; 3f. Non-causal SWA-2048 GQA (32 Q / 8 KV) + inline Q8_1 -> ACT_ATTN_Q8
    ALLOC_KA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_V]
    mov [r9+0x18],rax
    mov rax,[rbp + DFLayer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DFLayer.v_cache]
    mov [r9+0x28],rax
    mov [r9+0x30],r13d          ; base_pos
    mov [r9+0x34],r14d          ; slot_id
    mov dword [r9+0x38],DF_BLOCK_SIZE
    mov dword [r9+0x3C],0
    mov eax,((DF_BLOCK_SIZE + 1) >> 1) * 8 * 256  ; 64 WGs x 8 waves (cooperative LDS GQA!)
    ENQ_REG KSLOT_DF_GQA_Q8, eax, 256, 8192, 1

    ; 3g. O_proj (6656 x 4096) -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.attn_o]
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_Q_DIM
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm

    ; 3h. attn_conv side=1 + residual (ACT_DF_X += conv(ACT_SUB))
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1       ; side = 1
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3i. ffn_norm (F32 -> ACT_DF_NORM)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.ffn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 3j. ffn_conv_proj (BF16 1664 x 6656) -> ACT_DF_DYN
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.ffn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov dword [r9+0x1C],DF_BLOCK_SIZE
    cmp dword [g_wmma_i8],0
    jne .df_ffn_conv_i8
    mov eax,(DF_CONV_PROJ_DIM / 8) * ((DF_BLOCK_SIZE + 7) >> 3) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .df_ffn_conv_done
.df_ffn_conv_i8:
    mov eax,(DF_CONV_PROJ_DIM / 32) * ((DF_BLOCK_SIZE + 31) >> 5) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.df_ffn_conv_done:

    ; 3k. ffn_conv side=0 + inline Q8_1 -> ACT_X_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3l. FFN Gate+Up (39936 x 6656) -> ACT_FFN_GU
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + DFLayer.ffn_gu]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_GU_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm

    ; 3m. SwiGLU + inline Q8_1 -> ACT_FFN_Q8
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov eax,DF_BLOCK_SIZE * 78 * 256
    ENQ_REG KSLOT_SWIGLU_Q8, eax, 256, 0, 1

    ; 3n. FFN Down (6656 x 19968) -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.ffn_down]
    lea rdx,[r15 + ACT_FFN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_D_FF
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm

    ; 3o. ffn_conv side=1 + residual (ACT_DF_X += conv(ACT_SUB))
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    add rbp,DFLayer_size
    inc ebx
    jmp .df_lp

.df_layers_done:
    ; 4. Final output_norm -> BOTH Q8_1 (ACT_X_Q8) AND F32 (ACT_DF_NORM)
    ALLOC_KA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[g_df_out_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 5. selector_hidden (BF16 256 x 6656) on rows 1..15 -> ARENA_DF_GATES
    ALLOC_KA r9
    mov rax,[g_arena]
    add rax,ARENA_DF_GATES
    mov [r9+0x00],rax
    mov rax,[g_df_sel_hidden]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM + MG_D_MODEL * 4]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_SEL_RANK
    mov dword [r9+0x1C],DF_N_DRAFT
    cmp dword [g_wmma_i8],0
    jne .df_sel_i8
    mov eax,(DF_SEL_RANK / 8) * ((DF_N_DRAFT + 7) >> 3) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .df_sel_done
.df_sel_i8:
    mov eax,(DF_SEL_RANK / 32) * ((DF_N_DRAFT + 31) >> 5) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.df_sel_done:

    ; 6. Shared target LM head (202048 x 6656 Q4_K via WMMA) -> ACT_DF_LOGITS
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dispatch_q4k_mm

    ; 7. Top-16 on draft rows 1..15 -> ARENA_DF_UNARY + ARENA_DF_CAND
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_LOGITS + MG_VOCAB * 4]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_VOCAB
    mov dword [r9+0x1C],0
    mov eax,DF_N_DRAFT * 64 * 256
    ENQ_REG KSLOT_DF_TOPK16_S1, eax, 256, 6144, 1

    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_DF_UNARY]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_DF_CAND]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,DF_N_DRAFT * 256
    ENQ_REG KSLOT_DF_TOPK16_S2, eax, 256, 10240, 1

    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync

    ; 8. CPU 15-step greedy selector walk (~6 us) -> df_draft_ids[0..14]
    mov edi,r12d
    mov rbx,[g_arena]
    lea rsi,[rbx + ARENA_DF_CAND]
    lea rdx,[rbx + ARENA_DF_UNARY]
    lea rcx,[rbx + ARENA_DF_GATES]
    lea r8,[df_draft_ids]
    call dflash_select_walk

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifdef SERVE_CB
; dflash_draft_batch(edi = M, esi = K):
; Drafts (K - 1) tokens per slot across cb_df_slots[0..M-1] in one B = M * K forward
; (B <= DF_MAX_B), storing slot m's drafts at b_df_draft_ids[m * K .. m * K + K - 2].
dflash_draft_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov r12d,edi                ; M
    mov r13d,esi                ; K
    mov r14d,edi
    imul r14d,esi               ; B = M * K
    mov r15,[g_act]

    ; 1. Build b_df_inp_ids[0..B-1] and ARENA_ROW_META[0..B-1]
    mov rbp,[g_arena]
    add rbp,ARENA_ROW_META
    xor ebx,ebx                 ; m = 0..M-1
    xor r8d,r8d                 ; row = 0..B-1
.bd_init_m:
    cmp ebx,r12d
    jae .bd_init_done
    mov ecx,[cb_df_slots + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rdx,[cb_slots + rax]
    mov r9d,[rdx + CBSlot.last_tok]
    mov r10d,[rdx + CBSlot.pos]
    xor r11d,r11d               ; j = 0..K-1
.bd_init_j:
    cmp r11d,r13d
    jae .bd_init_m_next
    mov eax,MG_TOK_MASK
    test r11d,r11d
    cmovz eax,r9d
    mov [b_df_inp_ids + r8*4],eax
    lea eax,[r10d + r11d]
    mov [rbp + r8*8 + 0],eax
    mov [rbp + r8*8 + 4],ecx
    inc r8d
    inc r11d
    jmp .bd_init_j
.bd_init_m_next:
    inc ebx
    jmp .bd_init_m
.bd_init_done:

    ; 2. Raw Q4_K embedding -> ACT_DF_X
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    mov rdi,[g_arena]
    add rdi,ARENA_TOK_IDS
    lea rsi,[b_df_inp_ids]
    mov ecx,r14d
    rep movsd
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    mov rax,[g_tok_embd_gpu]
    mov [r9+0x08],rax
    mov rax,[g_arena]
    add rax,ARENA_TOK_IDS
    mov [r9+0x10],rax
    mov dword [r9+0x18],0       ; do_norm = 0
    mov dword [r9+0x1C],0
    mov eax,r14d
    shl eax,8
    ENQ_REG KSLOT_EMBED_Q4K, eax, 256, 26656, 1

    ; 3. 5 DFlash-2 layers across all B = M * K rows
    xor ebx,ebx
    lea rbp,[g_df_layers]
.bd_lp:
    cmp ebx,DF_N_LAYER
    jae .bd_layers_done

    ; 3a. attn_norm (F32 -> ACT_DF_NORM)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.attn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,r14d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 3b. attn_conv_proj (BF16 1664 x 6656) -> ACT_DF_DYN
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.attn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov [r9+0x1C],r14d
    cmp dword [g_wmma_i8],0
    jne .bd_attn_conv_i8
    lea eax,[r14d + 7]
    shr eax,3
    imul eax,eax,(DF_CONV_PROJ_DIM / 8) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .bd_attn_conv_done
.bd_attn_conv_i8:
    lea eax,[r14d + 31]
    shr eax,5
    imul eax,eax,(DF_CONV_PROJ_DIM / 32) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.bd_attn_conv_done:

    ; 3c. attn_conv side=0 (block_k = K) + inline Q8_1 -> ACT_X_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0       ; side = 0
    mov [r9+0x34],r13d          ; block_k = K
    mov eax,r14d
    shl eax,13                  ; B * 256 * 32
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3d. Q, K, V projections
    lea rdi,[r15 + ACT_DF_Q]
    mov rsi,[rbp + DFLayer.attn_q]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_Q_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r14d
    call dispatch_q4k_mm

    lea rdi,[r15 + ACT_DF_K]
    mov rsi,[rbp + DFLayer.attn_k]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r14d
    call dispatch_q4k_mm_nb

    lea rdi,[r15 + ACT_DF_V]
    mov rsi,[rbp + DFLayer.attn_v]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r14d
    call dispatch_q4k_mm_nb

    ; 3e. QK-norm + RoPE in-place (mode = 1)
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DFLayer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DFLayer.attn_k_norm]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x38],rax
    mov rax,[g_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x40],rax
    mov dword [r9+0x48],1       ; mode = 1
    mov dword [r9+0x4C],0
    mov eax,r14d
    shl eax,11                  ; B * 64 * 32
    ENQ_REG KSLOT_DF_QK_ROPE_KV, eax, 32, 0, 1

    ; 3f. Batched per-slot non-causal SWA-2048 GQA + inline Q8_1 -> ACT_ATTN_Q8
    ALLOC_KA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_V]
    mov [r9+0x18],rax
    mov rax,[rbp + DFLayer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DFLayer.v_cache]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov dword [r9+0x34],0
    mov [r9+0x38],r13d          ; K
    lea eax,[r13d + 1]
    shr eax,1                   ; rp_per_slot = (K + 1) >> 1
    mov [r9+0x3C],eax
    mov rdx,[g_arena]
    add rdx,ARENA_ROW_META
    mov [r9+0x40],rdx           ; row_meta
    imul eax,r12d               ; M * rp_per_slot
    shl eax,11                  ; * 8 KV heads * 256 threads
    ENQ_REG KSLOT_DF_GQA_Q8, eax, 256, 8192, 1

    ; 3g. O_proj -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.attn_o]
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_Q_DIM
    mov r10d,r14d
    call dispatch_q4k_mm

    ; 3h. attn_conv side=1 (block_k = K) + residual -> ACT_DF_X
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1       ; side = 1
    mov [r9+0x34],r13d          ; block_k = K
    mov eax,r14d
    shl eax,13
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3i. ffn_norm (F32 -> ACT_DF_NORM)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.ffn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,r14d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 3j. ffn_conv_proj -> ACT_DF_DYN
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.ffn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov [r9+0x1C],r14d
    cmp dword [g_wmma_i8],0
    jne .bd_ffn_conv_i8
    lea eax,[r14d + 7]
    shr eax,3
    imul eax,eax,(DF_CONV_PROJ_DIM / 8) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .bd_ffn_conv_done
.bd_ffn_conv_i8:
    lea eax,[r14d + 31]
    shr eax,5
    imul eax,eax,(DF_CONV_PROJ_DIM / 32) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.bd_ffn_conv_done:

    ; 3k. ffn_conv side=0 (block_k = K) + inline Q8_1 -> ACT_X_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov [r9+0x34],r13d          ; block_k = K
    mov eax,r14d
    shl eax,13
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    ; 3l+3m. FFN Gate+Up + SwiGLU + inline Q8_1 -> ACT_FFN_Q8
%ifdef GFX1151
    cmp r14d,MG_B16_MAX_B
    ja .bd_ffn_fused
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + DFLayer.ffn_gu]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_GU_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r14d
    call dispatch_q4k_mm

    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov eax,r14d
    imul eax,eax,78 * 256
    ENQ_REG KSLOT_SWIGLU_Q8, eax, 256, 0, 1
    jmp .bd_ffn_done
.bd_ffn_fused:
%endif
    ALLOC_KA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.ffn_gu]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_GU_DIM
    mov dword [r9+0x1C],MG_D_MODEL
    mov [r9+0x20],r14d
    mov dword [r9+0x24],MG_FF_Q8_BYTES
    mov dword [r9+0x28],MG_D_Q8_BYTES
    mov dword [r9+0x2C],0
    lea eax,[r14d + 63]
    shr eax,6
    imul eax,eax,(MG_GU_DIM / 128) * 256
    ENQ_REG KSLOT_Q4K_WMMA_PF_GU, eax, 256, 21504, 1
.bd_ffn_done:

    ; 3n. FFN Down -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.ffn_down]
    lea rdx,[r15 + ACT_FFN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_D_FF
    mov r10d,r14d
    call dispatch_q4k_mm

    ; 3o. ffn_conv side=1 (block_k = K) + residual -> ACT_DF_X
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov [r9+0x34],r13d          ; block_k = K
    mov eax,r14d
    shl eax,13
    ENQ_REG KSLOT_DF_DYN_CONV_Q8, eax, 32, 0, 1

    add rbp,DFLayer_size
    inc ebx
    jmp .bd_lp

.bd_layers_done:
    ; 4. Final output_norm -> ACT_X_Q8 + ACT_DF_NORM
    ALLOC_KA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[g_df_out_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,r14d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 32, 1

    ; 5. selector_hidden on all B rows -> ARENA_DF_GATES
    ALLOC_KA r9
    mov rax,[g_arena]
    add rax,ARENA_DF_GATES
    mov [r9+0x00],rax
    mov rax,[g_df_sel_hidden]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_SEL_RANK
    mov [r9+0x1C],r14d
    cmp dword [g_wmma_i8],0
    jne .bd_sel_i8
    lea eax,[r14d + 7]
    shr eax,3
    imul eax,eax,(DF_SEL_RANK / 8) * 32
    ENQ_REG KSLOT_DF_BF16_MM, eax, 32, 0, 1
    jmp .bd_sel_done
.bd_sel_i8:
    lea eax,[r14d + 31]
    shr eax,5
    imul eax,eax,(DF_SEL_RANK / 32) * 64
    ENQ_REG KSLOT_DF_BF16_MM_I8, eax, 64, 2304, 1
.bd_sel_done:

    ; 6. Shared target LM head on all B rows -> ACT_DF_LOGITS
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_VOCAB
    mov r8d,MG_D_MODEL
    mov r10d,r14d
    call dispatch_q4k_mm

    ; 7. Top-16 on all B rows -> ARENA_DF_UNARY + ARENA_DF_CAND
    ALLOC_KA r9
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_LOGITS]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_VOCAB
    mov dword [r9+0x1C],0
    mov eax,r14d
    shl eax,14
    ENQ_REG KSLOT_DF_TOPK16_S1, eax, 256, 6144, 1

    ALLOC_KA r9
    mov rbx,[g_arena]
    lea rax,[rbx + ARENA_DF_UNARY]
    mov [r9+0x00],rax
    lea rax,[rbx + ARENA_DF_CAND]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,r14d
    shl eax,8
    ENQ_REG KSLOT_DF_TOPK16_S2, eax, 256, 10240, 1

    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync

    ; 8. Per-slot CPU selector walk (K - 1 steps per slot)
    mov rbp,[g_arena]
    xor ebx,ebx                 ; m = 0..M-1
.bd_walk_lp:
    cmp ebx,r12d
    jae .bd_walk_done
    mov ecx,[cb_df_slots + rbx*4]
    imul rax,rcx,CBSlot_size
    mov edi,[cb_slots + rax + CBSlot.last_tok]
    mov eax,ebx
    imul eax,r13d               ; row0 = m * K
    lea r8,[b_df_draft_ids + rax*4]
    inc eax                     ; row1 = m * K + 1 (first draft row)
    mov edx,eax
    shl edx,6                   ; row1 * 64
    lea rsi,[rbp + ARENA_DF_CAND + rdx]
    lea rdx,[rbp + ARENA_DF_UNARY + rdx]
    shl eax,10                  ; row1 * 1024
    lea rcx,[rbp + ARENA_DF_GATES + rax]
    lea r9d,[r13d - 1]
    call dflash_select_walk_n
    inc ebx
    jmp .bd_walk_lp
.bd_walk_done:

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

%ifdef SERVE_CB
; ============================================================================
; Continuous-Batching Seeded Stochastic Sampling (x86-64 SSE2, zero-libc)
;   - splitmix64_mix(rdi = u64) -> rax
;   - splitmix64_u01(rdi = &rng_state) -> xmm0 (f64 u in [0, 1))
;   - exp_f64_le0(xmm0 = x <= 0.0) -> xmm0 (exp(x), <7.1e-9 rel err)
;   - cb_sample_row(edi = samp_row, rsi = CBSlot* slot) -> eax (tok_id)
; ============================================================================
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

cb_sample_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r13d,edi                ; samp_row (0..63)
    mov r12,rsi                 ; CBSlot* slot
    mov r14,[g_arena]

    ; Read meta = ARENA_SAMP_META[samp_row]
    mov eax,r13d
    shl eax,4
    mov ebp,[r14 + ARENA_SAMP_META + rax + 4]   ; ebp = exact argmax_id
    mov r15d,[r14 + ARENA_SAMP_META + rax + 8]  ; r15d = count

    ; Greedy slot in mixed batch -> return exact argmax_id without advancing RNG
    cmp dword [r12 + CBSlot.temp],0
    je .ret_argmax

    ; top_k == 1 or empty candidate list -> advance RNG once & return exact argmax_id
    test r15d,r15d
    jz .ret_argmax_rng
    cmp dword [r12 + CBSlot.top_k],1
    je .ret_argmax_rng

    cmp r15d,SAMP_MAX_CAND
    jbe .cnt_ok
    mov r15d,SAMP_MAX_CAND
.cnt_ok:
    ; Copy count (val, idx) pairs into host BSS scratch
    mov eax,r13d
    shl eax,11                  ; samp_row * 512 * 4 = samp_row * 2048
    lea rsi,[r14 + ARENA_SAMP_VAL + rax]
    lea rdi,[samp_vals]
    mov ecx,r15d
    rep movsd
    lea rsi,[r14 + ARENA_SAMP_IDX + rax]
    lea rdi,[samp_ids]
    mov ecx,r15d
    rep movsd

    ; Shell sort descending by samp_vals (f32), tie-break ascending by samp_ids (u32)
    mov ebx,256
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

    ; 1. top_k truncation (if top_k > 0 and top_k < count)
    mov eax,[r12 + CBSlot.top_k]
    test eax,eax
    jz .topk_done
    cmp eax,r15d
    jae .topk_done
    mov r15d,eax
.topk_done:

    ; 2. Compute FP64 unnormalized softmax weights w[i] = exp((v[i] - v[0]) / temp)
    cvtss2sd xmm6,[samp_vals]           ; xmm6 = v_max
    cvtss2sd xmm7,[r12 + CBSlot.temp]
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
    cvtss2sd xmm3,[r12 + CBSlot.min_p]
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
    cvtss2sd xmm3,[r12 + CBSlot.top_p]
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
    lea rdi,[r12 + CBSlot.rng_state]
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
    lea rdi,[r12 + CBSlot.rng_state]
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

; ============================================================================
; Continuous-Batching Parallel Decode Server Loop (up to 16 concurrent slots!)
; ============================================================================
; emit_tok(edi = req_id, esi = tok_id) -> "T:<hex8>:<hex8>\n"
cb_emit_tok:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r13
    pop r12
    ret

%ifdef MG_DEBUG_MARGIN
; emit_margin(edi = req_id, esi = top1 f32, edx = top2 f32, ecx = top2 id) -> "M:<rid>:<t1>:<t2>:<id2>\n"
cb_emit_margin:
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    lea rdi,[m_margin]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r14d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r15d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r15
    pop r14
    pop r13
    pop r12
    ret
%endif

; emit_spec(rdi = CBSlot* slot) -> "R:<rid>:<att>:<acc>:<dft>\n" iff df_attempts > 0
cb_emit_spec:
    mov eax,[rdi+CBSlot.df_attempts]
    test eax,eax
    jz .ret_spec
    push r12
    mov r12,rdi
    lea rdi,[m_spec]
    call kfd_print_str
    mov edi,[r12+CBSlot.req_id]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12+CBSlot.df_attempts]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12+CBSlot.df_acc]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12+CBSlot.df_dft]
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r12
.ret_spec:
    ret

; emit_done(edi = req_id, esi = emitted_count) -> "D:<hex8>:<hex8>\n"
cb_emit_done:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    lea rdi,[m_done]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r13
    pop r12
    ret

; cb_poll_stdin(edi = blocking_flag: 1 => timeout=-1, 0 => timeout=0)
; Drains all available stdin frames while free slots exist (or CANCEL frames arrive).
cb_poll_stdin:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi                ; blocking flag

.poll_again:
    cmp dword [cb_eof],0
    jne .done

    ; poll({fd=0, events=POLLIN, revents=0}, 1, timeout)
    ; Always poll even when cb_active == MG_MAX_SLOTS so CANCEL and EOF are never starved!
    mov dword [cb_pollfd+0],0
    mov word  [cb_pollfd+4],POLLIN
    mov word  [cb_pollfd+6],0
    lea rdi,[cb_pollfd]
    mov esi,1
    xor edx,edx                 ; timeout = 0 (non-blocking)
    test r12d,r12d
    jz .do_poll
    mov edx,-1                  ; timeout = -1 (blocking when idle)
.do_poll:
    mov eax,SYS_poll
    syscall
    test eax,eax
    jle .done                   ; 0 = nothing ready, <0 = err
    xor r12d,r12d               ; after first frame, switch to non-blocking drain

    ; Read 8-byte header: [cmd, req_id]
    xor edi,edi
    lea rsi,[cb_frame]
    mov edx,8
    call read_exact
    test rax,rax
    jz .got_eof
    cmp rax,8
    jne .proto_err

    mov eax,[cb_frame+0]        ; cmd
    mov r13d,[cb_frame+4]       ; req_id
    cmp eax,1
    je .cmd_add
    cmp eax,3
    je .cmd_add_sampled
    cmp eax,2
    je .cmd_cancel
    jmp .proto_err

.cmd_add:
    ; Read [n_prompt, max_new] (8B); set default greedy sampling params
    xor edi,edi
    lea rsi,[cb_frame+8]
    mov edx,8
    call read_exact
    cmp rax,8
    jne .proto_err
    mov dword [cb_frame+16],0           ; temp = 0.0f
    mov dword [cb_frame+20],0x3F800000  ; top_p = 1.0f
    mov dword [cb_frame+24],0           ; top_k = 0
    mov dword [cb_frame+28],0           ; min_p = 0.0f
    mov qword [cb_frame+32],0           ; seed = 0
    jmp .cmd_add_common

.cmd_add_sampled:
    ; Read [n_prompt, max_new, temp(f32), top_p(f32), top_k(u32), min_p(f32), seed(u64)] (32B)
    xor edi,edi
    lea rsi,[cb_frame+8]
    mov edx,32
    call read_exact
    cmp rax,32
    jne .proto_err
    ; Sanitize temp <= 0 or NaN -> 0.0f (greedy)
    movss xmm0,[cb_frame+16]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    ja .temp_pos_ok
    mov dword [cb_frame+16],0
.temp_pos_ok:

.cmd_add_common:
    mov r14d,[cb_frame+8]       ; n_prompt
    mov ebx,[cb_frame+12]       ; max_new
    test r14d,r14d
    jz .reject_add
    cmp r14d,MG_MAX_TOTAL
    jae .reject_add
    test ebx,ebx
    jz .reject_add

    ; Overflow-safe clamp: max_new = min(max_new, MG_MAX_TOTAL - n_prompt)
    mov eax,MG_MAX_TOTAL
    sub eax,r14d
    cmp ebx,eax
    jbe .max_ok
    mov ebx,eax
.max_ok:
    ; Find free slot (gracefully reject if full instead of crashing server!)
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_free:
    cmp ecx,MG_MAX_SLOTS
    jae .reject_add
    cmp dword [rbp+CBSlot.state],SLOT_FREE
    je .got_slot
    add rbp,CBSlot_size
    inc ecx
    jmp .find_free
.got_slot:
    ; Read n_prompt * 4 bytes into slot's prompt buffer
    mov rsi,[rbp+CBSlot.prompt_ptr]
    xor edi,edi
    mov edx,r14d
    shl rdx,2
    push rdx
    call read_exact
    pop rdx
    cmp rax,rdx
    jne .proto_err

    mov dword [rbp+CBSlot.state],SLOT_PREFILL
    mov [rbp+CBSlot.req_id],r13d
    mov [rbp+CBSlot.n_prompt],r14d
    mov [rbp+CBSlot.max_new],ebx
    mov dword [rbp+CBSlot.pf_pos],0
    mov dword [rbp+CBSlot.pos],0
    mov dword [rbp+CBSlot.emitted],0
    mov dword [rbp+CBSlot.last_tok],0
    mov dword [rbp+CBSlot.df_attempts],0
    mov dword [rbp+CBSlot.df_acc],0
    mov dword [rbp+CBSlot.df_dft],0
    mov dword [rbp+CBSlot.df_synced],1
    mov eax,[cb_frame+16]
    mov [rbp+CBSlot.temp],eax
    mov eax,[cb_frame+20]
    mov [rbp+CBSlot.top_p],eax
    mov eax,[cb_frame+24]
    mov [rbp+CBSlot.top_k],eax
    mov eax,[cb_frame+28]
    mov [rbp+CBSlot.min_p],eax
    ; rng_state = splitmix64(seed ^ 0x9E3779B97F4A7C15)
    mov rdi,[cb_frame+32]
    mov rax,0x9E3779B97F4A7C15
    xor rdi,rax
    call splitmix64_mix
    mov [rbp+CBSlot.rng_state],rax
    inc dword [cb_active]
    jmp .poll_again

.reject_add:
    ; Drain r14 * 4 bytes from stdin so framing stays synchronized, then emit D:<req_id>:0
    mov rbx,r14
    shl rbx,2
.drain_lp:
    test rbx,rbx
    jz .drain_done
    mov rdx,rbx
    cmp rdx,4096
    jbe .drain_sz
    mov rdx,4096
.drain_sz:
    xor edi,edi
    lea rsi,[cb_drain_buf]
    push rdx
    call read_exact
    pop rdx
    cmp rax,rdx
    jne .proto_err
    sub rbx,rdx
    jmp .drain_lp
.drain_done:
    mov edi,r13d
    xor esi,esi
    call cb_emit_done
    jmp .poll_again

.cmd_cancel:
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_cancel:
    cmp ecx,MG_MAX_SLOTS
    jae .poll_again
    cmp dword [rbp+CBSlot.state],SLOT_FREE
    je .next_c
    cmp [rbp+CBSlot.req_id],r13d
    jne .next_c
    mov rdi,rbp
    call cb_emit_spec
    mov esi,[rbp+CBSlot.emitted]
    mov dword [rbp+CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    mov edi,r13d
    call cb_emit_done
    jmp .poll_again
.next_c:
    add rbp,CBSlot_size
    inc ecx
    jmp .find_cancel

.got_eof:
    mov dword [cb_eof],1
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.proto_err:
    mov rdi,0xE031
    jmp fail_exit

; Main continuous-batching scheduler loop!
run_cb_server:
    ; Initialize slot prompt pointers
    xor ecx,ecx
    lea rbp,[cb_slots]
    lea rax,[cb_prompts]
.init_sl:
    mov dword [rbp+CBSlot.state],SLOT_FREE
    mov [rbp+CBSlot.prompt_ptr],rax
    add rax,MG_MAX_SEQ * 4
    add rbp,CBSlot_size
    inc ecx
    cmp ecx,MG_MAX_SLOTS
    jb .init_sl
    mov dword [cb_active],0
    mov dword [cb_eof],0

    ; Announce capabilities
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,MG_MAX_TOTAL
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_slots]
    call kfd_print_str
    mov edi,MG_MAX_SLOTS
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_ready]
    call kfd_print_str

.sched_loop:
    ; Poll stdin (blocking iff cb_active == 0)
    xor edi,edi
    cmp dword [cb_active],0
    jne .nonblock
    cmp dword [cb_eof],0
    jne .exit_server
    mov edi,1
.nonblock:
    call cb_poll_stdin
    cmp dword [cb_active],0
    jne .build_batch
    cmp dword [cb_eof],0
    jne .exit_server
    jmp .sched_loop

.build_batch:
    ; When DFlash-2 is enabled and no slot is in SLOT_PREFILL:
    ;   - M == 1: run the solo DFlash-2 path (DF_BLOCK_SIZE).
    ;   - M >= 2: run batched DFlash-2 across all M slots with per-slot block size
    ;     K(M) = min(DF_BLOCK_SIZE, MG_DF_BATCH_MAX_B / M), aligned to 8 when K >= 8.
    cmp dword [g_df_enabled],0
    je .normal_batch

    xor ecx,ecx
    xor r12d,r12d               ; M = active decode slot count
    lea rbp,[cb_slots]
.chk_any_pf:
    cmp ecx,MG_MAX_SLOTS
    jae .no_pf_wait
    mov eax,[rbp+CBSlot.state]
    cmp eax,SLOT_FREE
    je .chk_next_s
    cmp eax,SLOT_PREFILL
    je .normal_batch
    mov [cb_df_slots + r12*4],ecx
    inc r12d
.chk_next_s:
    add rbp,CBSlot_size
    inc ecx
    jmp .chk_any_pf

.no_pf_wait:
    test r12d,r12d
    jz .normal_batch
    cmp r12d,1
    ja .try_batched_df

    ; Solo M == 1: check eligibility and run the single-slot DFlash-2 path
    mov ecx,[cb_df_slots]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [rbp+CBSlot.df_synced],0
    je .normal_batch
    mov eax,[rbp+CBSlot.pos]
    add eax,DF_BLOCK_SIZE
    cmp eax,MG_MAX_TOTAL
    ja .normal_batch
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .normal_batch
    jmp .got_solo

.try_batched_df:
    ; Compute K(M) = min(DF_BLOCK_SIZE, MG_DF_BATCH_MAX_B / M), aligned to 8 if >= 8
    mov eax,MG_DF_BATCH_MAX_B
    xor edx,edx
    div r12d                    ; eax = MG_DF_BATCH_MAX_B / M
    cmp eax,2
    jb .normal_batch
    cmp eax,DF_BLOCK_SIZE
    jbe .bdf_k_clamped
    mov eax,DF_BLOCK_SIZE
.bdf_k_clamped:
    cmp eax,8
    jb .bdf_k_ready
    and eax,-8
.bdf_k_ready:
    mov r13d,eax                ; r13d = K

    ; Verify every decoding slot is synced and has room for K tokens and >= 2 remaining
    xor ecx,ecx
.bdf_chk_lp:
    cmp ecx,r12d
    jae .bdf_go
    mov edx,[cb_df_slots + rcx*4]
    imul rax,rdx,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [rbp+CBSlot.df_synced],0
    je .normal_batch
    mov eax,[rbp+CBSlot.pos]
    add eax,r13d
    cmp eax,MG_MAX_TOTAL
    ja .normal_batch
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    cmp eax,2
    jb .normal_batch
    inc ecx
    jmp .bdf_chk_lp

.bdf_go:
    mov [cb_df_m],r12d
    mov [cb_df_k],r13d

    ; 1. Batched draft across all M slots (B = M * K)
    mov edi,r12d
    mov esi,r13d
    call dflash_draft_batch

    ; 2. Build B = M * K target verify batch and detect sampled slots
    mov r12d,[cb_df_m]
    mov r13d,[cb_df_k]
    mov r15,[g_arena]
    add r15,ARENA_ROW_META
    mov dword [g_want_logits],0
    xor ebx,ebx                 ; m = 0..M-1
    xor r8d,r8d                 ; row = 0..B-1
.bdf_fill_m:
    cmp ebx,r12d
    jae .bdf_fill_done
    mov ecx,[cb_df_slots + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    cmp dword [rbp+CBSlot.temp],0
    je .bdf_temp_ok
    mov dword [g_want_logits],1
.bdf_temp_ok:
    mov r9d,[rbp+CBSlot.last_tok]
    mov r10d,[rbp+CBSlot.pos]
    mov eax,ebx
    imul eax,r13d
    lea r11,[b_df_draft_ids + rax*4]
    xor edx,edx                 ; j = 0..K-1
.bdf_fill_j:
    cmp edx,r13d
    jae .bdf_fill_m_next
    test edx,edx
    jz .bdf_tok_anc
    mov eax,[r11 + rdx*4 - 4]
    jmp .bdf_tok_st
.bdf_tok_anc:
    mov eax,r9d
.bdf_tok_st:
    mov [b_tok_ids + r8*4],eax
    lea eax,[r10d + edx]
    mov [r15 + r8*8 + 0],eax
    mov [r15 + r8*8 + 4],ecx
    inc r8d
    inc edx
    jmp .bdf_fill_j
.bdf_fill_m_next:
    inc ebx
    jmp .bdf_fill_m
.bdf_fill_done:

    ; 3. Verify all B = M * K rows in one target forward pass
    mov dword [g_save_taps],1
    mov dword [g_is_df_verify],2
    mov edi,r8d                 ; B = M * K
    mov esi,r8d
    xor edx,edx
    call muse_forward_cb
    mov dword [g_is_df_verify],0
    mov dword [g_save_taps],0

    ; 4. Per-slot greedy verify / coupled inverse-CDF rejection sampling + compact inject list
    mov r12d,[cb_df_m]
    mov r13d,[cb_df_k]
    xor r14d,r14d               ; r14d = B_inj
    xor ebx,ebx                 ; m = 0..M-1
.bdf_ver_m:
    cmp ebx,r12d
    jae .bdf_ver_done
    mov ecx,[cb_df_slots + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]

    ; j_max = min(K - 1, max_new - emitted - 1)
    mov eax,[rbp+CBSlot.max_new]
    sub eax,[rbp+CBSlot.emitted]
    dec eax
    lea edx,[r13d - 1]
    cmp eax,edx
    cmova eax,edx
    push rax                    ; [rsp] = j_max (preserved across cb_sample_row)

    mov r8d,ebx
    imul r8d,r13d               ; base = m * K
    xor r15d,r15d               ; r15d = n_accept
    cmp dword [g_want_logits],0
    jne .bdf_ver_samp

    ; All-greedy batch: ARENA_OUT_IDS[base + j] already holds target argmax
    mov r10,[g_arena]
    add r10,ARENA_OUT_IDS
.bdf_gr_lp:
    cmp r15d,[rsp]
    jae .bdf_ver_slot_done
    lea eax,[r8d + r15d]
    mov edx,[r10 + rax*4]
    cmp edx,MG_TOK_EOS
    je .bdf_ver_slot_done
    cmp edx,MG_TOK_EOT
    je .bdf_ver_slot_done
    cmp edx,[b_df_draft_ids + rax*4]
    jne .bdf_ver_slot_done
    inc r15d
    jmp .bdf_gr_lp

.bdf_ver_samp:
    ; Sampled (or mixed greedy + sampled) batch: cb_sample_row handles temp == 0 and temp > 0
.bdf_rs_lp:
    cmp r15d,[rsp]
    jae .bdf_rs_bonus
    lea edi,[r8d + r15d]
    mov rsi,rbp
    push r8
    call cb_sample_row
    pop r8
    mov r10,[g_arena]
    lea edx,[r8d + r15d]
    mov [r10 + ARENA_OUT_IDS + rdx*4],eax
    cmp eax,MG_TOK_EOS
    je .bdf_ver_slot_done
    cmp eax,MG_TOK_EOT
    je .bdf_ver_slot_done
    cmp eax,[b_df_draft_ids + rdx*4]
    jne .bdf_ver_slot_done
    inc r15d
    jmp .bdf_rs_lp
.bdf_rs_bonus:
    lea edi,[r8d + r15d]
    mov rsi,rbp
    push r8
    call cb_sample_row
    pop r8
    mov r10,[g_arena]
    lea edx,[r8d + r15d]
    mov [r10 + ARENA_OUT_IDS + rdx*4],eax

.bdf_ver_slot_done:
    pop rax                     ; eax = j_max
    mov [cb_df_nacc + rbx*4],r15d
    inc dword [rbp+CBSlot.df_attempts]
    add [rbp+CBSlot.df_acc],r15d
    add [rbp+CBSlot.df_dft],eax

    ; Append accepted rows [base .. base + n_accept] to gathered tap-injection list
    mov r10,[g_arena]
    mov ecx,[cb_df_slots + rbx*4]
    mov r9d,[rbp+CBSlot.pos]
    xor edx,edx
.bdf_inj_add:
    cmp edx,r15d
    ja .bdf_ver_m_next
    lea eax,[r8d + edx]
    mov [r10 + ARENA_LM_ROW_IDX + r14*4],eax
    lea eax,[r9d + edx]
    mov [cb_inj_meta + r14*8 + 0],eax
    mov [cb_inj_meta + r14*8 + 4],ecx
    inc r14d
    inc edx
    jmp .bdf_inj_add

.bdf_ver_m_next:
    inc ebx
    jmp .bdf_ver_m
.bdf_ver_done:
    mov dword [g_want_logits],0

    ; 5. Copy compacted row_meta and inject taps for all B_inj accepted rows in one pass
    mov rdi,[g_arena]
    add rdi,ARENA_ROW_META
    lea rsi,[cb_inj_meta]
    mov ecx,r14d
    rep movsq
    mov edi,r14d
    xor esi,esi
    mov rdx,[g_arena]
    add rdx,ARENA_LM_ROW_IDX
    call dflash_inject_taps_ex

    ; 6. Emit accepted tokens for every slot in cb_df_slots[0..M-1]
    mov r12d,[cb_df_m]
    mov r13d,[cb_df_k]
    xor ebx,ebx                 ; m = 0..M-1
.bdf_em_m:
    cmp ebx,r12d
    jae .sched_loop
    mov ecx,[cb_df_slots + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r14d,ebx
    imul r14d,r13d              ; base = m * K
    mov r15d,[cb_df_nacc + rbx*4]
    xor r8d,r8d                 ; j = 0..n_accept
.bdf_em_j:
    cmp r8d,r15d
    ja .bdf_em_m_next
    mov rax,[g_arena]
    lea edx,[r14d + r8d]
    mov r10d,[rax + ARENA_OUT_IDS + rdx*4]
    inc dword [rbp+CBSlot.pos]
    cmp r10d,MG_TOK_EOS
    je .bdf_finish_slot
    cmp r10d,MG_TOK_EOT
    je .bdf_finish_slot

    mov edi,[rbp+CBSlot.req_id]
    mov esi,r10d
    push rbx
    push rbp
    push r8
    sub rsp,8
    call cb_emit_tok
    add rsp,8
    pop r8
    pop rbp
    pop rbx

    inc dword [rbp+CBSlot.emitted]
    mov [rbp+CBSlot.last_tok],r10d
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .bdf_finish_slot
    mov eax,[rbp+CBSlot.pos]
    cmp eax,MG_MAX_TOTAL
    jae .bdf_finish_slot
    inc r8d
    jmp .bdf_em_j

.bdf_finish_slot:
    mov rdi,rbp
    push rbx
    sub rsp,8
    call cb_emit_spec
    mov edi,[rbp+CBSlot.req_id]
    mov esi,[rbp+CBSlot.emitted]
    mov dword [rbp+CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    call cb_emit_done
    add rsp,8
    pop rbx

.bdf_em_m_next:
    inc ebx
    jmp .bdf_em_m

.got_solo:
    ; --- DFlash-2 16-token speculative decode block for solo slot ecx (rbp) ---
    push rcx
    push rbp
    mov edi,[rbp+CBSlot.last_tok]
    mov esi,[rbp+CBSlot.pos]
    mov edx,ecx
    call dflash_draft_block
    pop rbp
    pop rcx

    ; Build B=16 target verify batch: [last_tok, df_draft_ids[0..14]] at [pos..pos+15]
    mov eax,[rbp+CBSlot.last_tok]
    mov [b_tok_ids],eax
    mov r15,[g_arena]
    add r15,ARENA_ROW_META
    mov edx,[rbp+CBSlot.pos]
    xor r8d,r8d
.df_fill_v:
    cmp r8d,DF_BLOCK_SIZE
    jae .df_fill_done
    test r8d,r8d
    jz .df_rm_only
    mov eax,[df_draft_ids + r8*4 - 4]
    mov [b_tok_ids + r8*4],eax
.df_rm_only:
    lea eax,[edx + r8d]
    mov [r15 + r8*8 + 0],eax
    mov [r15 + r8*8 + 4],ecx
    inc r8d
    jmp .df_fill_v
.df_fill_done:
    mov dword [g_save_taps],1
    mov dword [g_is_df_verify],1
    ; Enable GPU candidate extraction iff this slot is sampled (temp > 0.0f)
    xor eax,eax
    cmp dword [rbp+CBSlot.temp],0
    je .df_wl_set
    mov eax,1
.df_wl_set:
    mov [g_want_logits],eax
    push rcx
    push rbp
    mov edi,DF_BLOCK_SIZE
    mov esi,DF_BLOCK_SIZE
    xor edx,edx
    call muse_forward_cb
    pop rbp
    pop rcx
    mov dword [g_is_df_verify],0
    mov dword [g_save_taps],0
    mov dword [g_want_logits],0

    ; Clamp max verifiable draft count to remaining tokens (matching .bdf_ver_m)
    mov r13d,[rbp+CBSlot.max_new]
    sub r13d,[rbp+CBSlot.emitted]
    dec r13d                    ; max drafts verifiable before hitting max_new
    cmp r13d,DF_N_DRAFT
    jbe .df_jmax_ok
    mov r13d,DF_N_DRAFT
.df_jmax_ok:
    ; Greedy fast path vs exact lossless coupled rejection sampling!
    cmp dword [rbp+CBSlot.temp],0
    jne .df_reject_sample

    ; Count n_accept (0..r13d): consecutive matches out_ids[k] == df_draft_ids[k], stop at EOS/EOT
    mov r15,[g_arena]
    add r15,ARENA_OUT_IDS
    xor r12d,r12d               ; r12d = n_accept
.df_chk_acc:
    cmp r12d,r13d
    jae .df_acc_done
    mov eax,[r15 + r12*4]
    cmp eax,MG_TOK_EOS
    je .df_acc_done
    cmp eax,MG_TOK_EOT
    je .df_acc_done
    cmp eax,[df_draft_ids + r12*4]
    jne .df_acc_done
    inc r12d
    jmp .df_chk_acc

.df_reject_sample:
    ; Exact lossless speculative rejection sampling (coupled 1-uniform inverse-CDF!):
    ;   For k = 0..r13d-1: sample tok from row k's filtered target dist p_k.
    ;   P(tok == d_k) == p_k(d_k), and P(tok == x | tok != d_k) == p_k(x)/(1-p_k(d_k))!
    ;   Consumes EXACTLY 1 splitmix64 draw per emitted token -> 100% N=1 == N=4 batch invariant!
    mov r15,[g_arena]
    add r15,ARENA_OUT_IDS
    xor r12d,r12d               ; r12d = n_accept
.df_rs_lp:
    cmp r12d,r13d
    jae .df_rs_bonus
    push rcx
    sub rsp,8
    mov edi,r12d
    mov rsi,rbp
    call cb_sample_row
    add rsp,8
    pop rcx
    mov [r15 + r12*4],eax
    cmp eax,MG_TOK_EOS
    je .df_acc_done
    cmp eax,MG_TOK_EOT
    je .df_acc_done
    cmp eax,[df_draft_ids + r12*4]
    jne .df_acc_done            ; rejected at k: out_ids[0..k] ready, n_accept = k!
    inc r12d
    jmp .df_rs_lp
.df_rs_bonus:
    ; All r13d drafts accepted -> sample bonus token from row r13d
    push rcx
    sub rsp,8
    mov edi,r13d
    mov rsi,rbp
    call cb_sample_row
    add rsp,8
    pop rcx
    mov [r15 + r13*4],eax
.df_acc_done:
    inc dword [rbp+CBSlot.df_attempts]
    add [rbp+CBSlot.df_acc],r12d
    add [rbp+CBSlot.df_dft],r13d
    ; n_emit_max = n_accept + 1 (out_ids[0 .. n_accept] are ALL exact target tokens!)
    ; Inject taps for the accepted positions 0..n_accept into DFlash-2 KV cache!
    ; (ARENA_ROW_META[0..n_accept] still holds exact {pos+k, slot}!)
    lea edi,[r12d + 1]
    push rcx
    push rbp
    push r12
    call dflash_inject_taps
    pop r12
    pop rbp
    pop rcx

    ; Emit out_ids[0 .. n_accept] sequentially (stopping on EOS/EOT/max_new)
    xor r13d,r13d               ; k = 0..n_accept
.df_emit_lp:
    cmp r13d,r12d
    ja .sched_loop
    mov r15,[g_arena]
    mov r10d,[r15 + ARENA_OUT_IDS + r13*4]
    inc dword [rbp+CBSlot.pos]
    cmp r10d,MG_TOK_EOS
    je .df_finish_solo
    cmp r10d,MG_TOK_EOT
    je .df_finish_solo

    mov edi,[rbp+CBSlot.req_id]
    mov esi,r10d
    push rbp
    push r12
    push r13
    call cb_emit_tok
    pop r13
    pop r12
    pop rbp

    inc dword [rbp+CBSlot.emitted]
    mov [rbp+CBSlot.last_tok],r10d
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .df_finish_solo
    mov eax,[rbp+CBSlot.pos]
    cmp eax,MG_MAX_TOTAL
    jae .df_finish_solo
    inc r13d
    jmp .df_emit_lp

.df_finish_solo:
    mov rdi,rbp
    call cb_emit_spec
    mov edi,[rbp+CBSlot.req_id]
    mov esi,[rbp+CBSlot.emitted]
    mov dword [rbp+CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    call cb_emit_done
    jmp .sched_loop

.normal_batch:
    ; Build batch up to MG_MAX_B (16) rows (Prefill-First continuous batching):
    ;   1. Pack chunked prefill tokens from SLOT_PREFILL slots up to MG_MAX_B
    ;      (prevents decode slots from starving new prefills to 1 tok/step!)
    ;   2. Otherwise fill the batch with every SLOT_DECODE slot (parallel decode, <= DF_MAX_B rows)
    xor r12d,r12d               ; B = total rows
    xor r13d,r13d               ; n_lm_rows
    xor r14d,r14d               ; single_lm_row
    mov r15,[g_arena]
    add r15,ARENA_ROW_META      ; r15 = row_meta ptr

    ; Prefill row budget: MG_PF_CHUNK minus one row per decoding slot (mixed batches)
    mov dword [g_n_mixdec],0
    mov dword [cb_pf_budget],MG_PF_CHUNK
%ifndef MG_CB_NO_MIXED
    ; Pure Prefill-First when DFlash-2 is active: mixed chunks halve MG_PF_CHUNK and trickle
    ; decode slots at 1 tok/chunk instead of letting all slots enter batched DFlash-2 together.
    cmp dword [g_df_enabled],0
    jne .budget_done
    xor ecx,ecx
    xor eax,eax
    lea rbp,[cb_slots]
.cnt_dec:
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .cnt_next
    inc eax
.cnt_next:
    add rbp,CBSlot_size
    inc ecx
    cmp ecx,MG_MAX_SLOTS
    jb .cnt_dec
    cmp eax,DF_MAX_B
    jbe .cnt_ok
    mov eax,DF_MAX_B
.cnt_ok:
    test eax,eax
    jz .budget_done
    ; With decoding slots present, prefill rows per step = min(MG_MIX_PF_ROWS, MG_PF_CHUNK - D),
    ; so decode streams keep a bounded inter-token latency while a long prompt prefills.
    mov edx,MG_PF_CHUNK
    sub edx,eax
    cmp edx,MG_MIX_PF_ROWS
    jbe .budget_set
    mov edx,MG_MIX_PF_ROWS
.budget_set:
    mov [cb_pf_budget],edx
.budget_done:
%endif

    ; Pass 1: PREFILL slots (chunked up to cb_pf_budget rows)
    mov dword [g_save_taps],0
    xor ecx,ecx
    lea rbp,[cb_slots]
.add_pf:
    cmp ecx,MG_MAX_SLOTS
    jae .pf_added
    cmp r12d,[cb_pf_budget]
    jae .pf_added
    cmp dword [rbp+CBSlot.state],SLOT_PREFILL
    jne .next_pf

    mov eax,[rbp+CBSlot.n_prompt]
    mov edx,[rbp+CBSlot.pf_pos]
    sub eax,edx                 ; rem prompt tokens
    mov ebx,[cb_pf_budget]
    sub ebx,r12d                ; free rows in this batch
    cmp eax,ebx
    jbe .pf_take
    mov eax,ebx                 ; take = min(rem, free_rows)
.pf_take:
    mov rsi,[rbp+CBSlot.prompt_ptr]
    xor r8d,r8d                 ; k = 0..take-1
.pf_row_lp:
    cmp r8d,eax
    jae .pf_slot_upd
    lea r9d,[edx + r8d]         ; prompt index = pf_pos + k
    mov r10d,[rsi + r9*4]
    mov [b_tok_ids + r12*4],r10d
    mov [b_row_slot + r12*4],ecx
    mov [r15 + r12*8 + 0],r9d   ; pos = prompt index
    mov [r15 + r12*8 + 4],ecx   ; slot
    ; Is this the final prompt token of this slot?
    lea r10d,[r9d + 1]
    cmp r10d,[rbp+CBSlot.n_prompt]
    je .pf_is_final
    mov dword [b_row_is_out + r12*4],0
    jmp .pf_row_next
.pf_is_final:
    mov dword [b_row_is_out + r12*4],1
    mov r14d,r12d
    inc r13d
.pf_row_next:
    inc r12d
    inc r8d
    jmp .pf_row_lp

.pf_slot_upd:
    add edx,eax
    mov [rbp+CBSlot.pf_pos],edx
    mov [rbp+CBSlot.pos],edx
    ; Only save/inject DFlash-2 taps for prompt chunks within the last 2048 tokens (SWA-2048!)
    cmp dword [g_df_enabled],0
    je .next_pf
    lea r8d,[edx + 2048]
    cmp r8d,[rbp+CBSlot.n_prompt]
    jb .next_pf
    mov dword [g_save_taps],1
.next_pf:
    add rbp,CBSlot_size
    inc ecx
    jmp .add_pf
.pf_added:
    ; Pure Prefill-First batch invariance: if any prefill tokens were packed (r12d > 0),
    ; run a pure prefill batch with k_gqa_wmma_pf (never mix decode tokens into prefill!).
    ; Otherwise run a pure decode batch (every decoding slot, up to DF_MAX_B rows).
    mov [cb_pf_rows],r12d
    test r12d,r12d
    jz .pure_decode
    mov dword [g_is_prefill],1
%ifdef MG_CB_NO_MIXED
    jmp .dec_added
%else
    cmp dword [g_df_enabled],0
    jne .dec_added
    ; Mixed batch: decoding slots ride along after the prefill rows (no decode stall)
    jmp .add_dec_start
%endif

.pure_decode:
    mov dword [g_is_prefill],0
    mov eax,[g_df_enabled]
    mov [g_save_taps],eax
.add_dec_start:
    ; Pass 2: DECODE slots (parallel decode: all of them, capped at the DF_MAX_B = 64 rows of
    ; the multi-row LM head; more slots than that need MG_MAX_SLOTS > 64)
    xor ecx,ecx                 ; slot idx
    lea rbp,[cb_slots]
.add_dec:
    cmp ecx,MG_MAX_SLOTS
    jae .dec_added
    mov eax,r12d
    sub eax,[cb_pf_rows]
    cmp eax,DF_MAX_B
    jae .dec_added
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .next_dec

    mov eax,[rbp+CBSlot.last_tok]
    mov [b_tok_ids + r12*4],eax
    mov [b_row_slot + r12*4],ecx
    mov dword [b_row_is_out + r12*4],1
    mov eax,[rbp+CBSlot.pos]
    mov [r15 + r12*8 + 0],eax   ; row_meta[r].pos
    mov [r15 + r12*8 + 4],ecx   ; row_meta[r].slot
    mov r14d,r12d
    inc r13d                    ; n_lm_rows++
    inc r12d                    ; B++
.next_dec:
    add rbp,CBSlot_size
    inc ecx
    jmp .add_dec
.dec_added:
    mov dword [cb_inj_dec_only],0
    cmp dword [g_is_prefill],0
    je .cb_taps_ready
    ; Mixed batch: keep decoding slots synced for DFlash-2 even when prefill rows are
    ; outside the last 2048 prompt tokens by injecting just the decode tail rows.
    mov eax,r12d
    sub eax,[cb_pf_rows]
    mov [g_n_mixdec],eax
    mov [cb_inj_cnt],eax
    test eax,eax
    jz .cb_taps_ready
    cmp dword [g_df_enabled],0
    je .cb_taps_ready
    cmp dword [g_save_taps],0
    jne .cb_taps_ready
    mov dword [g_save_taps],1
    mov dword [cb_inj_dec_only],1
.cb_taps_ready:
    ; Check if any output row in this batch belongs to a sampled slot (temp > 0.0f)
    mov dword [g_want_logits],0
    test r13d,r13d
    jz .cb_wl_done
    xor ecx,ecx
.cb_wl_lp:
    cmp ecx,r12d
    jae .cb_wl_done
    cmp dword [b_row_is_out + rcx*4],0
    je .cb_wl_next
    mov eax,[b_row_slot + rcx*4]
    imul rax,rax,CBSlot_size
    cmp dword [cb_slots + rax + CBSlot.temp],0
    je .cb_wl_next
    mov dword [g_want_logits],1
    jmp .cb_wl_done
.cb_wl_next:
    inc ecx
    jmp .cb_wl_lp
.cb_wl_done:

    ; Execute ONE fused GPU step across all B rows!
    ; (g_save_taps was already gated on last 2048 prompt tokens in .pf_slot_upd, or set for decode!)
    mov edi,r12d                ; B
    mov esi,r13d                ; n_lm_rows
    mov edx,r14d                ; single_lm_row
    call muse_forward_cb
    mov dword [g_n_mixdec],0

    ; If GPU extracted top candidates (g_want_logits==1 && !g_sampled_inline), sample active rows now!
    cmp dword [g_want_logits],0
    je .cb_samp_done
    cmp dword [g_sampled_inline],0
    jne .cb_samp_done
    xor ebx,ebx
.cb_samp_lp:
    cmp ebx,r12d
    jae .cb_samp_done
    cmp dword [b_row_is_out + rbx*4],0
    je .cb_samp_next
    ; samp_row = packed LM row (g_lm_mode 2), else (n_lm_rows == 1) ? 0 : ebx
    mov edi,ebx
    cmp dword [g_lm_mode],2
    jne .cb_srow_unpacked
    mov edi,[b_lm_g + rbx*4]
    jmp .cb_srow_ok
.cb_srow_unpacked:
    cmp r13d,1
    jne .cb_srow_ok
    xor edi,edi
.cb_srow_ok:
    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rsi,[cb_slots + rax]
    call cb_sample_row
    mov r15,[g_arena]
    mov [r15 + ARENA_OUT_IDS + rbx*4],eax
.cb_samp_next:
    inc ebx
    jmp .cb_samp_lp
.cb_samp_done:
    mov dword [g_want_logits],0
    mov dword [g_sampled_inline],0

    mov eax,[g_save_taps]
    mov dword [g_save_taps],0
    mov dword [g_is_prefill],0
    test eax,eax
    jz .skip_cb_inj
    cmp dword [cb_inj_dec_only],0
    je .cb_inj_all
    mov dword [cb_inj_dec_only],0
    mov edi,[cb_inj_cnt]
    mov esi,[cb_pf_rows]
    xor edx,edx
    call dflash_inject_taps_ex
    jmp .skip_cb_inj
.cb_inj_all:
    mov edi,r12d
    call dflash_inject_taps
.skip_cb_inj:

    ; Commit outputs for all rows with b_row_is_out[r] == 1
    mov r15,[g_arena]
    add r15,ARENA_OUT_IDS
    xor rbx,rbx                 ; r = 0..B-1
.commit_lp:
    cmp ebx,r12d
    jae .sched_loop
    cmp dword [b_row_is_out + rbx*4],0
    je .commit_next

    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r10d,[r15 + rbx*4]      ; predicted token id

    ; Advance pos for DECODE slots (PREFILL slots already set pos = n_prompt)
    cmp dword [rbp+CBSlot.state],SLOT_DECODE
    jne .was_pf
    inc dword [rbp+CBSlot.pos]
.was_pf:
    ; Check EOS / EOT
    cmp r10d,MG_TOK_EOS
    je .finish_slot
    cmp r10d,MG_TOK_EOT
    je .finish_slot

%ifdef MG_DEBUG_MARGIN
    ; Debug build: "M:<rid>:<top1 f32>:<top2 f32>" from the multi-row greedy top-16
    cmp r13d,2
    jb .no_margin
    cmp r12d,DF_MAX_B
    ja .no_margin
    push rbx
    push rbp
    push r10
    push r10
    mov edi,[rbp+CBSlot.req_id]
    mov eax,ebx
    cmp dword [g_lm_mode],2
    jne .margin_row
    mov eax,[b_lm_g + rbx*4]
.margin_row:
    shl eax,6
    mov r10,[g_arena]
    mov esi,[r10 + ARENA_DF_UNARY + rax]
    mov edx,[r10 + ARENA_DF_UNARY + rax + 4]
    mov ecx,[r10 + ARENA_DF_CAND + rax + 4]
    call cb_emit_margin
    pop r10
    pop r10
    pop rbp
    pop rbx
.no_margin:
%endif
    ; Emit token!
    mov edi,[rbp+CBSlot.req_id]
    mov esi,r10d
    push rbx
    push rbp
    call cb_emit_tok
    pop rbp
    pop rbx

    inc dword [rbp+CBSlot.emitted]
    mov [rbp+CBSlot.last_tok],r10d
    mov dword [rbp+CBSlot.state],SLOT_DECODE

    ; Check max_new or context limit
    mov eax,[rbp+CBSlot.emitted]
    cmp eax,[rbp+CBSlot.max_new]
    jae .finish_slot
    mov eax,[rbp+CBSlot.pos]
    cmp eax,MG_MAX_TOTAL
    jae .finish_slot
    jmp .commit_next

.finish_slot:
    mov rdi,rbp
    push rbx
    call cb_emit_spec
    pop rbx
    mov edi,[rbp+CBSlot.req_id]
    mov esi,[rbp+CBSlot.emitted]
    mov dword [rbp+CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    push rbx
    call cb_emit_done
    pop rbx

.commit_next:
    inc ebx
    jmp .commit_lp

.exit_server:
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

%else
; ============================================================================
; CLI mode: single request on slot 0 (B=16 chunked prefill + B=1 decode)
; ============================================================================
run_cli_request:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_prompt
    mov r13d,esi                ; max_new

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t0]
    mov eax,SYS_clock_gettime
    syscall

    mov qword [df_tot_acc],0
    mov qword [df_tot_dft],0
    xor ebx,ebx                 ; pos = 0
.pf_lp:
    mov eax,r12d
    sub eax,ebx
    mov ecx,eax
    cmp ecx,MG_PF_CHUNK
    jbe .pf_fill
    mov ecx,MG_PF_CHUNK
.pf_fill:
    ; Fill b_tok_ids[0..ecx-1] and ARENA_ROW_META[0..ecx-1] = {ebx+k, slot=0}
    mov rbp,[g_arena]
    add rbp,ARENA_ROW_META
    xor r8d,r8d
.f_lp:
    cmp r8d,ecx
    jae .f_done
    lea r9d,[ebx + r8d]
    mov r10d,[prompt_ids + r9*4]
    mov [b_tok_ids + r8*4],r10d
    mov [rbp + r8*8 + 0],r9d
    mov dword [rbp + r8*8 + 4],0
    inc r8d
    jmp .f_lp
.f_done:
    ; Only save/inject DFlash-2 taps for prompt positions within the last 2048 tokens (SWA-2048!)
    mov dword [g_save_taps],0
    cmp dword [g_df_enabled],0
    je .pf_tap_chk_done
    lea eax,[ebx + ecx + 2048]
    cmp eax,r12d
    jb .pf_tap_chk_done
    mov dword [g_save_taps],1
.pf_tap_chk_done:
    lea edx,[ebx + ecx]
    cmp edx,r12d
    je .pf_final
    ; Intermediate chunk: want 0 lm rows
    mov dword [g_is_prefill],1
    mov edi,ecx
    xor esi,esi
    xor edx,edx
    push rcx
    call muse_forward_cb
    pop rcx
    mov dword [g_is_prefill],0
    cmp dword [g_save_taps],0
    je .pf_next_chk
    push rcx
    mov edi,ecx
    call dflash_inject_taps
    pop rcx
.pf_next_chk:
    mov dword [g_save_taps],0
    add ebx,ecx
    jmp .pf_lp

.pf_final:
    ; Final chunk: want 1 lm row at index (ecx - 1)
    mov dword [g_is_prefill],1
    mov edi,ecx
    mov esi,1
    lea edx,[ecx - 1]
    push rcx
    push rdx
    call muse_forward_cb
    pop rdx
    pop rcx
    mov dword [g_is_prefill],0
    mov rax,[g_arena]
    mov r14d,[rax + ARENA_OUT_IDS + rdx*4]
    cmp dword [g_save_taps],0
    je .pf_done_inj
    mov edi,ecx
    call dflash_inject_taps
.pf_done_inj:
    mov dword [g_save_taps],0
    mov ebx,r12d
    cmp dword [cli_tf_n],0
    jne .tf_run

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t1]
    mov eax,SYS_clock_gettime
    syscall

    xor r15d,r15d
.dec_lp:
    cmp r15d,r13d
    jae .dec_done
    cmp r14d,MG_TOK_EOS
    je .dec_done
    cmp r14d,MG_TOK_EOT
    je .dec_done

    ; Emit current anchor token r14d
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    inc r15d
    cmp r15d,r13d
    jae .dec_done
    cmp ebx,MG_MAX_TOTAL
    jae .dec_done

    ; Use DFlash-2 speculative decode when enabled & room for 16-token block
    cmp dword [g_df_enabled],0
    je .dec_b1
    lea eax,[ebx + DF_BLOCK_SIZE]
    cmp eax,MG_MAX_TOTAL
    ja .dec_b1
    mov eax,r13d
    sub eax,r15d
    cmp eax,2
    jb .dec_b1

    ; 1. Draft (DF_B - 1) tokens via DFlash-2 (timed in CLI!)
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_df0]
    mov eax,SYS_clock_gettime
    syscall

    mov edi,r14d
    mov esi,ebx
    xor edx,edx
    call dflash_draft_block

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_df1]
    mov eax,SYS_clock_gettime
    syscall
    lea rdi,[ts_df0]
    lea rsi,[ts_df1]
    call diff_time_us
    add [df_draft_us],rax

    ; 2. Verify [r14d, df_draft_ids[0..DF_N_DRAFT-1]] in ONE B=DF_B target pass
    mov [b_tok_ids],r14d
    mov rbp,[g_arena]
    add rbp,ARENA_ROW_META
    xor ecx,ecx
.cli_df_fill:
    cmp ecx,DF_BLOCK_SIZE
    jae .cli_df_run
    test ecx,ecx
    jz .cli_df_rm
    mov eax,[df_draft_ids + rcx*4 - 4]
    mov [b_tok_ids + rcx*4],eax
.cli_df_rm:
    lea eax,[ebx + ecx]
    mov [rbp + rcx*8 + 0],eax
    mov dword [rbp + rcx*8 + 4],0
    inc ecx
    jmp .cli_df_fill
.cli_df_run:
    mov dword [g_save_taps],1
    mov dword [g_is_df_verify],1
    mov edi,DF_BLOCK_SIZE
    mov esi,DF_BLOCK_SIZE
    xor edx,edx
    call muse_forward_cb
    mov dword [g_is_df_verify],0
    mov dword [g_save_taps],0
    mov dword [g_is_prefill],0

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_df2]
    mov eax,SYS_clock_gettime
    syscall
    lea rdi,[ts_df1]
    lea rsi,[ts_df2]
    call diff_time_us
    add [df_verify_us],rax

    ; 3. Count n_accept (0..DF_N_DRAFT)
    mov rbp,[g_arena]
    add rbp,ARENA_OUT_IDS
    xor ecx,ecx
.cli_acc_lp:
    cmp ecx,DF_N_DRAFT
    jae .cli_acc_done
    mov eax,[rbp + rcx*4]
    cmp eax,[df_draft_ids + rcx*4]
    jne .cli_acc_done
    inc ecx
    jmp .cli_acc_lp
.cli_acc_done:
    inc qword [df_tot_rnd]
    add qword [df_tot_acc],rcx
    add qword [df_tot_dft],DF_N_DRAFT

    ; 4. Inject taps for the (n_accept + 1) accepted positions!
    push rcx
    lea edi,[ecx + 1]
    call dflash_inject_taps
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_df3]
    mov eax,SYS_clock_gettime
    syscall
    lea rdi,[ts_df2]
    lea rsi,[ts_df3]
    call diff_time_us
    add [df_inject_us],rax
    pop rcx

    ; 5. Emit accepted draft tokens out_ids[0 .. n_accept-1]; set r14d = out_ids[n_accept]
    ;    (r14d will be emitted at the top of the next .dec_lp iteration!)
    xor r8d,r8d
.cli_emit_acc:
    cmp r8d,ecx
    jae .cli_emit_bonus
    mov rbp,[g_arena]
    mov r14d,[rbp + ARENA_OUT_IDS + r8*4]
    inc ebx
    cmp r14d,MG_TOK_EOS
    je .dec_done
    cmp r14d,MG_TOK_EOT
    je .dec_done
    push rcx
    push r8
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop r8
    pop rcx
    inc r15d
    cmp r15d,r13d
    jae .dec_done
    cmp ebx,MG_MAX_TOTAL
    jae .dec_done
    inc r8d
    jmp .cli_emit_acc

.cli_emit_bonus:
    mov rbp,[g_arena]
    mov r14d,[rbp + ARENA_OUT_IDS + rcx*4]
    inc ebx
    jmp .dec_lp

.dec_b1:
    mov [b_tok_ids],r14d
    mov rbp,[g_arena]
    mov [rbp + ARENA_ROW_META + 0],ebx
    mov dword [rbp + ARENA_ROW_META + 4],0
    mov edi,1
    mov esi,1
    xor edx,edx
    call muse_forward_cb
    mov rax,[g_arena]
    mov r14d,[rax + ARENA_OUT_IDS]
    inc ebx
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t2]
    mov eax,SYS_clock_gettime
    syscall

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
    mov rdi,r15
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
    cmp r15,2
    jb .pr_tps
    test rbp,rbp
    jz .pr_tps
    mov rax,r15
    dec rax
    imul rax,rax,100000
    xor edx,edx
    div rbp
.pr_tps:
    mov rdi,rax
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str

    cmp qword [df_tot_dft],0
    je .cli_ret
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
    jmp .cli_ret

    ; Teacher forcing (--tf N): run the forced ids through the DFlash-2 verify forward in
    ; blocks of MG_MAX_B rows (the last block holds the N % MG_MAX_B remainder); per row print
    ; "F:<argmax>:<top1 logit f32>:<top2 logit f32>:<lse f32>:<logit of the next forced id f32>"
    ; (hex; NLL of the next forced id = lse - logit). Row i predicts the token after forced
    ; id i. The last forced id has no next id: its row ends after the top-2 logit, like the
    ; first line (the prefill argmax).
.tf_run:
    mov dword [g_kld_dump_fd],-1
    mov rsi,[g_kld_dump_path]
    test rsi,rsi
    jz .tf_no_kld_open
    mov edi,AT_FDCWD
    mov edx,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0x1A4              ; 0644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .tf_no_kld_open
    mov [g_kld_dump_fd],eax
    ; Write 16-byte MSLGT001 binary logit record header: "MSLGT001" + u32 rows + u32 vocab
    mov dword [kld_copy_buf + 0], 0x474C534D    ; "MSLG"
    mov dword [kld_copy_buf + 4], 0x31303054    ; "T001"
    mov ecx, [cli_tf_n]
    mov [kld_copy_buf + 8], ecx
    mov dword [kld_copy_buf + 12], MG_VOCAB
    lea r12, [kld_copy_buf]
    mov r13d, 16
.kld_hdr_wr:
    mov edi, [g_kld_dump_fd]
    mov rsi, r12
    mov edx, r13d
    mov eax, SYS_write
    syscall
    cmp rax, -4
    je .kld_hdr_wr
    test rax, rax
    jle .kld_hdr_err
    add r12, rax
    sub r13d, eax
    jnz .kld_hdr_wr
    jmp .tf_no_kld_open
.kld_hdr_err:
    mov edi, [g_kld_dump_fd]
    mov eax, SYS_close
    syscall
    mov dword [g_kld_dump_fd], -1
.tf_no_kld_open:
    lea rdi,[m_tf]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    xor edi,edi
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    xor edi,edi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    xor r15d,r15d               ; forced ids consumed
.tf_lp:
    mov r12d,[cli_tf_n]
    sub r12d,r15d               ; forced ids left
    jbe .tf_done
    lea r14d,[r12 - 1]          ; r14d = rows with a next forced id (all but the last forced id)
    cmp r12d,MG_MAX_B
    jbe .tf_rows_set
    mov r12d,MG_MAX_B           ; r12d = B = min(MG_MAX_B, left)
    mov r14d,MG_MAX_B
.tf_rows_set:
    mov rbp,[g_arena]
    add rbp,ARENA_ROW_META
    xor ecx,ecx
.tf_fill:
    cmp ecx,r12d
    jae .tf_fwd
    lea edx,[ebx + r15d]
    add edx,ecx                 ; position of forced id
    mov [rbp + rcx*8 + 0],edx
    mov dword [rbp + rcx*8 + 4],0
    mov eax,[prompt_ids + rdx*4]
    mov [b_tok_ids + rcx*4],eax
    inc ecx
    jmp .tf_fill
.tf_fwd:
    ; n_lm_rows >= 2 selects the multi-row LM head (logits + top-16) on all B rows, also for B = 1
    mov dword [g_is_df_verify],1
    mov edi,r12d
    mov esi,2
    xor edx,edx
    call muse_forward_cb
    mov dword [g_is_df_verify],0
    ; NLL of the next forced id for rows 0..r14d-1: targets -> ARENA_LM_ROW_IDX,
    ; {lse, logit} -> +0x100
    test r14d,r14d
    jz .tf_nll_done             ; 1-row last block: no next forced id
    mov rbp,[g_arena]
    xor ecx,ecx
.tf_tgt:
    lea edx,[ebx + r15d + 1]
    add edx,ecx
    mov eax,[prompt_ids + rdx*4]
    mov [rbp + ARENA_LM_ROW_IDX + rcx*4],eax
    inc ecx
    cmp ecx,r14d
    jb .tf_tgt
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    mov r10,[g_act]
    lea rax,[r10 + ACT_DF_LOGITS]
    mov [r9+0x00],rax
    lea rax,[rbp + ARENA_LM_ROW_IDX]
    mov [r9+0x08],rax
    lea rax,[rbp + ARENA_LM_ROW_IDX + 0x100]
    mov [r9+0x10],rax
    mov dword [r9+0x18],MG_VOCAB
    mov dword [r9+0x1C],0
    mov eax,r14d
    shl eax,8                   ; one 256-thread WG per row
    ENQ_REG KSLOT_ROW_NLL, eax, 256, 1040, 1
    call kfd_kick
    call kfd_sync
    test rax,rax
    js fatal_sync
.tf_nll_done:
    ; Optional full-vocab F32 logit dump (PLASM_KLD_DUMP=<path>) for exact KLD
    mov eax,[g_kld_dump_fd]
    test eax,eax
    js .tf_skip_kld_dump
    push rbx
    push r13
    push r14
    mov rsi,[g_act]
    add rsi,ACT_DF_LOGITS       ; VRAM src pointer
    mov ebx,r12d
    imul rbx,rbx,MG_VOCAB * 4   ; total bytes to write for this block
.kld_blk_lp:
    test rbx,rbx
    jz .kld_blk_done
    mov r13,65536
    cmp rbx,r13
    jae .kld_chunk_ok
    mov r13,rbx
.kld_chunk_ok:
    lea rdi,[kld_copy_buf]
    mov rcx,r13
    shr rcx,3
    rep movsq                   ; advances rsi by r13 bytes
    xor r14,r14                 ; bytes written from kld_copy_buf
.kld_wr_lp:
    cmp r14,r13
    jae .kld_wr_done
    mov edi,[g_kld_dump_fd]
    lea rax,[kld_copy_buf]
    add rax,r14
    push rsi
    mov rsi,rax
    mov rdx,r13
    sub rdx,r14
    mov eax,SYS_write
    syscall
    pop rsi
    cmp rax,-4
    je .kld_wr_lp
    test rax,rax
    jle .kld_wr_err
    add r14,rax
    jmp .kld_wr_lp
.kld_wr_err:
    mov edi,[g_kld_dump_fd]
    mov eax,SYS_close
    syscall
    mov dword [g_kld_dump_fd],-1
    jmp .kld_blk_done
.kld_wr_done:
    sub rbx,r13
    jmp .kld_blk_lp
.kld_blk_done:
    pop r14
    pop r13
    pop rbx
.tf_skip_kld_dump:
    xor r13d,r13d
.tf_pr:
    cmp r13d,r12d
    jae .tf_next
    lea rdi,[m_tf]
    call kfd_print_str
    mov rax,[g_arena]
    mov edi,[rax + ARENA_OUT_IDS + r13*4]
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    mov rax,[g_arena]
    mov ecx,r13d
    shl ecx,6
    mov edi,[rax + rcx + ARENA_DF_UNARY]
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    mov rax,[g_arena]
    mov ecx,r13d
    shl ecx,6
    mov edi,[rax + rcx + ARENA_DF_UNARY + 4]
    call kfd_print_hex64
    cmp r13d,r14d
    jae .tf_pr_nl               ; last forced id: no NLL fields
    lea rdi,[m_colon]
    call kfd_print_str
    mov rax,[g_arena]
    mov edi,[rax + ARENA_LM_ROW_IDX + 0x100 + r13*8]
    call kfd_print_hex64
    lea rdi,[m_colon]
    call kfd_print_str
    mov rax,[g_arena]
    mov edi,[rax + ARENA_LM_ROW_IDX + 0x104 + r13*8]
    call kfd_print_hex64
.tf_pr_nl:
    lea rdi,[m_nl]
    call kfd_print_str
    inc r13d
    jmp .tf_pr
.tf_next:
    add r15d,r12d
    jmp .tf_lp
.tf_done:
    mov edi,[g_kld_dump_fd]
    test edi,edi
    js .cli_ret
    mov eax,SYS_close
    syscall
    mov dword [g_kld_dump_fd],-1
.cli_ret:

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ============================================================================
; Entry point: _start
; ============================================================================
_start:
    mov r12,[rsp]
    lea r13,[rsp+8]
    mov qword [cli_ids_path],0
    mov dword [cli_max_new],64
    mov dword [cli_no_dflash],0
    mov dword [g_wmma_i8],0
    mov dword [g_kv8],0
    mov dword [cli_tf_n],0
    mov dword [g_save_taps],0
    mov qword [g_kld_dump_path],0
    mov dword [g_kld_dump_fd],-1

    ; Check PLASM_WMMA_I8=0/1/2 (explicit), PLASM_WMMA_I8_DECODE=1 (fallback),
    ; PLASM_KV8, and PLASM_KLD_DUMP in envp
    lea r14,[r13 + r12*8 + 8]
    xor r15d,r15d
.env_lp:
    mov rdi,[r14]
    test rdi,rdi
    jz .env_done
    lea rsi,[env_wmma_i8_1]
    call mp_str_eq
    test eax,eax
    jz .env_chk2
    mov dword [g_wmma_i8],1
    mov r15d,1
    jmp .env_next
.env_chk2:
    mov rdi,[r14]
    lea rsi,[env_wmma_i8_2]
    call mp_str_eq
    test eax,eax
    jz .env_chk_dec
    mov dword [g_wmma_i8],2
    mov r15d,1
    jmp .env_next
.env_chk_dec:
    mov rdi,[r14]
    lea rsi,[env_wmma_i8_dec]
    call mp_str_eq
    test eax,eax
    jz .env_chk0
    test r15d,r15d
    jnz .env_next
    mov dword [g_wmma_i8],2
    jmp .env_next
.env_chk0:
    mov rdi,[r14]
    lea rsi,[env_wmma_i8_0]
    call mp_str_eq
    test eax,eax
    jz .env_chk_kv8_1
    mov dword [g_wmma_i8],0
    mov r15d,1
    jmp .env_next
.env_chk_kv8_1:
    mov rdi,[r14]
    lea rsi,[env_kv8_1]
    call mp_str_eq
    test eax,eax
    jz .env_chk_kv8_0
    mov dword [g_kv8],1
    jmp .env_next
.env_chk_kv8_0:
    mov rdi,[r14]
    lea rsi,[env_kv8_0]
    call mp_str_eq
    test eax,eax
    jz .env_chk_kld
    mov dword [g_kv8],0
    jmp .env_next
.env_chk_kld:
    mov rdi,[r14]
    lea rsi,[env_kld_dump]
    xor ecx,ecx
.kld_pfx_lp:
    mov al,[rsi+rcx]
    test al,al
    jz .kld_pfx_hit
    cmp al,[rdi+rcx]
    jne .env_next
    inc rcx
    jmp .kld_pfx_lp
.kld_pfx_hit:
    lea rax,[rdi+rcx]
    cmp byte [rax],0
    je .env_next
    mov [g_kld_dump_path],rax
.env_next:
    add r14,8
    jmp .env_lp
.env_done:

    mov rbx,1
.arg_lp:
    cmp rbx,r12
    jae .args_done
    mov rdi,[r13 + rbx*8]
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .chk_nodf
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call mp_set_model_dir
    inc rbx
    jmp .arg_lp
.chk_nodf:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_no_dflash]
    call mp_str_eq
    test eax,eax
    jz .chk_wmma_i8
    mov dword [cli_no_dflash],1
    inc rbx
    jmp .arg_lp
.chk_wmma_i8:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_wmma_i8]
    call mp_str_eq
    test eax,eax
    jz .chk_wmma_i8_dec
    mov dword [g_wmma_i8],1
    inc rbx
    jmp .arg_lp
.chk_wmma_i8_dec:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_wmma_i8_dec]
    call mp_str_eq
    test eax,eax
    jz .chk_kv8
    mov dword [g_wmma_i8],2
    inc rbx
    jmp .arg_lp
.chk_kv8:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_kv8]
    call mp_str_eq
    test eax,eax
    jz .chk_ids
    mov dword [g_kv8],1
    inc rbx
    jmp .arg_lp
.chk_ids:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_ids_file]
    call mp_str_eq
    test eax,eax
    jz .chk_num
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13 + rbx*8]
    mov [cli_ids_path],rax
    inc rbx
    jmp .arg_lp
.chk_num:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_tf]
    call mp_str_eq
    test eax,eax
    jz .chk_num2
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_u32_zstr
    mov [cli_tf_n],eax
    inc rbx
    jmp .arg_lp
.chk_num2:
    mov rdi,[r13 + rbx*8]
    call parse_u32_zstr
    test eax,eax
    jz .next_arg
    mov [cli_max_new],eax
.next_arg:
    inc rbx
    jmp .arg_lp
.args_done:

%ifndef SERVE_CB
    lea rdi,[m_banner]
    call kfd_print_str
    cmp dword [g_wmma_i8],0
    je .no_i8_msg
    lea rdi,[m_wmma_i8_on]
    cmp dword [g_wmma_i8],2
    jne .print_i8_msg
    lea rdi,[m_wmma_i8_dec_on]
.print_i8_msg:
    call kfd_print_str
.no_i8_msg:
    cmp dword [g_kv8],0
    je .no_kv8_msg
    lea rdi,[m_kv8_on]
    call kfd_print_str
.no_kv8_msg:
%endif

    call kfd_init
    test rax,rax
    js .e_init

    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax

%macro COPY_K 2
%if (%2_SZ) > 0x4000
    %fatal Kernel %2 exceeds 16 KiB KSLOT (0x4000) limit!
%endif
    mov rdi,[g_code_vram]
    add rdi,(%1)
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro
    COPY_K KSLOT_RMSNORM_Q8,        bk_rmsnorm_q8
    COPY_K KSLOT_POSTNORM_RES,      bk_postnorm_res
    COPY_K KSLOT_Q4K_WMMA_B16,      bk_q4k_wmma_b16
    COPY_K KSLOT_QK_NORM_ROPE_KV,     bk_qk_norm_rope_kv
    COPY_K KSLOT_QK_NORM_ROPE_KV_KV8, bk_qk_norm_rope_kv_kv8
    COPY_K KSLOT_GQA_GATE_Q8,         bk_gqa_gate_q8
    COPY_K KSLOT_GQA_GATE_Q8_KV8,     bk_gqa_gate_q8_kv8
    COPY_K KSLOT_SWIGLU_Q8,         bk_swiglu_q8
    COPY_K KSLOT_LMHEAD_ARGMAX,     bk_lmhead_argmax
    COPY_K KSLOT_ARGMAX_PARTIALS,   bk_argmax_partials
    COPY_K KSLOT_DF_CONCAT_Q8,      bk_df_concat_q8
    COPY_K KSLOT_DF_BF16_MM,        bk_df_bf16_mm
    COPY_K KSLOT_DF_BF16_MM_I8,     bk_df_bf16_mm_i8
    COPY_K KSLOT_DF_DYN_CONV_Q8,    bk_df_dyn_conv_q8
    COPY_K KSLOT_DF_QK_ROPE_KV,     bk_df_qk_rope_kv
    COPY_K KSLOT_DF_GQA_Q8,         bk_df_gqa_q8
    COPY_K KSLOT_DF_TOPK16_S1,      bk_df_topk16_s1
    COPY_K KSLOT_DF_TOPK16_S2,      bk_df_topk16_s2
    COPY_K KSLOT_Q4K_WMMA_PF,       bk_q4k_wmma_pf
    COPY_K KSLOT_GQA_WMMA_PF,          bk_gqa_wmma_pf
    COPY_K KSLOT_GQA_WMMA_PF_I8,       bk_gqa_wmma_pf_i8
    COPY_K KSLOT_GQA_WMMA_PF_KV8,      bk_gqa_wmma_pf_kv8
    COPY_K KSLOT_GQA_WMMA_PF_I8_KV8,   bk_gqa_wmma_pf_i8_kv8
    COPY_K KSLOT_GQA_SPLITKV_S1,       bk_gqa_splitkv_s1
    COPY_K KSLOT_GQA_SPLITKV_S1_I8,    bk_gqa_splitkv_s1_i8
    COPY_K KSLOT_GQA_SPLITKV_S1_KV8,   bk_gqa_splitkv_s1_kv8
    COPY_K KSLOT_GQA_SPLITKV_S1_I8_KV8,bk_gqa_splitkv_s1_i8_kv8
    COPY_K KSLOT_GQA_SPLITKV_S2,    bk_gqa_splitkv_s2
    COPY_K KSLOT_Q4K_WMMA_PF_GU,    bk_q4k_wmma_pf_gu
    COPY_K KSLOT_EMBED_Q4K,         bk_embed_q4k
    COPY_K KSLOT_LOGIT_SAMPLE,      bk_logit_sample
%ifndef GFX1151
    COPY_K KSLOT_GQA_DEC_S1,        bk_gqa_dec_s1
    COPY_K KSLOT_GQA_DEC_S1_I8,     bk_gqa_dec_s1_i8
    COPY_K KSLOT_GQA_DEC_S1_KV8,    bk_gqa_dec_s1_kv8
    COPY_K KSLOT_GQA_DEC_S1_I8_KV8, bk_gqa_dec_s1_i8_kv8
    COPY_K KSLOT_GQA_DEC_S2,        bk_gqa_dec_s2
    COPY_K KSLOT_Q4K_WMMA_SK,       bk_q4k_wmma_sk
    COPY_K KSLOT_GATHER_ROWS,       bk_gather_rows
%endif
    COPY_K KSLOT_ROW_NLL,           bk_row_nll

    mov rdi,ACT_TOTAL_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_act],rax

    mov rdi,[g_act]
    add rdi,ACT_ROPE_FREQ
    lea rsi,[rope_freq_table]
    mov ecx,64 * 4
    rep movsb

    lea rdi,[gguf_path_buf]
    lea rsi,[rel_gguf]
    call mp_resolve_path
    lea rdi,[gguf_path_buf]
    call muse_load_model

    ; Optionally load DFlash-2 drafter (auto-enabled unless --no-dflash)
    cmp dword [cli_no_dflash],0
    jne .skip_df_load
    lea rdi,[df_gguf_buf]
    lea rsi,[rel_df_gguf]
    call mp_resolve_path
    lea rdi,[df_gguf_buf]
    call dflash_load_model
.skip_df_load:

%ifdef SERVE_CB
    jmp run_cb_server
%else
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
    xor r12,r12                 ; total bytes read (loop until EOF for >64 KiB pipes/files!)
    mov r13,MG_MAX_TOTAL * 4
.cli_read_lp:
    cmp r12,r13
    jae .cli_read_done
    mov edi,r14d
    lea rsi,[prompt_ids + r12]
    mov rdx,r13
    sub rdx,r12
    mov eax,SYS_read
    syscall
    test rax,rax
    js .e_ids
    jz .cli_read_done
    add r12,rax
    jmp .cli_read_lp
.cli_read_done:
    cmp r12,4
    jb .e_ids
    shr r12,2
    mov edi,r14d
    mov eax,SYS_close
    syscall
    jmp .cli_go
.def_tok:
    mov dword [prompt_ids],MG_TOK_BOS
    mov r12d,1
.cli_go:
    mov edi,r12d
    sub edi,[cli_tf_n]
    jbe .e_ids
    mov esi,[cli_max_new]
    call run_cli_request
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
%endif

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
