; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx90a/engines/qwen4/qwen4_consts.inc - Qwen4-35B-A3B Engine Constants & ABI
; ============================================================================

; --- Additional Linux x86-64 syscalls ---
%define SYS_fstat               5
%define SYS_clock_gettime       228
%define PROT_NONE               0
%define MAP_PRIVATE             0x02
%define MAP_ANONYMOUS           0x20
%define CLOCK_MONOTONIC         1

; --- GGML Quantization Type IDs ---
%define GGML_TYPE_F32           0
%define GGML_TYPE_F16           1
%define GGML_TYPE_Q8_0          8
%define GGML_TYPE_Q4_K          12
%define GGML_TYPE_Q5_K          13
%define GGML_TYPE_Q6_K          14
%define GGML_TYPE_IQ4_NL        20
%define GGML_TYPE_IQ4_XS        23
%define GGML_TYPE_BF16          30

; --- Qwen4-35B-A3B Fixed Architecture Dimensions ---
%define Q4_N_LAYER              40
%define Q4_N_EMBD               2048
%define Q4_HC_MULT              4
%define Q4_HC_DIM               8192        ; 4 * 2048
%define Q4_HC_LR                256
%define Q4_N_VOCAB              248320
%define Q4_N_HEAD               16
%define Q4_N_HEAD_KV            2
%define Q4_HEAD_DIM             256
%define Q4_ROPE_DIM             64
%define Q4_MAX_SEQ              2048
%define Q4_SSM_D_CONV           4
%define Q4_SSM_D_STATE          128
%define Q4_SSM_N_K_HEADS        16
%define Q4_SSM_N_V_HEADS        32
%define Q4_SSM_CONV_DIM         8192        ; 2*16*128 + 32*128
%define Q4_SSM_VAL_DIM          4096        ; 32*128
%define Q4_N_EXPERT             256
%define Q4_N_EXPERT_USED        8
%define Q4_N_FF_EXP             512
%define Q4_N_FF_SHEXP           512
%define Q4_PLE_N_HEADS          16
%define Q4_PLE_HEAD_DIM         128
%define Q4_PLE_HIST             9           ; (4 - 1) * 3
%define Q4_PLE_EOS_ID           248044
%define Q4_EOS_ID               248046
%define Q4_RMS_EPS_F32          0x358637BD  ; 1e-6f
%define Q4_ROPE_LOG2_THETA      0x41BA0727  ; log2(10000000.0) = 23.2534967f
%define Q4_ATTN_SCALE_F32       0x3D800000  ; 1/sqrt(256) = 0.0625f
%define Q4_GDN_QSCALE_F32       0x3DB504F3  ; 1/sqrt(128) = 0.08838835f

; --- Per-layer weight record (256 bytes per layer, 40 layers = 10 KiB) ---
struc Q4Layer
    ; Hyper-Connections (all layers)
    .hc_attn_norm:          resq 1      ; +0x00 (F32, 8192)
    .hc_attn_down_inject:   resq 1      ; +0x08 (Q8_0, 8192 x 260)
    .hc_attn_up:            resq 1      ; +0x10 (Q8_0, 256 x 8192)
    .hc_ffn_norm:           resq 1      ; +0x18 (F32, 8192)
    .hc_ffn_down_inject:    resq 1      ; +0x20 (Q8_0, 8192 x 260)
    .hc_ffn_up:             resq 1      ; +0x28 (Q8_0, 256 x 8192)

    ; Token mixer: Full Attention (il%4==3) OR Gated DeltaNet (il%4!=3)
    .attn_q:                resq 1      ; +0x30 (Q8_0, 2048x8192) OR attn_qkv_gate (2048x12288)
    .attn_k:                resq 1      ; +0x38 (Q8_0, 2048x512)  OR ssm_beta_alpha (2048x64)
    .attn_v:                resq 1      ; +0x40 (Q8_0, 2048x512)  OR ssm_conv1d (F32, 4x8192)
    .attn_out:              resq 1      ; +0x48 (Q8_0, 4096x2048) OR ssm_out (Q8_0, 4096x2048)
    .attn_q_norm:           resq 1      ; +0x50 (F32, 256)        OR ssm_dt.bias (F32, 32)
    .attn_k_norm:           resq 1      ; +0x58 (F32, 256)        OR ssm_a (F32, 32)
    .ssm_norm:              resq 1      ; +0x60 (F32, 128) (GDN only)

    ; MoE FFN (all layers)
    .ffn_gate_inp:          resq 1      ; +0x68 (F32, 2048x256)
    .ffn_gate_exps:         resq 1      ; +0x70 (3D exps, 2048x512x256)
    .ffn_up_exps:           resq 1      ; +0x78 (3D exps, 2048x512x256)
    .ffn_down_exps:         resq 1      ; +0x80 (3D exps, 512x2048x256)
    .ffn_gate_inp_shexp:    resq 1      ; +0x88 (F32, 2048)
    .ffn_gate_shexp:        resq 1      ; +0x90 (Q8_0, 2048x512)
    .ffn_up_shexp:          resq 1      ; +0x98 (Q8_0, 2048x512)
    .ffn_down_shexp:        resq 1      ; +0xA0 (Q8_0, 512x2048)

    ; Quant types & expert strides for MoE 3D tensors
    .t_gate_exps:           resd 1      ; +0xA8
    .t_up_exps:             resd 1      ; +0xAC
    .t_down_exps:           resd 1      ; +0xB0
    .is_full_attn:          resd 1      ; +0xB4 (1 if il%4==3 else 0)
    .stride_gate_exp:       resq 1      ; +0xB8 bytes per expert slice
    .stride_up_exp:         resq 1      ; +0xC0 bytes per expert slice
    .stride_down_exp:       resq 1      ; +0xC8 bytes per expert slice
    .state_idx:             resd 1      ; +0xD0 index into GDN (0..29) or KV (0..9) cache
    .pad:                   resb 44     ; pad to 256 bytes
endstruc

; --- Speculative MTP Configuration (MTP_K=3 by default, 7 for B=8) ---
%ifndef MTP_K
%define MTP_K                   3           ; 3 draft tokens -> B=4 parallel verify (sweet spot for 1-layer blk.40 MTP)
%endif
%define B_VERIFY                (MTP_K + 1) ; anchor and draft tokens
%ifdef N_SEQ
%define ST_N_SLOTS              4           ; no MTP: state, grouped MoE, alternate state and dummy (ns_pf.inc)
%else
%define ST_N_SLOTS              7           ; checkpoint ring for speculative decode
%endif

; --- GPU Runtime State & Activation Buffer Offsets (ST_TOTAL_SIZE) ---
; NS64 uses 384 MiB per sequence (24 GiB total), leaving room for the weights on a 64 GiB agent.
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define ST_SLOTS_END        (ST_N_SLOTS * ST_SLOT_STRIDE)
%define ST_KV_K             ST_SLOTS_END                ; bf16: 11 * 2048 * 2 * 256 * 2 = 22 MiB (10 trunk + 1 MTP)
%define ST_KV_V             (ST_SLOTS_END + 0x02C00000) ; bf16: 22 MiB

; Activation scratch buffers (32 MiB after the KV region)
%define ACT_BASE            (ST_SLOTS_END + 0x06000000)
%define ACT_RES_HC          (ACT_BASE + 0x0000000)  ; float[6 * 8192]   (192 KiB)
%define ACT_XN              (ACT_BASE + 0x0030000)  ; float[6 * 8192]   (192 KiB)
%define ACT_CUR             (ACT_BASE + 0x0060000)  ; float[6 * 2048]   (48 KiB)
%define ACT_HC_LO_INJ       (ACT_BASE + 0x0070000)  ; float[6 * 512]    (12 KiB, stride 2048B)
%define ACT_HC_GATE         (ACT_BASE + 0x0080000)  ; float[6 * 8192]   (192 KiB)
%define ACT_QKVZ            (ACT_BASE + 0x00B0000)  ; float[6 * 12288]  (288 KiB)
%define ACT_QKV_CONV        (ACT_BASE + 0x0100000)  ; float[6 * 8192]   (192 KiB)
%define ACT_BA              (ACT_BASE + 0x0130000)  ; float[6 * 64]     (1.5 KiB)
%define ACT_GDN_OUT         (ACT_BASE + 0x0134000)  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_QFULL      (ACT_BASE + 0x0150000)  ; float[6 * 8192]   (192 KiB)
%define ACT_ATTN_Q          (ACT_BASE + 0x0180000)  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_GATE       (ACT_BASE + 0x01A0000)  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_K          (ACT_BASE + 0x01C0000)  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_V          (ACT_BASE + 0x01C4000)  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_OUT        (ACT_BASE + 0x01D0000)  ; float[6 * 4096]   (96 KiB)
%define ACT_BLOCK_OUT       (ACT_BASE + 0x01F0000)  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_EMB         (ACT_BASE + 0x0200000)  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_KEY         (ACT_BASE + 0x0210000)  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_VAL         (ACT_BASE + 0x0240000)  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_GATED       (ACT_BASE + 0x0250000)  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_NORMED      (ACT_BASE + 0x0280000)  ; float[6 * 8192]   (192 KiB)
%define ACT_ROUTER_LOGITS   (ACT_BASE + 0x02B0000)  ; float[6 * 256]    (6 KiB)
%define ACT_TOPK_IDS        (ACT_BASE + 0x02B4000)  ; u32[6 * 8]
%define ACT_TOPK_W          (ACT_BASE + 0x02B8000)  ; float[6 * 8]
%define ACT_UNIQ_IDS        (ACT_BASE + 0x02BC000)  ; u32[48] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       (ACT_BASE + 0x02BC100)  ; u32[48] (6-bit token mask)
%define ACT_UNIQ_SLOTS      (ACT_BASE + 0x02BC200)  ; u32[48] (6 packed 4-bit slot nibbles)
%define ACT_EXP_GATE        (ACT_BASE + 0x02C0000)  ; float[6 * 8 * 512] (96 KiB)
%define ACT_EXP_UP          (ACT_BASE + 0x02E0000)  ; float[6 * 8 * 512] (96 KiB)
%define ACT_MOE_OUT         (ACT_BASE + 0x0300000)  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_OUT       (ACT_BASE + 0x0310000)  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_GATE      (ACT_BASE + 0x0320000)  ; float[6 * 4]
%define ACT_SHEXP_G         (ACT_BASE + 0x0324000)  ; float[6 * 512]     (12 KiB)
%define ACT_SHEXP_U         (ACT_BASE + 0x0328000)  ; float[6 * 512]     (12 KiB)
; Q8_1 quantized activation scratch buffers (40 bytes / 32 elements, sized for B=6!)
%define ACT_XN_Q8           (ACT_BASE + 0x0330000)  ; Q8_1[6 * 8192]     (60 KiB)
%define ACT_LO_Q8           (ACT_BASE + 0x0340000)  ; Q8_1[6 * 256]      (1.92 KiB)
%define ACT_CUR_Q8          (ACT_BASE + 0x0344000)  ; Q8_1[6 * 2048]     (15 KiB)
%define ACT_MIX_Q8          (ACT_BASE + 0x0348000)  ; Q8_1[6 * 4096]     (30 KiB)
%define ACT_SHEXP_G_Q8      (ACT_BASE + 0x0350000)  ; Q8_1[6 * 512]      (3.84 KiB)
%define ACT_EXP_G_Q8        (ACT_BASE + 0x0354000)  ; Q8_1[6 * 8 * 512]  (30 KiB)
; MTP hidden-state & scratch buffers
%define ACT_H_TRUNK         (ACT_BASE + 0x0360000)  ; float[6 * 8192]   (192 KiB: saved post-L39 res_hc for B=6!)
%define ACT_H_MTP           (ACT_BASE + 0x0390000)  ; float[8192]       (32 KiB: current MTP h_prev/h_next)
%define ACT_MTP_E_Q8        (ACT_BASE + 0x0398000)  ; Q8_1[2048]        (2560 B)
%define ACT_MTP_H_Q8        (ACT_BASE + 0x0399000)  ; Q8_1[8192]        (10240 B)
%define ACT_MTP_EH_Q8       (ACT_BASE + 0x039C000)  ; Q8_1[4 * 4096]    (20480 B)
%define ACT_HC_RES_NEW      (ACT_BASE + 0x03A4000)  ; float[4 * 8192]   (128 KiB: B=4 combined res_hc from k_hc_dn_b4)
%define ACT_HC_PART         (ACT_BASE + 0x03C4000)  ; float[4 c][4 t][512] (32 KiB: B=4 split-K hc down partials)
; Logits & Argmax (sized for B=6 tokens = 6 * 1 MiB = 6 MiB!)
%define ACT_LOGITS          (ACT_BASE + 0x0400000)  ; float[6 * 248320] (~6 MiB)
%define ACT_ARGMAX_VAL      (ACT_BASE + 0x0A00000)  ; float[6 * 2048] (48 KiB: holds 4x1940 R=128 LM head partials!)
%define ACT_ARGMAX_IDX      (ACT_BASE + 0x0A10000)  ; u32[6 * 2048]   (48 KiB)
%define ACT_ARGMAX_OUT      (ACT_BASE + 0x0A20000)  ; u32[6]
%define ACT_GQA_WS          (ACT_BASE + 0x0B00000)  ; GQA split-K workspace (0x308000 B; counters at +0 zeroed at init)
; GPU decode loop (host fix 2): device token history + lookup inputs/outputs
%define ACT_TOK_HIST        (ACT_BASE + 0x1000000)  ; u32[Q4_MAX_SEQ] tokens by position (host: prompt + verified, GPU: drafts)
%define ACT_PLE_PARAMS      (ACT_BASE + 0x1004000)  ; u64 mult[4], off[16], voc[16] (k_ple_lookup)
%define ACT_TOK_EMB         (ACT_BASE + 0x1008000)  ; float[6 * 2048] (48 KiB: k_tok_embed output)
%define ACT_STEP_STATE      (ACT_BASE + 0x1018000)  ; u32 P, K, k_last, count, stop, steps, acc (k_step_accept)
%define ACT_PATCH_TAB       (ACT_BASE + 0x1020000)  ; 2 x 256 x {u64 field VA, u32 stride, u32 kind} kernarg patch tables
%define ACT_PF_TAB          (ACT_BASE + 0x1040000)  ; run-ahead prefetch range lists [40 layers][8 hosts] x 256 B (80 KiB)
%define ACT_HC8_CTR         (ACT_BASE + 0x1060000)  ; k_hc_up_c8_b4 last-arriver counters: u32[64] at +128 (zeroed once)
%define ST_GROUP1           (ACT_BASE + 0x02000000)  ; checkpoint group 1: B_VERIFY x 64 MiB (group 0 = slots 0..B_VERIFY-1)
%define ST_TOTAL_SIZE       (ST_GROUP1 + B_VERIFY * 0x04000000)
%if B_VERIFY == 8   ; MTP_K=7: B=8 verify = two B=4 row halves (main.asm); half 1 activations at +ACT_H1_OFF
%undef ST_KV_K
%undef ST_KV_V
%undef ACT_H_TRUNK
%undef ST_GROUP1
%undef ST_TOTAL_SIZE
%define ST_KV_K             0x24000000  ; group 0 slot 7 = 0x1C000000: KV after the activations
%define ST_KV_V             0x26C00000
%define ACT_H_TRUNK         (ACT_BASE + 0x1100000)  ; float[8 * 8192]
%define ST_GROUP1           0x2C000000
%define ACT_H1_OFF          0x2A000000  ; half 1 activations: 0x4C000000 .. 0x4D000000
%define ST_TOTAL_SIZE       0x4D000000
%endif
; KV cache: [layer][pos][2][256] bf16, 1 << Q4_KV_SHIFT bytes per layer (11 layers)
%define Q4_KV_SHIFT         21

; --- Executable kernel slots in VRAM and kernarg / host exchange offsets in GTT ---
%define KSLOT_GEMV_Q8       0x00000
%define KSLOT_GEMV_F32      0x01000
%define KSLOT_GEMV_BF16     0x02000
%define KSLOT_MOE_Q4K       0x03400
%define KSLOT_MOE_Q5K       0x04000
%define KSLOT_MOE_Q6K       0x05000
%define KSLOT_MOE_IQ4XS     0x06000
%define KSLOT_HC_NORM       0x07000
%define KSLOT_HC_PRE_MIX    0x08000
%define KSLOT_HC_COMBINE    0x09000
%define KSLOT_PLE_GATE      0x0A000
%define KSLOT_PLE_CONV_ADD  0x0B000
%define KSLOT_CONV4_SILU    0x0C000
%define KSLOT_DELTA128      0x0D000
%define KSLOT_QK_NORM_ROPE  0x0E000
%define KSLOT_GQA_GATE      0x0F000
%define KSLOT_MOE_ROUTER    0x10000
%define KSLOT_SWIGLU        0x11000
%define KSLOT_SCALE_SILU    0x12000
%define KSLOT_ADD_SHEXP     0x13000
%define KSLOT_ARGMAX_S1     0x14000
%define KSLOT_ARGMAX_S2     0x15000
%define KSLOT_ZERO_F32      0x16000
%define KSLOT_INIT_HC       0x17000
%define KSLOT_QUANT_Q8_1    0x18000
%define KSLOT_GEMV_Q5K      0x19400
%define KSLOT_MTP_PACK_EH   0x1A000
%define KSLOT_COPY_F32      0x1B000
%define KSLOT_GEMV_Q8_B4    0x1C000
%define KSLOT_CONV4_SILU_B4 0x1D000
%define KSLOT_GEMV_Q4_0     0x1E000
%define KSLOT_GEMV_Q4_0_HS  0x1E800     ; 2 KiB (PLASM_HEAD_LAYOUT=split LM head: k_gemv_q4_0.asm -DHEAD_SPLIT)
%define KSLOT_HC_COMB_NORM  0x20000     ; 8 KiB slot (5.6 KiB)
%define KSLOT_DELTA128_B4   0x22000     ; 12 KiB slot (~9.9 KiB VGPR-resident)
%define KSLOT_MOE_GU_Q4K    0x25000     ; 5 KiB
%define KSLOT_MOE_GU_Q5K    0x26400     ; 7 KiB
%define KSLOT_MOE_GU_IQ4XS  0x5B000     ; 8 KiB
%define KSLOT_GEMV_Q4_0_B4  0x1F000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B4  0x16800     ; 2 KiB (shares 0x16000..0x17000 with 60B k_zero_f32!)
%define KSLOT_MOE_DN_Q5K    0x17400     ; 3 KiB (shares 0x17000..0x18000 with 128B k_init_hc!)
%define KSLOT_MOE_DN_Q6K    0x18400     ; 4 KiB (shares 0x18000..0x19400 with k_quant_q8_1)
%define KSLOT_GEMV_Q4_0_B6  0x28000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_GEMV_Q8_B6    0x29000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_CONV4_SILU_B6 0x2A000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B6  0x2B000     ; 4 KiB (up to 48 pairs)
%define KSLOT_DELTA128_B6   0x2C000     ; 16 KiB (168 VGPRs, 6 checkpoints)
%define KSLOT_HOST_EMB      0x30000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_PLE      0x3C000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_ARGMAX   0x48000     ; u32[6] read by CPU
%define KSLOT_HOST_DRAFTS   0x48040     ; u32[6] verify tokens [t0, d1..] copied by k_tok_embed, read by CPU
%define KSLOT_STEP_MIRROR   0x48080     ; u32 acc, stop, count, steps written by k_step_accept, read by CPU
%define KSLOT_STEP_RING     0x48400     ; u32[256] decoded tokens written by k_step_accept, read by CPU
%define KSLOT_HC_UP_MIX_B4      0x5D000     ; scale-SiLU + up + mix
%define KSLOT_RTR_DEDUP_B4      0x4A000     ; 4 KiB
%define KSLOT_MOE_GU_Q4K_B128   0x4C000     ; 4 KiB (R=1 b128 Q4_K GU)
%define KSLOT_DELTA128_B4_FAST  0x4D000     ; 4 KiB (256-WG GDN)
%define KSLOT_GDN_NORM_GATE_Q8  0x4E000     ; 4 KiB (B2: 128-WG GDN norm+gate+Q8_1 epilogue)
%define KSLOT_LMHEAD_B4_R128    0x4F000     ; 4 KiB (B3: 1940-WG R=128 248K LM head + local argmax)
%define KSLOT_LMHEAD_B1_R128    0x50000     ; 4 KiB (B3: 512-WG R=128 64K draft LM head + local argmax)
%define KSLOT_ARGMAX_PARTIALS   0x51000     ; 4 KiB (B3: Stage-2 argmax over R=128 partials)
%define KSLOT_MOE_GU_Q5K_B128   0x52000     ; 4 KiB (B1: R=1 b128 Q5_K GU, 44 VGPRs)
%define KSLOT_MOE_GU_IQ4XS_B128 0x53000     ; 4 KiB (B1: R=1 b128 IQ4_XS GU, 40 VGPRs)
%define KSLOT_MOE_DN_Q5K_B128   0x54000     ; 4 KiB (B1: Zero-K-loop b128 Q5_K DN, 44 VGPRs)
%define KSLOT_MOE_DN_Q6K_B128   0x55000     ; 4 KiB (B1: Zero-K-loop b128 Q6_K DN, 36 VGPRs)
%define KSLOT_GEMV_Q4_0_B4_FAST 0x56000     ; 4 KiB (B4: 2-wave b128 Q4_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GEMV_Q8_B4_FAST   0x57000     ; 4 KiB (B4: 2-wave b128 Q8_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GQA_GATE_FAST     0x60000     ; split-K GQA + gate
%define KSLOT_GDN_CONV_DELTA_B4 0x6B400     ; 5 KiB (chunked conv4+SiLU + delta rule, B=4)
%define KSLOT_GEMV_Q4_0_B4_LX   0x6A000     ; 5 KiB (B=4 Q4_0, x via LDS)
%define KSLOT_GEMV_Q5K_SK       0x6C800     ; 2 KiB (split-K Q5_K, K=8192)
%define KSLOT_SHEXP_GU_SWIGLU_B4 0x64000    ; 4 KiB (fused shexp gate+up GEMV + SwiGLU + Q8_1, B=4)
%define KSLOT_GEMV_Q4_0_B4_DUAL  0x65000    ; 4 KiB (two-matrix Q4_0 B=4 GEMV, K=2048 (GQA K+V))
%define KSLOT_GEMV_Q8_B4_K256   0x59000     ; 4 KiB (8 rows/wave64 Q8_0 B=4, K=256 hc_up, 0 B LDS)
%define KSLOT_GEMV_Q8_B4_K8192  0x5A000     ; 4 KiB (4-wave Q8_0 B=4, K=8192 hc_dn, 128 B LDS)
%define KSLOT_HC_DN_B4          0x66000     ; 8 KiB (perf_hc2: combine + norm + Q8_1 + split-K hc down, 2.5 KiB)
%define KSLOT_HC_UP_MIX2_B4     0x68000     ; 8 KiB (k_hc_up_c8_b4: up + mix after k_hc_dn_b4)
%define KSLOT_TOK_EMBED         0x6D000     ; 4 KiB (GPU loop: token embedding from a device token id, 0.7 KiB)
%define KSLOT_PLE_LOOKUP        0x6E000     ; 4 KiB (GPU loop: Engram PLE lookup from the device history, 0.9 KiB)
%define KSLOT_STEP_ACCEPT       0x6F000     ; 4 KiB (GPU loop: acceptance + kernarg patch, 1.2 KiB)
%define KSLOT_CODE_SIZE         0x70000     ; 448 KiB code arena
%if B_VERIFY == 8
%undef KSLOT_CODE_SIZE
%define KSLOT_CODE_SIZE         0x8C000
%define KSLOT_HC_UP_B8          0x79000     ; 4 KiB (B = 8 verify: k_hc_up_c8_b4.asm -DB8, both halves in one dispatch)
%define KSLOT_SHEXP_DN_B8       0x7A000     ; 4 KiB (B = 8 verify: k_gemv_q4_0_b4.asm -DB8, shexp down of both halves)
%define KSLOT_RTR_DEDUP_B8      0x7B000     ; 4 KiB (B = 8 verify: k_router_select_dedup_b4.asm -DB8, WG 1 = half 1)
%define KSLOT_MOE_B8_D          0x30000     ; B = 8 verify MoE: k_moe_*_b128.asm -DB8 at the B128 slot + 0x30000 (0x7C000, 0x82000..0x85000)
%define KSLOT_MOE_GU_Q4K_B8     0x7C000
%define KSLOT_MOE_GU_Q5K_B8     0x82000
%define KSLOT_MOE_GU_IQ4XS_B8   0x83000
%define KSLOT_MOE_DN_Q5K_B8     0x84000
%define KSLOT_MOE_DN_Q6K_B8     0x85000
%define KSLOT_QK_NORM_ROPE_B8   0x7D000     ; 4 KiB (B = 8 verify: k_qk_norm_rope.asm -DB8, tok 4..7 = half 1)
%define KSLOT_GQA_GATE_FAST_B8  0x7E000     ; 8 KiB (B = 8 verify: k_gqa_gate_fast.asm -DB8, 6.4 KiB)
%define KSLOT_GEMV_Q4_0_B4_DUAL_B8 0x80000  ; 4 KiB (B = 8 verify: k_gemv_q4_0_b4_dual.asm -DB8)
%define KSLOT_LMHEAD_B8_R128    0x81000     ; 4 KiB (B = 8 verify: k_lmhead_q4_0_b4_r128.asm -DB8, both halves, 3.6 KiB)
%define KSLOT_QUANT_Q8_1_B8     0x86000     ; 4 KiB (B = 8 verify: k_quant_q8_1.asm -DB8, both halves)
%define KSLOT_HC_NORM_B8        0x87000     ; 4 KiB (B = 8 verify: k_hc_norm.asm -DB8, layer 1 PLE norms of both halves)
%define KSLOT_PLE_GATE_B8       0x88000     ; 4 KiB (B = 8 verify: k_ple_gate.asm -DB8, 8 tokens)
%define KSLOT_PLE_CONV8         0x89000     ; 4 KiB (B = 8 verify: k_ple_conv8.asm, layer 1 PLE conv + add of 8 tokens)
%define KSLOT_GDN_CONV_DELTA_B8 0x8A000     ; 8 KiB (B = 8 verify: k_gdn_conv_delta_b4.asm -DB8, both halves in one dispatch)
%define KSLOT_GEMV_Q4_0_B8_LX   0x70000     ; 12 KiB (B = 8 verify: k_gemv_q4_0_b4_lx.asm -DB8, 9.0 KiB)
%define KSLOT_HC_DN_B8          0x73000     ; 4 KiB (B = 8 verify: k_hc_dn_b4.asm -DB8, 2.5 KiB)
%define KSLOT_SHEXP_GU_B8       0x74000     ; 4 KiB (B = 8 verify: k_shexp_gu_swiglu_b4.asm -DB8, 3.2 KiB)
%define KSLOT_GDN_NORM_GATE_B8  0x75000     ; 4 KiB (B = 8 verify: k_gdn_norm_gate_q8.asm -DB8, 1.4 KiB)
%define KSLOT_GEMV_Q8_B8_FAST   0x76000     ; 4 KiB (B = 8 verify: k_gemv_q8_b4_fast.asm -DB8, 1.9 KiB)
%define KSLOT_GEMV_BF16_B8      0x77000     ; 8 KiB (B = 8 verify: k_gemv_bf16.asm -DB8, 4.6 KiB)
%endif
%ifdef SAMPLING
%undef KSLOT_CODE_SIZE
%define KSLOT_CODE_SIZE         0x100000
%define KSLOT_SAMPLE            0xAC000     ; 16 KiB (0xAC000-0xAFFFF): k_sample
%endif
%define KSLOT_KERNARG           0x4B000
%define KSLOT_KERNARG_BASE  0x50000     ; 5632 * 128B = 704 KiB kernarg ring for B=6 async AQL
%define KSLOT_KERNARG_STRIDE 128
%define KSLOT_ARENA_SIZE    0x100000    ; 1 MiB

%ifdef N_SEQ        ; multi-sequence decode prototype (ns_host.inc)
%define NS_SEQ_STRIDE       ST_GROUP1   ; state block per sequence (slots, KV, activations; no group 1)
%define NS_GROUPS           ((N_SEQ + 3) / 4)  ; 4-row groups of the batched GEMV (k_gemv_q4_0_bn_lx)
%undef ST_TOTAL_SIZE
%define ST_TOTAL_SIZE       (NS_GROUPS * 4 * NS_SEQ_STRIDE)
%define KSLOT_GEMV_Q4_0_BN_LX KSLOT_CODE_SIZE   ; 8 KiB (k_gemv_q4_0_b4_lx.asm -DBN, 5.2 KiB)
%define NS_STUB_SIZE        0x19800     ; BN GEMV, kernel entry stubs (256 B each), NS_MOE4 kernels, MF GEMVs
%define KSLOT_NS_G4         (KSLOT_CODE_SIZE + 0x12000) ; 1 KiB: k_ns_g4 (B = 4 MoE per group, NS_MOE4)
%define KSLOT_NS_DEDUP4     (KSLOT_CODE_SIZE + 0x12400) ; 1 KiB: k_moe_dedup_b4.asm -DNIB4 (NS_MOE4)
%define KSLOT_GEMV_Q4_0_MF  (KSLOT_CODE_SIZE + 0x12800) ; 16 KiB: k_gemv_q4_0_mf (NS_MF)
%define KSLOT_GEMV_Q4_0_MFC (KSLOT_CODE_SIZE + 0x16800) ; 8 KiB: k_gemv_q4_0_mfc (NS_MF)
%define KSLOT_GEMV_Q8_0_MF  (KSLOT_CODE_SIZE + 0x18800) ; 4 KiB: k_gemv_q8_0_mf (NS_MF)
%define KSLOT_NS_GQA        (KSLOT_CODE_SIZE + 0x30000) ; 12 KiB: k_gqa_gate_fast.asm -DNS (NS_GQA, 9.3 KiB)
%ifdef NS_PF                    ; PF (ns_pf.inc): T row groups of 1 MiB; kernarg copies x T
%define ACT_NS_HCDN         (ACT_BASE + 0x1100000)
%define NS_KA_N             (N_SEQ * NS_PF)
%else
%define ACT_NS_HCDN         (ACT_LOGITS + 0x400000) ; NS_MF hc_dn K split: partials (768 KiB), counters at + 0xC0000
%define NS_KA_N             N_SEQ
%endif
%ifndef NS_GEN
%define NS_GEN              32          ; generated tokens per sequence
%endif
%ifndef NS_BASE
%define NS_BASE             0           ; sequence s uses the synthetic prompt of s + NS_BASE
%endif
%endif
