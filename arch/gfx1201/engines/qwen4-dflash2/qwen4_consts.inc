; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/qwen4/qwen4_consts.inc - Qwen4-35B-A3B Engine Constants & ABI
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

; --- Speculative MTP Configuration (override with -DMTP_K=3|4|5) ---
%ifndef MTP_K
%define MTP_K                   3           ; 3 draft tokens -> B=4 parallel verify (sweet spot for 1-layer blk.40 MTP)
%endif
%define B_VERIFY                (MTP_K + 1) ; 4, 5, 6, or 8
%define ST_N_SLOTS              9           ; 9-slot checkpoint ring (0ms rollback on k=0..7!)

; --- GPU Runtime State & Activation Buffer Offsets (inside 768 MiB state BO) ---
; 9 x 64 MiB state slots (0..8) = 576 MiB for 0.000ms zero-copy B=8 rollback on ANY k in 0..7!
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define ST_KV_K             0x24000000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB (10 trunk + 1 MTP)
%define ST_KV_V             0x26C00000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB

; Activation scratch buffers (starting at +0x2A000000, sized for B=8 verify!)
%define ACT_RES_HC          0x2A000000  ; float[8 * 8192]   (256 KiB)
%define ACT_XN              0x2A040000  ; float[8 * 8192]   (256 KiB)
%define ACT_CUR             0x2A080000  ; float[8 * 2048]   (64 KiB)
%define ACT_HC_LO_INJ       0x2A090000  ; float[8 * 512]    (16 KiB, stride 2048B)
%define ACT_HC_GATE         0x2A0A0000  ; float[8 * 8192]   (256 KiB)
%define ACT_QKVZ            0x2A0E0000  ; float[8 * 12288]  (384 KiB)
%define ACT_QKV_CONV        0x2A140000  ; float[8 * 8192]   (256 KiB)
%define ACT_BA              0x2A180000  ; float[8 * 64]     (2 KiB)
%define ACT_GDN_OUT         0x2A184000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_QFULL      0x2A1B0000  ; float[8 * 8192]   (256 KiB)
%define ACT_ATTN_Q          0x2A1F0000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_GATE       0x2A210000  ; float[8 * 4096]   (128 KiB)
%define ACT_ATTN_K          0x2A230000  ; float[8 * 512]    (16 KiB)
%define ACT_ATTN_V          0x2A234000  ; float[8 * 512]    (16 KiB)
%define ACT_ATTN_OUT        0x2A240000  ; float[8 * 4096]   (128 KiB)
%define ACT_BLOCK_OUT       0x2A260000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_EMB         0x2A270000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_KEY         0x2A280000  ; float[8 * 8192]   (256 KiB)
%define ACT_PLE_VAL         0x2A2C0000  ; float[8 * 2048]   (64 KiB)
%define ACT_PLE_GATED       0x2A2D0000  ; float[8 * 8192]   (256 KiB)
%define ACT_PLE_NORMED      0x2A310000  ; float[8 * 8192]   (256 KiB)
%define ACT_ROUTER_LOGITS   0x2A350000  ; float[8 * 256]    (8 KiB)
%define ACT_TOPK_IDS        0x2A354000  ; u32[8 * 8]
%define ACT_TOPK_W          0x2A358000  ; float[8 * 8]
%define ACT_UNIQ_IDS        0x2A35C000  ; u32[64] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       0x2A35C100  ; u32[64] (8-bit token mask)
%define ACT_UNIQ_SLOTS      0x2A35C200  ; u32[64] (8 packed 4-bit slot nibbles = u32)
%define ACT_EXP_GATE        0x2A360000  ; float[8 * 8 * 512] (128 KiB)
%define ACT_EXP_UP          0x2A380000  ; float[8 * 8 * 512] (128 KiB)
%define ACT_MOE_OUT         0x2A3A0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_OUT       0x2A3B0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_GATE      0x2A3C0000  ; float[8 * 4]
%define ACT_SHEXP_G         0x2A3C4000  ; float[8 * 512]     (16 KiB)
%define ACT_SHEXP_U         0x2A3C8000  ; float[8 * 512]     (16 KiB)
; Q8_1 quantized activation scratch buffers (40 bytes / 32 elements, sized for B=8!)
%define ACT_XN_Q8           0x2A3D0000  ; Q8_1[8 * 8192]     (80 KiB)
%define ACT_LO_Q8           0x2A3E8000  ; Q8_1[8 * 256]      (2.56 KiB)
%define ACT_CUR_Q8          0x2A3EC000  ; Q8_1[8 * 2048]     (20 KiB)
%define ACT_MIX_Q8          0x2A3F4000  ; Q8_1[8 * 4096]     (40 KiB)
%define ACT_SHEXP_G_Q8      0x2A400000  ; Q8_1[8 * 512]      (5.12 KiB)
%define ACT_EXP_G_Q8        0x2A404000  ; Q8_1[8 * 8 * 512]  (40 KiB)
; MTP hidden-state & scratch buffers
%define ACT_H_TRUNK         0x2A410000  ; float[8 * 8192]    (256 KiB)
%define ACT_H_MTP           0x2A450000  ; float[8192]        (32 KiB)
%define ACT_MTP_E_Q8        0x2A458000  ; Q8_1[2048]         (2560 B)
%define ACT_MTP_H_Q8        0x2A459000  ; Q8_1[8192]         (10240 B)
%define ACT_MTP_EH_Q8       0x2A45C000  ; Q8_1[4 * 4096]     (20480 B)
; Logits & Argmax (sized for B=8 tokens = 8 * 1 MiB = 8 MiB!)
%define ACT_LOGITS          0x2A500000  ; float[8 * 248320] (~8 MiB)
%define ACT_ARGMAX_VAL      0x2AD00000  ; float[8 * 2048] (64 KiB: holds 8x1940 R=128 LM head partials!)
%define ACT_ARGMAX_IDX      0x2AD10000  ; u32[8 * 2048]   (64 KiB)
%define ACT_ARGMAX_OUT      0x2AD20000  ; u32[8]
%define ST_TOTAL_SIZE       0x30000000  ; 768 MiB

; --- Executable Kernel & Kernarg GTT Arena (256 KiB = 0x40000) ---
%define KSLOT_GEMV_Q8       0x00000
%define KSLOT_GEMV_F32      0x01000
%define KSLOT_GEMV_BF16     0x02000
%define KSLOT_MOE_Q4K       0x03000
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
%define KSLOT_GEMV_Q5K      0x19000
%define KSLOT_MTP_PACK_EH   0x1A000
%define KSLOT_COPY_F32      0x1B000
%define KSLOT_GEMV_Q8_B4    0x1C000
%define KSLOT_CONV4_SILU_B4 0x1D000
%define KSLOT_GEMV_Q4_0     0x1E000
%define KSLOT_HC_COMB_NORM  0x20000     ; 8 KiB slot (5.6 KiB)
%define KSLOT_DELTA128_B4   0x22000     ; 12 KiB slot (~9.9 KiB VGPR-resident)
%define KSLOT_MOE_GU_Q4K    0x25000     ; 4 KiB
%define KSLOT_MOE_GU_Q5K    0x26000     ; 4 KiB
%define KSLOT_MOE_GU_IQ4XS  0x27000     ; 4 KiB
%define KSLOT_GEMV_Q4_0_B4  0x1F000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B4  0x16800     ; 2 KiB (shares 0x16000..0x17000 with 60B k_zero_f32!)
%define KSLOT_MOE_DN_Q5K    0x17400     ; 3 KiB (shares 0x17000..0x18000 with 128B k_init_hc!)
%define KSLOT_MOE_DN_Q6K    0x18400     ; 3 KiB (shares 0x18000..0x19000 with 528B k_quant_q8_1!)
%define KSLOT_GEMV_Q4_0_B6  0x28000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_GEMV_Q8_B6    0x29000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_CONV4_SILU_B6 0x2A000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B6  0x2B000     ; 4 KiB (up to 48 pairs)
%define KSLOT_DELTA128_B6   0x2C000     ; 16 KiB (168 VGPRs, 6 checkpoints)
%define KSLOT_HOST_EMB      0x00000     ; float[8 * 2048] (64 KiB) written by CPU in g_arena
%define KSLOT_HOST_PLE      0x10000     ; float[8 * 2048] (64 KiB) written by CPU in g_arena
%define KSLOT_HOST_ARGMAX   0x20000     ; u32[8] read by CPU in g_arena
%define KSLOT_HC_UP_MIX_B4      0x49000     ; 4 KiB
%define KSLOT_RTR_DEDUP_B4      0x4A000     ; 4 KiB
%define KSLOT_MOE_GU_Q4K_B128   0x4C000     ; 4 KiB (B1: R=1 b128 Q4_K GU, 1.75x faster!)
%define KSLOT_DELTA128_B4_FAST  0x4D000     ; 4 KiB (B2: 256-WG b128 VOPD GDN, 518 GB/s!)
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
; --- True Single-Read B=8 Verify Kernels (in g_code_vram 512 KiB) ---
%define KSLOT_GEMV_Q4_0_B8      0x6E000     ; 4 KiB (48 VGPRs, single-read W for B=8)
%define KSLOT_GEMV_Q8_B8        0x6F000     ; 4 KiB (44 VGPRs, single-read W for B=8, K>=512 & K=256)
%define KSLOT_GEMV_F32_B8       0x70000     ; 4 KiB (36 VGPRs, single-read W for B=8)
%define KSLOT_GEMV_BF16_B8      0x71000     ; 4 KiB (36 VGPRs, single-read W for B=8)
%define KSLOT_CONV4_SILU_B8     0x72000     ; 4 KiB (24 VGPRs, 8 checkpoints)
%define KSLOT_DELTA128_B8_FAST  0x73000     ; 8 KiB (256-WG b128 VOPD GDN, 8 checkpoints)
%define KSLOT_MOE_DEDUP_B8      0x75000     ; 4 KiB (16 VGPRs, 64 pairs -> u32 slots)
%define KSLOT_MOE_DN_Q5K_B8     0x76000     ; 4 KiB (48 VGPRs, zero-K-loop b128 B=8)
%define KSLOT_MOE_DN_Q6K_B8     0x77000     ; 4 KiB (40 VGPRs, zero-K-loop b128 B=8)
%define KSLOT_LMHEAD_B8_R128    0x78000     ; 8 KiB (40 VGPRs, 1940-WG R=128 B=8 + local argmax)
%define KSLOT_GEMV_Q4_0_B8_FAST 0x7A000     ; 4 KiB (48 VGPRs, 2-wave b128 B=8, K>=2048)
%define KSLOT_MOE_GU_Q4K_B8_SR  0x30000     ; 8 KiB (48 VGPRs, true single-read B=8 Q4_K GU)
%define KSLOT_MOE_GU_Q5K_B8_SR  0x32000     ; 8 KiB (48 VGPRs, true single-read B=8 Q5_K GU)
%define KSLOT_MOE_GU_IQ4XS_B8_SR 0x34000    ; 8 KiB (48 VGPRs, true single-read B=8 IQ4_XS GU)
%define KSLOT_GQA_GATE_FAST     0x36000     ; 4 KiB (36 VGPRs, 0 B LDS, VGPR-resident b128 GQA)
%define KSLOT_GEMV_Q8_B8_FAST   0x37000     ; 4 KiB (48 VGPRs, 2-wave b128 B=8 Q8_0, K>=2048)
%define KSLOT_GEMV_Q8_B8_K256   0x38000     ; 4 KiB (48 VGPRs, 4-row/wave b128 B=8 Q8_0, K=256)
%define KSLOT_GEMV_Q8_B8_K8192  0x39000     ; 4 KiB (48 VGPRs, 8-wave zero-K-loop b128 B=8 Q8_0, K=8192)
%define KSLOT_MOE_ROUTER_FAST   0x3A000     ; 4 KiB (24 VGPRs, 1-wave/tok zero-barrier MoE router)
%define KSLOT_SHEXP_GU_Q4_0_B8  0x3B000     ; 8 KiB (48 VGPRs, fused shexp gate+up+SwiGLU B=8)
%define KSLOT_PLE_CONV_ADD_B8   0x3D000     ; 4 KiB (32 VGPRs, batched 8-token PLE conv+add)
%define KSLOT_GEMV_BF16_B8_FAST 0x3E000     ; 4 KiB (40 VGPRs, 4-wave b128 B=8 BF16, K%1024==0)
%define KSLOT_GEMV_Q4_0_B8_K512 0x3F000     ; 4 KiB (48 VGPRs, 2-row/wave b128 B=8 Q4_0, K=512)
%define KSLOT_HC_UP_MIX_B8      0x40000     ; 8 KiB (48 VGPRs, fused scale_silu+HC up+pre_mix+Q8_1 B=8)
%define KSLOT_ROUTER_DEDUP_B8   0x42000     ; 4 KiB (24 VGPRs, fused 1-WG MoE router + 32-wide dedup B=8)
%define KSLOT_CODE_SIZE         0x80000     ; 512 KiB code arena
%define KSLOT_KERNARG           0x2F000
%define KSLOT_KERNARG_BASE      0x30000     ; 6656 * 128B = 832 KiB kernarg ring in g_arena!
%define KSLOT_KERNARG_STRIDE    128
%define KSLOT_ARENA_SIZE        0x100000    ; 1 MiB
