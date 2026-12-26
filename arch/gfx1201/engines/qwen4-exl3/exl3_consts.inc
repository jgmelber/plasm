; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/exl3_consts.inc - Qwen4-35B-A3B EXL3 Engine Constants & ABI
; ============================================================================

; --- Additional Linux x86-64 syscalls ---
%define SYS_fstat               5
%define SYS_clock_gettime       228
%define PROT_NONE               0
%define MAP_PRIVATE             0x02
%define MAP_ANONYMOUS           0x20
%define CLOCK_MONOTONIC         1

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

; --- EXL3 Flat Binary Header Offsets (16 KiB header at file offset 0) ---
%define EXL3_MAGIC              0x334C5845  ; "EXL3"
%define EXL3_LAYER_TABLE_OFF    0x0400

; --- Per-layer weight record (384 bytes = 0x180 per layer, matches pack_exl3.py!) ---
struc Exl3Layer
    ; Hyper-Connections (Q8_0 down/up + F32 norm)
    .hc_attn_norm:          resq 1      ; +0x000 (F32, 8192)
    .hc_attn_down_inject:   resq 1      ; +0x008 (Q8_0, 260 x 8192)
    .hc_attn_up:            resq 1      ; +0x010 (Q8_0, 8192 x 256)
    .hc_ffn_norm:           resq 1      ; +0x018 (F32, 8192)
    .hc_ffn_down_inject:    resq 1      ; +0x020 (Q8_0, 260 x 8192)
    .hc_ffn_up:             resq 1      ; +0x028 (Q8_0, 8192 x 256)

    ; Token mixer: GDN (is_full_attn==0) OR QSA (is_full_attn==1)
    .mix_q_trellis:         resq 1      ; +0x030 GDN: in_proj_qkv K=8 [2048->8192] | QSA: q_proj K=8 [2048->8192]
    .mix_q_suh:             resq 1      ; +0x038
    .mix_q_svh:             resq 1      ; +0x040
    .mix_k_trellis:         resq 1      ; +0x048 GDN: in_proj_z   K=8 [2048->4096] | QSA: k_proj K=8 [2048->512]
    .mix_k_suh:             resq 1      ; +0x050
    .mix_k_svh:             resq 1      ; +0x058
    .mix_v_trellis:         resq 1      ; +0x060 GDN: 0                            | QSA: v_proj K=8 [2048->512]
    .mix_v_suh:             resq 1      ; +0x068
    .mix_v_svh:             resq 1      ; +0x070
    .mix_o_trellis:         resq 1      ; +0x078 GDN: out_proj    K=8 [4096->2048] | QSA: o_proj K=8 [4096->2048]
    .mix_o_suh:             resq 1      ; +0x080
    .mix_o_svh:             resq 1      ; +0x088
    .mix_aux0:              resq 1      ; +0x090 GDN: ssm_beta_alpha Q8_0 [64,2048] | QSA: q_norm F32 [256]
    .mix_aux1:              resq 1      ; +0x098 GDN: ssm_conv1d F32 [8192,4]       | QSA: k_norm F32 [256]
    .mix_aux2:              resq 1      ; +0x0A0 GDN: ssm_dt_bias F32 [32]          | QSA: 0
    .mix_aux3:              resq 1      ; +0x0A8 GDN: ssm_a F32 [32]                | QSA: 0
    .mix_aux4:              resq 1      ; +0x0B0 GDN: ssm_norm F32 [128]            | QSA: 0

    ; MoE Router & Shared Expert (EXL3 K=8)
    .ffn_gate_inp:          resq 1      ; +0x0B8 (BF16, 256 x 2048)
    .ffn_gate_inp_shexp:    resq 1      ; +0x0C0 (F32, 2048)
    .shexp_g_trellis:       resq 1      ; +0x0C8 (EXL3 K=8, 2048->512)
    .shexp_g_suh:           resq 1      ; +0x0D0
    .shexp_g_svh:           resq 1      ; +0x0D8
    .shexp_u_trellis:       resq 1      ; +0x0E0 (EXL3 K=8, 2048->512)
    .shexp_u_suh:           resq 1      ; +0x0E8
    .shexp_u_svh:           resq 1      ; +0x0F0
    .shexp_d_trellis:       resq 1      ; +0x0F8 (EXL3 K=8, 512->2048)
    .shexp_d_suh:           resq 1      ; +0x100
    .shexp_d_svh:           resq 1      ; +0x108

    ; MoE Routed Experts (256 contiguous experts, EXL3 K=4 or K=5)
    .exp_g_trellis:         resq 1      ; +0x110
    .exp_g_suh:             resq 1      ; +0x118
    .exp_g_svh:             resq 1      ; +0x120
    .exp_u_trellis:         resq 1      ; +0x128
    .exp_u_suh:             resq 1      ; +0x130
    .exp_u_svh:             resq 1      ; +0x138
    .exp_d_trellis:         resq 1      ; +0x140
    .exp_d_suh:             resq 1      ; +0x148
    .exp_d_svh:             resq 1      ; +0x150

    ; Metadata scalars
    .is_full_attn:          resd 1      ; +0x158 (1 if il%4==3 else 0)
    .state_idx:             resd 1      ; +0x15C (0..29 GDN, 0..9 QSA)
    .moe_bits:              resd 1      ; +0x160 (4 or 5)
    .stride_trellis:        resd 1      ; +0x164 (524288 for K=4, 655360 for K=5)
    .pad:                   resb 24     ; +0x168..0x17F (total 384 bytes)
endstruc

%ifdef EXL3_INT8_B16
%define ST_N_SLOTS              17      ; 17-slot checkpoint ring (0ms rollback on k=0..15!)

; --- GPU Runtime State & Activation Buffer Offsets (inside 1280 MiB state BO) ---
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define ST_KV_K             0x44000000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB
%define ST_KV_V             0x46C00000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB

; Activation scratch buffers (sized for B=16 verify!)
%define ACT_RES_HC          0x4A000000  ; float[16 * 8192]   (512 KiB)
%define ACT_XN              0x4A080000  ; float[16 * 8192]   (512 KiB)
%define ACT_CUR             0x4A100000  ; float[16 * 2048]   (128 KiB)
%define ACT_HC_LO_INJ       0x4A120000  ; float[16 * 512]    (32 KiB, stride 2048B)
%define ACT_HC_GATE         0x4A140000  ; float[16 * 8192]   (512 KiB)
%define ACT_QKVZ            0x4A1C0000  ; float[16 * 12288]  (768 KiB: [qkv 8192, z 4096])
%define ACT_QKV_CONV        0x4A280000  ; float[16 * 8192]   (512 KiB)
%define ACT_BA              0x4A300000  ; float[16 * 64]     (4 KiB)
%define ACT_GDN_OUT         0x4A310000  ; float[16 * 4096]   (256 KiB)
%define ACT_ATTN_QFULL      0x4A350000  ; float[16 * 8192]   (512 KiB)
%define ACT_ATTN_Q          0x4A3D0000  ; float[16 * 4096]   (256 KiB)
%define ACT_ATTN_GATE       0x4A410000  ; float[16 * 4096]   (256 KiB)
%define ACT_ATTN_K          0x4A450000  ; float[16 * 512]    (32 KiB)
%define ACT_ATTN_V          0x4A458000  ; float[16 * 512]    (32 KiB)
%define ACT_ATTN_OUT        0x4A460000  ; float[16 * 4096]   (256 KiB)
%define ACT_BLOCK_OUT       0x4A4A0000  ; float[16 * 2048]   (128 KiB)
%define ACT_PLE_EMB         0x4A4C0000  ; float[16 * 2048]   (128 KiB)
%define ACT_PLE_KEY         0x4A4E0000  ; float[16 * 8192]   (512 KiB)
%define ACT_PLE_VAL         0x4A560000  ; float[16 * 2048]   (128 KiB)
%define ACT_PLE_GATED       0x4A580000  ; float[16 * 8192]   (512 KiB)
%define ACT_PLE_NORMED      0x4A600000  ; float[16 * 8192]   (512 KiB)
%define ACT_ROUTER_LOGITS   0x4A680000  ; float[16 * 256]    (16 KiB)
%define ACT_TOPK_IDS        0x4A684000  ; u32[16 * 8]
%define ACT_TOPK_W          0x4A688000  ; float[16 * 8]
%define ACT_UNIQ_IDS        0x4A68C000  ; u32[128] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       0x4A68C200  ; u32[128] (16-bit token mask)
%define ACT_UNIQ_SLOTS      0x4A68C400  ; u32[128] slots_lo + u32[128] slots_hi (+512)
%define ACT_EXP_GATE        0x4A690000  ; float[16 * 8 * 512] (256 KiB)
%define ACT_MOE_OUT         0x4A6D0000  ; float[16 * 2048]    (128 KiB)
%define ACT_SHEXP_OUT       0x4A6F0000  ; float[16 * 2048]    (128 KiB)
%define ACT_SHEXP_GATE      0x4A710000  ; float[16 * 4]
%define ACT_SHEXP_G         0x4A714000  ; float[16 * 512]     (32 KiB)
%define ACT_SHEXP_U         0x4A71C000  ; float[16 * 512]     (32 KiB)
%define ACT_XN_Q8           0x4A724000  ; Q8_1[16 * 8192]     (160 KiB)
%define ACT_LO_Q8           0x4A750000  ; Q8_1[16 * 256]      (5.12 KiB)
%define ACT_CUR_Q8          0x4A754000  ; Q8_1[16 * 2048]     (40 KiB)
%define ACT_MIX_Q8          0x4A760000  ; Q8_1[16 * 4096]     (80 KiB)
%define ACT_MOE_PARTIALS    0x4A800000  ; 4 MiB (Split-U S=16 B=16 = 2 MiB; overlapped qkv+z = 2 MiB)
%define ACT_ARGMAX_VAL      0x4AC00000  ; float[16 * 2048]    (128 KiB)
%define ACT_ARGMAX_IDX      0x4AC20000  ; u32[16 * 2048]      (128 KiB)
%define ACT_HEAD_CANDS      0x4AC40000  ; u32[16 * 256]       (16 KiB)
%define ACT_HEAD_CAND_ROWS  0x4AC44000  ; u32[16 * 256]       (16 KiB)
%define ACT_EXL3_XH         0x4AE00000  ; fp16[16 * 4096]     (128 KiB)
%define ACT_EXL3_XH2        0x4AE20000  ; fp16[16 * 2048]     (64 KiB)
%define ST_TOTAL_SIZE       0x50000000  ; 1280 MiB
%else
%define ST_N_SLOTS              9       ; 9-slot checkpoint ring (0ms rollback on k=0..7!)

; --- GPU Runtime State & Activation Buffer Offsets (inside 768 MiB state BO) ---
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define ST_KV_K             0x24000000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB
%define ST_KV_V             0x26C00000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB

; Activation scratch buffers (sized for B=8 verify!)
%define ACT_RES_HC          0x2A000000  ; float[8 * 8192]   (256 KiB)
%define ACT_XN              0x2A040000  ; float[8 * 8192]   (256 KiB)
%define ACT_CUR             0x2A080000  ; float[8 * 2048]   (64 KiB)
%define ACT_HC_LO_INJ       0x2A090000  ; float[8 * 512]    (16 KiB, stride 2048B)
%define ACT_HC_GATE         0x2A0A0000  ; float[8 * 8192]   (256 KiB)
%define ACT_QKVZ            0x2A0E0000  ; float[8 * 12288]  (384 KiB: [qkv 8192, z 4096])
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
%define ACT_UNIQ_SLOTS      0x2A35C200  ; u32[64] (8 packed 4-bit slot nibbles)
%define ACT_EXP_GATE        0x2A360000  ; float[8 * 8 * 512] (128 KiB)
%define ACT_MOE_OUT         0x2A3A0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_OUT       0x2A3B0000  ; float[8 * 2048]    (64 KiB)
%define ACT_SHEXP_GATE      0x2A3C0000  ; float[8 * 4]
%define ACT_SHEXP_G         0x2A3C4000  ; float[8 * 512]     (16 KiB)
%define ACT_SHEXP_U         0x2A3C8000  ; float[8 * 512]     (16 KiB)
; Q8_1 quantized activation scratch buffers (for HC Q8_0, ssm_beta_alpha Q8_0, head_screen!)
%define ACT_XN_Q8           0x2A3D0000  ; Q8_1[8 * 8192]     (80 KiB)
%define ACT_LO_Q8           0x2A3E8000  ; Q8_1[8 * 256]      (2.56 KiB)
%define ACT_CUR_Q8          0x2A3EC000  ; Q8_1[8 * 2048]     (20 KiB)
%define ACT_MIX_Q8          0x2A3F4000  ; Q8_1[8 * 4096]     (40 KiB)
%define ACT_MOE_PARTIALS    0x2A400000  ; float[16 * 8 * 2048] (1 MiB for Split-U up to S=16)
; Head screen partials & candidate rows
%define ACT_ARGMAX_VAL      0x2AD00000  ; float[8 * 2048]    (64 KiB: 8 x 1940 partials)
%define ACT_ARGMAX_IDX      0x2AD10000  ; u32[8 * 2048]      (64 KiB: 8 x 1940 partial row IDs)
%define ACT_HEAD_CANDS      0x2AD20000  ; u32[8 * 256]       (8 KiB: top-H candidate chunks/tok)
%define ACT_HEAD_CAND_ROWS  0x2AD22000  ; u32[8 * 256]       (8 KiB: top-H candidate rows/tok)
; EXL3 pre-rotated FP16 activation buffers (H_128(x * suh))
%define ACT_EXL3_XH         0x2AE00000  ; fp16[8 * 4096]     (64 KiB)
%define ACT_EXL3_XH2        0x2AE10000  ; fp16[8 * 2048]     (32 KiB)
%define ST_TOTAL_SIZE       0x30000000  ; 768 MiB
%endif

; --- Executable Kernel Slots inside g_code_vram (512 KiB = 0x80000) ---
; Non-EXL3 trunk kernels (reused from qwen4-dflash2/q4_kernels/)
%define KSLOT_GEMV_Q8           0x00000
%define KSLOT_GEMV_F32          0x01000
%define KSLOT_GEMV_BF16         0x02000
%define KSLOT_HC_NORM           0x03000
%define KSLOT_HC_PRE_MIX        0x04000
%define KSLOT_HC_COMBINE        0x05000
%define KSLOT_PLE_GATE          0x06000
%define KSLOT_PLE_CONV_ADD      0x07000
%define KSLOT_CONV4_SILU        0x08000
%define KSLOT_DELTA128          0x09000
%define KSLOT_QK_NORM_ROPE      0x0A000
%define KSLOT_GQA_GATE          0x0B000
%define KSLOT_MOE_ROUTER        0x0C000
%define KSLOT_SWIGLU            0x0D000
%define KSLOT_SCALE_SILU        0x0E000
%define KSLOT_INIT_HC           0x0F000
%define KSLOT_QUANT_Q8_1        0x10000
%define KSLOT_COPY_F32          0x11000
%define KSLOT_HC_COMB_NORM      0x12000     ; 8 KiB slot
%define KSLOT_GEMV_Q8_B8        0x14000
%define KSLOT_GEMV_F32_B8       0x15000
%define KSLOT_GEMV_BF16_B8      0x16000
%define KSLOT_CONV4_SILU_B8     0x17000
%define KSLOT_DELTA128_B8_FAST  0x18000     ; 8 KiB slot
%define KSLOT_GDN_NORM_GATE_Q8  0x1A000
%define KSLOT_GQA_GATE_FAST     0x1B000
%define KSLOT_GEMV_Q8_B8_FAST   0x1C000
%define KSLOT_GEMV_Q8_B8_K256   0x1D000
%define KSLOT_GEMV_Q8_B8_K8192  0x1E000
%define KSLOT_PLE_CONV_ADD_B8   0x1F000
%define KSLOT_GEMV_BF16_B8_FAST 0x20000
%define KSLOT_HC_UP_MIX_B8      0x22000     ; 8 KiB slot
%define KSLOT_ROUTER_DEDUP_B8   0x24000
%define KSLOT_MOE_DEDUP_B8      0x25000

; EXL3 kernels (from qwen4-exl3/kernels/)
%define KSLOT_EXL3_HAD128_SUH   0x30000     ; 4 KiB
%define KSLOT_EXL3_K8_B8        0x32000     ; 8 KiB
%define KSLOT_EXL3_K4_B8        0x34000     ; 8 KiB
%define KSLOT_EXL3_MOE_GU_K4_B8 0x36000     ; 8 KiB
%define KSLOT_EXL3_MOE_GU_K5_B8 0x38000     ; 8 KiB
%define KSLOT_EXL3_MOE_DN_K4_B8 0x3A000     ; 8 KiB
%define KSLOT_EXL3_MOE_DN_K5_B8 0x3C000     ; 8 KiB
%define KSLOT_HEAD_SCREEN_2BIT  0x3E000     ; 8 KiB
%define KSLOT_HEAD_PICK_TOPH    0x40000     ; 4 KiB
%define KSLOT_HEAD_VERIFY_EXL3  0x42000     ; 8 KiB
%define KSLOT_HEAD_ARGMAX_RED   0x44000     ; 4 KiB
%define KSLOT_REDUCE_SPLIT_U    0x45000     ; 4 KiB
%define KSLOT_REDUCE_SPLIT_K    0x46000     ; 4 KiB
%define KSLOT_ROUTER_DEDUP_B16  0x48000     ; 8 KiB (k_router_dedup_b16.bin = 6480B)

; DFlash2 kernels (same slots as qwen4-dflash2)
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
%define DF_CODE_VRAM_SIZE       0x80000     ; 512 KiB

; --- Host Exchange & Kernarg Ring inside g_arena (GTT_COHERENT) ---
%ifdef EXL3_INT8_B16
%define KSLOT_HOST_EMB          0x00000     ; float[16 * 2048] (128 KiB)
%define KSLOT_HOST_PLE          0x20000     ; float[16 * 2048] (128 KiB)
%define KSLOT_HOST_ARGMAX       0x40000     ; u32[16]
%define HOST_DF_TOPK_VAL        0x40400     ; float[7 * 16]
%define HOST_DF_TOPK_IDX        0x40800     ; u32[7 * 16]
%define KSLOT_KERNARG_BASE      0x50000     ; 13824 * 128B = 1.68 MiB kernarg ring!
%define KSLOT_KERNARG_STRIDE    128
%define KSLOT_ARENA_SIZE        0x200000    ; 2 MiB
%else
%define KSLOT_HOST_EMB          0x00000     ; float[8 * 2048] (64 KiB)
%define KSLOT_HOST_PLE          0x10000     ; float[8 * 2048] (64 KiB)
%define KSLOT_HOST_ARGMAX       0x20000     ; u32[8]
%define HOST_DF_TOPK_VAL        0x20400     ; float[7 * 16]
%define HOST_DF_TOPK_IDX        0x20800     ; u32[7 * 16]
%define KSLOT_KERNARG_BASE      0x30000     ; 6656 * 128B = 832 KiB kernarg ring!
%define KSLOT_KERNARG_STRIDE    128
%define KSLOT_ARENA_SIZE        0x100000    ; 1 MiB
%endif
