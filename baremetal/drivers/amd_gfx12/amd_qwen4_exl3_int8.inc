; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; drivers/amd_gfx12/amd_qwen4_exl3_int8.inc - Zero-Linux Bare-Metal
; Qwen4-35B-A3B-EXL3-INT8-4bpw (16.65 GiB VRAM) + DFlash2 (B=8) Engine
; on AMD RDNA4 (gfx1201)
;
; Pure x86-64 NASM (100% RIP-relative PIC) + 55 Hand-Assembled RDNA4 Wave32
; Kernels + 64-Core Zen 5 L3 AVX-512 VNNI CPU Drafter + Async Sparse GDN
; Replay + Pre-Baked 9-Slot Verify B=8 Indirect Buffers.
; Zero Linux, zero amdgpu.ko, zero ROCm, zero libc.
; ============================================================================

; --- Qwen4-35B-A3B EXL3-INT8 + DFlash2 Fixed Architecture Dimensions ---
%define Q4_N_LAYER              40
%define Q4_N_EMBD               2048
%define Q4_HC_MULT              4
%define Q4_HC_DIM               8192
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
%define Q4_SSM_CONV_DIM         8192
%define Q4_SSM_VAL_DIM          4096
%define Q4_N_EXPERT             256
%define Q4_N_EXPERT_USED        8
%define Q4_N_FF_EXP             512
%define Q4_N_FF_SHEXP           512
%define Q4_PLE_EOS_ID           248044
%define Q4_EOS_ID               248046
%define Q4_RMS_EPS_F32          0x358637BD  ; 1e-6f
%define Q4_ROPE_LOG2_THETA      0x41BA0727  ; log2(10000000.0) = 23.2534967f
%define Q4_ATTN_SCALE_F32       0x3D800000  ; 1/sqrt(256) = 0.0625f
%define Q4_ST_N_SLOTS           9           ; 9-slot checkpoint ring (0ms rollback k=0..7)

%define EXL3_MAGIC              0x334C5845  ; "EXL3"
%define EXL3_LAYER_TABLE_OFF    0x0400

%define DF_MASK_TOK_ID          248077
%define DF_CB_STRIDE_BYTES      127139840   ; 248320 * 256 * 2 (BF16)
%define DF_CB_TOTAL_BYTES       254279680   ; 2 * DF_CB_STRIDE_BYTES

%define Q4_READ_CHUNK           (16 * 1024 * 1024)
%define Q4_MAX_META             128
%define Q4_HT_SIZE              524288
%define Q4_HT_MASK              524287
%define Q4_FIB_MULT_64          0x9E3779B97F4A7C15
%define Q4_MAX_BATCH_DISPS      2048        ; full EXL3 B=8 verify (~1220 disps) fits in 1 kick!
%define Q4_USE_PREBAKED_IB      1           ; 1 = Pre-baked PACKET3_INDIRECT_BUFFER replay

; --- VRAM Layout inside 26 GiB Flat Huge-Page Window (VA = M2_VA_BASE + off) ---
%define Q4_VRAM_ARENA_OFF       0x02000000  ; 4 MiB: 55 kernels + host exchange + 2 MiB kernarg ring
%define Q4_VRAM_IB_OFF          0x02400000  ; 4.5 MiB: 9x pre-baked Verify B=8 IBs (256K PM4 + 256K KA / slot)
%define Q4_IB_SLOT_STRIDE       0x00080000  ; 512 KiB per slot (9 slots = 4.5 MiB -> 0x02880000)
%define Q4_IB_KA_OFFSET         0x00040000  ; 256 KiB PM4 IB followed by 256 KiB static kernarg table
%define DF_VRAM_IB_OFF          0x02880000  ; 384 KiB: 5x DFlash2 Draft IBs + 1x LM Head IB (slot 5)
%define DF_IB_SLOT_STRIDE       0x00010000  ; 64 KiB per mode (modes 0..4 + slot 5 = LM Head IB)
%define DF_IB_KA_OFFSET         0x00008000  ; 32 KiB PM4 IB followed by 32 KiB static kernarg table
%define DF_LMHEAD_H             4           ; Top-H chunks for draft LM head (4*128 = 512 exact rows/tok)
%define DF_LMHEAD_H_LOG2        2           ; log2(DF_LMHEAD_H)
%define Q4_VRAM_STATE_OFF       0x04000000  ; 768 MiB: 9x 64 MiB checkpoint slots + 88 MiB KV + B=8 acts
%define DF_VRAM_STATE_OFF       0x34000000  ; 32 MiB: 20 MiB DFlash2 KV ring + taps + scratch + topk partials
%define DF_VRAM_WEIGHTS_OFF     0x36000000  ; 288 MiB: dflash2_q8_0.bin (272 MiB)
%define Q4_VRAM_WEIGHTS_OFF     0x48000000  ; 16.65 GiB qwen4_exl3_int8.bin VRAM payload (ends ~17.77 GiB < 26 GiB!)

; --- Offsets inside Q4_VRAM_ARENA_OFF (4 MiB) ---
; 55 kernels x 8 KiB = 440 KiB (0x00000..0x6E000 < 768 KiB)
%define Q4_SLOT_HOST_EMB        0x0C0000    ; float[8 * 2048] (64 KiB)
%define Q4_SLOT_HOST_PLE        0x0D0000    ; float[8 * 2048] (64 KiB)
%define Q4_SLOT_HOST_ARGMAX     0x0E0000    ; u32[8]
%define DF_SLOT_HOST_TOPK_VAL   0x0E1000    ; float[7 * 16] (448 B)
%define DF_SLOT_HOST_TOPK_IDX   0x0E2000    ; u32[7 * 16]   (448 B)
%define Q4_SLOT_PROF_TS         0x0E4000    ; u64[512] (4 KiB, PROFILE_VERIFY only)
%define Q4_SLOT_KERNARG         0x100000    ; 2 MiB (16384 x 128B kernarg ring)

; --- Kernel Table Indices (0..54) ---
%define Q4_KID_GEMV_Q8              0
%define Q4_KID_GEMV_F32             1
%define Q4_KID_GEMV_BF16            2
%define Q4_KID_HC_NORM              3
%define Q4_KID_HC_PRE_MIX           4
%define Q4_KID_HC_COMBINE           5
%define Q4_KID_HC_COMB_NORM         6
%define Q4_KID_PLE_GATE             7
%define Q4_KID_PLE_CONV_ADD         8
%define Q4_KID_CONV4_SILU           9
%define Q4_KID_QK_NORM_ROPE         10
%define Q4_KID_GQA_GATE             11
%define Q4_KID_MOE_ROUTER           12
%define Q4_KID_SWIGLU               13
%define Q4_KID_SCALE_SILU           14
%define Q4_KID_INIT_HC              15
%define Q4_KID_QUANT_Q8_1           16
%define Q4_KID_COPY_F32             17
%define Q4_KID_GEMV_Q8_B8           18
%define Q4_KID_GEMV_Q8_B8_FAST      19
%define Q4_KID_GEMV_Q8_B8_K256      20
%define Q4_KID_GEMV_Q8_B8_K8192     21
%define Q4_KID_GEMV_F32_B8          22
%define Q4_KID_GEMV_BF16_B8         23
%define Q4_KID_GEMV_BF16_B8_FAST    24
%define Q4_KID_CONV4_SILU_B8        25
%define Q4_KID_DELTA128_B8_SPARSE   26
%define Q4_KID_GQA_GATE_FAST        27
%define Q4_KID_HC_UP_MIX_B8         28
%define Q4_KID_PLE_CONV_ADD_B8      29
%define Q4_KID_ROUTER_DEDUP_B8      30
%define Q4_KID_DELTA128_F32         31
%define Q4_KID_GDN_NORM_GATE_F32    32
%define Q4_KID_MOE_DEDUP_B1         33
%define Q4_KID_EXL3_I8_K4_B8        34
%define Q4_KID_EXL3_I8_K6_B8        35
%define Q4_KID_EXL3_I8_MOE_GU_K4_B8 36
%define Q4_KID_EXL3_I8_MOE_DN_K4_B8 37
%define Q4_KID_REDUCE_SPLIT_U       38
%define Q4_KID_REDUCE_SPLIT_K       39
%define Q4_KID_HEAD_SCREEN_2BIT     40
%define Q4_KID_HEAD_PICK_TOPH       41
%define Q4_KID_HEAD_VERIFY_Q4_0_B8  42
%define DF_KID_QUANT_Q8             43
%define DF_KID_SWIGLU               44
%define DF_KID_RMSNORM              45
%define DF_KID_DYN_CONV             46
%define DF_KID_QK_ROPE              47
%define DF_KID_CAUSAL_GQA           48
%define DF_KID_GEMV_Q8_B8           49
%define DF_KID_TOPK16_S2_R128       50
%define DF_KID_WMMA_FP4_B8          51
%define DF_KID_GQA_SPLITKV          52
%define DF_KID_GQA_REDUCE           53
%define DF_KID_HEAD_VERIFY_CHUNK    54
%define Q4_KID_HC_COMB_NORM_RED16   55
%define Q4_KID_EXL3_FWHT_Q8_B8      56
%define Q4_KID_EXL3_I8_K4_B8_PREQ   57
%define Q4_KID_EXL3_I8_K6_B8_PREQ   58
%define Q4_KID_EXL3_MOE_FWHT_Q8_B8  59
%define Q4_KID_EXL3_I8_MOE_GU_PREQ  60

; --- Offsets inside Q4_VRAM_STATE_OFF (768 MiB) ---
%define Q4_ST_SLOT_STRIDE       0x04000000  ; 64 MiB per checkpoint slot (9 slots: 0..8)
%define Q4_ST_GDN_STATE         0x00000000  ; 60 MiB
%define Q4_ST_GDN_CONV          0x03C00000  ; 2.88 MiB
%define Q4_ST_PLE_CONV          0x03F00000  ; 288 KiB
%define Q4_ST_KV_K              0x24000000  ; 11 * 4 MiB = 44 MiB
%define Q4_ST_KV_V              0x26C00000  ; 11 * 4 MiB = 44 MiB

%define Q4_ACT_RES_HC           0x2A000000  ; float[8 * 8192]
%define Q4_ACT_XN               0x2A040000  ; float[8 * 8192]
%define Q4_ACT_CUR              0x2A080000  ; float[8 * 2048]
%define Q4_ACT_HC_LO_INJ        0x2A090000  ; float[8 * 512]
%define Q4_ACT_HC_GATE          0x2A0A0000  ; float[8 * 8192]
%define Q4_ACT_QKVZ             0x2A0E0000  ; float[8 * 12288]
%define Q4_ACT_QKV_CONV         0x2A140000  ; float[8 * 8192]
%define Q4_ACT_BA               0x2A180000  ; float[8 * 64]
%define Q4_ACT_GDN_OUT          0x2A184000  ; float[8 * 4096]
%define Q4_ACT_ATTN_QFULL       0x2A1B0000  ; float[8 * 8192]
%define Q4_ACT_ATTN_Q           0x2A1F0000  ; float[8 * 4096]
%define Q4_ACT_ATTN_GATE        0x2A210000  ; float[8 * 4096]
%define Q4_ACT_ATTN_K           0x2A230000  ; float[8 * 512]
%define Q4_ACT_ATTN_V           0x2A234000  ; float[8 * 512]
%define Q4_ACT_ATTN_OUT         0x2A240000  ; float[8 * 4096]
%define Q4_ACT_BLOCK_OUT        0x2A260000  ; float[8 * 2048]
%define Q4_ACT_PLE_EMB          0x2A270000  ; float[8 * 2048]
%define Q4_ACT_PLE_KEY          0x2A280000  ; float[8 * 8192]
%define Q4_ACT_PLE_VAL          0x2A2C0000  ; float[8 * 2048]
%define Q4_ACT_PLE_GATED        0x2A2D0000  ; float[8 * 8192]
%define Q4_ACT_PLE_NORMED       0x2A310000  ; float[8 * 8192]
%define Q4_ACT_ROUTER_LOGITS    0x2A350000  ; float[8 * 256]
%define Q4_ACT_TOPK_IDS         0x2A354000  ; u32[8 * 8]
%define Q4_ACT_TOPK_W           0x2A358000  ; float[8 * 8]
%define Q4_ACT_UNIQ_IDS         0x2A35C000  ; u32[64]
%define Q4_ACT_UNIQ_MASK        0x2A35C100  ; u32[64]
%define Q4_ACT_UNIQ_SLOTS       0x2A35C200  ; u32[64]
%define Q4_ACT_EXP_GATE         0x2A360000  ; float[8 * 8 * 512]
%define Q4_ACT_MOE_OUT          0x2A3A0000  ; float[8 * 2048]
%define Q4_ACT_SHEXP_OUT        0x2A3B0000  ; float[8 * 2048]
%define Q4_ACT_SHEXP_GATE       0x2A3C0000  ; float[8 * 4]
%define Q4_ACT_SHEXP_G          0x2A3C4000  ; float[8 * 512]
%define Q4_ACT_SHEXP_U          0x2A3C8000  ; float[8 * 512]
%define Q4_ACT_XN_Q8            0x2A3D0000  ; Q8_1[8 * 8192]
%define Q4_ACT_LO_Q8            0x2A3E8000  ; Q8_1[8 * 256]
%define Q4_ACT_CUR_Q8           0x2A3EC000  ; Q8_1[8 * 2048]
%define Q4_ACT_MIX_Q8           0x2A3F4000  ; Q8_1[8 * 4096]
%define Q4_ACT_MOE_PARTIALS     0x2A400000  ; float[16 * 8 * 2048] (2 MiB for EXL3 Split-K / Split-U)
%define Q4_ACT_EXL3_PREQ        0x2A600000  ; 128 KiB x_q8 + 64 KiB x_amax at +0x20000 (Dense EXL3 pre-FWHT)
%define Q4_ACT_MOE_PREQ         0x2A700000  ; 2 MiB x_q8 + 64 KiB x_amax at +0x200000 (MoE GU pre-FWHT)
%define Q4_ACT_ARGMAX_VAL       0x2AD00000  ; float[8 * 2048]
%define Q4_ACT_ARGMAX_IDX       0x2AD10000  ; u32[8 * 2048]
%define Q4_ACT_HEAD_CANDS       0x2AD20000  ; u32[8 * 256] (8 KiB)
%define Q4_ACT_HOT_ROWS         0x2AD20000  ; alias used by DFlash2 H=16 top-chunks
%define Q4_ACT_HEAD_CAND_ROWS   0x2AD22000  ; u32[8 * 256] (8 KiB)
%define Q4_ACT_GDN_QKV_SAVE     0x2B000000  ; 30 * 256 KiB = 7.5 MiB (per-layer saved qkv_conv for sparse replay)
%define Q4_ACT_GDN_BA_SAVE      0x2B800000  ; 30 * 2 KiB = 60 KiB (per-layer saved ba for sparse replay)

; --- Offsets inside DF_VRAM_STATE_OFF (32 MiB) ---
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
%define DF_ST_TOPK_PVAL         0x1640000   ; 7 * 1940 * 16 * 4 = 849 KiB
%define DF_ST_TOPK_PIDX         0x1740000   ; 7 * 1940 * 16 * 4 = 849 KiB
%define DF_ST_XIN_F32           0x1840000   ; 64 KiB
%define DF_ST_ATT_F32           0x1850000   ; 64 KiB
%define DF_ST_MLP_F32           0x1860000   ; 192 KiB
%define DF_ST_GQA_PACC          0x1900000   ; 2 MiB
%define DF_ST_GQA_PML           0x1B00000   ; 64 KiB

; --- Per-layer EXL3 weight record (384 bytes = 0x180, matches pack_exl3_int8.py!) ---
struc Exl3Layer
    .hc_attn_norm:          resq 1      ; +0x000 (F32, 8192)
    .hc_attn_down_inject:   resq 1      ; +0x008 (Q8_0, 260 x 8192)
    .hc_attn_up:            resq 1      ; +0x010 (Q8_0, 8192 x 256)
    .hc_ffn_norm:           resq 1      ; +0x018 (F32, 8192)
    .hc_ffn_down_inject:    resq 1      ; +0x020 (Q8_0, 260 x 8192)
    .hc_ffn_up:             resq 1      ; +0x028 (Q8_0, 8192 x 256)

    .mix_q_trellis:         resq 1      ; +0x030 GDN: in_proj_qkv K=4 | QSA: q_proj K=4
    .mix_q_suh:             resq 1      ; +0x038
    .mix_q_svh:             resq 1      ; +0x040
    .mix_k_trellis:         resq 1      ; +0x048 GDN: in_proj_z K=4   | QSA: k_proj K=6
    .mix_k_suh:             resq 1      ; +0x050
    .mix_k_svh:             resq 1      ; +0x058
    .mix_v_trellis:         resq 1      ; +0x060 GDN: 0               | QSA: v_proj K=6
    .mix_v_suh:             resq 1      ; +0x068
    .mix_v_svh:             resq 1      ; +0x070
    .mix_o_trellis:         resq 1      ; +0x078 GDN: out_proj K=4    | QSA: o_proj K=6
    .mix_o_suh:             resq 1      ; +0x080
    .mix_o_svh:             resq 1      ; +0x088
    .mix_aux0:              resq 1      ; +0x090 GDN: ssm_beta_alpha Q8_0 | QSA: q_norm F32
    .mix_aux1:              resq 1      ; +0x098 GDN: ssm_conv1d F32      | QSA: k_norm F32
    .mix_aux2:              resq 1      ; +0x0A0 GDN: ssm_dt_bias F32     | QSA: 0
    .mix_aux3:              resq 1      ; +0x0A8 GDN: ssm_a F32           | QSA: 0
    .mix_aux4:              resq 1      ; +0x0B0 GDN: ssm_norm F32        | QSA: 0

    .ffn_gate_inp:          resq 1      ; +0x0B8 (BF16, 256 x 2048)
    .ffn_gate_inp_shexp:    resq 1      ; +0x0C0 (F32, 2048)
    .shexp_g_trellis:       resq 1      ; +0x0C8 (EXL3-INT8 K=4, 2048->512)
    .shexp_g_suh:           resq 1      ; +0x0D0
    .shexp_g_svh:           resq 1      ; +0x0D8
    .shexp_u_trellis:       resq 1      ; +0x0E0 (EXL3-INT8 K=4, 2048->512)
    .shexp_u_suh:           resq 1      ; +0x0E8
    .shexp_u_svh:           resq 1      ; +0x0F0
    .shexp_d_trellis:       resq 1      ; +0x0F8 (EXL3-INT8 K=4, 512->2048)
    .shexp_d_suh:           resq 1      ; +0x100
    .shexp_d_svh:           resq 1      ; +0x108

    .exp_g_trellis:         resq 1      ; +0x110 (256 contiguous experts, EXL3-INT8 K=4)
    .exp_g_suh:             resq 1      ; +0x118
    .exp_g_svh:             resq 1      ; +0x120
    .exp_u_trellis:         resq 1      ; +0x128
    .exp_u_suh:             resq 1      ; +0x130
    .exp_u_svh:             resq 1      ; +0x138
    .exp_d_trellis:         resq 1      ; +0x140
    .exp_d_suh:             resq 1      ; +0x148
    .exp_d_svh:             resq 1      ; +0x150

    .is_full_attn:          resd 1      ; +0x158 (1 if il%4==3 else 0)
    .state_idx:             resd 1      ; +0x15C (0..29 GDN, 0..9 QSA)
    .moe_bits:              resd 1      ; +0x160 (4)
    .stride_trellis:        resd 1      ; +0x164 (524288 for K=4)
    .pad:                   resb 24     ; +0x168..0x17F (total 384 bytes)
endstruc

; ============================================================================
; Console helpers: q4_print_dec(rax = u64) & q4_print_fixed2(rax = val * 100)
; ============================================================================
q4_print_dec:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov rcx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    test rax,rax
    jnz .lp
    mov rdi,rbx
    call puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

q4_print_fixed2:
    push rdx
    push rcx
    xor edx,edx
    mov rcx,100
    div rcx
    push rdx
    call q4_print_dec
    mov al,'.'
    call emit
    pop rax
    cmp rax,10
    jae .no0
    push rax
    mov al,'0'
    call emit
    pop rax
.no0:
    call q4_print_dec
    pop rcx
    pop rdx
    ret

q4_fatal:
    push rdi
    say k_q4_fatal
    pop rax
    call hex
    call nl
    jmp halt

; ============================================================================
; 1. Pre-ExitBootServices Loader: ::/TOK.BIN (ESP) + 4-Drive UEFI BlockIO
;    Identifies & streams:
;      - ::/TOK.BIN on ESP (10.44 MiB Shard 1 GGUF v3 metadata header)
;      - Drive 1: qwen4_exl3_int8.bin (17.60 GiB, magic 'EXL3' v1)
;      - Drive 2: Shard 2 Engram GGUF (11.5 GiB, 'GGUF' v3)
;      - Drive 3: DFlash2 Q8_0 weights (272 MiB, 'DFLASH2\0')
;      - Drive 4: DFlash2 BF16 codebooks (243 MiB, exact 254,279,680 B)
;      - Plus 384 MiB df_cpu_arena_pa for 64-core Zen 5 CPU Drafter!
; ============================================================================
q4_load_tok_esp:
    push rbx
    push r12
    push r14
    push r15

    mov qword [q4_tok_pa],0
    mov qword [q4_tok_size],0

    ; Open ::/TOK.BIN on boot volume
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_q4_tok_utf16]
    mov ecx,1                       ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]                 ; Open
    call efi_call
    test rax,rax
    js .not_found

    ; Query file size via GetInfo
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]                ; GetInfo
    call efi_call
    test rax,rax
    js .close_fail

    mov r14,[file_info+8]           ; FileSize
    cmp r14,4096
    jb .close_fail
    mov [q4_tok_size],r14

    say k_q4_load_tok
    mov rax,r14
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    call nl

    ; Allocate UEFI loader data pages
    mov rdx,r14
    add rdx,4095
    shr rdx,12
    xor edi,edi                     ; AllocateAnyPages
    mov esi,2                       ; EfiLoaderData
    lea rcx,[q4_tok_pa]
    boot_call 40                    ; AllocatePages
    test rax,rax
    js .close_fail

    ; Read file in <= 1 MiB chunks
    mov r15,[q4_tok_pa]
    lea r12,[r15+r14]
.rd_lp:
    mov rcx,r12
    sub rcx,r15
    jz .rd_done
    mov eax,1048576
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]                ; Read
    call efi_call
    test rax,rax
    js .close_fail
    mov rax,[io_len]
    test rax,rax
    jz .close_fail
    add r15,rax
    jmp .rd_lp

.rd_done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]                ; Close
    call efi_call
    jmp .ret

.close_fail:
    mov rdi,[file_handle]
    mov rax,[rdi+16]                ; Close
    call efi_call
    mov qword [q4_tok_pa],0
    mov qword [q4_tok_size],0
.not_found:
.ret:
    pop r15
    pop r14
    pop r12
    pop rbx
    ret

amd_qwen4_load_shards_uefi:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [q4_exl3_pa],0
    mov qword [q4_exl3_size],0
    mov qword [q4_s2_pa],0
    mov qword [q4_s2_size],0
    mov qword [df_w_pa],0
    mov qword [df_w_size],0
    mov qword [df_cb_pa],0
    mov qword [df_cb_size],0

    ; Load ::/TOK.BIN (10.44 MiB Shard 1 GGUF metadata for tokenizer + PLE hash params)
    call q4_load_tok_esp

    mov edi,2                       ; ByProtocol
    lea rsi,[block_io_guid]
    xor edx,edx
    lea rcx,[q4_bio_cnt]
    lea r8,[q4_bio_handles]
    boot_call 312                   ; LocateHandleBuffer
    test rax,rax
    js .done

    xor ebx,ebx
.bio_lp:
    cmp rbx,[q4_bio_cnt]
    jae .scan_done

    mov rax,[q4_bio_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[block_io_guid]
    lea rdx,[protocol]
    boot_call 152                   ; HandleProtocol
    test rax,rax
    js .bio_next

    mov r12,[protocol]
    mov r13,[r12+8]                 ; Media
    cmp byte [r13+5],0              ; MediaPresent
    je .bio_next
    cmp byte [r13+6],0              ; LogicalPartition
    jne .bio_next
    mov eax,[r13+12]                ; BlockSize
    test eax,eax
    jz .bio_next
    cmp eax,4096
    ja .bio_next
    mov r14d,eax

    mov rax,[r13+24]                ; LastBlock
    inc rax
    mul r14
    test rdx,rdx
    jnz .bio_next
    mov r15,rax                     ; total drive bytes
    cmp r15,0x08000000              ; skip drives < 128 MiB (ESP/CDROM)
    jb .bio_next

    ; Read first 4 KiB into q4_sb_buf
    mov rdi,r12
    mov esi,[r13+0]                 ; MediaId
    xor edx,edx                     ; LBA = 0
    mov ecx,4096
    lea r8,[q4_sb_buf]
    mov rax,[r12+24]                ; ReadBlocks
    call efi_call
    test rax,rax
    js .bio_next

    ; Check EXL3-INT8 flat binary ('EXL3' v1)
    cmp dword [q4_sb_buf+0],EXL3_MAGIC
    jne .chk_s2
    cmp dword [q4_sb_buf+4],1
    jne .bio_next
    cmp qword [q4_exl3_pa],0
    jne .bio_next
    say k_q4_load_exl3
    mov rax,r15
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    lea rdi,[q4_exl3_pa]
    mov [q4_exl3_size],r15
    jmp .do_stream

.chk_s2:
    ; Check Shard 2 Engram GGUF v3 (11.5 GiB)
    cmp dword [q4_sb_buf+0],0x46554747
    jne .chk_dfw
    cmp dword [q4_sb_buf+4],3
    jne .bio_next
    mov rcx,0x500000000
    cmp r15,rcx
    ja .bio_next
    cmp qword [q4_s2_pa],0
    jne .bio_next
    say k_q4_load_s2
    mov rax,r15
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    lea rdi,[q4_s2_pa]
    mov [q4_s2_size],r15
    jmp .do_stream

.chk_dfw:
    ; Check DFlash2 Q8_0 weights ('DFLASH2\0')
    cmp dword [q4_sb_buf+0],0x414C4644
    jne .chk_dfcb
    cmp dword [q4_sb_buf+4],0x00324853
    jne .chk_dfcb
    cmp qword [df_w_pa],0
    jne .bio_next
    say k_df_load_w
    mov rax,r15
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    lea rdi,[df_w_pa]
    mov [df_w_size],r15
    jmp .do_stream

.chk_dfcb:
    ; Check DFlash2 BF16 codebooks (exact 254,279,680 B)
    cmp r15,DF_CB_TOTAL_BYTES
    jne .bio_next
    cmp qword [df_cb_pa],0
    jne .bio_next
    say k_df_load_cb
    mov rax,r15
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    lea rdi,[df_cb_pa]
    mov [df_cb_size],r15

.do_stream:
    push rbx
    push rdi

    mov rdx,r15
    add rdx,65535
    shr rdx,12
    xor edi,edi                     ; AllocateAnyPages
    mov esi,2                       ; EfiLoaderData
    mov rcx,[rsp]
    boot_call 40                    ; AllocatePages
    checked

    pop rdi
    mov r8,[rdi]
    mov [q4_cur_dst],r8
    mov [q4_rem_bytes],r15
    mov qword [q4_cur_lba],0
    mov qword [q4_done_mb],0
    mov [q4_tot_bytes],r15

.rd_lp:
    mov rbx,[q4_rem_bytes]
    test rbx,rbx
    jz .rd_done
    mov rcx,Q4_READ_CHUNK
    cmp rbx,rcx
    cmovb rcx,rbx
    mov [q4_chunk_act],rcx
    lea rax,[rcx+r14-1]
    xor edx,edx
    div r14
    mov [q4_chunk_blks],rax
    mov rcx,rax
    imul rcx,r14

    mov rdi,r12
    mov esi,[r13+0]
    mov rdx,[q4_cur_lba]
    mov r8,[q4_cur_dst]
    mov rax,[r12+24]
    call efi_call
    checked

    mov rax,[q4_chunk_blks]
    add [q4_cur_lba],rax
    mov rax,[q4_chunk_act]
    add [q4_cur_dst],rax
    sub [q4_rem_bytes],rax

    mov rax,[q4_tot_bytes]
    sub rax,[q4_rem_bytes]
    shr rax,20
    mov rcx,rax
    sub rcx,[q4_done_mb]
    cmp rcx,512
    jb .rd_lp
    mov [q4_done_mb],rax
    mov al,'.'
    call emit_serial_only
    jmp .rd_lp

.rd_done:
    call nl
    pop rbx

.bio_next:
    inc rbx
    jmp .bio_lp

.scan_done:
    cmp qword [q4_exl3_pa],0
    je .done
    cmp qword [q4_s2_pa],0
    je .done
    cmp qword [df_w_pa],0
    je .done
    cmp qword [df_cb_pa],0
    je .done
    cmp qword [q4_tok_pa],0
    je .done
    say k_q4_shards_ok

    ; Allocate 384 MiB WB RAM arena for 64-core Zen 5 L3 AVX-512 VNNI CPU DFlash2 Drafter
    mov qword [df_cpu_arena_pa],0
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov rdx,(384 * 256)                 ; 384 MiB in 4 KiB pages
    lea rcx,[df_cpu_arena_pa]
    boot_call 40                        ; AllocatePages
    test rax,rax
    jns .done
    mov qword [df_cpu_arena_pa],0

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 2. EXL3-INT8 Flat Binary VRAM Uploader + TOK.BIN GGUF Metadata + Embed/PLE
;    ZERO load-time GGUF tensor parsing, ZERO Q4_0 repack, ZERO W_2bit build!
; ============================================================================
q4_gg_skip_str:
    lodsq
    add rsi,rax
    ret

q4_gg_equal:
    xor ecx,ecx
.lp:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[rsi+8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    ret
.ne:
    or eax,1
    ret

q4_gg_meta:
    push rbx
    push rsi
    mov rcx,[q4_meta_count]
    lea rbx,[q4_meta_tbl]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx]
    push rcx
    call q4_gg_equal
    pop rcx
    je .found
    add rbx,16
    dec rcx
    jmp .lp
.found:
    mov rax,[rbx+8]
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

q4_parse_gguf_data_start:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov rsi,rdi
    lodsd
    cmp eax,0x46554747
    jne .bad
    lodsd
    cmp eax,3
    jne .bad
    lodsq
    mov rbx,rax
    lodsq
    mov r13,rax
.m_lp:
    test r13,r13
    jz .t_go
    call q4_gg_skip_str
    lodsd
    mov rcx,1
    cmp eax,9
    jne .m_val
    lodsd
    mov rcx,[rsi]
    add rsi,8
.m_val:
    cmp eax,8
    je .m_strs
    lea rdi,[q4_meta_width]
    movzx eax,byte [rdi+rax]
    imul rax,rcx
    add rsi,rax
    jmp .m_nxt
.m_strs:
    test rcx,rcx
    jz .m_nxt
    call q4_gg_skip_str
    dec rcx
    jmp .m_strs
.m_nxt:
    dec r13
    jmp .m_lp
.t_go:
    test rbx,rbx
    jz .align
    call q4_gg_skip_str
    lodsd
    mov ecx,eax
    lea rsi,[rsi+rcx*8+12]
    dec rbx
    jmp .t_go
.align:
    mov rax,rsi
    sub rax,r12
    add rax,31
    and rax,-32
    add rax,r12
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xDEAD0005
    jmp q4_fatal

q4_init_models:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; 1. Parse ::/TOK.BIN GGUF v3 metadata (for tokenizer + PLE hash params)
    mov rsi,[q4_tok_pa]
    lodsd
    cmp eax,0x46554747
    jne .bad_tok
    lodsd
    cmp eax,3
    jne .bad_tok
    lodsq                               ; skip tensor_count
    lodsq                               ; meta_count
    cmp rax,Q4_MAX_META
    ja .bad_tok
    mov [q4_meta_count],rax

    mov r14,rax
    lea r15,[q4_meta_tbl]
.m_lp:
    test r14,r14
    jz .m_done
    mov [r15],rsi
    call q4_gg_skip_str
    mov [r15+8],rsi
    lodsd
    mov rcx,1
    cmp eax,9
    jne .m_val
    lodsd
    mov rcx,[rsi]
    add rsi,8
.m_val:
    cmp eax,8
    je .m_strs
    lea rdi,[q4_meta_width]
    movzx eax,byte [rdi+rax]
    imul rax,rcx
    add rsi,rax
    jmp .m_nxt
.m_strs:
    test rcx,rcx
    jz .m_nxt
    call q4_gg_skip_str
    dec rcx
    jmp .m_strs
.m_nxt:
    add r15,16
    dec r14
    jmp .m_lp

.m_done:
    lea rdi,[k_q4_ple_mult]
    call q4_gg_meta
    test rax,rax
    jz .bad_tok
    lea rsi,[rax+16]
    lea rdi,[q4_ple_mult]
    mov ecx,3
    rep movsq

    lea rdi,[k_q4_ple_off]
    call q4_gg_meta
    test rax,rax
    jz .bad_tok
    lea rsi,[rax+16]
    lea rdi,[q4_ple_off]
    mov ecx,16
    rep movsq

    lea rdi,[k_q4_ple_voc]
    call q4_gg_meta
    test rax,rax
    jz .bad_tok
    lea rsi,[rax+16]
    lea rdi,[q4_ple_voc]
    mov ecx,16
    rep movsq

    ; 2. Validate EXL3-INT8 flat binary header & save host-RAM BF16 embed_tokens ptr
    mov rbx,[q4_exl3_pa]
    cmp dword [rbx+0x00],EXL3_MAGIC
    jne .bad_exl3
    cmp dword [rbx+0x04],1
    jne .bad_exl3

    mov rax,[rbx+0x18]                  ; off_embed_tokens
    add rax,rbx
    mov [q4_tok_embd_host],rax

    ; 3. Upload vram_bytes (16.65 GiB) -> BAR0 WC VRAM at Q4_VRAM_WEIGHTS_OFF
    mov r14,[rbx+0x08]                  ; vram_bytes
    say k_q4_uploading
    mov rax,r14
    shr rax,20
    call q4_print_dec
    say k_q4_mib

    mov rdi,[gpu_bar0]
    mov rax,Q4_VRAM_WEIGHTS_OFF
    add rdi,rax
    mov rsi,rbx
    xor r15d,r15d
.up_lp:
    test r14,r14
    jz .up_done
    mov rcx,0x10000000                  ; 256 MiB chunk
    cmp r14,rcx
    cmovb rcx,r14
    sub r14,rcx
    push rcx
    shr rcx,3
    rep movsq
    pop rcx
    and ecx,7
    rep movsb
    inc r15d
    test r15d,3
    jnz .up_lp
    mov al,'.'
    call emit_serial_only
    jmp .up_lp
.up_done:
    call nl

    ; 4. Relocate global VRAM VAs from 16 KiB EXL3 header (+0x20 .. +0x88)
    mov r12,[q4_weights_va]
%macro EXL3_ADD_GLOBAL 2
    mov rax,[rbx+%1]
    add rax,r12
    mov [%2],rax
%endmacro
    EXL3_ADD_GLOBAL 0x20, q4_out_hc_norm
    EXL3_ADD_GLOBAL 0x28, q4_out_hc_down
    EXL3_ADD_GLOBAL 0x30, q4_out_hc_up
    EXL3_ADD_GLOBAL 0x38, q4_ple_key
    EXL3_ADD_GLOBAL 0x40, q4_ple_val
    EXL3_ADD_GLOBAL 0x48, q4_ple_nk
    EXL3_ADD_GLOBAL 0x50, q4_ple_nq
    EXL3_ADD_GLOBAL 0x58, q4_ple_nc
    EXL3_ADD_GLOBAL 0x60, q4_ple_conv
    EXL3_ADD_GLOBAL 0x80, q4_w2bit_va   ; Pre-packed 135.1 MB 2-bit head_screen!
    EXL3_ADD_GLOBAL 0x88, q4_output_w   ; Pre-packed 286.1 MB Q4_0 output.weight!

    ; 5. Copy & relocate 40 Exl3Layer records (43 qword offsets + 5 qwords scalars/pad)
    lea rsi,[rbx+EXL3_LAYER_TABLE_OFF]
    lea rdi,[q4_layers]
    mov ecx,Q4_N_LAYER
.reloc_lyr:
    push rcx
    mov edx,43                          ; 43 pointer fields (0x000..0x150)
.reloc_ptr:
    lodsq
    test rax,rax
    jz .is_zero
    add rax,r12
.is_zero:
    stosq
    dec edx
    jnz .reloc_ptr
    mov ecx,5                           ; 4 u32 scalars + 24B pad
    rep movsq
    pop rcx
    dec ecx
    jnz .reloc_lyr

    ; 6. Upload DFlash2 weights (FP4_G16 160 MiB or Q8_0 272 MiB) -> BAR0 WC VRAM
    mov rax,[df_w_pa]
    mov eax,[rax+0x0C]                  ; quant_type: 4 = FP4(g16) WMMA, 8 = Q8_0
    mov [df_quant_type],eax
    cmp eax,4
    je .df_up_fp4
    say k_df_uploading
    jmp .df_up_go
.df_up_fp4:
    say k_df_uploading_fp4
.df_up_go:
    mov rdi,[df_weights_cpu]
    mov rsi,[df_w_pa]
    mov rcx,[df_w_size]
    push rcx
    shr rcx,3
    rep movsq
    pop rcx
    and ecx,7
    rep movsb

    ; 7. Locate Shard 2 Engram IQ4_NL host table
    mov rdi,[q4_s2_pa]
    call q4_parse_gguf_data_start
    mov [q4_ple_table_host],rax

    ; 8. Cache target embedding of <|MASK|> token (248077) once!
    mov edi,DF_MASK_TOK_ID
    lea rsi,[df_mask_emb]
    call q4_embed_token

    sfence
    call amd_hdp_flush
    say k_q4_uploaded

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.bad_tok:
    mov rdi,0xE301
    jmp q4_fatal
.bad_exl3:
    mov rdi,0xE302
    jmp q4_fatal

; ----------------------------------------------------------------------------
; q4_embed_token(edi = tok_id, rsi = dst_f32_2048)
; Converts row `tok_id` of host-RAM BF16 embed_tokens (2048 BF16 -> 2048 F32)
; ----------------------------------------------------------------------------
q4_embed_token:
    mov eax,edi
    shl rax,12                          ; tok_id * 4096 bytes (2048 * 2)
    add rax,[q4_tok_embd_host]
    xor ecx,ecx
.lp:
    vpmovzxwd zmm0,[rax+rcx*2]          ; 16 BF16s -> 16 u32
    vpslld zmm0,zmm0,16                 ; 16 F32s
    vmovups [rsi+rcx*4],zmm0
    add ecx,16
    cmp ecx,Q4_N_EMBD
    jb .lp
    vzeroupper
    ret

; ----------------------------------------------------------------------------
; q4_ple_lookup(rdi = tok_hist, esi = pos, rdx = dst_f32_2048)
; Exact 64-bit n-gram hash + 16-row IQ4_NL host-RAM dequantization (100% PIC)
; ----------------------------------------------------------------------------
q4_ple_lookup:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdx
    mov eax,[rdi+rsi*4]
    mov r8d,eax
    mov r9d,Q4_PLE_EOS_ID
    mov r10d,Q4_PLE_EOS_ID

    test esi,esi
    jz .ctx_ready
    mov eax,[rdi+rsi*4-4]
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r9d,eax
    cmp esi,1
    jbe .ctx_ready
    mov eax,[rdi+rsi*4-8]
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r10d,eax

.ctx_ready:
    mov eax,r8d
    imul rax,[q4_ple_mult+0]
    mov edx,r9d
    imul rdx,[q4_ple_mult+8]
    xor rax,rdx
    mov r13,rax

    mov edx,r10d
    imul rdx,[q4_ple_mult+16]
    xor rax,rdx
    mov r14,rax

    xor r15d,r15d
    vmovdqu xmm4,[q4_kvalues_iq4nl]     ; 16-byte IQ4_NL LUT
    mov eax,0x0F0F0F0F
    vpbroadcastd xmm5,eax               ; 0x0F nibble mask
    lea r8,[q4_ple_voc]
    lea r9,[q4_ple_off]
.h_lp:
    mov rax,r13
    cmp r15d,8
    jb .use_m2
    mov rax,r14
.use_m2:
    xor edx,edx
    div qword [r8+r15*8]
    add rdx,[r9+r15*8]
    imul rdx,rdx,72
    add rdx,[q4_ple_table_host]

    mov ecx,4
.blk_lp:
    movzx eax,word [rdx]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    vbroadcastss zmm0,xmm0              ; scale broadcast to 16 lanes
    vmovdqu xmm1,[rdx+2]                ; 16 packed bytes = 32 4-bit nibbles
    vpand xmm2,xmm1,xmm5                ; 16 low nibbles
    vpshufb xmm2,xmm4,xmm2              ; 16 i8 LUT lookups
    vpmovsxbd zmm2,xmm2                 ; 16 i32
    vcvtdq2ps zmm2,zmm2                 ; 16 f32
    vmulps zmm2,zmm2,zmm0
    vmovups [r12],zmm2                  ; 64B full WC line!

    vpsrlw xmm3,xmm1,4
    vpand xmm3,xmm3,xmm5                ; 16 high nibbles
    vpshufb xmm3,xmm4,xmm3
    vpmovsxbd zmm3,xmm3
    vcvtdq2ps zmm3,zmm3
    vmulps zmm3,zmm3,zmm0
    vmovups [r12+64],zmm3               ; 64B full WC line!

    add rdx,18
    add r12,128
    dec ecx
    jnz .blk_lp

    inc r15d
    cmp r15d,16
    jb .h_lp
    vzeroupper

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; 3. Zero-Libc GGUF BPE Tokenizer (100% PIC)
; ============================================================================
q4_vslot:
    lea r9,[q4_vtable]
    lea r11,[q4_vstrings]
    mov eax,2166136261
    xor ecx,ecx
.h:
    cmp rcx,rdx
    jae .p
    movzx edi,byte [rsi+rcx]
    xor eax,edi
    imul eax,eax,16777619
    inc rcx
    jmp .h
.p:
    and eax,Q4_HT_MASK
    mov r8d,[r9+rax*4]
    test r8d,r8d
    jz .done
    mov rdi,[r11+r8*8-8]
    cmp [rdi],rdx
    jne .next
    push rsi
    add rdi,8
    mov rcx,rdx
    repe cmpsb
    pop rsi
    je .done
.next:
    inc eax
    jmp .p
.done:
    mov edx,r8d
    ret

q4_vid:
    call q4_vslot
    test edx,edx
    jz .bad
    lea eax,[rdx-1]
    ret
.bad:
    mov rdi,0xDEAD0010
    jmp q4_fatal

q4_tok_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    lea rdi,[q4_vtable]
    xor eax,eax
    mov ecx,Q4_HT_SIZE / 2
    rep stosq

    lea rdi,[k_q4_tokens]
    call q4_gg_meta
    test rax,rax
    jz .bad
    mov r12,[rax+8]
    lea r13,[rax+16]
    mov [q4_vsize],r12

    xor ebx,ebx
.v_lp:
    lea r9,[q4_vstrings]
    mov [r9+rbx*8],r13
    mov rdx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rdx]
    call q4_vslot
    test edx,edx
    jnz .v_dup
    lea ecx,[rbx+1]
    lea r9,[q4_vtable]
    mov [r9+rax*4],ecx
.v_dup:
    inc rbx
    cmp rbx,r12
    jb .v_lp

    lea rdi,[q4_mtable]
    mov rcx,Q4_HT_SIZE * 2
    mov rax,-1
    rep stosq

    lea rdi,[k_q4_merges]
    call q4_gg_meta
    test rax,rax
    jz .bad
    mov r12,[rax+8]
    lea r13,[rax+16]
    xor ebx,ebx
.m_lp:
    mov r15,[r13]
    lea rsi,[r13+8]
    mov rdi,rsi
    mov rcx,r15
    mov al,' '
    repne scasb
    jne .bad
    mov r14,rdi
    mov rdx,rdi
    sub rdx,rsi
    dec rdx
    call q4_vid
    shl rax,32
    push rax
    mov rsi,r14
    lea rdx,[r13+8+r15]
    sub rdx,rsi
    call q4_vid
    pop r10
    or r10,rax
    push r10

    lea rsi,[r13+8]
    mov rcx,r14
    sub rcx,rsi
    dec rcx
    lea rdi,[q4_merge_buf]
    rep movsb
    mov rsi,r14
    lea r13,[r13+8+r15]
    mov rcx,r13
    sub rcx,rsi
    rep movsb
    lea rdx,[r15-1]
    lea rsi,[q4_merge_buf]
    call q4_vid
    pop r10

    mov rdx,Q4_FIB_MULT_64
    imul rdx,r10
    shr rdx,45
    lea r8,[q4_mtable]
.m_pr:
    mov rcx,rdx
    shl rcx,4
    cmp dword [r8+rcx+8],-1
    je .m_ins
    inc edx
    and edx,Q4_HT_MASK
    jmp .m_pr
.m_ins:
    mov [r8+rcx+0],r10
    mov [r8+rcx+8],ebx
    mov [r8+rcx+12],eax
    inc rbx
    cmp rbx,r12
    jb .m_lp

    xor ebx,ebx
    mov r12d,256
.b_lp:
    mov eax,ebx
    cmp eax,33
    jb .b_remap
    cmp eax,126
    jbe .b_ok
    cmp eax,161
    jb .b_remap
    cmp eax,172
    jbe .b_ok
    cmp eax,174
    jae .b_ok
.b_remap:
    mov eax,r12d
    inc r12d
.b_ok:
    lea r9,[q4_rev_bytes]
    mov [r9+rax],bl
    lea rsi,[q4_merge_buf]
    mov edx,1
    cmp eax,128
    jb .b_asc
    mov ecx,eax
    shr ecx,6
    or ecx,0xC0
    mov [rsi],cl
    and eax,63
    or eax,0x80
    mov edx,2
.b_asc:
    mov [rsi+rdx-1],al
    call q4_vid
    lea r9,[q4_byte_ids]
    mov [r9+rbx*4],eax
    inc ebx
    cmp ebx,256
    jb .b_lp

    lea rsi,[s_q4_im_start]
    mov edx,12
    call q4_vid
    mov [q4_tok_im_start],eax

    lea rsi,[s_q4_im_end]
    mov edx,10
    call q4_vid
    mov [q4_tok_im_end],eax

    lea rsi,[s_q4_think]
    mov edx,7
    call q4_vid
    mov [q4_tok_think],eax

    lea rsi,[s_q4_think_end]
    mov edx,8
    call q4_vid
    mov [q4_tok_think_end],eax

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xDEAD0011
    jmp q4_fatal

q4_lookup_merge:
    mov rax,rdi
    shl rax,32
    or rax,rsi
    mov r8,rax
    mov rdx,Q4_FIB_MULT_64
    imul rdx,rax
    shr rdx,45
    lea r10,[q4_mtable]
.lp:
    mov rcx,rdx
    shl rcx,4
    mov eax,[r10+rcx+8]
    cmp eax,-1
    je .none
    cmp [r10+rcx+0],r8
    je .hit
    inc edx
    and edx,Q4_HT_MASK
    jmp .lp
.hit:
    mov edx,[r10+rcx+12]
    ret
.none:
    mov eax,-1
    ret

q4_encode_piece:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdi

    test rcx,rcx
    jz .done_pop
    mov r12,rcx
    xor ebx,ebx
    lea r8,[q4_byte_ids]
    lea r11,[q4_piece_ids]
.init_ids:
    movzx eax,byte [rsi+rbx]
    mov eax,[r8+rax*4]
    mov [r11+rbx*4],eax
    inc rbx
    cmp rbx,r12
    jb .init_ids

.bpe_lp:
    cmp r12,2
    jb .emit
    mov r13d,-1
    mov r14,-1
    xor r15d,r15d
    xor ebx,ebx
    lea r9,[r12-1]
.scan:
    mov edi,[r11+rbx*4]
    mov esi,[r11+rbx*4+4]
    push r9
    call q4_lookup_merge
    pop r9
    cmp eax,-1
    je .next
    cmp eax,r13d
    jae .next
    mov r13d,eax
    mov r14,rbx
    mov r15d,edx
.next:
    inc rbx
    cmp rbx,r9
    jb .scan

    cmp r14,-1
    je .emit
    mov [r11+r14*4],r15d
    lea rbx,[r14+1]
    dec r12
.shift:
    cmp rbx,r12
    jae .bpe_lp
    mov eax,[r11+rbx*4+4]
    mov [r11+rbx*4],eax
    inc rbx
    jmp .shift

.emit:
    pop rdi
    xor ebx,ebx
.em_lp:
    mov eax,[r11+rbx*4]
    stosd
    inc rbx
    cmp rbx,r12
    jb .em_lp
    jmp .done
.done_pop:
    pop rdi
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

q4_encode_text_zstr:
    push rbx
    push r12
    mov r12,rsi
.lp:
    movzx eax,byte [r12]
    test al,al
    jz .done
    mov rsi,r12
    mov rcx,1
    cmp al,' '
    jne .not_sp
    movzx edx,byte [r12+1]
    call .is_alnum
    jnz .word_lp
    jmp .emit_piece
.not_sp:
    mov edx,eax
    call .is_alnum
    jz .emit_piece
.word_lp:
    movzx edx,byte [r12+rcx]
    call .is_alnum
    jz .emit_piece
    inc rcx
    jmp .word_lp
.emit_piece:
    add r12,rcx
    call q4_encode_piece
    jmp .lp
.done:
    pop r12
    pop rbx
    ret
.is_alnum:
    cmp dl,'A'
    jb .chk_dig
    cmp dl,'Z'
    jbe .yes
    cmp dl,'a'
    jb .no
    cmp dl,'z'
    jbe .yes
    jmp .no
.chk_dig:
    cmp dl,'0'
    jb .no
    cmp dl,'9'
    jbe .yes
.no:
    xor eax,eax
    ret
.yes:
    or eax,1
    ret

q4_tok_encode_chat_prompt:
    push rbx
    push r12
    mov r12,rdi
    mov rbx,rsi
    mov rdi,rsi

    mov eax,[q4_tok_im_start]
    stosd
    lea rsi,[s_q4_sys_hdr]
    call q4_encode_text_zstr
    mov eax,[q4_tok_im_end]
    stosd
    lea rsi,[s_q4_nl_only]
    call q4_encode_text_zstr

    mov eax,[q4_tok_im_start]
    stosd
    lea rsi,[s_q4_user_nl]
    call q4_encode_text_zstr
    mov rsi,r12
    call q4_encode_text_zstr
    mov eax,[q4_tok_im_end]
    stosd
    lea rsi,[s_q4_nl_only]
    call q4_encode_text_zstr
    mov eax,[q4_tok_im_start]
    stosd
    lea rsi,[s_q4_asst_nl]
    call q4_encode_text_zstr
    mov eax,[q4_tok_think]
    stosd
    mov eax,[q4_tok_think_end]
    stosd

    mov rax,rdi
    sub rax,rbx
    shr rax,2
    pop r12
    pop rbx
    ret

q4_tok_print:
    push rbx
    push r12
    cmp edi,Q4_N_VOCAB
    jae .done
    lea r8,[q4_vstrings]
    mov rsi,[r8+rdi*8]
    mov rcx,[rsi]
    add rsi,8
    lea r12,[rsi+rcx]
.dec_lp:
    cmp rsi,r12
    jae .done
    movzx eax,byte [rsi]
    inc rsi
    cmp eax,0x80
    jb .got_cp
    cmp eax,0xC0
    jb .raw_b
    cmp eax,0xE0
    jae .raw_b
    cmp rsi,r12
    jae .raw_b
    movzx edx,byte [rsi]
    inc rsi
    and eax,0x1F
    shl eax,6
    and edx,0x3F
    or eax,edx
.got_cp:
    cmp eax,512
    jae .dec_lp
    lea r8,[q4_rev_bytes]
    mov al,[r8+rax]
.raw_b:
    cmp al,10
    jne .out_ch
    mov al,13
    call emit
    mov al,10
.out_ch:
    call emit
    jmp .dec_lp
.done:
    pop r12
    pop rbx
    ret


; ============================================================================
; 4. Direct MEC HQD Batched PM4 Dispatch + EXL3-INT8 / GEMV / HC Helpers
; ============================================================================

; q4_ring_put(rsi = PM4 dwords, ecx = count) and q4_ring_submit (the same, and kick): amd_m2_ring_append
; and amd_m2_submit for this engine; a refused packet ends the run (see q4_ring_put in amd_qwen4.inc).
; They preserve what amd_m2_ring_append preserves (everything but rax, rdx and rsi).
q4_ring_put:
    call amd_m2_ring_append
    test eax,eax
    jnz q4_ring_lost
    ret
q4_ring_submit:
    call amd_m2_submit
    test eax,eax
    jnz q4_ring_lost
    ret
q4_ring_lost:
    mov edi,[q4_queued_disps]
    or edi,0xE0FE0000
    jmp q4_fatal

q4_flush_ring:
    cmp dword [q4_queued_disps],0
    je .ret
    push rbx
    push r12
    push rdi
    push rsi
    push rdx
    push rcx
    push rax
    push r8
    push r10
    push r11

    mov r12,[amd_m2_fence_seq]
    inc r12
    mov [amd_m2_fence_seq],r12

    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0004600
    mov dword [rdi+1*4], 0x80000407     ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rdi+2*4], 0xC0064900
    mov dword [rdi+3*4], 0x06600514
    mov dword [rdi+4*4], 0x40000000
    mov rax,[amd_fb_start]
    add rax,M2_VRAM_FENCE_OFF
    mov [rdi+5*4], eax
    shr rax,32
    mov [rdi+6*4], eax
    mov [rdi+7*4], r12d
    mov rax,r12
    shr rax,32
    mov [rdi+8*4], eax
    mov dword [rdi+9*4], 0

    mov rsi,rdi
    mov ecx,10
    call q4_ring_submit                 ; (a fence that is not queued is not polled for)

    mov rbx,[gpu_bar0]
    add rbx,M2_VRAM_FENCE_OFF
    mov ecx,5000
.spin_outer:
    mov edx,1024
.spin_inner:
    mov rax,[rbx]
    cmp rax,r12
    jae .fence_ok
    pause
    dec edx
    jnz .spin_inner
    dec ecx
    jnz .spin_outer
    ; Print diagnostic: fence, exp, rptr, wptr
    say k_df_to_hdr
    mov rax,[rbx]
    call hex
    say k_df_to_exp
    mov rax,r12
    call hex
    say k_df_to_rptr
    mov edi,1
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select
    mov edi,REG_CP_HQD_PQ_RPTR
    call amd_gc0_r
    push rax
    call amd_grbm_deselect
    pop rax
    mov eax,eax
    call hex
    say k_df_to_wptr
    mov rax,[amd_m2_wptr]
    call hex
    call nl
    mov edi,[q4_queued_disps]
    or edi,0xE0FF0000
    jmp q4_fatal

.fence_ok:
    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
    mov dword [q4_ib_rec_mode],0
    pop r11
    pop r10
    pop r8
    pop rax
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    pop r12
    pop rbx
.ret:
    ret

q4_ka_alloc:
    cmp dword [q4_ib_rec_mode],0
    jne .ib_ka
    cmp dword [q4_queued_disps],Q4_MAX_BATCH_DISPS
    jb .ok
    call q4_flush_ring
.ok:
    push rax
    mov eax,[q4_ka_idx]
    inc dword [q4_ka_idx]
    shl rax,7                           ; * 128 bytes
    add rax,Q4_SLOT_KERNARG
    mov r9,[q4_arena_va]
    add r9,rax
    mov [q4_cur_ka_va],r9
    mov r9,[q4_arena_cpu]
    add r9,rax
    pop rax
    ret
.ib_ka:
    push rax
    mov eax,[q4_ib_ka_idx]
    inc dword [q4_ib_ka_idx]
    shl rax,7                           ; * 128 bytes
    mov r9,[q4_ib_ka_va]
    add r9,rax
    mov [q4_cur_ka_va],r9
    mov r9,[q4_ib_ka_cpu]
    add r9,rax
    pop rax
    ret

%macro Q4_DW 1
    mov dword [rbx + rbp*4], %1
    inc ebp
%endmacro

q4_init_sh_state:
    push rbx
    push rbp
    mov dword [q4_last_kid], -1
    mov dword [q4_last_block_x], 0
    lea rbx,[amd_m2_pkt_buf]
    xor ebp,ebp

    Q4_DW 0xC0017602
    Q4_DW SH_COMPUTE_PGM_RSRC3
    Q4_DW 0x00000010

    Q4_DW 0xC0017602
    Q4_DW SH_COMPUTE_TMPRING_SIZE
    Q4_DW 0

    Q4_DW 0xC0037602
    Q4_DW SH_COMPUTE_RESTART_X
    Q4_DW 0
    Q4_DW 0
    Q4_DW 0

    Q4_DW 0xC0017602
    Q4_DW SH_COMPUTE_RESOURCE_LIMITS
    Q4_DW 0

    Q4_DW 0xC0087602
    Q4_DW SH_COMPUTE_START_X
    Q4_DW 0
    Q4_DW 0
    Q4_DW 0
    Q4_DW 0
    Q4_DW 1
    Q4_DW 1
    Q4_DW 0
    Q4_DW 0

    ; One-time I$ + L2 + V$ + K$ invalidate after kernel upload to VRAM
    Q4_DW 0xC0065800
    Q4_DW 0
    Q4_DW 0xFFFFFFFF
    Q4_DW 0x00FFFFFF
    Q4_DW 0
    Q4_DW 0
    Q4_DW 10
    Q4_DW 0x0001C1C1

    mov rsi,rbx
    mov ecx,ebp
    call q4_ring_put
    pop rbp
    pop rbx
    ret

; q4_dispatch_b(edi = kidx, edx = num_wg, ecx = block_x, r8d = barrier)
q4_dispatch_b:
    push rbx
    push rbp
    lea rbx,[amd_m2_pkt_buf]
    xor ebp,ebp

    cmp dword [q4_queued_disps],0
    je .emit_acq_first
    test r8d,r8d
    jz .no_bar
    Q4_DW 0xC0004600
    Q4_DW 0x80000407                    ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    Q4_DW 0xC0065800
    Q4_DW 0
    Q4_DW 0xFFFFFFFF
    Q4_DW 0x00FFFFFF
    Q4_DW 0
    Q4_DW 0
    Q4_DW 10
    Q4_DW 0x000101C0                    ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB
    jmp .no_bar
.emit_acq_first:
    Q4_DW 0xC0065800
    Q4_DW 0
    Q4_DW 0xFFFFFFFF
    Q4_DW 0x00FFFFFF
    Q4_DW 0
    Q4_DW 0
    Q4_DW 10
    Q4_DW 0x0001C1C0                    ; SEQ_FORWARD|GL2_WB|GL2_INV|GLV_INV|GLK_INV|LOWER_WB
.no_bar:
    cmp edi,[q4_last_kid]
    je .same_kid
    mov eax,edi
    shl rax,4
    lea r10,[q4_k_meta]
    add r10,rax
    mov eax,[r10+0]
    add rax,[q4_arena_va]               ; code_va
    mov r8d,[r10+4]                     ; rsrc1
    mov r9d,[r10+8]                     ; rsrc2

    Q4_DW 0xC0027602
    Q4_DW SH_COMPUTE_PGM_LO
    shr rax,8
    mov [rbx + rbp*4], eax
    inc ebp
    shr rax,32
    mov [rbx + rbp*4], eax
    inc ebp

    Q4_DW 0xC0027602
    Q4_DW SH_COMPUTE_PGM_RSRC1
    mov [rbx + rbp*4], r8d
    inc ebp
    mov [rbx + rbp*4], r9d
    inc ebp
.same_kid:
    mov rsi,[q4_cur_ka_va]              ; kernarg_va
    Q4_DW 0xC0027602
    Q4_DW SH_COMPUTE_USER_DATA_0
    mov [rbx + rbp*4], esi
    inc ebp
    mov rax,rsi
    shr rax,32
    mov [rbx + rbp*4], eax
    inc ebp

    cmp ecx,[q4_last_block_x]
    je .same_bx
    Q4_DW 0xC0017602
    Q4_DW SH_COMPUTE_NUM_THREAD_X
    mov [rbx + rbp*4], ecx
    inc ebp
.same_bx:
    Q4_DW 0xC0031502
    mov [rbx + rbp*4], edx
    inc ebp
    Q4_DW 1
    Q4_DW 1
    Q4_DW 0x00008005                    ; Wave32, no ORDERED_APPEND_EN

    cmp dword [q4_ib_rec_mode],0
    jne .ib_append
    ; q4_last_kid, q4_last_block_x and q4_queued_disps change only once the packet is in the ring
    ; (see q4_dispatch_b in amd_qwen4.inc).
    mov rsi,rbx
    push rcx                            ; block_x
    mov ecx,ebp
    call q4_ring_put
    pop rax
    mov [q4_last_block_x],eax
    mov [q4_last_kid],edi
    inc dword [q4_queued_disps]
    mov eax,[q4_queued_disps]
    and eax,31
    cmp eax,16
    jne .disp_ret
    call amd_m2_ring_kick
    jmp .disp_ret
.ib_append:
    ; not queued (see .ib_append in amd_qwen4_dflash2.inc)
    mov [q4_last_kid],edi
    mov [q4_last_block_x],ecx
    push rdi
    push rsi
    push rcx
    mov edi,[q4_ib_pm4_dw]
    mov r10,rdi
    shl r10,2
    add r10,[q4_ib_pm4_cpu]
    mov rdi,r10
    mov rsi,rbx
    mov ecx,ebp
    rep movsd
    add [q4_ib_pm4_dw],ebp
    pop rcx
    pop rsi
    pop rdi
    inc dword [q4_queued_disps]
.disp_ret:
    pop rbp
    pop rbx
    ret

%macro Q4_ENQ 4                         ; kid, num_wg, block_x, barrier
    mov edi,(%1)
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    call q4_dispatch_b
%endmacro

%ifdef PROFILE_VERIFY
; q4_prof_emit_ts(edi = ts_idx): emits CS_PARTIAL_FLUSH + RELEASE_MEM(data_sel=3 GPU clock) into IB
q4_prof_emit_ts:
    cmp dword [q4_ib_rec_mode],0
    je .ret
    push rax
    push rcx
    push rdx
    push rdi
    mov eax,[q4_ib_pm4_dw]
    mov rdx,rax
    shl rdx,2
    add rdx,[q4_ib_pm4_cpu]
    mov dword [rdx+0*4], 0xC0004600
    mov dword [rdx+1*4], 0x80000407     ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rdx+2*4], 0xC0064900     ; RELEASE_MEM (6 dw)
    mov dword [rdx+3*4], 0x06600514     ; EOP + TC_WB
    mov dword [rdx+4*4], 0x60000000     ; data_sel = 3 (64-bit GPU clock counter)
    mov ecx,edi
    shl rcx,3
    add rcx,Q4_VRAM_ARENA_OFF + Q4_SLOT_PROF_TS
    add rcx,[amd_fb_start]
    mov [rdx+5*4], ecx
    shr rcx,32
    mov [rdx+6*4], ecx
    mov dword [rdx+7*4], 0
    mov dword [rdx+8*4], 0
    mov dword [rdx+9*4], 0
    add eax,10
    mov [q4_ib_pm4_dw],eax
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret

%macro Q4_PROF_TS 1
    push rdi
    mov edi,(%1)
    call q4_prof_emit_ts
    pop rdi
%endmacro

%macro Q4_PROF_LTS 1                    ; layer ts offset (0..11), r14d = layer idx
    push rdi
    imul edi,r14d,12
    add edi,(2 + (%1))
    call q4_prof_emit_ts
    pop rdi
%endmacro

; q4_prof_dump_report(): prints calibrated per-phase us breakdown of 1 q4_verify_b8 step
q4_prof_dump_report:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,160                         ; 18 x u64 accumulators [rsp+0..143]

    lfence
    xor eax,eax
    mov ecx,20
    mov rdi,rsp
    rep stosq

    mov r12,[q4_arena_cpu]
    add r12,Q4_SLOT_PROF_TS             ; r12 = u64 ts[512]

    ; [0] init_hc = ts[1] - ts[0]
    mov rax,[r12 + 1*8]
    sub rax,[r12 + 0*8]
    mov [rsp + 0*8],rax

    ; Loop 40 layers
    xor r14d,r14d
    lea r15,[q4_layers]
.p_lp:
    imul eax,r14d,12
    add eax,2
    lea rbx,[r12 + rax*8]               ; rbx = &ts[2 + l*12]

    ; [1] ple_l1 = ts[1] - ts[0]
    mov rax,[rbx + 1*8]
    sub rax,[rbx + 0*8]
    add [rsp + 1*8],rax

    ; [2] hc_attn_mix = ts[2] - ts[1]
    mov rax,[rbx + 2*8]
    sub rax,[rbx + 1*8]
    add [rsp + 2*8],rax

    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .p_qsa
    ; GDN: [3] gdn_in_proj = ts[3]-ts[2], [4] gdn_core = ts[4]-ts[3], [5] gdn_out_proj = ts[5]-ts[4]
    mov rax,[rbx + 3*8]
    sub rax,[rbx + 2*8]
    add [rsp + 3*8],rax
    mov rax,[rbx + 4*8]
    sub rax,[rbx + 3*8]
    add [rsp + 4*8],rax
    mov rax,[rbx + 5*8]
    sub rax,[rbx + 4*8]
    add [rsp + 5*8],rax
    jmp .p_post_mix
.p_qsa:
    ; QSA: [6] qsa_qkv = ts[3]-ts[2], [7] qsa_core = ts[4]-ts[3], [8] qsa_o_proj = ts[5]-ts[4]
    mov rax,[rbx + 3*8]
    sub rax,[rbx + 2*8]
    add [rsp + 6*8],rax
    mov rax,[rbx + 4*8]
    sub rax,[rbx + 3*8]
    add [rsp + 7*8],rax
    mov rax,[rbx + 5*8]
    sub rax,[rbx + 4*8]
    add [rsp + 8*8],rax
.p_post_mix:
    ; [9] hc_post_mix_ffn = ts[6] - ts[5]
    mov rax,[rbx + 6*8]
    sub rax,[rbx + 5*8]
    add [rsp + 9*8],rax
    ; [10] router_shexp_gu = ts[7] - ts[6]
    mov rax,[rbx + 7*8]
    sub rax,[rbx + 6*8]
    add [rsp + 10*8],rax
    ; [11] moe_gu = ts[8] - ts[7]
    mov rax,[rbx + 8*8]
    sub rax,[rbx + 7*8]
    add [rsp + 11*8],rax
    ; [12] moe_dn_shexp_d = ts[9] - ts[8]
    mov rax,[rbx + 9*8]
    sub rax,[rbx + 8*8]
    add [rsp + 12*8],rax
    ; [13] reduce_split_u = ts[10] - ts[9]
    mov rax,[rbx + 10*8]
    sub rax,[rbx + 9*8]
    add [rsp + 13*8],rax
    ; [14] hc_post_ffn = ts[11] - ts[10]
    mov rax,[rbx + 11*8]
    sub rax,[rbx + 10*8]
    add [rsp + 14*8],rax

    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .p_lp

    ; [15] out_hc_mix = ts[482] - ts[481]
    mov rax,[r12 + 482*8]
    sub rax,[r12 + 481*8]
    mov [rsp + 15*8],rax
    ; [16] lm_screen = ts[483] - ts[482]
    mov rax,[r12 + 483*8]
    sub rax,[r12 + 482*8]
    mov [rsp + 16*8],rax
    ; [17] lm_pick_verify = ts[485] - ts[483]
    mov rax,[r12 + 485*8]
    sub rax,[r12 + 483*8]
    mov [rsp + 17*8],rax

    ; Compute gpu_pm_us and gpu_ts_total = ts[485] - ts[0]
    mov eax,[q4_prof_gpu_ticks]
    mov rdx,1000000
    mul rdx
    mov r8,3579545
    div r8
    mov r13,rax                         ; r13 = gpu_pm_us

    mov r14,[r12 + 485*8]
    sub r14,[r12 + 0*8]                 ; r14 = gpu_ts_total
    test r14,r14
    jnz .ts_nz
    mov r14,1
.ts_nz:
    say k_prof_hdr
    ; host_emb_ple_us
    mov eax,[q4_prof_host_ticks]
    mov rdx,1000000
    mul rdx
    mov r8,3579545
    div r8
    call q4_print_dec
    say k_prof_gpu
    mov rax,r13
    call q4_print_dec
    say k_prof_ts
    mov rax,r14
    call q4_print_dec
    call nl

    ; Print each of the 18 buckets calibrated to us: val * r13 / r14
%macro PROF_SHOW 2
    say %1
    mov rax,[rsp + (%2)*8]
    mul r13
    div r14
    call q4_print_dec
    call nl
%endmacro
    PROF_SHOW k_p_init,   0
    PROF_SHOW k_p_ple,    1
    PROF_SHOW k_p_hca,    2
    PROF_SHOW k_p_gdn_in, 3
    PROF_SHOW k_p_gdn_c,  4
    PROF_SHOW k_p_gdn_o,  5
    PROF_SHOW k_p_qsa_in, 6
    PROF_SHOW k_p_qsa_c,  7
    PROF_SHOW k_p_qsa_o,  8
    PROF_SHOW k_p_hcf,    9
    PROF_SHOW k_p_rtr,   10
    PROF_SHOW k_p_mgu,   11
    PROF_SHOW k_p_mdn,   12
    PROF_SHOW k_p_rsu,   13
    PROF_SHOW k_p_hcp,   14
    PROF_SHOW k_p_ohc,   15
    PROF_SHOW k_p_lms,   16
    PROF_SHOW k_p_lmv,   17

    add rsp,160
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

q4_prof_cnt:        dd 0
q4_prof_t0:         dd 0
q4_prof_host_ticks: dd 0
q4_prof_gpu_ticks:  dd 0
k_prof_hdr:         db 13,10,'[PROF VERIFY B=8] host_emb_ple_us=',0
k_prof_gpu:         db ' gpu_pm_us=',0
k_prof_ts:          db ' gpu_ts_tot=',0
k_p_init:           db '  init_hc_us=',0
k_p_ple:            db '  ple_l1_us=',0
k_p_hca:            db '  hc_attn_mix_40L_us=',0
k_p_gdn_in:         db '  gdn_in_proj_30L_us=',0
k_p_gdn_c:          db '  gdn_core_30L_us=',0
k_p_gdn_o:          db '  gdn_out_proj_30L_us=',0
k_p_qsa_in:         db '  qsa_qkv_10L_us=',0
k_p_qsa_c:          db '  qsa_core_10L_us=',0
k_p_qsa_o:          db '  qsa_o_proj_10L_us=',0
k_p_hcf:            db '  hc_post_mix_ffn_40L_us=',0
k_p_rtr:            db '  router_shexp_gu_40L_us=',0
k_p_mgu:            db '  moe_gu_40L_us=',0
k_p_mdn:            db '  moe_dn_shexp_d_40L_us=',0
k_p_rsu:            db '  reduce_split_u_40L_us=',0
k_p_hcp:            db '  hc_post_ffn_40L_us=',0
k_p_ohc:            db '  out_hc_mix_us=',0
k_p_lms:            db '  lm_head_screen_us=',0
k_p_lmv:            db '  lm_head_pick_ver_us=',0
%endif

; ============================================================================
; EXL3-INT8 Dense Matvec Helpers (Adaptive Split-K + Explicit Split-K + Reduce)
; ============================================================================
; q4_run_exl3_dense_k4 / k6:
;   rdi=y_f32, rsi=trellis, rdx=suh_fp16, rcx=svh_fp16, r8=x_f32,
;   r9d=N (mult of 128), eax=K (mult of 128), r10d=y_stride_bytes, r11d=n_tok (1..8)
q4_run_exl3_dense_k6:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K6_B8
    jmp q4_run_exl3_dense_common
q4_run_exl3_dense_k4:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K4_B8
q4_run_exl3_dense_common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; y_f32
    mov r13,rsi                         ; trellis
    mov r14,rcx                         ; svh_fp16
    mov r15d,r9d                        ; N
    push r8                             ; [rsp+32] = x_f32
    push rdx                            ; [rsp+24] = suh_fp16
    push rax                            ; [rsp+16] = K
    push r10                            ; [rsp+8]  = y_stride
    push r11                            ; [rsp+0]  = n_tok
    mov rbx,[q4_state_va]

    ; Adaptive Split-K (targets 256 WGs = 4 WGs/CU): split_k = min(k_blocks, max(1, 256 / n_blocks))
    mov ecx,r15d
    shr ecx,7                           ; n_blocks (4, 16, 32, 64)
    mov eax,256
    xor edx,edx
    div ecx
    test eax,eax
    jnz .sk_nz
    mov eax,1
.sk_nz:
    mov edx,[rsp+16]                    ; K
    shr edx,7                           ; k_blocks (4, 16, 32)
    cmp eax,edx
    jbe .sk_ok
    mov eax,edx
.sk_ok:
    mov r10d,eax                        ; split_k
    mov eax,edx
    xor edx,edx
    div r10d
    mov r11d,eax                        ; kb_per_split

    mov ecx,r15d
    shr ecx,7                           ; n_blocks
    bsf edx,ecx                         ; nb_shift
    dec ecx                             ; nb_mask

    push r10                            ; [rsp+8] = split_k
    push rdx                            ; [rsp+0] = nb_shift

    call q4_ka_alloc
    cmp r10d,1
    je .sk_direct
    lea rax,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x00],rax
    mov eax,r15d
    shl eax,2                           ; N * 4
    mov [r9+0x28],eax
    shl eax,3                           ; 8 * N * 4
    mov [r9+0x3C],eax                   ; split_out_stride
    jmp .sk_fill
.sk_direct:
    mov [r9+0x00],r12
    mov eax,[rsp+24]                    ; orig y_stride ([rsp+8] + 16)
    mov [r9+0x28],eax
    mov dword [r9+0x3C],0
.sk_fill:
    mov [r9+0x08],r13                   ; trellis
    mov rax,[rsp+48]                    ; x_f32 ([rsp+32] + 16)
    mov [r9+0x10],rax
    mov [r9+0x18],r14                   ; svh_fp16
    mov [r9+0x20],r15d                  ; N
    mov eax,[rsp+32]                    ; K ([rsp+16] + 16)
    mov [r9+0x24],eax
    mov eax,[rsp+16]                    ; n_tok ([rsp+0] + 16)
    mov [r9+0x2C],eax
    mov [r9+0x30],ecx                   ; nb_mask
    mov eax,[rsp+0]                     ; nb_shift
    mov [r9+0x34],eax
    mov [r9+0x38],r11d                  ; kb_per_split
    mov rax,[rsp+40]                    ; suh_fp16 ([rsp+24] + 16)
    mov [r9+0x40],rax

    mov edx,r15d
    shr edx,7                           ; n_blocks = N / 128
    imul edx,r10d                       ; num_wg = (N / 128) * split_k
    mov edi,[q4_exl3_dslot]
    mov ecx,256
    mov r8d,1
    call q4_dispatch_b

    pop rdx                             ; nb_shift
    pop r10                             ; split_k
    cmp r10d,1
    je .sk_done

    ; Reduce split_k partials -> y_f32
    call q4_ka_alloc
    mov [r9+0x00],r12
    lea rax,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x08],rax
    mov [r9+0x10],r15d                  ; N
    mov eax,[rsp+8]                     ; y_stride
    mov [r9+0x14],eax
    mov [r9+0x18],r10d                  ; split_k
    sub edx,2                           ; blk_shift = nb_shift - 2 = log2(N / 512)
    mov [r9+0x1C],edx
    mov edx,[rsp+0]                     ; n_tok
    imul edx,r15d                       ; n_tok * N
    shr edx,9                           ; num_wg = n_tok * (N / 512)
    mov edi,Q4_KID_REDUCE_SPLIT_K
    mov ecx,128
    mov r8d,1
    call q4_dispatch_b
.sk_done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; q4_enq_exl3_fwht_q8 (B=8 batched 1/2/3-suh FWHT128 -> Q4_ACT_EXL3_PREQ):
;   rdi=x_f32, rsi=suh0, rdx=suh1, rcx=suh2, r8d=K (2048/4096), r9d=n_suh (1..3), r10d=barrier
q4_enq_exl3_fwht_q8:
    push rbx
    push r12
    push r13
    mov r12d,r9d                        ; n_suh (save before q4_ka_alloc clobbers r9!)
    mov r13d,r10d                       ; barrier
    call q4_ka_alloc
    mov rbx,r9
    mov [rbx+0x00],rdi                  ; x_f32
    mov [rbx+0x08],rsi                  ; suh0
    mov [rbx+0x10],rdx                  ; suh1
    mov [rbx+0x18],rcx                  ; suh2
    mov rax,[q4_state_va]
    add rax,Q4_ACT_EXL3_PREQ
    mov [rbx+0x20],rax                  ; out_q8 (+0x20000 = out_amax)
    mov [rbx+0x28],r8d                  ; K
    mov eax,r8d
    shr eax,7                           ; kb_cnt = K / 128 (16 or 32)
    bsf ecx,eax                         ; kb_shift (4 or 5)
    mov [rbx+0x2C],ecx
    dec eax                             ; kb_mask (15 or 31)
    mov [rbx+0x30],eax
    mov dword [rbx+0x34],8              ; n_tok = 8
    mov qword [rbx+0x38],0
    mov edx,r8d
    shr edx,7                           ; kb_cnt
    imul edx,r12d                       ; num_wg = n_suh * (K / 128)
    mov edi,Q4_KID_EXL3_FWHT_Q8_B8
    mov ecx,256
    mov r8d,r13d                        ; barrier
    call q4_dispatch_b
    pop r13
    pop r12
    pop rbx
    ret

; q4_enq_exl3_k4_preq_split / k6_preq_split (B=8 explicit Split-K using pre-quantized x_q8 + x_amax):
;   rdi=partials_ptr, rsi=trellis, rdx=x_amax, rcx=svh, r8=x_q8,
;   r9d=N, eax=K, r10d=split_k, r11d=barrier
q4_enq_exl3_k6_preq_split:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K6_B8_PREQ
    jmp q4_enq_exl3_split_common
q4_enq_exl3_k4_preq_split:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K4_B8_PREQ
    jmp q4_enq_exl3_split_common

; q4_enq_exl3_k4_split / k6_split (B=8 explicit Split-K with barrier control):
;   rdi=partials_ptr, rsi=trellis, rdx=suh, rcx=svh, r8=x_f32,
;   r9d=N, eax=K, r10d=split_k, r11d=barrier
q4_enq_exl3_k6_split:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K6_B8
    jmp q4_enq_exl3_split_common
q4_enq_exl3_k4_split:
    mov dword [q4_exl3_dslot],Q4_KID_EXL3_I8_K4_B8
q4_enq_exl3_split_common:
    push rbx
    push r12
    push r13
    mov r12d,r11d                       ; barrier
    mov r13d,r9d                        ; N (save before q4_ka_alloc clobbers r9!)
    call q4_ka_alloc
    mov rbx,r9
    mov [rbx+0x00],rdi                  ; partials
    mov [rbx+0x08],rsi                  ; trellis
    mov [rbx+0x10],r8                   ; x_f32
    mov [rbx+0x18],rcx                  ; svh
    mov [rbx+0x20],r13d                 ; N
    mov [rbx+0x24],eax                  ; K
    mov ecx,r13d
    shl ecx,2                           ; default y_stride = N * 4
    cmp r10d,64
    jbe .sk_norm
    mov ecx,r10d                        ; r10d > 64 -> custom y_stride with split_k = 1 direct!
    mov r10d,1
.sk_norm:
    mov [rbx+0x28],ecx                  ; y_stride
    mov dword [rbx+0x2C],8              ; n_tok = 8
    shl ecx,3                           ; 8 * N * 4
    cmp r10d,1
    jne .sk_has_stride
    xor ecx,ecx                         ; split_out_stride = 0 when split_k == 1
.sk_has_stride:
    mov [rbx+0x3C],ecx                  ; split_out_stride
    mov [rbx+0x40],rdx                  ; suh
    mov ecx,r13d
    shr ecx,7                           ; n_blocks
    bsf edx,ecx                         ; nb_shift
    dec ecx                             ; nb_mask
    mov [rbx+0x30],ecx
    mov [rbx+0x34],edx
    shr eax,7                           ; k_blocks
    xor edx,edx
    div r10d                            ; kb_per_split
    mov [rbx+0x38],eax
    mov edx,r13d
    shr edx,7                           ; N / 128
    imul edx,r10d                       ; num_wg = (N / 128) * split_k
    mov edi,[q4_exl3_dslot]
    mov ecx,256
    mov r8d,r12d                        ; barrier
    call q4_dispatch_b
    pop r13
    pop r12
    pop rbx
    ret

; q4_enq_exl3_red_split (B=8):
;   rdi=out_f32, rsi=partials_ptr, edx=N, ecx=y_stride, r8d=split_k, r9d=barrier
q4_enq_exl3_red_split:
    push r12
    mov r12d,r9d                        ; barrier
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx                   ; N
    mov [r9+0x14],ecx                   ; y_stride
    mov [r9+0x18],r8d                   ; split_k
    mov eax,edx
    shr eax,9                           ; N / 512
    bsf eax,eax                         ; blk_shift
    mov [r9+0x1C],eax
    shr edx,6                           ; num_wg = 8 * (N / 512) = N >> 6
    mov edi,Q4_KID_REDUCE_SPLIT_K
    mov ecx,128
    mov r8d,r12d                        ; barrier
    call q4_dispatch_b
    pop r12
    ret

; ----------------------------------------------------------------------------
; q4_run_lm_head_exl3(edi = n_tok in 1..8)
;   Stage 1: 2-bit head_screen (135.1 MB) -> ACT_ARGMAX_VAL/IDX
;   Stage 2: k_head_pick_toph (top-128 candidate rows/tok -> ACT_HEAD_CAND_ROWS)
;   Stage 3: k_head_verify_rows_q4_0_b8 (exact Q4_0 verify -> Q4_SLOT_HOST_ARGMAX)
; ----------------------------------------------------------------------------
q4_run_lm_head_exl3:
    push rbx
    push r12
    mov r12d,edi                        ; n_tok
    mov rbx,[q4_state_va]

    ; Stage 1: 2-bit head_screen over ACT_CUR_Q8
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_w2bit_va]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    Q4_ENQ Q4_KID_HEAD_SCREEN_2BIT, 1940, 128, 1
%ifdef PROFILE_VERIFY
    Q4_PROF_TS 483
%endif

    ; Stage 2: Pick global top-128 candidate rows per token -> ACT_HEAD_CAND_ROWS
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HEAD_CANDS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_HEAD_CAND_ROWS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],32
    mov edi,Q4_KID_HEAD_PICK_TOPH
    mov edx,r12d                        ; num_wg = n_tok
    mov ecx,64
    mov r8d,1
    call q4_dispatch_b
%ifdef PROFILE_VERIFY
    Q4_PROF_TS 484
%endif

    ; Stage 3: Exact Q4_0 candidate-row verify on top-32 rows -> Q4_SLOT_HOST_ARGMAX
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_ARGMAX
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_HEAD_CAND_ROWS]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],32
    mov dword [r9+0x2C],2560
    mov edi,Q4_KID_HEAD_VERIFY_Q4_0_B8
    mov edx,r12d                        ; num_wg = n_tok
    mov ecx,64
    mov r8d,1
    call q4_dispatch_b
%ifdef PROFILE_VERIFY
    Q4_PROF_TS 485
%endif

    pop r12
    pop rbx
    ret

; --- Non-EXL3 Trunk GEMV / Quant Helpers (B=1 & B=8) ---
q4_run_quant_q8_1:
    mov r8d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx
    shr edx,5
    mov edi,Q4_KID_QUANT_Q8_1
    mov ecx,32
    jmp q4_dispatch_b

q4_run_gemv_q8:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov edx,ecx
    shr edx,1                           ; 2 rows/wave32
    mov edi,Q4_KID_GEMV_Q8
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

q4_run_gemv_f32:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov qword [r9+0x20],0
    mov edx,ecx
    mov edi,Q4_KID_GEMV_F32
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

q4_run_gemv_bf16:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov qword [r9+0x20],0
    mov edx,ecx
    mov edi,Q4_KID_GEMV_BF16
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

q4_run_gemv_f32_b8:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov edx,ecx
    mov edi,Q4_KID_GEMV_F32_B8
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

q4_run_gemv_bf16_b8:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov edx,ecx
    cmp r8d,1024
    jb .slow
    test r8d,1023
    jnz .slow
    mov edi,Q4_KID_GEMV_BF16_B8_FAST
    mov ecx,128
    mov r8d,r11d
    jmp q4_dispatch_b
.slow:
    mov edi,Q4_KID_GEMV_BF16_B8
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

q4_run_gemv_q8_b8:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov edx,ecx
    cmp r8d,8192
    je .k8192
    cmp r8d,256
    je .k256
    cmp r8d,2048
    jb .slow
    mov edi,Q4_KID_GEMV_Q8_B8_FAST
    mov ecx,64
    mov r8d,r11d
    jmp q4_dispatch_b
.k8192:
    mov edi,Q4_KID_GEMV_Q8_B8_K8192
    mov ecx,256
    mov r8d,r11d
    jmp q4_dispatch_b
.k256:
    test edx,3
    jnz .slow
    shr edx,2
    mov edi,Q4_KID_GEMV_Q8_B8_K256
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b
.slow:
    mov edi,Q4_KID_GEMV_Q8_B8
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; --- Hyper-Connections Pre-Mix Helpers (B=1 and B=8) ---
q4_run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[q4_state_va]

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 1

    lea rdi,[rbx+Q4_ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call q4_run_gemv_q8

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    Q4_ENQ Q4_KID_SCALE_SILU, 1, 256, 1

    lea rdi,[rbx+Q4_ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+Q4_ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call q4_run_gemv_q8

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_HC_PRE_MIX, (Q4_N_EMBD / 256), 256, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

q4_run_hc_mix_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[q4_state_va]

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_NORM, 32, 256, 1
    jmp q4_hc_b8_body

q4_run_hc_mix_b8_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[q4_state_va]

q4_hc_b8_body:
    lea rdi,[rbx+Q4_ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call q4_run_gemv_q8_b8

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_UP_MIX_B8, 64, 1024, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 5. q4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id (B=1 prefill)
;    Captures DFlash2 target taps at layers 20, 24, 28, 32, 36 into DF_ST_TAPS_CTX!
; ============================================================================
q4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
    mov rbx,[q4_state_va]

    mov edi,r12d
    mov rsi,[q4_arena_cpu]
    add rsi,Q4_SLOT_HOST_EMB
    call q4_embed_token

    lea rdi,[q4_tok_hist]
    mov esi,r13d
    mov rdx,[q4_arena_cpu]
    add rdx,Q4_SLOT_HOST_PLE
    call q4_ple_lookup

    sfence
    call amd_hdp_flush

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    Q4_ENQ Q4_KID_INIT_HC, (Q4_N_EMBD / 256), 256, 1

    xor r14d,r14d
    lea r15,[q4_layers]

.layer_lp:
    cmp r14d,1
    jne .skip_ple

    lea rdi,[rbx+Q4_ACT_PLE_KEY]
    mov rsi,[q4_ple_key]
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_bf16

    lea rdi,[rbx+Q4_ACT_PLE_VAL]
    mov rsi,[q4_ple_val]
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_bf16

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 0

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_PLE_VAL]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_PLE_GATE, 4, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[q4_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[q4_ple_conv]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_PLE_CONV_ADD, (Q4_HC_DIM / 256), 256, 1

.skip_ple:
    mov rdi,[r15+Exl3Layer.hc_attn_norm]
    mov rsi,[r15+Exl3Layer.hc_attn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_attn_up]
    mov ecx,260
    call q4_run_hc_mix

    ; --- DFlash2 Tap Capture at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .pf_no_tap
    test eax,3
    jnz .pf_no_tap
    shr eax,2
    shl rax,13                          ; tap_idx * 8192 B
    mov ecx,r13d
    and ecx,7
    imul rcx,rcx,40960                  ; (pos & 7) * 40960 B
    add rcx,rax
    add rcx,[df_state_va]
    add rcx,DF_ST_TAPS_CTX
    call q4_ka_alloc
    mov [r9+0x00],rcx
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    Q4_ENQ Q4_KID_COPY_F32, (Q4_N_EMBD / 1024), 256, 1
.pf_no_tap:

    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet (B=1, EXL3-INT8 K=4) ===
    lea rdi,[rbx+Q4_ACT_QKVZ]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,49152
    mov r11d,1
    call q4_run_exl3_dense_k4

    lea rdi,[rbx+Q4_ACT_QKVZ+32768]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,4096
    mov eax,Q4_N_EMBD
    mov r10d,49152
    mov r11d,1
    call q4_run_exl3_dense_k4

    lea rdi,[rbx+Q4_ACT_BA]
    mov rsi,[r15+Exl3Layer.mix_aux0]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q8

    mov eax,[r15+Exl3Layer.state_idx]
    imul rax,rax,0x18000
    mov r8,[q4_conv_cur]
    add r8,rax
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_CONV4_SILU, (Q4_SSM_CONV_DIM / 256), 256, 1

    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,21
    mov r8,[q4_gdn_cur]
    add r8,rax
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_GDN_OUT]        ; F32 output!
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx
    mov rdx,[r15+Exl3Layer.mix_aux4]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_DELTA128_F32, 32, 128, 1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+Q4_ACT_GDN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_SSM_VAL_DIM
    mov r10d,8192
    mov r11d,1
    call q4_run_exl3_dense_k4
    jmp .after_mixer

.do_full_attn:
    ; QSA: q_proj K=4, k_proj/v_proj/o_proj K=6
    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    mov rdx,[r15+Exl3Layer.mix_q_suh]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,32768
    mov r11d,1
    call q4_run_exl3_dense_k4

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call q4_run_exl3_dense_k6

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    mov rsi,[r15+Exl3Layer.mix_v_trellis]
    mov rdx,[r15+Exl3Layer.mix_v_suh]
    mov rcx,[r15+Exl3Layer.mix_v_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call q4_run_exl3_dense_k6

    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
    push r8
    push r10
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_V]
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
    Q4_ENQ Q4_KID_QK_NORM_ROPE, 18, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_GQA_GATE, 16, 32, 1
    add rsp,16

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    mov rdx,[r15+Exl3Layer.mix_o_suh]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+Q4_ACT_ATTN_OUT]
    mov r9d,Q4_N_EMBD
    mov eax,4096
    mov r10d,8192
    mov r11d,1
    call q4_run_exl3_dense_k6

.after_mixer:
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    Q4_ENQ Q4_KID_HC_COMBINE, (Q4_HC_DIM / 256), 256, 1

    mov rdi,[r15+Exl3Layer.hc_ffn_norm]
    mov rsi,[r15+Exl3Layer.hc_ffn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_ffn_up]
    mov ecx,260
    call q4_run_hc_mix

    ; Router (BF16) + Shared Expert Gate (F32)
    lea rdi,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_bf16

    lea rdi,[rbx+Q4_ACT_SHEXP_GATE]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_f32

    ; Shared Expert gate & up (EXL3-INT8 K=4)
    lea rdi,[rbx+Q4_ACT_SHEXP_G]
    mov rsi,[r15+Exl3Layer.shexp_g_trellis]
    mov rdx,[r15+Exl3Layer.shexp_g_suh]
    mov rcx,[r15+Exl3Layer.shexp_g_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call q4_run_exl3_dense_k4

    lea rdi,[rbx+Q4_ACT_SHEXP_U]
    mov rsi,[r15+Exl3Layer.shexp_u_trellis]
    mov rdx,[r15+Exl3Layer.shexp_u_suh]
    mov rcx,[r15+Exl3Layer.shexp_u_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,2048
    mov r11d,1
    call q4_run_exl3_dense_k4

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_SWIGLU, (Q4_N_FF_SHEXP / 256), 256, 1

    ; Shared Expert down (EXL3-INT8 K=4 [512 -> 2048])
    lea rdi,[rbx+Q4_ACT_SHEXP_OUT]
    mov rsi,[r15+Exl3Layer.shexp_d_trellis]
    mov rdx,[r15+Exl3Layer.shexp_d_suh]
    mov rcx,[r15+Exl3Layer.shexp_d_svh]
    lea r8,[rbx+Q4_ACT_SHEXP_G]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_N_FF_SHEXP
    mov r10d,8192
    mov r11d,1
    call q4_run_exl3_dense_k4

    ; MoE Router top-8 + B=1 dedup -> ACT_UNIQ_*
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    Q4_ENQ Q4_KID_MOE_ROUTER, 1, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_MOE_DEDUP_B1, 1, 32, 1

    ; EXL3-INT8 MoE Gate+Up+SwiGLU (K=4)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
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
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x38],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x40],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x48],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x50],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x58],eax
    mov dword [r9+0x5C],Q4_N_EMBD
    Q4_ENQ Q4_KID_EXL3_I8_MOE_GU_K4_B8, (64 * 4), 256, 1

    ; EXL3-INT8 MoE Down-Reduce (K=4, n_tok=1, Split-U S=8 -> 128 WGs!)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_d_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_d_suh]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_d_svh]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x38],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x40],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],1
    mov dword [r9+0x50],8               ; split_u = 8
    Q4_ENQ Q4_KID_EXL3_I8_MOE_DN_K4_B8, (16 * 8), 256, 1

    ; Reduce Split-U partials -> ACT_MOE_OUT (n_tok=1)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],8
    mov dword [r9+0x14],1
    Q4_ENQ Q4_KID_REDUCE_SPLIT_U, 2, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_COMBINE, (Q4_HC_DIM / 256), 256, 1

    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_lp

    mov rdi,[q4_out_hc_norm]
    mov rsi,[q4_out_hc_down]
    mov rdx,[q4_out_hc_up]
    mov ecx,256
    call q4_run_hc_mix

    mov edi,1
    call q4_run_lm_head_exl3
    call q4_flush_ring

    mov rax,[q4_arena_cpu]
    mov eax,[rax+Q4_SLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


; q4_b8_emb_worker(edi = t in 0..7, esi = n_workers, rdx = &{u64 toks_ptr, u32 base_pos})
q4_b8_emb_worker:
    push rbx
    push r12
    push r13
    mov r12d,edi                        ; t
    mov r13,[rdx+0]                     ; toks_ptr
    mov ebx,[rdx+8]                     ; base_pos

    mov edi,[r13+r12*4]
    mov rsi,r12
    shl rsi,13
    add rsi,[q4_arena_cpu]
    add rsi,Q4_SLOT_HOST_EMB
    call q4_embed_token

    lea rdi,[q4_tok_hist]
    lea esi,[ebx+r12d]
    mov rdx,r12
    shl rdx,13
    add rdx,[q4_arena_cpu]
    add rdx,Q4_SLOT_HOST_PLE
    call q4_ple_lookup

    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 6. q4_verify_b8(rdi = &toks[8], esi = base_pos) + Pre-Baked 9-Slot IB +
;    Async Sparse GDN Replay
; ============================================================================
q4_verify_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi
    mov r13d,esi
    mov rbx,[q4_state_va]

%ifdef PROFILE_VERIFY
    mov dx,[timer_port]
    in eax,dx
    mov [q4_prof_t0],eax
%endif

    cmp dword [smp_online_cnt],8
    jb .b8_emb_serial
    sub rsp,16
    mov [rsp+0],r12
    mov [rsp+8],r13d
    lea rdi,[q4_b8_emb_worker]
    mov rsi,rsp
    mov edx,8
    call smp_dispatch
    add rsp,16
    jmp .b8_emb_done

.b8_emb_serial:
    xor r14d,r14d
.b8_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13
    add rsi,[q4_arena_cpu]
    add rsi,Q4_SLOT_HOST_EMB
    call q4_embed_token

    lea rdi,[q4_tok_hist]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,[q4_arena_cpu]
    add rdx,Q4_SLOT_HOST_PLE
    call q4_ple_lookup

    inc r14d
    cmp r14d,8
    jb .b8_emb
.b8_emb_done:

%ifdef PROFILE_VERIFY
    mov eax,[q4_prof_t0]
    call q4_pm_sample
    mov [q4_prof_host_ticks],ecx
    mov [q4_prof_t0],eax
%endif

    ; Allocate 8 candidate checkpoint slots in the 9-slot ring (100% PIC!)
    mov ecx,[q4_cur_slot]
    xor r8d,r8d
    lea r9,[q4_b8_slots]
    lea r10,[q4_b8_bases]
.init_slots_b8:
    inc ecx
    cmp ecx,Q4_ST_N_SLOTS
    jb .sl_ok_b8
    xor ecx,ecx
.sl_ok_b8:
    mov [r9+r8*4],ecx
    mov rax,rcx
    shl rax,26
    add rax,rbx
    mov [r10+r8*8],rax
    inc r8d
    cmp r8d,8
    jb .init_slots_b8

%if Q4_USE_PREBAKED_IB
    ; Patch 20 pos/seq_len dwords in pre-baked KA[cur_slot] + emit ONE PACKET3_INDIRECT_BUFFER!
    mov eax,[q4_cur_slot]
    shl rax,7                           ; slot * 16 * 8 = slot * 128 bytes
    lea r8,[q4_ib_pos_ptrs]
    add r8,rax
    lea r9,[q4_ib_seq_ptrs]
    add r9,rax
    lea edx,[r13d+1]
    xor ecx,ecx
.patch_pos_lp:
    mov r10,[r8+rcx*8]
    mov [r10],r13d
    mov r10,[r9+rcx*8]
    mov [r10],edx
    inc ecx
    cmp ecx,10
    jb .patch_pos_lp

    sfence
    call amd_hdp_flush

    mov eax,[q4_cur_slot]
    lea r8,[q4_ib_dw_cnt]
    mov ecx,[r8+rax*4]                  ; ib_dw_cnt
    or ecx,0x00800000                   ; | INDIRECT_BUFFER_VALID (1 << 23)
    imul rax,rax,Q4_IB_SLOT_STRIDE
    add rax,Q4_VRAM_IB_OFF
    mov rdx,M2_VA_BASE
    add rax,rdx                         ; ib_va

    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0023F00     ; PACKET3(PACKET3_INDIRECT_BUFFER, 2)
    mov [rdi+1*4], eax                  ; ib_va_lo
    shr rax,32
    mov [rdi+2*4], eax                  ; ib_va_hi
    mov [rdi+3*4], ecx                  ; ib_dw_cnt | (1 << 23)
    mov rsi,rdi
    mov ecx,4
    call q4_ring_put

    mov dword [q4_queued_disps],1
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0
    call q4_flush_ring
%ifdef PROFILE_VERIFY
    mov eax,[q4_prof_t0]
    call q4_pm_sample
    mov [q4_prof_gpu_ticks],ecx
    inc dword [q4_prof_cnt]
    cmp dword [q4_prof_cnt],5
    jne .no_prof_dump
    call q4_prof_dump_report
.no_prof_dump:
%endif
%else
    sfence
    call amd_hdp_flush
    call q4_verify_b8_body
    call q4_flush_ring
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; q4_verify_b8_body(rbx = q4_state_va, r13d = base_pos)
; Emits all ~1,220 EXL3-INT8 B=8 verify dispatches (used by q4_bake_verify_ibs)
; ----------------------------------------------------------------------------
q4_verify_b8_body:
    push r14
    push r15

%ifdef PROFILE_VERIFY
    Q4_PROF_TS 0
%endif

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    Q4_ENQ Q4_KID_INIT_HC, (8 * Q4_N_EMBD / 256), 256, 1

%ifdef PROFILE_VERIFY
    Q4_PROF_TS 1
%endif

    xor r14d,r14d
    lea r15,[q4_layers]

.b8_layer_lp:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 0
%endif
    cmp r14d,1
    jne .b8_skip_ple

    ; Layer 1 PLE: stage 64 KiB host PLE -> VRAM ACT_PLE_EMB
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_PLE
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(8 * Q4_N_EMBD)
    Q4_ENQ Q4_KID_COPY_F32, ((8 * Q4_N_EMBD) / 1024), 256, 1

    lea rdi,[rbx+Q4_ACT_PLE_KEY]
    mov rsi,[q4_ple_key]
    lea rdx,[rbx+Q4_ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call q4_run_gemv_bf16_b8

    lea rdi,[rbx+Q4_ACT_PLE_VAL]
    mov rsi,[q4_ple_val]
    lea rdx,[rbx+Q4_ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call q4_run_gemv_bf16_b8

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 32, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 32, 256, 0

%assign _t 0
%rep 8
    call q4_ka_alloc
    lea rdx,[rbx + Q4_ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx + Q4_ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx + Q4_ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx + Q4_ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        Q4_ENQ Q4_KID_PLE_GATE, 4, 256, 1
    %else
        Q4_ENQ Q4_KID_PLE_GATE, 4, 256, 0
    %endif
%assign _t (_t + 1)
%endrep

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 32, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[q4_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[q4_ple_conv]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    lea r10,[q4_b8_bases]
%assign _t 0
%rep 8
    mov rdx,[r10 + _t*8]
    add rdx,Q4_ST_PLE_CONV
    mov [r9 + 0x30 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    Q4_ENQ Q4_KID_PLE_CONV_ADD_B8, (Q4_HC_DIM / 256), 256, 1

.b8_skip_ple:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 1
%endif
    mov rdi,[r15+Exl3Layer.hc_attn_norm]
    mov rsi,[r15+Exl3Layer.hc_attn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b8_pre_attn_fused
    call q4_run_hc_mix_b8
    jmp .b8_pre_attn_done
.b8_pre_attn_fused:
    call q4_run_hc_mix_b8_after_norm
.b8_pre_attn_done:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 2
%endif

    ; --- DFlash2 Tap Capture for ALL 8 tokens at layers 20, 24, 28, 32, 36 ---
    mov r11d,1                          ; default: mixer needs barrier=1 after HC_UP_MIX_B8
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .b8_no_tap
    test eax,3
    jnz .b8_no_tap
    shr eax,2
    shl rax,13
    add rax,[df_state_va]
    add rax,DF_ST_TAPS_CTX
    push rax
%assign _t 0
%rep 8
    call q4_ka_alloc
    mov rdx,[rsp]
    add rdx,(_t * 40960)
    mov [r9+0x00],rdx
    lea rdx,[rbx + Q4_ACT_CUR + _t*8192]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    %if _t == 0
        Q4_ENQ Q4_KID_COPY_F32, (Q4_N_EMBD / 1024), 256, 1
    %else
        Q4_ENQ Q4_KID_COPY_F32, (Q4_N_EMBD / 1024), 256, 0
    %endif
%assign _t (_t + 1)
%endrep
    pop rax
    xor r11d,r11d                       ; COPY_F32 t=0 already issued barrier=1 -> overlap mixer with taps!
.b8_no_tap:

    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .b8_full_attn

    ; === Gated DeltaNet (B=8, Pre-Quantized EXL3-INT8 K=4, batched FWHT128 + overlapped qkv + z + ba!) ===
    lea rdi,[rbx+Q4_ACT_CUR]
    mov rsi,[r15+Exl3Layer.mix_q_suh]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    xor ecx,ecx
    mov r8d,Q4_N_EMBD
    mov r9d,2
    mov r10d,r11d                       ; barrier=1 (normal) or 0 (overlapped with tap capture!)
    call q4_enq_exl3_fwht_q8

    ; ssm_beta_alpha -> overlaps with batched FWHT128!
    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,11                          ; state_idx * 2048 B
    lea rdi,[rbx+Q4_ACT_GDN_BA_SAVE]
    add rdi,rax
    mov rsi,[r15+Exl3Layer.mix_aux0]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                         ; barrier=0 (overlaps with fwht_q8!)
    mov eax,256
    mov r10d,2560
    call q4_run_gemv_q8_b8

    ; High-occupancy Split-K (256 WGs total: qkv split_k=2 + z split_k=4) with Pre-Quantized K=4!
    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,2
    mov r11d,1
    call q4_enq_exl3_k4_preq_split

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS+0x80000]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000+512]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ+16384]
    mov r9d,4096
    mov eax,Q4_N_EMBD
    mov r10d,4
    xor r11d,r11d                       ; barrier=0 (overlaps with qkv!)
    call q4_enq_exl3_k4_preq_split

    lea rdi,[rbx+Q4_ACT_QKVZ]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov edx,8192
    mov ecx,49152
    mov r8d,2
    mov r9d,1
    call q4_enq_exl3_red_split

    lea rdi,[rbx+Q4_ACT_QKVZ+32768]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS+0x80000]
    mov edx,4096
    mov ecx,49152
    mov r8d,4
    xor r9d,r9d                         ; barrier=0 (overlaps with qkv reduce!)
    call q4_enq_exl3_red_split

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 3
%endif

    ; conv4_silu_b8 -> writes directly to per-layer Q4_ACT_GDN_QKV_SAVE!
    mov eax,[r15+Exl3Layer.state_idx]
    mov rcx,rax
    shl rcx,18                          ; state_idx * 256 KiB
    imul rax,rax,0x18000
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_GDN_QKV_SAVE]
    add rdx,rcx
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[q4_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.mix_aux1]
    mov [r9+0x18],rdx
    lea r10,[q4_b8_bases]
%assign _t 0
%rep 8
    mov rdx,[r10 + _t*8]
    add rdx,Q4_ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    Q4_ENQ Q4_KID_CONV4_SILU_B8, (Q4_SSM_CONV_DIM / 256), 256, 1

    ; Sparse 2-checkpoint GDN (S_out[3] & S_out[7] only) + F32 Norm-Gate Epilogue!
    mov eax,[r15+Exl3Layer.state_idx]
    mov rcx,rax
    shl rax,21                          ; state_idx * 2 MiB
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_GDN_OUT]        ; F32 [8, 4096] output for k_gdn_norm_gate_f32!
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKV_CONV]       ; scratch qkv_out_base (+16384 written)
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ+32768]     ; z_base
    mov [r9+0x10],rdx
    mov rdx,rcx
    shl rdx,11                          ; state_idx * 2048 B
    add rdx,rbx
    add rdx,Q4_ACT_GDN_BA_SAVE
    mov [r9+0x18],rdx                   ; ba_base
    mov rdx,[q4_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx                   ; S_in
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx                   ; dt_bias
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx                   ; ssm_a
    mov rdx,[r15+Exl3Layer.mix_aux4]
    mov [r9+0x38],rdx                   ; ssm_norm
    mov rdx,rcx
    shl rdx,18                          ; state_idx * 256 KiB
    add rdx,rbx
    add rdx,Q4_ACT_GDN_QKV_SAVE
    mov [r9+0x40],rdx                   ; qkv_in_base (read-only per-layer saved!)
    mov dword [r9+0x48],8               ; n_tok = 8
    mov dword [r9+0x4C],0
    lea r10,[q4_b8_bases]
    mov rdx,[r10 + 3*8]
    add rdx,rax
    mov [r9+0x58],rdx                   ; S_out_3 (checkpoint at t==3)
    mov rdx,[r10 + 7*8]
    add rdx,rax
    mov [r9+0x78],rdx                   ; S_out_last (checkpoint at t==7)
    Q4_ENQ Q4_KID_DELTA128_B8_SPARSE, 256, 32, 1
    Q4_ENQ Q4_KID_GDN_NORM_GATE_F32, 256, 32, 1

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 4
%endif

    ; out_proj: Pre-Quantized EXL3-INT8 K=4 [4096 -> 2048], split_k=16 -> ACT_MOE_PARTIALS
    lea rdi,[rbx+Q4_ACT_GDN_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_suh]
    xor edx,edx
    xor ecx,ecx
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov r10d,1
    call q4_enq_exl3_fwht_q8

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_SSM_VAL_DIM
    mov r10d,16
    mov r11d,1
    call q4_enq_exl3_k4_preq_split
    jmp .b8_after_mixer

.b8_full_attn:
    ; QSA: batched 3-suh FWHT128 -> Pre-Quantized q_proj K=4, k_proj & v_proj K=6 (ALL 3 overlapped!)
    lea rdi,[rbx+Q4_ACT_CUR]
    mov rsi,[r15+Exl3Layer.mix_q_suh]
    mov rdx,[r15+Exl3Layer.mix_k_suh]
    mov rcx,[r15+Exl3Layer.mix_v_suh]
    mov r8d,Q4_N_EMBD
    mov r9d,3
    mov r10d,r11d
    call q4_enq_exl3_fwht_q8

    ; q_proj: split_k=2 (128 WGs), k/v: split_k=16 (64 WGs each) -> 256 WGs overlapped!
    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_q_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000]
    mov rcx,[r15+Exl3Layer.mix_q_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ]
    mov r9d,8192
    mov eax,Q4_N_EMBD
    mov r10d,2
    mov r11d,1
    call q4_enq_exl3_k4_preq_split

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS+0x80000]
    mov rsi,[r15+Exl3Layer.mix_k_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000+512]
    mov rcx,[r15+Exl3Layer.mix_k_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ+16384]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d
    call q4_enq_exl3_k6_preq_split

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS+0xC0000]
    mov rsi,[r15+Exl3Layer.mix_v_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000+1024]
    mov rcx,[r15+Exl3Layer.mix_v_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ+32768]
    mov r9d,512
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d
    call q4_enq_exl3_k6_preq_split

    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov edx,8192
    mov ecx,32768
    mov r8d,2
    mov r9d,1
    call q4_enq_exl3_red_split

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS+0x80000]
    mov edx,512
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d
    call q4_enq_exl3_red_split

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS+0xC0000]
    mov edx,512
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d
    call q4_enq_exl3_red_split

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 3
%endif

    mov eax,[r15+Exl3Layer.state_idx]
    shl rax,22
    lea r10,[rbx+Q4_ST_KV_K]
    add r10,rax
    lea r11,[rbx+Q4_ST_KV_V]
    add r11,rax
    push r10
    push r11
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_V]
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
    cmp dword [q4_ib_rec_mode],0
    je .b8_no_rec_pos
    mov eax,[q4_ib_rec_slot]
    shl rax,4
    mov ecx,[q4_ib_patch_idx]
    add rax,rcx
    lea rdx,[r9+0x48]
    lea r8,[q4_ib_pos_ptrs]
    mov [r8+rax*8],rdx
.b8_no_rec_pos:
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    Q4_ENQ Q4_KID_QK_NORM_ROPE, (8 * 32), 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    cmp dword [q4_ib_rec_mode],0
    je .b8_no_rec_seq
    mov eax,[q4_ib_rec_slot]
    shl rax,4
    mov ecx,[q4_ib_patch_idx]
    inc dword [q4_ib_patch_idx]
    add rax,rcx
    lea rdx,[r9+0x28]
    lea r8,[q4_ib_seq_ptrs]
    mov [r8+rax*8],rdx
.b8_no_rec_seq:
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_GQA_GATE_FAST, (8 * 16), 32, 1
    add rsp,16

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 4
%endif

    ; o_proj: Pre-Quantized EXL3-INT8 K=6 [4096 -> 2048], split_k=16 -> ACT_MOE_PARTIALS
    lea rdi,[rbx+Q4_ACT_ATTN_OUT]
    mov rsi,[r15+Exl3Layer.mix_o_suh]
    xor edx,edx
    xor ecx,ecx
    mov r8d,4096
    mov r9d,1
    mov r10d,1
    call q4_enq_exl3_fwht_q8

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.mix_o_trellis]
    lea rdx,[rbx+Q4_ACT_EXL3_PREQ+0x20000]
    mov rcx,[r15+Exl3Layer.mix_o_svh]
    lea r8,[rbx+Q4_ACT_EXL3_PREQ]
    mov r9d,Q4_N_EMBD
    mov eax,4096
    mov r10d,16
    mov r11d,1
    call q4_enq_exl3_k6_preq_split

.b8_after_mixer:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 5
%endif
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Exl3Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_HC_COMB_NORM_RED16, 32, 256, 1

    mov rsi,[r15+Exl3Layer.hc_ffn_down_inject]
    mov rdx,[r15+Exl3Layer.hc_ffn_up]
    mov ecx,260
    call q4_run_hc_mix_b8_after_norm

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 6
%endif

    ; Wave 1: Router (BF16) + Shared Expert Gate (F32) + Shared Expert G/U (EXL3-INT8 K=4) ALL overlapped!
    lea rdi,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,1024
    mov r10d,8192
    call q4_run_gemv_bf16_b8

    lea rdi,[rbx+Q4_ACT_SHEXP_GATE]
    mov rsi,[r15+Exl3Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call q4_run_gemv_f32_b8

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov rsi,[r15+Exl3Layer.shexp_g_trellis]
    mov rdx,[r15+Exl3Layer.shexp_g_suh]
    mov rcx,[r15+Exl3Layer.shexp_g_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d                       ; overlaps with router + shexp_gate!
    call q4_enq_exl3_k4_split

    lea rdi,[rbx+Q4_ACT_MOE_PARTIALS+0x40000]
    mov rsi,[r15+Exl3Layer.shexp_u_trellis]
    mov rdx,[r15+Exl3Layer.shexp_u_suh]
    mov rcx,[r15+Exl3Layer.shexp_u_svh]
    lea r8,[rbx+Q4_ACT_CUR]
    mov r9d,Q4_N_FF_SHEXP
    mov eax,Q4_N_EMBD
    mov r10d,16
    xor r11d,r11d                       ; overlaps with router + shexp_gate + shexp_g!
    call q4_enq_exl3_k4_split

    ; Wave 2: Fused 1-WG MoE Router + Dedup B=8 overlapped with shexp_g & shexp_u Split-K reductions!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    Q4_ENQ Q4_KID_ROUTER_DEDUP_B8, 1, 256, 1

    lea rdi,[rbx+Q4_ACT_SHEXP_G]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS]
    mov edx,Q4_N_FF_SHEXP
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d                         ; overlaps with router_dedup!
    call q4_enq_exl3_red_split

    lea rdi,[rbx+Q4_ACT_SHEXP_U]
    lea rsi,[rbx+Q4_ACT_MOE_PARTIALS+0x40000]
    mov edx,Q4_N_FF_SHEXP
    mov ecx,2048
    mov r8d,16
    xor r9d,r9d                         ; overlaps with router_dedup + shexp_g reduce!
    call q4_enq_exl3_red_split

    ; Wave 2.5: 512-WG double-buffered MoE GU pre-FWHT128 overlapped with shexp SwiGLU!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_g_suh]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_u_suh]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PREQ]
    mov [r9+0x28],rdx
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_EXL3_MOE_FWHT_Q8_B8, 512, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(8 * Q4_N_FF_SHEXP)
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_SWIGLU, (8 * Q4_N_FF_SHEXP / 256), 256, 0

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 7
%endif

    ; Wave 3: Pre-Quantized EXL3-INT8 MoE Gate+Up+SwiGLU!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_g_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_u_trellis]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PREQ]
    mov [r9+0x18],rdx
    mov rdx,[r15+Exl3Layer.exp_g_svh]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov rdx,[r15+Exl3Layer.exp_u_svh]
    mov [r9+0x30],rdx
    mov qword [r9+0x38],0
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x40],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x48],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x50],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x58],eax
    mov dword [r9+0x5C],Q4_N_EMBD
    Q4_ENQ Q4_KID_EXL3_I8_MOE_GU_PREQ, (64 * 4), 256, 1

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 8
%endif

    ; Wave 4: shexp_down (split_k=1 direct -> ACT_SHEXP_OUT, 16 WGs) overlapped with EXL3 MoE Down-Reduce!
    lea rdi,[rbx+Q4_ACT_SHEXP_OUT]
    mov rsi,[r15+Exl3Layer.shexp_d_trellis]
    mov rdx,[r15+Exl3Layer.shexp_d_suh]
    mov rcx,[r15+Exl3Layer.shexp_d_svh]
    lea r8,[rbx+Q4_ACT_SHEXP_G]
    mov r9d,Q4_N_EMBD
    mov eax,Q4_N_FF_SHEXP
    mov r10d,1                          ; split_k = 1: direct write, zero reduce dispatch!
    mov r11d,1
    call q4_enq_exl3_k4_split

    ; EXL3-INT8 MoE Down-Reduce (K=4, n_tok=8, Split-U S=16 -> 256 WGs, overlaps with shexp_down!)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x00],rdx
    mov rdx,[r15+Exl3Layer.exp_d_trellis]
    mov [r9+0x08],rdx
    mov rdx,[r15+Exl3Layer.exp_d_suh]
    mov [r9+0x10],rdx
    mov rdx,[r15+Exl3Layer.exp_d_svh]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x38],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x40],rdx
    mov eax,[r15+Exl3Layer.stride_trellis]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],8
    mov dword [r9+0x50],16              ; split_u = 16 (256 WGs = 4 WGs/CU)
    Q4_ENQ Q4_KID_EXL3_I8_MOE_DN_K4_B8, (16 * 16), 256, 0

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 9
%endif

    ; Layer 0 uses HC_COMBINE (needs REDUCE_SPLIT_U); Layers 1..39 fuse 16-split reduction directly into HC_COMB_NORM_RED16!
    test r14d,r14d
    jnz .b8_post_ffn_fused

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],16
    mov dword [r9+0x14],8
    Q4_ENQ Q4_KID_REDUCE_SPLIT_U, 16, 256, 1

%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 10
%endif

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_COMBINE, (8 * Q4_HC_DIM / 256), 256, 1
    jmp .b8_layer_next

.b8_post_ffn_fused:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 10
%endif
    mov rax,[q4_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b8_next_norm_ok
    mov rax,[r15 + Exl3Layer_size + Exl3Layer.hc_attn_norm]
.b8_next_norm_ok:
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_PARTIALS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_HC_COMB_NORM_RED16, 32, 256, 1

.b8_layer_next:
%ifdef PROFILE_VERIFY
    Q4_PROF_LTS 11
%endif
    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b8_layer_lp

    mov rsi,[q4_out_hc_down]
    mov rdx,[q4_out_hc_up]
    mov ecx,256
    call q4_run_hc_mix_b8_after_norm

%ifdef PROFILE_VERIFY
    Q4_PROF_TS 482
%endif

    ; 2-bit head_screen + top-128 Q4_0 candidate verify for all 8 tokens!
    mov edi,8
    call q4_run_lm_head_exl3

    pop r15
    pop r14
    ret

; ----------------------------------------------------------------------------
; q4_bake_verify_ibs() - Pre-bake all 9 static Verify B=8 Indirect Buffers +
; 9 static Kernarg tables in VRAM (Q4_VRAM_IB_OFF, 512 KiB/slot) and record
; the 20 pos/seq_len patch pointers per slot!
; ----------------------------------------------------------------------------
q4_bake_verify_ibs:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov rbx,[q4_state_va]
    xor r12d,r12d                       ; slot = 0..8
.bake_lp:
    mov [q4_cur_slot],r12d
    mov [q4_ib_rec_slot],r12d
    mov dword [q4_ib_rec_mode],1
    mov dword [q4_ib_patch_idx],0
    mov dword [q4_ib_pm4_dw],0
    mov dword [q4_ib_ka_idx],0
    mov dword [q4_queued_disps],0
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0

    ; Set recurrent state pointers for cur_slot = r12d
    mov rax,r12
    shl rax,26
    add rax,rbx
    mov [q4_gdn_cur],rax
    lea rdx,[rax+Q4_ST_GDN_CONV]
    mov [q4_conv_cur],rdx
    lea rdx,[rax+Q4_ST_PLE_CONV]
    mov [q4_ple_cur],rdx

    ; Populate q4_b8_slots[0..7] & q4_b8_bases[0..7] for cur_slot = r12d
    mov ecx,r12d
    xor r8d,r8d
    lea r9,[q4_b8_slots]
    lea r10,[q4_b8_bases]
.bk_slots:
    inc ecx
    cmp ecx,Q4_ST_N_SLOTS
    jb .bk_sl_ok
    xor ecx,ecx
.bk_sl_ok:
    mov [r9+r8*4],ecx
    mov rax,rcx
    shl rax,26
    add rax,rbx
    mov [r10+r8*8],rax
    inc r8d
    cmp r8d,8
    jb .bk_slots

    ; Setup IB[slot] PM4 & KA VRAM pointers
    mov rax,r12
    imul rax,rax,Q4_IB_SLOT_STRIDE
    add rax,Q4_VRAM_IB_OFF
    mov rdx,[gpu_bar0]
    add rdx,rax
    mov [q4_ib_pm4_cpu],rdx
    lea rcx,[rdx+Q4_IB_KA_OFFSET]
    mov [q4_ib_ka_cpu],rcx
    mov rdx,M2_VA_BASE
    add rdx,rax
    add rdx,Q4_IB_KA_OFFSET
    mov [q4_ib_ka_va],rdx

    xor r13d,r13d                       ; base_pos = 0 (patched at runtime)
    call q4_verify_b8_body

    ; Pad IB[slot] up to multiple of 8 dwords with 1-dw TYPE-3 NOP (0xFFFF1000)
    mov eax,[q4_ib_pm4_dw]
    mov rdx,[q4_ib_pm4_cpu]
.pad8:
    test eax,7
    jz .pad_done
    mov dword [rdx+rax*4], 0xFFFF1000
    inc eax
    jmp .pad8
.pad_done:
    mov [q4_ib_pm4_dw],eax
    lea r8,[q4_ib_dw_cnt]
    mov [r8+r12*4],eax

    inc r12d
    cmp r12d,Q4_ST_N_SLOTS
    jb .bake_lp

    mov dword [q4_ib_rec_mode],0
    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0
    sfence
    call amd_hdp_flush

    say k_q4_ib_baked
    mov eax,[q4_ib_dw_cnt]
    push rax
    call q4_print_dec
    say k_q4_ib_dw_u
    pop rax
    shl rax,2
    add rax,1023
    shr rax,10
    call q4_print_dec
    say k_q4_ib_kib_u

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; q4_gdn_sparse_replay(edi = m in {0,1,2,4,5,6})
; Replays 1..3 tokens of k_delta128_b8_sparse across all 30 independent GDN
; layers (barrier=0 between layers, ~0.28 ms total, async with 64C CPU draft!)
; ----------------------------------------------------------------------------
q4_gdn_sparse_replay:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32                          ; [rsp+0]=S_in_base, [rsp+8]=S_out_base, [rsp+16]=qkv_tok_off, [rsp+24]=ba_tok_off

    mov eax,edi                         ; m
    lea r10,[q4_b8_bases]
    mov rdx,[r10+rax*8]
    mov [rsp+8],rdx                     ; S_out_base = q4_b8_bases[m]

    cmp eax,3
    ja .rep_from_3
    mov rdx,[q4_gdn_cur]
    mov [rsp+0],rdx                     ; S_in_base = pre-step q4_gdn_cur
    lea r12d,[eax+1]                    ; n_tok = m + 1 (1..3)
    mov qword [rsp+16],0
    mov qword [rsp+24],0
    jmp .rep_go
.rep_from_3:
    mov rdx,[r10+3*8]
    mov [rsp+0],rdx                     ; S_in_base = q4_b8_bases[3]
    lea r12d,[eax-3]                    ; n_tok = m - 3 (1..3)
    mov qword [rsp+16],(4 * 32768)
    mov qword [rsp+24],(4 * 256)

.rep_go:
    mov rbx,[q4_state_va]
    xor r13d,r13d                       ; first_gdn flag (0 = first -> barrier=1, else 0)
    xor r14d,r14d
    lea r15,[q4_layers]
.rep_lyr:
    cmp dword [r15+Exl3Layer.is_full_attn],0
    jne .rep_next

    mov eax,[r15+Exl3Layer.state_idx]
    mov rcx,rax
    shl rax,21                          ; state_idx * 2 MiB
    call q4_ka_alloc
    mov qword [r9+0x00],0
    mov qword [r9+0x08],0
    mov qword [r9+0x10],0
    mov rdx,rcx
    shl rdx,11                          ; state_idx * 2048 B
    add rdx,rbx
    add rdx,Q4_ACT_GDN_BA_SAVE
    add rdx,[rsp+24]
    mov [r9+0x18],rdx                   ; ba_base
    mov rdx,[rsp+0]
    add rdx,rax
    mov [r9+0x20],rdx                   ; S_in
    mov rdx,[r15+Exl3Layer.mix_aux2]
    mov [r9+0x28],rdx                   ; dt_bias
    mov rdx,[r15+Exl3Layer.mix_aux3]
    mov [r9+0x30],rdx                   ; ssm_a
    mov qword [r9+0x38],0
    mov rdx,rcx
    shl rdx,18                          ; state_idx * 256 KiB
    add rdx,rbx
    add rdx,Q4_ACT_GDN_QKV_SAVE
    add rdx,[rsp+16]
    mov [r9+0x40],rdx                   ; qkv_in_base
    mov [r9+0x48],r12d                  ; n_tok (1..3)
    mov dword [r9+0x4C],0
    mov rdx,[rsp+8]
    add rdx,rax
    mov [r9+0x78],rdx                   ; S_out_last

    mov r8d,1
    test r13d,r13d
    jz .rep_b_ok
    xor r8d,r8d                         ; barrier=0 across independent GDN layers!
.rep_b_ok:
    mov r13d,1
    mov edi,Q4_KID_DELTA128_B8_SPARSE
    mov edx,256
    mov ecx,32
    call q4_dispatch_b

.rep_next:
    add r15,Exl3Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .rep_lyr

    ; Async GPU kick when 64-core CPU drafter is active (~0.28 ms 100% hidden!)
    cmp dword [df_cpu_enabled],0
    je .rep_sync_wait
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0004600
    mov dword [rdi+1*4], 0x80000407     ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rdi+2*4], 0xC0065800
    mov dword [rdi+3*4], 0
    mov dword [rdi+4*4], 0xFFFFFFFF
    mov dword [rdi+5*4], 0x00FFFFFF
    mov dword [rdi+6*4], 0
    mov dword [rdi+7*4], 0
    mov dword [rdi+8*4], 10
    mov dword [rdi+9*4], 0x000101C0     ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB
    mov rsi,rdi
    mov ecx,10
    call q4_ring_submit
    jmp .rep_done
.rep_sync_wait:
    call q4_flush_ring
.rep_done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; 7. DFlash2 Engine: df_enq_lin_b8 (FP4 WMMA / Q8_0 GEMV), df_absorb_n, df_draft_b8
; ============================================================================

; df_enq_gemv_b8(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier)
df_enq_gemv_b8:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov eax,ecx
    shl eax,2
    mov [r9+0x20],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r9+0x24],eax
    mov edx,ecx                         ; num_wg = M
    mov edi,DF_KID_GEMV_Q8_B8
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; df_enq_wmma_fp4_b8(rdi=y_f32, rsi=W_fp4, rdx=x_f32, ecx=N, r8d=K, r9d=barrier)
df_enq_wmma_fp4_b8:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov dword [r9+0x20],8               ; B = 8
    mov eax,ecx
    shl eax,2
    mov [r9+0x24],eax                   ; y_stride = N * 4
    mov eax,r8d
    shl eax,2
    mov [r9+0x28],eax                   ; x_stride = K * 4
    mov dword [r9+0x2C],0               ; flags = 0 (FP32-in)
    mov edx,ecx
    shr edx,6                           ; num_wg = N / 64
    mov edi,DF_KID_WMMA_FP4_B8
    mov ecx,128
    mov r8d,r10d
    jmp q4_dispatch_b

; df_enq_lin_b8(rdi=y_f32, rsi=W, rdx=x_f32, r11=x_q8, ecx=N, r8d=K, r9d=barrier)
df_enq_lin_b8:
    cmp dword [df_quant_type],4
    je df_enq_wmma_fp4_b8
    mov rdx,r11
    jmp df_enq_gemv_b8

; df_absorb_n(edi = pos0, esi = n_toks in 1..8, edx = do_sync)
df_absorb_n:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdx                            ; [rsp] = do_sync

    mov r12d,edi                        ; pos0
    mov r13d,esi                        ; n_toks (1..8)
    mov rbx,[df_state_va]
    mov r14,[df_w_pa]                   ; host WB RAM ptr for header/layer table
    mov rbp,[df_weights_va]             ; GPU VA base of dflash2 weights

    ; 0. Quantize n_toks * 10240 floats -> DF_ST_TAPS_Q8 (only for Q8_0 weights; FP4 reads FP32 directly!)
    cmp dword [df_quant_type],4
    je .abs_skip_q8
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TAPS_CTX]
    mov [r9+0x08],rdx
    mov eax,r13d
    imul eax,eax,10240
    mov [r9+0x10],eax
    shr eax,5                           ; num_wg = n_toks * 320
    mov edx,eax
    mov edi,DF_KID_QUANT_Q8
    mov ecx,32
    mov r8d,1
    call q4_dispatch_b
.abs_skip_q8:

    ; 1. th = taps @ fc^T ([8, 10240] -> [8, 2048])
    lea rdi,[rbx+DF_ST_TH]
    mov rsi,[r14+0x40]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_TAPS_CTX]
    lea r11,[rbx+DF_ST_TAPS_Q8]
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call df_enq_lin_b8

    ; 2. thn = rmsnorm(th, hidden_norm) (+ optional Q8_1 for Q8_0 mode)
    call q4_ka_alloc
    lea rax,[rbx+DF_ST_THN]
    mov [r9+0x00],rax
    lea rax,[rbx+DF_ST_TH]
    mov [r9+0x08],rax
    mov rax,[r14+0x48]
    add rax,rbp
    mov [r9+0x10],rax
    xor eax,eax
    cmp dword [df_quant_type],4
    je .abs_no_thn_q8
    lea rax,[rbx+DF_ST_THN_Q8]
.abs_no_thn_q8:
    mov [r9+0x18],rax
    mov dword [r9+0x20],8
    mov dword [r9+0x24],Q4_RMS_EPS_F32
    Q4_ENQ DF_KID_RMSNORM, 8, 256, 1

    ; 3. 5 layers: K, V + k_norm + NeoX RoPE -> ring[pos0 .. pos0 + n_toks - 1]
    xor r15d,r15d
.abs_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14                         ; host RAM ptr to LayerTable[r15]
    push rax

    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_THN]
    lea r11,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_THN]
    lea r11,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call df_enq_lin_b8

    pop rax
    call q4_ka_alloc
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
    add rdx,rbp
    mov [r9+0x30],rdx
    mov [r9+0x38],r12d
    mov dword [r9+0x3C],1               ; mode = 1 (absorb)
    mov dword [r9+0x40],Q4_ROPE_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,r13d
    shl edx,1                           ; num_wg = n_toks * 2 (block_x = 128)
    mov edi,DF_KID_QK_ROPE
    mov ecx,128
    mov r8d,1
    call q4_dispatch_b

    inc r15d
    cmp r15d,5
    jl .abs_lyr

    pop rdx
    test edx,edx
    jz .no_sync
    call q4_flush_ring
.no_sync:

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df_stage_h(edi = anchor_tok)
; Stages [anchor_tok, MASK x 7] embeddings into BAR0 WC DF_ST_H before absorb+draft!
df_stage_h:
    push rbx
    mov [df_blk_toks+0],edi
    mov rsi,[df_state_cpu]
    add rsi,DF_ST_H
    call q4_embed_token

    mov ecx,1
    mov r8,[df_state_cpu]
    add r8,DF_ST_H
.cp_mask:
    mov rax,rcx
    shl rax,13
    lea rdi,[r8+rax]
    lea rsi,[df_mask_emb]
    push rcx
    mov ecx,(8192 / 8)
    rep movsq
    pop rcx
    inc ecx
    cmp ecx,8
    jb .cp_mask

    sfence
    call amd_hdp_flush
    pop rbx
    ret

; df_draft_b8(edi = anchor_tok, esi = ring_end)
; Assumes df_stage_h(anchor_tok) was already called (before optional fused df_absorb_n)!
; Replays pre-baked PACKET3_INDIRECT_BUFFER (5 modes: L<=64, 128, 256, 1024, >1024)
; with 15 dword patches (5x pos, 5x ring_begin, 5x ring_end), then runs CPU CandidateSelector.
; Writes df_blk_toks[0..7] = [anchor_tok, d0, d1, d2, d3, d4, d5, d6]!
df_draft_b8:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                        ; anchor_tok
    mov r13d,esi                        ; ring_end
    mov [df_blk_toks+0],r12d
    mov rbx,[df_state_va]
    mov r14,[df_w_pa]
    mov rbp,[df_weights_va]

    ; ring_begin = max(0, ring_end - 2048)
    mov eax,r13d
    sub eax,2048
    jns .rb_ok
    xor eax,eax
.rb_ok:
    mov r15d,eax                        ; r15d = ring_begin

%if Q4_USE_PREBAKED_IB
    ; Select pre-baked IB mode (0..4) from L_ctx = ring_end - ring_begin
    mov eax,r13d
    sub eax,r15d
    xor edx,edx                         ; mode 0: L_ctx <= 64
    cmp eax,64
    jbe .df_ib_mode_ok
    mov edx,1                           ; mode 1: L_ctx <= 128 (split_shift=2)
    cmp eax,128
    jbe .df_ib_mode_ok
    mov edx,2                           ; mode 2: L_ctx <= 256 (split_shift=3)
    cmp eax,256
    jbe .df_ib_mode_ok
    mov edx,3                           ; mode 3: L_ctx <= 1024 (split_shift=4)
    cmp eax,1024
    jbe .df_ib_mode_ok
    mov edx,4                           ; mode 4: L_ctx > 1024 (split_shift=5)
.df_ib_mode_ok:
    ; Patch 15 dwords in KA[mode]: 5x pos(ring_end), 5x ring_begin, 5x ring_end
    mov rax,rdx
    shl rax,6                           ; mode * 8 * 8 = mode * 64 bytes
    lea r8,[df_ib_pos_ptrs]
    add r8,rax
    lea r9,[df_ib_rb_ptrs]
    add r9,rax
    lea r11,[df_ib_re_ptrs]
    add r11,rax
    xor ecx,ecx
.df_patch_lp:
    mov r10,[r8+rcx*8]
    mov [r10],r13d
    mov r10,[r9+rcx*8]
    mov [r10],r15d
    mov r10,[r11+rcx*8]
    mov [r10],r13d
    inc ecx
    cmp ecx,5
    jb .df_patch_lp

    push rdx                            ; save mode
    sfence
    call amd_hdp_flush

    ; If df_absorb_n(do_sync=0) queued dispatches ahead of us, emit CS_PARTIAL_FLUSH + ACQUIRE_MEM!
    cmp dword [q4_queued_disps],0
    je .df_ib_no_prebar
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0004600
    mov dword [rdi+1*4], 0x80000407     ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE
    mov dword [rdi+2*4], 0xC0065800
    mov dword [rdi+3*4], 0
    mov dword [rdi+4*4], 0xFFFFFFFF
    mov dword [rdi+5*4], 0x00FFFFFF
    mov dword [rdi+6*4], 0
    mov dword [rdi+7*4], 0
    mov dword [rdi+8*4], 10
    mov dword [rdi+9*4], 0x000101C0     ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB
    mov rsi,rdi
    mov ecx,10
    call q4_ring_put
.df_ib_no_prebar:
    pop rax                             ; mode (0..4)
    lea r8,[df_ib_dw_cnt]
    mov ecx,[r8+rax*4]                  ; ib_dw_cnt
    or ecx,0x00800000                   ; | INDIRECT_BUFFER_VALID (1 << 23)
    imul rax,rax,DF_IB_SLOT_STRIDE
    add rax,DF_VRAM_IB_OFF
    mov rdx,M2_VA_BASE
    add rax,rdx                         ; ib_va

    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0023F00     ; PACKET3(PACKET3_INDIRECT_BUFFER, 2)
    mov [rdi+1*4], eax                  ; ib_va_lo
    shr rax,32
    mov [rdi+2*4], eax                  ; ib_va_hi
    mov [rdi+3*4], ecx                  ; ib_dw_cnt | (1 << 23)
    mov rsi,rdi
    mov ecx,4
    call q4_ring_put

    mov dword [q4_queued_disps],1
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0
    call q4_flush_ring
%else
    mov edi,r15d                        ; ring_begin
    mov esi,r13d                        ; ring_end
    call df_draft_b8_body
    call q4_flush_ring
%endif
    jmp df_draft_b8_cpu_sel

; ----------------------------------------------------------------------------
; df_draft_b8_body(edi = ring_begin, esi = ring_end)
; Emits all ~100 DFlash2 draft dispatches (used by q4_bake_df_ibs and fallback)
; ----------------------------------------------------------------------------
df_draft_b8_body:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r13d,esi                        ; ring_end
    mov rbx,[df_state_va]
    mov r14,[df_w_pa]
    mov rbp,[df_weights_va]
    mov eax,edi                         ; ring_begin
    push rax                            ; [rsp] = ring_begin

    ; 2. 5 DFlash2 layers
    xor r15d,r15d
.df_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14                         ; host RAM ptr to LayerTable[r15]
    push rax                            ; [rsp] = LayerTable[i], [rsp+8] = ring_begin

    ; 2.1 rmsnorm(h, input_norm) (+ optional Q8_1)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x00]
    add rdx,rbp
    mov [r9+0x10],rdx
    xor edx,edx
    cmp dword [df_quant_type],4
    je .df_no_xq8_1
    lea rdx,[rbx+DF_ST_X_Q8]
.df_no_xq8_1:
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],Q4_RMS_EPS_F32
    Q4_ENQ DF_KID_RMSNORM, 8, 256, 1

    ; 2.2 dyn_a = x @ attn_conv_proj^T ([8, 512])
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x10]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_X]
    lea r11,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    ; 2.3 xin = dyn_conv(x, dyn_a, attn_conv_base, side=0) -> FP32 (FP4) or Q8_1 (Q8_0)
    mov rax,[rsp]
    call q4_ka_alloc
    cmp dword [df_quant_type],4
    je .df_dc1_fp4
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    jmp .df_dc1_go
.df_dc1_fp4:
    lea rdx,[rbx+DF_ST_XIN_F32]
    mov [r9+0x00],rdx
    mov qword [r9+0x28],0
.df_dc1_go:
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,rbp
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x30],0
    mov dword [r9+0x34],8
    Q4_ENQ DF_KID_DYN_CONV, 64, 256, 1

    ; 2.4 Q, K, V in parallel
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_Q]
    mov rsi,[rax+0x18]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_XIN_F32]
    lea r11,[rbx+DF_ST_XIN_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_XIN_F32]
    lea r11,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call df_enq_lin_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_XIN_F32]
    lea r11,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call df_enq_lin_b8

    ; 2.5 QK-Norm + NeoX RoPE (mode=0)
    mov rax,[rsp]
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[rax+0x30]
    add rdx,rbp
    mov [r9+0x28],rdx
    mov rdx,[rax+0x38]
    add rdx,rbp
    mov [r9+0x30],rdx
    mov [r9+0x38],r13d
    cmp dword [q4_ib_rec_mode],2
    jne .df_no_rec_pos
    mov eax,[q4_ib_rec_slot]
    shl rax,3
    mov ecx,[q4_ib_patch_idx]
    add rax,rcx
    lea rdx,[r9+0x38]
    lea r8,[df_ib_pos_ptrs]
    mov [r8+rax*8],rdx
.df_no_rec_pos:
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],Q4_ROPE_LOG2_THETA
    mov dword [r9+0x44],0
    Q4_ENQ DF_KID_QK_ROPE, (8 * 18), 128, 1

    ; 2.6 Causal Sliding-Window GQA -> DF_ST_ATT_F32 (FP4) or DF_ST_ATT_Q8 (Q8_0)
    ;     Use GQA-8 Split-KV + Reduce when L_ctx > 64; single-pass k_df_causal_gqa when L_ctx <= 64
    mov eax,r13d
    sub eax,[rsp+8]                     ; L_ctx = ring_end - ring_begin
    cmp eax,64
    ja .df_gqa_splitkv

    call q4_ka_alloc
    cmp dword [df_quant_type],4
    je .df_gqa1_fp4
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov [r9+0x08],rdx
    jmp .df_gqa1_go
.df_gqa1_fp4:
    lea rdx,[rbx+DF_ST_ATT_F32]
    mov [r9+0x00],rdx
    mov qword [r9+0x08],0
.df_gqa1_go:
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
    mov eax,[rsp+8]                     ; ring_begin
    mov [r9+0x38],eax
    mov [r9+0x3C],r13d                  ; ring_end
    cmp dword [q4_ib_rec_mode],2
    jne .df_no_rec_gqa1
    mov eax,[q4_ib_rec_slot]
    shl rax,3
    mov ecx,[q4_ib_patch_idx]
    inc dword [q4_ib_patch_idx]
    add rax,rcx
    lea rdx,[r9+0x38]
    lea r8,[df_ib_rb_ptrs]
    mov [r8+rax*8],rdx
    lea rdx,[r9+0x3C]
    lea r8,[df_ib_re_ptrs]
    mov [r8+rax*8],rdx
.df_no_rec_gqa1:
    Q4_ENQ DF_KID_CAUSAL_GQA, (8 * 16), 128, 1
    jmp .df_gqa_done

.df_gqa_splitkv:
    ; Select split_shift in {2,3,4,5} -> 4, 8, 16, 32 splits
    mov ecx,2
    cmp eax,128
    jbe .df_sp_ok
    mov ecx,3
    cmp eax,256
    jbe .df_sp_ok
    mov ecx,4
    cmp eax,1024
    jbe .df_sp_ok
    mov ecx,5
.df_sp_ok:
    push rcx                            ; [rsp]=split_shift, [rsp+8]=LayerTable, [rsp+16]=ring_begin
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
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
    mov eax,[rsp+16]                    ; ring_begin
    mov [r9+0x38],eax
    mov [r9+0x3C],r13d                  ; ring_end
    cmp dword [q4_ib_rec_mode],2
    jne .df_no_rec_gqa2
    mov eax,[q4_ib_rec_slot]
    shl rax,3
    mov ecx,[q4_ib_patch_idx]
    inc dword [q4_ib_patch_idx]
    add rax,rcx
    lea rdx,[r9+0x38]
    lea r8,[df_ib_rb_ptrs]
    mov [r8+rax*8],rdx
    lea rdx,[r9+0x3C]
    lea r8,[df_ib_re_ptrs]
    mov [r8+rax*8],rdx
.df_no_rec_gqa2:
    mov ecx,[rsp]                       ; split_shift
    mov [r9+0x40],ecx
    mov dword [r9+0x44],0
    mov edx,16                          ; B * 2 = 16
    shl edx,cl                          ; num_wg = 16 << split_shift
    mov edi,DF_KID_GQA_SPLITKV
    mov ecx,64
    mov r8d,1
    call q4_dispatch_b

    pop rcx                             ; split_shift
    call q4_ka_alloc
    cmp dword [df_quant_type],4
    je .df_red_fp4
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov [r9+0x08],rdx
    jmp .df_red_go
.df_red_fp4:
    lea rdx,[rbx+DF_ST_ATT_F32]
    mov [r9+0x00],rdx
    mov qword [r9+0x08],0
.df_red_go:
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
    mov [r9+0x18],rdx
    mov eax,1
    shl eax,cl                          ; n_splits = 1 << split_shift
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    Q4_ENQ DF_KID_GQA_REDUCE, (8 * 16), 128, 1

.df_gqa_done:
    ; 2.7 attn_out = att @ o_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_ATTN_OUT]
    mov rsi,[rax+0x40]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_ATT_F32]
    lea r11,[rbx+DF_ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    ; 2.8 h2 = h + dyn_conv(attn_out, dyn_a, attn_conv_base, side=1)
    mov rax,[rsp]
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_ATTN_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,rbp
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],8
    Q4_ENQ DF_KID_DYN_CONV, 64, 256, 1

    ; 2.9 rmsnorm(h2, post_norm) (+ optional Q8_1)
    mov rax,[rsp]
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x48]
    add rdx,rbp
    mov [r9+0x10],rdx
    xor edx,edx
    cmp dword [df_quant_type],4
    je .df_no_xq8_2
    lea rdx,[rbx+DF_ST_X_Q8]
.df_no_xq8_2:
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],Q4_RMS_EPS_F32
    Q4_ENQ DF_KID_RMSNORM, 8, 256, 1

    ; 2.10 dyn_m = x @ mlp_conv_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x58]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_X]
    lea r11,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    ; 2.11 xin = dyn_conv(x, dyn_m, mlp_conv_base, side=0) -> FP32 (FP4) or Q8_1 (Q8_0)
    mov rax,[rsp]
    call q4_ka_alloc
    cmp dword [df_quant_type],4
    je .df_dc2_fp4
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    jmp .df_dc2_go
.df_dc2_fp4:
    lea rdx,[rbx+DF_ST_XIN_F32]
    mov [r9+0x00],rdx
    mov qword [r9+0x28],0
.df_dc2_go:
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,rbp
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x30],0
    mov dword [r9+0x34],8
    Q4_ENQ DF_KID_DYN_CONV, 64, 256, 1

    ; 2.12 gate & up in parallel
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_GATE]
    mov rsi,[rax+0x60]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_XIN_F32]
    lea r11,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_UP]
    mov rsi,[rax+0x68]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_XIN_F32]
    lea r11,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    xor r9d,r9d
    call df_enq_lin_b8

    ; 2.13 SwiGLU -> FP32 (FP4) or Q8_1 (Q8_0)
    call q4_ka_alloc
    cmp dword [df_quant_type],4
    je .df_sw_fp4
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov [r9+0x20],rdx
    jmp .df_sw_go
.df_sw_fp4:
    lea rdx,[rbx+DF_ST_MLP_F32]
    mov [r9+0x00],rdx
    mov qword [r9+0x20],0
.df_sw_go:
    lea rdx,[rbx+DF_ST_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(8 * 6144)
    mov dword [r9+0x1C],0
    Q4_ENQ DF_KID_SWIGLU, 192, 256, 1

    ; 2.14 down = act @ down_proj^T
    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DOWN]
    mov rsi,[rax+0x70]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_MLP_F32]
    lea r11,[rbx+DF_ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call df_enq_lin_b8

    ; 2.15 h = h2 + dyn_conv(down, dyn_m, mlp_conv_base, side=1)
    pop rax
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_DOWN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,rbp
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],8
    Q4_ENQ DF_KID_DYN_CONV, 64, 256, 1

    inc r15d
    cmp r15d,5
    jl .df_lyr

    pop rax                             ; discard ring_begin

    ; 3. Final RMSNorm -> DF_ST_X_Q8
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[r14+0x50]
    add rdx,rbp
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],Q4_RMS_EPS_F32
    Q4_ENQ DF_KID_RMSNORM, 8, 256, 1

    ; 4. sel_hproj ([8, 256]) AND 2-Bit Lloyd-Max head_screen (135.1 MB) IN PARALLEL!
    lea rdi,[rbx+DF_ST_HP]
    mov rsi,[r14+0x58]
    add rsi,rbp
    lea rdx,[rbx+DF_ST_X]
    lea r11,[rbx+DF_ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call df_enq_lin_b8

    ; Stage 1: k_head_screen_2bit_b8 (1940 WGs x 128 threads, 135.1 MB vs 286 MB Q4_0!)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_w2bit_va]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]            ; all 8 tokens (rows 1..7 are mask slots)
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    Q4_ENQ Q4_KID_HEAD_SCREEN_2BIT, 1940, 128, 0

    ; Stage 2: k_head_pick_toph (7 WGs x 64 threads, H=DF_LMHEAD_H top chunks)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL + (1940 * 4)]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX + (1940 * 4)]
    mov [r9+0x08],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS
    mov [r9+0x10],rdx                   ; hot_chunks[7 * H]
    add rdx,1024
    mov [r9+0x18],rdx                   ; hot_rows[7 * H] (unused)
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],DF_LMHEAD_H
    Q4_ENQ Q4_KID_HEAD_PICK_TOPH, 7, 64, 1

    ; Stage 3: k_head_verify_topk16_chunk_q4_0_b7 (7*H WGs x 64 threads -> exact Q4_0 logits!)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8+2560]       ; rows 1..7 (7 mask slots)
    mov [r9+0x18],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS             ; hot_chunks[7 * H]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_VOCAB
    mov dword [r9+0x2C],DF_LMHEAD_H_LOG2
    mov dword [r9+0x30],2560
    mov dword [r9+0x34],0
    Q4_ENQ DF_KID_HEAD_VERIFY_CHUNK, (7 * DF_LMHEAD_H * 4), 64, 1

    ; Stage 4: k_df_topk16_s2_r128 (7 WGs x 256 threads, N=H*128 -> exact descending Top-16!)
    call q4_ka_alloc
    mov rdx,[q4_arena_va]
    add rdx,DF_SLOT_HOST_TOPK_VAL
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,DF_SLOT_HOST_TOPK_IDX
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],(DF_LMHEAD_H * 128)
    mov dword [r9+0x24],0
    Q4_ENQ DF_KID_TOPK16_S2_R128, 7, 256, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; df_gpu_lmhead_body() - Emit the 4-dispatch GPU Top-H 2-bit LM Head Screen
; (baked once at init into DF_VRAM_IB_OFF + 5*DF_IB_SLOT_STRIDE!)
; ----------------------------------------------------------------------------
df_gpu_lmhead_body:
    push rbx
    mov rbx,[df_state_va]

    ; Stage 1: k_head_screen_2bit_b8 (1940 WGs x 128 threads, 135.1 MB)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_w2bit_va]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    Q4_ENQ Q4_KID_HEAD_SCREEN_2BIT, 1940, 128, 0

    ; Stage 2: k_head_pick_toph (7 WGs x 64 threads, H=DF_LMHEAD_H top chunks)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL + (1940 * 4)]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX + (1940 * 4)]
    mov [r9+0x08],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS
    mov [r9+0x10],rdx
    add rdx,1024
    mov [r9+0x18],rdx
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],DF_LMHEAD_H
    Q4_ENQ Q4_KID_HEAD_PICK_TOPH, 7, 64, 1

    ; Stage 3: k_head_verify_topk16_chunk_q4_0_b7 (7*H WGs x 64 threads)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8+2560]
    mov [r9+0x18],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_VOCAB
    mov dword [r9+0x2C],DF_LMHEAD_H_LOG2
    mov dword [r9+0x30],2560
    mov dword [r9+0x34],0
    Q4_ENQ DF_KID_HEAD_VERIFY_CHUNK, (7 * DF_LMHEAD_H * 4), 64, 1

    ; Stage 4: k_df_topk16_s2_r128 (7 WGs x 256 threads, N=H*128 -> Top-16)
    call q4_ka_alloc
    mov rdx,[q4_arena_va]
    add rdx,DF_SLOT_HOST_TOPK_VAL
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,DF_SLOT_HOST_TOPK_IDX
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],(DF_LMHEAD_H * 128)
    mov dword [r9+0x24],0
    Q4_ENQ DF_KID_TOPK16_S2_R128, 7, 256, 1

    pop rbx
    ret

; ----------------------------------------------------------------------------
; df_gpu_lmhead_only() - Submit pre-baked 4-dispatch GPU LM Head IB + fence!
; Zero per-step KA/PM4 writes! Drains any async q4_gdn_sparse_replay ahead of it.
; ----------------------------------------------------------------------------
df_gpu_lmhead_only:
    mov ecx,[df_ib_dw_cnt + 5*4]
    or ecx,0x00800000                   ; | INDIRECT_BUFFER_VALID (1 << 23)
    mov rax,(M2_VA_BASE + DF_VRAM_IB_OFF + 5 * DF_IB_SLOT_STRIDE)
    lea rdi,[amd_m2_pkt_buf]
    mov dword [rdi+0*4], 0xC0023F00     ; PACKET3(PACKET3_INDIRECT_BUFFER, 2)
    mov [rdi+1*4], eax
    shr rax,32
    mov [rdi+2*4], eax
    mov [rdi+3*4], ecx
    mov rsi,rdi
    mov ecx,4
    call q4_ring_put
    mov dword [q4_queued_disps],1
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0
    jmp q4_flush_ring

; ----------------------------------------------------------------------------
; df_cpu_init_engine() - Initialize 64-core Zen 5 L3 AVX-512 VNNI CPU Drafter
; ----------------------------------------------------------------------------
df_cpu_init_engine:
    push rbx
    mov dword [df_cpu_enabled],0
    cmp dword [smp_online_cnt],8
    jb .skip
    cmp qword [df_cpu_arena_pa],0
    je .skip
    cmp qword [df_w_pa],0
    je .skip
    cmp qword [df_cb_pa],0
    je .skip

    ; Populate df_bm_ops_t
    lea rbx,[df_cpu_ops]
    lea rax,[smp_dispatch]
    mov [rbx+0],rax
    lea rax,[smp_barrier_id]
    mov [rbx+8],rax
    mov rax,[df_cpu_arena_pa]
    mov [rbx+16],rax
    mov qword [rbx+24],(384 * 1024 * 1024)
    mov eax,[smp_online_cnt]
    mov [rbx+32],eax
    mov dword [rbx+36],0

    ; df_bm_init(q8_raw, q8_size, cb_raw, cb_size, &df_cpu_ops)
    mov rdi,[df_w_pa]
    mov rsi,[df_w_size]
    mov rdx,[df_cb_pa]
    mov rcx,[df_cb_size]
    mov r8,rbx
    call df_cpu_bm_blob + 0x00
    test eax,eax
    jnz .skip

    mov dword [df_cpu_enabled],1

    ; Pre-populate df_cpu_emb_b8[1..7] with constant df_mask_emb (rows 1..7)
    mov ecx,1
    lea r8,[df_cpu_emb_b8]
.cp_m:
    mov rax,rcx
    shl rax,13                          ; * 8192 B
    lea rdi,[r8+rax]
    lea rsi,[df_mask_emb]
    push rcx
    mov ecx,(8192 / 8)
    rep movsq
    pop rcx
    inc ecx
    cmp ecx,8
    jb .cp_m

    say k_df_cpu_active
.skip:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; q4_bake_df_ibs() - Pre-bake all 5 DFlash2 Draft B=8 Indirect Buffers
; (modes 0..4: L<=64, 128, 256, 1024, >1024) + record 15 patch ptrs per mode!
; ----------------------------------------------------------------------------
q4_bake_df_ibs:
    push rbx
    push r12
    push r13

    xor r12d,r12d                       ; mode = 0..4
.df_bk_lp:
    mov [q4_ib_rec_slot],r12d
    mov dword [q4_ib_rec_mode],2
    mov dword [q4_ib_patch_idx],0
    mov dword [q4_ib_pm4_dw],0
    mov dword [q4_ib_ka_idx],0
    mov dword [q4_queued_disps],0
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0

    ; Setup DF IB[mode] PM4 & KA VRAM pointers
    mov rax,r12
    imul rax,rax,DF_IB_SLOT_STRIDE
    add rax,DF_VRAM_IB_OFF
    mov rdx,[gpu_bar0]
    add rdx,rax
    mov [q4_ib_pm4_cpu],rdx
    lea rcx,[rdx+DF_IB_KA_OFFSET]
    mov [q4_ib_ka_cpu],rcx
    mov rdx,M2_VA_BASE
    add rdx,rax
    add rdx,DF_IB_KA_OFFSET
    mov [q4_ib_ka_va],rdx

    ; Choose representative ring_end for mode 0..4 (ring_begin = 0)
    lea r8,[k_df_ib_lens]
    mov esi,[r8+r12*4]
    xor edi,edi
    call df_draft_b8_body

    ; Pad IB[mode] up to multiple of 8 dwords with 1-dw TYPE-3 NOP (0xFFFF1000)
    mov eax,[q4_ib_pm4_dw]
    mov rdx,[q4_ib_pm4_cpu]
.df_pad8:
    test eax,7
    jz .df_pad_done
    mov dword [rdx+rax*4], 0xFFFF1000
    inc eax
    jmp .df_pad8
.df_pad_done:
    mov [q4_ib_pm4_dw],eax
    lea r8,[df_ib_dw_cnt]
    mov [r8+r12*4],eax

    inc r12d
    cmp r12d,5
    jb .df_bk_lp

    ; Slot 5: Pre-bake 4-dispatch GPU Draft LM Head IB (zero per-step KA/PM4 writes!)
    mov dword [q4_ib_rec_slot],5
    mov dword [q4_ib_rec_mode],2
    mov dword [q4_ib_patch_idx],0
    mov dword [q4_ib_pm4_dw],0
    mov dword [q4_ib_ka_idx],0
    mov dword [q4_queued_disps],0
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0

    mov rax,(DF_VRAM_IB_OFF + 5 * DF_IB_SLOT_STRIDE)
    mov rdx,[gpu_bar0]
    add rdx,rax
    mov [q4_ib_pm4_cpu],rdx
    lea rcx,[rdx+DF_IB_KA_OFFSET]
    mov [q4_ib_ka_cpu],rcx
    mov rdx,M2_VA_BASE
    add rdx,rax
    add rdx,DF_IB_KA_OFFSET
    mov [q4_ib_ka_va],rdx

    call df_gpu_lmhead_body

    mov eax,[q4_ib_pm4_dw]
    mov rdx,[q4_ib_pm4_cpu]
.df_lm_pad8:
    test eax,7
    jz .df_lm_pad_done
    mov dword [rdx+rax*4], 0xFFFF1000
    inc eax
    jmp .df_lm_pad8
.df_lm_pad_done:
    mov [df_ib_dw_cnt + 5*4],eax

    mov dword [q4_ib_rec_mode],0
    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
    mov dword [q4_last_kid],-1
    mov dword [q4_last_block_x],0
    sfence
    call amd_hdp_flush

    say k_df_ib_baked
    mov eax,[df_ib_dw_cnt]
    push rax
    call q4_print_dec
    say k_q4_ib_dw_u
    pop rax
    shl rax,2
    add rax,1023
    shr rax,10
    call q4_print_dec
    say k_df_ib_kib_u

    pop r13
    pop r12
    pop rbx
    ret

df_draft_b8_cpu_sel:
    ; 6. CPU CandidateSelector Greedy Bigram Walk (SSE2 on WB RAM codebooks!)
    mov r8,[df_cb_pa]                   ; pred_cb base (WB RAM)
    mov r9,r8
    add r9,DF_CB_STRIDE_BYTES           ; succ_cb base (WB RAM)
    mov r10,[q4_arena_cpu]
    lea r11,[r10+DF_SLOT_HOST_TOPK_IDX]
    add r10,DF_SLOT_HOST_TOPK_VAL
    mov rbx,[df_state_cpu]

    xor r15d,r15d                       ; e = 0..6
.sel_slot:
    mov eax,r12d
    shl rax,9                           ; pred_id * 512 B
    lea rsi,[r8+rax]                    ; pred_cb[pred_id] (BF16[256])
    lea rdx,[r15+1]
    shl rdx,10                          ; (e + 1) * 1024 B
    lea rdx,[rbx+DF_ST_HP+rdx]          ; hp[e+1] (F32[256] in BAR0)
    lea rdi,[df_pvec]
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
    xor r13d,r13d                       ; c = 0..15
.cand_lp:
    mov eax,r15d
    shl eax,4
    add eax,r13d
    mov edx,[r11+rax*4]                 ; cand_id
    movss xmm4,[r10+rax*4]              ; unary_logit

    mov rax,rdx
    shl rax,9
    lea rsi,[r9+rax]                    ; succ_cb[cand_id]
    lea rdi,[df_pvec]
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

    lea rax,[df_blk_toks]
    mov [rax+4+r15*4],r14d
    mov r12d,r14d
    inc r15d
    cmp r15d,7
    jb .sel_slot

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ============================================================================
; 8. Prompt-Lookup Drafter, Kernel Loader, 5-Prompt Benchmark & Top-Level Entry
; ============================================================================
%include "drivers/amd_gfx12/prompt_lookup.inc"

q4_load_one_kernel:
    push rbx
    mov eax,edi
    shl rax,4
    lea rbx,[q4_k_meta]
    add rbx,rax
    mov [rbx+0],esi
    mov eax,[rdx+0x30]
    mov [rbx+4],eax
    mov eax,[rdx+0x00]
    add eax,511
    shr eax,9
    shl eax,15
    or eax,[rdx+0x34]
    mov [rbx+8],eax
    mov dword [rbx+12],0

    mov rdi,[q4_arena_cpu]
    add rdi,rsi
    lea rsi,[rdx+256]
    sub ecx,256
    rep movsb
    pop rbx
    ret

q4_pm_sample:
    mov dx,[timer_port]
    test dx,dx
    jz .zero
    push rax
    in eax,dx
    mov ecx,eax
    pop rdx
    sub ecx,edx
    and ecx,0x00ffffff
    ret
.zero:
    xor eax,eax
    xor ecx,ecx
    ret

; q4_run_prompt(rdi = prompt_zstr, esi = max_gen)
q4_run_prompt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48                          ; [rsp+0]=ticks_tot, [rsp+8]=pm_last, [rsp+16]=max_gen, [rsp+24]=prompt_ptr, [rsp+32]=pm_phase
    mov [rsp+24],rdi
    mov [rsp+16],rsi

    ; Reset recurrent/conv state slot 0 (64 MiB) + pointers + DFlash2 counters
    mov dword [q4_cur_slot],0
    mov rax,[q4_state_va]
    lea rdx,[rax+Q4_ST_GDN_STATE]
    mov [q4_gdn_cur],rdx
    lea rdx,[rax+Q4_ST_GDN_CONV]
    mov [q4_conv_cur],rdx
    lea rdx,[rax+Q4_ST_PLE_CONV]
    mov [q4_ple_cur],rdx
    mov qword [df_steps],0
    mov qword [df_pl_hits],0
    mov qword [df_ticks_draft],0
    mov qword [df_ticks_absorb],0
    mov qword [df_ticks_verify],0

    cmp dword [df_cpu_enabled],0
    je .no_cpu_rst
    call df_cpu_bm_blob + 0x08          ; df_bm_reset_kv()
.no_cpu_rst:

    mov rdi,[gpu_bar0]
    add rdi,Q4_VRAM_STATE_OFF
    xor eax,eax
    mov rcx,(0x04000000 / 8)
    rep stosq
    sfence
    call amd_hdp_flush

    say k_q4_prompt_hdr
    mov rdi,[rsp+24]
    call puts
    call nl

    mov rdi,[rsp+24]
    lea rsi,[q4_tok_hist]
    call q4_tok_encode_chat_prompt
    mov r13,rax                         ; n_prompt

    say k_q4_prefill

    ; Prefill prompt tokens & absorb taps into DFlash2 KV ring in chunks of 8!
    xor r14d,r14d
.pf_lp:
    lea rax,[q4_tok_hist]
    mov edi,[rax+r14*4]
    mov esi,r14d
    call q4_forward_token
    mov r15d,eax

    mov eax,r14d
    and eax,7
    cmp eax,7
    je .pf_abs
    lea rcx,[r14+1]
    cmp rcx,r13
    jne .pf_next
.pf_abs:
    mov esi,eax
    inc esi                             ; n_toks = (pos & 7) + 1
    mov edi,r14d
    sub edi,eax                         ; pos0 = pos - (pos & 7)
    cmp dword [df_cpu_enabled],0
    je .pf_abs_gpu
    push rdi
    push rsi
    lea rdi,[df_cpu_taps_wb]
    mov rsi,[df_state_cpu]
    add rsi,DF_ST_TAPS_CTX
    mov edx,[rsp]                       ; n_toks
    imul edx,edx,10240
    call df_cpu_bm_blob + 0x28          ; df_bm_copy_taps_wc
    pop rdx                             ; n_toks
    pop rsi                             ; pos0
    lea rdi,[df_cpu_taps_wb]
    call df_cpu_bm_blob + 0x10          ; df_bm_absorb(taps, pos0, n_toks)
    jmp .pf_next
.pf_abs_gpu:
    mov edx,1                           ; do_sync = 1 during prefill
    call df_absorb_n
.pf_next:
    inc r14d
    cmp r14,r13
    jb .pf_lp

    mov [df_ring_end],r14d

    say k_q4_gen_hdr

    ; Start ACPI PM timer
    mov qword [rsp+0],0
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr0
    in eax,dx
    mov [rsp+8],eax
.no_tmr0:

    mov dword [rsp+36],0                ; pending_abs_n = 0
    xor r12d,r12d                       ; decoded count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[q4_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Record verified anchor token t_0 (COM1 print deferred until after decode timer stops)
    lea rax,[q4_tok_hist]
    mov [rax+r14*4],r15d
    inc r12d
    cmp r12,[rsp+16]
    jae .dec_done

    ; --- Phase A: DFlash2 B=8 Draft (64C Zen 5 CPU or GPU fallback) ---
    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    mov [rsp+8],eax

    cmp dword [df_cpu_enabled],0
    jne .df_neural_draft

    ; GPU fallback: try 4-gram suffix match on q4_tok_hist[0 .. r14]
    lea rdi,[q4_tok_hist]
    lea esi,[r14d+1]
    lea rdx,[df_blk_toks+4]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .df_neural_draft

    mov [df_blk_toks+0],r15d
    inc qword [df_pl_hits]

    mov esi,[rsp+36]
    test esi,esi
    jz .pl_no_abs
    mov edi,[rsp+32]
    mov edx,1
    call df_absorb_n
    mov dword [rsp+36],0
    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_absorb],rcx
    mov [rsp+8],eax
.pl_no_abs:
    jmp .draft_done

.df_neural_draft:
    cmp dword [df_cpu_enabled],0
    je .df_gpu_draft

    ; --- 96-core Zen 5 L3 AVX-512 VNNI CPU DFlash2 Drafter + Direct Parallel BAR0 WC Taps + Async GDN Overlap ---
    mov [df_blk_toks+0],r15d
    mov edi,r15d
    lea rsi,[df_cpu_emb_b8]
    call q4_embed_token                 ; Row 0 = anchor_tok (rows 1..7 pre-filled with mask!)

    mov esi,[rsp+32]                    ; arg2: abs_pos0
    mov edx,[rsp+36]                    ; arg3: n_acc
    mov dword [rsp+36],0
    mov rdi,[df_state_cpu]
    add rdi,DF_ST_TAPS_CTX              ; arg1: BAR0 WC taps_f32 (4 MiB aligned -> 96C parallel vmovntdqa!)
    lea rcx,[df_cpu_emb_b8]             ; arg4: emb_b8_f32
    mov r8d,r14d                        ; arg5: fwd_pos0 = ring_end
    lea r9,[df_cpu_xq8_wb]              ; arg6: x_q8_7x2560
    sub rsp,16
    lea rax,[df_cpu_hp_wb]
    mov [rsp+0],rax                     ; arg7: hp_out_7x256
    call df_cpu_bm_blob + 0x30          ; df_bm_absorb_and_forward_b8_q8
    add rsp,16

    ; Upload 17,920 B Q8_1 hidden states -> BAR0 WC DF_ST_X_Q8 + 2560 via AVX-512 vmovntdq!
    mov rdi,[df_state_cpu]
    add rdi,(DF_ST_X_Q8 + 2560)
    lea rsi,[df_cpu_xq8_wb]
    mov ecx,(7 * 2560 / 256)            ; 70 x 256 B = 17,920 B
.nt_xq8_lp:
    vmovdqa64 zmm0,[rsi+0]
    vmovdqa64 zmm1,[rsi+64]
    vmovdqa64 zmm2,[rsi+128]
    vmovdqa64 zmm3,[rsi+192]
    vmovntdq [rdi+0],zmm0
    vmovntdq [rdi+64],zmm1
    vmovntdq [rdi+128],zmm2
    vmovntdq [rdi+192],zmm3
    add rsi,256
    add rdi,256
    dec ecx
    jnz .nt_xq8_lp
    vzeroupper
    sfence
    call amd_hdp_flush

    ; 4-dispatch GPU H=16 2-bit LM Head Screen (~0.18 ms) + fence wait
    call df_gpu_lmhead_only

    ; Exact CandidateSelector on CPU (< 15 us)
    lea rdi,[df_cpu_hp_wb]
    mov rsi,[q4_arena_cpu]
    add rsi,DF_SLOT_HOST_TOPK_IDX
    mov rdx,[q4_arena_cpu]
    add rdx,DF_SLOT_HOST_TOPK_VAL
    mov ecx,r15d
    lea r8,[df_blk_toks+4]
    call df_cpu_bm_blob + 0x20          ; df_bm_select_tokens

    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_draft],rcx
    mov [rsp+8],eax
    jmp .draft_done

.df_gpu_draft:
    mov edi,r15d
    call df_stage_h

    mov esi,[rsp+36]
    test esi,esi
    jz .no_pend_abs
    mov edi,[rsp+32]
    xor edx,edx
    call df_absorb_n
    mov dword [rsp+36],0

    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_absorb],rcx
    mov [rsp+8],eax
.no_pend_abs:

    mov edi,r15d
    mov esi,r14d
    call df_draft_b8

    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_draft],rcx
    mov [rsp+8],eax

.draft_done:
    inc qword [df_steps]

    ; --- Phase B: Single-Read EXL3-INT8 B=8 Verify ---
    lea rdx,[q4_tok_hist]
    lea rdx,[rdx+r14*4]
    lea rsi,[df_blk_toks]
    xor ecx,ecx
.cp_h8:
    mov eax,[rsi+rcx*4]
    mov [rdx+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .cp_h8

    lea rdi,[df_blk_toks]
    mov esi,r14d
    call q4_verify_b8

    ; Count accepted drafts m in 0..7 (single 32B vmovntdqa burst from BAR0 WC!)
    mov r8,[q4_arena_cpu]
    add r8,Q4_SLOT_HOST_ARGMAX
    sub rsp,64
    vmovntdqa ymm0,[r8]
    vmovdqu [rsp],ymm0
    vzeroupper
    mov r8,rsp
    lea r9,[df_blk_toks]
    xor ebx,ebx
.m_chk:
    cmp ebx,7
    jae .m_done
    mov eax,[r8+rbx*4]
    cmp eax,[r9+4+rbx*4]
    jne .m_done
    inc ebx
    jmp .m_chk
.m_done:
    mov r15d,[r8+rbx*4]                 ; bonus next anchor token (before freeing stack!)
    add rsp,64
    ; Sparse GDN checkpoint commit: S_out[3] & S_out[7] are 0.000ms; async replay otherwise!
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .gdn_ckpt_ready
    mov edi,ebx
    call q4_gdn_sparse_replay
.gdn_ckpt_ready:
    lea r10,[q4_b8_slots]
    mov eax,[r10+rbx*4]
    mov [q4_cur_slot],eax
    lea r10,[q4_b8_bases]
    mov rax,[r10+rbx*8]
    mov [q4_gdn_cur],rax
    lea rdx,[rax+Q4_ST_GDN_CONV]
    mov [q4_conv_cur],rdx
    lea rdx,[rax+Q4_ST_PLE_CONV]
    mov [q4_ple_cur],rdx

    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_verify],rcx
    mov [rsp+8],eax

    ; Record accepted draft tokens (deferred COM1 print)
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    lea r9,[df_blk_toks]
    mov eax,[r9+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[q4_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    inc r12d
    cmp r12,[rsp+16]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:

    mov [rsp+32],r14d                   ; pending_abs_pos0
    lea eax,[ebx+1]
    mov [rsp+36],eax                    ; pending_abs_n

    lea r14d,[r14d+ebx+1]
    mov [df_ring_end],r14d
    jmp .dec_lp

.dec_done:
    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx

    ; Flush generated tokens to COM1
    mov ecx,r13d
    xor ebx,ebx
.flush_tok_lp:
    cmp rbx,r12
    jae .flush_tok_done
    lea r9,[q4_tok_hist]
    mov eax,ecx
    add eax,ebx
    mov edi,[r9+rax*4]
    push rcx
    push rbx
    call q4_tok_print
    pop rbx
    pop rcx
    inc rbx
    jmp .flush_tok_lp
.flush_tok_done:

    call nl
    say k_q4_gen_end

    say k_q4_stat_tok
    mov rax,r12
    call q4_print_dec
    mov rcx,[rsp+0]
    test rcx,rcx
    jz .no_tps
    say k_q4_stat_tps
    mov rax,r12
    mov rdx,357954500                   ; 3.579545 MHz * 100 -> hundredths of tok/s
    mul rdx
    div rcx
    call q4_print_fixed2
    say k_q4_stat_unit
.no_tps:
    say k_q4_stat_steps
    mov rax,[df_steps]
    call q4_print_dec
    say k_df_stat_pl
    mov rax,[df_pl_hits]
    call q4_print_dec
    say k_q4_stat_acc
    mov rax,r12
    imul rax,rax,100
    mov rcx,[df_steps]
    test rcx,rcx
    jz .no_acc
    xor edx,edx
    div rcx
.no_acc:
    call q4_print_fixed2

    mov rcx,[df_steps]
    test rcx,rcx
    jz .done_stats
    say k_q4_stat_ms
    mov rax,[rsp+0]
    mov rdx,100000
    mul rdx
    mov r8,3579545
    imul r8,rcx
    div r8
    call q4_print_fixed2
    say k_q4_stat_msu

    say k_df_stat_brk
    mov rax,[df_ticks_draft]
    mov rdx,1000000
    mul rdx
    mov r8,3579545
    imul r8,[df_steps]
    div r8
    call q4_print_dec

    say k_df_stat_abs
    mov rax,[df_ticks_absorb]
    mov rdx,1000000
    mul rdx
    mov r8,3579545
    imul r8,[df_steps]
    div r8
    call q4_print_dec

    say k_df_stat_ver
    mov rax,[df_ticks_verify]
    mov rdx,1000000
    mul rdx
    mov r8,3579545
    imul r8,[df_steps]
    div r8
    call q4_print_dec
    mov al,')'
    call emit

.done_stats:
    call nl
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

amd_qwen4_run:
    push rbx
    push r12
    push r13
    push r14
    push r15

    cmp qword [q4_exl3_pa],0
    je .no_shards
    cmp qword [q4_s2_pa],0
    je .no_shards
    cmp qword [df_w_pa],0
    je .no_shards
    cmp qword [df_cb_pa],0
    je .no_shards
    cmp qword [q4_tok_pa],0
    je .no_shards

    say k_q4_banner

    mov rax,M2_VA_BASE
    add rax,Q4_VRAM_ARENA_OFF
    mov [q4_arena_va],rax
    mov rax,[gpu_bar0]
    add rax,Q4_VRAM_ARENA_OFF
    mov [q4_arena_cpu],rax

    mov rax,M2_VA_BASE
    add rax,Q4_VRAM_STATE_OFF
    mov [q4_state_va],rax

    mov rax,M2_VA_BASE
    add rax,DF_VRAM_STATE_OFF
    mov [df_state_va],rax
    mov rax,[gpu_bar0]
    add rax,DF_VRAM_STATE_OFF
    mov [df_state_cpu],rax

    mov rax,M2_VA_BASE
    add rax,DF_VRAM_WEIGHTS_OFF
    mov [df_weights_va],rax
    mov rax,[gpu_bar0]
    add rax,DF_VRAM_WEIGHTS_OFF
    mov [df_weights_cpu],rax

    mov rax,M2_VA_BASE
    mov rdx,Q4_VRAM_WEIGHTS_OFF
    add rax,rdx
    mov [q4_weights_va],rax

    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
    mov dword [q4_ib_rec_mode],0

%assign _q4_koff 0
%macro Q4_LOAD_K 2                      ; kid, blob_label (8 KiB slot)
    mov edi,%1
    mov esi,_q4_koff
    lea rdx,[%2]
    mov ecx,%2_SZ
    call q4_load_one_kernel
    %assign _q4_koff (_q4_koff + 0x2000)
%endmacro

    Q4_LOAD_K Q4_KID_GEMV_Q8,              q4_bk_gemv_q8
    Q4_LOAD_K Q4_KID_GEMV_F32,             q4_bk_gemv_f32
    Q4_LOAD_K Q4_KID_GEMV_BF16,            q4_bk_gemv_bf16
    Q4_LOAD_K Q4_KID_HC_NORM,              q4_bk_hc_norm
    Q4_LOAD_K Q4_KID_HC_PRE_MIX,           q4_bk_hc_pre_mix
    Q4_LOAD_K Q4_KID_HC_COMBINE,           q4_bk_hc_combine
    Q4_LOAD_K Q4_KID_HC_COMB_NORM,         q4_bk_hc_comb_norm
    Q4_LOAD_K Q4_KID_PLE_GATE,             q4_bk_ple_gate
    Q4_LOAD_K Q4_KID_PLE_CONV_ADD,         q4_bk_ple_conv
    Q4_LOAD_K Q4_KID_CONV4_SILU,           q4_bk_conv4_silu
    Q4_LOAD_K Q4_KID_QK_NORM_ROPE,         q4_bk_qk_norm_rope
    Q4_LOAD_K Q4_KID_GQA_GATE,             q4_bk_gqa_gate
    Q4_LOAD_K Q4_KID_MOE_ROUTER,           q4_bk_moe_router
    Q4_LOAD_K Q4_KID_SWIGLU,               q4_bk_swiglu
    Q4_LOAD_K Q4_KID_SCALE_SILU,           q4_bk_scale_silu
    Q4_LOAD_K Q4_KID_INIT_HC,              q4_bk_init_hc
    Q4_LOAD_K Q4_KID_QUANT_Q8_1,           q4_bk_quant_q8_1
    Q4_LOAD_K Q4_KID_COPY_F32,             q4_bk_copy_f32
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8,           q4_bk_gemv_q8_b8
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_FAST,      q4_bk_gemv_q8_b8_fast
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_K256,      q4_bk_gemv_q8_b8_k256
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_K8192,     q4_bk_gemv_q8_b8_k8192
    Q4_LOAD_K Q4_KID_GEMV_F32_B8,          q4_bk_gemv_f32_b8
    Q4_LOAD_K Q4_KID_GEMV_BF16_B8,         q4_bk_gemv_bf16_b8
    Q4_LOAD_K Q4_KID_GEMV_BF16_B8_FAST,    q4_bk_gemv_bf16_b8_fast
    Q4_LOAD_K Q4_KID_CONV4_SILU_B8,        q4_bk_conv4_b8
    Q4_LOAD_K Q4_KID_DELTA128_B8_SPARSE,   q4_bk_delta128_b8_sparse
    Q4_LOAD_K Q4_KID_GQA_GATE_FAST,        q4_bk_gqa_gate_fast
    Q4_LOAD_K Q4_KID_HC_UP_MIX_B8,         q4_bk_hc_up_mix_b8
    Q4_LOAD_K Q4_KID_PLE_CONV_ADD_B8,      q4_bk_ple_conv_b8
    Q4_LOAD_K Q4_KID_ROUTER_DEDUP_B8,      q4_bk_router_dedup_b8
    Q4_LOAD_K Q4_KID_DELTA128_F32,         q4_bk_delta128_f32
    Q4_LOAD_K Q4_KID_GDN_NORM_GATE_F32,    q4_bk_gdn_norm_gate_f32
    Q4_LOAD_K Q4_KID_MOE_DEDUP_B1,         q4_bk_moe_dedup_b1
    Q4_LOAD_K Q4_KID_EXL3_I8_K4_B8,        q4_bk_exl3_i8_k4_b8
    Q4_LOAD_K Q4_KID_EXL3_I8_K6_B8,        q4_bk_exl3_i8_k6_b8
    Q4_LOAD_K Q4_KID_EXL3_I8_MOE_GU_K4_B8, q4_bk_exl3_i8_moe_gu_k4
    Q4_LOAD_K Q4_KID_EXL3_I8_MOE_DN_K4_B8, q4_bk_exl3_i8_moe_dn_k4
    Q4_LOAD_K Q4_KID_REDUCE_SPLIT_U,       q4_bk_reduce_split_u
    Q4_LOAD_K Q4_KID_REDUCE_SPLIT_K,       q4_bk_reduce_split_k
    Q4_LOAD_K Q4_KID_HEAD_SCREEN_2BIT,     q4_bk_head_screen_2bit
    Q4_LOAD_K Q4_KID_HEAD_PICK_TOPH,       q4_bk_head_pick_toph
    Q4_LOAD_K Q4_KID_HEAD_VERIFY_Q4_0_B8,  q4_bk_head_verify_q4_0_b8
    Q4_LOAD_K DF_KID_QUANT_Q8,             df_bk_quant_q8
    Q4_LOAD_K DF_KID_SWIGLU,               df_bk_swiglu
    Q4_LOAD_K DF_KID_RMSNORM,              df_bk_rmsnorm
    Q4_LOAD_K DF_KID_DYN_CONV,             df_bk_dyn_conv
    Q4_LOAD_K DF_KID_QK_ROPE,              df_bk_qk_rope
    Q4_LOAD_K DF_KID_CAUSAL_GQA,           df_bk_causal_gqa
    Q4_LOAD_K DF_KID_GEMV_Q8_B8,           df_bk_gemv_q8_b8
    Q4_LOAD_K DF_KID_TOPK16_S2_R128,       df_bk_topk16_s2_r128
    Q4_LOAD_K DF_KID_WMMA_FP4_B8,          df_bk_wmma_fp4_b8
    Q4_LOAD_K DF_KID_GQA_SPLITKV,          df_bk_gqa_splitkv
    Q4_LOAD_K DF_KID_GQA_REDUCE,           df_bk_gqa_reduce
    Q4_LOAD_K DF_KID_HEAD_VERIFY_CHUNK,    df_bk_head_verify_chunk
    Q4_LOAD_K Q4_KID_HC_COMB_NORM_RED16,   q4_bk_hc_comb_norm_red16
    Q4_LOAD_K Q4_KID_EXL3_FWHT_Q8_B8,      q4_bk_exl3_fwht_q8_b8
    Q4_LOAD_K Q4_KID_EXL3_I8_K4_B8_PREQ,   q4_bk_exl3_i8_k4_b8_preq
    Q4_LOAD_K Q4_KID_EXL3_I8_K6_B8_PREQ,   q4_bk_exl3_i8_k6_b8_preq
    Q4_LOAD_K Q4_KID_EXL3_MOE_FWHT_Q8_B8,  q4_bk_exl3_moe_fwht_q8_b8
    Q4_LOAD_K Q4_KID_EXL3_I8_MOE_GU_PREQ,  q4_bk_exl3_i8_moe_gu_preq

    sfence
    call amd_hdp_flush
    call q4_init_sh_state

    call q4_init_models
%if Q4_USE_PREBAKED_IB
    call q4_bake_verify_ibs
    call q4_bake_df_ibs
%endif
    call q4_tok_init
    call df_cpu_init_engine

    ; Benchmark 1: GPU explanation (56 tok)
    lea rdi,[k_df_p1_prompt]
    mov esi,56
    call q4_run_prompt

    ; Benchmark 2: RPW-568 10m ball (80 tok)
    lea rdi,[k_df_p2_prompt]
    mov esi,80
    call q4_run_prompt

    ; Benchmark 3: Python thread-safe LRU cache (128 tok)
    lea rdi,[k_df_p3_prompt]
    mov esi,128
    call q4_run_prompt

    ; Benchmark 4: Python Code Edit (128 tok)
    lea rdi,[k_df_p4_prompt]
    mov esi,128
    call q4_run_prompt

    ; Benchmark 5: OrderedDict LRU Cache (160 tok, headline apples-to-apples benchmark!)
    lea rdi,[k_df_p5_prompt]
    mov esi,160
    call q4_run_prompt

    ; Sample under-load live SCLK/MCLK/FCLK + die temp right after P5 decode loop!
    call amd_smu_print_live_clocks

    say k_q4_pass
    jmp .done

.no_shards:
    say k_q4_no_shards

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 9. Read-Only Strings, Constants, and 55 Embedded gfx1201 Kernel Blobs
; ============================================================================
q4_meta_width:      db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16, db 0
q4_kvalues_iq4nl:   db -127, -104, -83, -65, -49, -35, -22, -10
                    db    1,   13,  25,  38,  53,  69,  89, 113

align 2, db 0
k_q4_tok_utf16:     dw 'T','O','K','.','B','I','N',0

k_q4_ple_mult:      db 'qwen4exp.ple.layer_multipliers',0
k_q4_ple_off:       db 'qwen4exp.ple.head_offsets',0
k_q4_ple_voc:       db 'qwen4exp.ple.head_vocab_sizes',0
k_q4_tokens:        db 'tokenizer.ggml.tokens',0
k_q4_merges:        db 'tokenizer.ggml.merges',0

s_q4_im_start:      db '<|im_start|>'
s_q4_im_end:        db '<|im_end|>'
s_q4_think:         db '<think>'
s_q4_think_end:     db '</think>'
s_q4_sys_hdr:       db 'system',10,'Reasoning effort is set to off.',0
s_q4_user_nl:       db 'user',10,0
s_q4_asst_nl:       db 'assistant',10,0
s_q4_nl_only:       db 10,0

k_df_p1_prompt:     db 'Explain in two short sentences what a GPU is.',0
k_df_p2_prompt:     db 'A ball is dropped from a height of 10 meters. Ignoring air resistance, how long does it take to hit the ground and what is its velocity on impact?',0
k_df_p3_prompt:     db 'Write a Python implementation of a thread-safe LRU cache with O(1) get and put. Output only Python code, no explanation.',0
k_df_p4_prompt:     db 'Refactor this function to add type hints and docstrings, keeping the exact logic:',10
                    db 'def fib(n):',10
                    db '    if n <= 1:',10
                    db '        return n',10
                    db '    a, b = 0, 1',10
                    db '    for _ in range(2, n + 1):',10
                    db '        a, b = b, a + b',10
                    db '    return b',10,0
k_df_p5_prompt:     db 'Write a Python implementation of an LRU cache using OrderedDict with get, put, and delete methods. Output only code.',0

k_q4_load_tok:      db 'QWEN4-EXL3: Loading ::/TOK.BIN (GGUF tokenizer+PLE metadata) via ESP: ',0
k_q4_load_exl3:     db 'QWEN4-EXL3: Loading qwen4_exl3_int8.bin via UEFI BlockIO: ',0
k_q4_load_s2:       db 'QWEN4-EXL3: Loading Shard 2 Engram via UEFI BlockIO: ',0
k_df_load_w:        db 'QWEN4-EXL3: Loading DFlash2 Q8_0 weights via UEFI BlockIO: ',0
k_df_load_cb:       db 'QWEN4-EXL3: Loading DFlash2 BF16 codebooks via UEFI BlockIO: ',0
k_q4_mib:           db ' MiB ',0
k_q4_shards_ok:     db 'QWEN4-EXL3: All 4 drives + ::/TOK.BIN loaded OK!',13,10,0
k_q4_banner:        db '=== QWEN4-35B-A3B-EXL3-INT8-4BPW + DFLASH2 (B=8) ZERO-LINUX BARE-METAL RDNA4 ENGINE ===',13,10,0
k_q4_uploading:     db 'QWEN4-EXL3: Uploading 16.65 GiB EXL3-INT8 payload to BAR0 WC VRAM: ',0
k_df_uploading:     db 'QWEN4-EXL3: Uploading DFlash2 Q8_0 weights (272 MiB) to VRAM...',13,10,0
k_df_cpu_active:    db 'QWEN4-EXL3: 64-core Zen 5 L3 AVX-512 VNNI CPU Drafter ACTIVE (async GDN overlap)!',13,10,0
k_df_uploading_fp4: db 'QWEN4-EXL3: Uploading DFlash2 FP4(g16) WMMA weights (160 MiB) to VRAM...',13,10,0
k_q4_uploaded:      db 'QWEN4-EXL3: VRAM upload complete (zero GGUF repack, zero W_2bit build)!',13,10,0
k_q4_ib_baked:      db 'QWEN4-EXL3: Pre-baked 9x Verify B=8 IBs (PACKET3_INDIRECT_BUFFER): ',0
k_q4_ib_dw_u:       db ' dw (',0
k_q4_ib_kib_u:      db ' KiB/slot, 20 patch pts)',13,10,0
k_df_ib_baked:      db 'QWEN4-EXL3: Pre-baked 5x DFlash2 Draft B=8 IBs (PACKET3_INDIRECT_BUFFER): ',0
k_df_ib_kib_u:      db ' KiB/mode, 15 patch pts)',13,10,0
align 4, db 0
k_df_ib_lens:       dd 16, 96, 192, 512, 1536
k_q4_prompt_hdr:    db 'Prompt: ',0
k_q4_prefill:       db 'QWEN4-EXL3: Prefilling prompt tokens + absorbing DFlash2 taps...',13,10,0
k_q4_gen_hdr:       db '--- Qwen4-35B-A3B-EXL3-INT8 + DFlash2 Output ---',13,10,0
k_q4_gen_end:       db '------------------------------------------------',13,10,0
k_q4_stat_tok:      db 'QWEN4-EXL3: Decoded tokens=',0
k_q4_stat_tps:      db ' speed=',0
k_q4_stat_unit:     db ' tok/s',0
k_q4_stat_steps:    db ' steps=',0
k_df_stat_pl:       db ' pl=',0
k_q4_stat_acc:      db ' AL=',0
k_q4_stat_ms:       db ' ms/step=',0
k_q4_stat_msu:      db ' ms',0
k_df_stat_brk:      db ' (us/step: draft=',0
k_df_stat_abs:      db ' absorb=',0
k_df_stat_ver:      db ' verify=',0
k_q4_pass:          db '*** QWEN4-EXL3-INT8 BAREMETAL PASS ***',13,10,0
k_q4_no_shards:     db 'QWEN4-EXL3: Drives or ::/TOK.BIN not attached (M0/M1/M2 probe-only mode)',13,10,0
k_q4_fatal:         db 'QWEN4-EXL3 FATAL code=0x',0
k_df_to_hdr:        db 13,10,'[FENCE TO] got=',0
k_df_to_exp:        db ' exp=',0
k_df_to_rptr:       db ' rptr=',0
k_df_to_wptr:       db ' wptr=',0

%macro Q4_INCBIN_K 2
align 64, db 0
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

Q4_INCBIN_K q4_bk_gemv_q8,           "build/qwen4_exl3_k/k_gemv_q8.bin"
Q4_INCBIN_K q4_bk_gemv_f32,          "build/qwen4_exl3_k/k_gemv_f32.bin"
Q4_INCBIN_K q4_bk_gemv_bf16,         "build/qwen4_exl3_k/k_gemv_bf16.bin"
Q4_INCBIN_K q4_bk_hc_norm,           "build/qwen4_exl3_k/k_hc_norm.bin"
Q4_INCBIN_K q4_bk_hc_pre_mix,        "build/qwen4_exl3_k/k_hc_pre_mix.bin"
Q4_INCBIN_K q4_bk_hc_combine,        "build/qwen4_exl3_k/k_hc_combine.bin"
Q4_INCBIN_K q4_bk_hc_comb_norm,      "build/qwen4_exl3_k/k_hc_comb_norm.bin"
Q4_INCBIN_K q4_bk_ple_gate,          "build/qwen4_exl3_k/k_ple_gate.bin"
Q4_INCBIN_K q4_bk_ple_conv,          "build/qwen4_exl3_k/k_ple_conv_add.bin"
Q4_INCBIN_K q4_bk_conv4_silu,        "build/qwen4_exl3_k/k_conv4_silu.bin"
Q4_INCBIN_K q4_bk_qk_norm_rope,      "build/qwen4_exl3_k/k_qk_norm_rope.bin"
Q4_INCBIN_K q4_bk_gqa_gate,          "build/qwen4_exl3_k/k_gqa_gate.bin"
Q4_INCBIN_K q4_bk_moe_router,        "build/qwen4_exl3_k/k_moe_router.bin"
Q4_INCBIN_K q4_bk_swiglu,            "build/qwen4_exl3_k/k_swiglu.bin"
Q4_INCBIN_K q4_bk_scale_silu,        "build/qwen4_exl3_k/k_scale_silu.bin"
Q4_INCBIN_K q4_bk_init_hc,           "build/qwen4_exl3_k/k_init_hc.bin"
Q4_INCBIN_K q4_bk_quant_q8_1,        "build/qwen4_exl3_k/k_quant_q8_1.bin"
Q4_INCBIN_K q4_bk_copy_f32,          "build/qwen4_exl3_k/k_copy_f32.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8,        "build/qwen4_exl3_k/k_gemv_q8_b8.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_fast,   "build/qwen4_exl3_k/k_gemv_q8_b8_fast.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_k256,   "build/qwen4_exl3_k/k_gemv_q8_b8_k256.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_k8192,  "build/qwen4_exl3_k/k_gemv_q8_b8_k8192.bin"
Q4_INCBIN_K q4_bk_gemv_f32_b8,       "build/qwen4_exl3_k/k_gemv_f32_b8.bin"
Q4_INCBIN_K q4_bk_gemv_bf16_b8,      "build/qwen4_exl3_k/k_gemv_bf16_b8.bin"
Q4_INCBIN_K q4_bk_gemv_bf16_b8_fast, "build/qwen4_exl3_k/k_gemv_bf16_b8_fast.bin"
Q4_INCBIN_K q4_bk_conv4_b8,          "build/qwen4_exl3_k/k_conv4_silu_b8.bin"
Q4_INCBIN_K q4_bk_delta128_b8_sparse,"build/qwen4_exl3_k/k_delta128_b8_sparse.bin"
Q4_INCBIN_K q4_bk_gqa_gate_fast,     "build/qwen4_exl3_k/k_gqa_gate_fast.bin"
Q4_INCBIN_K q4_bk_hc_up_mix_b8,      "build/qwen4_exl3_k/k_hc_up_mix_b8.bin"
Q4_INCBIN_K q4_bk_ple_conv_b8,       "build/qwen4_exl3_k/k_ple_conv_add_b8.bin"
Q4_INCBIN_K q4_bk_router_dedup_b8,   "build/qwen4_exl3_k/k_router_dedup_b8.bin"
Q4_INCBIN_K q4_bk_delta128_f32,      "build/qwen4_exl3_k/k_delta128_f32.bin"
Q4_INCBIN_K q4_bk_gdn_norm_gate_f32, "build/qwen4_exl3_k/k_gdn_norm_gate_f32.bin"
Q4_INCBIN_K q4_bk_moe_dedup_b1,      "build/qwen4_exl3_k/k_moe_dedup_b1.bin"
Q4_INCBIN_K q4_bk_exl3_i8_k4_b8,     "build/qwen4_exl3_k/k_exl3_i8_k4_b8.bin"
Q4_INCBIN_K q4_bk_exl3_i8_k6_b8,     "build/qwen4_exl3_k/k_exl3_i8_k6_b8.bin"
Q4_INCBIN_K q4_bk_exl3_i8_moe_gu_k4, "build/qwen4_exl3_k/k_exl3_i8_moe_gu_k4_b8.bin"
Q4_INCBIN_K q4_bk_exl3_i8_moe_dn_k4, "build/qwen4_exl3_k/k_exl3_i8_moe_dn_k4_b8.bin"
Q4_INCBIN_K q4_bk_reduce_split_u,    "build/qwen4_exl3_k/k_reduce_split_u.bin"
Q4_INCBIN_K q4_bk_reduce_split_k,    "build/qwen4_exl3_k/k_reduce_split_k.bin"
Q4_INCBIN_K q4_bk_head_screen_2bit,  "build/qwen4_exl3_k/k_head_screen_2bit_b8_wmma.bin"
Q4_INCBIN_K q4_bk_head_pick_toph,    "build/qwen4_exl3_k/k_head_pick_toph.bin"
Q4_INCBIN_K q4_bk_head_verify_q4_0_b8,"build/qwen4_exl3_k/k_head_verify_rows_q4_0_b8.bin"
Q4_INCBIN_K df_bk_quant_q8,          "build/qwen4_exl3_k/k_df_quant_q8_1.bin"
Q4_INCBIN_K df_bk_swiglu,            "build/qwen4_exl3_k/k_df_swiglu.bin"
Q4_INCBIN_K df_bk_rmsnorm,           "build/qwen4_exl3_k/k_df_rmsnorm.bin"
Q4_INCBIN_K df_bk_dyn_conv,          "build/qwen4_exl3_k/k_df_dyn_conv.bin"
Q4_INCBIN_K df_bk_qk_rope,           "build/qwen4_exl3_k/k_df_qk_norm_rope.bin"
Q4_INCBIN_K df_bk_causal_gqa,        "build/qwen4_exl3_k/k_df_causal_gqa.bin"
Q4_INCBIN_K df_bk_gemv_q8_b8,        "build/qwen4_exl3_k/k_df_gemv_q8_b8.bin"
Q4_INCBIN_K df_bk_topk16_s2_r128,    "build/qwen4_exl3_k/k_df_topk16_s2_r128.bin"
Q4_INCBIN_K df_bk_wmma_fp4_b8,       "build/qwen4_exl3_k/k_df_wmma_fp4_b8.bin"
Q4_INCBIN_K df_bk_gqa_splitkv,       "build/qwen4_exl3_k/k_df_causal_gqa_splitkv.bin"
Q4_INCBIN_K df_bk_gqa_reduce,        "build/qwen4_exl3_k/k_df_gqa_reduce.bin"
Q4_INCBIN_K df_bk_head_verify_chunk, "build/qwen4_exl3_k/k_head_verify_topk16_chunk_q4_0_b7.bin"
Q4_INCBIN_K q4_bk_hc_comb_norm_red16,"build/qwen4_exl3_k/k_hc_comb_norm_red16.bin"
Q4_INCBIN_K q4_bk_exl3_fwht_q8_b8,   "build/qwen4_exl3_k/k_exl3_fwht_q8_b8.bin"
Q4_INCBIN_K q4_bk_exl3_i8_k4_b8_preq,"build/qwen4_exl3_k/k_exl3_i8_k4_b8_preq.bin"
Q4_INCBIN_K q4_bk_exl3_i8_k6_b8_preq,"build/qwen4_exl3_k/k_exl3_i8_k6_b8_preq.bin"
Q4_INCBIN_K q4_bk_exl3_moe_fwht_q8_b8,"build/qwen4_exl3_k/k_exl3_moe_fwht_q8_b8.bin"
Q4_INCBIN_K q4_bk_exl3_i8_moe_gu_preq,"build/qwen4_exl3_k/k_exl3_i8_moe_gu_k4_b8_preq.bin"

; Freestanding 64-core Zen 5 AVX-512 VNNI DFlash2 CPU Drafter flat PIC binary
align 64, db 0
df_cpu_bm_blob:
    incbin "build/dflash2_cpu_bm.bin"
