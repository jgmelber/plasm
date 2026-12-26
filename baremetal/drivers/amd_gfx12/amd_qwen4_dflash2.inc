; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; drivers/amd_gfx12/amd_qwen4_dflash2.inc - Zero-Linux Bare-Metal Qwen4-35B-A3B
; + DFlash2 (B=8 Block Drafting) Engine on AMD RDNA4 (gfx1201)
;
; Pure x86-64 NASM (100% RIP-relative PIC) + 60 Hand-Assembled RDNA4 Wave32
; DP4A Kernels. Zero Linux, zero amdgpu.ko, zero ROCm, zero libc.
; ============================================================================

; --- GGML Quantization Type IDs ---
%define Q4_GGML_TYPE_F32        0
%define Q4_GGML_TYPE_F16        1
%define Q4_GGML_TYPE_Q8_0       8
%define Q4_GGML_TYPE_Q4_K       12
%define Q4_GGML_TYPE_Q5_K       13
%define Q4_GGML_TYPE_Q6_K       14
%define Q4_GGML_TYPE_IQ4_NL     20
%define Q4_GGML_TYPE_IQ4_XS     23
%define Q4_GGML_TYPE_BF16       30

; --- Qwen4-35B-A3B + DFlash2 Fixed Architecture Dimensions ---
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

%define DF_MASK_TOK_ID          248077
%define DF_CB_STRIDE_BYTES      127139840   ; 248320 * 256 * 2 (BF16)
%define DF_CB_TOTAL_BYTES       254279680   ; 2 * DF_CB_STRIDE_BYTES

%define Q4_READ_CHUNK           (16 * 1024 * 1024)
%define Q4_MAX_TENSORS          1024
%define Q4_MAX_META             128
%define Q4_HT_SIZE              524288
%define Q4_HT_MASK              524287
%define Q4_FIB_MULT_64          0x9E3779B97F4A7C15
%define Q4_MAX_BATCH_DISPS      1400        ; full B=8 verify (~912 disps) fits in 1 kick!
%define Q4_USE_PREBAKED_IB      1           ; 1 = Pre-baked PACKET3_INDIRECT_BUFFER replay

; --- VRAM Layout inside 26 GiB Flat Huge-Page Window (VA = M2_VA_BASE + off) ---
%define Q4_VRAM_ARENA_OFF       0x02000000  ; 4 MiB: 63 kernels + host exchange + 2 MiB kernarg ring
%define Q4_VRAM_IB_OFF          0x02400000  ; 4 MiB: 9x pre-baked Verify B=8 IBs (128K PM4 + 256K KA / slot)
%define Q4_IB_SLOT_STRIDE       0x00060000  ; 384 KiB per slot (9 slots = 3.375 MiB)
%define Q4_IB_KA_OFFSET         0x00020000  ; 128 KiB PM4 IB followed by 256 KiB static kernarg table
%define DF_VRAM_IB_OFF          0x02780000  ; 320 KiB: 5x pre-baked DFlash2 Draft B=8 IBs (32K PM4 + 32K KA / mode)
%define DF_IB_SLOT_STRIDE       0x00010000  ; 64 KiB per mode (modes 0..4: L<=64, 128, 256, 1024, >1024)
%define DF_IB_KA_OFFSET         0x00008000  ; 32 KiB PM4 IB followed by 32 KiB static kernarg table
%define Q4_VRAM_STATE_OFF       0x04000000  ; 768 MiB: 9x 64 MiB checkpoint slots + 88 MiB KV + B=8 acts
%define DF_VRAM_STATE_OFF       0x34000000  ; 32 MiB: 20 MiB DFlash2 KV ring + taps + scratch + topk partials
%define DF_VRAM_WEIGHTS_OFF     0x36000000  ; 288 MiB: dflash2_q8_0.bin (272 MiB)
%define Q4_VRAM_ROUTERS_OFF     0x48000000  ; 48 MiB: 40x BF16 MoE routers (40 MiB)
%define Q4_VRAM_Q4_TRUNK_OFF    0x4B000000  ; 1152 MiB: Q4_0 trunk + full 248K output.weight (1077 MiB)
%define Q4_VRAM_W2BIT_OFF       0x93000000  ; 144 MiB: 135.1 MB Lloyd-Max 2-bit head_screen shadow (1940 x 69632B)
%define Q4_VRAM_WEIGHTS_OFF     0x9C000000  ; ~21.70 GiB Shard 1 weights (end ~24.14 GiB < 26 GiB!)

; --- Offsets inside Q4_VRAM_ARENA_OFF (4 MiB) ---
; Kernels 0..65 get 8 KiB slots (or 12 KiB for 3 MoE GU inline-Q8 kernels) -> 0x00000..0x87FFF (< 768 KiB)
%define Q4_SLOT_HOST_EMB        0x0C0000    ; float[8 * 2048] (64 KiB)
%define Q4_SLOT_HOST_PLE        0x0D0000    ; float[8 * 2048] (64 KiB)
%define Q4_SLOT_HOST_ARGMAX     0x0E0000    ; u32[8]
%define DF_SLOT_HOST_TOPK_VAL   0x0E1000    ; float[7 * 16] (448 B)
%define DF_SLOT_HOST_TOPK_IDX   0x0E2000    ; u32[7 * 16]   (448 B)
%define Q4_SLOT_KERNARG         0x100000    ; 2 MiB (16384 x 128B kernarg ring)

; --- Kernel Table Indices (0..59) ---
%define Q4_KID_GEMV_Q8              0
%define Q4_KID_GEMV_F32             1
%define Q4_KID_GEMV_BF16            2
%define Q4_KID_GEMV_Q4_0            3
%define Q4_KID_MOE_Q4K              4
%define Q4_KID_MOE_Q5K              5
%define Q4_KID_MOE_Q6K              6
%define Q4_KID_MOE_IQ4XS            7
%define Q4_KID_HC_NORM              8
%define Q4_KID_HC_PRE_MIX           9
%define Q4_KID_HC_COMBINE           10
%define Q4_KID_HC_COMB_NORM         11
%define Q4_KID_PLE_GATE             12
%define Q4_KID_PLE_CONV_ADD         13
%define Q4_KID_CONV4_SILU           14
%define Q4_KID_DELTA128             15
%define Q4_KID_QK_NORM_ROPE         16
%define Q4_KID_GQA_GATE             17
%define Q4_KID_MOE_ROUTER           18
%define Q4_KID_SWIGLU               19
%define Q4_KID_SCALE_SILU           20
%define Q4_KID_ARGMAX_S1            21
%define Q4_KID_ARGMAX_S2            22
%define Q4_KID_INIT_HC              23
%define Q4_KID_QUANT_Q8_1           24
%define Q4_KID_COPY_F32             25
%define Q4_KID_GDN_NORM_GATE_Q8     26
%define Q4_KID_ARGMAX_PARTIALS      27
%define Q4_KID_GEMV_Q4_0_B8         28
%define Q4_KID_GEMV_Q4_0_B8_FAST    29
%define Q4_KID_GEMV_Q4_0_B8_K512    30
%define Q4_KID_GEMV_Q8_B8           31
%define Q4_KID_GEMV_Q8_B8_FAST      32
%define Q4_KID_GEMV_Q8_B8_K256      33
%define Q4_KID_GEMV_Q8_B8_K8192     34
%define Q4_KID_GEMV_F32_B8          35
%define Q4_KID_GEMV_BF16_B8         36
%define Q4_KID_GEMV_BF16_B8_FAST    37
%define Q4_KID_CONV4_SILU_B8        38
%define Q4_KID_DELTA128_B8_FAST     39
%define Q4_KID_GQA_GATE_FAST        40
%define Q4_KID_HC_UP_MIX_B8         41
%define Q4_KID_PLE_CONV_ADD_B8      42
%define Q4_KID_SHEXP_GU_Q4_0_B8     43
%define Q4_KID_ROUTER_DEDUP_B8      44
%define Q4_KID_MOE_GU_Q4K_B8_SR     45
%define Q4_KID_MOE_GU_Q5K_B8_SR     46
%define Q4_KID_MOE_GU_IQ4XS_B8_SR   47
%define Q4_KID_MOE_DN_Q5K_B8        48
%define Q4_KID_MOE_DN_Q6K_B8        49
%define Q4_KID_LMHEAD_B8_R128       50
%define DF_KID_QUANT_Q8             51
%define DF_KID_SWIGLU               52
%define DF_KID_RMSNORM              53
%define DF_KID_DYN_CONV             54
%define DF_KID_QK_ROPE              55
%define DF_KID_CAUSAL_GQA           56
%define DF_KID_GEMV_Q8_B8           57
%define DF_KID_LMHEAD_B7_TOPK16     58
%define DF_KID_TOPK16_S2_R128       59
%define Q4_KID_HEAD_SCREEN_2BIT     60
%define Q4_KID_HEAD_PICK_TOP4X64    61
%define Q4_KID_HEAD_VERIFY_Q4_0_B8  62
%define DF_KID_WMMA_FP4_B8          63
%define DF_KID_GQA_SPLITKV          64
%define DF_KID_GQA_REDUCE           65
%define DF_KID_HEAD_VERIFY_TOPK16   66
%define Q4_KID_DELTA128_B8_SPARSE   67
%define Q4_KID_HEAD_PICK_TOPH       68
%define DF_KID_HEAD_VERIFY_CHUNK    69

; --- Offsets inside Q4_VRAM_STATE_OFF (768 MiB, exact match to qwen4_consts.inc) ---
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
%define Q4_ACT_EXP_UP           0x2A380000  ; float[8 * 8 * 512]
%define Q4_ACT_MOE_OUT          0x2A3A0000  ; float[8 * 2048]
%define Q4_ACT_SHEXP_OUT        0x2A3B0000  ; float[8 * 2048]
%define Q4_ACT_SHEXP_GATE       0x2A3C0000  ; float[8 * 4]
%define Q4_ACT_SHEXP_G          0x2A3C4000  ; float[8 * 512]
%define Q4_ACT_SHEXP_U          0x2A3C8000  ; float[8 * 512]
%define Q4_ACT_XN_Q8            0x2A3D0000  ; Q8_1[8 * 8192]
%define Q4_ACT_LO_Q8            0x2A3E8000  ; Q8_1[8 * 256]
%define Q4_ACT_CUR_Q8           0x2A3EC000  ; Q8_1[8 * 2048]
%define Q4_ACT_MIX_Q8           0x2A3F4000  ; Q8_1[8 * 4096]
%define Q4_ACT_SHEXP_G_Q8       0x2A400000  ; Q8_1[8 * 512]
%define Q4_ACT_EXP_G_Q8         0x2A404000  ; Q8_1[8 * 8 * 512]
%define Q4_ACT_LOGITS           0x2A500000  ; float[248320] (prefill B=1)
%define Q4_ACT_ARGMAX_VAL       0x2AD00000  ; float[8 * 2048]
%define Q4_ACT_ARGMAX_IDX       0x2AD10000  ; u32[8 * 2048]
%define Q4_ACT_HOT_ROWS         0x2AD20000  ; u32[8 * 256] (8 KiB)
%define Q4_ACT_HEAD_OVAL        0x2AD24000  ; float[8] (32 B)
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
%define DF_ST_TOPK_PVAL         0x1640000   ; 7 * 1940 * 16 * 4 = 849 KiB (< 1 MiB)
%define DF_ST_TOPK_PIDX         0x1740000   ; 7 * 1940 * 16 * 4 = 849 KiB (< 1 MiB)
%define DF_ST_XIN_F32           0x1840000   ; 64 KiB (FP32 dyn_conv out for FP4 WMMA)
%define DF_ST_ATT_F32           0x1850000   ; 64 KiB (FP32 GQA out for FP4 WMMA)
%define DF_ST_MLP_F32           0x1860000   ; 192 KiB (FP32 SwiGLU out for FP4 WMMA)
%define DF_ST_GQA_PACC          0x1900000   ; 2 MiB (Split-KV partial_acc, up to 32 splits)
%define DF_ST_GQA_PML           0x1B00000   ; 64 KiB (Split-KV partial_ml)

; --- Structs ---
struc Q4Layer
    .hc_attn_norm:          resq 1      ; +0x00
    .hc_attn_down_inject:   resq 1      ; +0x08
    .hc_attn_up:            resq 1      ; +0x10
    .hc_ffn_norm:           resq 1      ; +0x18
    .hc_ffn_down_inject:    resq 1      ; +0x20
    .hc_ffn_up:             resq 1      ; +0x28
    .attn_q:                resq 1      ; +0x30
    .attn_k:                resq 1      ; +0x38
    .attn_v:                resq 1      ; +0x40
    .attn_out:              resq 1      ; +0x48
    .attn_q_norm:           resq 1      ; +0x50
    .attn_k_norm:           resq 1      ; +0x58
    .ssm_norm:              resq 1      ; +0x60
    .ffn_gate_inp:          resq 1      ; +0x68
    .ffn_gate_exps:         resq 1      ; +0x70
    .ffn_up_exps:           resq 1      ; +0x78
    .ffn_down_exps:         resq 1      ; +0x80
    .ffn_gate_inp_shexp:    resq 1      ; +0x88
    .ffn_gate_shexp:        resq 1      ; +0x90
    .ffn_up_shexp:          resq 1      ; +0x98
    .ffn_down_shexp:        resq 1      ; +0xA0
    .t_gate_exps:           resd 1      ; +0xA8
    .t_up_exps:             resd 1      ; +0xAC
    .t_down_exps:           resd 1      ; +0xB0
    .is_full_attn:          resd 1      ; +0xB4
    .stride_gate_exp:       resq 1      ; +0xB8
    .stride_up_exp:         resq 1      ; +0xC0
    .stride_down_exp:       resq 1      ; +0xC8
    .state_idx:             resd 1      ; +0xD0
    .pad:                   resb 44
endstruc

struc Q4GGTensor
    .name:      resq 1
    .k:         resd 1
    .n:         resd 1
    .experts:   resd 1
    .type:      resd 1
    .offset:    resq 1
    .bytes:     resq 1
endstruc

; ============================================================================
; Console helper: q4_print_dec(rax = u64) & q4_print_fixed2(rax = val * 100)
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
; 1. Pre-ExitBootServices 4-Drive UEFI BlockIO Loader
;    Identifies & streams:
;      - Shard 1 GGUF (22.6 GiB, 'GGUF' v3, > 20 GiB)
;      - Shard 2 GGUF (11.5 GiB, 'GGUF' v3, 4..20 GiB)
;      - DFlash2 Q8_0 weights (272 MiB, 'DFLASH2\0')
;      - DFlash2 BF16 codebooks (243 MiB, exact 254,279,680 B)
; ============================================================================
amd_qwen4_load_shards_uefi:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [q4_s1_pa],0
    mov qword [q4_s1_size],0
    mov qword [q4_s2_pa],0
    mov qword [q4_s2_size],0
    mov qword [df_w_pa],0
    mov qword [df_w_size],0
    mov qword [df_cb_pa],0
    mov qword [df_cb_size],0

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

    ; Check GGUF v3 (Shard 1 or Shard 2)
    cmp dword [q4_sb_buf+0],0x46554747
    jne .chk_dfw
    cmp dword [q4_sb_buf+4],3
    jne .bio_next
    mov rcx,0x500000000
    cmp r15,rcx
    ja .is_s1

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

.is_s1:
    cmp qword [q4_s1_pa],0
    jne .bio_next
    say k_q4_load_s1
    mov rax,r15
    shr rax,20
    call q4_print_dec
    say k_q4_mib
    lea rdi,[q4_s1_pa]
    mov [q4_s1_size],r15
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
    cmp qword [q4_s1_pa],0
    je .done
    cmp qword [q4_s2_pa],0
    je .done
    cmp qword [df_w_pa],0
    je .done
    cmp qword [df_cb_pa],0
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
; 2. GGUF v3 Parser, VRAM Weight Uploader, Q4_0 Trunk & BF16 Routers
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

q4_gg_find_tensor:
    push rbx
    push rsi
    mov rcx,[q4_tensor_count]
    lea rbx,[q4_tensors]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx+Q4GGTensor.name]
    push rcx
    call q4_gg_equal
    pop rcx
    je .found
    add rbx,Q4GGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax,rbx
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

q4_gg_find_tensor_req:
    push rdi
    call q4_gg_find_tensor
    test rax,rax
    jz .miss
    add rsp,8
    ret
.miss:
    pop rdi
    call puts
    call nl
    mov rdi,0xDEAD0001
    jmp q4_fatal

q4_build_blk_name:
    mov eax,edi
    lea rdi,[q4_name_buf]
    mov dword [rdi],'blk.'
    add rdi,4
    cmp eax,10
    jb .one
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
.cp:
    lodsb
    stosb
    test al,al
    jnz .cp
    lea rdi,[q4_name_buf]
    ret

q4_calc_row_bytes:
    cmp eax,Q4_GGML_TYPE_F32
    je .f32
    cmp eax,Q4_GGML_TYPE_F16
    je .f16
    cmp eax,Q4_GGML_TYPE_BF16
    je .f16
    cmp eax,Q4_GGML_TYPE_Q8_0
    je .q8
    cmp eax,Q4_GGML_TYPE_Q4_K
    je .q4k
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_Q6_K
    je .q6k
    cmp eax,Q4_GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xDEAD0002
    jmp q4_fatal
.f32:
    mov eax,ecx
    shl rax,2
    ret
.f16:
    mov eax,ecx
    shl rax,1
    ret
.q8:
    mov eax,ecx
    shr eax,5
    imul rax,rax,34
    ret
.q4k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,144
    ret
.q5k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,176
    ret
.q6k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,210
    ret
.iq4xs:
    mov eax,ecx
    shr eax,8
    imul rax,rax,136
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
    shl rcx,3
    add rsi,rcx
    add rsi,12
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

    ; 1. Parse Shard 1 GGUF v3 header
    mov rsi,[q4_s1_pa]
    lodsd
    cmp eax,0x46554747
    jne .bad
    lodsd
    cmp eax,3
    jne .bad
    lodsq
    cmp rax,Q4_MAX_TENSORS
    ja .bad
    mov [q4_tensor_count],rax
    lodsq
    cmp rax,Q4_MAX_META
    ja .bad
    mov [q4_meta_count],rax

    mov r14,rax
    lea r15,[q4_meta_tbl]
.meta_lp:
    test r14,r14
    jz .tensors_go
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
    jmp .m_next
.m_strs:
    test rcx,rcx
    jz .m_next
    call q4_gg_skip_str
    dec rcx
    jmp .m_strs
.m_next:
    add r15,16
    dec r14
    jmp .meta_lp

.tensors_go:
    mov r14,[q4_tensor_count]
    lea r15,[q4_tensors]
.t_lp:
    test r14,r14
    jz .data_align
    mov [r15+Q4GGTensor.name],rsi
    call q4_gg_skip_str
    lodsd
    mov ecx,eax
    mov dword [r15+Q4GGTensor.n],1
    mov dword [r15+Q4GGTensor.experts],1
    xor edi,edi
.t_dim:
    lodsq
    mov [r15+Q4GGTensor.k+rdi*4],eax
    inc edi
    dec ecx
    jnz .t_dim
    lodsd
    mov [r15+Q4GGTensor.type],eax
    lodsq
    mov [r15+Q4GGTensor.offset],rax
    add r15,Q4GGTensor_size
    dec r14
    jmp .t_lp

.data_align:
    mov rax,rsi
    sub rax,[q4_s1_pa]
    add rax,31
    and rax,-32
    add rax,[q4_s1_pa]
    mov [q4_s1_data],rax

    lea rdi,[k_q4_ple_mult]
    call q4_gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[q4_ple_mult]
    mov ecx,3
    rep movsq

    lea rdi,[k_q4_ple_off]
    call q4_gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[q4_ple_off]
    mov ecx,16
    rep movsq

    lea rdi,[k_q4_ple_voc]
    call q4_gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[q4_ple_voc]
    mov ecx,16
    rep movsq

    ; 2. Upload Shard 1 active weights [0 .. token_embd.offset) -> BAR0 WC VRAM
    lea rdi,[t_q4_tok_embd]
    call q4_gg_find_tensor_req
    mov rbx,[rax+Q4GGTensor.offset]
    mov rdx,[q4_s1_data]
    add rdx,rbx
    mov [q4_tok_embd_host],rdx

    say k_q4_uploading
    mov rax,rbx
    shr rax,20
    call q4_print_dec
    say k_q4_mib

    mov rdi,[gpu_bar0]
    mov rax,Q4_VRAM_WEIGHTS_OFF
    add rdi,rax
    mov rsi,[q4_s1_data]
    mov r14,rbx
    xor r15d,r15d
.up_lp:
    test r14,r14
    jz .up_done
    mov rcx,0x10000000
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

    ; 2b. Upload DFlash2 weights (FP4_G16 160 MiB or Q8_0 272 MiB) -> BAR0 WC VRAM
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
    sfence
    call amd_hdp_flush

    ; 3. Parse Shard 2 data_start (per_layer_token_embd.weight in UEFI RAM)
    mov rdi,[q4_s2_pa]
    call q4_parse_gguf_data_start
    mov [q4_ple_table_host],rax

    say k_q4_uploaded

    ; 4. Resolve global tensor GPU VAs
    mov r12,[q4_weights_va]

%macro Q4_RESOLVE_GLOBAL 2
    lea rdi,[%1]
    call q4_gg_find_tensor_req
    mov rax,[rax+Q4GGTensor.offset]
    add rax,r12
    mov [%2],rax
%endmacro

    Q4_RESOLVE_GLOBAL t_q4_output,      q4_output_w
    Q4_RESOLVE_GLOBAL t_q4_out_hc_norm, q4_out_hc_norm
    Q4_RESOLVE_GLOBAL t_q4_out_hc_down, q4_out_hc_down
    Q4_RESOLVE_GLOBAL t_q4_out_hc_up,   q4_out_hc_up
    Q4_RESOLVE_GLOBAL t_q4_ple_key,     q4_ple_key
    Q4_RESOLVE_GLOBAL t_q4_ple_val,     q4_ple_val
    Q4_RESOLVE_GLOBAL t_q4_ple_nk,      q4_ple_nk
    Q4_RESOLVE_GLOBAL t_q4_ple_nq,      q4_ple_nq
    Q4_RESOLVE_GLOBAL t_q4_ple_nc,      q4_ple_nc
    Q4_RESOLVE_GLOBAL t_q4_ple_conv,    q4_ple_conv

    ; 5. Resolve all 40 trunk layers (0..39)
    xor r13d,r13d
    xor r14d,r14d                       ; gdn_idx = 0..29
    xor r15d,r15d                       ; attn_idx = 0..9
    lea rbx,[q4_layers]

.layer_lp:
%macro Q4_RESOLVE_BLK 2
    mov edi,r13d
    lea rsi,[%1]
    call q4_build_blk_name
    call q4_gg_find_tensor_req
    mov rdx,[rax+Q4GGTensor.offset]
    add rdx,r12
    mov [rbx+%2],rdx
%endmacro

    Q4_RESOLVE_BLK s_q4_hc_an,     Q4Layer.hc_attn_norm
    Q4_RESOLVE_BLK s_q4_hc_adi,    Q4Layer.hc_attn_down_inject
    Q4_RESOLVE_BLK s_q4_hc_au,     Q4Layer.hc_attn_up
    Q4_RESOLVE_BLK s_q4_hc_fn,     Q4Layer.hc_ffn_norm
    Q4_RESOLVE_BLK s_q4_hc_fdi,    Q4Layer.hc_ffn_down_inject
    Q4_RESOLVE_BLK s_q4_hc_fu,     Q4Layer.hc_ffn_up

    mov eax,r13d
    and eax,3
    cmp eax,3
    je .is_full

    mov dword [rbx+Q4Layer.is_full_attn],0
    mov [rbx+Q4Layer.state_idx],r14d
    inc r14d
    Q4_RESOLVE_BLK s_q4_qkv_gate,  Q4Layer.attn_q
    Q4_RESOLVE_BLK s_q4_ssm_ba,    Q4Layer.attn_k
    Q4_RESOLVE_BLK s_q4_ssm_conv,  Q4Layer.attn_v
    Q4_RESOLVE_BLK s_q4_ssm_out,   Q4Layer.attn_out
    Q4_RESOLVE_BLK s_q4_ssm_dt,    Q4Layer.attn_q_norm
    Q4_RESOLVE_BLK s_q4_ssm_a,     Q4Layer.attn_k_norm
    Q4_RESOLVE_BLK s_q4_ssm_norm,  Q4Layer.ssm_norm
    jmp .do_moe

.is_full:
    mov dword [rbx+Q4Layer.is_full_attn],1
    mov [rbx+Q4Layer.state_idx],r15d
    inc r15d
    Q4_RESOLVE_BLK s_q4_attn_q,    Q4Layer.attn_q
    Q4_RESOLVE_BLK s_q4_attn_k,    Q4Layer.attn_k
    Q4_RESOLVE_BLK s_q4_attn_v,    Q4Layer.attn_v
    Q4_RESOLVE_BLK s_q4_attn_o,    Q4Layer.attn_out
    Q4_RESOLVE_BLK s_q4_attn_qn,   Q4Layer.attn_q_norm
    Q4_RESOLVE_BLK s_q4_attn_kn,   Q4Layer.attn_k_norm

.do_moe:
    Q4_RESOLVE_BLK s_q4_ffn_ginp,  Q4Layer.ffn_gate_inp
    Q4_RESOLVE_BLK s_q4_ffn_shinp, Q4Layer.ffn_gate_inp_shexp
    Q4_RESOLVE_BLK s_q4_ffn_shg,   Q4Layer.ffn_gate_shexp
    Q4_RESOLVE_BLK s_q4_ffn_shu,   Q4Layer.ffn_up_shexp
    Q4_RESOLVE_BLK s_q4_ffn_shd,   Q4Layer.ffn_down_shexp

    mov edi,r13d
    lea rsi,[s_q4_ffn_gexp]
    call q4_build_blk_name
    call q4_gg_find_tensor_req
    mov rdx,[rax+Q4GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_gate_exps],rdx
    mov ecx,[rax+Q4GGTensor.k]
    mov edx,[rax+Q4GGTensor.n]
    mov eax,[rax+Q4GGTensor.type]
    mov [rbx+Q4Layer.t_gate_exps],eax
    push rdx
    call q4_calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_gate_exp],rax

    mov edi,r13d
    lea rsi,[s_q4_ffn_uexp]
    call q4_build_blk_name
    call q4_gg_find_tensor_req
    mov rdx,[rax+Q4GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_up_exps],rdx
    mov ecx,[rax+Q4GGTensor.k]
    mov edx,[rax+Q4GGTensor.n]
    mov eax,[rax+Q4GGTensor.type]
    mov [rbx+Q4Layer.t_up_exps],eax
    push rdx
    call q4_calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_up_exp],rax

    mov edi,r13d
    lea rsi,[s_q4_ffn_dexp]
    call q4_build_blk_name
    call q4_gg_find_tensor_req
    mov rdx,[rax+Q4GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_down_exps],rdx
    mov ecx,[rax+Q4GGTensor.k]
    mov edx,[rax+Q4GGTensor.n]
    mov eax,[rax+Q4GGTensor.type]
    mov [rbx+Q4Layer.t_down_exps],eax
    push rdx
    call q4_calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_down_exp],rax

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,Q4_N_LAYER
    jb .layer_lp

    ; 6. Repack heavy non-MoE trunk Q8_0 projections + full 248K output.weight -> Q4_0
    mov r14,[gpu_bar0]
    add r14,Q4_VRAM_Q4_TRUNK_OFF
    mov r15,M2_VA_BASE
    add r15,Q4_VRAM_Q4_TRUNK_OFF

    xor r13d,r13d
    lea rbx,[q4_layers]
.rp_lp:
%macro Q4_REPACK_FIELD 2
    mov rsi,[rbx+%1]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]
    mov rdi,r14
    mov [rbx+%1],r15
    mov rcx,(%2)
    call q4_repack_q8_to_q4
    add r14,((%2) * 18)
    add r15,((%2) * 18)
%endmacro

    cmp dword [rbx+Q4Layer.is_full_attn],0
    jne .rp_full
    Q4_REPACK_FIELD Q4Layer.attn_q,   (12288 * 64)
    Q4_REPACK_FIELD Q4Layer.attn_out, (2048 * 128)
    jmp .rp_shexp
.rp_full:
    Q4_REPACK_FIELD Q4Layer.attn_q,   (8192 * 64)
    Q4_REPACK_FIELD Q4Layer.attn_k,   (512 * 64)
    Q4_REPACK_FIELD Q4Layer.attn_v,   (512 * 64)
    Q4_REPACK_FIELD Q4Layer.attn_out, (2048 * 128)
.rp_shexp:
    Q4_REPACK_FIELD Q4Layer.ffn_gate_shexp, (512 * 64)
    Q4_REPACK_FIELD Q4Layer.ffn_up_shexp,   (512 * 64)
    Q4_REPACK_FIELD Q4Layer.ffn_down_shexp, (2048 * 16)

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,Q4_N_LAYER
    jb .rp_lp

    mov rsi,[q4_output_w]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]
    push rsi
    mov rdi,r14
    mov [q4_output_w],r15
    mov rcx,(Q4_N_VOCAB * 64)
    call q4_repack_q8_to_q4

    ; 6b. Build 135.1 MB Lloyd-Max 2-bit head_screen shadow (W_2bit) into VRAM
    say k_q4_build_w2bit
    pop rsi
    mov rdi,[gpu_bar0]
    mov rax,Q4_VRAM_W2BIT_OFF
    add rdi,rax
    mov rax,M2_VA_BASE
    mov rdx,Q4_VRAM_W2BIT_OFF
    add rax,rdx
    mov [q4_w2bit_va],rax
    call q4_build_w2bit_from_q8
    call nl

    ; 7. Convert 40 MoE routers (F32 -> BF16, 40 MiB) into BAR0 WC VRAM
    mov r14,[gpu_bar0]
    add r14,Q4_VRAM_ROUTERS_OFF
    mov r15,M2_VA_BASE
    add r15,Q4_VRAM_ROUTERS_OFF

    xor r13d,r13d
    lea rbx,[q4_layers]
.rtr_lp:
    mov rsi,[rbx+Q4Layer.ffn_gate_inp]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]
    mov rdi,r14
    mov [rbx+Q4Layer.ffn_gate_inp],r15
    mov ecx,(256 * 2048)
.rtr_cvt:
    mov eax,[rsi]
    add eax,0x8000
    shr eax,16
    mov [rdi],ax
    add rsi,4
    add rdi,2
    dec ecx
    jnz .rtr_cvt
    add r14,(256 * 2048 * 2)
    add r15,(256 * 2048 * 2)
    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,Q4_N_LAYER
    jb .rtr_lp

    ; Cache target embedding of <|MASK|> token (248077) once!
    mov edi,DF_MASK_TOK_ID
    lea rsi,[df_mask_emb]
    call q4_embed_token

    sfence
    call amd_hdp_flush

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.bad:
    mov rdi,0xDEAD0003
    jmp q4_fatal

q4_repack_q8_to_q4:
.q4_blk:
    xor eax,eax
    xor r8d,r8d
.q4_amax:
    movsx edx,byte [rsi+2+r8]
    mov r9d,edx
    sar r9d,31
    xor edx,r9d
    sub edx,r9d
    cmp edx,eax
    cmova eax,edx
    inc r8d
    cmp r8d,32
    jb .q4_amax

    test eax,eax
    jz .q4_zero

    movzx edx,word [rsi]
    vmovd xmm0,edx
    vcvtph2ps xmm0,xmm0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm0,xmm0,xmm2
    vmulss xmm0,xmm0,[q4_f_inv_7]
    vcvtps2ph xmm0,xmm0,0
    vmovd edx,xmm0
    mov [rdi],dx

    vmovss xmm1,[q4_f_7_0]
    vdivss xmm1,xmm1,xmm2

    xor r8d,r8d
.q4_pack:
    movsx edx,byte [rsi+2+r8]
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1
    vcvtss2si edx,xmm3
    add edx,8
    xor r9d,r9d
    cmp edx,0
    cmovl edx,r9d
    mov r9d,15
    cmp edx,15
    cmovg edx,r9d

    movsx r10d,byte [rsi+18+r8]
    vcvtsi2ss xmm3,xmm3,r10d
    vmulss xmm3,xmm3,xmm1
    vcvtss2si r10d,xmm3
    add r10d,8
    xor r9d,r9d
    cmp r10d,0
    cmovl r10d,r9d
    mov r9d,15
    cmp r10d,15
    cmovg r10d,r9d

    shl r10d,4
    or edx,r10d
    mov [rdi+2+r8],dl
    inc r8d
    cmp r8d,16
    jb .q4_pack
    jmp .q4_next

.q4_zero:
    mov word [rdi],0
    mov rax,0x8888888888888888
    mov [rdi+2],rax
    mov [rdi+10],rax

.q4_next:
    add rsi,34
    add rdi,18
    dec rcx
    jnz .q4_blk
    ret

; ----------------------------------------------------------------------------
; q4_build_w2bit_from_q8(rsi = host_q8_0_output_w, rdi = vram_w2bit_bar0)
; Builds chunk-transposed 4-level symmetric Lloyd-Max 2-bit W_2bit shadow
; (1940 chunks x 69,632 B = 135.1 MB; 16 groups x 4,352 B/group) using AVX1+F16C.
; Exact bit-for-bit match to k_head_screen_2bit_b8.asm & pack_exl3.py!
; ----------------------------------------------------------------------------
q4_build_w2bit_from_q8:
    push rbp
    mov rbp,rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp,-32
    sub rsp,640                         ; [rsp+0..511]=wg[128], [rsp+512..639]=codes[128]

    vbroadcastss ymm10,[q4_f_1_5]       ; 1.5f
    vxorps ymm11,ymm11,ymm11            ; 0.0f
    vbroadcastss ymm12,[q4_f_3_0]       ; 3.0f

    mov r13,rdi                         ; r13 = c_base (chunk base in BAR0)
    xor r12d,r12d                       ; r12 = nb (0..1939)
.nb_lp:
    xor r14d,r14d                       ; r14 = r_in (0..127)
.r_lp:
    xor r15d,r15d                       ; r15 = g (0..15)
.g_lp:
    ; 1. Dequantize 4 Q8_0 blocks (128 floats) into [rsp+0..511] & accumulate ss in ymm15
    vxorps ymm15,ymm15,ymm15
    xor ebx,ebx                         ; b = 0..3
.dq_blk:
    movzx eax,word [rsi]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    vbroadcastss ymm0,xmm0              ; ymm0 = d
    mov rdx,rbx
    shl rdx,7                           ; b * 128 bytes
%assign _k 0
%rep 4
    vpmovsxbd xmm1,[rsi + 2 + _k*8]
    vcvtdq2ps xmm1,xmm1
    vpmovsxbd xmm2,[rsi + 2 + _k*8 + 4]
    vcvtdq2ps xmm2,xmm2
    vinsertf128 ymm1,ymm1,xmm2,1
    vmulps ymm1,ymm1,ymm0
    vmovaps [rsp + rdx + _k*32],ymm1
    vmulps ymm2,ymm1,ymm1
    vaddps ymm15,ymm15,ymm2
%assign _k (_k + 1)
%endrep
    add rsi,34
    inc ebx
    cmp ebx,4
    jb .dq_blk

    ; Horizontal sum ymm15 -> xmm0 = ss
    vextractf128 xmm1,ymm15,1
    vaddps xmm0,xmm15,xmm1
    vhaddps xmm0,xmm0,xmm0
    vhaddps xmm0,xmm0,xmm0
    vmulss xmm0,xmm0,[q4_f_inv_128]
    vsqrtss xmm0,xmm0,xmm0
    vmulss xmm0,xmm0,[q4_f_09957]       ; s = 0.9957f * sqrt(ss / 128)

    ; 2. 4 iterations of symmetric 4-level Lloyd-Max refinement
    mov ecx,4
.lm_it:
    vucomiss xmm0,xmm11
    jbe .lm_done
    vmovss xmm1,[q4_f_1_0]
    vdivss xmm1,xmm1,xmm0
    vbroadcastss ymm1,xmm1              ; inv = 1/s
    vxorps ymm8,ymm8,ymm8               ; num = 0
    vxorps ymm9,ymm9,ymm9               ; den = 0
    xor edx,edx
.lm_vec:
    vmovaps ymm2,[rsp+rdx]
    vmulps ymm3,ymm2,ymm1
    vaddps ymm3,ymm3,ymm10
    vroundps ymm3,ymm3,0
    vmaxps ymm3,ymm3,ymm11
    vminps ymm3,ymm3,ymm12
    vsubps ymm3,ymm3,ymm10              ; l = c - 1.5f
    vmulps ymm4,ymm2,ymm3
    vaddps ymm8,ymm8,ymm4               ; num += wg * l
    vmulps ymm4,ymm3,ymm3
    vaddps ymm9,ymm9,ymm4               ; den += l * l
    add edx,32
    cmp edx,512
    jb .lm_vec

    vextractf128 xmm4,ymm8,1
    vaddps xmm2,xmm8,xmm4
    vhaddps xmm2,xmm2,xmm2
    vhaddps xmm2,xmm2,xmm2              ; num
    vextractf128 xmm4,ymm9,1
    vaddps xmm3,xmm9,xmm4
    vhaddps xmm3,xmm3,xmm3
    vhaddps xmm3,xmm3,xmm3              ; den

    vucomiss xmm2,xmm11
    jbe .lm_done
    vucomiss xmm3,xmm11
    jbe .lm_done
    vdivss xmm0,xmm2,xmm3               ; s = num / den
    dec ecx
    jnz .lm_it
.lm_done:

    ; 3. Store FP16 scale to g_base[r_in] and compute inv = 1/f16(s)
    vcvtps2ph xmm1,xmm0,0
    vmovd eax,xmm1
    imul rbx,r15,4352
    add rbx,r13                         ; rbx = g_base
    mov [rbx + r14*2],ax

    vcvtph2ps xmm0,xmm1
    vxorps xmm1,xmm1,xmm1
    vucomiss xmm0,xmm11
    jbe .inv_ok
    vmovss xmm1,[q4_f_1_0]
    vdivss xmm1,xmm1,xmm0
.inv_ok:
    vbroadcastss ymm1,xmm1

    ; 4. Quantize 128 floats -> 128 u8 codes in [rsp+512..639]
    xor edx,edx
.q_vec:
    mov rax,rdx
    shl rax,5
    vmovaps ymm2,[rsp+rax]
    vmulps ymm2,ymm2,ymm1
    vaddps ymm2,ymm2,ymm10
    vroundps ymm2,ymm2,0
    vmaxps ymm2,ymm2,ymm11
    vminps ymm2,ymm2,ymm12
    vcvtps2dq ymm2,ymm2
    vextractf128 xmm3,ymm2,1
    vpackusdw xmm2,xmm2,xmm3
    vpackuswb xmm2,xmm2,xmm2
    vmovq [rsp + 512 + rdx*8],xmm2
    inc edx
    cmp edx,16
    jb .q_vec

    ; 5. Pack codes[0..63] -> clo[4] @ +256+r_in*16, codes[64..127] -> chi[4] @ +2304+r_in*16
    mov rax,r14
    shl rax,4                           ; r_in * 16
    lea rdx,[rbx + 256 + rax]
%assign _w 0
%rep 4
    mov eax,[rsp + 512 + _w*16 + 0]
    mov ecx,[rsp + 512 + _w*16 + 4]
    shl ecx,2
    or eax,ecx
    mov ecx,[rsp + 512 + _w*16 + 8]
    shl ecx,4
    or eax,ecx
    mov ecx,[rsp + 512 + _w*16 + 12]
    shl ecx,6
    or eax,ecx
    mov [rdx + _w*4],eax
%assign _w (_w + 1)
%endrep

    mov rax,r14
    shl rax,4
    lea rdx,[rbx + 2304 + rax]
%assign _w 0
%rep 4
    mov eax,[rsp + 576 + _w*16 + 0]
    mov ecx,[rsp + 576 + _w*16 + 4]
    shl ecx,2
    or eax,ecx
    mov ecx,[rsp + 576 + _w*16 + 8]
    shl ecx,4
    or eax,ecx
    mov ecx,[rsp + 576 + _w*16 + 12]
    shl ecx,6
    or eax,ecx
    mov [rdx + _w*4],eax
%assign _w (_w + 1)
%endrep

    inc r15d
    cmp r15d,16
    jb .g_lp

    inc r14d
    cmp r14d,128
    jb .r_lp

    add r13,69632
    inc r12d
    test r12d,255
    jnz .nb_chk
    push rsi
    mov al,'.'
    call emit_serial_only
    pop rsi
.nb_chk:
    cmp r12d,1940
    jb .nb_lp

    vzeroupper
    lea rsp,[rbp-40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; q4_embed_token(edi = tok_id, rsi = dst_f32_2048) & q4_ple_lookup(...)
; ============================================================================
q4_embed_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov eax,edi
    imul rax,rax,1408
    add rax,[q4_tok_embd_host]
    mov r12,rax
    mov r13,rsi
    mov r14d,8

.sb_lp:
    movzx eax,word [r12+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    movzx eax,word [r12+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1

    xor r15d,r15d
.g_lp:
    lea ecx,[r15d*2]
    call .get_sm
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1

    lea ecx,[r15d*2+1]
    call .get_sm
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1

    lea r8d,[r15d*2]
    lea r9d,[r15d*2+1]
    mov eax,r15d
    shl eax,5
    lea r10,[r12+48+rax]
    lea r11,[r12+16]

    xor ebx,ebx
.l_lp:
    movzx eax,byte [r10+rbx]
    movzx edx,byte [r11+rbx]

    mov ecx,r8d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    mov esi,eax
    and esi,15
    or esi,edi
    vcvtsi2ss xmm6,xmm6,esi
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [r13+rbx*4],xmm6

    mov ecx,r9d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    shr eax,4
    or eax,edi
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [r13+rbx*4+128],xmm6

    inc ebx
    cmp ebx,32
    jb .l_lp

    add r13,256
    inc r15d
    cmp r15d,4
    jb .g_lp

    add r12,176
    dec r14d
    jnz .sb_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.get_sm:
    cmp ecx,4
    jae .sm_hi
    movzx eax,byte [r12+4+rcx]
    and eax,63
    movzx edx,byte [r12+8+rcx]
    and edx,63
    ret
.sm_hi:
    movzx eax,byte [r12+8+rcx]
    mov edx,eax
    and eax,15
    movzx esi,byte [r12+rcx]
    shr esi,6
    shl esi,4
    or eax,esi

    shr edx,4
    movzx esi,byte [r12+4+rcx]
    shr esi,6
    shl esi,4
    or edx,esi
    ret

q4_ple_lookup:
    push rbx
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
    lea r11,[q4_kvalues_iq4nl]
.h_lp:
    mov rax,r13
    cmp r15d,8
    jb .use_m2
    mov rax,r14
.use_m2:
    xor edx,edx
    lea r8,[q4_ple_voc]
    div qword [r8+r15*8]
    lea r8,[q4_ple_off]
    add rdx,[r8+r15*8]
    imul rdx,rdx,72
    add rdx,[q4_ple_table_host]

    mov ecx,4
.blk_lp:
    movzx eax,word [rdx]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    add rdx,2
    xor ebx,ebx
.j_lp:
    movzx eax,byte [rdx+rbx]
    mov esi,eax
    and esi,15
    movsx esi,byte [r11+rsi]
    vcvtsi2ss xmm1,xmm1,esi
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4],xmm1

    shr eax,4
    movsx eax,byte [r11+rax]
    vcvtsi2ss xmm1,xmm1,eax
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4+64],xmm1

    inc ebx
    cmp ebx,16
    jb .j_lp

    add rdx,16
    add r12,128
    dec ecx
    jnz .blk_lp

    inc r15d
    cmp r15d,16
    jb .h_lp

    pop r15
    pop r14
    pop r13
    pop r12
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
; 4. Direct MEC HQD Batched PM4 Dispatch + GEMV / MoE / HC Helpers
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
    mov dword [rdi+1*4], 0x80000407     ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE (hrx-loom)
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
    ; Print q4_k_meta[54] and first 2 qwords of VRAM code at 0x6C000
    lea r10,[q4_k_meta]
    add r10,(DF_KID_DYN_CONV * 16)
    mov eax,[r10+0]
    call hex
    mov al,' '
    call emit
    mov eax,[r10+4]
    call hex
    mov al,' '
    call emit
    mov eax,[r10+8]
    call hex
    mov al,' '
    call emit
    mov r10,[q4_arena_cpu]
    add r10,(DF_KID_DYN_CONV * 0x2000)
    mov rax,[r10+0]
    call hex
    mov al,' '
    call emit
    mov rax,[r10+8]
    call hex
    call nl
    ; Dump 12 dwords of PM4 ring before rptr
    mov edi,1
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call amd_grbm_select
    mov edi,REG_CP_HQD_PQ_RPTR
    call amd_gc0_r
    push rax
    call amd_grbm_deselect
    pop rbx
    sub ebx,12
    mov r10,[gpu_bar0]
    add r10,M2_VRAM_RING_OFF
    mov ecx,12
.rng_dmp:
    and ebx,(M2_RING_DWORDS - 1)
    mov eax,[r10+rbx*4]
    push rcx
    call hex
    mov al,' '
    call emit
    pop rcx
    inc ebx
    dec ecx
    jnz .rng_dmp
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

; q4_init_sh_state() - Emit invariant SH regs once + initial I$/L2/V$/K$ acquire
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
    Q4_DW 0x80000407                    ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE (hrx-loom)
    Q4_DW 0xC0065800
    Q4_DW 0
    Q4_DW 0xFFFFFFFF
    Q4_DW 0x00FFFFFF
    Q4_DW 0
    Q4_DW 0
    Q4_DW 10
    Q4_DW 0x000101C0                    ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB (hrx-loom GFX12.0)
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
    Q4_DW 0x00008005                    ; Wave32, no ORDERED_APPEND_EN (hrx-loom)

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
    ; Auto-kick BAR2 doorbell at dispatch #16 and every 32 thereafter for CPU/GPU overlap
    mov eax,[q4_queued_disps]
    and eax,31
    cmp eax,16
    jne .disp_ret
    call amd_m2_ring_kick
    jmp .disp_ret
.ib_append:
    ; recorded into an indirect buffer, not queued: the register state is that of the recording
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

; --- B=1 & Shared GEMV / Quant Helpers ---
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

q4_run_gemv_q4_0:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov edx,ecx
    shr edx,2                           ; 4 rows/wave32
    mov edi,Q4_KID_GEMV_Q4_0
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; --- B=8 Single-Read GEMV Helpers ---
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

q4_run_gemv_q4_0_b8:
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
    cmp r8d,512
    je .k512
    cmp r8d,2048
    jb .slow
    mov edi,Q4_KID_GEMV_Q4_0_B8_FAST
    mov ecx,64
    mov r8d,r11d
    jmp q4_dispatch_b
.k512:
    test edx,1
    jnz .slow
    shr edx,1
    mov edi,Q4_KID_GEMV_Q4_0_B8_K512
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b
.slow:
    mov edi,Q4_KID_GEMV_Q4_0_B8
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; --- MoE Type Dispatch Helpers ---
q4_run_moe_by_type:
    cmp eax,Q4_GGML_TYPE_Q4_K
    je .q4k
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_Q6_K
    je .q6k
    cmp eax,Q4_GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp q4_fatal
.q4k:   mov edi,Q4_KID_MOE_Q4K
        jmp .go
.q5k:   mov edi,Q4_KID_MOE_Q5K
        jmp .go
.q6k:   mov edi,Q4_KID_MOE_Q6K
        jmp .go
.iq4xs: mov edi,Q4_KID_MOE_IQ4XS
.go:    mov ecx,32
        jmp q4_dispatch_b

q4_run_moe_gu_b8_by_type:
    cmp eax,Q4_GGML_TYPE_Q4_K
    je .q4k
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp q4_fatal
.q4k:   mov edi,Q4_KID_MOE_GU_Q4K_B8_SR
        jmp .go
.q5k:   mov edi,Q4_KID_MOE_GU_Q5K_B8_SR
        jmp .go
.iq4xs: mov edi,Q4_KID_MOE_GU_IQ4XS_B8_SR
.go:    mov ecx,256
        jmp q4_dispatch_b

q4_run_moe_dn_b8_by_type:
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp q4_fatal
.q5k:   mov edi,Q4_KID_MOE_DN_Q5K_B8
        jmp .go
.q6k:   mov edi,Q4_KID_MOE_DN_Q6K_B8
.go:    mov ecx,32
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

    ; Fused scale_silu + HC up + HC pre_mix + parallel 8-wave Q8_1 (64 WGs x 1024)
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
; 5. q4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id
;    Prefill B=1 with DFlash2 tap capture at layers 20, 24, 28, 32, 36!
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
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call q4_run_hc_mix

    ; --- DFlash2 Tap Capture at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .pf_no_tap
    test eax,3
    jnz .pf_no_tap
    shr eax,2                           ; col = 0..4
    shl rax,13                          ; col * 8192
    mov ecx,r13d
    and ecx,7                           ; row = pos & 7
    imul rcx,rcx,40960                  ; row * 10240 * 4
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

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet (B=1) ===
    lea rdi,[rbx+Q4_ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_q4_0

    lea rdi,[rbx+Q4_ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q8

    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    mov r8,[q4_conv_cur]
    add r8,rax
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_CONV4_SILU, (Q4_SSM_CONV_DIM / 256), 256, 1

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    mov r8,[q4_gdn_cur]
    add r8,rax
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_DELTA128, 32, 128, 1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call q4_run_gemv_q4_0
    jmp .after_mixer

.do_full_attn:
    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_q4_0

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q4_0

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q4_0

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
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
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    Q4_ENQ Q4_KID_QK_NORM_ROPE, 18, 256, 1

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+Q4_ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_GQA_GATE, 16, 32, 1

    lea rdi,[rbx+Q4_ACT_MIX_Q8]
    lea rsi,[rbx+Q4_ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call q4_run_quant_q8_1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call q4_run_gemv_q4_0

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

    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call q4_run_hc_mix

    lea rdi,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_bf16

    lea rdi,[rbx+Q4_ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q4_0

    lea rdi,[rbx+Q4_ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q4_0

    lea rdi,[rbx+Q4_ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_f32

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    Q4_ENQ Q4_KID_MOE_ROUTER, 1, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+Q4_ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_SWIGLU, (Q4_N_FF_SHEXP / 256), 256, 0

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r8d,1
    call q4_run_moe_by_type

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    xor r8d,r8d
    call q4_run_moe_by_type

    lea rdi,[rbx+Q4_ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+Q4_ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call q4_run_gemv_q4_0

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+Q4_ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_SWIGLU, ((Q4_N_EXPERT_USED * Q4_N_FF_EXP) / 256), 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,Q4_N_EMBD
    mov r8d,1
    call q4_run_moe_by_type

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

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_lp

    mov rdi,[q4_out_hc_norm]
    mov rsi,[q4_out_hc_down]
    mov rdx,[q4_out_hc_up]
    mov ecx,256
    call q4_run_hc_mix

    lea rdi,[rbx+Q4_ACT_LOGITS]
    mov rsi,[q4_output_w]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_q4_0

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    Q4_ENQ Q4_KID_ARGMAX_S1, 256, 256, 1

    call q4_ka_alloc
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_ARGMAX
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    Q4_ENQ Q4_KID_ARGMAX_S2, 1, 256, 1

    call q4_flush_ring

    mov rax,[q4_arena_cpu]
    mov eax,[rax+Q4_SLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 6. q4_verify_b8(rdi = &toks[8], esi = base_pos)
;    True Single-Read B=8 Verify Pass (1x PM4 kick per 8 tokens!)
;    Captures DFlash2 taps at layers 20, 24, 28, 32, 36 into
;    df_state_va + DF_ST_TAPS_CTX + t * 40960 + col * 8192 (t=0..7)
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
; Emits all ~913 B=8 verify dispatches (used by both q4_bake_verify_ibs and fallback)
; ----------------------------------------------------------------------------
q4_verify_b8_body:
    push r14
    push r15

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    Q4_ENQ Q4_KID_INIT_HC, (8 * Q4_N_EMBD / 256), 256, 1

    xor r14d,r14d
    lea r15,[q4_layers]

.b8_layer_lp:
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
    lea rdx,[rbx+Q4_ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_PLE_VAL + _t*8192]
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
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b8_pre_attn_fused
    call q4_run_hc_mix_b8
    jmp .b8_pre_attn_done
.b8_pre_attn_fused:
    call q4_run_hc_mix_b8_after_norm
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
.b8_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b8_full_attn

    ; === Gated DeltaNet (B=8 Single-Read + Sparse S_out[3,7] Checkpoints!) ===
    lea rdi,[rbx+Q4_ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call q4_run_gemv_q4_0_b8

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,11                          ; state_idx * 2048 B
    lea rdi,[rbx+Q4_ACT_GDN_BA_SAVE]
    add rdi,rax
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call q4_run_gemv_q8_b8

    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,rax
    shl rcx,18                          ; state_idx * 256 KiB (qkv_conv save)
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
    mov rdx,[r15+Q4Layer.attn_v]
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

    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,rax                         ; save state_idx
    shl rax,21                          ; state_idx * 2 MiB
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKV_CONV]       ; scratch qkv_out_base (+16384 written for k_gdn_norm_gate_q8)
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    mov rdx,rcx
    shl rdx,11                          ; state_idx * 2048 B
    add rdx,rbx
    add rdx,Q4_ACT_GDN_BA_SAVE
    mov [r9+0x18],rdx                   ; ba_base (per-layer saved)
    mov rdx,[q4_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx                   ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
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
    Q4_ENQ Q4_KID_GDN_NORM_GATE_Q8, 256, 32, 1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call q4_run_gemv_q4_0_b8
    jmp .b8_after_mixer

.b8_full_attn:
    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call q4_run_gemv_q4_0_b8

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b8

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b8

    mov eax,[r15+Q4Layer.state_idx]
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
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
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

    lea rdi,[rbx+Q4_ACT_MIX_Q8]
    lea rsi,[rbx+Q4_ACT_ATTN_OUT]
    mov edx,(8 * 4096)
    mov r9d,1
    call q4_run_quant_q8_1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call q4_run_gemv_q4_0_b8

.b8_after_mixer:
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_HC_COMB_NORM, 32, 256, 1

    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call q4_run_hc_mix_b8_after_norm

    ; Fused Shared-Expert Gate + Up + SwiGLU
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    Q4_ENQ Q4_KID_SHEXP_GU_Q4_0_B8, Q4_N_FF_SHEXP, 64, 1

    lea rdi,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call q4_run_gemv_bf16_b8

    lea rdi,[rbx+Q4_ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call q4_run_gemv_f32_b8

    ; Fused 1-WG MoE Router + 32-Wide Vectorized Dedup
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

    lea rdi,[rbx+Q4_ACT_SHEXP_G_Q8]
    lea rsi,[rbx+Q4_ACT_SHEXP_G]
    mov edx,(8 * Q4_N_FF_SHEXP)
    xor r9d,r9d
    call q4_run_quant_q8_1

    lea rdi,[rbx+Q4_ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+Q4_ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,1
    mov eax,8192
    mov r10d,640
    call q4_run_gemv_q4_0_b8

    ; Overlap k_moe_gu_b8_sr_q8 (inline Q8_1, barrier=0!) with ffn_down_shexp
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_G_Q8]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(64 * 16)                   ; 1024 WGs x 256 threads (1024 B LDS)
    xor r8d,r8d
    call q4_run_moe_gu_b8_by_type

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],8
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,Q4_N_EMBD
    mov r8d,1
    call q4_run_moe_dn_b8_by_type

    test r14d,r14d
    jnz .b8_post_ffn_fused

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
    mov rax,[q4_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b8_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b8_next_norm_ok:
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
    mov [r9+0x28],rax
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_HC_COMB_NORM, 32, 256, 1

.b8_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b8_layer_lp

    mov rsi,[q4_out_hc_down]
    mov rdx,[q4_out_hc_up]
    mov ecx,256
    call q4_run_hc_mix_b8_after_norm

    ; 2-Bit Lloyd-Max head_screen (135.1 MB) -> Top-256 picker -> Exact Q4_0 verify!
    ; Stage 1: k_head_screen_2bit_b8 (1940 WGs x 128 threads, 32 VGPRs)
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

    ; Stage 2: k_head_pick_top4x64 (8 WGs x 64 threads, zero LDS, 256 candidates/tok)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HOT_ROWS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    Q4_ENQ Q4_KID_HEAD_PICK_TOP4X64, 8, 64, 1

    ; Stage 3: k_head_verify_rows_q4_0_b8 (8 WGs x 64 threads, exact Q4_0 on 256 rows)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_HEAD_OVAL]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_ARGMAX
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_HOT_ROWS]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],256
    mov dword [r9+0x2C],2560
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_HEAD_VERIFY_Q4_0_B8, 8, 64, 1

    pop r15
    pop r14
    ret

; ----------------------------------------------------------------------------
; q4_bake_verify_ibs() - Pre-bake all 9 static Verify B=8 Indirect Buffers +
; 9 static Kernarg tables in VRAM (Q4_VRAM_IB_OFF, 384 KiB/slot) and record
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
    mov dword [q4_ib_rec_mode],0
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
    shl rax,2                           ; bytes
    add rax,1023
    shr rax,10                          ; KiB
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
; layers (barrier=0 between layers, ~0.28 ms total!) to populate q4_b8_bases[m]
; from either pre-step q4_gdn_cur (m < 3) or checkpoint q4_b8_bases[3] (m > 3).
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
    mov qword [rsp+16],0                ; qkv_tok_off = 0
    mov qword [rsp+24],0                ; ba_tok_off = 0
    jmp .rep_go
.rep_from_3:
    mov rdx,[r10+3*8]
    mov [rsp+0],rdx                     ; S_in_base = q4_b8_bases[3]
    lea r12d,[eax-3]                    ; n_tok = m - 3 (1..3)
    mov qword [rsp+16],(4 * 32768)      ; qkv_tok_off = 4 * 32768
    mov qword [rsp+24],(4 * 256)        ; ba_tok_off = 4 * 256

.rep_go:
    mov rbx,[q4_state_va]
    xor r13d,r13d                       ; first_gdn flag (0 = first -> barrier=1, else 0)
    xor r14d,r14d
    lea r15,[q4_layers]
.rep_lyr:
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .rep_next

    mov eax,[r15+Q4Layer.state_idx]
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
    add rdx,[rsp+24]                    ; + ba_tok_off
    mov [r9+0x18],rdx                   ; ba_base
    mov rdx,[rsp+0]
    add rdx,rax
    mov [r9+0x20],rdx                   ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx                   ; dt_bias
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx                   ; ssm_a
    mov qword [r9+0x38],0
    mov rdx,rcx
    shl rdx,18                          ; state_idx * 256 KiB
    add rdx,rbx
    add rdx,Q4_ACT_GDN_QKV_SAVE
    add rdx,[rsp+16]                    ; + qkv_tok_off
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
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .rep_lyr

    ; When 64-core CPU drafter is active, kick GPU GDN replay ASYNCHRONOUSLY
    ; (CS_PARTIAL_FLUSH + ACQUIRE_MEM + doorbell ring, NO CPU wait!) so the
    ; ~0.28 ms GPU replay runs 100% in parallel with the 64-core CPU drafter!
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

    ; Stage 2: k_head_pick_toph (7 WGs x 64 threads, H=16 top chunks = 2048 rows/tok, zero collisions!)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL + (1940 * 4)]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX + (1940 * 4)]
    mov [r9+0x08],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS
    mov [r9+0x10],rdx                   ; hot_chunks[7 * 16]
    add rdx,1024
    mov [r9+0x18],rdx                   ; hot_rows[7 * 16] (unused)
    mov dword [r9+0x20],1940
    mov dword [r9+0x24],16              ; H = 16 chunks (2048 rows/token)
    Q4_ENQ Q4_KID_HEAD_PICK_TOPH, 7, 64, 1

    ; Stage 3: k_head_verify_topk16_chunk_q4_0_b7 (7*16 = 112 WGs x 64 threads -> all 2048 exact Q4_0 logits!)
    call q4_ka_alloc
    lea rdx,[rbx+DF_ST_TOPK_PVAL]       ; reuse 1 MiB PVAL for 7 * 2048 = 56 KiB exact scores
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]       ; reuse 1 MiB PIDX for 7 * 2048 = 56 KiB exact row IDs
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8+2560]       ; rows 1..7 (7 mask slots)
    mov [r9+0x18],rdx
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_HOT_ROWS             ; hot_chunks[7 * 16]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_VOCAB
    mov dword [r9+0x2C],4               ; H_log2 = 4 (H = 16)
    mov dword [r9+0x30],2560
    mov dword [r9+0x34],0
    Q4_ENQ DF_KID_HEAD_VERIFY_CHUNK, (7 * 16), 64, 1

    ; Stage 4: k_df_topk16_s2_r128 (7 WGs x 256 threads, N=2048 -> exact descending Top-16!)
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
    mov dword [r9+0x20],2048            ; N = 16 * 128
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
; df_gpu_lmhead_only() - Run ONLY the 4-dispatch GPU H=16 2-bit LM Head Screen
; on DF_ST_X_Q8[1..7] (populated by 64-core CPU drafter) + wait for fence!
; Also drains any async q4_gdn_sparse_replay ahead of it in the PM4 ring.
; ----------------------------------------------------------------------------
df_gpu_lmhead_only:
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

    ; Stage 2: k_head_pick_toph (7 WGs x 64 threads, H=16 top chunks = 2048 rows/tok)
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
    mov dword [r9+0x24],16
    Q4_ENQ Q4_KID_HEAD_PICK_TOPH, 7, 64, 1

    ; Stage 3: k_head_verify_topk16_chunk_q4_0_b7 (7*16 = 112 WGs x 64 threads)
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
    mov dword [r9+0x2C],4
    mov dword [r9+0x30],2560
    mov dword [r9+0x34],0
    Q4_ENQ DF_KID_HEAD_VERIFY_CHUNK, (7 * 16), 64, 1

    ; Stage 4: k_df_topk16_s2_r128 (7 WGs x 256 threads, N=2048 -> Top-16)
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
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],0
    Q4_ENQ DF_KID_TOPK16_S2_R128, 7, 256, 1

    call q4_flush_ring
    pop rbx
    ret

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
; 8. Prompt-Lookup Drafter, Kernel Loader, 4-Prompt Benchmark & Top-Level Entry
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

; q4_pm_delta(eax = prev_tick) -> eax = cur_tick, rcx = delta_ticks (24-bit PM timer)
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
    ; 64-core CPU absorb: vmovntdqa copy taps from BAR0 WC -> WB, then df_bm_absorb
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

    ; --- Phase A: Hybrid 0.58us Prompt-Lookup -> fallback to DFlash2 B=8 Draft ---
    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    mov [rsp+8],eax

    ; When 64-core CPU drafter is active (~0.7 ms), skip n-gram prompt_lookup so
    ; neural DFlash2 maximizes AL (1 fewer 13 ms verify step >> 0.7 ms draft!)
    cmp dword [df_cpu_enabled],0
    jne .df_neural_draft

    ; Try 4-gram suffix match on q4_tok_hist[0 .. r14] (hist_len = r14 + 1)
    lea rdi,[q4_tok_hist]
    lea esi,[r14d+1]
    lea rdx,[df_blk_toks+4]
    mov ecx,7
    call pl_draft_tokens
    cmp eax,7
    jne .df_neural_draft

    ; Prompt-Lookup HIT! Skip GPU df_stage_h + df_draft_b8 completely!
    mov [df_blk_toks+0],r15d
    inc qword [df_pl_hits]

    mov esi,[rsp+36]
    test esi,esi
    jz .pl_no_abs
    cmp dword [df_cpu_enabled],0
    je .pl_abs_gpu
    ; 64-core CPU absorb (overlapped with async GPU q4_gdn_sparse_replay!)
    lea rdi,[df_cpu_taps_wb]
    mov rdx,[df_state_cpu]
    add rdx,DF_ST_TAPS_CTX
    mov rsi,rdx
    mov edx,[rsp+36]
    imul edx,edx,10240
    call df_cpu_bm_blob + 0x28          ; df_bm_copy_taps_wc
    lea rdi,[df_cpu_taps_wb]
    mov esi,[rsp+32]                    ; pos0
    mov edx,[rsp+36]                    ; n_acc
    call df_cpu_bm_blob + 0x10          ; df_bm_absorb
    mov dword [rsp+36],0
    jmp .pl_abs_tmr
.pl_abs_gpu:
    mov edi,[rsp+32]
    mov edx,1                           ; do_sync = 1 (keep DFlash2 KV ring fresh)
    call df_absorb_n
    mov dword [rsp+36],0
.pl_abs_tmr:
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

    ; --- 64-core Zen 5 L3 AVX-512 VNNI CPU DFlash2 Drafter + Async GDN Overlap ---
    mov [df_blk_toks+0],r15d
    mov edi,r15d
    lea rsi,[df_cpu_emb_b8]
    call q4_embed_token                 ; Row 0 = anchor_tok (rows 1..7 pre-filled with mask!)

    mov edx,[rsp+36]                    ; pending_abs_n (0..8)
    test edx,edx
    jz .cpu_no_taps
    lea rdi,[df_cpu_taps_wb]
    mov rsi,[df_state_cpu]
    add rsi,DF_ST_TAPS_CTX
    imul edx,edx,10240
    call df_cpu_bm_blob + 0x28          ; df_bm_copy_taps_wc (~10 us)
.cpu_no_taps:
    ; Single-wakeup fused absorb + 5-layer B=8 forward + Q8_1 quant on 64 Zen 5 cores (~0.68 ms)!
    ; (Meanwhile GPU executes async q4_gdn_sparse_replay ~0.28 ms in parallel for FREE!)
    mov esi,[rsp+32]                    ; arg2: abs_pos0
    mov edx,[rsp+36]                    ; arg3: n_acc
    mov dword [rsp+36],0
    lea rdi,[df_cpu_taps_wb]            ; arg1: taps_f32
    lea rcx,[df_cpu_emb_b8]             ; arg4: emb_b8_f32
    mov r8d,r14d                        ; arg5: fwd_pos0 = ring_end
    lea r9,[df_cpu_xq8_wb]              ; arg6: x_q8_7x2560
    sub rsp,16                          ; keep 16B alignment; [rsp+0] = arg7
    lea rax,[df_cpu_hp_wb]
    mov [rsp+0],rax
    call df_cpu_bm_blob + 0x30          ; df_bm_absorb_and_forward_b8_q8
    add rsp,16

    ; Upload 17,920 B Q8_1 hidden states -> BAR0 WC DF_ST_X_Q8 + 2560 (< 1 us)
    mov rdi,[df_state_cpu]
    add rdi,(DF_ST_X_Q8 + 2560)
    lea rsi,[df_cpu_xq8_wb]
    mov ecx,(7 * 2560 / 8)
    rep movsq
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
    mov ecx,r15d                        ; anchor_tok
    lea r8,[df_blk_toks+4]              ; draft_out_7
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
    xor edx,edx                         ; do_sync = 0 (fused with df_draft_b8!)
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

    ; --- Phase B: Single-Read B=8 Verify ---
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

    ; Count accepted drafts m in 0..7
    mov r8,[q4_arena_cpu]
    add r8,Q4_SLOT_HOST_ARGMAX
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
    ; Sparse GDN checkpoint commit: S_out[3] & S_out[7] are 0.000ms; replay 1..3 toks (~0.28ms) otherwise!
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .gdn_ckpt_ready
    push r8
    mov edi,ebx
    call q4_gdn_sparse_replay
    pop r8
.gdn_ckpt_ready:
    ; O(1) checkpoint commit for slot m in 0..7!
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

    mov r15d,[r8+rbx*4]                 ; bonus next anchor token

    mov eax,[rsp+8]
    call q4_pm_sample
    add [rsp+0],rcx
    add [df_ticks_verify],rcx
    mov [rsp+8],eax

    ; Record accepted draft tokens (deferred COM1 print after timer stops -> zero 115200-baud UART stall!)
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

    ; --- Phase C: Defer absorb of n_acc = ebx + 1 accepted taps to fuse with next draft! ---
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

    ; Flush all generated tokens from q4_tok_hist[r13 .. r13 + r12 - 1] to COM1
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

    ; Print ms/step (hundredths of ms)
    mov rcx,[df_steps]
    test rcx,rcx
    jz .done_stats
    say k_q4_stat_ms
    mov rax,[rsp+0]
    mov rdx,100000                      ; ticks * 100000 / (3579545 * steps) -> ms * 100
    mul rdx
    mov r8,3579545
    imul r8,rcx
    div r8
    call q4_print_fixed2
    say k_q4_stat_msu

    ; Breakdown us/step: draft= absorb= verify=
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

    cmp qword [q4_s1_pa],0
    je .no_shards
    cmp qword [q4_s2_pa],0
    je .no_shards
    cmp qword [df_w_pa],0
    je .no_shards
    cmp qword [df_cb_pa],0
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
%macro Q4_LOAD_K_12K 2                  ; kid, blob_label (12 KiB slot for >8 KiB inline-Q8 MoE GU)
    mov edi,%1
    mov esi,_q4_koff
    lea rdx,[%2]
    mov ecx,%2_SZ
    call q4_load_one_kernel
    %assign _q4_koff (_q4_koff + 0x3000)
%endmacro

    Q4_LOAD_K Q4_KID_GEMV_Q8,            q4_bk_gemv_q8
    Q4_LOAD_K Q4_KID_GEMV_F32,           q4_bk_gemv_f32
    Q4_LOAD_K Q4_KID_GEMV_BF16,          q4_bk_gemv_bf16
    Q4_LOAD_K Q4_KID_GEMV_Q4_0,          q4_bk_gemv_q4_0
    Q4_LOAD_K Q4_KID_MOE_Q4K,            q4_bk_moe_q4k
    Q4_LOAD_K Q4_KID_MOE_Q5K,            q4_bk_moe_q5k
    Q4_LOAD_K Q4_KID_MOE_Q6K,            q4_bk_moe_q6k
    Q4_LOAD_K Q4_KID_MOE_IQ4XS,          q4_bk_moe_iq4xs
    Q4_LOAD_K Q4_KID_HC_NORM,            q4_bk_hc_norm
    Q4_LOAD_K Q4_KID_HC_PRE_MIX,         q4_bk_hc_pre_mix
    Q4_LOAD_K Q4_KID_HC_COMBINE,         q4_bk_hc_combine
    Q4_LOAD_K Q4_KID_HC_COMB_NORM,       q4_bk_hc_comb_norm
    Q4_LOAD_K Q4_KID_PLE_GATE,           q4_bk_ple_gate
    Q4_LOAD_K Q4_KID_PLE_CONV_ADD,       q4_bk_ple_conv
    Q4_LOAD_K Q4_KID_CONV4_SILU,         q4_bk_conv4_silu
    Q4_LOAD_K Q4_KID_DELTA128,           q4_bk_delta128
    Q4_LOAD_K Q4_KID_QK_NORM_ROPE,       q4_bk_qk_norm_rope
    Q4_LOAD_K Q4_KID_GQA_GATE,           q4_bk_gqa_gate
    Q4_LOAD_K Q4_KID_MOE_ROUTER,         q4_bk_moe_router
    Q4_LOAD_K Q4_KID_SWIGLU,             q4_bk_swiglu
    Q4_LOAD_K Q4_KID_SCALE_SILU,         q4_bk_scale_silu
    Q4_LOAD_K Q4_KID_ARGMAX_S1,          q4_bk_argmax_s1
    Q4_LOAD_K Q4_KID_ARGMAX_S2,          q4_bk_argmax_s2
    Q4_LOAD_K Q4_KID_INIT_HC,            q4_bk_init_hc
    Q4_LOAD_K Q4_KID_QUANT_Q8_1,         q4_bk_quant_q8_1
    Q4_LOAD_K Q4_KID_COPY_F32,           q4_bk_copy_f32
    Q4_LOAD_K Q4_KID_GDN_NORM_GATE_Q8,   q4_bk_gdn_norm_gate_q8
    Q4_LOAD_K Q4_KID_ARGMAX_PARTIALS,    q4_bk_argmax_partials
    Q4_LOAD_K Q4_KID_GEMV_Q4_0_B8,       q4_bk_gemv_q4_0_b8
    Q4_LOAD_K Q4_KID_GEMV_Q4_0_B8_FAST,  q4_bk_gemv_q4_0_b8_fast
    Q4_LOAD_K Q4_KID_GEMV_Q4_0_B8_K512,  q4_bk_gemv_q4_0_b8_k512
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8,         q4_bk_gemv_q8_b8
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_FAST,    q4_bk_gemv_q8_b8_fast
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_K256,    q4_bk_gemv_q8_b8_k256
    Q4_LOAD_K Q4_KID_GEMV_Q8_B8_K8192,   q4_bk_gemv_q8_b8_k8192
    Q4_LOAD_K Q4_KID_GEMV_F32_B8,        q4_bk_gemv_f32_b8
    Q4_LOAD_K Q4_KID_GEMV_BF16_B8,       q4_bk_gemv_bf16_b8
    Q4_LOAD_K Q4_KID_GEMV_BF16_B8_FAST,  q4_bk_gemv_bf16_b8_fast
    Q4_LOAD_K Q4_KID_CONV4_SILU_B8,      q4_bk_conv4_b8
    Q4_LOAD_K Q4_KID_DELTA128_B8_FAST,   q4_bk_delta128_b8_fast
    Q4_LOAD_K Q4_KID_GQA_GATE_FAST,      q4_bk_gqa_gate_fast
    Q4_LOAD_K Q4_KID_HC_UP_MIX_B8,       q4_bk_hc_up_mix_b8
    Q4_LOAD_K Q4_KID_PLE_CONV_ADD_B8,    q4_bk_ple_conv_b8
    Q4_LOAD_K Q4_KID_SHEXP_GU_Q4_0_B8,   q4_bk_shexp_gu_b8
    Q4_LOAD_K Q4_KID_ROUTER_DEDUP_B8,    q4_bk_router_dedup_b8
    Q4_LOAD_K_12K Q4_KID_MOE_GU_Q4K_B8_SR,   q4_bk_moe_gu_q4k_b8_sr
    Q4_LOAD_K_12K Q4_KID_MOE_GU_Q5K_B8_SR,   q4_bk_moe_gu_q5k_b8_sr
    Q4_LOAD_K_12K Q4_KID_MOE_GU_IQ4XS_B8_SR, q4_bk_moe_gu_iq4xs_b8_sr
    Q4_LOAD_K Q4_KID_MOE_DN_Q5K_B8,      q4_bk_moe_dn_q5k_b8
    Q4_LOAD_K Q4_KID_MOE_DN_Q6K_B8,      q4_bk_moe_dn_q6k_b8
    Q4_LOAD_K Q4_KID_LMHEAD_B8_R128,     q4_bk_lmhead_b8_r128
    Q4_LOAD_K DF_KID_QUANT_Q8,           df_bk_quant_q8
    Q4_LOAD_K DF_KID_SWIGLU,             df_bk_swiglu
    Q4_LOAD_K DF_KID_RMSNORM,            df_bk_rmsnorm
    Q4_LOAD_K DF_KID_DYN_CONV,           df_bk_dyn_conv
    Q4_LOAD_K DF_KID_QK_ROPE,            df_bk_qk_rope
    Q4_LOAD_K DF_KID_CAUSAL_GQA,         df_bk_causal_gqa
    Q4_LOAD_K DF_KID_GEMV_Q8_B8,         df_bk_gemv_q8_b8
    Q4_LOAD_K DF_KID_LMHEAD_B7_TOPK16,   df_bk_lmhead_b7_topk16
    Q4_LOAD_K DF_KID_TOPK16_S2_R128,     df_bk_topk16_s2_r128
    Q4_LOAD_K Q4_KID_HEAD_SCREEN_2BIT,   q4_bk_head_screen_2bit
    Q4_LOAD_K Q4_KID_HEAD_PICK_TOP4X64,  q4_bk_head_pick_top4x64
    Q4_LOAD_K Q4_KID_HEAD_VERIFY_Q4_0_B8,q4_bk_head_verify_q4_0_b8
    Q4_LOAD_K DF_KID_WMMA_FP4_B8,        df_bk_wmma_fp4_b8
    Q4_LOAD_K DF_KID_GQA_SPLITKV,        df_bk_gqa_splitkv
    Q4_LOAD_K DF_KID_GQA_REDUCE,         df_bk_gqa_reduce
    Q4_LOAD_K DF_KID_HEAD_VERIFY_TOPK16, df_bk_head_verify_topk16
    Q4_LOAD_K Q4_KID_DELTA128_B8_SPARSE, q4_bk_delta128_b8_sparse
    Q4_LOAD_K Q4_KID_HEAD_PICK_TOPH,     q4_bk_head_pick_toph
    Q4_LOAD_K DF_KID_HEAD_VERIFY_CHUNK,  df_bk_head_verify_chunk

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

    ; Benchmark 4: Python Code Edit (Hybrid Prompt-Lookup + DFlash2, 128 tok)
    lea rdi,[k_df_p4_prompt]
    mov esi,128
    call q4_run_prompt

    ; Benchmark 5: OrderedDict LRU Cache (160 tok, apples-to-apples vs Linux PM4 418.84/441.98!)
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
; 9. Read-Only Strings, Constants, and 60 Embedded gfx1201 Kernel Blobs
; ============================================================================
q4_meta_width:      db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16, db 0
q4_kvalues_iq4nl:   db -127, -104, -83, -65, -49, -35, -22, -10
                    db    1,   13,  25,  38,  53,  69,  89, 113
align 4, db 0
q4_f_7_0:           dd 0x40E00000
q4_f_inv_7:         dd 0x3E124925
q4_f_1_0:           dd 1.0
q4_f_1_5:           dd 1.5
q4_f_3_0:           dd 3.0
q4_f_inv_128:       dd 0.0078125
q4_f_09957:         dd 0.9957

k_q4_ple_mult:      db 'qwen4exp.ple.layer_multipliers',0
k_q4_ple_off:       db 'qwen4exp.ple.head_offsets',0
k_q4_ple_voc:       db 'qwen4exp.ple.head_vocab_sizes',0
k_q4_tokens:        db 'tokenizer.ggml.tokens',0
k_q4_merges:        db 'tokenizer.ggml.merges',0

t_q4_tok_embd:      db 'token_embd.weight',0
t_q4_output:        db 'output.weight',0
t_q4_out_hc_norm:   db 'output_hc_norm.weight',0
t_q4_out_hc_down:   db 'output_hc_down.weight',0
t_q4_out_hc_up:     db 'output_hc_up.weight',0
t_q4_ple_key:       db 'blk.1.ple_key.weight',0
t_q4_ple_val:       db 'blk.1.ple_value.weight',0
t_q4_ple_nk:        db 'blk.1.ple_norm_key.weight',0
t_q4_ple_nq:        db 'blk.1.ple_norm_query.weight',0
t_q4_ple_nc:        db 'blk.1.ple_norm_conv.weight',0
t_q4_ple_conv:      db 'blk.1.ple_conv1d.weight',0

s_q4_hc_an:         db '.hc_attn_norm.weight',0
s_q4_hc_adi:        db '.hc_attn_down_inject.weight',0
s_q4_hc_au:         db '.hc_attn_up.weight',0
s_q4_hc_fn:         db '.hc_ffn_norm.weight',0
s_q4_hc_fdi:        db '.hc_ffn_down_inject.weight',0
s_q4_hc_fu:         db '.hc_ffn_up.weight',0
s_q4_attn_q:        db '.attn_q.weight',0
s_q4_attn_k:        db '.attn_k.weight',0
s_q4_attn_v:        db '.attn_v.weight',0
s_q4_attn_o:        db '.attn_output.weight',0
s_q4_attn_qn:       db '.attn_q_norm.weight',0
s_q4_attn_kn:       db '.attn_k_norm.weight',0
s_q4_qkv_gate:      db '.attn_qkv_gate.weight',0
s_q4_ssm_ba:        db '.ssm_beta_alpha.weight',0
s_q4_ssm_conv:      db '.ssm_conv1d.weight',0
s_q4_ssm_out:       db '.ssm_out.weight',0
s_q4_ssm_dt:        db '.ssm_dt.bias',0
s_q4_ssm_a:         db '.ssm_a',0
s_q4_ssm_norm:      db '.ssm_norm.weight',0
s_q4_ffn_ginp:      db '.ffn_gate_inp.weight',0
s_q4_ffn_gexp:      db '.ffn_gate_exps.weight',0
s_q4_ffn_uexp:      db '.ffn_up_exps.weight',0
s_q4_ffn_dexp:      db '.ffn_down_exps.weight',0
s_q4_ffn_shinp:     db '.ffn_gate_inp_shexp.weight',0
s_q4_ffn_shg:       db '.ffn_gate_shexp.weight',0
s_q4_ffn_shu:       db '.ffn_up_shexp.weight',0
s_q4_ffn_shd:       db '.ffn_down_shexp.weight',0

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

k_q4_load_s1:       db 'QWEN4-DF2: Loading Shard 1 GGUF via UEFI BlockIO: ',0
k_q4_load_s2:       db 'QWEN4-DF2: Loading Shard 2 Engram via UEFI BlockIO: ',0
k_df_load_w:        db 'QWEN4-DF2: Loading DFlash2 Q8_0 weights via UEFI BlockIO: ',0
k_df_load_cb:       db 'QWEN4-DF2: Loading DFlash2 BF16 codebooks via UEFI BlockIO: ',0
k_q4_mib:           db ' MiB ',0
k_q4_shards_ok:     db 'QWEN4-DF2: All 4 drives (Shard1+Shard2+DFlash2-Q8+Codebooks) loaded OK!',13,10,0
k_q4_banner:        db '=== QWEN4-35B-A3B + DFLASH2 (B=8) ZERO-LINUX BARE-METAL RDNA4 ENGINE ===',13,10,0
k_q4_uploading:     db 'QWEN4-DF2: Uploading Shard 1 weights to 32 GiB GDDR6 BAR0 WC VRAM: ',0
k_df_uploading:     db 'QWEN4-DF2: Uploading DFlash2 Q8_0 weights (272 MiB) to VRAM...',13,10,0
k_df_cpu_active:    db 'QWEN4-DF2: 64-core Zen 5 L3 AVX-512 VNNI CPU Drafter ACTIVE (async GDN overlap)!',13,10,0
k_df_uploading_fp4: db 'QWEN4-DF2: Uploading DFlash2 FP4(g16) WMMA weights (160 MiB) to VRAM...',13,10,0
k_q4_uploaded:      db 'QWEN4-DF2: VRAM upload complete! Repacking Q4_0 trunk + BF16 routers...',13,10,0
k_q4_build_w2bit:   db 'QWEN4-DF2: Building 135.1 MB Lloyd-Max 2-bit head_screen shadow (W_2bit): ',0
k_q4_ib_baked:      db 'QWEN4-DF2: Pre-baked 9x Verify B=8 IBs (PACKET3_INDIRECT_BUFFER): ',0
k_q4_ib_dw_u:       db ' dw (',0
k_q4_ib_kib_u:      db ' KiB/slot, 20 patch pts)',13,10,0
k_df_ib_baked:      db 'QWEN4-DF2: Pre-baked 5x DFlash2 Draft B=8 IBs (PACKET3_INDIRECT_BUFFER): ',0
k_df_ib_kib_u:      db ' KiB/mode, 15 patch pts)',13,10,0
align 4, db 0
k_df_ib_lens:       dd 16, 96, 192, 512, 1536
k_q4_prompt_hdr:    db 'Prompt: ',0
k_q4_prefill:       db 'QWEN4-DF2: Prefilling prompt tokens + absorbing DFlash2 taps...',13,10,0
k_q4_gen_hdr:       db '--- Qwen4-35B-A3B + DFlash2 Output ---',13,10,0
k_q4_gen_end:       db '--------------------------------------',13,10,0
k_q4_stat_tok:      db 'QWEN4-DF2: Decoded tokens=',0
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
k_q4_pass:          db '*** QWEN4-DFLASH2 BAREMETAL PASS ***',13,10,0
k_q4_no_shards:     db 'QWEN4-DF2: Drives not attached (M0/M1/M2 probe-only mode)',13,10,0
k_q4_fatal:         db 'QWEN4-DF2 FATAL code=0x',0
k_df_to_hdr:        db 13,10,'[FENCE TO] got=',0
k_df_to_exp:        db ' exp=',0
k_df_to_rptr:       db ' rptr=',0
k_df_to_wptr:       db ' wptr=',0
k_df_to_vmfs:       db ' vmfs=',0
k_df_to_vmfa:       db ' vmfa=',0

%macro Q4_INCBIN_K 2
align 64, db 0
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

Q4_INCBIN_K q4_bk_gemv_q8,           "build/qwen4_df_k/k_gemv_q8.bin"
Q4_INCBIN_K q4_bk_gemv_f32,          "build/qwen4_df_k/k_gemv_f32.bin"
Q4_INCBIN_K q4_bk_gemv_bf16,         "build/qwen4_df_k/k_gemv_bf16.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0,         "build/qwen4_df_k/k_gemv_q4_0.bin"
Q4_INCBIN_K q4_bk_moe_q4k,           "build/qwen4_df_k/k_moe_q4k.bin"
Q4_INCBIN_K q4_bk_moe_q5k,           "build/qwen4_df_k/k_moe_q5k.bin"
Q4_INCBIN_K q4_bk_moe_q6k,           "build/qwen4_df_k/k_moe_q6k.bin"
Q4_INCBIN_K q4_bk_moe_iq4xs,         "build/qwen4_df_k/k_moe_iq4xs.bin"
Q4_INCBIN_K q4_bk_hc_norm,           "build/qwen4_df_k/k_hc_norm.bin"
Q4_INCBIN_K q4_bk_hc_pre_mix,        "build/qwen4_df_k/k_hc_pre_mix.bin"
Q4_INCBIN_K q4_bk_hc_combine,        "build/qwen4_df_k/k_hc_combine.bin"
Q4_INCBIN_K q4_bk_hc_comb_norm,      "build/qwen4_df_k/k_hc_comb_norm.bin"
Q4_INCBIN_K q4_bk_ple_gate,          "build/qwen4_df_k/k_ple_gate.bin"
Q4_INCBIN_K q4_bk_ple_conv,          "build/qwen4_df_k/k_ple_conv_add.bin"
Q4_INCBIN_K q4_bk_conv4_silu,        "build/qwen4_df_k/k_conv4_silu.bin"
Q4_INCBIN_K q4_bk_delta128,          "build/qwen4_df_k/k_delta128.bin"
Q4_INCBIN_K q4_bk_qk_norm_rope,      "build/qwen4_df_k/k_qk_norm_rope.bin"
Q4_INCBIN_K q4_bk_gqa_gate,          "build/qwen4_df_k/k_gqa_gate.bin"
Q4_INCBIN_K q4_bk_moe_router,        "build/qwen4_df_k/k_moe_router.bin"
Q4_INCBIN_K q4_bk_swiglu,            "build/qwen4_df_k/k_swiglu.bin"
Q4_INCBIN_K q4_bk_scale_silu,        "build/qwen4_df_k/k_scale_silu.bin"
Q4_INCBIN_K q4_bk_argmax_s1,         "build/qwen4_df_k/k_argmax_s1.bin"
Q4_INCBIN_K q4_bk_argmax_s2,         "build/qwen4_df_k/k_argmax_s2.bin"
Q4_INCBIN_K q4_bk_init_hc,           "build/qwen4_df_k/k_init_hc.bin"
Q4_INCBIN_K q4_bk_quant_q8_1,        "build/qwen4_df_k/k_quant_q8_1.bin"
Q4_INCBIN_K q4_bk_copy_f32,          "build/qwen4_df_k/k_copy_f32.bin"
Q4_INCBIN_K q4_bk_gdn_norm_gate_q8,  "build/qwen4_df_k/k_gdn_norm_gate_q8.bin"
Q4_INCBIN_K q4_bk_argmax_partials,   "build/qwen4_df_k/k_argmax_partials.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0_b8,      "build/qwen4_df_k/k_gemv_q4_0_b8.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0_b8_fast, "build/qwen4_df_k/k_gemv_q4_0_b8_fast.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0_b8_k512, "build/qwen4_df_k/k_gemv_q4_0_b8_k512.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8,        "build/qwen4_df_k/k_gemv_q8_b8.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_fast,   "build/qwen4_df_k/k_gemv_q8_b8_fast.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_k256,   "build/qwen4_df_k/k_gemv_q8_b8_k256.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b8_k8192,  "build/qwen4_df_k/k_gemv_q8_b8_k8192.bin"
Q4_INCBIN_K q4_bk_gemv_f32_b8,       "build/qwen4_df_k/k_gemv_f32_b8.bin"
Q4_INCBIN_K q4_bk_gemv_bf16_b8,      "build/qwen4_df_k/k_gemv_bf16_b8.bin"
Q4_INCBIN_K q4_bk_gemv_bf16_b8_fast, "build/qwen4_df_k/k_gemv_bf16_b8_fast.bin"
Q4_INCBIN_K q4_bk_conv4_b8,          "build/qwen4_df_k/k_conv4_silu_b8.bin"
Q4_INCBIN_K q4_bk_delta128_b8_fast,  "build/qwen4_df_k/k_delta128_b8_fast.bin"
Q4_INCBIN_K q4_bk_gqa_gate_fast,     "build/qwen4_df_k/k_gqa_gate_fast.bin"
Q4_INCBIN_K q4_bk_hc_up_mix_b8,      "build/qwen4_df_k/k_hc_up_mix_b8.bin"
Q4_INCBIN_K q4_bk_ple_conv_b8,       "build/qwen4_df_k/k_ple_conv_add_b8.bin"
Q4_INCBIN_K q4_bk_shexp_gu_b8,       "build/qwen4_df_k/k_shexp_gu_q4_0_b8.bin"
Q4_INCBIN_K q4_bk_router_dedup_b8,   "build/qwen4_df_k/k_router_dedup_b8.bin"
Q4_INCBIN_K q4_bk_moe_gu_q4k_b8_sr,  "build/qwen4_df_k/k_moe_gu_q4k_b8_sr_q8.bin"
Q4_INCBIN_K q4_bk_moe_gu_q5k_b8_sr,  "build/qwen4_df_k/k_moe_gu_q5k_b8_sr_q8.bin"
Q4_INCBIN_K q4_bk_moe_gu_iq4xs_b8_sr,"build/qwen4_df_k/k_moe_gu_iq4xs_b8_sr_q8.bin"
Q4_INCBIN_K q4_bk_moe_dn_q5k_b8,     "build/qwen4_df_k/k_moe_dn_q5k_b8_pipe.bin"
Q4_INCBIN_K q4_bk_moe_dn_q6k_b8,     "build/qwen4_df_k/k_moe_dn_q6k_b8_pipe.bin"
Q4_INCBIN_K q4_bk_lmhead_b8_r128,    "build/qwen4_df_k/k_lmhead_q4_0_b8_r128.bin"
Q4_INCBIN_K df_bk_quant_q8,          "build/qwen4_df_k/k_df_quant_q8_1.bin"
Q4_INCBIN_K df_bk_swiglu,            "build/qwen4_df_k/k_df_swiglu.bin"
Q4_INCBIN_K df_bk_rmsnorm,           "build/qwen4_df_k/k_df_rmsnorm.bin"
Q4_INCBIN_K df_bk_dyn_conv,          "build/qwen4_df_k/k_df_dyn_conv.bin"
Q4_INCBIN_K df_bk_qk_rope,           "build/qwen4_df_k/k_df_qk_norm_rope.bin"
Q4_INCBIN_K df_bk_causal_gqa,        "build/qwen4_df_k/k_df_causal_gqa.bin"
Q4_INCBIN_K df_bk_gemv_q8_b8,        "build/qwen4_df_k/k_df_gemv_q8_b8.bin"
Q4_INCBIN_K df_bk_lmhead_b7_topk16,  "build/qwen4_df_k/k_df_lmhead_q4_0_b7_topk16_r128.bin"
Q4_INCBIN_K df_bk_topk16_s2_r128,    "build/qwen4_df_k/k_df_topk16_s2_r128.bin"
Q4_INCBIN_K q4_bk_head_screen_2bit,  "build/qwen4_df_k/k_head_screen_2bit_b8.bin"
Q4_INCBIN_K q4_bk_head_pick_top4x64, "build/qwen4_df_k/k_head_pick_top4x64.bin"
Q4_INCBIN_K q4_bk_head_verify_q4_0_b8,"build/qwen4_df_k/k_head_verify_rows_q4_0_b8.bin"
Q4_INCBIN_K df_bk_wmma_fp4_b8,       "build/qwen4_df_k/k_df_wmma_fp4_b8.bin"
Q4_INCBIN_K df_bk_gqa_splitkv,       "build/qwen4_df_k/k_df_causal_gqa_splitkv.bin"
Q4_INCBIN_K df_bk_gqa_reduce,        "build/qwen4_df_k/k_df_gqa_reduce.bin"
Q4_INCBIN_K df_bk_head_verify_topk16,"build/qwen4_df_k/k_head_verify_topk16_q4_0_b7.bin"
Q4_INCBIN_K q4_bk_delta128_b8_sparse,"build/qwen4_df_k/k_delta128_b8_sparse.bin"
Q4_INCBIN_K q4_bk_head_pick_toph,    "build/qwen4_df_k/k_head_pick_toph.bin"
Q4_INCBIN_K df_bk_head_verify_chunk, "build/qwen4_df_k/k_head_verify_topk16_chunk_q4_0_b7.bin"

; Freestanding 64-core Zen 5 AVX-512 VNNI DFlash2 CPU Drafter flat PIC binary
align 64, db 0
df_cpu_bm_blob:
    incbin "build/dflash2_cpu_bm.bin"
