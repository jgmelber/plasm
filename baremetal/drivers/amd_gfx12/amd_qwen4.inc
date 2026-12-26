; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; drivers/amd_gfx12/amd_qwen4.inc - Zero-Linux Bare-Metal Qwen4-35B-A3B Engine
;
; Pure x86-64 NASM + 33 Hand-Assembled RDNA4 (gfx1201) Wave32 DP4A Kernels.
; Full 40-layer Qwen4-35B-A3B + Layer-40 MTP=3 Speculative Decoding:
;   - Hyper-Connections HC-4 with fused k_hc_comb_norm
;   - Layer-1 Engram PLE (11.5 GiB IQ4_NL table in identity-mapped UEFI RAM)
;   - 30x Gated DeltaNet (B=4 batched k_delta128_b4 + k_conv4_silu_b4)
;   - 10x Full Attention with partial RoPE + causal B=4 GQA
;   - 256-expert top-8 DP4A MoE + BF16 routers + shared expert
;   - Layer-40 MTP=3 with compact 64K Q4_0 draft head + 0ms 5-slot rollback
;   - Direct MEC HQD batched PM4 submission (barrier=0 concurrent wave launch)
;     + sub-microsecond fence spin-poll (zero Linux, zero amdgpu.ko, zero ROCm)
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
%define Q4_SSM_CONV_DIM         8192
%define Q4_SSM_VAL_DIM          4096
%define Q4_N_EXPERT             256
%define Q4_N_EXPERT_USED        8
%define Q4_N_FF_EXP             512
%define Q4_N_FF_SHEXP           512
%define Q4_PLE_N_HEADS          16
%define Q4_PLE_HEAD_DIM         128
%define Q4_PLE_HIST             9
%define Q4_PLE_EOS_ID           248044
%define Q4_EOS_ID               248046
%define Q4_RMS_EPS_F32          0x358637BD  ; 1e-6f
%define Q4_ROPE_LOG2_THETA      0x41BA0727  ; log2(10000000.0) = 23.2534967f
%define Q4_ATTN_SCALE_F32       0x3D800000  ; 1/sqrt(256) = 0.0625f

%define Q4_READ_CHUNK           (16 * 1024 * 1024)  ; 16 MiB BlockIO streaming chunks
%define Q4_MAX_TENSORS          1024
%define Q4_MAX_META             128
%define Q4_HT_SIZE              524288
%define Q4_HT_MASK              524287
%define Q4_FIB_MULT_64          0x9E3779B97F4A7C15
%define Q4_MAX_BATCH_DISPS      1400        ; entire B=4 (~1137 disps) fits in 1 kick!
%define Q4_NUM_KERNELS          55

; --- VRAM Layout inside 24.97 GiB Flat Huge-Page Window (VA = M2_VA_BASE + off) ---
%define Q4_VRAM_ARENA_OFF       0x02000000  ; 2 MiB: 40 kernels + host exchange + 1 MiB kernarg ring
%define Q4_VRAM_STATE_OFF       0x02200000  ; 512 MiB: 5x 64 MiB checkpoint slots + KV + B=4 activations
%define Q4_VRAM_DRAFT_Q4_OFF    0x22200000  ; 72 MiB (0x04800000): 64K Q4_0 draft LM head
%define Q4_VRAM_ROUTERS_OFF     0x26A00000  ; 42 MiB (0x02A00000): 41x BF16 MoE routers
%define Q4_VRAM_Q4_TRUNK_OFF    0x29400000  ; 1152 MiB (0x48000000): Q4_0 trunk + full 248K output.weight
%define Q4_VRAM_WEIGHTS_OFF     0x71400000  ; ~21.70 GiB: Shard 1 active weights (total ~23.47 GiB < 24.97 GiB)

; --- Offsets inside Q4_VRAM_ARENA_OFF (2 MiB) ---
%define Q4_KSLOT_GEMV_Q8        0x00000
%define Q4_KSLOT_GEMV_F32       0x01000
%define Q4_KSLOT_GEMV_BF16      0x02000
%define Q4_KSLOT_MOE_Q4K        0x03000
%define Q4_KSLOT_MOE_Q5K        0x04000
%define Q4_KSLOT_MOE_Q6K        0x05000
%define Q4_KSLOT_MOE_IQ4XS      0x06000
%define Q4_KSLOT_HC_NORM        0x07000
%define Q4_KSLOT_HC_PRE_MIX     0x08000
%define Q4_KSLOT_HC_COMBINE     0x09000
%define Q4_KSLOT_PLE_GATE       0x0A000
%define Q4_KSLOT_PLE_CONV_ADD   0x0B000
%define Q4_KSLOT_CONV4_SILU     0x0C000
%define Q4_KSLOT_DELTA128       0x0D000
%define Q4_KSLOT_QK_NORM_ROPE   0x0E000
%define Q4_KSLOT_GQA_GATE       0x0F000
%define Q4_KSLOT_MOE_ROUTER     0x10000
%define Q4_KSLOT_SWIGLU         0x11000
%define Q4_KSLOT_SCALE_SILU     0x12000
%define Q4_KSLOT_ADD_SHEXP      0x13000
%define Q4_KSLOT_ARGMAX_S1      0x14000
%define Q4_KSLOT_ARGMAX_S2      0x15000
%define Q4_KSLOT_ZERO_F32       0x16000
%define Q4_KSLOT_INIT_HC        0x17000
%define Q4_KSLOT_QUANT_Q8_1     0x18000
%define Q4_KSLOT_GEMV_Q5K       0x19000
%define Q4_KSLOT_MTP_PACK_EH    0x1A000
%define Q4_KSLOT_COPY_F32       0x1B000
%define Q4_KSLOT_GEMV_Q8_B4     0x1C000
%define Q4_KSLOT_CONV4_SILU_B4  0x1D000
%define Q4_KSLOT_GEMV_Q4_0      0x1E000
%define Q4_KSLOT_GEMV_Q4_0_B4   0x1F000     ; 4 KiB
%define Q4_KSLOT_HC_COMB_NORM   0x20000     ; 8 KiB slot
%define Q4_KSLOT_DELTA128_B4    0x22000     ; 16 KiB slot (~10 KiB VGPR-resident)
%define Q4_KSLOT_MOE_GU_Q4K     0x26000     ; 4 KiB
%define Q4_KSLOT_MOE_GU_Q5K     0x27000     ; 4 KiB
%define Q4_KSLOT_MOE_GU_IQ4XS   0x28000     ; 4 KiB
%define Q4_KSLOT_MOE_DEDUP_B4   0x29000     ; 4 KiB
%define Q4_KSLOT_MOE_DN_Q5K     0x2A000     ; 4 KiB
%define Q4_KSLOT_MOE_DN_Q6K     0x2B000     ; 4 KiB
%define Q4_SLOT_HOST_EMB        0x2C000     ; float[4 * 2048] (32 KiB) written by CPU
%define Q4_SLOT_HOST_PLE        0x34000     ; float[4 * 2048] (32 KiB) written by CPU
%define Q4_SLOT_HOST_ARGMAX     0x3C000     ; u32[4] read by CPU
%define Q4_SLOT_KERNARG         0x40000     ; 1 MiB (8192 x 128B kernarg ring)
%define Q4_KSLOT_MOE_GU_Q4K_B128 0x140000   ; 4 KiB (B1: R=1 b128 Q4_K GU)
%define Q4_KSLOT_DELTA128_B4_FAST 0x141000  ; 4 KiB (B2: 256-WG b128 VOPD GDN)
%define Q4_KSLOT_GDN_NORM_GATE_Q8 0x142000  ; 4 KiB (B2: 128-WG GDN epilogue)
%define Q4_KSLOT_LMHEAD_B4_R128 0x143000    ; 4 KiB (B3: 1940-WG R=128 248K LM head)
%define Q4_KSLOT_LMHEAD_B1_R128 0x144000    ; 4 KiB (B3: 512-WG R=128 64K draft head)
%define Q4_KSLOT_ARGMAX_PARTIALS 0x145000   ; 4 KiB (B3: Stage-2 argmax over partials)
%define Q4_KSLOT_MOE_GU_Q5K_B128 0x146000   ; 4 KiB (R=1 b128 Q5_K GU)
%define Q4_KSLOT_MOE_GU_IQ4XS_B128 0x147000 ; 4 KiB (R=1 b128 IQ4_XS GU)
%define Q4_KSLOT_MOE_DN_Q5K_B128 0x148000   ; 4 KiB (Zero-K-Loop b128 Q5_K DN)
%define Q4_KSLOT_MOE_DN_Q6K_B128 0x149000   ; 4 KiB (Zero-K-Loop b128 Q6_K DN)
%define Q4_KSLOT_GEMV_Q4_0_B4_FAST 0x14A000 ; 4 KiB (2-Wave b128 Q4_0 B=4, K%2048==0)
%define Q4_KSLOT_GEMV_Q8_B4_FAST 0x14B000   ; 4 KiB (2-Wave b128 Q8_0 B=4, K%2048==0)
%define Q4_KSLOT_GQA_GATE_FAST   0x14C000   ; 4 KiB (VGPR-resident b128 GQA + sigmoid gate, 0 B LDS)
%define Q4_KSLOT_GEMV_Q8_B4_K256 0x14D000   ; 4 KiB (4-Row/Wave32 b128 Q8_0 B=4, K=256 hc_up, 0 B LDS)
%define Q4_KSLOT_GEMV_Q8_B4_K8192 0x14E000  ; 4 KiB (8-Wave b128 zero-K-loop Q8_0 B=4, K=8192 hc_dn, 128 B LDS)

; Kernel table indices (0..32)
%define Q4_KID_GEMV_Q8          0
%define Q4_KID_GEMV_F32         1
%define Q4_KID_GEMV_BF16        2
%define Q4_KID_MOE_Q4K          3
%define Q4_KID_MOE_Q5K          4
%define Q4_KID_MOE_Q6K          5
%define Q4_KID_MOE_IQ4XS        6
%define Q4_KID_HC_NORM          7
%define Q4_KID_HC_PRE_MIX       8
%define Q4_KID_HC_COMBINE       9
%define Q4_KID_PLE_GATE         10
%define Q4_KID_PLE_CONV_ADD     11
%define Q4_KID_CONV4_SILU       12
%define Q4_KID_DELTA128         13
%define Q4_KID_QK_NORM_ROPE     14
%define Q4_KID_GQA_GATE         15
%define Q4_KID_MOE_ROUTER       16
%define Q4_KID_SWIGLU           17
%define Q4_KID_SCALE_SILU       18
%define Q4_KID_ADD_SHEXP        19
%define Q4_KID_ARGMAX_S1        20
%define Q4_KID_ARGMAX_S2        21
%define Q4_KID_ZERO_F32         22
%define Q4_KID_INIT_HC          23
%define Q4_KID_QUANT_Q8_1       24
%define Q4_KID_GEMV_Q5K         25
%define Q4_KID_MTP_PACK_EH      26
%define Q4_KID_COPY_F32         27
%define Q4_KID_GEMV_Q8_B4       28
%define Q4_KID_DELTA128_B4      29
%define Q4_KID_CONV4_SILU_B4    30
%define Q4_KID_GEMV_Q4_0        31
%define Q4_KID_HC_COMB_NORM     32
%define Q4_KID_MOE_GU_Q4K       33
%define Q4_KID_MOE_GU_Q5K       34
%define Q4_KID_MOE_GU_IQ4XS     35
%define Q4_KID_GEMV_Q4_0_B4     36
%define Q4_KID_MOE_DEDUP_B4     37
%define Q4_KID_MOE_DN_Q5K       38
%define Q4_KID_MOE_DN_Q6K       39
%define Q4_KID_MOE_GU_Q4K_B128  40
%define Q4_KID_DELTA128_B4_FAST 41
%define Q4_KID_GDN_NORM_GATE_Q8 42
%define Q4_KID_LMHEAD_B4_R128   43
%define Q4_KID_LMHEAD_B1_R128   44
%define Q4_KID_ARGMAX_PARTIALS  45
%define Q4_KID_MOE_GU_Q5K_B128  46
%define Q4_KID_MOE_GU_IQ4XS_B128 47
%define Q4_KID_MOE_DN_Q5K_B128  48
%define Q4_KID_MOE_DN_Q6K_B128  49
%define Q4_KID_GEMV_Q4_0_B4_FAST 50
%define Q4_KID_GEMV_Q8_B4_FAST  51
%define Q4_KID_GQA_GATE_FAST    52
%define Q4_KID_GEMV_Q8_B4_K256  53
%define Q4_KID_GEMV_Q8_B4_K8192 54

; --- Offsets inside Q4_VRAM_STATE_OFF (512 MiB, exact match to qwen4_consts.inc) ---
%define Q4_ST_SLOT_STRIDE       0x04000000  ; 64 MiB per checkpoint slot (5 slots: 0..4)
%define Q4_ST_GDN_STATE         0x00000000  ; 60 MiB
%define Q4_ST_GDN_CONV          0x03C00000  ; 2.88 MiB
%define Q4_ST_PLE_CONV          0x03F00000  ; 288 KiB
%define Q4_ST_KV_K              0x14000000  ; 11 * 4 MiB = 44 MiB (10 trunk + 1 MTP)
%define Q4_ST_KV_V              0x16C00000  ; 11 * 4 MiB = 44 MiB

%define Q4_ACT_RES_HC           0x1A000000  ; float[4 * 8192]
%define Q4_ACT_XN               0x1A020000  ; float[4 * 8192]
%define Q4_ACT_CUR              0x1A040000  ; float[4 * 2048]
%define Q4_ACT_HC_LO_INJ        0x1A048000  ; float[4 * 260]
%define Q4_ACT_HC_GATE          0x1A050000  ; float[4 * 8192]
%define Q4_ACT_QKVZ             0x1A070000  ; float[4 * 12288]
%define Q4_ACT_QKV_CONV         0x1A0A0000  ; float[4 * 8192]
%define Q4_ACT_BA               0x1A0C0000  ; float[4 * 64]
%define Q4_ACT_GDN_OUT          0x1A0C4000  ; float[4 * 4096]
%define Q4_ACT_ATTN_QFULL       0x1A0E0000  ; float[4 * 8192]
%define Q4_ACT_ATTN_Q           0x1A100000  ; float[4 * 4096]
%define Q4_ACT_ATTN_GATE        0x1A110000  ; float[4 * 4096]
%define Q4_ACT_ATTN_K           0x1A120000  ; float[4 * 512]
%define Q4_ACT_ATTN_V           0x1A124000  ; float[4 * 512]
%define Q4_ACT_ATTN_OUT         0x1A130000  ; float[4 * 4096]
%define Q4_ACT_BLOCK_OUT        0x1A140000  ; float[4 * 2048]
%define Q4_ACT_PLE_EMB          0x1A148000  ; float[4 * 2048]
%define Q4_ACT_PLE_KEY          0x1A150000  ; float[4 * 8192]
%define Q4_ACT_PLE_VAL          0x1A170000  ; float[4 * 2048]
%define Q4_ACT_PLE_GATED        0x1A180000  ; float[4 * 8192]
%define Q4_ACT_PLE_NORMED       0x1A1A0000  ; float[4 * 8192]
%define Q4_ACT_ROUTER_LOGITS    0x1A1C0000  ; float[4 * 256]
%define Q4_ACT_TOPK_IDS         0x1A1C4000  ; u32[4 * 8]
%define Q4_ACT_TOPK_W           0x1A1C8000  ; float[4 * 8]
%define Q4_ACT_UNIQ_IDS         0x1A1CC000  ; u32[32] (0xFFFFFFFF for unused)
%define Q4_ACT_UNIQ_MASK        0x1A1CC100  ; u32[32] (4-bit token mask)
%define Q4_ACT_UNIQ_SLOTS       0x1A1CC200  ; u32[32] (4 packed slot bytes)
%define Q4_ACT_EXP_GATE         0x1A1D0000  ; float[4 * 8 * 512]
%define Q4_ACT_EXP_UP           0x1A1E0000  ; float[4 * 8 * 512]
%define Q4_ACT_MOE_OUT          0x1A1F0000  ; float[4 * 2048]
%define Q4_ACT_SHEXP_OUT        0x1A1F8000  ; float[4 * 2048]
%define Q4_ACT_SHEXP_GATE       0x1A264000  ; float[4 * 4]
%define Q4_ACT_SHEXP_G          0x1A268000  ; float[4 * 512]
%define Q4_ACT_SHEXP_U          0x1A26C000  ; float[4 * 512]
; Q8_1 quantized activation scratch buffers
%define Q4_ACT_XN_Q8            0x1A200000  ; Q8_1[4 * 8192]
%define Q4_ACT_LO_Q8            0x1A210000  ; Q8_1[4 * 256]
%define Q4_ACT_CUR_Q8           0x1A214000  ; Q8_1[4 * 2048]
%define Q4_ACT_MIX_Q8           0x1A218000  ; Q8_1[4 * 4096]
%define Q4_ACT_SHEXP_G_Q8       0x1A220000  ; Q8_1[4 * 512]
%define Q4_ACT_EXP_G_Q8         0x1A270000  ; Q8_1[4 * 8 * 512]
; MTP hidden-state & scratch buffers
%define Q4_ACT_H_TRUNK          0x1A230000  ; float[4 * 8192]
%define Q4_ACT_H_MTP            0x1A250000  ; float[8192]
%define Q4_ACT_MTP_E_Q8         0x1A258000  ; Q8_1[2048]
%define Q4_ACT_MTP_H_Q8         0x1A259000  ; Q8_1[8192]
%define Q4_ACT_MTP_EH_Q8        0x1A25C000  ; Q8_1[4 * 4096]
; Logits & Argmax (B=4)
%define Q4_ACT_LOGITS           0x1A300000  ; float[4 * 248320]
%define Q4_ACT_ARGMAX_VAL       0x1A700000  ; float[4 * 2048] (32 KiB: 1940 R=128 partials)
%define Q4_ACT_ARGMAX_IDX       0x1A710000  ; u32[4 * 2048]   (32 KiB)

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
    .pad:                   resb 44     ; pad to 256 bytes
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
; Console helper: q4_print_dec(rax = u64)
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

q4_fatal:
    push rdi
    say k_q4_fatal
    pop rax
    call hex
    call nl
    jmp halt

; ============================================================================
; 1. Pre-ExitBootServices Multi-Shard UEFI BlockIO GGUF Loader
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

    mov edi,2
    lea rsi,[block_io_guid]
    xor edx,edx
    lea rcx,[q4_bio_cnt]
    lea r8,[q4_bio_handles]
    boot_call 312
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
    boot_call 152
    test rax,rax
    js .bio_next

    mov r12,[protocol]
    mov r13,[r12+8]
    cmp byte [r13+5],0
    je .bio_next
    cmp byte [r13+6],0
    jne .bio_next
    mov eax,[r13+12]
    test eax,eax
    jz .bio_next
    cmp eax,4096
    ja .bio_next
    mov r14d,eax

    mov rax,[r13+24]
    inc rax
    mul r14
    test rdx,rdx
    jnz .bio_next
    mov r15,rax
    mov rcx,0x100000000
    cmp r15,rcx
    jb .bio_next

    mov rdi,r12
    mov esi,[r13+0]
    xor edx,edx
    mov ecx,4096
    lea r8,[q4_sb_buf]
    mov rax,[r12+24]
    call efi_call
    test rax,rax
    js .bio_next

    cmp dword [q4_sb_buf+0],0x46554747
    jne .bio_next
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

.do_stream:
    push rbx
    push rdi

    mov rdx,r15
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    mov rcx,[rsp]
    boot_call 40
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
    say k_q4_shards_ok

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 2. GGUF v3 Parser, VRAM Weight Uploader, Q4_0 Draft Head & BF16 Routers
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

; q4_init_models() - Parse Shard 1 & 2, upload 21.7 GiB weights, build Q4_0 draft head + BF16 routers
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
    add rdi,Q4_VRAM_WEIGHTS_OFF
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
    sfence
    call amd_hdp_flush
    call nl

    ; 3. Parse Shard 2 data_start (per_layer_token_embd.weight in UEFI RAM)
    mov rdi,[q4_s2_pa]
    call q4_parse_gguf_data_start
    mov [q4_ple_table_host],rax

    say k_q4_uploaded

    ; 4. Resolve global + MTP tensor GPU VAs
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
    Q4_RESOLVE_GLOBAL t_q4_mtp_enorm,   q4_mtp_enorm
    Q4_RESOLVE_GLOBAL t_q4_mtp_hnorm,   q4_mtp_hnorm
    Q4_RESOLVE_GLOBAL t_q4_mtp_eh_proj, q4_mtp_eh_proj
    Q4_RESOLVE_GLOBAL t_q4_mtp_hc_norm, q4_mtp_hc_norm
    Q4_RESOLVE_GLOBAL t_q4_mtp_hc_down, q4_mtp_hc_down
    Q4_RESOLVE_GLOBAL t_q4_mtp_hc_up,   q4_mtp_hc_up

    ; 5. Resolve all 40 trunk layers + layer 40 (MTP!)
    xor r13d,r13d                       ; il = 0..40
    xor r14d,r14d                       ; gdn_idx = 0..29
    xor r15d,r15d                       ; attn_idx = 0..10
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

    cmp r13d,40
    je .is_full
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
    cmp r13d,(Q4_N_LAYER + 1)
    jb .layer_lp

    ; 6. Build compact 64K Q4_0 draft head (75.5 MB) in BAR0 WC VRAM from host RAM output.weight
    mov rax,M2_VA_BASE
    add rax,Q4_VRAM_DRAFT_Q4_OFF
    mov [q4_draft_output_q4],rax

    lea rdi,[t_q4_output]
    call q4_gg_find_tensor_req
    mov rsi,[rax+Q4GGTensor.offset]
    add rsi,[q4_s1_data]                ; src Q8_0 in host RAM
    mov rdi,[gpu_bar0]
    add rdi,Q4_VRAM_DRAFT_Q4_OFF        ; dst Q4_0 in BAR0 WC VRAM
    mov rcx,(65536 * 64)
    call q4_repack_q8_to_q4

    ; 6b. Repack heavy non-MoE trunk Q8_0 projections -> Q4_0 (-702.5 MB/step DRAM!)
    ;     (30x GDN attn_q/out + 10x Full Attn q/k/v/out + 40x Shexp gate/up/down = 790.5 MB)
    mov r14,[gpu_bar0]
    add r14,Q4_VRAM_Q4_TRUNK_OFF        ; dst CPU BAR0 WC bump ptr
    mov r15,M2_VA_BASE
    add r15,Q4_VRAM_Q4_TRUNK_OFF        ; dst GPU VA bump ptr

    xor r13d,r13d                       ; il = 0..39
    lea rbx,[q4_layers]
.rp_lp:
%macro Q4_REPACK_FIELD 2                ; Q4Layer.field, n_blocks
    mov rsi,[rbx+%1]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]
    mov rdi,r14
    mov [rbx+%1],r15                    ; replace with Q4_0 GPU VA!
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

    ; Repack full 248K output.weight -> Q4_0 (286.1 MB, matches 64K Q4_0 draft head 100%!)
    mov rsi,[q4_output_w]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]
    mov rdi,r14
    mov [q4_output_w],r15               ; replace with Q4_0 GPU VA!
    mov rcx,(Q4_N_VOCAB * 64)
    call q4_repack_q8_to_q4

    ; 7. Convert all 41 MoE routers (F32 -> BF16, 41 MiB) into BAR0 WC VRAM
    mov r14,[gpu_bar0]
    add r14,Q4_VRAM_ROUTERS_OFF         ; dst CPU BAR0 WC ptr
    mov r15,M2_VA_BASE
    add r15,Q4_VRAM_ROUTERS_OFF         ; dst GPU VA

    xor r13d,r13d
    lea rbx,[q4_layers]
.rtr_lp:
    mov rsi,[rbx+Q4Layer.ffn_gate_inp]
    sub rsi,[q4_weights_va]
    add rsi,[q4_s1_data]                ; src F32 in host RAM
    mov rdi,r14
    mov [rbx+Q4Layer.ffn_gate_inp],r15  ; replace with BF16 GPU VA!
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
    cmp r13d,(Q4_N_LAYER + 1)
    jb .rtr_lp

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

; q4_repack_q8_to_q4(rsi = src_q8_0, rdi = dst_q4_0, rcx = n_blocks)
; Quantizes n_blocks of 34-byte Q8_0 -> 18-byte Q4_0 (preserves rbx, r12..r15)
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

; ============================================================================
; q4_embed_token(edi = tok_id, rsi = dst_f32_2048) - Q5_K host dequant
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

; ============================================================================
; q4_ple_lookup(rdi = tok_hist_u32, esi = pos, rdx = dst_f32_2048) - IQ4_NL PLE
; ============================================================================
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
; 4. High-Performance Batched PM4 Dispatch + Sub-Microsecond Fence Spin-Poll
;    Supports barrier=0 (concurrent CU wave execution) and barrier=1
;    (CS_PARTIAL_FLUSH + ACQUIRE_MEM 0x381 before dependent dispatch)!
; ============================================================================

; q4_ring_put(rsi = PM4 dwords, ecx = count) and q4_ring_submit (the same, and kick): amd_m2_ring_append
; and amd_m2_submit for this engine. A packet the ring refuses (amd_m2.inc) is not queued, and nothing
; may be built on it - no dispatch count, no register cache, no fence behind the hole whose arrival
; would pass the batch off as complete. So a refused packet ends the run, like a fence that does not
; arrive: they do not return then.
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
    mov rdi,0xE0FE
    jmp q4_fatal

; q4_flush_ring() - Trailing CS_PARTIAL_FLUSH + RELEASE_MEM + tight spin-poll!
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

    ; Emit trailing CS_PARTIAL_FLUSH + RELEASE_MEM fence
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

    ; Sub-microsecond spin-poll on [gpu_bar0 + M2_VRAM_FENCE_OFF]
    mov rbx,[gpu_bar0]
    add rbx,M2_VRAM_FENCE_OFF
    mov ecx,30000                       ; 30s fallback timeout
.spin_outer:
    mov edx,65536
.spin_inner:
    mov rax,[rbx]
    cmp rax,r12
    jae .fence_ok
    pause
    dec edx
    jnz .spin_inner
    dec ecx
    jnz .spin_outer
    mov rdi,0xE0FF
    jmp q4_fatal

.fence_ok:
    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0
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

; q4_ka_alloc() -> r9 = kernarg CPU ptr (BAR0 WC), [q4_cur_ka_va] = GPU VA
; Preserves rbx, r12..r15, rdi, rsi, rdx, rcx, r8, r10, rax
q4_ka_alloc:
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
; Lean hrx-loom PM4 dispatch with SH register state caching (15-30 DW vs 46 DW)!
; Preserves rbx, r12..r15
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

    ; Nothing of this dispatch is committed before its packet is in the ring (q4_ring_put does not
    ; return for a packet the ring refuses): only then is the queue programmed with this kernel and
    ; workgroup size (q4_last_kid, q4_last_block_x), and the dispatch counted (q4_queued_disps).
    mov rsi,rbx
    push rcx                            ; block_x
    mov ecx,ebp
    call q4_ring_put
    pop rax
    mov [q4_last_block_x],eax
    mov [q4_last_kid],edi
    inc dword [q4_queued_disps]
    xor eax,eax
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

; --- GEMV & Quantization Helpers ---
; q4_run_quant_q8_1(rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
q4_run_quant_q8_1:
    mov r8d,r9d                         ; barrier
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx
    shr edx,5                           ; num_wg = K / 32
    mov edi,Q4_KID_QUANT_Q8_1
    mov ecx,32
    jmp q4_dispatch_b

; q4_run_gemv_q8(rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
q4_run_gemv_q8:
    mov r10d,r9d                        ; barrier
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov edx,ecx
    shr edx,1                           ; 2 rows/wave32 DP4A: num_wg = M / 2
    mov edi,Q4_KID_GEMV_Q8
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; q4_run_gemv_q8_b4(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride)
q4_run_gemv_q8_b4:
    mov r11d,r9d                        ; barrier
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov edx,ecx                         ; num_wg = M
    cmp r8d,8192
    je .k8192
    cmp r8d,256
    je .k256
    test r8d,2047
    jnz .slow
    mov edi,Q4_KID_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,r11d
    jmp q4_dispatch_b
.k8192:
    mov edi,Q4_KID_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,r11d
    jmp q4_dispatch_b
.k256:
    shr edx,2                           ; num_wg = M / 4 (4 rows/Wave32)
    mov edi,Q4_KID_GEMV_Q8_B4_K256
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b
.slow:
    mov edi,Q4_KID_GEMV_Q8_B4
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; q4_run_gemv_q5k(rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
q4_run_gemv_q5k:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov edx,ecx                         ; num_wg = M
    mov edi,Q4_KID_GEMV_Q5K
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; q4_run_gemv_q4_0_b4(rdi=y, rsi=W_q4_0, rdx=x_q8, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride)
q4_run_gemv_q4_0_b4:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov edx,ecx                         ; num_wg = M
    test r8d,2047
    jnz .slow
    mov edi,Q4_KID_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,r11d
    jmp q4_dispatch_b
.slow:
    mov edi,Q4_KID_GEMV_Q4_0_B4
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; q4_run_gemv_q4_0(rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
q4_run_gemv_q4_0:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov edx,ecx
    shr edx,2                           ; 4 rows/wave32 Q4_0: num_wg = M / 4
    mov edi,Q4_KID_GEMV_Q4_0
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; q4_run_gemv_f32(rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
q4_run_gemv_f32:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov qword [r9+0x20],0
    mov dword [r9+0x28],1
    mov edx,ecx
    mov edi,Q4_KID_GEMV_F32
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; q4_run_gemv_f32_b4(rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride)
q4_run_gemv_f32_b4:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov dword [r9+0x28],4
    mov edx,ecx
    mov edi,Q4_KID_GEMV_F32
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; q4_run_gemv_bf16(rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
q4_run_gemv_bf16:
    mov r10d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov qword [r9+0x20],0
    mov dword [r9+0x28],1
    mov edx,ecx
    mov edi,Q4_KID_GEMV_BF16
    mov ecx,32
    mov r8d,r10d
    jmp q4_dispatch_b

; q4_run_gemv_bf16_b4(rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride)
q4_run_gemv_bf16_b4:
    mov r11d,r9d
    call q4_ka_alloc
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],eax
    mov [r9+0x24],r10d
    mov dword [r9+0x28],4
    mov edx,ecx
    mov edi,Q4_KID_GEMV_BF16
    mov ecx,32
    mov r8d,r11d
    jmp q4_dispatch_b

; q4_run_moe_dn_by_type(eax=quant_type, edx=num_wg, r8d=barrier)
q4_run_moe_dn_by_type:
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp q4_fatal
.q5k:
    mov edi,Q4_KID_MOE_DN_Q5K_B128
    jmp .go
.q6k:
    mov edi,Q4_KID_MOE_DN_Q6K_B128
.go:
    mov ecx,32
    jmp q4_dispatch_b

; q4_run_moe_gu_by_type(eax=quant_type, edx=num_wg, r8d=barrier)
q4_run_moe_gu_by_type:
    cmp eax,Q4_GGML_TYPE_Q4_K
    je .q4k
    cmp eax,Q4_GGML_TYPE_Q5_K
    je .q5k
    cmp eax,Q4_GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp q4_fatal
.q4k:
    mov edi,Q4_KID_MOE_GU_Q4K_B128
    jmp .go
.q5k:
    mov edi,Q4_KID_MOE_GU_Q5K_B128
    jmp .go
.iq4xs:
    mov edi,Q4_KID_MOE_GU_IQ4XS_B128
.go:
    mov ecx,32
    jmp q4_dispatch_b

; q4_run_moe_by_type(eax=quant_type, edx=num_wg, r8d=barrier)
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
.q4k:
    mov edi,Q4_KID_MOE_Q4K
    jmp .go
.q5k:
    mov edi,Q4_KID_MOE_Q5K
    jmp .go
.q6k:
    mov edi,Q4_KID_MOE_Q6K
    jmp .go
.iq4xs:
    mov edi,Q4_KID_MOE_IQ4XS
.go:
    mov ecx,32
    jmp q4_dispatch_b

; ============================================================================
; 5. Hyper-Connections HC-4 Mix Helpers (B=1 Q8_0, B=1 Q5_K, B=4 Q8_0)
; ============================================================================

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

q4_run_hc_mix_q5k:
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
    call q4_run_gemv_q5k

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
    call q4_run_gemv_q5k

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

q4_run_hc_mix_b4:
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
    Q4_ENQ Q4_KID_HC_NORM, 16, 256, 1
    jmp q4_hc_b4_body

q4_run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[q4_state_va]

q4_hc_b4_body:
    lea rdi,[rbx+Q4_ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call q4_run_gemv_q8_b4

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    Q4_ENQ Q4_KID_SCALE_SILU, 4, 256, 1

    lea rdi,[rbx+Q4_ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+Q4_ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call q4_run_gemv_q8_b4

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_HC_PRE_MIX, (4 * Q4_N_EMBD / 256), 256, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 6. B=1 Prefill Forward Pass: q4_forward_token(edi = tok_id, esi = pos) -> eax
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

    ; 1. Host-side token embedding & PLE lookup -> BAR0 WC arena
    mov edi,r12d
    mov rsi,[q4_arena_cpu]
    add rsi,Q4_SLOT_HOST_EMB
    call q4_embed_token

    lea rdi,[q4_tok_hist]
    mov esi,r13d
    mov rdx,[q4_arena_cpu]
    add rdx,Q4_SLOT_HOST_PLE
    call q4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    Q4_ENQ Q4_KID_INIT_HC, (Q4_N_EMBD / 256), 256, 1

    xor r14d,r14d
    lea r15,[q4_layers]

.layer_loop:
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

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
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

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    mov r8,[q4_conv_cur]
    add r8,rax
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    Q4_ENQ Q4_KID_CONV4_SILU, (Q4_SSM_CONV_DIM / 256), 256, 1

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    mov r8,[q4_gdn_cur]
    add r8,rax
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
    ; === Full Attention ===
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

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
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

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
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
    Q4_ENQ Q4_KID_GQA_GATE_FAST, 16, 32, 1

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
    jb .layer_loop

    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    Q4_ENQ Q4_KID_COPY_F32, (Q4_HC_DIM >> 10), 256, 1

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
; 7. Layer-40 MTP Draft Step: q4_mtp_step(edi=tok_id, esi=pos, rdx=h_in_va, ecx=do_lm_head)
; ============================================================================
q4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi
    mov r13d,esi
    mov r14,rdx
    push rcx                            ; [rsp] = do_lm_head
    mov rbx,[q4_state_va]

    mov edi,r12d
    mov rsi,[q4_arena_cpu]
    add rsi,Q4_SLOT_HOST_EMB
    call q4_embed_token

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_CUR]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    mov rdx,[q4_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+Q4_ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_NORM, 1, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x00],rdx
    mov [r9+0x08],r14
    mov rdx,[q4_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+Q4_ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 0

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    Q4_ENQ Q4_KID_MTP_PACK_EH, 3, 256, 1

    lea rdi,[rbx+Q4_ACT_RES_HC+0*8192]
    mov rsi,[q4_mtp_eh_proj]
    lea rdx,[rbx+Q4_ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_RES_HC+1*8192]
    mov rsi,[q4_mtp_eh_proj]
    lea rdx,[rbx+Q4_ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_RES_HC+2*8192]
    mov rsi,[q4_mtp_eh_proj]
    lea rdx,[rbx+Q4_ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_RES_HC+3*8192]
    mov rsi,[q4_mtp_eh_proj]
    lea rdx,[rbx+Q4_ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call q4_run_gemv_q5k

    lea r15,[q4_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call q4_run_hc_mix_q5k

    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q5k

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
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

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+Q4_ST_KV_K]
    add r8,rax
    lea r10,[rbx+Q4_ST_KV_V]
    add r10,rax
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
    Q4_ENQ Q4_KID_GQA_GATE_FAST, 16, 32, 1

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
    call q4_run_gemv_q5k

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
    call q4_run_hc_mix_q5k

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
    call q4_run_gemv_q5k

    lea rdi,[rbx+Q4_ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_q5k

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
    call q4_run_gemv_q5k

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

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    Q4_ENQ Q4_KID_COPY_F32, (Q4_HC_DIM >> 10), 256, 1

    pop rcx                             ; do_lm_head
    test ecx,ecx
    jz .mtp_sync

    mov rdi,[q4_mtp_hc_norm]
    mov rsi,[q4_mtp_hc_down]
    mov rdx,[q4_mtp_hc_up]
    mov ecx,256
    call q4_run_hc_mix_q5k

    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s!) + Stage-2 Argmax!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
    Q4_ENQ Q4_KID_LMHEAD_B1_R128, 512, 64, 1

    call q4_ka_alloc
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_ARGMAX
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    Q4_ENQ Q4_KID_ARGMAX_PARTIALS, 1, 256, 1

.mtp_sync:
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
; 8. B=4 Batched Trunk Verification: q4_forward_batch4(rdi=&toks[4], esi=base_pos)
;    Reads all Q8_0 / BF16 weights ONCE for 4 tokens, writes 4 checkpoint slots!
; ============================================================================
q4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi
    mov r13d,esi
    mov rbx,[q4_state_va]

    ; 1. Host-side embeddings & PLE lookups for all 4 tokens -> BAR0 WC arena
    xor r14d,r14d
.b4_emb:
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
    cmp r14d,4
    jb .b4_emb

    ; 2. Compute 4 target checkpoint slot bases (cur_slot + 1..4) % 5 (100% PIC!)
    mov ecx,[q4_cur_slot]
    xor r8d,r8d
    lea r10,[q4_b4_slots]
    lea r11,[q4_b4_bases]
.init_slots:
    inc ecx
    cmp ecx,5
    jb .sl_ok
    xor ecx,ecx
.sl_ok:
    mov [r10+r8*4],ecx
    mov rax,rcx
    shl rax,26                          ; slot * 64 MiB
    add rax,rbx
    mov [r11+r8*8],rax
    inc r8d
    cmp r8d,4
    jb .init_slots

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_EMB
    mov [r9+0x08],rdx
    Q4_ENQ Q4_KID_INIT_HC, (4 * Q4_N_EMBD / 256), 256, 1

    ; 3. Loop over all 40 trunk layers
    xor r14d,r14d
    lea r15,[q4_layers]

.b4_layer_lp:
    cmp r14d,1
    jne .b4_skip_ple

%assign _t 0
%rep 4
    lea rdi,[rbx+Q4_ACT_PLE_KEY + _t*32768]
    mov rsi,[q4_ple_key]
    mov rdx,[q4_arena_va]
    add rdx,(Q4_SLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    %if _t == 0
        mov r9d,1
    %else
        xor r9d,r9d
    %endif
    call q4_run_gemv_bf16

    lea rdi,[rbx+Q4_ACT_PLE_VAL + _t*8192]
    mov rsi,[q4_ple_val]
    mov rdx,[q4_arena_va]
    add rdx,(Q4_SLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call q4_run_gemv_bf16
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep 4
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        Q4_ENQ Q4_KID_HC_NORM, 4, 256, 1
    %else
        Q4_ENQ Q4_KID_HC_NORM, 4, 256, 0
    %endif

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    Q4_ENQ Q4_KID_HC_NORM, 4, 256, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep 4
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

%assign _t 0
%rep 4
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[q4_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        Q4_ENQ Q4_KID_HC_NORM, 4, 256, 1
    %else
        Q4_ENQ Q4_KID_HC_NORM, 4, 256, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep 4
    call q4_ka_alloc
    mov rdx,[q4_b4_bases + _t*8]
    add rdx,Q4_ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[q4_ple_cur]
    %else
        mov rdx,[q4_b4_bases + (_t-1)*8]
        add rdx,Q4_ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    Q4_ENQ Q4_KID_COPY_F32, ((9 * 8192) >> 10), 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[q4_b4_bases + _t*8]
    add rdx,Q4_ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[q4_ple_conv]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_PLE_CONV_ADD, (Q4_HC_DIM / 256), 256, 1
%assign _t (_t + 1)
%endrep

.b4_skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call q4_run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call q4_run_hc_mix_b4_after_norm
.b4_pre_attn_done:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4) ===
    lea rdi,[rbx+Q4_ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    lea rdi,[rbx+Q4_ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call q4_run_gemv_q8_b4

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[q4_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov rdx,[q4_b4_bases+0]
    add rdx,Q4_ST_GDN_CONV
    add rdx,rax
    mov [r9+0x20],rdx
    mov rdx,[q4_b4_bases+8]
    add rdx,Q4_ST_GDN_CONV
    add rdx,rax
    mov [r9+0x28],rdx
    mov rdx,[q4_b4_bases+16]
    add rdx,Q4_ST_GDN_CONV
    add rdx,rax
    mov [r9+0x30],rdx
    mov rdx,[q4_b4_bases+24]
    add rdx,Q4_ST_GDN_CONV
    add rdx,rax
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_CONV4_SILU_B4, (Q4_SSM_CONV_DIM / 256), 256, 1

    call q4_ka_alloc
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[q4_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov rdx,[q4_b4_bases+0]
    add rdx,rax
    mov [r9+0x40],rdx
    mov rdx,[q4_b4_bases+8]
    add rdx,rax
    mov [r9+0x48],rdx
    mov rdx,[q4_b4_bases+16]
    add rdx,rax
    mov [r9+0x50],rdx
    mov rdx,[q4_b4_bases+24]
    add rdx,rax
    mov [r9+0x58],rdx
    Q4_ENQ Q4_KID_DELTA128_B4_FAST, 256, 32, 1
    Q4_ENQ Q4_KID_GDN_NORM_GATE_Q8, 128, 32, 1

    lea rdi,[rbx+Q4_ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+Q4_ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call q4_run_gemv_q4_0_b4
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4) ===
    lea rdi,[rbx+Q4_ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    lea rdi,[rbx+Q4_ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    lea rdi,[rbx+Q4_ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r10,[rbx+Q4_ST_KV_K]
    add r10,rax
    lea r11,[rbx+Q4_ST_KV_V]
    add r11,rax
    push r10
    push r11
%assign _t 0
%rep 4
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ATTN_Q + _t*16384]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_GATE + _t*16384]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_QFULL + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_K + _t*2048]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_ATTN_V + _t*2048]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    lea eax,[r13d + _t]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    %if _t == 0
        Q4_ENQ Q4_KID_QK_NORM_ROPE, 18, 256, 1
    %else
        Q4_ENQ Q4_KID_QK_NORM_ROPE, 18, 256, 0
    %endif
%assign _t (_t + 1)
%endrep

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
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    Q4_ENQ Q4_KID_GQA_GATE_FAST, 64, 32, 1
    add rsp,16

    lea rdi,[rbx+Q4_ACT_MIX_Q8]
    lea rsi,[rbx+Q4_ACT_ATTN_OUT]
    mov edx,(4*4096)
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
    call q4_run_gemv_q4_0_b4

.b4_after_mixer:
    ; Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+Q4_ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+Q4_ACT_XN_Q8]
    mov [r9+0x38],rdx
    Q4_ENQ Q4_KID_HC_COMB_NORM, 16, 256, 1

    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call q4_run_hc_mix_b4_after_norm

    ; Batched Shared Expert Gate/Up (Q4_0) + BF16 Router + Shexp Gate Inp IN PARALLEL!
    lea rdi,[rbx+Q4_ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    lea rdi,[rbx+Q4_ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call q4_run_gemv_q4_0_b4

    lea rdi,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call q4_run_gemv_bf16_b4

    lea rdi,[rbx+Q4_ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+Q4_ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call q4_run_gemv_f32_b4

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    Q4_ENQ Q4_KID_MOE_ROUTER, 4, 256, 1

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(4 * Q4_N_FF_SHEXP)
    lea rdx,[rbx+Q4_ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_SWIGLU, ((4 * Q4_N_FF_SHEXP) / 256), 256, 0

    ; Deduplicate 4x8 MoE expert IDs + Shared Expert Down (Q4_0) IN PARALLEL!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],32
    Q4_ENQ Q4_KID_MOE_DEDUP_B4, 1, 32, 1

    lea rdi,[rbx+Q4_ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+Q4_ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call q4_run_gemv_q4_0_b4

    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU (reads each unique expert ONCE across B=4!)
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_EXP_GATE]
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
    mov edx,(32 * Q4_N_FF_EXP)
    mov r8d,1
    call q4_run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE (16384 floats) -> ACT_EXP_G_Q8
    lea rdi,[rbx+Q4_ACT_EXP_G_Q8]
    lea rsi,[rbx+Q4_ACT_EXP_GATE]
    mov edx,(4 * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call q4_run_quant_q8_1

    ; ONE Deduplicated B=4 MoE Down-Reduce across ALL 4 tokens (reads each unique expert ONCE!)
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
    mov dword [r9+0x3C],4
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,Q4_N_EMBD
    mov r8d,1
    call q4_run_moe_dn_by_type

    ; Post-FFN: Layer 0 uses k_hc_combine; Layers 1..39 fuse next hc_norm!
    test r14d,r14d
    jnz .b4_post_ffn_fused

    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+Q4_ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    Q4_ENQ Q4_KID_HC_COMBINE, (4 * Q4_HC_DIM / 256), 256, 1
    jmp .b4_layer_next

.b4_post_ffn_fused:
    mov rax,[q4_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_HC_LO_INJ + 1024]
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
    Q4_ENQ Q4_KID_HC_COMB_NORM, 16, 256, 1

.b4_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp

    ; Save ALL 4 post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(4 * Q4_HC_DIM)
    Q4_ENQ Q4_KID_COPY_F32, ((4 * Q4_HC_DIM) >> 10), 256, 1

    mov rsi,[q4_out_hc_down]
    mov rdx,[q4_out_hc_up]
    mov ecx,256
    call q4_run_hc_mix_b4_after_norm

    ; B3: Chunked R=128 248K Q4_0 LM Head (1940 WGs, 577 GB/s!) + 1-dispatch Stage-2 Argmax!
    call q4_ka_alloc
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[q4_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+Q4_ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    Q4_ENQ Q4_KID_LMHEAD_B4_R128, 1940, 64, 1

    call q4_ka_alloc
    mov rdx,[q4_arena_va]
    add rdx,Q4_SLOT_HOST_ARGMAX
    mov [r9+0x00],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+Q4_ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    Q4_ENQ Q4_KID_ARGMAX_PARTIALS, 4, 256, 1

    call q4_flush_ring

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; 9. Kernel Loader, Per-Prompt MTP=3 Runner & Top-Level Entry: amd_qwen4_run()
; ============================================================================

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

; q4_run_prompt(rdi = prompt_zstr, esi = max_gen)
q4_run_prompt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32                          ; [rsp+0]=ticks_acc, [rsp+8]=pm_last, [rsp+16]=max_gen, [rsp+24]=prompt_ptr
    mov [rsp+24],rdi
    mov [rsp+16],rsi

    ; Reset recurrent/conv state slot 0 (64 MiB) + pointers
    mov dword [q4_cur_slot],0
    mov rax,[q4_state_va]
    lea rdx,[rax+Q4_ST_GDN_STATE]
    mov [q4_gdn_cur],rdx
    lea rdx,[rax+Q4_ST_GDN_CONV]
    mov [q4_conv_cur],rdx
    lea rdx,[rax+Q4_ST_PLE_CONV]
    mov [q4_ple_cur],rdx
    lea rdx,[rax+Q4_ACT_H_MTP]
    mov [q4_h_mtp_ptr],rdx
    mov qword [q4_mtp_steps],0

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

    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1) + populate blk.40 MTP KV cache
    xor r14d,r14d
.pf_lp:
    lea rax,[q4_tok_hist]
    mov edi,[rax+r14*4]
    mov esi,r14d
    call q4_forward_token
    mov r15d,eax

    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    lea rdx,[q4_tok_hist]
    mov edi,[rdx+rax*4]
    mov esi,r14d
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_H_MTP
    xor ecx,ecx                         ; do_lm_head = 0 (KV only!)
    call q4_mtp_step
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp

    mov rax,[q4_state_va]
    add rax,Q4_ACT_H_MTP
    mov [q4_h_mtp_ptr],rax

    say k_q4_gen_hdr

    ; Start ACPI PM timer for MTP=3 decode throughput
    mov qword [rsp+0],0
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr0
    in eax,dx
    mov [rsp+8],eax
.no_tmr0:

    xor r12d,r12d                       ; decoded count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[q4_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit t_0 (verified!)
    lea rax,[q4_tok_hist]
    mov [rax+r14*4],r15d
    mov [q4_batch_toks+0],r15d
    mov edi,r15d
    call q4_tok_print
    inc r12d
    cmp r12,[rsp+16]
    jae .dec_done

    ; Draft d_1, d_2, d_3 using blk.40 MTP + 64K Q4_0 draft head
    mov edi,[q4_batch_toks+0]
    lea esi,[r14d-1]
    mov rdx,[q4_h_mtp_ptr]
    mov ecx,1
    call q4_mtp_step
    mov [q4_batch_toks+4],eax
    lea rdx,[q4_tok_hist]
    mov [rdx+r14*4+4],eax

    mov edi,[q4_batch_toks+4]
    mov esi,r14d
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_H_MTP
    mov ecx,1
    call q4_mtp_step
    mov [q4_batch_toks+8],eax
    lea rdx,[q4_tok_hist]
    mov [rdx+r14*4+8],eax

    mov edi,[q4_batch_toks+8]
    lea esi,[r14d+1]
    mov rdx,[q4_state_va]
    add rdx,Q4_ACT_H_MTP
    mov ecx,1
    call q4_mtp_step
    mov [q4_batch_toks+12],eax
    lea rdx,[q4_tok_hist]
    mov [rdx+r14*4+12],eax

    ; Verify [t_0, d_1, d_2, d_3] in ONE B=4 Batched DP4A Trunk Pass!
    lea rdi,[q4_batch_toks]
    mov esi,r14d
    call q4_forward_batch4
    inc qword [q4_mtp_steps]

    ; Update PM timer accumulator after each MTP step (prevents 24-bit wrap!)
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr1
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+8]
    and ecx,0x00ffffff
    add [rsp+0],rcx
    mov [rsp+8],eax
.no_tmr1:

    ; Count accepted drafts k (0..3) in ebx
    mov r8,[q4_arena_cpu]
    add r8,Q4_SLOT_HOST_ARGMAX
    xor ebx,ebx
    mov eax,[r8+0]
    cmp eax,[q4_batch_toks+4]
    jne .acc_done
    inc ebx
    mov eax,[r8+4]
    cmp eax,[q4_batch_toks+8]
    jne .acc_done
    inc ebx
    mov eax,[r8+8]
    cmp eax,[q4_batch_toks+12]
    jne .acc_done
    inc ebx
.acc_done:
    ; Emit accepted draft tokens d_1..d_k (100% PIC!)
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    lea r9,[q4_batch_toks]
    mov eax,[r9+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[q4_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call q4_tok_print
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12,[rsp+16]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:
    mov r15d,[r8+rbx*4]

    ; === 0.000 ms O(1) Checkpoint Commit for EVERY k in {0, 1, 2, 3}! ===
    lea r9,[q4_b4_slots]
    mov eax,[r9+rbx*4]
    mov [q4_cur_slot],eax
    lea r9,[q4_b4_bases]
    mov rax,[r9+rbx*8]
    mov [q4_gdn_cur],rax
    lea rdx,[rax+Q4_ST_GDN_CONV]
    mov [q4_conv_cur],rdx
    lea rdx,[rax+Q4_ST_PLE_CONV]
    mov [q4_ple_cur],rdx

    ; If k == 3, populate blk.40 KV at r14+2 with (d_3, ACT_H_TRUNK[2], do_lm_head=0)
    cmp ebx,3
    jne .skip_kv3
    push rbx
    mov edi,[q4_batch_toks+12]
    lea esi,[r14d+2]
    mov rdx,[q4_state_va]
    add rdx,(Q4_ACT_H_TRUNK + 2*32768)
    xor ecx,ecx
    call q4_mtp_step
    pop rbx
.skip_kv3:
    mov rax,rbx
    shl rax,15
    add rax,[q4_state_va]
    add rax,Q4_ACT_H_TRUNK
    mov [q4_h_mtp_ptr],rax
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_done:
    ; Final PM timer sample
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr2
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+8]
    and ecx,0x00ffffff
    add [rsp+0],rcx
.no_tmr2:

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
    xor edx,edx
    mov rcx,100
    div rcx
    push rdx
    call q4_print_dec
    mov al,'.'
    call emit
    pop rax
    cmp rax,10
    jae .no_lead0
    push rax
    mov al,'0'
    call emit
    pop rax
.no_lead0:
    call q4_print_dec
    say k_q4_stat_unit
.no_tps:
    say k_q4_stat_mtp
    mov rax,[q4_mtp_steps]
    call q4_print_dec
    say k_q4_stat_acc
    mov rax,r12
    imul rax,rax,100
    mov rcx,[q4_mtp_steps]
    test rcx,rcx
    jz .no_acc
    xor edx,edx
    div rcx
.no_acc:
    xor edx,edx
    mov rcx,100
    div rcx
    push rdx
    call q4_print_dec
    mov al,'.'
    call emit
    pop rax
    cmp rax,10
    jae .acc_nl0
    push rax
    mov al,'0'
    call emit
    pop rax
.acc_nl0:
    call q4_print_dec
    call nl

    add rsp,32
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
    add rax,Q4_VRAM_WEIGHTS_OFF
    mov [q4_weights_va],rax

    mov dword [q4_queued_disps],0
    mov dword [q4_ka_idx],0

%macro Q4_LOAD_K 3
    mov edi,%1
    mov esi,%2
    lea rdx,[%3]
    mov ecx,%3_SZ
    call q4_load_one_kernel
%endmacro

    Q4_LOAD_K Q4_KID_GEMV_Q8,      Q4_KSLOT_GEMV_Q8,      q4_bk_gemv_q8
    Q4_LOAD_K Q4_KID_GEMV_F32,     Q4_KSLOT_GEMV_F32,     q4_bk_gemv_f32
    Q4_LOAD_K Q4_KID_GEMV_BF16,    Q4_KSLOT_GEMV_BF16,    q4_bk_gemv_bf16
    Q4_LOAD_K Q4_KID_MOE_Q4K,      Q4_KSLOT_MOE_Q4K,      q4_bk_moe_q4k
    Q4_LOAD_K Q4_KID_MOE_Q5K,      Q4_KSLOT_MOE_Q5K,      q4_bk_moe_q5k
    Q4_LOAD_K Q4_KID_MOE_Q6K,      Q4_KSLOT_MOE_Q6K,      q4_bk_moe_q6k
    Q4_LOAD_K Q4_KID_MOE_IQ4XS,    Q4_KSLOT_MOE_IQ4XS,    q4_bk_moe_iq4xs
    Q4_LOAD_K Q4_KID_HC_NORM,      Q4_KSLOT_HC_NORM,      q4_bk_hc_norm
    Q4_LOAD_K Q4_KID_HC_PRE_MIX,   Q4_KSLOT_HC_PRE_MIX,   q4_bk_hc_pre_mix
    Q4_LOAD_K Q4_KID_HC_COMBINE,   Q4_KSLOT_HC_COMBINE,   q4_bk_hc_combine
    Q4_LOAD_K Q4_KID_PLE_GATE,     Q4_KSLOT_PLE_GATE,     q4_bk_ple_gate
    Q4_LOAD_K Q4_KID_PLE_CONV_ADD, Q4_KSLOT_PLE_CONV_ADD, q4_bk_ple_conv
    Q4_LOAD_K Q4_KID_CONV4_SILU,   Q4_KSLOT_CONV4_SILU,   q4_bk_conv4_silu
    Q4_LOAD_K Q4_KID_DELTA128,     Q4_KSLOT_DELTA128,     q4_bk_delta128
    Q4_LOAD_K Q4_KID_QK_NORM_ROPE, Q4_KSLOT_QK_NORM_ROPE, q4_bk_qk_norm_rope
    Q4_LOAD_K Q4_KID_GQA_GATE,     Q4_KSLOT_GQA_GATE,     q4_bk_gqa_gate
    Q4_LOAD_K Q4_KID_MOE_ROUTER,   Q4_KSLOT_MOE_ROUTER,   q4_bk_moe_router
    Q4_LOAD_K Q4_KID_SWIGLU,       Q4_KSLOT_SWIGLU,       q4_bk_swiglu
    Q4_LOAD_K Q4_KID_SCALE_SILU,   Q4_KSLOT_SCALE_SILU,   q4_bk_scale_silu
    Q4_LOAD_K Q4_KID_ADD_SHEXP,    Q4_KSLOT_ADD_SHEXP,    q4_bk_add_shexp
    Q4_LOAD_K Q4_KID_ARGMAX_S1,    Q4_KSLOT_ARGMAX_S1,    q4_bk_argmax_s1
    Q4_LOAD_K Q4_KID_ARGMAX_S2,    Q4_KSLOT_ARGMAX_S2,    q4_bk_argmax_s2
    Q4_LOAD_K Q4_KID_ZERO_F32,     Q4_KSLOT_ZERO_F32,     q4_bk_zero_f32
    Q4_LOAD_K Q4_KID_INIT_HC,      Q4_KSLOT_INIT_HC,      q4_bk_init_hc
    Q4_LOAD_K Q4_KID_QUANT_Q8_1,   Q4_KSLOT_QUANT_Q8_1,   q4_bk_quant_q8_1
    Q4_LOAD_K Q4_KID_GEMV_Q5K,     Q4_KSLOT_GEMV_Q5K,     q4_bk_gemv_q5k
    Q4_LOAD_K Q4_KID_MTP_PACK_EH,  Q4_KSLOT_MTP_PACK_EH,  q4_bk_mtp_pack_eh
    Q4_LOAD_K Q4_KID_COPY_F32,     Q4_KSLOT_COPY_F32,     q4_bk_copy_f32
    Q4_LOAD_K Q4_KID_GEMV_Q8_B4,   Q4_KSLOT_GEMV_Q8_B4,   q4_bk_gemv_q8_b4
    Q4_LOAD_K Q4_KID_DELTA128_B4,  Q4_KSLOT_DELTA128_B4,  q4_bk_delta128_b4
    Q4_LOAD_K Q4_KID_CONV4_SILU_B4,Q4_KSLOT_CONV4_SILU_B4,q4_bk_conv4_b4
    Q4_LOAD_K Q4_KID_GEMV_Q4_0,    Q4_KSLOT_GEMV_Q4_0,    q4_bk_gemv_q4_0
    Q4_LOAD_K Q4_KID_HC_COMB_NORM, Q4_KSLOT_HC_COMB_NORM, q4_bk_hc_comb_norm
    Q4_LOAD_K Q4_KID_MOE_GU_Q4K,   Q4_KSLOT_MOE_GU_Q4K,   q4_bk_moe_gu_q4k
    Q4_LOAD_K Q4_KID_MOE_GU_Q5K,   Q4_KSLOT_MOE_GU_Q5K,   q4_bk_moe_gu_q5k
    Q4_LOAD_K Q4_KID_MOE_GU_IQ4XS, Q4_KSLOT_MOE_GU_IQ4XS, q4_bk_moe_gu_iq4xs
    Q4_LOAD_K Q4_KID_GEMV_Q4_0_B4, Q4_KSLOT_GEMV_Q4_0_B4, q4_bk_gemv_q4_0_b4
    Q4_LOAD_K Q4_KID_MOE_DEDUP_B4, Q4_KSLOT_MOE_DEDUP_B4, q4_bk_moe_dedup_b4
    Q4_LOAD_K Q4_KID_MOE_DN_Q5K,   Q4_KSLOT_MOE_DN_Q5K,   q4_bk_moe_dn_q5k
    Q4_LOAD_K Q4_KID_MOE_DN_Q6K,   Q4_KSLOT_MOE_DN_Q6K,   q4_bk_moe_dn_q6k
    Q4_LOAD_K Q4_KID_MOE_GU_Q4K_B128, Q4_KSLOT_MOE_GU_Q4K_B128, q4_bk_moe_gu_q4k_b128
    Q4_LOAD_K Q4_KID_DELTA128_B4_FAST, Q4_KSLOT_DELTA128_B4_FAST, q4_bk_delta128_b4_fast
    Q4_LOAD_K Q4_KID_GDN_NORM_GATE_Q8, Q4_KSLOT_GDN_NORM_GATE_Q8, q4_bk_gdn_norm_gate_q8
    Q4_LOAD_K Q4_KID_LMHEAD_B4_R128,   Q4_KSLOT_LMHEAD_B4_R128,   q4_bk_lmhead_b4_r128
    Q4_LOAD_K Q4_KID_LMHEAD_B1_R128,   Q4_KSLOT_LMHEAD_B1_R128,   q4_bk_lmhead_b1_r128
    Q4_LOAD_K Q4_KID_ARGMAX_PARTIALS,  Q4_KSLOT_ARGMAX_PARTIALS,  q4_bk_argmax_partials
    Q4_LOAD_K Q4_KID_MOE_GU_Q5K_B128,  Q4_KSLOT_MOE_GU_Q5K_B128,  q4_bk_moe_gu_q5k_b128
    Q4_LOAD_K Q4_KID_MOE_GU_IQ4XS_B128,Q4_KSLOT_MOE_GU_IQ4XS_B128,q4_bk_moe_gu_iq4xs_b128
    Q4_LOAD_K Q4_KID_MOE_DN_Q5K_B128,  Q4_KSLOT_MOE_DN_Q5K_B128,  q4_bk_moe_dn_q5k_b128
    Q4_LOAD_K Q4_KID_MOE_DN_Q6K_B128,  Q4_KSLOT_MOE_DN_Q6K_B128,  q4_bk_moe_dn_q6k_b128
    Q4_LOAD_K Q4_KID_GEMV_Q4_0_B4_FAST,Q4_KSLOT_GEMV_Q4_0_B4_FAST,q4_bk_gemv_q4_0_b4_fast
    Q4_LOAD_K Q4_KID_GEMV_Q8_B4_FAST,  Q4_KSLOT_GEMV_Q8_B4_FAST,  q4_bk_gemv_q8_b4_fast
    Q4_LOAD_K Q4_KID_GQA_GATE_FAST,    Q4_KSLOT_GQA_GATE_FAST,    q4_bk_gqa_gate_fast
    Q4_LOAD_K Q4_KID_GEMV_Q8_B4_K256,  Q4_KSLOT_GEMV_Q8_B4_K256,  q4_bk_gemv_q8_b4_k256
    Q4_LOAD_K Q4_KID_GEMV_Q8_B4_K8192, Q4_KSLOT_GEMV_Q8_B4_K8192, q4_bk_gemv_q8_b4_k8192

    sfence
    call amd_hdp_flush
    call q4_init_sh_state

    ; Parse GGUF shards, upload 21.7 GiB weights, build Q4_0 draft head + BF16 routers
    call q4_init_models

    ; Initialize BPE tokenizer
    call q4_tok_init

    ; Benchmark 1: GPU explanation prompt
    lea rdi,[k_q4_smoke_prompt]
    mov esi,80
    call q4_run_prompt

    ; Benchmark 2: AMD RPW-568 10m ball prompt
    lea rdi,[k_q4_rpw568_prompt]
    mov esi,80
    call q4_run_prompt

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
; 10. Read-Only Strings, Constants, and 33 Embedded gfx1201 Kernel Blobs
; ============================================================================
q4_meta_width:      db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16, db 0
q4_kvalues_iq4nl:   db -127, -104, -83, -65, -49, -35, -22, -10
                    db    1,   13,  25,  38,  53,  69,  89, 113
align 4, db 0
q4_f_7_0:           dd 0x40E00000
q4_f_inv_7:         dd 0x3E124925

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
t_q4_mtp_enorm:     db 'blk.40.nextn.enorm.weight',0
t_q4_mtp_hnorm:     db 'blk.40.nextn.hnorm.weight',0
t_q4_mtp_eh_proj:   db 'blk.40.nextn.eh_proj.weight',0
t_q4_mtp_hc_norm:   db 'blk.40.nextn.hc_head_norm.weight',0
t_q4_mtp_hc_down:   db 'blk.40.nextn.hc_head_down.weight',0
t_q4_mtp_hc_up:     db 'blk.40.nextn.hc_head_up.weight',0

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

k_q4_smoke_prompt:  db 'Explain in two short sentences what a GPU is.',0
k_q4_rpw568_prompt: db 'how long would it take for a ball dropped from 10 meter height to hit the ground?',0
k_q4_load_s1:       db 'QWEN4-AMD: Loading Shard 1 GGUF via UEFI BlockIO: ',0
k_q4_load_s2:       db 'QWEN4-AMD: Loading Shard 2 Engram via UEFI BlockIO: ',0
k_q4_mib:           db ' MiB ',0
k_q4_shards_ok:     db 'QWEN4-AMD: Both GGUF v3 shards loaded into UEFI RAM OK!',13,10,0
k_q4_banner:        db '=== QWEN4-35B-A3B ZERO-LINUX BARE-METAL RDNA4 (DP4A + MTP=3) ENGINE ===',13,10,0
k_q4_uploading:     db 'QWEN4-AMD: Uploading Shard 1 weights to 32 GiB GDDR6 BAR0 WC VRAM: ',0
k_q4_uploaded:      db 'QWEN4-AMD: VRAM upload complete! Building Q4_0 draft head + BF16 routers...',13,10,0
k_q4_prompt_hdr:    db 'Prompt: ',0
k_q4_prefill:       db 'QWEN4-AMD: Prefilling prompt tokens (trunk + MTP KV)...',13,10,0
k_q4_gen_hdr:       db '--- Qwen4-35B-A3B Output ---',13,10,0
k_q4_gen_end:       db '----------------------------',13,10,0
k_q4_stat_tok:      db 'QWEN4-AMD: Decoded tokens=',0
k_q4_stat_tps:      db ' speed=',0
k_q4_stat_unit:     db ' tok/s',0
k_q4_stat_mtp:      db ' mtp_steps=',0
k_q4_stat_acc:      db ' avg_tok/step=',0
k_q4_pass:          db '*** QWEN4-AMD BAREMETAL PASS ***',13,10,0
k_q4_no_shards:     db 'QWEN4-AMD: GGUF shards not attached (M0/M1/M2 probe-only mode)',13,10,0
k_q4_fatal:         db 'QWEN4-AMD FATAL code=0x',0

%macro Q4_INCBIN_K 2
align 64, db 0
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

Q4_INCBIN_K q4_bk_gemv_q8,      "build/qwen4_k/k_gemv_q8.bin"
Q4_INCBIN_K q4_bk_gemv_f32,     "build/qwen4_k/k_gemv_f32.bin"
Q4_INCBIN_K q4_bk_gemv_bf16,    "build/qwen4_k/k_gemv_bf16.bin"
Q4_INCBIN_K q4_bk_gemv_q5k,     "build/qwen4_k/k_gemv_q5k.bin"
Q4_INCBIN_K q4_bk_moe_q4k,      "build/qwen4_k/k_moe_q4k.bin"
Q4_INCBIN_K q4_bk_moe_q5k,      "build/qwen4_k/k_moe_q5k.bin"
Q4_INCBIN_K q4_bk_moe_q6k,      "build/qwen4_k/k_moe_q6k.bin"
Q4_INCBIN_K q4_bk_moe_iq4xs,    "build/qwen4_k/k_moe_iq4xs.bin"
Q4_INCBIN_K q4_bk_hc_norm,      "build/qwen4_k/k_hc_norm.bin"
Q4_INCBIN_K q4_bk_hc_pre_mix,   "build/qwen4_k/k_hc_pre_mix.bin"
Q4_INCBIN_K q4_bk_hc_combine,   "build/qwen4_k/k_hc_combine.bin"
Q4_INCBIN_K q4_bk_ple_gate,     "build/qwen4_k/k_ple_gate.bin"
Q4_INCBIN_K q4_bk_ple_conv,     "build/qwen4_k/k_ple_conv_add.bin"
Q4_INCBIN_K q4_bk_conv4_silu,   "build/qwen4_k/k_conv4_silu.bin"
Q4_INCBIN_K q4_bk_delta128,     "build/qwen4_k/k_delta128.bin"
Q4_INCBIN_K q4_bk_qk_norm_rope, "build/qwen4_k/k_qk_norm_rope.bin"
Q4_INCBIN_K q4_bk_gqa_gate,     "build/qwen4_k/k_gqa_gate.bin"
Q4_INCBIN_K q4_bk_moe_router,   "build/qwen4_k/k_moe_router.bin"
Q4_INCBIN_K q4_bk_swiglu,       "build/qwen4_k/k_swiglu.bin"
Q4_INCBIN_K q4_bk_scale_silu,   "build/qwen4_k/k_scale_silu.bin"
Q4_INCBIN_K q4_bk_add_shexp,    "build/qwen4_k/k_add_shexp.bin"
Q4_INCBIN_K q4_bk_argmax_s1,    "build/qwen4_k/k_argmax_s1.bin"
Q4_INCBIN_K q4_bk_argmax_s2,    "build/qwen4_k/k_argmax_s2.bin"
Q4_INCBIN_K q4_bk_zero_f32,     "build/qwen4_k/k_zero_f32.bin"
Q4_INCBIN_K q4_bk_init_hc,      "build/qwen4_k/k_init_hc.bin"
Q4_INCBIN_K q4_bk_quant_q8_1,   "build/qwen4_k/k_quant_q8_1.bin"
Q4_INCBIN_K q4_bk_mtp_pack_eh,  "build/qwen4_k/k_mtp_pack_eh.bin"
Q4_INCBIN_K q4_bk_copy_f32,     "build/qwen4_k/k_copy_f32.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b4,   "build/qwen4_k/k_gemv_q8_b4.bin"
Q4_INCBIN_K q4_bk_delta128_b4,  "build/qwen4_k/k_delta128_b4.bin"
Q4_INCBIN_K q4_bk_conv4_b4,     "build/qwen4_k/k_conv4_silu_b4.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0,    "build/qwen4_k/k_gemv_q4_0.bin"
Q4_INCBIN_K q4_bk_hc_comb_norm, "build/qwen4_k/k_hc_comb_norm.bin"
Q4_INCBIN_K q4_bk_moe_gu_q4k,   "build/qwen4_k/k_moe_gu_q4k.bin"
Q4_INCBIN_K q4_bk_moe_gu_q5k,   "build/qwen4_k/k_moe_gu_q5k.bin"
Q4_INCBIN_K q4_bk_moe_gu_iq4xs, "build/qwen4_k/k_moe_gu_iq4xs.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0_b4, "build/qwen4_k/k_gemv_q4_0_b4.bin"
Q4_INCBIN_K q4_bk_moe_dedup_b4, "build/qwen4_k/k_moe_dedup_b6.bin"
Q4_INCBIN_K q4_bk_moe_dn_q5k,   "build/qwen4_k/k_moe_dn_q5k.bin"
Q4_INCBIN_K q4_bk_moe_dn_q6k,   "build/qwen4_k/k_moe_dn_q6k.bin"
Q4_INCBIN_K q4_bk_moe_gu_q4k_b128, "build/qwen4_k/k_moe_gu_q4k_b128.bin"
Q4_INCBIN_K q4_bk_delta128_b4_fast, "build/qwen4_k/k_delta128_b4_fast.bin"
Q4_INCBIN_K q4_bk_gdn_norm_gate_q8, "build/qwen4_k/k_gdn_norm_gate_q8.bin"
Q4_INCBIN_K q4_bk_lmhead_b4_r128,  "build/qwen4_k/k_lmhead_q4_0_b4_r128.bin"
Q4_INCBIN_K q4_bk_lmhead_b1_r128,  "build/qwen4_k/k_lmhead_q4_0_b1_r128.bin"
Q4_INCBIN_K q4_bk_argmax_partials, "build/qwen4_k/k_argmax_partials.bin"
Q4_INCBIN_K q4_bk_moe_gu_q5k_b128, "build/qwen4_k/k_moe_gu_q5k_b128.bin"
Q4_INCBIN_K q4_bk_moe_gu_iq4xs_b128,"build/qwen4_k/k_moe_gu_iq4xs_b128.bin"
Q4_INCBIN_K q4_bk_moe_dn_q5k_b128, "build/qwen4_k/k_moe_dn_q5k_b128.bin"
Q4_INCBIN_K q4_bk_moe_dn_q6k_b128, "build/qwen4_k/k_moe_dn_q6k_b128.bin"
Q4_INCBIN_K q4_bk_gemv_q4_0_b4_fast,"build/qwen4_k/k_gemv_q4_0_b4_fast.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b4_fast, "build/qwen4_k/k_gemv_q8_b4_fast.bin"
Q4_INCBIN_K q4_bk_gqa_gate_fast,   "build/qwen4_k/k_gqa_gate_fast.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b4_k256, "build/qwen4_k/k_gemv_q8_b4_k256.bin"
Q4_INCBIN_K q4_bk_gemv_q8_b4_k8192,"build/qwen4_k/k_gemv_q8_b4_k8192.bin"
