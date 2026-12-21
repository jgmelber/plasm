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
; Context positions. Default build: Plasm's dense KV cache, 2048 positions. -DQSA_CTX (gfx1151 builds,
; arch/gfx1151/tools/build_qwen4.sh): QSA long-context attention over the context store of qwen4_ctx.inc, sized by
; -DQ4_MAX_SEQ=N (a multiple of 1024 in 4096..1048576, default 16384).
%ifdef QSA_CTX
%ifndef Q4_MAX_SEQ
%define Q4_MAX_SEQ              16384
%endif
%if (Q4_MAX_SEQ % 1024) != 0 || Q4_MAX_SEQ < 4096 || Q4_MAX_SEQ > 1048576
%error "Q4_MAX_SEQ must be a multiple of 1024 in 4096..1048576"
%endif
%else
%ifdef Q4_MAX_SEQ
%error "-DQ4_MAX_SEQ needs -DQSA_CTX (the dense KV cache holds 2048 positions)"
%endif
%define Q4_MAX_SEQ              2048
%endif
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
    .state_idx:             resd 1      ; +0xD0 index into GDN (0..29) or KV/ctx (0..10) cache
    .pad0:                  resd 1      ; +0xD4
    ; QSA indexer (full-attention layers and blk.40 only; 0 on GDN layers)
    .idx_qk:                resq 1      ; +0xD8 BF16 [640 x 2048]: index_q_proj rows 0..511, index_k_proj 512..639
    .idx_q_norm:            resq 1      ; +0xE0 F32 [128]
    .idx_k_norm:            resq 1      ; +0xE8 F32 [128]
    .pad:                   resb 16     ; pad to 256 bytes
endstruc

; --- Speculative MTP Configuration (override with -DMTP_K=3|4|5) ---
%ifndef MTP_K
%define MTP_K                   3           ; 3 draft tokens -> B=4 parallel verify (sweet spot for 1-layer blk.40 MTP)
%endif
%define B_VERIFY                (MTP_K + 1) ; 4, 5, or 6
%define ST_N_SLOTS              7           ; 7-slot checkpoint ring (0ms rollback on k=0..5!)

; --- GPU Runtime State & Activation Buffer Offsets (inside 640 MiB state BO) ---
; 7 x 64 MiB state slots (0..6) = 448 MiB for 0.000ms zero-copy MTP rollback on ANY k in 0..5!
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%ifndef QSA_CTX
%define ST_KV_K             0x1C000000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB (10 trunk + 1 MTP)
%define ST_KV_V             0x1EC00000  ; 11 * 2048 * 2 * 256 * 4 = 44 MiB
%endif
; -DQSA_CTX: K/V live in the context store g_ctx (qwen4_ctx.inc); 0x1C000000..0x22000000 holds the QSA scratch.

; Activation scratch buffers (starting at +0x22000000, sized for up to B=6 batch!)
%define ACT_RES_HC          0x22000000  ; float[6 * 8192]   (192 KiB)
%define ACT_XN              0x22030000  ; float[6 * 8192]   (192 KiB)
%define ACT_CUR             0x22060000  ; float[6 * 2048]   (48 KiB)
%define ACT_HC_LO_INJ       0x22070000  ; float[6 * 512]    (12 KiB, stride 2048B)
%define ACT_HC_GATE         0x22080000  ; float[6 * 8192]   (192 KiB)
%define ACT_QKVZ            0x220B0000  ; float[6 * 12288]  (288 KiB)
%define ACT_QKV_CONV        0x22100000  ; float[6 * 8192]   (192 KiB)
%define ACT_BA              0x22130000  ; float[6 * 64]     (1.5 KiB)
%define ACT_GDN_OUT         0x22134000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_QFULL      0x22150000  ; float[6 * 8192]   (192 KiB)
%define ACT_ATTN_Q          0x22180000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_GATE       0x221A0000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_K          0x221C0000  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_V          0x221C4000  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_OUT        0x221D0000  ; float[6 * 4096]   (96 KiB)
%define ACT_BLOCK_OUT       0x221F0000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_EMB         0x22200000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_KEY         0x22210000  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_VAL         0x22240000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_GATED       0x22250000  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_NORMED      0x22280000  ; float[6 * 8192]   (192 KiB)
%define ACT_ROUTER_LOGITS   0x222B0000  ; float[6 * 256]    (6 KiB)
%define ACT_TOPK_IDS        0x222B4000  ; u32[6 * 8]
%define ACT_TOPK_W          0x222B8000  ; float[6 * 8]
%define ACT_UNIQ_IDS        0x222BC000  ; u32[48] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       0x222BC100  ; u32[48] (6-bit token mask)
%define ACT_UNIQ_SLOTS      0x222BC200  ; u32[48] (6 packed 4-bit slot nibbles)
%define ACT_EXP_GATE        0x222C0000  ; float[6 * 8 * 512] (96 KiB)
%define ACT_EXP_UP          0x222E0000  ; float[6 * 8 * 512] (96 KiB)
%define ACT_MOE_OUT         0x22300000  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_OUT       0x22310000  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_GATE      0x22320000  ; float[6 * 4]
%define ACT_SHEXP_G         0x22324000  ; float[6 * 512]     (12 KiB)
%define ACT_SHEXP_U         0x22328000  ; float[6 * 512]     (12 KiB)
; Q8_1 quantized activation scratch buffers (40 bytes / 32 elements, sized for B=6!)
%define ACT_XN_Q8           0x22330000  ; Q8_1[6 * 8192]     (60 KiB)
%define ACT_LO_Q8           0x22340000  ; Q8_1[6 * 256]      (1.92 KiB)
%define ACT_CUR_Q8          0x22344000  ; Q8_1[6 * 2048]     (15 KiB)
%define ACT_MIX_Q8          0x22348000  ; Q8_1[6 * 4096]     (30 KiB)
%define ACT_SHEXP_G_Q8      0x22350000  ; Q8_1[6 * 512]      (3.84 KiB)
%define ACT_EXP_G_Q8        0x22354000  ; Q8_1[6 * 8 * 512]  (30 KiB)
; MTP hidden-state & scratch buffers
%define ACT_H_TRUNK         0x22360000  ; float[6 * 8192]   (192 KiB: saved post-L39 res_hc for B=6!)
%define ACT_H_MTP           0x22390000  ; float[8192]       (32 KiB: current MTP h_prev/h_next)
%define ACT_MTP_E_Q8        0x22398000  ; Q8_1[2048]        (2560 B)
%define ACT_MTP_H_Q8        0x22399000  ; Q8_1[8192]        (10240 B)
%define ACT_MTP_EH_Q8       0x2239C000  ; Q8_1[4 * 4096]    (20480 B)
; Logits & Argmax (sized for B=6 tokens = 6 * 1 MiB = 6 MiB!)
%define ACT_LOGITS          0x22400000  ; float[6 * 248320] (~6 MiB)
%define ACT_ARGMAX_VAL      0x22A00000  ; float[6 * 2048] (48 KiB: holds 4x1940 R=128 LM head partials!)
%define ACT_ARGMAX_IDX      0x22A10000  ; u32[6 * 2048]   (48 KiB)
%define ACT_ARGMAX_OUT      0x22A20000  ; u32[6]
%ifdef LMH_SCREEN
; -DLMH_SCREEN (gfx1151 build): the MTP draft head through a 2-bit screen (lmh_screen.inc, run_draft_lmh,
; arch/gfx1151/engines/qwen4ctx/gen_lmh.py). Region 0x22B00000..0x22B42000 (tasks/SLOTS.md).
%define LMH_DRAFT_ROWS      65536       ; the draft head: the first 64K rows of output.weight (g_draft_output_q4)
%define ACT_LMH_T           0x22B00000  ; float[65536] screen scores (256 KiB)
%define ACT_LMH_CM          0x22B40000  ; float[512]   per-128-row screen maxima (2 KiB)
%define ACT_LMH_SYNC        0x22B41000  ; u32[2]       workgroup counter (0 between launches) + threshold key
%define LMH_K               64          ; candidates: rows >= the 64th largest per-128-row screen maximum
%endif
%define ST_TOTAL_SIZE       0x28000000  ; 640 MiB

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
%define KSLOT_HOST_EMB      0x30000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_PLE      0x3C000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_ARGMAX   0x48000     ; u32[6] read by CPU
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
%define KSLOT_GQA_GATE_FAST     0x58000     ; 4 KiB (VGPR-resident b128 GQA + sigmoid gate, 0 B LDS, 36 VGPRs)
%define KSLOT_GEMV_Q8_B4_K256   0x59000     ; 4 KiB (4-row/Wave32 b128 Q8_0 B=4, K=256 hc_up, 0 B LDS)
%define KSLOT_GEMV_Q8_B4_K8192  0x5A000     ; 4 KiB (8-wave b128 zero-K-loop Q8_0 B=4, K=8192 hc_dn, 128 B LDS)
; QSA long-context kernels (-DQSA_CTX; gfx1151 LLVM asm, arch/gfx1151/engines/qwen4ctx), 8 KiB slots
%define KSLOT_QSA_QK_ROPE       0x60000
%define KSLOT_QSA_IPREP         0x62000
%define KSLOT_QSA_SCORE         0x64000
%define KSLOT_QSA_TOPK          0x66000
%define KSLOT_QSA_ATTN          0x68000
%define KSLOT_QSA_COMBINE       0x6A000
%define KSLOT_QSA_SLOT_SIZE     0x2000
%ifdef GFX1151_DEC
; native gfx1151 decode kernels (-DGFX1151_DEC, set by arch/gfx1151/tools/build_qwen4.sh; needs QSA_CTX), 4 KiB slots
%define KSLOT_DEC_ROUTER_DEDUP  0x6C000     ; router softmax/top-8 + expert dedup, one dispatch
%define KSLOT_DEC_SLOT_SIZE     0x1000
%ifdef DEC_PREFETCH
%define KSLOT_DEC_PREFETCH      0x6D000     ; weight prefetch into the MALL (-DDEC_PREFETCH, gen_prefetch.py)
%endif
%endif
%ifdef LMH_SCREEN
; LM-head screen kernels (-DLMH_SCREEN, set by arch/gfx1151/tools/build_qwen4.sh; needs QSA_CTX; gfx1151 LLVM asm,
; arch/gfx1151/engines/qwen4ctx/gen_lmh.py). Region 0x70000..0x73000 (tasks/SLOTS.md).
%define KSLOT_LMH_SCREEN_B1     0x70000     ; 8 KiB
%define KSLOT_LMH_PICK          0x72000     ; 4 KiB
%endif
%ifdef QSA_CTX
%ifdef LMH_SCREEN
%define KSLOT_CODE_SIZE         0x73000     ; 460 KiB code arena
%elifdef GFX1151_DEC
%ifdef DEC_PREFETCH
%define KSLOT_CODE_SIZE         0x6E000     ; 440 KiB code arena
%else
%define KSLOT_CODE_SIZE         0x6D000     ; 436 KiB code arena
%endif
%else
%define KSLOT_CODE_SIZE         0x6C000     ; 432 KiB code arena
%endif
%else
%define KSLOT_CODE_SIZE         0x60000     ; 384 KiB code arena
%endif
%define KSLOT_KERNARG           0x4B000
%define KSLOT_KERNARG_BASE  0x50000     ; 5632 * 128B = 704 KiB kernarg ring for B=6 async AQL
%define KSLOT_KERNARG_STRIDE 128
%define KSLOT_ARENA_SIZE    0x100000    ; 1 MiB
