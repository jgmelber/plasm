; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/dflash2/dflash2_consts.inc
; RadixArk/Muse-Spark-Open-DFlash2 (B=8 / Native B=16, BF16) Constants, Layer Struct & Workspace
;
; Verified against /work/Muse-Spark-Open-DFlash2/config.json:
; - DFlash2DraftModel (model_type: "qwen3"), pure bfloat16 (9.2 GiB, 4 shards)
; - num_hidden_layers = 5, all sliding_attention (sliding_window = 2048, is_causal = false)
; - target_layer_ids = [1, 16, 30, 44, 59] (5 taps -> fc: 40960 -> 8192)
; - hidden_size = 8192, intermediate_size = 28672, hidden_act = "silu", rms_norm_eps = 1e-5
; - GQA: 64 Q heads, 8 KV heads, head_dim = 128, rope_theta = 500000
; - block_size = 8, mask_token_id = 200002
; - conv_group_size = 16, conv_kernel_size = 2 (512 groups, 2048 proj rows)
; - selector_rank = 256, selector_top_k = 16
; - vocab_size = 202048, final_logit_softcapping = 20.0, output_multiplier = 0.176776695
; ============================================================================

; --- Parallelism defaults (DPX 8-way TP8; override with -DMS_SPX_TP4) ---
%ifdef MS_SPX_TP4
%define DF_TP_SIZE              4
%define DF_Q_PER_GPU            16              ; 64 / 4
%define DF_KV_PER_GPU           2               ; 8 / 4
%define DF_Q_DIM_PER_GPU        2048            ; 16 * 128
%define DF_KV_DIM_PER_GPU       256             ; 2 * 128
%define DF_INTER_PER_GPU        7168            ; 28672 / 4
%define DF_VOCAB_PER_GPU        50512           ; 202048 / 4
%else
%define DF_TP_SIZE              8
%define DF_Q_PER_GPU            8               ; 64 / 8
%define DF_KV_PER_GPU           1               ; 8 / 8
%define DF_Q_DIM_PER_GPU        1024            ; 8 * 128
%define DF_KV_DIM_PER_GPU       128             ; 1 * 128
%define DF_INTER_PER_GPU        3584            ; 28672 / 8
%define DF_VOCAB_PER_GPU        25256           ; 202048 / 8
%endif

; --- Fixed DFlash2 Draft Model Geometry ---
%define DF_N_LAYER              5
%define DF_N_SHARDS             1
%define DF_N_TAPS               5
%define DF_TAP_0                1
%define DF_TAP_1                16
%define DF_TAP_2                30
%define DF_TAP_3                44
%define DF_TAP_4                59
; Bitmask for target_layer_ids = [1, 16, 30, 44, 59]:
; (1<<1) | (1<<16) | (1<<30) | (1<<44) | (1<<59)
%define DF_TAP_MASK             0x0800100040010002

%define DF_HIDDEN               8192
%define DF_FC_IN                40960           ; 5 * 8192
%define DF_INTER                28672
%define DF_VOCAB                202048

%define DF_N_HEAD               64
%define DF_N_KV_HEAD            8
%define DF_GQA_RATIO            8               ; 64 / 8
%define DF_HEAD_DIM             128
%define DF_Q_DIM                8192            ; 64 * 128
%define DF_KV_DIM               1024            ; 8 * 128

%define DF_SLIDING_WINDOW       2048
%define DF_IS_CAUSAL            0               ; non-causal block attention
%define DF_BLOCK_SIZE           8               ; default B=8 block size & max context tap batch
%define DF_MAX_BLOCK            16              ; max native single-pass block size (B=16)
%define DF_MASK_TOKEN_ID        200002

%define DF_CONV_GROUP_SIZE      16
%define DF_CONV_KERNEL_SIZE     2
%define DF_CONV_GROUPS          512             ; 8192 / 16
%define DF_CONV_PROJ_OUT        2048            ; 2 sides * 2 taps * 512 groups

%define DF_SELECTOR_RANK        256
%define DF_SELECTOR_TOP_K       16

; --- Exact IEEE-754 F32 Constants ---
%define DF_RMS_EPS_F32          0x3727C5AC      ; 1e-5f
%define DF_ROPE_THETA_F32       0x48F42400      ; 500000.0f
%define DF_ROPE_LOG2_THETA_F32  0x41978D50      ; log2(500000.0) = 18.9315686f
%define DF_ATTN_SCALE_F32       0x3DB504F3      ; 1 / sqrt(128) = 0.08838835f
%define DF_LOG2E_F32            0x3FB8AA3B      ; log2(e) = 1.44269504f
%define DF_SOFTCAP_F32          0x41A00000      ; 20.0f
%define DF_INV_SOFTCAP_F32      0x3D4CCCCD      ; 0.05f (1 / 20.0)
%define DF_OUT_MULT_F32         0x3E3504F3      ; 0.176776695f (1 / sqrt(32))

; --- Per-layer weight & KV-ring record (per GPU, 256 bytes/layer) ---
; Matches RadixArk/Muse-Spark-Open-DFlash2 safetensors schema (pure BF16):
; layers.<0..4>.* (or model.layers.<0..4>.*)
struc DFlashLayer
    ; Norms (replicated BF16)
    .input_layernorm:           resq 1          ; +0x00 input_layernorm.weight [8192]
    .post_attn_layernorm:       resq 1          ; +0x08 post_attention_layernorm.weight [8192]
    .q_norm:                    resq 1          ; +0x10 self_attn.q_norm.weight [128]
    .k_norm:                    resq 1          ; +0x18 self_attn.k_norm.weight [128]

    ; Attention Projections (BF16, TP8 sharded)
    .q_proj:                    resq 1          ; +0x20 self_attn.q_proj.weight ([1024, 8192]/GPU)
    .k_proj:                    resq 1          ; +0x28 self_attn.k_proj.weight ([128, 8192]/GPU)
    .v_proj:                    resq 1          ; +0x30 self_attn.v_proj.weight ([128, 8192]/GPU)
    .o_proj:                    resq 1          ; +0x38 self_attn.o_proj.weight ([8192, 1024]/GPU)

    ; SwiGLU MLP Projections (BF16, TP8 sharded)
    .gate_proj:                 resq 1          ; +0x40 mlp.gate_proj.weight ([3584, 8192]/GPU)
    .up_proj:                   resq 1          ; +0x48 mlp.up_proj.weight ([3584, 8192]/GPU)
    .down_proj:                 resq 1          ; +0x50 mlp.down_proj.weight ([8192, 3584]/GPU)

    ; Dynamic Grouped Depthwise Conv (kernel_size=2, group_size=16, 512 groups)
    .attn_conv_base:            resq 1          ; +0x58 attention_conv.base_kernel ([2, 2, 8192] rep)
    .attn_conv_proj:            resq 1          ; +0x60 attention_conv.kernel_projection.weight ([2048, 8192] rep)
    .mlp_conv_base:             resq 1          ; +0x68 mlp_conv.base_kernel ([2, 2, 8192] rep)
    .mlp_conv_proj:             resq 1          ; +0x70 mlp_conv.kernel_projection.weight ([2048, 8192] rep)

    ; Sliding-window Context KV Ring Buffers (F32 [2048, DF_KV_PER_GPU, 128])
    .k_ring:                    resq 1          ; +0x78 K ring buffer VA (1 MiB/layer/GPU TP8)
    .v_ring:                    resq 1          ; +0x80 V ring buffer VA (1 MiB/layer/GPU TP8)

    ; Fused concatenated BF16 projection pointers (zero extra VRAM: aliases q/k/v and gate/up!)
    .kv_proj:                   resq 1          ; +0x88 [2*kv_dim_pg, 8192] (= k_proj, contiguous with v_proj)
    .qkv_proj:                  resq 1          ; +0x90 [q_dim_pg+2*kv_dim_pg, 8192] (= q_proj, contiguous Q;K;V)
    .gate_up_proj:              resq 1          ; +0x98 [2*inter_pg, 8192] (= gate_proj, contiguous Gate;Up)

    ._pad:                      resq 12         ; +0xA0..+0xFF (256B aligned)
endstruc

; --- Per-GPU Forward Pass Workspace Byte Offsets (64B aligned, sized for DF_MAX_BLOCK = 16) ---
; Single contiguous VRAM/P2P scratch allocation per GPU (~8.67 MiB/GPU, covers both TP8 & TP4)
%define DF_WS_TAPS_BF16         0x000000        ; bf16[16, 40960] = 1,310,720 B (0x140000)
%define DF_WS_CTX_F32           0x140000        ; f32[16, 8192] = 524,288 B (0x080000)
%define DF_WS_X_F32             0x1C0000        ; f32[16, 8192] = 524,288 B (0x080000)
%define DF_WS_NORM_F32          0x240000        ; f32[16, 8192] = 524,288 B (0x080000)
%define DF_WS_NORM_BF16         0x2C0000        ; bf16[16, 8192] = 262,144 B (0x040000)
%define DF_WS_CONV_DYN          0x300000        ; f32[16, 2048] = 131,072 B (0x020000)
%define DF_WS_CONV_OUT          0x320000        ; f32[16, 8192] = 524,288 B (0x080000)
%define DF_WS_Q_F32             0x3A0000        ; f32[16, DF_Q_DIM_PER_GPU] = 65,536 B (0x010000 TP8 / 0x020000 TP4)
%define DF_WS_K_BLK             0x3C0000        ; f32[16, DF_KV_DIM_PER_GPU] = 8,192 B (0x002000 TP8 / 0x004000 TP4)
%define DF_WS_V_BLK             0x3C4000        ; f32[16, DF_KV_DIM_PER_GPU] = 8,192 B (0x002000 TP8 / 0x004000 TP4)
%define DF_WS_ATT_F32           0x3C8000        ; f32[16, DF_Q_DIM_PER_GPU] = 65,536 B (0x010000 TP8 / 0x020000 TP4)
%define DF_WS_ATT_BF16          0x3E8000        ; bf16[16, DF_Q_DIM_PER_GPU] = 32,768 B (0x008000 TP8 / 0x010000 TP4)
%define DF_WS_GATE_F32          0x3F8000        ; f32[16, DF_INTER_PER_GPU] = 229,376 B (0x038000 TP8 / 0x070000 TP4)
%define DF_WS_UP_F32            0x468000        ; f32[16, DF_INTER_PER_GPU] = 229,376 B (0x038000 TP8 / 0x070000 TP4)
%define DF_WS_MLP_BF16          0x4D8000        ; bf16[16, DF_INTER_PER_GPU] = 114,688 B (0x01C000 TP8 / 0x038000 TP4)
%define DF_WS_PARTIAL_F32       0x510000        ; f32[16, 8192] = 524,288 B (0x080000)
%define DF_WS_SEL_PROJ          0x590000        ; f32[16, 256] = 16,384 B (0x004000)
%define DF_WS_LOGITS            0x594000        ; f32[16, DF_VOCAB_PER_GPU] = 1,616,384 B (TP8) / 3,232,768 B (TP4)
%define DF_WS_TOTAL_BYTES       0x8AC000        ; 9,093,120 B (~8.67 MiB, covers both TP8 & TP4 at B=16)
