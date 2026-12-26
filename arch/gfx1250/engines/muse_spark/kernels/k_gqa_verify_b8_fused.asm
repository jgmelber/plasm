; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_b8_fused.asm - Fused B=8 GQA + O-Norm + Gate + BF16
;
; Causal B=8 GQA verify for Meta Muse Spark (TP8: 16 Q / 2 KV, TP4: 32 Q / 4 KV,
; GQA ratio = 8, head_dim = 64, SWA window = 2048 vs full causal) with:
; 1. Online-softmax scaled dot-product GQA attention (scale = 1/sqrt(64) = 0.125f)
; 2. Fused per-head weightless O-Norm (head_dim = 64, eps = 1e-5, zero LDS)
; 3. Fused sigmoid(attn_gate) multiplication
; 4. Fused round-to-nearest-even BF16 pack written directly to out_bf16[B, q_heads_pg*64]
;
; Eliminates both k_attn_gate_muse AND k_f32_to_bf16 before o_proj (-124 dispatches/step).
; 1 Wave32 (block_x=32) per (tok, q_head), zero LDS:
; - Lane l (0..31) owns adjacent head_dim pair (2*l, 2*l + 1)
; - Stores 1 packed u32 (2x BF16) per lane via R4_GLOBAL_STORE_B32
;
; Kernarg (64B):
; +0x00: u64 out_bf16 (bf16[B, q_heads_pg, 64] = bf16[B, 1024] in TP8)
; +0x08: u64 qkv_in (f32[B, q_heads_pg, 64], rotated & scaled Q)
; +0x10: u64 attn_gate (f32[B, q_heads_pg, 64])
; +0x18: u64 k_cache (f32[max_seq, kv_heads_pg, 64])
; +0x20: u64 v_cache (f32[max_seq, kv_heads_pg, 64])
; +0x28: u32 base_pos (starting sequence position of token 0)
; +0x2C: u32 B (batch size, e.g. 8)
; +0x30: u32 is_full_attn (0 = SWA window 2048, 1 = Full causal)
; +0x34: u32 q_heads_pg (16 in TP8, 32 in TP4)
; +0x38: u32 kv_heads_pg (2 in TP8, 4 in TP4)
; +0x3C: u32 _pad
; Launch: block_x = 32, grid_x = B * q_heads_pg * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * q_heads_pg + q_h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=qkv_in, s[8:9]=attn_gate, s[10:11]=k_cache
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_cache, s14=base_pos, s15=B, s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=_pad
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (tok = s20, q_h = s21)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 17
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 15                     ; tok < B?
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; GQA mapping: kv_h = q_h >> 3 (8 Q heads per KV head in both TP8 and TP4)
    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kv_h

    ; Causal & sliding window bounds: [t_start = s24, t_end = s23)
    R4_S_ADD_CO_U32      23, 14, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)           ; s23 = t_end = base_pos + tok + 1
    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = t_start = 0

    R4_S_CMP_EQ_U32      16, R_IMM(0)               ; is_full_attn == 0 (SWA)?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     25, 2048                   ; SWA window = 2048
    R4_S_CMP_LT_U32      25, 23                     ; 2048 < t_end?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 25                 ; t_start = t_end - 2048
.win_done:

    ; Advance out_bf16 by tgid * 128 (64 BF16s = 128B), qkv_in & attn_gate by tgid * 256 (64 F32s = 256B)
    R4_S_LSHL_B32        25, 2, R_IMM(7)            ; tgid * 128
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        25, 2, R_IMM(8)            ; tgid * 256
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance k_cache and v_cache to (t_start * kv_heads_pg + kv_h) * 256
    R4_S_MUL_I32         25, 24, 18
    R4_S_ADD_CO_U32      25, 25, 22
    R4_S_LSHL_B32        25, 25, R_IMM(8)
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Per-token KV byte stride = kv_heads_pg * 256
    R4_S_LSHL_B32        26, 18, R_IMM(8)           ; s26 = kv_step

    ; Load Q[tok, q_h, 2*lane .. 2*lane+1] -> v[2:3]
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (b64 byte offset)
    R4_GLOBAL_LOAD_B64   2, 1, 6, 0                 ; v[2:3] = (q0, q1)
    R4_S_WAIT_LOADCNT    0

    ; Initialize online softmax state
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o0 = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = o1 = 0.0f
    R4_V_MOV_B32_LIT     6, 0xF149F2CA              ; v6 = m_i = -1e30f
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = l_i = 0.0f

    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; s25 = +log2(e)
    R4_S_MOV_B32_LIT     27, 0x3E000000             ; s27 = 1 / sqrt(64) = 0.125f

.kv_lp:
    R4_GLOBAL_LOAD_B64   8,  1, 10, 0               ; v[8:9] = (k0, k1)
    R4_GLOBAL_LOAD_B64   10, 1, 12, 0               ; v[10:11] = (v0, v1)
    R4_S_WAIT_LOADCNT    0

    ; Partial dot product + Wave32 DPP sum -> scalar broadcast to all lanes
    R4_V_MUL_F32_E32     12, R_VSRC(2), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(3), 9
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 28, 12                   ; s28 = dot(Q, K)
    R4_V_MOV_B32_E32     12, 28                     ; broadcast dot to all lanes
    R4_V_MUL_F32_E32     12, 27, 12                 ; v12 = score = dot / sqrt(64)

    ; Online softmax update
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(6), 12          ; v13 = m_new = max(m_i, score)

    R4_V_SUB_F32_E32     14, R_VSRC(6), 13          ; m_i - m_new
    R4_V_MUL_F32_E32     14, 25, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; v14 = alpha = exp(m_i - m_new)

    R4_V_SUB_F32_E32     15, R_VSRC(12), 13         ; score - m_new
    R4_V_MUL_F32_E32     15, 25, 15
    R4_V_EXP_F32_E32     15, R_VSRC(15)             ; v15 = p = exp(score - m_new)

    R4_V_FMA_F32         7, R_VSRC(7), R_VSRC(14), R_VSRC(15) ; l_i = l_i * alpha + p

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10          ; o0 = o0 * alpha + p * v0

    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11          ; o1 = o1 * alpha + p * v1

    R4_V_MOV_B32_E32     6, R_VSRC(13)              ; m_i = m_new

    ; Advance KV pointers & loop counter
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .kv_lp

    ; Prefetch attn_gate[tok, q_h, 2*lane .. 2*lane+1] while running softmax finish + O-Norm
    R4_GLOBAL_LOAD_B64   8, 1, 8, 0                 ; v[8:9] = (g0, g1)

    ; Final softmax normalization: o /= l_i
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; v4 = o0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7            ; v5 = o1

    ; Fused per-head weightless O-Norm (head_dim=64, eps=1e-5=0x3727C5AC, zero LDS)
    R4_V_MUL_F32_E32     12, R_VSRC(4), 4           ; v12 = o0^2
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5           ; v12 = o0^2 + o1^2
    R4_WAVE32_SUM_F32    12, 13                     ; lane 0 = sum_sq across all 64 dims
    R4_V_READFIRSTLANE_B32 28, 12                   ; s28 = sum_sq
    R4_V_MOV_B32_E32     12, 28                     ; broadcast sum_sq
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12         ; mean_sq = sum_sq * (1/64.0f)
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12         ; mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     12, R_VSRC(12)             ; inv_rms
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12           ; v4 = norm_o0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12           ; v5 = norm_o1

    ; Prepare sigmoid & BF16 RNE constants + output byte offset
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; s25 = -log2(e)
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = BF16 hi-half mask
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0            ; v16 = lane * 4 (packed 2x BF16 offset)

    ; Wait for attn_gate (g0, g1) and apply sigmoid(g)
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, 25, 8                   ; -g0 * log2(e)
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; exp(-g0)
    R4_V_ADD_F32_E32     8, R_F1, 8                 ; 1.0 + exp(-g0)
    R4_V_RCP_F32_E32     8, R_VSRC(8)               ; sigmoid(g0)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8            ; v4 = norm_o0 * sigmoid(g0)

    R4_V_MUL_F32_E32     9, 25, 9                   ; -g1 * log2(e)
    R4_V_EXP_F32_E32     9, R_VSRC(9)               ; exp(-g1)
    R4_V_ADD_F32_E32     9, R_F1, 9                 ; 1.0 + exp(-g1)
    R4_V_RCP_F32_E32     9, R_VSRC(9)               ; sigmoid(g1)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9            ; v5 = norm_o1 * sigmoid(g1)

    ; Round-to-nearest-even BF16 pack: (bf16(v5) << 16) | bf16(v4)
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 28, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4            ; v4 = bf16_lo (zero-extended)

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 28, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5
    R4_V_AND_B32_E32     5, 29, 5                   ; v5 = bf16_hi << 16

    R4_V_OR_B32_E32      4, R_VSRC(4), 5            ; v4 = packed (bf16_1 << 16) | bf16_0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0                ; out_bf16[tok, q_h, 2*l..2*l+1]
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
