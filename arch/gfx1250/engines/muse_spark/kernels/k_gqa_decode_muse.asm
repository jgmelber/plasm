; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_decode_muse.asm - Muse Spark GQA Online-Softmax Decode
;
; Computes scaled dot-product GQA attention for Meta Muse Spark:
; - Default DPX TP8: 16 Q / 2 KV heads per GPU (GQA ratio = 8, head_dim = 64)
; - Also supports SPX TP4: 32 Q / 4 KV heads per GPU (GQA ratio = 8)
; - SWA layers (is_full_attn == 0): sliding window 2048 [max(0, t_end-W), t_end)
; - Full Attn layers (is_full_attn == 1): full causal [0, t_end)
; - Online softmax (FlashDecoding) with Wave32 DPP dot-product reductions
;
; 1 Wave32 (block_x=32) per (tok, q_head), ZERO LDS:
; - Each lane l (0..31) owns 2 head_dim elements: (2*l, 2*l + 1)
; - Q loaded once via GLOBAL_LOAD_B64 into v[2:3]
; - Each KV step loads K, V via GLOBAL_LOAD_B64 -> R4_WAVE32_SUM_F32 -> online softmax
;
; Kernarg (56B):
; +0x00: u64 out_ptr (f32[B, n_q, 64])
; +0x08: u64 q_ptr (f32[B, n_q, 64])
; +0x10: u64 kv_cache_k (f32[max_seq, n_kv, 64])
; +0x18: u64 kv_cache_v (f32[max_seq, n_kv, 64])
; +0x20: u32 pos (starting sequence position of token 0)
; +0x24: u32 n_q (16 in TP8, 32 in TP4)
; +0x28: u32 n_kv (2 in TP8, 4 in TP4)
; +0x2C: u32 is_full_attn (0 = SWA window, 1 = Full causal)
; +0x30: u32 window_size (2048)
; +0x34: u32 B (batch size)
; Launch: block_x = 32, grid_x = B * n_q * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * n_q + q_h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=q, s[8:9]=kc_k, s[10:11]=kc_v
    R4_S_LOAD_B128       12, 0, 32                  ; s12=pos, s13=n_q, s14=n_kv, s15=is_full_attn
    R4_S_LOAD_B64        16, 0, 48                  ; s16=window_size, s17=B
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (tok = s18, q_h = s19)
    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32         19, 2
.div_lp:
    R4_S_CMP_LT_U32      19, 13
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      19, 19, 13
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; GQA mapping: kv_h = q_h >> 3 (8 Q heads per KV head in both TP8 and TP4)
    R4_S_LSHR_B32        20, 19, R_IMM(3)           ; s20 = kv_h

    ; Causal & sliding window bounds: [t_start = s22, t_end = s21)
    R4_S_ADD_CO_U32      21, 12, 18
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)           ; s21 = t_end = pos + tok + 1
    R4_S_MOV_B32         22, R_IMM(0)               ; s22 = t_start = 0

    R4_S_CMP_EQ_U32      15, R_IMM(0)               ; SWA layer?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_CMP_LT_U32      16, 21                     ; window_size < t_end?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      22, 21, 16                 ; t_start = t_end - window_size
.win_done:

    ; Advance out_ptr and q_ptr by tgid * 256 (64 F32s = 256 bytes)
    R4_S_LSHL_B32        23, 2, R_IMM(8)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance kv_cache_k and kv_cache_v to (t_start * n_kv + kv_h) * 256
    R4_S_MUL_I32         23, 22, 14
    R4_S_ADD_CO_U32      23, 23, 20
    R4_S_LSHL_B32        23, 23, R_IMM(8)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-token KV byte stride = n_kv * 256
    R4_S_LSHL_B32        24, 14, R_IMM(8)           ; s24 = kv_step

    ; Load Q[tok, q_h, 2*lane .. 2*lane+1] -> v[2:3]
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (b64 byte offset)
    R4_GLOBAL_LOAD_B64   2, 1, 6, 0                 ; v[2:3] = (q0, q1)
    R4_S_WAIT_LOADCNT    0

    ; Initialize online softmax state
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o0 = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = o1 = 0.0f
    R4_V_MOV_B32_LIT     6, 0xF149F2CA              ; v6 = m_i = -1e30f
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = l_i = 0.0f

    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; s25 = log2(e)
    R4_S_MOV_B32_LIT     26, 0x3E000000             ; s26 = 1 / sqrt(64) = 0.125f

.kv_lp:
    R4_GLOBAL_LOAD_B64   8,  1, 8,  0               ; v[8:9] = (k0, k1)
    R4_GLOBAL_LOAD_B64   10, 1, 10, 0               ; v[10:11] = (v0, v1)
    R4_S_WAIT_LOADCNT    0

    ; Partial dot product + Wave32 DPP sum -> scalar broadcast to all lanes
    R4_V_MUL_F32_E32     12, R_VSRC(2), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(3), 9
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 27, 12                   ; s27 = dot(Q, K)
    R4_V_MOV_B32_E32     12, 27                     ; broadcast dot to all lanes
    R4_V_MUL_F32_E32     12, 26, 12                 ; v12 = score = dot / sqrt(64)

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
    R4_S_ADD_CO_U32      8,  8,  24
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 21
    R4_S_CBRANCH_SCC1    .kv_lp

    ; Final normalization: o /= l_i
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_S_ENDPGM
