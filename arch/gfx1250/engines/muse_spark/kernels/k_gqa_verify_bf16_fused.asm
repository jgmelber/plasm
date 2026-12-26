; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_bf16_fused.asm - 8Q-Packed BF16-KV GQA + O-Norm + Gate + BF16
;
; Causal B=1/B=8 GQA attention for Meta Muse Spark (TP8: 16 Q / 2 KV, TP4: 32 Q / 4 KV,
; GQA ratio = 8, head_dim = 64, SWA window = 2048 vs full causal) with 16x KV HBM4
; bandwidth reduction vs F32 per-Q-head attention:
; - 2x from packed BF16 KV cache (bf16[max_seq, kv_heads_pg, 64] = 128B/head)
; - 8x from 8Q-packed workgroup sharing: 1 WG = 256 threads (8 Wave32s) = 1 (tok, kv_h)
; where Wave w (0..7) handles Q head q_h = kv_h * 8 + w!
; - Double-buffered 512B LDS (2 x 256B ping-pong: 128B K + 128B V) -> ONLY 1 barrier
; per KV timestep! Wave 0 loads K[t, kv_h] and V[t, kv_h] once from HBM4 into LDS;
; all 8 waves read from LDS, unpack 2x BF16 -> 2x F32, and run online-softmax.
; - Fused epilogue: per-head weightless O-Norm (eps=1e-5) + sigmoid(attn_gate) +
; RNE BF16 pack written directly to out_bf16[B, q_heads_pg, 64].
;
; Kernarg (64B — identical ABI to k_gqa_verify_b8_fused.asm):
; +0x00: u64 out_bf16 (bf16[B, q_heads_pg, 64] = bf16[B, 1024] in TP8)
; +0x08: u64 qkv_in (f32[B, q_heads_pg, 64], rotated & scaled Q)
; +0x10: u64 attn_gate (f32[B, q_heads_pg, 64])
; +0x18: u64 k_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x20: u64 v_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x28: u32 base_pos (starting sequence position of token 0)
; +0x2C: u32 B (batch size: 1 or 8)
; +0x30: u32 is_full_attn (0 = SWA window 2048, 1 = Full causal)
; +0x34: u32 q_heads_pg (16 in TP8, 32 in TP4)
; +0x38: u32 kv_heads_pg (2 in TP8, 4 in TP4)
; +0x3C: u32 _pad
; Launch: block_x = 256, grid_x = B * kv_heads_pg * 256, lds_bytes = 512
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 512, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * kv_heads_pg + kv_h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=qkv_in, s[8:9]=attn_gate, s[10:11]=k_cache
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_cache, s14=base_pos, s15=B, s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=_pad
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (tok = s20, kv_h = s22)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         22, 2
.div_lp:
    R4_S_CMP_LT_U32      22, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      22, 22, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Whole-WG bounds check (uniform across all 8 waves -> barrier-safe early exit)
    R4_S_CMP_LT_U32      20, 15                     ; tok < B?
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Extract wave_id (s29 = 0..7, uniform per wave) and lane_id (v17 = 0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid >> 5 (wave_id 0..7)
    R4_V_READFIRSTLANE_B32 29, 1                    ; s29 = wave_id (0..7)
    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)

    ; GQA mapping: q_h = kv_h * 8 + wave_id, q_idx = tok * q_heads_pg + q_h
    R4_S_LSHL_B32        21, 22, R_IMM(3)           ; kv_h * 8
    R4_S_ADD_CO_U32      21, 21, 29                 ; s21 = q_h
    R4_S_MUL_I32         30, 20, 17                 ; tok * q_heads_pg
    R4_S_ADD_CO_U32      30, 30, 21                 ; s30 = q_idx

    ; Causal & sliding window bounds: [t_start = s24, t_end = s23) (uniform across WG)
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

    ; Advance out_bf16 by q_idx * 128 (64 BF16s = 128B), qkv_in & attn_gate by q_idx * 256 (64 F32s = 256B)
    R4_S_LSHL_B32        25, 30, R_IMM(7)           ; q_idx * 128
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        25, 30, R_IMM(8)           ; q_idx * 256
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance k_cache and v_cache to (t_start * kv_heads_pg + kv_h) * 128 (BF16: 128B/head)
    R4_S_MUL_I32         25, 24, 18
    R4_S_ADD_CO_U32      25, 25, 22
    R4_S_LSHL_B32        25, 25, R_IMM(7)           ; * 128 bytes
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Per-token BF16 KV byte stride = kv_heads_pg * 128
    R4_S_LSHL_B32        26, 18, R_IMM(7)           ; s26 = kv_step

    ; Lane byte offsets & load Q[tok, q_h, 2*lane .. 2*lane+1] -> v[2:3]
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 17           ; v1 = lane_id * 8 (F32 b64 offset)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 17           ; v16 = lane_id * 4 (BF16 b32 offset)
    R4_V_MOV_B32_E32     18, R_VSRC(16)             ; v18 = LDS ping-pong addr (0..124 <-> 256..380)
    R4_GLOBAL_LOAD_B64   2, 1, 6, 0                 ; v[2:3] = (q0, q1)
    R4_S_WAIT_LOADCNT    0

    ; Initialize online softmax state & constants
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o0 = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = o1 = 0.0f
    R4_V_MOV_B32_LIT     6, 0xF149F2CA              ; v6 = m_i = -1e30f
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = l_i = 0.0f

    R4_S_MOV_B32_LIT     19, 256                    ; s19 = LDS ping-pong XOR toggle (256B)
    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; s25 = +log2(e)
    R4_S_MOV_B32_LIT     27, 0x3E000000             ; s27 = 1 / sqrt(64) = 0.125f
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; s31 = BF16 hi-half mask

.kv_lp:
    ; Wave 0 loads 128B K[t, kv_h] and 128B V[t, kv_h] ONCE from HBM4 into LDS[cur_buf]
    R4_S_CMP_EQ_U32      29, R_IMM(0)               ; wave_id == 0?
    R4_S_CBRANCH_SCC0    .kv_wait_lds

    R4_GLOBAL_LOAD_B32   8, 16, 10, 0               ; v8 = packed BF16 (k1<<16 | k0)
    R4_GLOBAL_LOAD_B32   9, 16, 12, 0               ; v9 = packed BF16 (v1<<16 | v0)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      18, 8, 0                   ; LDS[cur_buf + lane*4] = k_pack
    R4_DS_STORE_B32      18, 9, 128                 ; LDS[cur_buf + 128 + lane*4] = v_pack
    R4_S_WAIT_DSCNT      0

    ; Advance KV pointers (only Wave 0 reads HBM4 KV)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

.kv_wait_lds:
    R4_S_BARRIER                                    ; K[t], V[t] visible in LDS[cur_buf] to all 8 waves

    ; All 8 waves read packed BF16 K & V from LDS[cur_buf]
    R4_DS_LOAD_B32       8,  18, 0                  ; v8 = packed BF16 K
    R4_DS_LOAD_B32       10, 18, 128                ; v10 = packed BF16 V
    R4_S_WAIT_DSCNT      0

    ; Toggle ping-pong LDS bank (0 <-> 256) for next iteration
    R4_V_XOR_B32_E32     18, 19, 18

    ; Unpack 2x BF16 -> 2x F32 (lo = pack << 16, hi = pack & 0xFFFF0000)
    R4_V_AND_B32_E32     9,  31, 8                  ; v9 = k1 (F32)
    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 8           ; v8 = k0 (F32)
    R4_V_AND_B32_E32     11, 31, 10                 ; v11 = v1 (F32)
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10          ; v10 = v0 (F32)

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

    ; Advance loop counter (uniform across all 8 waves)
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .kv_lp

    ; Prefetch attn_gate[tok, q_h, 2*lane .. 2*lane+1] while running softmax finish + O-Norm
    R4_GLOBAL_LOAD_B64   8, 1, 8, 0                 ; v[8:9] = (g0, g1)

    ; Final softmax normalization: o /= l_i
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; v4 = o0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7            ; v5 = o1

    ; Fused per-head weightless O-Norm (head_dim=64, eps=1e-5=0x3727C5AC, ZERO LDS)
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

    ; Prepare sigmoid & BF16 RNE constants (s31 already holds 0xFFFF0000, v16 = lane_id * 4)
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; s25 = -log2(e)
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = BF16 RNE rounding bias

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
    R4_V_AND_B32_E32     5, 31, 5                   ; v5 = bf16_hi << 16

    R4_V_OR_B32_E32      4, R_VSRC(4), 5            ; v4 = packed (bf16_1 << 16) | bf16_0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0                ; out_bf16[tok, q_h, 2*l..2*l+1]
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
