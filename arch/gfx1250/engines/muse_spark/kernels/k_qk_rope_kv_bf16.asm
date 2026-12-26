; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_qk_rope_kv_bf16.asm - Muse Spark RoPE + QK Scale + BF16 KV Store
;
; Processes fused QKV projection output [B, (n_q + 2*n_kv) * 64] for head_dim=64:
; - Applies per-head weightless RMSNorm (head_dim=64, eps=1e-5) to BOTH Q and K heads
; - SWA layers (is_full_attn == 0): applies NeoX RoPE (theta = 500000.0) to Q & K
; - Full Attn layers (is_full_attn == 1): NoPE bypass (no rotary embedding)
; - Scales Q heads by qk_scale_factor (5.4730065f) and writes F32 to q_out
; - Packs K and V heads to round-to-nearest-even BF16 (repacked from rotary-pair
; (i, i+32) to adjacent-pair (2*l, 2*l+1) via zero-LDS ds_bpermute) and stores
; into kv_cache_k / kv_cache_v as bf16[max_seq, n_kv, 64] (128 bytes/head).
;
; Supports both B=1 (prefill / single-token decode) and B=8 (DFlash2 verify),
; as well as TP8 (16 Q / 2 KV) and TP4 (32 Q / 4 KV) via kernargs n_q, n_kv, B.
; 1 Wave32 (block_x=32) per head: lane i (0..31) owns rotary pair (i, i+32).
;
; Kernarg (56B — identical ABI to k_qk_rope_kv_muse.asm):
; +0x00: u64 qkv_in (f32[B, (n_q + 2*n_kv), 64])
; +0x08: u64 q_out (f32[B, n_q, 64])
; +0x10: u64 kv_cache_k (bf16[max_seq, n_kv, 64], 128B/head)
; +0x18: u64 kv_cache_v (bf16[max_seq, n_kv, 64], 128B/head)
; +0x20: u32 pos (starting sequence position of token 0)
; +0x24: u32 n_q (16 in TP8, 32 in TP4)
; +0x28: u32 n_kv (2 in TP8, 4 in TP4)
; +0x2C: u32 is_full_attn (0 = SWA + RoPE theta=500000, 1 = Full Attn NoPE)
; +0x30: f32 qk_scale (0x40AF230E = 5.4730065f)
; +0x34: u32 B (batch size: 1 or 8)
; Launch: block_x = 32, grid_x = B * (n_q + 2*n_kv) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok*total_heads + head_idx
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=qkv, s[6:7]=q_out, s[8:9]=kc_k, s[10:11]=kc_v
    R4_S_LOAD_B128       12, 0, 32                  ; s12=pos, s13=n_q, s14=n_kv, s15=is_full_attn
    R4_S_LOAD_B64        16, 0, 48                  ; s16=qk_scale, s17=B
    R4_S_WAIT_KMCNT      0

    ; total_heads = n_q + 2 * n_kv
    R4_S_LSHL_B32        18, 14, R_IMM(1)           ; 2 * n_kv
    R4_S_ADD_CO_U32      18, 13, 18                 ; s18 = total_heads (20 in TP8)

    ; Decompose tgid -> (tok = s19, head_idx = s20)
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_MOV_B32         20, 2
.div_lp:
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      20, 20, 18
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      19, 17
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Load (x0, x1) = (head[i], head[i+32]) from qkv_in + tgid * 256
    R4_S_LSHL_B32        21, 2, R_IMM(8)            ; tgid * 256
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = i * 4 (0..124)
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; v2 = x0 = head[i]
    R4_GLOBAL_LOAD_B32   3, 1, 4, 128               ; v3 = x1 = head[i + 32]
    R4_S_WAIT_LOADCNT    0

    ; Check if V head: head_idx >= n_q + n_kv
    R4_S_ADD_CO_U32      22, 13, 14                 ; s22 = n_q + n_kv
    R4_S_CMP_GE_U32      20, 22
    R4_S_CBRANCH_SCC1    .store_v

    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5=0x3727C5AC)
    ; 1 Wave32 = 32 lanes x 2 elements (x0=v2, x1=v3) = all 64 head dims, zero LDS!
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2            ; v4 = x0 * x0
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3            ; v4 = x0*x0 + x1*x1
    R4_WAVE32_SUM_F32    4, 5                       ; lane 0 of v4 = sum_sq across 64 dims
    R4_V_READFIRSTLANE_B32 26, 4                    ; s26 = sum_sq (broadcast from lane 0)
    R4_V_MOV_B32_E32     4, 26                      ; v4 = sum_sq
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4           ; v4 = sum_sq * (1/64.0f = 0.015625f)
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4           ; v4 = mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; v4 = inv_rms
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = x0 * inv_rms
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; v3 = x1 * inv_rms

    ; Q or K head: apply RoPE if is_full_attn == 0 (SWA layer), else NoPE bypass
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    ; inv_freq = 500000^(-2*i/64) = 2^(i * (-log2(500000)/32))
    ; -log2(500000.0) / 32.0 = -0.59161152f = 0xBF1773DA
    R4_V_CVT_F32_U32_E32 4, R_VSRC(0)               ; v4 = (float)i
    R4_V_MUL_F32_LIT     4, 0xBF1773DA, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; v4 = inv_freq

    ; angle_turns = (float)(pos + tok) * inv_freq * (1 / (2*pi))
    R4_S_ADD_CO_U32      23, 12, 19                 ; s23 = seq_pos = pos + tok
    R4_V_CVT_F32_U32_E32 5, 23                      ; v5 = (float)seq_pos
    R4_V_MUL_F32_E32     5, R_VSRC(5), 4            ; v5 = angle_rad
    R4_V_MUL_F32_E32     5, R_INV2PI, 5             ; v5 = angle_turns
    R4_V_COS_F32_E32     6, R_VSRC(5)               ; v6 = cos
    R4_V_SIN_F32_E32     7, R_VSRC(5)               ; v7 = sin

    ; y0 = x0*cos - x1*sin, y1 = x0*sin + x1*cos
    R4_V_MUL_F32_E32     8, R_VSRC(2), 6
    R4_V_MUL_F32_E32     9, R_VSRC(3), 7
    R4_V_SUB_F32_E32     8, R_VSRC(8), 9            ; v8 = y0

    R4_V_MUL_F32_E32     9, R_VSRC(2), 7
    R4_V_FMAC_F32_E32    9, R_VSRC(3), 6            ; v9 = y1

    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_MOV_B32_E32     3, R_VSRC(9)

.rope_done:
    ; Dispatch Q vs K store
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC0    .store_k

    ; Q head: apply qk_scale_factor (5.4730065f) & store F32 to q_out[(tok*n_q + q_h)*256]
    R4_V_MUL_F32_E32     2, 16, 2
    R4_V_MUL_F32_E32     3, 16, 3

    R4_S_MUL_I32         24, 19, 13                 ; tok * n_q
    R4_S_ADD_CO_U32      24, 24, 20                 ; tok * n_q + head_idx
    R4_S_LSHL_B32        24, 24, R_IMM(8)           ; * 256 bytes
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 6, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 128
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_k:
    ; K head: kv_h = head_idx - n_q; BF16 offset = ((pos + tok) * n_kv + kv_h) * 128
    R4_S_SUB_CO_U32      24, 20, 13                 ; s24 = kv_h
    R4_S_ADD_CO_U32      23, 12, 19                 ; s23 = pos + tok
    R4_S_MUL_I32         25, 23, 14
    R4_S_ADD_CO_U32      25, 25, 24
    R4_S_LSHL_B32        25, 25, R_IMM(7)           ; * 128 bytes (64 BF16s)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_BRANCH          .pack_and_store_kv

.store_v:
    ; V head: kv_h = head_idx - (n_q + n_kv); BF16 offset = ((pos + tok) * n_kv + kv_h) * 128
    R4_S_SUB_CO_U32      24, 20, 22                 ; s24 = kv_h
    R4_S_ADD_CO_U32      23, 12, 19                 ; s23 = pos + tok
    R4_S_MUL_I32         25, 23, 14
    R4_S_ADD_CO_U32      25, 25, 24
    R4_S_LSHL_B32        25, 25, R_IMM(7)           ; * 128 bytes (64 BF16s)
    R4_S_ADD_CO_U32      8, 10, 25
    R4_S_ADD_CO_CI_U32   9, 11, R_IMM(0)

.pack_and_store_kv:
    ; Round-to-nearest-even F32 -> BF16 for v2 (head[i]) and v3 (head[i+32])
    R4_S_MOV_B32_LIT     27, 0x00007FFF             ; BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     28, 0xFFFF0000             ; hi-half mask
    R4_S_MOV_B32_LIT     29, 0x0000FFFF             ; lo-half mask

    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 2
    R4_V_AND_B32_E32     4, R_IMM(1), 4
    R4_V_ADD_NC_U32_E32  2, 27, 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(4), 2
    R4_V_LSHRREV_B32_E32 2, R_IMM(16), 2            ; v2 = bf16(head[i]) (lo16)

    R4_V_LSHRREV_B32_E32 5, R_IMM(16), 3
    R4_V_AND_B32_E32     5, R_IMM(1), 5
    R4_V_ADD_NC_U32_E32  3, 27, 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(5), 3
    R4_V_AND_B32_E32     3, 28, 3                   ; v3 = bf16(head[i+32]) << 16

    R4_V_OR_B32_E32      4, R_VSRC(2), 3            ; v4 = (bf16(head[i+32]) << 16) | bf16(head[i])

    ; Cross-lane repack from rotary pair (i, i+32) to adjacent pair (2*l, 2*l+1):
    ; even_lane = (l & 15) * 2 -> byte addr v6 = (l & 15) << 3
    ; odd_lane = even_lane + 1 -> byte addr v7 = v6 | 4
    R4_V_AND_B32_E32     6, R_IMM(15), 0            ; v6 = l & 15
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6             ; v6 = (l & 15) * 8
    R4_V_OR_B32_E32      7, R_IMM(4), 6             ; v7 = v6 | 4

    R4_DS_BPERMUTE_B32   8, 6, 4                    ; v8 = v4[even_lane]
    R4_DS_BPERMUTE_B32   9, 7, 4                    ; v9 = v4[odd_lane]
    R4_S_WAIT_DSCNT      0

    ; Lanes 0..15 take lo16 (shift=0), lanes 16..31 take hi16 (shift=16) via (l & 16)
    R4_V_AND_B32_E32     10, R_IMM(16), 0           ; v10 = (l >= 16) ? 16 : 0
    R4_V_LSHRREV_B32_E32 8, R_VSRC(10), 8           ; lo16 = bf16(head[2*l])
    R4_V_LSHRREV_B32_E32 9, R_VSRC(10), 9           ; lo16 = bf16(head[2*l+1])
    R4_V_AND_B32_E32     8, 29, 8                   ; zero-extend bf16(head[2*l])
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9            ; bf16(head[2*l+1]) << 16
    R4_V_OR_B32_E32      8, R_VSRC(8), 9            ; v8 = (bf16(head[2*l+1]) << 16) | bf16(head[2*l])

    R4_GLOBAL_STORE_B32  1, 8, 8, 0                 ; 32 lanes x 4B = 128B (bf16[64])
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
