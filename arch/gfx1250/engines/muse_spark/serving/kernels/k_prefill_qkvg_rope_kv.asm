; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_qkvg_rope_kv_bf16.asm
; Stage-11c Fused Split-K Reduction + Q/K RMSNorm + RoPE + BF16 KV Cache Write
; + AttnGate Demux (gfx1250 / gfx1250)
;
; Fuses k_reduce_split_qkvg_b8 + k_qk_rope_kv_bf16 into a single dispatch:
; - Eliminates 1 barrier/dispatch per layer (-62 dispatches/GPU/step)
; - Eliminates ws.qkv_buf HBM4 write + read round-trip on all 62 layers
;
; Reads `split_k` contiguous F32 partial buffers from fused qkvg_proj GEMM:
; sk_partials[k, b, 0..total_cols-1]
; where total_cols = (2*n_q + 2*n_kv) * 64 (2304 in TP8, 4608 in TP4)
; column layout per token: Q[n_q*64] || K[n_kv*64] || V[n_kv*64] || Gate[n_q*64]
;
; 1 Wave32 (block_x=32) per 64-dim chunk (n_chunks = 2*n_q + 2*n_kv per token):
; - Lane i (0..31) reduces split_k slices of rotary pair (i, i+32) in registers
; via 4x-unrolled coalesced GLOBAL_LOAD_B32 tree reduction + 1x tail loop
; (bit-for-bit identical reduction tree to k_reduce_split_qkvg_b8.asm).
; - Wave-uniform scalar branch by chunk index (0..n_chunks-1):
; * Q head (0 .. n_q-1):
; weightless RMSNorm (head_dim=64, eps=1e-5) -> RoPE (theta=500000.0 if
; is_full_attn==0, else NoPE) -> multiply by qk_scale -> F32 store to
; q_rot[b, qh, 0..63]
; * K head (n_q .. n_q+n_kv-1):
; weightless RMSNorm (head_dim=64, eps=1e-5) -> RoPE (if is_full_attn==0,
; else NoPE) -> RNE BF16 repack via zero-LDS ds_bpermute -> 128B store to
; kv_cache_k[base_pos + b, kvh, 0..63]
; * V head (n_q+n_kv .. n_q+2*n_kv-1):
; RNE BF16 repack via zero-LDS ds_bpermute -> 128B store to
; kv_cache_v[base_pos + b, kvh, 0..63]
; * Gate chunk (n_q+2*n_kv .. 2*n_q+2*n_kv-1):
; direct F32 store to attn_gate[b, gh*64 .. gh*64+63]
;
; Matches k_reduce_split_qkvg_b8.asm and k_qk_rope_kv_bf16.asm bit-for-bit.
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 q_rot (f32[B, n_q, 64])
; +0x08: u64 kv_cache_k (bf16[max_seq, n_kv, 64], 128B/head)
; +0x10: u64 kv_cache_v (bf16[max_seq, n_kv, 64], 128B/head)
; +0x18: u64 attn_gate (f32[B, n_q * 64])
; +0x20: u64 sk_partials (f32[split_k, B, (2*n_q + 2*n_kv) * 64])
; +0x28: u32 base_pos (IB-patchable sequence position of token 0)
; +0x2C: u32 n_q (16 in TP8, 32 in TP4)
; +0x30: u32 n_kv (2 in TP8, 4 in TP4)
; +0x34: u32 is_full_attn (0 = SWA + RoPE theta=500000, 1 = Full Attn NoPE)
; +0x38: f32 qk_scale (0x40AF230E = 5.4730065f, applied to Q heads only)
; +0x3C: u32 B_and_sk (bits[15:0] = B (1..16), bits[31:16] = split_k (>=1))
;
; Launch: block_x = 32, grid_x = B * (2*n_q + 2*n_kv) * 32, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = b*n_chunks + chunk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=q_rot, s[6:7]=kc_k, s[8:9]=kc_v, s[10:11]=attn_gate
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=sk_partials, s14=base_pos, s15=n_q, s16=n_kv,
                                                    ; s17=is_full_attn, s18=qk_scale, s19=B_and_sk
    R4_S_WAIT_KMCNT      0

    ; Unpack B_and_sk -> s20 = B (lo16), s21 = split_k (hi16)
    ; Keep s29 = 0x0000FFFF alive for BF16 lo-half mask later.
    R4_S_MOV_B32_LIT     29, 0x0000FFFF
    R4_S_AND_B32         20, 19, 29                 ; s20 = B
    R4_S_LSHR_B32        21, 19, R_IMM(16)          ; s21 = split_k

    ; n_chunks = 2 * (n_q + n_kv) (36 in TP8, 72 in TP4)
    R4_S_ADD_CO_U32      22, 15, 16                 ; s22 = n_q + n_kv
    R4_S_LSHL_B32        23, 22, R_IMM(1)           ; s23 = n_chunks

    ; O(1) decompose tgid (grid = B * 64 * 32) -> (b = tgid >> 6, chunk = tgid & 63)
    R4_S_LSHR_B32        24, 2, R_IMM(6)
    R4_S_AND_B32         25, 2, R_IMM(63)
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC1    .chunk_ok
    R4_S_ENDPGM
.chunk_ok:
    R4_S_MUL_I32         2, 24, 23
    R4_S_ADD_CO_U32      2, 2, 25

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      24, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; slice_bytes = B * n_chunks * 256 (each 64-dim F32 chunk = 256 bytes)
    R4_S_MUL_I32         26, 20, 23                 ; s26 = B * n_chunks
    R4_S_LSHL_B32        26, 26, R_IMM(8)           ; s26 = slice_bytes

    ; Advance sk_partials base pointer to this WG's chunk in slice 0: +tgid * 256
    R4_S_LSHL_B32        27, 2, R_IMM(8)            ; s27 = tgid * 256
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = &sk_partials[0, b, chunk*64]

    ; Lane byte offset within chunk: v1 = i * 4 (0..124), preserved for all loads & stores
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = i * 4

    ; Zero F32 accumulators: v2 = head[i], v3 = head[i + 32]
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)

    ; 4x-unrolled split-K reduction loop (8 in-flight coalesced GLOBAL_LOAD_B32s)
.lp4:
    R4_S_CMP_GE_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .lp1

    R4_S_ADD_CO_U32      30, 12, 26
    R4_S_ADD_CO_CI_U32   31, 13, R_IMM(0)           ; s[30:31] = p + 1*slice_bytes
    R4_S_ADD_CO_U32      32, 30, 26
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)           ; s[32:33] = p + 2*slice_bytes
    R4_S_ADD_CO_U32      34, 32, 26
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)           ; s[34:35] = p + 3*slice_bytes

    R4_GLOBAL_LOAD_B32   4,  1, 12, 0               ; v4 = slice+0 head[i]
    R4_GLOBAL_LOAD_B32   5,  1, 12, 128             ; v5 = slice+0 head[i+32]
    R4_GLOBAL_LOAD_B32   6,  1, 30, 0               ; v6 = slice+1 head[i]
    R4_GLOBAL_LOAD_B32   7,  1, 30, 128             ; v7 = slice+1 head[i+32]
    R4_GLOBAL_LOAD_B32   8,  1, 32, 0               ; v8 = slice+2 head[i]
    R4_GLOBAL_LOAD_B32   9,  1, 32, 128             ; v9 = slice+2 head[i+32]
    R4_GLOBAL_LOAD_B32   10, 1, 34, 0               ; v10 = slice+3 head[i]
    R4_GLOBAL_LOAD_B32   11, 1, 34, 128             ; v11 = slice+3 head[i+32]

    ; Advance p = p + 4*slice_bytes while loads are in flight
    R4_S_ADD_CO_U32      12, 34, 26
    R4_S_ADD_CO_CI_U32   13, 35, R_IMM(0)
    R4_S_SUB_CO_U32      21, 21, R_IMM(4)

    R4_S_WAIT_LOADCNT    0

    ; Tree-reduce 4 slices and accumulate into (v2, v3)
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  11

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  9

    R4_V_ADD_F32_E32     2,  R_VSRC(2),  4
    R4_V_ADD_F32_E32     3,  R_VSRC(3),  5

    R4_S_BRANCH          .lp4

    ; 1x tail loop for remaining slices (0..3)
.lp1:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .reduce_done

    R4_GLOBAL_LOAD_B32   4, 1, 12, 0
    R4_GLOBAL_LOAD_B32   5, 1, 12, 128
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)

    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     3, R_VSRC(3), 5

    R4_S_BRANCH          .lp1

.reduce_done:
    ; Wave-uniform routing by chunk index:
    ; [0, n_q) -> Q head
    ; [n_q, n_q + n_kv) -> K head
    ; [n_q + n_kv, n_q + 2*n_kv)-> V head
    ; [n_q + 2*n_kv, n_chunks) -> AttnGate chunk
    R4_S_ADD_CO_U32      23, 22, 16                 ; s23 = n_q + 2*n_kv

    R4_S_CMP_GE_U32      25, 23
    R4_S_CBRANCH_SCC1    .store_gate

    R4_S_CMP_GE_U32      25, 22
    R4_S_CBRANCH_SCC1    .store_v

    ; ------------------------------------------------------------------------
    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5=0x3727C5AC)
    ; 1 Wave32 = 32 lanes x 2 elements (x0=v2, x1=v3) = all 64 head dims, zero LDS!
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2            ; v4 = x0 * x0
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3            ; v4 = x0*x0 + x1*x1
    R4_WAVE32_SUM_F32    4, 5                       ; lane 0 of v4 = sum_sq across 64 dims
    R4_V_READFIRSTLANE_B32 27, 4                    ; s27 = sum_sq (broadcast from lane 0)
    R4_V_MOV_B32_E32     4, 27                      ; v4 = sum_sq
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4           ; v4 = sum_sq * (1/64.0f = 0.015625f)
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4           ; v4 = mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; v4 = inv_rms
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = x0 * inv_rms
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; v3 = x1 * inv_rms

    ; Apply NeoX RoPE if is_full_attn == 0 (SWA layer), else NoPE bypass
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    ; inv_freq = 500000^(-2*i/64) = 2^(i * (-log2(500000)/32))
    ; -log2(500000.0) / 32.0 = -0.59161152f = 0xBF1773DA
    R4_V_CVT_F32_U32_E32 4, R_VSRC(0)               ; v4 = (float)i
    R4_V_MUL_F32_LIT     4, 0xBF1773DA, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; v4 = inv_freq

    ; angle_turns = (float)(base_pos + b) * inv_freq * (1 / (2*pi))
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = seq_pos = base_pos + b
    R4_V_CVT_F32_U32_E32 5, 28                      ; v5 = (float)seq_pos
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
    R4_S_CMP_LT_U32      25, 15
    R4_S_CBRANCH_SCC0    .store_k

    ; ------------------------------------------------------------------------
    ; Q head: apply qk_scale_factor (5.4730065f) & store F32 to q_rot[(b*n_q + qh)*256]
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     2, 18, 2
    R4_V_MUL_F32_E32     3, 18, 3

    R4_S_MUL_I32         28, 24, 15                 ; b * n_q
    R4_S_ADD_CO_U32      28, 28, 25                 ; b * n_q + qh
    R4_S_LSHL_B32        28, 28, R_IMM(8)           ; * 256 bytes
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 4, 128
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ------------------------------------------------------------------------
    ; Gate chunk: store F32 directly to attn_gate[(b*n_q + gh)*256]
    ; ------------------------------------------------------------------------
.store_gate:
    R4_S_SUB_CO_U32      27, 25, 23                 ; s27 = gh = chunk - (n_q + 2*n_kv)
    R4_S_MUL_I32         28, 24, 15                 ; b * n_q
    R4_S_ADD_CO_U32      28, 28, 27                 ; b * n_q + gh
    R4_S_LSHL_B32        28, 28, R_IMM(8)           ; * 256 bytes
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 10, 0
    R4_GLOBAL_STORE_B32  1, 3, 10, 128
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ------------------------------------------------------------------------
    ; K head: kv_h = chunk - n_q; BF16 offset = ((base_pos + b)*n_kv + kv_h)*128
    ; ------------------------------------------------------------------------
.store_k:
    R4_S_SUB_CO_U32      27, 25, 15                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(7)           ; * 128 bytes (64 BF16s)
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_BRANCH          .pack_and_store_kv

    ; ------------------------------------------------------------------------
    ; V head: kv_h = chunk - (n_q + n_kv); BF16 offset = ((base_pos + b)*n_kv + kv_h)*128
    ; ------------------------------------------------------------------------
.store_v:
    R4_S_SUB_CO_U32      27, 25, 22                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(7)           ; * 128 bytes (64 BF16s)
    R4_S_ADD_CO_U32      6, 8, 28
    R4_S_ADD_CO_CI_U32   7, 9, R_IMM(0)

    ; ------------------------------------------------------------------------
    ; Round-to-nearest-even F32 -> BF16 + zero-LDS ds_bpermute repack to (2*l, 2*l+1)
    ; Matches k_qk_rope_kv_bf16.asm verbatim (1 coalesced 128B GLOBAL_STORE_B32).
    ; ------------------------------------------------------------------------
.pack_and_store_kv:
    R4_S_MOV_B32_LIT     27, 0x00007FFF             ; BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     28, 0xFFFF0000             ; hi-half mask
                                                    ; s29 = 0x0000FFFF (lo-half mask, live from top)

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

    R4_GLOBAL_STORE_B32  1, 8, 6, 0                 ; 32 lanes x 4B = 128B (bf16[64])
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
