; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_qk_norm_rope_kv.asm - gfx1250 QK GemmaRMSNorm + Partial RoPE + KV Store
;
; Processes MiniMax M3.1 attention heads (head_dim = 128, rotary_dim = 64):
;   - tgid = 0 .. n_q-1:          Q head h = tgid (from q_buf[h, 0..127] in-place)
;   - tgid = n_q .. n_q+n_kv-1:   K head h = tgid - n_q (from k_buf -> kv_cache_k[pos, h])
;   - tgid = n_q+n_kv .. n_q+2*n_kv-1: V head h (copy v_buf -> kv_cache_v[pos, h])
;
; For Q and K heads:
;   1. Per-head Zero-Centered GemmaRMSNorm (head_dim = 128, eps = 1e-6):
;        y[d] = x[d] * rsqrt(sum(x^2)/128 + 1e-6) * (1.0f + w_bf16[d])
;   2. Partial NeoX RoPE on first 64 dims (rotary_dim = 64, theta = 10,000,000):
;        lane i (0..31) owns rotary pair (d0 = i, d1 = i + 32) AND NoPE dims (i + 64, i + 96)!
;        inv_freq[i] = 10000000^(-2*i/64) = 2^(i * -0.72667177f)
;        y[i]    = x[i]*cos - x[i+32]*sin
;        y[i+32] = x[i]*sin + x[i+32]*cos
;        y[i+64], y[i+96] unchanged (NoPE)!
;
; 1 Wave32 (block_x = 32) per head, ZERO LDS!
;
; Kernarg (72B, extended to 248B for SPX RoPE table + fused index Q/K):
;   +0x00: u64 q_io        (act[n_q, 128], in-place)
;   +0x08: u64 k_in        (act[n_kv, 128])
;   +0x10: u64 v_in        (act[n_kv, 128])
;   +0x18: u64 kv_cache_k  (act[max_seq, n_kv, 128])
;   +0x20: u64 kv_cache_v  (act[max_seq, n_kv, 128])
;   +0x28: u64 q_norm_w    (bf16[128])
;   +0x30: u64 k_norm_w    (bf16[128])
;   +0x38: u32 pos         (sequence position)
;   +0x3C: u32 n_q         (8 in TP8, 16 in TP4)
;   +0x40: u32 n_kv        (1)
;   +0x44: u32 use_table   (SPX)
;   +0x50: f32 inv_freq[32] if use_table
;   +0xD0: u64 iq_io       (SPX fused index Q, act[1, 128], in-place)
;   +0xD8: u64 ik_in       (SPX fused index K, act[1, 128])
;   +0xE0: u64 index_cache (SPX fused index K cache, act[max_seq, 1, 128])
;   +0xE8: u64 iq_norm_w   (SPX bf16[128])
;   +0xF0: u64 ik_norm_w   (SPX bf16[128])
; Launch: block_x = 32, grid_x = (n_q + 2*n_kv [+ 2 if fused index]) * 32, lds_bytes = 0
; ============================================================================
bits 64
%ifdef MM_T4_PAGED
%include "kernels/chunk_attention.inc"
%include "kernels/activation.inc"
GFX1250_KERNEL_DESC 256, 272, 0, 24, 0, 0x80
%else
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"

%ifdef MM_SPX_TP4
GFX1250_KERNEL_DESC 256, 248, 0, 24, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 72, 0, 24, 0, 0x80
%endif
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    ; T4 multi-sequence paged mode:
    ; +0..+247: standard combined SPX QK+Index kernarg
    ; +248: u64 row_meta (T4RowMeta[M_pad])
    ; +256: u64 block_table (u32[max_reqs * bt_stride], or 0 contiguous)
    ; +264: u32 M_pad, +268: u32 bt_stride
    R4_S_MOV_B32         31, S_TTMP9
    R4_S_MOV_B32         30, R_IMM(20)
    CHUNK_UDIV_MOD       31, 30, 3, 2, 32, 2, 3     ; s3 = row, s2 = head (0..19)
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        20, 0, 64
    R4_S_LOAD_B64        34, 0, 248                 ; s[34:35] = row_meta
    R4_S_LOAD_B64        36, 0, 256                 ; s[36:37] = block_table
    R4_S_LOAD_B64        38, 0, 264                 ; s38 = M_pad, s39 = bt_stride
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      3, 38
    R4_S_CBRANCH_SCC1    .t4_row_ok
    R4_S_ENDPGM
.t4_row_ok:
    R4_S_LSHL_B32        41, 3, R_IMM(4)
    CHUNK_ADD_U64_U32    34, 41
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_LOAD_B64   2, 2, 34, 0                ; v2 = pos, v3 = seq_slot
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 18, 2                    ; s18 = logical pos (for RoPE!)
    R4_V_READFIRSTLANE_B32 40, 3                    ; s40 = seq_slot
    ; Padded seq_slot = -1: exit BEFORE any block_table read or KV/Q/K/V access!
    R4_S_CMP_EQ_U32      40, R_NEG(1)
    R4_S_CBRANCH_SCC0    .t4_slot_ok
    R4_S_ENDPGM
.t4_slot_ok:
    ; Resolve phys_pos (s42) = (phys_blk << 7) | (pos & 127)
    R4_S_LSHR_B32        41, 18, R_IMM(7)           ; logical_blk
    R4_S_MOV_B32_LIT     43, 127
    R4_S_AND_B32         43, 18, 43                 ; blk_off = pos & 127
    CHUNK_RESOLVE_BLK    42, 41, 40, 36, 39, 44, 46, 2, 3
    R4_S_LSHL_B32        42, 42, R_IMM(7)
    R4_S_OR_B32          42, 42, 43                 ; s42 = phys_pos
    ; Advance q_io, k_in, v_in by (u64)row * MM_ROW_BYTES
    R4_S_MOV_B32_LIT     47, MM_ROW_BYTES
    CHUNK_ADD_MUL_U64    4, 3, 47, 44, 45
    CHUNK_ADD_MUL_U64    6, 3, 47, 44, 45
    CHUNK_ADD_MUL_U64    8, 3, 47, 44, 45
%else
    MM_ROW_ID
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=q_io, s[6:7]=k_in, s[8:9]=v_in, s[10:11]=kc_k
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=kc_v, s[14:15]=qn_w, s[16:17]=kn_w, s18=pos, s19=n_q
%ifdef MM_SPX_TP4
    R4_S_LOAD_B64        20, 0, 64                  ; s20=n_kv, s21=use_table
%else
    R4_S_LOAD_B32        20, 0, 64                  ; s20=n_kv
%endif
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_ROW_BYTES, 4, 6, 8
%ifdef MM_PREFILL
    R4_S_ADD_CO_U32 18, 18, 3       ; absolute KV position
%endif
%endif

    R4_V_LSHLREV_B32_E32 1, R_IMM(ACT_SHIFT), 0

%ifdef MM_SPX_TP4
    ; The extended SPX arguments include a precomputed frequency table.
    ; Preserve the original ABI for standalone tests with zero padding.
    R4_S_MOV_B32 26, 21
%endif
    ; Check if Q head: tgid < n_q
    R4_S_CMP_LT_U32      2, 19
    R4_S_CBRANCH_SCC1    .do_q

    ; Check if K head: tgid < n_q + n_kv
    R4_S_ADD_CO_U32      21, 19, 20                 ; s21 = n_q + n_kv
    R4_S_CMP_LT_U32      2, 21
    R4_S_CBRANCH_SCC1    .do_k

    ; --- V head copy: h = tgid - (n_q + n_kv) ---
    R4_S_SUB_CO_U32      22, 2, 21                  ; s22 = v_h
    R4_S_CMP_LT_U32      22, 20
    R4_S_CBRANCH_SCC1    .v_ok
%ifdef MM_SPX_TP4
    ; Fused SPX index Q (v_h == n_kv) and index K (v_h == n_kv + 1)
    R4_S_SUB_CO_U32      22, 22, 20                 ; s22 = 0 (IQ) or 1 (IK)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_iq
    R4_S_CMP_EQ_U32      22, R_IMM(1)
    R4_S_CBRANCH_SCC1    .do_ik
%endif
    R4_S_ENDPGM
%ifdef MM_SPX_TP4
.do_iq:
    R4_S_LOAD_B64        4,  0, 208                 ; s[4:5] = iq_io
    R4_S_LOAD_B64        14, 0, 232                 ; s[14:15] = iq_norm_w
    R4_S_WAIT_KMCNT      0
%ifdef MM_T4_PAGED
    CHUNK_ADD_MUL_U64    4, 3, 47, 44, 45
%else
    MM_ADVANCE MM_ROW_BYTES, 4
%endif
    R4_S_MOV_B32         22, 4
    R4_S_MOV_B32         23, 5
    R4_S_BRANCH          .do_qk_common
.do_ik:
    R4_S_LOAD_B64        4,  0, 216                 ; s[4:5] = ik_in
    R4_S_LOAD_B64        22, 0, 224                 ; s[22:23] = index_cache
    R4_S_LOAD_B64        14, 0, 240                 ; s[14:15] = ik_norm_w
    R4_S_WAIT_KMCNT      0
%ifdef MM_T4_PAGED
    CHUNK_ADD_MUL_U64    4, 3, 47, 44, 45
    ; 64-bit physical index_cache offset = (u64)phys_pos * (128 * ACT_BYTES)
    R4_S_LSHL_B32        24, 42, R_IMM(7+ACT_SHIFT)
    R4_S_LSHR_B32        25, 42, R_IMM(25-ACT_SHIFT)
    R4_S_ADD_CO_U32      22, 22, 24
    R4_S_ADD_CO_CI_U32   23, 23, 25
%else
    MM_ADVANCE MM_ROW_BYTES, 4
    R4_S_LSHL_B32        24, 18, R_IMM(7+ACT_SHIFT) ; pos * 128 * ACT_BYTES (n_kv=1)
    R4_S_ADD_CO_U32      22, 22, 24
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
%endif
    R4_S_BRANCH          .do_qk_common
%endif
.v_ok:
    ; src = v_in + v_h * head_bytes
    R4_S_LSHL_B32        23, 22, R_IMM(7+ACT_SHIFT)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    ; dst = kc_v + (phys_pos * n_kv + v_h) * head_bytes
%ifdef MM_T4_PAGED
    R4_S_MUL_I32         24, 42, 20
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_LSHL_B32        25, 24, R_IMM(7+ACT_SHIFT)
    R4_S_LSHR_B32        24, 24, R_IMM(25-ACT_SHIFT)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, 24
%else
    R4_S_MUL_I32         24, 18, 20
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_LSHL_B32        24, 24, R_IMM(7+ACT_SHIFT)
    R4_S_ADD_CO_U32      12, 12, 24
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
%endif

%ifdef MM_SPX_TP4
    ; Preserve V exactly as stored by the projection.
    R4_V_LSHLREV_B32_E32 1, R_IMM(2+ACT_SHIFT), 0
    ACT_LOAD4 2, 1, 8, 0
    R4_S_WAIT_LOADCNT 0
%ifdef MM_BF16_ACT
    R4_GLOBAL_STORE_B32 1, 2, 12, 0
    R4_GLOBAL_STORE_B32 1, 3, 12, 4
%else
    ACT_STORE4 1, 2, 12
%endif
%else
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0
    R4_GLOBAL_LOAD_B32   3, 1, 8, 128
    R4_GLOBAL_LOAD_B32   4, 1, 8, 256
    R4_GLOBAL_LOAD_B32   5, 1, 8, 384
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 2, 12, 0
    R4_GLOBAL_STORE_B32  1, 3, 12, 128
    R4_GLOBAL_STORE_B32  1, 4, 12, 256
    R4_GLOBAL_STORE_B32  1, 5, 12, 384
%endif
    R4_S_ENDPGM

.do_q:
    ; src = dst = q_io + tgid * head_bytes, norm_w = q_norm_w
    R4_S_LSHL_B32        23, 2, R_IMM(7+ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32         22, 4                      ; dst_lo
    R4_S_MOV_B32         23, 5                      ; dst_hi
    ; norm_w in s[14:15], src in s[4:5]
    R4_S_BRANCH          .do_qk_common

.do_k:
    ; k_h = tgid - n_q
    R4_S_SUB_CO_U32      22, 2, 19                  ; s22 = k_h
    ; src = k_in + k_h * head_bytes -> put into s[4:5]
    R4_S_LSHL_B32        23, 22, R_IMM(7+ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 6, 23
    R4_S_ADD_CO_CI_U32   5, 7, R_IMM(0)
    ; dst = kc_k + (phys_pos * n_kv + k_h) * head_bytes -> put into s[22:23]
%ifdef MM_T4_PAGED
    R4_S_MUL_I32         24, 42, 20
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_LSHL_B32        25, 24, R_IMM(7+ACT_SHIFT)
    R4_S_LSHR_B32        24, 24, R_IMM(25-ACT_SHIFT)
    R4_S_ADD_CO_U32      22, 10, 25
    R4_S_ADD_CO_CI_U32   23, 11, 24
%else
    R4_S_MUL_I32         24, 18, 20
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_LSHL_B32        24, 24, R_IMM(7+ACT_SHIFT)
    R4_S_ADD_CO_U32      22, 10, 24
    R4_S_ADD_CO_CI_U32   23, 11, R_IMM(0)
%endif
    ; norm_w = k_norm_w -> put into s[14:15]
    R4_S_MOV_B32         14, 16
    R4_S_MOV_B32         15, 17

.do_qk_common:
    ; Load 4 head dims: x0=head[i], x1=head[i+32], x2=head[i+64], x3=head[i+96]
    ACT_LOAD 2, 1, 4, 0
    ACT_LOAD 3, 1, 4, 32*ACT_BYTES
    ACT_LOAD 4, 1, 4, 64*ACT_BYTES
    ACT_LOAD 5, 1, 4, 96*ACT_BYTES

    ; Load 4 BF16 norm weights: w[i], w[i+32], w[i+64], w[i+96]
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 0             ; v6 = i * 2 (BF16 offset)
    R4_GLOBAL_LOAD_U16   12, 6, 14, 0
    R4_GLOBAL_LOAD_U16   13, 6, 14, 64
    R4_GLOBAL_LOAD_U16   14, 6, 14, 128
    R4_GLOBAL_LOAD_U16   15, 6, 14, 192
%ifdef MM_SPX_TP4
    ; Issue inv_freq table load in the same VMEM batch to avoid a second wait.
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_qk_loads
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 0
    R4_GLOBAL_LOAD_B32   18, 18, 0, 80
.wait_qk_loads:
%endif
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN 2
    ACT_WIDEN 3
    ACT_WIDEN 4
    ACT_WIDEN 5

    ; Per-head sum_sq across all 128 dims
    R4_V_MUL_F32_E32     7, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    7, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    7, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    7, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    7, 8
    R4_V_READFIRSTLANE_B32 25, 7
    R4_V_MOV_B32_E32     7, 25
    R4_V_MUL_F32_LIT     7, 0x3C000000, 7           ; * (1/128.0f = 0.0078125f)
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)               ; v7 = inv_rms

    ; Unpack BF16 weights -> (1.0f + w) and scale x0..x3
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 15
    R4_V_ADD_F32_E32     12, R_F1, 12
    R4_V_ADD_F32_E32     13, R_F1, 13
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_ADD_F32_E32     15, R_F1, 15

    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7
    R4_V_MUL_F32_E32     2, R_VSRC(2), 12
    R4_V_MUL_F32_E32     3, R_VSRC(3), 13
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 15

    ; Partial NeoX RoPE on dims 0..63 (v2=x[i], v3=x[i+32]); dims 64..127 (v4, v5) NoPE!
    ; inv_freq = 10000000^(-2*i/64) = 2^(i * -0.72667177f)
%ifdef MM_SPX_TP4
    R4_S_CMP_EQ_U32 26, R_IMM(0)
    R4_S_CBRANCH_SCC1 .compute_freq
    R4_V_MOV_B32_E32 8, R_VSRC(18)
    R4_S_BRANCH .angle
.compute_freq:
%endif
    R4_V_CVT_F32_U32_E32 8, R_VSRC(0)
    R4_V_MUL_F32_LIT     8, 0xBF3A0729, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; v8 = inv_freq

.angle:
    R4_V_CVT_F32_U32_E32 9, 18                      ; v9 = (float)pos
    R4_V_MUL_F32_E32     9, R_VSRC(9), 8
%ifdef MM_SPX_TP4
    ; Reduce the angle in radians before converting to hardware turns.
    ; Two FMAs retain the low bits of 2*pi even near the 1M position.
    R4_V_MUL_F32_E32 10, R_INV2PI, 9
    R4_V_RNDNE_F32_E32 10, R_VSRC(10)
    R4_S_MOV_B32_LIT 24, 0xc0c90fdb
    R4_S_MOV_B32_LIT 25, 0x343bbd2e
    R4_V_FMA_F32 9, R_VSRC(10), 24, R_VSRC(9)
    R4_V_FMA_F32 9, R_VSRC(10), 25, R_VSRC(9)
%endif
    R4_V_MUL_F32_E32     9, R_INV2PI, 9
    R4_V_COS_F32_E32     10, R_VSRC(9)              ; cos
    R4_V_SIN_F32_E32     11, R_VSRC(9)              ; sin

    R4_V_MUL_F32_E32     16, R_VSRC(2), 10          ; x0 * cos
    R4_V_MUL_F32_E32     17, R_VSRC(3), 11          ; x1 * sin
    R4_V_SUB_F32_E32     16, R_VSRC(16), 17         ; y0 = x0*cos - x1*sin

    R4_V_MUL_F32_E32     17, R_VSRC(2), 11          ; x0 * sin
    R4_V_FMAC_F32_E32    17, R_VSRC(3), 10          ; y1 = x0*sin + x1*cos

    ; Store all 4 dims to dst (s[22:23])
    ACT_STORE 1, 16, 22, 0
    ACT_STORE 1, 17, 22, 32*ACT_BYTES
    ACT_STORE 1, 4, 22, 64*ACT_BYTES
    ACT_STORE 1, 5, 22, 96*ACT_BYTES
    R4_S_ENDPGM
