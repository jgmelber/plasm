; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_qkvg_rope_kv_bf16_w8g.asm
; Small-Grid (B WGs = 8 WGs at B=8, 16 WGs at B=16) Fused Split-K Reduction
; + Q/K RMSNorm + RoPE + BF16 KV Cache Write + AttnGate Demux (gfx1250)
;
; Shrinks grid from B*(2*n_q+2*n_kv) WGs (288 WGs at B=8 TP8) -> B WGs (8 WGs)
; so 3-XCC AQL bar=1 EOP drain drops from
;
; EXACT SAME 64B kernarg ABI as k_reduce_qkvg_rope_kv_bf16.asm:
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
; Launch: block_x = 384 (12 Wave32s/WG), grid_x = B * 384 (B WGs), lds_bytes = 0
; - 1 WG per token b = tgid (0..B-1)
; - Each Wave32 loops chunk = wave_id; chunk < 2*(n_q+n_kv); chunk += 12
; (3 chunks/wave in TP8, 6 chunks/wave in TP4, works for ANY n_q, n_kv)
; - ZERO LDS, ZERO S_BARRIER, precomputes RoPE (cos, sin) once per token
; - 100% bit-exact vs k_reduce_qkvg_rope_kv_bf16.asm
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; GFX1250 device-coherent L2 wait/self-reset macros (SCOPE_DEV = 2 -> 0x00080000)
%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

GFX1250_KERNEL_DESC 256, 80, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         24, S_TTMP9                ; s24 = tgid = b (token index)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=q_rot, s[6:7]=kc_k, s[8:9]=kc_v, s[10:11]=attn_gate
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=sk_partials, s14=base_pos, s15=n_q, s16=n_kv,
                                                    ; s17=is_full_attn, s18=qk_scale, s19=B_and_sk
    R4_S_WAIT_KMCNT      0

    ; Unpack B_and_sk -> s20 = B (lo16), s21 = split_k (hi16)
    ; Keep s29 = 0x0000FFFF alive for BF16 lo-half mask.
    R4_S_MOV_B32_LIT     29, 0x0000FFFF
    R4_S_AND_B32         20, 19, 29                 ; s20 = B
    R4_S_LSHR_B32        21, 19, R_IMM(16)          ; s21 = split_k

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      24, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    ; Optional bar=0 self-resetting producer wait (+0x40: ptr, +0x48: target, +0x4C: n_wgs)
    R4_S_LOAD_B128       32, 0, 0x40
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          36, 32, 33
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .wait_bar
    R4_V_MOV_B32_E32     1, R_IMM(0)
.wait_poll:
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 37, 2
    R4_S_CMP_GE_U32      37, 34
    R4_S_CBRANCH_SCC1    .wait_got
    G1250_S_SLEEP        1
    R4_S_BRANCH          .wait_poll
.wait_got:
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 2, 2, 3, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 37, 2
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      37, 35
    R4_S_CBRANCH_SCC0    .wait_bar
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 32, 0
    G1250_GLOBAL_STORE_B32_DEV 2, 3, 32, 0
    R4_S_WAIT_STORECNT   0
.wait_bar:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.wait_done:

    ; Extract wave_id = tid_x >> 5 (0..11) into s25 (initial chunk),
    ; and lane_id = tid_x & 31 (0..31) into v0.
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 25, 12                   ; s25 = wave_id (chunk)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane_id * 4 (0..124)

    ; Derived chunk counts
    R4_S_ADD_CO_U32      22, 15, 16                 ; s22 = n_q + n_kv
    R4_S_LSHL_B32        23, 22, R_IMM(1)           ; s23 = n_chunks = 2*(n_q + n_kv)
    R4_S_ADD_CO_U32      39, 22, 16                 ; s39 = n_q + 2*n_kv (gate start)

    ; slice_bytes = B * n_chunks * 256
    R4_S_MUL_I32         26, 20, 23
    R4_S_LSHL_B32        26, 26, R_IMM(8)           ; s26 = slice_bytes

    ; Advance s[12:13] to token b's base in slice 0: sk_partials + (b * n_chunks) * 256
    R4_S_MUL_I32         27, 24, 23
    R4_S_LSHL_B32        27, 27, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Preload BF16 RNE constants (invariant across all chunks)
    R4_S_MOV_B32_LIT     40, 0x00007FFF             ; s40 = BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     41, 0xFFFF0000             ; s41 = hi-half mask

    ; Precompute NeoX RoPE (cos=v12, sin=v13) once per token b if is_full_attn == 0
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chunk_lp

    ; inv_freq = 500000^(-2*i/64) = 2^(i * (-log2(500000)/32))
    R4_V_CVT_F32_U32_E32 4, R_VSRC(0)               ; v4 = (float)i
    R4_V_MUL_F32_LIT     4, 0xBF1773DA, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; v4 = inv_freq

    ; angle_turns = (float)(base_pos + b) * inv_freq * (1 / (2*pi))
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = seq_pos = base_pos + b
    R4_V_CVT_F32_U32_E32 5, 28                      ; v5 = (float)seq_pos
    R4_V_MUL_F32_E32     5, R_VSRC(5), 4            ; v5 = angle_rad
    R4_V_MUL_F32_E32     5, R_INV2PI, 5             ; v5 = angle_turns
    R4_V_COS_F32_E32     12, R_VSRC(5)              ; v12 = cos
    R4_V_SIN_F32_E32     13, R_VSRC(5)              ; v13 = sin

    ; ========================================================================
    ; Per-wave chunk loop: chunk = wave_id; chunk < n_chunks; chunk += 12
    ; ========================================================================
.chunk_lp:
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC0    .all_done

    ; s[36:37] = &sk_partials[0, b, chunk*64]
    R4_S_LSHL_B32        27, 25, R_IMM(8)
    R4_S_ADD_CO_U32      36, 12, 27
    R4_S_ADD_CO_CI_U32   37, 13, R_IMM(0)

    ; Reset remaining split_k and F32 accumulators
    R4_S_MOV_B32         38, 21                     ; s38 = rem_sk = split_k
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = head[i]
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = head[i+32]

    ; 4x-unrolled split-K reduction loop (bit-exact tree reduction)
.lp4:
    R4_S_CMP_GE_U32      38, R_IMM(4)
    R4_S_CBRANCH_SCC0    .lp1

    R4_S_ADD_CO_U32      30, 36, 26
    R4_S_ADD_CO_CI_U32   31, 37, R_IMM(0)           ; s[30:31] = p + 1*slice_bytes
    R4_S_ADD_CO_U32      32, 30, 26
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)           ; s[32:33] = p + 2*slice_bytes
    R4_S_ADD_CO_U32      34, 32, 26
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)           ; s[34:35] = p + 3*slice_bytes

    R4_GLOBAL_LOAD_B32   4,  1, 36, 0
    R4_GLOBAL_LOAD_B32   5,  1, 36, 128
    R4_GLOBAL_LOAD_B32   6,  1, 30, 0
    R4_GLOBAL_LOAD_B32   7,  1, 30, 128
    R4_GLOBAL_LOAD_B32   8,  1, 32, 0
    R4_GLOBAL_LOAD_B32   9,  1, 32, 128
    R4_GLOBAL_LOAD_B32   10, 1, 34, 0
    R4_GLOBAL_LOAD_B32   11, 1, 34, 128

    R4_S_ADD_CO_U32      36, 34, 26
    R4_S_ADD_CO_CI_U32   37, 35, R_IMM(0)
    R4_S_SUB_CO_U32      38, 38, R_IMM(4)

    R4_S_WAIT_LOADCNT    0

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
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .reduce_done

    R4_GLOBAL_LOAD_B32   4, 1, 36, 0
    R4_GLOBAL_LOAD_B32   5, 1, 36, 128
    R4_S_ADD_CO_U32      36, 36, 26
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_SUB_CO_U32      38, 38, R_IMM(1)

    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     3, R_VSRC(3), 5

    R4_S_BRANCH          .lp1

.reduce_done:
    ; Wave-uniform routing by chunk index:
    ; [0, n_q) -> Q head
    ; [n_q, n_q + n_kv) -> K head
    ; [n_q + n_kv, n_q + 2*n_kv) -> V head
    ; [n_q + 2*n_kv, n_chunks) -> AttnGate chunk
    R4_S_CMP_GE_U32      25, 39
    R4_S_CBRANCH_SCC1    .store_gate

    R4_S_CMP_GE_U32      25, 22
    R4_S_CBRANCH_SCC1    .store_v

    ; ------------------------------------------------------------------------
    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5=0x3727C5AC)
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2            ; v4 = x0 * x0
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3            ; v4 = x0*x0 + x1*x1
    R4_WAVE32_SUM_F32    4, 5                       ; lane 0 = sum_sq across 64 dims
    R4_V_READFIRSTLANE_B32 27, 4                    ; s27 = sum_sq
    R4_V_MOV_B32_E32     4, 27                      ; v4 = sum_sq
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4           ; v4 = sum_sq * (1/64.0f)
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4           ; v4 = mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; v4 = inv_rms
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = x0 * inv_rms
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; v3 = x1 * inv_rms

    ; Apply precomputed NeoX RoPE (v12=cos, v13=sin) if is_full_attn == 0
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    ; y0 = x0*cos - x1*sin, y1 = x0*sin + x1*cos
    R4_V_MUL_F32_E32     8, R_VSRC(2), 12
    R4_V_MUL_F32_E32     9, R_VSRC(3), 13
    R4_V_SUB_F32_E32     8, R_VSRC(8), 9            ; v8 = y0

    R4_V_MUL_F32_E32     9, R_VSRC(2), 13
    R4_V_FMAC_F32_E32    9, R_VSRC(3), 12           ; v9 = y1

    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_MOV_B32_E32     3, R_VSRC(9)

.rope_done:
    ; Dispatch Q vs K store
    R4_S_CMP_LT_U32      25, 15
    R4_S_CBRANCH_SCC0    .store_k

    ; ------------------------------------------------------------------------
    ; Q head: apply qk_scale & store F32 to q_rot[(b*n_q + qh)*256]
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     2, 18, 2
    R4_V_MUL_F32_E32     3, 18, 3

    R4_S_MUL_I32         28, 24, 15                 ; b * n_q
    R4_S_ADD_CO_U32      28, 28, 25                 ; b * n_q + qh
    R4_S_LSHL_B32        28, 28, R_IMM(8)           ; * 256 bytes
    R4_S_ADD_CO_U32      36, 4, 28
    R4_S_ADD_CO_CI_U32   37, 5, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 36, 0
    R4_GLOBAL_STORE_B32  1, 3, 36, 128
    R4_S_BRANCH          .next_chunk

    ; ------------------------------------------------------------------------
    ; Gate chunk: store F32 directly to attn_gate[(b*n_q + gh)*256]
    ; ------------------------------------------------------------------------
.store_gate:
    R4_S_SUB_CO_U32      27, 25, 39                 ; s27 = gh = chunk - (n_q + 2*n_kv)
    R4_S_MUL_I32         28, 24, 15                 ; b * n_q
    R4_S_ADD_CO_U32      28, 28, 27                 ; b * n_q + gh
    R4_S_LSHL_B32        28, 28, R_IMM(8)           ; * 256 bytes
    R4_S_ADD_CO_U32      36, 10, 28
    R4_S_ADD_CO_CI_U32   37, 11, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 36, 0
    R4_GLOBAL_STORE_B32  1, 3, 36, 128
    R4_S_BRANCH          .next_chunk

    ; ------------------------------------------------------------------------
    ; K head: kv_h = chunk - n_q; BF16 offset = ((base_pos + b)*n_kv + kv_h)*128
    ; ------------------------------------------------------------------------
.store_k:
    R4_S_SUB_CO_U32      27, 25, 15                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(7)           ; * 128 bytes
    R4_S_ADD_CO_U32      36, 6, 28
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_S_BRANCH          .pack_and_store_kv

    ; ------------------------------------------------------------------------
    ; V head: kv_h = chunk - (n_q + n_kv); BF16 offset = ((base_pos + b)*n_kv + kv_h)*128
    ; ------------------------------------------------------------------------
.store_v:
    R4_S_SUB_CO_U32      27, 25, 22                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(7)           ; * 128 bytes
    R4_S_ADD_CO_U32      36, 8, 28
    R4_S_ADD_CO_CI_U32   37, 9, R_IMM(0)

    ; ------------------------------------------------------------------------
    ; Round-to-nearest-even F32 -> BF16 + zero-LDS ds_bpermute repack
    ; ------------------------------------------------------------------------
.pack_and_store_kv:
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 2
    R4_V_AND_B32_E32     4, R_IMM(1), 4
    R4_V_ADD_NC_U32_E32  2, 40, 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(4), 2
    R4_V_LSHRREV_B32_E32 2, R_IMM(16), 2            ; v2 = bf16(head[i]) (lo16)

    R4_V_LSHRREV_B32_E32 5, R_IMM(16), 3
    R4_V_AND_B32_E32     5, R_IMM(1), 5
    R4_V_ADD_NC_U32_E32  3, 40, 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(5), 3
    R4_V_AND_B32_E32     3, 41, 3                   ; v3 = bf16(head[i+32]) << 16

    R4_V_OR_B32_E32      4, R_VSRC(2), 3

    R4_V_AND_B32_E32     6, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6
    R4_V_OR_B32_E32      7, R_IMM(4), 6

    R4_DS_BPERMUTE_B32   8, 6, 4
    R4_DS_BPERMUTE_B32   9, 7, 4
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     10, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 8, R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 9, R_VSRC(10), 9
    R4_V_AND_B32_E32     8, 29, 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 9

    R4_GLOBAL_STORE_B32  1, 8, 36, 0

.next_chunk:
    R4_S_ADD_CO_U32      25, 25, R_IMM(12)
    R4_S_BRANCH          .chunk_lp

.all_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
