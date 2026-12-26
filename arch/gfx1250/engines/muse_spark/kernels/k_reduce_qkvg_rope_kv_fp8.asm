; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_qkvg_rope_kv_fp8.asm
; Stage-12 Opt-in FP8 E4M3FN KV Cache:
; Fused Split-K Reduction + Q/K RMSNorm + RoPE + OCP E4M3FN KV Cache Write
; + AttnGate Demux (gfx1250 / gfx1250)
;
; Mirrors k_reduce_qkvg_rope_kv_bf16.asm (identical 64B kernarg ABI, grid_x,
; block_x=32, lds=0, IB-patchable base_pos at +0x28), writing 64B/head OCP
; FP8 E4M3FN (exp_bias=7, max=448.0f, exact RNE + subnormals) into kv_cache_k
; and kv_cache_v (2x KV memory bandwidth reduction vs BF16!).
;
; Also supports B=1, sk=1 prefill when attn_gate == 0 (Gate chunks exit early).
;
; 100% pure-VALU exact OCP E4M3FN conversion (zero unverified opcodes):
; - F32 -> E4M3FN: clamp |x| <= 448.0f, exact RNE subnormal (0..8) and
; normal (0x08..0x7E) paths, merged via V_CNDMASK.
; - Zero-LDS ds_bpermute repacks 64 bytes across lanes 0..15 into 1 single
; coalesced 64B GLOBAL_STORE_B32 at ((base_pos + b) * n_kv + kv_h) * 64.
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 q_rot (f32[B, n_q, 64])
; +0x08: u64 kv_cache_k (e4m3fn[max_seq, n_kv, 64], 64B/head)
; +0x10: u64 kv_cache_v (e4m3fn[max_seq, n_kv, 64], 64B/head)
; +0x18: u64 attn_gate (f32[B, n_q * 64]; may be 0 to skip Gate chunks)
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

; Exact OCP E4M3FN F32 -> u8 (bits [7:0], upper 24 bits zero)
; Clobbers v4..v7; expects SGPR constants:
; s20 = 0x7FFFFFFF (abs mask)
; s21 = 0x43E00000 (448.0f max finite E4M3FN)
; s22 = 0x44000000 (512.0f = 2^9 subnormal scale)
; s23 = 0xC407FFFF (0x0007FFFF - (120 << 23), RNE + exp bias delta)
; s24 = 0x3C800000 (2^-6 min normal E4M3FN)
; s25 = 0x00000080 (E4M3FN sign bit mask)
%macro F32_TO_E4M3 1 ; v_inout
    R4_V_LSHRREV_B32_E32 4, R_IMM(24), %1           ; v4 = u >> 24
    R4_V_AND_B32_E32     4, 25, 4                   ; v4 = sign = (u >> 24) & 0x80
    R4_V_AND_B32_E32     5, 20, %1                  ; v5 = abs_u = u & 0x7FFFFFFF
    R4_V_MIN_NUM_F32_E32 5, 21, 5                   ; v5 = clamp(abs_f, 448.0f)

    ; Subnormal path: sub_q = cvt_i32(rndne(abs_f * 512.0f)) in 0..8
    R4_V_MUL_F32_E32     6, 22, 5                   ; v6 = abs_f * 512.0f
    R4_V_RNDNE_F32_E32   6, R_VSRC(6)               ; v6 = rndne(abs_f * 512.0f)
    R4_V_CVT_I32_F32_E32 6, R_VSRC(6)               ; v6 = sub_q (0..8)

    ; Normal path: norm_q = ((abs_u + 0xC407FFFF + ((abs_u >> 20) & 1)) >> 20)
    R4_V_LSHRREV_B32_E32 7, R_IMM(20), 5            ; v7 = abs_u >> 20
    R4_V_AND_B32_E32     7, R_IMM(1), 7             ; v7 = lsb
    R4_V_ADD_NC_U32_E32  %1, 23, 5                  ; %1 = abs_u + 0xC407FFFF
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(7), %1          ; %1 += lsb
    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %1          ; %1 = norm_q (0x08..0x7E)

    ; Select normal vs subnormal: vcc = (0x3C800000 <= abs_u)
    R4_V_CMP_LE_U32_E32  24, 5                      ; vcc = (s24 <= v5) => normal
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(6), %1          ; %1 = normal ? norm_q : sub_q
    R4_V_OR_B32_E32      %1, R_VSRC(4), %1          ; %1 = sign | mag (u8)
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = b*n_chunks + chunk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=q_rot, s[6:7]=kc_k, s[8:9]=kc_v, s[10:11]=attn_gate
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=sk_partials, s14=base_pos, s15=n_q, s16=n_kv,
                                                    ; s17=is_full_attn, s18=qk_scale, s19=B_and_sk
    R4_S_WAIT_KMCNT      0

    ; Unpack B_and_sk -> s20 = B (lo16), s21 = split_k (hi16)
    R4_S_MOV_B32_LIT     29, 0x0000FFFF
    R4_S_AND_B32         20, 19, 29                 ; s20 = B
    R4_S_LSHR_B32        21, 19, R_IMM(16)          ; s21 = split_k

    ; n_chunks = 2 * (n_q + n_kv) (36 in TP8, 72 in TP4)
    R4_S_ADD_CO_U32      22, 15, 16                 ; s22 = n_q + n_kv
    R4_S_LSHL_B32        23, 22, R_IMM(1)           ; s23 = n_chunks

    ; Decompose tgid -> (b = s24, chunk = s25)
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_MOV_B32         25, 2
.div_lp:
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      24, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; If Gate chunk and attn_gate == 0 (e.g. B=1 prefill), exit before reading sk_partials
    R4_S_ADD_CO_U32      28, 22, 16                 ; s28 = n_q + 2*n_kv
    R4_S_CMP_GE_U32      25, 28
    R4_S_CBRANCH_SCC0    .gate_ok
    R4_S_OR_B32          28, 10, 11                 ; attn_gate_lo | attn_gate_hi
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gate_ok
    R4_S_ENDPGM
.gate_ok:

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
    ; [n_q + n_kv, n_q + 2*n_kv) -> V head
    ; [n_q + 2*n_kv, n_chunks) -> AttnGate chunk
    R4_S_ADD_CO_U32      23, 22, 16                 ; s23 = n_q + 2*n_kv

    R4_S_CMP_GE_U32      25, 23
    R4_S_CBRANCH_SCC1    .store_gate

    R4_S_CMP_GE_U32      25, 22
    R4_S_CBRANCH_SCC1    .store_v

    ; ------------------------------------------------------------------------
    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5=0x3727C5AC)
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2            ; v4 = x0 * x0
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3            ; v4 = x0*x0 + x1*x1
    R4_WAVE32_SUM_F32    4, 5                       ; lane 0 of v4 = sum_sq across 64 dims
    R4_V_READFIRSTLANE_B32 27, 4                    ; s27 = sum_sq
    R4_V_MOV_B32_E32     4, 27                      ; v4 = sum_sq
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4           ; v4 = sum_sq * (1/64.0f)
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4           ; v4 = mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; v4 = inv_rms
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = x0 * inv_rms
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; v3 = x1 * inv_rms

    ; Apply NeoX RoPE if is_full_attn == 0 (SWA layer), else NoPE bypass
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    ; inv_freq = 500000^(-2*i/64) = 2^(i * (-log2(500000)/32))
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
    ; K head: kv_h = chunk - n_q; FP8 offset = ((base_pos + b)*n_kv + kv_h)*64
    ; ------------------------------------------------------------------------
.store_k:
    R4_S_SUB_CO_U32      27, 25, 15                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(6)           ; * 64 bytes (64 E4M3FNs)
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_BRANCH          .pack_and_store_kv

    ; ------------------------------------------------------------------------
    ; V head: kv_h = chunk - (n_q + n_kv); FP8 offset = ((base_pos + b)*n_kv + kv_h)*64
    ; ------------------------------------------------------------------------
.store_v:
    R4_S_SUB_CO_U32      27, 25, 22                 ; s27 = kv_h
    R4_S_ADD_CO_U32      28, 14, 24                 ; s28 = base_pos + b
    R4_S_MUL_I32         28, 28, 16
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_LSHL_B32        28, 28, R_IMM(6)           ; * 64 bytes (64 E4M3FNs)
    R4_S_ADD_CO_U32      6, 8, 28
    R4_S_ADD_CO_CI_U32   7, 9, R_IMM(0)

    ; ------------------------------------------------------------------------
    ; Exact OCP E4M3FN F32 -> u8 + zero-LDS ds_bpermute repack to 4B/lane on
    ; lanes 0..15 -> 1 single coalesced 64B GLOBAL_STORE_B32!
    ; ------------------------------------------------------------------------
.pack_and_store_kv:
    R4_S_MOV_B32_LIT     20, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     21, 0x43E00000             ; 448.0f max finite E4M3FN
    R4_S_MOV_B32_LIT     22, 0x44000000             ; 512.0f = 2^9 subnormal scale
    R4_S_MOV_B32_LIT     23, 0xC407FFFF             ; 0x0007FFFF - (120 << 23)
    R4_S_MOV_B32_LIT     24, 0x3C800000             ; 2^-6 min normal E4M3FN
    R4_S_MOV_B32_LIT     25, 0x00000080             ; sign bit mask
    R4_S_MOV_B32_LIT     26, 0x000000FF             ; byte mask

    F32_TO_E4M3          2                          ; v2 = e4m3(head[i])
    F32_TO_E4M3          3                          ; v3 = e4m3(head[i+32])

    R4_V_LSHLREV_B32_E32 3, R_IMM(8), 3             ; v3 = e4m3(head[i+32]) << 8
    R4_V_OR_B32_E32      4, R_VSRC(2), 3            ; v4 = (e4m3(head[i+32]) << 8) | e4m3(head[i])

    ; Cross-lane repack: lanes 0..7 gather lo bytes from (4*l..4*l+3),
    ; lanes 8..15 gather hi bytes from (4*(l-8)..4*(l-8)+3)
    R4_V_AND_B32_E32     6, R_IMM(7), 0             ; v6 = l & 7
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6             ; v6 = (l & 7) * 16 = base_lane * 4
    R4_V_OR_B32_E32      7, R_IMM(4), 6             ; v7 = (base_lane + 1) * 4
    R4_V_OR_B32_E32      8, R_IMM(8), 6             ; v8 = (base_lane + 2) * 4
    R4_V_OR_B32_E32      9, R_IMM(12), 6            ; v9 = (base_lane + 3) * 4

    R4_DS_BPERMUTE_B32   10, 6, 4                   ; v10 = v4[base_lane + 0]
    R4_DS_BPERMUTE_B32   11, 7, 4                   ; v11 = v4[base_lane + 1]
    R4_DS_BPERMUTE_B32   12, 8, 4                   ; v12 = v4[base_lane + 2]
    R4_DS_BPERMUTE_B32   13, 9, 4                   ; v13 = v4[base_lane + 3]
    R4_S_WAIT_DSCNT      0

    ; Lanes 0..7 take lo byte (shift=0), lanes 8..15 take hi byte (shift=8) via (l & 8)
    R4_V_AND_B32_E32     14, R_IMM(8), 0            ; v14 = (l & 8)
    R4_V_LSHRREV_B32_E32 10, R_VSRC(14), 10
    R4_V_LSHRREV_B32_E32 11, R_VSRC(14), 11
    R4_V_LSHRREV_B32_E32 12, R_VSRC(14), 12
    R4_V_LSHRREV_B32_E32 13, R_VSRC(14), 13

    R4_V_AND_B32_E32     10, 26, 10                 ; byte 0
    R4_V_AND_B32_E32     11, 26, 11                 ; byte 1
    R4_V_AND_B32_E32     12, 26, 12                 ; byte 2
    R4_V_AND_B32_E32     13, 26, 13                 ; byte 3

    R4_V_LSHLREV_B32_E32 11, R_IMM(8), 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(24), 13

    R4_V_OR_B32_E32      10, R_VSRC(10), 11
    R4_V_OR_B32_E32      12, R_VSRC(12), 13
    R4_V_OR_B32_E32      10, R_VSRC(10), 12         ; v10 = 4 packed E4M3FN bytes

    ; Lanes 0..15 write 16 x 4B = 64B (1 coalesced cacheline)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; vcc = (16 > lane_id) => lanes 0..15
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 10, 6, 0                ; 64B store (e4m3fn[64])
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
