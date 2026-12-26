; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_qkv_norm_rope_128.asm
; GFX1250 Unified Fused Split-K Reduce + Per-Head RMSNorm (d=128) + NeoX RoPE + V Copy
;
; Handles BOTH:
; - Fused Context KV (n_q_heads = 0, n_kv_heads = kv_per_gpu, ring_mask = 2047)
; - Fused Block QKV (n_q_heads = q_per_gpu, n_kv_heads = kv_per_gpu, ring_mask = 0)
;
; Input layout: in_partials[split_k, slice_M, H_tot, 128] F32
; where H_tot = n_q_heads + 2 * n_kv_heads:
; [0 .. n_q_heads-1] -> Q (q_norm + RoPE -> out_q)
; [n_q_heads .. n_q_heads+n_kv_heads-1] -> K (k_norm + RoPE -> out_k)
; [n_q_heads+n_kv_heads .. H_tot-1] -> V (copy-only -> out_v)
;
; 100% BIT-EXACT with separate k_df_qk_norm_rope_128 dispatches, ZERO LDS!
;
; Kernarg (96B):
; +0x00: u64 out_q (float[n_tok, n_q_heads, 128], NULL if n_q_heads==0)
; +0x08: u64 out_k (float[n_tok or ring, n_kv_heads, 128])
; +0x10: u64 out_v (float[n_tok or ring, n_kv_heads, 128])
; +0x18: u64 in_partials (float[split_k, slice_M, H_tot, 128])
; +0x20: u64 q_norm_bf16 (bf16[128], NULL if n_q_heads==0)
; +0x28: u64 k_norm_bf16 (bf16[128])
; +0x30: u32 n_tok
; +0x34: u32 n_q_heads
; +0x38: u32 n_kv_heads
; +0x3C: u32 base_pos
; +0x40: u32 ring_mask (0 = linear, 2047 = ring wrap)
; +0x44: u32 sk_packed (bits[15:0]=split_k, bits[31:16]=slice_M)
; +0x48: u64 done_flag_ptr (optional bar=0 wait)
; +0x50: u32 target_cnt
; +0x54: u32 _pad
; +0x58: u64 sig_flag_ptr (optional bar=0 wave completion signal)
;
; Launch: block_x = 256 (8 Wave32s/WG), grid_x = ((eff_n_tok*H_tot + 7) / 8) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q, s[6:7]=out_k, s[8:9]=out_v, s[10:11]=in_partials
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=q_norm, s[14:15]=k_norm, s16=n_tok, s17=n_q, s18=n_kv, s19=base_pos
    R4_S_LOAD_B128       20, 0, 64                  ; s20=ring_mask, s21=sk_packed, s[22:23]=done_flag_ptr
    R4_S_LOAD_B32        24, 0, 80                  ; s24=target_cnt

    ; Extract wave_id (0..7) and lane_id (0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)
    R4_S_LSHL_B32        2, 2, R_IMM(3)             ; tgid * 8
    R4_S_ADD_CO_U32      2, 2, 26                   ; s2 = head_global = tok * H_tot + h_local

    R4_S_WAIT_KMCNT      0

    ; Optional bar=0 atomic-flag wait BEFORE per-wave tok<n_tok exit (barrier-safe!)
    R4_S_OR_B32          25, 22, 23
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qk_pipe_done
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qk_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x04000000
.qk_pipe_spin:
    R4_S_MOV_B32         27, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 22, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 27
    R4_V_READFIRSTLANE_B32 27, 1
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC1    .qk_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qk_pipe_spin
.qk_pipe_bar:
    R4_S_BARRIER
.qk_pipe_done:

    ; H_tot = n_q_heads + 2 * n_kv_heads -> s27
    R4_S_LSHL_B32        27, 18, R_IMM(1)
    R4_S_ADD_CO_U32      27, 17, 27                 ; s27 = H_tot

    ; Decompose s2 -> (tok = s28, h_local = s29)
    R4_S_MOV_B32         28, R_IMM(0)
    R4_S_MOV_B32         29, 2
.div_lp:
    R4_S_CMP_LT_U32      29, 27
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      29, 29, 27
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds guard: tok < n_tok (OOB waves still signal sig_flag_ptr!)
    R4_S_CMP_LT_U32      28, 16
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BRANCH          .qk_sig_and_exit
.tok_ok:

    ; Advance in_partials (s[10:11]) to head_global * 512
    R4_S_LSHL_B32        30, 2, R_IMM(9)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane_id * 4 (0..124)

    R4_S_MOV_B32_LIT     30, 0xFFFF
    R4_S_AND_B32         30, 21, 30                 ; s30 = split_k
    R4_S_CMP_LT_U32      R_IMM(1), 30
    R4_S_CBRANCH_SCC1    .do_splitk

    ; Single-slice loads: x0=x[l], x1=x[l+32], x2=x[l+64], x3=x[l+96]
    R4_GLOBAL_LOAD_B32   2, 1, 10, 0
    R4_GLOBAL_LOAD_B32   3, 1, 10, 128
    R4_GLOBAL_LOAD_B32   4, 1, 10, 256
    R4_GLOBAL_LOAD_B32   5, 1, 10, 384
    R4_S_BRANCH          .x_issued

.do_splitk:
    R4_S_LSHR_B32        31, 21, R_IMM(16)          ; s31 = slice_M
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_m_ok
    R4_S_MOV_B32         31, 16                     ; default slice_M = n_tok
.sk_m_ok:
    R4_S_MUL_I32         31, 31, 27                 ; slice_M * H_tot
    R4_S_LSHL_B32        31, 31, R_IMM(9)           ; s31 = slice_stride_bytes
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32         32, R_IMM(0)
.sk_lp:
    G1250_GLOBAL_LOAD_B32_DEV 6, 1, 10, 0
    G1250_GLOBAL_LOAD_B32_DEV 7, 1, 10, 128
    G1250_GLOBAL_LOAD_B32_DEV 8, 1, 10, 256
    G1250_GLOBAL_LOAD_B32_DEV 9, 1, 10, 384
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_ADD_F32_E32     3, R_VSRC(3), 7
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)
    R4_S_CMP_LT_U32      32, 30
    R4_S_CBRANCH_SCC1    .sk_lp

.x_issued:
    ; Classify h_local (s29) -> select dst_base (s[4:5]), w_ptr (s[12:13]), dst_n_heads (s33), dst_h (s34)
    R4_S_CMP_LT_U32      29, 17                     ; h_local < n_q_heads?
    R4_S_CBRANCH_SCC0    .chk_k
    ; Q head: dst_base = out_q (already in s[4:5]), w_ptr = q_norm (already in s[12:13])
    R4_S_MOV_B32         33, 17                     ; dst_n_heads = n_q_heads
    R4_S_MOV_B32         34, 29                     ; dst_h = h_local
    R4_S_BRANCH          .do_norm

.chk_k:
    R4_S_SUB_CO_U32      34, 29, 17                 ; s34 = h_local - n_q_heads
    R4_S_CMP_LT_U32      34, 18                     ; < n_kv_heads?
    R4_S_CBRANCH_SCC0    .is_v
    ; K head: dst_base = out_k (s[6:7]), w_ptr = k_norm (s[14:15])
    R4_S_MOV_B32         4,  6
    R4_S_MOV_B32         5,  7
    R4_S_MOV_B32         12, 14
    R4_S_MOV_B32         13, 15
    R4_S_MOV_B32         33, 18                     ; dst_n_heads = n_kv_heads
    R4_S_BRANCH          .do_norm

.is_v:
    ; V head: copy-only -> dst_base = out_v (s[8:9]), dst_h = (h_local - n_q_heads) - n_kv_heads
    R4_S_MOV_B32         4,  8
    R4_S_MOV_B32         5,  9
    R4_S_MOV_B32         33, 18                     ; dst_n_heads = n_kv_heads
    R4_S_SUB_CO_U32      34, 34, 18                 ; dst_h = vh
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_store

.do_norm:
    ; Load 4 BF16 weights w[l], w[l+32], w[l+64], w[l+96] from s[12:13]
    R4_V_LSHLREV_B32_E32 10, R_IMM(1), 0            ; v10 = l * 2
    R4_GLOBAL_LOAD_U16   6, 10, 12, 0
    R4_GLOBAL_LOAD_U16   7, 10, 12, 64
    R4_GLOBAL_LOAD_U16   8, 10, 12, 128
    R4_GLOBAL_LOAD_U16   9, 10, 12, 192
    R4_S_WAIT_LOADCNT    0

    ; Unpack BF16 -> F32
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9

    ; Bit-exact 4-quarter RMSNorm sum_sq = ((w0 + w1) + (w2 + w3)), ZERO LDS!
    R4_V_MUL_F32_E32     10, R_VSRC(2), 2
    R4_WAVE32_SUM_F32    10, 14
    R4_V_READFIRSTLANE_B32 35, 10                   ; s35 = w0

    R4_V_MUL_F32_E32     11, R_VSRC(3), 3
    R4_WAVE32_SUM_F32    11, 14
    R4_V_READFIRSTLANE_B32 36, 11                   ; s36 = w1

    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_WAVE32_SUM_F32    12, 14
    R4_V_READFIRSTLANE_B32 37, 12                   ; s37 = w2

    R4_V_MUL_F32_E32     13, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    13, 14
    R4_V_READFIRSTLANE_B32 38, 13                   ; s38 = w3

    R4_V_MOV_B32_E32     10, 35
    R4_V_ADD_F32_E32     10, 36, 10                 ; v10 = w0 + w1
    R4_V_MOV_B32_E32     12, 37
    R4_V_ADD_F32_E32     12, 38, 12                 ; v12 = w2 + w3
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12         ; v10 = sum_sq

    ; inv_rms = rsqrt(sum_sq * (1/128.0f) + 1e-5f)
    R4_V_MUL_F32_LIT     10, 0x3C000000, 10
    R4_V_ADD_F32_LIT     10, 0x3727C5AC, 10
    R4_V_RSQ_F32_E32     10, R_VSRC(10)             ; v10 = inv_rms

    R4_V_MUL_F32_E32     2, R_VSRC(2), 10
    R4_V_MUL_F32_E32     3, R_VSRC(3), 10
    R4_V_MUL_F32_E32     4, R_VSRC(4), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 10

    R4_V_MUL_F32_E32     2, R_VSRC(2), 6            ; v2 = x_norm[l]
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7            ; v3 = x_norm[l+32]
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8            ; v4 = x_norm[l+64]
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9            ; v5 = x_norm[l+96]

    ; NeoX split-half RoPE (head_dim=128, theta=500000.0), ZERO LDS!
    ; pos = base_pos + tok
    R4_S_ADD_CO_U32      35, 19, 28
    R4_V_CVT_F32_U32_E32 11, 35                     ; v11 = (float)pos
    R4_S_MOV_B32_LIT     39, 0x80000000             ; s39 = sign flip bit

    ; Pair A: (v2 = x[l], v4 = x[l+64]), i = l (0..31)
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBE9773DA, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq(l)
    R4_V_MUL_F32_E32     12, R_VSRC(11), 12
    R4_V_MUL_F32_E32     12, R_INV2PI, 12
    R4_V_COS_F32_E32     13, R_VSRC(12)             ; v13 = cos0
    R4_V_SIN_F32_E32     14, R_VSRC(12)             ; v14 = sin0
    R4_V_XOR_B32_E32     15, 39, 14                 ; v15 = -sin0
    R4_V_MUL_F32_E32     16, R_VSRC(4), 15          ; x2 * (-sin0)
    R4_V_MUL_F32_E32     17, R_VSRC(2), 14          ; x0 * (+sin0)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(13), R_VSRC(16) ; y0 = x0*cos0 + x2*(-sin0)
    R4_V_FMA_F32         4, R_VSRC(4), R_VSRC(13), R_VSRC(17) ; y2 = x2*cos0 + x0*(+sin0)

    ; Pair B: (v3 = x[l+32], v5 = x[l+96]), i = l + 32 (32..63)
    R4_V_ADD_NC_U32_E32  12, R_IMM(32), 0
    R4_V_CVT_F32_U32_E32 12, R_VSRC(12)
    R4_V_MUL_F32_LIT     12, 0xBE9773DA, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq(l+32)
    R4_V_MUL_F32_E32     12, R_VSRC(11), 12
    R4_V_MUL_F32_E32     12, R_INV2PI, 12
    R4_V_COS_F32_E32     13, R_VSRC(12)             ; v13 = cos1
    R4_V_SIN_F32_E32     14, R_VSRC(12)             ; v14 = sin1
    R4_V_XOR_B32_E32     15, 39, 14                 ; v15 = -sin1
    R4_V_MUL_F32_E32     16, R_VSRC(5), 15          ; x3 * (-sin1)
    R4_V_MUL_F32_E32     17, R_VSRC(3), 14          ; x1 * (+sin1)
    R4_V_FMA_F32         3, R_VSRC(3), R_VSRC(13), R_VSRC(16) ; y1 = x1*cos1 + x3*(-sin1)
    R4_V_FMA_F32         5, R_VSRC(5), R_VSRC(13), R_VSRC(17) ; y3 = x3*cos1 + x1*(+sin1)

.do_store:
    R4_S_CMP_EQ_U32      20, R_IMM(0)               ; ring_mask == 0?
    R4_S_CBRANCH_SCC1    .dst_linear
    R4_S_ADD_CO_U32      35, 19, 28                 ; base_pos + tok
    R4_S_AND_B32         35, 35, 20                 ; & ring_mask
    R4_S_BRANCH          .dst_off
.dst_linear:
    R4_S_MOV_B32         35, 28                     ; dst_tok = tok
.dst_off:
    R4_S_MUL_I32         36, 35, 33                 ; dst_tok * dst_n_heads
    R4_S_ADD_CO_U32      36, 36, 34                 ; + dst_h
    R4_S_LSHL_B32        36, 36, R_IMM(9)           ; * 512 bytes
    R4_S_ADD_CO_U32      4, 4, 36
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    G1250_GLOBAL_STORE_B32_DEV 1, 2, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 4, 128
    G1250_GLOBAL_STORE_B32_DEV 1, 4, 4, 256
    G1250_GLOBAL_STORE_B32_DEV 1, 5, 4, 384
    R4_S_WAIT_STORECNT   0

.qk_sig_and_exit:
    R4_S_LOAD_B64        4, 0, 88                   ; s[4:5] = sig_flag_ptr (0 = disabled)
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qk_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.qk_no_sig:
    R4_S_ENDPGM
