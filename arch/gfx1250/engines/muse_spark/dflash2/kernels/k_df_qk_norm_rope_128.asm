; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_qk_norm_rope_128.asm
; GFX1250 Small-Grid Zero-LDS Zero-Barrier Per-Head RMSNorm (d=128) + NeoX RoPE
;
; Shrinks grid from (n_tok*n_heads) WGs (64 WGs for Q at B=8) -> ceil(total/8) WGs
; (8 WGs for Q, 1 WG for K/V at B=8) using 8 Wave32s/WG (block_x = 256, 1 Wave32/head)!
; Lane l (0..31) holds all 4 quarters: x0=x[l], x1=x[l+32], x2=x[l+64], x3=x[l+96].
; - RMSNorm uses 4x R4_WAVE32_SUM_F32 -> ((w0+w1)+(w2+w3)) = 100% BIT-EXACT to
; the old 4-wave LDS reduction, with ZERO LDS and ZERO S_BARRIER!
; - NeoX RoPE pairs (x[l], x[l+64]) and (x[l+32], x[l+96]) are ALREADY in the
; same lane's registers -> ZERO LDS, ZERO S_BARRIER, 100% BIT-EXACT!
;
; Kernarg (48B, unchanged):
; +0x00: u64 out_f32 (float[n_tok or ring_size, n_heads, 128])
; +0x08: u64 in_f32 (float[n_tok, n_heads, 128], may alias out_f32 if ring_mask==0)
; +0x10: u64 w_bf16 (bf16[128], ignored if flags & 4)
; +0x18: u32 n_tok (number of tokens, e.g. 1..8)
; +0x1C: u32 n_heads (heads per token, e.g. 8 Q or 1 KV in TP8)
; +0x20: u32 base_pos (sequence position of tok=0 -> pos = base_pos + tok)
; +0x24: u32 ring_mask (0 = linear, 2047 = ring wrap)
; +0x28: u32 flags (bit0: zero_center, bit1: skip_rope, bit2: copy_only)
; +0x2C: u32 sk_packed (bits[15:0]=split_k (0/1=single slice), bits[31:16]=slice_M (0=n_tok))
; Launch: block_x = 256 (8 Wave32s/WG), grid_x = ((n_tok*n_heads + 7) / 8) * 256, lds_bytes = 0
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

GFX1250_KERNEL_DESC 256, 72, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=in, s[8:9]=w_bf16, s10=n_tok, s11=n_heads
    R4_S_LOAD_B128       12, 0, 32                  ; s12=base_pos, s13=ring_mask, s14=flags, s15=sk_packed
    R4_S_LOAD_B128       32, 0, 48                  ; s[32:33]=done_flag_ptr, s34=target_cnt, s35=pad

    ; Extract wave_id (0..7) and lane_id (0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 1                    ; s16 = wave_id
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)
    R4_S_LSHL_B32        2, 2, R_IMM(3)             ; tgid * 8
    R4_S_ADD_CO_U32      2, 2, 16                   ; s2 = head_global = tok * n_heads + h

    R4_S_WAIT_KMCNT      0

    ; Optional bar=0 atomic-flag wait BEFORE per-wave tok<n_tok exit (barrier-safe!)
    R4_S_OR_B32          35, 32, 33
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qk_pipe_done
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qk_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     35, 0x04000000
.qk_pipe_spin:
    R4_S_MOV_B32         36, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_V_READFIRSTLANE_B32 36, 1
    R4_S_CMP_GE_U32      36, 34
    R4_S_CBRANCH_SCC1    .qk_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qk_pipe_spin
.qk_pipe_bar:
    R4_S_BARRIER
.qk_pipe_done:

    ; Decompose s2 -> (tok = s16, h = s17)
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32         17, 2
.div_lp:
    R4_S_CMP_LT_U32      17, 11
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      17, 17, 11
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds guard: tok < n_tok (OOB waves still signal sig_flag_ptr!)
    R4_S_CMP_LT_U32      16, 10
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BRANCH          .qk_sig_and_exit
.tok_ok:

    ; Advance in_f32 to head_global * 512
    R4_S_LSHL_B32        18, 2, R_IMM(9)
    R4_S_ADD_CO_U32      6, 6, 18
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane_id * 4 (0..124)

    R4_S_MOV_B32_LIT     24, 0xFFFF
    R4_S_AND_B32         24, 15, 24                 ; s24 = split_k
    R4_S_CMP_LT_U32      R_IMM(1), 24
    R4_S_CBRANCH_SCC1    .do_splitk

    ; Single-slice loads: x0=x[l], x1=x[l+32], x2=x[l+64], x3=x[l+96]
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_GLOBAL_LOAD_B32   3, 1, 6, 128
    R4_GLOBAL_LOAD_B32   4, 1, 6, 256
    R4_GLOBAL_LOAD_B32   5, 1, 6, 384
    R4_S_BRANCH          .x_issued

.do_splitk:
    R4_S_LSHR_B32        25, 15, R_IMM(16)          ; s25 = slice_M
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_m_ok
    R4_S_MOV_B32         25, 10
.sk_m_ok:
    R4_S_MUL_I32         25, 25, 11
    R4_S_LSHL_B32        25, 25, R_IMM(9)           ; s25 = slice_stride_bytes
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32         26, R_IMM(0)
.sk_lp:
    G1250_GLOBAL_LOAD_B32_DEV 6, 1, 6, 0
    G1250_GLOBAL_LOAD_B32_DEV 7, 1, 6, 128
    G1250_GLOBAL_LOAD_B32_DEV 8, 1, 6, 256
    G1250_GLOBAL_LOAD_B32_DEV 9, 1, 6, 384
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_ADD_F32_E32     3, R_VSRC(3), 7
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .sk_lp

.x_issued:
    ; Check copy-only bypass (flags & 4)
    R4_S_AND_B32         19, 14, R_IMM(4)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_norm
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_store

.do_norm:
    ; Load 4 BF16 weights w[l], w[l+32], w[l+64], w[l+96]
    R4_V_LSHLREV_B32_E32 10, R_IMM(1), 0            ; v10 = l * 2
    R4_GLOBAL_LOAD_U16   6, 10, 8, 0
    R4_GLOBAL_LOAD_U16   7, 10, 8, 64
    R4_GLOBAL_LOAD_U16   8, 10, 8, 128
    R4_GLOBAL_LOAD_U16   9, 10, 8, 192
    R4_S_WAIT_LOADCNT    0

    ; Unpack BF16 -> F32; optional zero-center (flags & 1)
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9
    R4_S_AND_B32         19, 14, R_IMM(1)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .w_ready
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
.w_ready:

    ; Bit-exact 4-quarter RMSNorm sum_sq = ((w0 + w1) + (w2 + w3)), ZERO LDS!
    R4_V_MUL_F32_E32     10, R_VSRC(2), 2
    R4_WAVE32_SUM_F32    10, 14
    R4_V_READFIRSTLANE_B32 20, 10                   ; s20 = w0

    R4_V_MUL_F32_E32     11, R_VSRC(3), 3
    R4_WAVE32_SUM_F32    11, 14
    R4_V_READFIRSTLANE_B32 21, 11                   ; s21 = w1

    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_WAVE32_SUM_F32    12, 14
    R4_V_READFIRSTLANE_B32 22, 12                   ; s22 = w2

    R4_V_MUL_F32_E32     13, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    13, 14
    R4_V_READFIRSTLANE_B32 23, 13                   ; s23 = w3

    R4_V_MOV_B32_E32     10, 20
    R4_V_ADD_F32_E32     10, 21, 10                 ; v10 = w0 + w1
    R4_V_MOV_B32_E32     12, 22
    R4_V_ADD_F32_E32     12, 23, 12                 ; v12 = w2 + w3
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

    ; Check skip-RoPE flag (flags & 2)
    R4_S_AND_B32         19, 14, R_IMM(2)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_store

    ; NeoX split-half RoPE (head_dim=128, theta=500000.0), ZERO LDS!
    ; pos = base_pos + tok
    R4_S_ADD_CO_U32      22, 12, 16
    R4_V_CVT_F32_U32_E32 11, 22                     ; v11 = (float)pos
    R4_S_MOV_B32_LIT     27, 0x80000000             ; s27 = sign flip bit

    ; Pair A: (v2 = x[l], v4 = x[l+64]), i = l (0..31)
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBE9773DA, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq(l)
    R4_V_MUL_F32_E32     12, R_VSRC(11), 12
    R4_V_MUL_F32_E32     12, R_INV2PI, 12
    R4_V_COS_F32_E32     13, R_VSRC(12)             ; v13 = cos0
    R4_V_SIN_F32_E32     14, R_VSRC(12)             ; v14 = sin0
    R4_V_XOR_B32_E32     15, 27, 14                 ; v15 = -sin0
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
    R4_V_XOR_B32_E32     15, 27, 14                 ; v15 = -sin1
    R4_V_MUL_F32_E32     16, R_VSRC(5), 15          ; x3 * (-sin1)
    R4_V_MUL_F32_E32     17, R_VSRC(3), 14          ; x1 * (+sin1)
    R4_V_FMA_F32         3, R_VSRC(3), R_VSRC(13), R_VSRC(16) ; y1 = x1*cos1 + x3*(-sin1)
    R4_V_FMA_F32         5, R_VSRC(5), R_VSRC(13), R_VSRC(17) ; y3 = x3*cos1 + x1*(+sin1)

.do_store:
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dst_linear
    R4_S_ADD_CO_U32      22, 12, 16
    R4_S_AND_B32         22, 22, 13
    R4_S_BRANCH          .dst_off
.dst_linear:
    R4_S_MOV_B32         22, 16
.dst_off:
    R4_S_MUL_I32         23, 22, 11
    R4_S_ADD_CO_U32      23, 23, 17
    R4_S_LSHL_B32        23, 23, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    G1250_GLOBAL_STORE_B32_DEV 1, 2, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 4, 128
    G1250_GLOBAL_STORE_B32_DEV 1, 4, 4, 256
    G1250_GLOBAL_STORE_B32_DEV 1, 5, 4, 384
    R4_S_WAIT_STORECNT   0

.qk_sig_and_exit:
    R4_S_LOAD_B64        4, 0, 64                   ; s[4:5] = sig_flag_ptr (0 = disabled)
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
