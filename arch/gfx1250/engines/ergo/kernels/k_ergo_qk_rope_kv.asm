; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_qk_rope_kv.asm - Ergo hd=128 QK-Norm + Interleaved RoPE + KV Store
;
; Processes fused QKV projection output f32[B, (n_q + 2*n_kv), 128]:
;   - Q heads (0..n_q-1): per-head RMSNorm (hd=128, eps=1e-12) * q_norm_f32[128]
;   - K heads (n_q..n_q+n_kv-1): per-head RMSNorm (hd=128, eps=1e-12) * k_norm_f32[128]
;   - Local SWA layers (is_full_attn == 0): Interleaved RoPE (pairs (2i, 2i+1),
;     theta = 1,000,000.0) on Q and K
;   - Global layers (is_full_attn == 1): NoPE bypass
;   - V heads: copy directly to kv_cache_v
;
; 1 Wave32 (block_x=32) per head, zero LDS:
;   - Lane l (0..31) owns 2 interleaved rotary pairs:
;       Pair A = (2*l, 2*l + 1)         at byte offset l*8       (pair_idx = l)
;       Pair B = (64 + 2*l, 64 + 2*l+1) at byte offset l*8 + 256 (pair_idx = l + 32)
;
; Kernarg (72B):
;   +0x00: u64 qkv_in       (f32[B, n_q + 2*n_kv, 128])
;   +0x08: u64 q_out        (f32[B, n_q, 128])
;   +0x10: u64 kv_cache_k   (f32[max_seq, n_kv, 128])
;   +0x18: u64 kv_cache_v   (f32[max_seq, n_kv, 128])
;   +0x20: u64 q_norm_w     (f32[128])
;   +0x28: u64 k_norm_w     (f32[128])
;   +0x30: u32 pos          (starting sequence position of token 0)
;   +0x34: u32 n_q          (16 in TP4)
;   +0x38: u32 n_kv         (2 in TP4)
;   +0x3C: u32 is_full_attn (0 = SWA + RoPE, 1 = Global NoPE)
;   +0x40: u32 B            (batch size)
;   +0x44: u32 _pad
; Launch: block_x = 32, grid_x = B * (n_q + 2*n_kv) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 72, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok*total_heads + head_idx
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=qkv, s[6:7]=q_out, s[8:9]=kc_k, s[10:11]=kc_v
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=q_norm_w, s[14:15]=k_norm_w
    R4_S_LOAD_B128       16, 0, 48                  ; s16=pos, s17=n_q, s18=n_kv, s19=is_full_attn
    R4_S_LOAD_B32        20, 0, 64                  ; s20=B
    R4_S_WAIT_KMCNT      0

    ; total_heads = n_q + 2 * n_kv
    R4_S_LSHL_B32        21, 18, R_IMM(1)
    R4_S_ADD_CO_U32      21, 17, 21                 ; s21 = total_heads (20)

    ; Decompose tgid -> (tok = s22, head_idx = s23)
    R4_S_MOV_B32         22, R_IMM(0)
    R4_S_MOV_B32         23, 2
.div_lp:
    R4_S_CMP_LT_U32      23, 21
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      23, 23, 21
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      22, 20
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Advance qkv_in by tgid * 512 (128 F32 = 512B)
    R4_S_LSHL_B32        24, 2, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Load Pair A = (head[2l], head[2l+1]) -> v[2:3], Pair B = (head[64+2l], head[64+2l+1]) -> v[4:5]
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B64   2, 1, 4, 0
    R4_GLOBAL_LOAD_B64   4, 1, 4, 256
    R4_S_WAIT_LOADCNT    0

    ; Check if V head: head_idx >= n_q + n_kv
    R4_S_ADD_CO_U32      25, 17, 18                 ; s25 = n_q + n_kv
    R4_S_CMP_GE_U32      23, 25
    R4_S_CBRANCH_SCC1    .store_v

    ; Select norm weight pointer: q_norm_w if head_idx < n_q else k_norm_w -> s[26:27]
    R4_S_CMP_LT_U32      23, 17
    R4_S_CBRANCH_SCC1    .use_qnorm
    R4_S_MOV_B32         26, 14
    R4_S_MOV_B32         27, 15
    R4_S_BRANCH          .load_norm
.use_qnorm:
    R4_S_MOV_B32         26, 12
    R4_S_MOV_B32         27, 13
.load_norm:
    R4_GLOBAL_LOAD_B64   6, 1, 26, 0                ; v[6:7] = w[2l], w[2l+1]
    R4_GLOBAL_LOAD_B64   8, 1, 26, 256              ; v[8:9] = w[64+2l], w[64+2l+1]

    ; Per-head RMSNorm across 128 dims (eps = 1e-12 = 0x2B8CBCCC)
    R4_V_MUL_F32_E32     10, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    10, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    10, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    10, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    10, 11
    R4_V_READFIRSTLANE_B32 28, 10
    R4_V_MOV_B32_E32     10, 28
    R4_V_MUL_F32_LIT     10, 0x3C000000, 10         ; * (1 / 128.0f)
    R4_V_ADD_F32_LIT     10, 0x2B8CBCCC, 10         ; + 1e-12f
    R4_V_RSQ_F32_E32     10, R_VSRC(10)             ; inv_rms

    R4_S_WAIT_LOADCNT    0                          ; wait for norm weights v[6:9]
    R4_V_MUL_F32_E32     2, R_VSRC(2), 10
    R4_V_MUL_F32_E32     3, R_VSRC(3), 10
    R4_V_MUL_F32_E32     4, R_VSRC(4), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 10
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    ; Apply interleaved RoPE if local SWA layer (is_full_attn == 0)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    ; seq_pos = pos + tok -> v15 (float)
    R4_S_ADD_CO_U32      28, 16, 22
    R4_V_CVT_F32_U32_E32 15, 28

    ; Pair A: pair_idx = l (0..31), inv_freq = 2^(l * -log2(1e6)/64)
    R4_V_CVT_F32_U32_E32 10, R_VSRC(0)
    R4_V_MUL_F32_LIT     10, 0xBE9F73DA, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     10, R_VSRC(15), 10
    R4_V_MUL_F32_E32     10, R_INV2PI, 10
    R4_V_COS_F32_E32     11, R_VSRC(10)             ; cos_A
    R4_V_SIN_F32_E32     12, R_VSRC(10)             ; sin_A

    R4_V_MUL_F32_E32     13, R_VSRC(2), 11
    R4_V_MUL_F32_E32     14, R_VSRC(3), 12
    R4_V_SUB_F32_E32     13, R_VSRC(13), 14         ; y0 = x0*cos - x1*sin
    R4_V_MUL_F32_E32     14, R_VSRC(2), 12
    R4_V_FMAC_F32_E32    14, R_VSRC(3), 11          ; y1 = x0*sin + x1*cos
    R4_V_MOV_B32_E32     2, R_VSRC(13)
    R4_V_MOV_B32_E32     3, R_VSRC(14)

    ; Pair B: pair_idx = l + 32 (32..63)
    R4_V_ADD_NC_U32_E32  10, R_IMM(32), 0
    R4_V_CVT_F32_U32_E32 10, R_VSRC(10)
    R4_V_MUL_F32_LIT     10, 0xBE9F73DA, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     10, R_VSRC(15), 10
    R4_V_MUL_F32_E32     10, R_INV2PI, 10
    R4_V_COS_F32_E32     11, R_VSRC(10)             ; cos_B
    R4_V_SIN_F32_E32     12, R_VSRC(10)             ; sin_B

    R4_V_MUL_F32_E32     13, R_VSRC(4), 11
    R4_V_MUL_F32_E32     14, R_VSRC(5), 12
    R4_V_SUB_F32_E32     13, R_VSRC(13), 14
    R4_V_MUL_F32_E32     14, R_VSRC(4), 12
    R4_V_FMAC_F32_E32    14, R_VSRC(5), 11
    R4_V_MOV_B32_E32     4, R_VSRC(13)
    R4_V_MOV_B32_E32     5, R_VSRC(14)

.rope_done:
    R4_S_CMP_LT_U32      23, 17
    R4_S_CBRANCH_SCC0    .store_k

    ; Q head -> q_out[(tok * n_q + head_idx) * 512]
    R4_S_MUL_I32         29, 22, 17
    R4_S_ADD_CO_U32      29, 29, 23
    R4_S_LSHL_B32        29, 29, R_IMM(9)
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 2, 6, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 3, 6, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 4, 6, 256
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 5, 6, 260
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_k:
    ; K head -> kv_cache_k[((pos + tok) * n_kv + (head_idx - n_q)) * 512]
    R4_S_SUB_CO_U32      29, 23, 17                 ; kv_h
    R4_S_ADD_CO_U32      28, 16, 22                 ; pos + tok
    R4_S_MUL_I32         28, 28, 18
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_LSHL_B32        28, 28, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 2, 8, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 3, 8, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 4, 8, 256
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 5, 8, 260
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_v:
    ; V head -> kv_cache_v[((pos + tok) * n_kv + (head_idx - n_q - n_kv)) * 512]
    R4_S_SUB_CO_U32      29, 23, 25                 ; kv_h
    R4_S_ADD_CO_U32      28, 16, 22                 ; pos + tok
    R4_S_MUL_I32         28, 28, 18
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_LSHL_B32        28, 28, R_IMM(9)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 2, 10, 0
    R4_GLOBAL_STORE_B32  1, 3, 10, 4
    R4_GLOBAL_STORE_B32  1, 4, 10, 256
    R4_GLOBAL_STORE_B32  1, 5, 10, 260
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
