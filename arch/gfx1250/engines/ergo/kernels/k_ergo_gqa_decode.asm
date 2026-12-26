; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_gqa_decode.asm - Ergo hd=128 GQA Online-Softmax Decode
;
; 1 Wave32 (block_x=32) per (tok, q_h), ZERO LDS:
;   - TP4: 16 Q / 2 KV heads per GPU (GQA ratio = 8, kv_h = q_h >> 3)
;   - Each lane l (0..31) owns 4 consecutive F32s via GLOBAL_LOAD_B128 at l*16
;   - scale = 1 / sqrt(128) = 0x3DB504F3
;   - Local SWA layers (is_full_attn == 0): window_size = 512 [max(0, t_end-512), t_end)
;   - Global layers (is_full_attn == 1): full causal [0, t_end)
;
; Kernarg (56B):
;   +0x00: u64 out_ptr      (f32[B, n_q, 128])
;   +0x08: u64 q_ptr        (f32[B, n_q, 128])
;   +0x10: u64 kv_cache_k   (f32[max_seq, n_kv, 128])
;   +0x18: u64 kv_cache_v   (f32[max_seq, n_kv, 128])
;   +0x20: u32 pos          (starting sequence position of token 0)
;   +0x24: u32 n_q          (16)
;   +0x28: u32 n_kv         (2)
;   +0x2C: u32 is_full_attn (0 = SWA 512, 1 = Global causal)
;   +0x30: u32 window_size  (512)
;   +0x34: u32 B            (batch size)
; Launch: block_x = 32, grid_x = B * n_q * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 0, 32, 0, 0x80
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

    ; GQA ratio = 8 -> kv_h = q_h >> 3
    R4_S_LSHR_B32        20, 19, R_IMM(3)           ; s20 = kv_h

    ; Bounds [t_start = s22, t_end = s21)
    R4_S_ADD_CO_U32      21, 12, 18
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)           ; t_end = pos + tok + 1
    R4_S_MOV_B32         22, R_IMM(0)               ; t_start = 0

    R4_S_CMP_EQ_U32      15, R_IMM(0)               ; SWA layer?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_CMP_LT_U32      16, 21                     ; window_size < t_end?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      22, 21, 16                 ; t_start = t_end - window_size
.win_done:

    ; Advance q_ptr by tgid * 512 (128 F32 = 512B), out_ptr (BF16!) by tgid * 256 (128 BF16 = 256B)
    R4_S_LSHL_B32        23, 2, R_IMM(8)            ; tgid * 256
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; tgid * 512
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance kv_cache_k and kv_cache_v to (t_start * n_kv + kv_h) * 512
    R4_S_MUL_I32         23, 22, 14
    R4_S_ADD_CO_U32      23, 23, 20
    R4_S_LSHL_B32        23, 23, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-token KV byte stride = n_kv * 512
    R4_S_LSHL_B32        24, 14, R_IMM(9)           ; s24 = kv_step

    ; Load Q[tok, q_h, 4*lane .. 4*lane+3] -> v[2:5]
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  2, 1, 6, 0                 ; v[2:5] = q0..q3
    R4_S_WAIT_LOADCNT    0

    ; Initialize online softmax accumulators: o0..o3 = v[6:9], m_i = v10, l_i = v11
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_LIT     10, 0xF149F2CA             ; -1e30f
    R4_V_MOV_B32_E32     11, R_IMM(0)

    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     26, 0x3DB504F3             ; 1 / sqrt(128) = 0.08838834765f

.kv_lp:
    R4_GLOBAL_LOAD_B128  12, 1, 8,  0               ; v[12:15] = k0..k3
    R4_GLOBAL_LOAD_B128  16, 1, 10, 0               ; v[16:19] = v0..v3
    R4_S_WAIT_LOADCNT    0

    ; Dot product across 128 dims
    R4_V_MUL_F32_E32     20, R_VSRC(2), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(3), 13
    R4_V_FMAC_F32_E32    20, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 15
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 27, 20
    R4_V_MOV_B32_E32     20, 27
    R4_V_MUL_F32_E32     20, 26, 20                 ; v20 = score = dot / sqrt(128)

    ; Online softmax update
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 20         ; v21 = m_new

    R4_V_SUB_F32_E32     22, R_VSRC(10), 21         ; m_i - m_new
    R4_V_MUL_F32_E32     22, 25, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)             ; v22 = alpha

    R4_V_SUB_F32_E32     23, R_VSRC(20), 21         ; score - m_new
    R4_V_MUL_F32_E32     23, 25, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)             ; v23 = p

    R4_V_FMA_F32         11, R_VSRC(11), R_VSRC(22), R_VSRC(23) ; l_i = l_i * alpha + p

    R4_V_MUL_F32_E32     6, R_VSRC(6), 22
    R4_V_FMAC_F32_E32    6, R_VSRC(23), 16
    R4_V_MUL_F32_E32     7, R_VSRC(7), 22
    R4_V_FMAC_F32_E32    7, R_VSRC(23), 17
    R4_V_MUL_F32_E32     8, R_VSRC(8), 22
    R4_V_FMAC_F32_E32    8, R_VSRC(23), 18
    R4_V_MUL_F32_E32     9, R_VSRC(9), 22
    R4_V_FMAC_F32_E32    9, R_VSRC(23), 19

    R4_V_MOV_B32_E32     10, R_VSRC(21)             ; m_i = m_new

    R4_S_ADD_CO_U32      8,  8,  24
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 21
    R4_S_CBRANCH_SCC1    .kv_lp

    ; Final normalization: o /= l_i -> RNE pack 4 F32s -> 2 BF16 dwords -> store at lane*8!
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 11
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11
    R4_V_MUL_F32_E32     8, R_VSRC(8), 11
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000

    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 6
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  6, 28, 6
    R4_V_ADD_NC_U32_E32  6, R_VSRC(12), 6
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 7
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  7, 28, 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(12), 7
    R4_V_AND_B32_E32     7, 29, 7
    R4_V_OR_B32_E32      6, R_VSRC(6), 7

    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 8
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  8, 28, 8
    R4_V_ADD_NC_U32_E32  8, R_VSRC(12), 8
    R4_V_LSHRREV_B32_E32 8, R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 9
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  9, 28, 9
    R4_V_ADD_NC_U32_E32  9, R_VSRC(12), 9
    R4_V_AND_B32_E32     9, 29, 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 9

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (BF16 offset)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_GLOBAL_STORE_B32  1, 8, 4, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
