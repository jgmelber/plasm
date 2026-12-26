; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_mla_decode_k3.asm - gfx1250-strict MLA NoPE Decode + Output Gate
;
; Implements KimiMLAAttention decode step (mla_use_nope=True, mla_use_output_gate=True):
;   1 WG per head h (block_x=128 = 4 Wave32s, lane d = 0..127 = v_head_dim).
;   For each kv position t = 0..seq_len-1:
;     score = dot(q[h, 0..191], k_cache[t, h, 0..191]) * (1/sqrt(192))
;     Online softmax update (m_new, l_new, acc[d])
;   Final output:
;     out[h, d] = (acc[d] / l) * sigmoid(g_proj[h, d])
;
; LDS (16 bytes): 4 wave partials for q.k dot product.
;
; Kernarg (56B):
;   +0x00: u64 out_f32     (f32[H, 128])
;   +0x08: u64 q_f32       (f32[H, 192])
;   +0x10: u64 k_cache_f32 (f32[max_seq, H, 192])
;   +0x18: u64 v_cache_f32 (f32[max_seq, H, 128])
;   +0x20: u64 g_f32       (f32[H, 128])
;   +0x28: u32 H           (12 per GPU TP8 or 96 full)
;   +0x2C: u32 seq_len     (>= 1)
;   +0x30: f32 scale       (1/sqrt(192) = 0x3D93CD3A)
;   +0x34: u32 _pad
; Launch: block_x = 128, grid_x = H * 128, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 16, 22, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = head h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=q, s[8:9]=k_cache, s[10:11]=v_cache
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=g, s14=H, s15=seq_len
    R4_S_LOAD_B32        16, 0, 48                  ; s16 = scale
    R4_S_WAIT_KMCNT      0

    ; Head offsets:
    ;   v_off = h * 512 (128*4), qk_off = h * 768 (192*4)
    ;   k_tok_stride = H * 768, v_tok_stride = H * 512
    R4_S_MOV_B32_LIT     17, 768
    R4_S_MOV_B32_LIT     18, 512
    R4_S_MUL_I32         19, 2, 18                  ; h * 512
    R4_S_MUL_I32         20, 2, 17                  ; h * 768
    R4_S_MUL_I32         21, 14, 17                 ; k_tok_stride
    R4_S_MUL_I32         22, 14, 18                 ; v_tok_stride

    R4_S_ADD_CO_U32      4, 4, 19                   ; out + h*512
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20                   ; q + h*768
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20                   ; k_cache + h*768
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19                 ; v_cache + h*512
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 19                 ; g + h*512
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4 (0..508)
    R4_V_LSHRREV_B32_E32 18, R_IMM(5), 0            ; wave_id (0..3)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; lane (0..31)

    ; Load q[0..127] in all 128 lanes, and q[128..191] in lanes 0..63
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = q[tid]
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = q[tid+128] (0 if tid>=64)
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0               ; vcc = (64 > tid)
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_q2
    R4_GLOBAL_LOAD_B32   3, 1, 6, 512               ; v3 = q[tid+128]
.sk_q2:
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_WAIT_LOADCNT    0

    ; Online softmax state
    R4_V_MOV_B32_LIT     4, 0xFF800000              ; v4 = m = -inf
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = l = 0.0f
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = acc[tid] = 0.0f
    R4_S_MOV_B32         24, R_IMM(0)               ; t = 0

.t_lp:
    ; Load k[t, 0..127] and k[t, 128..191] (for tid < 64) + v[t, 0..127]
    R4_GLOBAL_LOAD_B32   7, 1, 8, 0                 ; v7 = k[tid]
    R4_GLOBAL_LOAD_B32   9, 1, 10, 0                ; v9 = v[tid]
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_k2
    R4_GLOBAL_LOAD_B32   8, 1, 8, 512               ; v8 = k[tid+128]
.sk_k2:
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_WAIT_LOADCNT    0

    ; Partial dot = q[tid]*k[tid] + q[tid+128]*k[tid+128]
    R4_V_MUL_F32_E32     10, R_VSRC(2), 7
    R4_V_FMAC_F32_E32    10, R_VSRC(3), 8
    R4_WAVE32_SUM_F32    10, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_ds
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 18
    R4_DS_STORE_B32      12, 10, 0
    R4_S_WAIT_DSCNT      0
.sk_ds:
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_BARRIER

    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_DS_LOAD_B32       10, 12, 0
    R4_DS_LOAD_B32       11, 12, 4
    R4_DS_LOAD_B32       13, 12, 8
    R4_DS_LOAD_B32       14, 12, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     10, R_VSRC(10), 13
    R4_V_MUL_F32_E32     10, 16, 10                 ; v10 = score = dot * scale

    ; Online softmax update
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(4), 10          ; m_new = max(m, score)
    R4_V_SUBREV_F32_E32  12, R_VSRC(11), 4          ; m - m_new
    R4_V_MUL_F32_LIT     12, 0x3FB8AA3B, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; alpha = exp(m - m_new)

    R4_V_SUBREV_F32_E32  13, R_VSRC(11), 10         ; score - m_new
    R4_V_MUL_F32_LIT     13, 0x3FB8AA3B, 13
    R4_V_EXP_F32_E32     13, R_VSRC(13)             ; p = exp(score - m_new)

    R4_V_MUL_F32_E32     5, R_VSRC(5), 12           ; l = l * alpha + p
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_MUL_F32_E32     6, R_VSRC(6), 12           ; acc = acc * alpha + p * v
    R4_V_FMAC_F32_E32    6, R_VSRC(13), 9
    R4_V_MOV_B32_E32     4, R_VSRC(11)              ; m = m_new

    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC1    .t_lp

    ; Finalize: (acc / l) * sigmoid(g_proj[h, tid])
    R4_GLOBAL_LOAD_B32   7, 1, 12, 0                ; v7 = g_proj[h, tid]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     7, 0xBFB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; sigmoid(g)

    R4_V_RCP_F32_E32     5, R_VSRC(5)               ; 1 / l
    R4_V_MUL_F32_E32     6, R_VSRC(6), 5
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_S_ENDPGM
