; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_dspark_markov_conf_k3.asm - gfx1250-strict RadixArk DSpark
; Markov Head Bigram Bias + AcceptRatePredictor Confidence Head
;
; Implements dspark.py VanillaMarkov + AcceptRatePredictor:
;   Mode 0 (flags == 0): Markov bigram bias addition over vocab slice:
;     out_logits[v] = base_logits[v] + dot(markov_w1[prev_tok, :], markov_w2[v, :])
;     (rank = 256, BF16 weights; 1 Wave32 per vocab row v = tgid_x)
;   Mode 1 (flags == 1): Confidence head (AcceptRatePredictor):
;     prob = sigmoid(dot(h_f32[0..7167], conf_w[0..7167])
;                  + dot(markov_w1[prev_tok, 0..255], conf_w[7168..7423]) + conf_b)
;     (Single Wave32, writes 1 F32 probability to out_logits[0])
;
; Kernarg (56B):
;   +0x00: u64 out_f32     (f32[V] in mode 0, f32[1] in mode 1)
;   +0x08: u64 base_or_h   (f32[V] base_logits in mode 0, f32[7168] h in mode 1)
;   +0x10: u64 markov_emb  (bf16[256] = markov_w1[prev_tok])
;   +0x18: u64 w_bf16      (bf16[V, 256] markov_w2 in mode 0, bf16[7424] conf_w in mode 1)
;   +0x20: u32 V_or_H      (V in mode 0, 7168 in mode 1)
;   +0x24: u32 rank        (256)
;   +0x28: f32 conf_bias   (mode 1 bias)
;   +0x2C: u32 flags       (0 = Markov bias, 1 = Confidence head)
; Launch: block_x = 32, grid_x = (mode 0 ? V*32 : 32), lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 0, 18, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = v (mode 0) or 0 (mode 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=base/h, s[8:9]=m_emb, s[10:11]=w
    R4_S_LOAD_B128       12, 0, 32                  ; s12=V_or_H, s13=rank(256), s14=bias, s15=flags
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     18, 0xFFFF0000
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_conf

    ; === Mode 0: Markov bigram bias (rank = 256, 8 elems/lane -> 2 iters of 4 BF16s) ===
    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .v_ok
    R4_S_ENDPGM
.v_ok:
    ; w_row = w + v * rank * 2
    R4_S_LSHL_B32        16, 13, R_IMM(1)           ; rank * 2 = 512
    R4_S_MUL_I32         17, 2, 16
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHR_B32        16, 13, R_IMM(7)           ; n_iters = rank / 128 (2)
    R4_S_MOV_B32         17, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 256                    ; 128 BF16s = 256 B
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; acc = 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; lane * 8 (b64 = 4 BF16s)

.m0_lp:
    R4_GLOBAL_LOAD_B64   4, 2, 8, 0                 ; 4 x markov_emb bf16
    R4_GLOBAL_LOAD_B64   6, 2, 10, 0                ; 4 x markov_w2 bf16
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 4
    R4_V_AND_B32_E32     9, 18, 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 5
    R4_V_AND_B32_E32     11, 18, 5

    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 6
    R4_V_AND_B32_E32     13, 18, 6
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 7
    R4_V_AND_B32_E32     15, 18, 7

    R4_V_FMAC_F32_E32    1, R_VSRC(8), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(9), 13
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 15

    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .m0_lp

    R4_WAVE32_SUM_F32    1, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2, 17
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; base_logits[v]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 3
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM

    ; === Mode 1: Confidence head = sigmoid(dot(h, w[:H]) + dot(m_emb, w[H:H+rank]) + bias) ===
.mode_conf:
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; lane * 8 (b64 bf16)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; lane * 16 (b128 f32)
    R4_S_LSHR_B32        16, 12, R_IMM(7)           ; H / 128
    R4_S_MOV_B32         17, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 256                    ; bf16 stride
    R4_S_MOV_B32_LIT     20, 512                    ; f32 stride

.c1_lp:
    R4_GLOBAL_LOAD_B128  4, 3, 6, 0                 ; 4 x h f32
    R4_GLOBAL_LOAD_B64   8, 2, 10, 0                ; 4 x conf_w bf16
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     11, 18, 8
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 9
    R4_V_AND_B32_E32     13, 18, 9
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 4
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 5
    R4_V_FMAC_F32_E32    1, R_VSRC(12), 6
    R4_V_FMAC_F32_E32    1, R_VSRC(13), 7
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .c1_lp

    ; Second part: dot(markov_emb[0..rank-1], conf_w[H..H+rank-1])
    R4_S_LSHR_B32        16, 13, R_IMM(7)           ; rank / 128
    R4_S_MOV_B32         17, R_IMM(0)
.c2_lp:
    R4_GLOBAL_LOAD_B64   4, 2, 8, 0                 ; 4 x markov_emb bf16
    R4_GLOBAL_LOAD_B64   6, 2, 10, 0                ; 4 x conf_w bf16
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 4
    R4_V_AND_B32_E32     9, 18, 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 5
    R4_V_AND_B32_E32     11, 18, 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 6
    R4_V_AND_B32_E32     13, 18, 6
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 7
    R4_V_AND_B32_E32     15, 18, 7
    R4_V_FMAC_F32_E32    1, R_VSRC(8), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(9), 13
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 15
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .c2_lp

    R4_WAVE32_SUM_F32    1, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_F32_E32     1, 14, 1                   ; + conf_bias
    R4_V_MUL_F32_LIT     1, 0xBFB8AA3B, 1
    R4_V_EXP_F32_E32     1, R_VSRC(1)
    R4_V_ADD_F32_E32     1, R_F1, 1
    R4_V_RCP_F32_E32     1, R_VSRC(1)               ; sigmoid -> accept prob
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
