; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_gqa_dec_sk_s2.asm
; Split-KV GQA decode attention, stage 2: merge the k_gqa_dec_sk_s1 partials
; (online softmax, splits in index order, empty splits with l = 0 skipped),
; normalise, apply sigmoid(Gate[row, h, d]) and quantize to Q8_1.
; Same math as k_gqa_splitkv_s2; only the O_part layout differs.
;
; Kernarg (40B):
;   +0x00: u64 out_q8     (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 qkvg       (float[B, 8704], Gate at +18432, stride 34816 B)
;   +0x10: u64 O_part     (k_gqa_dec_sk_s1 accumulator layout, split_stride = B * 16384 B)
;   +0x18: u64 ml_part    (float2[n_splits, B, 32],     split_stride = B * 256 B)
;   +0x20: u32 B
;   +0x24: u32 n_splits
; Launch: block_x = 128 (4 waves = 128 dims), grid_x = B * 32 * 128, lds_bytes = 0
;
; O_part element (head h, dim d) of a (split, row, kvh) block, hl = h & 15:
;   (d >> 4) * 1024 + ((d >> 2) & 1) * 512 + ((d >> 3) & 1) * 256 + hl * 16 + (d & 3) * 4
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = row * 32 + h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkvg, s[8:9]=O_part, s[10:11]=ml_part
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=n_splits
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        14, 2, R_IMM(5)            ; s14 = row (0..B-1)
    R4_S_AND_B32         15, 2, R_IMM(31)           ; s15 = h (0..31)

    ; out_q8 += row * 5120
    R4_S_MOV_B32_LIT     16, 5120
    R4_S_MUL_I32         16, 14, 16
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Gate ptr (s[6:7]) = qkvg + row * 34816 + 18432 + h * 512
    R4_S_MOV_B32_LIT     16, 34816
    R4_S_MUL_I32         16, 14, 16
    R4_S_MOV_B32_LIT     17, 18432
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_LSHL_B32        17, 15, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; O_part += row * 16384 + kvh * 8192 + hl * 16; o_split_stride = B * 16384 -> s16
    R4_S_LSHL_B32        16, 14, R_IMM(14)          ; row * 16384
    R4_S_LSHR_B32        17, 15, R_IMM(4)
    R4_S_LSHL_B32        17, 17, R_IMM(13)          ; kvh * 8192
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_AND_B32         17, 15, R_IMM(15)
    R4_S_LSHL_B32        17, 17, R_IMM(4)           ; hl * 16
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        16, 12, R_IMM(14)          ; s16 = B * 16384

    ; ml_part += row * 256 + h * 8; ml_split_stride = B * 256 -> s17
    R4_S_LSHL_B32        17, 14, R_IMM(8)           ; row * 256
    R4_S_LSHL_B32        18, 15, R_IMM(3)           ; h * 8
    R4_S_ADD_CO_U32      17, 17, 18
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        17, 12, R_IMM(8)           ; s17 = B * 256

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4 (0..508)
    ; v9 = O_part offset of dim d (see header); s19 = 0x70 mask
    R4_S_MOV_B32_LIT     19, 0x70
    R4_V_AND_B32_E32     9, 19, 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(6), 9             ; (d >> 4) * 1024
    R4_V_AND_B32_E32     5, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(7), 5             ; ((d >> 2) & 1) * 512
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 5
    R4_V_AND_B32_E32     5, R_IMM(8), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 5             ; ((d >> 3) & 1) * 256
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 5
    R4_V_AND_B32_E32     5, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5             ; (d & 3) * 4
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 5
    R4_V_MOV_B32_LIT     2, 0xF1000000              ; v2 = m_tot = -inf
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = l_tot = 0
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o_tot = 0
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = sp = 0..n_splits-1

.merge_lp:
    R4_S_LOAD_B64        20, 10, 0                  ; s20 = m_sp, s21 = l_sp
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      21, R_IMM(0)               ; l_sp == 0.0 (empty split)?
    R4_S_CBRANCH_SCC1    .merge_next

    R4_GLOBAL_LOAD_B32   5, 9, 8, 0                 ; v5 = o_sp
    ; m_new = max(m_tot, m_sp) -> v6
    R4_V_MAX_NUM_F32_E32 6, 20, 2
    ; scale_old = exp2((m_tot - m_new) * S_LOG2E) -> v7
    R4_V_SUB_F32_E32     7, R_VSRC(2), 6
    R4_V_MUL_F32_LIT     7, 0x3E0295B5, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    ; scale_sp = exp2((m_sp - m_new) * S_LOG2E) -> v8
    R4_V_SUB_F32_E32     8, 20, 6
    R4_V_MUL_F32_LIT     8, 0x3E0295B5, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    ; l_tot = l_tot * scale_old + l_sp * scale_sp
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_FMAC_F32_E32    3, 21, 8
    R4_V_MOV_B32_E32     2, R_VSRC(6)               ; m_tot = m_new

    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; o_tot *= scale_old
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 8            ; o_tot += o_sp * scale_sp

.merge_next:
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 13
    R4_S_CBRANCH_SCC1    .merge_lp

    ; Normalize O_tot / l_tot & apply sigmoid(Gate[row, h, d])
    R4_GLOBAL_LOAD_B32   5, 1, 6, 0                 ; v5 = gate
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; 1 / l_tot
    R4_V_MUL_F32_E32     4, R_VSRC(4), 3
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5            ; v4 = gated output

    ; gid = h * 128 + tid -> v6; quantize directly to out_q8 (uses v[8..19], s[22..27])
    R4_S_LSHL_B32        16, 15, R_IMM(7)
    R4_V_ADD_NC_U32_E32  6, 16, 0
    WAVE32_QUANT_Q8_1    4, 6, 4, 8, 22

    R4_S_ENDPGM
