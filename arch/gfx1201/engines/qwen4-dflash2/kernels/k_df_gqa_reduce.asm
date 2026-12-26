; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_gqa_reduce.asm - RDNA4 (gfx1201) Split-KV Reduce
;
; Reduces n_splits partial (acc[128], m, l) outputs from k_df_causal_gqa_splitkv
; for each (tok, h) -> normalized att[tok, h, d], writing optional out_f32 and/or
; fused out_q8 (exact same output contract as k_df_causal_gqa.asm!).
;
; Kernarg (48B):
;   +0x00: u64 out_f32     (float[B, 16, 128], optional 0)
;   +0x08: u64 out_q8      (Q8_1[B, 2048], optional 0)
;   +0x10: u64 partial_acc (float[B * 16 * n_splits * 128])
;   +0x18: u64 partial_ml  (float[B * 16 * n_splits * 2])
;   +0x20: u32 n_splits    (1..32)
;   +0x24: u32 reserved
;
; Launch: block_x = 128, grid_x = (B * 16) * 128, lds_bytes = 0
; VGPRs: 24 (v0..v23)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * 16 + h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=out_q8, s[8:9]=p_acc, s[10:11]=p_ml
    R4_S_LOAD_B64        12, 0, 32                  ; s12=n_splits, s13=res
    R4_S_WAIT_KMCNT      0

    ; Advance p_acc by tgid * n_splits * 512, p_ml by tgid * n_splits * 8
    R4_S_MUL_I32         14, 2, 12                  ; tgid * n_splits
    R4_S_LSHL_B32        15, 14, R_IMM(9)           ; * 512
    R4_S_ADD_CO_U32      8,  8,  15
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHL_B32        15, 14, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4
    R4_V_MOV_B32_LIT     3, 0xFF800000              ; v3 = m = -inf
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = l = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = acc[d] = 0.0f

    R4_S_MOV_B32         16, R_IMM(0)               ; sp = 0
    R4_S_MOV_B32_LIT     17, 512

.sp_loop:
    ; Scalar load (m_sp, l_sp) via SMEM -> s18 = m_sp, s19 = l_sp
    R4_S_LOAD_B64        18, 10, 0
    R4_S_WAIT_KMCNT      0

    ; Skip empty split if l_sp == 0.0f (0x00000000)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sp_next

    R4_GLOBAL_LOAD_B32   6, 1, 8, 0                 ; v6 = acc_sp[d]
    R4_S_WAIT_LOADCNT    0

    ; Online log-sum-exp merge:
    ; m_new = max(m, m_sp) -> v7
    R4_V_MOV_B32_E32     8, 18                      ; v8 = m_sp
    R4_V_MOV_B32_E32     9, 19                      ; v9 = l_sp
    R4_V_MAX_NUM_F32_E32 7, R_VSRC(3), 8

    ; a0 = exp2((m - m_new) * log2(e)) -> v10
    R4_V_SUB_F32_E32     10, R_VSRC(3), 7
    R4_V_MUL_F32_LIT     10, 0x3FB8AA3B, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)

    ; a1 = exp2((m_sp - m_new) * log2(e)) -> v11
    R4_V_SUB_F32_E32     11, R_VSRC(8), 7
    R4_V_MUL_F32_LIT     11, 0x3FB8AA3B, 11
    R4_V_EXP_F32_E32     11, R_VSRC(11)

    ; l = l * a0 + l_sp * a1
    R4_V_MUL_F32_E32     4, R_VSRC(4), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(9), 11

    ; acc[d] = acc[d] * a0 + acc_sp[d] * a1
    R4_V_MUL_F32_E32     5, R_VSRC(5), 10
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 11

    ; m = m_new
    R4_V_MOV_B32_E32     3, R_VSRC(7)

.sp_next:
    R4_S_ADD_CO_U32      8,  8,  17
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(8)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 12
    R4_S_CBRANCH_SCC1    .sp_loop

    ; Normalize: out[d] = acc[d] / l
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 4

    ; Optional F32 store
    R4_S_OR_B32          20, 4, 5
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_LSHL_B32        21, 2, R_IMM(9)            ; tgid * 512
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 5, 4, 0

.skip_f32:
    ; Optional fused Q8_1 store: gid = tgid * 128 + d
    R4_S_OR_B32          20, 6, 7
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_LSHL_B32        21, 2, R_IMM(7)
    R4_V_ADD_NC_U32_E32  6, 21, 0
    WAVE32_QUANT_Q8_1    5, 6, 6, 8, 20

.done:
    R4_S_ENDPGM
