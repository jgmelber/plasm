; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/serving/kernels/k_cb_df_top1_reduce.asm
;   Hierarchical FP8 DFlash2 Top-1 (score, key) pair reducer + softcap argmax.
;   Self-contained serving kernel matching k_lmhead_softcap_argmax.asm 40B ABI.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=pairs, s10=vloc, s11=voff
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=write_capped
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Softcapping F32 constants
    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; s14 = 0.05f (1 / 20.0)
    R4_S_MOV_B32_LIT     15, 0x41A00000             ; s15 = 20.0f
    R4_S_MOV_B32_LIT     16, 0x41200000             ; s16 = +10.0f
    R4_S_MOV_B32_LIT     17, 0xC1200000             ; s17 = -10.0f
    R4_S_MOV_B32_LIT     18, 0x4038AA3B             ; s18 = 2.0 * log2(e) = 2.8853901f
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; s22 = output_multiplier = 0.176776695f

    ; Per-lane running (best_val = v2, best_idx = v3)
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; v2 = best_val = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = best_idx = 0

%include "kernels/df_top1_reduce.inc"

    ; Lane 0 applies softcap ONCE (if write_capped == 0) and stores (best_val, vocab_offset + best_idx)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_res
    R4_V_MUL_F32_E32     2, 22, 2                   ; x = best_raw * 0.176776695f
    R4_V_MUL_F32_E32     5, 14, 2                   ; u = x * 0.05f
    R4_V_MIN_NUM_F32_E32 5, 16, 5                   ; min(u, +10.0f)
    R4_V_MAX_NUM_F32_E32 5, 17, 5                   ; max(u, -10.0f)
    R4_V_MUL_F32_E32     5, 18, 5                   ; u * 2 * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; e^(2u)
    R4_V_SUBREV_F32_E32  6, R_F1, 5                 ; e^(2u) - 1.0f
    R4_V_ADD_F32_E32     7, R_F1, 5                 ; e^(2u) + 1.0f
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; 1 / (e^(2u) + 1)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; tanh(u)
    R4_V_MUL_F32_E32     2, 15, 6                   ; 20.0f * tanh(x / 20.0f)
.store_res:
    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_id = vocab_offset + local_idx
    R4_S_LSHL_B32        21, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0                 ; out_val[tok]
    R4_GLOBAL_STORE_B32  9, 3, 6, 0                 ; out_idx[tok]
.done:
    R4_S_ENDPGM
