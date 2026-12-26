; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_swiglu.asm - RDNA4 (gfx1201) SwiGLU + Optional Fused Q8_1
; Kernarg (40B): { u64 out_f32, u64 gate, u64 up, u32 N, u32 pad, u64 out_q8 }
;   If out_q8 == 0: stores FP32 to out_f32.
;   If out_q8 != 0: quantizes directly to Q8_1 at out_q8 (skips FP32 store).
; Launch: block_x = 256, grid_x = ceil(N/256)*256
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_LOAD_B64        16, 0, 32                  ; s[16:17]=out_q8
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = gid
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    R4_S_OR_B32          18, 16, 17
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_q8
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
    R4_S_ENDPGM

.do_q8:
    WAVE32_QUANT_Q8_1    3, 1, 16, 6, 20
.done:
    R4_S_ENDPGM
