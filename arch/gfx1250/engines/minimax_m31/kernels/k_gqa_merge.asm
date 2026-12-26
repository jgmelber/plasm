; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Combine online softmax states from k_gqa_decode. Same 56-byte arguments.
; One wave per Q head. Each lane tracks four output dimensions.
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
GFX1250_KERNEL_DESC 256, 56, 0, 28, 0, 0x80
times (256-64) db 0
    MM_ROW_ID
    R4_S_LOAD_B64 4, 0, 0
    R4_S_LOAD_B64 6, 0, 48
    R4_S_LOAD_B128 12, 0, 32
    R4_S_MOV_B32_LIT 16, 528
    R4_S_MUL_I32 17, 2, 16
    R4_S_LSHL_B32 18, 2, R_IMM(7+ACT_SHIFT)
    R4_S_MOV_B32_LIT 19, 0x3FB8AA3B
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_MOV_B32_E32 26, R_IMM(0)
    R4_S_WAIT_KMCNT 0
    MM_ADVANCE MM_ROW_BYTES, 4
    MM_ADVANCE MM_PARTIAL_BYTES, 6
    ; The replay stream includes this packet even when decode wrote directly to out.
    R4_S_CMP_EQ_U32 15, R_IMM(1)
    R4_S_CBRANCH_SCC0 .partials
    R4_S_ENDPGM
.partials:
    R4_S_ADD_CO_U32 4, 4, 18
    R4_S_ADD_CO_CI_U32 5, 5, R_IMM(0)
    R4_S_ADD_CO_U32 6, 6, 17
    R4_S_ADD_CO_CI_U32 7, 7, R_IMM(0)
    R4_S_MUL_I32 16, 13, 16
    R4_GLOBAL_LOAD_B128 6, 1, 6, 0
    R4_GLOBAL_LOAD_B64 10, 26, 6, 512
    R4_S_SUB_CO_U32 15, 15, R_IMM(1)
.merge:
    R4_S_ADD_CO_U32 6, 6, 16
    R4_S_ADD_CO_CI_U32 7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B64 12, 26, 6, 512
    R4_GLOBAL_LOAD_B128 2, 1, 6, 0
    R4_S_WAIT_LOADCNT 1
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 12
    R4_V_SUB_F32_E32 22, R_VSRC(10), 21
    R4_V_SUB_F32_E32 23, R_VSRC(12), 21
    R4_V_MUL_F32_E32 22, 19, 22
    R4_V_MUL_F32_E32 23, 19, 23
    R4_V_EXP_F32_E32 22, R_VSRC(22)
    R4_V_EXP_F32_E32 23, R_VSRC(23)
    R4_V_MOV_B32_E32 10, R_VSRC(21)
    R4_V_MUL_F32_E32 11, R_VSRC(11), 22
    R4_V_FMAC_F32_E32 11, R_VSRC(13), 23
    R4_S_WAIT_LOADCNT 0
    %assign j 0
    %rep 4
        R4_V_MUL_F32_E32 6+j, R_VSRC(6+j), 22
        R4_V_FMAC_F32_E32 6+j, R_VSRC(2+j), 23
        %assign j j+1
    %endrep
    R4_S_SUB_CO_U32 15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32 15, R_IMM(0)
    R4_S_CBRANCH_SCC0 .merge
    R4_V_RCP_F32_E32 11, R_VSRC(11)
    %assign j 0
    %rep 4
        R4_V_MUL_F32_E32 6+j, R_VSRC(6+j), 11
%ifndef MM_BF16_ACT
        R4_GLOBAL_STORE_B32 1, 6+j, 4, 4*j
%endif
        %assign j j+1
    %endrep
%ifdef MM_BF16_ACT
    R4_V_LSHLREV_B32_E32 1, R_IMM(2+ACT_SHIFT), 0
    ACT_STORE4 1, 6, 4
%endif
    R4_S_ENDPGM
