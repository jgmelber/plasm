; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Lightning Indexer. One 256-thread group per completed 128-token block.
; The current block is mandatory, so it never needs a score. The GQA
; kernarg tail holds block IDs, normalized index Q, index K cache and scores.
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
GFX1250_KERNEL_DESC 256, 88, 32, 32, 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B32 4, 0, 32
    R4_S_LOAD_B128 8, 0, 64
    R4_S_LOAD_B64 12, 0, 80
    R4_S_WAIT_KMCNT 0
%ifdef MM_PREFILL
    R4_S_ADD_CO_U32 4, 4, 3
%endif
    R4_S_LSHR_B32 4, 4, R_IMM(7)
    R4_S_CMP_LT_U32 4, R_IMM(16)
    R4_S_CBRANCH_SCC1 .done
%ifdef MM_PREFILL
    R4_S_CMP_LT_U32 2, 4
    R4_S_CBRANCH_SCC0 .done
%endif
    MM_ADVANCE MM_ROW_BYTES, 8
    MM_ADVANCE MM_SCORE_BYTES, 12
    R4_S_LSHL_B32 5, 2, R_IMM(14+ACT_SHIFT)
    R4_S_ADD_CO_U32 10, 10, 5
    R4_S_ADD_CO_CI_U32 11, 11, R_IMM(0)
    R4_V_AND_B32_E32 1, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2+ACT_SHIFT), 1
    ACT_LOAD4 4, 2, 8, 0
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(11+ACT_SHIFT), 3
    R4_V_ADD_NC_U32_E32 8, R_VSRC(2), 8
    R4_V_MOV_B32_LIT 9, 0xff800000
    R4_S_MOV_B32_LIT 6, 4*128*ACT_BYTES
    R4_S_MOV_B32 7, R_IMM(4)
    R4_S_WAIT_LOADCNT 0
    ACT_WIDEN4 4
.keys:
    %assign i 0
    %rep 4
        ACT_LOAD4 16+4*i, 8, 10, i*128*ACT_BYTES
        %assign i i+1
    %endrep
    %assign i 0
    %rep 4
        R4_S_WAIT_LOADCNT 3-i
        ACT_WIDEN4 16+4*i
        R4_V_MUL_F32_E32 10, R_VSRC(4), 16+4*i
        R4_V_FMAC_F32_E32 10, R_VSRC(5), 17+4*i
        R4_V_FMAC_F32_E32 10, R_VSRC(6), 18+4*i
        R4_V_FMAC_F32_E32 10, R_VSRC(7), 19+4*i
        R4_WAVE32_SUM_F32 10, 11
        R4_V_MAX_NUM_F32_E32 9, R_VSRC(10), 9
        %assign i i+1
    %endrep
    R4_S_ADD_CO_U32 10, 10, 6
    R4_S_ADD_CO_CI_U32 11, 11, R_IMM(0)
    R4_S_SUB_CO_U32 7, 7, R_IMM(1)
    R4_S_CMP_EQ_U32 7, R_IMM(0)
    R4_S_CBRANCH_SCC0 .keys

    R4_V_CMP_EQ_U32_E32 R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_DS_STORE_B32 3, 9, 0
    R4_S_WAIT_DSCNT 0
    R4_S_MOV_B32 S_EXEC_LO, 14
    R4_S_BARRIER
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ .done
    %assign i 0
    %rep 8
        R4_DS_LOAD_B32 16+i, 0, 4*i
        %assign i i+1
    %endrep
    R4_S_WAIT_DSCNT 0
    %assign i 1
    %rep 7
        R4_V_MAX_NUM_F32_E32 16, R_VSRC(16+i), 16
        %assign i i+1
    %endrep
    R4_S_LSHL_B32 5, 2, R_IMM(2)
    R4_V_MOV_B32_E32 1, 5
    R4_GLOBAL_STORE_B32 1, 16, 12, 0
.done:
    R4_S_ENDPGM
