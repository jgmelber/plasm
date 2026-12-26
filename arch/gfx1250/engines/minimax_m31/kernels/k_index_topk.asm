; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Select the 15 best completed blocks and append the causal block.
; Each thread holds up to 32 scores in registers. Wave leaders publish
; candidates to LDS. All waves read the same winning ID before masking it.
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
GFX1250_KERNEL_DESC 256, 88, 64, 64, 0, 0x80
times (256 - 64) db 0

    MM_ROW
    R4_S_LOAD_B32 4, 0, 32
    R4_S_LOAD_B64 6, 0, 56
    R4_S_LOAD_B64 8, 0, 80
    R4_S_WAIT_KMCNT 0
%ifdef MM_PREFILL
    R4_S_ADD_CO_U32 4, 4, 3
%endif
    R4_S_LSHR_B32 4, 4, R_IMM(7)
    R4_S_CMP_LT_U32 4, R_IMM(16)
    R4_S_CBRANCH_SCC1 .done
    MM_ADVANCE MM_ROUTE_BYTES, 6
    MM_ADVANCE MM_SCORE_BYTES, 8
    R4_S_MOV_B32_LIT 10, 256
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_MOV_B32_LIT 2, 0xff800000
    R4_V_MOV_B32_E32 3, R_VSRC(0)
    %assign i 0
    %rep 32
        R4_GLOBAL_LOAD_B32 32+i, 1, 8, 1024*i
        %assign i i+1
    %endrep
    R4_S_WAIT_LOADCNT 0
    %assign i 0
    %rep 32
        R4_V_CMP_GT_U32_E32 4, 3
        R4_V_CNDMASK_B32_E32 32+i, R_VSRC(2), 32+i
        R4_V_ADD_NC_U32_E32 3, 10, 3
        %assign i i+1
    %endrep
    R4_V_AND_B32_E32 4, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 5
    R4_V_MOV_B32_E32 6, R_IMM(0)
    R4_S_MOV_B32 11, R_IMM(0)
.round:
    R4_V_MOV_B32_E32 7, R_VSRC(2)
    R4_V_MOV_B32_E32 8, R_VSRC(0)
    R4_V_MOV_B32_E32 3, R_VSRC(0)
    %assign i 0
    %rep 32
        R4_V_CMP_GT_F32_E32 R_VSRC(32+i), 7
        R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 3
        R4_V_MAX_NUM_F32_E32 7, R_VSRC(32+i), 7
        R4_V_ADD_NC_U32_E32 3, 10, 3
        %assign i i+1
    %endrep
    %assign i 16
    %rep 5
        R4_V_XOR_B32_E32 9, R_IMM(i), 4
        R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
        R4_DS_BPERMUTE_B32 10, 9, 7
        R4_DS_BPERMUTE_B32 11, 9, 8
        R4_S_WAIT_DSCNT 0
        R4_V_CMP_GT_F32_E32 R_VSRC(10), 7
        R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 11
        R4_V_MAX_NUM_F32_E32 7, R_VSRC(10), 7
        %assign i i >> 1
    %endrep
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 4
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_DS_STORE_B32 5, 7, 0
    R4_DS_STORE_B32 5, 8, 4
    R4_S_WAIT_DSCNT 0
    R4_S_MOV_B32 S_EXEC_LO, 12
    R4_S_BARRIER
    %assign i 0
    %rep 16
        R4_DS_LOAD_B32 16+i, 6, 4*i
        %assign i i+1
    %endrep
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    %assign i 1
    %rep 7
        R4_V_CMP_GT_F32_E32 R_VSRC(16+2*i), 16
        R4_V_CNDMASK_B32_E32 17, R_VSRC(17), 17+2*i
        R4_V_MAX_NUM_F32_E32 16, R_VSRC(16+2*i), 16
        %assign i i+1
    %endrep
    R4_V_CMP_EQ_U32_E32 11, 0
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 17
    R4_V_MOV_B32_E32 3, R_VSRC(0)
    %assign i 0
    %rep 32
        R4_V_CMP_EQ_U32_E32 R_VSRC(17), 3
        R4_V_CNDMASK_B32_E32 32+i, R_VSRC(32+i), 2
        R4_V_ADD_NC_U32_E32 3, 10, 3
        %assign i i+1
    %endrep
    R4_S_ADD_CO_U32 11, 11, R_IMM(1)
    R4_S_CMP_LT_U32 11, R_IMM(15)
    R4_S_CBRANCH_SCC1 .round
    R4_V_MOV_B32_E32 14, 4
    R4_V_CMP_EQ_U32_E32 R_IMM(15), 0
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 14
    R4_V_CMP_GT_U32_E32 R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ .done
    R4_GLOBAL_STORE_B32 1, 13, 6, 0
.done:
    R4_S_ENDPGM
