; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; The normal 40-byte argmax ABI with write_capped=0 and (score,key)
; pairs in place of logits. One wave per row. Keep key 0 on all-floor
; rows to match the dense scan's initial column.
%include "kernels/df_top1.inc"
    R4_S_ADD_CO_U32      19, 10, R_IMM(31)
    R4_S_LSHR_B32        19, 19, R_IMM(5)
    R4_S_MUL_I32         20, 2, 19
    R4_S_LSHL_B32        20, 20, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_S_MOV_B32_LIT     21, 256
    R4_S_MOV_B32_LIT     23, 128
    R4_S_MOV_B32_LIT     24, 1024
.pairs:
    R4_S_CMP_GE_U32      19, 23
    R4_S_CBRANCH_SCC0    .pair_tail
    %assign chunk 0
    %rep 4
        R4_GLOBAL_LOAD_B64 (4+2*chunk), 1, 8, (256*chunk)
        %assign chunk chunk+1
    %endrep
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      19, 19, 23
    %assign chunk 0
    %rep 4
        R4_S_WAIT_LOADCNT (3-chunk)
        TOP1_MERGE 2, 3, (4+2*chunk), (5+2*chunk)
        %assign chunk chunk+1
    %endrep
    R4_S_BRANCH .pairs
.pair_tail:
    R4_V_CMP_GT_U32_E32  19, 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pair_done
    R4_GLOBAL_LOAD_B64   4, 1, 8, 0
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    TOP1_MERGE 2, 3, 4, 5
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_CMP_LT_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC1    .pair_done
    R4_S_SUB_CO_U32      19, 19, R_IMM(32)
    R4_S_BRANCH          .pair_tail
.pair_done:
    R4_S_MOV_B32         S_EXEC_LO, 20
    %assign delta 16
    %rep 5
        R4_V_XOR_B32_E32     9, R_IMM(delta), 0
        R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
        R4_DS_BPERMUTE_B32   10, 9, 2
        R4_DS_BPERMUTE_B32   11, 9, 3
        R4_S_WAIT_DSCNT      0
        TOP1_MERGE 2, 3, 10, 11
        %assign delta delta >> 1
    %endrep
    R4_V_BFE_U32 3, R_VSRC(3), R_IMM(0), R_IMM(16)
